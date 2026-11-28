"""Fail-closed automatic model audit + bounded APTOS-only timing pilot."""
import argparse,csv,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/main_cohort'
TRAIN=ROOT/'outputs/aptos_capacity_v3'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp')
    q.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');q.replace(p)
def state(**v):save(OUT/'post_training_status.json',{'utc':datetime.now(timezone.utc).isoformat(),**v})
def verify_lock():
    # automation_lock.json (hashes of the protocol, design and cohort files frozen before training finished)
    # was written by hand for the published run; the check is skipped when the file is absent.
    if not (OUT/'automation_lock.json').exists():return
    for p,digest in read(OUT/'automation_lock.json')['hashes'].items():
        assert sha(p)==digest,f'Locked source changed: {p}'
def ready():
    # queue_status.json was written by the launcher that ran A32 and A64 one after the other (not part of the
    # code release); without it, readiness is judged from the two training status files alone.
    if (TRAIN/'queue_status.json').exists():
        q=read(TRAIN/'queue_status.json')
        if q['state']=='failed':raise RuntimeError('Training queue failed; no post-training experiment started')
        if q['state']!='complete':return False
    return all((TRAIN/m/'status.json').exists() and read(TRAIN/m/'status.json')['state']=='training_complete' for m in ('A32','A64'))
def freeze():
    import torch
    torch.set_num_threads(1)
    assert ready();verify_lock()
    manifest=read(OUT/'cohort_manifest.json');assert len(manifest['images'])==81
    for im in manifest['images']:
        assert sha(im['cache'])==im['cache_sha256']
        assert sha(im['source_path'])==im['source_sha256']
        for item in im['mask_sources'].values():assert sha(item['path'])==item['sha256']
    for lesion in manifest['lesions']:
        if 'mask_cache' in lesion:assert sha(lesion['mask_cache'])==lesion['mask_cache_sha256']
    frozen=[]
    for model,count in (('A32',3952835),('A64',15741315)):
        src=TRAIN/model
        history=[json.loads(l) for l in (src/'validation_history.jsonl').read_text().splitlines()]
        winner=min(history,key=lambda x:(x['val_loss'],x['update']))
        last=torch.load(src/'checkpoints/last.pt',map_location='cpu',weights_only=False)
        best=torch.load(src/'checkpoints/best.pt',map_location='cpu',weights_only=False)
        assert last['update']==77175 and best['update']==winner['update']
        assert abs(best['best_val_loss']-winner['val_loss'])<1e-12
        assert best['param_count']==count and last['param_count']==count
        # published run: manifest 6b836848e4c23b953590905df379a368749acbe96217c963ab1f166dfb9a3cc8
        assert last['manifest_sha256']==best['manifest_sha256']==read(src/'audit.json')['manifest_sha256']
        for ck in (best,last):
            assert all(torch.isfinite(v).all().item() for v in ck['model_state_dict'].values())
            assert all(k in ck for k in ('optimizer_state_dict','scheduler_state_dict','scaler_state_dict','torch_rng_state','cuda_rng_state'))
        dest=OUT/'models'/f'{model}_best.pt';dest.parent.mkdir(exist_ok=True)
        if dest.exists():assert sha(dest)==sha(src/'checkpoints/best.pt')
        else:shutil.copy2(src/'checkpoints/best.pt',dest)
        frozen.append({'model':model,'path':str(dest.resolve()),'sha256':sha(dest),'selected_update':best['update'],'validation_loss':winner['val_loss'],'parameters':count,'final_overflows':last['overflow_count'],'final_scheduler_epoch':last['scheduler_state_dict']['last_epoch'],'training_provenance':read(src/'training_provenance.json')})
        del best,last
    save(OUT/'frozen_models.json',frozen)
def pilot():
    import _pathfix
    import numpy as np
    import torch
    import train_aptos_image_only as run
    from src.diffusion.ddpm import DDPMSampler
    from src.diffusion.ddim import DDIMSampler
    from src.diffusion.model_wrapper import NetworkDenoiser
    from src.diffusion.base_sampler import corrupt
    verify_lock();torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.65)
    run.set_global_seed(1234)
    val=sorted([r for r in csv.DictReader((ROOT/'outputs/aptos_image_only_v1/manifest.csv').open(encoding='utf-8')) if r['split']=='val'],key=lambda r:r['image_id'])[:2]
    records=[]
    for frozen in read(OUT/'frozen_models.json'):
        assert sha(frozen['path'])==frozen['sha256']
        ck=torch.load(frozen['path'],map_location='cpu',weights_only=False)
        model=run.efficient(run.UNet(run.UNetConfig(**ck['unet_config']))).cuda().eval();model.load_state_dict(ck['model_state_dict']);del ck
        schedule=run.build_schedule('linear',num_timesteps=1000,beta_start=.0001,beta_end=.02)
        denoiser=NetworkDenoiser(model,frozen['sha256'])
        samplers=[DDPMSampler(schedule,denoiser),DDIMSampler(schedule,denoiser,eta=0)]
        with torch.inference_mode():
            for row in val:
                assert sha(row['cache_path'])==row['cache_sha256']
                x=torch.from_numpy(np.load(row['cache_path']).copy()).permute(2,0,1).float().unsqueeze(0).cuda()/127.5-1
                for sampler in samplers:
                    sampler.reverse(corrupt(x,0,schedule,seed=123).x_t,0,seed=20000000,num_steps=1)
                    for t in (77,318,700):
                        steps=min(t+1,100);xt=corrupt(x,t,schedule,seed=1000000+t*100).x_t
                        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
                        y=sampler.reverse(xt,t,seed=20000000,num_steps=steps).x_0_hat
                        torch.cuda.synchronize();elapsed=time.perf_counter()-started
                        assert elapsed<=180,'Trajectory exceeds bounded pilot budget'
                        assert torch.isfinite(y).all().item()
                        records.append({'model':frozen['model'],'image_id':row['image_id'],'sampler':sampler.name,'t':t,'nfe':steps,'seconds':elapsed,'peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3,'device_free_gib':torch.cuda.mem_get_info()[0]/1024**3})
                        save(OUT/'pilot_results.json',records);del y,xt
        del samplers,sampler,denoiser,model,x;torch.cuda.empty_cache()
    return records
def report():
    import statistics
    c=read(OUT/'cohort_summary.json');L=c['mechanistic_lesions'];K=c['sentinel_lesions']
    grid=[0,2,5,11,23,43,77,132,214,318,427,529,619,700];nfe=sum(min(t+1,100) for t in grid)
    blocks={'E1':{'reconstructions':22680,'nfe':81*5*2*2*nfe},'E2':{'reconstructions':1344*L,'nfe':2*L*3*16*nfe},'E3':{'reconstructions':792*L,'nfe':2*L*3*33*(78+300)},'E4a_additional_M64':{'reconstructions':2*K*3*3*48,'nfe':2*K*3*48*(78+100+100)},'E4b_additional_forward_DDPM':{'reconstructions':2*K*3*14*16*4,'nfe':2*K*3*16*4*nfe},'E4b_additional_forward_DDIM':{'reconstructions':2*K*3*4*33*4,'nfe':2*K*3*33*4*(78+300)}}
    pilots=read(OUT/'pilot_results.json');rates={}
    for m in ('A32','A64'):
        vals=[r['seconds']/r['nfe'] for r in pilots if r['model']==m]
        rates[m]={'median_seconds_per_nfe':statistics.median(vals),'max_observed_seconds_per_nfe':max(vals)}
    for b in blocks.values():
        b['gpu_hours_estimate']=sum(b['nfe']/2*rates[m]['median_seconds_per_nfe']/3600 for m in rates)
        b['gpu_hours_with_25pct_margin']=sum(b['nfe']/2*rates[m]['max_observed_seconds_per_nfe']/3600 for m in rates)*1.25
    save(OUT/'volume_and_timing.json',{'cohort':c,'blocks':blocks,'rates':rates,'limits':'E4d step-cap, DDR, public-model expansion, clinical/operator work excluded. Marginal NFE timing is an estimate, not measured full evaluation time. FP32 batch1; no historical inference reuse assumed beyond specified prefixes.','large_inference_queue_enabled':False})
def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['watch','pilot']);args=parser.parse_args()
    if args.mode=='pilot':pilot();return
    lock=OUT/'post_training.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    try:
        verify_lock();state(state='waiting_for_training',pid=os.getpid())
        while not ready():time.sleep(20)
        assert shutil.disk_usage(OUT).free>=100*1024**3
        state(state='auditing_and_freezing_models',pid=os.getpid());freeze()
        state(state='aptos_validation_timing_pilot',pid=os.getpid())
        with (OUT/'pilot.stdout.log').open('w') as stdout,(OUT/'pilot.stderr.log').open('w') as stderr:
            child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'pilot'],cwd=ROOT,stdout=stdout,stderr=stderr,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            try:
                code=child.wait(timeout=1800)
                if code:raise RuntimeError(f'Pilot failed with exit code {code}')
            except subprocess.TimeoutExpired:
                if os.name=='nt':subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],capture_output=True)
                else:child.kill()
                child.wait(timeout=30)
                raise RuntimeError('Bounded pilot exceeded 30 minutes; process tree terminated')
        report();state(state='preparation_complete',next_stage='large_evaluation_runner_validation_and_budget_check',large_inference_queue_enabled=False)
    except Exception as exc:
        state(state='blocked',error=repr(exc),large_inference_queue_enabled=False);raise
    finally:lock.unlink()
if __name__=='__main__':main()
