"""Resumable, fail-closed FP32 reconstruction collector for the frozen v2 plan."""
import _pathfix
import argparse, hashlib, json, os, shutil, time, traceback
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import torch
from scipy.ndimage import binary_dilation
from skimage.metrics import structural_similarity
import train_aptos_image_only as train
from src.diffusion.base_sampler import corrupt
from src.diffusion.ddpm import DDPMSampler
from src.diffusion.ddim import DDIMSampler
from src.diffusion.model_wrapper import NetworkDenoiser, IdentityDenoiser
from src.analysis.counterfactual import construct_counterfactual
from src.metrics.robust_contrast import local_ring

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/main_evaluation'
OLD=ROOT/'outputs/main_cohort'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def atomic_json(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=True,allow_nan=False,indent=2)+'\n',encoding='utf-8')
    os.replace(tmp,p)
def status(**data):
    atomic_json(OUT/'execution_status.json',{'utc':datetime.now(timezone.utc).isoformat(),'pid':os.getpid(),**data})
def crop(x,b):return x[b[0]:b[1],b[2]:b[3]]
def errors(y,x):
    d=y.astype(np.float64)-x.astype(np.float64)
    mse=float(np.mean(d*d))
    return {'mse':mse,'mae':float(np.mean(np.abs(d))),
            'psnr':float(10*np.log10(4/mse)) if mse>0 else None,
            'psnr_status':'finite' if mse>0 else 'infinite_perfect_match'}
def contrast(x,mask,ring):return float(np.median(x[mask])-np.median(x[ring]))

def image_auc(psnr_l,psnr_c,logsnr):
    # Inputs: timestep x lesion x forward; average PSNR BEFORE normalization.
    pl=np.asarray(psnr_l,dtype=float).mean(axis=(1,2));pc=np.asarray(psnr_c,dtype=float).mean(axis=(1,2))
    if not np.isfinite(pl).all() or not np.isfinite(pc).all() or abs(pl[0])<=1e-8 or abs(pc[0])<=1e-8:return None
    delta=(1-pl/pl[0])-(1-pc/pc[0]);order=np.argsort(logsnr)
    return float(np.trapezoid(delta[order],np.asarray(logsnr)[order])/np.ptp(logsnr))

def checkpoint_paths():return {r['model']:r for r in read(OLD/'frozen_models.json')}

def verify():
    for path,h in read(OUT/'plan_hashes.json').items():assert sha(path)==h,f'Plan hash mismatch: {path}'
    for path,h in read(OUT/'runtime_lock.json').items():assert sha(path)==h,f'Runtime hash mismatch: {path}'
    d=read(OUT/'resolved_design.json')
    assert sha(OLD/'cohort_manifest.json')==d['cohort_manifest_sha256']
    for m,r in checkpoint_paths().items():assert sha(r['path'])==d['checkpoint_sha256'][m]
    c=read(OLD/'cohort_manifest.json')
    for im in c['images']:
        for path,h in [(im['source_path'],im['source_sha256']),(im['cache'],im['cache_sha256'])]:assert sha(path)==h
        for mask in im['mask_sources'].values():assert sha(mask['path'])==mask['sha256']
    for l in c['lesions']:
        if 'mask_cache' in l:assert sha(l['mask_cache'])==l['mask_cache_sha256']
    return c

def commit(folder,job,arrays,metadata):
    folder.mkdir(parents=True,exist_ok=True)
    raw=folder/(job['job_id']+'.npz');tmp=raw.with_suffix('.npz.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
    os.replace(tmp,raw)
    # JSON is the sole completion marker, written only after arrays and hash.
    atomic_json(folder/(job['job_id']+'.json'),{'job':job,'output_file':str(raw.resolve()),'output_sha256':sha(raw),**metadata})

def complete(folder,job):
    p=folder/(job['job_id']+'.json')
    if not p.exists():return False
    r=read(p)
    assert r['job']==job,'Resume job mismatch'
    assert sha(r['output_file'])==r['output_sha256'],'Saved output corruption'
    return True

def selftest():
    import tempfile
    e=errors(np.ones((4,4,3)),np.zeros((4,4,3)))
    assert e['mse']==1 and abs(e['psnr']-10*np.log10(4))<1e-12
    assert errors(np.ones(3),np.ones(3))['psnr'] is None
    a=np.array([[[20,40]],[[10,20]]],float);b=np.array([[[20,40]],[[15,30]]],float)
    assert abs(image_auc(a,b,[2.,0.])-.125)<1e-12
    schedule=train.build_schedule('linear',num_timesteps=1000,beta_start=.0001,beta_end=.02)
    x=torch.zeros(1,3,8,8)
    q=corrupt(x,77,schedule,seed=123);q2=corrupt(x+1,77,schedule,seed=123)
    assert torch.equal(q.noise,q2.noise)
    for sampler in [DDPMSampler(schedule,IdentityDenoiser()),DDIMSampler(schedule,IdentityDenoiser(),eta=0),DDIMSampler(schedule,IdentityDenoiser(),eta=1)]:
        y=sampler.reverse(q.x_t,77,20000000,78).x_0_hat
        assert torch.equal(y,sampler.reverse(q.x_t,77,20000000,78).x_0_hat)
        z=corrupt(x,0,schedule,seed=123).x_t
        assert torch.equal(sampler.reverse(z,0,1,1).x_0_hat,sampler.reverse(z,0,2,1).x_0_hat)
    for sampler in [DDPMSampler(schedule,IdentityDenoiser()),DDIMSampler(schedule,IdentityDenoiser(),eta=1)]:
        assert not torch.equal(sampler.reverse(q.x_t,77,1,78).x_0_hat,sampler.reverse(q.x_t,77,2,78).x_0_hat)
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        folder=Path(td);job={'job_id':'toy'}
        assert not complete(folder,job)
        (folder/'toy.npz').write_bytes(b'interrupted partial write')
        assert not complete(folder,job)
        commit(folder,job,{'a':np.ones(3)}, {'metric':1})
        assert complete(folder,job)
        (folder/'toy.npz').write_bytes(b'corrupt')
        try:complete(folder,job)
        except AssertionError:pass
        else:raise AssertionError('Corruption was not detected')
    atomic_json(OUT/'runtime_selftest.json',{'passed':True,'tests':['MSE/PSNR analytic','PSNR aggregation before D and AUC','CRN forward noise','seed repeatability','stochastic seed distinction','t0 deterministic','partial write resume','completed output hash integrity'],'gpu_test':'pending first real jobs'})
    print('CPU runtime tests passed',flush=True)

def run(limit):
    lock=OUT/'execution.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    finished=0;started=time.monotonic();executed=0
    try:
        status(state='verifying_inputs_and_models')
        assert read(OUT/'runtime_selftest.json')['passed']
        cohort=verify();images={i['image_id']:i for i in cohort['images']};lesions={l['lesion_id']:l for l in cohort['lesions']}
        jobs=[json.loads(line) for line in (OUT/'jobs.jsonl').read_text().splitlines()]
        blocks=list(read(OUT/'volume.json')['blocks'])
        jobs.sort(key=lambda j:(blocks.index(j['first_block']),j['model'],j['image_id'],j['lesion_id'] or '',j['lambda'],j['t'],j['forward_index'],j['sampler'],j['eta'] or 0,j['reverse_seed'],j['num_steps']))
        torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.65);train.set_global_seed(1234)
        schedule=train.build_schedule('linear',num_timesteps=1000,beta_start=.0001,beta_end=.02)
        current_model=None;current_input=None;network=None;denoiser=None
        frozen=checkpoint_paths()
        for j in jobs:
            folder=OUT/'records'/j['first_block']/j['model']
            if complete(folder,j):finished+=1;continue
            assert shutil.disk_usage(OUT).free>=100*1024**3,'Disk space below100GiB'
            if current_model!=j['model']:
                denoiser=None;network=None;torch.cuda.empty_cache()
                ck=torch.load(frozen[j['model']]['path'],map_location='cpu',weights_only=False)
                network=train.efficient(train.UNet(train.UNetConfig(**ck['unet_config']))).cuda().eval()
                network.load_state_dict(ck['model_state_dict']);del ck
                denoiser=NetworkDenoiser(network,j['checkpoint_sha256']);current_model=j['model']
            input_key=(j['image_id'],j['lesion_id'],j['lambda'])
            if input_key!=current_input:
                with np.load(images[j['image_id']]['cache']) as z:
                    original=z['x'].copy();fov=z['fov'].astype(bool);forbidden=z['forbidden'].astype(bool)
                reference=original
                chosen=[lesions[j['lesion_id']]] if j['lesion_id'] else [l for l in lesions.values() if l['image_id']==j['image_id'] and l['recoverability_eligible']]
                contexts=[]
                for l in chosen:
                    with np.load(l['mask_cache']) as z:mask=z['mask'].astype(bool)
                    contexts.append((l,mask,local_ring(mask,6)))
                if j['lesion_id']:
                    reference,_=construct_counterfactual(original,contexts[0][1],j['lambda'],ring_dilation_px=6,blend_width_px=2)
                    ci=contrast(reference,contexts[0][1],contexts[0][2]);expected=chosen[0]['achieved_contrasts'][[.5,1,1.5].index(j['lambda'])]
                    assert abs(ci-expected)<1e-6,'Input contrast QC mismatch'
                assert reference.dtype==np.float32 and np.isfinite(reference).all()
                input_sha=hashlib.sha256(reference.tobytes()).hexdigest()
                x=torch.from_numpy(reference.copy()).permute(2,0,1).unsqueeze(0).cuda()
                current_input=input_key
            status(state='running',block=j['first_block'],model=j['model'],completed=finished,total=len(jobs),current_job=j['job_id'],t=j['t'],session_executed=executed)
            began=time.monotonic()
            sampler=DDPMSampler(schedule,denoiser) if j['sampler']=='ddpm' else DDIMSampler(schedule,denoiser,eta=j['eta'])
            with torch.inference_mode():
                xt=corrupt(x,j['t'],schedule,seed=j['forward_seed']).x_t
                y=sampler.reverse(xt,j['t'],j['reverse_seed'],j['num_steps']).x_0_hat
                pred=y[0].permute(1,2,0).cpu().numpy().copy()
            del y,xt,sampler
            assert pred.dtype==np.float32 and np.isfinite(pred).all(),'Nonfinite output'
            arrays={};measurements=[]
            for l,mask,ring in contexts:
                lid=l['lesion_id'];b=l['roi_bbox'];cb=l['control_box']
                extended=binary_dilation(mask,iterations=8);rr,cc=np.where(extended)
                rb=[int(rr.min()),int(rr.max()+1),int(cc.min()),int(cc.max()+1)]
                arrays[lid+'_roi']=crop(pred,b).copy();arrays[lid+'_control']=crop(pred,cb).copy();arrays[lid+'_ring_context']=crop(pred,rb).copy()
                cin=contrast(reference,mask,ring);cout=contrast(pred,mask,ring)
                rings=[]
                for width in [4,6,8]:
                    for exclude in [False,True]:
                        rm=local_ring(mask,width)&fov
                        if exclude:rm &= ~(forbidden & ~mask)
                        enough=int(rm.sum())>=20
                        rings.append({'width':width,'exclude_other_GT':exclude,'ring_pixels':int(rm.sum()),'eligible_ring_size':enough,
                                      'input_contrast':contrast(reference,mask,rm) if enough else None,
                                      'output_contrast':contrast(pred,mask,rm) if enough else None})
                measurements.append({'lesion_id':lid,'roi_bbox':b,'control_box':cb,'ring_context_box':rb,
                    'lesion':errors(crop(pred,b),crop(reference,b)),'control':errors(crop(pred,cb),crop(reference,cb)),
                    'input_contrast':cin,'output_contrast':cout,'absolute_contrast_error':abs(cout-cin),'ring_sensitivity':rings})
            whole=None
            if j['first_block']=='E1':
                whole={'all_pixels':errors(pred,reference),'fov':errors(pred[fov],reference[fov]),
                       'ssim':float(structural_similarity(reference,pred,data_range=2,channel_axis=-1))}
                if j['forward_index']==0:arrays['full_rgb']=pred
            metadata={'input_float32_sha256':input_sha,'metrics':measurements,'whole_image':whole,
                      'elapsed_seconds':time.monotonic()-began,'sampled_indices':torch.linspace(j['t'],0,j['num_steps'],dtype=torch.long).tolist(),
                      'terminal_index':-1,'runtime_lock_sha256':sha(OUT/'runtime_lock.json')}
            commit(folder,j,arrays,metadata)
            finished+=1;executed+=1
            status(state='running',block=j['first_block'],model=j['model'],completed=finished,total=len(jobs),session_executed=executed,session_seconds=time.monotonic()-started,last_job=j['job_id'])
            if executed%10==0:print(json.dumps({'completed':finished,'total':len(jobs),'block':j['first_block'],'model':j['model'],'session_seconds':time.monotonic()-started}),flush=True)
            if limit and executed>=limit:
                status(state='bounded_check_complete',completed=finished,total=len(jobs),session_executed=executed);return
        status(state='reconstructions_complete',completed=finished,total=len(jobs),analysis_state='pending',external_required_blocks='pending')
    except Exception as exc:
        status(state='blocked',completed=finished,error=repr(exc),traceback=traceback.format_exc());raise
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['selftest','run']);p.add_argument('--limit',type=int,default=0);args=p.parse_args()
    if args.mode=='selftest':selftest()
    else:run(args.limit)
