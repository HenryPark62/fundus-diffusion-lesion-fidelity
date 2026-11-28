"""Resumable inference for the LED stress test and the DDR contrast experiment. Frozen inputs; atomic audited outputs."""
import _pathfix
import argparse, os, time, traceback, gc, shutil
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import torch
from scipy.ndimage import binary_dilation
import train_aptos_image_only as train
from run_main_evaluation import read, sha, atomic_json, complete, commit, contrast, crop, errors
from src.analysis.diffusion_baselines import build_baseline
from src.diffusion.base_sampler import corrupt
from src.diffusion.ddpm import DDPMSampler
from src.diffusion.model_wrapper import NetworkDenoiser
from src.analysis.counterfactual import construct_counterfactual
from src.metrics.robust_contrast import local_ring

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/led_stress_ddr_contrast'

def status(**kw):atomic_json(OUT/'execution_status.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),**kw))

def run(limit):
 import json
 lock=OUT/'execution.lock'
 with lock.open('x') as f:f.write(str(os.getpid()))
 finished=0;executed=0;start=time.monotonic()
 try:
  status(state='verifying')
  for p,h in read(OUT/'plan_hashes.json').items():assert sha(p)==h, p
  cohort=read(OUT/'cohort.json');ims={i['image_id']:i for i in cohort['images']};ls={l['lesion_id']:l for l in cohort['lesions']}
  jobs=[json.loads(line) for line in (OUT/'jobs.jsonl').read_text().splitlines()]
  for im in ims.values():assert sha(im['cache'])==im['cache_sha256']
  for l in ls.values():
   if 'mask_cache' in l:assert sha(l['mask_cache'])==l['mask_cache_sha256']
  torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.65);train.set_global_seed(1234)
  schedule=train.build_schedule('linear',num_timesteps=1000,beta_start=.0001,beta_end=.02)
  model=None;current=None;input_key=None;sampler=None
  for j in jobs:
   folder=OUT/'records'/j['first_block']/j['model']
   if complete(folder,j):finished+=1;continue
   assert shutil.disk_usage(OUT).free>30*1024**3,'Free disk below30GiB'
   if current!=j['model']:
    model=None;sampler=None;gc.collect();torch.cuda.empty_cache()
    if j['model']=='LED':model=build_baseline('led',read(OUT/'public_config.json'),'cuda')
    else:
     ck=torch.load(ROOT/'outputs/main_cohort/models/A64_best.pt',map_location='cpu',weights_only=False)
     model=train.efficient(train.UNet(train.UNetConfig(**ck['unet_config']))).cuda().eval();model.load_state_dict(ck['model_state_dict']);del ck
     sampler=DDPMSampler(schedule,NetworkDenoiser(model,'frozen_A64'))
    current=j['model']
   key=(j['image_id'],j['lesion_id'],j['lambda'])
   if input_key!=key:
    with np.load(ims[j['image_id']]['cache']) as z:original=z['x'].copy()
    chosen=[ls[j['lesion_id']]] if j['lesion_id'] else [l for l in ls.values() if l['image_id']==j['image_id'] and l['recoverability_eligible']]
    contexts=[]
    for l in chosen:
     with np.load(l['mask_cache']) as z:mask=z['mask'].astype(bool)
     contexts.append((l,mask,local_ring(mask,6)))
    reference=original
    if j['lesion_id']:
     reference,_=construct_counterfactual(original,contexts[0][1],j['lambda'],ring_dilation_px=6,blend_width_px=2)
     assert abs(contrast(reference,contexts[0][1],contexts[0][2])-chosen[0]['achieved_contrasts'][[.5,1,1.5].index(j['lambda'])])<1e-6
    assert reference.dtype==np.float32 and np.isfinite(reference).all()
    x=torch.from_numpy(reference.copy()).permute(2,0,1).unsqueeze(0).cuda();input_key=key
   status(state='running',completed=finished,total=len(jobs),block=j['first_block'],current_job=j['job_id'],t=j['t'],session_executed=executed)
   began=time.monotonic()
   with torch.inference_mode():
    xt=corrupt(x,j['t'],schedule,seed=j['forward_seed']).x_t
    if j['model']=='LED':y=model(xt,float(schedule.alphas_cumprod()[j['t']]),j['reverse_seed'])
    else:y=sampler.reverse(xt,j['t'],j['reverse_seed'],j['num_steps']).x_0_hat
    pred=y[0].permute(1,2,0).cpu().numpy().copy()
   del y,xt
   assert pred.dtype==np.float32 and pred.shape==reference.shape and np.isfinite(pred).all()
   arrays={};metrics=[]
   for l,mask,ring in contexts:
    lid=l['lesion_id'];b=l['roi_bbox'];cb=l['control_box'];rr,cc=np.where(binary_dilation(mask,iterations=8));rb=[int(rr.min()),int(rr.max()+1),int(cc.min()),int(cc.max()+1)]
    arrays[lid+'_roi']=crop(pred,b);arrays[lid+'_control']=crop(pred,cb);arrays[lid+'_ring_context']=crop(pred,rb)
    metrics.append(dict(lesion_id=lid,roi_bbox=b,control_box=cb,ring_context_box=rb,input_contrast=contrast(reference,mask,ring),output_contrast=contrast(pred,mask,ring),lesion=errors(crop(pred,b),crop(reference,b)),control=errors(crop(pred,cb),crop(reference,cb))))
   if j['reverse_index']==0 and j['lambda']==1:arrays['full_rgb']=pred
   commit(folder,j,arrays,dict(metrics=metrics,elapsed_seconds=time.monotonic()-began,plan_hashes_sha256=sha(OUT/'plan_hashes.json'),input_sha256=__import__('hashlib').sha256(reference.tobytes()).hexdigest(),sampling='LED native initial-noise DDIM41' if current=='LED' else 'DDPM cap100'))
   finished+=1;executed+=1
   status(state='running',completed=finished,total=len(jobs),block=j['first_block'],session_executed=executed,session_seconds=time.monotonic()-start)
   if executed%10==0:print(json.dumps(dict(completed=finished,total=len(jobs),block=j['first_block'])),flush=True)
   if limit and executed>=limit:
    status(state='bounded_check_complete',completed=finished,total=len(jobs));return
  status(state='reconstructions_complete',completed=finished,total=len(jobs),analysis_state='pending')
 except Exception as exc:
  status(state='failed',completed=finished,error=repr(exc),traceback=traceback.format_exc());raise
 finally:lock.unlink(missing_ok=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=0);a=p.parse_args();run(a.limit)
