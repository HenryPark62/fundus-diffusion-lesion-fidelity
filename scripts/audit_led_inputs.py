"""Post-result audit of the existing LED adapter, without model inference.

Reconstructs exactly the saved forward observations on their original device.
This audit measures numeric range mismatch; it does not infer a training density.
"""
import _pathfix
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from run_main_evaluation import read,sha,atomic_json
from src.diffusion.base_sampler import corrupt
from src.diffusion.schedules import LinearBetaSchedule
from src.analysis.restoration_comparison import vp_to_awgn
from src.utils import paths as paths_cfg

ROOT=Path(__file__).resolve().parents[1];P=ROOT/'outputs/led_stress_ddr_contrast';OUT=P/'led_input_audit'
def main():
 OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
 cohort=read(P/'cohort.json');ims={r['image_id']:r for r in cohort['images']}
 jobs=[json.loads(s) for s in (P/'jobs.jsonl').read_text().splitlines() if json.loads(s)['first_block']=='LED_recoverability']
 assert len(jobs)==560
 schedule=LinearBetaSchedule();rows=[];current=None
 for i,j in enumerate(jobs):
  im=ims[j['image_id']]
  if current!=j['image_id']:
   assert sha(im['cache'])==im['cache_sha256']
   with np.load(im['cache']) as z:a=z['x'].copy();fov=z['fov'].copy().astype(bool)
   x=torch.from_numpy(a).permute(2,0,1).unsqueeze(0).cuda();current=j['image_id']
  record=read(P/'records'/j['first_block']/j['model']/(j['job_id']+'.json'))
  assert __import__('hashlib').sha256(a.tobytes()).hexdigest()==record['input_sha256']
  alpha=float(schedule.alphas_cumprod()[j['t']])
  q=corrupt(x,j['t'],schedule,seed=j['forward_seed']);condition,sigma=vp_to_awgn(q.x_t,alpha)
  c=condition[0].permute(1,2,0).cpu().numpy();outside=np.abs(c)>1
  # Same-draw algebra: correction restores the clean signal coefficient to one.
  expected=x+sigma*q.noise
  assert torch.allclose(condition,expected,atol=1e-5,rtol=1e-5)
  rows.append(dict(image_id=j['image_id'],t=j['t'],alpha_bar=alpha,AWGN_sigma=sigma,input_min=float(c.min()),input_max=float(c.max()),fraction_RGB_values_outside_native_range=float(outside.mean()),fraction_FOV_RGB_values_outside_native_range=float(outside[fov].mean()),lesion_PSNR=float(np.mean([m['lesion']['psnr'] for m in record['metrics']])),control_PSNR=float(np.mean([m['control']['psnr'] for m in record['metrics']]))))
  if (i+1)%140==0:print(f'Audited {i+1}/560 forward inputs',flush=True)
 df=pd.DataFrame(rows);df.to_csv(OUT/'inputs_per_image.csv',index=False)
 summaries=[]
 for t,g in df.groupby('t'):
  summaries.append(dict(t=int(t),images=len(g),AWGN_sigma=float(g.AWGN_sigma.iloc[0]),mean_fraction_FOV_outside=float(g.fraction_FOV_RGB_values_outside_native_range.mean()),min_fraction_FOV_outside=float(g.fraction_FOV_RGB_values_outside_native_range.min()),max_fraction_FOV_outside=float(g.fraction_FOV_RGB_values_outside_native_range.max()),mean_lesion_PSNR=float(g.lesion_PSNR.mean()),mean_control_PSNR=float(g.control_PSNR.mean())))
 result=dict(audit_type='Post-result numeric input-domain audit; no new reconstructions, outcome selection or adapter change',inputs=560,records_unchanged=True,range_reference='Author image normalization maps ordinary RGB to [-1,1]; author tensor path accepts already negative arrays without clipping',sampler_parity='Existing author-loop parity error0 at64px; not a native-benchmark replication at512px',findings=['External t changes AWGN condition strength; native reverse starts at800 for every external t','LED native initial-noise variation is not fixed-latent A64 reverse uncertainty','Existing adapter has no input clip; changing clipping now would define a new post-result experiment','Output is clipped by native LED output conversion; A64 and LED absolute scores are not a matched-objective benchmark','No positive or negative transfer result here identifies model capacity as the cause','Numeric range mismatch does not alone measure distributional distance or prove the cause of low quality'],by_t=summaries,script_sha256=sha(__file__),source_sha256={str(p):sha(p) for p in [ROOT/'src/analysis/diffusion_baselines.py',ROOT/'src/analysis/restoration_comparison.py',paths_cfg.LED_REPO/'led/pipelines/led_pipeline.py',P/'design.json']})
 atomic_json(OUT/'audit.json',result)
 print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
