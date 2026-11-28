"""Read-only analysis of the frozen LED recoverability block, separate from live inference."""
import _pathfix
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from run_main_evaluation import read, sha, atomic_json
from analyze_main_evaluation import auc_delta
from src.diffusion.schedules import LinearBetaSchedule

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'outputs/led_stress_ddr_contrast'

def summary(a):
 a=np.asarray(a,float);assert np.isfinite(a).all()
 b=a[np.random.default_rng(20261108).integers(0,len(a),(20000,len(a)))].mean(axis=1)
 return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),ci95=np.quantile(b,[.025,.975]).tolist(),positive=int((a>0).sum()))

def main():
 jobs=[json.loads(s) for s in (P/'jobs.jsonl').read_text().splitlines() if json.loads(s)['first_block']=='LED_recoverability']
 assert len(jobs)==560
 rows=[];hashes={}
 for j in jobs:
  p=P/'records'/j['first_block']/j['model']/(j['job_id']+'.json');r=read(p);assert r['job']==j
  assert sha(r['output_file'])==r['output_sha256']
  hashes[str(p)]=sha(p)
  for m in r['metrics']:
   rows.append(dict(image_id=j['image_id'],lesion_id=m['lesion_id'],t=j['t'],lesion_psnr=m['lesion']['psnr'],control_psnr=m['control']['psnr'],lesion_mse=m['lesion']['mse'],control_mse=m['control']['mse']))
 d=pd.DataFrame(rows);grid=sorted(d.t.unique());snr=LinearBetaSchedule().log_snr(torch.tensor(grid)).numpy().astype(float)
 means=d.groupby(['image_id','t']).mean(numeric_only=True).reset_index();vals=[]
 for iid,g in means.groupby('image_id'):
  g=g.set_index('t').reindex(grid);assert len(g)==14 and not g.isna().any().any()
  vals.append(dict(image_id=iid,AUC=auc_delta(g.lesion_psnr,g.control_psnr,snr)))
 values=pd.DataFrame(vals);assert len(values)==40
 old=pd.read_parquet(ROOT/'outputs/main_evaluation/analysis/main/metrics.parquet')
 old=old[(old.first_block=='E1')&(old.model=='A64')&(old.sampler=='ddpm')&(old.forward_index==0)]
 assert set(zip(d.image_id,d.lesion_id,d.t))==set(zip(old.image_id,old.lesion_id,old.t))
 old=old.groupby(['image_id','t']).mean(numeric_only=True).reset_index();ov=[]
 for iid,g in old.groupby('image_id'):
  g=g.set_index('t').reindex(grid);ov.append(dict(image_id=iid,AUC=auc_delta(g.lesion_psnr,g.control_psnr,snr)))
 paired=values.merge(pd.DataFrame(ov),on='image_id',suffixes=('_LED','_A64'))
 result=dict(status='Complete recoverability block only; contrast experiment still running',verified_NPZ_hashes=560,images=40,lesions=int(d.lesion_id.nunique()),LED_AUC=summary(values.AUC),A64_matched_forward0_AUC=summary(paired.AUC_A64),paired_LED_minus_A64_descriptive=summary(paired.AUC_LED-paired.AUC_A64),curves={})
 for name,df in [('LED',means),('A64_forward0',old)]:
  result['curves'][name]=df.groupby('t')[['lesion_psnr','control_psnr','lesion_mse','control_mse']].mean().reset_index().to_dict(orient='records')
 out=P/'analysis';out.mkdir(exist_ok=True)
 atomic_json(out/'LED_recoverability_preliminary.json',result);atomic_json(out/'LED_recoverability_inputs.json',hashes)
 values.to_csv(out/'LED_image_AUC.csv',index=False)
 print(json.dumps(result,indent=2))

if __name__=='__main__':main()
