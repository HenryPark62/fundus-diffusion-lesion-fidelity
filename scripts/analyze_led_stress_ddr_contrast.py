"""Audit completed supplementary queue and report frozen image-level estimands."""
import _pathfix
import json
from pathlib import Path
import numpy as np
import pandas as pd
from run_main_evaluation import read,sha,atomic_json
from analyze_main_evaluation import contrast_stats
from analyze_led_recoverability import summary

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'outputs/led_stress_ddr_contrast';OUT=P/'analysis'

def main():
 OUT.mkdir(exist_ok=True)
 for path,h in read(P/'plan_hashes.json').items():assert sha(path)==h,path
 jobs=[json.loads(s) for s in (P/'jobs.jsonl').read_text().splitlines()];rows=[];hashes={}
 for i,j in enumerate(jobs):
  f=P/'records'/j['first_block']/j['model']/(j['job_id']+'.json');r=read(f)
  assert r['job']==j and sha(r['output_file'])==r['output_sha256']
  hashes[str(f)]=sha(f)
  if j['lesion_id']:
   assert len(r['metrics'])==1;m=r['metrics'][0];assert m['lesion_id']==j['lesion_id']
   rows.append({**j,'input_contrast':m['input_contrast'],'output_contrast':m['output_contrast']})
  if (i+1)%1000==0:print(f'Verified {i+1}/{len(jobs)}',flush=True)
 d=pd.DataFrame(rows);stats=[]
 for (block,model,iid,lid,t),g in d.groupby(['first_block','model','image_id','lesion_id','t']):
  pivot=g.pivot(index='lambda',columns='reverse_seed',values='output_contrast').reindex([.5,1,1.5])
  expected=1 if model=='A64' and t==0 else 16
  assert pivot.shape==(3,expected) and np.isfinite(pivot.to_numpy()).all()
  assert list(pivot.columns)==list(range(20000000,20000000+expected))
  assert g.forward_seed.nunique()==1
  inputs=g.groupby('lambda').input_contrast
  assert (inputs.max()-inputs.min()).max()<1e-7
  x=inputs.first().reindex([.5,1,1.5]).to_numpy();y=pivot.to_numpy()
  s=contrast_stats(x,y,deterministic=expected==1)
  assert np.isclose(s['S'],np.polyfit(x,y,1)[0].mean(),atol=1e-10)
  stats.append(dict(dataset='DDR' if model=='A64' else 'IDRiD',model=model,image_id=iid,lesion_id=lid,t=t,**s))
 new=pd.DataFrame(stats);assert len(new)==140
 old=pd.read_parquet(ROOT/'outputs/main_evaluation/analysis/main/mechanisms_per_image.parquet')
 anchors=read(P/'design.json')['anchors'];ids=read(P/'qualification.json')['selected_IDRiD']
 old=old[(old.block=='E2')&(old.model=='A64')&(old.eta==-1)&(old.forward_index==0)&old.t.isin(anchors)&old.lesion_id.isin(ids)].copy()
 assert len(old)==70;old['dataset']='IDRiD'
 allstats=pd.concat([new,old],ignore_index=True);summaries=[]
 for (dataset,model,t),g in allstats.groupby(['dataset','model','t']):
  assert len(g)==g.image_id.nunique()==14
  for metric in ['S','Udiff','L']:
   summaries.append(dict(dataset=dataset,model=model,t=int(t),metric=metric,**summary(g.sort_values('image_id')[metric])))
 changes=[]
 for (dataset,model),g in allstats.groupby(['dataset','model']):
  pv=g.pivot(index='image_id',columns='t',values='S')
  for t in [77,132,318,700]:changes.append(dict(dataset=dataset,model=model,contrast=f'S_t{t}_minus_t0',**summary(pv[t]-pv[0])))
 led=new[new.model=='LED'];matched=led.merge(old,on=['image_id','lesion_id','t'],suffixes=('_LED','_A64'))
 paired=[dict(t=int(t),metric='S_LED_minus_A64_same_IDRiD',**summary(g.S_LED-g.S_A64)) for t,g in matched.groupby('t')]
 result=dict(audit=dict(jobs=len(jobs),NPZ_hashes_verified=len(jobs),plan_hashes_verified=True,independent_slope_check=True),summaries=summaries,paired_S_changes=changes,paired_models=paired,limitations=['Supplementary descriptive 95% image-bootstrap CI,20000 draws,seed20261108; no multiplicity-adjusted confirmatory inference','LED native initialization variability is not DDPM reverse Udiff','DDR and IDRiD are different images; no paired cross-dataset test','One forward draw; no clinical endpoint; exact public pretraining overlap unknown','No five-anchor AUC or equivalence claim'])
 allstats.to_csv(OUT/'contrast_per_image.csv',index=False);atomic_json(OUT/'contrast_summary.json',result);atomic_json(OUT/'full_queue_record_hashes.json',hashes)
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axs=plt.subplots(1,2,figsize=(10,4))
 for ax,metric in zip(axs,['S','L']):
  for dataset,model in [('IDRiD','A64'),('IDRiD','LED'),('DDR','A64')]:
   rr=sorted([r for r in summaries if r['dataset']==dataset and r['model']==model and r['metric']==metric],key=lambda r:r['t'])
   xx=[r['t'] for r in rr];yy=np.array([r['mean'] for r in rr]);lo=np.array([r['ci95'][0] for r in rr]);hi=np.array([r['ci95'][1] for r in rr])
   ax.errorbar(xx,yy,yerr=[yy-lo,hi-yy],marker='o',capsize=3,label=f'{dataset} {model}')
  ax.axhline(0,color='gray',linewidth=.7);ax.set_xlabel('External VP timestep');ax.set_ylabel(metric);ax.legend(fontsize=8)
 fig.suptitle('Supplementary contrast response: 14 images per cohort, descriptive 95% CI')
 fig.tight_layout();fig.savefig(OUT/'contrast_response.png',dpi=180);fig.savefig(OUT/'contrast_response.svg');plt.close(fig)
 atomic_json(OUT/'analysis_audit.json',dict(**result['audit'],analysis_script_sha256=sha(__file__),status='complete',inference_outputs_unchanged=True))
 print(json.dumps({'t318':[r for r in summaries if r['t']==318], 'S_changes':changes},indent=2),flush=True)

if __name__=='__main__':main()
