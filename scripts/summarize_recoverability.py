"""CPU image-weighted E1 summary; no changes to frozen inference code."""
import _pathfix
import json,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from src.diffusion.schedules import LinearBetaSchedule

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'outputs/main_evaluation'
def main():
    torch.set_num_threads(1)
    design=json.loads((P/'resolved_design.json').read_text());grid=design['t_grid']
    expected={j['job_id']:j for j in map(json.loads,(P/'jobs.jsonl').read_text().splitlines()) if j['first_block']=='E1'}
    data={};digest=hashlib.sha256()
    for path in sorted((P/'records/E1').glob('*/*.json')):
        raw=path.read_bytes();r=json.loads(raw);j=r['job'];assert expected[j['job_id']]==j
        key=(j['model'],j['sampler'],j['image_id'],j['t'],j['forward_index'])
        assert key not in data;data[key]=r;digest.update(raw)
    assert len(data)==len(expected)==9016
    ids=sorted({k[2] for k in data});positive=sorted({k[2] for k,r in data.items() if r['metrics']})
    assert len(ids)==81 and len(positive)==40
    for key,r in data.items():
        for metric in r['metrics']:
            for region in ['lesion','control']:
                assert metric[region]['psnr'] is not None and np.isfinite(metric[region]['psnr'])
    logs=LinearBetaSchedule().log_snr(torch.tensor(grid)).numpy().astype(float);order=np.argsort(logs)
    # Same bootstrap image indices across models preserves paired comparisons.
    ix=np.random.default_rng(20261023).integers(0,40,size=(20000,40))
    def summary(vals):
        vals=np.asarray(vals);means=vals[ix].mean(axis=1)
        return {'mean':float(vals.mean()),'ci95':np.quantile(means,[.025,.975]).tolist(),
                'ci_family3':np.quantile(means,[.05/6,1-.05/6]).tolist(),
                'positive_images':int((vals>0).sum()),'images':40}
    auc={};per_image={};baseline={}
    for model in ['A32','A64']:
        vals=[];base=[]
        for iid in positive:
            curves=[]
            for region in ['lesion','control']:
                curves.append(np.array([np.mean([np.mean([m[region]['psnr'] for m in data[model,'ddpm',iid,t,f]['metrics']]) for f in range(5)]) for t in grid]))
            pl,pc=curves;assert abs(pl[0])>1e-8 and abs(pc[0])>1e-8
            delta=(1-pl/pl[0])-(1-pc/pc[0]);v=float(np.trapezoid(delta[order],logs[order])/np.ptp(logs))
            # Independent trapezoid weights identity checks integration order.
            check=sum((delta[order][k]+delta[order][k+1])/2*(logs[order][k+1]-logs[order][k]) for k in range(13))/np.ptp(logs)
            assert abs(v-check)<1e-12
            vals.append(v);base.append([pl[0],pc[0]])
            per_image[model+':'+iid]={'auc':v,'lesion_psnr':pl.tolist(),'control_psnr':pc.tolist(),'delta':delta.tolist()}
        auc[model]=summary(vals);auc[model]['official_test27_se14']=None
        official=[v for iid,v in zip(positive,vals) if int(iid.split('_')[1])>=55]
        oi=np.random.default_rng(20261023).integers(0,14,(20000,14));ov=np.array(official)
        auc[model]['official_test27_se14']={'mean':float(ov.mean()),'ci95':np.quantile(ov[oi].mean(axis=1),[.025,.975]).tolist(),'positive_images':int((ov>0).sum()),'images':14,'not_independent_replication':True}
        baseline[model]=np.mean(base,axis=0).tolist()
    diff=np.array([per_image['A64:'+i]['auc']-per_image['A32:'+i]['auc'] for i in positive])
    quality=[];paired_quality=[]
    for model in ['A32','A64']:
        for sampler in ['ddpm','ddim']:
            for t in grid:
                rs=[data[model,sampler,i,t,0] for i in ids];se=[data[model,sampler,i,t,0] for i in positive]
                quality.append({'model':model,'sampler':sampler,'t':t,'forward':0,'whole_images':81,'se_images':40,
                  'psnr':float(np.mean([r['whole_image']['all_pixels']['psnr'] for r in rs])),
                  'ssim':float(np.mean([r['whole_image']['ssim'] for r in rs])),
                  'fov_psnr':float(np.mean([r['whole_image']['fov']['psnr'] for r in rs])),
                  'se_psnr':float(np.mean([np.mean([m['lesion']['psnr'] for m in r['metrics']]) for r in se])),
                  'se_abs_contrast_error':float(np.mean([np.mean([m['absolute_contrast_error'] for m in r['metrics']]) for r in se]))})
    for sampler in ['ddpm','ddim']:
        for t in [132,318,700]:
            def contrast_error(model,i):return np.mean([m['absolute_contrast_error'] for m in data[model,sampler,i,t,0]['metrics']])
            paired_quality.append({'sampler':sampler,'t':t,'A64_minus_A32_contrast_error':summary([contrast_error('A64',i)-contrast_error('A32',i) for i in positive])})
    result={'records':9016,'record_json_digest':digest.hexdigest(),'analysis_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'validation':'exact planned record coverage; finite primary ROI PSNR; independent trapezoid calculation; output NPZ hashes not reaudited in this summary',
      'primary_model':'A64','primary_DDPM_5forward_AUC':auc,'secondary_A64_minus_A32_auc':summary(diff),
      'baseline_t0_lesion_control_psnr':baseline,'common_forward0_quality':quality,'paired_contrast_errors':paired_quality,
      'limits':'A64 primary family3 interval; A32/capacity/quality/subset exploratory. No E2/E3 inference. Image bootstrap, not patient grouping. dB normalized AUC is not clinical loss.'}
    out=P/'analysis/E1';out.mkdir(parents=True,exist_ok=True)
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (out/'image_curves.json').write_text(json.dumps(per_image,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['common_forward0_quality']},indent=2))
    print('ANCHOR_QUALITY',json.dumps([r for r in quality if r['t'] in [132,318,700]],indent=2))
if __name__=='__main__':main()
