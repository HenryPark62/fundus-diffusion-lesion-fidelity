"""Frozen v2 estimands, image bootstrap and explicit secondary sensitivity analyses.

No inference, no changes to frozen records or design. All outputs go into the
new audit directory. Missing/invalid data are counted rather than imputed.
"""
import _pathfix
import argparse
import hashlib
import json
import warnings
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, sobel
from src.analysis.counterfactual import construct_counterfactual
from audit_main_evaluation import ROOT, SOURCE, OLD, read, sha, save

SEED = 20261023
B = 20000
GROUP = ['model', 'image_id', 'lesion_id', 't', 'forward_index', 'eta', 'num_steps']


@lru_cache(None)
def boot_indices(n):
    return np.random.default_rng(SEED).integers(0, n, (B, n))


def ci(values):
    a = np.asarray(values, dtype=float)
    valid = a[np.isfinite(a)]
    if not len(valid):
        return dict(n=0, missing=len(a), mean=None, ci95=None, ci_family3=None)
    samples = valid[boot_indices(len(valid))].mean(axis=1)
    return dict(n=len(valid), missing=len(a)-len(valid), mean=float(valid.mean()),
                ci95=np.quantile(samples, [.025, .975]).tolist(),
                ci_family3=np.quantile(samples, [.05/6, 1-.05/6]).tolist(),
                positive=int((valid > 0).sum()),
                leave_one_out_range=([float((valid.sum()-valid).min()/(len(valid)-1)),
                                      float((valid.sum()-valid).max()/(len(valid)-1))]
                                     if len(valid)>1 else None))


def auc_delta(pl, pc, logsnr):
    """Mean PSNR must already have been computed over lesions/seeds/forwards."""
    pl, pc = np.asarray(pl, float), np.asarray(pc, float)
    assert pl.shape == pc.shape == np.asarray(logsnr).shape
    if not np.isfinite([pl, pc]).all() or min(abs(pl[0]), abs(pc[0])) <= 1e-8:
        return np.nan
    delta = (1-pl/pl[0]) - (1-pc/pc[0])
    order = np.argsort(logsnr)
    return float(np.trapezoid(delta[order], np.asarray(logsnr)[order]) / np.ptp(logsnr))


def contrast_stats(inputs, outputs, deterministic=False, threshold=1e-4):
    x, y = np.asarray(inputs, float), np.asarray(outputs, float)
    assert x.shape == (3,) and y.shape[0] == 3 and y.ndim == 2
    if not np.isfinite(x).all() or not np.isfinite(y).all() or abs(x[2]-x[0]) < threshold:
        return dict(eligible=False, S=np.nan, Udiff=np.nan, Rdiff=np.nan, L=np.nan)
    centered = x-x.mean()
    slopes = centered @ y / (centered @ centered)
    rd = (y[2]-y[0])/(x[2]-x[0])
    if y.shape[1] > 1:
        cov = np.cov(y, ddof=1)
        assert np.isclose(np.var(y[2]-y[0], ddof=1), cov[2,2]+cov[0,0]-2*cov[2,0], atol=1e-12)
        sd = np.std(y, axis=1, ddof=1)
        ud = float(np.std(rd, ddof=1))
    else:
        assert deterministic, 'A single stochastic draw cannot estimate variability'
        cov, sd, ud = np.zeros((3,3)), np.zeros(3), 0.0
    return dict(eligible=True, S=float(slopes.mean()), Udiff=ud, Rdiff=float(rd.mean()),
                L=float(np.ptp(y.mean(axis=1))/np.ptp(x)),
                input_difference=float(x[2]-x[0]),
                SD_low=float(sd[0]), SD_mid=float(sd[1]), SD_high=float(sd[2]),
                covariance_high_low=float(cov[2,0]),
                absolute_difference_variance=float(cov[2,2]+cov[0,0]-2*cov[2,0]))


def clean(obj):
    if isinstance(obj, dict): return {str(k): clean(v) for k,v in obj.items()}
    if isinstance(obj, (list, tuple)): return [clean(v) for v in obj]
    if isinstance(obj, np.generic): return clean(obj.item())
    if isinstance(obj, float) and not np.isfinite(obj): return None
    return obj


def persist(out, name, obj):
    save(out / name, clean(obj))


def block_data(df, block):
    return df[df.used_by.str.split('|').map(lambda v: block in v)].copy()


def matrices(g, input_col='input_contrast', output_col='output_contrast'):
    g = g.sort_values(['lambda', 'reverse_seed'])
    assert not g.duplicated(['lambda','reverse_seed']).any()
    pivot = g.pivot(index='lambda', columns='reverse_seed', values=output_col).reindex([.5,1,1.5])
    assert pivot.notna().all().all()
    seeds = pivot.columns.to_numpy()
    assert np.array_equal(seeds, np.arange(20000000, 20000000+len(seeds)))
    xg = g.groupby('lambda')[input_col]
    assert (xg.max()-xg.min()).max() < 1e-7
    x = xg.first().reindex([.5,1,1.5]).to_numpy()
    return x, pivot.to_numpy(), seeds


def mechanics(df, block):
    rows, mc_rows = [], []
    for keys, g in block_data(df, block).groupby(GROUP, sort=True):
        meta = dict(zip(GROUP, keys))
        x, y, seeds = matrices(g)
        deterministic = meta['t']==0 or meta['eta']==0
        expected = 1 if deterministic else (32 if block=='R_M32' else (16 if meta['eta']==-1 else 8))
        assert y.shape[1] == expected, (block, meta, y.shape)
        prefixes = [8,16,32] if block=='R_M32' else [expected]
        for m in prefixes:
            rows.append(dict(block=block, M=m, **meta, **contrast_stats(x, y[:,:m], deterministic)))
        if block=='R_M32':
            rd = (y[2]-y[0])/(x[2]-x[0])
            centered=x-x.mean(); s=centered@y/(centered@centered)
            rng=np.random.default_rng(SEED)
            for m in prefixes:
                idx=rng.integers(0,m,(2000,m))
                sb=s[:m][idx].mean(axis=1); ub=rd[:m][idx].std(axis=1,ddof=1)
                mc_rows.append(dict(**meta,M=m,seed_bootstrap_resamples=2000,
                                    S_MC_SE=float(sb.std(ddof=1)),Udiff_MC_SE=float(ub.std(ddof=1)),
                                    Udiff_seed_ci95=np.quantile(ub,[.025,.975]).tolist()))
    return pd.DataFrame(rows), mc_rows


def summarize(df, by, metrics):
    rows=[]
    for keys,g in df.groupby(by, dropna=False, sort=True):
        if len(by)==1: keys=(keys,) if not isinstance(keys,tuple) else keys
        meta=dict(zip(by,keys))
        # Repeated rows never increase the number of independent units.
        for metric in metrics:
            image=g.groupby('image_id',sort=True)[metric].mean()
            rows.append(dict(**meta,metric=metric,**ci(image.to_numpy())))
    return rows


def paired(df, varying, high, low, by, metrics):
    rows=[]
    for keys,g in df.groupby(by,sort=True,dropna=False):
        if len(by)==1:keys=(keys,) if not isinstance(keys,tuple) else keys
        meta=dict(zip(by,keys))
        for metric in metrics:
            piv=g.pivot(index='image_id',columns=varying,values=metric)
            if high not in piv or low not in piv: continue
            rows.append(dict(**meta,metric=metric,contrast=f'{high} minus {low}',
                             **ci((piv[high]-piv[low]).to_numpy())))
    return rows


def e1_analysis(metrics, records, grid, logsnr):
    d=metrics[metrics.first_block=='E1']
    # The E1 population has a fixed lesion set within each image.
    means=d.groupby(['model','image_id','sampler','t','forward_index'])[['lesion_psnr','control_psnr']].mean()
    # Five DDPM forward draws, one DDIM forward draw; never a matched sampler contrast here.
    means=means.groupby(['model','image_id','sampler','t']).mean().reset_index()
    rows=[]
    for (model,iid,sampler),g in means.groupby(['model','image_id','sampler']):
        g=g.set_index('t').reindex(grid)
        rows.append(dict(model=model,image_id=iid,sampler=sampler,
                         AUC=auc_delta(g.lesion_psnr,g.control_psnr,logsnr)))
    values=pd.DataFrame(rows)
    result={'AUC':summarize(values,['model','sampler'],['AUC']),
            'paired_capacity_AUC':paired(values,'model','A64','A32',['sampler'],['AUC'])}
    # Common forward0 quality, equal image weight; absolute errors retained.
    quality=d[d.forward_index==0].groupby(['model','sampler','image_id','t'])[
        ['lesion_psnr','lesion_mse','lesion_mae','control_psnr','absolute_contrast_error']].mean().reset_index()
    result['lesion_quality']=summarize(quality,['model','sampler','t'],
                                      ['lesion_psnr','lesion_mse','lesion_mae','control_psnr','absolute_contrast_error'])
    whole=records[(records.first_block=='E1') & (records.forward_index==0)]
    result['whole_quality']=summarize(whole,['model','sampler','t'],
                                     ['all_pixels_psnr','all_pixels_mse','fov_psnr','fov_mse','ssim'])
    result['paired_quality']=paired(quality,'model','A64','A32',['sampler','t'],['absolute_contrast_error','lesion_mse'])
    return values,result


def contrast_auc(df, block, grid, logsnr, cohort):
    d=block_data(df,block)
    mean=d.groupby(['model','image_id','lesion_id','forward_index','lambda','t'])[
        ['lesion_psnr','control_psnr','input_contrast']].mean().reset_index()
    auc_rows=[]
    for keys,g in mean.groupby(['model','image_id','lesion_id','forward_index','lambda']):
        g=g.set_index('t').reindex(grid)
        assert g.input_contrast.notna().all()
        auc_rows.append(dict(zip(['model','image_id','lesion_id','forward_index','lambda'],keys),
                             AUC=auc_delta(g.lesion_psnr,g.control_psnr,logsnr),input_contrast=g.input_contrast.iloc[0]))
    vals=pd.DataFrame(auc_rows);slopes=[]
    areas={l['lesion_id']:l['processed_area_px'] for l in cohort['lesions']}
    for keys,g in vals.groupby(['model','image_id','lesion_id','forward_index']):
        g=g.sort_values('lambda');x=g.input_contrast.to_numpy();y=g.AUC.to_numpy();x=x-x.mean()
        slopes.append(dict(zip(['model','image_id','lesion_id','forward_index'],keys),
                           slope=float(x@y/(x@x)),area=areas[keys[2]]))
    slopes=pd.DataFrame(slopes)
    summary=summarize(slopes,['model','forward_index'],['slope'])
    adjusted=[]
    for (model,f),g in slopes.groupby(['model','forward_index']):
        g=g.sort_values('image_id');x=np.log(g.area.to_numpy());x-=x.mean();y=g.slope.to_numpy()
        idx=boot_indices(len(g));xb=x[idx];yb=y[idx]
        denom=((xb-xb.mean(axis=1,keepdims=True))**2).sum(axis=1)
        slope=((xb-xb.mean(axis=1,keepdims=True))*(yb-yb.mean(axis=1,keepdims=True))).sum(axis=1)/denom
        intercept=yb.mean(axis=1)-slope*xb.mean(axis=1)
        adjusted.append(dict(model=model,forward_index=int(f),intercept=float(y.mean()),
                             ci95=np.quantile(intercept,[.025,.975]).tolist(),n=len(g),
                             note='OLS equals equal-image WLS with one lesion per image; log-area centered on original cohort'))
    return vals,slopes,{'slope':summary,'size_adjusted':adjusted}


def input_qc_and_l2(df, cohort, out):
    images={r['image_id']:r for r in cohort['images']};lesions={r['lesion_id']:r for r in cohort['lesions']}
    selected=read(SOURCE/'resolved_design.json')['mechanistic_lesions']['A64']
    denominators={};qc=[];areas=[]
    for lid in selected:
        l=lesions[lid]
        with np.load(images[l['image_id']]['cache']) as z:x=z['x'];fov=z['fov']
        with np.load(l['mask_cache']) as z:mask=z['mask'].astype(bool)
        edited=[construct_counterfactual(x,mask,lam,ring_dilation_px=6,blend_width_px=2)[0] for lam in [.5,1,1.5]]
        assert np.max(np.abs(edited[1]-x))<=1e-6
        b=l['roi_bbox'];sl=(slice(b[0],b[1]),slice(b[2],b[3]))
        denominators[lid]=float(np.linalg.norm((edited[2][sl]-edited[0][sl]).astype(float)))
        assert denominators[lid]>0
        interior=binary_erosion(mask,iterations=4);n=int(interior.sum())
        def gradient(a):
            gray=a.mean(axis=-1);return np.hypot(sobel(gray,axis=0),sobel(gray,axis=1))[interior]
        for lam,edit in zip([.5,1,1.5],edited):
            row=dict(image_id=l['image_id'],lesion_id=lid,lambda_value=lam,interior_pixels=n,eligible=n>=16)
            if n>=16:
                a,bg=gradient(x),gradient(edit)
                row.update(gradient_corr=float(np.corrcoef(a,bg)[0,1]) if min(a.std(),bg.std())>1e-8 else np.nan,
                           gradient_ratio=float(bg.mean()/a.mean()) if a.mean()>1e-8 else np.nan)
            qc.append(row)
        areas.append(dict(image_id=l['image_id'],lesion_id=lid,area=int(mask.sum()),
                          fraction_image=float(mask.mean()),fraction_fov=float(mask.sum()/fov.sum())))
    l2=[]
    for keys,g in block_data(df,'E2').groupby(GROUP,sort=True):
        lid=keys[2];pivot=g.pivot(index='reverse_seed',columns='lambda',values='output_file')
        ratios=[]
        for _,r in pivot.iterrows():
            with np.load(r[.5]) as z:lo=z[lid+'_roi'].astype(float)
            with np.load(r[1.5]) as z:hi=z[lid+'_roi'].astype(float)
            assert np.isfinite(lo).all() and np.isfinite(hi).all()
            ratios.append(float(np.linalg.norm(hi-lo)/denominators[lid]))
        l2.append(dict(zip(GROUP,keys),L2=float(np.mean(ratios))))
    l2=pd.DataFrame(l2);l2.to_parquet(out/'L2_per_image.parquet',index=False)
    # All cached SE masks, including ineligible components with saved masks, for descriptive area audit.
    unions=[]
    for iid,im in images.items():
        mask_union=np.zeros((512,512),bool)
        for l in cohort['lesions']:
            if l['image_id']==iid and 'mask_cache' in l:
                with np.load(l['mask_cache']) as z:mask_union|=z['mask'].astype(bool)
        unions.append(dict(image_id=iid,cached_SE_union_pixels=int(mask_union.sum()),
                           fraction_image=float(mask_union.mean()),fraction_fov=float(mask_union.sum()/im['fov_pixels'])))
    return {'texture':qc,'selected_lesion_areas':areas,'cached_SE_union':unions,
            'union_note':'Cached masks only; original-GT union must be computed separately for excluded components',
            'L2':summarize(l2,['model','t'],['L2'])},l2


def ring_analysis(df):
    rows=[]
    for block in ['E2','E3']:
        for keys,g in block_data(df,block).groupby(GROUP,sort=True):
            meta=dict(zip(GROUP,keys))
            for width in [4,6,8]:
                for exclude in [0,1]:
                    prefix=f'ring{width}_{exclude}'
                    ring_ok=g[prefix+'_eligible'].all()
                    for threshold in [1e-5,1e-4,1e-3]:
                        valid=False;stats=dict(S=np.nan,Udiff=np.nan,L=np.nan)
                        if ring_ok:
                            x,y,_=matrices(g,prefix+'_input',prefix+'_output')
                            stats=contrast_stats(x,y,keys[3]==0 or keys[5]==0,threshold)
                            valid=stats['eligible']
                        rows.append(dict(block=block,**meta,width=width,exclude_other_GT=exclude,
                                         threshold=threshold,eligible=valid,**{k:stats[k] for k in ['S','Udiff','L']}))
    data=pd.DataFrame(rows)
    by=['block','model','t','eta','width','exclude_other_GT','threshold']
    summary=summarize(data,by,['S','Udiff','L'])
    # Common eligibility across all six ring definitions within each condition/threshold.
    unit=GROUP+['block','threshold']
    common=data.groupby(unit).eligible.transform('all')
    common_summary=summarize(data[common],by,['S','Udiff','L'])
    counts=data.groupby(by).eligible.agg(['size','sum']).reset_index().to_dict('records')
    return data,{'condition_specific':summary,'common_eligible':common_summary,'counts':counts}


def mixed_models(mech):
    import statsmodels
    import statsmodels.formula.api as smf
    result=[]
    for model in ['A32','A64']:
        for metric in ['S','Udiff']:
            d=mech[(mech.block=='E3') & (mech.model==model)]
            if metric=='Udiff': d=d[d.eta>0]
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    fit=smf.mixedlm(f'{metric} ~ C(t)*C(eta)',d,groups=d.image_id).fit(method='lbfgs',maxiter=300,reml=True)
                result.append(dict(model=model,metric=metric,converged=bool(fit.converged),
                                   random_intercept_variance=float(fit.cov_re.iloc[0,0]),
                                   params=fit.params.to_dict(),stderr=fit.bse.to_dict(),
                                   warnings=[str(w.message) for w in caught],statsmodels=statsmodels.__version__))
            except Exception as exc:
                result.append(dict(model=model,metric=metric,converged=False,error=repr(exc),
                                   interpretation='Primary paired image-bootstrap remains the inferential basis'))
    return result


def main(out):
    audit=read(out/'audit.json');assert audit['state']=='passed'
    assert sha(out/'records.parquet')==audit['records_parquet_sha256']
    assert sha(out/'metrics.parquet')==audit['metrics_parquet_sha256']
    df=pd.read_parquet(out/'metrics.parquet');records=pd.read_parquet(out/'records.parquet')
    design=read(SOURCE/'resolved_design.json');cohort=read(OLD/'cohort_manifest.json')
    grid=design['t_grid'];beta=np.linspace(.0001,.02,1000,dtype=np.float32)
    # Use the original schedule arithmetic, not an independently rounded approximation.
    import torch
    from src.diffusion.schedules import LinearBetaSchedule
    torch.set_num_threads(1)
    logsnr=LinearBetaSchedule().log_snr(torch.tensor(grid)).numpy().astype(float)
    print('E1 analysis',flush=True)
    e1values,e1=e1_analysis(df,records,grid,logsnr)
    e1values.to_parquet(out/'E1_image_auc.parquet',index=False);persist(out,'E1.json',e1)
    old=read(SOURCE/'analysis/E1/summary.json')['primary_DDPM_5forward_AUC']
    for model in ['A32','A64']:
        assert np.isclose(e1values[(e1values.model==model)&(e1values.sampler=='ddpm')].AUC.mean(),old[model]['mean'],atol=1e-12)
    print('Mechanistic blocks',flush=True)
    tables=[];mc=[]
    for block in ['E2','E3','R_M32','R_forward_DDPM','R_forward_DDIM','R_steps']:
        t,m=mechanics(df,block);tables.append(t);mc.extend(m);print(block,len(t),flush=True)
    mech=pd.concat(tables,ignore_index=True);mech.to_parquet(out/'mechanisms_per_image.parquet',index=False)
    persist(out,'mechanism_curves.json',summarize(mech,['block','model','t','eta','num_steps','forward_index','M'],
                                                ['S','Udiff','Rdiff','L','SD_low','SD_mid','SD_high','covariance_high_low']))
    persist(out,'reverse_seed_MC_error.json',mc)
    # Primary family: same A64 images paired before bootstrap.
    primary={'E1_DDPM_AUC':ci(e1values[(e1values.model=='A64')&(e1values.sampler=='ddpm')].sort_values('image_id').AUC)}
    e3=mech[(mech.block=='E3')&(mech.model=='A64')&(mech.t==318)]
    for metric,lo in [('S',0),('Udiff',.25)]:
        piv=e3.pivot(index='image_id',columns='eta',values=metric)
        primary[f'E3_{metric}_eta1_minus_eta{lo}_t318']=ci(piv[1]-piv[lo])
    persist(out,'primary_endpoints.json',primary)
    a,s,a_summary=contrast_auc(df,'E2',grid,logsnr,cohort)
    a.to_parquet(out/'E2_auc_by_lambda.parquet',index=False);s.to_parquet(out/'E2_slopes_per_image.parquet',index=False)
    persist(out,'E2_auc_slopes.json',a_summary)
    _,fs,fa=contrast_auc(df,'R_forward_DDPM',grid,logsnr,cohort)
    fs.to_parquet(out/'forward_auc_slopes.parquet',index=False)
    fa['forward_average']=summarize(fs.groupby(['model','image_id']).slope.mean().reset_index(),['model'],['slope'])
    persist(out,'forward_auc.json',fa)
    capacities=[]
    for block in ['E2','E3']:
        d=mech[mech.block==block];capacities.extend([dict(block=block,**r) for r in paired(d,'model','A64','A32',['t','eta'],['S','Udiff','L'])])
    # pivot retains the 26 unpaired A64 rows as missing; CI uses only complete pairs.
    capacities.extend([dict(block='E2_AUC_slope',**r) for r in paired(s,'model','A64','A32',['forward_index'],['slope'])])
    persist(out,'paired_capacity.json',capacities)
    eta_pairs=[]
    for block in ['E3','R_forward_DDIM']:
        d=mech[mech.block==block]
        for metric,lo in [('S',0),('Udiff',.25)]:
            eta_pairs.extend([dict(block=block,**r) for r in paired(d,'eta',1,lo,['model','t','forward_index'],[metric])])
    persist(out,'eta_paired_differences.json',eta_pairs)
    ddpm=mech[(mech.block=='E2')&mech.t.isin([77,318])].copy();ddpm['comparison']='DDPM'
    ddim=mech[(mech.block=='E3')&mech.eta.isin([0,1])].copy();ddim['comparison']=ddim.eta.map({0:'DDIM0',1:'DDIM1'})
    joined=pd.concat([ddpm,ddim]);sampler=[]
    for high in ['DDIM0','DDIM1']:
        sampler.extend(paired(joined,'comparison',high,'DDPM',['model','t'],['S','Udiff','L']))
    persist(out,'sampler_paired.json',sampler)
    robust=[]
    md=mech[mech.block=='R_M32']
    for m in [8,16]:robust.extend([dict(type='M32_minus_prefix',**r) for r in paired(md,'M',32,m,['model','t'],['S','Udiff','L'])])
    steps=mech[mech.block=='R_steps'].copy();steps['cap']=np.where(steps.num_steps==100,'100','full')
    robust.extend([dict(type='full_minus_100',**r) for r in paired(steps,'cap','full','100',['model','t','eta'],['S','Udiff','L'])])
    for block in ['R_forward_DDPM','R_forward_DDIM']:
        d=mech[mech.block==block]
        for f in [1,2]:robust.extend([dict(type=block,**r) for r in paired(d,'forward_index',f,0,['model','t','eta'],['S','Udiff','L'])])
        avg=d.groupby(['model','image_id','t','eta'])[['S','Udiff','L']].mean().reset_index()
        persist(out,block+'_forward_average.json',summarize(avg,['model','t','eta'],['S','Udiff','L']))
    persist(out,'robustness_paired.json',robust)
    print('Ring and denominator sensitivity',flush=True)
    rings,rs=ring_analysis(df);rings.to_parquet(out/'ring_per_image.parquet',index=False);persist(out,'ring_sensitivity.json',rs)
    # Primary original ring6 (without FOV intersection) denominator sensitivity.
    den=[]
    for threshold in [1e-5,1e-4,1e-3]:
        d=mech[mech.block.isin(['E2','E3'])].copy()
        d.loc[d.input_difference.abs()<threshold,['S','Udiff','L']]=np.nan
        den.extend([dict(threshold=threshold,**r) for r in summarize(d,['block','model','t','eta'],['S','Udiff','L'])])
    persist(out,'denominator_sensitivity.json',den)
    print('Input texture QC and ROI L2',flush=True)
    qc,l2=input_qc_and_l2(df,cohort,out);persist(out,'input_QC_and_L2.json',qc)
    print('Mixed models',flush=True)
    persist(out,'mixed_models.json',mixed_models(mech))
    persist(out,'analysis_provenance.json',dict(script_sha256=sha(__file__),audit_sha256=sha(out/'audit.json'),
                                               bootstrap_seed=SEED,resamples=B,unit='image',
                                               family='A64 three endpoints only; secondary CI95 elsewhere',
                                               state='analysis_tables_complete'))
    print(json.dumps(primary,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args().out)
