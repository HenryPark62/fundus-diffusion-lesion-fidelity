"""Independent metric spot checks, original-mask QC, and paired sensitivity summaries."""
import _pathfix
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, sobel
from analyze_main_evaluation import ci, paired, summarize, persist, block_data
from audit_main_evaluation import SOURCE, OLD, read, sha
from src.analysis.counterfactual import construct_counterfactual
from src.data.idrid_dataset import load_image_array, load_mask_array
from src.data.preprocessing import PreprocessingConfig, preprocess_image, apply_mask_geometry
from src.utils.io_utils import load_yaml
from src.metrics.robust_contrast import local_ring


def main(out):
    cohort=read(OLD/'cohort_manifest.json');images={i['image_id']:i for i in cohort['images']}
    lesions={l['lesion_id']:l for l in cohort['lesions']}
    df=pd.read_parquet(out/'metrics.parquet'); rec=pd.read_parquet(out/'records.parquet')
    # Recompute the two primary E3 effects with NumPy polynomial fits and
    # scalar SD directly from audited per-reconstruction values.
    d=block_data(df,'E3');d=d[(d.model=='A64')&(d.t==318)]
    raw=[]
    for (iid,eta),g in d.groupby(['image_id','eta']):
        slopes=[];ret=[]
        for seed,h in g.groupby('reverse_seed'):
            h=h.sort_values('lambda');x=h.input_contrast.to_numpy();y=h.output_contrast.to_numpy()
            slopes.append(np.polyfit(x,y,1)[0]);ret.append((y[2]-y[0])/(x[2]-x[0]))
        raw.append(dict(image_id=iid,eta=eta,S=float(np.mean(slopes)),Udiff=float(np.std(ret,ddof=1)) if len(ret)>1 else 0))
    raw=pd.DataFrame(raw);primary=read(out/'primary_endpoints.json')
    independent={}
    for metric,lo,label in [('S',0,'E3_S_eta1_minus_eta0_t318'),('Udiff',.25,'E3_Udiff_eta1_minus_eta0.25_t318')]:
        pivot=raw.pivot(index='image_id',columns='eta',values=metric)
        independent[label]=ci(pivot[1]-pivot[lo])
        assert np.isclose(independent[label]['mean'],primary[label]['mean'],atol=1e-12,rtol=0)
        assert np.allclose(independent[label]['ci_family3'],primary[label]['ci_family3'],atol=1e-12,rtol=0)
    print('Independent E3 calculation passed',flush=True)
    # Fixed deterministic selection across blocks; no favorable-case selection.
    selected=[]
    for _,g in df.groupby('first_block',sort=True):
        g=g.sort_values('job_id')
        selected.extend([g.iloc[0],g.iloc[len(g)//2],g.iloc[-1]])
    checks=[]
    import torch
    for row in selected:
        l=lesions[row.lesion_id]
        with np.load(images[row.image_id]['cache']) as z:x=z['x']
        with np.load(l['mask_cache']) as z:mask=z['mask'].astype(bool)
        if row.first_block!='E1':x=construct_counterfactual(x,mask,row['lambda'],ring_dilation_px=6,blend_width_px=2)[0]
        original_record=read(SOURCE/'records'/row.first_block/row.model/(row.job_id+'.json'))
        assert original_record['sampled_indices']==torch.linspace(int(row.t),0,int(row.num_steps),dtype=torch.long).tolist()
        metric=next(m for m in original_record['metrics'] if m['lesion_id']==row.lesion_id)
        with np.load(row.output_file) as z:
            for region,box_name in [('lesion','roi_bbox'),('control','control_box')]:
                b=metric[box_name];ref=x[b[0]:b[1],b[2]:b[3]].astype(float)
                pred=z[row.lesion_id+('_roi' if region=='lesion' else '_control')].astype(float)
                diff=pred-ref;mse=np.mean(diff**2);mae=np.mean(np.abs(diff))
                assert np.isclose(mse,row[region+'_mse'],atol=1e-12,rtol=0)
                assert np.isclose(mae,row[region+'_mae'],atol=1e-12,rtol=0)
            b=metric['ring_context_box'];sl=(slice(b[0],b[1]),slice(b[2],b[3]))
            pred=z[row.lesion_id+'_ring_context'];ring=local_ring(mask,6)
            cout=float(np.median(pred[mask[sl]])-np.median(pred[ring[sl]]))
            assert np.isclose(cout,row.output_contrast,atol=1e-7,rtol=0)
        checks.append(dict(block=row.first_block,job_id=row.job_id,lesion_id=row.lesion_id))
    persist(out,'independent_validation.json',dict(primary_E3=independent,metric_array_spotchecks=checks,
                                                  exact_sampled_indices_checked=len(checks),state='passed'))
    print('21 stored-array metric spot checks passed',flush=True)
    # Original annotation union: retains components omitted by lesion eligibility QC.
    cfg=PreprocessingConfig(**load_yaml(SOURCE.parents[1]/'configs/data/idrid.yaml')['preprocessing'])
    unions=[]
    for iid,im in images.items():
        raw=load_image_array(im['source_path']);x,geom=preprocess_image(raw,cfg)
        with np.load(im['cache']) as z:assert np.array_equal(x,z['x'])
        se=im['mask_sources'].get('SE')
        if se is None:
            candidates=[v for k,v in im['mask_sources'].items() if 'soft' in k.lower()]
            se=candidates[0] if candidates else None
        mask=apply_mask_geometry(load_mask_array(se['path']),geom).astype(bool) if se else np.zeros((512,512),bool)
        unions.append(dict(image_id=iid,has_SE=bool(mask.any()),SE_union_pixels=int(mask.sum()),
                           fraction_image=float(mask.mean()),fraction_fov=float(mask.sum()/im['fov_pixels'])))
    assert sum(r['has_SE'] for r in unions)>=40
    persist(out,'original_SE_union_area.json',unions)
    stage=dict(original_components=len(lesions),excluded_reasons=dict(Counter(l['reason'] for l in lesions.values())),
               recoverability_eligible=sum(l['recoverability_eligible'] for l in lesions.values()),
               contrast_eligible=sum(l['contrast_eligible'] for l in lesions.values()),
               resized_zero_area=sum(l['processed_area_px']==0 for l in lesions.values()),
               resized_1_to_4_px=sum(0<l['processed_area_px']<5 for l in lesions.values()))
    persist(out,'cohort_QC_stages.json',stage)
    # Texture QC for all contrast-eligible lesions; never changes the frozen cohort.
    texture=[]
    for iid,im in images.items():
        eligible=[l for l in lesions.values() if l['image_id']==iid and l['contrast_eligible']]
        if not eligible:continue
        with np.load(im['cache']) as z:x=z['x']
        gray=x.mean(axis=-1);original_gradient=np.hypot(sobel(gray,axis=0),sobel(gray,axis=1))
        for l in eligible:
            with np.load(l['mask_cache']) as z:mask=z['mask'].astype(bool)
            interior=binary_erosion(mask,iterations=4);n=int(interior.sum())
            for lam in [.5,1.5]:
                row=dict(image_id=iid,lesion_id=l['lesion_id'],lambda_value=lam,interior_pixels=n,eligible=n>=16)
                if n>=16:
                    edit=construct_counterfactual(x,mask,lam,ring_dilation_px=6,blend_width_px=2)[0]
                    eg=edit.mean(axis=-1);a=original_gradient[interior];b=np.hypot(sobel(eg,axis=0),sobel(eg,axis=1))[interior]
                    row.update(gradient_corr=float(np.corrcoef(a,b)[0,1]) if min(a.std(),b.std())>1e-8 else np.nan,
                               gradient_ratio=float(b.mean()/a.mean()) if a.mean()>1e-8 else np.nan)
                texture.append(row)
    persist(out,'all_eligible_texture_QC.json',texture)
    mech=pd.read_parquet(out/'mechanisms_per_image.parquet')
    forward=mech[mech.block=='R_forward_DDIM'].groupby(['image_id','model','t','eta'])[['S','Udiff']].mean().reset_index()
    summary=[]
    for metric,lo in [('S',0),('Udiff',.25)]:summary.extend(paired(forward,'eta',1,lo,['model','t'],[metric]))
    persist(out,'forward_averaged_eta_contrasts.json',summary)
    # Descriptive baseline contrast tertiles, fixed from input before grouping outcomes.
    selected=read(SOURCE/'resolved_design.json')['mechanistic_lesions']['A64']
    contrasts=pd.Series({lid:lesions[lid]['achieved_contrasts'][1] for lid in selected})
    q=np.quantile(contrasts,[1/3,2/3]);strata=pd.cut(contrasts,[-np.inf,*q,np.inf],labels=['low','middle','high'])
    d=mech[(mech.block=='E2')&(mech.model=='A64')].copy();d['stratum']=d.lesion_id.map(strata)
    desc=d.groupby(['stratum','t'],observed=True)[['S','Udiff','L']].mean().reset_index()
    persist(out,'contrast_tertiles_descriptive.json',dict(cutpoints=q.tolist(),counts=strata.value_counts().to_dict(),
                                                         ties_at_cutpoints=[int((contrasts==v).sum()) for v in q],
                                                         curves=desc.to_dict('records'),note='No stratum significance tests'))
    # SE-positive official-test subset overlaps the 40-image main cohort.
    e1=pd.read_parquet(out/'E1_image_auc.parquet');e1=e1[e1.image_id.str.split('_').str[1].astype(int)>=55]
    persist(out,'E1_official_test_subset.json',dict(note='Overlapping subset, not independent replication',
                                                   results=summarize(e1,['model','sampler'],['AUC'])))
    rings=pd.read_parquet(out/'ring_per_image.parquet');rings=rings[rings.block=='E3']
    ring_pairs=[]
    for metric,lo in [('S',0),('Udiff',.25)]:
        ring_pairs.extend(paired(rings,'eta',1,lo,['model','t','width','exclude_other_GT','threshold'],[metric]))
    persist(out,'ring_eta_paired.json',ring_pairs)
    mc=pd.DataFrame(read(out/'reverse_seed_MC_error.json'))
    persist(out,'reverse_seed_MC_summary.json',summarize(mc,['t','M'],['S_MC_SE','Udiff_MC_SE']))
    persist(out,'supplement_provenance.json',dict(state='complete',script_sha256=sha(__file__)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out)
