"""CPU-only IDRiD annotation audit. No reconstruction outcomes are consulted."""
import _pathfix
import csv,json,hashlib,os
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
from src.data.idrid_dataset import discover_mask,load_image_array,load_mask_array
from src.data.preprocessing import PreprocessingConfig,preprocess_image,apply_mask_geometry
from src.analysis.schema import SplitName,LesionType
from src.analysis.lesion_roi import extract_lesion_components,compute_fov_validity_mask,sample_control_roi
from src.analysis.counterfactual import construct_counterfactual,check_lesion_eligibility
from src.metrics.robust_contrast import MedianDifferenceContrast,local_ring
from src.utils.io_utils import load_yaml
from src.utils import paths

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/main_cohort'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(name,value):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def main():
    OUT.mkdir(exist_ok=True);(OUT/'inputs').mkdir(exist_ok=True)
    assert not (OUT/'cohort_manifest.json').exists(),'Preserve existing audit; version changes explicitly'
    rows=list(csv.DictReader((ROOT/'outputs/data_qc/idrid_ma_manifest.csv').open(encoding='utf-8')))
    assert len(rows)==81 and len({r['image_id'] for r in rows})==81
    cfg=load_yaml(ROOT/'configs/data/idrid.yaml');root=paths.IDRID_SEG_DIR
    config=PreprocessingConfig(**cfg['preprocessing']); metric=MedianDifferenceContrast(ring_dilation_px=6)
    # Preserve the old official test indexing; append original training images.
    order=sorted(rows,key=lambda r:(int(r['image_id'].split('_')[-1])<55,r['image_id']))
    images=[];lesions=[]
    for index,row in enumerate(order):
        iid=row['image_id'];nid=int(iid.split('_')[-1]);split=SplitName.TEST if nid>=55 else SplitName.TRAIN
        raw=load_image_array(row['image_path']);x,geom=preprocess_image(raw,config)
        fov=compute_fov_validity_mask(raw,geom);forbidden=np.zeros(x.shape[:2],dtype=bool)
        masks={};mask_provenance={}
        for lt in LesionType:
            path=discover_mask(root,split,lt,nid)
            if path is not None:
                masks[lt]=load_mask_array(path)
                forbidden |= apply_mask_geometry(masks[lt],geom).astype(bool)
                mask_provenance[lt.value]={'path':str(path),'sha256':sha(path)}
        cache=OUT/'inputs'/f'{iid}.npz'
        np.savez_compressed(cache,x=x.astype(np.float32),fov=fov,forbidden=forbidden)
        image={'image_id':iid,'seed_index':index,'official_split':split.value,'source_path':row['image_path'],
               'source_sha256':sha(row['image_path']),'mask_sources':mask_provenance,'cache':str(cache.resolve()),'cache_sha256':sha(cache),'fov_pixels':int(fov.sum())}
        images.append(image)
        components=[]
        if LesionType.SOFT_EXUDATES in masks:
            components,_=extract_lesion_components(iid,masks[LesionType.SOFT_EXUDATES],raw,config,roi_padding=6)
        for c in components:
            item={'image_id':iid,'lesion_id':c.lesion_id,'original_label':c.original_label,'processed_area_px':c.processed_area_px or 0,'original_area_px':c.original_area_px,'recoverability_eligible':False,'contrast_eligible':False,'reason':c.exclusion_reason}
            lesions.append(item)
            if c.excluded:continue
            mask=c.processed_mask;ring=local_ring(mask,6);other=forbidden & ~mask
            box=c.roi_bbox
            control=sample_control_roi((box[1]-box[0],box[3]-box[2]),x,forbidden,fov,float(x[ring].mean()),rng=np.random.default_rng(5000000+index*100000+c.original_label))
            item.update(roi_bbox=list(box),control_box=list(control) if control else None,area_fraction_image=float(mask.sum()/mask.size),area_fraction_fov=float(mask.sum()/max(1,fov.sum())))
            item['recoverability_eligible']=bool(c.processed_area_px>=5 and control is not None)
            ok,reason=check_lesion_eligibility(mask,other,fov,control,ring_dilation_px=6,min_ring_pixels_in_fov=20,max_other_lesion_ring_fraction=.5)
            ok=bool(ok and c.processed_area_px>=5)
            item['reason']=reason if c.processed_area_px>=5 else 'less_than_5_processed_pixels'
            if not ok:continue
            cs=[];locality=[];identity=None
            for lam in (.5,1.,1.5):
                cf,_=construct_counterfactual(x,mask,lam,ring_dilation_px=6,blend_width_px=2)
                cs.append(float(metric.compute(cf,mask)))
                outside=~binary_dilation(mask,iterations=4)
                locality.append(float(np.max(np.abs(cf[outside]-x[outside]))) if outside.any() else 0.)
                if lam==1:identity=float(np.max(np.abs(cf-x)))
            corr=float(np.corrcoef([.5,1.,1.5],cs)[0,1]) if np.ptp(cs)>0 else None
            valid=bool(corr is not None and abs(corr)>=.8 and abs(cs[2]-cs[0])>=1e-4 and identity<=1e-6 and max(locality)<=1e-6)
            item.update(achieved_contrasts=cs,contrast_correlation=corr,lambda1_max_error=identity,max_outside_error=max(locality),contrast_eligible=valid,reason='eligible' if valid else 'input_qc_failed')
            mpath=OUT/'inputs'/f'{c.lesion_id}_mask.npz';np.savez_compressed(mpath,mask=mask)
            item.update(mask_cache=str(mpath.resolve()),mask_cache_sha256=sha(mpath))
        # Recoverability masks must be retained even if contrast QC fails earlier.
        for c in components:
            item=next(v for v in lesions if v['lesion_id']==c.lesion_id)
            if item['recoverability_eligible'] and 'mask_cache' not in item:
                p=OUT/'inputs'/f'{c.lesion_id}_mask.npz';np.savez_compressed(p,mask=c.processed_mask)
                item.update(mask_cache=str(p.resolve()),mask_cache_sha256=sha(p))
        save('cohort_progress.json',{'state':'auditing','images_completed':len(images),'total_images':81})
    contrast=[v for v in lesions if v['contrast_eligible']]
    mechanistic=[]
    for iid in sorted({v['image_id'] for v in contrast}):
        candidates=[v for v in contrast if v['image_id']==iid];median=np.median([v['processed_area_px'] for v in candidates])
        mechanistic.append(min(candidates,key=lambda v:(abs(v['processed_area_px']-median),v['original_label']))['lesion_id'])
    sentinel=[v for v in mechanistic if int(v.split('_')[1])>=55]
    payload={'images':images,'lesions':lesions,'mechanistic_one_per_image':mechanistic,'sentinel_official_test_one_per_image':sentinel,'eligibility_uses':'input annotations and manipulation QC only; no model outputs','threshold_note':'1e-4 contrast denominator is an operational numerical cutoff, not clinical threshold'}
    save('cohort_manifest.json',payload)
    summary={'images':len(images),'se_annotated_images':len({v['image_id'] for v in lesions}),'recoverability_lesions':sum(v['recoverability_eligible'] for v in lesions),'recoverability_images':len({v['image_id'] for v in lesions if v['recoverability_eligible']}),'contrast_lesions':len(contrast),'contrast_images':len({v['image_id'] for v in contrast}),'sentinel_lesions':len(sentinel),'manifest_sha256':sha(OUT/'cohort_manifest.json'),'source_script_sha256':sha(__file__)}
    summary.update(mechanistic_lesions=len(mechanistic),mechanistic_images=len(mechanistic))
    save('cohort_summary.json',summary);save('cohort_progress.json',{'state':'complete',**summary});print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
