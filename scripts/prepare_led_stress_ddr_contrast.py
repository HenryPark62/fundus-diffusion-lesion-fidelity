"""Input-only qualification and frozen queue of the LED stress test and the DDR contrast experiment."""
import _pathfix
import csv, io, json, hashlib, zipfile
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
from inventory_ddr_archive import SplitReader
from run_main_evaluation import sha, read, atomic_json, contrast
from train_ddr_image_only import phash
from src.data.preprocessing import PreprocessingConfig, preprocess_image, apply_mask_geometry, render_image_canvas
from src.analysis.lesion_roi import extract_lesion_components, compute_fov_validity_mask, sample_control_roi
from src.analysis.counterfactual import construct_counterfactual, check_lesion_eligibility
from src.metrics.robust_contrast import local_ring
from src.utils import paths as paths_cfg

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/led_stress_ddr_contrast'
ANCHORS=[0,77,132,318,700]

def main():
 OUT.mkdir(exist_ok=True); (OUT/'inputs').mkdir(exist_ok=True)
 assert not (OUT/'plan_hashes.json').exists(), 'Frozen queue already exists'
 source=read(ROOT/'outputs/main_cohort/cohort_manifest.json')
 train=list(csv.DictReader((ROOT/'outputs/aptos_image_only_v1/manifest.csv').open(encoding='utf-8')))
 inv=read(ROOT/'outputs/ddr_inventory/official_DDR_inventory.json')
 images=[];lesions=[];audit=[];config=PreprocessingConfig()
 parts=sorted(paths_cfg.DDR_ARCHIVE_DIR.glob('DDR-dataset.zip.*'))
 with zipfile.ZipFile(SplitReader(parts)) as z:
  for index,r in enumerate(sorted([r for r in inv['mask_records'] if r['positive']],key=lambda r:r['path'])):
   iid=Path(r['path']).stem;prefix='DDR-dataset/lesion_segmentation/test/'
   ip=prefix+'image/'+iid+'.jpg'; data=z.read(ip);raw=np.array(Image.open(io.BytesIO(data)).convert('RGB'))
   x,geom=preprocess_image(raw,config); h=phash(render_image_canvas(raw,geom,config))
   matches=[a['image_id'] for a in train if (h^int(a['phash'])).bit_count()<=4 or a['image_id']==iid]
   audit.append(dict(image_id=iid,phash=str(h),aptos_train_or_val_matches=matches,source_sha256=hashlib.sha256(data).hexdigest()))
   if matches:continue
   fov=compute_fov_validity_mask(raw,geom);forbidden=np.zeros(x.shape[:2],bool);masks={};provenance={}
   for lt in ['EX','HE','MA','SE']:
    path=prefix+'label/'+lt+'/'+iid+'.tif';b=z.read(path);m=np.array(Image.open(io.BytesIO(b)))
    assert m.shape[:2]==raw.shape[:2], (iid,lt,m.shape,raw.shape)
    if m.ndim==3:m=np.any(m>0,axis=-1)
    masks[lt]=m;forbidden|=apply_mask_geometry(m,geom).astype(bool)
    provenance[lt]=dict(member=path,sha256=hashlib.sha256(b).hexdigest())
   image_id='DDR_'+iid;cache=OUT/'inputs'/f'{image_id}.npz'
   np.savez_compressed(cache,x=x.astype(np.float32),fov=fov,forbidden=forbidden)
   images.append(dict(image_id=image_id,seed_index=100+index,cache=str(cache.resolve()),cache_sha256=sha(cache),source_member=ip,source_sha256=hashlib.sha256(data).hexdigest(),mask_sources=provenance))
   components,_=extract_lesion_components(image_id,masks['SE'],raw,config,roi_padding=6)
   for c in components:
    item=dict(image_id=image_id,lesion_id=c.lesion_id,original_label=c.original_label,processed_area_px=c.processed_area_px or 0,recoverability_eligible=False,contrast_eligible=False,reason=c.exclusion_reason)
    lesions.append(item)
    if c.excluded:continue
    mask=c.processed_mask;ring=local_ring(mask,6);box=c.roi_bbox
    control=sample_control_roi((box[1]-box[0],box[3]-box[2]),x,forbidden,fov,float(x[ring].mean()),rng=np.random.default_rng(5000000+(100+index)*100000+c.original_label))
    item.update(roi_bbox=list(box),control_box=list(control) if control else None)
    ok,reason=check_lesion_eligibility(mask,forbidden&~mask,fov,control,ring_dilation_px=6,min_ring_pixels_in_fov=20,max_other_lesion_ring_fraction=.5)
    item['reason']=reason
    if not ok or c.processed_area_px<5:continue
    cs=[];locality=[];identity=0
    for lam in [.5,1.,1.5]:
     cf,_=construct_counterfactual(x,mask,lam,ring_dilation_px=6,blend_width_px=2)
     cs.append(contrast(cf,mask,ring));outside=~binary_dilation(mask,iterations=4)
     locality.append(float(np.max(np.abs(cf[outside]-x[outside]))))
     if lam==1:identity=float(np.max(np.abs(cf-x)))
    corr=float(np.corrcoef([.5,1,1.5],cs)[0,1]) if np.ptp(cs)>0 else 0
    ok=bool(abs(corr)>=.8 and abs(cs[2]-cs[0])>=1e-4 and identity<=1e-6 and max(locality)<=1e-6)
    item.update(contrast_eligible=ok,recoverability_eligible=True,achieved_contrasts=cs,contrast_correlation=corr,lambda1_max_error=identity,max_outside_error=max(locality),reason='eligible' if ok else 'input_qc_failed')
    p=OUT/'inputs'/f'{c.lesion_id}_mask.npz';np.savez_compressed(p,mask=mask)
    item.update(mask_cache=str(p.resolve()),mask_cache_sha256=sha(p))
   print(json.dumps(dict(audited=index+1,total=42,image_id=image_id)),flush=True)
 candidates=[]
 for iid in sorted({l['image_id'] for l in lesions if l['contrast_eligible']}):
  ls=[l for l in lesions if l['image_id']==iid and l['contrast_eligible']];median=np.median([l['processed_area_px'] for l in ls])
  candidates.append(min(ls,key=lambda l:(abs(l['processed_area_px']-median),l['original_label']))['lesion_id'])
 assert len(candidates)>=14, 'Insufficient eligible DDR images; revise explicitly'
 # Fixed seeded random subset; no reconstruction outcomes enter selection.
 selected=sorted(np.random.default_rng(20261108).choice(sorted(candidates),14,replace=False).tolist())
 public=source['sentinel_official_test_one_per_image']; assert len(public)==14
 atomic_json(OUT/'qualification.json',dict(official_SE_positive=42,official_geometry_and_CRC_checked=len(images),overlap_audit=audit,eligible_DDR_images=len(candidates),selected_DDR=selected,selected_IDRiD=public,public_model=dict(name='LED',parameters=113676675,training='EyeQ official training Good subset per paper; exact released-weight image manifest unavailable',paper='https://arxiv.org/html/2303.04603',weights='https://github.com/QtacierP/LED/releases/download/weights/led.bin',overlap='Cannot fully audit released checkpoint training overlap',sampling='native t800 initial noise + eta0 DDIM41; not fixed-latent DDPM reverse uncertainty')))
 cohort=dict(images=source['images']+images,lesions=source['lesions']+lesions)
 atomic_json(OUT/'cohort.json',cohort)
 ims={i['image_id']:i for i in cohort['images']};ls={l['lesion_id']:l for l in cohort['lesions']};jobs=[]
 def add(block,model,iid,lid,t,lam,rev):
  j=dict(first_block=block,model=model,image_id=iid,lesion_id=lid,t=t,**{'lambda':lam},forward_index=0,forward_seed=1000000+ims[iid]['seed_index']*100000+t*100,reverse_seed=20000000+rev,reverse_index=rev,num_steps=min(t+1,100))
  j['job_id']=hashlib.sha256(json.dumps(j,sort_keys=True).encode()).hexdigest()[:24];jobs.append(j)
 grid=read(ROOT/'outputs/main_evaluation/resolved_design.json')['t_grid']
 for iid in sorted({l['image_id'] for l in source['lesions'] if l['recoverability_eligible']}):
  for t in grid:add('LED_recoverability','LED',iid,None,t,1.,0)
 for block,model,chosen in [('LED_contrast','LED',public),('DDR_contrast','A64',selected)]:
  for lid in chosen:
   for t in ANCHORS:
    for lam in [.5,1.,1.5]:
     for rev in range(1 if model=='A64' and t==0 else 16):add(block,model,ls[lid]['image_id'],lid,t,lam,rev)
 assert len(jobs)==6650 and len({j['job_id'] for j in jobs})==len(jobs)
 (OUT/'jobs.jsonl').write_text(''.join(json.dumps(j)+'\n' for j in jobs),encoding='utf-8')
 # GPU-time planning only. The two timing files came from a separate timing pilot of the published run
 # (not part of the code release); without them the estimate is left empty.
 timing=ROOT/'outputs/ddr_inventory'
 if (timing/'own_model_timing_samples.json').exists() and (timing/'public_timing_pilot.json').exists():
  rates=read(timing/'own_model_timing_samples.json')
  rates={r['t']:r['mean_seconds'] for r in rates if r['block']=='E2' and r['model']=='A64' and r['sampler']=='ddpm'}
  pilot=read(timing/'public_timing_pilot.json')
  led=float(np.median([r['seconds'] for r in pilot['measurements'] if r['model']=='led']))
  seconds=sum(led if j['model']=='LED' else rates[j['t']] for j in jobs)
 else:
  rates={};led=None;seconds=float('nan')
 atomic_json(OUT/'volume.json',dict(total=len(jobs),blocks=dict(Counter(j['first_block'] for j in jobs)),gpu_hours=seconds/3600 if seconds==seconds else None,planning_hours=[seconds/3600,seconds*1.25/3600] if seconds==seconds else None,led_seconds=led,DDR_seconds_by_t=rates,removed=['Other public models','New DDR full recoverability rerun','Additional forward draws','M32/M64 extension','Step sweeps','New training'],status='Frozen reduced supplementary queue; not a power calculation'))
 # LED adapter settings (configs/led_adapter.json); repository and weights from LED_REPO / LED_CKPT.
 cfg=read(ROOT/'configs/led_adapter.json')
 cfg['baseline_models']['led'].update(repo=str(paths_cfg.LED_REPO),checkpoint=str(paths_cfg.LED_CKPT))
 atomic_json(OUT/'public_config.json',cfg)
 plan=dict(anchors=ANCHORS,lambda_levels=[.5,1,1.5],M=16,forward_draws=1,selection_seed=20261108,primary_supplementary_endpoint='Per-image contrast sensitivity S at t318; also report all five anchors. No five-point AUC claim.',public_recoverability='40 images, all eligible lesions,14t,one forward and one native seed; image bootstrap descriptive AUC',uncertainty='LED native-initialization variability is separate from A64 reverse-seed Udiff',inference='Image bootstrap 20000 seed20261108,95%CI; supplementary descriptive, not new primary family; do not infer equivalence or generalization to all models',DDR_sampling='Random14 of input-QC eligible images; nearest median lesion per image',failure='Stop on invalid or nonfinite outputs; never replace cohort based on outcome')
 atomic_json(OUT/'design.json',plan)
 paths=[OUT/n for n in ['cohort.json','qualification.json','jobs.jsonl','volume.json','public_config.json','design.json']]
 paths += [Path(__file__),ROOT/'scripts/run_led_stress_ddr_contrast.py',ROOT/'scripts/run_main_evaluation.py',ROOT/'scripts/train_aptos_image_only.py',ROOT/'scripts/train_ddr_image_only.py']
 paths += list((ROOT/'src').rglob('*.py'))+list((paths_cfg.LED_REPO/'led').rglob('*.py'))+list((paths_cfg.LED_REPO/'led').rglob('*.yaml'))
 paths += [Path(cfg['baseline_models']['led']['checkpoint']),ROOT/'outputs/main_cohort/frozen_models.json',ROOT/'outputs/main_cohort/models/A64_best.pt']
 atomic_json(OUT/'plan_hashes.json',{str(p.resolve()):sha(p) for p in paths})
 print(json.dumps(read(OUT/'volume.json')),flush=True)

if __name__=='__main__':main()
