"""CPU-only job planning of the main evaluation. Does not run model inference."""
from pathlib import Path
import hashlib
import json
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'outputs/main_cohort'
OUT = ROOT / 'outputs/main_evaluation'

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(p, value):
    p.write_text(json.dumps(value, ensure_ascii=True, indent=2)+'\n', encoding='utf-8')

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cohort = read(OLD/'cohort_manifest.json')
    # resolved_design.json of main_cohort was written by hand for the published run;
    # configs/main_cohort_design.json is a copy (only t_grid is used here).
    v1_design = OLD/'resolved_design.json'
    inherited = read(v1_design if v1_design.exists() else ROOT/'configs/main_cohort_design.json')
    frozen = {m['model']: m for m in read(OLD/'frozen_models.json')}
    images = {r['image_id']: r for r in cohort['images']}
    lesions = {r['lesion_id']: r for r in cohort['lesions']}
    positive = {r['image_id'] for r in lesions.values() if r['recoverability_eligible']}
    all_ids = cohort['mechanistic_one_per_image']
    sentinel = cohort['sentinel_official_test_one_per_image']
    assert len(images)==81 and len(positive)==40 and len(all_ids)==40 and len(sentinel)==14
    assert set(sentinel) <= set(all_ids)
    grid = inherited['t_grid']
    design = {
        'version':'main_evaluation_v2', 'status':'configured_not_executing',
        'amends':'main_cohort',
        'main_model':'A64', 'capacity_comparator':'A32',
        'e1_models':['A32','A64'], 'mechanistic_lesions':{'A64':all_ids,'A32':sentinel},
        'capacity_estimand':'paired A64-minus-A32 on the identical 14-image subset only',
        't_grid':grid, 'eta_t':[77,318], 'eta':[0,.25,.5,.75,1],
        'lambda':[.5,1,1.5], 'M_ddpm':16, 'M_positive_eta':8,
        'e1':'both samplers forward0 on81; DDPM additional forward1..4 on40 SE-positive images',
        'robustness_model':'A64', 'robustness_lesions':sentinel,
        'forward_sensitivity_indices':[0,1,2],
        'forward_sensitivity':'DDPM full14t M16 and DDIM all5eta at77/318; prefix0 reused',
        'reverse_sensitivity':{'t':[77,318], 'nested_M':[8,16,32], 'forward':0},
        'step_sensitivity':{'t':[132,318,700], 'caps':[100,'full'], 'eta':[0,1], 'M':[1,8], 'forward':0},
        'ring_sensitivity':{'widths':[4,6,8], 'other_GT':['include','exclude'], 'new_inference':False},
        'precision':'float32', 'inference_batch':1, 'dropout':False,
        'seed_rules':{'forward':'1000000 + seed_index*100000 + t*100 + forward_index',
                      'reverse':'20000000 + reverse_index', 't0':'one deterministic output; not repeated independent samples'},
        'primary_family':{'model':'A64', 'endpoints':['DDPM recoverability AUC','S(eta1)-S(eta0) at318','Udiff(eta1)-Udiff(eta.25) at318'],
                          'size':3,'bootstrap_unit':'image','resamples':20000,'seed':20261023,
                          'simultaneous_percentile_quantiles':[.05/6,1-.05/6]},
        'secondary':'A32 endpoints, paired capacity differences, t77 and all robustness; descriptive95pct intervals',
        'mixed_effects':'image random intercept only; one selected lesion/image makes image and lesion intercepts redundant',
        'lambda1_cross_block_reuse':False,
        'reuse_note':'No edited-to-original reuse until exact full-input identity and seed/output validation; conservative job count',
        'automatic_inference_enabled':False,
        'pending_required':['public pretrained checkpoint mechanism qualification','DDR official image/GT mapping and new-model external replication'],
        'pending_clinical':'reader unavailable; recruitment required; no clinical validation claim',
        'not_required_now':['new training seeds','M64','cap250','all-model all-forward factorial','full public-model quality rerun','new clinical acquisition/DC experiment'],
        # Protocol document of the published run (not part of the code release); None when absent.
        'inherited_method_reference':str((OLD/'PROTOCOL_KR.md').resolve()) if (OLD/'PROTOCOL_KR.md').exists() else None,
        'inherited_method_sha256':sha(OLD/'PROTOCOL_KR.md') if (OLD/'PROTOCOL_KR.md').exists() else None,
        'cohort_manifest_sha256':sha(OLD/'cohort_manifest.json'),
        'checkpoint_sha256':{k:v['sha256'] for k,v in frozen.items()},
        'start_gates':['metric/averaging tests','exact seed/CRN tests','resume/idempotency tests','input and model hashes','output storage/finite checks'],
    }
    jobs = {}
    def add(block, model, image_id, lesion_id, lam, t, f, sampler, eta, r, cap=100):
        steps=t+1 if cap=='full' else min(t+1,cap)
        # At t0 no reverse noise is injected in either sampler.
        if t==0:r=0
        forward=1000000+images[image_id]['seed_index']*100000+t*100+f
        key=(model,image_id,lesion_id,lam,t,forward,sampler,eta,r,steps)
        if key not in jobs:
            jobs[key]={'model':model,'checkpoint_sha256':frozen[model]['sha256'],
                       'image_id':image_id,'lesion_id':lesion_id,'lambda':lam,'t':t,
                       'forward_index':f,'forward_seed':forward,'reverse_seed':20000000+r,
                       'sampler':sampler,'eta':eta,'num_steps':steps,
                       'precision':'float32','first_block':block,'used_by':[]}
        if block not in jobs[key]['used_by']:jobs[key]['used_by'].append(block)
    for model in ['A32','A64']:
        for iid in images:
            for t in grid:
                for sampler,eta in [('ddpm',None),('ddim',0)]:
                    fs=range(5) if sampler=='ddpm' and iid in positive else [0]
                    for f in fs:add('E1',model,iid,None,1,t,f,sampler,eta,f)
    def mech(block, model, ids, times, forwards, sampler, eta, repeats, cap=100):
        for lid in ids:
            for lam in [.5,1,1.5]:
                for t in times:
                    for f in forwards:
                        for r in range(repeats):add(block,model,lesions[lid]['image_id'],lid,lam,t,f,sampler,eta,r,cap)
    for model,ids in design['mechanistic_lesions'].items():
        mech('E2',model,ids,grid,[0],'ddpm',None,16)
        for eta in design['eta']:mech('E3',model,ids,[77,318],[0],'ddim',eta,1 if eta==0 else 8)
    mech('R_M32','A64',sentinel,[77,318],[0],'ddpm',None,32)
    mech('R_forward_DDPM','A64',sentinel,grid,[0,1,2],'ddpm',None,16)
    for eta in design['eta']:mech('R_forward_DDIM','A64',sentinel,[77,318],[0,1,2],'ddim',eta,1 if eta==0 else 8)
    for cap in [100,'full']:
        for eta in [0,1]:mech('R_steps','A64',sentinel,[132,318,700],[0],'ddim',eta,1 if eta==0 else 8,cap)
    rates=read(OLD/'volume_and_timing.json')['rates']
    counts=Counter(); nfe=Counter(); hours=Counter(); upper=Counter()
    rows=[]
    for key,j in jobs.items():
        j['job_id']=hashlib.sha256(json.dumps(key,separators=(',',':')).encode()).hexdigest()
        rows.append(j);b=j['first_block'];counts[b]+=1;nfe[b]+=j['num_steps']
        hours[b]+=j['num_steps']*rates[j['model']]['median_seconds_per_nfe']/3600
        upper[b]+=j['num_steps']*rates[j['model']]['max_observed_seconds_per_nfe']*1.25/3600
    assert len({r['job_id'] for r in rows})==len(rows)
    assert counts['E1']==9016
    assert all(r['reverse_seed']==20000000 for r in rows if r['t']==0)
    assert {r['lesion_id'] for r in rows if r['model']=='A32' and r['lesion_id']}==set(sentinel)
    save(OUT/'resolved_design.json',design)
    with (OUT/'jobs.jsonl').open('w',encoding='utf-8') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=True,separators=(',',':'))+'\n')
    blocks={b:{'new_jobs':counts[b],'nfe':nfe[b],'estimated_gpu_hours':hours[b],
               'conservative_gpu_hours':upper[b]} for b in counts}
    save(OUT/'volume.json',{'blocks':blocks,'total_jobs':len(rows),'estimated_gpu_hours':sum(hours.values()),
                         'conservative_gpu_hours':sum(upper.values()),
                         'excluded':'pending public pretrained, DDR, clinical reader; CPU analysis and IO overhead',
                         'basis':'existing APTOS validation FP32 batch1 pilot; not full evaluation timing'})
    if (OLD/'design_notes.json').exists():
        save(OUT/'inherited_design_notes.json',read(OLD/'design_notes.json'))
    save(OUT/'planner_validation.json',{'state':'passed','unique_jobs':True,'t0_deduplicated':True,
         'matched_capacity_subset':True,'model_inference_executed':False,'evaluation_runner_validated':False})
    paths=[OUT/'resolved_design.json',OUT/'jobs.jsonl',OUT/'volume.json',OUT/'PROTOCOL_KR.md',Path(__file__)]
    save(OUT/'plan_hashes.json',{str(p.resolve()):sha(p) for p in paths if p.exists()})
    print(json.dumps({'blocks':blocks,'total_jobs':len(rows),'hours':sum(hours.values())},indent=2))

if __name__=='__main__':main()
