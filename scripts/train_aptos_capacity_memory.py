"""Matched APTOS capacity training. Fresh isolated runs, 100 epochs, effective batch 4."""
from train_aptos_image_only import *
import train_aptos_image_only as original
import shutil
from capacity_memory import enable_recomputation

WIDTH = 32
BATCH = 2
MICRO_STEPS = 2
MAX_UPDATES = 77175
ACCUM = 4
WORKERS = 2
BASE = ROOT / "outputs/aptos_capacity_v3"
PLAN = BASE / "TRAINING_PROTOCOL.md"  # optional protocol document; hashed into provenance if present
# SHA-256 of the APTOS manifest used for the published models. A new preparation on another machine
# gives a different hash because the manifest stores local file paths.
PUBLISHED_MANIFEST_SHA256 = "6b836848e4c23b953590905df379a368749acbe96217c963ab1f166dfb9a3cc8"

def train(wait=False):
    audit = json.loads((OUT / "audit.json").read_text(encoding="utf-8"))
    release = json.loads((OUT / "release_checks.json").read_text(encoding="utf-8"))
    assert release["passed"] and release["manifest_sha256"] == audit["manifest_sha256"] == digest(OUT / "manifest.csv")
    assert torch.cuda.is_available(), "CUDA is required for full training"
    provenance = {"runner_sha256":digest(__file__),"helper_sha256":digest(ROOT / "scripts/train_ddr_image_only.py"),
                  "plan_sha256":paths_cfg.digest_if_exists(PLAN, digest),"manifest_sha256":audit["manifest_sha256"],
                  "seed":SEED,"max_update_attempts":MAX_UPDATES,"effective_batch":ACCUM,"num_workers":WORKERS,
                  "activation_recomputation":"ResBlock nonreentrant preserve_rng_state", "memory_helper_sha256":digest(ROOT / "scripts/capacity_memory.py"),
                  "torch":torch.__version__,"cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(0),
                  "initialized_from":"fresh random initialization for matched capacity comparison", "base_channels":WIDTH, "physical_batch":BATCH, "accumulation_steps":MICRO_STEPS, "memory_fraction":.75,"source":"official APTOS competition archive"}
    provenance["module_hashes"] = {name:digest(ROOT / name) for name in
         ("src/diffusion/unet.py","src/diffusion/training.py","src/diffusion/schedules.py",
          "src/data/preprocessing.py","src/data/augmentation.py","src/utils/seed.py")}
    path = OUT / "training_provenance.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == provenance,"Frozen training provenance changed"
    else:write_json(path,provenance)
    while torch.cuda.mem_get_info()[0] < 5*1024**3:
        write_json(OUT / "status.json",{"state":"waiting_for_gpu","free_gib":torch.cuda.mem_get_info()[0]/1024**3})
        if not wait:raise RuntimeError("GPU busy; pass --wait")
        time.sleep(30)
    torch.set_num_threads(2); torch.cuda.set_per_process_memory_fraction(.75); set_global_seed(SEED)
    config = UNetConfig(image_size=512,base_channels=WIDTH,channel_multipliers=(1,2,4),attention_resolutions=(128,),time_embedding_dim=128)
    write_json(OUT / "resolved_config.json",{"model":asdict(config),"preprocessing":audit["preprocessing"],
        "augmentation":asdict(AugmentationConfig()),"training":{"max_update_attempts":MAX_UPDATES,"seed":SEED,
        "activation_recomputation":"ResBlock nonreentrant preserve_rng_state","microbatch":BATCH,"accumulation":MICRO_STEPS,"effective_batch":ACCUM,"target_epochs":100,"memory_fraction":.75,"workers":WORKERS,"prefetch_factor":2,"learning_rate":.0002,
        "weight_decay":0,"grad_clip":1,"amp":True,"lr_schedule":"cosine","checkpoint_every":250,
        "validation_every":1000,"validation_scope":"all validation images","validation_timesteps":[23,132,427,999]},
        "diffusion":{"schedule":"linear","T":1000,"beta_start":.0001,"beta_end":.02},"counts":audit["counts"]})
    model = enable_recomputation(efficient(UNet(config))).cuda()
    optimizer = torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,MAX_UPDATES)
    scaler = torch.amp.GradScaler("cuda")
    schedule = build_schedule("linear",num_timesteps=1000,beta_start=.0001,beta_end=.02)
    rows = list(csv.DictReader((OUT / "manifest.csv").open(encoding="utf-8")))
    training = [r for r in rows if r["split"]=="train"]
    validation = sorted([r for r in rows if r["split"]=="val"],key=lambda r:r["image_id"])
    write_json(OUT / "checkpoint_validation_ids.json",[r["image_id"] for r in validation])
    ckpt_dir = OUT / "checkpoints"; ckpt_dir.mkdir(exist_ok=True)
    start,best,overflow_count = 0,float("inf"),0
    last = ckpt_dir / "last.pt"
    if last.exists():
        state = torch.load(last,map_location="cpu",weights_only=False)
        assert state["manifest_sha256"] == audit["manifest_sha256"]
        model.load_state_dict(state["model_state_dict"]); optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"]); scaler.load_state_dict(state["scaler_state_dict"])
        torch.set_rng_state(state["torch_rng_state"]); torch.cuda.set_rng_state_all(state["cuda_rng_state"])
        start,best,overflow_count = state["update"],state["best_val_loss"],state.get("overflow_count",0)
    def checkpoint(update,path):
        state = {"epoch":update*ACCUM//len(training),"update":update,"model_state_dict":model.state_dict(),
                 "optimizer_state_dict":optimizer.state_dict(),"scheduler_state_dict":scheduler.state_dict(),
                 "scaler_state_dict":scaler.state_dict(),"torch_rng_state":torch.get_rng_state(),
                 "cuda_rng_state":torch.cuda.get_rng_state_all(),"unet_config":asdict(config),
                 "best_val_loss":best,"overflow_count":overflow_count,"manifest_sha256":audit["manifest_sha256"],
                 "training_dataset":"APTOS official matched capacity v2","param_count":sum(p.numel() for p in model.parameters())}
        temp = path.with_suffix(".tmp"); torch.save(state,temp); temp.replace(path)
    loader = DataLoader(ExposureDataset(training),batch_size=BATCH,sampler=range(start*ACCUM,MAX_UPDATES*ACCUM),
                        num_workers=WORKERS,pin_memory=True,persistent_workers=True,prefetch_factor=2,
                        worker_init_fn=worker_init,generator=torch.Generator().manual_seed(SEED+900))
    iterator = iter(loader)
    started = time.time()
    try:
        for update in range(start,MAX_UPDATES):
            model.train(); optimizer.zero_grad(set_to_none=True); loss_value = 0.
            for micro in range(MICRO_STEPS):
                x = next(iterator).cuda(non_blocking=True)
                ts, noises = [], []
                for offset in range(BATCH):
                    exposure = update*ACCUM+micro*BATCH+offset
                    gen = torch.Generator(device="cuda").manual_seed(10000000+exposure)
                    ts.append(torch.randint(0,1000,(1,),device="cuda",generator=gen))
                    noises.append(torch.randn(x[offset:offset+1].shape,device="cuda",generator=gen))
                t,noise = torch.cat(ts),torch.cat(noises)
                a_bar = schedule.alphas_cumprod().to(x.device)[t].view(-1,1,1,1)
                xt = a_bar.sqrt()*x+(1-a_bar).sqrt()*noise
                with torch.autocast("cuda",dtype=torch.float16):loss = F.mse_loss(model(xt,t),noise)
                if not torch.isfinite(loss):raise RuntimeError("Nonfinite training loss")
                scaler.scale(loss/MICRO_STEPS).backward(); loss_value += loss.item()/MICRO_STEPS
            scaler.unscale_(optimizer)
            # GradScaler has recorded nonfinite gradients during unscale_ and
            # must be allowed to skip the step and reduce its loss scale.
            # Check the norm without mutating gradients before that decision.
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            grad_norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))
            if torch.isfinite(grad_norm):
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            elif all(torch.isfinite(g).all().item() for g in grads):
                raise RuntimeError("Gradient norm overflow with finite gradients; cannot safely clip")
            old_scale = scaler.get_scale(); scaler.step(optimizer); scaler.update()
            if scaler.get_scale() >= old_scale:scheduler.step()
            else:overflow_count += 1
            completed = update+1; val_loss = None
            if completed%1000 == 0 or completed==MAX_UPDATES:
                write_json(OUT / "status.json",{"state":"validating","update":completed,"validation_images":len(validation)})
                model.eval(); losses=[]
                with torch.random.fork_rng(devices=[0]),torch.inference_mode():
                    for i,row in enumerate(validation):
                        image = np.load(row["cache_path"],allow_pickle=False)
                        x = torch.from_numpy(image.copy()).permute(2,0,1).float().unsqueeze(0).cuda()/127.5-1
                        for timestep in (23,132,427,999):
                            torch.manual_seed(500000+i*1000+timestep)
                            t = torch.tensor([timestep],device="cuda"); xt,noise = add_noise_batch(x,t,schedule)
                            with torch.autocast("cuda",dtype=torch.float16):losses.append(F.mse_loss(model(xt,t),noise).item())
                val_loss = float(np.mean(losses))
                if not math.isfinite(val_loss):raise RuntimeError("Nonfinite validation loss")
                with (OUT / "validation_history.jsonl").open("a",encoding="utf-8") as f:
                    f.write(json.dumps({"update":completed,"val_loss":val_loss,"images":len(validation)})+"\n")
                if val_loss<best:best=val_loss; checkpoint(completed,ckpt_dir / "best.pt")
            if completed==1 or completed%250==0 or completed==MAX_UPDATES:checkpoint(completed,last)
            if completed==start+1 or completed%10==0:
                status = {"state":"training","update":completed,"max_updates":MAX_UPDATES,"train_loss":loss_value,
                          "best_val_loss":best if math.isfinite(best) else None,"validation_loss":val_loss,
                          "elapsed_seconds":time.time()-started,"session_start_update":start,"num_workers":WORKERS,"physical_batch":BATCH,"accumulation_steps":MICRO_STEPS,"completed_epochs":completed*ACCUM/len(training),
                          "overflow_count":overflow_count,"peak_allocated_gib":torch.cuda.max_memory_allocated()/1024**3,"reserved_gib":torch.cuda.memory_reserved()/1024**3,"device_free_gib":torch.cuda.mem_get_info()[0]/1024**3}
                write_json(OUT / "status.json",status); print(json.dumps(status),flush=True)
        write_json(OUT / "status.json",{"state":"training_complete","update":MAX_UPDATES,"best_val_loss":best,"evaluation_state":"not_started"})
    except Exception as exc:
        write_json(OUT / "status.json",{"state":"failed","error":repr(exc),"last_checkpoint":str(last)})
        raise


def main():
    global WIDTH,BATCH,MICRO_STEPS,OUT
    parser=argparse.ArgumentParser()
    parser.add_argument("--width",type=int,choices=[32,64],required=True)
    args=parser.parse_args()
    WIDTH=args.width; BATCH=2; MICRO_STEPS=ACCUM//BATCH
    OUT=BASE / f"A{WIDTH}"
    OUT.mkdir(parents=True,exist_ok=True)
    for name in ("audit.json","release_checks.json","manifest.csv"):
        source=original.OUT/name; dest=OUT/name
        if dest.exists():assert digest(dest)==digest(source)
        else:shutil.copy2(source,dest)
    if digest(OUT/"manifest.csv")!=PUBLISHED_MANIFEST_SHA256:
        print("note: APTOS manifest differs from the published run (expected when data paths differ)",flush=True)
    original.MAX_UPDATES=MAX_UPDATES
    try:train(wait=False)
    except Exception as exc:
        write_json(OUT/"status.json",{"state":"failed","error":repr(exc)})
        raise

if __name__=="__main__":main()
