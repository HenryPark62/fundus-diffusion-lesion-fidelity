"""Check that activation recomputation (capacity_memory.py, used for A64 training) leaves the U-Net output
unchanged and the gradients equal within tolerance, on one fixed input (CUDA GPU and the A64 checkpoint required).

Writes outputs/aptos_capacity_v3/recomputation_check.json.
"""
import json,time
import train_aptos_image_only as run
import torch
from capacity_memory import enable_recomputation

torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.75)
run.set_global_seed(1234)
state=torch.load(run.ROOT/'outputs/aptos_capacity_v3/A64/checkpoints/last.pt',map_location='cpu',weights_only=False)
model=run.efficient(run.UNet(run.UNetConfig(**state['unet_config']))).cuda().train()
model.load_state_dict(state['model_state_dict'])
x=torch.randn(2,3,512,512,device='cuda');t=torch.tensor([132,318],device='cuda');target=torch.randn_like(x)
records=[];reference=None
for recompute in (False,True):
    model.zero_grad(set_to_none=True)
    if recompute:enable_recomputation(model)
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.manual_seed(54321)
    start=time.perf_counter()
    with torch.autocast('cuda',dtype=torch.float16):
        pred=model(x,t);loss=torch.nn.functional.mse_loss(pred,target)
    loss.backward();torch.cuda.synchronize()
    grads={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters()}
    record={'recompute':recompute,'loss':loss.item(),'peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3,'seconds':time.perf_counter()-start}
    if reference is None:reference=(pred.detach().cpu().clone(),grads)
    else:
        torch.testing.assert_close(pred.detach().cpu(),reference[0],rtol=0,atol=0)
        for n,g in grads.items():torch.testing.assert_close(g,reference[1][n],rtol=1e-3,atol=1e-5)
        record['max_gradient_abs_difference']=max((g-reference[1][n]).abs().max().item() for n,g in grads.items())
        record['output_exact_and_gradients_close']=True
    records.append(record)
    del pred,loss,grads
path=run.ROOT/'outputs/aptos_capacity_v3/recomputation_check.json'
path.write_text(json.dumps(records,indent=2),encoding='utf-8')
print(json.dumps(records))
