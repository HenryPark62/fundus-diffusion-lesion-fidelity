"""Inference-only, source-pinned adapters for the four diffusion baselines.

No training networks, weights or sampling equations are replaced. Unused
training imports are excluded for DRDD to support the Windows evaluator.
"""
from __future__ import annotations

import ast
import copy
import importlib
import inspect
import math
import os
import random
import sys
import types
from collections import namedtuple
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn, einsum
from torch.nn import functional as F

from src.analysis.restoration_comparison import CUNSB, resize_tensor, vp_to_awgn


def package(name: str, path: Path):
    path=path.resolve()
    if name in sys.modules:
        if Path(sys.modules[name].__path__[0]).resolve()!=path:
            raise RuntimeError(f'Conflicting package: {name}')
        return
    mod=types.ModuleType(name)
    mod.__path__=[str(path)]
    sys.modules[name]=mod


class FD3:
    stochastic=False
    native_size=512
    nfe=10

    def __init__(self, repo: Path, model_path: Path, ema_path: Path, device: str):
        package('baseline_fd3_guided',repo/'guided_diffusion')
        architecture=importlib.import_module('baseline_fd3_guided.unet_attention')
        path=repo/'guided_diffusion/script_util.py'
        tree=ast.parse(path.read_text(encoding='utf-8'))
        funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in
               ['create_model','model_and_diffusion_defaults','diffusion_defaults']]
        namespace=dict(UNetModel=architecture.UNetModel,NUM_CLASSES=1000)
        exec(compile(ast.Module(body=funcs,type_ignores=[]),str(path),'exec'),namespace)
        util=types.SimpleNamespace(**namespace)
        config=yaml.safe_load((repo/'configs/optic.yml').read_text(encoding='utf-8'))['model']
        defaults=util.model_and_diffusion_defaults()
        defaults.update(config)
        sig=inspect.signature(util.create_model)
        self.net=util.create_model(**{k:v for k,v in defaults.items() if k in sig.parameters})
        self.net.load_state_dict(torch.load(model_path,map_location='cpu',weights_only=True),strict=True)
        ema=torch.load(ema_path,map_location='cpu',weights_only=True)
        params=list(self.net.parameters())
        if len(params)!=len(ema['shadow_params']):
            raise ValueError('FD3 EMA parameter count mismatch')
        # Load base checkpoint buffers as well as EMA parameters. Upstream's
        # CLI has `if resume_ckpt`, which skips the base load for checkpoint 0.
        # This documented loading fix preserves saved BatchNorm buffers.
        with torch.no_grad():
            for param,shadow in zip(params,ema['shadow_params']):
                if param.shape!=shadow.shape:
                    raise ValueError('FD3 EMA parameter shape mismatch')
                param.copy_(shadow)
        self.net.to(device).eval()

    @torch.no_grad()
    def sample_native(self, image):
        # Direct transcription of infer_optic.py::IIR, retaining the
        # unclipped intermediate for the next step as the author does.
        state=image
        time=torch.ones(image.shape[0],dtype=torch.float32,device=image.device)
        delta=1/self.nfe
        for _ in range(self.nfe):
            prediction=self.net(state,(time*1000).long()).clamp(0,1)
            ratio=delta/time[:,None,None,None]
            state=ratio*prediction+(1-ratio)*state[:,:3]
            time-=delta
        return state.clamp(0,1)

    @torch.no_grad()
    def __call__(self,x_t,alpha_bar,seed):
        image,_=vp_to_awgn(x_t,alpha_bar)
        image=resize_tensor((image+1)/2,(512,512))
        return resize_tensor(self.sample_native(image)*2-1,x_t.shape[-2:])


class LED:
    stochastic=True  # eta=0 still starts from a seed-dependent noisy condition
    native_size=512
    nfe=41  # 50-point DDIM schedule restricted to t<=800

    def __init__(self,repo: Path,checkpoint: Path,device: str):
        from diffusers import DDPMScheduler,DDIMScheduler
        package('led',repo/'led')
        package('led.models',repo/'led/models')
        previous=Path.cwd()
        try:
            os.chdir(repo)
            architecture=importlib.import_module('led.models.unet')
        finally:
            os.chdir(previous)
        cfg=yaml.safe_load((repo/'led/models/default_config.yaml').read_text(encoding='utf-8'))
        self.net=architecture.UNet2DGenerator.from_config(cfg)
        self.net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
        self.net.to(device).eval()
        scheduler=DDPMScheduler(num_train_timesteps=1000,beta_schedule='linear',prediction_type='epsilon')
        self.scheduler_config=dict(DDIMScheduler.from_config(scheduler.config).config)

    def scheduler(self):
        from diffusers import DDIMScheduler
        return DDIMScheduler.from_config(self.scheduler_config)

    @torch.no_grad()
    def sample_native(self,image,seed):
        from diffusers.utils import randn_tensor
        generator=torch.Generator(device='cpu').manual_seed(seed)
        scheduler=self.scheduler()
        noise=randn_tensor(image.shape,generator=generator,device=image.device,dtype=image.dtype)
        scheduler.set_timesteps(50)
        max_time=torch.full((image.shape[0],),800,dtype=torch.long,device=image.device)
        state=scheduler.add_noise(image,noise,max_time)
        for t in scheduler.timesteps:
            if t>800: continue
            prediction=self.net(torch.cat([state,image],dim=1),t).sample
            state=scheduler.step(prediction,t,state,eta=0.,use_clipped_model_output=None,generator=generator).prev_sample
        return (state/2+.5).clamp(0,1)

    @torch.no_grad()
    def __call__(self,x_t,alpha_bar,seed):
        image,_=vp_to_awgn(x_t,alpha_bar)
        native=resize_tensor(image,(512,512))
        return resize_tensor(self.sample_native(native,seed)*2-1,x_t.shape[-2:])


def load_drdd_core(repo: Path):
    """Execute author model/function definitions without unused Trainer imports."""
    from einops import rearrange,reduce
    from einops.layers.torch import Rearrange
    from tqdm.auto import tqdm
    path=repo/'DRDD-code/src/drdd.py'
    tree=ast.parse(path.read_text(encoding='utf-8'))
    selected=[]
    for node in tree.body:
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name!='Trainer':
            selected.append(node)
        elif isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ModelResPrediction' for t in node.targets):
            selected.append(node)
    mod=types.ModuleType('baseline_drdd_core')
    mod.__dict__.update(torch=torch,nn=nn,F=F,np=np,math=math,random=random,copy=copy,
                        namedtuple=namedtuple,partial=partial,rearrange=rearrange,reduce=reduce,
                        Rearrange=Rearrange,einsum=einsum,tqdm=tqdm)
    sys.modules[mod.__name__]=mod
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(path),'exec'),mod.__dict__)
    return mod


class DRDD:
    stochastic=True
    native_size=256
    nfe=4

    def __init__(self,repo: Path,checkpoint: Path,device: str):
        core=load_drdd_core(repo)
        package('src.guided_diffusion',repo/'DRDD-code/src/guided_diffusion')
        architecture=importlib.import_module('src.guided_diffusion.unet')
        cfg=yaml.safe_load((repo/'DRDD-code/config/AiO5_test.yaml').read_text(encoding='utf-8'))
        residual=core.UnetRes(**cfg['res_model'])
        noise=architecture.UNetModel(
            image_size=256,in_channels=6,model_channels=128,out_channels=3,num_res_blocks=2,
            attention_resolutions=(32,16,8),dropout=0.,channel_mult=(1,1,2,2,4,4),
            num_classes=None,use_checkpoint=False,use_fp16=False,num_heads=4,num_head_channels=64,
            num_heads_upsample=-1,use_scale_shift_norm=True,resblock_updown=True,use_new_attention_order=False,
        )
        self.net=core.ResidualDiffusion(residual,noise,image_size=256,timesteps=1000,
            delta_end=cfg['diffusion']['delta_end'],res_sampling_timesteps=2,noise_sampling_timesteps=2,
            condition=True,sum_scale=cfg['diffusion']['sum_scale'],test_res_or_noise=cfg['diffusion']['test_res_or_noise'])
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
        weights={k[len('ema_model.'):]:v for k,v in saved['ema'].items() if k.startswith('ema_model.')}
        if not weights:
            raise ValueError('No DRDD EMA inference weights')
        self.net.load_state_dict(weights,strict=True)
        self.net.to(device).eval()
        self.device=torch.device(device)

    @torch.no_grad()
    def sample_native(self,image,seed):
        devices=[self.device.index or 0] if self.device.type=='cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            if devices: torch.cuda.manual_seed(seed)
            # Author's Trainer.test calls EMA model.sample on RGB [0,1].
            result=self.net.sample(image,batch_size=1,last=True,task='noise')[-1]
            # Author saves the result through torchvision.save_image (clipped).
            return result.clamp(0,1)

    @torch.no_grad()
    def __call__(self,x_t,alpha_bar,seed):
        image,_=vp_to_awgn(x_t,alpha_bar)
        native=resize_tensor((image+1)/2,(256,256))
        return resize_tensor(self.sample_native(native,seed)*2-1,x_t.shape[-2:])


def build_baseline(name: str,config: dict,device: str):
    spec=config['baseline_models'][name]
    repo=Path(spec['repo']).resolve()
    if name=='fd3':
        return FD3(repo,Path(spec['checkpoint']),Path(spec['ema_checkpoint']),device)
    if name=='led':
        return LED(repo,Path(spec['checkpoint']),device)
    if name=='drdd':
        return DRDD(repo,Path(spec['checkpoint']),device)
    if name=='cunsb':
        return CUNSB(repo,Path(spec['checkpoint']),device)
    raise ValueError(name)
