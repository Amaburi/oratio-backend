"""Adapted from the frozen Uji_Final_INESCO predictor, H1 only."""
import hashlib
import os
from pathlib import Path
from time import perf_counter

from .audio import LABELS

REV = 'dba3bb02fda4248b6e082697eee756de8fe8aa8a'
FILES = {
    'pytorch_model.bin': '062249fffb353eab67547a2fbc129f7c31a2f459faf641b19e8fb007cc5c48ad',
    'config.json': '56be398848bbd9cbc720172b0d45b2f01cac7652f2968f0f31f5faf9f2986acc'
}


def verify(ck):
    if (ck.get('arm'), ck.get('seed'), ck.get('epoch'), tuple(ck.get('labels', ())),
            ck.get('revision')) != ('H1', 42, 10, LABELS, REV) or 'state' not in ck:
        raise ValueError('Expected H1 seed 42 epoch 10 with matching labels and revision')


def load(path):
    import torch
    from torch import nn
    from transformers import HubertModel
    from huggingface_hub import hf_hub_download

    ck = torch.load(path, map_location='cpu', weights_only=True)
    verify(ck)
    local = os.getenv('HUBERT_DIR')
    for name, expected in FILES.items():
        file = Path(local)/name if local else Path(hf_hub_download(
            'facebook/hubert-base-ls960', name, revision=REV, local_files_only=True))
        with file.open('rb') as fp:
            if hashlib.file_digest(fp, 'sha256').hexdigest() != expected:
                raise ValueError('Unexpected HuBERT file: '+name)
    device = os.getenv('DEVICE') or ('mps' if torch.backends.mps.is_available() else 'cpu')
    enc, info = HubertModel.from_pretrained(str(file.parent), local_files_only=True,
        attn_implementation='eager', output_loading_info=True, weights_only=True)
    if info['missing_keys'] or info['mismatched_keys'] or enc.config.do_stable_layer_norm:
        raise ValueError('HuBERT architecture mismatch')
    net = nn.Module()
    net.block = enc.encoder.layers[-1]
    enc.encoder.layers = enc.encoder.layers[:-1]
    net.head = nn.Sequential(nn.LayerNorm(1536), nn.Linear(1536,256),
                             nn.GELU(), nn.Dropout(.25), nn.Linear(256,3))
    net.load_state_dict(ck['state'], strict=True)
    for part in (net,enc):
        part.requires_grad_(False).eval().to(device)

    @torch.inference_mode()
    def predict(z):
        t = perf_counter()
        x = enc(torch.from_numpy(z)[None].to(device)).last_hidden_state
        if tuple(x.shape) != (1,124,768):
            raise ValueError('Unexpected encoder shape')
        x = x.half().float()
        if device.startswith('mps'):
            torch.mps.synchronize()
        elif device.startswith('cuda'):
            torch.cuda.synchronize()
        split = perf_counter()
        y = net.block(x)[0]
        mean = y.mean(1)
        std = ((y-mean[:,None]).square().mean(1)+1e-6).sqrt()
        probs = net.head(torch.cat([mean,std],1)).softmax(-1)[0].cpu().tolist()
        return probs, (split-t)*1000, (perf_counter()-split)*1000
    return predict
