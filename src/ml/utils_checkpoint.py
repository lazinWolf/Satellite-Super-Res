# src/ml/utils_checkpoint.py
import torch
from pathlib import Path
import re

def save_checkpoint(state: dict, save_dir: str, iter_count: int):
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    fname = Path(save_dir) / f"checkpoint_iter_{iter_count}.pth"
    torch.save(state, str(fname))

def save_best(state: dict, save_dir: str, name: str = "best_psnr.pth"):
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    fname = Path(save_dir) / name
    torch.save(state, str(fname))

def find_latest_checkpoint(save_dir: str):
    p = Path(save_dir)
    if not p.exists():
        return None
    files = list(p.glob("checkpoint_iter_*.pth"))
    if not files:
        return None
    # extract iteration numbers and pick the largest
    def get_iter(f):
        m = re.search(r"checkpoint_iter_(\d+)\.pth", f.name)
        return int(m.group(1)) if m else -1
    files.sort(key=get_iter)
    return str(files[-1])

def load_checkpoint(path: str, model, optimizer=None, scaler=None, map_location=None):
    ck = torch.load(path, map_location=map_location)
    model.load_state_dict(ck['model_state'])
    if optimizer is not None and 'opt_state' in ck:
        optimizer.load_state_dict(ck['opt_state'])
    if scaler is not None and 'scaler_state' in ck:
        scaler.load_state_dict(ck['scaler_state'])
    iter_count = ck.get('iter_count', 0)
    best_psnr = ck.get('best_psnr', 0.0)
    return iter_count, best_psnr
