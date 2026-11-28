"""Vérifie l'environnement : versions, device, précision mixte, config et données.

Usage :
  uv run python scripts/check_env.py --config configs/debug_mac.yaml
"""
from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

import torch

from bcd.config import add_config_args, config_from_args
from bcd.utils import get_amp_dtype, get_device, seed_everything


def main() -> None:
    args = add_config_args(argparse.ArgumentParser()).parse_args()
    cfg = config_from_args(args)
    seed_everything(cfg["seed"])

    print(f"Python      : {sys.version.split()[0]} ({platform.system()} {platform.machine()})")
    print(f"PyTorch     : {torch.__version__}")
    device = get_device(cfg["device"])
    print(f"Device      : {device}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"GPU         : {props.name}, {props.total_memory / 1e9:.1f} Go, "
              f"compute capability {props.major}.{props.minor}")
        print(f"CUDA (torch): {torch.version.cuda}")
    print(f"AMP dtype   : {get_amp_dtype(device, cfg['train']['amp'])}")

    # Une vraie opération sur le device : détecte un torch incompatible avec le GPU
    x = torch.randn(256, 256, device=device)
    print(f"Test calcul : OK (somme = {(x @ x).sum().item():.1f})")

    print(f"\nConfig      : {cfg['config_file']}")
    print(f"Modèle      : {cfg['model']['name']}, img_size={cfg['train']['img_size']}, "
          f"batch={cfg['train']['batch_size']}, epochs={cfg['train']['epochs']}, "
          f"subset={cfg['data']['subset']}")

    data_dir = Path(cfg["data"]["data_dir"])
    layout = cfg["dataset"]["layout"]
    expected = [layout["dicom_info"], *layout["case_files"]["train"], *layout["case_files"]["test"]]
    missing = [f for f in expected if not (data_dir / f).exists()]
    n_series = sum(1 for _ in (data_dir / layout["jpeg_dir"]).iterdir()) if (data_dir / layout["jpeg_dir"]).is_dir() else 0
    print(f"Données     : {data_dir}")
    print(f"  CSV manquants : {missing or 'aucun'}")
    print(f"  Dossiers jpeg : {n_series}")
    if missing or n_series == 0:
        print(f"  → Télécharger : {cfg['dataset']['source']['url']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
    