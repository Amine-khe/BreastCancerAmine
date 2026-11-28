"""Reproductibilité et choix du matériel."""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Fixe toutes les sources d'aléa : Python, NumPy, PyTorch (CPU + GPU).

    deterministic=True force des algorithmes cuDNN déterministes : résultats
    identiques au bit près d'un run à l'autre, mais entraînement plus lent.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)          # couvre aussi CUDA et MPS
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def seed_worker(worker_id: int) -> None:
    """À passer en `worker_init_fn` du DataLoader : chaque worker a sa propre
    graine, dérivée de celle de PyTorch → augmentations différentes mais reproductibles."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device(preference: str = "auto") -> torch.device:
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_amp_dtype(device: torch.device, preference: str | bool = "auto") -> torch.dtype | None:
    """Type pour la précision mixte, ou None si on reste en float32.

    - CUDA : bfloat16 si supporté (même plage que float32 → pas besoin de GradScaler),
      sinon float16.
    - MPS / CPU : désactivé par défaut (support partiel, gains faibles) ; le Mac sert
      à déboguer, pas à aller vite.
    """
    if preference is False or preference == "off":
        return None
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return None
