"""Chargement de la configuration : YAML hérités + surcharges en ligne de commande.

Ordre de priorité (le dernier gagne) :
    base.yaml  <  config choisie (--config)  <  raccourcis CLI (--epochs ...)  <  --set clé=valeur
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"

# Raccourcis CLI demandés → clé réelle dans la config
SHORTCUTS: dict[str, tuple[str, type]] = {
    "data_dir": ("data.data_dir", str),
    "subset": ("data.subset", int),
    "img_size": ("train.img_size", int),
    "batch_size": ("train.batch_size", int),
    "epochs": ("train.epochs", int),
    "model": ("model.name", str),
}

# Chemins relatifs résolus par rapport à la racine du projet,
# pour que les scripts marchent quel que soit le dossier d'où on les lance.
PATH_KEYS = ["data.data_dir", "data.processed_dir", "output_dir"]


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_yaml_with_base(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base_name = cfg.pop("_base_", None)
    if base_name:
        cfg = _deep_merge(_load_yaml_with_base(path.parent / base_name), cfg)
    return cfg


def _get(cfg: dict, dotted: str) -> Any:
    d = cfg
    for k in dotted.split("."):
        d = d[k]
    return d


def set_by_dotted_key(cfg: dict, dotted: str, value: Any) -> None:
    """Modifie cfg['a']['b'] via 'a.b'. Refuse les clés inconnues (attrape les fautes de frappe)."""
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        if not isinstance(d.get(k), dict):
            raise KeyError(f"Clé de config inconnue : '{dotted}'")
        d = d[k]
    if keys[-1] not in d:
        raise KeyError(f"Clé de config inconnue : '{dotted}'")
    d[keys[-1]] = value


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> dict:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = PROJECT_ROOT / path
    cfg = _load_yaml_with_base(path)

    for key, value in (overrides or {}).items():
        set_by_dotted_key(cfg, key, value)

    for key in PATH_KEYS:
        p = Path(_get(cfg, key)).expanduser()
        set_by_dotted_key(cfg, key, str(p if p.is_absolute() else PROJECT_ROOT / p))

    ds_file = CONFIG_DIR / "datasets" / f"{cfg['data']['dataset']}.yaml"
    cfg["dataset"] = _load_yaml_with_base(ds_file)
    cfg["config_file"] = str(path)
    return cfg


def add_config_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--config", default="configs/base.yaml", help="Fichier YAML")
    for name, (_, typ) in SHORTCUTS.items():
        parser.add_argument(f"--{name}", type=typ, default=None)
    parser.add_argument(
        "--set", nargs="*", default=[], metavar="CLE=VALEUR",
        help="Surcharge libre, ex : --set train.lr=1e-3 model.pretrained=false",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> dict:
    overrides: dict[str, Any] = {}
    for name, (dotted, _) in SHORTCUTS.items():
        value = getattr(args, name)
        if value is not None:
            overrides[dotted] = value
    for item in args.set:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"--set attend CLE=VALEUR, reçu : '{item}'")
        overrides[key] = _parse_value(raw)
    return load_config(args.config, overrides)


def _parse_value(raw: str) -> Any:
    """'false' → bool, 'null' → None, '8' → int, '1e-3' → float, sinon texte.
    (PyYAML lit '1e-3' comme une chaîne : il exige '1.0e-3', d'où le repli float.)"""
    value = yaml.safe_load(raw)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            pass
    return value


def save_config(cfg: dict, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
