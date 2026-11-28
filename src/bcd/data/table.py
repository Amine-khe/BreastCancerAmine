"""Le format de la table propre : une ligne = une image.

cbis_ddsm.py produit une table avec au moins ces colonnes. Tout ce qui vient après
(splits, Dataset PyTorch, entraînement) ne lit que cette table, jamais les CSV bruts.
validate_table() vérifie la table avant qu'elle soit enregistrée.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

TABLE_COLUMNS = [
    "image_id",        # identifiant unique de l'image, ex. P_00001_L_CC
    "patient_id",      # sert au découpage par patiente (étape 2)
    "dataset",         # nom du dataset d'origine (cbis_ddsm)
    "path",            # chemin RELATIF à data_dir, séparateurs '/' → portable Mac/Windows
    "label",           # 0 = bénin, 1 = malin
    "laterality",      # L / R
    "view",            # CC / MLO
    "official_split",  # train / test / both (split fourni par le dataset)
    "height",          # taille en pixels de l'image d'origine
    "width",
]


def validate_table(df: pd.DataFrame, data_dir: str | Path, min_side: int = 1000) -> None:
    """Vérifie la table et lève une erreur explicite au premier problème.

    min_side : une mammographie complète fait des milliers de pixels de côté.
    Une image plus petite est presque sûrement un crop chargé par erreur.
    """
    data_dir = Path(data_dir)
    missing_cols = [c for c in TABLE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Colonnes manquantes : {missing_cols}")

    nulls = df[TABLE_COLUMNS].isna().sum()
    if nulls.any():
        raise ValueError(f"Valeurs manquantes :\n{nulls[nulls > 0]}")

    dup = df["image_id"].duplicated()
    if dup.any():
        raise ValueError(f"image_id en double : {df.loc[dup, 'image_id'].head().tolist()}")

    checks = {
        "label": {0, 1},
        "laterality": {"L", "R"},
        "view": {"CC", "MLO"},
        "official_split": {"train", "test", "both"},
    }
    for col, allowed in checks.items():
        bad = set(df[col].unique()) - allowed
        if bad:
            raise ValueError(f"Valeurs inattendues dans '{col}' : {bad}")

    small = df[df[["height", "width"]].min(axis=1) < min_side]
    if len(small):
        raise ValueError(f"{len(small)} images de moins de {min_side} px (crops ?) : "
                         f"{small['path'].head(3).tolist()}")

    not_found = [p for p in df["path"] if not (data_dir / p).is_file()]
    if not_found:
        raise FileNotFoundError(f"{len(not_found)} fichiers introuvables, ex. : {not_found[:3]}")
