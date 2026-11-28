"""CBIS-DDSM (version JPEG Kaggle) → table au format commun (voir table.py).

Les CSV d'origine décrivent des LÉSIONS (une ligne par anomalie), avec des chemins
DICOM qui n'existent pas dans la version JPEG. Ce module :
  1. lit les 4 CSV (masses / calcifications × train / test) ;
  2. extrait le SeriesInstanceUID de chaque chemin et le résout en fichier JPEG
     grâce à dicom_info.csv ;
  3. regroupe les lésions par IMAGE (patiente + côté + vue).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from bcd.data.table import TABLE_COLUMNS

DATASET = "cbis_ddsm"


def _read_case_files(data_dir: Path, files: list[str], split: str) -> pd.DataFrame:
    frames = []
    for rel in files:
        df = pd.read_csv(data_dir / rel)
        # Les CSV ne sont pas homogènes : 'breast_density' (masses) vs 'breast density' (calcs)
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        df["official_split"] = split
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _series_uid(paths: pd.Series) -> pd.Series:
    """'Mass-Training_P_00001_LEFT_CC/<StudyUID>/<SeriesUID>/000000.dcm' → <SeriesUID>.

    strip() : certains chemins des CSV se terminent par un retour à la ligne.
    """
    return paths.str.strip().str.split("/").str[2]


def _resolve_full_images(series: pd.Series, dicom_info: pd.DataFrame) -> pd.DataFrame:
    """SeriesInstanceUID → chemin du JPEG + taille.

    On ne filtre PAS sur SeriesDescription : elle est vide pour 566 fichiers
    (surtout le test des calcifications). La règle fiable : le dossier d'une
    mammographie complète contient exactement un fichier. On le vérifie.
    """
    wanted = set(series)
    info = dicom_info[dicom_info["SeriesInstanceUID"].isin(wanted)]
    counts = info.groupby("SeriesInstanceUID").size()

    missing = wanted - set(counts.index)
    if missing:
        raise ValueError(f"{len(missing)} séries absentes de dicom_info, ex. : {list(missing)[:3]}")
    multiple = counts[counts > 1]
    if len(multiple):
        raise ValueError(f"{len(multiple)} séries avec plusieurs fichiers : la règle "
                         f"« un fichier par mammographie » ne tient plus, ex. : {multiple.index[:3].tolist()}")

    return pd.DataFrame({
        "series_uid": info["SeriesInstanceUID"].to_numpy(),
        # 'CBIS-DDSM/jpeg/<uid>/1-172.jpg' → 'jpeg/<uid>/1-172.jpg' (relatif à data_dir)
        "path": info["image_path"].str.replace(r"^CBIS-DDSM/", "", regex=True).to_numpy(),
        "height": info["Rows"].to_numpy(),
        "width": info["Columns"].to_numpy(),
    })


def build_lesion_table(cfg: dict) -> pd.DataFrame:
    """Une ligne par lésion, avec le chemin de la mammographie complète qui la contient."""
    data_dir = Path(cfg["data"]["data_dir"])
    layout = cfg["dataset"]["layout"]
    label_map = cfg["dataset"]["label_map"]

    lesions = pd.concat([
        _read_case_files(data_dir, layout["case_files"]["train"], "train"),
        _read_case_files(data_dir, layout["case_files"]["test"], "test"),
    ], ignore_index=True)

    unknown = set(lesions["pathology"]) - set(label_map)
    if unknown:
        raise ValueError(f"Pathologies absentes de label_map : {unknown}")

    lesions["label"] = lesions["pathology"].map(label_map)
    lesions["laterality"] = lesions["left_or_right_breast"].map({"LEFT": "L", "RIGHT": "R"})
    lesions["view"] = lesions["image_view"].str.strip()
    lesions["abnormality"] = lesions["abnormality_type"].map({"mass": "mass", "calcification": "calc"})
    # Densité BI-RADS : 1 à 4. Deux lignes valent 0 → valeur invalide, mise à manquant.
    lesions["breast_density"] = lesions["breast_density"].where(lesions["breast_density"].between(1, 4))
    lesions["image_id"] = lesions["patient_id"] + "_" + lesions["laterality"] + "_" + lesions["view"]
    lesions["series_uid"] = _series_uid(lesions["image_file_path"])

    dicom_info = pd.read_csv(data_dir / layout["dicom_info"])
    files = _resolve_full_images(lesions["series_uid"], dicom_info)
    return lesions.merge(files, on="series_uid", how="left", validate="many_to_one")


def _join_splits(splits: pd.Series) -> str:
    s = set(splits)
    return s.pop() if len(s) == 1 else "both"


def build_image_table(cfg: dict) -> pd.DataFrame:
    """Une ligne par mammographie (format commun de table.py).

    - label = 1 si AU MOINS une lésion de l'image est maligne (max des labels).
    - Une même image physique peut apparaître deux fois, une fois dans les CSV des
      masses et une fois dans ceux des calcifications, avec deux UID différents
      mais des pixels identiques. On regroupe donc par image_id (patiente + côté + vue),
      pas par UID, sinon l'image serait comptée deux fois et pourrait finir à la fois
      en train et en test.
    """
    lesions = build_lesion_table(cfg).sort_values(["image_id", "series_uid"])

    images = lesions.groupby("image_id", sort=True).agg(
        patient_id=("patient_id", "first"),
        path=("path", "first"),             # copies identiques : on en garde une (tri → déterministe)
        label=("label", "max"),
        laterality=("laterality", "first"),
        view=("view", "first"),
        official_split=("official_split", _join_splits),
        height=("height", "first"),
        width=("width", "first"),
        n_lesions=("label", "size"),
        n_copies=("series_uid", "nunique"),
        abnormality=("abnormality", lambda s: "+".join(sorted(set(s)))),
        breast_density=("breast_density", "max"),
    ).reset_index()

    images["dataset"] = DATASET
    images["breast_density"] = images["breast_density"].astype("Int64")
    # Colonnes communes d'abord, puis les colonnes propres à CBIS-DDSM
    extra = [c for c in images.columns if c not in TABLE_COLUMNS]
    return images[TABLE_COLUMNS + extra]
