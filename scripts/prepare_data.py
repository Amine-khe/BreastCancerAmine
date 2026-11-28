"""Construit la table propre d'un dataset : une ligne par image.

Sortie : <processed_dir>/<dataset>/images.csv
À relancer seulement si les données brutes ou le code de lecture changent.

Usage :
  uv run python scripts/prepare_data.py --config configs/debug_mac.yaml --preview 8
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : on écrit un PNG (marche aussi sans écran)
import matplotlib.pyplot as plt
import pandas as pd

from bcd.config import add_config_args, config_from_args
from bcd.data import cbis_ddsm
from bcd.data.table import validate_table

# Un constructeur de table par dataset. VinDr et RSNA viendront s'ajouter ici.
BUILDERS = {
    "cbis_ddsm": cbis_ddsm.build_image_table,
}


def print_summary(df: pd.DataFrame) -> None:
    print(f"\n{len(df)} images, {df['patient_id'].nunique()} patientes")
    summary = df.groupby("official_split").agg(
        images=("image_id", "size"),
        patientes=("patient_id", "nunique"),
        malignes=("label", "sum"),
    )
    summary["% malin"] = (100 * summary["malignes"] / summary["images"]).round(1)
    print(summary.to_string())

    if "n_copies" in df:
        print(f"\nImages en double (masses + calcs) fusionnées : {(df['n_copies'] > 1).sum()}")
        print(f"Images avec plusieurs lésions                 : {(df['n_lesions'] > 1).sum()}")
        print(f"Répartition des anomalies : {df['abnormality'].value_counts().to_dict()}")

    in_train = set(df.loc[df["official_split"].isin(["train", "both"]), "patient_id"])
    in_test = set(df.loc[df["official_split"].isin(["test", "both"]), "patient_id"])
    overlap = in_train & in_test
    if overlap:
        print(f"\n⚠️  {len(overlap)} patientes présentes à la fois dans le train et le test officiels "
              f"→ fuite de données, traitée à l'étape 2 (splits).")


def save_preview(df: pd.DataFrame, data_dir: Path, out_png: Path, n: int, seed: int) -> None:
    """Grille de n images (moitié bénignes, moitié malignes) pour un contrôle visuel."""
    sample = pd.concat([
        g.sample(min(len(g), n // 2), random_state=seed) for _, g in df.groupby("label")
    ])
    fig, axes = plt.subplots(2, (len(sample) + 1) // 2, figsize=(3 * len(sample) // 2, 8))
    for ax, (_, row) in zip(axes.flat, sample.iterrows()):
        # IMREAD_REDUCED_GRAYSCALE_8 : décode directement à 1/8 de la taille → rapide
        img = cv2.imread(str(data_dir / row["path"]), cv2.IMREAD_REDUCED_GRAYSCALE_8)
        ax.imshow(img, cmap="gray")
        ax.set_title(f"{row['image_id']}\n{'MALIN' if row['label'] else 'bénin'} · {row['abnormality']}",
                     fontsize=8)
        ax.axis("off")
    for ax in list(axes.flat)[len(sample):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_png, dpi=100)
    plt.close(fig)
    print(f"Aperçu : {out_png}")


def main() -> None:
    parser = add_config_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--preview", type=int, default=0, help="Nombre d'images dans l'aperçu PNG")
    args = parser.parse_args()
    cfg = config_from_args(args)

    name = cfg["data"]["dataset"]
    data_dir = Path(cfg["data"]["data_dir"])
    out_dir = Path(cfg["data"]["processed_dir"]) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    df = BUILDERS[name](cfg)
    validate_table(df, data_dir)
    df.to_csv(out_dir / "images.csv", index=False)
    print(f"Table : {out_dir / 'images.csv'}")

    print_summary(df)
    if args.preview:
        save_preview(df, data_dir, out_dir / "preview.png", args.preview, cfg["seed"])


if __name__ == "__main__":
    main()
