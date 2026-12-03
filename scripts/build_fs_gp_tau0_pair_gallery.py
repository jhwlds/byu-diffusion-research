#!/usr/bin/env python3
"""τ=0 F/S LPIPS pair PNGs + markdown gallery for report (CPU, read-only experiment data)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

_REPO = Path("/yunity/jhwlds")
_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "scripts"))

from ddim_sampling_lib_20260930 import trajectory_path  # noqa: E402

OUT = _ROOT / "visualizations" / "fs_gp_tau0_pair_gallery_20261203"
MANIFEST = (
    _REPO
    / "experiments/fmnist_tiny_crossmodel_20260930/fs_gp_ckpt46000_20261124/manifest/noise_pair_manifest.jsonl"
)
TRAJ = _REPO / "experiments/fmnist_tiny_crossmodel_20260930/sampling/ckpt46000/trajectories"
GP_CSV = (
    _REPO
    / "experiments/fmnist_tiny_crossmodel_20260930/fs_gp_ckpt46000_20261124/merged/gp_results_1000.csv"
)
SCALE = 4  # 32 -> 128 px per tile
PAD = 8
HEADER = 52
LABEL_H = 18


def tensor_to_uint8(img: torch.Tensor) -> np.ndarray:
    x = img.detach().cpu().float()
    x = ((x + 1.0) / 2.0).clamp(0, 1)
    if x.shape[0] == 1:
        return (x[0].numpy() * 255).astype(np.uint8)
    return (x.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def load_manifest() -> list[dict]:
    rows = []
    for line in MANIFEST.read_text(encoding="utf-8").strip().splitlines():
        rows.append(json.loads(line))
    return rows


def load_gp_tau0() -> dict[int, float]:
    out: dict[int, float] = {}
    with GP_CSV.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["timestep"]) != 0:
                continue
            out[int(row["noise_id"])] = float(row["gradient_proximity"])
    return out


def render_pair(row: dict, gp0: float) -> Image.Image:
    nid = int(row["noise_id"])
    sa, sb = int(row["seed_a"]), int(row["seed_b"])
    group = row["group"]
    lp = float(row["lpips_t0"])
    g_short = "F" if group == "Failure" else "S"

    tiles = []
    for s in (sa, sb):
        blob = torch.load(trajectory_path(TRAJ, nid, s), weights_only=False)
        st = blob["states"]
        x = st[0] if 0 in st else st["0"]
        arr = tensor_to_uint8(x)
        im = Image.fromarray(arr, mode="L").resize((32 * SCALE, 32 * SCALE), Image.Resampling.NEAREST)
        tiles.append(im)

    w = tiles[0].width + tiles[1].width + PAD * 3
    h = HEADER + LABEL_H + tiles[0].height + PAD * 2
    canvas = Image.new("L", (w, h), 255)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    title = (
        f"{g_short}  noise={nid}   seeds {sa} vs {sb}   "
        f"LPIPS={lp:.4f}   GP@tau0={gp0:+.4e}"
    )
    draw.text((PAD, 4), title[:120], fill=0, font=font)
    draw.text((PAD, HEADER - 14), f"left: seed {sa}     right: seed {sb}", fill=80, font=font)
    y0 = HEADER + LABEL_H
    x0 = PAD
    for tile in tiles:
        canvas.paste(tile, (x0, y0))
        x0 += tile.width + PAD
    return canvas


def gallery_rel_path(group: str, noise_id: int) -> str:
    g = "failure" if group == "Failure" else "success"
    return f"visualizations/fs_gp_tau0_pair_gallery_20261203/{g}/pair_{noise_id:04d}.png"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "failure").mkdir(exist_ok=True)
    (OUT / "success").mkdir(exist_ok=True)
    gp0 = load_gp_tau0()
    rows = load_manifest()
    meta: list[dict] = []

    for row in rows:
        nid = int(row["noise_id"])
        if nid not in gp0:
            raise SystemExit(f"missing GP tau=0 for noise_id={nid}")
        im = render_pair(row, gp0[nid])
        sub = "failure" if row["group"] == "Failure" else "success"
        path = OUT / sub / f"pair_{nid:04d}.png"
        im.save(path)
        meta.append(
            {
                **row,
                "gp_tau0": gp0[nid],
                "png": gallery_rel_path(row["group"], nid),
            }
        )

    fail = sorted([m for m in meta if m["group"] == "Failure"], key=lambda r: -float(r["lpips_t0"]))
    succ = sorted([m for m in meta if m["group"] == "Success"], key=lambda r: float(r["lpips_t0"]))
    index = {"failure": fail, "success": succ, "n_pairs": len(meta)}
    (OUT / "gallery_index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"[OK] wrote {len(meta)} pair PNGs under {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())