#!/usr/bin/env python3
"""τ=0 F/S LPIPS pair PNGs + markdown report (CPU, read-only experiment data)."""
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

GALLERY_ID = "fs_gp_tau0_pair_gallery_20261203_v2"
OUT = _ROOT / "visualizations" / GALLERY_ID
REPORT_MD = _ROOT / "2026-12-03_fmnist-fs-gp-lpips-anchors.md"
MANIFEST = (
    _REPO
    / "experiments/fmnist_tiny_crossmodel_20260930/fs_gp_ckpt46000_20261124/manifest/noise_pair_manifest.jsonl"
)
TRAJ = _REPO / "experiments/fmnist_tiny_crossmodel_20260930/sampling/ckpt46000/trajectories"
GP_CSV = (
    _REPO
    / "experiments/fmnist_tiny_crossmodel_20260930/fs_gp_ckpt46000_20261124/merged/gp_results_1000.csv"
)
SPARSE_CSV = (
    _REPO
    / "experiments/fmnist_tiny_crossmodel_20260930/fs_gp_ckpt46000_20261124/analysis_timestep_extension/timestep_summary.csv"
)
DENSE_CSV = (
    _REPO
    / "experiments/fmnist_tiny_crossmodel_20260930/fs_gp_ckpt46000_dense_tau100_20261125/analysis/timestep_summary.csv"
)
SCALE = 4  # 32 -> 128 px per tile
PAD = 8
TITLE_LINE_H = 16
METRIC_LINE_H = 14
SUBTITLE_H = 14
TEXT_MARGIN_RIGHT = 24


def fmt_gp(value: float) -> str:
    return f"{float(value):.6f}"


def fmt_lpips(value: float) -> str:
    return f"{float(value):.4f}"


def fmt_gp_ci(lo: float, hi: float) -> str:
    return f"[{fmt_gp(lo)}, {fmt_gp(hi)}]"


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

    pair_w = tiles[0].width + tiles[1].width + PAD * 3
    font = ImageFont.load_default()
    line1 = f"{g_short}  noise={nid}  seeds {sa} vs {sb}"
    line_lp = f"LPIPS@tau0={fmt_lpips(lp)}"
    line_gp = f"GP@tau0={fmt_gp(gp0)}"
    sub = f"left: seed {sa}  right: seed {sb}"

    measure = ImageDraw.Draw(Image.new("L", (1, 1)))

    def tw(text: str) -> int:
        bb = measure.textbbox((0, 0), text, font=font)
        return int(bb[2] - bb[0])

    text_w = max(tw(line1), tw(line_lp), tw(line_gp), tw(sub)) + 2 * PAD + TEXT_MARGIN_RIGHT
    w = max(pair_w, text_w)
    header_h = PAD + TITLE_LINE_H + 2 * METRIC_LINE_H + SUBTITLE_H + PAD
    h = header_h + tiles[0].height + PAD
    canvas = Image.new("L", (w, h), 255)
    draw = ImageDraw.Draw(canvas)
    y = PAD
    draw.text((PAD, y), line1, fill=0, font=font)
    y += TITLE_LINE_H
    draw.text((PAD, y), line_lp, fill=0, font=font)
    y += METRIC_LINE_H
    draw.text((PAD, y), line_gp, fill=0, font=font)
    y += METRIC_LINE_H
    draw.text((PAD, y), sub, fill=80, font=font)
    y0 = header_h
    x0 = PAD + max(0, (w - pair_w) // 2)
    for tile in tiles:
        canvas.paste(tile, (x0, y0))
        x0 += tile.width + PAD
    return canvas


def gallery_rel_path(group: str, noise_id: int) -> str:
    g = "failure" if group == "Failure" else "success"
    return f"visualizations/{GALLERY_ID}/{g}/pair_{noise_id:04d}.png"


def gallery_markdown(rows: list[dict], heading: str) -> str:
    lines = [
        heading,
        "",
        "Sorted by τ=0 max LPIPS (Failure: descending; Success: ascending). "
        f"Each PNG is under `visualizations/{GALLERY_ID}/{{failure|success}}/pair_XXXX.png` "
        "(3-line metrics header + pair tiles; **one image per row** so GitHub does not clip table cells).",
        "",
    ]
    for r in rows:
        nid = int(r["noise_id"])
        lines.append(f"![noise {nid}]({r['png']})")
        lines.append("")
    return "\n".join(lines)


def table_rows_from_csv(path: Path) -> list[str]:
    rows: list[str] = []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tau = int(float(row["timestep"]))
            lo = float(row["diff_bootstrap_ci95_low"])
            hi = float(row["diff_bootstrap_ci95_high"])
            rows.append(
                "| {tau} | {fm} | {sm} | {diff} | {ci} |".format(
                    tau=tau,
                    fm=fmt_gp(row["failure_mean"]),
                    sm=fmt_gp(row["success_mean"]),
                    diff=fmt_gp(row["diff_success_minus_failure"]),
                    ci=fmt_gp_ci(lo, hi),
                )
            )
    return rows


def write_report(index: dict) -> None:
    sparse_rows = table_rows_from_csv(SPARSE_CSV)
    dense_rows = table_rows_from_csv(DENSE_CSV)

    body = f"""# FMNIST tiny cross-model — F/S cohorts, multi-τ gradient proximity, and τ=0 pair gallery

**요약 (KR):** ckpt **46k**에서 τ=0 **max LPIPS** 상·하위 10%로 **Failure 100 / Success 100** noise를 고정하고, noise마다 **max-LPIPS 모델 쌍**에 대해 DDIM trajectory latent에서 **mid-block gradient proximity (GP)** 를 여러 τ에서 측정했다. 본 문서는 실험 설계·요약 표·**τ=0 최종 생성물(모델 쌍 200)** 시각 갤러리(GP·LPIPS를 각 타일 헤더에 표기)를 한곳에 모은다.

## Abstract

Using the same five independently trained FashionMNIST 32×32 U-Nets (EMA step **46,000**) and **fixed noise** pool as the September 2026 tiny cross-model study, we anchor **100 Failure** and **100 Success** noise IDs by **τ=0 max LPIPS** (top / bottom decile). For each ID we take the **maximum-LPIPS model pair** (tie-break: lexicographic seeds). **Gradient proximity** is the cosine similarity of concatenated mid-block projected gradients on the **shared DDIM trajectory** latent at timestep **τ**. We report compact F vs S summary tables for the **sparse** five-snapshot run and the **dense** early-τ extension, then a full **τ=0 pair gallery** (LPIPS + GP@0 on every figure).

**Number format:** **GP** values use **6** decimal places; **LPIPS** uses **4** decimal places (display only; source CSVs unchanged).

---

## 1. Experimental setup

| Setting | Value |
| --- | --- |
| Data | FashionMNIST 32×32, unconditional diffusion |
| Models | 5 training seeds: {{0, 2, 4, 6, 42}}; checkpoints `checkpoint-46000/unet_ema` |
| Fixed noise | `experiments/fmnist_tiny_crossmodel_20260930/fixed/fixed_noise_1000.pt` (IDs 0–999) |
| DDIM | η = 0; one trajectory **t = 999 → 0** per (noise ID, model); snapshots stored in `.pt` trajectories |
| F / S labels | @ τ=0: **max LPIPS** among 10 model pairs; **top 10%** → Failure, **bottom 10%** → Success (`baseline_ckpt46000_tau0.yaml`) |
| Model pair per ID | Argmax pairwise LPIPS @ τ=0 (same rule as `noise_pair_manifest.jsonl`) |
| GP metric | Mid-block only; **K = 32** random projections, seed **20261109**; cosine on concatenated gradient features |
| Cohort size | **200** unique (noise ID, seed_a, seed_b) rows — 100 F + 100 S |

### 1.1 Run A — sparse trajectory GP (`fs_gp_ckpt46000_20261124`)

| Item | Detail |
| --- | --- |
| Trajectory source | `sampling/ckpt46000/trajectories` (τ ∈ **{{999, 750, 500, 250, 0}}**) |
| GP timesteps | Same five τ values on the **legacy** main block |
| Outputs | `merged/gp_results_1000.csv` (200 IDs × 5 τ) |

### 1.2 Run B — dense early-τ GP (`fs_gp_ckpt46000_dense_tau100_20261125`)

| Item | Detail |
| --- | --- |
| Extra sampling | `sampling_dense/trajectories` for **400** files (manifest pair seeds only) |
| Dense τ grid | **999, 900, 800, 700, 600, 500** (η = 0, same EMA & noise) |
| τ = 0 images | **Not** re-sampled in dense block — gallery uses **legacy** τ=0 states |
| Outputs | `merged/gp_results_1200.csv`; reuse / validate vs Run A at overlapping τ |

**Protocol note:** Do **not** mix dense and legacy trajectories for τ=0 LPIPS or final images; dense files omit τ=0 by design.

---

## 2. Results — F vs S mean GP

### 2.1 Run A (sparse τ)

| τ | F mean GP | S mean GP | S − F | Bootstrap 95% CI (S−F) |
| ---:| ---:| ---:| ---:| --- |
{chr(10).join(sparse_rows)}

_Source:_ `experiments/.../fs_gp_ckpt46000_20261124/analysis_timestep_extension/timestep_summary.csv` (n = 200 per τ)._

**Reading guide:** At **τ = 999**, Failure trajectories show **higher** mean GP than Success (S−F < 0 with CI excluding 0). Toward **τ = 0**, group means shrink toward zero and the F/S gap loses significance (CI crosses 0 at τ = 0).

### 2.2 Run B (dense early τ)

| τ | F mean GP | S mean GP | S − F | Bootstrap 95% CI (S−F) |
| ---:| ---:| ---:| ---:| --- |
{chr(10).join(dense_rows)}

_Source:_ `experiments/.../fs_gp_ckpt46000_dense_tau100_20261125/analysis/timestep_summary.csv`._

The **999 → 500** grid shows the largest **Success − Failure** separation at **τ = 999**, with diminishing effect sizes toward mid-τ; see paired validation reports in the experiment folders for pair-24 controls and legacy overlap checks.

---

## 3. τ=0 pair gallery (n = 200)

Each panel shows the **τ=0 DDIM output** for the manifest-selected model pair (left = `seed_a`, right = `seed_b`). Embedded files live under `visualizations/{GALLERY_ID}/` (e.g. `failure/pair_0917.png`) — **not** the legacy `..._20261203/` tree on GitHub. Header: noise ID / seeds; **LPIPS@τ=0** (4 dp) and **GP@τ=0** (6 dp) on **separate lines**; scores from sparse Run A.

{gallery_markdown(index["failure"], "### 3.1 Failure cohort")}

{gallery_markdown(index["success"], "### 3.2 Success cohort")}

---

## 4. Reproducing this report

| Step | Command / path |
| --- | --- |
| Pair PNGs + report | `venvs/diffusion-env/bin/python report_github/byu-diffusion-research/scripts/build_fs_gp_tau0_pair_gallery.py` |
| Manifest | `fs_gp_ckpt46000_20261124/manifest/noise_pair_manifest.jsonl` |
| Trajectories | `sampling/ckpt46000/trajectories/i{{id:04d}}_seed{{s}}.pt` → `states[0]` |

---

## 5. Related paths

- Sparse GP: `experiments/fmnist_tiny_crossmodel_20260930/fs_gp_ckpt46000_20261124/`
- Dense GP: `experiments/fmnist_tiny_crossmodel_20260930/fs_gp_ckpt46000_dense_tau100_20261125/`
- LPIPS block: `experiments/fmnist_tiny_crossmodel_20260930/sampling/ckpt46000/`
"""
    REPORT_MD.write_text(body, encoding="utf-8")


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
    write_report(index)
    print(f"[OK] wrote {len(meta)} pair PNGs under {OUT}")
    print(f"[OK] wrote report {REPORT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())