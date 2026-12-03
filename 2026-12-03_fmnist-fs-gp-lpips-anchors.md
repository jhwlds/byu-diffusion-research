# FMNIST tiny cross-model — F/S cohorts, multi-τ gradient proximity, and τ=0 pair gallery

## Abstract

Using the same five independently trained FashionMNIST 32×32 U-Nets (EMA step **46,000**) and **fixed noise** pool as the September 2026 tiny cross-model study, we anchor **100 Failure** and **100 Success** noise IDs by **τ=0 max LPIPS** (top / bottom decile). For each ID we take the **maximum-LPIPS model pair** (tie-break: lexicographic seeds). **Gradient proximity** is the cosine similarity of concatenated mid-block projected gradients on the **shared DDIM trajectory** latent at timestep **τ**. We report compact F vs S summary tables for the **sparse** five-snapshot run and the **dense** early-τ extension, then a full **τ=0 pair gallery** (LPIPS + GP@0 on every figure).

**Number format:** **GP** values use **6** decimal places; **LPIPS** uses **4** decimal places (display only; source CSVs unchanged).

---

## 1. Experimental setup

| Setting | Value |
| --- | --- |
| Data | FashionMNIST 32×32, unconditional diffusion |
| Models | 5 training seeds: {0, 2, 4, 6, 42}; checkpoints `checkpoint-46000/unet_ema` |
| Fixed noise | `experiments/fmnist_tiny_crossmodel_20260930/fixed/fixed_noise_1000.pt` (IDs 0–999) |
| DDIM | η = 0; one trajectory **t = 999 → 0** per (noise ID, model); snapshots stored in `.pt` trajectories |
| F / S labels | @ τ=0: **max LPIPS** among 10 model pairs; **top 10%** → Failure, **bottom 10%** → Success (`baseline_ckpt46000_tau0.yaml`) |
| Model pair per ID | Argmax pairwise LPIPS @ τ=0 (same rule as `noise_pair_manifest.jsonl`) |
| GP metric | Mid-block only; **K = 32** random projections, seed **20261109**; cosine on concatenated gradient features |
| Cohort size | **200** unique (noise ID, seed_a, seed_b) rows — 100 F + 100 S |

### 1.1 Run A — sparse trajectory GP (`fs_gp_ckpt46000_20261124`)

| Item | Detail |
| --- | --- |
| Trajectory source | `sampling/ckpt46000/trajectories` (τ ∈ **{999, 750, 500, 250, 0}**) |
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

### Sanity Checks

To verify that near-zero cross-model GP values were not caused by implementation errors, we performed the following sanity checks.

| Control | GP |
|---|---:|
| Same model, same input | 1.000000 |
| Same checkpoint, independently loaded | 1.000000 |
| Same model, slightly perturbed input | 0.999659 |
| Cross-model Success pair (Noise 164) | -0.000131 |
| Cross-model Failure pair (Noise 885) | -0.000184 |

![Same-model input](visualizations/fs_gp_sanity_controls_20261203/noise164_seed0_same_input.png)

*Noise 164, model seed 0 at τ=0. This is the input for “same model, same input” and “same checkpoint, independently loaded.”*

![Perturbed input](visualizations/fs_gp_sanity_controls_20261203/noise164_seed0_perturbation.png)

*Same model and noise ID. Right of the original is an N(0, 0.001) perturbation; the third panel is the absolute difference scaled by 100.*

![Noise 164 pair](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0164.png)

*Cross-model Success pair: Noise 164, seeds 0 and 4.*

![Noise 885 pair](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0885.png)

*Cross-model Failure pair: Noise 885, seeds 2 and 4.*

The original GP values were reproduced within 0.0000003. Gradient norms were nonzero, and changing the random projection seed preserved near-zero GP in both tested pairs.

These checks support that the observed near-zero GP is not a numerical or implementation artifact in the tested cases.

---

## 2. Results — F vs S mean GP

### 2.1 Run A (sparse τ)

| τ | F mean GP | S mean GP |
| ---:| ---:| ---:|
| 999 | 0.001481 | -0.000932 |
| 750 | 0.000364 | 0.000101 |
| 500 | -0.000189 | -0.000039 |
| 250 | -0.000126 | -0.000048 |
| 0 | -0.000052 | -0.000029 |

_Source:_ `experiments/.../fs_gp_ckpt46000_20261124/analysis_timestep_extension/timestep_summary.csv` (n = 200 per τ)._

**Reading guide:** At **τ = 999**, Failure mean GP is above Success; toward **τ = 0**, both group means move toward zero.

### 2.2 Run B (dense early τ)

| τ | F mean GP | S mean GP |
| ---:| ---:| ---:|
| 999 | 0.001481 | -0.000932 |
| 900 | 0.001309 | -0.000537 |
| 800 | 0.000338 | -0.000018 |
| 700 | 0.000339 | 0.000091 |
| 600 | 0.000001 | 0.000050 |
| 500 | -0.000190 | -0.000037 |

_Source:_ `experiments/.../fs_gp_ckpt46000_dense_tau100_20261125/analysis/timestep_summary.csv`._

The **999 → 500** grid shows the largest F/S mean separation at **τ = 999**, with diminishing effect sizes toward mid-τ; see paired validation reports in the experiment folders for pair-24 controls and legacy overlap checks.

---

## 3. τ=0 pair gallery (n = 200)

Each panel shows the **τ=0 DDIM output** for the manifest-selected model pair (left = `seed_a`, right = `seed_b`). Embedded files live under `visualizations/fs_gp_tau0_pair_gallery_20261203_v2/` (e.g. `failure/pair_0917.png`) — **not** the legacy `..._20261203/` tree on GitHub. Header: noise ID / seeds; **LPIPS@τ=0** (4 dp) and **GP@τ=0** (6 dp) on **separate lines**; scores from sparse Run A.

### 3.1 Failure cohort

Sorted by τ=0 max LPIPS (Failure: descending; Success: ascending). Each PNG is under `visualizations/fs_gp_tau0_pair_gallery_20261203_v2/{failure|success}/pair_XXXX.png` (3-line metrics header + pair tiles; **one image per row** so GitHub does not clip table cells).

![noise 885](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0885.png)

![noise 196](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0196.png)

![noise 321](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0321.png)

![noise 660](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0660.png)

![noise 354](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0354.png)

![noise 367](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0367.png)

![noise 806](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0806.png)

![noise 143](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0143.png)

![noise 72](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0072.png)

![noise 464](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0464.png)

![noise 484](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0484.png)

![noise 822](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0822.png)

![noise 181](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0181.png)

![noise 55](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0055.png)

![noise 745](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0745.png)

![noise 75](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0075.png)

![noise 499](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0499.png)

![noise 379](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0379.png)

![noise 103](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0103.png)

![noise 743](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0743.png)

![noise 222](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0222.png)

![noise 502](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0502.png)

![noise 153](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0153.png)

![noise 712](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0712.png)

![noise 969](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0969.png)

![noise 221](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0221.png)

![noise 677](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0677.png)

![noise 276](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0276.png)

![noise 918](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0918.png)

![noise 302](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0302.png)

![noise 808](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0808.png)

![noise 690](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0690.png)

![noise 63](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0063.png)

![noise 307](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0307.png)

![noise 997](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0997.png)

![noise 384](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0384.png)

![noise 671](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0671.png)

![noise 509](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0509.png)

![noise 446](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0446.png)

![noise 746](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0746.png)

![noise 347](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0347.png)

![noise 227](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0227.png)

![noise 966](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0966.png)

![noise 928](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0928.png)

![noise 188](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0188.png)

![noise 608](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0608.png)

![noise 632](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0632.png)

![noise 788](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0788.png)

![noise 300](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0300.png)

![noise 253](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0253.png)

![noise 595](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0595.png)

![noise 299](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0299.png)

![noise 597](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0597.png)

![noise 185](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0185.png)

![noise 283](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0283.png)

![noise 437](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0437.png)

![noise 128](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0128.png)

![noise 559](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0559.png)

![noise 172](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0172.png)

![noise 213](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0213.png)

![noise 536](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0536.png)

![noise 568](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0568.png)

![noise 565](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0565.png)

![noise 518](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0518.png)

![noise 318](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0318.png)

![noise 891](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0891.png)

![noise 401](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0401.png)

![noise 25](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0025.png)

![noise 856](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0856.png)

![noise 920](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0920.png)

![noise 130](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0130.png)

![noise 334](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0334.png)

![noise 139](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0139.png)

![noise 297](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0297.png)

![noise 324](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0324.png)

![noise 996](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0996.png)

![noise 359](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0359.png)

![noise 199](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0199.png)

![noise 366](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0366.png)

![noise 214](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0214.png)

![noise 375](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0375.png)

![noise 142](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0142.png)

![noise 281](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0281.png)

![noise 242](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0242.png)

![noise 95](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0095.png)

![noise 263](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0263.png)

![noise 821](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0821.png)

![noise 64](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0064.png)

![noise 646](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0646.png)

![noise 757](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0757.png)

![noise 654](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0654.png)

![noise 51](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0051.png)

![noise 298](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0298.png)

![noise 637](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0637.png)

![noise 577](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0577.png)

![noise 917](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0917.png)

![noise 500](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0500.png)

![noise 731](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0731.png)

![noise 562](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0562.png)

![noise 516](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/failure/pair_0516.png)


### 3.2 Success cohort

Sorted by τ=0 max LPIPS (Failure: descending; Success: ascending). Each PNG is under `visualizations/fs_gp_tau0_pair_gallery_20261203_v2/{failure|success}/pair_XXXX.png` (3-line metrics header + pair tiles; **one image per row** so GitHub does not clip table cells).

![noise 727](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0727.png)

![noise 173](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0173.png)

![noise 236](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0236.png)

![noise 226](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0226.png)

![noise 546](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0546.png)

![noise 67](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0067.png)

![noise 6](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0006.png)

![noise 673](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0673.png)

![noise 10](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0010.png)

![noise 164](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0164.png)

![noise 3](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0003.png)

![noise 425](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0425.png)

![noise 801](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0801.png)

![noise 212](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0212.png)

![noise 111](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0111.png)

![noise 702](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0702.png)

![noise 122](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0122.png)

![noise 780](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0780.png)

![noise 967](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0967.png)

![noise 847](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0847.png)

![noise 774](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0774.png)

![noise 262](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0262.png)

![noise 349](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0349.png)

![noise 56](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0056.png)

![noise 628](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0628.png)

![noise 719](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0719.png)

![noise 215](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0215.png)

![noise 764](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0764.png)

![noise 99](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0099.png)

![noise 394](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0394.png)

![noise 604](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0604.png)

![noise 337](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0337.png)

![noise 223](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0223.png)

![noise 453](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0453.png)

![noise 492](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0492.png)

![noise 73](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0073.png)

![noise 96](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0096.png)

![noise 830](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0830.png)

![noise 58](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0058.png)

![noise 947](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0947.png)

![noise 954](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0954.png)

![noise 835](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0835.png)

![noise 804](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0804.png)

![noise 766](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0766.png)

![noise 348](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0348.png)

![noise 739](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0739.png)

![noise 799](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0799.png)

![noise 575](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0575.png)

![noise 797](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0797.png)

![noise 14](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0014.png)

![noise 884](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0884.png)

![noise 741](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0741.png)

![noise 861](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0861.png)

![noise 703](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0703.png)

![noise 750](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0750.png)

![noise 403](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0403.png)

![noise 427](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0427.png)

![noise 622](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0622.png)

![noise 864](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0864.png)

![noise 600](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0600.png)

![noise 118](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0118.png)

![noise 31](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0031.png)

![noise 964](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0964.png)

![noise 21](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0021.png)

![noise 391](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0391.png)

![noise 691](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0691.png)

![noise 390](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0390.png)

![noise 152](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0152.png)

![noise 106](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0106.png)

![noise 105](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0105.png)

![noise 415](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0415.png)

![noise 721](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0721.png)

![noise 353](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0353.png)

![noise 582](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0582.png)

![noise 563](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0563.png)

![noise 195](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0195.png)

![noise 781](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0781.png)

![noise 879](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0879.png)

![noise 992](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0992.png)

![noise 728](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0728.png)

![noise 730](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0730.png)

![noise 613](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0613.png)

![noise 138](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0138.png)

![noise 814](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0814.png)

![noise 949](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0949.png)

![noise 180](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0180.png)

![noise 121](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0121.png)

![noise 792](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0792.png)

![noise 241](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0241.png)

![noise 169](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0169.png)

![noise 550](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0550.png)

![noise 512](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0512.png)

![noise 970](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0970.png)

![noise 706](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0706.png)

![noise 510](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0510.png)

![noise 682](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0682.png)

![noise 665](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0665.png)

![noise 411](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0411.png)

![noise 159](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0159.png)

![noise 717](visualizations/fs_gp_tau0_pair_gallery_20261203_v2/success/pair_0717.png)


---

## 4. Reproducing this report

| Step | Command / path |
| --- | --- |
| Pair PNGs + report | `venvs/diffusion-env/bin/python report_github/byu-diffusion-research/scripts/build_fs_gp_tau0_pair_gallery.py` |
| Manifest | `fs_gp_ckpt46000_20261124/manifest/noise_pair_manifest.jsonl` |
| Trajectories | `sampling/ckpt46000/trajectories/i{id:04d}_seed{s}.pt` → `states[0]` |

---

## 5. Related paths

- Sparse GP: `experiments/fmnist_tiny_crossmodel_20260930/fs_gp_ckpt46000_20261124/`
- Dense GP: `experiments/fmnist_tiny_crossmodel_20260930/fs_gp_ckpt46000_dense_tau100_20261125/`
- LPIPS block: `experiments/fmnist_tiny_crossmodel_20260930/sampling/ckpt46000/`
