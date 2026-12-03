# FMNIST tiny cross-model — F/S cohorts, multi-τ gradient proximity, and τ=0 pair gallery

**요약 (KR):** ckpt **46k**에서 τ=0 **max LPIPS** 상·하위 10%로 **Failure 100 / Success 100** noise를 고정하고, noise마다 **max-LPIPS 모델 쌍**에 대해 DDIM trajectory latent에서 **mid-block gradient proximity (GP)** 를 여러 τ에서 측정했다. 본 문서는 실험 설계·요약 표·**τ=0 최종 생성물(모델 쌍 200)** 시각 갤러리(GP·LPIPS를 각 타일 헤더에 표기)를 한곳에 모은다.

## Abstract

Using the same five independently trained FashionMNIST 32×32 U-Nets (EMA step **46,000**) and **fixed noise** pool as the September 2026 tiny cross-model study, we anchor **100 Failure** and **100 Success** noise IDs by **τ=0 max LPIPS** (top / bottom decile). For each ID we take the **maximum-LPIPS model pair** (tie-break: lexicographic seeds). **Gradient proximity** is the cosine similarity of concatenated mid-block projected gradients on the **shared DDIM trajectory** latent at timestep **τ**. We report compact F vs S summary tables for the **sparse** five-snapshot run and the **dense** early-τ extension, then a full **τ=0 pair gallery** (LPIPS + GP@0 on every figure).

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

---

## 2. Results — F vs S mean GP

### 2.1 Run A (sparse τ)

| τ | F mean GP | S mean GP | S − F | Bootstrap 95% CI (S−F) |
| ---:| ---:| ---:| ---:| --- |
| 999 | +1.481e-03 | −9.316e-04 | −2.413e-03 | [−3.11e-03, −1.73e-03] |
| 750 | +3.640e-04 | +1.011e-04 | −2.629e-04 | [−5.96e-04, +5.52e-05] |
| 500 | −1.888e-04 | −3.870e-05 | +1.501e-04 | [+1.36e-06, +3.01e-04] |
| 250 | −1.263e-04 | −4.775e-05 | +7.859e-05 | [−5.83e-05, +2.14e-04] |
| 0 | −5.198e-05 | −2.864e-05 | +2.335e-05 | [−8.91e-05, +1.34e-04] |

_Source:_ `experiments/.../fs_gp_ckpt46000_20261124/analysis_timestep_extension/timestep_summary.csv` (n = 200 per τ)._

**Reading guide:** At **τ = 999**, Failure trajectories show **higher** mean GP than Success (S−F < 0 with CI excluding 0). Toward **τ = 0**, group means shrink toward zero and the F/S gap loses significance (CI crosses 0 at τ = 0).

### 2.2 Run B (dense early τ)

| τ | F mean GP | S mean GP | S − F | Bootstrap 95% CI (S−F) |
| ---:| ---:| ---:| ---:| --- |
| 999 | +1.481e-03 | −9.316e-04 | −2.413e-03 | [−3.11e-03, −1.73e-03] |
| 900 | +1.309e-03 | −5.366e-04 | −1.846e-03 | [−2.42e-03, −1.31e-03] |
| 800 | +3.384e-04 | −1.750e-05 | −3.559e-04 | [−7.57e-04, +4.01e-05] |
| 700 | +3.386e-04 | +9.087e-05 | −2.478e-04 | [−5.18e-04, +2.02e-05] |
| 600 | +7.03e-07 | +4.980e-05 | +4.910e-05 | [−1.37e-04, +2.32e-04] |
| 500 | −1.902e-04 | −3.728e-05 | +1.529e-04 | [+4.18e-06, +3.03e-04] |

_Source:_ `experiments/.../fs_gp_ckpt46000_dense_tau100_20261125/analysis/timestep_summary.csv`._

The **999 → 500** grid shows the largest **Success − Failure** separation at **τ = 999**, with diminishing effect sizes toward mid-τ; see paired validation reports in the experiment folders for pair-24 controls and legacy overlap checks.

---

## 3. τ=0 pair gallery (n = 200)

Each panel shows the **τ=0 DDIM output** for the manifest-selected model pair (left = `seed_a`, right = `seed_b`). The **header line** on every PNG reports **LPIPS@0** and **GP@τ=0** from the sparse Run A merge (recomputed LPIPS matched CSV to **1e−5** in preflight).

### 3.1 Failure cohort

Sorted by τ=0 max LPIPS (Failure: descending; Success: ascending). Each tile header lists **LPIPS** and **GP@τ=0**.

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0885.png" alt="noise 885" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0196.png" alt="noise 196" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0321.png" alt="noise 321" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0660.png" alt="noise 660" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0354.png" alt="noise 354" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0367.png" alt="noise 367" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0806.png" alt="noise 806" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0143.png" alt="noise 143" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0072.png" alt="noise 72" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0464.png" alt="noise 464" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0484.png" alt="noise 484" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0822.png" alt="noise 822" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0181.png" alt="noise 181" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0055.png" alt="noise 55" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0745.png" alt="noise 745" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0075.png" alt="noise 75" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0499.png" alt="noise 499" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0379.png" alt="noise 379" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0103.png" alt="noise 103" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0743.png" alt="noise 743" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0222.png" alt="noise 222" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0502.png" alt="noise 502" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0153.png" alt="noise 153" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0712.png" alt="noise 712" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0969.png" alt="noise 969" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0221.png" alt="noise 221" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0677.png" alt="noise 677" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0276.png" alt="noise 276" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0918.png" alt="noise 918" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0302.png" alt="noise 302" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0808.png" alt="noise 808" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0690.png" alt="noise 690" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0063.png" alt="noise 63" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0307.png" alt="noise 307" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0997.png" alt="noise 997" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0384.png" alt="noise 384" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0671.png" alt="noise 671" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0509.png" alt="noise 509" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0446.png" alt="noise 446" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0746.png" alt="noise 746" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0347.png" alt="noise 347" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0227.png" alt="noise 227" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0966.png" alt="noise 966" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0928.png" alt="noise 928" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0188.png" alt="noise 188" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0608.png" alt="noise 608" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0632.png" alt="noise 632" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0788.png" alt="noise 788" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0300.png" alt="noise 300" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0253.png" alt="noise 253" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0595.png" alt="noise 595" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0299.png" alt="noise 299" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0597.png" alt="noise 597" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0185.png" alt="noise 185" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0283.png" alt="noise 283" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0437.png" alt="noise 437" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0128.png" alt="noise 128" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0559.png" alt="noise 559" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0172.png" alt="noise 172" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0213.png" alt="noise 213" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0536.png" alt="noise 536" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0568.png" alt="noise 568" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0565.png" alt="noise 565" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0518.png" alt="noise 518" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0318.png" alt="noise 318" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0891.png" alt="noise 891" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0401.png" alt="noise 401" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0025.png" alt="noise 25" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0856.png" alt="noise 856" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0920.png" alt="noise 920" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0130.png" alt="noise 130" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0334.png" alt="noise 334" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0139.png" alt="noise 139" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0297.png" alt="noise 297" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0324.png" alt="noise 324" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0996.png" alt="noise 996" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0359.png" alt="noise 359" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0199.png" alt="noise 199" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0366.png" alt="noise 366" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0214.png" alt="noise 214" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0375.png" alt="noise 375" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0142.png" alt="noise 142" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0281.png" alt="noise 281" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0242.png" alt="noise 242" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0095.png" alt="noise 95" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0263.png" alt="noise 263" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0821.png" alt="noise 821" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0064.png" alt="noise 64" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0646.png" alt="noise 646" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0757.png" alt="noise 757" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0654.png" alt="noise 654" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0051.png" alt="noise 51" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0298.png" alt="noise 298" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0637.png" alt="noise 637" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0577.png" alt="noise 577" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0917.png" alt="noise 917" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0500.png" alt="noise 500" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0731.png" alt="noise 731" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0562.png" alt="noise 562" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/failure/pair_0516.png" alt="noise 516" width="420"/></td>
</tr></table>


### 3.2 Success cohort

Sorted by τ=0 max LPIPS (Failure: descending; Success: ascending). Each tile header lists **LPIPS** and **GP@τ=0**.

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0727.png" alt="noise 727" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0173.png" alt="noise 173" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0236.png" alt="noise 236" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0226.png" alt="noise 226" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0546.png" alt="noise 546" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0067.png" alt="noise 67" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0006.png" alt="noise 6" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0673.png" alt="noise 673" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0010.png" alt="noise 10" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0164.png" alt="noise 164" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0003.png" alt="noise 3" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0425.png" alt="noise 425" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0801.png" alt="noise 801" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0212.png" alt="noise 212" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0111.png" alt="noise 111" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0702.png" alt="noise 702" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0122.png" alt="noise 122" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0780.png" alt="noise 780" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0967.png" alt="noise 967" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0847.png" alt="noise 847" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0774.png" alt="noise 774" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0262.png" alt="noise 262" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0349.png" alt="noise 349" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0056.png" alt="noise 56" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0628.png" alt="noise 628" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0719.png" alt="noise 719" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0215.png" alt="noise 215" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0764.png" alt="noise 764" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0099.png" alt="noise 99" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0394.png" alt="noise 394" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0604.png" alt="noise 604" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0337.png" alt="noise 337" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0223.png" alt="noise 223" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0453.png" alt="noise 453" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0492.png" alt="noise 492" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0073.png" alt="noise 73" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0096.png" alt="noise 96" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0830.png" alt="noise 830" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0058.png" alt="noise 58" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0947.png" alt="noise 947" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0954.png" alt="noise 954" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0835.png" alt="noise 835" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0804.png" alt="noise 804" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0766.png" alt="noise 766" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0348.png" alt="noise 348" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0739.png" alt="noise 739" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0799.png" alt="noise 799" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0575.png" alt="noise 575" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0797.png" alt="noise 797" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0014.png" alt="noise 14" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0884.png" alt="noise 884" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0741.png" alt="noise 741" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0861.png" alt="noise 861" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0703.png" alt="noise 703" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0750.png" alt="noise 750" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0403.png" alt="noise 403" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0427.png" alt="noise 427" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0622.png" alt="noise 622" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0864.png" alt="noise 864" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0600.png" alt="noise 600" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0118.png" alt="noise 118" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0031.png" alt="noise 31" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0964.png" alt="noise 964" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0021.png" alt="noise 21" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0391.png" alt="noise 391" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0691.png" alt="noise 691" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0390.png" alt="noise 390" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0152.png" alt="noise 152" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0106.png" alt="noise 106" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0105.png" alt="noise 105" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0415.png" alt="noise 415" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0721.png" alt="noise 721" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0353.png" alt="noise 353" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0582.png" alt="noise 582" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0563.png" alt="noise 563" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0195.png" alt="noise 195" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0781.png" alt="noise 781" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0879.png" alt="noise 879" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0992.png" alt="noise 992" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0728.png" alt="noise 728" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0730.png" alt="noise 730" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0613.png" alt="noise 613" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0138.png" alt="noise 138" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0814.png" alt="noise 814" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0949.png" alt="noise 949" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0180.png" alt="noise 180" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0121.png" alt="noise 121" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0792.png" alt="noise 792" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0241.png" alt="noise 241" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0169.png" alt="noise 169" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0550.png" alt="noise 550" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0512.png" alt="noise 512" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0970.png" alt="noise 970" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0706.png" alt="noise 706" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0510.png" alt="noise 510" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0682.png" alt="noise 682" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0665.png" alt="noise 665" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0411.png" alt="noise 411" width="420"/></td>
</tr></table>

<table><tr>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0159.png" alt="noise 159" width="420"/></td>
<td valign="top"><img src="visualizations/fs_gp_tau0_pair_gallery_20261203/success/pair_0717.png" alt="noise 717" width="420"/></td>
</tr></table>


---

## 4. Reproducing this report

| Step | Command / path |
| --- | --- |
| Pair PNGs | `venvs/diffusion-env/bin/python report_github/byu-diffusion-research/scripts/build_fs_gp_tau0_pair_gallery.py` |
| Manifest | `fs_gp_ckpt46000_20261124/manifest/noise_pair_manifest.jsonl` |
| Trajectories | `sampling/ckpt46000/trajectories/i{id:04d}_seed{s}.pt` → `states[0]` |

---

## 5. Related paths

- Sparse GP: `experiments/fmnist_tiny_crossmodel_20260930/fs_gp_ckpt46000_20261124/`
- Dense GP: `experiments/fmnist_tiny_crossmodel_20260930/fs_gp_ckpt46000_dense_tau100_20261125/`
- LPIPS block: `experiments/fmnist_tiny_crossmodel_20260930/sampling/ckpt46000/`
