# ALS ROCK2-Selective CNS Drug Rescue & Repurposing Triage

> **Pre-registered protocol:** All hypotheses, splits, CNS gates, and falsification tests were locked in [PROTOCOL.md](PROTOCOL.md) in **Commit 1 (`da98dc4`)** before running any modeling or screening code.

## 1. The Question

In Amyotrophic Lateral Sclerosis (ALS), inhibiting **`ROCK2`** protects motor neurons and curbs neuroinflammation (Phase 2a **ROCK-ALS** trial of Fasudil), whereas inhibiting **`ROCK1`** causes dose-limiting systemic hypotension—can an honest, AD-gated computational triage pipeline identify **BBB-penetrant, `ROCK2`-selective, `OpenSafety44`-clean** ALS candidates, and where do ML selectivity models actually break?

## 2. The Answer

1. **Selectivity Is Far Harder Than Potency:** Across **`2,412` human `ROCK2`**, **`940` human `ROCK1`**, and **`366` paired `ROCK2 + ROCK1`** compounds from **Papyrus 05.7++** (`DOI: 10.5281/zenodo.13787634`), only **19 / 366 (5.2%)** achieve $\ge 10\times$ `ROCK2` selectivity (median `+0.20` log units) because the inner ATP pocket (`7JNT`, `2.21 Å`) is **100% conserved** between isoforms. Subtracting two potency models (`pred_ROCK2 - pred_ROCK1`) fails on unseen scaffolds (**Spearman $\rho = 0.168$**); **direct paired $\Delta p\text{ChEMBL}$ regression** works **only In-Domain (`max Tanimoto ≥ 0.40`, $\rho = 0.531$)** and collapses Out-of-Domain ($\rho = 0.176$) and Temporally ($\rho = -0.275$).
2. **Honest Repurposing Negative Result:** Across **`2,131` `ChEMBL_37` approved drugs**, only **`49` (`2.30%`)** fall In-Domain for `ROCK2`, and **none** combine potent `ROCK2` activity, `ROCK2/ROCK1` selectivity, and clean BBB permeability (`Fasudil` passes BBB at `TPSA = 62.3 Å²` with near-zero selectivity `+0.056`; `Belumosudil` has higher selectivity `+0.241` but fails BBB at `TPSA = 104.8 Å²`, `MW = 452.5`, `cLogP = 4.82`).
3. **AD-Gated Lead Rescue:** Single-point medicinal-chemistry optimization around clinical anchors and top experimental `≥ 10×` `ROCK2`-selective scaffolds (`269` analogs; `4` exact Papyrus `ROCK2` duplicates excluded) yields **`112` strictly novel, AD-gated, BBB-passing, `OpenSafety44`-clean candidates**—led by `SEL_SCAFFOLD_2_H_to_F_120` and `SEL_SCAFFOLD_2_aza_swap_146` (`pred pChEMBL = 7.79–8.14`, `pred Δ = +0.85 to +0.90`, `TPSA = 60.5–73.3 Å²`, `HBD = 1`, `SA = 2.90`, `0` `OpenSafety44` alerts, `0` curated `BRENK`/`PAINS` alerts; `ALS MPO = 0.838` vs `0.525` Fasudil / `0.362` Belumosudil).

## 3. Main Figure

![ALS ROCK2 Validation Collapse and CNS Drug Rescue Triage](figures/main_figure.png)

### Pre-Registered Model Validation (RMSE & Spearman $\rho$)

| Task | Model | Random 5-Fold ($\rho$ / RMSE) | Scaffold 5-Fold ($\rho$ / RMSE) | In-AD $\ge 0.40$ ($\rho$) | Out-of-AD $< 0.40$ ($\rho$) | Temporal Split ($\rho$ / RMSE) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`ROCK2` Potency (`N=2,412`)** | `RF` | **0.828** / 0.741 | **0.758** / 0.849 | **0.731** | **0.328** | **0.269** / 1.235 |
| **`ROCK2` Potency (`N=2,412`)** | `Ridge` | 0.816 / 0.764 | 0.746 / 0.877 | — | — | **0.354** / 1.146 |
| **`ROCK1` Potency (`N=940`)** | `RF` | **0.819** / 0.684 | **0.754** / 0.772 | **0.771** | **0.421** | **0.364** / 1.244 |
| **`ROCK1` Potency (`N=940`)** | `Ridge` | 0.792 / 0.707 | 0.727 / 0.789 | — | — | **0.438** / 1.092 |
| **Paired Selectivity (Direct, `N=366`)** | `RF` | **0.559** / 0.445 | **0.568** / 0.445 | **0.531** | **0.176** | **-0.275** / 0.694 |
| **Paired Selectivity (Indirect `R2-R1`)** | `RF` | **0.192** / 0.580 | **0.168** / 0.616 | — | — | — |

*(Note: On Temporal splits, linear `Ridge` consistently outperformed `RandomForest` on both `ROCK2` and `ROCK1`—consistent with tree ensembles' inability to extrapolate outside historical training space.)*

### Clinical Anchors vs. Top Prioritized ALS Rescue Candidates

| Candidate | Anchor / Class | Pred `ROCK2` ($p\text{ChEMBL}$) | Pred $\Delta$ (`R2−R1`) | MW / `TPSA` (`Å²`) / `HBD` | `BBB_Pass` | `SA` | `Safety44` Alerts | Curated `BRENK` | `ALS MPO` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fasudil** | Phase 2a ROCK-ALS | 6.53 | +0.06 | 291 / **62.3** / 1 | **Yes** | 2.6 | 0 | 0 | 0.525 |
| **Belumosudil** | FDA cGVHD (`ROCK2`) | 6.23 | +0.24 | 453 / **104.8** / 3 | **No** | 2.8 | 0 | 0 | 0.362 |
| **`SEL_SCAFFOLD_2_H_to_F_120`** | Rescue (`H→F`) | **8.14** | **+0.85** | 378 / **60.5** / 1 | **Yes** | 2.90 | **0** | **0** | **0.838** |
| **`SEL_SCAFFOLD_2_aza_swap_146`** | Rescue (`cH→n`) | **7.79** | **+0.90** | 361 / **73.3** / 1 | **Yes** | 2.90 | **0** | **0** | **0.838** |
| **`SEL_SCAFFOLD_3_H_to_CH3_178`** | Rescue (`+CH3`) | **8.16** | **+0.75** | 375 / **73.3** / 1 | **Yes** | 3.01 | **0** | **0** | **0.830** |
| **`SEL_SCAFFOLD_2_aza_swap_150`** | Rescue (`cH→n`) | **7.58** | **+0.95** | 361 / **73.3** / 1 | **Yes** | 2.82 | **0** | **0** | **0.826** |

## 4. 3D Structural Biology Rationale (Human `ROCK2`, PDB `7JNT`, `2.21 Å`)

Inspecting the human `ROCK2` kinase domain co-crystallized with a potent selective inhibitor (`VFA`, PDB `7JNT`, `2.21 Å`) explains our ML selectivity result directly:
- **Core ATP Hinge & Gatekeeper (`MET169` `3.16 Å`, `GLU170` `3.01 Å`, `TYR171`, `MET172` `2.82 Å`)** and **Catalytic `LYS121` (`2.73 Å`) / DFG `ASP232` (`3.33 Å`)** are **100% conserved** between `ROCK2` and `ROCK1`.
- **`ROCK2` selectivity** therefore cannot rely on a simple gatekeeper mutation; it exploits subtle conformational differences in the **P-loop roof (`ILE98`, `PHE103` `3.20 Å`)** and **C-terminal hydrophobic clamp (`PHE384` `3.50 Å`)**—explaining why 2D fingerprints interpolate selectivity In-Domain ($\rho = 0.531$) but cannot extrapolate across unrelated scaffolds ($\rho = 0.176$).

## 5. Wet-Lab Shrink Funnel (`112` → `Top 8` Diverse Candidates, `wetlab_shrink_funnel.py`)

Applying four additional translational filters—calibrated directly against the co-crystallized `7JNT` selective inhibitor **`VFA`** (`Shape_Tanimoto_3D = 0.444`, `1` clash, `MET172 = 2.80 Å`) and negative control **`Atorvastatin`** (`8` severe clashes at `1.06 Å`)—narrows `112` strictly novel analogs down to **`8` diverse, zero-clash wet-lab candidates**:

- **Funnel attrition:** `112` (novel AD-gated) $\rightarrow$ **`65`** (`ROCK2 ≥ 7.5`, $\Delta \ge 0.60$) $\rightarrow$ **`63`** (`0` curated reactivity alerts) $\rightarrow$ **`32`** (`ESOL LogS ≥ -5.0`, `≤ 1` basic aliphatic amine) $\rightarrow$ **`22`** (`7JNT` 3D fit: `≤ 1` clash, `Shape ≥ 0.40`, `MET172 ≤ 3.5 Å`) $\rightarrow$ **`Top 8`** diverse candidates spanning `SEL_SCAFFOLD_2`, `SEL_SCAFFOLD_3`, and `SEL_SCAFFOLD_4` (**all 8 with `0` severe 3D clashes and `2.84–2.96 Å` `MET172` hinge geometry**).
- **2FA Verification (`8/8` passed):** Independent RDKit re-check confirmed `0` filter violations and `0` Papyrus duplicates; **`Safety44` AD caveat:** only `0–1 / 34` Safety44 targets were In-Domain (`hERG` is `OUT_OF_DOMAIN`).

| Rank | Candidate | Scaffold / Edit | Pred `R2` / $\Delta$ | `TPSA` / `ESOL` | 3D Shape / Clashes / `MET172` | `SA` | `Safety44` In-AD |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | **`SEL_SCAFFOLD_3_aza_swap_186`** | S3 / `cH→n` | 7.52 / +0.72 | 86.2 / **-4.16** | **0.613** / **0** / 2.92 Å | 3.12 | 0 / 34 |
| 2 | **`SEL_SCAFFOLD_2_aza_swap_150`** | S2 / `cH→n` | 7.58 / **+0.95** | **73.3** / -4.54 | 0.432 / **0** / 2.92 Å | **2.82** | 1 / 34 |
| 3 | **`SEL_SCAFFOLD_2_aza_swap_149`** | S2 / `cH→n` | 7.70 / **+0.90** | **73.3** / -4.54 | 0.434 / **0** / 2.91 Å | 2.93 | 1 / 34 |
| 4 | **`SEL_SCAFFOLD_3_aza_swap_188`** | S3 / `cH→n` | 7.56 / +0.74 | 86.2 / **-4.16** | 0.473 / **0** / 2.96 Å | 3.05 | 1 / 34 |
| 5 | **`SEL_SCAFFOLD_3_H_to_F_160`** | S3 / `H→F` | **7.85** / +0.73 | **73.3** / -4.72 | 0.499 / **0** / 2.89 Å | 3.03 | 1 / 34 |
| 6 | **`SEL_SCAFFOLD_2_aza_swap_153`** | S2 / `cH→n` | 7.59 / +0.74 | **73.3** / -4.54 | 0.438 / **0** / 2.90 Å | 2.92 | 1 / 34 |
| 7 | **`SEL_SCAFFOLD_3_H_to_CH3_176`** | S3 / `+CH3` | 7.63 / +0.81 | **73.3** / -4.80 | 0.459 / **0** / 2.90 Å | 3.00 | 0 / 34 |
| 8 | **`SEL_SCAFFOLD_4_aza_swap_225`** | S4 / `cH→n` | 7.62 / +0.72 | 76.6 / -4.65 | 0.458 / **0** / **2.84 Å** | 2.95 | 0 / 34 |

## 6. Wet-Lab Falsification Plan (What Would Prove or Disprove These Hits?)

Computational rankings are hypotheses, never proof. To falsify or confirm the top 5 rescue candidates:
1. **Biochemical selectivity:** Paired human recombinant `ROCK2` & `ROCK1` $K_i$ / $IC_{50}$ assays (at matched $K_m$ ATP concentration) — falsified if `ROCK2` $IC_{50} > 100\text{ nM}$ or `ROCK1/ROCK2` selectivity $< 10\times$.
2. **BBB & efflux:** `MDCK-MDR1` bidirectional permeability (`ER < 2.5`) + `PAMPA-BBB` — falsified if P-gp efflux traps the drug outside the CNS despite `TPSA < 75 Å²`.
3. **Secondary pharmacology:** Full Eurofins `SafetyScreen44` panel (explicitly covering the **10 / 44 public blind-spot targets** from Project 3—especially cardiac `CACNA1C`/`KCNQ1` and CNS `GABRA1`/`GRIN1`/`CHRNA4` ion channels!) + broad kinome panel (`KINOMEscan`) to rule out off-target kinase toxicity.

## 6. How to Reproduce

```powershell
pip install -r requirements.txt
python data/extract_rock_data.py
python benchmark_rock.py
python run_als_triage.py
python make_figure.py
```

Requires `../mini_project_03_open_safety44/models/opensafety44_bundle.joblib` for the `OpenSafety44` safety screen. All runs are deterministic (`SEED = 42`).

## 7. Limitations

- **2D ML selectivity cannot model 3D loop flexibility or water networks:** Direct `Delta_pChEMBL` predictions are reliable only In-Domain (`max Tanimoto >= 0.40`); final analog ranking should be followed by **3D co-folding / FEP** before synthesis.
- **Safety44 abstention is not proof of safety:** Independent verification ([verify_capstone.py](verify_capstone.py)) confirmed `0` high-risk In-Domain `OpenSafety44` alerts on the top 10 rescue candidates, **but only `1 / 34` Safety44 targets was In-Domain (`hERG`/`KCNH2` was `OUT_OF_DOMAIN`)**—meaning `33 / 34` off-targets remain unverified computationally and require wet-lab `SafetyScreen44` + hERG patch-clamp assays.
- **No P-gp efflux model:** `TPSA < 90 Å²` and `HBD <= 3` are strong passive-BBB proxies but do not guarantee escape from active P-gp efflux (`MDCK-MDR1` required).
- **Small paired selectivity set (`N = 366`, only `19` $\ge 10\times$ selective):** Limits Temporal generalization ($\rho = -0.275$) and reinforces why experimental counter-assays remain mandatory.

## 8. Independent Verification Audit (`verify_capstone.py`)

- **Y-Scrambling Permutation Null:** Shuffling labels collapses Bemis–Murcko Scaffold Spearman $\rho$ from `+0.758` $\rightarrow$ **`+0.039`** (`ROCK2`) and from `+0.568` $\rightarrow$ **`+0.0005`** (`Paired Selectivity`), ruling out random-noise fitting.
- **Positive vs. Negative Drug Controls:** **`5 / 5`** known ROCK inhibitors (`Y-27632`, `Fasudil`, `Ripasudil`, `Belumosudil`, `Netarsudil`) pass `IN_DOMAIN`; **`10 / 10`** unrelated approved drugs (`Aspirin`, `Metformin`, `Caffeine`, `Ibuprofen`, `Acetaminophen`, `Omeprazole`, `Warfarin`, `Morphine`, `Penicillin G`, `Atorvastatin`) are rejected as `OUT_OF_DOMAIN` (`max Tanimoto = 0.13–0.31`).
- **Shortlist Integrity (Built-in + Independent 2FA Check):** `112 / 112` valid RDKit structures, `112 / 112` unique `InChIKey`s, `0` filter violations, **`0 / 112`** duplicates against Papyrus `ROCK2` (`112 / 112` strictly novel analogs), `112 / 112` retain the aromatic hinge-binding nitrogen (`MET172`), and `15 / 15` top hits embed into valid 3D `ETKDGv3 + MMFF94` geometries.
