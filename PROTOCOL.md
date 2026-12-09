# Pre-Registered Protocol: ALS ROCK2-Selective CNS Drug Rescue & Repurposing Triage

**Date locked:** 2026-12-09 (committed prior to running any model or screening evaluation)  
**Target:** Human Rho-associated protein kinase 2 (`ROCK2`, UniProt `O75116`)  
**Primary Off-Target:** Human Rho-associated protein kinase 1 (`ROCK1`, UniProt `Q13464` — systemic hypotension liability)  
**Disease Context:** Amyotrophic Lateral Sclerosis (ALS), motivated by the Phase 2a ROCK-ALS trial of pan-ROCK inhibitor Fasudil and the clinical need for brain-penetrant, `ROCK2`-selective inhibitors.

---

## 1. Hypotheses Locked Before Execution

1. **H1 (Potency Generalization):** Continuous `pChEMBL` models (`RandomForest` and `Ridge` on chiral `ECFP4-2048 + 8 RDKit descriptors`) will show meaningful predictive accuracy on `ROCK2` and `ROCK1` under 5-fold Random Split, drop under 5-fold Bemis–Murcko Scaffold and Temporal Splits, and degrade sharply Out-of-Domain (`max Tanimoto < 0.40`).
2. **H2 (Selectivity Is Harder Than Potency):** Predicting paired `ROCK2/ROCK1` selectivity (`Delta_pChEMBL = pChEMBL_ROCK2 - pChEMBL_ROCK1`) across unseen scaffolds will be substantially harder than predicting single-target potency (we will compare indirect `pred(ROCK2) - pred(ROCK1)` vs. direct `Delta_pChEMBL` regression and report negative results plainly if scaffold selectivity fails).
3. **H3 (Clinical Anchor CNS/Selectivity Trade-off):** Approved ROCK inhibitors (`Fasudil`, `Belumosudil`) illustrate the core ALS drug-discovery trade-off between **BBB permeability** (`TPSA < 90 A^2`, `MW <= 450`, `HBD <= 3`) and **`ROCK2/ROCK1` selectivity**, and AD-gated multi-objective triage (`Potency + Selectivity + CNS/BBB + SA Score + OpenSafety44 + Curated Brenk Annotations`) will separate actionable CNS-compatible candidates from Out-of-Domain hallucinations.

---

## 2. Pre-Registered Data & Evaluation Rules (`SEED = 42`)

- **Data Source:** Curated `Papyrus 05.7++` (`DOI: 10.5281/zenodo.13787634`) exact quantitative human bioactivity (`O75116` for `ROCK2`, `Q13464` for `ROCK1`), deduplicated by 14-char `InChIKey` connectivity block (median `pChEMBL`).
- **Splits:**
  1. 5-fold Random CV (`KFold(n_splits=5, shuffle=True, random_state=42)`)
  2. 5-fold Bemis–Murcko Scaffold CV (`GroupKFold(n_splits=5)`)
  3. Temporal Split (train on earliest ~80% by `Year`, test on newest ~20%)
- **Metrics:** Primary = **RMSE** and **Spearman rho** (not `R^2` alone), stratified by **In-Domain (`max Tanimoto >= 0.40`)** vs. **Out-of-Domain (`< 0.40`)**.
- **Baselines:** `Ridge` (`alpha=10.0`), `RandomForestRegressor` (`n_estimators=200`), and `2-Descriptor Confounding Baseline (MW + cLogP)`.

---

## 3. Pre-Registered Triage Criteria (ALS CNS Profile)

- **BBB / CNS-Compatible Gate (Soft/Composite):** `MW <= 450 Da`, `TPSA < 90 A^2` (ideal `40-70 A^2`), `cLogP in [1.0, 4.5]`, `HBD <= 3`, `SA Score <= 4.5` (evaluated via continuous CNS desirability `0-1`, not blind binary elimination of clinical anchors).
- **Structural Alerts (Project 1):** `PAINS_A/B/C` and the curated 68-pattern reactivity-only `BRENK` subset applied strictly as **annotations**, never hard gates.
- **Novelty (Project 2):** Report exact `ECFP4` `max Tanimoto` to known `ROCK2` ligands and clinical anchors (`Fasudil`, `Belumosudil`), calibrated by molecule size rather than a blind `0.85` cutoff.
- **Off-Target Safety (Project 3):** Screen every shortlisted candidate with `OpenSafety44` (`34` human Bowes targets with **Applicability Domain gating `max Tanimoto >= 0.40`**).
- **Experimental Falsification Plan:** State exact wet-lab biochemical (`ROCK2` & `ROCK1` $K_i$/$IC_{50}$), BBB (`MDCK-MDR1` efflux + `PAMPA-BBB`), and secondary-pharmacology (`SafetyScreen44`, especially the 10 public blind-spot ion channels) assays required to falsify or confirm every prioritized hit.
