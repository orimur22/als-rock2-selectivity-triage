# Data Provenance

- **Bioactivity Source:** Curated **Papyrus 05.7++** (`05.7++_combined_set_without_stereochemistry.tsv.xz`, Zenodo DOI `10.5281/zenodo.13787634`), extracted via `extract_rock_data.py`.
  - **Human `ROCK2` (`O75116`):** `2,412` unique compounds (deduplicated by 14-char `InChIKey` connectivity, median `pChEMBL = 7.29`, years `1997–2022`).
  - **Human `ROCK1` (`Q13464`):** `940` unique compounds (median `pChEMBL = 6.20`, years `1997–2021`).
  - **Paired `ROCK2 + ROCK1` (`rock2_rock1_paired.csv`):** `366` compounds assayed on both isoforms (`19` with `>= 10x` `ROCK2` selectivity, `Delta_pChEMBL >= 1.0`; median `+0.20`).
- **Approved Drugs Repurposing Library (`approved_drugs_parents.csv`):** `2,131` standardized, `InChIKey`-deduplicated `ChEMBL_37` organic approved small molecules (`max_phase = 4`).
- **Structural Alert Subset (`brenk_reactivity_subset.txt`):** Curated 68-pattern reactivity-only `BRENK` subset from Project 1 (`pains-approved-drugs-audit`).
- **Off-Target Safety Panel:** 34-target `OpenSafety44` AD-gated model bundle from Project 3 (`open-safety44`).
