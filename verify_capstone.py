"""Independent 5-Point Verification & 2-Factor Authentication Audit for capstone_als_rock2_triage."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, Lipinski
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from features import featurize_mol, max_tanimoto_to_ref, parse_and_clean
from benchmark_rock import load_featurized
from run_als_triage import CLINICAL_ANCHORS, SAFETY44_BUNDLE_PATH, score_molecules, train_rock_models
from features import build_alert_annotators
import joblib

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"


def check_1_y_scrambling() -> dict:
    print("=== CHECK 1: Y-SCRAMBLING (PERMUTATION NULL TEST) ===")
    out = {}
    for name, fname, ycol in [
        ("ROCK2_potency", "rock2_curated.csv", "pchembl"),
        ("Paired_Delta_direct", "rock2_rock1_paired.csv", "delta_pchembl"),
    ]:
        df, X_fp, X_desc, scafs, y = load_featurized(DATA_DIR / fname, ycol)
        rng = np.random.default_rng(999)
        y_shuf = rng.permutation(y)
        splits = list(GroupKFold(n_splits=5).split(X_fp, y_shuf, groups=scafs))
        oof = np.zeros(len(y))
        for tr, te in splits:
            sc = StandardScaler()
            X_tr = np.hstack([X_fp[tr], sc.fit_transform(X_desc[tr])])
            X_te = np.hstack([X_fp[te], sc.transform(X_desc[te])])
            rf = RandomForestRegressor(n_estimators=100, max_features="sqrt", random_state=42, n_jobs=-1)
            rf.fit(X_tr, y_shuf[tr])
            oof[te] = rf.predict(X_te)
        rho_null = float(spearmanr(y_shuf, oof).statistic)
        out[name] = round(rho_null, 4)
        print(f"  {name:22s}: Scrambled-label Scaffold Spearman rho = {rho_null:+.4f} (expected ~0.00)")
    return out


def check_2_positive_and_negative_controls(rock_models, safety_bundle, annotate_alerts) -> pd.DataFrame:
    print("\n=== CHECK 2: POSITIVE (KNOWN ROCK) VS. NEGATIVE (NON-ROCK) CONTROLS ===")
    controls = [
        # Positive controls (known ROCK inhibitors, incl. Y-27632!)
        ("Y-27632 (Pos Ctrl)", "Positive", "C[C@H](N)c1ccc(C(=O)Nc2ccncc2)cc1"),
        ("FASUDIL (Pos Ctrl)", "Positive", CLINICAL_ANCHORS["FASUDIL"]),
        ("RIPASUDIL (Pos Ctrl)", "Positive", CLINICAL_ANCHORS["RIPASUDIL"]),
        ("BELUMOSUDIL (Pos Ctrl)", "Positive", CLINICAL_ANCHORS["BELUMOSUDIL"]),
        ("NETARSUDIL (Pos Ctrl)", "Positive", CLINICAL_ANCHORS["NETARSUDIL"]),
        # Negative controls (10 unrelated approved drugs)
        ("ASPIRIN", "Negative", "CC(=O)Oc1ccccc1C(=O)O"),
        ("METFORMIN", "Negative", "CN(C)C(=N)NC(=N)N"),
        ("CAFFEINE", "Negative", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
        ("IBUPROFEN", "Negative", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
        ("ACETAMINOPHEN", "Negative", "CC(=O)Nc1ccc(O)cc1"),
        ("OMEPRAZOLE", "Negative", "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1"),
        ("WARFARIN", "Negative", "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"),
        ("MORPHINE", "Negative", "CN1CC[C@]23c4c5ccc(O)c4O[C@H]2[C@@H](O)C=C[C@H]3[C@H]1C5"),
        ("PENICILLIN G", "Negative", "CC1(C)S[C@@H]2[C@H](NC(=O)Cc3ccccc3)C(=O)N2[C@H]1C(=O)O"),
        ("ATORVASTATIN", "Negative", "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CC[C@@H](O)C[C@@H](O)CC(=O)O"),
    ]
    recs = [{"name": n, "group": g, "SMILES": s} for n, g, s in controls]
    res = score_molecules(recs, rock_models, safety_bundle, annotate_alerts)
    print(res[["name", "group", "pred_ROCK2_pChEMBL", "max_sim_ROCK2", "ROCK2_AD", "pred_Delta_ROCK2_ROCK1"]].to_string(index=False))
    pos_in_ad = int((res[res["group"] == "Positive"]["ROCK2_AD"] == "IN_DOMAIN").sum())
    neg_out_ad = int((res[res["group"] == "Negative"]["ROCK2_AD"] == "OUT_OF_DOMAIN").sum())
    print(f"  Positive controls IN_DOMAIN: {pos_in_ad} / 5 | Negative controls rejected OUT_OF_DOMAIN: {neg_out_ad} / 10")
    return res


def check_3_independent_filter_and_novelty_audit() -> dict:
    short = pd.read_csv(DATA_DIR / "top_als_rescue_shortlist.csv")
    print(f"\n=== CHECK 3: INDEPENDENT RE-VERIFICATION OF ALL {len(short)} SHORTLIST CANDIDATES ===")
    r2 = pd.read_csv(DATA_DIR / "rock2_curated.csv")
    known_conns = set(r2["connectivity"])

    n_valid = 0
    iks = set()
    n_known_in_papyrus = 0
    n_hinge_ok = 0
    n_3d_ok = 0
    violations = []

    # Classic ROCK hinge-binding aromatic nitrogen acceptor motif (pyridine/pyrimidine/isoquinoline/indazole)
    hinge_smarts = Chem.MolFromSmarts("[nX2;r6,r5]")

    for i, r in enumerate(short.itertuples(index=False)):
        mol = Chem.MolFromSmiles(r.SMILES)
        if mol is None:
            violations.append(f"Invalid SMILES: {r.name}")
            continue
        n_valid += 1
        ik = Chem.MolToInchiKey(mol)
        iks.add(ik)
        if ik.split("-")[0] in known_conns:
            n_known_in_papyrus += 1
        if mol.HasSubstructMatch(hinge_smarts):
            n_hinge_ok += 1

        # Independently recompute BBB descriptors from SMILES
        mw = Descriptors.MolWt(mol)
        clogp = Descriptors.MolLogP(mol)
        tpsa = Descriptors.TPSA(mol)
        hbd = Lipinski.NumHDonors(mol)
        if not (mw <= 450.0 and tpsa < 90.0 and 1.0 <= clogp <= 4.5 and hbd <= 3):
            violations.append(f"BBB violation on {r.name}: MW={mw:.1f}, TPSA={tpsa:.1f}, cLogP={clogp:.2f}, HBD={hbd}")
        if r.SA_Score > 4.5 or r.Safety44_HighRisk_Alerts != 0 or r.ROCK2_AD != "IN_DOMAIN" or r.Sel_AD != "IN_DOMAIN":
            violations.append(f"Gate violation on {r.name}")

        # 3D ETKDGv3 + MMFF94 conformer check on top 15 candidates
        if i < 15:
            m3d = Chem.AddHs(mol)
            params = AllChem.ETKDGv3()
            params.randomSeed = 42
            status = AllChem.EmbedMolecule(m3d, params)
            if status == 0 and AllChem.MMFFHasAllMoleculeParams(m3d):
                AllChem.MMFFOptimizeMolecule(m3d, maxIters=200)
                n_3d_ok += 1

    print(f"  Valid RDKit molecules: {n_valid} / {len(short)} | Unique InChIKeys: {len(iks)} / {len(short)}")
    print(f"  Hard-filter violations: {len(violations)}")
    print(f"  Already exact matches in Papyrus ROCK2: {n_known_in_papyrus} / {len(short)} (truly novel analogs: {len(short) - n_known_in_papyrus})")
    print(f"  Preserve aromatic hinge-binding N motif: {n_hinge_ok} / {len(short)}")
    print(f"  Top 15 valid 3D ETKDGv3 + MMFF94 geometries: {n_3d_ok} / 15")

    print("\n=== CHECK 4: HONEST OPENSAFETY44 COVERAGE ON TOP 10 SHORTLIST ===")
    top10 = short.head(10)
    print(top10[["name", "parent_anchor", "sim_to_parent", "Safety44_InAD_Targets", "Safety44_HighRisk_Alerts", "hERG_AD", "hERG_Prob", "n_reactivity_alerts", "ALS_MPO_Score"]].to_string(index=False))
    return {
        "n_shortlist": int(len(short)),
        "n_valid": n_valid,
        "n_unique_inchikeys": len(iks),
        "n_violations": len(violations),
        "n_already_in_papyrus": n_known_in_papyrus,
        "n_novel_analogs": int(len(short) - n_known_in_papyrus),
        "n_hinge_preserved": n_hinge_ok,
        "top15_3d_valid": n_3d_ok,
        "median_safety44_in_ad_top10": float(top10["Safety44_InAD_Targets"].median()),
    }


def main() -> None:
    y_scram = check_1_y_scrambling()
    rock_models = train_rock_models()
    safety_bundle = joblib.load(SAFETY44_BUNDLE_PATH)
    annotate_alerts = build_alert_annotators(DATA_DIR / "brenk_reactivity_subset.txt")
    check_2_positive_and_negative_controls(rock_models, safety_bundle, annotate_alerts)
    c3 = check_3_independent_filter_and_novelty_audit()
    report = {"y_scrambling_scaffold_rho": y_scram, "shortlist_audit": c3}
    (DATA_DIR / "verification_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nSaved independent verification audit -> data/verification_audit.json")


if __name__ == "__main__":
    main()
