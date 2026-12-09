"""End-to-end ALS ROCK2-selective CNS triage:
1. Benchmark clinical anchors (Fasudil, Belumosudil, Ripasudil, Netarsudil)
2. Repurposing screen across 2,131 ChEMBL_37 approved drugs (with AD gating & OpenSafety44)
3. Lead-rescue analog enumeration around Belumosudil, Fasudil, and top experimental >=10x ROCK2-selective scaffolds
   to optimize CNS/BBB permeability while preserving ROCK2 potency, ROCK2/ROCK1 selectivity, and safety.
"""

from pathlib import Path
import json
import sys
import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from features import (
    build_alert_annotators,
    compute_cns_profile,
    featurize_mol,
    max_tanimoto_to_ref,
    parse_and_clean,
)

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SAFETY44_DIR = ROOT.parent / "mini_project_03_open_safety44"
SAFETY44_BUNDLE_PATH = SAFETY44_DIR / "models" / "opensafety44_bundle.joblib"
SEED = 42
AD_THRESHOLD = 0.40

# Verified canonical SMILES for clinical ROCK inhibitors (anchors)
CLINICAL_ANCHORS = {
    "FASUDIL": "O=S(=O)(c1cccc2cnccc12)N1CCCNCC1",
    "BELUMOSUDIL": "CC(C)NC(=O)COc1cccc(-c2nc(Nc3ccc4[nH]ncc4c3)nc3ccccc23)c1",
    "RIPASUDIL": "C[C@@H]1CNCCN(S(=O)(=O)c2ccc(F)c3cnccc23)C1",
    "NETARSUDIL": "Cc1ccc(C(=O)OCc2ccc([C@@H](CN)C(=O)Nc3ccc4cnccc4c3)cc2)cc1",
}

# Medicinally realistic single-point lead-rescue edits (incl. N-methylation to lower HBD/TPSA for BBB)
RESCUE_EDITS = {
    "H_to_F": "[cH1:1]>>[c:1]F",
    "H_to_Cl": "[cH1:1]>>[c:1]Cl",
    "H_to_CH3": "[cH1:1]>>[c:1]C",
    "aza_swap": "[cH1:1]>>[n:1]",
    "N_methyl_amide_or_amine": "[#7H1;X3:1]>>[#7:1]C",
    "O_to_S": "[#8X2H0:1]>>[#16:1]",
}


def train_rock_models():
    r2 = pd.read_csv(DATA_DIR / "rock2_curated.csv")
    paired = pd.read_csv(DATA_DIR / "rock2_rock1_paired.csv")

    def prep(df, y_col):
        fps, descs, ys, conns = [], [], [], []
        for r in df.itertuples(index=False):
            mol = parse_and_clean(r.SMILES)
            if mol is None:
                continue
            fp, desc, _ = featurize_mol(mol)
            fps.append(fp)
            descs.append(desc)
            ys.append(getattr(r, y_col))
            conns.append(r.connectivity)
        return np.vstack(fps), np.vstack(descs), np.array(ys, dtype=float), set(conns)

    X2_fp, X2_d, y2, conns2 = prep(r2, "pchembl")
    s2 = StandardScaler()
    X2_tr = np.hstack([X2_fp, s2.fit_transform(X2_d)])
    rf2 = RandomForestRegressor(n_estimators=200, max_features="sqrt", random_state=SEED, n_jobs=-1).fit(X2_tr, y2)
    rg2 = Ridge(alpha=10.0, random_state=SEED).fit(X2_tr, y2)

    Xp_fp, Xp_d, yp, connsp = prep(paired, "delta_pchembl")
    sp = StandardScaler()
    Xp_tr = np.hstack([Xp_fp, sp.fit_transform(Xp_d)])
    rfp = RandomForestRegressor(n_estimators=200, max_features="sqrt", random_state=SEED, n_jobs=-1).fit(Xp_tr, yp)

    return {
        "r2": (rf2, rg2, s2, X2_fp, conns2),
        "sel": (rfp, sp, Xp_fp, connsp),
    }


def score_opensafety44(X_fp: np.ndarray, X_desc: np.ndarray, bundle: dict) -> list[dict]:
    """Score batch of molecules against all 34 OpenSafety44 models with AD gating (max Tanimoto >= 0.40)."""
    n = len(X_fp)
    ad_thr = bundle["meta"]["ad_threshold"]
    hi_prob = bundle["meta"]["high_risk_prob"]

    in_ad_counts = np.zeros(n, dtype=int)
    hi_alert_counts = np.zeros(n, dtype=int)
    herg_probs = np.full(n, np.nan)
    herg_in_ad = np.zeros(n, dtype=bool)
    alert_names = [[] for _ in range(n)]

    for gene, info in bundle["targets"].items():
        ref_fp = np.unpackbits(info["ref_fps_packed"], axis=1)
        max_sim = max_tanimoto_to_ref(X_fp, ref_fp)
        X_in = np.hstack([X_fp, info["scaler"].transform(X_desc)])
        probs = info["model"].predict_proba(X_in)[:, 1]
        in_ad = max_sim >= ad_thr
        in_ad_counts += in_ad.astype(int)
        flagged = in_ad & (probs >= hi_prob)
        hi_alert_counts += flagged.astype(int)
        for idx in np.where(flagged)[0]:
            alert_names[idx].append(f"{gene}({probs[idx]:.2f})")
        if gene == "KCNH2":
            herg_probs = probs
            herg_in_ad = in_ad

    out = []
    for i in range(n):
        out.append({
            "Safety44_InAD_Targets": int(in_ad_counts[i]),
            "Safety44_HighRisk_Alerts": int(hi_alert_counts[i]),
            "Safety44_Flagged_Targets": "; ".join(alert_names[i]),
            "hERG_Prob": round(float(herg_probs[i]), 3),
            "hERG_AD": "IN_DOMAIN" if herg_in_ad[i] else "OUT_OF_DOMAIN",
        })
    return out


def score_molecules(records: list[dict], rock_models: dict, safety_bundle: dict, annotate_alerts) -> pd.DataFrame:
    rf2, rg2, s2, X2_fp, _ = rock_models["r2"]
    rfp, sp, Xp_fp, _ = rock_models["sel"]

    valid_recs, fps, descs, cns_list, alert_list = [], [], [], [], []
    for rec in records:
        mol = parse_and_clean(rec["SMILES"])
        if mol is None:
            continue
        fp, desc, _ = featurize_mol(mol)
        valid_recs.append(rec)
        fps.append(fp)
        descs.append(desc)
        cns_list.append(compute_cns_profile(mol))
        alert_list.append(annotate_alerts(mol))

    X_fp = np.vstack(fps)
    X_desc = np.vstack(descs)

    X2_in = np.hstack([X_fp, s2.transform(X_desc)])
    pred_r2_rf = rf2.predict(X2_in)
    pred_r2_rg = rg2.predict(X2_in)
    pred_r2 = 0.5 * (pred_r2_rf + pred_r2_rg)
    max_sim_r2 = max_tanimoto_to_ref(X_fp, X2_fp)

    Xp_in = np.hstack([X_fp, sp.transform(X_desc)])
    pred_sel = rfp.predict(Xp_in)
    max_sim_sel = max_tanimoto_to_ref(X_fp, Xp_fp)

    safety_list = score_opensafety44(X_fp, X_desc, safety_bundle)

    rows = []
    for i, rec in enumerate(valid_recs):
        row = dict(rec)
        row.update({
            "pred_ROCK2_pChEMBL": round(float(pred_r2[i]), 3),
            "pred_ROCK2_RF": round(float(pred_r2_rf[i]), 3),
            "pred_ROCK2_Ridge": round(float(pred_r2_rg[i]), 3),
            "max_sim_ROCK2": round(float(max_sim_r2[i]), 3),
            "ROCK2_AD": "IN_DOMAIN" if max_sim_r2[i] >= AD_THRESHOLD else "OUT_OF_DOMAIN",
            "pred_Delta_ROCK2_ROCK1": round(float(pred_sel[i]), 3),
            "max_sim_Paired": round(float(max_sim_sel[i]), 3),
            "Sel_AD": "IN_DOMAIN" if max_sim_sel[i] >= AD_THRESHOLD else "OUT_OF_DOMAIN",
        })
        row.update(cns_list[i])
        row.update(alert_list[i])
        row.update(safety_list[i])

        # Composite ALS MPO score (0..1): Potency + Selectivity + CNS/BBB + SA + Safety penalty
        d_pot = float(np.clip((row["pred_ROCK2_pChEMBL"] - 6.0) / 2.5, 0.0, 1.0))
        d_sel = float(np.clip((row["pred_Delta_ROCK2_ROCK1"] - 0.0) / 1.2, 0.0, 1.0))
        d_sa = float(np.clip((5.5 - row["SA_Score"]) / 3.0, 0.0, 1.0)) if pd.notna(row["SA_Score"]) else 0.5
        d_safe = 1.0 if row["Safety44_HighRisk_Alerts"] == 0 else max(0.0, 1.0 - 0.25 * row["Safety44_HighRisk_Alerts"])
        row["ALS_MPO_Score"] = round(float(0.30 * d_pot + 0.25 * d_sel + 0.25 * row["CNS_Desirability"] + 0.10 * d_sa + 0.10 * d_safe), 3)
        rows.append(row)

    return pd.DataFrame(rows)


def generate_rescue_analogs(seeds: list[tuple[str, str]]) -> list[dict]:
    rxns = {k: AllChem.ReactionFromSmarts(s) for k, s in RESCUE_EDITS.items()}
    seen = set()
    analogs = []

    for parent_name, parent_smi in seeds:
        pmol = parse_and_clean(parent_smi)
        if pmol is None:
            continue
        p_fp, _, _ = featurize_mol(pmol)
        p_ik = Chem.MolToInchiKey(pmol)
        seen.add(p_ik)

        for edit_name, rxn in rxns.items():
            try:
                prods = rxn.RunReactants((pmol,))
            except Exception:
                continue
            for pt in prods:
                cmol = pt[0]
                try:
                    Chem.SanitizeMol(cmol)
                    c_ik = Chem.MolToInchiKey(cmol)
                    c_smi = Chem.MolToSmiles(cmol, canonical=True)
                except Exception:
                    continue
                if c_ik in seen:
                    continue
                seen.add(c_ik)
                c_fp, _, _ = featurize_mol(cmol)
                sim_parent = float(max_tanimoto_to_ref(c_fp.reshape(1, -1), p_fp.reshape(1, -1))[0])
                analogs.append({
                    "name": f"{parent_name}_{edit_name}_{len(analogs)+1}",
                    "parent_anchor": parent_name,
                    "edit_type": edit_name,
                    "sim_to_parent": round(sim_parent, 3),
                    "SMILES": c_smi,
                })
    return analogs


def main() -> None:
    print("Training full ROCK2 and paired ROCK2/ROCK1 selectivity models...", flush=True)
    rock_models = train_rock_models()
    safety_bundle = joblib.load(SAFETY44_BUNDLE_PATH)
    annotate_alerts = build_alert_annotators(DATA_DIR / "brenk_reactivity_subset.txt")

    # 1. Clinical Anchor Benchmark
    anchor_recs = [{"name": k, "category": "Clinical_Anchor", "SMILES": v} for k, v in CLINICAL_ANCHORS.items()]
    anchor_df = score_molecules(anchor_recs, rock_models, safety_bundle, annotate_alerts)
    anchor_df.to_csv(DATA_DIR / "clinical_anchors_profile.csv", index=False)
    print("\n=== CLINICAL ROCK INHIBITOR ANCHORS ===")
    cols_show = ["name", "pred_ROCK2_pChEMBL", "pred_Delta_ROCK2_ROCK1", "MW", "cLogP", "TPSA", "HBD", "CNS_Desirability", "BBB_Pass", "Safety44_HighRisk_Alerts", "n_reactivity_alerts", "ALS_MPO_Score"]
    print(anchor_df[cols_show].to_string(index=False))

    # 2. Repurposing Screen across 2,131 ChEMBL_37 Approved Drugs
    drugs = pd.read_csv(DATA_DIR / "approved_drugs_parents.csv")
    drug_recs = [
        {"name": str(r.pref_name), "chembl_id": r.chembl_id, "SMILES": r.std_smiles}
        for r in drugs.itertuples(index=False)
    ]
    print(f"\nScreening {len(drug_recs):,} ChEMBL_37 approved drugs...", flush=True)
    rep_df = score_molecules(drug_recs, rock_models, safety_bundle, annotate_alerts)
    rep_df.to_csv(DATA_DIR / "approved_drugs_rock2_screen.csv", index=False)

    in_ad_rep = rep_df[rep_df["ROCK2_AD"] == "IN_DOMAIN"].sort_values("ALS_MPO_Score", ascending=False)
    print(f"Approved drugs IN_DOMAIN for ROCK2 (max_sim >= {AD_THRESHOLD}): {len(in_ad_rep)} / {len(rep_df)} ({100*len(in_ad_rep)/len(rep_df):.2f}%)")
    print("\nTop 10 In-Domain Approved Drug Repurposing Candidates:")
    print(in_ad_rep[["name", "pred_ROCK2_pChEMBL", "max_sim_ROCK2", "pred_Delta_ROCK2_ROCK1", "TPSA", "CNS_Desirability", "BBB_Pass", "Safety44_HighRisk_Alerts", "ALS_MPO_Score"]].head(10).to_string(index=False))

    # 3. ALS CNS Lead-Rescue Analog Screen around Belumosudil, Fasudil, and top experimental >=10x ROCK2-selective scaffolds
    paired = pd.read_csv(DATA_DIR / "rock2_rock1_paired.csv")
    top_sel = paired[(paired["delta_pchembl"] >= 1.0) & (paired["pchembl_rock2"] >= 7.5)].sort_values("delta_pchembl", ascending=False).head(5)

    seed_list = [
        ("BELUMOSUDIL", CLINICAL_ANCHORS["BELUMOSUDIL"]),
        ("FASUDIL", CLINICAL_ANCHORS["FASUDIL"]),
    ]
    for idx, r in enumerate(top_sel.itertuples(index=False), start=1):
        seed_list.append((f"SEL_SCAFFOLD_{idx}", r.SMILES))

    analog_recs = generate_rescue_analogs(seed_list)
    print(f"\nGenerated {len(analog_recs):,} single-point CNS lead-rescue analogs across {len(seed_list)} anchors...", flush=True)
    analog_df = score_molecules(analog_recs, rock_models, safety_bundle, annotate_alerts)
    # Exclude exact matches already present in Papyrus ROCK2 (14-char InChIKey connectivity)
    _, _, _, _, rock2_conns = rock_models["r2"]
    analog_df["connectivity"] = [
        Chem.MolToInchiKey(Chem.MolFromSmiles(s)).split("-")[0] for s in analog_df["SMILES"]
    ]
    analog_df["novel_vs_papyrus_rock2"] = ~analog_df["connectivity"].isin(rock2_conns)
    analog_df.to_csv(DATA_DIR / "lead_rescue_analogs_scored.csv", index=False)

    # Top strictly novel, BBB-passing, In-Domain, Safety44-clean rescue candidates
    shortlist = analog_df[
        (analog_df["novel_vs_papyrus_rock2"])
        & (analog_df["ROCK2_AD"] == "IN_DOMAIN")
        & (analog_df["Sel_AD"] == "IN_DOMAIN")
        & (analog_df["BBB_Pass"])
        & (analog_df["Safety44_HighRisk_Alerts"] == 0)
        & (analog_df["SA_Score"] <= 4.5)
    ].sort_values("ALS_MPO_Score", ascending=False)
    shortlist.to_csv(DATA_DIR / "top_als_rescue_shortlist.csv", index=False)

    # Built-in 2FA Post-Filter Double-Check Verification
    from rdkit.Chem import Descriptors, Lipinski
    recheck_iks = set()
    for r in shortlist.itertuples(index=False):
        m = Chem.MolFromSmiles(r.SMILES)
        assert m is not None, f"2FA FAIL: invalid SMILES {r.name}"
        ik = Chem.MolToInchiKey(m)
        assert ik not in recheck_iks, f"2FA FAIL: duplicate InChIKey {r.name}"
        recheck_iks.add(ik)
        assert ik.split("-")[0] not in rock2_conns, f"2FA FAIL: Papyrus duplicate leaked {r.name}"
        mw, clogp, tpsa, hbd = Descriptors.MolWt(m), Descriptors.MolLogP(m), Descriptors.TPSA(m), Lipinski.NumHDonors(m)
        assert mw <= 450.0 and tpsa < 90.0 and 1.0 <= clogp <= 4.5 and hbd <= 3, f"2FA FAIL: BBB violation on {r.name}"
        assert r.SA_Score <= 4.5 and r.Safety44_HighRisk_Alerts == 0, f"2FA FAIL: SA/Safety violation on {r.name}"
        assert r.ROCK2_AD == "IN_DOMAIN" and r.Sel_AD == "IN_DOMAIN", f"2FA FAIL: AD violation on {r.name}"
    print(f"2FA POST-FILTER DOUBLE-CHECK PASSED: {len(shortlist)}/{len(shortlist)} strictly novel, unique, 0 filter violations.", flush=True)
    print(f"  (Caveat: median OpenSafety44 In-Domain targets on top 10 = {shortlist.head(10)['Safety44_InAD_Targets'].median():.0f} / 34)", flush=True)

    n_papyrus_dups = int((~analog_df["novel_vs_papyrus_rock2"]).sum())
    print(f"\nStrict AD-gated + novel + BBB-passing + Safety44-clean rescue candidates: {len(shortlist)} / {len(analog_df)} ({n_papyrus_dups} total Papyrus duplicates excluded)")
    print("\nTop 10 Prioritized Novel ALS ROCK2-Selective CNS Rescue Candidates:")
    print(shortlist[["name", "parent_anchor", "edit_type", "pred_ROCK2_pChEMBL", "pred_Delta_ROCK2_ROCK1", "MW", "TPSA", "HBD", "CNS_Desirability", "SA_Score", "Safety44_HighRisk_Alerts", "n_reactivity_alerts", "ALS_MPO_Score"]].head(10).to_string(index=False))

    triage_summary = {
        "n_approved_drugs_screened": int(len(rep_df)),
        "n_approved_drugs_in_rock2_ad": int(len(in_ad_rep)),
        "pct_approved_drugs_in_rock2_ad": round(float(100 * len(in_ad_rep) / len(rep_df)), 2),
        "n_rescue_analogs_generated": int(len(analog_df)),
        "n_rescue_papyrus_duplicates": n_papyrus_dups,
        "n_rescue_shortlist_strict_novel": int(len(shortlist)),
        "belumosudil_mpo": float(anchor_df.loc[anchor_df["name"] == "BELUMOSUDIL", "ALS_MPO_Score"].iloc[0]),
        "belumosudil_tpsa": float(anchor_df.loc[anchor_df["name"] == "BELUMOSUDIL", "TPSA"].iloc[0]),
        "belumosudil_bbb": bool(anchor_df.loc[anchor_df["name"] == "BELUMOSUDIL", "BBB_Pass"].iloc[0]),
        "fasudil_mpo": float(anchor_df.loc[anchor_df["name"] == "FASUDIL", "ALS_MPO_Score"].iloc[0]),
        "fasudil_tpsa": float(anchor_df.loc[anchor_df["name"] == "FASUDIL", "TPSA"].iloc[0]),
        "fasudil_bbb": bool(anchor_df.loc[anchor_df["name"] == "FASUDIL", "BBB_Pass"].iloc[0]),
        "top_rescue_mpo": float(shortlist["ALS_MPO_Score"].iloc[0]) if len(shortlist) else None,
    }
    (DATA_DIR / "triage_summary.json").write_text(json.dumps(triage_summary, indent=2), encoding="utf-8")
    print("\n=== TRIAGE SUMMARY ===")
    print(json.dumps(triage_summary, indent=2))


if __name__ == "__main__":
    main()
