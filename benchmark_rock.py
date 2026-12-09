"""Benchmark ROCK2 potency, ROCK1 off-target potency, and paired ROCK2/ROCK1 selectivity (Delta_pChEMBL) across Random, Bemis-Murcko Scaffold, Temporal, and AD splits."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler

from features import featurize_mol, max_tanimoto_to_ref, parse_and_clean

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SEED = 42
AD_THRESHOLD = 0.40


def load_featurized(csv_path: Path, y_col: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)
    keep, fps, descs, scafs = [], [], [], []
    for idx, r in enumerate(df.itertuples(index=False)):
        mol = parse_and_clean(r.SMILES)
        if mol is None:
            continue
        fp, desc, scaf = featurize_mol(mol)
        keep.append(idx)
        fps.append(fp)
        descs.append(desc)
        scafs.append(scaf)
    df = df.iloc[keep].reset_index(drop=True)
    return df, np.vstack(fps), np.vstack(descs), np.array(scafs), df[y_col].to_numpy(dtype=float)


def eval_regression_cv(
    X_fp: np.ndarray,
    X_desc: np.ndarray,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    compute_ad: bool = False,
) -> dict:
    oof_rf = np.zeros(len(y), dtype=float)
    oof_ridge = np.zeros(len(y), dtype=float)
    oof_2d = np.zeros(len(y), dtype=float)
    oof_sim = np.zeros(len(y), dtype=float)

    for tr, te in splits:
        scaler = StandardScaler()
        d_tr = scaler.fit_transform(X_desc[tr])
        d_te = scaler.transform(X_desc[te])
        X_tr = np.hstack([X_fp[tr], d_tr])
        X_te = np.hstack([X_fp[te], d_te])

        rf = RandomForestRegressor(n_estimators=200, max_features="sqrt", random_state=SEED, n_jobs=-1)
        rf.fit(X_tr, y[tr])
        oof_rf[te] = rf.predict(X_te)

        rg = Ridge(alpha=10.0, random_state=SEED)
        rg.fit(X_tr, y[tr])
        oof_ridge[te] = rg.predict(X_te)

        rg2 = Ridge(alpha=1.0, random_state=SEED)
        rg2.fit(d_tr[:, :2], y[tr])
        oof_2d[te] = rg2.predict(d_te[:, :2])

        if compute_ad:
            oof_sim[te] = max_tanimoto_to_ref(X_fp[te], X_fp[tr])

    out = {
        "rf_rmse": round(float(root_mean_squared_error(y, oof_rf)), 4),
        "rf_spearman": round(float(spearmanr(y, oof_rf).statistic), 4),
        "ridge_rmse": round(float(root_mean_squared_error(y, oof_ridge)), 4),
        "ridge_spearman": round(float(spearmanr(y, oof_ridge).statistic), 4),
        "base2d_rmse": round(float(root_mean_squared_error(y, oof_2d)), 4),
        "base2d_spearman": round(float(spearmanr(y, oof_2d).statistic), 4),
    }

    if compute_ad:
        in_m = oof_sim >= AD_THRESHOLD
        out_m = ~in_m
        out["pct_in_domain"] = round(float(100.0 * in_m.mean()), 2)
        out["rf_rmse_in_ad"] = round(float(root_mean_squared_error(y[in_m], oof_rf[in_m])), 4) if in_m.sum() >= 15 else np.nan
        out["rf_spearman_in_ad"] = round(float(spearmanr(y[in_m], oof_rf[in_m]).statistic), 4) if in_m.sum() >= 15 else np.nan
        out["rf_rmse_out_ad"] = round(float(root_mean_squared_error(y[out_m], oof_rf[out_m])), 4) if out_m.sum() >= 15 else np.nan
        out["rf_spearman_out_ad"] = round(float(spearmanr(y[out_m], oof_rf[out_m]).statistic), 4) if out_m.sum() >= 15 else np.nan

    return out


def eval_temporal_reg(X_fp: np.ndarray, X_desc: np.ndarray, y: np.ndarray, years: np.ndarray) -> dict:
    valid = ~np.isnan(years)
    cutoff = np.percentile(years[valid], 80)
    tr = np.where(valid & (years < cutoff))[0]
    te = np.where(valid & (years >= cutoff))[0]
    scaler = StandardScaler()
    d_tr = scaler.fit_transform(X_desc[tr])
    d_te = scaler.transform(X_desc[te])
    X_tr = np.hstack([X_fp[tr], d_tr])
    X_te = np.hstack([X_fp[te], d_te])

    rf = RandomForestRegressor(n_estimators=200, max_features="sqrt", random_state=SEED, n_jobs=-1)
    rf.fit(X_tr, y[tr])
    p_rf = rf.predict(X_te)

    rg = Ridge(alpha=10.0, random_state=SEED)
    rg.fit(X_tr, y[tr])
    p_rg = rg.predict(X_te)

    return {
        "year_cutoff": int(cutoff),
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "rf_rmse": round(float(root_mean_squared_error(y[te], p_rf)), 4),
        "rf_spearman": round(float(spearmanr(y[te], p_rf).statistic), 4),
        "ridge_rmse": round(float(root_mean_squared_error(y[te], p_rg)), 4),
        "ridge_spearman": round(float(spearmanr(y[te], p_rg).statistic), 4),
    }


def eval_indirect_selectivity(
    paired_df: pd.DataFrame,
    X_p_fp: np.ndarray,
    X_p_desc: np.ndarray,
    p_scafs: np.ndarray,
    r2_df: pd.DataFrame, X_r2_fp: np.ndarray, X_r2_desc: np.ndarray, r2_scafs: np.ndarray, y_r2: np.ndarray,
    r1_df: pd.DataFrame, X_r1_fp: np.ndarray, X_r1_desc: np.ndarray, r1_scafs: np.ndarray, y_r1: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    split_mode: str,
) -> dict:
    """Leak-free indirect selectivity: pred(ROCK2) - pred(ROCK1), excluding test molecules (and test scaffolds for scaffold split)."""
    y_delta = paired_df["delta_pchembl"].to_numpy(dtype=float)
    p_conns = paired_df["connectivity"].to_numpy()
    r2_conns = r2_df["connectivity"].to_numpy()
    r1_conns = r1_df["connectivity"].to_numpy()

    oof_rf = np.zeros(len(y_delta), dtype=float)
    oof_rg = np.zeros(len(y_delta), dtype=float)

    for _, te in splits:
        te_conns = set(p_conns[te])
        te_scafs = set(p_scafs[te])

        if split_mode == "scaffold":
            m2 = np.array([(c not in te_conns) and (s not in te_scafs) for c, s in zip(r2_conns, r2_scafs)])
            m1 = np.array([(c not in te_conns) and (s not in te_scafs) for c, s in zip(r1_conns, r1_scafs)])
        else:
            m2 = np.array([c not in te_conns for c in r2_conns])
            m1 = np.array([c not in te_conns for c in r1_conns])

        s2 = StandardScaler()
        X2_tr = np.hstack([X_r2_fp[m2], s2.fit_transform(X_r2_desc[m2])])
        X2_te = np.hstack([X_p_fp[te], s2.transform(X_p_desc[te])])

        s1 = StandardScaler()
        X1_tr = np.hstack([X_r1_fp[m1], s1.fit_transform(X_r1_desc[m1])])
        X1_te = np.hstack([X_p_fp[te], s1.transform(X_p_desc[te])])

        rf2 = RandomForestRegressor(n_estimators=200, max_features="sqrt", random_state=SEED, n_jobs=-1).fit(X2_tr, y_r2[m2])
        rf1 = RandomForestRegressor(n_estimators=200, max_features="sqrt", random_state=SEED, n_jobs=-1).fit(X1_tr, y_r1[m1])
        oof_rf[te] = rf2.predict(X2_te) - rf1.predict(X1_te)

        rg2 = Ridge(alpha=10.0, random_state=SEED).fit(X2_tr, y_r2[m2])
        rg1 = Ridge(alpha=10.0, random_state=SEED).fit(X1_tr, y_r1[m1])
        oof_rg[te] = rg2.predict(X2_te) - rg1.predict(X1_te)

    return {
        "rf_rmse": round(float(root_mean_squared_error(y_delta, oof_rf)), 4),
        "rf_spearman": round(float(spearmanr(y_delta, oof_rf).statistic), 4),
        "ridge_rmse": round(float(root_mean_squared_error(y_delta, oof_rg)), 4),
        "ridge_spearman": round(float(spearmanr(y_delta, oof_rg).statistic), 4),
    }


def main() -> None:
    r2_df, X_r2_fp, X_r2_desc, r2_scafs, y_r2 = load_featurized(DATA_DIR / "rock2_curated.csv", "pchembl")
    r1_df, X_r1_fp, X_r1_desc, r1_scafs, y_r1 = load_featurized(DATA_DIR / "rock1_curated.csv", "pchembl")
    p_df, X_p_fp, X_p_desc, p_scafs, y_delta = load_featurized(DATA_DIR / "rock2_rock1_paired.csv", "delta_pchembl")

    results = {}
    for name, df, X_fp, X_desc, scafs, y in [
        ("ROCK2_potency", r2_df, X_r2_fp, X_r2_desc, r2_scafs, y_r2),
        ("ROCK1_potency", r1_df, X_r1_fp, X_r1_desc, r1_scafs, y_r1),
        ("Paired_Delta_direct", p_df, X_p_fp, X_p_desc, p_scafs, y_delta),
    ]:
        rand_splits = list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(X_fp, y))
        scaf_splits = list(GroupKFold(n_splits=5).split(X_fp, y, groups=scafs))
        res_rand = eval_regression_cv(X_fp, X_desc, y, rand_splits, compute_ad=False)
        res_scaf = eval_regression_cv(X_fp, X_desc, y, scaf_splits, compute_ad=True)
        res_temp = eval_temporal_reg(X_fp, X_desc, y, df["Year"].to_numpy(dtype=float))
        results[name] = {
            "n_compounds": int(len(df)),
            "n_scaffolds": int(len(set(scafs))),
            "random_5fold": res_rand,
            "scaffold_5fold": res_scaf,
            "temporal": res_temp,
        }
        print(f"\n=== {name} (N={len(df)}, scaffolds={len(set(scafs))}) ===")
        print("  Random 5-fold:  ", res_rand)
        print("  Scaffold 5-fold:", res_scaf)
        print("  Temporal:       ", res_temp)

    # Indirect selectivity (pred_ROCK2 - pred_ROCK1)
    p_rand = list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(X_p_fp, y_delta))
    p_scaf = list(GroupKFold(n_splits=5).split(X_p_fp, y_delta, groups=p_scafs))
    ind_rand = eval_indirect_selectivity(p_df, X_p_fp, X_p_desc, p_scafs, r2_df, X_r2_fp, X_r2_desc, r2_scafs, y_r2, r1_df, X_r1_fp, X_r1_desc, r1_scafs, y_r1, p_rand, "random")
    ind_scaf = eval_indirect_selectivity(p_df, X_p_fp, X_p_desc, p_scafs, r2_df, X_r2_fp, X_r2_desc, r2_scafs, y_r2, r1_df, X_r1_fp, X_r1_desc, r1_scafs, y_r1, p_scaf, "scaffold")
    results["Paired_Delta_indirect"] = {
        "n_compounds": int(len(p_df)),
        "random_5fold": ind_rand,
        "scaffold_5fold": ind_scaf,
    }
    print("\n=== Paired_Delta_indirect (pred_ROCK2 - pred_ROCK1) ===")
    print("  Random 5-fold:  ", ind_rand)
    print("  Scaffold 5-fold:", ind_scaf)

    (DATA_DIR / "benchmark_rock_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
