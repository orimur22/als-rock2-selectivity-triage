"""Generate the 2-panel capstone figure for the ALS ROCK2-Selective CNS Drug Rescue Triage."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)


def main() -> None:
    bench = json.loads((DATA_DIR / "benchmark_rock_results.json").read_text(encoding="utf-8"))
    anchors = pd.read_csv(DATA_DIR / "clinical_anchors_profile.csv")
    analogs = pd.read_csv(DATA_DIR / "lead_rescue_analogs_scored.csv")
    shortlist = pd.read_csv(DATA_DIR / "top_als_rescue_shortlist.csv")

    plt.rcParams.update({"font.size": 9.8, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.4), dpi=220, gridspec_kw={"width_ratios": [1.08, 1.12]})

    # Panel A: Validation Collapse (Spearman rho across Potency vs Direct & Indirect Selectivity)
    tasks = ["ROCK2\n(N=2,412)", "ROCK1\n(N=940)", "Direct Delta\n(N=366)", "Indirect\n(R2 - R1)"]
    x = np.arange(len(tasks))
    w = 0.17

    rand_v = [
        bench["ROCK2_potency"]["random_5fold"]["rf_spearman"],
        bench["ROCK1_potency"]["random_5fold"]["rf_spearman"],
        bench["Paired_Delta_direct"]["random_5fold"]["rf_spearman"],
        bench["Paired_Delta_indirect"]["random_5fold"]["rf_spearman"],
    ]
    scaf_v = [
        bench["ROCK2_potency"]["scaffold_5fold"]["rf_spearman"],
        bench["ROCK1_potency"]["scaffold_5fold"]["rf_spearman"],
        bench["Paired_Delta_direct"]["scaffold_5fold"]["rf_spearman"],
        bench["Paired_Delta_indirect"]["scaffold_5fold"]["rf_spearman"],
    ]
    inad_v = [
        bench["ROCK2_potency"]["scaffold_5fold"]["rf_spearman_in_ad"],
        bench["ROCK1_potency"]["scaffold_5fold"]["rf_spearman_in_ad"],
        bench["Paired_Delta_direct"]["scaffold_5fold"]["rf_spearman_in_ad"],
        np.nan,
    ]
    outad_v = [
        bench["ROCK2_potency"]["scaffold_5fold"]["rf_spearman_out_ad"],
        bench["ROCK1_potency"]["scaffold_5fold"]["rf_spearman_out_ad"],
        bench["Paired_Delta_direct"]["scaffold_5fold"]["rf_spearman_out_ad"],
        np.nan,
    ]
    temp_v = [
        bench["ROCK2_potency"]["temporal"]["rf_spearman"],
        bench["ROCK1_potency"]["temporal"]["rf_spearman"],
        bench["Paired_Delta_direct"]["temporal"]["rf_spearman"],
        np.nan,
    ]

    ax1.bar(x - 2 * w, rand_v, w, label="Random 5-Fold", color="#38bdf8", edgecolor="#0f172a", linewidth=0.6)
    ax1.bar(x - 1 * w, scaf_v, w, label="Scaffold 5-Fold", color="#1e3a8a", edgecolor="#0f172a", linewidth=0.6)
    ax1.bar(x + 0 * w, [0 if pd.isna(v) else v for v in inad_v], w, label="In-AD (>=0.40)", color="#10b981", edgecolor="#0f172a", linewidth=0.6)
    ax1.bar(x + 1 * w, [0 if pd.isna(v) else v for v in outad_v], w, label="Out-of-AD (<0.40)", color="#dc2626", edgecolor="#0f172a", linewidth=0.6)
    ax1.bar(x + 2 * w, [0 if pd.isna(v) else v for v in temp_v], w, label="Temporal Split", color="#f59e0b", edgecolor="#0f172a", linewidth=0.6)

    # Annotate key headline bars
    for xi, rv, sv in zip(x, rand_v, scaf_v):
        ax1.text(xi - 2.15 * w, rv + 0.02, f"{rv:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax1.text(xi - 0.85 * w, sv + 0.02, f"{sv:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    for xi, ov, tv in zip(x[:3], outad_v[:3], temp_v[:3]):
        ax1.text(xi + 1 * w, ov + 0.02, f"{ov:.2f}", ha="center", va="bottom", fontsize=7.5, color="#991b1b", fontweight="bold")
        y_t = tv + 0.02 if tv >= 0 else tv - 0.07
        ax1.text(xi + 2 * w, y_t, f"{tv:.2f}", ha="center", va="bottom", fontsize=7.5, color="#b45309", fontweight="bold")

    ax1.axhline(0, color="#0f172a", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tasks, fontsize=9)
    ax1.set_ylim(-0.38, 0.98)
    ax1.set_ylabel("Spearman Rank Correlation (rho)")
    ax1.set_title("A. Pre-Registered Validation Collapse:\nPotency vs. ROCK2/ROCK1 Selectivity", fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    ax1.legend(loc="lower left", ncol=2, frameon=True, fontsize=7.8)

    # Panel B: CNS/BBB Permeability (TPSA) vs Predicted ROCK2/ROCK1 Selectivity
    ax2.axvspan(35, 90, ymin=0.45, ymax=1.0, color="#10b981", alpha=0.09, zorder=0)
    ax2.axvline(90.0, color="#dc2626", linestyle="--", linewidth=1.4, zorder=2)
    ax2.text(91.5, 0.96, "BBB Ceiling\n(TPSA = 90 A^2)", color="#dc2626", fontsize=8.2, fontweight="bold", ha="left", va="top")
    ax2.text(40.5, 0.96, "ALS Target Zone:\nBBB-Pass + ROCK2-Selective", color="#047857", fontsize=8.2, fontweight="bold", ha="left", va="top")

    non_pass = analogs[~analogs["name"].isin(set(shortlist["name"]))]
    ax2.scatter(
        non_pass["TPSA"], non_pass["pred_Delta_ROCK2_ROCK1"],
        color="#94a3b8", s=20, alpha=0.45, label=f"Other analogs (n={len(non_pass)})", zorder=3
    )
    ax2.scatter(
        shortlist["TPSA"], shortlist["pred_Delta_ROCK2_ROCK1"],
        color="#0284c7", s=26, alpha=0.72, edgecolors="#0f172a", linewidths=0.35,
        label=f"AD-Gated BBB+Safety44 Clean (n={len(shortlist)})", zorder=4
    )

    # Highlight Top 2 clean rescue hits
    top2 = shortlist[shortlist["n_reactivity_alerts"] == 0].head(2)
    ax2.scatter(
        top2["TPSA"], top2["pred_Delta_ROCK2_ROCK1"],
        color="#10b981", marker="*", s=160, edgecolors="#0f172a", linewidths=0.8,
        label="Top Clean Rescue Hits (0 alerts)", zorder=7
    )

    # Highlight Clinical Anchors
    anchor_offsets = {
        "FASUDIL": (-15, 0.04),
        "RIPASUDIL": (5, 0.05),
        "BELUMOSUDIL": (-16, 0.06),
        "NETARSUDIL": (4, -0.06),
    }
    ax2.scatter(
        anchors["TPSA"], anchors["pred_Delta_ROCK2_ROCK1"],
        color="#e11d48", marker="D", s=65, edgecolors="#0f172a", linewidths=0.8,
        label="Clinical ROCK Inhibitors", zorder=8
    )
    for r in anchors.itertuples(index=False):
        dx, dy = anchor_offsets.get(r.name, (2, 0.03))
        ax2.annotate(
            r.name.title(),
            (r.TPSA, r.pred_Delta_ROCK2_ROCK1),
            xytext=(r.TPSA + dx, r.pred_Delta_ROCK2_ROCK1 + dy),
            fontsize=8.1, fontweight="bold", color="#9f1239",
            arrowprops=dict(arrowstyle="-", color="#9f1239", lw=0.7),
            zorder=9,
        )

    ax2.set_xlim(38, 130)
    ax2.set_ylim(-0.05, 1.03)
    ax2.set_xlabel("Topological Polar Surface Area — TPSA (A^2, lower = better BBB)")
    ax2.set_ylabel("Predicted ROCK2 / ROCK1 Selectivity (Delta pChEMBL)")
    ax2.set_title("B. ALS CNS Triage: Clinical Anchors vs.\nAD-Gated Lead-Rescue Analogs", fontweight="bold", pad=10)
    ax2.grid(linestyle="--", alpha=0.3)
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), frameon=True, fontsize=7.6)

    plt.tight_layout()
    out = FIG_DIR / "main_figure.png"
    plt.savefig(out, dpi=220)
    plt.close(fig)
    print("Saved figure:", out)


if __name__ == "__main__":
    main()
