"""Extract curated human ROCK2 (O75116) and ROCK1 (Q13464) bioactivity from Papyrus 05.7++ and build the paired selectivity table."""

from pathlib import Path
import json
from datetime import date
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
PAPYRUS_CACHE = Path(r"C:\Users\oriol\.gemini\antigravity\brain\6cd1ab3c-2b4f-41e9-8fc5-72f37cf076c8\scratch\papyrus_05.7++.tsv.xz")

TARGETS = {"O75116": "ROCK2", "Q13464": "ROCK1"}


def main() -> None:
    chunks = []
    for ch in pd.read_csv(
        PAPYRUS_CACHE,
        sep="\t",
        compression="xz",
        usecols=["accession", "InChIKey", "connectivity", "SMILES", "pchembl_value_Mean", "Year", "type_Ki", "type_IC50", "source"],
        chunksize=250_000,
        low_memory=False,
    ):
        sub = ch[ch["accession"].isin(TARGETS)].copy()
        if len(sub):
            chunks.append(sub)

    full = pd.concat(chunks, ignore_index=True)
    full["gene"] = full["accession"].map(TARGETS)

    for gene in ("ROCK2", "ROCK1"):
        sub = full[full["gene"] == gene].groupby("connectivity", as_index=False).agg(
            SMILES=("SMILES", "first"),
            InChIKey=("InChIKey", "first"),
            pchembl=("pchembl_value_Mean", "median"),
            Year=("Year", "median"),
            n_records=("pchembl_value_Mean", "size"),
        )
        sub.to_csv(DATA_DIR / f"{gene.lower()}_curated.csv", index=False)
        print(f"{gene}: {len(sub):,} unique compounds | median pChEMBL={sub['pchembl'].median():.2f} | years={int(sub['Year'].min())}-{int(sub['Year'].max())}")

    r2 = pd.read_csv(DATA_DIR / "rock2_curated.csv")
    r1 = pd.read_csv(DATA_DIR / "rock1_curated.csv")
    paired = r2.merge(
        r1[["connectivity", "pchembl", "Year"]],
        on="connectivity",
        suffixes=("_rock2", "_rock1"),
    )
    paired["delta_pchembl"] = paired["pchembl_rock2"] - paired["pchembl_rock1"]
    paired["Year"] = paired[["Year_rock2", "Year_rock1"]].min(axis=1)
    paired.to_csv(DATA_DIR / "rock2_rock1_paired.csv", index=False)

    n_sel10 = int((paired["delta_pchembl"] >= 1.0).sum())
    n_rev10 = int((paired["delta_pchembl"] <= -1.0).sum())
    print(f"Paired ROCK2+ROCK1 compounds: {len(paired):,} | >=10x ROCK2-selective (delta>=1.0): {n_sel10} | >=10x ROCK1-selective (delta<=-1.0): {n_rev10}")
    print(f"Delta pChEMBL quantiles: {paired['delta_pchembl'].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(2).to_dict()}")

    meta = {
        "source": "Papyrus 05.7++ (DOI: 10.5281/zenodo.13787634)",
        "extraction_date": str(date.today()),
        "rock2_uniprot": "O75116",
        "rock1_uniprot": "Q13464",
        "n_rock2": int(len(r2)),
        "n_rock1": int(len(r1)),
        "n_paired": int(len(paired)),
        "n_paired_rock2_selective_10x": n_sel10,
    }
    (DATA_DIR / "query_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
