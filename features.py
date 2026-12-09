"""Shared RDKit featurization, CNS/BBB desirability scoring, SA Score, curated Brenk/PAINS annotations, and vectorized Tanimoto AD."""

from pathlib import Path
import sys
import numpy as np
from rdkit import Chem, RDConfig, RDLogger
from rdkit.Chem import Descriptors, FilterCatalog, Lipinski, QED, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

# Load RDKit's official SA_Score module
SA_DIR = Path(RDConfig.RDContribDir) / "SA_Score"
if str(SA_DIR) not in sys.path:
    sys.path.append(str(SA_DIR))
import sascorer  # noqa: E402

DESC_NAMES = [
    "MW", "cLogP", "TPSA", "HBD", "HBA", "RotBonds", "AromaticRings", "FractionCSP3"
]

MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=2048, includeChirality=True
)


def parse_and_clean(smiles: str) -> Chem.Mol | None:
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    if "." in smiles:
        try:
            mol = rdMolStandardize.FragmentParent(mol)
            Chem.SanitizeMol(mol)
        except Exception:
            return None
    return mol


def featurize_mol(mol: Chem.Mol) -> tuple[np.ndarray, np.ndarray, str]:
    fp = MORGAN_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8)
    desc = np.array([
        Descriptors.MolWt(mol),
        Descriptors.MolLogP(mol),
        Descriptors.TPSA(mol),
        Lipinski.NumHDonors(mol),
        Lipinski.NumHAcceptors(mol),
        Lipinski.NumRotatableBonds(mol),
        Lipinski.NumAromaticRings(mol),
        Descriptors.FractionCSP3(mol),
    ], dtype=np.float32)
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        scaf = ""
    if not scaf:
        scaf = Chem.MolToSmiles(mol, canonical=True)
    return fp, desc, scaf


def compute_cns_profile(mol: Chem.Mol) -> dict:
    """Compute CNS/BBB physicochemical properties and continuous CNS desirability (0-1, Wager-inspired)."""
    mw = float(Descriptors.MolWt(mol))
    clogp = float(Descriptors.MolLogP(mol))
    tpsa = float(Descriptors.TPSA(mol))
    hbd = int(Lipinski.NumHDonors(mol))
    hba = int(Lipinski.NumHAcceptors(mol))
    rot = int(Lipinski.NumRotatableBonds(mol))
    qed = float(QED.qed(mol))
    try:
        sa = float(sascorer.calculateScore(mol))
    except Exception:
        sa = np.nan

    # Piecewise linear desirability functions (0..1) inspired by Wager CNS MPO
    d_mw = 1.0 if mw <= 360 else max(0.0, (500.0 - mw) / 140.0)
    d_logp = 1.0 if 1.0 <= clogp <= 3.5 else (max(0.0, clogp / 1.0) if clogp < 1.0 else max(0.0, (5.5 - clogp) / 2.0))
    d_tpsa = 1.0 if 40.0 <= tpsa <= 75.0 else (max(0.0, tpsa / 40.0) if tpsa < 40.0 else max(0.0, (120.0 - tpsa) / 45.0))
    d_hbd = 1.0 if hbd <= 1 else max(0.0, (4.0 - hbd) / 3.0)
    cns_desirability = float(np.mean([d_mw, d_logp, d_tpsa, d_hbd]))
    bbb_pass = (mw <= 450.0) and (tpsa < 90.0) and (1.0 <= clogp <= 4.5) and (hbd <= 3)

    return {
        "MW": round(mw, 2),
        "cLogP": round(clogp, 2),
        "TPSA": round(tpsa, 2),
        "HBD": hbd,
        "HBA": hba,
        "RotBonds": rot,
        "QED": round(qed, 3),
        "SA_Score": round(sa, 2),
        "CNS_Desirability": round(cns_desirability, 3),
        "BBB_Pass": bool(bbb_pass),
    }


def build_alert_annotators(brenk_subset_path: Path):
    """Build PAINS (A/B/C) and Project 1 curated reactivity-only BRENK annotators."""
    reactivity_set = {
        line.strip()
        for line in brenk_subset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    p_pains = FilterCatalog.FilterCatalogParams()
    p_pains.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_A)
    p_pains.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_B)
    p_pains.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_C)
    cat_pains = FilterCatalog.FilterCatalog(p_pains)

    p_brenk = FilterCatalog.FilterCatalogParams()
    p_brenk.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    cat_brenk = FilterCatalog.FilterCatalog(p_brenk)

    def annotate(mol: Chem.Mol) -> dict:
        pains_hits = sorted({e.GetDescription() for e in cat_pains.GetMatches(mol)})
        brenk_all = sorted({e.GetDescription() for e in cat_brenk.GetMatches(mol)})
        brenk_react = [b for b in brenk_all if b in reactivity_set]
        return {
            "PAINS_alerts": "; ".join(pains_hits),
            "BRENK_reactivity_alerts": "; ".join(brenk_react),
            "n_reactivity_alerts": len(pains_hits) + len(brenk_react),
        }

    return annotate


def max_tanimoto_to_ref(X_query: np.ndarray, X_ref: np.ndarray, batch_size: int = 512) -> np.ndarray:
    q = X_query.astype(np.float32)
    r = X_ref.astype(np.float32)
    q_sum = q.sum(axis=1, keepdims=True)
    r_sum = r.sum(axis=1, keepdims=True).T
    out = np.zeros(len(q), dtype=np.float32)
    for start in range(0, len(q), batch_size):
        end = min(start + batch_size, len(q))
        inter = q[start:end] @ r.T
        denom = q_sum[start:end] + r_sum - inter
        sim = np.divide(inter, denom, out=np.zeros_like(inter), where=denom > 0)
        out[start:end] = sim.max(axis=1)
    return out
