import pandas as pd
import numpy as np
from pathlib import Path
from data_loader import load_wocqi_raw

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
PROX_COLS = ["moisture", "ash", "volatile_matter", "fixed_carbon"]
ULT_COLS = ["hydrogen", "carbon", "nitrogen", "sulfur", "oxygen"]
TARGET_COL = "gcv_mj_kg"


def standardize_rank(val) -> str:
    if pd.isna(val):
        return "unknown"
    s = str(val).strip().lower()
    if "anthracite" in s:
        return "anthracite"
    if "subbituminous" in s or "sub-bituminous" in s:
        return "subbituminous"
    if "bituminous" in s or "coking" in s or "gas" in s or "fat" in s or "lean" in s or "flame" in s:
        return "bituminous"
    if "lignite" in s or "brown" in s:
        return "lignite"
    return "other"


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 1. Convert numeric columns
    for col in PROX_COLS + ULT_COLS + [TARGET_COL]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 2. Drop rows missing core proximate features or target GCV
    df = df.dropna(subset=PROX_COLS + [TARGET_COL])

    # 3. Filter non-coal rock partings
    lith = df["lithology"].fillna("coal").str.lower()
    non_coal_mask = lith.isin(["parting", "claystone parting", "siderite parting", "claystone", "siltstone", "limestone", "carbonaceous shale"])
    df = df[~non_coal_mask]

    # 4. Physical bounds & mass-balance check (98% <= M + Ash + VM + FC <= 102%)
    non_negative = (df[PROX_COLS] >= 0).all(axis=1)
    valid_gcv = (df[TARGET_COL] > 1.0) & (df[TARGET_COL] < 40.0)
    prox_sum = df[PROX_COLS].sum(axis=1)
    mass_balance = (prox_sum >= 98.0) & (prox_sum <= 102.0)

    df = df[non_negative & valid_gcv & mass_balance].copy()

    # 5. Standardize metadata
    df["rank_clean"] = df["rank"].apply(standardize_rank)
    df["basin"] = df["basin"].fillna("unknown").astype(str).str.strip()
    df["country"] = df["country"].fillna("unknown").astype(str).str.strip()

    # 6. Domain feature engineering
    df["fuel_ratio"] = df["fixed_carbon"] / df["volatile_matter"].replace(0, np.nan)
    df["ash_moisture_ratio"] = df["ash"] / (df["moisture"] + 0.1)
    df["vm_combustible"] = (df["volatile_matter"] / (df["volatile_matter"] + df["fixed_carbon"])) * 100.0

    # Drop any rows where division produced NaN/inf
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["fuel_ratio", "vm_combustible"])

    return df.reset_index(drop=True)


if __name__ == "__main__":
    raw = load_wocqi_raw()
    clean_df = clean_and_engineer(raw)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "coal_gcv_clean.csv"
    clean_df.to_csv(out_path, index=False)

    print(f"Raw rows: {len(raw)} -> Clean rows: {len(clean_df)}")
    print("\nClean rows by Coal Rank:")
    print(clean_df["rank_clean"].value_counts())
    print("\nSummary statistics (Proximate + Engineered + Target):")
    print(clean_df[PROX_COLS + ["fuel_ratio", "ash_moisture_ratio", "vm_combustible", TARGET_COL]].describe().round(2))