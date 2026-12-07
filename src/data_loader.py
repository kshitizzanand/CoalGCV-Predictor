import pandas as pd
import numpy as np
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

COLUMN_MAP = {
    "COUNTRY": "country",
    "COAL BASIN OR FIELD PER SUBMITTER": "basin",
    "PUBLISHED RANK OR ESTIMATED RANK PER SUBMITTER": "rank",
    "SAMPLE LITHOLOGY PER SUBMITTER": "lithology",
    "LAB2 TOTAL MOISTURE IN %": "moisture",
    "LAB2 ASH YIELD IN   % ON AS-RECEIVED BASIS": "ash",
    "LAB2 VOLATILE MATTER IN  % ON AS-RECEIVED BASIS": "volatile_matter",
    "LAB2 FIXED CARBON IN  % ON AS-RECEIVED BASIS": "fixed_carbon",
    "CALORIFIC VALUE IN MJ PER kg  ON AS-RECEIVED BASIS": "gcv_mj_kg",
    "LAB2 HYDROGEN IN  % ON AS-RECEIVED BASIS": "hydrogen",
    "LAB2 CARBON IN  % ON AS-RECEIVED BASIS": "carbon",
    "LAB2 NITROGEN IN  % ON AS-RECEIVED BASIS": "nitrogen",
    "LAB2 SULFUR IN  % ON AS-RECEIVED BASIS": "sulfur",
    "LAB2 OXYGEN IN  % ON AS-RECEIVED BASIS": "oxygen",
}


def load_wocqi_raw() -> pd.DataFrame:
    """Load main WoCQI v1.1 and Addendum v1 Excel files and unify column names."""
    main_path = RAW_DIR / "WoCQI_v1_1.xls"
    df_main = pd.read_excel(main_path, sheet_name="WoCQI-version 1", header=1)
    df_main["source_file"] = "WoCQI_v1_1"

    add_files = list(RAW_DIR.glob("WoCQI_ADD_*.xls"))
    if add_files:
        xls_add = pd.ExcelFile(add_files[0])
        df_add = pd.read_excel(add_files[0], sheet_name=xls_add.sheet_names[0], header=1)
        df_add["source_file"] = add_files[0].name
        df = pd.concat([df_main, df_add], ignore_index=True)
    else:
        df = df_main

    # Replace standard USGS missing markers with NaN
    df = df.replace(["n.d.", "nd", "N.D.", "<RPT", "-", ""], np.nan)

    # Keep and rename only relevant columns that exist
    available_cols = {k: v for k, v in COLUMN_MAP.items() if k in df.columns}
    df = df[list(available_cols.keys()) + ["source_file"]].rename(columns=available_cols)
    return df


if __name__ == "__main__":
    raw_df = load_wocqi_raw()
    print(f"Loaded raw shape: {raw_df.shape}")
    print(raw_df.head(3))