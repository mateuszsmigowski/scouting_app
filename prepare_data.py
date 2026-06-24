import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

MIN_MINUTES = 900

META_COLS = [
    "Player",
    "Nation",
    "Pos",
    "Squad",
    "Comp",
    "Age",
    "Min",
    "90s",
    "Market_Value",
]

RAW_COUNT_COLS = [
    "npxG",
    "xAG",
    "SCA",
    "Sh",
    "SoT",
    "PrgP",
    "PrgC",
    "PrgR",
    "Touches",
    "Tkl",
    "Int",
    "Blocks",
    "Clr",
    "Recov",
]

PERCENTAGE_COLS = ["Cmp%", "Succ%", "Won%"]

GK_RAW_COUNT_COLS = [
    "Saves",
    "SoTA",
    "PSxG+/-",
    "PSxG-GA",
    "Cmp",
    "Att",
    "Stp",
    "#OPA",
]

GK_PERCENTAGE_COLS = ["Save%", "CS%", "Stp%", "Launch%"]


def load_and_enrich_data(fbref_path: str, tm_path: str | None = None) -> pd.DataFrame:
    """
    Load raw data and optionally enrich it with Transfermarkt prices.

    :param fbref_path: Path to the main FBref dataset.
    :param tm_path: Path to the Transfermarkt dataset.
    :return: DataFrame containing merged data.
    :rtype: pd.DataFrame
    """
    df = pd.read_csv(fbref_path).copy()

    if tm_path and os.path.exists(tm_path):
        df_tm = pd.read_csv(tm_path)
        return pd.merge(df, df_tm[["Player", "Market_Value"]], on="Player", how="left")

    return df.assign(Market_Value=np.nan)


def clean_and_normalize(
    df: pd.DataFrame,
    raw_cols: list[str],
    pct_cols: list[str],
    is_gk: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Filter records, keep relevant columns, and create per-90 metrics.

    :param df: Raw input DataFrame.
    :param raw_cols: Raw count columns to convert to per-90 metrics.
    :param pct_cols: Percentage columns to keep unchanged.
    :param is_gk: Whether to process goalkeepers instead of outfield players.
    :return: Cleaned DataFrame and feature column list.
    :rtype: tuple[pd.DataFrame, list[str]]
    """
    df = df[df["Min"] >= MIN_MINUTES].copy()

    if is_gk:
        df = df[df["Pos"].str.contains("GK", na=False)].copy()
    else:
        df = df[~df["Pos"].str.contains("GK", na=False)].copy()

    normalized_cols = [
        f"{col}_per90" for col in raw_cols if col in df.columns and "90s" in df.columns
    ]

    for col in raw_cols:
        if col in df.columns and "90s" in df.columns:
            df[f"{col}_per90"] = df[col] / df["90s"]

    available_meta = [col for col in META_COLS if col in df.columns]
    available_pct = [col for col in pct_cols if col in df.columns]
    final_columns = available_meta + normalized_cols + available_pct

    df_clean = df[final_columns].copy()
    feature_cols = normalized_cols + available_pct
    df_clean[feature_cols] = df_clean[feature_cols].fillna(0.0)

    return df_clean.reset_index(drop=True), feature_cols


def train_models_and_save(
    df: pd.DataFrame,
    feature_cols: list[str],
    output_dir: str = "artifacts",
    suffix: str = "",
) -> None:
    """
    Scale features, train anomaly detection, and save pipeline artifacts.

    :param df: Cleaned DataFrame.
    :param feature_cols: Feature columns used for training.
    :param output_dir: Directory where artifacts will be saved.
    :param suffix: Suffix appended to saved filenames.
    :return: None
    :rtype: None
    """
    os.makedirs(output_dir, exist_ok=True)

    x = df[feature_cols].values

    scaler = StandardScaler()
    scaler.fit(x)

    iso_forest = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
    iso_forest.fit(x)

    joblib.dump(scaler, os.path.join(output_dir, f"scaler{suffix}.pkl"))
    joblib.dump(iso_forest, os.path.join(output_dir, f"model_if{suffix}.pkl"))
    joblib.dump(feature_cols, os.path.join(output_dir, f"feature_columns{suffix}.pkl"))
    df.to_csv(os.path.join(output_dir, f"players_clean{suffix}.csv"), index=False)

    print(
        f"Pipeline executed successfully for suffix '{suffix}'. Matrix dims: {x.shape}."
    )
    print(f"Number of features used: {len(feature_cols)}.\n")


def process_player_group(
    df_raw: pd.DataFrame,
    raw_cols: list[str],
    pct_cols: list[str],
    is_gk: bool,
    suffix: str,
    label: str,
) -> None:
    """
    Process one player group and save its artifacts.

    :param df_raw: Raw input DataFrame.
    :param raw_cols: Raw count columns for the group.
    :param pct_cols: Percentage columns for the group.
    :param is_gk: Whether the processed group is goalkeeper-only.
    :param suffix: Suffix appended to saved artifact filenames.
    :param label: Console label for the processed group.
    :return: None
    :rtype: None
    """
    print(f"Processing {label}...")
    df_clean, feature_cols = clean_and_normalize(
        df_raw,
        raw_cols=raw_cols,
        pct_cols=pct_cols,
        is_gk=is_gk,
    )
    train_models_and_save(df_clean, feature_cols, suffix=suffix)


if __name__ == "__main__":
    raw_data_path = "data/players_data_hybrid.csv"

    if not os.path.exists(raw_data_path):
        print(f"Error: Could not find {raw_data_path}. Please check your data folder.")
    else:
        df_raw = load_and_enrich_data(raw_data_path)

        process_player_group(
            df_raw,
            raw_cols=RAW_COUNT_COLS,
            pct_cols=PERCENTAGE_COLS,
            is_gk=False,
            suffix="",
            label="Outfield Players",
        )

        process_player_group(
            df_raw,
            raw_cols=GK_RAW_COUNT_COLS,
            pct_cols=GK_PERCENTAGE_COLS,
            is_gk=True,
            suffix="_gk",
            label="Goalkeepers",
        )
