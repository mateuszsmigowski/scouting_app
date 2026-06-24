import os
from datetime import datetime

import pandas as pd
import soccerdata as sd

LEAGUE_MAPPING = {
    "ENG-Premier League": "eng Premier League",
    "ESP-La Liga": "es La Liga",
    "FRA-Ligue 1": "fr Ligue 1",
    "GER-Bundesliga": "de Bundesliga",
    "ITA-Serie A": "it Serie A",
}


def update_player_metadata(
    base_file: str = "data/players_data-2024_2025.csv",
    output_file: str = "data/players_data_hybrid.csv",
) -> None:
    """
    Update age, club, and league metadata using a soft update strategy.

    The function removes transfer-related duplicates by keeping the row with the
    highest statistical credibility, represented by the highest number of minutes.
    It also calculates fallback age dynamically based on the birth year for players
    who are no longer present in the current Top 5 leagues dataset.

    :param base_file: Path to the historical input CSV file.
    :param output_file: Path to the output CSV file.
    :return: None
    """
    if not os.path.exists(base_file):
        print(f"Error: Base file '{base_file}' not found.")
        return

    print("1. Loading historical database (24/25)...")
    df_base = pd.read_csv(base_file)
    df_base = _remove_player_duplicates(df_base)

    print("2. Connecting to FBref via soccerdata (fetching current 25/26 season)...")
    try:
        df_updates = _load_current_player_updates()
    except Exception as error:
        print(f"Error while fetching data via soccerdata: {error}")
        return

    print(f"Fetched current metadata for {len(df_updates)} players in Top 5 leagues.")
    print(
        "3. Synchronizing databases (Soft Update - keeping all historical players)..."
    )

    df_merged = pd.merge(df_base, df_updates, on="Player", how="left")
    df_merged = _apply_metadata_updates(df_merged)
    df_merged = _update_age(df_merged)
    df_merged = df_merged.drop(columns=["New_Squad", "New_Comp", "New_Age"])

    df_merged.to_csv(output_file, index=False)

    print(f"✅ Success! Hybrid dataset saved to: {output_file}")
    print(f"📊 Summary: Final dataset contains {len(df_merged)} unique players.")


def _remove_player_duplicates(df_base: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate player rows and keep the row with the highest minutes played.

    :param df_base: Historical player dataset.
    :return: Deduplicated dataset with one row per player.
    """
    return df_base.sort_values(by="Min", ascending=True).drop_duplicates(
        subset=["Player"], keep="last"
    )


def _load_current_player_updates() -> pd.DataFrame:
    """
    Load current player metadata from FBref and normalize column names.

    The function flattens the data returned by the API, detects the relevant
    player-related columns, maps league names to the target format, and removes
    duplicate player entries.

    :return: DataFrame with normalized update columns.
    """
    fbref = sd.FBref(leagues="Big 5 European Leagues Combined", seasons="25-26")
    df_new_stats = fbref.read_player_season_stats(stat_type="standard")

    df_new = df_new_stats.reset_index()
    cols = df_new.columns.tolist()

    player_col = next((col for col in cols if "player" in str(col).lower()), "player")
    team_col = next(
        (
            col
            for col in cols
            if "team" in str(col).lower() or "squad" in str(col).lower()
        ),
        "team",
    )
    league_col = next(
        (
            col
            for col in cols
            if "league" in str(col).lower() or "comp" in str(col).lower()
        ),
        "league",
    )
    age_col = next((col for col in cols if "age" in str(col).lower()), "age")

    df_updates = df_new[[player_col, team_col, league_col, age_col]].copy()
    df_updates.columns = ["Player", "New_Squad", "New_Comp", "New_Age"]
    df_updates["New_Comp"] = df_updates["New_Comp"].replace(LEAGUE_MAPPING)

    return df_updates.drop_duplicates(subset=["Player"], keep="last")


def _apply_metadata_updates(df_merged: pd.DataFrame) -> pd.DataFrame:
    """
    Apply squad and competition updates using a soft update strategy.

    If a player is not found in the current season dataset, the original values
    are preserved.

    :param df_merged: Merged historical and current dataset.
    :return: DataFrame with updated squad and competition values.
    """
    df_merged["Squad"] = df_merged["New_Squad"].fillna(df_merged["Squad"])
    df_merged["Comp"] = df_merged["New_Comp"].fillna(df_merged["Comp"])
    return df_merged


def _update_age(df_merged: pd.DataFrame) -> pd.DataFrame:
    """
    Update player age using current API data or fallback calculation.

    The function uses the age from the current dataset when available.
    Otherwise, it calculates fallback age from the birth year. If the birth
    year is unavailable, it falls back to the previous age incremented by one.
    Missing values are finally replaced with 25.

    :param df_merged: Merged historical and current dataset.
    :return: DataFrame with updated age values.
    """
    current_year = datetime.now().year

    if "Born" in df_merged.columns:
        fallback_age = current_year - df_merged["Born"]
        fallback_age = fallback_age.fillna(df_merged["Age"] + 1)
    else:
        fallback_age = df_merged["Age"] + 1

    df_merged["Age"] = (
        df_merged["New_Age"].fillna(fallback_age).fillna(25).round().astype(int)
    )
    return df_merged


if __name__ == "__main__":
    update_player_metadata()
