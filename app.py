import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from scipy.stats import percentileofscore

from tm_scraper import get_transfermarkt_value, normalize_name

# --- FEATURE MAPPINGS ---
FEATURE_MAPPING: dict[str, str] = {
    "npxG_per90": "Non-Penalty Expected Goals",
    "xAG_per90": "Expected Assisted Goals",
    "SCA_per90": "Shot-Creating Actions",
    "Sh_per90": "Shots Total",
    "SoT_per90": "Shots on Target",
    "PrgP_per90": "Progressive Passes",
    "PrgC_per90": "Progressive Carries",
    "PrgR_per90": "Progressive Passes Received",
    "Touches_per90": "Touches",
    "Cmp%": "Pass Completion %",
    "Succ%": "Successful Take-Ons %",
    "Tkl_per90": "Tackles",
    "Int_per90": "Interceptions",
    "Blocks_per90": "Blocks",
    "Clr_per90": "Clearances",
    "Recov_per90": "Recoveries",
    "Won%": "Aerial Duels Won %",
}

FEATURE_MAPPING_GK: dict[str, str] = {
    "Saves_per90": "Saves",
    "SoTA_per90": "Shots on Target Against",
    "PSxG+/-_per90": "Goals Prevented (PSxG +/-)",
    "Cmp_per90": "Launched Passes Completed",
    "Att_per90": "Launched Passes Attempted",
    "Stp_per90": "Crosses Stopped",
    "#OPA_per90": "Def. Actions Outside Pen. Area",
    "Save%": "Save %",
    "CS%": "Clean Sheet %",
    "Stp%": "Crosses Stopped %",
    "Launch%": "Long Pass Launch %",
}


# --- DATA LOADING FUNCTIONS ---
@st.cache_data
def load_database(filepath: str) -> pd.DataFrame:
    if not os.path.exists(filepath):
        st.error(
            f"Database file '{filepath}' is missing. Please run the offline pipeline first."
        )
        st.stop()

    return pd.read_csv(filepath)


@st.cache_resource
def load_artifacts(
    scaler_path: str,
    features_path: str,
    if_path: str,
) -> tuple[StandardScaler, list[str], IsolationForest]:
    try:
        scaler = joblib.load(scaler_path)
        feature_cols = joblib.load(features_path)
        if_model = joblib.load(if_path)
        return scaler, feature_cols, if_model
    except FileNotFoundError:
        st.error("Model artifacts are missing. Please run the offline pipeline first.")
        st.stop()


# --- ML FUNCTIONS ---
def run_knn(
    df: pd.DataFrame,
    ref_player_name: str,
    features: list[str],
    scaler_model: StandardScaler,
    min_age: int,
    max_age: int,
    positions: list[str],
    leagues: list[str],
    squads: list[str],
    nations: list[str],
    top_n: int = 10,
) -> pd.DataFrame:
    ref_player_data = df[df["Player"] == ref_player_name]
    if ref_player_data.empty:
        return pd.DataFrame()

    ref_vector = scaler_model.transform(ref_player_data[features])

    df_filtered = df[
        (df["Age"] >= min_age)
        & (df["Age"] <= max_age)
        & (df["Pos"].isin(positions))
        & (df["Comp"].isin(leagues))
        & (df["Squad"].isin(squads))
        & (df["Nation"].isin(nations))
        & (df["Player"] != ref_player_name)
    ].copy()

    if df_filtered.empty:
        return pd.DataFrame()

    target_matrix = scaler_model.transform(df_filtered[features])
    distances = euclidean_distances(ref_vector, target_matrix)[0]

    df_filtered["Score"] = distances
    return df_filtered.sort_values(by="Score", ascending=True).head(top_n)


def run_topsis(
    df: pd.DataFrame,
    features: list[str],
    scaler_model: StandardScaler,
    min_age: int,
    max_age: int,
    positions: list[str],
    leagues: list[str],
    squads: list[str],
    nations: list[str],
    weights_dict: dict[str, float],
    top_n: int = 10,
) -> pd.DataFrame:
    df_filtered = df[
        (df["Age"] >= min_age)
        & (df["Age"] <= max_age)
        & (df["Pos"].isin(positions))
        & (df["Comp"].isin(leagues))
        & (df["Squad"].isin(squads))
        & (df["Nation"].isin(nations))
    ].copy()

    if df_filtered.empty:
        return pd.DataFrame()

    matrix = scaler_model.transform(df_filtered[features])
    weight_vector = np.array([weights_dict[f] for f in features])
    weighted_matrix = matrix * weight_vector

    ideal_best = np.max(weighted_matrix, axis=0)
    ideal_worst = np.min(weighted_matrix, axis=0)

    d_plus = np.sqrt(np.sum((weighted_matrix - ideal_best) ** 2, axis=1))
    d_minus = np.sqrt(np.sum((weighted_matrix - ideal_worst) ** 2, axis=1))

    closeness = d_minus / (d_plus + d_minus + 1e-9)
    df_filtered["Score"] = closeness
    return df_filtered.sort_values(by="Score", ascending=False).head(top_n)


def run_isolation_forest(
    df: pd.DataFrame,
    features: list[str],
    if_model: IsolationForest,
    min_age: int,
    max_age: int,
    positions: list[str],
    leagues: list[str],
    squads: list[str],
    nations: list[str],
    top_n: int = 10,
) -> pd.DataFrame:
    df_filtered = df[
        (df["Age"] >= min_age)
        & (df["Age"] <= max_age)
        & (df["Pos"].isin(positions))
        & (df["Comp"].isin(leagues))
        & (df["Squad"].isin(squads))
        & (df["Nation"].isin(nations))
    ].copy()

    if df_filtered.empty:
        return pd.DataFrame()

    matrix = df_filtered[features].values
    anomaly_scores = if_model.decision_function(matrix)

    df_filtered["Score"] = anomaly_scores
    return df_filtered.sort_values(by="Score", ascending=True).head(top_n)


# --- VISUALIZATION HELPERS ---
def get_ordered_features(feature_cols: list[str], player_type: str) -> list[str]:
    if player_type == "Outfield Players":
        cat_1 = [
            c
            for c in feature_cols
            if c in ["npxG_per90", "xAG_per90", "SCA_per90", "Sh_per90", "SoT_per90"]
        ]
        cat_2 = [
            c
            for c in feature_cols
            if c
            in [
                "PrgP_per90",
                "PrgC_per90",
                "PrgR_per90",
                "Touches_per90",
                "Cmp%",
                "Succ%",
            ]
        ]
        cat_3 = [
            c
            for c in feature_cols
            if c
            in [
                "Tkl_per90",
                "Int_per90",
                "Blocks_per90",
                "Clr_per90",
                "Recov_per90",
                "Won%",
            ]
        ]
    else:
        cat_1 = [
            c
            for c in feature_cols
            if c in ["Saves_per90", "SoTA_per90", "PSxG+/-_per90", "Save%", "CS%"]
        ]
        cat_2 = [c for c in feature_cols if c in ["Cmp_per90", "Att_per90", "Launch%"]]
        cat_3 = [c for c in feature_cols if c in ["Stp_per90", "#OPA_per90", "Stp%"]]

    leftovers = [c for c in feature_cols if c not in (cat_1 + cat_2 + cat_3)]
    return cat_1 + cat_2 + cat_3 + leftovers


def build_radar_dataframe(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    radar_scaler = MinMaxScaler()
    radar_data = radar_scaler.fit_transform(df[feature_cols])
    df_radar = pd.DataFrame(radar_data, columns=feature_cols)
    df_radar["Player"] = df["Player"].values
    return df_radar


def format_stat_value(col: str, value: float) -> str:
    if "%" in col:
        return f"{value:.1f}"
    return f"{value:.2f}"


def format_stat_delta(col: str, value: float) -> str:
    if abs(value) < 1e-9:
        return "0.00" if "%" not in col else "0.0"
    prefix = "+" if value > 0 else "-"
    return prefix + format_stat_value(col, abs(value))


PERCENTILE_CONTEXT_OPTIONS = ("League", "Position", "League + Position")


def get_peer_group(
    df: pd.DataFrame,
    comp: str | None = None,
    pos: str | None = None,
) -> pd.DataFrame:
    peers = df
    if comp is not None:
        peers = peers[peers["Comp"] == comp]
    if pos is not None:
        peers = peers[peers["Pos"] == pos]
    return peers


def resolve_percentile_filters(
    player_row: pd.Series,
    percentile_context: str,
) -> tuple[str | None, str | None]:
    if percentile_context == "League":
        return player_row["Comp"], None
    if percentile_context == "Position":
        return None, player_row["Pos"]
    return player_row["Comp"], player_row["Pos"]


def describe_percentile_context(
    percentile_context: str,
    comp: str | None,
    pos: str | None,
) -> str:
    if percentile_context == "League" and comp:
        return comp
    if percentile_context == "Position" and pos:
        return pos
    if comp and pos:
        return f"{comp} / {pos}"
    return percentile_context


def compute_percentile_rank(value: float, peer_values: pd.Series) -> float:
    clean = peer_values.dropna()
    if clean.empty:
        return float("nan")
    return float(percentileofscore(clean, value, kind="rank"))


def format_percentile_display(pct: float) -> str:
    if pd.isna(pct):
        return "N/A"
    top = max(1, int(round(100 - pct))) if pct < 99.5 else 1
    return f"{pct:.0f}th (Top {top}%)"


def build_stats_table_with_percentiles(
    player_row: pd.Series,
    df: pd.DataFrame,
    ordered_features: list[str],
    mapping: dict[str, str],
    percentile_context: str,
) -> tuple[pd.DataFrame, int, str]:
    comp, pos = resolve_percentile_filters(player_row, percentile_context)
    peers = get_peer_group(df, comp, pos)
    context_label = describe_percentile_context(percentile_context, comp, pos)

    rows = []
    for col in ordered_features:
        pct = compute_percentile_rank(player_row[col], peers[col])
        rows.append(
            {
                "Metric": mapping.get(col, col),
                "Value": format_stat_value(col, player_row[col]),
                "Percentile": format_percentile_display(pct),
            }
        )

    return pd.DataFrame(rows), len(peers), context_label


def render_profile_charts(
    player_name: str,
    df_radar: pd.DataFrame,
    df_source: pd.DataFrame,
    ordered_features: list[str],
    mapping: dict[str, str],
    ref_player_name: str | None = None,
    ref_trace_name: str | None = None,
) -> None:
    mapped_features = [mapping.get(f, f) for f in ordered_features]

    player_rows = df_radar[df_radar["Player"] == player_name]
    if player_rows.empty:
        st.warning("No chart data available for this player.")
        return

    p_data = player_rows[ordered_features].values[0]

    ref_data = None
    if ref_player_name is not None:
        ref_rows = df_radar[df_radar["Player"] == ref_player_name]
        if not ref_rows.empty:
            ref_data = ref_rows[ordered_features].values[0]

    tab1, tab2, tab3 = st.tabs(
        [
            "🕸️ Radar Chart (Shape Overview)",
            "📊 Bar Chart (Detailed Comparison)",
            "📍 2-Stat Map (Direct Comparison)",
        ]
    )

    with tab1:
        radar_p_data = list(p_data) + [p_data[0]]
        radar_ref_data = (
            list(ref_data) + [ref_data[0]] if ref_data is not None else None
        )
        radar_theta = list(mapped_features) + [mapped_features[0]]

        fig_radar = go.Figure()
        fig_radar.add_trace(
            go.Scatterpolar(
                r=radar_p_data,
                theta=radar_theta,
                fill="toself",
                name=player_name,
                line=dict(color="#00b4d8", width=2),
                fillcolor="rgba(0, 180, 216, 0.4)",
                hovertemplate="%{theta}: <b>%{r:.3f}</b><extra></extra>",
            )
        )
        if ref_data is not None:
            ref_label = ref_trace_name or f"Reference: {ref_player_name}"
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=radar_ref_data,
                    theta=radar_theta,
                    fill="toself",
                    name=ref_label,
                    line=dict(color="#f72585", width=2, dash="dot"),
                    fillcolor="rgba(247, 37, 133, 0.2)",
                    hovertemplate="%{theta}: <b>%{r:.3f}</b><extra></extra>",
                )
            )
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True, range=[0, 1], gridcolor="rgba(255, 255, 255, 0.2)"
                ),
                angularaxis=dict(gridcolor="rgba(255, 255, 255, 0.2)"),
            ),
            showlegend=True,
            legend=dict(
                orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1
            ),
            margin=dict(l=80, r=80, t=20, b=20),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    with tab2:
        fig_bar = go.Figure()
        fig_bar.add_trace(
            go.Bar(
                y=mapped_features,
                x=p_data,
                name=player_name,
                orientation="h",
                marker=dict(color="#00b4d8"),
                hovertemplate="<b>%{y}</b><br>Score: %{x:.3f}<extra></extra>",
            )
        )
        if ref_data is not None:
            ref_label = ref_trace_name or f"Reference: {ref_player_name}"
            fig_bar.add_trace(
                go.Bar(
                    y=mapped_features,
                    x=ref_data,
                    name=ref_label,
                    orientation="h",
                    marker=dict(color="#f72585"),
                    hovertemplate="<b>%{y}</b><br>Score: %{x:.3f}<extra></extra>",
                )
            )
        fig_bar.update_layout(
            barmode="group",
            xaxis_title="Normalized Score (0.0 to 1.0)",
            yaxis=dict(autorange="reversed"),
            height=600,
            showlegend=True,
            legend=dict(
                orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1
            ),
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with tab3:
        player_source_rows = df_source[df_source["Player"] == player_name]
        if player_source_rows.empty:
            st.warning("No source data available for 2-stat visualization.")
            return

        player_row = player_source_rows.iloc[0]
        default_context_idx = PERCENTILE_CONTEXT_OPTIONS.index("League + Position")
        scatter_context = st.selectbox(
            "Comparison context:",
            options=PERCENTILE_CONTEXT_OPTIONS,
            index=default_context_idx,
            key=f"scatter_context_{player_name}",
        )

        metric_col_1, metric_col_2 = st.columns(2)
        with metric_col_1:
            x_metric = st.selectbox(
                "X-axis metric:",
                options=ordered_features,
                index=0,
                format_func=lambda c: mapping.get(c, c),
                key=f"scatter_x_{player_name}",
            )
        with metric_col_2:
            y_default = 1 if len(ordered_features) > 1 else 0
            y_metric = st.selectbox(
                "Y-axis metric:",
                options=ordered_features,
                index=y_default,
                format_func=lambda c: mapping.get(c, c),
                key=f"scatter_y_{player_name}",
            )

        if x_metric == y_metric:
            st.info("Choose two different metrics to plot a meaningful comparison.")
            return

        comp, pos = resolve_percentile_filters(player_row, scatter_context)
        peers = get_peer_group(df_source, comp, pos).copy()
        context_label = describe_percentile_context(scatter_context, comp, pos)

        metric_pair = [x_metric, y_metric]
        peer_matrix = peers[metric_pair].apply(pd.to_numeric, errors="coerce")
        valid_mask = peer_matrix.notna().all(axis=1)
        peers = peers.loc[valid_mask].copy()
        peer_matrix = peer_matrix.loc[valid_mask]

        if len(peers) < 2:
            st.warning(
                "Not enough comparable players with complete stats for this 2-stat view."
            )
            return

        if player_name not in peers["Player"].values:
            st.warning(
                "Selected player has missing values in one of the selected metrics."
            )
            return

        df_pca = peers[["Player"]].copy().reset_index(drop=True)
        df_pca["X"] = peer_matrix[x_metric].reset_index(drop=True).values
        df_pca["Y"] = peer_matrix[y_metric].reset_index(drop=True).values
        if "Comp" in peers.columns:
            df_pca["Comp"] = peers["Comp"].reset_index(drop=True).values
        if "Pos" in peers.columns:
            df_pca["Pos"] = peers["Pos"].reset_index(drop=True).values
        if "Squad" in peers.columns:
            df_pca["Squad"] = peers["Squad"].reset_index(drop=True).values

        fig_scatter = go.Figure()

        bg_points = df_pca[
            (df_pca["Player"] != player_name) & (df_pca["Player"] != ref_player_name)
        ]
        fig_scatter.add_trace(
            go.Scatter(
                x=bg_points["X"],
                y=bg_points["Y"],
                mode="markers",
                name="Peer group",
                marker=dict(color="rgba(180, 180, 180, 0.55)", size=8),
                text=bg_points["Player"],
                customdata=bg_points[["Comp", "Pos", "Squad"]].fillna("").values,
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    f"{mapping.get(x_metric, x_metric)}: %{{x:.2f}}<br>"
                    f"{mapping.get(y_metric, y_metric)}: %{{y:.2f}}<br>"
                    "League: %{customdata[0]}<br>"
                    "Position: %{customdata[1]}<br>"
                    "Team: %{customdata[2]}"
                    "<extra></extra>"
                ),
            )
        )

        if ref_player_name is not None and ref_player_name in df_pca["Player"].values:
            ref_point = df_pca[df_pca["Player"] == ref_player_name]
            ref_label = ref_trace_name or f"Reference: {ref_player_name}"
            fig_scatter.add_trace(
                go.Scatter(
                    x=ref_point["X"],
                    y=ref_point["Y"],
                    mode="markers+text",
                    name=ref_label,
                    text=ref_point["Player"],
                    textposition="top center",
                    marker=dict(color="#f72585", size=13, symbol="diamond"),
                    customdata=ref_point[["Comp", "Pos", "Squad"]].fillna("").values,
                    hovertemplate=(
                        "<b>%{text}</b><br>"
                        f"{mapping.get(x_metric, x_metric)}: %{{x:.2f}}<br>"
                        f"{mapping.get(y_metric, y_metric)}: %{{y:.2f}}<br>"
                        "League: %{customdata[0]}<br>"
                        "Position: %{customdata[1]}<br>"
                        "Team: %{customdata[2]}"
                        "<extra></extra>"
                    ),
                )
            )

        target_point = df_pca[df_pca["Player"] == player_name]
        fig_scatter.add_trace(
            go.Scatter(
                x=target_point["X"],
                y=target_point["Y"],
                mode="markers+text",
                name=player_name,
                text=target_point["Player"],
                textposition="top center",
                marker=dict(color="#00b4d8", size=14, symbol="star"),
                customdata=target_point[["Comp", "Pos", "Squad"]].fillna("").values,
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    f"{mapping.get(x_metric, x_metric)}: %{{x:.2f}}<br>"
                    f"{mapping.get(y_metric, y_metric)}: %{{y:.2f}}<br>"
                    "League: %{customdata[0]}<br>"
                    "Position: %{customdata[1]}<br>"
                    "Team: %{customdata[2]}"
                    "<extra></extra>"
                ),
            )
        )

        fig_scatter.update_layout(
            xaxis_title=mapping.get(x_metric, x_metric),
            yaxis_title=mapping.get(y_metric, y_metric),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=20, b=20),
            height=600,
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
        st.caption(
            f"Context: {context_label} | Players in sample: {len(df_pca)}"
        )

        player_x = float(target_point["X"].iloc[0])
        player_y = float(target_point["Y"].iloc[0])
        x_pct = compute_percentile_rank(player_x, peer_matrix[x_metric])
        y_pct = compute_percentile_rank(player_y, peer_matrix[y_metric])
        st.markdown(
            f"**{player_name} in this peer group:** "
            f"{mapping.get(x_metric, x_metric)} = **{player_x:.2f}** ({format_percentile_display(x_pct)}), "
            f"{mapping.get(y_metric, y_metric)} = **{player_y:.2f}** ({format_percentile_display(y_pct)})."
        )


def load_season_databases(player_type: str) -> dict[str, pd.DataFrame]:
    """
    Load per-season CSV databases for season-to-season progress analysis.
    Adjust the file paths in `season_files` to match your local artifact names.
    """
    # Prefer season-specific source files from the data pipeline.
    # Both outfield and GK are read from the same seasonal exports.
    season_files: dict[str, str] = {
        "24/25": "data/players_data-2024_2025.csv",
        "25/26": "data/players_data-2025_2026.csv",
    }

    season_dfs: dict[str, pd.DataFrame] = {}
    for season, path in season_files.items():
        if not os.path.exists(path):
            st.warning(
                f"Season file for {season} not found at '{path}'. "
                "Update `load_season_databases` paths if your files are named differently."
            )
            continue
        try:
            season_dfs[season] = pd.read_csv(path)
        except Exception as exc:  # pragma: no cover - defensive
            st.warning(f"Unable to read season file '{path}': {exc}")
    return season_dfs


def safe_per90(value: float | int | None, nineties: float | int | None) -> float:
    if value is None or pd.isna(value) or nineties is None or pd.isna(nineties):
        return float("nan")
    if float(nineties) <= 0:
        return float("nan")
    return float(value) / float(nineties)


def weighted_average(series: pd.Series, weights: pd.Series) -> float:
    mask = series.notna() & weights.notna()
    if not mask.any():
        return float("nan")
    values = series[mask].astype(float)
    w = weights[mask].astype(float)
    if (w <= 0).all():
        return float("nan")
    return float(np.average(values, weights=w))


def extract_metric_value(
    rows: pd.DataFrame,
    metric: str,
    player_type: str,
) -> float:
    # 25/26 source export has fewer advanced columns than 24/25,
    # so each metric includes fallbacks where possible.
    if rows.empty:
        return float("nan")

    nineties = pd.to_numeric(rows.get("90s"), errors="coerce")

    def weighted_col(col_name: str) -> float:
        if col_name not in rows.columns:
            return float("nan")
        return weighted_average(pd.to_numeric(rows[col_name], errors="coerce"), nineties)

    def sum_col(col_name: str) -> float:
        if col_name not in rows.columns:
            return float("nan")
        values = pd.to_numeric(rows[col_name], errors="coerce").dropna()
        if values.empty:
            return float("nan")
        return float(values.sum())

    if player_type == "Outfield Players":
        if metric == "npxG_per90":
            return safe_per90(sum_col("npxG"), sum_col("90s"))
        if metric == "xAG_per90":
            return safe_per90(sum_col("xAG"), sum_col("90s"))
        if metric == "SCA_per90":
            return safe_per90(sum_col("SCA"), sum_col("90s"))
        if metric == "Sh_per90":
            value = weighted_col("Sh/90")
            return value if not pd.isna(value) else safe_per90(sum_col("Sh"), sum_col("90s"))
        if metric == "SoT_per90":
            value = weighted_col("SoT/90")
            return (
                value
                if not pd.isna(value)
                else safe_per90(sum_col("SoT"), sum_col("90s"))
            )
        if metric == "PrgP_per90":
            return safe_per90(sum_col("PrgP"), sum_col("90s"))
        if metric == "PrgC_per90":
            return safe_per90(sum_col("PrgC"), sum_col("90s"))
        if metric == "PrgR_per90":
            return safe_per90(sum_col("PrgR"), sum_col("90s"))
        if metric == "Touches_per90":
            return safe_per90(sum_col("Touches"), sum_col("90s"))
        if metric == "Tkl_per90":
            return safe_per90(sum_col("Tkl"), sum_col("90s"))
        if metric == "Int_per90":
            return safe_per90(sum_col("Int"), sum_col("90s"))
        if metric == "Blocks_per90":
            blocks_total = sum_col("Blocks_stats_defense")
            if pd.isna(blocks_total):
                blocks_total = sum_col("Blocks")
            return safe_per90(blocks_total, sum_col("90s"))
        if metric == "Clr_per90":
            return safe_per90(sum_col("Clr"), sum_col("90s"))
        if metric == "Recov_per90":
            return safe_per90(sum_col("Recov"), sum_col("90s"))
        if metric == "Cmp%":
            return weighted_col("Cmp%")
        if metric == "Succ%":
            value = weighted_col("Succ%")
            if not pd.isna(value):
                return value
            return float("nan")
        if metric == "Won%":
            value = weighted_col("Won%")
            if not pd.isna(value):
                return value
            won = sum_col("Won")
            lost = sum_col("Lost_stats_misc")
            total_duels = won + lost if not pd.isna(won) and not pd.isna(lost) else float(
                "nan"
            )
            if pd.isna(total_duels) or total_duels <= 0:
                return float("nan")
            return 100.0 * won / total_duels

    if metric == "Saves_per90":
        return safe_per90(sum_col("Saves"), sum_col("90s"))
    if metric == "SoTA_per90":
        return safe_per90(sum_col("SoTA"), sum_col("90s"))
    if metric == "PSxG+/-_per90":
        value = weighted_col("/90")
        if not pd.isna(value):
            return value
        return safe_per90(sum_col("PSxG+/-"), sum_col("90s"))
    if metric == "Cmp_per90":
        return safe_per90(sum_col("Cmp_stats_keeper_adv"), sum_col("90s"))
    if metric == "Att_per90":
        return safe_per90(sum_col("Att_stats_keeper_adv"), sum_col("90s"))
    if metric == "Stp_per90":
        return safe_per90(sum_col("Stp"), sum_col("90s"))
    if metric == "#OPA_per90":
        value = weighted_col("#OPA/90")
        if not pd.isna(value):
            return value
        return safe_per90(sum_col("#OPA"), sum_col("90s"))
    if metric == "Save%":
        return weighted_col("Save%")
    if metric == "CS%":
        return weighted_col("CS%")
    if metric == "Stp%":
        return weighted_col("Stp%")
    if metric == "Launch%":
        return weighted_col("Launch%")

    return float("nan")


def build_season_progress_dataframe(
    player_name: str,
    season_dfs: dict[str, pd.DataFrame],
    feature_cols: list[str],
    player_type: str,
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for season, df_season in season_dfs.items():
        rows = df_season[df_season["Player"] == player_name]
        if rows.empty:
            continue
        for col in feature_cols:
            value = extract_metric_value(rows, col, player_type)
            if pd.isna(value):
                continue
            records.append(
                {
                    "Season": season,
                    "Metric": col,
                    "Value": float(value),
                }
            )
    return pd.DataFrame.from_records(records)


def render_season_progress_section(
    player_name: str,
    player_type: str,
    feature_cols: list[str],
    mapping: dict[str, str],
) -> None:
    st.markdown("---")
    st.subheader("Season-to-Season Progress")

    season_dfs = load_season_databases(player_type)
    if not season_dfs:
        st.info(
            "Configure per-season CSV files in `load_season_databases` "
            "to enable season-to-season progress analysis."
        )
        return

    progress_df = build_season_progress_dataframe(
        player_name,
        season_dfs,
        feature_cols,
        player_type,
    )
    if progress_df.empty:
        st.info(
            "No per-season records found for this player in the configured CSV files."
        )
        return

    available_metrics = [
        col for col in feature_cols if col in progress_df["Metric"].unique()
    ]
    if not available_metrics:
        st.info("No overlapping metrics between season files and current feature set.")
        return

    display_metrics = st.multiselect(
        "Select metrics to display:",
        options=available_metrics,
        default=available_metrics[: min(5, len(available_metrics))],
        format_func=lambda c: mapping.get(c, c),
    )
    if not display_metrics:
        st.info("Select at least one metric to show season-to-season progress.")
        return

    plot_df = progress_df[progress_df["Metric"].isin(display_metrics)].copy()
    plot_df["MetricLabel"] = plot_df["Metric"].map(mapping).fillna(plot_df["Metric"])

    fig = go.Figure()
    for metric in display_metrics:
        subset = plot_df[plot_df["Metric"] == metric].sort_values("Season")
        if subset.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=subset["Season"],
                y=subset["Value"],
                mode="lines+markers",
                name=mapping.get(metric, metric),
                hovertemplate="<b>%{x}</b><br>%{y:.2f} per 90<extra></extra>",
            )
        )

    fig.update_layout(
        xaxis_title="Season",
        yaxis_title="Raw per-90 value",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        margin=dict(l=40, r=20, t=40, b=40),
    )
    st.plotly_chart(fig, use_container_width=True)


def build_comparison_stats_table(
    row_a: pd.Series,
    row_b: pd.Series,
    ordered_features: list[str],
    mapping: dict[str, str],
    player_a_name: str,
    player_b_name: str,
    df: pd.DataFrame | None = None,
    percentile_context: str = "League + Position",
) -> pd.DataFrame:
    peers_a = None
    peers_b = None
    if df is not None:
        comp_a, pos_a = resolve_percentile_filters(row_a, percentile_context)
        comp_b, pos_b = resolve_percentile_filters(row_b, percentile_context)
        peers_a = get_peer_group(df, comp_a, pos_a)
        peers_b = get_peer_group(df, comp_b, pos_b)

    rows = []
    for col in ordered_features:
        val_a = row_a[col]
        val_b = row_b[col]
        delta = val_a - val_b
        if abs(delta) < 1e-9:
            leader = "Tie"
        elif delta > 0:
            leader = player_a_name
        else:
            leader = player_b_name

        row = {
            "Metric": mapping.get(col, col),
            player_a_name: format_stat_value(col, val_a),
            player_b_name: format_stat_value(col, val_b),
            "Difference": format_stat_delta(col, delta),
            "Leader": leader,
        }

        if peers_a is not None and peers_b is not None:
            pct_a = compute_percentile_rank(val_a, peers_a[col])
            pct_b = compute_percentile_rank(val_b, peers_b[col])
            row[f"{player_a_name} Percentile"] = format_percentile_display(pct_a)
            row[f"{player_b_name} Percentile"] = format_percentile_display(pct_b)

        rows.append(row)
    return pd.DataFrame(rows)


def render_player_metadata_card(row: pd.Series, title: str) -> None:
    st.markdown(f"**{title}**")
    meta_cols = st.columns(3)
    meta_fields = [
        ("Age", int(round(row["Age"]))),
        ("Position", row["Pos"]),
        ("Team", row["Squad"]),
    ]
    for col, (label, value) in zip(meta_cols, meta_fields):
        col.metric(label, value)

    detail_cols = st.columns(3)
    detail_fields = [
        ("League", row["Comp"]),
        ("Nation", row.get("Nation", "—")),
        ("Minutes", int(row["Min"])),
    ]
    for col, (label, value) in zip(detail_cols, detail_fields):
        col.metric(label, value)


# --- MAIN APP LAYOUT ---
st.set_page_config(page_title="Scouting ML Platform", layout="wide")

st.sidebar.title("Data Configuration")
player_type = st.sidebar.radio(
    "Select Player Type:", ["Outfield Players", "Goalkeepers"]
)

if player_type == "Outfield Players":
    db_path = "artifacts/players_clean.csv"
    scaler_path = "artifacts/scaler.pkl"
    features_path = "artifacts/feature_columns.pkl"
    if_path = "artifacts/model_if.pkl"
    current_mapping = FEATURE_MAPPING
else:
    db_path = "artifacts/players_clean_gk.csv"
    scaler_path = "artifacts/scaler_gk.pkl"
    features_path = "artifacts/feature_columns_gk.pkl"
    if_path = "artifacts/model_if_gk.pkl"
    current_mapping = FEATURE_MAPPING_GK

df_players = load_database(db_path)
scaler, feature_cols, isolation_forest_model = load_artifacts(
    scaler_path, features_path, if_path
)

# Smart search mapping
player_mapping = {}
for player_name in df_players["Player"].dropna().unique():
    norm_name = normalize_name(player_name)
    display_label = (
        f"{player_name} ({norm_name})" if player_name != norm_name else player_name
    )
    player_mapping[display_label] = player_name

search_options = sorted(list(player_mapping.keys()))

st.sidebar.markdown("---")
st.sidebar.title("Navigation")
app_mode = st.sidebar.radio(
    "Select Analysis Mode:",
    [
        "Player Profile",
        "Compare Players",
        "Find Similar (k-NN)",
        "Ideal Profile (TOPSIS)",
        "Hidden Gems (Isolation Forest)",
    ],
)

if app_mode not in ("Player Profile", "Compare Players"):
    st.sidebar.markdown("---")
    st.sidebar.header("Global Filters")

    selected_leagues = st.sidebar.multiselect(
        "Competitions:",
        options=df_players["Comp"].dropna().unique().tolist(),
        default=df_players["Comp"].dropna().unique().tolist(),
    )

    min_age, max_age = st.sidebar.slider("Age Range:", 15, 40, (18, 30))

    selected_positions = st.sidebar.multiselect(
        "Positions:",
        options=df_players["Pos"].dropna().unique().tolist(),
        default=df_players["Pos"].dropna().unique().tolist(),
    )

    squad_options = sorted(df_players["Squad"].dropna().unique().tolist())
    selected_squad = st.sidebar.selectbox(
        "Squad:",
        options=["All"] + squad_options,
    )
    selected_squads = squad_options if selected_squad == "All" else [selected_squad]

    nation_options = sorted(df_players["Nation"].dropna().unique().tolist())
    selected_nation = st.sidebar.selectbox(
        "Nationality:",
        options=["All"] + nation_options,
    )
    selected_nations = (
        nation_options if selected_nation == "All" else [selected_nation]
    )

st.title("Machine Learning Scouting Platform")

results = pd.DataFrame()
col_name = ""
cmap = "viridis"
selected_player = None

if app_mode == "Player Profile":
    st.subheader("Player Profile")
    selected_label = st.sidebar.selectbox("Select Player:", options=search_options)
    percentile_context = st.sidebar.selectbox(
        "Percentile Context:",
        options=PERCENTILE_CONTEXT_OPTIONS,
        index=2,
        help="Peer group used to calculate percentile ranks for each statistic.",
    )
    selected_player = player_mapping[selected_label]

    player_rows = df_players[df_players["Player"] == selected_player]
    if player_rows.empty:
        st.error("Player not found in the database.")
        st.stop()

    player_row = player_rows.iloc[0]

    meta_cols = st.columns(5)
    meta_fields = [
        ("Age", int(round(player_row["Age"]))),
        ("Position", player_row["Pos"]),
        ("Team", player_row["Squad"]),
        ("League", player_row["Comp"]),
        ("Nation", player_row.get("Nation", "—")),
    ]
    for col, (label, value) in zip(meta_cols, meta_fields):
        col.metric(label, value)

    minutes_cols = st.columns(2)
    minutes_cols[0].metric("Minutes Played", int(player_row["Min"]))
    minutes_cols[1].metric("90s Played", f"{player_row['90s']:.1f}")

    st.markdown("---")
    st.subheader("Statistics")

    ordered_features = get_ordered_features(feature_cols, player_type)
    stats_df, peer_count, context_label = build_stats_table_with_percentiles(
        player_row,
        df_players,
        ordered_features,
        current_mapping,
        percentile_context,
    )
    st.caption(
        f"Percentiles are calculated against **{peer_count}** players in **{context_label}**."
    )
    st.dataframe(stats_df, use_container_width=True, hide_index=True)

    if "market_values" not in st.session_state:
        st.session_state.market_values = {}

    st.markdown("---")
    st.subheader("Market Value")

    if st.button("Fetch Market Value", use_container_width=False):
        with st.spinner(f"Fetching data for {selected_player}..."):
            result = get_transfermarkt_value(selected_player)
            if result["status"] == "success":
                st.session_state.market_values[selected_player] = result["value"]
            elif result["status"] == "warning":
                st.session_state.market_values[selected_player] = "Not Found"
            else:
                st.session_state.market_values[selected_player] = "Unable to Fetch"

    market_value = st.session_state.market_values.get(selected_player, "Unknown")
    st.metric("Transfermarkt Value", market_value)

    st.markdown("---")
    st.subheader("Visual Profile")
    st.info(
        "The statistics are normalized on a scale from 0.0 to 1.0. "
        "A score of **1.0** means the player is the absolute best in the database "
        "for that specific metric. A score of **0.0** means the lowest."
    )
    df_radar = build_radar_dataframe(df_players, feature_cols)
    render_profile_charts(
        selected_player,
        df_radar,
        df_players,
        ordered_features,
        current_mapping,
    )
    render_season_progress_section(
        selected_player,
        player_type,
        feature_cols,
        current_mapping,
    )
    st.stop()

elif app_mode == "Compare Players":
    st.subheader("Compare Two Players")

    percentile_context = st.sidebar.selectbox(
        "Percentile Context:",
        options=PERCENTILE_CONTEXT_OPTIONS,
        index=2,
        key="compare_percentile_context",
        help="Peer group used to calculate percentile ranks for each statistic.",
    )

    compare_col_a, compare_col_b = st.sidebar.columns(2)
    with compare_col_a:
        label_a = st.selectbox(
            "Player A:",
            options=search_options,
            key="compare_player_a",
        )
    with compare_col_b:
        label_b = st.selectbox(
            "Player B:",
            options=search_options,
            index=min(1, len(search_options) - 1),
            key="compare_player_b",
        )

    player_a = player_mapping[label_a]
    player_b = player_mapping[label_b]

    if player_a == player_b:
        st.warning("Select two different players to compare.")
        st.stop()

    rows_a = df_players[df_players["Player"] == player_a]
    rows_b = df_players[df_players["Player"] == player_b]
    if rows_a.empty or rows_b.empty:
        st.error("One or both players were not found in the database.")
        st.stop()

    row_a = rows_a.iloc[0]
    row_b = rows_b.iloc[0]
    ordered_features = get_ordered_features(feature_cols, player_type)

    comp_a, pos_a = resolve_percentile_filters(row_a, percentile_context)
    comp_b, pos_b = resolve_percentile_filters(row_b, percentile_context)
    peers_a = get_peer_group(df_players, comp_a, pos_a)
    peers_b = get_peer_group(df_players, comp_b, pos_b)
    context_label_a = describe_percentile_context(percentile_context, comp_a, pos_a)
    context_label_b = describe_percentile_context(percentile_context, comp_b, pos_b)

    card_a, card_b = st.columns(2)
    with card_a:
        render_player_metadata_card(row_a, player_a)
    with card_b:
        render_player_metadata_card(row_b, player_b)

    st.markdown("---")
    st.subheader("Statistics Comparison")

    comparison_df = build_comparison_stats_table(
        row_a,
        row_b,
        ordered_features,
        current_mapping,
        player_a,
        player_b,
        df=df_players,
        percentile_context=percentile_context,
    )
    st.caption(
        f"Percentiles for **{player_a}**: {len(peers_a)} players in **{context_label_a}**. "
        f"Percentiles for **{player_b}**: {len(peers_b)} players in **{context_label_b}**."
    )
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Visual Comparison")
    st.info(
        "The statistics are normalized on a scale from 0.0 to 1.0. "
        "A score of **1.0** means the player is the absolute best in the database "
        "for that specific metric. A score of **0.0** means the lowest."
    )

    df_radar = build_radar_dataframe(df_players, feature_cols)
    render_profile_charts(
        player_a,
        df_radar,
        df_players,
        ordered_features,
        current_mapping,
        ref_player_name=player_b,
        ref_trace_name=player_b,
    )
    st.stop()

elif app_mode == "Find Similar (k-NN)":
    st.subheader("Discover Players with a Similar Profile")
    selected_label = st.sidebar.selectbox(
        "Select Reference Player:", options=search_options
    )
    selected_player = player_mapping[selected_label]

    results = run_knn(
        df_players,
        selected_player,
        feature_cols,
        scaler,
        min_age,
        max_age,
        selected_positions,
        selected_leagues,
        selected_squads,
        selected_nations,
    )
    col_name = "Distance (Lower is Better)"
    cmap = "viridis_r"

elif app_mode == "Ideal Profile (TOPSIS)":
    st.subheader("Construct the Ideal Player")
    st.sidebar.markdown("---")
    st.sidebar.header("Feature Weights (0-10)")
    weights = {}

    if player_type == "Outfield Players":
        with st.sidebar.expander("Offense & Shooting", expanded=True):
            offense_cols = [
                c
                for c in feature_cols
                if c
                in ["npxG_per90", "xAG_per90", "SCA_per90", "Sh_per90", "SoT_per90"]
            ]
            for col in offense_cols:
                weights[col] = st.slider(
                    current_mapping.get(col, col), 0.0, 10.0, 1.0, step=0.5
                )

        with st.sidebar.expander("Distribution & Possession", expanded=False):
            poss_cols = [
                c
                for c in feature_cols
                if c
                in [
                    "PrgP_per90",
                    "PrgC_per90",
                    "PrgR_per90",
                    "Touches_per90",
                    "Cmp%",
                    "Succ%",
                ]
            ]
            for col in poss_cols:
                weights[col] = st.slider(
                    current_mapping.get(col, col), 0.0, 10.0, 1.0, step=0.5
                )

        with st.sidebar.expander("Defense", expanded=False):
            def_cols = [
                c
                for c in feature_cols
                if c
                in [
                    "Tkl_per90",
                    "Int_per90",
                    "Blocks_per90",
                    "Clr_per90",
                    "Recov_per90",
                    "Won%",
                ]
            ]
            for col in def_cols:
                weights[col] = st.slider(
                    current_mapping.get(col, col), 0.0, 10.0, 1.0, step=0.5
                )
    else:
        with st.sidebar.expander("Shot Stopping", expanded=True):
            stop_cols = [
                c
                for c in feature_cols
                if c in ["Saves_per90", "SoTA_per90", "PSxG+/-_per90", "Save%", "CS%"]
            ]
            for col in stop_cols:
                weights[col] = st.slider(
                    current_mapping.get(col, col), 0.0, 10.0, 1.0, step=0.5
                )

        with st.sidebar.expander("Distribution", expanded=False):
            dist_cols = [
                c for c in feature_cols if c in ["Cmp_per90", "Att_per90", "Launch%"]
            ]
            for col in dist_cols:
                weights[col] = st.slider(
                    current_mapping.get(col, col), 0.0, 10.0, 1.0, step=0.5
                )

        with st.sidebar.expander("Sweeping & Crosses", expanded=False):
            sweep_cols = [
                c for c in feature_cols if c in ["Stp_per90", "#OPA_per90", "Stp%"]
            ]
            for col in sweep_cols:
                weights[col] = st.slider(
                    current_mapping.get(col, col), 0.0, 10.0, 1.0, step=0.5
                )

    missing_cols = [c for c in feature_cols if c not in weights]
    if missing_cols:
        with st.sidebar.expander("Other", expanded=False):
            for col in missing_cols:
                weights[col] = st.slider(
                    current_mapping.get(col, col), 0.0, 10.0, 1.0, step=0.5
                )

    results = run_topsis(
        df_players,
        feature_cols,
        scaler,
        min_age,
        max_age,
        selected_positions,
        selected_leagues,
        selected_squads,
        selected_nations,
        weights,
    )
    col_name = "Closeness to Ideal (Closer to 1 is Better)"
    cmap = "viridis"

elif app_mode == "Hidden Gems (Isolation Forest)":
    st.subheader("Identify Players with Unique Statistical Profiles")
    st.markdown(
        "This module uses an anomaly detection algorithm to find players whose playstyle significantly deviates from the norm. Lower scores indicate higher uniqueness."
    )

    results = run_isolation_forest(
        df_players,
        feature_cols,
        isolation_forest_model,
        min_age,
        max_age,
        selected_positions,
        selected_leagues,
        selected_squads,
        selected_nations,
    )
    col_name = "Anomaly Score (Lower is More Unique)"
    cmap = "magma"

if not results.empty:
    display_cols = ["Player", "Age", "Pos", "Comp", "Squad", "Score"]

    if "market_values" not in st.session_state:
        st.session_state.market_values = {}

    if "Market_Value" not in results.columns:
        results["Market_Value"] = "Click to Fetch"

    df_display = results[display_cols + ["Market_Value"]].copy()
    df_display["Age"] = df_display["Age"].round().astype(int)
    df_display.rename(columns={"Score": col_name, "Squad": "Team"}, inplace=True)
    df_display[col_name] = df_display[col_name].round(3)

    st.markdown("---")
    st.subheader("Results Table & Market Values")

    if app_mode == "Find Similar (k-NN)":
        st.info(
            "💡 **Score Explanation:** This score represents the Euclidean distance between players' statistical profiles. **0.0** means an identical profile. The closer to zero, the more similar the player."
        )
    elif app_mode == "Ideal Profile (TOPSIS)":
        st.info(
            "💡 **Score Explanation:** This score shows how close a player is to the theoretical 'ideal' player based on your weighted criteria. **1.0** is a perfect match. The closer to 1.0, the better."
        )
    elif app_mode == "Hidden Gems (Isolation Forest)":
        st.info(
            "💡 **Score Explanation:** This is an anomaly score. Negative values (e.g., -0.15) represent highly unusual, outlying statistical profiles. The lower the number, the more unique the player's style."
        )

    col_btn_all, col_select, col_btn_single = st.columns([2, 2, 2])

    with col_btn_all:
        fetch_all = st.button("💰 Fetch All Displayed", use_container_width=True)

    with col_select:
        player_to_fetch = st.selectbox(
            "Select player to fetch:",
            options=df_display["Player"].tolist(),
            label_visibility="collapsed",
        )

    with col_btn_single:
        fetch_single = st.button("🔍 Fetch Selected", use_container_width=True)

    if fetch_all:
        progress_bar = st.progress(0)
        status_text = st.empty()
        total_players = len(df_display)
        for i, player in enumerate(df_display["Player"]):
            if (
                player not in st.session_state.market_values
                or st.session_state.market_values[player] in ["Unknown", "Error"]
            ):
                status_text.text(f"Fetching data for {player}...")
                result = get_transfermarkt_value(player)
                if result["status"] == "success":
                    st.session_state.market_values[player] = result["value"]
                else:
                    st.session_state.market_values[player] = "Unable to Fetch"
            progress_bar.progress((i + 1) / total_players)
        status_text.text("Finished fetching market values!")

    if fetch_single and player_to_fetch:
        with st.spinner(f"Fetching data for {player_to_fetch}..."):
            result = get_transfermarkt_value(player_to_fetch)
            if result["status"] == "success":
                st.session_state.market_values[player_to_fetch] = result["value"]
            elif result["status"] == "warning":
                st.session_state.market_values[player_to_fetch] = "Not Found"
            else:
                st.session_state.market_values[player_to_fetch] = "Unable to Fetch"

    df_display["Market_Value"] = (
        df_display["Player"].map(st.session_state.market_values).fillna("Unknown")
    )

    st.dataframe(
        df_display.style.background_gradient(cmap=cmap, subset=[col_name]).format(
            {col_name: "{:.3f}"}
        ),
        width="stretch",
    )

    st.markdown("---")
    st.subheader("📊 Visual Profile Comparison")
    st.info(
        "💡 **How to read the charts:** The statistics are normalized on a scale from 0.0 to 1.0. A score of **1.0** means the player is the absolute best in the filtered database for that specific metric. A score of **0.0** means the lowest."
    )

    allowed_players = results["Player"].tolist() if "Player" in results.columns else []
    result_labels = [
        label
        for label, real_name in player_mapping.items()
        if real_name in allowed_players
    ]

    if result_labels:
        selected_plot_label = st.selectbox(
            "Select a player from the results to visualize:", options=result_labels
        )
        player_to_plot = player_mapping[selected_plot_label]
    else:
        st.warning("No players available to visualize.")
        st.stop()

    df_radar = build_radar_dataframe(df_players, feature_cols)
    ordered_features = get_ordered_features(feature_cols, player_type)
    ref_player_name = selected_player if app_mode == "Find Similar (k-NN)" else None
    render_profile_charts(
        player_to_plot,
        df_radar,
        df_players,
        ordered_features,
        current_mapping,
        ref_player_name=ref_player_name,
    )

else:
    st.warning("No players match the specified criteria. Try adjusting your filters.")
