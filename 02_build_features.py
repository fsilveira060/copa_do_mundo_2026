# %% Libs
import pandas as pd
import polars as pl
from pathlib import Path

# %% Variables
PROCESSED = Path("data/processed")

# Full metrics: editions, matches, score, away_score, balance, wins, losses
TOURNAMENTS_FULL = [
    ("FIFA World Cup",               "wc"),
    ("FIFA World Cup qualification", "wcq"),
]

# Basic metrics: editions and matches only
TOURNAMENTS_BASIC = [
    ("Copa América",                             "ca"),
    ("Copa América qualification",               "caq"),
    ("African Cup of Nations",                   "afcon"),
    ("African Cup of Nations qualification",     "afconq"),
    ("AFC Asian Cup",                            "afc"),
    ("AFC Asian Cup qualification",              "afcq"),
    ("CECAFA Cup",                               "cecafa"),
    ("CONCACAF Championship",                    "cc"),
    ("CONCACAF Championship qualification",      "ccq"),
    ("CONCACAF Nations League",                  "cnl"),
    ("CONCACAF Nations League qualification",    "cnlq"),
    ("Oceania Nations Cup",                      "onc"),
    ("Oceania Nations Cup qualification",        "oncq"),
    ("Gold Cup",                                 "gc"),
    ("Gold Cup qualification",                   "gcq"),
    ("Pan American Championship",                "pac"),
    ("UEFA Euro",                                "euro"),
    ("UEFA Euro qualification",                  "euroq"),
    ("UEFA Nations League",                      "uefanl"),
]

# Head-to-head: matches, balance, wins per tournament type
TOURNAMENTS_H2H = [
    ("Friendly",                     "friendly"),
    ("FIFA World Cup",               "wc"),
    ("FIFA World Cup qualification", "wcq"),
]

# %% Functions

def _cumulative_prior(df: pl.DataFrame, group_cols: list[str]) -> pl.DataFrame:
    """
    Computes exclusive cumulative sum per group sorted by dt_match.
    Subtracts current-day value so each row reflects history BEFORE that date.
    """
    value_cols = [c for c in df.columns if c not in group_cols + ["dt_match"]]
    df = df.sort(group_cols + ["dt_match"])
    exprs = [
        (pl.col(c).cum_sum().over(group_cols) - pl.col(c)).alias(c)
        for c in value_cols
    ]
    return df.with_columns(exprs)


def build_agg_life(df: pl.DataFrame) -> pl.DataFrame:
    """Cumulative tournament features per (team, date), prior to each match."""
    anchor = df.select(["team_current_name", "dt_match"]).unique()
    result = anchor

    for tournament, p in TOURNAMENTS_FULL:
        sub = df.filter(pl.col("tournament") == tournament)
        if sub.is_empty():
            continue

        daily = (sub
            .group_by(["team_current_name", "dt_match"])
            .agg([
                pl.col("year_tournament").n_unique().alias("editions"),
                pl.col("match_id").n_unique().alias("matches"),
                pl.col("score").sum().alias("score"),
                pl.col("away_score").sum().alias("away_score"),
                (pl.col("score") - pl.col("away_score")).sum().alias("balance"),
                (pl.col("score") > pl.col("away_score")).cast(pl.Int32).sum().alias("wins"),
                (pl.col("score") < pl.col("away_score")).cast(pl.Int32).sum().alias("losses"),
            ])
        )
        daily = _cumulative_prior(daily, ["team_current_name"])
        daily = daily.rename({
            "editions":   f"{p}_editions",
            "matches":    f"{p}_matches",
            "score":      f"{p}_score",
            "away_score": f"{p}_away_score",
            "balance":    f"{p}_balance",
            "wins":       f"{p}_wins",
            "losses":     f"{p}_losses",
        })
        result = result.join(daily, on=["team_current_name", "dt_match"], how="left")

    for tournament, p in TOURNAMENTS_BASIC:
        sub = df.filter(pl.col("tournament") == tournament)
        if sub.is_empty():
            continue

        daily = (sub
            .group_by(["team_current_name", "dt_match"])
            .agg([
                pl.col("year_tournament").n_unique().alias("editions"),
                pl.col("match_id").n_unique().alias("matches"),
            ])
        )
        daily = _cumulative_prior(daily, ["team_current_name"])
        daily = daily.rename({
            "editions": f"{p}_editions",
            "matches":  f"{p}_matches",
        })
        result = result.join(daily, on=["team_current_name", "dt_match"], how="left")

    return result.fill_null(0)


def build_away_features(df: pl.DataFrame) -> pl.DataFrame:
    """Cumulative head-to-head features per (team, opponent, date), prior to each match."""
    anchor = df.select(["team_current_name", "away_team_current_name", "dt_match"]).unique()
    result = anchor

    for tournament, p in TOURNAMENTS_H2H:
        sub = df.filter(pl.col("tournament") == tournament)
        if sub.is_empty():
            continue

        daily = (sub
            .group_by(["team_current_name", "away_team_current_name", "dt_match"])
            .agg([
                pl.col("match_id").n_unique().alias("matches"),
                (pl.col("score") - pl.col("away_score")).sum().alias("balance"),
                (pl.col("score") > pl.col("away_score")).cast(pl.Int32).sum().alias("wins"),
            ])
        )
        daily = _cumulative_prior(daily, ["team_current_name", "away_team_current_name"])
        daily = daily.rename({
            "matches": f"{p}_h2h_matches",
            "balance": f"{p}_h2h_balance",
            "wins":    f"{p}_h2h_wins",
        })
        result = result.join(
            daily,
            on=["team_current_name", "away_team_current_name", "dt_match"],
            how="left",
        )

    return result.fill_null(0)


def build_abt(
    df_matches: pl.DataFrame,
    df_agg: pl.DataFrame,
    df_away: pl.DataFrame,
) -> pl.DataFrame:
    """Join match data with all features to produce the Analytical Base Table."""
    return (
        df_matches
        .filter(
            (pl.col("dt_match") >= pl.lit("2000-01-01").str.to_date()) &
            (pl.col("tournament") != "Friendly")
        )
        .with_columns(
            (pl.col("score") > pl.col("away_score")).cast(pl.Int32).alias("winner")
        )
        .join(df_agg,  on=["team_current_name", "dt_match"], how="left")
        .join(df_away, on=["team_current_name", "away_team_current_name", "dt_match"], how="left")
        .fill_null(0)
    )

# %% Main
if __name__ == "__main__":
    print("Loading tb_team_matches...")
    df = pl.read_csv(PROCESSED / "tb_team_matches.csv", try_parse_dates=True)

    print("Building aggregate life features...")
    df_agg = build_agg_life(df)
    df_agg.write_csv(PROCESSED / "tb_agg_life.csv")
    print(f"  tb_agg_life: {len(df_agg):,} rows")

    print("Building head-to-head features...")
    df_away = build_away_features(df)
    df_away.write_csv(PROCESSED / "tb_away.csv")
    print(f"  tb_away: {len(df_away):,} rows")

    print("Building ABT...")
    df_abt = build_abt(df, df_agg, df_away)
    df_abt.write_csv(PROCESSED / "tb_abt_winner.csv")
    print(f"  tb_abt_winner: {len(df_abt):,} rows")

    # %% Export snapshots for prediction
    df_team_features = (
        df_agg.sort("dt_match", descending=True)
              .unique(subset=["team_current_name"], keep="first")
    )
    df_team_features.write_csv(PROCESSED / "tb_team_features.csv")

    df_away_features = (
        df_away.sort("dt_match", descending=True)
               .unique(subset=["team_current_name", "away_team_current_name"], keep="first")
    )
    df_away_features.write_csv(PROCESSED / "tb_team_away_features.csv")

    print("Done.")

# %%
