# %% Libs
import pandas as pd
from pathlib import Path

# %% Variables
RAW = Path("data")
PROCESSED = Path("data/processed")
PROCESSED.mkdir(parents=True, exist_ok=True)

# %% Load raw data
results      = pd.read_csv(RAW / "results.csv", parse_dates=["date"])
former_names = pd.read_csv(RAW / "former_names.csv")

# former_names.csv: 'former' = old name, 'current' = current name
name_map = former_names.set_index("former")["current"].to_dict()

# %% Build match perspectives
# Each physical match generates 2 rows: home perspective + away perspective
home = pd.DataFrame({
    "match_id":        results["date"].astype(str) + "-" + results["home_team"] + "-" + results["away_team"] + "-" + results["tournament"],
    "dt_match":        results["date"],
    "year_tournament": results["date"].dt.year.astype(str) + "-" + results["tournament"],
    "team":            results["home_team"],
    "score":           results["home_score"],
    "opp":             results["away_team"],
    "away_score":      results["away_score"],
    "tournament":      results["tournament"],
    "city":            results["city"],
    "country":         results["country"],
    "neutral":         results["neutral"],
})

away = pd.DataFrame({
    "match_id":        results["date"].astype(str) + "-" + results["home_team"] + "-" + results["away_team"] + "-" + results["tournament"],
    "dt_match":        results["date"],
    "year_tournament": results["date"].dt.year.astype(str) + "-" + results["tournament"],
    "team":            results["away_team"],
    "score":           results["away_score"],
    "opp":             results["home_team"],
    "away_score":      results["home_score"],
    "tournament":      results["tournament"],
    "city":            results["city"],
    "country":         results["country"],
    "neutral":         results["neutral"],
})

# %% Apply name mapping and export
df = pd.concat([home, away], ignore_index=True)
df["team_current_name"]      = df["team"].map(name_map).fillna(df["team"])
df["away_team_current_name"] = df["opp"].map(name_map).fillna(df["opp"])

cols = [
    "match_id", "dt_match", "year_tournament",
    "team_current_name", "away_team_current_name",
    "score", "away_score", "tournament", "city", "country", "neutral",
]
df[cols].to_csv(PROCESSED / "tb_team_matches.csv", index=False)
print(f"tb_team_matches: {len(df):,} rows → {PROCESSED / 'tb_team_matches.csv'}")

# %%
