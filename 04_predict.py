# Predict usando Round-robin para simular a Copa do Mundo 2026.
# %% Libs
import itertools
import joblib
import pandas as pd

from pathlib import Path

 # %% Variables
PROCESSED = Path("data/processed")
MODELS    = Path("models")

# %% Load model and data
model      = joblib.load(MODELS / "model.pkl")
df_team_fs = pd.read_csv(PROCESSED / "tb_team_features.csv")
df_away_fs = pd.read_csv(PROCESSED / "tb_team_away_features.csv")

df_matches = pd.read_csv("data/wc_2026_fixtures.csv")
df_matches[["team1", "team2"]] = df_matches[["team1", "team2"]].replace({
    "Czechia":  "Czech Republic",
    "Türkiye":  "Turkey",
    "USA":      "United States",
})

# %% Phase groups — build feature rows
fixtures = df_matches[["group", "team1", "team2"]].copy()
fixtures["match_id"] = fixtures.index

# Two rows per match (symmetric perspectives)
df_1 = fixtures.rename(columns={"team1": "team_current_name", "team2": "away_team_current_name"})
df_2 = fixtures.rename(columns={"team2": "team_current_name", "team1": "away_team_current_name"})

df_all = (
    pd.concat([df_1, df_2], ignore_index=True)
    .merge(df_team_fs, on="team_current_name", how="left")
    .merge(df_away_fs, on=["team_current_name", "away_team_current_name"], how="left")
)
df_all["tournament"] = "FIFA World Cup"
df_groups = df_all.dropna(subset=["group"]).copy()

# %% Phase groups — predict
X = df_groups[model.feature_names_in_].copy()
df_groups["prob_win"] = model.predict_proba(X)[:, 1]

# Winner of each fixture = perspective with higher prob_win
group_analytics = (
    df_groups
    .sort_values(["match_id", "prob_win"], ascending=[True, False])
    .drop_duplicates(subset=["match_id"], keep="first")
    .groupby(["group", "team_current_name"])
    .agg(wins=("match_id", "count"), prob_win=("prob_win", "mean"))
    .reset_index()
    .sort_values(["group", "wins"], ascending=[True, False])
)

# %% Qualify — 32 teams for knockout stage
# Top 2 per group (2+ wins) — direct qualification
qualified_direct = group_analytics[group_analytics["wins"] >= 2]

# Best 8 third-placed teams (1 win), ordered by avg prob_win
qualified_best3 = (
    group_analytics[group_analytics["wins"] == 1]
    .sort_values("prob_win", ascending=False)
    .head(8)
)

df_knockout = (
    pd.concat([qualified_direct, qualified_best3], ignore_index=True)
    .sort_values(["group", "prob_win"], ascending=[True, False])
    .reset_index(drop=True)
)

teams = df_knockout["team_current_name"].unique().tolist()
print(f"{len(teams)} teams qualified for knockout stage.")

# %% Knockout — round-robin power ranking
combos = list(itertools.permutations(teams, 2))
df_combos = (
    pd.DataFrame(combos, columns=["team_current_name", "away_team_current_name"])
    .merge(df_team_fs, on="team_current_name", how="left")
    .merge(df_away_fs, on=["team_current_name", "away_team_current_name"], how="left")
)
df_combos["tournament"] = "FIFA World Cup"
df_combos["prob_win"]   = model.predict_proba(df_combos[model.feature_names_in_])[:, 1]

# Canonical match id to deduplicate symmetric pairs
df_combos["match_id"] = df_combos.apply(
    lambda r: "-".join(sorted([r["team_current_name"], r["away_team_current_name"]])),
    axis=1,
)

# %% Ranking
ranking = (
    df_combos
    .sort_values("prob_win", ascending=False)
    .drop_duplicates(subset=["match_id"], keep="first")
    .groupby("team_current_name")
    .agg(wins=("match_id", "count"), prob_win=("prob_win", "mean"))
    .reset_index()
    .sort_values(["wins", "prob_win"], ascending=False)
    .reset_index(drop=True)
)

ranking.index += 1
ranking.index.name = "rank"
ranking["aproveitamento"] = (ranking["wins"] / 31).map("{:.2%}".format)
ranking = ranking[["team_current_name", "aproveitamento"]].rename(columns={"team_current_name": "equipe"})

print("\n=== Ranking Copa do Mundo 2026 ===")
print(ranking.to_string())

# %% Export
ranking.to_markdown("ranking_copa.md")
print("\nRanking salvo → ranking_copa.md")

# %%
