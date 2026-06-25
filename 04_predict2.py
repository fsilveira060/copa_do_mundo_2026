# O Predict usando Monte Carlo para simular a Copa do Mundo 2026.
# %% Libs
import random
import itertools
import joblib
import pandas as pd

from collections import defaultdict
from pathlib import Path
from rich.progress import track

# %% Variables
PROCESSED    = Path("data/processed")
MODELS       = Path("models")
N_SIMS       = 10_000
RANDOM_SEED  = 42

# %% Load model and data
model      = joblib.load(MODELS / "model.pkl")
df_team_fs = pd.read_csv(PROCESSED / "tb_team_features.csv")
df_away_fs = pd.read_csv(PROCESSED / "tb_team_away_features.csv")

df_fixtures = pd.read_csv(PROCESSED.parent / "wc_2026_fixtures.csv")
df_fixtures[["team1", "team2"]] = df_fixtures[["team1", "team2"]].replace({
    "Czechia":  "Czech Republic",
    "Türkiye":  "Turkey",
    "USA":      "United States",
})

# %% Functions

def get_win_prob(team_a: str, team_b: str) -> float:
    """P(team_a vence team_b) segundo o modelo."""
    row = (
        pd.DataFrame([{
            "team_current_name":      team_a,
            "away_team_current_name": team_b,
            "tournament":             "FIFA World Cup",
        }])
        .merge(df_team_fs, on="team_current_name", how="left")
        .merge(df_away_fs, on=["team_current_name", "away_team_current_name"], how="left")
        .fillna(0)
    )
    return model.predict_proba(row[model.feature_names_in_])[0, 1]


def build_prob_cache(teams: list[str]) -> dict:
    """Pré-calcula P(A vence B) para todos os pares de times."""
    cache = {}
    for a, b in itertools.permutations(teams, 2):
        cache[(a, b)] = get_win_prob(a, b)
    return cache


def simulate_match(prob_a: float, prob_b: float, knockout: bool = False) -> int:
    """
    Sorteia o resultado de uma partida.
    Retorna: 1 = A vence | 0 = empate | -1 = B vence
    Em mata-mata não há empate: o mais provável vence (pênaltis implícito).
    """
    if knockout:
        return 1 if random.random() < prob_a / (prob_a + prob_b) else -1

    # Fase de grupos: empate é possível quando prob_a + prob_b < 1
    p_draw = max(0.0, 1.0 - prob_a - prob_b)
    r = random.random()
    if r < prob_a:
        return 1
    elif r < prob_a + p_draw:
        return 0
    else:
        return -1


def simulate_group(matches: list[tuple], cache: dict) -> dict[str, int]:
    """Simula um grupo e retorna {time: pontos}."""
    points: dict[str, int] = defaultdict(int)

    for a, b in matches:
        result = simulate_match(cache[(a, b)], cache[(b, a)], knockout=False)
        if result == 1:
            points[a] += 3
        elif result == 0:
            points[a] += 1
            points[b] += 1
        else:
            points[b] += 3

    # garante que todos os times aparecem no dicionário
    for a, b in matches:
        points.setdefault(a, 0)
        points.setdefault(b, 0)

    return dict(points)


def classify_groups(groups: dict, cache: dict) -> list[str]:
    """
    Simula todos os grupos e retorna os 32 classificados.
    Critério de desempate simplificado: aleatoriedade (representa incerteza real).
    """
    classified   = []
    third_place  = []

    for _, matches in groups.items():
        teams  = list({t for m in matches for t in m})
        points = simulate_group(matches, cache)

        # ordena por pontos; desempate aleatório
        ranked = sorted(teams, key=lambda t: (points[t], random.random()), reverse=True)

        classified.append(ranked[0])   # 1º lugar
        classified.append(ranked[1])   # 2º lugar
        third_place.append((ranked[2], points[ranked[2]]))

    # 8 melhores terceiros colocados (por pontos; desempate aleatório)
    best_thirds = sorted(third_place, key=lambda x: (x[1], random.random()), reverse=True)
    classified += [t for t, _ in best_thirds[:8]]

    return classified   # 32 times


def simulate_knockout(teams_32: list[str], cache: dict) -> str:
    """
    Simula o mata-mata com bracket aleatório.
    Retorna o nome do campeão.
    """
    bracket = teams_32[:]
    random.shuffle(bracket)   # chaveamento aleatório entre os 32

    while len(bracket) > 1:
        next_round = []
        for i in range(0, len(bracket), 2):
            a, b   = bracket[i], bracket[i + 1]
            result = simulate_match(cache[(a, b)], cache[(b, a)], knockout=True)
            next_round.append(a if result == 1 else b)
        bracket = next_round

    return bracket[0]


def run_tournament(groups: dict, cache: dict) -> str:
    """Executa uma simulação completa do torneio e retorna o campeão."""
    teams_32 = classify_groups(groups, cache)
    return simulate_knockout(teams_32, cache)

# %% Build groups from fixtures
groups: dict[str, list[tuple]] = defaultdict(list)

df_group_stage = df_fixtures[df_fixtures["stage"] == "Group Stage"]
for _, row in df_group_stage.iterrows():
    groups[row["group"]].append((row["team1"], row["team2"]))

# %% Pre-compute pairwise probabilities
all_teams = list({t for matches in groups.values() for m in matches for t in m})
print(f"Calculando probabilidades para {len(all_teams)} seleções ({len(all_teams)**2 - len(all_teams)} pares)...")
prob_cache = build_prob_cache(all_teams)

# %% Monte Carlo — simular N_SIMS torneios
random.seed(RANDOM_SEED)
champion_count: dict[str, int] = defaultdict(int)

for _ in track(range(N_SIMS), description=f"Simulando {N_SIMS:,} torneios..."):
    champion = run_tournament(dict(groups), prob_cache)
    champion_count[champion] += 1

# %% Ranking
ranking = (
    pd.DataFrame([
        {"equipe": team, "prob_campea": count / N_SIMS}
        for team, count in champion_count.items()
    ])
    .sort_values("prob_campea", ascending=False)
    .reset_index(drop=True)
)

ranking.index     += 1
ranking.index.name = "rank"
ranking["prob_campea"] = ranking["prob_campea"].map("{:.2%}".format)

print(f"\n=== Probabilidade de Ser Campeã — Copa 2026 ({N_SIMS:,} simulações) ===")
print(ranking.to_string())

# %% Export
ranking.to_markdown("ranking_copa_montecarlo.md")
print("\nRanking salvo → ranking_copa_montecarlo.md")

# %%
