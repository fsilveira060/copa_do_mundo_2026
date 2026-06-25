# Previsão do Campeão da Copa do Mundo FIFA 2026

Projeto de Ciência de Dados end-to-end para prever o campeão da Copa do Mundo 2026. Utiliza dados históricos de partidas internacionais desde 1872, engenharia de features temporal (sem vazamento de dados), Random Forest com validação temporal e simulação Monte Carlo com 10.000 torneios completos.

---

## Resultado — Monte Carlo (10.000 simulações)

| rank | equipe        | prob_campea |
|-----:|:--------------|------------:|
|    1 | France        | 7.20%       |
|    2 | Germany       | 7.10%       |
|    3 | Argentina     | 6.93%       |
|    4 | Brazil        | 6.53%       |
|    5 | Spain         | 6.00%       |
|    6 | England       | 6.00%       |
|    7 | Sweden        | 5.19%       |
|    8 | Belgium       | 4.86%       |
|    9 | Netherlands   | 4.80%       |
|   10 | Uruguay       | 4.71%       |

Ranking completo em [ranking_copa_montecarlo.md](ranking_copa_montecarlo.md).
Power ranking (round-robin) em [ranking_copa.md](ranking_copa.md).

---

## Estrutura do Projeto

```
3_copa_do_mundo_2026/
├── 01_ingest.py            # Ingesta e prepara tb_team_matches.csv
├── 02_build_features.py    # Engenharia de features com Polars (anti-leakage)
├── 03_train.py             # Treina Random Forest com split temporal
├── 04_predict.py           # Predição via round-robin (power ranking)
├── 04_predict2.py          # Predição via Monte Carlo (probabilidade de título)
├── requirements.txt
├── feature_importance.md   # Importância das features do modelo
├── ranking_copa.md         # Saída do 04_predict.py
├── ranking_copa_montecarlo.md  # Saída do 04_predict2.py
└── data/                   # Dados brutos (baixar do Kaggle — ver abaixo)
    └── processed/          # Gerado pelos scripts de ingestão e features
```

---

## Origem dos Dados

Dois datasets públicos do Kaggle (não incluídos no repositório):

1. **Partidas Internacionais (1872–hoje)**
   - [International Football Results from 1872 to 2017](https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017)
   - Arquivos utilizados: `results.csv`, `former_names.csv`

2. **Copa 2026**
   - [FIFA World Cup Complete Dataset (1930–2026)](https://www.kaggle.com/datasets/kulkarniparth09/fifa-world-cup-complete-dataset-19302026)
   - Arquivos utilizados: `wc_2026_fixtures.csv`, `wc_2026_teams.csv`

Coloque os arquivos em `data/` antes de executar os scripts.

---

## Pipeline

### 1. Ingestão — `01_ingest.py`

Lê `results.csv` e `former_names.csv`, aplica mapeamento de nomes históricos (ex: Tchecoslováquia → Czech Republic) e gera `tb_team_matches.csv` com perspectiva simétrica: cada partida gera **duas linhas**, uma para cada seleção como "time de interesse". Isso elimina viés de ordem e dobra o volume de treino.

### 2. Engenharia de Features — `02_build_features.py`

Usa **Polars** para calcular features cumulativas com **anti-leakage**: cada linha usa apenas o histórico de partidas *anteriores* àquela data (`cum_sum() - valor_do_dia`).

Features geradas por seleção:
- **Copa do Mundo e Eliminatórias** (`wc_`, `wcq_`): edições, partidas, gols, saldo, vitórias, derrotas
- **Competições continentais** (`ca_`, `euro_`, `afcon_`, `afc_`, `gc_`, `cnl_`, etc.): edições e partidas
- **Head-to-head** (`wc_h2h_`, `wcq_h2h_`, `friendly_h2h_`): partidas, saldo e vitórias no confronto direto

Exporta snapshots para predição: `tb_team_features.csv` e `tb_team_away_features.csv`.

### 3. Treinamento — `03_train.py`

- **Split temporal**: treino em partidas anteriores a 2022, teste em 2022+
- **Validação cruzada**: `TimeSeriesSplit(n_splits=4)` — respeita a ordem temporal
- **Pipeline scikit-learn**: `OneHotEncoder` (torneio) → `ArbitraryNumberImputer` (0 para ausentes) → `RandomForestClassifier`
- **Sem MeanEncoder**: o encoding por nome de seleção foi removido pois causava leakage de target
- **GridSearchCV** em `min_samples_leaf` para regularização
- Salva modelo em `models/model.pkl` via joblib

### 4a. Predição Round-Robin — `04_predict.py`

Simula a fase de grupos com os confrontos reais do CSV de fixtures, classifica 32 seleções para o mata-mata e gera um **power ranking** via round-robin completo (496 confrontos entre os 32 classificados). Métrica: aproveitamento (vitórias / 31).

### 4b. Predição Monte Carlo — `04_predict2.py`

Simula **10.000 torneios completos** para calcular a probabilidade de cada seleção ser campeã.

Cada simulação:
1. **Fase de grupos**: empate possível (`P(empate) = max(0, 1 - P(A) - P(B))`), desempate aleatório
2. **Mata-mata**: sem empate (penâltis implícito), bracket aleatório entre os 32 classificados

A probabilidade final de cada seleção ser campeã é `vitórias_como_campeã / 10.000`.

---

## Sobre a Versão Original

Este projeto é uma refatoração do repositório [TeoMeWhy/copa-2026](https://github.com/TeoMeWhy/copa-2026). As principais mudanças:

| Aspecto          | Original                  | Atual                          |
|:-----------------|:--------------------------|:-------------------------------|
| Feature store    | SQLite + loop SQL (9.648 iterações) | Polars vectorizado (1 passo) |
| Leakage          | MeanEncoder com leakage de target | Sem encoding por nome de seleção |
| Split            | Aleatório                 | Temporal (antes/depois 2022)   |
| Cross-validation | KFold padrão              | TimeSeriesSplit                |
| Persistência     | MLflow (IP local)         | joblib                         |
| Predição         | Round-robin               | Monte Carlo (10.000 simulações)|


---

## Como Executar

```bash
pip install -r requirements.txt

python 01_ingest.py
python 02_build_features.py
python 03_train.py
python 04_predict.py        # power ranking
python 04_predict2.py       # Monte Carlo
```
