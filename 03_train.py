# %% Libs
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn import ensemble, metrics, model_selection, pipeline
from feature_engine import encoding as fee, imputation as fei

# %% Variables
PROCESSED = Path("data/processed")
MODELS    = Path("models")
MODELS.mkdir(exist_ok=True)

cat_features = ["tournament"]

number_features = [
    # FIFA World Cup
    "wc_editions", "wc_matches", "wc_score", "wc_away_score",
    "wc_balance", "wc_wins", "wc_losses",
    # FIFA World Cup Qualification
    "wcq_editions", "wcq_matches", "wcq_score", "wcq_away_score",
    "wcq_balance", "wcq_wins", "wcq_losses",
    # Continental competitions (editions + matches)
    "ca_editions", "ca_matches", "caq_editions", "caq_matches",
    "afcon_editions", "afcon_matches", "afconq_editions", "afconq_matches",
    "afc_editions", "afc_matches", "afcq_editions", "afcq_matches",
    "cecafa_editions", "cecafa_matches",
    "cc_editions", "cc_matches", "ccq_editions", "ccq_matches",
    "cnl_editions", "cnl_matches", "cnlq_editions", "cnlq_matches",
    "onc_editions", "onc_matches", "oncq_editions", "oncq_matches",
    "gc_editions", "gc_matches", "gcq_editions", "gcq_matches",
    "pac_editions", "pac_matches",
    "euro_editions", "euro_matches", "euroq_editions", "euroq_matches",
    "uefanl_editions", "uefanl_matches",
    # Head-to-head
    "friendly_h2h_matches", "friendly_h2h_balance", "friendly_h2h_wins",
    "wc_h2h_matches", "wc_h2h_balance", "wc_h2h_wins",
    "wcq_h2h_matches", "wcq_h2h_balance", "wcq_h2h_wins",
]

# %% Load data
df = pd.read_csv(PROCESSED / "tb_abt_winner.csv", parse_dates=["dt_match"])

X = df[cat_features + number_features].copy()
y = df["winner"].copy()
X[number_features] = X[number_features].astype(float)

# %% Temporal split
# Matches before 2022 for training, from 2022 onwards for testing
mask_train = df["dt_match"] < "2022-01-01"
X_train, y_train = X[mask_train],  y[mask_train]
X_test,  y_test  = X[~mask_train], y[~mask_train]

print(f"Train: {len(X_train):,} rows  |  Test: {len(X_test):,} rows")
print(f"Train win rate: {y_train.mean():.3f}  |  Test win rate: {y_test.mean():.3f}")

# %% Pipeline
# No MeanEncoder — avoids target leakage via team name encoding
onehot  = fee.OneHotEncoder(variables=["tournament"])
imputer = fei.ArbitraryNumberImputer(variables=number_features, arbitrary_number=0)
clf     = ensemble.RandomForestClassifier(random_state=42, n_jobs=-1)

params_grid = {
    "n_estimators":     [500],
    "max_depth":        [None],
    "min_samples_leaf": [20, 30, 50],
    "max_features":     ["sqrt"],
    "criterion":        ["entropy"],
}

grid = model_selection.GridSearchCV(
    estimator=clf,
    param_grid=params_grid,
    cv=model_selection.TimeSeriesSplit(n_splits=4),
    scoring="roc_auc",
    verbose=2,
)

model = pipeline.Pipeline(steps=[
    ("onehot",  onehot),
    ("imputer", imputer),
    ("model",   grid),
])

# %% Train
model.fit(X_train, y_train)
print(f"Best params: {grid.best_params_}")

# %% Evaluate
y_proba_train = model.predict_proba(X_train)[:, 1]
y_proba_test  = model.predict_proba(X_test)[:, 1]

auc_train = metrics.roc_auc_score(y_train, y_proba_train)
auc_test  = metrics.roc_auc_score(y_test,  y_proba_test)
acc_train = metrics.accuracy_score(y_train, model.predict(X_train))
acc_test  = metrics.accuracy_score(y_test,  model.predict(X_test))

print(f"AUC  — train: {auc_train:.4f}  |  test: {auc_test:.4f}")
print(f"ACC  — train: {acc_train:.4f}  |  test: {acc_test:.4f}")

# %% ROC Curve
plt.figure(figsize=(7, 6), dpi=150)
fpr_tr, tpr_tr, _ = metrics.roc_curve(y_train, y_proba_train)
fpr_te, tpr_te, _ = metrics.roc_curve(y_test,  y_proba_test)
plt.plot(fpr_tr, tpr_tr, label=f"Train {auc_train:.4f}")
plt.plot(fpr_te, tpr_te, label=f"Test  {auc_test:.4f}")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid(True)
plt.savefig(MODELS / "roc_curve.png")
print("ROC curve saved.")

# %% Feature Importance
features = model[:-1].transform(X_train).columns.tolist()
fi = (
    pd.DataFrame(
        grid.best_estimator_.feature_importances_,
        index=features,
        columns=["importance"],
    )
    .sort_values("importance", ascending=False)
)
fi.to_markdown("feature_importance.md")
print("\nTop 10 features:")
print(fi.head(10).to_string())

# %% Export
pd.DataFrame([{
    "auc_train": auc_train, "auc_test": auc_test,
    "acc_train": acc_train, "acc_test": acc_test,
    **grid.best_params_,
}]).to_csv(MODELS / "metrics.csv", index=False)

joblib.dump(model, MODELS / "model.pkl")
print(f"Model saved → {MODELS / 'model.pkl'}")
