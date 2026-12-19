"""
Previsao de churn v2 - modelos de maior acuracia (Aula02_Machine_learning)

Melhorias sobre o churn_modelo.py:
  1. Compara 5 familias de modelo, incluindo o gradient boosting (XGBoost,
     LightGBM, CatBoost), que domina dados tabulares.
  2. Optuna: busca automatica dos hiperparametros (os "ajustes" de cada modelo)
     para as 2 familias mais promissoras.
  3. Ponto de corte ajustado: em vez do 0.5 fixo, escolhe o limiar que maximiza
     o F1 usando validacao cruzada no treino (sem espiar o teste).

Treino: 2400 clientes | Teste: 600 clientes (mesma divisao do v1, seed 42)
Como rodar:  python churn_modelo_v2.py
"""

from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from xgboost import XGBClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)

ARQUIVO = Path(__file__).with_name("churn_data.csv")
ALVO = "cancelou"
SEMENTE = 42
N_TENTATIVAS = 30  # combinacoes testadas por familia; mais = mais acuracia, mais tempo

dados = pd.read_csv(ARQUIVO)
colunas_x = [c for c in dados.columns if c != ALVO]
X, y = dados[colunas_x], dados[ALVO]

X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=600, random_state=SEMENTE, stratify=y
)
print(f"Treino: {len(X_treino)} | Teste: {len(X_teste)} | Cancelam: {y_treino.mean():.1%}\n")

cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)


def montar(nome, p):
    """Cria o modelo da familia `nome` com os parametros p."""
    if nome == "Regressao Logistica":
        return LogisticRegression(max_iter=5000, **p)
    if nome == "Random Forest":
        return RandomForestClassifier(random_state=SEMENTE, n_jobs=-1, **p)
    if nome == "XGBoost":
        return XGBClassifier(
            tree_method="hist", eval_metric="logloss", random_state=SEMENTE, n_jobs=-1, **p
        )
    if nome == "LightGBM":
        return LGBMClassifier(verbose=-1, random_state=SEMENTE, n_jobs=-1, **p)
    return CatBoostClassifier(
        verbose=0, allow_writing_files=False, random_seed=SEMENTE, thread_count=-1, **p
    )


PADROES = {
    "Regressao Logistica": dict(alpha=1.0),
    "Random Forest": dict(n_estimators=300),
    "XGBoost": dict(n_estimators=300, learning_rate=0.05),
    "LightGBM": dict(n_estimators=300, learning_rate=0.05),
    "CatBoost": dict(iterations=300, learning_rate=0.05),
}


def espaco(trial, nome):
    """Faixa de valores que o Optuna pode testar em cada modelo."""
    if nome == "Regressao Logistica":
        return dict(
            alpha=trial.suggest_float("alpha", 1e-4, 100, log=True),
            l1_ratio=trial.suggest_categorical("l1_ratio", [0.0, 0.5, 1.0]),
        )
    if nome == "Random Forest":
        return dict(
            n_estimators=trial.suggest_int("n_estimators", 200, 800),
            max_depth=trial.suggest_int("max_depth", 4, 20),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
            max_features=trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        )
    comum = dict(
        n_estimators=trial.suggest_int("n_estimators", 200, 900),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        max_depth=trial.suggest_int("max_depth", 3, 8),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
    )
    if nome == "XGBoost":
        return comum
    if nome == "LightGBM":
        comum["min_child_samples"] = trial.suggest_int("min_child_samples", 5, 50)
        return comum
    # CatBoost usa outros nomes e nao aceita subsample sem bootstrap_type
    return dict(
        iterations=trial.suggest_int("iterations", 200, 900),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        depth=trial.suggest_int("depth", 3, 8),
        l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1e-3, 10, log=True),
        rsm=trial.suggest_float("rsm", 0.6, 1.0),
        bootstrap_type="Bernoulli",
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
    )


# 1. Comparacao inicial por validacao cruzada no treino
print("AUC em validacao cruzada (5 dobras no treino):")
auc_cv = {
    nome: cross_val_score(
        montar(nome, p), X_treino, y_treino, cv=cv5, scoring="roc_auc", n_jobs=-1
    ).mean()
    for nome, p in PADROES.items()
}
for nome, valor in sorted(auc_cv.items(), key=lambda kv: -kv[1]):
    print(f"{nome:>20}: {valor:.3f}")

top2 = sorted(auc_cv, key=auc_cv.get, reverse=True)[:2]
print(f"\nOtimizando com Optuna ({N_TENTATIVAS} tentativas cada): {', '.join(top2)}\n")

# 2. Busca de hiperparametros
ajustados = {}
for nome in top2:
    estudo = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEMENTE)
    )
    estudo.optimize(
        lambda t: cross_val_score(
            montar(nome, espaco(t, nome)), X_treino, y_treino, cv=cv5, scoring="roc_auc", n_jobs=-1
        ).mean(),
        n_trials=N_TENTATIVAS,
    )
    ajustados[f"{nome} + Optuna"] = montar(
        nome, espaco(optuna.trial.FixedTrial(estudo.best_params), nome)
    )
    print(f"{nome}: AUC {estudo.best_value:.3f}")

# 3. Avaliacao final nos 600 clientes de teste
linhas = []
for nome, params in PADROES.items():
    linhas.append((nome, montar(nome, params)))
linhas += list(ajustados.items())

resultados = []
melhor_modelo, melhor_auc = None, -1
for nome, modelo in linhas:
    modelo.fit(X_treino, y_treino)
    prob = modelo.predict_proba(X_teste)[:, 1]

    # Limiar escolhido no treino (probabilidades fora da amostra), nunca no teste.
    prob_treino = cross_val_predict(modelo, X_treino, y_treino, cv=cv5, method="predict_proba")[
        :, 1
    ]
    corte = max(np.arange(0.2, 0.8, 0.01), key=lambda t: f1_score(y_treino, prob_treino >= t))

    resultados.append(
        {
            "modelo": nome,
            "auc": roc_auc_score(y_teste, prob),
            "acuracia": accuracy_score(y_teste, prob >= corte),
            "precisao": precision_score(y_teste, prob >= corte),
            "recall": recall_score(y_teste, prob >= corte),
            "f1": f1_score(y_teste, prob >= corte),
            "limiar": round(corte, 2),
        }
    )
    if resultados[-1]["auc"] > melhor_auc:
        melhor_modelo, melhor_auc = modelo, resultados[-1]["auc"]

tabela = pd.DataFrame(resultados).set_index("modelo").sort_values("auc", ascending=False)
print("\nResultado nos 600 clientes de teste:")
print(tabela.round(3).to_string())
print(f"\nVencedor: {tabela.index[0]} (AUC {melhor_auc:.3f})")

if hasattr(melhor_modelo, "feature_importances_"):
    pesos = pd.Series(melhor_modelo.feature_importances_, index=colunas_x).sort_values(
        ascending=False
    )
    print("\nVariaveis mais importantes:")
    for var, valor in pesos.items():
        print(f"{var:>18}: {valor:.3f}")
