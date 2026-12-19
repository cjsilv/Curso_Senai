"""
Previsao de churn (perda de cliente) - Aula02_Machine_learning

Base: churn_data.csv (3000 clientes)
Treino: 2400 clientes | Teste: 600 clientes

Colunas: tempo_contrato, valor_mensal, reclamacoes, cancelou (alvo),
         nota_satisfacao, chamados_suporte

Como rodar:  python churn_modelo.py
"""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

ARQUIVO = Path(__file__).with_name("churn_data.csv")
ALVO = "cancelou"

# 1. Ler a base
dados = pd.read_csv(ARQUIVO)
colunas_x = [c for c in dados.columns if c != ALVO]
X = dados[colunas_x]
y = dados[ALVO]

# 2. Separar 2400 para aprender e 600 para testar (20% do total)
#    stratify mantem a mesma proporcao de quem cancela nas duas partes.
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=600, random_state=42, stratify=y
)
print(f"Treino: {len(X_treino)} clientes | Teste: {len(X_teste)} clientes")
print(f"Cancelamento no treino: {y_treino.mean():.1%} | no teste: {y_teste.mean():.1%}\n")

# 3. Dois modelos para comparar: um simples e um baseado em arvores
modelos = {
    "Regressao Logistica": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
}

resultados = {}
for nome, modelo in modelos.items():
    modelo.fit(X_treino, y_treino)
    previsao = modelo.predict(X_teste)  # 1 = vai cancelar, 0 = fica
    prob = modelo.predict_proba(X_teste)[:, 1]  # chance estimada de cancelar

    resultados[nome] = {
        "acuracia": accuracy_score(y_teste, previsao),
        "precisao": precision_score(y_teste, previsao),
        "recall": recall_score(y_teste, previsao),
        "f1": f1_score(y_teste, previsao),
        "auc": roc_auc_score(y_teste, prob),
    }

    print(f"=== {nome} ===")
    for metrica, valor in resultados[nome].items():
        print(f"{metrica:>10}: {valor:.3f}")
    # Linhas = valor real, colunas = valor previsto
    print("Matriz de confusao [[fica_ok, falso_alarme], [perdido, acertou_perda]]:")
    print(confusion_matrix(y_teste, previsao))
    print()

# 4. Escolher o melhor pelo AUC (capacidade de ordenar risco, de 0.5 a 1.0)
melhor = max(resultados, key=lambda n: resultados[n]["auc"])
print(f"Melhor modelo: {melhor} (AUC {resultados[melhor]['auc']:.3f})\n")

# 5. Mostrar o que mais pesa no risco de cancelar
modelo_final = modelos[melhor]
if melhor == "Regressao Logistica":
    pesos = pd.Series(modelo_final.coef_[0], index=colunas_x).sort_values(key=abs, ascending=False)
    print("Fatores que mais pesam (positivo = aumenta o risco de cancelar):")
else:
    pesos = pd.Series(modelo_final.feature_importances_, index=colunas_x).sort_values(
        ascending=False
    )
    print("Importancia de cada variavel na decisao do modelo:")
for nome_var, valor in pesos.items():
    print(f"{nome_var:>18}: {valor:+.3f}")
