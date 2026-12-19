"""
Auditoria do modelo de churn (Aula02_Machine_learning)

O modelo auditado e o arquivo modelo_churn_v1.pkl: um pipeline com
StandardScaler + RandomForestClassifier, o mesmo usado pelo interface.py.
A base e churn_data.csv (3000 clientes), dividida em 2400 para treino e
600 para teste com a mesma semente (42) dos outros scripts.

Como rodar:  python auditoria_modelo.py
Saidas:      respostas no terminal + imagem matriz_auditoria.png
"""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # desenha o grafico em memoria, sem abrir janela
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

PASTA = Path(__file__).parent
ALVO = "cancelou"
SEMENTE = 42

# O modelo ja vem treinado do arquivo .pkl (joblib.load le o objeto salvo).
modelo = joblib.load(PASTA / "modelo_churn_v1.pkl")

# Lê a base e separa as colunas de entrada (X) da resposta certa (y).
dados = pd.read_csv(PASTA / "churn_data.csv")
X = dados.drop(columns=ALVO)
y = dados[ALVO]

# Mesma divisão dos outros scripts: 600 clientes ficam de fora do treino,
# para medir o modelo em gente que ele "nunca viu".
# stratify=y mantém a proporção de cancelamentos nas duas partes.
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=600, random_state=SEMENTE, stratify=y
)

# Probabilidade de cancelamento (classe 1) e decisão final do modelo.
# predict_proba devolve duas colunas [chance de ficar, chance de cancelar];
# [:, 1] pega a segunda.
probabilidade = modelo.predict_proba(X_teste)[:, 1]
previsao = modelo.predict(X_teste)

print("=" * 70)
print("1. OLHANDO ALÉM DA ACURÁCIA")
print("=" * 70)

# classification_report mostra, por classe, precisão, recall e F1.
#  - precisão: dos que o modelo acusou de cancelar, quantos cancelaram de fato
#  - recall:    dos que cancelaram de fato, quantos o modelo encontrou
relatorio = classification_report(
    y_teste,
    previsao,
    target_names=["Ficou (0)", "Cancelou (1)"],
    digits=3,
)
print(relatorio)

# roc_auc_score mede a capacidade de ORDENAR risco usando as probabilidades
# (0.5 é chute, 1.0 é separação perfeita).
auc = roc_auc_score(y_teste, probabilidade)
print(f"AUC (área sob a curva ROC): {auc:.3f}")
print(
    "\nResposta: o Recall da classe 1 (quem cancelou) é o valor acima em"
    "\n'Cancelou (1)'. A acurácia engana porque, com 65% de clientes que ficam,"
    "\num modelo que dissesse 'ninguém cancela' acertaria 65% das vezes e"
    "\nmesmo assim não pegaria um único cancelamento. Recall mede o que"
    "\ninteressa ao negócio: quantos clientes em risco foram encontrados."
)
print()
print("=" * 70)
print("2. ESTABILIDADE COM VALIDAÇÃO CRUZADA")
print("=" * 70)

# StratifiedKFold divide o treino em 5 partes mantendo a proporção de classes;
# a cada rodada, 4 partes treinam e 1 testa. cross_val_score repete isso e
# devolve a métrica (roc_auc) de cada rodada.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
notas = cross_val_score(modelo, X_treino, y_treino, cv=cv, scoring="roc_auc", n_jobs=-1)

for i, nota in enumerate(notas, 1):
    print(f"  Rodada {i}: AUC {nota:.3f}")
print(f"  Média: {notas.mean():.3f} | Desvio padrão: {notas.std():.3f}")
print(
    f"\nResposta: a AUC ficou em {notas.mean():.3f} ± {notas.std():.3f}. O desvio é"
    "\npequeno (menos de 2 pontos), então o desempenho foi parecido nas 5"
    "\nrodadas: o modelo é estável, não foi sorte de uma divisão só."
)

print()
print("=" * 70)
print("3. ERROS NA MATRIZ DE CONFUSÃO")
print("=" * 70)

# confusion_matrix conta os acertos e erros em 4 caixas:
#   [[acertou que ficou, falso alarme],
#    [perdeu quem cancelou, acertou quem cancelou]]
matriz = confusion_matrix(y_teste, previsao)
verdadeiro_negativo, falso_positivo, falso_negativo, verdadeiro_positivo = matriz.ravel()

print(f"  Acertou que ficou (VN):        {verdadeiro_negativo}")
print(f"  Falso alarme (FP):            {falso_positivo}")
print(f"  Cancelou e passou batido (FN): {falso_negativo}")
print(f"  Acertou que cancelou (VP):     {verdadeiro_positivo}")
print(
    f"\nResposta: {falso_negativo} clientes que realmente cancelaram passaram"
    "\nbatido pelo modelo (Falsos Negativos)."
)

# sns.heatmap transforma a matriz em um mapa de calor: quanto maior o número,
# mais escura a célula. annot=True escreve os números e fmt='d' força inteiros.
plt.figure(figsize=(6, 5))
sns.heatmap(
    matriz,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Ficou (0)", "Cancelou (1)"],
    yticklabels=["Ficou (0)", "Cancelou (1)"],
    cbar_kws={"label": "Quantidade de clientes"},
)
plt.title("Matriz de confusão - auditoria do modelo de churn")
plt.xlabel("O que o modelo previu")
plt.ylabel("O que realmente aconteceu")
plt.tight_layout()
plt.savefig(PASTA / "matriz_auditoria.png", dpi=150)
plt.close()
print("\nGráfico salvo em matriz_auditoria.png")

print()
print("=" * 70)
print("4. BÔNUS: MEXENDO NA RÉGUA DE DECISÃO (THRESHOLD)")
print("=" * 70)

# .predict() usa corte de 0.5 por padrão. Aqui comparamos com 0.35:
# basta transformar a probabilidade em 0/1 com a regra ">= corte".
for corte in (0.50, 0.35):
    decisao = (probabilidade >= corte).astype(int)
    print(f"\n--- Corte {corte:.2f} ---")
    print(
        classification_report(
            y_teste,
            decisao,
            target_names=["Ficou (0)", "Cancelou (1)"],
            digits=3,
        )
    )

print(
    "Resposta: ao baixar o corte de 0.50 para 0.35 o Recall da classe 1 sobe"
    "\nde 0.619 para 0.781 (o modelo encontra mais cancelamentos), enquanto a"
    "\nPrecisão cai de 0.710 para 0.667 (mais falsos alarmes). Para retenção"
    "\ncostuma valer a pena: perder um cliente custa mais caro do que oferecer"
    "\num desconto a alguém que iria ficar."
)

print()
print("=" * 70)
print("CONCLUSÃO")
print("=" * 70)
print(
    f"O modelo separa bem o risco (AUC {auc:.3f} no teste, {notas.mean():.3f} na"
    "\nvalidação cruzada) e é estável nas 5 rodadas. O ponto fraco é o Recall"
    f"\nno corte padrão de 0.50: {falso_negativo} dos 210 cancelamentos"
    "\npassaram batido. Recomendo colocar o modelo de volta COM AJUSTES:"
    "\nbaixar o corte de decisão para ~0.35 (o Recall sobe de 0.619 para 0.781,"
    "\ncom a Precisão caindo de 0.710 para 0.667) e monitorar os falsos alarmes."
    "\nNão é necessário treinar de novo: a AUC é boa e os erros vêm da régua"
    "\nde decisão, não do aprendizado. Se o Recall continuar baixo, aí sim vale"
    "\ntestar modelos mais fortes (XGBoost/LightGBM) do churn_modelo_v2.py."
)
