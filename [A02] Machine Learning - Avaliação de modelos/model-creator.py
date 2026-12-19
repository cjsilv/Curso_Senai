#ETAPA 1: Importar modulos necesarios
import pandas as pd
import joblib as jb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

#Etapa 2: Ler o arquivo CSV
try:
    print("Lendo o arquivo CSV...")
    df = pd.read_csv("churn_data.csv")
    print(f"Sucesso. O arquivo CSV foi lido com sucesso. Número de linhas: {len(df)}")
except FileNotFoundError:
    print("Erro: O arquivo CSV não foi encontrado. Verifique o nome ou caminho do arquivo.")
    exit()

#Etapa 3: Pré-processamento dos dados
#3.1 Separar as perguntas e respostas
X = df.drop("cancelou", axis=1)  # Perguntas
y = df["cancelou"]  # Respostas

#3.2 Dividir os dados em conjuntos de treino e teste
X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
#random_state=42 quantidade de vezes que os dados são embaralhados
#stratify=y mantém a proporção das classes no conjunto de treino e teste

print(f"Conjunto de treino: {len(X_train)} linhas, Conjunto de teste: {len(X_test)} linhas")

#Etapa 4: Treinamento do modelo
#4.1 Criar o pipeline de pré-processamento e modelo
print("Criando o pipeline do modelo...")
modelo_churn = Pipeline([
    ("padronizador", StandardScaler()),
    ("classificador", RandomForestClassifier(
        n_estimators=300,
        min_samples_split=3,
        random_state=42,
        n_jobs=-1))
])
print("Pipeline criado com sucesso!")

#4.2 Treinar o modelo
print("Treinando o modelo...")
modelo_churn.fit(X_train, y_train)
print("Modelo treinado com sucesso!")

#4.3 Avaliar o modelo
print("Avaliando o modelo...")
previsoes = modelo_churn.predict(X_test)
probabilidades = modelo_churn.predict_proba(X_test)[:, 1]
print("Avaliação completa!")

#Etapa 5: Deploy do modelo
#5.1 Salvar o modelo treinado em um arquivo
print("Salvando o modelo treinado em 'modelo_churn_v1.pkl'...")
jb.dump(modelo_churn, "modelo_churn_v1.pkl")
print("Modelo salvo com sucesso!")
