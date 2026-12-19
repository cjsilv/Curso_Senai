#Etapa 2 da atividade
#1: Importar as bibliotecas necessárias
import pandas as pd #ferramenta de planilhas
from sklearn.ensemble import RandomForestClassifier
import spacy #processaemento de linguagem natural
import joblib #salvar e carregar modelos
from sklearn.feature_extraction.text import TfidfVectorizer #transformar texto em vetores
from sklearn.pipeline import make_pipeline #criar fluxo de processamento
from sklearn.model_selection import train_test_split #dividir dados em treino e teste
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix #avaliar desempenho do modelo


#2: Carregar dos dados
print("Carregando os dados...")
df = pd.read_csv("dataset_chamados_com_responsavel.csv") #carregamento da base de dados

X_texto = df["texto"]                  # o que o modelo recebe
y_categoria = df["categoria"]          # resposta 1: categoria
y_responsavel = df["responsável"]      # resposta 2: responsável
print("\nTotal de chamados:", len(df))
print("Categorias diferentes:", y_categoria.nunique())
print("Responsáveis diferentes:", y_responsavel.nunique())

print("Dados carregados com sucesso!")


#3: Carregar o modelo de linguagem do spaCy
print("Carregando o modelo de linguagem do spaCy...")
nlp = spacy.load("pt_core_news_sm") #carregamento do modelo de linguagem em português
print("Modelo de linguagem carregado com sucesso!")


#4: Pré-processamento dos dados
print("Pré-processando os dados...")
def preprocess_text(texto): #função para pré-processar o texto
    doc = nlp(texto) #processamento do texto pelo spacy
    
    return " ".join([
        token.lemma_.lower() #frase em forma dicionário, singular e em minúsculo
        for token in doc 
        if not token.is_punct #retira acentuação e pontuação, deixa apenas palavras
    ]) #retorna o texto pré-processado

df['texto_preprocessado'] = df['texto'].apply(preprocess_text)
#aplica a função de pré-processamento na coluna de texto
print("Pré-processamento concluído com sucesso!")


#5: Separar os dados em treino e teste (80% treino / 20% teste)
print("\nDividindo os dados em treino e teste...")
X_processado = df["texto_preprocessado"]  # entrada: texto já limpo pelo spaCy

X_treino_cat, X_teste_cat, y_treino_cat, y_teste_cat = train_test_split(
    X_processado,
    y_categoria,
    test_size=0.2,          # 20% para teste (600 chamados)
    random_state=42,        # mesma divisão todas as vezes que rodar
    stratify=y_categoria,   # mantém a proporção das categorias
)

X_treino_resp, X_teste_resp, y_treino_resp, y_teste_resp = train_test_split(
    X_processado,
    y_responsavel,
    test_size=0.2,            # 20% para teste (600 chamados)
    random_state=42,
    stratify=y_responsavel,   # mantém a proporção dos responsáveis
)

print("Treino de categoria:", len(X_treino_cat), "chamados | Teste:", len(X_teste_cat))
print("Treino de responsável:", len(X_treino_resp), "chamados | Teste:", len(X_teste_resp))
print("Divisão concluída com sucesso!")


#6: Criar e treinar o modelo de categoria
print("\nCriando e treinando o modelo de categoria...")
modelo_categoria = make_pipeline(
    TfidfVectorizer(),                     # transforma o texto limpo em números (TF-IDF)
    RandomForestClassifier(random_state=42)  # aprende os padrões com árvores de decisão
)
modelo_categoria.fit(X_treino_cat, y_treino_cat)
print("Modelo de categoria treinado com sucesso!")


#7: Criar e treinar o modelo de responsável
print("\nCriando e treinando o modelo de responsável...")
modelo_responsavel = make_pipeline(
    TfidfVectorizer(),
    RandomForestClassifier(random_state=42)
)
modelo_responsavel.fit(X_treino_resp, y_treino_resp)
print("Modelo de responsável treinado com sucesso!")


#8: Gravar os modelos treinados
print("\nGravando os modelos treinados...")
joblib.dump(modelo_categoria, "modelo_categoria.pkl")
joblib.dump(modelo_responsavel, "modelo_responsavel.pkl")
print("Modelos gravados com sucesso!")


#9: Fazer as previsões com os dados de teste
print("\n=== AVALIAÇÃO DOS MODELOS – TESTE DE 20% ===")
previsao_categoria = modelo_categoria.predict(X_teste_cat)
previsao_responsavel = modelo_responsavel.predict(X_teste_resp)


#10: Avaliar o modelo de categoria
print("\n--- MODELO DE CATEGORIA ---")
acuracia_categoria = accuracy_score(y_teste_cat, previsao_categoria)
print(f"Acurácia: {acuracia_categoria:.2%}")
print("\nRelatório por categoria:")
print(classification_report(y_teste_cat, previsao_categoria, zero_division=0))

print("Matriz de confusão (linhas = real, colunas = previsto):")
matriz_categoria = confusion_matrix(
    y_teste_cat,
    previsao_categoria,
    labels=modelo_categoria.classes_,
)
tabela_categoria = pd.DataFrame(
    matriz_categoria,
    index=modelo_categoria.classes_,
    columns=modelo_categoria.classes_,
)
tabela_categoria.index.name = "Real / Previsto"
print(tabela_categoria)


#11: Avaliar o modelo de responsável
print("\n--- MODELO DE RESPONSÁVEL ---")
acuracia_responsavel = accuracy_score(y_teste_resp, previsao_responsavel)
print(f"Acurácia: {acuracia_responsavel:.2%}")
print("\nRelatório por responsável:")
print(classification_report(y_teste_resp, previsao_responsavel, zero_division=0))

print("Matriz de confusão (linhas = real, colunas = previsto):")
matriz_responsavel = confusion_matrix(
    y_teste_resp,
    previsao_responsavel,
    labels=modelo_responsavel.classes_,
)
tabela_responsavel = pd.DataFrame(
    matriz_responsavel,
    index=modelo_responsavel.classes_,
    columns=modelo_responsavel.classes_,
)
tabela_responsavel.index.name = "Real / Previsto"
print(tabela_responsavel)


#12: Comparação extra – teste com frases inéditas
print("\n=== COMPARAÇÃO EXTRA: FRASES INÉDITAS ===")
df_unico = df.drop_duplicates(subset="texto_preprocessado").copy()
print("Frases diferentes na base:", len(df_unico))

chave_estratificada = df_unico["categoria"] + " | " + df_unico["responsável"]

(
    X_treino_unico,
    X_teste_unico,
    y_treino_unico_cat,
    y_teste_unico_cat,
    y_treino_unico_resp,
    y_teste_unico_resp,
) = train_test_split(
    df_unico["texto_preprocessado"],
    df_unico["categoria"],
    df_unico["responsável"],
    test_size=0.2,
    random_state=42,
    stratify=chave_estratificada,
)

print(
    "Frases para treino:",
    len(X_treino_unico),
    "| Frases inéditas para teste:",
    len(X_teste_unico),
)

modelo_cat_unico = make_pipeline(
    TfidfVectorizer(),
    RandomForestClassifier(random_state=42),
)
modelo_cat_unico.fit(X_treino_unico, y_treino_unico_cat)
prev_cat_unico = modelo_cat_unico.predict(X_teste_unico)
print(
    "Acurácia na categoria (frases inéditas):",
    f"{accuracy_score(y_teste_unico_cat, prev_cat_unico):.2%}",
)

modelo_resp_unico = make_pipeline(
    TfidfVectorizer(),
    RandomForestClassifier(random_state=42),
)
modelo_resp_unico.fit(X_treino_unico, y_treino_unico_resp)
prev_resp_unico = modelo_resp_unico.predict(X_teste_unico)
print(
    "Acurácia no responsável (frases inéditas):",
    f"{accuracy_score(y_teste_unico_resp, prev_resp_unico):.2%}",
)

print("\nErros do modelo de categoria em frases inéditas:")
for texto, real, previsto in zip(
    X_teste_unico, y_teste_unico_cat, prev_cat_unico
):
    if real != previsto:
        print(f"  Texto: {texto} | Real: {real} | Previsto: {previsto}")

print("\nErros do modelo de responsável em frases inéditas:")
for texto, real, previsto in zip(
    X_teste_unico, y_teste_unico_resp, prev_resp_unico
):
    if real != previsto:
        print(f"  Texto: {texto} | Real: {real} | Previsto: {previsto}")