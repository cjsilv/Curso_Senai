#etapa 1: Importar as bibliotecas necessárias
import pandas as pd #ferramenta de planilhas
from sklearn.naive_bayes import MultinomialNB #categoriza os padrões de texto
import spacy #processaemento de linguagem natural
import joblib #salvar e carregar modelos
from sklearn.feature_extraction.text import TfidfVectorizer #transformar texto em vetores
from sklearn.pipeline import make_pipeline #criar fluxo de processamento
from sklearn.model_selection import train_test_split #dividir dados em treino e teste
from sklearn.metrics import classification_report #avaliar desempenho do modelo


#etapa 2: Carregar dos dados
print("Carregando os dados...")
df = pd.read_csv("dataset_chamados.csv") #carregamento da base de dados
print("Dados carregados com sucesso!")


#etapa 3: Carregar o modelo de linguagem do spaCy
print("Carregando o modelo de linguagem do spaCy...")
nlp = spacy.load("pt_core_news_sm") #carregamento do modelo de linguagem em português
print("Modelo de linguagem carregado com sucesso!")


#etapa 4: Pré-processamento dos dados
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


#etapa 5: Divisão dos dados em treino e teste
print("Dividindo os dados em treino e teste...")
X_train, X_test, y_train, y_test = train_test_split( #X pergunta e y resposta
    df['texto_preprocessado'], # Pergunta -> texto pré-processado
    df['categoria'], # Resposta -> categoria
    test_size=0.2, #20% dos dados para teste
)
print("Divisão concluída com sucesso!")


#etapa 6: Criação do fluxo de treinamento do modelo
print("Criando o fluxo de treinamento do modelo...")
model_pipeline = make_pipeline(
    TfidfVectorizer(), #transforma o texto em matriz de numérica
    MultinomialNB() 
)

model_pipeline.fit(X_train, y_train) #treinamento do modelo
print("Fluxo de treinamento criado com sucesso!")


#etapa 7: Gravação do modelo treinado
print("Gravando o modelo treinado...")
joblib.dump(model_pipeline, "modelo_treinado.pkl")
