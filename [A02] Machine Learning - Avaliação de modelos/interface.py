import joblib
#import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from pathlib import Path


st.set_page_config(page_title="Previsão de Churn", page_icon="🤖", layout="wide")
st.title("🤖 Previsão de Churn de Clientes")
st.caption("Analise um cliente ou uma lista de clientes.")


@st.cache_resource
def carregar_modelo():
    caminho = Path(__file__).parent / "modelo_churn_v1.pkl"
    try:
        return joblib.load(caminho)
    except Exception as erro:
        st.error(f"Modelo não encontrado ou inválido: {erro}")
        st.stop()


modelo = carregar_modelo()
opcao = st.radio(
    "Escolha uma opção:",
    ["🔮 Fazer previsão", "📋 Análise em lote"],
    horizontal=True,
    label_visibility="collapsed",
)


if opcao == "🔮 Fazer previsão":
    st.subheader("Previsão individual")
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        tempo_contrato = st.number_input("Tempo de contrato (meses)", 1, 60, 12)
    with col2:
        valor_mensal = st.number_input("Valor mensal (R$)", 20.0, 150.0, 50.0)
    with col3:
        reclamacoes = st.number_input("Número de reclamações", 0, 10, 0)
    with col4:
        nota_satisfacao = st.number_input("Nota de satisfação", 1, 5, 3)
    with col5:
        chamados_suporte = st.number_input("Chamados de suporte", 0, 10, 0)

    if st.button("Analisar risco", type="primary"):
        cliente = pd.DataFrame([{
            "tempo_contrato": tempo_contrato,
            "valor_mensal": valor_mensal,
            "reclamacoes": reclamacoes,
            "nota_satisfacao": nota_satisfacao,
            "chamados_suporte": chamados_suporte,
        }])
        probabilidade = modelo.predict_proba(cliente)[0, 1]
        st.divider()
        if probabilidade >= 0.7:
            st.error(f"Alto risco de cancelamento ({probabilidade:.1%})")
        elif probabilidade >= 0.3:
            st.warning(f"Risco moderado de cancelamento ({probabilidade:.1%})")
        else:
            st.success(f"Baixo risco de cancelamento ({probabilidade:.1%})")

else:
    st.subheader("Análise em lote")
    st.write("Envie um CSV com as cinco colunas utilizadas pelo modelo.")
    arquivo = st.file_uploader("Escolha um arquivo CSV", type=["csv"])

    if arquivo is not None:
        try:
            df_clientes = pd.read_csv(arquivo)
            colunas = [
                "tempo_contrato",
                "valor_mensal",
                "reclamacoes",
                "nota_satisfacao",
                "chamados_suporte",
            ]
            faltantes = [coluna for coluna in colunas if coluna not in df_clientes.columns]
            if faltantes:
                st.error(f"Colunas obrigatórias ausentes: {', '.join(faltantes)}")
                st.stop()
            if df_clientes.empty:
                st.warning("O arquivo não possui clientes para analisar.")
                st.stop()

            probabilidades = modelo.predict_proba(df_clientes[colunas])[:, 1]
            df_clientes["Probabilidade de churn (%)"] = (probabilidades * 100).round(2)

            def classificar_risco(probabilidade):
                if probabilidade < 30:
                    return "Baixo risco"
                if probabilidade < 70:
                    return "Risco moderado"
                return "Alto risco"

            df_clientes["Categoria"] = df_clientes["Probabilidade de churn (%)"].apply(
                classificar_risco
            )
            baixo = (df_clientes["Categoria"] == "Baixo risco").sum()
            moderado = (df_clientes["Categoria"] == "Risco moderado").sum()
            alto = (df_clientes["Categoria"] == "Alto risco").sum()

            st.success(f"{len(df_clientes)} clientes analisados.")
            c1, c2, c3 = st.columns(3)
            c1.metric("Baixo risco", baixo)
            c2.metric("Risco moderado", moderado)
            c3.metric("Alto risco", alto)
            st.dataframe(df_clientes, use_container_width=True)

            fig, ax = plt.subplots()
            ax.hist(df_clientes["Probabilidade de churn (%)"], bins=15, edgecolor="black")
            ax.set_xlabel("Probabilidade de churn (%)")
            ax.set_ylabel("Número de clientes")
            st.pyplot(fig)
            plt.close(fig)

            st.download_button(
                "Baixar análise em CSV",
                df_clientes.to_csv(index=False).encode("utf-8"),
                "analise_churn.csv",
                "text/csv",
            )
        except Exception as erro:
            st.error(f"Erro ao processar o arquivo: {erro}")
