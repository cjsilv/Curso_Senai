# -*- coding: utf-8 -*-
"""Gera o relatório HTML de desempenho do modelo de triagem de chamados.

Uso:
    .\\.venv\\Scripts\\python.exe gerar_relatorio.py

Lê o dataset_chamados.csv e o modelo_treinado.pkl desta pasta e cria o arquivo
desempenho_modelo.html, que funciona offline (sem internet) e inclui um
simulador que refaz a predição do modelo dentro do navegador.
"""

from __future__ import annotations

import html
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

BASE_DIR = Path(__file__).resolve().parent
ARQUIVO_CSV = BASE_DIR / "dataset_chamados.csv"
ARQUIVO_MODELO = BASE_DIR / "modelo_treinado.pkl"
ARQUIVO_HTML = BASE_DIR / "desempenho_modelo.html"

SEMENTE = 42
TAMANHO_TESTE = 0.2

CORES = {
    "Acesso": "#2b6cb0",
    "Hardware": "#c0621e",
    "Infraestrutura": "#6b46c1",
    "Software": "#14806b",
}
COR_PADRAO = "#5a6a7e"

ACOES = {
    "Infraestrutura": "Encaminhando para equipe N2 - SysAdmin.",
    "Acesso": "Verificando logs de autenticação e AD.",
    "Hardware": "Abrindo ordem de serviço para suporte de campo.",
    "Software": "Verificando disponibilidade de licenças.",
}


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------


def escapar(texto: object) -> str:
    return html.escape(str(texto), quote=True)


def fmt_pct(valor: float) -> str:
    texto = f"{valor * 100:.1f}"
    if texto.endswith(".0"):
        texto = texto[:-2]
    return texto.replace(".", ",") + "%"


def fmt_int(valor: int) -> str:
    return f"{int(valor):,}".replace(",", ".")


def fmt_num(valor: float) -> str:
    texto = f"{valor:.1f}"
    if texto.endswith(".0"):
        texto = texto[:-2]
    return texto.replace(".", ",")


def cor_de(categoria: str) -> str:
    return CORES.get(categoria, COR_PADRAO)


def rgba(hexa: str, alfa: float) -> str:
    hexa = hexa.lstrip("#")
    r, g, b = (int(hexa[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alfa:.2f})"


def preprocessar_textos(nlp, textos: list[str]) -> list[str]:
    """Mesma limpeza do model_creator.py: lema em minúsculo, sem pontuação."""
    resultado = []
    for doc in nlp.pipe(textos, batch_size=64):
        resultado.append(" ".join(token.lemma_.lower() for token in doc if not token.is_punct))
    return resultado


# ---------------------------------------------------------------------------
# Avaliação
# ---------------------------------------------------------------------------


def calcular_metricas(y_real, y_previsto, labels: list[str]) -> dict:
    relatorio = classification_report(
        y_real, y_previsto, labels=labels, output_dict=True, zero_division=0
    )
    matriz = confusion_matrix(y_real, y_previsto, labels=labels)
    return {
        "acuracia": float(accuracy_score(y_real, y_previsto)),
        "matriz": [[int(v) for v in linha] for linha in matriz],
        "por_categoria": [
            {
                "categoria": rotulo,
                "precisao": float(relatorio[rotulo]["precision"]),
                "recall": float(relatorio[rotulo]["recall"]),
                "f1": float(relatorio[rotulo]["f1-score"]),
                "suporte": int(relatorio[rotulo]["support"]),
            }
            for rotulo in labels
        ],
    }


def treinar_e_avaliar(X, y, labels: list[str]) -> dict:
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X,
        y,
        test_size=TAMANHO_TESTE,
        random_state=SEMENTE,
        stratify=y,
    )
    pipeline = make_pipeline(TfidfVectorizer(), MultinomialNB())
    pipeline.fit(X_treino, y_treino)
    metricas = calcular_metricas(y_teste, pipeline.predict(X_teste), labels)
    metricas["treino"] = int(len(y_treino))
    metricas["teste"] = int(len(y_teste))
    return metricas


# ---------------------------------------------------------------------------
# Pedaços do HTML
# ---------------------------------------------------------------------------


def render_tabela_metricas(metricas: dict) -> str:
    linhas = []
    for item in metricas["por_categoria"]:
        cor = cor_de(item["categoria"])
        largura = max(0.0, min(100.0, item["f1"] * 100))
        linhas.append(
            f"""
            <tr>
              <th scope="row"><span class="ponto" style="background:{cor}"></span>{escapar(item["categoria"])}</th>
              <td class="valor-metrica">{fmt_pct(item["precisao"])}</td>
              <td class="valor-metrica">{fmt_pct(item["recall"])}</td>
              <td>
                <span class="valor-metrica">{fmt_pct(item["f1"])}</span>
                <span class="barra-mini" aria-hidden="true"><span style="width:{largura:.1f}%;background:{cor}"></span></span>
              </td>
              <td class="num">{fmt_int(item["suporte"])}</td>
            </tr>"""
        )
    return f"""
      <table class="tabela-metricas">
        <thead>
          <tr>
            <th scope="col">Categoria</th>
            <th scope="col">Precisão</th>
            <th scope="col">Recall</th>
            <th scope="col">F1</th>
            <th scope="col" class="num">Chamados</th>
          </tr>
        </thead>
        <tbody>{"".join(linhas)}
        </tbody>
      </table>"""


def render_matriz(metricas: dict, labels: list[str]) -> str:
    matriz = metricas["matriz"]
    maior = max(max(linha) for linha in matriz) or 1

    cabecalho = "".join(f'<th scope="col">{escapar(cat)}</th>' for cat in labels)
    linhas = []
    for i, real in enumerate(labels):
        cor = cor_de(real)
        celulas = []
        for j, prevista in enumerate(labels):
            valor = matriz[i][j]
            if i == j:
                alfa = 0.16 + 0.74 * (valor / maior)
                fundo = rgba(cor, alfa)
                tinta = "#ffffff" if alfa > 0.55 else "#142033"
                classe = "celula-diagonal"
            elif valor > 0:
                fundo = "#f7d8d1"
                tinta = "#8f2513"
                classe = "celula-erro"
            else:
                fundo = "#f4f7fa"
                tinta = "#9aa7b8"
                classe = "celula-zero"
            celulas.append(
                f'<td class="{classe}" style="background:{fundo};color:{tinta}" '
                f'title="Real: {escapar(real)} · Previsto: {escapar(prevista)} · {valor} chamado(s)">'
                f"{fmt_int(valor)}</td>"
            )
        linhas.append(
            f'<tr><th scope="row"><span class="ponto" style="background:{cor}"></span>{escapar(real)}</th>'
            + "".join(celulas)
            + "</tr>"
        )
    return f"""
      <table class="matriz">
        <thead>
          <tr><th scope="col">Real \\ Previsto</th>{cabecalho}</tr>
        </thead>
        <tbody>
          {"".join(linhas)}
        </tbody>
      </table>
      <p class="legenda-matriz">Cada linha é a categoria real do chamado; cada coluna é o que o modelo respondeu. A diagonal são os acertos.</p>"""


def render_painel(
    painel_id: str,
    metricas: dict,
    labels: list[str],
    metodo: str,
    ativo: bool,
) -> str:
    oculto = "" if ativo else " hidden"
    return f"""
    <div class="painel-avaliacao" id="{painel_id}" role="tabpanel"{oculto}>
      <p class="metodo">{metodo}</p>
      <div class="avaliacao-grade">
        <div class="quadro">
          <h3 class="quadro-titulo">Notas por categoria</h3>
          <div class="tabela-area">
            {render_tabela_metricas(metricas)}
          </div>
        </div>
        <div class="quadro">
          <h3 class="quadro-titulo">Matriz de confusão</h3>
          <div class="matriz-area">
            {render_matriz(metricas, labels)}
          </div>
        </div>
      </div>
    </div>"""


def render_distribuicao(distribuicao: list[dict]) -> str:
    maior_total = max(item["total"] for item in distribuicao) or 1
    itens = []
    for item in distribuicao:
        cor = cor_de(item["categoria"])
        largura = item["total"] / maior_total * 100
        itens.append(
            f"""
            <div class="dist-item">
              <div class="dist-topo">
                <span class="dist-nome"><span class="ponto" style="background:{cor}"></span>{escapar(item["categoria"])}</span>
                <span class="dist-numeros"><strong>{fmt_int(item["total"])}</strong> chamados · {fmt_int(item["unicos"])} frases únicas</span>
              </div>
              <div class="barra-total" aria-hidden="true"><span style="width:{largura:.1f}%;background:{cor}"></span></div>
            </div>"""
        )
    return "".join(itens)


# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------

CSS = r"""
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  background: #e7edf3;
  color: #142033;
  font-family: "Segoe UI", "Trebuchet MS", system-ui, -apple-system, sans-serif;
  line-height: 1.55;
  font-size: 16px;
  -webkit-font-smoothing: antialiased;
}
h1, h2, h3, .kpi-valor, .aba, .resultado-categoria, .resultado-confianca strong, .etapa-num, .linha-campo button {
  font-family: "Bahnschrift", "Segoe UI Semibold", "Arial Narrow", Arial, sans-serif;
}
.pagina {
  max-width: 1160px;
  margin: 0 auto;
  background: #f8fafc;
  box-shadow: 0 0 0 1px #d3dce6;
}

/* Cabeçalho */
.topo {
  position: relative;
  overflow: hidden;
  background: #12263d;
  color: #f1f5f9;
  padding: 22px 48px 42px;
}
.topo::after {
  content: "";
  position: absolute;
  inset: 0;
  background:
    repeating-linear-gradient(90deg, rgba(255, 255, 255, .045) 0 1px, transparent 1px 56px),
    radial-gradient(circle at 88% 18%, rgba(224, 138, 46, .24), transparent 42%);
  pointer-events: none;
}
.topo > * { position: relative; z-index: 1; }
.topo-trilha {
  display: flex;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
  font-size: .82rem;
  color: #a9bdd4;
  border-bottom: 1px dashed rgba(255, 255, 255, .2);
  padding-bottom: 12px;
  margin-bottom: 36px;
}
.topo-corpo {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 32px;
}
h1 {
  margin: 0 0 14px;
  font-size: clamp(2.1rem, 4.4vw, 3.35rem);
  line-height: 1.02;
  font-weight: 600;
  letter-spacing: -0.01em;
}
h1 .destaque { color: #f2b56b; }
.subtitulo {
  margin: 0;
  max-width: 60ch;
  color: #bdcde0;
  font-size: .96rem;
}
.selo {
  flex-shrink: 0;
  display: flex;
  align-items: center;
  gap: 12px;
  border: 1px solid rgba(255, 255, 255, .22);
  background: rgba(8, 20, 36, .5);
  padding: 12px 16px;
  border-radius: 3px;
}
.selo-ponto {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: #4fd1a5;
  box-shadow: 0 0 0 4px rgba(79, 209, 165, .18);
}
.selo strong { display: block; font-size: .9rem; }
.selo span:not(.selo-ponto) { display: block; font-size: .78rem; color: #a9bdd4; }

/* Conteúdo */
.conteudo { padding: 0 48px 56px; }

/* Faixa de indicadores */
.faixa-kpis {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  background: #ffffff;
  border: 1px solid #d3dce6;
  border-top: 4px solid #e08a2e;
  margin-top: -1px;
}
.kpi { padding: 22px 22px 20px; border-right: 1px solid #e1e8f0; }
.kpi:last-child { border-right: 0; }
.kpi-rotulo { display: block; font-size: .8rem; color: #5a6a7e; margin-bottom: 8px; }
.kpi-valor {
  display: block;
  font-size: 2.5rem;
  line-height: 1;
  font-weight: 600;
  color: #12263d;
  font-variant-numeric: tabular-nums;
}
.kpi-valor.valor-ok { color: #176e59; }
.kpi-nota { margin: 8px 0 0; font-size: .82rem; color: #5a6a7e; }

/* Aviso */
.aviso {
  display: grid;
  grid-template-columns: auto 1fr;
  gap: 16px;
  margin: 28px 0 0;
  padding: 18px 20px;
  background: #fff8ec;
  border: 1px solid #efd5a8;
  border-left: 5px solid #e08a2e;
  border-radius: 2px;
}
.aviso-sinal {
  width: 34px;
  height: 34px;
  border-radius: 50%;
  background: #e08a2e;
  color: #ffffff;
  display: grid;
  place-items: center;
  font-weight: 700;
  font-size: 1.1rem;
}
.aviso h2 { margin: 0 0 4px; font-size: 1.08rem; font-weight: 600; }
.aviso p { margin: 0; font-size: .92rem; color: #4a3a22; max-width: 96ch; }

/* Seções */
.secao { margin-top: 46px; }
.secao-cabecalho {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 24px;
  border-bottom: 2px solid #12263d;
  padding-bottom: 10px;
  margin-bottom: 20px;
}
.secao-cabecalho h2 { margin: 0; font-size: 1.55rem; font-weight: 600; }
.secao-cabecalho p {
  margin: 0;
  color: #5a6a7e;
  font-size: .88rem;
  max-width: 56ch;
  text-align: right;
}

/* Abas de avaliação */
.abas { display: flex; gap: 8px; margin-bottom: 16px; flex-wrap: wrap; }
.aba {
  appearance: none;
  border: 1px solid #c5d1df;
  background: #ffffff;
  color: #2d3e52;
  padding: 10px 16px;
  font-size: .95rem;
  cursor: pointer;
  border-radius: 2px;
  display: flex;
  align-items: baseline;
  gap: 8px;
}
.aba span { font-size: .78rem; color: #6b7b8f; font-family: "Segoe UI", sans-serif; }
.aba.ativa { background: #12263d; border-color: #12263d; color: #ffffff; }
.aba.ativa span { color: #b9cbe0; }
button:focus-visible, input:focus-visible {
  outline: 3px solid #e08a2e;
  outline-offset: 2px;
}
.painel-avaliacao[hidden] { display: none; }
.metodo { margin: 0 0 16px; font-size: .9rem; color: #4b5c70; max-width: 92ch; }
.avaliacao-grade {
  display: grid;
  grid-template-columns: minmax(0, 1.05fr) minmax(0, .95fr);
  gap: 24px;
  align-items: start;
}
.quadro { background: #ffffff; border: 1px solid #d3dce6; border-radius: 2px; min-width: 0; }
.tabela-area { overflow-x: auto; }
.quadro-titulo {
  margin: 0;
  padding: 12px 16px;
  font-size: .88rem;
  font-weight: 600;
  color: #33465c;
  border-bottom: 1px solid #e1e8f0;
  background: #f4f7fa;
}
.tabela-metricas { width: 100%; border-collapse: collapse; font-size: .92rem; }
.tabela-metricas th, .tabela-metricas td {
  padding: 10px 14px;
  text-align: left;
  border-bottom: 1px solid #e8eef4;
}
.tabela-metricas thead th {
  font-size: .76rem;
  font-weight: 600;
  color: #5a6a7e;
  background: #fbfcfd;
}
.tabela-metricas tbody tr:last-child th, .tabela-metricas tbody tr:last-child td { border-bottom: 0; }
.tabela-metricas tbody th { font-weight: 600; white-space: nowrap; }
.tabela-metricas tbody th .ponto { margin-right: 8px; }
.tabela-metricas .num { text-align: right; font-variant-numeric: tabular-nums; }
.valor-metrica { font-weight: 600; font-variant-numeric: tabular-nums; }
.barra-mini {
  display: block;
  height: 4px;
  width: 68px;
  background: #e8eef4;
  margin-top: 4px;
  border-radius: 2px;
  overflow: hidden;
}
.barra-mini span { display: block; height: 100%; }
.ponto {
  width: 9px;
  height: 9px;
  border-radius: 50%;
  display: inline-block;
  flex-shrink: 0;
}
.matriz-area { padding: 14px 16px 16px; }
.matriz { width: 100%; border-collapse: separate; border-spacing: 4px; font-size: .82rem; }
.matriz thead th {
  font-weight: 600;
  color: #5a6a7e;
  font-size: .72rem;
  padding: 4px 6px;
  text-align: center;
  vertical-align: bottom;
  line-height: 1.2;
}
.matriz thead th:first-child { text-align: left; color: #8b99aa; font-weight: 400; }
.matriz tbody th { text-align: left; font-weight: 600; white-space: nowrap; padding-right: 8px; font-size: .8rem; }
.matriz tbody th .ponto { margin-right: 7px; }
.matriz td {
  text-align: center;
  padding: 12px 4px;
  border-radius: 2px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  min-width: 58px;
}
.legenda-matriz { margin: 10px 0 0; font-size: .78rem; color: #6b7b8f; }
.glossario {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 26px;
  margin: 18px 0 0;
  padding-top: 14px;
  border-top: 1px dashed #d3dce6;
  font-size: .8rem;
  color: #5a6a7e;
}
.glossario strong { color: #24384f; font-weight: 600; }

/* Base e pipeline */
.base-grade { display: grid; grid-template-columns: 1.05fr .95fr; gap: 30px; align-items: start; }
.dist-item { padding: 12px 0; border-bottom: 1px dashed #dfe6ee; }
.dist-item:first-child { padding-top: 0; }
.dist-item:last-child { border-bottom: 0; }
.dist-topo {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 12px;
  font-size: .9rem;
  margin-bottom: 7px;
  flex-wrap: wrap;
}
.dist-nome { display: flex; align-items: center; gap: 8px; font-weight: 600; }
.dist-numeros { color: #5a6a7e; font-size: .82rem; white-space: nowrap; }
.dist-numeros strong { color: #142033; font-weight: 600; }
.barra-total { height: 10px; background: #e8eef4; border-radius: 2px; overflow: hidden; }
.barra-total span { display: block; height: 100%; border-radius: 2px; }
.dist-rodape {
  display: flex;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
  margin-top: 14px;
  font-size: .82rem;
  color: #5a6a7e;
}
.etapas { list-style: none; margin: 0; padding: 0; display: grid; gap: 12px; }
.etapa {
  display: grid;
  grid-template-columns: 30px 1fr;
  gap: 12px;
  align-items: start;
  background: #ffffff;
  border: 1px solid #d3dce6;
  border-left: 3px solid #12263d;
  padding: 12px 14px;
  border-radius: 2px;
}
.etapa-num {
  width: 28px;
  height: 28px;
  background: #12263d;
  color: #ffffff;
  display: grid;
  place-items: center;
  font-size: .85rem;
  font-weight: 600;
  border-radius: 50%;
}
.etapa strong { display: block; font-size: .95rem; margin-bottom: 2px; }
.etapa p { margin: 0; font-size: .85rem; color: #5a6a7e; }

/* Simulador */
.simulador {
  position: relative;
  overflow: hidden;
  margin-top: 48px;
  background: #12263d;
  color: #eef3f9;
  padding: 34px 36px 28px;
  border-radius: 3px;
  border-top: 6px solid #e08a2e;
}
.simulador::after {
  content: "";
  position: absolute;
  inset: 0;
  background: radial-gradient(circle at 92% 0%, rgba(224, 138, 46, .18), transparent 38%);
  pointer-events: none;
}
.simulador > * { position: relative; z-index: 1; }
.simulador h2 { margin: 0 0 6px; font-size: 1.7rem; font-weight: 600; }
.simulador-intro { margin: 0 0 22px; color: #b9cbe0; max-width: 72ch; font-size: .93rem; }
.campo-simulador label { display: block; font-size: .82rem; color: #b9cbe0; margin-bottom: 6px; }
.linha-campo { display: flex; gap: 10px; }
.linha-campo input {
  flex: 1;
  min-width: 0;
  background: #f8fafc;
  border: 2px solid transparent;
  border-radius: 2px;
  padding: 14px 16px;
  font-size: 1rem;
  color: #142033;
  font-family: inherit;
}
.linha-campo input:focus { outline: none; border-color: #e08a2e; }
.linha-campo button {
  appearance: none;
  border: 0;
  background: #e08a2e;
  color: #1a1206;
  font-weight: 700;
  font-size: .95rem;
  padding: 0 22px;
  border-radius: 2px;
  cursor: pointer;
  white-space: nowrap;
}
.linha-campo button:hover { background: #f0a04a; }
.exemplos {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
  margin-top: 12px;
  font-size: .82rem;
  color: #a9bdd4;
}
.exemplo {
  appearance: none;
  border: 1px solid rgba(255, 255, 255, .25);
  background: rgba(255, 255, 255, .06);
  color: #e3ecf6;
  padding: 6px 11px;
  border-radius: 999px;
  cursor: pointer;
  font-size: .8rem;
  font-family: inherit;
  transition: background .15s ease, border-color .15s ease;
}
.exemplo:hover { background: rgba(255, 255, 255, .15); border-color: rgba(255, 255, 255, .5); }
.resultado {
  margin-top: 24px;
  background: #f8fafc;
  color: #142033;
  border-radius: 3px;
  padding: 22px 24px;
  border-left: 5px solid var(--cor-categoria, #e08a2e);
}
.resultado[hidden] { display: none; }
.resultado-topo {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 20px;
  flex-wrap: wrap;
}
.resultado-rotulo { display: block; font-size: .78rem; color: #5a6a7e; margin-bottom: 4px; }
.resultado-categoria {
  display: inline-block;
  font-size: 1.9rem;
  font-weight: 600;
  line-height: 1.1;
  color: var(--cor-categoria, #12263d);
}
.resultado-acao { margin: 8px 0 0; font-size: .88rem; color: #4b5c70; }
.resultado-confianca { text-align: right; }
.resultado-confianca strong {
  display: block;
  font-size: 2.4rem;
  line-height: 1;
  font-weight: 600;
  color: #12263d;
  font-variant-numeric: tabular-nums;
}
.resultado-confianca span { font-size: .78rem; color: #5a6a7e; }
.resultado-vazio { margin: 0; font-size: .92rem; color: #5a6a7e; }
.probabilidades { margin-top: 18px; display: grid; gap: 8px; }
.prob-item {
  display: grid;
  grid-template-columns: 140px 1fr 58px;
  align-items: center;
  gap: 10px;
  font-size: .86rem;
}
.prob-nome { font-weight: 600; display: flex; align-items: center; gap: 7px; }
.prob-trilha { height: 8px; background: #e3eaf2; border-radius: 2px; overflow: hidden; }
.prob-trilha span { display: block; height: 100%; border-radius: 2px; transition: width .35s ease; }
.prob-valor { text-align: right; font-variant-numeric: tabular-nums; color: #33465c; }
.palavras {
  margin-top: 16px;
  padding-top: 14px;
  border-top: 1px dashed #cfd9e4;
  font-size: .82rem;
  color: #5a6a7e;
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
}
.chip {
  background: #e7eef6;
  color: #24384f;
  padding: 3px 9px;
  border-radius: 999px;
  font-size: .78rem;
}
.alerta-vazio {
  margin-top: 14px;
  padding: 10px 12px;
  background: #fff3df;
  border: 1px solid #efd5a8;
  color: #5a4221;
  font-size: .84rem;
  border-radius: 2px;
}
.simulador-nota { margin: 18px 0 0; font-size: .78rem; color: #8fa6c0; max-width: 84ch; }

/* Rodapé */
.rodape {
  margin-top: 42px;
  padding-top: 16px;
  border-top: 1px solid #d3dce6;
  display: flex;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
  font-size: .78rem;
  color: #6b7b8f;
}

@media (max-width: 900px) {
  .topo { padding: 20px 28px 34px; }
  .conteudo { padding: 0 28px 44px; }
  .topo-corpo { flex-direction: column; align-items: flex-start; gap: 20px; }
  .faixa-kpis { grid-template-columns: repeat(2, 1fr); }
  .kpi:nth-child(2) { border-right: 0; }
  .kpi:nth-child(1), .kpi:nth-child(2) { border-bottom: 1px solid #e1e8f0; }
  .avaliacao-grade, .base-grade { grid-template-columns: 1fr; }
  .secao-cabecalho { flex-direction: column; gap: 6px; }
  .secao-cabecalho p { text-align: left; }
}
@media (max-width: 600px) {
  .topo { padding: 18px 20px 30px; }
  .conteudo { padding: 0 20px 36px; }
  .faixa-kpis { grid-template-columns: 1fr; }
  .kpi { border-right: 0; border-bottom: 1px solid #e1e8f0; }
  .kpi:last-child { border-bottom: 0; }
  .tabela-metricas { font-size: .8rem; }
  .tabela-metricas th, .tabela-metricas td { padding: 8px 7px; }
  .tabela-metricas thead th { font-size: .68rem; }
  .tabela-metricas tbody th { white-space: normal; }
  .barra-mini { width: 46px; }
  .matriz-area { overflow-x: auto; padding: 10px 10px 12px; }
  .matriz { border-spacing: 3px; }
  .matriz thead th { font-size: .64rem; padding: 3px 2px; }
  .matriz tbody th { font-size: .72rem; white-space: normal; }
  .matriz td { min-width: 44px; padding: 9px 2px; font-size: .76rem; }
  .glossario { flex-direction: column; gap: 6px; }
  .dist-numeros { white-space: normal; }
  .simulador { padding: 26px 20px 22px; }
  .linha-campo { flex-direction: column; }
  .linha-campo button { padding: 14px 18px; }
  .prob-item { grid-template-columns: 110px 1fr 52px; }
  .aviso { grid-template-columns: 1fr; }
}
@media (prefers-reduced-motion: reduce) {
  * { transition: none !important; scroll-behavior: auto !important; }
}
@media print {
  body { background: #ffffff; }
  .pagina { box-shadow: none; max-width: none; }
  .simulador { background: #ffffff; color: #142033; border: 1px solid #d3dce6; }
}
"""


# ---------------------------------------------------------------------------
# JavaScript (simulador + abas)
# ---------------------------------------------------------------------------

JS = r"""
(function () {
  "use strict";

  var DADOS = JSON.parse(document.getElementById("dados-relatorio").textContent);
  var MODELO = DADOS.modelo;

  // --- Abas de avaliação ---
  var abas = Array.prototype.slice.call(document.querySelectorAll(".aba"));
  var paineis = Array.prototype.slice.call(document.querySelectorAll(".painel-avaliacao"));

  abas.forEach(function (botao) {
    botao.addEventListener("click", function () {
      abas.forEach(function (outro) {
        var ativo = outro === botao;
        outro.classList.toggle("ativa", ativo);
        outro.setAttribute("aria-selected", ativo ? "true" : "false");
      });
      paineis.forEach(function (painel) {
        painel.hidden = painel.id !== botao.getAttribute("data-painel");
      });
    });
  });

  // --- Simulador ---
  function escaparHtml(texto) {
    return String(texto).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  function formatarPct(valor) {
    var texto = Number(valor).toFixed(1);
    if (texto.slice(-2) === ".0") texto = texto.slice(0, -2);
    return texto.replace(".", ",") + "%";
  }

  function possui(obj, chave) {
    return Object.prototype.hasOwnProperty.call(obj, chave);
  }

  function normalizarPalavras(texto) {
    var brutas = texto.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) || [];
    var termos = [];
    var reconhecidas = [];
    brutas.forEach(function (palavra) {
      var lema = possui(MODELO.lemas, palavra) ? MODELO.lemas[palavra] : palavra;
      var termo = null;
      if (possui(MODELO.vocab, lema)) termo = lema;
      else if (possui(MODELO.vocab, palavra)) termo = palavra;
      if (termo !== null) {
        termos.push(termo);
        reconhecidas.push({ original: palavra, termo: termo });
      }
    });
    return { termos: termos, reconhecidas: reconhecidas };
  }

  function calcularTfidf(termos) {
    var contagem = new Map();
    termos.forEach(function (termo) {
      contagem.set(termo, (contagem.get(termo) || 0) + 1);
    });
    var valores = [];
    var somaQuadrados = 0;
    contagem.forEach(function (quantidade, termo) {
      var indice = MODELO.vocab[termo];
      var valor = quantidade * MODELO.idf[indice];
      valores.push([indice, valor]);
      somaQuadrados += valor * valor;
    });
    var norma = Math.sqrt(somaQuadrados) || 1;
    return valores.map(function (par) {
      return [par[0], par[1] / norma];
    });
  }

  function prever(texto) {
    var normalizado = normalizarPalavras(texto);
    var vetor = calcularTfidf(normalizado.termos);
    var pontuacoes = MODELO.classes.map(function (_, c) {
      var soma = MODELO.class_log_prior[c];
      vetor.forEach(function (par) {
        soma += par[1] * MODELO.feature_log_prob[c][par[0]];
      });
      return soma;
    });
    var maior = Math.max.apply(null, pontuacoes);
    var exponenciais = pontuacoes.map(function (v) { return Math.exp(v - maior); });
    var total = exponenciais.reduce(function (a, b) { return a + b; }, 0);
    var probabilidades = exponenciais.map(function (v) { return v / total; });
    var melhor = 0;
    for (var c = 1; c < probabilidades.length; c++) {
      if (probabilidades[c] > probabilidades[melhor]) melhor = c;
    }
    var categoria = MODELO.classes[melhor];
    return {
      categoria: categoria,
      confianca: probabilidades[melhor] * 100,
      probabilidades: probabilidades,
      reconhecidas: normalizado.reconhecidas,
      acao: DADOS.acoes[categoria] || "Triagem manual necessária."
    };
  }

  function renderizarResultado(resultado) {
    var caixa = document.getElementById("resultado");
    var cor = DADOS.cores[resultado.categoria] || "#e08a2e";
    caixa.style.setProperty("--cor-categoria", cor);

    var barras = MODELO.classes.map(function (nome, i) {
      var pct = resultado.probabilidades[i] * 100;
      var corClasse = DADOS.cores[nome] || "#5a6a7e";
      return (
        '<div class="prob-item">' +
          '<span class="prob-nome"><span class="ponto" style="background:' + escaparHtml(corClasse) + '"></span>' + escaparHtml(nome) + "</span>" +
          '<span class="prob-trilha"><span style="width:' + pct.toFixed(2) + "%;background:" + escaparHtml(corClasse) + '"></span></span>' +
          '<span class="prob-valor">' + formatarPct(pct) + "</span>" +
        "</div>"
      );
    }).join("");

    var html =
      '<div class="resultado-topo">' +
        "<div>" +
          '<span class="resultado-rotulo">Categoria prevista</span>' +
          '<span class="resultado-categoria">' + escaparHtml(resultado.categoria) + "</span>" +
          '<p class="resultado-acao">' + escaparHtml(resultado.acao) + "</p>" +
        "</div>" +
        '<div class="resultado-confianca"><strong>' + formatarPct(resultado.confianca) + "</strong><span>confiança</span></div>" +
      "</div>";

    if (resultado.reconhecidas.length === 0) {
      html +=
        '<div class="alerta-vazio">Nenhuma palavra deste texto foi encontrada no vocabulário do modelo. ' +
        "O resultado abaixo reflete apenas a categoria mais comum da base e não deve ser usado como triagem.</div>";
    }

    html += '<div class="probabilidades">' + barras + "</div>";

    if (resultado.reconhecidas.length > 0) {
      var vistas = {};
      var chips = [];
      resultado.reconhecidas.forEach(function (item) {
        if (!vistas[item.original]) {
          vistas[item.original] = true;
          chips.push('<span class="chip" title="Termo usado pelo modelo: ' + escaparHtml(item.termo) + '">' + escaparHtml(item.original) + "</span>");
        }
      });
      html += '<div class="palavras"><span>Palavras reconhecidas:</span>' + chips.join("") + "</div>";
    }

    caixa.innerHTML = html;
    caixa.hidden = false;
  }

  var formulario = document.getElementById("form-simulador");
  var entrada = document.getElementById("entrada-chamado");

  formulario.addEventListener("submit", function (evento) {
    evento.preventDefault();
    var texto = entrada.value.trim();
    if (!texto) {
      var caixa = document.getElementById("resultado");
      caixa.style.setProperty("--cor-categoria", "#e08a2e");
      caixa.innerHTML = '<p class="resultado-vazio">Digite um chamado para analisar.</p>';
      caixa.hidden = false;
      entrada.focus();
      return;
    }
    renderizarResultado(prever(texto));
  });

  Array.prototype.slice.call(document.querySelectorAll(".exemplo")).forEach(function (botao) {
    botao.addEventListener("click", function () {
      entrada.value = botao.getAttribute("data-texto");
      entrada.focus();
      renderizarResultado(prever(entrada.value));
    });
  });

  // Exposto apenas para conferência automatizada.
  window.__preverModelo = prever;
})();
"""


# ---------------------------------------------------------------------------
# Montagem do relatório
# ---------------------------------------------------------------------------


def gerar_html(
    df: pd.DataFrame,
    unicos: pd.DataFrame,
    labels: list[str],
    metricas_teste: dict,
    metricas_unicos: dict,
    dados_modelo: dict,
    gerado_em: str,
) -> str:
    total_linhas = len(df)
    total_unicos = len(unicos)
    media_repeticoes = total_linhas / total_unicos if total_unicos else 0

    distribuicao = []
    for categoria in labels:
        distribuicao.append(
            {
                "categoria": categoria,
                "total": int((df["categoria"] == categoria).sum()),
                "unicos": int((unicos["categoria"] == categoria).sum()),
            }
        )

    # Abas e painéis
    abas = f"""
      <div class="abas" role="tablist" aria-label="Formas de avaliação">
        <button class="aba ativa" type="button" role="tab" aria-selected="true" data-painel="painel-teste">
          Teste com 20% <span>{fmt_int(metricas_teste["teste"])} chamados</span>
        </button>
        <button class="aba" type="button" role="tab" aria-selected="false" data-painel="painel-unicos">
          Frases inéditas <span>{fmt_int(metricas_unicos["teste"])} frases</span>
        </button>
      </div>"""

    metodo_teste = (
        f"Um modelo novo, com a mesma receita do <code>modelo_treinado.pkl</code> "
        f"(TF-IDF + Naive Bayes), foi treinado com {fmt_int(metricas_teste['treino'])} chamados (80%) "
        f"e avaliado em {fmt_int(metricas_teste['teste'])} chamados que não viu (20%), sorteados de forma "
        "estratificada para manter as proporções das categorias. A divisão usa a semente fixa 42, então o resultado é reproduzível."
    )
    metodo_unicos = (
        f"A base foi reduzida a {fmt_int(total_unicos)} frases diferentes, sem repetir. "
        f"O modelo foi treinado com {fmt_int(metricas_unicos['treino'])} frases e testado em "
        f"{fmt_int(metricas_unicos['teste'])} frases que nunca viu, também com divisão estratificada e semente fixa 42."
    )

    paineis = render_painel(
        "painel-teste", metricas_teste, labels, metodo_teste, ativo=True
    ) + render_painel("painel-unicos", metricas_unicos, labels, metodo_unicos, ativo=False)

    dados_js = {
        "gerado_em": gerado_em,
        "cores": CORES,
        "acoes": ACOES,
        "modelo": dados_modelo,
    }
    json_dados = json.dumps(dados_js, ensure_ascii=False, separators=(",", ":")).replace(
        "</", "<\\/"
    )

    vocabulario = len(dados_modelo["vocab"])

    corpo = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Desempenho do modelo · Triagem de chamados</title>
<style>{CSS}</style>
</head>
<body>
<div class="pagina">
  <header class="topo">
    <div class="topo-trilha">
      <span>Programação em IA · Aula 03</span>
      <span>PLN · Triagem de chamados</span>
    </div>
    <div class="topo-corpo">
      <div>
        <h1>Desempenho do modelo de <span class="destaque">triagem de chamados</span></h1>
        <p class="subtitulo">Avaliação gerada em {escapar(gerado_em)} a partir de <code>modelo_treinado.pkl</code> e <code>dataset_chamados.csv</code>. Role a página para ver as notas, a distribuição da base e testar o simulador.</p>
      </div>
      <div class="selo">
        <span class="selo-ponto" aria-hidden="true"></span>
        <div>
          <strong>Modelo carregado</strong>
          <span>TF-IDF + Naive Bayes · {fmt_int(vocabulario)} termos</span>
        </div>
      </div>
    </div>
  </header>

  <main class="conteudo">
    <div class="faixa-kpis">
      <div class="kpi">
        <span class="kpi-rotulo">Acurácia no teste de 20%</span>
        <span class="kpi-valor valor-ok">{fmt_pct(metricas_teste["acuracia"])}</span>
        <p class="kpi-nota">{fmt_int(metricas_teste["teste"])} chamados separados para teste</p>
      </div>
      <div class="kpi">
        <span class="kpi-rotulo">Acurácia com frases inéditas</span>
        <span class="kpi-valor valor-ok">{fmt_pct(metricas_unicos["acuracia"])}</span>
        <p class="kpi-nota">{fmt_int(metricas_unicos["teste"])} frases que o modelo nunca viu</p>
      </div>
      <div class="kpi">
        <span class="kpi-rotulo">Categorias previstas</span>
        <span class="kpi-valor">{len(labels)}</span>
        <p class="kpi-nota">{escapar(", ".join(labels))}</p>
      </div>
      <div class="kpi">
        <span class="kpi-rotulo">Base de chamados</span>
        <span class="kpi-valor">{fmt_int(total_linhas)}</span>
        <p class="kpi-nota">linhas, mas apenas {fmt_int(total_unicos)} frases diferentes</p>
      </div>
    </div>

    <aside class="aviso" aria-label="Aviso sobre a interpretação dos resultados">
      <span class="aviso-sinal" aria-hidden="true">!</span>
      <div>
        <h2>Por que tudo aparece com {fmt_pct(metricas_teste["acuracia"])}?</h2>
        <p>A base tem {fmt_int(total_linhas)} chamados, mas só {fmt_int(total_unicos)} frases diferentes — cada uma se repete, em média, {fmt_num(media_repeticoes)} vezes. As categorias se separam por palavras-chave muito claras, então o modelo acerta tudo nas duas avaliações. O teste com frases inéditas usa apenas {fmt_int(metricas_unicos["teste"])} frases, o que ainda é pouco: leia estes números como um retrato desta base, não como garantia de acerto em chamados reais e variados.</p>
      </div>
    </aside>

    <section class="secao" aria-labelledby="titulo-avaliacoes">
      <div class="secao-cabecalho">
        <h2 id="titulo-avaliacoes">Duas formas de avaliar</h2>
        <p>As notas vão de 0% a 100% e foram calculadas sobre chamados que o modelo não viu durante o treino.</p>
      </div>
      {abas}
      {paineis}
      <p class="glossario">
        <span><strong>Precisão</strong> — quando o modelo diz que é de uma categoria, com que frequência acerta.</span>
        <span><strong>Recall</strong> — de todos os chamados de uma categoria, quantos o modelo encontrou.</span>
        <span><strong>F1</strong> — equilíbrio entre precisão e recall.</span>
      </p>
    </section>

    <section class="secao" aria-labelledby="titulo-base">
      <div class="secao-cabecalho">
        <h2 id="titulo-base">A base e o caminho do modelo</h2>
        <p>De onde vêm os números e como o texto vira categoria.</p>
      </div>
      <div class="base-grade">
        <div>
          <h3 class="quadro-titulo" style="border:1px solid #d3dce6;margin-bottom:12px">Chamados por categoria</h3>
          <div>{render_distribuicao(distribuicao)}</div>
          <div class="dist-rodape">
            <span>{fmt_int(total_linhas)} chamados no total</span>
            <span>{fmt_int(total_unicos)} frases diferentes · repetição média de {fmt_num(media_repeticoes)}x</span>
          </div>
        </div>
        <div>
          <h3 class="quadro-titulo" style="border:1px solid #d3dce6;margin-bottom:12px">Do texto à categoria</h3>
          <ol class="etapas">
            <li class="etapa">
              <span class="etapa-num" aria-hidden="true">1</span>
              <div><strong>Limpeza com spaCy</strong><p>Separa as palavras, tira a pontuação, deixa tudo em minúsculas e reduz cada palavra à sua forma de dicionário (ex.: “fechando” vira “fechar”).</p></div>
            </li>
            <li class="etapa">
              <span class="etapa-num" aria-hidden="true">2</span>
              <div><strong>TF-IDF</strong><p>Transforma a frase em números. Palavras raras e informativas pesam mais; palavras repetidas em muitos chamados pesam menos.</p></div>
            </li>
            <li class="etapa">
              <span class="etapa-num" aria-hidden="true">3</span>
              <div><strong>Naive Bayes</strong><p>Compara o conjunto de números do chamado com o padrão de cada uma das {len(labels)} categorias aprendidas no treinamento.</p></div>
            </li>
            <li class="etapa">
              <span class="etapa-num" aria-hidden="true">4</span>
              <div><strong>Resposta</strong><p>Devolve a categoria mais provável, a confiança em % e uma ação sugerida para a equipe.</p></div>
            </li>
          </ol>
        </div>
      </div>
    </section>

    <section class="simulador" id="simulador" aria-labelledby="titulo-simulador">
      <h2 id="titulo-simulador">Teste o modelo com um chamado</h2>
      <p class="simulador-intro">Digite um problema em poucas palavras. O cálculo acontece dentro desta página, sem internet, usando os mesmos pesos do modelo treinado.</p>
      <form id="form-simulador" class="campo-simulador" autocomplete="off">
        <label for="entrada-chamado">Descreva o chamado</label>
        <div class="linha-campo">
          <input id="entrada-chamado" name="chamado" type="text" maxlength="300" placeholder="Ex.: Notebook superaquecendo" autocomplete="off">
          <button type="submit">Analisar chamado</button>
        </div>
      </form>
      <div class="exemplos">
        <span>Experimente:</span>
        <button type="button" class="exemplo" data-texto="Notebook superaquecendo">Notebook superaquecendo</button>
        <button type="button" class="exemplo" data-texto="Erro 500 na API de Auth">Erro 500 na API de Auth</button>
        <button type="button" class="exemplo" data-texto="Esqueci minha senha do Jira">Esqueci minha senha do Jira</button>
        <button type="button" class="exemplo" data-texto="O Teams fecha sozinho ao abrir">O Teams fecha sozinho ao abrir</button>
      </div>
      <div id="resultado" class="resultado" aria-live="polite" hidden></div>
      <p class="simulador-nota">O simulador usa um dicionário de palavras gerado pelo spaCy a partir da base. Palavras novas, fora desse dicionário, podem não ser reconhecidas — nesse caso a página avisa. Pequenas diferenças de confiança em relação ao aplicativo em Python são esperadas por causa dessa simplificação.</p>
    </section>

    <footer class="rodape">
      <span>Gerado por <code>gerar_relatorio.py</code> em {escapar(gerado_em)}.</span>
      <span>Fontes: <code>dataset_chamados.csv</code> e <code>modelo_treinado.pkl</code> · página funciona offline.</span>
    </footer>
  </main>
</div>
<script id="dados-relatorio" type="application/json">{json_dados}</script>
<script>{JS}</script>
</body>
</html>
"""
    return corpo


def principal() -> None:
    print("Carregando dados e modelo...")
    df = pd.read_csv(ARQUIVO_CSV)
    if "texto" not in df.columns or "categoria" not in df.columns:
        raise SystemExit("O CSV precisa ter as colunas 'texto' e 'categoria'.")

    modelo = joblib.load(ARQUIVO_MODELO)
    vetorizador = modelo.named_steps["tfidfvectorizer"]
    classificador = modelo.named_steps["multinomialnb"]

    labels = [str(c) for c in classificador.classes_]

    print("Carregando o modelo de linguagem do spaCy...")
    nlp = spacy.load("pt_core_news_sm")

    print("Pré-processando os textos...")
    df["texto_preprocessado"] = preprocessar_textos(nlp, df["texto"].astype(str).tolist())

    unicos = df.drop_duplicates("texto").reset_index(drop=True)

    print("Calculando as duas avaliações...")
    metricas_teste = treinar_e_avaliar(df["texto_preprocessado"], df["categoria"], labels)
    metricas_unicos = treinar_e_avaliar(unicos["texto_preprocessado"], unicos["categoria"], labels)

    print("Montando o dicionário de palavras do simulador...")
    lemas: dict[str, str] = {}
    for doc in nlp.pipe(unicos["texto"].astype(str).tolist(), batch_size=64):
        for token in doc:
            if token.is_punct:
                continue
            chave = token.text.lower()
            if chave not in lemas:
                lemas[chave] = token.lemma_.lower()

    dados_modelo = {
        "classes": labels,
        "class_log_prior": [round(float(v), 10) for v in classificador.class_log_prior_],
        "feature_log_prob": [
            [round(float(v), 10) for v in linha] for linha in classificador.feature_log_prob_
        ],
        "vocab": {str(termo): int(indice) for termo, indice in vetorizador.vocabulary_.items()},
        "idf": [round(float(v), 10) for v in vetorizador.idf_],
        "lemas": lemas,
    }

    gerado_em = datetime.now().strftime("%d/%m/%Y às %H:%M")
    html_final = gerar_html(
        df, unicos, labels, metricas_teste, metricas_unicos, dados_modelo, gerado_em
    )
    ARQUIVO_HTML.write_text(html_final, encoding="utf-8")

    print(f"Relatório gerado: {ARQUIVO_HTML}")
    print(
        f"Teste 20%: acurácia {fmt_pct(metricas_teste['acuracia'])} "
        f"em {metricas_teste['teste']} chamados"
    )
    print(
        f"Frases inéditas: acurácia {fmt_pct(metricas_unicos['acuracia'])} "
        f"em {metricas_unicos['teste']} frases"
    )
    print(f"Vocabulário do modelo: {len(dados_modelo['vocab'])} termos")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    principal()
