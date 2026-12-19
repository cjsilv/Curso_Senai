#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gera a apresentação HTML dos modelos da Atividade A03.

Lê o dataset e os dois modelos salvos (categoria e responsável), refaz as
avaliações, exporta o Random Forest para um simulador em JavaScript e grava
o arquivo desempenho_atividade.html ao lado deste script.
"""

from __future__ import annotations

import html
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import spacy
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

PASTA = Path(__file__).resolve().parent
CAMINHO_CSV = PASTA / "dataset_chamados_com_responsavel.csv"
CAMINHO_MODELO_CAT = PASTA / "modelo_categoria.pkl"
CAMINHO_MODELO_RESP = PASTA / "modelo_responsavel.pkl"
CAMINHO_SAIDA = PASTA / "desempenho_atividade.html"

CORES_CATEGORIAS = {
    "Acesso": "#2b6cb0",
    "Hardware": "#c0621e",
    "Infraestrutura": "#6b46c1",
    "Software": "#14806b",
}
CORES_RESPONSAVEIS = {
    "Ana Souza": "#2b6cb0",
    "Bruno Lima": "#c0621e",
    "Carla Mendes": "#6b46c1",
    "Diego Santos": "#0f766e",
    "Eduardo Costa": "#a16207",
}
ACOES = {
    "Acesso": "Verificando logs de autenticação e AD.",
    "Hardware": "Abrindo ordem de serviço para suporte de campo.",
    "Infraestrutura": "Encaminhando para equipe N2 - SysAdmin.",
    "Software": "Verificando disponibilidade de licenças.",
}

PADRAO_BRUTO = re.compile(r"\w+(?:-\w+)*", re.UNICODE)


def exigir(caminho: Path, dica: str) -> None:
    if not caminho.exists():
        raise SystemExit(
            f"Erro: arquivo não encontrado: {caminho.name} (pasta {caminho.parent}).\n{dica}"
        )


def esc(valor: object) -> str:
    return html.escape(str(valor), quote=True)


def fmt_num(valor: int) -> str:
    return f"{int(valor):,}".replace(",", ".")


def fmt_pct(valor: float, casas: int = 2) -> str:
    texto = f"{valor * 100:.{casas}f}"
    if "." in texto:
        texto = texto.rstrip("0").rstrip(".")
    return texto.replace(".", ",") + "%"


def fmt_metrica(valor: float) -> str:
    return fmt_pct(float(valor), 1)


def chave_frase(texto: str) -> str:
    return " ".join(t.lower() for t in PADRAO_BRUTO.findall(texto))


def calcular_avaliacao(y_real, y_previsto, classes) -> dict:
    classes = [str(c) for c in classes]
    relatorio = classification_report(
        y_real,
        y_previsto,
        labels=classes,
        output_dict=True,
        zero_division=0,
    )
    matriz = confusion_matrix(y_real, y_previsto, labels=classes)
    reais = [str(v) for v in y_real]
    previstos = [str(v) for v in y_previsto]
    acertos = sum(1 for r, p in zip(reais, previstos) if r == p)
    total = len(reais)
    metricas = []
    for classe in classes:
        linha = relatorio.get(classe, {})
        metricas.append(
            {
                "classe": classe,
                "precisao": float(linha.get("precision", 0.0)),
                "recall": float(linha.get("recall", 0.0)),
                "f1": float(linha.get("f1-score", 0.0)),
                "suporte": int(round(float(linha.get("support", 0.0)))),
            }
        )
    return {
        "classes": classes,
        "acuracia": (acertos / total) if total else 0.0,
        "acertos": acertos,
        "total": total,
        "metricas": metricas,
        "matriz": matriz.astype(int).tolist(),
    }


def listar_erros(X_teste, y_real, y_previsto, mapa_bruto: dict) -> list[dict]:
    erros = []
    for processado, real, previsto in zip(
        list(X_teste), [str(v) for v in y_real], [str(v) for v in y_previsto]
    ):
        if real != previsto:
            erros.append(
                {
                    "bruto": str(mapa_bruto.get(processado, processado)),
                    "processado": str(processado),
                    "real": real,
                    "previsto": previsto,
                }
            )
    return erros


def exportar_modelo_simulador(pipe) -> dict:
    tfidf = pipe.named_steps["tfidfvectorizer"]
    rf = pipe.named_steps["randomforestclassifier"]
    arvores = []
    for estimador in rf.estimators_:
        arvore = estimador.tree_
        nos = []
        for i in range(arvore.node_count):
            esquerda = int(arvore.children_left[i])
            direita = int(arvore.children_right[i])
            if esquerda == -1:
                contagens_float = [float(v) for v in arvore.value[i, 0]]
                if all(abs(v - round(v)) < 1e-9 for v in contagens_float):
                    contagens = [int(round(v)) for v in contagens_float]
                else:
                    contagens = contagens_float
                nos.append([-1, -1, -1, 0.0, contagens])
            else:
                nos.append(
                    [
                        esquerda,
                        direita,
                        int(arvore.feature[i]),
                        float(arvore.threshold[i]),
                        None,
                    ]
                )
        arvores.append(nos)
    vocabulario = {str(termo): int(indice) for termo, indice in tfidf.vocabulary_.items()}
    return {
        "classes": [str(c) for c in pipe.classes_],
        "vocab": vocabulario,
        "idf": [float(v) for v in tfidf.idf_],
        "n_features": len(vocabulario),
        "n_arvores": len(arvores),
        "arvores": arvores,
    }


def hex_para_rgb(cor: str) -> tuple[int, int, int]:
    cor = cor.lstrip("#")
    return tuple(int(cor[i : i + 2], 16) for i in (0, 2, 4))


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
code { font-family: Consolas, "Cascadia Mono", "Courier New", monospace; font-size: .92em; }
h1, h2, h3, h4, .kpi-valor, .aba, .resultado-nome, .etapa-num, .linha-campo button {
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
  font-size: clamp(2.1rem, 4.4vw, 3.2rem);
  line-height: 1.04;
  font-weight: 600;
  letter-spacing: -0.01em;
}
h1 .destaque { color: #f2b56b; }
.subtitulo {
  margin: 0;
  max-width: 64ch;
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
.kpi { padding: 22px 20px 20px; border-right: 1px solid #e1e8f0; min-width: 0; }
.kpi:last-child { border-right: 0; }
.kpi-rotulo { display: block; font-size: .8rem; color: #5a6a7e; margin-bottom: 8px; }
.kpi-valor {
  display: block;
  font-size: clamp(1.85rem, 3.4vw, 2.45rem);
  line-height: 1;
  font-weight: 600;
  color: #12263d;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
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
.aviso p { margin: 0; font-size: .92rem; color: #4a3a22; max-width: 98ch; }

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
  max-width: 58ch;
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
.metodo { margin: 0 0 16px; font-size: .9rem; color: #4b5c70; max-width: 96ch; }

/* Blocos de modelo dentro de cada aba */
.modelo-bloco { margin-top: 24px; }
.modelo-bloco:first-of-type { margin-top: 0; }
.modelo-cabecalho {
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  gap: 16px;
  flex-wrap: wrap;
  margin: 0 0 12px;
  padding-bottom: 10px;
  border-bottom: 1px solid #d3dce6;
}
.modelo-etiqueta { display: block; font-size: .78rem; color: #6b7b8f; margin-bottom: 2px; }
.modelo-cabecalho h3 { margin: 0; font-size: 1.25rem; font-weight: 600; }
.modelo-resumo { font-size: .86rem; color: #4b5c70; }
.modelo-resumo strong { color: #12263d; font-weight: 600; font-variant-numeric: tabular-nums; }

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
.matriz td.celula-erro { box-shadow: inset 0 0 0 1px rgba(160, 62, 34, .28); }
.legenda-matriz { margin: 10px 0 0; font-size: .78rem; color: #6b7b8f; }
.glossario {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 26px;
  margin: 22px 0 0;
  padding-top: 14px;
  border-top: 1px dashed #d3dce6;
  font-size: .8rem;
  color: #5a6a7e;
}
.glossario strong { color: #24384f; font-weight: 600; }
/* Erro encontrado nas frases inéditas */
.erro-analise {
  margin-top: 26px;
  padding: 18px 20px;
  background: #fff8f2;
  border: 1px solid #efd0bd;
  border-left: 5px solid #b5472a;
  border-radius: 2px;
}
.erro-analise h3 { margin: 0 0 8px; font-size: 1.08rem; font-weight: 600; color: #5a2412; }
.erro-frase { margin: 0 0 4px; font-size: .95rem; }
.erro-limpo { margin: 0 0 12px; font-size: .84rem; color: #6b5144; }
.erro-limpo code { background: #f5e6dc; padding: 2px 6px; border-radius: 2px; color: #5a2412; }
.erro-comparacao {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
  margin: 12px 0;
}
.erro-item {
  background: #ffffff;
  border: 1px solid #efd0bd;
  padding: 10px 12px;
  border-radius: 2px;
}
.erro-rotulo { display: block; font-size: .76rem; color: #7a5a4a; margin-bottom: 3px; }
.erro-item p { margin: 0; font-size: .88rem; color: #3c2a22; }
.erro-item p + p { margin-top: 3px; }
.erro-previsto { color: #a03e22; }
.erro-explicacao { margin: 6px 0 0; font-size: .88rem; color: #5a4034; max-width: 96ch; }

/* Base e pipeline */
.base-grade { display: grid; grid-template-columns: 1.05fr .95fr; gap: 30px; align-items: start; }
.base-grade .quadro-titulo { border: 1px solid #d3dce6; }
.base-grade .quadro-titulo + * { margin-top: 0; }
.bloco-base { background: #ffffff; border: 1px solid #d3dce6; border-radius: 2px; padding: 0 16px 12px; margin-bottom: 18px; }
.bloco-base .quadro-titulo { margin: 0 -16px 3px; border: 0; border-bottom: 1px solid #e1e8f0; }
.dist-item { padding: 11px 0; border-bottom: 1px dashed #dfe6ee; }
.dist-item:last-child { border-bottom: 0; }
.dist-topo {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 12px;
  font-size: .9rem;
  margin-bottom: 6px;
  flex-wrap: wrap;
}
.dist-nome { display: flex; align-items: center; gap: 8px; font-weight: 600; }
.dist-numeros { color: #5a6a7e; font-size: .82rem; white-space: nowrap; }
.dist-numeros strong { color: #142033; font-weight: 600; }
.barra-total { height: 9px; background: #e8eef4; border-radius: 2px; overflow: hidden; }
.barra-total span { display: block; height: 100%; border-radius: 2px; }
.dist-rodape {
  display: flex;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
  margin-top: 12px;
  font-size: .82rem;
  color: #5a6a7e;
}
.nota-base { margin: 12px 0 0; font-size: .84rem; color: #5a6a7e; max-width: 92ch; }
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
.quadro-relacao { margin-top: 22px; }
.tabela-relacao td, .tabela-relacao th { padding: 9px 12px; }
.tabela-relacao .num { text-align: right; font-variant-numeric: tabular-nums; }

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
.simulador-intro { margin: 0 0 22px; color: #b9cbe0; max-width: 78ch; font-size: .93rem; }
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
.resultado-modelos {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px;
}
.resultado-bloco {
  background: #ffffff;
  border: 1px solid #e1e8f0;
  border-top: 4px solid var(--cor-bloco, #e08a2e);
  border-radius: 2px;
  padding: 14px 16px 13px;
  min-width: 0;
}
.resultado-rotulo { display: block; font-size: .78rem; color: #5a6a7e; margin-bottom: 4px; }
.resultado-nome {
  display: block;
  font-size: clamp(1.35rem, 2.6vw, 1.75rem);
  font-weight: 600;
  line-height: 1.12;
  color: var(--cor-bloco, #12263d);
  margin-bottom: 6px;
  overflow-wrap: anywhere;
}
.resultado-confianca-linha { font-size: .82rem; color: #5a6a7e; }
.resultado-confianca-linha strong { font-size: 1.02rem; font-weight: 600; color: #12263d; font-variant-numeric: tabular-nums; }
.resultado-acao { margin: 14px 0 0; font-size: .88rem; color: #4b5c70; }
.resultado-acao strong { color: #142033; }
.resultado-vazio { margin: 0; font-size: .92rem; color: #5a6a7e; }
.prob-grupos {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 22px;
  margin-top: 20px;
}
.prob-grupo { min-width: 0; }
.prob-grupo h4 { margin: 0 0 8px; font-size: .84rem; font-weight: 600; color: #4b5c70; }
.probabilidades { display: grid; gap: 8px; }
.prob-item {
  display: grid;
  grid-template-columns: 128px minmax(0, 1fr) 54px;
  align-items: center;
  gap: 9px;
  font-size: .84rem;
}
.prob-nome { font-weight: 600; display: flex; align-items: center; gap: 7px; min-width: 0; }
.prob-nome .ponto { width: 8px; height: 8px; }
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
.texto-limpo { margin: 10px 0 0; font-size: .78rem; color: #6b7b8f; }
.texto-limpo code { background: #e7eef6; padding: 2px 6px; border-radius: 2px; color: #24384f; overflow-wrap: anywhere; }
.nota-aproximacao {
  margin: 12px 0 0;
  padding: 9px 11px;
  background: #fff8ec;
  border: 1px solid #efd5a8;
  color: #5a4221;
  font-size: .8rem;
  border-radius: 2px;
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
.simulador-nota { margin: 18px 0 0; font-size: .78rem; color: #8fa6c0; max-width: 88ch; }

/* Comparativo entre os modelos */
.comparativo-cartoes {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 18px;
  margin-bottom: 18px;
}
.comparativo-card {
  background: #ffffff;
  border: 1px solid #d3dce6;
  border-top: 4px solid var(--cor-modelo);
  border-radius: 2px;
  padding: 16px 18px;
  min-width: 0;
}
.comparativo-card-cat { --cor-modelo: #2b6cb0; }
.comparativo-card-resp { --cor-modelo: #6b46c1; }
.comparativo-etiqueta {
  display: inline-block;
  font-size: .78rem;
  font-weight: 600;
  color: var(--cor-modelo);
  margin-bottom: 4px;
}
.comparativo-card h3 { margin: 0 0 6px; font-size: 1.15rem; font-weight: 600; }
.comparativo-card p { margin: 0; font-size: .86rem; color: #4b5c70; }
.comparativo-tags { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
.tag-modelo {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 8px;
  background: #f4f7fa;
  border: 1px solid #e1e8f0;
  border-radius: 2px;
  font-size: .78rem;
  color: #33465c;
  white-space: nowrap;
}
.comparativo-metricas {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
  margin: 14px 0 0;
}
.comparativo-metricas div {
  background: #f7f9fb;
  border-left: 3px solid var(--cor-modelo);
  padding: 9px 11px;
  min-width: 0;
}
.comparativo-metricas dt { margin: 0; font-size: .74rem; color: #5a6a7e; }
.comparativo-metricas dd {
  margin: 2px 0 0;
  font-size: 1.22rem;
  font-weight: 600;
  color: #12263d;
  font-variant-numeric: tabular-nums;
  line-height: 1.2;
}
.comparativo-metricas dd small {
  display: block;
  margin-top: 2px;
  font-size: .74rem;
  font-weight: 400;
  color: #5a6a7e;
}
.secao-comparativo .quadro + .quadro { margin-top: 18px; }
.tabela-comparativa { width: 100%; border-collapse: collapse; font-size: .88rem; }
.tabela-comparativa th, .tabela-comparativa td {
  padding: 10px 14px;
  text-align: left;
  vertical-align: top;
  border-bottom: 1px solid #e8eef4;
}
.tabela-comparativa thead th {
  font-size: .76rem;
  font-weight: 600;
  color: #5a6a7e;
  background: #fbfcfd;
}
.tabela-comparativa thead th:nth-child(2) { color: #2b6cb0; }
.tabela-comparativa thead th:nth-child(3) { color: #6b46c1; }
.tabela-comparativa tbody th { width: 24%; font-weight: 600; color: #33465c; }
.tabela-comparativa tbody td { width: 38%; color: #24384f; }
.tabela-comparativa tbody tr:last-child th, .tabela-comparativa tbody tr:last-child td { border-bottom: 0; }
.tabela-exemplos tbody th { width: 46%; font-weight: 500; color: #24384f; }
.tabela-exemplos tbody td { width: 27%; white-space: nowrap; }
.tabela-exemplos tbody td .ponto { margin-right: 6px; }
.comparativo-nota {
  margin: 0;
  padding: 11px 16px 13px;
  border-top: 1px dashed #dfe6ee;
  font-size: .82rem;
  color: #6b7b8f;
}
.comparativo-explicacao { margin: 0 0 14px; font-size: .88rem; color: #4b5c70; max-width: 96ch; }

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
  .resultado-modelos, .prob-grupos, .erro-comparacao, .comparativo-cartoes { grid-template-columns: 1fr; }
  .prob-item { grid-template-columns: 140px minmax(0, 1fr) 54px; }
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
  .tabela-comparativa { min-width: 620px; font-size: .8rem; }
  .tabela-comparativa th, .tabela-comparativa td { padding: 8px 10px; }
  .comparativo-card { padding: 14px 15px; }
  .comparativo-metricas dd { font-size: 1.12rem; }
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
  .resultado { padding: 18px 16px; }
  .prob-item { grid-template-columns: 118px minmax(0, 1fr) 50px; gap: 7px; font-size: .8rem; }
  .aviso { grid-template-columns: 1fr; }
  .modelo-cabecalho { align-items: flex-start; }
}
@media (prefers-reduced-motion: reduce) {
  * { transition: none !important; scroll-behavior: auto !important; }
}
@media print {
  body { background: #ffffff; }
  .pagina { box-shadow: none; max-width: none; }
  .simulador { background: #ffffff; color: #142033; border: 1px solid #d3dce6; }
  .simulador-intro, .simulador-nota { color: #4b5c70; }
  .campo-simulador label, .exemplos { color: #4b5c70; }
  .exemplo { color: #142033; border-color: #c5d1df; }
}
"""
# __FIM_CSS__

JS = r"""
(function () {
  "use strict";

  var DADOS = JSON.parse(document.getElementById("dados-relatorio").textContent);
  var PRE = DADOS.preprocessamento;
  var MODELOS = DADOS.modelos;
  var CORES_CAT = DADOS.cores_categorias;
  var CORES_RESP = DADOS.cores_responsaveis;

  // --- Abas de avaliação ---
  var abas = Array.prototype.slice.call(document.querySelectorAll(".aba"));
  var paineis = Array.prototype.slice.call(document.querySelectorAll(".painel-avaliacao"));

  function ativarAba(botao) {
    abas.forEach(function (outro) {
      var ativo = outro === botao;
      outro.classList.toggle("ativa", ativo);
      outro.setAttribute("aria-selected", ativo ? "true" : "false");
    });
    paineis.forEach(function (painel) {
      painel.hidden = painel.id !== botao.getAttribute("data-painel");
    });
  }

  abas.forEach(function (botao, indice) {
    botao.addEventListener("click", function () { ativarAba(botao); });
    botao.addEventListener("keydown", function (evento) {
      var destino = null;
      if (evento.key === "ArrowRight") destino = abas[(indice + 1) % abas.length];
      else if (evento.key === "ArrowLeft") destino = abas[(indice - 1 + abas.length) % abas.length];
      else if (evento.key === "Home") destino = abas[0];
      else if (evento.key === "End") destino = abas[abas.length - 1];
      if (destino) {
        evento.preventDefault();
        ativarAba(destino);
        destino.focus();
      }
    });
  });

  // --- Funções auxiliares ---
  function escaparHtml(texto) {
    return String(texto).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  function possui(obj, chave) {
    return Object.prototype.hasOwnProperty.call(obj, chave);
  }

  function formatarPct(valor) {
    var texto = Number(valor).toFixed(1);
    if (texto.slice(-2) === ".0") texto = texto.slice(0, -2);
    return texto.replace(".", ",") + "%";
  }

  function tokensBrutos(texto) {
    return String(texto).toLowerCase().match(/[\p{L}\p{N}_]+(?:-[\p{L}\p{N}_]+)*/gu) || [];
  }

  function termosDoTexto(processado) {
    return String(processado).toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) || [];
  }

  function termoConhecido(termo) {
    return possui(MODELOS.categoria.vocab, termo) || possui(MODELOS.responsavel.vocab, termo);
  }

  // --- Limpeza do texto (mesmo resultado do spaCy para as frases da base) ---
  function prepararTexto(texto) {
    var brutos = tokensBrutos(texto);
    var chave = brutos.join(" ");
    if (possui(PRE.frases, chave)) {
      var frase = PRE.frases[chave];
      return {
        processado: frase.p,
        palavras: frase.t.map(function (par) {
          return { bruto: par[0], lema: par[1] };
        }),
        conhecida: true
      };
    }
    var palavras = brutos.map(function (bruto) {
      return {
        bruto: bruto,
        lema: possui(PRE.lemas, bruto) ? PRE.lemas[bruto] : bruto
      };
    });
    return {
      processado: palavras.map(function (p) { return p.lema; }).join(" "),
      palavras: palavras,
      conhecida: false
    };
  }

  function reconhecerPalavras(palavras) {
    var vistas = {};
    var lista = [];
    palavras.forEach(function (p) {
      if (vistas[p.bruto]) return;
      var termos = termosDoTexto(p.lema).filter(termoConhecido);
      if (termos.length) {
        vistas[p.bruto] = true;
        lista.push({ original: p.bruto, termos: termos });
      }
    });
    return lista;
  }

  // --- TF-IDF + Random Forest no navegador ---
  function calcularVetor(modelo, processado) {
    var contagem = new Map();
    termosDoTexto(processado).forEach(function (termo) {
      if (possui(modelo.vocab, termo)) {
        contagem.set(termo, (contagem.get(termo) || 0) + 1);
      }
    });
    var vetor = new Float64Array(modelo.n_features);
    var somaQuadrados = 0;
    contagem.forEach(function (quantidade, termo) {
      var indice = modelo.vocab[termo];
      var peso = quantidade * modelo.idf[indice];
      vetor[indice] = peso;
      somaQuadrados += peso * peso;
    });
    if (somaQuadrados > 0) {
      var norma = Math.sqrt(somaQuadrados);
      for (var i = 0; i < vetor.length; i++) vetor[i] /= norma;
    }
    return vetor;
  }

  function preverComModelo(modelo, vetor) {
    var nClasses = modelo.classes.length;
    var probs = new Array(nClasses);
    for (var c = 0; c < nClasses; c++) probs[c] = 0;
    var arvores = modelo.arvores;
    for (var a = 0; a < arvores.length; a++) {
      var arvore = arvores[a];
      var no = 0;
      while (arvore[no][0] !== -1) {
        var info = arvore[no];
        no = vetor[info[2]] <= info[3] ? info[0] : info[1];
      }
      var contagens = arvore[no][4];
      var total = 0;
      for (c = 0; c < contagens.length; c++) total += contagens[c];
      if (total > 0) {
        for (c = 0; c < nClasses; c++) probs[c] += contagens[c] / total;
      }
    }
    for (c = 0; c < nClasses; c++) probs[c] /= arvores.length;
    var melhor = 0;
    for (c = 1; c < nClasses; c++) {
      if (probs[c] > probs[melhor]) melhor = c;
    }
    return {
      classe: modelo.classes[melhor],
      indice: melhor,
      confianca: probs[melhor] * 100,
      probabilidades: probs
    };
  }

  function prever(texto) {
    var preparado = prepararTexto(texto);
    var vetorCategoria = calcularVetor(MODELOS.categoria, preparado.processado);
    var vetorResponsavel = calcularVetor(MODELOS.responsavel, preparado.processado);
    var categoria = preverComModelo(MODELOS.categoria, vetorCategoria);
    var responsavel = preverComModelo(MODELOS.responsavel, vetorResponsavel);
    return {
      preparado: preparado,
      categoria: categoria,
      responsavel: responsavel,
      reconhecidas: reconhecerPalavras(preparado.palavras),
      acao: DADOS.acoes[categoria.classe] || "Triagem manual necessária."
    };
  }

  // --- Renderização do resultado ---
  function htmlBlocoResultado(rotulo, classe, confianca, cor) {
    return (
      '<div class="resultado-bloco" style="--cor-bloco:' + escaparHtml(cor) + '">' +
        '<span class="resultado-rotulo">' + escaparHtml(rotulo) + "</span>" +
        '<span class="resultado-nome">' + escaparHtml(classe) + "</span>" +
        '<span class="resultado-confianca-linha"><strong>' + formatarPct(confianca) + "</strong> de confiança</span>" +
      "</div>"
    );
  }

  function htmlBarras(modelo, resultadoModelo, cores) {
    return modelo.classes.map(function (nome, i) {
      var pct = resultadoModelo.probabilidades[i] * 100;
      var cor = cores[nome] || "#5a6a7e";
      return (
        '<div class="prob-item">' +
          '<span class="prob-nome"><span class="ponto" style="background:' + escaparHtml(cor) + '"></span>' + escaparHtml(nome) + "</span>" +
          '<span class="prob-trilha"><span style="width:' + pct.toFixed(2) + "%;background:" + escaparHtml(cor) + '"></span></span>' +
          '<span class="prob-valor">' + formatarPct(pct) + "</span>" +
        "</div>"
      );
    }).join("");
  }

  function renderizarResultado(resultado) {
    var caixa = document.getElementById("resultado");
    var corCategoria = CORES_CAT[resultado.categoria.classe] || "#e08a2e";
    var corResponsavel = CORES_RESP[resultado.responsavel.classe] || "#12263d";
    caixa.style.setProperty("--cor-categoria", corCategoria);

    var html =
      '<div class="resultado-modelos">' +
        htmlBlocoResultado("Categoria prevista", resultado.categoria.classe, resultado.categoria.confianca, corCategoria) +
        htmlBlocoResultado("Responsável previsto", resultado.responsavel.classe, resultado.responsavel.confianca, corResponsavel) +
      "</div>" +
      '<p class="resultado-acao">Sugestão de encaminhamento: <strong>' + escaparHtml(resultado.responsavel.classe) +
      "</strong>. " + escaparHtml(resultado.acao) + "</p>";

    var semPalavras = resultado.reconhecidas.length === 0;
    if (semPalavras) {
      html +=
        '<div class="alerta-vazio">Nenhuma palavra deste texto foi encontrada no vocabulário dos modelos. ' +
        "As respostas abaixo refletem apenas o que é mais comum na base e não devem ser usadas como triagem.</div>";
    } else if (!resultado.preparado.conhecida) {
      html +=
        '<div class="nota-aproximacao">Frase nova, fora das 94 frases da base: a limpeza das palavras foi aproximada. ' +
        "Para as frases da base, o simulador reproduz o resultado do Python.</div>";
    }

    var barrasCategoria = htmlBarras(MODELOS.categoria, resultado.categoria, CORES_CAT);
    var barrasResponsavel = htmlBarras(MODELOS.responsavel, resultado.responsavel, CORES_RESP);
    html +=
      '<div class="prob-grupos">' +
        '<div class="prob-grupo"><h4>Probabilidade por categoria</h4><div class="probabilidades">' + barrasCategoria + "</div></div>" +
        '<div class="prob-grupo"><h4>Probabilidade por responsável</h4><div class="probabilidades">' + barrasResponsavel + "</div></div>" +
      "</div>";

    if (!semPalavras) {
      var chips = resultado.reconhecidas.map(function (item) {
        return (
          '<span class="chip" title="Termo usado pelo modelo: ' + escaparHtml(item.termos.join(", ")) + '">' +
          escaparHtml(item.original) + "</span>"
        );
      }).join("");
      html += '<div class="palavras"><span>Palavras reconhecidas:</span>' + chips + "</div>";
    }
    html += '<p class="texto-limpo">Texto após a limpeza: <code>' + escaparHtml(resultado.preparado.processado) + "</code></p>";

    caixa.innerHTML = html;
    caixa.hidden = false;
  }

  // --- Formulário e exemplos ---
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
  window.__prepararTexto = prepararTexto;
})();
"""
# __FIM_JS__

PAGINA_BASE = r"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Desempenho dos modelos · Triagem de chamados</title>
<style>
@@CSS@@
</style>
</head>
<body>
<div class="pagina">
  <header class="topo">
    <div class="topo-trilha">
      <span>Programação em IA · Aula 03</span>
      <span>PLN · Atividade A03</span>
    </div>
    <div class="topo-corpo">
      <div>
        <h1>Desempenho dos modelos de <span class="destaque">triagem de chamados</span></h1>
        <p class="subtitulo">Avaliação gerada em @@DATA_GERACAO@@ a partir de <code>modelo_categoria.pkl</code>, <code>modelo_responsavel.pkl</code> e <code>dataset_chamados_com_responsavel.csv</code>. Role a página para ver as notas, a distribuição da base e testar os dois modelos no simulador.</p>
      </div>
      <div class="selo">
        <span class="selo-ponto" aria-hidden="true"></span>
        <div>
          <strong>Modelos de categoria e responsável</strong>
          <span>TF-IDF + Random Forest · @@TERMOS_SELO@@</span>
        </div>
      </div>
    </div>
  </header>

  <main class="conteudo">
    <div class="faixa-kpis">
@@KPIS_HTML@@
    </div>

    <aside class="aviso" aria-label="Aviso sobre a interpretação dos resultados">
      <span class="aviso-sinal" aria-hidden="true">!</span>
      <div>
        <h2>Por que o teste de 20% dá 100% — e o que as frases inéditas revelam</h2>
        <p>@@AVISO_TEXTO@@</p>
      </div>
    </aside>

    <section class="secao secao-comparativo" aria-labelledby="titulo-comparativo">
      <div class="secao-cabecalho">
        <h2 id="titulo-comparativo">Comparativo entre os modelos</h2>
        <p>Os dois recebem o mesmo chamado e usam a mesma receita, mas respondem a perguntas diferentes.</p>
      </div>
@@COMPARATIVO@@
    </section>

    <section class="secao" aria-labelledby="titulo-avaliacoes">
      <div class="secao-cabecalho">
        <h2 id="titulo-avaliacoes">Duas formas de avaliar</h2>
        <p>As notas vão de 0% a 100% e foram calculadas sobre chamados que os modelos não viram durante o treino.</p>
      </div>

      <div class="abas" role="tablist" aria-label="Formas de avaliação">
        <button class="aba ativa" type="button" role="tab" id="aba-teste" aria-selected="true" aria-controls="painel-teste" data-painel="painel-teste">
          Teste com 20% <span>600 chamados</span>
        </button>
        <button class="aba" type="button" role="tab" id="aba-unicos" aria-selected="false" aria-controls="painel-unicos" data-painel="painel-unicos">
          Frases inéditas <span>19 frases</span>
        </button>
      </div>

      <div class="painel-avaliacao" id="painel-teste" role="tabpanel" aria-labelledby="aba-teste">
        <p class="metodo">Os modelos salvos em <code>modelo_categoria.pkl</code> e <code>modelo_responsavel.pkl</code> foram avaliados nos 600 chamados separados para teste (20% da base, com divisão estratificada pela resposta de cada modelo e semente fixa 42). Cada modelo usa TF-IDF + Random Forest.</p>
@@BLOCO_TESTE@@
      </div>

      <div class="painel-avaliacao" id="painel-unicos" role="tabpanel" aria-labelledby="aba-unicos" hidden>
        <p class="metodo">A base foi reduzida a 94 frases diferentes, sem repetir. Para cada resposta, um modelo novo com a mesma receita foi treinado com 75 frases e testado em 19 frases que nunca viu, com divisão estratificada pela combinação categoria + responsável e semente fixa 42. Os arquivos <code>.pkl</code> salvos não foram alterados.</p>
@@BLOCO_UNICOS@@
      </div>

      <p class="glossario">
        <span><strong>Precisão</strong> — quando o modelo diz que é de uma classe, com que frequência acerta.</span>
        <span><strong>Recall</strong> — de todos os chamados de uma classe, quantos o modelo encontrou.</span>
        <span><strong>F1</strong> — equilíbrio entre precisão e recall.</span>
        <span><strong>Matriz de confusão</strong> — linhas: resposta real; colunas: resposta prevista; a diagonal são os acertos.</span>
      </p>
    </section>

    <section class="secao" aria-labelledby="titulo-base">
      <div class="secao-cabecalho">
        <h2 id="titulo-base">A base e o caminho dos modelos</h2>
        <p>De onde vêm os números e como o texto vira categoria e responsável.</p>
      </div>
      <div class="base-grade">
        <div>
          <div class="bloco-base">
            <h3 class="quadro-titulo">Chamados por categoria</h3>
@@DIST_CATEGORIAS@@
            <div class="dist-rodape">
              <span>@@TOTAL_CHAMADOS@@ chamados no total</span>
              <span>@@N_UNICOS@@ frases diferentes · repetição média de @@REPETICAO@@x</span>
            </div>
          </div>
          <div class="bloco-base">
            <h3 class="quadro-titulo">Chamados por responsável</h3>
@@DIST_RESPONSAVEIS@@
          </div>
        </div>
        <div>
          <h3 class="quadro-titulo" style="border:1px solid #d3dce6;margin-bottom:12px">Do texto às duas respostas</h3>
          <ol class="etapas">
            <li class="etapa">
              <span class="etapa-num" aria-hidden="true">1</span>
              <div><strong>Limpeza com spaCy</strong><p>Separa as palavras, tira a pontuação, deixa tudo em minúsculas e reduz cada palavra à sua forma de dicionário (ex.: “superaquecendo” vira “superaquecer”).</p></div>
            </li>
            <li class="etapa">
              <span class="etapa-num" aria-hidden="true">2</span>
              <div><strong>TF-IDF</strong><p>Transforma o texto limpo em números. Palavras raras e informativas pesam mais; palavras repetidas em muitos chamados pesam menos.</p></div>
            </li>
            <li class="etapa">
              <span class="etapa-num" aria-hidden="true">3</span>
              <div><strong>Random Forest</strong><p>Cada modelo tem @@N_ARVORES@@ árvores de decisão. Cada árvore dá um palpite e a floresta combina os votos para calcular as probabilidades.</p></div>
            </li>
            <li class="etapa">
              <span class="etapa-num" aria-hidden="true">4</span>
              <div><strong>Duas respostas</strong><p>O mesmo texto limpo alimenta dois modelos separados: um devolve a categoria do chamado e o outro indica o responsável mais provável.</p></div>
            </li>
          </ol>
          <div class="quadro quadro-relacao">
            <h3 class="quadro-titulo">Categoria e responsável na base</h3>
            <div class="tabela-area">
@@TABELA_RELACAO@@
            </div>
          </div>
          <p class="nota-base">Em Software, o responsável muda conforme o programa: Eduardo Costa cuida de Teams, Excel e Photoshop; Diego Santos cuida de Docker Desktop e VS Code. Por isso o modelo de responsável precisa aprender mais do que a categoria.</p>
        </div>
      </div>
    </section>

    <section class="simulador" id="simulador" aria-labelledby="titulo-simulador">
      <h2 id="titulo-simulador">Teste os dois modelos com um chamado</h2>
      <p class="simulador-intro">Digite um problema em poucas palavras. O cálculo acontece dentro desta página, sem internet: o texto é limpo, vira números pelo TF-IDF e passa pelas @@N_ARVORES@@ árvores de cada Random Forest.</p>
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
        <button type="button" class="exemplo" data-texto="Alta latência na rota do firewall">Frase do erro: latência no firewall</button>
      </div>
      <div id="resultado" class="resultado" aria-live="polite" hidden></div>
      <p class="simulador-nota">O simulador roda os modelos salvos no próprio navegador: o TF-IDF usa os mesmos termos e pesos do Python, percorre as @@N_ARVORES@@ árvores de cada Random Forest e tira a média das probabilidades das folhas. Para as 94 frases da base, a limpeza do texto é exatamente a do spaCy; em frases novas, palavras desconhecidas entram em minúsculas e a lematização pode variar. A confiança é a média de probabilidade das árvores — não é uma garantia de acerto. Como os modelos salvos foram treinados com a base inteira, já conhecem as 94 frases: por isso “Alta latência na rota do firewall” aparece correta aqui, embora tenha sido o único erro no teste de frases inéditas, feito com modelos treinados em 75 frases.</p>
    </section>

    <footer class="rodape">
      <span>Gerado por <code>gerar_relatorio_atividade.py</code> em @@DATA_GERACAO@@.</span>
      <span>Fontes: <code>dataset_chamados_com_responsavel.csv</code>, <code>modelo_categoria.pkl</code> e <code>modelo_responsavel.pkl</code> · página funciona offline.</span>
    </footer>
  </main>
</div>
<script id="dados-relatorio" type="application/json">@@DADOS_JSON@@</script>
<script>
@@JS@@
</script>
</body>
</html>
"""
# __FIM_PAGINA__


def render_kpi(rotulo: str, valor: str, nota: str, classe: str = "") -> str:
    return (
        '<div class="kpi">\n'
        f'  <span class="kpi-rotulo">{esc(rotulo)}</span>\n'
        f'  <span class="kpi-valor {classe}">{esc(valor)}</span>\n'
        f'  <p class="kpi-nota">{esc(nota)}</p>\n'
        "</div>"
    )


def resumo_acuracias(aval_cat: dict, aval_resp: dict) -> str:
    p_cat = fmt_pct(aval_cat["acuracia"])
    p_resp = fmt_pct(aval_resp["acuracia"])
    if abs(aval_cat["acuracia"] - aval_resp["acuracia"]) < 1e-9:
        return f"{p_cat} nos dois modelos"
    return f"{p_cat} na categoria e {p_resp} no responsável"


def render_tabela_metricas(avaliacao: dict, rotulo_classe: str, cores: dict) -> str:
    linhas = []
    for item in avaliacao["metricas"]:
        classe = item["classe"]
        cor = cores.get(classe, "#5a6a7e")
        f1 = float(item["f1"])
        linhas.append(
            "            <tr>\n"
            f'              <th scope="row"><span class="ponto" style="background:{cor}"></span>{esc(classe)}</th>\n'
            f'              <td class="valor-metrica">{fmt_metrica(item["precisao"])}</td>\n'
            f'              <td class="valor-metrica">{fmt_metrica(item["recall"])}</td>\n'
            "              <td>\n"
            f'                <span class="valor-metrica">{fmt_metrica(f1)}</span>\n'
            f'                <span class="barra-mini" aria-hidden="true"><span style="width:{max(0.0, min(100.0, f1 * 100)):.1f}%;background:{cor}"></span></span>\n'
            "              </td>\n"
            f'              <td class="num">{fmt_num(item["suporte"])}</td>\n'
            "            </tr>"
        )
    return (
        '<table class="tabela-metricas">\n'
        "        <thead>\n"
        "          <tr>\n"
        f'            <th scope="col">{esc(rotulo_classe.capitalize())}</th>\n'
        '            <th scope="col">Precisão</th>\n'
        '            <th scope="col">Recall</th>\n'
        '            <th scope="col">F1</th>\n'
        '            <th scope="col" class="num">Chamados</th>\n'
        "          </tr>\n"
        "        </thead>\n"
        "        <tbody>\n" + "\n".join(linhas) + "\n        </tbody>\n      </table>"
    )


def render_matriz(avaliacao: dict, cores: dict) -> str:
    classes = avaliacao["classes"]
    matriz = avaliacao["matriz"]
    maximo = max((max(linha) for linha in matriz), default=1) or 1
    cabecalho = "".join(f'<th scope="col">{esc(c)}</th>' for c in classes)
    linhas = []
    for i, classe_linha in enumerate(classes):
        cor = cores.get(classe_linha, "#2b6cb0")
        r, g, b = hex_para_rgb(cor)
        celulas = [
            f'<th scope="row"><span class="ponto" style="background:{cor}"></span>{esc(classe_linha)}</th>'
        ]
        for j, classe_coluna in enumerate(classes):
            valor = int(matriz[i][j])
            titulo = (
                f"Real: {classe_linha} · Previsto: {classe_coluna} · {fmt_num(valor)} chamado(s)"
            )
            if i == j:
                if valor == 0:
                    estilo = "background:#f1f5f9;color:#8b99aa"
                else:
                    alpha = 0.18 + 0.76 * (valor / maximo)
                    cor_texto = "#ffffff" if alpha >= 0.55 else "#142033"
                    estilo = f"background:rgba({r}, {g}, {b}, {alpha:.2f});color:{cor_texto}"
                classe_css = "celula-diagonal"
            elif valor > 0:
                estilo = "background:#f7ddd2;color:#8a2f18"
                classe_css = "celula-erro"
            else:
                estilo = "background:#fbfcfd;color:#aebbc9"
                classe_css = "celula-zero"
            celulas.append(
                f'<td class="{classe_css}" style="{estilo}" title="{esc(titulo)}">{fmt_num(valor)}</td>'
            )
        linhas.append("          <tr>" + "".join(celulas) + "</tr>")
    return (
        '<table class="matriz">\n'
        "        <thead>\n"
        f'          <tr><th scope="col">Real / Previsto</th>{cabecalho}</tr>\n'
        "        </thead>\n"
        "        <tbody>\n" + "\n".join(linhas) + "\n        </tbody>\n      </table>"
    )


def render_bloco_modelo(
    etiqueta: str,
    titulo: str,
    avaliacao: dict,
    cores: dict,
    rotulo_classe: str,
    legenda: str,
) -> str:
    acuracia = fmt_pct(avaliacao["acuracia"])
    acertos = fmt_num(avaliacao["acertos"])
    total = fmt_num(avaliacao["total"])
    tabela = render_tabela_metricas(avaliacao, rotulo_classe, cores)
    matriz = render_matriz(avaliacao, cores)
    return (
        '<div class="modelo-bloco">\n'
        '  <div class="modelo-cabecalho">\n'
        "    <div>\n"
        f'      <span class="modelo-etiqueta">{esc(etiqueta)}</span>\n'
        f"      <h3>{esc(titulo)}</h3>\n"
        "    </div>\n"
        f'    <div class="modelo-resumo">Acurácia de <strong>{acuracia}</strong> · {acertos} de {total} acertos</div>\n'
        "  </div>\n"
        '  <div class="avaliacao-grade">\n'
        '    <div class="quadro">\n'
        f'      <h3 class="quadro-titulo">Notas por {esc(rotulo_classe)}</h3>\n'
        '      <div class="tabela-area">\n'
        f"      {tabela}\n"
        "      </div>\n"
        "    </div>\n"
        '    <div class="quadro">\n'
        f'      <h3 class="quadro-titulo">Matriz de confusão · {esc(rotulo_classe)}</h3>\n'
        '      <div class="matriz-area">\n'
        f"      {matriz}\n"
        f'      <p class="legenda-matriz">{esc(legenda)}</p>\n'
        "      </div>\n"
        "    </div>\n"
        "  </div>\n"
        "</div>"
    )


def render_erros_ineditos(
    erros_cat: list[dict], erros_resp: list[dict], n_treino: int, n_teste: int
) -> str:
    grupos: dict[str, dict] = {}
    for tipo, erros in (("categoria", erros_cat), ("responsavel", erros_resp)):
        for erro in erros:
            chave = erro["processado"]
            grupo = grupos.setdefault(
                chave,
                {
                    "bruto": erro["bruto"],
                    "processado": chave,
                    "categoria": None,
                    "responsavel": None,
                },
            )
            grupo[tipo] = erro

    if not grupos:
        return (
            '<div class="erro-analise">\n'
            "  <h3>Nenhum erro nas frases inéditas</h3>\n"
            '  <p class="erro-explicacao">Os dois modelos acertaram todas as frases que nunca viram.</p>\n'
            "</div>"
        )

    blocos = []
    for grupo in grupos.values():
        comparacoes = []
        if grupo["categoria"] is not None:
            e = grupo["categoria"]
            comparacoes.append(
                '<div class="erro-item"><span class="erro-rotulo">Categoria</span>'
                f"<p>Real: <strong>{esc(e['real'])}</strong></p>"
                f'<p>Previsto: <strong class="erro-previsto">{esc(e["previsto"])}</strong></p></div>'
            )
        if grupo["responsavel"] is not None:
            e = grupo["responsavel"]
            comparacoes.append(
                '<div class="erro-item"><span class="erro-rotulo">Responsável</span>'
                f"<p>Real: <strong>{esc(e['real'])}</strong></p>"
                f'<p>Previsto: <strong class="erro-previsto">{esc(e["previsto"])}</strong></p></div>'
            )
        blocos.append(
            f'<p class="erro-frase"><strong>Chamado:</strong> “{esc(grupo["bruto"])}”</p>\n'
            f'<p class="erro-limpo">Como o texto chegou ao modelo: <code>{esc(grupo["processado"])}</code></p>\n'
            f'<div class="erro-comparacao">{"".join(comparacoes)}</div>'
        )

    pontos = fmt_pct(1 / n_teste).replace("%", "") if n_teste else "0"
    if len(grupos) == 1:
        titulo = "O erro nas frases inéditas"
        sujeito = "A frase acima combina palavras que o modelo não viu juntas no treino"
    else:
        titulo = "Onde os modelos erraram nas frases inéditas"
        sujeito = "As frases acima combinam palavras que o modelo não viu juntas no treino"
    explicacao = (
        f"Na base sem repetição, o treino ficou com {fmt_num(n_treino)} frases. {sujeito}, "
        "então a previsão saiu diferente da resposta real. Como o teste tem apenas "
        f"{fmt_num(n_teste)} frases, cada erro muda a acurácia em {pontos} pontos percentuais — "
        "por isso os números das frases inéditas são um retrato de uma base pequena, "
        "não uma garantia para chamados variados."
    )
    return (
        '<div class="erro-analise">\n'
        f"  <h3>{esc(titulo)}</h3>\n"
        + "\n".join("  " + bloco for bloco in blocos)
        + f'\n  <p class="erro-explicacao">{esc(explicacao)}</p>\n'
        "</div>"
    )


def render_distribuicao(itens: list[tuple[str, int, int]], cores: dict) -> str:
    maximo = max((quantidade for _, quantidade, _ in itens), default=1) or 1
    partes = []
    for nome, quantidade, unicos in itens:
        cor = cores.get(nome, "#5a6a7e")
        largura = quantidade / maximo * 100
        partes.append(
            '<div class="dist-item">\n'
            '  <div class="dist-topo">\n'
            f'    <span class="dist-nome"><span class="ponto" style="background:{cor}"></span>{esc(nome)}</span>\n'
            f'    <span class="dist-numeros"><strong>{fmt_num(quantidade)}</strong> chamados · {fmt_num(unicos)} frases únicas</span>\n'
            "  </div>\n"
            f'  <div class="barra-total" aria-hidden="true"><span style="width:{largura:.1f}%;background:{cor}"></span></div>\n'
            "</div>"
        )
    return "\n".join(partes)


def render_tabela_relacao(df: pd.DataFrame) -> str:
    ordem_cat = list(CORES_CATEGORIAS)
    ordem_resp = list(CORES_RESPONSAVEIS)
    agrupado = df.groupby(["categoria", "responsável"]).size().reset_index(name="qtd")
    itens = [
        (str(linha["categoria"]), str(linha["responsável"]), int(linha["qtd"]))
        for _, linha in agrupado.iterrows()
    ]
    itens.sort(
        key=lambda x: (
            ordem_cat.index(x[0]) if x[0] in ordem_cat else 99,
            ordem_resp.index(x[1]) if x[1] in ordem_resp else 99,
        )
    )
    linhas = []
    for categoria, responsavel, quantidade in itens:
        cor_cat = CORES_CATEGORIAS.get(categoria, "#5a6a7e")
        cor_resp = CORES_RESPONSAVEIS.get(responsavel, "#5a6a7e")
        linhas.append(
            "              <tr>"
            f'<th scope="row"><span class="ponto" style="background:{cor_cat}"></span>{esc(categoria)}</th>'
            f'<td><span class="ponto" style="background:{cor_resp}"></span> {esc(responsavel)}</td>'
            f'<td class="num">{fmt_num(quantidade)}</td>'
            "</tr>"
        )
    return (
        '<table class="tabela-metricas tabela-relacao">\n'
        "        <thead>\n"
        "          <tr>\n"
        '            <th scope="col">Categoria</th>\n'
        '            <th scope="col">Responsável</th>\n'
        '            <th scope="col" class="num">Chamados</th>\n'
        "          </tr>\n"
        "        </thead>\n"
        "        <tbody>\n" + "\n".join(linhas) + "\n        </tbody>\n      </table>"
    )


def resumir_erros(erros: list[dict]) -> str:
    if not erros:
        return "Nenhum erro"
    if len(erros) == 1:
        erro = erros[0]
        return f"1 erro em “{erro['bruto']}”: real {erro['real']} → previsto {erro['previsto']}"
    return f"{len(erros)} erros em frases inéditas"


def render_exemplos_comparativo(
    df: pd.DataFrame, mapa_processado: dict, modelo_cat, modelo_resp
) -> str:
    ordem_cat = list(CORES_CATEGORIAS)
    ordem_resp = list(CORES_RESPONSAVEIS)
    preferidos = {
        ("Acesso", "Ana Souza"): "Esqueci minha senha do Jira",
        ("Hardware", "Bruno Lima"): "Notebook superaquecendo",
        ("Infraestrutura", "Carla Mendes"): "Erro 500 na API de Auth",
        ("Software", "Eduardo Costa"): "O Teams fecha sozinho ao abrir",
        ("Software", "Diego Santos"): "Tela azul ao abrir o Docker Desktop",
    }
    pares = list(dict.fromkeys(zip(df["categoria"].astype(str), df["responsável"].astype(str))))
    pares.sort(
        key=lambda par: (
            ordem_cat.index(par[0]) if par[0] in ordem_cat else 99,
            ordem_resp.index(par[1]) if par[1] in ordem_resp else 99,
        )
    )
    linhas = []
    for categoria, responsavel in pares:
        sub = df[(df["categoria"] == categoria) & (df["responsável"] == responsavel)]
        textos = list(dict.fromkeys(sub["texto"].astype(str).tolist()))
        if not textos:
            continue
        preferido = preferidos.get((categoria, responsavel))
        texto = preferido if preferido in textos else textos[0]
        processado = mapa_processado.get(texto, texto)
        prev_cat = str(modelo_cat.predict([processado])[0])
        prev_resp = str(modelo_resp.predict([processado])[0])
        cor_cat = CORES_CATEGORIAS.get(prev_cat, "#5a6a7e")
        cor_resp = CORES_RESPONSAVEIS.get(prev_resp, "#5a6a7e")
        linhas.append(
            "            <tr>"
            f'<th scope="row">{esc(texto)}</th>'
            f'<td><span class="ponto" style="background:{cor_cat}"></span>{esc(prev_cat)}</td>'
            f'<td><span class="ponto" style="background:{cor_resp}"></span>{esc(prev_resp)}</td>'
            "</tr>"
        )
    return (
        '<table class="tabela-comparativa tabela-exemplos">\n'
        "        <thead>\n"
        "          <tr>\n"
        '            <th scope="col">Chamado</th>\n'
        '            <th scope="col">Categoria prevista</th>\n'
        '            <th scope="col">Responsável previsto</th>\n'
        "          </tr>\n"
        "        </thead>\n"
        "        <tbody>\n" + "\n".join(linhas) + "\n        </tbody>\n      </table>"
    )


def render_comparativo(
    aval_teste_cat: dict,
    aval_teste_resp: dict,
    aval_unico_cat: dict,
    aval_unico_resp: dict,
    erros_unico_cat: list[dict],
    erros_unico_resp: list[dict],
    termos_cat: int,
    termos_resp: int,
    n_arvores_cat: int,
    n_arvores_resp: int,
    exemplos_html: str,
) -> str:
    def tags_das_classes(classes: list[str], cores: dict) -> str:
        return "".join(
            '<span class="tag-modelo">'
            f'<span class="ponto" style="background:{cores.get(nome, "#5a6a7e")}"></span>'
            f"{esc(nome)}</span>"
            for nome in classes
        )

    def card_modelo(
        classe_css: str,
        etiqueta: str,
        pergunta: str,
        descricao: str,
        classes: list[str],
        cores: dict,
        aval_teste: dict,
        aval_unico: dict,
    ) -> str:
        return (
            f'<article class="comparativo-card {classe_css}">\n'
            f'  <span class="comparativo-etiqueta">{esc(etiqueta)}</span>\n'
            f"  <h3>{esc(pergunta)}</h3>\n"
            f"  <p>{descricao}</p>\n"
            f'  <div class="comparativo-tags">{tags_das_classes(classes, cores)}</div>\n'
            '  <dl class="comparativo-metricas">\n'
            "    <div><dt>Teste de 20%</dt>"
            f"<dd>{fmt_pct(aval_teste['acuracia'])}<small>{fmt_num(aval_teste['acertos'])} de {fmt_num(aval_teste['total'])} acertos</small></dd></div>\n"
            "    <div><dt>Frases inéditas</dt>"
            f"<dd>{fmt_pct(aval_unico['acuracia'])}<small>{fmt_num(aval_unico['acertos'])} de {fmt_num(aval_unico['total'])} acertos</small></dd></div>\n"
            "  </dl>\n"
            "</article>"
        )

    def texto_acerto(avaliacao: dict) -> str:
        return (
            f"<strong>{fmt_pct(avaliacao['acuracia'])}</strong> "
            f"({fmt_num(avaliacao['acertos'])} de {fmt_num(avaliacao['total'])} acertos)"
        )

    classes_cat = [str(c) for c in aval_teste_cat["classes"]]
    classes_resp = [str(c) for c in aval_teste_resp["classes"]]
    cartao_cat = card_modelo(
        "comparativo-card-cat",
        "Modelo 1 · Categoria",
        "Qual é a categoria do chamado?",
        f"<strong>{len(classes_cat)} respostas possíveis.</strong> O modelo escolhe uma das categorias da base.",
        classes_cat,
        CORES_CATEGORIAS,
        aval_teste_cat,
        aval_unico_cat,
    )
    cartao_resp = card_modelo(
        "comparativo-card-resp",
        "Modelo 2 · Responsável",
        "Quem é o responsável pelo atendimento?",
        f"<strong>{len(classes_resp)} respostas possíveis.</strong> O modelo indica quem deve atender o chamado.",
        classes_resp,
        CORES_RESPONSAVEIS,
        aval_teste_resp,
        aval_unico_resp,
    )

    linhas_comparativo = [
        (
            "Pergunta que responde",
            "Qual é a categoria do chamado?",
            "Quem é o responsável pelo atendimento?",
        ),
        (
            "Respostas possíveis",
            f"{len(classes_cat)} categorias",
            f"{len(classes_resp)} responsáveis",
        ),
        (
            "Receita usada",
            f"TF-IDF ({fmt_num(termos_cat)} termos) + Random Forest ({fmt_num(n_arvores_cat)} árvores)",
            f"TF-IDF ({fmt_num(termos_resp)} termos) + Random Forest ({fmt_num(n_arvores_resp)} árvores)",
        ),
        (
            "Acurácia no teste de 20%",
            texto_acerto(aval_teste_cat),
            texto_acerto(aval_teste_resp),
        ),
        (
            "Acurácia em frases inéditas",
            texto_acerto(aval_unico_cat),
            texto_acerto(aval_unico_resp),
        ),
        (
            "Erros em frases inéditas",
            esc(resumir_erros(erros_unico_cat)),
            esc(resumir_erros(erros_unico_resp)),
        ),
        (
            "Ponto de atenção",
            "Na base, toda categoria tem um responsável fixo, exceto Software.",
            "Em Software, o responsável muda conforme o programa: Eduardo Costa ou Diego Santos.",
        ),
    ]
    linhas_html = "\n".join(
        "          <tr>"
        f'<th scope="row">{esc(criterio)}</th>'
        f"<td>{celula_cat}</td>"
        f"<td>{celula_resp}</td>"
        "</tr>"
        for criterio, celula_cat, celula_resp in linhas_comparativo
    )
    return (
        '<div class="comparativo-cartoes">\n' + cartao_cat + "\n" + cartao_resp + "\n</div>\n"
        '<div class="quadro">\n'
        '  <h3 class="quadro-titulo">Comparativo lado a lado</h3>\n'
        '  <div class="tabela-area">\n'
        '    <table class="tabela-comparativa">\n'
        "      <thead>\n"
        "        <tr>\n"
        '          <th scope="col">Critério</th>\n'
        '          <th scope="col">Modelo 1 · Categoria</th>\n'
        '          <th scope="col">Modelo 2 · Responsável</th>\n'
        "        </tr>\n"
        "      </thead>\n"
        "      <tbody>\n" + linhas_html + "\n      </tbody>\n"
        "    </table>\n"
        "  </div>\n"
        "</div>\n"
        '<div class="quadro">\n'
        '  <h3 class="quadro-titulo">As duas respostas para o mesmo chamado</h3>\n'
        '  <div class="tabela-area">\n'
        f"    {exemplos_html}\n"
        "  </div>\n"
        '  <p class="comparativo-nota">Exemplos reais da base: cada linha mostra o que o modelo de categoria e o modelo de responsável devolvem para o mesmo chamado. No simulador, qualquer texto novo faz o mesmo caminho.</p>\n'
        "</div>"
    )


# __INICIO_MAIN__


def main() -> None:
    exigir(
        CAMINHO_CSV,
        "Coloque o arquivo dataset_chamados_com_responsavel.csv na pasta atividade.",
    )
    exigir(
        CAMINHO_MODELO_CAT,
        "Rode modelo_creator_atividade.py na pasta atividade para gerar modelo_categoria.pkl.",
    )
    exigir(
        CAMINHO_MODELO_RESP,
        "Rode modelo_creator_atividade.py na pasta atividade para gerar modelo_responsavel.pkl.",
    )

    gerado_em = datetime.now().strftime("%d/%m/%Y às %H:%M")

    print("Carregando a base e o modelo de linguagem (spaCy)...")
    df = pd.read_csv(CAMINHO_CSV)
    colunas_obrigatorias = {"texto", "categoria", "responsável"}
    faltando = colunas_obrigatorias - set(df.columns)
    if faltando:
        raise SystemExit(f"Erro: colunas ausentes no CSV: {', '.join(sorted(faltando))}")
    df = df.dropna(subset=["texto", "categoria", "responsável"]).copy()
    for coluna in ("texto", "categoria", "responsável"):
        df[coluna] = df[coluna].astype(str)

    nlp = spacy.load("pt_core_news_sm")

    print("Limpando as frases únicas e montando o dicionário do simulador...")
    textos_unicos = list(dict.fromkeys(df["texto"].tolist()))
    docs = list(nlp.pipe(textos_unicos))
    mapa_processado: dict[str, str] = {}
    frases_simulador: dict[str, dict] = {}
    contagem_lemas: dict[str, Counter] = defaultdict(Counter)
    for texto, doc in zip(textos_unicos, docs):
        tokens = [(tok.text.lower(), tok.lemma_.lower()) for tok in doc if not tok.is_punct]
        processado = " ".join(lema for _, lema in tokens)
        mapa_processado[texto] = processado
        frases_simulador[chave_frase(texto)] = {
            "p": processado,
            "t": [[bruto, lema] for bruto, lema in tokens],
        }
        for bruto, lema in tokens:
            contagem_lemas[bruto][lema] += 1
    df["texto_preprocessado"] = df["texto"].map(mapa_processado)
    lemas_simulador = {
        bruto: contagem.most_common(1)[0][0] for bruto, contagem in sorted(contagem_lemas.items())
    }

    total_chamados = len(df)
    df_unico = df.drop_duplicates(subset="texto_preprocessado").copy().reset_index(drop=True)
    n_unicos = len(df_unico)
    repeticao = f"{total_chamados / n_unicos:.1f}".replace(".", ",")

    print("Carregando os modelos salvos...")
    modelo_cat = joblib.load(CAMINHO_MODELO_CAT)
    modelo_resp = joblib.load(CAMINHO_MODELO_RESP)

    # --- Avaliação 1: divisão 80/20 usada no treinamento dos modelos salvos ---
    print("Avaliando no teste de 20%...")
    _, X_teste_cat, _, y_teste_cat = train_test_split(
        df["texto_preprocessado"],
        df["categoria"],
        test_size=0.2,
        random_state=42,
        stratify=df["categoria"],
    )
    _, X_teste_resp, _, y_teste_resp = train_test_split(
        df["texto_preprocessado"],
        df["responsável"],
        test_size=0.2,
        random_state=42,
        stratify=df["responsável"],
    )
    pred_cat_teste = modelo_cat.predict(X_teste_cat)
    pred_resp_teste = modelo_resp.predict(X_teste_resp)
    aval_teste_cat = calcular_avaliacao(y_teste_cat, pred_cat_teste, modelo_cat.classes_)
    aval_teste_resp = calcular_avaliacao(y_teste_resp, pred_resp_teste, modelo_resp.classes_)

    # --- Avaliação 2: frases inéditas, com modelos temporários e a mesma receita ---
    print("Avaliando em frases inéditas (treinando modelos temporários)...")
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
    modelo_cat_unico = make_pipeline(TfidfVectorizer(), RandomForestClassifier(random_state=42))
    modelo_resp_unico = make_pipeline(TfidfVectorizer(), RandomForestClassifier(random_state=42))
    modelo_cat_unico.fit(X_treino_unico, y_treino_unico_cat)
    modelo_resp_unico.fit(X_treino_unico, y_treino_unico_resp)
    pred_cat_unico = modelo_cat_unico.predict(X_teste_unico)
    pred_resp_unico = modelo_resp_unico.predict(X_teste_unico)
    aval_unico_cat = calcular_avaliacao(
        y_teste_unico_cat, pred_cat_unico, modelo_cat_unico.classes_
    )
    aval_unico_resp = calcular_avaliacao(
        y_teste_unico_resp, pred_resp_unico, modelo_resp_unico.classes_
    )
    mapa_bruto = dict(zip(df_unico["texto_preprocessado"], df_unico["texto"]))
    erros_unico_cat = listar_erros(X_teste_unico, y_teste_unico_cat, pred_cat_unico, mapa_bruto)
    erros_unico_resp = listar_erros(X_teste_unico, y_teste_unico_resp, pred_resp_unico, mapa_bruto)

    # --- Exportação para o simulador no navegador ---
    print("Exportando o Random Forest para o simulador...")
    modelo_sim_cat = exportar_modelo_simulador(modelo_cat)
    modelo_sim_resp = exportar_modelo_simulador(modelo_resp)
    dados_relatorio = {
        "gerado_em": gerado_em,
        "cores_categorias": CORES_CATEGORIAS,
        "cores_responsaveis": CORES_RESPONSAVEIS,
        "acoes": ACOES,
        "preprocessamento": {
            "frases": frases_simulador,
            "lemas": lemas_simulador,
        },
        "modelos": {
            "categoria": modelo_sim_cat,
            "responsavel": modelo_sim_resp,
        },
    }
    dados_json = json.dumps(dados_relatorio, ensure_ascii=False, separators=(",", ":")).replace(
        "</", "<\\/"
    )

    # --- KPIs, aviso e blocos de avaliação ---
    print("Montando a página HTML...")
    kpis = [
        render_kpi(
            "Acurácia · categoria no teste de 20%",
            fmt_pct(aval_teste_cat["acuracia"]),
            f"{fmt_num(aval_teste_cat['total'])} chamados de teste · {fmt_num(aval_teste_cat['acertos'])} acertos",
            "valor-ok" if aval_teste_cat["acuracia"] >= 1 - 1e-12 else "",
        ),
        render_kpi(
            "Acurácia · responsável no teste de 20%",
            fmt_pct(aval_teste_resp["acuracia"]),
            f"{fmt_num(aval_teste_resp['total'])} chamados de teste · {fmt_num(aval_teste_resp['acertos'])} acertos",
            "valor-ok" if aval_teste_resp["acuracia"] >= 1 - 1e-12 else "",
        ),
        render_kpi(
            "Acurácia · categoria em frases inéditas",
            fmt_pct(aval_unico_cat["acuracia"]),
            f"{fmt_num(aval_unico_cat['total'])} frases nunca vistas · {fmt_num(aval_unico_cat['acertos'])} acertos",
            "",
        ),
        render_kpi(
            "Acurácia · responsável em frases inéditas",
            fmt_pct(aval_unico_resp["acuracia"]),
            f"{fmt_num(aval_unico_resp['total'])} frases nunca vistas · {fmt_num(aval_unico_resp['acertos'])} acertos",
            "",
        ),
    ]
    resumo_holdout = resumo_acuracias(aval_teste_cat, aval_teste_resp)
    resumo_unico = resumo_acuracias(aval_unico_cat, aval_unico_resp)
    pontos_erro = fmt_pct(1 / aval_unico_cat["total"]).replace("%", "")
    aviso_texto = (
        f"A base tem {fmt_num(total_chamados)} chamados, mas só {fmt_num(n_unicos)} frases diferentes — "
        f"cada uma se repete, em média, {repeticao} vezes. No sorteio de 80% para treino e 20% para teste, "
        "as mesmas frases aparecem dos dois lados, por isso a acurácia chega a "
        f"{resumo_holdout} no teste comum. Quando removemos as repetições e testamos "
        f"{fmt_num(aval_unico_cat['total'])} frases nunca vistas, a acurácia fica em {resumo_unico}. "
        f"Como o teste tem apenas {fmt_num(aval_unico_cat['total'])} frases, um único erro muda o resultado "
        f"em {pontos_erro} pontos percentuais. Leia estes números como um retrato desta base, "
        "não como garantia de acerto em chamados reais e variados."
    )

    legenda_cat = (
        "Cada linha é a categoria real do chamado; cada coluna é o que o modelo respondeu. "
        "A diagonal são os acertos."
    )
    legenda_resp = (
        "Cada linha é o responsável real do chamado; cada coluna é o que o modelo respondeu. "
        "A diagonal são os acertos."
    )
    bloco_teste = "\n".join(
        [
            render_bloco_modelo(
                "Modelo 1",
                "Prevê a categoria do chamado",
                aval_teste_cat,
                CORES_CATEGORIAS,
                "categoria",
                legenda_cat,
            ),
            render_bloco_modelo(
                "Modelo 2",
                "Indica o responsável pelo atendimento",
                aval_teste_resp,
                CORES_RESPONSAVEIS,
                "responsável",
                legenda_resp,
            ),
        ]
    )
    bloco_unicos = "\n".join(
        [
            render_bloco_modelo(
                "Modelo 1",
                "Prevê a categoria do chamado",
                aval_unico_cat,
                CORES_CATEGORIAS,
                "categoria",
                legenda_cat,
            ),
            render_bloco_modelo(
                "Modelo 2",
                "Indica o responsável pelo atendimento",
                aval_unico_resp,
                CORES_RESPONSAVEIS,
                "responsável",
                legenda_resp,
            ),
            render_erros_ineditos(
                erros_unico_cat,
                erros_unico_resp,
                len(X_treino_unico),
                len(X_teste_unico),
            ),
        ]
    )

    # --- Distribuições e tabela da base ---
    ordem_cat = list(CORES_CATEGORIAS) + [
        c for c in df["categoria"].unique() if c not in CORES_CATEGORIAS
    ]
    itens_cat = []
    for nome in ordem_cat:
        sub = df[df["categoria"] == nome]
        if len(sub):
            itens_cat.append((nome, len(sub), int(sub["texto_preprocessado"].nunique())))
    ordem_resp = list(CORES_RESPONSAVEIS) + [
        r for r in df["responsável"].unique() if r not in CORES_RESPONSAVEIS
    ]
    itens_resp = []
    for nome in ordem_resp:
        sub = df[df["responsável"] == nome]
        if len(sub):
            itens_resp.append((nome, len(sub), int(sub["texto_preprocessado"].nunique())))

    dist_categorias = render_distribuicao(itens_cat, CORES_CATEGORIAS)
    dist_responsaveis = render_distribuicao(itens_resp, CORES_RESPONSAVEIS)
    tabela_relacao = render_tabela_relacao(df)

    n_arvores_cat = modelo_sim_cat["n_arvores"]
    n_arvores_resp = modelo_sim_resp["n_arvores"]
    n_arvores_texto = (
        str(n_arvores_cat)
        if n_arvores_cat == n_arvores_resp
        else f"{n_arvores_cat} (categoria) e {n_arvores_resp} (responsável)"
    )
    termos_cat = modelo_sim_cat["n_features"]
    termos_resp = modelo_sim_resp["n_features"]
    termos_selo = (
        f"{termos_cat} termos por modelo"
        if termos_cat == termos_resp
        else f"{termos_cat} e {termos_resp} termos"
    )
    exemplos_comparativo = render_exemplos_comparativo(df, mapa_processado, modelo_cat, modelo_resp)
    comparativo_html = render_comparativo(
        aval_teste_cat,
        aval_teste_resp,
        aval_unico_cat,
        aval_unico_resp,
        erros_unico_cat,
        erros_unico_resp,
        termos_cat,
        termos_resp,
        n_arvores_cat,
        n_arvores_resp,
        exemplos_comparativo,
    )

    substituicoes = {
        "@@CSS@@": CSS,
        "@@JS@@": JS,
        "@@DATA_GERACAO@@": gerado_em,
        "@@TERMOS_SELO@@": termos_selo,
        "@@KPIS_HTML@@": "\n".join(kpis),
        "@@AVISO_TEXTO@@": esc(aviso_texto),
        "@@COMPARATIVO@@": comparativo_html,
        "@@BLOCO_TESTE@@": bloco_teste,
        "@@BLOCO_UNICOS@@": bloco_unicos,
        "@@DIST_CATEGORIAS@@": dist_categorias,
        "@@TOTAL_CHAMADOS@@": fmt_num(total_chamados),
        "@@N_UNICOS@@": fmt_num(n_unicos),
        "@@REPETICAO@@": repeticao,
        "@@DIST_RESPONSAVEIS@@": dist_responsaveis,
        "@@N_ARVORES@@": str(n_arvores_cat),
        "@@TABELA_RELACAO@@": tabela_relacao,
        "@@DADOS_JSON@@": dados_json,
    }
    html_saida = PAGINA_BASE
    for marcador, valor in substituicoes.items():
        html_saida = html_saida.replace(marcador, valor)
    restantes = sorted(set(re.findall(r"@@[A-Z_]+@@", html_saida)))
    if restantes:
        raise SystemExit("Erro: marcadores não substituídos: " + ", ".join(restantes))

    CAMINHO_SAIDA.write_text(html_saida, encoding="utf-8")
    tamanho_kb = CAMINHO_SAIDA.stat().st_size / 1024
    print(f"Pronto! Apresentação gerada: {CAMINHO_SAIDA.name} ({tamanho_kb:.0f} KB)")
    print(
        "Teste de 20%: categoria "
        f"{fmt_pct(aval_teste_cat['acuracia'])} | responsável {fmt_pct(aval_teste_resp['acuracia'])}"
    )
    print(
        "Frases inéditas: categoria "
        f"{fmt_pct(aval_unico_cat['acuracia'])} ({aval_unico_cat['acertos']}/{aval_unico_cat['total']}) | "
        f"responsável {fmt_pct(aval_unico_resp['acuracia'])} ({aval_unico_resp['acertos']}/{aval_unico_resp['total']})"
    )
    print(
        f"Erros nas frases inéditas: categoria={len(erros_unico_cat)} | responsável={len(erros_unico_resp)}"
    )


if __name__ == "__main__":
    main()
