"""
Gera churn.html: pagina unica, offline, com o melhor modelo (regressao logistica,
AUC 0,879) escrito em JavaScript. Nao precisa de servidor nem de Python para usar.

Treina o modelo na mesma divisao 2400/600 (seed 42), embute os coeficientes na
pagina e escolhe dois clientes reais como exemplo (risco alto e risco baixo).

Como rodar:  python gerar_html.py   ->  cria churn.html na mesma pasta
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PASTA = Path(__file__).parent
ALVO = "cancelou"
SEMENTE = 42
CORTE = 0.37  # limiar ajustado no v2: acima disso, acionar retencao

dados = pd.read_csv(PASTA / "churn_data.csv")
colunas = [c for c in dados.columns if c != ALVO]
X, y = dados[colunas], dados[ALVO]
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=600, random_state=SEMENTE, stratify=y
)

modelo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X_treino, y_treino)
padronizador = modelo.named_steps["standardscaler"]
classificador = modelo.named_steps["logisticregression"]
auc = roc_auc_score(y_teste, modelo.predict_proba(X_teste)[:, 1])

prob_todos = modelo.predict_proba(X)[:, 1]
# Exemplos didaticos: um cliente em risco alto mas nao extremo, outro claramente seguro.
alto = dados.loc[np.abs(prob_todos - 0.85).argmin(), colunas].to_dict()
baixo = dados.loc[np.abs(prob_todos - 0.10).argmin(), colunas].to_dict()

INFO = {
    "variaveis": colunas,
    "rotulos": {
        "tempo_contrato": "Tempo de contrato",
        "valor_mensal": "Valor mensal",
        "reclamacoes": "Reclamações",
        "nota_satisfacao": "Nota de satisfação",
        "chamados_suporte": "Chamados de suporte",
    },
    "unidades": {
        "tempo_contrato": "meses",
        "valor_mensal": "R$/mês",
        "reclamacoes": "no total",
        "nota_satisfacao": "de 1 a 5",
        "chamados_suporte": "no total",
    },
    "limites": {
        "tempo_contrato": [0, 60, 1],
        "valor_mensal": [0, 200, 0.01],
        "reclamacoes": [0, 10, 1],
        "nota_satisfacao": [1, 5, 1],
        "chamados_suporte": [0, 10, 1],
    },
    # Valor da variavel que, no treino, esteve associado ao menor risco.
    "melhor": {
        "tempo_contrato": float(dados["tempo_contrato"].max()),
        "valor_mensal": float(dados["valor_mensal"].min()),
        "reclamacoes": float(dados["reclamacoes"].min()),
        "nota_satisfacao": float(dados["nota_satisfacao"].max()),
        "chamados_suporte": float(dados["chamados_suporte"].min()),
    },
    "media": [round(float(v), 6) for v in padronizador.mean_],
    "desvio": [round(float(v), 6) for v in padronizador.scale_],
    "peso": [round(float(v), 6) for v in classificador.coef_[0]],
    "intercepto": round(float(classificador.intercept_[0]), 6),
    # Variaveis que a empresa pode alterar; tempo de contrato nao se "gera" por acao.
    "acionaveis": ["valor_mensal", "reclamacoes", "nota_satisfacao", "chamados_suporte"],
    "corte": CORTE,
    "auc": round(float(auc), 4),
    "treino": len(X_treino),
    "teste": len(X_teste),
    "exemploAlto": {c: float(alto[c]) for c in colunas},
    "exemploBaixo": {c: float(baixo[c]) for c in colunas},
}


def camadas_fumaca(cor, escala):
    """Elipses empilhadas na base: crescem e enfraquecem ao subir -> cone de fumaça."""
    tufos = [
        # largura, altura, centro x, centro y, força
        (8, 14, 50.0, 97, 0.55),
        (12, 22, 49.2, 93, 0.50),
        (18, 34, 50.8, 89, 0.45),
        (24, 46, 48.6, 85, 0.38),
        (30, 58, 51.5, 82, 0.32),
        (38, 70, 47.8, 80, 0.26),
        (44, 80, 52.6, 78, 0.20),
        (52, 88, 50.4, 76, 0.15),
        (62, 96, 49.0, 75, 0.10),
    ]
    r, g, b = cor
    return ",\n      ".join(
        f"radial-gradient(ellipse {l}% {a}% at {x}% {y}%, "
        f"rgba({r},{g},{b},{f * escala:.3f}), rgba({r},{g},{b},0) 70%)"
        for l, a, x, y, f in tufos
    )


HTML = """<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Risco de saída — ficha de cliente</title>
<script>
  /* aplica o tema antes de pintar a tela, para nao piscar claro em sistema escuro */
  try {
    const salvo = localStorage.getItem('tema');
    if (salvo ? salvo === 'escuro' : matchMedia('(prefers-color-scheme: dark)').matches) {
      document.documentElement.dataset.tema = 'escuro';
    }
  } catch (erro) { /* sem storage: segue o CSS padrao */ }
</script>
<style>
  :root{
    color-scheme:light;
    --papel:#f5f6f2; --tinta:#16211f; --tinta-fraca:#5c6b66; --linha:#d6dcd5;
    --acao:#0e5a4a; --acao-forte:#0b4a3d;
    --seguro:#1b7f5a; --atencao:#a4761a; --risco:#b0332a;
    --campo:#fff; --trilho:#eceeea; --cabecalho:#eef1ec; --linha-suave:#eef0ec;
    --fundo-risco:#fdf3f2; --borda-risco:#e3c9c6; --acao-texto:#fff; --acao-clara:#e6efeb;
    --escala:linear-gradient(90deg,#cfe3d8 0 30%,#efe0bd 30% 70%,#ecd0cd 70% 100%);
  }
  :root[data-tema="escuro"]{
    color-scheme:dark;
    --papel:#101715; --tinta:#e7ece8; --tinta-fraca:#9aa8a1; --linha:#2c3834;
    --acao:#57bd9f; --acao-forte:#79d2b8;
    --seguro:#5cc79b; --atencao:#d6a94a; --risco:#ea7d70;
    --campo:#18211e; --trilho:#242e2a; --cabecalho:#1c2521; --linha-suave:#232d29;
    --fundo-risco:#2a1c1a; --borda-risco:#4a2f2b; --acao-texto:#0c1512; --acao-clara:#1d2f29;
    --escala:linear-gradient(90deg,#1f3b31 0 30%,#3b3320 30% 70%,#402825 70% 100%);
  }
  *{box-sizing:border-box}
  html{-moz-text-size-adjust:100%;-webkit-text-size-adjust:100%}
  body{margin:0;background:var(--papel);color:var(--tinta);
       font:15px/1.55 "Segoe UI",system-ui,-apple-system,sans-serif;
       font-variant-numeric:tabular-nums}
  .largura{max-width:1080px;margin:0 auto;padding:0 24px}
  h1,h2,.numero,.fato{font-family:Georgia,"Times New Roman",serif;font-weight:400}

  /* masthead tipo protocolo, nao card */
  header{border-bottom:1px solid var(--tinta);padding:26px 0 18px}
  .topo{display:flex;justify-content:space-between;align-items:flex-end;gap:24px;flex-wrap:wrap}
  h1{margin:0;font-size:clamp(28px,4vw,42px);letter-spacing:-.01em}
  h1 small{display:block;font:13px/1.6 "Segoe UI",sans-serif;letter-spacing:.08em;
           text-transform:uppercase;color:var(--tinta-fraca);margin-bottom:8px}
  .fichas{display:flex;gap:28px;margin:0;flex-wrap:wrap}
  .ficha{font-size:12px;color:var(--tinta-fraca);text-transform:uppercase;letter-spacing:.06em}
  .ficha b{display:block;font:24px/1.2 Georgia,serif;color:var(--tinta);text-transform:none;
           letter-spacing:0;margin-top:2px}

  nav{display:flex;gap:2px;border-bottom:1px solid var(--linha);margin-top:22px}
  nav button{background:none;border:0;border-bottom:2px solid transparent;padding:12px 16px 11px;
             font:inherit;font-size:14px;color:var(--tinta-fraca);cursor:pointer;margin-bottom:-1px}
  nav button[aria-selected="true"]{color:var(--tinta);border-bottom-color:var(--acao);font-weight:600}
  nav button:hover{color:var(--tinta)}
  nav .tema{margin-left:auto;border-bottom-color:transparent;font-size:13px}
  nav .tema:hover{color:var(--tinta)}

  main{padding:28px 0 64px;display:grid;gap:28px;grid-template-columns:minmax(0,5fr) minmax(0,7fr)}
  main.sem-veredito{grid-template-columns:1fr}
  section{min-width:0}

  .bloco-titulo{display:flex;justify-content:space-between;align-items:baseline;gap:12px;
                border-bottom:1px solid var(--linha);padding-bottom:8px;margin:0 0 18px}
  .bloco-titulo h2{font-size:19px;margin:0}
  .bloco-titulo span{font-size:12px;color:var(--tinta-fraca)}

  .campos{display:grid;gap:16px}
  .campo label{display:block;font-size:13px;font-weight:600;margin-bottom:2px}
  .campo .ajuda{font-size:12px;color:var(--tinta-fraca);margin-bottom:6px}
  .campo input{width:100%;padding:9px 11px;border:1px solid var(--linha);background:var(--campo);
               border-radius:3px;font:inherit;color:inherit}
  .campo input:hover{border-color:var(--tinta-fraca)}
  .campo input:focus{outline:2px solid var(--acao);outline-offset:1px;border-color:var(--acao)}
  .atalhos{display:flex;gap:10px;flex-wrap:wrap;margin-top:16px}
  .liga{background:none;border:1px solid var(--linha);border-radius:3px;padding:7px 12px;
        font:inherit;font-size:13px;color:var(--tinta);cursor:pointer}
  .liga:hover{border-color:var(--tinta-fraca)}

  /* veredito: o unico lugar com cor forte */
  .veredito{border-left:3px solid var(--linha);padding-left:22px}
  .veredito.alto{border-left-color:var(--risco)}
  .veredito.moderado{border-left-color:var(--atencao)}
  .veredito.baixo{border-left-color:var(--seguro)}
  .numero{font-size:clamp(56px,8vw,84px);line-height:1;margin:0}
  .numero.alto{color:var(--risco)} .numero.moderado{color:var(--atencao)} .numero.baixo{color:var(--seguro)}
  .sentenca{margin:6px 0 0;font-size:16px}
  .sentenca strong{font-weight:600}
  .recomenda{margin:14px 0 0;padding:10px 14px;border:1px solid var(--linha);border-radius:3px;
             font-size:14px;background:var(--campo)}
  .recomenda.sim{border-color:var(--borda-risco);background:var(--fundo-risco)}

  .escala{position:relative;height:8px;margin:26px 0 6px;border-radius:1px;
          background:var(--escala)}
  .agulha{position:absolute;top:-7px;width:2px;height:22px;background:var(--tinta)}
  .corte{position:absolute;top:-13px;width:1px;height:34px;background:var(--acao);
         border-left:1px dashed var(--acao)}
  .corte b{position:absolute;top:-16px;left:4px;font:11px/1 "Segoe UI",sans-serif;
           color:var(--acao);white-space:nowrap;font-weight:600}
  .marcas{display:flex;justify-content:space-between;font-size:11px;color:var(--tinta-fraca)}

  .fatores{list-style:none;padding:0;margin:24px 0 0}
  .fatores li{display:grid;grid-template-columns:132px 1fr 92px;align-items:center;gap:10px;
              padding:6px 0;border-bottom:1px dotted var(--linha);font-size:13px}
  .fatores .nome{color:var(--tinta-fraca)}
  .pista{position:relative;height:6px;background:var(--trilho);border-radius:1px}
  .pista::after{content:"";position:absolute;left:50%;top:-3px;bottom:-3px;width:1px;background:var(--linha)}
  .puxa{position:absolute;top:0;height:6px}
  .fatores .efeito{text-align:right;font-size:12px;color:var(--tinta-fraca)}
  .aviso-efeito{margin:14px 0 0;font-size:12px;color:var(--tinta-fraca);max-width:58ch}

  .alavancas{list-style:none;padding:0;margin:10px 0 0}
  .alavancas li{padding:10px 0;border-bottom:1px solid var(--linha);font-size:14px;
                display:flex;justify-content:space-between;gap:16px;flex-wrap:wrap}
  .alavancas b{font-weight:600}
  .alavancas span.queda{color:var(--seguro);font-weight:600}

  .solte{display:block;border:1px dashed var(--linha);border-radius:3px;padding:30px 20px;text-align:center;
         cursor:pointer;color:var(--tinta-fraca);font-size:14px;background:var(--campo)}
  .solte.arrastando{border-color:var(--acao);background:var(--acao-clara);color:var(--tinta)}
  .solte input{display:none}

  .resumo{display:flex;gap:0;border:1px solid var(--linha);border-radius:3px;overflow:hidden;margin:20px 0}
  .resumo div{flex:1;padding:12px 16px;border-right:1px solid var(--linha);font-size:12px;
              color:var(--tinta-fraca);text-transform:uppercase;letter-spacing:.05em}
  .resumo div:last-child{border-right:0}
  .resumo b{display:block;font:26px/1.2 Georgia,serif;color:var(--tinta);text-transform:none;
            letter-spacing:0;margin-top:2px}
  .resumo .r b{color:var(--risco)}

  .rolagem{max-height:420px;overflow:auto;border:1px solid var(--linha);border-radius:3px;background:var(--campo)}
  table{width:100%;border-collapse:collapse;font-size:13px}
  thead th{position:sticky;top:0;background:var(--cabecalho);text-align:left;padding:8px 12px;
           font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.05em;
           color:var(--tinta-fraca);border-bottom:1px solid var(--linha);white-space:nowrap}
  tbody td{padding:7px 12px;border-bottom:1px solid var(--linha-suave);white-space:nowrap}
  tbody tr:hover{background:var(--linha-suave)}
  td.p{font-weight:600}
  td.p.alto{color:var(--risco)} td.p.moderado{color:var(--atencao)} td.p.baixo{color:var(--seguro)}
  .num,th.num{text-align:right}

  .linha-acao{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-top:18px}
  .acao{background:var(--acao);border:1px solid var(--acao);color:var(--acao-texto);border-radius:3px;
        padding:10px 18px;font:inherit;font-weight:600;cursor:pointer}
  .acao:hover{background:var(--acao-forte);border-color:var(--acao-forte)}
  .acao:focus-visible,.liga:focus-visible,nav button:focus-visible,.solte:focus-visible{
    outline:2px solid var(--acao);outline-offset:2px}
  .nota{margin-top:14px;padding:10px 14px;border-left:3px solid var(--linha);font-size:13px;
        color:var(--tinta-fraca);background:var(--campo)}
  .nota.erro{border-left-color:var(--risco);color:var(--risco);background:var(--fundo-risco)}
  .filtro{display:flex;align-items:center;gap:8px;font-size:13px;color:var(--tinta-fraca)}
  .filtro input{accent-color:var(--acao)}

  footer{border-top:1px solid var(--linha);padding:16px 0 28px;font-size:12px;color:var(--tinta-fraca)}
  footer p{max-width:78ch;margin:0}

  /* cone de fumaça de vulcão no rodapé, atrás do conteúdo */
  body::after{
    content:""; position:fixed; left:0; right:0; bottom:0; height:36vh;
    pointer-events:none; z-index:0; filter:blur(14px);
    background:
      /* brasa na cratera */
      radial-gradient(ellipse 8% 4% at 50% 100%, rgba(255,120,40,.28), rgba(255,120,40,0) 70%),
      radial-gradient(ellipse 18% 8% at 50% 101%, rgba(255,130,50,.10), rgba(255,130,50,0) 75%),
      /* cone de fumaça */
      __FUMACA_CLARO__,
      linear-gradient(to top, rgba(92,100,106,.04), rgba(92,100,106,0) 60%);
  }
  :root[data-tema="escuro"] body::after{
    filter:blur(16px);
    background:
      radial-gradient(ellipse 8% 4% at 50% 100%, rgba(255,110,30,.30), rgba(255,110,30,0) 70%),
      radial-gradient(ellipse 18% 8% at 50% 101%, rgba(255,120,40,.12), rgba(255,120,40,0) 75%),
      __FUMACA_ESCURO__,
      linear-gradient(to top, rgba(198,208,212,.03), rgba(198,208,212,0) 60%);
  }
  header, main, footer{position:relative; z-index:1}
  [hidden]{display:none!important}
  @media (max-width:820px){
    main{grid-template-columns:1fr}
    .fatores li{grid-template-columns:110px 1fr 80px}
    .topo{gap:14px}
    .fichas{gap:20px}
  }
  @media (max-width:560px){
    .fichas{display:grid;grid-template-columns:1fr 1fr;gap:12px 20px;width:100%}
    .fatores li{grid-template-columns:1fr auto;row-gap:4px}
    .fatores .pista{grid-column:1/-1;grid-row:2}
    .fatores .efeito{grid-row:1;grid-column:2}
  }
  @media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
</head>
<body>
<div class="largura">
  <header>
    <div class="topo">
      <div>
        <h1><small>Churn · perda de cliente</small>Risco de saída</h1>
      </div>
      <dl class="fichas">
        <div class="ficha" title="AUC: 0,5 é chute, 1,0 é separação perfeita">Separação de risco (AUC)<b>__AUC__</b></div>
        <div class="ficha">Clientes usados no treino<b>__TREINO__</b></div>
        <div class="ficha">Corte de alerta<b>__CORTE_PCT__</b></div>
      </dl>
    </div>
    <nav role="tablist" aria-label="Modo de análise">
      <button role="tab" id="aba-unico" aria-selected="true" aria-controls="painel-unico">Um cliente</button>
      <button role="tab" id="aba-lote" aria-selected="false" aria-controls="painel-lote">Base em CSV</button>
      <button type="button" class="tema" id="btn-tema" aria-pressed="false">Modo noturno</button>
    </nav>
  </header>

  <main id="principal">
    <section id="painel-unico" role="tabpanel" aria-labelledby="aba-unico">
      <div class="bloco-titulo"><h2>Dados do cliente</h2><span>atualiza ao digitar</span></div>
      <div class="campos" id="campos"></div>
      <div class="atalhos">
        <button class="liga" type="button" id="btn-alto">Exemplo de risco alto</button>
        <button class="liga" type="button" id="btn-baixo">Exemplo de risco baixo</button>
      </div>
    </section>

    <section id="veredito" class="veredito" aria-live="polite">
      <div class="bloco-titulo"><h2>Leitura do modelo</h2><span id="selo-faixa"></span></div>
      <p class="numero" id="numero">—</p>
      <p class="sentenca" id="sentenca"></p>
      <p class="recomenda" id="recomenda"></p>

      <div class="escala" id="escala">
        <span class="agulha" id="agulha"></span>
        <span class="corte" id="corte" style="left:37%"><b>corte</b></span>
      </div>
      <div class="marcas"><span>0%</span><span>30%</span><span>70%</span><span>100%</span></div>

      <ul class="fatores" id="fatores"></ul>
      <p class="aviso-efeito">O tamanho de cada barra mostra o quanto a variável empurrou a
        probabilidade para cima (vermelho, à direita) ou para baixo (verde, à esquerda).</p>

      <div class="bloco-titulo" style="margin-top:28px"><h2>O que a empresa pode mudar</h2></div>
      <ul class="alavancas" id="alavancas"></ul>
      <p class="aviso-efeito">Simulação do modelo, não previsão do mundo: mostra a chance de saída
        se aquela variável tivesse o melhor valor observado na base, mantendo as demais.</p>
    </section>

    <section id="painel-lote" role="tabpanel" aria-labelledby="aba-lote" hidden>
      <div class="bloco-titulo"><h2>Base de clientes</h2><span>CSV com as cinco colunas</span></div>
      <label class="solte" id="area-solte">
        Escolher um CSV ou arrastar o arquivo aqui
        <input type="file" id="arquivo" accept=".csv" hidden>
      </label>
      <p class="aviso-efeito" style="margin-top:10px">Aceita a própria churn_data.csv. Se o arquivo
        trouxer a coluna <b>cancelou</b>, a página também mede o acerto do modelo nessa base.</p>
      <div class="linha-acao">
        <button class="liga" type="button" id="btn-modelo-csv">Baixar CSV de exemplo</button>
        <button class="liga" type="button" id="btn-baixar" hidden>Baixar resultado</button>
        <label class="filtro"><input type="checkbox" id="so-alto"> mostrar só risco alto</label>
      </div>
      <div id="saida-lote" hidden>
        <div class="resumo" id="resumo-lote"></div>
        <div class="rolagem"><table id="tabela-lote"></table></div>
      </div>
      <div id="aviso-lote"></div>
    </section>
  </main>

  <footer><p>Modelo não substitui decisão humana: aponta risco, não causa. Acima de
    __CORTE_PCT__ de chance o modelo recomenda ação de retenção. O cálculo roda no seu navegador;
    nenhum dado sai deste computador.</p></footer>
</div>

<script>
const MODELO = __MODELO__;
const VARS = MODELO.variaveis;
const pct = v => (100 * v).toFixed(1).replace('.', ',') + '%';

// mesma conta da regressão logística: padroniza, soma ponderada, sigmoide
const pesoDe = (cliente, i) => MODELO.peso[i] * (cliente[VARS[i]] - MODELO.media[i]) / MODELO.desvio[i];
const somaLogito = cliente => VARS.reduce((s, _, i) => s + pesoDe(cliente, i), MODELO.intercepto);
const probabilidade = cliente => 1 / (1 + Math.exp(-somaLogito(cliente)));

function faixa(p) {
  if (p >= 0.7) return { chave: 'alto', nome: 'Risco alto', cor: 'var(--risco)' };
  if (p >= 0.3) return { chave: 'moderado', nome: 'Risco moderado', cor: 'var(--atencao)' };
  return { chave: 'baixo', nome: 'Risco baixo', cor: 'var(--seguro)' };
}

// ---- painel do cliente ----
const campos = document.getElementById('campos');
VARS.forEach(v => {
  const [min, max, passo] = MODELO.limites[v];
  campos.insertAdjacentHTML('beforeend', `
    <div class="campo">
      <label for="campo-${v}">${MODELO.rotulos[v]}</label>
      <div class="ajuda">${MODELO.unidades[v]}</div>
      <input type="number" id="campo-${v}" step="${passo}" min="${min}" max="${max}"
             inputmode="decimal" data-var="${v}">
    </div>`);
});

const ler = () => Object.fromEntries(VARS.map(v => [v, parseFloat(document.getElementById('campo-' + v).value)]));

function calcular() {
  const cliente = ler();
  const faltando = VARS.filter(v => !isFinite(cliente[v]));
  const veredito = document.getElementById('veredito');
  if (faltando.length) {
    veredito.className = 'veredito';
    document.getElementById('numero').textContent = '—';
    document.getElementById('sentenca').textContent =
      'Falta preencher: ' + faltando.map(v => MODELO.rotulos[v].toLowerCase()).join(', ') + '.';
    document.getElementById('recomenda').hidden = true;
    document.getElementById('selo-faixa').textContent = '';
    document.getElementById('agulha').style.left = '0%';
    pintarFatores(null, cliente);
    document.getElementById('alavancas').innerHTML = '';
    return;
  }

  const p = probabilidade(cliente);
  const f = faixa(p);
  veredito.className = 'veredito ' + f.chave;
  const numero = document.getElementById('numero');
  numero.className = 'numero ' + f.chave;
  numero.textContent = pct(p);
  document.getElementById('selo-faixa').textContent = f.nome;
  document.getElementById('sentenca').innerHTML = p >= 0.7
    ? `Chance <strong>alta</strong> de este cliente encerrar o contrato.`
    : p >= 0.3
      ? `Chance <strong>intermediária</strong>: vale acompanhar de perto.`
      : `Chance <strong>baixa</strong> de saída nas condições atuais.`;

  const rec = document.getElementById('recomenda');
  rec.hidden = false;
  rec.className = 'recomenda' + (p >= MODELO.corte ? ' sim' : '');
  rec.textContent = p >= MODELO.corte
    ? `Acima do corte de ${(100 * MODELO.corte).toFixed(0)}%: o modelo recomenda contato de retenção.`
    : `Abaixo do corte de ${(100 * MODELO.corte).toFixed(0)}%: monitorar, sem ação imediata.`;

  document.getElementById('agulha').style.left = `calc(${100 * p}% - 1px)`;
  document.getElementById('corte').style.left = `${100 * MODELO.corte}%`;
  pintarFatores(p, cliente);
  pintarAlavancas(p, cliente);
}

function pintarFatores(p, cliente) {
  const lista = document.getElementById('fatores');
  if (p === null) { lista.innerHTML = ''; return; }
  const efeitos = VARS.map((v, i) => ({ v, valor: pesoDe(cliente, i) }))
                       .sort((a, b) => Math.abs(b.valor) - Math.abs(a.valor));
  const maior = Math.max(...efeitos.map(e => Math.abs(e.valor)), 1e-9);

  lista.innerHTML = efeitos.map(({ v, valor }) => {
    const largura = 50 * Math.abs(valor) / maior;
    const esquerda = valor >= 0 ? 50 : 50 - largura;
    const cor = valor >= 0 ? 'var(--risco)' : 'var(--seguro)';
    const texto = valor >= 0 ? 'aumenta' : 'reduz';
    return `<li>
      <span class="nome">${MODELO.rotulos[v]}</span>
      <span class="pista"><span class="puxa"
        style="left:${esquerda}%;width:${largura}%;background:${cor}"></span></span>
      <span class="efeito">${texto}</span></li>`;
  }).join('');
}

function pintarAlavancas(p, cliente) {
  const candidatos = MODELO.acionaveis.map(v => {
    const alvo = { ...cliente, [v]: MODELO.melhor[v] };
    if (MODELO.melhor[v] === cliente[v]) return null;
    return { v, novo: probabilidade(alvo) };
  }).filter(Boolean).filter(c => c.novo < p - 0.001)
    .sort((a, b) => a.novo - b.novo).slice(0, 3);

  document.getElementById('alavancas').innerHTML = candidatos.length
    ? candidatos.map(c => `<li><span>Com <b>${MODELO.rotulos[c.v].toLowerCase()}</b> em
        ${MODELO.melhor[c.v].toFixed(0)}</span>
        <span class="queda">${pct(p)} → ${pct(c.novo)}</span></li>`).join('')
    : `<li><span>Nenhuma variável isolada reduziria este risco de forma relevante.</span></li>`;
}

document.getElementById('campos').addEventListener('input', calcular);
document.getElementById('campos').addEventListener('change', calcular);

function preencher(cliente) {
  VARS.forEach(v => document.getElementById('campo-' + v).value = cliente[v]);
  calcular();
}
document.getElementById('btn-alto').onclick = () => preencher(MODELO.exemploAlto);
document.getElementById('btn-baixo').onclick = () => preencher(MODELO.exemploBaixo);

// ---- base em CSV ----
const areaSolte = document.getElementById('area-solte');
const inputArquivo = document.getElementById('arquivo');
['dragenter', 'dragover'].forEach(ev => areaSolte.addEventListener(ev, e => {
  e.preventDefault(); areaSolte.classList.add('arrastando');
}));
['dragleave', 'drop'].forEach(ev => areaSolte.addEventListener(ev, e => {
  e.preventDefault(); areaSolte.classList.remove('arrastando');
}));
areaSolte.addEventListener('drop', e => {
  const f = e.dataTransfer.files[0];
  if (f) lerCSV(f);
});
inputArquivo.addEventListener('change', () => inputArquivo.files[0] && lerCSV(inputArquivo.files[0]));

// separador automatico (virgula ou ponto e virgula), aspas e quebra de linha dentro de aspas
function separar(texto) {
  const cabecalho = texto.split('\\n')[0];
  const delimitador = (cabecalho.match(/;/g) || []).length > (cabecalho.match(/,/g) || []).length ? ';' : ',';
  const linhas = [];
  let linha = [], campo = '', aspas = false;
  for (let i = 0; i < texto.length; i++) {
    const c = texto[i];
    if (aspas) {
      if (c === '"' && texto[i + 1] === '"') { campo += '"'; i++; }
      else if (c === '"') aspas = false;
      else campo += c;
    } else if (c === '"') aspas = true;
    else if (c === delimitador) { linha.push(campo); campo = ''; }
    else if (c === '\\n') { linha.push(campo); linhas.push(linha); linha = []; campo = ''; }
    else if (c !== '\\r') campo += c;
  }
  if (campo || linha.length) { linha.push(campo); linhas.push(linha); }
  return linhas.filter(l => l.some(c => c.trim() !== ''));
}

const numero = s => {
  const limpo = String(s ?? '').trim().replace(/\\s/g, '');
  const n = parseFloat(limpo.replace(',', '.'));
  return isFinite(n) ? n : NaN;
};

let registros = [];

function lerCSV(arquivo) {
  const leitor = new FileReader();
  leitor.onload = () => {
    const linhas = separar(leitor.result);
    if (!linhas.length) return aviso('Arquivo vazio.', true);
    const cabecalho = linhas[0].map(c => c.trim().toLowerCase());
    const faltando = VARS.filter(v => !cabecalho.includes(v));
    if (faltando.length) {
      return aviso('Faltam colunas: ' + faltando.join(', ') + '. O CSV precisa delas para calcular.', true);
    }
    const col = Object.fromEntries(VARS.map(v => [v, cabecalho.indexOf(v)]));
    const colReal = cabecalho.indexOf('cancelou');

    registros = linhas.slice(1).map(linha => {
      const cliente = Object.fromEntries(VARS.map(v => [v, numero(linha[col[v]])]));
      if (VARS.some(v => !isFinite(cliente[v]))) return null;
      return { cliente, p: probabilidade(cliente), real: colReal >= 0 ? numero(linha[colReal]) : null };
    }).filter(Boolean).sort((a, b) => b.p - a.p);

    if (!registros.length) return aviso('Nenhuma linha válida encontrada.', true);
    document.getElementById('saida-lote').hidden = false;
    document.getElementById('btn-baixar').hidden = false;
    document.getElementById('so-alto').checked = false;
    desenharLote();
  };
  leitor.readAsText(arquivo, 'utf-8');
}

function desenharLote() {
  const soAlto = document.getElementById('so-alto').checked;
  const visiveis = soAlto ? registros.filter(r => r.p >= 0.7) : registros;
  const baixo = registros.filter(r => r.p < 0.3).length;
  const alto = registros.filter(r => r.p >= 0.7).length;

  document.getElementById('resumo-lote').innerHTML = `
    <div>Clientes analisados<b>${registros.length}</b></div>
    <div>Risco baixo<b>${baixo}</b></div>
    <div>Risco moderado<b>${registros.length - baixo - alto}</b></div>
    <div class="r">Risco alto<b>${alto}</b></div>`;

  const comReal = registros.filter(r => isFinite(r.real));
  if (comReal.length) {
    const acertos = comReal.filter(r => (r.p >= MODELO.corte ? 1 : 0) === r.real).length;
    const reais = comReal.filter(r => r.real === 1).length;
    const pegos = comReal.filter(r => r.real === 1 && r.p >= MODELO.corte).length;
    aviso(`Acerto aparente de ${pct(acertos / comReal.length)} nesta base: o modelo sinalizou
           ${pegos} dos ${reais} clientes que cancelaram. Se for a mesma base do treino, esse
           número sai otimista — a medida honesta é a de 600 clientes no teste (AUC 0,879).`);
  } else {
    aviso('Sem a coluna "cancelou" não há como medir o acerto — só a estimativa de risco.');
  }

  const cabecalhos = [...VARS.map(v => MODELO.rotulos[v]), 'Risco', 'Faixa'];
  document.getElementById('tabela-lote').innerHTML =
    `<thead><tr>${cabecalhos.map((c, i) => `<th class="${i < VARS.length + 1 ? 'num' : ''}">${c}</th>`).join('')}</tr></thead>
     <tbody>${visiveis.map(r => {
       const f = faixa(r.p);
       return `<tr>${VARS.map(v => `<td class="num">${r.cliente[v]}</td>`).join('')}
         <td class="p num ${f.chave}">${pct(r.p)}</td><td>${f.nome}</td></tr>`;
     }).join('')}</tbody>`;
}

function aviso(texto, erro = false) {
  document.getElementById('saida-lote').hidden = false;
  document.getElementById('aviso-lote').innerHTML =
    `<p class="nota ${erro ? 'erro' : ''}">${texto}</p>`;
}

document.getElementById('so-alto').addEventListener('change', desenharLote);

document.getElementById('btn-baixar').onclick = () => {
  const cabecalho = [...VARS, 'probabilidade_churn', 'faixa'];
  const corpo = registros.map(r => [...VARS.map(v => r.cliente[v]),
    (100 * r.p).toFixed(2), faixa(r.p).nome]);
  baixar('analise_churn.csv', [cabecalho, ...corpo].map(l => l.join(',')).join('\\n'));
};

document.getElementById('btn-modelo-csv').onclick = () => {
  const colunas = ['tempo_contrato', 'valor_mensal', 'reclamacoes', 'nota_satisfacao', 'chamados_suporte'];
  baixar('exemplo_clientes.csv', [colunas.join(','), '12,50,0,5,0', '48,70,4,2,5'].join('\\n'));
};

function baixar(nome, texto) {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([texto], { type: 'text/csv;charset=utf-8' }));
  link.download = nome;
  link.click();
  URL.revokeObjectURL(link.href);
}

// ---- abas ----
const abas = [['aba-unico', 'painel-unico', 'veredito'], ['aba-lote', 'painel-lote', null]];
abas.forEach(([botao, painel]) => document.getElementById(botao).onclick = () => {
  abas.forEach(([b, p, extra]) => {
    const ativo = b === botao;
    document.getElementById(b).setAttribute('aria-selected', ativo);
    document.getElementById(p).hidden = !ativo;
    if (extra) document.getElementById(extra).hidden = !ativo;
  });
  document.getElementById('principal').classList.toggle('sem-veredito', botao === 'aba-lote');
});

// ---- modo noturno: segue o sistema na primeira visita, depois lembra a escolha ----
const raiz = document.documentElement;
const botaoTema = document.getElementById('btn-tema');

function aplicarTema(tema) {
  const escuro = tema === 'escuro';
  raiz.dataset.tema = tema;
  botaoTema.textContent = escuro ? 'Modo claro' : 'Modo noturno';
  botaoTema.setAttribute('aria-pressed', String(escuro));
  try { localStorage.setItem('tema', tema); } catch (erro) { /* navegador sem storage */ }
}

botaoTema.onclick = () => aplicarTema(raiz.dataset.tema === 'escuro' ? 'claro' : 'escuro');

let temaInicial = matchMedia('(prefers-color-scheme: dark)').matches ? 'escuro' : 'claro';
try { temaInicial = localStorage.getItem('tema') || temaInicial; } catch (erro) { /* mantem o do sistema */ }
aplicarTema(temaInicial);

preencher(MODELO.exemploBaixo);
</script>
</body>
</html>
"""

texto = (
    HTML.replace("__MODELO__", json.dumps(INFO, ensure_ascii=False))
    .replace("__AUC__", f"{INFO['auc']:.3f}".replace(".", ","))
    .replace("__TREINO__", str(INFO["treino"]))
    .replace("__TESTE__", str(INFO["teste"]))
    .replace("__CORTE_PCT__", f"{CORTE:.0%}")
    .replace("__FUMACA_CLARO__", camadas_fumaca((92, 100, 106), 0.5))
    .replace("__FUMACA_ESCURO__", camadas_fumaca((198, 208, 212), 0.38))
)
destino = PASTA / "churn.html"
destino.write_text(texto, encoding="utf-8")
print(f"Gerado: {destino} ({destino.stat().st_size / 1024:.0f} KB)")
print(f"AUC do modelo embutido: {auc:.4f} | exemplo risco alto: {alto} | risco baixo: {baixo}")
