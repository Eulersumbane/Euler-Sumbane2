"""
Módulo analítico do protótipo (monografia, secções 3.3 a 3.7 e 4.3 a 4.4).

Gerador de dados, previsão, risco, gargalos, prioridade e simulador.
Todos os parâmetros são pressupostos declarados; não são dados do BAU.
"""

import heapq
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (f1_score, mean_absolute_error,
                             mean_squared_error, precision_score,
                             recall_score)
from sklearn.model_selection import KFold, cross_val_predict, train_test_split

# --------------------------------------------------------------------------
# Parâmetros do simulador (Tabela 10)
# --------------------------------------------------------------------------
TIPOS = ["Comercial", "Industrial", "Turístico"]
PROPORCOES = [0.55, 0.25, 0.20]
TRABALHO = [1.0, 2.0, 1.6]          # dias de trabalho na etapa 3
PRAZOS = [10.0, 18.0, 17.0]         # prazo de referência por tipo (dias)
TECNICOS = 5
PROCESSOS = 1200
DESCARTE = 150
CARGAS = [0.70, 0.85, 0.95]
PENDENCIAS = [0.15, 0.35]
CENARIOS = [(c, p) for c in CARGAS for p in PENDENCIAS]
REGRAS = ["FIFO", "EDD", "Folga sem previsão", "Proposta"]
ETAPAS = ["1. Balcão de informação", "2. Balcão de atendimento",
          "3. Análise técnica (back office)", "Espera pelo requerente",
          "Parecer externo", "4. Autorização", "5. Aprovação",
          "6. Levantamento"]
ATRIBUTOS = ["comercial", "industrial", "turistico", "tempo_decorrido",
             "pendencias", "em_espera"]


# --------------------------------------------------------------------------
# 1. Gerador de dados sintéticos
# --------------------------------------------------------------------------
def lognormal(rng, media, cv, n):
    s2 = math.log(1 + cv ** 2)
    return rng.lognormal(math.log(media) - s2 / 2, math.sqrt(s2), n)


def pendencias_medias():
    """Valor esperado de 1 + mín(2; Poisson(0,6))."""
    p0 = math.exp(-0.6)
    p1 = 0.6 * p0
    return 1 + p1 + 2 * (1 - p0 - p1)


def taxa_chegada(carga, prop_pend):
    """Pedidos por dia necessários para obter a carga pretendida."""
    base = sum(p * t for p, t in zip(PROPORCOES, TRABALHO))
    extra = 1 + prop_pend * (0.5 + 0.2 * (pendencias_medias() - 1))
    return carga * TECNICOS / (base * extra)


def gerar(semente, carga=0.85, prop_pend=0.35, n=PROCESSOS):
    """Gera n pedidos. A mesma semente reproduz o mesmo conjunto."""
    rng = np.random.default_rng(semente)
    chegada = np.cumsum(rng.exponential(1 / taxa_chegada(carga, prop_pend), n))
    tipo = rng.choice(3, n, p=PROPORCOES)
    npend = np.where(rng.random(n) < prop_pend,
                     1 + np.minimum(2, rng.poisson(0.6, n)), 0)
    complexidade = rng.lognormal(-0.3 ** 2 / 2, 0.3, n)
    trabalho = (np.array(TRABALHO)[tipo] * lognormal(rng, 1, 0.6, n)
                * complexidade)
    reanalise = np.where(npend > 0, trabalho * (0.5 + 0.2 * (npend - 1)), 0.0)
    esperas = lognormal(rng, 3.5, 0.8, (n, 3))
    espera_req = np.array([esperas[i, :k].sum() for i, k in enumerate(npend)])
    externo = np.where((tipo > 0) & (rng.random(n) < 0.5),
                       lognormal(rng, 8, 0.7, n), 0.0)
    colunas = dict(chegada=chegada, tipo=tipo, pendencias=npend,
                   trabalho=trabalho, reanalise=reanalise,
                   espera_req=espera_req, externo=externo)
    for nome, media in (("d1", 1.0), ("d2", 1.0), ("d4", 1.5), ("d5", 2.0),
                        ("d6", 1.0)):
        colunas[nome] = lognormal(rng, media, 0.5, n)
    nomes = list(colunas)
    listas = [colunas[c].tolist() for c in nomes]
    return [dict(zip(nomes, valores), id=i)
            for i, valores in enumerate(zip(*listas))]


# --------------------------------------------------------------------------
# 2. Previsão do tempo restante (secção 3.5)
# --------------------------------------------------------------------------
def vector(tipo, decorrido, npend, em_espera):
    return [float(tipo == 0), float(tipo == 1), float(tipo == 2),
            decorrido, float(npend), float(em_espera)]


def previsor_rapido(modelo):
    """Previsão de uma linha de cada vez, sem o custo do scikit-learn."""
    if isinstance(modelo, Ridge):
        w, b = modelo.coef_.tolist(), float(modelo.intercept_)
        return lambda x: b + sum(i * j for i, j in zip(w, x))
    if isinstance(modelo, GradientBoostingRegressor):
        arvores = [e[0].tree_ for e in modelo.estimators_]
        base = float(modelo.init_.constant_[0][0])
        factor, divisor = modelo.learning_rate, 1
    else:
        arvores = [e.tree_ for e in modelo.estimators_]
        base, factor, divisor = 0.0, 1.0, len(arvores)
    dados = [(t.children_left.tolist(), t.children_right.tolist(),
              t.feature.tolist(), t.threshold.tolist(),
              t.value[:, 0, 0].tolist()) for t in arvores]

    def prever(x):
        x = np.asarray(x, dtype=np.float32).tolist()
        total = 0.0
        for esq, dir_, atr, lim, val in dados:
            no = 0
            while esq[no] != -1:
                no = esq[no] if x[atr[no]] <= lim[no] else dir_[no]
            total += val[no]
        return base + factor * total / divisor

    return prever


def modelos_candidatos():
    return {
        "Regressão linear regularizada": Ridge(alpha=1.0),
        "Random forest": RandomForestRegressor(
            n_estimators=100, min_samples_leaf=20, random_state=42, n_jobs=1),
        "Gradient boosting": GradientBoostingRegressor(
            n_estimators=150, max_depth=3, learning_rate=0.05,
            random_state=42),
    }


# --------------------------------------------------------------------------
# 3. Risco e prioridade (secção 3.5)
# --------------------------------------------------------------------------
def nivel_risco(razao, limiares):
    medio, alto = limiares
    if razao >= alto:
        return 1.0
    return 0.5 if razao >= medio else 0.0


def prioridade(total_previsto, decorrido, prazo, limiares, pesos):
    """P = w1.R + w2.F + w3.T e a contribuição de cada termo."""
    razao = total_previsto / prazo
    r = nivel_risco(razao, limiares)
    f = min(razao, 1.5) / 1.5
    t = min(1.0, decorrido / prazo)
    termos = (pesos[0] * r, pesos[1] * f, pesos[2] * t)
    return sum(termos), (r, f, t), termos


# --------------------------------------------------------------------------
# 4. Simulador da fila de análise técnica
# --------------------------------------------------------------------------
def simular(processos, regra="FIFO", modelo=None, tecnicos=TECNICOS,
            capturar=False):
    """
    modelo: dicionário com 'prever', 'limiares', 'pesos' e 'media_restante'.
    Devolve os registos por processo e, se pedido, o momento de maior fila.
    """
    registos = [dict(p) for p in processos]
    eventos, ordem = [], 0
    for r in registos:
        r.update(fase=0, espera_fila=0.0, eventos=[])
        t1 = r["chegada"] + r["d1"]
        t2 = t1 + r["d2"]
        r["eventos"] += [(0, r["chegada"], t1), (1, t1, t2)]
        heapq.heappush(eventos, (t2, ordem, "fila", r["id"]))
        ordem += 1
    fila, livres, activos, pico = [], tecnicos, 0, 0
    instantaneo, maximo_activos = None, 0
    janela = (registos[DESCARTE]["chegada"],
              registos[-DESCARTE - 1]["chegada"]
              ) if len(registos) > 2 * DESCARTE else (0, float("inf"))

    def chave(i, agora):
        r = registos[i]
        if regra == "FIFO":
            return r["chegada"]
        if regra == "EDD":
            return r["chegada"] + PRAZOS[r["tipo"]]
        decorrido = agora - r["chegada"]
        prazo = PRAZOS[r["tipo"]]
        if regra == "Folga sem previsão":
            return prazo - max(r["total_medio"], decorrido)
        total = max(r["total_previsto"], decorrido)
        p = prioridade(total, decorrido, prazo, modelo["limiares"],
                       modelo["pesos"])[0]
        return -p

    while eventos:
        agora, _, tipo_ev, i = heapq.heappop(eventos)
        r = registos[i]
        if tipo_ev == "fila":
            if r["fase"] == 0:
                r["decorrido0"] = agora - r["chegada"]
                r["em_espera0"] = len(fila)
                if modelo:
                    x = vector(r["tipo"], r["decorrido0"], r["pendencias"],
                               r["em_espera0"])
                    if regra == "Proposta":
                        r["total_previsto"] = r["decorrido0"] + max(
                            0.0, modelo["prever"](x))
                    r["total_medio"] = (r["decorrido0"]
                                        + modelo["media_restante"][r["tipo"]])
            r["na_fila"] = agora
            fila.append(i)
        else:                                   # um técnico fica livre
            livres += 1
            activos -= 1
            if r["fase"] == 0 and r["pendencias"] > 0:
                r["fase"] = 1
                volta = agora + r["espera_req"]
                r["eventos"].append((3, agora, volta))
                heapq.heappush(eventos, (volta, ordem, "fila", i))
                ordem += 1
            else:
                t = agora
                for etapa, dur in ((4, r["externo"]), (5, r["d4"]),
                                   (6, r["d5"]), (7, r["d6"])):
                    if dur > 0:
                        r["eventos"].append((etapa, t, t + dur))
                        t += dur
                r["conclusao"] = t
        if (capturar and janela[0] <= agora <= janela[1]
                and len(fila) > pico):
            pico = len(fila)
            instantaneo = {"agora": agora, "fila": list(fila)}
        while livres and fila:
            escolhido = min(fila, key=lambda j: (chave(j, agora),
                                                 registos[j]["chegada"]))
            fila.remove(escolhido)
            e = registos[escolhido]
            dur = e["trabalho"] if e["fase"] == 0 else e["reanalise"]
            e["espera_fila"] += agora - e["na_fila"]
            e["eventos"].append((2, e["na_fila"], agora + dur))
            livres -= 1
            activos += 1
            maximo_activos = max(maximo_activos, activos)
            heapq.heappush(eventos, (agora + dur, ordem, "livre", escolhido))
            ordem += 1
    for r in registos:
        r["duracao"] = r["conclusao"] - r["chegada"]
        r["fora_prazo"] = r["duracao"] > PRAZOS[r["tipo"]]
    return {"registos": registos, "instantaneo": instantaneo,
            "max_activos": maximo_activos}


def medidos(registos):
    """Retira o arranque e o fim da simulação (150 processos de cada lado)."""
    return registos[DESCARTE:-DESCARTE]


def metricas(registos):
    m = medidos(registos)
    esperas = np.array([r["espera_fila"] for r in m])
    return {"fora_prazo": 100 * float(np.mean([r["fora_prazo"] for r in m])),
            "espera_media": float(esperas.mean()),
            "espera_p90": float(np.percentile(esperas, 90))}


# --------------------------------------------------------------------------
# 5. Conjunto de dados, treino e avaliação (H1 e H3)
# --------------------------------------------------------------------------
def conjunto_de_dados(sementes=(101, 102, 103)):
    linhas = []
    for c, (carga, pend) in enumerate(CENARIOS):
        for s in sementes:
            res = simular(gerar(s + 1000 * c, carga, pend), "FIFO",
                          {"media_restante": [0, 0, 0]})
            for r in medidos(res["registos"]):
                x = vector(r["tipo"], r["decorrido0"], r["pendencias"],
                           r["em_espera0"])
                linhas.append(dict(
                    zip(ATRIBUTOS, x), carga=carga, prop_pendencias=pend,
                    tipo=r["tipo"], duracao=r["duracao"],
                    restante=r["duracao"] - r["decorrido0"],
                    fora_prazo=int(r["fora_prazo"])))
    return pd.DataFrame(linhas)


def melhor_limiar(valores, reais):
    candidatos = np.unique(np.quantile(valores, np.linspace(0.01, 0.99, 197)))
    return float(max(candidatos, key=lambda t: f1_score(
        reais, valores >= t, zero_division=0)))


def treinar(dados):
    """Compara os modelos por validação cruzada e avalia no teste."""
    treino, teste = train_test_split(dados, test_size=0.30, random_state=42,
                                     stratify=dados["tipo"])
    X, y = treino[ATRIBUTOS].to_numpy(), treino["restante"].to_numpy()
    Xt, yt = teste[ATRIBUTOS].to_numpy(), teste["restante"].to_numpy()
    dobras = KFold(5, shuffle=True, random_state=42)
    media = treino.groupby("tipo")["restante"].mean()
    base_teste = teste["tipo"].map(media).to_numpy()

    # Linha de base também avaliada por validação cruzada.
    base_cv = np.zeros(len(treino))
    for a, b in dobras.split(X):
        m = treino.iloc[a].groupby("tipo")["restante"].mean()
        base_cv[b] = treino.iloc[b]["tipo"].map(m)

    def linha(nome, cv, pred):
        return {"modelo": nome, "mae_cv": mean_absolute_error(y, cv),
                "mae_teste": mean_absolute_error(yt, pred),
                "rmse_teste": math.sqrt(mean_squared_error(yt, pred))}

    tabela = [linha("Linha de base (média por tipo)", base_cv, base_teste)]
    ajustados = {}
    for nome, modelo in modelos_candidatos().items():
        cv = cross_val_predict(modelo, X, y, cv=dobras)
        modelo.fit(X, y)
        ajustados[nome] = (modelo, cv, modelo.predict(Xt))
        tabela.append(linha(nome, cv, ajustados[nome][2]))
    escolhido = min(ajustados,
                    key=lambda n: mean_absolute_error(y, ajustados[n][1]))
    modelo, cv, pred = ajustados[escolhido]

    # Limiares de risco, definidos apenas com os dados de treino.
    prazos = np.array(PRAZOS)
    d0, d0t = treino["tempo_decorrido"], teste["tempo_decorrido"]
    pz, pzt = prazos[treino["tipo"]], prazos[teste["tipo"]]
    razao = (d0.to_numpy() + cv) / pz
    reais = treino["fora_prazo"].to_numpy()
    alto = melhor_limiar(razao, reais)
    # Risco médio: o limiar que ainda apanha 90% dos atrasos do treino.
    medio = min(alto, float(np.quantile(razao[reais == 1], 0.10)))
    regra = melhor_limiar((d0 / pz).to_numpy(), reais)

    razao_t = (d0t.to_numpy() + pred) / pzt
    reais_t = teste["fora_prazo"].to_numpy()
    h3 = []
    for nome, previsto in (
            ("Classificador de risco (alto)", razao_t >= alto),
            ("Regra do tempo decorrido", (d0t / pzt).to_numpy() >= regra)):
        h3.append({"classificador": nome,
                   "precisao": precision_score(reais_t, previsto,
                                               zero_division=0),
                   "sensibilidade": recall_score(reais_t, previsto),
                   "f1": f1_score(reais_t, previsto)})
    return {
        "nome": escolhido, "modelo": modelo,
        "prever": previsor_rapido(modelo),
        "media_restante": [float(media[i]) for i in range(3)],
        "limiares": (medio, alto), "pesos": (1 / 3, 1 / 3, 1 / 3),
        "modelos": pd.DataFrame(tabela), "risco": pd.DataFrame(h3),
        "erros": (np.abs(pred - yt), np.abs(base_teste - yt)),
        "n_treino": len(treino), "n_teste": len(teste),
    }


# --------------------------------------------------------------------------
# 6. Gargalos (secção 3.5)
# --------------------------------------------------------------------------
def gargalos(registos, agora, margem=1.25):
    """
    Tempo médio, percentil 90 e pedidos presentes em cada etapa até 'agora'.
    Gargalo: média ou percentil 90 acima dos do conjunto vezes a margem.
    """
    duracoes = [[] for _ in ETAPAS]
    presentes = [0] * len(ETAPAS)
    for r in registos:
        for etapa, inicio, fim in r["eventos"]:
            if fim <= agora:
                duracoes[etapa].append(fim - inicio)
            elif inicio <= agora:
                presentes[etapa] += 1
    todas = np.concatenate([d for d in duracoes if d])
    media_geral, p90_geral = todas.mean(), np.percentile(todas, 90)
    saida = []
    for nome, d, n in zip(ETAPAS, duracoes, presentes):
        media = float(np.mean(d)) if d else 0.0
        p90 = float(np.percentile(d, 90)) if d else 0.0
        saida.append({"etapa": nome, "media": media, "p90": p90,
                      "presentes": n,
                      "gargalo": bool(media > margem * media_geral
                                      or p90 > margem * p90_geral)})
    return saida
