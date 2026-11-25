"""
Experimento (secções 3.6 e 3.7): calibração dos pesos por procura em grelha,
quatro regras, seis cenários, 30 repetições e teste de Wilcoxon.

    python experimento.py            experimento completo
    python experimento.py --rapido   versão curta, só para confirmar que corre
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import modulo_bau as m

PASTA = Path(__file__).with_name("resultados")


def grelha(passos=10):
    """Pesos não negativos que somam 1, com passo de 0,1."""
    return [(a / passos, b / passos, (passos - a - b) / passos)
            for a in range(passos + 1) for b in range(passos + 1 - a)]


def calibrar(modelo, sementes):
    """Repetições de calibração distintas das usadas na avaliação."""
    conjuntos = [m.gerar(s + 100 * c, carga, pend)
                 for c, (carga, pend) in enumerate(m.CENARIOS)
                 for s in sementes]
    linhas = []
    for pesos in grelha():
        modelo["pesos"] = pesos
        res = [m.metricas(m.simular(p, "Proposta", modelo)["registos"])
               for p in conjuntos]
        linhas.append({"w1": pesos[0], "w2": pesos[1], "w3": pesos[2],
                       "fora_prazo": np.mean([r["fora_prazo"] for r in res]),
                       "espera_media": np.mean(
                           [r["espera_media"] for r in res])})
    tabela = pd.DataFrame(linhas).sort_values(["fora_prazo", "espera_media"])
    melhor = tabela.iloc[0]
    modelo["pesos"] = (float(melhor.w1), float(melhor.w2), float(melhor.w3))
    return tabela


def avaliar(modelo, repeticoes):
    linhas = []
    for c, (carga, pend) in enumerate(m.CENARIOS):
        for rep in range(repeticoes):
            processos = m.gerar(900000 + 1000 * c + rep, carga, pend)
            for regra in m.REGRAS:
                res = m.simular(processos, regra, modelo)
                linhas.append(dict(carga=carga, pendencias=pend, rep=rep,
                                   regra=regra,
                                   **m.metricas(res["registos"])))
        print(f"  cenário {c + 1}/{len(m.CENARIOS)} concluído", flush=True)
    return pd.DataFrame(linhas)


def testes_wilcoxon(repeticoes):
    linhas = []
    for (carga, pend), g in repeticoes.groupby(["carga", "pendencias"]):
        for metrica in ("fora_prazo", "espera_media", "espera_p90"):
            t = g.pivot(index="rep", columns="regra", values=metrica)
            for outra in m.REGRAS[:-1]:
                dif = t["Proposta"] - t[outra]
                p = float(wilcoxon(dif).pvalue) if dif.any() else 1.0
                linhas.append({
                    "carga": carga, "pendencias": pend, "metrica": metrica,
                    "comparacao": f"Proposta vs {outra}",
                    "diferenca_media": dif.mean(), "p": p,
                    "significativa": p < 0.05})
    return pd.DataFrame(linhas)


def correr(rapido=False):
    PASTA.mkdir(exist_ok=True)
    print("1/4 A gerar o conjunto de dados...", flush=True)
    dados = m.conjunto_de_dados()
    dados.to_csv(PASTA / "dados_sinteticos.csv", index=False)
    print("2/4 A treinar e comparar os modelos...", flush=True)
    modelo = m.treinar(dados)
    p_h1 = float(wilcoxon(modelo["erros"][0] - modelo["erros"][1]).pvalue)
    print("3/4 A calibrar os pesos...", flush=True)
    calib = calibrar(modelo, [501] if rapido else [501, 502, 503, 504, 505])
    print("4/4 A avaliar as quatro regras...", flush=True)
    reps = avaliar(modelo, 5 if rapido else 30)
    resumo = (reps.groupby(["carga", "pendencias", "regra"], sort=False)
              [["fora_prazo", "espera_media", "espera_p90"]]
              .mean().reset_index())
    modelo["modelos"].to_csv(PASTA / "h1_modelos.csv", index=False)
    modelo["risco"].to_csv(PASTA / "h3_risco.csv", index=False)
    calib.to_csv(PASTA / "calibracao.csv", index=False)
    reps.to_csv(PASTA / "h2_repeticoes.csv", index=False)
    resumo.to_csv(PASTA / "h2_resumo.csv", index=False)
    testes_wilcoxon(reps).to_csv(PASTA / "h2_wilcoxon.csv", index=False)
    info = {"modelo": modelo["nome"], "pesos": modelo["pesos"],
            "limiares": modelo["limiares"], "p_h1": p_h1,
            "n_treino": modelo["n_treino"], "n_teste": modelo["n_teste"],
            "repeticoes": 5 if rapido else 30}
    (PASTA / "resumo.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return modelo, resumo, info


if __name__ == "__main__":
    modelo, resumo, info = correr("--rapido" in sys.argv)
    pd.set_option("display.width", 120)
    print("\n", json.dumps(info, indent=2, ensure_ascii=False))
    print("\nH1\n", modelo["modelos"].round(3).to_string(index=False))
    print("\nH3\n", modelo["risco"].round(3).to_string(index=False))
    print("\nH2\n", resumo.round(2).to_string(index=False))
    print(f"\nFicheiros guardados em {PASTA}")
