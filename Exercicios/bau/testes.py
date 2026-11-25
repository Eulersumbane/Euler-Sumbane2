"""Testes do gerador, do simulador e do módulo analítico (secções 3.8 e 4.3.3).

    python testes.py
"""

import unittest

import numpy as np

import modulo_bau as m


def pedido(i, chegada, tipo=0, trabalho=1.0):
    return dict(id=i, chegada=chegada, tipo=tipo, pendencias=0,
                trabalho=trabalho, reanalise=0.0, espera_req=0.0, externo=0.0,
                d1=0.1, d2=0.1, d4=0.1, d5=0.1, d6=0.1)


class Testes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grande = m.gerar(1, 0.85, 0.35, 40000)
        cls.simulado = m.simular(m.gerar(2), "FIFO")

    def test_01_duracoes_positivas(self):
        for p in self.grande:
            self.assertTrue(all(p[c] > 0 for c in
                                ("trabalho", "d1", "d2", "d4", "d5", "d6")))

    def test_02_proporcao_de_pendencias(self):
        prop = np.mean([p["pendencias"] > 0 for p in self.grande])
        self.assertAlmostEqual(prop, 0.35, delta=0.01)

    def test_03_proporcao_de_comerciais(self):
        prop = np.mean([p["tipo"] == 0 for p in self.grande])
        self.assertAlmostEqual(prop, 0.55, delta=0.01)

    def test_04_comercial_sem_parecer_externo(self):
        self.assertTrue(all(p["externo"] == 0 for p in self.grande
                            if p["tipo"] == 0))

    def test_05_carga_gerada(self):
        for carga in m.CARGAS:
            d = m.gerar(3, carga, 0.35, 40000)
            trabalho = sum(p["trabalho"] + p["reanalise"] for p in d)
            real = trabalho / (m.TECNICOS * d[-1]["chegada"])
            self.assertAlmostEqual(real, carga, delta=0.03)

    def test_06_mesma_semente_mesmo_conjunto(self):
        self.assertEqual(m.gerar(7), m.gerar(7))

    def test_07_todos_concluidos(self):
        r = self.simulado["registos"]
        self.assertEqual(len(r), m.PROCESSOS)
        self.assertTrue(all(p["conclusao"] > p["chegada"] for p in r))

    def test_08_nunca_mais_de_cinco_tecnicos(self):
        self.assertLessEqual(self.simulado["max_activos"], m.TECNICOS)

    def test_09_cada_regra_escolhe_o_pedido_esperado(self):
        # O pedido 0 ocupa o único técnico; 1, 2 e 3 ficam em espera.
        dados = [pedido(0, 0.0, trabalho=10), pedido(1, 1.0, tipo=1),
                 pedido(2, 2.0, tipo=0), pedido(3, 3.0, tipo=2)]
        modelo = {"media_restante": [1.0, 1.0, 16.0], "limiares": (0.7, 0.9),
                  "pesos": (0.0, 1.0, 0.0),
                  "prever": lambda x: 30.0 if x[0] else 1.0}
        # FIFO: o mais antigo; EDD: prazo mais próximo (comercial, dia 12);
        # folga: turístico (média alta); proposta: comercial (previsão alta).
        esperado = {"FIFO": 1, "EDD": 2, "Folga sem previsão": 3,
                    "Proposta": 2}
        for regra, primeiro in esperado.items():
            r = m.simular(dados, regra, modelo, tecnicos=1)["registos"]
            escolhido = min(r[1:], key=lambda p: p["conclusao"]
                            - p["d4"] - p["d5"] - p["d6"])["id"]
            self.assertEqual(escolhido, primeiro, regra)

    def test_10_formula_da_prioridade(self):
        p, valores, termos = m.prioridade(
            total_previsto=15, decorrido=5, prazo=10, limiares=(0.7, 0.9),
            pesos=(0.2, 0.5, 0.3))
        self.assertEqual(valores, (1.0, 1.0, 0.5))
        self.assertAlmostEqual(p, 0.85)
        self.assertAlmostEqual(sum(termos), p)


if __name__ == "__main__":
    unittest.main(verbosity=2)
