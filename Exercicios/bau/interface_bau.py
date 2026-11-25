"""
Interface web de demonstração (ecrãs especificados na secção 4.4.5).

    python interface_bau.py

Só consulta pedidos simulados. A única coisa gravada é a decisão do técnico
(decisoes.csv). Não tem autenticação nem perfis de utilizador.
"""

import csv
import json
import sys
import webbrowser
from datetime import datetime
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd

import modulo_bau as m

AQUI = Path(__file__).parent
DECISOES = AQUI / "decisoes.csv"
RESULTADOS = AQUI / "resultados"
RISCOS = {1.0: ("Alto", "vermelho"), 0.5: ("Médio", "amarelo"),
          0.0: ("Baixo", "verde")}


class Sistema:
    def __init__(self, decisoes=DECISOES):
        self.decisoes = Path(decisoes)
        self.modelo = m.treinar(m.conjunto_de_dados())
        ficheiro = RESULTADOS / "resumo.json"
        self.calibrado = ficheiro.exists()
        if self.calibrado:
            info = json.loads(ficheiro.read_text(encoding="utf-8"))
            self.modelo["pesos"] = tuple(info["pesos"])
        # Cenário de demonstração: carga 85%, 35% de pedidos com pendências.
        sim = m.simular(m.gerar(2026, 0.85, 0.35), "Proposta", self.modelo,
                        capturar=True)
        self.registos = sim["registos"]
        self.agora = sim["instantaneo"]["agora"]
        self.fila = [self.avaliar(self.registos[i])
                     for i in sim["instantaneo"]["fila"]]
        self.fila.sort(key=lambda p: (-p["P"], p["chegada"]))
        chegada = sorted(self.fila, key=lambda p: p["chegada"])
        for n, p in enumerate(self.fila, 1):
            p["ordem"] = n
        for n, p in enumerate(chegada, 1):
            p["ordem_chegada"] = n

    def calcular(self, tipo, decorrido, total):
        prazo = m.PRAZOS[tipo]
        p, valores, termos = m.prioridade(
            total, decorrido, prazo, self.modelo["limiares"],
            self.modelo["pesos"])
        return {"tipo": tipo, "decorrido": decorrido, "total": total,
                "prazo": prazo, "P": p, "valores": valores, "termos": termos}

    def avaliar(self, r):
        decorrido = self.agora - r["chegada"]
        d = self.calcular(r["tipo"], decorrido,
                          max(r["total_previsto"], decorrido))
        d.update(codigo=f"P-{r['id']:04d}", id=r["id"], chegada=r["chegada"],
                 pendencias=r["pendencias"], fase=r["fase"],
                 na_fila=self.agora - r["na_fila"])
        return d

    def ler_decisoes(self):
        if not self.decisoes.exists():
            return []
        with open(self.decisoes, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def registar(self, codigo, decisao, motivo):
        if codigo not in {p["codigo"] for p in self.fila}:
            raise ValueError("Pedido desconhecido.")
        if decisao not in ("Aceite", "Contrariada"):
            raise ValueError("Escolha uma decisão.")
        motivo = " ".join(motivo.split())[:200]
        if decisao == "Contrariada" and not motivo:
            raise ValueError("Escreva o motivo para contrariar a recomendação.")
        # Evita que uma folha de cálculo leia o texto como fórmula.
        if motivo.startswith(("=", "+", "-", "@")):
            motivo = "'" + motivo
        novo = not self.decisoes.exists()
        with open(self.decisoes, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if novo:
                w.writerow(["data", "pedido", "decisao", "motivo"])
            w.writerow([datetime.now().strftime("%d/%m/%Y %H:%M"), codigo,
                        decisao, motivo])


CSS = """
*{box-sizing:border-box}
body{margin:0;font-family:Segoe UI,system-ui,Arial,sans-serif;background:#f3f5f9;
 color:#172033;display:flex;min-height:100vh}
a{color:#1d5fd1;text-decoration:none}
aside{width:236px;background:#0f1f3a;color:#fff;padding:22px 14px;flex-shrink:0}
aside b{display:block;padding:0 10px;font-size:17px}
aside small{display:block;color:#93a4c3;padding:2px 10px 20px}
nav a{display:block;color:#c5d0e6;padding:11px 12px;border-radius:8px;margin-bottom:4px;
 font-size:14px}
nav a:hover{background:#1a2f55}nav a.activo{background:#2f7cf6;color:#fff;font-weight:600}
main{flex:1;padding:26px 30px;min-width:0}h1{font-size:23px;margin:0}
.sub{margin:5px 0 20px;color:#64708a;font-size:14px}h2{font-size:16px;margin:0 0 14px}
.grelha{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px}
.cartao,.caixa{background:#fff;border:1px solid #e4e9f2;border-radius:12px;padding:18px}
.cartao{border-top:4px solid #2f7cf6}.cartao.vermelho{border-top-color:#dc3545}
.cartao.amarelo{border-top-color:#e8a317}.cartao.verde{border-top-color:#1f9d57}
.cartao span{font-size:13px;color:#64708a}.cartao b{display:block;font-size:28px;margin-top:6px}
.caixa{margin-top:18px;overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px}
th{font-size:12px;text-transform:uppercase;color:#64708a;text-align:left;padding:8px}
td{padding:10px 8px;border-top:1px solid #edf0f6}
.etiqueta{padding:4px 10px;border-radius:20px;font-size:12px;font-weight:600;white-space:nowrap}
.etiqueta.vermelho{background:#fde4e6;color:#a31526}.etiqueta.amarelo{background:#fff1c7;color:#775100}
.etiqueta.verde{background:#dbf4e5;color:#11663a}
button{background:#2f7cf6;color:#fff;border:0;border-radius:8px;padding:11px 18px;
 font-family:inherit;font-size:14px;font-weight:600;cursor:pointer}
form{display:flex;gap:14px;flex-wrap:wrap;align-items:flex-end}
label{display:flex;flex-direction:column;gap:6px;font-size:13px;font-weight:600}
input,select{padding:10px;border:1px solid #cdd5e4;border-radius:8px;font-size:14px;background:#fff}
.alerta{padding:12px 16px;border-radius:8px;margin-bottom:14px;background:#fde4e6;color:#a31526}
.trilho{background:#edf0f6;border-radius:6px;min-width:120px}
.trilho i{display:block;height:12px;border-radius:6px;background:#2f7cf6}
@media(max-width:760px){body{display:block}aside{width:auto}nav{display:flex;flex-wrap:wrap}
 main{padding:18px 16px}}
"""

MENU = [("/", "Fila de processos"), ("/etapas", "Painel de etapas"),
        ("/simular", "Simular um pedido"), ("/resultados", "Resultados")]


def moldura(activo, titulo, sub, corpo):
    menu = "".join(
        f'<a href="{u}" class="{"activo" if u == activo else ""}">{n}</a>'
        for u, n in MENU)
    return f"""<!doctype html><html lang="pt"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(titulo)} | Camada de optimização</title><style>{CSS}</style></head>
<body><aside><b>Optimização e-BAU</b><small>Protótipo académico, dados sintéticos</small>
<nav>{menu}</nav></aside><main><h1>{escape(titulo)}</h1><p class="sub">{sub}</p>
{corpo}</main></body></html>"""


def etiqueta(valor):
    nome, cor = RISCOS[valor]
    return f'<span class="etiqueta {cor}">{nome}</span>'


def cartao(rotulo, valor, cor=""):
    return f'<div class="cartao {cor}"><span>{rotulo}</span><b>{valor}</b></div>'


def tabela(cabecalho, linhas):
    h = "".join(f"<th>{c}</th>" for c in cabecalho)
    b = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in l) + "</tr>"
                for l in linhas)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def pagina_fila(s, q):
    n = {v: sum(p["valores"][0] == v for p in s.fila) for v in RISCOS}
    cartoes = cartao("Pedidos em espera", len(s.fila)) + "".join(
        cartao(f"Risco {RISCOS[v][0].lower()}", n[v], RISCOS[v][1])
        for v in (1.0, 0.5, 0.0))
    linhas = [(p["ordem"], f'<a href="/pedido?id={p["id"]}"><b>{p["codigo"]}</b></a>',
               m.TIPOS[p["tipo"]], p["pendencias"], f'{p["decorrido"]:.1f}',
               f'{p["total"]:.1f}', f'{p["prazo"]:.0f}', etiqueta(p["valores"][0]),
               f'{p["P"]:.3f}', f'{p["ordem_chegada"]}.º') for p in s.fila]
    corpo = f'<div class="grelha">{cartoes}</div><div class="caixa">' + tabela(
        ["Ordem proposta", "Pedido", "Tipo", "Pendências", "Dias decorridos",
         "Duração prevista", "Prazo", "Risco", "P", "Ordem de chegada"],
        linhas) + "</div>"
    return moldura("/", "Fila de processos",
                   "Fila da análise técnica no momento de maior acumulação do "
                   "cenário (85% de carga, 35% com pendências). "
                   "Trata-se primeiro o pedido de maior P.", corpo)


def pagina_pedido(s, q, erro=""):
    p = next((p for p in s.fila if str(p["id"]) == q.get("id")), None)
    if p is None:
        return None
    nomes = ["R: nível de risco", "F: urgência (folga)", "T: tempo decorrido"]
    termos = [(n, f"{v:.3f}", f"{w:.2f}", f"<b>{c:.3f}</b>")
              for n, v, w, c in zip(nomes, p["valores"], s.modelo["pesos"],
                                    p["termos"])]
    dados = [("Tipo", m.TIPOS[p["tipo"]]), ("Pendências", p["pendencias"]),
             ("Situação", "Reanálise após pendências" if p["fase"]
              else "Primeira análise"),
             ("Dias desde a entrada", f'{p["decorrido"]:.1f}'),
             ("Dias nesta fila", f'{p["na_fila"]:.1f}'),
             ("Duração total prevista", f'{p["total"]:.1f} dias'),
             ("Prazo de referência", f'{p["prazo"]:.0f} dias'),
             ("Previsto / prazo", f'{p["total"] / p["prazo"]:.2f}')]
    feitas = [(escape(d["data"]), escape(d["decisao"]), escape(d["motivo"]))
              for d in s.ler_decisoes() if d["pedido"] == p["codigo"]]
    aviso = f'<div class="alerta">{escape(erro)}</div>' if erro else ""
    corpo = f"""{aviso}<div class="grelha">
{cartao("Ordem proposta", f'{p["ordem"]}.º')}
{cartao("Ordem de chegada", f'{p["ordem_chegada"]}.º')}
{cartao("Prioridade P", f'{p["P"]:.3f}')}
{cartao("Risco", etiqueta(p["valores"][0]), RISCOS[p["valores"][0]][1])}</div>
<div class="caixa"><h2>Porque esta prioridade: P = w1·R + w2·F + w3·T</h2>
{tabela(["Factor", "Valor", "Peso", "Contribuição"], termos)}</div>
<div class="caixa"><h2>Dados do pedido</h2>{tabela(["Campo", "Valor"], dados)}</div>
<div class="caixa"><h2>Decisão do técnico</h2><form method="post" action="/decisao">
<input type="hidden" name="id" value="{p["id"]}">
<label>Recomendação<select name="decisao"><option>Aceite</option>
<option>Contrariada</option></select></label>
<label style="flex:1">Motivo (obrigatório se contrariar)
<input name="motivo" maxlength="200"></label><button>Registar decisão</button></form>
{tabela(["Data", "Decisão", "Motivo"], feitas) if feitas else ""}</div>"""
    return moldura("/", p["codigo"], '<a href="/">Voltar à fila</a>', corpo)


def pagina_etapas(s, q):
    etapas = m.gargalos(s.registos, s.agora)
    maximo = max(e["media"] for e in etapas) or 1
    linhas = [(e["etapa"], f'{e["media"]:.1f}',
               f'<div class="trilho"><i style="width:{100 * e["media"] / maximo:.0f}%"></i></div>',
               f'{e["p90"]:.1f}', e["presentes"],
               '<span class="etiqueta vermelho">Gargalo</span>' if e["gargalo"]
               else '<span class="etiqueta verde">Normal</span>') for e in etapas]
    corpo = '<div class="caixa">' + tabela(
        ["Etapa", "Tempo médio (dias)", "", "Percentil 90", "Pedidos presentes",
         "Estado"], linhas) + """</div><div class="caixa">Gargalo: tempo médio ou
percentil 90 acima de 1,25 vezes o do conjunto das passagens. A etapa 3 inclui a
espera na fila. As esperas pelo requerente e por parecer externo não dependem
do técnico do BAU.</div>"""
    return moldura("/etapas", "Painel de etapas",
                   "Onde os pedidos se acumulam, para o gestor", corpo)


def pagina_simular(s, q):
    erro, resultado = "", ""
    tipo, pend, dias = q.get("tipo", "1"), q.get("pend", "0"), q.get("dias", "2")
    if q:
        try:
            t, n, d = int(tipo), int(pend), float(dias.replace(",", "."))
            if t not in (0, 1, 2) or not 0 <= n <= 3 or not 0 <= d <= 30:
                raise ValueError
            x = m.vector(t, d, n, len(s.fila))
            r = s.calcular(t, d, d + max(0.0, s.modelo["prever"](x)))
            ordem = 1 + sum(p["P"] >= r["P"] for p in s.fila)
            resultado = f"""<div class="caixa"><h2>Resultado</h2><div class="grelha">
{cartao("Duração total prevista", f'{r["total"]:.1f} dias')}
{cartao("Prazo de referência", f'{r["prazo"]:.0f} dias')}
{cartao("Risco", etiqueta(r["valores"][0]), RISCOS[r["valores"][0]][1])}
{cartao("Prioridade P", f'{r["P"]:.3f}')}
{cartao("Posição na fila actual", f'{ordem}.º de {len(s.fila) + 1}')}</div></div>"""
        except ValueError:
            erro = ('<div class="alerta">Use 0 a 3 pendências e 0 a 30 dias '
                    "decorridos.</div>")
    tipos = "".join(
        f'<option value="{i}" {"selected" if str(i) == tipo else ""}>{n}</option>'
        for i, n in enumerate(m.TIPOS))
    corpo = f"""{erro}<div class="caixa"><form action="/simular">
<label>Tipo<select name="tipo">{tipos}</select></label>
<label>Pendências<input type="number" name="pend" min="0" max="3" required
 value="{escape(pend)}"></label>
<label>Dias desde a entrada<input type="number" name="dias" min="0" max="30" step="0.5"
 required value="{escape(dias)}"></label><button>Calcular</button></form></div>{resultado}"""
    return moldura("/simular", "Simular um pedido",
                   "Cálculo hipotético: nada é gravado nem acrescentado à fila",
                   corpo)


def pagina_resultados(s, q):
    pesos = ", ".join(f"w{i} = {w:.1f}" for i, w in enumerate(s.modelo["pesos"], 1))
    corpo = f'<div class="caixa">Modelo escolhido: <b>{s.modelo["nome"]}</b>. Pesos: {pesos}.</div>'
    for titulo, nome in (("H1: erro de previsão (dias)", "h1_modelos"),
                         ("H2: média das repetições por regra", "h2_resumo"),
                         ("H3: detecção de atrasos", "h3_risco")):
        f = RESULTADOS / f"{nome}.csv"
        if f.exists():
            t = pd.read_csv(f).round(3)
            corpo += (f'<div class="caixa"><h2>{titulo}</h2>' + tabela(
                list(t.columns), t.itertuples(index=False)) + "</div>")
        else:
            corpo += ('<div class="caixa">Sem ficheiros. Corra '
                      "<b>python experimento.py</b>.</div>")
            break
    return moldura("/resultados", "Resultados",
                   "Dados sintéticos; não representam o desempenho do BAU", corpo)


PAGINAS = {"/": pagina_fila, "/pedido": pagina_pedido,
           "/etapas": pagina_etapas, "/simular": pagina_simular,
           "/resultados": pagina_resultados}


def criar_servidor(s, porta):
    class Pedidos(BaseHTTPRequestHandler):
        def responder(self, html, codigo=200):
            if html is None:
                self.send_error(404)
                return
            corpo = html.encode("utf-8")
            self.send_response(codigo)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(corpo)))
            self.end_headers()
            self.wfile.write(corpo)

        def do_GET(self):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            pagina = PAGINAS.get(url.path)
            self.responder(pagina(s, q) if pagina else None)

        def do_POST(self):
            origem = self.headers.get("Origin")
            if origem and urlparse(origem).netloc != self.headers.get("Host"):
                self.send_error(403)
                return
            if urlparse(self.path).path != "/decisao":
                self.send_error(404)
                return
            tamanho = min(int(self.headers.get("Content-Length", 0)), 5000)
            q = {k: v[0] for k, v in parse_qs(
                self.rfile.read(tamanho).decode("utf-8", "replace")).items()}
            codigo = next((p["codigo"] for p in s.fila
                           if str(p["id"]) == q.get("id")), "")
            try:
                s.registar(codigo, q.get("decisao", ""), q.get("motivo", ""))
            except ValueError as erro:
                self.responder(pagina_pedido(s, q, str(erro)), 400)
                return
            self.send_response(303)
            self.send_header("Location", f"/pedido?id={int(q['id'])}")
            self.end_headers()

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", porta), Pedidos)


def main():
    print("A treinar os modelos (pode demorar um minuto)...", flush=True)
    s = Sistema()
    try:
        servidor = criar_servidor(s, 8060)
    except OSError:
        servidor = criar_servidor(s, 0)
    endereco = f"http://127.0.0.1:{servidor.server_port}"
    print(f"Interface em {endereco}  (Ctrl+C para parar)")
    if "--sem-navegador" not in sys.argv:
        webbrowser.open(endereco)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nEncerrado.")


if __name__ == "__main__":
    main()
