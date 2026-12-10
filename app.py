"""
Agente de IA — Vendas dos meus serviços de Desenvolvedor de Sistemas e Cientista de Dados
nas Redes Sociais. Dashboard Flask com duas abas: Computação Clássica e Computação Quântica.

Autor: Pedro Paulo Ribeiro — www.inforpop.com
"""
import os
from functools import lru_cache

from flask import Flask, jsonify, render_template, request

from agente.classico import AgenteVendasClassico
from agente.dados import REDES, SERVICOS
from agente import quantico

app = Flask(__name__)
app.json.sort_keys = False  # mantém a ordem do funil e das redes


@lru_cache(maxsize=1)
def agente():
    return AgenteVendasClassico()


@lru_cache(maxsize=1)
def resumo_classico():
    return agente().resumo()


@lru_cache(maxsize=1)
def resultados_quanticos():
    a, r = agente(), resumo_classico()
    return {
        "grover": quantico.grover_horarios(a.matriz_horarios()),
        "vqc": quantico.vqc_leads(a),
        "qaoa": quantico.qaoa_portfolio(r["por_rede"], orcamento_horas=10),
    }


@app.route("/")
def index():
    servicos = {k: v["nome"] for k, v in SERVICOS.items()}
    return render_template("index.html", redes=REDES, servicos=servicos)


@app.route("/api/classico")
def api_classico():
    return jsonify(resumo_classico())


@app.route("/api/quantico")
def api_quantico():
    return jsonify(resultados_quanticos())


@app.route("/api/responder", methods=["POST"])
def api_responder():
    d = request.get_json(force=True) or {}
    msg = (d.get("mensagem") or "").strip()
    if not msg:
        return jsonify({"erro": "Digite uma mensagem."}), 400
    return jsonify(agente().responder(msg[:1000], (d.get("nome") or "")[:60], d.get("rede", "LinkedIn")))


@app.route("/api/post", methods=["POST"])
def api_post():
    d = request.get_json(force=True) or {}
    rede = d.get("rede") if d.get("rede") in REDES else "LinkedIn"
    return jsonify(agente().gerar_post(rede, d.get("servico", "sistemas"), d.get("tom", "profissional")))


@app.route("/saude")
def saude():
    return {"status": "ok"}


# pré-calcula os modelos no boot (com `gunicorn --preload` isso roda uma única vez),
# assim nenhuma requisição ultrapassa o limite de 30 s do roteador do Heroku
if os.environ.get("PRECALCULAR", "1") == "1":
    resumo_classico()
    resultados_quanticos()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
