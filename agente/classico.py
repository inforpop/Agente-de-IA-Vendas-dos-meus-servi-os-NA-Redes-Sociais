"""
Agente de vendas — Computação Clássica.

Pipeline do agente:
  1. Classifica a intenção de cada comentário/DM (TF-IDF + Regressão Logística).
  2. Pontua cada lead com a probabilidade de conversão (Regressão Logística).
  3. Identifica o serviço de interesse (palavras-chave do catálogo).
  4. Redige a resposta personalizada (LLM, se configurado, ou modelos internos).
  5. Prioriza os leads e recomenda os melhores horários para postar.
  6. Gera posts de divulgação adaptados a cada rede social.
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import llm
from .dados import (CORPUS, DIAS, INTENCOES, PERIODOS, REDES, SERVICOS, gerar_leads)

CONTATOS = ("📞 www.inforpop.com | 📱 WhatsApp 55 21 99961-8643 | "
            "✉️ inforpop@hotmail.com")

NOMES_FEATURES = (["Decisor", "Engajamento", "Interações", "Seguidores (log)", "Tempo de resposta (h)"]
                  + [f"Rede: {r}" for r in REDES]
                  + [f"Intenção: {INTENCOES[i]}" for i in INTENCOES]
                  + [f"Horário: {d} {p}" for d in DIAS for p in PERIODOS])


class AgenteVendasClassico:
    def __init__(self, seed=42):
        self.leads = gerar_leads(seed=seed)
        self._treinar_classificador_intencao()
        self._treinar_modelo_conversao()

    # ---------- 1. Intenção ----------
    def _treinar_classificador_intencao(self):
        textos, rotulos = [], []
        for intencao, frases in CORPUS.items():
            textos += frases
            rotulos += [intencao] * len(frases)
        self.clf_intencao = make_pipeline(
            # n-gramas de caracteres generalizam melhor em português (plural, acentos, erros de digitação)
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, strip_accents="unicode"),
            LogisticRegression(max_iter=3000, C=10.0),
        )
        self.acc_intencao_cv = float(np.mean(cross_val_score(
            self.clf_intencao, textos, rotulos, cv=StratifiedKFold(5, shuffle=True, random_state=0))))
        self.clf_intencao.fit(textos, rotulos)

    def classificar(self, mensagem):
        proba = self.clf_intencao.predict_proba([mensagem])[0]
        classes = self.clf_intencao.classes_
        i = int(np.argmax(proba))
        return classes[i], {c: round(float(p), 3) for c, p in zip(classes, proba)}

    # ---------- 2. Pontuação de leads ----------
    def _vetor(self, lead, intencao):
        rede = [1.0 if lead["rede"] == r else 0.0 for r in REDES]
        inten = [1.0 if intencao == i else 0.0 for i in INTENCOES]
        slot = [0.0] * 16
        slot[lead["dia"] * 4 + lead["periodo"]] = 1.0
        return [lead["decisor"], lead["engajamento"], lead["interacoes"],
                np.log1p(lead["seguidores"]), lead["tempo_resposta_h"]] + rede + inten + slot

    def _treinar_modelo_conversao(self):
        # a intenção usada como feature é a PREVISTA pelo classificador (como em produção)
        for lead in self.leads:
            lead["intencao"], _ = self.classificar(lead["mensagem"])
        X = np.array([self._vetor(l, l["intencao"]) for l in self.leads])
        y = np.array([l["converteu"] for l in self.leads])
        self.X, self.y = X, y
        Xtr, Xte, ytr, yte, idx_tr, idx_te = train_test_split(
            X, y, np.arange(len(y)), test_size=0.3, random_state=7, stratify=y)
        self.modelo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        self.modelo.fit(Xtr, ytr)
        p_te = self.modelo.predict_proba(Xte)[:, 1]
        self.metricas = {
            "acuracia": round(float(accuracy_score(yte, p_te >= 0.5)), 3),
            "auc": round(float(roc_auc_score(yte, p_te)), 3),
            "n_treino": int(len(ytr)), "n_teste": int(len(yte)),
        }
        self.idx_teste = idx_te
        p_all = self.modelo.predict_proba(X)[:, 1]
        for lead, p in zip(self.leads, p_all):
            lead["score"] = round(float(p), 3)
            lead["servico"] = self.detectar_servico(lead["mensagem"]) or lead["servico"]

    def importancia(self, top=10):
        coef = self.modelo[-1].coef_[0]
        ordem = np.argsort(-np.abs(coef))[:top]
        return [{"feature": NOMES_FEATURES[i], "peso": round(float(coef[i]), 3)} for i in ordem]

    # ---------- 3. Serviço ----------
    @staticmethod
    def detectar_servico(texto):
        t = texto.lower()
        melhor, pontos = None, 0
        for chave, s in SERVICOS.items():
            n = sum(1 for p in s["palavras"] if p in t)
            if n > pontos:
                melhor, pontos = chave, n
        return melhor

    # ---------- 4. Resposta ----------
    def responder(self, mensagem, nome="", rede="LinkedIn", usar_llm=True):
        intencao, proba = self.classificar(mensagem)
        servico = self.detectar_servico(mensagem)
        nome_s = SERVICOS[servico]["nome"] if servico else "desenvolvimento de sistemas e ciência de dados"
        saud = f"Olá, {nome.split()[0]}!" if nome else "Olá!"
        texto, fonte = None, "modelo interno"

        if intencao != "spam" and usar_llm:
            texto = llm.gerar(
                f"Responda a esta mensagem recebida no {rede} (intenção detectada: "
                f"{INTENCOES[intencao]}; serviço provável: {nome_s}). Nome do contato: "
                f"{nome or 'não informado'}. Mensagem: \"{mensagem}\". Máximo de 90 palavras, "
                f"termine convidando para conversar pelo WhatsApp.")
            if texto:
                fonte = f"LLM ({llm.MODELO})"

        if not texto:
            modelos = {
                "interesse_compra": (f"{saud} Obrigado pelo contato! Trabalho com {nome_s} e terei "
                                     "prazer em entender o seu projeto. Podemos marcar uma conversa "
                                     "rápida? Me chame no WhatsApp 55 21 99961-8643 ou acesse www.inforpop.com."),
                "pedido_orcamento": (f"{saud} Obrigado pelo interesse em {nome_s}. Para enviar um orçamento "
                                     "justo, preciso de alguns detalhes do projeto (objetivo, prazo e volume "
                                     "de dados/usuários). Me chame no WhatsApp 55 21 99961-8643 ou no e-mail "
                                     "inforpop@hotmail.com que preparo a proposta sem compromisso."),
                "duvida_tecnica": (f"{saud} Ótima pergunta! Vou preparar uma explicação objetiva sobre isso. "
                                   "Se for para um projeto seu, posso ajudar com "
                                   f"{nome_s}: me chame no WhatsApp 55 21 99961-8643."),
                "elogio": (f"{saud} Muito obrigado pelas palavras! Fico feliz que o conteúdo tenha sido útil. "
                           "Se precisar de sistemas, dados ou IA para o seu negócio, conte comigo: www.inforpop.com."),
                "spam": "— Mensagem classificada como spam: o agente não responde e sugere ocultar/denunciar.",
            }
            texto = modelos[intencao]
        prioridade = {"interesse_compra": "Alta", "pedido_orcamento": "Alta",
                      "duvida_tecnica": "Média", "elogio": "Baixa", "spam": "Ignorar"}[intencao]
        return {"intencao": intencao, "intencao_nome": INTENCOES[intencao], "probabilidades": proba,
                "servico": SERVICOS[servico]["nome"] if servico else "Não identificado",
                "prioridade": prioridade, "resposta": texto, "fonte": fonte}

    # ---------- 5. Priorização e horários ----------
    def ciclo_agente(self, top=12):
        """Simula um ciclo do agente sobre a caixa de entrada: prioriza e redige respostas."""
        # a fila de vendas foca em mensagens com potencial comercial
        candidatos = [l for l in self.leads
                      if l["intencao"] in ("interesse_compra", "pedido_orcamento", "duvida_tecnica")]
        candidatos.sort(key=lambda l: l["score"], reverse=True)
        saida = []
        for l in candidatos[:top]:
            # na fila usamos os modelos internos (rápido); o LLM fica para o atendimento individual
            r = self.responder(l["mensagem"], l["nome"], l["rede"], usar_llm=False)
            saida.append({"nome": l["nome"], "cargo": l["cargo"], "rede": l["rede"],
                          "mensagem": l["mensagem"], "intencao": INTENCOES[l["intencao"]],
                          "servico": SERVICOS[l["servico"]]["nome"], "score": l["score"],
                          "resposta": r["resposta"]})
        return saida

    def matriz_horarios(self):
        """Taxa de conversão observada × engajamento médio por (dia, período): 4×4 = 16 slots."""
        M = np.zeros((4, 4))
        for d in range(4):
            for p in range(4):
                g = [l for l in self.leads if l["dia"] == d and l["periodo"] == p]
                if g:
                    M[d, p] = np.mean([l["converteu"] for l in g]) * (0.5 + np.mean([l["engajamento"] for l in g]))
        return M

    def resumo(self):
        n = len(self.leads)
        por_rede = {r: {"leads": 0, "conversoes": 0, "score_medio": 0.0} for r in REDES}
        for l in self.leads:
            por_rede[l["rede"]]["leads"] += 1
            por_rede[l["rede"]]["conversoes"] += l["converteu"]
            por_rede[l["rede"]]["score_medio"] += l["score"]
        for r in REDES:
            if por_rede[r]["leads"]:
                por_rede[r]["score_medio"] = round(por_rede[r]["score_medio"] / por_rede[r]["leads"], 3)
        por_intencao = {INTENCOES[i]: sum(1 for l in self.leads if l["intencao"] == i) for i in INTENCOES}
        quentes = sum(1 for l in self.leads if l["score"] >= 0.6)
        funil = {
            "Interações nas redes": n,
            "Leads qualificados (não spam)": sum(1 for l in self.leads if l["intencao"] != "spam"),
            "Leads quentes (score ≥ 0,6)": quentes,
            "Conversões (entre os quentes)": sum(l["converteu"] for l in self.leads if l["score"] >= 0.6),
        }
        M = self.matriz_horarios()
        d, p = np.unravel_index(np.argmax(M), M.shape)
        return {
            "total_leads": n, "leads_quentes": quentes,
            "taxa_conversao": round(float(np.mean(self.y)), 3),
            "acuracia_intencao": round(self.acc_intencao_cv, 3),
            "metricas_conversao": self.metricas,
            "por_rede": por_rede, "por_intencao": por_intencao, "funil": funil,
            "horarios": {"dias": DIAS, "periodos": PERIODOS, "matriz": np.round(M, 3).tolist(),
                         "melhor": f"{DIAS[d]}, {PERIODOS[p]}"},
            "importancia": self.importancia(),
            "fila": self.ciclo_agente(),
            "llm": llm.disponivel(), "modelo_llm": llm.MODELO,
        }

    # ---------- 6. Posts ----------
    def gerar_post(self, rede, servico, tom="profissional"):
        s = SERVICOS.get(servico, SERVICOS["sistemas"])
        texto = llm.gerar(
            f"Escreva um post para o {rede} divulgando o serviço '{s['nome']}' ({s['descricao']}), "
            f"tom {tom}, com chamada para ação e hashtags. "
            + ("Máximo de 270 caracteres no total." if rede.startswith("X") else "Máximo de 150 palavras."))
        if texto:
            return {"post": texto, "fonte": f"LLM ({llm.MODELO})"}

        tags = {
            "sistemas": "#DesenvolvimentoDeSistemas #Python #DotNet #MySQL",
            "dados": "#CienciaDeDados #MachineLearning #Python #DataScience",
            "dashboards": "#Dashboard #BI #Flask #DataViz",
            "ia": "#InteligenciaArtificial #AgentesDeIA #LLM #Automacao",
            "quantica": "#ComputacaoQuantica #Qubits #Grover #QAOA",
        }[servico if servico in SERVICOS else "sistemas"]
        if rede.startswith("X"):
            post = (f"🚀 {s['nome']}: {s['descricao']}. Qualidade, Agilidade e Simplicidade "
                    f"desde 1987. Fale comigo: wa.me/5521999618643 {tags.split()[0]} {tags.split()[1]}")
            post = post[:280]
        elif rede == "LinkedIn":
            post = (f"Sua empresa precisa de {s['nome'].lower()}?\n\n"
                    f"Sou Pedro Paulo Ribeiro, desenvolvedor de sistemas desde 1987 e cientista de dados. "
                    f"Ofereço {s['descricao']}, com três compromissos:\n"
                    f"✅ Qualidade\n⚡ Agilidade\n🎯 Simplicidade\n\n"
                    f"Vamos conversar sobre o seu projeto?\n{CONTATOS}\n\n{tags} #PCD")
        elif rede == "Instagram":
            post = (f"✨ {s['nome']} ✨\n{s['descricao'].capitalize()}.\n\n"
                    f"Qualidade • Agilidade • Simplicidade\n"
                    f"📲 Chama no WhatsApp: 55 21 99961-8643\n🔗 www.inforpop.com\n\n{tags} #tecnologia")
        elif rede == "YouTube":
            post = (f"🎬 Neste vídeo mostro na prática como funciona {s['nome'].lower()}: "
                    f"{s['descricao']}.\n\n👉 Quer isso no seu negócio? {CONTATOS}\n\n{tags}")
        else:  # Facebook
            post = (f"📢 {s['nome']} para o seu negócio!\n{s['descricao'].capitalize()}, "
                    f"com Qualidade, Agilidade e Simplicidade.\n\nOrçamento sem compromisso:\n{CONTATOS}\n\n{tags}")
        return {"post": post, "fonte": "modelo interno"}
