"""
Dados do agente de vendas: catálogo de serviços, corpus de mensagens das redes
sociais (para treinar o classificador de intenção) e gerador de leads sintéticos.

Os leads são sintéticos e reprodutíveis (seed fixa) para que o dashboard funcione
sem acesso às APIs das redes sociais. Para produção, substitua `gerar_leads()`
pela coleta real (API do LinkedIn, Meta Graph API, X API, YouTube Data API).
"""
import numpy as np

REDES = ["LinkedIn", "Instagram", "Facebook", "X (Twitter)", "YouTube"]

SERVICOS = {
    "sistemas": {
        "nome": "Desenvolvimento de Sistemas",
        "descricao": "sistemas web e desktop sob medida em Python, .NET e MySQL",
        "palavras": ["sistema", "software", "aplicativo", "app", "site", "web", "erp",
                     "cadastro", "programa", "desenvolver", "desenvolvimento", ".net", "python"],
    },
    "dados": {
        "nome": "Ciência de Dados",
        "descricao": "análise de dados, modelos preditivos e machine learning",
        "palavras": ["dados", "análise", "analise", "previsão", "previsao", "modelo",
                     "machine learning", "estatística", "estatistica", "planilha", "relatório"],
    },
    "dashboards": {
        "nome": "Dashboards e BI",
        "descricao": "painéis interativos em Flask, Power BI e indicadores de negócio",
        "palavras": ["dashboard", "painel", "bi", "power bi", "indicador", "kpi", "gráfico", "grafico"],
    },
    "ia": {
        "nome": "Agentes de IA e Automação",
        "descricao": "agentes com LLMs, chatbots e automação de processos",
        "palavras": ["ia", "inteligência artificial", "inteligencia artificial", "chatbot", "bot",
                     "agente", "automação", "automacao", "automatizar", "llm", "gpt", "claude"],
    },
    "quantica": {
        "nome": "Computação Quântica",
        "descricao": "consultoria e protótipos de algoritmos quânticos (Grover, QAOA, VQC)",
        "palavras": ["quântica", "quantica", "quântico", "quantico", "qubit", "qiskit"],
    },
}

INTENCOES = {
    "interesse_compra": "Interesse em contratar",
    "pedido_orcamento": "Pedido de orçamento",
    "duvida_tecnica": "Dúvida técnica",
    "elogio": "Elogio / engajamento",
    "spam": "Spam / irrelevante",
}

# Corpus de treino do classificador de intenção (comentários e DMs típicos)
CORPUS = {
    "interesse_compra": [
        "preciso de ajuda para criar um sistema de estoque",
        "quero contratar você para um projeto",
        "tenho uma empresa e preciso de um software de gestão",
        "busco profissional para fazer análise preditiva",
        "quero implantar inteligência artificial na minha empresa",
        "você pode desenvolver um painel de vendas para nós?",
        "estamos contratando consultoria em ciência de dados",
        "quero automatizar planilhas da empresa com python",
        "preciso de alguém para fazer o site da minha clínica",
        "tenho interesse no seu serviço de chatbot",
        "tenho interesse em contratar seus serviços",
        "preciso de um desenvolvedor para criar um sistema para minha empresa",
        "quero fazer um dashboard para minha loja, você faz?",
        "estou procurando alguém para desenvolver um aplicativo",
        "você atende empresas pequenas? quero automatizar meu atendimento",
        "gostaria de contratar uma análise de dados das minhas vendas",
        "preciso de um chatbot com inteligência artificial no meu whatsapp",
        "minha empresa precisa de um cientista de dados, podemos conversar?",
        "quero um sistema de cadastro de clientes, você faz?",
        "procuro freelancer python para projeto de machine learning",
        "vamos marcar uma reunião para falar do meu projeto",
        "tenho um projeto de BI e quero sua ajuda",
        "quero um agente de ia que responda meus clientes",
        "preciso modernizar o sistema da empresa, pode me ajudar?",
    ],
    "pedido_orcamento": [
        "qual o custo de um projeto de ciência de dados?",
        "quanto sai um sistema de estoque?",
        "me envia o valor do serviço",
        "quanto custa um chatbot para whatsapp?",
        "preço de um painel em power bi",
        "qual o valor da hora de consultoria?",
        "quanto fica para automatizar minhas planilhas?",
        "consegue me passar um valor aproximado?",
        "orçamento para um sistema de gestão",
        "quanto custaria o projeto completo?",
        "quanto custa um sistema desse?",
        "qual o valor para fazer um dashboard?",
        "me passa um orçamento por favor",
        "quanto você cobra por hora?",
        "qual o preço de um chatbot?",
        "pode me enviar uma proposta com valores?",
        "quanto fica um site com área administrativa?",
        "faz orçamento sem compromisso?",
        "qual o investimento para um modelo de previsão de vendas?",
        "valores para desenvolver um aplicativo de agendamento",
        "me manda o preço no privado",
        "aceita parcelar o pagamento do projeto?",
        "tem tabela de preços dos serviços?",
    ],
    "duvida_tecnica": [
        "qual linguagem é melhor para ciência de dados?",
        "como funciona regressão logística?",
        "o que é um qubit?",
        "como criar uma api em flask?",
        "qual a diferença entre ia e machine learning?",
        "como hospedar um site python?",
        "o que é tf-idf?",
        "como funciona o actor-critic?",
        "para que serve o deep q-network?",
        "como normalizar os dados antes do treino?",
        "qual a diferença entre machine learning e deep learning?",
        "como funciona o algoritmo de grover?",
        "flask ou django para um projeto pequeno?",
        "como faço deploy no heroku?",
        "o que é pca em ciência de dados?",
        "qual banco de dados você recomenda, mysql ou postgres?",
        "como treinar um modelo com poucos dados?",
        "computação quântica já é usada na prática?",
        "como conectar python com mysql?",
        "qual biblioteca usar para gráficos em python?",
        "como funciona um agente de ia com llm?",
        "o que é qaoa?",
        "como evitar overfitting no modelo?",
    ],
    "elogio": [
        "muito obrigado pela dica",
        "sensacional, parabéns",
        "que trabalho bonito",
        "conteúdo excelente, continue assim",
        "parabéns pela conquista do diploma",
        "amei o post",
        "que orgulho da sua trajetória",
        "top demais, valeu",
        "post muito útil",
        "sua dedicação é exemplo",
        "parabéns pelo trabalho, muito inspirador",
        "excelente conteúdo, obrigado por compartilhar",
        "sua história é incrível, parabéns",
        "que post top, aprendi muito",
        "muito bom o seu livro",
        "admiro muito sua trajetória na tecnologia",
        "show de bola esse projeto",
        "ótima explicação, bem didático",
        "inspiração para todos nós, parabéns",
        "conteúdo de qualidade como sempre",
        "adorei o dashboard, ficou lindo",
        "você é referência na área",
    ],
    "spam": [
        "ganhe seguidores grátis agora",
        "promoção de curso por 1 real",
        "clique no link e receba pix",
        "trabalhe em casa e ganhe 5 mil",
        "descubra o segredo para ficar rico",
        "sorteio de celular no meu perfil",
        "venda de likes e views",
        "dinheiro rápido sem sair de casa",
        "confira apostas com bônus",
        "acesse o link da bio e ganhe",
        "ganhe dinheiro fácil clique no link",
        "sigam meu perfil e ganhem seguidores",
        "promoção imperdível de criptomoedas",
        "compre seguidores baratos agora",
        "clique aqui e ganhe um iphone",
        "renda extra trabalhando 1 hora por dia",
        "me segue que eu sigo de volta",
        "invista em bitcoin e fique rico",
        "link na bio para ganhar prêmios",
        "oferta relâmpago de curso milionário",
        "você foi sorteado, clique para resgatar",
        "aumente seus likes com nosso robô",
    ],
}

NOMES = ["Ana", "Bruno", "Carla", "Diego", "Eduarda", "Felipe", "Gabriela", "Henrique",
         "Isabela", "João", "Karina", "Lucas", "Mariana", "Nelson", "Olívia", "Paulo",
         "Renata", "Sérgio", "Tatiane", "Vinícius", "Juliana", "Marcos", "Fernanda", "Rafael"]
SOBRENOMES = ["Silva", "Souza", "Oliveira", "Santos", "Lima", "Costa", "Pereira", "Almeida",
              "Ferreira", "Rodrigues", "Gomes", "Martins", "Araújo", "Barbosa", "Rocha"]
CARGOS = [("CEO / Sócio(a)", 1), ("Diretor(a)", 1), ("Gerente de TI", 1), ("Empreendedor(a)", 1),
          ("Coordenador(a)", 1), ("Analista", 0), ("Desenvolvedor(a)", 0), ("Estudante", 0)]

DIAS = ["Segunda", "Ter–Qua", "Qui–Sex", "Fim de semana"]
PERIODOS = ["08h–11h", "11h–14h", "14h–18h", "18h–22h"]

_BONUS_REDE = {"LinkedIn": 0.8, "Instagram": 0.2, "Facebook": 0.0, "X (Twitter)": -0.1, "YouTube": 0.1}
_BONUS_INTENCAO = {"interesse_compra": 1.9, "pedido_orcamento": 1.6, "duvida_tecnica": 0.5,
                   "elogio": 0.0, "spam": -2.0}
# efeito do horário (dia, período) na conversão: dias úteis de manhã/noite rendem mais
_BONUS_SLOT = np.array([
    [0.3, 0.1, 0.0, 0.2],
    [0.5, 0.2, 0.1, 0.6],
    [0.4, 0.2, 0.0, 0.3],
    [-0.4, -0.2, -0.3, 0.0],
])


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def gerar_leads(n=420, seed=42):
    """Gera leads sintéticos vindos de comentários/DMs nas redes sociais."""
    rng = np.random.default_rng(seed)
    intencoes = list(CORPUS.keys())
    pesos_int = np.array([0.22, 0.18, 0.22, 0.26, 0.12])
    pesos_rede = np.array([0.34, 0.24, 0.16, 0.12, 0.14])
    servicos = list(SERVICOS.keys())
    leads = []
    for i in range(n):
        rede = REDES[rng.choice(len(REDES), p=pesos_rede)]
        cargo, decisor = CARGOS[rng.integers(len(CARGOS))]
        intencao = intencoes[rng.choice(len(intencoes), p=pesos_int)]
        msg = CORPUS[intencao][rng.integers(len(CORPUS[intencao]))]
        dia, periodo = int(rng.integers(4)), int(rng.integers(4))
        engaj = float(rng.beta(2, 5))
        interacoes = int(rng.poisson(3))
        seguidores = int(rng.lognormal(6.5, 1.2))
        tempo_resp = float(rng.exponential(10))  # horas até a 1ª resposta
        z = (-2.3 + 1.3 * decisor + _BONUS_INTENCAO[intencao] + 2.2 * engaj
             + 0.18 * interacoes - 0.06 * tempo_resp + _BONUS_REDE[rede]
             + _BONUS_SLOT[dia, periodo] + rng.normal(0, 0.6))
        convert = int(rng.random() < _sigmoid(z))
        leads.append({
            "id": i + 1,
            "nome": f"{NOMES[rng.integers(len(NOMES))]} {SOBRENOMES[rng.integers(len(SOBRENOMES))]}",
            "rede": rede, "cargo": cargo, "decisor": decisor,
            "mensagem": msg, "intencao_real": intencao,
            "servico": servicos[rng.integers(len(servicos))],
            "dia": dia, "periodo": periodo,
            "engajamento": round(engaj, 3), "interacoes": interacoes,
            "seguidores": seguidores, "tempo_resposta_h": round(tempo_resp, 1),
            "converteu": convert,
        })
    return leads
