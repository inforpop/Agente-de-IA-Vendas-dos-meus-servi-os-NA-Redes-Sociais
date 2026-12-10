"""
Integração opcional com LLM (Claude, da Anthropic).

Se a variável de ambiente ANTHROPIC_API_KEY estiver definida (no Heroku:
`heroku config:set ANTHROPIC_API_KEY=...`), o agente usa o LLM para redigir
respostas e posts. Sem a chave, o agente usa os modelos de texto internos,
e o dashboard funciona normalmente.
"""
import os

MODELO = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")

PERSONA = (
    "Você é o assistente de vendas de Pedro Paulo Ribeiro, desenvolvedor de sistemas desde 1987 "
    "e cientista de dados formado, pessoa com deficiência (PCD). Ele oferece: desenvolvimento de "
    "sistemas (Python, .NET, MySQL), ciência de dados, dashboards/BI, agentes de IA e automação, "
    "e consultoria em computação quântica. Valores: Qualidade, Agilidade e Simplicidade. "
    "Escreva em português do Brasil, com tom cordial e profissional, sem inventar preços ou prazos. "
    "Contatos: site www.inforpop.com, WhatsApp 55 21 99961-8643, e-mail inforpop@hotmail.com."
)


def disponivel():
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def gerar(prompt, max_tokens=500):
    """Retorna o texto gerado pelo LLM, ou None se indisponível/erro."""
    if not disponivel():
        return None
    try:
        import anthropic
        cliente = anthropic.Anthropic()
        resp = cliente.messages.create(
            model=MODELO, max_tokens=max_tokens, system=PERSONA,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
    except Exception as erro:  # rede, chave inválida etc. → cai no modelo interno
        print(f"[LLM] indisponível: {erro}")
        return None
