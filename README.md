# 🤖 Agente de IA — Vendas dos meus serviços de Desenvolvedor de Sistemas e Cientista de Dados nas Redes Sociais

📞 Meus Contatos: [www.inforpop.com](https://www.inforpop.com)
📱 WhatsApp: [55 21 99961-8643](https://wa.me/5521999618643)
✉️ Email: inforpop@hotmail.com
🔗 LinkedIn: [Pedro Paulo Ribeiro](https://www.linkedin.com/in/pedro-paulo-ribeiro-pcd-1451498/) (https://www.linkedin.com/in/pedro-paulo-ribeiro-pcd-1451498/)

![Diploma de Ciência de Dados · Qualidade · Agilidade · Simplicidade](static/img/cabecalho.png)

Agente de IA em Python que atende e prospecta clientes nas redes sociais (LinkedIn, Instagram,
Facebook, X e YouTube). O dashboard em Flask tem duas abas: **Computação Clássica** e **Computação Quântica**.

## O que o agente faz

| Etapa | Computação Clássica | Computação Quântica |
|---|---|---|
| Entender a mensagem | TF-IDF (n-gramas de caracteres) + Regressão Logística → 5 intenções | — |
| Pontuar o lead | Regressão Logística (AUC ≈ 0,83) | **VQC**: classificador quântico variacional de 4 qubits, *parameter-shift* + Adam |
| Quando postar | Mapa de calor dia × período (16 faixas) | **Grover** (4 qubits) acha os 2 melhores horários em 2 iterações (≈ 94,5%) |
| Onde investir o tempo | — | **QAOA** (5 qubits, p = 4) escolhe as redes dentro de 10 h/semana |
| Responder e divulgar | Respostas e posts por rede, com seus contatos; LLM Claude opcional | — |

Intenções detectadas: interesse em contratar, pedido de orçamento, dúvida técnica, elogio e spam.
Serviços do catálogo: Desenvolvimento de Sistemas, Ciência de Dados, Dashboards e BI, Agentes de IA e
Automação e Computação Quântica.

## Estrutura

```
agente-vendas-ia/
├── app.py                  # Flask: rotas do dashboard e da API
├── agente/
│   ├── dados.py            # catálogo, corpus de mensagens e leads sintéticos
│   ├── classico.py         # agente clássico (intenção, score, respostas, posts, horários)
│   ├── quantico.py         # simulador de vetor de estado + Grover, VQC e QAOA
│   └── llm.py              # integração opcional com Claude (Anthropic)
├── templates/index.html    # dashboard com as duas abas
├── static/img/cabecalho.png
├── static/js/chart.umd.js  # Chart.js 4.4.1 (MIT), servido localmente
├── Procfile  requirements.txt  .python-version
```

## API

| Rota | Método | Descrição |
|---|---|---|
| `/` | GET | Dashboard |
| `/api/classico` | GET | KPIs, gráficos, horários e fila priorizada |
| `/api/quantico` | GET | Resultados de Grover, VQC e QAOA |
| `/api/responder` | POST `{mensagem, nome, rede}` | Intenção, serviço, prioridade e resposta |
| `/api/post` | POST `{rede, servico, tom}` | Post de divulgação para a rede |
| `/saude` | GET | Verificação de saúde |

## Rodar localmente

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py                    # http://localhost:5000
```

## Implantar no Heroku

```bash
heroku login
git init
git add .
git commit -m "Agente de IA de vendas nas redes sociais"
heroku create agente-vendas-inforpop          # escolha um nome livre
git push heroku main                          # ou: git push heroku master
heroku open
```

Opcional, para respostas e posts escritos pelo LLM:

```bash
heroku config:set ANTHROPIC_API_KEY=sua_chave
heroku config:set ANTHROPIC_MODEL=claude-sonnet-5-5
```

Sem a chave, o agente usa os modelos de texto internos e funciona normalmente.

Os modelos são calculados uma vez no boot (`gunicorn --preload`, cerca de 8 s), por isso as páginas
respondem bem abaixo do limite de 30 s do roteador do Heroku.

## Dados e próximos passos

Os leads são **sintéticos** (seed fixa) para o projeto rodar sem credenciais das redes sociais.
Para produção, troque `gerar_leads()` em `agente/dados.py` pela coleta real (LinkedIn API, Meta Graph
API para Instagram/Facebook, X API, YouTube Data API) e treine o classificador com mensagens reais
rotuladas. Envie as respostas sempre com revisão humana e respeitando as regras de cada plataforma e a LGPD.

O simulador quântico é exato (sem ruído) e usa só portas padrão (H, RY, RZ, RX, CNOT e fases
diagonais), então os circuitos podem ser levados para Qiskit/IBM Quantum. Em problemas deste
tamanho, o clássico ainda resolve por força bruta; a aba quântica mostra como cada algoritmo
ataca uma etapa do agente e compara os resultados com honestidade.

---
**Pedro Paulo Ribeiro** · Desenvolvedor de Sistemas desde 1987 · Cientista de Dados · Qualidade · Agilidade · Simplicidade
