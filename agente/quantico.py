"""
Agente de vendas — Computação Quântica (simulador de vetor de estado em NumPy).

Três algoritmos quânticos aplicados ao problema de vendas nas redes sociais:

  1. Grover (4 qubits): busca, entre 16 horários de postagem (4 dias × 4 períodos),
     os horários de maior conversão, com ~√N consultas ao oráculo.
  2. VQC — Classificador Quântico Variacional (4 qubits): prevê se um lead converte,
     treinado com a regra de deslocamento de parâmetro (parameter-shift).
  3. QAOA (5 qubits): escolhe em quais redes sociais investir as horas semanais,
     maximizando os leads esperados sob um orçamento de tempo (problema da mochila/QUBO).

O simulador é exato (sem ruído) e não precisa de Qiskit, o que mantém o deploy no
Heroku leve. Os circuitos usam apenas portas padrão (H, RY, RZ, RX, CNOT, RZZ) e
podem ser portados para Qiskit/IBM Quantum sem mudança de lógica.
"""
import numpy as np
from scipy.optimize import minimize

from .dados import DIAS, PERIODOS, REDES


# ===================== Simulador de vetor de estado =====================
class Circuito:
    """B estados de n qubits simulados em paralelo (lote); qubit 0 é o mais significativo.

    Os ângulos das portas podem ser escalares ou vetores de tamanho B, o que permite
    avaliar muitos circuitos (amostras × deslocamentos de parâmetro) de uma só vez.
    """

    def __init__(self, n, lote=1):
        self.n, self.B = n, lote
        self.psi = np.zeros((lote, 2 ** n), dtype=complex)
        self.psi[:, 0] = 1.0

    def _aplicar1(self, U, q):
        U = np.broadcast_to(U, (self.B, 2, 2))
        psi = np.moveaxis(self.psi.reshape([self.B] + [2] * self.n), q + 1, -1)
        forma = psi.shape
        psi = np.einsum("bij,bkj->bki", U, psi.reshape(self.B, -1, 2)).reshape(forma)
        self.psi = np.moveaxis(psi, -1, q + 1).reshape(self.B, -1)

    @staticmethod
    def _ang(t):
        return np.asarray(t, dtype=float).reshape(-1, 1, 1)

    def h(self, q):
        self._aplicar1(np.array([[1, 1], [1, -1]]) / np.sqrt(2), q)

    def ry(self, t, q):
        t = self._ang(t)
        c, s = np.cos(t / 2), np.sin(t / 2)
        self._aplicar1(np.concatenate([np.concatenate([c, -s], 2), np.concatenate([s, c], 2)], 1), q)

    def rx(self, t, q):
        t = self._ang(t)
        c, s = np.cos(t / 2) + 0j, -1j * np.sin(t / 2)
        self._aplicar1(np.concatenate([np.concatenate([c, s], 2), np.concatenate([s, c], 2)], 1), q)

    def rz(self, t, q):
        t = self._ang(t)
        a, z = np.exp(-1j * t / 2), np.zeros_like(t, dtype=complex)
        self._aplicar1(np.concatenate([np.concatenate([a, z], 2), np.concatenate([z, np.conj(a)], 2)], 1), q)

    def cnot(self, c, t):
        psi = self.psi.reshape([self.B] + [2] * self.n).copy()
        idx = [slice(None)] * (self.n + 1)
        idx[c + 1] = 1
        eixo_t = t + 1 if t < c else t       # eixo do alvo no sub-array (sem o eixo do controle)
        psi[tuple(idx)] = np.flip(psi[tuple(idx)], axis=eixo_t)
        self.psi = psi.reshape(self.B, -1)

    def fase_diagonal(self, fases):
        self.psi = self.psi * np.exp(-1j * np.asarray(fases))

    def probabilidades(self):
        p = np.abs(self.psi) ** 2
        return p[0] if self.B == 1 else p

    def esperancas_z(self):
        """Matriz (B, n) com ⟨Z_q⟩ de cada qubit."""
        p = (np.abs(self.psi) ** 2).reshape([self.B] + [2] * self.n)
        out = np.empty((self.B, self.n))
        for q in range(self.n):
            m = np.moveaxis(p, q + 1, 1).reshape(self.B, 2, -1).sum(axis=2)
            out[:, q] = m[:, 0] - m[:, 1]
        return out


def _bits(i, n):
    return format(i, f"0{n}b")


# ===================== 1. Grover: melhores horários =====================
def grover_horarios(matriz, n_marcados=2):
    """Marca os n melhores slots (dia, período) e amplifica sua amplitude com Grover."""
    n, N = 4, 16
    valores = np.asarray(matriz).reshape(-1)
    marcados = list(np.argsort(-valores)[:n_marcados])
    k_otimo = int(np.floor(np.pi / 4 * np.sqrt(N / n_marcados)))

    oraculo = np.zeros(N)
    oraculo[marcados] = np.pi          # fase −1 nos estados marcados

    qc = Circuito(n)
    for q in range(n):
        qc.h(q)
    historico = [float(qc.probabilidades()[marcados].sum())]
    for _ in range(k_otimo + 2):        # passa do ótimo para mostrar a oscilação
        qc.fase_diagonal(oraculo)
        # difusor: 2|s⟩⟨s| − I
        qc.psi = 2 * qc.psi.mean(axis=1, keepdims=True) - qc.psi
        historico.append(float(qc.probabilidades()[marcados].sum()))

    # estado final com o número ótimo de iterações
    qc = Circuito(n)
    for q in range(n):
        qc.h(q)
    for _ in range(k_otimo):
        qc.fase_diagonal(oraculo)
        qc.psi = 2 * qc.psi.mean(axis=1, keepdims=True) - qc.psi
    p = qc.probabilidades()
    rotulos = [f"{DIAS[i // 4]} {PERIODOS[i % 4]}" for i in range(N)]
    rng = np.random.default_rng(1)
    medidas = rng.choice(N, size=1024, p=p / p.sum())
    contagem = np.bincount(medidas, minlength=N)
    return {
        "rotulos": rotulos, "estados": [_bits(i, n) for i in range(N)],
        "probabilidades": np.round(p, 4).tolist(), "contagens_1024_shots": contagem.tolist(),
        "marcados": [rotulos[i] for i in marcados], "iteracoes_otimas": k_otimo,
        "historico_sucesso": np.round(historico, 4).tolist(),
        "prob_sucesso": round(float(p[marcados].sum()), 4),
        "consultas_classicas_media": round(N / (n_marcados + 1), 1),
    }


# ===================== 2. VQC: classificador de leads =====================
N_QUBITS_VQC = 4
CAMADAS_VQC = 1   # 1 camada generalizou melhor que 2 nestes dados (menos sobreajuste)


def _z_vqc(X, Theta):
    """⟨Z_q⟩ para um lote: X (B, 4) features em [0, π]; Theta (B, P) parâmetros."""
    B = X.shape[0]
    qc = Circuito(N_QUBITS_VQC, lote=B)
    T = Theta.reshape(B, CAMADAS_VQC, N_QUBITS_VQC, 2)
    for camada in range(CAMADAS_VQC):
        for q in range(N_QUBITS_VQC):            # re-upload dos dados em cada camada
            qc.ry(X[:, q], q)
        for q in range(N_QUBITS_VQC):            # ansatz hardware-efficient
            qc.ry(T[:, camada, q, 0], q)
            qc.rz(T[:, camada, q, 1], q)
        for q in range(N_QUBITS_VQC - 1):
            qc.cnot(q, q + 1)
        qc.cnot(N_QUBITS_VQC - 1, 0)
    return qc.esperancas_z()


def _sig(z):
    return 1 / (1 + np.exp(-z))


PESO_INTENCAO = {"interesse_compra": 1.0, "pedido_orcamento": 0.85, "duvida_tecnica": 0.4,
                 "elogio": 0.2, "spam": 0.0}
FEATURES_VQC = ["Decisor", "Engajamento", "Intenção comercial", "Tempo de resposta (h)"]


def vqc_leads(agente_classico, epocas=100, lr=0.05, seed=1):
    """VQC híbrido: circuito de 4 qubits (1 feature por qubit) + leitura linear dos ⟨Z_q⟩.

    Usa a mesma divisão treino/teste do modelo clássico e compara com uma Regressão
    Logística treinada nas MESMAS 4 features (comparação justa).
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    y = agente_classico.y
    F = np.array([[l["decisor"], l["engajamento"], PESO_INTENCAO[l["intencao"]], l["tempo_resposta_h"]]
                  for l in agente_classico.leads], dtype=float)
    te = np.asarray(agente_classico.idx_teste)
    tr = np.setdiff1d(np.arange(len(y)), te)
    mn, mx = F[tr].min(axis=0), np.percentile(F[tr], 98, axis=0)
    Xs = np.clip((F - mn) / np.where(mx - mn == 0, 1, mx - mn), 0, 1) * np.pi   # ângulos em [0, π]

    P = CAMADAS_VQC * N_QUBITS_VQC * 2
    # vetor único de parâmetros: [θ do circuito (P) | pesos de leitura w (4) | viés b]
    prm = np.concatenate([rng.normal(0, 0.4, P), rng.normal(0, 0.5, N_QUBITS_VQC), [0.0]])
    m_adam, v_adam = np.zeros_like(prm), np.zeros_like(prm)
    s = np.pi / 2
    curva = []

    def partes():
        return prm[:P], prm[P:P + N_QUBITS_VQC], prm[-1]

    def prever(ids):
        theta, w, b = partes()
        Z = _z_vqc(Xs[ids], np.tile(theta, (len(ids), 1)))
        return np.clip(_sig(Z @ w + b), 1e-6, 1 - 1e-6), Z

    for ep in range(epocas):
        theta, w, _ = partes()
        lote = rng.choice(tr, size=64, replace=False)
        p, Z = prever(lote)
        erro = p - y[lote]                                   # ∂(log-loss)/∂logit
        # parameter-shift em lote: ∂⟨Z⟩/∂θ_k = [⟨Z⟩(θ_k+π/2) − ⟨Z⟩(θ_k−π/2)] / 2
        desl = np.concatenate([np.eye(P) * s, -np.eye(P) * s])          # (2P, P)
        Th = (theta + desl)[None].repeat(len(lote), 0).reshape(-1, P)
        Zs = _z_vqc(Xs[lote].repeat(2 * P, 0), Th).reshape(len(lote), 2, P, N_QUBITS_VQC)
        dZ = (Zs[:, 0] - Zs[:, 1]) / 2                                   # (B, P, 4)
        g = np.concatenate([np.einsum("b,bpq,q->p", erro, dZ, w), erro @ Z, [erro.sum()]]) / len(lote)
        # otimizador Adam
        m_adam = 0.9 * m_adam + 0.1 * g
        v_adam = 0.999 * v_adam + 0.001 * g * g
        prm -= lr * (m_adam / (1 - 0.9 ** (ep + 1))) / (np.sqrt(v_adam / (1 - 0.999 ** (ep + 1))) + 1e-8)
        if ep % 5 == 0 or ep == epocas - 1:  # curva de treino
            pt, _ = prever(tr)
            perda = -np.mean(y[tr] * np.log(pt) + (1 - y[tr]) * np.log(1 - pt))
            curva.append({"epoca": ep + 1, "perda": round(float(perda), 4),
                          "acuracia": round(float(np.mean((pt >= 0.5) == y[tr])), 3)})

    pte, _ = prever(te)
    lr4 = LogisticRegression(max_iter=1000).fit(Xs[tr], y[tr])
    p4 = lr4.predict_proba(Xs[te])[:, 1]
    return {
        "features": FEATURES_VQC,
        "qubits": N_QUBITS_VQC, "camadas": CAMADAS_VQC, "parametros": P + N_QUBITS_VQC + 1,
        "curva": curva,
        "acuracia_teste": round(float(np.mean((pte >= 0.5) == y[te])), 3),
        "auc_teste": round(float(roc_auc_score(y[te], pte)), 3),
        "acuracia_lr_mesmas_features": round(float(np.mean((p4 >= 0.5) == y[te])), 3),
        "auc_lr_mesmas_features": round(float(roc_auc_score(y[te], p4)), 3),
        "acuracia_classica_completa": agente_classico.metricas["acuracia"],
        "auc_classica_completa": agente_classico.metricas["auc"],
        "baseline_maioria": round(float(max(np.mean(y[te]), 1 - np.mean(y[te]))), 3),
    }


# ===================== 3. QAOA: portfólio de redes =====================
def qaoa_portfolio(resumo_por_rede, orcamento_horas=10, p=4, seed=5, reinicios=12, metodo="L-BFGS-B"):
    """Escolhe o subconjunto de redes que maximiza leads esperados com ≤ orçamento de horas/semana."""
    n = len(REDES)
    horas = np.array([4, 3, 2, 2, 5], dtype=float)  # esforço semanal estimado por rede
    valor = np.array([resumo_por_rede[r]["leads"] * resumo_por_rede[r]["score_medio"] for r in REDES])
    valor = valor / valor.max() * 10

    # custo: −valor·x + P·max(0, horas·x − B). Com P > maior valor, toda solução que
    # estoura o orçamento é pior do que retirar uma rede → o ótimo é sempre viável.
    P = float(valor.max()) + 1.0
    estados = np.array([[int(b) for b in _bits(i, n)] for i in range(2 ** n)])
    uso = estados @ horas
    custo = -(estados @ valor) + P * np.maximum(0, uso - orcamento_horas)
    custo_norm = (custo - custo.min()) / (custo.max() - custo.min())   # escala [0, 1]

    def estado_qaoa(params):
        gammas, betas = params[:p], params[p:]
        qc = Circuito(n)
        for q in range(n):
            qc.h(q)
        for g, b in zip(gammas, betas):
            qc.fase_diagonal(g * custo_norm * 2 * np.pi)   # e^{−iγC}
            for q in range(n):
                qc.rx(2 * b, q)                         # misturador e^{−iβX}
        return qc.probabilidades()

    def energia(params):
        return float(estado_qaoa(params) @ custo_norm)

    rng = np.random.default_rng(seed)
    melhor = None
    for _ in range(reinicios):
        x0 = np.concatenate([rng.uniform(0, 1, p), rng.uniform(0, np.pi / 2, p)])
        r = minimize(energia, x0, method=metodo, options={"maxiter": 400})
        if melhor is None or r.fun < melhor.fun:
            melhor = r
    probs = estado_qaoa(melhor.x)
    ordem = np.argsort(-probs)[:8]
    i_qaoa = int(ordem[0])
    i_otimo = int(np.argmin(custo))

    def descreve(i):
        return {"bits": _bits(i, n), "redes": [REDES[k] for k in range(n) if estados[i, k]],
                "horas": float(uso[i]), "valor": round(float(estados[i] @ valor), 2),
                "prob": round(float(probs[i]), 4)}

    return {
        "redes": REDES, "horas": horas.tolist(), "valor_normalizado": np.round(valor, 2).tolist(),
        "orcamento_horas": orcamento_horas, "camadas_p": p,
        "parametros": {"gamma": np.round(melhor.x[:p], 3).tolist(), "beta": np.round(melhor.x[p:], 3).tolist()},
        "top_estados": [descreve(int(i)) for i in ordem],
        "solucao_qaoa": descreve(i_qaoa), "solucao_otima_forca_bruta": descreve(i_otimo),
        "acertou": i_qaoa == i_otimo,
        "prob_otimo": round(float(probs[i_otimo]), 4), "prob_aleatoria": round(1 / 2 ** n, 4),
    }
