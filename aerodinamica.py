"""
Modelo aerodinâmico do perfil (escoamento incompressível).

1. Escoamento potencial — método de painéis de Hess-Smith (fontes constantes
   por painel + vórtice uniforme, condição de Kutta)  ->  Cp, Cl, Cm.
2. Camada limite integral sobre a velocidade potencial Ue(s):
      laminar     Thwaites
      transição   Michel (ou separação laminar, λ < −0.09)
      turbulenta  Head + atrito de Ludwieg-Tillmann
   Arrasto pela fórmula de Squire-Young, somando extradorso e intradorso.
"""

from typing import NamedTuple

import numpy as np

from config import X_FIM_CAMADA_LIMITE


class Escoamento(NamedTuple):
    Cl: float
    Cm: float          # em c/4, positivo cabrando
    xc: np.ndarray     # pontos de controle dos painéis
    yc: np.ndarray
    Cp: np.ndarray
    Vt: np.ndarray     # velocidade tangencial (sinal segue a ordem dos painéis)


class CamadaLimite(NamedTuple):
    theta: float       # espessura de quantidade de movimento no fim
    H: float           # fator de forma no fim
    s_transicao: float
    separou: bool


# =============================================================================
# Escoamento potencial: método de Hess-Smith
# =============================================================================
def hess_smith(xu, yu, xl, yl, alpha_deg):
    a = np.radians(alpha_deg)

    # Nós em sentido horário: BF -> intradorso -> BA -> extradorso -> BF
    x = np.concatenate([xl[::-1], xu[1:]])
    y = np.concatenate([yl[::-1], yu[1:]])
    N = len(x) - 1

    dx, dy = np.diff(x), np.diff(y)
    comprimento = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)
    xc, yc = x[:-1] + dx / 2, y[:-1] + dy / 2

    # Influência do painel j no ponto de controle i
    rx0, ry0 = x[None, :-1] - xc[:, None], y[None, :-1] - yc[:, None]
    rx1, ry1 = x[None, 1:] - xc[:, None], y[None, 1:] - yc[:, None]
    ln_r = np.log(np.hypot(rx1, ry1) / np.hypot(rx0, ry0))
    beta = np.arctan2(rx0 * ry1 - ry0 * rx1, rx0 * rx1 + ry0 * ry1)
    np.fill_diagonal(ln_r, 0.0)
    np.fill_diagonal(beta, np.pi)

    dth = th[:, None] - th[None, :]
    sen, cos = np.sin(dth), np.cos(dth)
    k = 1 / (2 * np.pi)

    fonte_normal = k * (sen * ln_r + cos * beta)
    vortice_normal = k * np.sum(cos * ln_r - sen * beta, axis=1)
    fonte_tang = k * (sen * beta - cos * ln_r)
    vortice_tang = k * np.sum(sen * ln_r + cos * beta, axis=1)

    # Sistema: N condições de não-penetração + condição de Kutta
    A = np.zeros((N + 1, N + 1))
    b = np.zeros(N + 1)
    A[:N, :N] = fonte_normal
    A[:N, N] = vortice_normal
    b[:N] = np.sin(th - a)
    A[N, :N] = fonte_tang[0] + fonte_tang[-1]          # Vt(1) + Vt(N) = 0
    A[N, N] = vortice_tang[0] + vortice_tang[-1]
    b[N] = -np.cos(th[0] - a) - np.cos(th[-1] - a)

    solucao = np.linalg.solve(A, b)
    q, gamma = solucao[:N], solucao[N]
    Vt = np.cos(th - a) + fonte_tang @ q + vortice_tang * gamma
    Cp = 1 - Vt**2

    # Forças por integração da pressão (normal externa = (−sen θ, cos θ))
    fx = Cp * comprimento * np.sin(th)
    fy = -Cp * comprimento * np.cos(th)
    Cl = fy.sum() * np.cos(a) - fx.sum() * np.sin(a)
    Cm = np.sum(-(xc - 0.25) * fy + yc * fx)
    return Escoamento(Cl, Cm, xc, yc, Cp, Vt)


# =============================================================================
# Camada limite integral
# =============================================================================
def thwaites(s, ue, Re):
    """θ² e parâmetro de pressão λ ao longo da superfície (s a partir da estagnação)."""
    s0, u0 = np.r_[0.0, s], np.r_[0.0, ue]
    integral_u5 = np.cumsum(np.r_[0, 0.5 * (u0[1:]**5 + u0[:-1]**5) * np.diff(s0)])[1:]
    theta2 = 0.45 / Re * integral_u5 / ue**6
    lam = theta2 * Re * np.gradient(ue, s)
    return theta2, lam


def indice_transicao(s, ue, theta2, lam, Re):
    """Primeiro ponto que atende ao critério de Michel ou separa (laminar)."""
    for i in range(1, len(s)):
        Re_x = ue[i] * s[i] * Re
        Re_theta = ue[i] * np.sqrt(theta2[i]) * Re
        if lam[i] < -0.09 or Re_theta > 1.174 * (1 + 22400 / Re_x) * Re_x**0.46:
            return i
    return None


def H_laminar(lam):
    """Fator de forma laminar em função de λ (correlação de Thwaites)."""
    if lam >= 0:
        return 2.61 - 3.75 * lam + 5.24 * lam**2
    return 2.088 + 0.0731 / (lam + 0.14)


def H1_de_H(H):
    """Correlação de Head H1(H)."""
    if H <= 1.6:
        return 3.3 + 0.8234 * (H - 1.1) ** -1.287
    return 3.3 + 1.5501 * (H - 0.6778) ** -3.064


def H_de_H1(H1):
    """Inversa da correlação de Head."""
    H1 = max(H1, 3.31)
    if H1 >= 5.3:
        return 1.1 + ((H1 - 3.3) / 0.8234) ** (-1 / 1.287)
    return 0.6778 + ((H1 - 3.3) / 1.5501) ** (-1 / 3.064)


def head(s, ue, Re, i_inicio, theta, H=1.4, sub_passos=5, H_separacao=2.4):
    """Integra o método de Head (Euler explícito) de s[i_inicio] até o fim."""
    separou = False
    for i in range(i_inicio, len(s) - 1):
        ds = (s[i + 1] - s[i]) / sub_passos
        due_ds = (ue[i + 1] - ue[i]) / (s[i + 1] - s[i])
        for k in range(sub_passos):
            u = ue[i] + k / sub_passos * (ue[i + 1] - ue[i])
            u_seguinte = ue[i] + (k + 1) / sub_passos * (ue[i + 1] - ue[i])
            Re_theta = max(u * theta * Re, 10.0)
            Cf = 0.246 * 10 ** (-0.678 * H) * Re_theta**-0.268     # Ludwieg-Tillmann
            H1 = H1_de_H(H)
            arrastamento = 0.0306 * (H1 - 3) ** -0.6169            # d(u θ H1)/ds = u F
            fluxo = u * theta * H1 + ds * u * arrastamento
            theta += ds * (Cf / 2 - (H + 2) * theta / u * due_ds)
            H = H_de_H1(fluxo / (u_seguinte * theta))
        if H > H_separacao:          # separação turbulenta: registra e limita H
            separou = True
            H = H_separacao
    return theta, H, separou


def camada_limite(s, ue, Re):
    ue = np.maximum(ue, 1e-6)
    theta2, lam = thwaites(s, ue, Re)
    i_tr = indice_transicao(s, ue, theta2, lam, Re)
    if i_tr is None:                                     # laminar até o fim
        return CamadaLimite(np.sqrt(theta2[-1]), H_laminar(lam[-1]), s[-1], False)
    theta, H, separou = head(s, ue, Re, i_tr, np.sqrt(theta2[i_tr]))
    return CamadaLimite(theta, H, s[i_tr], separou)


def arrasto_viscoso(esc: Escoamento, Re):
    """
    Divide o perfil no ponto de estagnação, resolve a camada limite em cada
    superfície e soma o arrasto de Squire-Young.
    Retorna (Cd, [(x_transição, separou) do extradorso, do intradorso]).
    """
    xc, yc, Vt = esc.xc, esc.yc, esc.Vt
    i0 = int(np.argmax(Vt > 0))                      # primeiro painel do extradorso
    if i0 < 3 or i0 > len(Vt) - 3:
        raise ValueError("ponto de estagnação inválido")
    x_estag = np.interp(0, Vt[i0 - 1:i0 + 1], xc[i0 - 1:i0 + 1])
    y_estag = np.interp(0, Vt[i0 - 1:i0 + 1], yc[i0 - 1:i0 + 1])

    superficies = [(np.arange(i0, len(xc)), +1),         # extradorso
                   (np.arange(i0 - 1, -1, -1), -1)]      # intradorso
    Cd, info = 0.0, []
    for idx, sinal in superficies:
        idx = idx[xc[idx] <= X_FIM_CAMADA_LIMITE]
        if len(idx) < 5:
            raise ValueError("superfície com poucos painéis")
        px, py = np.r_[x_estag, xc[idx]], np.r_[y_estag, yc[idx]]
        s = np.cumsum(np.hypot(np.diff(px), np.diff(py)))
        ue = sinal * Vt[idx]
        cl = camada_limite(s, ue, Re)
        Cd += 2 * cl.theta * abs(ue[-1]) ** ((cl.H + 5) / 2)      # Squire-Young
        info.append((float(np.interp(cl.s_transicao, s, px[1:])), cl.separou))
    return Cd, info
