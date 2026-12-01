"""
Geometria do perfil: curvas de Bézier e perfil NACA de referência.

Cada superfície (extradorso e intradorso) é uma curva de Bézier com pontos de
controle em abscissas fixas:

    P0        = (0, 0)       bordo de ataque
    P1        = (0, y1)      raio do bordo de ataque (tangente vertical)
    P2..P_N   = (x_k, y_k)   pontos internos, espaçamento cosseno
    P_N+1     = (1, 0)       bordo de fuga

As variáveis de projeto são as ordenadas livres:
    X = [yu1 .. yu_N, yl1 .. yl_N]
"""

from math import comb

import numpy as np

from config import N_CP, N_PTS

# Abscissas dos pontos de controle: [BA, raio do BA, internos..., BF]
X_CONTROLE = np.r_[0.0, 0.0, 0.5 * (1 - np.cos(np.pi * np.arange(1, N_CP) / N_CP)), 1.0]

NOMES_VARIAVEIS = ([f"yu{i}" for i in range(1, N_CP + 1)]
                   + [f"yl{i}" for i in range(1, N_CP + 1)])


def bernstein(t):
    """Matriz de Bernstein B[i, j] = C(n,i) t_j^i (1 − t_j)^(n−i)."""
    n = len(X_CONTROLE) - 1
    return np.array([comb(n, i) * t**i * (1 - t)**(n - i) for i in range(n + 1)])


def separa_superficies(X):
    """Ordenadas completas dos pontos de controle (inclui BA e BF fixos)."""
    y_ext = np.r_[0.0, X[:N_CP], 0.0]
    y_int = np.r_[0.0, X[N_CP:], 0.0]
    return y_ext, y_int


def gera_perfil(X, n=N_PTS):
    """Coordenadas (xu, yu, xl, yl), do bordo de ataque ao bordo de fuga."""
    t = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))   # concentra pontos nas bordas
    B = bernstein(t)
    y_ext, y_int = separa_superficies(X)
    x = X_CONTROLE @ B
    return x, y_ext @ B, x, y_int @ B


def espessura_e_arqueamento(X, xs=np.linspace(0.005, 0.995, 200), n=N_PTS):
    """Espessura t(x) e linha média yc(x) em abscissas comuns."""
    xu, yu, xl, yl = gera_perfil(X, n)
    y_ext, y_int = np.interp(xs, xu, yu), np.interp(xs, xl, yl)
    return xs, y_ext - y_int, (y_ext + y_int) / 2


def angulo_bordo_fuga(X):
    """Ângulo do bordo de fuga [graus] entre as tangentes das duas superfícies.

    A tangente de uma Bézier na extremidade é a reta P_N → P_N+1, logo o ângulo
    depende só do último ponto de controle livre de cada superfície.
    """
    y_ext, y_int = separa_superficies(X)
    dx = 1.0 - X_CONTROLE[-2]
    return np.degrees(np.arctan2(y_ext[-2], dx) - np.arctan2(y_int[-2], dx))


# --- Perfil de referência ----------------------------------------------------
def naca4(m, p, t, n=120):
    """Coordenadas de um NACA de 4 dígitos: (xu, yu, xl, yl)."""
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x**2
                  + 0.2843 * x**3 - 0.1036 * x**4)
    yc = np.where(x < p, m / p**2 * (2 * p * x - x**2),
                  m / (1 - p)**2 * (1 - 2 * p + 2 * p * x - x**2))
    dyc = np.where(x < p, 2 * m / p**2 * (p - x), 2 * m / (1 - p)**2 * (p - x))
    th = np.arctan(dyc)
    return (x - yt * np.sin(th), yc + yt * np.cos(th),
            x + yt * np.sin(th), yc - yt * np.cos(th))


def ajusta_bezier(xs, ys):
    """Ordenadas dos pontos de controle livres que melhor aproximam (xs, ys)."""
    t_fino = np.linspace(0, 1, 2001)
    x_fino = X_CONTROLE @ bernstein(t_fino)
    t = np.interp(xs, x_fino, t_fino)                # inverte x(t)
    B = bernstein(t).T
    return np.linalg.lstsq(B[:, 1:-1], ys, rcond=None)[0]   # BA e BF fixos em y = 0


def perfil_referencia(m=0.02, p=0.4, t=0.12):
    """NACA 2412 (padrão) escrito na parametrização de Bézier."""
    xu, yu, xl, yl = naca4(m, p, t)
    return np.r_[ajusta_bezier(xu, yu), ajusta_bezier(xl, yl)]
