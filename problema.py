"""
Problema de otimização:

    maximizar   F(X) = Cl/Cd
    sujeito a   |Cm|            <= CM_MAX         (ε-restrição)
                t_max           >= T_MIN
                t(X_TRASEIRA)   >= T_TRASEIRA_MIN
                t(X_BF)         >= T_BF_MIN                    (bordo de fuga
                ANGULO_BF_MIN <= ângulo do BF <= ANGULO_BF_MAX  exequível)
                t(x) > 0 em todo o perfil      (superfícies não se cruzam)
                sem separação turbulenta
                X_REF − DELTA <= X <= X_REF + DELTA

As restrições entram como penalidade estática na aptidão, exceto t(x) > 0:
perfis com superfícies cruzadas recebem APTIDAO_INVALIDA (pena de morte),
pois o modelo aerodinâmico não é válido para eles.
"""

import numpy as np

from config import (ALPHA_DEG, RE, CM_MAX, T_MIN, T_TRASEIRA_MIN, X_TRASEIRA,
                    T_BF_MIN, X_BF, ANGULO_BF_MIN, ANGULO_BF_MAX, N_CP, DELTA)
from geometria import (gera_perfil, espessura_e_arqueamento, perfil_referencia,
                       angulo_bordo_fuga)
from aerodinamica import hess_smith, arrasto_viscoso

# --- Referência e limites das variáveis -------------------------------------
X_REF = perfil_referencia()                      # NACA 2412 em Bézier
LIM_INF = X_REF - DELTA
LIM_SUP = X_REF + DELTA
LIM_INF[0] = max(LIM_INF[0], 0.005)              # raio do BA do extradorso > 0
LIM_SUP[N_CP] = min(LIM_SUP[N_CP], -0.005)       # raio do BA do intradorso < 0

PESO_PENALIDADE = 1e4
APTIDAO_INVALIDA = -1e6          # geometria que o modelo não consegue avaliar
LIMIAR_VIAVEL = -1e3             # abaixo disso o indivíduo é considerado inviável


def avalia(X, alpha_deg=ALPHA_DEG):
    """Desempenho aerodinâmico e grandezas geométricas de um perfil."""
    esc = hess_smith(*gera_perfil(X), alpha_deg)
    Cd, ((xtr_ext, sep_ext), (xtr_int, sep_int)) = arrasto_viscoso(esc, RE)
    xs, t, _ = espessura_e_arqueamento(X)
    return dict(Cl=esc.Cl, Cd=Cd, Cm=esc.Cm, E=esc.Cl / Cd,
                tmax=t.max(), tmin=t.min(), t_traseira=np.interp(X_TRASEIRA, xs, t),
                t_bf=np.interp(X_BF, xs, t), angulo_bf=angulo_bordo_fuga(X),
                xtr_ext=xtr_ext, xtr_int=xtr_int, sep=sep_ext or sep_int)


def violacao(r):
    """Soma ponderada das violações de restrição (0 = viável)."""
    return (max(0.0, T_MIN - r["tmax"])
            + max(0.0, T_TRASEIRA_MIN - r["t_traseira"])
            + max(0.0, T_BF_MIN - r["t_bf"])
            + np.radians(max(0.0, ANGULO_BF_MIN - r["angulo_bf"],
                             r["angulo_bf"] - ANGULO_BF_MAX))
            + max(0.0, -r["tmin"])
            + 0.05 * r["sep"]
            + 0.1 * max(0.0, abs(r["Cm"]) - CM_MAX))


def objetivo(X):
    """Aptidão a MAXIMIZAR: Cl/Cd penalizado."""
    # Superfícies que se cruzam (t <= 0) geram um contorno auto-intersectante, no
    # qual o método de painéis devolve Cl e Cm sem sentido físico (L/D ~ 1e4) que
    # superam qualquer penalidade. Essas geometrias são descartadas antes da análise.
    if espessura_e_arqueamento(X)[1].min() <= 0.0:
        return APTIDAO_INVALIDA
    try:
        r = avalia(X)
    except (np.linalg.LinAlgError, ValueError, ZeroDivisionError, FloatingPointError):
        return APTIDAO_INVALIDA
    if not np.isfinite(r["E"]):
        return APTIDAO_INVALIDA
    return r["E"] - PESO_PENALIDADE * violacao(r)
