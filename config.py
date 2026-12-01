"""Parâmetros do problema e das rodadas do AG. Edite aqui."""

import os

# --- Ponto de projeto -------------------------------------------------------
ALPHA_DEG = 4.0          # ângulo de ataque [graus]
RE = 1.0e6               # número de Reynolds

# --- Restrições -------------------------------------------------------------
CM_MAX = 0.1           # |Cm| máximo (método da ε-restrição)
T_MIN = 0.12             # espessura máxima mínima do perfil
T_TRASEIRA_MIN = 0.03    # espessura mínima em x/c = X_TRASEIRA
X_TRASEIRA = 0.8
# Bordo de fuga exequível (NACA 2412: t(0.9c) = 0.027, ângulo do BF = 16°)
T_BF_MIN = 0.015         # espessura mínima em x/c = X_BF
X_BF = 0.9
ANGULO_BF_MIN = 8.0      # ângulo do bordo de fuga [graus]: abaixo disso, frágil e
ANGULO_BF_MAX = 25.0     # difícil de fabricar; acima, a camada limite (que para em
                         # X_FIM_CAMADA_LIMITE) não enxerga o gradiente adverso no BF

# --- Parametrização ---------------------------------------------------------
N_CP = 7                 # pontos de controle livres por superfície (variáveis = 2·N_CP)
DELTA = 0.04             # limites das variáveis = referência ± DELTA

# --- Discretização ----------------------------------------------------------
N_PTS = 60               # pontos por superfície (painéis = 2·(N_PTS − 1))
X_FIM_CAMADA_LIMITE = 0.98   # para antes da estagnação potencial no bordo de fuga

# --- Rodadas do algoritmo genético -----------------------------------------
SEMENTE = 1
RODADAS = [
    ("R1_pop20_ger50",  dict(n_pop=20, n_ger=50,  pc=0.8, pm=0.10, n_elite=1)),
    ("R2_pop50_ger80",  dict(n_pop=50, n_ger=80,  pc=0.8, pm=0.10, n_elite=2)),
    ("R3_pc0.6",        dict(n_pop=50, n_ger=80,  pc=0.6, pm=0.10, n_elite=2)),
    ("R4_pm0.30",       dict(n_pop=50, n_ger=80,  pc=0.8, pm=0.30, n_elite=2)),
    ("R5_sem_elitismo", dict(n_pop=50, n_ger=80,  pc=0.8, pm=0.10, n_elite=0)),
    ("R6_final",        dict(n_pop=80, n_ger=120, pc=0.9, pm=0.10, n_elite=2)),
]

# --- Saídas -----------------------------------------------------------------
PASTA_RESULTADOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados")
