"""
Figuras exclusivas do artigo (parametrização e fluxograma) e cópia das figuras
de resultados para artigo/figuras/, deixando a pasta artigo/ autossuficiente
(pode ser enviada inteira ao Overleaf).

Uso (a partir da pasta do projeto):
    python artigo/figuras_artigo.py
"""

import os
import shutil
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(AQUI))

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from config import PASTA_RESULTADOS
from geometria import X_CONTROLE, gera_perfil, separa_superficies, angulo_bordo_fuga
from problema import X_REF
import graficos as g

PASTA = os.path.join(AQUI, "figuras")
FIGURAS_RESULTADOS = ["geometria", "distribuicao_cp", "polares", "comparacao_rodadas",
                      "historico_variaveis", "populacao_objetivos",
                      "convergencia_R2_pop50_ger80", "convergencia_R5_sem_elitismo",
                      "convergencia_R6_final"]


def salva(fig, nome):
    os.makedirs(PASTA, exist_ok=True)
    fig.savefig(os.path.join(PASTA, f"{nome}.pdf"))
    fig.savefig(os.path.join(PASTA, f"{nome}.png"))
    plt.close(fig)


def fig_parametrizacao():
    """Perfil de referência com os polígonos de controle e os pontos numerados."""
    xu, yu, xl, yl = gera_perfil(X_REF, 200)
    y_ext, y_int = separa_superficies(X_REF)

    fig, ax = plt.subplots(figsize=(7.5, 2.9))
    ax.plot(xu, yu, color=g.AZUL, lw=2, label="Extradorso (Bézier)")
    ax.plot(xl, yl, color=g.LARANJA, lw=2, label="Intradorso (Bézier)")
    ax.plot(X_CONTROLE, y_ext, "o:", color=g.AZUL, ms=5, lw=0.9, alpha=0.8,
            label="Polígono de controle")
    ax.plot(X_CONTROLE, y_int, "s:", color=g.LARANJA, ms=5, lw=0.9, alpha=0.8)

    desloc_u = {1: (-16, 4), 2: (-8, 9)}
    desloc_l = {1: (-16, -6), 2: (4, -12)}
    for k in range(1, len(X_CONTROLE) - 1):           # variáveis de projeto
        ax.annotate(f"$y_{{u{k}}}$", (X_CONTROLE[k], y_ext[k]),
                    xytext=desloc_u.get(k, (3, 5)),
                    textcoords="offset points", fontsize=8.5, color=g.AZUL)
        ax.annotate(f"$y_{{l{k}}}$", (X_CONTROLE[k], y_int[k]),
                    xytext=desloc_l.get(k, (3, -12)),
                    textcoords="offset points", fontsize=8.5, color=g.LARANJA)
        ax.axvline(X_CONTROLE[k], color=g.GRADE, lw=0.8, zorder=0)
    ax.annotate("BA fixo $(0,0)$", (0, 0), xytext=(40, -38), textcoords="offset points",
                fontsize=8, color=g.TEXTO_SEC, arrowprops=dict(arrowstyle="-", lw=0.6))
    ax.annotate(f"BF fixo $(1,0)$, ângulo {angulo_bordo_fuga(X_REF):.0f}°", (1, 0),
                xytext=(-110, -40), textcoords="offset points", fontsize=8,
                color=g.TEXTO_SEC, arrowprops=dict(arrowstyle="-", lw=0.6))
    ax.set_xlabel("$x/c$"); ax.set_ylabel("$y/c$")
    ax.set_aspect("equal"); ax.set_ylim(-0.12, 0.17)
    ax.grid(False)
    ax.legend(loc="upper right", ncol=3, fontsize=8, bbox_to_anchor=(1, 1.22))
    salva(fig, "parametrizacao")


def fig_fluxograma():
    """Laço do AG acoplado à avaliação aerodinâmica."""
    caixas = [
        ("Início: população aleatória\nem $[X_{inf},\\,X_{sup}]$", g.CINZA),
        ("Geometria Bézier\n$X \\rightarrow (x, y)$", g.AZUL),
        ("Superfícies cruzadas?\n$t(x) \\leq 0$", g.LARANJA),
        ("Hess-Smith\n$C_p,\\ C_l,\\ C_m$", g.AZUL),
        ("Camada limite\nThwaites · Michel · Head\n$C_d$ (Squire-Young)", g.AZUL),
        ("Aptidão penalizada\n$F = C_l/C_d - r\\,\\phi(X)$", g.AZUL),
        ("Torneio · BLX-$\\alpha$ ·\nmutação gaussiana · elitismo", g.CINZA),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 2.7))
    ax.set_xlim(0, 7.5); ax.set_ylim(0, 2.7); ax.axis("off")
    pos = [(0.0, 1.6), (1.95, 1.6), (3.9, 1.6), (5.85, 1.6),
           (5.85, 0.1), (3.9, 0.1), (1.95, 0.1)]
    w, h = 1.6, 0.95
    for (texto, cor), (x, y) in zip(caixas, pos):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=cor, alpha=0.13, ec=cor, lw=1.2))
        ax.text(x + w / 2, y + h / 2, texto, ha="center", va="center", fontsize=8)

    def seta(a, b, texto=None, **kw):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10,
                                     lw=1, color=g.TEXTO_SEC, **kw))
        if texto:
            ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.07, texto, fontsize=7.5,
                    ha="center", color=g.TEXTO_SEC)

    sup, inf = 1.6 + h / 2, 0.1 + h / 2
    seta((0.0 + w, sup), (1.95, sup))
    seta((1.95 + w, sup), (3.9, sup))
    seta((3.9 + w, sup), (5.85, sup), "não")
    seta((5.85 + w / 2, 1.6), (5.85 + w / 2, 0.1 + h))
    seta((5.85, inf), (3.9 + w, inf))
    seta((3.9 + w / 2, 1.6), (3.9 + w / 2, 0.1 + h))
    ax.text(3.9 + w / 2 + 0.08, 1.33, "sim: $F = -10^6$", fontsize=7.5, color=g.TEXTO_SEC)
    seta((3.9, inf), (1.95 + w, inf))
    seta((1.95 + w / 2, 0.1 + h), (1.95 + w / 2, 1.6))
    ax.text(1.95 + w / 2 - 0.08, 1.33, "nova geração", fontsize=7.5, ha="right",
            color=g.TEXTO_SEC)
    ax.text(0.0 + w / 2, inf, "repete até\n$n_{ger}$ gerações", ha="center",
            va="center", fontsize=7.5, color=g.TEXTO_SEC)
    salva(fig, "fluxograma")


def copia_resultados():
    os.makedirs(PASTA, exist_ok=True)
    for nome in FIGURAS_RESULTADOS:
        shutil.copy(os.path.join(PASTA_RESULTADOS, "pdf", f"{nome}.pdf"), PASTA)


if __name__ == "__main__":
    g.aplica_estilo()
    fig_parametrizacao()
    fig_fluxograma()
    copia_resultados()
    print("Figuras em", PASTA)
