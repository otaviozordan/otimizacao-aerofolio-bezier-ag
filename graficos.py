"""
Figuras para o artigo. Cada figura é salva em PNG (300 dpi) e PDF (vetorial).

Paleta categórica de ordem fixa, validada para daltonismo; o perfil de
referência é sempre cinza tracejado e o perfil otimizado, azul contínuo.
"""

import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from config import ALPHA_DEG, RE, CM_MAX, T_MIN, N_CP, PASTA_RESULTADOS
from geometria import X_CONTROLE, NOMES_VARIAVEIS, gera_perfil, espessura_e_arqueamento
from aerodinamica import hess_smith, arrasto_viscoso
from problema import LIM_INF, LIM_SUP, LIMIAR_VIAVEL, avalia

# --- Cores --------------------------------------------------------------------
AZUL, LARANJA, CINZA = "#257de0", "#f47230", "#7a7a7a"
CATEGORICAS = ["#257de0", "#f47230", "#00b894", "#f2a600",
               "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQUENCIAL = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]     # claro -> escuro
TEXTO, TEXTO_SEC, GRADE = "#191919", "#666666", "#e6e6e6"

ESTILO_REF = dict(color=CINZA, ls="--", lw=1.4, label="NACA 2412 (referência)")
ESTILO_OTIMO = dict(color=AZUL, ls="-", lw=2.0, label="Perfil otimizado")


def aplica_estilo():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": TEXTO_SEC, "axes.labelcolor": TEXTO, "text.color": TEXTO,
        "xtick.color": TEXTO_SEC, "ytick.color": TEXTO_SEC,
        "axes.grid": True, "grid.color": GRADE, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "lines.linewidth": 1.8,
        "legend.frameon": False, "figure.dpi": 110,
        "savefig.dpi": 300, "savefig.bbox": "tight",
    })


def salva(fig, nome):
    for ext in ("png", "pdf"):
        pasta = os.path.join(PASTA_RESULTADOS, ext)
        os.makedirs(pasta, exist_ok=True)
        fig.savefig(os.path.join(pasta, f"{nome}.{ext}"))
    plt.close(fig)


def descreve_config(c, latex=True):
    pc, pm = ("$p_c$", "$p_m$") if latex else ("pc", "pm")
    return (f"pop. {c['n_pop']}, {c['n_ger']} ger., {pc} = {c['pc']:.1f}, "
            f"{pm} = {c['pm']:.2f}, elite {c['n_elite']}")


def sem_rotulo(estilo):
    return {k: v for k, v in estilo.items() if k != "label"}


def rotulo_ao_lado(ax, x, y, texto):
    ax.annotate(texto, (x, y), xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=8.5)


# =============================================================================
# Convergência do AG
# =============================================================================
def fig_convergencia(nome, cfg, res):
    melhor, media = res["melhor"], res["media"]
    ger = np.arange(len(melhor))
    p10 = np.array([np.percentile(a[a > LIMIAR_VIAVEL], 10)
                    if (a > LIMIAR_VIAVEL).any() else np.nan for a in res["apt"]])

    fig, ax = plt.subplots(figsize=(6.3, 3.4))
    ax.fill_between(ger, p10, melhor, color=AZUL, alpha=0.12, lw=0,
                    label="Faixa da população (P10 – melhor)")
    ax.plot(ger, melhor, color=AZUL, label="Melhor indivíduo")
    ax.plot(ger, media, color=LARANJA, ls="--", lw=1.5, label="Média da população")
    rotulo_ao_lado(ax, ger[-1], melhor[-1], f"{melhor[-1]:.1f}")
    rotulo_ao_lado(ax, ger[-1], media[-1], f"{media[-1]:.1f}")

    piso = np.nanmin([np.nanpercentile(media, 5), np.nanmin(p10[len(p10) // 10:])])
    ax.set_ylim(piso - 3, melhor.max() + 0.06 * (melhor.max() - piso))
    ax.set_xlim(0, ger[-1] * 1.06)
    ax.set_xlabel("Geração")
    ax.set_ylabel(r"Aptidão  $F = C_l/C_d$")
    ax.set_title(f"{nome}: {descreve_config(cfg)}", loc="left")
    ax.legend(loc="lower right")
    salva(fig, f"convergencia_{nome}")


def fig_comparacao_rodadas(resumo):
    fig, (ax_conv, ax_final) = plt.subplots(1, 2, figsize=(9.5, 3.6),
                                            gridspec_kw=dict(width_ratios=[1.6, 1]))
    for cor, (nome, _, res, _) in zip(CATEGORICAS, resumo):
        ax_conv.plot(res["melhor"], color=cor, lw=1.6, label=nome)
    ax_conv.set_ylim(min(res["melhor"][5] for _, _, res, _ in resumo) - 2, None)
    ax_conv.set_xlabel("Geração")
    ax_conv.set_ylabel(r"Melhor $F = C_l/C_d$")
    ax_conv.set_title("(a) Convergência do melhor indivíduo", loc="left")
    ax_conv.legend(ncol=2, fontsize=8, loc="lower right")

    # Gráfico de pontos (eixo não começa em zero, então não usamos barras)
    nomes = [nome for nome, *_ in resumo]
    ld = np.array([r["E"] for *_, r in resumo])
    y = np.arange(len(nomes))[::-1]
    ax_final.hlines(y, ld.min() * 0.97, ld, color=GRADE, lw=1.5)
    ax_final.scatter(ld, y, s=60, color=AZUL, ec="white", lw=1, zorder=3)
    for yi, v in zip(y, ld):
        ax_final.annotate(f"{v:.1f}", (v, yi), xytext=(7, 0),
                          textcoords="offset points", va="center", fontsize=8.5)
    ax_final.set_yticks(y, nomes)
    ax_final.tick_params(axis="y", length=0)
    ax_final.set_xlim(ld.min() * 0.97, ld.max() * 1.03)
    ax_final.grid(axis="y", visible=False)
    ax_final.set_xlabel(r"$C_l/C_d$ do melhor indivíduo")
    ax_final.set_title("(b) Resultado final", loc="left")
    fig.tight_layout()
    salva(fig, "comparacao_rodadas")


# =============================================================================
# Geometria e aerodinâmica do perfil ótimo
# =============================================================================
def fig_geometria(X, X_ref):
    fig = plt.figure(figsize=(7.5, 5.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.45, wspace=0.28)
    ax = fig.add_subplot(gs[0, :])
    ax_t, ax_yc = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    # (a) contorno + polígono de controle
    for Xi, estilo in [(X_ref, ESTILO_REF), (X, ESTILO_OTIMO)]:
        xu, yu, xl, yl = gera_perfil(Xi, 200)
        ax.plot(np.r_[xu[::-1], xl[1:]], np.r_[yu[::-1], yl[1:]], **estilo)
    poligono = dict(color=AZUL, ms=4, lw=0.8, alpha=0.55)
    ax.plot(X_CONTROLE, [0, *X[:N_CP], 0], "o:", label="Polígono de controle (ótimo)",
            **poligono)
    ax.plot(X_CONTROLE, [0, *X[N_CP:], 0], "s:", **poligono)
    ax.set_aspect("equal")
    ax.set_xlabel("$x/c$"); ax.set_ylabel("$y/c$")
    ax.set_title("(a) Geometria", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, fontsize=8.5)

    # (b) espessura e (c) linha média
    for Xi, estilo in [(X_ref, ESTILO_REF), (X, ESTILO_OTIMO)]:
        xs, t, yc = espessura_e_arqueamento(Xi, np.linspace(0, 1, 301), n=200)
        ax_t.plot(xs, t, **sem_rotulo(estilo))
        ax_yc.plot(xs, yc, **sem_rotulo(estilo))
        i = np.argmax(t)
        ax_t.plot(xs[i], t[i], "o", color=estilo["color"], ms=5)
        e_otimo = estilo is ESTILO_OTIMO
        ax_t.annotate(f"{t[i] * 100:.1f}% em {xs[i]:.2f}c", (xs[i], t[i]),
                      xytext=(10, 3) if e_otimo else (-5, -55),
                      textcoords="offset points", fontsize=8, color=TEXTO_SEC,
                      arrowprops=None if e_otimo else
                      dict(arrowstyle="-", color=TEXTO_SEC, lw=0.6))
    ax_t.set_ylim(0, ax_t.get_ylim()[1] * 1.12)
    ax_t.axhline(T_MIN, color=TEXTO_SEC, lw=0.8, ls=":")
    ax_t.text(0.99, T_MIN - 0.004, f"$t_{{min}}$ = {T_MIN:.2f}", ha="right", va="top",
              fontsize=8, color=TEXTO_SEC)
    ax_t.set_xlabel("$x/c$"); ax_t.set_ylabel("$t/c$")
    ax_t.set_title("(b) Distribuição de espessura", loc="left")
    ax_yc.set_xlabel("$x/c$"); ax_yc.set_ylabel("$y_c/c$")
    ax_yc.set_title("(c) Linha média (arqueamento)", loc="left")
    salva(fig, "geometria")


def fig_distribuicao_cp(X, X_ref):
    n_intradorso = len(gera_perfil(X)[0]) - 1          # painéis do intradorso
    fig, ax = plt.subplots(figsize=(6.3, 4))
    for Xi, estilo in [(X_ref, ESTILO_REF), (X, ESTILO_OTIMO)]:
        esc = hess_smith(*gera_perfil(Xi), ALPHA_DEG)
        r = avalia(Xi)
        rotulo = f"{estilo['label']}: $C_l$ = {r['Cl']:.3f}, $C_m$ = {r['Cm']:+.3f}"
        ax.plot(esc.xc, esc.Cp, **{**estilo, "label": rotulo})

        superficies = [(r["xtr_ext"], slice(n_intradorso, None)),
                       (r["xtr_int"], slice(0, n_intradorso))]
        for x_tr, sup in superficies:
            if x_tr < 0.97:
                ordem = np.argsort(esc.xc[sup])
                cp_tr = np.interp(x_tr, esc.xc[sup][ordem], esc.Cp[sup][ordem])
                ax.plot(x_tr, cp_tr, "v", color=estilo["color"], ms=8, mec="white", mew=1)
    ax.plot([], [], "v", color=TEXTO_SEC, ms=7, label="Transição laminar–turbulenta")
    ax.invert_yaxis()
    ax.set_xlabel("$x/c$"); ax.set_ylabel("$C_p$")
    ax.set_title(rf"Distribuição de pressão, $\alpha$ = {ALPHA_DEG:.0f}°, "
                 rf"Re = {RE / 1e6:g}$\times10^6$", loc="left")
    ax.legend(loc="lower right", fontsize=8.5)
    salva(fig, "distribuicao_cp")


def polar(X, alfas):
    """Cl, Cd e Cm do perfil para uma lista de ângulos de ataque."""
    perfil = gera_perfil(X)
    resultado = []
    for a in alfas:
        try:
            esc = hess_smith(*perfil, a)
            Cd, _ = arrasto_viscoso(esc, RE)
            resultado.append((esc.Cl, Cd, esc.Cm))
        except (ValueError, np.linalg.LinAlgError):
            resultado.append((np.nan, np.nan, np.nan))
    return np.array(resultado).T


def fig_polares(X, X_ref, alfas=np.arange(-2, 10.01, 0.5)):
    fig, axs = plt.subplots(2, 2, figsize=(7.5, 5.6))
    ax_cl, ax_polar, ax_ld, ax_cm = axs.flat
    i_projeto = np.argmin(abs(alfas - ALPHA_DEG))

    for Xi, estilo in [(X_ref, ESTILO_REF), (X, ESTILO_OTIMO)]:
        Cl, Cd, Cm = polar(Xi, alfas)
        curvas = [(ax_cl, alfas, Cl), (ax_polar, Cd * 1e4, Cl),
                  (ax_ld, alfas, Cl / Cd), (ax_cm, alfas, Cm)]
        for ax, xv, yv in curvas:
            ax.plot(xv, yv, **estilo)
            ax.plot(xv[i_projeto], yv[i_projeto], "o", color=estilo["color"], ms=6,
                    mec="white", mew=1)

    for ax in (ax_cl, ax_ld, ax_cm):
        ax.axvline(ALPHA_DEG, color=TEXTO_SEC, lw=0.8, ls=":")
        ax.set_xlabel(r"$\alpha$ [graus]")
    ax_cm.axhline(-CM_MAX, color=TEXTO_SEC, lw=0.8, ls=":")
    ax_cm.text(0.98, -CM_MAX, f"restrição $C_m = -{CM_MAX}$ ", fontsize=8,
               color=TEXTO_SEC, ha="right", va="bottom",
               transform=ax_cm.get_yaxis_transform())

    ax_cl.set_ylabel("$C_l$");                ax_cl.set_title("(a) Sustentação", loc="left")
    ax_polar.set_xlabel(r"$C_d \times 10^4$"); ax_polar.set_ylabel("$C_l$")
    ax_polar.set_title("(b) Polar de arrasto", loc="left")
    ax_ld.set_ylabel("$C_l/C_d$");            ax_ld.set_title("(c) Eficiência", loc="left")
    ax_cm.set_ylabel("$C_{m,c/4}$");          ax_cm.set_title("(d) Momento", loc="left")

    handles = [Line2D([], [], **ESTILO_REF), Line2D([], [], **ESTILO_OTIMO)]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.text(0.5, -0.01, f"Ponto de projeto ($\\alpha$ = {ALPHA_DEG:.0f}°) marcado com "
             f"círculo; Re = {RE / 1e6:g}×10⁶", ha="center", fontsize=8, color=TEXTO_SEC)
    salva(fig, "polares")


# =============================================================================
# Histórico da população
# =============================================================================
def fig_historico_variaveis(res, X_ref):
    P = np.array(res["pop"])                     # (geração, indivíduo, variável)
    ger = np.arange(P.shape[0])
    melhor = np.array([p[np.argmax(a)] for p, a in zip(res["pop"], res["apt"])])

    fig, axs = plt.subplots(2, N_CP, figsize=(2.1 * N_CP, 4.6), sharex=True)
    for k, (ax, nome) in enumerate(zip(axs.flat, NOMES_VARIAVEIS)):
        ax.fill_between(ger, P[:, :, k].min(1), P[:, :, k].max(1), color=AZUL,
                        alpha=0.15, lw=0)
        ax.plot(ger, P[:, :, k].mean(1), color=AZUL, lw=1.2)
        ax.plot(ger, melhor[:, k], color=LARANJA, lw=1.2)
        ax.axhline(X_ref[k], color=CINZA, lw=0.8, ls="--")
        ax.set_ylim(LIM_INF[k], LIM_SUP[k])
        ax.set_title(f"${nome[0]}_{{{nome[1]},{nome[2:]}}}$", fontsize=10)
        ax.tick_params(labelsize=7.5)
    for ax in axs[1]:
        ax.set_xlabel("Geração")
    axs[0, 0].set_ylabel("Extradorso\n$y/c$")
    axs[1, 0].set_ylabel("Intradorso\n$y/c$")

    legenda = [Patch(color=AZUL, alpha=0.25, label="Faixa (mín–máx)"),
               Line2D([], [], color=AZUL, lw=1.2, label="Média"),
               Line2D([], [], color=LARANJA, lw=1.2, label="Melhor indivíduo"),
               Line2D([], [], color=CINZA, lw=0.8, ls="--", label="NACA 2412")]
    fig.legend(handles=legenda, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    salva(fig, "historico_variaveis")


def fig_populacao_objetivos(res, X_ref, folga_t=0.005):
    """População no plano (Cm, Cl/Cd) em quatro gerações."""
    ultima = len(res["pop"]) - 1
    geracoes = sorted({0, ultima // 10, ultima // 3, ultima})

    fig, ax = plt.subplots(figsize=(6.3, 4))
    for cor, g in zip(SEQUENCIAL[-len(geracoes):], geracoes):
        pontos = []
        for X in res["pop"][g]:
            try:
                r = avalia(X)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if np.isfinite(r["E"]) and r["tmax"] >= T_MIN - folga_t and r["tmin"] > 0:
                pontos.append((r["Cm"], r["E"]))
        if pontos:
            cm, ld = np.array(pontos).T
            ax.scatter(cm, ld, s=22, color=cor, ec="white", lw=0.5,
                       label=f"Geração {g}", zorder=3)

    ref, otimo = avalia(X_ref), avalia(res["X"])
    ax.scatter(ref["Cm"], ref["E"], marker="s", s=60, color=CINZA, ec="white",
               label="NACA 2412", zorder=4)
    ax.scatter(otimo["Cm"], otimo["E"], marker="*", s=180, color=LARANJA, ec="white",
               label="Ótimo", zorder=5)
    ax.axvline(-CM_MAX, color=TEXTO_SEC, lw=0.8, ls=":")
    ax.text(-CM_MAX, ax.get_ylim()[0], f"  $C_m = -{CM_MAX}$", fontsize=8,
            color=TEXTO_SEC, va="bottom")
    ax.set_xlabel(r"$C_{m,c/4}$"); ax.set_ylabel(r"$C_l/C_d$")
    ax.set_title("Evolução da população no espaço dos objetivos (perfis com "
                 f"$t/c \\geq$ {T_MIN - folga_t:.3f})", loc="left", fontsize=10)
    ax.legend(loc="best", fontsize=8.5)
    salva(fig, "populacao_objetivos")


def gera_todas(resumo, nome_melhor, X_ref):
    aplica_estilo()
    for nome, cfg, res, _ in resumo:
        fig_convergencia(nome, cfg, res)
    fig_comparacao_rodadas(resumo)

    res = next(res for nome, _, res, _ in resumo if nome == nome_melhor)
    fig_geometria(res["X"], X_ref)
    fig_distribuicao_cp(res["X"], X_ref)
    fig_polares(res["X"], X_ref)
    fig_historico_variaveis(res, X_ref)
    fig_populacao_objetivos(res, X_ref)
