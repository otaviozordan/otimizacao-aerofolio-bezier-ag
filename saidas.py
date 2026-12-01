"""Saídas em texto: relatório resumido, CSVs e coordenadas do perfil."""

import csv
import os

import numpy as np

from config import (ALPHA_DEG, RE, CM_MAX, T_MIN, T_TRASEIRA_MIN, X_TRASEIRA,
                    T_BF_MIN, X_BF, ANGULO_BF_MIN, ANGULO_BF_MAX, N_CP, DELTA, PASTA_RESULTADOS)
from geometria import NOMES_VARIAVEIS, gera_perfil
from problema import LIM_INF, LIM_SUP, avalia
from graficos import descreve_config

LARGURA = 92


def texto_relatorio(resumo, nome_melhor, X_ref):
    linhas = []
    escreve = linhas.append
    duplo, simples = "=" * LARGURA, "  " + "-" * (LARGURA - 4)

    escreve(duplo)
    escreve("  OTIMIZAÇÃO DE PERFIL BÉZIER COM ALGORITMO GENÉTICO — EMA801")
    escreve(duplo)
    escreve(f"  Ponto de projeto : alpha = {ALPHA_DEG:.1f} graus, Re = {RE:.2e}")
    escreve(f"  Variáveis        : {2 * N_CP} (y dos pontos de controle), "
            f"limites = NACA 2412 ± {DELTA}")
    escreve("  Objetivo         : maximizar Cl/Cd")
    escreve(f"  Restrições       : |Cm| <= {CM_MAX}, t/c >= {T_MIN}, "
            f"t({X_TRASEIRA}c) >= {T_TRASEIRA_MIN}, sem separação")
    escreve(f"  Bordo de fuga    : t({X_BF}c) >= {T_BF_MIN}, "
            f"{ANGULO_BF_MIN:g}° <= ângulo do BF <= {ANGULO_BF_MAX:g}°")

    # --- Tabela das rodadas ---
    escreve("")
    escreve("  RODADAS")
    escreve(simples)
    escreve(f"  {'Rodada':<18}{'pop':>5}{'ger':>5}{'pc':>6}{'pm':>6}{'elite':>6}"
            f"{'F':>9}{'Cl':>8}{'Cd':>9}{'Cm':>9}{'L/D':>8}{'t/c':>7}")
    escreve(simples)
    for nome, c, res, r in resumo:
        escreve(f"  {nome:<18}{c['n_pop']:>5}{c['n_ger']:>5}{c['pc']:>6.2f}"
                f"{c['pm']:>6.2f}{c['n_elite']:>6}{res['F']:>9.2f}{r['Cl']:>8.3f}"
                f"{r['Cd']:>9.5f}{r['Cm']:>+9.4f}{r['E']:>8.1f}{r['tmax']:>7.3f}")
    escreve(simples)

    # --- Vetor ótimo ---
    nome, cfg, res, r = next(s for s in resumo if s[0] == nome_melhor)
    X, ref = res["X"], avalia(X_ref)
    escreve("")
    escreve(f"  MELHOR RODADA: {nome}  ({descreve_config(cfg, latex=False)})")
    escreve("")
    escreve(f"  {'Variável':<10}{'NACA 2412':>12}{'Ótimo':>12}"
            f"{'Lim. inf':>12}{'Lim. sup':>12}   Situação")
    for k, nome_var in enumerate(NOMES_VARIAVEIS):
        folga = min(X[k] - LIM_INF[k], LIM_SUP[k] - X[k]) / (LIM_SUP[k] - LIM_INF[k])
        situacao = "no limite" if folga < 0.02 else ""
        escreve(f"  {nome_var:<10}{X_ref[k]:>12.5f}{X[k]:>12.5f}"
                f"{LIM_INF[k]:>12.5f}{LIM_SUP[k]:>12.5f}   {situacao}")

    # --- Comparação com a referência ---
    escreve("")
    escreve(f"  {'Grandeza':<26}{'NACA 2412':>12}{'Ótimo':>12}{'Variação':>12}")
    grandezas = [("Cl", "Cl", ".4f", True), ("Cd", "Cd", ".5f", True),
                 ("Cm", "Cm (c/4)", "+.4f", True), ("E", "Cl/Cd", ".2f", True),
                 ("tmax", "t/c máx.", ".4f", False),
                 ("t_bf", f"t/c em x/c = {X_BF}", ".4f", False),
                 ("angulo_bf", "Ângulo do BF [graus]", ".1f", False),
                 ("xtr_ext", "Transição extradorso x/c", ".3f", False),
                 ("xtr_int", "Transição intradorso x/c", ".3f", False)]
    for chave, rotulo, fmt, mostra_variacao in grandezas:
        a, b = ref[chave], r[chave]
        variacao = f"{(b - a) / abs(a) * 100:+.1f}%" if mostra_variacao else ""
        escreve(f"  {rotulo:<26}{format(a, fmt):>12}{format(b, fmt):>12}{variacao:>12}")
    sim_nao = lambda v: "sim" if v else "não"
    escreve(f"  {'Separação turbulenta':<26}{sim_nao(ref['sep']):>12}{sim_nao(r['sep']):>12}")
    escreve(duplo)
    return "\n".join(linhas)


def salva_texto(texto, nome_arquivo="resumo.txt"):
    with open(os.path.join(PASTA_RESULTADOS, nome_arquivo), "w", encoding="utf-8") as f:
        f.write(texto + "\n")


def salva_csv_rodadas(resumo):
    cabecalho = ["rodada", "n_pop", "n_ger", "pc", "pm", "n_elite", "F", "Cl", "Cd",
                 "Cm", "L/D", "t/c", "xtr_ext", "xtr_int", *NOMES_VARIAVEIS]
    caminho = os.path.join(PASTA_RESULTADOS, "rodadas.csv")
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(cabecalho)
        for nome, c, res, r in resumo:
            w.writerow([nome, c["n_pop"], c["n_ger"], c["pc"], c["pm"], c["n_elite"],
                        f"{res['F']:.4f}", f"{r['Cl']:.5f}", f"{r['Cd']:.6f}",
                        f"{r['Cm']:.5f}", f"{r['E']:.3f}", f"{r['tmax']:.4f}",
                        f"{r['xtr_ext']:.3f}", f"{r['xtr_int']:.3f}",
                        *[f"{v:.6f}" for v in res["X"]]])


def salva_csv_historicos(resumo):
    pasta = os.path.join(PASTA_RESULTADOS, "historicos")
    os.makedirs(pasta, exist_ok=True)
    for nome, _, res, _ in resumo:
        with open(os.path.join(pasta, f"historico_{nome}.csv"), "w", newline="") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["geracao", "melhor", "media"])
            for g, (melhor, media) in enumerate(zip(res["melhor"], res["media"])):
                w.writerow([g, f"{melhor:.4f}", f"{media:.4f}"])


def salva_coordenadas(X, nome_arquivo, titulo):
    """Formato Selig (BF -> extradorso -> BA -> intradorso -> BF), lido pelo XFOIL."""
    xu, yu, xl, yl = gera_perfil(X, 100)
    x, y = np.r_[xu[::-1], xl[1:]], np.r_[yu[::-1], yl[1:]]
    with open(os.path.join(PASTA_RESULTADOS, nome_arquivo), "w") as f:
        f.write(titulo + "\n")
        for xi, yi in zip(x, y):
            f.write(f"{xi:10.6f} {yi:10.6f}\n")
