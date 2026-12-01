"""
Otimização de perfil aerodinâmico parametrizado por curvas de Bézier
com um Algoritmo Genético de codificação real.
EMA801 — Métodos de Otimização — 2026/2

Organização do código:
    config.py              parâmetros do problema e das rodadas do AG
    geometria.py           curvas de Bézier e perfil NACA de referência
    aerodinamica.py        painéis de Hess-Smith + camada limite integral
    problema.py            limites, avaliação do perfil e função objetivo
    algoritmo_genetico.py  o AG (genérico)
    graficos.py            figuras do artigo (PNG e PDF)
    saidas.py              relatório, CSVs e coordenadas .dat

Uso:
    python otimiza_aerofolio_bezier.py              roda todas as rodadas e gera as saídas
    python otimiza_aerofolio_bezier.py --graficos   refaz só as saídas a partir de
                                                    resultados/dados.pkl
"""

import os
import pickle
import sys

from config import RODADAS, SEMENTE, PASTA_RESULTADOS
from problema import X_REF, LIM_INF, LIM_SUP, LIMIAR_VIAVEL, objetivo, avalia
from algoritmo_genetico import algoritmo_genetico
import graficos
import saidas

ARQUIVO_DADOS = os.path.join(PASTA_RESULTADOS, "dados.pkl")


def executa_rodadas():
    """Roda o AG para cada configuração. Retorna [(nome, cfg, historico, desempenho)]."""
    resumo = []
    for nome, cfg in RODADAS:
        print(f"Rodando {nome} ({graficos.descreve_config(cfg, latex=False)}) ...",
              flush=True)
        res = algoritmo_genetico(objetivo, LIM_INF, LIM_SUP, **cfg, seed=SEMENTE,
                                 limiar_viavel=LIMIAR_VIAVEL)
        resumo.append((nome, cfg, res, avalia(res["X"])))
    return resumo


def carrega_ou_executa():
    if "--graficos" in sys.argv and os.path.exists(ARQUIVO_DADOS):
        print("Resultados carregados de", ARQUIVO_DADOS)
        with open(ARQUIVO_DADOS, "rb") as f:
            return pickle.load(f)
    resumo = executa_rodadas()
    with open(ARQUIVO_DADOS, "wb") as f:
        pickle.dump(resumo, f)
    return resumo


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(PASTA_RESULTADOS, exist_ok=True)

    resumo = carrega_ou_executa()
    nome_melhor, _, res_melhor, _ = max(resumo, key=lambda rodada: rodada[2]["F"])

    texto = saidas.texto_relatorio(resumo, nome_melhor, X_REF)
    print(texto)
    saidas.salva_texto(texto)
    saidas.salva_csv_rodadas(resumo)
    saidas.salva_csv_historicos(resumo)
    saidas.salva_coordenadas(res_melhor["X"], "perfil_otimo.dat", "BEZIER-OTIMO")
    saidas.salva_coordenadas(X_REF, "perfil_referencia.dat", "NACA2412-BEZIER")

    print("\nGerando gráficos ...")
    graficos.gera_todas(resumo, nome_melhor, X_REF)
    print(f"Saídas em: {PASTA_RESULTADOS}  (figuras em png/ e pdf/)")


if __name__ == "__main__":
    main()
