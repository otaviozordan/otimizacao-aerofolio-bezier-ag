# Otimização de perfil Bézier com Algoritmo Genético — EMA801 (2026/2)

Maximiza a eficiência aerodinâmica (Cl/Cd) de um perfil parametrizado por curvas
de Bézier, com |Cm| limitado, usando um AG de codificação real.

- **Geometria:** extradorso e intradorso em Bézier; 2·`N_CP` variáveis (ordenadas dos
  pontos de controle), com limites de ± `DELTA` em torno do NACA 2412 ajustado.
- **Aerodinâmica:** painéis de Hess-Smith (escoamento potencial) + camada limite
  integral (Thwaites / Michel / Head) e arrasto de Squire-Young.
- **Restrições:** |Cm| ≤ `CM_MAX`, t/c ≥ `T_MIN`, espessura mínima na região traseira,
  bordo de fuga exequível (t(`X_BF`) ≥ `T_BF_MIN` e `ANGULO_BF_MIN` ≤ ângulo do BF ≤
  `ANGULO_BF_MAX`), sem separação turbulenta (via penalidade). Perfis com superfícies
  cruzadas (t ≤ 0) são descartados antes da análise aerodinâmica.

## Como rodar

```bash
pip install numpy matplotlib
python otimiza_aerofolio_bezier.py              # roda todas as rodadas e gera as saídas
python otimiza_aerofolio_bezier.py --graficos   # refaz só figuras/relatório (usa resultados/dados.pkl)
```

Os parâmetros ficam em `config.py`. As saídas vão para `resultados/`: `png/` e `pdf/`
com as figuras, além de `resumo.txt`, `rodadas.csv`, `historicos/` e os arquivos `.dat`
(formato Selig).

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `config.py` | parâmetros do problema e das rodadas do AG |
| `geometria.py` | curvas de Bézier e perfil NACA de referência |
| `aerodinamica.py` | método de painéis + camada limite |
| `problema.py` | limites, avaliação do perfil e função objetivo |
| `algoritmo_genetico.py` | o AG (genérico) |
| `graficos.py` | figuras do artigo |
| `saidas.py` | relatório, CSVs e coordenadas |

## Situação / pendências

- O código foi reorganizado em módulos, e os números conferem com a versão anterior
  (mesma aptidão, bit a bit). O fluxo completo novo (`main` → relatório → figuras)
  ainda não foi executado de ponta a ponta.
- O tempo de execução está alto: são cerca de 27 mil avaliações com `N_CP = 7`. Ideias para
  acelerar: avaliar a população em paralelo (multiprocessing), guardar em cache os
  indivíduos repetidos (elite), reescrever o laço do método de Head com `math` em vez de
  escalares NumPy, e reduzir as rodadas durante os testes.
- Opcional: fronteira de Pareto L/D × Cm, variando `CM_MAX`.
