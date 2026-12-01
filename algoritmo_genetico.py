"""
Algoritmo genético de codificação real (maximização).

    seleção     torneio binário
    cruzamento  BLX-α (α = 0.5), com probabilidade pc
    mutação     gaussiana gene a gene, com probabilidade pm e desvio
                sigma·(lim_sup − lim_inf)
    elitismo    os n_elite melhores passam direto para a próxima geração
"""

import numpy as np


def algoritmo_genetico(objetivo, lim_inf, lim_sup, n_pop=50, n_ger=80, pc=0.8,
                       pm=0.1, n_elite=2, sigma=0.1, alfa_blx=0.5, seed=None,
                       limiar_viavel=-1e3):
    """
    Retorna um dicionário com:
        X, F      melhor indivíduo da última geração e sua aptidão
        pop, apt  populações e aptidões de todas as gerações (0 .. n_ger)
        melhor    melhor aptidão por geração
        media     aptidão média por geração (somente indivíduos viáveis)
    """
    rng = np.random.default_rng(seed)
    n_var = len(lim_inf)
    faixa = lim_sup - lim_inf

    def avalia_populacao(pop):
        return np.array([objetivo(ind) for ind in pop])

    def torneio(pop, apt):
        i, j = rng.integers(0, n_pop, 2)
        return pop[i] if apt[i] > apt[j] else pop[j]

    def cruzamento(p1, p2):
        if rng.random() >= pc:
            return p1.copy(), p2.copy()
        lo, hi = np.minimum(p1, p2), np.maximum(p1, p2)
        d = alfa_blx * (hi - lo)
        return rng.uniform(lo - d, hi + d), rng.uniform(lo - d, hi + d)

    def mutacao(filho):
        genes = rng.random(n_var) < pm
        filho[genes] += rng.normal(0, sigma * faixa[genes])
        return np.clip(filho, lim_inf, lim_sup)

    pop = lim_inf + rng.random((n_pop, n_var)) * faixa
    apt = avalia_populacao(pop)
    hist_pop, hist_apt = [pop.copy()], [apt.copy()]

    for _ in range(n_ger):
        elite = np.argsort(apt)[::-1][:n_elite]
        nova = [pop[i].copy() for i in elite]
        while len(nova) < n_pop:
            f1, f2 = cruzamento(torneio(pop, apt), torneio(pop, apt))
            nova += [mutacao(f1), mutacao(f2)]
        pop = np.array(nova[:n_pop])
        apt = avalia_populacao(pop)
        hist_pop.append(pop.copy())
        hist_apt.append(apt.copy())

    def media_viavel(a):
        a = a[a > limiar_viavel]
        return a.mean() if a.size else np.nan

    i = np.argmax(apt)
    return dict(X=pop[i], F=apt[i], pop=hist_pop, apt=hist_apt,
                melhor=np.array([a.max() for a in hist_apt]),
                media=np.array([media_viavel(a) for a in hist_apt]))
