import time

import numpy as np

from chromosome import initial_population
from config import (N_TRI, SEED, POP, GENS, K, ELITE, P_MUT, P_SWAP,
                    COORD_STD, COLOR_STD, LOW, HIGH)
from fitness import fitness


def tournament_selection(population, fits, rng):
    players = rng.choice(len(population), size=K, replace=False)
    winner = max(players, key=lambda i: fits[i])
    return population[winner]


def uniform_crossover(parent1, parent2, rng):
    from_first = rng.random(N_TRI) < 0.5        
    return np.where(from_first[:, None], parent1, parent2)


def pick_columns(rng):
    vertex = rng.integers(3)
    channel = rng.integers(4)
    return [2 * vertex, 2 * vertex + 1, 6 + channel]


def gaussian_mutation(gene, rng):
    cols = pick_columns(rng)
    noise = rng.normal(0, [COORD_STD, COORD_STD, COLOR_STD])
    gene[cols] = np.clip(np.rint(gene[cols] + noise), LOW[cols], HIGH[cols])


def uniform_mutation(gene, rng):
    cols = pick_columns(rng)
    gene[cols] = rng.integers(LOW[cols], HIGH[cols] + 1)


def layer_swap_mutation(chromosome, rng):
    a, b = rng.choice(N_TRI, size=2, replace=False)
    chromosome[[a, b]] = chromosome[[b, a]]


def mutate(chromosome, rng, mutate_gene):
    child = chromosome.copy()
    for gene in child:                        
        if rng.random() < P_MUT:
            mutate_gene(gene, rng)
    if rng.random() < P_SWAP:
        layer_swap_mutation(child, rng)
    return child


def elitism(population, fits):
    best_first = np.argsort(fits)[::-1]
    return [population[i].copy() for i in best_first[:ELITE]]


def next_generation(population, fits, rng, mutate_gene):
    new_population = elitism(population, fits)
    while len(new_population) < POP:
        parent1 = tournament_selection(population, fits, rng)
        parent2 = tournament_selection(population, fits, rng)
        child = uniform_crossover(parent1, parent2, rng)
        new_population.append(mutate(child, rng, mutate_gene))
    return new_population


def run(target, name, mutate_gene):
    rng = np.random.default_rng(SEED)            
    population = initial_population(POP, rng)
    history, snapshots = [], {}
    start = time.time()

    for gen in range(GENS + 1):
        fits = [fitness(ch, target) for ch in population]
        best = int(np.argmax(fits))
        history.append((gen, fits[best], float(np.mean(fits))))

        if gen % 50 == 0:
            snapshots[gen] = population[best].copy()
        if gen % 100 == 0:
            print(f"{name:8} gen {gen:4}  best {fits[best]:>13,}  "
                  f"{time.time() - start:.0f}s")
        if gen < GENS:
            population = next_generation(population, fits, rng, mutate_gene)

    return history, snapshots
