"""Genetic algorithm for higher-order portfolio optimisation.

Integer-encoded population, uniform crossover on the bit decomposition,
single-bit mutation, tournament selection, and an elite-preserving
replacement rule.  The algorithm deliberately uses off-the-shelf GA design
choices so that the reviewer cannot claim the baseline is hand-tuned.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .instances import Instance
from .objective import share_to_bits, decode_shares, penalised_objective
from .bals import _random_budget_start, _continuous_seed


@dataclass
class GAConfig:
    population: int = 64
    n_generations: int = 200
    tournament_size: int = 4
    mutation_rate: float = 0.02
    crossover_rate: float = 0.9
    elite_frac: float = 0.1
    seed: int = 20260418
    warm_start: bool = True


@dataclass
class GAResult:
    x: np.ndarray
    f_lambda: float
    runtime_s: float
    config: GAConfig
    n_evals: int = 0


def _init_population(inst: Instance, cfg: GAConfig,
                     rng: np.random.Generator) -> np.ndarray:
    pop = np.zeros((cfg.population, inst.n_qubits), dtype=np.int64)
    for k in range(cfg.population):
        if cfg.warm_start and k == 0:
            x = _continuous_seed(inst, 1.0)  # shape only
            pop[k] = share_to_bits(x, inst)
        else:
            x = _random_budget_start(inst, rng)
            pop[k] = share_to_bits(x, inst)
    return pop


def _fitness(pop: np.ndarray, inst: Instance, lam: float) -> np.ndarray:
    fits = np.empty(len(pop))
    for i, z in enumerate(pop):
        x = decode_shares(z, inst)
        fits[i] = penalised_objective(x, inst, lam)
    return fits


def _tournament(fits: np.ndarray, k: int, rng: np.random.Generator) -> int:
    idx = rng.integers(0, len(fits), size=k)
    return int(idx[np.argmin(fits[idx])])


def run_ga(inst: Instance, lam: float,
           config: Optional[GAConfig] = None) -> GAResult:
    cfg = config or GAConfig()
    rng = np.random.default_rng(cfg.seed ^ (hash(inst.id) & 0xFFFFFFFF))
    t0 = time.time()

    pop = _init_population(inst, cfg, rng)
    fits = _fitness(pop, inst, lam)
    total_evals = len(pop)
    n_elite = max(1, int(cfg.elite_frac * cfg.population))

    for gen in range(cfg.n_generations):
        order = np.argsort(fits)
        elite = pop[order[:n_elite]].copy()

        children: list[np.ndarray] = []
        while len(children) + n_elite < cfg.population:
            p1 = pop[_tournament(fits, cfg.tournament_size, rng)]
            p2 = pop[_tournament(fits, cfg.tournament_size, rng)]
            if rng.random() < cfg.crossover_rate:
                mask = rng.random(size=p1.shape) < 0.5
                child = np.where(mask, p1, p2).copy()
            else:
                child = p1.copy()
            mutate = rng.random(size=child.shape) < cfg.mutation_rate
            child[mutate] ^= 1
            children.append(child)

        pop = np.vstack([elite, np.array(children, dtype=np.int64)])
        fits = _fitness(pop, inst, lam)
        total_evals += len(pop)

    best_i = int(np.argmin(fits))
    z_best = pop[best_i]
    x_best = decode_shares(z_best, inst)
    return GAResult(x=x_best, f_lambda=float(fits[best_i]),
                    runtime_s=time.time() - t0, config=cfg,
                    n_evals=int(total_evals))
