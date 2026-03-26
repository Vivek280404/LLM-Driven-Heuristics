"""
================================================================================
TTP ALGORITHM COMPARISON FRAMEWORK
================================================================================
Algorithms:
  1. HGSADC-BRKGA  — Hybrid Genetic Search + BRKGA (your algorithm)
  2. MEA            — Memetic Evolutionary Algorithm
                      (Polyakovskiy et al., CEC 2014)
  3. CS2SA          — Cooperative Search with Simulated Annealing
                      (El Yafrani & Ahiod, GECCO 2016)
  4. S5             — Simple but Effective Heuristic
                      (Faulkner et al., CEC 2015)

Output:
  - results/comparison_<timestamp>.csv   (unified results table)
  - results/plots/                       (research-grade plots)
================================================================================
"""

import numpy as np
import math
import os
import time
import csv
import copy
import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator
import pandas as pd
from tqdm import tqdm
from datetime import datetime


# ─────────────────────────────────────────────────────────────────────────────
# SHARED PALETTE  (used by every plot)
# ─────────────────────────────────────────────────────────────────────────────
ALGO_COLORS = {
    "HGSADC-BRKGA": "#E63946",   # vivid red
    "MEA":           "#2196F3",   # blue
    "CS2SA":         "#FF9800",   # orange
    "S5":            "#4CAF50",   # green
}
ALGO_MARKERS = {
    "HGSADC-BRKGA": "o",
    "MEA":           "s",
    "CS2SA":         "^",
    "S5":            "D",
}
ALGO_ORDER = ["S5", "MEA", "CS2SA", "HGSADC-BRKGA"]


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — INSTANCE & CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

class Config:
    # HGSADC-BRKGA
    MU                    = 25
    LAMBDA_RATIO          = 0.5
    ELITE_FRACTION        = 0.06
    ELITE_INHERIT_PROB    = 0.7
    MUTANT_PROB           = 0.10
    EDUCATION_PROB        = 1.0
    REPAIR_PROB           = 0.5
    TWO_OPT_ITERATIONS    = 100
    BIAS_UPDATE_INTERVAL  = 50
    BIAS_LEARNING_RATE    = 0.2
    INITIAL_PENALTY_Q     = 1.0
    TARGET_FEASIBLE_RATIO = 0.02
    PENALTY_ADJUST_INTERVAL = 100
    STAGNATION_LIMIT      = 1000
    DIVERSIFICATION_INTERVAL = 150
    MAX_TIME_MINUTES      = 30

    # MEA
    MEA_POP_SIZE          = 50
    MEA_MAX_GEN           = 200
    MEA_MUTATION_RATE     = 0.1
    MEA_TOURNAMENT_K      = 3

    # CS2SA
    CS2SA_T_INIT          = 1000.0
    CS2SA_T_MIN           = 1e-3
    CS2SA_ALPHA           = 0.995
    CS2SA_STEPS_PER_T     = 50

    # S5 — no hyperparameters (deterministic heuristic)


class TTPInstance:
    """TTP instance loader (shared by all algorithms)."""

    def __init__(self, filename):
        self.name   = os.path.basename(filename)
        self.nodes  = []
        self.items  = []
        self._load(filename)
        self._precompute_dists()
        self._precompute_item_data()

    def _load(self, filename):
        with open(filename, "r") as f:
            lines = f.readlines()
        section = ""
        for line in lines:
            l = line.strip()
            if not l:
                continue
            if   l.startswith("DIMENSION"):    self.dimension    = int(l.split(":")[1])
            elif l.startswith("CAPACITY"):     self.capacity     = int(l.split(":")[1])
            elif l.startswith("MIN SPEED"):    self.min_speed    = float(l.split(":")[1])
            elif l.startswith("MAX SPEED"):    self.max_speed    = float(l.split(":")[1])
            elif l.startswith("RENTING RATIO"):self.renting_ratio= float(l.split(":")[1])
            elif l.startswith("NODE_COORD_SECTION"): section = "NODES"
            elif l.startswith("ITEMS SECTION"):      section = "ITEMS"
            elif section == "NODES":
                p = l.replace("\t", " ").split()
                self.nodes.append((float(p[1]), float(p[2])))
            elif section == "ITEMS":
                p = l.replace("\t", " ").split()
                self.items.append({"id":int(p[0]),"p":float(p[1]),"w":float(p[2]),"n":int(p[3])})

    def _precompute_dists(self):
        coords = np.array(self.nodes)
        n = self.dimension
        self.dists = np.zeros((n + 1, n + 1))
        for i in range(n):
            for j in range(i + 1, n):
                d = math.ceil(np.sqrt(np.sum((coords[i] - coords[j]) ** 2)))
                self.dists[i+1][j+1] = self.dists[j+1][i+1] = d

    def _precompute_item_data(self):
        self.n_items       = len(self.items)
        self.item_profits  = np.array([i["p"] for i in self.items])
        self.item_weights  = np.array([i["w"] for i in self.items])
        self.item_nodes    = np.array([i["n"] for i in self.items])
        self.item_ratios   = self.item_profits / np.maximum(self.item_weights, 1e-10)


# ─────────────────────────────────────────────────────────────────────────────
# Shared TTP physics evaluator (used by ALL algorithms)
# ─────────────────────────────────────────────────────────────────────────────

def ttp_fitness(inst, tour, selected_items):
    """
    Compute TTP fitness given a tour (list of city indices 1..n)
    and selected_items (list/array of item indices 0..n_items-1).

    Returns (fitness, profit, time_cost, total_weight).
    Physics: velocity changes dynamically as weight accumulates city by city.
    """
    if len(selected_items) > 0:
        profit       = inst.item_profits[selected_items].sum()
        total_weight = inst.item_weights[selected_items].sum()
    else:
        profit       = 0.0
        total_weight = 0.0

    node_loads = np.zeros(inst.dimension + 1)
    for idx in selected_items:
        node_loads[inst.item_nodes[idx]] += inst.item_weights[idx]

    full_tour  = [0] + list(tour) + [0]
    time_cost  = 0.0
    curr_load  = 0.0
    vmax       = inst.max_speed
    vmin       = inst.min_speed
    spd_const  = (vmax - vmin) / inst.capacity

    for i in range(len(full_tour) - 1):
        u, v       = full_tour[i], full_tour[i + 1]
        curr_load += node_loads[u]                          # pick up at u
        speed      = max(vmin, vmax - curr_load * spd_const)
        time_cost += inst.dists[u][v] / speed

    fitness = profit - inst.renting_ratio * time_cost
    return fitness, profit, time_cost, total_weight


def greedy_packing(inst, tour):
    """
    Simple greedy packing: rank items by profit/weight ratio,
    fill knapsack greedily respecting capacity.
    Returns array of selected item indices.
    """
    order    = np.argsort(-inst.item_ratios)
    selected = []
    weight   = 0.0
    for idx in order:
        if weight + inst.item_weights[idx] <= inst.capacity:
            selected.append(idx)
            weight += inst.item_weights[idx]
    return np.array(selected, dtype=int)


def nearest_neighbor_tour(inst, start=1):
    """Nearest-neighbour tour construction from `start` city."""
    unvisited = set(range(1, inst.dimension + 1))
    cur       = start
    tour      = [start]
    unvisited.remove(start)
    while unvisited:
        nxt = min(unvisited, key=lambda x: inst.dists[cur][x])
        tour.append(nxt)
        unvisited.remove(nxt)
        cur = nxt
    return np.array(tour, dtype=int)


def two_opt(tour, dists, max_iter=100):
    """2-opt local search."""
    n         = len(tour)
    improved  = True
    iteration = 0
    while improved and iteration < max_iter:
        improved  = False
        iteration += 1
        for i in range(n - 1):
            for j in range(i + 2, n):
                prev_i  = 0 if i == 0 else tour[i - 1]
                curr_i  = tour[i]
                curr_j  = tour[j]
                next_j  = 0 if j == n - 1 else tour[j + 1]
                if dists[prev_i][curr_i] + dists[curr_j][next_j] > \
                   dists[prev_i][curr_j] + dists[curr_i][next_j]:
                    tour[i:j + 1] = tour[i:j + 1][::-1]
                    improved = True
                    break
            if improved:
                break
    return tour


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — S5  (Faulkner et al., CEC 2015)
# ═══════════════════════════════════════════════════════════════════════════════
"""
S5 — "Simple but effective heuristic":
  Step 1: Solve TSP with nearest-neighbour + 2-opt.
  Step 2: Pack items greedily using a score that considers
          remaining distance from each city to depot and weight.
          Score_i = profit_i / (weight_i * remaining_dist[city_i])
  Step 3: Return tour + selected items.

Reference:
  Faulkner, H., Polyakovskiy, S., Schultz, T., & Wagner, M. (2015).
  The traveling thief problem: The first step in the transition from
  theoretical problems to realistic problems.
  IEEE CEC 2015.
"""

def run_s5(inst, max_iterations=None):
    """
    Returns: (history, best_fitness, elapsed_seconds)
    history = list of length 1 (S5 is deterministic, single-pass).
    """
    t0 = time.time()

    # ── Step 1: TSP via NN + 2-opt ──────────────────────────────────────────
    tour = nearest_neighbor_tour(inst, start=1)
    tour = two_opt(tour, inst.dists, max_iter=200)

    # ── Step 2: Compute remaining distance for each city ────────────────────
    full       = [0] + list(tour) + [0]
    remaining  = np.zeros(inst.dimension + 1)
    dist_left  = 0.0
    for i in reversed(range(len(full) - 1)):
        u, v        = full[i], full[i + 1]
        dist_left  += inst.dists[u][v]
        remaining[u] = dist_left

    # ── Step 3: Score items ─────────────────────────────────────────────────
    # S5 score: profit / (weight * remaining_dist)   [higher = better]
    # Items at the last city have remaining ≈ 0 → avoid divide-by-zero
    eps    = 1e-9
    scores = inst.item_profits / (inst.item_weights * np.maximum(remaining[inst.item_nodes], eps))
    order  = np.argsort(-scores)

    selected = []
    weight   = 0.0
    for idx in order:
        if weight + inst.item_weights[idx] <= inst.capacity:
            selected.append(idx)
            weight += inst.item_weights[idx]

    selected = np.array(selected, dtype=int)

    # ── Evaluate ─────────────────────────────────────────────────────────────
    fitness, profit, time_cost, total_w = ttp_fitness(inst, tour, selected)

    elapsed = time.time() - t0
    return [fitness], fitness, elapsed, tour, selected


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — MEA  (Polyakovskiy et al., CEC 2014)
# ═══════════════════════════════════════════════════════════════════════════════
"""
MEA — Memetic Evolutionary Algorithm:
  Population of (tour, packing) pairs.
  Selection:    binary tournament.
  Crossover:    OX (tour) + uniform (packing).
  Mutation:     swap (tour) + bit-flip (packing).
  Local search: 2-opt (tour) + greedy item-swap (packing).

Reference:
  Polyakovskiy, S., Bonyadi, M. R., Wagner, M., Michalewicz, Z., &
  Neumann, F. (2014). A comprehensive benchmark set and heuristics for
  the traveling thief problem. IEEE CEC 2014.
"""

class MEAIndividual:
    __slots__ = ("tour", "packing", "fitness", "profit", "weight", "time_cost")

    def __init__(self):
        self.tour      = None
        self.packing   = None   # binary array, length = n_items
        self.fitness   = -np.inf
        self.profit    = 0.0
        self.weight    = 0.0
        self.time_cost = 0.0

    def evaluate(self, inst):
        sel = np.where(self.packing == 1)[0]
        self.fitness, self.profit, self.time_cost, self.weight = \
            ttp_fitness(inst, self.tour, sel)

    def copy(self):
        c           = MEAIndividual()
        c.tour      = self.tour.copy()
        c.packing   = self.packing.copy()
        c.fitness   = self.fitness
        c.profit    = self.profit
        c.weight    = self.weight
        c.time_cost = self.time_cost
        return c


def _mea_random_packing(inst):
    """Random feasible packing: shuffle & greedy fill."""
    order    = np.random.permutation(inst.n_items)
    packing  = np.zeros(inst.n_items, dtype=int)
    weight   = 0.0
    for idx in order:
        if weight + inst.item_weights[idx] <= inst.capacity:
            packing[idx] = 1
            weight       += inst.item_weights[idx]
    return packing


def _mea_local_search_packing(inst, packing):
    """
    Greedy item-swap: try replacing each selected item with a better unselected one.
    Repeat until no improvement.
    """
    packing  = packing.copy()
    weight   = inst.item_weights[packing == 1].sum()
    improved = True

    while improved:
        improved = False
        selected   = np.where(packing == 1)[0]
        unselected = np.where(packing == 0)[0]
        if len(selected) == 0 or len(unselected) == 0:
            break
        # Compute marginal fitness change for swaps
        for out_idx in selected:
            for in_idx in unselected:
                new_weight = weight - inst.item_weights[out_idx] + inst.item_weights[in_idx]
                if new_weight > inst.capacity:
                    continue
                gain = inst.item_ratios[in_idx] - inst.item_ratios[out_idx]
                if gain > 0:
                    packing[out_idx] = 0
                    packing[in_idx]  = 1
                    weight           = new_weight
                    improved         = True
                    break
            if improved:
                break
    return packing


def _mea_ox_crossover(p1_tour, p2_tour):
    n    = len(p1_tour)
    a, b = sorted(np.random.choice(n, 2, replace=False))
    child = np.full(n, -1, dtype=int)
    child[a:b] = p1_tour[a:b]
    fill = [c for c in p2_tour if c not in child]
    idx = 0
    for i in range(n):
        if child[i] == -1:
            child[i] = fill[idx]
            idx      += 1
    return child


def _mea_tournament(pop, k=3):
    cands = random.sample(pop, min(k, len(pop)))
    return max(cands, key=lambda x: x.fitness)


def run_mea(inst, max_iterations=5000):
    """
    Returns: (history, best_fitness, elapsed)
    history[i] = best fitness after iteration i.
    """
    t0      = time.time()
    max_t   = Config.MAX_TIME_MINUTES * 60
    pop_sz  = Config.MEA_POP_SIZE
    mut_r   = Config.MEA_MUTATION_RATE
    k_tourn = Config.MEA_TOURNAMENT_K

    # ── Initialise population ────────────────────────────────────────────────
    pop = []
    for _ in range(pop_sz):
        ind         = MEAIndividual()
        start       = np.random.randint(1, inst.dimension + 1)
        ind.tour    = nearest_neighbor_tour(inst, start)
        ind.tour    = two_opt(ind.tour, inst.dists, max_iter=50)
        ind.packing = _mea_random_packing(inst)
        ind.packing = _mea_local_search_packing(inst, ind.packing)
        ind.evaluate(inst)
        pop.append(ind)

    best     = max(pop, key=lambda x: x.fitness).copy()
    history  = [best.fitness]
    stagnate = 0

    for iteration in range(1, max_iterations + 1):
        if time.time() - t0 > max_t:
            break

        # ── Selection ────────────────────────────────────────────────────────
        p1 = _mea_tournament(pop, k_tourn)
        p2 = _mea_tournament(pop, k_tourn)

        # ── Crossover ────────────────────────────────────────────────────────
        child         = MEAIndividual()
        child.tour    = _mea_ox_crossover(p1.tour, p2.tour)
        # Uniform crossover on packing
        mask          = np.random.rand(inst.n_items) < 0.5
        child.packing = np.where(mask, p1.packing, p2.packing)
        # Repair packing to feasibility
        weight = inst.item_weights[child.packing == 1].sum()
        if weight > inst.capacity:
            selected = np.where(child.packing == 1)[0]
            np.random.shuffle(selected)
            for idx in selected:
                if weight <= inst.capacity:
                    break
                child.packing[idx] = 0
                weight            -= inst.item_weights[idx]

        # ── Mutation ─────────────────────────────────────────────────────────
        # Tour: random swap
        if np.random.rand() < mut_r:
            i, j = np.random.choice(len(child.tour), 2, replace=False)
            child.tour[i], child.tour[j] = child.tour[j], child.tour[i]
        # Packing: bit-flip (single item toggle, maintain feasibility)
        if np.random.rand() < mut_r:
            idx = np.random.randint(inst.n_items)
            if child.packing[idx] == 1:
                child.packing[idx] = 0
            else:
                w_add = inst.item_weights[inst.n_items - 1 - idx]
                cur_w = inst.item_weights[child.packing == 1].sum()
                if cur_w + inst.item_weights[idx] <= inst.capacity:
                    child.packing[idx] = 1

        # ── Local search ─────────────────────────────────────────────────────
        child.tour    = two_opt(child.tour, inst.dists, max_iter=20)
        child.packing = _mea_local_search_packing(inst, child.packing)
        child.evaluate(inst)

        # ── Replacement: replace worst if child is better ────────────────────
        worst_idx = min(range(len(pop)), key=lambda i: pop[i].fitness)
        if child.fitness > pop[worst_idx].fitness:
            pop[worst_idx] = child

        # ── Track best ───────────────────────────────────────────────────────
        cur_best = max(pop, key=lambda x: x.fitness)
        if cur_best.fitness > best.fitness:
            best     = cur_best.copy()
            stagnate = 0
        else:
            stagnate += 1

        history.append(best.fitness)

        if stagnate >= Config.STAGNATION_LIMIT:
            break

    elapsed = time.time() - t0
    return history, best.fitness, elapsed, best.tour, np.where(best.packing == 1)[0]


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 4 — CS2SA  (El Yafrani & Ahiod, GECCO 2016)
# ═══════════════════════════════════════════════════════════════════════════════
"""
CS2SA — Cooperative Search with Simulated Annealing:
  Two cooperative SA chains:
    Chain 1 (tour SA):    neighbourhood = 2-opt move (single swap chosen randomly)
    Chain 2 (packing SA): neighbourhood = item bit-flip (toggle one item)
  Chains run alternately. Temperature decays geometrically.
  Accepting criterion: standard Metropolis.

Reference:
  El Yafrani, M., & Ahiod, B. (2016).
  Population-based vs. single-solution heuristics for the Travelling Thief Problem.
  GECCO Companion 2016.
"""

def _cs2sa_tour_neighbour(tour):
    """Random 2-opt move (reverse a random segment)."""
    n    = len(tour)
    i, j = sorted(np.random.choice(n, 2, replace=False))
    new  = tour.copy()
    new[i:j + 1] = new[i:j + 1][::-1]
    return new


def _cs2sa_pack_neighbour(inst, packing):
    """Toggle one random item (repair if capacity violated)."""
    new = packing.copy()
    idx = np.random.randint(inst.n_items)
    if new[idx] == 1:
        new[idx] = 0
    else:
        cur_w = inst.item_weights[new == 1].sum()
        if cur_w + inst.item_weights[idx] <= inst.capacity:
            new[idx] = 1
        # else: skip toggle (stay feasible)
    return new


def run_cs2sa(inst, max_iterations=5000):
    """
    Returns: (history, best_fitness, elapsed)
    """
    t0    = time.time()
    max_t = Config.MAX_TIME_MINUTES * 60

    T       = Config.CS2SA_T_INIT
    T_min   = Config.CS2SA_T_MIN
    alpha   = Config.CS2SA_ALPHA
    steps_T = Config.CS2SA_STEPS_PER_T

    # ── Initialise ───────────────────────────────────────────────────────────
    tour    = nearest_neighbor_tour(inst, start=1)
    tour    = two_opt(tour, inst.dists, max_iter=100)
    packing = _mea_random_packing(inst)
    packing = _mea_local_search_packing(inst, packing)

    sel          = np.where(packing == 1)[0]
    cur_fit, _, _, _ = ttp_fitness(inst, tour, sel)
    best_fit     = cur_fit
    best_tour    = tour.copy()
    best_packing = packing.copy()
    history      = [best_fit]
    iteration    = 0

    while T > T_min and iteration < max_iterations:
        if time.time() - t0 > max_t:
            break

        for _ in range(steps_T):
            iteration += 1

            # ── Chain 1: tour move ───────────────────────────────────────────
            new_tour        = _cs2sa_tour_neighbour(tour)
            sel_cur         = np.where(packing == 1)[0]
            new_fit, _, _, _ = ttp_fitness(inst, new_tour, sel_cur)
            delta           = new_fit - cur_fit
            if delta > 0 or np.random.rand() < np.exp(delta / T):
                tour    = new_tour
                cur_fit = new_fit

            # ── Chain 2: packing move ────────────────────────────────────────
            new_packing      = _cs2sa_pack_neighbour(inst, packing)
            sel_new          = np.where(new_packing == 1)[0]
            new_fit2, _, _, _ = ttp_fitness(inst, tour, sel_new)
            delta2           = new_fit2 - cur_fit
            if delta2 > 0 or np.random.rand() < np.exp(delta2 / T):
                packing = new_packing
                cur_fit = new_fit2

            # ── Track best ───────────────────────────────────────────────────
            if cur_fit > best_fit:
                best_fit     = cur_fit
                best_tour    = tour.copy()
                best_packing = packing.copy()

            history.append(best_fit)

            if iteration >= max_iterations:
                break

        T *= alpha

    elapsed = time.time() - t0
    return history, best_fit, elapsed, best_tour, np.where(best_packing == 1)[0]


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 5 — HGSADC-BRKGA  (your algorithm — unchanged logic)
# ═══════════════════════════════════════════════════════════════════════════════

class Individual:
    def __init__(self, n_cities, n_items):
        self.tour           = None
        self.pack_keys      = None
        self.selected_items = None
        self.fitness        = -float("inf")
        self.weight         = 0
        self.profit         = 0
        self.time_cost      = 0
        self.is_feasible    = False

    def copy(self):
        ind                 = Individual(0, 0)
        ind.tour            = self.tour.copy()            if self.tour            is not None else None
        ind.pack_keys       = self.pack_keys.copy()       if self.pack_keys       is not None else None
        ind.selected_items  = self.selected_items.copy()  if self.selected_items  is not None else None
        ind.fitness         = self.fitness
        ind.weight          = self.weight
        ind.profit          = self.profit
        ind.time_cost       = self.time_cost
        ind.is_feasible     = self.is_feasible
        return ind


class BiasVector:
    def __init__(self, instance):
        self.inst   = instance
        self.n_items = instance.n_items
        self._initialize()

    def _initialize(self):
        max_p     = self.inst.item_profits.max()
        max_w     = self.inst.item_weights.max()
        max_ratio = self.inst.item_ratios.max()
        norm_p    = self.inst.item_profits / max_p
        norm_w    = self.inst.item_weights / max_w
        norm_r    = self.inst.item_ratios  / max_ratio
        raw       = 0.4 * norm_p + 0.4 * norm_r + 0.2 * (1 - norm_w)
        self.bias = 0.2 + 0.6 * (raw / raw.max())

    def update_from_elite(self, elite_solutions, lr):
        if not elite_solutions:
            return
        contrib = np.zeros(self.n_items)
        counts  = np.zeros(self.n_items)
        for ind in elite_solutions:
            if ind.selected_items is not None and len(ind.selected_items) > 0:
                cpi = ind.fitness / max(len(ind.selected_items), 1)
                for idx in ind.selected_items:
                    contrib[idx] += cpi
                    counts[idx]  += 1
        avg = np.where(counts > 0, contrib / np.maximum(counts, 1), 0)
        if avg.max() > 0:
            norm = avg / avg.max()
        else:
            norm = np.ones(self.n_items) * 0.5
        target    = 0.2 + 0.6 * norm
        self.bias = (1 - lr) * self.bias + lr * target
        self.bias = np.clip(self.bias, 0.1, 0.9)


class PackingDecoder:
    def __init__(self, instance, bias_vector):
        self.inst = instance
        self.bias = bias_vector

    def decode(self, pack_keys, individual_tour):
        n              = len(individual_tour)
        pos_map        = {city: i / (n - 1) for i, city in enumerate(individual_tour)}
        item_positions = np.array([pos_map[self.inst.item_nodes[i]] for i in range(self.inst.n_items)])
        # position_factor: favour early-tour items (they still generate profit even
        # though they increase carry cost — the evaluator accounts for that)
        position_factor = 1.0 + 0.15 * (item_positions - 0.5)
        biased_values  = pack_keys * self.bias.bias * position_factor
        order          = np.argsort(-biased_values)
        selected       = []
        weight         = 0.0
        for idx in order:
            if weight + self.inst.item_weights[idx] <= self.inst.capacity:
                selected.append(idx)
                weight += self.inst.item_weights[idx]
        return np.array(selected, dtype=int), weight


class HGSEvaluator:
    def __init__(self, instance, decoder, penalty_q):
        self.inst      = instance
        self.decoder   = decoder
        self.penalty_q = penalty_q

    def evaluate(self, individual):
        individual.selected_items, cur_w = self.decoder.decode(
            individual.pack_keys, individual.tour)
        profit = self.inst.item_profits[individual.selected_items].sum() \
                 if len(individual.selected_items) > 0 else 0.0

        full_tour  = [0] + list(individual.tour) + [0]
        node_loads = np.zeros(self.inst.dimension + 1)
        for idx in individual.selected_items:
            node_loads[self.inst.item_nodes[idx]] += self.inst.item_weights[idx]

        time_cost  = 0.0
        curr_load  = 0.0
        vmax       = self.inst.max_speed
        vmin       = self.inst.min_speed
        spd_const  = (vmax - vmin) / self.inst.capacity

        for i in range(len(full_tour) - 1):
            u, v       = full_tour[i], full_tour[i + 1]
            curr_load += node_loads[u]                      # FIX: no min() clamp
            speed      = max(vmin, vmax - curr_load * spd_const)
            time_cost += self.inst.dists[u][v] / speed

        excess  = max(0.0, cur_w - self.inst.capacity)
        fitness = profit - time_cost * self.inst.renting_ratio - self.penalty_q * excess

        individual.profit      = profit
        individual.weight      = cur_w
        individual.time_cost   = time_cost
        individual.fitness     = fitness
        individual.is_feasible = (excess == 0)
        return fitness


class HGSADC_BRKGA_TTP:
    def __init__(self, instance):
        self.inst     = instance
        self.n_cities = instance.dimension
        self.n_items  = instance.n_items
        self.mu       = Config.MU
        self.lambda_  = int(self.mu * Config.LAMBDA_RATIO)

        self.feasible_pop   = []
        self.infeasible_pop = []

        self.bias_vector  = BiasVector(instance)
        self.decoder      = PackingDecoder(instance, self.bias_vector)
        self.penalty_q    = Config.INITIAL_PENALTY_Q
        self.evaluator    = HGSEvaluator(instance, self.decoder, self.penalty_q)

        self.best_solution = None
        self.best_fitness  = -float("inf")
        self.history       = []
        self.stagnation    = 0
        self.feas_count    = 0
        self.total_count   = 0

    # ── helpers ───────────────────────────────────────────────────────────────
    def _nn_from(self, start):
        unvisited = set(range(1, self.n_cities + 1))
        cur       = start
        tour      = [start]
        unvisited.remove(start)
        while unvisited:
            nxt = min(unvisited, key=lambda x: self.inst.dists[cur][x])
            tour.append(nxt);  unvisited.remove(nxt);  cur = nxt
        return np.array(tour, dtype=int)

    def _create_random(self):
        ind          = Individual(self.n_cities, self.n_items)
        ind.tour     = self._nn_from(np.random.randint(1, self.n_cities + 1))
        ind.pack_keys = np.random.rand(self.n_items)
        self.evaluator.evaluate(ind)
        return ind

    def _educate(self, ind):
        ind.tour  = two_opt(ind.tour, self.inst.dists, max_iter=Config.TWO_OPT_ITERATIONS)
        self.evaluator.evaluate(ind)
        best_keys = ind.pack_keys.copy()
        best_fit  = ind.fitness
        for _ in range(10):
            test = np.clip(best_keys + np.random.randn(self.n_items) * 0.05, 0, 1)
            ind.pack_keys = test
            self.evaluator.evaluate(ind)
            if ind.fitness > best_fit:
                best_keys = test
                best_fit  = ind.fitness
        ind.pack_keys = best_keys
        self.evaluator.evaluate(ind)

    def _repair(self, ind):
        old = self.evaluator.penalty_q
        for mult in [10, 100]:
            if ind.is_feasible:
                break
            self.evaluator.penalty_q = old * mult
            self._educate(ind)
        self.evaluator.penalty_q = old
        self.evaluator.evaluate(ind)

    def _tournament(self, pop):
        if len(pop) < 2:
            return pop[0] if pop else None
        a, b = np.random.choice(len(pop), 2, replace=False)
        return pop[a] if pop[a].fitness > pop[b].fitness else pop[b]

    def _crossover(self, p1, p2):
        child      = Individual(self.n_cities, self.n_items)
        child.tour = _mea_ox_crossover(p1.tour, p2.tour)
        elite      = p1 if p1.fitness > p2.fitness else p2
        other      = p2 if p1.fitness > p2.fitness else p1
        child.pack_keys = np.where(
            np.random.rand(self.n_items) < Config.ELITE_INHERIT_PROB,
            elite.pack_keys, other.pack_keys)
        if np.random.rand() < Config.MUTANT_PROB:
            n_mut = max(1, int(self.n_items * 0.1))
            idx   = np.random.choice(self.n_items, n_mut, replace=False)
            child.pack_keys[idx] = np.random.rand(n_mut)
        self.evaluator.evaluate(child)
        return child

    def _survivor(self, pop):
        while len(pop) > self.mu:
            for i in range(len(pop)):
                removed = False
                for j in range(i + 1, len(pop)):
                    if abs(pop[i].fitness - pop[j].fitness) < 1e-6:
                        pop.pop(j);  removed = True;  break
                if removed:
                    break
            else:
                pop.pop(min(range(len(pop)), key=lambda i: pop[i].fitness))

    def _update_best(self):
        if not self.feasible_pop:
            return
        best = max(self.feasible_pop, key=lambda x: x.fitness)
        if best.fitness > self.best_fitness:
            self.best_fitness  = best.fitness
            self.best_solution = best.copy()
            self.stagnation    = 0
        else:
            self.stagnation   += 1

    def _adjust_penalty(self):
        if self.total_count == 0:
            return
        r = self.feas_count / self.total_count
        if r < Config.TARGET_FEASIBLE_RATIO - 0.01:
            self.penalty_q *= 1.2
        elif r > Config.TARGET_FEASIBLE_RATIO + 0.01:
            self.penalty_q *= 0.7
        self.evaluator.penalty_q = self.penalty_q
        self.feas_count = self.total_count = 0

    def _update_bias(self):
        if len(self.feasible_pop) < 3:
            return
        elite = sorted(self.feasible_pop, key=lambda x: x.fitness, reverse=True)[:5]
        self.bias_vector.update_from_elite(elite, Config.BIAS_LEARNING_RATE)

    def _diversify(self):
        keep = self.mu // 3
        self.feasible_pop   = sorted(self.feasible_pop,   key=lambda x: x.fitness, reverse=True)[:keep]
        self.infeasible_pop = sorted(self.infeasible_pop, key=lambda x: x.fitness, reverse=True)[:keep]
        for _ in range(4 * self.mu):
            ind = self._create_random()
            self._educate(ind)
            target = self.feasible_pop if ind.is_feasible else self.infeasible_pop
            target.append(ind)
            if len(self.feasible_pop)   >= self.mu + self.lambda_: self._survivor(self.feasible_pop)
            if len(self.infeasible_pop) >= self.mu + self.lambda_: self._survivor(self.infeasible_pop)
        self.stagnation = 0

    # ── main loop ─────────────────────────────────────────────────────────────
    def evolve(self, max_iterations=5000):
        t0    = time.time()
        max_t = Config.MAX_TIME_MINUTES * 60

        # Init population
        for _ in range(4 * self.mu):
            ind = self._create_random()
            self._educate(ind)
            if not ind.is_feasible and np.random.rand() < 0.05:
                self._repair(ind)
            target = self.feasible_pop if ind.is_feasible else self.infeasible_pop
            target.append(ind)
            if len(self.feasible_pop)   >= self.mu + self.lambda_: self._survivor(self.feasible_pop)
            if len(self.infeasible_pop) >= self.mu + self.lambda_: self._survivor(self.infeasible_pop)
        self._update_best()

        for iteration in range(max_iterations):
            if time.time() - t0 > max_t:
                break
            if self.stagnation >= Config.STAGNATION_LIMIT:
                break

            all_pop = self.feasible_pop + self.infeasible_pop
            p1 = self._tournament(all_pop)
            p2 = self._tournament(all_pop)
            if p1 is None or p2 is None:
                continue

            child = self._crossover(p1, p2)
            if np.random.rand() < Config.EDUCATION_PROB:
                self._educate(child)

            if child.is_feasible:
                self.feas_count += 1
            self.total_count += 1

            if not child.is_feasible and np.random.rand() < Config.REPAIR_PROB:
                self._repair(child)

            target = self.feasible_pop if child.is_feasible else self.infeasible_pop
            target.append(child)
            if len(self.feasible_pop)   >= self.mu + self.lambda_: self._survivor(self.feasible_pop)
            if len(self.infeasible_pop) >= self.mu + self.lambda_: self._survivor(self.infeasible_pop)

            self._update_best()
            self.history.append(self.best_fitness)

            if iteration > 0 and iteration % Config.PENALTY_ADJUST_INTERVAL == 0:
                self._adjust_penalty()
            if iteration > 0 and iteration % Config.BIAS_UPDATE_INTERVAL == 0:
                self._update_bias()
            if self.stagnation >= Config.DIVERSIFICATION_INTERVAL:
                self._diversify()

        elapsed = time.time() - t0
        return self.history, self.best_fitness, elapsed


def run_hgsadc(inst, max_iterations=5000):
    solver = HGSADC_BRKGA_TTP(inst)
    history, best_score, elapsed = solver.evolve(max_iterations=max_iterations)
    best = solver.best_solution
    if best is not None:
        return history, best_score, elapsed, best.tour, best.selected_items
    return history, best_score, elapsed, None, np.array([])


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 6 — UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

_BKS_DF = None

def get_bks(filename, csv_path):
    global _BKS_DF
    if csv_path is None:
        return None
    if _BKS_DF is None:
        _BKS_DF = pd.read_csv(csv_path)
        _BKS_DF["instance_clean"] = _BKS_DF["instance"].str.replace(".ttp", "", regex=False)
    fname = os.path.basename(filename).replace(".txt", "").replace(".ttp", "")
    row   = _BKS_DF[_BKS_DF["instance_clean"] == fname]
    return float(row["maxhere"].iloc[0]) if not row.empty else None


def get_instance_files(root, ext=".ttp"):
    files = []
    for r, _, fs in os.walk(root):
        for f in fs:
            if f.endswith(ext):
                files.append(os.path.join(r, f))
    return sorted(files)


def init_csv(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(out_dir, f"comparison_{ts}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["instance", "algorithm", "objective",
                    "bks", "gap_percent", "runtime_sec",
                    "profit", "weight", "capacity", "n_items_selected"])
    return path




def append_csv(path, inst_name, algo, score, bks, elapsed, profit, weight, capacity, n_items):
    gap = f"{(bks - score) / bks * 100:.4f}" if bks else "NA"
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        w.writerow([inst_name, algo, f"{score:.4f}", f"{bks:.4f}" if bks else "NA",
                    gap, f"{elapsed:.2f}", f"{profit:.4f}",
                    f"{weight:.2f}", capacity, n_items])


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 7 — RESEARCH-GRADE PLOTS
# ═══════════════════════════════════════════════════════════════════════════════

plt.rcParams.update({
    "font.family":      "DejaVu Serif",
    "font.size":        11,
    "axes.titlesize":   12,
    "axes.labelsize":   11,
    "legend.fontsize":  10,
    "xtick.labelsize":  9,
    "ytick.labelsize":  9,
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "figure.dpi":       150,
    "savefig.dpi":      300,
    "savefig.bbox":     "tight",
})


def plot_convergence(all_histories, inst_name, bks, plot_dir):
    """Per-instance convergence curves for all algorithms."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for algo in ALGO_ORDER:
        hist = all_histories.get(algo)
        if hist is None:
            continue
        xs = np.linspace(0, 100, len(hist))   # normalise x to % of iterations
        ax.plot(xs, hist,
                color=ALGO_COLORS[algo],
                label=algo,
                lw=1.8,
                marker=ALGO_MARKERS[algo],
                markevery=max(1, len(hist)//10),
                markersize=5)
    if bks:
        ax.axhline(bks, color="black", ls="--", lw=1.2, label="BKS", alpha=0.7)
    ax.set_title(f"Convergence — {inst_name}", fontweight="bold")
    ax.set_xlabel("Iterations (% of total)")
    ax.set_ylabel("Objective Value")
    ax.legend(framealpha=0.9)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    fig.tight_layout()
    fname = os.path.join(plot_dir, f"convergence_{inst_name}.pdf")
    fig.savefig(fname)
    plt.close(fig)
    return fname


def plot_bar_comparison(results_df, plot_dir):
    """
    Grouped bar chart: objective value per algorithm per instance.
    """
    instances = results_df["instance"].unique()
    n_inst    = len(instances)
    n_algo    = len(ALGO_ORDER)
    width     = 0.18
    x         = np.arange(n_inst)

    fig, ax = plt.subplots(figsize=(max(8, n_inst * 1.6), 5))
    for k, algo in enumerate(ALGO_ORDER):
        vals = []
        for inst in instances:
            row = results_df[(results_df["instance"] == inst) & (results_df["algorithm"] == algo)]
            vals.append(float(row["objective"].iloc[0]) if not row.empty else 0)
        offset = (k - n_algo / 2 + 0.5) * width
        bars   = ax.bar(x + offset, vals, width,
                        label=algo,
                        color=ALGO_COLORS[algo],
                        edgecolor="white",
                        linewidth=0.6)

    # BKS line per instance
    for i, inst in enumerate(instances):
        row = results_df[results_df["instance"] == inst]
        bks_vals = row["bks"].dropna()
        if not bks_vals.empty:
            bks = float(bks_vals.iloc[0])
            if bks > 0:
                ax.plot([i - n_algo * width / 2 - 0.05,
                         i + n_algo * width / 2 + 0.05],
                        [bks, bks], color="black", lw=1.5, ls="--")

    short = [s[:20] + "…" if len(s) > 20 else s for s in instances]
    ax.set_xticks(x)
    ax.set_xticklabels(short, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Objective Value")
    ax.set_title("Algorithm Comparison — Objective Value per Instance",
                 fontweight="bold")
    ax.legend(framealpha=0.9)
    ax.yaxis.set_major_locator(MaxNLocator(6))
    fig.tight_layout()
    p = os.path.join(plot_dir, "bar_comparison.pdf")
    fig.savefig(p)
    plt.close(fig)
    return p


def plot_gap_heatmap(results_df, plot_dir):
    """
    Heatmap of gap-to-BKS (%) for each (instance × algorithm) cell.
    Only drawn when BKS is available.
    """
    sub = results_df[results_df["gap_percent"] != "NA"].copy()
    if sub.empty:
        return None
    sub["gap_percent"] = sub["gap_percent"].astype(float)

    pivot = sub.pivot_table(index="instance", columns="algorithm",
                            values="gap_percent", aggfunc="first")
    pivot = pivot.reindex(columns=[a for a in ALGO_ORDER if a in pivot.columns])

    short_idx = [s[:22] + "…" if len(s) > 22 else s for s in pivot.index]

    fig, ax = plt.subplots(figsize=(max(5, len(pivot.columns) * 1.5),
                                    max(3, len(pivot) * 0.55 + 1)))
    data    = pivot.values.astype(float)
    im      = ax.imshow(data, cmap="RdYlGn_r", aspect="auto")

    # Annotate cells
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.2f}%",
                        ha="center", va="center",
                        fontsize=8,
                        color="white" if val > data.max() * 0.6 else "black")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, fontweight="bold")
    ax.set_yticks(range(len(pivot)))
    ax.set_yticklabels(short_idx, fontsize=8)
    ax.set_title("Gap to BKS (%) — lower is better", fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04, label="Gap (%)")
    fig.tight_layout()
    p = os.path.join(plot_dir, "gap_heatmap.pdf")
    fig.savefig(p)
    plt.close(fig)
    return p


def plot_runtime_comparison(results_df, plot_dir):
    """Box / dot plot of runtimes per algorithm."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for k, algo in enumerate(ALGO_ORDER):
        times = results_df[results_df["algorithm"] == algo]["runtime_sec"].astype(float)
        if times.empty:
            continue
        ax.scatter([k] * len(times), times,
                   color=ALGO_COLORS[algo], s=60, zorder=3, label=algo)
        ax.plot([k - 0.2, k + 0.2], [times.mean(), times.mean()],
                color=ALGO_COLORS[algo], lw=2.5)

    ax.set_xticks(range(len(ALGO_ORDER)))
    ax.set_xticklabels(ALGO_ORDER)
    ax.set_ylabel("Runtime (seconds)")
    ax.set_title("Runtime per Algorithm", fontweight="bold")
    ax.legend(framealpha=0.9)
    fig.tight_layout()
    p = os.path.join(plot_dir, "runtime_comparison.pdf")
    fig.savefig(p)
    plt.close(fig)
    return p


def plot_objective_radar(results_df, plot_dir):
    """
    Normalised objective radar (spider) chart — one spoke per instance,
    one line per algorithm.  Values normalised by max across algorithms.
    """
    instances = list(results_df["instance"].unique())
    N         = len(instances)
    if N < 3:
        return None     # radar needs ≥3 axes

    angles  = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]   # close the polygon

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

    for algo in ALGO_ORDER:
        vals = []
        for inst in instances:
            row = results_df[(results_df["instance"] == inst) &
                             (results_df["algorithm"] == algo)]
            vals.append(float(row["objective"].iloc[0]) if not row.empty else 0.0)

        # normalise per instance across algorithms
        maxes = []
        for i, inst in enumerate(instances):
            all_v = results_df[results_df["instance"] == inst]["objective"].astype(float)
            maxes.append(all_v.max() if not all_v.empty and all_v.max() > 0 else 1.0)
        norm_vals = [v / m for v, m in zip(vals, maxes)]
        norm_vals += norm_vals[:1]

        ax.plot(angles, norm_vals,
                color=ALGO_COLORS[algo], lw=2,
                marker=ALGO_MARKERS[algo], markersize=5,
                label=algo)
        ax.fill(angles, norm_vals, color=ALGO_COLORS[algo], alpha=0.07)

    short_inst = [s[:14] + "…" if len(s) > 14 else s for s in instances]
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(short_inst, size=8)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["25%", "50%", "75%", "100%"], size=7)
    ax.set_title("Normalised Objective (Radar)", fontweight="bold", pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), framealpha=0.9)
    fig.tight_layout()
    p = os.path.join(plot_dir, "objective_radar.pdf")
    fig.savefig(p)
    plt.close(fig)
    return p


def plot_summary_table(results_df, plot_dir):
    """
    Publication-style summary table image (avg objective, avg gap, avg time).
    """
    rows = []
    for algo in ALGO_ORDER:
        sub = results_df[results_df["algorithm"] == algo]
        if sub.empty:
            continue
        obj  = sub["objective"].astype(float)
        rt   = sub["runtime_sec"].astype(float)
        gaps = sub[sub["gap_percent"] != "NA"]["gap_percent"].astype(float)
        rows.append([
            algo,
            f"{obj.mean():,.1f}",
            f"{obj.std():,.1f}",
            f"{gaps.mean():.3f}%" if not gaps.empty else "—",
            f"{rt.mean():.1f}s",
        ])

    cols = ["Algorithm", "Avg Objective", "Std Dev", "Avg Gap to BKS", "Avg Time"]
    fig, ax = plt.subplots(figsize=(9, max(2, len(rows) * 0.65 + 1)))
    ax.axis("off")
    tbl = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center")
    tbl.scale(1, 1.8)
    for (i, j), cell in tbl.get_celld().items():
        if i == 0:
            cell.set_facecolor("#1B2A4A")
            cell.set_text_props(color="white", weight="bold")
        elif i % 2 == 0:
            cell.set_facecolor("#F0F4FA")
        if j == 0 and i > 0:
            cell.set_text_props(color=ALGO_COLORS.get(rows[i - 1][0], "black"),
                                weight="bold")
    ax.set_title("Summary Statistics", fontweight="bold", pad=12, fontsize=13)
    fig.tight_layout()
    p = os.path.join(plot_dir, "summary_table.pdf")
    fig.savefig(p)
    plt.close(fig)
    return p


def generate_all_plots(results_df, all_instance_histories, bks_map, plot_dir):
    os.makedirs(plot_dir, exist_ok=True)
    generated = []

    # 1. Per-instance convergence
    for inst_name, histories in all_instance_histories.items():
        bks = bks_map.get(inst_name)
        p   = plot_convergence(histories, inst_name, bks, plot_dir)
        generated.append(p)

    # 2. Bar comparison
    generated.append(plot_bar_comparison(results_df, plot_dir))

    # 3. Gap heatmap
    p = plot_gap_heatmap(results_df, plot_dir)
    if p:
        generated.append(p)

    # 4. Runtime
    generated.append(plot_runtime_comparison(results_df, plot_dir))

    # 5. Radar
    p = plot_objective_radar(results_df, plot_dir)
    if p:
        generated.append(p)

    # 6. Summary table
    generated.append(plot_summary_table(results_df, plot_dir))

    return [g for g in generated if g]


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 8 — MAIN EXPERIMENT RUNNER
# ═══════════════════════════════════════════════════════════════════════════════

ALGO_RUNNERS = {
    "S5":           run_s5,
    "MEA":          run_mea,
    "CS2SA":        run_cs2sa,
    "HGSADC-BRKGA": run_hgsadc,
}


def validate_solution(inst, tour, selected_items):
    """Sanity-check a returned solution."""
    errors = []
    if tour is None or len(tour) != inst.dimension:
        errors.append("Tour length mismatch")
    elif set(tour) != set(range(1, inst.dimension + 1)):
        errors.append("Tour is not a valid permutation")
    w = inst.item_weights[selected_items].sum() if len(selected_items) > 0 else 0.0
    if w > inst.capacity + 1e-6:
        errors.append(f"Capacity violated: {w:.1f} > {inst.capacity}")
    return errors


def run_comparison(instance_root, bks_csv=None, output_dir="results",
                   max_iterations=5000, algorithms=None):
    """
    Run all (or selected) algorithms on all instances.

    Parameters
    ----------
    instance_root : str   — path to folder with .ttp files
    bks_csv       : str   — path to BKS CSV (optional)
    output_dir    : str   — output folder
    max_iterations: int   — budget per algorithm per instance
    algorithms    : list  — subset of ["S5","MEA","CS2SA","HGSADC-BRKGA"]
                            or None for all
    """
    if algorithms is None:
        algorithms = ALGO_ORDER

    os.makedirs(output_dir, exist_ok=True)
    plot_dir  = os.path.join(output_dir, "plots")
    csv_path  = init_csv(output_dir)
    filenames = get_instance_files(instance_root)

    print(f"\n{'='*72}")
    print("  TTP COMPARISON FRAMEWORK")
    print(f"  Algorithms  : {', '.join(algorithms)}")
    print(f"  Instances   : {len(filenames)}")
    print(f"  Max iter    : {max_iterations}")
    print(f"  Output      : {output_dir}")
    print(f"{'='*72}\n")

    all_rows               = []   # for DataFrame
    all_instance_histories = {}   # {inst_name: {algo: history}}
    bks_map                = {}   # {inst_name: bks_val}

    for fi, fpath in enumerate(filenames, 1):
        inst     = TTPInstance(fpath)
        bks_val  = get_bks(fpath, bks_csv)
        bks_map[inst.name] = bks_val
        all_instance_histories[inst.name] = {}

        print(f"[{fi}/{len(filenames)}] Instance: {inst.name}  "
              f"(n={inst.dimension}, m={inst.n_items}, C={inst.capacity})")
        if bks_val:
            print(f"    BKS = {bks_val:,.0f}")

        for algo in algorithms:
            runner = ALGO_RUNNERS[algo]
            print(f"    ▶ {algo:<16}", end="", flush=True)

            try:
                result = runner(inst, max_iterations=max_iterations)
                history, best_score, elapsed = result[0], result[1], result[2]
                tour, selected              = result[3], result[4]

                # Validate
                errs = validate_solution(inst, tour, selected) if tour is not None else ["No solution returned"]
                if errs:
                    print(f"  ⚠  VALIDATION: {'; '.join(errs)}")

                # Compute exact profit/weight from shared evaluator
                if tour is not None and len(selected) >= 0:
                    fit, profit, _, weight = ttp_fitness(inst, tour, selected)
                else:
                    fit, profit, weight = best_score, 0.0, 0.0

                n_sel = len(selected) if selected is not None else 0

                gap_str = f"{(bks_val - best_score) / bks_val * 100:.3f}%" if bks_val else "N/A"
                print(f"  obj={best_score:>12,.1f}  gap={gap_str:<10}  t={elapsed:.1f}s")

                all_instance_histories[inst.name][algo] = history

                append_csv(csv_path, inst.name, algo, best_score, bks_val,
                           elapsed, profit, weight, inst.capacity, n_sel)

                all_rows.append({
                    "instance":    inst.name,
                    "algorithm":   algo,
                    "objective":   best_score,
                    "bks":         bks_val if bks_val else np.nan,
                    "gap_percent": f"{(bks_val - best_score) / bks_val * 100:.4f}" if bks_val else "NA",
                    "runtime_sec": elapsed,
                    "profit":      profit,
                    "weight":      weight,
                    "n_items_selected": n_sel,
                })

            except Exception as e:
                import traceback
                print(f"  ✗ ERROR: {e}")
                traceback.print_exc()

        print()

    # ── Post-processing ───────────────────────────────────────────────────────
    results_df = pd.DataFrame(all_rows)

    print(f"{'='*72}")
    print("  GENERATING PLOTS …")
    plots = generate_all_plots(results_df, all_instance_histories, bks_map, plot_dir)
    for p in plots:
        print(f"    ✓  {p}")

    print(f"\n  CSV  → {csv_path}")
    print(f"  Plots→ {plot_dir}/")
    print(f"{'='*72}\n")

    return results_df, csv_path


# ═══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    # ── UPDATE THESE PATHS ────────────────────────────────────────────────────
    INSTANCE_ROOT  = r"E:\iit k\Projects\LLM heuristics GA\instances\CompTest"
    BKS_CSV        = r"E:\iit k\Projects\LLM heuristics GA\benchmark results\TTP\bks_instances.csv"
    OUTPUT_DIR     = r"E:\iit k\Projects\LLM heuristics GA\results\TTP-comparison2"
    MAX_ITERATIONS = 5000

    # Run all 4 algorithms on every instance
    results_df, csv_path = run_comparison(
        instance_root  = INSTANCE_ROOT,
        bks_csv        = BKS_CSV,
        output_dir     = OUTPUT_DIR,
        max_iterations = MAX_ITERATIONS,
        algorithms     = ["S5", "MEA", "CS2SA", "HGSADC-BRKGA"],   # change order/subset as needed
    )

    print("[DONE] All experiments completed.")