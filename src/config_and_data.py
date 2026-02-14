"""
Configuration and Data Structures for HGSADC-BRKGA-TTP
"""

import numpy as np
import os
import math


# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Configuration for HGSADC-BRKGA-TTP"""
    
    # Population parameters
    MU = 25
    LAMBDA_RATIO = 0.5
    ELITE_FRACTION = 0.06
    
    # BRKGA parameters
    ELITE_INHERIT_PROB = 0.7
    MUTANT_PROB = 0.10
    
    # Education parameters
    EDUCATION_PROB = 1.0
    REPAIR_PROB = 0.5
    
    # Tour improvement
    TWO_OPT_ITERATIONS = 100
    
    # Bias adaptation
    BIAS_UPDATE_INTERVAL = 50
    BIAS_LEARNING_RATE = 0.2
    
    # Penalty management
    INITIAL_PENALTY_Q = 1.0
    TARGET_FEASIBLE_RATIO = 0.02
    PENALTY_ADJUST_INTERVAL = 100
    
    # Termination
    STAGNATION_LIMIT = 1000
    DIVERSIFICATION_INTERVAL = 150
    MAX_TIME_MINUTES = 30


# ============================================================================
# DATA STRUCTURES
# ============================================================================

class Individual:
    """Individual with tour and packing"""
    
    def __init__(self, n_cities, n_items):
        self.tour = None
        self.pack_keys = None
        self.selected_items = None
        self.fitness = -float('inf')
        self.weight = 0
        self.profit = 0
        self.time_cost = 0
        self.is_feasible = False
        
    def copy(self):
        ind = Individual(0, 0)
        ind.tour = self.tour.copy() if self.tour is not None else None
        ind.pack_keys = self.pack_keys.copy() if self.pack_keys is not None else None
        ind.selected_items = self.selected_items.copy() if self.selected_items is not None else None
        ind.fitness = self.fitness
        ind.weight = self.weight
        ind.profit = self.profit
        ind.time_cost = self.time_cost
        ind.is_feasible = self.is_feasible
        return ind


class TTPInstance:
    """TTP Instance loader"""
    
    def __init__(self, filename):
        self.name = os.path.basename(filename)
        self.filename = filename
        self.nodes, self.items = [], []
        self._load(filename)
        self._precompute_dists()
        self._precompute_item_data()

    def _load(self, filename):
        with open(filename, 'r') as f:
            lines = f.readlines()
        
        section = ""
        for line in lines:
            l = line.strip()
            if not l:
                continue
            
            if l.startswith("DIMENSION"):
                self.dimension = int(l.split(":")[1])
            elif l.startswith("CAPACITY"):
                self.capacity = int(l.split(":")[1])
            elif l.startswith("MIN SPEED"):
                self.min_speed = float(l.split(":")[1])
            elif l.startswith("MAX SPEED"):
                self.max_speed = float(l.split(":")[1])
            elif l.startswith("RENTING RATIO"):
                self.renting_ratio = float(l.split(":")[1])
            elif l.startswith("NODE_COORD_SECTION"):
                section = "NODES"
            elif l.startswith("ITEMS SECTION"):
                section = "ITEMS"
            elif section == "NODES":
                p = l.replace('\t', ' ').split()
                self.nodes.append((float(p[1]), float(p[2])))
            elif section == "ITEMS":
                p = l.replace('\t', ' ').split()
                self.items.append({
                    'id': int(p[0]),
                    'p': float(p[1]),
                    'w': float(p[2]),
                    'n': int(p[3])
                })

    def _precompute_dists(self):
        coords = np.array(self.nodes)
        self.dists = np.zeros((self.dimension + 1, self.dimension + 1))
        for i in range(self.dimension):
            for j in range(i + 1, self.dimension):
                d = np.sqrt(np.sum((coords[i] - coords[j]) ** 2))
                self.dists[i + 1][j + 1] = self.dists[j + 1][i + 1] = math.ceil(d)
    
    def _precompute_item_data(self):
        self.n_items = len(self.items)
        self.item_profits = np.array([i['p'] for i in self.items])
        self.item_weights = np.array([i['w'] for i in self.items])
        self.item_nodes = np.array([i['n'] for i in self.items])
        self.item_ratios = self.item_profits / np.maximum(self.item_weights, 1e-10)
