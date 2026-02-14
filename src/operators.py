"""
BRKGA Components and Tour Operators
"""

import numpy as np


# ============================================================================
# BIAS VECTOR
# ============================================================================

class BiasVector:
    """Adaptive bias vector for BRKGA packing decoder"""
    
    def __init__(self, instance):
        self.inst = instance
        self.n_items = instance.n_items
        self._initialize()
        
    def _initialize(self):
        max_p = self.inst.item_profits.max()
        max_w = self.inst.item_weights.max()
        max_ratio = self.inst.item_ratios.max()
        
        norm_profit = self.inst.item_profits / max_p
        norm_weight = self.inst.item_weights / max_w
        norm_ratio = self.inst.item_ratios / max_ratio
        
        raw_bias = 0.4 * norm_profit + 0.4 * norm_ratio + 0.2 * (1 - norm_weight)
        self.bias = 0.2 + 0.6 * (raw_bias / raw_bias.max())
    
    def update_from_elite(self, elite_solutions, learning_rate):
        if len(elite_solutions) == 0:
            return
        
        item_contributions = np.zeros(self.n_items)
        item_counts = np.zeros(self.n_items)
        
        for ind in elite_solutions:
            if ind.selected_items is not None and len(ind.selected_items) > 0:
                contribution_per_item = ind.fitness / max(len(ind.selected_items), 1)
                for item_idx in ind.selected_items:
                    item_contributions[item_idx] += contribution_per_item
                    item_counts[item_idx] += 1
        
        avg_contribution = np.zeros(self.n_items)
        for i in range(self.n_items):
            if item_counts[i] > 0:
                avg_contribution[i] = item_contributions[i] / item_counts[i]
        
        if avg_contribution.max() > 0:
            normalized = avg_contribution / avg_contribution.max()
        else:
            normalized = np.ones(self.n_items) * 0.5
        
        target_bias = 0.2 + 0.6 * normalized
        self.bias = (1 - learning_rate) * self.bias + learning_rate * target_bias
        self.bias = np.clip(self.bias, 0.1, 0.9)


# ============================================================================
# PACKING DECODER
# ============================================================================

class PackingDecoder:
    """Decodes BRKGA keys to item selection"""
    
    def __init__(self, instance, bias_vector):
        self.inst = instance
        self.bias = bias_vector
        
    def decode(self, pack_keys, individual_tour):
        n = len(individual_tour)
        pos_map = {city: i / (n - 1) for i, city in enumerate(individual_tour)}
        
        item_positions = np.array([pos_map[self.inst.item_nodes[i]] for i in range(self.inst.n_items)])
        position_factor = 1.0 + 0.15 * (item_positions - 0.5)
        biased_values = pack_keys * self.bias.bias * position_factor
        
        sorted_indices = np.argsort(-biased_values)
        
        selected = []
        current_weight = 0
        
        for idx in sorted_indices:
            if current_weight + self.inst.item_weights[idx] <= self.inst.capacity:
                selected.append(idx)
                current_weight += self.inst.item_weights[idx]
        
        return np.array(selected, dtype=int), current_weight


# ============================================================================
# EVALUATOR
# ============================================================================

class TTPEvaluator:
    """Evaluates TTP solutions"""
    
    def __init__(self, instance, decoder, penalty_q):
        self.inst = instance
        self.decoder = decoder
        self.penalty_q = penalty_q
        
    def evaluate(self, individual):
        individual.selected_items, current_weight = self.decoder.decode(
            individual.pack_keys, individual.tour
        )
        
        if len(individual.selected_items) > 0:
            profit = self.inst.item_profits[individual.selected_items].sum()
        else:
            profit = 0
        
        full_tour = [0] + list(individual.tour) + [0]
        
        node_loads = np.zeros(self.inst.dimension + 1)
        if len(individual.selected_items) > 0:
            for item_idx in individual.selected_items:
                node_loads[self.inst.item_nodes[item_idx]] += self.inst.item_weights[item_idx]
        
        time_cost = 0.0
        current_load = 0.0
        vmax = self.inst.max_speed
        vmin = self.inst.min_speed
        capacity = self.inst.capacity
        speed_const = (vmax - vmin) / capacity
        
        for i in range(len(full_tour) - 1):
            u, v = full_tour[i], full_tour[i + 1]
            current_load = min(capacity, current_load + node_loads[u])
            speed = max(vmin, vmax - (current_load * speed_const))
            time_cost += self.inst.dists[u][v] / speed
        
        excess_weight = max(0, current_weight - self.inst.capacity)
        fitness = profit - (time_cost * self.inst.renting_ratio) - (self.penalty_q * excess_weight)
        
        individual.profit = profit
        individual.weight = current_weight
        individual.time_cost = time_cost
        individual.fitness = fitness
        individual.is_feasible = (excess_weight == 0)
        
        return fitness


# ============================================================================
# TOUR OPERATORS
# ============================================================================

class TourOperators:
    """Tour construction and improvement operators"""
    
    @staticmethod
    def two_opt(tour, dists, max_iter=100):
        n = len(tour)
        improved = True
        iteration = 0
        
        while improved and iteration < max_iter:
            improved = False
            iteration += 1
            
            for i in range(n - 1):
                for j in range(i + 2, n):
                    prev_i = 0 if i == 0 else tour[i-1]
                    curr_i = tour[i]
                    curr_j = tour[j]
                    next_j = 0 if j == n-1 else tour[j+1]
                    
                    old_dist = dists[prev_i][curr_i] + dists[curr_j][next_j]
                    new_dist = dists[prev_i][curr_j] + dists[curr_i][next_j]
                    
                    if new_dist < old_dist:
                        tour[i:j+1] = tour[i:j+1][::-1]
                        improved = True
                        break
                if improved:
                    break
        
        return tour
    
    @staticmethod
    def order_crossover(parent1_tour, parent2_tour):
        n = len(parent1_tour)
        cx1, cx2 = sorted(np.random.choice(n, 2, replace=False))
        offspring = np.full(n, -1, dtype=int)
        offspring[cx1:cx2] = parent1_tour[cx1:cx2]
        parent2_filtered = [city for city in parent2_tour if city not in offspring]
        
        idx = 0
        for i in range(n):
            if offspring[i] == -1:
                offspring[i] = parent2_filtered[idx]
                idx += 1
        
        return offspring
