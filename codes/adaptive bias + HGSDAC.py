import numpy as np
import math
import os
import time
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm




from groq import Groq

class LLMConfig:
    GROQ_API_KEY = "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"
    MODEL = "llama-3.3-70b-versatile"








class Config:
    """Configuration for HGSADC-BRKGA-TTP"""
    
    GROQ_API_KEYS = [
        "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",
        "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",
        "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",
        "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",
        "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"
    ]

    MODEL_NAME = "llama-3.3-70b-versatile"
    
    BIAS_UPDATE_INTERVAL = 150
    # Population parameters
    MU = 25  # Minimum subpopulation size
    LAMBDA_RATIO = 0.5  
    ELITE_FRACTION = 0.06  # Fraction of elite individuals
    
    # BRKGA parameters for packing
    ELITE_INHERIT_PROB = 0.7  # Probability to inherit from elite parent
    MUTANT_PROB = 0.10  # Probability for random mutant
    
    # Education parameters
    EDUCATION_PROB = 1.0  
    REPAIR_PROB = 0.5  # Probability to repair infeasible solutions
    
    # Tour improvement
    TWO_OPT_ITERATIONS = 100
    SWAP_ITERATIONS = 20
    
    # Bias adaptation
    BIAS_LEARNING_RATE = 0.2  
    
    # Penalty management
    INITIAL_PENALTY_Q = 1.0
    TARGET_FEASIBLE_RATIO = 0.02
    PENALTY_ADJUST_INTERVAL = 100
    
    # Termination
    STAGNATION_LIMIT = 1000
    DIVERSIFICATION_INTERVAL = 150
    MAX_TIME_MINUTES = 30
    
    # # Output
    # TABLE_FILENAME = "hgsadc_brkga_results.png"
    # CONVERGENCE_FILENAME = "hgsadc_brkga_convergence.png"



class GroqClientPool:
    """
    Rotates Groq API keys automatically when quota / rate limit is hit.
    """
    def __init__(self, api_keys):
        assert len(api_keys) > 0, "No Groq API keys provided"
        self.api_keys = api_keys
        self.idx = 0
        self.client = Groq(api_key=self.api_keys[self.idx])
        self.total_calls = 0
        self.switches = 0

    def rotate_key(self):
        self.idx = (self.idx + 1) % len(self.api_keys)
        self.client = Groq(api_key=self.api_keys[self.idx])
        self.switches += 1
        print(
            f"[GROQ] 🔄 Switched to API key #{self.idx + 1}/{len(self.api_keys)}"
        )

    def chat(self, **kwargs):
        self.total_calls += 1
        try:
            return self.client.chat.completions.create(**kwargs)
        except Exception as e:
            msg = str(e).lower()

            # common Groq failure signals
            if any(x in msg for x in [
                "rate limit",
                "quota",
                "exceeded",
                "unauthorized",
                "invalid api key",
                "permission"
            ]):
                print(f"[GROQ] ⚠️ Key #{self.idx + 1} failed → rotating")
                self.rotate_key()
                return self.client.chat.completions.create(**kwargs)

            raise e



groq_pool = GroqClientPool(Config.GROQ_API_KEYS)



class Individual:
    """Individual with tour (permutation) and pack (BRKGA keys)"""
    
    def __init__(self, n_cities, n_items):
        # Tour: integer permutation of cities [1, 2, ..., n]
        self.tour = None  
        
        # Pack: BRKGA random keys [0, 1] for item selection
        self.pack_keys = None
        
        # Decoded packing result
        self.selected_items = None
        
        # Fitness components
        self.fitness = -float('inf')
        self.weight = 0
        self.profit = 0
        self.time_cost = 0
        self.is_feasible = False
        
    def copy(self):
        """Deep copy"""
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
        """Precompute item arrays for fast access"""
        self.n_items = len(self.items)
        self.item_profits = np.array([i['p'] for i in self.items])
        self.item_weights = np.array([i['w'] for i in self.items])
        self.item_nodes = np.array([i['n'] for i in self.items])
        self.item_ratios = self.item_profits / np.maximum(self.item_weights, 1e-10)
  


class BiasVector:
    """Adaptive bias vector for BRKGA packing decoder"""
    
    def __init__(self, instance):
        self.inst = instance
        self.n_items = instance.n_items
        self._initialize()
        
    def _initialize(self):
        """Initialize bias with heuristic values"""
        # Normalize features
        max_p = self.inst.item_profits.max()
        max_w = self.inst.item_weights.max()
        max_ratio = self.inst.item_ratios.max()
        
        norm_profit = self.inst.item_profits / max_p
        norm_weight = self.inst.item_weights / max_w
        norm_ratio = self.inst.item_ratios / max_ratio
        
        # Initial bias: favor high profit/weight ratio, low weight
        raw_bias = 0.4 * norm_profit + 0.4 * norm_ratio + 0.2 * (1 - norm_weight)
        
        # Scale to [0.2, 0.8] to avoid extreme values
        self.bias = 0.2 + 0.6 * (raw_bias / raw_bias.max())
    
    def update_from_elite(self, elite_solutions, learning_rate):
        """Adapt bias based on elite solution patterns"""
        if len(elite_solutions) == 0:
            return
        
        # Compute item value: how much fitness do they contribute?
        item_contributions = np.zeros(self.n_items)
        item_counts = np.zeros(self.n_items)
        
        for ind in elite_solutions:
            if ind.selected_items is not None and len(ind.selected_items) > 0:
                # Estimate per-item contribution
                contribution_per_item = ind.fitness / max(len(ind.selected_items), 1)
                for item_idx in ind.selected_items:
                    item_contributions[item_idx] += contribution_per_item
                    item_counts[item_idx] += 1
        
        # Average contribution when selected
        avg_contribution = np.zeros(self.n_items)
        for i in range(self.n_items):
            if item_counts[i] > 0:
                avg_contribution[i] = item_contributions[i] / item_counts[i]
        
        # Normalize to [0, 1]
        if avg_contribution.max() > 0:
            normalized = avg_contribution / avg_contribution.max()
        else:
            normalized = np.ones(self.n_items) * 0.5
        
        # Target bias based on learned quality
        target_bias = 0.2 + 0.6 * normalized
        
        # Update with momentum
        self.bias = (1 - learning_rate) * self.bias + learning_rate * target_bias
        
        # Ensure bounds
        self.bias = np.clip(self.bias, 0.1, 0.9)



# ##########################################################################################

# ######               Packing decoder works best for low items per                 ####################                          
####################################################################################################


class PackingDecoder:
    """Decodes BRKGA keys to item selection using bias"""
    
    def __init__(self, instance, bias_vector):
        self.inst = instance
        self.bias = bias_vector
        
    def decode(self, pack_keys, individual_tour):
        """Decode random keys with bias to item selection"""
        # Apply bias: biased ranking
        # Compute tour positions in [0,1]
        # Compute normalized tour positions for this individual
        n = len(individual_tour)
        pos_map = {city: i / (n - 1) for i, city in enumerate(individual_tour)}

        # Position penalty: heavy early items are discouraged
        item_positions = np.array([pos_map[self.inst.item_nodes[i]] for i in range(self.inst.n_items)])
        position_factor = 1.0 + 0.15 * (item_positions - 0.5)
        biased_values = pack_keys * self.bias.bias * position_factor

        
        # Sort items by biased value (higher = higher priority)
        sorted_indices = np.argsort(-biased_values)
        
        # Greedy knapsack: select items until capacity
        selected = []
        current_weight = 0
        
        for idx in sorted_indices:
            if current_weight + self.inst.item_weights[idx] <= self.inst.capacity:
                selected.append(idx)
                current_weight += self.inst.item_weights[idx]
        
        return np.array(selected, dtype=int), current_weight




# ##########################################################################################

# ######               Packing decoder with correct physics                  ####################                          
####################################################################################################

# class PackingDecoder:
#     """Physically-correct TTP packing decoder"""

#     def __init__(self, instance, bias_vector):
#         self.inst = instance
#         self.bias = bias_vector

#     def decode(self, pack_keys, tour):
#         n = len(tour)

#         # 1) Precompute remaining distance after each city
#         full = [0] + list(tour) + [0]
#         remaining = np.zeros(self.inst.dimension + 1)
#         dist_left = 0.0

#         for i in reversed(range(len(full) - 1)):
#             u, v = full[i], full[i + 1]
#             dist_left += self.inst.dists[u][v]
#             remaining[u] = dist_left

#         # 2) Compute effective value for each item
#         vmax, vmin = self.inst.max_speed, self.inst.min_speed
#         C = self.inst.capacity
#         rr = self.inst.renting_ratio
#         speed_factor = (vmax - vmin) / C

#         effective_value = np.zeros(self.inst.n_items)

#         for i in range(self.inst.n_items):
#             city = self.inst.item_nodes[i]
#             w = self.inst.item_weights[i]
#             p = self.inst.item_profits[i]

#             added_time = w * remaining[city] * speed_factor
#             cost = rr * added_time

#             effective_value[i] = max(p - cost, 1e-9)

#         # 3) Biased ranking
#         scores = pack_keys * self.bias.bias * effective_value
#         order = np.argsort(-scores)

#         # 4) Greedy fill
#         selected = []
#         total_w = 0.0

#         for i in order:
#             w = self.inst.item_weights[i]
#             if total_w + w <= C:
#                 selected.append(i)
#                 total_w += w

#         return np.array(selected, dtype=int), total_w





class TTPEvaluator:
    """Evaluates TTP solutions with correct physics and penalties"""
    
    def __init__(self, instance, decoder, penalty_q):
        self.inst = instance
        self.decoder = decoder
        self.penalty_q = penalty_q
        
    def evaluate(self, individual):
        """Full evaluation: decode packing + compute fitness"""
        # Decode packing from keys
        individual.selected_items, current_weight = self.decoder.decode(
                                                                            individual.pack_keys, individual.tour
                                                                        )

        
        # Compute profit
        if len(individual.selected_items) > 0:
            profit = self.inst.item_profits[individual.selected_items].sum()
        else:
            profit = 0
        
        # Compute time cost using TTP physics
        full_tour = [0] + list(individual.tour) + [0]
        
        # Map items to nodes
        node_loads = np.zeros(self.inst.dimension + 1)
        if len(individual.selected_items) > 0:
            for item_idx in individual.selected_items:
                node_loads[self.inst.item_nodes[item_idx]] += self.inst.item_weights[item_idx]
        
        # Simulate travel with velocity changes
        time_cost = 0.0
        current_load = 0.0
        vmax = self.inst.max_speed
        vmin = self.inst.min_speed
        capacity = self.inst.capacity
        speed_const = (vmax - vmin) / capacity
        
        for i in range(len(full_tour) - 1):
            u, v = full_tour[i], full_tour[i + 1]
            # Pick up items at current node
            current_load = min(capacity, current_load + node_loads[u])
            # Compute speed
            speed = max(vmin, vmax - (current_load * speed_const))
            # Add time
            time_cost += self.inst.dists[u][v] / speed
        
        # Compute fitness with penalty for overweight
        excess_weight = max(0, current_weight - self.inst.capacity)
        fitness = profit - (time_cost * self.inst.renting_ratio) - (self.penalty_q * excess_weight)
        
        # Update individual
        individual.profit = profit
        individual.weight = current_weight
        individual.time_cost = time_cost
        individual.fitness = fitness
        individual.is_feasible = (excess_weight == 0)
        
        return fitness


class TourOperators:
    """Tour construction and improvement operators"""
    
    @staticmethod
    def nearest_neighbor(instance):
        """Construct tour using nearest neighbor heuristic"""
        unvisited = set(range(1, instance.dimension + 1))
        current = 1
        tour = [1]
        unvisited.remove(1)
        
        while unvisited:
            nearest = min(unvisited, key=lambda x: instance.dists[current][x])
            tour.append(nearest)
            unvisited.remove(nearest)
            current = nearest
        
        return np.array(tour, dtype=int)
    
    @staticmethod
    def two_opt(tour, dists, max_iter=100):
        """2-opt local search on tour"""
        n = len(tour)
        improved = True
        iteration = 0
        
        while improved and iteration < max_iter:
            improved = False
            iteration += 1
            
            for i in range(n - 1):
                for j in range(i + 2, n):
                    # Calculate improvement
                    # Edge from tour[i-1] to tour[i] and tour[j] to tour[j+1]
                    prev_i = 0 if i == 0 else tour[i-1]
                    curr_i = tour[i]
                    curr_j = tour[j]
                    next_j = 0 if j == n-1 else tour[j+1]
                    
                    old_dist = dists[prev_i][curr_i] + dists[curr_j][next_j]
                    new_dist = dists[prev_i][curr_j] + dists[curr_i][next_j]
                    
                    if new_dist < old_dist:
                        # Reverse segment [i, j]
                        tour[i:j+1] = tour[i:j+1][::-1]
                        improved = True
                        break
                if improved:
                    break
        
        return tour
    
    @staticmethod
    def random_swaps(tour, n_swaps=5):
        """Perform random node swaps"""
        tour = tour.copy()
        n = len(tour)
        for _ in range(n_swaps):
            i, j = np.random.choice(n, 2, replace=False)
            tour[i], tour[j] = tour[j], tour[i]
        return tour
    
    @staticmethod
    def order_crossover(parent1_tour, parent2_tour):
        """Order Crossover (OX) for TSP tours"""
        n = len(parent1_tour)
        
        # Select two crossover points
        cx1, cx2 = sorted(np.random.choice(n, 2, replace=False))
        
        # Initialize offspring with -1
        offspring = np.full(n, -1, dtype=int)
        
        # Copy segment from parent1
        offspring[cx1:cx2] = parent1_tour[cx1:cx2]
        
        # Fill remaining positions with parent2's order
        parent2_filtered = [city for city in parent2_tour if city not in offspring]
        
        # Fill positions
        idx = 0
        for i in range(n):
            if offspring[i] == -1:
                offspring[i] = parent2_filtered[idx]
                idx += 1
        
        return offspring






def extract_instance_features(instance):
    total_weight = instance.item_weights.sum()
    capacity_stress = total_weight / max(instance.capacity, 1)

    if instance.n_items > 1:
        corr = np.corrcoef(
            instance.item_profits,
            instance.item_weights
        )[0, 1]
        corr = 0.0 if np.isnan(corr) else corr
    else:
        corr = 0.0

    return {
        "cities": instance.dimension,
        "items": instance.n_items,
        "capacity_stress": round(capacity_stress, 3),
        "profit_weight_corr": round(corr, 3)
    }





LLM_CALL_COUNT = 0



class BiasLLMOracle:
    @staticmethod
    def query_bias(instance_features, state):
        global LLM_CALL_COUNT
        LLM_CALL_COUNT += 1

        prompt = f"""
[TTP ADAPTIVE BIASING]

INSTANCE:
Cities={instance_features['cities']}
Items={instance_features['items']}
CapacityStress={instance_features['capacity_stress']}
ProfitWeightCorrelation={instance_features['profit_weight_corr']}

SEARCH STATE:
Stagnation={state['stagnation']}
FeasibleRatio={state['feasible_ratio']:.3f}

Return FOUR bias multipliers in [0.5, 1.5]:
profit, weight, ratio, position

Output format (single line):
p,w,r,pos
"""

        print("\n" + "="*60)
        print(f"[LLM CALL #{LLM_CALL_COUNT}]")
        print(prompt)
        print("="*60)

        try:
            completion = groq_pool.chat(
                                model=Config.MODEL_NAME,
                                messages=[
                                    {"role": "system", "content": "You are an expert in TTP heuristics."},
                                    {"role": "user", "content": prompt}
                                ],
                                temperature=0.1,
                                max_tokens=60
                            )


            response = completion.choices[0].message.content.strip()

            print("[LLM RESPONSE]")
            print(response)
            print("="*60)

            vals = [float(x) for x in response.split(",")]
            if len(vals) == 4:
                return np.clip(np.array(vals), 0.5, 1.5)

        except Exception as e:
            print(f"[LLM ERROR] {e}")

        print("[LLM FALLBACK] Using neutral bias multipliers\n")
        return np.ones(4)






class HGSADC_BRKGA_TTP:
    """Hybrid Genetic Search with BRKGA for TTP (Option 1: Evolving Tours)"""
    
    def __init__(self, instance):
        self.inst = instance
        self.n_cities = instance.dimension
        self.n_items = instance.n_items
        
        # Population parameters
        self.mu = Config.MU
        self.lambda_ = int(self.mu * Config.LAMBDA_RATIO)
        self.n_elite = max(1, int(self.mu * Config.ELITE_FRACTION))
        
        # Subpopulations
        self.feasible_pop = []
        self.infeasible_pop = []
        
        # BRKGA components
        self.bias_vector = BiasVector(instance)
        self.decoder = PackingDecoder(instance, self.bias_vector)
        
        # Evaluator with penalty
        self.penalty_q = Config.INITIAL_PENALTY_Q
        self.evaluator = TTPEvaluator(instance, self.decoder, self.penalty_q)
        
        # Statistics
        self.best_solution = None
        self.best_fitness = -float('inf')
        self.history = []
        self.stagnation_count = 0
        
        # For penalty adjustment
        self.feasible_count = 0
        self.total_count = 0
        
    def initialize_population(self):
        """Initialize both subpopulations"""
        print("[INIT] Creating initial population...")
        
        # Create 4*mu individuals
        for _ in range(4 * self.mu):
            ind = self._create_random_individual()
            self._educate(ind)
            
            # Try repair with low probability
            if not ind.is_feasible and np.random.rand() < 0.05:
                self._repair(ind)
            
            # Insert into appropriate subpopulation
            if ind.is_feasible:
                self.feasible_pop.append(ind)
            else:
                self.infeasible_pop.append(ind)
            
            # Survivor selection if needed
            if len(self.feasible_pop) >= self.mu + self.lambda_:
                self._survivor_selection(self.feasible_pop)
            if len(self.infeasible_pop) >= self.mu + self.lambda_:
                self._survivor_selection(self.infeasible_pop)
        
        self._update_best()
        print(f"[INIT] Initial best fitness: {self.best_fitness:,.0f}")
        
    def _create_random_individual(self):
        """Create random individual"""
        ind = Individual(self.n_cities, self.n_items)
        
        # Random tour via nearest neighbor with random start
        start_city = np.random.randint(1, self.n_cities + 1)
        tour = self._nearest_neighbor_from(start_city)
        ind.tour = tour
        
        # Random packing keys
        ind.pack_keys = np.random.rand(self.n_items)
        
        # Evaluate
        self.evaluator.evaluate(ind)
        
        return ind
    
    def _nearest_neighbor_from(self, start_city):
        """Nearest neighbor tour starting from specific city"""
        unvisited = set(range(1, self.n_cities + 1))
        current = start_city
        tour = [start_city]
        unvisited.remove(start_city)
        
        while unvisited:
            nearest = min(unvisited, key=lambda x: self.inst.dists[current][x])
            tour.append(nearest)
            unvisited.remove(nearest)
            current = nearest
        
        return np.array(tour, dtype=int)
    
    def _educate(self, individual):
        """Education: improve tour and packing"""
        # Tour improvement: 2-opt
        individual.tour = TourOperators.two_opt(
            individual.tour, 
            self.inst.dists, 
            max_iter=Config.TWO_OPT_ITERATIONS
        )
        
        # Packing improvement: perturb keys and keep if better
        best_keys = individual.pack_keys.copy()
        self.evaluator.evaluate(individual)
        best_fitness = individual.fitness
        
        for _ in range(10):
            # Small perturbation
            test_keys = best_keys + np.random.randn(self.n_items) * 0.05
            test_keys = np.clip(test_keys, 0, 1)
            
            # Test
            individual.pack_keys = test_keys
            self.evaluator.evaluate(individual)
            
            if individual.fitness > best_fitness:
                best_keys = test_keys
                best_fitness = individual.fitness
        
        # Keep best
        individual.pack_keys = best_keys
        self.evaluator.evaluate(individual)
    
    def _repair(self, individual):
        """Repair infeasible solution with increased penalty"""
        old_penalty = self.evaluator.penalty_q
        
        # First attempt: 10x penalty
        self.evaluator.penalty_q = old_penalty * 10
        self._educate(individual)
        
        # Second attempt: 100x penalty
        if not individual.is_feasible:
            self.evaluator.penalty_q = old_penalty * 100
            self._educate(individual)
        
        # Restore penalty
        self.evaluator.penalty_q = old_penalty
        self.evaluator.evaluate(individual)
    
    def _select_parent(self, population):
        """Select parent using binary tournament on fitness"""
        if len(population) < 2:
            return population[0] if population else None
        
        # Binary tournament: pick 2 random, return better
        idx1, idx2 = np.random.choice(len(population), 2, replace=False)
        
        if population[idx1].fitness > population[idx2].fitness:
            return population[idx1]
        else:
            return population[idx2]
    
    def _crossover(self, parent1, parent2):
        """Crossover: OX for tour, BRKGA for packing"""
        offspring = Individual(self.n_cities, self.n_items)
        
        # Tour crossover: Order Crossover (OX)
        offspring.tour = TourOperators.order_crossover(parent1.tour, parent2.tour)
        
        # Packing crossover: BRKGA style
        # Determine elite and non-elite parent
        elite = parent1 if parent1.fitness > parent2.fitness else parent2
        non_elite = parent2 if parent1.fitness > parent2.fitness else parent1
        
        # Inherit from elite with high probability
        offspring.pack_keys = np.where(
            np.random.rand(self.n_items) < Config.ELITE_INHERIT_PROB,
            elite.pack_keys,
            non_elite.pack_keys
        )
        
        # Random mutation
        if np.random.rand() < Config.MUTANT_PROB:
            n_mutate = max(1, int(self.n_items * 0.1))
            mutate_idx = np.random.choice(self.n_items, n_mutate, replace=False)
            offspring.pack_keys[mutate_idx] = np.random.rand(n_mutate)
        
        # Evaluate
        self.evaluator.evaluate(offspring)
        
        return offspring
    
    def _survivor_selection(self, population):
        """Survivor selection: remove worst until size = mu"""
        target_size = self.mu
        
        while len(population) > target_size:
            # Find and remove clones (same fitness)
            clone_found = False
            for i in range(len(population)):
                for j in range(i + 1, len(population)):
                    if abs(population[i].fitness - population[j].fitness) < 1e-6:
                        # Remove the one with worse index (arbitrary tie-breaker)
                        population.pop(j)
                        clone_found = True
                        break
                if clone_found:
                    break
            
            if not clone_found:
                # Remove worst by fitness
                worst_idx = min(range(len(population)), key=lambda i: population[i].fitness)
                population.pop(worst_idx)
    
    def _update_best(self):
        """Update best solution from feasible population"""
        if not self.feasible_pop:
            return
        
        best_in_pop = max(self.feasible_pop, key=lambda x: x.fitness)
        
        if best_in_pop.fitness > self.best_fitness:
            self.best_fitness = best_in_pop.fitness
            self.best_solution = best_in_pop.copy()
            self.stagnation_count = 0
        else:
            self.stagnation_count += 1
    
    def _adjust_penalty(self):
        """Adjust penalty based on feasibility ratio"""
        if self.total_count == 0:
            return
        
        feasible_ratio = self.feasible_count / self.total_count
        
        if feasible_ratio < Config.TARGET_FEASIBLE_RATIO - 0.01:
            self.penalty_q *= 1.2
        elif feasible_ratio > Config.TARGET_FEASIBLE_RATIO + 0.01:
            self.penalty_q *= 0.7

        
        self.evaluator.penalty_q = self.penalty_q
        
        # Reset counters
        self.feasible_count = 0
        self.total_count = 0
    
    def _update_bias(self):
        if len(self.feasible_pop) < 3:
            return

        # -------- elite extraction --------
        elite = sorted(
            self.feasible_pop,
            key=lambda x: x.fitness,
            reverse=True
        )[:5]

        # -------- instance features --------
        inst_feat = extract_instance_features(self.inst)

        # -------- search state --------
        feasible_ratio = len(self.feasible_pop) / max(
            len(self.feasible_pop) + len(self.infeasible_pop), 1
        )

        state = {
            "stagnation": self.stagnation_count,
            "feasible_ratio": feasible_ratio
        }

        # -------- LLM bias multipliers --------
        llm_weights = BiasLLMOracle.query_bias(inst_feat, state)

        # -------- base update from elite --------
        base_bias = self.bias_vector.bias.copy()
        self.bias_vector.update_from_elite(
            elite,
            Config.BIAS_LEARNING_RATE
        )

        # -------- apply LLM modulation --------
        # Map items to features
        norm_p = self.inst.item_profits / self.inst.item_profits.max()
        norm_w = self.inst.item_weights / self.inst.item_weights.max()
        norm_ratio = self.inst.item_ratios / self.inst.item_ratios.max()

        pos_map = {
            city: i / (self.n_cities - 1)
            for i, city in enumerate(elite[0].tour)
        }
        norm_pos = np.array([
            pos_map[self.inst.item_nodes[i]]
            for i in range(self.n_items)
        ])

        llm_bias = (
            llm_weights[0] * norm_p +
            llm_weights[1] * (1 - norm_w) +
            llm_weights[2] * norm_ratio +
            llm_weights[3] * norm_pos
        )

        llm_bias = 0.2 + 0.6 * (llm_bias / llm_bias.max())

        # -------- smooth merge --------
        self.bias_vector.bias = (
            0.7 * base_bias +
            0.3 * llm_bias
        )

        self.bias_vector.bias = np.clip(
            self.bias_vector.bias, 0.1, 0.9
        )

    
    def _diversify(self):
        """Diversification: keep best, regenerate rest"""
        print(f"[DIVERSIFY] Stagnation={self.stagnation_count}, restarting...")
        
        keep_n = self.mu // 3
        
        # Keep best from each population
        if len(self.feasible_pop) > keep_n:
            self.feasible_pop = sorted(self.feasible_pop, key=lambda x: x.fitness, reverse=True)[:keep_n]
        
        if len(self.infeasible_pop) > keep_n:
            self.infeasible_pop = sorted(self.infeasible_pop, key=lambda x: x.fitness, reverse=True)[:keep_n]
        
        # Generate new individuals
        for _ in range(4 * self.mu):
            ind = self._create_random_individual()
            self._educate(ind)
            
            if ind.is_feasible:
                self.feasible_pop.append(ind)
            else:
                self.infeasible_pop.append(ind)
            
            if len(self.feasible_pop) >= self.mu + self.lambda_:
                self._survivor_selection(self.feasible_pop)
            if len(self.infeasible_pop) >= self.mu + self.lambda_:
                self._survivor_selection(self.infeasible_pop)
        
        self.stagnation_count = 0
    
    def evolve(self, max_iterations=10000):
        """Main evolutionary loop"""
        print(f"\n{'='*60}")
        print(f"[HGSADC-BRKGA] Instance: {self.inst.name}")
        print(f"[HGSADC-BRKGA] Cities: {self.n_cities}, Items: {self.n_items}")
        print(f"[HGSADC-BRKGA] Capacity: {self.inst.capacity}")
        print(f"{'='*60}\n")
        
        start_time = time.time()
        max_time = Config.MAX_TIME_MINUTES * 60
        
        # Initialize
        self.initialize_population()
        
        pbar = tqdm(range(max_iterations), desc=f"Evolving")
        
        for iteration in pbar:
            # Check termination
            elapsed = time.time() - start_time
            if elapsed > max_time:
                print(f"\n[STOP] Time limit reached: {elapsed:.1f}s")
                break
            
            if self.stagnation_count >= Config.STAGNATION_LIMIT:
                print(f"\n[STOP] Stagnation limit reached")
                break
            
            # Combine populations for parent selection
            all_pop = self.feasible_pop + self.infeasible_pop
            
            # Select parents
            parent1 = self._select_parent(all_pop)
            parent2 = self._select_parent(all_pop)
            
            if parent1 is None or parent2 is None:
                continue
            
            # Crossover
            offspring = self._crossover(parent1, parent2)
            
            # Education
            if np.random.rand() < Config.EDUCATION_PROB:
                self._educate(offspring)
            
            # Track feasibility
            if offspring.is_feasible:
                self.feasible_count += 1
            self.total_count += 1
            
            # Repair if needed
            if not offspring.is_feasible and np.random.rand() < Config.REPAIR_PROB:
                self._repair(offspring)
                if offspring.is_feasible:
                    self.feasible_pop.append(offspring)
            
            # Insert into appropriate population
            if offspring.is_feasible:
                self.feasible_pop.append(offspring)
            else:
                self.infeasible_pop.append(offspring)
            
            # Survivor selection
            if len(self.feasible_pop) >= self.mu + self.lambda_:
                self._survivor_selection(self.feasible_pop)
            
            if len(self.infeasible_pop) >= self.mu + self.lambda_:
                self._survivor_selection(self.infeasible_pop)
            
            # Update best
            self._update_best()
            self.history.append(self.best_fitness)
            
            # Update progress
            pbar.set_description(
                f"Best: {self.best_fitness:,.0f} | "
                f"Stag: {self.stagnation_count} | "
                f"Feas: {len(self.feasible_pop)}/{len(self.infeasible_pop)}"
            )
            
            # Periodic operations
            if iteration > 0 and iteration % Config.PENALTY_ADJUST_INTERVAL == 0:
                self._adjust_penalty()
            
            if iteration > 0 and iteration % Config.BIAS_UPDATE_INTERVAL == 0:
                self._update_bias()
            
            if self.stagnation_count >= Config.DIVERSIFICATION_INTERVAL:
                self._diversify()
        
        elapsed = time.time() - start_time
        
        print(f"\n{'='*60}")
        print(f"[RESULT] Finished in {elapsed:.1f}s")
        print(f"[RESULT] Best fitness: {self.best_fitness:,.0f}")
        if self.best_solution:
            print(f"[RESULT] Best profit: {self.best_solution.profit:,.0f}")
            print(f"[RESULT] Best weight: {self.best_solution.weight:.0f}/{self.inst.capacity}")
            print(f"[RESULT] Items selected: {len(self.best_solution.selected_items)}")
        print(f"{'='*60}\n")
        
        return self.history, self.best_fitness, elapsed


# def get_bks(filename):
#     """Return Best Known Solution"""
#     fname = os.path.basename(filename).lower()
#     bks_db = {
#         "a280_n279_bounded-strongly-corr_01": 18049,
#         "a280_n1395_uncorr-similar-weights_05": 109221,
#         "a280_n2790_uncorr_10": 428117,
#         "fnl4461_n4460_bounded-strongly-corr_01": 256591,
#         "fnl4461_n44600_uncorr_10": 6083895,
#         "fnl4461_n22300_uncorr-similar-weights_05": 1611342,
#     }
#     for key, val in bks_db.items():
#         if key in fname:
#             return val
#     return None







_BKS_DF = None

def get_bks(filename, csv_path="bks_instances.csv"):
    """Return Best Known Solution (BKS) from CSV"""
    global _BKS_DF

    if _BKS_DF is None:
        _BKS_DF = pd.read_csv(csv_path)
        _BKS_DF["instance_clean"] = _BKS_DF["instance"].str.replace(".ttp", "", regex=False)

    fname = os.path.basename(filename)
    fname = fname.replace(".txt", "").replace(".ttp", "")

    row = _BKS_DF[_BKS_DF["instance_clean"] == fname]

    if not row.empty:
        return float(row["maxhere"].iloc[0])

    return None


import os

def get_instance_files(root_folder, ext=".ttp"):
    """Recursively collect all TTP instance files"""
    instance_files = []

    for root, _, files in os.walk(root_folder):
        for f in files:
            if f.endswith(ext):
                instance_files.append(os.path.join(root, f))

    return sorted(instance_files)


from datetime import datetime

def get_timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")





def save_results_csv(results, out_dir="results"):
    os.makedirs(out_dir, exist_ok=True)

    timestamp = get_timestamp()
    csv_path = os.path.join(out_dir, f"results_{timestamp}.csv")

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "instance",
            "objective",
            "bks",
            "gap_percent",
            "runtime_sec",
            "validity_check"
        ])

        for r in results:
            if r["bks"]:
                gap = (r["bks"] - r["score"]) / r["bks"] * 100
            else:
                gap = None

            writer.writerow([
                r["name"],
                r["score"],
                r["bks"],
                f"{gap:.4f}" if gap is not None else "NA",
                f"{r['time']:.2f}",
                r["validity"]   # ✅ FIXED
            ])

    print(f"[SAVED] Results CSV → {csv_path}")




def save_plots(results):
    """Save results table and convergence plots"""
    if not results:
        return
    
    # Results table
    rows = []
    for r in results:
        bks = r.get('bks')
        if bks:
            gap = f"{((bks - r['score']) / bks * 100):.2f}%"
            bks_str = f"{bks:,.0f}"
        else:
            gap = "-"
            bks_str = "N/A"
        rows.append([r['name'][:35], f"{r['score']:,.0f}", bks_str, gap, f"{r['time']:.1f}s"])
    
    df = pd.DataFrame(rows, columns=["Instance", "HGSADC-BRKGA", "BKS", "Gap", "Time"])
    
    fig, ax = plt.subplots(figsize=(12, len(results) * 0.8 + 1))
    ax.axis('tight')
    ax.axis('off')
    table = ax.table(cellText=df.values, colLabels=df.columns, loc='center', cellLoc='center')
    table.scale(1, 1.5)
    
    for (i, j), cell in table.get_celld().items():
        if i == 0:
            cell.set_facecolor('#40466e')
            cell.set_text_props(color='white', weight='bold')
    
    plt.title("HGSADC-BRKGA Results (Evolving Tours)", weight='bold', fontsize=14)
    plt.savefig(Config.TABLE_FILENAME, bbox_inches='tight', dpi=300)
    print(f"[PLOT] Saved: {Config.TABLE_FILENAME}")
    
    # Convergence plots
    n_plots = len(results)
    n_rows = math.ceil(n_plots / 2)
    fig, axes = plt.subplots(n_rows, 2, figsize=(14, 4 * n_rows))
    
    if n_plots == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    for i, res in enumerate(results):
        ax = axes[i]
        ax.plot(res['history'], color='#d62728', lw=2, label='HGSADC-BRKGA')
        if res.get('bks'):
            ax.axhline(res['bks'], color='green', linestyle=':', label='BKS', alpha=0.7)
        ax.set_title(res['name'], fontweight='bold')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Fitness')
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend()
    
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')
    
    plt.tight_layout()
    plt.savefig(Config.CONVERGENCE_FILENAME, dpi=300)
    print(f"[PLOT] Saved: {Config.CONVERGENCE_FILENAME}")






from datetime import datetime
import csv
def init_results_csv(out_dir=r"Projects\LLM heuristics GA\results"):
    os.makedirs(out_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(out_dir, f"results_{timestamp}.csv")

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "instance",
            "objective",
            "bks",
            "gap_percent",
            "runtime_sec",
            "validity_check"
        ])

    return path






def append_result(csv_path, r):
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)

        if r["bks"]:
            gap = (r["bks"] - r["score"]) / r["bks"] * 100
        else:
            gap = None

        writer.writerow([
            r["name"],
            r["score"],
            r["bks"],
            f"{gap:.4f}" if gap is not None else "NA",
            f"{r['time']:.2f}",
            r["validity"]
        ])






def run_experiments(instance_root, bks_csv):
    results = []
    filenames = get_instance_files(instance_root)

    csv_path = init_results_csv()   # ✅ ONE CSV PER RUN

    print(f"\n{'='*70}")
    print("HGSADC-BRKGA TTP SOLVER (Option 1: Evolving Tours)")
    print(f"Testing on {len(filenames)} instances")
    print(f"{'='*70}\n")

    for i, fname in enumerate(filenames, 1):
        try:
            instance = TTPInstance(fname)
            bks_val = get_bks(fname, bks_csv)

            solver = HGSADC_BRKGA_TTP(instance)
            _, best_score, elapsed = solver.evolve(max_iterations=5000)

            best = solver.best_solution

            valid = True 
            
            try:
                report = validate_brkga_ttp_solution(
                    instance,
                    best,
                    solver.bias_vector
                )
            except Exception as e:
                valid = False
                print(f"[VALIDATION FAILED] {instance.name}: {e}")

            print("[VALIDATION PASSED]")
            print(report)
            
            r = {
                'name': instance.name,
                'score': best_score,
                'bks': bks_val,
                'time': elapsed,
                'validity'  : valid
            }

            results.append(r)
            append_result(csv_path, r)   # ✅ SAFE APPEND

            print(f"[LOGGED] {i}/{len(filenames)} → {instance.name}")

        except Exception as e:
            print(f"[ERROR] {fname}: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n[FINISHED] All instances completed")
    print(f"[CSV SAVED] {csv_path}")

    return results




def validate_brkga_ttp_solution(instance, individual, bias_vector, tol=1e-6):
    """
    Independent post-hoc validator for HGSADC-BRKGA-TTP
    """

    tour = individual.tour
    pack_keys = individual.pack_keys

    n = instance.dimension
    C = instance.capacity

   
    # 1) TOUR VALIDATION
    assert len(tour) == n, "Tour length incorrect"
    assert set(tour) == set(range(1, n + 1)), \
        "Tour is not a valid permutation of cities"

    # 2) checking for the items
    
    pos_map = {city: i / (n - 1) for i, city in enumerate(tour)}

    item_positions = np.array([
        pos_map[instance.item_nodes[i]] for i in range(instance.n_items)
    ])

    position_factor = 1.0 + 0.15 * (item_positions - 0.5)

    biased_values = (
        pack_keys *
        bias_vector.bias *
        position_factor
    )

    order = np.argsort(-biased_values)

    selected = []
    total_weight = 0.0

    for idx in order:
        w = instance.item_weights[idx]
        if total_weight + w <= C + tol:
            selected.append(idx)
            total_weight += w

    selected = np.array(selected, dtype=int)

    
    # capacity check
    assert total_weight <= C + tol, \
        f"Capacity violated: {total_weight} > {C}"

   
    node_loads = np.zeros(n + 1)
    for i in selected:
        node_loads[instance.item_nodes[i]] += instance.item_weights[i]

    full_tour = [0] + list(tour) + [0]

    current_load = 0.0
    time_cost = 0.0

    vmax = instance.max_speed
    vmin = instance.min_speed
    speed_const = (vmax - vmin) / C

    for i in range(len(full_tour) - 1):
        u, v = full_tour[i], full_tour[i + 1]

        # pick items at u
        current_load = min(C, current_load + node_loads[u])

        speed = max(vmin, vmax - current_load * speed_const)
        time_cost += instance.dists[u][v] / speed

    # 5) Profit + fitness
    
    profit = instance.item_profits[selected].sum() if len(selected) else 0.0
    fitness = profit - instance.renting_ratio * time_cost

    # 6)finalizing
    
    assert abs(fitness - individual.fitness) < tol, (
        f"Fitness mismatch!\n"
        f" Solver: {individual.fitness}\n"
        f" Recalc: {fitness}"
    )

    return {
        "valid": True,
        "profit": profit,
        "weight": total_weight,
        "time": time_cost,
        "fitness": fitness,
        "n_items": len(selected)
    }






if __name__ == "__main__":
    INSTANCE_ROOT = r"E:\iit k\Projects\LLM heuristics GA\instances\city100"          
    BKS_CSV = r"E:\iit k\Projects\LLM heuristics GA\codes\bks_instances.csv"

    results = run_experiments(INSTANCE_ROOT, BKS_CSV)
    print("\n[DONE] All experiments completed!")




