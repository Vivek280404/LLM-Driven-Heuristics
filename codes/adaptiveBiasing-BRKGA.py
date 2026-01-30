import numpy as np
import math
import os
import re
import time
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
from groq import Groq

class Config:
    GROQ_API_KEY = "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"  
    
    MODEL_NAME = "llama-3.3-70b-versatile"
    
    POP_SIZE = 350
    GENERATIONS = 200
    ELITE_PCT = 0.06 
    STAGNATION_LIMIT = 250
    
    # Dynamic LLM Query Parameters
    LLM_QUERY_INTERVAL = 50  # Query LLM every K generations
    EXPERIENCE_POOL_SIZE = 50  # Keep top K solutions
    EXPERIENCE_REPLAY_RATE = 0.10  # Replace 15% worst with experience
    
    TABLE_FILENAME = "research_comparison_table.png"
    GRID_FILENAME = "batch_convergence_grid.png"

if Config.GROQ_API_KEY == "":
    print("="*60)
    print("⚠️  WARNING: SET YOUR GROQ API KEY IN Config.GROQ_API_KEY")
    print("="*60)
    groq_client = None
else:
    groq_client = Groq(api_key=Config.GROQ_API_KEY)


class ExperiencePool:
    """Elite solutions memory across generations for experience replay."""
    
    def __init__(self, max_size):
        self.max_size = max_size
        self.solutions = []  # List of (fitness, chromosome) tuples
        
    def add(self, fitness, chromosome):
        """Add solution to pool, keeping only top max_size."""
        self.solutions.append((fitness, chromosome.copy()))
        self.solutions.sort(key=lambda x: x[0], reverse=True)
        if len(self.solutions) > self.max_size:
            self.solutions = self.solutions[:self.max_size]
    
    def get_random_elite(self, n):
        """Sample n random solutions from experience pool."""
        if not self.solutions:
            return []
        n = min(n, len(self.solutions))
        indices = np.random.choice(len(self.solutions), n, replace=False)
        return [self.solutions[i][1] for i in indices]


class DynamicLLMOracle:
    """Enhanced LLM Oracle with periodic adaptive querying."""
    
    @staticmethod
    def get_initial_parameters(instance):
        """Get initial alpha/beta parameters (called once at start)."""
        prompt = DynamicLLMOracle._build_initial_prompt(instance)
        raw = DynamicLLMOracle._query_groq(prompt)
        
        print("\n" + "="*60)
        print(f" [INITIAL LLM RESPONSE FOR {instance.name}]")
        print("="*60)
        print(raw)
        print("="*60 + "\n")
        
        return DynamicLLMOracle._parse_response(raw)
    
    @staticmethod
    def get_adaptive_parameters(instance, state):
        """Get updated alpha/beta based on current search state."""
        prompt = DynamicLLMOracle._build_adaptive_prompt(instance, state)
        raw = DynamicLLMOracle._query_groq(prompt)
        
        print("\n" + "="*60)
        print(f" [ADAPTIVE LLM - Gen {state['generation']}]")
        print("="*60)
        print(raw[:500] + "..." if len(raw) > 500 else raw)
        print("="*60 + "\n")
        
        return DynamicLLMOracle._parse_response(raw)
    
    @staticmethod
    def _build_initial_prompt(instance):
        """Build initial prompt with instance-level statistics."""
        total_weight = sum(i['w'] for i in instance.items)
        stress = total_weight / instance.capacity if instance.capacity > 0 else 0
        
        profits = [i['p'] for i in instance.items]
        weights = [i['w'] for i in instance.items]
        
        if len(profits) > 1 and np.std(weights) > 0:
            corr = np.corrcoef(profits, weights)[0, 1]
        else:
            corr = 0.0
        
        return f"""[TTP HEURISTIC CALIBRATION]
ROLE : You are a clever and smartest thief which has to pick items in a pre-defined path. The itm=ems has different weights and profits. Also the speed of thief
is inversly proportional to the weight of knapsack. Here are some important critics at some kth generation, accordingly work.
Instance: {instance.name}
Cities: {instance.dimension} | Items: {len(instance.items)} | Capacity: {instance.capacity}
Speed Range: [{instance.min_speed:.2f}, {instance.max_speed:.2f}]
Rent Ratio: {instance.renting_ratio:.4f}

CRITICAL TTP PHYSICS:
The velocity equation is: v(t) = v_max - (current_weight/capacity) × (v_max - v_min)

KEY INSIGHT: Picking a heavy item EARLY in the tour slows you down for the ENTIRE REMAINING DISTANCE.
This creates an exponential penalty. Heavy items should ONLY be picked near the END of the tour.

INSTANCE METRICS:
1. Capacity Stress: {stress:.3f}
   - Interpretation: >1.0 means total item weight exceeds capacity (tight constraint)
                     <0.5 means loose constraint (more freedom)

2. Profit-Weight Correlation: {corr:.3f}
   - Interpretation: >0.7 means heavy items tend to be valuable (creates conflict)
                     <0.3 means weight and profit are independent (easier tradeoffs)

YOUR TASK: Tune 4 heuristic metrics by assigning:
- Alpha (α): Importance weight for this metric (0-1, must sum to 1.0)
- Beta (β): Ideal target value for this metric (0-1)

METRICS TO TUNE:

1. Normalized Profit (norm_p)
   - Range: 0.0 to 1.0 (item_profit / max_profit)
   - Meaning: How profitable is this item?
   - Strategy: Higher profit is always better
   - Typical β: 1.0 (maximize profit)

2. Normalized Weight (norm_w)
   - Range: 0.0 to 1.0 (item_weight / max_weight)
   - Meaning: How heavy is this item?
   - Strategy: Lower weight is better (less velocity penalty)
   - Typical β: 0.0 (minimize weight)

3. Normalized Profit/Weight Ratio (norm_ratio)
   - Range: 0.0 to 1.0 (normalized efficiency)
   - Meaning: Profit per unit weight (efficiency)
   - Strategy: Higher ratio = more efficient item
   - Typical β: 1.0 (maximize efficiency)

4. Normalized Position (norm_pos)
   - Range: 0.0 (start of tour) to 1.0 (end of tour)
   - Meaning: Where in the tour is this item located?
   - Strategy: For TTP, heavy items MUST be picked late (high β)
   - Typical β: 0.7-1.0 (favor late-tour items)

STRATEGIC GUIDANCE:
- If Capacity Stress > 1.0: Increase α₂ (weight) and α₄ (position) - be very selective
- If Correlation > 0.7: Heavy items are valuable - increase α₃ (ratio) to balance
- If Correlation < 0.3: Weight matters less - focus on α₁ (profit)
- ALWAYS give meaningful weight to α₄ (position) - this is TTP's unique challenge

OUTPUT FORMAT (respond with ONLY these 8 lines, no other text):
alpha_1=<value>
beta_1=<value>
alpha_2=<value>
beta_2=<value>
alpha_3=<value>
beta_3=<value>
alpha_4=<value>
beta_4=<value>

Constraints: 
- sum(α₁ + α₂ + α₃ + α₄) = 1.0
- All values in range (0, 1)"""

    @staticmethod
    def _build_adaptive_prompt(instance, state):
        """Build adaptive prompt with current search state."""
        elite_txt = DynamicLLMOracle._analyze_solutions(
            state['elite_solutions'], instance, "ELITE"
        )
        worst_txt = DynamicLLMOracle._analyze_solutions(
            state['worst_solutions'], instance, "WORST"
        )
        
        gap = (state['best_fitness'] - state['avg_fitness']) / max(abs(state['avg_fitness']), 1)
        progress_pct = (state['generation'] / Config.GENERATIONS) * 100
        
        return f"""[ADAPTIVE TTP HEURISTIC REFINEMENT]

Search Progress:
  Generation: {state['generation']} / {Config.GENERATIONS} ({progress_pct:.1f}% complete)
  Best Fitness: {state['best_fitness']:.2f}
  Average Fitness: {state['avg_fitness']:.2f}
  Elite-Avg Gap: {gap:.2%}
  Stagnation Count: {state['stagnation_count']} generations

PATTERN ANALYSIS:

{elite_txt}

{worst_txt}

ADAPTIVE STRATEGY QUESTIONS:
Based on the patterns above, consider:

1. Position Strategy: Do elite solutions pick items later in the tour than worst solutions?
   → If yes, increase α₄ (position) and/or increase β₄ toward 1.0

2. Weight Strategy: Do elite solutions use less capacity than worst solutions?
   → If yes, increase α₂ (weight) to penalize heavy items more

3. Efficiency Strategy: Is there a clear profit/weight ratio difference?
   → Adjust α₃ (ratio) accordingly

4. Profit Strategy: Are elite solutions finding higher-value items?
   → Adjust α₁ (profit) if needed

SEARCH STATUS:
{f"⚠️  STAGNATION DETECTED ({state['stagnation_count']} gens) - Consider shifting strategy significantly" if state['stagnation_count'] > 20 else "✓ Making progress - Refine current strategy with small adjustments"}

OUTPUT FORMAT (respond with ONLY these 8 lines):
alpha_1=<value>
beta_1=<value>
alpha_2=<value>
beta_2=<value>
alpha_3=<value>
beta_3=<value>
alpha_4=<value>
beta_4=<value>

Constraints: sum(alphas) = 1.0, all values in (0, 1)"""

    

    @staticmethod
    def _analyze_solutions(solutions, instance, label):
        if not solutions: return f"{label}: No data"
        
        weights, profits, positions = [], [], []
        for sol in solutions:
            items = sol['selected_items']
            # FIXED: Use len(items) > 0 instead of 'if items' to avoid numpy ambiguity
            if len(items) > 0:
                w = sum(instance.items[i]['w'] for i in items)
                p = sum(instance.items[i]['p'] for i in items)
                pos = np.mean([sol['item_positions'][i] for i in items])
            else:
                w, p, pos = 0, 0, 0.5
                
            weights.append(w)
            profits.append(p)
            positions.append(pos)
            
        return f"{label} Avg: Weight={np.mean(weights):.1f}, Profit={np.mean(profits):.1f}, Pos={np.mean(positions):.3f}"

    @staticmethod
    def _query_groq(prompt, retries=3):
        """Query Groq API with retry logic."""
        if not groq_client:
            print("[WARNING] Groq client not initialized. Using default parameters.")
            return ""
        
        print(f"[LLM] Querying {Config.MODEL_NAME}...")
        
        for attempt in range(retries):
            try:
                completion = groq_client.chat.completions.create(
                    messages=[
                        {
                            "role": "system",
                            "content": "You are an expert in combinatorial optimization and metaheuristics, specialized in the Traveling Thief Problem. Provide concise, numerical responses following the exact format requested."
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    model=Config.MODEL_NAME,
                    temperature=0.1,  # Low temperature for consistent outputs
                    max_tokens=1400
                )
                
                if completion.choices[0].message.content:
                    return completion.choices[0].message.content
                    
            except Exception as e:
                print(f"[LLM ERROR] Attempt {attempt+1}/{retries}: {e}")
                if attempt < retries - 1:
                    wait_time = 2 ** attempt
                    print(f"[LLM] Waiting {wait_time}s before retry...")
                    time.sleep(wait_time)
        
        print("[LLM] All attempts failed. Using default parameters.")
        return ""
    
    @staticmethod
    def _parse_response(text):
        """Parse LLM response to extract alpha/beta values."""
        # Sensible defaults based on TTP physics
        defaults_alpha = [0.25, 0.30, 0.25, 0.20]  # Balanced with slight weight emphasis
        defaults_beta = [1.0, 0.0, 1.0, 1]  # Profit high, weight low, ratio high, position late
        
        if not text:
            print("[PARSE] No LLM response, using defaults")
            return defaults_alpha, defaults_beta
        
        alphas, betas = [None] * 4, [None] * 4
        
        for i in range(1, 5):
            # Flexible regex to handle various formats
            a_match = re.search(fr"alpha[_\s]*{i}[^\d\-\.]*([0-9]*\.?[0-9]+)", text, re.IGNORECASE)
            b_match = re.search(fr"beta[_\s]*{i}[^\d\-\.]*([0-9]*\.?[0-9]+)", text, re.IGNORECASE)
            
            if a_match:
                try:
                    alphas[i-1] = float(a_match.group(1))
                except ValueError:
                    pass
            if b_match:
                try:
                    betas[i-1] = float(b_match.group(1))
                except ValueError:
                    pass
        
        # Fill missing values with defaults
        final_alphas = [a if a is not None else d for a, d in zip(alphas, defaults_alpha)]
        final_betas = [b if b is not None else d for b, d in zip(betas, defaults_beta)]
        
        # Normalize alphas to sum to 1
        total_alpha = sum(final_alphas)
        if total_alpha > 0:
            final_alphas = [x / total_alpha for x in final_alphas]
        else:
            final_alphas = defaults_alpha
        
        # Clamp all values to valid range
        final_alphas = [max(0.01, min(0.99, a)) for a in final_alphas]
        final_betas = [max(0.0, min(1.0, b)) for b in final_betas]
        
        print(f"[PARSE] Extracted α={[f'{a:.3f}' for a in final_alphas]}, β={[f'{b:.3f}' for b in final_betas]}")
        
        return final_alphas, final_betas


class TTPInstance:
    """TTP Instance loader - no changes from original."""
    
    def __init__(self, filename):
        self.name = os.path.basename(filename)
        self.nodes, self.items = [], []
        self._load(filename)
        self._precompute_dists()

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


class TourOptimizer:
    """2-Opt tour optimizer"""
    
    @staticmethod
    def run_2opt(instance):
        # Nearest neighbor construction
        nodes = set(range(1, instance.dimension + 1))
        curr = 1
        tour = [1]
        nodes.remove(1)
        
        while nodes:
            nxt = min(nodes, key=lambda x: instance.dists[curr][x])
            tour.append(nxt)
            nodes.remove(nxt)
            curr = nxt
        tour.append(1)
        
        # 2-opt improvement
        improved = True
        while improved:
            improved = False
            for i in range(1, len(tour) - 2):
                for j in range(i + 1, len(tour) - 1):
                    if j - i == 1:
                        continue
                    d1 = instance.dists[tour[i-1]][tour[i]] + instance.dists[tour[j]][tour[j+1]]
                    d2 = instance.dists[tour[i-1]][tour[j]] + instance.dists[tour[i]][tour[j+1]]
                    if d1 > d2:
                        tour[i:j+1] = reversed(tour[i:j+1])
                        improved = True
        
        return tour


class DynamicBRKGA:
    def __init__(self, inst, tour, initial_bias, pop_size=Config.POP_SIZE):
        self.inst = inst
        self.tour = tour
        self.bias_vector = initial_bias.copy()
        self.pop_size = pop_size
        self.n = len(inst.items)
        
        # Pre-compute data for fast decoding
        self.item_node_map = np.array([i['n'] for i in inst.items])
        self.item_w = np.array([i['w'] for i in inst.items])
        self.item_p = np.array([i['p'] for i in inst.items])
        self.item_positions = self._compute_item_positions()

        # Initialize Population
        self.pop = np.random.rand(pop_size, self.n)
        self.experience_pool = ExperiencePool(Config.EXPERIENCE_POOL_SIZE)

    def _compute_item_positions(self):
        tour_len = len(self.tour)
        node_to_pos = {node: i / max(1, tour_len - 1) for i, node in enumerate(self.tour)}
        return np.array([node_to_pos.get(item['n'], 0.5) for item in self.inst.items])

    def decode(self, chrom):
        # Biasing random keys: chrom [0,1] * bias_vector [0.2, 0.8]
        
        
        # biased = chrom * self.bias_vector
        
        biased = chrom + (self.bias_vector - 0.5) * 2 
        
        indices = np.argsort(biased)[::-1]
        
        selected_mask = np.zeros(self.n, dtype=bool)
        cur_w, prof = 0, 0
        
        for idx in indices:
            if cur_w + self.item_w[idx] <= self.inst.capacity:
                selected_mask[idx] = True
                cur_w += self.item_w[idx]
                prof += self.item_p[idx]
        
        # Time cost calculation (TTP Physics)
        vmax, vmin, cap = self.inst.max_speed, self.inst.min_speed, self.inst.capacity
        const = (vmax - vmin) / cap
        
        node_loads = np.zeros(self.inst.dimension + 1)
        np.add.at(node_loads, self.item_node_map[selected_mask], self.item_w[selected_mask])
        
        time_cost, current_load = 0, 0
        for i in range(len(self.tour) - 1):
            u, v = self.tour[i], self.tour[i + 1]
            current_load = min(cap, current_load + node_loads[u])
            speed = max(vmin, vmax - (current_load * const))
            time_cost += self.inst.dists[u][v] / speed
            
        return prof - (time_cost * self.inst.renting_ratio), np.where(selected_mask)[0]

    def evolve(self, gens, desc="Evolving", use_dynamic_llm=False):
        hist = []
        elite_n = int(Config.ELITE_PCT * self.pop_size)
        best_fitness = -float('inf')
        stagnation_counter = 0
        
        # Make learning rate adaptive based on stagnation
        if stagnation_counter > 100:
            LEARNING_RATE = 0.6  # Aggressive change when stuck
        elif stagnation_counter > 50:
            LEARNING_RATE = 0.4  # Moderate change
        else:
            LEARNING_RATE = 0.2  # Conservative refinement
        
        pbar = tqdm(range(gens), desc=desc, leave=False)
        
        # Initial evaluation
        results = [self.decode(p) for p in self.pop]
        fits = np.array([r[0] for r in results])

        for gen in pbar:
            # 1. Ranking
            rank = np.argsort(fits)[::-1]
            self.pop, fits = self.pop[rank], fits[rank]
            results = [results[i] for i in rank]
            
            # 2. Progress check
            if fits[0] > best_fitness + 1e-4:
                best_fitness, stagnation_counter = fits[0], 0
                pbar.set_description(f"{desc} | Best: {best_fitness:,.0f}")
            else:
                stagnation_counter += 1
            hist.append(fits[0])

            # 3. LLM Adaptive Update
            if use_dynamic_llm and gen > 0 and gen % Config.LLM_QUERY_INTERVAL == 0:
                state = self._prepare_search_state(gen, fits, results, stagnation_counter)
                new_a, new_b = DynamicLLMOracle.get_adaptive_parameters(self.inst, state)
                
                target_bias = calculate_bias_vector(self.inst, self.tour, new_a, new_b)
                # Apply Momentum to prevent population shock
                
                if stagnation_counter > 100:
                    LEARNING_RATE = 0.6  # Aggressive change when stuck
                elif stagnation_counter > 50:
                    LEARNING_RATE = 0.4  # Moderate change
                else:
                    LEARNING_RATE = 0.2  # Conservative refinement
                
                self.bias_vector = (1 - LEARNING_RATE) * self.bias_vector + (LEARNING_RATE * target_bias)

                 
                results = [self.decode(p) for p in self.pop]
                fits = np.array([r[0] for r in results])
                
                # rank = np.argsort(fits)[::-1]
                # self.pop = self.pop[rank]
                # fits = fits[rank]
                # results = [results[i] for i in rank]
    
                for i in range(min(5, len(fits))):
                    self.experience_pool.add(fits[i], self.pop[i])
                
                print(f"[RE-EVAL] Population fitness after bias update")
            # 4. Termination
            if stagnation_counter >= Config.STAGNATION_LIMIT: break
                
            # 5. Breeding
            new_pop = list(self.pop[:elite_n])
            # Experience Replay
            if self.experience_pool.solutions:
                n_replay = int(Config.EXPERIENCE_REPLAY_RATE * self.pop_size)
                new_pop.extend(self.experience_pool.get_random_elite(n_replay))
                
            while len(new_pop) < self.pop_size:
                p1 = self.pop[np.random.randint(0, elite_n)]
                p2 = self.pop[np.random.randint(0, self.pop_size)]
                child = np.where(np.random.rand(self.n) < 0.7, p1, p2)
                if np.random.rand() < 0.05: child = np.random.rand(self.n)
                
                # if np.random.rand() < 0.5:
                #     mask = np.random.rand(self.n) < 0.5
                #     child[mask] = np.random.rand(np.sum(mask))

                new_pop.append(child)
            
            self.pop = np.array(new_pop[:self.pop_size])
            # Re-evaluate
            results = [self.decode(p) for p in self.pop]
            fits = np.array([r[0] for r in results])
        
        return hist, best_fitness, 0 

    def _prepare_search_state(self, gen, fits, results, stagnation):
        """Prepares state for the LLM. Fixed the numpy array truth error."""
        def get_sol_data(idx):
            return {
                'fitness': fits[idx],
                'selected_items': results[idx][1], # This is a numpy array
                'item_positions': self.item_positions
            }
        
        return {
            'generation': gen,
            'best_fitness': fits[0],
            'avg_fitness': np.mean(fits),
            'elite_solutions': [get_sol_data(i) for i in range(min(5, len(results)))],
            'worst_solutions': [get_sol_data(i) for i in range(max(0, len(results)-5), len(results))],
            'stagnation_count': stagnation
        }

class StandardGA:
    """Classical binary GA baseline for TTP packing"""

    def __init__(self, inst, tour, pop_size=200):
        self.inst = inst
        self.tour = tour
        self.pop_size = pop_size
        self.n = len(inst.items)

        self.item_node_map = np.array([i['n'] for i in inst.items])
        self.item_w = np.array([i['w'] for i in inst.items])
        self.item_p = np.array([i['p'] for i in inst.items])

        # Binary population
        self.pop = np.random.randint(0, 2, (pop_size, self.n))

    # --- TTP Fitness (same physics as BRKGA) ---
    def decode(self, chrom):
        selected = np.zeros(self.n, dtype=bool)
        cur_w, prof = 0, 0

        for i in range(self.n):
            if chrom[i] and cur_w + self.item_w[i] <= self.inst.capacity:
                selected[i] = True
                cur_w += self.item_w[i]
                prof += self.item_p[i]

        node_loads = np.zeros(self.inst.dimension + 2)
        np.add.at(node_loads, self.item_node_map[selected], self.item_w[selected])

        time_cost = 0
        current_load = 0
        vmax, vmin, cap = self.inst.max_speed, self.inst.min_speed, self.inst.capacity
        const = (vmax - vmin) / cap

        for i in range(len(self.tour) - 1):
            u, v = self.tour[i], self.tour[i + 1]
            dist = self.inst.dists[u][v]

            current_load += node_loads[u]
            current_load = min(current_load, cap)

            speed = vmax - (current_load * const)
            speed = max(speed, vmin)

            time_cost += dist / speed

        return prof - (time_cost * self.inst.renting_ratio)

    # --- Operators ---
    def crossover(self, p1, p2):
        cut = np.random.randint(1, self.n - 1)
        return np.concatenate([p1[:cut], p2[cut:]])

    def mutate(self, chrom):
        for i in range(self.n):
            if np.random.rand() < 1 / self.n:
                chrom[i] ^= 1

    # --- Evolution ---
    def evolve(self, gens, desc="Standard GA"):
        hist = []
        elite_n = int(Config.ELITE_PCT * self.pop_size)
        best = -float("inf")
        stagnation = 0

        pbar = tqdm(range(gens), desc=desc, leave=False)

        for gen in pbar:
            fits = np.array([self.decode(c) for c in self.pop])
            order = np.argsort(fits)[::-1]
            self.pop = self.pop[order]
            fits = fits[order]

            hist.append(fits[0])

            if fits[0] > best + 1e-4:
                best = fits[0]
                stagnation = 0
                pbar.set_description(f"{desc} | Best: {best:,.0f}")
            else:
                stagnation += 1

            if stagnation >= Config.STAGNATION_LIMIT:
                break

            new_pop = list(self.pop[:elite_n])

            while len(new_pop) < self.pop_size:
                p1 = self.pop[np.random.randint(0, elite_n)]
                p2 = self.pop[np.random.randint(0, self.pop_size)]

                child = self.crossover(p1, p2)
                self.mutate(child)
                new_pop.append(child)

            self.pop = np.array(new_pop)

        return hist, best


def calculate_bias_vector(instance, tour, alphas, betas):
    """
    Calculates bias using Linear Scaling.
    Maps raw heuristic scores to a target range [0.2, 0.8] to prevent 
    genetic stagnation while preserving relative importance.
    """
    # Pre-map tour positions for speed
    pos_map = {node: i / max(1, len(tour) - 1) for i, node in enumerate(tour)}
    
    max_p = max(item['p'] for item in instance.items)
    max_w = max(item['w'] for item in instance.items)
    min_w = min(item['w'] for item in instance.items)
    
    scores = []
    for item in instance.items:
        norm_p = item['p'] / max_p
        norm_w = item['w'] / max_w
        norm_pos = pos_map.get(item['n'], 0.5)
        
        ratio = (item['p'] / item['w']) if item['w'] > 0 else 0
        max_ratio = (max_p / min_w) if min_w > 0 else 1
        norm_ratio = ratio / max_ratio if max_ratio > 0 else 0
        
        # Linear scoring based on proximity to LLM targets (betas)
        score = (
            alphas[0] * (1 - abs(betas[0] - norm_p)) +
            alphas[1] * (1 - abs(betas[1] - norm_w)) +
            alphas[2] * (1 - abs(betas[2] - norm_ratio)) +
            alphas[3] * (1 - abs(betas[3] - norm_pos))
        )
        scores.append(score)
    
    scores = np.array(scores)
    s_min, s_max = scores.min(), scores.max()
    
    # Linear transform to [0.2, 0.8] range
    if s_max > s_min:
        scaled_bias = 0.1 + (scores - s_min) / (s_max - s_min) * 0.8
    else:
        scaled_bias = np.full(len(scores), 0.5)
        
    return scaled_bias




def get_bks(filename):
    """Return Best Known Solution for benchmark instances."""
    fname = os.path.basename(filename).lower()
    bks_db = {
        "a280_n279_bounded-strongly-corr_01": 18049,
        "a280_n1395_uncorr-similar-weights_05": 109221,
        "a280_n2790_uncorr_10": 428117,
        "fnl4461_n4460_bounded-strongly-corr_01": 256591,
        "fnl4461_n44600_uncorr_10": 6083895,
        "fnl4461_n22300_uncorr-similar-weights_05": 1611342,
    }
    for key, val in bks_db.items():
        if key in fname:
            return val
    return None



def save_plots(results):
    if not results: return
    rows = []
    for r in results:
        bks = r.get('bks')
        if bks:
            gap_dyn = f"{((bks-r['dyn_score'])/bks*100):.2f}%"
            gap_std = f"{((bks-r['std_score'])/bks*100):.2f}%"
            bks_str = f"{bks:,.0f}"
        else:
            gap_dyn = gap_std = "-"
            bks_str = "N/A"
        rows.append([r['name'][:15], f"{r['dyn_score']:,.0f}", f"{r['std_score']:,.0f}", 
                     bks_str, gap_dyn, gap_std])
    
    df = pd.DataFrame(rows, columns=["Dataset", "Dynamic", "Std", "BKS", "Gap(D)", "Gap(S)"])
    fig, ax = plt.subplots(figsize=(12, len(results)*0.8+1))
    ax.axis('tight'); ax.axis('off')
    table = ax.table(cellText=df.values, colLabels=df.columns, loc='center', cellLoc='center')
    table.scale(1, 1.5)
    for (i,j), cell in table.get_celld().items():
        if i==0: cell.set_facecolor('#40466e'); cell.set_text_props(color='white', weight='bold')
    plt.title("TTP: Dynamic LLM vs Standard", weight='bold')
    plt.savefig(Config.TABLE_FILENAME, bbox_inches='tight', dpi=300)
    
    fig, axes = plt.subplots(math.ceil(len(results)/2), 2, figsize=(14, 4*math.ceil(len(results)/2)))
    axes = axes.flatten() if len(results)>1 else [axes]
    for i, res in enumerate(results):
        ax = axes[i]
        ax.plot(res['dyn_hist'], label="Dynamic LLM", color='#d62728', lw=2)
        ax.plot(res['std_hist'], label="Standard", color='#1f77b4', ls='--')
        if res.get('bks'): ax.axhline(res['bks'], color='green', linestyle=':', label='BKS', alpha=0.7)
        ax.set_title(res['name'], fontweight='bold')
        ax.grid(True, alpha=0.3)
        if i==0: ax.legend()
    for j in range(i+1, len(axes)): axes[j].axis('off')
    plt.tight_layout()
    plt.savefig(Config.GRID_FILENAME)
    print(f"\n[+] Saved: {Config.TABLE_FILENAME}, {Config.GRID_FILENAME}")


def run_batch(filenames):
    results = []
    print(f"\n>>> BATCH: {len(filenames)} files")
    for fname in filenames:
        if not os.path.exists(fname): print(f"Skip: {fname}"); continue
        print(f"\n{'='*50}\n{os.path.basename(fname)}\n{'='*50}")
        try:
            inst = TTPInstance(fname)
            bks_val = get_bks(fname)
            tour = TourOptimizer.run_2opt(inst)
            
            # Initial LLM query
            alphas, betas = DynamicLLMOracle.get_initial_parameters(inst)
            print(f"α: {[round(x,2) for x in alphas]} | β: {[round(x,2) for x in betas]}")
            
            # Dynamic run
            bias_vec = calculate_bias_vector(inst, tour, alphas, betas)
            solver_d = DynamicBRKGA(inst, tour, bias_vec, pop_size=Config.POP_SIZE)
            h_d, s_d, t_d = solver_d.evolve(Config.GENERATIONS, "Dynamic", use_dynamic_llm=True)
            
            # Standard run
            solver_s = StandardGA(inst, tour, pop_size=Config.POP_SIZE)
            h_s, s_s = solver_s.evolve(Config.GENERATIONS, "Standard GA")
            
            
            results.append({
                                "name": inst.name,
                                "bks": bks_val,
                                "dyn_score": s_d,
                                "dyn_hist": h_d,
                                "std_score": s_s,
                                "std_hist": h_s
                            })

            print(f"Dynamic={s_d:,.0f} | Std={s_s:,.0f} | BKS={bks_val}")
        except Exception as e:
            print(f"[ERROR] {fname}: {e}")
            import traceback; traceback.print_exc()
    
    save_plots(results)


if __name__ == "__main__":
    files = [
        r"dataset\a280_n279_bounded-strongly-corr_01.ttp.txt",
        r"dataset\a280_n1395_uncorr-similar-weights_05.ttp.txt",
        r"dataset\a280_n2790_uncorr_10.ttp.txt",
        r"dataset\fnl4461_n4460_bounded-strongly-corr_01.ttp.txt",
        # r"dataset\fnl4461_n22300_uncorr-similar-weights_05.ttp.txt",
        # r"dataset\fnl4461_n44600_uncorr_10.ttp.txt",
    ]
    run_batch(files)
