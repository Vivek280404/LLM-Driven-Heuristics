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
    GROQ_API_KEY = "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"  # ⚠️ SET YOUR GROQ API KEY HERE
    
    MODEL_NAME = "llama-3.3-70b-versatile"
    
    POP_SIZE = 250
    GENERATIONS = 500
    ELITE_PCT = 0.15
    STAGNATION_LIMIT = 100
    
    # Dynamic LLM Query Parameters
    LLM_QUERY_INTERVAL = 500  # Query LLM every K generations for α/β
    OPERATOR_QUERY_INTERVAL = 40  # Query LLM for operator selection
    EXPERIENCE_POOL_SIZE = 50
    EXPERIENCE_REPLAY_RATE = 0.15
    
    TABLE_FILENAME = "research_comparison_table.png"
    GRID_FILENAME = "batch_convergence_grid.png"

if Config.GROQ_API_KEY == "":
    print("="*60)
    print("⚠️  SET YOUR GROQ API KEY IN Config.GROQ_API_KEY")
    print("="*60)
    groq_client = None
else:
    groq_client = Groq(api_key=Config.GROQ_API_KEY)


class OperatorPool:
    """Pool of genetic operators with their characteristics."""
    
    CROSSOVER_OPERATORS = {
        "single_point": {
            "name": "Single-Point Crossover",
            "description": "Cuts chromosomes at one random point and swaps tails",
            "best_for": "Early exploration when diversity is low, simple solution spaces",
            "preserves": "Large contiguous gene blocks from both parents",
            "disrupts": "Low disruption, maintains parent structure"
        },
        "two_point": {
            "name": "Two-Point Crossover", 
            "description": "Cuts at two points, swaps middle segment",
            "best_for": "Balanced exploration-exploitation, mid-stage evolution",
            "preserves": "Edge segments from one parent, middle from another",
            "disrupts": "Medium disruption, some structural mixing"
        },
        "uniform": {
            "name": "Uniform Crossover",
            "description": "Each gene randomly inherited from either parent",
            "best_for": "High diversity needed, escaping local optima, late-stage diversity boost",
            "preserves": "Statistical mix, no block preservation",
            "disrupts": "High disruption, thorough mixing"
        },
        "arithmetic": {
            "name": "Arithmetic Crossover",
            "description": "Creates offspring by weighted average of parent genes",
            "best_for": "Fine-tuning, exploitation phase, converging population",
            "preserves": "Intermediate values between parents",
            "disrupts": "Very low disruption, smooth transitions"
        }
    }
    
    MUTATION_OPERATORS = {
        "bit_flip": {
            "name": "Bit-Flip Mutation",
            "description": "Randomly flips individual gene values",
            "best_for": "Early exploration, increasing diversity, escaping plateaus",
            "magnitude": "Small local changes",
            "risk": "Low risk, incremental exploration"
        },
        "uniform": {
            "name": "Uniform Random Mutation",
            "description": "Replaces gene with random value from valid range",
            "best_for": "Breaking out of local optima, high stagnation",
            "magnitude": "Large random jumps",
            "risk": "High risk, can destroy good solutions"
        },
        "gaussian": {
            "name": "Gaussian Mutation",
            "description": "Adds Gaussian noise to gene values",
            "best_for": "Fine-tuning, exploitation, near-optimal solutions",
            "magnitude": "Small controlled perturbations",
            "risk": "Very low risk, refinement focused"
        },
        "swap": {
            "name": "Swap Mutation",
            "description": "Swaps two random gene positions",
            "best_for": "Permutation problems, reordering priority, mid-stage evolution",
            "magnitude": "Medium structural change",
            "risk": "Medium risk, preserves gene values"
        },
        "scramble": {
            "name": "Scramble Mutation",
            "description": "Randomly reorders genes in a subsequence",
            "best_for": "Heavy stagnation, need structural diversity",
            "magnitude": "Large structural change",
            "risk": "High risk, major disruption"
        }
    }


class ExperiencePool:
    """Elite solutions memory across generations."""
    def __init__(self, max_size):
        self.max_size = max_size
        self.solutions = []
        
    def add(self, fitness, chromosome):
        self.solutions.append((fitness, chromosome.copy()))
        self.solutions.sort(key=lambda x: x[0], reverse=True)
        if len(self.solutions) > self.max_size:
            self.solutions = self.solutions[:self.max_size]
    
    def get_random_elite(self, n):
        if not self.solutions:
            return []
        n = min(n, len(self.solutions))
        indices = np.random.choice(len(self.solutions), n, replace=False)
        return [self.solutions[i][1] for i in indices]


class DynamicLLMOracle:
    """Enhanced LLM Oracle with operator selection capability."""
    
    @staticmethod
    def get_initial_parameters(instance):
        """Get initial alpha/beta parameters."""
        prompt = DynamicLLMOracle._build_initial_prompt(instance)
        raw = DynamicLLMOracle._query_groq(prompt)
        print(f"\n{'='*60}\n[INITIAL LLM] {instance.name}\n{'='*60}\n{raw}\n{'='*60}\n")
        return DynamicLLMOracle._parse_response(raw)
    
    @staticmethod
    def get_adaptive_parameters(instance, state):
        """Get updated alpha/beta based on search state."""
        prompt = DynamicLLMOracle._build_adaptive_prompt(instance, state)
        raw = DynamicLLMOracle._query_groq(prompt)
        print(f"\n{'='*60}\n[ADAPTIVE α/β - Gen {state['generation']}]\n{'='*60}\n{raw[:400]}...\n{'='*60}\n")
        return DynamicLLMOracle._parse_response(raw)
    
    @staticmethod
    def select_operators(instance, state):
        """🆕 Query LLM to select best crossover and mutation operators."""
        prompt = DynamicLLMOracle._build_operator_selection_prompt(instance, state)
        raw = DynamicLLMOracle._query_groq(prompt)
        print(f"\n{'='*60}\n[OPERATOR SELECTION - Gen {state['generation']}]\n{'='*60}\n{raw}\n{'='*60}\n")
        return DynamicLLMOracle._parse_operator_selection(raw)
    
    @staticmethod
    def _build_operator_selection_prompt(instance, state):
        """🆕 Build prompt for operator selection based on search state."""
        
        # Analyze population diversity
        diversity_score = state.get('diversity_score', 0.5)
        improvement_rate = state.get('improvement_rate', 0)
        
        # Build operator descriptions
        crossover_desc = "\n".join([
            f"{i+1}. **{op['name']}** (key: {key})\n"
            f"   - Description: {op['description']}\n"
            f"   - Best for: {op['best_for']}\n"
            f"   - Preserves: {op['preserves']}\n"
            f"   - Disruption: {op['disrupts']}\n"
            for i, (key, op) in enumerate(OperatorPool.CROSSOVER_OPERATORS.items())
        ])
        
        mutation_desc = "\n".join([
            f"{i+1}. **{op['name']}** (key: {key})\n"
            f"   - Description: {op['description']}\n"
            f"   - Best for: {op['best_for']}\n"
            f"   - Magnitude: {op['magnitude']}\n"
            f"   - Risk: {op['risk']}\n"
            for i, (key, op) in enumerate(OperatorPool.MUTATION_OPERATORS.items())
        ])
        
        return f"""[GENETIC OPERATOR SELECTION FOR TTP]

CURRENT SEARCH STATE:
- Generation: {state['generation']} / {Config.GENERATIONS} ({state['generation']/Config.GENERATIONS*100:.1f}% complete)
- Best Fitness: {state['best_fitness']:.2f}
- Avg Fitness: {state['avg_fitness']:.2f}
- Stagnation: {state['stagnation_count']} generations
- Population Diversity: {diversity_score:.3f} (0=homogeneous, 1=diverse)
- Recent Improvement Rate: {improvement_rate:.2%}

SEARCH PHASE DIAGNOSIS:
{"⚠️ STAGNATION - Need aggressive operators to escape local optimum" if state['stagnation_count'] > 20 else ""}
{"✓ Early Stage - Focus on exploration and diversity" if state['generation'] < Config.GENERATIONS * 0.3 else ""}
{"✓ Mid Stage - Balance exploration and exploitation" if Config.GENERATIONS * 0.3 <= state['generation'] < Config.GENERATIONS * 0.7 else ""}
{"✓ Late Stage - Focus on fine-tuning and exploitation" if state['generation'] >= Config.GENERATIONS * 0.7 else ""}
{"📉 Low Diversity - Need disruptive operators" if diversity_score < 0.3 else ""}
{"📈 High Diversity - Can use exploitative operators" if diversity_score > 0.7 else ""}

AVAILABLE CROSSOVER OPERATORS:
{crossover_desc}

AVAILABLE MUTATION OPERATORS:
{mutation_desc}

YOUR TASK:
Based on the search state above, select the BEST crossover and mutation operators for the current situation.

SELECTION STRATEGY GUIDE:
- **Early exploration** (Gen < 30%): Favor high-disruption operators (uniform crossover, bit_flip/uniform mutation)
- **Mid evolution** (Gen 30-70%): Favor balanced operators (two_point crossover, swap mutation)  
- **Late refinement** (Gen > 70%): Favor low-disruption operators (arithmetic crossover, gaussian mutation)
- **High stagnation** (>20 gens): Favor aggressive operators (uniform crossover, scramble mutation)
- **Low diversity** (<0.3): Favor disruptive operators to increase variety
- **High diversity** (>0.7): Favor exploitative operators to converge

OUTPUT FORMAT (respond with ONLY these 2 lines):
crossover=<operator_key>
mutation=<operator_key>

Example:
crossover=two_point
mutation=swap

Keys must be from: {list(OperatorPool.CROSSOVER_OPERATORS.keys())} and {list(OperatorPool.MUTATION_OPERATORS.keys())}"""

    @staticmethod
    def _parse_operator_selection(text):
        """Parse LLM response to extract operator selections."""
        defaults = {"crossover": "two_point", "mutation": "swap"}
        
        if not text:
            print("[PARSE] No LLM response, using defaults")
            return defaults
        
        result = {}
        
        # Extract crossover operator
        cross_match = re.search(r"crossover\s*[=:]\s*(\w+)", text, re.IGNORECASE)
        if cross_match:
            key = cross_match.group(1).lower()
            if key in OperatorPool.CROSSOVER_OPERATORS:
                result['crossover'] = key
            else:
                print(f"[PARSE] Invalid crossover key '{key}', using default")
                result['crossover'] = defaults['crossover']
        else:
            result['crossover'] = defaults['crossover']
        
        # Extract mutation operator
        mut_match = re.search(r"mutation\s*[=:]\s*(\w+)", text, re.IGNORECASE)
        if mut_match:
            key = mut_match.group(1).lower()
            if key in OperatorPool.MUTATION_OPERATORS:
                result['mutation'] = key
            else:
                print(f"[PARSE] Invalid mutation key '{key}', using default")
                result['mutation'] = defaults['mutation']
        else:
            result['mutation'] = defaults['mutation']
        
        print(f"[PARSE] Selected operators: crossover={result['crossover']}, mutation={result['mutation']}")
        return result
    
    @staticmethod
    def _build_initial_prompt(instance):
        """Build initial prompt for α/β parameters."""
        total_weight = sum(i['w'] for i in instance.items)
        stress = total_weight / instance.capacity if instance.capacity > 0 else 0
        
        profits = [i['p'] for i in instance.items]
        weights = [i['w'] for i in instance.items]
        corr = np.corrcoef(profits, weights)[0,1] if len(profits)>1 and np.std(weights)>0 else 0
        
        return f"""[TTP HEURISTIC CALIBRATION]

Instance: {instance.name}
Cities: {instance.dimension} | Items: {len(instance.items)} | Capacity: {instance.capacity}
Speed: {instance.min_speed}-{instance.max_speed} | Rent: {instance.renting_ratio}

CRITICAL TTP PHYSICS:
velocity = v_max - (weight/capacity) × (v_max - v_min)
→ Heavy items early = SLOW for entire remaining tour
→ Heavy items should be picked LATE (near tour end)

METRICS:
Capacity Stress: {stress:.2f} (>1.0=tight, <0.5=loose)
Profit-Weight Corr: {corr:.2f} (>0.7=heavy valuable, <0.3=independent)

TUNE 4 METRICS (α=importance, β=target):
1. norm_p: Profit (0-1) | β usually 1.0
2. norm_w: Weight (0-1) | β usually 0.0  
3. norm_ratio: P/W ratio | β usually 1.0
4. norm_pos: Position (0=start, 1=end) | β 0.7-1.0 for TTP

STRATEGY:
- High stress → ↑ α₂ (weight) & α₄ (position)
- High corr → ↑ α₃ (ratio)
- ALWAYS weight α₄ (position critical for TTP)

OUTPUT (8 values, no text):
alpha_1=...
beta_1=...
alpha_2=...
beta_2=...
alpha_3=...
beta_3=...
alpha_4=...
beta_4=...

Constraints: sum(α)=1, all in (0,1)"""

    @staticmethod
    def _build_adaptive_prompt(instance, state):
        """Build adaptive prompt for α/β updates."""
        elite_txt = DynamicLLMOracle._analyze_solutions(state['elite_solutions'], instance, "ELITE")
        worst_txt = DynamicLLMOracle._analyze_solutions(state['worst_solutions'], instance, "WORST")
        gap = (state['best_fitness'] - state['avg_fitness']) / max(abs(state['avg_fitness']), 1)
        
        return f"""[ADAPTIVE α/β REFINEMENT - Gen {state['generation']}]

Progress: Gen {state['generation']}/{Config.GENERATIONS} | Best: {state['best_fitness']:.0f} | Avg: {state['avg_fitness']:.0f}
Gap: {gap:.2%} | Stagnation: {state['stagnation_count']}

{elite_txt}

{worst_txt}

QUESTIONS:
1. Position: Elite picks later than worst? → ↑ α₄ and/or β₄
2. Weight: Elite uses less capacity? → ↑ α₂
3. Efficiency: Clear P/W ratio difference? → Adjust α₃
4. Profit: Elite finds higher value? → Adjust α₁

{"⚠️ STAGNATION - shift strategy" if state['stagnation_count']>20 else "✓ Progressing"}

OUTPUT:
alpha_1=... | beta_1=...
alpha_2=... | beta_2=...
alpha_3=... | beta_3=...
alpha_4=... | beta_4=...

Constraints: sum(α)=1, all in (0,1)"""

    @staticmethod
    def _analyze_solutions(solutions, instance, label):
        """Analyze solution set statistics."""
        if not solutions:
            return f"{label}: No data"
        
        weights, profits, positions = [], [], []
        for sol in solutions:
            items = sol['selected_items']
            weights.append(sum(instance.items[i]['w'] for i in items) if items else 0)
            profits.append(sum(instance.items[i]['p'] for i in items) if items else 0)
            pos = [sol['item_positions'][i] for i in items] if items else [0.5]
            positions.append(np.mean(pos))
        
        return f"""{label} ({len(solutions)} samples):
  Items: {np.mean([len(s['selected_items']) for s in solutions]):.1f}
  Weight: {np.mean(weights):.0f}/{instance.capacity} ({np.mean(weights)/instance.capacity*100:.1f}%)
  Profit: {np.mean(profits):.0f}
  Avg Position: {np.mean(positions):.3f} (0=early, 1=late)"""

    @staticmethod
    def _query_groq(prompt, retries=3):
        """Query Groq API with retry logic."""
        if not groq_client:
            print("[WARNING] Groq client not initialized")
            return ""
        
        for attempt in range(retries):
            try:
                completion = groq_client.chat.completions.create(
                    messages=[
                        {"role": "system", "content": "Expert in TTP optimization. Provide numerical responses only."},
                        {"role": "user", "content": prompt}
                    ],
                    model=Config.MODEL_NAME,
                    temperature=0.1,
                    max_tokens=800
                )
                return completion.choices[0].message.content or ""
            except Exception as e:
                print(f"[Groq Error] Attempt {attempt+1}: {e}")
                if attempt < retries-1:
                    time.sleep(2**attempt)
        return ""
    
    @staticmethod
    def _parse_response(text):
        """Parse α/β values from LLM response."""
        defaults_alpha = [0.25, 0.30, 0.25, 0.20]
        defaults_beta = [1.0, 0.0, 1.0, 0.85]
        
        if not text:
            return defaults_alpha, defaults_beta
        
        alphas, betas = [None]*4, [None]*4
        for i in range(1,5):
            a = re.search(fr"alpha[_\s]*{i}[^\d\-.]*([0-9]*\.?[0-9]+)", text, re.I)
            b = re.search(fr"beta[_\s]*{i}[^\d\-.]*([0-9]*\.?[0-9]+)", text, re.I)
            if a:
                try:
                    alphas[i-1] = float(a.group(1))
                except:
                    pass
            if b:
                try:
                    betas[i-1] = float(b.group(1))
                except:
                    pass
        
        alphas = [a if a else d for a,d in zip(alphas, defaults_alpha)]
        betas = [b if b else d for b,d in zip(betas, defaults_beta)]
        
        total = sum(alphas)
        if total > 0:
            alphas = [x/total for x in alphas]
        alphas = [max(0.01, min(0.99, a)) for a in alphas]
        betas = [max(0.0, min(1.0, b)) for b in betas]
        
        print(f"[PARSE] α={[f'{a:.3f}' for a in alphas]}, β={[f'{b:.3f}' for b in betas]}")
        return alphas, betas


class TTPInstance:
    """TTP Instance loader."""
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
                p = l.replace('\t',' ').split()
                self.nodes.append((float(p[1]), float(p[2])))
            elif section == "ITEMS":
                p = l.replace('\t',' ').split()
                self.items.append({'id':int(p[0]), 'p':float(p[1]), 'w':float(p[2]), 'n':int(p[3])})

    def _precompute_dists(self):
        coords = np.array(self.nodes)
        self.dists = np.zeros((self.dimension+1, self.dimension+1))
        for i in range(self.dimension):
            for j in range(i+1, self.dimension):
                d = np.sqrt(np.sum((coords[i]-coords[j])**2))
                self.dists[i+1][j+1] = self.dists[j+1][i+1] = math.ceil(d)


class TourOptimizer:
    """2-Opt TSP tour optimizer."""
    @staticmethod
    def run_2opt(instance):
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


class GeneticOperators:
    """🆕 Implementation of all genetic operators."""
    
    @staticmethod
    def crossover(p1, p2, operator_type):
        """Perform crossover using specified operator."""
        n = len(p1)
        
        if operator_type == "single_point":
            point = np.random.randint(1, n)
            c1 = np.concatenate([p1[:point], p2[point:]])
            c2 = np.concatenate([p2[:point], p1[point:]])
            return c1, c2
            
        elif operator_type == "two_point":
            points = sorted(np.random.choice(range(1, n), 2, replace=False))
            c1 = np.concatenate([p1[:points[0]], p2[points[0]:points[1]], p1[points[1]:]])
            c2 = np.concatenate([p2[:points[0]], p1[points[0]:points[1]], p2[points[1]:]])
            return c1, c2
            
        elif operator_type == "uniform":
            mask = np.random.rand(n) < 0.5
            c1 = np.where(mask, p1, p2)
            c2 = np.where(mask, p2, p1)
            return c1, c2
            
        elif operator_type == "arithmetic":
            alpha = np.random.rand()
            c1 = alpha * p1 + (1 - alpha) * p2
            c2 = (1 - alpha) * p1 + alpha * p2
            return c1, c2
            
        else:  # Default to two_point
            return GeneticOperators.crossover(p1, p2, "two_point")
    
    @staticmethod
    def mutate(chromosome, operator_type, mutation_rate=0.1):
        """Perform mutation using specified operator."""
        n = len(chromosome)
        mutated = chromosome.copy()
        
        if operator_type == "bit_flip":
            mask = np.random.rand(n) < mutation_rate
            mutated[mask] = 1 - mutated[mask]
            
        elif operator_type == "uniform":
            mask = np.random.rand(n) < mutation_rate
            mutated[mask] = np.random.rand(np.sum(mask))
            
        elif operator_type == "gaussian":
            mask = np.random.rand(n) < mutation_rate
            noise = np.random.normal(0, 0.1, np.sum(mask))
            mutated[mask] = np.clip(mutated[mask] + noise, 0, 1)
            
        elif operator_type == "swap":
            if n >= 2:
                idx = np.random.choice(n, size=min(2, max(1, int(n*mutation_rate))), replace=False)
                if len(idx) >= 2:
                    mutated[idx[0]], mutated[idx[1]] = mutated[idx[1]], mutated[idx[0]]
                    
        elif operator_type == "scramble":
            if n >= 2:
                start = np.random.randint(0, n-1)
                end = np.random.randint(start+1, n)
                segment = mutated[start:end].copy()
                np.random.shuffle(segment)
                mutated[start:end] = segment
                
        else:  # Default to gaussian
            return GeneticOperators.mutate(chromosome, "gaussian", mutation_rate)
        
        return mutated


class DynamicBRKGA:
    """🆕 Enhanced BRKGA with LLM-guided operator selection."""
    
    def __init__(self, inst, tour, initial_bias, pop_size=50):
        self.inst, self.tour, self.bias_vector = inst, tour, initial_bias
        self.pop_size, self.n = pop_size, len(inst.items)
        self.item_node_map = np.array([i['n'] for i in inst.items])
        self.item_w = np.array([i['w'] for i in inst.items])
        self.item_p = np.array([i['p'] for i in inst.items])
        self.pop = np.random.rand(pop_size, self.n)
        self.experience_pool = ExperiencePool(Config.EXPERIENCE_POOL_SIZE)
        self.item_positions = self._compute_item_positions()
        
        # 🆕 Default operators
        self.current_crossover = "two_point"
        self.current_mutation = "swap"
    
    def _compute_item_positions(self):
        """Compute normalized position of each item in tour."""
        positions = np.zeros(self.n)
        for idx, item in enumerate(self.inst.items):
            try:
                pos = self.tour.index(item['n'])
                positions[idx] = pos / max(1, len(self.tour)-1)
            except ValueError:
                positions[idx] = 0.5
        return positions
    
    def decode(self, chrom):
        """Decode chromosome to solution."""
        biased = chrom * self.bias_vector
        indices = np.argsort(biased)[::-1]
        selected, selected_idx = np.zeros(self.n, dtype=bool), []
        cur_w, prof = 0, 0
        
        for idx in indices:
            w = self.item_w[idx]
            if cur_w + w <= self.inst.capacity:
                selected[idx] = True
                selected_idx.append(idx)
                cur_w += w
                prof += self.item_p[idx]
        
        node_loads = np.zeros(self.inst.dimension + 2)
        np.add.at(node_loads, self.item_node_map[selected], self.item_w[selected])
        
        time_cost, current_load = 0, 0
        vmax, vmin, cap = self.inst.max_speed, self.inst.min_speed, self.inst.capacity
        const = (vmax - vmin) / cap
        
        for i in range(len(self.tour)-1):
            u, v = self.tour[i], self.tour[i+1]
            current_load += node_loads[u]
            if current_load > cap:
                current_load = cap
            speed = max(vmin, vmax - current_load*const)
            time_cost += self.inst.dists[u][v] / speed
        
        return prof - time_cost*self.inst.renting_ratio, selected_idx
    
    def _calculate_diversity(self, pop):
        """Calculate population diversity score."""
        if len(pop) < 2:
            return 0.5
        distances = []
        for i in range(min(10, len(pop))):
            for j in range(i+1, min(10, len(pop))):
                dist = np.mean(np.abs(pop[i] - pop[j]))
                distances.append(dist)
        return np.mean(distances) if distances else 0.5
    
    def evolve(self, gens, desc="Evolving", use_dynamic_llm=False, use_operator_selection=False):
        """🆕 Main evolution loop with operator selection."""
        hist, elite_n = [], int(Config.ELITE_PCT * self.pop_size)
        best_fitness, stagnation_counter = -float('inf'), 0
        t0, prev_best = time.time(), -float('inf')
        
        pbar = tqdm(range(gens), desc=desc, leave=False)
        
        for gen in pbar:
            # ============================================
            # EVALUATION PHASE
            # ============================================
            results = [self.decode(p) for p in self.pop]
            fits = np.array([r[0] for r in results])
            rank = np.argsort(fits)[::-1]
            self.pop, fits = self.pop[rank], fits[rank]
            results = [results[i] for i in rank]
            
            current_best = fits[0]
            hist.append(current_best)
            
            # ============================================
            # EXPERIENCE POOL UPDATE
            # ============================================
            for i in range(min(5, elite_n)):
                self.experience_pool.add(fits[i], self.pop[i])
            
            # ============================================
            # STAGNATION CHECK
            # ============================================
            if current_best > best_fitness + 1e-4:
                best_fitness = current_best
                stagnation_counter = 0
                pbar.set_description(f"{desc} | Best: {best_fitness:,.0f}")
            else:
                stagnation_counter += 1
            
            if stagnation_counter >= Config.STAGNATION_LIMIT:
                print(f"\n[STOP] Stagnation at Gen {gen}")
                break
            
            # ============================================
            # OPERATOR SELECTION (LLM-GUIDED)
            # ============================================
            if use_operator_selection and gen > 0 and gen % Config.OPERATOR_QUERY_INTERVAL == 0:
                print(f"\n[Gen {gen}] Querying LLM for operator selection...")
                diversity = self._calculate_diversity(self.pop)
                improvement = (current_best - prev_best) / max(abs(prev_best), 1) if prev_best > -float('inf') else 0
                
                state = {
                    'generation': gen,
                    'best_fitness': current_best,
                    'avg_fitness': np.mean(fits),
                    'stagnation_count': stagnation_counter,
                    'diversity_score': diversity,
                    'improvement_rate': improvement
                }
                
                operators = DynamicLLMOracle.select_operators(self.inst, state)
                self.current_crossover = operators['crossover']
                self.current_mutation = operators['mutation']
                print(f"[Gen {gen}] Using: {self.current_crossover} crossover, {self.current_mutation} mutation")
            
            prev_best = current_best
            
            # ============================================
            # α/β PARAMETER UPDATE (LLM-GUIDED)
            # ============================================
            if use_dynamic_llm and gen > 0 and gen % Config.LLM_QUERY_INTERVAL == 0:
                print(f"\n[Gen {gen}] Querying LLM for α/β parameters...")
                state = self._prepare_search_state(gen, fits, results, stagnation_counter)
                new_alphas, new_betas = DynamicLLMOracle.get_adaptive_parameters(self.inst, state)
                self.bias_vector = calculate_bias_vector(self.inst, self.tour, new_alphas, new_betas)
                print(f"[Gen {gen}] Bias vector updated")
            
            # ============================================
            # OFFSPRING GENERATION - FIXED
            # ============================================
            new_pop = []
            
            # Step 1: Keep elite solutions
            for i in range(elite_n):
                new_pop.append(self.pop[i].copy())
            
            # Step 2: Experience replay (inject historical elites)
            if self.experience_pool.solutions and len(new_pop) < self.pop_size:
                n_replay = min(
                    int(Config.EXPERIENCE_REPLAY_RATE * self.pop_size),
                    self.pop_size - len(new_pop)
                )
                if n_replay > 0:
                    replayed = self.experience_pool.get_random_elite(n_replay)
                    new_pop.extend(replayed)
            
            # Step 3: Crossover to fill remaining slots
            while len(new_pop) < self.pop_size:
                # Select parents
                p1 = self.pop[np.random.randint(0, elite_n)]
                p2 = self.pop[np.random.randint(0, self.pop_size)]
                
                # Perform crossover
                c1, c2 = GeneticOperators.crossover(p1, p2, self.current_crossover)
                
                # Add offspring (check capacity each time)
                if len(new_pop) < self.pop_size:
                    new_pop.append(c1)
                if len(new_pop) < self.pop_size:
                    new_pop.append(c2)
            
            # Step 4: Apply mutation to non-elite individuals
            mutation_rate = 0.1
            for i in range(elite_n, len(new_pop)):
                if np.random.rand() < mutation_rate:
                    new_pop[i] = GeneticOperators.mutate(
                        new_pop[i], 
                        self.current_mutation, 
                        mutation_rate=0.1
                    )
            
            # Step 5: Ensure exact population size and convert to numpy array
            self.pop = np.array(new_pop[:self.pop_size])
            
            # Safety check
            if self.pop.shape[0] != self.pop_size:
                print(f"[WARNING] Population size mismatch: {self.pop.shape[0]} != {self.pop_size}")
                # Pad if needed
                if self.pop.shape[0] < self.pop_size:
                    deficit = self.pop_size - self.pop.shape[0]
                    padding = np.random.rand(deficit, self.n)
                    self.pop = np.vstack([self.pop, padding])
                else:
                    self.pop = self.pop[:self.pop_size]
        
        pbar.close()
        return hist, best_fitness, time.time() - t0
        
    def _prepare_search_state(self, gen, fits, results, stagnation):
        """Package search state for LLM."""
        n = 5
        elite = [{'fitness':fits[i], 'selected_items':results[i][1], 'item_positions':self.item_positions} 
                 for i in range(min(n, len(results)))]
        worst = [{'fitness':fits[i], 'selected_items':results[i][1], 'item_positions':self.item_positions} 
                 for i in range(max(0, len(results)-n), len(results))]
        return {'generation':gen, 'best_fitness':fits[0], 'avg_fitness':np.mean(fits),
                'elite_solutions':elite, 'worst_solutions':worst, 'stagnation_count':stagnation}


def calculate_bias_vector(instance, tour, alphas, betas):
    """Calculate bias vector using α/β parameters."""
    pos_map = {node: i/max(1, len(tour)-1) for i, node in enumerate(tour)}
    max_p = max(i['p'] for i in instance.items)
    max_w = max(i['w'] for i in instance.items)
    min_w = min(i['w'] for i in instance.items)
    
    L = []
    for item in instance.items:
        norm_p = item['p'] / max_p
        norm_w = item['w'] / max_w
        norm_pos = pos_map.get(item['n'], 0.5)
        ratio = (item['p']/item['w']) if item['w']>0 else 0
        max_ratio = (max_p/min_w) if min_w>0 else 1
        norm_ratio = ratio/max_ratio if max_ratio>0 else 0
        
        score = (alphas[0]*(1-abs(betas[0]-norm_p)) + alphas[1]*(1-abs(betas[1]-norm_w)) +
                 alphas[2]*(1-abs(betas[2]-norm_ratio)) + alphas[3]*(1-abs(betas[3]-norm_pos)))
        L.append(1 / (1 + math.exp(-10*(score-0.5))))
    return np.array(L)


def get_bks(filename):
    """Return BKS for benchmark instances."""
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
    """Generate comparison plots."""
    if not results:
        return
    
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
    
    df = pd.DataFrame(rows, columns=["Dataset", "LLM-Ops", "Std", "BKS", "Gap(L)", "Gap(S)"])
    fig, ax = plt.subplots(figsize=(12, len(results)*0.8+1))
    ax.axis('tight'); ax.axis('off')
    table = ax.table(cellText=df.values, colLabels=df.columns, loc='center', cellLoc='center')
    table.scale(1, 1.5)
    for (i,j), cell in table.get_celld().items():
        if i==0:
            cell.set_facecolor('#40466e')
            cell.set_text_props(color='white', weight='bold')
    plt.title("TTP: LLM-Guided Operators vs Standard", weight='bold')
    plt.savefig(Config.TABLE_FILENAME, bbox_inches='tight', dpi=300)
    
    cols = 2
    rows_plot = math.ceil(len(results)/cols)
    fig, axes = plt.subplots(rows_plot, cols, figsize=(14, 4*rows_plot))
    if len(results)==1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    for i, res in enumerate(results):
        ax = axes[i]
        ax.plot(res['dyn_hist'], label="LLM-Ops", color='#d62728', lw=2)
        ax.plot(res['std_hist'], label="Standard", color='#1f77b4', ls='--')
        if res.get('bks'):
            ax.axhline(res['bks'], color='green', linestyle=':', label='BKS', alpha=0.7)
        ax.set_title(res['name'], fontweight='bold')
        ax.grid(True, alpha=0.3)
        if i==0:
            ax.legend()
    
    for j in range(i+1, len(axes)):
        axes[j].axis('off')
    plt.tight_layout()
    plt.savefig(Config.GRID_FILENAME)
    print(f"\n[+] Saved: {Config.TABLE_FILENAME}, {Config.GRID_FILENAME}")


def run_batch(filenames):
    results = []
    print(f"\n>>> BATCH: {len(filenames)} files")
    
    for fname in filenames:
        if not os.path.exists(fname):
            print(f"Skip: {fname}")
            continue
            
        print(f"\n{'='*50}\n{os.path.basename(fname)}\n{'='*50}")
        try:
            inst = TTPInstance(fname)
            bks_val = get_bks(fname)
            tour = TourOptimizer.run_2opt(inst)
            
            # Initial parameters
            alphas, betas = DynamicLLMOracle.get_initial_parameters(inst)
            print(f"α: {[round(x,2) for x in alphas]} | β: {[round(x,2) for x in betas]}")
            
            # 🆕 LLM-GUIDED OPERATOR RUN
            bias_vec = calculate_bias_vector(inst, tour, alphas, betas)
            solver_d = DynamicBRKGA(inst, tour, bias_vec, pop_size=Config.POP_SIZE)
            h_d, s_d, t_d = solver_d.evolve(
                Config.GENERATIONS, 
                "LLM-Ops", 
                use_dynamic_llm=True,
                use_operator_selection=True
            )
            
            # Standard run
            solver_s = DynamicBRKGA(inst, tour, np.ones(len(inst.items)), pop_size=Config.POP_SIZE)
            h_s, s_s, t_s = solver_s.evolve(Config.GENERATIONS, "Standard")
            
            results.append({
                "name": inst.name,
                "bks": bks_val,
                "dyn_score": s_d,
                "dyn_hist": h_d,
                "std_score": s_s,
                "std_hist": h_s
            })
            print(f"LLM-Ops={s_d:,.0f} | Std={s_s:,.0f} | BKS={bks_val}")
            
        except Exception as e:
            print(f"[ERROR] {fname}: {e}")
            import traceback
            traceback.print_exc()
    
    save_plots(results)


if __name__ == "__main__":
    files = [
        r"dataset\a280_n279_bounded-strongly-corr_01.ttp.txt",
        r"dataset\a280_n1395_uncorr-similar-weights_05.ttp.txt",
        # r"dataset\a280_n2790_uncorr_10.ttp.txt",
    ]
    run_batch(files)