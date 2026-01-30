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
    ELITE_PCT = 0.10
    STAGNATION_LIMIT = 150
    
    # LLM Operator Selection Parameters
    LLM_QUERY_INTERVAL = 50  # Query LLM every K generations for operator selection
    
    # Experience Pool
    EXPERIENCE_POOL_SIZE = 40
    EXPERIENCE_REPLAY_RATE = 0.08
    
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


class CrossoverOperators:
    """Library of crossover operators for BRKGA"""
    
    @staticmethod
    def parameterized_uniform(p1, p2, elite_bias=0.7):
        """Parameterized uniform crossover with elite bias"""
        mask = np.random.rand(len(p1)) < elite_bias
        child = np.where(mask, p1, p2)
        return child
    
    @staticmethod
    def arithmetic_blend(p1, p2):
        """Arithmetic crossover with random blending"""
        alpha = np.random.rand()
        child = alpha * p1 + (1 - alpha) * p2
        return child
    
    @staticmethod
    def simulated_binary(p1, p2, eta=2):
        """Simulated Binary Crossover (SBX) - maintains diversity"""
        u = np.random.rand(len(p1))
        beta = np.where(u <= 0.5,
                       (2 * u) ** (1 / (eta + 1)),
                       (1 / (2 * (1 - u))) ** (1 / (eta + 1)))
        child1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
        child2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
        # Return one child randomly
        return child1 if np.random.rand() < 0.5 else child2
    
    @staticmethod
    def blx_alpha(p1, p2, alpha=0.5):
        """BLX-α crossover - explores beyond parent range"""
        cmin = np.minimum(p1, p2)
        cmax = np.maximum(p1, p2)
        diff = cmax - cmin
        child = np.random.uniform(cmin - alpha * diff, cmax + alpha * diff)
        child = np.clip(child, 0, 1)
        return child
    
    @staticmethod
    def get_info():
        """Return operator descriptions for LLM"""
        return {
            "parameterized_uniform": "Parameterized uniform crossover: Each gene inherited from elite parent with 70% probability. Standard BRKGA operator. Good balance of exploitation and exploration.",
            "arithmetic_blend": "Arithmetic blend: Child is random weighted average of parents. Smooth interpolation, good for converged populations.",
            "simulated_binary": "Simulated Binary Crossover (SBX): Mimics binary crossover behavior in continuous space. Maintains population diversity well.",
            "blx_alpha": "BLX-α crossover: Generates child in extended range beyond parents. Strong exploration, prevents premature convergence."
        }


class MutationOperators:
    """Library of mutation operators for BRKGA"""
    
    @staticmethod
    def random_reset(chrom, rate=0.05):
        """Replace entire chromosome with random values"""
        if np.random.rand() < rate:
            return np.random.rand(len(chrom))
        return chrom
    
    @staticmethod
    def gene_level_reset(chrom, gene_rate=0.15):
        """Reset individual genes with probability"""
        mask = np.random.rand(len(chrom)) < gene_rate
        mutated = chrom.copy()
        mutated[mask] = np.random.rand(np.sum(mask))
        return mutated
    
    @staticmethod
    def gaussian_noise(chrom, sigma=0.1, rate=0.3):
        """Add Gaussian noise to genes"""
        mask = np.random.rand(len(chrom)) < rate
        mutated = chrom.copy()
        noise = np.random.normal(0, sigma, np.sum(mask))
        mutated[mask] += noise
        mutated = np.clip(mutated, 0, 1)
        return mutated
    
    @staticmethod
    def boundary_mutation(chrom, rate=0.1):
        """Set random genes to boundary values (0 or 1)"""
        mask = np.random.rand(len(chrom)) < rate
        mutated = chrom.copy()
        boundaries = np.random.choice([0.0, 1.0], size=np.sum(mask))
        mutated[mask] = boundaries
        return mutated
    
    @staticmethod
    def polynomial_mutation(chrom, eta=20, rate=0.2):
        """Polynomial mutation - self-adaptive"""
        mask = np.random.rand(len(chrom)) < rate
        mutated = chrom.copy()
        
        for i in np.where(mask)[0]:
            u = np.random.rand()
            if u < 0.5:
                delta = (2 * u) ** (1 / (eta + 1)) - 1
            else:
                delta = 1 - (2 * (1 - u)) ** (1 / (eta + 1))
            
            mutated[i] = mutated[i] + delta
            mutated[i] = np.clip(mutated[i], 0, 1)
        
        return mutated
    
    @staticmethod
    def get_info():
        """Return operator descriptions for LLM"""
        return {
            "random_reset": "Random reset: Replace entire chromosome with random values (5% probability). Strong diversification, good for escaping local optima.",
            "gene_level_reset": "Gene-level reset: Reset 15% of genes to random values. Moderate disruption, maintains partial structure.",
            "gaussian_noise": "Gaussian noise: Add small random perturbations to 30% of genes. Fine-tuning operator, good for exploitation.",
            "boundary_mutation": "Boundary mutation: Set 10% of genes to extreme values (0 or 1). Explores boundaries of search space.",
            "polynomial_mutation": "Polynomial mutation: Self-adaptive mutation with controlled distribution. Balanced exploration, respects current values."
        }


class OperatorSelectionLLM:
    """LLM-based adaptive operator selection for BRKGA"""
    
    @staticmethod
    def select_operators(instance, state):
        """Query LLM to select best crossover and mutation operators"""
        prompt = OperatorSelectionLLM._build_operator_prompt(instance, state)
        raw = OperatorSelectionLLM._query_groq(prompt)
        
        print("\n" + "="*60)
        print(f" [OPERATOR SELECTION - Gen {state['generation']}]")
        print("="*60)
        print(raw[:600] + "..." if len(raw) > 600 else raw)
        print("="*60 + "\n")
        
        return OperatorSelectionLLM._parse_operator_response(raw)
    
    @staticmethod
    def _build_operator_prompt(instance, state):
        """Build prompt for operator selection"""
        
        crossover_info = CrossoverOperators.get_info()
        mutation_info = MutationOperators.get_info()
        
        # Format operator info
        crossover_desc = "\n".join([f"  {i+1}. {k}: {v}" for i, (k, v) in enumerate(crossover_info.items())])
        mutation_desc = "\n".join([f"  {i+1}. {k}: {v}" for i, (k, v) in enumerate(mutation_info.items())])
        
        # Compute metrics
        diversity = state.get('diversity', 0.0)
        improvement_rate = state.get('improvement_rate', 0.0)
        convergence_speed = state.get('convergence_speed', 0.0)
        
        fitness_range = state['best_fitness'] - state['worst_fitness']
        fitness_range_normalized = fitness_range / max(abs(state['best_fitness']), 1)
        
        return f"""[TTP BRKGA OPERATOR SELECTION TASK]

You are an expert in evolutionary algorithms, specifically BRKGA (Biased Random-Key Genetic Algorithm). Your task is to select the most appropriate crossover and mutation operators based on the current evolutionary search state.

PROBLEM CONTEXT:
Instance: {instance.name}
- Cities: {instance.dimension}
- Items: {len(instance.items)}
- Capacity: {instance.capacity}
- Problem Type: Traveling Thief Problem (interdependent TSP + Knapsack)

REPRESENTATION:
- Chromosomes are continuous random keys in [0, 1]
- Each gene represents priority of corresponding item
- Decoder: sort by priority, greedy pack until capacity

CURRENT SEARCH STATE (Generation {state['generation']}/{Config.GENERATIONS}):

FITNESS METRICS:
- Best Fitness:    {state['best_fitness']:>12,.2f}
- Average Fitness: {state['avg_fitness']:>12,.2f}
- Worst Fitness:   {state['worst_fitness']:>12,.2f}
- Fitness Range:   {fitness_range:>12,.2f} ({fitness_range_normalized:.1%} of best)

POPULATION DYNAMICS:
- Diversity: {diversity:.4f} (0.0=fully converged, 0.5=maximum diversity for uniform random)
- Stagnation: {state['stagnation_count']} generations without improvement
- Recent Improvement Rate: {improvement_rate:+.3%} (over last 15 gens)
- Convergence Speed: {convergence_speed:.4f} (diversity loss rate)

SEARCH PROGRESS:
- Completion: {(state['generation']/Config.GENERATIONS)*100:.1f}%
- Elite-Average Gap: {((state['best_fitness']-state['avg_fitness'])/max(abs(state['avg_fitness']),1)):.2%}

AVAILABLE CROSSOVER OPERATORS:
{crossover_desc}

AVAILABLE MUTATION OPERATORS:
{mutation_desc}

STRATEGIC DECISION FRAMEWORK:

1. DIVERSITY MANAGEMENT:
   High diversity (>0.25):
     → Population exploring broadly
     → Use EXPLOITATIVE operators: parameterized_uniform (preserves structure), gaussian_noise (fine-tuning)
   
   Medium diversity (0.12-0.25):
     → Balanced exploration-exploitation
     → Use BALANCED operators: simulated_binary, polynomial_mutation
   
   Low diversity (<0.12):
     → CONVERGENCE RISK - population stuck in local region
     → Use EXPLORATIVE operators: blx_alpha (extends search), random_reset/gene_level_reset (inject diversity)

2. STAGNATION RESPONSE:
   No stagnation (<15 gens):
     → Strategy working, maintain current approach or minor adjustment
   
   Moderate stagnation (15-50 gens):
     → Need different search directions
     → Increase exploration: switch to more disruptive operators
   
   Severe stagnation (>50 gens):
     → TRAPPED in local optimum
     → Maximum disruption: blx_alpha + random_reset or gene_level_reset

3. SEARCH PHASE STRATEGY:
   Early Phase (<30% complete):
     → EXPLORATION priority
     → Favor: blx_alpha, simulated_binary + gene_level_reset, polynomial_mutation
   
   Middle Phase (30-70% complete):
     → BALANCE phase
     → Favor: simulated_binary, arithmetic_blend + polynomial_mutation, gaussian_noise
   
   Late Phase (>70% complete):
     → EXPLOITATION priority
     → Favor: parameterized_uniform, arithmetic_blend + gaussian_noise, boundary_mutation

4. IMPROVEMENT RATE ANALYSIS:
   Positive improvement (>0.1%):
     → Current operators effective, keep or refine
   
   Stagnant (-0.1% to +0.1%):
     → Need strategic shift, try different operator combination
   
   Degrading (<-0.1%):
     → Population quality declining, inject diversity urgently

5. FITNESS RANGE INDICATOR:
   Large range (>10% of best):
     → Diverse solution quality, population still exploring
     → Continue current strategy
   
   Small range (<5% of best):
     → Population homogeneous, convergence occurred
     → Need diversity injection regardless of other metrics

CRITICAL CONSIDERATIONS FOR BRKGA:
- Random keys in [0,1] require operators that maintain this range
- High elite bias in BRKGA (elite always survive) accelerates convergence
- Experience replay adds historical good solutions back
- Decoder is deterministic - same keys = same solution
- Must balance: preserving good building blocks vs exploring new regions

YOUR DECISION:
Analyze the current state using the framework above. Select ONE crossover operator and ONE mutation operator that maximizes expected fitness improvement in the next {Config.LLM_QUERY_INTERVAL} generations.

OUTPUT FORMAT (respond with ONLY these 2 lines, nothing else):
crossover=<operator_name>
mutation=<operator_name>

Valid crossover: parameterized_uniform, arithmetic_blend, simulated_binary, blx_alpha
Valid mutation: random_reset, gene_level_reset, gaussian_noise, boundary_mutation, polynomial_mutation

Example output:
crossover=simulated_binary
mutation=polynomial_mutation"""

    @staticmethod
    def _query_groq(prompt, retries=3):
        """Query Groq API"""
        if not groq_client:
            print("[WARNING] Groq client not initialized. Using defaults.")
            return "crossover=parameterized_uniform\nmutation=gene_level_reset"
        
        print(f"[LLM] Querying {Config.MODEL_NAME} for operator selection...")
        
        for attempt in range(retries):
            try:
                completion = groq_client.chat.completions.create(
                    messages=[
                        {
                            "role": "system",
                            "content": "You are an expert in evolutionary algorithms, genetic operators, and BRKGA. Analyze search state carefully and provide optimal operator recommendations. Be concise and output only the requested format."
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    model=Config.MODEL_NAME,
                    temperature=0.15,
                    max_tokens=600
                )
                
                if completion.choices[0].message.content:
                    return completion.choices[0].message.content
                    
            except Exception as e:
                print(f"[LLM ERROR] Attempt {attempt+1}/{retries}: {e}")
                if attempt < retries - 1:
                    wait_time = 2 ** attempt
                    print(f"[LLM] Waiting {wait_time}s before retry...")
                    time.sleep(wait_time)
        
        print("[LLM] All attempts failed. Using default operators.")
        return "crossover=parameterized_uniform\nmutation=gene_level_reset"
    
    @staticmethod
    def _parse_operator_response(text):
        """Parse LLM response to extract operator names"""
        defaults = {
            'crossover': 'parameterized_uniform',
            'mutation': 'gene_level_reset'
        }
        
        if not text:
            print("[PARSE] No LLM response, using defaults")
            return defaults
        
        result = {}
        
        # Extract crossover
        crossover_match = re.search(r"crossover\s*=\s*(\w+)", text, re.IGNORECASE)
        if crossover_match:
            result['crossover'] = crossover_match.group(1).lower()
        else:
            result['crossover'] = defaults['crossover']
        
        # Extract mutation
        mutation_match = re.search(r"mutation\s*=\s*(\w+)", text, re.IGNORECASE)
        if mutation_match:
            result['mutation'] = mutation_match.group(1).lower()
        else:
            result['mutation'] = defaults['mutation']
        
        # Validate operators
        valid_crossovers = ['parameterized_uniform', 'arithmetic_blend', 'simulated_binary', 'blx_alpha']
        valid_mutations = ['random_reset', 'gene_level_reset', 'gaussian_noise', 'boundary_mutation', 'polynomial_mutation']
        
        if result['crossover'] not in valid_crossovers:
            print(f"[PARSE WARNING] Invalid crossover '{result['crossover']}', using default")
            result['crossover'] = defaults['crossover']
        
        if result['mutation'] not in valid_mutations:
            print(f"[PARSE WARNING] Invalid mutation '{result['mutation']}', using default")
            result['mutation'] = defaults['mutation']
        
        print(f"[PARSE] Selected operators: crossover={result['crossover']}, mutation={result['mutation']}")
        
        return result


class TTPInstance:
    """TTP Instance loader"""
    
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


class AdaptiveOperatorBRKGA:
    """BRKGA with LLM-guided adaptive operator selection and experience pooling"""
    
    def __init__(self, inst, tour, pop_size=Config.POP_SIZE):
        self.inst = inst
        self.tour = tour
        self.pop_size = pop_size
        self.n = len(inst.items)
        
        # Pre-compute data for fast decoding
        self.item_node_map = np.array([i['n'] for i in inst.items])
        self.item_w = np.array([i['w'] for i in inst.items])
        self.item_p = np.array([i['p'] for i in inst.items])
        
        # Random-key population (continuous [0,1])
        self.pop = np.random.rand(pop_size, self.n)
        
        # Experience pool
        self.experience_pool = ExperiencePool(Config.EXPERIENCE_POOL_SIZE)
        
        # Current operators (start with BRKGA defaults)
        self.current_crossover = 'parameterized_uniform'
        self.current_mutation = 'gene_level_reset'
        
        # Track fitness history for metrics
        self.fitness_history = []

    def decode(self, chrom):
        """Decode random-key chromosome to TTP solution"""
        # Sort items by chromosome values (priorities)
        indices = np.argsort(chrom)[::-1]
        
        selected_mask = np.zeros(self.n, dtype=bool)
        cur_w, prof = 0, 0
        
        # Greedy packing
        for idx in indices:
            if cur_w + self.item_w[idx] <= self.inst.capacity:
                selected_mask[idx] = True
                cur_w += self.item_w[idx]
                prof += self.item_p[idx]
        
        # TTP physics: compute time cost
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
            
        return prof - (time_cost * self.inst.renting_ratio)

    def apply_crossover(self, p1, p2):
        """Apply current crossover operator"""
        if self.current_crossover == 'parameterized_uniform':
            return CrossoverOperators.parameterized_uniform(p1, p2)
        elif self.current_crossover == 'arithmetic_blend':
            return CrossoverOperators.arithmetic_blend(p1, p2)
        elif self.current_crossover == 'simulated_binary':
            return CrossoverOperators.simulated_binary(p1, p2)
        elif self.current_crossover == 'blx_alpha':
            return CrossoverOperators.blx_alpha(p1, p2)
        else:
            return CrossoverOperators.parameterized_uniform(p1, p2)
    
    def apply_mutation(self, chrom):
        """Apply current mutation operator"""
        if self.current_mutation == 'random_reset':
            return MutationOperators.random_reset(chrom)
        elif self.current_mutation == 'gene_level_reset':
            return MutationOperators.gene_level_reset(chrom)
        elif self.current_mutation == 'gaussian_noise':
            return MutationOperators.gaussian_noise(chrom)
        elif self.current_mutation == 'boundary_mutation':
            return MutationOperators.boundary_mutation(chrom)
        elif self.current_mutation == 'polynomial_mutation':
            return MutationOperators.polynomial_mutation(chrom)
        else:
            return MutationOperators.gene_level_reset(chrom)

    def compute_diversity(self):
        """Compute population diversity (normalized standard deviation)"""
        # For each gene position, compute std across population
        gene_stds = np.std(self.pop, axis=0)
        # Average std across all genes
        avg_std = np.mean(gene_stds)
        # Normalize (uniform random in [0,1] has std = 1/sqrt(12) ≈ 0.289)
        normalized_diversity = avg_std / 0.289
        return normalized_diversity

    def compute_improvement_rate(self, window=15):
        """Compute recent improvement rate"""
        if len(self.fitness_history) < window:
            return 0.0
        
        recent = self.fitness_history[-window:]
        if recent[0] == 0:
            return 0.0
        
        improvement = (recent[-1] - recent[0]) / abs(recent[0])
        return improvement
    
    def compute_convergence_speed(self, window=10):
        """Compute how fast diversity is decreasing"""
        if len(self.fitness_history) < window + 5:
            return 0.0
        
        # Compare diversity from window generations ago to now
        # This is a proxy - we'd need to track diversity history
        # For now, use fitness variance as proxy
        recent_variance = np.var(self.fitness_history[-window:])
        old_variance = np.var(self.fitness_history[-2*window:-window])
        
        if old_variance == 0:
            return 0.0
        
        convergence = (old_variance - recent_variance) / old_variance
        return max(0, convergence)

    def evolve(self, gens, desc="Adaptive BRKGA", use_llm=True):
        hist = []
        elite_n = int(Config.ELITE_PCT * self.pop_size)
        best_fitness = -float("inf")
        stagnation_counter = 0

        pbar = tqdm(range(gens), desc=desc, leave=False)
        
        # Initial evaluation
        fits = np.array([self.decode(c) for c in self.pop])

        for gen in pbar:
            # Sort population by fitness
            order = np.argsort(fits)[::-1]
            self.pop = self.pop[order]
            fits = fits[order]

            hist.append(fits[0])
            self.fitness_history.append(fits[0])

            # Update best and stagnation
            if fits[0] > best_fitness + 1e-4:
                best_fitness = fits[0]
                stagnation_counter = 0
                pbar.set_description(f"{desc} | Best: {best_fitness:,.0f}")
            else:
                stagnation_counter += 1

            # Add elites to experience pool
            for i in range(min(3, elite_n)):
                self.experience_pool.add(fits[i], self.pop[i])

            # LLM-guided operator selection
            if use_llm and gen > 0 and gen % Config.LLM_QUERY_INTERVAL == 0:
                diversity = self.compute_diversity()
                improvement_rate = self.compute_improvement_rate()
                convergence_speed = self.compute_convergence_speed()
                
                state = {
                    'generation': gen,
                    'best_fitness': fits[0],
                    'avg_fitness': np.mean(fits),
                    'worst_fitness': fits[-1],
                    'stagnation_count': stagnation_counter,
                    'diversity': diversity,
                    'improvement_rate': improvement_rate,
                    'convergence_speed': convergence_speed
                }
                
                operators = OperatorSelectionLLM.select_operators(self.inst, state)
                self.current_crossover = operators['crossover']
                self.current_mutation = operators['mutation']
                
                print(f"[UPDATE] Operators → Crossover: {self.current_crossover}, Mutation: {self.current_mutation}")

            # Termination check
            if stagnation_counter >= Config.STAGNATION_LIMIT:
                break

            # Breeding
            new_pop = list(self.pop[:elite_n])

            # Experience replay
            if self.experience_pool.solutions:
                n_replay = int(Config.EXPERIENCE_REPLAY_RATE * self.pop_size)
                replayed = self.experience_pool.get_random_elite(n_replay)
                new_pop.extend(replayed)

            # Generate offspring
            while len(new_pop) < self.pop_size:
                p1 = self.pop[np.random.randint(0, elite_n)]
                p2 = self.pop[np.random.randint(0, self.pop_size)]

                child = self.apply_crossover(p1, p2)
                child = self.apply_mutation(child)
                
                # Ensure chromosome stays in [0,1]
                child = np.clip(child, 0, 1)
                
                new_pop.append(child)

            self.pop = np.array(new_pop[:self.pop_size])
            
            # Evaluate new population
            fits = np.array([self.decode(c) for c in self.pop])

        return hist, best_fitness


class StandardBRKGA:
    """Standard BRKGA baseline (no LLM, fixed operators)"""

    def __init__(self, inst, tour, pop_size=Config.POP_SIZE):
        self.inst = inst
        self.tour = tour
        self.pop_size = pop_size
        self.n = len(inst.items)

        self.item_node_map = np.array([i['n'] for i in inst.items])
        self.item_w = np.array([i['w'] for i in inst.items])
        self.item_p = np.array([i['p'] for i in inst.items])

        # Random-key population
        self.pop = np.random.rand(pop_size, self.n)

    def decode(self, chrom):
        """Decode random-key chromosome"""
        indices = np.argsort(chrom)[::-1]
        
        selected_mask = np.zeros(self.n, dtype=bool)
        cur_w, prof = 0, 0
        
        for idx in indices:
            if cur_w + self.item_w[idx] <= self.inst.capacity:
                selected_mask[idx] = True
                cur_w += self.item_w[idx]
                prof += self.item_p[idx]
        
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
            
        return prof - (time_cost * self.inst.renting_ratio)

    def crossover(self, p1, p2):
        """Fixed parameterized uniform crossover"""
        mask = np.random.rand(len(p1)) < 0.7
        child = np.where(mask, p1, p2)
        return child

    def mutate(self, chrom):
        """Fixed gene-level reset mutation"""
        mask = np.random.rand(len(chrom)) < 0.1
        mutated = chrom.copy()
        mutated[mask] = np.random.rand(np.sum(mask))
        return mutated

    def evolve(self, gens, desc="Standard BRKGA"):
        hist = []
        elite_n = int(Config.ELITE_PCT * self.pop_size)
        best = -float("inf")
        stagnation = 0

        pbar = tqdm(range(gens), desc=desc, leave=False)
        
        fits = np.array([self.decode(c) for c in self.pop])

        for gen in pbar:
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
                child = self.mutate(child)
                child = np.clip(child, 0, 1)
                
                new_pop.append(child)

            self.pop = np.array(new_pop)
            fits = np.array([self.decode(c) for c in self.pop])

        return hist, best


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
            gap_adapt = f"{((bks-r['adaptive_score'])/bks*100):.2f}%"
            gap_std = f"{((bks-r['std_score'])/bks*100):.2f}%"
            bks_str = f"{bks:,.0f}"
        else:
            gap_adapt = gap_std = "-"
            bks_str = "N/A"
        rows.append([r['name'][:20], f"{r['adaptive_score']:,.0f}", f"{r['std_score']:,.0f}", 
                     bks_str, gap_adapt, gap_std])
    
    df = pd.DataFrame(rows, columns=["Dataset", "Adaptive", "Standard", "BKS", "Gap(A)", "Gap(S)"])
    fig, ax = plt.subplots(figsize=(14, len(results)*0.8+1))
    ax.axis('tight'); ax.axis('off')
    table = ax.table(cellText=df.values, colLabels=df.columns, loc='center', cellLoc='center')
    table.scale(1, 1.5)
    for (i,j), cell in table.get_celld().items():
        if i==0: cell.set_facecolor('#40466e'); cell.set_text_props(color='white', weight='bold')
    plt.title("TTP: LLM Adaptive BRKGA vs Standard BRKGA", weight='bold', fontsize=14)
    plt.savefig(Config.TABLE_FILENAME, bbox_inches='tight', dpi=300)
    
    fig, axes = plt.subplots(math.ceil(len(results)/2), 2, figsize=(14, 4*math.ceil(len(results)/2)))
    if len(results) == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
        
    for i, res in enumerate(results):
        ax = axes[i]
        ax.plot(res['adaptive_hist'], label="LLM Adaptive BRKGA", color='#d62728', lw=2)
        ax.plot(res['std_hist'], label="Standard BRKGA", color='#1f77b4', ls='--')
        if res.get('bks'): 
            ax.axhline(res['bks'], color='green', linestyle=':', label='BKS', alpha=0.7)
        ax.set_title(res['name'], fontweight='bold')
        ax.set_xlabel('Generation')
        ax.set_ylabel('Fitness')
        ax.grid(True, alpha=0.3)
        if i==0: ax.legend()
        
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
            
            print(f"Instance: {inst.dimension} cities, {len(inst.items)} items, capacity={inst.capacity}")
            print(f"Tour optimized with 2-Opt: {len(tour)-1} cities")
            
            # Adaptive BRKGA with LLM operator selection
            print("\n[Running Adaptive LLM-BRKGA...]")
            solver_adaptive = AdaptiveOperatorBRKGA(inst, tour, pop_size=Config.POP_SIZE)
            h_adaptive, s_adaptive = solver_adaptive.evolve(Config.GENERATIONS, "Adaptive LLM-BRKGA", use_llm=True)
            
            # Standard BRKGA (baseline)
            print("\n[Running Standard BRKGA Baseline...]")
            solver_std = StandardBRKGA(inst, tour, pop_size=Config.POP_SIZE)
            h_std, s_std = solver_std.evolve(Config.GENERATIONS, "Standard BRKGA")
            
            results.append({
                "name": inst.name,
                "bks": bks_val,
                "adaptive_score": s_adaptive,
                "adaptive_hist": h_adaptive,
                "std_score": s_std,
                "std_hist": h_std
            })

            print(f"\n{'='*50}")
            print(f"FINAL RESULTS: {inst.name}")
            print(f"{'='*50}")
            print(f"LLM Adaptive BRKGA: {s_adaptive:>12,.0f}")
            print(f"Standard BRKGA:     {s_std:>12,.0f}")
            print(f"BKS:                {bks_val:>12,.0f}" if bks_val else "BKS: N/A")
            if bks_val:
                gap_adaptive = ((bks_val - s_adaptive) / bks_val) * 100
                gap_std = ((bks_val - s_std) / bks_val) * 100
                improvement = ((s_adaptive - s_std) / abs(s_std)) * 100
                print(f"Gap (Adaptive):     {gap_adaptive:>12.2f}%")
                print(f"Gap (Standard):     {gap_std:>12.2f}%")
                print(f"Improvement:        {improvement:>12.2f}%")
            print(f"{'='*50}\n")
            
        except Exception as e:
            print(f"[ERROR] {fname}: {e}")
            import traceback
            traceback.print_exc()
    
    save_plots(results)


if __name__ == "__main__":
    files = [
        r"dataset\a280_n279_bounded-strongly-corr_01.ttp.txt",
        # r"dataset\a280_n1395_uncorr-similar-weights_05.ttp.txt",
        # r"dataset\a280_n2790_uncorr_10.ttp.txt",
        # r"dataset\fnl4461_n4460_bounded-strongly-corr_01.ttp.txt",
        # r"dataset\fnl4461_n22300_uncorr-similar-weights_05.ttp.txt",
        # r"dataset\fnl4461_n44600_uncorr_10.ttp.txt",
    ]
    run_batch(files)