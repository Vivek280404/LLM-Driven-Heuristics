import numpy as np
import math
import os
import re
import time
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
from google import genai
from google.genai import types 


class Config:
    
    API_KEY = "" 
    
    MODEL_NAME = "gemini-2.5-flash"
    
    POP_SIZE = 250
    GENERATIONS = 500
    ELITE_PCT = 0.25
    STAGNATION_LIMIT = 100
    # Output Files
    TABLE_FILENAME = "research_comparison_table.png"
    GRID_FILENAME = "batch_convergence_grid.png"

# Initialize Client safely
if Config.API_KEY == "":
    print("---------------------------------------------------------")
    print("[CRITICAL WARNING] You must paste your API Key in line 16!")
    print("---------------------------------------------------------")
    client = None
else:
    client = genai.Client(api_key=Config.API_KEY)


class LLMOracle:
    @staticmethod
    def get_physics_parameters(instance):
        """
        Constructs the Physics-Aware prompt and parses Alphas/Betas.
        [CHANGE] Now accepts the full 'instance' object to calculate stats.
        """
        total_item_weight = sum(i['w'] for i in instance.items)
        

        capacity_stress = total_item_weight / instance.capacity if instance.capacity > 0 else 0
        
        profits = [i['p'] for i in instance.items]
        weights = [i['w'] for i in instance.items]
        
        if len(profits) > 1 and np.std(weights) > 0:
            correlation = np.corrcoef(profits, weights)[0, 1]
        else:
            correlation = 0.0

        prompt = f"""
        [TASK] Tune TTP Heuristic for file: {instance.name}
        
        [INSTANCE PHYSICS DATA]
        - Capacity Stress: {capacity_stress:.2f}
          (Context: >1.0 is Tight/Dangerous; <0.5 is Loose/Safe)
        - Profit/Weight Correlation: {correlation:.2f}
          (Context: >0.8 means Heavy=Valuable; ~0.0 means Random)
        
        [CRITICAL PHYSICS RULES]
        1. Velocity v = v_max - weight. 
        2. Picking heavy items early slows you down for the WHOLE trip (High penalty).
        3. Heavy items are only safe to pick at the very END of the tour (Pos ~ 1.0).
        4. Light items are generally safer anywhere.
        
        [METRICS TO TUNE]
        1. Norm_P (Profit): Higher is better.
        2. Norm_W (Weight): LOWER IS BETTER.
        3. Norm_Ratio (P/W): Higher is better.
        4. Norm_Pos (Position): 0.0=Start, 1.0=End.
        
        [OUTPUT INSTRUCTION]
        Based on the [INSTANCE PHYSICS DATA], assign:
        - Alpha (Importance 0.0-1.0): How much should we care about this metric?
        - Beta (Ideal Target 0.0-1.0): What is the perfect value?
        
        Strategy Guide:
        - If Stress is High (>1.0): Increase Alpha for Weight and Position.
        - If Correlation is Low (<0.2): Rely on Ratio, not just Profit.
        
        Format strictly: 
        alpha_1=... beta_1=... 
        alpha_2=... beta_2=... 
        alpha_3=... beta_3=... 
        alpha_4=... beta_4=... 
        """
        
        raw_text = LLMOracle._query_gemini(prompt)
        
        print("\n" + "="*40)
        print(f" [LLM RAW RESPONSE FOR {instance.name}] ")
        print(f" (Stress: {capacity_stress:.2f}, Corr: {correlation:.2f})")
        print("="*40)
        print(raw_text)
        print("="*40 + "\n")
        
        return LLMOracle._parse_response(raw_text)

    @staticmethod
    def _query_gemini(prompt, retries=3):
        if not client: return ""
        gen_config = types.GenerateContentConfig(temperature=0)
        print(f"\n[LLM] Querying {Config.MODEL_NAME} for parameters...")
        for attempt in range(retries):
            try:
                response = client.models.generate_content(
                    model=Config.MODEL_NAME, contents=prompt, config=gen_config
                )
                if response.text: return response.text
            except Exception as e:
                if "503" in str(e) or "429" in str(e):
                    time.sleep(5 * (attempt + 1))
                else:
                    print(f"[LLM ERROR] {e}"); break
        return ""

    @staticmethod
    def _parse_response(text):
        defaults_alpha = [0.2, 0.6, 0.0, 0.2] 
        defaults_beta  = [1.0, 0.0, 1.0, 1.0]
        if not text: return defaults_alpha, defaults_beta

        alphas = [None] * 4
        betas = [None] * 4
        for i in range(1, 5):
            a_match = re.search(fr"alpha_?{i}[^0-9\-]*([\d\.]+)", text, re.IGNORECASE)
            b_match = re.search(fr"beta_?{i}[^0-9\-]*([\d\.]+)", text, re.IGNORECASE)
            if a_match: alphas[i-1] = float(a_match.group(1))
            if b_match: betas[i-1] = float(b_match.group(1))
        
        final_alphas = [a if a is not None else d for a, d in zip(alphas, defaults_alpha)]
        final_betas  = [b if b is not None else d for b, d in zip(betas, defaults_beta)]
        total = sum(final_alphas)
        if total > 0: final_alphas = [x/total for x in final_alphas]
        return final_alphas, final_betas


class TTPInstance:
    def __init__(self, filename):
        self.name = os.path.basename(filename)
        self.nodes, self.items = [], []
        self._load(filename)
        self._precompute_dists()

    def _load(self, filename):
        with open(filename, 'r') as f: lines = f.readlines()
        section = ""
        for line in lines:
            l = line.strip()
            if not l: continue
            
            # Header
            if l.startswith("DIMENSION"): self.dimension = int(l.split(":")[1])
            elif l.startswith("CAPACITY"): self.capacity = int(l.split(":")[1])
            elif l.startswith("MIN SPEED"): self.min_speed = float(l.split(":")[1])
            elif l.startswith("MAX SPEED"): self.max_speed = float(l.split(":")[1])
            elif l.startswith("RENTING RATIO"): self.renting_ratio = float(l.split(":")[1])
            elif l.startswith("NODE_COORD_SECTION"): section = "NODES"
            elif l.startswith("ITEMS SECTION"): section = "ITEMS"
            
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
    @staticmethod
    def run_2opt(instance):
        """Standard 2-Opt: Crucial for reducing travel rent baseline."""
        # 1. NN
        nodes = set(range(1, instance.dimension + 1))
        curr = 1; tour = [1]; nodes.remove(1)
        while nodes:
            nxt = min(nodes, key=lambda x: instance.dists[curr][x])
            tour.append(nxt); nodes.remove(nxt); curr = nxt
        tour.append(1)
        
        # 2. 2-Opt
        improved = True
        while improved:
            improved = False
            for i in range(1, len(tour) - 2):
                for j in range(i + 1, len(tour) - 1):
                    if j - i == 1: continue
                    d1 = instance.dists[tour[i-1]][tour[i]] + instance.dists[tour[j]][tour[j+1]]
                    d2 = instance.dists[tour[i-1]][tour[j]] + instance.dists[tour[i]][tour[j+1]]
                    if d1 > d2:
                        tour[i:j+1] = reversed(tour[i:j+1])
                        improved = True
        return tour

class BRKGA:
    def __init__(self, inst, tour, bias_vector, pop_size=50):
        self.inst = inst; self.tour = tour; self.bias_vector = bias_vector
        self.pop_size = pop_size
        self.n = len(inst.items)
        self.pop = np.random.rand(pop_size, self.n)
        self.item_node_map = np.array([i['n'] for i in inst.items])
        self.item_w = np.array([i['w'] for i in inst.items])
        self.item_p = np.array([i['p'] for i in inst.items])

    def decode(self, chrom):
        biased = chrom * self.bias_vector 
        indices = np.argsort(biased)[::-1]
        
        selected = np.zeros(self.n, dtype=bool)
        cur_w = 0; prof = 0
        for idx in indices:
            w = self.item_w[idx]
            if cur_w + w <= self.inst.capacity:
                selected[idx] = True; cur_w += w; prof += self.item_p[idx]

        node_loads = np.zeros(self.inst.dimension + 2)
        np.add.at(node_loads, self.item_node_map[selected], self.item_w[selected])
        
        time_cost = 0; current_load = 0
        vmax, vmin, cap = self.inst.max_speed, self.inst.min_speed, self.inst.capacity
        const = (vmax - vmin) / cap
        
        for i in range(len(self.tour)-1):
            u = self.tour[i]; v = self.tour[i+1]
            dist = self.inst.dists[u][v]
            
            current_load += node_loads[u]
            if current_load > cap: current_load = cap
            
            speed = vmax - (current_load * const)
            if speed < vmin: speed = vmin
            time_cost += dist / speed
            
        return prof - (time_cost * self.inst.renting_ratio)

    def evolve(self, gens, desc="Evolving"):
        hist = []
        elite_n = int(Config.ELITE_PCT * self.pop_size)
        t0 = time.time()
        
        best_fitness = -float('inf')
        stagnation_counter = 0
        
        pbar = tqdm(range(gens), desc=desc, leave=False)
        
        for gen in pbar:
            # 1. Decode & Evaluate
            fits = np.array([self.decode(p) for p in self.pop])
            
            # 2. Sort (High to Low)
            rank = np.argsort(fits)[::-1]
            self.pop = self.pop[rank]
            current_best_score = fits[rank][0]
            
            # 3. Store History
            hist.append(current_best_score)
            
            if current_best_score > best_fitness + 1e-4:
                best_fitness = current_best_score
                stagnation_counter = 0  # Reset counter
                pbar.set_description(f"{desc} | Best: {best_fitness:,.0f}")
            else:
                stagnation_counter += 1
                
            # TERMINATION CHECK
            if stagnation_counter >= Config.STAGNATION_LIMIT:
                print(f"\n[STOP] Stagnation reached at Gen {gen}. No improvement for {Config.STAGNATION_LIMIT} gens.")
                break
            # ------------------------

            new_pop = list(self.pop[:elite_n]) # Keep Elites
            
            while len(new_pop) < self.pop_size:
                
                p1 = self.pop[np.random.randint(0, elite_n)]
                p2 = self.pop[np.random.randint(0, self.pop_size)]
                
                
                mask = np.random.rand(self.n) < 0.7
                child = np.where(mask, p1, p2)
                
                if np.random.rand() < 0.01: 
                    child = np.random.rand(self.n)
                    
                new_pop.append(child)
            
            self.pop = np.array(new_pop)
            
        return hist, best_fitness, time.time() - t0


def calculate_bias_vector(instance, tour, alphas, betas):
    """
    Implements the WINNING SIGMOID SCORING LOGIC.
    """
    pos_map = {node: i/len(tour) for i, node in enumerate(tour)}
    feats = []
    max_p = max(i['p'] for i in instance.items)
    max_w = max(i['w'] for i in instance.items)
    
    for item in instance.items:
        feats.append({
            'norm_p': item['p'] / max_p,
            'norm_w': item['w'] / max_w,
            'norm_pos': pos_map.get(item['n'], 0)
        })

    L = []
    min_w = min(f['norm_w'] for f in feats) if feats else 1.0
    
    for f in feats:
        ratio = (f['norm_p']/f['norm_w']) if f['norm_w'] > 0 else 0
        norm_ratio = ratio / (1/min_w if min_w > 0 else 1)
        
        score = (
            alphas[0] * (1 - abs(betas[0] - f['norm_p'])) +
            alphas[1] * (1 - abs(betas[1] - f['norm_w'])) +
            alphas[2] * (1 - abs(betas[2] - norm_ratio)) +
            alphas[3] * (1 - abs(betas[3] - f['norm_pos']))
        )
        L.append(1 / (1 + math.exp(-10 * (score - 0.5))))
    return np.array(L)

def get_bks(filename):
    """Returns the Best Known Solution for the given instance."""
    fname = os.path.basename(filename).lower()
    bks_db = {
        "a280_n279_bounded-strongly-corr_01": 18049,
        "a280_n1395_uncorr-similar-weights_05": 109221,
        "a280_n2790_uncorr_10": 428117,
        "fnl4461_n4460_bounded-strongly-corr_01": 256591,
        "fnl4461_n44600_uncorr_10" : 6083895,
        "fnl4461_n22300_uncorr-similar-weights_05": 1611342,
    }
    for key, val in bks_db.items():
        if key in fname: return val
    return None


def save_plots(results):
    if not results: return
    
    rows = []
    for r in results:
        bks = r.get('bks')
        
        if bks:
            gap_gemini = f"{((bks - r['llm_score']) / bks * 100):.2f}%"
            gap_std = f"{((bks - r['std_score']) / bks * 100):.2f}%"
            bks_str = f"{bks:,.0f}"
        else:
            gap_gemini = "-"
            gap_std = "-"
            bks_str = "N/A"

        rows.append([
            r['name'][:15], 
            f"{r['llm_score']:,.0f}", 
            f"{r['std_score']:,.0f}", 
            bks_str,
            gap_gemini,
            gap_std
        ])
    
    df = pd.DataFrame(rows, columns=["Dataset", "Gemini", "Std", "BKS", "Gap(G)", "Gap(S)"])
    
    fig, ax = plt.subplots(figsize=(12, len(results)*0.8+1))
    ax.axis('tight'); ax.axis('off')
    table = ax.table(cellText=df.values, colLabels=df.columns, loc='center', cellLoc='center')
    table.scale(1, 1.5)
    
    for (i, j), cell in table.get_celld().items():
        if i == 0: 
            cell.set_facecolor('#40466e')
            cell.set_text_props(color='white', weight='bold')
            
    plt.title("TTP Optimization Results (vs Best Known Solutions)", weight='bold')
    plt.savefig(Config.TABLE_FILENAME, bbox_inches='tight', dpi=300)
    
    cols = 2; rows_plot = math.ceil(len(results)/cols)
    fig, axes = plt.subplots(rows_plot, cols, figsize=(14, 4*rows_plot))
    if len(results)==1: axes=np.array([axes])
    axes=axes.flatten()
    
    for i, res in enumerate(results):
        ax = axes[i]
        ax.plot(res['llm_hist'], label="Gemini", color='#d62728', lw=2)
        ax.plot(res['std_hist'], label="Standard", color='#1f77b4', ls='--')
        
        if res.get('bks'):
            ax.axhline(res['bks'], color='green', linestyle=':', label='BKS', alpha=0.7)
            
        ax.set_title(res['name'], fontweight='bold')
        ax.grid(True, alpha=0.3)
        if i==0: ax.legend()
    
    for j in range(i+1, len(axes)): axes[j].axis('off')
    plt.tight_layout()
    plt.savefig(Config.GRID_FILENAME)
    print(f"\n[+] Saved Plots: {Config.TABLE_FILENAME}, {Config.GRID_FILENAME}")
    
    
    

def run_batch(filenames):
    final_results = []
    print(f"\n>>> BATCH START: {len(filenames)} files")
    
    for fname in filenames:
        if not os.path.exists(fname):
            print(f"Skipping: {fname}"); continue
            
        print(f"\n{'='*50}\nProcessing: {os.path.basename(fname)}\n{'='*50}")
        try:
            inst = TTPInstance(fname)
            bks_val = get_bks(fname)
            
            # 1. Optimize Tour
            tour = TourOptimizer.run_2opt(inst)
            

            alphas, betas = LLMOracle.get_physics_parameters(inst) 
            
            print(f" >> Alphas: {[round(x,2) for x in alphas]}")
            print(f" >> Betas:  {betas}")
            
            # 3. Gemini Run
            bias_vec = calculate_bias_vector(inst, tour, alphas, betas)
            solver_g = BRKGA(inst, tour, bias_vec, pop_size=Config.POP_SIZE)
            h_g, s_g, t_g = solver_g.evolve(Config.GENERATIONS, desc="Gemini Run")
            
            # 4. Standard Run
            solver_s = BRKGA(inst, tour, np.ones(len(inst.items)), pop_size=Config.POP_SIZE)
            h_s, s_s, t_s = solver_s.evolve(Config.GENERATIONS, desc="Std Run")
            
            final_results.append({
                "name": inst.name, 
                "bks": bks_val,
                "llm_score": s_g, "llm_hist": h_g, "llm_time": t_g, 
                "std_score": s_s, "std_hist": h_s
            })
            print(f" -> Result: Gemini={s_g:,.0f} | Std={s_s:,.0f} | BKS={bks_val}")
            
        except Exception as e:
            print(f"[ERROR] {fname}: {e}")
            import traceback; traceback.print_exc()

    save_plots(final_results)
    
    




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