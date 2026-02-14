"""
Utility Functions: I/O, Validation, BKS lookup, Solution Export
"""

import os
import csv
import pandas as pd
import numpy as np
from datetime import datetime


# ============================================================================
# FILE UTILITIES
# ============================================================================

_BKS_DF = None

def get_bks(filename, csv_path="bks_instances.csv"):
    """Return Best Known Solution from CSV"""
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


def get_instance_files(root_folder, ext=".ttp"):
    """Recursively collect all TTP instance files"""
    instance_files = []
    for root, _, files in os.walk(root_folder):
        for f in files:
            if f.endswith(ext):
                instance_files.append(os.path.join(root, f))
    return sorted(instance_files)


def get_timestamp():
    """Get current timestamp string"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def init_results_csv(out_dir="results"):
    """Initialize CSV file for results"""
    os.makedirs(out_dir, exist_ok=True)
    timestamp = get_timestamp()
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
    """Append single result to CSV"""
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


# ============================================================================
# SOLUTION EXPORT (NEW FEATURE!)
# ============================================================================

def save_solution_file(instance, individual, objective, runtime, out_dir="results/solutions"):
    """
    Save complete solution to text file
    Includes: tour, packing plan, items by city, BRKGA keys, metrics
    """
    os.makedirs(out_dir, exist_ok=True)
    
    instance_name = os.path.basename(instance.filename).replace(".ttp", "").replace(".txt", "")
    timestamp = get_timestamp()
    filename = os.path.join(out_dir, f"{instance_name}_{timestamp}.txt")
    
    with open(filename, 'w') as f:
        f.write("="*70 + "\n")
        f.write("HGSADC-BRKGA-TTP SOLUTION\n")
        f.write("="*70 + "\n\n")
        
        # Instance information
        f.write("[INSTANCE INFORMATION]\n")
        f.write(f"Instance Name: {instance.name}\n")
        f.write(f"Number of Cities: {instance.dimension}\n")
        f.write(f"Number of Items: {instance.n_items}\n")
        f.write(f"Knapsack Capacity: {instance.capacity}\n")
        f.write(f"Min Speed: {instance.min_speed}\n")
        f.write(f"Max Speed: {instance.max_speed}\n")
        f.write(f"Renting Ratio: {instance.renting_ratio}\n\n")
        
        # Solution quality
        f.write("[SOLUTION QUALITY]\n")
        f.write(f"Objective Value: {objective:.2f}\n")
        f.write(f"Profit: {individual.profit:.2f}\n")
        f.write(f"Travel Time: {individual.time_cost:.2f}\n")
        f.write(f"Travel Cost: {individual.time_cost * instance.renting_ratio:.2f}\n")
        f.write(f"Total Weight: {individual.weight:.2f} / {instance.capacity}\n")
        f.write(f"Capacity Utilization: {(individual.weight / instance.capacity * 100):.2f}%\n")
        f.write(f"Items Selected: {len(individual.selected_items)} / {instance.n_items}\n")
        f.write(f"Feasible: {individual.is_feasible}\n")
        f.write(f"Runtime: {runtime:.2f} seconds\n\n")
        
        # Tour section
        f.write("[TOUR]\n")
        f.write(f"Tour length: {len(individual.tour)} cities\n")
        f.write("Tour sequence (city indices):\n")
        
        tour_list = individual.tour.tolist()
        for i in range(0, len(tour_list), 20):
            chunk = tour_list[i:i+20]
            f.write(" ".join(f"{city:4d}" for city in chunk) + "\n")
        f.write("\n")
        
        # Packing plan section
        f.write("[PACKING PLAN]\n")
        f.write(f"Number of items selected: {len(individual.selected_items)}\n")
        f.write("Selected items (format: item_id | profit | weight | assigned_city):\n")
        f.write("-" * 70 + "\n")
        
        items_by_city = {}
        for item_idx in individual.selected_items:
            city = instance.item_nodes[item_idx]
            if city not in items_by_city:
                items_by_city[city] = []
            items_by_city[city].append(item_idx)
        
        total_profit = 0
        total_weight = 0
        
        for city in sorted(items_by_city.keys()):
            f.write(f"\nCity {city}:\n")
            for item_idx in items_by_city[city]:
                profit = instance.item_profits[item_idx]
                weight = instance.item_weights[item_idx]
                f.write(f"  Item {item_idx:5d} | Profit: {profit:8.2f} | Weight: {weight:8.2f}\n")
                total_profit += profit
                total_weight += weight
        
        f.write("-" * 70 + "\n")
        f.write(f"Total Profit: {total_profit:.2f}\n")
        f.write(f"Total Weight: {total_weight:.2f}\n\n")
        
        # BRKGA keys
        f.write("[BRKGA RANDOM KEYS]\n")
        f.write("Random keys for packing (values in [0,1]):\n")
        keys_list = individual.pack_keys.tolist()
        for i in range(0, len(keys_list), 10):
            chunk = keys_list[i:i+10]
            f.write(" ".join(f"{key:.6f}" for key in chunk) + "\n")
        f.write("\n")
        
        f.write("="*70 + "\n")
        f.write("END OF SOLUTION FILE\n")
        f.write("="*70 + "\n")
    
    return filename


# ============================================================================
# VALIDATION
# ============================================================================

def validate_solution(instance, individual, bias_vector, tol=1e-6):
    """Validate TTP solution"""
    tour = individual.tour
    pack_keys = individual.pack_keys
    n = instance.dimension
    C = instance.capacity

    # Tour validation
    assert len(tour) == n, "Tour length incorrect"
    assert set(tour) == set(range(1, n + 1)), "Tour is not a valid permutation"

    # Packing validation
    pos_map = {city: i / (n - 1) for i, city in enumerate(tour)}
    item_positions = np.array([pos_map[instance.item_nodes[i]] for i in range(instance.n_items)])
    position_factor = 1.0 + 0.15 * (item_positions - 0.5)
    biased_values = pack_keys * bias_vector.bias * position_factor
    order = np.argsort(-biased_values)

    selected = []
    total_weight = 0.0

    for idx in order:
        w = instance.item_weights[idx]
        if total_weight + w <= C + tol:
            selected.append(idx)
            total_weight += w

    selected = np.array(selected, dtype=int)
    
    assert total_weight <= C + tol, f"Capacity violated: {total_weight} > {C}"

    # Time cost validation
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
        current_load = min(C, current_load + node_loads[u])
        speed = max(vmin, vmax - current_load * speed_const)
        time_cost += instance.dists[u][v] / speed

    # Fitness validation
    profit = instance.item_profits[selected].sum() if len(selected) else 0.0
    fitness = profit - instance.renting_ratio * time_cost

    assert abs(fitness - individual.fitness) < tol, (
        f"Fitness mismatch! Solver: {individual.fitness}, Recalc: {fitness}"
    )

    return {
        "valid": True,
        "profit": profit,
        "weight": total_weight,
        "time": time_cost,
        "fitness": fitness,
        "n_items": len(selected)
    }
