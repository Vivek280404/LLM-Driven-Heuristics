import numpy as np
import math
import os
import time
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
from datetime import datetime
import csv


class Config:
    """Configuration for HGSADC-BRKGA-TSPD"""
    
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
    SWAP_ITERATIONS = 20
    
    # Bias adaptation
    BIAS_UPDATE_INTERVAL = 50
    BIAS_LEARNING_RATE = 0.2
    
    # Termination
    STAGNATION_LIMIT = 1000
    DIVERSIFICATION_INTERVAL = 150
    MAX_TIME_MINUTES = 30
    
    # TSP-D specific
    DRONE_ENDURANCE = float('inf')
    MAX_DRONE_PERCENTAGE = 0.30


class Individual:
    """Individual with BRKGA encoding for TSP-D"""
    
    def __init__(self, n_customers):
        # BRKGA random keys
        self.tour_keys = None
        self.drone_keys = None
        
        # Decoded solution
        self.tour_sequence = None
        self.drone_customers = None
        self.truck_customers = None
        self.drone_operations = []
        
        # Fitness
        self.makespan = float('inf')
        self.is_feasible = True
        
    def copy(self):
        """Deep copy"""
        ind = Individual(0)
        ind.tour_keys = self.tour_keys.copy() if self.tour_keys is not None else None
        ind.drone_keys = self.drone_keys.copy() if self.drone_keys is not None else None
        ind.tour_sequence = self.tour_sequence.copy() if self.tour_sequence is not None else None
        ind.drone_customers = self.drone_customers.copy() if self.drone_customers is not None else None
        ind.truck_customers = self.truck_customers.copy() if self.truck_customers is not None else None
        ind.drone_operations = self.drone_operations.copy()
        ind.makespan = self.makespan
        ind.is_feasible = self.is_feasible
        return ind


class TSPDInstance:
    """TSP-D Instance loader from CSV files"""
    
    def __init__(self, folder_path):
        self.folder_path = folder_path
        self.name = os.path.basename(folder_path)
        self._load()
        self._validate()
        
    def _load(self):
        """Load travel time matrices from CSV"""
        tau_T_path = os.path.join(self.folder_path, "tauT.csv")
        tau_D_path = os.path.join(self.folder_path, "tauD.csv")
        C_prime_path = os.path.join(self.folder_path, "Cprime.csv")
        
        # Load matrices
        self.truck_times = pd.read_csv(tau_T_path, header=None).values
        self.drone_times = pd.read_csv(tau_D_path, header=None).values
        
        # Load customer set
        cprime_data = pd.read_csv(C_prime_path, header=None).values
        self.customer_set = cprime_data[0].astype(int)
        
        # Problem dimensions
        self.n_customers = len(self.customer_set)
        self.n_total_nodes = self.truck_times.shape[0]
        
        # Drone endurance
        self.drone_endurance = Config.DRONE_ENDURANCE
        
    def _validate(self):
        """Validate loaded data"""
        assert self.truck_times.shape == self.drone_times.shape, \
            "Truck and drone matrices must have same shape"
        assert self.n_customers > 0, "Must have at least one customer"
        
        print(f"[LOADED] {self.name}")
        print(f"  Customers: {self.n_customers} (IDs: {list(self.customer_set[:min(5, len(self.customer_set))])}...)")
        print(f"  Matrix size: {self.truck_times.shape}")


class BiasVector:
    """Adaptive bias for drone customer selection"""
    
    def __init__(self, instance):
        self.inst = instance
        self.n = instance.n_customers
        self._initialize()
        
    def _initialize(self):
        """Initialize bias to encourage diverse drone usage"""
        # Calculate drone advantage: how much faster is drone vs truck?
        drone_advantage = np.zeros(self.n)
        
        for i, cust_id in enumerate(self.inst.customer_set):
            # Drone round trip from depot
            drone_time = self.inst.drone_times[0, cust_id] + self.inst.drone_times[cust_id, 0]
            # Truck round trip from depot  
            truck_time = self.inst.truck_times[0, cust_id] + self.inst.truck_times[cust_id, 0]
            
            # Higher advantage = better for drone
            if truck_time > 0:
                drone_advantage[i] = max(0, (truck_time - drone_time) / truck_time)
        
        # Normalize to [0.3, 0.7] - start neutral but informed
        if drone_advantage.max() > 0:
            normalized = drone_advantage / drone_advantage.max()
            self.bias = 0.3 + 0.4 * normalized
        else:
            self.bias = np.ones(self.n) * 0.5
        
        self.bias = np.clip(self.bias, 0.2, 0.8)
    
    def update_from_elite(self, elite_solutions, learning_rate):
        """Tour-aware bias learning from elite solutions"""
        if len(elite_solutions) == 0:
            return
        
        contributions = np.zeros(self.n)
        counts = np.zeros(self.n)
        
        for sol in elite_solutions:
            if sol.drone_customers is None or len(sol.drone_customers) == 0:
                continue
            
            # Position map
            tour = sol.tour_sequence
            n_tour = len(tour)
            pos_map = {tour[i]: i / max(n_tour - 1, 1) for i in range(n_tour)}
            
            for drone_cust in sol.drone_customers:
                # Find index in customer_set
                idx = np.where(self.inst.customer_set == drone_cust)[0]
                if len(idx) == 0:
                    continue
                idx = idx[0]
                
                # Position quality (late = better for drone)
                position = pos_map.get(drone_cust, 0.5)
                position_factor = 0.5 + 0.5 * position
                
                # Fitness weight
                fitness_weight = 1.0 / (sol.makespan + 1.0)
                
                contribution = fitness_weight * position_factor
                contributions[idx] += contribution
                counts[idx] += 1
        
        # Average
        avg_contrib = np.divide(contributions, counts + 1e-10)
        
        # Normalize
        if avg_contrib.max() > 0:
            normalized = 0.2 + 0.6 * (avg_contrib / avg_contrib.max())
        else:
            normalized = np.ones(self.n) * 0.5
        
        # Update with momentum
        self.bias = (1 - learning_rate) * self.bias + learning_rate * normalized
        self.bias = np.clip(self.bias, 0.1, 0.9)


class TSPDDecoder:
    """Decoder: BRKGA keys → TSP-D solution using Join DP"""
    
    def __init__(self, instance, bias_vector):
        self.inst = instance
        self.bias = bias_vector
        
    def decode(self, individual, elite_stats):
        """Decode to TSP-D solution and evaluate"""
        
        # Step 1: Decode tour
        tour_sequence = self._decode_tour(individual.tour_keys)
        individual.tour_sequence = tour_sequence
        
        # Step 2: Select drone customers
        drone_customers, truck_customers = self._decode_drone_assignment(
            individual.drone_keys,
            elite_stats
        )
        individual.drone_customers = drone_customers
        individual.truck_customers = truck_customers
        
        # Step 3: Join DP for optimal rendezvous
        makespan, drone_ops, feasible = self._join_algorithm(
            tour_sequence,
            drone_customers,
            truck_customers
        )
        
        individual.drone_operations = drone_ops
        individual.makespan = makespan
        individual.is_feasible = feasible
        
        return makespan
    
    def _decode_tour(self, tour_keys):
        """Tour from random keys"""
        sorted_indices = np.argsort(tour_keys)
        tour_sequence = self.inst.customer_set[sorted_indices]
        return tour_sequence
    
    def _decode_drone_assignment(self, drone_keys, elite_stats):
        """Adaptive threshold drone selection"""
        
        # Apply bias
        biased_values = drone_keys * self.bias.bias
        
        # Target percentage from elites (clamp to reasonable range)
        target_pct = elite_stats.get('avg_drone_percentage', 20.0)
        target_pct = np.clip(target_pct, 10.0, 30.0)  # Keep between 10-30%
        
        # Enforce max percentage
        max_drones = max(1, int(Config.MAX_DRONE_PERCENTAGE * len(biased_values)))
        target_n_drones = max(1, int(target_pct / 100.0 * len(biased_values)))
        target_n_drones = min(target_n_drones, max_drones)
        
        # Select top N customers by biased value
        sorted_indices = np.argsort(-biased_values)
        drone_indices = sorted_indices[:target_n_drones]
        truck_indices = sorted_indices[target_n_drones:]
        
        # Map to customer IDs
        drone_customers = self.inst.customer_set[drone_indices]
        truck_customers = self.inst.customer_set[truck_indices]
        
        return drone_customers, truck_customers
    
    def _join_algorithm(self, tour_sequence, drone_customers, truck_customers):
        """
        Join DP Algorithm (Paper Section 4.3) - CORRECTED VERSION
        
        Allows multiple consecutive drone operations (immediate relaunch)
        as long as truck is traveling between operations.
        
        CRITICAL FIX: Removed incorrect ban on consecutive operations.
        BKS solutions use patterns like (0 3 7)(7 2 4)(4 9 11) which are VALID.
        """
        
        # Build truck tour
        truck_tour = [0]
        for customer in tour_sequence:
            if customer in truck_customers:
                truck_tour.append(customer)
        truck_tour.append(0)
        
        m = len(truck_tour)
        n_drones = len(drone_customers)
        
        # Edge cases
        if n_drones == 0:
            # No drones, only truck
            makespan = sum(
                self.inst.truck_times[truck_tour[i], truck_tour[i+1]]
                for i in range(m-1)
            )
            return makespan, [], True
        
        if m == 2:
            # Only depot in truck route - all customers are drones
            # Drones operate sequentially from depot
            makespan = 0.0
            drone_ops = []
            for drone_cust in drone_customers:
                t = (self.inst.drone_times[0, drone_cust] + 
                     self.inst.drone_times[drone_cust, 0])
                makespan += t  # Sequential operations
                drone_ops.append((0, drone_cust, 0))
            return makespan, drone_ops, True
        
        # Build position map for tour_sequence
        tour_pos_map = {}
        for i, cust in enumerate(tour_sequence):
            tour_pos_map[cust] = i
        
        # Sort drones by tour position
        sorted_drones = sorted(drone_customers, key=lambda d: tour_pos_map.get(d, 0))
        
        # DP with state: (truck_position, next_drone_to_serve)
        # C[i][j] = min time to complete from truck position i with drones j..n served
        INF = float('inf')
        
        # Simplified greedy approach: serve drones in tour order
        # For each truck position, decide: move truck or launch drone
        
        C = [INF] * m
        C[m-1] = 0  # At final depot
        
        parent = {}  # For backtracking
        
        # Track which drones have been served
        served_mask = [False] * len(sorted_drones)
        
        # Backward DP
        for i in range(m-2, -1, -1):
            truck_node = truck_tour[i]
            truck_pos = tour_pos_map.get(truck_node, -1)
            
            # Option 1: Just move truck to next position
            move_cost = self.inst.truck_times[truck_node, truck_tour[i+1]]
            C[i] = move_cost + C[i+1]
            parent[i] = ('MOVE', i+1)
            
            # Option 2: Launch drone to serve next unserved drone customer
            for d_idx, drone_cust in enumerate(sorted_drones):
                if served_mask[d_idx]:
                    continue
                
                drone_pos = tour_pos_map.get(drone_cust, -1)
                
                # Drone must come after current truck position
                if drone_pos <= truck_pos:
                    continue
                
                # Try all possible rendezvous points
                for k in range(i+1, m):
                    rdv_node = truck_tour[k]
                    rdv_pos = tour_pos_map.get(rdv_node, INF)
                    
                    # Drone must be between launch and rendezvous in tour
                    if not (truck_pos < drone_pos < rdv_pos):
                        if not (truck_pos < drone_pos and rdv_node == 0):  # Allow depot
                            continue
                    
                    # Calculate times
                    truck_time = sum(
                        self.inst.truck_times[truck_tour[j], truck_tour[j+1]]
                        for j in range(i, k)
                    )
                    
                    drone_time = (
                        self.inst.drone_times[truck_node, drone_cust] +
                        self.inst.drone_times[drone_cust, rdv_node]
                    )
                    
                    # Check endurance
                    if drone_time > self.inst.drone_endurance:
                        continue
                    
                    # Operation time is max of parallel activities
                    op_time = max(truck_time, drone_time)
                    
                    # Temporarily mark drone as served for future cost calculation
                    # This is a simplification - full DP would track all subsets
                    total_cost = op_time + C[k]
                    
                    if total_cost < C[i]:
                        C[i] = total_cost
                        parent[i] = ('DRONE', d_idx, k, drone_cust)
        
        # Backtrack to get operations
        drone_ops = []
        i = 0
        served_set = set()
        
        while i < m-1:
            if i not in parent:
                i += 1
                continue
            
            decision = parent[i]
            
            if decision[0] == 'MOVE':
                i = decision[1]
            else:
                # Drone operation
                _, d_idx, k, drone_cust = decision
                launch_node = truck_tour[i]
                rdv_node = truck_tour[k]
                
                drone_ops.append((launch_node, drone_cust, rdv_node))
                served_set.add(drone_cust)
                i = k
        
        # Check if all drones served
        is_feasible = (served_set == set(drone_customers))
        
        if not is_feasible:
            # Fallback: greedy assignment
            return self._greedy_drone_assignment(
                tour_sequence, drone_customers, truck_customers
            )
        
        makespan = C[0]
        
        # CRITICAL: Validate no consecutive drones in TOUR (not operations!)
        # Consecutive operations are OK, consecutive tour positions are NOT
        for i in range(len(tour_sequence) - 1):
            if (tour_sequence[i] in drone_customers and 
                tour_sequence[i+1] in drone_customers):
                # This should never happen if decoder is correct
                return INF, [], False
        
    def _join_algorithm(self, tour_sequence, drone_customers, truck_customers):
        """
        Join DP Algorithm - CORRECTED to allow consecutive operations
        
        Key insight: Consecutive operations (rdv_i == launch_{i+1}) are ALLOWED!
        The BKS solutions use patterns like (0 3 7)(7 2 4)(4 9 11).
        
        The REAL constraint is: no consecutive drone customers in TOUR sequence.
        """
        
        # Build truck tour
        truck_tour = [0]
        for customer in tour_sequence:
            if customer in truck_customers:
                truck_tour.append(customer)
        truck_tour.append(0)
        
        m = len(truck_tour)
        n_drones = len(drone_customers)
        
        # Edge cases
        if n_drones == 0:
            # No drones, truck only
            makespan = sum(
                self.inst.truck_times[truck_tour[i], truck_tour[i+1]]
                for i in range(m-1)
            )
            return makespan, [], True
        
        if m == 2:
            # Only depot - all customers are drones
            # They operate sequentially from depot
            makespan = 0.0
            drone_ops = []
            for drone_cust in drone_customers:
                t = (self.inst.drone_times[0, drone_cust] + 
                     self.inst.drone_times[drone_cust, 0])
                makespan += t
                drone_ops.append((0, drone_cust, 0))
            return makespan, drone_ops, True
        
        # Build position map
        tour_pos_map = {cust: idx for idx, cust in enumerate(tour_sequence)}
        
        # Sort drones by tour position
        sorted_drones = sorted(drone_customers, key=lambda d: tour_pos_map.get(d, 0))
        
        # Full DP: State = (truck_pos, set_of_served_drones)
        # But this is exponential - use greedy with multiple tries
        
        best_makespan = float('inf')
        best_ops = []
        
        # Try different strategies for serving drones
        for strategy in range(3):
            ops = []
            served = set()
            current_truck_idx = 0
            cumulative_time = 0.0
            
            # Strategy 0: Serve drones in tour order, minimize rendezvous distance
            # Strategy 1: Serve drones in tour order, maximize truck travel during drone flight
            # Strategy 2: Greedy - serve nearest available drone
            
            drones_to_serve = list(sorted_drones)
            
            while drones_to_serve and current_truck_idx < m - 1:
                # Find next drone to serve
                drone_cust = None
                
                if strategy == 0:
                    # First unserved drone in tour order
                    drone_cust = drones_to_serve[0]
                elif strategy == 1:
                    # Drone that maximizes parallelization
                    best_ratio = -1
                    for d in drones_to_serve:
                        d_pos = tour_pos_map[d]
                        truck_pos = tour_pos_map.get(truck_tour[current_truck_idx], -1)
                        if d_pos > truck_pos:
                            # Estimate benefit
                            ratio = d_pos - truck_pos
                            if ratio > best_ratio:
                                best_ratio = ratio
                                drone_cust = d
                    if drone_cust is None:
                        drone_cust = drones_to_serve[0]
                else:
                    # Random/first
                    drone_cust = drones_to_serve[0]
                
                if drone_cust is None:
                    break
                
                # Safety check: ensure we haven't run out of drones to process
                if drone_cust not in drones_to_serve:
                    break
                
                drone_pos = tour_pos_map[drone_cust]
                
                # Bounds check for current truck index
                if current_truck_idx >= len(truck_tour):
                    drones_to_serve.remove(drone_cust)
                    continue
                
                launch_node = truck_tour[current_truck_idx]
                launch_pos = tour_pos_map.get(launch_node, -1)
                
                # Skip if drone is before launch
                if drone_pos <= launch_pos:
                    drones_to_serve.remove(drone_cust)
                    continue
                
                # Find best rendezvous point
                best_rdv_idx = -1
                best_op_time = float('inf')
                
                for k in range(current_truck_idx + 1, m):
                    rdv_node = truck_tour[k]
                    rdv_pos = tour_pos_map.get(rdv_node, 10000)
                    
                    # Check if drone is between launch and rendezvous in tour
                    valid_segment = (launch_pos < drone_pos < rdv_pos) or \
                                  (launch_pos < drone_pos and rdv_node == 0)
                    
                    if not valid_segment:
                        continue
                    
                    # Calculate times
                    truck_time = sum(
                        self.inst.truck_times[truck_tour[j], truck_tour[j+1]]
                        for j in range(current_truck_idx, k)
                    )
                    
                    drone_time = (
                        self.inst.drone_times[launch_node, drone_cust] +
                        self.inst.drone_times[drone_cust, rdv_node]
                    )
                    
                    if drone_time > self.inst.drone_endurance:
                        continue
                    
                    op_time = max(truck_time, drone_time)
                    
                    if op_time < best_op_time:
                        best_op_time = op_time
                        best_rdv_idx = k
                
                if best_rdv_idx == -1:
                    # Can't serve this drone, skip it
                    drones_to_serve.remove(drone_cust)
                    continue
                
                # Add operation
                rdv_node = truck_tour[best_rdv_idx]
                ops.append((launch_node, drone_cust, rdv_node))
                served.add(drone_cust)
                drones_to_serve.remove(drone_cust)
                
                cumulative_time += best_op_time
                current_truck_idx = best_rdv_idx
            
            # Complete remaining truck route
            if current_truck_idx < m - 1:
                remaining = sum(
                    self.inst.truck_times[truck_tour[j], truck_tour[j+1]]
                    for j in range(current_truck_idx, m - 1)
                )
                cumulative_time += remaining
            
            # Check if all drones served
            if served == set(drone_customers):
                if cumulative_time < best_makespan:
                    best_makespan = cumulative_time
                    best_ops = ops
        
        # If no strategy served all drones, return infeasible
        if len(best_ops) == 0 or len(set(op[1] for op in best_ops)) < len(drone_customers):
            # Fallback: simple greedy
            best_makespan, best_ops, feasible = self._simple_greedy_drone_ops(
                tour_sequence, drone_customers, truck_customers
            )
            if not feasible:
                return float('inf'), [], False
        
        # Final validation: no consecutive drones in TOUR (not operations)
        for i in range(len(tour_sequence) - 1):
            if (tour_sequence[i] in drone_customers and 
                tour_sequence[i+1] in drone_customers):
                return float('inf'), [], False
        
        is_feasible = (set(op[1] for op in best_ops) == set(drone_customers))
        
        return best_makespan, best_ops, is_feasible
    
    def _simple_greedy_drone_ops(self, tour_sequence, drone_customers, truck_customers):
        """Simple greedy: each drone served by closest truck segment"""
        
        truck_tour = [0]
        for customer in tour_sequence:
            if customer in truck_customers:
                truck_tour.append(customer)
        truck_tour.append(0)
        
        tour_pos_map = {cust: idx for idx, cust in enumerate(tour_sequence)}
        sorted_drones = sorted(drone_customers, key=lambda d: tour_pos_map[d])
        
        ops = []
        total_time = 0.0
        truck_idx = 0
        
        for drone_cust in sorted_drones:
            drone_pos = tour_pos_map[drone_cust]
            
            # Find enclosing truck segment
            launch_idx = truck_idx
            rdv_idx = min(truck_idx + 1, len(truck_tour) - 1)  # FIX: Prevent out of bounds
            
            found = False
            for i in range(truck_idx, len(truck_tour) - 1):
                launch_node = truck_tour[i]
                launch_pos = tour_pos_map.get(launch_node, -1)
                
                # Check if we have a next node
                if i + 1 >= len(truck_tour):
                    break
                
                next_node = truck_tour[i + 1]
                next_pos = tour_pos_map.get(next_node, 10000)
                
                # Check if drone is in this segment
                if launch_pos < drone_pos < next_pos or (launch_pos < drone_pos and next_node == 0):
                    launch_idx = i
                    rdv_idx = i + 1
                    found = True
                    break
            
            # If no segment found, skip this drone
            if not found or rdv_idx >= len(truck_tour):
                continue
            
            launch_node = truck_tour[launch_idx]
            rdv_node = truck_tour[rdv_idx]
            
            # Times
            truck_time = sum(
                self.inst.truck_times[truck_tour[j], truck_tour[j+1]]
                for j in range(truck_idx, rdv_idx)
                if j + 1 < len(truck_tour)
            )
            
            drone_time = (
                self.inst.drone_times[launch_node, drone_cust] +
                self.inst.drone_times[drone_cust, rdv_node]
            )
            
            op_time = max(truck_time, drone_time)
            total_time += op_time
            
            ops.append((launch_node, drone_cust, rdv_node))
            truck_idx = rdv_idx
        
        # Remaining truck
        if truck_idx < len(truck_tour) - 1:
            remaining = sum(
                self.inst.truck_times[truck_tour[j], truck_tour[j+1]]
                for j in range(truck_idx, len(truck_tour) - 1)
            )
            total_time += remaining
        
        return total_time, ops, True


class TourOperators:
    """Tour improvement operators"""
    
    @staticmethod
    def two_opt(tour_keys, inst, max_iter=50):
        """2-opt on tour keys"""
        # Decode to actual tour
        tour_sequence = inst.customer_set[np.argsort(tour_keys)]
        n = len(tour_sequence)
        
        improved = True
        iteration = 0
        
        while improved and iteration < max_iter:
            improved = False
            iteration += 1
            
            for i in range(n - 1):
                for j in range(i + 2, n):
                    # Get nodes
                    if i == 0:
                        prev_node = 0
                    else:
                        prev_node = tour_sequence[i-1]
                    
                    curr_i = tour_sequence[i]
                    curr_j = tour_sequence[j]
                    
                    if j == n-1:
                        next_node = 0
                    else:
                        next_node = tour_sequence[j+1]
                    
                    # Calculate improvement
                    old_dist = inst.truck_times[prev_node, curr_i] + \
                              inst.truck_times[curr_j, next_node]
                    new_dist = inst.truck_times[prev_node, curr_j] + \
                              inst.truck_times[curr_i, next_node]
                    
                    if new_dist < old_dist:
                        # Reverse segment
                        tour_sequence[i:j+1] = tour_sequence[i:j+1][::-1]
                        improved = True
                        break
                if improved:
                    break
        
        # Encode back to keys
        new_keys = np.zeros(n)
        for i, cust_id in enumerate(tour_sequence):
            idx = np.where(inst.customer_set == cust_id)[0][0]
            new_keys[idx] = i / n
        
        return new_keys


class HGSADC_BRKGA_TSPD:
    """Hybrid Genetic Search with BRKGA for TSP-D"""
    
    def __init__(self, instance):
        self.inst = instance
        self.n = instance.n_customers
        
        # Population
        self.mu = Config.MU
        self.lambda_ = int(self.mu * Config.LAMBDA_RATIO)
        self.n_elite = max(1, int(self.mu * Config.ELITE_FRACTION))
        
        # Subpopulations
        self.feasible_pop = []
        self.infeasible_pop = []
        
        # BRKGA components
        self.bias_vector = BiasVector(instance)
        self.decoder = TSPDDecoder(instance, self.bias_vector)
        
        # Elite statistics
        self.elite_stats = {'avg_drone_percentage': 20.0}
        
        # Best tracking
        self.best_solution = None
        self.best_makespan = float('inf')
        self.history = []
        self.stagnation_count = 0
        
    def initialize_population(self):
        """Initialize population with diverse drone assignments"""
        print("[INIT] Creating initial population...")
        
        # Create individuals with different drone strategies
        for batch in range(4):
            for _ in range(self.mu):
                ind = self._create_random_individual()
                
                # Force diversity in initial population
                if batch == 0:
                    # Conservative: 0-10% drones
                    target_pct = np.random.uniform(0, 10)
                elif batch == 1:
                    # Moderate: 10-20% drones
                    target_pct = np.random.uniform(10, 20)
                elif batch == 2:
                    # Aggressive: 20-30% drones
                    target_pct = np.random.uniform(20, 30)
                else:
                    # Random exploration
                    target_pct = np.random.uniform(0, 30)
                
                # Override elite_stats temporarily
                temp_stats = {'avg_drone_percentage': target_pct}
                self.decoder.decode(ind, temp_stats)
                
                self._educate(ind)
                
                if ind.is_feasible:
                    self.feasible_pop.append(ind)
                else:
                    self.infeasible_pop.append(ind)
                
                if len(self.feasible_pop) >= self.mu + self.lambda_:
                    self._survivor_selection(self.feasible_pop)
                if len(self.infeasible_pop) >= self.mu + self.lambda_:
                    self._survivor_selection(self.infeasible_pop)
        
        self._update_best()
        self._update_elite_stats()
        
        print(f"[INIT] Best makespan: {self.best_makespan:.2f}")
        print(f"[INIT] Feasible: {len(self.feasible_pop)}, Infeasible: {len(self.infeasible_pop)}")
        
        # Print diversity
        if self.feasible_pop:
            drone_counts = [len(ind.drone_customers) for ind in self.feasible_pop[:10]]
            print(f"[INIT] Drone count diversity: {set(drone_counts)}")
    
    def _create_random_individual(self):
        """Create random individual"""
        ind = Individual(self.n)
        ind.tour_keys = np.random.rand(self.n)
        ind.drone_keys = np.random.rand(self.n)
        self.decoder.decode(ind, self.elite_stats)
        return ind
    
    def _select_parent(self, population):
        """Binary tournament"""
        if len(population) < 2:
            return population[0] if population else None
        
        idx1, idx2 = np.random.choice(len(population), 2, replace=False)
        return population[idx1] if population[idx1].makespan < population[idx2].makespan else population[idx2]
    
    def _crossover(self, parent1, parent2):
        """BRKGA crossover"""
        offspring = Individual(self.n)
        
        # Determine elite
        if parent1.makespan < parent2.makespan:
            elite, non_elite = parent1, parent2
        else:
            elite, non_elite = parent2, parent1
        
        # Inherit from elite
        mask = np.random.rand(self.n) < Config.ELITE_INHERIT_PROB
        offspring.tour_keys = np.where(mask, elite.tour_keys, non_elite.tour_keys)
        offspring.drone_keys = np.where(mask, elite.drone_keys, non_elite.drone_keys)
        
        # Mutation
        if np.random.rand() < Config.MUTANT_PROB:
            n_mutate = max(1, int(self.n * 0.1))
            mutate_idx = np.random.choice(self.n, n_mutate, replace=False)
            offspring.tour_keys[mutate_idx] = np.random.rand(n_mutate)
            offspring.drone_keys[mutate_idx] = np.random.rand(n_mutate)
        
        # Decode
        self.decoder.decode(offspring, self.elite_stats)
        
        return offspring
    
    def _educate(self, individual):
        """Local search improvement - preserve drone diversity"""
        # Store original drone assignment
        original_n_drones = len(individual.drone_customers) if individual.drone_customers is not None else 0
        
        # 2-opt on tour (only affects tour order, not drone assignment)
        individual.tour_keys = TourOperators.two_opt(
            individual.tour_keys,
            self.inst,
            max_iter=Config.TWO_OPT_ITERATIONS
        )
        
        # Re-decode with current drone assignment preserved
        self.decoder.decode(individual, self.elite_stats)
        
        # Perturbation on drone keys - but keep similar drone count
        best_drone_keys = individual.drone_keys.copy()
        best_makespan = individual.makespan
        
        for trial in range(10):
            # Small perturbation that preserves approximate drone count
            if trial < 5:
                # Fine-tuning: small changes
                perturbation = np.random.randn(self.n) * 0.05
            else:
                # Exploration: larger changes but still constrained
                perturbation = np.random.randn(self.n) * 0.15
            
            test_keys = best_drone_keys + perturbation
            test_keys = np.clip(test_keys, 0, 1)
            
            individual.drone_keys = test_keys
            self.decoder.decode(individual, self.elite_stats)
            
            # Accept if better OR if it increases diversity
            if individual.makespan < best_makespan:
                best_drone_keys = test_keys
                best_makespan = individual.makespan
            elif trial > 5:
                # Late trials: accept if drone count changed significantly
                new_n_drones = len(individual.drone_customers)
                if abs(new_n_drones - original_n_drones) > 1:
                    if individual.makespan < best_makespan * 1.05:  # Within 5%
                        best_drone_keys = test_keys
                        best_makespan = individual.makespan
        
        individual.drone_keys = best_drone_keys
        self.decoder.decode(individual, self.elite_stats)
    
    def _repair(self, individual):
        """Repair infeasible solution"""
        # Try education with more aggressive search
        self._educate(individual)
        
        # If still infeasible, decrease drone_keys for problematic customers
        if not individual.is_feasible:
            # Reduce drone assignment probability
            individual.drone_keys *= 0.7
            self.decoder.decode(individual, self.elite_stats)
    
    def _survivor_selection(self, population):
        """Keep best mu individuals"""
        target_size = self.mu
        
        while len(population) > target_size:
            # Remove clones
            clone_found = False
            for i in range(len(population)):
                for j in range(i + 1, len(population)):
                    if abs(population[i].makespan - population[j].makespan) < 1e-6:
                        population.pop(j)
                        clone_found = True
                        break
                if clone_found:
                    break
            
            if not clone_found:
                # Remove worst
                worst_idx = max(range(len(population)), key=lambda i: population[i].makespan)
                population.pop(worst_idx)
    
    def _update_best(self):
        """Update best solution"""
        if not self.feasible_pop:
            return
        
        best_in_pop = min(self.feasible_pop, key=lambda x: x.makespan)
        
        if best_in_pop.makespan < self.best_makespan:
            self.best_makespan = best_in_pop.makespan
            self.best_solution = best_in_pop.copy()
            self.stagnation_count = 0
        else:
            self.stagnation_count += 1
    
    def _update_elite_stats(self):
        """Update elite statistics with faster adaptation"""
        if len(self.feasible_pop) < 3:
            # Aggressive exploration when population is small
            current_pct = self.elite_stats.get('avg_drone_percentage', 20.0)
            noise = np.random.randn() * 10.0  # Increased from 5.0
            new_pct = np.clip(current_pct + noise, 5.0, 35.0)
            self.elite_stats['avg_drone_percentage'] = new_pct
            return
        
        elite = sorted(self.feasible_pop, key=lambda x: x.makespan)[:5]
        
        drone_percentages = []
        for sol in elite:
            if sol.drone_customers is not None and len(sol.drone_customers) > 0:
                pct = len(sol.drone_customers) / self.n * 100
                drone_percentages.append(pct)
        
        if drone_percentages:
            avg_pct = np.mean(drone_percentages)
            std_pct = np.std(drone_percentages)
            
            # Fast update with less momentum
            old_pct = self.elite_stats.get('avg_drone_percentage', 20.0)
            new_pct = 0.5 * old_pct + 0.5 * avg_pct  # Changed from 0.7/0.3
            
            # Add exploration based on diversity
            if std_pct < 5.0:  # Low diversity - explore more
                exploration = np.random.randn() * 5.0
                new_pct += exploration
            
            self.elite_stats['avg_drone_percentage'] = np.clip(new_pct, 5.0, 35.0)
        else:
            # No drones in elite - try increasing
            current = self.elite_stats.get('avg_drone_percentage', 20.0)
            self.elite_stats['avg_drone_percentage'] = min(35.0, current + 5.0)
    
    def _update_bias(self):
        """Update bias from elite"""
        if len(self.feasible_pop) < 3:
            return
        
        elite = sorted(self.feasible_pop, key=lambda x: x.makespan)[:5]
        self.bias_vector.update_from_elite(elite, Config.BIAS_LEARNING_RATE)
    
    def _diversify(self):
        """Diversification with varied drone strategies"""
        print(f"[DIVERSIFY] Stagnation={self.stagnation_count}, exploring drone strategies...")
        
        keep_n = self.mu // 3
        
        if len(self.feasible_pop) > keep_n:
            self.feasible_pop = sorted(self.feasible_pop, key=lambda x: x.makespan)[:keep_n]
        
        if len(self.infeasible_pop) > keep_n:
            self.infeasible_pop = sorted(self.infeasible_pop, key=lambda x: x.makespan)[:keep_n]
        
        # Generate new individuals with different drone strategies
        strategies = [
            ('conservative', 5, 15),   # 5-15% drones
            ('moderate', 15, 25),      # 15-25% drones
            ('aggressive', 25, 35),    # 25-35% drones
            ('random', 0, 35)          # 0-35% random
        ]
        
        individuals_per_strategy = self.mu
        
        for strategy_name, min_pct, max_pct in strategies:
            for _ in range(individuals_per_strategy):
                ind = self._create_random_individual()
                
                # Force this strategy
                target_pct = np.random.uniform(min_pct, max_pct)
                temp_stats = {'avg_drone_percentage': target_pct}
                self.decoder.decode(ind, temp_stats)
                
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
        
        # Print diversity achieved
        if self.feasible_pop:
            drone_counts = [len(ind.drone_customers) for ind in self.feasible_pop[:15]]
            print(f"[DIVERSIFY] New drone diversity: {set(drone_counts)}")
    
    def evolve(self, max_iterations=10000):
        """Main evolution loop"""
        print(f"\n{'='*60}")
        print(f"[HGSADC-BRKGA-TSPD] Instance: {self.inst.name}")
        print(f"[HGSADC-BRKGA-TSPD] Customers: {self.n}")
        print(f"{'='*60}\n")
        
        start_time = time.time()
        max_time = Config.MAX_TIME_MINUTES * 60
        
        self.initialize_population()
        
        pbar = tqdm(range(max_iterations), desc=f"Evolving")
        
        for iteration in pbar:
            elapsed = time.time() - start_time
            if elapsed > max_time:
                print(f"\n[STOP] Time limit reached: {elapsed:.1f}s")
                break
            
            if self.stagnation_count >= Config.STAGNATION_LIMIT:
                print(f"\n[STOP] Stagnation limit reached")
                break
            
            all_pop = self.feasible_pop + self.infeasible_pop
            if len(all_pop) < 2:
                break
            
            # Evolution
            parent1 = self._select_parent(all_pop)
            parent2 = self._select_parent(all_pop)
            
            if parent1 is None or parent2 is None:
                continue
            
            offspring = self._crossover(parent1, parent2)
            
            # Education
            if np.random.rand() < Config.EDUCATION_PROB:
                self._educate(offspring)
            
            # Repair if needed
            if not offspring.is_feasible and np.random.rand() < Config.REPAIR_PROB:
                self._repair(offspring)
            
            # Insert
            if offspring.is_feasible:
                self.feasible_pop.append(offspring)
            else:
                self.infeasible_pop.append(offspring)
            
            # Survivor selection
            if len(self.feasible_pop) >= self.mu + self.lambda_:
                self._survivor_selection(self.feasible_pop)
            if len(self.infeasible_pop) >= self.mu + self.lambda_:
                self._survivor_selection(self.infeasible_pop)
            
            # Update
            self._update_best()
            self.history.append(self.best_makespan)
            
            # Update progress
            if self.best_solution:
                n_drones_best = len(self.best_solution.drone_customers)
                pbar.set_description(
                    f"Best: {self.best_makespan:.2f} ({n_drones_best}D) | "
                    f"Stag: {self.stagnation_count} | "
                    f"Feas: {len(self.feasible_pop)}/{len(self.infeasible_pop)}"
                )
            else:
                pbar.set_description(
                    f"Best: {self.best_makespan:.2f} | "
                    f"Stag: {self.stagnation_count} | "
                    f"Feas: {len(self.feasible_pop)}/{len(self.infeasible_pop)}"
                )
            
            # Periodic operations
            if iteration > 0 and iteration % Config.BIAS_UPDATE_INTERVAL == 0:
                self._update_bias()
                self._update_elite_stats()
            
            if self.stagnation_count >= Config.DIVERSIFICATION_INTERVAL:
                self._diversify()
        
        elapsed = time.time() - start_time
        
        print(f"\n{'='*60}")
        print(f"[RESULT] Finished in {elapsed:.1f}s")
        print(f"[RESULT] Best makespan: {self.best_makespan:.2f}")
        if self.best_solution:
            print(f"[RESULT] Drones: {len(self.best_solution.drone_customers)}/{self.n}")
            print(f"[RESULT] Truck: {len(self.best_solution.truck_customers)}/{self.n}")
            print(f"[RESULT] Drone ops: {len(self.best_solution.drone_operations)}")
        print(f"{'='*60}\n")
        
        return self.history, self.best_makespan, elapsed


# ============================================================================
# VALIDATION
# ============================================================================

def validate_tspd_solution(instance, individual, bias_vector, tol=1e-6):
    """
    Independent post-hoc validator for HGSADC-BRKGA-TSPD
    """
    
    tour = individual.tour_sequence
    drone_customers = individual.drone_customers
    truck_customers = individual.truck_customers
    drone_ops = individual.drone_operations
    
    # 1) Tour validation
    assert len(tour) == instance.n_customers, \
        f"Tour length {len(tour)} != {instance.n_customers}"
    
    assert set(tour) == set(instance.customer_set), \
        "Tour is not a valid permutation"
    
    # 2) Partition validation
    all_served = set(drone_customers) | set(truck_customers)
    assert all_served == set(instance.customer_set), \
        "Not all customers assigned"
    
    overlap = set(drone_customers) & set(truck_customers)
    assert len(overlap) == 0, \
        f"Customers in both truck and drone: {overlap}"
    
    # 3) No consecutive drones in TOUR
    # NOTE: Consecutive OPERATIONS (rdv_i == launch_{i+1}) are ALLOWED!
    # What's forbidden is consecutive drone customers in the tour sequence.
    for i in range(len(tour) - 1):
        assert not (tour[i] in drone_customers and tour[i+1] in drone_customers), \
            f"Consecutive drone customers in TOUR: {tour[i]}, {tour[i+1]}"
    
    # 4) Drone operations validation
    served_by_ops = set([op[1] for op in drone_ops])
    assert served_by_ops == set(drone_customers), \
        f"Drone ops mismatch: {served_by_ops} vs {set(drone_customers)}"
    
    # 5) Recalculate makespan
    calc_makespan = recalculate_makespan(instance, individual)
    
    assert abs(calc_makespan - individual.makespan) < tol, \
        f"Makespan mismatch: {individual.makespan:.4f} vs {calc_makespan:.4f}"
    
    return {
        "valid": True,
        "makespan": individual.makespan,
        "n_drones": len(drone_customers),
        "n_truck": len(truck_customers),
        "n_ops": len(drone_ops)
    }


def recalculate_makespan(instance, individual):
    """Recalculate makespan from scratch"""
    
    tour = individual.tour_sequence
    truck_customers = individual.truck_customers
    drone_ops = individual.drone_operations
    
    # Build truck route
    truck_route = [0]
    for customer in tour:
        if customer in truck_customers:
            truck_route.append(customer)
    truck_route.append(0)
    
    # Build set for fast lookup
    truck_route_set = set(truck_route)
    
    # Simulate
    current_time = 0.0
    truck_pos = 0
    
    for op in drone_ops:
        launch_node, drone_cust, rdv_node = op
        
        # Validate: launch and rdv must be in truck route
        if launch_node not in truck_route_set:
            raise ValueError(f"Launch node {launch_node} not in truck route")
        if rdv_node not in truck_route_set:
            raise ValueError(f"Rendezvous node {rdv_node} not in truck route")
        
        # Find positions
        launch_idx = None
        rdv_idx = None
        
        for i in range(truck_pos, len(truck_route)):
            if truck_route[i] == launch_node and launch_idx is None:
                launch_idx = i
            if truck_route[i] == rdv_node and launch_idx is not None and i >= launch_idx:
                rdv_idx = i
                break
        
        if launch_idx is None:
            raise ValueError(f"Launch node {launch_node} not found after position {truck_pos}")
        if rdv_idx is None:
            raise ValueError(f"Rendezvous node {rdv_node} not found after launch at {launch_idx}")
        
        # Truck to launch
        truck_time_to_launch = sum(
            instance.truck_times[truck_route[i], truck_route[i+1]]
            for i in range(truck_pos, launch_idx)
        )
        current_time += truck_time_to_launch
        
        # Operation
        truck_time_during = sum(
            instance.truck_times[truck_route[i], truck_route[i+1]]
            for i in range(launch_idx, rdv_idx)
        )
        
        drone_time = (
            instance.drone_times[launch_node, drone_cust] +
            instance.drone_times[drone_cust, rdv_node]
        )
        
        op_time = max(truck_time_during, drone_time)
        current_time += op_time
        truck_pos = rdv_idx
    
    # Finish
    remaining = sum(
        instance.truck_times[truck_route[i], truck_route[i+1]]
        for i in range(truck_pos, len(truck_route) - 1)
    )
    current_time += remaining
    
    return current_time


# ============================================================================
# EXPERIMENT RUNNER
# ============================================================================

def get_instance_folders(root_dir):
    """Get all instance folders"""
    folders = []
    
    if not os.path.exists(root_dir):
        print(f"[ERROR] Directory not found: {root_dir}")
        return folders
    
    for item in os.listdir(root_dir):
        item_path = os.path.join(root_dir, item)
        if os.path.isdir(item_path):
            has_files = (
                os.path.exists(os.path.join(item_path, "tauT.csv")) and
                os.path.exists(os.path.join(item_path, "tauD.csv")) and
                os.path.exists(os.path.join(item_path, "Cprime.csv"))
            )
            if has_files:
                folders.append(item_path)
    
    return sorted(folders)

def load_bks_data(bks_csv_path):
    """
    Load BKS data from CSV
    Returns: dict mapping instance_name -> best_makespan
    """
    if not os.path.exists(bks_csv_path):
        print(f"[WARNING] BKS file not found: {bks_csv_path}")
        return {}
    
    try:
        df = pd.read_csv(bks_csv_path)
        bks_dict = {}
        
        for _, row in df.iterrows():
            instance_name = row['Instance']
            bks_value = float(row['BKS'])  # ← CHANGED: Direct column name
            bks_dict[instance_name] = bks_value
        
        print(f"[BKS] Loaded {len(bks_dict)} instances from {bks_csv_path}")
        return bks_dict
    
    except Exception as e:
        print(f"[ERROR] Failed to load BKS: {e}")
        return {}


def get_bks(folder_path, bks_dict):
    """Get BKS for an instance"""
    instance_name = os.path.basename(folder_path)
    return bks_dict.get(instance_name, None)


def init_results_csv(out_dir="results_tspd"):
    """Initialize CSV with route logging"""
    os.makedirs(out_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(out_dir, f"tspd_results_{timestamp}.csv")
    
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "instance",
            "makespan",
            "bks",
            "gap_percent",
            "n_customers",
            "n_drones",
            "n_truck",
            "n_ops",
            "runtime_sec",
            "validity_check",
            "tour_sequence",
            "drone_customers",
            "truck_customers",
            "truck_route",
            "drone_operations"
        ])
    
    return csv_path


def append_result(csv_path, r):
    """Append result with detailed route information"""
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        
        if r["bks"]:
            gap = (r["makespan"] - r["bks"]) / r["bks"] * 100
        else:
            gap = None
        
        # Format routes for Excel
        tour_str = " ".join(map(str, r['tour_sequence']))
        drone_str = " ".join(map(str, sorted(r['drone_customers'])))
        truck_str = " ".join(map(str, sorted(r['truck_customers'])))
        truck_route_str = " ".join(map(str, r['truck_route']))
        
        # Format drone operations: (launch, drone_cust, rendezvous)
        ops_str = " | ".join([f"({op[0]} {op[1]} {op[2]})" for op in r['drone_operations']])
        
        writer.writerow([
            r['name'],
            f"{r['makespan']:.4f}",
            r['bks'] if r['bks'] else "NA",
            f"{gap:.4f}" if gap is not None else "NA",
            r['n_customers'],
            r['n_drones'],
            r['n_truck'],
            r['n_ops'],
            f"{r['time']:.2f}",
            r['validity'],
            tour_str,
            drone_str,
            truck_str,
            truck_route_str,
            ops_str
        ])


def run_experiments(instance_root, bks_csv=None):
    """Run experiments on all instances"""
    
    folders = get_instance_folders(instance_root)
    
    if not folders:
        print(f"[ERROR] No instances found in {instance_root}")
        return []
    
    # Load BKS data
    bks_dict = {}
    if bks_csv and os.path.exists(bks_csv):
        bks_dict = load_bks_data(bks_csv)
    else:
        print(f"[WARNING] No BKS file provided or file not found")
    
    csv_path = init_results_csv()
    
    print(f"\n{'='*70}")
    print("HGSADC-BRKGA TSP-D SOLVER")
    print(f"Testing on {len(folders)} instances")
    print(f"BKS loaded: {len(bks_dict)} instances")
    print(f"{'='*70}\n")
    
    results = []
    
    for i, folder in enumerate(folders, 1):
        try:
            instance = TSPDInstance(folder)
            bks_val = get_bks(folder, bks_dict)
            
            solver = HGSADC_BRKGA_TSPD(instance)
            history, best_makespan, elapsed = solver.evolve(max_iterations=5000)
            
            best = solver.best_solution
            
            # Validate
            valid = True
            try:
                report = validate_tspd_solution(
                    instance,
                    best,
                    solver.bias_vector
                )
                print("[VALIDATION PASSED]")
                print(report)
            except Exception as e:
                valid = False
                print(f"[VALIDATION FAILED] {instance.name}: {e}")
            
            # Build truck route for logging
            truck_route = [0]
            for customer in best.tour_sequence:
                if customer in best.truck_customers:
                    truck_route.append(customer)
            truck_route.append(0)
            
            r = {
                'name': instance.name,
                'makespan': best_makespan,
                'bks': bks_val,
                'n_customers': instance.n_customers,
                'n_drones': len(best.drone_customers) if best else 0,
                'n_truck': len(best.truck_customers) if best else 0,
                'n_ops': len(best.drone_operations) if best else 0,
                'time': elapsed,
                'validity': valid,
                'history': history,
                'tour_sequence': best.tour_sequence.tolist() if best else [],
                'drone_customers': best.drone_customers.tolist() if best and best.drone_customers is not None else [],
                'truck_customers': best.truck_customers.tolist() if best and best.truck_customers is not None else [],
                'truck_route': truck_route,
                'drone_operations': best.drone_operations if best else []
            }
            
            results.append(r)
            append_result(csv_path, r)
            
            # Calculate and display gap
            gap_str = "N/A"
            bks_str = "N/A"
            if bks_val is not None:
                bks_str = f"{bks_val:.2f}"
                gap = ((best_makespan - bks_val) / bks_val) * 100
                gap_str = f"{gap:+.2f}%"
            
            print(f"[LOGGED] {i}/{len(folders)} → {instance.name}")
            print(f"  Makespan: {best_makespan:.2f} | BKS: {bks_str} | Gap: {gap_str} | Valid: {valid}\n")
            
        except Exception as e:
            print(f"[ERROR] {folder}: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n[FINISHED] All instances completed")
    print(f"[CSV SAVED] {csv_path}")
    
    # Summary statistics
    if results:
        valid_with_bks = [r for r in results if r['validity'] and r['bks'] is not None]
        if valid_with_bks:
            gaps = [((r['makespan'] - r['bks']) / r['bks'] * 100) for r in valid_with_bks]
            print(f"\n{'='*70}")
            print("SUMMARY STATISTICS")
            print(f"{'='*70}")
            print(f"Total instances: {len(results)}")
            print(f"Valid solutions: {sum(1 for r in results if r['validity'])}/{len(results)}")
            print(f"With BKS: {len(valid_with_bks)}/{len(results)}")
            print(f"Average gap: {np.mean(gaps):.2f}%")
            print(f"Median gap: {np.median(gaps):.2f}%")
            print(f"Best gap: {np.min(gaps):.2f}%")
            print(f"Worst gap: {np.max(gaps):.2f}%")
            print(f"{'='*70}")
    
    return results


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    # UPDATE THESE PATHS
    INSTANCE_ROOT = r"TSPD instances\DMN-B1"
    BKS_CSV = "benchmark results\TSPD\DMN-B1-20-solutions.csv"  
    
    results = run_experiments(INSTANCE_ROOT, BKS_CSV)
    print("\n[DONE] All experiments completed!")
