"""
HGSADC-BRKGA-TTP Algorithm
"""

import time
import numpy as np
from tqdm import tqdm

from config_and_data import Config, Individual
from operators import BiasVector, PackingDecoder, TTPEvaluator, TourOperators


class HGSADC_BRKGA_TTP:
    """Hybrid Genetic Search with BRKGA for TTP"""
    
    def __init__(self, instance):
        self.inst = instance
        self.n_cities = instance.dimension
        self.n_items = instance.n_items
        
        self.mu = Config.MU
        self.lambda_ = int(self.mu * Config.LAMBDA_RATIO)
        self.n_elite = max(1, int(self.mu * Config.ELITE_FRACTION))
        
        self.feasible_pop = []
        self.infeasible_pop = []
        
        self.bias_vector = BiasVector(instance)
        self.decoder = PackingDecoder(instance, self.bias_vector)
        
        self.penalty_q = Config.INITIAL_PENALTY_Q
        self.evaluator = TTPEvaluator(instance, self.decoder, self.penalty_q)
        
        self.best_solution = None
        self.best_fitness = -float('inf')
        self.history = []
        self.stagnation_count = 0
        
        self.feasible_count = 0
        self.total_count = 0
        
    def initialize_population(self):
        print("[INIT] Creating initial population...")
        
        for _ in range(4 * self.mu):
            ind = self._create_random_individual()
            self._educate(ind)
            
            if not ind.is_feasible and np.random.rand() < 0.05:
                self._repair(ind)
            
            if ind.is_feasible:
                self.feasible_pop.append(ind)
            else:
                self.infeasible_pop.append(ind)
            
            if len(self.feasible_pop) >= self.mu + self.lambda_:
                self._survivor_selection(self.feasible_pop)
            if len(self.infeasible_pop) >= self.mu + self.lambda_:
                self._survivor_selection(self.infeasible_pop)
        
        self._update_best()
        print(f"[INIT] Initial best fitness: {self.best_fitness:,.0f}")
        
    def _create_random_individual(self):
        ind = Individual(self.n_cities, self.n_items)
        start_city = np.random.randint(1, self.n_cities + 1)
        tour = self._nearest_neighbor_from(start_city)
        ind.tour = tour
        ind.pack_keys = np.random.rand(self.n_items)
        self.evaluator.evaluate(ind)
        return ind
    
    def _nearest_neighbor_from(self, start_city):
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
        individual.tour = TourOperators.two_opt(
            individual.tour, 
            self.inst.dists, 
            max_iter=Config.TWO_OPT_ITERATIONS
        )
        
        best_keys = individual.pack_keys.copy()
        self.evaluator.evaluate(individual)
        best_fitness = individual.fitness
        
        for _ in range(10):
            test_keys = best_keys + np.random.randn(self.n_items) * 0.05
            test_keys = np.clip(test_keys, 0, 1)
            individual.pack_keys = test_keys
            self.evaluator.evaluate(individual)
            
            if individual.fitness > best_fitness:
                best_keys = test_keys
                best_fitness = individual.fitness
        
        individual.pack_keys = best_keys
        self.evaluator.evaluate(individual)
    
    def _repair(self, individual):
        old_penalty = self.evaluator.penalty_q
        self.evaluator.penalty_q = old_penalty * 10
        self._educate(individual)
        
        if not individual.is_feasible:
            self.evaluator.penalty_q = old_penalty * 100
            self._educate(individual)
        
        self.evaluator.penalty_q = old_penalty
        self.evaluator.evaluate(individual)
    
    def _select_parent(self, population):
        if len(population) < 2:
            return population[0] if population else None
        
        idx1, idx2 = np.random.choice(len(population), 2, replace=False)
        
        if population[idx1].fitness > population[idx2].fitness:
            return population[idx1]
        else:
            return population[idx2]
    
    def _crossover(self, parent1, parent2):
        offspring = Individual(self.n_cities, self.n_items)
        offspring.tour = TourOperators.order_crossover(parent1.tour, parent2.tour)
        
        elite = parent1 if parent1.fitness > parent2.fitness else parent2
        non_elite = parent2 if parent1.fitness > parent2.fitness else parent1
        
        offspring.pack_keys = np.where(
            np.random.rand(self.n_items) < Config.ELITE_INHERIT_PROB,
            elite.pack_keys,
            non_elite.pack_keys
        )
        
        if np.random.rand() < Config.MUTANT_PROB:
            n_mutate = max(1, int(self.n_items * 0.1))
            mutate_idx = np.random.choice(self.n_items, n_mutate, replace=False)
            offspring.pack_keys[mutate_idx] = np.random.rand(n_mutate)
        
        self.evaluator.evaluate(offspring)
        return offspring
    
    def _survivor_selection(self, population):
        target_size = self.mu
        
        while len(population) > target_size:
            clone_found = False
            for i in range(len(population)):
                for j in range(i + 1, len(population)):
                    if abs(population[i].fitness - population[j].fitness) < 1e-6:
                        population.pop(j)
                        clone_found = True
                        break
                if clone_found:
                    break
            
            if not clone_found:
                worst_idx = min(range(len(population)), key=lambda i: population[i].fitness)
                population.pop(worst_idx)
    
    def _update_best(self):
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
        if self.total_count == 0:
            return
        
        feasible_ratio = self.feasible_count / self.total_count
        
        if feasible_ratio < Config.TARGET_FEASIBLE_RATIO - 0.01:
            self.penalty_q *= 1.2
        elif feasible_ratio > Config.TARGET_FEASIBLE_RATIO + 0.01:
            self.penalty_q *= 0.7
        
        self.evaluator.penalty_q = self.penalty_q
        self.feasible_count = 0
        self.total_count = 0
    
    def _update_bias(self):
        if len(self.feasible_pop) < 3:
            return
        
        elite = sorted(self.feasible_pop, key=lambda x: x.fitness, reverse=True)[:5]
        self.bias_vector.update_from_elite(elite, Config.BIAS_LEARNING_RATE)
    
    def _diversify(self):
        print(f"[DIVERSIFY] Stagnation={self.stagnation_count}, restarting...")
        
        keep_n = self.mu // 3
        
        if len(self.feasible_pop) > keep_n:
            self.feasible_pop = sorted(self.feasible_pop, key=lambda x: x.fitness, reverse=True)[:keep_n]
        
        if len(self.infeasible_pop) > keep_n:
            self.infeasible_pop = sorted(self.infeasible_pop, key=lambda x: x.fitness, reverse=True)[:keep_n]
        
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
        print(f"\n{'='*60}")
        print(f"[HGSADC-BRKGA] Instance: {self.inst.name}")
        print(f"[HGSADC-BRKGA] Cities: {self.n_cities}, Items: {self.n_items}")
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
            
            parent1 = self._select_parent(all_pop)
            parent2 = self._select_parent(all_pop)
            
            if parent1 is None or parent2 is None:
                continue
            
            offspring = self._crossover(parent1, parent2)
            
            if np.random.rand() < Config.EDUCATION_PROB:
                self._educate(offspring)
            
            if offspring.is_feasible:
                self.feasible_count += 1
            self.total_count += 1
            
            if not offspring.is_feasible and np.random.rand() < Config.REPAIR_PROB:
                self._repair(offspring)
                if offspring.is_feasible:
                    self.feasible_pop.append(offspring)
            
            if offspring.is_feasible:
                self.feasible_pop.append(offspring)
            else:
                self.infeasible_pop.append(offspring)
            
            if len(self.feasible_pop) >= self.mu + self.lambda_:
                self._survivor_selection(self.feasible_pop)
            
            if len(self.infeasible_pop) >= self.mu + self.lambda_:
                self._survivor_selection(self.infeasible_pop)
            
            self._update_best()
            self.history.append(self.best_fitness)
            
            pbar.set_description(
                f"Best: {self.best_fitness:,.0f} | "
                f"Stag: {self.stagnation_count} | "
                f"Feas: {len(self.feasible_pop)}/{len(self.infeasible_pop)}"
            )
            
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
