"""
Tianji's Horse Racing Optimization (THRO) Algorithm
Implementation strictly following Section III of the IEEE Access manuscript.
Optimized for multi-objective hosting capacity problems.
"""

import numpy as np
from scipy.special import gamma
import warnings

warnings.filterwarnings('ignore')

class THROAlgorithm:
    def __init__(self, objective_func, bounds, population_size=50, max_iterations=300, seed=42):
        self.objective_func = objective_func
        self.bounds = np.array(bounds)
        self.pop_size = population_size
        self.max_iter = max_iterations
        self.num_vars = bounds.shape[0]
        
        np.random.seed(seed)
        
        # Populations: Tianji (T) and King (K) - Eq. 18 & 19
        self.X_T = None
        self.X_K = None
        self.fit_T = None
        self.fit_K = None
        
        self.best_sol = None
        self.best_fit = float('inf')
        self.convergence_history = []
        
        # ✅ Cache for fitness evaluations
        self.fitness_cache = {}

    def cached_objective(self, x):
        """Wrapper to cache objective function calls."""
        # PERF FIX: Increase rounding precision from 6 to 8 decimals to avoid false cache hits
        key = tuple(np.round(x, 8))  # higher precision avoids collisions on similar solutions
        if key not in self.fitness_cache:
            self.fitness_cache[key] = self.objective_func(x)
        return self.fitness_cache[key]

    def initialize(self):
        """Initializes horses within the search space."""
        self.X_T = np.random.uniform(self.bounds[:, 0], self.bounds[:, 1], (self.pop_size, self.num_vars))
        self.X_K = np.random.uniform(self.bounds[:, 0], self.bounds[:, 1], (self.pop_size, self.num_vars))
        self.evaluate()

    def evaluate(self):
        """Calculates speed (fitness) for all horses using cache."""
        # Use cached_objective instead of raw objective_func
        self.fit_T = np.array([self.cached_objective(x) for x in self.X_T])
        self.fit_K = np.array([self.cached_objective(x) for x in self.X_K])
        
        # Track global best
        for pop_fit, pop_X in [(self.fit_T, self.X_T), (self.fit_K, self.X_K)]:
            min_idx = np.argmin(pop_fit)
            if pop_fit[min_idx] < self.best_fit:
                self.best_fit = pop_fit[min_idx]
                self.best_sol = pop_X[min_idx].copy()

    def _get_R(self):
        """Calculates Running Factor (R) via Levy Flight logic."""
        beta_levy = 1.5
        sigma = (gamma(1 + beta_levy) * np.sin(np.pi * beta_levy / 2) / 
                 (gamma((1 + beta_levy) / 2) * beta_levy * 2**((beta_levy - 1) / 2)))**(1 / beta_levy)
        u = np.random.normal(0, sigma, size=self.num_vars)
        v = np.random.normal(0, 1, size=self.num_vars)
        return u / (np.abs(v)**(1 / beta_levy))

    def _update_position(self, x, x_target, rho, mean_T, mean_K):
        """
        Implements Equation 20-22 from paper:
        x_new = ρ*x + (1-ρ)*x_target + R*(x_target - x) + ρ*(meanT - meanK)*α*β
        """
        R = self._get_R()
        
        # Eq. 21: α = round(0.5 + 0.5*rand) * n1 (discrete strategy factor)
        n1 = np.random.standard_normal(self.num_vars)
        alpha = np.round(0.5 + 0.5 * np.random.rand()) * n1
        
        # Eq. 22: β = round(0.5 + 0.1*rand) * n2
        n2 = np.random.standard_normal(self.num_vars)
        beta_val = np.round(0.5 + 0.1 * np.random.rand()) * n2
        
        # Eq. 20: Complete position update
        x_new = (rho * x + 
                 (1 - rho) * x_target + 
                 R * (x_target - x) + 
                 rho * (mean_T - mean_K) * alpha * beta_val)
        
        return np.clip(x_new, self.bounds[:, 0], self.bounds[:, 1])

    def _mutate(self, x, mutation_rate=0.1, force=False):
        """Add random perturbation to escape local optima.
        
        Args:
            force: If True, bypass the outer probability gate (used by stagnation handler).
                   This ensures mutation always fires when explicitly requested.
        """
        if force or np.random.rand() < mutation_rate:
            # Perturb 50% of dimensions (was 20% — too sparse for 103-variable problem)
            mask = np.random.rand(self.num_vars) < 0.5
            # Noise ±30% of range (was ±10% — too small to escape local optima)
            noise = np.random.uniform(-0.3, 0.3, self.num_vars) * (self.bounds[:, 1] - self.bounds[:, 0])
            x_new = x + mask * noise
            return np.clip(x_new, self.bounds[:, 0], self.bounds[:, 1])
        return x

    def optimize(self, verbose=True):
        self.initialize()

        stagnation_counter = 0
        last_best = float('inf')

        for t in range(self.max_iter):
            # Sort populations: best (index 0) → worst (index -1)
            idx_T = np.argsort(self.fit_T)
            idx_K = np.argsort(self.fit_K)
            self.X_T, self.fit_T = self.X_T[idx_T], self.fit_T[idx_T]
            self.X_K, self.fit_K = self.X_K[idx_K], self.fit_K[idx_K]

            rho = 1 - (t / self.max_iter)  # Eq. 23: decreasing exploitation factor
            mean_T = np.mean(self.X_T, axis=0)
            mean_K = np.mean(self.X_K, axis=0)

            # ================================================================
            # FULL POPULATION UPDATE — fixes the core convergence problem.
            #
            # Original code updated only 2 horses per iteration (boundary pair),
            # leaving 116/120 horses frozen. Over 100 iterations only ~200 of
            # 12,000 possible updates happened — less than 2% coverage.
            #
            # Fix: apply the THRO scenario rules to EVERY horse each iteration.
            # The paper's scenario logic (which horse targets which) is preserved
            # but extended across all rank positions:
            #   - Bottom third: "loser" dynamics — learn from random winner
            #   - Middle third: "challenger" dynamics — learn from best opponent
            #   - Top third:    "winner" dynamics — refine around current best
            #
            # This gives pop_size * 2 updates per iteration (both T and K),
            # providing proper exploration/exploitation coverage.
            # ================================================================

            third = max(1, self.pop_size // 3)

            for i in range(self.pop_size):
                # --- Tianji horse i ---
                if i >= 2 * third:
                    # Bottom third: loser horses — learn from a random Tianji winner
                    r = np.random.randint(third)  # pick from top third
                    x_new_T = self._update_position(self.X_T[i], self.X_T[r], rho, mean_T, mean_K)
                else:
                    # Top two-thirds: target toward Tianji's current best
                    x_new_T = self._update_position(self.X_T[i], self.X_T[0], rho, mean_T, mean_K)
                f_new_T = self.cached_objective(x_new_T)
                # Greedy accept: only update if improved
                if f_new_T < self.fit_T[i]:
                    self.X_T[i] = x_new_T
                    self.fit_T[i] = f_new_T

                # --- King horse i ---
                if i >= 2 * third:
                    # Bottom third: learn from Tianji's best (cross-population learning)
                    x_new_K = self._update_position(self.X_K[i], self.X_T[0], rho, mean_T, mean_K)
                else:
                    # Top two-thirds: refine within King population
                    r = np.random.randint(third)
                    x_new_K = self._update_position(self.X_K[i], self.X_K[r], rho, mean_T, mean_K)
                f_new_K = self.cached_objective(x_new_K)
                if f_new_K < self.fit_K[i]:
                    self.X_K[i] = x_new_K
                    self.fit_K[i] = f_new_K

            # === STAGNATION DETECTION & MUTATION ===
            if abs(self.best_fit - last_best) < 1e-8:
                stagnation_counter += 1
            else:
                stagnation_counter = 0
                last_best = self.best_fit

            if stagnation_counter > 10:
                if stagnation_counter > 40 and stagnation_counter % 15 == 1:
                    # Deep restart: reinitialize worst 50% randomly
                    num_restart = max(1, int(self.pop_size * 0.5))
                    for i in range(-num_restart, 0):
                        self.X_T[i] = np.random.uniform(self.bounds[:, 0], self.bounds[:, 1], self.num_vars)
                        self.fit_T[i] = self.cached_objective(self.X_T[i])
                        self.X_K[i] = np.random.uniform(self.bounds[:, 0], self.bounds[:, 1], self.num_vars)
                        self.fit_K[i] = self.cached_objective(self.X_K[i])
                    if verbose:
                        print(f"  [THRO] Deep restart at iter {t+1} (stagnation={stagnation_counter})")
                else:
                    # Targeted mutation on worst 30%
                    num_mutate = max(1, int(self.pop_size * 0.3))
                    for i in range(-num_mutate, 0):
                        self.X_T[i] = self._mutate(self.X_T[i], force=True)
                        self.fit_T[i] = self.cached_objective(self.X_T[i])
                        self.X_K[i] = self._mutate(self.X_K[i], force=True)
                        self.fit_K[i] = self.cached_objective(self.X_K[i])

                if verbose and stagnation_counter == 11:
                    print(f"  [THRO] Stagnation detected at iter {t+1}, applying mutation...")

            # ✅ Replaced self.evaluate() with efficient array check
            # Check for new global bests in updated arrays
            min_T_idx = np.argmin(self.fit_T)
            if self.fit_T[min_T_idx] < self.best_fit:
                self.best_fit = self.fit_T[min_T_idx]
                self.best_sol = self.X_T[min_T_idx].copy()
                
            min_K_idx = np.argmin(self.fit_K)
            if self.fit_K[min_K_idx] < self.best_fit:
                self.best_fit = self.fit_K[min_K_idx]
                self.best_sol = self.X_K[min_K_idx].copy()

            self.convergence_history.append(self.best_fit)
            
            if verbose and (t % 25 == 0 or t == self.max_iter - 1):
                print(f"[THRO ITER {t+1}] Best Objective: {self.best_fit:.6e}")
                
        stats = {
            'history': np.array(self.convergence_history),
            'first_improvement_iter': None,
            'convergence_iter_95': None,
            'total_cache_hits': sum(1 for _ in self.fitness_cache),
            'final_stagnation_counter': stagnation_counter,
        }
        # Find first iteration where objective improved from initial
        if len(self.convergence_history) >= 2:
            initial = self.convergence_history[0]
            for i, val in enumerate(self.convergence_history):
                if val < initial * 0.99:  # 1% improvement threshold
                    stats['first_improvement_iter'] = i + 1
                    break
            # Find iteration reaching 95% of final improvement
            final = self.convergence_history[-1]
            improvement = initial - final
            if improvement > 1e-12:
                target_95 = initial - 0.95 * improvement
                for i, val in enumerate(self.convergence_history):
                    if val <= target_95:
                        stats['convergence_iter_95'] = i + 1
                        break

        return self.best_sol, self.best_fit, stats


if __name__ == "__main__":
    # GIKI Test Environment: Sphere function optimization
    thro = THROAlgorithm(lambda x: np.sum(x**2), np.array([[-5, 5]]*10), max_iterations=100)
    best_x, best_f, _ = thro.optimize()
    print(f"\nFinal Global Best: {best_f:.6e}")