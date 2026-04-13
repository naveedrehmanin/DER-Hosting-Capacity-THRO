import numpy as np


# ============================================================
# BASE CLASS: OPTIMIZERS WITH FITNESS CACHING
# ============================================================

class OptimizerBase:
    """
    Base class for metaheuristic optimizers with fitness caching.
    
    ADVANTAGE: Eliminates ~60 lines of duplicate fitness_cache code
    across PSO, GA, and THRO algorithms. Single source of truth for
    caching logic.
    """
    
    def __init__(self, objective_func, bounds, seed=42):
        self.objective_func = objective_func
        self.bounds = np.array(bounds, dtype=float)
        self.rng = np.random.default_rng(seed)
        self.fitness_cache = {}
        self.convergence_history = []
    
    def cached_objective(self, x):
        """Evaluate objective with caching to avoid redundant calculations."""
        key = tuple(np.round(x, 4))
        if key not in self.fitness_cache:
            self.fitness_cache[key] = self.objective_func(x)
        return self.fitness_cache[key]
    
    def compute_convergence_stats(self):
        """Compute standard convergence statistics from history."""
        stats = {
            'history': np.array(self.convergence_history),
            'first_improvement_iter': None,
            'convergence_iter_95': None,
            'total_cache_hits': len(self.fitness_cache),
        }
        if len(self.convergence_history) >= 2:
            initial = self.convergence_history[0]
            for i, val in enumerate(self.convergence_history):
                if val < initial * 0.99:
                    stats['first_improvement_iter'] = i + 1
                    break
            final = self.convergence_history[-1]
            improvement = initial - final
            if improvement > 1e-12:
                target_95 = initial - 0.95 * improvement
                for i, val in enumerate(self.convergence_history):
                    if val <= target_95:
                        stats['convergence_iter_95'] = i + 1
                        break
        return stats


class PSOAlgorithm(OptimizerBase):
    """Particle Swarm Optimization with base class fitness caching."""
    
    def __init__(
        self,
        objective_func,
        bounds,
        population_size=30,
        max_iterations=100,
        w=0.7,
        c1=1.5,
        c2=1.5,
        seed=42,
    ):
        super().__init__(objective_func, bounds, seed=seed)
        self.pop_size = population_size
        self.max_iter = max_iterations
        self.num_vars = self.bounds.shape[0]
        self.w = w
        self.c1 = c1
        self.c2 = c2

        self.X = None
        self.V = None
        self.fit = None

        self.pbest_X = None
        self.pbest_fit = None

        self.gbest_X = None
        self.gbest_fit = float("inf")

    def initialize(self):
        lb = self.bounds[:, 0]
        ub = self.bounds[:, 1]
        span = ub - lb

        self.X = self.rng.uniform(lb, ub, size=(self.pop_size, self.num_vars))
        self.V = self.rng.uniform(-0.1 * span, 0.1 * span, size=(self.pop_size, self.num_vars))
        self.fit = np.array([self.cached_objective(x) for x in self.X])

        self.pbest_X = self.X.copy()
        self.pbest_fit = self.fit.copy()

        idx = np.argmin(self.fit)
        self.gbest_fit = self.fit[idx]
        self.gbest_X = self.X[idx].copy()

    def optimize(self, verbose=True):
        self.initialize()
        lb = self.bounds[:, 0]
        ub = self.bounds[:, 1]
        vmax = 0.2 * (ub - lb)

        for t in range(self.max_iter):
            r1 = self.rng.random((self.pop_size, self.num_vars))
            r2 = self.rng.random((self.pop_size, self.num_vars))

            self.V = (
                self.w * self.V
                + self.c1 * r1 * (self.pbest_X - self.X)
                + self.c2 * r2 * (self.gbest_X - self.X)
            )
            self.V = np.clip(self.V, -vmax, vmax)

            self.X = np.clip(self.X + self.V, lb, ub)
            self.fit = np.array([self.cached_objective(x) for x in self.X])

            improved = self.fit < self.pbest_fit
            self.pbest_X[improved] = self.X[improved]
            self.pbest_fit[improved] = self.fit[improved]

            idx = np.argmin(self.pbest_fit)
            if self.pbest_fit[idx] < self.gbest_fit:
                self.gbest_fit = self.pbest_fit[idx]
                self.gbest_X = self.pbest_X[idx].copy()

            self.convergence_history.append(self.gbest_fit)

            if verbose and (t % 25 == 0 or t == self.max_iter - 1):
                print(f"[PSO ITER {t+1}] Best Objective: {self.gbest_fit:.6e}")

        stats = self.compute_convergence_stats()
        return self.gbest_X, self.gbest_fit, stats


class GAAlgorithm(OptimizerBase):
    """Genetic Algorithm with base class fitness caching."""
    
    def __init__(
        self,
        objective_func,
        bounds,
        population_size=30,
        max_iterations=100,
        crossover_rate=0.9,
        mutation_rate=0.1,
        elite_frac=0.1,
        tournament_k=3,
        seed=42,
    ):
        super().__init__(objective_func, bounds, seed=seed)
        self.pop_size = population_size
        self.max_iter = max_iterations
        self.num_vars = self.bounds.shape[0]
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.elite_frac = elite_frac
        self.tournament_k = tournament_k

        self.X = None
        self.fit = None
        self.best_X = None
        self.best_fit = float("inf")

    def initialize(self):
        lb = self.bounds[:, 0]
        ub = self.bounds[:, 1]
        self.X = self.rng.uniform(lb, ub, size=(self.pop_size, self.num_vars))
        self.fit = np.array([self.cached_objective(x) for x in self.X])

        idx = np.argmin(self.fit)
        self.best_fit = self.fit[idx]
        self.best_X = self.X[idx].copy()

    def tournament_select(self):
        idxs = self.rng.integers(0, self.pop_size, size=self.tournament_k)
        best_idx = idxs[np.argmin(self.fit[idxs])]
        return self.X[best_idx].copy()

    def crossover(self, p1, p2):
        if self.rng.random() > self.crossover_rate:
            return p1.copy(), p2.copy()

        alpha = self.rng.random(self.num_vars)
        c1 = alpha * p1 + (1 - alpha) * p2
        c2 = alpha * p2 + (1 - alpha) * p1
        return c1, c2

    def mutate(self, x):
        lb = self.bounds[:, 0]
        ub = self.bounds[:, 1]
        span = ub - lb

        mask = self.rng.random(self.num_vars) < self.mutation_rate
        noise = self.rng.normal(0.0, 0.1, self.num_vars) * span
        x_new = x + mask * noise
        return np.clip(x_new, lb, ub)

    def optimize(self, verbose=True):
        self.initialize()

        elite_count = max(1, int(self.elite_frac * self.pop_size))

        for t in range(self.max_iter):
            idx_sort = np.argsort(self.fit)
            self.X = self.X[idx_sort]
            self.fit = self.fit[idx_sort]

            elites = self.X[:elite_count].copy()
            new_pop = [e.copy() for e in elites]

            while len(new_pop) < self.pop_size:
                p1 = self.tournament_select()
                p2 = self.tournament_select()
                c1, c2 = self.crossover(p1, p2)
                c1 = self.mutate(c1)
                c2 = self.mutate(c2)
                new_pop.append(c1)
                if len(new_pop) < self.pop_size:
                    new_pop.append(c2)

            self.X = np.array(new_pop[:self.pop_size])
            self.fit = np.array([self.cached_objective(x) for x in self.X])

            idx = np.argmin(self.fit)
            if self.fit[idx] < self.best_fit:
                self.best_fit = self.fit[idx]
                self.best_X = self.X[idx].copy()

            self.convergence_history.append(self.best_fit)

            if verbose and (t % 25 == 0 or t == self.max_iter - 1):
                print(f"[GA ITER {t+1}] Best Objective: {self.best_fit:.6e}")

        stats = self.compute_convergence_stats()
        return self.best_X, self.best_fit, stats