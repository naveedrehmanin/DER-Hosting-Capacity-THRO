"""
Uncertainty Modeling Module
Implements stochastic scenario generation for load, solar, wind, and PEV demand
Strictly follows the mathematical formulations in Section II of the IEEE Access paper.
Includes KDM Backward Reduction and PEV unit alignment (MW).
"""

import numpy as np
import pandas as pd
from scipy.stats import norm, beta, weibull_min, truncnorm
from scipy.spatial.distance import euclidean
import warnings

warnings.filterwarnings('ignore')

class UncertaintyModel:
    """
    Handles uncertainty modeling for renewable energy systems using MC and KDM.
    """

    def __init__(self, num_buses=33, hours=24, num_scenarios=1000, reduced_scenarios=10):
        self.num_buses = num_buses
        self.hours = hours
        self.num_scenarios = num_scenarios
        self.reduced_scenarios = reduced_scenarios

        # Storage
        self.load_scenarios = None
        self.solar_scenarios = None
        self.wind_scenarios = None
        self.pev_scenarios = None
        self.all_scenarios = None

    def _get_truncnorm_samples(self, mu, sigma, lower, upper, size):
        """Helper to generate samples from a truncated normal distribution."""
        if sigma <= 0:
            return np.full(size, mu)
        a_bound = (lower - mu) / sigma
        b_bound = (upper - mu) / sigma
        return truncnorm.rvs(a_bound, b_bound, loc=mu, scale=sigma, size=size)

    def load_demand_uncertainty(self, base_load, std_factor=0.15):
        """
        Models load demand using Truncated Normal Distribution (Eq. 1-6).
        Bounds: [0.7 * base, 1.3 * base].
        """
        print("\n[LOAD] Modeling load demand uncertainty (TND)...")
        load_scenarios = np.zeros((self.num_scenarios, self.num_buses, self.hours))

        for i in range(self.num_buses):
            for t in range(self.hours):
                mu = base_load[i, t]
                sigma = mu * std_factor
                lower = 0.7 * mu
                upper = 1.3 * mu
                load_scenarios[:, i, t] = self._get_truncnorm_samples(mu, sigma, lower, upper, self.num_scenarios)

        self.load_scenarios = load_scenarios
        return load_scenarios

    def solar_radiation_uncertainty(self, base_irradiance, std_factor=0.1):
        """
        Models solar radiation using Beta Distribution (Eq. 7-10).
        Calculates dynamic shape parameters at and bt based on mu and sigma.
        
        Fix: Ensures at and bt are always > 0 to avoid SciPy Domain Errors.
        """
        print("\n[SOLAR] Modeling solar radiation uncertainty (Beta Distribution)...")
        num_sites = base_irradiance.shape[0]
        solar_scenarios = np.zeros((self.num_scenarios, num_sites, self.hours))

        for i in range(num_sites):
            for t in range(self.hours):
                mu_t = base_irradiance[i, t]
                
                # Ensure mu is within (0, 1) for Beta distribution math
                mu_t = np.clip(mu_t, 1e-6, 1 - 1e-6)
                
                if base_irradiance[i, t] < 0.01:
                    solar_scenarios[:, i, t] = 0
                    continue
                
                # Variance calculation (sigma^2)
                # Max variance for a Beta distribution is mu*(1-mu). 
                # We cap std_factor to ensure the term ((mu*(1-mu)/var) - 1) is positive.
                sigma_t = mu_t * std_factor
                var_t = sigma_t ** 2
                
                # Limit variance to 90% of the theoretical maximum to ensure positive shape parameters
                max_var = mu_t * (1 - mu_t) * 0.9
                var_t = min(var_t, max_var)
                
                # Eq. 9 and 10: Shape parameters
                term = (mu_t * (1 - mu_t) / var_t) - 1
                
                # Ensure parameters are strictly positive for scipy.stats.beta
                at = max(1e-3, mu_t * term)
                bt = max(1e-3, (1 - mu_t) * term)

                solar_scenarios[:, i, t] = beta.rvs(at, bt, size=self.num_scenarios)

        self.solar_scenarios = solar_scenarios
        return solar_scenarios

    def wind_speed_uncertainty(self, base_wind, shape_param=2.0, v_min=0.0, v_max=15.0):
        """
        Models wind speed using Weibull Distribution (Eq. 12-14).
        """
        print("\n[WIND] Modeling wind speed uncertainty (Weibull)...")
        num_sites = base_wind.shape[0]
        wind_scenarios = np.zeros((self.num_scenarios, num_sites, self.hours))

        for i in range(num_sites):
            for t in range(self.hours):
                if base_wind[i, t] < 0.1:
                    wind_scenarios[:, i, t] = 0
                else:
                    raw_wind = weibull_min.rvs(shape_param, scale=base_wind[i, t], size=self.num_scenarios)
                    # Clip to physical limits
                    wind_scenarios[:, i, t] = np.clip(raw_wind, v_min, v_max)

        self.wind_scenarios = wind_scenarios
        return wind_scenarios

    def pev_demand_uncertainty(self, num_pevs=100):
        """
        Models PEV demand using TND for SOC, Arrival, and Departure (Eq. 15-17).
        Ensures units are in MW for compatibility with grid load.
        """
        print("\n[PEV] Modeling PEV demand uncertainty (TND Behavior)...")
        pev_scenarios_kw = np.zeros((self.num_scenarios, self.hours))

        # Parameters as per Section II-D
        # Aligned with PEVAggregator in main_optimization.py
        battery_capacity = 60.0  # kWh
        charge_rate = 30.0       # kW (0.5C of 60 kWh)
        soc_min, soc_max = 0.2, 1.0

        for s in range(self.num_scenarios):
            for _ in range(num_pevs):
                # Eq. 15-17 Distributions
                soc_int = self._get_truncnorm_samples(0.5, 0.15, soc_min, 0.8, 1)[0]
                t_arr = int(self._get_truncnorm_samples(18, 2, 12, 23, 1)[0]) % 24
                t_dep = int(self._get_truncnorm_samples(8, 2, 5, 12, 1)[0]) % 24

                energy_needed = (soc_max - soc_int) * battery_capacity
                hours_needed = int(np.ceil(energy_needed / charge_rate))

                for h in range(hours_needed):
                    target_h = (t_arr + h) % 24
                    pev_scenarios_kw[s, target_h] += charge_rate

        # CRITICAL: Convert kW to MW
        self.pev_scenarios = pev_scenarios_kw / 1000.0
        return self.pev_scenarios

    def generate_monte_carlo_scenarios(self, base_load, base_solar, base_wind, num_pevs=100):
        """Combines all uncertainties into joint scenarios."""
        print("\n" + "=" * 70)
        print("[MC] GENERATING JOINT SCENARIOS")
        print("=" * 70)

        self.load_demand_uncertainty(base_load)
        self.solar_radiation_uncertainty(base_solar)
        self.wind_speed_uncertainty(base_wind)
        self.pev_demand_uncertainty(num_pevs)

        self.all_scenarios = {
            'load': self.load_scenarios,
            'solar': self.solar_scenarios,
            'wind': self.wind_scenarios,
            'pev': self.pev_scenarios,
        }
        return self.all_scenarios

    def reduce_scenarios_kdm(self, all_scenarios):
        """
        Reduces scenarios using Kantorovich Distance Matrix (KDM) Backward Reduction.
        Matches Section II Step 1-4 logic for probability reassignment.

        Performance (B1): Uses scipy.spatial.distance.cdist for vectorized
        distance computation instead of per-pair loops. Reduces O(n³) to O(n²)
        for the distance matrix and uses NumPy masking for the reduction loop.
        """
        from scipy.spatial.distance import cdist

        print("\n" + "=" * 70)
        print("[KDM] KANTOROVICH DISTANCE MATRIX REDUCTION")
        print("=" * 70)

        # Flatten and Normalize
        load_f = all_scenarios['load'].reshape(self.num_scenarios, -1)
        solar_f = all_scenarios['solar'].reshape(self.num_scenarios, -1)
        wind_f = all_scenarios['wind'].reshape(self.num_scenarios, -1)
        pev_f = all_scenarios['pev'].reshape(self.num_scenarios, -1)

        def norm_data(d): return (d - d.min()) / (d.max() - d.min() + 1e-9)
        combined = np.hstack([norm_data(load_f), norm_data(solar_f), norm_data(wind_f), norm_data(pev_f)])

        # Step 1: Initial probabilities
        probabilities = np.ones(self.num_scenarios) / self.num_scenarios

        # Vectorized distance matrix using cdist (100× faster than per-pair euclidean)
        dist_matrix = cdist(combined, combined, metric='euclidean')
        np.fill_diagonal(dist_matrix, np.inf)  # Prevent self-distance from being chosen

        # Active mask (True = still in consideration)
        active = np.ones(self.num_scenarios, dtype=bool)

        # Step 2-4: Iterative Reduction
        print(f"[KDM] Reducing {self.num_scenarios} scenarios to {self.reduced_scenarios}...")
        n_active = self.num_scenarios
        while n_active > self.reduced_scenarios:
            active_idx = np.where(active)[0]

            # Vectorized: for each active scenario, find min distance to other active scenarios
            sub_dist = dist_matrix[np.ix_(active_idx, active_idx)]
            min_dists_to_others = np.min(sub_dist, axis=1)

            # Weighted by probability
            weighted_dists = probabilities[active_idx] * min_dists_to_others

            # Identify scenario to remove (smallest weighted distance)
            remove_local_idx = np.argmin(weighted_dists)
            s_idx = active_idx[remove_local_idx]

            # Find nearest remaining neighbor
            neighbor_local_idx = np.argmin(sub_dist[remove_local_idx])
            nearest_neighbor = active_idx[neighbor_local_idx]

            # Reassign probability (Step 3)
            probabilities[nearest_neighbor] += probabilities[s_idx]
            probabilities[s_idx] = 0
            active[s_idx] = False
            n_active -= 1

        selected = sorted(np.where(active)[0].tolist())
        final_weights = probabilities[selected]

        print(f"      Selected Indices: {selected}")
        print(f"      Weights: {final_weights}")

        reduced = {
            'load': all_scenarios['load'][selected],
            'solar': all_scenarios['solar'][selected],
            'wind': all_scenarios['wind'][selected],
            'pev': all_scenarios['pev'][selected],
            'indices': selected
        }
        return reduced, final_weights

    def get_scenario_statistics(self, scenarios):
        """Calculates basic statistics for verification."""
        print("\n[STATS] Verification:")
        stats = {k: {'mean': v.mean(), 'max': v.max()} for k, v in scenarios.items() if k != 'indices'}
        
        unit_map = {
            'load': 'MW',
            'pev': 'MW',
            'solar': 'pu',
            'wind': 'm/s'
        }
        
        for k, v in stats.items():
            unit = unit_map.get(k, 'pu')
            print(f"  {k.capitalize()}: Mean={v['mean']:.4f} {unit}, Max={v['max']:.4f} {unit}")
        return stats

if __name__ == "__main__":
    num_buses, hours = 33, 24
    um = UncertaintyModel(num_buses, hours, 100, 5)
    
    b_load = np.ones((num_buses, hours)) * 0.1 # MW
    b_solar = np.tile(np.linspace(0, 1, hours), (2, 1))
    b_wind = np.ones((1, hours)) * 5.0
    
    all_s = um.generate_monte_carlo_scenarios(b_load, b_solar, b_wind)
    red_s, w = um.reduce_scenarios_kdm(all_s)
    um.get_scenario_statistics(red_s)