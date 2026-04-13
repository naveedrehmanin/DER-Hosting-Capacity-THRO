"""
Complete Workflow Demo
Integrates uncertainty modeling, THRO optimization, and hosting capacity analysis
Designed for Google Colab or local execution
"""

import os, sys
import json
# Add script directory to sys.path so local imports work when running from VS Code / other IDEs
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
import warnings
from copy import deepcopy

warnings.filterwarnings('ignore')

# Import custom modules
try:
    from uncertainty_model import UncertaintyModel
    from thro_algorithm import THROAlgorithm
    from main_optimization import HostingCapacityOptimizer
except ImportError:
    print("Warning: Custom modules not found. Ensure the required .py files are in the same directory.")
    raise

EXPERIMENT_CONFIG = {
    "objective": {
        "w_hc": 0.60,   # Paper Table II
        "w_loss": 0.20,  # Paper Table II
        "w_vdi": 0.20,   # Paper Table II
    },
    "network": {
        "v_min_pu": 0.95,
        "v_max_pu": 1.05,
        "max_total_dg_mw": 3.0,  # Updated default from sensitivity sweep knee-point
        "wt_capacity_bounds_mw": [0.8, 0.8, 0.8],  # Raise WT site upper bounds from 0.6 MW
        "weak_zone_buses": [17, 18, 19],
        "weak_zone_target_bus": 18,
        "dg_inverter_oversize": 1.10,
        "dg_q_limit_pu": 0.44,
        "vv_v1_pu": 0.92,
        "vv_v2_pu": 0.98,
        "vv_v3_pu": 1.02,
        "vv_v4_pu": 1.08,
    },
    "feeder_base": {
        "base_kv": 12.66,
        "base_mva": 10.0,
        "source_pu": 1.00,
        "peak_load_mw": 3.715,
        "peak_load_mvar": 2.30,
    },
    "penalties": {
        "w_voltage": 500.0,
        "w_thermal": 500.0,
        "w_soc": 5.0,
        "w_statcom_uv": 35.0,
        "w_bess_uv": 20.0,
        "w_pev_uv": 12.0,
        "w_bess_support": 6.0,
        "w_pev_support": 6.0,
        "w_gating": 20.0,
    },
    "soc_policy": {
        "pev_initial_soc": 0.6,
        "bess_initial_soc": 0.5,
        "pev_terminal_soc_target": 0.6,
        "bess_terminal_soc_target": 0.5,
        "pev_charge_eff": 0.95,
        "pev_discharge_eff": 0.95,
        "bess_charge_eff": 0.92,
        "bess_discharge_eff": 0.92,
        "bess_min_duration_h": 2.0,
        "bess_capacity_bounds_mwh": [1.6, 4.0],
        "pev_station_power_cap_mw": 0.77,
    },
    "optimization": {
        "population_size": 25,
        "max_iterations": 40,
    },
    "uncertainty": {
        "n_monte_carlo": 100,
        "n_reduced_scenarios": 10,
    },
    "schedule_reduction": {
        "time_blocks": [
            [0, 1, 2, 3],
            [4, 5, 6, 7],
            [8, 9, 10, 11],
            [12, 13, 14, 15],
            [16, 17, 18, 19],
            [20, 21, 22, 23],
        ],
    },
    "benchmarking": {
        "enabled": True,
        "algorithms": ["THRO", "PSO", "GA"],
        "n_runs": 10,
        "random_seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        "population_size": 30,
        "max_iterations": 100,
    },
}

class CompleteWorkflowDemo:
    """
    Complete hosting capacity optimization workflow
    
    Steps:
        1. Load network data (IEEE 33-bus)
        2. Generate Monte Carlo uncertainty scenarios
        3. Reduce scenarios using KDM method
        4. Run THRO optimization
        5. Analyze results
        6. Export reports

    - BESS is modeled as a centralized controllable storage unit
      with block schedules expanded to hourly values for simulation/export.
    """
    
    def __init__(self, network_name="IEEE33", num_buses=33, hours=24, config=None):
        """
        Initialize workflow
        
        Parameters:
            network_name: Network identifier
            num_buses: Number of buses
            hours: Planning horizon (hours)
        """
        self.network_name = network_name
        self.num_buses = num_buses
        self.hours = hours
        self.config = deepcopy(config if config is not None else EXPERIMENT_CONFIG)
        self.objective_cfg = self.config.get("objective", {})
        self.network_cfg = self._get_config_section("network_limits")
        self.feeder_cfg = self.config.get("feeder_base", {})
        self.penalty_cfg = self.config.get("penalties", {})
        self.soc_cfg = self.config.get("soc_policy", {})
        self.optim_cfg = self.config.get("optimization", {})
        self.uncertainty_cfg = self.config.get("uncertainty", {})
        self.schedule_cfg = self.config.get("schedule_reduction", {})
        self.benchmark_cfg = self.config.get("benchmarking", {})
        
        # DER configuration (must match main_optimization.py)
        self.num_bess = 1
        self.pev_buses = [3, 26, 28]
        self.num_pevs = 100  # aggregated fleet

        # Network data
        self.base_load = None
        self.base_load_reactive = None
        self.base_solar = None
        self.base_wind = None
        
        # Scenario data
        self.all_scenarios = None
        self.reduced_scenarios = None
        self.scenario_weights = None
        
        # Optimization results
        self.best_solution = None
        self.best_fitness = None
        self.optimization_stats = None
        self.last_run_context = {}

        self.optimizer = self._create_optimizer()
        
        print("\n" + "="*70)
        print("COMPLETE WORKFLOW DEMO")
        print("="*70)
        print(f"Network: {network_name}")
        print(f"Buses: {num_buses}")
        print(f"Time horizon: {hours} hours")

    def _get_config_section(self, section):
        aliases = {
            "network_limits": ["network_limits", "network"],
            "network": ["network", "network_limits"],
        }
        merged = {}
        for name in aliases.get(section, [section]):
            value = self.config.get(name, {})
            if isinstance(value, dict):
                merged.update(value)
        return merged

    def _get_config_value(self, section, key, default):
        return self._get_config_section(section).get(key, default)

    def _create_optimizer(
        self,
        pv_sites=None,
        wt_sites=None,
        pev_buses=None,
        statcom_buses=None,
        bess_buses=None,
        config=None,
    ):
        return HostingCapacityOptimizer(
            network_name=self.network_name,
            num_buses=self.num_buses,
            pv_sites=[2, 9] if pv_sites is None else pv_sites,
            wt_sites=[17, 27, 33] if wt_sites is None else wt_sites,
            pev_buses=self.pev_buses if pev_buses is None else pev_buses,
            statcom_buses=[17, 25] if statcom_buses is None else statcom_buses,  # Paper Sec V-A
            bess_buses=[18] if bess_buses is None else bess_buses,
            base_kv=float(self._get_config_value("feeder_base", "base_kv", 12.66)),
            base_mva=float(self._get_config_value("feeder_base", "base_mva", 10.0)),
            config=self.config if config is None else config,
        )

    @staticmethod
    def _normalize_algorithm_name(name):
        return str(name).strip().lower()

    def _get_benchmark_settings(self):
        algorithms = self.benchmark_cfg.get("algorithms", ["THRO", "PSO", "GA"])
        normalized_algorithms = [self._normalize_algorithm_name(name) for name in algorithms]
        valid_algorithms = {"thro", "pso", "ga"}
        invalid = [name for name in normalized_algorithms if name not in valid_algorithms]
        if invalid:
            raise ValueError(f"Unsupported benchmarking algorithms: {invalid}")

        n_runs = int(self.benchmark_cfg.get("n_runs", 10))
        seeds = [int(seed) for seed in self.benchmark_cfg.get("random_seeds", list(range(n_runs)))]
        if len(seeds) < n_runs:
            raise ValueError("benchmarking.random_seeds must provide at least n_runs explicit seeds.")

        return {
            "enabled": bool(self.benchmark_cfg.get("enabled", True)),
            "algorithms": normalized_algorithms,
            "display_algorithms": [name.upper() for name in normalized_algorithms],
            "n_runs": n_runs,
            "seeds": seeds[:n_runs],
            "population_size": int(self.benchmark_cfg.get("population_size", 30)),
            "max_iterations": int(self.benchmark_cfg.get("max_iterations", 100)),
        }

    @staticmethod
    def _build_bounds_summary(bounds):
        bounds_arr = np.asarray(bounds, dtype=float)
        return {
            "dimension": int(bounds_arr.shape[0]),
            "bounds_shape": list(bounds_arr.shape),
            "lower_bound_min": float(np.min(bounds_arr[:, 0])),
            "lower_bound_max": float(np.max(bounds_arr[:, 0])),
            "upper_bound_min": float(np.min(bounds_arr[:, 1])),
            "upper_bound_max": float(np.max(bounds_arr[:, 1])),
        }

    def _build_config_summary(self, overrides=None):
        time_blocks = self.config.get("schedule_reduction", {}).get("time_blocks", [])
        benchmark_settings = self._get_benchmark_settings()
        summary = {
            "population_size": self._get_config_value("optimization", "population_size", 25),
            "max_iterations": self._get_config_value("optimization", "max_iterations", 40),
            "reduced_scenario_count": self._get_config_value("uncertainty", "n_reduced_scenarios", 10),
            "monte_carlo_count": self._get_config_value("uncertainty", "n_monte_carlo", 100),
            "max_total_dg_mw": self._get_config_value("network_limits", "max_total_dg_mw", 5.2),
            "dg_bound_total_mw": float(self.optimizer.dg_capacity_upper_bound_mw),
            "hc_normalization_mw": float(self.optimizer.hc_norm_denom_mw),
            "feeder_base": {
                "base_kv": self._get_config_value("feeder_base", "base_kv", 12.66),
                "base_mva": self._get_config_value("feeder_base", "base_mva", 10.0),
                "peak_load_mw": self._get_config_value("feeder_base", "peak_load_mw", 3.715),
                "peak_load_mvar": self._get_config_value("feeder_base", "peak_load_mvar", 2.30),
            },
            "objective_weights": {
                "w_hc": self._get_config_value("objective", "w_hc", 0.60),
                "w_loss": self._get_config_value("objective", "w_loss", 0.20),
                "w_vdi": self._get_config_value("objective", "w_vdi", 0.20),
            },
            "penalty_weights": {
                "w_voltage": self._get_config_value("penalties", "w_voltage", 80.0),
                "w_thermal": self._get_config_value("penalties", "w_thermal", 10.0),
                "w_soc": self._get_config_value("penalties", "w_soc", 5.0),
            },
            "time_block_count": len(time_blocks),
            "time_blocks": time_blocks,
            "benchmarking": {
                "enabled": benchmark_settings["enabled"],
                "algorithms": benchmark_settings["display_algorithms"],
                "n_runs": benchmark_settings["n_runs"],
                "random_seeds": benchmark_settings["seeds"],
                "population_size": benchmark_settings["population_size"],
                "max_iterations": benchmark_settings["max_iterations"],
            },
        }
        if overrides:
            summary.update(overrides)
        return summary

    def _write_config_snapshot(self, path, overrides=None):
        payload = {
            "experiment_config": self.config,
            "summary": self._build_config_summary(overrides),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    
    # ========================================================================
    # STEP 1: LOAD NETWORK DATA
    # ========================================================================
    
    def load_network_data(self):
        """Load base load profiles - FIXED scaling"""
        print("\n" + "=" * 70)
        print("[STEP 1] LOADING NETWORK DATA")
        print("=" * 70)
        
        # Hourly load multipliers (fraction of PEAK load)
        # Peak = 1.0 at hour 19 (evening), minimum ~0.4 at hour 4 (night)
        load_multipliers = np.array([
            0.50, 0.45, 0.42, 0.40, 0.42, 0.48,  # 0-5: night
            0.55, 0.65, 0.75, 0.85, 0.90, 0.88,  # 6-11: morning
            0.85, 0.82, 0.80, 0.82, 0.88, 0.95,  # 12-17: afternoon
            1.00, 0.98, 0.92, 0.85, 0.70, 0.55   # 18-23: evening/night
        ])
        
        peak_load_mw = float(self._get_config_value("feeder_base", "peak_load_mw", 3.715))
        peak_load_mvar = float(self._get_config_value("feeder_base", "peak_load_mvar", 2.30))
        
        # Build non-uniform active/reactive bus weights from ieee33.dss.
        dss_path = os.path.join(BASE_DIR, "ieee33.dss")
        if not os.path.exists(dss_path):
            raise FileNotFoundError(f"IEEE33 DSS file not found at: {dss_path}")
        
        bus_kw = np.zeros(self.num_buses, dtype=float)
        bus_kvar = np.zeros(self.num_buses, dtype=float)
        
        import re
        with open(dss_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line_s = line.strip()
                if not line_s.lower().startswith("new load."):
                    continue
                m_bus = re.search(r"(?i)\bBus1\s*=\s*([^\s]+)", line_s)
                m_kw = re.search(r"(?i)\bkW\s*=\s*([0-9.]+)", line_s)
                m_kvar = re.search(r"(?i)\bkvar\s*=\s*([0-9.]+)", line_s)
                if not (m_bus and m_kw and m_kvar):
                    continue
                
                bus_name = m_bus.group(1).lower()
                kw = float(m_kw.group(1))
                kvar = float(m_kvar.group(1))
                
                m_idx = re.match(r"bus(\d+)", bus_name)
                if not m_idx:
                    continue
                b = int(m_idx.group(1))
                if 1 <= b <= self.num_buses:
                    bus_kw[b - 1] += kw
                    bus_kvar[b - 1] += kvar
        
        if bus_kw.sum() <= 0:
            raise ValueError("Parsed zero total kW from ieee33.dss; cannot build non-uniform weights.")
        if bus_kvar.sum() <= 0:
            raise ValueError("Parsed zero total kvar from ieee33.dss; cannot build reactive load weights.")
        
        bus_kw_weights = bus_kw / bus_kw.sum()
        bus_kvar_weights = bus_kvar / bus_kvar.sum()
        
        self.base_load = np.zeros((self.num_buses, self.hours))
        self.base_load_reactive = np.zeros((self.num_buses, self.hours))
        
        for h in range(self.hours):
            hourly_total = peak_load_mw * load_multipliers[h]
            hourly_total_q = peak_load_mvar * load_multipliers[h]
            self.base_load[:, h] = hourly_total * bus_kw_weights
            self.base_load_reactive[:, h] = hourly_total_q * bus_kvar_weights
            
        print(f"  Load profile shape: {self.base_load.shape}")
        print(f"  Peak load target (hour 18): {self.base_load[:, 18].sum():.3f} MW")
        print(f"  Peak reactive target (hour 18): {self.base_load_reactive[:, 18].sum():.3f} MVAR")
        print(f"  Min load (hour 3): {self.base_load[:, 3].sum():.3f} MW")
        print(f"  Min reactive (hour 3): {self.base_load_reactive[:, 3].sum():.3f} MVAR")
        print(f"  Hour 12 load: {self.base_load[:, 12].sum():.3f} MW")
        print(f"  Hour 12 reactive: {self.base_load_reactive[:, 12].sum():.3f} MVAR")
        
        # Solar profile (0-1 scale, peaks at noon)
        solar_profile = np.array([
            0.0, 0.0, 0.0, 0.0, 0.0, 0.05,      # 0-5
            0.15, 0.35, 0.60, 0.80, 0.95, 1.00, # 6-11 (peak at 11)
            1.00, 0.95, 0.85, 0.70, 0.45, 0.20, # 12-17
            0.05, 0.0, 0.0, 0.0, 0.0, 0.0       # 18-23
        ])
        self.base_solar = np.tile(solar_profile, (2, 1))  # 2 PV sites
        print(f"  Solar profile shape: {self.base_solar.shape}")
        print(f"  Solar peak: {self.base_solar.max():.3f}")
        
        # Wind profile (m/s, higher at night/morning)
        wind_profile = np.array([
            6.0, 6.5, 7.0, 7.5, 8.0, 7.5,  # 0-5: night (higher)
            7.0, 6.0, 5.0, 4.5, 4.0, 4.0,  # 6-11: morning decline
            4.5, 5.0, 5.5, 6.0, 6.5, 7.0,  # 12-17: afternoon rise
            7.5, 8.0, 7.5, 7.0, 6.5, 6.0   # 18-23: evening
        ])
        self.base_wind = np.tile(wind_profile, (3, 1))  # 3 WT sites
        print(f"  Wind profile shape: {self.base_wind.shape}")
        print(f"  Wind speed range: [{self.base_wind.min():.1f}, {self.base_wind.max():.1f}] m/s")
        
        print("[DONE] Network data loaded")
    
    # ========================================================================
    # STEP 2: GENERATE MONTE CARLO SCENARIOS
    # ========================================================================
    
    def generate_scenarios(self, num_scenarios=None, reduced_scenarios=None):
        """
        Generate Monte Carlo scenarios for uncertainties
        """
        if num_scenarios is None:
            num_scenarios = self._get_config_value("uncertainty", "n_monte_carlo", 1000)
        if reduced_scenarios is None:
            reduced_scenarios = self._get_config_value("uncertainty", "n_reduced_scenarios", 10)

        print("\n" + "="*70)
        print("[STEP 2] GENERATING MONTE CARLO SCENARIOS")
        print("="*70)
        
        # Initialize uncertainty model
        um = UncertaintyModel(
            num_buses=self.num_buses,
            hours=self.hours,
            num_scenarios=num_scenarios,
            reduced_scenarios=reduced_scenarios
        )
        
        # Generate scenarios
        # NOTE:
        # PEV uncertainty here represents availability / baseline demand only.
        # Actual PEV charging/discharging schedules are decision variables
        # handled inside HostingCapacityOptimizer.
        self.all_scenarios = um.generate_monte_carlo_scenarios(
            self.base_load,
            self.base_solar,
            self.base_wind,
            num_pevs=self.num_pevs
        )
        
        # Get statistics
        stats = um.get_scenario_statistics(self.all_scenarios)
        
        print("\n[DONE] Scenarios generated")
        
        return um, stats
    
    # ========================================================================
    # STEP 3: REDUCE SCENARIOS (KDM)
    # ========================================================================
    
    def reduce_scenarios(self, um):
        """
        Reduce scenarios using Kantorovich Distance Matrix method
        """
        print("\n" + "="*70)
        print("[STEP 3] REDUCING SCENARIOS (KDM)")
        print("="*70)
        
        # Reduce scenarios
        reduced_scenarios, weights = um.reduce_scenarios_kdm(self.all_scenarios)
        
        # Store results
        self.reduced_scenarios = reduced_scenarios
        self.scenario_weights = weights
        
        print("\n[DONE] Scenarios reduced")
        
        return reduced_scenarios, weights

    def prepare_optimization_inputs(self, num_scenarios=None, reduced_scenarios=None):
        """
        Run workflow steps 1-3 once and return shared optimization inputs.

        This keeps algorithm comparisons consistent by reusing the same
        reduced scenario set and weights for each optimizer.
        """
        if num_scenarios is None:
            num_scenarios = self._get_config_value("uncertainty", "n_monte_carlo", 1000)
        if reduced_scenarios is None:
            reduced_scenarios = self._get_config_value("uncertainty", "n_reduced_scenarios", 10)

        self.load_network_data()
        um, stats = self.generate_scenarios(num_scenarios, reduced_scenarios)
        reduced_scenarios_data, weights = self.reduce_scenarios(um)
        self.last_run_context.update(
            {
                "num_scenarios": num_scenarios,
                "reduced_scenarios": reduced_scenarios,
            }
        )
        return reduced_scenarios_data, weights, stats
    
    # ========================================================================
    # STEP 4: RUN OPTIMIZATION
    # ========================================================================
    
    def run_optimization(self, reduced_scenarios, weights,
                         population_size=None, max_iterations=None, algorithm="thro",
                         seed=42, optimizer=None, verbose=True):
        if population_size is None:
            population_size = self._get_config_value("optimization", "population_size", 25)
        if max_iterations is None:
            max_iterations = self._get_config_value("optimization", "max_iterations", 40)
        active_optimizer = optimizer if optimizer is not None else self.optimizer

        print("\n" + "="*70)
        print("[STEP 4] RUNNING OPTIMIZATION")
        print("="*70)
        print(f"       Algorithm: {algorithm.upper()}")
        print(
            f"       BESS Units: {self.num_bess} "
            f"({active_optimizer.num_time_blocks}-block schedule, expanded to 24h)"
        )
        print(f"       PEV Fleet: {self.num_pevs} vehicles (power-controlled)")
        print(f"       STATCOM: 2 units (reactive support)")
        print(f"       Seed: {seed}")

        best_x, best_f, stats = active_optimizer.run_optimization(
            reduced_scenarios,
            weights,
            population_size=population_size,
            max_iterations=max_iterations,
            algorithm=algorithm,
            seed=seed,
            verbose=verbose,
        )

        self.optimizer = active_optimizer
        self.best_solution = best_x
        self.best_fitness = best_f
        self.optimization_stats = stats
        self.last_run_context.update(
            {
                "population_size": population_size,
                "max_iterations": max_iterations,
                "algorithm": algorithm,
                "seed": seed,
            }
        )
        
        print("\n[DONE] Optimization complete")
        
        return active_optimizer, best_x, best_f, stats

    def compare_algorithms(
        self,
        algorithms=("thro", "pso", "ga"),
        num_scenarios=None,
        reduced_scenarios=None,
        population_size=None,
        max_iterations=None,
        output_csv="optimizer_comparison_results.csv",
    ):
        """
        Compare multiple optimizers on the same reduced scenario set.
        """
        if num_scenarios is None:
            num_scenarios = self._get_config_value("uncertainty", "n_monte_carlo", 100)
        if reduced_scenarios is None:
            reduced_scenarios = self._get_config_value("uncertainty", "n_reduced_scenarios", 10)
        if population_size is None:
            population_size = self._get_config_value("optimization", "population_size", 25)
        if max_iterations is None:
            max_iterations = self._get_config_value("optimization", "max_iterations", 40)

        print("\n" + "=" * 70)
        print("ALGORITHM COMPARISON")
        print("=" * 70)

        reduced_scenarios_data, weights, _ = self.prepare_optimization_inputs(
            num_scenarios=num_scenarios,
            reduced_scenarios=reduced_scenarios,
        )

        results = []
        for algo in algorithms:
            algo_name = str(algo).lower()
            print("\n" + "#" * 80)
            print(f"RUNNING {algo_name.upper()}")
            print("#" * 80)

            optimizer_instance = self._create_optimizer()
            start_time = time.perf_counter()
            optimizer, best_x, best_f, stats = self.run_optimization(
                reduced_scenarios_data,
                weights,
                population_size=population_size,
                max_iterations=max_iterations,
                algorithm=algo_name,
                seed=42,
                optimizer=optimizer_instance,
            )
            elapsed_sec = time.perf_counter() - start_time

            sol = optimizer._decode_solution(best_x)
            hc_mw = optimizer.evaluate_expected_hc(best_x, reduced_scenarios_data, weights)
            installed_dg = float(sol["total_renewable"])

            print(
                f"  HC_MW: {hc_mw:.3f} | Installed_DG_MW: {installed_dg:.3f} | "
                f"Runtime_sec: {elapsed_sec:.2f}"
            )

            results.append(
                {
                    "Algorithm": algo_name.upper(),
                    "HC_MW": hc_mw,
                    "Installed_DG_MW": installed_dg,
                    "Runtime_sec": elapsed_sec,
                }
            )

        df_compare = pd.DataFrame(results)
        if output_csv:
            df_compare.to_csv(output_csv, index=False)
            config_path = output_csv.replace(".csv", "_config.json")
            self._write_config_snapshot(
                config_path,
                {
                    "algorithms": [str(a).upper() for a in algorithms],
                    "num_scenarios": num_scenarios,
                    "reduced_scenarios": reduced_scenarios,
                    "population_size": population_size,
                    "max_iterations": max_iterations,
                },
            )
            print(f"\n[OK] Saved comparison results to {output_csv}")
            print(f"[OK] Saved comparison config to {config_path}")

        return df_compare

    def benchmark_optimizers(
        self,
        reduced_scenarios=None,
        scenario_weights=None,
        raw_output_csv="optimizer_benchmark_raw.csv",
        summary_output_csv="optimizer_benchmark_summary.csv",
        plot_path="optimizer_benchmark_hc.png",
    ):
        """
        Repeated-run benchmark harness with fixed scenarios, bounds, budget, and seeds.
        """
        benchmark_settings = self._get_benchmark_settings()
        if not benchmark_settings["enabled"]:
            raise ValueError("Benchmarking is disabled in EXPERIMENT_CONFIG['benchmarking'].")

        if reduced_scenarios is None or scenario_weights is None:
            reduced_scenarios, scenario_weights, _ = self.prepare_optimization_inputs(
                num_scenarios=self._get_config_value("uncertainty", "n_monte_carlo", 100),
                reduced_scenarios=self._get_config_value("uncertainty", "n_reduced_scenarios", 10),
            )
        else:
            self.reduced_scenarios = reduced_scenarios
            self.scenario_weights = scenario_weights

        reference_optimizer = self._create_optimizer()
        dimension = int(reference_optimizer.num_variables)
        bounds_summary = self._build_bounds_summary(reference_optimizer.bounds)

        print("\n" + "=" * 70)
        print("BENCHMARK HARNESS")
        print("=" * 70)
        print(f"Algorithms: {', '.join(benchmark_settings['display_algorithms'])}")
        print(f"Runs per algorithm: {benchmark_settings['n_runs']}")
        print(f"Seeds: {benchmark_settings['seeds']}")
        print(
            f"Budget: population_size={benchmark_settings['population_size']}, "
            f"max_iterations={benchmark_settings['max_iterations']}"
        )
        print(f"Dimension: {dimension}")

        raw_rows = []

        for algo_name in benchmark_settings["algorithms"]:
            print("\n" + "#" * 80)
            print(f"BENCHMARKING {algo_name.upper()}")
            print("#" * 80)

            for run_idx, seed in enumerate(benchmark_settings["seeds"], start=1):
                np.random.seed(seed)
                optimizer = self._create_optimizer()
                start_time = time.perf_counter()
                best_x, best_f, stats = optimizer.run_optimization(
                    reduced_scenarios,
                    scenario_weights,
                    population_size=benchmark_settings["population_size"],
                    max_iterations=benchmark_settings["max_iterations"],
                    algorithm=algo_name,
                    seed=seed,
                    verbose=False,
                )
                elapsed_sec = time.perf_counter() - start_time

                solution = optimizer._decode_solution(best_x)
                feasibility_diag = optimizer.diagnose_solution_feasibility(
                    best_x,
                    reduced_scenarios,
                    scenario_weights,
                )
                installed_dg = float(solution["total_renewable"])

                row = {
                    "Algorithm": algo_name.upper(),
                    "Run": int(run_idx),
                    "Seed": int(seed),
                    "HC_MW": float(feasibility_diag["HC_MW"]),
                    "Installed_DG_MW": installed_dg,
                    "Objective_Value": float(best_f),
                    "Runtime_sec": float(elapsed_sec),
                    "Feasible": int(feasibility_diag["Feasible"]),
                    "Population_Size": int(benchmark_settings["population_size"]),
                    "Max_Iterations": int(benchmark_settings["max_iterations"]),
                    "Dimension": dimension,
                    "Scenario_Feasibility_Rate": float(feasibility_diag["Scenario_Feasibility_Rate"]),
                    "Stage1_Failure_Count": int(feasibility_diag["Stage1_Failure_Count"]),
                    "Stage2_Failure_Count": int(feasibility_diag["Stage2_Failure_Count"]),
                    "Voltage_Failure_Count": int(feasibility_diag["Voltage_Failure_Count"]),
                    "Thermal_Failure_Count": int(feasibility_diag["Thermal_Failure_Count"]),
                    "SOC_Failure_Count": int(feasibility_diag["SOC_Failure_Count"]),
                    "Stage1_Failure_Rate": float(feasibility_diag["Stage1_Failure_Rate"]),
                    "Stage2_Failure_Rate": float(feasibility_diag["Stage2_Failure_Rate"]),
                    "Voltage_Failure_Rate": float(feasibility_diag["Voltage_Failure_Rate"]),
                    "Thermal_Failure_Rate": float(feasibility_diag["Thermal_Failure_Rate"]),
                    "SOC_Failure_Rate": float(feasibility_diag["SOC_Failure_Rate"]),
                    "SOC_Schedule_Feasible": int(feasibility_diag["SOC_Schedule_Feasible"]),
                    "SOC_Violation_Count": int(feasibility_diag["SOC_Violation_Count"]),
                }
                raw_rows.append(row)

                print(
                    f"  Run {run_idx:02d}/{benchmark_settings['n_runs']} | "
                    f"Seed={seed:02d} | HC_MW={row['HC_MW']:.3f} | "
                    f"Feasible={row['Feasible']} | Runtime_sec={row['Runtime_sec']:.2f}"
                )

        raw_df = pd.DataFrame(raw_rows)
        summary_df = (
            raw_df.groupby("Algorithm", as_index=False)
            .agg(
                HC_MW_Mean=("HC_MW", "mean"),
                HC_MW_Best=("HC_MW", "max"),
                HC_MW_STD=("HC_MW", "std"),
                Runtime_Mean=("Runtime_sec", "mean"),
                Objective_Mean=("Objective_Value", "mean"),
                Feasibility_Rate=("Feasible", "mean"),
                Installed_DG_Mean=("Installed_DG_MW", "mean"),
                Scenario_Feasibility_Rate_Mean=("Scenario_Feasibility_Rate", "mean"),
                Stage1_Failure_Rate_Mean=("Stage1_Failure_Rate", "mean"),
                Stage2_Failure_Rate_Mean=("Stage2_Failure_Rate", "mean"),
                Voltage_Failure_Rate_Mean=("Voltage_Failure_Rate", "mean"),
                Thermal_Failure_Rate_Mean=("Thermal_Failure_Rate", "mean"),
                SOC_Failure_Rate_Mean=("SOC_Failure_Rate", "mean"),
                Run_Count=("Run", "count"),
            )
        )
        summary_df["HC_MW_STD"] = summary_df["HC_MW_STD"].fillna(0.0)

        raw_df.to_csv(raw_output_csv, index=False)
        summary_df.to_csv(summary_output_csv, index=False)

        config_path = raw_output_csv.replace(".csv", "_config.json")
        self._write_config_snapshot(
            config_path,
            {
                "benchmark_algorithms": benchmark_settings["display_algorithms"],
                "benchmark_n_runs": benchmark_settings["n_runs"],
                "benchmark_seeds": benchmark_settings["seeds"],
                "benchmark_population_size": benchmark_settings["population_size"],
                "benchmark_max_iterations": benchmark_settings["max_iterations"],
                "benchmark_dimension": dimension,
                "benchmark_reduced_scenario_count": int(
                    reduced_scenarios["load"].shape[0] if isinstance(reduced_scenarios, dict) else len(reduced_scenarios)
                ),
                "bounds_summary": bounds_summary,
                "raw_output_csv": raw_output_csv,
                "summary_output_csv": summary_output_csv,
                "plot_path": plot_path,
            },
        )

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(
            summary_df["Algorithm"],
            summary_df["HC_MW_Mean"],
            yerr=summary_df["HC_MW_STD"],
            capsize=6,
            color=["#1f77b4", "#ff7f0e", "#2ca02c"][: len(summary_df)],
            edgecolor="black",
            alpha=0.85,
        )
        ax.set_title("Benchmark Comparison: Mean HC with Standard Deviation", fontsize=13, fontweight="bold")
        ax.set_ylabel("HC_MW", fontsize=11)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(plot_path, dpi=300)
        plt.close(fig)

        print(f"\n[OK] Saved benchmark raw results to {raw_output_csv}")
        print(f"[OK] Saved benchmark summary to {summary_output_csv}")
        print(f"[OK] Saved benchmark config to {config_path}")
        print(f"[OK] Saved benchmark figure to {plot_path}")

        return raw_df, summary_df


    def run_statistical_comparison(self, raw_benchmark_df=None, output_csv="statistical_comparison_results.csv"):
        """
        Improvement S — Wilcoxon signed-rank + Friedman statistical significance testing.
        Run after benchmark_optimizers() to confirm THRO superiority is statistically significant.
        """
        from scipy.stats import wilcoxon, friedmanchisquare
        from itertools import combinations

        if raw_benchmark_df is None:
            import os
            if not os.path.exists("optimizer_benchmark_raw.csv"):
                raise FileNotFoundError("Run benchmark_optimizers() first to generate optimizer_benchmark_raw.csv")
            raw_benchmark_df = pd.read_csv("optimizer_benchmark_raw.csv")

        algorithms = sorted(raw_benchmark_df["Algorithm"].unique())
        print("\n" + "=" * 70)
        print("STATISTICAL SIGNIFICANCE TESTING (Improvement S)")
        print("=" * 70)

        rows = []
        from itertools import combinations
        for a1, a2 in combinations(algorithms, 2):
            hc1 = raw_benchmark_df[raw_benchmark_df["Algorithm"] == a1]["HC_MW"].values
            hc2 = raw_benchmark_df[raw_benchmark_df["Algorithm"] == a2]["HC_MW"].values
            n = min(len(hc1), len(hc2))
            if n < 5:
                continue
            hc1, hc2 = hc1[:n], hc2[:n]
            diff = hc1 - hc2
            if np.all(diff == 0):
                w_stat, p_val = 0.0, 1.0
            else:
                try:
                    w_stat, p_val = wilcoxon(hc1, hc2, alternative="two-sided")
                except Exception:
                    w_stat, p_val = np.nan, np.nan
            better = a1 if float(np.mean(hc1)) >= float(np.mean(hc2)) else a2
            sig = "SIGNIFICANT" if (not np.isnan(p_val) and p_val < 0.05) else "not significant"
            rows.append({"Algorithm_A": a1, "Algorithm_B": a2,
                         "Mean_HC_A_MW": round(float(np.mean(hc1)), 4),
                         "Mean_HC_B_MW": round(float(np.mean(hc2)), 4),
                         "W_statistic": round(float(w_stat), 4) if not np.isnan(w_stat) else None,
                         "p_value": round(float(p_val), 4) if not np.isnan(p_val) else None,
                         "Significant_5pct": "Yes" if (not np.isnan(p_val) and p_val < 0.05) else "No",
                         "Better_Algorithm": better})
            print(f"  {a1} vs {a2}: W={w_stat:.2f}, p={p_val:.4f} → {sig} (better: {better})")

        groups = [raw_benchmark_df[raw_benchmark_df["Algorithm"]==a]["HC_MW"].values for a in algorithms]
        min_n = min(len(g) for g in groups)
        if len(groups) >= 3 and min_n >= 5:
            try:
                f_stat, f_p = friedmanchisquare(*[g[:min_n] for g in groups])
                print(f"\n  Friedman test: chi2={f_stat:.4f}, p={f_p:.4f} → {'SIGNIFICANT' if f_p < 0.05 else 'not significant'}")
            except Exception as e:
                print(f"  Friedman test failed: {e}")

        df_stats = pd.DataFrame(rows)
        if output_csv:
            df_stats.to_csv(output_csv, index=False)
            print(f"\n[OK] Saved to {output_csv}")
        return df_stats

    def report_probabilistic_hc(self, optimizer, output_csv="probabilistic_hc_results.csv"):
        """
        Improvement H — Probabilistic HC with confidence intervals.
        Reports HC at 5th, 50th, 95th percentiles across scenarios.\n        Export uses explicit metric names so every *_MW field is physically in MW.
        """
        if self.best_solution is None or self.reduced_scenarios is None:
            print("[WARN] No solution available. Run optimization first.")
            return {}

        print("\n" + "=" * 70)
        print("PROBABILISTIC HOSTING CAPACITY REPORT (Improvement H)")
        print("=" * 70)

        phc = optimizer.evaluate_probabilistic_hc(
            self.best_solution, self.reduced_scenarios, self.scenario_weights)

        if "HC_metric" in phc:
            print(f"  PHC metric                            : {phc['HC_metric']}")
        print(f"  Expected HC  (probability-weighted) : {phc['HC_exp_MW']:.3f} MW")
        if "HC_exp_Feasibility_MW" in phc:
            print(f"  Expected HC  (feasibility metric)    : {phc['HC_exp_Feasibility_MW']:.3f} MW")
        print(f"  HC  5th  percentile (worst-case)    : {phc['HC_5_MW']:.3f} MW")
        print(f"  HC 50th  percentile (median)         : {phc['HC_50_MW']:.3f} MW")
        print(f"  HC 95th  percentile (best-case)      : {phc['HC_95_MW']:.3f} MW")
        print(f"  HC standard deviation                : {phc['HC_std_MW']:.3f} MW")
        print(f"  Confidence band  (HC95 - HC5)        : {phc['HC_range_MW']:.3f} MW")
        print(f"  Feasible scenarios                   : {phc['Feasible_Scenarios']}/{phc['Scenario_Count']}")

        df_phc = pd.DataFrame({
            "Scenario_Index": list(range(phc["Scenario_Count"])),
            "Scenario_Weight": phc["scenario_weights"],
            "Scenario_Pure_DG_HC_MW": phc["scenario_hc"],
        })
        df_phc["Weighted_Pure_DG_HC_Contribution_MW"] = (
            df_phc["Scenario_Pure_DG_HC_MW"] * df_phc["Scenario_Weight"]
        )
        if "scenario_hc_feasibility" in phc:
            df_phc["Scenario_Feasibility_HC_MW"] = phc["scenario_hc_feasibility"]
            df_phc["Weighted_Feasibility_HC_Contribution_MW"] = (
                df_phc["Scenario_Feasibility_HC_MW"] * df_phc["Scenario_Weight"]
            )

        summary_data = {
            "HC_metric": [phc.get("HC_metric", "Pure_DG_MW")],
            "Expected_Pure_DG_HC_MW": [float(phc.get("HC_exp_MW", np.nan))],
            "Expected_Feasibility_HC_MW": [float(phc.get("HC_exp_Feasibility_MW", np.nan))],
            "HC_5_MW": [float(phc.get("HC_5_MW", np.nan))],
            "HC_50_MW": [float(phc.get("HC_50_MW", np.nan))],
            "HC_95_MW": [float(phc.get("HC_95_MW", np.nan))],
            "HC_std_MW": [float(phc.get("HC_std_MW", np.nan))],
            "HC_range_MW": [float(phc.get("HC_range_MW", np.nan))],
            "Feasible_Scenarios": [int(phc.get("Feasible_Scenarios", 0))],
            "Scenario_Count": [int(phc.get("Scenario_Count", 0))],
            "Scenario_Weight_Sum": [float(np.sum(phc.get("scenario_weights", [])))],
            "Expected_Pure_DG_HC_MW_From_Contributions": [
                float(df_phc["Weighted_Pure_DG_HC_Contribution_MW"].sum())
            ],
        }
        if "Weighted_Feasibility_HC_Contribution_MW" in df_phc.columns:
            summary_data["Expected_Feasibility_HC_MW_From_Contributions"] = [
                float(df_phc["Weighted_Feasibility_HC_Contribution_MW"].sum())
            ]
        df_phc_summary = pd.DataFrame(summary_data)

        if output_csv:
            df_phc.to_csv(output_csv, index=False)
            print(f"  [OK] Saved to {output_csv}")
            root, ext = os.path.splitext(output_csv)
            summary_csv = f"{root}_summary{ext}" if ext else f"{output_csv}_summary.csv"
            df_phc_summary.to_csv(summary_csv, index=False)
            print(f"  [OK] Saved to {summary_csv}")
        return phc

    def run_voltage_localization_probe(
        self,
        scenario_index=0,
        output_prefix="voltage_localization_probe",
        include_statcom_modes=True,
    ):
        """
        Deterministic voltage probe on one representative reduced scenario.
        """
        if self.reduced_scenarios is None or self.scenario_weights is None:
            self.prepare_optimization_inputs(
                num_scenarios=self._get_config_value("uncertainty", "n_monte_carlo", 100),
                reduced_scenarios=self._get_config_value("uncertainty", "n_reduced_scenarios", 10),
            )

        optimizer = self._create_optimizer()
        scenario_data = optimizer._build_scenario_data(self.reduced_scenarios, scenario_index)

        pv_max = optimizer.bounds[: optimizer.num_pv, 1].copy()
        wt_max = optimizer.bounds[optimizer.num_pv : optimizer.num_pv + optimizer.num_wt, 1].copy()

        statcom_start = optimizer.num_pv + optimizer.num_wt + len(optimizer.pev_buses) * optimizer.num_time_blocks
        statcom_bounds = optimizer.bounds[statcom_start : statcom_start + optimizer.num_statcom]
        statcom_modes = [("Off", np.zeros(optimizer.num_statcom, dtype=float))]
        if include_statcom_modes and optimizer.num_statcom > 0:
            statcom_modes.append(("MaxInject", statcom_bounds[:, 1].astype(float)))
            statcom_modes.append(("MaxAbsorb", statcom_bounds[:, 0].astype(float)))

        zero_pev = [np.zeros(optimizer.num_time_blocks, dtype=float) for _ in optimizer.pev_buses]
        zero_bess = [np.zeros(optimizer.num_time_blocks, dtype=float) for _ in range(optimizer.num_bess)]

        cases = [
            ("Case A - PV Only", pv_max.copy(), np.zeros(optimizer.num_wt, dtype=float)),
            ("Case B - WT Only", np.zeros(optimizer.num_pv, dtype=float), wt_max.copy()),
            ("Case C - WT Bus 33 Only", np.zeros(optimizer.num_pv, dtype=float), np.array([0.0, 0.0, wt_max[2]], dtype=float)),
            ("Case D - WT Bus 27 Only", np.zeros(optimizer.num_pv, dtype=float), np.array([0.0, wt_max[1], 0.0], dtype=float)),
            ("Case E - All DG Upper Bounds", pv_max.copy(), wt_max.copy()),
        ]

        summary_rows = []
        hourly_frames = []

        print("\n" + "=" * 70)
        print("DETERMINISTIC VOLTAGE LOCALIZATION PROBE")
        print("=" * 70)
        print(f"Representative scenario index: {scenario_index}")

        for case_name, pv_case, wt_case in cases:
            for statcom_mode, statcom_reactive in statcom_modes:
                solution_vector = optimizer.build_solution_vector(
                    pv_capacities=pv_case,
                    wt_capacities=wt_case,
                    pev_schedule_blocks=zero_pev,
                    statcom_reactive=statcom_reactive,
                    bess_schedule_blocks=zero_bess,
                )
                summary, hourly_df = optimizer.evaluate_voltage_profile(solution_vector, scenario_data)

                summary_row = {
                    "Scenario_Index": int(scenario_index),
                    "Case": case_name,
                    "STATCOM_Mode": statcom_mode,
                    "PV_Total_MW": float(np.sum(pv_case)),
                    "WT_Total_MW": float(np.sum(wt_case)),
                    **summary,
                }
                summary_rows.append(summary_row)

                hourly_df = hourly_df.copy()
                hourly_df.insert(0, "Scenario_Index", int(scenario_index))
                hourly_df.insert(1, "Case", case_name)
                hourly_df.insert(2, "STATCOM_Mode", statcom_mode)
                hourly_frames.append(hourly_df)

                print(
                    f"  {case_name} | {statcom_mode}: "
                    f"Worst_Vmax={summary['Worst_Vmax_PU']:.4f} at {summary['Worst_Vmax_Bus']} h={summary['Worst_Vmax_Hour']} | "
                    f"Worst_Vmin={summary['Worst_Vmin_PU']:.4f} at {summary['Worst_Vmin_Bus']} h={summary['Worst_Vmin_Hour']}"
                )

        summary_df = pd.DataFrame(summary_rows)
        hourly_df = pd.concat(hourly_frames, ignore_index=True) if hourly_frames else pd.DataFrame()

        summary_path = f"{output_prefix}_summary.csv"
        hourly_path = f"{output_prefix}_hourly.csv"
        summary_df.to_csv(summary_path, index=False)
        hourly_df.to_csv(hourly_path, index=False)

        print(f"\n[OK] Saved voltage probe summary to {summary_path}")
        print(f"[OK] Saved voltage probe hourly trace to {hourly_path}")

        return summary_df, hourly_df

    def run_statcom_location_sensitivity(
        self,
        scenario_index=0,
        output_prefix="statcom_location_sensitivity",
        statcom_mode="MaxInject",
        statcom_location_sets=None,
    ):
        """
        Compare fixed DG voltage behavior under alternative STATCOM bus placements.
        """
        if self.reduced_scenarios is None or self.scenario_weights is None:
            self.prepare_optimization_inputs(
                num_scenarios=self._get_config_value("uncertainty", "n_monte_carlo", 100),
                reduced_scenarios=self._get_config_value("uncertainty", "n_reduced_scenarios", 10),
            )

        base_optimizer = self._create_optimizer()
        scenario_data = base_optimizer._build_scenario_data(self.reduced_scenarios, scenario_index)

        pv_max = base_optimizer.bounds[: base_optimizer.num_pv, 1].copy()
        wt_max = base_optimizer.bounds[base_optimizer.num_pv : base_optimizer.num_pv + base_optimizer.num_wt, 1].copy()
        zero_pev = [np.zeros(base_optimizer.num_time_blocks, dtype=float) for _ in base_optimizer.pev_buses]
        zero_bess = [np.zeros(base_optimizer.num_time_blocks, dtype=float) for _ in range(base_optimizer.num_bess)]

        baseline_vector = base_optimizer.build_solution_vector(
            pv_capacities=pv_max,
            wt_capacities=wt_max,
            pev_schedule_blocks=zero_pev,
            statcom_reactive=np.zeros(base_optimizer.num_statcom, dtype=float),
            bess_schedule_blocks=zero_bess,
        )
        _, baseline_hourly = base_optimizer.evaluate_voltage_profile(baseline_vector, scenario_data)
        weak_bus_counts = baseline_hourly["Vmin_Bus"].value_counts()
        weak_bus_pair = []
        for bus in weak_bus_counts.index.tolist():
            if bus and bus.startswith("bus"):
                bus_num = int(bus.replace("bus", ""))
                if bus_num not in weak_bus_pair:
                    weak_bus_pair.append(bus_num)
            if len(weak_bus_pair) == 2:
                break
        for fallback_bus in [17, 18, 25]:
            if len(weak_bus_pair) >= 2:
                break
            if fallback_bus not in weak_bus_pair:
                weak_bus_pair.append(fallback_bus)

        if statcom_location_sets is None:
            statcom_location_sets = [
                ("Current_18_33", [18, 33]),
                ("Move_33_to_25", [18, 25]),
                ("Move_18_to_17", [17, 33]),
                ("Weakest_Buses", weak_bus_pair[:2]),
            ]

        print("\n" + "=" * 70)
        print("STATCOM LOCATION SENSITIVITY")
        print("=" * 70)
        print(f"Representative scenario index: {scenario_index}")
        print(f"STATCOM mode: {statcom_mode}")
        print(f"Baseline weakest buses from probe: {weak_bus_pair[:2]}")

        summary_rows = []
        hourly_frames = []

        for label, buses in statcom_location_sets:
            optimizer = self._create_optimizer(statcom_buses=buses)
            if optimizer.num_statcom != 2:
                raise ValueError("STATCOM location sensitivity expects exactly two STATCOM buses.")

            statcom_start = optimizer.num_pv + optimizer.num_wt + len(optimizer.pev_buses) * optimizer.num_time_blocks
            statcom_bounds = optimizer.bounds[statcom_start : statcom_start + optimizer.num_statcom]
            if statcom_mode.lower() == "off":
                statcom_reactive = np.zeros(optimizer.num_statcom, dtype=float)
            elif statcom_mode.lower() == "maxinject":
                statcom_reactive = statcom_bounds[:, 1].astype(float)
            elif statcom_mode.lower() == "maxabsorb":
                statcom_reactive = statcom_bounds[:, 0].astype(float)
            else:
                raise ValueError(f"Unsupported statcom_mode: {statcom_mode}")

            solution_vector = optimizer.build_solution_vector(
                pv_capacities=pv_max,
                wt_capacities=wt_max,
                pev_schedule_blocks=zero_pev,
                statcom_reactive=statcom_reactive,
                bess_schedule_blocks=zero_bess,
            )
            summary, hourly_df = optimizer.evaluate_voltage_profile(solution_vector, scenario_data)

            row = {
                "Scenario_Index": int(scenario_index),
                "Location_Set": label,
                "STATCOM_Buses": "-".join(str(bus) for bus in buses),
                "STATCOM_Mode": statcom_mode,
                "PV_Total_MW": float(np.sum(pv_max)),
                "WT_Total_MW": float(np.sum(wt_max)),
                **summary,
            }
            summary_rows.append(row)

            hourly_df = hourly_df.copy()
            hourly_df.insert(0, "Scenario_Index", int(scenario_index))
            hourly_df.insert(1, "Location_Set", label)
            hourly_df.insert(2, "STATCOM_Buses", "-".join(str(bus) for bus in buses))
            hourly_df.insert(3, "STATCOM_Mode", statcom_mode)
            hourly_frames.append(hourly_df)

            print(
                f"  {label} ({row['STATCOM_Buses']}): "
                f"Worst_Vmin={summary['Worst_Vmin_PU']:.4f} at {summary['Worst_Vmin_Bus']} h={summary['Worst_Vmin_Hour']} | "
                f"Worst_Vmax={summary['Worst_Vmax_PU']:.4f} at {summary['Worst_Vmax_Bus']} h={summary['Worst_Vmax_Hour']}"
            )

        summary_df = pd.DataFrame(summary_rows)
        hourly_df = pd.concat(hourly_frames, ignore_index=True) if hourly_frames else pd.DataFrame()

        summary_path = f"{output_prefix}_summary.csv"
        hourly_path = f"{output_prefix}_hourly.csv"
        summary_df.to_csv(summary_path, index=False)
        hourly_df.to_csv(hourly_path, index=False)

        print(f"\n[OK] Saved STATCOM sensitivity summary to {summary_path}")
        print(f"[OK] Saved STATCOM sensitivity hourly trace to {hourly_path}")

        return summary_df, hourly_df
    
    # ========================================================================
    # STEP 5: ANALYZE RESULTS
    # ========================================================================
    
    def analyze_results(self, optimizer):
        """
        Analyze and summarize optimization results
        """
        print("\n" + "=" * 70)
        print("[STEP 5] ANALYZING RESULTS")
        print("=" * 70)
        print("\n[MODEL ASSUMPTIONS]")
        print("  - BESS and PEVs are power-controlled resources")
        print("  - SOC dynamics are explicitly tracked and enforced")
        print("  - Inverter limits enforced at power level and Volt-VAR logic")
        
        solution = optimizer._decode_solution(self.best_solution)
        hc_mw = optimizer.evaluate_expected_hc(
            self.best_solution,
            self.reduced_scenarios,
            self.scenario_weights,
        )
        feasibility_diag = optimizer.diagnose_solution_feasibility(
            self.best_solution,
            self.reduced_scenarios,
            self.scenario_weights,
        )
        installed_dg = float(solution["total_renewable"])
        
        print("\n[SUMMARY] Optimization Results:")
        print("-" * 70)
        
        # PV Summary
        pv_total = solution['pv_capacities'].sum()
        print(f"\nPhotovoltaic (PV) Systems:")
        print(f"  Total capacity: {pv_total:.3f} MW")
        print(f"  Sites: {optimizer.pv_sites}")
        for site, cap in zip(optimizer.pv_sites, solution['pv_capacities']):
            print(f"    Bus {site}: {cap:.3f} MW")
            
        # Wind Summary
        wt_total = solution['wt_capacities'].sum()
        print(f"\nWind Turbines (WT):")
        print(f"  Total capacity: {wt_total:.3f} MW")
        for site, cap in zip(optimizer.wt_sites, solution['wt_capacities']):
            print(f"    Bus {site}: {cap:.3f} MW")
            
        print("\n===== FINAL RESULTS =====")
        print(f"Hosting Capacity (MW): {hc_mw:.3f}")
        print(f"Installed Renewable Capacity (MW): {installed_dg:.3f}")
        print("\n[FEASIBILITY BREAKDOWN]")
        print(f"  Feasible scenarios: {feasibility_diag['Feasible_Scenarios']}/{feasibility_diag['Scenario_Count']}")
        print(f"  Stage-1 screen failures: {100.0 * feasibility_diag['Stage1_Failure_Rate']:.1f}%")
        print(f"  Stage-2 hourly infeasibility: {100.0 * feasibility_diag['Stage2_Failure_Rate']:.1f}%")
        print(f"  Voltage failures: {100.0 * feasibility_diag['Voltage_Failure_Rate']:.1f}%")
        print(f"  Thermal failures: {100.0 * feasibility_diag['Thermal_Failure_Rate']:.1f}%")
        print(f"  Dominant violation: {feasibility_diag['Dominant_Violation']}")
        print(
            f"  Violation hours: undervoltage={feasibility_diag['Undervoltage_Hour_Count']}, "
            f"overvoltage={feasibility_diag['Overvoltage_Hour_Count']}, "
            f"thermal={feasibility_diag['Thermal_Hour_Count']}"
        )
        print(
            f"  Worst vmax: {feasibility_diag['Worst_Vmax_PU']:.4f} pu "
            f"at {feasibility_diag['Worst_Vmax_Bus']} h={feasibility_diag['Worst_Vmax_Hour']} "
            f"(scenario {feasibility_diag['Worst_Vmax_Scenario']})"
        )
        print(
            f"  Worst vmin: {feasibility_diag['Worst_Vmin_PU']:.4f} pu "
            f"at {feasibility_diag['Worst_Vmin_Bus']} h={feasibility_diag['Worst_Vmin_Hour']} "
            f"(scenario {feasibility_diag['Worst_Vmin_Scenario']})"
        )
        print(
            f"  SOC schedule feasible: {'Yes' if feasibility_diag['SOC_Schedule_Feasible'] else 'No'} "
            f"(violations={feasibility_diag['SOC_Violation_Count']})"
        )
        
        base_load_mw = self.base_load.sum() / self.hours
        print(f"  Base system load (avg hourly): {base_load_mw:.3f} MW")
        
        # STATCOM
        statcom_total = solution['statcom_reactive'].sum()
        print(f"\nSTATCOM Reactive Support:")
        print(f"  Total: {statcom_total:.3f} MVAR")
        for site, q in zip(optimizer.statcom_buses, solution['statcom_reactive']):
            print(f"    Bus {site}: {q:+.3f} MVAR")
            
        # Objective
        print(f"\nObjective Function:")
        print(f"  Final value: {self.best_fitness:.6e}")
        print("-" * 70)
    
    # ========================================================================
    # STEP 6: EXPORT RESULTS
    # ========================================================================
    
    def export_results(self, optimizer, filename="hosting_capacity_results"):
        """
        Export results to multiple CSV files
        """
        print("\n" + "="*70)
        print("[STEP 6] EXPORTING RESULTS")
        print("="*70)
        
        # The filename argument acts as a prefix now
        # e.g. "hosting_capacity" -> "hosting_capacity_capacities.csv"
        prefix = filename.replace(".csv", "") 
        optimizer.export_results(prefix=prefix)
        self._write_config_snapshot(
            f"{prefix}_config.json",
            {
                "algorithm": self.last_run_context.get("algorithm"),
                "num_scenarios": self.last_run_context.get("num_scenarios"),
                "reduced_scenarios": self.last_run_context.get("reduced_scenarios"),
                "population_size": self.last_run_context.get("population_size"),
                "max_iterations": self.last_run_context.get("max_iterations"),
            },
        )
        
        print(f"\n[SUCCESS] Results exported with prefix: {prefix}")

    # ========================================================================
    # NEW STEP 7: SENSITIVITY ANALYSIS
    # ========================================================================
    def run_sensitivity_analysis(self, base_hc_mw, base_solution_vector=None, max_iterations=50):
        """
        Runs specific scenarios to test system robustness:
        1. No STATCOM (Voltage sensitivity)
        2. No BESS (Storage sensitivity)
        3. Winter Profile (Seasonal sensitivity)
        """
        print("\n" + "="*70)
        print("[STEP 7] RUNNING SENSITIVITY ANALYSIS")
        print("="*70)

        # Define Scenarios
        scenarios = [
            {"name": "Base Case", "hc": base_hc_mw},
            {"name": "No STATCOM", "type": "component", "remove": "statcom"},
            {"name": "No Battery",  "type": "component", "remove": "bess"},
            {"name": "Winter Season", "type": "seasonal",
             "load_mod": 0.8, "wind_mod": 1.3, "solar_mod": 0.6}
        ]

        base_installed_dg_mw = np.nan
        if base_solution_vector is not None:
            base_decoded = self.optimizer._decode_solution(base_solution_vector)
            base_installed_dg_mw = float(base_decoded["total_renewable"])

        results = [{
            "Scenario": "Base Case",
            "HC_MW": base_hc_mw,
            "Installed_DG_MW": base_installed_dg_mw,
            "Objective_Value": np.nan,
        }]

        for scen in scenarios[1:]:
            print(f"\n... Simulating Scenario: {scen['name']}")

            # 1. Setup Optimizer with Modifications
            stat_buses    = [17, 25]  # Paper Sec V-A
            bess_buses_s  = [18]

            if scen.get("remove") == "statcom":
                stat_buses   = []
            if scen.get("remove") == "bess":
                bess_buses_s = []

            # FIX: correct constructor signature — no dss_path parameter
            opt_sens = HostingCapacityOptimizer(
                network_name=self.network_name,
                num_buses=self.num_buses,
                pv_sites=[2, 9],
                wt_sites=[17, 27, 33],
                pev_buses=[3, 26, 28],
                statcom_buses=stat_buses,
                bess_buses=bess_buses_s,
                config=self.config,
            )

            # FIX: self.reduced_scenarios is a DICT of numpy arrays
            # (keys: 'load', 'solar', 'wind', 'pev', 'indices').
            # Apply seasonal multipliers directly to the arrays — do NOT iterate over it.
            if scen.get("type") == "seasonal":
                sens_scenarios = {
                    'load':    self.reduced_scenarios['load']  * scen['load_mod'],
                    'solar':   self.reduced_scenarios['solar'] * scen['solar_mod'],
                    'wind':    self.reduced_scenarios['wind']  * scen['wind_mod'],
                    'pev':     self.reduced_scenarios['pev'],       # PEV unchanged
                    'indices': self.reduced_scenarios['indices']
                }
            else:
                sens_scenarios = self.reduced_scenarios

            # 2. Run Fast Optimization
            # FIX: bind sens_scenarios via default arg to avoid closure-over-loop-variable bug
            def objective_wrapper(x, _scens=sens_scenarios):
                return opt_sens.objective_function_paper(
                    x,
                    reduced_scenarios=_scens,
                    weights=self.scenario_weights
                )

            thro_sens = THROAlgorithm(
                objective_func=objective_wrapper,
                bounds=opt_sens.bounds,
                population_size=20,           # reduced for sensitivity studies
                max_iterations=15,            # sensitivity doesn't need full optimization
                seed=42                       # deterministic seeding for reproducibility
            )

            best_sol_sens, best_fit_sens, conv_hist_sens = thro_sens.optimize(verbose=False)

            # 3. Decode Results
            decoded = opt_sens._decode_solution(best_sol_sens)
            installed_dg = float(decoded["total_renewable"])
            hc_mw = opt_sens.evaluate_expected_hc(best_sol_sens, sens_scenarios, self.scenario_weights)

            results.append({
                "Scenario": scen["name"],
                "HC_MW": hc_mw,
                "Installed_DG_MW": installed_dg,
                "Objective_Value": best_fit_sens,
            })
            print(
                f"    -> HC_MW: {hc_mw:.3f} | "
                f"Installed DG: {installed_dg:.3f} MW | "
                f"Objective: {best_fit_sens:.6e}"
            )

        # 4. Export & Plot
        df_sens = pd.DataFrame(results)
        df_sens.to_csv("sensitivity_analysis_results.csv", index=False)
        self._write_config_snapshot(
            "sensitivity_analysis_results_config.json",
            {
                "sensitivity_max_iterations": max_iterations,
                "num_scenarios": self.last_run_context.get("num_scenarios"),
                "reduced_scenarios": self.last_run_context.get("reduced_scenarios"),
            },
        )
        print("\n[OK] Saved sensitivity data to sensitivity_analysis_results.csv")

        # FIX: plt now imported at module level - use OO API (fig/ax) for robustness
        colors = ['#2ca02c', '#d62728', '#ff7f0e', '#1f77b4']
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Left plot: Hosting Capacity by scenario
        bars = ax1.bar(df_sens["Scenario"], df_sens["HC_MW"],
                       color=colors, edgecolor='black', alpha=0.8)
        ax1.set_title("Sensitivity Analysis: Hosting Capacity",
                      fontsize=14, fontweight='bold')
        ax1.set_ylabel("HC (MW)", fontsize=12)
        ax1.grid(axis='y', linestyle='--', alpha=0.5)
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{height:.2f}',
                     ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        # Right plot: Objective values by scenario
        bars2 = ax2.bar(df_sens["Scenario"], df_sens["Objective_Value"],
                        color=colors, edgecolor='black', alpha=0.8)
        ax2.set_title("Sensitivity Analysis: Optimization Objective Values",
                      fontsize=14, fontweight='bold')
        ax2.set_ylabel("Objective Function Value", fontsize=12)
        ax2.grid(axis='y', linestyle='--', alpha=0.5)
        for bar in bars2:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{height:.2e}',
                     ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        fig.tight_layout()
        fig.savefig("Fig4_Sensitivity_Analysis.png", dpi=300)
        print("[OK] Saved plot to Fig4_Sensitivity_Analysis.png (with objective diagnostics)")

        # Issue 7: Return DataFrame so it can be passed to paper_plots
        self.sensitivity_df = df_sens
        return df_sens

    def run_wt_cap_sweep_sensitivity(
        self,
        seeds=(0, 1, 2, 3, 4),
        wt_site_upper_mw=0.8,
        cap_values=(2.8, 3.0, 3.2, 3.4),
        population_size=None,
        max_iterations=None,
        algorithm="thro",
        raw_output_csv="wt_cap_sweep_raw.csv",
        summary_output_csv="wt_cap_sweep_summary.csv",
    ):
        """
        Pure-DG sensitivity:
          1) Increase WT per-site upper bound with cap fixed.
          2) Sweep global DG cap after WT-bound increase.
        """
        if self.reduced_scenarios is None or self.scenario_weights is None:
            self.prepare_optimization_inputs(
                num_scenarios=self._get_config_value("uncertainty", "n_monte_carlo", 100),
                reduced_scenarios=self._get_config_value("uncertainty", "n_reduced_scenarios", 10),
            )

        if population_size is None:
            population_size = int(self._get_config_value("optimization", "population_size", 25))
        if max_iterations is None:
            max_iterations = int(self._get_config_value("optimization", "max_iterations", 40))

        print("\n" + "=" * 70)
        print("WT BOUND + DG CAP SWEEP SENSITIVITY")
        print("=" * 70)
        print(
            f"Seeds: {list(seeds)} | WT site upper: {wt_site_upper_mw:.3f} MW | "
            f"Cap values: {list(cap_values)}"
        )

        base_cap = float(self._get_config_value("network", "max_total_dg_mw", 3.0))
        cases = [("Base", None, base_cap), ("WT_Up_CapFixed", wt_site_upper_mw, base_cap)]
        for cap in cap_values:
            cases.append((f"WT_Up_Cap{cap:.1f}", wt_site_upper_mw, float(cap)))

        records = []
        for case_name, wt_upper, cap in cases:
            for seed in seeds:
                cfg_case = deepcopy(self.config)
                cfg_case.setdefault("network", {})
                cfg_case["network"]["max_total_dg_mw"] = float(cap)
                if wt_upper is not None:
                    cfg_case["network"]["wt_capacity_bounds_mw"] = [float(wt_upper)] * 3

                opt_case = self._create_optimizer(config=cfg_case)
                best_x, best_f, _ = opt_case.run_optimization(
                    self.reduced_scenarios,
                    self.scenario_weights,
                    population_size=population_size,
                    max_iterations=max_iterations,
                    algorithm=algorithm,
                    seed=int(seed),
                    verbose=False,
                )

                sol = opt_case._decode_solution(best_x)
                diag = opt_case.diagnose_solution_feasibility(
                    best_x,
                    self.reduced_scenarios,
                    scenario_weights=self.scenario_weights,
                    include_details=False,
                )
                records.append(
                    {
                        "Case": case_name,
                        "Seed": int(seed),
                        "WT_Site_Upper_MW": float(wt_upper) if wt_upper is not None else np.nan,
                        "DG_Cap_MW": float(cap),
                        "Objective": float(best_f),
                        "Installed_DG_MW": float(sol["total_renewable"]),
                        "PV_Total_MW": float(np.sum(sol["pv_capacities"])),
                        "WT_Total_MW": float(np.sum(sol["wt_capacities"])),
                        "Expected_HC_MW": float(
                            opt_case.evaluate_expected_hc(
                                best_x, self.reduced_scenarios, self.scenario_weights
                            )
                        ),
                        "Worst_Vmax_PU": diag.get("Worst_Vmax_PU"),
                        "Worst_Vmin_PU": diag.get("Worst_Vmin_PU"),
                        "Overvoltage_Hour_Count": int(diag.get("Overvoltage_Hour_Count", 0)),
                        "Undervoltage_Hour_Count": int(diag.get("Undervoltage_Hour_Count", 0)),
                        "Thermal_Hour_Count": int(diag.get("Thermal_Hour_Count", 0)),
                    }
                )

        raw_df = pd.DataFrame(records)
        raw_df.to_csv(raw_output_csv, index=False)

        summary_df = (
            raw_df.groupby("Case", as_index=False)
            .agg(
                DG_Cap_MW=("DG_Cap_MW", "first"),
                WT_Site_Upper_MW=("WT_Site_Upper_MW", "first"),
                Installed_DG_MW_Mean=("Installed_DG_MW", "mean"),
                Installed_DG_MW_STD=("Installed_DG_MW", "std"),
                Expected_HC_MW_Mean=("Expected_HC_MW", "mean"),
                Expected_HC_MW_STD=("Expected_HC_MW", "std"),
                PV_Total_MW_Mean=("PV_Total_MW", "mean"),
                WT_Total_MW_Mean=("WT_Total_MW", "mean"),
                Worst_Vmax_PU_Mean=("Worst_Vmax_PU", "mean"),
                Worst_Vmin_PU_Mean=("Worst_Vmin_PU", "mean"),
                Overvoltage_Hour_Count_Mean=("Overvoltage_Hour_Count", "mean"),
                Undervoltage_Hour_Count_Mean=("Undervoltage_Hour_Count", "mean"),
                Thermal_Hour_Count_Mean=("Thermal_Hour_Count", "mean"),
            )
            .sort_values(by=["DG_Cap_MW", "Case"])
        )
        summary_df.to_csv(summary_output_csv, index=False)

        self._write_config_snapshot(
            "wt_cap_sweep_config.json",
            {
                "seeds": list(map(int, seeds)),
                "wt_site_upper_mw": float(wt_site_upper_mw),
                "cap_values": [float(v) for v in cap_values],
                "population_size": int(population_size),
                "max_iterations": int(max_iterations),
                "algorithm": str(algorithm),
            },
        )

        print(f"[OK] Saved raw sensitivity results to: {raw_output_csv}")
        print(f"[OK] Saved summary sensitivity results to: {summary_output_csv}")
        self.wt_cap_sweep_raw_df = raw_df
        self.wt_cap_sweep_summary_df = summary_df
        return raw_df, summary_df

    # ========================================================================
    # COMPLETE WORKFLOW EXECUTION
    # ========================================================================
    
    def run_complete_workflow(
        self,
        num_scenarios=None,
        reduced_scenarios=None,
        population_size=None,
        max_iterations=None,
        algorithm="thro",
        run_analysis=True,
        run_export=True,
        run_sensitivity=True,
        run_wt_cap_sensitivity=False,
        enforce_min_iterations=False,
    ):
        """
        Execute complete workflow from start to finish
        """
        if num_scenarios is None:
            num_scenarios = self._get_config_value("uncertainty", "n_monte_carlo", 100)
        if reduced_scenarios is None:
            reduced_scenarios = self._get_config_value("uncertainty", "n_reduced_scenarios", 10)
        if population_size is None:
            population_size = self._get_config_value("optimization", "population_size", 25)
        if max_iterations is None:
            max_iterations = self._get_config_value("optimization", "max_iterations", 40)

        # Safeguard: low iteration counts often under-explore this decision space.
        if max_iterations < 50:
            warn_msg = (
                f"  [WARN] max_iterations={max_iterations} is low for a "
                f"{self.optimizer.num_variables}-variable problem"
            )
            if enforce_min_iterations:
                print(warn_msg + " - overriding to 100")
                max_iterations = 100
            else:
                print(warn_msg + " - continuing as requested")
        print("\n\n")
        print("#"*70)
        print("#" + " "*68 + "#")
        print("#" + "  COMPLETE HOSTING CAPACITY OPTIMIZATION WORKFLOW".center(68) + "#")
        print("#" + " "*68 + "#")
        print("#"*70)
        
        # Steps 1-3: Prepare shared optimization inputs
        reduced_scenarios, weights, _ = self.prepare_optimization_inputs(
            num_scenarios=num_scenarios,
            reduced_scenarios=reduced_scenarios,
        )
        
        # Step 3.5: Train surrogate model (auto-bypasses for small runs)
        try:
            self.optimizer.train_surrogate(
                reduced_scenarios, weights,
                n_samples=min(2000, max(500, population_size * max_iterations)),
                max_iterations=max_iterations,
            )
        except Exception as e:
            print(f'  [WARN] Surrogate training failed: {e}. Using OpenDSS only.')
            self.optimizer._surrogate_auto_bypass = True

        # Step 4: Run optimization
        optimizer, best_x, best_f, opt_stats = self.run_optimization(
            reduced_scenarios, weights,
            population_size=population_size,
            max_iterations=max_iterations,
            algorithm=algorithm
        )
        
        # Step 5: Analyze results
        if run_analysis:
            self.analyze_results(optimizer)
        
        # Step 6: Export results
        if run_export:
            self.export_results(optimizer)

        # Step 7: Sensitivity analysis (B12: re-enabled)
        sensitivity_df = None
        if run_sensitivity:
            base_hc_mw = optimizer.evaluate_expected_hc(best_x, reduced_scenarios, weights)
            sensitivity_df = self.run_sensitivity_analysis(
                base_hc_mw=base_hc_mw,
                base_solution_vector=best_x,
                max_iterations=15,
            )

        if run_wt_cap_sensitivity:
            self.run_wt_cap_sweep_sensitivity(
                seeds=(0, 1, 2, 3, 4),
                wt_site_upper_mw=0.8,
                cap_values=(2.8, 3.0, 3.2, 3.4),
                population_size=population_size,
                max_iterations=max_iterations,
                algorithm=algorithm,
            )

        # Step 8: Generate publication-quality plots (Part C)
        try:
            from paper_plots import generate_all_paper_plots
            phc_results = None
            try:
                phc_results = optimizer.evaluate_probabilistic_hc(
                    best_x, reduced_scenarios, weights)
            except Exception:
                pass

            generate_all_paper_plots(
                optimizer=optimizer,
                solution_vector=best_x,
                reduced_scenarios=reduced_scenarios,
                scenario_weights=weights,
                all_scenarios=self.all_scenarios,
                optimization_stats=opt_stats,
                benchmark_df=None,
                sensitivity_df=sensitivity_df,
                phc_results=phc_results,
                output_dir=".",
            )
        except Exception as e:
            print(f"  [WARN] Plot generation failed: {e}")

        print("\n" + "="*70)
        print("THESIS SIMULATION SUITE COMPLETE")
        print("="*70)
        
        # Final summary
        print("\n" + "#"*70)
        print("#" + " "*68 + "#")
        print("#" + "  WORKFLOW COMPLETE [OK]".center(68) + "#")
        print("#" + " "*68 + "#")
        print("#"*70)
        
        return optimizer, best_x, best_f, opt_stats

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Create workflow
    workflow = CompleteWorkflowDemo(
        network_name="IEEE33",
        num_buses=33,
        hours=24,
        config=EXPERIMENT_CONFIG,
    )
    
    # Run with standard demo parameters
    optimizer, best_x, best_f, stats = workflow.run_complete_workflow(
        algorithm="thro"
    )
    
    print("\n" + "="*70)
    print("WORKFLOW EXECUTION SUMMARY")
    print("="*70)
    print(f"Network: {workflow.network_name}")
    print(f"Total buses: {workflow.num_buses}")
    print(f"Best fitness achieved: {workflow.best_fitness:.6e}")
    print(f"Convergence history length: {len(workflow.optimization_stats['history'])}")
    print("="*70)
    
    print("\n[OK] All steps completed successfully!")
    print("[OK] Results saved to: hosting_capacity_results.csv")
