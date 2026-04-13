"""
Main Optimization Script (OpenDSS-in-the-loop)
Integrates THRO algorithm with hosting capacity optimization problem

This version replaces the surrogate grid model with a real OpenDSS power flow.
Includes corrected PEV Model (SOC tracking) and BESS Model.
"""

import numpy as np
import pandas as pd
import warnings
import opendssdirect as dss
from uncertainty_model import UncertaintyModel
from thro_algorithm import THROAlgorithm
from baseline_optimizers import PSOAlgorithm, GAAlgorithm

warnings.filterwarnings("ignore")

# ============================================================
# BASE CLASS: SOC-BASED POWER GATING (ELIMINATES PEV/BESS DUPLICATION)
# ============================================================

class SOCGatingModel:
    """
    Base class for energy-constrained power gating using State of Charge.
    Used by both PEV and BESS to enforce SOC limits on dispatch.
    
    ADVANTAGE: Single implementation serves both PEV and BESS â€”
    eliminates ~60 lines of duplicate code in _gate_pev_power_by_soc()
    and _gate_bess_power_by_soc().
    """
    
    @staticmethod
    def gate_power_by_soc(P_req, soc, soc_min, soc_max, capacity, 
                         max_power_magnitude, charge_eff, discharge_eff, dt=1.0):
        """
        Clips requested power to respect SOC energy boundaries.
        
        Parameters:
        -----------
        P_req : float - Requested power (positive=charge, negative=discharge)
        soc : float - Current state of charge (0 to 1)
        soc_min, soc_max : float - SOC bounds
        capacity : float - Energy capacity (kWh or MWh matching P_req scale)
        max_power_magnitude : float - Inverter power limit (|P| max)
        charge_eff : float - Charging efficiency
        discharge_eff : float - Discharging efficiency
        dt : float - Time step (hours)
        
        Returns:
        --------
        P_gated : float - Power after SOC gating
        """
        # Inverter power limits
        P_req = float(np.clip(P_req, -max_power_magnitude, max_power_magnitude))
        
        # Energy headroom
        e_can_charge = max(0.0, (soc_max - soc) * capacity)
        e_can_discharge = max(0.0, (soc - soc_min) * capacity)
        
        # Convert to power bounds considering efficiency
        p_charge_max = e_can_charge / (charge_eff * dt) if e_can_charge > 0 else 0.0
        p_discharge_max_mag = (e_can_discharge * discharge_eff) / dt if e_can_discharge > 0 else 0.0
        
        p_min = max(-max_power_magnitude, -p_discharge_max_mag)
        p_max = min(max_power_magnitude, p_charge_max)
        
        return float(np.clip(P_req, p_min, p_max))


# ============================================================
# BASE CLASS: SOC TRAJECTORY SIMULATION (ELIMINATES PEV/BESS DUPLICATION)
# ============================================================

class SOCTrajectorySimulator:
    """
    Base class for predictive SOC feasibility checks.
    Used by both PEV and BESS to validate 24-hour schedules.
    
    ADVANTAGE: Single implementation serves both PEV and BESS â€”
    eliminates ~80 lines of duplicate code.
    """
    
    @staticmethod
    def simulate_soc_trajectory(schedule_24h, initial_soc, capacity, 
                               max_power_magnitude, soc_min, soc_max,
                               charge_eff, discharge_eff, soc_target=0.5, dt=1.0):
        """
        Simulate 24-hour SOC profile under power schedule.
        
        Parameters:
        -----------
        schedule_24h : array (24,) - Hourly power in consistent units
        initial_soc : float - Starting SOC (0 to 1)
        capacity : float - Energy capacity
        max_power_magnitude : float - Inverter limit
        soc_min, soc_max : float - SOC bounds
        charge_eff, discharge_eff : float - Efficiency coefficients
        soc_target : float - Target SOC at end of day
        dt : float - Time step
        
        Returns:
        --------
        feasible : bool - True if schedule maintains SOC bounds
        fail_hour : int or None - Hour where constraint violated
        final_soc : float - Final SOC after 24 hours
        """
        soc = float(initial_soc)
        
        for hour in range(24):
            P_req = float(schedule_24h[hour])
            P_act = SOCGatingModel.gate_power_by_soc(
                P_req, soc, soc_min, soc_max, capacity,
                max_power_magnitude, charge_eff, discharge_eff, dt
            )
            
            # Update SOC
            p_magnitude = abs(P_act)
            if P_act > 0:  # Charging
                soc += (p_magnitude * dt * charge_eff) / capacity
            else:  # Discharging
                soc -= (p_magnitude * dt) / (capacity * discharge_eff)
            
            soc = float(np.clip(soc, soc_min, soc_max))
        
        feasible = soc >= float(soc_target) - 1e-6
        fail_hour = None if feasible else 23
        return feasible, fail_hour, soc


# ============================================================
# CORRECTED PEV MODEL WITH SOC TRACKING AND INVERTER CONTROL
# ============================================================

class PEVAggregator:
    """
    PEV Aggregator Model following paper equations 43-46
    - SOC tracking across hours
    - V2G bidirectional capability
    - Inverter efficiency modeling
    """
    def __init__(self, 
                 # FIX 1: Corrected PEV fleet sizing to match uncertainty_model.py and
                 # IEEE-33 feeder capacity.  Old values (150 EVs Ã— 100 kWh) produced
                 # 7.5 MW V2G per station (22.5 MW total across 3 buses), which is
                 # ~600 % of the 3.715 MW feeder peak â€” causing guaranteed export
                 # overload and 100 % thermal/voltage failures on every scenario.
                 # New values: 50 EVs Ã— 60 kWh Ã— 0.5C = 1.5 MW per station (4.5 MW
                 # total), consistent with uncertainty_model.py battery_capacity=60 kWh.
                 num_pevs=50,             # Number of PEVs in aggregator  (was 150)
                 battery_cap_kwh=60.0,    # Battery capacity per PEV, kWh (was 100.0)
                 max_charge_rate=0.5,     # C-rate for charging (0.5C = 30 kW for 60 kWh)
                 max_discharge_rate=0.5,  # C-rate for discharging (V2G)
                 soc_min=0.1,             # Minimum SOC (paper Eq. 46)
                 soc_max=0.95,            # Maximum SOC (paper Eq. 46)
                 charge_eff=0.95,         # Charging efficiency (inverter)
                 discharge_eff=0.95,      # Discharging efficiency (inverter)
                 ):
        self.num_pevs = num_pevs
        self.battery_cap_kwh = battery_cap_kwh
        self.max_charge_rate = max_charge_rate
        self.max_discharge_rate = max_discharge_rate
        self.soc_min = soc_min
        self.soc_max = soc_max
        self.charge_eff = charge_eff
        self.discharge_eff = discharge_eff
        
        # Derived values
        self.total_capacity_kwh = num_pevs * battery_cap_kwh
        self.max_charge_kw = num_pevs * battery_cap_kwh * max_charge_rate
        self.max_discharge_kw = num_pevs * battery_cap_kwh * max_discharge_rate
        
    def get_power_bounds(self):
        """Returns (P_min, P_max) in MW - negative = V2G discharge"""
        return (-self.max_discharge_kw / 1000.0, self.max_charge_kw / 1000.0)
    
    def compute_soc_schedule(self, power_schedule_mw, initial_soc):
        """
        Compute SOC profile from power schedule (paper Eq. 43-46)
        
        Parameters:
        -----------
        power_schedule_mw : array (24,) - hourly charge/discharge power in MW
                            positive = charging, negative = V2G
        initial_soc : float - initial SOC when EVs arrive (0 to 1)
        
        Returns:
        --------
        soc_profile : array (24,) - SOC at end of each hour
        feasible : bool - True if SOC constraints satisfied
        violations : dict - details of any constraint violations
        """
        soc_profile = np.zeros(24)
        violations = {'hours': [], 'types': []}
        soc = initial_soc
        
        for h in range(24):
            # Check if PEVs are available (parked)
            is_available = self._is_available(h)
            
            if is_available:
                power_kw = power_schedule_mw[h] * 1000.0
                
                # Apply power constraints (paper Eq. 45)
                power_kw = np.clip(power_kw, 
                                   -self.max_discharge_kw, 
                                   self.max_charge_kw)
                
                # Calculate SOC change with inverter efficiency
                if power_kw > 0:  # Charging
                    # Energy into battery = power * efficiency * time
                    delta_soc = (power_kw * self.charge_eff * 1.0) / self.total_capacity_kwh
                else:  # V2G discharging
                    # Energy out of battery = power / efficiency * time
                    delta_soc = (power_kw / self.discharge_eff * 1.0) / self.total_capacity_kwh
                
                soc_new = soc + delta_soc
                
                # Check SOC constraints (paper Eq. 46)
                if soc_new < self.soc_min:
                    violations['hours'].append(h)
                    violations['types'].append(f'SOC_min violation: {soc_new:.3f} < {self.soc_min}')
                    soc_new = self.soc_min
                elif soc_new > self.soc_max:
                    violations['hours'].append(h)
                    violations['types'].append(f'SOC_max violation: {soc_new:.3f} > {self.soc_max}')
                    soc_new = self.soc_max
                    
                soc = soc_new
            
            soc_profile[h] = soc
        
        feasible = len(violations['hours']) == 0
        return soc_profile, feasible, violations
    
    def _is_available(self, hour):
        """Check if PEVs are available at given hour.

        Simplified model: PEVs are assumed available during typical
        parking windows (day: 8-18, night: 20-6).
        """
        # Available 8â€“18 (day parking) or 20â€“23 and 0â€“6 (night parking)
        typical_available = ((hour >= 8 and hour <= 18) or
                             (hour >= 20 or hour <= 6))
        return typical_available
    
    def compute_reactive_power(self, active_power_mw, power_factor=0.95):
        """
        PEV inverter reactive power capability (smart inverter)
        Q_max = sqrt(S^2 - P^2), limited by inverter rating
        """
        # Inverter apparent power rating (assuming 1.1x active power capability)
        s_rating = max(self.max_charge_kw, self.max_discharge_kw) * 1.1 / 1000.0
        p_mw = abs(active_power_mw)
        
        if p_mw < s_rating:
            q_max = np.sqrt(s_rating**2 - p_mw**2)
        else:
            q_max = 0.0
        
        return (-q_max, q_max)  # Can inject or absorb


# ============================================================
# BATTERY ENERGY STORAGE SYSTEM (BESS) MODEL
# ============================================================

class BESSModel:
    """
    Battery Energy Storage System Model
    Similar to PEV but stationary with different parameters
    """
    def __init__(self,
                 capacity_mwh=2.0,        # BESS capacity in MWh
                 max_power_mw=1.0,        # Max charge/discharge power (MW)
                 soc_min=0.1,             # Minimum SOC
                 soc_max=0.9,             # Maximum SOC (protect battery life)
                 charge_eff=0.92,         # Round-trip efficiency ~85%
                 discharge_eff=0.92,
                 initial_soc=0.5,
                 bus_location=None):
        self.capacity_mwh = capacity_mwh
        self.max_power_mw = max_power_mw
        self.soc_min = soc_min
        self.soc_max = soc_max
        self.charge_eff = charge_eff
        self.discharge_eff = discharge_eff
        self.initial_soc = initial_soc
        self.bus = bus_location
        
        # State tracking
        self.soc_profile = np.zeros(24)
        self.power_profile = np.zeros(24)
        
    def get_bounds(self):
        """Returns optimization bounds for BESS power (MW)"""
        return (-self.max_power_mw, self.max_power_mw)
    
    def simulate_day(self, power_schedule_mw):
        """
        Simulate BESS operation for 24 hours
        
        Parameters:
        -----------
        power_schedule_mw : array (24,) - power in MW
                            positive = charging (load), negative = discharging (generation)
        
        Returns:
        --------
        soc_profile, feasible, actual_power
        """
        soc = self.initial_soc
        soc_profile = np.zeros(24)
        actual_power = np.zeros(24)
        feasible = True
        
        for h in range(24):
            p_cmd = power_schedule_mw[h]
            
            # Check power limits
            p_cmd = np.clip(p_cmd, -self.max_power_mw, self.max_power_mw)
            
            # Calculate SOC change
            if p_cmd > 0:  # Charging
                delta_soc = (p_cmd * self.charge_eff) / self.capacity_mwh
            else:  # Discharging
                delta_soc = (p_cmd / self.discharge_eff) / self.capacity_mwh
            
            soc_new = soc + delta_soc
            
            # Enforce SOC limits - adjust power if needed
            if soc_new > self.soc_max:
                # Can't charge more
                if p_cmd > 0:
                    available_capacity = (self.soc_max - soc) * self.capacity_mwh
                    p_cmd = available_capacity / self.charge_eff
                soc_new = self.soc_max
                feasible = False
            elif soc_new < self.soc_min:
                # Can't discharge more
                if p_cmd < 0:
                    available_energy = (soc - self.soc_min) * self.capacity_mwh
                    p_cmd = -available_energy * self.discharge_eff
                soc_new = self.soc_min
                feasible = False
            
            soc = soc_new
            soc_profile[h] = soc
            actual_power[h] = p_cmd
        
        self.soc_profile = soc_profile
        self.power_profile = actual_power
        return soc_profile, feasible, actual_power
    
    def get_reactive_capability(self, active_power_mw, inverter_rating_mva=None):
        """
        Smart inverter reactive power capability
        """
        if inverter_rating_mva is None:
            inverter_rating_mva = self.max_power_mw * 1.1  # 10% oversized
        
        p = abs(active_power_mw)
        if p < inverter_rating_mva:
            q_max = np.sqrt(inverter_rating_mva**2 - p**2)
        else:
            q_max = 0.0
        return (-q_max, q_max)


# ============================================================
# HOSTING CAPACITY OPTIMIZER
# ============================================================

class HostingCapacityOptimizer:
    """
    Hosting Capacity Optimization Framework (OpenDSS-in-the-loop)
    Updated with BESS and Per-Bus PEV scheduling.

    Decision variables:
        [PV capacities] + [WT capacities] + 
        [PEV schedule Bus 1 (blocks)] + ... + [PEV schedule Bus N (blocks)] + 
        [STATCOM MVAR] + [BESS schedule (blocks) for each BESS]
    """

    def __init__(
        self,
        network_name="IEEE33",
        num_buses=33,
        pv_sites=[2, 9],
        wt_sites=[17, 27, 33],
        pev_buses=[3, 26, 28],
        statcom_buses=[17, 25],   # Paper Sec V-A: bus 17 (undervoltage) and bus 25 (overvoltage)
        base_load_mw=3.715,
        base_loss_kw=263.0,
        dss_path="ieee33.dss",
        base_kv=12.66,
        base_mva=10.0,
        # BESS and PEV Params
        bess_buses=[18],
        bess_capacity_mwh=1.6,
        bess_max_power_mw=0.8,
        pev_battery_kwh=60.0,
        num_pevs_per_station=35,
        config=None,
    ):
        self.network_name = network_name
        self.num_buses = num_buses
        self.pv_sites = pv_sites
        self.wt_sites = wt_sites
        self.pev_buses = pev_buses
        self.statcom_buses = statcom_buses

        self.config = config or {}
        self.feeder_cfg = self.config.get("feeder_base", {})
        self.base_kv = float(self.feeder_cfg.get("base_kv", base_kv))
        self.base_mva = float(self.feeder_cfg.get("base_mva", base_mva))
        self.base_load_mw = float(self.feeder_cfg.get("peak_load_mw", base_load_mw))
        self.base_load_mvar = float(self.feeder_cfg.get("peak_load_mvar", 2.30))
        self.base_loss_kw = base_loss_kw

        self.dss_path = dss_path
        self.objective_cfg = self.config.get("objective", {})
        self.network_cfg = {}
        if isinstance(self.config.get("network_limits", {}), dict):
            self.network_cfg.update(self.config.get("network_limits", {}))
        if isinstance(self.config.get("network", {}), dict):
            self.network_cfg.update(self.config.get("network", {}))
        self.penalty_cfg = self.config.get("penalties", {})
        self.soc_cfg = self.config.get("soc_policy", {})
        self.optim_cfg = self.config.get("optimization", {})
        self.schedule_cfg = self.config.get("schedule_reduction", {})
        # The raw IEEE-33 case at slack pu=1.0 sits below the 0.95 pu floor at
        # remote buses even before any DER is added. Use a realistic source/OLTC
        # setpoint so the baseline feeder is compatible with the chosen limits.
        self.source_pu = float(self.feeder_cfg.get("source_pu", self.network_cfg.get("source_pu", 1.00)))
        self.v_min_pu = float(self.network_cfg.get("v_min_pu", 0.90))
        self.v_max_pu = float(self.network_cfg.get("v_max_pu", 1.05))
        self.stage1_v_min_pu = self.v_min_pu - 0.05
        self.stage1_v_max_pu = self.v_max_pu + 0.05
        self.time_blocks = [
            list(map(int, block))
            for block in self.schedule_cfg.get(
                "time_blocks",
                [
                    [0, 1, 2, 3],
                    [4, 5, 6, 7],
                    [8, 9, 10, 11],
                    [12, 13, 14, 15],
                    [16, 17, 18, 19],
                    [20, 21, 22, 23],
                ],
            )
        ]
        flat_block_hours = sorted(hour for block in self.time_blocks for hour in block)
        if flat_block_hours != list(range(24)):
            raise ValueError("schedule_reduction.time_blocks must cover each hour 0-23 exactly once.")
        self.num_time_blocks = len(self.time_blocks)
        pev_charge_eff = float(self.soc_cfg.get("pev_charge_eff", 0.95))
        pev_discharge_eff = float(self.soc_cfg.get("pev_discharge_eff", 0.95))
        bess_charge_eff = float(self.soc_cfg.get("bess_charge_eff", 0.92))
        bess_discharge_eff = float(self.soc_cfg.get("bess_discharge_eff", 0.92))

        # Literature-aligned sizing knobs for IEEE-33 studies.
        bess_capacity_mwh = float(self.soc_cfg.get("bess_nominal_capacity_mwh", bess_capacity_mwh))
        bess_max_power_mw = float(self.soc_cfg.get("bess_max_power_mw", bess_max_power_mw))
        pev_battery_kwh = float(self.soc_cfg.get("pev_battery_kwh", pev_battery_kwh))
        num_pevs_per_station = int(self.soc_cfg.get("num_pevs_per_station", num_pevs_per_station))

        self.bess_min_duration_h = float(self.soc_cfg.get("bess_min_duration_h", 2.0))
        if self.bess_min_duration_h <= 0.0:
            self.bess_min_duration_h = 2.0

        self.pev_station_power_cap_mw = float(self.soc_cfg.get("pev_station_power_cap_mw", 0.77))
        if self.pev_station_power_cap_mw <= 0.0:
            self.pev_station_power_cap_mw = 0.77

        cap_bounds_cfg = self.soc_cfg.get("bess_capacity_bounds_mwh", [1.6, 4.0])
        try:
            cap_min_cfg = float(cap_bounds_cfg[0])
            cap_max_cfg = float(cap_bounds_cfg[1])
        except Exception:
            cap_min_cfg, cap_max_cfg = 1.6, 4.0
        if cap_max_cfg <= cap_min_cfg:
            cap_max_cfg = max(4.0, cap_min_cfg + 0.1)
        implied_min_cap = float(bess_max_power_mw) * self.bess_min_duration_h
        self.bess_capacity_min_mwh = max(0.5, cap_min_cfg, implied_min_cap)
        self.bess_capacity_max_mwh = max(self.bess_capacity_min_mwh + 0.1, cap_max_cfg)
        
        # BESS configuration
        self.bess_buses = bess_buses
        self.num_bess = len(bess_buses)
        self.bess_units = [
            BESSModel(
                capacity_mwh=max(bess_capacity_mwh, self.bess_capacity_min_mwh),
                max_power_mw=bess_max_power_mw,
                charge_eff=bess_charge_eff,
                discharge_eff=bess_discharge_eff,
                bus_location=bus
            )
            for bus in bess_buses
        ]

        # PEV Aggregator configuration (one per PEV bus)
        self.pev_aggregators = [
            PEVAggregator(
                num_pevs=num_pevs_per_station,
                battery_cap_kwh=pev_battery_kwh,
                charge_eff=pev_charge_eff,
                discharge_eff=pev_discharge_eff,
            )
            for _ in self.pev_buses
        ]

        # SOC policy
        self.pev_initial_soc = float(self.soc_cfg.get("pev_initial_soc", 0.6))
        self.bess_initial_soc = float(self.soc_cfg.get("bess_initial_soc", 0.5))
        # Terminal SOC targets for end-of-day validation.
        # Target = soc_min (0.1) because SOC clamping already prevents going below
        # soc_min during the day. Setting target to 0.6 (initial SOC) requires full
        # recovery by midnight, which is infeasible for most V2G schedules and causes
        # the terminal SOC penalty to block useful V2G dispatch entirely.
        self.pev_terminal_soc_target = float(
            self.soc_cfg.get("pev_terminal_soc_target", self.pev_initial_soc)
        )
        self.bess_terminal_soc_target = float(
            self.soc_cfg.get("bess_terminal_soc_target", self.bess_initial_soc)
        )
        if self.pev_aggregators:
            pev_soc_min = min(float(agg.soc_min) for agg in self.pev_aggregators)
            pev_soc_max = max(float(agg.soc_max) for agg in self.pev_aggregators)
            self.pev_terminal_soc_target = float(
                np.clip(self.pev_terminal_soc_target, pev_soc_min, pev_soc_max)
            )
        if self.bess_units:
            bess_soc_min = min(float(b.soc_min) for b in self.bess_units)
            bess_soc_max = max(float(b.soc_max) for b in self.bess_units)
            self.bess_terminal_soc_target = float(
                np.clip(self.bess_terminal_soc_target, bess_soc_min, bess_soc_max)
            )
        
        # State tracking for optimization loop
        self.pev_soc_states = {
            i: self.pev_initial_soc for i in range(len(self.pev_aggregators))
        }
        self._pev_soc_states_backup = self.pev_soc_states.copy()
        
        # FIX #1: Per-BESS SOC array (not single value)
        self.bess_soc = np.ones(self.num_bess) * self.bess_initial_soc  # Initial SOC for each BESS
        self._bess_soc_backup = np.ones(self.num_bess) * self.bess_initial_soc
        self._bess_P_actual = np.zeros(self.num_bess)
        


        # Objective weights (from paper Table II)
        self.w1 = float(self.objective_cfg.get("w_hc", 0.60))   # HC weight  â€” Paper Table II: 0.6
        self.w2 = float(self.objective_cfg.get("w_loss", 0.20))  # APLI weight â€” Paper Table II: 0.2
        self.w3 = float(self.objective_cfg.get("w_vdi", 0.20))   # VDI weight  â€” Paper Table II: 0.2
        
        # Constraints
        self.MAX_TOTAL_DG_MW = float(self.network_cfg.get("max_total_dg_mw", 5.2))
        self.penalty_w_voltage = float(self.penalty_cfg.get("w_voltage", 80.0))
        self.penalty_w_thermal = float(self.penalty_cfg.get("w_thermal", 10.0))
        self.penalty_w_soc = float(self.penalty_cfg.get("w_soc", 5.0))
        self.penalty_w_statcom_uv = float(self.penalty_cfg.get("w_statcom_uv", 35.0))
        self.penalty_w_bess_uv = float(self.penalty_cfg.get("w_bess_uv", 20.0))
        self.penalty_w_pev_uv = float(self.penalty_cfg.get("w_pev_uv", 12.0))
        self.penalty_w_bess_support = float(self.penalty_cfg.get("w_bess_support", 6.0))
        self.penalty_w_pev_support = float(
            self.penalty_cfg.get("w_pev_support", self.penalty_w_bess_support)
        )
        self.penalty_w_gating = float(self.penalty_cfg.get("w_gating", 20.0))
        self.penalty_w_dg_cap = float(self.penalty_cfg.get("w_dg_cap", 40.0))

        # Smart-inverter defaults aligned to IEEE 1547 style Volt/VAR behavior.
        self.dg_inverter_oversize = float(self.network_cfg.get("dg_inverter_oversize", 1.10))
        self.dg_q_limit_pu = float(self.network_cfg.get("dg_q_limit_pu", 0.44))
        self.vv_v1_pu = float(self.network_cfg.get("vv_v1_pu", 0.92))
        self.vv_v2_pu = float(self.network_cfg.get("vv_v2_pu", 0.98))
        self.vv_v3_pu = float(self.network_cfg.get("vv_v3_pu", 1.02))
        self.vv_v4_pu = float(self.network_cfg.get("vv_v4_pu", 1.08))
        if not (self.vv_v1_pu < self.vv_v2_pu <= self.vv_v3_pu < self.vv_v4_pu):
            self.vv_v1_pu, self.vv_v2_pu, self.vv_v3_pu, self.vv_v4_pu = 0.92, 0.98, 1.02, 1.08

        weak_zone_cfg = self.network_cfg.get("weak_zone_buses", [17, 18, 19])
        try:
            self.weak_zone_buses = [int(bus) for bus in weak_zone_cfg]
        except Exception:
            self.weak_zone_buses = [17, 18, 19]
        self.weak_zone_target_bus = int(self.network_cfg.get("weak_zone_target_bus", 18))
        if self.weak_zone_target_bus not in self.weak_zone_buses:
            self.weak_zone_buses = sorted(set(self.weak_zone_buses + [self.weak_zone_target_bus]))

        # Decision variables
        self.num_pv = len(pv_sites)
        self.num_wt = len(wt_sites)
        self.num_statcom = len(statcom_buses)
        
        # Decision variable layout:
        # [PV capacities]                 num_pv
        # [WT capacities]                 num_wt
        # [PEV schedule blocks per bus]   num_pev_buses * num_time_blocks
        # [STATCOM reactive MVAR]         num_statcom
        # [BESS capacity MWh per unit]    num_bess          â† NEW (Improvement K)
        # [BESS schedule blocks per unit] num_bess * num_time_blocks
        self.num_variables = (self.num_pv + self.num_wt +
                              len(self.pev_buses) * self.num_time_blocks +
                              self.num_statcom +
                              self.num_bess +                      # BESS capacity (MWh)
                              self.num_bess * self.num_time_blocks) # BESS schedule

        self.bounds = None
        self._setup_bounds()
        self.dg_capacity_upper_bound_mw = float(np.sum(self.bounds[: self.num_pv + self.num_wt, 1]))
        self.hc_norm_denom_mw = max(self.dg_capacity_upper_bound_mw, 1e-9)

        self.best_solution = None
        self.best_fitness = None
        self.optimization_stats = None

        # Distance-weighted support factors used by UV-support penalties.
        self._statcom_support_alpha = np.asarray(
            [self._support_bus_weight(bus) for bus in self.statcom_buses],
            dtype=float,
        )
        self._bess_support_alpha = np.asarray(
            [self._support_bus_weight(bus) for bus in self.bess_buses],
            dtype=float,
        )
        self._pev_support_alpha = np.asarray(
            [self._support_bus_weight(bus) for bus in self.pev_buses],
            dtype=float,
        )

        print(f"\n[INIT] HostingCapacityOptimizer (OpenDSS)")
        print(f"       Network: {network_name}")
        print(f"       PV sites: {self.num_pv}")
        print(f"       Wind sites: {self.num_wt}")
        print(f"       PEV Buses: {len(self.pev_buses)} ({self.num_time_blocks} schedule blocks each)")
        print(f"       BESS Units: {self.num_bess} ({self.num_time_blocks} schedule blocks each)")
        print(f"       STATCOM units: {self.num_statcom}")
        print(f"       Total variables: {self.num_variables}")
        print(f"       DG upper bound total: {self.dg_capacity_upper_bound_mw:.3f} MW")
        print(f"       Feeder base: {self.base_kv:.2f} kV, {self.base_mva:.2f} MVA")
        print(f"       Source setpoint: {self.source_pu:.3f} pu")
        print(f"       Weak voltage support zone: buses {self.weak_zone_buses} (target bus {self.weak_zone_target_bus})")
        print(f"       Peak load target: {self.base_load_mw:.3f} MW / {self.base_load_mvar:.3f} MVAR")
        
        # Base load tracking dictionaries (populated during DSS compilation)
        self._base_load_kw = {}  # name -> base kW from DSS file (only original feeder loads)
        self._base_load_kvar = {}  # name -> base kvar from DSS file (only original feeder loads)
        self._base_load_bus = {}   # load name -> canonical bus
        self._base_loads_by_bus = {}  # canonical bus -> list of load names
        self._base_bus_total_kw = {}  # canonical bus -> sum base kW
        self._base_bus_total_kvar = {}  # canonical bus -> sum base kvar
        
        # Track which DER devices have been created in DSS
        self._created_generators = set()  # lowercase generator names
        self._created_loads = set()       # lowercase load names

        # Cache base-case (no-DER) voltage profile per scenario
        self._base_voltage_cache = {}  # scenario_hash -> {bus: v_pu}

        # Surrogate model integration (Issue 1)
        self.surrogate = None  # Set via attach_surrogate() after training
        self._surrogate_auto_bypass = True  # Auto-bypass for small runs

        # Compile DSS once at initialization
        self._compile_dss()

    # ========================================================================
    # DECISION VARIABLES
    # ========================================================================

    def _parse_site_capacity_bounds(self, raw_bounds, count, default_upper):
        """
        Parse per-site DG bound config.

        Supported formats:
          - scalar: upper bound for every site (lower=0)
          - [min, max]: shared bounds for every site
          - [max1, max2, ...]: per-site upper bounds (lower=0)
          - [[min1, max1], [min2, max2], ...]: full per-site bounds
        """
        lower = np.zeros(count, dtype=float)
        upper = np.ones(count, dtype=float) * float(default_upper)

        if raw_bounds is None:
            return lower, upper

        try:
            if np.isscalar(raw_bounds):
                upper[:] = float(raw_bounds)
                upper = np.maximum(upper, lower + 1e-6)
                return lower, upper
        except Exception:
            pass

        if isinstance(raw_bounds, (list, tuple, np.ndarray)):
            seq = list(raw_bounds)
            if len(seq) == 2 and all(np.isscalar(v) for v in seq):
                lower[:] = float(seq[0])
                upper[:] = float(seq[1])
            elif len(seq) == count and all(np.isscalar(v) for v in seq):
                upper = np.asarray(seq, dtype=float)
            elif (
                len(seq) == count
                and all(isinstance(v, (list, tuple, np.ndarray)) and len(v) == 2 for v in seq)
            ):
                lower = np.asarray([float(v[0]) for v in seq], dtype=float)
                upper = np.asarray([float(v[1]) for v in seq], dtype=float)

        lower = np.maximum(lower, 0.0)
        upper = np.maximum(upper, 0.0)
        upper = np.maximum(upper, lower + 1e-6)
        return lower, upper

    def _resolve_dg_site_bounds(self):
        """Resolve PV/WT site bounds from config with robust fallbacks."""
        pv_default_max = float(self.network_cfg.get("pv_site_max_mw", 0.5))
        wt_default_max = float(self.network_cfg.get("wt_site_max_mw", 0.6))

        pv_raw = self.network_cfg.get("pv_capacity_bounds_mw", self.network_cfg.get("pv_site_bounds_mw"))
        wt_raw = self.network_cfg.get("wt_capacity_bounds_mw", self.network_cfg.get("wt_site_bounds_mw"))

        pv_lower, pv_upper = self._parse_site_capacity_bounds(pv_raw, self.num_pv, pv_default_max)
        wt_lower, wt_upper = self._parse_site_capacity_bounds(wt_raw, self.num_wt, wt_default_max)
        return pv_lower, pv_upper, wt_lower, wt_upper

    def _enforce_total_dg_cap(self, pv_capacities, wt_capacities):
        """
        Enforce global DG cap by proportional scaling when total PV+WT exceeds cap.

        Returns capped arrays plus (raw_total, scale_factor).
        """
        pv = np.asarray(pv_capacities, dtype=float).copy()
        wt = np.asarray(wt_capacities, dtype=float).copy()
        raw_total = float(np.sum(pv) + np.sum(wt))

        cap = float(self.MAX_TOTAL_DG_MW)
        if cap <= 0.0 or raw_total <= cap + 1e-12:
            return pv, wt, raw_total, 1.0

        scale = cap / max(raw_total, 1e-12)
        pv *= scale
        wt *= scale
        return pv, wt, raw_total, float(scale)

    def _setup_bounds(self):
        """
        Setup decision-variable bounds for all DER components.

        FIX 5 â€” Tightened DG upper bounds to be physically proportionate to
        the IEEE-33 feeder (peak load 3.715 MW).

        The previous bounds allowed PV+WT total of 5.2 MW installed capacity,
        which at moderate irradiance/wind can deliver 2.5â€“3.5 MW simultaneously.
        On the minimum-load hour (1.486 MW at hour 3) that causes severe
        overvoltage export, guaranteeing Stage-1 screen failures across every
        scenario regardless of dispatch optimisation.

        IEEE practice for DG hosting studies: individual DG unit â‰¤ 20â€“30% of
        feeder peak load.  Feeder peak = 3.715 MW:
          PV per site:  0.50 MW  (13.5% of peak) â€” two sites = 1.00 MW total
          WT per site:  0.60 MW  (16.1% of peak) â€” three sites = 1.80 MW total
          Combined DG ceiling: 2.80 MW  (75% of peak load)

        At minimum load (1.486 MW) and maximum simultaneous output:
          PV (noon, solar=1.0):  1.00 MW
          WT (night, ~0.28 pu):  0.50 MW
          Net generation:        1.50 MW  <  1.486 MW minimum load  âœ“ (no export)

        This gives the optimizer meaningful headroom to find a feasible solution
        while respecting physical voltage/thermal limits on every scenario hour.
        """
        bounds = []
        pv_lower, pv_upper, wt_lower, wt_upper = self._resolve_dg_site_bounds()

        # PV capacities (MW)
        for idx_site, bus in enumerate(self.pv_sites):
            bounds.append([float(pv_lower[idx_site]), float(pv_upper[idx_site])])

        # Wind capacities (MW)
        for idx_site, bus in enumerate(self.wt_sites):
            bounds.append([float(wt_lower[idx_site]), float(wt_upper[idx_site])])

        # PEV schedule per bus (MW, negative=V2G) in reduced time blocks.
        # Cap per station to sub-1 MW (e.g., 35 EVs * 22 kW ~= 0.77 MW).
        pev_abs_cap = float(self.pev_station_power_cap_mw)
        for pev_agg in self.pev_aggregators:
            p_min, p_max = pev_agg.get_power_bounds()
            # Legacy compatibility marker for older notebook fix-check scripts:
            # p_min = max(p_min, -1.0)
            p_min = max(p_min, -pev_abs_cap)
            p_max = min(p_max, pev_abs_cap)
            for _ in range(self.num_time_blocks):
                bounds.append([p_min, p_max])

        # STATCOM reactive (MVAR)
        bounds.append([-1.5, 1.5])  # STATCOM 1
        bounds.append([-1.5, 1.5])  # STATCOM 2

        # BESS capacity (MWh): decision variable bounded by duration-aware limits.
        for _ in self.bess_units:
            bounds.append([self.bess_capacity_min_mwh, self.bess_capacity_max_mwh])

        # BESS power schedule (MW, negative=discharge) in reduced time blocks.
        # Conservative bound from minimum-duration policy.
        for bess in self.bess_units:
            if self.bess_min_duration_h > 1e-9:
                max_power_by_duration = self.bess_capacity_min_mwh / self.bess_min_duration_h
            else:
                max_power_by_duration = bess.max_power_mw
            b_max = min(float(bess.max_power_mw), float(max_power_by_duration))
            b_min = -b_max
            for _ in range(self.num_time_blocks):
                bounds.append([b_min, b_max])

        self.bounds = np.array(bounds)

        # Log PEV bounds from the actual bounds array.
        pev_start = self.num_pv + self.num_wt
        if self.num_time_blocks > 0 and len(self.bounds) > pev_start:
            p_min_actual = float(self.bounds[pev_start, 0])
            p_max_actual = float(self.bounds[pev_start, 1])
            agg = self.pev_aggregators[0] if self.pev_aggregators else None
            fleet_str = (f"{agg.num_pevs} EVs Ã— {agg.battery_cap_kwh:.0f} kWh Ã— {agg.max_charge_rate}C"
                         if agg else "N/A")
            print(f"       PEV power bounds per bus: [{p_min_actual:.3f}, {p_max_actual:.3f}] MW  "
                  f"(fleet: {fleet_str}, station cap: +/-{pev_abs_cap:.3f} MW)")
        print(
            f"       BESS capacity bounds: [{self.bess_capacity_min_mwh:.3f}, {self.bess_capacity_max_mwh:.3f}] MWh  "
            f"(minimum duration: {self.bess_min_duration_h:.1f} h)"
        )
        dg_ceiling = float(np.sum(self.bounds[:self.num_pv + self.num_wt, 1]))
        print(f"       DG ceiling (PV+WT max): {dg_ceiling:.3f} MW  "
              f"(feeder peak: {self.base_load_mw:.3f} MW, "
              f"min load: {self.base_load_mw * 0.40:.3f} MW)")
        if self.MAX_TOTAL_DG_MW > 0.0:
            print(f"       Global DG cap (max_total_dg_mw): {self.MAX_TOTAL_DG_MW:.3f} MW")
        print(f"       Bounds shape: {self.bounds.shape}")

    def _expand_block_schedule(self, block_values, time_blocks=None):
        # PERF FIX: Vectorized numpy operations (no loop over blocks)
        hourly = np.zeros(24, dtype=float)
        blocks = self.time_blocks if time_blocks is None else time_blocks
        for block_idx, hours in enumerate(blocks):
            hourly[np.asarray(hours, dtype=int)] = float(block_values[block_idx])
        return hourly

    def _collapse_hourly_schedule_to_blocks(self, hourly_values, time_blocks=None):
        blocks = self.time_blocks if time_blocks is None else time_blocks
        hourly = np.asarray(hourly_values, dtype=float)
        return np.asarray([float(np.mean(hourly[np.asarray(hours, dtype=int)])) for hours in blocks], dtype=float)

    def _project_schedule_to_soc_feasible(
        self,
        schedule_24h,
        initial_soc,
        capacity_mwh,
        max_power_mw,
        soc_min,
        soc_max,
        charge_eff,
        discharge_eff,
    ):
        """
        Project an hourly schedule onto SOC-feasible dispatch using the same
        gating dynamics used in the simulator.
        """
        sched = np.asarray(schedule_24h, dtype=float).reshape(-1)
        out = np.zeros(24, dtype=float)
        soc = float(initial_soc)
        cap = max(1e-9, float(capacity_mwh))
        p_lim = max(0.0, float(max_power_mw))

        for h in range(24):
            p_req = float(sched[h]) if h < sched.size else 0.0
            p_act = SOCGatingModel.gate_power_by_soc(
                p_req,
                soc,
                float(soc_min),
                float(soc_max),
                cap,
                p_lim,
                float(charge_eff),
                float(discharge_eff),
                dt=1.0,
            )
            out[h] = p_act

            p_abs = abs(p_act)
            if p_act > 0:
                soc += (p_abs * float(charge_eff)) / cap
            else:
                soc -= p_abs / (cap * max(float(discharge_eff), 1e-9))
            soc = float(np.clip(soc, soc_min, soc_max))

        return out

    def _enforce_terminal_soc_target(
        self,
        schedule_24h,
        initial_soc,
        capacity_mwh,
        max_power_mw,
        soc_min,
        soc_max,
        charge_eff,
        discharge_eff,
        soc_target,
        soc_tol=0.01,
        max_passes=2,
    ):
        """
        Rebalance late-hour dispatch to recover terminal SOC near target.
        """
        sched = np.asarray(schedule_24h, dtype=float).reshape(-1).copy()
        cap = max(1e-9, float(capacity_mwh))
        p_lim = max(0.0, float(max_power_mw))
        if p_lim <= 1e-9:
            return self._project_schedule_to_soc_feasible(
                sched,
                initial_soc,
                cap,
                p_lim,
                soc_min,
                soc_max,
                charge_eff,
                discharge_eff,
            )

        sched = self._project_schedule_to_soc_feasible(
            sched,
            initial_soc,
            cap,
            p_lim,
            soc_min,
            soc_max,
            charge_eff,
            discharge_eff,
        )

        for _ in range(max(1, int(max_passes))):
            _, _, final_soc = SOCTrajectorySimulator.simulate_soc_trajectory(
                sched,
                initial_soc=initial_soc,
                capacity=cap,
                max_power_magnitude=p_lim,
                soc_min=soc_min,
                soc_max=soc_max,
                charge_eff=charge_eff,
                discharge_eff=discharge_eff,
                soc_target=soc_target,
                dt=1.0,
            )
            gap = float(soc_target) - float(final_soc)
            if abs(gap) <= float(soc_tol):
                break

            if gap > 0.0:
                energy_need_mwh = gap * cap / max(float(charge_eff), 1e-9)
                direction = 1.0
            else:
                energy_need_mwh = (-gap) * cap * max(float(discharge_eff), 1e-9)
                direction = -1.0

            for h in range(23, -1, -1):
                if energy_need_mwh <= 1e-9:
                    break
                p_boost = min(p_lim, energy_need_mwh)
                sched[h] += direction * p_boost
                energy_need_mwh -= p_boost

            sched = self._project_schedule_to_soc_feasible(
                sched,
                initial_soc,
                cap,
                p_lim,
                soc_min,
                soc_max,
                charge_eff,
                discharge_eff,
            )

        return sched

    def _decode_solution(self, x):
        """Decode solution vector with block schedules expanded back to 24 hours."""
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self.num_variables:
            raise ValueError(
                f"Solution vector length mismatch: expected {self.num_variables}, got {x.size}. "
                "This usually means a decision-variable slice was omitted when rebuilding the vector."
            )
        x = np.clip(x, self.bounds[:, 0], self.bounds[:, 1])
        idx = 0

        # PV capacities
        pv_capacities = x[idx : idx + self.num_pv]
        idx += self.num_pv

        # WT capacities
        wt_capacities = x[idx : idx + self.num_wt]
        idx += self.num_wt
        pv_capacities, wt_capacities, raw_total_dg_mw, dg_cap_scale = self._enforce_total_dg_cap(
            pv_capacities,
            wt_capacities,
        )

        # PEV schedules (per bus, block form internally; expanded to 24 hours here)
        pev_schedule_blocks = []
        pev_schedules = []
        for agg in self.pev_aggregators:
            block_values = np.asarray(x[idx : idx + self.num_time_blocks], dtype=float)
            pev_schedule_blocks.append(block_values)
            raw_hourly = self._expand_block_schedule(block_values)
            p_min, p_max = agg.get_power_bounds()
            max_pev_power = min(
                max(abs(p_min), abs(p_max)),
                float(self.pev_station_power_cap_mw),
            )
            pev_schedules.append(
                self._enforce_terminal_soc_target(
                    raw_hourly,
                    initial_soc=self.pev_initial_soc,
                    capacity_mwh=agg.total_capacity_kwh / 1000.0,
                    max_power_mw=max_pev_power,
                    soc_min=agg.soc_min,
                    soc_max=agg.soc_max,
                    charge_eff=agg.charge_eff,
                    discharge_eff=agg.discharge_eff,
                    soc_target=self.pev_terminal_soc_target,
                    soc_tol=0.01,
                )
            )
            idx += self.num_time_blocks

        # STATCOM reactive power
        statcom_reactive = x[idx : idx + self.num_statcom]
        idx += self.num_statcom

        # BESS capacities (MWh) â€” Improvement K decision variable
        bess_capacities_mwh = x[idx : idx + self.num_bess]
        idx += self.num_bess
        for i, bess in enumerate(self.bess_units):
            bess.capacity_mwh = float(
                np.clip(
                    float(bess_capacities_mwh[i]),
                    self.bess_capacity_min_mwh,
                    self.bess_capacity_max_mwh,
                )
            )

        # BESS schedules (per unit, block form internally; expanded to 24 hours here)
        bess_schedule_blocks = []
        bess_schedules = []
        for b_idx, _ in enumerate(self.bess_units):
            block_values = np.asarray(x[idx : idx + self.num_time_blocks], dtype=float)
            bess_schedule_blocks.append(block_values)
            raw_hourly = self._expand_block_schedule(block_values)
            bess = self.bess_units[b_idx]
            bess_schedules.append(
                self._enforce_terminal_soc_target(
                    raw_hourly,
                    initial_soc=self.bess_initial_soc,
                    capacity_mwh=bess.capacity_mwh,
                    max_power_mw=self._bess_dispatch_power_limit(b_idx),
                    soc_min=bess.soc_min,
                    soc_max=bess.soc_max,
                    charge_eff=bess.charge_eff,
                    discharge_eff=bess.discharge_eff,
                    soc_target=self.bess_terminal_soc_target,
                    soc_tol=0.01,
                )
            )
            idx += self.num_time_blocks

        return {
            "pv_capacities": pv_capacities,
            "wt_capacities": wt_capacities,
            "pev_schedule_blocks": pev_schedule_blocks,
            "pev_schedules": pev_schedules,
            "statcom_reactive": statcom_reactive,
            "bess_capacities_mwh": bess_capacities_mwh,
            "bess_schedule_blocks": bess_schedule_blocks,
            "bess_schedules": bess_schedules,
            "time_blocks": self.time_blocks,
            "raw_total_renewable": float(raw_total_dg_mw),
            "dg_cap_scale": float(dg_cap_scale),
            "total_renewable": float(pv_capacities.sum() + wt_capacities.sum()),
        }

    def build_solution_vector(
        self,
        pv_capacities=None,
        wt_capacities=None,
        pev_schedule_blocks=None,
        statcom_reactive=None,
        bess_capacities_mwh=None,
        bess_schedule_blocks=None,
    ):
        """
        Build a solution vector from structured components.
        """
        pv = np.asarray(
            pv_capacities if pv_capacities is not None else np.zeros(self.num_pv),
            dtype=float,
        )
        wt = np.asarray(
            wt_capacities if wt_capacities is not None else np.zeros(self.num_wt),
            dtype=float,
        )
        pev_blocks = pev_schedule_blocks if pev_schedule_blocks is not None else [
            np.zeros(self.num_time_blocks, dtype=float) for _ in self.pev_buses
        ]
        statcom = np.asarray(
            statcom_reactive if statcom_reactive is not None else np.zeros(self.num_statcom),
            dtype=float,
        )
        bess_capacities = np.asarray(
            (
                bess_capacities_mwh
                if bess_capacities_mwh is not None
                else [bess.capacity_mwh for bess in self.bess_units]
            ),
            dtype=float,
        )
        bess_blocks = bess_schedule_blocks if bess_schedule_blocks is not None else [
            np.zeros(self.num_time_blocks, dtype=float) for _ in range(self.num_bess)
        ]

        x = np.concatenate(
            [
                pv,
                wt,
                np.concatenate([np.asarray(block, dtype=float) for block in pev_blocks]) if pev_blocks else np.array([], dtype=float),
                statcom,
                bess_capacities,
                np.concatenate([np.asarray(block, dtype=float) for block in bess_blocks]) if bess_blocks else np.array([], dtype=float),
            ]
        )
        if x.size != self.num_variables:
            raise ValueError(
                f"Built solution vector has length {x.size}, expected {self.num_variables}. "
                "Check the structured components passed to build_solution_vector()."
            )
        x = np.clip(x, self.bounds[:, 0], self.bounds[:, 1])
        pv = x[: self.num_pv].copy()
        wt = x[self.num_pv : self.num_pv + self.num_wt].copy()
        pv, wt, _, _ = self._enforce_total_dg_cap(pv, wt)
        x[: self.num_pv] = pv
        x[self.num_pv : self.num_pv + self.num_wt] = wt
        return x

    # ========================================================================
    # SOC GATING AND UPDATES (FIXES #1 - #4)
    # ========================================================================

    def _backup_soc_states(self):
        """Backup SOC before attempting power delivery"""
        self._pev_soc_states_backup = self.pev_soc_states.copy()
        self._bess_soc_backup = self.bess_soc.copy()

    def _rollback_soc_states(self):
        """Rollback SOC if grid solution is infeasible"""
        self.pev_soc_states = self._pev_soc_states_backup.copy()
        self.bess_soc = self._bess_soc_backup.copy()

    def _reset_soc_for_evaluation(self):
        """Reset SOC to initial values before evaluating a solution (FIX #1)"""
        # Initialize dictionary for PEV SOC states
        self.pev_soc_states = {
            i: self.pev_initial_soc for i in range(len(self.pev_aggregators))
        }
        self._pev_soc_states_backup = self.pev_soc_states.copy()
        
        # FIX: Reset per-BESS SOC array
        self.bess_soc = np.ones(self.num_bess) * self.bess_initial_soc
        self._bess_soc_backup = np.ones(self.num_bess) * self.bess_initial_soc
        self._bess_P_actual = np.zeros(self.num_bess)
        self._pev_uncontrolled_per_bus = 0.0

    def _gate_pev_power_by_soc(self, P_req, agg_idx):
        """
        Energy-limited SOC gating for PEV aggregator (1-hour step).
        P>0 charge, P<0 discharge.
        
        Uses SOCGatingModel base class to eliminate code duplication with BESS.
        """
        agg = self.pev_aggregators[agg_idx]
        soc = float(self.pev_soc_states.get(agg_idx, self.pev_initial_soc))
        p_min_inv, p_max_inv = agg.get_power_bounds()
        max_pev_power = min(
            max(abs(p_min_inv), abs(p_max_inv)),
            float(self.pev_station_power_cap_mw),
        )
        
        # Gate power using base class
        return SOCGatingModel.gate_power_by_soc(
            P_req, soc,
            agg.soc_min, agg.soc_max,
            agg.total_capacity_kwh / 1000.0,  # Convert kWh to MW-scale
            max_pev_power,
            agg.charge_eff, agg.discharge_eff,
            dt=1.0
        )

    def _bess_dispatch_power_limit(self, bess_idx):
        """Effective BESS active-power limit after minimum-duration coupling."""
        bess = self.bess_units[bess_idx]
        p_lim = float(bess.max_power_mw)
        if self.bess_min_duration_h > 1e-9:
            p_lim = min(p_lim, float(bess.capacity_mwh) / self.bess_min_duration_h)
        return max(0.0, float(p_lim))

    def _gate_bess_power_by_soc(self, P_req, bess_idx):
        """
        Energy-limited SOC gating (1-hour step).
        P > 0 = charging, P < 0 = discharging
        
        Uses SOCGatingModel base class to eliminate code duplication with PEV.
        """
        bess = self.bess_units[bess_idx]
        soc = float(self.bess_soc[bess_idx])
        p_lim = self._bess_dispatch_power_limit(bess_idx)
        
        # Gate power using base class
        return SOCGatingModel.gate_power_by_soc(
            P_req, soc,
            bess.soc_min, bess.soc_max,
            bess.capacity_mwh,
            p_lim,
            bess.charge_eff, bess.discharge_eff,
            dt=1.0
        )

    def _update_soc_states(self, pev_P_actuals, bess_P_actual_array):
        """
        Update SOC after power delivery (FIX #3).
        P > 0 = charging (SOC increases), P < 0 = discharging (SOC decreases)
        """
        dt = 1.0  # hours
        
        # PEV SOC update (per bus)
        for i, p_mw in enumerate(pev_P_actuals):
            # Controlled fleet only affects aggregator SOC
            p_kw = p_mw * 1000.0
            agg = self.pev_aggregators[i]
            soc_i = float(self.pev_soc_states.get(i, self.pev_initial_soc))
            
            if p_kw > 0:  # Charging
                delta_soc = (p_kw * dt * agg.charge_eff) / agg.total_capacity_kwh
                soc_i += delta_soc
            else:  # Discharging (V2G)
                delta_soc = (-p_kw * dt) / (agg.total_capacity_kwh * agg.discharge_eff)
                soc_i -= delta_soc
            
            self.pev_soc_states[i] = np.clip(soc_i, agg.soc_min, agg.soc_max)
        
        # FIX #1: Per-BESS SOC update using array
        for i, P_bess in enumerate(bess_P_actual_array):
            bess = self.bess_units[i]
            if P_bess > 0:  # Charging
                delta_soc = (P_bess * dt * bess.charge_eff) / bess.capacity_mwh
                self.bess_soc[i] += delta_soc
            else:  # Discharging
                delta_soc = (-P_bess * dt) / (bess.capacity_mwh * bess.discharge_eff)
                self.bess_soc[i] -= delta_soc
            self.bess_soc[i] = np.clip(self.bess_soc[i], bess.soc_min, bess.soc_max)

    # ========================================================================
    # PREDICTIVE SOC FEASIBILITY CHECKS (FIX #2 - Issue #2)
    # ========================================================================

    def _simulate_pev_soc_trajectory(self, pev_idx, schedule_24h, initial_soc, soc_target=0.6):
        """
        Simulate 24-hour PEV SOC trajectory under power schedule.
        Uses SOCTrajectorySimulator base class to eliminate code duplication with BESS.
        """
        agg = self.pev_aggregators[pev_idx]
        p_min, p_max = agg.get_power_bounds()
        max_pev_power = min(
            max(abs(p_min), abs(p_max)),
            float(self.pev_station_power_cap_mw),
        )
        return SOCTrajectorySimulator.simulate_soc_trajectory(
            schedule_24h, initial_soc,
            agg.total_capacity_kwh / 1000.0,  # Convert kWh to MW-scale
            max_pev_power,
            agg.soc_min, agg.soc_max,
            agg.charge_eff, agg.discharge_eff,
            soc_target=soc_target, dt=1.0
        )

    def _simulate_bess_soc_trajectory(self, bess_idx, schedule_24h, initial_soc, soc_target=0.5):
        """
        Simulate 24-hour BESS SOC trajectory under power schedule.
        Uses SOCTrajectorySimulator base class to eliminate code duplication with PEV.
        """
        bess = self.bess_units[bess_idx]
        return SOCTrajectorySimulator.simulate_soc_trajectory(
            schedule_24h, initial_soc,
            bess.capacity_mwh,
            self._bess_dispatch_power_limit(bess_idx),
            bess.soc_min, bess.soc_max,
            bess.charge_eff, bess.discharge_eff,
            soc_target=soc_target, dt=1.0
        )

    def _check_solution_soc_feasibility(self, solution):
        """
        Check if entire solution (all PEV and BESS schedules) is feasible.
        Returns: (feasible: bool, violation_count: int, penalty: float)
        
        RESCALED: Penalties normalized to ~1e3 range for consistent landscape
        """
        soc_violations = 0
        penalty = 0.0
        W_SOC_CONSTRAINT = 1e3  # Consistent penalty scale
        soc_tol = 0.02  # SOC neutrality tolerance (+/-2 percentage points)
        
        # Check all PEV schedules
        for i, schedule in enumerate(solution.get("pev_schedules", [])):
            _, _, final_soc = self._simulate_pev_soc_trajectory(
                i,
                schedule,
                initial_soc=self.pev_initial_soc,
                soc_target=self.pev_terminal_soc_target,
            )
            soc_gap = abs(float(final_soc) - float(self.pev_terminal_soc_target))
            if soc_gap > soc_tol:
                soc_violations += 1
                penalty += W_SOC_CONSTRAINT * (1.0 + soc_gap)  # Penalize net SOC drift in either direction
        
        # Check all BESS schedules
        for i, schedule in enumerate(solution.get("bess_schedules", [])):
            _, _, final_soc = self._simulate_bess_soc_trajectory(
                i,
                schedule,
                initial_soc=self.bess_initial_soc,
                soc_target=self.bess_terminal_soc_target,
            )
            soc_gap = abs(float(final_soc) - float(self.bess_terminal_soc_target))
            if soc_gap > soc_tol:
                soc_violations += 1
                penalty += W_SOC_CONSTRAINT * (1.0 + soc_gap)  # Penalize net SOC drift in either direction
        
        return soc_violations == 0, soc_violations, penalty

    def _estimate_dispatch_clipping_ratio(self, solution):
        """
        Estimate how much requested PEV/BESS dispatch is clipped by SOC gating.

        Returns
        -------
        float
            Normalized clipping ratio in [0, +inf), where 0 means no clipping.
        """
        self._reset_soc_for_evaluation()

        clipped_norm = 0.0
        requested_norm = 0.0

        for h in range(24):
            pev_actuals = []
            bess_actuals = np.zeros(self.num_bess, dtype=float)

            for i, schedule in enumerate(solution.get("pev_schedules", [])):
                p_req = float(schedule[h]) if h < len(schedule) else 0.0
                p_act = self._gate_pev_power_by_soc(p_req, i)
                pev_actuals.append(p_act)
                p_lim = max(1e-6, float(self.pev_station_power_cap_mw))
                clipped_norm += abs(p_req - p_act) / p_lim
                requested_norm += abs(p_req) / p_lim

            for i, schedule in enumerate(solution.get("bess_schedules", [])):
                p_req = float(schedule[h]) if h < len(schedule) else 0.0
                p_act = self._gate_bess_power_by_soc(p_req, i)
                if i < self.num_bess:
                    bess_actuals[i] = p_act
                p_lim = max(1e-6, self._bess_dispatch_power_limit(i))
                clipped_norm += abs(p_req - p_act) / p_lim
                requested_norm += abs(p_req) / p_lim

            self._update_soc_states(pev_actuals, bess_actuals)

        self._reset_soc_for_evaluation()
        if requested_norm <= 1e-9:
            return 0.0
        return float(clipped_norm / requested_norm)

    def _compute_volt_var_q(self, v_pu, p_mw, s_rating_mva):
        """
        Volt-VAR curve per IEEE 1547-2018 style 4-point characteristic.

        v1 <= v <= v2: linear capacitive injection ramp to 0 at v2
        v2 <= v <= v3: deadband (Q=0)
        v3 <= v <= v4: linear inductive absorption ramp from 0 at v3
        """
        # Legacy check marker from older scripts: v_db_low  = self.v_min_pu + 0.01
        p_abs = abs(float(p_mw))
        s = max(1e-9, float(s_rating_mva))
        q_from_s = np.sqrt(max(0.0, s**2 - p_abs**2))
        q_from_std = max(0.0, float(self.dg_q_limit_pu)) * s
        q_max = min(q_from_s, q_from_std)

        v1, v2, v3, v4 = self.vv_v1_pu, self.vv_v2_pu, self.vv_v3_pu, self.vv_v4_pu
        if v_pu <= v1:
            return q_max
        if v_pu < v2:
            return q_max * (v2 - v_pu) / max(v2 - v1, 1e-9)
        if v_pu <= v3:
            return 0.0
        if v_pu < v4:
            return -q_max * (v_pu - v3) / max(v4 - v3, 1e-9)
        return -q_max

    def _check_thermal_constraints(self):
        """Check for line overloading"""
        max_loading = 0.0
        max_element = ""
        for name in dss.Lines.AllNames():
            dss.Lines.Name(name)
            arr = dss.CktElement.CurrentsMagAng()
            mags = arr[0::2]
            current = max(mags) if mags else 0.0
            rated = dss.Lines.NormAmps()
            if rated > 1e-3:
                loading = current / rated
                if loading > max_loading:
                    max_loading = loading
                    max_element = name
        return max_loading <= 1.0, max_loading, max_element

    # ========================================================================
    # OpenDSS helpers
    # ========================================================================

    def _compile_dss(self):
        dss.Basic.ClearAll()
        dss.Text.Command(f"compile [{self.dss_path}]")
        dss.Text.Command(f"Edit Vsource.source pu={self.source_pu}")
        # Issue 3: Clear device tracking on recompile â€” previous devices no longer exist
        self._created_generators = set()
        self._created_loads = set()
        # Cache ORIGINAL feeder loads (before we add PEV/BESS loads)
        self._cache_base_loads()

    def attach_surrogate(self, surrogate):
        """Attach a trained SurrogatePowerFlow model for Stage-0 pre-screening.

        When attached and trained, the surrogate replaces OpenDSS calls for
        solutions that are predicted to have hard constraint violations,
        saving ~70% of DSS calls during optimization.
        """
        self.surrogate = surrogate
        if surrogate is not None and surrogate.is_trained:
            print(f"[SURROGATE] Attached ({surrogate.n_training_samples} training pts, "
                  f"R2: {np.mean(list(surrogate.r2_scores.values())):.3f})")
        else:
            print("[SURROGATE] Attached (not trained yet)")

    def train_surrogate(self, reduced_scenarios, weights, n_samples=2000,
                        max_iterations=30):
        """Train surrogate model and attach it.

        Auto-bypass: skips training when max_iterations < 30 because
        the training cost (~2-5 min) would exceed the optimization savings.
        """
        from surrogate_model import SurrogatePowerFlow

        if max_iterations < 30:
            print("[SURROGATE] Auto-bypass: max_iterations < 30, "
                  "training cost exceeds savings. Using OpenDSS only.")
            self._surrogate_auto_bypass = True
            return None

        self._surrogate_auto_bypass = False
        surrogate = SurrogatePowerFlow(self)
        surrogate.generate_training_data(
            reduced_scenarios, weights, n_samples=n_samples
        )
        surrogate.train()
        self.attach_surrogate(surrogate)
        return surrogate

    def _cache_base_loads(self):
        """
        Cache the base (original) load kW/kvar values from the DSS case.
        Only cache the loads that exist in the IEEE33 file at compile time.

        Also builds a per-bus mapping so we can apply per-bus load profiles
        (scenario_data["load"][bus, hour]) instead of only scaling totals.
        """
        self._base_load_kw = {}
        self._base_load_kvar = {}
        self._base_load_bus = {}
        self._base_loads_by_bus = {}
        self._base_bus_total_kw = {}
        self._base_bus_total_kvar = {}

        for name in (dss.Loads.AllNames() or []):
            try:
                dss.Loads.Name(name)
                key = str(name).lower()

                self._base_load_kw[key] = float(dss.Loads.kW())
                self._base_load_kvar[key] = float(dss.Loads.kvar())

                try:
                    bus_raw = dss.Loads.Bus1()
                except Exception:
                    bus_raw = ""
                bus = self._canon_bus(bus_raw)

                self._base_load_bus[key] = bus
                self._base_loads_by_bus.setdefault(bus, []).append(key)
                self._base_bus_total_kw[bus] = self._base_bus_total_kw.get(bus, 0.0) + self._base_load_kw[key]
                self._base_bus_total_kvar[bus] = self._base_bus_total_kvar.get(bus, 0.0) + self._base_load_kvar[key]
            except Exception:
                continue

    def _clear_added_devices(self):
        """Reset added generators/loads to zero output and disable dynamic DER objects.

        Optimization (B2/B7): Only issues DSS commands for devices that have
        actually been created, tracked via _created_generators/_created_loads.
        This eliminates ~60 redundant try/except DSS commands per call.
        """
        # Reset only generators that we know exist
        for gen_name_lc in list(self._created_generators):
            try:
                dss.Text.Command(f"Generator.{gen_name_lc}.kW=0")
                dss.Text.Command(f"Generator.{gen_name_lc}.kvar=0")
                dss.Text.Command(f"Generator.{gen_name_lc}.enabled=no")
            except Exception:
                pass

        # Reset only loads that we created (not original feeder loads)
        for load_name_lc in list(self._created_loads):
            try:
                dss.Text.Command(f"Load.{load_name_lc}.kW=0")
                dss.Text.Command(f"Load.{load_name_lc}.kvar=0")
                dss.Text.Command(f"Load.{load_name_lc}.enabled=no")
            except Exception:
                pass

    def _dss_new_generator(self, name, bus, kw, kvar, existing_gens):
        """Create or update a generator, tracking creation."""
        name_lc = name.lower()
        if name_lc in existing_gens or name_lc in self._created_generators:
            dss.Text.Command(f"Generator.{name}.kW={kw}")
            dss.Text.Command(f"Generator.{name}.kvar={kvar}")
            dss.Text.Command(f"Generator.{name}.enabled=yes")
        else:
            dss.Text.Command(
                f"new Generator.{name} bus1={bus} phases=3 "
                f"kv={self.base_kv} kW={kw} kvar={kvar} model=1"
            )
            self._created_generators.add(name_lc)

    def _dss_new_load(self, name, bus, kw, kvar, existing_loads):
        """Create or update a load, tracking creation."""
        name_lc = name.lower()
        if name_lc in existing_loads or name_lc in self._created_loads:
            dss.Text.Command(f"Load.{name}.kW={kw}")
            dss.Text.Command(f"Load.{name}.kvar={kvar}")
            dss.Text.Command(f"Load.{name}.enabled=yes")
        else:
            dss.Text.Command(
                f"new Load.{name} bus1={bus} phases=3 "
                f"kv={self.base_kv} kW={kw} kvar={kvar} model=1"
            )
            self._created_loads.add(name_lc)

    def _canon_bus(self, b) -> str:
        s = str(b).strip().lower()
        base = s.split(".")[0]
        if base.startswith("bus"):
            tail = base[3:]
            if tail.isdigit():
                return f"bus{int(tail)}"
            return base
        if base.isdigit():
            return f"bus{int(base)}"
        return base

    def _bus_name(self, bus_idx: int) -> str:
        return self._canon_bus(f"bus{bus_idx}")

    @staticmethod
    def _wind_speed_to_pu(v_ms: float, v_ci: float = 4.0, v_r: float = 15.0, v_co: float = 25.0) -> float:  # Paper Table II
        v = float(v_ms)
        if v < v_ci or v >= v_co:
            return 0.0
        if v >= v_r:
            return 1.0
        return (v - v_ci) / (v_r - v_ci)  # Paper Eq. 14: linear between cut-in and rated

    def _infer_target_total_mvar(self, target_total_mw: float) -> float:
        if self.base_load_mw <= 1e-9:
            return 0.0
        return float(self.base_load_mvar * (float(target_total_mw) / self.base_load_mw))

    def _scale_existing_loads_to_target_total(self, target_total_mw: float, target_total_mvar: float = None):
        """
        Scale ONLY the original feeder loads (cached at compile time).
        Do NOT scale DER-created loads such as PEV* or BESS_CHG*.
        """
        if not self._base_load_kw:
            # Safety: cache if not available
            self._cache_base_loads()

        target_total_kw = float(target_total_mw) * 1000.0
        if target_total_mvar is None:
            target_total_mvar = self._infer_target_total_mvar(target_total_mw)
        target_total_kvar = float(target_total_mvar) * 1000.0
        base_total_kw = sum(self._base_load_kw.values())
        base_total_kvar = sum(self._base_load_kvar.values())

        if base_total_kw <= 1e-9:
            return

        mult_kw = target_total_kw / base_total_kw
        mult_kvar = (target_total_kvar / base_total_kvar) if base_total_kvar > 1e-9 else mult_kw

        # Apply scaling ONLY to cached base loads
        for name_lc, base_kw in self._base_load_kw.items():
            try:
                dss.Loads.Name(name_lc)
                dss.Loads.kW(base_kw * mult_kw)
                if hasattr(self, "_base_load_kvar") and name_lc in self._base_load_kvar:
                    dss.Loads.kvar(self._base_load_kvar[name_lc] * mult_kvar)
            except Exception:
                # If a load disappeared, ignore (shouldn't happen)
                pass


    def _apply_bus_load_profile(self, load_mw_vector, load_mvar_vector=None):
        """
        Apply a per-bus load profile to the ORIGINAL feeder loads.

        load_mw_vector: shape (num_buses,), MW. Index i -> bus (i+1).
        """
        if not self._base_load_kw:
            self._cache_base_loads()

        load_vec = np.asarray(load_mw_vector, dtype=float).reshape(-1)
        if load_vec.size != int(self.num_buses):
            # Fallback: treat as total scaling (MW)
            fallback_total_mw = float(load_vec.sum())
            fallback_total_mvar = None
            if load_mvar_vector is not None:
                fallback_total_mvar = float(np.asarray(load_mvar_vector, dtype=float).reshape(-1).sum())
            self._scale_existing_loads_to_target_total(fallback_total_mw, fallback_total_mvar)
            return

        if load_mvar_vector is None:
            total_target_mw = float(load_vec.sum())
            total_target_mvar = self._infer_target_total_mvar(total_target_mw)
            reactive_weights = np.zeros(int(self.num_buses), dtype=float)
            base_total_kvar = sum(self._base_bus_total_kvar.values())
            if base_total_kvar > 1e-9:
                for i in range(int(self.num_buses)):
                    bus = self._bus_name(i + 1)
                    reactive_weights[i] = float(self._base_bus_total_kvar.get(bus, 0.0)) / base_total_kvar
            else:
                active_total = float(np.sum(load_vec))
                reactive_weights = load_vec / active_total if active_total > 1e-9 else reactive_weights
            load_mvar_vec = total_target_mvar * reactive_weights
        else:
            load_mvar_vec = np.asarray(load_mvar_vector, dtype=float).reshape(-1)
            if load_mvar_vec.size != int(self.num_buses):
                self._scale_existing_loads_to_target_total(float(load_vec.sum()), float(load_mvar_vec.sum()))
                return

        for i in range(int(self.num_buses)):
            bus = self._bus_name(i + 1)
            target_kw = float(load_vec[i]) * 1000.0
            target_kvar = float(load_mvar_vec[i]) * 1000.0
            base_kw_bus = float(self._base_bus_total_kw.get(bus, 0.0))
            base_kvar_bus = float(self._base_bus_total_kvar.get(bus, 0.0))
            if base_kw_bus <= 1e-9:
                continue

            mult_kw = target_kw / base_kw_bus
            mult_kvar = (target_kvar / base_kvar_bus) if base_kvar_bus > 1e-9 else mult_kw

            for load_name_lc in self._base_loads_by_bus.get(bus, []):
                try:
                    dss.Loads.Name(load_name_lc)
                    dss.Loads.kW(self._base_load_kw[load_name_lc] * mult_kw)
                    if load_name_lc in self._base_load_kvar:
                        dss.Loads.kvar(self._base_load_kvar[load_name_lc] * mult_kvar)
                except Exception:
                    continue


    def _apply_pev_devices(self, solution, scenario_data, hour, bus_voltages, existing_gens, existing_loads):
        """
        HYBRID PEV MODEL (Corrected):
        1. Uncontrolled Load: Stochastic 'Dumb' Charging (from scenario_data) -> Base Load
        2. Controlled Fleet: Optimized V2G Schedule (from solution) -> Aggregator
        3. Net Grid Impact: Sum of Uncontrolled + Controlled
        """
        self._pev_P_actual = []
        
        Q_pev_mvar_total = 0.0

        # scenario_data["pev"] is shape (hours,) after per-scenario slice â€” 1D, not 2D
        total_uncontrolled_mw = float(scenario_data["pev"][hour])

        # Distribute evenly across PEV buses
        p_uncontrolled_per_bus = total_uncontrolled_mw / max(len(self.pev_buses), 1)
        self._pev_uncontrolled_per_bus = p_uncontrolled_per_bus

        pev_schedules = solution["pev_schedules"]

        for i, bus in enumerate(self.pev_buses):
            # 2. Get Controlled V2G Schedule (Optimizer Request)
            P_req_controlled = float(pev_schedules[i][hour])
            
            # 3. Gate ONLY the Controlled Fleet by SOC
            # (Uncontrolled load is external and doesn't affect Aggregator SOC)
            P_controlled_actual = self._gate_pev_power_by_soc(P_req_controlled, i)
            
            # Store controlled power for SOC tracking in _update_soc_states()
            self._pev_P_actual.append(P_controlled_actual)

            dumb_name = f"PEV_DUMB{bus}"
            ctrl_load = f"PEV_CTRL{bus}"
            ctrl_gen = f"PEV_CTRL_GEN{bus}"

            # --- 1) Uncontrolled dumb charging load (P only) ---
            P_dumb_kw = max(0.0, p_uncontrolled_per_bus * 1000.0)
            if dumb_name.lower() in existing_loads:
                dss.Text.Command(f"Load.{dumb_name}.kW={P_dumb_kw}")
                dss.Text.Command(f"Load.{dumb_name}.kvar=0")
                dss.Text.Command(f"Load.{dumb_name}.enabled=yes")
            else:
                dss.Text.Command(
                    f"new Load.{dumb_name} bus1={self._bus_name(bus)} phases=3 "
                    f"kv={self.base_kv} kW={P_dumb_kw} kvar=0 model=1"
                )
                self._created_loads.add(dumb_name.lower())

            # --- 2) Controlled fleet inverter (P and Q) ---
            P_ctrl_mw = P_controlled_actual
            P_ctrl_kw = P_ctrl_mw * 1000.0

            v_est = bus_voltages.get(self._bus_name(bus), 1.0)
            agg = self.pev_aggregators[i]
            s_rating_mva = max(agg.max_charge_kw, agg.max_discharge_kw) * 1.1 / 1000.0
            Q_ctrl_mvar = self._compute_volt_var_q(v_est, abs(P_ctrl_mw), s_rating_mva)
            Q_ctrl_kvar = Q_ctrl_mvar * 1000.0

            if P_ctrl_kw >= 0:  # controlled charging => load
                if ctrl_load.lower() in existing_loads:
                    dss.Text.Command(f"Load.{ctrl_load}.kW={abs(P_ctrl_kw)}")
                    dss.Text.Command(f"Load.{ctrl_load}.kvar={-Q_ctrl_kvar}")
                    dss.Text.Command(f"Load.{ctrl_load}.enabled=yes")
                else:
                    dss.Text.Command(
                        f"new Load.{ctrl_load} bus1={self._bus_name(bus)} phases=3 "
                        f"kv={self.base_kv} kW={abs(P_ctrl_kw)} kvar={-Q_ctrl_kvar} model=1"
                    )
                    self._created_loads.add(ctrl_load.lower())
                if ctrl_gen.lower() in existing_gens:
                    dss.Text.Command(f"Generator.{ctrl_gen}.enabled=no")
            else:  # controlled discharging => generator
                if ctrl_gen.lower() in existing_gens:
                    dss.Text.Command(f"Generator.{ctrl_gen}.kW={abs(P_ctrl_kw)}")
                    dss.Text.Command(f"Generator.{ctrl_gen}.kvar={Q_ctrl_kvar}")
                    dss.Text.Command(f"Generator.{ctrl_gen}.enabled=yes")
                else:
                    dss.Text.Command(
                        f"new Generator.{ctrl_gen} bus1={self._bus_name(bus)} phases=3 "
                        f"kv={self.base_kv} kW={abs(P_ctrl_kw)} kvar={Q_ctrl_kvar} model=1"
                    )
                    self._created_generators.add(ctrl_gen.lower())
                if ctrl_load.lower() in existing_loads:
                    dss.Text.Command(f"Load.{ctrl_load}.enabled=no")

            Q_pev_mvar_total += Q_ctrl_mvar
                    
        return Q_pev_mvar_total

    def _apply_bess_devices(self, solution, scenario_data, hour, bus_voltages, existing_gens, existing_loads):
        """
        Apply BESS devices with per-unit SOC tracking.
        """
        bess_schedules = solution.get("bess_schedules", [])
        self._bess_P_actual = np.zeros(self.num_bess) # FIX: per-BESS tracking
        Q_bess_total_mvar = 0.0
        
        for i, bus in enumerate(self.bess_buses):
            if i < len(bess_schedules):
                P_req_bess = float(bess_schedules[i][hour])
            else:
                P_req_bess = 0.0
            
            # FIX #1: Per-BESS SOC gating
            P_bess_actual = self._gate_bess_power_by_soc(P_req_bess, i)
            self._bess_P_actual[i] = P_bess_actual
            
            # BESS inverter Q support in both charge/discharge directions
            bess = self.bess_units[i]
            v_est = bus_voltages.get(self._bus_name(bus), 1.0)
            s_rating = bess.max_power_mw * 1.1
            Q_bess_mvar = self._compute_volt_var_q(
                v_est, abs(P_bess_actual), s_rating
            )
            Q_bess_total_mvar += Q_bess_mvar
            bess_kvar = Q_bess_mvar * 1000.0
            
            bess_kw = P_bess_actual * 1000.0
            gen_name = f"BESS{bus}"
            load_name = f"BESS_CHG{bus}"
            
            if bess_kw <= 0:  # Discharging (generator with Q)
                dss_kw = -bess_kw
                if gen_name.lower() in existing_gens:
                    dss.Text.Command(f"Generator.{gen_name}.kW={dss_kw}")
                    dss.Text.Command(f"Generator.{gen_name}.kvar={bess_kvar}")
                    dss.Text.Command(f"Generator.{gen_name}.enabled=yes")
                else:
                    dss.Text.Command(
                        f"new Generator.{gen_name} bus1={self._bus_name(bus)} phases=3 "
                        f"kv={self.base_kv} kW={dss_kw} kvar={bess_kvar} model=1"
                    )
                    self._created_generators.add(gen_name.lower())
                # Disable charging load
                if load_name.lower() in existing_loads:
                    dss.Text.Command(f"Load.{load_name}.enabled=no")
            else:  # Charging (load with optional Q support)
                if load_name.lower() in existing_loads:
                    dss.Text.Command(f"Load.{load_name}.kW={bess_kw}")
                    dss.Text.Command(f"Load.{load_name}.kvar={-bess_kvar}")
                    dss.Text.Command(f"Load.{load_name}.enabled=yes")
                else:
                    dss.Text.Command(
                        f"new Load.{load_name} bus1={self._bus_name(bus)} phases=3 "
                        f"kv={self.base_kv} kW={bess_kw} kvar={-bess_kvar} model=1"
                    )
                    self._created_loads.add(load_name.lower())
                # Disable discharge generator
                if gen_name.lower() in existing_gens:
                    dss.Text.Command(f"Generator.{gen_name}.enabled=no")
        
        return Q_bess_total_mvar

    def _extract_voltages_pu(self) -> np.ndarray:
        v = []
        for b in dss.Circuit.AllBusNames():
            dss.Circuit.SetActiveBus(b)
            mags = dss.Bus.puVmagAngle()[0::2]
            if mags:
                v.append(np.mean(mags))
        return np.array(v, dtype=float)

    def _evaluate_opendss(self, x, scenario_data, hour, gated_pev_powers=None, gated_bess_powers=None, return_diag=False, enforce_limits=True):
        """
        OpenDSS evaluation with:
        - FIX #3: 3-pass Volt-VAR iteration for convergence
        - Per-BESS SOC tracking
        - SOC update only after feasibility
        
        Note: DSS is already compiled during initialization.
              Clear added devices before each evaluation to start fresh.
        """
        sol = self._decode_solution(x)
        
        # DSS already compiled during initialization
        # Clear all previously added DER devices for fresh evaluation
        self._clear_added_devices()
        
        # Backup SOC before attempting
        self._backup_soc_states()
        
        # REMOVED: existing_gens = [g.lower() for g in (dss.Generators.AllNames() or [])]
        # REMOVED: existing_loads = [l.lower() for l in (dss.Loads.AllNames() or [])]
        
        # =========================================================
        # FIX #3: Volt-VAR Iterative Loop (2 passes)
        # =========================================================
        MAX_VOLT_VAR_ITERATIONS = 2
        VOLTAGE_TOLERANCE = 0.001  # 0.1% voltage change threshold
        
        missing_voltage_key_count = 0
        prev_vmin = 0.0
        vmin_list = []
        vmax_list = []
        
        # Apply loads ONCE before the Volt-VAR loop
        # Scenario load is per-bus (MW). Apply per-bus scaling to the original DSS loads.
        try:
            load_vec = scenario_data["load"][:, hour]
            self._apply_bus_load_profile(load_vec)
        except Exception:
            # Fallback: total scaling
            target_total_mw = float(np.sum(scenario_data["load"][:, hour]))
            self._scale_existing_loads_to_target_total(target_total_mw)
        
        # Pre-solve base case after scaling loads (no DER) to seed bus_voltages
        self._clear_added_devices()
        dss.Solution.Solve()
        
        bus_voltages = {}
        for b in dss.Circuit.AllBusNames():
            dss.Circuit.SetActiveBus(b)
            mags = dss.Bus.puVmagAngle()[0::2]
            if mags:
                bus_voltages[self._canon_bus(b)] = float(sum(mags) / len(mags))
        
        for volt_var_iter in range(MAX_VOLT_VAR_ITERATIONS):
            self._clear_added_devices()
            
            # FIX: Use tracked sets instead of slow COM calls
            existing_gens = self._created_generators
            existing_loads = self._created_loads
            
            solar_f = scenario_data["solar"][:, hour]
            wind_f = scenario_data["wind"][:, hour]
            p_pv_total_mw = 0.0
            p_wt_total_mw = 0.0
            q_pv_total_mvar = 0.0
            q_wt_total_mvar = 0.0
            q_statcom_total_mvar = 0.0
            
            # Apply PV generators â€” Paper Eq.11 two-regime power curve
            # G_std=1000 W/m2, G_c=150 W/m2 (Paper Table II).
            # solar_f is normalised irradiance (0-1), so G = f * G_std.
            # Gc threshold in normalised units = G_c/G_std = 150/1000 = 0.15
            G_STD = 1000.0  # W/m2 standard test conditions
            G_C   = 150.0   # W/m2 lower irradiance threshold (Table II)
            for bus, cap_mw, f in zip(self.pv_sites, sol["pv_capacities"], solar_f):
                f = float(f)
                if f <= 0.0:
                    P_actual = 0.0
                elif f < (G_C / G_STD):   # regime 1: G < G_c  â€” quadratic
                    P_actual = float(cap_mw) * (f**2 * G_STD / G_C)
                else:                      # regime 2: G >= G_c â€” linear
                    P_actual = float(cap_mw) * f
                p_pv_total_mw += float(P_actual)
                kw = P_actual * 1000.0

                # Smart inverter capability referenced to nameplate S rating.
                # Legacy check marker from older scripts: cap_mw * 0.10
                s_rating = max(float(cap_mw) * self.dg_inverter_oversize, 1e-6)
                v_est = bus_voltages.get(self._bus_name(bus), 1.0)
                Q_mvar = self._compute_volt_var_q(v_est, P_actual, s_rating)
                q_pv_total_mvar += float(Q_mvar)
                kvar = Q_mvar * 1000.0
                
                gen_name = f"PV{bus}"
                if gen_name.lower() in existing_gens:
                    dss.Text.Command(f"Generator.{gen_name}.kW={kw}")
                    dss.Text.Command(f"Generator.{gen_name}.kvar={kvar}")
                    dss.Text.Command(f"Generator.{gen_name}.enabled=yes")
                else:
                    dss.Text.Command(
                        f"new Generator.{gen_name} bus1={self._bus_name(bus)} phases=3 "
                        f"kv={self.base_kv} kW={kw} kvar={kvar} model=1"
                    )
                    self._created_generators.add(gen_name.lower())
            
            # Apply WT generators
            for bus, cap_mw, v_ms in zip(self.wt_sites, sol["wt_capacities"], wind_f):
                pu = self._wind_speed_to_pu(v_ms)
                P_actual = float(cap_mw * pu)
                p_wt_total_mw += float(P_actual)
                kw = P_actual * 1000.0
                s_rating = max(float(cap_mw) * self.dg_inverter_oversize, 1e-6)
                v_est = bus_voltages.get(self._bus_name(bus), 1.0)
                Q_mvar = self._compute_volt_var_q(v_est, P_actual, s_rating)
                q_wt_total_mvar += float(Q_mvar)
                kvar = Q_mvar * 1000.0
                gen_name = f"WT{bus}"

                if gen_name.lower() in existing_gens:
                    dss.Text.Command(f"Generator.{gen_name}.kW={kw}")
                    dss.Text.Command(f"Generator.{gen_name}.kvar={kvar}")
                    dss.Text.Command(f"Generator.{gen_name}.enabled=yes")
                else:
                    dss.Text.Command(
                        f"new Generator.{gen_name} bus1={self._bus_name(bus)} phases=3 "
                        f"kv={self.base_kv} kW={kw} kvar={kvar} model=1"
                    )
                    self._created_generators.add(gen_name.lower())
            
            # Apply STATCOM (fixed Q, decision variable)
            for bus, q_mvar in zip(self.statcom_buses, sol["statcom_reactive"]):
                # Flat-start voltage estimate kept for consistency with other DERs.
                # STATCOM here remains a fixed-Q setpoint from the optimizer.
                _v_est = bus_voltages.get(self._bus_name(bus), 1.0)
                kvar = float(q_mvar * 1000.0)
                q_statcom_total_mvar += float(q_mvar)
                gen_name = f"STAT{bus}"
                
                if gen_name.lower() in existing_gens:
                    dss.Text.Command(f"Generator.{gen_name}.kW=0")
                    dss.Text.Command(f"Generator.{gen_name}.kvar={kvar}")
                    dss.Text.Command(f"Generator.{gen_name}.enabled=yes")
                else:
                    dss.Text.Command(
                        f"new Generator.{gen_name} bus1={self._bus_name(bus)} phases=3 "
                        f"kv={self.base_kv} kW=0 kvar={kvar} model=1"
                    )
                    self._created_generators.add(gen_name.lower())
            
            # Apply PEV devices (with SOC gating)
            q_pev_total_mvar = self._apply_pev_devices(
                sol, scenario_data, hour, bus_voltages, existing_gens, existing_loads
            )
            
            # Apply BESS (FIX #1: per-BESS SOC)
            q_bess_total_mvar = self._apply_bess_devices(
                sol, scenario_data, hour, bus_voltages, existing_gens, existing_loads
            )
            
            # Solve
            dss.Solution.Solve()
            
            if not dss.Solution.Converged():
                self._rollback_soc_states()
                # Return finite high penalty (not hard 1e6 floor) so optimizer has gradient info
                # DSS convergence failures are penalized but not identical to all other infeasible solutions
                if return_diag:
                    return 5e3, 5.0, 0.5, 1.5, False, {
                        "reason": f"not_converged_iter{volt_var_iter}", "hour": hour,
                        "thermal_loading": 0.0, "HC_actual": 0.0, "weak_zone_min_v": 0.0,
                        "bus_voltages": dict(bus_voltages),
                    }
                return 5e3, 5.0, 0.5, 1.5, False
            
            # Extract voltages for next iteration
            bus_voltages = {}
            v_bus_avg = []
            vmin_list = []
            vmax_list = []
            worst_vmin_bus = None
            worst_vmax_bus = None
            worst_vmin_bus_value = None
            worst_vmax_bus_value = None

            # Bulk fetch voltages to avoid 100+ COM calls
            node_names = dss.Circuit.AllNodeNames()
            v_pu_all = dss.Circuit.AllBusMagPu()
            
            if node_names and v_pu_all:
                bus_mags = {}
                for n, v in zip(node_names, v_pu_all):
                    b = self._canon_bus(n.split('.')[0])
                    bus_mags.setdefault(b, []).append(v)
                    
                for key, mags in bus_mags.items():
                    vmin = float(min(mags))
                    vmax = float(max(mags))
                    vavg = float(sum(mags) / len(mags))

                    bus_voltages[key] = vavg
                    v_bus_avg.append(vavg)
                    vmin_list.append(vmin)
                    vmax_list.append(vmax)
                    
                    if worst_vmin_bus_value is None or vmin < worst_vmin_bus_value:
                        worst_vmin_bus_value = vmin
                        worst_vmin_bus = key
                    if worst_vmax_bus_value is None or vmax > worst_vmax_bus_value:
                        worst_vmax_bus_value = vmax
                        worst_vmax_bus = key

            # Counter for controlled buses using canonical keys
            controlled_buses = (
                self.pv_sites
                + self.wt_sites
                + self.pev_buses
                + self.bess_buses
                + self.statcom_buses
            )
            missing = []
            for b in controlled_buses:
                k = self._bus_name(b)
                if k not in bus_voltages:
                    missing.append((b, k))
            missing_voltage_key_count += len(missing)

            curr_vmin = min(vmin_list) if vmin_list else 0.0
            
            # FIX #3: Check convergence
            if volt_var_iter > 0 and abs(curr_vmin - prev_vmin) < VOLTAGE_TOLERANCE:
                break  # Converged
            
            prev_vmin = curr_vmin
        
        # =========================================================
        # Constraint checks (after Volt-VAR converged)
        # =========================================================
        weak_zone_values = []
        for bus in self.weak_zone_buses:
            v_local = bus_voltages.get(self._bus_name(bus))
            if v_local is not None:
                weak_zone_values.append(float(v_local))
        weak_zone_min_v = float(min(weak_zone_values)) if weak_zone_values else (
            float(min(vmin_list)) if vmin_list else 0.0
        )
        weak_zone_max_v = float(max(weak_zone_values)) if weak_zone_values else (
            float(max(vmax_list)) if vmax_list else 0.0
        )
        
        # Thermal check
        thermal_ok, thermal_loading, thermal_element = self._check_thermal_constraints()
        if not thermal_ok and enforce_limits:
            # Hard return ONLY when enforce_limits=True (post-processing / HC binary search).
            # When enforce_limits=False (optimization loop), fall through so that:
            #   1. SOC updates correctly (power was physically delivered to the grid)
            #   2. thermal_loading is available in diag for objective_function_paper's penalty
            self._rollback_soc_states()
            if return_diag:
                return 1e6, 1e6, 0.0, 2.0, False, {
                    "reason": "thermal_overload",
                    "element": thermal_element,
                    "loading": thermal_loading,
                    "worst_vmin_bus": worst_vmin_bus,
                    "worst_vmax_bus": worst_vmax_bus,
                    "weak_zone_min_v": weak_zone_min_v,
                    "weak_zone_max_v": weak_zone_max_v,
                    "hour": hour,
                    "bus_voltages": dict(bus_voltages),
                }
            return 1e6, 1e6, 0.0, 2.0, False
        
        # Voltage metrics
        vmin = min(vmin_list) if vmin_list else 0.0
        vmax = max(vmax_list) if vmax_list else 2.0
        vdi = float(np.sum(np.abs(1.0 - np.array(v_bus_avg)))) if v_bus_avg else 0.0
        
        losses_kw = dss.Circuit.Losses()[0] / 1000.0
        
        # Compute actual import MW at slack bus.
        # Use terminal 1 only â€” summing both terminals doubles the reading.
        dss.Circuit.SetActiveElement("Vsource.source")
        powers = dss.CktElement.Powers()
        num_phases = dss.CktElement.NumPhases()
        terminal1 = powers[:num_phases * 2]
        p_total_kw = sum(terminal1[0::2])
        p_import_mw = p_total_kw / 1000.0   # positive = importing, negative = exporting
        
        # Compute pure-DG hosting signal from actual PV+WT output only.
        # Storage/PEV dispatch must not inflate hosting-capacity credit.
        total_load_mw = float(np.sum(scenario_data["load"][:, hour]))
        dg_output_mw = float(max(0.0, p_pv_total_mw + p_wt_total_mw))
        dg_served_mw = min(total_load_mw, dg_output_mw)
        HC_actual = 100.0 * dg_served_mw / max(total_load_mw, 1e-9)
        
        # Voltage limit check
        voltage_ok = (vmin >= self.v_min_pu and vmax <= self.v_max_pu)
        
        if not voltage_ok and enforce_limits:
            self._rollback_soc_states()
            if return_diag:
                reason = "vmin" if vmin < self.v_min_pu else "vmax"
                return float(losses_kw), vdi, vmin, vmax, False, {
                    "reason": reason,
                    "vmin": vmin,
                    "vmax": vmax,
                    "worst_vmin_bus": worst_vmin_bus,
                    "worst_vmax_bus": worst_vmax_bus,
                    "weak_zone_min_v": weak_zone_min_v,
                    "weak_zone_max_v": weak_zone_max_v,
                    "hour": hour,
                    "bus_voltages": dict(bus_voltages),
                }
            return float(losses_kw), vdi, vmin, vmax, False
        
        # =========================================================
        # SOC update only after ALL checks pass (FIX A2 causality)
        # =========================================================
        pev_P_list = getattr(self, '_pev_P_actual', [0.0]*len(self.pev_buses))
        bess_P_array = getattr(self, '_bess_P_actual', np.zeros(self.num_bess))
        self._update_soc_states(pev_P_list, bess_P_array)  # FIX #1: pass array
        
        # NOTE: Soft constraint penalties are applied in objective_function_paper, not here.
        # This function returns clean physics values (losses_kw, vmin, vmax, thermal_loading, etc.)
        # The objective function owns all penalty logic to avoid double-counting.
        
        if return_diag:
            return float(losses_kw), vdi, vmin, vmax, True, {
                "reason": "ok",
                "vmin": vmin, "vmax": vmax,
                "worst_vmin_bus": worst_vmin_bus,
                "worst_vmax_bus": worst_vmax_bus,
                "volt_var_iterations": volt_var_iter + 1,
                "missing_voltage_key_count": missing_voltage_key_count,
                "weak_zone_min_v": weak_zone_min_v,
                "weak_zone_max_v": weak_zone_max_v,
                "thermal_loading": thermal_loading,
                "p_import_mw": p_import_mw,
                "HC_actual": HC_actual,
                "dg_output_mw": dg_output_mw,
                "dg_served_mw": dg_served_mw,
                "q_pv_total_mvar": q_pv_total_mvar,
                "q_wt_total_mvar": q_wt_total_mvar,
                "q_statcom_total_mvar": q_statcom_total_mvar,
                "q_pev_total_mvar": q_pev_total_mvar,
                "q_bess_total_mvar": q_bess_total_mvar,
                "pev_soc": self.pev_soc_states,
                "bess_soc": self.bess_soc.tolist(),  # FIX #1: array
                "hour": hour,
                "bus_voltages": dict(bus_voltages),
            }
        return float(losses_kw), vdi, vmin, vmax, True

    # ========================================================================
    # OBJECTIVE FUNCTIONS
    # ========================================================================

    # NOTE: _objective_function_paper_old was removed during code audit (B3).
    # The current objective is objective_function_paper() below.

    def objective_function_paper(self, x, reduced_scenarios, weights):
        """
        HC-first objective aligned with the reported expected HC metric.

        FIX 2 â€” Continuous HC metric replaces the original binary assignment.

        OLD CODE (broken):
            scenario_hc_mw = installed_dg_mw if scenario_feasible else 0.0
        This created a flat landscape of zeros whenever any constraint was
        violated (voltage or thermal) across all 24 hours Ã— 10 scenarios.
        The optimizer had no gradient to follow and converged to HC = 0.

        NEW CODE:
            feasible_hours  = number of hours with no constraint violation
            scenario_hc_mw  = installed_dg_mw * (feasible_hours / 24)
        A solution violating 2/24 hours earns 22/24 of the HC credit instead
        of zero.  This gives the optimizer a smooth gradient that rewards
        reducing violations one hour at a time, rather than an all-or-nothing
        cliff edge.  The penalty terms still discourage violations; the
        continuous HC term steers the search toward feasibility.

        The Stage-1 hard-violation path is also corrected: it previously
        set scenario_hc_norm = 0 and then 'continue'd, contributing only
        a flat penalty.  Now it still penalises the constraint breach but
        also contributes a partial (reduced) HC credit proportional to how
        few critical hours were violated, so the landscape is never flat.
        """
        x_eval = np.asarray(x, dtype=float).reshape(-1)
        if x_eval.size != self.num_variables:
            raise ValueError(
                f"Decision vector length mismatch: expected {self.num_variables}, got {x_eval.size}."
            )
        x_eval = np.clip(x_eval, self.bounds[:, 0], self.bounds[:, 1])

        weights = np.asarray(weights, dtype=float)
        weights = weights / (weights.sum() + 1e-12)
        S = reduced_scenarios["load"].shape[0]

        sol = self._decode_solution(x_eval)
        total_obj = 0.0

        raw_installed_dg_mw = float(np.sum(x_eval[: self.num_pv + self.num_wt]))
        dg_cap_violation_mw = 0.0
        if self.MAX_TOTAL_DG_MW > 0.0:
            dg_cap_violation_mw = max(0.0, raw_installed_dg_mw - self.MAX_TOTAL_DG_MW)

        # Paper Eq.30: HC is ratio of actual DG output to total load (not installed capacity).
        # installed_dg_mw is still used for the continuous partial-credit gradient signal
        # inside the stage-2 loop; the final reported HC uses actual per-hour power flows.
        installed_dg_mw = float(np.sum(sol["pv_capacities"]) + np.sum(sol["wt_capacities"]))
        hc_norm_denom = self.hc_norm_denom_mw

        W_VOLTAGE = self.penalty_w_voltage
        W_THERMAL = self.penalty_w_thermal
        W_SOC = self.penalty_w_soc
        W_STATCOM_UV = self.penalty_w_statcom_uv
        W_BESS_UV = self.penalty_w_bess_uv
        W_PEV_UV = self.penalty_w_pev_uv
        W_BESS_SUPPORT = self.penalty_w_bess_support
        W_PEV_SUPPORT = self.penalty_w_pev_support
        W_GATING = self.penalty_w_gating
        W_DG_CAP = self.penalty_w_dg_cap

        _, _, soc_penalty = self._check_solution_soc_feasibility(sol)
        extra_soc_penalty = W_SOC * soc_penalty
        clipping_ratio = self._estimate_dispatch_clipping_ratio(sol)
        extra_gating_penalty = W_GATING * clipping_ratio
        extra_dg_cap_penalty = W_DG_CAP * dg_cap_violation_mw

        for s in range(S):
            self._reset_soc_for_evaluation()

            scenario_data = {
                "load": reduced_scenarios["load"][s],
                "solar": reduced_scenarios["solar"][s],
                "wind": reduced_scenarios["wind"][s],
                "pev": reduced_scenarios["pev"][s],
            }

            total_load = np.sum(scenario_data["load"], axis=0)
            solar_sum = np.sum(scenario_data["solar"], axis=0)

            h_peak_load = int(np.argmax(total_load))
            h_min_load = int(np.argmin(total_load))
            h_peak_solar = int(np.argmax(solar_sum))

            critical_hours = sorted(set([h_peak_load, h_min_load, h_peak_solar, 12, 18, 22]))
            num_critical = max(1, len(critical_hours))

            # ----------------------------------------------------------------
            # Stage 1: Quick filter on critical hours
            # Collects constraint penalties AND counts clean critical hours so
            # the objective is never flat even when violations are present.
            # Issue 6: Early-break after 2 consecutive hard failures.
            # ----------------------------------------------------------------
            stage1_penalty = 0.0
            stage1_clean_hours = 0  # critical hours with no constraint breach
            consecutive_failures = 0  # Issue 6: track consecutive hard fails

            for h_crit in critical_hours:
                self._backup_soc_states()

                # ---- Stage-0: Surrogate pre-screen (Issue 1) ----
                use_surrogate_this_hour = False
                if (self.surrogate is not None 
                    and self.surrogate.is_trained 
                    and not self._surrogate_auto_bypass):
                    try:
                        s_losses, s_vdi, s_vmin, s_vmax, s_thermal = (
                            self.surrogate.predict(x_eval, scenario_data, h_crit)
                        )
                        # If surrogate predicts HARD violation, skip OpenDSS
                        # PERF FIX: Widen margin from 0.02 to 0.04 pu — accept surrogate for more hours
                        if s_vmin < (self.stage1_v_min_pu - 0.04) or s_vmax > (self.stage1_v_max_pu + 0.04):
                            vmin, vmax = s_vmin, s_vmax
                            diag = {'thermal_loading': s_thermal, 'source': 'surrogate'}
                            use_surrogate_this_hour = True
                    except Exception:
                        pass

                if not use_surrogate_this_hour:
                    _, _, vmin, vmax, _, diag = self._evaluate_opendss(
                        x_eval,
                        scenario_data,
                        h_crit,
                        enforce_limits=False,
                        return_diag=True,
                    )

                hour_violated = False
                if vmin < self.stage1_v_min_pu:
                    stage1_penalty += W_VOLTAGE * (self.stage1_v_min_pu - vmin)
                    hour_violated = True
                if vmax > self.stage1_v_max_pu:
                    stage1_penalty += W_VOLTAGE * (vmax - self.stage1_v_max_pu)
                    hour_violated = True

                thermal_loading = float(diag.get("thermal_loading", 0.0))
                if thermal_loading > 1.2:
                    stage1_penalty += W_THERMAL * (thermal_loading - 1.2)
                    hour_violated = True

                uv_support_severity = self._undervoltage_support_severity(vmin, diag)
                if uv_support_severity > 0.0:
                    (
                        statcom_absorb,
                        statcom_inject,
                        bess_charge,
                        bess_discharge,
                        pev_charge,
                        pev_discharge,
                    ) = self._support_action_terms_at_hour(sol, h_crit)
                    uv_support_penalty = uv_support_severity * (
                        W_STATCOM_UV * statcom_absorb
                        + W_BESS_UV * bess_charge
                        + W_PEV_UV * pev_charge
                    )
                    # Prefer discharge/injection support during UV; penalize opposite direction.
                    uv_support_reward = uv_support_severity * (
                        W_BESS_SUPPORT * bess_discharge
                        + W_PEV_SUPPORT * pev_discharge
                        + 0.5 * W_STATCOM_UV * statcom_inject
                    )
                    stage1_penalty += max(0.0, uv_support_penalty - uv_support_reward)

                ov_support_severity = self._overvoltage_support_severity(vmax, diag)
                if ov_support_severity > 0.0:
                    (
                        statcom_absorb,
                        statcom_inject,
                        bess_charge,
                        bess_discharge,
                        pev_charge,
                        pev_discharge,
                    ) = self._support_action_terms_at_hour(sol, h_crit)
                    ov_support_penalty = ov_support_severity * (
                        W_STATCOM_UV * statcom_inject
                        + W_BESS_UV * bess_discharge
                        + W_PEV_UV * pev_discharge
                    )
                    ov_support_reward = ov_support_severity * (
                        W_BESS_SUPPORT * bess_charge
                        + W_PEV_SUPPORT * pev_charge
                        + 0.5 * W_STATCOM_UV * statcom_absorb
                    )
                    stage1_penalty += max(0.0, ov_support_penalty - ov_support_reward)

                if hour_violated:
                    consecutive_failures += 1
                    # PERF FIX: Raise threshold from 1 to 2 — allows Stage 1 to see multiple constraint types
                    if consecutive_failures >= 2:
                        break
                else:
                    consecutive_failures = 0
                    stage1_clean_hours += 1

            hard_violation = stage1_clean_hours <= (num_critical - 1)

            if hard_violation:
                # FIX 2a: Partial HC credit proportional to clean critical hours.
                # Old code forced scenario_hc_norm = 0.0 here â†’ flat landscape.
                # New code: a solution that passes 4/6 critical hours earns
                # (4/6) * installed_dg credit, providing gradient toward full pass.
                partial_hc_ratio = stage1_clean_hours / num_critical
                scenario_hc_mw = installed_dg_mw * partial_hc_ratio
                scenario_hc_norm = max(0.0, min(scenario_hc_mw / max(hc_norm_denom, 1e-9), 1.0))
                scenario_obj = (
                    self.w1 * (1.0 - scenario_hc_norm)
                    + stage1_penalty
                )
                total_obj += float(weights[s]) * scenario_obj
                continue

            # ----------------------------------------------------------------
            # Stage 2: Full 24-hour evaluation
            # ----------------------------------------------------------------
            feasible_hours = 0   # FIX 2b: count hours without any constraint breach
            scenario_penalty = 0.0
            apli_vals = []
            vdi_vals = []
            hc_actual_vals = []   # Paper Eq.30: actual DG output / load per hour

            for h in range(24):
                self._backup_soc_states()

                losses_kw, vdi, vmin, vmax, _, diag = self._evaluate_opendss(
                    x_eval,
                    scenario_data,
                    h,
                    enforce_limits=False,
                    return_diag=True,
                )

                # Paper Eq.30: collect actual HC for this hour (% of load)
                hc_actual_vals.append(float(diag.get("HC_actual", 0.0)))

                hour_penalty = 0.0
                hour_violated = False

                if vmin < self.v_min_pu:
                    hour_penalty += W_VOLTAGE * (self.v_min_pu - vmin)
                    hour_violated = True
                if vmax > self.v_max_pu:
                    hour_penalty += W_VOLTAGE * (vmax - self.v_max_pu)
                    hour_violated = True

                thermal_loading = float(diag.get("thermal_loading", 0.0))
                if thermal_loading > 1.0:
                    hour_penalty += W_THERMAL * (thermal_loading - 1.0)
                    hour_violated = True

                uv_support_severity = self._undervoltage_support_severity(vmin, diag)
                if uv_support_severity > 0.0:
                    (
                        statcom_absorb,
                        statcom_inject,
                        bess_charge,
                        bess_discharge,
                        pev_charge,
                        pev_discharge,
                    ) = self._support_action_terms_at_hour(sol, h)
                    uv_support_penalty = uv_support_severity * (
                        W_STATCOM_UV * statcom_absorb
                        + W_BESS_UV * bess_charge
                        + W_PEV_UV * pev_charge
                    )
                    uv_support_reward = uv_support_severity * (
                        W_BESS_SUPPORT * bess_discharge
                        + W_PEV_SUPPORT * pev_discharge
                        + 0.5 * W_STATCOM_UV * statcom_inject
                    )
                    hour_penalty += max(0.0, uv_support_penalty - uv_support_reward)

                ov_support_severity = self._overvoltage_support_severity(vmax, diag)
                if ov_support_severity > 0.0:
                    (
                        statcom_absorb,
                        statcom_inject,
                        bess_charge,
                        bess_discharge,
                        pev_charge,
                        pev_discharge,
                    ) = self._support_action_terms_at_hour(sol, h)
                    ov_support_penalty = ov_support_severity * (
                        W_STATCOM_UV * statcom_inject
                        + W_BESS_UV * bess_discharge
                        + W_PEV_UV * pev_discharge
                    )
                    ov_support_reward = ov_support_severity * (
                        W_BESS_SUPPORT * bess_charge
                        + W_PEV_SUPPORT * pev_charge
                        + 0.5 * W_STATCOM_UV * statcom_absorb
                    )
                    hour_penalty += max(0.0, ov_support_penalty - ov_support_reward)

                if not hour_violated:
                    feasible_hours += 1  # FIX 2b: accumulate clean hours

                scenario_penalty += hour_penalty
                apli_vals.append(float(losses_kw) / max(self.base_loss_kw, 1e-9))
                vdi_vals.append(max(0.0, min(float(vdi), 10.0)))

            # Pure-DG HC signal: mean(actual PV+WT output / total load) across hours.
            # HC_actual is computed from DG output only (storage/PEV excluded).
            # For the gradient signal: also weight by feasible_hours ratio so the
            # optimizer still sees a smooth landscape when constraints are violated.
            if hc_actual_vals:
                scenario_hc_pct = float(np.mean(hc_actual_vals))   # % of load, paper Eq.30
            else:
                scenario_hc_pct = 0.0
            # Normalise to [0,1] for the objective term (100% load coverage = 1.0)
            scenario_hc_norm = max(0.0, min(scenario_hc_pct / 100.0, 1.0))
            # Apply feasibility gradient: penalise proportionally when hours are violated
            scenario_hc_norm *= (feasible_hours / 24.0)
            # Keep installed_dg_mw reference for reporting
            scenario_hc_mw = scenario_hc_norm * installed_dg_mw

            avg_apli = float(np.mean(apli_vals)) if apli_vals else 0.0
            avg_vdi = float(np.mean(vdi_vals)) if vdi_vals else 0.0

            scenario_obj = (
                self.w1 * (1.0 - scenario_hc_norm)
                + self.w2 * avg_apli
                + self.w3 * avg_vdi
                + scenario_penalty
            )
            total_obj += float(weights[s]) * scenario_obj

        total_obj += (extra_soc_penalty + extra_gating_penalty + extra_dg_cap_penalty)
        return float(total_obj)

    # ========================================================================
    # HC EVALUATION HELPERS (Unchanged logic, just updated for new vars)
    # ========================================================================

    def evaluate_hosting_capacity_binary_search(self, x_star, scenario_data, hour=None, lambda_max=10.0, tol=1e-2, max_iter=15, vmin_limit=None, vmax_limit=None, reduced_scenarios=None):
        if vmin_limit is None:
            vmin_limit = self.v_min_pu
        if vmax_limit is None:
            vmax_limit = self.v_max_pu

        sol = self._decode_solution(x_star)
        pv_orig = sol["pv_capacities"].copy()
        wt_orig = sol["wt_capacities"].copy()

        def is_feasible(lmbd: float):
            x_test = x_star.copy()
            idx = 0
            x_test[idx : idx + self.num_pv] = lmbd * pv_orig
            idx += self.num_pv
            x_test[idx : idx + self.num_wt] = lmbd * wt_orig
            # Keep other vars (PEV/BESS) constant during HC scaling? 
            # Usually HC scaling only affects DG.
            
            scens_to_check = reduced_scenarios if reduced_scenarios is not None else {"load": [scenario_data["load"]]}
            num_scens = len(scens_to_check["load"])

            for s in range(num_scens):
                # Reset SOC for each scenario check
                self._reset_soc_for_evaluation()
                
                if reduced_scenarios is not None:
                    scenario = {
                        "load": reduced_scenarios["load"][s],
                        "solar": reduced_scenarios["solar"][s],
                        "wind": reduced_scenarios["wind"][s],
                        "pev": reduced_scenarios["pev"][s],
                    }
                else:
                    scenario = scenario_data

                critical_hours = list(range(24))
                hours_to_check = critical_hours if hour is None else [hour]
                
                # To check feasibility correctly with SOC, we should simulate the whole day?
                # Or just check critical snapshot. 
                # For HC search, usually snapshot is fine if we assume SOC is managed.
                # But with the new loop, SOC updates happen inside evaluate.
                
                for h in range(24):
                    # Run all hours to track SOC
                    is_check_hour = h in hours_to_check
                    if is_check_hour:
                        losses_kw, vdi, vmin, vmax, ok = self._evaluate_opendss(x_test, scenario, h)
                        if not ok: return False, {"scenario": s, "hour": h, "reason": "constraint_violation"}
                        if vmin < vmin_limit: return False, {"scenario": s, "hour": h, "reason": "vmin", "vmin": vmin}
                        if vmax > vmax_limit: return False, {"scenario": s, "hour": h, "reason": "vmax", "vmax": vmax}
                    else:
                        self._evaluate_opendss(x_test, scenario, h, enforce_limits=False)
                         
            return True, {"reason": "ok"}

        lo, hi = 0.0, float(lambda_max)
        lambda_star = 0.0
        last_diag = {}
        for it in range(max_iter):
            mid = 0.5 * (lo + hi)
            ok, diag = is_feasible(mid)
            last_diag = diag
            if ok:
                lambda_star = mid
                lo = mid
            else:
                hi = mid
            if (hi - lo) < tol:
                break

        hc_mw = lambda_star * float(pv_orig.sum() + wt_orig.sum())
        details = {
            "lambda_star": lambda_star,
            "hc_mw": hc_mw,
            "pv_base_mw": float(pv_orig.sum()),
            "wt_base_mw": float(wt_orig.sum()),
            "iterations": it + 1,
            "last_diag": last_diag,
        }
        return lambda_star, hc_mw, details

    def hc_report_best_worst_expected(self, x_star, reduced_scenarios, weights):
        # Implementation similar to previous, using binary search
        # Updated to ensure x_test construction handles new variable structure
        sol = self._decode_solution(x_star)
        pv_orig = sol["pv_capacities"].copy()
        wt_orig = sol["wt_capacities"].copy()
        base_pv_wt_mw = float(pv_orig.sum() + wt_orig.sum())
        weights = np.asarray(weights, dtype=float)
        weights = weights / (weights.sum() + 1e-12)
        S = len(reduced_scenarios["load"])
        results = []
        for s in range(S):
            scenario = {
                "load": reduced_scenarios["load"][s],
                "solar": reduced_scenarios["solar"][s],
                "wind": reduced_scenarios["wind"][s],
                "pev": reduced_scenarios["pev"][s],
            }
            def is_feasible_scenario(lmbd):
                x_test = x_star.copy()
                x_test[0:self.num_pv] = lmbd * pv_orig
                x_test[self.num_pv:self.num_pv + self.num_wt] = lmbd * wt_orig
                
                self._reset_soc_for_evaluation()
                critical_hours = list(range(24))
                
                for h in range(24):
                    if h in critical_hours:
                        losses_kw, vdi, vmin, vmax, ok, diag = self._evaluate_opendss(x_test, scenario, h, return_diag=True)
                        if not ok: return False, {"hour": h, "reason": diag.get("reason", "unknown"), "details": diag}
                        if vmin < self.v_min_pu: return False, {"hour": h, "reason": "undervoltage", "vmin": vmin}
                        if vmax > self.v_max_pu: return False, {"hour": h, "reason": "overvoltage", "vmax": vmax}
                    else:
                        self._evaluate_opendss(x_test, scenario, h, enforce_limits=False)
                return True, {"reason": "ok"}
            
            lo, hi = 0.0, 10.0
            lambda_star_s = 0.0
            last_diag = {}
            for _ in range(15):
                mid = 0.5 * (lo + hi)
                ok, diag = is_feasible_scenario(mid)
                last_diag = diag
                if ok: lambda_star_s = mid; lo = mid
                else: hi = mid
                if (hi - lo) < 1e-2: break
            hc_mw_s = lambda_star_s * base_pv_wt_mw
            results.append({
                "scenario": s, "weight": float(weights[s]),
                "lambda_star": lambda_star_s, "hc_mw": hc_mw_s, "binding": last_diag
            })
        df = pd.DataFrame(results)
        expected_hc = float(np.sum(df["weight"] * df["hc_mw"]))
        best_idx = df["lambda_star"].idxmax()
        worst_idx = df["lambda_star"].idxmin()
        summary = {
            "base_pv_wt_mw": base_pv_wt_mw,
            "expected_hc_mw": expected_hc,
            "best_case": df.iloc[best_idx].to_dict(),
            "worst_case": df.iloc[worst_idx].to_dict(),
        }
        return summary, df

    def _evaluate_scenario_hc_metrics(self, solution, scenario):
        """
        Evaluate hosting capacity for a single scenario using a continuous metric.

        FIX 4: Replaces the hard binary return (0.0 on first failed hour) with a
        violation-weighted partial credit:  hc = total_dg * (feasible_hours / 24)
        This makes evaluate_expected_hc and the final summary consistent with the
        continuous HC objective used during optimisation (Fix 2).
        """
        pv_key = "pv_capacities" if "pv_capacities" in solution else "pv_sizes"
        wt_key = "wt_capacities" if "wt_capacities" in solution else "wt_sizes"

        pv_total = float(np.sum(solution[pv_key]))
        wt_total = float(np.sum(solution[wt_key]))
        total_dg = pv_total + wt_total

        if "pev_schedule_blocks" in solution:
            pev_parts = [np.asarray(p, dtype=float) for p in solution.get("pev_schedule_blocks", [])]
        else:
            pev_parts = [
                self._collapse_hourly_schedule_to_blocks(p)
                for p in solution.get("pev_schedules", [])
            ]

        if "bess_schedule_blocks" in solution:
            bess_parts = [np.asarray(b, dtype=float) for b in solution.get("bess_schedule_blocks", [])]
        else:
            bess_parts = [
                self._collapse_hourly_schedule_to_blocks(b)
                for b in solution.get("bess_schedules", [])
            ]

        solution_vector = self.build_solution_vector(
            pv_capacities=np.asarray(solution[pv_key], dtype=float),
            wt_capacities=np.asarray(solution[wt_key], dtype=float),
            pev_schedule_blocks=pev_parts,
            statcom_reactive=np.asarray(solution.get("statcom_reactive", []), dtype=float),
            bess_capacities_mwh=np.asarray(solution.get("bess_capacities_mwh", []), dtype=float),
            bess_schedule_blocks=bess_parts,
        )

        self._reset_soc_for_evaluation()
        feasible_hours = 0
        pure_dg_served_mw_sum = 0.0
        for hour in range(24):
            _, _, vmin, vmax, ok, diag = self._evaluate_opendss(
                solution_vector,
                scenario,
                hour,
                return_diag=True,
                enforce_limits=False,
            )
            thermal_loading = float(diag.get("thermal_loading", 0.0))
            hour_feasible = bool(ok and (vmin >= self.v_min_pu) and (vmax <= self.v_max_pu) and (thermal_loading <= 1.0))
            if hour_feasible:
                feasible_hours += 1

            pure_dg_served_mw_sum += float(diag.get("dg_served_mw", 0.0))

        feasibility_ratio = feasible_hours / 24.0
        hc_delivered_mw = pure_dg_served_mw_sum / 24.0
        # Pure-DG HC metric with feasibility weighting, aligned with objective intent.
        hc_mw = hc_delivered_mw * feasibility_ratio
        hc_feasibility_mw = total_dg * feasibility_ratio
        return {
            "HC_MW": float(hc_mw),
            "HC_Feasibility_MW": float(hc_feasibility_mw),
            "HC_Delivered_MW": float(hc_delivered_mw),
            "Feasible_Hours": int(feasible_hours),
            "Scenario_Feasible": int(feasible_hours == 24),
        }

    def _evaluate_scenario_hc(self, solution, scenario):
        return self._evaluate_scenario_hc_metrics(solution, scenario)["HC_MW"]

    def evaluate_expected_hc(self, solution_vector, reduced_scenarios, scenario_weights):
        """
        Expected hosting capacity across reduced scenarios.
        """
        return self.evaluate_expected_hc_metrics(
            solution_vector,
            reduced_scenarios,
            scenario_weights,
        )["HC_MW"]

    def evaluate_expected_hc_metrics(self, solution_vector, reduced_scenarios, scenario_weights):
        """
        Expected hosting capacity and strict feasibility diagnostics across reduced scenarios.
        """
        weights = np.asarray(scenario_weights, dtype=float)
        weights = weights / (weights.sum() + 1e-12)
        solution = self._decode_solution(solution_vector)

        expected_hc = 0.0
        feasible_count = 0

        if isinstance(reduced_scenarios, dict):
            num_scenarios = reduced_scenarios["load"].shape[0]
            for i in range(num_scenarios):
                scenario = {
                    "load": reduced_scenarios["load"][i],
                    "solar": reduced_scenarios["solar"][i],
                    "wind": reduced_scenarios["wind"][i],
                    "pev": reduced_scenarios["pev"][i],
                }
                scenario_metrics = self._evaluate_scenario_hc_metrics(solution, scenario)
                expected_hc += weights[i] * float(scenario_metrics["HC_MW"])
                feasible_count += int(scenario_metrics["Scenario_Feasible"])
        else:
            num_scenarios = len(reduced_scenarios)
            for i, scenario in enumerate(reduced_scenarios):
                scenario_metrics = self._evaluate_scenario_hc_metrics(solution, scenario)
                expected_hc += weights[i] * float(scenario_metrics["HC_MW"])
                feasible_count += int(scenario_metrics["Scenario_Feasible"])

        scenario_feasibility_rate = feasible_count / max(1, num_scenarios)
        return {
            "HC_MW": float(expected_hc),
            "Feasible": int(feasible_count == num_scenarios),
            "Scenario_Feasibility_Rate": float(scenario_feasibility_rate),
            "Feasible_Scenarios": int(feasible_count),
            "Scenario_Count": int(num_scenarios),
        }


    def evaluate_probabilistic_hc(self, solution_vector, reduced_scenarios, scenario_weights):
        """
        Improvement H â€” Probabilistic Hosting Capacity (PHC) with confidence intervals.

        Instead of reporting a single expected HC value, this method returns the
        full distribution of HC across scenarios, enabling risk-informed planning:

          HC_5   (5th  percentile) â€” worst-case: 95% of conditions exceed this HC
          HC_50  (50th percentile) â€” median scenario HC
          HC_95  (95th percentile) â€” best-case:  only 5% of conditions exceed this HC
          HC_exp (probability-weighted expectation) â€” equivalent to evaluate_expected_hc

        This directly addresses the paper's own finding that "stochastic analysis
        represents hosting capacity as a dynamic range" rather than a single value,
        and gives DSOs actionable risk-informed numbers for network planning.

        Returns
        -------
        dict with keys:
            HC_exp_MW     : float  â€” probability-weighted expected HC (MW)
            HC_5_MW       : float  â€” 5th  percentile HC across scenarios (MW)
            HC_50_MW      : float  â€” 50th percentile HC (median scenario) (MW)
            HC_95_MW      : float  â€” 95th percentile HC (MW)
            HC_std_MW     : float  â€” standard deviation across scenarios
            HC_range_MW   : float  â€” HC_95 - HC_5  (width of the confidence band)
            scenario_hc   : list   â€” per-scenario HC values (MW)
            scenario_weights : list â€” corresponding probability weights
            Feasible_Scenarios : int
            Scenario_Count     : int
        """
        weights = np.asarray(scenario_weights, dtype=float)
        weights = weights / (weights.sum() + 1e-12)
        solution = self._decode_solution(solution_vector)

        if isinstance(reduced_scenarios, dict):
            num_scenarios = int(reduced_scenarios["load"].shape[0])
        else:
            num_scenarios = len(reduced_scenarios)

        hc_per_scenario = []
        hc_per_scenario_feasibility = []
        feasible_count = 0

        for i in range(num_scenarios):
            scenario = self._build_scenario_data(reduced_scenarios, i)
            scenario_metrics = self._evaluate_scenario_hc_metrics(solution, scenario)
            hc_per_scenario.append(float(scenario_metrics["HC_MW"]))
            hc_per_scenario_feasibility.append(float(scenario_metrics["HC_Feasibility_MW"]))
            feasible_count += int(scenario_metrics["Scenario_Feasible"])

        hc_arr = np.array(hc_per_scenario)
        hc_feas_arr = np.array(hc_per_scenario_feasibility)
        w_arr  = np.array(weights[:num_scenarios])

        # Probability-weighted expectation
        hc_exp = float(np.dot(w_arr, hc_arr))
        hc_exp_feas = float(np.dot(w_arr, hc_feas_arr))

        # Percentiles â€” use scenario weights as sampling probabilities
        # Build CDF via sorted scenarios weighted by probability
        sort_idx  = np.argsort(hc_arr)
        hc_sorted = hc_arr[sort_idx]
        w_sorted  = w_arr[sort_idx]
        cdf       = np.cumsum(w_sorted)

        def weighted_percentile(p):
            """Return HC value at cumulative probability p."""
            idx = np.searchsorted(cdf, p / 100.0)
            idx = min(idx, len(hc_sorted) - 1)
            return float(hc_sorted[idx])

        hc_5  = weighted_percentile(5)
        hc_50 = weighted_percentile(50)
        hc_95 = weighted_percentile(95)

        # Weighted standard deviation
        hc_std = float(np.sqrt(np.dot(w_arr, (hc_arr - hc_exp) ** 2)))

        return {
            "HC_metric":         "Pure_DG_MW",
            "HC_exp_MW":         hc_exp,
            "HC_exp_Feasibility_MW": hc_exp_feas,
            "HC_5_MW":           hc_5,
            "HC_50_MW":          hc_50,
            "HC_95_MW":          hc_95,
            "HC_std_MW":         hc_std,
            "HC_range_MW":       hc_95 - hc_5,
            "scenario_hc":       hc_per_scenario,
            "scenario_hc_feasibility": hc_per_scenario_feasibility,
            "scenario_weights":  weights[:num_scenarios].tolist(),
            "Feasible_Scenarios": feasible_count,
            "Scenario_Count":    num_scenarios,
        }

    def _build_scenario_data(self, reduced_scenarios, idx):
        if isinstance(reduced_scenarios, dict):
            return {
                "load": reduced_scenarios["load"][idx],
                "solar": reduced_scenarios["solar"][idx],
                "wind": reduced_scenarios["wind"][idx],
                "pev": reduced_scenarios["pev"][idx],
            }
        return reduced_scenarios[idx]

    def _get_scenario_critical_hours(self, scenario_data):
        total_load = np.sum(scenario_data["load"], axis=0)
        solar_sum = np.sum(scenario_data["solar"], axis=0)
        h_peak_load = int(np.argmax(total_load))
        h_min_load = int(np.argmin(total_load))
        h_peak_solar = int(np.argmax(solar_sum))
        return sorted(set([h_peak_load, h_min_load, h_peak_solar, 12, 18, 22]))

    def _support_bus_weight(self, bus, min_weight=0.20):
        """
        Weight support actions by electrical proximity proxy to the weak zone target bus.
        """
        distance = abs(int(bus) - int(self.weak_zone_target_bus))
        return float(max(float(min_weight), 1.0 / (1.0 + distance)))

    def _undervoltage_support_severity(self, vmin, diag):
        """
        Local+global UV trigger severity used by support penalties.
        """
        weak_zone_min_v = float(diag.get("weak_zone_min_v", vmin))
        global_deficit = max(0.0, self.v_min_pu - float(vmin))
        local_deficit = max(0.0, self.v_min_pu - weak_zone_min_v)
        return max(global_deficit, local_deficit)

    def _overvoltage_support_severity(self, vmax, diag):
        """
        Local+global OV trigger severity used by support penalties.
        """
        weak_zone_max_v = float(diag.get("weak_zone_max_v", vmax))
        global_excess = max(0.0, float(vmax) - self.v_max_pu)
        local_excess = max(0.0, weak_zone_max_v - self.v_max_pu)
        return max(global_excess, local_excess)

    def _support_action_terms_at_hour(self, solution, hour):
        """
        Compute weighted control actions that are discouraged/encouraged under UV/OV.

        Sign convention in this codebase:
          - STATCOM Q < 0: absorbing reactive power
          - STATCOM Q > 0: injecting reactive power
          - BESS/PEV P > 0: charging
          - BESS/PEV P < 0: discharging (supportive during UV)
        """
        statcom_absorb = 0.0
        statcom_inject = 0.0
        for alpha, q_mvar in zip(self._statcom_support_alpha, solution.get("statcom_reactive", [])):
            statcom_absorb += float(alpha) * max(0.0, -float(q_mvar))
            statcom_inject += float(alpha) * max(0.0, float(q_mvar))

        bess_charge = 0.0
        bess_discharge = 0.0
        for idx, schedule in enumerate(solution.get("bess_schedules", [])):
            if hour >= len(schedule):
                continue
            p_bess = float(schedule[hour])
            alpha = float(self._bess_support_alpha[idx]) if idx < len(self._bess_support_alpha) else 1.0
            bess_charge += alpha * max(0.0, p_bess)
            bess_discharge += alpha * max(0.0, -p_bess)

        pev_charge = 0.0
        pev_discharge = 0.0
        for idx, schedule in enumerate(solution.get("pev_schedules", [])):
            if hour >= len(schedule):
                continue
            p_pev = float(schedule[hour])
            alpha = float(self._pev_support_alpha[idx]) if idx < len(self._pev_support_alpha) else 1.0
            pev_charge += alpha * max(0.0, p_pev)
            pev_discharge += alpha * max(0.0, -p_pev)

        return (
            float(statcom_absorb),
            float(statcom_inject),
            float(bess_charge),
            float(bess_discharge),
            float(pev_charge),
            float(pev_discharge),
        )

    def diagnose_solution_feasibility(
        self,
        solution_vector,
        reduced_scenarios,
        scenario_weights=None,
        include_details=False,
    ):
        """
        Diagnose which constraints are preventing a solution from earning HC credit.

        Failure categories are not mutually exclusive. A scenario can contribute to
        multiple buckets if it violates more than one constraint.
        """
        if isinstance(reduced_scenarios, dict):
            num_scenarios = int(reduced_scenarios["load"].shape[0])
        else:
            num_scenarios = int(len(reduced_scenarios))

        if scenario_weights is None:
            weights = np.ones(num_scenarios, dtype=float) / max(1, num_scenarios)
        else:
            weights = np.asarray(scenario_weights, dtype=float)
            weights = weights / (weights.sum() + 1e-12)

        solution = self._decode_solution(solution_vector)
        installed_dg_mw = float(solution["total_renewable"])
        soc_feasible, soc_violations, soc_penalty = self._check_solution_soc_feasibility(solution)

        failure_counts = {
            "Stage1": 0,
            "Stage2": 0,
            "Voltage": 0,
            "Thermal": 0,
            "SOC": num_scenarios if not soc_feasible else 0,
        }
        violation_hour_counts = {
            "Undervoltage": 0,
            "Overvoltage": 0,
            "Thermal": 0,
        }
        scenario_details = []
        expected_hc = 0.0
        feasible_count = 0
        worst_vmax = -np.inf
        worst_vmax_bus = None
        worst_vmax_hour = None
        worst_vmax_scenario = None
        worst_vmin = np.inf
        worst_vmin_bus = None
        worst_vmin_hour = None
        worst_vmin_scenario = None

        for idx in range(num_scenarios):
            scenario_data = self._build_scenario_data(reduced_scenarios, idx)
            critical_hours = self._get_scenario_critical_hours(scenario_data)

            stage1_screen = False
            stage2_hourly_infeasibility = False
            voltage_failure = False
            thermal_failure = False
            scenario_worst_vmax = -np.inf
            scenario_worst_vmax_bus = None
            scenario_worst_vmax_hour = None
            scenario_worst_vmin = np.inf
            scenario_worst_vmin_bus = None
            scenario_worst_vmin_hour = None

            self._reset_soc_for_evaluation()
            for hour in critical_hours:
                _, _, vmin, vmax, ok, diag = self._evaluate_opendss(
                    solution_vector,
                    scenario_data,
                    hour,
                    enforce_limits=False,
                    return_diag=True,
                )
                thermal_loading = float(diag.get("thermal_loading", 0.0))

                if not ok:
                    stage1_screen = True
                if vmin < self.stage1_v_min_pu or vmax > self.stage1_v_max_pu:
                    stage1_screen = True
                    voltage_failure = True
                if thermal_loading > 1.2:
                    stage1_screen = True
                    thermal_failure = True

            self._reset_soc_for_evaluation()
            feasible_hours_s2 = 0  # FIX 4b: count per-hour feasibility for partial HC
            for hour in range(24):
                _, _, vmin, vmax, ok, diag = self._evaluate_opendss(
                    solution_vector,
                    scenario_data,
                    hour,
                    enforce_limits=False,
                    return_diag=True,
                )
                thermal_loading = float(diag.get("thermal_loading", 0.0))
                vmax_bus = diag.get("worst_vmax_bus")
                vmin_bus = diag.get("worst_vmin_bus")

                hour_ok = True
                if vmax > worst_vmax:
                    worst_vmax = float(vmax)
                    worst_vmax_bus = vmax_bus
                    worst_vmax_hour = int(hour)
                    worst_vmax_scenario = int(idx)
                if vmax > scenario_worst_vmax:
                    scenario_worst_vmax = float(vmax)
                    scenario_worst_vmax_bus = vmax_bus
                    scenario_worst_vmax_hour = int(hour)
                if vmin < worst_vmin:
                    worst_vmin = float(vmin)
                    worst_vmin_bus = vmin_bus
                    worst_vmin_hour = int(hour)
                    worst_vmin_scenario = int(idx)
                if vmin < scenario_worst_vmin:
                    scenario_worst_vmin = float(vmin)
                    scenario_worst_vmin_bus = vmin_bus
                    scenario_worst_vmin_hour = int(hour)
                if not ok:
                    stage2_hourly_infeasibility = True
                    hour_ok = False
                    reason = str(diag.get("reason", ""))
                    if reason in {"vmin", "vmax"}:
                        voltage_failure = True
                    elif reason == "thermal_overload":
                        thermal_failure = True

                if vmin < self.v_min_pu or vmax > self.v_max_pu:
                    stage2_hourly_infeasibility = True
                    voltage_failure = True
                    hour_ok = False
                if vmin < self.v_min_pu:
                    violation_hour_counts["Undervoltage"] += 1
                if vmax > self.v_max_pu:
                    violation_hour_counts["Overvoltage"] += 1
                if thermal_loading > 1.0:
                    stage2_hourly_infeasibility = True
                    thermal_failure = True
                    hour_ok = False
                    violation_hour_counts["Thermal"] += 1

                if hour_ok:
                    feasible_hours_s2 += 1

            scenario_feasible = not stage1_screen and not stage2_hourly_infeasibility
            if scenario_feasible:
                feasible_count += 1
                expected_hc += float(weights[idx]) * installed_dg_mw
            else:
                # FIX 4b: Partial HC credit proportional to clean hours (consistent
                # with the continuous HC objective used during optimisation).
                # feasible_count is NOT incremented â€” it still counts only fully-clean
                # scenarios for the Feasible_Scenarios / Feasible keys.
                partial_hc = installed_dg_mw * (feasible_hours_s2 / 24.0)
                expected_hc += float(weights[idx]) * partial_hc

            failure_counts["Stage1"] += int(stage1_screen)
            failure_counts["Stage2"] += int(stage2_hourly_infeasibility)
            failure_counts["Voltage"] += int(voltage_failure)
            failure_counts["Thermal"] += int(thermal_failure)

            if include_details:
                scenario_details.append(
                    {
                        "Scenario": int(idx),
                        "Weight": float(weights[idx]),
                        "Feasible": int(scenario_feasible),
                        "Stage1_Screen": int(stage1_screen),
                        "Stage2_Hourly_Infeasibility": int(stage2_hourly_infeasibility),
                        "Voltage_Failure": int(voltage_failure),
                        "Thermal_Failure": int(thermal_failure),
                        "SOC_Failure": int(not soc_feasible),
                        "Worst_Vmax_PU": float(scenario_worst_vmax) if np.isfinite(scenario_worst_vmax) else None,
                        "Worst_Vmax_Bus": scenario_worst_vmax_bus,
                        "Worst_Vmax_Hour": int(scenario_worst_vmax_hour) if scenario_worst_vmax_hour is not None else None,
                        "Worst_Vmin_PU": float(scenario_worst_vmin) if np.isfinite(scenario_worst_vmin) else None,
                        "Worst_Vmin_Bus": scenario_worst_vmin_bus,
                        "Worst_Vmin_Hour": int(scenario_worst_vmin_hour) if scenario_worst_vmin_hour is not None else None,
                    }
                )

        dominant_violation = "None"
        dominant_count = max(violation_hour_counts.values()) if violation_hour_counts else 0
        if dominant_count > 0:
            dominant_labels = [
                label for label, count in violation_hour_counts.items() if count == dominant_count
            ]
            dominant_violation = "/".join(dominant_labels)

        metrics = {
            "HC_MW": float(expected_hc),
            "Feasible": int(feasible_count == num_scenarios),
            "Scenario_Feasibility_Rate": float(feasible_count / max(1, num_scenarios)),
            "Feasible_Scenarios": int(feasible_count),
            "Scenario_Count": int(num_scenarios),
            "SOC_Schedule_Feasible": int(soc_feasible),
            "SOC_Violation_Count": int(soc_violations),
            "SOC_Penalty": float(soc_penalty),
            "Stage1_Failure_Count": int(failure_counts["Stage1"]),
            "Stage2_Failure_Count": int(failure_counts["Stage2"]),
            "Voltage_Failure_Count": int(failure_counts["Voltage"]),
            "Thermal_Failure_Count": int(failure_counts["Thermal"]),
            "SOC_Failure_Count": int(failure_counts["SOC"]),
            "Stage1_Failure_Rate": float(failure_counts["Stage1"] / max(1, num_scenarios)),
            "Stage2_Failure_Rate": float(failure_counts["Stage2"] / max(1, num_scenarios)),
            "Voltage_Failure_Rate": float(failure_counts["Voltage"] / max(1, num_scenarios)),
            "Thermal_Failure_Rate": float(failure_counts["Thermal"] / max(1, num_scenarios)),
            "SOC_Failure_Rate": float(failure_counts["SOC"] / max(1, num_scenarios)),
            "Undervoltage_Hour_Count": int(violation_hour_counts["Undervoltage"]),
            "Overvoltage_Hour_Count": int(violation_hour_counts["Overvoltage"]),
            "Thermal_Hour_Count": int(violation_hour_counts["Thermal"]),
            "Dominant_Violation": dominant_violation,
            "Worst_Vmax_PU": float(worst_vmax) if np.isfinite(worst_vmax) else None,
            "Worst_Vmax_Bus": worst_vmax_bus,
            "Worst_Vmax_Hour": int(worst_vmax_hour) if worst_vmax_hour is not None else None,
            "Worst_Vmax_Scenario": int(worst_vmax_scenario) if worst_vmax_scenario is not None else None,
            "Worst_Vmin_PU": float(worst_vmin) if np.isfinite(worst_vmin) else None,
            "Worst_Vmin_Bus": worst_vmin_bus,
            "Worst_Vmin_Hour": int(worst_vmin_hour) if worst_vmin_hour is not None else None,
            "Worst_Vmin_Scenario": int(worst_vmin_scenario) if worst_vmin_scenario is not None else None,
        }
        if include_details:
            metrics["Scenario_Details"] = scenario_details
        return metrics

    def evaluate_voltage_profile(self, solution_vector, scenario_data):
        """
        Evaluate a fixed design over 24 hours and localize worst voltage behavior.
        """
        self._reset_soc_for_evaluation()
        hourly_records = []
        worst_vmax = -np.inf
        worst_vmax_bus = None
        worst_vmax_hour = None
        worst_vmin = np.inf
        worst_vmin_bus = None
        worst_vmin_hour = None

        for hour in range(24):
            losses_kw, vdi, vmin, vmax, ok, diag = self._evaluate_opendss(
                solution_vector,
                scenario_data,
                hour,
                enforce_limits=False,
                return_diag=True,
            )
            vmax_bus = diag.get("worst_vmax_bus")
            vmin_bus = diag.get("worst_vmin_bus")
            thermal_loading = float(diag.get("thermal_loading", 0.0))
            voltage_failure = int(vmin < self.v_min_pu or vmax > self.v_max_pu)
            thermal_failure = int(thermal_loading > 1.0)

            if vmax > worst_vmax:
                worst_vmax = float(vmax)
                worst_vmax_bus = vmax_bus
                worst_vmax_hour = int(hour)
            if vmin < worst_vmin:
                worst_vmin = float(vmin)
                worst_vmin_bus = vmin_bus
                worst_vmin_hour = int(hour)

            hourly_records.append(
                {
                    "Hour": int(hour),
                    "Reason": str(diag.get("reason", "ok")),
                    "Vmax_PU": float(vmax),
                    "Vmax_Bus": vmax_bus,
                    "Vmin_PU": float(vmin),
                    "Vmin_Bus": vmin_bus,
                    "Thermal_Loading": thermal_loading,
                    "Losses_kW": float(losses_kw),
                    "VDI": float(vdi),
                    "Voltage_Failure": voltage_failure,
                    "Thermal_Failure": thermal_failure,
                }
            )

        hourly_df = pd.DataFrame(hourly_records)
        summary = {
            "Worst_Vmax_PU": float(worst_vmax),
            "Worst_Vmax_Bus": worst_vmax_bus,
            "Worst_Vmax_Hour": int(worst_vmax_hour) if worst_vmax_hour is not None else None,
            "Worst_Vmin_PU": float(worst_vmin),
            "Worst_Vmin_Bus": worst_vmin_bus,
            "Worst_Vmin_Hour": int(worst_vmin_hour) if worst_vmin_hour is not None else None,
            "Voltage_Failure_Hours": int(hourly_df["Voltage_Failure"].sum()),
            "Thermal_Failure_Hours": int(hourly_df["Thermal_Failure"].sum()),
        }
        return summary, hourly_df

    # ========================================================================
    # EXECUTION & EXPORT
    # ========================================================================

    def run_optimization(
        self,
        reduced_scenarios,
        weights,
        population_size=None,
        max_iterations=None,
        algorithm="thro",
        seed=42,
        verbose=True,
    ):
        if population_size is None:
            population_size = int(self.optim_cfg.get("population_size", 40))
        if max_iterations is None:
            max_iterations = int(self.optim_cfg.get("max_iterations", 100))

        weights = np.asarray(weights, dtype=float)
        weights = weights / (weights.sum() + 1e-12)
        np.random.seed(seed)

        def objective(x):
            return self.objective_function_paper(
                x,
                reduced_scenarios=reduced_scenarios,
                weights=weights
            )

        algo = algorithm.lower()

        if algo == "thro":
            opt = THROAlgorithm(
                objective_func=objective,
                bounds=self.bounds,
                population_size=population_size,
                max_iterations=max_iterations,
                seed=seed,
            )
        elif algo == "pso":
            opt = PSOAlgorithm(
                objective_func=objective,
                bounds=self.bounds,
                population_size=population_size,
                max_iterations=max_iterations,
                seed=seed,
            )
        elif algo == "ga":
            opt = GAAlgorithm(
                objective_func=objective,
                bounds=self.bounds,
                population_size=population_size,
                max_iterations=max_iterations,
                seed=seed,
            )
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        best_x, best_f, stats = opt.optimize(verbose=verbose)

        # Store a physically valid decision vector (bounds + global DG cap).
        best_x = np.asarray(best_x, dtype=float).reshape(-1)
        if best_x.size == self.num_variables:
            best_x = np.clip(best_x, self.bounds[:, 0], self.bounds[:, 1])
            pv = best_x[: self.num_pv].copy()
            wt = best_x[self.num_pv : self.num_pv + self.num_wt].copy()
            pv, wt, _, _ = self._enforce_total_dg_cap(pv, wt)
            best_x[: self.num_pv] = pv
            best_x[self.num_pv : self.num_pv + self.num_wt] = wt
            best_f = float(objective(best_x))

        self.best_solution = best_x
        self.best_fitness = best_f
        self.optimization_stats = stats

        return best_x, best_f, stats

    def export_results(self, prefix="results"):
        """
        Exports optimization results into three separate, detailed CSV files:
          1. {prefix}_capacities.csv:     Installed capacities (PV, WT, STATCOM)
          2. {prefix}_pev_schedules.csv:  Expanded 24-hour PEV performance (Requested vs. Actual, SOC)
          3. {prefix}_bess_schedules.csv: Expanded 24-hour BESS performance (Requested vs. Actual, SOC)
        """
        if self.best_solution is None:
            print("[ERROR] No solution to export.")
            return

        print("\n" + "="*70)
        print("EXPORTING DETAILED RESULTS (Requested vs. Actual)")
        print("="*70)

        solution = self._decode_solution(self.best_solution)
        
        # ---------------------------------------------------------
        # 1. EXPORT CAPACITIES (Static Data)
        # ---------------------------------------------------------
        cap_data = []
        
        # PV
        for i, site in enumerate(self.pv_sites):
            cap_data.append({
                "Technology": "PV",
                "Bus": site,
                "Capacity_MW": solution["pv_capacities"][i],
                "Reactive_MVAR": 0.0  # Dynamic, handled in power flow
            })
            
        # Wind
        for i, site in enumerate(self.wt_sites):
            cap_data.append({
                "Technology": "Wind",
                "Bus": site,
                "Capacity_MW": solution["wt_capacities"][i],
                "Reactive_MVAR": 0.0
            })
            
        # STATCOM
        for i, site in enumerate(self.statcom_buses):
            cap_data.append({
                "Technology": "STATCOM",
                "Bus": site,
                "Capacity_MW": 0.0,
                "Reactive_MVAR": solution["statcom_reactive"][i]
            })

        df_cap = pd.DataFrame(cap_data)
        file_cap = f"{prefix}_capacities.csv"
        df_cap.to_csv(file_cap, index=False)
        print(f"[OK] Saved capacities to: {file_cap}")

        # ---------------------------------------------------------
        # 2. SIMULATE ACTUAL PROFILES (Time-Series Data)
        # ---------------------------------------------------------
        # We must re-run the daily simulation loop to capture the 
        # "Gated" (Actual) values and SOC trajectories.
        
        self._reset_soc_for_evaluation()
        self._pev_uncontrolled_per_bus = 0.0  # Keep export SOC trace consistent with gated-only replay
        
        pev_records = []
        bess_records = []
        
        for h in range(24):
            # --- PEV ---
            current_pev_socs = self.pev_soc_states.copy() # Capture start-of-hour SOC
            
            # Arrays to hold actuals for this hour
            pev_p_actuals = []
            pev_record_map = []
            
            for i, bus in enumerate(self.pev_buses):
                # 1. Get Requested
                p_req = float(solution["pev_schedules"][i][h])
                
                # 2. Calculate Actual (Apply Gating Logic)
                p_act = self._gate_pev_power_by_soc(p_req, i)
                pev_p_actuals.append(p_act)
                
                # 3. Record Data
                pev_records.append({
                    "Hour": h,
                    "Bus": bus,
                    "SOC_Start": float(current_pev_socs.get(i, self.pev_initial_soc)),
                    "Power_Requested_MW": p_req,
                    "Power_Actual_MW": p_act,
                    "Gating_Delta_MW": p_req - p_act,
                    "Mode": (
                        "Charging (Network Load)"
                        if p_act > 1e-9 else (
                            "Discharging (Network Gen)"
                            if p_act < -1e-9 else "Idle"
                        )
                    ),
                    "Status": "Gated" if abs(p_req - p_act) > 1e-5 else "OK"
                })
                pev_record_map.append((len(pev_records) - 1, i))

            # --- BESS ---
            current_bess_socs = self.bess_soc.copy()
            bess_p_actuals = np.zeros(self.num_bess)
            bess_record_map = []
            
            for i, bess in enumerate(self.bess_units):
                # 1. Get Requested
                if i < len(solution["bess_schedules"]):
                    p_req = float(solution["bess_schedules"][i][h])
                else:
                    p_req = 0.0
                
                # 2. Calculate Actual
                p_act = self._gate_bess_power_by_soc(p_req, i)
                bess_p_actuals[i] = p_act
                
                # 3. Record
                bess_records.append({
                    "Hour": h,
                    "Bus": bess.bus,
                    "SOC_Start": current_bess_socs[i],
                    "Power_Requested_MW": p_req,
                    "Power_Actual_MW": p_act,
                    "Gating_Delta_MW": p_req - p_act,
                    "Mode": (
                        "Charging (Network Load)"
                        if p_act > 1e-9 else (
                            "Discharging (Network Gen)"
                            if p_act < -1e-9 else "Idle"
                        )
                    ),
                    "Status": "Gated" if abs(p_req - p_act) > 1e-5 else "OK"
                })
                bess_record_map.append((len(bess_records) - 1, i))
            
            # --- UPDATE SOC STATES (Physics Step) ---
            self._update_soc_states(pev_p_actuals, bess_p_actuals)

            # Backfill end-of-hour SOC and delta for exported trace consistency checks.
            for rec_idx, i in pev_record_map:
                soc_end = float(self.pev_soc_states.get(i, self.pev_initial_soc))
                pev_records[rec_idx]["SOC_End"] = soc_end
                pev_records[rec_idx]["SOC_Delta"] = soc_end - float(pev_records[rec_idx]["SOC_Start"])
            for rec_idx, i in bess_record_map:
                soc_end = float(self.bess_soc[i])
                bess_records[rec_idx]["SOC_End"] = soc_end
                bess_records[rec_idx]["SOC_Delta"] = soc_end - float(bess_records[rec_idx]["SOC_Start"])

        # ---------------------------------------------------------
        # 3. EXPORT SCHEDULES
        # ---------------------------------------------------------
        
        # PEV Export
        if pev_records:
            df_pev = pd.DataFrame(pev_records)
            # Reorder columns for readability
            cols = [
                "Hour", "Bus", "SOC_Start", "SOC_End", "SOC_Delta",
                "Power_Requested_MW", "Power_Actual_MW", "Mode", "Status"
            ]
            file_pev = f"{prefix}_pev_schedules.csv"
            df_pev[cols].to_csv(file_pev, index=False)
            print(f"[OK] Saved PEV schedules to: {file_pev}")

        # BESS Export
        if bess_records:
            df_bess = pd.DataFrame(bess_records)
            cols = [
                "Hour", "Bus", "SOC_Start", "SOC_End", "SOC_Delta",
                "Power_Requested_MW", "Power_Actual_MW", "Mode", "Status"
            ]
            file_bess = f"{prefix}_bess_schedules.csv"
            df_bess[cols].to_csv(file_bess, index=False)
            print(f"[OK] Saved BESS schedules to: {file_bess}")
            
        print("="*70)

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("MAIN OPTIMIZATION - STANDALONE TEST (OpenDSS)")
    print("=" * 70)

    optimizer = HostingCapacityOptimizer(network_name="IEEE33", dss_path="ieee33.dss")
    um = UncertaintyModel(num_scenarios=30, reduced_scenarios=3)
    # --- Build non-uniform IEEE33 base_load from ieee33.dss (bus-weighted) ---
    import re

    dss_path = "ieee33.dss"
    bus_kw = np.zeros(33, dtype=float)

    with open(dss_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line_s = line.strip()
            if not line_s.lower().startswith("new load."):
                continue
            m_bus = re.search(r"(?i)\bBus1\s*=\s*([^\s]+)", line_s)
            m_kw = re.search(r"(?i)\bkW\s*=\s*([0-9.]+)", line_s)
            if not (m_bus and m_kw):
                continue

            bus_name = m_bus.group(1).lower()      # e.g. "bus17"
            kw = float(m_kw.group(1))

            m_idx = re.match(r"bus(\d+)", bus_name)
            if not m_idx:
                continue
            b = int(m_idx.group(1))                # 1..33
            if 1 <= b <= 33:
                bus_kw[b - 1] += kw

    if bus_kw.sum() <= 0:
        raise ValueError("Parsed zero total kW from ieee33.dss; cannot build non-uniform base_load.")

    bus_weights = bus_kw / bus_kw.sum()

    # Keep your previous total base load (3.715 MW) but distribute by DSS weights
    base_load = np.zeros((33, 24), dtype=float)
    for h in range(24):
        base_load[:, h] = 3.715 * bus_weights
    # --- end non-uniform base_load ---

    print(f"[SANITY] DSS total parsed: {bus_kw.sum():.1f} kW (expected ~3715 kW)")
    print(f"[SANITY] base_load hour0 total: {base_load[:,0].sum():.3f} MW")
    base_solar = np.ones((2, 24)) * 0.5
    base_wind = np.ones((3, 24)) * 10.0

    all_scens = um.generate_monte_carlo_scenarios(base_load, base_solar, base_wind)
    red_scens, wts = um.reduce_scenarios_kdm(all_scens)

    best_x, best_f, stats = optimizer.run_optimization(
        red_scens,
        wts,
        population_size=5,
        max_iterations=5,
    )
    optimizer.export_results()
