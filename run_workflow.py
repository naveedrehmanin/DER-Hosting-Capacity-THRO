"""
run_workflow.py — VS Code entry point for hosting capacity optimisation.

All fixes applied:
  Fix A  STATCOM buses [17, 25] (paper Sec V-A)
  Fix B  Wind curve: v_ci=4, v_r=15, linear (paper Eq.14, Table II)
  Fix C  Objective weights 0.60/0.20/0.20 (paper Table II)
  Fix D  PV two-regime power curve (paper Eq.11, Gc=150 W/m2)
  Fix E  HC = actual output / load per hour (paper Eq.30)
  Fix F  BESS capacity as decision variable (Improvement K)
  Fix G  Probabilistic HC with confidence intervals (Improvement H)
  Fix S  Wilcoxon statistical significance testing (Improvement S)
  Fix 1  PEV fleet 35 EVs x 60 kWh (IEEE-33 EVCS scale)
  Fix 5  DG ceiling 3.0 MW (WT upper bound raised to 0.8 MW/site by sensitivity)
  Fix K  PEV bounds capped at +-0.77 MW (35 x 22 kW fast-charge equivalent)
  Fix L  BESS duration coupling (minimum 2 h energy-to-power ratio)
  Fix R  Volt-VAR: IEEE 1547-style 4-point curve with smart-inverter Q limits
"""

import os, sys, time, importlib, warnings
warnings.filterwarnings("ignore")

try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    SCRIPT_DIR = os.getcwd()

if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

print(f"Python executable: {sys.executable}")
print(f"Python version   : {sys.version.split()[0]}")

# ── File check ────────────────────────────────────────────────────────────
REQUIRED = ["main_optimization.py","demo_complete_workflow.py",
            "thro_algorithm.py","baseline_optimizers.py",
            "uncertainty_model.py","ieee33.dss"]
print("=" * 70); print("FILE CHECK"); print("=" * 70)
missing = []
for f in REQUIRED:
    p = os.path.join(SCRIPT_DIR, f)
    if os.path.exists(p):
        print(f"  OK   {f:40s}  {os.path.getsize(p)/1024:8.2f} KB")
    else:
        print(f"  MISS {f:40s}  <-- MISSING"); missing.append(f)
if missing:
    raise FileNotFoundError(f"Missing: {missing}")

# ── Verify fixed main_optimization.py ────────────────────────────────────
with open(os.path.join(SCRIPT_DIR, "main_optimization.py"), encoding="utf-8") as f:
    _src = f.read()
REQUIRED_FIXES = {
    "BESS capacity decode":   "bess_capacities_mwh = x[idx" in _src,
    "STATCOM [17,25]":        "[17, 25]" in _src,
    "Wind cut-in 4 m/s":      "v_ci: float = 4.0" in _src,
    "PV two-regime curve":    "G_STD = 1000.0" in _src,
    "HC actual vals":         "hc_actual_vals = []" in _src,
    "Standby reactive cap":   "cap_mw * 0.10" in _src,
    "PEV station cap":        "self.pev_station_power_cap_mw" in _src,
    "BESS 2h coupling":       "_bess_dispatch_power_limit" in _src,
    "VoltVar IEEE-1547":      "self.vv_v1_pu" in _src and "self.dg_q_limit_pu" in _src,
    "Gating penalty":         "_estimate_dispatch_clipping_ratio" in _src,
}
print("\nFixed file verification:")
failed = []
for name, ok in REQUIRED_FIXES.items():
    print(f"  {'OK  ' if ok else 'FAIL'}  {name}")
    if not ok: failed.append(name)
if failed:
    raise RuntimeError(
        f"\nYour main_optimization.py is missing fixes: {failed}\n"
        "Download the latest version from the conversation."
    )
print()

# ── Dependency check ──────────────────────────────────────────────────────
PKGS = {"numpy":"numpy","pandas":"pandas","scipy":"scipy",
        "matplotlib":"matplotlib","PIL":"pillow",
        "opendssdirect":"opendssdirect.py"}
print("=" * 70); print("DEPENDENCY CHECK"); print("=" * 70)
missing_pkgs = []
for imp, pip in PKGS.items():
    try:
        importlib.import_module(imp); print(f"  OK   {imp}")
    except ImportError:
        print(f"  MISS {imp}  <-- not installed"); missing_pkgs.append(pip)
if missing_pkgs:
    print(f"\nRun:  {sys.executable} -m pip install {' '.join(missing_pkgs)}")
    sys.exit(1)
print()

import matplotlib
matplotlib.use("Agg")  # MUST be before any other matplotlib import
import numpy as np
import matplotlib.pyplot as plt
from copy import deepcopy
from demo_complete_workflow import CompleteWorkflowDemo, EXPERIMENT_CONFIG
print("All modules imported\n")

# ── Configuration ─────────────────────────────────────────────────────────
RUN_CONFIG = deepcopy(EXPERIMENT_CONFIG)

# DEBUG_MODE = True  → fast smoke-test ~2 min
# DEBUG_MODE = False → full thesis run  ~90 min
DEBUG_MODE = False  # Full thesis run

if DEBUG_MODE:
    RUN_CONFIG["uncertainty"]["n_monte_carlo"]       = 50
    RUN_CONFIG["uncertainty"]["n_reduced_scenarios"] = 5
    RUN_CONFIG["optimization"]["population_size"]    = 10
    RUN_CONFIG["optimization"]["max_iterations"]     = 10
    print("=" * 55)
    print("  DEBUG MODE — 50 MC / 5 reduced / pop=10 / iter=10")
    print("  Estimated time: ~2 minutes")
    print("  Set DEBUG_MODE = False for full thesis run")
    print("=" * 55 + "\n")
else:
    RUN_CONFIG["uncertainty"]["n_monte_carlo"]       = 300
    RUN_CONFIG["uncertainty"]["n_reduced_scenarios"] = 10
    RUN_CONFIG["optimization"]["population_size"]    = 30
    RUN_CONFIG["optimization"]["max_iterations"]     = 100
    print("=" * 55)
    print("  FULL RUN — 300 MC / 10 reduced / pop=30 / iter=100")
    print("  Estimated time: ~90 minutes")
    print("=" * 55 + "\n")

# Paper Table II values
RUN_CONFIG["objective"]["w_hc"]   = 0.60
RUN_CONFIG["objective"]["w_loss"] = 0.20
RUN_CONFIG["objective"]["w_vdi"]  = 0.20

RUN_CONFIG["penalties"]["w_voltage"] = 80.0
RUN_CONFIG["penalties"]["w_thermal"] = 10.0
RUN_CONFIG["penalties"]["w_soc"]     = 5.0
RUN_CONFIG["penalties"]["w_statcom_uv"] = 35.0
RUN_CONFIG["penalties"]["w_bess_uv"] = 20.0
RUN_CONFIG["penalties"]["w_pev_uv"] = 12.0
RUN_CONFIG["penalties"]["w_bess_support"] = 6.0
RUN_CONFIG["penalties"]["w_pev_support"] = 6.0
RUN_CONFIG["penalties"]["w_gating"] = 20.0
RUN_CONFIG["soc_policy"]["bess_min_duration_h"] = 2.0
RUN_CONFIG["soc_policy"]["bess_capacity_bounds_mwh"] = [1.6, 4.0]
RUN_CONFIG["soc_policy"]["pev_station_power_cap_mw"] = 0.77
RUN_CONFIG["soc_policy"]["pev_terminal_soc_target"] = RUN_CONFIG["soc_policy"].get("pev_initial_soc", 0.6)
RUN_CONFIG["soc_policy"]["bess_terminal_soc_target"] = RUN_CONFIG["soc_policy"].get("bess_initial_soc", 0.5)

RUN_CONFIG["network"]["v_min_pu"]        = 0.90
RUN_CONFIG["network"]["v_max_pu"]        = 1.05
RUN_CONFIG["network"]["dg_inverter_oversize"] = 1.10
RUN_CONFIG["network"]["dg_q_limit_pu"] = 0.44
RUN_CONFIG["network"]["vv_v1_pu"] = 0.92
RUN_CONFIG["network"]["vv_v2_pu"] = 0.98
RUN_CONFIG["network"]["vv_v3_pu"] = 1.02
RUN_CONFIG["network"]["vv_v4_pu"] = 1.08
RUN_CONFIG["network"]["max_total_dg_mw"] = 3.0
RUN_CONFIG["network"]["wt_capacity_bounds_mw"] = [0.8, 0.8, 0.8]
RUN_CONFIG["network"]["weak_zone_buses"] = [17, 18, 19]
RUN_CONFIG["network"]["weak_zone_target_bus"] = 18
RUN_CONFIG["feeder_base"]["source_pu"]   = 1.00

# ── Workflow ──────────────────────────────────────────────────────────────
print("=" * 70); print("STARTING OPTIMISATION"); print("=" * 70)

workflow = CompleteWorkflowDemo(
    network_name="IEEE33", num_buses=33, hours=24, config=RUN_CONFIG)

# Confirm fixes active in startup log:
#   DG ceiling (global cap): 3.000 MW
#   PEV power bounds: [-0.770, 0.770] MW
#   STATCOM units: 2  (buses [17, 25])
#   Total variables: 32

print("\nStarting optimisation...\n")
t0 = time.perf_counter()

optimizer, best_x, best_f, stats = workflow.run_complete_workflow(
    num_scenarios     = RUN_CONFIG["uncertainty"]["n_monte_carlo"],
    reduced_scenarios = RUN_CONFIG["uncertainty"]["n_reduced_scenarios"],
    population_size   = RUN_CONFIG["optimization"]["population_size"],
    max_iterations    = RUN_CONFIG["optimization"]["max_iterations"],
    algorithm         = "thro",
    run_analysis      = True,
    run_export        = True,
    run_sensitivity   = True,
)
elapsed = time.perf_counter() - t0

# ── Summary ───────────────────────────────────────────────────────────────
print("\n" + "=" * 70); print("RESULTS SUMMARY"); print("=" * 70)
print(f"  Wall-clock time      : {elapsed/60:.1f} min")
print(f"  Best objective value : {workflow.best_fitness:.6e}")
print(f"  Total iterations     : {len(workflow.optimization_stats['history'])}")

sol          = optimizer._decode_solution(best_x)
pv_total     = float(np.sum(sol["pv_capacities"]))
wt_total     = float(np.sum(sol["wt_capacities"]))
installed_dg = pv_total + wt_total
bess_cap     = sol.get("bess_capacities_mwh")

if bess_cap is not None:
    print(f"\n  Optimised BESS       : {float(bess_cap[0]):.3f} MWh")
print(f"  Installed PV         : {pv_total:.3f} MW")
print(f"  Installed WT         : {wt_total:.3f} MW")
print(f"  Total installed DG   : {installed_dg:.3f} MW")

hc_mw = optimizer.evaluate_expected_hc(
    best_x, workflow.reduced_scenarios, workflow.scenario_weights)
print(f"  Expected HC          : {hc_mw:.3f} MW")
if installed_dg > 1e-6:
    print(f"  HC / installed ratio : {hc_mw/installed_dg:.1%}")

# Improvement H: Probabilistic HC
phc = workflow.report_probabilistic_hc(optimizer)

# ── Convergence plot ──────────────────────────────────────────────────────
history = workflow.optimization_stats["history"]
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(history, linewidth=1.8, color="#1f77b4")
ax.set_xlabel("Iteration", fontsize=12)
ax.set_ylabel("Objective value", fontsize=12)
ax.set_title(
    f"THRO convergence — IEEE 33-bus  "
    f"(w1={RUN_CONFIG['objective']['w_hc']}, "
    f"w2={RUN_CONFIG['objective']['w_loss']}, "
    f"w3={RUN_CONFIG['objective']['w_vdi']})", fontsize=11)
ax.grid(True, linestyle="--", alpha=0.5)
if min(history) > 0:
    ax.set_yscale("log")
fig.tight_layout()
plot_path = os.path.join(SCRIPT_DIR, "convergence_plot.png")
plt.savefig(plot_path, dpi=150); plt.close(fig)
print(f"\n  Convergence plot: {plot_path}")

# ── Output listing ────────────────────────────────────────────────────────
print("\nOutput files:")
for fname in ["hosting_capacity_results_capacities.csv",
              "hosting_capacity_results_pev_schedules.csv",
              "hosting_capacity_results_bess_schedules.csv",
              "hosting_capacity_results_config.json",
              "probabilistic_hc_results.csv",
              "convergence_plot.png"]:
    fp = os.path.join(SCRIPT_DIR, fname)
    if os.path.exists(fp):
        print(f"  OK   {fname:55s}  {os.path.getsize(fp)/1024:7.2f} KB")
    else:
        print(f"  --   {fname:55s}  (not created)")

# Improvement S: statistical testing (auto-runs if benchmark data exists)
bm = os.path.join(SCRIPT_DIR, "optimizer_benchmark_raw.csv")
if os.path.exists(bm):
    print("\n[INFO] Benchmark data found — running statistical comparison...")
    workflow.run_statistical_comparison(output_csv=os.path.join(SCRIPT_DIR,"statistical_comparison_results.csv"))
else:
    print("\n[INFO] No benchmark data yet. Run workflow.benchmark_optimizers() to generate it.")
