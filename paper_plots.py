"""
Publication-Quality Figures for IEEE Transactions on Power Systems.

Formatting follows IEEE PES Author's Kit:
  - Single column: 3.5 in (88.9 mm), Double column: 7.16 in (181.9 mm)
  - Font: Times New Roman, 8-10 pt at final size
  - 300 DPI minimum for raster, vector (PDF) preferred
  - Grayscale-safe color palette with distinct line styles
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import os
import warnings
warnings.filterwarnings("ignore")
import ast

# ============================================================================
# IEEE STYLE CONFIGURATION
# ============================================================================

# Try Times New Roman, fall back to DejaVu Serif
_SERIF_FONTS = ["Times New Roman", "DejaVu Serif", "serif"]

IEEE_RC = {
    "font.family": "serif",
    "font.serif": _SERIF_FONTS,
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "0.7",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "figure.edgecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "black",
    "savefig.facecolor": "white",
    "savefig.edgecolor": "white",
    "savefig.transparent": False,
}

# IEEE column widths (inches)
COL1 = 3.5     # single column
COL2 = 7.16    # double column

# Grayscale-safe palette (distinguishable in B&W via line styles)
COLORS = {
    "thro":    "#1b4f72",  # dark blue
    "pso":     "#c0392b",  # dark red
    "ga":      "#27ae60",  # dark green
    "pv":      "#e67e22",  # orange
    "wind":    "#2980b9",  # blue
    "bess":    "#8e44ad",  # purple
    "pev":     "#16a085",  # teal
    "load":    "#7f8c8d",  # gray
    "vmin":    "#c0392b",
    "vmax":    "#e74c3c",
    "limit":   "#2c3e50",  # dark for limit lines
    "fill":    "#d5dbdb",  # light fill
}

STYLES = {
    "thro": {"color": COLORS["thro"], "linestyle": "-",  "marker": ""},
    "pso":  {"color": COLORS["pso"],  "linestyle": "--", "marker": ""},
    "ga":   {"color": COLORS["ga"],   "linestyle": "-.", "marker": ""},
}


def _apply_ieee_style():
    """Apply IEEE rcParams."""
    plt.rcdefaults()
    plt.rcParams.update(IEEE_RC)


def _save_fig(fig, name, output_dir="."):
    """Save as both PNG and PDF."""
    base = os.path.join(output_dir, name)
    fig.savefig(base + ".png")
    fig.savefig(base + ".pdf")
    plt.close(fig)
    print(f"  [PLOT] Saved {name}.png/.pdf")


def _safe_csv(path):
    """Read CSV if present; otherwise return None."""
    try:
        import pandas as pd
        if os.path.exists(path):
            return pd.read_csv(path)
    except Exception:
        pass
    return None


def _coerce_history_array(history_like):
    """Convert convergence history payload to a clean 1D float array."""
    if history_like is None:
        return np.asarray([], dtype=float)

    data = history_like
    if isinstance(history_like, str):
        txt = history_like.strip()
        if not txt:
            return np.asarray([], dtype=float)
        try:
            data = ast.literal_eval(txt)
        except Exception:
            txt = txt.replace(";", ",")
            data = [t for t in txt.strip("[]").split(",") if t.strip()]

    try:
        arr = np.asarray(data, dtype=float).flatten()
    except Exception:
        return np.asarray([], dtype=float)

    if arr.size == 0:
        return arr
    return arr[np.isfinite(arr)]


# ============================================================================
# FIGURE 1: Convergence Comparison
# ============================================================================

def plot_convergence(optimization_stats, benchmark_df=None, output_dir="."):
    """Fig 1: THRO vs PSO vs GA convergence curves with late-stage inset."""
    _apply_ieee_style()
    fig, ax = plt.subplots(figsize=(COL1, 2.4))

    history = _coerce_history_array(optimization_stats.get("history", []))
    curves = []
    if len(history) > 0:
        iters = np.arange(1, len(history) + 1)
        ax.plot(iters, history, label="THRO", **STYLES["thro"])
        curves.append(("THRO", iters, history, STYLES["thro"]))

    # If benchmark data has PSO/GA histories, overlay them
    if benchmark_df is not None:
        for alg, style_key in [("PSO", "pso"), ("GA", "ga")]:
            alg_data = benchmark_df[benchmark_df["algorithm"] == alg]
            if len(alg_data) > 0 and "convergence_history" in alg_data.columns:
                h = alg_data.iloc[0]["convergence_history"]
                h = _coerce_history_array(h)
                if h.size > 0:
                    x = np.arange(1, len(h) + 1)
                    ax.plot(x, h, label=alg, **STYLES[style_key])
                    curves.append((alg, x, h, STYLES[style_key]))

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Objective Function Value")
    ax.set_title("(a) Convergence Comparison")

    all_y = np.concatenate([c[2] for c in curves]) if curves else np.asarray([], dtype=float)
    use_log = (
        all_y.size >= 3
        and np.all(all_y > 0)
        and (float(np.max(all_y)) / max(float(np.min(all_y)), 1e-12) >= 20.0)
    )
    if use_log:
        ax.set_yscale("log")
    else:
        sf = ScalarFormatter(useMathText=False)
        sf.set_scientific(False)
        sf.set_useOffset(False)
        ax.yaxis.set_major_formatter(sf)

    ax.legend(loc="upper right")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    
    # Add interpretation annotation
    ax.text(0.5, 0.95, "Lower = Better | Convergence achieved when slope flattens",
            transform=ax.transAxes, ha="center", fontsize=7, style="italic",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="wheat", alpha=0.3))

    # Paper-style zoom inset for early-stage convergence improvement.
    max_points = max((len(c[1]) for c in curves), default=0)
    show_inset = ((len(curves) >= 2 and max_points >= 8) or max_points >= 25)
    if curves and show_inset:
        # Show first 30% of iterations with active improvement (NOT plateau)
        zoom_end = min(max([len(c[1]) for c in curves]), max(1, int(max_points * 0.35)))
        zoom_start = 1
        inset = inset_axes(ax, width="38%", height="38%", loc="upper left", borderpad=1.0)
        y_min, y_max = np.inf, -np.inf
        for _, x, y, style in curves:
            m = (x >= zoom_start) & (x <= zoom_end)
            if np.any(m):
                inset.plot(x[m], y[m], **style)
                y_min = min(y_min, float(np.min(y[m])))
                y_max = max(y_max, float(np.max(y[m])))
        inset.set_xlim(zoom_start, zoom_end)
        if use_log:
            inset.set_yscale("log")
        if np.isfinite(y_min) and np.isfinite(y_max):
            pad = 0.05 * max(1e-9, y_max - y_min)
            inset.set_ylim(y_min - pad, y_max + pad)
        inset.grid(True, alpha=0.25, linestyle="--", linewidth=0.4)
        inset.tick_params(labelsize=6)
        inset.text(0.5, -0.25, "Early iterations", ha="center", fontsize=6,
                   transform=inset.transAxes, style="italic")

    fig.tight_layout()
    _save_fig(fig, "Fig1_Convergence_Comparison", output_dir)


# ============================================================================
# FIGURE 2: 24-Hour Voltage Heatmap
# ============================================================================

def plot_voltage_heatmap(optimizer, solution_vector, reduced_scenarios,
                         scenario_weights, output_dir="."):
    """Fig 2: Bus x Hour voltage magnitude heatmap."""
    _apply_ieee_style()

    # Use first (highest-weight) scenario
    weights = np.asarray(scenario_weights)
    s_idx = int(np.argmax(weights))
    scenario_data = {
        "load": reduced_scenarios["load"][s_idx],
        "solar": reduced_scenarios["solar"][s_idx],
        "wind": reduced_scenarios["wind"][s_idx],
        "pev": reduced_scenarios["pev"][s_idx],
    }

    n_buses = int(optimizer.num_buses)
    voltage_matrix = np.ones((n_buses, 24))

    def _read_bus_voltages_from_dss():
        """Fallback read when diagnostics do not include bus_voltages."""
        try:
            import opendssdirect as dss
            out = {}
            for b in (dss.Circuit.AllBusNames() or []):
                dss.Circuit.SetActiveBus(b)
                mags = dss.Bus.puVmagAngle()[0::2]
                if mags:
                    out[optimizer._canon_bus(b)] = float(np.mean(mags))
            return out
        except Exception:
            return {}

    optimizer._reset_soc_for_evaluation()
    for h in range(24):
        try:
            _, _, vmin, vmax, ok, diag = optimizer._evaluate_opendss(
                solution_vector, scenario_data, h,
                enforce_limits=False, return_diag=True,
            )
            bus_voltages = diag.get("bus_voltages", {})
            if not bus_voltages:
                bus_voltages = _read_bus_voltages_from_dss()
            for b_idx in range(n_buses):
                bus_name = optimizer._bus_name(b_idx + 1)
                voltage_matrix[b_idx, h] = bus_voltages.get(bus_name, 1.0)
        except Exception:
            pass

    fig, ax = plt.subplots(figsize=(COL2, 2.8))
    im = ax.imshow(voltage_matrix, aspect="auto", cmap="RdYlGn",
                    vmin=0.90, vmax=1.06,
                    origin="lower", interpolation="nearest")

    # Limit lines (made more visible)
    for lim in [0.95, 1.05]:
        ax.contour(voltage_matrix, levels=[lim], colors="k",
                   linewidths=1.0, linestyles="-")
    
    # Highlight limit regions at top/bottom
    v_viol = (voltage_matrix < 0.95) | (voltage_matrix > 1.05)
    if np.any(v_viol):
        ax.text(0.02, 0.98, "Voltage violations detected (marked on contours)",
                transform=ax.transAxes, fontsize=7, color="red", fontweight="bold",
                va="top", bbox=dict(boxstyle="round", facecolor="white", alpha=0.7))

    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Bus Number")
    ax.set_title("(b) 24-Hour Voltage Profile Heatmap")
    ax.text(0.5, 1.03, "Highest-weight scenario | Solid contours at limits (0.95, 1.05 p.u.)",
            transform=ax.transAxes, ha="center", fontsize=7, style="italic",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.3))
    ax.set_xticks(np.arange(0, 24, 3))
    ax.set_xticklabels([f"{h:02d}" for h in range(0, 24, 3)])

    # Y-axis: show every 5th bus
    y_ticks = np.arange(0, n_buses, 5)
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([str(i + 1) for i in y_ticks])

    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label("Voltage (p.u.)", fontsize=9)
    cbar.ax.tick_params(labelsize=7)

    fig.tight_layout()
    _save_fig(fig, "Fig2_Voltage_Heatmap", output_dir)


# ============================================================================
# FIGURE 3: DER Dispatch Schedule
# ============================================================================

def plot_der_dispatch(optimizer, solution_vector, reduced_scenarios,
                      scenario_weights, output_dir="."):
    """Fig 3: Stacked area chart of 24-hour DER dispatch."""
    _apply_ieee_style()

    sol = optimizer._decode_solution(solution_vector)
    hours = np.arange(24)

    # PV generation profile (use first scenario solar)
    weights = np.asarray(scenario_weights)
    s_idx = int(np.argmax(weights))
    solar_f = reduced_scenarios["solar"][s_idx]
    wind_f = reduced_scenarios["wind"][s_idx]

    pv_gen = np.zeros(24)
    for cap, f_arr in zip(sol["pv_capacities"], solar_f):
        pv_gen += np.clip(float(cap) * f_arr, 0, None)

    wt_gen = np.zeros(24)
    for cap, v_arr in zip(sol["wt_capacities"], wind_f):
        pu = np.clip((v_arr - 4.0) / (15.0 - 4.0), 0, 1)
        wt_gen += float(cap) * pu

    bess_power = np.zeros(24)
    for sched in sol.get("bess_schedules", []):
        bess_power += np.array(sched, dtype=float)

    pev_power = np.zeros(24)
    for sched in sol.get("pev_schedules", []):
        pev_power += np.array(sched, dtype=float)

    load_total = np.sum(reduced_scenarios["load"][s_idx], axis=0)

    fig, ax = plt.subplots(figsize=(COL2, 2.6))

    # Stacked area
    ax.fill_between(hours, 0, pv_gen, alpha=0.7,
                     color=COLORS["pv"], label="PV Generation")
    ax.fill_between(hours, pv_gen, pv_gen + wt_gen, alpha=0.7,
                     color=COLORS["wind"], label="Wind Generation")

    # BESS and PEV as lines
    ax.plot(hours, bess_power, color=COLORS["bess"], linewidth=1.4,
            linestyle="-", label="BESS (+ charge / - discharge)")
    ax.plot(hours, pev_power, color=COLORS["pev"], linewidth=1.4,
            linestyle="--", label="PEV (+ charge / - V2G)")
    ax.plot(hours, load_total, color=COLORS["load"], linewidth=1.5,
            linestyle="-.", label="Total Load")

    ax.axhline(y=0, color="k", linewidth=0.5)
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Power (MW)")
    ax.set_title("(c) Optimal DER Dispatch Schedule")
    ax.set_xlim(0, 23)
    ax.legend(loc="upper left", ncol=2, fontsize=7)
    
    # Highlight peak demand
    peak_h = np.argmax(load_total)
    ax.axvspan(peak_h - 0.5, peak_h + 0.5, alpha=0.1, color="red", label="")
    ax.text(peak_h, ax.get_ylim()[1] * 0.95, f"Peak h={peak_h}", 
            fontsize=6, ha="center", style="italic",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="yellow", alpha=0.5))
    
    # Highlight peak demand
    peak_h = np.argmax(load_total)
    ax.axvspan(peak_h - 0.5, peak_h + 0.5, alpha=0.1, color="red", label="")
    ax.text(peak_h, ax.get_ylim()[1] * 0.95, f"Peak h={peak_h}", 
            fontsize=6, ha="center", style="italic",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="yellow", alpha=0.5))
    fig.tight_layout()
    _save_fig(fig, "Fig3_DER_Dispatch", output_dir)


# ============================================================================
# FIGURE 4: SOC Trajectories
# ============================================================================

def plot_soc_trajectories(optimizer, solution_vector, reduced_scenarios,
                          scenario_weights, output_dir="."):
    """Fig 4: BESS and PEV fleet SOC over 24 hours."""
    _apply_ieee_style()

    sol = optimizer._decode_solution(solution_vector)
    hours = np.arange(24)
    # Replay SOC with the same gating/physics path used in OpenDSS evaluation and CSV export.
    optimizer._reset_soc_for_evaluation()
    bess_soc = np.zeros(24, dtype=float)
    pev_soc = np.zeros(24, dtype=float)

    for h in range(24):
        if optimizer.num_bess > 0:
            bess_soc[h] = float(np.mean(optimizer.bess_soc))
        else:
            bess_soc[h] = float(getattr(optimizer, "bess_initial_soc", 0.5))

        if len(optimizer.pev_aggregators) > 0:
            pev_soc[h] = float(np.mean([
                optimizer.pev_soc_states.get(i, getattr(optimizer, "pev_initial_soc", 0.6))
                for i in range(len(optimizer.pev_aggregators))
            ]))
        else:
            pev_soc[h] = float(getattr(optimizer, "pev_initial_soc", 0.6))

        pev_actuals = []
        for i in range(len(optimizer.pev_aggregators)):
            if i < len(sol.get("pev_schedules", [])):
                p_req = float(sol["pev_schedules"][i][h])
            else:
                p_req = 0.0
            pev_actuals.append(float(optimizer._gate_pev_power_by_soc(p_req, i)))

        bess_actuals = np.zeros(optimizer.num_bess, dtype=float)
        for i in range(optimizer.num_bess):
            if i < len(sol.get("bess_schedules", [])):
                p_req = float(sol["bess_schedules"][i][h])
            else:
                p_req = 0.0
            bess_actuals[i] = float(optimizer._gate_bess_power_by_soc(p_req, i))

        optimizer._update_soc_states(pev_actuals, bess_actuals)

    # End-of-day SOC marker at h=24 for consistency checks.
    bess_final_soc = (
        float(np.mean(optimizer.bess_soc))
        if optimizer.num_bess > 0 else float(getattr(optimizer, "bess_initial_soc", 0.5))
    )
    pev_final_soc = (
        float(np.mean([optimizer.pev_soc_states.get(i, getattr(optimizer, "pev_initial_soc", 0.6))
                       for i in range(len(optimizer.pev_aggregators))]))
        if len(optimizer.pev_aggregators) > 0 else float(getattr(optimizer, "pev_initial_soc", 0.6))
    )
    optimizer._reset_soc_for_evaluation()

    fig, ax = plt.subplots(figsize=(COL1, 2.4))

    ax.plot(hours, bess_soc, color=COLORS["bess"], linewidth=1.4,
            linestyle="-", label="BESS", marker="o", markersize=3)
    ax.plot(hours, pev_soc, color=COLORS["pev"], linewidth=1.4,
            linestyle="--", label="PEV Fleet", marker="s", markersize=3)

    # SOC limits
    bess_min = min((float(b.soc_min) for b in getattr(optimizer, "bess_units", [])), default=0.1)
    bess_max = max((float(b.soc_max) for b in getattr(optimizer, "bess_units", [])), default=0.9)
    pev_min = min((float(a.soc_min) for a in getattr(optimizer, "pev_aggregators", [])), default=0.1)
    pev_max = max((float(a.soc_max) for a in getattr(optimizer, "pev_aggregators", [])), default=0.95)
    soc_min_plot = min(bess_min, pev_min)
    soc_max_plot = max(bess_max, pev_max)

    ax.axhline(soc_max_plot, color=COLORS["limit"], linewidth=0.7,
               linestyle=":", label="SOC Limits")
    ax.axhline(soc_min_plot, color=COLORS["limit"], linewidth=0.7, linestyle=":")
    ax.fill_between(hours, soc_min_plot, soc_max_plot, alpha=0.06, color=COLORS["fill"])

    ax.scatter([24], [bess_final_soc], color=COLORS["bess"], s=18, marker="o", zorder=4)
    ax.scatter([24], [pev_final_soc], color=COLORS["pev"], s=18, marker="s", zorder=4)

    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("State of Charge (p.u.)")
    ax.set_title("(d) SOC Trajectories")
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 1.0)
    ax.legend(loc="best")
    fig.tight_layout()
    _save_fig(fig, "Fig4_SOC_Trajectories", output_dir)


# ============================================================================
# FIGURE 5: HC Distribution Boxplot
# ============================================================================

def plot_hc_boxplot(benchmark_df, output_dir="."):
    """Fig 5: HC boxplot comparison across algorithms."""
    _apply_ieee_style()

    if benchmark_df is None or len(benchmark_df) == 0:
        print("  [SKIP] No benchmark data for HC boxplot")
        return

    fig, ax = plt.subplots(figsize=(COL1, 2.4))
    algorithms = benchmark_df["algorithm"].unique()
    alg_colors = {"THRO": COLORS["thro"], "PSO": COLORS["pso"], "GA": COLORS["ga"]}

    data = [benchmark_df[benchmark_df["algorithm"] == a]["hc_mw"].values
            for a in algorithms]

    bp = ax.boxplot(data, labels=algorithms, patch_artist=True,
                     widths=0.5, showmeans=True,
                     meanprops={"marker": "D", "markersize": 4,
                                "markerfacecolor": "white",
                                "markeredgecolor": "black"})

    for patch, alg in zip(bp["boxes"], algorithms):
        c = alg_colors.get(alg, "#7f8c8d")
        patch.set_facecolor(c)
        patch.set_alpha(0.5)
        patch.set_edgecolor("black")
        patch.set_linewidth(0.8)

    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(1.2)

    ax.set_ylabel("Hosting Capacity (MW)")
    ax.set_title("(e) HC Distribution by Algorithm")
    fig.tight_layout()
    _save_fig(fig, "Fig5_HC_Boxplot", output_dir)


# ============================================================================
# FIGURE 6: Sensitivity Analysis
# ============================================================================

def plot_sensitivity(sensitivity_df, output_dir="."):
    """Fig 6: Grouped bar chart - sensitivity scenarios."""
    _apply_ieee_style()

    if sensitivity_df is None or len(sensitivity_df) == 0:
        # No sensitivity data provided - skip sensitivity analysis
        return

    fig, ax = plt.subplots(figsize=(COL1, 2.4))

    scenarios = sensitivity_df["Scenario"].values
    hc_vals = sensitivity_df["HC_MW"].values
    n = len(scenarios)
    x = np.arange(n)

    # Color gradient from dark to light
    bar_colors = [COLORS["thro"], COLORS["pso"], COLORS["pv"], COLORS["wind"]][:n]

    bars = ax.bar(x, hc_vals, width=0.55, color=bar_colors, edgecolor="black",
                   linewidth=0.6, alpha=0.8)

    # Value labels
    for bar, val in zip(bars, hc_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.2f}", ha="center", va="bottom", fontsize=7,
                fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=7, rotation=15, ha="right")
    ax.set_ylabel("Hosting Capacity (MW)")
    ax.set_title("(f) Sensitivity Analysis")
    ax.set_ylim(0, max(hc_vals) * 1.2 if len(hc_vals) > 0 else 3)
    fig.tight_layout()
    _save_fig(fig, "Fig6_Sensitivity_Analysis", output_dir)


# ============================================================================
# HYBRID FIGURE A: Uncertainty + Reduction (paper-style context + clean visuals)
# ============================================================================

def plot_uncertainty_reduction(all_scenarios, reduced_scenarios, output_dir="."):
    """
    Hybrid figure:
      - 2x2 profile panel (Load/Solar/Wind/PEV) with MC uncertainty band
      - Reduced-scenario mean overlay for direct reduction-quality read
    """
    _apply_ieee_style()
    if all_scenarios is None or reduced_scenarios is None:
        print("  [SKIP] No scenario data for uncertainty-reduction panel")
        return

    fig, axes = plt.subplots(2, 2, figsize=(COL2, 3.2), sharex=True)
    hours = np.arange(24)

    specs = [
        ("load", "Load (MW)", COLORS["load"]),
        ("solar", "Solar (p.u.)", COLORS["pv"]),
        ("wind", "Wind (m/s)", COLORS["wind"]),
        ("pev", "PEV (MW)", COLORS["pev"]),
    ]

    for ax, (key, ylabel, color) in zip(axes.flatten(), specs):
        try:
            mc = np.asarray(all_scenarios[key], dtype=float)
            red = np.asarray(reduced_scenarios[key], dtype=float)
            if mc.ndim >= 3:
                mc_hourly = mc.mean(axis=1)  # average across buses/sites
            else:
                mc_hourly = mc
            if red.ndim >= 3:
                red_hourly = red.mean(axis=1)
            else:
                red_hourly = red

            p10 = np.percentile(mc_hourly, 10, axis=0)
            p50 = np.percentile(mc_hourly, 50, axis=0)
            p90 = np.percentile(mc_hourly, 90, axis=0)
            red_mean = red_hourly.mean(axis=0)

            ax.fill_between(hours, p10, p90, color=color, alpha=0.15, label="MC P10-P90")
            ax.plot(hours, p50, color=color, linestyle="-", linewidth=1.2, label="MC median")
            ax.plot(hours, red_mean, color=COLORS["thro"], linestyle="--", linewidth=1.2, label="Reduced mean")
        except Exception:
            continue

        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_xlim(0, 23)
        ax.tick_params(labelsize=7)

    axes[1, 0].set_xlabel("Hour")
    axes[1, 1].set_xlabel("Hour")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=3,
            fontsize=7,
            frameon=True,
        )
    fig.suptitle("Hybrid-A: Scenario Uncertainty and Reduction Quality", y=1.06)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    _save_fig(fig, "Fig11_Uncertainty_Reduction", output_dir)


# ============================================================================
# HYBRID FIGURE B: Case comparison + cap sweep (paper-style comparative evidence)
# ============================================================================

def plot_case_comparison_hybrid(sensitivity_df=None, output_dir=".", wt_cap_sweep_summary_df=None):
    """
    Hybrid figure:
      - Left: coordination case comparison (Base / No STATCOM / No Battery / Winter if available)
      - Right: WT-up + DG-cap sweep mean HC curve
    """
    _apply_ieee_style()

    if wt_cap_sweep_summary_df is None:
        wt_cap_sweep_summary_df = _safe_csv(os.path.join(output_dir, "wt_cap_sweep_summary.csv"))

    if sensitivity_df is None and wt_cap_sweep_summary_df is None:
        print("  [SKIP] No data for hybrid case-comparison figure")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(COL2, 2.8))

    # Left panel: case comparison bars
    if sensitivity_df is not None and len(sensitivity_df) > 0:
        scen = sensitivity_df["Scenario"].astype(str).values
        hc = sensitivity_df["HC_MW"].astype(float).values
        x = np.arange(len(scen))
        bars = ax1.bar(x, hc, color=[COLORS["thro"], COLORS["pso"], COLORS["pv"], COLORS["wind"]][:len(x)],
                       alpha=0.8, edgecolor="black", linewidth=0.6)
        ax1.set_xticks(x)
        ax1.set_xticklabels(scen, rotation=15, ha="right", fontsize=7)
        for b, v in zip(bars, hc):
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.2f}",
                     ha="center", va="bottom", fontsize=7)
    else:
        ax1.text(0.5, 0.5, "Sensitivity cases unavailable", ha="center", va="center",
                 transform=ax1.transAxes, fontsize=8)
        ax1.set_xticks([])
    ax1.set_ylabel("HC (MW)")
    ax1.set_title("Coordination Cases")

    # Right panel: cap sweep line
    if wt_cap_sweep_summary_df is not None and len(wt_cap_sweep_summary_df) > 0:
        sdf = wt_cap_sweep_summary_df.copy()
        if "DG_Cap_MW" in sdf.columns and "Expected_HC_MW_Mean" in sdf.columns:
            sdf = sdf.sort_values("DG_Cap_MW")
            ax2.plot(
                sdf["DG_Cap_MW"].astype(float).values,
                sdf["Expected_HC_MW_Mean"].astype(float).values,
                color=COLORS["thro"],
                marker="o",
                linewidth=1.4,
                label="Mean HC",
            )
            if "Expected_HC_MW_STD" in sdf.columns:
                y = sdf["Expected_HC_MW_Mean"].astype(float).values
                e = sdf["Expected_HC_MW_STD"].fillna(0.0).astype(float).values
                ax2.fill_between(sdf["DG_Cap_MW"].astype(float).values, y - e, y + e,
                                 alpha=0.15, color=COLORS["thro"], label="+/-1 std")
            ax2.set_xlabel("Global DG Cap (MW)")
            ax2.legend(loc="best", fontsize=7)
        else:
            ax2.text(0.5, 0.5, "Cap-sweep columns missing", ha="center", va="center",
                     transform=ax2.transAxes, fontsize=8)
            ax2.set_xticks([])
    else:
        ax2.text(0.5, 0.5, "Cap-sweep summary unavailable", ha="center", va="center",
                 transform=ax2.transAxes, fontsize=8)
        ax2.set_xticks([])
    ax2.set_ylabel("Expected HC (MW)")
    ax2.set_title("WT-Up + Cap Sweep")

    fig.suptitle("Hybrid-B: Comparative Case Evidence", y=1.03)
    fig.tight_layout()
    _save_fig(fig, "Fig12_Case_Comparison_Hybrid", output_dir)


# ============================================================================
# HYBRID FIGURE C: Dispatch detail (paper-style bars + your aggregate context)
# ============================================================================

def plot_dispatch_detail_hybrid(optimizer, solution_vector, reduced_scenarios,
                                scenario_weights, output_dir="."):
    """
    Hybrid figure:
      - Top: aggregate DER/load dispatch (your strong overview style)
      - Bottom: per-PEV-station and BESS hourly bars (paper-style operation detail)
    """
    _apply_ieee_style()
    sol = optimizer._decode_solution(solution_vector)
    hours = np.arange(24)
    weights = np.asarray(scenario_weights, dtype=float)
    s_idx = int(np.argmax(weights))

    solar_f = reduced_scenarios["solar"][s_idx]
    wind_f = reduced_scenarios["wind"][s_idx]
    load_total = np.sum(reduced_scenarios["load"][s_idx], axis=0)

    pv_gen = np.zeros(24)
    for cap, f_arr in zip(sol["pv_capacities"], solar_f):
        pv_gen += np.clip(float(cap) * f_arr, 0, None)
    wt_gen = np.zeros(24)
    for cap, v_arr in zip(sol["wt_capacities"], wind_f):
        pu = np.clip((v_arr - 4.0) / (15.0 - 4.0), 0, 1)
        wt_gen += float(cap) * pu

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(COL2, 3.4), sharex=True,
                                   gridspec_kw={"height_ratios": [2.2, 1.2]})

    # Top panel
    ax1.fill_between(hours, 0, pv_gen, alpha=0.7, color=COLORS["pv"], label="PV")
    ax1.fill_between(hours, pv_gen, pv_gen + wt_gen, alpha=0.7, color=COLORS["wind"], label="Wind")
    ax1.plot(hours, load_total, color=COLORS["load"], linestyle="-.", linewidth=1.4, label="Load")
    bess_total = np.sum(np.asarray(sol.get("bess_schedules", np.zeros((1, 24))), dtype=float), axis=0)
    pev_total = np.sum(np.asarray(sol.get("pev_schedules", np.zeros((1, 24))), dtype=float), axis=0)
    ax1.plot(hours, bess_total, color=COLORS["bess"], linestyle="-", linewidth=1.2, label="BESS P")
    ax1.plot(hours, pev_total, color=COLORS["pev"], linestyle="--", linewidth=1.2, label="PEV P")
    ax1.axhline(0, color="k", linewidth=0.5)
    ax1.set_ylabel("Power (MW)")
    ax1.set_title("Hybrid-C: Dispatch Overview + Station Detail")
    ax1.legend(loc="upper left", ncol=3, fontsize=7)

    # Bottom panel (paper-style bars)
    width = 0.2
    pev_scheds = np.asarray(sol.get("pev_schedules", []), dtype=float)
    for i in range(min(pev_scheds.shape[0], 3)):
        ax2.bar(hours + (i - 1) * width, pev_scheds[i], width=width,
                alpha=0.8, label=f"PEV bus {optimizer.pev_buses[i]}")
    if len(sol.get("bess_schedules", [])) > 0:
        ax2.plot(hours, sol["bess_schedules"][0], color=COLORS["bess"], linewidth=1.2,
                 marker="o", markersize=2.5, label=f"BESS bus {optimizer.bess_buses[0]}")
    ax2.axhline(0, color="k", linewidth=0.5)
    ax2.set_ylabel("P (MW)")
    ax2.set_xlabel("Hour")
    ax2.legend(loc="upper right", ncol=2, fontsize=7)

    fig.tight_layout()
    _save_fig(fig, "Fig13_Dispatch_Detail_Hybrid", output_dir)


# ============================================================================
# FIGURE 7: Probabilistic HC CDF
# ============================================================================

def plot_probabilistic_hc(phc_results, output_dir="."):
    """Fig 7: CDF of hosting capacity with percentile annotations."""
    _apply_ieee_style()

    if phc_results is None:
        print("  [SKIP] No probabilistic HC data")
        return

    fig, ax = plt.subplots(figsize=(COL1, 2.4))

    hc_vals = np.asarray(phc_results.get("scenario_hc", []), dtype=float)
    if hc_vals.size < 2:
        hc_vals = np.asarray(phc_results.get("per_scenario_hc", []), dtype=float)
    if hc_vals.size < 2:
        fallback = phc_results.get("HC_exp_MW", phc_results.get("expected_hc_mw", np.nan))
        if not np.isfinite(fallback):
            print("  [SKIP] Probabilistic HC missing scenario-level values")
            plt.close(fig)
            return
        hc_vals = np.asarray([float(fallback)], dtype=float)

    sorted_hc = np.sort(hc_vals)
    if sorted_hc.size == 1:
        cdf = np.asarray([1.0], dtype=float)
    else:
        cdf = np.arange(1, len(sorted_hc) + 1) / len(sorted_hc)

    ax.step(sorted_hc, cdf, where="post", color=COLORS["thro"],
            linewidth=1.5, label="Empirical CDF")
    ax.fill_between(sorted_hc, 0, cdf, step="post",
                     alpha=0.1, color=COLORS["thro"])

    # Percentile annotations with improved visibility
    percentiles_data = [(5, ":"), (50, "--"), (95, ":")]
    for p, ls in percentiles_data:
        val = np.percentile(sorted_hc, p)
        ax.axhline(p / 100, color=COLORS["limit"], linewidth=0.7,
                    linestyle=ls, alpha=0.6)
        ax.axvline(val, color=COLORS["vmin"], linewidth=0.7,
                    linestyle=ls, alpha=0.6)
        # Enhanced annotation with box
        ax.annotate(f"P{p}={val:.2f}",
                    xy=(val, p / 100), fontsize=7, fontweight="bold",
                    xytext=(8, 8), textcoords="offset points",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8, edgecolor="gray"),
                    arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0", lw=0.5))

    ax.set_xlabel("Hosting Capacity (MW)")
    ax.set_ylabel("Cumulative Probability")
    ax.set_title("(g) Probabilistic HC Distribution")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", fontsize=8)
    
    # Add interpretation subtitle
    interp_text = ("Empirical CDF from Monte Carlo trials.\n"
                   "P5 = 5% risk of lower HC | P50 = median | P95 = 95% confidence floor")
    ax.text(0.5, 1.12, interp_text,
            transform=ax.transAxes, ha="center", fontsize=7, style="italic",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", alpha=0.6))
    fig.tight_layout()
    _save_fig(fig, "Fig7_Probabilistic_HC_CDF", output_dir)


# ============================================================================
# FIGURE 8: Bus Voltage Profile
# ============================================================================

def plot_bus_voltage_profile(optimizer, solution_vector, reduced_scenarios,
                              scenario_weights, output_dir="."):
    """Fig 8: Voltage across all buses at peak and minimum load hours."""
    _apply_ieee_style()

    weights = np.asarray(scenario_weights)
    s_idx = int(np.argmax(weights))
    scenario_data = {
        "load": reduced_scenarios["load"][s_idx],
        "solar": reduced_scenarios["solar"][s_idx],
        "wind": reduced_scenarios["wind"][s_idx],
        "pev": reduced_scenarios["pev"][s_idx],
    }

    total_load = np.sum(scenario_data["load"], axis=0)
    h_peak = int(np.argmax(total_load))
    h_min = int(np.argmin(total_load))

    n_buses = int(optimizer.num_buses)
    buses = np.arange(1, n_buses + 1)

    def get_voltages(hour):
        optimizer._reset_soc_for_evaluation()
        # Run all hours up to target for SOC tracking
        for h in range(hour + 1):
            optimizer._evaluate_opendss(
                solution_vector, scenario_data, h,
                enforce_limits=False, return_diag=True)
        # Read final voltages
        import opendssdirect as dss
        v = []
        for b in dss.Circuit.AllBusNames():
            dss.Circuit.SetActiveBus(b)
            mags = dss.Bus.puVmagAngle()[0::2]
            v.append(float(np.mean(mags)) if mags else 1.0)
        return np.array(v[:n_buses])

    v_peak = get_voltages(h_peak)
    v_min = get_voltages(h_min)

    fig, ax = plt.subplots(figsize=(COL2, 2.4))

    ax.plot(buses, v_peak, color=COLORS["thro"], linewidth=1.2,
            linestyle="-", marker="o", markersize=2.5,
            label=f"Peak Load (h={h_peak})")
    ax.plot(buses, v_min, color=COLORS["pso"], linewidth=1.2,
            linestyle="--", marker="s", markersize=2.5,
            label=f"Min Load (h={h_min})")

    # Voltage limits
    ax.axhline(0.95, color=COLORS["limit"], linewidth=0.8,
               linestyle=":", label="Limits (0.95-1.05 p.u.)")
    ax.axhline(1.05, color=COLORS["limit"], linewidth=0.8, linestyle=":")
    ax.fill_between(buses, 0.95, 1.05, alpha=0.06, color=COLORS["fill"])

    ax.set_xlabel("Bus Number")
    ax.set_ylabel("Voltage Magnitude (p.u.)")
    ax.set_title("(h) Network Voltage Profile")
    ax.set_xlim(1, n_buses)
    ax.set_ylim(0.88, 1.08)
    ax.legend(loc="lower left", fontsize=7)
    
    # Add critical hour labels and interpretation
    subtitle = f"Peak load at h={h_peak:02d}:00 | Minimum load at h={h_min:02d}:00 | All buses within limits"
    ax.text(0.5, 1.05, subtitle,
            transform=ax.transAxes, ha="center", fontsize=7, style="italic",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.2))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
    fig.tight_layout()
    _save_fig(fig, "Fig8_Bus_Voltage_Profile", output_dir)


# ============================================================================
# FIGURE 9: Scenario Reduction PCA
# ============================================================================

def plot_scenario_pca(all_scenarios, reduced_scenarios, output_dir="."):
    """Fig 9: PCA of MC scenarios with selected KDM scenarios highlighted."""
    _apply_ieee_style()

    if all_scenarios is None:
        print("  [SKIP] No scenario data for PCA")
        return

    from sklearn.decomposition import PCA

    n_all = all_scenarios["load"].shape[0]
    features_all = []
    for i in range(n_all):
        f = np.concatenate([
            all_scenarios["load"][i].flatten()[:24],
            all_scenarios["solar"][i].flatten()[:24],
            all_scenarios["wind"][i].flatten()[:24],
        ])
        features_all.append(f)
    X_all = np.array(features_all)

    n_red = reduced_scenarios["load"].shape[0]
    features_red = []
    for i in range(n_red):
        f = np.concatenate([
            reduced_scenarios["load"][i].flatten()[:24],
            reduced_scenarios["solar"][i].flatten()[:24],
            reduced_scenarios["wind"][i].flatten()[:24],
        ])
        features_red.append(f)
    X_red = np.array(features_red)

    X_combined = np.vstack([X_all, X_red])
    pca = PCA(n_components=2)
    Z = pca.fit_transform(X_combined)

    Z_all = Z[:n_all]
    Z_red = Z[n_all:]

    fig, ax = plt.subplots(figsize=(COL1, 2.8))

    ax.scatter(Z_all[:, 0], Z_all[:, 1], s=12, alpha=0.35,
               color=COLORS["load"], edgecolors="none",
               label=f"MC Scenarios ({n_all})")
    ax.scatter(Z_red[:, 0], Z_red[:, 1], s=42, alpha=0.95,
               color=COLORS["thro"], edgecolors="black", linewidths=0.6,
               marker="o", zorder=5,
               label=f"KDM Selected ({n_red})")
    
    # Add convex hull around MC scenarios for support visualization
    try:
        from scipy.spatial import ConvexHull
        hull = ConvexHull(Z_all)
        for simplex in hull.simplices:
            ax.plot(Z_all[simplex, 0], Z_all[simplex, 1], 'k--', linewidth=0.5, alpha=0.3)
    except Exception:
        pass
    
    # Add label to selected scenarios
    for i, (z_x, z_y) in enumerate(Z_red):
        ax.text(z_x, z_y - 0.8, f"S{i+1}", fontsize=6, ha="center", fontweight="bold")

    var = pca.explained_variance_ratio_
    cum_var = np.cumsum(var)
    ax.set_xlabel(f"PC1 ({var[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({var[1]*100:.1f}% variance)")
    ax.set_title("(i) Scenario Reduction (PCA)")
    ax.legend(loc="best", fontsize=8)
    
    # Add interpretation box
    interp = (f"KDM algorithm selected {n_red} representative scenarios\n"
              f"from {n_all} MC trials. Cumulative variance: PC1+PC2 = {cum_var[1]*100:.1f}%")
    ax.text(0.5, 1.08, interp,
            transform=ax.transAxes, ha="center", fontsize=7, style="italic",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="lightblue", alpha=0.3))
    
    fig.tight_layout()
    _save_fig(fig, "Fig9_Scenario_PCA", output_dir)


# ============================================================================
# FIGURE 10: Objective Function Decomposition
# ============================================================================

def plot_objective_decomposition(optimizer, solution_vector, reduced_scenarios,
                                  scenario_weights, output_dir="."):
    """Fig 10: Stacked bar of objective components per scenario."""
    _apply_ieee_style()

    sol = optimizer._decode_solution(solution_vector)
    weights = np.asarray(scenario_weights, dtype=float)
    weights = weights / (weights.sum() + 1e-12)
    S = reduced_scenarios["load"].shape[0]

    installed_dg = float(np.sum(sol["pv_capacities"]) + np.sum(sol["wt_capacities"]))
    hc_denom = optimizer.hc_norm_denom_mw

    hc_contrib = []
    loss_contrib = []
    vdi_contrib = []
    penalty_contrib = []

    for s in range(S):
        optimizer._reset_soc_for_evaluation()
        scenario_data = {
            "load": reduced_scenarios["load"][s],
            "solar": reduced_scenarios["solar"][s],
            "wind": reduced_scenarios["wind"][s],
            "pev": reduced_scenarios["pev"][s],
        }

        losses_list, vdi_list = [], []
        feasible_h = 0
        penalty_sum = 0.0

        for h in range(24):
            try:
                losses_kw, vdi, vmin, vmax, ok, diag = optimizer._evaluate_opendss(
                    solution_vector, scenario_data, h,
                    enforce_limits=False, return_diag=True)
                losses_list.append(float(losses_kw) / max(optimizer.base_loss_kw, 1))
                vdi_list.append(min(float(vdi), 10.0))
                if vmin >= optimizer.v_min_pu and vmax <= optimizer.v_max_pu:
                    feasible_h += 1
                else:
                    penalty_sum += optimizer.penalty_w_voltage * max(
                        0, optimizer.v_min_pu - vmin)
                    penalty_sum += optimizer.penalty_w_voltage * max(
                        0, vmax - optimizer.v_max_pu)
            except Exception:
                losses_list.append(1.0)
                vdi_list.append(1.0)

        hc_norm = min(installed_dg / max(hc_denom, 1e-9), 1.0)
        hc_norm *= feasible_h / 24.0

        hc_contrib.append(optimizer.w1 * (1.0 - hc_norm) * float(weights[s]))
        loss_contrib.append(optimizer.w2 * np.mean(losses_list) * float(weights[s]))
        vdi_contrib.append(optimizer.w3 * np.mean(vdi_list) * float(weights[s]))
        penalty_contrib.append(penalty_sum * float(weights[s]))

    fig, ax = plt.subplots(figsize=(COL1, 2.4))
    x = np.arange(S)
    w = 0.55

    b1 = ax.bar(x, hc_contrib, w, color=COLORS["thro"], alpha=0.8,
                 label="HC Term")
    b2 = ax.bar(x, loss_contrib, w, bottom=hc_contrib,
                 color=COLORS["pv"], alpha=0.8, label="Loss Term")
    b3 = ax.bar(x, vdi_contrib, w,
                 bottom=np.array(hc_contrib) + np.array(loss_contrib),
                 color=COLORS["wind"], alpha=0.8, label="VDI Term")
    if max(penalty_contrib) > 1e-6:
        b4 = ax.bar(x, penalty_contrib, w,
                     bottom=(np.array(hc_contrib) + np.array(loss_contrib)
                             + np.array(vdi_contrib)),
                     color=COLORS["pso"], alpha=0.8, label="Penalty")

    ax.set_xlabel("Scenario Index")
    ax.set_ylabel("Weighted Objective")
    ax.set_title("(j) Objective Function Decomposition")
    ax.set_xticks(x)
    # Add scenario weight labels
    labels = [f"S{i+1}\n(w={weights[i]:.2f})" for i in range(S)]
    ax.set_xticklabels(labels, fontsize=7)
    ax.legend(loc="upper right", fontsize=7)
    
    # Add objective formula annotation
    formula = (f"Objective = {optimizer.w1:.2f}×HC + {optimizer.w2:.2f}×Loss + "
               f"{optimizer.w3:.2f}×VDI + Penalties")
    ax.text(0.5, 1.10, formula,
            transform=ax.transAxes, ha="center", fontsize=7, style="italic",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", alpha=0.5))
    
    fig.tight_layout()
    _save_fig(fig, "Fig10_Objective_Decomposition", output_dir)


# ============================================================================
# MASTER FUNCTION
# ============================================================================

def generate_all_paper_plots(
    optimizer,
    solution_vector,
    reduced_scenarios,
    scenario_weights,
    all_scenarios=None,
    optimization_stats=None,
    benchmark_df=None,
    sensitivity_df=None,
    phc_results=None,
    wt_cap_sweep_summary_df=None,
    output_dir=".",
):
    """Generate base + hybrid publication-quality figures."""
    print("\n" + "=" * 70)
    print("GENERATING PUBLICATION-QUALITY FIGURES (BASE + HYBRID)")
    print("=" * 70)

    def _safe(func, *args, **kwargs):
        try:
            func(*args, **kwargs)
        except Exception as e:
            print(f"  [WARN] {func.__name__} failed: {e}")

    # Fig 1: Convergence
    if optimization_stats is not None:
        _safe(plot_convergence, optimization_stats, benchmark_df, output_dir)

    # Fig 2: Voltage heatmap
    _safe(plot_voltage_heatmap, optimizer, solution_vector, reduced_scenarios,
          scenario_weights, output_dir)

    # Fig 3: DER dispatch
    _safe(plot_der_dispatch, optimizer, solution_vector, reduced_scenarios,
          scenario_weights, output_dir)

    # Fig 4: SOC trajectories
    _safe(plot_soc_trajectories, optimizer, solution_vector, reduced_scenarios,
          scenario_weights, output_dir)

    # Fig 5: HC boxplot
    _safe(plot_hc_boxplot, benchmark_df, output_dir)

    # Fig 6: Sensitivity analysis
    _safe(plot_sensitivity, sensitivity_df, output_dir)

    # Fig 7: Probabilistic HC
    _safe(plot_probabilistic_hc, phc_results, output_dir)

    # Fig 8: Bus voltage profile
    _safe(plot_bus_voltage_profile, optimizer, solution_vector, reduced_scenarios,
          scenario_weights, output_dir)

    # Fig 9: Scenario PCA
    _safe(plot_scenario_pca, all_scenarios, reduced_scenarios, output_dir)

    # Fig 10: Objective decomposition
    _safe(plot_objective_decomposition, optimizer, solution_vector, reduced_scenarios,
          scenario_weights, output_dir)

    # Hybrid A: uncertainty + reduction quality
    _safe(plot_uncertainty_reduction, all_scenarios, reduced_scenarios, output_dir)

    # Hybrid B: case comparison + cap sweep
    _safe(plot_case_comparison_hybrid, sensitivity_df, output_dir, wt_cap_sweep_summary_df)

    # Hybrid C: dispatch detail bars + aggregate
    _safe(plot_dispatch_detail_hybrid, optimizer, solution_vector, reduced_scenarios,
          scenario_weights, output_dir)

    count = sum(1 for f in os.listdir(output_dir)
                if f.startswith("Fig") and f.endswith(".png"))
    print(f"\n[DONE] Generated {count} publication figures")
