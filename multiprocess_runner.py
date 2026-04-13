"""
Parallel Multi-Seed Hosting Capacity Optimization Runner

This module provides convenient functions for running the hosting capacity
optimization across multiple random seeds in parallel, leveraging multi-core CPUs
to reduce wall-clock time from ~70 hours to ~8 hours on an 8-core machine.

Key features:
- Independent optimizer instances per seed (no shared state)
- Automatic result aggregation across seeds
- Progress monitoring per seed
"""

import numpy as np
import multiprocessing as mp
from functools import partial
import time
from copy import deepcopy


def run_optimization_seed(
    seed,
    workflow_class,
    config,
    num_scenarios,
    reduced_scenarios,
    population_size,
    max_iterations,
    algorithm,
    network_name="IEEE33",
    num_buses=33,
    hours=24,
):
    """
    Run a single optimization with a specific seed.
    
    This is designed to run in a separate process. Each process gets its own
    optimizer instance, DSS instance, and surrogate model (no shared state).
    
    Parameters
    ----------
    seed : int
        Random seed for this run
    workflow_class : class
        The CompleteWorkflowDemo class
    config : dict
        Configuration dictionary (copied per seed)
    num_scenarios : int
        Number of Monte Carlo scenarios
    reduced_scenarios : dict
        Pre-computed reduced scenarios (shared across seeds)
    population_size : int
        THRO population size
    max_iterations : int
        THRO max iterations
    algorithm : str
        Optimization algorithm ('thro', 'pso', 'ga')
    network_name : str
        Network name (default: IEEE33)
    num_buses : int
        Number of buses (default: 33)
    hours : int
        Number of hours in simulation (default: 24)
    
    Returns
    -------
    dict
        Results: {'seed': int, 'best_x': array, 'best_f': float, 'stats': dict, 'time': float}
    """
    t0 = time.time()
    try:
        # Create fresh workflow instance for this seed (isolates state)
        config_copy = deepcopy(config)
        workflow = workflow_class(
            network_name=network_name,
            num_buses=num_buses,
            hours=hours,
            config=config_copy
        )
        
        # Prepare weights from reduced_scenarios
        weights = np.ones(len(reduced_scenarios['load'])) / len(reduced_scenarios['load'])
        
        # Use reduced_scenarios directly (shared, deterministic)
        # Unique seed controls THRO randomness
        optimizer, best_x, best_f, opt_stats = workflow.run_optimization(
            reduced_scenarios,
            weights=weights,  # Equal weights for reduced scenarios
            population_size=population_size,
            max_iterations=max_iterations,
            algorithm=algorithm,
            seed=seed,
            verbose=False,  # Suppress per-seed output in parallel mode
        )
        
        elapsed = time.time() - t0
        return {
            'seed': seed,
            'best_x': best_x,
            'best_f': best_f,
            'stats': opt_stats,
            'time': elapsed,
            'success': True,
        }
    except Exception as e:
        import traceback
        elapsed = time.time() - t0
        error_msg = f"{type(e).__name__}: {str(e)}"
        try:
            error_msg += f"\n{traceback.format_exc()}"
        except:
            pass
        return {
            'seed': seed,
            'best_x': None,
            'best_f': np.inf,
            'stats': None,
            'time': elapsed,
            'success': False,
            'error': error_msg,
        }


def run_parallel_optimization(
    workflow,
    num_scenarios,
    reduced_scenarios,
    population_size,
    max_iterations,
    algorithm="thro",
    num_seeds=8,
    num_workers=None,
    verbose=True,
):
    """
    Run optimization across multiple random seeds in parallel.
    
    Parameters
    ----------
    workflow : CompleteWorkflowDemo
        Workflow instance (used for config, not modified)
    num_scenarios : int
        Number of Monte Carlo scenarios
    reduced_scenarios : dict
        Pre-computed reduced scenarios (deterministic, shared)
    population_size : int
        THRO population size
    max_iterations : int
        THRO max iterations
    algorithm : str
        Optimization algorithm
    num_seeds : int, default=8
        Number of parallel seeds to run
    num_workers : int, optional
        Number of worker processes (default: CPU count)
    verbose : bool, default=True
        Print progress information
    
    Returns
    -------
    dict
        Aggregated results: {
            'best_seed': int,
            'best_x': array,
            'best_f': float,
            'all_results': list of dicts,
            'ensemble_mean_f': float,
            'ensemble_std_f': float,
            'total_time': float,
        }
    """
    if num_workers is None:
        num_workers = min(num_seeds, mp.cpu_count())
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"PARALLEL OPTIMIZATION: {num_seeds} seeds × {num_workers} workers")
        print(f"Expected wall-clock time: ~{max_iterations * 30 / num_workers / 60:.0f} minutes")
        print(f"{'='*70}\n")
    
    # Seed generation: start from 42, increment by 1
    seeds = [42 + i for i in range(num_seeds)]
    
    # Extract workflow parameters (needed for spawning new instances)
    workflow_network_name = getattr(workflow, 'network_name', 'IEEE33')
    workflow_num_buses = getattr(workflow, 'num_buses', 33)
    workflow_hours = getattr(workflow, 'hours', 24)
    
    # Prepare work items
    work_items = [
        (
            seed,
            type(workflow),  # Pass class, not instance (picklable)
            workflow.config,
            num_scenarios,
            reduced_scenarios,
            population_size,
            max_iterations,
            algorithm,
            workflow_network_name,
            workflow_num_buses,
            workflow_hours,
        )
        for seed in seeds
    ]
    
    # Execute in parallel
    t0 = time.time()
    with mp.Pool(num_workers) as pool:
        all_results = pool.starmap(run_optimization_seed, work_items)
    total_time = time.time() - t0
    
    # Aggregate results
    successful = [r for r in all_results if r['success']]
    failed = [r for r in all_results if not r['success']]
    fitness_values = [r['best_f'] for r in successful]
    
    if not successful:
        print(f"\n{'='*70}")
        print(f"ERROR: ALL SEEDS FAILED!")
        print(f"{'='*70}")
        if failed:
            print(f"\nError details ({len(failed)} failures):\n")
            for r in failed[:2]:  # Show first 2 errors
                print(f"Seed {r['seed']}:")
                print(f"  {r.get('error', 'Unknown error')[:500]}")
                print()
        print("This usually means:")
        print("  • On Windows/Jupyter: multiprocessing.Pool has issues with pickling")
        print("  • Solution: Use the sequential fallback (num_seeds=1, num_workers=1)")
        print("  • The notebook automatically falls back to sequential execution")
        raise RuntimeError(f"All {num_seeds} parallel seeds failed!")
    
    best_result = min(successful, key=lambda r: r['best_f'])
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"PARALLEL OPTIMIZATION COMPLETE")
        print(f"{'='*70}")
        print(f"\nResults Summary:")
        print(f"  ✓ Successful: {len(successful)}/{num_seeds}")
        print(f"  Best seed: {best_result['seed']} (fitness: {best_result['best_f']:.4f})")
        print(f"  Mean fitness: {np.mean(fitness_values):.4f} ± {np.std(fitness_values):.4f}")
        print(f"  Total wall-clock time: {total_time/3600:.1f} hours")
        print(f"  Time per seed: {summarize_times(all_results)}")
        print()
    
    return {
        'best_seed': best_result['seed'],
        'best_x': best_result['best_x'],
        'best_f': best_result['best_f'],
        'all_results': all_results,
        'ensemble_mean_f': np.mean(fitness_values),
        'ensemble_std_f': np.std(fitness_values),
        'total_time': total_time,
    }


def summarize_times(results):
    """Format time summary for display."""
    times = [r['time'] for r in results if r['success']]
    if not times:
        return "N/A"
    return f"{np.mean(times)/60:.1f} ± {np.std(times)/60:.1f} min"


# ============================================================
# Integration: Call from notebook
# ============================================================

def run_workflow_parallel(
    workflow,
    config,
    num_scenarios=1000,
    reduced_scenarios_count=10,
    population_size=30,
    max_iterations=100,
    algorithm="thro",
    num_seeds=8,
    num_workers=None,
):
    """
    Convenience function for notebook integration.
    
    Usage in notebook:
    ---
    from multiprocess_runner import run_workflow_parallel
    
    parallel_results = run_workflow_parallel(
        workflow=workflow,
        config=RUN_CONFIG,
        num_scenarios=1000,
        reduced_scenarios_count=10,
        population_size=30,
        max_iterations=100,
        num_seeds=8,
        num_workers=8,  # Or None for auto-detect
    )
    
    best_x = parallel_results['best_x']
    best_f = parallel_results['best_f']
    ---
    """
    # Re-compute reduced scenarios (deterministic, shared across seeds)
    reduced_scenarios, weights, _ = workflow.prepare_optimization_inputs(
        num_scenarios=num_scenarios,
        reduced_scenarios=reduced_scenarios_count,
    )
    
    # Run in parallel
    parallel_results = run_parallel_optimization(
        workflow=workflow,
        num_scenarios=num_scenarios,
        reduced_scenarios=reduced_scenarios,
        population_size=population_size,
        max_iterations=max_iterations,
        algorithm=algorithm,
        num_seeds=num_seeds,
        num_workers=num_workers,
        verbose=True,
    )
    
    return parallel_results
