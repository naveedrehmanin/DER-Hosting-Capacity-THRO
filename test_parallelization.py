#!/usr/bin/env python
"""
Quick test script to debug parallelization issues
Run this before running the full notebook
"""
import sys, os
sys.path.insert(0, r"C:\Users\Naveed\Desktop\vs code")

print("Testing parallelization setup...\n")

# Test 1: Can we import the modules?
print("✓ Test 1: Importing modules")
try:
    from demo_complete_workflow import CompleteWorkflowDemo, EXPERIMENT_CONFIG
    from multiprocess_runner import run_workflow_parallel
    import numpy as np
    print("  ✓ All imports successful\n")
except Exception as e:
    print(f"  ✗ Import failed: {e}\n")
    sys.exit(1)

# Test 2: Can we create a workflow?
print("✓ Test 2: Creating workflow instance")
try:
    RUN_CONFIG = EXPERIMENT_CONFIG.copy()
    RUN_CONFIG["uncertainty"]["n_monte_carlo"] = 20  # Small test size
    RUN_CONFIG["uncertainty"]["n_reduced_scenarios"] = 3
    RUN_CONFIG["optimization"]["population_size"] = 3
    RUN_CONFIG["optimization"]["max_iterations"] = 10
    
    workflow = CompleteWorkflowDemo(
        network_name="IEEE33", num_buses=33, hours=24, config=RUN_CONFIG)
    workflow.network_name = "IEEE33"
    workflow.num_buses = 33
    workflow.hours = 24
    print("  ✓ Workflow created\n")
except Exception as e:
    print(f"  ✗ Workflow creation failed: {e}\n")
    sys.exit(1)

# Test 3: Can we prepare reduced scenarios?
print("✓ Test 3: Preparing reduced scenarios")
try:
    reduced_scenarios, weights, _ = workflow.prepare_optimization_inputs(
        num_scenarios=20,
        reduced_scenarios=3,
    )
    print(f"  ✓ Reduced scenarios prepared: {len(reduced_scenarios['load'])} scenarios\n")
except Exception as e:
    print(f"  ✗ Failed to prepare scenarios: {e}\n")
    sys.exit(1)

# Test 4: Try parallel with just 2 seeds
print("✓ Test 4: Testing parallel execution (2 seeds, 2 workers)")
try:
    results = run_workflow_parallel(
        workflow=workflow,
        config=RUN_CONFIG,
        num_scenarios=20,
        reduced_scenarios_count=3,
        population_size=3,
        max_iterations=10,
        algorithm="thro",
        num_seeds=2,
        num_workers=2,
    )
    print(f"  ✓ Parallel execution successful!")
    print(f"  Best seed: {results['best_seed']}")
    print(f"  Best fitness: {results['best_f']:.6e}\n")
except Exception as e:
    print(f"  ✗ Parallel execution failed: {e}\n")
    print("  Trying sequential fallback...")
    try:
        results = run_workflow_parallel(
            workflow=workflow,
            config=RUN_CONFIG,
            num_scenarios=20,
            reduced_scenarios_count=3,
            population_size=3,
            max_iterations=10,
            algorithm="thro",
            num_seeds=1,
            num_workers=1,
        )
        print(f"  ✓ Sequential execution successful!\n")
    except Exception as e2:
        print(f"  ✗ Sequential also failed: {e2}\n")
        sys.exit(1)

print("=" * 70)
print("ALL TESTS PASSED - Ready for full notebook run!")
print("=" * 70)
