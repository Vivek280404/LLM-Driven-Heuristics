import os
import sys

from config_and_data import TTPInstance
from algorithm import HGSADC_BRKGA_TTP
from utils import (
    get_bks, 
    get_instance_files, 
    init_results_csv, 
    append_result,
    save_solution_file,
    validate_solution
)


def run_experiments(instance_root, bks_csv, output_dir="results", max_iterations=5000):
    """
    Args:
        instance_root: Root directory containing .ttp instance files
        bks_csv: Path to CSV file containing best known solutions
        output_dir: Directory for output files
        max_iterations: Maximum iterations per instance
    """
    results = []
    filenames = get_instance_files(instance_root)

    csv_path = init_results_csv(output_dir)

    print(f"\n{'='*70}")
    print("HGSADC-BRKGA TTP SOLVER")
    print(f"Testing on {len(filenames)} instances")
    print(f"Output directory: {output_dir}")
    print(f"{'='*70}\n")

    for i, fname in enumerate(filenames, 1):
        try:
            # Load instance
            instance = TTPInstance(fname)
            bks_val = get_bks(fname, bks_csv)

            # Run algorithm
            solver = HGSADC_BRKGA_TTP(instance)
            _, best_score, elapsed = solver.evolve(max_iterations=max_iterations)

            best = solver.best_solution

            # Validate solution
            valid = True
            try:
                report = validate_solution(instance, best, solver.bias_vector)
                print("[VALIDATION PASSED]")
                print(f"  Profit: {report['profit']:.2f}")
                print(f"  Weight: {report['weight']:.2f}/{instance.capacity}")
                print(f"  Fitness: {report['fitness']:.2f}")
            except Exception as e:
                valid = False
                print(f"[VALIDATION FAILED] {instance.name}: {e}")

            # Save detailed solution file
            try:
                solution_file = save_solution_file(
                    instance, 
                    best, 
                    best_score, 
                    elapsed,
                    out_dir=os.path.join(output_dir, "solutions")
                )
                print(f"[SOLUTION SAVED] {solution_file}")
            except Exception as e:
                print(f"[WARNING] Could not save solution file: {e}")

            # Record result
            r = {
                'name': instance.name,
                'score': best_score,
                'bks': bks_val,
                'time': elapsed,
                'validity': valid
            }

            results.append(r)
            append_result(csv_path, r)

            print(f"[LOGGED] {i}/{len(filenames)} → {instance.name}")
            print()

        except Exception as e:
            print(f"[ERROR] {fname}: {e}")
            import traceback
            traceback.print_exc()
            print()

    print(f"\n[FINISHED] All instances completed")
    print(f"[CSV SAVED] {csv_path}")

    return results


def run_single_instance(instance_path, bks_csv=None, output_dir="results", max_iterations=5000):
    """Run HGSADC-BRKGA-TTP on a single instance"""
    print(f"\n{'='*70}")
    print("HGSADC-BRKGA TTP SOLVER - SINGLE INSTANCE")
    print(f"Instance: {os.path.basename(instance_path)}")
    print(f"{'='*70}\n")

    instance = TTPInstance(instance_path)
    bks_val = get_bks(instance_path, bks_csv) if bks_csv else None

    solver = HGSADC_BRKGA_TTP(instance)
    _, best_score, elapsed = solver.evolve(max_iterations=max_iterations)

    best = solver.best_solution

    # Validate
    valid = True
    try:
        report = validate_solution(instance, best, solver.bias_vector)
        print("[VALIDATION PASSED]")
        print(f"  Profit: {report['profit']:.2f}")
        print(f"  Weight: {report['weight']:.2f}/{instance.capacity}")
        print(f"  Fitness: {report['fitness']:.2f}")
    except Exception as e:
        valid = False
        print(f"[VALIDATION FAILED]: {e}")

    # Save solution
    try:
        solution_file = save_solution_file(
            instance, 
            best, 
            best_score, 
            elapsed,
            out_dir=os.path.join(output_dir, "solutions")
        )
        print(f"\n[SOLUTION SAVED] {solution_file}")
    except Exception as e:
        print(f"\n[WARNING] Could not save solution file: {e}")

    # Print summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print(f"Instance: {instance.name}")
    print(f"Objective: {best_score:.2f}")
    if bks_val:
        gap = (bks_val - best_score) / bks_val * 100
        print(f"BKS: {bks_val:.2f}")
        print(f"Gap: {gap:.4f}%")
    print(f"Runtime: {elapsed:.2f} seconds")
    print(f"Valid: {valid}")
    print(f"{'='*70}\n")

    return {
        'name': instance.name,
        'score': best_score,
        'bks': bks_val,
        'time': elapsed,
        'validity': valid
    }


if __name__ == "__main__":
    # ========================================================================
    # CONFIGURATION - UPDATE THESE PATHS
    # ========================================================================
    
    INSTANCE_ROOT = r"E:\iit k\Projects\LLM heuristics GA\instances\city100"          # Your instances folder
    BKS_CSV = r"E:\iit k\Projects\LLM heuristics GA\bks_instances.csv"                # Your BKS file
    OUTPUT_DIR = r"E:\iit k\Projects\LLM heuristics GA\results"
    
    # ========================================================================
    # RUN EXPERIMENTS
    # ========================================================================
    
    # Option 1: Run on all instances in directory
    results = run_experiments(
        instance_root=INSTANCE_ROOT,
        bks_csv=BKS_CSV,
        output_dir=OUTPUT_DIR,
        max_iterations=5000
    )
    
    print("\n[DONE] All experiments completed!")
    
    # ========================================================================
    # Option 2: Run on single instance (uncomment to use)
    # ========================================================================
    
    # result = run_single_instance(
    #     instance_path="instances/a280_n279_bounded-strongly-corr_01.ttp",
    #     bks_csv=BKS_CSV,
    #     output_dir=OUTPUT_DIR,
    #     max_iterations=5000
    # )
