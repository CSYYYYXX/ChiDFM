"""
Calculate FCD metrics using official MOSES package.
Run in moses conda environment:
    conda activate moses
    python scripts/calc_fcd_moses.py --gen_file eval_results/eval_moses/generated_smiles.txt
"""

import argparse
import moses


def main():
    parser = argparse.ArgumentParser(description="Calculate FCD using official MOSES package")
    parser.add_argument("--gen_file", type=str, required=True,
                        help="Path to generated SMILES file (one SMILES per line)")
    parser.add_argument("--dataset", type=str, default="moses",
                        help="MOSES dataset split to use as reference (default: moses)")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Device for FCD computation (default: cuda:0)")
    parser.add_argument("--n_jobs", type=int, default=1,
                        help="Number of parallel jobs for metrics computation")
    args = parser.parse_args()

    # Load generated SMILES
    with open(args.gen_file, "r") as f:
        gen_smiles = [line.strip() for line in f if line.strip()]
    print(f"Loaded {len(gen_smiles)} generated SMILES from {args.gen_file}")

    # Compute all metrics using official MOSES get_all_metrics
    # Do not pass test/train, let MOSES automatically load built-in dataset
    print("\nComputing all MOSES metrics (official implementation)...")
    print("MOSES will download/load its built-in train/test sets automatically.")
    metrics = moses.get_all_metrics(
        gen=gen_smiles,
        device=args.device,
        n_jobs=args.n_jobs,
    )

    # Print all metrics
    print("\n" + "=" * 60)
    print("MOSES Official Metrics")
    print("=" * 60)
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:20s}: {v:.6f}")
        else:
            print(f"  {k:20s}: {v}")
    print("=" * 60)

    # Highlight FCD separately
    if "FCD/Test" in metrics:
        print(f"\n>>> FCD/Test  = {metrics['FCD/Test']:.6f}")
    if "FCD/TestSF" in metrics:
        print(f">>> FCD/TestSF = {metrics['FCD/TestSF']:.6f}")


if __name__ == "__main__":
    main()
