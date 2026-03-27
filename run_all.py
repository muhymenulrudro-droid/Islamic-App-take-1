"""
run_all.py
==========
Single master script to reproduce the Islamic Emotion Recognition project
from scratch. Runs the entire pipeline in order:

  Step 1 → data_curation.py    Download & prepare FER-2013 + Islamic dataset
  Step 2 → experiment.py       Train 4 variants & generate comparison plots

All plots are saved to results/

Usage:
  python run_all.py [--epochs N] [--batch_size B]

Example (quick test with 2 epochs):
  python run_all.py --epochs 2

Example (full run):
  python run_all.py --epochs 10
"""

import subprocess
import sys
import os
import argparse

SEPARATOR = "=" * 65


def run_step(step_number, description, command):
    print(f"\n{SEPARATOR}")
    print(f"  STEP {step_number}: {description}")
    print(SEPARATOR)
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        print(f"\n[ERROR] Step {step_number} failed with return code {result.returncode}")
        print("  Please check the error above and fix before re-running run_all.py")
        sys.exit(result.returncode)
    print(f"\n  [OK] Step {step_number} completed successfully.")


def main():
    parser = argparse.ArgumentParser(
        description='Run the full Islamic Emotion Recognition pipeline')
    parser.add_argument('--epochs', type=int, default=10,
                        help='Training epochs for experiments (default: 10)')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--data_dir', type=str, default='data')
    args = parser.parse_args()

    print(SEPARATOR)
    print("  ISLAMIC EMOTION RECOGNITION — Full Experiment Pipeline")
    print(SEPARATOR)
    print(f"  Epochs:     {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Data dir:   {args.data_dir}")
    print(SEPARATOR)

    python = sys.executable

    # ── Step 1: Data Curation ──────────────────────────────────────────────────
    run_step(
        step_number=1,
        description="Data Curation (Download FER-2013 + Create Islamic Dataset)",
        command=[python, 'data_curation.py'],
    )

    # ── Step 2: Experiments ────────────────────────────────────────────────────
    run_step(
        step_number=2,
        description="Training 4 Model Variants + Generating Comparison Plots",
        command=[
            python, 'experiment.py',
            '--epochs', str(args.epochs),
            '--batch_size', str(args.batch_size),
            '--lr', str(args.lr),
            '--data_dir', args.data_dir,
        ],
    )

    # ── Done ───────────────────────────────────────────────────────────────────
    print(f"\n{SEPARATOR}")
    print("  ALL STEPS COMPLETE")
    print(SEPARATOR)
    print("\n  Generated outputs:")

    outputs = [
        ('results/metrics.csv',               'Per-epoch metrics for all 4 variants'),
        ('results/accuracy_comparison.png',    'Validation accuracy curves'),
        ('results/loss_comparison.png',        'Training loss curves'),
        ('results/final_accuracy_bar.png',     'Final accuracy bar chart'),
        ('data/islamic_dataset.json',          'Islamic Hadith/verse dataset'),
    ]
    for path, desc in outputs:
        status = "✓" if os.path.exists(path) else "✗ MISSING"
        print(f"    [{status}] {path:<40} {desc}")

    print(f"\n  To run real-time inference after training:")
    print(f"    python real_time_inference.py")
    print(f"\n{SEPARATOR}\n")


if __name__ == '__main__':
    main()
