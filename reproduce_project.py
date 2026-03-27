"""
reproduce_project.py
====================
Master setup and reproduction script for the Islamic Emotion Recognition project.
This script will clone the project from GitHub, install all necessary dependencies,
and run the full experiment pipeline with a single command.

GitHub Repository: 
https://github.com/muhymenulrudro-droid/Islamic-App-take-1
"""

import subprocess
import os
import sys
import shutil

REPO_URL = "https://github.com/muhymenulrudro-droid/Islamic-App-take-1"
PROJECT_DIR = "Islamic-App-take-1_Reproduced"

def run_command(command, description):
    print(f"\n[INFO] {description}...")
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as e:
        print(f"\n[ERROR] Failed during: {description}")
        print(f"Details: {e}")
        sys.exit(1)

def main():
    # 1. Clean up if project folder already exists
    if os.path.exists(PROJECT_DIR):
        print(f"[INFO] Removing existing folder: {PROJECT_DIR}")
        shutil.rmtree(PROJECT_DIR)

    # 2. Clone the repository
    run_command(
        ["git", "clone", REPO_URL, PROJECT_DIR],
        "Cloning the Islamic Emotion Recognition repository"
    )

    # 3. Enter the project directory
    os.chdir(PROJECT_DIR)

    # 4. Install dependencies
    # We use -v to show progress if needed
    run_command(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        "Installing project dependencies (PyTorch, OpenCV, etc.)"
    )

    # 5. Run the master experiment pipeline
    print("\n" + "="*60)
    print("  STARTING FULL PROJECT REPRODUCTION (10 EPOCHS)")
    print("="*60)
    
    run_command(
        [sys.executable, "run_all.py", "--epochs", "10"],
        "Running the full pipeline (Data Curation + Metrics + Plots)"
    )

    print("\n" + "="*60)
    print("  REPRODUCTION COMPLETE!")
    print("="*60)
    print(f"  All results are saved in: {PROJECT_DIR}/results/")
    print(f"  To start the webcam app, run: cd {PROJECT_DIR} && python real_time_inference.py")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
