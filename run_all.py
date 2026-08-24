from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import simulations
import hypothesis_tests
import job_corps_regression
import job_corps_classification

def main():
    print("=" * 70)
    print("1. Simulations")
    print("=" * 70)
    simulations.run()

    print("\n" + "=" * 70)
    print("2. Hypothesis tests")
    print("=" * 70)
    hypothesis_tests.run()

    print("\n" + "=" * 70)
    print("3. Job Corps regression")
    print("=" * 70)
    job_corps_regression.run()

    print("\n" + "=" * 70)
    print("4. Job Corps classification")
    print("=" * 70)
    print("Note: nonlinear SVM grid search may take several minutes.")
    job_corps_classification.run()

    print("\nWorkflow complete.")

if __name__ == "__main__":
    main()
