"""Command line entry point for Stage 3."""
import argparse

from .experiment import run_experiment


def main():
    parser = argparse.ArgumentParser(description="Run the Stage 3 expanding-window comparison")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--output-dir", default="results/classifier")
    parser.add_argument("--communication-data", default="data/processed/communication_features.csv")
    parser.add_argument("--test-start-year", type=int, default=2023)
    parser.add_argument("--classifiers", nargs="+", default=["logistic", "lightgbm", "xgboost", "ordinal_probit"])
    args = parser.parse_args()
    run_experiment(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        communication_path=args.communication_data,
        test_start_year=args.test_start_year,
        classifier_names=args.classifiers,
    )
    print(f"Stage 3 results written to {args.output_dir}")


if __name__ == "__main__":
    main()
