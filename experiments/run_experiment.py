#!/usr/bin/env python
"""
Experiment runner script.

Usage:
    python run_experiment.py <config_name>
    python run_experiment.py default
    python run_experiment.py baseline

The config_name should match a file in experiments/configs/ (without .py extension).
Results are saved to experiments/results/<experiment_name>.csv
"""
import os
import sys
import argparse
import pickle
import importlib.util
from pathlib import Path
from datetime import datetime

import pandas as pd

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from v2.evaluate import evaluate, get_data


def load_config(config_name: str):
    """Load experiment configuration from configs directory."""
    config_path = PROJECT_ROOT / "experiments" / "configs" / f"{config_name}.py"
    
    if not config_path.exists():
        available = [f.stem for f in (PROJECT_ROOT / "experiments" / "configs").glob("*.py") 
                     if not f.name.startswith("_")]
        raise FileNotFoundError(
            f"Config '{config_name}' not found at {config_path}\n"
            f"Available configs: {', '.join(available)}"
        )
    
    spec = importlib.util.spec_from_file_location(config_name, config_path)
    config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config)
    
    return config


def run_experiment(config_name: str, force: bool = False):
    """
    Run an experiment with the given configuration.
    
    Args:
        config_name: Name of the config file (without .py extension)
        force: If True, rerun even if results exist
    
    Returns:
        DataFrame with experiment results
    """
    print(f"Loading config: {config_name}")
    config = load_config(config_name)
    
    experiment_name = getattr(config, 'EXPERIMENT_NAME', config_name)
    results_dir = PROJECT_ROOT / "experiments" / "results"
    results_path = results_dir / f"{experiment_name}.csv"
    models_path = results_dir / f"{experiment_name}_models.pickle"
    datasets_path = results_dir / f"{experiment_name}_datasets.pickle"
    
    # Check if results already exist
    if results_path.exists() and not force:
        print(f"Results already exist at {results_path}")
        print("Use --force to rerun the experiment")
        return pd.read_csv(results_path)
    
    print(f"Running experiment: {experiment_name}")
    print(f"Models: {list(config.MODEL_PACKS.keys())}")
    print(f"Feature extractors: {list(config.FEATURE_EXTRACTORS_PACK.keys())}")
    print(f"Eval params: {config.EVAL_PARAMS}")
    
    # Load data
    data_path = PROJECT_ROOT / "artifacts" / "data"
    print(f"\nLoading data from {data_path}")
    events_df = get_data(str(data_path), "events")
    print(f"Loaded {len(events_df)} events")
    
    # Run evaluation
    start_time = datetime.now()
    print(f"\nStarting evaluation at {start_time}")
    
    results, batch_datasets, batch_models = evaluate(
        events_df,
        config.MODEL_PACKS,
        config.FEATURE_EXTRACTORS_PACK,
        **config.EVAL_PARAMS
    )
    
    end_time = datetime.now()
    duration = end_time - start_time
    print(f"\nEvaluation completed in {duration}")
    
    # Save results
    results_df = pd.DataFrame(results)
    results_df['experiment'] = experiment_name
    results_df['run_timestamp'] = start_time.isoformat()
    results_df['duration_seconds'] = duration.total_seconds()
    
    results_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(results_path, index=False)
    print(f"\nResults saved to {results_path}")
    
    # Save models and datasets for the app
    with open(models_path, "wb") as f:
        pickle.dump(batch_models, f, pickle.HIGHEST_PROTOCOL)
    print(f"Models saved to {models_path}")
    
    with open(datasets_path, "wb") as f:
        pickle.dump(batch_datasets, f, pickle.HIGHEST_PROTOCOL)
    print(f"Datasets saved to {datasets_path}")
    
    # Print summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    summary = results_df.groupby(['model_name', 'features']).agg({
        'f1_score': ['mean', 'std'],
        'f1_score_optimized': ['mean', 'std']
    }).round(4)
    print(summary)
    
    return results_df


def main():
    parser = argparse.ArgumentParser(
        description="Run ML experiment with specified configuration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python run_experiment.py default
    python run_experiment.py baseline --force
    python run_experiment.py feature_comparison
        """
    )
    parser.add_argument(
        "config",
        nargs="?",
        default=None,
        help="Name of the config file (without .py extension)"
    )
    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="Force rerun even if results exist"
    )
    parser.add_argument(
        "--list", "-l",
        action="store_true",
        dest="list_configs",
        help="List available configurations"
    )
    
    args = parser.parse_args()
    
    if args.list_configs or args.config is None:
        configs_dir = PROJECT_ROOT / "experiments" / "configs"
        configs = [f.stem for f in configs_dir.glob("*.py") if not f.name.startswith("_")]
        print("Available configurations:")
        for config in sorted(configs):
            print(f"  - {config}")
        return
    
    try:
        run_experiment(args.config, force=args.force)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
