#!/bin/bash
#
# Run all experiments defined in experiments/configs/
#
# Usage:
#   ./run_all.sh           # Run all experiments (skip existing)
#   ./run_all.sh --force   # Force rerun all experiments
#
# Results are saved to experiments/results/

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
CONFIGS_DIR="$SCRIPT_DIR/configs"

# Parse arguments
FORCE_FLAG=""
if [ "$1" == "--force" ] || [ "$1" == "-f" ]; then
    FORCE_FLAG="--force"
    echo "Force mode enabled - will rerun all experiments"
fi

# Activate virtual environment if it exists
if [ -d "$PROJECT_ROOT/.venv" ]; then
    echo "Activating virtual environment..."
    source "$PROJECT_ROOT/.venv/bin/activate"
fi

# Get list of config files
CONFIGS=$(for f in "$CONFIGS_DIR"/*.py; do basename "$f" .py; done | grep -v "^_")

if [ -z "$CONFIGS" ]; then
    echo "No configuration files found in $CONFIGS_DIR"
    exit 1
fi

echo "========================================"
echo "Running all experiments"
echo "========================================"
echo "Configs found:"
for config in $CONFIGS; do
    echo "  - $config"
done
echo ""

# Run each experiment
FAILED=""
SUCCEEDED=""

for config in $CONFIGS; do
    echo "========================================"
    echo "Running: $config"
    echo "========================================"
    
    if python "$SCRIPT_DIR/run_experiment.py" "$config" $FORCE_FLAG; then
        SUCCEEDED="$SUCCEEDED $config"
        echo "SUCCESS: $config"
    else
        FAILED="$FAILED $config"
        echo "FAILED: $config"
    fi
    echo ""
done

# Summary
echo "========================================"
echo "SUMMARY"
echo "========================================"
if [ -n "$SUCCEEDED" ]; then
    echo "Succeeded:$SUCCEEDED"
fi
if [ -n "$FAILED" ]; then
    echo "Failed:$FAILED"
    exit 1
fi

echo ""
echo "All experiments completed successfully!"
echo "Results saved to: $SCRIPT_DIR/results/"
