#!/bin/bash

# Script to run the CIFAR-10 adversarial attack experiment

# Make sure we're in the right directory
cd "$(dirname "$0")"

export PYTHONPATH=./:../:../../

# Run the experiment
echo "Running CIFAR-10 adversarial attack experiment..."
python main.py -c base -i test_run -d "Initial CIFAR-10 adversarial attack test run"

echo "Experiment completed. Results saved to logs."