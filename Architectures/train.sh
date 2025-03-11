#!/bin/bash

# Script to run train and eval
# Usage: ./train.sh [config_file]

# Check if config file is provided as argument
if [ $# -eq 0 ]; then
  CONFIG_FILE="hypes_yaml/tpv_single_agent.yaml"  # Default config file
  echo "No config file specified, using default: $CONFIG_FILE"
else
  CONFIG_FILE="$1"  # Use the provided config file
  echo "Using config file: $CONFIG_FILE"
fi

echo "Starting execution at $(date)"

# Run the first program with config
echo -e "Running train ..."
#python3 single_agent_train.py --config "$CONFIG_FILE"

# Run the second program with the same config
echo -e "Running eval ..."
python3 single_agent_eval.py --config "$CONFIG_FILE"

echo "Execution completed at $(date)"