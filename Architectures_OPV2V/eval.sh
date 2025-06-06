#!/bin/bash

# Make sure this script is executable: chmod +x run_all.sh

# Define an array of Python scripts and their respective flags
declare -a scripts=(
  "eval_ap.py --config hypes_yaml/fpv_early_fusion.yaml --weights runs/fpv/v3/fpv_early_fusion_yolo12_1.pth"
  "eval_ap.py --config hypes_yaml/fpv_early_fusion_1.yaml --weights runs/fpv/v3/fpv_early_fusion_yolo12_1.pth"
  "eval_ap.py --config hypes_yaml/fpv_early_fusion_2.yaml --weights runs/fpv/v3/fpv_early_fusion_yolo12_1.pth"
  "eval_ap.py --config hypes_yaml/fpv_early_fusion_3.yaml --weights runs/fpv/v3/fpv_early_fusion_yolo12_1.pth"
  "eval_ap.py --config hypes_yaml/fpv_early_fusion_4.yaml --weights runs/fpv/v3/fpv_early_fusion_yolo12_1.pth"
  "eval_ap.py --config hypes_yaml/fpv_early_fusion_5.yaml --weights runs/fpv/v3/fpv_early_fusion_yolo12_1.pth"
)

# Directory to store logs
log_dir="logs"
mkdir -p "$log_dir"

# Run each script
for script_cmd in "${scripts[@]}"; do
  # Extract config filename (everything after --config and before --weights)
  config_file=$(echo "$script_cmd" | grep -oP '(?<=--config )\S+')
  config_name=$(basename "$config_file" .yaml)

  # Generate log file name based on config
  log_file="$log_dir/eval_ap_${config_name}.log"

  echo "Running: python $script_cmd"
  python $script_cmd > "$log_file" 2>&1

  echo "Output saved to $log_file"
done