#!/bin/bash
#SBATCH --job-name=airwise-rf
#SBATCH --partition=intel-h100
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
export HF_HUB_OFFLINE=1
cd ~/project/Neural-Prediction-of-RF-Coverage-Maps-for-Drone-Missions/training/kara
~/project/Neural-Prediction-of-RF-Coverage-Maps-for-Drone-Missions/.venv/bin/python run_kara.py --index "${SLURM_ARRAY_TASK_ID}"
