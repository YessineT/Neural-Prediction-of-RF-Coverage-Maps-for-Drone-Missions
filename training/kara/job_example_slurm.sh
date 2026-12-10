#!/bin/bash
# Example job script for a SLURM cluster: one run of kara_config.RUNS per array task.
# To adapt to Kara: partition name, GPU request, time limit, and how Python / CUDA are loaded (modules, conda, venv).
#
#   cd training/kara
#   python run_kara.py --list                       # numbers of the runs: [0] ... [N-1]
#   python run_kara.py --download-only              # on the login node, if compute nodes have no internet
#   python run_kara.py --prepare                    # once, before the array (computes the reflection / diffraction
#                                                   #   maps if missing; about 15-30 min; parallel tasks must not do it)
#   mkdir -p logs                                   # SLURM does not create the log folder
#   sbatch --array=0-6 job_example_slurm.sh         # one task per run (0-6 = the 7 runs of RUNS)
#
# A task that hits the time limit can be submitted again: the run resumes from its last finished epoch.

#SBATCH --job-name=airwise-rf
#SBATCH --partition=gpu            # <- Kara GPU partition
#SBATCH --gres=gpu:1               # one GPU per run
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G                  # the training split is held in memory (about 1 GB) plus the maps of all splits
#SBATCH --time=04:00:00            # one large run takes about 40 min on a laptop RTX 4070; xxlarge up to about 2 h
#SBATCH --output=logs/%x_%A_%a.out

# module load python cuda            # <- Kara environment
# source /path/to/venv/bin/activate

python run_kara.py --index "${SLURM_ARRAY_TASK_ID}"
