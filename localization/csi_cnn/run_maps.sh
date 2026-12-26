#!/usr/bin/env bash
# Level 1 on more maps: for each scene, ray trace the CSI dataset, run kNN, train the CNN (abs + rel timing).
# Usage (from localization/csi_cnn, Git Bash): bash run_maps.sh blocks_0001 grid_0000 ...
# RT_PY: Python with sionna-rt (repo .venv); NN_PY: Python with CUDA PyTorch.
set -e
REPO="$(cd ../.. && pwd)"
RT_PY="${RT_PY:-$REPO/.venv/Scripts/python.exe}"
NN_PY="${NN_PY:-$REPO/../Pmnet_v3/.venv/Scripts/python.exe}"
for s in "$@"; do
  echo "=== $s: dataset ($(date +%T))"
  [ -f "../csi_dataset/$s.npz" ] || (cd .. && "$RT_PY" make_csi_dataset.py --names "$s")
  echo "=== $s: kNN ($(date +%T))"
  (cd .. && "$RT_PY" knn_baseline.py "csi_dataset/$s.npz" | tail -3) || echo "kNN failed for $s"
  for t in abs rel; do
    echo "=== $s: CNN $t ($(date +%T))"
    "$NN_PY" train.py "configs/adp_$t.yaml" --file "csi_dataset/$s.npz" --name "${s}_adp_$t" | grep -E "^blocks|^grid|^downtown|best epoch|ensemble"
  done
done
echo "=== done ($(date +%T))"
