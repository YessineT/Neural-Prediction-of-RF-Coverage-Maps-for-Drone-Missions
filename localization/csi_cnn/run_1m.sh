#!/usr/bin/env bash
# 1 m training grid test on one map: ray trace the 1 m grid (skipped if already there), then train the improved
# CNN on it and evaluate on the test spots of the 2 m dataset of the same map. Re-running resumes: finished seeds
# are reused (--resume). Usage: bash run_1m.sh grid_0000
set -e
s="${1:-grid_0000}"
REPO="$(cd ../.. && pwd)"
RT_PY="${RT_PY:-$REPO/.venv/Scripts/python.exe}"
NN_PY="${NN_PY:-$REPO/../Pmnet_v3/.venv/Scripts/python.exe}"
mkdir -p ../csi_dataset/1m
echo "=== $s 1 m dataset ($(date +%T))"
[ -f "../csi_dataset/1m/$s.npz" ] || (cd .. && "$RT_PY" make_csi_dataset.py --names "$s" --spacing 1.0 --out csi_dataset/1m)
echo "=== $s CNN on the 1 m grid ($(date +%T))"
"$NN_PY" train.py configs/adp_rel_power_reg.yaml --file "csi_dataset/1m/$s.npz" --eval-file "csi_dataset/$s.npz" \
    --name "${s}_1m_adp_rel_power_reg" --resume
echo "=== done ($(date +%T))"
