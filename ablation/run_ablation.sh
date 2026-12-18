#!/bin/bash
# The controlled ablation of Table 3: 13 settings x 5 seeds = 65 runs on one GPU.
# Usage: bash ablation/run_ablation.sh <MHIST folder> <output folder>
# The arms trained on the count use the learning rate 1e-4. The arms trained on the
# majority label are run at 1e-4, 3e-5 and 1e-5. Finished runs are skipped, so the
# script can be restarted.
set -u
DATA="$1"
OUT="$2"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT/logs"

run() {  # run <arm> <seed> <learning rate>
  python "$HERE/ablate.py" --data-root "$DATA" --out "$OUT" --arm "$1" --seed "$2" --lr "$3" \
    >> "$OUT/logs/$1_lr$3_$2.log" 2>&1 || echo "FAILED $1 $2 $3" >> "$OUT/logs/failures.txt"
}

for seed in 42 43 44 45 46; do
  for arm in full no_cons rot_aug one_head; do
    run "$arm" "$seed" 1e-4
  done
  for arm in majority plain linear; do
    for lr in 1e-4 3e-5 1e-5; do
      run "$arm" "$seed" "$lr"
    done
  done
done

python "$HERE/ablation_table.py" "$OUT" "$OUT/ablation_summary.json"
python "$HERE/ablation_by_agreement.py" "$OUT" "$OUT/ablation_agreement.json"
