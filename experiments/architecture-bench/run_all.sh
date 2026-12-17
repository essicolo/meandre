#!/bin/bash
# Lance sur la machine RunPod toutes les configurations de configs/, PARALLEL à la fois sur la carte, entraînement puis évaluation 2019-2021 sur toutes les stations. Usage : run_all.sh [PARALLEL] [motif]
cd /workspace
mkdir -p logs runs
PARALLEL=${1:-5}
PATTERN=${2:-*}
run_one() {
  n=$(basename "$1" .yml)
  nh-run train --config-file "$1" > "logs/$n.train.log" 2>&1
  d=$(ls -d runs/${n}_* 2>/dev/null | tail -1)
  if [ -n "$d" ] && ls "$d"/model_epoch*.pt > /dev/null 2>&1; then
    nh-run evaluate --run-dir "$d" > "logs/$n.eval.log" 2>&1
    echo "$n fini $?" >> logs/fin.txt
  else
    echo "$n echec" >> logs/fin.txt
  fi
}
export -f run_one
ls configs/$PATTERN.yml | xargs -P "$PARALLEL" -I{} bash -c 'run_one {}'
echo "tout fini" >> logs/fin.txt
