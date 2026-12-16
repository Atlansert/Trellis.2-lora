#!/bin/bash
# Wait until all 9 arms evaluated, then generate 251-260 final report.
cd /data/lzx/TRELLIS.2
PY=/home/test/miniconda3/envs/trellis2/bin/python
OUT=/data/lzx/TRELLIS.2/results_infer/meshy_val_dinov3_canon_ss_lora20k_251_260
ARMS="pretrained step2500 step5000 step7500 step10000 step12500 step15000 step17500 step20000"
while true; do
  n=$($PY -c "import json,os;p='$OUT/EVAL_SUMMARY.json';print(len(json.load(open(p))) if os.path.exists(p) else 0)" 2>/dev/null || echo 0)
  echo "[OBS $(date +%H:%M:%S)] arms=$n"
  if [ "$n" -ge 9 ]; then
    $PY generate_final_report_251_260.py > /tmp/final_report_gen_251_260.log 2>&1
    echo "REPORT_READY"
    cat /tmp/final_report_gen_251_260.log
    break
  fi
  sleep 60
done
