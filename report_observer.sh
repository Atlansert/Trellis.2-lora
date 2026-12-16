#!/bin/bash
# Generate FINAL_REPORT.md only when: all 9 arms evaluated AND pure-baseline rerun is done.
cd /data/lzx/TRELLIS.2
PY=/home/test/miniconda3/envs/trellis2/bin/python
OUT=/data/lzx/TRELLIS.2/results_infer/meshy_val_dinov3_canon_ss_lora20k
while true; do
  n=$($PY -c "import json;print(len(json.load(open('$OUT/EVAL_SUMMARY.json'))))" 2>/dev/null)
  if [ -z "$n" ]; then n=0; fi
  pure_done=$(grep -c 'PURE. DONE' /tmp/rerun_pure_baseline.log 2>/dev/null)
  if [ -z "$pure_done" ]; then pure_done=0; fi
  is_pure=$($PY -c "import json;d=json.load(open('$OUT/pretrained/sides/manifest.json'));print(1 if d.get('ss_weight') is None else 0)" 2>/dev/null)
  if [ -z "$is_pure" ]; then is_pure=0; fi
  echo "[$(date +%H:%M:%S)] arms=$n pure_done=$pure_done manifest_pure=$is_pure"
  if [ "$n" -ge 9 ] && [ "$pure_done" -ge 1 ] && [ "$is_pure" -eq 1 ]; then
    $PY generate_final_report.py > /tmp/final_report_gen.log 2>&1
    echo REPORT_READY >> /tmp/final_report_gen.log
    echo REPORT_READY
    break
  fi
  sleep 60
done
