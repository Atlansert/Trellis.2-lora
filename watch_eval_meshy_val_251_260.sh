#!/bin/bash
# Evaluate each arm only after its inference is fully complete (manifest written last).
cd /data/lzx/TRELLIS.2
PY=/home/test/miniconda3/envs/trellis2/bin/python
OUT=/data/lzx/TRELLIS.2/results_infer/meshy_val_dinov3_canon_ss_lora20k_251_260
ARMS="pretrained step2500 step5000 step7500 step10000 step12500 step15000 step17500 step20000"
SIDS="251 252 253 254 255 256 257 258 259 260"
export CUDA_VISIBLE_DEVICES=7
last_done=""
while true; do
  for a in $ARMS; do
    case " $last_done " in *" $a "*) continue;; esac
    m=$OUT/$a/sides/manifest.json
    [ -s "$m" ] || continue
    n=$($PY -c "import json,sys;print(len(json.load(open(sys.argv[1])).get('results',[])))" "$m" 2>/dev/null || echo 0)
    [ "$n" -ge 10 ] || continue
    ok=1
    for s in $SIDS; do [ -s $OUT/$a/sides/${s}_side.glb ] || { ok=0; break; }; done
    [ $ok -eq 0 ] && continue
    echo "[WATCH $(date +%H:%M:%S)] evaluating arm $a (manifest results=$n)"
    $PY eval_meshy_val_251_260.py $a
    last_done="$last_done $a"
  done
  ndone=0; for a in $ARMS; do case " $last_done " in *" $a "*) ndone=$((ndone+1));; esac; done
  [ $ndone -eq 9 ] && { echo ALL_ARMS_EVALUATED; break; }
  sleep 60
done