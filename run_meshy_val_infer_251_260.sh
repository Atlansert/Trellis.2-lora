#!/bin/bash
# Parallel batch inference 251-260: up to 4 arms concurrently on GPU6.
# pretrained arm passes --ss-weight "" (pure pretrained, no LoRA); step arms load matching SS ckpt.
cd /data/lzx/TRELLIS.2/infer_package
export CUDA_VISIBLE_DEVICES=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/test/miniconda3/envs/trellis2/bin/python
OUT=/data/lzx/TRELLIS.2/results_infer/meshy_val_dinov3_canon_ss_lora20k_251_260
CKPT_DIR=/data/lzx/TRELLIS.2/results/meshy_train_canon8_dinov3_lora8_20k_v2/ckpts
mkdir -p $OUT
run_arm() {
  arm=$1
  d=$OUT/$arm/sides
  mkdir -p $d
  [ -f $d/manifest.json ] && { echo "[SKIP] $arm"; return; }
  if [ "$arm" = pretrained ]; then
    ARGS=(--ss-weight "")
  else
    s=${arm#step}; f=$(printf "%07d" $s)
    while [ ! -f $CKPT_DIR/complete_step$f.json ]; do sleep 60; done
    ARGS=(--ss-weight "$CKPT_DIR/denoiser_step$f.pt")
  fi
  echo "[START] $arm $(date +%H:%M:%S)"
  $PY scripts/inference.py --input-dir /data/lzx/TRELLIS.2/meshy_val/sides --output-dir $d "${ARGS[@]}" --device cuda > $OUT/$arm/infer.log 2>&1
  echo "EXIT=$?" >> $OUT/$arm/infer.log
  echo "[DONE] $arm $(date +%H:%M:%S)"
}
MAX=4
for arm in pretrained step2500 step5000 step7500 step10000 step12500 step15000 step17500 step20000; do
  while [ $(jobs -rp | wc -l) -ge $MAX ]; do wait -n; done
  run_arm $arm &
done
wait
echo ALL_ARMS_DONE
