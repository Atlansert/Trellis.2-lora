#!/bin/bash
# Batch inference: meshy_val side views with pretrained SS baseline and each 2.5k-step SS LoRA checkpoint.
# Shape and texture flow LoRA adapters are the fixed pretrained ones in infer_package/adapters/.
cd /data/lzx/TRELLIS.2/infer_package
export CUDA_VISIBLE_DEVICES=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/test/miniconda3/envs/trellis2/bin/python
OUT=/data/lzx/TRELLIS.2/results_infer/meshy_val_dinov3_canon_ss_lora20k
CKPT_DIR=/data/lzx/TRELLIS.2/results/meshy_train_canon8_dinov3_lora8_20k_v2/ckpts
mkdir -p $OUT
for arm in pretrained step2500 step5000 step7500 step10000 step12500 step15000 step17500 step20000; do
  d=$OUT/$arm
  mkdir -p $d/sides
  if [ -f $d/sides/manifest.json ]; then echo "[SKIP] $arm"; continue; fi
  if [ "$arm" = pretrained ]; then
    w=''; args=''
  else
    s=${arm#step}
    f=$(printf '%07d' $s)
    w=$CKPT_DIR/denoiser_step$f.pt
    while [ ! -f $CKPT_DIR/complete_step$f.json ]; do echo "[WAIT] $arm ckpt"; sleep 60; done
    args="--ss-weight $w"
  fi
  echo "[INFER] $arm w=${w:-none}"
  $PY scripts/inference.py --input-dir /data/lzx/TRELLIS.2/meshy_val/sides --output-dir $d/sides $args --device cuda > $d/infer.log 2>&1
  echo "EXIT=$?" >> $d/infer.log
done
echo ALL_ARMS_DONE