#!/bin/bash
# Fix: re-run the TRUE pretrained (pure, no LoRA) baseline into the SAME OUT/pretrained dir,
# then force re-evaluation of that arm so EVAL_SUMMARY.json has the correct baseline.
cd /data/lzx/TRELLIS.2/infer_package
export CUDA_VISIBLE_DEVICES=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/test/miniconda3/envs/trellis2/bin/python
OUT=/data/lzx/TRELLIS.2/results_infer/meshy_val_dinov3_canon_ss_lora20k
cd /data/lzx/TRELLIS.2/infer_package
echo "[PURE] starting pure-pretrained inference (--ss-weight empty)"
$PY scripts/inference.py --input-dir /data/lzx/TRELLIS.2/meshy_val/sides --output-dir $OUT/pretrained/sides --ss-weight "" --device cuda > $OUT/pretrained/infer_pure.log 2>&1
echo "INFER_EXIT=$?"
grep -E 'pure pretrained|LoRA loaded|ALL DONE' $OUT/pretrained/infer_pure.log | head -10
# Force re-eval of the pretrained arm (idempotent skip otherwise)
rm -rf $OUT/eval_out/pretrained
cd /data/lzx/TRELLIS.2
$PY eval_meshy_val.py pretrained > /tmp/eval_pure_baseline.log 2>&1
echo "EVAL_EXIT=$?"
tail -22 /tmp/eval_pure_baseline.log
echo "[PURE] DONE"
