#!/usr/bin/env bash
# 810 objects x eight views, native 1024 training; production inference: 1536_cascade.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
PY="/home/test/miniconda3/envs/trellis2/bin/python"
GPU="${1:-6}"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
DATA='{"train_data":{"base":"./training_data/meshy810_shape_leftcanon_1024","shape_latent":"./training_data/meshy810_shape_leftcanon_1024/shape_latents/shape_enc_next_dc_f16c32_fp16_1024","render_cond":"./training_data/meshy810_shape_leftcanon_1024/renders_cond"}}'
"$PY" - <<'PY'
import hashlib, json
from pathlib import Path
ready=json.loads(Path('training_data/meshy810_shape_leftcanon_1024/READY.json').read_text())
smoke=json.loads(Path('diagnostics/shape_lora_810_20261221/smoke_full/PASSED.json').read_text())
config=Path('configs/gen/shape_flow_lora_1024_meshy810_leftcanon_30k.json')
assert ready['objects']==810 and ready['views']==6480 and ready['dropped_objects']==0
assert json.loads(Path('diagnostics/shape_lora_810_20261221/train_inference_base_consistency.json').read_text())['passed']
assert smoke['passed'] and smoke['objects']==810 and not smoke['subset']
assert smoke['high_stage_1536_forward'] and smoke['inference_pipeline']=='1536_cascade'
assert smoke['configuration_sha256']==ready['configuration_sha256']
assert ready['configuration_sha256']==hashlib.sha256(config.read_bytes()).hexdigest()
cfg=json.loads(config.read_text())
assert cfg['trainer']['args']['max_steps']==30000 and cfg['trainer']['args']['i_save']==2500
# Full model+EMA groups: 12 saves plus metadata/optimizer. Fail early if the disk budget changed.
import shutil
assert shutil.disk_usage('.').free > 75 * 1024**3, 'Need at least 75 GiB free for 12 checkpoint groups'
out=Path('results/meshy810_shape_leftcanon_1024_lora8_30k')
if out.exists() and any(out.iterdir()):
    raise RuntimeError('Fresh training output is nonempty; refusing accidental overwrite/reinitialization')
PY
exec "$PY" -u train.py \
  --config configs/gen/shape_flow_lora_1024_meshy810_leftcanon_30k.json \
  --output_dir results/meshy810_shape_leftcanon_1024_lora8_30k \
  --ckpt none --num_gpus 1 --data_dir "$DATA" --auto_retry 3
