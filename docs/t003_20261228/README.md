# T003 Stage-0 预检与 SS-only 诊断（2026-12-28）

## 内容
- `t003_precheck.json`：T002 产物核对、70 对象配对复算+10k paired bootstrap、部署入口核对、SS adapter loader 审计、参考 occupancy 定义、资源预算。
- `selection.json`：固定样本选择（val 12 / train 6，seed 20261228）。
- 脚本：`scripts/t003_precheck.py`、`scripts/t003_ss_only.py`（SS-only 采样），`scripts/t003_summarize.py`（汇总），`scripts/t003_queue.py`（等空闲 GPU）。
- 结果目录（服务器）：`diagnostics/t003_ss_diagnosis/`（`runs/`、`coords/`、`ref_occ/`、`ss_summary.json`）。

## 关键事实
- legacy SS `.pt` 940 键 = 300 LoRA + 640 基座；640 个基座张量与干净 pretrained 完全一致（max abs diff 0）。
- `LoRALinear.scale = alpha/rank`；`validate_lora` 拒绝 alpha≤0，所以零增量 parity 用「LoRA 加载后把 lora_up 置零」路径。
- 参考 occupancy：canonical SS latent `(8,16,16,16)` → 同一 `ss_dec_conv3d_16l8_fp16` → `>0` → 64³ → max_pool → 32³。
- 轴约定 raw `(depth,length,up)=(index0,index1,index2)`，canonical 长度轴 = index1。
