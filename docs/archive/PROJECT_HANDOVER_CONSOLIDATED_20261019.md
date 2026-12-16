# TRELLIS.2 LoRA 当前交接（2026-10-19）

## 项目目标与当前结论

目标是为中国铁路动车组建立 TRELLIS.2 单图到 3D 的 LoRA 能力，优先解决侧视图朝向歧义，并在不破坏 canonical 坐标契约的前提下改善车体比例和 shape 细节。数据池为 1302 对象，train=1146、holdout=156；canonical raw 轴为 `(depth,index0,length,index1,up,index2)`，长度必须在 index1。

当前最可靠的结论是：pool1302 SS LoRA 显著降低了 E1 的 yaw90 朝向错误；固定 decoder 的数据重建精度高；厚度/细节问题主要应拆分为 SS 支撑、shape flow、取景信息和后处理/拓扑，而不是继续盲目延长 SS。用户已要求冻结旧 SS，转向 shape 细节优化。

## 状态快照

- SS/shape 主训练及 A10/B30/A30/A45 对照均已完成，详见汇总文档。旧 SS33k 8k 适配经用户目视判断整体更差，不作为当前方案。
- tex flow：`results/pool1302_tex_flow_lora_1024` 后续已完成 30000 步并成功退出；早期交接中“tex 未实现/Blender 未安装”属于过时历史描述。Blender 实际位于 `/data/lzx/opt/`，旧脚本的 `/tmp` 路径和 Pillow 依赖仍需单独核验。
- 所有历史 Markdown 原件位于 `docs/archive/source/`；根目录 JSON 按要求保留原路径和内容。

## 不能混淆的证据

1. `data_for_test` 图片没有配对 3D，不能把同编号训练对象当 GT。
2. 数据审计 PASS 不等于模型质量 PASS。
3. 早期单 seed crop/厚度数字是机制线索，不是最终 GT 质量结论。
4. 30k vs 20k 尚缺 holdout 全量公平比较；fp32/bf16 dtype confound 必须消除。
5. 180°翻转判据尚未纳入所有旧评估；axis_stats 对翻转可能失明。

## 操作硬约束

- 远程项目：`/data/lzx/TRELLIS.2`，SSH 别名 `test`；GPU 只用 6/7。GPU0–3 为他人 vLLM，GPU4/5 ComfyUI 不杀。
- 禁止 `git reset`、`git checkout`、`git commit`；不得回退既有代码改动。不要碰 `nju/`。
- 不删除或覆盖数据、权重、结果目录；任何清理必须先列清单并获得用户批准。不要复用已有 `output_dir` 启动新训练。
- 不得未经批准安装/联网、改 tex 配置、启动 tex 训练或改变 full_pbr 策略。shape 数据集 import 需可见 GPU。

## 推荐下一步

1. 冻结 SS，优先补 180° 判据并复核现有 holdout/臂结果。
2. 在 holdout 上公平比较 shape 20k/30k，统一 dtype 和评估 seed。
3. 将 shape 细节问题拆成支撑、flow、decoder/remesh 三段，使用明确 GT 的几何指标。
4. 纹理方向先以现有 30k 产物做完整性与带纹理 GLB 验收；任何重跑或配置变更另行确认。

## 入口

- 数据：[DATA_PIPELINE_CONSOLIDATED.md](DATA_PIPELINE_CONSOLIDATED.md)
- 训练/几何：[TRAINING_GEOMETRY_CONSOLIDATED.md](TRAINING_GEOMETRY_CONSOLIDATED.md)
- 推理/评估：[INFERENCE_EVALUATION_CONSOLIDATED.md](INFERENCE_EVALUATION_CONSOLIDATED.md)
- 原始材料：[source/](source/)
