# T002 进展报告（2026-12-27，IN_PROGRESS）

## 1. 阶段状态总览

| 阶段 | 状态 | 说明 |
|---|---|---|
| C 组 512 全量渲染 | **COMPLETE** | 810/810 对象，0 失败，全量完整性校验通过 |
| 数据路由修正 | **COMPLETE** | A=旧 plain、B/M=C studio 已隔离并实测验证 |
| 原始图/预处理一致性 | **COMPLETE** | 809 配对审计、BiRefNet RGBA 保留原前景 RGB、预处理一致性通过 |
| 验证集独立性 | **COMPLETE（已改分组划分）** | 近重复分组划分：70 验证 / 739 训练，0 跨组近重复 |
| 三臂 SS-only 短训 | **COMPLETE** | A/B/M 各 2500 steps，1250/2500 保存 |
| 评测 | **COMPLETE** | 全量 70 对象 × 3 seeds × 4 臂 = 840 任务，0 失败/0 错误；见 `docs/t002_20261228_FINAL.md` |
| T002 总状态 | **COMPLETE** | 渲染/数据/三臂短训/评测全部完成；M 未达到推荐条件（诚实报告失败结果） |

## 2. C 组 512 全量渲染（已完成）
- 输出：`training_data/meshy_studio512_c/`，810 对象 ×8 视角，RGBA + 白底 RGB + transforms + render_meta，888 MB。
- 参数：`--lighting studio --resolution 512 --white-bg --write-meta --hdri-strength 0.336 --key-energy 224 --fill-energy 80 --top-energy 128 --rim-energy 120 --lowfill-energy 48`。
- 耗时 11,207.5 s（约 3.1 h，GPU5/6 2 并发）；810/810 成功。
- 完整性校验 `stage1_integrity.json`：810 ok / 0 errors（512×512、RGBA+白底、alpha 0–255、白底严格 255、straight-alpha 合成一致、transforms 与旧版逐字段一致、meta 参数与 HDRI 无 fallback）。

## 3. 数据路由修正（关键）
- 原 bug：A/B 的 `render_root` 都指向 C 目录，构造函数默认也指向 C。
- 修正：
  - `A` → `training_data/meshy_train_prepared_810_leftcanon/renders_cond`（旧 plain RGBA）
  - `B` → `training_data/meshy_studio512_c`（C studio −20% RGBA）
  - `M` → 50% real_rgba + 25% C side_270 + 25% C other
  - dataset 构造要求显式 `arm` 与 `render_root`，无默认回退；`render_root` 与 arm 不匹配直接报错；B/M 额外校验 meta（studio、hdri_used、非 fallback、strength 0.336）。
- 实测（`route_audit.json` / `route_audit_ABM.png`）：10 组 (对象, yaw) 对，A 源 sha 与 B/M 不同、A 条件像素哈希与 B/M 不同；B 与 M 的 render 分支 sha 与条件像素哈希完全相同；5 个 real 分支 alpha 有效且原始前景 RGB 逐像素保留。

## 4. 原始图与预处理一致性
- 配对审计：810 → 809 合格（1 排除：no=107 朝向不符），direct IoU 均值 0.9284 / 中位 0.9347 / 最小 0.7870，flipped 0.7508。
- 预处理一致性（`preproc_consistency.json`）：缓存 RGBA 训练入口 vs 原始 RGB 推理入口（BiRefNet→同一预处理），MAE 0.0006–0.0087，裁剪框一致，长宽比 4.4–7.7 未拉伸。

## 5. 验证集独立性
- 发现原随机 60 对象验证集存在大量近重复（silhouette IoU>0.99 有 1312 对）。
- 改为分组划分（`validation_split_grouped.json`）：近重复（缩略图 L2<1.0 或 silhouette IoU>0.99）并查集合并，取 70 个对象为验证、739 为训练，**跨组近重复 0 对**；`val_ids_sha256=aeed76bbb85c7c70…`。811–815 仅诊断、816–820 封闭。

## 6. 三臂短训（已完成）
- 配置：rank8/alpha8、LR 3e-5、DINOv3 512、canonical SS latent、2500 steps、1250/2500 保存；同一预训练 SS base（`--ckpt none`）；Shape/texture 固定。
- 结果（loss 平稳，无发散）：
  - A：2500 步，ckpts 1250/2500；10.0 GB
  - B：2500 步，ckpts 1250/2500；10.0 GB
  - M：2500 步，ckpts 1250/2500；10.0 GB
- 训练日志与 checkpoints 保留在服务器 `results/t002_ss_{A,B,M}_2500/`。

## 7. 评测（进行中）
- 指标：固定帧 Demo 协议（24 旋转对齐、对称 Chamfer、3 视图、points=50000、seed=42、tol=0.01），GT=训练对象对应 Meshy 代理 GLB（`training_data/meshy_train_prepared_810/_glb/<sha>.glb`）；另加输入轮廓 IoU、方向翻转 IoU、长宽比。
- 小子集 12 对象、seed 42 已完成（1250 与 2500 对比）：
  - 1250 步：A F=0.5143 / B 0.5353 / M 0.5282
  - 2500 步：pretrained F=0.5143 / A 0.5536 / B 0.5272 / M 0.5386；A 相对 pretrained 中位 ΔF +0.0365（改善 83%），M +0.0312（58%），B +0.0052（50%）
- 全量 70 对象 × 3 seeds（42/123/2026）× 4 臂 = 840 次推理 + 几何评测，已排队等待 GPU5/6 空闲后自动执行（`scripts/t002/queue_full_eval.py`）。
- 说明：12 对象小子集结果仅供参考（A 在 2500 步略高于 M）；是否达到 M 推荐条件需等全量 3 seed 结果按对象配对判定。

## 8. 可公开文件
- `scripts/t002/`：`mix_ss_dataset.py`、`eval_stream.py`、`eval_t002_par.py`、`eval_t002_resume.py`、`eval_t002.py`、`queue_short_train_eval.py`、`queue_full_eval.py`、`README.md`
- `configs/t002/ss_{A,B,M}_2500_t002.json`
- `trellis2/datasets/t002_mix_ss_views.py`
- `docs/t002_20261227/`：审计 JSON（truncated）、route_audit_ABM.png、small 汇总、本报告

## 9. 评测修正（2026-12-27 21:30）
- 修正 `queue_full_eval.py`：只等 GPU5/6 中**任意一张**空闲即可启动（不再假设两张都空闲），并把实际空闲 GPU 列表 `--gpus` 传给 `eval_stream.py`；`eval_stream.py` 只向该列表轮询派发任务，不会误占仍在运行其他任务的 GPU。
- 确认主要指标采用**原始 RGB 侧视推理入口**（`--input-mode rgb`，`eval_inputs_rgb` → 原始白底侧视 RGB，经部署同一 BiRefNet 生成 alpha 后进入共享预处理），而非只用缓存 RGBA；缓存 RGBA 仅作为训练入口一致性对照。输出与汇总中显式记录 `input_mode` 与 `input_path`。
- 未重新渲染、未重新短训。

## 10. 全量评测结果（2026-12-28）

- 840/840 成功、0 错误；输入为原始 RGB 侧视入口（`input_mode=rgb`），70 对象 × 3 seeds × 4 臂。
- 组均值 F：pretrained 0.5337 / A 0.5344 / B 0.5340 / M 0.5283。
- 对象级 ΔF 中位：A −0.0053（改善 44.3%）、B −0.0012（48.6%）、M −0.0091（42.9%）；最大退化 A −0.149、B −0.233、M −0.247。
- **结论：M 未达到 T002 推荐条件**（未在对象级中位与多数对象上稳定优于 pretrained 与 B）；三臂差异均在噪声量级。按约束不自行延长训练或转 Shape。
- 详见 `docs/t002_20261228_FINAL.md`。

## 11. 待办（后续由用户决定）
1. GPU5/6 空闲 → 全量评测（840 任务，约 3–4 h）→ 按对象配对 delta、中位数、改善比例、最大退化、失败数汇总。
2. 若 M 稳定优于 pretrained 与 B（对象级中位 ΔF>0、多数对象改善、3 seed 一致、几何/失败无明显恶化）→ 推荐进入下一轮；否则如实报告未通过并分析原因。
3. 更新 `agent_exchange/results/T002.md` 为 COMPLETE 或 BLOCKED。
