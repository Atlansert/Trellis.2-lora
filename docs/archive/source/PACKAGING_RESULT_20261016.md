# 打包与划分交付（pool1302） — 2026-10-16

## 一句话结论
用修正口径重算视角偏角后，把 1302 对象池打包成两个训练就绪的数据集根
`training_data/pool1302/{train,holdout}/`，布局与旧 `multiview_1186` 同构；
`train` 1146 对象、`holdout` 156 对象，与划分提案 v3 逐对象一致；全部文件经哈希复核
（0 问题），SS 与 shape 两个真实数据集类均能用真实 config 实例化并取出合法样本。
**训练尚未开始**（无 `training_approved`，等待下一步指令）。

## 产物清单
| 路径 | 内容 |
|---|---|
| `training_data/pool1302/train/` | 1146 对象（3.5 GB） |
| `training_data/pool1302/holdout/` | 156 对象（477 MB） |
| `training_data/pool1302/PACKAGE.json` | 逐对象记录 + 全部溯源哈希 |
| `training_data/pool1302/_caches/view_cache.json` | 1302 × 24 视角偏角 + 前景宽高比 |
| `training_data/pool1302/_caches/view_selection.json` | 每对象入选视角 + 与宽高比裁决的对照 |
| `diagnostics/pool_package_v1/build_pool1302.py` | 打包脚本（caches/select/emit/verify） |
| `diagnostics/pool_package_v1/crosscheck_offaxis.py` | 新旧偏角口径交叉核对 |
| `diagnostics/pool_package_v1/VIEW_OFFAXIS_CROSSCHECK.json` | 核对结论 + 逐条证据 |
| `diagnostics/pool_package_v1/loadcheck.py` / `loadcheck.json` | 真实数据集实例化验证 |
| `configs/gen/ss_flow_lora_64_canon_axis10_pool1302.json` | SS 配方（train 根） |
| `configs/gen/ss_flow_lora_64_canon_axis10_pool1302_holdout.json` | SS 配方（holdout 根，评测用） |
| `configs/gen/shape_flow_lora_1024_v2_pool1302.json` | shape 配方（与 v2 同参） |
| `scripts/run_ss_lora_pool1302_canon_axis10.sh` | SS 微调启动器（默认 GPU6） |
| `scripts/run_shape_lora_pool1302_v2.sh` | shape 微调启动器（默认 GPU7） |

每个 split root 的布局：
```
metadata.csv                                  （每个 roots 子目录都放一份，见下）
renders_cond_t/<id>/  24 张 RGBA 512×512 PNG + transforms.json
renders_cond_t/_view_offaxis.json            {id: {png名: 偏角度}}
renders_cond_t/_view_aspect.json             {id: {png名: 前景宽高比}}
renders_cond_t/metadata.csv
ss_latents_canon/<id>.npz                    key='mean'，(8,16,16,16) fp32
ss_view_latents_index/<id>/INDEX.json        规范帧模式的枚举目录（见"已知取舍"）
shape_latents/shape_enc_next_dc_f16c32_fp16_1024/<id>.npz
```
`id = sha256(池内 mesh_textured_pbr.glb)[:16]`，1302/1302 与 `mesh_sha256[:16]` 吻合且无碰撞。

## 验证证据（全部实测，非推断）
1. **哈希复核 0 问题**：31248 张 PNG 与各自 `transforms.json` 内嵌 `png_sha256` 一致；
   2604 个 npz 与池内 `ss_mean.npz`/`shape_mean.npz` 逐字节相同；1302 个
   `transforms.json` 与池 manifest 的 `transforms_sha256` 一致；10 个 `metadata.csv` 行集与 split 一致。
2. **真实数据集实例化**（`CUDA_VISIBLE_DEVICES=6`，仅 import，不启 kernel、不占显存）：
   - SS train：1146 对象 / **2292 视角对**（1146×2），`x_0 (8,16,16,16)` + `cond (3,512,512)`
   - SS holdout：156 对象 / **312 视角对**
   - shape train / holdout：1146 / 156 对象，coords `(N,3)` / feats `(N,32)` + `cond (3,1024,1024)`
   - 不变量：`SS kept-side-view histogram (train): {2: 1146}`（每对象恰好 2 个侧视角）
3. **视角偏角重算与旧口径一致**：`median |delta| = 0.000000°`，70.7% 逐位相同。
4. **划分一致**：`SPLIT_PROPOSAL_20261015.json` sha `d5f5e627…` 校验通过；train/holdout 对象集
   与包内一致；每个 split 内 69 个同身形分组完整、holdout 同时含带纹理与纯几何对象。

## 关键发现：旧 `_view_offaxis.json` 缓存有真实缺陷（约 26% 的对象）
- 旧 `multiview_1186/renders_cond_t/_view_offaxis.json`（已随该数据集删除）是 `max_view_offaxis`
  过滤的唯一依据。本次重算发现：**676 条"对象-视角"记录把端视（约 90°）标成了侧视（0.3°–2°）**，
  涉及 **338 个对象 = 池的 25.96%**。
- 裁决用的是与角度无关的独立证据——渲染剪影前景宽高比：这 676 条里，旧标注视角的剪影宽度
  **无一例外**都远低于该对象的最大剪影宽度（`all_legacy_wrong_verdicts_true: true`）。
  例：`1941c2e0-CRH6F-0409-Side_Front` 旧值说 view 6/18 是侧视（0.581°），
  实测 view 6/18 宽高比 0.8/1.0，而 view 0/12 是 7.0/7.0。
- 后果：旧 axis10 配方在那些对象上，实际是拿**端视图**当条件图去监督**规范帧**目标。
  这解释了此前"残余翻转集中在某些对象"的现象来源之一。
- 因此 pool1302 使用重算值，**不能**沿用旧缓存；`VIEW_OFFAXIS_CROSSCHECK.json` 逐条保留了证据。

## 重算口径（复现旧定义，不是新发明）
旧 `data_toolkit/build_ss_canonical_contract.py::pose()` 对**逐视角 64³ 体素**做 PCA：
`c = coords[:, [2,0,1]]`（画面竖直/画面水平/视深）后 `angle = arccos(|主轴 · e1|)`，
e1 = 画面水平轴。本次用**规范帧 64³ 支撑**（`ss_support64.npz`）的 PCA 长轴 â 与渲染帧的
`camera_right_world` ĥ 直接计算同一量：`angle_v = arccos(|â · ĥ_v|)`；对水平长轴二者严格等价。
逐对象复核：`NZJ_03_P` 旧 manifest view 0/12 = 0.645°/0.645°、`eigen_ratio` 38.07，
本脚本 0.645°/0.645°、38.07，完全一致。

## 宽高比裁决的 120 个"不重合"对象：设计如此，不是缺陷
1302 个对象里 1182 个的"最大宽高比视角"落在重算选出的侧视对内；剩下 120 个落在相邻 15° 档
（如 view 0 宽高比 4.67 vs view 1 的 5.00，比值中位 0.934）。这正是配方注释警告的情形——
"宽高比过滤会把 30°/45° 斜侧视留下来，那些图看起来都像长车，目标朝向却差几十度"，
故按角度（而非宽高比 argmax）选视角是**有意为之**。

## 已知取舍（必须知道，否则会误判）
1. **渲染是复制不是软链**（2.87 GB PNG，共 3.13 GB 渲染字节）：换成数据集自洽、可独立归档，
   代价是占盘。若日后要省盘，`data_for_train/<name>/` 里的同名文件是唯一源，删池前须先改软链。
2. **`ss_view_latents_index/` 是枚举目录，不是逐视角潜变量**：池只编码了规范帧目标，
   逐视角 SS 潜变量不存在。`latent_frame='canonical'` 时数据集该目录只做 `isdir` 枚举，
   不读逐视角文件，故命名刻意与旧的 `ss_latents_views_canon` 区分，避免暗示逐视角数据存在。
   若日后切到 `latent_frame='view'`，该对象会被静默跳过（`valid` 为空），需先补逐视角编码。
3. **`renders_cond_t/` 目录条目数 = 对象数 + 3**（`_view_offaxis.json`、`_view_aspect.json`、
   `metadata.csv`）。`ls | wc -l` 得 1149/159 是正常的，对象数是 1146/156。
4. **`canonical_latent_root` 写在 config 里，不随 `--data_dir` 走**：SS 数据集从
   config.args 读该路径，因此 train/holdout 各需一份 config（已提供 `_holdout` 版）。
   忘了换会静默得到 0 对象（数据集对缺失的规范帧 latent 是 `continue`，不报错）。
5. **`aesthetic_score` 恒为 5.5**：这是池沿用的占位常量（legacy metadata 1182 行也全是 5.5），
   不是实测美学分。它只用于 `>= 4.5` 的门限，满足即可；不要当作质量证据引用。
6. **shape 数据集实例化需要一张可见 GPU**：其 mixin 链会 import `flex_gemm`，后者在
   **import 期**调用 `torch.cuda.get_device_name()`。纯 import、不启 kernel、不占显存。
7. **`real_view_prob=0.75` 在本池等价于均匀采样**：1302 个对象的 24 帧全部标记 `is_real: true`。

## 脚本修订与溯源（不要误读）
`PACKAGE.json` 的 `source.builder_sha256 = ee1dfa158191416b4c81fd8c20339bb5dfa0ad31c1f3c44b0cdc953b95dfc89f`
是 **emit 运行那一刻**生成产物的脚本版本。其后脚本又修了两处**取数/验证**缺陷：
1. `emit` 从 `view_selection.json` 取 `angles`/`aspects`，而这两个键实际在 `view_cache.json` 里
   → `KeyError: 'angles'`（首次 emit 失败，未产生任何产物）；
2. `verify` 的 counts 比较把 `PACKAGE.json` 里的 `total` 键也算进去 → 假报错 1 条。
当前磁盘版本为 `9a009f8da37ddce7840509d32690311df2e4f5339459680612b3495f9f63b149`。
两处修改都不改变已落盘产物：产物由 emit-time 版本写出，且已被 verify **全量哈希复核**（0 问题）。
两个哈希都记在 `PACKAGING_RESULT_20261016.json` 的 `provenance_hashes` 里
（`builder_sha256_at_emit_time` / `builder_sha256_current`）。

## 已批准的补丁：`stage_done` 重复哈希（实测口径，不夸大）
`diagnostics/data_rebuild_batch_v1/encoding_prepare/batch_encoding_contract.py`
`71f4aea1dbf04df00bf1be2b99808d0bb81bbdca15f3ed879a7acc01075af781`
→ `d89602dd02e4896416f61258ce11220e166d2dacf490a5c24e77f5ac306768ae`（r2，旧版留 `.prev_20261016`）。
- 改动：checkpoint 依赖校验改为按 `(path, size, mtime_ns)` 记忆化（`dep_sha`），
  产物文件仍走无缓存的 `sha()`。首次见到文件仍做全量哈希。
- **实测**（40 对象 × 3 阶段 = 120 次 `stage_done`）：冷 4.15 s → 热 1.50 s，
  每对象 0.0346 s → 0.0125 s（约 2.8×）。缓存条目 8 个（enc/dec 的 `.json` + `.safetensors`）。
- 更正先前的说法：省下的不是"2.4 TB 重复读取"，因为**产物文件哈希仍是开销主体**；
  被记忆化的只有 checkpoint 依赖那一部分。该补丁值得做（去除无谓 I/O），但收益按上表实测。
- 该模块哈希未被任何产物记录（pool manifest 只记 validation sha 与
  `encode_targets_all.py` 的 sha），故不影响 `pool_targets_v2` 既有溯源。

## 下一步（等待指令，未擅自开始）
- 启动 SS 微调：`bash scripts/run_ss_lora_pool1302_canon_axis10.sh 6`
- 启动 shape 微调：`bash scripts/run_shape_lora_pool1302_v2.sh 7`
- 纹理/PBR 目标（962 个带纹理对象）**按指示暂不做**，见 `PENDING_TEXTURE_WORK.md`。
