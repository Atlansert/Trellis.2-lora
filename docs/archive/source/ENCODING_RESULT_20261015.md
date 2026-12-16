# TRELLIS.2 目标编码结果（2026-10-15，全量重编）

> 范围：用修正口径（proper raw depth/length/up，无旧置换）对重渲后的 **1302** 对象池重新生成训练目标。
> **本文件不等于训练批准**：`training_approved` 全链路为 `false`，模型质量未评价。

## 一、阶段完成度

| 阶段 | 提交 | 说明 |
|---|---:|---|
| shape encode | 1302/1302 | 双网格1024 + shape 后验均值 + 64³支撑 |
| SS encode | 1302/1302 | canonical 单目标（训练用的 SS latent） |
| shape decode 往返 | 1302/1302 | 仅验证用，非训练输入 |

SS 目标自洽（编码→解码占据往返 IoU）：min 1.0000 / 中位 1.0000 / max 1.0000，低于 0.98 者 0 个。

## 二、shape 往返几何误差（512 面积采样到精确三角距离）

| 方向 | 均值的中位 | 最大 mean | 最大 p95 | 最大 max |
|---|---:|---:|---:|---:|
| source_to_decode | 5.132e-05 | 1.138e-04 | 4.661e-04 | 4.804e-03 |
| decode_to_source | 3.361e-05 | 9.633e-05 | 4.390e-04 | 3.279e-03 |
| symmetric | 4.247e-05 | 1.051e-04 | — (未采集 null) | — (未采集 null) |

## 三、耗时与产物完整性

- encode 单对象：中位 3.12s，最大 8.37s
- decode 单对象：中位 13.32s，最大 32.49s
- decode 产物全量哈希复核：2604 个文件，**不一致 0 个**（耗时 0.7 分钟）
- 面积加权表面主轴相对 +Y 的偏角（encode/decode 记录同一公式，n=1302）：中位 1.06°、p99 4.43°、最大 10.78°；>5° 的对象 9 个，>20° 的 0 个
- decode 后偏角与源几何一致：|decoded−source| 最大 0.2256°、中位 0.00251°（解码未引入额外偏转）
- 该偏角是资产自身质量分布属性（车头/裙板等非对称），不改变支撑主轴；SS 支撑与规范几何的 index1 长轴判定 1302/1302 通过

往返误差最大（对称平均表面距离）的 12 个对象：

| 对象 | 对称平均表面距离 |
|---|---:|
| Concept_002_manual | 1.051e-04 |
| CRH1E_manual | 8.654e-05 |
| CR200J_D_01_P | 8.036e-05 |
| DDJ2_10_P | 7.182e-05 |
| CRH0307-0001-04_P | 7.124e-05 |
| Concept070_CR200型动车组 FXD3-J0312 兰局_P | 7.055e-05 |
| NDJ3-07_P | 7.053e-05 |
| NDJ3-10_P | 6.751e-05 |
| NDJ3-03_P | 6.725e-05 |
| CR200J1-06_P | 6.694e-05 |
| DDJ1_10_P | 6.478e-05 |
| CR200J_D_02_P | 6.444e-05 |

## 四、记录与校验

- finalize：已执行 rc=0
- manifest：assets=1302，validation_sha256=ca5c4a179914b7afa8cfc7e1835d663e7c3136bc092f3e6a89d5c02a3b9c243d，training_approved=False
- 全池轴约定：SS 支撑与规范几何长轴均落在 index 1（1302/1302，0 例外）
- 独立重算：随机 16 对象从 ss_support64 重编码，与已提交 ss_mean **逐位相等**（max_abs_diff 0.0）

## 五、边界与未完成

- decode 只是往返验证；纹理（PBR）目标未编码（`pbr_encoded: false`）。
- SS 阶段提交记录未写 `elapsed_seconds`（脚本 `run_ss` 未记录），吞吐只用提交 mtime 近似。
- 训练数据打包、按同名车号整组划分、canonical 契约与 `_view_offaxis.json` 均**未开始**，需另行批准。

## 六、更正与可复现性补充

**更正 1（字段表示）**：`surface.symmetric.max_p95` / `max_max` 原写 `0.0`，实际为**未采集**——symmetric 聚合只统计对称平均表面距离的均值。已改为 `null` 并在 `ENCODING_RESULT_20261015.json` 的 `corrections` 中留痕；测量值本身未改动，两个方向的 p95/max 完整保留在 `source_to_decode` / `decode_to_source`。生成工具 `finalize_and_report.py` 已同步修正（该工具不参与 manifest 溯源）。

**更正 2（脚本完整性）**：`encode_targets_all.py` **未被修改**，manifest 记录的 `encode_script_sha256 = e44888a6cc29e1f3…` 仍然有效；SS 阶段缺 `elapsed_seconds` 属 `run_ss()` 的既有缺陷，只能在**下一次运行的新脚本修订**中补齐（本轮不改，避免记录失效）。

**分割提案的可复现性**：`SPLIT_PROPOSAL_20261015.json` 已重制为 version 3，规则、完整 train/holdout 清单、自检结果与脚本哈希全部内嵌；生成器 `diagnostics/pool_split_v1/build_split.py`（sha256 `ad5c653c23afd180…`）可重跑复现。真实规则是**带三重上限（cap_total=156 / cap_tex=115 / cap_geo=41）的 hash 序贪心**，不是"取前 N 个 unit"——因此按前缀取样会得到 153/154/157 而非 156。连跑两次输出字节一致，与 v2 留出集 **156/156 完全相同**（v2 存档：`diagnostics/pool_split_v1/PROPOSAL_v2_archive.json`）。
