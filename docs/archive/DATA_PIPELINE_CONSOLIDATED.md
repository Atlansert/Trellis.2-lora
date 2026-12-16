# 数据流水线汇总（pool1302）

> 合并来源：`DATA_STATUS_20261015.md`、`ENCODING_RESULT_20261015.md`、`PACKAGING_RESULT_20261016.md`、`DATA_AUDIT_POOL1302_20261016.md`。对应 JSON 记录仍在仓库根目录，未改动。

## 结论

- 数据池最终为 **1302 对象**：962 个带纹理、340 个纯几何；包含 69 个 identity 组（168 对象），训练/holdout 为 **1146/156**，holdout 为 115 textured + 41 geometry。
- 源几何、canonical 坐标、相机、渲染、完整性和目标配对审计通过；数据审计 PASS 只说明链路和监督目标自洽，**不等于模型质量或产品验收通过**。
- canonical 约定必须保持：raw 轴为 `(depth,index0,length,index1,up,index2)`，长度轴在 raw index 1；不得对 `canonical_geometry.npz` 追加 scale、normalization、镜像、垂直翻转或 ICP。

## 编码与质量证据

- shape encode/decode、SS encode 均为 1302/1302；SS 占据往返 IoU 的 min/median/max 均 1.0000，随机 16 对象独立 SS 重编码逐位一致（`max_abs_diff=0.0`）。
- canonical 支撑长轴为 index 1 的对象数 1302/1302；表面主轴偏角中位 1.06°、p99 4.43°、最大 10.78°。
- shape 对称表面距离中位约 `4.247e-05`、最大均值约 `1.051e-04`；这些是 encoder→decoder 的数据重建指标，不是 flow 生成质量。
- `manifest` 明确 `training_approved=false`、`pbr_encoded=false`；这代表当时的状态标记，不应被解释为编码失败。

## 切分与打包

- split schema 为 `trellis.pool-split-proposal.v1`，seed=42，目标 holdout=156；按 identity 单元和三重 cap 生成，身份组不拆分，双次生成字节一致。
- `training_data/pool1302/{train,holdout}` 已打包；全量核验 PNG 31248、NPZ 2604、JSON 1302、CSV 10，problems=0。
- SS 数据集实例化验证：train 1146 对象/2292 view pairs，holdout 156/312；shape train/holdout 为 1146/156。shape 数据集 import 需要可见 GPU。

## 历史问题与限制

- 旧 `multiview_1186` 视角缓存有 676 条（338 对象）把约 90°端视误标为侧视；pool1302 使用重算结果，不能复用旧缓存。
- `aesthetic_score=5.5` 是占位值，不是质量证据；`canonical_latent_root` 取 config，不随 `--data_dir` 自动切换。
- 删除/清理的详细清单和哈希仍由根目录 JSON 保存；不要根据历史“建议删除”文档擅自执行。
