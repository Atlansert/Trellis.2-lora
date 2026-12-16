# 修法 A：推理侧自适应取景（规则定义 + 多 seed 验证）

2026-10-17 · TRELLIS.2 / pool1302 · 状态：**规则已验证，源码改动待授权**

## 0. 结论（含对早前单 seed 结论的修正）

1. **取景是输出厚度的最大单因素**：4 张测试图 × 5 档取景（同一权重、seed42、12 步）得到
   `depth/length = 0.986 · h_frac − 0.0102`，**r = 0.901**（n=20，h_frac = 剪影高/画面边）。
   即"图看起来多胖，输出就多厚"，斜率几乎 1:1。
2. **但在 001 上，单 seed 结论不可信，A 的收益要小得多**（6 seed 复测）：

| cs | h_frac | depth/length（6 seed 均值±sd） | chamfer vs GT（均值±sd，min） |
|---|---|---|---|
| 1.00 | 0.2384 | **0.2029 ± 0.0172** | **0.02384 ± 0.00461**（0.01856） |
| 1.10 | 0.2173 | **0.1859 ± 0.0062** | **0.01927 ± 0.00201**（0.01761） |
| 1.20 | 0.1988 | 0.1941 ± 0.0149 | 0.02148 ± 0.00196（0.01971） |

   → 取景从 0.2384 压到 0.2173，厚度 −8%、chamfer −19%；**继续压到 0.1988 反而回升**，
   压到 0.1705（cs1.40）厚度到 0.147（接近 GT 0.1397）但高度被压扁、综合不再更优。
   早前基于单 seed 的"cs1.21 → −40% chamfer"是 seed 运气，**已作废**。
3. **第二个系统偏差取景救不了**：`up/length` 始终 0.170–0.174（各 cs 几乎不变），而 GT = 0.1954 → 车**偏矮**。
   这属于训练侧问题，见 `PLAN_DATA_FIX_B_20261017.md`。
4. **微调 vs 官方在该口径下没有显著优势**：同取景（cs1.21）官方 SS 0.02098 vs canon30 0.02086；
   uniform30 在 cs1.10 的 0.01927 领先幅度与噪声同量级。**不能宣称"微调显著更好"**；
   能说的是 uniform30 对取景更敏感（响应更陡）。
5. **A 的定位**：低风险止血 + 让不同取景的输入得到一致结果；**不是根治**，不改权重、不解决"横向不可观测"。

## 1. 规则定义（经验标定）

```
cs* = max(1.0, h_frac(cs=1.0) / H_STAR)          # h_frac = 前景高 / 画面边长
```

`H_STAR` 的取值依据：6 seed 下 001 的最优落在 h_frac ≈ 0.217（cs1.10）；池内训练条件图取景分布的
**p90 = 0.2123**（h̄=0.1713、median 0.1617）→ 两者一致，故取 **H_STAR = 0.213**。
注意：**目标是池内取景的上分位，不是均值**——把测试图压到训练均值（0.171）会让车明显变扁。

| 图 | aspect | h_frac(cs=1.0) | cs* | 备注 |
|---|---|---|---|---|
| 001 | 4.19 | 0.2384 | **1.12** | 6 seed 实测最优区 1.10–1.20 |
| 002 | 3.20 | 0.3125 | **1.47** | 旧数据单 seed 唯一样本在 1.587 最优 |
| 003 | 3.87 | 0.2581 | **1.21** | 无 GT，仅作参考 |
| 004 | 5.58 | 0.1791 | **1.00** | 已在目标内，不动 |

（`aspect = 前景宽/前景高`；h_frac 的前景判定必须用 **亮度 > 8**，`data_test/*.png` 的 alpha 是整幅不透明的。）

## 2. 实现方式

**（i）零侵入调用侧（已验证，推荐先用）**

```python
p = Trellis2ImageTo3DPipeline.from_pretrained('microsoft/TRELLIS.2-4B')
cs = auto_crop_scale(image, H_STAR=0.213)            # 按上面的规则
pre = p.preprocess_image(image, crop_scale=cs)       # 已按 cs 裁好
outs = p.run(pre, seed=42, preprocess_image=False)   # 关掉内部再裁
```

`pipeline.run(..., preprocess_image: bool = True)` 里默认用 `crop_scale=1.0` 再裁一次；
传入已裁好的图并置 `False` 即可绕过。实测脚本：`diagnostics/infer_001_uniform30_v1/infer_001_uniform30_shape20k.py`
（`ARMSET='grid' | 'framing' | 'seeds'`）。

**（ii）最小源码补丁（提议，尚未应用）** — 在 `trellis2/pipelines/trellis2_image_to_3d.py` 的 `run()` 中：

```python
if preprocess_image:
    cs = crop_scale if crop_scale is not None else auto_crop_scale(image, H_STAR=0.213)
    image = self.preprocess_image(image, crop_scale=cs)
```

（新增 `crop_scale: float | None = None` 形参 + `auto_crop_scale()` 工具函数，默认行为显式化。）

## 3. 复现与产物

```
# 取景扫描（base / canon30 对照，001）
python diagnostics/infer_001_uniform30_v1/infer_001_uniform30_shape20k.py results_infer/001_framing_arms_v1 framing data_test/001.png
# 四图 × 五档（A 规则标定）
python diagnostics/infer_001_uniform30_v1/infer_001_uniform30_shape20k.py results_infer/grid_framing_v1 grid <image>
# 6 seed 复测（cs 1.00/1.10/1.20 × seed 42..47）
python diagnostics/infer_001_uniform30_v1/infer_001_uniform30_shape20k.py results_infer/seeds_001_v1 seeds data_test/001.png
```

产物：`results_infer/grid_framing_v1/{001..004}/`、`results_infer/001_framing_arms_v1/`、
`results_infer/seeds_001_v1/`（每个臂含 `metrics.json`、`*_condition.png`、`*_mesh_raw.npz`、4 视角渲染）。

## 4. 局限

- `H_STAR` 只在 001 上有 6 seed 标定；002–004 只有单 seed，**规则对其它对象的泛化未验证**。
- 单 seed 厚度噪声 σ ≈ 0.015（约 ±1 体素），**任何单次对比都必须多 seed 才能下结论**。
- A 不改权重、不改变"侧视输入下横向不可观测"这一事实；对偏瘦对象（001 是池内 27.6 百分位）仍有系统性残余偏厚。
- 取景归一后 cond 有效分辨率下降（512 当量 →约 460），细节指标的代价未单独评估。