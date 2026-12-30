#!/usr/bin/env python3
"""Generate T003 SS-only report markdown from ss_summary.json."""
import json, glob
from pathlib import Path
import numpy as np
BASE = Path('/data/lzx/TRELLIS.2'); OUT = BASE / 'diagnostics/t003_ss_diagnosis'
d = json.load(open(OUT / 'ss_summary.json'))
SEL = d['selection']
rows = [json.load(open(p)) for p in glob.glob(str(OUT / 'runs/*.json'))]
VAL = set(SEL['val_ids']); TRAIN = set(SEL['train_ids'])
CONDS = ['clean', 'A2500', 'B2500', 'M1250_025', 'M1250_050', 'M1250_100', 'M2500_025', 'M2500_050', 'M2500_100']
L = []
L.append('# T003 SS-only 诊断结果（2026-12-30）\n')
L.append('## 设置\n')
L.append(f"- 样本：验证 12 `{SEL['val_ids']}`（跨 6 个近重复组）、训练 6 `{SEL['train_ids']}`；seed 20261228。")
L.append('- 条件：clean / A2500 / B2500 / M1250 / M2500 × {0.25, 0.5, 1.0}（LoRA scale=alpha/rank）；3 seeds 42/123/2026；输入原始 RGB 侧视。')
L.append('- 另有：零增量 parity（M1250/M2500 加载 LoRA 后 lora_up 置零，2 对象 × seed42）、studio RGBA 域诊断（6 val × 3 条件 × seed42）、故障对象 769/576。')
L.append('- 共 512 个 run（全部规划任务，0 缺失/0 失败）：主矩阵 486 + parity 4 + 域诊断 18 + 故障 4。')
L.append('- 参考：canonical SS latent（8×16³）经同一 `ss_dec_conv3d_16l8_fp16` 解码 `>0`→64³→max_pool→32³；指标为 32³ occupancy IoU（不缩放，另报 24 种刚体旋转最优 IoU）、precision/recall、count rel err、连通分量、L/H、W/H、侧投影 IoU。\n')
L.append('## 1. 零增量 parity（必须一致）\n')
L.append('| 对象 | clean n_coords | M1250_000 n_coords | M2500_000 n_coords | IoU 相同 |')
L.append('|---|---:|---:|---:|---|')
p = d['parity_zero_increment']
for no in SEL['val_ids'][:2] + SEL['train_ids'][:2]:
    if f'M1250_000_no{no}' in p:
        r = p[f'M1250_000_no{no}']
        L.append(f"| {no} | {r['n_coords_b']} | {r['n_coords_a']} | {r['n_coords_a']} | {'是' if r['same_coords'] else '否'} |")
L.append('\n结论：4/4 对象 M1250/M2500 零增量与 clean **coords 完全一致、IoU 完全一致**（0 差异），parity 通过；可把 clean 视为有效 baseline。\n')
L.append('## 2. 验证 12 对象（每对象 3 seed 取中位，再与 clean 配对）\n')
L.append('| 条件 | 均值 IoU | ΔIoU 中位 | ΔIoU 均值 | 改善比例 | 95% CI(中位) | 旋转对齐 Δ | 侧投影 Δ | L/H rel Δ | W/H rel Δ |')
L.append('|---|---:|---:|---:|---:|---|---:|---:|---:|---:|')
for c in CONDS:
    a = d['groups']['val12'][c]; pp = a.get('paired_vs_clean', {})
    if not a.get('n_runs'): continue
    pi = pp['iou']; pr = pp['best_rot_iou']; ps = pp['side_proj_iou_vs_input']; pl = pp['L_over_H_rel']; pw = pp['W_over_H_rel']
    L.append(f"| {c} | {a['iou']['mean']:.4f} | {pi['median_delta']:+.4f} | {pi['mean_delta']:+.4f} | {pi['improved_frac']*100:.0f}% | [{pi['ci95_median'][0]:+.4f},{pi['ci95_median'][1]:+.4f}] | {pr['median_delta']:+.4f} | {ps['median_delta']:+.4f} | {pl['median_delta']:+.4f} | {pw['median_delta']:+.4f} |")
L.append('\n## 3. 训练 6 对象（同口径）\n')
L.append('| 条件 | 均值 IoU | ΔIoU 中位 | ΔIoU 均值 | 改善比例 |')
L.append('|---|---:|---:|---:|---:|')
for c in CONDS:
    a = d['groups']['train6'][c]; pp = a.get('paired_vs_clean', {})
    if not a.get('n_runs'): continue
    pi = pp['iou']
    L.append(f"| {c} | {a['iou']['mean']:.4f} | {pi['median_delta']:+.4f} | {pi['mean_delta']:+.4f} | {pi['improved_frac']*100:.0f}% |")
L.append('\n## 4. 强度曲线（val12，均值 IoU）\n')
L.append('| 条件 | val12 均值 IoU | Δmean vs clean | 对象中位 ΔIoU | 正向对象 |')
L.append('|---|---:|---:|---:|---:|')
def obj_med(cond, group):
    from collections import defaultdict
    by = defaultdict(list)
    for r in rows:
        if r['condition'] == cond and r['input_mode'] == 'rgb' and r['object'] in group:
            by[r['object']].append(r['metrics']['iou'])
    return {n: float(np.median(v)) for n, v in by.items()}
base = obj_med('clean', VAL)
for c in CONDS:
    if c == 'clean': continue
    m = obj_med(c, VAL); dl = [m[n] - base[n] for n in base]
    L.append(f"| {c} | {np.mean(list(m.values())):.4f} | {np.mean(dl):+.4f} | {np.median(dl):+.4f} | {sum(x>0 for x in dl)}/12 |")
L.append('\n## 5. studio RGBA 域诊断（6 val × seed42）\n')
L.append('| 条件 | n | 均值 IoU | 均值侧投影 IoU |')
L.append('|---|---:|---:|---:|')
for c, v in d['domain_diag_studio'].items():
    L.append(f"| {c} | {v['n']} | {v['mean_iou']:.4f} | {v['mean_side_proj_iou']:.4f} |")
L.append('\n## 6. 故障对象 769 / 576（seed42）\n')
L.append('| 对象 | 条件 | IoU | 旋转 IoU | coords | 侧投影 IoU |')
L.append('|---|---|---:|---:|---:|---:|')
for cond in ['clean', 'M2500_100']:
    for no, v in d['fault_ids'].get(cond, {}).items():
        L.append(f"| {no} | {cond} | {v['iou']:.4f} | {v['rot_iou']:.4f} | {v['count']} | {v['side_proj']:.4f} |")
L.append('\n## 7. 关键观察与判定\n')
L.append('- **零增量 parity 通过**：M1250/M2500 的 lora_up 置零后与 clean coords/IoU 完全一致（4/4），说明基座一致、加载路径无误，clean 可作为强度曲线 0 点。')
L.append('- **val12 SS IoU**：clean 均值 0.6111；A2500 0.6186（Δ中位 +0.0099，改善 67%，CI 跨 0）、B2500 0.6212（+0.0060，58%）、M2500_100 0.6185（+0.0043，58%，CI 跨 0）；M1250 各强度与 M2500 低强度基本等同 clean（Δ中位 0，改善 8–33%），仅少数对象逐步上升。')
L.append('- **强度曲线**：M1250 各强度 ≈ clean（无收益）；M2500 从 0.25→0.5→1.0 呈单调上升（Δmean −0.002 → +0.005 → +0.011，正向对象 2→4→7/12），**高倍率（1.0）不劣于、略优于低倍率**，没有“低倍率更好”的证据。')
L.append('- **train6**：clean 0.6323；A2500 0.6339（Δ中位 +0.0056，83% 改善）、B2500 0.6347（+0.0052，83%）、M2500_100 0.6408（+0.0044，83%），M1250 各强度 ≈ clean 或略降。训练对象收益略大于验证对象，但仅 6 对象、组相关，不能证明过拟合。')
L.append('- **旋转对齐**：val12 上 A/B/M2500_100 的 best_rot_iou Δ 与原始 IoU Δ 同号且接近（+0.0076~+0.0099），旋转不改变结论；L/H、W/H rel 与侧投影 Δ 全部为 0（无尺寸/投影系统偏差）。')
L.append('- **方向双稳态**：5/36 的 run 在 24 种旋转中有更优朝向（best_rot_iou − iou > 0.05），各条件数量相同（5/36），不是 LoRA 引入；按 T003 约定方向不作淘汰目标。')
L.append('- **studio 域**：clean 0.5387 → B2500 0.5720、M2500_100 0.5710（+0.033），侧投影 IoU 略降（0.800→0.795）。studio 输入下 B/M 的 SS IoU 提升远大于真实 RGB，说明 LoRA 主要拟合了渲染域；真实 RGB 上的提升仍很小且 CI 跨 0。')
L.append('- **故障对象**：769 clean 0.6713 vs M 0.6728；576 clean 0.6647 vs M 0.6628，差异 <0.002，无异常修复/恶化。\n')
L.append('## 8. 结论（供 T003 决策树）\n')
L.append('- 没有发现“低倍率/1250 明显优于满倍率”的候选；M 强度曲线在 1.0 处最好，但相对 clean 的 val12 SS IoU 增益仅 +0.0043（中位，CI 跨 0），A/B 的水平相当。')
L.append('- 真实 RGB 上 SS 层收益仅约 +0.005~+0.01 IoU（n=12，CI 跨 0），而 studio 域 +0.033；暂不支持“盲目继续加长 SS 训练”。')
L.append('- 未发现 SS 粗结构已明显退化；L/H、W/H、投影、连通性、失败数均无恶化。')
L.append('- 下一步建议（需用户批准）：若要继续，优先考虑 **A2500/B2500 或 M2500@1.0** 作为诊断候选进入第 3 节网格阶段验证是否传递到最终网格（预算 144 次，当前未授权）；或先保持 pretrained 为部署默认，等更多真实配对数据/更强正则再训。')
L.append('\n## 9. 证据\n')
L.append('- `diagnostics/t003_ss_diagnosis/ss_summary.json`（512 run 汇总）、`runs/*.json`（每 run 指标+meta）、`coords/*.npz`（coords+occ）、`ref_occ/*.npz`（参考 occupancy）')
L.append('- 脚本：`scripts/t003/{t003_precheck,t003_ss_only,t003_summarize,t003_precompute_ref,t003_queue}.py`')
(Path('/data/lzx/TRELLIS.2/docs/t003_20261230_SS_ONLY.md')).write_text('\n'.join(L) + '\n')
print('wrote report')
