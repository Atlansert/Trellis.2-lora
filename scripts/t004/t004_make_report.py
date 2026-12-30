#!/usr/bin/env python3
"""Generate T004 report markdown from t004_offline_audit outputs."""
import json, csv
from pathlib import Path
import numpy as np
OUT = Path('/data/lzx/TRELLIS.2/diagnostics/t004_offline_audit')
S = json.load(open(OUT / 'summary.json'))
I = json.load(open(OUT / 'integrity.json'))
P = json.load(open(OUT / 'parity_exact.json'))
F = json.load(open(OUT / 'final_relationship.json'))
DOM = list(csv.DictReader(open(OUT / 'paired_domain.csv')))
PX = list(csv.DictReader(open(OUT / 'proxy_alignment.csv')))
M = [json.loads(l) for l in open(OUT / 'metrics_recomputed.jsonl')]
import sys; sys.path.insert(0, '/data/lzx/TRELLIS.2')
SEL = json.load(open('/data/lzx/TRELLIS.2/diagnostics/t003_ss_diagnosis/selection.json'))
VAL = set(SEL['val_ids']); TRAIN = set(SEL['train_ids'])
CONDS = ['clean', 'A2500', 'B2500', 'M1250_025', 'M1250_050', 'M1250_100', 'M2500_025', 'M2500_050', 'M2500_100']
L = []
L.append('# T004：T003 SS-only 结果 CPU 离线复核与阶段归因（2026-12-30）\n')
L.append('## 设置与数据完整度\n')
L.append('- 只读 CPU 复核，未运行任何 GPU 推理/训练/渲染；不修改原始 `diagnostics/t003_ss_diagnosis/`。输出在 `diagnostics/t004_offline_audit/`。')
L.append(f"- 完整性：期望 512 个 run 键，找到 512，缺 {len(I['missing'])}、多 {len(I['extra'])}；坐标/occupancy/输入 sha/scale/权重一致性检查 {I['coord_issue_count']} 个问题、权重或 scale 问题 {I['scale_or_weight_issue_count']} 个。")
L.append('- 坐标检查：全部 shape=(N,4) int16、batch 列=0、索引 0–31、无重复行、occ 与 coords 重建逐元素一致。')
L.append(f"- T002 交叉核对：val12 上 T002 的 `ss_coords` 与 T003 `n_coords` **{I['t002_ss_coords_matches']['match']}/{I['t002_ss_coords_matches']['total']} 一致**（同输入、同 seed、同权重/协议）。")
L.append('- code_hash 有 5 个值：源于脚本修复后分批运行（12-28 首次 smoke 1 条、12-29 修正 parity 后 clean/A/B 177 条、12-30 修正 validate 后 M 225+108 条）；每个 hash 对应的时间窗和条件可区分，坐标/输入/权重核对均一致。\n')
L.append('## 1. 零增量 parity（逐元素、非仅数量）\n')
L.append('| 对象 | 条件 | n_coords | exact_equal(coords) | symdiff | SHA256 相同 | occ 逐元素相同 |')
L.append('|---|---|---:|---|---:|---|---|')
for r in P['pairs']:
    L.append(f"| {r['object']} | {r['condition']} | {r['n_coords_a']} | {'是' if r['exact_equal_coords'] else '否'} | {r['symdiff_rows']} | {'是' if r['sha256_a']==r['sha256_b'] else '否'} | {'是' if r['occ_exact_equal'] else '否'} |")
L.append(f"\n**结论**：all_pass = **{P['all_pass']}**。4 组对比的 coords 与 occupancy 均逐元素完全一致（0 差异、SHA 相同），parity 通过；clean 是有效 baseline，SS-only 强度曲线结论不受加载问题影响。\n")
L.append('## 2. 修正后的指标口径\n')
L.append('- 3D occupancy：32³ IoU/precision/recall、体素数相对误差、26 邻域连通分量/最大分量比例；raw 轴 `(depth,length,up)` 的 L/H、W/H，以及 **24 种 proper rotation 对齐后**的 L/H、W/H（只旋转、不缩放；取与参考 occupancy IoU 最高的旋转）。')
L.append('- 2D 投影（修正 T003 问题）：occupancy 侧投影 `occ.any(axis=0)` 得 `(length, up)`，转成图像 `flipud(proj.T)` → row=up（上为高）、col=length；与真实侧视 mask（缓存 RGBA alpha>204，与部署 BiRefNet 口径一致；RGB 与原白底侧视逐像素相同已验证）比较。**统一画布、等比缩放（长轴 80px）、中心对齐**（另算底边对齐作为对照：clean proj IoU 0.693 vs 中心对齐 0.728，各条件均约 0.693，结论不变），保留长宽比，不把两图独立拉伸到方图。另给 IoU/precision/recall、归一化边界 chamfer、L/H 差。')
L.append('- 真图 mask 用已保存 alpha（未新增模型推理）；alpha 与参考图一致性在 T002 已验证。方向无关诊断：左右镜像 + 旋转对齐投影，分别单列，不替代原向分数。\n')
L.append('## 3. 验证 12 对象（每对象 3 seed 中位后配对 clean；另列全部 seed 均值）\n')
L.append('| 条件 | n | IoU 全部seed均值 | IoU 对象中位均值 | ΔIoU 中位(配对) | 改善 | 95%CI | 旋转对齐 ΔIoU |')
L.append('|---|---:|---:|---:|---:|---:|---|---:|')
for c in CONDS:
    g = S['groups']['val12'][c]; p = g['iou']['paired_vs_clean']; pr = g['best_rot_iou']['paired_vs_clean']
    L.append(f"| {c} | {g['n_runs']} | {g['iou']['allseed_mean']:.4f} | {g['iou']['per_obj_median_mean']:.4f} | {p['median']:+.4f} | {p['improved_frac']*100:.0f}% | [{p['ci95_median'][0]:+.4f},{p['ci95_median'][1]:+.4f}] | {pr['median']:+.4f} |")
L.append('\n## 4. 修正后的 2D 侧投影指标（val12，配对 vs clean）\n')
L.append('| 条件 | proj IoU 均值 | 配对中位 Δ | 改善 | proj chamfer | L/H 误差（gen-ref，原向） | L/H 误差（旋转对齐后） |')
L.append('|---|---:|---:|---:|---:|---:|---:|')
for c in CONDS:
    g = S['groups']['val12'][c]; pc = g['proj_iou']['paired_vs_clean']
    L.append(f"| {c} | {g['proj_iou']['allseed_mean']:.4f} | {pc['median']:+.4f} | {pc['improved_frac']*100:.0f}% | {g['proj_chamfer_norm']['allseed_mean']:.4f} | {g['proj_L_over_H_err']['allseed_mean']:+.3f} | {g['proj_L_over_H_err_aligned']['allseed_mean']:+.3f} |")
L.append('\n- 结论：**2D 侧轮廓与长高比在真实图上没有可辨改善，也没有系统恶化**。proj IoU 的配对中位 Δ 全部为 0（仅个别 seed 级 0.001 量级），proj chamfer 不变；raw 向 L/H 误差均值 −1.20（各条件相同，生成体素 L/H 普遍偏短），旋转对齐后 −0.89 仍相同；改善对象均 <25%。')
L.append('- 注：raw L/H 误差的 −1.20 主要是若干对象（13/111/540）单 seed 出现轴错乱/短粗（L/H 1.0–1.33 vs ref 5.2–6.6），属双稳态/朝向问题，各条件相同；旋转对齐后仍存在 −0.89，主要来自 32³ 网格量化（生成 L/H 常见 5.33 vs 参考 photo 5.5–6.6）。')
L.append('- 生成体素 L/H、W/H 与参考的分布：aligned L/H 常见 (5.33,1.0)（20–21/36）或 (4.0,0.75)（8/36）；参考为 (5.33,1.0)（33/36）。over_thick 比例 clean 16.7% → LoRA 13.9%（无恶化）。\n')
L.append('## 5. 训练 6 对象（对照）\n')
L.append('| 条件 | IoU 全部seed均值 | IoU 对象中位均值 | ΔIoU 中位(配对) | 改善 |')
L.append('|---|---:|---:|---:|---:|')
for c in ['clean', 'A2500', 'B2500', 'M1250_100', 'M2500_100']:
    g = S['groups']['train6'][c]; p = g['iou']['paired_vs_clean']
    L.append(f"| {c} | {g['iou']['allseed_mean']:.4f} | {g['iou']['per_obj_median_mean']:.4f} | {p['median']:+.4f} | {p['improved_frac']*100:.0f}% |")
L.append('\n## 6. 近重复组稳定性（val12，组内配对中位 ΔIoU）与 leave-one-group-out\n')
L.append('| 条件 | ' + ' | '.join(f'组{g}' if g != '-1' else '无组' for g in sorted(S['by_group']['A2500'])) + ' | LOO 范围 |')
L.append('|---|' + '---|' * (len(S['by_group']['A2500']) + 1))
for c in ['A2500', 'B2500', 'M2500_100']:
    cells = []
    for gk in sorted(S['by_group'][c]):
        v = S['by_group'][c][gk]; cells.append(f"{v['median_delta']:+.3f} ({v['improved']}/{v['n']})")
    loo = [v['median_delta'] for v in S['leave_one_group_out'][c].values()]
    L.append(f"| {c} | " + ' | '.join(cells) + f" | [{min(loo):+.4f}, {max(loo):+.4f}] |")
L.append('\n- 6 个组中 3 个一致正（组16、组5 全部对象正；组13 部分正），2 个略负（组8、组18），无组对象 2 个中 1 正。没有跨组一致胜出的条件；A/B/M2500@1.0 组模式几乎相同。\n')
L.append('## 7. 渲染域 vs 真实域（同 6 对象、seed42、clean/B/M2500@1.0）\n')
L.append('| 对象 | 条件 | ssΔ(studio) | ssΔ(rgb) | 差(studio−rgb) | projΔ(studio) | projΔ(rgb) |')
L.append('|---|---|---:|---:|---:|---:|---:|')
for r in DOM:
    L.append(f"| {r['object']} | {r['condition']} | {float(r['ss_iou_delta_studio']):+.4f} | {float(r['ss_iou_delta_rgb']):+.4f} | {float(r['diff_studio_minus_rgb']):+.4f} | {float(r['proj_iou_delta_studio']):+.4f} | {float(r['proj_iou_delta_rgb']):+.4f} |")
L.append('\n- 同一 6 对象 seed42 下：B2500 的 ssΔstudio 均值 +0.0333、ssΔrgb +0.0445；M2500_100 +0.0323 / +0.0271。**与 T003 的“studio 收益远大于真实 RGB”不同**——在固定同 6 对象/同 seed 下两者量级相当，T003 中 studio(+0.033) 与真实(+0.005~0.01) 的差异主要来自分母不同（6 单 seed vs 12×3）与对象集合不同。真实 RGB 的 projΔ 仍为负（−0.009 / −0.002），studio 的 projΔ 为正（+0.014）。\n')
L.append('## 8. proxy（Meshy 代理）与输入图一致性\n')
L.append('| 对象 | 组 | proxy occ vs 输入 IoU | render vs 输入 IoU | occ vs render IoU | occ L/H 误差 |')
L.append('|---|---:|---:|---:|---:|---:|')
for r in PX:
    gk = r['group'] if r['group'] != '-1' else '无'
    rv = f"{float(r['proxy_render_vs_input_iou']):.3f}" if r['proxy_render_vs_input_iou'] else '—'
    orv = f"{float(r['proxy_occ_vs_render_iou']):.3f}" if r['proxy_occ_vs_render_iou'] else '—'
    L.append(f"| {r['object']} | {gk} | {float(r['proxy_occ_vs_input_iou']):.3f} | {rv} | {orv} | {float(r['proxy_occ_L_over_H_err']):+.2f} |")
L.append('\n- proxy 渲染侧视与真实输入轮廓 IoU 均值 **0.965**（12 个有 geo 渲染的对象），但参考 canonical occupancy 的侧投影与输入轮廓 IoU 只有 **0.800**（vs render 自身 0.788）。说明 **canonical SS 32³ 参考本身与照片存在约 0.20 IoU 的偏差**（大多来自体素量化/视角投影/遮挡），proxy 渲染不是问题源；SS 层指标（clean 均值 0.611）已在相对“不完美参考”的尺度上评估。profile 偏差按对象 0.71–0.85，组 5（36/82）与组 13/18 偏差最大；proxy L/H 误差 −0.12~−1.23（参考体素也偏短）。\n')
L.append('## 9. 已有 T002 最终网格对照（144 条已记录）\n')
L.append('| 臂 | 对象数 | Spearman(SS ΔIoU, final ΔF) | SS+ & F+ | SS+ & F− | final ΔF 均值 | SS ΔIoU 均值 | final ΔF 对象中位 | SS ΔIoU 对象中位 |')
L.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for a in ['A', 'B', 'M']:
    v = F[a]
    L.append(f"| {a} | {v['n_objects']} | {v['spearman_ss_vs_final']:+.3f} | {v['ss_pos_final_pos']} | {v['ss_pos_final_neg']} | {v['final_F_delta_mean_allseeds']:+.4f} | {v['ss_iou_delta_mean_allseeds']:+.4f} | {v['final_F_delta_median_obj']:+.4f} | {v['ss_iou_delta_median_obj']:+.4f} |")
L.append('\n- 144 条 = val12 × 3 seeds × 4 臂，与 T002 全量 840 行按 (arm,no,seed) 匹配；T002 最终网格为独立推理（同输入/seed/权重配置，但 SS coords 与 T003 独立采样，**不是同 coords 续接**）。')
L.append('- LoRA 的 SS IoU 微增（Δ+0.007~0.010）在最终网格上并未对应正收益：A 的 final ΔF 中位 −0.0129、B +0.0011、M −0.0039；Spearman 相关性 A 为负、B≈0、M≈0.17。SS→final 之间没有可辨传递，且两者不是同 coords 配对，无法判定 Shape 是否为根因（需固定 SS coords 的 Shape 对照，未授权）。\n')
L.append('## 10. 结论\n')
L.append('1. **完整性/parity**：512/512 齐全、无重复/错配/丢失；坐标与 occupancy 逐元素一致；T002 ss_coords 144/144 匹配；4 组零增量 **exact parity 通过**（coords SHA 相同、0 差异）。证据可信。')
L.append('2. **修正口径后的结论与 T003 基本一致但更严格**：真实白底 val12 上，SS occupancy IoU 的 LoRA 增量极小（Δ中位 +0.004~+0.010，95%CI 均跨 0；A2500 略大）；2D 侧轮廓 IoU 与长高比**无改善**（proj Δ 0，chamfer 不变，L/H 误差各条件相同）——即“SS 微小收益未改善真实图轮廓/比例”。没有条件在多个近重复组中稳定胜出（组内 3 正 2 负 1 中）。')
L.append('3. **proxy 偏差**：canonical SS 参考 occupancy 与真实照片轮廓本身只有 0.80 IoU（proxy 渲染 0.965 与照片很一致），参考体素偏短（L/H 误差 −0.12~−1.23）；proxy 作为监督存在约 0.2 IoU 的系统性偏差，可能限制真实图收益的上限——描述性证据，不能证明因果。')
L.append('4. **渲染域 vs 真实域**：固定同 6 对象/同 seed 后，studio 与真实 RGB 的 SS 增量相当（+0.033 vs +0.045 B；+0.032 vs +0.027 M），T003 的“studio 收益远大于真实”主要来自不同分母/对象集，不能作为“只拟合渲染域”的强证据；但真实 RGB 的 proj 增量仍为负。')
L.append('5. **SS→final 传递**：144 条 T002 最终网格对照未见 SS 增量传递到 final F（A 中位 −0.013，B/M ≈0），SS 与 final Δ 相关性 A 负/B≈0/M≈0.17；由于不同 coords 采样，不能判定是 Shape 根因，但没有证据支持用现有 LoRA 进 144 项网格。\n')
L.append('## 11. 下一步推荐（最小新增成本）\n')
L.append('- **保持 pretrained 为部署默认**；不批准 144 项网格（理由：SS 在真实图的多指标上无稳定改善，final 对照也无传递证据，小幅正收益不足以为其花费预算）。')
L.append('- 若继续，先做 **proxy/监督数据修正**（仅方案、不执行）：筛选 proxy render-vs-photo 一致性高、L/H 误差小的训练对象组；检查 canonical latent 参考的体素化/短轴量化与遮挡；对组 16/5（稳定正的组）与组 8/18（负的组）做特征/视角对比，找出 LoRA 收益被哪些对象组驱动。')
L.append('- 若未来要走网格验证：最小预算应改为**固定 SS coords** 的 Shape 续接对照（clean vs 候选同一 coords），而非 144 项独立采样；需另行审批。')
L.append('- 本任务未新增推理/训练/渲染；全部为 CPU 离线复核（耗时 ~35 s CPU 脚本+人工分析）。\n')
L.append('## 12. 交付与证据（`diagnostics/t004_offline_audit/`）\n')
L.append('- `integrity.json`、`parity_exact.json`、`metrics_recomputed.jsonl`（512 行，含全部修正指标）、`summary.json`（分组统计/配对/组/LOO）、`paired_domain.csv`、`proxy_alignment.csv`、`matched_t002_final.csv`（144 行）、`final_relationship.json`、`overlays/*.png`（5 张输入/生成/叠图）。')
L.append('- 脚本：`scripts/t004_offline_audit.py`、`scripts/t004_make_report.py`（审查分支 `dot/t004-work`）。')
Path('/data/lzx/TRELLIS.2/docs/t004_20261230_OFFLINE_AUDIT.md').write_text('\n'.join(L) + '\n')
print('report written')
