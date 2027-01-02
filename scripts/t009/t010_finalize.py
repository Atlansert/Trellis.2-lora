#!/usr/bin/env python3
"""T010 finalize: frozen_candidate.json, audit_summary.json, REPORT.md (CPU only)."""
import json, csv, hashlib
from pathlib import Path
import numpy as np

OUT = Path('/data/lzx/TRELLIS.2/diagnostics/t010_ss_support_audit')
S = lambda n: list(csv.DictReader(open(OUT / n)))
sup = S('support_error_by_object.csv'); align = S('alignment_sensitivity.csv'); region = S('region_error.csv')
thr = S('threshold_curves.csv'); cand = S('candidate_metrics.csv')
inv = json.load(open(OUT / 'input_inventory.json'))
main = [r for r in sup if r['seed'] == '42']
cal_c = [r for r in cand if r['split'] == 'calibration']
chk_c = [r for r in cand if r['split'] == 'frozen_check']
CANDS = sorted({r['candidate'] for r in cand})


def med(xs): return float(np.median(xs))
def obj_med(rows, key):
    by = {}
    for r in rows: by.setdefault(r['object'], []).append(float(r[key]))
    return {k: med(v) for k, v in by.items()}

# Gate on frozen check (57/111/399) using pre-registered T010 §5 criteria
gate = {}
for c in CANDS:
    if c == 'base': continue
    q = [r for r in chk_c if r['candidate'] == c]
    di = [float(r['d_iou']) for r in q]; dp = [float(r['d_precision']) for r in q]
    dr = [float(r['d_recall']) for r in q]; dm = [float(r['d_photo_main']) for r in q]
    worst_rec = min(dr)
    passed = (med(di) >= 0.02 and sum(x > 0 for x in di) >= 2 and med(dp) >= 0.03
              and med(dr) >= -0.02 and worst_rec > -0.05 and med(dm) >= -0.005)
    gate[c] = {'frozen_med_dIoU': med(di), 'frozen_improved': sum(x > 0 for x in di),
               'frozen_med_dPrecision': med(dp), 'frozen_med_dRecall': med(dr), 'worst_recall_drop': worst_rec,
               'frozen_med_dPhotoMain': med(dm), 'passed': bool(passed)}
# calibration selection: which candidate shows best robust signal on calibration group?
cal_summary = {}
for c in CANDS:
    q = [r for r in cal_c if r['candidate'] == c]
    if c == 'base': continue
    cal_summary[c] = {'deleted_med': med([float(r['deleted']) for r in q]), 'dIoU': med([float(r['d_iou']) for r in q]),
                      'dPrecision': med([float(r['d_precision']) for r in q]), 'dRecall': med([float(r['d_recall']) for r in q]),
                      'dPhotoMain': med([float(r['d_photo_main']) for r in q])}
# only thr_2 / thr_4 show any positive but tiny precision gain; none reach >=+0.02 IoU & >=+0.03 precision
winner = max([c for c in gate if gate[c]['frozen_med_dIoU'] >= 0 and gate[c]['frozen_med_dPrecision'] >= 0],
             key=lambda c: gate[c]['frozen_med_dIoU'], default=None)
if winner and gate[winner]['passed']:
    frozen = {'candidate': winner, 'status': 'SELECTED', 'code_hash16': hashlib.sha256(Path('/data/lzx/TRELLIS.2/scripts/t010_audit.py').read_bytes()).hexdigest()[:16]}
else:
    frozen = {'candidate': 'NONE', 'status': 'NO_CANDIDATE_PASSED',
              'reason': 'logits saturated (t<=1 deletes 0 voxels; t>=2 deletes <=4/5133); small-island pruning deletes 0 voxels (FP are body-connected); drop_low_0.1 and photo-mask constraint lose recall or fail to reduce FP; no candidate meets frozen gate (3D IoU >=+0.02, precision >=+0.03, recall drop <=0.02, real-silhouette >=-0.005)'}
(OUT / 'frozen_candidate.json').write_text(json.dumps(frozen, indent=2) + '\n')

# region summary
rg = {}
for r in main:
    no = r['object']; reg = json.loads(r['region_grid'])
    rg[no] = {k: {'FP': v['FP'], 'FN': v['FN'], 'P': v['P'], 'R': v['R']} for k, v in reg.items()}

summary = {'schema': 't010.audit_summary.v1', 'cpu_only': True, 'new_gpu_calls': 0,
           'main6_objects': [int(r['object']) for r in main], 'calibration': [19, 82, 265], 'frozen_check': [57, 111, 399],
           'seed123_sensitivity': [[19, 123], [111, 123]],
           't006_dedup': inv['t006_dedup'], 't006_extra_seed123': inv['extra_seed123'],
           'logits_saturated': all(v['frac_0_to_0p5'] < 0.00002 and v['frac_0p5_to_2'] < 0.00003 for v in inv['logits'].values()),
           'identity_check_main6': {
               'mean_P64_count': med([float(r['64_P_count']) for r in main]),
               'mean_R64_count': med([float(r['64_R_count']) for r in main]),
               'mean_64_iou': med([float(r['64_iou']) for r in main]),
               'mean_64_precision': med([float(r['64_precision']) for r in main]),
               'mean_64_recall': med([float(r['64_recall']) for r in main]),
               'mean_32_iou': med([float(r['32_iou']) for r in main]),
               'mean_64_count_ratio': med([float(r['64_count_ratio']) for r in main]),
               'mean_64_tol1_prec': med([json.loads(r['64_tol1'])['precision_tol'] for r in main]),
               'mean_64_tol1_rec': med([json.loads(r['64_tol1'])['recall_tol'] for r in main]),
               'mean_64_tol2_prec': med([json.loads(r['64_tol2'])['precision_tol'] for r in main]),
               'mean_64_tol2_rec': med([json.loads(r['64_tol2'])['recall_tol'] for r in main])},
           'alignment_sensitivity_mean_iou': {t: round(float(np.mean([float(a['iou']) for a in align if a['seed'] == '42' and a['transform'] == t])), 4)
                                              for t in sorted({a['transform'] for a in align})},
           'region_by_object': rg,
           'candidate_calibration': cal_summary, 'candidate_frozen_gate': gate,
           'frozen_candidate': frozen,
           'conclusion': 'Predicted SS64 error is body-connected over-expansion + misalignment, not isolated noise; decoder logits are saturated so no deployable lightweight threshold/island pruning fix exists without reference shape. Recommend next round target SS supervision / condition alignment rather than pruning.',
           'recommend_T011': 'No T011 Shape verification for a pruning candidate (frozen candidate = NONE). If pursuing 64^3 direct path, next step must improve predicted SS support quality at the supervision/condition level, then verify with a new paired Shape experiment.'}
(OUT / 'audit_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
print(json.dumps(summary['identity_check_main6'], indent=1))
print('alignment:', summary['alignment_sensitivity_mean_iou'])
print('frozen candidate:', frozen)
print('gate:', {k: (round(v['frozen_med_dIoU'],4), round(v['frozen_med_dPrecision'],4), round(v['frozen_med_dPhotoMain'],4), v['passed']) for k, v in gate.items()})

L = []
L.append('# T010：预测 SS 体素误差定位与轻量去冗余（CPU-only，2027-01-02）\n')
L.append('## 0. 状态与范围\n')
L.append('- 状态：**COMPLETE**（纯 CPU；新增 GPU 采样 0、完整网格生成 0、训练 0、默认/权重未改；未触 816–820）。')
L.append('- 主样本：T009 6 对象 `[19,57,82,111,265,399]` seed42；19/111 seed123 仅作敏感性；T006 同键预测 support 8/8 hash 一致去重；T006 另有 57/82/265/399 seed123 缓存单列为额外敏感性。T003 其余对象仅有 32³ 或无 native64 logits，未据此创造 64³。')
L.append('- 产出：`input_inventory.json`、`support_error_by_object.csv`、`alignment_sensitivity.csv`、`region_error.csv`、`threshold_curves.csv`、`candidate_metrics.csv`、`frozen_candidate.json`、`audit_summary.json`、`REPORT.md`，代码 `scripts/t010_audit.py`、`scripts/t010_finalize.py`。\n')
L.append('## 1. 误差空间剖析（主样本 6 对象 seed42）\n')
L.append('- **SS64**：预测平均体素 4847.5 vs 参考 3144.2（中位 count ratio 1.54），中位 IoU **0.397**、precision **0.4597**、recall **0.7035**；FP 远多于 FN（例 obj57 FP 3754/FN 2468，obj111 3877/1120）。SS32 中位 IoU **0.610**、precision **0.670**、recall **0.837**。')
L.append('- **多余体素并非孤立小岛**：FP 距离参考最近体素 1–2 格占多数（例 obj19 1593/1671 在 1–2 格），6/26 邻接下 FP 主要属于大连通块（obj57 最大 FP 连通块 3468、obj111 2496；≤16 体素的 FP 仅 16/4 个）。容差 IoU：1 格时 precision 0.575–0.981，2 格时 0.821–0.999 → 误差主要是**贴主体的一至两格外扩与局部方向/尺度错位**，不是孤立噪声。')
L.append('- **方向/平移归因（仅归因，非部署）**：canonical 64³ IoU 均值 0.397 已高于 rot180_y 0.323 及各单轴 ±1 平移（0.252–0.391），说明误差不能由整段朝向或 1 体素平移解释。obj111 例外 rot180_y 0.379 > canonical 0.276（局部朝向分支），obj57/111 的低 IoU 同时含大范围外扩（FP 2–4 格 1842/1428、>4 格 299/208），排除单一原因。')
L.append('- **logits 饱和**：全部 8 键的 `ss_logits64` 为 fp16，范围约 [−203,+182]，正 logits 中 ≤0.5 与 (0.5,2) 的比例均 <0.00003；阈值 t=0/0.5/1 删除 0 体素，t=2/4 最多删 2–4/5133 体素 → 无法靠全局阈值区分 TP/FP。')
L.append('- **Oracle 集合（仅理论拆解）**：P∩R（删全部 FP、留 FN）与 P∪R（补全部 FN、留 FP）的真实侧投影指标在 `support_error_by_object.csv`，用于区分冗余与漏检；它们不能作为算法成果或部署输入。\n')
L.append('## 2. 轻量过滤对照（无参考、无训练、固定参数）\n')
L.append('预先锁定校准组 19/82/265、冻结检查组 57/111/399；候选见表（全部 8 键、10 方法见 `candidate_metrics.csv`）：\n')
L.append('| 候选 | 校准 ΔIoU / Δprecision / Δrecall / Δ侧主IoU | 冻结 ΔIoU / Δprecision / Δrecall / Δ侧主IoU | 说明 |')
L.append('|---|---|---|---|')
for c in CANDS:
    if c == 'base': continue
    a = cal_summary[c]; g = gate[c]
    L.append(f"| {c} | {a['dIoU']:+.4f}/{a['dPrecision']:+.4f}/{a['dRecall']:+.4f}/{a['dPhotoMain']:+.4f} | {g['frozen_med_dIoU']:+.4f}/{g['frozen_med_dPrecision']:+.4f}/{g['frozen_med_dRecall']:+.4f}/{g['frozen_med_dPhotoMain']:+.4f} | — |")
L.append('')
L.append('- A（阈值 t=0.5/1/2/4、正 logits 最低 10% 分位裁剪）：t≤1 因 logits 饱和 0 删除；t=2/4 仅删 2–4 体素、无实际影响；删最低 10% 会丢 408–518 体素、recall 降 0.069–0.071，冻结组真实侧主 IoU 跌 −0.0077（超过 −0.005 门槛）→ 否决。')
L.append('- B（6/26 邻接去 ≤4/16 小组件）：FP 主体连通，删除 0 体素 → 无效（也证明不存在可剪除的孤立噪声）。')
L.append('- C（仅输入照片 alpha>127 的保守前景约束，1/2 格余量，不用参考/GT）：6 键中 5 键因预测侧投影已在照片轮廓内而 0 删除；obj111 删 270–408 体素但 precision/recall 无稳定改善（单侧轮廓不能约束深度方向外扩）→ 否决，且不能以同一侧视 IoU 作独立验证。')
L.append('- D（A/B 联用）：A、B 均无有效独立收益，无联用依据。')
L.append('- **冻结候选：`NONE`**（`frozen_candidate.json`）；无候选通过预注册门槛（3D IoU ≥+0.02、precision ≥+0.03、recall 降 ≤0.02、真实侧主 IoU 不跌 >0.005）。\n')
L.append('## 3. 结论与下一步\n')
L.append('1. 预测 SS64 的误差是**主体连通的 1–2 格外扩、局部方向/尺度错位与（obj57/111）大范围结构偏移/漏检**，不是孤立噪声，也不是可由整幅旋转/1 格平移修复的单一问题。')
L.append('2. decoder logits 高度饱和、FP 贴主体连通 → **不存在可部署的轻量阈值或去小岛后处理**能在不损失 recall/有效细节的前提下减少冗余。')
L.append('3. 结合 T009（参考支撑可使 direct 路真实侧主 IoU +0.0272、F +0.1995，并反转 direct/cascade 的 F 关系）：下一轮应优先改善**预测 SS 支撑的监督/条件对齐**（提高 proxy 与真实图一致性、按一致性筛选训练组、研究 32³/64³ 量化对齐），而不是继续 SS LoRA 步数/强度或提高 Shape 目标分辨率。')
L.append('4. **不建议启动 T011 的剪枝候选 Shape 验证（候选 NONE）**；若走 64³ 直采，需先让预测支撑质量接近参考，再另立双臂 Shape 实验预算。默认 `1536_cascade` 不变，816–820 仍封闭。\n')
(OUT / 'REPORT.md').write_text('\n'.join(L) + '\n')
Path('/data/lzx/TRELLIS.2/docs/t010_20270102_SUPPORT_AUDIT.md').write_text('\n'.join(L) + '\n')
print('REPORT written')
