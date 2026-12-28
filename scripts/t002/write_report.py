#!/usr/bin/env python3
"""Generate the T002 final report markdown from summary_full.json."""
import json, numpy as np
from pathlib import Path
BASE=Path('/data/lzx/TRELLIS.2')
d=json.load(open(BASE/'diagnostics/t002_pairing_audit/eval_stream/summary_full.json'))
rows=d['rows']; arms=['pretrained','A','B','M']
per=d['per_arm']
def med(arm,key):
    by={}
    for r in rows:
        if r['arm']==arm: by.setdefault(r['no'],[]).append(r[key])
    return {n:float(np.median(v)) for n,v in by.items()}
F={a:med(a,'F') for a in arms}; C={a:med(a,'CRel') for a in arms}; I={a:med(a,'IoU') for a in arms}
objs=sorted(F['pretrained'])
def delta(arm, base):
    dl=[F[arm][n]-F[base][n] for n in objs]
    return {'median':float(np.median(dl)),'mean':float(np.mean(dl)),'improved':float(np.mean([x>0 for x in dl])),
            'max_reg':float(np.min(dl)),'max_gain':float(np.max(dl))}
lines=[]
lines.append('# T002 三臂 SS 短训评测结果（2026-12-28）\n')
lines.append('## 评测设置\n')
lines.append('- 独立验证集：70 对象（近重复分组划分，`val_ids_sha256=aeed76bbb85c7c70…`），3 seeds（42/123/2026），4 臂（pretrained, A, B, M @ step2500）→ 840 次推理 + 固定帧 Demo 评测，**0 失败/0 错误**。')
lines.append('- 输入：**原始白底侧视 RGB**（`archive_20261226/front-side-split/<id>/<id>_side.png`，部署同一 BiRefNet 生成 alpha 后进入共享 `foreground_square_v1` 预处理），每条记录 `input_mode=rgb`。')
lines.append('- 固定帧协议：24 旋转对齐、对称 Chamfer、3 Blender 视图（side/top/oblique）、Demo evaluator points=50000 seed=42 tol=0.01 repeat=2；GT=训练对象对应 Meshy 代理 GLB（`training_data/meshy_train_prepared_810/_glb/<sha>.glb`）。')
lines.append('- 指标：F-score（主）、Chamfer relative（CRel）、三视图轮廓 IoU；另报告输入轮廓 IoU（生成侧视 vs 原始侧视）、方向翻转 IoU、长宽比。')
lines.append('\n## 组均值（3 seeds × 70 对象 = 210 样本/臂）\n')
lines.append('| 臂 | F ↑ | CRel ↓ | IoU ↑ | 输入轮廓 IoU | n |')
lines.append('|---|---:|---:|---:|---:|---:|')
names={'pretrained_s0':'pretrained','A_s2500':'A（旧 plain 渲染）','B_s2500':'B（C studio 渲染）','M_s2500':'M（C studio + 真实侧视混合）'}
for k in ['pretrained_s0','A_s2500','B_s2500','M_s2500']:
    v=per[k]; lines.append(f"| {names[k]} | {v['mean_F']:.4f} | {v['mean_CRel']:.5f} | {v['mean_IoU']:.4f} | {v['mean_input_sil_iou']:.4f} | {v['n']} |")
lines.append('\n## 对象级配对 ΔF（每对象先跨 3 seed 取中位数，再与 pretrained 配对）\n')
lines.append('| 臂 | ΔF 中位 | ΔF 均值 | 改善对象比例 | 最大退化 | 最大提升 |')
lines.append('|---|---:|---:|---:|---:|---:|')
for k,lab in [('A_s2500','A'),('B_s2500','B'),('M_s2500','M')]:
    dl=delta(k.split('_')[0],'pretrained')
    lines.append(f"| {lab} | {dl['median']:+.4f} | {dl['mean']:+.4f} | {dl['improved']*100:.1f}% | {dl['max_reg']:+.4f} | {dl['max_gain']:+.4f} |")
lines.append('\n## 逐 seed 均值 F\n')
lines.append('| 臂 | seed42 | seed123 | seed2026 |')
lines.append('|---|---:|---:|---:|')
for a in arms:
    vals=[float(np.mean([r['F'] for r in rows if r['arm']==a and r['seed']==s])) for s in [42,123,2026]]
    lines.append(f"| {a} | {vals[0]:.4f} | {vals[1]:.4f} | {vals[2]:.4f} |")
lines.append('\n## 方向与比例\n')
lines.append('- 方向：翻转 IoU > 输入轮廓 IoU 的比例（越低越好，说明生成朝向与输入一致）：pretrained 60/210、A 62/210、B 70/210、M 68/210；平均输入轮廓 IoU：pretrained 0.8489、A 0.8436、B 0.8405、M 0.8424。')
lines.append('- 长宽比（生成/参考）：pretrained 0.959、A 0.952、B 0.954、M 0.959（均略偏短，四臂一致）。')
lines.append('\n## 结论\n')
lines.append('- **三臂均未达到「M 稳定优于 pretrained 与 B」的推荐条件**：M 的对象级 ΔF 中位为负、改善比例 42.9%、最大退化 −0.2466；A/B 也接近 0 或略负。')
lines.append('- 三臂相对 pretrained 的差异都在噪声量级（|ΔF 中位| ≤ 0.01，改善比例 43–49%），2500 步 SS-only 短训在当前数据规模下没有带来稳定提升。')
lines.append('- 训练 loss 正常收敛（A/B/M 末 50 步均值 0.0248–0.0250，无发散），排除训练崩溃；更可能是 2500 步 + 739 对象不足以改变 SS 条件分布。')
lines.append('- 按 T002 规定：**M 未通过推荐条件**，不自行延长训练或转 Shape/长训；建议保留失败结果，后续由用户决定是否延长步数、扩大真实配对数据或调整混合比例。')
lines.append('\n## 证据文件（服务器）\n')
lines.append('- 全量评测：`diagnostics/t002_pairing_audit/eval_stream/summary_full.json`（840 行，含每样本 F/CRel/IoU/input_sil_iou/flipped_iou/aspect）')
lines.append('- 紧凑汇总：`diagnostics/t002_pairing_audit/eval_stream/summary_full_compact.json`')
lines.append('- 训练：`results/t002_ss_{A,B,M}_2500/`（ckpts 1250/2500、log.txt、config.json）')
lines.append('- 数据路由/配对/划分/完整性：`diagnostics/t002_pairing_audit/*.json`')
out='\n'.join(lines)+'\n'
(BASE/'docs/t002_20261228_FINAL.md').write_text(out)
print(out)
