#!/usr/bin/env python3
"""Generate T009 REPORT.md from audit_summary.json (CPU only)."""
import json
from pathlib import Path
OUT = Path('/data/lzx/TRELLIS.2/diagnostics/t009_ss_shape_oracle')
S = json.load(open(OUT / 'audit_summary.json'))
PF = json.load(open(OUT / 'preflight.json'))
PLAN = json.load(open(OUT / 'plan.json'))
m6 = S['main6_paired']; sens = S['seed123_sensitivity_paired']; sig = S['diagnostic_signals']
L = []
L.append('# T009：参考 SS 注入 × Shape 路径的阶段归因（2027-01-02）\n')
L.append('## 0. 状态与预算\n')
L.append('- 状态：**COMPLETE**（诊断上限实验，非可部署输入方法；未训练、未改默认/权重、未重渲染训练集、未碰 816–820）。')
L.append('- 分母：6 个 pilot 对象（19,57,82,111,265,399）× seed42 × 4 臂 = **24 个主分析行**；另对 19、111 跑 seed123 × 4 = 8 行作种子敏感性；**共 32/32 目标行成功，0 最终失败**。')
L.append('- 新增 SS 预测 8 次（每键 1 次，保存 pred_occ64/32、logits、noise hash）；完整 Shape/texture/mesh 生成 **32 次**（8 键 × 4 臂），均在预算上限内，无自动超额重试。')
L.append('- 诚实记录开发期脚本调试：在 19/42 的 smoke 上依次修复了坐标 3→4 列、coords 设备、contiguous、mesh.vertices cuda→numpy 共 4 个纯 Python/tensor 问题，此前 4 次中途异常均发生在 GLB 导出前、未产生可用结果；冻结后的正式执行为 32/32 成功、0 失败。')
L.append('- GPU 4（用户指定，空闲才使用），单次 127–284 s（含几何评测），总净耗时约 1.9 h；磁盘 /data 435G 空闲。\n')
L.append('## 1. 预检与参考支撑契约（全部通过）\n')
L.append('- 参考 R64 从 T005 冻结的 `arrays/<no>.npz` D64（canonical SS latent → 冻结 decoder >0）提取；对 6 对象逐一从 GLB 重算 E64（`native_gltf_to_internal(yaw=90)` → 中心化/最长边归一 → open3d within_bounds 64³ → rot180），与 T005 E64 完全一致 6/6，E64==D64 6/6，重新编码 latent 与存储值 MSE ≤ 2.07e-7。')
L.append('- 坐标契约：batch,x,y,z int、唯一、字典序排序、范围 0–63（R64）与 0–31（R32）全部通过；R32 与 P32 均由同一 64³ occupancy 经相同 `max_pool3d(2)>0.5` 得到。')
L.append('- 参考投影与真实图 sanity：R64 侧投影 vs 真实照片主 IoU 0.859–0.927（6 对象），R32 0.757–0.879；与 T005 口径一致。')
L.append('- RNG 控制：每键只预测一次 SS；在缓存 cond_512/cond_1024 之后捕获同一 RNG state（torch CPU+CUDA、numpy），四臂进入 Shape 前均恢复该 state；因 64³/32³ 与 direct/cascade 的 token 数不同，不声称逐 token 同噪声。注入阶段不做任何按最终分数挑选方向的试错。\n')
L.append('## 2. 四臂均值（6 对象 seed42）\n')
L.append('| 臂 | SS 支撑 | Shape 路径 | 均值 F | CRel | IoU3 | 侧主 IoU | L/H abs err | 单次耗时 s |')
L.append('|---|---|---|---:|---:|---:|---:|---:|---:|')
names = {'P64-D': '预测 occ64', 'R64-D': '参考 occ64', 'P32-C': '预测 occ32', 'R32-C': '参考 occ32'}
for arm in ['P64-D', 'R64-D', 'P32-C', 'R32-C']:
    v = S['arm_means_main6'][arm]
    L.append(f"| {arm} | {names[arm]} | {'1024 direct' if arm.endswith('D') else '512→1024 cascade'} | {v['F']:.4f} | {v['CRel']:.5f} | {v['IoU3']:.4f} | {v['iou_main']:.4f} | {v['L_over_H_abs_err']:.4f} | {v['total_sec']:.0f} |")
L.append('')
L.append('预测 vs 参考 64³ 支撑 IoU（三轴 64³）0.171–0.570，32³ 0.330–0.872 → 预测 SS 与参考支撑存在显著差距。\n')
L.append('## 3. 主分析：同 route 参考替换（R−P，正=参考更好；L/H 误差负=改善）\n')
L.append('| 比较 | 指标 | 中位 Δ | 均值 Δ | 改善 | bootstrap 95%CI | LOO 中位范围 |')
L.append('|---|---|---:|---:|---:|---|---|')
for comp, lab in [('D_RminusP', 'R64-D − P64-D'), ('C_RminusP', 'R32-C − P32-C'),
                  ('DminusC_pred', 'P64-D − P32-C'), ('DminusC_ref', 'R64-D − R32-C')]:
    for met in ['F', 'iou_main', 'L_over_H_abs_err']:
        v = m6[comp][met]
        ci = f"[{v['ci95_median'][0]:+.4f},{v['ci95_median'][1]:+.4f}]"
        loo = f"[{v['loo_range'][0]:+.4f},{v['loo_range'][1]:+.4f}]" if 'loo_range' in v else '—'
        L.append(f"| {lab} | {met} | {v['median']:+.4f} | {v['mean']:+.4f} | {v['improved']}/6 | {ci} | {loo} |")
L.append('\n### 逐对象（R−P）\n')
L.append('| 对象 | 组 | D: ΔF | D: Δiou_main | D: ΔL/H err | C: ΔF | C: Δiou_main | C: ΔL/H err |')
L.append('|---|---:|---:|---:|---:|---:|---:|---:|')
for i, no in enumerate(PLAN['objects']):
    dF = m6['D_RminusP']['F']['per_key'][i]['delta']; dI = m6['D_RminusP']['iou_main']['per_key'][i]['delta']
    dL = m6['D_RminusP']['L_over_H_abs_err']['per_key'][i]['delta']
    cF = m6['C_RminusP']['F']['per_key'][i]['delta']; cI = m6['C_RminusP']['iou_main']['per_key'][i]['delta']
    cL = m6['C_RminusP']['L_over_H_abs_err']['per_key'][i]['delta']
    L.append(f"| {no} | {PF['per_object'][str(no)]['group']} | {dF:+.4f} | {dI:+.4f} | {dL:+.3f} | {cF:+.4f} | {cI:+.4f} | {cL:+.3f} |")
L.append('\n### seed123 敏感性（19、111，方向一致）\n')
L.append('| 对象 | D_R−P ΔF | D_R−P Δiou | C_R−P ΔF | C_R−P Δiou |')
L.append('|---|---:|---:|---:|---:|')
for i, no in enumerate([19, 111]):
    df = sens['D_RminusP']['F']['per_key'][i]['delta']; di = sens['D_RminusP']['iou_main']['per_key'][i]['delta']
    cf = sens['C_RminusP']['F']['per_key'][i]['delta']; ci = sens['C_RminusP']['iou_main']['per_key'][i]['delta']
    L.append(f"| {no} | {df:+.4f} | {di:+.4f} | {cf:+.4f} | {ci:+.4f} |")
L.append('\n## 4. 三瓶颈证据判定\n')
L.append('1. **预测 SS 误差（可改善因素）**：**有力支持**。相同 Shape 路径下换成参考支撑后，D 路真实侧主 IoU 中位 **+0.0272（6/6，CI [+0.0026,+0.0813]）**、F **+0.1995（6/6）**、L/H abs err **−0.1682（5/6 改善）**；C 路 iou_main **+0.0463（4/6）**、F **+0.0827（5/6）**、L/H **−0.1743（5/6）**。满足预注册信号「同 route 参考替换真实侧主 IoU ≥+0.02 且 ≥4/6 改善」；两个 seed123 重复键方向也一致（D Δiou +0.025/+0.079、C +0.021/+0.098）。但参考来自 Meshy 代理，且真实侧轮廓增量（+0.027/+0.046）远小于代理 F 增量（+0.20/+0.08），说明大部分 proxy F 收益是向 Meshy 代理拟合。')
L.append('2. **64³ 路径潜力 vs 预测支撑质量**：**支持“预测支撑质量阻碍直接路径”**。预测支撑下 D−C 的 F 中位 **−0.0321（2/6，即直接路径略差）**；换成参考支撑后 D−C **+0.0768（4/6，即直接路径反超）**，且参考支撑下 L/H 误差 D−C 仅 −0.019（几乎一致），预测下 −0.131。交互作用表明：给足准确 64³ 支撑时，1024 direct 路径能优于 512→1024 cascade，但 T006 中直接路径的实测劣势主要由预测 64³ 支撑质量不足造成。仍不能把 64³ 容量与级联结构完全拆开（token 数、Shape 流量、采样分布均不同）。')
L.append('3. **Shape/解码/导出或代理目标残余**：参考支撑下仍存在（R64-D F 均值 0.7546、iou_main 0.9415、L/H err 0.152 而非 0），且 R64 自身受 T005 的 64³ 表面体素化与 32³ 量化限制，故不能断定 Shape 一定是唯一主因；raw→export 的逐项对比见 `stage_metrics.csv`。')
L.append('\n## 5. 统计限制与下一步建议\n')
L.append('- 仅 6 个独立对象（seed42）+ 2 个重复 seed 敏感性，bootstrap CI 部分跨 0；对象来自近重复分层，不把两个 seed 当作独立车辆。无新训练或部署门槛判定，仅作下一轮方向信号。')
L.append('- 建议（需新授权）：①优先改善**预测 SS 支撑质量**而非提高 Shape 目标分辨率——研究更合适的 SS 监督（针对 proxy/照片一致性筛选与 32³/64³ 量化对齐）或条件对齐；②若评估 64³ 直采路径，先让预测 SS 支撑接近参考水平，再在更大独立集上验证 D 路潜力；③继续 oracle/reference SS 驱动 Shape 的最小对照时，应扩大对象数并固定真实图质量分层；④不改默认（`1536_cascade`，clean/legacy 权重口径问题见 T008），816–820 仍封闭。')
L.append('\n## 6. 交付\n')
L.append('- `diagnostics/t009_ss_shape_oracle/`：`plan.json`、`preflight.json`、`run_meta.json`、`runs/<no>__s<seed>/{ss_support.json,pred_occ64.npy,pred_occ32.npy,ss/*,key_meta.json,P64-D|R64-D|P32-C|R32-C/{row.json,geo/*,glb}}`、`metrics.csv`（32 行）、`paired_by_object.csv`、`stage_metrics.csv`、`audit_summary.json`、`REPORT.md`。')
L.append('- 审查分支 `dot/t009-work`：`scripts/t009_preflight.py`、`scripts/t009_run.py`、`scripts/t009_analyze.py`、`scripts/t009_report.py`；公开仅匿名化表/统计与逻辑 ID/hash，不上传图像/GLB/latent/权重/内部路径。')
(OUT / 'REPORT.md').write_text('\n'.join(L) + '\n')
(Path('/data/lzx/TRELLIS.2/docs/t009_20270102_ORACLE_SS.md')).write_text('\n'.join(L) + '\n')
print('REPORT written')
