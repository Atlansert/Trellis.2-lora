#!/usr/bin/env python3
"""Generate final Markdown report comparing meshy_train DINOv3+canon SS LoRA ckpts vs pretrained on meshy_val side view."""
import json, pathlib, datetime
OUT = pathlib.Path("/data/lzx/TRELLIS.2/results_infer/meshy_val_dinov3_canon_ss_lora20k")
rows = json.loads((OUT/"EVAL_SUMMARY.json").read_text())
by = {r["arm"]: r for r in rows}
base = by.get("pretrained")
SIDS = ["811","812","813","814","815","816","817","818","820"]
L = []
L.append("# meshy_train DINOv3+canon SS LoRA 20k — meshy_val side 评测报告")
L.append("")
L.append("生成时间: " + datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
L.append("")
L.append("## 实验设置")
L.append("- 训练: 预训练起点, DINOv3 编码器 (./dinov3, 512px), canon 监督, SS LoRA rank8/alpha8, 8视图, 20k步, 每2.5k ckpt")
L.append("- 推理: meshy_val 811-820 的 xxx_side.png; 固定 shape flow(r16@15k) 与 tex flow(r8@5k) 为预训练 adapter; 仅 SS 权重随 ckpt 变化")
L.append("- GT: meshy_val/{id}/{id}.glb (819 无 GLB, 已排除, 实际 n=9)")
L.append("- 评测: 24 proper 轴对齐旋转按对称 Chamfer 选最优 → 等比缩放+平移 → Blender 渲 side/top/oblique → 官方 CLI (points=50000, seed=42, tol=0.01, repeat=2)")
L.append("")
L.append("## 结果 (按 F 排序)")
L.append("")
L.append("| arm | n | F | ΔF | CRel | ΔCRel | CL1 | IoU | ΔIoU | PSNR | recall |")
L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
bf = base["F"] if base else 0; bc = base["CRel"] if base else 0; bi = base["IoU"] if base else 0
for r in sorted(rows, key=lambda x: -(x["F"] or 0)):
    dF = (r["F"]-bf) if r["F"] is not None and base else 0
    dC = (r["CRel"]-bc) if r["CRel"] is not None and base else 0
    dI = (r["IoU"]-bi) if r["IoU"] is not None and base else 0
    L.append("| %s | %d | %.4f | %+.4f | %.5f | %+.5f | %.4f | %.4f | %+.4f | %.2f | %.4f |" % (
        r["arm"], r["n"], r["F"] or 0, dF, r["CRel"] or 0, dC, r["CL1"] or 0, r["IoU"] or 0, dI, r["PSNR"] or 0, r["recall"] or 0))
L.append("")
L.append("注: CRel 越低越好; F/IoU/PSNR/recall 越高越好; Δ 相对 pretrained。")
L.append("")
ckpts = [r for r in rows if r["arm"] != "pretrained"]
if ckpts:
    best = max(ckpts, key=lambda x: x["F"] or 0)
    L.append("## 结论")
    L.append("")
    L.append("- 最佳 ckpt: **%s** F=%.4f (ΔF=%+.4f vs 预训练)" % (best["arm"], best["F"] or 0, (best["F"]-bf) if base else 0))
    improved = [r for r in ckpts if base and (r["F"] or 0) > bf]
    if improved:
        L.append("- 有 %d/%d 个 ckpt 的 F 超过预训练基线，训练在侧视域**有提升**。" % (len(improved), len(ckpts)))
    else:
        L.append("- **无一 ckpt 的 F 超过预训练基线**，训练在侧视域**未带来提升**（反而下降）。")
    L.append("- F 趋势: " + " -> ".join("%s=%.4f" % (r["arm"].replace("step",""), r["F"] or 0) for r in sorted(ckpts, key=lambda x:int(x["arm"].replace("step","")))))
L.append("")
L.append("## 逐样本 F (对齐后)")
ordered = sorted(rows, key=lambda x: (0 if x["arm"]=="pretrained" else 1, int(x["arm"].replace("step","")) if x["arm"]!="pretrained" else 0))
ps = {}
for r0 in ordered:
    a = r0["arm"]; ps[a] = {}
    for sid in SIDS:
        pf = OUT/"eval_out"/a/sid/"results/first.json"
        if pf.exists():
            try: ps[a][sid] = json.loads(pf.read_text())["samples"][0]["_scan"]["fscore"]
            except Exception: pass
L.append("| sample | " + " | ".join(r0["arm"] for r0 in ordered) + " |")
L.append("|---|" + "---:|"*len(ordered))
for sid in SIDS:
    cells = []
    for r0 in ordered:
        v = ps.get(r0["arm"],{}).get(sid)
        cells.append("%.3f"%v if v is not None else "-")
    L.append("| %s | %s |"%(sid," | ".join(cells)))
L.append("")
L.append("## 历史对照")
L.append("- data_side 域实验: DINOv3 r96 F=0.3719 > r64 0.362 > 预训练 0.3457 >> DINOv2自训 0.19–0.24")
L.append("- 本次 meshy_val 预训练基线 F=%.4f (高于历史 data_side 基线, 数据集/缩放不同, 仅作定性参考)" % (bf if base else 0))
(OUT/"FINAL_REPORT.md").write_text("\n".join(L), encoding="utf-8")
print("WROTE", OUT/"FINAL_REPORT.md", "lines=", len(L))
