# 训练代码全面复查（2026-10-16）

复查对象：`train.py`、`trellis2/trainers/basic.py`、`trellis2/trainers/flow_matching/flow_matching.py`、
`trellis2/utils/train_launch_contract.py`、`trellis2/utils/checkpoint_contract.py`、`trellis2/modules/lora.py`、
`trellis2/utils/grad_clip_utils.py`。

复查方式：本人逐行审阅 + 一名独立 subagent 对抗性审阅（双方互不通气）。
**双方结论有分歧，分歧处已逐条实证裁决。**

当前配置（两个 run 均同）：`mix_precision_mode='amp'`，`mix_precision_dtype=bfloat16`，
`grad_clip=AdaptiveGradClipper(max_norm=1.0, clip_percentile=95)`，`world_size=1`，
`batch_split` SS=2 / shape=1，LoRA r=8 alpha=8 targets 5 类线性层。

## 结论

**未发现阻断性问题。三处真实（但本 run 不触发或影响极小）的缺陷记录在案。**

另：subagent 报告的一个 "BLOCKING" 缺陷经实证**被推翻**，其根因分析有误（见下）。

---

## 一、被推翻的指控（重要，避免误信）

### 指控 A（subagent Finding 1，"BLOCKING"）：EMA 缓存在 resume 时被重新初始化

**指控内容**：`_state_dicts_to_master_params` 按位置 `zip` 拷贝，保存的 state_dict 里有键不在
扁平缓冲区中，导致部分 EMA 元素保留“新建初值”（零初始化 LoRA = 恒等），而 EMA 每步只衰减
`1e-4`，故这些元素会被“污染”约 10^4 步。并称 20000→22000 的 dtype 变化（220 个键 fp32→bf16）
是触发因素，因为 fp32→bf16 的 `copy_` 会静默转换。

**裁决：不成立。** 四条独立实证：

1. **`ema_params` 只含 300 个 LoRA 张量，不含任何基础权重。**
   `basic.py:242-244` 定义 `self.model_params = [p for p in model.parameters() if p.requires_grad]`；
   `basic.py:246` 在 amp 下 `self.master_params = self.model_params`；
   `basic.py:261` `self.ema_params = [copy.deepcopy(self.master_params) ...]`。
   由于 `train.py:99-101` 先执行 `param.requires_grad = False` 再注入 LoRA，
   **`requires_grad=True` 的恰好是 300 个 LoRA 适配器**（实测 checkpoint 中 LoRA 键数 = 300，
   日志 `[LoRA] Applied to denoiser: 150 layers` = 150x2）。
   `master_params_names`（`basic.py:341-343`）同样只枚举 `requires_grad=True` 的参数 → 恰好 300 个。
   故 `for i, param in enumerate(params): master_params[i].data.copy_(param.data)`
   **覆盖了全部 300 个 EMA 元素，不存在“未被写入”的元素**。
   EMA 文件里的 940 个键是全量 `model.state_dict()`，其中 640 个基础权重键**从未被读取**——
   这是冗余，不是缺陷。

2. **直接模拟恢复路径（实测）**：以全零张量模拟“新建 trainer 的零初始化 LoRA”，
   执行 load() 的拷贝循环后：master_params_names 长度 = 300；恢复前全零张量比例 = 1.0；
   恢复后全零张量比例 = 0.0；恢复后平均 abs mean = 0.013935168460399534。
   全部 300 个适配器都被正确写入非零值。

3. **dtype 变化的因果链不成立**：实测 20000→22000 确有 220 个键 dtype 变化，但
   其中 LoRA 键数 = 0；LoRA dtype @20000 = {torch.float32}；LoRA dtype @22000 = {torch.float32}。
   **220 个变化键全部是基础权重，没有一个是 LoRA 键**。EMA 恢复只读 LoRA 键，
   因此 dtype 变化在原理上不可能影响 EMA 恢复。指控把“事实正确的观察”（有 220 个键变了 dtype）
   与“未经验证的因果推断”（这污染了 EMA）混为一谈。

4. **旁证：EMA 在 resume 前后连续**。
   step20000: master |.|mean=1.845669e-02  ema |.|mean=1.393517e-02  ratio=0.7550
   step22000: master |.|mean=1.913106e-02  ema |.|mean=1.472210e-02  ratio=0.7695
   若 EMA 在 20000 被零初始化污染，22000 的 ratio 会向 0 塌陷。实际是平滑连续演化。

### 指控 B（subagent Finding 7 后半）：`load()` 未恢复 `AdaptiveGradClipper` 状态

**指控内容**："I found no `grad_clip.load_state_dict` in `load()`"。

**裁决：不成立。** `basic.py:425-426` 明确存在：
```python
if self.grad_clip is not None and not isinstance(self.grad_clip, float):
    self.grad_clip.load_state_dict(misc_ckpt['grad_clip'])
```
对应的保存侧在 `basic.py:467-468`。指控者称“未找到”，但该行就在 `load()` 内。

### 指控 C（本人一度怀疑，已自我推翻）：`run()` 末尾的 `_last_committed_step` 兜底分支有 bug

**我最初的怀疑**：`_last_committed_step` 未在 `__init__` 初始化，`getattr(..., None)` 默认 None，
resume 后可能误调用 `save()` 导致 `FileExistsError`。

**裁决：不成立，属于我自己的误判，记录以避免重蹈。**
`resolve_checkpoint(latest)` 只会选择**存在 complete marker** 的 step（`train_launch_contract.py:65-73`
通过 `complete_steps(directory)` 取 `max`），因此 resume 后 `marker_name(self.step)` 必然存在，
兜底分支走 `validate_checkpoint` 而非 `save()`。该分支的真正用途是
`max_steps` 不被 `i_save` 整除时补存最终 checkpoint——**是正确设计**。

---

## 二、真实存在的缺陷（本 run 不触发或影响极小）

### 缺陷 1：`inflat_all` 模式下 NaN 守卫检查了错误的张量集合

`basic.py:806`（inflat_all + fp16）：
```python
if not any(not p.grad.isfinite().all() for p in self.model_params):
```
`basic.py:826`（inflat_all + bf16）已经是 `self.master_params`（正确）。
在 `inflat_all` 下 `master_params` 是**另建的展平 FP32 缓冲区**（`make_master_params`），
优化器消费的是 `master_params[i].grad`。当 `grad_clip` 为 None 时，
`model_grads_to_master_grads` 在该 `if` **内部**才被调用（`basic.py:807-809`），
故守卫执行时 `master_params[i].grad` 仍为 None —— 检查的是一组与被 step 的张量不同的集合。

- **对本 run 的影响：零。** 我们走 `amp`+bf16 的最终 `else` 分支（`basic.py:825-831`），
  而 **amp 下 `master_params is model_params` 是同一对象**（`basic.py:246`），
  故该分支读 `model_params` 与读 `master_params` 完全等价。
- **对其它配置的影响**：任何 `inflat_all`+fp16 的 run，NaN 跳过可能永不触发或触发在错误张量上。

### 缺陷 2：`inflat_all`+fp16 的溢出恢复路径可能是死代码

同上根因。`basic.py:815` 的 `else: self.log_scale -= 1` 依赖上面的 NaN 判定，
而该判定在 `grad_clip` 被设置时检查的是错误的张量集合 → 溢出恢复可能永不触发。

- **对本 run 的影响：零**（不走该分支）。

### 缺陷 3：`update_ema` 在 optimizer 跳过更新时仍无条件执行

`basic.py:860-862`：
```python
if self.is_master:
    self.update_ema()
```
不依赖 step 是否真的执行。若某步因 NaN 跳过更新，EMA 仍以 `rate` 衰减向**未变的** master 混合。

- **后果**：数学上等价于“EMA 少了一次 master 更新”，是轻微滞后，**不会发散**（因为 master 未被污染）。
- **对本 run 的影响：可忽略。** 实测两次 run 共 46900 条日志，非有限 loss **0 条**，
  `NaN detected` 跳过警告 **0 次**——该路径从未被触发。

### 缺陷 4（低危，记录备查）：`AdaptiveGradClipper` 的 buffer 在 grad 非有限时冻结

`grad_clip_utils.py:82-88`：仅在 `torch.isfinite(grad_norm)` 时才写 buffer 并更新自适应阈值。
若 grad 含 NaN，`clip_grad_norm_` 会**就地把 grad 改成 NaN**（实测 `[nan,nan,nan]`），
返回 nan → 不写 buffer → 自适应阈值冻结。

- **后果**：与缺陷 1/2 叠加时，持续 NaN 会让训练“静默地不做更新但继续跑完”而不报错。
- **对本 run 的影响：零**（从未出现 NaN）。

---

## 三、逐项确认正确的实现（含证据）

| 项目 | 位置 | 结论 |
|---|---|---|
| 恢复步数一致性 | `basic.py:411-413` `if misc_ckpt['step'] != step: raise` | 正确，显式校验 |
| 优化器状态恢复 | `basic.py:410-411` + `align_optimizer_moments` | 正确，且动量对齐到参数 dtype |
| 数据采样进度恢复 | `basic.py:414` `data_sampler.load_state_dict` | 正确（epoch+idx 精确恢复） |
| LR 调度器恢复 | `basic.py:420-421` | 正确 |
| grad_clip 状态恢复 | `basic.py:425-426` | 正确（反驳指控 B） |
| RNG 恢复 | `checkpoint_contract.py:221-252` | rank0-only，注释已如实声明；对 flow matching 无实质影响 |
| 检查点原子性 | `checkpoint_contract.py:81-134` | 正确：逐文件 tmp+`os.replace`，marker 最后写，`_check_names` 拒绝路径分隔符 |
| 半写组不被采纳 | `list_complete_steps` | 正确：无 marker 的组被跳过；`--ckpt latest` 永不选中 |
| LoRA 零初始化恒等 | `lora.py:45` `nn.init.zeros_(self.lora_up.weight)` | 正确 |
| LoRA 适配器 fp32 | `lora.py:40-43` | 正确；`forward` 中 `x.float()`、`update.to(base.dtype)` 显式对齐 |
| LoRA 防二次包装 | `lora.py:74-79` | 正确：先收集 `LoRALinear` 前缀，再跳过整棵子树 |
| LoRA 与 DDP 顺序 | `train.py:96-115` -> `basic.py:226-237` | 正确：注入在前、DDP 包装在后，不存在“包装后新建参数” |
| 梯度累积缩放 | `basic.py:768` `l = loss['loss'] / len(data_list)` | 正确：等分子批下等于整批均值 |
| `no_sync` 使用 | `basic.py:763` | 正确：仅非末子批且 `world_size>1` 时抑制同步 |
| NaN 守卫双重否定语义 | `basic.py:826` | 正确：`not any(not finite)` = 全有限；实测 NaN/inf 均正确阻断 |
| EMA 更新公式 | `basic.py:664-672` | 正确：用 `master_params`，`1-rate` 无遗漏，rank0-only 且有 assert |
| `cast_model_preserving_lora_and_complex` | `checkpoint_contract.py:181-218` | 正确：先摘复数 buffer、后断言 Parameter 身份不变、恢复 fp32 |
| 分级 checkpoint 兼容 | `train_launch_contract.py:80-91` | 正确：显式数字 step 无 marker 时告警而非静默 |
| `--ckpt none` 不污染旧目录 | `train_launch_contract.py:61-63` | 正确：有历史即报错 |
| 启动记录不覆盖 | `train_launch_contract.py:105-109` `open(..., 'x')` | 正确 |

### 端到端实证（最关键的一条）

当前正在运行的 30k 续训自身就是最好的实证。`denoiser_step0022000.pt` 由**续训进程写出**：
step20000 lora keys = 300；step22000 lora keys = 300；keys 相同 = True；
两 step 之间 lora 最大差异 = 0.022588606923818588。
说明：续训正确载入了已训练的 LoRA（非零初始化），并持续更新它。
另有更早的实测：`lora_up` 在 20000 步后 `nonzero 36864/36864`，而
`blocks.0.self_attn.to_qkv.weight` 与原厂 safetensors **逐位相同**（`max abs diff: 0.0`）——
证明基础权重确实被冻结、LoRA 确实是独立的低秩增量。

---

## 四、复查未覆盖的部分（如实声明）

- 未审阅 `trellis2/datasets/` 下三个数据集文件（`sparse_structure_latent_views.py`、
  `structured_latent.py`、`components.py`）。但这些文件的数据侧行为此前已通过
  `--tryrun` 与真实前向/反向冒烟实测（1146 对象全部通过三道过滤，0 损失）。
- subagent 未完成的部分：上述数据集文件、以及它声称的 EMA 污染的合成复现
  （我已代其完成，结论相反）。

## 五、总体判断

**可以继续训练。** 三处真实缺陷全部位于本 run 不执行的代码分支，或依赖从未发生的 NaN 事件。
最严重的指控（EMA 被污染）经三项独立实证被推翻。

需要留意的是：本复查也说明**这份代码在非 `amp` 精度模式下存在真实的守卫缺陷**。
将来若改用 `inflat_all`，缺陷 1/2 必须先修。
