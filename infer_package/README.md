# TRELLIS.2 独立推理包

一个自包含的单图到带 PBR 纹理 3D GLB 推理包，从 TRELLIS.2 项目抽取了推理所需的最小代码、模型与权重。他人拿到压缩包后按本文档配置环境即可直接推理。

## 1. 包内容

    infer_package/
    ├── README.md                 本说明
    ├── requirements.txt          Python 依赖（版本锁定）
    ├── install.sh                一键安装环境脚本（conda + pip + CUDA 扩展 + o-voxel）
    ├── trellis2/                 推理核心代码
    ├── o_voxel_src/              o-voxel 源码（install.sh 本地编译安装）
    ├── checkpoints/
    │   ├── pipeline.json         推理管线配置（已全部改为本地相对路径，无 HuggingFace 依赖）
    │   ├── ckpts/                7 个基础模型的 .safetensors + .json
    │   └── ss_dec_conv3d_16l8_fp16/   SS 稀疏结构 decoder 权重
    ├── models/
    │   ├── dinov3/               DINOv3 ViT-L 图像条件编码器（本地权重）
    │   └── rmbg/                 BiRefNet 抠图模型（本地权重 + 自定义网络代码）
    ├── adapters/
    │   ├── normalization.json    shape/tex 潜变量归一化 mean/std
    │   ├── shape_r16_s15000.safetensors   shape SLat LoRA (rank16, 15k step, 37MB)
    │   └── tex_r8_s5000.safetensors       tex SLat LoRA (rank8, 5k step, 19MB)
    ├── weights/                  ★ SS LoRA 权重（默认已放 ss_old33k.pt，见第 4 节）
    ├── scripts/
    │   ├── inference.py          主推理入口（自动识别两种 LoRA 权重格式）
    │   ├── to_glb_implicit.py    GLB 导出（implicit remesh + PBR 贴图）
    │   ├── inference_contract.py 权重/数据校验工具
    │   └── ratio_clip.py         可选后处理：车体深度/宽度比校正
    └── infer_out/                默认输出目录

重要：checkpoints/pipeline.json 已把所有模型路径改为包内相对路径（ckpts/...、models/dinov3、models/rmbg、ss_dec_conv3d_16l8_fp16），推理时不需要访问 HuggingFace。

## 2. 环境安装

前置条件：Linux + NVIDIA GPU（建议至少 24GB 显存）、CUDA Toolkit、conda、git、g++、ninja。

    cd infer_package
    bash install.sh

install.sh 会依次：
1. 创建 conda 环境 trellis2_infer（Python 3.10）；
2. 安装 PyTorch + torchvision（默认 torch==2.11.0 / torchvision==0.26.0 / cu128，可用环境变量覆盖）；
3. 安装 requirements.txt 里的锁定版本依赖；
4. 编译安装 CUDA 扩展：flash-attn、nvdiffrast、cumesh、flex-gemm；
5. 从包内 o_voxel_src/ 本地编译安装 o-voxel；
6. 打印验证结果。

可覆盖的默认项：
    ENV_NAME=myenv CUDA_CHANNEL=cu124 TORCH_VER=2.1.0 TORCHVISION_VER=0.26.0 bash install.sh
安装后每次推理前：conda activate trellis2_infer。

注意：flash-attn 是必需的。ATTN_BACKEND=sdpa 只对 dense 注意力生效；sparse 注意力（trellis2/modules/sparse/config.py）仅接受 xformers/flash_attn/flash_attn_3，仍会走 flash_attn。cu128 环境验证过 flash-attn==2.7.3 可正常编译。若 flash-attn 编译 OOM，设 MAX_JOBS=2 重试。

## 3. 快速开始

### 3.1 单张图推理（默认加载旧33k SS LoRA）

    python scripts/inference.py --image path/to/img.png

输出：infer_out/图片名.glb、infer_out/run_manifest.json（推理开始时写入）和 infer_out/manifest.json（完成状态与逐图结果）。运行记录包含 pipeline 配置、实际加载的基础权重路径、LoRA 文件哈希、预处理实现/参数、输入图哈希和采样配方。若要使用纯预训练 SS，显式传入 `--ss-weight ""`。

### 3.2 指定 SS LoRA 权重推理

    # 自定义格式（.pt full checkpoint，含 lora_down/lora_up）
    python scripts/inference.py --image img.png --ss-weight weights/my_ss_lora.pt

    # PEFT 适配器（.safetensors，含 lora_A/lora_B）
    python scripts/inference.py --image img.png --ss-weight weights/adapter-3000.safetensors

--rank / --alpha 可省略（脚本自动从权重形状推断）；如推断不符可手动指定。

### 3.3 批量推理

    python scripts/inference.py --input-dir path/to/images --output-dir path/to/out

### 3.4 全部参数

- --image FILE          单张输入图
- --input-dir DIR       批量输入目录（png/jpg/jpeg/webp）
- --output-dir DIR      输出目录（默认 infer_out）
- --ss-weight FILE      SS LoRA 权重（.pt 或 PEFT .safetensors；默认=weights/ss_old33k.pt，旧33k）
- --rank N              LoRA rank（默认自动推断）
- --alpha F             LoRA alpha（默认=rank）
- --seed N              随机种子（默认 42）
- --device NAME         设备（默认 cuda）
- --crop-scale F        前景方形裁剪比例（默认 1.0；需与训练配置一致）

## 4. 关于 SS LoRA 权重

weights/ 目录默认已放入 **ss_old33k.pt**（旧33k，自建 DINOv2+view 帧 rank8，约 2.5GB，自定义 full checkpoint 格式），不传 --ss-weight 时自动加载它。若要换用其他权重，把文件放进 weights/ 并用 --ss-weight 指向即可。脚本支持两种格式，自动识别：

| 格式 | 文件 | 键名 | 注入方式 |
|------|------|------|----------|
| 自定义 full checkpoint | .pt（约 2.5GB，含 base 权重） | *.lora_down.weight / *.lora_up.weight，共 300 个（150 层 x2） | apply_lora_to_linear_layers + checked_load |
| PEFT adapter | .safetensors（约 36MB，仅 adapter） | *.lora_A.weight / *.lora_B.weight | inject_adapter_in_model + load_state_dict |

历史候选（本项目内，按需取用后放入 weights/；默认 ss_old33k.pt 即下方"自定义"之一）：
- 自定义：自建 DINOv2+canon rank8 系列（如 canon8_dinov2_resume30to40_i1k/...step0036000.pt）
- PEFT：官方严格复刻 rank8（official_ss_lora/official_ss_r8/adapter-*.safetensors）

注意：shape（rank16）与 tex（rank8）的 LoRA 已固化在 adapters/ 中，本包固定使用这两份辅助权重（与项目历史评测配方一致）。如需更换，直接替换 adapters/ 下对应 .safetensors 文件（要求相同键名与 rank）。

## 5. 推理管线说明

输入图 → BiRefNet 抠图 → 中心方形裁剪 → DINOv3 条件编码 → SS flow（12 步，可选 LoRA）→ SS decoder → 体素坐标 → shape SLat cascade 512到1536（12 步，r16 LoRA）→ tex SLat（12 步，r8 LoRA）→ VAE decoder → MeshWithVoxel → to_glb_v2（remesh + PBR 贴图）→ GLB

固定配方：shape rank16 用 15k step、tex rank8 用 5k step、三阶段各 12 步、seed 42、crop_scale=1.00。训练和推理共用 `foreground_square_v1`：最长边最多缩放至 1024、alpha 前景阈值 0.8、前景中心方形裁剪、RGB 按 alpha 预乘到黑底。训练渲染要求提供有效 alpha；RGB 推理输入使用 BiRefNet 生成 alpha 后进入同一裁剪流程。项目根目录的 `run_trellis.2.py` 只转发到此入口。

## 6. 显存与耗时

- 全流程加载约 16GB 权重（7 个基础模型约 15GB + DINOv3 1.2GB + BiRefNet 0.9GB + adapters 56MB）。
- 单图推理显存峰值约 20到24GB；建议至少 24GB 显存的 NVIDIA GPU。
- 单图端到端约 3到6 分钟（GLB remesh 阶段 CPU 密集）。

## 7. 常见问题

- 报 ModuleNotFoundError: No module named trellis2：请用 python scripts/inference.py 从包根目录运行（脚本会自动把包根加入 sys.path）。
- 报 Input type ... weight type ... should be the same：DINOv3/BiRefNet 必须走 CUDA；确认 nvidia-smi 可见 GPU、--device cuda。
- attention backend 报错：dense 注意力可用 ATTN_BACKEND=sdpa 回退到 PyTorch；但 sparse 注意力必须装 flash_attn（或 xformers，设 SPARSE_ATTN_BACKEND=xformers），不能只靠 sdpa。
- flash-attn 编译 OOM：设 MAX_JOBS=2 pip install flash-attn --no-build-isolation。
- GLB 导出报 nvdiffrast/cumesh 缺失：确认 install.sh 第 4 步成功，python -c 导入 nvdiffrast, cumesh, flex_gemm 无报错。
