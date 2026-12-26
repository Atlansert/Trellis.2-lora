"""逐视角稀疏结构（SS）潜变量数据集（配对的图-潜变量监督）。

职责：每个物体一条实例，训练时随机抽一张渲染视图，配对该视图对应的 SS latent；
支持两种帧约定（'view' 逐视角相机系 / 'canonical' 每物体唯一规范帧），并按宽高比与
姿态偏角过滤视角；可选 canonical 审批契约（canonical_manifest）做哈希绑定校验。
输入：roots（数据根目录配置）与过滤/契约参数；输出：{'x_0': latent, 'cond': 条件图}。
契约：canonical_manifest 只能与 latent_frame='canonical' 同用；启用契约后，数据根目录、
物体集合与逐视角文件都必须与契约一致，且每次取样本都会重新校验哈希（fail closed）。
坐标约定：raw 轴 = (depth, length, up)。
"""

import csv, json, os
from typing import *
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from ..utils.image_preprocessing import (
    normalize_image_preprocess_config,
    prepare_condition_image,
)

class ImageConditionedSparseStructureLatentViews(Dataset):
    """TRELLIS.1-style paired supervision: each rendered view is paired with
    the SS latent of the mesh rotated into that view's camera frame.

    中文：每个渲染视角配一份"把网格旋转到该视角相机系"后的 SS 潜变量。
    """
    def __init__(self, roots: str, *, image_size=512, min_aesthetic_score=0.0,
                 crop_scale=1.2, crop_scale_jitter=None, skip_snapshot=True,
                 num_views=24, latent_frame='view',
                 canonical_latent_root=None, min_view_aspect=0.0,
                 max_view_offaxis=None, view_azimuths=None, canonical_manifest=None,
                 view_sampling='random', preprocess_config=None,
                 allow_staged_contract=False, **kwargs):
        cfg=json.loads(roots) if isinstance(roots,str) else roots
        self.image_size=image_size; self.num_views=num_views
        self.latent_frame=str(latent_frame)
        # latent_frame: 'view' = 每张视图配该视角相机系下的 latent；'canonical' = 目标为每物体唯一的规范帧 latent
        if self.latent_frame not in ('view', 'canonical'):
            raise ValueError("latent_frame must be 'view' or 'canonical'")
        self.canonical_latent_root=canonical_latent_root
        self._contract_root=None; self._contract_objects=None
        # 审批契约：给出 canonical_manifest 时加载并强校验；allow_staged_contract 决定是否放行未审批数据
        if canonical_manifest is not None:
            if self.latent_frame != "canonical":
                raise ValueError("canonical_manifest requires canonical latent_frame")
            from .canonical_contract import load_canonical_contract
            self._contract_root, self._contract_objects=load_canonical_contract(
                canonical_manifest, canonical_latent_root, allow_staged=allow_staged_contract)
        self.crop_scale=float(crop_scale)
        self.crop_scale_jitter=None if crop_scale_jitter is None else tuple(float(x) for x in crop_scale_jitter)
        self.view_sampling=str(view_sampling).lower()
        if self.view_sampling not in ('random', 'balanced'):
            raise ValueError("view_sampling must be 'random' or 'balanced'")
        self.preprocess_config=normalize_image_preprocess_config(preprocess_config)
        self.min_view_aspect=float(min_view_aspect)
        if self.min_view_aspect < 0:
            raise ValueError('min_view_aspect must be >= 0 (0 = 不过滤视角)')
        # 目标长轴相对正侧视轴的偏角（度）。None 表示不按姿态过滤。
        # 宽高比过滤会把 30°/45° 斜侧视留下来，那些图看起来都像长车，
        # 目标朝向却差几十度，模型会把车身平均成圆管。
        self.max_view_offaxis = None if max_view_offaxis is None else float(max_view_offaxis)
        if self.max_view_offaxis is not None and self.max_view_offaxis < 0:
            raise ValueError('max_view_offaxis must be >= 0')
        # 方位角白名单（度）：只保留文件名 _cam_NNN 命中这些方位角的视图。
        # 用于「训练时只用 0°/90°」这类受控对照；None 表示不按方位过滤。
        self.view_azimuths = None if view_azimuths is None else sorted({int(a) % 360 for a in view_azimuths})
        # crop_scale 必须 >= 1：裁剪框相对物体包围盒的放大倍数（1.0 = 刚好贴边，与推理一致）
        if self.crop_scale < 1.0:
            raise ValueError('crop_scale must be >= 1.0 (1.0 = 物体占满画面，与推理一致)')
        if self.crop_scale_jitter is not None:
            if len(self.crop_scale_jitter) != 2 or not (1.0 <= self.crop_scale_jitter[0] <= self.crop_scale_jitter[1]):
                raise ValueError('crop_scale_jitter must be [low, high] with 1.0 <= low <= high')
        if min_aesthetic_score < 0:
            raise ValueError('min_aesthetic_score must be non-negative')
        self.value_range=(0,1); self.normalization=None
        # 默认关闭快照：SS 是 8 通道 3D latent，通用可视化不适用；且 trainer
        # 的 snapshot() 调用未包 try，失败会终止训练。配好 snapshot_sampler_params
        # 后可显式传 skip_snapshot=false，拿到与线上同口径的中间图。
        self.skip_snapshot = bool(skip_snapshot)
        # random：每个对象一条实例，在 __getitem__ 中随机取视角（兼容旧实验）。
        # balanced：显式展开为 object×view，每个 epoch 由 ResumableSampler 打乱，
        # 从而保证一个完整 epoch 内每个有效视角恰好出现一次。
        self.instances=[]
        self.object_records=[]
        self._view_aspect={}
        self._view_offaxis={}
        for _, r in cfg.items():
            base=r.get('base', next(iter(r.values())) if r else '')
            latent_root=r.get('ss_view_latent')
            render_root=r.get('render_cond', os.path.join(base,'renders_cond'))
            if not latent_root: raise ValueError('data_dir requires ss_view_latent')
            # 契约模式：数据根目录必须与契约记录的输出目录完全一致，否则直接报错
            if self._contract_root is not None:
                from pathlib import Path
                if Path(base).resolve()!=self._contract_root or Path(render_root).resolve()!=(self._contract_root/'renders_cond_t').resolve():
                    raise ValueError('data roots differ from canonical contract')
                if Path(latent_root).resolve()!=(self._contract_root/'ss_latents_views_canon').resolve():
                    raise ValueError('view latent root differs from canonical contract')
            if self.min_view_aspect > 0:
                cap=os.path.join(render_root, '_view_aspect.json')
                if os.path.isfile(cap):
                    with open(cap) as cache_file:
                        self._view_aspect.update(json.load(cache_file))
            if self.max_view_offaxis is not None:
                cap=os.path.join(render_root, '_view_offaxis.json')
                if not os.path.isfile(cap):
                    raise FileNotFoundError(
                        f'max_view_offaxis={self.max_view_offaxis} 需要 {cap}')
                with open(cap) as cache_file:
                    self._view_offaxis.update(json.load(cache_file))
            # 从 metadata.csv 读美学分与 cond_rendered，得到允许训练的候选物体集合
            eligible=None
            metadata_path=os.path.join(base, 'metadata.csv')
            if os.path.isfile(metadata_path):
                eligible=set()
                with open(metadata_path, newline='') as mf:
                    for row in csv.DictReader(mf):
                        try:
                            score=float(row.get('aesthetic_score', 0))
                        except (TypeError, ValueError):
                            score=0.0
                        rendered=str(row.get('cond_rendered', '')).lower() == 'true'
                        if rendered and score >= min_aesthetic_score:
                            eligible.add(row.get('sha256', ''))
            # 逐个物体：按元数据/契约过滤后，收集合格视角并登记实例
            for obj in sorted(os.listdir(latent_root)):
                if eligible is not None and obj not in eligible: continue
                if self._contract_objects is not None and obj not in self._contract_objects: continue
                od=os.path.join(latent_root,obj)
                if not os.path.isdir(od): continue
                with open(os.path.join(render_root,obj,'transforms.json')) as f: frames=json.load(f)['frames']
                n=min(self.num_views,len(frames))
                if self.latent_frame=='canonical':
                    # 规范帧：目标是每个对象唯一的 latent，条件用任意一张渲染视图
                    cp=os.path.join(self.canonical_latent_root, f'{obj}.npz')
                    if not os.path.exists(cp):
                        continue
                    valid=[i for i in range(n)
                           if os.path.exists(os.path.join(render_root,obj,frames[i]['file_path']))]
                    # 规范帧目标是「最侧视」那一帧。端视/大斜视的长高比和这个目标相反，
                    # 留着会让模型忽略输入图的比例、把截面越训越瘦。只保留侧视。
                    if self.min_view_aspect > 0:
                        table=self._view_aspect.get(obj)
                        if table is None:
                            valid=[i for i in valid
                                   if self._foreground_aspect(os.path.join(
                                       render_root, obj, frames[i]['file_path']))
                                   >= self.min_view_aspect]
                        else:
                            valid=[i for i in valid
                                   if table.get(os.path.basename(frames[i]['file_path']), 0)
                                   >= self.min_view_aspect]
                    valid=self._filter_offaxis(obj, frames, valid)
                    valid=self._filter_azimuth(frames, valid)
                    # 视角过滤不能改变契约认可的视图集合
                    if self._contract_objects is not None:
                        contract_views=self._contract_objects[obj]["input_views"]
                        if valid!=contract_views:
                            raise ValueError(f"configured filters change canonical contract views: {obj}")
                    if valid:
                        record=(render_root,obj,cp,valid)
                        self.object_records.append(record)
                        if self.view_sampling == 'balanced':
                            self.instances.extend((render_root,obj,cp,[v]) for v in valid)
                        else:
                            self.instances.append(record)
                else:
                    # 逐视角相机帧：每张图配自己的 latent。端视的长轴不在 index1，
                    # 和 TRELLIS.2 底座的规范帧先验冲突，所以同样只保留侧视。
                    valid=[i for i in range(n)
                           if os.path.exists(os.path.join(od, f'{i:03d}.npz'))
                           and os.path.exists(os.path.join(render_root, obj, frames[i]['file_path']))]
                    if self.min_view_aspect > 0:
                        table=self._view_aspect.get(obj)
                        if table is None:
                            valid=[i for i in valid
                                   if self._foreground_aspect(os.path.join(
                                       render_root, obj, frames[i]['file_path']))
                                   >= self.min_view_aspect]
                        else:
                            valid=[i for i in valid
                                   if table.get(os.path.basename(frames[i]['file_path']), 0)
                                   >= self.min_view_aspect]
                    valid=self._filter_offaxis(obj, frames, valid)
                    valid=self._filter_azimuth(frames, valid)
                    if valid:
                        record=(render_root,obj,od,valid)
                        self.object_records.append(record)
                        if self.view_sampling == 'balanced':
                            self.instances.extend((render_root,obj,od,[v]) for v in valid)
                        else:
                            self.instances.append(record)
        # 最终一致性校验：实际物体集合必须与契约完全相同（多一个少一个都报错）
        if self._contract_objects is not None:
            names=[item[1] for item in self.object_records]
            if len(names)!=len(self._contract_objects) or set(names)!=set(self._contract_objects):
                raise ValueError('configured roots/metadata filters change canonical object set')
        print(f'{self.__class__.__name__}: {len(self.object_records)} objects, '
              f'{len(self.instances)} samples, '
              f'{sum(len(x[3]) for x in self.object_records)} view pairs, '
              f'view_sampling={self.view_sampling}, '
              f'latent_frame={self.latent_frame}, '
              f'min_view_aspect={self.min_view_aspect}, '
              f'max_view_offaxis={self.max_view_offaxis}, '
              f'view_azimuths={self.view_azimuths}, '
              f'preprocess={self.preprocess_config}', flush=True)
    def _filter_offaxis(self, obj, frames, valid):
        """按目标长轴偏角（度）过滤视角；该物体没有偏角缓存表时不保留任何视角。"""
        if self.max_view_offaxis is None:
            return valid
        table=self._view_offaxis.get(obj)
        if not table:
            return []
        kept=[]
        for i in valid:
            ang=table.get(os.path.basename(frames[i]['file_path']))
            if ang is not None and float(ang) <= self.max_view_offaxis:
                kept.append(i)
        return kept
    def _filter_azimuth(self, frames, valid):
        """按方位角白名单过滤视角（从文件名 *_cam_NNN.png 解析，NNN 即方位角）。"""
        if self.view_azimuths is None:
            return valid
        import re as _re
        keep=set(self.view_azimuths); out=[]
        for i in valid:
            m=_re.search(r'_cam_(\d{3})\.png$', os.path.basename(frames[i]['file_path']))
            if m is not None and int(m.group(1)) % 360 in keep:
                out.append(i)
        return out
    @staticmethod
    def _foreground_aspect(path):
        """用 64x64 缩略图的 alpha 前景估计宽高比（长轴/短轴），用于筛掉端视/大斜视图。"""
        im=Image.open(path).convert('RGBA').resize((64, 64), Image.Resampling.BOX)
        a=np.array(im.getchannel('A'))
        ys,xs=np.nonzero(a>32)
        if len(xs)<4:
            return 0.0
        return (xs.max()-xs.min()+1)/max(1, ys.max()-ys.min()+1)
    def __len__(self): return len(self.instances)
    def _image(self,p):
        """Apply the same foreground/crop/premultiply contract as inference."""
        with Image.open(p) as source:
            image=source.copy()
        crop_scale=self.crop_scale
        if self.crop_scale_jitter is not None:
            crop_scale=float(np.random.uniform(*self.crop_scale_jitter))
        image=prepare_condition_image(
            image,
            crop_scale=crop_scale,
            background_remover=None,
            max_input_size=self.preprocess_config['max_input_size'],
            alpha_threshold=self.preprocess_config['alpha_threshold'],
            require_informative_alpha=self.preprocess_config['require_informative_alpha'],
        )
        image=image.resize((self.image_size,self.image_size),Image.Resampling.LANCZOS)
        return torch.from_numpy(np.array(image, copy=True)).permute(2,0,1).float()/255.0
    def __getitem__(self,i):
        """随机抽一个合格视角，返回 {'x_0': 该视角 latent, 'cond': 处理后的条件图}。"""
        rr,obj,od,valid=self.instances[i]
        v=int(valid[0]) if len(valid) == 1 else int(np.random.choice(valid))
        # 契约模式下每次取样本都重新校验帧序列哈希，防止初始化后数据被替换
        if self._contract_objects is not None:
            from .canonical_contract import file_sha256
            record=self._contract_objects[obj]
            if file_sha256(os.path.join(rr,obj,'transforms.json'))!=record['transforms_sha256']:
                raise ValueError(f'canonical frame sequence changed after initialization: {obj}')
        with open(os.path.join(rr,obj,'transforms.json')) as f: fr=json.load(f)['frames'][v]
        if self.latent_frame=='canonical':
            lp=od                      # od 已是 <obj>.npz
        else:
            lp=os.path.join(od,f'{v:03d}.npz')
        image_path=os.path.join(rr,obj,fr['file_path'])
        if self._contract_objects is not None:
            view=next(item for item in record['views'] if item['view']==v)
            if file_sha256(lp)!=record['target_sha256'] or file_sha256(image_path)!=view['image_sha256']:
                raise ValueError(f'canonical image/target changed after initialization: {obj}')
        # latent 键：优先 'mean'（后验均值），否则 'z'
        with np.load(lp, allow_pickle=False) as latent:
            key='mean' if 'mean' in latent.files else 'z'
            x_0=torch.from_numpy(latent[key]).float()
        return {'x_0':x_0, 'cond':self._image(image_path)}

    def visualize_sample(self, x_0):
        """Return a valid image grid for generic trainer snapshots.

        Per-view SS latents are 8-channel 3-D tensors; they are not directly
        displayable by torchvision.  A central occupancy proxy keeps snapshot
        bookkeeping from interfering with the actual training path.

        中文：逐视角 SS latent 是 8 通道 3D 张量，torchvision 无法直接拼图，
        这里取中间切片的前 3 通道作为占位图，只为让快照流程不干扰训练主路径。
        """
        x = x_0 if isinstance(x_0, torch.Tensor) else x_0['x_0']
        return x[:, :3, :, :, x.shape[-1] // 2]
