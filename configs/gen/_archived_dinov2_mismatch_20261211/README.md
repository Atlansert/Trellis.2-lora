> # 已归档：DINOv2 错配线配置（2026-12-11）
>
> 按用户决定：不再考虑 DINOv2 训练 / DINOv3 推理的"错配"路线。
> 这些配置使用 DinoV2HubFeatureExtractor（dinov2_vitl14_reg, 518），
> 与线上 DINOv3 条件不匹配，历史上 ss33k 的好效果被诊断为"两个错误抵消"，
> 并非正确方案。保留仅为审计/复现历史，不可用于新训练。
>
> 原位置：configs/gen/；备份：_fix_backups_20261211_2040/configs/gen/
>
> 文件名列表：
- ss_canon8_dinov2_pool1302_lora64_frompretrain_40k.json
- ss_canon8_dinov2_pool1302_lora8_frompretrain_40k.json
- ss_canon8_dinov2_resume30to40_lora8_i1k.json
- ss_view8_dinov2_pool1302_lora32_frompretrain_40k.json
- ss_view8_dinov2_pool1302_lora64_frompretrain_40k.json
