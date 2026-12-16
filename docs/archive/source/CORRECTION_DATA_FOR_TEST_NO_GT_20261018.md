# 更正：data_for_test 无对应 3D 真值（2026-10-18）

用户明确更正：仓库里的 `001` 与 `data_for_test/001` 没有任何关系；`data_for_test/001` 没有对应 3D 资产；`data_for_test/` 中所有图像都没有对应 3D 数据。

因此，以下类型的比较全部撤回，不能作为对象级质量结论：
- `data_for_test/*` 推理结果与 `data_for_train/<同编号对象>/canonical_geometry.npz` 的 Chamfer；
- 由上述错误配对得到的 depth/length、up/length 比例误差；
- 由上述错误配对得到的固定相机 silhouette IoU；
- 将 `data_for_test/*` 的生成细节或厚度归因到同编号池对象的结论。

仍然有效：
- `data_for_train` 池对象自身的 GT geometry → shape encoder/latent → 固定 shape decoder 诊断；
- 该诊断的 20 train + 20 holdout 结果、哈希校验和 GPU6 重解码逐位一致性；
- 仅描述无 GT 配对输入的生成行为，例如输出比例或取景敏感性，但不能称为相对于真实对象的误差或质量改善。

后续正式质量评估必须使用有明确图像—3D 配对关系的 holdout 数据，或另行建立可靠配对集；`data_for_test/` 只能作为无真值推理样例。
