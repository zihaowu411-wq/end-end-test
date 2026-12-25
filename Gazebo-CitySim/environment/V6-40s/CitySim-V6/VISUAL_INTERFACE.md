# V6 统一视觉接口（新实验）

新实验使用 `visual_interface.py` 中的 **DEFAULT_CAMERA**：

- RGB，224 × 224 像素，水平视场角 90°；方形图像和方形像素的垂直视场角也是 90°。
- 原始 RGB 图像尺寸 HWC = 224 × 224 × 3；后续张量排列、图像历史、归一化由各算法自行决定。
- 动作空间、控制接口、动力学、奖励由各算法自行定义，本模块不处理这些内容。

`configure_camera(world)` 设置 SDF 树中已有的 `front_rgb` 摄像头宽、高和水平视场角。亦可用 `write_camera_variant(input_sdf, output_sdf)` 写出独立的相机配置 SDF，不覆盖原文件。实际环境应同步使用 `DEFAULT_CAMERA.resolution` 的原始相机尺寸与 `DEFAULT_CAMERA.horizontal_fov_rad` 的相机参数，而非事后改变画面尺寸。

## 历史复现

原 `v6.py`、历史数据、模型与脚本保持不变，对应256 × 144、70°水平视场角。历史相机规格也明确保留在 `LEGACY_CAMERA` 中。旧模型不自动兼容新视觉规格，不能将历史指标直接标成新接口结果。路线、场景几何、碰撞对象和历史资料均未更改。

本次只更新通用摄像头接口及文档，静态配置单元测试不启动 Gazebo、训练或评估；尚未验证整个新环境运行链。
