# end-end-test

本仓库保存无人机视觉追踪和避障实验，以及共用的 Gazebo 仿真代码。

| 项目 | 任务 | 入口 |
| --- | --- | --- |
| 三维无人机视觉追踪与多障碍避让 | 无人机在三维空间追踪另一架三维运动的无人机 | [3D 追 3D 结题归档](projects/3d-to-3d/) |
| GC-VAT 论文复现 | 在 Gazebo 中进行 3D 追 3D 训练与 C2 评估 | [GC-VAT 代码、模型与指标](projects/gc-vat-3d-to-3d/) |
| D-VAT 官方源码复现 | 在 Gazebo 中直接训练 3D 追 3D 的 C2 任务 | [D-VAT-Official-C2 代码与模型](projects/d-vat-official-c2/) · [100 局评估记录](projects/d-vat-official-c2/artifacts/2026-12-17-official-c2/) |
| 三维无人机追踪平面目标与复杂障碍避让 | 三维运动的无人机追踪平面运动目标 | [3D 追 2D 开发入口](projects/3d-to-2d/) |

[共用仿真与 AutoDL 恢复说明](gazebo-occlusion-one-pillar/README.md) · [训练和评估代码](gazebo-occlusion-one-pillar/visual-tracking/)

## 前期实验

- [视觉跟车模型、评估和回放](artifacts/2026-11-14/)
- [定高四旋翼 Stage A](artifacts/2026-11-15/quad-a-visible-gap/)
- [定高原尺寸 X3 的 C1 与 C2](artifacts/2026-11-25/native-x3-c1-c2/)
- [定高原尺寸 X3 的复杂路线评估](artifacts/2026-11-25/native-x3-c2-v4/)
