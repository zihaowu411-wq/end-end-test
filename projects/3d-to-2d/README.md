# 三维无人机追踪红色地面差速车（3D→2D）

该项目用 RGB 学习定高追踪。X3 的高度固定为 3.20 m，偏航保持在初始方向。无人机的动作是水平速度 `(vx, vy)`，合速度上限为 1.30 m/s。控制和 RGB 相机均为 20 Hz。机载相机朝前下方俯视 55°，分辨率为 256 × 144。

差速车沿地面运动。目标轨迹按路径弧长推进，车头沿路径切线转向。Gazebo 使用原有差速底盘外形，车身和顶盖为红色，速度和转向遵循差速车运动学。策略只接收机载 RGB，网络复用 3D 追 3D 的三层 CNN、96 维图像特征、96 单元 LSTM 和 RecurrentPPO。输出层适配两个水平动作。

## 场景

| 阶段 | 场地 | 目标运动 |
| --- | --- | --- |
| 1 | 24 × 16 m，无障碍物，14 s | 随种子变速和平滑转弯 |
| 2 | 24 × 16 m，7 个实心矮障碍和 3 个分开的隧道，30 s | 每局重抽位置和通行方式。红车绕过实心障碍，也可从隧道侧面绕行或从开口穿过 |

最高障碍物为 1.10 m。按机身最低点距机体参考点 0.30 m 的保守包络估计，无人机底部至少高出最高障碍物 1.80 m。隧道由同色同尺寸的实心块在中间开洞形成，外尺寸为 1.20 × 2.80 × 1.10 m。三个隧道分别在相距较远的区域随机取位，外轮廓的净间隔至少为 2.49 m。隧道开口净宽 2.44 m，净高 0.92 m。红车顶约 0.61 m。隧道顶可遮挡无人机的 RGB 视线。每局从 0、1、2 次穿洞中抽取一种，其余隧道从侧面绕行。红车在各障碍之间平滑换道，并按种子改变起点、终点、转弯和速度。

## 奖励

令 `e` 为目标车顶中心与机载相机光轴在车顶高度平面的落点之间的水平误差。无人机保持定高时，落点位于其前方约 1.66 m。令 `V` 表示车顶中心在相机视野内且视线未被挡住，`I = 1[V 且 e ≤ 0.70 m]`。

正常步奖励为 `0.65 / (1 + (e / 0.85)^2) + 0.35 I − 0.15 (1 − V)`。平滑误差项在目标遮挡时仍提供跟踪信号。有效跟踪项直接对应指标，失去可见性的扣分促使策略尽快恢复画面内跟踪。碰撞、越界或偏离定高约束导致终止，当步奖励为 `−5`。到达计划时长按截断处理。

## 入口

在配置好 Gazebo 的 AutoDL 上使用仓库根目录中的项目文件。

~~~bash
cd /root/autodl-tmp/repos/end-end-test/projects/3d-to-2d
py=/opt/gazebo-visual-tracking/venv/bin/python
"$py" preview_stage.py --stage 1 --seed 17 --output /tmp/ground-tracking-preview
"$py" preview_stage.py --stage 2 --seed 17 --output /tmp/ground-tracking-preview
"$py" run_ground.py train --stage 1 --output /root/autodl-tmp/results/ground-stage-1-run
"$py" run_ground.py train --stage 2 --resume /root/autodl-tmp/results/ground-stage-1-run/final.zip --output /root/autodl-tmp/results/ground-stage-2-run
"$py" run_ground.py evaluate --stage 2 --model /root/autodl-tmp/results/ground-stage-2-run/final.zip --output /root/autodl-tmp/results/ground-stage-2-eval
~~~

预览用真值构造动作，只用于检查场景、动作、遮挡和几何净空。归档的 3D 追 3D 版本见 [3D 追 3D 归档](../3d-to-3d/)。

## 训练归档

[阶段 1 和阶段 2 的模型、训练配置、评估及俯视视频](artifacts/2026-12-12/README.md)。
