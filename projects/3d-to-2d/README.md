# 三维无人机追踪红色地面差速车（3D→2D）

[2026-12-15 模型与评估归档](artifacts/2026-12-15/) · [新版 3C 选中模型（第 8 轮）](artifacts/2026-12-15/stage3C-512/best.zip) · [第 512 轮](artifacts/2026-12-15/stage3C-512/final.zip)

[当前 RGB 课程与奖励方案](CURRICULUM.md) 覆盖 1、2A、2B、3A、3B、3C。

历史自由视角跟踪课程按 `1-rear` → `2N-rear` 的顺序进行。原 `2N` 保留固定航向，供旧检查点复现。此前的 [实验归档](artifacts/2026-12-13/README.md) 记录了用 2R 模型在 2N 的迁移评估。后续固定航向 2N 已训练 256 轮，选中第 192 轮。它仍为双输出模型。

## 车后起步，允许侧向跟踪（1-rear → 2N-rear）

两阶段均为 30 m × 30 m、20 Hz、每局 25 s（500 步）。红车在原 30 s 路线上按 1.20 倍速度行驶。无人机机身水平合速度上限 1.60 m/s，角速度上限 1.50 rad/s。每阶段用 8 个环境，每环境每轮采样 256 步，更新 256 轮。每轮 5 个 epoch，batch 256，CNN 学习率 1e-5，其余网络 3e-5。只输入 256 × 144 RGB。

- `1-rear` 不放障碍物。初始车头方向在整圆均匀抽样，每局有 5 段平滑转向，包含左转和右转，车速约 0.70–0.90 m/s。
- `2N-rear` 包含实体和三条短隧道，红车穿过其中一至两条，从其余隧道旁绕过。使用 `1-rear` 选出的三输出模型继续训练，保留优化器状态。

两个阶段定高 4.80 m。隧道净宽 1.00 m，外宽 1.36 m，净高 0.92 m。红车含轮毂宽 0.883 m，居中时单侧留出 0.0585 m。仅该环境的路线复核与逐帧碰撞判定使用随车身旋转的车体和车轮矩形包络，生成路线的最小平面净距要求为 0.025 m。地图、车道、穿洞安排、相机 55° 俯角沿用 2N。重置时无人机从车辆正后方起步，机头与车头同向，相机对准车顶中心，取消初始位置扰动。红车只向前行驶，车头方向就是路线切向。此后由 RGB 策略控制机身前向速度、机身左向速度和偏航角速度，左转为正，角速度限幅 1.5 rad/s。仿真按飞机自身位姿积分，控制器不读取车辆真值或未来路线。

- 阶段 1 和 2N 均从车后起飞。相机光轴在车顶高度的水平前伸距离 L 约为 2.778 m，车顶中心比底盘原点靠后 0.11 m。期望水平间距 d₀ = L + 0.11 ≈ 2.888 m，从无人机到车辆底盘原点测量。飞行过程中允许从任意方向观察。
- 可见时，距离分 D = 1 / (1 + ((d − d₀)/0.85)²)。用车顶中心在图像中的投影计算居中分 C = max(0, 1 − √(u² + v²))，u、v 以画面中心为原点，分别除以半幅图像宽度和半幅图像高度。阶段 1 续训使用航向分 H = (1 + cos(车头航向 − 无人机航向)) / 2。小车只前进，车头方向为轨迹切线。可见时跟踪分为 0.65 × (0.40 D + 0.30 C + 0.30 H) + 0.35 × 有效跟踪指示量。航向和居中程度不影响有效跟踪判定。策略仍只接收 RGB。
- 阶段 1 目标不可见时基础分为 −0.15。阶段 2N 恢复最初的训练奖励。令 e 为无人机到理想车后点的水平距离与相机光轴在车顶高度的投影到车顶中心的距离两者中的较大值，V 表示车顶中心在视场内且未被遮挡。基础分为 0.65 / (1 + (e / 0.85)²) + 0.35 × I(V 且 e ≤ 0.70 m) − 0.15 × (1 − V)。车后位置和瞄准要求只用于训练奖励，评估仍按车体可见性和水平间距计算。
- 阶段 2N 仅在车体中心仍在隧道内、车顶中心在视场内且被本隧道遮挡时，改用 0.65 × [0.6 exp(−0.5 (横向偏差/0.5)²) + 0.4 exp(−0.5 (纵向偏差/1.0)²)]。从无人机水平位置分别沿相机朝向和车头朝向前移 L，计算各点到隧道中线的横向距离以及与车顶中心沿中线的纵向距离，各取较大值。离开隧道后立即恢复基础分。
- 两阶段每步再扣 0.10 × min((速度变化量/0.30)², 1)，失败时总分为 −5。
- 有效跟踪要求相机到车体中心的连线无遮挡、车辆中心在视场内、|d − d₀| ≤ 0.70 m 且未失败。分母为无遮挡帧，主动转离车辆会丢分。单局需完整结束、有效跟踪率 ≥ 99%、无遮挡帧可见率 ≥ 96%。评估不要求机身位于车后。
- 新配置标记为 horizontal_distance_clear_v2。对存档轨迹重新统计时，按位置重算距离误差，不改变已保存的轨迹、奖励或模型。要复现原随机起点和旧评分，请使用原训练目录的 source 快照。
- 首次用旧版阶段 1 权重初始化时，在 run_course.py train 中指定 `--stage 1-rear --init-from-xy --model artifacts/2026-12-12/stage-1/final.zip` 并指定新的输出目录。继承 CNN、LSTM、价值网络和前两维输出，偏航均值初始为零，Adam 重新初始化。续训或评估三输出模型时不要再传 `--init-from-xy`。
- 两阶段分别使用独立运行目录，输出子目录分别为 `stage1` 和 `stage2`。训练进程按原约定写入 `status`。配套选模使用 `course_select.py <运行目录> stage1` 或 `course_select.py <运行目录> stage2`，从 9 个检查点中筛选，再独立评估 100 局。
- 无需训练即可用 `python -m unittest test_course_geometry test_rear_tracking` 检查几何和方向变化。

## 旧版固定航向课程（2R、2N、3A、3B、3C）

使用 `run_course.py` 训练或评估新版环境。下文的 `run_ground.py` 和数字编号仍可复现旧场景，旧阶段 2 的 208 轮模型与新 2R 的序号独立。机载观测只有 256 × 144 RGB。网络直接输出二维速度动作，速度上限 1.3 m/s，20 Hz，2N 定高 3.8 m，其他课程定高 3.2 m，镜头向下倾斜 55°。

- 2R 使用 30 m × 30 m 场地，每局 30 秒。有 7 个实体障碍和 3 个短隧道（1.2、1.6、2 m）。每局穿过 1–2 个，绕开其余隧道，车道方向随机旋转。地图、车速、隧道角度和绕行侧随种子变化。
- 2N 同时缩窄隧道和提高无人机。隧道净宽从 2.44 m 调至 2.00 m，外宽从 2.80 m 调至 2.36 m，两侧壁厚各 0.18 m。无人机定高 3.80 m，斜视角仍为 55°，相机视轴在车顶高度的水平前伸距离随高度从约 1.66 m 调整为约 2.08 m。沿用 2R 的隧道长度、红车路线生成、实体障碍布局、奖励权重和评估标准。先按原外廓采样地图，收窄后再次检查行车净距。使用下方命令时将 `--stage 2R` 改为 `--stage 2N`，结果写入新的目录。选模脚本从训练目录的 `config.json` 读取环境编号。
- 后续 3A、3B、3C 的几何生成器使用 40 m × 40 m 地图，14 个实体障碍、3 个短隧道和 2 个长隧道。分别引入直线、弧线和 S 形布局。需单独启动，阶段 2 完成后不会自动运行。
- 基础奖励与下文旧版一致。车中心位于隧道内、仍在视场内且所在隧道实际遮挡车顶时，基础分改用 `0.65 × (0.6 exp(−0.5(d⊥/0.5)²) + 0.4 exp(−0.5(d∥/1.0)²))`。横向误差用相机视轴在车顶高度平面的落点到中心线的距离，纵向误差用该落点与车顶中心沿隧道的弧长差。全部非终止步再扣 `0.1 min((‖Δv‖/0.30)²,1)`，每局第一步不扣。失败步为 −5。真值只用于训练奖励和统计，不参与策略输入或动作修正。
- 评估用实际相机位置与小车车体中心（车体模型局部高度 0.095 m）的三维连线，逐帧检测它与本局所有实体、隧道侧墙和顶板是否相交。无遮挡帧数 `clear_frames` 是可见率和有效跟踪率的共同分母，包括未遮挡但目标在视场外的帧。分母为零的回合两率留空且不达标。`visibility` 的分子要求车体中心在画面内，`tracking` 的分子进一步要求原任务水平跟踪误差 ≤0.70 m 且非失败步。单局须正常跑满且两率分别至少 96%、99% 才达标。阶段总体按帧加权。选模与独立测试均使用 `course_metrics.py` 的 `summary.json`。本轮迁移前的训练日志、单个 worker 的底层 `evaluation.json`、`legacy` 与 `pre-los-summary.json` 是旧统计，不能作为最后结论。
- 出口重捕获要求出隧道后前 2 秒内连续至少 5 帧在隧道外有效跟踪。分别按实际到达出口和所有计划出口报告。阶段 2 目标为至少 98% 的局达标、整批有效跟踪率至少 99.5%、短隧道重捕获率至少 98%，并报告遮挡时的平均相邻速度变化。
- 默认从阶段 1 最终模型启动 2R，8 × 256 采样，批量 256，5 个 epoch，CNN 学习率 1e-5，其他模块 3e-5。`update-NNNN.zip` 保存于完成第 N 次更新后。筛选取 9 个固定节点（8、32、64、96、128、160、192、224、256），先比较达标局数，再看完整局数、计划出口恢复率、全程覆盖和遮挡时速度变化。独立评估另用 40000–40099。

~~~bash
py=/opt/gazebo-visual-tracking/venv/bin/python
job=$(mktemp -d /root/autodl-tmp/results/ground-2R-XXXXXXXX)
"$py" run_course.py train --stage 2R --model artifacts/2026-12-12/stage-1/final.zip --seed 17 --updates 256 --output "$job/stage2"
echo complete > "$job/status"
"$py" course_select.py "$job"
~~~


该项目用 RGB 学习定高追踪。X3 的高度固定为 3.20 m，偏航保持在初始方向。无人机的动作是水平速度 `(vx, vy)`，合速度上限为 1.30 m/s。控制和 RGB 相机均为 20 Hz。机载相机朝前下方俯视 55°，分辨率为 256 × 144。

差速车沿地面运动。目标轨迹按路径弧长推进，车头沿路径切线转向。Gazebo 使用原有差速底盘外形，车身和顶盖为红色，速度和转向遵循差速车运动学。策略只接收机载 RGB，网络复用 3D 追 3D 的三层 CNN、96 维图像特征、96 单元 LSTM 和 RecurrentPPO。输出层适配两个水平动作。

## 场景

| 阶段 | 场地 | 目标运动 |
| --- | --- | --- |
| 1 | 24 × 16 m，无障碍物，14 s | 随种子变速和平滑转弯 |
| 2 | 24 × 16 m，7 个实心矮障碍和 3 个分开的隧道，30 s | 每局重抽位置和通行方式。红车绕过实心障碍，也可从隧道侧面绕行或从开口穿过 |
| 3 | 36 × 24 m，16 个实心障碍、3 条短隧道和 2 条直线长隧道，120 s | 红车变速穿行三段车道，包含连续变道和两次半圆回转。每局至少穿过一条短隧道和一条长隧道，另外至少绕行一条隧道 |

最高障碍物为 1.10 m。按机身最低点距机体参考点 0.30 m 的保守包络估计，无人机底部至少高出最高障碍物 1.80 m。隧道由同色同尺寸的实心块在中间开洞形成，外尺寸为 1.20 × 2.80 × 1.10 m。三个隧道分别在相距较远的区域随机取位，外轮廓的净间隔至少为 2.49 m。隧道开口净宽 2.44 m，净高 0.92 m。红车顶约 0.61 m。隧道顶可遮挡无人机的 RGB 视线。每局从 0、1、2 次穿洞中抽取一种，其余隧道从侧面绕行。红车在各障碍之间平滑换道，并按种子改变起点、终点、转弯和速度。

阶段 3 的短、长隧道分别长 1.20 m 和 5.60 m，均沿 x 轴贯通，净宽 2.44 m，净高 0.92 m。障碍物外轮廓之间至少留 1.20 m。每次重置随机生成行驶方向、隧道位置、穿行方式、弯道和速度。预览图左侧按场景几何绘制红车全程路线，右侧为 Gazebo 短隧道和长隧道入口画面。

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
"$py" preview_stage.py --stage 3 --seed 5 --output /tmp/ground-tracking-stage3
"$py" run_ground.py train --stage 1 --output /root/autodl-tmp/results/ground-stage-1-run
"$py" run_ground.py train --stage 2 --resume /root/autodl-tmp/results/ground-stage-1-run/final.zip --output /root/autodl-tmp/results/ground-stage-2-run
"$py" run_ground.py evaluate --stage 2 --model /root/autodl-tmp/results/ground-stage-2-run/final.zip --output /root/autodl-tmp/results/ground-stage-2-eval
~~~

预览用真值构造动作，只用于检查场景、动作、遮挡和几何净空。归档的 3D 追 3D 版本见 [3D 追 3D 归档](../3d-to-3d/)。

## 训练归档

[阶段 1 和阶段 2 的模型、训练配置、评估及俯视视频](artifacts/2026-12-12/README.md)。

## Stage 2A | short straight tunnels

The current RGB curriculum is 1-rear, 2A, 2B, 3A-rgb (2 to 4 m
straight tunnels), 3B-rgb (curved tunnels) and 3C-rgb (mixed layouts).
The archived fixed-yaw 3A/3B/3C commands are separate from the RGB course.

Use run_course.py train --stage 2A with a three-action Stage 1 checkpoint.
Each scene contains solid obstacles and three 1.00 m wide openings. The car
traverses one or two of the 1.2, 1.4 and 1.6 m tunnels and bypasses the rest.
The 4.80 m drone starts aligned behind the car. Only RGB reaches the policy.

Stage 2A retains the Stage 1 heading reward (40% distance, 30% image centering,
30% heading within the continuous 65%, plus 35% for in-range tracking). A
blocked line of sight does not remove the reward if the body projects into
the camera frustum. Leaving the frustum costs 0.15. The same velocity-change
penalty applies in both cases. Failure overrides the score with -5. The tunnel
coordinates and rear position do not contribute. Logs separate reward_in_fov,
reward_center_score and reward_valid from actual visibility and valid tracking.
Evaluation uses only unblocked frames in both denominators, including missed
frames with a clear line of sight. A pass requires a completed episode, 99%
valid tracking and 96% visibility or better, with no safety failure.

## Stage 2B | straight tunnel continuation

Start from artifacts/2026-12-14/stage2A-256/final.zip. The three tunnel lengths
are 1.6, 1.8 and 2.0 m. Width, car speed, one or two passages per episode,
seven solid obstacles, 25 s duration and 20 Hz RGB control match Stage 2A.
The stage2a_heading_433 reward identifier is shared by both stages.
The three body-frame controls are forward speed, left speed and yaw rate.
Run from projects/3d-to-2d with a fresh output directory.

~~~bash
python run_course.py train --stage 2B --model artifacts/2026-12-14/stage2A-256/final.zip --updates 256 --seed 17 --output "$RUN/stage2"
~~~

## Stage 3A | straight 2, 3 and 4 m tunnels

Use the 2B final checkpoint with the three-action RGB policy.
Each 25 s episode uses three randomly ordered tunnels. The car drives through
one or two of them. The longer slots are spaced by their endpoints and
validated with the full car footprint. Reward and PPO settings carry over from 2B.
The old fixed-yaw stage label 3A is reserved for archived results.

~~~sh
python run_course.py train --stage 3A-rgb --model "$STAGE2B_FINAL" --updates 256 --seed 17 --output "$RUN/stage3"
~~~

## Stage 3B | curved 2, 3 and 4 m tunnels

Use the 3A-rgb final checkpoint. The 7 solid obstacles, nominal lengths, 1 m
clear width, 25 s episode and frustum-based RGB training reward carry over.
Each of the 3 tunnels now bends left or right by 0.65 to 1.03 rad. The car
traverses one or two and bypasses the others. The policy sees only RGB.
The fixed-yaw legacy 3B and 3B-rgb labels remain distinct.

~~~sh
python run_course.py train --stage 3B-rgb --model "$STAGE3A_FINAL" --updates 256 --seed 17 --output "$RUN/stage3"
~~~

## Stage 3C | RGB mixed corridors

The three-output environment uses the 3C-rgb label. See CURRICULUM.md for
the shape and timing distributions. Geometry lives in mixed_course.py.
Tests cover the old and new labels, slot dimensions across resets,
the car footprint, physical occlusion and reward. The inspection script
does not load any policy. Use a new output directory for each preview.

~~~sh
python -m unittest test_stage3c test_stage2a test_rear_tracking test_course_geometry
python preview_stage3c.py --output "$OUT" --seeds 276 304 349 595
python plot_stage3c.py "$OUT" "$OUT/figures"
~~~

The first two commands use the project Gazebo environment. The plotting
command only needs NumPy, Pillow and Matplotlib, and can run separately.
The sheets plot all 2,001 centre positions at 20 Hz, including two open loops. Camera stills
show the car set on the sampled route before entering a portal.


The current 3C-rgb geometry (3c_tight_v2) has a 1.5 m quarter-turn radius, 6 to
8 m right-angle tunnels, and two 70 to 90 degree bends per S tunnel. Separate
tunnels have 4 m of clearance. The trajectory includes at least 5 m and 6 s
of open travel between successive passages. A route lasts 100 seconds.

To record the 3B policy's actual RGB inputs for the first passage, run

~~~sh
python capture_stage3c.py --model "$STAGE3B_FINAL" --output "$OUT/onboard" --seed 304
~~~

Individual PNG files match the raw observations. The video is an H.264 preview.
The CSV contains frame timestamps and observation hashes. The route in
layout.json covers the entire episode, even when only the first passage is recorded.
