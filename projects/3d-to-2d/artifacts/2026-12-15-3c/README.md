# 3D 追 2D · 3C 课程与方向偏置排查

2026 年 12 月 15 日。三组试验均从 [3B 第 256 轮](../2026-12-15/stage3B-256/final.zip) 开始。此前 100 局评估的 [3C 第 8 轮](../2026-12-15/stage3C-512/best.zip) 仍保留在原目录。训练入口沿用原版奖励。冻结 CNN 的实验尚未启动。

[逐轮模型清单](models.json) · [9 组评估汇总](scores.csv) · [交叉飞行记录](diagnosis/flight-report.json) · [文件校验清单](SHA256SUMS)

## 结果

每个检查点均回到原版 3C 环境评估，直角弯半径 1.5 m，S 弯每半段 70°–90°。每局 100 秒，使用确定性动作。有效跟踪率按无遮挡帧汇总，要求目标在视场内、水平距离与目标距离相差不超过 0.70 m。单局通过要求全程结束、无安全失败、有效跟踪率至少 99%、无遮挡可见率至少 96%。

| 试验与最终模型 | 更新轮数 | 第 8 / 16 / 30 轮通过局数，每次 8 局 | 另 16 局通过 | 有效跟踪率 | 水平越界 | 出洞重捕获 |
|---|---:|---|---:|---:|---:|---:|
| [视场外引导](fov/final.zip) | 8 | 未测 | 12/16 | 92.60% | 4 | 43/48 |
| [直角弯半径递减](radius/final.zip) | 30 | 6 / 6 / 6 | 12/16 | 92.93% | 3 | 42/48 |
| [直角弯与 S 弯联合课程](joint/final.zip) | 30 | 6 / 4 / 1 | 4/16 | 78.78% | 9 | 22/37 |

- 8 局筛选采用 47000–47007，16 局对照采用 48000–48015。这些场景在先前实验中使用过。不要与早前 100 局评估直接合并。
- 出洞重捕获以实际到达的出口为分母，要求出洞后 2 秒内在洞外连续 5 帧有效。每组 16 局共计划 52 次过洞。提前越界会减少实际到达次数。
- [视场外引导试验](fov/paired.json)使用连续的瞄准误差反馈，已撤回。保留 [历史补丁](fov/changes.patch) 便于追溯。当前奖励仅对视场外目标给出固定 −0.15 基础分，另扣平滑惩罚，失败终止为 −5。视场内受遮挡时仍按真值投影计分。
- [半径课程](radius/pilot-report.json)随每个环境的累计步数切换。到 0、2000、4000 步后第一次重置时分别采用 3.0、2.25、1.5 m。直角弯实际穿越 3、6、4 次。
- [联合课程](joint/comparison.json)沿用半径计划，每局路线必须包含 90° 和 S 弯。S 弯每半段分别取 40°–55°、55°–70°、70°–90°。实际完成直角弯 10、10、14 次，S 弯 16、11、12 次。实体障碍、直隧道和随机顺序保留。最终模型的 16 局对照中，较半径课程多失败 8 局。

## 视觉特征诊断

取联合课程第 8、30 轮。先对 8 条路线的同一组 2,542 帧 RGB 序列做离线回放，再在 Gazebo 中交换共享 CNN 与后续网络。右转画面上的平均偏航指令在第 15 轮首次由右转变为左转。第 8、30 轮分别为右转 3.59°/s 和左转 4.83°/s。正方向为向左。

| CNN | LSTM 与动作层 | 右转出口 | 左转出口 |
|---|---|---:|---:|
| 第 8 轮 | 第 8 轮 | 4/4 | 3/4 |
| 第 30 轮 | 第 30 轮 | 0/4 | 3/4 |
| 第 8 轮 | 第 30 轮 | 4/4 | 3/4 |
| 第 30 轮 | 第 8 轮 | 0/4 | 2/4 |

只替换 CNN 即恢复了这 4 条右转路线的重捕获。另一次诊断用相反方向的 4 条参考轨迹估计特征平均偏移，在推理时扣减后左右各 4/4。该操作借用了路线分组，仅用于定位。在这组场景上，每局只检查第一条隧道及出洞后 2 秒。不能将其报告为整局成功率或冻结 CNN 训练成绩。

- [逐轮输出](diagnosis/probe2.txt)、[网络分层分析](diagnosis/layer.txt)、[特征平移检验](diagnosis/mean.txt)、[首次出画动作](joint/first-miss.json)和 [交叉飞行](diagnosis/flight-report.json) 均保留。
- diagnosis 里的 cam*.npz 为无损压缩的 RGB 序列和轨迹数组。actions.npz 包括原图和镜像的策略输出。cross*.json 是模块交换结果，center*.json 是特征平移干预结果。权重交换仅在内存中完成。

## 使用与核验

三个子目录各自保存 config.json、parent.json、progress.jsonl、训练日志、逐轮模型和 final.zip。末轮与 final.zip 字节一致时只存一份。模型清单的 steps 为累计步数。评估目录内的 index.json 指向相对路径的模型和分批轨迹，summary.json 保留原始服务器路径与逐局结果。

在本目录运行 `sha256sum -c SHA256SUMS` 可核验归档。使用项目的仿真虚拟环境，在 projects/3d-to-2d 下执行以下命令可重现两种课程。每次应指定尚未创建的输出目录。

```sh
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
BASE=artifacts/2026-12-15/stage3B-256/final.zip
python run_course.py train --stage 3C-rgb --model "$BASE" --output /root/autodl-tmp/results/reproduce-3c-radius --updates 30 --seed 17 --radius-curriculum
python run_course.py train --stage 3C-rgb --model "$BASE" --output /root/autodl-tmp/results/reproduce-3c-joint --updates 30 --seed 17 --joint-curriculum
```

两个开关互斥，默认均关闭。评估时省略课程开关。各 scripts 目录收录当时的辅助脚本，依赖旧工作目录、环境变量和原始路径。每组 changes.patch 都以 cf74b90 为基准，不能叠加应用。
