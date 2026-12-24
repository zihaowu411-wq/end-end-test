# CitySim V5 · 自研 RecurrentPPO 方案 D

本次从随机初始化训练到第 512 轮。任务是单架追捕无人机仅凭前视 RGB 图像，跟踪在三维空间中运动的空中目标。模型在 V5 的 100 条固定验证轨迹上成功 6 局，未达到 B 阶段 95% 的晋级要求。尚未使用独立测试集评估。

[完整模型](models/round-0512.zip) · [训练入口](code/train40.py) · [结构改动](code/provenance/architecture.diff) · [实际配置](configs/config.json) · [验证报告](evaluation/V5-D512-report.md) · [逐局结果](evaluation/report-100.json)

## 网络和训练

| 项目 | 本次设置 |
| --- | --- |
| 场景 | [Gazebo CitySim V5](../../environment/V5-40s/scenes/scenes/)，4,096 条训练轨迹，40 秒，每秒 20 步 |
| 相机 | 前视 RGB，224 × 224，水平和垂直视场角均为 90° |
| 共享视觉编码器 | FollowingCNN，8 × 8 自适应池化，展平为 2,048 维，线性投影到 256 维 |
| 策略和价值分支 | 各有一个单层 LSTM，输入和隐藏状态均为 256 维。各接 64 维隐藏层，分别输出 4 维动作均值和 1 个状态价值 |
| 参数量 | 1,622,081 |
| PPO | 8 个并行环境，每个环境每轮 256 步，批量 64，最多 5 个 epoch，学习率 0.0001，种子 17 |
| 训练规模 | 512 轮，共 1,048,576 步。训练脚本从启动到退出用时 2 小时 36 分 50 秒 |

相对上一版 224 × 224 的 V5 网络，方案 D 将 CNN 输出和两个 LSTM 的隐藏维度由 96 改为 256。训练入口显式传入这两个值。[基础配置](code/gazebo/train-ppo/config.json)保留历史默认值，运行时以 [train40.py](code/train40.py) 生成并核对的配置为准。沿用 V5 B 阶段奖励，目标间距 2 米，未新增 C1 绕行奖励。

## 验证口径

从 V5 的 128 条验证轨迹中固定取编号 000 至 099。采用确定性动作，每局重置 LSTM 状态。目标可见、机间距离在 1.5 至 2.5 米范围内且未失败的帧计为有效帧。成功要求安全完成全部 800 步，且有效帧数至少为 760。[计分代码](code/score40.py)使用计划的 800 帧作为每局有效跟踪率和可见率的分母。

| 成功 | 安全完成 | 平均有效跟踪率 | 平均可见率 | 碰撞 | 越界 |
| --- | --- | --- | --- | --- | --- |
| 6/100 | 97/100 | 39.065% | 73.529% | 2/100 | 1/100 |

本次仅验证方案 D 的最终模型。报告中的旧网络数据来自已有记录。[32 个检查点索引](training/checkpoint-index.json)每 16 轮记录一次摘要，只有第 512 轮的权重随仓库提交。该 ZIP 与训练生成的 `final.zip` 逐字节一致，含策略、价值网络及优化器状态。

## 在同一 CitySim 镜像上使用

保留此目录的文件结构。运行命令前进入本目录。需要服务器上的 `/opt/citysim-rl`、Gazebo、场景资产与 V5 数据。原运行环境使用 Python 3.10.12、PyTorch 2.8.0+cu126、Stable-Baselines3 2.7.1、sb3-contrib 2.9.0、Gymnasium 1.2.2 和 NumPy 2.2.6。建议沿用原镜像。

[prepare.py](prepare.py) 在新目录中按[原运行清单](manifests/runtime.sha256)核验并恢复 142 个文件，优先使用本次归档代码，从镜像补齐资产与轨迹。脚本在新副本中更新运行目录、运行编号和相应校验值，保留归档中的原始记录。目标目录必须尚未创建。

### 复评第 512 轮

```bash
sha256sum --check --quiet SHA256SUMS &&
python3 prepare.py --mode eval --output "$HOME/citysim-D512-eval" &&
cd "$HOME/citysim-D512-eval" &&
source ./env.sh &&
"$py" -B -u select100.py 512
```

复评结果写入新目录的 `results/val-0512/report-100.json`。如需自行加载模型，先进入恢复后的评估目录并执行 `source ./env.sh`，再用镜像中的 Python 运行以下代码。

```python
from v5ppo import RecurrentPPO, checked, source

checked(512)
model = RecurrentPPO.load(source(512), device="cpu")
```

### 从零复现实验

此流程创建独立的训练目录，不复制第 512 轮权重。最后一行会启动训练。

```bash
sha256sum --check --quiet SHA256SUMS &&
python3 prepare.py --mode train --output "$HOME/citysim-D512-train" &&
cd "$HOME/citysim-D512-train" &&
source ./env.sh &&
"$py" -B v5ppo.py &&
"$py" -B smoke.py &&
printf '0\n' > logs/smoke.exit &&
bash train.sh
```

[初始化记录](configs/initialization.json)、[逐轮日志](training/iterations.jsonl)、[逐局日志](training/episodes.jsonl)和[模型摘要](models/round-0512.json)可用于核对实验。
