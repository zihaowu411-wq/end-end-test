> **新实验默认视觉规格：224 × 224 RGB、水平/垂直 90° FoV。** 使用 [统一视觉接口](CitySim-V6/VISUAL_INTERFACE.md)。此页其余内容为旧 256 × 144、70°实验的原始历史归档；旧代码及模型保持不变，算法自行定义控制接口。

# CitySim V6 · 40 秒单障碍三维跟踪

V6 在 CitySim 街区中安排两类绕行任务。目标机绕过路灯，或贴近建筑外墙转过楼角。每局指定一处主要障碍物，碰到场景中的其他实体也会终止任务。追捕机只接收前视 RGB，使用原始 C1 奖励。

**本次归档为环境验收。** 使用第 640 轮冻结策略进行回放，没有更新模型参数。测试集只做了离线几何校验，尚未运行策略。

## 路线与输入

| 划分 | 路灯 | 建筑外角 | 合计 |
| --- | ---: | ---: | ---: |
| 训练 | 2,048 | 2,048 | 4,096 |
| 验证 | 64 | 64 | 128 |
| 测试 | 50 | 50 | 100 |

每局 40 秒，20 Hz，801 个位姿对应 800 步动作。图像为 256 × 144，水平视场角 70°。路灯组包含左右绕行及左右掉头，建筑组包含左右转弯。三个集合使用不同的指定路口和建筑，共用同一张地图。

- [环境与奖励入口](CitySim-V6/v6.py) · [目标运动](CitySim-V6/design.py) · [路线生成](CitySim-V6/generate.py) · [建筑切片](CitySim-V6/facades.py)
- [路线文件](CitySim-V6/routes/) · [数据清单与校验值](CitySim-V6/routes/manifest.json) · [全量几何检查](CitySim-V6/logs/check)
- [回放与接口说明](CitySim-V6/README.md) · [逐局数据](CitySim-V6/videos/paired.csv) · [原始位姿、动作与奖励](CitySim-V6/runs/)

## 固定验证样本

验证集 0 至 15 号为路灯，16 至 31 号为建筑。每条路线分别使用冻结策略和已知目标轨迹的参考控制运行一次。参考控制只用于核实任务可行性。

| 对象 | 冻结策略碰撞 | 参考控制安全完成 |
| --- | ---: | ---: |
| 路灯 | 16/16 | 16/16 |
| 建筑外角 | 16/16 | 16/16 |

冻结策略在 14 次接触时仍能看见目标中心。参考控制在全部 32 局中均完成 800 步有效跟踪。建筑的绕行时段包含贴墙接近、绕角和离开，路灯的绕行时段采用第一段圆弧。这批样本用于检查碰撞和可行性，不能据此推断完整验证集的表现或续训效果。

[逐步复核](CitySim-V6/runs/check/check.json)覆盖 64 局共 39,173 步，奖励与原始 C1 对照的最大绝对误差为 0。碰撞表中 `link` 记录接触部位，机身和旋翼同时接触的 9 局归入机身类。保留生成视频的代码、元数据和选帧，MP4 单独存放，CSV 中的文件名用于对应离线视频。

## 在已有 CitySim 镜像上复核

[CitySim-V6/](CitySim-V6/) 保留服务器运行目录的相对结构，可将整个子目录复制到镜像的数据盘。需要镜像中已有的 Gazebo、城市资产、Python 环境及 `/opt/citysim-rl/setup.sh`。在该子目录中运行以下命令只会校验和回放。

```bash
source /opt/citysim-rl/setup.sh
export runroot="$PWD"
sha256sum --quiet -c SHA256SUMS
"$py" verify.py
"$py" audit_c1.py
out=$(mktemp -d /root/autodl-tmp/v6-check-XXXXXXXX)
"$py" replay.py val "$out/frozen" 0 1 2 3 16 17 18 27
"$py" replay.py val "$out/safe" 0 1 2 3 16 17 18 27 --witness
```

以下仓库文件与验收使用的版本已按 SHA-256 核对。

- [PPO 第 640 轮权重](../../PPO-Ours/B-V5-40s-round640/models/results/round-0640.zip)
- [V5 城市几何](../V5-40s/archive/tools/city.npz)
- [跟踪与安全因子](../original-12s/code/citysim-source/gazebo-occlusion-one-pillar/visual-tracking/tracking_env.py) · [三维运动与横向净空塑形](../original-12s/code/citysim-source/gazebo-occlusion-one-pillar/visual-tracking/quad_tracking_env.py)
