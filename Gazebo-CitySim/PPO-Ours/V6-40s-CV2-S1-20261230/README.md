# 自研 PPO C-V2 第一步 · CitySim V6

2026-12-30 开始训练，2026-12-31 完成验证。计划从零训练 1,024 轮，实际完成 **574 轮，共 1,175,552 步**，随后按要求停止。每 16 轮保存一次，共 35 份检查点。第 560 轮为最后保存的模型。第 32 轮在五个候选中入选，另 100 局验证成功 **0/100**。

## 实验与代码

- [训练配置](runs/CV2-S1-V6-scratch-s17-1024/config.json)使用随机初始化、种子 17、8 个并行环境、每轮 2,048 步，学习率为 0.0001。运行名中的 1024 表示计划轮数。
- [视觉策略](policy_s1.py)接收 224×224 前视 RGB 和循环状态，水平视场角为 90°。[学习流程](learning_s1.py)使用 [辅助损失](auxiliary_s1.py)及[训练标签](geometry_s1.py)。评估时关闭监督标签，采用确定性动作。
- [V6 环境](city_c.py)保留 V5 的水平和垂直居中奖励、距离要求及终止惩罚 −5。未增加净距或绕行引导奖励。
- [逐轮记录](runs/CV2-S1-V6-scratch-s17-1024/iterations.jsonl) · [逐局记录](runs/CV2-S1-V6-scratch-s17-1024/episodes.jsonl) · [训练日志](logs/CV2-S1-V6-scratch-s17-1024.log) · [开发检查](checks/) · [测试代码](tests/)

## 筛选和验证

从 35 个检查点中按最近至多 32 轮的训练记录选出 3 个候选，再补入两个场景中较低 ETR 表现最好的剩余模型和最后保存的模型。见[候选清单](runs/CV2-S1-V6-scratch-s17-1024/eval-stopped-0574/candidates.json)、[筛选脚本](runs/CV2-S1-V6-scratch-s17-1024/eval-stopped-0574/pick_eval.py)和[筛选结果](runs/CV2-S1-V6-scratch-s17-1024/eval-stopped-0574/selection.json)。

同一组 28 条路线用于逐个筛选，五个模型均成功 0/28。按成功率优先、ETR 次优先的规则选中[第 32 轮](runs/CV2-S1-V6-scratch-s17-1024/models/round-0032.zip)。另 100 条路线与筛选集无重叠。两组均来自 V6 验证路线库，未使用独立测试集。

| 模型 | 筛选 ETR | 完整 40 秒 | 碰撞 | 越界 |
| --- | ---: | ---: | ---: | ---: |
| [32](runs/CV2-S1-V6-scratch-s17-1024/eval-stopped-0574/screen-0032/report.json) | 26.95% | 20 | 8 | 0 |
| [16](runs/CV2-S1-V6-scratch-s17-1024/eval-stopped-0574/screen-0016/report.json) | 25.24% | 14 | 14 | 0 |
| [128](runs/CV2-S1-V6-scratch-s17-1024/eval-stopped-0574/screen-0128/report.json) | 21.02% | 8 | 19 | 1 |
| [48](runs/CV2-S1-V6-scratch-s17-1024/eval-stopped-0574/screen-0048/report.json) | 13.52% | 0 | 0 | 28 |
| [560](runs/CV2-S1-V6-scratch-s17-1024/eval-stopped-0574/screen-0560/report.json) | 8.30% | 21 | 6 | 1 |

第 32 轮的[逐局验证结果](runs/CV2-S1-V6-scratch-s17-1024/eval-stopped-0574/val-0032/report.json)与[汇总](runs/CV2-S1-V6-scratch-s17-1024/eval-stopped-0574/complete.json)如下。

| 场景 | 成功 | 完整 40 秒 | 碰撞 | 越界 | ETR |
| --- | ---: | ---: | ---: | ---: | ---: |
| 路灯 | 0/50 | 33 | 17 | 0 | 16.04% |
| 建筑 | 0/50 | 47 | 3 | 0 | 30.84% |
| 合计 | 0/100 | 80 | 20 | 0 | 23.44% |

每局上限为 800 步，控制频率为 20 Hz。ETR 和目标可见率都以 800 步为分母。成功要求完整运行且有效跟踪至少 760 步。100 局平均目标可见率为 42.44%，平均运行 36.56 秒，距离 MAE 为 4.403 米，高度 MAE 为 0.622 米。

## 恢复与复核

[模型目录](runs/CV2-S1-V6-scratch-s17-1024/models/)中每个 ZIP 都有同名 JSON，记录轮次、步数和 SHA-256。先在安装 Git LFS 的仓库中拉取该目录的权重，再从本实验目录核对文件。11 个原先采用相对链接的纹理文件按原始内容保存。未归档运行进程的 PID 文件。日志和筛选记录保留了原始服务器路径。

训练使用 Linux、Gazebo Sim 8.15.0、Python 3.10.12 和 RTX 3090。依赖版本见训练配置。[setup.sh](setup.sh)引用原 CitySim 镜像中的 Python 环境和 /opt/citysim-rl/lib，迁移时需要对应的 Gazebo 和 Python 依赖。以下命令从本实验目录执行，复评输出目录需尚未创建。

```bash
git lfs pull --include="Gazebo-CitySim/PPO-Ours/V6-40s-CV2-S1-20261230/runs/CV2-S1-V6-scratch-s17-1024/models/*.zip"
sha256sum --quiet -c SHA256SUMS
source ./setup.sh
"$py" evaluate_s1.py runs/CV2-S1-V6-scratch-s17-1024/models/round-0032.zip val ./recheck-0032 --envs 8
```
