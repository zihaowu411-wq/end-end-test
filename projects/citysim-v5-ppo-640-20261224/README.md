# CitySim V5 · 单无人机三维视觉跟踪 · B 阶段

第 512 轮迁移至第 640 轮。最终模型在 V5 验证集成功 **127/128（99.22%）**。这次没有使用独立测试集选模或报告测试成绩。

## 模型与记录

- [第 640 轮模型](results/transfer/final.zip) 与 [第 640 轮检查点](results/round-0640.zip) 字节相同。SHA-256 为 `635df25dac398e885118223a27446487fdbfa007aced61c38554510fe57f5ff0`。
- [第 512 轮初始模型](initial/round-0512.zip) 来自旧版 12 秒 CitySim B。[迁移核验](results/transfer/initialization.json) 确认 41 个张量一致，保留 CNN、LSTM、Actor 和 Critic，清空 Adam 状态。
- [训练配置](results/transfer/config.json) · [迭代日志](results/transfer/iterations.jsonl) · [TensorBoard](results/transfer/tensorboard) · [每 16 轮保存的检查点](results)。
- [逐局结果 CSV](results/V5-0640-val.csv) · [分组及逐局报告](results/val-0640/report.json) · [实际验证计划](results/evaluation-plan.json)。计划变更后只对第 640 轮做完整验证。第 512 轮仅完成 12 局，不用于完整基线比较。未比较中间检查点的优劣。

## 环境与算法

[V5 固定路线和生成代码](../citysim-v5-40s-20261224/) 来自提交 `f722f7fc8cbb09fa76d389dc9ac54f6e32cae480`。[基础 Gazebo 环境和奖励实现](../gazebo-b-citysim-20261222/) 来自 `9f12897c9738ede58be033af696e4f4968e01383`。两个项目均在本分支。训练和验证分别有 4096、128 条路线，覆盖 48 种运动组合。100 条冻结测试路线沿用 V4。每局 40 秒，20 Hz，801 个位姿对应 800 步。

[PPO 环境适配](v5ppo.py) 沿用 256×144 单帧 RGB、水平视场角 70°，策略不接收目标真值。RecurrentPPO 输出前进、侧移、偏航角速度和垂直速度。[续训入口](train40.py) 使用 8 个并行环境，每环境每轮 256 步，128 轮新增 262144 步，总计 1310720 步。学习率 0.0001，种子 17。

Ubuntu 22.04.1、Gazebo Sim 8.15.0、Python 3.10.12、RTX 3090。[运行时版本](logs/runtime640.txt) · [环境和路线校验](results/banks.json)。

## 验证与复核

[确定性验证](validate40.py) 使用[逐帧评分](score40.py)。安全完成并至少有 760 帧目标可见且三维间距处于 1.5 至 2.5 米内才成功。全部 128 局安全完成，零碰撞、零越界。有效跟踪率 99.88%，可见率 100%。高度变化路线成功 96/97，等高路线 31/31。唯一失败的 005 号路线有效 755 帧。

下载后在本目录执行 `sha256sum -c SHA256SUMS`。可用 Python 3 和 NumPy 执行 `python audit640.py` 复核已保存的数据并重新打包。原始训练脚本保留了服务器路径和主机检查。重新仿真需要独立输出目录、原有 Gazebo 依赖、第三方 CitySim 地图资源和配套依赖包，详见 [prepare.sh](prepare.sh) 与 [env.sh](env.sh)。外部资源包未重新发布。运行前需按新主机调整路径并准备初始验证记录。视频及其录制素材不在本次提交中。
