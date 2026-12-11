# 3D 追 2D 训练归档

无人机定高 3.20 m，以斜向下的机载 RGB 跟踪红色地面差速车。阶段 1 无障碍物。阶段 2 每局随机布置 7 个实心障碍物和 3 个分散隧道，红车穿过其中 0、1 或 2 个，其余从侧面绕行。

| 阶段 | 模型 | 同阶段评估完整跑完 | 整局有效跟踪率 | 碰撞 | 越界 |
|---|---|---:|---:|---:|---:|
| 阶段 1 | [第 512 轮最终模型](stage-1/final.zip) | 100/100 | 99.93% | 0 | 0 |
| 阶段 2 | [第 512 轮最终模型](stage-2/final.zip) | 94/100 | 62.27% | 0 | 6 |
| 阶段 2 | [第 208 轮最优检查点](stage-2/best.zip) | 100/100 | 93.53% | 0 | 0 |

每阶段使用 RecurrentPPO、RTX 3090、8 个环境、每环境每轮 256 步、512 轮和学习率 1e-4，每阶段新增 1,048,576 步。阶段 2 从阶段 1 最终模型续训。中间检查点在对应轮的采样结束时、该轮梯度更新前保存。有效跟踪要求目标可见且相机地面投影跟踪误差不超过 0.70 m。

- 阶段 1 [训练配置](stage-1/train-config.json)、[训练摘要](stage-1/training-summary.json)、[100 局评估](stage-1/evaluation-100.json)、[俯视回放](stage-1/stage1-rgb-seed34119.mp4)
- 阶段 2 [训练配置](stage-2/train-config.json)、[训练摘要](stage-2/training-summary.json)、[最终模型 100 局评估](stage-2/evaluation-final-100.json)、[最优模型筛选及比较](stage-2/best-model-selection.json)、[最优模型逐局指标](stage-2/episodes-best-100.json)
- 阶段 2 [最终模型俯视回放](stage-2/stage2-final-seed34259.mp4)、[最优模型俯视回放](stage-2/stage2-best-r208-seed34201.mp4)
- [运行版本与主要参数](provenance.json)、[文件 SHA-256](SHA256SUMS)
