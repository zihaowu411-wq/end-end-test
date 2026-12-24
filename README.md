# end-end-test · 实验归档

按 **仿真环境 → 算法 → 实验版本/阶段** 整理公开历史研究档案。

| 环境 | 内容 | 入口 |
| --- | --- | --- |
| 普通 Gazebo | 自研 PPO、论文版 D-VAT、官方 D-VAT、GC-VAT；早期二维、3D追3D、3D追2D、B/C1/C2 与配对指标 | [Gazebo-Standard](Gazebo-Standard/) |
| Gazebo CitySim | 普通12秒、官方配置15秒、V2–V6路线环境、PPO及官方D-VAT、零样本和配对评估 | [Gazebo-CitySim](Gazebo-CitySim/) · [V6 单障碍](Gazebo-CitySim/environment/V6-40s/) |
| UE5 CityEnviron | Project AirSim环境、独立自研PPO B阶段试训 | [UE5-CityEnviron](UE5-CityEnviron/) |

每个实验 README 说明来源、训练状态、已公开结果及实际文件。模型、评估和视频以原始文件为准；未发布或未完成的实验不虚构结果。

- [完整实验索引](docs/EXPERIMENT_INDEX.md)
- [全部原文件路径、Git对象ID与新路径映射](docs/MIGRATION_INDEX.csv)
- [整理说明和旧分支来源](docs/MIGRATION_INDEX.md)

原实验分支、Git LFS 指针及历史提交全部保留，本次仅整理归档，不修改任何仿真训练逻辑。原相对路径、校验清单和复现命令请在对应历史提交使用。项目为非接触学术仿真记录，不代表实际飞行验证。
