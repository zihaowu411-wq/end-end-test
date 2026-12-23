# 三维无人机视觉追踪与多障碍避让（3D→3D）

**归档日期为 2026 年 12 月 11 日。** 追捕者与目标均在三维空间运动。策略接收前视 RGB，输出机身前向速度、侧向速度、偏航角速度和竖直速度。C1 使用随机单柱绕行，C2 使用 16 根柱子的场景，每条穿行或八字路线经过四根柱子，目标过柱时交替升降。

## 结题模型和验证结果

| 阶段 | 保留模型 | 验证 |
| --- | --- | --- |
| C1 | [加入上下居中的 +8 模型](history/2026-12-11/3d-vertical-centering-c1-c2/c1/final.zip) | 三批不同种子的 100 局独立评估均通过，共 300/300 |
| C2 | [第 173 轮模型](history/2026-12-11/3d-vertical-centering-c1-c2/c2/round-173.zip) | 原 100 局 99/100，99.61% 有效跟踪，1 次碰撞，0 次高度越界。追加 16 局筛选集和 32 局复核集均全通过 |

C2 第 512 轮在原 100 局评估中取得 77/100。此后比较了两种学习率的短续训。筛选最好的候选在独立复核中增加一次高度越界，最终保留第 173 轮模型。[结题结果、模型对照与视频](closeout/)

## 文件索引

| 路径 | 内容 |
| --- | --- |
| [history/](history/) | 无障碍三维跟踪、C1/C2 障碍环境、早期模型及训练配置与评估 |
| [closeout/models/](closeout/models/) | 第 173 轮出发的两组续训各 4 个检查点 |
| [closeout/configs/](closeout/configs/) | 两组续训的原始配置、日志、汇总与保存节点 |
| [closeout/evaluations/](closeout/evaluations/) | 原评估、退化诊断、横移和偏航对照、续训筛选和复核、逐步轨迹与配对 RGB 序列 |
| [closeout/videos/](closeout/videos/) | 第 173 轮的穿行与八字路线，含两段四倍速斜侧视成片 |
| [closeout/recorded-scripts/](closeout/recorded-scripts/) | 实验时使用的续训、评估、轨迹分析和视频脚本 |
| [run-records/](run-records/) | 从 AutoDL 汇总的原始运行配置、训练汇总与服务器文件清单 |
| [local-supplements/](local-supplements/) | 从本地工作区补归档的早期 C1、C2 三维评估与视频 |
| [source/](source/) · [reproduce/](reproduce/) | 冻结的仿真源码、运行依赖、校验工具与 C2 复现入口 |

仓库中的共用仿真目录为 `gazebo-occlusion-one-pillar/`。该结题版本的实际代码来自提交 `92cf3231c3568974eecbc89a3aad7ac9eeae18de`。未来开发从 [3D 追 2D 独立入口](../3d-to-2d/) 进入。

逐轮自动快照、TensorBoard 流和仿真缓存的服务器位置及规模见 [AutoDL 文件清单](run-records/autodl-file-inventory.json)。逐文件归档校验见 [SHA256SUMS](SHA256SUMS)。
