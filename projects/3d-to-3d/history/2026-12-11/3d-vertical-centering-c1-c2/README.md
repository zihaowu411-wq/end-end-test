# 三维 RGB C1 与 C2 上下居中模型

C1 使用单柱随机绕行。C2 在 42 × 84 m 场地里随机混合穿行和八字路线，每条路线经过四根柱子。两阶段均使用 256 × 144 RGB 图像、20 Hz 控制和 Recurrent PPO。跟踪奖励由 80% 有效跟踪和 20% 平滑跟踪组成。有效跟踪要求目标可见且三维距离在 1.5–2.5 m，平滑跟踪分按距离、左右居中、上下居中分配为 40% / 30% / 30%。横向净空增益为 1.0。

## C1

从[原 C1 第 768 轮模型](../../2026-11-27/3d-c1-c2/c1-768/final.zip)恢复策略和 Adam 状态，加训 8 轮、16,384 步。训练于 2026 年 12 月 10 日完成。

| 文件 | 内容 |
| --- | --- |
| [C1 模型](c1/final.zip) | 新奖励的 +8 检查点，包含 Adam 状态 |
| [训练配置](c1/train-config.json) · [训练汇总](c1/training-summary.json) · [训练日志](c1/train.log.gz) | 实际使用的配置和运行记录 |
| [原模型配对对照](c1/paired-evaluation.json) · [100 局独立评估](c1/heldout-evaluation.json) | 两批各 100 局，新模型均 100/100 通过 |
| [三组独立评估](c1/three-evaluations.json) · [额外三个场景](c1/three-seeds-evaluation.json) | 三组各 100 局，合计 300/300 通过，另有 3/3 通过的逐局记录 |

## C2

以上述 C1 模型为起点，连续进行 512 轮、1,048,576 步 C2 训练。使用 8 个环境、每轮每环境 256 步、学习率 0.0001、批大小 64、每轮最多 5 个 epoch，训练种子 17。训练于 2026 年 12 月 11 日完成。

| 模型 | 记录 |
| --- | --- |
| [第 140 轮](c2/round-140.zip) | 滚动 20 局平均训练回报最高的候选 |
| [第 173 轮](c2/round-173.zip) | 滚动 20 局训练有效跟踪率达到 99.9% 的候选 |
| [第 512 轮最终模型](c2/final.zip) | 100 局确定性评估取得 77% 成功率、87.07% 整局有效跟踪率、23 次碰撞和零高度越界 |

第 173 轮后来在相同 100 局评估中取得 99/100，结题保留该模型。[后续评估、续训及视频](../../../closeout/)汇总了完整对照。C2 评估成功要求安全完成整条路线、经过四个检查点且整局有效跟踪率至少 95%。

[训练配置](c2/train-config.json) · [训练汇总](c2/training-summary.json) · [完整训练日志](c2/train.log.gz) · [训练时间线](c2/training-timeline.log) · [候选模型来源](c2/training-candidates.json) · [第 512 轮逐局评估](c2/evaluation-512.json) · [原始逐步轨迹](c2/evaluation-traces.tar.gz)

## 代码和复现

仓库训练代码对应 C2 实际运行版本。[C1 代码补丁](c1/source.patch)和[C2 代码补丁](c2/source.patch)均以提交 **cd0e404** 为基础。归档 JSON 保留了原运行路径。以下从仓库根目录运行，将输出目录设为一个尚未创建的路径。

~~~bash
repo="$PWD"
cd gazebo-occlusion-one-pillar/visual-tracking
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
py=/opt/gazebo-visual-tracking/venv/bin/python
"$py" -u train.py --stage C2 --vehicle quad --ideal-velocity --free-flight-3d \
  --observation rgb --tracking-reward safe-effective-tracking --target-gap-m 2 \
  --target-visual-scale 1 --camera-resolution 256 144 --transverse-clearance-shaping \
  --c2-route mixed --rtf 30 --device cuda --seed 17 --environments 8 \
  --rollout-steps 256 --learning-rate 0.0001 --steps 1048576 \
  --resume "$repo/projects/3d-to-3d/history/2026-12-11/3d-vertical-centering-c1-c2/c1/final.zip" \
  --output /tmp/c2-vertical-centering-512
~~~

归档文件的校验值见 [SHA256SUMS](SHA256SUMS)。
