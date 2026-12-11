# 3D 追 3D 结题材料

## 模型与证据

| 文件 | 内容 |
| --- | --- |
| [第 173 轮 C2 模型](../history/2026-12-11/3d-vertical-centering-c1-c2/c2/round-173.zip) · [原训练配置](../history/2026-12-11/3d-vertical-centering-c1-c2/c2/train-config.json) | 结题采用的模型及其 512 轮训练来源 |
| [第 173 轮 100 局评估](evaluations/c2-round-173-evaluation.json) | 99/100 成功，99.61% 有效跟踪，1 次碰撞 |
| [第 512 轮 100 局评估](../history/2026-12-11/3d-vertical-centering-c1-c2/c2/evaluation-512.json) | 77/100 成功，87.07% 有效跟踪，23 次碰撞 |
| [退化诊断](evaluations/c2-degradation-diagnostic.json) · [动作替换结果](evaluations/c2-degradation-isolated-causes.json) | 同种子定位绕柱净空缩小并分离前向、侧移、偏航的影响 |
| [学习率续训与复核](evaluations/c2-round173-continuation-lr-comparison.json) · [新增高度越界轨迹](evaluations/confirmation-altitude-33012.json) | 两组各 32 轮，每 8 轮评估。候选复核 31/32，基准 32/32 |
| [续训模型](models/) · [续训配置](configs/) · [逐步轨迹](evaluations/traces/) | 8 个检查点及原始评估材料 |

评估成功要求安全完成全程、经过四个检查点且整局有效跟踪率至少 95%。C2 配置的名义跟踪距离是 2 m，合格距离为 1.5–2.5 m。

## 视频

- [穿行路线，种子 28451，斜侧视，四倍速 24 秒](videos/c2-round-173-seed-28451-oblique-4x.mp4)
- [八字路线，种子 28400，斜侧视，四倍速约 37.5 秒](videos/c2-round-173-figure-eight-seed-28400-oblique-4x.mp4)
- [穿行路线，原速正侧视](videos/c2-round-173-seed-28451-side-view.mp4)
- [穿行路线，原速俯视](videos/c2-round-173-seed-28451.mp4)

原始 JSON 记录中的绝对路径保留当时的计算环境。归档内可用模型路径见 [模型索引](models/README.md)，可移植评估入口见 [复现说明](../reproduce/)。
