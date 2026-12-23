# GC-VAT 在 Gazebo 3D 追 3D 上的复现

本项目把 [GC-VAT 论文](https://proceedings.neurips.cc/paper_files/paper/2025/file/d8e80772c27beff4ae1676fb147bbf26-Paper-Conference.pdf) 的视觉跟踪方法迁移到本仓库的 [3D 追 3D](../3d-to-3d/) 环境。训练从零开始，使用固定的 B → C1 → C2 课程。下表只反映这次 Gazebo 实验，不能直接与论文在 Webots / SUMO 上的结果对比。

**正式评估使用 [C2 第 200 轮 Actor](models/c2/round-200-actor.pt)**。这是 6 个候选模型中由独立验证集选中的模型。[C2 第 512 轮 Actor](models/c2/round-512-actor.pt) 是训练结束时的权重。

## C2 同场景评估

| 指标 | GC-VAT 第 200 轮 | 原 PPO 第 173 轮 |
| --- | ---: | ---: |
| 评估局数 | 100 | 100 |
| 成功率 | 0.00% | 99.00% |
| 平均有效跟踪率 | 0.51% | 99.61% |
| 平均目标可见率 | 58.71% | 99.61% |
| 安全运行至时限 | 100 | 99 |
| 通过全部 4 个检查点 | 0 | 99 |
| 碰撞 | 0 | 1 |
| 高度越界 | 0 | 0 |
| 水平越界 | 0 | 0 |

[汇总数据](benchmark/metrics.json) · [原 PPO 评估记录](../3d-to-3d/closeout/evaluations/c2-round-173-evaluation.json) · [计分实现](gcvat/metrics.py)

使用种子 28400–28499，含 46 局穿行路线和 54 局八字路线。每局按计划帧数计算有效率和可见率，再对 100 局取算术平均。有效帧要求目标可见、距离在 1.5–2.5 m 内且无碰撞或越界。成功还需安全运行到时限、依次通过 4 个检查点、整局有效率达到 95%。本次 GC-VAT 全部运行到时限，但没有一局通过全部检查点。

## 读取模型

从仓库根目录进入 `projects/gc-vat-3d-to-3d`。仅加载策略需要 Python、PyTorch 和 NumPy。完整性检查还会检查相邻项目的两份冻结输入。

```bash
sha256sum --quiet -c SHA256SUMS
python - <<'PY'
import torch
from gcvat.policy import load_actor

actor = load_actor("models/c2/round-200-actor.pt")
frame = torch.zeros(3, 84, 84)
hidden = torch.zeros(1, 256)
action, hidden = actor.choose(frame, hidden)
assert 0 <= action < 9
print(action, hidden.shape)
PY
```

真实推理时用 [observation](gcvat/environment.py) 处理相机 RGB 帧，每局初始化零隐状态，局内逐步传递。上例使用零图像检查加载和张量形状。

| 权重 | 内容和用途 |
| --- | --- |
| [C2 候选策略](models/c2/) | 第 100、200、300、400、500、512 轮的 Actor 参数，可直接用 `load_actor` 读取 |
| [B 第 512 轮](models/stages/B-512.pth) · [C1 第 776 轮](models/stages/C1-776.pth) · [C2 第 512 轮](models/stages/C2-512.pth) | 每阶段结束时的 Actor 和 Critic 参数字典。完整的优化器状态和训练恢复点保留在实验服务器上 |

所选 Actor 的 SHA-256 为 `873338f07d6afd30d7c7ab70ad3cc4ec9681a2d338804f18bac92ca19f2189ee`。所有发布权重和源码的校验值见 [SHA256SUMS](SHA256SUMS)。

## 训练设置

| 阶段 | 场景 | 更新轮数 | 环境步数 |
| --- | --- | ---: | ---: |
| B | 无障碍，目标转向并上下运动 | 512 | 1,048,576 |
| C1 | 随机单柱，平滑路线，22 秒 | 768 + 8 | 1,589,248 |
| C2 | 16 根柱，4 次障碍交会，两类路线混合 | 512 | 1,048,576 |
| 合计 | | 1,800 | 3,686,400 |

- [训练入口](train.py) 使用种子 17，每轮 8 个独立 Gazebo 环境各采样 256 步，合计 2,048 步，PPO 更新 5 个 epoch。B → C1 和 C1 → C2 仅继承 Actor、Critic 权重，重新初始化 Adam 和 GRU 状态。C1 第 768 轮额外保存恢复点，随后连续训练 8 轮。
- [算法主体](gcvat/official.py) 取自 [DAT Benchmark 的 RVAT.py](https://github.com/SHWplus/DAT_Benchmark/blob/40988112cf28c46e001b978c454b9ce4f08a8766/Alg_Base/DAT_Benchmark/models/R_VAT/RVAT.py)，保留原始网络和 PPO 更新实现，授权见 [LICENSE.DAT](LICENSE.DAT)。使用 84 × 84 视觉输入，保留作者的数组重排顺序。动作包含前进、倒飞、左右平移、双向偏航、停止、上升和下降。
- [奖励函数](gcvat/protocol.py) 在目标深度平面上计算水平和垂直偏心，以较大者归一化，使用裁剪比例 0.70 和三次方 tanh 居中奖励。距离、检查点和有效跟踪率用于评价，不作为附加奖励。阶段按预算切换，未启用自动阈值转段。
- [选模与评估](bcc-control/assessment.py) 对每个候选策略使用 81000–81007 共 8 个独立验证种子，依次比较成功局数、有效跟踪率、安全运行至时限局数和可见率，仍相同则选较早轮次。锁定模型后才运行正式评估。

## 在新服务器复现

原运行环境为 Ubuntu 22.04、Python 3.10.12、Gazebo Harmonic（Sim 8.15、Transport 13.6、Msgs 10.4）、RTX 3090、PyTorch 2.2.0+cu121。需要 NVIDIA 驱动、`nvidia-smi`、cgroup v2 和系统 Gazebo Python 绑定 `python3-gz-transport13`、`python3-gz-msgs10`。训练使用 UDP 17620–17635，评估使用 17680–17681。请在端口空闲的独立环境中运行。

以下命令在项目目录执行。准备脚本只复制训练、评估代码及 [仿真源码快照](../3d-to-3d/source/gazebo-tracking-92cf323.zip) 和原 PPO 评估记录。请指定一个尚不存在的目录。训练无需下载已发布权重。

```bash
set -e
RUN="$HOME/gc-vat-bcc8"
bash bcc-control/prepare.sh "$RUN"
/usr/bin/python3 -m venv "$RUN/venv"
PY="$RUN/venv/bin/python"
"$PY" -m pip install -r requirements.txt
SITE=$("$PY" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
ln -s /usr/lib/python3/dist-packages/gz "$SITE/gz"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
"$PY" -c 'import torch, gz.transport13, gz.msgs10.image_pb2; assert torch.cuda.is_available()'
bash "$RUN/bcc-control/launch.sh" check bcc8-check
bash "$RUN/bcc-control/launch.sh" train bcc8 --previous "$RUN/bcc8-check"
```

首条启动命令执行离线测试和每阶段一轮的 8 路短测，短测种子为 90901。第二条从零训练，完成后自动选模并评估。只运行离线测试可在项目目录执行 `python -B -m unittest discover -s tests -v`。

用 `bash "$RUN/bcc-control/status.sh"` 查看进度。运行结束后检查 `$RUN/bcc8.exit` 为 0、`$RUN/bcc8/complete.json` 记录 100 局。汇总数值位于 `$RUN/bcc8/aggregate/metrics.json`，锁定策略位于 `$RUN/bcc8/selection/locked-actor.pt`。实验参数见 [plan.json](bcc-control/plan.json)。
