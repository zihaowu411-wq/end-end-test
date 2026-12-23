# 3D 追 2D 实验归档 · 2026-12-13

**最新环境为 `2N`。此次只完成了评估，尚未训练 2N 模型。** 2R 和 2N 使用同一个 [2R 第 224 轮模型](stage2r/best.zip)。若从阶段 1 重新训练，起点为 [阶段 1 最终模型](../2026-12-12/stage-1/final.zip)。

| 目录 | 实验与模型 | 记录 |
| --- | --- | --- |
| [stage2-r208](stage2-r208/) | [旧阶段 2 第 208 轮](../2026-12-12/stage-2/best.zip) | 100 局复测 |
| [stage2r](stage2r/) | 2R 训练 256 轮，[选中模型](stage2r/best.zip) 和 [最终模型](stage2r/final.zip) | [9 个节点评分](stage2r/selection.json)、[100 局评估](stage2r/evaluation-100.json) |
| [stage2n](stage2n/) | 2N 同时改变净宽和高度，沿用 2R 模型 | [100 局评估](stage2n/evaluation-100.json)、[首次穿洞分析](stage2n/first-crossing-100.json) |
| [stage3-scenes](stage3-scenes/) | 原阶段 3 的长、短隧道 | 3 组布局与相机预览 |
| [stage3](stage3/) | 原阶段 3 从旧 208 轮续训 512 轮，[检查点 18](stage3/best.zip) 和 [最终模型](stage3/final.zip) | [独立评估](stage3/summary.json) |
| [stage3-freeze](stage3-freeze/) | 从检查点 18 冻结视觉编码器续训 512 轮，[完成 32 次更新后的检查点](stage3-freeze/after-0032.zip) 和 [最终模型](stage3-freeze/final.zip) | [配对测试](stage3-freeze/paired.json)、[诊断表](stage3-freeze/comparison.csv) |

原阶段 3 使用数字编号 3。后续 3A、3B、3C 已有环境生成器，本归档没有这三个阶段的训练权重。原阶段 3 在采样结束、优化前保存检查点，编号 18 对应完成 17 次更新，冻结续训编号 33 对应完成 32 次更新。2R 的编号对应完成的更新次数。

## 2R 与 2N 同路线评估

测试种子为 40000–40099。每组均完成 100 局、156 次穿洞，零碰撞、零越界。2N 前 24 局使用组合试测配置，后 76 局由正式入口运行。随机路线配对和同种子回放均已核对。

| 环境 | 隧道净宽 | 定高 | 有效跟踪率 | 可见率 | 出口重捕获 | 达标局数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2R | 2.44 m | 3.20 m | 53.82% | 56.24% | 8/156 | 0/100 |
| 2N | 2.00 m | 3.80 m | 59.36% | 63.81% | 22/156 | 2/100 |

两率的分母均为相机与车身中心连线无遮挡的帧。有效跟踪还要求目标在视场内、水平跟踪误差不超过 0.70 m 且未失败。单局通过要求完整结束、有效跟踪率至少 99%、可见率至少 96%。出口重捕获要求在出洞后 2 秒内连续 5 帧有效跟踪。原阶段 2 和原阶段 3 的记录沿用各自历史定义。

## 恢复文件

[GitHub Release](https://github.com/zihaowu411-wq/end-end-test/releases/tag/3d-to-2d-2026-12-13) 存放全部 1,280 个逐轮检查点和 5 组原始实验资料。按 [检查点索引](checkpoints.csv) 的 archive 列选择分包，每个模型分包包含 16 个原始 ZIP。member 列是解包路径，sha256 列是该 ZIP 的校验值。实验资料分包以 `-research.tar.xz` 结尾，包含训练日志、原始评估轨迹、场景和诊断资料。历史脚本和配置可能记录原服务器路径，恢复时按 [运行目录映射](provenance.json) 调整。

在本归档目录核对 Git 中的文件及下载的分包，后者只校验已下载项。

```bash
sha256sum -c SHA256SUMS
sha256sum --ignore-missing -c release-sha256.txt
```

在 `projects/3d-to-2d` 目录，用原来的仿真环境执行下列命令即可复测 2N。输出需使用全新目录。将研究资料包解到本归档的 `raw/` 后，还可以按评估 JSON 中的相对路径读取原始逐帧数据。

```bash
python run_course.py evaluate --stage 2N --model artifacts/2026-12-13/stage2r/best.zip --seed 40000 --episodes 100 --output /root/autodl-tmp/results/replay-2n-100
```
