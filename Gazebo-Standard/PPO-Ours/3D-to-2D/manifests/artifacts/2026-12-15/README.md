# 3D 追 2D · RGB 隧道跟踪实验

2026 年 12 月 14 日训练，12 月 15 日完成独立评估。下一步可从 [3C 第 8 轮](stage3C-512/best.zip) 继续实验。该模型由 [3B 第 256 轮](stage3B-256/final.zip) 续训得到。第 512 轮保存在 [final.zip](stage3C-512/final.zip)，与选中的模型分开保存。

## 模型与独立评估

|任务|模型|评估种子|通过局数|有效跟踪率|出洞 2 秒内重捕获|
|---|---|---|---:|---:|---:|
|2B 短直隧道|[第 256 轮](stage2B-256/final.zip)|41000–41099|100/100|100%|156/156|
|3A 长直隧道|[第 256 轮](stage3A-256/final.zip)|42000–42099|100/100|100%|146/146|
|3B 圆弧隧道|[第 256 轮](stage3B-256/final.zip)|44000–44099|100/100|100%|155/155|
|新版 3C 混合隧道|[第 8 轮](stage3C-512/best.zip)|48000–48099|62/100|90.95%|236/281|

[模型清单](models.json) 记录 11 个检查点的训练阶段、轮次、累计步数、相对路径和 SHA-256。每个模型包含策略和 Adam 状态。2B 的起点见 [2A 第 256 轮](../2026-12-14/stage2A-256/final.zip)。[课程设计](../../CURRICULUM.md) 说明场景、奖励与训练参数。每个阶段目录下的 config.json、parent.json、train.command.json 和 progress.jsonl 分别保存配置、起点、原始命令和逐轮训练记录。

## 新版 3C

- 使用 3c_tight_v2，每局 100 秒。训练 512 轮，8 个环境每轮各采样 256 步，共新增 1,048,576 步。
- [筛选记录](stage3C-512/selection.json) 覆盖第 1、8、16、30、38、256、320、512 轮。每个模型先测相同的 8 局，前两名再补同样的 16 局。第 8 轮通过 19/24，第 16 轮通过 15/24。另用 100 个未参与筛选的场景测试第 8 轮。其余 6 个模型在 screened 目录，第 8 轮和第 512 轮分别保留为 best.zip 和 final.zip。
- 成功要求跑满全程、无安全失败、有效跟踪率至少 99%、无遮挡可见率至少 96%。两项帧指标都只排除相机与车身中心连线受阻的帧。有效跟踪还要求目标在视场内且水平距离与 2.888 m 的误差不超过 0.70 m。表中帧率按实际记录的无遮挡帧汇总。重捕获指到达出口后 2 秒内连续 5 帧在洞外有效跟踪。
- 第 8 轮共跑满 74 局，26 局水平越界，碰撞和高度越界均为 0。共计划 304 次穿越，实际到达 281 次出口。38 局失败中有 32 局首次失跟在直角弯附近，6 局在 S 弯附近。
- [逐局指标](stage3C-512/holdout/3C-u008-100-episodes.csv) · [穿越记录](stage3C-512/holdout/3C-u008-passages.csv) · [评估汇总](stage3C-512/holdout/summary.json) · [场景示例](stage3C-512/preview/) · [录像种子及校验值](stage3C-512/video-index.json)。本次未收录视频。

## 复现与核对

在已安装项目仿真环境的机器上，从 projects/3d-to-2d 目录运行。使用当前 Python 虚拟环境，按需替换输出根目录。以下命令会新建输出目录并重新评估 100 局。

~~sh
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python - <<'PY'
from pathlib import Path
from tempfile import mkdtemp
from course_select import run
model = Path("artifacts/2026-12-15/stage3C-512/best.zip").resolve()
job = Path(mkdtemp(prefix="stage3c-"))
print(job)
print(run(job, "3C-rgb", model, job/"holdout", 48000, 100, 8))
PY
~~

每批 holdout 下的 trace*.csv.gz 是按 20 Hz 记录的轨迹，每个分片都有表头。原始 JSON 保留当时服务器绝对路径。迁移后请用 models.json 中对应的相对路径指定模型。analysis 内为留档的现场脚本，依赖原始作业目录。模型复评可直接使用上面的命令。

[旧版 3C 迁移评估](stage3B-on-3C-v1/) 对应 3B 第 256 轮在旧版 60 秒场景的 100 局测试，通过 90 局。旧版和新版场景的几何与时长均不同。复现历史版本时在独立副本中将对应 source-overrides 的文件覆盖到项目目录，再用 source-hashes.json 核对。新版 3C 使用本次提交的项目源码。

在本归档目录执行 sha256sum -c SHA256SUMS 校验全部归档文件。
