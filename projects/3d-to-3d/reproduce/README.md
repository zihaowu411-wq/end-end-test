# C2 复现

## 环境

原运行使用 Gazebo Harmonic、Gazebo Transport 13、Msgs 10、Python 3.10.12、PyTorch 2.8.0+cu126、Stable-Baselines3 2.9.0、SB3-Contrib 2.9.0、Gymnasium 1.4.0、NumPy 2.2.6、Pillow 9.0.1、TensorBoard 2.20.0 和 FFmpeg。策略训练用 CUDA。视频评估使用确定性动作。

## 评估结题模型

在配置好 Gazebo 的 Linux 或 AutoDL 环境下运行。输出位置使用尚未创建的路径。参数依次为输出目录、起始场景种子和局数。

~~~bash
export C2_PYTHON=/opt/gazebo-visual-tracking/venv/bin/python
bash projects/3d-to-3d/reproduce/evaluate-c2.sh /tmp/c2-weave-28451 28451 1
bash projects/3d-to-3d/reproduce/evaluate-c2.sh /tmp/c2-figure-eight-28400 28400 1
~~~

可用 `C2_MODEL` 指向其他归档检查点。解压 source 目录中的源码包后，脚本优先使用冻结版本。仓库源码也可作为运行入口。原参考评估使用连续种子 28400–28499。记录过的渲染脚本及相机路径见 [结题脚本](../closeout/recorded-scripts/)。

## 校验

在项目目录运行 `python reproduce/verify_archive.py`，按 SHA-256 校验归档文件。
