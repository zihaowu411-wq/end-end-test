# CitySim B · V5 · 40 秒

此目录独立于 15 秒正式实验。沿用 224×224、90°、D-VAT 三帧输入、SAC、动力学、奖励、2 米目标距离及 5.5 米超距终止。训练入口为 parity_city.py，验证和测试入口为 evaluate_v5.py。保留模型格式标识以兼容原 Actor。run.json 单独记录 V5、训练库哈希、800 步和 40 秒。尚未进行 V5 正式训练。

## 数据与核查

- scenes/train.npz 含 4,096 条，scenes/val.npz 含 128 条。训练时逐局随机抽取，允许重复。每条保留 801 个姿态，列顺序为 X、Y、航向角、高度，单位 m、m、rad、m。间隔 0.05 秒。
- 6 种水平运动 × 2 种速度 × 4 种高度，共 48 种组合。各组合训练样本 85 或 86 条，验证样本 2 或 3 条。九个区域锚点在不同集合间可能重叠。
- scenes/test.npz 从 V4 原样保留，共 100 条、32 种组合。冻结测试用于历史可比性，新增的连续转弯和 S 形仅在训练和验证库。三个集合种子和全轨迹各自无重复。
- 验收采用从正式 world.sdf 及 Gazebo 网格提取的保守包围盒。机体和旋翼取 0.40 米半径，每半步额外扣除 0.030 米运动余量。全部 4,324 条静态目标路径的碰撞体净距下界大于 0.94 米。新增路线外观模型下界均超过 0.52 米。测试库 9 条低于 0.50 米的粗筛记录按三角形包围盒复查后，编号 19 和 33 仍只能确认分别至少为 0.378 与 0.350 米。两条均已实测无接触，保留冻结版本。详见 checks/clearance.csv 和 checks/holdout_refined.json。
- probe.py 仅在独立测试进程把 5 个接触传感器移至目标，并让跟踪机按理想参考位姿跟随。14 条实际 Gazebo 验证各 800 步，目标无接触，包括图示 6 条。场景核查未执行学习策略，无法保证跟踪机不会自行飞向障碍物。其余路线使用几何检查。训练入口的 --smoke 只做 4 步和 1 次更新，输出位于 checks/smoke。
- plots/share 提供俯视图、分组图、四页 PDF、图示路径 CSV 及校验值。俯视图由 capture_map.py 取得场景，再将各路线的三维位置按相机投影叠加。六条分别运行。

## 同机复用

先在本目录启动 Bash 并执行 `source ./env_v5.sh`，该脚本加载既有服务器的地图、D-VAT 依赖及运行环境。下一次运行要使用新输出目录。训练命令仅供后续正式实验参考，未启动。

```bash
"$vpy" -B parity_city.py --stage B --envs 6 --steps 1048560 --checkpoint-every 174768 --seed 17 --output formal-v5 --device cuda
"$vpy" -B evaluate_v5.py --dataset val --weights formal-v5/step-0001048560/actor.pt --output eval-val --device cuda
"$vpy" -B evaluate_v5.py --dataset test --weights formal-v5/step-0001048560/actor.pt --output eval-test --device cuda
"$vpy" -B score_v5.py --capture eval-test --output scores-v5.json
```

训练步数沿用前一版示例预算，未固定新实验预算。test 仅用于确定模型后的评估。复验可运行 python -B validate.py 和 python -B refine.py。重建数据请在新目录使用 generate.py 与 validate.py。地图和依赖位置见 env_v5.sh。