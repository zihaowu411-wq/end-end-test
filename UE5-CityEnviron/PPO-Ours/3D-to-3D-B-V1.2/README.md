# UE5自研PPO B阶段半预算试训

2026-12-20 B阶段256轮、524,288步，seed17；r256筛选1/16达标，复评暂停，没有独立验收结论；32份Adam/RNG检查点及日志、源码记录保留。C1/C2/C3未训练。

## 文件目录

- [code/](code/)：原始代码和运行入口（历史路径需按原说明恢复），29 个文件。
- [evaluation/](evaluation/)：逐局评估、指标、轨迹，271 个文件。
- [manifests/](manifests/)：原README、来源及原校验清单，5 个文件。
- [models/](models/)：原始模型检查点，64 个文件。
- [training/](training/)：训练日志及过程记录，1 个文件。
- [videos/](videos/)：原始视频，1 个文件。

## 原始来源

- [UE5 / 03e1ec16](https://github.com/zihaowu411-wq/end-end-test/tree/03e1ec16960707e3e2dc43bab0de7ecdff3962bf)

本目录仅重新归类已公开 Git 对象，内容字节保持原样；历史 README、配置与 SHA 清单使用原目录相对路径。完整映射见根目录 docs/MIGRATION_INDEX.csv，需要运行原实验时请按来源提交恢复原始目录，不直接执行重排后的历史脚本。未重新运行仿真，也未重新评估。
