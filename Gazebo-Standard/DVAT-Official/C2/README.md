# 官方D-VAT：C2

作者开源实现适配原Gazebo C2，与论文复现版本独立。原始公开归档包含12份模型及100局评估；不是UE原论文实验。源README列明配置与结果。

## 文件目录

- [archive/](archive/)：其他原始归档，5 个文件。
- [code/](code/)：原始代码和运行入口（历史路径需按原说明恢复），15 个文件。
- [evaluation/](evaluation/)：逐局评估、指标、轨迹，15 个文件。
- [manifests/](manifests/)：原README、来源及原校验清单，5 个文件。
- [models/](models/)：原始模型检查点，12 个文件。
- [training/](training/)：训练日志及过程记录，4 个文件。

## 原始来源

- [main / 5b6a0cb0](https://github.com/zihaowu411-wq/end-end-test/tree/5b6a0cb0f5051a41b47a9a203019937fb44b583b)

本目录仅重新归类已公开 Git 对象，内容字节保持原样；历史 README、配置与 SHA 清单使用原目录相对路径。完整映射见根目录 docs/MIGRATION_INDEX.csv，需要运行原实验时请按来源提交恢复原始目录，不直接执行重排后的历史脚本。未重新运行仿真，也未重新评估。
