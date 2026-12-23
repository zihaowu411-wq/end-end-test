# GC-VAT：普通Gazebo

迁移论文方法，从零开始按B、C1、C2课程训练。C2第200轮选中，100局成功0/100，ETR0.51%，可见58.71%；第512轮及原始归档保留，不能与论文原环境指标直接比较。

## 文件目录

- [archive/](archive/)：其他原始归档，1 个文件。
- [code/](code/)：原始代码和运行入口（历史路径需按原说明恢复），17 个文件。
- [evaluation/](evaluation/)：逐局评估、指标、轨迹，1 个文件。
- [manifests/](manifests/)：原README、来源及原校验清单，5 个文件。
- [models/](models/)：原始模型检查点，9 个文件。

## 原始来源

- [main / 5b6a0cb0](https://github.com/zihaowu411-wq/end-end-test/tree/5b6a0cb0f5051a41b47a9a203019937fb44b583b)

本目录仅重新归类已公开 Git 对象，内容字节保持原样；历史 README、配置与 SHA 清单使用原目录相对路径。完整映射见根目录 docs/MIGRATION_INDEX.csv，需要运行原实验时请按来源提交恢复原始目录，不直接执行重排后的历史脚本。未重新运行仿真，也未重新评估。
