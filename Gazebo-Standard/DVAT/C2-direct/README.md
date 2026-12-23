# D-VAT论文复现：直接C2

按论文复现的Gazebo适配版本，不是官方源码版。直接C2、不加载PPO模型；首轮独立100局成功1/100，ETR39.84%。保留代码、训练记录、模型和评估。

## 文件目录

- [archive/](archive/)：其他原始归档，9 个文件。
- [code/](code/)：原始代码和运行入口（历史路径需按原说明恢复），14 个文件。
- [evaluation/](evaluation/)：逐局评估、指标、轨迹，10 个文件。
- [manifests/](manifests/)：原README、来源及原校验清单，5 个文件。
- [models/](models/)：原始模型检查点，1 个文件。
- [training/](training/)：训练日志及过程记录，10 个文件。
- [videos/](videos/)：原始视频，4 个文件。

## 原始来源

- [main / 5b6a0cb0](https://github.com/zihaowu411-wq/end-end-test/tree/5b6a0cb0f5051a41b47a9a203019937fb44b583b)

本目录仅重新归类已公开 Git 对象，内容字节保持原样；历史 README、配置与 SHA 清单使用原目录相对路径。完整映射见根目录 docs/MIGRATION_INDEX.csv，需要运行原实验时请按来源提交恢复原始目录，不直接执行重排后的历史脚本。未重新运行仿真，也未重新评估。
