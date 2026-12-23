# PPO CitySim原始B

从零训练1,048,576步、8并行、12秒；100独立测试成功46/100，ETR79.69%，可见90.48%，无异常99/100。分开保留权重、训练、验证和评估视频。

## 文件目录

- [archive/](archive/)：其他原始归档，11 个文件。
- [code/](code/)：原始代码和运行入口（历史路径需按原说明恢复），2 个文件。
- [configs/](configs/)：配置和协议，24 个文件。
- [evaluation/](evaluation/)：逐局评估、指标、轨迹，28 个文件。
- [models/](models/)：原始模型检查点，7 个文件。
- [training/](training/)：训练日志及过程记录，20 个文件。
- [videos/](videos/)：原始视频，1 个文件。

## 原始来源

- [paired-B / 9f12897c](https://github.com/zihaowu411-wq/end-end-test/tree/9f12897c9738ede58be033af696e4f4968e01383)

本目录仅重新归类已公开 Git 对象，内容字节保持原样；历史 README、配置与 SHA 清单使用原目录相对路径。完整映射见根目录 docs/MIGRATION_INDEX.csv，需要运行原实验时请按来源提交恢复原始目录，不直接执行重排后的历史脚本。未重新运行仿真，也未重新评估。
