# 官方D-VAT CitySim原始B

原12秒、256×144、70°水平FoV、约1.05M交互步。100独立测试成功6/100、ETR62.63%、可见92.28%、无异常80/100。与后续官方配置版区分。

## 文件目录

- [archive/](archive/)：其他原始归档，10 个文件。
- [code/](code/)：原始代码和运行入口（历史路径需按原说明恢复），1 个文件。
- [configs/](configs/)：配置和协议，16 个文件。
- [evaluation/](evaluation/)：逐局评估、指标、轨迹，26 个文件。
- [models/](models/)：原始模型检查点，12 个文件。
- [training/](training/)：训练日志及过程记录，17 个文件。
- [videos/](videos/)：原始视频，1 个文件。

## 原始来源

- [paired-B / 9f12897c](https://github.com/zihaowu411-wq/end-end-test/tree/9f12897c9738ede58be033af696e4f4968e01383)

本目录仅重新归类已公开 Git 对象，内容字节保持原样；历史 README、配置与 SHA 清单使用原目录相对路径。完整映射见根目录 docs/MIGRATION_INDEX.csv，需要运行原实验时请按来源提交恢复原始目录，不直接执行重排后的历史脚本。未重新运行仿真，也未重新评估。
