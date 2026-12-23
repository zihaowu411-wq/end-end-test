# CitySim与普通Gazebo原B对照

CitySim 12秒100局：PPO/官方D-VAT成功率46%/6%，ETR79.69%/62.63%，可见90.48%/92.28%。普通Gazebo另有独立对照，原组合报告保存。

## 文件目录

- [code/](code/)：原始代码和运行入口（历史路径需按原说明恢复），6 个文件。
- [evaluation/](evaluation/)：逐局评估、指标、轨迹，15 个文件。
- [manifests/](manifests/)：原README、来源及原校验清单，3 个文件。
- [training/](training/)：训练日志及过程记录，9 个文件。

## 原始来源

- [paired-B / 9f12897c](https://github.com/zihaowu411-wq/end-end-test/tree/9f12897c9738ede58be033af696e4f4968e01383)

本目录仅重新归类已公开 Git 对象，内容字节保持原样；历史 README、配置与 SHA 清单使用原目录相对路径。完整映射见根目录 docs/MIGRATION_INDEX.csv，需要运行原实验时请按来源提交恢复原始目录，不直接执行重排后的历史脚本。未重新运行仿真，也未重新评估。
