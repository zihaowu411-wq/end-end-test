# 官方D-VAT：普通Gazebo无障碍B

6并行、1,048,560交互步、12秒、2米跟踪距离。配对100局：成功21/100、ETR64.87%、可见93.76%、完整无异常72/100。训练、源码和模型按原文件保存，配对评估见comparisons。

## 文件目录

- [code/](code/)：原始代码和运行入口（历史路径需按原说明恢复），45 个文件。
- [manifests/](manifests/)：原README、来源及原校验清单，6 个文件。
- [models/](models/)：原始模型检查点，12 个文件。
- [training/](training/)：训练日志及过程记录，33 个文件。

## 原始来源

- [paired-B / 9f12897c](https://github.com/zihaowu411-wq/end-end-test/tree/9f12897c9738ede58be033af696e4f4968e01383)

本目录仅重新归类已公开 Git 对象，内容字节保持原样；历史 README、配置与 SHA 清单使用原目录相对路径。完整映射见根目录 docs/MIGRATION_INDEX.csv，需要运行原实验时请按来源提交恢复原始目录，不直接执行重排后的历史脚本。未重新运行仿真，也未重新评估。
