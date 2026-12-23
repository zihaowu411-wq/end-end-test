# 官方D-VAT CitySim官方配置B

6并行、1,048,560步、21,635次SAC更新，224×224、90°、三帧、15秒训练上限。12秒配对测试成功39/100、ETR85.90%；15秒测试成功30/100、ETR78.09%。6检查点、日志和视频保留，论文四指标见comparisons。

## 文件目录

- [archive/](archive/)：其他原始归档，1 个文件。
- [code/](code/)：原始代码和运行入口（历史路径需按原说明恢复），18 个文件。
- [configs/](configs/)：配置和协议，6 个文件。
- [evaluation/](evaluation/)：逐局评估、指标、轨迹，8 个文件。
- [manifests/](manifests/)：原README、来源及原校验清单，3 个文件。
- [models/](models/)：原始模型检查点，12 个文件。
- [training/](training/)：训练日志及过程记录，24 个文件。
- [videos/](videos/)：原始视频，1 个文件。

## 原始来源

- [parity / 97cff2b1](https://github.com/zihaowu411-wq/end-end-test/tree/97cff2b158163d693a6d9cbc3b9a9afaf19e697f)

本目录仅重新归类已公开 Git 对象，内容字节保持原样；历史 README、配置与 SHA 清单使用原目录相对路径。完整映射见根目录 docs/MIGRATION_INDEX.csv，需要运行原实验时请按来源提交恢复原始目录，不直接执行重排后的历史脚本。未重新运行仿真，也未重新评估。
