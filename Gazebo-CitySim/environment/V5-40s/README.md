# CitySim V5共用环境

40秒、20Hz、801位姿对应800步；训练4096、验证128，48组合，冻结100测试沿用V4。保留路线、地图引用、生成代码、静态与探针校验和路径图；不包含训练模型和第三方完整资产。D-VAT相关运行文件归在其V5目录。

## 文件目录

- [archive/](archive/)：其他原始归档，3 个文件。
- [code/](code/)：原始代码和运行入口（历史路径需按原说明恢复），14 个文件。
- [configs/](configs/)：配置和协议，2 个文件。
- [evaluation/](evaluation/)：逐局评估、指标、轨迹，20 个文件。
- [figures/](figures/)：路径示意和图形，8 个文件。
- [manifests/](manifests/)：原README、来源及原校验清单，5 个文件。
- [scenes/](scenes/)：环境场景和路线数据，4 个文件。
- [training/](training/)：训练日志及过程记录，4 个文件。

## 原始来源

- [V5 / f722f7fc](https://github.com/zihaowu411-wq/end-end-test/tree/f722f7fc8cbb09fa76d389dc9ac54f6e32cae480)

本目录仅重新归类已公开 Git 对象，内容字节保持原样；历史 README、配置与 SHA 清单使用原目录相对路径。完整映射见根目录 docs/MIGRATION_INDEX.csv，需要运行原实验时请按来源提交恢复原始目录，不直接执行重排后的历史脚本。未重新运行仿真，也未重新评估。
