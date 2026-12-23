# PPO CitySim V5迁移续训

从旧12秒CitySim B第512轮迁移至640轮，新增262,144步，累计1,310,720步，8并行。V5验证128局成功127/128（99.22%），ETR99.88%、可见100%，零碰撞零越界。无独立测试集结果。保留初始权重、每16轮检查点、配置及完整验证，无视频。

## 文件目录

- [archive/](archive/)：其他原始归档，1 个文件。
- [code/](code/)：原始代码和运行入口（历史路径需按原说明恢复），9 个文件。
- [configs/](configs/)：配置和协议，5 个文件。
- [evaluation/](evaluation/)：逐局评估、指标、轨迹，180 个文件。
- [manifests/](manifests/)：原README、来源及原校验清单，5 个文件。
- [models/](models/)：原始模型检查点，10 个文件。
- [training/](training/)：训练日志及过程记录，5 个文件。

## 原始来源

- [V5-PPO / 1d2f908b](https://github.com/zihaowu411-wq/end-end-test/tree/1d2f908b7a0ba08023877ebb8f7c08485ef801ed)

本目录仅重新归类已公开 Git 对象，内容字节保持原样；历史 README、配置与 SHA 清单使用原目录相对路径。完整映射见根目录 docs/MIGRATION_INDEX.csv，需要运行原实验时请按来源提交恢复原始目录，不直接执行重排后的历史脚本。未重新运行仿真，也未重新评估。
