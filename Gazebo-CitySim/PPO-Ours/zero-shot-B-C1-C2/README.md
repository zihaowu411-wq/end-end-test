# PPO旧权重CitySim零样本评估

B、C1、C2各100局，共300局，无微调。保留冻结模型转移评估CSV、原始归档和配对视频；不是CitySim重训或新C阶段训练。

## 文件目录

- [archive/](archive/)：其他原始归档，2 个文件。
- [evaluation/](evaluation/)：逐局评估、指标、轨迹，1 个文件。
- [manifests/](manifests/)：原README、来源及原校验清单，3 个文件。
- [videos/](videos/)：原始视频，3 个文件。

## 原始来源

- [zero-shot / eba6b367](https://github.com/zihaowu411-wq/end-end-test/tree/eba6b3676de5373e7bd9c3faf1cad4010ad0c547)

本目录仅重新归类已公开 Git 对象，内容字节保持原样；历史 README、配置与 SHA 清单使用原目录相对路径。完整映射见根目录 docs/MIGRATION_INDEX.csv，需要运行原实验时请按来源提交恢复原始目录，不直接执行重排后的历史脚本。未重新运行仿真，也未重新评估。
