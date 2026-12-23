# 自研PPO：3D追3D

原普通Gazebo历史无障碍B、单柱C1、多柱C2、模型选择与回放。B历史模型1,048,576步；原B与官方D-VAT配对100局成功100/100，ETR 100%。结题C1模型三批100局均通过；C2第173轮模型独立100局99/100、ETR99.61%，保留原历史与来源。普通B配对结果见同环境comparisons。

## 文件目录

- [archive/](archive/)：其他原始归档，23 个文件。
- [code/](code/)：原始代码和运行入口（历史路径需按原说明恢复），38 个文件。
- [configs/](configs/)：配置和协议，28 个文件。
- [evaluation/](evaluation/)：逐局评估、指标、轨迹，90 个文件。
- [manifests/](manifests/)：原README、来源及原校验清单，21 个文件。
- [models/](models/)：原始模型检查点，25 个文件。
- [training/](training/)：训练日志及过程记录，44 个文件。
- [videos/](videos/)：原始视频，19 个文件。

## 原始来源

- [main / 5b6a0cb0](https://github.com/zihaowu411-wq/end-end-test/tree/5b6a0cb0f5051a41b47a9a203019937fb44b583b)
- [main / 5b6a0cb0](https://github.com/zihaowu411-wq/end-end-test/tree/5b6a0cb0f5051a41b47a9a203019937fb44b583b)
- [paired-B / 9f12897c](https://github.com/zihaowu411-wq/end-end-test/tree/9f12897c9738ede58be033af696e4f4968e01383)

本目录仅重新归类已公开 Git 对象，内容字节保持原样；历史 README、配置与 SHA 清单使用原目录相对路径。完整映射见根目录 docs/MIGRATION_INDEX.csv，需要运行原实验时请按来源提交恢复原始目录，不直接执行重排后的历史脚本。未重新运行仿真，也未重新评估。
