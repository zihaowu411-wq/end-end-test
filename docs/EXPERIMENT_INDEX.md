# 完整实验索引

## [官方D-VAT CitySim V5 B](../Gazebo-CitySim/DVAT-Official/B-V5-40s/)

当前AutoDL持续训练，40秒版本，6并行，224×224、90°、三帧RGB，目标距离2米。此批GitHub源仅环境适配及已公开代码；新训练权重、回放、94%验证模型及结果尚未上传，不能把服务器成果当作已归档文件。C1/C2暂未启动。

## [官方D-VAT CitySim官方配置B](../Gazebo-CitySim/DVAT-Official/B-official-parity-15s/)

6并行、1,048,560步、21,635次SAC更新，224×224、90°、三帧、15秒训练上限。12秒配对测试成功39/100、ETR85.90%；15秒测试成功30/100、ETR78.09%。6检查点、日志和视频保留，论文四指标见comparisons。

## [官方D-VAT CitySim原始B](../Gazebo-CitySim/DVAT-Official/B-original-12s/)

原12秒、256×144、70°水平FoV、约1.05M交互步。100独立测试成功6/100、ETR62.63%、可见92.28%、无异常80/100。与后续官方配置版区分。

## [自研 PPO C-V2 第一步 · CitySim V6](../Gazebo-CitySim/PPO-Ours/V6-40s-CV2-S1-20261230/)

224×224 前视 RGB，90° 视场，40 秒路线。计划 1,024 轮，完成 574 轮后停止，共 1,175,552 步。每 16 轮保存一次，最后保存第 560 轮。第 32 轮入选，在未用于筛选的 100 条验证路线上成功 0 局，完整运行 80 局，碰撞 20 局。附源码、配置、35 个模型、训练日志和 240 局评估记录。

## [PPO CitySim V5 方案 D 双向居中及续训](../Gazebo-CitySim/PPO-Ours/B-V5-40s-D256-HV/)

从零训练 512 轮，随后从第 512、1024 轮各续训 512 轮。第 1248 轮在固定 100 局验证中成功 42 局，ETR 73.15%。附代码、模型、训练记录和筛选结果。

## [PPO CitySim V5 方案 D 第 512 轮](../Gazebo-CitySim/PPO-Ours/B-V5-40s-D256-round512/)

40 秒三维跟踪，224 × 224、90°、8 × 8 池化，CNN 和 LSTM 均为 256 维。从零训练 512 轮，V5 验证轨迹 000 至 099 成功 6/100，安全完成 97/100，平均有效跟踪率 39.065%。已归档代码、最终模型和验证记录，尚未评估独立测试集。

## [PPO CitySim V5迁移续训](../Gazebo-CitySim/PPO-Ours/B-V5-40s-round640/)

从旧12秒CitySim B第512轮迁移至640轮，新增262,144步，累计1,310,720步，8并行。V5验证128局成功127/128（99.22%），ETR99.88%、可见100%，零碰撞零越界。无独立测试集结果。保留初始权重、每16轮检查点、配置及完整验证，无视频。

## [PPO CitySim原始B](../Gazebo-CitySim/PPO-Ours/B-original-12s/)

从零训练1,048,576步、8并行、12秒；100独立测试成功46/100，ETR79.69%，可见90.48%，无异常99/100。分开保留权重、训练、验证和评估视频。

## [PPO旧权重CitySim零样本评估](../Gazebo-CitySim/PPO-Ours/zero-shot-B-C1-C2/)

B、C1、C2各100局，共300局，无微调。保留冻结模型转移评估CSV、原始归档和配对视频；不是CitySim重训或新C阶段训练。

## [CitySim官方配置对照](../Gazebo-CitySim/comparisons/B-official-parity/)

同一12秒100局，旧D-VAT/新官方配置D-VAT/自研PPO成功率6%/39%/46%；ETR62.63%/85.90%/79.69%。论文Pc 0.4851/0.6955/0.6409；完整运行率与碰撞另看报告。15秒结果单列。

## [CitySim与普通Gazebo原B对照](../Gazebo-CitySim/comparisons/B-original-12s/)

CitySim 12秒100局：PPO/官方D-VAT成功率46%/6%，ETR79.69%/62.63%，可见90.48%/92.28%。普通Gazebo另有独立对照，原组合报告保存。

## [V4全局40秒环境](../Gazebo-CitySim/environment/V4-40s/)

离线660条路线，512训练/48验证/100测试，32种组合；40秒、801个样本，并保留静态城市几何预览。未等同于模型运行评估。

## [CitySim V6 单障碍环境](../Gazebo-CitySim/environment/V6-40s/)

40 秒三维路线共 4324 条，路灯和建筑外角各占一半。第 640 轮冻结策略在 32 条指定验证路线上均发生碰撞，已知轨迹的参考控制均安全完成。保留路线、代码、逐局数据及原始 C1 奖励复核结果。未训练 V6 模型，未进行测试集策略评估。

## [CitySim V5共用环境](../Gazebo-CitySim/environment/V5-40s/)

40秒、20Hz、801位姿对应800步；训练4096、验证128，48组合，冻结100测试沿用V4。保留路线、地图引用、生成代码、静态与探针校验和路径图；不包含训练模型和第三方完整资产。D-VAT相关运行文件归在其V5目录。

## [V2/V3多样运动15秒环境](../Gazebo-CitySim/environment/diverse-V2-V3-15s/)

离线生成并静态校验的目标轨迹与图形；V3共660条、512训练/48验证/100测试，32种组合，15秒。此归档中的新路线不代表已重训。

## [官方配置15秒环境](../Gazebo-CitySim/environment/official-parity-15s/)

独立保存与官方配置对齐的15秒实验路线，224×224、90°和三帧RGB适配；不与原12秒版本混淆。

## [CitySim原始12秒环境](../Gazebo-CitySim/environment/original-12s/)

2026-12-22使用的扩展城市街区、训练512、验证48、独立测试100条路线、原模型渲染和恢复资料。环境资产引用原公开来源，未重传第三方原材料。

## [官方D-VAT：普通Gazebo无障碍B](../Gazebo-Standard/DVAT-Official/B-original/)

6并行、1,048,560交互步、12秒、2米跟踪距离。配对100局：成功21/100、ETR64.87%、可见93.76%、完整无异常72/100。训练、源码和模型按原文件保存，配对评估见comparisons。

## [官方D-VAT：C2](../Gazebo-Standard/DVAT-Official/C2/)

作者开源实现适配原Gazebo C2，与论文复现版本独立。原始公开归档包含12份模型及100局评估；不是UE原论文实验。源README列明配置与结果。

## [D-VAT论文复现：直接C2](../Gazebo-Standard/DVAT/C2-direct/)

按论文复现的Gazebo适配版本，不是官方源码版。直接C2、不加载PPO模型；首轮独立100局成功1/100，ETR39.84%。保留代码、训练记录、模型和评估。

## [GC-VAT：普通Gazebo](../Gazebo-Standard/GCVAT/B-C1-C2/)

迁移论文方法，从零开始按B、C1、C2课程训练。C2第200轮选中，100局成功0/100，ETR0.51%，可见58.71%；第512轮及原始归档保留，不能与论文原环境指标直接比较。

## [自研PPO：3D追2D](../Gazebo-Standard/PPO-Ours/3D-to-2D/)

原develop/3d-to-2d分支的三维追踪平面目标实验，含2026-12-12至15的课程记录、配置、模型、评估、视频及调试档案。不是CitySim或3D追3D数据；详见原README与CURRICULUM。

## [自研PPO：3D追3D](../Gazebo-Standard/PPO-Ours/3D-to-3D/)

原普通Gazebo历史无障碍B、单柱C1、多柱C2、模型选择与回放。B历史模型1,048,576步；原B与官方D-VAT配对100局成功100/100，ETR 100%。结题C1模型三批100局均通过；C2第173轮模型独立100局99/100、ETR99.61%，保留原历史与来源。普通B配对结果见同环境comparisons。

## [早期二维实验](../Gazebo-Standard/PPO-Ours/early-2D/)

2026-11-14视觉跟车及Stage A、11-15定高四旋翼、11-25定高原尺寸X3的C1/C2和复杂路线评估。历史数据不与后续三维任务合并计分。

## [普通Gazebo B配对对照](../Gazebo-Standard/comparisons/B-original/)

100局同场景：PPO/D-VAT成功率100%/21%，ETR100%/64.87%，可见100%/93.76%，无异常完整运行100%/72%。保留初次审计和最终配对审计；B无障碍，不称为避障成功率。

## [普通Gazebo公共环境](../Gazebo-Standard/environment/)

包含原始单柱世界、Gazebo公共源码及检查脚本。历史环境快照和依赖路径保持可追溯，第三方资产不补传。

## [UE5自研PPO B阶段半预算试训](../UE5-CityEnviron/PPO-Ours/3D-to-3D-B-V1.2/)

2026-12-20 B阶段256轮、524,288步，seed17；r256筛选1/16达标，复评暂停，没有独立验收结论；32份Adam/RNG检查点及日志、源码记录保留。C1/C2/C3未训练。

## [UE5 CityEnviron环境](../UE5-CityEnviron/environment/)

Project AirSim v1.1.0 Linux CityEnviron，仿真探针、配置及测试。公开原资产由作者提供，仓库只保留恢复说明与实验源码，不重复分发大地图。

