# 官方 D-VAT · CitySim V5 · B阶段（40s）

本目录只对应 CitySim V5 的40秒三维非接触视觉跟踪复现实验，2026-12-23 至 2026-12-25。与 B-original-12s、B-official-parity-15s、自研PPO以及其他环境完全分开。

- [最终实验归档](final-run-20261223-25/)：实际执行的代码、训练日志、关键检查点、逐局评估、100万步里程碑对照及校验清单。
- [每100万步评估对照表](final-run-20261223-25/comparison/milestones.md) / [CSV](final-run-20261223-25/comparison/milestones.csv)
- [V5环境与路线库](../../environment/V5-40s/)：已有完整环境及4096训练/128验证/100冻结测试路线。
- [首次环境归档提交 f722f7fc](https://github.com/zihaowu411-wq/end-end-test/tree/f722f7fc8cbb09fa76d389dc9ac54f6e32cae480)

训练已于12月25日12:58按用户要求终止，最新完整检查点为10,232,640步、211,140次SAC更新。最终模型没有单独验证；最近1,003.20万步节点成功率1%，较早601.92万和702.24万步节点曾达98%与99%。所有指标均为验证集结果，独立测试集未使用。本目录没有C1/C2结果。
