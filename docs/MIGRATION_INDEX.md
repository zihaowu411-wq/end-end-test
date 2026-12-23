# 目录整理与可追溯性

整理范围：9个远端分支的9个历史快照，2556 份不同原路径/对象记录（同路径同对象跨分支去重）；全部原始对象内容及文件模式不变。保留原始README与校验清单。Git LFS 对象仍引用原有内容哈希；不重复上传大型模型。当前服务器、未公开文件、本地未提交内容不在整理范围。

- [main](https://github.com/zihaowu411-wq/end-end-test/tree/5b6a0cb0f5051a41b47a9a203019937fb44b583b)：5b6a0cb0f5051a41b47a9a203019937fb44b583b，497 个文件
- [develop/3d-to-2d](https://github.com/zihaowu411-wq/end-end-test/tree/51ad029567a7864ff827ad3763c86cc793d2e524)：51ad029567a7864ff827ad3763c86cc793d2e524，950 个文件
- [experiments/dvat-official-c2](https://github.com/zihaowu411-wq/end-end-test/tree/13cdcaba9517734a81496f93bc39f5654a08abd7)：13cdcaba9517734a81496f93bc39f5654a08abd7，464 个文件
- [experiments/gazebo-citysim-zeroshot](https://github.com/zihaowu411-wq/end-end-test/tree/eba6b3676de5373e7bd9c3faf1cad4010ad0c547)：eba6b3676de5373e7bd9c3faf1cad4010ad0c547，506 个文件
- [experiments/gazebo-b-citysim-20261222](https://github.com/zihaowu411-wq/end-end-test/tree/9f12897c9738ede58be033af696e4f4968e01383)：9f12897c9738ede58be033af696e4f4968e01383，1058 个文件
- [experiments/citysim-dvat-parity-diverse-20261223](https://github.com/zihaowu411-wq/end-end-test/tree/97cff2b158163d693a6d9cbc3b9a9afaf19e697f)：97cff2b158163d693a6d9cbc3b9a9afaf19e697f，1277 个文件
- [experiments/citysim-v5-40s-20261224](https://github.com/zihaowu411-wq/end-end-test/tree/f722f7fc8cbb09fa76d389dc9ac54f6e32cae480)：f722f7fc8cbb09fa76d389dc9ac54f6e32cae480，1353 个文件
- [experiments/citysim-v5-ppo-640-20261224](https://github.com/zihaowu411-wq/end-end-test/tree/1d2f908b7a0ba08023877ebb8f7c08485ef801ed)：1d2f908b7a0ba08023877ebb8f7c08485ef801ed，1568 个文件
- [feature/ue5-3d-to-3d](https://github.com/zihaowu411-wq/end-end-test/tree/03e1ec16960707e3e2dc43bab0de7ecdff3962bf)：03e1ec16960707e3e2dc43bab0de7ecdff3962bf，878 个文件

原文件与新位置的完整双向映射见 [MIGRATION_INDEX.csv](MIGRATION_INDEX.csv)。源 README 保持为历史原文，原先的相对地址可能不再指向新目录；使用上列固定提交查阅原始结构、运行原实验、验证原始 SHA 清单。主分支整理只改变归档路径，不是已验证的统一执行入口。旧分支均保留。