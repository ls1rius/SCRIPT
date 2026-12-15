# 流式视频记忆与按需回看文献表

2026-12-14 · [科研目标](Online_Memory_Goal.md) · [HAVEN 与方法差异讨论](history/HAVEN_Research_Direction_2026-12-14.md) · [第一轮研究记录](history/Streaming_Replay_2026-12-14.md)

以下按可复用机制与对照问题整理。链接指向论文或正式出版页面。只给出 arXiv 编号的条目按预印本跟踪，不据此判断录用。表中后续问题是本项目的研究假设。没有逐项复现论文成绩。

## 语义场景与视听实体

| 工作 | 已有机制或评测 | 本项目如何使用 |
|---|---|---|
| [HAVEN · CVPR 2026](https://arxiv.org/abs/2601.13719) · [补充材料](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Yin_Hierarchical_Long_Video_CVPR_2026_supplemental.pdf) | 片段描述、说话人辅助身份、场景及全局索引、按时间核验 | 复现 30 秒片段、24 段窗口、重叠 3 段。固定其他工具比较场景边界。未确认官方源码和许可 |
| [ViSAGE](https://arxiv.org/abs/2607.28678) | 迟到身份线索、跨模态绑定与回溯修正 | 区分错认实例和真实变化，评测身份修订是否误伤其他事实 |
| [VMSA](https://arxiv.org/abs/2611.27381) | 片段、实体事件和情节记忆，检索技能 | 比较相同工具下的查询规划 |
| [Video-EMem](https://arxiv.org/abs/2610.24537) | 问题未知时组织可重复使用的记忆，读写分别改进 | 设置独立写入和读出评测 |
| [DrVideo · CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Ma_DrVideo_Document_Retrieval_Based_Long_Video_Understanding_CVPR_2025_paper.pdf) | 文档检索与信息增补 | 比较扁平文档加局部核验与场景组织 |
| [Deep Video Discovery · NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/8190b210e9808e54ee16263b673a847d-Abstract-Conference.html) | 多粒度工具与动态检索 | 检验自主规划的成本和收益 |

## 流式处理与取证

| 工作 | 已有机制或评测 | 本项目如何使用 |
|---|---|---|
| [VideoLLM-online · CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Chen_VideoLLM-online_Online_Video_Large_Language_Model_for_Streaming_Video_CVPR_2024_paper.pdf) | 实时输入与交互 | 区分流中和流结束后提问 |
| [StreamMem](https://arxiv.org/abs/2508.15717) | 问题未知时维护固定大小的 KV 记忆 | 只读压缩记忆对照 |
| [DeltaStreamer](https://arxiv.org/abs/2610.19849) · [代码](https://github.com/BBBBchan/DeltaStreamer) | 持续记录变化，按问题或冲突回看，修正旧节点 | 强基线。对照冲突优先级、选图和修订范围，先核对[许可](https://github.com/BBBBchan/DeltaStreamer/blob/main/LICENSE) |
| [SCROLL](https://arxiv.org/abs/2611.39323) | 低开销构建视觉索引，再按问题探索 | 先量化逐秒索引能提供多少额外线索 |
| [StreamScout](https://arxiv.org/abs/2609.00291) | 在不同证据视图之间学习停止和升级 | 对照固定触发与分级访问 |
| [ReMind](https://arxiv.org/abs/2612.07124) | 判断历史是否必要并筛选候选 | 衡量不必要的回看引入了多少改错 |
| [ViSS 与 TVS](https://arxiv.org/abs/2610.34926) | 分离状态表征和查询时的视图选择 | 固定写入后再测试取证策略 |
| [ReMAVA](https://arxiv.org/abs/2612.10379) | 跨查询持久记忆、单题工作记忆与视听检查 | 区分问答轨迹与可写回事实 |
| [VideoFS](https://arxiv.org/abs/2612.12509) | 时间寻址的文本工作区与视觉核验 | 检验简单时间指针是否已足够 |

## 持续修订和评测

| 工作 | 已有机制或评测 | 本项目如何使用 |
|---|---|---|
| [VTree](https://arxiv.org/abs/2611.28093) | 按问题扩展层次结构并写回 | 仅追加证据的强对照 |
| [ReViM](https://arxiv.org/abs/2611.38744) | 关联情节记忆、缺口取证与经验复用 | 分离经验迁移和事实修订 |
| [OVO-Bench · CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Niu_OVO-Bench_How_Far_is_Your_Video-LLMs_from_Real-World_Online_Video_CVPR_2025_paper.pdf) · [StreamingBench](https://streamingbench.github.io/) | 在线问答 | 核对查询时刻，禁止读取未来画面或摘要 |
| [EG-VQA](https://arxiv.org/abs/2606.24797) | 同时检验答案和时间定位证据 | 识别答对但证据错误的情况 |
| [ICM-Bench](https://arxiv.org/abs/2609.04438) | 合成人物长期身份记忆诊断 | 评估同人多次出现、物品归属和关系变化，单列合成结果 |

## 创新边界

现有方法已涉及分层、回看、纠错和写回。要验证的增量是，同一疑点下，根据真实变化、不同实例、观察误判三种候选解释选择不同的证据和修订操作，能否在同等读图与计算成本下减少当前错误，且不损害历史事实。要同时做解释错位、同成本随机触发、仅追加与通用纠错对照。
