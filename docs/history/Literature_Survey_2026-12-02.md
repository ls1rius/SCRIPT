# 长视频理解近期文献速览（2026-12-02）

说明：通过网页检索和 arXiv 摘要/HTML 页阅读整理，未逐篇读完 PDF；部分数字来自页面摘要提取，入论文前须对原文核对。日期按 arXiv 首次提交。

## 1. 关键帧选择（训练无关、按问题选帧）

| 论文 | 做法 | 主干 | 相对均匀采样（同帧数） |
|---|---|---|---|
| FORTE（2610.00573） | 高斯过程决定给哪些帧打分 + 动态规划选帧（相关性 + 时间覆盖） | Qwen3-VL-8B | K=64：LVB +5.7、VMME +2.2、LVBench +9.7、MLVU +5.4 |
| QCA（2607.00983） | 先分段，按问题相关性与内容偏差给各段分配帧数 | Qwen3-VL-8B 等 | 64 帧：+3.8 / +1.9 / +4.7 / +8.0；LVB 长视频 +6.4、中等 +2.2 |
| HypoKFS（2611.10609） | 先用稀疏均匀帧作答，置信度 <0.8 时用 CLIP 找能区分剩余候选答案的帧（最多两轮） | Qwen3-VL-8B | +3.5~+6.7（帧数未严格对齐） |
| MarKey（2609.15408） | 贪心：相关性 + 边际覆盖 − 冗余 | Qwen3-VL-8B、Qwen2.5-VL-7B | LVB：**短视频（<3 分钟）−0.73**、中等 +6.3、长（>20 分钟）+7.8 |
| Select, Compress, Reinvest（2609.03820） | 对照研究：同一打分器下比较 6 种选帧器 | Qwen3-VL-8B | 8 帧：+5.7~+11.8；**15 秒视频所有方法打平**，600 秒以上才 +7.5~+7.8；VMME 上部分方法与均匀无差 |
| RIDGE（2608.29958，EMNLP 2026） | 按相似度曲线的峰/升/降区段分配帧数 | Qwen2.5-VL-7B（3B–72B） | 32 帧：+2.5~+12.4；LVB 15 秒 +2.1、3600 秒 +8.3；不同规模增益相近 |
| ProbFaS（2611.34903） | 便宜的 CLIP 分 + 读者自身 yes/no 打分做多保真校准 + DPP | Qwen3-VL-8B | 增益随帧数增大而缩小（k=128 时 VMME 仅 +1.3）；"概括类"问题增益最小 |
| APS（2611.24079） | 动态规划自适应分段 + 按段分配 | Qwen2.5-VL-7B 等 | 32 帧平均 +5.8；10–60 分钟视频增益更大 |
| LoHi（2610.04318，NeurIPS 2026） | 联合分配帧数与分辨率：大量低分辨率帧 + 少量高分辨率帧 | Qwen3-VL-4B 等 | **同 token 下 256 帧×0.25 分辨率比 16 帧全分辨率 +5~+10** |

共同结论：选帧收益集中在长视频（10 分钟以上，LVB 长段、LVBench、MLVU），短视频（约 3 分钟以内）基本与均匀打平；帧数越多收益越小；"概括/整体"类问题收益最小。

## 2. 长视频智能体与记忆

| 论文 | 做法 | 主干 | 结果 |
|---|---|---|---|
| ProVCA（2604.02891，ICME 2026） | 渐进压缩：定位片段 → 基于 LaViLa 字幕选片段 → 低置信片段再看帧 | GPT-4o | **EgoSchema 子集 69.3、全集 74.2**（约 7.3 帧）；NExT-QA：只字幕 73.0、只帧 84.2、两者 85.2 |
| CogniGPT（2509.24943） | 多粒度感知智能体 + 主动核验智能体（用帧交叉核对关键观察） | GPT-4；InternVL2.5-8B | EgoSchema 子集 69.2（GPT-4，11.2 帧）、74.0（InternVL2.5-8B）；LLM 越强越好（Mistral 51.8 → GPT-4 69.2） |
| VAP（2605.01662） | 用视频生成模型预测各帧，选"最出乎意料"的真实帧 | GPT-4o | EgoSchema 子集 69.4、全集 68.1 |
| EGAgent（2601.18157） | 实体场景图（SQL）+ 规划智能体做图检索/视觉检索/转写检索 | Gemini 2.5 Pro 等 | VMME 长视频 74.1，**低于 Gemini 直接均匀看 256 帧的 82.0** |
| VMSA（2611.27381） | 三层记忆 + 从成功轨迹归纳"记忆技能" | Qwen3.6-27B | 周级第一视角基准最好；更强主干明显更好 |
| EvoMem（2611.25889） | 时间索引记忆（时序知识图谱 + 区间文本 + 视觉特征）+ 自演化检索技能 | Qwen3-VL-32B | 技能带来的增益随主干变强而变大（8B +1.4、32B +2.3、GPT-5.5 +6.0） |
| EgoCITE（2608.12627） | 把字幕/转写改写成自包含的原子记忆条目，多视图索引 + 时间感知检索 | GPT-5.4、Qwen3.6-27B | 字幕来源：人工 61.5、Gemini-3-Flash 60.3、Gemma-4 57.1（EgoLifeQA） |
| EgoGraph、MAGIC-Video、Homer 等 | 实体/事件知识图谱作记忆 | — | 主要面向多日、周级第一视角视频 |

## 3. 流式视频记忆

| 论文 | 做法 | 主干 | 要点 |
|---|---|---|---|
| D-HSM（2608.30294，EMNLP Findings 2026） | 远处历史转成以实体为中心的结构化文本，最近 4 帧保留为视觉 token；问题到来时按问题检索 | Qwen2.5-VL-7B、Qwen3-VL-8B | **把历史转成文字比直接拼接历史视频 token 更有效**；结构化记忆比平铺字幕好（66.8 对 59.0，OVO-Bench） |
| SelectStream（2606.16353，NeurIPS 2026） | 训练的写入门 + 固定容量潜在图记忆 + 问题条件子图检索 | 同上 | 不加选择地塞历史会稀释当前画面的感知 |
| StreamFlow、StreamTTT、KeyRec 等 | 中期/长期视觉记忆、测试时训练、有界视觉记忆 | — | — |

## 4. 字幕幻觉与核验

- **ARGUS（ICCV 2025）**：模型答题对、但自己写字幕时仍大量幻觉，最好模型约 41% 的句子有幻觉。
- **ELV-Halluc（CVPR 2026）**：长视频"语义聚合幻觉"基准。
- **CogniGPT** 的主动核验、**VidOmni-Bench** 的跨来源核验、**MVRCap** 的事实性奖励：都在补字幕正确性这一环。

## 5. 强化学习训练的"看视频工具调用"

LongVT、LongVideo-R1（CVPR 2026）、VITAL（CVPR 2026）、VideoBrain、OmniReasoner 等：模型自己决定何时裁剪、看哪段、再看几次，用 GRPO 训练（奖励包括答对、格式、时间定位）。

## 6. 与本项目结论的对照

1. **选帧为何对我们无效**：EgoSchema 片段只有 3 分钟。文献一致显示选帧收益集中在 10 分钟以上的视频，3 分钟以内基本与均匀打平（MarKey −0.73、15 秒时所有方法打平），且"概括"类问题收益最小，而 EgoSchema 约一半是概括类。我们的负结果与文献一致，并非实现问题。
2. **字幕不如帧**：ProVCA 的 NExT-QA 消融（只字幕 73.0 / 只帧 84.2 / 两者 85.2）与我们"有帧后字幕几乎不加分"一致。
3. **读者规模**：CogniGPT、EvoMem、VMSA 都显示主干越强越好，且方法增益随主干变强而变大；与我们"读者规模是唯一稳定杠杆"一致。
4. **EgoSchema 水平**：近期免训练方法在 500 子集约 69%（GPT-4 / GPT-4o），CogniGPT 换 InternVL2.5-8B 为 74.0。我们 32B + 16 帧高清只看问题为 75.6%，处在同一水平，可作为强基线。
5. **文字记忆的定位**：D-HSM（远处历史转文字、近处保留帧）与 EgoCITE（原子化记忆条目）说明"文字记忆"的价值主要在流式/超长场景的存储与检索，而非 3 分钟片段的准确率，与我们"文字省存储、但不提准确率"的结论一致。
6. **未试过、值得一试**：LoHi 的"大量低分辨率帧 + 少量高分辨率帧"。我们只试过 32 帧×252 高与 16 帧×364 高，没试过 64–256 帧×更低分辨率。

## 来源
- FORTE https://arxiv.org/abs/2610.00573
- QCA https://arxiv.org/abs/2607.00983
- HypoKFS https://arxiv.org/abs/2611.10609
- MarKey https://arxiv.org/abs/2609.15408
- Select, Compress, Reinvest https://arxiv.org/abs/2609.03820
- LoHi https://arxiv.org/abs/2610.04318
- RIDGE https://arxiv.org/abs/2608.29958
- ProbFaS https://arxiv.org/abs/2611.34903
- APS https://arxiv.org/abs/2611.24079
- ProVCA https://arxiv.org/abs/2604.02891
- CogniGPT https://arxiv.org/abs/2509.24943
- VAP https://arxiv.org/abs/2605.01662
- EGAgent https://arxiv.org/abs/2601.18157
- VMSA https://arxiv.org/abs/2611.27381
- EvoMem https://arxiv.org/abs/2611.25889
- EgoCITE https://arxiv.org/abs/2608.12627
- D-HSM https://arxiv.org/abs/2608.30294
- SelectStream https://arxiv.org/abs/2606.16353
- Rethinking RAG in Long Videos https://arxiv.org/abs/2606.13141
- ARGUS https://openaccess.thecvf.com/content/ICCV2025/papers/Rawal_ARGUS_Hallucination_and_Omission_Evaluation_in_Video-LLMs_ICCV_2025_paper.pdf
- ELV-Halluc https://arxiv.org/html/2508.21496v2
- LongVT https://arxiv.org/abs/2511.20785
- EgoGraph https://arxiv.org/abs/2602.23709
