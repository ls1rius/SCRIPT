# 本地 Qwen 全片索引与工具调用预检

2026-12-15，新加坡时间。承接[基线目标](../HAVEN_Local_Base_Target.md)。这是片尾只读的工程预检，不用于挑选得分最高的策略。

## 全量素材核验

[检查设计](../../workdirs/stream-haven-lv-input-20261215-r1/design.json) · [输入构造](../../workdirs/stream-haven-lv-input-20261215-r1/materials.py) · [检查结果](../../workdirs/stream-haven-lv-input-20261215-r1/report.json) · [校验清单](../../workdirs/stream-haven-lv-input-20261215-r1/seal.json)

已有两批无显式时间题的读者目录合计只覆盖 102 个来源。补齐仅含 16 道显式时间题的 81SbCR6p3Z0，使用原始逐秒缓存，核对 83 个开发来源的 stream_sha 和另外 20 个来源的采集校验值。逐包检查长度、单调时间、帧数并建立只读引用。已有 415960 帧，5405389516 字节。按每 30 秒最多 20 帧分箱取中心最近的样本，全量共 13906 段、277302 帧。20 个先导视频采样和原视频包哈希逐一对应 r4。建库输入 banks.json 只含视频引用和时间。questions.json 单独保存 1549 个唯一题号、来源和原始问题选项，包含 208 道显式时间题，无答案和证据区间。276 道先导题的原文全数匹配。没有使用保留组答题结果或调整采样。

## 工具实验

[设计](../../workdirs/stream-haven-tools-20261215-r1/design.json) · [分层索引](../../script_core/haven_tools.py) · [检索和规划](../../script_core/haven_query.py) · [单题入口](../../script/probe_haven_query.py) · [复核](../../script/audit_haven_probe.py)

- 在 CPU 上用本地 Qwen2.5-VL-7B-Instruct 与 BGE。建库只读旧版四帧观察，先按已生成的场景边界聚合。单片段场景沿用原文，多段场景生成摘要，全片按最多 20 条逐级汇总。每个节点保留子节点、原片段区间和实际观测首末时刻。实体提及保留局部编号，不自动合并。预检视频没有实体提及，这一路仍需正式观察验证。
- 冻结全片索引后才打开题目文件，使用 JTa_Ue2MSwc 在既有开发列表中的第一题。初检按 BGE 归一化点积，按相同片段区间去重，最多 5 项，附全片概述。保留所有排序分数。最多规划 10 步，可按场景、片段、实体再查 4 项，也可按半开时间区间取回逐秒画面重描述，或均匀取最多 50 帧核验。单次重描述超 50 帧即拒绝。视觉问答中的画面来自既有 336×196 逐秒缓存。模型用文字记录核验发现，最终回答阶段只接收文本，按 A 至 D 的下一 token 分数判断。显式完成、重复请求、格式错误及用尽步数分别留痕。
- 如没有主动看图，答案落盘后另取开头 4 秒检查视觉接口，不能将其计为主动取证。该单题不估算准确率。对照为旧 F/H 的实际取帧路径，预算不同。没有新的 276 题或 1549 题成绩。
- [CPU 建库日志](../../workdirs/stream-haven-tools-20261215-r1/build.log)和[问答日志](../../workdirs/stream-haven-tools-20261215-r1/query.log)。原始调用、索引、问题目录分别由文件清单校验。复核按日志中的相似度重建选择，不复跑 BGE 或生成模型。复现用新目录，先复制设计配置，项目根执行下列命令。冻结副本和原始清单随本轮输出保留。

```bash
p=/mnt/ssd2/hli/work/miniconda3/envs/vts/bin/python
src=workdirs/stream-haven-tools-20261215-r1
out=workdirs/stream-haven-tools-recheck
mkdir "$out" && cp "$src/design.json" "$out/" || exit 1
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/$src/runtime"
"$p" -P -m script.run_haven_cpu "$out" &&
"$p" -P -m script.probe_haven_query "$out" &&
PYTHONPATH=. "$p" -m script.audit_haven_probe "$out"
```

## 单题负结果与检索假设

截至 16:09，CPU 预检完成。共享全片索引使用 6 次 Qwen 调用，推理合计 285.68 秒，未计历史描述。题 5127 要识别粉色卷发女孩作为背景时节目名称右侧的字。旧 F/H 都取了编号 29、27、51、12 四个片段。新的[首轮检索](../../workdirs/stream-haven-tools-20261215-r1/5127/initial.trace.json)返回 5 项，第一片段在未去重排序中位列 31。全片概述和检索结果包含多个节目标题，不能据此认定哪段对应题目。

[首次调用审计](../../workdirs/stream-haven-tools-20261215-r1/audit.json)显示模型把时间范围放在 gap 内，旧解析器拒绝，最终仅凭文本选 D。事后的 4 帧接口测试未进入作答。[新目录修复协议](../../workdirs/stream-haven-tools-20261215-r2/amendment.json)只允许明确且不冲突的嵌套起止时间，原始决定、规范化和缺失理由分别记录。两次索引、初选记录、首轮规划输入及返回 token 完全相同。[复核结果](../../workdirs/stream-haven-tools-20261215-r2/audit.json)确认模型实际查看 873.005 至 895.027 秒的 23 帧，随后结束并选 C。[事后核对](../../workdirs/stream-haven-tools-20261215-r2/posthoc.json)显示标注为 D，区间为第 8 至 9 秒，回看没有命中。这次从正确改错。不能从单题推断回看整体有害。下次诊断需区分候选范围错误、画面是否匹配要求和核验结果是否支持改答。

观察该例后，在同一视频 23 道开发题上做了[探索性检索对照](../../workdirs/stream-haven-stem-20261215-r1/design.json)。固定索引、BGE 和前五个不同范围，检索时省去选项。两组[检索路径](../../workdirs/stream-haven-stem-20261215-r1/routes.json)先冻结，再读取标注。[结果](../../workdirs/stream-haven-stem-20261215-r1/report.json)显示名义时间重叠从 3 题升至 7 题，原四帧观察实际命中从 3 题升至 5 题，均无反向损失。两种检索都未命中 5127。这是证据覆盖指标，不能换算为问答成绩。

已预设[其余开发来源复核](../../workdirs/stream-haven-stem-followup-20261215-r1/design.json)，排除上述视频，使用另外 19 个开发视频共 253 题，和 19 个保留视频没有交集。CPU 会话 script_haven_stem_r1 等待 r4 准备完成，比较相同四段各四帧下仅改变 BGE 查询输入的效果。命中净增至少 5 题且改善来源多于下降来源才建议做回答对照。主实验保持冻结。

## 批量配对与视听材料

2026-12-15 16:18，新加坡时间。两项实验独立于 r4，均不改其冻结代码或主指标。

- [单视频配对设计](../../workdirs/stream-haven-paired-20261215-r1/design.json)。排除用于修复工具解析的 5127，旧四帧观察的其余 22 道题用本地 7B 在 CPU 上各做一次初始文本作答、一次工具决策。两组共用同一索引和首轮检索。未产生新证据时逐字符核对最终提示并复用答案。改对多于改错且有回看命中才视为正向信号。题目均来自已看过的同一开发视频，缺实体提及。与早先只看 16 帧的对照预算不同。回看命中按已选逐秒帧落入标注半开区间统计，未提供区间不补标。复用调用不计入新回答的计时均值。
- 会话 script_haven_paired_r1 配对推理，script_haven_score_r1 在完整结束后复核全部模型输入再读取答案。[原始调用日志](../../workdirs/stream-haven-paired-20261215-r1/pipeline.log) · [评分日志](../../workdirs/stream-haven-paired-20261215-r1/score.log) · [配对程序](../../script/run_haven_paired.py) · [复核与评分](../../script/report_haven_paired.py)。22 份文本对照和最先完成的 6 份工具结果已经独立重建初检排序、提示、实际帧哈希及选项分数映射。首批出现裸 finish、缺失 query 和把时间范围写进字符串等错误，保留原决定，不对途中题目修改提示或重新计分。
- [本地转写设计](../../workdirs/stream-haven-asr-20261215-r1/design.json)。script_haven_asr_r1 使用本地 Whisper base.en，单次贪心生成，无外部服务。每 15 秒独立转写，片段内不确定、不提供说话人对应关系。复用旧 2 个来源的 645 条原始转写，已逐条核对时间、哈希及解码。另 17 个来源已从本地素材提取音频，需要新增 4399 条，显存租约 4096 MiB。Z86xysw5Ncc 没有音轨，保留问题，沿用视觉路径。script_haven_asr_check_r1 完成后验证每个来源的连续区间、原始序列与文本，生成 speech.json 和 speech-seal.json。[转写状态](../../workdirs/stream-haven-asr-20261215-r1/control/queue_status.json) · [核验代码](../../script/audit_haven_speech.py)。只准备材料，尚未用转写辅助答题。
- [冻结入口](../../script/freeze_haven_stage.py)、[批量执行](../../script/run_haven_stage.py)及[统一评分](../../script/report_haven_stage.py)支持单独建索引、文本、纯视觉工具、转写工具四个阶段。转写有独立的排名和时间范围，不能挤掉首轮视觉候选。工具组可进一步搜索对话，未实现说话人身份。统一评分在核验归档后才取答案，按旧分流对照计算增减。主表用 A 至 D 固定优先级，并列敏感性另计。建库成本需合计 r4 的片段与场景生成、独立索引生成及使用时的转写，不能只用报告中的 index_seconds。
- 已核对 276 和 1549 题集、83 个待扩展视频的 11304 段和 225420 帧，阶段流程使用模拟模型做接口测试。尚未执行正式工具组 GPU 问答。既有 r4 的 20 个来源与扩展来源不得重叠。扩展前冻结方案，沿用同一写入程序。当前只有先导组 20 个来源有转写材料准备任务，全量转写仍缺来源核验与补齐。

先导组的执行示例在 r4 与转写均封存、检查完配对预检和检索结果后使用。每个输出目录只启动一次，遇到中断保留现场。以下命令尚未执行。

```bash
set -eu
p=/mnt/ssd2/hli/work/miniconda3/envs/vts/bin/python
m=workdirs/stream-haven-lv-input-20261215-r1
r=workdirs/stream-qwen-hierarchy-20261215-r4
a=workdirs/stream-haven-asr-20261215-r1
o=workdirs/stream-haven-pilot-tools-20261215-r1
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
"$p" -m script.freeze_haven_stage evaluate "$o" "$m" "$r" --speech "$a"
export PYTHONPATH="$PWD/$o/runtime" PYTHONDONTWRITEBYTECODE=1
for arm in index text visual asr; do
    "$p" -P -m script.run_haven_stage "$o" "$arm" --gpu 01
    if test "$arm" != index; then
        "$p" -P -m script.report_haven_stage "$o" "$arm"
    fi
done
```
