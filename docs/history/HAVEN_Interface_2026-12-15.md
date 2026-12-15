# 本地工具接口、低显存建库与音轨准备

承接[本地基线目标](../HAVEN_Local_Base_Target.md)和[工具预检](HAVEN_Tools_2026-12-15.md)。2026-12-15，新加坡时间。所有运行根均独立冻结，原 276 题 M/F/H 筛选继续使用 r4。

## 工具协议

[原配对实验](../../workdirs/stream-haven-paired-20261215-r1/design.json)用同一开发视频的旧四帧描述和 22 道问题。首批异常既有裸 finish，也有申请 clip 检索但只写了 gap，还有把时间作为字符串写入 gap。原始 22 题不改计分。看到问题后增设一项[探索性接口对照](../../workdirs/stream-haven-interface-20261215-r1/design.json)，保持问题、预算、初检、提示和 Qwen 权重一致。

- 识别字面结束指令。仅当没有显式边界且字符串恰好是两个用逗号分隔的十进制数时转换时间，仍做区间与重复请求检查。申请文本检索且只有非空缺口描述时，把该描述作为检索词。此处属于程序补全，缺口文本可能含错误假设。单独保留原始输出、规则和实际参数，不能当成已核实的观察。
- [执行和评分](../../script/run_haven_interface.py)在原实验和原评分任务都完成封存后运行。检查第一轮请求及初检结果一致。每次只复用提示、时间、输入帧哈希和生成上限完全相同的调用，复用时记录源哈希。最终逐项重建输入 token 和实际读取内容。仅当异常停止更少、确有题目执行了新增动作，且相对原工具组净增正确题，才将接口修改列为候选。同步报告与初始文本及旧 M 的差值。
- 截至 16:28，使用[冻结代码](../../workdirs/stream-haven-interface-20261215-r1/freeze.sha)对已完成的前 15 题预检，初检结果和首轮模型请求 15/15 一致，其中 5 条首轮请求可补检索词，另有一次裸结束指令。此次无新模型推理，没有查看标签。结果不能推导正确率。后台会话 script_haven_interface_r1，[日志](../../workdirs/stream-haven-interface-20261215-r1/run.log)。

## 低显存预检

GPU0、1 共享时段难以取得 22528 MiB 额度。[第一次独立测试](../../workdirs/stream-haven-lean-20261215-r1/design.json)使用已归档同一片段的 4 份输入，保持原 20 帧、BF16、批量 4、确定性解码和原提示。让输入词嵌入在 CPU 查表、视觉块在前向时按层搬入 GPU，语言模型常驻。GPU0 上载入占 13574 MiB，整批输入通过语言模型前馈层时申请额外 266 MiB 失败，[原始错误](../../workdirs/stream-haven-lean-20261215-r1/log)已保留并释放租约。

[第二次测试](../../workdirs/stream-haven-lean-20261215-r2/design.json)将独立的输出投影延迟到整批提示计算完成后载入，随后在逐 token 生成期间保留。只申请 GPU0、1 中的一张，额度 16256 MiB，观察会话 script_haven_lean_r2，[队列](../../workdirs/stream-haven-lean-20261215-r2/control/queue_status.json)。输入、帧哈希、掩码和 4 份输出需一致，另检查旧 GPU 单样本生成前缀、解析和第二次调用。当前不修改正式实验。旧 GPU 单样本与 CPU 参考本身已有分歧，不能把 CPU 输出当成等价标准。

## 转写和来源

- 16:26 完成新增 17 个视频、4399 段的本地 Whisper base.en 转写。源文件读取、解码、排队、推理合计 844.52 秒，含共享 GPU 等待，不能视为纯推理时间。GPU1 的 4096 MiB 租约已释放。合并旧 645 段，[审核结果](../../workdirs/stream-haven-asr-20261215-r1/speech-seal.json)为 19 个来源、5044 段、约 20.97 小时。另一个来源没有音轨，仍纳入视觉答题。每段时长最多 15 秒，文件哈希、起止时间、原始序列解码一致。没有说话人身份标注。
- [质量检查规则](../../workdirs/stream-haven-asr-20261215-r1/quality-design.json)及[明细](../../workdirs/stream-haven-asr-20261215-r1/quality.json)。318 段与相邻上一段的规范化词序列相同，139 段含连续三遍的四词短语，169 段达到 128 token 且无结束符。去重后共标记 486 段，保留全部原文。这些信号无法单独证明识别出错。
- [其余 83 个来源的材料准备](../../workdirs/stream-haven-audio-full-20261215-r1/design.json)仅提取音频及时间元数据，无问题、标签或模型调用。额外 20 个来源在 4 份本地压缩包中，其余 63 个来源沿用项目公开 LVBench 清单。逐包检查大小、哈希及视频成员，提取 16 kHz 单声道 PCM。每次只暂存一个新下载的包，提取后移除本轮临时下载，保留本地旧包。无音轨、需检查时间和已解码分别记录。会话 script_haven_audio_full_r1，[状态](../../workdirs/stream-haven-audio-full-20261215-r1/status.json)及[代码](../../script/prepare_haven_audio.py)。全量视听成绩仍待验证。

16:30 更新。新增来源中的本地 20 个已完成音频检查，18 条音轨约 15.98 小时，均由 PCM 哈希复核。VTCDQYYKA9o 与 hjoDzK0siaM 没有音轨。001 包开始获取，后续进度以上述状态和进程为准。新[全量转写入口](../../script/extend_haven_speech.py)读取已校验的先导组和新增 83 个来源，显式检查输入集合互斥、视频包版本、音频起点与有效区间。视频起点前的样本跳过，正偏移按实际起点记录。与先导组一样保留少于 150 毫秒的片尾编码填充。仅适用片尾基线，不用于在线前缀。若有时钟或时长待核对，先复核该来源，不按静音处理。未启动新增来源的模型转写。

材料封存后可在项目根运行以下命令。仅在全量来源齐备且需要构建视听对照时使用，不覆盖现有运行目录。全量转写复用已核验先导组的已知 19 条音轨与一个无音轨来源。英语单语转写与未知说话人仍有限制。

```bash
set -eu
p=/mnt/ssd2/hli/work/miniconda3/envs/vts/bin/python
out=workdirs/stream-haven-speech-full-20261215-r1
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
"$p" -m script.extend_haven_speech "$out" freeze --inputs \
    workdirs/stream-haven-asr-20261215-r1 workdirs/stream-haven-audio-full-20261215-r1 \
    workdirs/stream-haven-lv-input-20261215-r1
export PYTHONPATH="$PWD/$out/runtime" PYTHONDONTWRITEBYTECODE=1
"$p" -P -m script.extend_haven_speech "$out" write --gpu 01
"$p" -P -m script.extend_haven_speech "$out" audit
```

## 低显存建库预检结论

2026-12-15 16:49 新加坡时间。[设计](../../workdirs/stream-haven-lean-20261215-r2/design.json) · [结果](../../workdirs/stream-haven-lean-20261215-r2/result.json) · [原始输出](../../workdirs/stream-haven-lean-20261215-r2/replica.output.json)

GPU 0 上推迟载入输出层后，四份同一片段的生成成功，峰值分配 14178 MiB，保留 14424 MiB，批次生成 20.76 秒，第二次纯文本调用也成功。四份生成一致，但仅输出摘要，缺少实体。生成长度 75，旧单题 GPU 前缀长 112，序列不一致，也与 CPU 参考不同。旧参考与本次批大小不同，不能据此单独归因于权重搬运。未通过预设条件，不替换已冻结的建库任务。该租约已结束。
