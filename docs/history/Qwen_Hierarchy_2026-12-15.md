# SCRIPT 本地 Qwen 分层检索实验

首轮范围是片尾只读视觉检索。沿用 [采样诊断与筛选门槛](HAVEN_Readiness_2026-12-15.md)，不改动已保存的基线。对齐 HAVEN 的片段观察、语义场景和实体线索。尚未实现跨镜头身份确认、说话人分离、开放式工具调用、在线前缀或写回。没有使用外部模型 API，也没有调用 GPT。所有模型以本地路径和离线模式加载。

## 入口和协议

- [固定配置](../../configs/qwen_hierarchy.json)、[冻结入口](../../script/freeze_qwen_memory.py)、[队列脚本](../../script/qwen_hierarchy.sh)。冻结 20 个开发视频的 51882 个采样时刻，共 2602 段。19 个保留视频不进入此次评测。生成端只读取题目无关的采样表和视频包，片段描述和场景划分不接收题目或选项。
- [本地写入](../../script/run_qwen_memory.py)。Qwen2.5-VL-7B-Instruct 每 30 秒最多读 20 帧，记录描述、局部人物或物体提及、调用原文、时间、文件位置和画面哈希。归属粒度为片段，不把概括当作逐帧事实。保留无法解析的原文并标记失败；没有解析成功的实体不建立索引。
- [场景和检索](../../script_core/qwen_hierarchy.py)。同一 Qwen 按每窗 24 段、重叠 3 段生成边界，重叠内部采用后一窗判断，不把窗口首位当作新分界。格式失效时退回片段级，保存决策。场景保留所有描述和提及来源，向量取片段向量归一化均值。每条提及单独编号，即使名称相同也不会自动归为同一人。
- [查询和评分](../../script/run_qwen_comparison.py)。片段和实体使用已有本地 BGE 编码，帧排序用本地 CLIP 缓存。F 按问题与片段的相似度排序，H 按片段、所属场景和片段内最高实体相似度三者平均排序，实体缺失时用片段分数补位。各取前四段、每段四帧，尾段不足则按排名补齐。读者只看按时间排列的 16 帧和题目。M 复用已核验的逐秒全片检索输出，并用相同模型复算首题校准。
- 以 276 题共同 24 种并列优先级的平均正确数为依据。H 相对 F、M 各净增至少 6 题且两组改善视频均多于下降视频才进入复核。单次确定性推理。相同帧序列复用，耗时只计各自实际新增调用。原始回答及选项分数、各候选排名、场景、未读帧与跳过依据可追溯。报告中的 pass 仅供开发决策。

## 验证与问题记录

[CPU 预检](../../workdirs/stream-qwen-preflight-20261215-r1/log)核对全部 276 题，原提示和 M 组 16 帧逐题一致。另取一个开发视频旧的 82 段四帧描述，单独检查分层检索流程。小模型 Qwen2.5-1.5B 在四窗都只给出起点 0，最终只有一个场景，23 题的 F、H 取帧相同。预检没有用这组数据推断准确率。

正式选用的 Qwen2.5-VL-7B 首次 CPU 检查中，两窗的 80 token 输出被截断。第一版排队任务在资源分配前主动撤下，[中止记录](../../workdirs/stream-qwen-hierarchy-20261215-r1/superseded.txt)。两窗提高至 160 后用相同输入重新检查，保留另外两窗的完整输出。四窗均可解析，合并为 [37 个场景](../../workdirs/stream-qwen-vl-preflight-20261215-r1/long/memory.json)，[23 题中 11 题取帧改变](../../workdirs/stream-qwen-vl-preflight-20261215-r1/long/routes.json)。前两窗切分密集，后两窗稀疏，未验证边界质量。该检查只有旧描述，无新实体提及。

[GPU 小规模验证](../../workdirs/stream-qwen-smoke-20261215-r1/8NHmfpkxTSw/sealed.json)在物理 GPU0 按层卸载，使用正式采样中的一段 20 帧。原 112 token 上限截断了实体部分，按规则保留原文、实体留空。单段还触发了示例中的非法边界 3。相同图像与输入 token 在 CPU 用 192 上限重新生成，[输出可解析，含两条提及](../../workdirs/stream-qwen-vl-preflight-20261215-r1/long/clip.output.json)。设备不同，不能据此保证正式批次均能成功。第二版队列在显存分配前撤回，[原因](../../workdirs/stream-qwen-hierarchy-20261215-r2/superseded.txt)。第三版去除边界示例，单片段直接取唯一合法划分。

## 后台作业与复核

唯一正式运行根为 [stream-qwen-hierarchy-20261215-r4](../../workdirs/stream-qwen-hierarchy-20261215-r4/design.json)。使用 tmux 会话 script_qwen_hierarchy_r4，运行阶段和日志见 [stages.log](../../workdirs/stream-qwen-hierarchy-20261215-r4/stages.log)、[队列状态](../../workdirs/stream-qwen-hierarchy-20261215-r4/control/queue_status.json)。启动时只申请 GPU0、1，建库需要单卡共享额度 22528 MiB，建库完成释放租约，CPU 准备检索后读者再申请 14336 MiB。队列内无定时重复任务。按 writer、prepare、answer、score 顺序执行，任一阶段失败停下并保留日志。最终 report.json 与 cases.json 只有读者全部完成且逐题校验通过才生成。不要根据早期预检或排队状态宣布问答成绩。

在项目根执行以下命令查看进度和准备完成后的逐题证据。UID 例子来自开发题。读取历史输入无需打分。

```bash
p=/mnt/ssd2/hli/work/miniconda3/envs/vts/bin/python
d=workdirs/stream-qwen-hierarchy-20261215-r4
"$p" script/inspect_qwen_memory.py "$d"
(cd "$d" && sha256sum --quiet -c writer.sha)
if test -f "$d/plan.json"; then
    "$p" script/inspect_qwen_memory.py "$d" --uid 1851
fi
```

独立复现入口为 `bash script/qwen_hierarchy.sh 新目录`，依赖原先的模型、采样表、逐秒特征、历史 M 读者和视频包。目录必须全新，未自动覆盖或删除失败输出。不要和已有同协议任务重复启动。原始模型生成记录和图像哈希位于各视频目录，完整问题、选项、分数和取舍见 plan.json 及 qa/raw。局部实体提及仅用作排序特征，不能当作跨片段相同实例。

## 去除示例后的预检与当前状态

15:51 新加坡时间。相同历史片段、相同四窗，只移除示例中的具体切点并明确输出约束。7B 输出全部可解析，但 82 个片段只合并了一处，得到 [81 个场景](../../workdirs/stream-qwen-vl-preflight-20261215-r1/no_example/memory.json)，[23 题仅 3 题改变取帧](../../workdirs/stream-qwen-vl-preflight-20261215-r1/no_example/routes.json)。模型可能过度切分，需在正式结果中同时看实际合并数、无效窗口数、F 与 H 取帧不同的题数和准确率。若场景很少合并，即使 H 获益也无法单独归因于场景结构。上述测试并非 276 题主实验，未取问答准确率。

正式 r4 已冻结并等待 GPU0 或 GPU1 的共享显存。两次更早的排队配置均未执行正式建库。通过 10 项新单测及 15 项已有场景、提示与调度测试。此前全量 47.13% 仍为历史分流结果。

15:59 新加坡时间。检查 r3 冻结副本时发现建库状态更新引用未定义的 key，答题校验缺少 math 导入。核实该任务尚未取到租约、没有建库输出后主动终止该等待进程，保留 [r3 日志](../../workdirs/stream-qwen-hierarchy-20261215-r3/stages.log)。修复两处引用并用模拟模型测试两段观察、场景划分和输出签名。r4 已重新冻结，design.json 和 banks.json 与 r3 逐字节相同。旧检索观察进程已退出，新观察进程指向 r4。
