# 不看人工标注，逐张重读在线视觉记忆

[设计](lvbench_manifest/frame_relevance_design.json) · [模型运行](../../script/run_frame_relevance.py) · [融合与对照](../../script_core/frame_relevance.py) · [评估](../../script/report_frame_relevance.py) · [测试](../../tests/test_frame_relevance.py) · [状态](../../workdirs/online-progress-20261213/STATUS.md)

2026-12-13，新加坡时间。动机来自[补入单张图的离线诊断](Online_Index_Route_2026-12-13.md)。使用同一 192 槽 K 记忆，仅输入题干与单张已存图像。7B 每次回答该帧是否含有有助于回答问题的证据。用 Yes 减 No 的字母前向分数，和原 CLIP 分数分别在 192 张图上标准化后相加。按分数最高取 16 张，同分优先早帧。无训练，无答案选项或时间标注。每张图都需重新进入模型，因此成本明显高于按索引查询。

共 82 个视频的 1,096 道无显式分秒题，合计 210,432 次单图判断。每个序列图像占 84 个视觉 token，每个问题为 16,128 个视觉 token，最终问答另计。不同问题复用同一视频的临时像素预处理，模型隐藏状态不复用。主比较对 1,089 道有标注题的命中率按源视频聚类，95% 区间下限和精确双侧 p 值同时通过才启动这一方法的作答实验。前 32 和 64 候选的重排仍使用全体计算的标准化量，不能把它们当作已经节省扫描开销的实现。

首轮因缓存名未标明索引格式而触发[读取检查](../../workdirs/online-frame-relevance-20261213-r1/7b/control/worker.log)，尚未给任何图像打分。第二轮修正名称，准备阶段解码全部 82 个缓存，检查首批重复和逆序输入的一致性。[模型校验](../../workdirs/online-frame-relevance-20261213-r2/7b/shards/s0/gate.json)通过。统计脚本的 --check 只检查输入、输出格式和排序锚点，不报告部分准确率。
