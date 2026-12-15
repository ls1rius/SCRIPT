# 2026-12-13 晚间续跑与自动记录试验

已在服务器 tmux 中启动。只需查看[实时进度](../../workdirs/online-progress-20261213-r2/STATUS.md)和[任务清单](../../workdirs/online-progress-20261213-r2/jobs.json)，勿重启旧目录。每个新根目录有 start.sh 和 run.log，分片下有 control/queue_status.json、control/worker.log。各任务经共享显存租约调度，完成后自动统计。原[阶段归档](Online_Memory_Stage_2026-12-13.md)保留。

- TwinPast、LVBench 组合、逐图核对的原始输出分别有 691、690、263 条。新目录依次为 r2、r2、r3。各任务先重算开头两条，除耗时外严格一致才导入校验过哈希的旧输出。看板显示本轮目录计数，排队中的 0 并不代表历史结果丢失。见[续跑工具](../../script/resume_memory.py)。
- 32B reciprocal 和 missed-large 均用 r2，分别 142、298 个输入，单卡租约 71680 MiB。已完成的 7B reciprocal 不重跑。
- [自动记录方案](../../workdirs/online-slot-notes-20261213-r1/design.json)由 ov-slot-notes 等待 TwinPast 获卡后申请租约。12 个视频，共 2304 个槽，进度按图计。每槽在原 JPEG 与检索键间的空白处保存 4 个长度字节与 UTF-8 场景、主体、动作或状态、可见文字。容量不足则截断或留空。只对最终存活的图像重放，尚未测量完整在线写入成本。见[提取及评估](../../script/run_slot_notes.py)和[编码及检索](../../script_core/slot_notes.py)。
- 设计固定后做了空记录检查。158 题中 K 的 16 图命中 54 题，192 图中有参考画面的共 96 题。重点分析 42 题能否补回、原 54 题丢多少，再看循环错位和去可见文字的对照。另 62 题无时段内留图，需研究写入或淘汰。这里只测参考时段命中，不能推断问答提升。自动记录如有净增益，下一步固定预算比较同一读者的问答，并在其余视频复核。
- 46 项相关测试通过。广泛发现测试时有旧模块导入错误（scene_memory 缺少 validate_matches），与本轮定向测试分开记录。
