# GPU3 时间窗落地核查 · 2026-12-14 22:00–22:10（新加坡时间）

规则：物理 GPU3 只在 0:00–11:59 接收新任务，12 点以后新任务只用 GPU0、1，GPU2 不用。已在 GPU3 上的任务跑完即可（用户 21:47 通知，见 [AGENTS.md](../../AGENTS.md)）。主源码已由另一会话改好：`script/gpu_queue.py` 新增 `window_gpus()`，`acquire_exclusive` 和 `script/gpu_shared_queue.py` 的 `acquire` 每轮轮询都会重新过滤候选卡。改前备份见 `/mnt/ssd2/hli/work/workdirs/MedAgent/maintenance/gpu3-window-20261214/VideoAgent/`。

## 1. 三个旧 supervise

| 运行根 | 22:01 核查状态 | 处理 |
|---|---|---|
| stream-event-anchor-20261214-r1（PID 1101971） | `queue_status` 为 complete（22:00:24），进程已退出 | 无需重启 |
| stream-holdout-replay-20261214-r1（PID 1350077） | `queue_status` 为 complete（22:00:09），进程已退出 | 无需重启 |
| stream-gap-locate-20261214-r1（PID 1384563） | 22:01:06 由冻结旧代码取得 **GPU3** 租约，worker PID 1478157 正在运行，进度 9/480 | **不重启，留在 GPU3 跑完** |

gap-locate 不重启的依据：冻结的 `reader.supervise`（runtime/script/run_reader_32b.py）只申请一次租约（`GPU_COUNT=1`），然后用一个 worker 跑完全部题目，不会重试或再选卡，所以之后不会再往 GPU3 放新任务。它在规则生效后才被放到 GPU3，严格说违反了规则，但已经在跑，属于“已在 GPU3 上的任务可以跑完”。这个 supervise 也无法原地续跑（`control/` 已存在时会拒绝启动），重启就要另建运行根并丢掉已完成的进度。GPU0、1 当时分别占用 92 GB 和 97 GB，迁过去也要长时间排队。

## 2. 后续脚本

| 脚本 | 会起的 GPU 任务 | 选卡代码来源 | 结论 |
|---|---|---|---|
| stream-gap-locate-20261214-r1/finish.sh | 无（`CUDA_VISIBLE_DEVICES=''`） | — | 不涉及 |
| stream-event-anchor-20261214-r1/finish.sh | 无（`CUDA_VISIBLE_DEVICES=''`） | — | 不涉及 |
| stream-holdout-replay-20261214-r1/after_capture.sh | keys supervise | — | 已执行完，不再启动 |
| stream-videomme-manifest-20261214-r1/after_capture.sh（tmux stream-videomme-keys） | `script/cache_tape_keys.py supervise --gpu 013` | 主源码 `script.gpu_queue`，调用时才新起 Python | 走新逻辑 |
| stream-videomme-replay-20261214-r1/chain.sh（tmux stream-videomme-replay） | phase1 `7b/runtime/script/run_stream_probe.py supervise --gpu 013` | `prepare1` 调用 `freeze()`，届时把主源码 script/ 整个拷进 7b/runtime（7b/ 在 22:05 尚未生成） | 走新逻辑 |
| stream-videomme-replay-20261214-r1/finish.sh（tmux stream-videomme-finish） | phase2 supervise（仅当定位实验选中的方式不是 M） | `prepare2` 同样经 `freeze()` 拷贝主源码 | 走新逻辑 |

所以这几条链不用改脚本，也不用重启。注意：bash 是边读边执行脚本的，在跑的 .sh 不要原地修改。

已经冻结的旧 runtime 都不带时间窗。今后谁要直接重跑某个旧运行根的 `runtime/.../supervise`，需要用独立启动包装器先在进程内给冻结的 `gpu_queue` 补上 `window_gpus` 过滤，或者另建运行根重新冻结。

## 3. 未覆盖项

- `script/run_caption_32b.py` 直接用 `preferences()` 加 `inventory()` 自己选卡，不经过 `acquire`，所以没有时间窗。今后用它时要先补上时间窗过滤，或改为走 `acquire`。
- 别的项目（MedAgent TRIM 的 launch-chain.sh 等）不在本次范围内，也没有动。

## 4. 测试

window_gpus 依赖时间，导致 `tests/test_gpu_queue.py` 里四卡模拟的 4 条测试在 12 点以后失败。现已在该测试类上固定 `window_gpus` 返回四卡，另加两条测试：0、11、12、23 点的候选集；22 点时 `acquire_exclusive` 的监视列表只有 0、1。复现命令如下，结果 9/9 通过：

```
CUDA_VISIBLE_DEVICES='' /mnt/ssd2/hli/work/miniconda3/envs/vts/bin/python -m unittest tests.test_gpu_queue
```

## 5. 22:05 按用户要求腾空 GPU3

用户指示“3 号卡先空回去”。22:05:43 对按缺口定位的 worker（PID 1478157）发 SIGTERM。没有直接停 supervise，因为先停 supervise 会让 worker 成为孤儿进程继续占卡。worker 退出后，supervise（PID 1384563）按冻结逻辑写入 `7b/control/failure.json`，`queue_status` 变为 failed（`worker exited -15`），然后释放共享租约。复核结果：租约表里已没有 1384563，GPU3 上不再有本项目进程。剩下的 9.3 GB 来自 DiCtrl 项目的 PID 1410339，不在本项目范围内，没有动。

- 已保留结果：progress 记为 142/480 完成，`7b/shards/s0/` 里有 141 个逐题文件，另有 anchor.json、gate.json、progress.json。停止前的状态副本在运行根的 `status_before_gpu3_stop.json`。运行根没有删除任何东西。
- 下游连锁：tmux stream-gap-locate 会话结束后，stream-gap-locate-20261214-r1/finish.sh 已退出，没有报告。Video-MME 的 finish.sh 仍会等第一阶段的 `phase1-complete`，之后会因定位报告会话不在而输出 `locate-report-missing` 并退出。所以 **Video-MME 第二阶段不会自动启动**，第一阶段 chain.sh 不受影响。
- 补跑：原运行根的 `control/` 已存在，冻结 supervise 会拒绝再次启动。补跑剩下的 338 题时，要另建运行根并重新冻结（带上新的选卡逻辑）。先按题号核对已有 141 题是否完整、有没有重复，再只补缺失题，合并前核对共同输入。补跑完成并出定位报告后，再手动接上 Video-MME 第二阶段。

## 6. 22:12 用 GPU0、1 补跑剩下的 338 题

用户 22:10 指示：剩下的 338 题用 GPU0、1 补跑。

- 新运行根是 `workdirs/stream-gap-locate-20261214-r2`，由 [resume_stream_probe.py](../../script/resume_stream_probe.py) 生成。它和 `resume_memory.py` 走同一套 lv_coupling 协议，另外允许 SIGTERM 中断的状态。r1 没有任何改动。r2 复制了 r1 顶层的输入，`design.json` 和 `plans.json` 哈希相同，并原样复制了 `7b/`（不含 control 和 shards），冻结代码没改。`7b/resume.json` 记录：142 题按哈希导入，缺 338 题。两道核对题 `anchor` 和 `2243` 要在新卡上重算，结果必须与 GPU3 上的旧输出逐项一致（耗时除外），否则 worker 报 `Replay mismatch` 并停下。首题仍做 anchor 参考值和重复前向的门控（delta ≤ 0.05）。
- 选卡：r2 顶层的 `launch_gpu01.py` 是独立启动包装器，在进程内把 `gpu_queue.preferences` 限制为 GPU 0、1，然后原样运行冻结的 `run_stream_probe.py supervise --gpu 013`。凌晨 GPU3 开窗后也不会被选。22:12 的 `queue_status` 里，`watched_gpu_indices` 为 `["0","1"]`，状态是等待租约（GPU0 空闲 3.6 GB，GPU1 空闲 0.3 GB，需要约 28 GB）。
- 串联：tmux `stream-gap-locate-r2` 运行 `r2/start.sh`，依次做 design.sha 校验、读者、`report_gap_locate.py r2`，产出 `r2/report.json`。哈希与 r1 的 design.sha 一致。
- **Video-MME 第二阶段**：`finish_videomme_replay.py` 写死了 `LOCATE = workdirs/stream-gap-locate-20261214-r1`，并且被 `finish.sha` 锁定。tmux stream-videomme-finish 等第一阶段完成后，会因为 r1 的报告会话不在而退出。r2 出报告后，第二阶段要另起一个包装器，在进程内把 LOCATE 指向 r2，保留原脚本和哈希；或者另建一个冻结副本再接上。

## 7. 22:3x 时间窗推迟到 2026-12-16 生效

用户指示：“gpu3 的 0-12 点限制从 16 号开始生效”。

- `script/gpu_queue.py` 新增 `WINDOW_START = (2026, 12, 16)`。本地日期早于该日时，`window_gpus()` 全天返回 GPU 0、1、3；从 16 日 0:00 起，恢复 0–12 点开窗规则。`AGENTS.md` 对应条款已同步修改。
- 测试：原有时间窗测试改用 12-16 的日期，另加一条生效日测试（14 日 22 点、15 日 23 点含 GPU3；16 日 0 点含 GPU3，16 日 12 点不含 GPU3）。`tests.test_gpu_queue` 10/10 通过。
- 已在跑的调度器在启动时已加载旧版 `gpu_queue`，仍按旧规则在 12 点后排除 GPU3，需要重启才能用新规则。这样只会更保守，不会越权。
- r2 补跑（`stream-gap-locate-20261214-r2`）的 `launch_gpu01.py` 按用户 22:10 的明确指示限制为 GPU 0、1，本次没有改动。

## 8. 更正：16 日之前 GPU3 完全不用

用户随后更正：“在那之前 gpu3 完全不用”。第 7 节里“16 日前全天可用”的做法作废。

- `window_gpus()` 在本地日期早于 `WINDOW_START`（2026-12-16）时只返回 GPU 0、1；从 16 日起恢复 0–12 点开窗。`AGENTS.md` 已同步。
- 测试按新规则重写：14 日 3 点和 22 点、15 日 0 点和 11 点都不含 GPU3；16 日 0 点和 11 点含 GPU3；16 日 12 点不含。
- 旧版代码在 15 日 0–12 点会选 GPU3，所以在跑的调度器要重启或包一层限制，才能保证 15 日上午不进 GPU3。另外，`runtime/` 里冻结的旧副本完全没有时间窗，16 日前重跑时必须用包装器限制为 GPU 0、1。
- 在跑任务核查（22:33）：
  - r2 补跑：`launch_gpu01.py` 已限定 GPU 0、1，安全。
  - Video-MME 第一阶段：chain.sh 还在等 keys，之后 `prepare1` 用 `run_key8.freeze` 从当前 `script/` 复制运行时，会带上有日期的规则，安全。
  - Video-MME 第二阶段：finish.sh 会因定位报告会话不在而退出（见第 6 节），不会启动 GPU 任务。
  - Video-MME keys（`cache_tape_keys.py supervise`，PID 1512930，22:21 启动）加载的是不带日期的旧规则，15 日 0 点后会把 GPU3 纳入候选。处理时它还在 `waiting_for_gpu`，没有租约、没有 worker，`keys/` 也不存在。处理步骤：先把原 tmux 会话改名为 `stream-videomme-keys-old`，再用同名会话 `stream-videomme-keys` 运行 [keys_restart.sh](../../workdirs/stream-videomme-manifest-20261214-r1/keys_restart.sh)，然后对 1512930 发 SIGTERM。这样 chain.sh 的 has-session 检查不会出现空档。新脚本等旧进程退出后，把旧 `keys_control` 归档为 `keys_control.superseded-20261214-223327`（内含旧进程退出时写的 failed 状态），再以新代码重启 supervise。新控制进程 PID 1527875，`watched_gpu_indices` 为 `["0","1"]`。重启前的状态副本在 `queue_status_before_restart.json`。成功后仍向 `after_capture.log` 写入 `keys-complete`。
- GPU3 上现有的 65 GB 进程（PID 1502193）属于用户 lzk 的 efficient_agent 项目，不在本项目范围内，没有动。

## 9. 12-15 00:29 用户要求盯 GPU0、1，能跑就跑

- 状态（00:28）：keys 在 23:31 完成。Video-MME 第一阶段在 GPU1 上跑，进度 801/882，PID 1734842，占约 17.5 GB。r2 补跑等 GPU 0、1，需要 31 744 MiB，当时 GPU0 有效空闲 16.6 GB，GPU1 已被第一阶段的租约占满。第一阶段结束、释放 GPU1 后，r2 的 acquire 会自动接上，不用手动启动。
- 接上第二阶段：tmux `stream-videomme-finish-r2` 运行 `workdirs/stream-videomme-replay-20261214-r1/finish_r2.sh`。它先等 `phase1-complete`，再等 r2 的 `report-complete` 和 `report.json`。之后校验 design.sha 和 finish.sha，用 `finish_r2.py prepare2` 在进程内把 `LOCATE` 指向 r2（锁定脚本和哈希都不改）。如果生成了 phase2，再用 `finish_r2.py supervise2` 跑冻结的 supervise，选卡限定 GPU 0、1。最后跑原 `report`，日志写到 `finish_r2.log`。原 finish.sh 等第一阶段完成后，会因 r1 没有报告而退出，不会和新链冲突。
- 01:00 复查：Video-MME 第一阶段在 00:33 完成（882/882，chain.log 有 `phase1-complete`）。原 finish.sh 按预期以 `locate-report-missing` 退出，`finish_r2.sh` 继续等 r2 的报告。GPU1 腾出后，00:33:07 被本机用户另一项目的 `cdd_stage3_generate`（PID 1822289，21.6 GB）占用；GPU0 在 00:43 又多了一个 diaggym 服务进程（PID 1834004，16 GB）。r2 的有效空闲：GPU0 17.4 GB、GPU1 10.6 GB，都低于租约 31 744 MiB。r1 实测峰值 16 190 MiB（torch 已分配），加上 CUDA 上下文后 GPU0 也几乎没有余量。不抢停其他项目，也不调低租约，继续由 acquire 自动轮询。
- 01:31 复查：r2 的 acquire 在 01:11 取得 GPU1 租约（当时 MedAgent 的 vLLM 服务 PID 3640314/3640315 已退出），worker PID 1955082 在 GPU1 上运行。anchor 门控 delta 0.0。两道核对题在新卡上按哈希重放，没有出现 `Replay mismatch`，日志无异常。进度 387/480（含导入的 142 题），峰值 16 230 MiB，按当前速度约 10 分钟跑完。`finish_r2.sh` 继续等 r2 的报告，之后自动接第二阶段。
- 02:02 复查，全部完成，停止复查：
  - r2 在 01:38:53 完成（queue_status 为 `complete`）。逐题文件与 `queries.json` 一一对应：479 道正式题加 anchor，无缺失、无重复。`report.json`（sha256 `df82c864…`）的 `complete=true`，`selection.chosen=M`，`targeting_supported=false`。相对 M 的净差为 K +3.83、C −4.67、R −1.5，最好的 K 也不显著。
  - Video-MME：`finish_r2.sh` 改读 r2 的报告后，`phase2_choice.json` 为 chosen M、triggers 277。选 M 时不生成 phase2，所以没有第二阶段的 GPU 任务。`report.json` 的 `complete=true`，共 881 题、295 个视频，H1 和 H2 都没有通过（Holm p=0.275）。`finish_r2.log` 以 `videomme-report-complete` 结束。
  - 本项目在 GPU 0、1 上没有排队或在跑的任务，stream-* tmux 会话都已正常退出。
