# Franka Panda 版：mass-spring Clawhauser 挂杆的 SIMPACT 与 Genesis 迁移

把 `../simpact` 里的 SIMPACT 挂杆任务换成 7 自由度的 Franka Panda 来跑，目的是减少 AIRBOT 上的 IK 拒绝。物体模型是 PhysTwin 标定出来的 mass-spring Clawhauser。Newton 里成功的计划，再用 `../transfer` 的思路搬到 Genesis 全 FEM 真值上回放。

## 物体参数从哪来

`results/campaign/selected_parameters.json` 记录了这次用的参数：

- **标定得到、原样使用的**：弹簧刚度、阻尼、静止长度、空气阻力。
  - 来源是官方 PhysTwin 的拟合结果 `calibration-v4/phystwin/official`，第 199 个 epoch，用的是 `calibration-2-tail-swing` 片段，平均误差 1.24 mm。
  - 拟合代码在 `hanson/usb-hub-guanxiong` 分支的 `examples/validation/calibration`（`run_phystwin.py` 等）。
  - Clawhauser 的 profile 在 `../calibration/profile-v4.json`。
  - 运行时由 `../calibration/run_phystwin_hang.py` 的 `transfer` 读入 `best_model.npz`，并把 checkpoint 的 SHA-256 写进 provenance。
- **`simpact/ms_patch.py` 改了两处**，弹簧本身不动：
  1. **各部件质量**：总质量不变，按 Genesis GT 的部件质量比例重新分给尾巴、身体和挂环。PhysTwin 每个粒子质量相同，结果 1.9 g 的挂环会算成 23 g。
     - **注意**：这里用的是 GT 的信息，不是标定出来的。
  2. **接触半径**：每个粒子取到最近 3 个粒子平均距离的一半，限制在 1.5–5 mm。原来借用的 1.5 mm 会让杆和手指从粒子之间的缝里穿过去。
- **夹爪**：每指 20 N，和 AIRBOT 场景一样，让机械臂成为两种 embodiment 之间唯一的变量。

## 文件

本目录是整理过的版本，路径相对于本仓库，用到的共用代码都在 `../simpact`。pod 上原样跑过的脚本另见 `../experiments/ms-panda/`。对应的 hybrid 版本见 `../hybrid_panda/`。

- **`simpact/`**：Panda 版的 SIMPACT。共用的挂杆代码（`hanging_models.py`、`select_parameters.py`、`summarize.py`、`run_campaign.sh`）都在 `../simpact`。
  - `arm_gripper_panda.py`：Panda 加 Franka hand，接口和 AIRBOT 的 `arm_gripper` 一样，可以直接替换。拷自 hybrid-v5 的 `simpact-panda`。
  - `ms_patch.py`：把 Panda 装进 `sys.modules["arm_gripper"]`，并加上上面两处模型修正。
  - `worker.py`：planner 的 worker。几何上下文给的是 Panda 的手（指垫、手掌、安装位姿）。
  - `transfer_record.py`：按计划在 Newton 里重新执行并录下来，供 Genesis 回放用。
  - `plan.py`、`prompts/`：动作空间改成 Panda 实测 IK 范围后的提示词。
  - `launch.sh`：调用 `../simpact/run_campaign.sh`，用 `CAMPAIGN_DIR` 指向本目录，用 `FIRSTS` 把 trial 分到两台 pod 上。
- **`transfer/`**
  - `genesis_replay_panda.py`：在 Genesis 里回放 Newton 的 9 个关节目标。
    - 玩具是 GT 全 FEM（`../workcell.json` 的 part override）。
    - 手指接触用指模型的凸包加指垫盒，和 Newton 一致。
    - 有效性检查：出现 min J ≤ 0、非有限状态或接触溢出就停下。
    - `--diagnostic-continue`：遇到单元翻转只记录、继续跑，结果标为 invalid；非有限状态和接触溢出仍然会停。
  - `render_replay_panda.py`：渲染 `replay.mp4` 和 `sheet.png`。会先生成去掉碰撞几何的 `panda_render.xml`（不入库）。
  - `pod/`：pod A 上实际跑的脚本，路径写死为 `/workspace/diagen/clawhauser-task`，仓库位于 `$T/genesis`。
- **`results/`**
  - `campaign/`：5 个 trial 的 `result.json` 和本次用的参数。
  - `t4a10/`：成功计划（trial-4 attempt_010）的 `plan.json`、`task.json`、SIMPACT rollout、confirmation、Newton 重录结果、`scene.json`，以及 Genesis 诊断回放的 `result.json`。

## 结果

### SIMPACT（Newton mass-spring，Panda，Codex gpt-6-sol，5 个 trial）

| trial | 规划阶段 rollout（完成/拒绝） | 规划成功 | confirmation |
| --- | --- | --- | --- |
| 1 | 13 / 0 | 否 | — |
| 2 | 11 / 2 | 否 | — |
| 3 | 13 / 0 | 否 | — |
| 4 | 11 / 0 | **是**（attempt_010） | 失败：placed 没过，最小穿入 5.1 mm，门槛 10 mm |
| 5 | 13 / 0 | 否 | — |

- 63 次规划阶段 rollout 中只有 2 次被 IK 拒绝。
- attempt_010 是抓尾巴的计划：下探 → 夹住（开口 26.5 mm）→ 抬起 0.37 m → 绕 x 转 −90° → 沿 +y 穿杆 → 放下 → 松开 → 撤手。
- 这条计划一共执行了 3 次：
  - 3 次都挂上了杆；
  - 2 次通过全部门槛（SIMPACT 原始执行和 Newton 重录）；
  - 重录时穿入 22 mm，挂环 x 偏差 0.88 mm。

### Genesis 回放（同一组关节指令）

- **默认有效性检查下**，5 种设置都在 t≈9.1 s 停下（第 548–552 帧，刚开始抬升）：
  - 默认；
  - 每指力上限 10 N；
  - 每指力上限 3 N；
  - 子步 24；
  - finger kp 1600。

  每次停下的原因都是两指之间同一个尾巴四面体翻转。
- **`--diagnostic-continue` 跑完全部 1798 帧**（`results/t4a10/genesis_diagnostic_result.json`）：
  - 玩具被提起 0.26 m；
  - 但挂环没有穿过杆，绕杆圈数为 0，松手后掉回桌面；
  - 共 474 个子步含翻转单元，min J 到 −1.67，**所以这次结果物理上无效**。
- **两边的差别**：在 Newton 里，mass-spring 的尾巴像悬臂一样把整个身体横着端起来；在 Genesis 里，GT 的尾巴在指垫边缘弯折塌掉，身体垂下来，挂环停在杆端下方。

**注意，GT 材料不一致**：上面的 Genesis 回放是在 pod 上 hanson-genesis 的旧副本里跑的，用的是那份 `workcell.json`：尾巴 50 kPa、身体 200 kPa、挂环 5 MPa（见回放输出的 `evaluator/material.npz`）。本分支现在的 `../workcell.json` 是尾巴 75 kPa、身体 300 kPa，也就是录标定视频时用的 GT。所以这次回放的 GT 比标定对象更软。现在的 `genesis_replay_panda.py` 读的是本分支的 `../workcell.json`，重跑会用 75/300 kPa，结果可能不同。

## 复现（pod A）

```bash
T=/workspace/diagen/clawhauser-task; P=$T/genesis/examples/validation/clawhauser/panda
$P/simpact/launch.sh "1 2"                          # SIMPACT; pod B 上用 "3"
$P/transfer/pod/chain_t4a10.sh                      # Newton 重录 + Genesis 回放（默认有效性检查）
GENESIS_RUN=t4a10-diag $P/transfer/pod/chain_t4a10.sh --diagnostic-continue
$P/transfer/pod/render_compare.sh t4a10-diag t4a10  # Genesis 渲染 + Newton | Genesis 并排视频
```
