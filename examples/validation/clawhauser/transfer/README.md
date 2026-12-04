# 把 Newton SIMPACT 的计划搬到 Genesis（全 FEM 真值）里回放

参考：Hanson 的 `hanson/usb-simpact-transfer`。思路一样：planner 在 Newton（这里是 MPM 表示）里规划并执行，然后把同一份计划放到 Genesis 的 ground-truth 模型里再跑一次，看 Newton 里的失败是表示带来的，还是计划本身有问题。Genesis 用的是合并后的 `hanson/usb-hub-guanxiong`（0204e5b）。

## 流程

1. **Newton 重录**：`transfer_record.py`，在 pod A 上由 `record_newton.sh MODEL PLAN OUT` 调用。
   - 对 SIMPACT worker 加了钩子，worker 本身和物理都不改，只是把执行过程原样录下来。
   - `transfer/commands.npz`：每个 60 Hz 控制帧的指令 TCP 位姿和指令半开口，外加实测的关节、TCP 和指垫角点。
   - `transfer/scene.json`：杆、立柱、桌面、机械臂底座、玩具摆放、相机，以及孔轮廓的顶点组。
   - `transfer/source_mesh.npz`：Newton 摆放的源四面体网格，Genesis 端用它核对是同一个玩具。
2. **Genesis 回放**：`genesis_replay.py`，在 pod A 上由 `replay_genesis.sh NEWTON_RUN OUT` 调用。
   - **玩具**：FEM linear_corotated 加异质材料，读 `../workcell.json` 的 part override。摆放平移和 Newton 一致，相对桌面高度也与 GT 录像一致（0.0377 m）。
     - **注意**：下面报告的 t2a2 和 t1a1 回放是在 pod 上 hanson-genesis 里的旧副本跑的，那份 `workcell.json` 是尾巴 50 kPa、身体 200 kPa、环 5 MPa（密度 300），见各次输出的 `evaluator/material.npz`。
     - 本分支现在的 `workcell.json` 已是 75/300 kPa，也就是录 tail-swing、tail-lift 标定视频时用的 GT。所以用本分支重跑，得到的是更硬、与标定一致的 GT，结果可能与下表不同。
   - **接触和求解器**：Hanson USB 录制器的 `direct` + `archived` 配置（sparse_direct FEM，contact_schur SAP，archived patch law）。摩擦等 workcell 参数沿用 GT。
   - **场景**：桌面高 0.75 m；杆 r 6 mm、长 120 mm，立柱、弯头、底板都是固定刚体，摩擦 0.5；机械臂底座位姿与 Newton 相同。
   - **指令转换**：Newton 的 AIRBOT MJCF 和 play_g2 URDF 关节定义相同，但手不一样：
     - Newton 的指垫底面在 TCP 前方 20 mm；G2 楔形指尖在 link6 前方 251.5 mm；
     - 姿态关系是 `R_link6 = R_tool · [[0,1,0],[-1,0,0],[0,0,1]]`。

     每帧把 Newton 指令的"指尖中点 + 手的朝向"用 G2 的 IK 解出来，以 Newton 的关节角作初值。冒烟测试里位置误差 < 1e-9 m，关节角与 Newton 相差 < 0.02 rad。
   - **手指**：开口指令相同，G2 最大只能开 73.2 mm（Newton 是 80 mm）；每根手指限力 20 N，与 Newton 的 `GRASP_LIMIT_N` 一致。
   - **判定**：同一个 unified_geometric_v1 门槛，在 FEM 顶点上计算。条件是 lifted ≥ 30 mm、placed（绕杆圈数 ≥ 0.5，穿入 ≥ 10 mm）、released（G2 开口 ≥ 60 mm 且手指无接触）、supported（离桌 ≥ 20 mm）、settled、valid（有限且 min J > 0）。
3. **渲染**：`render_replay.py OUT`，用 Newton 的相机输出 `replay.mp4` 和 `sheet.png`。

## 结果（v4b MPM 计划，Newton 失败 → Genesis 回放）

| 计划 | Newton MPM | Genesis 全 FEM（50/200 kPa） |
| --- | --- | --- |
| trial-2 attempt_002（t2a2） | 失败：环与身体在连接处分离，lifted 4.8 mm | **成功**：lifted 77 mm，绕杆 1.0 圈，穿入 27–35 mm，松手后离桌 56 mm |
| trial-1 的最佳计划（t1a1） | 失败：lifted 5 mm，连接处撕开 | lifted 82 mm，placed、supported 都过；released 不过（撤手时张开的 G2 手指勾住了环） |

MPM 分辨率测试：同一 t2a2 计划只跑抓取和抬起，2.5 mm 网格（`pod/make_asset.py`、`pod/chain_v25.sh`）仍在环身连接处分离，所以不是网格太粗造成的。

## 文件

本目录：
- `genesis_replay.py`、`render_replay.py`：回放和渲染，需要 `hanson/usb-hub-guanxiong`（0204e5b）版本的 Genesis，环境由 `setup_venv_hanson.sh` 搭建。
- `../simpact/transfer_record.py`：Newton 重录。设了 `MPM_ASSET` 时换用另一分辨率的 MPM 玩具，只用于诊断。
- `inputs/`：回放用的计划和参数，包括 `t2a2-plan.json`、`t1a1-plan.json`、只含抓取和抬起的 `t2a2-lift-plan.json`，以及 `sel.json`（选定的标定参数）和 `task.json`。
- `pod/`：pod A 上实际跑的 shell 脚本和 `make_asset.py`，路径写死为 `/workspace/diagen/clawhauser-task`。

pod A 上的布局：
- pod A：`/workspace/diagen/clawhauser-task/transfer/`，脚本放在 `hanson-genesis/examples/validation/clawhauser/transfer/`。
- `pod/chain_t2a2.sh`：v4b trial-2 attempt_002 的完整链路，依次是 Newton 重录、Genesis 回放、渲染。
