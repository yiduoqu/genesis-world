# Clawhauser 实验脚本（pod 上实际跑过的版本）

这里是 Clawhauser 标定、SIMPACT 规划和 Genesis 转移过程中，在 RunPod 两台 pod 上写过、跑过的驱动脚本和诊断脚本，原样收录。

- 路径都写死成 pod 的布局 `/workspace/diagen/clawhauser-task`：
  - `genesis/` 是本分支的 checkout；
  - `hanson-genesis/` 是 `hanson/usb-hub-guanxiong`（0204e5b）的 checkout；
  - `simpact/part-aware-sim-control/` 是 `clawhauser-simpact`（29bc158）的 checkout。
- 整理好、可复用的入口在上一级目录：`../calibration/`、`../simpact/`、`../transfer/`。这里留的是它们背后的运行记录，以及排查问题用的脚本。
- 同名文件以 pod A 的版本为准；只在 pod B 上有的文件也一并收进来了。

## 标定（三个模型都用 `hanson/usb-hub-guanxiong` 里通用流程的官方驱动，没有修改）

| 文件 | 内容 |
| --- | --- |
| `diag/setup_calibration_envs.sh`、`setup_phystwin_env.sh`、`setup_sim_env.sh`、`rebuild_pod.sh` | 每个 baseline 一个 Python 环境，以及重建 pod |
| `diag/rebuild_and_fit.sh`、`fits_s1_prepare.sh`、`prepare_v2.sh` | 在 GT 录像上跑 `prepare_data` / `prepare_contact`，然后启动三个拟合 |
| `diag/mpm_chain*.sh`（v4 为最终版） | MPM：先用 `run_empm.py` 在模量种子上做 bracket 并跑 CMA-ES，再用 `fit_empm_offline.py` 精拟合，最后跑杆任务 |
| `diag/phystwin_chain*.sh`（v4 为最终版）、`fit_phystwin_*.sh` | mass-spring：`run_phystwin.py`，按 PhysTwin 自己的迭代次数 |
| `diag/fit_newton_s1.sh`、`hybrid-v5/fit_official_v4.sh` | hybrid：`fit_newton.py`，用 v4 的 GT 录像 |
| `diag/fit_empm_offline_soft.sh` | 离线 EMPM 拟合，可以换初值或帧数 |
| `hybrid-v5/export_variant.py`、`make_compat_fit.py`、`fit2d.py` | hybrid 的分部位模量（尾巴和身体分开）变体和双模量拟合 |
| `usb-hub-handoff/run_spring.py` | 交付资产的回放，以及三段视频的刚度搜索 |

## 用拟合参数跑固定动作挂杆

| 文件 | 内容 |
| --- | --- |
| `diag/run_hang_fixed.sh`、`run_finalA.sh`、`phystwin_hang.sh`、`run_empm_hang_grip.py` | 用拟合出来的 mass-spring 或 MPM 跑杆任务 |
| `diag/hang_ms*.py`、`hang_reaim.py`、`run_ms*.sh`、`run_reaim.sh` | mass-spring 挂杆的诊断：闭环重新瞄准、分段穿杆（仅诊断，不属于固定协议） |
| `overnight-v4/` | 这一轮的说明：`README.md`，`FIXED.md`（mass-spring 模型修正），`REAIM.md`，`SUMMARY.md` 和 `IK_WRIST_FIX.md`（SIMPACT 的手腕可达范围修正） |

## SIMPACT 的变体和排查

| 文件 | 内容 |
| --- | --- |
| `diag/setup_simpact.sh`、`simpact_smoke.sh`、`hybrid_plan_smoke.sh`、`hybrid_line_dryrun.sh` | 规划器环境，以及冒烟测试 |
| `diag/ik_*.py`、`ikcheck/`、`jointjump.py`、`attitude.py` | IK 和手腕可达范围的排查 |
| `diag/blowup*.py`、`mssum.py`、`rollsum.py` | mass-spring 发散（nonfinite）的排查，以及 rollout 汇总 |
| `diag/hole*.py`、`slidetrace.py`、`tailpads.py`、`sag_compare.py`、`hang_deformation.py` | 孔的几何、穿杆轨迹、垂坠和变形对比 |
| `hybrid-v5/simpact-panda/`、`hybrid-v5/panda/` | hybrid 换成 Franka Panda 的 SIMPACT campaign（v5），以及 Panda 场景的探针 |
| `ms-panda/simpact-panda/` | mass-spring 加 Panda 的 campaign，带 `FIXED.md` 里的模型修正（`ms_patch.py`） |
| `hybrid-v5/transfer/` | Panda 版的 Newton → Genesis 回放和渲染 |
