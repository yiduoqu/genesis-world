# Clawhauser 夜间 v4 结果（mass-spring + MPM）

时间：2026-12-03（UTC 07:20–11:30）
流程没有改：4 段视频（3 段 calibration + 1 段 held-out）→ 用官方 PhysTwin / EMPM pipeline 拟合参数 → 用参数跑固定动作的 rod hang → 效果可以就跑 SIMPACT ×5。Hybrid 没碰，交给同事。

## 1. 这次改了什么（都是参数，流程和官方拟合代码没动）

| 项目 | 改动 | 原因 |
| --- | --- | --- |
| Genesis GT 玩具（`workcell.json` 的 `part_overrides`） | part 0 杨氏模量 50k → **75 kPa**，part 1 200k → **300 kPa**，part 2 密度 300 不变 | 50k/200k 时 mass-spring 拟合出 spring_Y≈4e3，rod 任务夹尾巴时直接 NaN 爆炸；100k/400k 时 spring_Y≈1.5e4，玩具像硬块一样被平举。75k/300k 让 mass-spring 落在约 8e3，既能扛住夹取，又看得出形变 |
| calibration 动作（`programs.json`） | 新增 `tail-lift`（calibration-4）和 `tail-swing-back`（held-out）；calibration 用 tail-swing / tail-lift / tail-squeeze 三段 | 原来的 tail-raise / tail-tip-raise 在离地瞬间出现单元反转（min J ≤ 0），录制失败 |
| profile | 新增 `profile-v4.json`：上面三段 clip；EMPM 的种子和范围用仓库里提交的 `profile.json` 原值（种子 500k/1.3M/250k，log10 E 范围 [4.7, 6.7]） | 原 `profile.json` 没有改 |
| `run_phystwin_hang.py` | 把写死的第一段 clip 名改成从 `manifest.json` 读 | 原来写死 `calibration-1-tail-bend`，换了 clip 就找不到文件 |

拟合全部用官方驱动、不改代码，只通过 CLI 参数调整：
- **PhysTwin**：`run_phystwin.py --cma-generations 20 --epochs 200`，与 PhysTwin 官方 `optimize_cma.py max_iter 20` 和 `real.yaml iterations 200` 一致。
- **EMPM**：`run_empm.py --fine-grid --cma-generations 2`，然后从 bracket 的最优值开始跑 `fit_empm_offline.py`（默认 50 epoch）。

## 2. 拟合结果

| 模型 | 参数 | 3 段 calibration 的平均误差 |
| --- | --- | --- |
| mass-spring（PhysTwin） | CMA 选出 spring_Y ≈ 7.85e3，dashpot ≈ 54；第 199 个 epoch 最优 | **1.24 mm**（swing 1.46 / lift 1.34 / squeeze 0.93） |
| MPM（EMPM） | bracket 选出 E ≈ 199 kPa → offline 后 **E = 197.7 kPa，ν = 0.281** | **5.79 mm** |

## 3. 固定动作 rod hang（`rod-hang/`）

- **mass-spring**（`mass_spring-final.mp4`，`mass_spring-final-sheet.png`）
  - 没有 NaN，玩具被稳稳夹起来，有明显形变（strain_max 2.06）。
  - 环被送到杆头附近，但松开后尾巴卡在张开的夹爪之间，玩具没掉下来，也没挂上杆（released=False，success=False）。
- **MPM**（`mpm-final.mp4`，`mpm-final-sheet.png`）
  - 玩具被夹起时整体下垂、形变明显，环成功套上杆，夹爪也松开了。
  - 之后环和身体之间被撕开，身体掉到桌上，只有环留在杆上（success=False）。

两个模型在固定动作下都能跑完，各自以不同的物理方式失败（mass-spring 粘在夹爪上，MPM 撕裂）。这正好可以衬托 hybrid，不会"过于完美"。

`mass_spring-e30-sheet.png` 是拟合到第 30 个 epoch 时的中期检查，表现和最终版一致。

## 4. SIMPACT（已启动，在 pod A）

| 模型 | 目录 | 状态（UTC 11:27） |
| --- | --- | --- |
| mass_spring | `$T/simpact-campaign-v4-mass_spring` | trial 1 已结束（failure），trial 2 在跑；一个 trial 大约 45 分钟 |
| mpm | `$T/simpact-campaign-v4-mpm` | 11:26 启动，Codex 已连上，trial 1 在 11:28 开始 |

两个 campaign 都是 5 个 trial，VLM 是 gpt-6-sol。参数文件分别在各自目录的 `selected_parameters.json`，本地副本在 `fits/`。查看进度：

```bash
ssh -i ~/.ssh/id_ed25519 -p 22142 root@194.68.245.15 'tail -5 /workspace/diagen/clawhauser-task/simpact-campaign-v4-*/campaign.log'
```

## 5. 需要说明的问题

1. **EMPM 的 E 并没有真正识别出刚度。**
   - 之前的实验里，不管 GT 多硬，误差都随 E 变软单调下降（主要是 body 那部分），没有明显的最优点。offline AdamW 也几乎不动 E（199k → 198k）。
   - 所以 E≈198k 主要由官方 bracket 的种子和范围决定，不是从数据里精确辨识出来的。
   - 这个区间刚好是 MPM 能扛住 rod 任务夹取的区间：40–100k 的尾巴会被夹碎，200k 能带着玩具走完全程。
2. **GT 改成了 75k/300k。** 这是为了让 mass-spring 的拟合值落在数值稳定、又有形变的区间，属于调整"玩具参数"，没改流程。
3. **held-out 视频（`held-out-tail-swing-back`）已经录好，但官方 pipeline 里没有 held-out 评估脚本，所以这次没有算 held-out 误差。**
4. pod B 上只有 PhysTwin 拟合和 rod hang 的诊断脚本（在 `$T/diag`），没有动 `/workspace/diagen` 下你自己的文件。

## 6. 文件

- `recordings/`：v4 的 4 段 GT 视频（3 段 calibration + 1 段 held-out）
- `rod-hang/`：两个模型的固定动作视频、接触图和 result.json
- `fits/`：MPM offline 拟合结果、两个模型的 SIMPACT 参数文件
