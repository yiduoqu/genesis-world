# Clawhauser hybrid 线：校准参数 + SIMPACT 跑 5 次

这个包在一台 Linux GPU 机器上独立跑完 Clawhauser 实验里 **hybrid 模型**这一条线：

1. **校准**：用 3 段训练录像（双臂操作 Clawhauser 的 Genesis 仿真录像：两路视频、30 个 3D 标记点的轨迹、夹爪位姿和受力）拟合 hybrid 模型的毛绒杨氏模量。用的是 Hanson 分支 `hanson/usb-hub-guanxiong` 的通用校准流程 `fit_newton.py`：最多试 5 个值，每个值在 3 段录像上回放，取 3D 标记点平均误差最小的。
2. **选参数**：记下赢的值和资产文件的 SHA-256（`selected_parameters.json`）。
3. **SIMPACT**：在 Newton 里用 Hanson 在 planner 里写的 hybrid 模型（`part-aware-sim-control` 的 `hanson/model-representation-integration` @ `29bc158`），装上拟合出的参数，跑 planner 自带的 `clawhauser_hang` 任务 **5 次**。任务是：抓起玩具（抓环或抓尾巴，由 VLM 选），把它的环穿到水平杆上，松手后玩具靠环挂在杆上、不碰桌子。每次 trial：VLM（Codex `gpt-6-sol`）提 10 个方案并全部执行，再对最好的最多改进 3 次，成功的话再执行 1 次确认。
4. **汇总**：`summary.md/csv/json`；每次执行都有视频 `replay.mp4`、关键帧图片和 `rollout.json`。

## 包里有什么

| 路径 | 内容 |
| --- | --- |
| `clawhauser/` | Clawhauser 示例代码：`calibration/`（profile、hybrid 拟合后端 `handoff/`、在杆上跑拟合模型的 runner）、`simpact/`（选参数、SIMPACT worker、prompt、安装和运行脚本） |
| `recordings/` | 4 段录像。`calibration-1-tail-bend`、`calibration-2-loop-lift`、`calibration-3-tail-squeeze` 用来拟合；`held-out-tail-tip-diagonal` 留作预测评估，拟合不读它。每段的 `observations/` 里有 `overview.mp4`、`closeup.mp4`、`sensors.npz`（`marker_world_m` 是 30 个 3D 标记点）、`landmarks.json`、`geometry/` |
| `usb-hub-handoff/code/` | USB hub handoff 代码，hybrid 拟合的回放循环复用它 |
| `planner-e0b8091.tar` | planner 在 `e0b8091` 的部分文件，拟合导出 hybrid 资产时用 |
| `part-aware-sim-control-29bc158.tar.gz` | planner 在 `29bc158` 的完整代码：SIMPACT 和 Hanson 的三个物体模型。**私有仓库的代码，不要外传** |
| `SHA256SUMS`、`BUNDLE.txt` | 校验和、打包信息 |
| `AI_PROMPT.md` | 交给 AI 助手（Claude Code、Codex 等）直接跑这条线的说明 |

安装时还会从网上拉：genesis-world `hanson/usb-hub-guanxiong` @ `0204e5b3`（校准脚本）、`yiduoqu/newton` @ `f46f596`、SIMPACT @ `692aab2b`、Python 包（版本按 `clawhauser/simpact/*-constraints.txt` 固定）、Node.js `v22.23.5`、Codex CLI `0.173.0`。

## 机器要求

- Linux x86_64，NVIDIA GPU，24 GB 显存（在 RTX A5000 上测过），CUDA 12 的驱动
- `unzip`、`git`、`curl`、`xz`、`uv`（没有 uv 的话：`curl -LsSf https://astral.sh/uv/install.sh | sh`）
- 大约 10 GB 磁盘；能访问 GitHub、PyPI、nodejs.org 和 npm
- 一个能用 `gpt-6-sol` 的 Codex 账号（用 ChatGPT 账号登录）
- 整条线要连续跑几天，用 `nohup setsid` 放后台跑，关掉终端也没关系；机器不能关机或被回收

## 步骤

**1. 解包并安装**（约 10 分钟）

```bash
unzip -q clawhauser-hybrid-line.zip
export T=$HOME/clawhauser-task    # 工作目录，可以换成别的
bash clawhauser-hybrid-line/clawhauser/simpact/setup_hybrid_line.sh
```

它会把工作目录按校准服务器的布局摆好，装 4 个环境（拟合、模拟器、planner、Node 和 Codex），然后做检查：planner 的单元测试、hybrid 拟合的两步冒烟测试、用冒烟资产做一次 SIMPACT 观测。最后打印 `done. Next: ...` 就是全部通过。日志在 `$T/logs/setup-hybrid-line.log`，重跑会跳过已经装好的部分。

**2. 登录 Codex**（用你自己的账号，只能本人操作；在 trial 开始前登录就行，拟合不需要）

```bash
export PATH=$T/simpact/node/bin:$PATH
codex login --device-auth    # 按提示在浏览器里打开链接、输入验证码
codex login status
```

**3. 运行整条线**

```bash
nohup setsid $T/hanson-genesis/examples/validation/clawhauser/simpact/run_hybrid_line.sh > /dev/null 2>&1 &
tail -f $T/simpact-campaign/campaign.log
```

依次做的事：拟合 → 选参数 → 记录初始观测 → 检查 Codex 能用 `gpt-6-sol` 回答 → 5 次 trial → 写汇总。还没登录 Codex 的话，会在 trial 前停下等你登录。

## 要多久

| 阶段 | 时间（RTX A5000） |
| --- | --- |
| 安装和检查 | 约 10 分钟，大部分是第一次编译 GPU kernel |
| hybrid 拟合 | 每个值约 1 小时（3 段录像各约 20 分钟），最多 5 个值，约 5 小时；有值在 3 段上都达到 5 mm 以内会提前停 |
| 选参数和初始观测 | 约 5 分钟 |
| SIMPACT 每次执行 | hybrid 模拟很慢：每模拟 1 秒要 50–150 秒。一个 40 秒左右的计划要 30–60 分钟（老师 11 月那次 40.7 秒的计划用了 33 分钟） |
| 每个 trial | 最多 14 个计划（10 个方案 + ≤3 次改进 + 1 次确认）。planner 判定为够不到或无效的计划不模拟，几秒就过；真正执行的每个 30–60 分钟。老师那次一个 trial 用了 1.65 小时（13 个里 12 个被拒绝）；14 个全执行的话最多 7–14 小时 |
| 5 个 trial | 一个接一个跑，大约 10–70 小时，取决于有多少计划真正执行 |

一次 hybrid 执行大约占 2.4 GB 显存，所以 24 GB 的卡可以两个 trial 同时跑：启动时加 `PER_MODEL=2`（`PER_MODEL=2 nohup setsid .../run_hybrid_line.sh ...`）。同时跑时每个会变慢，但总时间一般会缩短。

## 看进度、看结果

- `$T/simpact-campaign/campaign.log`：每一步的开始、结束和结果，比如 `trial hybrid 3 exit 0 status failure success False`。
- 拟合：日志 `$T/logs/calibration-s1/newton-fit.log`，每个值算完会打一行 JSON（`mean_mm` 是 3 段录像的平均标记点误差）；收据在 `$T/calibration/newton/fit01/result.json`。
- 每个 trial：`$T/simpact-campaign/trials/hybrid/trial-N/`
  - `result.json`：planner 的记录（`status`、`success`、执行了几次、用了多久）
  - `rollouts/attempt_NNN/`：每次执行的 `replay.mp4`、关键帧 `*.png`、`rollout.json`（判定结果在 `outcome` 里）、`model/`（这次执行用的资产和 `material_provenance.json`）
  - `vlm/`：VLM 每次调用的回复
- 汇总：`$T/simpact-campaign/summary.md`（还有 `.csv`、`.json`）。

跑完后把结果打包发回：

```bash
tar -czf hybrid-line-results.tar.gz -C $T calibration/newton/fit01 simpact-campaign logs
```

## 中断和出错

- **重跑就是续跑**：再执行一遍第 3 步的命令。拟合已经算完的值会保留，已经跑完的 trial 会保留，跑到一半的 trial 会挪到 `trial-N.aborted-时间` 再重跑。planner 记录为 `error` 的 trial 默认也会重跑（`RETRY_ERRORS=0` 可以关掉）。
- `campaign.log` 里的停止信息：
  - `refused: ... differs`：校准目录和代码目录不一致，重跑 setup。
  - `the hybrid fit failed`：看 `newton-fit.log` 的最后几行。
  - `observe hybrid failed`：看 `$T/simpact-campaign/observations/hybrid.log`。
  - `Codex could not answer`：看 `$T/simpact-campaign/codex-check.log`，一般是没登录、账号用不了 `gpt-6-sol`、或者网络不通。
- 一次执行里模拟出现 NaN 不会中止 trial，会记成被拒绝的执行，planner 接着跑。
- 显存不够（OOM）的话，不要用 `PER_MODEL=2`。

**不要改**：trial 次数（5）、VLM 模型、`simpact/prompts/` 里的 prompt、判定标准、拟合出的参数、planner 代码。这些都和 mass-spring、MPM 两个模型用的一样，改了结果就不能放在一起比。

## 判定标准（三个模型共用的 `unified_geometric_v1`）

六项全部满足才算成功，穿杆、张开、离桌、静止都按松手后最后 0.5 秒判：

- **lifted**：玩具最低点抬起至少 3 cm；
- **placed**：环真的穿在杆上（绕杆数绝对值 ≥ 0.5），环的内轮廓整圈都在杆的自由端以内至少 1 cm、不超过杆长，环中心在 x 方向离杆不超过 1 cm；
- **released**：夹爪张开 ≥ 6 cm，没有玩具的点贴着手指；
- **supported**：整个玩具离桌面至少 2 cm；
- **settled**：静止（漂移 ≤ 3 mm，速度 ≤ 1 cm/s）；
- **valid**：hybrid 的四面体网格没有翻转、没有非有限值。

hybrid 的执行还会另外记录 planner 原生判定的结果（`native_hybrid_outcome`），只做参考。
