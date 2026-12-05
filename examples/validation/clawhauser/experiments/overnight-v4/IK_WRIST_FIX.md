# SIMPACT 转腕 IK 拒绝：原因和修法

## 现象

旧提示词跑的 SIMPACT 里，规划 rollout 绝大多数直接被 worker 拒绝，报错是 `IK orientation misses by N degrees`，容许误差 5°，被拒的 rollout 没有完整的物理结果：

- mass_spring：65 次里有 61 次。
- mpm：trial 1 的 8 次全部。

## 原因

1. **Codex 为什么总要转手腕**：初始观测里，环平躺在桌上，孔轴竖直；杆是水平的，沿世界 Y 方向。旧提示词强调"Nonzero roll and pitch ARE supported"和"Orient the HOLE for rod entry"，所以 Codex 打算用手腕把孔转过来：
   - mass_spring 的方案绕世界 X 转 −58°；
   - mpm 的方案转 +90°。

   Codex 不知道 Hanson 的固定参考动作根本不转腕：夹住尾巴提起来后，玩具靠重力吊着，孔自己就会朝向杆。

2. **IK 为什么到不了**：用 worker 自己的 IK，沿 rollout 的连续路径每次转 0.5° 实测（脚本 `diag/ik_limits.py`、`diag/ik_probe2.py`，在 pod A）：
   - **负方向转**：超过约 −21° 时，第 5 个关节撞到 −106.5° 的限位。从 200 个随机初始关节角出发也没有一个能到 −58°，是真正够不到的位姿。
   - **正方向转**：超过约 +48° 时，最后一个转腕关节撞到 +172.9° 的限位。+90° 在另一组手腕构型上（翻腕）是存在的，但从当前构型出发、只用笛卡尔增量指令走不过去，需要在关节空间里重新摆构型，现有动作接口给不出这种指令。

   所以这不是 IK 求解器的 bug，是这台 AIRBOT 机械臂在这个工作区里能转的角度有限，而 Codex 不知道这个限制。

| 位置 | 绕世界 X | 绕世界 Y | 绕世界 Z |
| --- | --- | --- | --- |
| 抓取高度（TCP z ≈ 0.77 m） | −34° ~ +24° | −38° ~ +78° | −77° ~ +180° |
| 抬到杆的高度（TCP z ≈ 1.02 m） | −21° ~ +48° | −41° ~ +92° | −78° ~ +180° |

## 修法（只改 SIMPACT 的提示词，IK、worker、物理和评判标准都不动）

- `prompts/hang_propose.txt` 和 `prompts/hang_refine.txt` 里：
  - 把"支持 roll/pitch"改成"在下面的可达范围内支持"；
  - 加上上表实测的转腕范围，说明超出范围会被拒绝，并且整个 rollout 不会有物理结果；
  - 指出单靠转手腕，把孔轴从竖直转到沿杆方向需要约 90° 的 X 轴转动，这台机械臂做不到。
- 没有告诉 Codex 该怎么做（比如"夹尾巴"），只给出机械臂的能力边界。
- 改动的 diff 见 `prompt-wrist-limits.diff`。两个 pod 上的原版提示词备份在 `genesis/examples/validation/clawhauser/simpact/prompts.orig-20261203`。

## 公平性

三个模型（hybrid / mass_spring / mpm）必须用同一套提示词。hybrid 的 SIMPACT 由同事负责，**请让同事也用这份新提示词重跑**，否则三者之间没法比较。旧提示词跑出的结果已经改名，保留在 `simpact-campaign-v4-*.oldprompt-20261203T1540Z` 里。
