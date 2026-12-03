请在这台 Linux GPU 机器上帮我跑 Clawhauser hybrid 模型的「校准参数 + SIMPACT 跑 5 次」实验。实验包是 `<包的路径>/clawhauser-hybrid-line.zip`，工作目录用 `<工作目录，例如 $HOME/clawhauser-task>`。包里的 `README.md` 是完整说明，先通读它，然后按下面的步骤做。

## 目标

用包里 3 段训练录像拟合 hybrid 模型的参数（`fit_newton.py`，约 5 小时），再用拟合出的参数在 Newton 里跑 SIMPACT planner 的 `clawhauser_hang` 任务（把玩具靠它的环挂到杆上）5 次，最后得到 `summary.md` 和每次执行的视频。整条线由两个脚本完成：`setup_hybrid_line.sh` 和 `run_hybrid_line.sh`。你负责运行、监控、排错和汇报，不负责改实验内容。

## 步骤

1. 用 `unzip` 把包解压到工作目录旁边，读 `clawhauser-hybrid-line/README.md` 和 `BUNDLE.txt`。
2. 检查机器：`nvidia-smi`（需要 NVIDIA GPU，24 GB 显存，CUDA 12 驱动）、`git`、`curl`、`xz`、`uv`、`unzip`、至少 10 GB 空闲磁盘、能访问 GitHub、PyPI、nodejs.org 和 npm。没有 `uv` 就用官方脚本装（`curl -LsSf https://astral.sh/uv/install.sh | sh`）。缺别的东西先告诉我。
3. `export T=<工作目录>`，运行 `bash clawhauser-hybrid-line/clawhauser/simpact/setup_hybrid_line.sh`。输出最后一行是 `done. Next: ...` 才算安装和检查都通过。失败的话读 `$T/logs/setup-hybrid-line.log`，找到原因；环境问题（网络、缺系统包、uv 版本）你可以处理，处理完重跑 setup。
4. Codex 登录只能由我本人完成。把这两行命令发给我，然后等我说登录好了：
   `export PATH=$T/simpact/node/bin:$PATH` 和 `codex login --device-auth`。
   我说好了以后，用 `codex login status` 确认。你不要输入、读取或保存任何账号、密码、验证码、token 或 API key。
5. 在后台启动整条线（README 第 3 步的命令，用 `nohup setsid`，`T` 要先 export），确认 `$T/simpact-campaign/campaign.log` 开始有内容。默认一个 trial 接一个跑。想加快可以用 `PER_MODEL=2` 让两个 trial 同时跑（一次执行约占 2.4 GB 显存），用之前先问我。
6. 监控：整条线要跑几十个小时，不用一直盯。定期看 `campaign.log`，拟合阶段看 `$T/logs/calibration-s1/newton-fit.log`。下面这些时间点告诉我一声：拟合的每个值算完（值和 `mean_mm`）、拟合结束（赢的值）、每个 trial 结束（`status`、`success`、执行了几次、用了多久），以及任何停止或报错。
7. 出错时：先读 README「中断和出错」一节和对应的日志，找到原因再处理。重跑 `run_hybrid_line.sh` 就是续跑，不要删除或覆盖 `$T/calibration` 和 `$T/simpact-campaign` 里已有的结果。如果要改代码才能继续，先停下来，把错误信息、原因和你打算怎么改告诉我，等我确认后再改。在容器里（例如 Runpod）Codex 可能提示 bubblewrap 不能用，只要 `campaign.log` 里有 `Codex answers with gpt-6-sol` 就可以忽略。
8. 全部跑完（`campaign.log` 最后是 `done`，并且有 `$T/simpact-campaign/campaign.done`）以后：读 `summary.md`，给我一个总结，包括拟合的每个值和误差、选中的值、5 个 trial 各自的结果、执行次数和用时、总用时。然后按 README 的命令打包结果 `hybrid-line-results.tar.gz`，告诉我路径和大小。

## 不能做的事

- 不改 trial 次数（5）、VLM 模型（`gpt-6-sol`）、`clawhauser/simpact/prompts/` 里的 prompt、判定标准、拟合出的参数、planner 代码和校准代码。这些和另外两个模型（mass-spring、MPM）的实验是一样的，改了就不能比较。
- 不 `git push`，不把包里的任何内容上传到网上。`part-aware-sim-control-29bc158.tar.gz` 是私有仓库的代码。
- 不删除结果，不用 `rm -rf` 清理 `$T` 下的结果目录。
