#!/usr/bin/env bash
V5=/workspace/diagen/clawhauser-task/hybrid-v5
cd /workspace/diagen/clawhauser-task/simpact/part-aware-sim-control
export PYTHONPATH=$PWD:$PWD/examples/10_heterogeneous ROBOSIMSTUDIO_RENDERER=tiled PYTHONDONTWRITEBYTECODE=1
.venv/bin/python $V5/panda/probe_panda.py > $V5/logs/panda_probe.log 2>&1
echo "exit $?" >> $V5/logs/panda_probe.log
