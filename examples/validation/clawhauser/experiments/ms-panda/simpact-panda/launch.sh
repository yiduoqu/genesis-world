#!/usr/bin/env bash
# Mass-spring SIMPACT x5 with the Franka Panda and the FIXED.md model fixes. Usage: launch.sh "FIRSTS" (pod A "1 2", pod B "3")
export T=/workspace/diagen/clawhauser-task OUT=/workspace/diagen/clawhauser-task/simpact-campaign-v5-ms-panda MODELS=mass_spring TRIALS=5 PARALLEL=1 PER_MODEL=3 WAIT_FOR_FITS=0 FIRSTS="$1"
exec /workspace/diagen/clawhauser-task/ms-panda/simpact-panda/run_campaign.sh
