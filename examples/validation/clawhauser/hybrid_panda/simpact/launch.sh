#!/usr/bin/env bash
# Hybrid SIMPACT x5 with the Franka Panda. Usage: launch.sh FIRSTS (1 = trials 1,3,5; 2 = trials 2,4)
export T=/workspace/diagen/clawhauser-task OUT=/workspace/diagen/clawhauser-task/simpact-campaign-v5-hybrid-panda MODELS=hybrid TRIALS=5 PARALLEL=1 PER_MODEL=2 WAIT_FOR_FITS=0 FIRSTS=$1
exec /workspace/diagen/clawhauser-task/hybrid-v5/simpact-panda/run_campaign.sh
