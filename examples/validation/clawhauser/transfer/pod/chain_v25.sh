#!/usr/bin/env bash
# After the t1a1 transfer chain, run the grasp + lift of v4b trial-2 attempt_002 on the 2.5 mm MPM toy.
T=/workspace/diagen/clawhauser-task
while pgrep -f chain_t1a1.sh >/dev/null; do sleep 60; done
echo "start v25 $(date)"
python3 -c "
import json; p=json.load(open('$T/transfer/inputs/t2a2-plan.json'))
p['action_sequence']=p['action_sequence'][:4]; p['description']+=' [grasp+lift only, resolution test]'
json.dump(p,open('$T/transfer/inputs/t2a2-lift-plan.json','w'),indent=1)
print([a.get('reasoning') for a in p['action_sequence']])"
rm -rf $T/transfer/mpm_res/v25-t2a2-lift; mkdir -p $T/transfer/mpm_res
MPM_ASSET=clawhauser_v25 $T/transfer/record_newton.sh mpm $T/transfer/inputs/t2a2-lift-plan.json $T/transfer/mpm_res/v25-t2a2-lift
echo "V25_DONE rc=$? $(date)"
