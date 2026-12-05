#!/bin/bash
# Poll both pods; exit when a hybrid Panda rollout succeeds, a trial finishes, a campaign stops, or after MAX hours.
P=$(dirname "$0")/pa.sh
MAX_H=${MAX_H:-6}
SEEN=${SEEN:-}
Q='O=/workspace/diagen/clawhauser-task/simpact-campaign-v5-hybrid-panda/trials/hybrid
python3 - <<EOF
import json,glob,os
out=[]
for f in sorted(glob.glob("$O/trial-*/rollouts/rollout_*.json")):
    try: o=json.load(open(f))["outcome"]
    except Exception: continue
    fails=[k for k in ("lifted","placed","released","supported","settled","valid") if not o.get(k)]
    out.append(("SUCCESS " if o.get("success") else "rollout ")+f.split("trials/hybrid/")[1]+" fails="+",".join(fails))
for f in sorted(glob.glob("$O/trial-*/result.json")):
    try: r=json.load(open(f))
    except Exception: continue
    out.append("TRIALDONE "+f.split("trials/hybrid/")[1]+" status="+str(r.get("status"))+" success="+str(r.get("success")))
print("\n".join(out))
EOF
pgrep -f "[h]ybrid-v5/simpact-panda/run_campaign" >/dev/null && echo ALIVE || echo STOPPED'
end=$(( $(date +%s) + MAX_H*3600 ))
while [ $(date +%s) -lt $end ]; do
  a=$($P A "$Q"); b=$($P B "$Q")
  all=$(printf "%s\n%s\n" "$a" "$b")
  new=$(echo "$all" | grep -E "^(SUCCESS|TRIALDONE)" | while read l; do echo "$SEEN" | grep -qF "$l" || echo "$l"; done)
  stopped=$(printf "A:%s B:%s" "$(echo "$a" | tail -1)" "$(echo "$b" | tail -1)")
  if [ -n "$new" ] || echo "$stopped" | grep -q STOPPED; then
    date -u; echo "$stopped"; echo "NEW:"; echo "$new"; echo "ALL:"; echo "$all" | grep -v "ALIVE\|STOPPED"; exit 0
  fi
  sleep 600
done
date -u; echo "timeout $MAX_H h"; echo "$all"
