#!/bin/bash
# usage: pa.sh <A|B> 'command'  -- run a command on RunPod pod A or B.
# Set POD_A_HOST/POD_A_PORT and POD_B_HOST/POD_B_PORT (pod SSH over exposed TCP; root user).
case $1 in A) H=$POD_A_HOST; P=$POD_A_PORT;; B) H=$POD_B_HOST; P=$POD_B_PORT;; esac
shift
ssh -o ConnectTimeout=15 -o BatchMode=yes -o ServerAliveInterval=30 -i ~/.ssh/id_ed25519 -p "$P" root@"$H" "$@" 2>&1 | grep -v 'post-quantum\|store now\|openssh.com/pq\|be upgraded'
