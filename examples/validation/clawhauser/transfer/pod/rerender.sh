#!/usr/bin/env bash
T=/workspace/diagen/clawhauser-task
cd $T/hanson-genesis/examples/validation/clawhauser/transfer
F=$($T/venv-hanson/bin/python -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())")
for r in mpm-t1a1 mpm-t2a2; do
  $T/venv-hanson/bin/python render_replay.py $T/transfer/genesis/$r > /dev/null 2>&1
  G=$T/transfer/genesis/$r; N=$T/transfer/newton/$r
  res=$(python3 -c "import json;o=json.load(open(\"$G/result.json\"))[\"outcome\"];print(\"SUCCESS\" if o[\"success\"] else \"FAIL (\"+o[\"reason\"]+\")\")")
  $F -y -v error -i $N/replay.mp4 -i $G/replay.mp4 -filter_complex "[0:v]drawbox=x=0:y=500:w=960:h=40:color=black@0.7:t=fill,drawtext=text=Newton MPM (planner) - FAIL:x=12:y=510:fontsize=22:fontcolor=0xff8080[a];[1:v]drawbox=x=0:y=500:w=960:h=40:color=black@0.7:t=fill,drawtext=text=Genesis full FEM - same plan - $res:x=12:y=510:fontsize=22:fontcolor=0x90ff90[b];[a][b]hstack=shortest=0" -c:v libx264 -crf 22 -pix_fmt yuv420p -movflags +faststart $G/compare_side_by_side.mp4
  echo "rendered $r"
done
echo RERENDER_DONE
