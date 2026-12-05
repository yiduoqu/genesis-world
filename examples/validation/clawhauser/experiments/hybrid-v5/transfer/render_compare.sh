#!/usr/bin/env bash
# render_compare.sh RUN: render the Genesis replay of RUN, then a side-by-side Newton hybrid | Genesis full-FEM video.
T=/workspace/diagen/clawhauser-task; X=$T/hybrid-v5/transfer; r=$1
G=$X/replays/$r; N=$X/newton/$r
cd $T/hanson-genesis/examples/validation/clawhauser/transfer
[ -f $G/replay.mp4 ] || $T/venv-hanson/bin/python $X/render_replay_panda.py $G > $G.render.log 2>&1 || { echo "render failed"; tail -5 $G.render.log; exit 1; }
F=$($T/venv-hanson/bin/python -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())")
res=$(python3 -c "import json;o=json.load(open(\"$G/result.json\"));o=o.get(\"outcome\",o);print(\"SUCCESS\" if o[\"success\"] else \"FAIL - \"+str(o.get(\"reason\")))")
H=$(python3 -c "import json;print(json.load(open(\"$N/transfer/scene.json\"))[\"camera\"][\"height\"])")
$F -y -v error -i $N/replay.mp4 -i $G/replay.mp4 -filter_complex "[0:v]drawbox=x=0:y=ih-40:w=iw:h=40:color=black@0.7:t=fill,drawtext=text=Newton hybrid (SIMPACT plan $r) - SUCCESS:x=12:y=h-30:fontsize=22:fontcolor=0x90ff90[a];[1:v]drawbox=x=0:y=ih-40:w=iw:h=40:color=black@0.7:t=fill,drawtext=text=Genesis full-FEM GT - same joint commands - $res:x=12:y=h-30:fontsize=22:fontcolor=0x90ff90[b];[a][b]hstack=shortest=0" -c:v libx264 -crf 22 -pix_fmt yuv420p -movflags +faststart $G/compare_side_by_side.mp4
echo "RENDER_DONE $r $res"
