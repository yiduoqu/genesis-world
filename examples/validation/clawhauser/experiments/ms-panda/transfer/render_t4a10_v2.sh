#!/usr/bin/env bash
# render_t4a10.sh [RUN]: render the Genesis Panda replay and a side-by-side Newton | Genesis video.
T=/workspace/diagen/clawhauser-task; X=$T/ms-panda/transfer; r=${1:-t4a10}
G=$X/replays/$r; N=$X/newton/${2:-$r}
cd $T/hanson-genesis/examples/validation/clawhauser/transfer
$T/venv-hanson/bin/python $X/render_replay_panda.py $G > $G.render.log 2>&1 || { echo "render failed"; tail -5 $G.render.log; exit 1; }
F=$($T/venv-hanson/bin/python -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())")
res=$(python3 -c "import json;o=json.load(open('$G/result.json'))['outcome'];print('SUCCESS' if o['success'] else 'FAIL ('+str(o.get('reason'))+')')")
$F -y -v error -i $N/replay.mp4 -i $G/replay.mp4 -filter_complex "[0:v]drawbox=x=0:y=500:w=960:h=40:color=black@0.7:t=fill,drawtext=text=Newton mass-spring (SIMPACT plan) - SUCCESS:x=12:y=510:fontsize=22:fontcolor=0x90ff90[a];[1:v]drawbox=x=0:y=500:w=960:h=40:color=black@0.7:t=fill,drawtext=text=Genesis full FEM - same joint commands - $res - INVALID (inverted elements):x=12:y=510:fontsize=22:fontcolor=0x90ff90[b];[a][b]hstack=shortest=0" -c:v libx264 -crf 22 -pix_fmt yuv420p -movflags +faststart $G/compare_side_by_side.mp4
echo "RENDER_DONE $res"
