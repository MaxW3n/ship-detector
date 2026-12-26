#!/bin/zsh
# Downloads the extra training scenes, then runs the detector on each. Safe to rerun: finished files are kept.
cd "$(dirname $0)/.."; export SCENES=scenes_extra.json; PY=.venv/bin/python
D=($($PY -c "from lakeships.split import EXTRA; print(*EXTRA)"))
$PY scripts/fetch_radar.py 0 2 4 6 8 10 12 14 & $PY scripts/fetch_radar.py 1 3 5 7 9 11 13 &
printf '%s\n' $D | xargs -P 3 -n 1 $PY scripts/fetch_ais.py &
wait
printf '%s\n' $D | xargs -P 3 -n 1 $PY scripts/run_detector.py
