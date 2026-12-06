#!/bin/bash
# Run the monthly extraction + cleaning in batches, so memory stays small and a stop loses little.
#   ./run_batches.sh TITLES.txt FIRST_BATCH LAST_BATCH [BATCH_SIZE=1000] [WORKERS=10]
#   e.g.  caffeinate -i ./run_batches.sh titles/titles10000.txt 1 10
# Batch b covers titles (b-1)*SIZE+1 .. b*SIZE and writes data/batches/monthly_bNN.csv
# (+ .log, _dedup.csv, _simple.csv) and the batch's titles in data/batches/titles_bNN.txt.
# Safe to stop (Ctrl+C) and start again with the same command: finished batches (whose _simple.csv exists)
# are skipped, and an interrupted batch continues where it stopped (--resume).
# Afterwards, join the batches:  see "Merge the batches" in the README.
set -u
cd "$(dirname "$0")"
TITLES=$1; FIRST=$2; LAST=$3; SIZE=${4:-1000}; WORKERS=${5:-10}
END=${END:-$(date +%F)}            # last snapshot date (today = the current version)
PY=.venv/bin/python
D=data/batches
mkdir -p "$D"
for ((b=FIRST; b<=LAST; b++)); do
  tag=$(printf "b%02d" "$b")
  [ -f "$D/monthly_${tag}_simple.csv" ] && { echo "$(date +%T) batch $tag already done, skipping"; continue; }
  sed -n "$(( (b-1)*SIZE + 1 )),$(( b*SIZE ))p" "$TITLES" > "$D/titles_${tag}.txt"
  [ -s "$D/titles_${tag}.txt" ] || { echo "no titles left for batch $tag"; break; }
  echo "$(date +%T) batch $tag: titles $(( (b-1)*SIZE + 1 ))-$(( b*SIZE )) ..."
  $PY -W ignore extract_external_links.py --titles-file "$D/titles_${tag}.txt" --start 2017-01-01 --end "$END" \
      --freq monthly --workers "$WORKERS" --resume -o "$D/monthly_${tag}.csv" 2> "$D/monthly_${tag}.log"
  rc=$?                              # read the exit code before anything else overwrites it
  echo "$(date +%T) batch $tag extract exit code $rc ($(grep -c '^\[FAILED\]' "$D/monthly_${tag}.log") failed, $(grep -c '^\[hidden\]' "$D/monthly_${tag}.log") hidden versions)"
  $PY -W ignore clean_links.py "$D/monthly_${tag}.csv" -o "$D/monthly_${tag}" --simple 2>&1 | tail -1
done
echo "$(date +%T) done"
