#!/bin/bash
# QUASAR's client stages on a Jetson AGX Orin for five scenes: CPU decode, GPU mesh rebuild, draw.
# The Robot Lab column of the paper's client table was measured this way on 2026-12-12; this runs the same three
# programs, unchanged, on the same server frames (626-691) of Sponza, Sun Temple, Viking Village and San Miguel,
# and repeats Robot Lab first as a check that the machine is in the same state as on that day.
#
#   ./run_jetson_five_scenes.sh preflight        look only: programs, data, machine state (changes nothing)
#   ./run_jetson_five_scenes.sh run              Robot Lab, gate, then the other scenes; then the summary
#   ./run_jetson_five_scenes.sh summary          rebuild the summary from the runs on disk
#
# Settings (environment):
#   BENCH            folder of the 2026-12-12 study        default: ~/quasar_jetson_bench_20261212
#   DATA             <DATA>/<scene>/{quasar_frames,sel}    default: <this folder>/data
#   OUT              results folder                        default: <this folder>/results
#   RUNS             runs per scene                        default: 3
#   SCENES           scenes, in order                      default: all five, Robot Lab first
#   REPLAY_BIN DECBENCH_BIN HIDDENBENCH_BIN                default: found under BENCH
#   ALLOW_BUSY=1     run although other work is using the machine (timings are then not valid for the paper)
#   SKIP_GATE=1      go on to the other scenes although Robot Lab differs from 2026-12-12 by more than 15%
#   SKIP_VERIFY=1    do not check the data against manifests/<scene>.sha256
#
# The script writes only inside OUT. It does not change the power mode, clocks or any other setting, does not use
# sudo and does not stop any process.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
BENCH=${BENCH:-$HOME/quasar_jetson_bench_20261212}
DATA=${DATA:-$HERE/data}
OUT=${OUT:-$HERE/results}
RUNS=${RUNS:-3}
SCENES=${SCENES:-"robot_lab sponza sun_temple viking_village san_miguel"}
TOOL_SOURCE="QUASAR commit 1bca4f651afa719154a0cc1dd729f2e8b48f3ad8 + src/replay/source_changes_vs_1bca4f65.diff"

find_bin() {  # name -> first executable regular file of that name under BENCH
  find "$BENCH" -maxdepth 7 -type f -name "$1" -perm -u+x 2>/dev/null | head -1
}
REPLAY_BIN=${REPLAY_BIN:-$(find_bin jetson_replay)}
DECBENCH_BIN=${DECBENCH_BIN:-$(find_bin decbench)}
HIDDENBENCH_BIN=${HIDDENBENCH_BIN:-$(find_bin hiddenbench)}

gpu_load() {  # GPU load in tenths of a percent (0-1000), or -1 when the node is not there
  local f
  for f in /sys/devices/platform/gpu.0/load /sys/devices/gpu.0/load /sys/devices/platform/bus@0/17000000.gpu/load \
           /sys/devices/platform/17000000.gpu/load; do
    [ -r "$f" ] && { cat "$f"; return; }
  done
  echo -1
}

machine_state() {
  echo "date $(date -Is)"
  echo "host $(hostname)"
  echo "kernel $(uname -r)"
  [ -r /etc/nv_tegra_release ] && echo "l4t $(head -1 /etc/nv_tegra_release)"
  [ -r /proc/device-tree/model ] && echo "model $(tr -d '\0' < /proc/device-tree/model)"
  if command -v nvpmodel > /dev/null 2>&1; then echo "nvpmodel $( (nvpmodel -q 2>&1 || true) | tr '\n' ' ')"
  else echo "nvpmodel not installed (not a Jetson?)"; fi
  echo "cpu_governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)"
  echo "cpus_online $(cat /sys/devices/system/cpu/online 2>/dev/null)"
  local d
  for d in $(find /sys/devices -maxdepth 7 -type d -path '*gpu*' -name 'devfreq' 2>/dev/null | head -1)/*; do
    [ -r "$d/cur_freq" ] && echo "gpu_devfreq governor=$(cat "$d/governor" 2>/dev/null) min=$(cat "$d/min_freq" 2>/dev/null) max=$(cat "$d/max_freq" 2>/dev/null) cur=$(cat "$d/cur_freq" 2>/dev/null)"
  done
  echo "gpu_load_permille $(gpu_load)"
  echo "loadavg $(cat /proc/loadavg)"
  echo "mem $(free -m | awk '/^Mem:/ {print "total_mb=" $2 " available_mb=" $7}')"
  echo "disk_free_out $(df -h "$HERE" | awk 'NR==2 {print $4}')"
  echo "top_cpu_processes:"
  ps -eo pcpu,pmem,user,comm --sort=-pcpu | head -6 | sed 's/^/  /'
}

busy() {  # 0 when other work is using the machine
  local load1 g
  load1=$(cut -d' ' -f1 /proc/loadavg)
  g=$(gpu_load)
  awk -v l="$load1" -v g="$g" 'BEGIN { exit !((l > 1.5) || (g > 150)) }'
}

preflight() {
  local rc=0 s
  echo "== programs"
  for pair in "jetson_replay:$REPLAY_BIN" "decbench:$DECBENCH_BIN" "hiddenbench:$HIDDENBENCH_BIN"; do
    local n=${pair%%:*} b=${pair#*:}
    if [ -n "$b" ] && [ -x "$b" ]; then echo "$n $b sha256 $(sha256sum "$b" | cut -d' ' -f1)"
    else echo "$n NOT FOUND under $BENCH (set ${n^^}_BIN, see README.md 'If a program is missing')"; rc=2; fi
  done
  echo "(jetson_replay built on 2026-12-12 has sha256 da85f4160ad02aaf...)"
  echo "== data"
  for s in $SCENES; do
    local d=$DATA/$s
    if [ ! -d "$d/quasar_frames" ] || [ ! -d "$d/sel" ]; then echo "$s MISSING ($d/quasar_frames and $d/sel)"; rc=2; continue; fi
    local nf nv
    nf=$(find -L "$d/quasar_frames" -maxdepth 1 -name 'frame_*' | wc -l)
    nv=$(find -L "$d/sel" -maxdepth 1 -name 'visible_*' | wc -l)
    if [ "${SKIP_VERIFY:-0}" = 1 ]; then echo "$s frames $nf, visible payloads $nv (not verified)"
    elif (cd "$d" && sha256sum --quiet -c "$HERE/manifests/$s.sha256" > /dev/null 2>&1); then echo "$s frames $nf, visible payloads $nv, checksums ok"
    else echo "$s frames $nf, visible payloads $nv, CHECKSUMS DO NOT MATCH manifests/$s.sha256"; rc=2; fi
    [ -f "$HERE/schedules/$s.csv" ] || { echo "$s schedule missing"; rc=2; }
  done
  echo "== machine"
  machine_state
  if busy; then
    echo "== the machine is in use by other work (1-minute load above 1.5 or GPU load above 15%)"
    [ "${ALLOW_BUSY:-0}" = 1 ] || rc=3
  fi
  return $rc
}

record() {  # file, command...
  local f=$1; shift
  { echo "tool_source $TOOL_SOURCE"; echo "binary $1 sha256 $(sha256sum "$1" | cut -d' ' -f1)"
    echo "command $*"; echo "cwd $(pwd)"; echo "start $(date -Is)"
    echo "loadavg $(cat /proc/loadavg)"; echo "gpu_load_permille $(gpu_load)"; } > "$f"
}

run_scene() {
  local s=$1 r d=$DATA/$1 o=$OUT/$1 rc
  mkdir -p "$o"
  for r in $(seq 1 "$RUNS"); do
    if [ ! -f "$o/.decode_visible_r$r.complete" ]; then
      record "$o/decode_visible_r$r.command.txt" "$DECBENCH_BIN" "$d/sel" "$o/decode_visible_r$r.csv"
      "$DECBENCH_BIN" "$d/sel" "$o/decode_visible_r$r.csv" > "$o/decode_visible_r$r.log" 2>&1; rc=$?
      echo "end $(date -Is) rc $rc" >> "$o/decode_visible_r$r.command.txt"
      echo "$s run $r decode visible rc $rc"; [ $rc -eq 0 ] && touch "$o/.decode_visible_r$r.complete"
    fi
    if [ ! -f "$o/.decode_hidden_r$r.complete" ]; then
      record "$o/decode_hidden_r$r.command.txt" "$HIDDENBENCH_BIN" "$d/quasar_frames" "$o/decode_hidden_r$r.csv"
      "$HIDDENBENCH_BIN" "$d/quasar_frames" "$o/decode_hidden_r$r.csv" > "$o/decode_hidden_r$r.log" 2>&1; rc=$?
      echo "end $(date -Is) rc $rc" >> "$o/decode_hidden_r$r.command.txt"
      echo "$s run $r decode hidden + wide rc $rc"; [ $rc -eq 0 ] && touch "$o/.decode_hidden_r$r.complete"
    fi
    if [ ! -f "$o/replay_r$r/.complete" ]; then
      mkdir -p "$o/replay_r$r"
      local cmd=("$REPLAY_BIN" --data "$d/quasar_frames" --schedule "$HERE/schedules/$s.csv" --out "$o/replay_r$r"
                 --first 626 --last 691 --draw-reps 10 --image-frame 651)
      (cd "$o/replay_r$r" && record command.txt "${cmd[@]}" && "${cmd[@]}" > run.log 2>&1); rc=$?
      echo "end $(date -Is) rc $rc mem_available_mb $(free -m | awk '/^Mem:/ {print $7}')" >> "$o/replay_r$r/command.txt"
      echo "$s run $r replay rc $rc"; [ $rc -eq 0 ] && touch "$o/replay_r$r/.complete"
    fi
  done
}

case "${1:-}" in
  preflight)
    preflight; exit $? ;;
  summary)
    python3 "$HERE/summarize_five_scenes.py" "$OUT"; exit $? ;;
  run)
    mkdir -p "$OUT"
    preflight > "$OUT/preflight.txt" 2>&1; rc=$?
    cat "$OUT/preflight.txt"
    [ $rc -ne 0 ] && { echo "preflight failed (rc $rc); nothing was run"; exit $rc; }
    machine_state > "$OUT/machine_state_before.txt"
    first=1
    for s in $SCENES; do
      if busy && [ "${ALLOW_BUSY:-0}" != 1 ]; then echo "the machine became busy before $s; stopping"; exit 3; fi
      run_scene "$s"
      if [ $first = 1 ] && [ "$s" = robot_lab ]; then
        python3 "$HERE/summarize_five_scenes.py" "$OUT" --gate robot_lab > "$OUT/gate_robot_lab.txt" 2>&1; g=$?
        tail -6 "$OUT/gate_robot_lab.txt"
        if [ $g -ne 0 ] && [ "${SKIP_GATE:-0}" != 1 ]; then
          echo "Robot Lab does not reproduce the 2026-12-12 values (rc $g); the other scenes were not run."
          echo "Look at $OUT/gate_robot_lab.txt and $OUT/machine_state_before.txt (power mode, other load)."
          exit 4
        fi
      fi
      first=0
    done
    machine_state > "$OUT/machine_state_after.txt"
    python3 "$HERE/summarize_five_scenes.py" "$OUT"; exit $? ;;
  *)
    sed -n '2,24p' "$0"; exit 1 ;;
esac
