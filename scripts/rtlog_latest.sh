#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
default_out_dir="$root_dir/runtime_records/test_outputs"
out_dir="${ROBOT_OUTPUT_DIR:-$default_out_dir}"
if [[ "$out_dir" != /* ]]; then
  out_dir="$root_dir/$out_dir"
fi
mkdir -p "$out_dir"
cd "$out_dir"

shopt -s nullglob
files=(rt_trajectory_*.csv rt_hmi_jog_joint_*.csv rt_hmi_jog_cart_*.csv)
if [ ${#files[@]} -eq 0 ]; then
  echo "No rt_trajectory_*.csv / rt_hmi_jog_*.csv under: $out_dir"
  files=()
fi

echo "scan_dir=$out_dir"
printf "%-34s %-17s %8s %8s\n" "file" "mtime" "rows" "active"
if [ ${#files[@]} -gt 0 ]; then
  for f in $(ls -1t "${files[@]}" | head -n 20); do
    mtime="$(stat -c '%y' "$f" | cut -d'.' -f1)"
    read -r rows active < <(awk -F, 'NR>1{n++; if(($34+0)!=0)a++} END{print n+0, a+0}' "$f")
    printf "%-34s %-17s %8s %8s\n" "$f" "$mtime" "$rows" "$active"
  done
fi

if [ -f rt_run.csv ]; then
  mtime="$(stat -c '%y' rt_run.csv | cut -d'.' -f1)"
  read -r rows active < <(awk -F, 'NR>1{n++; if(($34+0)!=0)a++} END{print n+0, a+0}' rt_run.csv)
  printf "%-34s %-17s %8s %8s\n" "rt_run.csv" "$mtime" "$rows" "$active"
fi

echo
latest_active=""
if [ ${#files[@]} -gt 0 ]; then
  while read -r f; do
    [ -f "$f" ] || continue
    active="$(awk -F, 'NR>1{if(($34+0)!=0)a++} END{print a+0}' "$f")"
    if [ "$active" -gt 0 ]; then
      latest_active="$f"
      break
    fi
  done < <(ls -1t "${files[@]}")
fi

if [ -n "${latest_active:-}" ]; then
  echo "latest_with_motion=$latest_active"
else
  echo "latest_with_motion=<none>"
fi
