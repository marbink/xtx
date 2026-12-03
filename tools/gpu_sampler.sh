#!/usr/bin/env bash
# GPU telemetry sampler for the full-GPU window: every 0.5 s appends
#   epoch  step  vram_used_MiB  sclk_MHz  power_W  temp_C  busy_pct
# to OUT (tab separated). The current step name is read from STEPFILE (written by tools/m4_full_gpu.sh), so peaks can
# be attributed per step (tools/m4_summary.py). Runs until killed. Usage: tools/gpu_sampler.sh OUT STEPFILE
OUT=$1; STEPFILE=$2
DEV=$(dirname "$(ls /sys/class/drm/card*/device/mem_info_vram_used | head -1)")
HW=$(ls -d $DEV/hwmon/hwmon* 2>/dev/null | head -1)
rd() { cat "$1" 2>/dev/null || echo 0; }
while true; do
  v=$(( $(rd $DEV/mem_info_vram_used) / 1048576 ))
  f=$(( $(rd $HW/freq1_input) / 1000000 ))
  p=$(( $(rd $HW/power1_average) / 1000000 ))
  t=$(( $(rd $HW/temp1_input) / 1000 ))
  b=$(rd $DEV/gpu_busy_percent)
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%s.%N)" "$(cat $STEPFILE 2>/dev/null || echo none)" $v $f $p $t $b >> $OUT
  sleep 0.5
done
