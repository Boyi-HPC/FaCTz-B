#!/bin/bash
# Before/after benchmark: V1.5 (Huffman and ANS back ends) against V1.6 (fixed-length back end).
#
#   benchmark_v15_v16.sh BIN_DIR OUT_DIR NAME U V R1 R2 EB [RUNS]
#
# Every repetition runs all variants once, one after the other, so that slow drifts of the machine hit
# all variants alike; the starting variant rotates from one repetition to the next, so that every variant
# runs in every position equally often (use a multiple of the number of variants for RUNS). Each program
# is a fresh process that warms itself up on a small synthetic field and then times one compression (or
# decompression) of the real field: the protocol V1.5 already uses. V1.5 files are decoded by
# decpszg_2d_v1_5_r512 (the V1.5 decoder with the radius its compressor uses; the stock decoder does not
# round-trip, see ../V1.5/V1_5_ANALYSIS.md).
#
# Variants (VARIANTS, space-separated; default "v15_hf v15_ans v16_t16 v16_t8"):
#   v15_hf, v15_ans            cpszg_2d_v1_5 (radius 512)        -> decpszg_2d_v1_5_r512, hf | ans
#   v15r4096_hf, v15r4096_ans  cpszg_2d_v1_5_r4096 (radius 4096) -> decpszg_2d_v1_5_r4096, hf | ans
#   v16_t<N>                   cpszg_2d_v1_6 with tile N          -> decpszg_2d_v1_6
# BIN_DIR must hold the programs of the chosen variants (the _r4096 pair is built from ../V1.5). An unknown
# variant name stops the script before anything runs.
#
# After the timed runs every variant is checked once: the last compressed file is decoded again (untimed,
# up to 5 attempts, because the V1.5 Huffman decoder sometimes stops in its own warm-up), then the
# critical points are compared and, for V1.6, every point is checked against its bound. If CP_CHECK_PYTHON
# names a Python interpreter with numpy, every variant also gets the independent whole-domain check
# check_critical_points.py (check_cp.log, exit 0 = no triangle changed state).
#
# Files per variant directory: c_<i>.log and d_<i>.log (repetition i), order.txt (repetition and position
# of every run), failures.txt (runs that exited with an error; they have no time in the summary),
# verify_decode.log, verify.log, check.log, [check_cp.log,] size.txt. A timed session (RUNS > 0) first
# deletes the logs of an earlier session in the same directory; RUNS = 0 repeats only the verification of
# the existing files.
set -u
if [ $# -lt 8 ]; then
  echo "Usage: $0 BIN_DIR OUT_DIR NAME U V R1 R2 EB [RUNS]" >&2
  exit 1
fi
SCRIPT_DIR=$(dirname "$(realpath "$0")")
BIN=$(realpath "$1"); OUT=$2; NAME=$3; U=$(realpath "$4"); V=$(realpath "$5"); R1=$6; R2=$7; EB=$8; RUNS=${9:-32}
read -r -a VARIANTS <<< "${VARIANTS:-v15_hf v15_ans v16_t16 v16_t8}"
NV=${#VARIANTS[@]}
if [ "$NV" -eq 0 ]; then
  echo "VARIANTS is empty" >&2
  exit 1
fi
for v in "${VARIANTS[@]}"; do
  case $v in
    v15_hf|v15_ans|v15r4096_hf|v15r4096_ans|v16_t*) ;;
    *) echo "unknown variant $v (known: v15_hf v15_ans v15r4096_hf v15r4096_ans v16_t<N>)" >&2; exit 1 ;;
  esac
done
mkdir -p "$OUT/$NAME" && cd "$OUT/$NAME" || exit 1
for v in "${VARIANTS[@]}"; do mkdir -p "$v"; ln -sf "$U" "$v/U.dat"; ln -sf "$V" "$v/V.dat"; done
if [ "$RUNS" -gt 0 ]; then
  for v in "${VARIANTS[@]}"; do rm -f "$v"/c_*.log "$v"/d_*.log "$v/failures.txt" "$v/order.txt"; done
  echo "$RUNS" > runs.txt
fi

compress() { # variant
  case $1 in
    v15_hf)       "$BIN/cpszg_2d_v1_5" U.dat V.dat "$R1" "$R2" "$EB" hf ;;
    v15_ans)      "$BIN/cpszg_2d_v1_5" U.dat V.dat "$R1" "$R2" "$EB" ans ;;
    v15r4096_hf)  "$BIN/cpszg_2d_v1_5_r4096" U.dat V.dat "$R1" "$R2" "$EB" hf ;;
    v15r4096_ans) "$BIN/cpszg_2d_v1_5_r4096" U.dat V.dat "$R1" "$R2" "$EB" ans ;;
    v16_t*)       "$BIN/cpszg_2d_v1_6" U.dat V.dat "$R1" "$R2" "$EB" "${1#v16_t}" ;;
    *)            echo "unknown variant $1" >&2; return 2 ;;
  esac
}
decompress() { # variant
  case $1 in
    v15_hf)       "$BIN/decpszg_2d_v1_5_r512" U.dat.cucpsz U.out V.out hf ;;
    v15_ans)      "$BIN/decpszg_2d_v1_5_r512" U.dat.cucpsz U.out V.out ans ;;
    v15r4096_hf)  "$BIN/decpszg_2d_v1_5_r4096" U.dat.cucpsz U.out V.out hf ;;
    v15r4096_ans) "$BIN/decpszg_2d_v1_5_r4096" U.dat.cucpsz U.out V.out ans ;;
    v16_t*)       "$BIN/decpszg_2d_v1_6" U.dat.flcpsz U.out V.out ;;
    *)            echo "unknown variant $1" >&2; return 2 ;;
  esac
}

for i in $(seq 1 "$RUNS"); do
  for k in $(seq 0 $((NV - 1))); do
    v=${VARIANTS[$(( (i - 1 + k) % NV ))]}
    echo "$i $((k + 1))" >> "$v/order.txt"
    (cd "$v" && compress "$v" > "c_$i.log" 2>&1) || { echo "compress failed: $v run $i" >&2; echo "compress $i" >> "$v/failures.txt"; }
    (cd "$v" && decompress "$v" > "d_$i.log" 2>&1) || { echo "decompress failed: $v run $i" >&2; echo "decompress $i" >> "$v/failures.txt"; }
  done
done

for v in "${VARIANTS[@]}"; do
  rm -f "$v/U.out" "$v/V.out"
  for attempt in 1 2 3 4 5; do
    (cd "$v" && decompress "$v" > verify_decode.log 2>&1) && break
    echo "verification decode failed: $v attempt $attempt" >&2
    rm -f "$v/U.out" "$v/V.out"
  done
  (cd "$v" && "$BIN/factz_verify_cpszg_2d" U.dat V.dat U.out V.out "$R1" "$R2" > verify.log 2>&1; echo "exit=$?" >> verify.log)
  if [ -n "${CP_CHECK_PYTHON:-}" ]; then
    (cd "$v" && "$CP_CHECK_PYTHON" "$SCRIPT_DIR/check_critical_points.py" U.dat V.dat U.out V.out "$R1" "$R2" > check_cp.log 2>&1; echo "exit=$?" >> check_cp.log)
  fi
  case $v in
    v16_t*) (cd "$v" && "$BIN/factz_check_flcpsz_2d" U.dat V.dat U.dat.flcpsz U.out V.out > check.log 2>&1; echo "exit=$?" >> check.log)
            stat -c %s "$v/U.dat.flcpsz" > "$v/size.txt" ;;
    *)      stat -c %s "$v/U.dat.cucpsz" > "$v/size.txt" ;;
  esac
done
echo "done: $OUT/$NAME ($RUNS repetitions of: ${VARIANTS[*]})"
