#!/bin/bash
# CS 660 final project: build FaCTz-B V1.5 (cuSZ-style back end, quantization radius 512 and 4096) and
# V1.6 (cuSZp-style fixed-length back end, FLB), then reproduce the main table of the report:
#   1. critical points before / after compression (FTK verifier + independent whole-mesh check), and
#   2. GPU-resident compression and decompression throughput,
# on the Ocean field (data/uf.dat, data/vf.dat, in this repository) and CESM-ATM TAUX/TAUY (SDRBench).
#
#   NVCOMP_ROOT=/path/to/libnvcomp TAU_DIR=/path/to/CESM-ATM ./reproduce_cs660.sh
#
# Environment:
#   NVCOMP_ROOT   nvCOMP 5 root with include/nvcomp/ans.hpp and lib64/ (needed by V1.5's ANS coder), e.g. the
#                 pip wheel: pip install --user nvidia-nvcomp-cu12, then $HOME/.local/lib/python3.X/site-packages/nvidia/libnvcomp
#   TAU_DIR       directory with TAUX_1_1800_3600.f32 and TAUY_1_1800_3600.f32 (SDRBench CESM-ATM 1800x3600)
#   ARCH          CUDA architecture number, default: the GPU's compute capability (86 RTX 30xx, 80 A100, 70 V100)
#   RUNS          timed repetitions per variant (default 30; a multiple of 5 so that every variant runs in every
#                 position of a repetition equally often)
#   BUILD_DIR     build directory (default build/cs660)
#   OUT           results directory (default build/cs660/results)
#   PYTHON        python3 with numpy for the whole-mesh check (default python3; the check is skipped without numpy)
#   SKIP_FTK_BUILD=1  reuse external/ftk/install (otherwise build_script.sh installs the pinned FTK first)
# The machine should be otherwise idle while this runs: one call takes 0.25 to 5 ms, so host activity shows
# up in the times. Takes about 5 minutes after the build on an RTX 3080 with RUNS=30.
set -u
cd "$(dirname "$0")" || exit 1
: "${NVCOMP_ROOT:?set NVCOMP_ROOT to the nvCOMP root (include/nvcomp/ans.hpp, lib64/)}"
: "${TAU_DIR:?set TAU_DIR to the directory with TAUX_1_1800_3600.f32 and TAUY_1_1800_3600.f32}"
RUNS=${RUNS:-30}
BUILD_DIR=${BUILD_DIR:-build/cs660}
OUT=${OUT:-$BUILD_DIR/results}
PYTHON=${PYTHON:-python3}
if [ -z "${ARCH:-}" ]; then
  ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' .')
  if [ -z "$ARCH" ]; then ARCH=86; echo "WARNING: could not read the GPU's compute capability; building for sm_86 (set ARCH)" >&2; fi
fi
for f in "$TAU_DIR/TAUX_1_1800_3600.f32" "$TAU_DIR/TAUY_1_1800_3600.f32" data/uf.dat data/vf.dat; do
  [ -f "$f" ] || { echo "missing input: $f" >&2; exit 1; }
done
FTK_CMAKE=$PWD/external/ftk/install/lib/cmake/FTK

echo "== FTK"
if [ "${SKIP_FTK_BUILD:-0}" != 1 ] && [ ! -f "$FTK_CMAKE/FTKConfig.cmake" ]; then
  # build_script.sh installs the pinned FTK and then builds every version of the project into build/ (once).
  echo "installing FTK with build_script.sh (this also builds all versions once, into build/)"
  env -u BUILD_DIR CUDA_ARCHITECTURES="$ARCH" NVCOMP_ROOT="$NVCOMP_ROOT" ./build_script.sh build \
    || [ -f "$FTK_CMAKE/FTKConfig.cmake" ] || { echo "FAILED: build_script.sh could not install FTK" >&2; exit 1; }
fi
[ -f "$FTK_CMAKE/FTKConfig.cmake" ] || { echo "FTK is not installed in external/ftk/install" >&2; exit 1; }

echo "== build V1.5 (radius 512 and 4096) and V1.6, sm_$ARCH, in $BUILD_DIR"
# The FTK include directory is passed explicitly as well: FTKConfig.cmake records the absolute path of the
# place FTK was installed to, which is stale after the repository has been moved.
FTK_INC=$PWD/external/ftk/install/include
mkdir -p "$(dirname "$BUILD_DIR")"
cmake -S . -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
  -DFTK_DIR="$FTK_CMAKE" -DCUCPSZ_NVCOMP_ROOT="$NVCOMP_ROOT" \
  -DCMAKE_CXX_FLAGS="-I$FTK_INC" -DCMAKE_CUDA_FLAGS="-I$FTK_INC" \
  -DFACTZ_BUILD_CUDA_NAIVE=OFF -DFACTZ_BUILD_CUDA_V1=OFF -DFACTZ_BUILD_CUDA_V1_1=OFF -DFACTZ_BUILD_CUDA_V1_2=OFF \
  -DFACTZ_BUILD_CUDA_V1_3=OFF -DFACTZ_BUILD_CUDA_V1_4=OFF -DFACTZ_BUILD_CUDA_V1_5=ON -DFACTZ_BUILD_CUDA_V1_6=ON \
  > "$BUILD_DIR.configure.log" 2>&1 || { echo "FAILED: configure (see $BUILD_DIR.configure.log)" >&2; exit 1; }
cmake --build "$BUILD_DIR" --parallel 8 > "$BUILD_DIR.build.log" 2>&1 || { echo "FAILED: build (see $BUILD_DIR.build.log)" >&2; exit 1; }
BIN=$BUILD_DIR/bin
for p in cpszg_2d_v1_5 decpszg_2d_v1_5_r512 cpszg_2d_v1_5_r4096 decpszg_2d_v1_5_r4096 cpszg_2d_v1_6 decpszg_2d_v1_6 factz_verify_cpszg_2d factz_check_flcpsz_2d; do
  [ -x "$BIN/$p" ] || { echo "FAILED: $BIN/$p was not built" >&2; exit 1; }
done

echo "== benchmark and critical-point verification ($RUNS repetitions per variant)"
export VARIANTS="v15_hf v15_ans v15r4096_hf v15r4096_ans v16_t16"
FAILED=""
src/cuda/V1.6/benchmark_v15_v16.sh "$BIN" "$OUT" ocean data/uf.dat data/vf.dat 2400 3600 0.1 "$RUNS" || FAILED="$FAILED ocean"
src/cuda/V1.6/benchmark_v15_v16.sh "$BIN" "$OUT" cesm_tau "$TAU_DIR/TAUX_1_1800_3600.f32" "$TAU_DIR/TAUY_1_1800_3600.f32" 1800 3600 0.1 "$RUNS" || FAILED="$FAILED cesm_tau"

echo "== whole-mesh critical-point check"
ROOT=$PWD
WHOLE_MESH=1
if "$PYTHON" -c "import numpy" 2>/dev/null; then
  for ds in ocean cesm_tau; do
    if [ $ds = ocean ]; then R1=2400; else R1=1800; fi
    for v in $VARIANTS; do
      log="$ROOT/$OUT/$ds/$v/wholedomain.log"
      if ! cd "$ROOT/$OUT/$ds/$v"; then FAILED="$FAILED wholemesh_${ds}_$v"; continue; fi
      "$PYTHON" "$ROOT/src/cuda/V1.6/check_critical_points.py" U.dat V.dat U.out V.out $R1 3600 > "$log" 2>&1; echo "exit=$?" >> "$log"
      cd "$ROOT" || exit 1
      printf "%-9s %-13s %s\n" $ds $v "$(grep -E '^ *whole domain' "$log" | sed 's/  */ /g') $(tail -n 1 "$log")"
      grep -q "exit=0" "$log" || FAILED="$FAILED wholemesh_${ds}_$v"
    done
  done
else
  WHOLE_MESH=0
  echo "numpy is not available for PYTHON=$PYTHON: the whole-mesh check was NOT run (set PYTHON to a python3 with numpy)"
fi

echo "== summary"
RUNS_CSV="$OUT/runs.csv" python3 src/cuda/V1.6/summarize_benchmark.py "$OUT" ocean 2400 3600 cesm_tau 1800 3600 > "$OUT/summary.md" || FAILED="$FAILED summary"
for ds in ocean cesm_tau; do for v in $VARIANTS; do
  grep -q "result: PASS" "$OUT/$ds/$v/verify.log" || FAILED="$FAILED ftk_${ds}_$v"
  case $v in v16_t*) grep -q "^exit=0" "$OUT/$ds/$v/check.log" 2>/dev/null || FAILED="$FAILED bound_${ds}_$v" ;; esac
  if [ -s "$OUT/$ds/$v/failures.txt" ]; then echo "runs that failed ($ds $v):"; cat "$OUT/$ds/$v/failures.txt"; FAILED="$FAILED runs_${ds}_$v"; fi
done; done
# Main table: per dataset the critical points, the CUDA-event times and V1.6's speed-ups.
python3 - "$OUT/summary.md" <<'EOF'
import sys
text = open(sys.argv[1]).read()
for sec in text.split("\n## ")[0:]:
    sec = sec.lstrip("# ")
    lines = sec.splitlines()
    print("\n## " + lines[0])
    def table(after):
        if after not in sec:
            return
        rest = sec[sec.index(after):].splitlines()
        start = next(i for i, l in enumerate(rest) if l.startswith("|"))
        for l in rest[start:]:
            if not l.startswith("|"):
                break
            print(l)
        print()
    table("Correctness of the file")
    table("CUDA-event time:")
    table("V1.6 against V1.5.")
EOF
[ $? -eq 0 ] || FAILED="$FAILED print"
echo "(full tables: $OUT/summary.md, one line per run: $OUT/runs.csv)"
if [ -n "$FAILED" ]; then echo "FAILED:$FAILED"; exit 1; fi
if [ "$WHOLE_MESH" = 0 ]; then
  echo "FTK VERIFIER AND BOUND CHECK PASSED for every variant; the whole-mesh check was NOT run (no numpy)"
  exit 3
fi
echo "ALL CHECKS PASSED: every critical point preserved by every variant on both fields (FTK verifier and whole-mesh check)"
