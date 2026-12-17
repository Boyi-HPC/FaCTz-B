#!/bin/bash
# CS 660 final project on LCC: build FaCTz-B V1.5 / V1.6 and reproduce the main table (critical points and
# throughput on Ocean and CESM-ATM TAUX/TAUY) with reproduce_cs660.sh.
#   submit:  sbatch run_lcc_cs660.sbatch          A100:  sbatch -p A2V80_ICE56M256_L run_lcc_cs660.sbatch
# Status: written for LCC, not run there (the results in the report come from an RTX 3080).
# Before submitting, on the login node: put TAUX_1_1800_3600.f32 and TAUY_1_1800_3600.f32 (SDRBench CESM-ATM
# 1800x3600) into TAU_DIR; install nvCOMP (pip install --user nvidia-nvcomp-cu12) and set NVCOMP_ROOT to its
# libnvcomp directory; make sure CMake >= 3.21 and zstd's CMake package are available (module avail cmake);
# then `module load ccs/cuda/12.2.0_535.54.03` and run ./build_script.sh once so that the pinned FTK is
# installed (needs git and network access; it also compiles every version of the project once). Pass the
# paths with sbatch --export=ALL,TAU_DIR=...,NVCOMP_ROOT=...,PYTHON=<python3 with numpy> if they differ.
#SBATCH -J cs660-factzb
#SBATCH -p V4V32_SKY32M192_L        # V100 32 GB; A100 80 GB: A2V80_ICE56M256_L
#SBATCH -A gel_bzh259_f26cs660       # GPU account of the CS660 class project
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 01:00:00
#SBATCH -o cs660-factzb-%j.out

TAU_DIR=${TAU_DIR:-$SCRATCH/cs660/1800x3600}
NVCOMP_ROOT=${NVCOMP_ROOT:-$HOME/.local/lib/python3.9/site-packages/nvidia/libnvcomp}

module load ccs/cuda/12.2.0_535.54.03
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}" || exit 1
echo "node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
SKIP_FTK_BUILD=1 TAU_DIR="$TAU_DIR" NVCOMP_ROOT="$NVCOMP_ROOT" OUT=build/cs660/results_lcc ./reproduce_cs660.sh
