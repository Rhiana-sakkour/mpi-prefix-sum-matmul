#!/usr/bin/env bash
# Builds everything, runs all required experiments, writes results.md
# Usage: bash run_all.sh
# OpenMPI with fewer cores than ranks: MPIRUN_FLAGS="--oversubscribe" (default)
# MPICH: export MPIRUN_FLAGS=""
MPIRUN_FLAGS="${MPIRUN_FLAGS---oversubscribe}"
OUT=results.md
set -u

mpicc -O2 -o prefix_sum_manual prefix_sum_manual.c || exit 1
mpicc -O2 -o prefix_sum_exscan prefix_sum_exscan.c || exit 1
mpicc -O2 -o matmul matmul.c || exit 1

run() { mpirun $MPIRUN_FLAGS -np "$@" 2>&1; }

median_time() {   # args: np cmd...   -> median of 3 runs
  local np=$1; shift
  for _ in 1 2 3; do
    run "$np" "$@" | grep -o 'TIME_SECONDS: .*' | awk '{print $2}'
  done | sort -g | sed -n 2p
}

count_logic() {   # non-blank, non-comment lines between markers
  sed -n '/BEGIN PREFIX LOGIC/,/END PREFIX LOGIC/p' "$1" \
    | grep -v 'PREFIX LOGIC' | grep -v '^[[:space:]]*$' \
    | grep -v '^[[:space:]]*/[/*]' | wc -l
}

{
echo "# Results"; echo
echo "## Task 1C - Test status (N=2048)"; echo '```'
for p in prefix_sum_manual prefix_sum_exscan; do
  for np in 1 2 4; do
    echo "$p -np $np: $(run $np ./$p | grep -E 'Test')"
  done
done
echo '```'; echo
echo "## Prefix-sum logic line counts (code lines between markers)"; echo
echo "- prefix_sum_manual.c : $(count_logic prefix_sum_manual.c)"
echo "- prefix_sum_exscan.c : $(count_logic prefix_sum_exscan.c)"; echo
echo "## Prefix-sum timing, N=2048, median of 3 (seconds)"; echo
echo "| np | manual | exscan |"; echo "|----|--------|--------|"
for np in 1 2 4 8 16; do
  echo "| $np | $(median_time $np ./prefix_sum_manual) | $(median_time $np ./prefix_sum_exscan) |"
done
echo
echo "## Task 2B - matmul correctness"; echo '```'
for n in 4 8; do for np in 1 2 4; do
  echo "N=$n -np $np: $(run $np ./matmul $n | grep -E 'Test')"
done; done
echo "N=4 -np 8:"; run 8 ./matmul 4 | grep -i -E 'error|divisible' | head -2
echo '```'; echo
echo "## Task 2C - matmul timing, N=256, median of 3 (seconds)"; echo
echo "| np | Time (s) |"; echo "|----|----------|"
for np in 1 2 4 8 16; do
  echo "| $np | $(median_time $np ./matmul 256) |"
done
} | tee "$OUT"
echo; echo "Saved to $OUT. Also note: nproc=$(nproc 2>/dev/null)"
