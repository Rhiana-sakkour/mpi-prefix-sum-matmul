# Results

## Task 1C - Test status (N=2048)
```
prefix_sum_manual -np 1: Test PASSED
prefix_sum_manual -np 2: Test PASSED
prefix_sum_manual -np 4: Test PASSED
prefix_sum_exscan -np 1: Test PASSED
prefix_sum_exscan -np 2: Test PASSED
prefix_sum_exscan -np 4: Test PASSED
```

## Prefix-sum logic line counts (code lines between markers)

- prefix_sum_manual.c : 18
- prefix_sum_exscan.c : 8

## Prefix-sum timing, N=2048, median of 3 (seconds)

| np | manual | exscan |
|----|--------|--------|
| 1 | 0.000023249 | 0.000024279 |
| 2 | 0.000083642 | 0.000092011 |
| 4 | 0.000260220 | 0.000338231 |
| 8 | 0.006584407 | 0.009438522 |
| 16 | 0.147524654 | 0.321833621 |

## Task 2B - matmul correctness
```
N=4 -np 1: Test PASSED
N=4 -np 2: Test PASSED
N=4 -np 4: Test PASSED
N=8 -np 1: Test PASSED
N=8 -np 2: Test PASSED
N=8 -np 4: Test PASSED
N=4 -np 8:
Error: N (4) is not divisible by the number of processes (8). Aborting.
with errorcode 1.
```

## Task 2C - matmul timing, N=256, median of 3 (seconds)

| np | Time (s) |
|----|----------|
| 1 | 0.048973087 |
| 2 | 0.064259754 |
| 4 | 0.043247290 |
| 8 | 0.051286586 |
| 16 | 0.354389675 |
