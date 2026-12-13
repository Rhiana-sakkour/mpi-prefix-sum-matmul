/*
 * prefix_sum_manual.c  -  Task 1A
 * Global (inclusive) prefix sum of 2048 ints using ONLY local loops,
 * MPI_Scatter and MPI_Gather (no MPI_Scan / MPI_Exscan).
 *
 * Build: mpicc -O2 -o prefix_sum_manual prefix_sum_manual.c
 * Run:   mpirun -np 4 ./prefix_sum_manual
 */
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define N 2048

int main(int argc, char **argv)
{
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (N % size != 0) {
        if (rank == 0)
            fprintf(stderr, "Error: N (%d) must be divisible by np (%d)\n", N, size);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int chunk = N / size;

    int *data = NULL, *result = NULL;
    if (rank == 0) {
        data = malloc(N * sizeof(int));
        result = malloc(N * sizeof(int));
        srand(12345);
        for (int i = 0; i < N; i++) data[i] = rand() % 11;   /* 0..10 */
    }
    int *local = malloc(chunk * sizeof(int));

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    MPI_Scatter(data, chunk, MPI_INT, local, chunk, MPI_INT, 0, MPI_COMM_WORLD);

    /* BEGIN PREFIX LOGIC */
    for (int i = 1; i < chunk; i++)
        local[i] += local[i - 1];                 /* local inclusive scan */
    int total = local[chunk - 1];                 /* this rank's chunk sum */

    int *totals = NULL, *offsets = NULL;
    if (rank == 0) {
        totals = malloc(size * sizeof(int));
        offsets = malloc(size * sizeof(int));
    }
    MPI_Gather(&total, 1, MPI_INT, totals, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        offsets[0] = 0;
        for (int r = 1; r < size; r++)
            offsets[r] = offsets[r - 1] + totals[r - 1];   /* exclusive scan */
    }
    int offset;
    MPI_Scatter(offsets, 1, MPI_INT, &offset, 1, MPI_INT, 0, MPI_COMM_WORLD);
    for (int i = 0; i < chunk; i++)
        local[i] += offset;                       /* add global offset */
    /* END PREFIX LOGIC */

    MPI_Gather(local, chunk, MPI_INT, result, chunk, MPI_INT, 0, MPI_COMM_WORLD);

    double t1 = MPI_Wtime(), elapsed = t1 - t0, tmax;
    MPI_Reduce(&elapsed, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        int errors = 0, running = 0;
        for (int i = 0; i < N; i++) {
            running += data[i];
            if (result[i] != running) errors++;
        }
        if (errors == 0) printf("Test PASSED\n");
        else             printf("Test FAILED with %d errors\n", errors);
        printf("np=%d N=%d TIME_SECONDS: %.9f\n", size, N, tmax);
        free(data); free(result); free(totals); free(offsets);
    }
    free(local);
    MPI_Finalize();
    return 0;
}
