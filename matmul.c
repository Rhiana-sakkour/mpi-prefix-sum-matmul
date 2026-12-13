/*
 * matmul.c  -  Task 2A
 * C = A * B with row-block decomposition.
 *   A[i][j] = i + j,  B = identity  =>  C must equal A.
 * Flat 1D row-major arrays. Uses MPI_Bcast (B), MPI_Scatter (A), MPI_Gather (C).
 *
 * Build: mpicc -O2 -o matmul matmul.c
 * Run:   mpirun -np 4 ./matmul [N]     (default N = 256)
 */
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int main(int argc, char **argv)
{
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int n = 256;
    if (argc > 1) n = atoi(argv[1]);
    if (n <= 0) {
        if (rank == 0) fprintf(stderr, "Error: invalid N\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    if (n % size != 0) {
        if (rank == 0)
            fprintf(stderr, "Error: N (%d) is not divisible by the number of "
                            "processes (%d). Aborting.\n", n, size);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int rows = n / size;

    int *A = NULL, *C = NULL;
    int *B = malloc((size_t)n * n * sizeof(int));
    int *A_local = malloc((size_t)rows * n * sizeof(int));
    int *C_local = malloc((size_t)rows * n * sizeof(int));

    if (rank == 0) {
        A = malloc((size_t)n * n * sizeof(int));
        C = malloc((size_t)n * n * sizeof(int));
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) {
                A[i * n + j] = i + j;
                B[i * n + j] = (i == j) ? 1 : 0;
            }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    MPI_Scatter(A, rows * n, MPI_INT, A_local, rows * n, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(B, n * n, MPI_INT, 0, MPI_COMM_WORLD);

    /* Purely local computation: no MPI calls */
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < n; j++) {
            int sum = 0;
            for (int k = 0; k < n; k++)
                sum += A_local[i * n + k] * B[k * n + j];
            C_local[i * n + j] = sum;
        }

    MPI_Gather(C_local, rows * n, MPI_INT, C, rows * n, MPI_INT, 0, MPI_COMM_WORLD);

    double t1 = MPI_Wtime(), elapsed = t1 - t0, tmax;
    MPI_Reduce(&elapsed, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        int errors = 0;
        for (long idx = 0; idx < (long)n * n; idx++)
            if (C[idx] != A[idx]) errors++;
        if (errors == 0) printf("Test PASSED\n");
        else             printf("Test FAILED with %d errors\n", errors);
        printf("np=%d N=%d TIME_SECONDS: %.9f\n", size, n, tmax);
        free(A); free(C);
    }
    free(B); free(A_local); free(C_local);
    MPI_Finalize();
    return 0;
}
