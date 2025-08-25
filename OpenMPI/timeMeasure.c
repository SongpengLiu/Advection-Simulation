#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int main(int argc, char *argv[])
{
    // Initialization
    int buffer_length = 1;
    int buffer_length2 = 10000;
    MPI_Init(&argc, &argv);

    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    int total = 10000;
    double times1[total];
    double times2[total];
    double *send_buffer, *recv_buffer;
    send_buffer = malloc(buffer_length * sizeof(double));
    recv_buffer = malloc(buffer_length * sizeof(double));
    double *send_buffer2, *recv_buffer2;
    send_buffer2 = malloc(buffer_length2 * sizeof(double));
    recv_buffer2 = malloc(buffer_length2 * sizeof(double));
    for (int round = 0; round < total; round++)
    {
        for (int j = 0; j < buffer_length; j++)
            send_buffer[j] = rank / 10;

        double start = MPI_Wtime();

        if (rank == 0)
        {
            MPI_Send(send_buffer, buffer_length, MPI_DOUBLE, 1, 0, MPI_COMM_WORLD);
        }
        else if (rank == 1)
        {
            MPI_Recv(recv_buffer, buffer_length, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
        // }
        double time = MPI_Wtime() - start;
        times1[round] = time;

        MPI_Barrier(MPI_COMM_WORLD);

        for (int j = 0; j < buffer_length2; j++)
            send_buffer2[j] = rank / 10;

        start = MPI_Wtime();
        if (rank == 0)
        {
            MPI_Send(send_buffer2, buffer_length2, MPI_DOUBLE, 1, 0, MPI_COMM_WORLD);
        }
        else if (rank == 1)
        {
            MPI_Recv(recv_buffer2, buffer_length2, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
        time = MPI_Wtime() - start;
        times2[round] = time;
    }
    double average1 = 0, average2 = 0;
    for (int i = 0; i < total; i++)
    {
        average1 = average1 + times1[i];
        average2 = average2 + times2[i];
    }
    average1 = average1 / total;
    average2 = average2 / total;
    if (rank == 0)
        printf("time1: %.2e , time2: %.2e s \n", average1, average2);

    free(send_buffer);
    free(recv_buffer);
    free(send_buffer2);
    free(recv_buffer2);
    MPI_Finalize();
    return 0;
}
