// CUDA parallel 2D advection solver module

#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include "serAdvect.h" // advection parameters
#include <unistd.h>

static int M, N, Gx, Gy, Bx, By, totalThreads; // local store of problem parameters
static int verbosity;

struct CoefficientUnit
{
  double cim1, ci0, cip1, cjm1, cj0, cjp1;
};

// sets up parameters above
void init_parallel_parameter_values(int M_, int N_, int Gx_, int Gy_, int Bx_, int By_,
                                    int verb)
{
  M = M_, N = N_;
  Gx = Gx_;
  Gy = Gy_;
  Bx = Bx_;
  By = By_;
  verbosity = verb;
  totalThreads = Gx * Gy * Bx * By;
} // init_parallel_parameter_values()

__host__ __device__ static void calculate_and_update_coefficients(double v, double *cm1, double *c0, double *cp1)
{
  double v2 = v / 2.0;
  *cm1 = v2 * (v + 1.0);
  *c0 = 1.0 - v * v;
  *cp1 = v2 * (v - 1.0);
}

__global__ void test()
{
  int id = threadIdx.x + blockIdx.x * blockDim.x;
  printf(" id: %d", id);
}

__global__ void update_boundary_vertical_no_parallel(double *u, int ldu, int M, int N)
{
  memcpy(u, &u[M * ldu], ldu * sizeof(double));
  memcpy(&u[(M + 1) * ldu], &u[ldu], ldu * sizeof(double));
}
__global__ void update_boundary_vertical(double *u, int ldu, int M, int N, int totalThreads)
{
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  int size = ldu / totalThreads;
  if (tid < ldu % totalThreads)
  {
    size++;
  }
  if (size <= 0)
  {
    return;
  }
  if (tid < ldu % totalThreads)
  {
    memcpy(&u[tid * size], &u[(M * ldu) + tid * size], size * sizeof(double));
    memcpy(&u[(M + 1) * ldu + tid * size], &u[ldu + tid * size], size * sizeof(double));
  }
  else
  {
    memcpy(&u[tid * (ldu / totalThreads) + (ldu % totalThreads)], &u[(M * ldu) + tid * (ldu / totalThreads) + (ldu % totalThreads)], size * sizeof(double));
    memcpy(&u[(M + 1) * ldu + tid * (ldu / totalThreads) + (ldu % totalThreads)], &u[ldu + tid * (ldu / totalThreads) + (ldu % totalThreads)], size * sizeof(double));
  }
}

__global__ void update_boundary_horizon(double *u, int ldu, int M, int N, int totalThreads)
{
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  int height = M + 2;
  int size = height / totalThreads;
  if (tid < height % totalThreads)
  {
    size++;
  }
  if (size <= 0)
  {
    return;
  }
  if (tid < height % totalThreads)
  {
    for (int i = 0; i < size; i++)
    {
      u[(i + tid * size) * ldu] = u[(i + tid * size) * ldu + N];
      u[(i + tid * size) * ldu + N + 1] = u[(i + tid * size) * ldu + 1];
    }
  }
  else
  {
    for (int i = 0; i < size; i++)
    {
      u[(i + (tid * size + height % totalThreads)) * ldu] = u[(i + (tid * size + height % totalThreads)) * ldu + N];
      u[(i + (tid * size + height % totalThreads)) * ldu + N + 1] = u[(i + (tid * size + height % totalThreads)) * ldu + 1];
    }
  }
}

__global__ void update_advection_field_2D(double *out, double *in, int M, int N, int totalThreads, int P, int Q, double Ux, double Uy)
{
  int thread = threadIdx.x + blockIdx.x * blockDim.x;
  // int all = omp_get_num_threads();
  int height, width;
  int ldu = N + 2;
  int x = thread % Q;
  int y = thread / Q;
  double cim1, ci0, cip1, cjm1, cj0, cjp1;
  calculate_and_update_coefficients(Ux, &cim1, &ci0, &cip1);
  calculate_and_update_coefficients(Uy, &cjm1, &cj0, &cjp1);

  // calculate the local height and width
  height = M / P;
  if (y < M % P)
  {
    height++;
  }
  width = N / Q;
  if (x < N % Q)
  {
    width++;
  }

  if (width <= 0 || height <= 0)
  {
    return;
  }

  int start = 0; // calculate start;
  if (y < M % P)
  {
    start = y * height * ldu + ldu;
  }
  else
  {
    start = (y * (M / P) + M % P) * ldu + ldu;
  }

  if (x < N % Q)
  {
    start = start + x * width + 1;
  }
  else
  {
    start = start + x * (N / Q) + (N % Q) + 1;
  }

  for (int i = 0; i < height; i++)
  {
    for (int j = 0; j < width; j++)
    {
      out[start + (i)*ldu + j] =
          cim1 * (cjm1 * in[start + (i - 1) * ldu + (j - 1)] + cj0 * in[start + (i - 1) * ldu + j] +
                  cjp1 * in[start + (i - 1) * ldu + (j + 1)]) +
          ci0 * (cjm1 * in[start + i * ldu + (j - 1)] + cj0 * in[start + i * ldu + j] +
                 cjp1 * in[start + i * ldu + (j + 1)]) +
          cip1 * (cjm1 * in[start + (i + 1) * ldu + (j - 1)] + cj0 * in[start + (i + 1) * ldu + j] +
                  cjp1 * in[start + (i + 1) * ldu + (j + 1)]);
    }
  }
}

__global__ void update_advection_field_2D_optimized(double *out, double *in, int M, int N, int totalThreads, int P, int Q, CoefficientUnit co)
{
  int thread = threadIdx.x + blockIdx.x * blockDim.x;
  int height, width;
  int ldu = N + 2;
  int x = thread % Q;
  int y = thread / Q;

  // calculate the local height and width
  height = M / P;
  if (y < M % P)
  {
    height++;
  }
  width = N / Q;
  if (x < N % Q)
  {
    width++;
  }

  if (width <= 0 || height <= 0)
  {
    return;
  }

  int start = 0; // calculate start;
  if (y < M % P)
  {
    start = y * height * ldu + ldu;
  }
  else
  {
    start = (y * (M / P) + M % P) * ldu + ldu;
  }

  if (x < N % Q)
  {
    start = start + x * width + 1;
  }
  else
  {
    start = start + x * (N / Q) + (N % Q) + 1;
  }

  for (int i = 0; i < height; i++)
  {
    for (int j = 0; j < width; j++)
    {
      out[start + (i)*ldu + j] =
          co.cim1 * (co.cjm1 * in[start + (i - 1) * ldu + (j - 1)] + co.cj0 * in[start + (i - 1) * ldu + j] +
                     co.cjp1 * in[start + (i - 1) * ldu + (j + 1)]) +
          co.ci0 * (co.cjm1 * in[start + i * ldu + (j - 1)] + co.cj0 * in[start + i * ldu + j] +
                    co.cjp1 * in[start + i * ldu + (j + 1)]) +
          co.cip1 * (co.cjm1 * in[start + (i + 1) * ldu + (j - 1)] + co.cj0 * in[start + (i + 1) * ldu + j] +
                     co.cjp1 * in[start + (i + 1) * ldu + (j + 1)]);
    }
  }
}

void statistic()
{
  cudaDeviceProp prop;
  int count;
  HANDLE_ERROR(cudaGetDeviceCount(&count));
  printf("GPU number: %d\n", count);
  HANDLE_ERROR(cudaGetDeviceProperties(&prop, 0));
  printf("Max threads on a block: %d \n", prop.maxThreadsPerBlock);
  printf("Max block dimension numbers: %d %d %d\n", prop.maxGridSize[0], prop.maxGridSize[1], prop.maxGridSize[2]);
}

// evolve advection over reps timesteps, with (u,ldu) containing the field
// parallel (2D decomposition) variant
void run_parallel_cuda_advection_2D_decomposition(int reps, double *u, int ldu)
{
  double *v;
  int ldv = ldu;
  HANDLE_ERROR(cudaMalloc(&v, (M + 2) * (N + 2) * sizeof(double)));
  double Ux = Velx * dt / deltax, Uy = Vely * dt / deltay;

  for (int i = 0; i < reps; i++)
  {
    update_boundary_vertical<<<Gx * Gy, Bx * By>>>(u, ldu, M, N, totalThreads);
    update_boundary_horizon<<<Gx * Gy, Bx * By>>>(u, ldu, M, N, totalThreads);
    update_advection_field_2D<<<Gx * Gy, Bx * By>>>(v, u, M, N, totalThreads, Gy * By, Gx * Bx, Ux, Uy);
    HANDLE_ERROR(cudaMemcpy(u, v, (M + 2) * (N + 2) * sizeof(double), cudaMemcpyDeviceToDevice));
  }

  HANDLE_ERROR(cudaFree(v));

} // run_parallel_cuda_advection_2D_decomposition()

// ... optimized parallel variant
void run_parallel_cuda_advection_optimized(int reps, double *u, int ldu, int w)
{
  double *v;
  int ldv = ldu;
  struct CoefficientUnit c;
  HANDLE_ERROR(cudaMalloc(&v, (M + 2) * (N + 2) * sizeof(double)));

  double Ux = Velx * dt / deltax, Uy = Vely * dt / deltay;
  double cim1, ci0, cip1, cjm1, cj0, cjp1;
  calculate_and_update_coefficients(Ux, &cim1, &ci0, &cip1);
  calculate_and_update_coefficients(Uy, &cjm1, &cj0, &cjp1);
  c.ci0 = ci0;
  c.cim1 = cim1;
  c.cip1 = cip1;
  c.cjm1 = cjm1;
  c.cj0 = cj0;
  c.cjp1 = cjp1;

  int s;
  for (s = 0; s < reps; s++)
  {
    if (s % 2 == 0)
    {
      update_boundary_vertical<<<Gx * Gy, Bx * By>>>(u, ldu, M, N, totalThreads);
      update_boundary_horizon<<<Gx * Gy, Bx * By>>>(u, ldu, M, N, totalThreads);
      update_advection_field_2D_optimized<<<Gx * Gy, Bx * By>>>(v, u, M, N, totalThreads, Gy * By, Gx * Bx, c);
    }
    else
    {
      update_boundary_vertical<<<Gx * Gy, Bx * By>>>(v, ldu, M, N, totalThreads);
      update_boundary_horizon<<<Gx * Gy, Bx * By>>>(v, ldu, M, N, totalThreads);
      update_advection_field_2D_optimized<<<Gx * Gy, Bx * By>>>(u, v, M, N, totalThreads, Gy * By, Gx * Bx, c);
    }
  }
  if (s % 2 == 1)
    HANDLE_ERROR(cudaMemcpy(u, v, (M + 2) * (N + 2) * sizeof(double), cudaMemcpyDeviceToDevice));

  HANDLE_ERROR(cudaFree(v));

} // run_parallel_cuda_advection_optimized()
