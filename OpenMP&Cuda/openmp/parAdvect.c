// OpenMP parallel 2D advection solver module

#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <omp.h>
#include "serAdvect.h" // advection parameters
#include <string.h>
#include <stdbool.h>

static int M, N, P, Q;
static int verbosity;

// sets up parameters above
void init_parallel_parameter_values(int M_, int N_, int P_, int Q_, int verb)
{
  M = M_, N = N_;
  P = P_, Q = Q_;
  verbosity = verb;
} // init_parallel_parameter_values()

void omp_update_boundary_1D_decomposition(double *u, int ldu)
{

  memcpy(u, &u[M * ldu], ldu * sizeof(double));
  memcpy(&u[(M + 1) * ldu], &u[ldu], ldu * sizeof(double));

  for (int i = 0; i < M + 2; i++)
  { // left and right sides of halo
    u[i * ldu] = u[i * ldu + N];
    u[i * ldu + N + 1] = u[i * ldu + 1];
  }
}

void omp_update_advection_field_1D_decomposition(double *u, int ldu, double *v, int ldv)
{

  double Ux = Velx * dt / deltax, Uy = Vely * dt / deltay;
  double cim1, ci0, cip1, cjm1, cj0, cjp1;
  calculate_and_update_coefficients(Ux, &cim1, &ci0, &cip1);
  calculate_and_update_coefficients(Uy, &cjm1, &cj0, &cjp1);

#pragma omp parallel default(shared)
  {
    int tid = omp_get_thread_num();
    int threads = omp_get_num_threads();
    int size = M / threads;
    int start;
    if (tid < M % threads)
    {
      size++;
    }
    if (tid < M % threads)
    {
      start = tid * size;
    }
    else
    {
      start = tid * (M / threads) + M % threads;
    }
    for (int i = start; i < start + size; i++)
      for (int j = 0; j < N; j++)
        v[i * ldv + j] =
            cim1 * (cjm1 * u[(i - 1) * ldu + j - 1] + cj0 * u[(i - 1) * ldu + j] +
                    cjp1 * u[(i - 1) * ldu + j + 1]) +
            ci0 * (cjm1 * u[i * ldu + j - 1] + cj0 * u[i * ldu + j] +
                   cjp1 * u[i * ldu + j + 1]) +
            cip1 * (cjm1 * u[(i + 1) * ldu + j - 1] + cj0 * u[(i + 1) * ldu + j] +
                    cjp1 * u[(i + 1) * ldu + j + 1]);
  }

} // omp_update_advection_field_1D_decomposition()

void omp_update_advection_field_2D_decomposition(double *in, int ldu, double *out, int ldv)
{
  double Ux = Velx * dt / deltax, Uy = Vely * dt / deltay;
  double cim1, ci0, cip1, cjm1, cj0, cjp1;
  calculate_and_update_coefficients(Ux, &cim1, &ci0, &cip1);
  calculate_and_update_coefficients(Uy, &cjm1, &cj0, &cjp1);

#pragma omp parallel default(shared)
  {
    int tid = omp_get_thread_num();
    // int height, width;
    int x = tid % Q;
    int y = tid / Q;
    int height = M / P;
    int width = N / Q;
    if (y < M % P)
    {
      height++;
    }
    if (x < N % Q)
    {
      width++;
    }
    if (width <= 0 || height <= 0)
    {
#pragma omp cancel parallel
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

    // calculate local date using u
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
}

void omp_copy_field_1D_decomposition(double *in, int ldin, double *out, int ldout)
{
  memcpy(out, in, ldin * ldout * sizeof(double));
} // omp_copy_field_1D_decomposition()

// evolve advection over reps timesteps, with (u,ldu) containing the field
// using 1D parallelization
void run_parallel_omp_advection_1D_decomposition(int reps, double *u, int ldu)
{

  int r, ldv = N + 2;
  double *v = calloc(ldv * (M + 2), sizeof(double));
  assert(v != NULL);

  for (r = 0; r < reps; r++)
  {
    if (r % 2 == 0)
    {
      omp_update_boundary_1D_decomposition(u, ldu);
      omp_update_advection_field_1D_decomposition(&u[ldu + 1], ldu, &v[ldv + 1], ldv);
    }
    else
    {
      omp_update_boundary_1D_decomposition(v, ldv);
      omp_update_advection_field_1D_decomposition(&v[ldv + 1], ldv, &u[ldu + 1], ldu);
    }
  } // for (r...)
  if (r % 2 == 1)
    memcpy(u, v, ldv * (M + 2) * sizeof(double));
  free(v);
} // run_parallel_omp_advection_1D_decomposition()

// ... using 2D parallelization
void run_parallel_omp_advection_2D_decomposition(int reps, double *u, int ldu)
{
  omp_update_boundary_1D_decomposition(u, ldu); // update boundary first
  double Ux = Velx * dt / deltax, Uy = Vely * dt / deltay;
  double cim1, ci0, cip1, cjm1, cj0, cjp1;
  calculate_and_update_coefficients(Ux, &cim1, &ci0, &cip1);
  calculate_and_update_coefficients(Uy, &cjm1, &cj0, &cjp1);

#pragma omp parallel default(shared)
  {
    int thread = omp_get_thread_num();
    int height, width;
    // calculate the local height and width
    if (thread / Q == P - 1) // last round threads vertical
    {
      height = M / P + M % P;
    }
    else
    {
      height = M / P;
    }
    if (thread % Q == Q - 1)
    { // last round threads horizon
      width = N / Q + N % Q;
    }
    else
    {
      width = N / Q;
    }
    double *localArray = calloc((height) * (width), sizeof(double));
    assert(localArray != NULL);
    int start = (M / P) * (thread / Q) * ldu + ldu + (N / Q) * (thread % Q) + 1;

    for (int s = 0; s < reps; s++)
    {
      // calculate local date using u
      for (int i = 0; i < height; i++)
      {
        for (int j = 0; j < width; j++)
        {
          localArray[i * width + j] =
              cim1 * (cjm1 * u[start + (j - 1) + (i - 1) * ldu] + cj0 * u[start + j + (i - 1) * ldu] +
                      cjp1 * u[start + (j + 1) + (i - 1) * ldu]) +
              ci0 * (cjm1 * u[start + (j - 1) + (i)*ldu] + cj0 * u[start + j + (i)*ldu] +
                     cjp1 * u[start + (j + 1) + (i)*ldu]) +
              cip1 * (cjm1 * u[start + (j - 1) + (i + 1) * ldu] + cj0 * u[start + j + (i + 1) * ldu] +
                      cjp1 * u[start + (j + 1) + (i + 1) * ldu]);
        }
      }
#pragma omp barrier
      // move data from local to u
      for (int i = 0; i < height; i++)
      {
        for (int j = 0; j < width; j++)
        {
          u[start + j + i * ldu] = localArray[i * width + j];
        }
      }
#pragma omp barrier

#pragma omp master
      {
        omp_update_boundary_1D_decomposition(u, ldu);
      }
#pragma omp barrier
    }
  }
} // run_parallel_omp_advection_2D_decomposition()

// ... extra optimization variant
void run_parallel_omp_advection_with_extra_opts(int reps, double *u, int ldu)
{
  int ldv = N + 2;
  int r;
  double *v = calloc(ldv * (M + 2), sizeof(double));
  assert(v != NULL);

  for (r = 0; r < reps; r++)
  {
    if (r % 2 == 0)
    {
      omp_update_boundary_1D_decomposition(u, ldu);
      omp_update_advection_field_2D_decomposition(u, ldu, v, ldv);
    }
    else
    {
      omp_update_boundary_1D_decomposition(v, ldv);
      omp_update_advection_field_2D_decomposition(v, ldv, u, ldu);
    }
  } // for (r...)
  if (r % 2 == 1)
    memcpy(u, v, ldv * (M + 2) * sizeof(double));
  free(v);
} // run_parallel_omp_advection_with_extra_opts()
