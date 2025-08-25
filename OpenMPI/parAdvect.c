// parallel 2D advection solver module
// written for COMP4300/8300 Assignment 1

#include <assert.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>

#include "serAdvect.h"

#define HALO_TAG 100
#define COMMUNICATION_TYPE 3 // 1 for block, 2 non block, 3 for sendreceive

int M_loc, N_loc;  // local advection field size (excluding halo)
int M0, N0;        // local field element (0,0) is global element (M0,N0)
static int P0, Q0; // 2D process id (P0, Q0) in P x Q process grid

static int M, N, P, Q; // local store of problem parameters
static int verbosity;
static int rank, nprocs; // MPI values
MPI_Request request[4];

// sets up parallel parameters above
void init_parallel_parameter_values(int M_, int N_, int P_, int Q_, int verb)
{
  M = M_, N = N_;
  P = P_, Q = Q_;
  verbosity = verb;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

  P0 = rank/Q;
  M0 = (M / P) * P0;
  M_loc = (P0 < P - 1) ? (M / P) : (M - M0);

  assert(nprocs == P*Q);
  Q0 = rank%Q;
  N0 = (N/Q)*Q0;
  N_loc = (Q0<Q-1)? (N/Q) :(N-N0);
      if (verbosity > 1)
    {
      printf("rank=%d, P=%d, Q=%d, M=%d, N=%d, P0=%d, Q0=%d, M0=%d, N0=%d, M_loc =%d, N_loc =%d\n",
       rank, P,Q,M,N,P0,Q0,M0,N0,M_loc, N_loc);
    }
} // initParParams()

void check_halo_size(int w)
{
  if (w > M_loc || w > N_loc)
  {
    MPI_Barrier(MPI_COMM_WORLD);
    if(rank ==0){
    printf("%d: w=%d too large for %dx%d local field! Exiting...\n", rank, w,
           M_loc, N_loc);
           MPI_Finalize();
    exit(0);
    }
    else{
      MPI_Finalize();
      exit(0);
    }
  }
}

static void update_boundary_horizon(double *u, int ldu){
  // top and bottom halo
  // note: we get the left/right neighbour's corner elements from each end
  if (P == 1)
  {
    for (int j = 1; j < N_loc + 1; j++)
    {
      u[j] = u[M_loc * ldu + j];
      u[(M_loc + 1) * ldu + j] = u[ldu + j];
    }
  }
  else
  {
#if COMMUNICATION_TYPE==1
    // assert(Q==1);  //block communication only support for quetion 1 and Q must be 1, other situation please switch to non-block communication.
    assert(nprocs%2==0);
    int upProcessor;
    int downProcessor;
    if(P0<=0){
      upProcessor=(P-1)*Q +Q0;
      downProcessor = Q+Q0;
    }
    else if(P0>=P-1){
      upProcessor =(P0-1)*Q+Q0;
      downProcessor = Q0;
    }
    else{
      upProcessor =(P0-1)*Q+Q0;
      downProcessor = (P0+1)*Q+Q0;
    }
    if (rank % 2 == 0)
    {
      MPI_Send(&u[ldu + 1], N_loc, MPI_DOUBLE, upProcessor, HALO_TAG, MPI_COMM_WORLD);
      MPI_Recv(&u[1], N_loc, MPI_DOUBLE, upProcessor, HALO_TAG, MPI_COMM_WORLD,MPI_STATUS_IGNORE);
      MPI_Send(&u[M_loc * ldu + 1], N_loc, MPI_DOUBLE, downProcessor, HALO_TAG, MPI_COMM_WORLD);
      MPI_Recv(&u[(M_loc + 1) * ldu + 1], N_loc, MPI_DOUBLE, downProcessor, HALO_TAG, MPI_COMM_WORLD,MPI_STATUS_IGNORE);
    }
    else
    {
      MPI_Recv(&u[(M_loc + 1) * ldu + 1], N_loc, MPI_DOUBLE, downProcessor, HALO_TAG, MPI_COMM_WORLD,MPI_STATUS_IGNORE);
      MPI_Send(&u[M_loc * ldu + 1], N_loc, MPI_DOUBLE, downProcessor, HALO_TAG, MPI_COMM_WORLD);
      MPI_Recv(&u[1], N_loc, MPI_DOUBLE, upProcessor, HALO_TAG, MPI_COMM_WORLD,MPI_STATUS_IGNORE);
      MPI_Send(&u[ldu + 1], N_loc, MPI_DOUBLE, upProcessor, HALO_TAG, MPI_COMM_WORLD);
    }
#elif COMMUNICATION_TYPE==2
    assert(nprocs%2==0);
    int upProcessor;
    int downProcessor;
    if(P0<=0){
      upProcessor=(P-1)*Q +Q0;
      downProcessor = Q+Q0;
    }
    else if(P0>=P-1){
      upProcessor =(P0-1)*Q+Q0;
      downProcessor = Q0;
    }
    else{
      upProcessor =(P0-1)*Q+Q0;
      downProcessor = (P0+1)*Q+Q0;
    }
    MPI_Isend(&u[ldu + 1], N_loc, MPI_DOUBLE, upProcessor, HALO_TAG, MPI_COMM_WORLD, &request[0]);
    MPI_Irecv(&u[(M_loc + 1) * ldu + 1], N_loc, MPI_DOUBLE, downProcessor, HALO_TAG, MPI_COMM_WORLD,&request[1]);
    MPI_Isend(&u[M_loc * ldu + 1], N_loc, MPI_DOUBLE, downProcessor, HALO_TAG, MPI_COMM_WORLD, &request[2]);
    MPI_Irecv(&u[1], N_loc, MPI_DOUBLE, upProcessor, HALO_TAG, MPI_COMM_WORLD,&request[3]);

#elif COMMUNICATION_TYPE ==3
    int upProcessor;
    int downProcessor;
    if(P0<=0){
      upProcessor=(P-1)*Q +Q0;
      downProcessor = Q+Q0;
    }
    else if(P0>=P-1){
      upProcessor =(P0-1)*Q+Q0;
      downProcessor = Q0;
    }
    else{
      upProcessor =(P0-1)*Q+Q0;
      downProcessor = (P0+1)*Q+Q0;
    }

    MPI_Status status;
    MPI_Sendrecv(&u[ldu + 1], N_loc, MPI_DOUBLE, upProcessor, HALO_TAG,
                 &u[(M_loc + 1) * ldu + 1], N_loc, MPI_DOUBLE, downProcessor, HALO_TAG, MPI_COMM_WORLD, &status); // send upward
    MPI_Sendrecv(&u[M_loc * ldu + 1], N_loc, MPI_DOUBLE, downProcessor, HALO_TAG,
                 &u[1], N_loc, MPI_DOUBLE, upProcessor, HALO_TAG, MPI_COMM_WORLD, &status); // send downward
#endif
  }
}
static void update_boundary_vertical(double *u, int ldu){
  // left and right sides of halo
  if (Q == 1)
  {
    for (int i = 0; i < M_loc + 2; i++)
    {
      u[i * ldu] = u[i * ldu + N_loc];
      u[i * ldu + N_loc + 1] = u[i * ldu + 1];
    }
  }
  else
  {
    int leftProcessor;
    int rightProcessor;
    if(Q0<=0){
      leftProcessor =rank+Q-1;
      rightProcessor = rank+1;
    }
    else if(Q0>=Q-1){
      leftProcessor = rank-1;
      rightProcessor = rank-Q +1;
    }
    else{
      leftProcessor = rank -1;
      rightProcessor = rank+1;
    }
    //data in left/right communication is not continuous, need to move them to a buffer array and then send.
    double *sendBuffer = calloc(M_loc+2, sizeof(double));
    double *receiveBuffer = calloc(M_loc+2, sizeof(double));
    for(int i =0;i < M_loc+2;i++){
      sendBuffer[i] = u[i * ldu +1];
    }
    MPI_Status status;
    MPI_Sendrecv(sendBuffer, M_loc+2, MPI_DOUBLE, leftProcessor, HALO_TAG,
                 receiveBuffer, M_loc+2, MPI_DOUBLE, rightProcessor, HALO_TAG, MPI_COMM_WORLD, &status); // send leftward
    for(int i =0;i < M_loc+2;i++){
      u[i * ldu + N_loc + 1] = receiveBuffer[i];
    }

    for(int i =0;i < M_loc+2;i++){
      sendBuffer[i] = u[i * ldu + N_loc];
    }
    MPI_Sendrecv(sendBuffer, M_loc+2, MPI_DOUBLE, rightProcessor, HALO_TAG,
                 receiveBuffer, M_loc+2, MPI_DOUBLE, leftProcessor, HALO_TAG, MPI_COMM_WORLD, &status); // send rightward
    for(int i =0;i < M_loc+2;i++){
      u[i * ldu] = receiveBuffer[i];
    }
  }
}

static void update_boundary(double *u, int ldu)
{
  update_boundary_horizon(u,ldu);
#if COMMUNICATION_TYPE==2
    if(P>1)
    MPI_Waitall(4, request, MPI_STATUS_IGNORE);
#endif
  update_boundary_vertical(u,ldu);
}

static void update_boundary_with_halos(double *u, int ldu, int w)
{
  if (P == 1)
  {
    memcpy(u,&u[ldu*M_loc], ldu*w*sizeof(double));
    memcpy(&u[ldu*(w+M_loc)],&u[ldu*w], ldu*w*sizeof(double));
  }
  else{
    int upProcessor;
    int downProcessor;
    if(P0<=0){
      upProcessor=(P-1)*Q +Q0;
      downProcessor = Q+Q0;
    }
    else if(P0>=P-1){
      upProcessor =(P0-1)*Q+Q0;
      downProcessor = Q0;
    }
    else{
      upProcessor =(P0-1)*Q+Q0;
      downProcessor = (P0+1)*Q+Q0;
    }
    MPI_Status status;
    MPI_Sendrecv(&u[ldu*w], ldu*w, MPI_DOUBLE, upProcessor, HALO_TAG,
                 &u[ldu*(w+M_loc)], ldu*w, MPI_DOUBLE, downProcessor, HALO_TAG, MPI_COMM_WORLD, &status); // send upward
    MPI_Sendrecv(&u[ldu*M_loc], ldu*w, MPI_DOUBLE, downProcessor, HALO_TAG,
                 &u[0], ldu*w, MPI_DOUBLE, upProcessor, HALO_TAG, MPI_COMM_WORLD, &status); // send downward
  }
  if (Q==1){
    for(int i=0;i<M_loc+2*w;i++){
      memcpy(&u[i*ldu],&u[i*ldu+N_loc],w*sizeof(double));
      memcpy(&u[i*ldu+w+N_loc],&u[i*ldu+w], w*sizeof(double));
    }
  }
  else{
    int leftProcessor;
    int rightProcessor;
    if(Q0<=0){
      leftProcessor =rank+Q-1;
      rightProcessor = rank+1;
    }
    else if(Q0>=Q-1){
      leftProcessor = rank-1;
      rightProcessor = rank-Q +1;
    }
    else{
      leftProcessor = rank -1;
      rightProcessor = rank+1;
    }
    //data in left/right communication is not continuous, need to move them to a buffer array and then send.
    double *sendBuffer = calloc((M_loc+2*w)*w, sizeof(double));
    double *receiveBuffer = calloc((M_loc+2*w)*w, sizeof(double));
    for(int i =0;i < M_loc+2*w;i++){
      memcpy(&sendBuffer[i*w],&u[i*ldu+N_loc],w*sizeof(double));
    }
    MPI_Status status;
    MPI_Sendrecv(sendBuffer, (M_loc+2*w)*w, MPI_DOUBLE, rightProcessor, HALO_TAG,
                 receiveBuffer, (M_loc+2*w)*w, MPI_DOUBLE, leftProcessor, HALO_TAG, MPI_COMM_WORLD, &status); // send leftward
    for(int i =0;i < M_loc+2*w;i++){
      memcpy(&u[i*ldu],&receiveBuffer[i*w],w*sizeof(double));
    }

    for(int i =0;i < M_loc+2*w;i++){
      memcpy(&sendBuffer[i*w],&u[i*ldu+w],w*sizeof(double));
    }
    MPI_Sendrecv(sendBuffer, (M_loc+2*w)*w, MPI_DOUBLE, leftProcessor, HALO_TAG,
                 receiveBuffer, (M_loc+2*w)*w, MPI_DOUBLE, rightProcessor, HALO_TAG, MPI_COMM_WORLD, &status); // send rightward
    for(int i =0;i <M_loc+2*w;i++){
      memcpy(&u[i*ldu+w+N_loc],&receiveBuffer[i*w],w*sizeof(double));
    }
  }
}

// evolve advection with (u,ldu) containing the local field
void run_parallel_advection(int n_timesteps, double *u, int ldu)
{
  double *v;
  int ldv = N_loc + 2;
  v = calloc(ldv * (M_loc + 2), sizeof(double));
  assert(v != NULL);
  assert(ldu == N_loc + 2);

  for (int t = 0; t < n_timesteps; t++)
  {
    update_boundary(u, ldu);
    update_advection_field(M_loc, N_loc, &u[ldu + 1], ldu, &v[ldv + 1], ldv);
    copy_field(M_loc, N_loc, &v[ldv + 1], ldv, &u[ldu + 1], ldu);

    if (verbosity > 2)
    {
      char s[64];
      sprintf(s, "%d reps: u", t + 1);
      print_advection_field(rank, s, M_loc + 2, N_loc + 2, u, ldu);
    }
  }
  free(v);
} // parAdvect()

// overlap communication variant
void run_parallel_advection_with_comp_comm_overlap(int reps, double *u, int ldu) {
  double *v;
  int ldv = N_loc + 2;
  v = calloc(ldv * (M_loc + 2), sizeof(double));
  assert(Q==1);
  assert(v != NULL);
  assert(ldu == N_loc + 2);
  update_boundary(u, ldu);// update first
  for (int t = 0; t < reps; t++)
  {
    update_coefficient();
    calculate_boundary(M_loc, N_loc, &u[ldu + 1], ldu, &v[ldv + 1], ldv); // calculate boundary first
    update_boundary_horizon(v, ldu);// exchange boundary data first and store it in v
    calculate_inner_field(M_loc, N_loc, &u[ldu + 1], ldu, &v[ldv + 1], ldv);// calculate rest field
#if COMMUNICATION_TYPE==2
    if(P>1)
    MPI_Waitall(4, request, MPI_STATUS_IGNORE); // need to wait for synchronizing if using non-block communication
#endif
    memcpy(u, v,(N_loc+2)*(M_loc+2)*sizeof(double)); // copy v to u
    update_boundary_vertical(u, ldu);

    if (verbosity > 2)
    {
      char s[64];
      sprintf(s, "%d reps: u", t + 1);
      print_advection_field(rank, s, M_loc + 2, N_loc + 2, u, ldu);
    }
  }

} // parAdvectOverlap()

// wide halo variant
void run_parallel_advection_with_wide_halos(int reps, int w, double *u, int ldu) {
  // assert(w>1);
  double *v;
  int ldv = N_loc+2*w;
  v = calloc((N_loc+2*w) * (M_loc + 2*w), sizeof(double));
  assert(v != NULL);
  assert(N_loc+2*w);

  bool flag = true;

  for (int t = 0; t < reps/w; t++)
  {
    if(flag == true){
    update_boundary_with_halos(u, ldu, w);
    }
    else{
      update_boundary_with_halos(v, ldu, w);
    }
    for(int i=1;i<=w;i++){
    if(flag ==true){
      update_advection_field(M_loc+2*w-2*i, N_loc+2*w-2*i, &u[ldu*i + i], ldu, &v[ldv*i + i], ldv);
      flag =false;
    }
    else{
      update_advection_field(M_loc+2*w-2*i, N_loc+2*w-2*i, &v[ldv*i + i], ldu, &u[ldu*i + i], ldv);
      flag =true;
    }
    }
  }

  if(reps%w!=0){
    if(flag == true){
    update_boundary_with_halos(u, ldu, w);
    }
    else{
      update_boundary_with_halos(v, ldu, w);
    }
    for(int i=1;i<=reps%w;i++){
    if(flag ==true){
      update_advection_field(M_loc+2*w-2*i, N_loc+2*w-2*i, &u[ldu*i + i], ldu, &v[ldv*i + i], ldv);
      flag =false;
    }
    else{
      update_advection_field(M_loc+2*w-2*i, N_loc+2*w-2*i, &v[ldv*i + i], ldu, &u[ldu*i + i], ldv);
      flag =true;
    }
    update_advection_field(M_loc+2*w-2*i, N_loc+2*w-2*i, &u[ldu*i + i], ldu, &v[ldv*i + i], ldv);
    }
  }

  if(flag ==false){
    memcpy(u, v,(N_loc+2*w)*(M_loc+2*w)*sizeof(double));
  }

  free(v);
} // parAdvectWide()

// extra optimization variant
void run_parallel_advection_with_extra_opts(int r, double *u, int ldu) {
  run_parallel_advection_with_wide_halos(r,1, u, ldu);
} // parAdvectExtra()
