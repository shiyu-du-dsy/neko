/*
 Copyright (c) 2026, The Neko Authors
 All rights reserved.

 Redistribution and use in source and binary forms, with or without
 modification, are permitted provided that the following conditions
 are met:

   * Redistributions of source code must retain the above copyright
     notice, this list of conditions and the following disclaimer.

   * Redistributions in binary form must reproduce the above
     copyright notice, this list of conditions and the following
     disclaimer in the documentation and/or other materials provided
     with the distribution.

   * Neither the name of the authors nor the names of its
     contributors may be used to endorse or promote products derived
     from this software without specific prior written permission.

 THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
 FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
 COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
 INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
 BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
 ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 POSSIBILITY OF SUCH DAMAGE.
*/

/*
 * Device-controlled Newton iteration (G2, opt-in, LPT only): the step of
 * find_rst_legendre_kernel (local_interpolation.cu), repeated inside the
 * kernel until each point has converged, diverged or reached the iteration
 * limit. One block per point.
 *
 * Geometry and Jacobian (G13): per coordinate c in {x,y,z} with modal
 * coefficients h(i,j,k) and Legendre bases L, L' in r, s, t, the mapping
 * and its three derivatives share sum-factorized intermediates:
 *   A(j,k) = sum_i h L_i(r)      B(j,k) = sum_i h L'_i(r)    (one pass)
 *   C(k) = sum_j A L_j(s)   D(k) = sum_j B L_j(s)   E(k) = sum_j A L'_j(s)
 *   c = sum_k C L_k(t), dc/dr = sum_k D L_k(t), dc/ds = sum_k E L_k(t),
 *   dc/dt = sum_k C L'_k(t)
 * The coefficients are read once per iteration and A and C are formed once
 * (find_rst_legendre_kernel forms A three times and C twice, reading the
 * coefficients four times). Every sum is accumulated in the same order and
 * precision (xT) as in find_rst_legendre_kernel, so the results are those
 * of the original step.
 */

#include <stdio.h>
#include <device/device_config.h>
#include <device/cuda/check.h>

template< typename T, typename xT, const int LX, const int CHUNKS>
__global__ void find_rst_legendre_loop_kernel(T * __restrict__ rst,
                                         const T * pt_x,
                                         const T * pt_y,
                                         const T * pt_z,
                                         const T * x_hat,
                                         const T * y_hat,
                                         const T * z_hat,
                                         T * __restrict__ resx,
                                         T * __restrict__ resy,
                                         T * __restrict__ resz,
                                         const int * el_ids,
                                         const int n_pt,
                                         T tol,
                                         const int max_iter,
                                         int * __restrict__ iter_stats){

  const int pt = blockIdx.x;
  const int e = el_ids[pt];
  const int elx3 = e*LX*LX*LX;
  const int str = blockDim.y;
  const int idx = threadIdx.y;

  const xT one = 1.0;
  const xT two = 2.0;
  __shared__ xT r_leg[LX];
  __shared__ xT s_leg[LX];
  __shared__ xT t_leg[LX];
  __shared__ xT dr_leg[LX];
  __shared__ xT ds_leg[LX];
  __shared__ xT dt_leg[LX];

  /* Sum-factorized intermediates per coordinate (G13) */
  __shared__ xT sA[3][LX*LX];
  __shared__ xT sB[3][LX*LX];
  __shared__ xT sC[3][LX];
  __shared__ xT sD[3][LX];
  __shared__ xT sE[3][LX];

  /* 1: keep iterating; set by thread 0 at the end of each step */
  __shared__ int s_active;
  /* Current rst of the point, kept in shared memory (same type T as the
     global array, so every update is rounded exactly as before) and
     written back once at the end. Thread 0 updates it; all threads read it
     after a __syncthreads. */
  __shared__ T s_rst[3];
  if (idx == 0) {
    s_rst[0] = rst[3*pt];
    s_rst[1] = rst[3*pt+1];
    s_rst[2] = rst[3*pt+2];
  }
  __syncthreads();
  int iter = 0;
  while (true) {
  iter++;
  /* Legendre bases and derivatives: one direction per thread */
  if (idx < 3) {
    xT * __restrict__ L = (idx == 0) ? r_leg : (idx == 1) ? s_leg : t_leg;
    xT * __restrict__ dL = (idx == 0) ? dr_leg : (idx == 1) ? ds_leg : dt_leg;
    const xT q = s_rst[idx];
    L[0] = 1.0;
    L[1] = q;
    dL[0] = 0.0;
    dL[1] = 1.0;
    for (int ii = 1; ii<LX-1; ii += 1) {
      xT ir = ii;
      L[ii+1] = ((two*ir+one) * q * L[ii] - ir * L[ii-1] ) / (ir+one);
      dL[ii+1] = (ir+one) * L[ii] + q*dL[ii];
    }
  }
  __syncthreads();

  /* A and B: one pass over the coefficients, (coordinate, j, k) per thread */
  for (int ii = idx; ii < 3*LX*LX; ii += str) {
    const int c = ii / (LX*LX);
    const int jk = ii - c*LX*LX;
    const T * __restrict__ h = ((c == 0) ? x_hat : (c == 1) ? y_hat : z_hat)
      + elx3 + LX*jk;
    xT a = 0.0;
    xT bb = 0.0;
    for (int l = 0; l < LX; l++) {
      const T hv = h[l];
      a += r_leg[l]*hv;
      bb += dr_leg[l]*hv;
    }
    sA[c][jk] = a;
    sB[c][jk] = bb;
  }
  __syncthreads();

  /* C, D and E: (coordinate, k) per thread */
  for (int ii = idx; ii < 3*LX; ii += str) {
    const int c = ii / LX;
    const int k = ii - c*LX;
    const xT * __restrict__ Ak = &sA[c][k*LX];
    const xT * __restrict__ Bk = &sB[c][k*LX];
    xT cc = 0.0;
    xT d = 0.0;
    xT ee = 0.0;
    for (int l = 0; l < LX; l++) {
      const xT av = Ak[l];
      cc += s_leg[l]*av;
      d += s_leg[l]*Bk[l];
      ee += ds_leg[l]*av;
    }
    sC[c][k] = cc;
    sD[c][k] = d;
    sE[c][k] = ee;
  }
  __syncthreads();

  if( idx == 0){
    /* Mapping and Jacobian columns: g[c] = (value, d/dr, d/ds, d/dt) */
    xT g[3][4];
#pragma unroll
    for (int c = 0; c < 3; c++) {
      xT v = 0.0, gr = 0.0, gs = 0.0, gt = 0.0;
      for (int l = 0; l < LX; l++) {
        const xT cv = sC[c][l];
        v += t_leg[l]*cv;
        gr += t_leg[l]*sD[c][l];
        gs += t_leg[l]*sE[c][l];
        gt += dt_leg[l]*cv;
      }
      g[c][0] = v; g[c][1] = gr; g[c][2] = gs; g[c][3] = gt;
    }
    const xT newx = g[0][0], newy = g[1][0], newz = g[2][0];
    const xT dxdr = g[0][1], dydr = g[1][1], dzdr = g[2][1];
    const xT dxds = g[0][2], dyds = g[1][2], dzds = g[2][2];
    xT jacdet;
    xT jacdetinv;
    xT drdx, drdy, drdz;
    xT dsdx, dsdy, dsdz;
    xT dtdx, dtdy, dtdz;
    xT dxdt, dydt, dzdt;
    xT rstd[3];
    xT rstdiff;
    xT tol2;

    dxdt = g[0][3];
    dydt = g[1][3];
    dzdt = g[2][3];
   //printf("rlegdrleg %lf %lf %f \n",r_leg[5], dr_leg[5],x_hat[elx3]);

    jacdet = (dxdr * dyds * dzdt)
           + (dxdt * dydr * dzds)
           + (dxds * dydt * dzdr)
           - (dxdr * dydt * dzds)
           - (dxds * dydr * dzdt)
           - (dxdt * dyds * dzdr);

    jacdetinv = one / jacdet;

    drdx =(dyds*dzdt - dydt*dzds);
    drdy =(dxdt*dzds - dxds*dzdt);
    drdz =(dxds*dydt - dxdt*dyds);
    dsdx =(dydt*dzdr - dydr*dzdt);
    dsdy =(dxdr*dzdt - dxdt*dzdr);
    dsdz =(dxdt*dydr - dxdr*dydt);
    dtdx =(dydr*dzds - dyds*dzdr);
    dtdy =(dxds*dzdr - dxdr*dzds);
    dtdz =(dxdr*dyds - dxds*dydr);
    resx[pt] = pt_x[pt]-newx;
    resy[pt] = pt_y[pt]-newy;
    resz[pt] = pt_z[pt]-newz;

    rstd[0] = jacdetinv*(drdx*resx[pt]+drdy*resy[pt]+drdz*resz[pt]);
    rstd[1] = jacdetinv*(dsdx*resx[pt]+dsdy*resy[pt]+dsdz*resz[pt]);
    rstd[2] = jacdetinv*(dtdx*resx[pt]+dtdy*resy[pt]+dtdz*resz[pt]);

    s_rst[0] += rstd[0];
    s_rst[1] += rstd[1];
    s_rst[2] += rstd[2];
    rstdiff = rstd[0]*rstd[0]+rstd[1]*rstd[1]+rstd[2]*rstd[2];
    /* Same stopping rules as the host-controlled iteration: converged,
       diverged (|update|^2 > 12) or the iteration limit reached */
    s_active = 1;
    tol2 = tol*tol;
    if (rstdiff <= tol2) s_active = 0;
    if (rstdiff > 12.0) s_active = 0;
    if (iter >= max_iter) s_active = 0;
    /* Non-finite updates fail both comparisons above: stop them too */
    if (!(rstdiff == rstdiff)) s_active = 0;
    if (!s_active && iter_stats != NULL) {
      atomicAdd(&iter_stats[0], iter);
      atomicMax(&iter_stats[1], iter);
    }

  }
  __syncthreads();
  if (!s_active) break;
  __syncthreads();
  }
  if (idx == 0) {
    rst[3*pt] = s_rst[0];
    rst[3*pt+1] = s_rst[1];
    rst[3*pt+2] = s_rst[2];
  }
}

extern "C" {

  /**
   * Launch the device-controlled Newton iteration for n_pt points.
   * iter_stats (may be NULL): [sum of iterations, maximum iterations],
   * accumulated atomically (must be initialised by the caller).
   */
  void cuda_find_rst_legendre_loop(void *rst,
                                   void *pt_x, void* pt_y, void* pt_z,
                                   void *x_hat, void *y_hat, void *z_hat,
                                   void *resx, void *resy, void *resz,
                                   int lx, void *el_ids, int n_pt, real tol,
                                   int max_iter, void *iter_stats) {
    if (n_pt <= 0) return;
    const cudaStream_t stream = (cudaStream_t) glb_cmd_queue;
    const dim3 nthrds(1, 128, 1);
    const dim3 nblcks(n_pt, 1, 1);

#define RST_LOOP_CASE(LX)                                                       \
    case LX:                                                                    \
      find_rst_legendre_loop_kernel<real,real_xp, LX, 128>                      \
        <<<nblcks, nthrds, 0, stream>>>                                         \
        ((real *) rst,(real *) pt_x, (real *) pt_y, (real *) pt_z,              \
         (real *) x_hat, (real *) y_hat, (real *) z_hat,                        \
         (real *) resx, (real *) resy, (real *) resz, (int *) el_ids,           \
         n_pt, tol, max_iter, (int *) iter_stats);                              \
      CUDA_CHECK(cudaGetLastError());                                           \
      break

    switch(lx) {
      RST_LOOP_CASE(2);
      RST_LOOP_CASE(3);
      RST_LOOP_CASE(4);
      RST_LOOP_CASE(5);
      RST_LOOP_CASE(6);
      RST_LOOP_CASE(7);
      RST_LOOP_CASE(8);
      RST_LOOP_CASE(9);
      RST_LOOP_CASE(10);
      RST_LOOP_CASE(11);
      RST_LOOP_CASE(12);
      RST_LOOP_CASE(13);
      RST_LOOP_CASE(14);
      RST_LOOP_CASE(15);
      RST_LOOP_CASE(16);
    default:
      {
        fprintf(stderr, __FILE__ ": size not supported: %d\n", lx);
        exit(1);
      }
    }
  }

}
