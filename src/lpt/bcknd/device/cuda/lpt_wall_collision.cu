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


#include <device/device_config.h>
#include <device/cuda/check.h>
#include <lpt/bcknd/device/cuda/lpt_wall_collision_kernel.h>

#if LPT_WALL_DIAG
#include <stdio.h>
#include <stdlib.h>

/* Narrow-phase work counters (diagnostic, see LPT_WALL_DIAG): one record
   per slot of the compacted list, grown on demand, never freed */
static lpt_wall_diag *lpt_dg_d = 0;
static lpt_wall_diag *lpt_dg_h = 0;
static int lpt_dg_cap = 0;
static unsigned long lpt_dg_launch = 0;

/* Number of slowest particles printed per launch */
#define LPT_DG_TOP 5

static const char *lpt_dg_rank() {
  const char *v = getenv("OMPI_COMM_WORLD_RANK");
  if (!v) v = getenv("PMI_RANK");
  if (!v) v = getenv("SLURM_PROCID");
  return v ? v : "?";
}

/* Copy the records of the last launch back (blocking) and print the
   totals over the narrow-phase particles and the slowest of them */
static void lpt_dg_report(void *ncand, cudaStream_t strm) {
  unsigned int m = 0;
  CUDA_CHECK(cudaMemcpyAsync(&m, ncand, sizeof(unsigned int),
                             cudaMemcpyDeviceToHost, strm));
  CUDA_CHECK(cudaStreamSynchronize(strm));
  lpt_dg_launch++;
  if (m == 0) return;
  CUDA_CHECK(cudaMemcpyAsync(lpt_dg_h, lpt_dg_d, m * sizeof(lpt_wall_diag),
                             cudaMemcpyDeviceToHost, strm));
  CUDA_CHECK(cudaStreamSynchronize(strm));

  unsigned long long sum[LPT_DG_N] = {0};
  int top[LPT_DG_TOP];
  int ntop = 0;
  for (unsigned int j = 0; j < m; j++) {
    for (int i = 0; i < LPT_DG_N; i++) sum[i] += lpt_dg_h[j].c[i];
    /* Insertion into the slowest LPT_DG_TOP, by time */
    const unsigned int tj = lpt_dg_h[j].c[LPT_DG_TIME_NS];
    int k;
    if (ntop < LPT_DG_TOP) {
      k = ntop++;
    } else {
      k = LPT_DG_TOP - 1;
      if (lpt_dg_h[top[k]].c[LPT_DG_TIME_NS] >= tj) continue;
    }
    while (k > 0 && lpt_dg_h[top[k - 1]].c[LPT_DG_TIME_NS] < tj) {
      top[k] = top[k - 1];
      k--;
    }
    top[k] = (int) j;
  }

  const char *r = lpt_dg_rank();
  printf("LPT wall diag [rank %s, launch %lu] narrow-phase particles %u, "
         "time sum %.3f ms, bounces %llu, pushed %llu\n",
         r, lpt_dg_launch, m, 1e-6 * (double) sum[LPT_DG_TIME_NS],
         sum[LPT_DG_BOUNCES], sum[LPT_DG_PUSHED]);
  printf("LPT wall diag [rank %s]   facets %llu (box miss %llu), "
         "patches %llu, Newton patches %llu (graph %llu)\n",
         r, sum[LPT_DG_FACETS], sum[LPT_DG_OBB_MISS], sum[LPT_DG_PATCHES],
         sum[LPT_DG_NW_PATCHES], sum[LPT_DG_NW_GRAPH]);
  printf("LPT wall diag [rank %s]   Newton solves %llu (exact retry %llu, "
         "leaf centre %llu), iters %llu, evals %llu\n",
         r, sum[LPT_DG_NW_CALLS], sum[LPT_DG_NW_EXACT], sum[LPT_DG_NW_LEAF],
         sum[LPT_DG_NW_ITERS], sum[LPT_DG_NW_EVALS]);
  printf("LPT wall diag [rank %s]   outcomes conv %llu, singular %llu, "
         "not conv %llu, outside %llu; accepted %llu, unresolved %llu\n",
         r, sum[LPT_DG_NW_CONV], sum[LPT_DG_NW_SING], sum[LPT_DG_NW_NCONV],
         sum[LPT_DG_NW_OUT], sum[LPT_DG_ACCEPT], sum[LPT_DG_UNRESOLVED]);
  printf("LPT wall diag [rank %s]   rim searches %llu, edge solves %llu, "
         "edge iters %llu\n",
         r, sum[LPT_DG_RIM_CALLS], sum[LPT_DG_RIM_SOLVES],
         sum[LPT_DG_RIM_ITERS]);
  for (int k = 0; k < ntop; k++) {
    const unsigned int *c = lpt_dg_h[top[k]].c;
    printf("LPT wall diag [rank %s]   slow #%d: particle %u, %.1f us, "
           "bounces %u, pushed %u, facets %u, patches %u, Newton patches %u "
           "(graph %u), solves %u (exact %u, leaf %u), iters %u, evals %u, "
           "conv/sing/nconv/out %u/%u/%u/%u, accepted %u, unresolved %u, "
           "rim %u/%u/%u\n",
           r, k + 1, c[LPT_DG_PARTICLE], 1e-3 * (double) c[LPT_DG_TIME_NS],
           c[LPT_DG_BOUNCES], c[LPT_DG_PUSHED], c[LPT_DG_FACETS],
           c[LPT_DG_PATCHES], c[LPT_DG_NW_PATCHES], c[LPT_DG_NW_GRAPH],
           c[LPT_DG_NW_CALLS], c[LPT_DG_NW_EXACT], c[LPT_DG_NW_LEAF],
           c[LPT_DG_NW_ITERS], c[LPT_DG_NW_EVALS], c[LPT_DG_NW_CONV],
           c[LPT_DG_NW_SING], c[LPT_DG_NW_NCONV], c[LPT_DG_NW_OUT],
           c[LPT_DG_ACCEPT], c[LPT_DG_UNRESOLVED], c[LPT_DG_RIM_CALLS],
           c[LPT_DG_RIM_SOLVES], c[LPT_DG_RIM_ITERS]);
  }
  fflush(stdout);
}
#endif

extern "C" {

  /** Build the subpatch bound cache pc (LPT_NPC x nslot x nf) on the
      device, blocking */
  void cuda_lpt_wall_patch_cache(void *xf, void *fr, void *zg, int *lx,
                                 int *nf, int *nslot, void *pc,
                                 cudaStream_t strm) {
    const size_t total = (size_t) (*nf) * (*nslot);
    if (total == 0) return;
    const int nt = 128;
    size_t nb = (total + nt - 1) / nt;
    if (nb > 65535 * 16) nb = 65535 * 16;
    lpt_wall_pcache_kernel<real>
      <<<(unsigned int) nb, nt, 0, strm>>>(
          (real *) xf, (real *) fr, (real *) zg, *lx, *nf, *nslot,
          (real *) pc);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(strm));
  }

  /** Fortran wrapper for the elastic particle-wall collisions:
      broad phase with compaction into ids (>= n entries), then the narrow
      phase for the kept particles */
  void cuda_lpt_wall_collide(
      void *xf, void *fr, void *fi, void *zg,
      void *el_ptr, void *el_facets, void *el_radius,
      void *pc, int *pc_depth,
      int *lx, int *nelv, void *el_list, void *rst,
      void *x_old, void *y_old, void *z_old,
      void *x, void *y, void *z,
      void *d, void *u, void *v, void *w,
      void *u_lag, void *v_lag, void *w_lag,
      void *u_laglag, void *v_laglag, void *w_laglag,
      void *acc_xlag, void *acc_ylag, void *acc_zlag,
      void *acc_xlaglag, void *acc_ylaglag, void *acc_zlaglag,
      void *u_old, void *v_old, void *w_old,
      void *acc_x, void *acc_y, void *acc_z,
      int *lag_len, real *e_n, int *n, void *ids, void *ncand,
      cudaStream_t strm) {

    if (*n <= 0) {
      return;
    }

    /* Broad phase and compaction into ids; the kept count accumulates in
       ncand, cleared here. Nothing is read back to the host, so the
       launch stays asynchronous. */
    CUDA_CHECK(cudaMemsetAsync(ncand, 0, sizeof(unsigned int), strm));
    const dim3 nthrds_b(LPT_BROAD_THREADS, 1, 1);
    const dim3 nblcks_b(((*n) + LPT_BROAD_THREADS - 1) / LPT_BROAD_THREADS,
                        1, 1);
    lpt_wall_broad_kernel<real>
      <<<nblcks_b, nthrds_b, 0, strm>>>(
          (real *) fr, (int *) el_ptr, (int *) el_facets, (real *) el_radius,
          (real *) pc, *pc_depth, *nelv, (int *) el_list,
          (real *) x_old, (real *) y_old, (real *) z_old,
          (real *) x, (real *) y, (real *) z, (real *) d,
          *n, (int *) ids, (int *) ids + *n, (unsigned int *) ncand);
    CUDA_CHECK(cudaGetLastError());

    /* Resident narrow-phase blocks on this device, queried once */
    static int max_blcks = 0;
    if (max_blcks == 0) {
      int dev, nsm, nb;
      CUDA_CHECK(cudaGetDevice(&dev));
      CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount,
                                        dev));
      CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &nb, lpt_wall_collide_kernel<real>, LPT_NARROW_THREADS, 0));
      max_blcks = nsm * (nb > 0 ? nb : 1);
    }

    /* Narrow phase over the kept particles. Their number is only known on
       the device: launch a grid that fills the device (grid-stride loop),
       or one thread per particle if that is fewer. */
#if LPT_NARROW_PER_WARP
    /* One warp per particle */
    const int ppb = LPT_NARROW_THREADS / 32;
#else
    const int ppb = LPT_NARROW_THREADS;
#endif
    const int nb_n = ((*n) + ppb - 1) / ppb;
    const dim3 nthrds(LPT_NARROW_THREADS, 1, 1);
    const dim3 nblcks(nb_n < max_blcks ? nb_n : max_blcks, 1, 1);

    lpt_wall_diag *diag = 0;
#if LPT_WALL_DIAG
    if (*n > lpt_dg_cap) {
      CUDA_CHECK(cudaStreamSynchronize(strm));
      if (lpt_dg_d) CUDA_CHECK(cudaFree(lpt_dg_d));
      free(lpt_dg_h);
      lpt_dg_cap = *n;
      CUDA_CHECK(cudaMalloc((void **) &lpt_dg_d,
                            (size_t) lpt_dg_cap * sizeof(lpt_wall_diag)));
      lpt_dg_h = (lpt_wall_diag *) malloc((size_t) lpt_dg_cap *
                                          sizeof(lpt_wall_diag));
    }
    diag = lpt_dg_d;
#endif

    lpt_wall_collide_kernel<real>
      <<<nblcks, nthrds, 0, strm>>>(
          (real *) xf, (real *) fr, (int *) fi, (real *) zg,
          (int *) el_ptr, (int *) el_facets, (real *) el_radius,
          (real *) pc, *pc_depth,
          *lx, *nelv, (int *) el_list, (real *) rst,
          (real *) x_old, (real *) y_old, (real *) z_old,
          (real *) x, (real *) y, (real *) z,
          (real *) d, (real *) u, (real *) v, (real *) w,
          (real *) u_lag, (real *) v_lag, (real *) w_lag,
          (real *) u_laglag, (real *) v_laglag, (real *) w_laglag,
          (real *) acc_xlag, (real *) acc_ylag, (real *) acc_zlag,
          (real *) acc_xlaglag, (real *) acc_ylaglag, (real *) acc_zlaglag,
          (real *) u_old, (real *) v_old, (real *) w_old,
          (real *) acc_x, (real *) acc_y, (real *) acc_z,
          *lag_len, *e_n, (int *) ids, (int *) ids + *n,
          (unsigned int *) ncand, diag);
    CUDA_CHECK(cudaGetLastError());
#if LPT_WALL_DIAG
    lpt_dg_report(ncand, strm);
#endif
  }

}
