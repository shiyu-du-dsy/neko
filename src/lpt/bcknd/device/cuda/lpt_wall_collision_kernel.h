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

#ifndef __LPT_WALL_COLLISION_KERNEL_H__
#define __LPT_WALL_COLLISION_KERNEL_H__

/*
 * Elastic collisions of particles with the high-order wall facets, in two
 * phases. The broad phase (one light thread per particle) applies the
 * element candidate list, oriented bounding box and cached subpatch
 * bound tests of the first bounce (lpt_broad_phase) and appends the kept
 * particle indices to a persistent list with one atomic per warp; the
 * counter is the LPT_ST_NCAND entry of stats. The narrow phase runs the
 * full collision (lpt_wall_collide_particle, shared with the other device
 * backends in lpt_wall_intersect.h, a port of lpt_wall_geometry.f90) for
 * the listed particles only, reading the count on the device, so no host
 * round trip is needed between the two launches.
 */

#include <lpt/bcknd/device/lpt_wall_intersect.h>

#define LPT_BROAD_THREADS 256
#define LPT_NARROW_THREADS 128
/* Narrow phase with one particle per warp: the kept particles are
   contiguous in the compacted list and their collision searches diverge,
   so with one particle per thread a warp runs its ~32 particles one after
   the other on a single SM. One particle per warp spreads them over the
   device, and the 32 lanes run the same search together: every surface
   evaluation splits its lx * lx node sum over the lanes (lpt_eval_warp),
   the rest is computed identically on every lane, lane 0 writes the
   particle and the counters. 0: one particle per thread. */
#ifndef LPT_NARROW_PER_WARP
#define LPT_NARROW_PER_WARP 1
#endif

/*
 * Broad phase. The loop bound is uniform per block, so whole warps take
 * part in the ballot (blockDim.x is a multiple of the warp size). Only
 * fr, el_ptr, el_facets, el_radius and the cached subpatch bounds pc (null
 * when the cache is disabled) of the geometry are read, which keeps the
 * register count low. The list order depends on the atomic
 * order, which is irrelevant: every particle is handled independently.
 */
template<typename T>
__global__ void __launch_bounds__(LPT_BROAD_THREADS)
lpt_wall_broad_kernel(
    const T * __restrict__ fr,
    const int * __restrict__ el_ptr,
    const int * __restrict__ el_facets,
    const T * __restrict__ el_radius,
    const T * __restrict__ pc,
    const int pc_depth,
    const int nelv,
    const int * __restrict__ el_list,
    const T * __restrict__ x_old,
    const T * __restrict__ y_old,
    const T * __restrict__ z_old,
    const T * __restrict__ x,
    const T * __restrict__ y,
    const T * __restrict__ z,
    const T * __restrict__ d,
    const int n,
    int * __restrict__ ids,
    int * __restrict__ hints,
    unsigned int * __restrict__ stats) {

  lpt_wall_geom<T> g;
  g.xf = 0;
  g.fr = fr;
  g.fi = 0;
  g.zg = 0;
  g.el_ptr = el_ptr;
  g.el_facets = el_facets;
  g.el_radius = el_radius;
  g.pc = pc;
  g.pc_depth = pc ? pc_depth : 0;
  g.lx = 0;
  g.nelv = nelv;

  const int lane = threadIdx.x % warpSize;
  for (int base = blockIdx.x * blockDim.x; base < n;
       base += blockDim.x * gridDim.x) {
    const int p = base + threadIdx.x;
    bool keep = false;
    bool reach = false;
    bool obb = false;
    int hint = 0;
    if (p < n)
      keep = lpt_broad_phase<T>(g, el_list[p],
                                mk3(x_old[p], y_old[p], z_old[p]),
                                mk3(x[p], y[p], z[p]), (T) 0.5 * d[p],
                                reach, obb, hint);
    if (reach) atomicAdd(&stats[LPT_ST_REACH], 1u);
    /* Box and subpatch diagnostics, one atomic per warp */
    const unsigned int m_obb = __ballot_sync(0xffffffffu, obb);
    const unsigned int m_sub = __ballot_sync(0xffffffffu, obb && !keep);
    if (lane == 0 && m_obb != 0u) {
      atomicAdd(&stats[LPT_ST_OBB], __popc(m_obb));
      if (m_sub != 0u) atomicAdd(&stats[LPT_ST_SUBREJ], __popc(m_sub));
    }
    const unsigned int mask = __ballot_sync(0xffffffffu, keep);
    if (mask != 0u) {
      const int leader = __ffs(mask) - 1;
      unsigned int off = 0;
      if (lane == leader) off = atomicAdd(&stats[LPT_ST_NCAND], __popc(mask));
      off = __shfl_sync(0xffffffffu, off, leader);
      if (keep) {
        const unsigned int pos = off + __popc(mask & ((1u << lane) - 1u));
        ids[pos] = p;
        hints[pos] = hint;
      }
    }
  }
}

/*
 * Subpatch bound cache (lpt_wall_geometry_t%pcache) built on the device:
 * one thread per (facet, slot), slots ordered as patch_slot in
 * lpt_wall_geometry.f90 (depth by depth, quadtree code within a depth),
 * the box from the same halvings as patch_box, the bounds from
 * lpt_patch_bounds, the port of patch_bounds used by the narrow phase for
 * the patches below the cache. Layout (LPT_NPC, nslot, nf).
 */
template<typename T>
__global__ void lpt_wall_pcache_kernel(const T * __restrict__ xf,
                                       const T * __restrict__ fr,
                                       const T * __restrict__ zg,
                                       const int lx, const int nf,
                                       const int nslot, T * __restrict__ pc) {
  lpt_wall_geom<T> g;
  g.xf = xf;
  g.fr = fr;
  g.fi = 0;
  g.zg = zg;
  g.el_ptr = 0;
  g.el_facets = 0;
  g.el_radius = 0;
  g.pc = 0;
  g.pc_depth = 0;
  g.lx = lx;
  g.nelv = 0;

  const size_t total = (size_t) nf * nslot;
  for (size_t idx = blockIdx.x * (size_t) blockDim.x + threadIdx.x;
       idx < total; idx += (size_t) blockDim.x * gridDim.x) {
    const int f = (int) (idx / nslot) + 1;
    const int slot = (int) (idx % nslot);
    /* Depth and code: depth d holds the slots (4^d - 4)/3 .. */
    int dep = 1;
    while (((1 << (2 * (dep + 1))) - 4) / 3 <= slot) dep++;
    const int cd = slot - ((1 << (2 * dep)) - 4) / 3;
    T box[4];
    lpt_patch_box(dep, cd, box);
    lpt_v3<T> c, axis;
    T r, theta, slab[2];
    lpt_patch_bounds(g, f, box, c, r, axis, theta, slab);
    T *o = pc + (size_t) LPT_NPC * idx;
    o[0] = c.x; o[1] = c.y; o[2] = c.z; o[3] = r;
    o[4] = axis.x; o[5] = axis.y; o[6] = axis.z; o[7] = theta;
    o[8] = slab[0]; o[9] = slab[1];
  }
}

/* Narrow phase over the compacted particle indices */
template<typename T>
__global__ void lpt_wall_collide_kernel(
    const T * __restrict__ xf,
    const T * __restrict__ fr,
    const int * __restrict__ fi,
    const T * __restrict__ zg,
    const int * __restrict__ el_ptr,
    const int * __restrict__ el_facets,
    const T * __restrict__ el_radius,
    const T * __restrict__ pc,
    const int pc_depth,
    const int lx,
    const int nelv,
    const int * __restrict__ el_list,
    const T * __restrict__ rst,
    const T * __restrict__ x_old,
    const T * __restrict__ y_old,
    const T * __restrict__ z_old,
    T * __restrict__ x,
    T * __restrict__ y,
    T * __restrict__ z,
    const T * __restrict__ d,
    T * __restrict__ u,
    T * __restrict__ v,
    T * __restrict__ w,
    T * __restrict__ u_lag,
    T * __restrict__ v_lag,
    T * __restrict__ w_lag,
    T * __restrict__ u_laglag,
    T * __restrict__ v_laglag,
    T * __restrict__ w_laglag,
    T * __restrict__ acc_xlag,
    T * __restrict__ acc_ylag,
    T * __restrict__ acc_zlag,
    T * __restrict__ acc_xlaglag,
    T * __restrict__ acc_ylaglag,
    T * __restrict__ acc_zlaglag,
    T * __restrict__ u_old,
    T * __restrict__ v_old,
    T * __restrict__ w_old,
    T * __restrict__ acc_x,
    T * __restrict__ acc_y,
    T * __restrict__ acc_z,
    const int lag_len,
    const T e_n,
    const int * __restrict__ ids,
    const int * __restrict__ hints,
    unsigned int * __restrict__ stats) {

#if LPT_NARROW_PER_WARP
  /* The whole warp stays: the loop below is uniform over it */
  const int lane = threadIdx.x % warpSize;
  const int idx = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
  const int str = (blockDim.x * gridDim.x) / warpSize;
#else
  const int lane = 0;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int str = blockDim.x * gridDim.x;
#endif

  lpt_wall_geom<T> g;
  g.warp = LPT_NARROW_PER_WARP;
  g.lane = lane;
  g.xf = xf;
  g.fr = fr;
  g.fi = fi;
  g.zg = zg;
  g.el_ptr = el_ptr;
  g.el_facets = el_facets;
  g.el_radius = el_radius;
  g.pc = pc;
  g.pc_depth = pc ? pc_depth : 0;
  g.lx = lx;
  g.nelv = nelv;

  /* Written by the broad phase earlier in the same stream */
  const int m = (int) stats[LPT_ST_NCAND];
  for (int j = idx; j < m; j += str) {
    const int p = ids[j];
    lpt_wall_cnt cnt;
    for (int i = 0; i < LPT_NSTATS; i++) cnt.c[i] = 0;

    const unsigned long long t0 = lpt_timer_ns();
    const int nh =
      lpt_wall_collide_particle<T>(g, p, el_list, rst, x_old, y_old, z_old,
                                   x, y, z, d, u, v, w, u_lag, v_lag, w_lag,
                                   u_laglag, v_laglag, w_laglag, acc_xlag,
                                   acc_ylag, acc_zlag, acc_xlaglag,
                                   acc_ylaglag, acc_zlaglag, u_old, v_old,
                                   w_old, acc_x, acc_y, acc_z, lag_len, e_n,
                                   cnt, false, hints[j]);
    /* Counters: lane 0 only, the other lanes counted the same */
    if (lane != 0) continue;
    if (nh > 0) {
      atomicAdd(&stats[LPT_ST_HITS], 1u);
      atomicAdd(&stats[LPT_ST_BOUNCES], (unsigned int) nh);
    }

    /* Only touch the global counters when something was counted (the
       reach diagnostic is counted by the broad phase). */
    for (int i = 0; i < LPT_NSTATS; i++) {
      if (cnt.c[i] == 0) continue;
      atomicAdd(&stats[i], cnt.c[i]);
    }
    for (int i = 0; i < LPT_NNW; i++) {
      if (cnt.nw[i] == 0u) continue;
      atomicAdd(&stats[LPT_ST_NEWTON + i], cnt.nw[i]);
    }
    atomicMax(&stats[LPT_ST_PATCH_MAX], cnt.nw[LPT_NW_PATCHES]);
    if (cnt.pushed > 0u) atomicAdd(&stats[LPT_ST_PUSHED], cnt.pushed);

    /* Per-particle time (ns), with the work of the slowest particle */
    const unsigned long long dt = lpt_timer_ns() - t0;
    const unsigned int dt32 =
      (unsigned int) (dt < 0xffffffffull ? dt : 0xffffffffull);
    const unsigned int np = cnt.nw[LPT_NW_PATCHES] < 0xffffu ?
      cnt.nw[LPT_NW_PATCHES] : 0xffffu;
    const unsigned int it = cnt.nw[LPT_NW_ITERS] < 0xffffu ?
      cnt.nw[LPT_NW_ITERS] : 0xffffu;
    atomicAdd(&stats[LPT_ST_T_SUM], dt32);
    atomicMax((unsigned long long *) &stats[LPT_ST_T_MAX],
              ((unsigned long long) dt32 << 32) |
              ((unsigned long long) np << 16) | it);
    atomicAdd(&stats[LPT_ST_T_PUSH_SUM], cnt.t_push);
    atomicMax(&stats[LPT_ST_T_PUSH_MAX], cnt.t_push);
  }
}

#endif // __LPT_WALL_COLLISION_KERNEL_H__
