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
 * Trajectory-based collision of particles with the high-order wall facets,
 * shared by the CUDA and HIP backends. This is a line-by-line port of
 * lpt_wall_geometry.f90 (see there for the formulation); every function
 * has the Fortran routine of the same name as its reference.
 *
 * Define LPT_DEV before inclusion to compile for the host (testing).
 * No dynamic memory is used; all work arrays have compile-time sizes, so
 * lx must not exceed LPT_WALL_MAX_LX.
 */

#ifndef __LPT_WALL_INTERSECT_H__
#define __LPT_WALL_INTERSECT_H__

#include <math.h>

#ifndef LPT_DEV
#define LPT_DEV __device__ inline
#endif

#define LPT_WALL_MAX_LX 16
#define LPT_WALL_MAX_BOUNCES 8
#define LPT_NEWTON_MAX_ITER 25
#define LPT_NEWTON_MAX_HALVINGS 10
#define LPT_PATCH_MAX_DEPTH 4
#define LPT_PATCH_STACK (3 * LPT_PATCH_MAX_DEPTH + 2)

/* Newton outcomes */
#define LPT_NEWTON_CONVERGED 0
#define LPT_NEWTON_SINGULAR 1
#define LPT_NEWTON_NOT_CONVERGED 2
#define LPT_NEWTON_OUTSIDE 3

/* Layout of the per-facet real record, see lpt_wall_geometry_t%to_device */
#define LPT_FR_ORIGIN 0
#define LPT_FR_ORIENT 3
#define LPT_FR_CENTER 4   /* facet-local */
#define LPT_FR_RADIUS 7
#define LPT_FR_AXIS 8
#define LPT_FR_ANGLE 11
#define LPT_FR_SLAB 12
#define LPT_FR_SCALE 14
#define LPT_FR_PLANAR 15
#define LPT_FR_ELEN 16
#define LPT_FR_EC 20      /* 3 x 4, facet-local */
#define LPT_FR_ER 32
#define LPT_FR_EB 36
#define LPT_FR_CX 40      /* 3 x 4, facet-local */
#define LPT_FR_CN 52      /* 3 x 4 */
#define LPT_FR_T1 64      /* oriented bounding box: first tangent axis */
#define LPT_FR_LAT 67     /* lateral ranges along t1 and axis x t1 (4) */
#define LPT_NFR 72
/* Cached subpatch bound record, see lpt_wall_geometry_t%pcache:
   centre (3, facet-local), radius, cone axis (3), cone half-angle, slab (2) */
#define LPT_NPC 10

/* Diagnostic counters, same order as lpt_wall_stats_t on the host */
#define LPT_ST_UNRESOLVED 0
#define LPT_ST_REACH 1
#define LPT_NSTATS 2
/* Device counter after the diagnostic ones (CUDA, HIP): particles kept by
   the broad phase, also the fill level of the compacted index list */
#define LPT_ST_NCAND 2
/* Broad-phase diagnostics (CUDA): particles whose path meets the box of at
   least one candidate facet, and those of them rejected by the cached
   subpatch bounds of every such facet (lpt_subpatch_reject) */
#define LPT_ST_OBB 3
#define LPT_ST_SUBREJ 4
/* Narrow-phase results (CUDA): particles that hit a wall at least once,
   and the total number of wall contacts (bounces) */
#define LPT_ST_HITS 5
#define LPT_ST_BOUNCES 6
/* Narrow-phase work counters (CUDA profiler), the LPT_NW_* entries of
   lpt_wall_cnt::nw, summed into stats from LPT_ST_NEWTON on:
   surface Newton solves (calls, converged, iterations, outcome of the
   others, accepted roots, and the calls started from the broad-phase
   hint), the edge and corner search (lpt_rim calls, edge Newton solves
   and their Jacobian steps) and the patches popped in the descent. The
   largest number of patches of one particle is kept by atomicMax in
   LPT_ST_PATCH_MAX. */
#define LPT_ST_NEWTON 7
#define LPT_NW_CALLS 0
#define LPT_NW_CONV 1
#define LPT_NW_ITERS 2
#define LPT_NW_SING 3
#define LPT_NW_NCONV 4
#define LPT_NW_OUT 5
#define LPT_NW_ACCEPT 6
#define LPT_NW_HCALLS 7
#define LPT_NW_HCONV 8
#define LPT_NW_HITERS 9
#define LPT_NW_RIM 10
#define LPT_NW_RIM_SOLVES 11
#define LPT_NW_RIM_ITERS 12
#define LPT_NW_PATCHES 13
#define LPT_NNW 14
#define LPT_ST_PATCH_MAX (LPT_ST_NEWTON + LPT_NNW)
/* Particles pushed out of the wall at the start of the step
   (lpt_push_out, CUDA counter) */
#define LPT_ST_PUSHED (LPT_ST_PATCH_MAX + 1)
/* Per-particle narrow-phase timers (CUDA profiler, ns): sum over the
   particles; the slowest particle as one 64-bit word at an even slot
   (time << 32 | patches << 16 | Newton iterations), so the work of the
   slowest particle is recorded with its time; push-out time sum and max */
#define LPT_ST_T_SUM (LPT_ST_PUSHED + 1)
#define LPT_ST_T_MAX 24
static_assert(LPT_ST_T_MAX == LPT_ST_T_SUM + 1 && LPT_ST_T_MAX % 2 == 0,
              "LPT_ST_T_MAX must follow LPT_ST_T_SUM at an even slot");
#define LPT_ST_T_PUSH_SUM (LPT_ST_T_MAX + 2)
#define LPT_ST_T_PUSH_MAX (LPT_ST_T_PUSH_SUM + 1)
/* Broad-phase patch hint for the narrow-phase Newton guess (CUDA): the
   first leaf patch of the cache that the broad phase could not exclude,
   encoded as (facet << 8) | quadtree code at the cache depth, 0 if none.
   Define as 0 to disable (the narrow phase then uses its own guesses). */
#ifndef LPT_WALL_BROAD_HINT
#define LPT_WALL_BROAD_HINT 1
#endif

template<typename T> LPT_DEV T lpt_eps();
template<> LPT_DEV float lpt_eps<float>() { return 1.1920929e-7f; }
template<> LPT_DEV double lpt_eps<double>() { return 2.220446049250313e-16; }
template<typename T> LPT_DEV T lpt_huge();
template<> LPT_DEV float lpt_huge<float>() { return 1.0e30f; }
template<> LPT_DEV double lpt_huge<double>() { return 1.0e300; }

template<typename T>
struct lpt_v3 {
  T x, y, z;
};

template<typename T>
LPT_DEV lpt_v3<T> mk3(T x, T y, T z) { lpt_v3<T> r; r.x = x; r.y = y; r.z = z; return r; }
template<typename T>
LPT_DEV lpt_v3<T> operator+(lpt_v3<T> a, lpt_v3<T> b) { return mk3(a.x + b.x, a.y + b.y, a.z + b.z); }
template<typename T>
LPT_DEV lpt_v3<T> operator-(lpt_v3<T> a, lpt_v3<T> b) { return mk3(a.x - b.x, a.y - b.y, a.z - b.z); }
template<typename T>
LPT_DEV lpt_v3<T> operator*(T s, lpt_v3<T> a) { return mk3(s * a.x, s * a.y, s * a.z); }
template<typename T>
LPT_DEV T dot3(lpt_v3<T> a, lpt_v3<T> b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
template<typename T>
LPT_DEV T nrm3(lpt_v3<T> a) { return sqrt(dot3(a, a)); }
template<typename T>
LPT_DEV lpt_v3<T> cross3(lpt_v3<T> a, lpt_v3<T> b) {
  return mk3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
             a.x * b.y - a.y * b.x);
}
template<typename T>
LPT_DEV T lpt_max(T a, T b) { return a > b ? a : b; }
template<typename T>
LPT_DEV T lpt_min(T a, T b) { return a < b ? a : b; }
template<typename T>
LPT_DEV T lpt_clamp(T v, T lo, T hi) { return lpt_max(lo, lpt_min(hi, v)); }

/* Read-only geometry, packed by lpt_wall_geometry_t%to_device */
template<typename T>
struct lpt_wall_geom {
  const T *xf;          /* (3, lx, lx, nf), facet-local */
  const T *fr;          /* (LPT_NFR, nf) */
  const int *fi;        /* (2, nf): local element, element facet */
  const T *zg;          /* (lx) */
  const int *el_ptr;    /* (nelv + 1), 1-based CSR */
  const int *el_facets; /* 1-based facet indices */
  const T *el_radius;   /* (nelv) */
  const T *pc;          /* (LPT_NPC, pc_nslot, nf) subpatch bounds, or null */
  int lx;
  int nelv;
  int pc_depth;         /* subdivision depth cached in pc (0: none) */
  /* CUDA narrow phase: warp != 0 when the 32 lanes of a warp run the same
     particle together (lpt_eval1, lpt_eval2 split the node sums over the
     lanes); lane is the lane index, 0 otherwise. Only lane 0 writes. */
  int warp = 0;
  int lane = 0;
};

/* Number of cached subpatches per facet for a cache depth */
LPT_DEV int lpt_pc_nslot(int depth) {
  return ((1 << (2 * (depth + 1))) - 4) / 3;
}

/* Cached bound record of subpatch (dep >= 1, quadtree code cd) of facet f;
   slots follow patch_slot in lpt_wall_geometry.f90 (0-based here) */
template<typename T>
LPT_DEV const T *pc_of(const lpt_wall_geom<T> &g, int f, int dep, int cd) {
  const int slot = ((1 << (2 * dep)) - 4) / 3 + cd;
  return g.pc + (size_t) LPT_NPC *
    ((size_t) lpt_pc_nslot(g.pc_depth) * (f - 1) + slot);
}

/* Per-thread counters, added to the global ones once per particle; nw
   counts the surface Newton solves (profiler, CUDA) */
struct lpt_wall_cnt {
  unsigned int c[LPT_NSTATS];
  unsigned int nw[LPT_NNW] = {};
  unsigned int pushed = 0u;
  unsigned int t_push = 0u;
};

/* Device clock in ns (0 where not available) */
LPT_DEV unsigned long long lpt_timer_ns() {
#if defined(__CUDACC__)
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
#else
  return 0ull;
#endif
}

/* Count one surface Newton solve; hinted: started from the broad-phase
   hint */
LPT_DEV void lpt_cnt_newton(lpt_wall_cnt &cnt, int status, int iters,
                            bool hinted) {
  const unsigned int it = (unsigned int) (iters > 0 ? iters : 0);
  cnt.nw[LPT_NW_CALLS] += 1u;
  cnt.nw[LPT_NW_ITERS] += it;
  switch (status) {
  case LPT_NEWTON_CONVERGED: cnt.nw[LPT_NW_CONV] += 1u; break;
  case LPT_NEWTON_SINGULAR: cnt.nw[LPT_NW_SING] += 1u; break;
  case LPT_NEWTON_OUTSIDE: cnt.nw[LPT_NW_OUT] += 1u; break;
  default: cnt.nw[LPT_NW_NCONV] += 1u; break;
  }
  if (hinted) {
    cnt.nw[LPT_NW_HCALLS] += 1u;
    cnt.nw[LPT_NW_HITERS] += it;
    if (status == LPT_NEWTON_CONVERGED) cnt.nw[LPT_NW_HCONV] += 1u;
  }
}

template<typename T>
LPT_DEV const T *fr_of(const lpt_wall_geom<T> &g, int f) {
  return g.fr + (size_t) LPT_NFR * (f - 1);
}

template<typename T>
LPT_DEV lpt_v3<T> fr3(const lpt_wall_geom<T> &g, int f, int off) {
  const T *r = fr_of(g, f);
  return mk3(r[off], r[off + 1], r[off + 2]);
}

/* Lagrange weights and derivatives up to order m at xi (Fornberg), as
   fd_weights_full; computed in double. c[j][k], j node, k derivative. */
template<typename T>
LPT_DEV void lpt_fd_weights(T xi_, const T *zg, int lx, int m,
                            double c[LPT_WALL_MAX_LX][3]) {
  const double xi = (double) xi_;
  const int n = lx - 1;
  double c1 = 1.0, c4 = (double) zg[0] - xi;
  for (int j = 0; j <= n; j++)
    for (int k = 0; k <= m; k++)
      c[j][k] = 0.0;
  c[0][0] = 1.0;
  for (int i = 1; i <= n; i++) {
    const int mn = i < m ? i : m;
    double c2 = 1.0;
    const double c5 = c4;
    c4 = (double) zg[i] - xi;
    for (int j = 0; j <= i - 1; j++) {
      const double c3 = (double) zg[i] - (double) zg[j];
      c2 = c2 * c3;
      for (int k = mn; k >= 1; k--)
        c[i][k] = c1 * (k * c[i - 1][k - 1] - c5 * c[i - 1][k]) / c2;
      c[i][0] = -c1 * c5 * c[i - 1][0] / c2;
      for (int k = mn; k >= 1; k--)
        c[j][k] = (c4 * c[j][k] - k * c[j][k - 1]) / c3;
      c[j][0] = c4 * c[j][0] / c3;
    }
    c1 = c2;
  }
}

template<typename T>
LPT_DEV lpt_v3<T> xf_node(const lpt_wall_geom<T> &g, int f, int a, int b) {
  /* a, b 1-based */
  const size_t i = 3 * ((size_t) (a - 1) + (size_t) g.lx *
                        ((size_t) (b - 1) + (size_t) g.lx * (f - 1)));
  return mk3(g.xf[i], g.xf[i + 1], g.xf[i + 2]);
}

#if defined(__CUDA_ARCH__)
/* Lagrange basis polynomial j of the nodes zg and its first two
   derivatives at xi, l[0..2], from the running product over the other
   nodes (O(lx), one division) */
template<typename T>
LPT_DEV void lpt_lagrange(double xi, const T *zg, int lx, int j,
                          double l[3]) {
  const double zj = (double) zg[j];
  double p = 1.0, p1 = 0.0, p2 = 0.0, w = 1.0;
  for (int k = 0; k < lx; k++) {
    if (k == j) continue;
    const double zk = (double) zg[k];
    const double f = xi - zk;
    p2 = p2 * f + 2.0 * p1;
    p1 = p1 * f + p;
    p = p * f;
    w = w * (zj - zk);
  }
  const double iw = 1.0 / w;
  l[0] = p * iw;
  l[1] = p1 * iw;
  l[2] = p2 * iw;
}

/* Sum over the 32 lanes of a warp (butterfly). Each step adds the same two
   values on both partner lanes, so every lane ends with the bitwise same
   sum and the lanes keep taking the same branches. */
template<typename T>
LPT_DEV T lpt_warp_sum(T v) {
  for (int m = 16; m >= 1; m >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, m);
  return v;
}

/* Warp-cooperative lpt_eval1 (M = 1: x, xs, xt) and lpt_eval2 (M = 2: also
   xss, xst, xtt): the lx * lx nodes are split over the lanes, each lane
   computes the weights of its own nodes, the partial sums are reduced over
   the warp. All 32 lanes must call it with the same arguments. */
template<typename T, int M>
LPT_DEV void lpt_eval_warp(const lpt_wall_geom<T> &g, int f, T s, T t,
                           lpt_v3<T> out[3 * M]) {
  constexpr int NO = 3 * M;
  T acc[3 * NO];
  for (int i = 0; i < 3 * NO; i++) acc[i] = (T) 0;
  const int nn = g.lx * g.lx;
  for (int idx = g.lane; idx < nn; idx += 32) {
    const int a = idx % g.lx;
    const int b = idx / g.lx;
    double ls[3], lt[3];
    lpt_lagrange<T>((double) s, g.zg, g.lx, a, ls);
    lpt_lagrange<T>((double) t, g.zg, g.lx, b, lt);
    const lpt_v3<T> pn = xf_node(g, f, a + 1, b + 1);
    T w[NO];
    w[0] = (T) (ls[0] * lt[0]);
    w[1] = (T) (ls[1] * lt[0]);
    w[2] = (T) (ls[0] * lt[1]);
    if (M == 2) {
      w[3 % NO] = (T) (ls[2] * lt[0]);
      w[4 % NO] = (T) (ls[1] * lt[1]);
      w[5 % NO] = (T) (ls[0] * lt[2]);
    }
    for (int o = 0; o < NO; o++) {
      acc[3 * o] += w[o] * pn.x;
      acc[3 * o + 1] += w[o] * pn.y;
      acc[3 * o + 2] += w[o] * pn.z;
    }
  }
  for (int i = 0; i < 3 * NO; i++) acc[i] = lpt_warp_sum(acc[i]);
  for (int o = 0; o < NO; o++)
    out[o] = mk3(acc[3 * o], acc[3 * o + 1], acc[3 * o + 2]);
}
#endif

/* eval_local / eval_nodes */
template<typename T>
LPT_DEV void lpt_eval2(const lpt_wall_geom<T> &g, int f, T s, T t,
                       lpt_v3<T> &x, lpt_v3<T> &xs, lpt_v3<T> &xt,
                       lpt_v3<T> &xss, lpt_v3<T> &xst, lpt_v3<T> &xtt) {
#if defined(__CUDA_ARCH__)
  if (g.warp) {
    lpt_v3<T> o[6];
    lpt_eval_warp<T, 2>(g, f, s, t, o);
    x = o[0]; xs = o[1]; xt = o[2]; xss = o[3]; xst = o[4]; xtt = o[5];
    return;
  }
#endif
  double cs[LPT_WALL_MAX_LX][3], ct[LPT_WALL_MAX_LX][3];
  lpt_fd_weights<T>(s, g.zg, g.lx, 2, cs);
  lpt_fd_weights<T>(t, g.zg, g.lx, 2, ct);
  const lpt_v3<T> z = mk3<T>(0, 0, 0);
  x = z; xs = z; xt = z; xss = z; xst = z; xtt = z;
  for (int b = 1; b <= g.lx; b++) {
    lpt_v3<T> a0 = z, a1 = z, a2 = z;
    for (int a = 1; a <= g.lx; a++) {
      const lpt_v3<T> p = xf_node(g, f, a, b);
      a0 = a0 + (T) cs[a - 1][0] * p;
      a1 = a1 + (T) cs[a - 1][1] * p;
      a2 = a2 + (T) cs[a - 1][2] * p;
    }
    x = x + (T) ct[b - 1][0] * a0;
    xs = xs + (T) ct[b - 1][0] * a1;
    xt = xt + (T) ct[b - 1][1] * a0;
    xss = xss + (T) ct[b - 1][0] * a2;
    xst = xst + (T) ct[b - 1][1] * a1;
    xtt = xtt + (T) ct[b - 1][2] * a0;
  }
}

/* eval_first */
template<typename T>
LPT_DEV void lpt_eval1(const lpt_wall_geom<T> &g, int f, T s, T t,
                       lpt_v3<T> &x, lpt_v3<T> &xs, lpt_v3<T> &xt) {
#if defined(__CUDA_ARCH__)
  if (g.warp) {
    lpt_v3<T> o[3];
    lpt_eval_warp<T, 1>(g, f, s, t, o);
    x = o[0]; xs = o[1]; xt = o[2];
    return;
  }
#endif
  double cs[LPT_WALL_MAX_LX][3], ct[LPT_WALL_MAX_LX][3];
  lpt_fd_weights<T>(s, g.zg, g.lx, 1, cs);
  lpt_fd_weights<T>(t, g.zg, g.lx, 1, ct);
  const lpt_v3<T> z = mk3<T>(0, 0, 0);
  x = z; xs = z; xt = z;
  for (int b = 1; b <= g.lx; b++) {
    lpt_v3<T> a0 = z, a1 = z;
    for (int a = 1; a <= g.lx; a++) {
      const lpt_v3<T> p = xf_node(g, f, a, b);
      a0 = a0 + (T) cs[a - 1][0] * p;
      a1 = a1 + (T) cs[a - 1][1] * p;
    }
    x = x + (T) ct[b - 1][0] * a0;
    xs = xs + (T) ct[b - 1][0] * a1;
    xt = xt + (T) ct[b - 1][1] * a0;
  }
}

/* surface_frame */
template<typename T>
LPT_DEV bool lpt_frame(const lpt_wall_geom<T> &g, int f, T s, T t,
                       lpt_v3<T> &x, lpt_v3<T> &xs, lpt_v3<T> &xt,
                       lpt_v3<T> &n, bool deriv, lpt_v3<T> &ns,
                       lpt_v3<T> &nt) {
  lpt_v3<T> xss, xst, xtt;
  if (deriv)
    lpt_eval2(g, f, s, t, x, xs, xt, xss, xst, xtt);
  else
    lpt_eval1(g, f, s, t, x, xs, xt);
  const lpt_v3<T> nv = cross3(xs, xt);
  const T nlen = nrm3(nv);
  const T orient = fr_of(g, f)[LPT_FR_ORIENT];
  if (!(nlen > (T) 0)) {
    n = mk3<T>(0, 0, 0); ns = n; nt = n;
    return false;
  }
  const lpt_v3<T> nu = ((T) 1 / nlen) * nv;
  n = orient * nu;
  if (deriv) {
    const lpt_v3<T> ds = cross3(xss, xt) + cross3(xs, xst);
    const lpt_v3<T> dt = cross3(xst, xt) + cross3(xs, xtt);
    ns = (orient / nlen) * (ds - dot3(nu, ds) * nu);
    nt = (orient / nlen) * (dt - dot3(nu, dt) * nu);
  } else {
    ns = mk3<T>(0, 0, 0); nt = ns;
  }
  return true;
}

template<typename T>
LPT_DEV T lpt_angle(lpt_v3<T> u, lpt_v3<T> v) {
  return atan2(nrm3(cross3(u, v)), dot3(u, v));
}

/* patch_bounds, in two passes over the samples (no sample storage). The
   margin is the smaller of the first-order and the (doubled) second-order
   bound of the surface between samples, see patch_bounds. */
template<typename T>
LPT_DEV void lpt_patch_bounds(const lpt_wall_geom<T> &g, int f,
                              const T box[4], lpt_v3<T> &c, T &r,
                              lpt_v3<T> &axis, T &theta, T slab[2]) {
  const int m = lpt_max(3, 2 * g.lx - 1);
  const T hs = (box[1] - box[0]) / (m - 1);
  const T ht = (box[3] - box[2]) / (m - 1);
  const T orient = fr_of(g, f)[LPT_FR_ORIENT];
  lpt_v3<T> sx = mk3<T>(0, 0, 0), sn = sx, x, xs, xt, xss, xst, xtt;
  T gs = 0, gt = 0, gss = 0, gtt = 0;
  bool degenerate = false;
  for (int b = 1; b <= m; b++) {
    for (int a = 1; a <= m; a++) {
      lpt_eval2(g, f, box[0] + (a - 1) * hs, box[2] + (b - 1) * ht, x, xs,
                xt, xss, xst, xtt);
      gs = lpt_max(gs, nrm3(xs));
      gt = lpt_max(gt, nrm3(xt));
      gss = lpt_max(gss, nrm3(xss));
      gtt = lpt_max(gtt, nrm3(xtt));
      const lpt_v3<T> nv = cross3(xs, xt);
      const T nl = nrm3(nv);
      if (nl > (T) 0) sn = sn + (orient / nl) * nv;
      else degenerate = true;
      sx = sx + x;
    }
  }
  c = ((T) 1 / (T) (m * m)) * sx;
  const T margin0 = lpt_min((T) 0.5 * (hs * gs + ht * gt),
                            (T) 0.25 * (hs * hs * gss + ht * ht * gtt));
  const T cmax = lpt_max(fabs(c.x), lpt_max(fabs(c.y), fabs(c.z)));
  T margin;
  const T nl = nrm3(sn);
  r = 0;
  if (degenerate || !(nl > (T) 0)) {
    for (int b = 1; b <= m; b++)
      for (int a = 1; a <= m; a++) {
        lpt_eval1(g, f, box[0] + (a - 1) * hs, box[2] + (b - 1) * ht, x,
                  xs, xt);
        r = lpt_max(r, nrm3(x - c));
      }
    margin = lpt_max(margin0, (T) 64 * lpt_eps<T>() * lpt_max(r, cmax));
    r = (T) 1.01 * (r + margin);
    axis = mk3<T>(0, 0, 1);
    theta = lpt_huge<T>();
    slab[0] = -r;
    slab[1] = r;
    return;
  }
  axis = ((T) 1 / nl) * sn;
  theta = 0;
  T dmax = 0;
  slab[0] = lpt_huge<T>();
  slab[1] = -lpt_huge<T>();
  lpt_v3<T> prev_row[2 * LPT_WALL_MAX_LX + 1];
  for (int b = 1; b <= m; b++) {
    lpt_v3<T> left = mk3<T>(0, 0, 0);
    for (int a = 1; a <= m; a++) {
      lpt_eval1(g, f, box[0] + (a - 1) * hs, box[2] + (b - 1) * ht, x, xs,
                xt);
      r = lpt_max(r, nrm3(x - c));
      const T h = dot3(x - c, axis);
      slab[0] = lpt_min(slab[0], h);
      slab[1] = lpt_max(slab[1], h);
      const lpt_v3<T> nv = cross3(xs, xt);
      const lpt_v3<T> nn = (orient / nrm3(nv)) * nv;
      theta = lpt_max(theta, lpt_angle(nn, axis));
      if (a > 1) dmax = lpt_max(dmax, lpt_angle(nn, left));
      if (b > 1) dmax = lpt_max(dmax, lpt_angle(nn, prev_row[a - 1]));
      left = nn;
      prev_row[a - 1] = nn;
    }
  }
  margin = lpt_max(margin0, (T) 64 * lpt_eps<T>() * lpt_max(r, cmax));
  r = (T) 1.01 * (r + margin);
  theta = (T) 1.01 * (theta + dmax);
  slab[0] -= (T) 1.01 * margin;
  slab[1] += (T) 1.01 * margin;
}

/* segment_sphere_interval */
template<typename T>
LPT_DEV bool lpt_seg_sphere(lpt_v3<T> x0, lpt_v3<T> dx, lpt_v3<T> c, T r,
                            T &a_in, T &a_out) {
  a_in = 0; a_out = 0;
  const T qa = dot3(dx, dx);
  const T qb = dot3(dx, x0 - c);
  const T qc = dot3(x0 - c, x0 - c) - r * r;
  if (qa <= (T) 0) {
    a_out = 1;
    return qc <= (T) 0;
  }
  const T disc = qb * qb - qa * qc;
  if (disc < (T) 0) return false;
  const T sq = sqrt(disc);
  a_in = lpt_max((T) 0, (-qb - sq) / qa);
  a_out = lpt_min((T) 1, (-qb + sq) / qa);
  return a_in <= a_out;
}

template<typename T>
LPT_DEV bool lpt_at_bound(T s, T t, T al, const T lo[2], const T hi[2]) {
  return s <= lo[0] || t <= lo[1] || s >= hi[0] || t >= hi[1] ||
    al <= (T) -0.5 || al >= (T) 1.5;
}

/* newton_intersect */
template<typename T>
LPT_DEV int lpt_newton(const lpt_wall_geom<T> &g, int f, lpt_v3<T> x0,
                       lpt_v3<T> dx, T a, const T box[4], T s0, T t0,
                       T alpha0, bool exact, T &s, T &t, T &alpha,
                       lpt_v3<T> &n, int &iters) {
  const T eps = lpt_eps<T>();
  const T *rec = fr_of(g, f);
  const T ext = (T) 0.5 * lpt_max(box[1] - box[0], box[3] - box[2]);
  const T lo[2] = {lpt_max((T) -1.25, box[0] - ext),
                   lpt_max((T) -1.25, box[2] - ext)};
  const T hi[2] = {lpt_min((T) 1.25, box[1] + ext),
                   lpt_min((T) 1.25, box[3] + ext)};
  const T xmax = lpt_max(fabs(x0.x), lpt_max(fabs(x0.y), fabs(x0.z)));
  const T tolf = (T) 64 * eps * (rec[LPT_FR_SCALE] + xmax);
  const T tolh = (T) 4 * eps * (rec[LPT_FR_SCALE] + xmax);
  int status = LPT_NEWTON_NOT_CONVERGED;
  s = lpt_clamp(s0, lo[0], hi[0]);
  t = lpt_clamp(t0, lo[1], hi[1]);
  alpha = lpt_clamp(alpha0, (T) -0.5, (T) 1.5);
  iters = 0;

  /* Residual: point and normal only (first derivatives). The normal
     derivatives of the exact Jacobian (a > 0) are evaluated once per
     Newton step at the current iterate, not at line-search trials or at
     an iterate where the iteration stops (see newton_intersect). */
  lpt_v3<T> x, xs, xt, ns, nt;
  if (!lpt_frame(g, f, s, t, x, xs, xt, n, false, ns, nt))
    return LPT_NEWTON_SINGULAR;
  lpt_v3<T> fv = x0 + alpha * dx - x + a * n;
  T fn = nrm3(fv);

  for (int it = 1; it <= LPT_NEWTON_MAX_ITER; it++) {
    iters = it;
    if (fn <= tolh) return LPT_NEWTON_CONVERGED;

    if (exact && a > (T) 0) {
      lpt_v3<T> xd, nd;
      lpt_frame(g, f, s, t, xd, xs, xt, nd, true, ns, nt);
    }
    lpt_v3<T> c1 = dx, c2 = (T) -1 * xs, c3 = (T) -1 * xt;
    if (exact && a > (T) 0) {
      c2 = c2 + a * ns;
      c3 = c3 + a * nt;
    }
    const lpt_v3<T> c23 = cross3(c2, c3);
    const T det = dot3(c1, c23);
    const T dscale = nrm3(c1) * nrm3(c2) * nrm3(c3);
    if (fabs(det) <= (T) 1.0e3 * eps * dscale)
      return fn <= (T) 16 * tolf ? LPT_NEWTON_CONVERGED : LPT_NEWTON_SINGULAR;
    const T d1 = -dot3(fv, c23) / det;
    const T d2 = -dot3(c1, cross3(fv, c3)) / det;
    const T d3 = -dot3(c1, cross3(c2, fv)) / det;

    T lam = 1, atry = alpha, stry = s, ttry = t, fntry = lpt_huge<T>();
    lpt_v3<T> xtry, xstry, xttry, ntry, nstry, nttry, ftry;
    bool oktry = false;
    for (int ih = 1; ih <= LPT_NEWTON_MAX_HALVINGS; ih++) {
      atry = lpt_clamp(alpha + lam * d1, (T) -0.5, (T) 1.5);
      stry = lpt_clamp(s + lam * d2, lo[0], hi[0]);
      ttry = lpt_clamp(t + lam * d3, lo[1], hi[1]);
      oktry = lpt_frame(g, f, stry, ttry, xtry, xstry, xttry, ntry, false,
                        nstry, nttry);
      if (oktry) {
        ftry = x0 + atry * dx - xtry + a * ntry;
        fntry = nrm3(ftry);
        if (fntry < fn) break;
      }
      lam = (T) 0.5 * lam;
    }
    if (!oktry || fntry >= fn) {
      if (fn <= (T) 16 * tolf) status = LPT_NEWTON_CONVERGED;
      else if (lpt_at_bound(s, t, alpha, lo, hi)) status = LPT_NEWTON_OUTSIDE;
      return status;
    }
    const T stepn = lpt_max(fabs(atry - alpha),
                            lpt_max(fabs(stry - s), fabs(ttry - t)));
    alpha = atry; s = stry; t = ttry;
    x = xtry; xs = xstry; xt = xttry; n = ntry;
    fv = ftry; fn = fntry;
    if (stepn <= (T) 100 * eps && fn <= (T) 16 * tolf)
      return LPT_NEWTON_CONVERGED;
  }
  if (fn <= (T) 16 * tolf) status = LPT_NEWTON_CONVERGED;
  else if (lpt_at_bound(s, t, alpha, lo, hi)) status = LPT_NEWTON_OUTSIDE;
  return status;
}


LPT_DEV void lpt_edge_st(int k, double u, double &s, double &t) {
  switch (k) {
  case 1: s = -1; t = u; break;
  case 2: s = 1; t = u; break;
  case 3: s = u; t = -1; break;
  default: s = u; t = 1; break;
  }
}

/* edge_point: 1D contraction over the lx nodes of the edge with the single
   non-zero weight w of the fixed end node n0 (-1 or 1), term by term the
   tensor-product evaluation of lpt_eval2 (the omitted terms are exact
   zeros). One weight array, reused for both directions. */
template<typename T>
LPT_DEV void lpt_edge_point(const lpt_wall_geom<T> &g, int f, int k, T u,
                            lpt_v3<T> &e, lpt_v3<T> &ep, lpt_v3<T> &epp) {
  double c[LPT_WALL_MAX_LX][3];
  const int n0 = (k == 1 || k == 3) ? 1 : g.lx;
  lpt_fd_weights<T>((T) (n0 == 1 ? -1 : 1), g.zg, g.lx, 0, c);
  const T w = (T) c[n0 - 1][0];
  lpt_fd_weights<T>(u, g.zg, g.lx, 2, c);
  e = mk3<T>(0, 0, 0); ep = e; epp = e;
  if (k <= 2) {
    /* s = -1 or 1, along t: node column n0 */
    for (int b = 1; b <= g.lx; b++) {
      const lpt_v3<T> p = w * xf_node(g, f, n0, b);
      e = e + (T) c[b - 1][0] * p;
      ep = ep + (T) c[b - 1][1] * p;
      epp = epp + (T) c[b - 1][2] * p;
    }
  } else {
    /* t = -1 or 1, along s: node row n0 */
    for (int a = 1; a <= g.lx; a++) {
      const lpt_v3<T> p = xf_node(g, f, a, n0);
      e = e + (T) c[a - 1][0] * p;
      ep = ep + (T) c[a - 1][1] * p;
      epp = epp + (T) c[a - 1][2] * p;
    }
    e = w * e; ep = w * ep; epp = w * epp;
  }
}

template<typename T>
LPT_DEV lpt_v3<T> lpt_edge_node(const lpt_wall_geom<T> &g, int f, int k,
                                int i) {
  switch (k) {
  case 1: return xf_node(g, f, 1, i);
  case 2: return xf_node(g, f, g.lx, i);
  case 3: return xf_node(g, f, i, 1);
  default: return xf_node(g, f, i, g.lx);
  }
}

/* segment_segment */
template<typename T>
LPT_DEV void lpt_seg_seg(lpt_v3<T> p0, lpt_v3<T> d0, lpt_v3<T> q0,
                         lpt_v3<T> d1, T &s, T &t, T &dist) {
  const T eps = lpt_eps<T>();
  const lpt_v3<T> w = p0 - q0;
  const T a = dot3(d0, d0), b = dot3(d0, d1), c = dot3(d1, d1);
  const T d = dot3(d0, w), e = dot3(d1, w);
  const T den = a * c - b * b;
  s = den > eps * a * c ? lpt_clamp((b * e - c * d) / den, (T) 0, (T) 1)
                        : (T) 0;
  t = c > (T) 0 ? (b * s + e) / c : (T) 0;
  if (t < (T) 0 || t > (T) 1) {
    t = lpt_clamp(t, (T) 0, (T) 1);
    s = a > (T) 0 ? lpt_clamp((b * t - d) / a, (T) 0, (T) 1) : (T) 0;
  }
  dist = nrm3(p0 + s * d0 - q0 - t * d1);
}

/* rim_intersect, x0 facet-local */
template<typename T>
LPT_DEV void lpt_rim(const lpt_wall_geom<T> &g, int f, lpt_v3<T> x0,
                     lpt_v3<T> dx, T a, T &alpha, bool &found,
                     lpt_v3<T> &nc, lpt_wall_cnt &cnt) {
  const T eps = lpt_eps<T>();
  const T *rec = fr_of(g, f);
  const T xmax = lpt_max(fabs(x0.x), lpt_max(fabs(x0.y), fabs(x0.z)));
  const T tolf = (T) 64 * eps * (rec[LPT_FR_SCALE] + xmax);
  cnt.nw[LPT_NW_RIM] += 1u;

  for (int k = 1; k <= 4; k++) {
    const lpt_v3<T> e0 = fr3(g, f, LPT_FR_CX + 3 * (k - 1));
    const lpt_v3<T> nf = fr3(g, f, LPT_FR_CN + 3 * (k - 1));
    const T qa = dot3(dx, dx);
    const T qb = (T) 2 * dot3(dx, x0 - e0);
    const T qc = dot3(x0 - e0, x0 - e0) - a * a;
    if (qb >= (T) 0 || qa <= (T) 0) continue;
    const T disc = qb * qb - (T) 4 * qa * qc;
    if (disc < (T) 0) continue;
    const T al = lpt_max((T) 0, (-qb - sqrt(disc)) / ((T) 2 * qa));
    if (al > (T) 1 || al >= alpha) continue;
    const lpt_v3<T> x = x0 + al * dx;
    if (dot3(x - e0, nf) > tolf) continue;
    alpha = al;
    found = true;
    nc = ((T) 1 / lpt_max(nrm3(e0 - x), (T) 1e-30)) * (e0 - x);
  }

  for (int k = 1; k <= 4; k++) {
    if (rec[LPT_FR_ELEN + k - 1] <= (T) 0) continue;
    T qa, qb;
    if (!lpt_seg_sphere(x0, dx, fr3(g, f, LPT_FR_EC + 3 * (k - 1)),
                        rec[LPT_FR_ER + k - 1] + a, qa, qb) || qa > alpha)
      continue;

    T dm = lpt_huge<T>(), al_close = 0, u_close = 0;
    lpt_v3<T> ed = mk3<T>(0, 0, 0);
    for (int i = 1; i <= g.lx - 1; i++) {
      const lpt_v3<T> p = lpt_edge_node(g, f, k, i);
      const lpt_v3<T> q = lpt_edge_node(g, f, k, i + 1);
      T al, v, b1;
      lpt_seg_seg(x0, dx, p, q - p, al, v, b1);
      if (b1 < dm) {
        dm = b1;
        al_close = al;
        u_close = g.zg[i - 1] + v * (g.zg[i] - g.zg[i - 1]);
        ed = ((T) 1 / lpt_max(nrm3(q - p), (T) 1e-30)) * (q - p);
      }
    }
    if (dm > a + rec[LPT_FR_EB + k - 1]) continue;
    const lpt_v3<T> dperp = dx - dot3(dx, ed) * ed;
    if (nrm3(dperp) <= eps * nrm3(dx)) continue;
    const T al_entry = al_close -
      sqrt(lpt_max(a * a - dm * dm, (T) 0)) / nrm3(dperp);

    int status = LPT_NEWTON_NOT_CONVERGED;
    bool conv = false;
    T al = 0, u = 0;
    lpt_v3<T> rr;
    for (int attempt = 1; attempt <= 2; attempt++) {
      u = u_close;
      al = lpt_clamp(attempt == 1 ? al_entry : al_close, (T) -0.5, (T) 1.5);
      conv = false;
      status = LPT_NEWTON_NOT_CONVERGED;
      cnt.nw[LPT_NW_RIM_SOLVES] += 1u;
      lpt_v3<T> e, ep, epp;
      lpt_edge_point(g, f, k, u, e, ep, epp);
      rr = x0 + al * dx - e;
      T g1 = (dot3(rr, rr) - a * a) / ((T) 2 * a);
      T g2 = dot3(rr, ep) / nrm3(ep);
      T gn = sqrt(g1 * g1 + g2 * g2);
      int it;
      for (it = 1; it <= LPT_NEWTON_MAX_ITER; it++) {
        if (gn <= tolf) { conv = true; break; }
        if (al <= (T) -0.5 || al >= (T) 1.5) {
          status = LPT_NEWTON_OUTSIDE;
          break;
        }
        const T j11 = dot3(rr, dx) / a;
        const T j12 = -dot3(rr, ep) / a;
        const T j21 = dot3(dx, ep) / nrm3(ep);
        const T j22 = (-dot3(ep, ep) + dot3(rr, epp)) / nrm3(ep);
        const T det = j11 * j22 - j12 * j21;
        if (fabs(det) <= (T) 1.0e3 * eps * (fabs(j11 * j22) + fabs(j12 * j21))) {
          /* path tangent to the tube while outside it: no entry */
          if (g1 > (T) 0) status = LPT_NEWTON_OUTSIDE;
          break;
        }
        cnt.nw[LPT_NW_RIM_ITERS] += 1u;
        const T dal = -(j22 * g1 - j12 * g2) / det;
        const T du = -(j11 * g2 - j21 * g1) / det;
        T lam = 1, altry = al, utry = u, g1t = g1, g2t = g2, gnt = gn;
        lpt_v3<T> e1, ept, eppt, rtry = rr;
        for (int ih = 1; ih <= LPT_NEWTON_MAX_HALVINGS; ih++) {
          altry = lpt_clamp(al + lam * dal, (T) -0.5, (T) 1.5);
          utry = lpt_clamp(u + lam * du, (T) -1.25, (T) 1.25);
          lpt_edge_point(g, f, k, utry, e1, ept, eppt);
          rtry = x0 + altry * dx - e1;
          g1t = (dot3(rtry, rtry) - a * a) / ((T) 2 * a);
          g2t = dot3(rtry, ept) / nrm3(ept);
          gnt = sqrt(g1t * g1t + g2t * g2t);
          if (gnt < gn) break;
          lam = (T) 0.5 * lam;
        }
        if (gnt >= gn) {
          conv = gn <= (T) 16 * tolf;
          if (!conv && (g1 > (T) 0 || fabs(u) >= (T) 1.25))
            status = LPT_NEWTON_OUTSIDE;
          break;
        }
        al = altry; u = utry; ep = ept; epp = eppt; rr = rtry;
        g1 = g1t; g2 = g2t; gn = gnt;
      }
      if (conv) status = LPT_NEWTON_CONVERGED;
      if (status != LPT_NEWTON_NOT_CONVERGED) break;
    }
    if (status == LPT_NEWTON_NOT_CONVERGED) cnt.c[LPT_ST_UNRESOLVED] += 1;
    if (!conv) continue;
    if (fabs(u) > (T) 1 || al < (T) 0 || al > (T) 1 || al >= alpha) continue;
    if (dot3(dx, rr) >= (T) 0) continue;
    double s, t;
    lpt_edge_st(k, (double) u, s, t);
    lpt_v3<T> x, xs, xt, nfe, ns, nt;
    if (!lpt_frame(g, f, (T) s, (T) t, x, xs, xt, nfe, false, ns, nt) ||
        dot3(rr, nfe) > tolf)
      continue;
    alpha = al;
    found = true;
    nc = ((T) -1 / nrm3(rr)) * rr;
  }
}

/* Record a converged root, see accept_root in lpt_wall_facet_intersect */
template<typename T>
LPT_DEV bool lpt_accept(T s, T t, T al, lpt_v3<T> n, lpt_v3<T> dx,
                        T tol_st, T tol_al, T &alpha, bool &found,
                        lpt_v3<T> &nc) {
  const bool ok = fabs(s) <= (T) 1 + tol_st && fabs(t) <= (T) 1 + tol_st &&
    al >= -tol_al && al <= (T) 1 && dot3(dx, n) > (T) 0;
  if (ok && lpt_max((T) 0, al) < alpha) {
    alpha = lpt_max((T) 0, al);
    found = true;
    nc = n;
  }
  return ok;
}

/*
 * Whether the path xc -> xc + dx (xc relative to the facet-local bounding
 * sphere centre) of a particle of radius a misses the oriented bounding box
 * of the facet record rec, grown by a + tol on every side: the box spans
 * the slab along the cone axis and the lateral ranges along t1 and
 * axis x t1 (obb_path_miss in lpt_wall_geometry.f90). Liang-Barsky
 * clipping of the path parameter.
 */
template<typename T>
LPT_DEV bool lpt_obb_miss(const T *rec, lpt_v3<T> xc, lpt_v3<T> dx, T a,
                          T tol) {
  const lpt_v3<T> ax = mk3(rec[LPT_FR_AXIS], rec[LPT_FR_AXIS + 1],
                           rec[LPT_FR_AXIS + 2]);
  const lpt_v3<T> t1 = mk3(rec[LPT_FR_T1], rec[LPT_FR_T1 + 1],
                           rec[LPT_FR_T1 + 2]);
  const lpt_v3<T> t2 = cross3(ax, t1);
  const T u0[3] = {dot3(xc, ax), dot3(xc, t1), dot3(xc, t2)};
  const T du[3] = {dot3(dx, ax), dot3(dx, t1), dot3(dx, t2)};
  const T lo[3] = {rec[LPT_FR_SLAB], rec[LPT_FR_LAT], rec[LPT_FR_LAT + 2]};
  const T hi[3] = {rec[LPT_FR_SLAB + 1], rec[LPT_FR_LAT + 1],
                   rec[LPT_FR_LAT + 3]};
  T s0 = 0, s1 = 1;
  for (int d = 0; d < 3; d++) {
    const T l = lo[d] - a - tol;
    const T h = hi[d] + a + tol;
    if (du[d] == (T) 0) {
      if (u0[d] < l || u0[d] > h) return true;
    } else {
      const T ta = (l - u0[d]) / du[d];
      const T tb = (h - u0[d]) / du[d];
      s0 = lpt_max(s0, lpt_min(ta, tb));
      s1 = lpt_min(s1, lpt_max(ta, tb));
      if (s0 > s1) return true;
    }
  }
  return false;
}

/* Parameter box of the patch with quadtree code cd at depth dep, by the
   same halvings as the subdivision (patch_box in lpt_wall_geometry.f90) */
template<typename T>
LPT_DEV void lpt_patch_box(int dep, int cd, T box[4]) {
  box[0] = -1; box[1] = 1; box[2] = -1; box[3] = 1;
  for (int l = 1; l <= dep; l++) {
    const int k = (cd >> (2 * (dep - l))) & 3;
    const T sm = (T) 0.5 * (box[0] + box[1]);
    const T tm = (T) 0.5 * (box[2] + box[3]);
    if (k == 0 || k == 2) box[1] = sm; else box[0] = sm;
    if (k < 2) box[3] = tm; else box[2] = tm;
  }
}

/* lpt_wall_facet_intersect, x0g in global coordinates. With have_hint, a
   Newton solve on a patch containing (sh, th) starts there (broad-phase
   hint, see LPT_WALL_BROAD_HINT); otherwise at (sg, tg) on the whole facet
   with have_guess, else at the patch centre. */
template<typename T>
LPT_DEV void lpt_facet_intersect(const lpt_wall_geom<T> &g, int f,
                                 lpt_v3<T> x0g, lpt_v3<T> dx, T a,
                                 T sg, T tg, bool have_guess, T &alpha,
                                 bool &found, lpt_v3<T> &nc, bool &is_rim,
                                 T tie, lpt_wall_cnt &cnt,
                                 bool have_hint = false, T sh = 0,
                                 T th = 0) {
  const T eps = lpt_eps<T>();
  const T pi = (T) 3.14159265358979323846;
  const T *rec = fr_of(g, f);
  found = false;
  is_rim = false;
  nc = mk3<T>(0, 0, 0);
  const T dxl = nrm3(dx);
  if (!(dxl > (T) 0)) return;
  const lpt_v3<T> dxn = ((T) 1 / dxl) * dx;
  const T tol_st = (T) 1.0e3 * eps;
  const T tol_al = (T) 64 * eps * rec[LPT_FR_SCALE] / dxl;
  const lpt_v3<T> x0 = x0g - fr3(g, f, LPT_FR_ORIGIN);
  const lpt_v3<T> cl = fr3(g, f, LPT_FR_CENTER);
  const lpt_v3<T> ax0 = fr3(g, f, LPT_FR_AXIS);

  if (lpt_obb_miss(rec, x0 - cl, dx, a, (T) 0)) return;
  T hmax;
  T a_in, a_out;

  T boxes[LPT_PATCH_STACK][4];
  int depth[LPT_PATCH_STACK];
  int code[LPT_PATCH_STACK];
  int top = 0;
  boxes[0][0] = -1; boxes[0][1] = 1; boxes[0][2] = -1; boxes[0][3] = 1;
  depth[0] = 0;
  code[0] = 0;
  while (top >= 0) {
    T box[4] = {boxes[top][0], boxes[top][1], boxes[top][2], boxes[top][3]};
    const int dep = depth[top];
    const int cd = code[top];
    top--;
    cnt.nw[LPT_NW_PATCHES] += 1u;

    lpt_v3<T> c, axis;
    T r, theta, slab[2];
    if (dep == 0) {
      c = cl; r = rec[LPT_FR_RADIUS]; axis = ax0; theta = rec[LPT_FR_ANGLE];
      slab[0] = rec[LPT_FR_SLAB]; slab[1] = rec[LPT_FR_SLAB + 1];
    } else if (dep <= g.pc_depth) {
      const T *pb = pc_of(g, f, dep, cd);
      c = mk3(pb[0], pb[1], pb[2]); r = pb[3];
      axis = mk3(pb[4], pb[5], pb[6]); theta = pb[7];
      slab[0] = pb[8]; slab[1] = pb[9];
    } else {
      lpt_patch_bounds(g, f, box, c, r, axis, theta, slab);
    }
    if (!lpt_seg_sphere(x0, dx, c, r + a, a_in, a_out) || a_in > alpha)
      continue;
    hmax = lpt_max(dot3(x0 - c, axis), dot3(x0 + dx - c, axis));
    if (hmax < slab[0] - a) continue;

    const T cosang = dot3(dxn, axis);
    bool graph = false;
    if (theta < (T) 0.5 * pi) {
      const T sth = sin(theta);
      if (cosang < -sth) continue;
      graph = cosang > sth;
    }

    bool subdivide = false;
    const T sm = (T) 0.5 * (box[0] + box[1]);
    const T tm = (T) 0.5 * (box[2] + box[3]);
    if (graph || dep == LPT_PATCH_MAX_DEPTH) {
      T s0 = sm, t0 = tm;
      bool hinted = false;
      if (have_hint && sh >= box[0] && sh <= box[1] && th >= box[2] &&
          th <= box[3]) {
        s0 = sh;
        t0 = th;
        hinted = true;
      } else if (dep == 0 && have_guess) {
        s0 = lpt_clamp(sg, (T) -1, (T) 1);
        t0 = lpt_clamp(tg, (T) -1, (T) 1);
      }
      lpt_v3<T> xg, xs, xt, ng, ns, nt;
      T al0 = (T) 0.5 * (a_in + a_out);
      if (lpt_frame(g, f, s0, t0, xg, xs, xt, ng, false, ns, nt)) {
        const T den = dot3(dx, ng);
        if (fabs(den) > eps * dxl)
          al0 = dot3(xg - a * ng - x0, ng) / den;
      }
      T s, t, al;
      lpt_v3<T> nrm;
      int iters;
      int status = lpt_newton(g, f, x0, dx, a, box, s0, t0, al0, false, s,
                              t, al, nrm, iters);
      lpt_cnt_newton(cnt, status, iters, hinted);
      if ((status == LPT_NEWTON_SINGULAR ||
           status == LPT_NEWTON_NOT_CONVERGED) && a > (T) 0 &&
          rec[LPT_FR_PLANAR] == (T) 0) {
        status = lpt_newton(g, f, x0, dx, a, box, s0, t0, al0, true, s, t,
                            al, nrm, iters);
        lpt_cnt_newton(cnt, status, iters, hinted);
      }
      bool valid = false;
      if (status == LPT_NEWTON_CONVERGED)
        valid = lpt_accept(s, t, al, nrm, dx, tol_st, tol_al, alpha, found,
                           nc);
      if (valid) cnt.nw[LPT_NW_ACCEPT] += 1u;
      if (!valid && !graph && dep == LPT_PATCH_MAX_DEPTH) {
        status = lpt_newton(g, f, x0, dx, a, box, sm, tm, a_out, a > (T) 0,
                            s, t, al, nrm, iters);
        lpt_cnt_newton(cnt, status, iters, false);
        if (status == LPT_NEWTON_CONVERGED)
          valid = lpt_accept(s, t, al, nrm, dx, tol_st, tol_al, alpha,
                             found, nc);
        if (valid) cnt.nw[LPT_NW_ACCEPT] += 1u;
        if (!valid) cnt.c[LPT_ST_UNRESOLVED] += 1;
      } else if (!valid) {
        if (status == LPT_NEWTON_CONVERGED ||
            (status == LPT_NEWTON_OUTSIDE && graph)) {
          /* the unique crossing is outside this patch or this step */
        } else if (dep < LPT_PATCH_MAX_DEPTH) {
          subdivide = true;
        } else {
          cnt.c[LPT_ST_UNRESOLVED] += 1;
        }
      }
    } else {
      subdivide = true;
    }

    if (subdivide) {
      const T q[4][4] = {{box[0], sm, box[2], tm}, {sm, box[1], box[2], tm},
                         {box[0], sm, tm, box[3]}, {sm, box[1], tm, box[3]}};
      for (int k = 0; k < 4; k++) {
        top++;
        depth[top] = dep + 1;
        code[top] = 4 * cd + k;
        for (int i = 0; i < 4; i++) boxes[top][i] = q[k][i];
      }
    }
  }

  /* Edge and corner contacts after the surface, bounded by alpha - tie
     once a surface contact is known, by the input alpha otherwise (see
     lpt_wall_facet_intersect); rim contacts have alpha >= 0 */
  if (a > (T) 0) {
    T al_r = found ? alpha - tie : alpha;
    bool fd_r = false;
    lpt_v3<T> nc_r = mk3<T>(0, 0, 0);
    if (al_r > (T) 0) lpt_rim(g, f, x0, dx, a, al_r, fd_r, nc_r, cnt);
    if (fd_r) {
      alpha = al_r;
      nc = nc_r;
      found = true;
      is_rim = true;
    }
  }
}

/* facet_st_from_rst */
template<typename T>
LPT_DEV void lpt_st_from_rst(int facet, T r, T s, T t, T &sf, T &tf) {
  switch (facet) {
  case 1: case 2: sf = s; tf = t; break;
  case 3: case 4: sf = r; tf = t; break;
  default: sf = r; tf = s; break;
  }
  sf = lpt_clamp(sf, (T) -1, (T) 1);
  tf = lpt_clamp(tf, (T) -1, (T) 1);
}

/*
 * Start-of-step overlap repair. A particle whose start position p0 lies
 * closer than its radius a to a candidate facet (centre less than a inside
 * the fluid, or less than a beyond the surface) cannot be handled by the
 * swept-sphere search, whose contacts start at the step parameter 0; it
 * would stay in the wall. Such an overlap is left by a contact the search
 * missed or by a restored state. The closest point X of each candidate
 * facet whose bounding sphere (and, with the cache, one of whose
 * subpatch bounds, lpt_subpatch_reject with dx = 0) is within a of p0 is
 * found (Gauss-Newton on (s, t), clamped to the facet, from the centre of
 * every surviving leaf patch, or from the best point of a 5 x 5 grid
 * without the cache or with more than LPT_PUSH_MAX_SEEDS leaves); it is
 * accepted
 * when p0 - X is along the facet normal n there (a true foot point, also
 * on an edge shared with a neighbour). With the signed distance
 * sd = (p0 - X) . n (outward normal, sd = -a at contact), the deepest
 * overlap sd + a > tol over the facets moves p0 to X - (a + tol) n, the
 * position of a resting contact as after a bounce. The swept-sphere
 * search then runs from there, so a particle moving into the wall bounces
 * at once. Returns whether p0 was moved.
 */
#define LPT_PUSH_MAX_SEEDS 8

template<typename T, int NCOLLECT = 0>
LPT_DEV bool lpt_subpatch_reject(const lpt_wall_geom<T> &g, int f,
                                 const T *rec, lpt_v3<T> x0, lpt_v3<T> dx,
                                 T a, T dl1, int &leaf,
                                 int *leaves = nullptr);

template<typename T>
LPT_DEV bool lpt_push_out(const lpt_wall_geom<T> &g, int el, lpt_v3<T> &p0,
                          T a) {
  if (!(a > (T) 0)) return false;
  const T eps = lpt_eps<T>();
  T best = 0;
  lpt_v3<T> pnew = p0;
  for (int k = g.el_ptr[el - 1]; k < g.el_ptr[el]; k++) {
    const int f = g.el_facets[k - 1];
    const T *rec = fr_of(g, f);
    const lpt_v3<T> org = fr3(g, f, LPT_FR_ORIGIN);
    const lpt_v3<T> x0 = p0 - org;
    if (nrm3(x0 - fr3(g, f, LPT_FR_CENTER)) > rec[LPT_FR_RADIUS] + a)
      continue;
    /* With the cache: the subpatch bounds of a resting particle (dx = 0).
       A foot point X closer than a lies in a leaf patch whose bounds the
       sphere of radius a around p0 reaches, so a facet without such a leaf
       has no overlap to repair. The surviving leaves (at most
       LPT_PUSH_MAX_SEEDS, else nleaf = -1) seed the closest-point search
       at their centres; without the cache, or with more leaves, a 5 x 5
       grid over the facet gives the one seed. */
    int leaves[LPT_PUSH_MAX_SEEDS];
    int nleaf = -1;
    if (g.pc) {
      int leaf;
      if (lpt_subpatch_reject<T, LPT_PUSH_MAX_SEEDS>(
              g, f, rec, x0, mk3((T) 0, (T) 0, (T) 0), a, (T) 0, leaf,
              leaves))
        continue;
      nleaf = leaf;
    }
    const int dleaf = g.pc_depth < LPT_PATCH_MAX_DEPTH ? g.pc_depth
      : LPT_PATCH_MAX_DEPTH;
    const int nseed = nleaf > 0 ? nleaf : 1;
    for (int is = 0; is < nseed; is++) {
      lpt_v3<T> x, xs, xt, n, ns, nt;
      T s = 0, t = 0;
      if (nleaf > 0) {
        /* Centre of the surviving leaf */
        T box[4];
        lpt_patch_box(dleaf, leaves[is], box);
        s = (T) 0.5 * (box[0] + box[1]);
        t = (T) 0.5 * (box[2] + box[3]);
      } else {
        /* Seed grid */
        T dmin = lpt_huge<T>();
        for (int j = 0; j < 5; j++) {
          for (int i = 0; i < 5; i++) {
            const T si = (T) -1 + (T) 0.5 * i, tj = (T) -1 + (T) 0.5 * j;
            lpt_eval1(g, f, si, tj, x, xs, xt);
            const T dd = nrm3(x - x0);
            if (dd < dmin) { dmin = dd; s = si; t = tj; }
          }
        }
      }
      /* Gauss-Newton on |X(s, t) - x0|^2, clamped to the facet */
      for (int it = 0; it < 12; it++) {
        lpt_eval1(g, f, s, t, x, xs, xt);
        const lpt_v3<T> fv = x - x0;
        const T a11 = dot3(xs, xs), a12 = dot3(xs, xt), a22 = dot3(xt, xt);
        const T b1 = -dot3(xs, fv), b2 = -dot3(xt, fv);
        const T det = a11 * a22 - a12 * a12;
        if (!(det > eps * a11 * a22)) break;
        const T ds = (b1 * a22 - b2 * a12) / det;
        const T dt = (a11 * b2 - a12 * b1) / det;
        const T sn = lpt_clamp(s + ds, (T) -1, (T) 1);
        const T tn = lpt_clamp(t + dt, (T) -1, (T) 1);
        const T step = fabs(sn - s) + fabs(tn - t);
        s = sn;
        t = tn;
        if (step <= (T) 1.0e3 * eps) break;
      }
      if (!lpt_frame(g, f, s, t, x, xs, xt, n, false, ns, nt)) continue;
      const lpt_v3<T> r = x0 - x;
      const T sd = dot3(r, n);
      if (!(fabs(sd) < a)) continue;
      /* Foot point: p0 - X along the normal */
      const lpt_v3<T> rt = r - sd * n;
      if (nrm3(rt) > (T) 1.0e-3 * a) continue;
      const T tol = (T) 16 * eps * rec[LPT_FR_SCALE];
      const T depth = sd + a;
      if (depth > (T) 4 * tol && depth > best) {
        best = depth;
        pnew = x - (a + tol) * n + org;
      }
    }
  }
  if (best > (T) 0) {
    p0 = pnew;
    return true;
  }
  return false;
}

/* lpt_wall_collide: el is 1-based; rst may be null; hint is the broad-
   phase patch hint (0: none), used for the first bounce */
template<typename T>
LPT_DEV int lpt_collide(const lpt_wall_geom<T> &g, int el, lpt_v3<T> p0,
                        lpt_v3<T> &p1, T a, T e_n,
                        lpt_v3<T> normals[LPT_WALL_MAX_BOUNCES],
                        const T *rst, lpt_wall_cnt &cnt,
                        bool count_reach = true, int hint = 0) {
  /* Hinted facet and the centre of the hinted leaf patch */
  const int f_hint = hint >> 8;
  T sh = 0, th = 0;
  if (f_hint > 0) {
    T hb[4];
    lpt_patch_box(g.pc_depth, hint & 0xff, hb);
    sh = (T) 0.5 * (hb[0] + hb[1]);
    th = (T) 0.5 * (hb[2] + hb[3]);
  }
  const T eps = lpt_eps<T>();
  int n_hits = 0;
  if (el < 1 || el > g.nelv) return 0;
  if (g.el_ptr[el - 1] >= g.el_ptr[el]) return 0;
  if (count_reach && nrm3(p1 - p0) + a > g.el_radius[el - 1])
    cnt.c[LPT_ST_REACH] += 1;

  lpt_v3<T> q0 = p0, q1 = p1;
  /* Repair a start position that overlaps the wall */
  const unsigned long long tp0 = lpt_timer_ns();
  if (lpt_push_out(g, el, q0, a)) cnt.pushed += 1u;
  cnt.t_push += (unsigned int) (lpt_timer_ns() - tp0);
  for (int bounce = 1; bounce <= LPT_WALL_MAX_BOUNCES + 1; bounce++) {
    const lpt_v3<T> dx = q1 - q0;
    if (!(nrm3(dx) > (T) 0)) break;
    T alpha = lpt_huge<T>();
    int fbest = 0;
    bool rim_best = false;
    lpt_v3<T> nbest = mk3<T>(0, 0, 0);
    const T qmax = lpt_max(fabs(q0.x), lpt_max(fabs(q0.y), fabs(q0.z)));
    const T a_tie = ((T) 128 * eps * (qmax + nrm3(dx)) + (T) 1.0e-3 * a) /
      nrm3(dx);
    for (int k = g.el_ptr[el - 1]; k < g.el_ptr[el]; k++) {
      const int f = g.el_facets[k - 1];
      bool have_guess = false;
      T sg = 0, tg = 0;
      if (bounce == 1 && rst != 0 && g.fi[2 * (f - 1)] == el &&
          g.fi[2 * (f - 1) + 1] > 0) {
        lpt_st_from_rst(g.fi[2 * (f - 1) + 1], rst[0], rst[1], rst[2], sg,
                        tg);
        have_guess = true;
      }
      T al_c = rim_best ? alpha + a_tie : alpha;
      bool found, rim;
      lpt_v3<T> nc;
      lpt_facet_intersect(g, f, q0, dx, a, sg, tg, have_guess, al_c, found,
                          nc, rim, a_tie, cnt, bounce == 1 && f == f_hint,
                          sh, th);
      if (found) {
        if (rim && !rim_best) found = al_c < alpha - a_tie;
        else if (!rim && rim_best) found = al_c < alpha + a_tie;
        else found = al_c < alpha;
      }
      if (found) {
        alpha = al_c;
        fbest = f;
        nbest = nc;
        rim_best = rim;
      }
    }
    if (fbest == 0) break;

    const T tol_off = (T) 16 * eps * fr_of(g, fbest)[LPT_FR_SCALE];
    if (n_hits == LPT_WALL_MAX_BOUNCES) {
      q1 = q0 + alpha * dx - tol_off * nbest;
      break;
    }
    lpt_v3<T> r = ((T) 1 - alpha) * dx;
    q0 = q0 + alpha * dx - tol_off * nbest;
    const T rn = dot3(r, nbest);
    if (rn > (T) 0) r = r - ((T) 1 + e_n) * rn * nbest;
    q1 = q0 + r;
    normals[n_hits] = nbest;
    n_hits++;
  }
  p1 = q1;
  return n_hits;
}

/* v <- v - (1 + e_n)(v . n) n */
template<typename T>
LPT_DEV void lpt_reflect(T &vx, T &vy, T &vz, lpt_v3<T> n, T e_n) {
  const T vn = ((T) 1 + e_n) * (vx * n.x + vy * n.y + vz * n.z);
  vx -= vn * n.x;
  vy -= vn * n.y;
  vz -= vn * n.z;
}

/* Body of the per-particle kernel, shared by CUDA, HIP and host tests;
   returns the number of wall contacts of the particle */
template<typename T>
LPT_DEV int lpt_wall_collide_particle(
    const lpt_wall_geom<T> &g, int p, const int *el_list, const T *rst,
    const T *x_old, const T *y_old, const T *z_old, T *x, T *y, T *z,
    const T *d, T *u, T *v, T *w, T *u_lag, T *v_lag, T *w_lag,
    T *u_laglag, T *v_laglag, T *w_laglag, T *acc_xlag, T *acc_ylag,
    T *acc_zlag, T *acc_xlaglag, T *acc_ylaglag, T *acc_zlaglag,
    T *u_old, T *v_old, T *w_old, T *acc_x, T *acc_y, T *acc_z,
    int lag_len, T e_n, lpt_wall_cnt &cnt, bool count_reach = true,
    int hint = 0) {
  if (el_list[p] < 0) return 0;
  lpt_v3<T> p1 = mk3(x[p], y[p], z[p]);
  lpt_v3<T> normals[LPT_WALL_MAX_BOUNCES];
  const int n_hits = lpt_collide(g, el_list[p] + 1,
                                 mk3(x_old[p], y_old[p], z_old[p]), p1,
                                 (T) 0.5 * d[p], e_n, normals,
                                 rst != 0 ? rst + 3 * (size_t) p : (const T *) 0,
                                 cnt, count_reach, hint);
  /* Warp-cooperative: every lane has read the particle and computed the
     same result; lane 0 writes it */
#if defined(__CUDA_ARCH__)
  if (g.warp) __syncwarp();
#endif
  if (g.lane != 0) return n_hits;
  x[p] = p1.x;
  y[p] = p1.y;
  z[p] = p1.z;
  for (int k = 0; k < n_hits; k++) {
    const lpt_v3<T> nn = normals[k];
    lpt_reflect(u[p], v[p], w[p], nn, e_n);
    lpt_reflect(u_old[p], v_old[p], w_old[p], nn, e_n);
    lpt_reflect(acc_x[p], acc_y[p], acc_z[p], nn, e_n);
    if (lag_len >= 1) {
      lpt_reflect(u_lag[p], v_lag[p], w_lag[p], nn, e_n);
      lpt_reflect(acc_xlag[p], acc_ylag[p], acc_zlag[p], nn, e_n);
    }
    if (lag_len >= 2) {
      lpt_reflect(u_laglag[p], v_laglag[p], w_laglag[p], nn, e_n);
      lpt_reflect(acc_xlaglag[p], acc_ylaglag[p], acc_zlaglag[p], nn, e_n);
    }
  }
  return n_hits;
}

/*
 * Lazy broad-phase form of lpt_obb_miss: true if the path xc -> xc + dx
 * certainly misses the oriented bounding box of the facet record rec
 * grown by a + tol. On each box axis, the projections of the two path
 * endpoints span an interval; a segment that meets the box overlaps the
 * box interval on every axis, so a disjoint interval proves a miss (the
 * separating axis test over the three box face normals). Axes in order of
 * expected rejection: the cone axis (distance from the wall), then t1,
 * then t2 = axis x t1, each loaded or built only when the previous axis
 * did not reject. No divisions, square roots or clipping. Misses only a
 * subset of what lpt_obb_miss misses (more false positives, no false
 * negatives); tol must cover the round-off of the projections, ~8 eps L.
 */
template<typename T>
LPT_DEV bool lpt_obb_reject_fast(const T *rec, lpt_v3<T> xc, lpt_v3<T> dx,
                                 T a, T tol) {
  const T w = a + tol;
  const lpt_v3<T> ax = mk3(rec[LPT_FR_AXIS], rec[LPT_FR_AXIS + 1],
                           rec[LPT_FR_AXIS + 2]);
  T u0 = dot3(xc, ax);
  T u1 = u0 + dot3(dx, ax);
  if (lpt_max(u0, u1) < rec[LPT_FR_SLAB] - w ||
      lpt_min(u0, u1) > rec[LPT_FR_SLAB + 1] + w)
    return true;
  const lpt_v3<T> t1 = mk3(rec[LPT_FR_T1], rec[LPT_FR_T1 + 1],
                           rec[LPT_FR_T1 + 2]);
  u0 = dot3(xc, t1);
  u1 = u0 + dot3(dx, t1);
  if (lpt_max(u0, u1) < rec[LPT_FR_LAT] - w ||
      lpt_min(u0, u1) > rec[LPT_FR_LAT + 1] + w)
    return true;
  const lpt_v3<T> t2 = cross3(ax, t1);
  u0 = dot3(xc, t2);
  u1 = u0 + dot3(dx, t2);
  return lpt_max(u0, u1) < rec[LPT_FR_LAT + 2] - w ||
    lpt_min(u0, u1) > rec[LPT_FR_LAT + 3] + w;
}

/*
 * Whether the patch bounds prove that the path x0 -> x0 + dx (facet-local,
 * x0 = p0 - origin) of a particle of radius a stays farther than a from
 * facet f. Same quadtree and same bound records as the narrow-phase
 * descent (lpt_facet_intersect): the root (depth 0) is the whole facet with
 * the bounding sphere, cone axis and slab of its record fr, each deeper
 * patch the cached subpatch record pc_of(g, f, dep, cd). A patch is
 * excluded when
 *
 *   - the swept particle lies entirely on the fluid side of its lower slab
 *     bound (contact plane): max(h(x0), h(x0 + dx)) + a + tol < slab[0],
 *     h(x) = (x - c) . axis with the outward cone axis, exact over the
 *     segment since h is linear, or
 *   - the segment stays farther than r + a + tol from its bounding-sphere
 *     centre (distance to the closest point of the segment).
 *
 * These are the two tests that open every patch of the narrow-phase
 * descent, with the inequalities tightened by tol, so a patch excluded
 * here is excluded there too. The facet is rejected only when every patch
 * at the cache depth g.pc_depth (wall_patch_cache_depth of the case file)
 * descends from excluded ones; the first leaf that survives ends
 * the search. Iterative depth-first traversal, no patch bounds are
 * computed. tol covers the round-off of the projections and of the
 * closest-point parameter, as in lpt_broad_phase.
 */
template<typename T, int NCOLLECT>
LPT_DEV bool lpt_subpatch_reject(const lpt_wall_geom<T> &g, int f,
                                 const T *rec, lpt_v3<T> x0, lpt_v3<T> dx,
                                 T a, T dl1, int &leaf, int *leaves) {
  leaf = -1;
  int nkeep = 0;
  const int dmax = g.pc_depth < LPT_PATCH_MAX_DEPTH ? g.pc_depth
    : LPT_PATCH_MAX_DEPTH;
  if (dmax < 1) return false;
  const T eps = lpt_eps<T>();
  const T dd = dot3(dx, dx);
  /* Pending patches, (depth << 16) | code: at most three siblings per
     level plus the four children of the last one */
  int stack[3 * LPT_PATCH_MAX_DEPTH + 1];
  int top = 0;
  stack[0] = 0;
  while (top >= 0) {
    const int dep = stack[top] >> 16;
    const int cd = stack[top] & 0xffff;
    top--;
    lpt_v3<T> c, ax;
    T r, slab0;
    if (dep == 0) {
      c = mk3(rec[LPT_FR_CENTER], rec[LPT_FR_CENTER + 1],
              rec[LPT_FR_CENTER + 2]);
      r = rec[LPT_FR_RADIUS];
      ax = mk3(rec[LPT_FR_AXIS], rec[LPT_FR_AXIS + 1], rec[LPT_FR_AXIS + 2]);
      slab0 = rec[LPT_FR_SLAB];
    } else {
      const T *pb = pc_of(g, f, dep, cd);
      c = mk3(pb[0], pb[1], pb[2]);
      r = pb[3];
      ax = mk3(pb[4], pb[5], pb[6]);
      slab0 = pb[8];
    }
    const lpt_v3<T> xc = x0 - c;
    const T tol = (T) 64 * eps *
      (fabs(xc.x) + fabs(xc.y) + fabs(xc.z) + dl1 + (T) 2 * r + fabs(a));
    /* Contact plane */
    const T h0 = dot3(xc, ax);
    const T h1 = h0 + dot3(dx, ax);
    if (lpt_max(h0, h1) + a + tol < slab0) continue;
    /* Bounding sphere */
    const T t = dd > (T) 0 ?
      lpt_clamp(-dot3(xc, dx) / dd, (T) 0, (T) 1) : (T) 0;
    const lpt_v3<T> q = xc + t * dx;
    const T rr = r + a + tol;
    if (dot3(q, q) > rr * rr) continue;
    /* Survives: a leaf keeps the facet, otherwise visit the children */
    if (dep >= dmax) {
      if (NCOLLECT == 0) {
        leaf = cd;
        return false;
      }
      /* Collect: leaf is the number of surviving leaves, -1 beyond
         NCOLLECT (the facet is kept) */
      if (nkeep == NCOLLECT) {
        leaf = -1;
        return false;
      }
      leaves[nkeep++] = cd;
      leaf = nkeep;
      continue;
    }
    for (int k = 3; k >= 0; k--)
      stack[++top] = ((dep + 1) << 16) | (4 * cd + k);
  }
  return NCOLLECT == 0 || nkeep == 0;
}

/*
 * Broad phase of lpt_wall_collide_particle (CUDA, HIP). Returns false only
 * when lpt_collide would leave the particle untouched: no owner element,
 * no candidate facet, no motion, or a first-bounce path that, for every
 * candidate facet, misses its oriented bounding box (grown by a) or, when
 * the subpatch bounds are cached (g.pc, CUDA), the exact box clipping of
 * the narrow phase (lpt_obb_miss) or every patch of the narrow-phase
 * quadtree at the visited depth, from the whole facet down
 * (lpt_subpatch_reject). The box test is the first test
 * of lpt_facet_intersect and rejects a facet before any other work (rim
 * tests included); without a first hit there is no further bounce, so
 * nothing else is skipped.
 *
 * The box test is the lazy endpoint-interval form (lpt_obb_reject_fast),
 * which rejects a subset of what the exact clipping of the narrow phase
 * (lpt_obb_miss) rejects. It is widened beyond its round-off, so a
 * particle that the full search could hit is never rejected, whatever the
 * rounding of either kernel: the box coordinates are computed to ~eps L
 * (L bounds |x0 - c|, |dx|, the box extents and a), so the box is grown
 * by a further 64 eps L.
 *
 * The subpatch test relies on the cached bounds enclosing their subpatch,
 * edges and corners included (they are sampled with a margin, see
 * patch_bounds in lpt_wall_geometry.f90): a facet whose subpatches are all
 * farther than a from the path admits no surface, edge or corner contact.
 * This is the assumption the narrow-phase descent already makes when it
 * discards a patch with the same tests.
 *
 * Also flags the reach diagnostic exactly as lpt_collide does, which the
 * narrow phase then skips (count_reach = false), and obb, whether the path
 * met at least one facet box (diagnostic), and hint, the first leaf patch
 * that could not be excluded as (facet << 8) | code (0 without the cache
 * or with LPT_WALL_BROAD_HINT 0), the Newton guess of the narrow phase.
 * Of g, only fr, el_ptr, el_facets, el_radius, nelv, pc and pc_depth are
 * read.
 */
template<typename T>
LPT_DEV bool lpt_broad_phase(const lpt_wall_geom<T> &g, int el0,
                             lpt_v3<T> p0, lpt_v3<T> p1, T a,
                             bool &reach, bool &obb, int &hint) {
  reach = false;
  obb = false;
  hint = 0;
  const int el = el0 + 1;
  if (el0 < 0 || el > g.nelv) return false;
  const int k0 = g.el_ptr[el - 1];
  const int k1 = g.el_ptr[el];
  if (k0 >= k1) return false;
  const lpt_v3<T> dx = p1 - p0;
  const T dxl = nrm3(dx);
  if (dxl + a > g.el_radius[el - 1]) reach = true;
  if (!(dxl > (T) 0)) return false;

  const T eps = lpt_eps<T>();
  const T dl1 = fabs(dx.x) + fabs(dx.y) + fabs(dx.z);
  for (int k = k0; k < k1; k++) {
    const int f = g.el_facets[k - 1];
    const T *rec = fr_of(g, f);
    /* x0 - c, with x0 = p0 - origin as in lpt_facet_intersect */
    const lpt_v3<T> x0 =
      p0 - mk3(rec[LPT_FR_ORIGIN], rec[LPT_FR_ORIGIN + 1],
               rec[LPT_FR_ORIGIN + 2]);
    const lpt_v3<T> xc = x0 -
      mk3(rec[LPT_FR_CENTER], rec[LPT_FR_CENTER + 1],
          rec[LPT_FR_CENTER + 2]);
    /* The box lies within the bounding sphere grown by the margins, so
       its extents are bounded by twice the radius */
    const T L = fabs(xc.x) + fabs(xc.y) + fabs(xc.z) + dl1 +
      (T) 2 * rec[LPT_FR_RADIUS] + fabs(a);
    if (lpt_obb_reject_fast(rec, xc, dx, a, (T) 64 * eps * L)) continue;
    if (g.pc) {
      /* With the cache: the narrow phase's own box test (exact clipping),
         then its patch descent on the same bounds */
      if (lpt_obb_miss(rec, xc, dx, a, (T) 64 * eps * L)) continue;
      obb = true;
      int leaf;
      if (lpt_subpatch_reject(g, f, rec, x0, dx, a, dl1, leaf)) continue;
      if (LPT_WALL_BROAD_HINT && leaf >= 0) hint = (f << 8) | leaf;
    }
    obb = true;
    return true;
  }
  return false;
}

/* Broad phase without the box diagnostic (HIP) */
template<typename T>
LPT_DEV bool lpt_broad_phase(const lpt_wall_geom<T> &g, int el0,
                             lpt_v3<T> p0, lpt_v3<T> p1, T a,
                             bool &reach) {
  bool obb;
  int hint;
  return lpt_broad_phase(g, el0, p0, p1, a, reach, obb, hint);
}

#endif /* __LPT_WALL_INTERSECT_H__ */
