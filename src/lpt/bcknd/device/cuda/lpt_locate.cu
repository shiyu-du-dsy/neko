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
 * Device kernels of the LPT point-location pipeline (previous-element
 * search): cache preparation, validation of the Newton results,
 * stable compaction of the particles that need the element search, and
 * merging of the fallback results. The Newton iteration itself is the
 * existing find_rst_legendre kernel.
 */

#include <cub/cub.cuh>
#include <device/device_config.h>
#include <device/cuda/check.h>

/* counts[0]: particles with a usable cached element (attempted)
   counts[1]: of those, with a usable cached rst (warm start)
   counts[2]: located in the previous element
   counts[3]: particles that need the element search (compaction count)
   counts[4]: located in the previous element from a warm start
   attempt[i]: 0 not attempted, 1 cold start, 2 warm start */

/**
 * Prepare the in-place Newton input from the cache. Particles without a
 * valid cached local element are not attempted (dummy element 0, rst 0).
 * A cached rst outside the padded reference box, or non-finite, is replaced
 * by the element centre (cold start).
 */
__global__ void lpt_locate_prepare_kernel(int * __restrict__ el,
                                          real * __restrict__ rst,
                                          int * __restrict__ attempt,
                                          const int nelv,
                                          const double lim,
                                          const int use_cache,
                                          const int n,
                                          int * __restrict__ counts) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int e = el[i];
  const int ok = use_cache && (e >= 0) && (e < nelv);
  attempt[i] = ok;  /* 1 (cold) unless upgraded to 2 (warm) below */
  if (!ok) {
    el[i] = 0;
    rst[3*i] = 0.0; rst[3*i+1] = 0.0; rst[3*i+2] = 0.0;
    return;
  }
  atomicAdd(&counts[0], 1);
  const double r = (double) rst[3*i];
  const double s = (double) rst[3*i+1];
  const double t = (double) rst[3*i+2];
  /* NaN fails every comparison and therefore starts cold */
  if (fabs(r) <= lim && fabs(s) <= lim && fabs(t) <= lim) {
    attempt[i] = 2;
    atomicAdd(&counts[1], 1);
  } else {
    rst[3*i] = 0.0; rst[3*i+1] = 0.0; rst[3*i+2] = 0.0;
  }
}

/**
 * Validate the Newton results: located if attempted, |r|,|s|,|t| <= lim
 * and |res| <= tol * max(1, |x|), evaluated in double precision. The
 * residual test is conservative: results within a relative band `margin`
 * of the threshold are not accepted here (they go to the element search,
 * which validates on the host), so no point is accepted that the host
 * criterion would reject. Non-finite values are never accepted.
 * failed = 1 - located is the selection flag of the compaction.
 */
__global__ void lpt_locate_validate_kernel(const real * __restrict__ rst,
                                           const real * __restrict__ resx,
                                           const real * __restrict__ resy,
                                           const real * __restrict__ resz,
                                           const real * __restrict__ x,
                                           const real * __restrict__ y,
                                           const real * __restrict__ z,
                                           const int * __restrict__ attempt,
                                           int * __restrict__ failed,
                                           const double lim,
                                           const double tol,
                                           const double margin,
                                           const int n,
                                           int * __restrict__ counts) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int located = 0;
  if (attempt[i]) {
    const double r = (double) rst[3*i];
    const double s = (double) rst[3*i+1];
    const double t = (double) rst[3*i+2];
    const double rx = (double) resx[i];
    const double ry = (double) resy[i];
    const double rz = (double) resz[i];
    const double px = (double) x[i];
    const double py = (double) y[i];
    const double pz = (double) z[i];
    const double res2 = rx*rx + ry*ry + rz*rz;
    const double thr = tol * fmax(1.0, sqrt(px*px + py*py + pz*pz));
    const double thr_lo = thr * (1.0 - margin);
    if (fabs(r) <= lim && fabs(s) <= lim && fabs(t) <= lim &&
        res2 <= thr_lo * thr_lo) {
      located = 1;
    }
  }
  failed[i] = !located;
  if (located) {
    atomicAdd(&counts[2], 1);
    if (attempt[i] == 2) atomicAdd(&counts[4], 1);
  }
}

/**
 * Merge accepted element-search results: el[idx[k]-1] = el_sub[k],
 * rst(:, idx[k]-1) = rst_sub(:, k).
 */
__global__ void lpt_locate_scatter_kernel(const int * __restrict__ idx,
                                          const int * __restrict__ el_sub,
                                          const real * __restrict__ rst_sub,
                                          const int m,
                                          int * __restrict__ el,
                                          real * __restrict__ rst) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= m) return;
  const int i = idx[k] - 1;
  el[i] = el_sub[k];
  rst[3*i] = rst_sub[3*k];
  rst[3*i+1] = rst_sub[3*k+1];
  rst[3*i+2] = rst_sub[3*k+2];
}

/*
 * Device-resident element search of the particles that failed the
 * previous-element location (the subset idx[1..m], 1-based), the same
 * search as global_interpolation_t%find_local_points with the Cartesian
 * element finder: every element of the point's Cartesian box is a
 * candidate (same candidates, same order), Newton from the element centre
 * in each candidate, best candidate by rst_cmp, then the acceptance of
 * locate_device (valid and |res| <= tol max(1, |x|)).
 */

/* Cartesian box of a point, as cartesian_el_finder_count_kernel */
__device__ __forceinline__ int lpt_fb_box(real px, real py, real pz,
                                          real_xp min_x, real_xp min_y,
                                          real_xp min_z, real_xp x_res,
                                          real_xp y_res, real_xp z_res,
                                          int n_boxes) {
  int x_id = int((real_xp(px) - min_x) / x_res);
  int y_id = int((real_xp(py) - min_y) / y_res);
  int z_id = int((real_xp(pz) - min_z) / z_res);
  if (x_id == -1) x_id = 0;
  if (x_id == n_boxes) x_id = n_boxes - 1;
  if (y_id == -1) y_id = 0;
  if (y_id == n_boxes) y_id = n_boxes - 1;
  if (z_id == -1) z_id = 0;
  if (z_id == n_boxes) z_id = n_boxes - 1;
  if (x_id < 0 || x_id >= n_boxes || y_id < 0 || y_id >= n_boxes ||
      z_id < 0 || z_id >= n_boxes)
    return -1;
  return x_id + n_boxes * (y_id + n_boxes * z_id);
}

/* Box and candidate count of each failed point; cnt is written to
   off[k + 1], off[0] = 0, for an inclusive scan in place */
__global__ void lpt_fb_count_kernel(const int * __restrict__ idx,
                                    const real * __restrict__ x,
                                    const real * __restrict__ y,
                                    const real * __restrict__ z,
                                    const int * __restrict__ el_map_offset,
                                    real_xp min_x, real_xp min_y,
                                    real_xp min_z, real_xp x_res,
                                    real_xp y_res, real_xp z_res,
                                    int n_boxes, int m,
                                    int * __restrict__ box,
                                    int * __restrict__ off) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k == 0) off[0] = 0;
  if (k >= m) return;
  const int i = idx[k + 1] - 1;
  const int b = lpt_fb_box(x[i], y[i], z[i], min_x, min_y, min_z,
                           x_res, y_res, z_res, n_boxes);
  box[k] = b;
  off[k + 1] = b < 0 ? 0 : el_map_offset[b + 1] - el_map_offset[b];
}

/* Candidate elements (0-based), the point coordinates per candidate and
   the initial guess (element centre) */
__global__ void lpt_fb_fill_kernel(const int * __restrict__ idx,
                                   const real * __restrict__ x,
                                   const real * __restrict__ y,
                                   const real * __restrict__ z,
                                   const int * __restrict__ box,
                                   const int * __restrict__ off,
                                   const int * __restrict__ el_map_offset,
                                   const int * __restrict__ el_map_data,
                                   int m,
                                   int * __restrict__ cand,
                                   real * __restrict__ cx,
                                   real * __restrict__ cy,
                                   real * __restrict__ cz,
                                   real * __restrict__ crst) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= m) return;
  const int b = box[k];
  if (b < 0) return;
  const int i = idx[k + 1] - 1;
  const real px = x[i], py = y[i], pz = z[i];
  const int s0 = el_map_offset[b];
  const int nc = el_map_offset[b + 1] - s0;
  const int o = off[k];
  for (int j = 0; j < nc; j++) {
    cand[o + j] = el_map_data[s0 + j] - 1;
    cx[o + j] = px;
    cy[o + j] = py;
    cz[o + j] = pz;
    crst[3 * (o + j)] = 0.0;
    crst[3 * (o + j) + 1] = 0.0;
    crst[3 * (o + j) + 2] = 0.0;
  }
}

__device__ __forceinline__ bool lpt_fb_inside(const real_xp r[3],
                                              real_xp lim) {
  return fabs(r[0]) <= lim && fabs(r[1]) <= lim && fabs(r[2]) <= lim;
}

/* Best candidate (rst_cmp of global_interpolation.f90), acceptance, and
   merge into el / rst; the particles that are not accepted are appended
   to unres (1-based) and counted in nunres */
__global__ void lpt_fb_select_kernel(const int * __restrict__ idx,
                                     const real * __restrict__ x,
                                     const real * __restrict__ y,
                                     const real * __restrict__ z,
                                     const int * __restrict__ off,
                                     const int * __restrict__ cand,
                                     const real * __restrict__ crst,
                                     const real * __restrict__ cresx,
                                     const real * __restrict__ cresy,
                                     const real * __restrict__ cresz,
                                     double padding, double tol, int m,
                                     int * __restrict__ el,
                                     real * __restrict__ rst,
                                     int * __restrict__ unres,
                                     int * __restrict__ nunres) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= m) return;
  const int i = idx[k + 1] - 1;
  const real_xp lim = (real_xp) 1.0 + (real_xp) padding;
  real b_rst[3] = {10.0, 10.0, 10.0};
  real b_res[3] = {10.0, 10.0, 10.0};
  int b_el = -1;
  for (int c = off[k]; c < off[k + 1]; c++) {
    const real_xp r1[3] = {b_rst[0], b_rst[1], b_rst[2]};
    const real_xp r2[3] = {crst[3 * c], crst[3 * c + 1], crst[3 * c + 2]};
    const real_xp n1 = sqrt((real_xp) b_res[0] * b_res[0] +
                            (real_xp) b_res[1] * b_res[1] +
                            (real_xp) b_res[2] * b_res[2]);
    const real_xp n2 = sqrt((real_xp) cresx[c] * cresx[c] +
                            (real_xp) cresy[c] * cresy[c] +
                            (real_xp) cresz[c] * cresz[c]);
    bool better;
    if (!lpt_fb_inside(r1, lim))
      better = lpt_fb_inside(r2, lim) ? true : n2 < n1;
    else
      better = n2 < n1 && lpt_fb_inside(r2, lim);
    if (better) {
      b_rst[0] = crst[3 * c];
      b_rst[1] = crst[3 * c + 1];
      b_rst[2] = crst[3 * c + 2];
      b_res[0] = cresx[c];
      b_res[1] = cresy[c];
      b_res[2] = cresz[c];
      b_el = cand[c];
    }
  }
  const real_xp rb[3] = {b_rst[0], b_rst[1], b_rst[2]};
  const real_xp px = x[i], py = y[i], pz = z[i];
  const real_xp thr = (real_xp) tol *
    fmax((real_xp) 1.0, sqrt(px * px + py * py + pz * pz));
  const real_xp nr = sqrt((real_xp) b_res[0] * b_res[0] +
                          (real_xp) b_res[1] * b_res[1] +
                          (real_xp) b_res[2] * b_res[2]);
  if (b_el >= 0 && lpt_fb_inside(rb, lim) && nr <= thr) {
    el[i] = b_el;
    rst[3 * i] = b_rst[0];
    rst[3 * i + 1] = b_rst[1];
    rst[3 * i + 2] = b_rst[2];
  } else {
    unres[atomicAdd(nunres, 1)] = i + 1;
  }
}

extern "C" {

  void cuda_lpt_locate_prepare(void *el, void *rst, void *attempt, int nelv,
                               double lim, int use_cache, int n, void *counts,
                               cudaStream_t strm) {
    if (n <= 0) return;
    const dim3 nthrds(256, 1, 1);
    const dim3 nblcks((n + 255) / 256, 1, 1);
    lpt_locate_prepare_kernel<<<nblcks, nthrds, 0, strm>>>
      ((int *) el, (real *) rst, (int *) attempt, nelv, lim, use_cache, n,
       (int *) counts);
    CUDA_CHECK(cudaGetLastError());
  }

  void cuda_lpt_locate_validate(void *rst, void *resx, void *resy, void *resz,
                                void *x, void *y, void *z, void *attempt,
                                void *failed, double lim, double tol,
                                double margin, int n, void *counts,
                                cudaStream_t strm) {
    if (n <= 0) return;
    const dim3 nthrds(256, 1, 1);
    const dim3 nblcks((n + 255) / 256, 1, 1);
    lpt_locate_validate_kernel<<<nblcks, nthrds, 0, strm>>>
      ((real *) rst, (real *) resx, (real *) resy, (real *) resz,
       (real *) x, (real *) y, (real *) z, (int *) attempt, (int *) failed,
       lim, tol, margin, n, (int *) counts);
    CUDA_CHECK(cudaGetLastError());
  }

  /** Temporary storage (bytes) of the stable compaction of n points. */
  size_t cuda_lpt_locate_select_bytes(int n) {
    size_t bytes = 0;
    cub::CountingInputIterator<int> first(1);
    CUDA_CHECK(cub::DeviceSelect::Flagged(NULL, bytes, first, (int *) NULL,
                                          (int *) NULL, (int *) NULL,
                                          n > 0 ? n : 1));
    return bytes;
  }

  /**
   * Stable compaction: writes the 1-based indices of the particles with
   * failed != 0, in increasing order, to idx[1..] (idx[0] is left for the
   * masked-copy convention) and their number to counts[3].
   */
  void cuda_lpt_locate_select(void *temp, size_t bytes, void *failed,
                              void *idx, int n, void *counts,
                              cudaStream_t strm) {
    if (n <= 0) return;
    cub::CountingInputIterator<int> first(1);
    CUDA_CHECK(cub::DeviceSelect::Flagged(temp, bytes, first,
                                          (int *) failed, ((int *) idx) + 1,
                                          ((int *) counts) + 3, n, strm));
  }

  void cuda_lpt_locate_scatter(void *idx, void *el_sub, void *rst_sub, int m,
                               void *el, void *rst, cudaStream_t strm) {
    if (m <= 0) return;
    const dim3 nthrds(256, 1, 1);
    const dim3 nblcks((m + 255) / 256, 1, 1);
    lpt_locate_scatter_kernel<<<nblcks, nthrds, 0, strm>>>
      ((int *) idx, (int *) el_sub, (real *) rst_sub, m, (int *) el,
       (real *) rst);
    CUDA_CHECK(cudaGetLastError());
  }


  /** Temporary storage (bytes) of the candidate-count scan of m points */
  size_t cuda_lpt_fb_scan_bytes(int m) {
    size_t bytes = 0;
    CUDA_CHECK(cub::DeviceScan::InclusiveSum(NULL, bytes, (int *) NULL,
                                             (int *) NULL, m > 0 ? m : 1));
    return bytes;
  }

  /** Boxes, candidate counts and their offsets off[0..m] of the failed
      points; ctr[0] = off[m], the total number of candidates, and
      ctr[1] = 0 (unresolved count of lpt_fb_select) */
  void cuda_lpt_fb_count(void *idx, void *x, void *y, void *z,
                         void *el_map_offset, real_xp *min_x, real_xp *min_y,
                         real_xp *min_z, real_xp *x_res, real_xp *y_res,
                         real_xp *z_res, int n_boxes, int m, void *box,
                         void *off, void *temp, size_t bytes, void *ctr,
                         cudaStream_t strm) {
    if (m <= 0) return;
    const dim3 nthrds(256, 1, 1);
    const dim3 nblcks((m + 255) / 256, 1, 1);
    lpt_fb_count_kernel<<<nblcks, nthrds, 0, strm>>>
      ((int *) idx, (real *) x, (real *) y, (real *) z,
       (int *) el_map_offset, *min_x, *min_y, *min_z, *x_res, *y_res,
       *z_res, n_boxes, m, (int *) box, (int *) off);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cub::DeviceScan::InclusiveSum(temp, bytes, ((int *) off) + 1,
                                             ((int *) off) + 1, m, strm));
    CUDA_CHECK(cudaMemcpyAsync(ctr, ((int *) off) + m, sizeof(int),
                               cudaMemcpyDeviceToDevice, strm));
    CUDA_CHECK(cudaMemsetAsync(((int *) ctr) + 1, 0, sizeof(int), strm));
  }

  void cuda_lpt_fb_fill(void *idx, void *x, void *y, void *z, void *box,
                        void *off, void *el_map_offset, void *el_map_data,
                        int m, void *cand, void *cx, void *cy, void *cz,
                        void *crst, cudaStream_t strm) {
    if (m <= 0) return;
    const dim3 nthrds(256, 1, 1);
    const dim3 nblcks((m + 255) / 256, 1, 1);
    lpt_fb_fill_kernel<<<nblcks, nthrds, 0, strm>>>
      ((int *) idx, (real *) x, (real *) y, (real *) z, (int *) box,
       (int *) off, (int *) el_map_offset, (int *) el_map_data, m,
       (int *) cand, (real *) cx, (real *) cy, (real *) cz, (real *) crst);
    CUDA_CHECK(cudaGetLastError());
  }

  /** Select, accept and merge; nunres must be zero on entry */
  void cuda_lpt_fb_select(void *idx, void *x, void *y, void *z, void *off,
                          void *cand, void *crst, void *cresx, void *cresy,
                          void *cresz, double padding, double tol, int m,
                          void *el, void *rst, void *unres, void *nunres,
                          cudaStream_t strm) {
    if (m <= 0) return;
    const dim3 nthrds(256, 1, 1);
    const dim3 nblcks((m + 255) / 256, 1, 1);
    lpt_fb_select_kernel<<<nblcks, nthrds, 0, strm>>>
      ((int *) idx, (real *) x, (real *) y, (real *) z, (int *) off,
       (int *) cand, (real *) crst, (real *) cresx, (real *) cresy,
       (real *) cresz, padding, tol, m, (int *) el, (real *) rst,
       (int *) unres, (int *) nunres);
    CUDA_CHECK(cudaGetLastError());
  }

}
