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

}
