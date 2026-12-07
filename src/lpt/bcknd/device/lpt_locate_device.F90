! Copyright (c) 2026, The Neko Authors
! All rights reserved.
!
! Redistribution and use in source and binary forms, with or without
! modification, are permitted provided that the following conditions
! are met:
!
!   * Redistributions of source code must retain the above copyright
!     notice, this list of conditions and the following disclaimer.
!
!   * Redistributions in binary form must reproduce the above
!     copyright notice, this list of conditions and the following
!     disclaimer in the documentation and/or other materials provided
!     with the distribution.
!
!   * Neither the name of the authors nor the names of its
!     contributors may be used to endorse or promote products derived
!     from this software without specific prior written permission.
!
! THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
! "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
! LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
! FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
! COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
! INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
! BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
! LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
! CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
! LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
! ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
! POSSIBILITY OF SUCH DAMAGE.
!
!> Device primitives of the LPT point-location pipeline: cache
!! preparation, Newton-result validation, stable compaction and merging.
!! Native on CUDA; on other backends LPT_LOCATE_DEVICE_NATIVE is false and
!! LPT keeps its host-orchestrated location path.
module lpt_locate_device
  use num_types, only : rp, dp, xp, c_xp
  use utils, only : neko_error
  use device, only : glb_cmd_queue
  use, intrinsic :: iso_c_binding, only : c_ptr, c_int, c_double, c_size_t
  implicit none
  private

#ifdef HAVE_CUDA
  logical, public, parameter :: LPT_LOCATE_DEVICE_NATIVE = .true.

  interface
     subroutine cuda_lpt_locate_prepare(el, rst, attempt, nelv, lim, &
          use_cache, n, counts, strm) bind(c, name = 'cuda_lpt_locate_prepare')
       use, intrinsic :: iso_c_binding
       type(c_ptr), value :: el, rst, attempt, counts, strm
       integer(c_int), value :: nelv, use_cache, n
       real(c_double), value :: lim
     end subroutine cuda_lpt_locate_prepare

     subroutine cuda_lpt_locate_validate(rst, resx, resy, resz, x, y, z, &
          attempt, failed, lim, tol, margin, n, counts, strm) &
          bind(c, name = 'cuda_lpt_locate_validate')
       use, intrinsic :: iso_c_binding
       type(c_ptr), value :: rst, resx, resy, resz, x, y, z, attempt, failed
       type(c_ptr), value :: counts, strm
       real(c_double), value :: lim, tol, margin
       integer(c_int), value :: n
     end subroutine cuda_lpt_locate_validate

     integer(c_size_t) function cuda_lpt_locate_select_bytes(n) &
          bind(c, name = 'cuda_lpt_locate_select_bytes')
       use, intrinsic :: iso_c_binding
       integer(c_int), value :: n
     end function cuda_lpt_locate_select_bytes

     subroutine cuda_lpt_locate_select(temp, bytes, failed, idx, n, counts, &
          strm) bind(c, name = 'cuda_lpt_locate_select')
       use, intrinsic :: iso_c_binding
       type(c_ptr), value :: temp, failed, idx, counts, strm
       integer(c_size_t), value :: bytes
       integer(c_int), value :: n
     end subroutine cuda_lpt_locate_select

     subroutine cuda_lpt_locate_scatter(idx, el_sub, rst_sub, m, el, rst, &
          strm) bind(c, name = 'cuda_lpt_locate_scatter')
       use, intrinsic :: iso_c_binding
       type(c_ptr), value :: idx, el_sub, rst_sub, el, rst, strm
       integer(c_int), value :: m
     end subroutine cuda_lpt_locate_scatter

     integer(c_size_t) function cuda_lpt_fb_scan_bytes(m) &
          bind(c, name = 'cuda_lpt_fb_scan_bytes')
       use, intrinsic :: iso_c_binding
       integer(c_int), value :: m
     end function cuda_lpt_fb_scan_bytes

     subroutine cuda_lpt_fb_count(idx, x, y, z, el_map_offset, min_x, &
          min_y, min_z, x_res, y_res, z_res, n_boxes, m, box, off, temp, &
          bytes, ctr, strm) bind(c, name = 'cuda_lpt_fb_count')
       use, intrinsic :: iso_c_binding
       import :: c_xp
       type(c_ptr), value :: idx, x, y, z, el_map_offset, box, off, temp
       type(c_ptr), value :: ctr, strm
       real(c_xp), intent(in) :: min_x, min_y, min_z, x_res, y_res, z_res
       integer(c_int), value :: n_boxes, m
       integer(c_size_t), value :: bytes
     end subroutine cuda_lpt_fb_count

     subroutine cuda_lpt_fb_fill(idx, x, y, z, box, off, el_map_offset, &
          el_map_data, m, cand, cx, cy, cz, crst, strm) &
          bind(c, name = 'cuda_lpt_fb_fill')
       use, intrinsic :: iso_c_binding
       type(c_ptr), value :: idx, x, y, z, box, off, el_map_offset
       type(c_ptr), value :: el_map_data, cand, cx, cy, cz, crst, strm
       integer(c_int), value :: m
     end subroutine cuda_lpt_fb_fill

     subroutine cuda_lpt_fb_select(idx, x, y, z, off, cand, crst, cresx, &
          cresy, cresz, padding, tol, m, el, rst, unres, nunres, strm) &
          bind(c, name = 'cuda_lpt_fb_select')
       use, intrinsic :: iso_c_binding
       type(c_ptr), value :: idx, x, y, z, off, cand, crst, cresx, cresy
       type(c_ptr), value :: cresz, el, rst, unres, nunres, strm
       real(c_double), value :: padding, tol
       integer(c_int), value :: m
     end subroutine cuda_lpt_fb_select
  end interface
#else
  logical, public, parameter :: LPT_LOCATE_DEVICE_NATIVE = .false.
#endif

  public :: lpt_locate_prepare, lpt_locate_validate, &
       lpt_locate_select_bytes, lpt_locate_select, lpt_locate_scatter, &
       lpt_fb_scan_bytes, lpt_fb_count, lpt_fb_fill, lpt_fb_select

contains

  !> Prepare the in-place Newton input (el, rst) from the cache; see the
  !! kernel documentation. counts must be zeroed by the caller.
  subroutine lpt_locate_prepare(el_d, rst_d, attempt_d, nelv, lim, &
       use_cache, n, counts_d)
    type(c_ptr), intent(in) :: el_d, rst_d, attempt_d, counts_d
    integer, intent(in) :: nelv, n
    real(kind=dp), intent(in) :: lim
    logical, intent(in) :: use_cache
#ifdef HAVE_CUDA
    integer(c_int) :: uc
    uc = 0
    if (use_cache) uc = 1
    call cuda_lpt_locate_prepare(el_d, rst_d, attempt_d, nelv, lim, uc, n, &
         counts_d, glb_cmd_queue)
#else
    call neko_error('lpt_locate_prepare: no native device implementation')
#endif
  end subroutine lpt_locate_prepare

  !> Validate the Newton results on the device (conservative, see kernel).
  subroutine lpt_locate_validate(rst_d, resx_d, resy_d, resz_d, x_d, y_d, &
       z_d, attempt_d, failed_d, lim, tol, margin, n, counts_d)
    type(c_ptr), intent(in) :: rst_d, resx_d, resy_d, resz_d, x_d, y_d, z_d
    type(c_ptr), intent(in) :: attempt_d, failed_d, counts_d
    real(kind=dp), intent(in) :: lim, tol, margin
    integer, intent(in) :: n
#ifdef HAVE_CUDA
    call cuda_lpt_locate_validate(rst_d, resx_d, resy_d, resz_d, x_d, y_d, &
         z_d, attempt_d, failed_d, lim, tol, margin, n, counts_d, &
         glb_cmd_queue)
#else
    call neko_error('lpt_locate_validate: no native device implementation')
#endif
  end subroutine lpt_locate_validate

  !> Bytes of temporary device storage needed by lpt_locate_select.
  function lpt_locate_select_bytes(n) result(bytes)
    integer, intent(in) :: n
    integer(c_size_t) :: bytes
#ifdef HAVE_CUDA
    bytes = cuda_lpt_locate_select_bytes(n)
#else
    bytes = 0
    call neko_error('lpt_locate_select_bytes: no native device implementation')
#endif
  end function lpt_locate_select_bytes

  !> Stable compaction of the flagged points: idx(1:count) (stored from the
  !! second element on, masked-copy convention) and the count in counts(4).
  subroutine lpt_locate_select(temp_d, bytes, failed_d, idx_d, n, counts_d)
    type(c_ptr), intent(in) :: temp_d, failed_d, idx_d, counts_d
    integer(c_size_t), intent(in) :: bytes
    integer, intent(in) :: n
#ifdef HAVE_CUDA
    call cuda_lpt_locate_select(temp_d, bytes, failed_d, idx_d, n, counts_d, &
         glb_cmd_queue)
#else
    call neko_error('lpt_locate_select: no native device implementation')
#endif
  end subroutine lpt_locate_select

  !> Merge accepted element-search results into the final location arrays.
  subroutine lpt_locate_scatter(idx_d, el_sub_d, rst_sub_d, m, el_d, rst_d)
    type(c_ptr), intent(in) :: idx_d, el_sub_d, rst_sub_d, el_d, rst_d
    integer, intent(in) :: m
#ifdef HAVE_CUDA
    call cuda_lpt_locate_scatter(idx_d, el_sub_d, rst_sub_d, m, el_d, rst_d, &
         glb_cmd_queue)
#else
    call neko_error('lpt_locate_scatter: no native device implementation')
#endif
  end subroutine lpt_locate_scatter

  !> Bytes of temporary device storage of the candidate-count scan.
  function lpt_fb_scan_bytes(m) result(bytes)
    integer, intent(in) :: m
    integer(c_size_t) :: bytes
#ifdef HAVE_CUDA
    bytes = cuda_lpt_fb_scan_bytes(m)
#else
    bytes = 0
    call neko_error('lpt_fb_scan_bytes: no native device implementation')
#endif
  end function lpt_fb_scan_bytes

  !> Device element search, step 1: Cartesian box and candidate offsets
  !! off(0:m) of the failed points idx(1:m); ctr(1) receives the total
  !! number of candidates and ctr(2) is cleared.
  subroutine lpt_fb_count(idx_d, x_d, y_d, z_d, el_map_offset_d, min_x, &
       min_y, min_z, x_res, y_res, z_res, n_boxes, m, box_d, off_d, &
       temp_d, bytes, ctr_d)
    type(c_ptr), intent(in) :: idx_d, x_d, y_d, z_d, el_map_offset_d
    type(c_ptr), intent(in) :: box_d, off_d, temp_d, ctr_d
    real(kind=xp), intent(in) :: min_x, min_y, min_z, x_res, y_res, z_res
    integer, intent(in) :: n_boxes, m
    integer(c_size_t), intent(in) :: bytes
#ifdef HAVE_CUDA
    call cuda_lpt_fb_count(idx_d, x_d, y_d, z_d, el_map_offset_d, min_x, &
         min_y, min_z, x_res, y_res, z_res, n_boxes, m, box_d, off_d, &
         temp_d, bytes, ctr_d, glb_cmd_queue)
#else
    call neko_error('lpt_fb_count: no native device implementation')
#endif
  end subroutine lpt_fb_count

  !> Device element search, step 2: candidates, their point coordinates and
  !! the initial guess (element centre).
  subroutine lpt_fb_fill(idx_d, x_d, y_d, z_d, box_d, off_d, &
       el_map_offset_d, el_map_data_d, m, cand_d, cx_d, cy_d, cz_d, crst_d)
    type(c_ptr), intent(in) :: idx_d, x_d, y_d, z_d, box_d, off_d
    type(c_ptr), intent(in) :: el_map_offset_d, el_map_data_d
    type(c_ptr), intent(in) :: cand_d, cx_d, cy_d, cz_d, crst_d
    integer, intent(in) :: m
#ifdef HAVE_CUDA
    call cuda_lpt_fb_fill(idx_d, x_d, y_d, z_d, box_d, off_d, &
         el_map_offset_d, el_map_data_d, m, cand_d, cx_d, cy_d, cz_d, &
         crst_d, glb_cmd_queue)
#else
    call neko_error('lpt_fb_fill: no native device implementation')
#endif
  end subroutine lpt_fb_fill

  !> Device element search, step 4 (after the Newton iteration): best
  !! candidate, acceptance and merge into el / rst; the rejected particles
  !! are listed in unres (1-based) and counted in nunres (zero on entry).
  subroutine lpt_fb_select(idx_d, x_d, y_d, z_d, off_d, cand_d, crst_d, &
       cresx_d, cresy_d, cresz_d, padding, tol, m, el_d, rst_d, unres_d, &
       nunres_d)
    type(c_ptr), intent(in) :: idx_d, x_d, y_d, z_d, off_d, cand_d, crst_d
    type(c_ptr), intent(in) :: cresx_d, cresy_d, cresz_d, el_d, rst_d
    type(c_ptr), intent(in) :: unres_d, nunres_d
    real(kind=dp), intent(in) :: padding, tol
    integer, intent(in) :: m
#ifdef HAVE_CUDA
    call cuda_lpt_fb_select(idx_d, x_d, y_d, z_d, off_d, cand_d, crst_d, &
         cresx_d, cresy_d, cresz_d, padding, tol, m, el_d, rst_d, unres_d, &
         nunres_d, glb_cmd_queue)
#else
    call neko_error('lpt_fb_select: no native device implementation')
#endif
  end subroutine lpt_fb_select

end module lpt_locate_device
