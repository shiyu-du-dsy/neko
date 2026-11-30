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
  use num_types, only : rp, dp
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
  end interface
#else
  logical, public, parameter :: LPT_LOCATE_DEVICE_NATIVE = .false.
#endif

  public :: lpt_locate_prepare, lpt_locate_validate, &
       lpt_locate_select_bytes, lpt_locate_select, lpt_locate_scatter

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

end module lpt_locate_device
