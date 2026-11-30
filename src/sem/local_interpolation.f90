! Copyright (c) 2021-2023, The Neko Authors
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
!> Routines to obtain interpolated values on a set of points with known
!! rst coordinates in elements local to this process.
module local_interpolation
  use tensor, only : triple_tensor_product, tnsr3d_el_list, tnsr3d
  use tensor_device, only : tnsr3d_el_list_device
  use space, only : space_t, GL, GLL
  use num_types, only : rp, xp
  use point, only : point_t
  use math, only : abscmp, NEKO_EPS
  use fast3d, only : fd_weights_full, setup_intp
  use utils, only : neko_error
  use field, only : field_t
  use field_list, only : field_list_t
  use device, only : device_alloc, device_free, device_get_ptr, &
       device_memcpy, HOST_TO_DEVICE, DEVICE_TO_HOST
  use device_local_interpolation, only : device_compute_weights, &
       device_compute_weights_3arrays
  use math, only : matinv3, matinv39
  use device_math, only : device_rzero
  use neko_config, only : NEKO_BCKND_DEVICE
  use mpi_f08, only : MPI_Wtime
  use, intrinsic :: iso_c_binding
  implicit none
  private

  !> Interpolation on a set of points with known rst coordinates in
  !! elements local to this process.
  !! Similar to point_interpolator, but prioritizes performance
  !! Only works with arrays of coordinates
  !! Performs interpolation with the configured NEKO_BCKND
  type, public :: local_interpolator_t
     !> First space.
     type(space_t), pointer :: Xh => null()
     !> Number of points to interpolate on
     integer :: n_points
     !> Weights for local interpolation
     real(kind=rp), allocatable :: weights_r(:,:)
     real(kind=rp), allocatable :: weights_s(:,:)
     real(kind=rp), allocatable :: weights_t(:,:)
     type(c_ptr) :: weights_r_d = c_null_ptr
     type(c_ptr) :: weights_s_d = c_null_ptr
     type(c_ptr) :: weights_t_d = c_null_ptr
     !> Persistent storage used by refresh (0 when the weights were set up
     !! by init): number of points the weight buffers can hold, and the
     !! lx they were allocated for.
     integer :: capacity = 0
     integer :: capacity_lx = 0
     !> Persistent device workspace for the interleaved rst coordinates
     !! (refresh only) and its capacity in points.
     type(c_ptr) :: rst_ws_d = c_null_ptr
     integer :: rst_ws_capacity = 0
     !> Diagnostics of refresh: number of (re)allocations of the weight
     !! buffers and of the rst workspace, and rank-local times (s) of the
     !! last refresh (allocation, rst transfer, weight computation; device
     !! operations are asynchronous, so these are launch times).
     integer :: n_weight_allocs = 0
     integer :: n_rst_allocs = 0
     real(kind=xp) :: t_alloc = 0.0_xp
     real(kind=xp) :: t_h2d = 0.0_xp
     real(kind=xp) :: t_compute = 0.0_xp
   contains
     !> Constructor.
     procedure, pass(this) :: init_3arrays => local_interpolator_init_3arrays
     procedure, pass(this) :: init_1array => local_interpolator_init_1array
     procedure, pass(this) :: init_device => local_interpolator_init_device
     !> Destructor.
     procedure, pass(this) :: free => local_interpolator_free
     !> Interpolates the scalar field \f$ X \f$ on the specified coordinates
     procedure, pass(this) :: evaluate => local_interpolator_evaluate
     procedure, pass(this) :: evaluate_host => &
          local_interpolator_evaluate_host
     procedure, pass(this) :: evaluate_device => &
          local_interpolator_evaluate_device
     !> COmputes weights based on rst coordinates
     procedure, pass(this) :: compute_weights => &
          local_interpolator_compute_weights
     procedure, pass(this) :: compute_weights_device => &
          local_interpolator_compute_weights_device
     generic :: init => init_3arrays, init_1array, init_device
     !> Recompute the weights for new rst coordinates, reusing the weight
     !! buffers (capacity based) instead of reallocating them. Explicitly
     !! invoked alternative to init for repeated updates (e.g. particles).
     procedure, pass(this) :: refresh => local_interpolator_refresh
     !> As refresh, with the rst coordinates already on the device
     !! (device backends, lx <= 16): no host staging, no rst workspace.
     procedure, pass(this) :: refresh_device => &
          local_interpolator_refresh_device

  end type local_interpolator_t

contains

  !> Initialization of point interpolation.
  !! @param xh Function space.
  subroutine local_interpolator_init_3arrays(this, Xh, r, s, t, n_points)
    class(local_interpolator_t), intent(inout), target :: this
    type(space_t), intent(in), target :: Xh
    integer, intent(in) :: n_points
    real(kind=rp) :: r(n_points), s(n_points), t(n_points)
    call local_interpolator_allocate_weights(this, Xh, n_points)
    call this%compute_weights(r, s, t)

  end subroutine local_interpolator_init_3arrays

  !> Initialization of point interpolation.
  !! @param xh Function space.
  subroutine local_interpolator_init_1array(this, Xh, rst, n_points)
    class(local_interpolator_t), intent(inout), target :: this
    type(space_t), intent(in), target :: Xh
    integer, intent(in) :: n_points
    real(kind=rp), intent(in), target :: rst(3, n_points)
    real(kind=rp), allocatable :: r(:), s(:), t(:)
    type(c_ptr) :: rst_d, rst_h
    integer :: i

    if (NEKO_BCKND_DEVICE .eq. 1 .and. Xh%lx .le. 16) then
       if (n_points .eq. 0) then
          call local_interpolator_allocate_weights(this, Xh, n_points)
          return
       end if
       rst_h = c_loc(rst)
       rst_d = c_null_ptr
       call device_alloc(rst_d, 3_c_size_t*int(n_points,c_size_t)* &
            c_sizeof(rst(1,1)))
       call device_memcpy(rst_h, rst_d, &
            3_c_size_t*int(n_points,c_size_t)*c_sizeof(rst(1,1)), &
            HOST_TO_DEVICE, .false.)
       call this%init_device(Xh, rst_d, n_points)
       call device_free(rst_d)
       return
    end if

    if (allocated(r)) deallocate(r)
    allocate(r(n_points))
    if (allocated(s)) deallocate(s)
    allocate(s(n_points))
    if (allocated(t)) deallocate(t)
    allocate(t(n_points))

    do i = 1, n_points
       r(i) = rst(1,i)
       s(i) = rst(2,i)
       t(i) = rst(3,i)
    end do

    call this%init_3arrays(Xh, r, s, t, n_points)

    deallocate(r,s,t)

  end subroutine local_interpolator_init_1array

  !> Initialize directly from interleaved rst coordinates on the device.
  subroutine local_interpolator_init_device(this, Xh, rst_d, n_points)
    class(local_interpolator_t), intent(inout), target :: this
    type(space_t), intent(in), target :: Xh
    type(c_ptr), intent(in) :: rst_d
    integer, intent(in) :: n_points

    if (NEKO_BCKND_DEVICE .ne. 1) &
         call neko_error('Device interpolation requires a device backend')
    if (Xh%lx .gt. 16) &
         call neko_error('Device interpolation supports lx up to 16')
    if (n_points .gt. 0 .and. .not. c_associated(rst_d)) &
         call neko_error('Device interpolation requires a valid rst_d')
    call local_interpolator_allocate_weights(this, Xh, n_points)
    call this%compute_weights_device(rst_d, n_points)
  end subroutine local_interpolator_init_device

  subroutine local_interpolator_allocate_weights(this, Xh, n_points)
    class(local_interpolator_t), intent(inout), target :: this
    type(space_t), intent(in), target :: Xh
    integer, intent(in) :: n_points
    integer :: size_weights

    call this%free()
    if ((Xh%t .ne. GL) .and. (Xh%t .ne. GLL)) then
       call neko_error('Unsupported interpolation')
    end if
    this%Xh => Xh
    this%n_points = n_points
    if (NEKO_BCKND_DEVICE .eq. 1) then
       if (n_points .gt. 0) then
          size_weights = Xh%lx*n_points
          call device_alloc(this%weights_r_d, &
               int(size_weights, c_size_t)*c_sizeof(0.0_rp))
          call device_alloc(this%weights_s_d, &
               int(size_weights, c_size_t)*c_sizeof(0.0_rp))
          call device_alloc(this%weights_t_d, &
               int(size_weights, c_size_t)*c_sizeof(0.0_rp))
       end if
    else
       call local_interpolator_allocate_host_weights(this)
    end if
  end subroutine local_interpolator_allocate_weights

  subroutine local_interpolator_allocate_host_weights(this)
    class(local_interpolator_t), intent(inout) :: this
    integer :: n

    ! capacity is 0 unless the weights are managed by refresh
    n = max(this%n_points, this%capacity)
    ! A copy left from a previous refresh may be too small or have a
    ! different lx (never the case after init, which frees everything).
    if (allocated(this%weights_r)) then
       if (size(this%weights_r, 1) .ne. this%Xh%lx .or. &
            size(this%weights_r, 2) .lt. this%n_points) then
          deallocate(this%weights_r, this%weights_s, this%weights_t)
       end if
    end if
    if (.not. allocated(this%weights_r)) &
         allocate(this%weights_r(this%Xh%lx, n))
    if (.not. allocated(this%weights_s)) &
         allocate(this%weights_s(this%Xh%ly, n))
    if (.not. allocated(this%weights_t)) &
         allocate(this%weights_t(this%Xh%lz, n))
  end subroutine local_interpolator_allocate_host_weights


  !> Free pointers
  subroutine local_interpolator_free(this)
    class(local_interpolator_t), intent(inout) :: this

    if (associated(this%Xh)) this%Xh => null()

    if (c_associated(this%weights_r_d)) call device_free(this%weights_r_d)
    if (c_associated(this%weights_s_d)) call device_free(this%weights_s_d)
    if (c_associated(this%weights_t_d)) call device_free(this%weights_t_d)
    if (allocated(this%weights_r)) deallocate(this%weights_r)
    if (allocated(this%weights_s)) deallocate(this%weights_s)
    if (allocated(this%weights_t)) deallocate(this%weights_t)
    if (c_associated(this%rst_ws_d)) call device_free(this%rst_ws_d)
    this%capacity = 0
    this%capacity_lx = 0
    this%rst_ws_capacity = 0
  end subroutine local_interpolator_free

  !> Recompute the interpolation weights for new rst coordinates, keeping
  !! the weight buffers (and, on device backends, an rst workspace) between
  !! calls. The buffers grow (with 25 % headroom) only when n_points exceeds
  !! their capacity or the space changes; they never shrink. The weights of
  !! the n_points active points are always recomputed with the same kernels
  !! as init, so evaluation results are identical to init.
  !! @param Xh Function space.
  !! @param rst Interleaved r,s,t coordinates (host), (3, n_points).
  !! @param n_points Number of points (may be zero).
  subroutine local_interpolator_refresh(this, Xh, rst, n_points)
    class(local_interpolator_t), intent(inout), target :: this
    type(space_t), intent(in), target :: Xh
    integer, intent(in) :: n_points
    real(kind=rp), intent(in), target :: rst(3, n_points)
    real(kind=rp), allocatable :: r(:), s(:), t(:)
    real(kind=xp) :: t0, t1, t2
    integer :: i
    type(c_ptr) :: rst_h
    logical :: on_device

    t0 = MPI_Wtime()
    on_device = NEKO_BCKND_DEVICE .eq. 1 .and. Xh%lx .le. 16
    call local_interpolator_reserve(this, Xh, n_points)
    if (on_device .and. n_points .gt. 0 .and. &
         n_points .gt. this%rst_ws_capacity) then
       if (c_associated(this%rst_ws_d)) call device_free(this%rst_ws_d)
       this%rst_ws_capacity = this%capacity
       call device_alloc(this%rst_ws_d, 3_c_size_t * &
            int(this%rst_ws_capacity, c_size_t) * c_sizeof(0.0_rp))
       this%n_rst_allocs = this%n_rst_allocs + 1
    end if
    t1 = MPI_Wtime()
    this%t_alloc = t1 - t0
    t2 = t1
    this%t_h2d = 0.0_xp
    this%t_compute = 0.0_xp
    if (n_points .eq. 0) return

    if (on_device) then
       ! Same weight kernel as init_1array/init_device, on the active points
       rst_h = c_loc(rst)
       call device_memcpy(rst_h, this%rst_ws_d, &
            3_c_size_t * int(n_points, c_size_t) * c_sizeof(rst(1,1)), &
            HOST_TO_DEVICE, .false.)
       t2 = MPI_Wtime()
       call device_compute_weights(this%rst_ws_d, this%Xh%zg_d, &
            this%weights_r_d, this%weights_s_d, this%weights_t_d, &
            this%Xh%lx, n_points)
    else
       ! Same host computation as init_3arrays (copied to the device for
       ! device backends with lx > 16, as compute_weights does)
       allocate(r(n_points), s(n_points), t(n_points))
       do i = 1, n_points
          r(i) = rst(1,i)
          s(i) = rst(2,i)
          t(i) = rst(3,i)
       end do
       call local_interpolator_allocate_host_weights(this)
       call local_interpolator_compute_weights_cpu(this, r, s, t)
       if (NEKO_BCKND_DEVICE .eq. 1) then
          call device_memcpy(this%weights_r, this%weights_r_d, &
               this%Xh%lx*n_points, HOST_TO_DEVICE, sync = .false.)
          call device_memcpy(this%weights_s, this%weights_s_d, &
               this%Xh%lx*n_points, HOST_TO_DEVICE, sync = .false.)
          call device_memcpy(this%weights_t, this%weights_t_d, &
               this%Xh%lx*n_points, HOST_TO_DEVICE, sync = .true.)
       end if
       deallocate(r, s, t)
       t2 = MPI_Wtime()
    end if
    this%t_h2d = t2 - t1
    this%t_compute = MPI_Wtime() - t2
  end subroutine local_interpolator_refresh

  !> Recompute the weights from device-resident interleaved rst coordinates
  !! rst_d (3, n_points), reusing the weight buffers as refresh does.
  !! Device backends with lx <= 16 only (the weight kernel's limit).
  subroutine local_interpolator_refresh_device(this, Xh, rst_d, n_points)
    class(local_interpolator_t), intent(inout), target :: this
    type(space_t), intent(in), target :: Xh
    type(c_ptr), intent(in) :: rst_d
    integer, intent(in) :: n_points
    real(kind=xp) :: t0, t1

    if (NEKO_BCKND_DEVICE .ne. 1 .or. Xh%lx .gt. 16) &
         call neko_error('refresh_device requires a device backend and lx <= 16')
    t0 = MPI_Wtime()
    call local_interpolator_reserve(this, Xh, n_points)
    t1 = MPI_Wtime()
    this%t_alloc = t1 - t0
    this%t_h2d = 0.0_xp
    this%t_compute = 0.0_xp
    if (n_points .eq. 0) return
    if (.not. c_associated(rst_d)) &
         call neko_error('refresh_device requires a valid rst_d')
    call device_compute_weights(rst_d, this%Xh%zg_d, &
         this%weights_r_d, this%weights_s_d, this%weights_t_d, &
         this%Xh%lx, n_points)
    this%t_compute = MPI_Wtime() - t1
  end subroutine local_interpolator_refresh_device

  !> Make the weight buffers hold n_points for the space Xh (capacity based:
  !! reallocate with 25 % headroom only if needed or if the space changed;
  !! never shrink) and set the active number of points.
  subroutine local_interpolator_reserve(this, Xh, n_points)
    class(local_interpolator_t), intent(inout), target :: this
    type(space_t), intent(in), target :: Xh
    integer, intent(in) :: n_points
    integer :: cap
    integer(c_size_t) :: nb

    if ((Xh%t .ne. GL) .and. (Xh%t .ne. GLL)) then
       call neko_error('Unsupported interpolation')
    end if
    ! Storage set up by init (capacity = 0), for another space, or too
    ! small: reallocate. free() also releases the rst workspace.
    if (this%capacity .eq. 0 .or. this%capacity_lx .ne. Xh%lx .or. &
         .not. associated(this%Xh, Xh) .or. n_points .gt. this%capacity) then
       cap = max(n_points + n_points / 4, 1)
       call this%free()
       this%Xh => Xh
       if (NEKO_BCKND_DEVICE .eq. 1) then
          nb = int(Xh%lx, c_size_t) * int(cap, c_size_t) * c_sizeof(0.0_rp)
          call device_alloc(this%weights_r_d, nb)
          call device_alloc(this%weights_s_d, nb)
          call device_alloc(this%weights_t_d, nb)
       end if
       this%capacity = cap
       this%capacity_lx = Xh%lx
       this%n_weight_allocs = this%n_weight_allocs + 1
    end if
    this%Xh => Xh
    this%n_points = n_points
    if (NEKO_BCKND_DEVICE .ne. 1) &
         call local_interpolator_allocate_host_weights(this)
  end subroutine local_interpolator_reserve

  !> Computes interpolation weights \f$ w_r, w_s, w_t \f$ for a
  !! list of points.
  !! @param r local r-coordinates.
  !! @param s local s-coordinates.
  !! @param t local t-coordinates.
  !! @param wr Weights in the r-direction.
  !! @param ws Weights in the s-direction.
  !! @param wt Weights in the t-direction.
  !! @note `wr`, `ws` and `wt` must be arrays of dimensions `(lx, N)` where `N`
  !! is the number of points (size of the `r`,`s`,`t` arrays).
  subroutine local_interpolator_compute_weights(this, r, s, t)
    class(local_interpolator_t), intent(inout) :: this
    real(kind=rp), intent(in), target, contiguous :: r(:), s(:), t(:)

    if (NEKO_BCKND_DEVICE .eq. 1 .and. this%Xh%lx .le. 16) then
       call local_interpolator_compute_weights_3arrays_device(this, r, s, t)
    else
       call local_interpolator_allocate_host_weights(this)
       call local_interpolator_compute_weights_cpu(this, r, s, t)
       if (NEKO_BCKND_DEVICE .eq. 1) then
          call device_memcpy(this%weights_r, this%weights_r_d, &
               this%Xh%lx*size(r), HOST_TO_DEVICE, sync = .false.)
          call device_memcpy(this%weights_s, this%weights_s_d, &
               this%Xh%lx*size(r), HOST_TO_DEVICE, sync = .false.)
          call device_memcpy(this%weights_t, this%weights_t_d, &
               this%Xh%lx*size(r), HOST_TO_DEVICE, sync = .true.)
       end if
    end if
  end subroutine local_interpolator_compute_weights

  subroutine local_interpolator_compute_weights_3arrays_device(this, r, s, t)
    class(local_interpolator_t), intent(inout) :: this
    real(kind=rp), intent(in), target, contiguous :: r(:), s(:), t(:)
    type(c_ptr) :: r_d, s_d, t_d
    type(c_ptr) :: r_h, s_h, t_h
    integer :: n

    n = size(r)
    if (n .eq. 0) return
    r_h = c_loc(r)
    s_h = c_loc(s)
    t_h = c_loc(t)
    r_d = c_null_ptr
    s_d = c_null_ptr
    t_d = c_null_ptr
    call device_alloc(r_d, int(n,c_size_t)*c_sizeof(r(1)))
    call device_alloc(s_d, int(n,c_size_t)*c_sizeof(s(1)))
    call device_alloc(t_d, int(n,c_size_t)*c_sizeof(t(1)))
    call device_memcpy(r_h, r_d, int(n,c_size_t)*c_sizeof(r(1)), &
         HOST_TO_DEVICE, .false.)
    call device_memcpy(s_h, s_d, int(n,c_size_t)*c_sizeof(s(1)), &
         HOST_TO_DEVICE, .false.)
    call device_memcpy(t_h, t_d, int(n,c_size_t)*c_sizeof(t(1)), &
         HOST_TO_DEVICE, .false.)
    call device_compute_weights_3arrays(r_d, s_d, t_d, this%Xh%zg_d, &
         this%weights_r_d, this%weights_s_d, this%weights_t_d, &
         this%Xh%lx, n)
    call device_free(r_d)
    call device_free(s_d)
    call device_free(t_d)
  end subroutine local_interpolator_compute_weights_3arrays_device

  subroutine local_interpolator_compute_weights_device(this, rst_d, n)
    class(local_interpolator_t), intent(inout) :: this
    type(c_ptr), intent(in) :: rst_d
    integer, intent(in) :: n

    if (n .eq. 0) return
    if (n .ne. this%n_points) &
         call neko_error('Invalid number of interpolation points')
    if (.not. c_associated(rst_d)) &
         call neko_error('Device interpolation requires a valid rst_d')
    call device_compute_weights(rst_d, this%Xh%zg_d, &
         this%weights_r_d, this%weights_s_d, this%weights_t_d, &
         this%Xh%lx, n)
  end subroutine local_interpolator_compute_weights_device

  subroutine local_interpolator_compute_weights_cpu(this, r, s, t)
    class(local_interpolator_t), intent(inout) :: this
    real(kind=rp), intent(in) :: r(:), s(:), t(:)

    integer :: N, i, lx
    lx = this%Xh%lx
    N = size(r)

    do i = 1, N
       if ((r(i) <= 1.1_rp .and. r(i) >= -1.1_rp) .and. &
            (s(i) <= 1.1_rp .and. s(i) >= -1.1_rp) .and. &
            (t(i) <= 1.1_rp .and. t(i) >= -1.1_rp)) then
          call fd_weights_full(r(i), this%Xh%zg(:, 1), lx-1, 0, &
               this%weights_r(:, i))
          call fd_weights_full(s(i), this%Xh%zg(:, 2), lx-1, 0, &
               this%weights_s(:, i))
          call fd_weights_full(t(i), this%Xh%zg(:, 3), lx-1, 0, &
               this%weights_t(:, i))
       else
          this%weights_r(:,i) = 0.0_rp
          this%weights_s(:,i) = 0.0_rp
          this%weights_t(:,i) = 0.0_rp
       end if

    end do

  end subroutine local_interpolator_compute_weights_cpu

  !> Interpolates a list of fields based on a set of element ids.
  !! @param rst r,s,t coordinates.
  !! @param el_owners Array of element ids that "own" a given point `i`.
  !! @param sampled_fields_list A list of fields to interpolate.
  !! @param wr Weights in the r-direction of shape `(lx, N)` where `N` is the
  !! number of points to interpolate.
  !! @param ws Weights in the s-direction of shape `(lx, N)` where `N` is the
  !! number of points to interpolate.
  !! @param wt Weights in the t-direction of shape `(lx, N)` where `N` is the
  !! number of points to interpolate.
  !! @note The weights can be generated with the subroutine `compute_weights`.
  !! Assumes weights have been computed for these points.
  subroutine local_interpolator_evaluate(this, interp_values, el_list, field, &
       nel)
    class(local_interpolator_t), intent(inout) :: this
    integer, intent(in), target :: el_list(this%n_points)
    integer, intent(in) :: nel
    real(kind=rp), intent(inout), target :: interp_values(this%n_points)
    real(kind=rp), intent(inout), target :: field(this%Xh%lxyz, nel)
    type(c_ptr) :: interp_d, field_d, el_list_d

    if (this%n_points .eq. 0) return
    if (NEKO_BCKND_DEVICE .eq. 1) then
       interp_d = device_get_ptr(interp_values)
       field_d = device_get_ptr(field)
       el_list_d = device_get_ptr(el_list)
       call tnsr3d_el_list_device(interp_d, 1, field_d, this%Xh%lx, &
            this%weights_r_d, this%weights_s_d, this%weights_t_d, &
            el_list_d, this%n_points)
    else
       call tnsr3d_el_list(interp_values, 1, field, this%Xh%lx, &
            this%weights_r, this%weights_s, this%weights_t, el_list, &
            this%n_points, .true.)
    end if

  end subroutine local_interpolator_evaluate

  subroutine local_interpolator_evaluate_host(this, interp_values, el_list, &
       field, nel)
    class(local_interpolator_t), intent(inout) :: this
    integer, intent(in) :: el_list(this%n_points)
    integer, intent(in) :: nel
    real(kind=rp), intent(inout) :: interp_values(this%n_points)
    real(kind=rp), intent(inout) :: field(this%Xh%lxyz, nel)

    if (this%n_points .eq. 0) return
    if (NEKO_BCKND_DEVICE .eq. 1) &
         call local_interpolator_copy_weights_to_host(this, this%n_points)
    call tnsr3d_el_list(interp_values, 1, field, this%Xh%lx, &
         this%weights_r, this%weights_s, this%weights_t, el_list, &
         this%n_points, .true.)
  end subroutine local_interpolator_evaluate_host

  subroutine local_interpolator_evaluate_device(this, interp_d, el_list_d, &
       field_d)
    class(local_interpolator_t), intent(inout) :: this
    type(c_ptr), intent(in) :: interp_d, el_list_d, field_d

    if (this%n_points .eq. 0) return
    call tnsr3d_el_list_device(interp_d, 1, field_d, this%Xh%lx, &
         this%weights_r_d, this%weights_s_d, this%weights_t_d, &
         el_list_d, this%n_points)
  end subroutine local_interpolator_evaluate_device

  subroutine local_interpolator_copy_weights_to_host(this, n)
    class(local_interpolator_t), intent(inout) :: this
    integer, intent(in) :: n
    integer :: size_weights

    if (n .eq. 0) return
    call local_interpolator_allocate_host_weights(this)
    size_weights = this%Xh%lx*n
    call device_memcpy(this%weights_r, this%weights_r_d, &
         size_weights, DEVICE_TO_HOST, sync = .false.)
    call device_memcpy(this%weights_s, this%weights_s_d, &
         size_weights, DEVICE_TO_HOST, sync = .false.)
    call device_memcpy(this%weights_t, this%weights_t_d, &
         size_weights, DEVICE_TO_HOST, sync = .true.)
  end subroutine local_interpolator_copy_weights_to_host

  !> Constructs the Jacobian, returns a 3-by-3 times number of points where
  !! \f$ [J(\mathbf{r}]_{ij} = \frac{d\mathbf{x}_i}{d\mathbf{r}_j}\f$.
  !! @param rst r,s,t coordinates.
  !! @param X Values of the field \f$ X \f$ at points.
  !! @param Y Values of the field \f$ Y \f$ at points.
  !! @param Z Values of the field \f$ Z \f$ at points.
  subroutine jacobian(jac, rst, x, y, z, n_pts, Xh)
    integer, intent(in) :: n_pts
    real(kind=rp), intent(inout) :: rst(3, n_pts)
    type(space_t), intent(inout) :: Xh
    real(kind=rp), intent(inout) :: x(Xh%lx, Xh%ly, Xh%lz, n_pts)
    real(kind=rp), intent(inout) :: y(Xh%lx, Xh%ly, Xh%lz, n_pts)
    real(kind=rp), intent(inout) :: z(Xh%lx, Xh%ly, Xh%lz, n_pts)
    real(kind=rp), intent(out) :: jac(3,3, n_pts)
    real(kind=rp) :: tmp(3)
    real(kind=rp) :: hr(Xh%lx, 2), hs(Xh%ly, 2), ht(Xh%lz, 2)
    integer :: lx, ly, lz, i
    lx = Xh%lx
    ly = Xh%ly
    lz = Xh%lz

    do i = 1, n_pts
       ! Weights
       call fd_weights_full(rst(1,i), Xh%zg(:,1), lx-1, 1, hr)
       call fd_weights_full(rst(2,i), Xh%zg(:,2), ly-1, 1, hs)
       call fd_weights_full(rst(3,i), Xh%zg(:,3), lz-1, 1, ht)

       ! d(x,y,z)/dr
       call triple_tensor_product(tmp(1), X(:,:,:,i), lx, hr(:,2), hs(:,1), &
            ht(:,1))
       jac(1,1,i) = tmp(1)
       call triple_tensor_product(tmp(1), Y(:,:,:,i), lx, hr(:,2), hs(:,1), &
            ht(:,1))
       jac(1,2,i) = tmp(1)
       call triple_tensor_product(tmp(1), Z(:,:,:,i), lx, hr(:,2), hs(:,1), &
            ht(:,1))
       jac(1,3,i) = tmp(1)

       ! d(x,y,z)/ds
       call triple_tensor_product(tmp, X(:,:,:,i), Y(:,:,:,i), Z(:,:,:,i), lx, &
            hr(:,1), hs(:,2), ht(:,1))
       jac(2,:,i) = tmp

       ! d(x,y,z)/dt
       call triple_tensor_product(tmp, X(:,:,:,i), Y(:,:,:,i), Z(:,:,:,i), lx, &
            hr(:,1), hs(:,1), ht(:,2))
       jac(3,:,i) = tmp
    end do

  end subroutine jacobian

  subroutine jacobian_inverse(jacinv, rst, x, y, z, n_pts, Xh)
    integer :: n_pts
    real(kind=rp), intent(inout) :: rst(3, n_pts)
    type(space_t), intent(inout) :: Xh
    real(kind=rp), intent(inout) :: x(Xh%lx, Xh%ly, Xh%lz, n_pts)
    real(kind=rp), intent(inout) :: y(Xh%lx, Xh%ly, Xh%lz, n_pts)
    real(kind=rp), intent(inout) :: z(Xh%lx, Xh%ly, Xh%lz, n_pts)
    real(kind=rp), intent(out) :: jacinv(3,3, n_pts)
    real(kind=rp) :: tmp(3,3)
    integer :: i

    call jacobian(jacinv, rst, x, y, z, n_pts, Xh)

    do i = 1, n_pts
       tmp = matinv3(real(jacinv(:, :, 3), xp))
       jacinv(:, :, i) = tmp
    end do

  end subroutine jacobian_inverse

end module local_interpolation
