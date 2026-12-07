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
!> Device dispatch for the LPT elastic wall collisions with the high-order
!! wall geometry. CUDA and HIP use a broad-phase kernel that compacts the
!! particles possibly hitting a wall into a persistent index list on the
!! device, then a narrow-phase kernel for those; OpenCL and Metal (at most 31
!! buffers per Metal function) use a collision-search kernel that stores
!! the contact normals and a second kernel that reflects the velocity and
!! its history.
module lpt_wall_collision_device
  use vector, only : vector_t
  use utils, only : neko_error
  use device, only : glb_cmd_queue
  use num_types, only : rp, dp, c_rp, i8
  use lpt_wall_geometry, only : lpt_wall_geometry_t, LPT_WALL_NPC
  use device, only : device_alloc
  use mpi_f08, only : MPI_Wtime
  use, intrinsic :: iso_c_binding, only : c_int, c_ptr, c_associated, &
       c_float, c_size_t
  implicit none
  private

#ifdef HAVE_HIP
  interface
     !> HIP kernel entry point for the high-order wall collisions.
     subroutine hip_lpt_wall_collide(xf, fr, fi, zg, el_ptr, el_facets, &
          el_radius, pc, pc_depth, lx, nelv, el_list, rst, x_old, y_old, &
          z_old, x, y, z, d, u, v, w, u_lag, v_lag, w_lag, u_laglag, &
          v_laglag, w_laglag, acc_xlag, acc_ylag, acc_zlag, acc_xlaglag, &
          acc_ylaglag, acc_zlaglag, u_old, v_old, w_old, acc_x, acc_y, &
          acc_z, lag_len, e_n, n, ids, stats, strm) &
          bind(c, name = 'hip_lpt_wall_collide')
       use, intrinsic :: iso_c_binding
       import :: c_rp
       implicit none
       type(c_ptr), value :: xf, fr, fi, zg, el_ptr, el_facets, el_radius
       type(c_ptr), value :: pc, el_list, rst
       type(c_ptr), value :: x_old, y_old, z_old, x, y, z, d, u, v, w
       type(c_ptr), value :: u_lag, v_lag, w_lag, u_laglag, v_laglag
       type(c_ptr), value :: w_laglag, acc_xlag, acc_ylag, acc_zlag
       type(c_ptr), value :: acc_xlaglag, acc_ylaglag, acc_zlaglag
       type(c_ptr), value :: u_old, v_old, w_old, acc_x, acc_y, acc_z
       type(c_ptr), value :: ids, stats, strm
       integer(c_int) :: pc_depth, lx, nelv, lag_len, n
       real(kind=c_rp) :: e_n
     end subroutine hip_lpt_wall_collide
  end interface
#elif HAVE_CUDA
  interface
     !> CUDA kernel entry point for the high-order wall collisions.
     subroutine cuda_lpt_wall_collide(xf, fr, fi, zg, el_ptr, el_facets, &
          el_radius, pc, pc_depth, lx, nelv, el_list, rst, x_old, y_old, &
          z_old, x, y, z, d, u, v, w, u_lag, v_lag, w_lag, u_laglag, &
          v_laglag, w_laglag, acc_xlag, acc_ylag, acc_zlag, acc_xlaglag, &
          acc_ylaglag, acc_zlaglag, u_old, v_old, w_old, acc_x, acc_y, &
          acc_z, lag_len, e_n, n, ids, stats, strm) &
          bind(c, name = 'cuda_lpt_wall_collide')
       use, intrinsic :: iso_c_binding
       import :: c_rp
       implicit none
       type(c_ptr), value :: xf, fr, fi, zg, el_ptr, el_facets, el_radius
       type(c_ptr), value :: pc, el_list, rst
       type(c_ptr), value :: x_old, y_old, z_old, x, y, z, d, u, v, w
       type(c_ptr), value :: u_lag, v_lag, w_lag, u_laglag, v_laglag
       type(c_ptr), value :: w_laglag, acc_xlag, acc_ylag, acc_zlag
       type(c_ptr), value :: acc_xlaglag, acc_ylaglag, acc_zlaglag
       type(c_ptr), value :: u_old, v_old, w_old, acc_x, acc_y, acc_z
       type(c_ptr), value :: ids, stats, strm
       integer(c_int) :: pc_depth, lx, nelv, lag_len, n
       real(kind=c_rp) :: e_n
     end subroutine cuda_lpt_wall_collide
  end interface
#elif HAVE_OPENCL
  interface
     !> OPENCL entry point of the collision search.
     subroutine opencl_lpt_wall_collide(xf, fr, fi, zg, el_ptr, el_facets, &
          el_radius, lx, nelv, el_list, rst, x_old, y_old, z_old, x, y, z, &
          d, hits, normals, stats, n, e_n, has_rst, pc, pc_depth, strm) &
          bind(c, name = 'opencl_lpt_wall_collide')
       use, intrinsic :: iso_c_binding
       import :: c_rp
       implicit none
       type(c_ptr), value :: xf, fr, fi, zg, el_ptr, el_facets, el_radius
       type(c_ptr), value :: el_list, rst, x_old, y_old, z_old, x, y, z, d
       type(c_ptr), value :: hits, normals, stats, pc, strm
       integer(c_int) :: lx, nelv, n, has_rst, pc_depth
       real(kind=c_rp) :: e_n
     end subroutine opencl_lpt_wall_collide

     !> OPENCL entry point of the reflection of velocity and history.
     subroutine opencl_lpt_wall_reflect(hits, normals, u, v, w, u_old, v_old, &
          w_old, acc_x, acc_y, acc_z, u_lag, v_lag, w_lag, acc_xlag, &
          acc_ylag, acc_zlag, u_laglag, v_laglag, w_laglag, acc_xlaglag, &
          acc_ylaglag, acc_zlaglag, n, lag_len, e_n, strm) &
          bind(c, name = 'opencl_lpt_wall_reflect')
       use, intrinsic :: iso_c_binding
       import :: c_rp
       implicit none
       type(c_ptr), value :: hits, normals, u, v, w, u_old, v_old, w_old
       type(c_ptr), value :: acc_x, acc_y, acc_z, u_lag, v_lag, w_lag
       type(c_ptr), value :: acc_xlag, acc_ylag, acc_zlag, u_laglag
       type(c_ptr), value :: v_laglag, w_laglag, acc_xlaglag, acc_ylaglag
       type(c_ptr), value :: acc_zlaglag, strm
       integer(c_int) :: n, lag_len
       real(kind=c_rp) :: e_n
     end subroutine opencl_lpt_wall_reflect
  end interface
#elif HAVE_METAL
  interface
     !> METAL entry point of the collision search.
     subroutine metal_lpt_wall_collide(xf, fr, fi, zg, el_ptr, el_facets, &
          el_radius, lx, nelv, el_list, rst, x_old, y_old, z_old, x, y, z, &
          d, hits, normals, stats, n, e_n, has_rst, pc, pc_depth, strm) &
          bind(c, name = 'metal_lpt_wall_collide')
       use, intrinsic :: iso_c_binding
       import :: c_rp
       implicit none
       type(c_ptr), value :: xf, fr, fi, zg, el_ptr, el_facets, el_radius
       type(c_ptr), value :: el_list, rst, x_old, y_old, z_old, x, y, z, d
       type(c_ptr), value :: hits, normals, stats, pc, strm
       integer(c_int) :: lx, nelv, n, has_rst, pc_depth
       real(kind=c_rp) :: e_n
     end subroutine metal_lpt_wall_collide

     !> METAL entry point of the reflection of velocity and history.
     subroutine metal_lpt_wall_reflect(hits, normals, u, v, w, u_old, v_old, &
          w_old, acc_x, acc_y, acc_z, u_lag, v_lag, w_lag, acc_xlag, &
          acc_ylag, acc_zlag, u_laglag, v_laglag, w_laglag, acc_xlaglag, &
          acc_ylaglag, acc_zlaglag, n, lag_len, e_n, strm) &
          bind(c, name = 'metal_lpt_wall_reflect')
       use, intrinsic :: iso_c_binding
       import :: c_rp
       implicit none
       type(c_ptr), value :: hits, normals, u, v, w, u_old, v_old, w_old
       type(c_ptr), value :: acc_x, acc_y, acc_z, u_lag, v_lag, w_lag
       type(c_ptr), value :: acc_xlag, acc_ylag, acc_zlag, u_laglag
       type(c_ptr), value :: v_laglag, w_laglag, acc_xlaglag, acc_ylaglag
       type(c_ptr), value :: acc_zlaglag, strm
       integer(c_int) :: n, lag_len
       real(kind=c_rp) :: e_n
     end subroutine metal_lpt_wall_reflect
  end interface
#endif

#ifdef HAVE_CUDA
  interface
     !> Build the subpatch bound cache on the device.
     subroutine cuda_lpt_wall_patch_cache(xf, fr, zg, lx, nf, nslot, pc, &
          strm) bind(c, name = 'cuda_lpt_wall_patch_cache')
       use, intrinsic :: iso_c_binding
       implicit none
       type(c_ptr), value :: xf, fr, zg, pc, strm
       integer(c_int) :: lx, nf, nslot
     end subroutine cuda_lpt_wall_patch_cache

     !> Enable or disable the CUDA kernel timers.
     subroutine cuda_lpt_wall_prof(on) bind(c, name = 'cuda_lpt_wall_prof')
       use, intrinsic :: iso_c_binding
       implicit none
       integer(c_int) :: on
     end subroutine cuda_lpt_wall_prof

     !> Kernel times (ms) of the last launch, -1 if not available.
     subroutine cuda_lpt_wall_prof_times(t_broad, t_narrow) &
          bind(c, name = 'cuda_lpt_wall_prof_times')
       use, intrinsic :: iso_c_binding
       implicit none
       real(c_float) :: t_broad, t_narrow
     end subroutine cuda_lpt_wall_prof_times
  end interface
#endif

  public :: lpt_wall_collide_device, lpt_wall_prof_device, &
       lpt_wall_prof_times_device, lpt_wall_patch_cache_device

contains

  !> Build the subpatch bound cache directly on the device (CUDA), after
  !! lpt_wall_geometry_t%to_device, when init left it to the device (no
  !! host copy). The same bounds as the host build (patch_bounds), up to
  !! round-off. Nothing to do on the other backends, which build it on the
  !! host and upload it in to_device.
  subroutine lpt_wall_patch_cache_device(g)
    type(lpt_wall_geometry_t), intent(inout) :: g
#ifdef HAVE_CUDA
    integer(c_int) :: lx_, nf_, nslot_
    real(kind=dp) :: t0

    if (g%pc_depth .lt. 1 .or. c_associated(g%pc_d) .or. &
         allocated(g%pcache)) return
    t0 = MPI_Wtime()
    call device_alloc(g%pc_d, int(LPT_WALL_NPC, c_size_t) * &
         int(g%pc_nslot, c_size_t) * int(max(g%n_facets, 1), c_size_t) * &
         int(storage_size(1.0_rp) / 8, c_size_t))
    lx_ = int(g%lx, c_int)
    nf_ = int(g%n_facets, c_int)
    nslot_ = int(g%pc_nslot, c_int)
    call cuda_lpt_wall_patch_cache(g%xf_d, g%fr_d, g%zg_d, lx_, nf_, &
         nslot_, g%pc_d, glb_cmd_queue)
    g%pc_time = real(MPI_Wtime() - t0, rp)
#endif
  end subroutine lpt_wall_patch_cache_device

  !> Enable or disable the device kernel timers of the wall collisions
  !! (CUDA; no effect on the other backends).
  subroutine lpt_wall_prof_device(on)
    logical, intent(in) :: on
#ifdef HAVE_CUDA
    integer(c_int) :: on_
    on_ = merge(1_c_int, 0_c_int, on)
    call cuda_lpt_wall_prof(on_)
#endif
  end subroutine lpt_wall_prof_device

  !> Broad- and narrow-phase kernel times (ms) of the last launch; -1 when
  !! not available (timers off, nothing launched, other backends).
  subroutine lpt_wall_prof_times_device(t_broad, t_narrow)
    real(kind=rp), intent(out) :: t_broad, t_narrow
#ifdef HAVE_CUDA
    real(c_float) :: tb, tn
    call cuda_lpt_wall_prof_times(tb, tn)
    t_broad = real(tb, rp)
    t_narrow = real(tn, rp)
#else
    t_broad = -1.0_rp
    t_narrow = -1.0_rp
#endif
  end subroutine lpt_wall_prof_times_device

  !> Detect and resolve wall collisions of all local particles on the
  !! device. The geometry must have been copied with
  !! lpt_wall_geometry_t%to_device.
  !! @param g High-order wall geometry with device copies.
  !! @param el_list_d Device list of local owner elements (0-based).
  !! @param rst_d Device reference coordinates (3, n) of the start
  !! positions in those elements, used as initial guesses (may be null).
  !! @param e_n Normal coefficient of restitution.
  !! @param lag_len Number of history levels in use.
  !! @param n Number of local particles.
  subroutine lpt_wall_collide_device(g, el_list_d, rst_d, x_old, y_old, &
       z_old, x, y, z, d, u, v, w, u_lag, v_lag, w_lag, u_laglag, v_laglag, &
       w_laglag, acc_xlag, acc_ylag, acc_zlag, acc_xlaglag, acc_ylaglag, &
       acc_zlaglag, u_old, v_old, w_old, acc_x, acc_y, acc_z, e_n, lag_len, &
       n, strm)
    type(lpt_wall_geometry_t), intent(inout) :: g
    type(c_ptr), intent(in) :: el_list_d, rst_d
    type(vector_t), intent(in) :: x_old, y_old, z_old
    type(vector_t), intent(inout) :: x, y, z
    type(vector_t), intent(in) :: d
    type(vector_t), intent(inout) :: u, v, w
    type(vector_t), intent(inout) :: u_lag, v_lag, w_lag
    type(vector_t), intent(inout) :: u_laglag, v_laglag, w_laglag
    type(vector_t), intent(inout) :: acc_xlag, acc_ylag, acc_zlag
    type(vector_t), intent(inout) :: acc_xlaglag, acc_ylaglag
    type(vector_t), intent(inout) :: acc_zlaglag
    type(vector_t), intent(inout) :: u_old, v_old, w_old
    type(vector_t), intent(inout) :: acc_x, acc_y, acc_z
    real(kind=rp), intent(in) :: e_n
    integer, intent(in) :: lag_len
    integer, intent(in) :: n
    type(c_ptr), optional :: strm
    type(c_ptr) :: strm_
    integer(c_int) :: lx_, nelv_, lag_len_, n_, has_rst_, pc_depth_
    real(kind=c_rp) :: e_n_

    if (n .lt. 1) return
    strm_ = glb_cmd_queue
    if (present(strm)) strm_ = strm
    lx_ = int(g%lx, c_int)
    nelv_ = int(size(g%el_radius), c_int)
    lag_len_ = int(lag_len, c_int)
    n_ = int(n, c_int)
    e_n_ = real(e_n, c_rp)
    has_rst_ = merge(1_c_int, 0_c_int, c_associated(rst_d))
    ! Cached subpatch bounds (null and depth 0 without a cache).
    pc_depth_ = 0_c_int
    if (c_associated(g%pc_d)) pc_depth_ = int(g%pc_depth, c_int)

#ifdef HAVE_HIP
    call g%reserve_candidates(n)
    call hip_lpt_wall_collide(g%xf_d, g%fr_d, g%fi_d, g%zg_d, &
         g%el_ptr_d, g%el_facets_d, g%el_radius_d, g%pc_d, pc_depth_, lx_, &
         nelv_, el_list_d, rst_d, x_old%x_d, y_old%x_d, z_old%x_d, x%x_d, &
         y%x_d, z%x_d, d%x_d, u%x_d, v%x_d, w%x_d, u_lag%x_d, v_lag%x_d, &
         w_lag%x_d, u_laglag%x_d, v_laglag%x_d, w_laglag%x_d, acc_xlag%x_d, &
         acc_ylag%x_d, acc_zlag%x_d, acc_xlaglag%x_d, acc_ylaglag%x_d, &
         acc_zlaglag%x_d, u_old%x_d, v_old%x_d, w_old%x_d, acc_x%x_d, &
         acc_y%x_d, acc_z%x_d, lag_len_, e_n_, n_, g%cand_d, g%stats_d, &
         strm_)
#elif HAVE_CUDA
    call g%reserve_candidates(n)
    call cuda_lpt_wall_collide(g%xf_d, g%fr_d, g%fi_d, g%zg_d, &
         g%el_ptr_d, g%el_facets_d, g%el_radius_d, g%pc_d, pc_depth_, lx_, &
         nelv_, el_list_d, rst_d, x_old%x_d, y_old%x_d, z_old%x_d, x%x_d, &
         y%x_d, z%x_d, d%x_d, u%x_d, v%x_d, w%x_d, u_lag%x_d, v_lag%x_d, &
         w_lag%x_d, u_laglag%x_d, v_laglag%x_d, w_laglag%x_d, acc_xlag%x_d, &
         acc_ylag%x_d, acc_zlag%x_d, acc_xlaglag%x_d, acc_ylaglag%x_d, &
         acc_zlaglag%x_d, u_old%x_d, v_old%x_d, w_old%x_d, acc_x%x_d, &
         acc_y%x_d, acc_z%x_d, lag_len_, e_n_, n_, g%cand_d, g%stats_d, &
         strm_)
#elif HAVE_OPENCL
    call g%reserve_scratch(n)
    call opencl_lpt_wall_collide(g%xf_d, g%fr_d, g%fi_d, g%zg_d, &
         g%el_ptr_d, g%el_facets_d, g%el_radius_d, lx_, nelv_, el_list_d, &
         rst_d, x_old%x_d, y_old%x_d, z_old%x_d, x%x_d, y%x_d, z%x_d, &
         d%x_d, g%hits_d, g%normals_d, g%stats_d, n_, e_n_, has_rst_, &
         g%pc_d, pc_depth_, strm_)
    call opencl_lpt_wall_reflect(g%hits_d, g%normals_d, u%x_d, v%x_d, &
         w%x_d, u_old%x_d, v_old%x_d, w_old%x_d, acc_x%x_d, acc_y%x_d, &
         acc_z%x_d, u_lag%x_d, v_lag%x_d, w_lag%x_d, acc_xlag%x_d, &
         acc_ylag%x_d, acc_zlag%x_d, u_laglag%x_d, v_laglag%x_d, &
         w_laglag%x_d, acc_xlaglag%x_d, acc_ylaglag%x_d, acc_zlaglag%x_d, &
         n_, lag_len_, e_n_, strm_)
#elif HAVE_METAL
    call g%reserve_scratch(n)
    call metal_lpt_wall_collide(g%xf_d, g%fr_d, g%fi_d, g%zg_d, &
         g%el_ptr_d, g%el_facets_d, g%el_radius_d, lx_, nelv_, el_list_d, &
         rst_d, x_old%x_d, y_old%x_d, z_old%x_d, x%x_d, y%x_d, z%x_d, &
         d%x_d, g%hits_d, g%normals_d, g%stats_d, n_, e_n_, has_rst_, &
         g%pc_d, pc_depth_, strm_)
    call metal_lpt_wall_reflect(g%hits_d, g%normals_d, u%x_d, v%x_d, &
         w%x_d, u_old%x_d, v_old%x_d, w_old%x_d, acc_x%x_d, acc_y%x_d, &
         acc_z%x_d, u_lag%x_d, v_lag%x_d, w_lag%x_d, acc_xlag%x_d, &
         acc_ylag%x_d, acc_zlag%x_d, u_laglag%x_d, v_laglag%x_d, &
         w_laglag%x_d, acc_xlaglag%x_d, acc_ylaglag%x_d, acc_zlaglag%x_d, &
         n_, lag_len_, e_n_, strm_)
#else
    call neko_error('No device backend configured')
#endif
    call g%gather_stats()
  end subroutine lpt_wall_collide_device

end module lpt_wall_collision_device
