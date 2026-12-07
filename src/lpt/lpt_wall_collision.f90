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
!> Implements LPT wall-collision handling.
submodule (lpt) lpt_wall_collision
  use neko_config, only : NEKO_BCKND_DEVICE
  use lpt_wall_collision_cpu, only : lpt_handle_elastic_wall_collisions_cpu
  use lpt_wall_collision_device, only : lpt_wall_collide_device, &
       lpt_wall_prof_device, lpt_wall_prof_times_device
  use lpt_wall_geometry, only : LPT_WALL_RESTITUTION
  use device, only : HOST_TO_DEVICE, device_map, device_memcpy, &
       device_deassociate, device_free, device_sync
  use, intrinsic :: iso_c_binding, only : c_ptr, C_NULL_PTR, c_associated
  use utils, only : neko_warning
  use logger, only : neko_log, LOG_SIZE
  implicit none

  !> Wall-collision profiler (NEKO_LPT_WALL_PROF=<n>): log every n-th call,
  !! 0 when off, -1 before the environment is read.
  integer, save :: wall_prof_every = -1
  !> Calls since the profiler was enabled.
  integer, save :: wall_prof_calls = 0

contains

  !> Build a facet mask for all mesh zones configured as elastic walls.
  !! @param wall_facet_mask Output mask indexed by facet and element.
  !! @param msh Mesh containing labeled wall zones.
  !! @param wall_zone_indices Indices of labeled zones treated as walls.
  module subroutine lpt_init_wall_facet_mask(wall_facet_mask, msh, &
       wall_zone_indices)
    logical, allocatable, intent(inout) :: wall_facet_mask(:, :)
    type(mesh_t), intent(in) :: msh
    integer, intent(in) :: wall_zone_indices(:)
    integer :: i
    integer :: j
    integer :: facet
    integer :: el
    integer :: zone_id

    if (allocated(wall_facet_mask)) deallocate(wall_facet_mask)
    allocate(wall_facet_mask(2 * msh%gdim, msh%nelv))
    wall_facet_mask = .false.

    do i = 1, size(wall_zone_indices)
       zone_id = wall_zone_indices(i)
       if (zone_id .lt. 1 .or. zone_id .gt. size(msh%labeled_zones)) then
          call neko_error("lpt wall_zone_indices contains an invalid zone id")
       end if

       do j = 1, msh%labeled_zones(zone_id)%size
          facet = msh%labeled_zones(zone_id)%facet_el(j)%x(1)
          el = msh%labeled_zones(zone_id)%facet_el(j)%x(2)
          wall_facet_mask(facet, el) = .true.
       end do
    end do
  end subroutine lpt_init_wall_facet_mask

  !> Restore particles that crossed a configured wall zone and reflect the
  !! remaining trajectory together with the current particle velocity and
  !! velocity history for a purely elastic collision.
  !! @param x_old Particle x coordinates before the time integration step.
  !! @param y_old Particle y coordinates before the time integration step.
  !! @param z_old Particle z coordinates before the time integration step.
  !! @param u_old Particle x velocity before the time integration step.
  !! @param v_old Particle y velocity before the time integration step.
  !! @param w_old Particle z velocity before the time integration step.
  module subroutine lpt_handle_elastic_wall_collisions(this, x_old, y_old, &
       z_old, u_old, v_old, w_old)
    class(lpt_t), intent(inout) :: this
    type(vector_t), intent(in) :: x_old, y_old, z_old
    type(vector_t), intent(inout) :: u_old, v_old, w_old
    type(matrix_t) :: rst_old
    integer, allocatable :: el_list(:)
    type(c_ptr) :: el_list_d
    type(c_ptr) :: loc_el_d, loc_rst_d
    integer :: i
    integer :: n
    real(kind=dp) :: t0

    associate(global_interp => this%global_interp, &
         x => this%particles%x, y => this%particles%y, &
         z => this%particles%z, d => this%particles%d, &
         u => this%particles%u, v => this%particles%v, &
         w => this%particles%w, u_lag => this%particles%u_lag, &
         v_lag => this%particles%v_lag, w_lag => this%particles%w_lag, &
         u_laglag => this%particles%u_laglag, &
         v_laglag => this%particles%v_laglag, &
         w_laglag => this%particles%w_laglag, &
         acc_x => this%particles%acc_x, acc_y => this%particles%acc_y, &
         acc_z => this%particles%acc_z, &
         acc_xlag => this%particles%acc_xlag, &
         acc_ylag => this%particles%acc_ylag, &
         acc_zlag => this%particles%acc_zlag, &
         acc_xlaglag => this%particles%acc_xlaglag, &
         acc_ylaglag => this%particles%acc_ylaglag, &
         acc_zlaglag => this%particles%acc_zlaglag, lag_len => this%lag_len)

      n = x%size()
      if (n .eq. 0) return

      ! Profiler: the host time spans the whole collision handling, from
      ! an idle device to the blocking read of the counters
      call lpt_wall_prof_init()
      t0 = 0.0_dp
      if (wall_prof_every .gt. 0) then
         if (NEKO_BCKND_DEVICE .eq. 1) call device_sync()
         t0 = MPI_Wtime()
      end if

      el_list_d = C_NULL_PTR

      ! Device backends: the collision updates the particle state and its
      ! histories in place on the device, which stays the authoritative copy
      ! (nothing is copied back to the host here). Host consumers refresh
      ! what they read: the periodic wrap copies the coordinates for the
      ! host point location, migration packs from the device data, and
      ! output and checkpointing synchronise all particle vectors. The
      ! blocking read of the collision counters in gather_stats (same
      ! queue) orders the launch before the diagnostics and before the
      ! staging buffers below are released.

      ! LPT device location pipeline: the start-of-step locations are
      ! device-resident (read-only for the collision kernel), no staging.
      if (NEKO_BCKND_DEVICE .eq. 1) then
         if (this%migration%device_locations(n, loc_el_d, loc_rst_d)) then
            call lpt_wall_collide_device(this%wall_geom, loc_el_d, &
                 loc_rst_d, x_old, y_old, z_old, x, y, z, d, u, v, w, &
                 u_lag, v_lag, w_lag, u_laglag, v_laglag, w_laglag, &
                 acc_xlag, acc_ylag, acc_zlag, acc_xlaglag, acc_ylaglag, &
                 acc_zlaglag, u_old, v_old, w_old, acc_x, acc_y, acc_z, &
                 LPT_WALL_RESTITUTION, lag_len, n)
            call lpt_report_wall_diagnostics(this%wall_geom, t0)
            return
         end if
      end if

      allocate(el_list(n))

      if (NEKO_BCKND_DEVICE .eq. 1) then
         call device_map(el_list, el_list_d, n)
      end if

      do i = 1, n
         el_list(i) = global_interp%el_owner0_local(i)
      end do
      if (NEKO_BCKND_DEVICE .eq. 1) then
         call device_memcpy(el_list, el_list_d, n, HOST_TO_DEVICE, .true.)
      end if

      if (NEKO_BCKND_DEVICE .eq. 1) then
         ! Reference coordinates of the start positions in their owner
         ! elements, found when the particles were last located; they serve
         ! as initial guesses, as on the CPU. Only a host copy exists.
         call rst_old%init(3, n)
         rst_old%x = global_interp%rst_local(:, 1:n)
         call rst_old%copy_from(HOST_TO_DEVICE, .false.)

         ! High-order geometry, copied to the device at setup.
         call lpt_wall_collide_device(this%wall_geom, el_list_d, &
              rst_old%x_d, x_old, y_old, z_old, x, y, z, d, u, v, w, u_lag, &
              v_lag, w_lag, u_laglag, v_laglag, w_laglag, acc_xlag, &
              acc_ylag, acc_zlag, acc_xlaglag, acc_ylaglag, acc_zlaglag, &
              u_old, v_old, w_old, acc_x, acc_y, acc_z, &
              LPT_WALL_RESTITUTION, lag_len, n)
         call lpt_report_wall_diagnostics(this%wall_geom, t0)

         call rst_old%free()
      else
         call lpt_handle_elastic_wall_collisions_cpu(this%wall_geom, &
              el_list, global_interp%rst_local, x_old, y_old, z_old, x, y, &
              z, d, u, v, w, u_lag, v_lag, w_lag, u_laglag, v_laglag, &
              w_laglag, acc_xlag, acc_ylag, acc_zlag, acc_xlaglag, &
              acc_ylaglag, acc_zlaglag, u_old, v_old, w_old, acc_x, acc_y, &
              acc_z, lag_len, n)
         call lpt_report_wall_diagnostics(this%wall_geom, t0)
      end if

      if (c_associated(el_list_d)) then
         call device_deassociate(el_list)
         call device_free(el_list_d)
      end if

      if (allocated(el_list)) deallocate(el_list)

    end associate
  end subroutine lpt_handle_elastic_wall_collisions

  !> Read NEKO_LPT_WALL_PROF once and enable the device kernel timers.
  subroutine lpt_wall_prof_init()
    character(len=16) :: env
    integer :: env_len, ios

    if (wall_prof_every .ge. 0) return
    wall_prof_every = 0
    call get_environment_variable("NEKO_LPT_WALL_PROF", env, env_len)
    if (env_len .gt. 0) then
       read(env, *, iostat = ios) wall_prof_every
       if (ios .ne. 0) wall_prof_every = 1
       wall_prof_every = max(wall_prof_every, 0)
    end if
    if (wall_prof_every .gt. 0 .and. NEKO_BCKND_DEVICE .eq. 1) then
       call lpt_wall_prof_device(.true.)
    end if
  end subroutine lpt_wall_prof_init

  !> Warn once per rank about each kind of degraded collision handling.
  !! With NEKO_LPT_WALL_PROF=<n> (n > 0), every n-th call also logs the
  !! wall-collision time of this call on rank 0: the host time since t0
  !! (whole collision handling, device synchronised) and, on CUDA, the
  !! broad- and narrow-phase kernel times, the broad-phase counts
  !! (particles meeting a facet box, those of them rejected by the subpatch
  !! bounds, and the particles passed to the narrow phase), the
  !! collisions (particles that hit a wall, number of wall contacts) and
  !! the surface Newton solves of the narrow phase (calls, converged
  !! calls, total iterations).
  !! @param t0 MPI_Wtime at the start of the collision handling.
  subroutine lpt_report_wall_diagnostics(wall_geom, t0)
    type(lpt_wall_geometry_t), intent(in) :: wall_geom
    real(kind=dp), intent(in) :: t0
    logical, save :: warned_unresolved = .false.
    logical, save :: warned_reach = .false.
    character(len=LOG_SIZE) :: log_buf
    real(kind=dp) :: t_host
    real(kind=rp) :: t_broad, t_narrow

    if (wall_prof_every .gt. 0) then
       t_host = 1.0e3_dp * (MPI_Wtime() - t0)
       wall_prof_calls = wall_prof_calls + 1
       t_broad = -1.0_rp
       t_narrow = -1.0_rp
       if (NEKO_BCKND_DEVICE .eq. 1) then
          call lpt_wall_prof_times_device(t_broad, t_narrow)
       end if
       if (mod(wall_prof_calls, wall_prof_every) .eq. 0) then
          if (t_broad .ge. 0.0_rp) then
             write(log_buf, '(A,F9.3,A,F9.3,A,F9.3)') &
                  "LPT wall time [ms]: total", t_host, ", broad", &
                  t_broad, ", narrow", t_narrow
          else
             write(log_buf, '(A,F9.3)') "LPT wall time [ms]: total", t_host
          end if
          call neko_log%message(log_buf)
          if (t_broad .ge. 0.0_rp) then
             write(log_buf, '(A,I0,A,I0,A,I0)') "LPT wall broad: box ", &
                  wall_geom%stats%last_obb, ", subpatch rejected ", &
                  wall_geom%stats%last_subpatch, ", kept ", &
                  wall_geom%stats%last_kept
             call neko_log%message(log_buf)
             write(log_buf, '(A,I0,A,I0)') "LPT wall hits: particles ", &
                  wall_geom%stats%last_hits, ", bounces ", &
                  wall_geom%stats%last_bounces
             call neko_log%message(log_buf)
             associate(nw => wall_geom%stats%last_nw)
               write(log_buf, '(A,I0,A,I0,A,I0,A,I0)') &
                    "LPT wall Newton: calls ", nw(1), ", conv ", nw(2), &
                    ", accepted ", nw(7), ", iters ", nw(3)
               call neko_log%message(log_buf)
               write(log_buf, '(A,I0,A,I0,A,I0)') &
                    "LPT wall Newton fail: singular ", nw(4), &
                    ", not converged ", nw(5), ", outside ", nw(6)
               call neko_log%message(log_buf)
               write(log_buf, '(A,I0,A,I0,A,I0)') &
                    "LPT wall Newton hinted: calls ", nw(8), ", conv ", &
                    nw(9), ", iters ", nw(10)
               call neko_log%message(log_buf)
               write(log_buf, '(A,I0,A,I0,A,I0)') &
                    "LPT wall rim: calls ", nw(11), ", edge solves ", &
                    nw(12), ", iters ", nw(13)
               call neko_log%message(log_buf)
               write(log_buf, '(A,I0,A,I0)') &
                    "LPT wall patches: visited ", nw(14), &
                    ", max per particle ", wall_geom%stats%last_patch_max
               call neko_log%message(log_buf)
               write(log_buf, '(A,I0,A,I0)') &
                    "LPT wall push-out: particles ", &
                    wall_geom%stats%last_pushed, ", total ", &
                    wall_geom%stats%n_pushed
               call neko_log%message(log_buf)
               associate(st => wall_geom%stats)
                 write(log_buf, '(A,F9.3,A,F9.3,A,I0)') &
                      "LPT wall particle time [ms]: max ", &
                      1.0e-6_rp * real(st%last_t_max, rp), ", mean ", &
                      1.0e-6_rp * real(st%last_t_sum, rp) / &
                      real(max(st%last_kept, 1), rp), ", particles ", &
                      st%last_kept
                 call neko_log%message(log_buf)
                 write(log_buf, '(A,I0,A,I0)') &
                      "LPT wall slowest particle: patches ", &
                      st%last_t_max_patches, ", Newton iters ", &
                      st%last_t_max_iters
                 call neko_log%message(log_buf)
                 write(log_buf, '(A,F9.3,A,F9.3)') &
                      "LPT wall push-out time [ms]: max ", &
                      1.0e-6_rp * real(st%last_t_push_max, rp), &
                      ", mean ", 1.0e-6_rp * real(st%last_t_push_sum, rp) / &
                      real(max(st%last_kept, 1), rp)
                 call neko_log%message(log_buf)
               end associate
             end associate
          end if
       end if
    end if

    if (.not. warned_unresolved .and. &
         wall_geom%stats%n_unresolved .gt. 0) then
       warned_unresolved = .true.
       call neko_warning("lpt wall collisions: an intersection search " // &
            "could not be resolved at the finest patch level")
    end if
    if (.not. warned_reach .and. wall_geom%stats%n_reach_exceeded .gt. 0) then
       warned_reach = .true.
       call neko_warning("lpt wall collisions: a particle moved further " // &
            "than its element size in one step; reduce the time step")
    end if

  end subroutine lpt_report_wall_diagnostics

end submodule lpt_wall_collision
