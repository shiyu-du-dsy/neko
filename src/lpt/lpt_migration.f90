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
!> Particle redistribution support for LPT.
module lpt_migrate
  use num_types, only : rp, dp, xp
  use global_interpolation, only : global_interpolation_t
  use glb_intrp_comm, only : glb_intrp_comm_t
  use lpt_periodic_bc, only : lpt_periodic_bc_t
  use comm, only : NEKO_COMM, MPI_REAL_PRECISION, pe_rank, pe_size
  use mpi_f08, only : MPI_Allreduce, MPI_Bcast, MPI_INTEGER, MPI_Scatterv, &
       MPI_SUM, MPI_IN_PLACE, MPI_Wtime
  use vector, only : vector_t
  use device, only : HOST_TO_DEVICE, DEVICE_TO_HOST, device_map, &
       device_unmap, device_memcpy, device_sync
  use device_math, only : device_masked_gather_copy_0, &
       device_masked_scatter_copy_0
  use neko_config, only : NEKO_BCKND_DEVICE
  use stack, only : stack_i4_t
  use logger, only : neko_log, LOG_SIZE
  use, intrinsic :: iso_c_binding, only : c_ptr, C_NULL_PTR
  use scratch_registry, only : neko_scratch_registry
  use particles, only : particles_t
  use profiler, only : profiler_start_region, profiler_end_region
  implicit none
  private

  integer, public, parameter :: LPT_MIGRATE_TO_OWNER = 1
  integer, public, parameter :: LPT_MIGRATE_NONE = 2

  !> Redistribution plan for one migration step, derived from the rank maps
  !! of the point search. The particles of this rank are split into
  !! retained (stay here), outgoing (owned by another rank) and incoming
  !! (owned here, coming from another rank) particles; particles not found
  !! on any rank are dropped. The new local order is the local point order
  !! of global_interpolation_t: incoming from lower ranks, retained (in their
  !! old relative order), incoming from higher ranks.
  !! Index lists follow the masked-copy convention: list(0) holds the count,
  !! list(1:count) are 1-based indices.
  type :: lpt_migration_plan_t
     integer :: n_old = 0, n_new = 0
     integer :: n_ret = 0, n_out = 0, n_in = 0
     !> Old indices of retained particles and their new positions.
     integer, allocatable :: src_ret(:), dst_ret(:)
     !> Old indices of outgoing particles, packed by destination rank.
     integer, allocatable :: src_out(:)
     !> New positions of incoming particles, packed by source rank.
     integer, allocatable :: dst_in(:)
     type(c_ptr) :: src_ret_d = C_NULL_PTR, dst_ret_d = C_NULL_PTR
     type(c_ptr) :: src_out_d = C_NULL_PTR, dst_in_d = C_NULL_PTR
     !> Point-to-point exchange of the packed outgoing/incoming buffers
     !! (no self-communication).
     type(glb_intrp_comm_t) :: comm
     logical :: comm_init = .false.
     !> Staging vectors (device + host), sized max(1, count).
     type(vector_t) :: st_ret, st_out, st_in
     real(kind=dp) :: t_pack = 0.0_dp, t_comm = 0.0_dp, t_merge = 0.0_dp
   contains
     procedure, pass(this) :: init => plan_init
     procedure, pass(this) :: migrate_vector => plan_migrate_vector
     procedure, pass(this) :: migrate_ids => plan_migrate_ids
     procedure, pass(this) :: finish => plan_finish
     procedure, pass(this) :: free => plan_free
  end type lpt_migration_plan_t

  type, public :: lpt_migrate_t
     integer :: lag_len = 0
     integer :: strategy = LPT_MIGRATE_TO_OWNER
     !> Locate particles on their current rank first and only use the
     !! global search for those that left it (owner strategy only). Within
     !! the rank, each particle is first located in its previous element
     !! with a Newton iteration started from its previous reference
     !! coordinates, before the element search.
     logical :: local_first = .true.
     !> Previous-element cache, aligned with the local particle order after
     !! the last migration: element (0-based, on this rank) and the id of the
     !! particle it belongs to. An entry is only used if the particle at that
     !! position still has the same id.
     integer, allocatable :: cache_el(:)
     integer, allocatable :: cache_ids(:)
     !> Reference coordinates of the cached element (final accepted location
     !! after the last migration), used as Newton initial guesses (G1c).
     real(kind=rp), allocatable :: cache_rst(:,:)
     !> Largest number of Newton sweeps of a previous-element solve so far
     !! (device backends; rank-local).
     integer :: max_sweeps = 0
     !> Rank-local times of the last previous-element-first location:
     !! cache lookup, previous-element Newton, validation, element/global
     !! search, cache update.
     real(kind=dp) :: t_pe(5) = 0.0_dp
   contains
     procedure, pass(this) :: init => lpt_migrate_init
     procedure, pass(this) :: free => lpt_migrate_free
     procedure, pass(this) :: initialize_particle_distribution
     procedure, pass(this) :: migrate_particles
     procedure, private, pass(this) :: distribute_particles_evenly
     procedure, private, pass(this) :: distribute_particle_ids
     procedure, private, pass(this) :: distribute_particle_scalar
     procedure, private, pass(this) :: localize_global_interpolation
     procedure, private, pass(this) :: locate_prev_element_first
     procedure, private, pass(this) :: update_cache
     procedure, pass(this) :: invalidate_cache
  end type lpt_migrate_t

contains

  !> Initialise particle migration settings.
  !! @param lag_len Number of lagged RHS levels carried by particles.
  !! @param strategy Optional migration strategy identifier.
  !! @param local_first Optional, use local-first particle location for the
  !! owner strategy (default true).
  subroutine lpt_migrate_init(this, lag_len, strategy, local_first)
    class(lpt_migrate_t), intent(inout) :: this
    integer, intent(in) :: lag_len
    integer, intent(in), optional :: strategy
    logical, intent(in), optional :: local_first

    this%lag_len = lag_len
    this%strategy = LPT_MIGRATE_TO_OWNER
    if (present(strategy)) this%strategy = strategy
    this%local_first = .true.
    if (present(local_first)) this%local_first = local_first
    this%max_sweeps = 0
    call this%invalidate_cache()
  end subroutine lpt_migrate_init

  !> Drop the previous-element cache (e.g. after a restart or a change of
  !! the mesh). Particles without a cache entry use the element search.
  subroutine invalidate_cache(this)
    class(lpt_migrate_t), intent(inout) :: this
    if (allocated(this%cache_el)) deallocate(this%cache_el)
    if (allocated(this%cache_ids)) deallocate(this%cache_ids)
    if (allocated(this%cache_rst)) deallocate(this%cache_rst)
  end subroutine invalidate_cache

  !> Reset migration settings to defaults.
  subroutine lpt_migrate_free(this)
    class(lpt_migrate_t), intent(inout) :: this

    this%lag_len = 0
    this%strategy = LPT_MIGRATE_TO_OWNER
    this%local_first = .true.
    this%max_sweeps = 0
    call this%invalidate_cache()
  end subroutine lpt_migrate_free

  !> Build an even rank distribution from the root-rank particle count.
  !! @param n_root Number of particles available on rank 0.
  !! @param counts Number of particles assigned to each rank.
  !! @param offsets Particle offsets into the root-rank arrays.
  !! @param n_local Number of particles assigned to this rank.
  subroutine build_even_particle_distribution(n_root, counts, offsets, n_local)
    integer, intent(in) :: n_root
    integer, allocatable, intent(out) :: counts(:)
    integer, allocatable, intent(out) :: offsets(:)
    integer, intent(out) :: n_local
    integer :: n_total
    integer :: rank
    integer :: ierr

    n_total = n_root
    call MPI_Bcast(n_total, 1, MPI_INTEGER, 0, NEKO_COMM, ierr)

    allocate(counts(0:pe_size - 1))
    allocate(offsets(0:pe_size - 1))
    do rank = 0, pe_size - 1
       counts(rank) = n_total / pe_size
       if (rank .lt. mod(n_total, pe_size)) counts(rank) = counts(rank) + 1
    end do

    offsets(0) = 0
    do rank = 1, pe_size - 1
       offsets(rank) = offsets(rank - 1) + counts(rank - 1)
    end do
    n_local = counts(pe_rank)
  end subroutine build_even_particle_distribution

  !> Apply the initial particle distribution required by the strategy.
  !! @param inertia Whether particles carry inertial state.
  !! @param particles Particle storage to distribute.
  subroutine initialize_particle_distribution(this, inertia, particles)
    class(lpt_migrate_t), intent(inout) :: this
    logical, intent(in) :: inertia
    type(particles_t), intent(inout) :: particles

    if (this%strategy .eq. LPT_MIGRATE_NONE) then
       call this%distribute_particles_evenly(inertia, particles)
    end if
  end subroutine initialize_particle_distribution

  !> Update particle ownership according to the selected migration strategy.
  !! @param global_interp Interpolation object used to locate particle owners.
  !! @param periodic_bc Periodic wrapper applied before ownership lookup.
  !! @param inertia Whether particles carry inertial state.
  !! @param particles Particle storage to migrate.
  subroutine migrate_particles(this, global_interp, periodic_bc, inertia, &
       particles)
    class(lpt_migrate_t), intent(inout) :: this
    type(global_interpolation_t), intent(inout) :: global_interp
    type(lpt_periodic_bc_t), intent(inout) :: periodic_bc
    logical, intent(in) :: inertia
    type(particles_t), intent(inout) :: particles

    type(lpt_migration_plan_t) :: plan
    integer :: ierr
    integer :: rank
    logical :: migration_needed
    integer :: counts(5)
    integer :: pe_counts(6)
    integer :: all_counts(11)
    integer :: last_sweeps
    real(kind=dp) :: t0
    character(len=256) :: log_buf

    associate( &
         x => particles%x, y => particles%y, z => particles%z, &
         u => particles%u, v => particles%v, w => particles%w, &
         acc_x => particles%acc_x, acc_y => particles%acc_y, &
         acc_z => particles%acc_z, d => particles%d, rho => particles%rho, &
         u_lag => particles%u_lag, v_lag => particles%v_lag, &
         w_lag => particles%w_lag, u_laglag => particles%u_laglag, &
         v_laglag => particles%v_laglag, w_laglag => particles%w_laglag, &
         acc_xlag => particles%acc_xlag, acc_ylag => particles%acc_ylag, &
         acc_zlag => particles%acc_zlag, acc_xlaglag => particles%acc_xlaglag, &
         acc_ylaglag => particles%acc_ylaglag, &
         acc_zlaglag => particles%acc_zlaglag, n => particles%n, &
         n_global => particles%n_global)

      if (inertia) then
         call periodic_bc%wrap(x, y, z, n, u, v, w, u_lag, &
              v_lag, w_lag, u_laglag, v_laglag, w_laglag, &
              acc_xlag, acc_ylag, acc_zlag, acc_xlaglag, &
              acc_ylaglag, acc_zlaglag)
      else
         call periodic_bc%wrap(x, y, z, n, u, v, w, u_lag, &
              v_lag, w_lag, u_laglag, v_laglag, w_laglag)
      end if
      if (this%strategy .eq. LPT_MIGRATE_NONE) then
         call global_interp%find_points(x%x, y%x, z%x, n)
         call MPI_Allreduce(n, n_global, 1, MPI_INTEGER, MPI_SUM, NEKO_COMM, &
              ierr)
         return
      end if

      ! Particles are expected to stay on their owning rank between steps,
      ! so locate them locally first. The resulting rank maps follow the
      ! same contract as find_points.
      call profiler_start_region('LPT_locate_particles')
      pe_counts = 0
      last_sweeps = -1
      if (this%local_first) then
         call this%locate_prev_element_first(global_interp, particles, &
              pe_counts, last_sweeps)
      else if (this%local_first) then
         call global_interp%find_points_local_first(x%x, y%x, z%x, n)
      else
         call global_interp%find_points(x%x, y%x, z%x, n)
      end if
      call profiler_end_region('LPT_locate_particles')

      t0 = MPI_Wtime()
      migration_needed = .false.
      do rank = 0, global_interp%pe_size - 1
         if (rank .ne. pe_rank) then
            migration_needed = migration_needed .or. &
                 global_interp%n_points_pe(rank) .gt. 0
            migration_needed = migration_needed .or. &
                 global_interp%n_points_pe_local(rank) .gt. 0
         end if
      end do

      ! counts: n, retained, outgoing, incoming, lost (not found anywhere)
      if (.not. migration_needed .and. &
           global_interp%n_points_local .eq. n) then
         ! Nothing enters or leaves this rank and the local point order is
         ! the input order: particle arrays are left untouched.
         counts = [n, n, 0, 0, 0]
         call this%localize_global_interpolation(global_interp, n)
         call this%update_cache(global_interp, particles)
      else
         ! Only this rank and its partners take this branch; the exchange
         ! is point-to-point between them.
         call profiler_start_region('LPT_migrate')
         call plan%init(global_interp, n)
         call plan%migrate_ids(particles%ids)
         call plan%migrate_vector(x)
         call plan%migrate_vector(y)
         call plan%migrate_vector(z)
         call plan%migrate_vector(u_lag)
         call plan%migrate_vector(v_lag)
         call plan%migrate_vector(w_lag)
         call plan%migrate_vector(u_laglag)
         call plan%migrate_vector(v_laglag)
         call plan%migrate_vector(w_laglag)
         if (inertia) then
            call plan%migrate_vector(u)
            call plan%migrate_vector(v)
            call plan%migrate_vector(w)
            call plan%migrate_vector(acc_x)
            call plan%migrate_vector(acc_y)
            call plan%migrate_vector(acc_z)
            call plan%migrate_vector(d)
            call plan%migrate_vector(rho)
            call plan%migrate_vector(acc_xlag)
            call plan%migrate_vector(acc_ylag)
            call plan%migrate_vector(acc_zlag)
            call plan%migrate_vector(acc_xlaglag)
            call plan%migrate_vector(acc_ylaglag)
            call plan%migrate_vector(acc_zlaglag)
         end if
         call plan%finish()
         counts = [plan%n_old, plan%n_ret, plan%n_out, plan%n_in, &
              plan%n_old - plan%n_ret - plan%n_out]
         n = plan%n_new
         call this%localize_global_interpolation(global_interp, n)
         call profiler_end_region('LPT_migrate')
         call this%update_cache(global_interp, particles)
      end if

      ! One collective for the global particle count and the diagnostics
      all_counts(1:5) = counts
      all_counts(6:11) = pe_counts
      call MPI_Allreduce(MPI_IN_PLACE, all_counts, 11, MPI_INTEGER, &
           MPI_SUM, NEKO_COMM, ierr)
      counts = all_counts(1:5)
      pe_counts = all_counts(6:11)
      n_global = counts(1) - counts(5)
      if (this%local_first) then
         write(log_buf, '(A,I0,A,I0,A,F7.3,A)') &
              'LPT previous element: tried ', pe_counts(2), ', located ', &
              pe_counts(3), ' (', 100.0_dp * real(pe_counts(3), dp) / &
              real(max(1, pe_counts(1)), dp), ' % of all)'
         call neko_log%message(log_buf)
         write(log_buf, '(A,I0,A,I0,A,I0)') &
              'LPT Newton solves: previous element warm ', pe_counts(5), &
              ', cold ', pe_counts(2) - pe_counts(5), &
              ', element search (cold) ', pe_counts(4)
         call neko_log%message(log_buf)
         write(log_buf, '(A,I0,A,I0,A,F7.3,A,I0)') &
              'LPT warm start: located ', pe_counts(6), ' of ', &
              pe_counts(5), ' (', 100.0_dp * real(pe_counts(6), dp) / &
              real(max(1, pe_counts(5)), dp), ' %), failures ', &
              pe_counts(5) - pe_counts(6)
         call neko_log%message(log_buf)
         ! Device solves iterate until every point has converged: the sweep
         ! count is the largest per-point iteration count (-1: CPU, where
         ! iterations are not counted).
         write(log_buf, '(A,I0,A,I0)') &
              'LPT previous-element Newton sweeps (rank 0): ', last_sweeps, &
              ', max so far ', this%max_sweeps
         call neko_log%message(log_buf)
         write(log_buf, '(A,5(1X,E10.3))') 'LPT prev-element times (s): ' // &
              'lookup/newton/validate/search/cache', this%t_pe
         call neko_log%message(log_buf)
      end if
      write(log_buf, '(A,I0,A,I0,A,I0,A,I0)') 'LPT migration: retained ', &
           counts(2), ', out ', counts(3), ', in ', counts(4), &
           ', lost ', counts(5)
      call neko_log%message(log_buf)
      write(log_buf, '(A,4(1X,E11.4))') &
           ' t pack/comm/merge/tot (s):', plan%t_pack, plan%t_comm, &
           plan%t_merge, MPI_Wtime() - t0
      call neko_log%message(log_buf)
      call plan%free()

    end associate

  end subroutine migrate_particles

  !> Distribute particles from rank 0 evenly across all ranks.
  !! @param inertia Whether particles carry inertial state.
  !! @param particles Particle storage to redistribute.
  subroutine distribute_particles_evenly(this, inertia, particles)
    class(lpt_migrate_t), intent(inout) :: this
    logical, intent(in) :: inertia
    type(particles_t), intent(inout) :: particles

    integer, allocatable :: ids_local(:)
    type(vector_t), pointer :: x_local, y_local, z_local
    type(vector_t), pointer :: u_lag_local, v_lag_local, w_lag_local
    type(vector_t), pointer :: u_laglag_local, v_laglag_local, w_laglag_local
    type(vector_t), pointer :: u_local, v_local, w_local
    type(vector_t), pointer :: acc_xlocal, acc_ylocal, acc_zlocal
    type(vector_t), pointer :: d_local, rho_local
    type(vector_t), pointer :: acc_xlag_local, acc_ylag_local, acc_zlag_local
    type(vector_t), pointer :: acc_xlaglag_local, &
         acc_ylaglag_local, acc_zlaglag_local
    integer, allocatable :: counts(:)
    integer, allocatable :: offsets(:)
    integer :: n_local
    integer :: ind_basic(9), ind_inertia(14)

    associate( &
         x => particles%x, y => particles%y, z => particles%z, &
         u => particles%u, v => particles%v, w => particles%w, &
         acc_x => particles%acc_x, acc_y => particles%acc_y, &
         acc_z => particles%acc_z, d => particles%d, rho => particles%rho, &
         u_lag => particles%u_lag, v_lag => particles%v_lag, &
         w_lag => particles%w_lag, u_laglag => particles%u_laglag, &
         v_laglag => particles%v_laglag, w_laglag => particles%w_laglag, &
         acc_xlag => particles%acc_xlag, acc_ylag => particles%acc_ylag, &
         acc_zlag => particles%acc_zlag, acc_xlaglag => particles%acc_xlaglag, &
         acc_ylaglag => particles%acc_ylaglag, &
         acc_zlaglag => particles%acc_zlaglag, n => particles%n)

      call build_even_particle_distribution(n, counts, offsets, n_local)

      allocate(ids_local(n_local))
      call neko_scratch_registry%request_vector(x_local, ind_basic(1), &
           n_local, .false.)
      call neko_scratch_registry%request_vector(y_local, ind_basic(2), &
           n_local, .false.)
      call neko_scratch_registry%request_vector(z_local, ind_basic(3), &
           n_local, .false.)
      call neko_scratch_registry%request_vector(u_lag_local, ind_basic(4), &
           n_local, .false.)
      call neko_scratch_registry%request_vector(v_lag_local, ind_basic(5), &
           n_local, .false.)
      call neko_scratch_registry%request_vector(w_lag_local, ind_basic(6), &
           n_local, .false.)
      call neko_scratch_registry%request_vector(u_laglag_local, ind_basic(7), &
           n_local, .false.)
      call neko_scratch_registry%request_vector(v_laglag_local, ind_basic(8), &
           n_local, .false.)
      call neko_scratch_registry%request_vector(w_laglag_local, ind_basic(9), &
           n_local, .false.)
      if (inertia) then
         call neko_scratch_registry%request_vector(u_local, ind_inertia(1), &
              n_local, .false.)
         call neko_scratch_registry%request_vector(v_local, ind_inertia(2), &
              n_local, .false.)
         call neko_scratch_registry%request_vector(w_local, ind_inertia(3), &
              n_local, .false.)
         call neko_scratch_registry%request_vector(acc_xlocal, ind_inertia(4), &
              n_local, .false.)
         call neko_scratch_registry%request_vector(acc_ylocal, ind_inertia(5), &
              n_local, .false.)
         call neko_scratch_registry%request_vector(acc_zlocal, ind_inertia(6), &
              n_local, .false.)
         call neko_scratch_registry%request_vector(d_local, ind_inertia(7), &
              n_local, .false.)
         call neko_scratch_registry%request_vector(rho_local, ind_inertia(8), &
              n_local, .false.)
         call neko_scratch_registry%request_vector(acc_xlag_local, &
              ind_inertia(9), n_local, .false.)
         call neko_scratch_registry%request_vector(acc_ylag_local, &
              ind_inertia(10), n_local, .false.)
         call neko_scratch_registry%request_vector(acc_zlag_local, &
              ind_inertia(11), n_local, .false.)
         call neko_scratch_registry%request_vector(acc_xlaglag_local, &
              ind_inertia(12), n_local, .false.)
         call neko_scratch_registry%request_vector(acc_ylaglag_local, &
              ind_inertia(13), n_local, .false.)
         call neko_scratch_registry%request_vector(acc_zlaglag_local, &
              ind_inertia(14), n_local, .false.)
      end if

      call this%distribute_particle_ids(particles%ids, counts, offsets, n_local, &
           ids_local)
      call this%distribute_particle_scalar(x, counts, offsets, n_local, x_local)
      call this%distribute_particle_scalar(y, counts, offsets, n_local, y_local)
      call this%distribute_particle_scalar(z, counts, offsets, n_local, z_local)
      call this%distribute_particle_scalar(u_lag, counts, offsets, n_local, &
           u_lag_local)
      call this%distribute_particle_scalar(v_lag, counts, offsets, n_local, &
           v_lag_local)
      call this%distribute_particle_scalar(w_lag, counts, offsets, n_local, &
           w_lag_local)
      call this%distribute_particle_scalar(u_laglag, counts, offsets, n_local, &
           u_laglag_local)
      call this%distribute_particle_scalar(v_laglag, counts, offsets, n_local, &
           v_laglag_local)
      call this%distribute_particle_scalar(w_laglag, counts, offsets, n_local, &
           w_laglag_local)
      if (inertia) then
         call this%distribute_particle_scalar(u, counts, offsets, n_local, &
              u_local)
         call this%distribute_particle_scalar(v, counts, offsets, n_local, &
              v_local)
         call this%distribute_particle_scalar(w, counts, offsets, n_local, &
              w_local)
         call this%distribute_particle_scalar(acc_x, counts, offsets, n_local, &
              acc_xlocal)
         call this%distribute_particle_scalar(acc_y, counts, offsets, n_local, &
              acc_ylocal)
         call this%distribute_particle_scalar(acc_z, counts, offsets, n_local, &
              acc_zlocal)
         call this%distribute_particle_scalar(d, counts, offsets, n_local, &
              d_local)
         call this%distribute_particle_scalar(rho, counts, offsets, n_local, &
              rho_local)
         call this%distribute_particle_scalar(acc_xlag, counts, offsets, &
              n_local, acc_xlag_local)
         call this%distribute_particle_scalar(acc_ylag, counts, offsets, &
              n_local, acc_ylag_local)
         call this%distribute_particle_scalar(acc_zlag, counts, offsets, &
              n_local, acc_zlag_local)
         call this%distribute_particle_scalar(acc_xlaglag, counts, offsets, &
              n_local, acc_xlaglag_local)
         call this%distribute_particle_scalar(acc_ylaglag, counts, offsets, &
              n_local, acc_ylaglag_local)
         call this%distribute_particle_scalar(acc_zlaglag, counts, offsets, &
              n_local, acc_zlaglag_local)
      end if

      n = n_local
      x = x_local
      y = y_local
      z = z_local
      call move_alloc(ids_local, particles%ids)
      u_lag = u_lag_local
      v_lag = v_lag_local
      w_lag = w_lag_local
      u_laglag = u_laglag_local
      v_laglag = v_laglag_local
      w_laglag = w_laglag_local
      if (inertia) then
         u = u_local
         v = v_local
         w = w_local
         acc_x = acc_xlocal
         acc_y = acc_ylocal
         acc_z = acc_zlocal
         d = d_local
         rho = rho_local
         acc_xlag = acc_xlag_local
         acc_ylag = acc_ylag_local
         acc_zlag = acc_zlag_local
         acc_xlaglag = acc_xlaglag_local
         acc_ylaglag = acc_ylaglag_local
         acc_zlaglag = acc_zlaglag_local
      end if

      if (allocated(ids_local)) deallocate(ids_local)
      call neko_scratch_registry%relinquish(ind_basic)
      if (inertia) call neko_scratch_registry%relinquish(ind_inertia)

      deallocate(counts)
      deallocate(offsets)

    end associate

  end subroutine distribute_particles_evenly

  !> Scatter particle ids from rank 0 to the current rank.
  !! @param ids_old Root-rank particle ids.
  !! @param counts Number of ids assigned to each rank.
  !! @param offsets Offsets into `ids_old`.
  !! @param n_local Number of ids received by this rank.
  !! @param ids_local Local particle ids.
  subroutine distribute_particle_ids(this, ids_old, counts, offsets, n_local, &
       ids_local)
    class(lpt_migrate_t), intent(inout) :: this
    integer, allocatable, intent(in) :: ids_old(:)
    integer, intent(in) :: counts(0:)
    integer, intent(in) :: offsets(0:)
    integer, intent(in) :: n_local
    integer, allocatable, intent(inout) :: ids_local(:)
    integer, allocatable :: counts_i(:)
    integer, allocatable :: offsets_i(:)
    integer :: ierr

    allocate(counts_i(0:pe_size - 1))
    allocate(offsets_i(0:pe_size - 1))
    counts_i = counts
    offsets_i = offsets
    call MPI_Scatterv(ids_old, counts_i, offsets_i, MPI_INTEGER, ids_local, &
         n_local, MPI_INTEGER, 0, NEKO_COMM, ierr)
    deallocate(counts_i)
    deallocate(offsets_i)
  end subroutine distribute_particle_ids

  !> Scatter one particle scalar field from rank 0 to the current rank.
  !! @param scalar_old Root-rank scalar values.
  !! @param counts Number of values assigned to each rank.
  !! @param offsets Offsets into `scalar_old`.
  !! @param n_local Number of values received by this rank.
  !! @param scalar_local Local scalar values.
  subroutine distribute_particle_scalar(this, scalar_old, counts, offsets, &
       n_local, scalar_local)
    class(lpt_migrate_t), intent(inout) :: this
    type(vector_t), intent(inout) :: scalar_old
    integer, intent(in) :: counts(0:)
    integer, intent(in) :: offsets(0:)
    integer, intent(in) :: n_local
    type(vector_t), intent(inout) :: scalar_local
    integer, allocatable :: counts_r(:)
    integer, allocatable :: offsets_r(:)
    integer :: ierr

    allocate(counts_r(0:pe_size - 1))
    allocate(offsets_r(0:pe_size - 1))
    counts_r = counts
    offsets_r = offsets
    call scalar_old%copy_from(DEVICE_TO_HOST, .true.)
    call MPI_Scatterv(scalar_old%x, counts_r, offsets_r, MPI_REAL_PRECISION, &
         scalar_local%x, n_local, MPI_REAL_PRECISION, 0, NEKO_COMM, ierr)
    call scalar_local%copy_from(HOST_TO_DEVICE, .true.)
    deallocate(counts_r)
    deallocate(offsets_r)
  end subroutine distribute_particle_scalar

  !> Previous-element-first particle location (G1b).
  !! 1. Cache lookup: particles whose cached id matches get their cached
  !!    element as a guess (a local element of this rank by construction).
  !! 2. One batched Newton solve per guessed particle in that element
  !!    (find_points_in_elements); accepted only if the particle lies inside
  !!    the element.
  !! 3. The remaining particles go through the local-first element search,
  !!    and the global search if needed.
  !! @param pe_counts On return: particles, guesses, located in the previous
  !! element, Newton solves of the element search (rank-local).
  subroutine locate_prev_element_first(this, gi, particles, pe_counts, &
       sweeps)
    class(lpt_migrate_t), intent(inout) :: this
    type(global_interpolation_t), intent(inout) :: gi
    type(particles_t), intent(inout) :: particles
    integer, intent(out) :: pe_counts(6)
    integer, intent(out) :: sweeps
    real(kind=rp), allocatable :: rst_guess(:,:)
    logical, allocatable :: warm(:)
    real(kind=xp) :: lim
    integer, allocatable :: guess_idx(:), el_known(:), el_g(:)
    real(kind=rp), allocatable :: xg(:), yg(:), zg(:)
    real(kind=rp), allocatable :: rst_g(:,:), res_g(:,:)
    real(kind=rp), allocatable :: rst_known(:,:), res_known(:,:)
    logical, allocatable :: known(:), located(:)
    integer :: i, k, m, n, n_solves
    real(kind=dp) :: t0, t1, t2, t3

    n = particles%n
    t0 = MPI_Wtime()

    ! 1. Cache lookup and compaction of the guessed particles
    call profiler_start_region('LPT_cache_lookup')
    m = 0
    if (allocated(this%cache_ids)) then
       do i = 1, min(n, size(this%cache_ids))
          if (cache_ok(i)) m = m + 1
       end do
    end if
    allocate(guess_idx(m), el_g(m), xg(m), yg(m), zg(m))
    allocate(rst_guess(3, m), warm(m))
    lim = 1.0_xp + gi%padding
    k = 0
    if (m .gt. 0) then
       do i = 1, min(n, size(this%cache_ids))
          if (cache_ok(i)) then
             k = k + 1
             guess_idx(k) = i
             el_g(k) = this%cache_el(i)
             xg(k) = particles%x%x(i)
             yg(k) = particles%y%x(i)
             zg(k) = particles%z%x(i)
             ! Warm start from the cached (previously accepted) reference
             ! coordinates; a non-finite or out-of-range cached value starts
             ! from the element centre instead (NaN fails the test).
             warm(k) = .false.
             if (allocated(this%cache_rst)) then
                warm(k) = abs(this%cache_rst(1, i)) .le. lim .and. &
                     abs(this%cache_rst(2, i)) .le. lim .and. &
                     abs(this%cache_rst(3, i)) .le. lim
             end if
             if (warm(k)) then
                rst_guess(:, k) = this%cache_rst(:, i)
             else
                rst_guess(:, k) = 0.0_rp
             end if
          end if
       end do
    end if
    call profiler_end_region('LPT_cache_lookup')
    t1 = MPI_Wtime()

    ! 2. Newton iteration in the previous elements (batched)
    call profiler_start_region('LPT_prev_el_newton')
    allocate(rst_g(3, m), res_g(3, m), located(m))
    ! Warm start from the previous reference coordinates (cold guesses,
    ! rst = 0, for invalid cache values)
    call gi%find_points_in_elements(xg, yg, zg, m, el_g, rst_g, res_g, &
         located, rst_guess)
    sweeps = -1
    if (m .gt. 0) sweeps = gi%rst_finder%n_sweeps
    this%max_sweeps = max(this%max_sweeps, sweeps)
    call profiler_end_region('LPT_prev_el_newton')
    t2 = MPI_Wtime()

    ! Scatter the accepted locations into the input ordering
    call profiler_start_region('LPT_prev_el_validate')
    allocate(known(n), el_known(n), rst_known(3, n), res_known(3, n))
    known = .false.
    do k = 1, m
       if (located(k)) then
          i = guess_idx(k)
          known(i) = .true.
          el_known(i) = el_g(k)
          rst_known(:, i) = rst_g(:, k)
          res_known(:, i) = res_g(:, k)
       end if
    end do
    pe_counts(1) = n
    pe_counts(2) = m
    pe_counts(3) = count(located)
    pe_counts(5) = count(warm)
    pe_counts(6) = count(warm .and. located)
    call profiler_end_region('LPT_prev_el_validate')
    deallocate(guess_idx, el_g, xg, yg, zg, rst_g, res_g, located)
    deallocate(rst_guess, warm)
    t3 = MPI_Wtime()

    ! 3. Element search (and global search) for the remaining particles
    call profiler_start_region('LPT_locate_fallback')
    call gi%find_points_local_first(particles%x%x, particles%y%x, &
         particles%z%x, n, known, el_known, rst_known, res_known, n_solves)
    call profiler_end_region('LPT_locate_fallback')
    pe_counts(4) = n_solves
    deallocate(known, el_known, rst_known, res_known)
    this%t_pe(1:4) = [t1 - t0, t2 - t1, t3 - t2, MPI_Wtime() - t3]

  contains

    !> Cache entry i belongs to the particle at position i and is a valid
    !! local element index.
    logical function cache_ok(i)
      integer, intent(in) :: i
      cache_ok = this%cache_ids(i) .eq. particles%ids(i) .and. &
           this%cache_el(i) .ge. 0 .and. this%cache_el(i) .lt. gi%nelv
    end function cache_ok

  end subroutine locate_prev_element_first

  !> Store the final local elements of the particles (local order equals
  !! particle order after migration) as the previous-element cache.
  subroutine update_cache(this, gi, particles)
    class(lpt_migrate_t), intent(inout) :: this
    type(global_interpolation_t), intent(inout) :: gi
    type(particles_t), intent(inout) :: particles
    integer :: n

    real(kind=dp) :: t0

    if (.not. this%local_first) return
    t0 = MPI_Wtime()
    call profiler_start_region('LPT_cache_update')
    n = particles%n
    if (allocated(this%cache_el)) then
       if (size(this%cache_el) .ne. n) deallocate(this%cache_el)
    end if
    if (allocated(this%cache_ids)) then
       if (size(this%cache_ids) .ne. n) deallocate(this%cache_ids)
    end if
    if (allocated(this%cache_rst)) then
       if (size(this%cache_rst, 2) .ne. n) deallocate(this%cache_rst)
    end if
    if (.not. allocated(this%cache_el)) allocate(this%cache_el(n))
    if (.not. allocated(this%cache_ids)) allocate(this%cache_ids(n))
    if (.not. allocated(this%cache_rst)) allocate(this%cache_rst(3, n))
    if (n .gt. 0) then
       ! Final accepted locations on this rank, in particle order
       this%cache_el = gi%el_owner0_local(1:n)
       this%cache_ids = particles%ids(1:n)
       this%cache_rst = gi%rst_local(:, 1:n)
    end if
    call profiler_end_region('LPT_cache_update')
    this%t_pe(5) = MPI_Wtime() - t0
  end subroutine update_cache

  !> Mark interpolation data as local after migration has completed.
  !! @param global_interp Interpolation object to update.
  !! @param n_local Number of local particles.
  subroutine localize_global_interpolation(this, global_interp, n_local)
    class(lpt_migrate_t), intent(inout) :: this
    type(global_interpolation_t), intent(inout) :: global_interp
    integer, intent(in) :: n_local

    global_interp%n_points = n_local
    ! The point search already set up temp_local and the local interpolator
    ! for rst_local(:, 1:n_points_local), which is exactly the migrated
    ! particle set. Only rebuild them (weights, host-device copy) if the
    ! sizes do not match.
    if (global_interp%n_points_local .ne. n_local) then
       global_interp%n_points_local = n_local
       call global_interp%temp_local%init(n_local)
       call global_interp%local_interp%init(global_interp%Xh, &
            global_interp%rst_local, n_local)
    end if
    global_interp%all_points_local = .true.
  end subroutine localize_global_interpolation

  !> Build the redistribution plan from the rank maps of the last point
  !! search (points_at_pe, n_points_pe, n_points_pe_local, offsets).
  !! No collective communication.
  !! @param gi Interpolation object after find_points(_local_first).
  !! @param n_old Number of particles on this rank before migration.
  subroutine plan_init(this, gi, n_old)
    class(lpt_migration_plan_t), intent(inout) :: this
    type(global_interpolation_t), intent(inout) :: gi
    integer, intent(in) :: n_old
    type(stack_i4_t) :: send_pe, recv_pe
    integer, pointer :: ids(:)
    integer :: me, r, j, k, off

    call this%free()
    me = gi%pe_rank
    this%n_old = n_old
    this%n_new = gi%n_points_local
    this%n_ret = gi%n_points_pe(me)
    this%n_out = sum(gi%n_points_pe) - this%n_ret
    this%n_in = this%n_new - this%n_ret

    allocate(this%src_ret(0:this%n_ret), this%dst_ret(0:this%n_ret))
    allocate(this%src_out(0:this%n_out), this%dst_in(0:this%n_in))
    this%src_ret(0) = this%n_ret
    this%dst_ret(0) = this%n_ret
    this%src_out(0) = this%n_out
    this%dst_in(0) = this%n_in

    ! Retained: ascending old index -> contiguous block in the new order
    off = gi%n_points_offset_pe_local(me)
    if (this%n_ret .gt. 0) then
       ids => gi%points_at_pe(me)%array()
       do k = 1, this%n_ret
          this%src_ret(k) = ids(k)
          this%dst_ret(k) = off + k
       end do
    end if

    call send_pe%init()
    call recv_pe%init()
    call this%comm%init_dofs(gi%pe_size)
    ! Outgoing: packed by destination rank
    k = 0
    do r = 0, gi%pe_size - 1
       if (r .eq. me .or. gi%n_points_pe(r) .eq. 0) cycle
       call send_pe%push(r)
       ids => gi%points_at_pe(r)%array()
       do j = 1, gi%n_points_pe(r)
          k = k + 1
          this%src_out(k) = ids(j)
          call this%comm%send_dof(r)%push(k)
       end do
    end do
    ! Incoming: packed by source rank, placed at that rank's local offset
    k = 0
    do r = 0, gi%pe_size - 1
       if (r .eq. me .or. gi%n_points_pe_local(r) .eq. 0) cycle
       call recv_pe%push(r)
       do j = 1, gi%n_points_pe_local(r)
          k = k + 1
          this%dst_in(k) = gi%n_points_offset_pe_local(r) + j
          call this%comm%recv_dof(r)%push(k)
       end do
    end do
    call this%comm%init(send_pe, recv_pe, gi%comm)
    this%comm_init = .true.
    call send_pe%free()
    call recv_pe%free()

    ! Staging vectors (fully overwritten before use; vector_t offers no
    ! public allocation without initialisation)
    call this%st_ret%init(max(1, this%n_ret))
    call this%st_out%init(max(1, this%n_out))
    call this%st_in%init(max(1, this%n_in))

    if (NEKO_BCKND_DEVICE .eq. 1) then
       call plan_map_list(this%src_ret, this%src_ret_d)
       call plan_map_list(this%dst_ret, this%dst_ret_d)
       call plan_map_list(this%src_out, this%src_out_d)
       call plan_map_list(this%dst_in, this%dst_in_d)
    end if
  end subroutine plan_init

  !> Map an index list to the device and copy it there.
  subroutine plan_map_list(list, list_d)
    integer, allocatable, intent(inout) :: list(:)
    type(c_ptr), intent(inout) :: list_d
    call device_map(list, list_d, size(list))
    call device_memcpy(list, list_d, size(list), HOST_TO_DEVICE, &
         sync = .false.)
  end subroutine plan_map_list

  !> Redistribute one particle property according to the plan.
  !! Retained values stay on the device (masked gather/scatter); only
  !! outgoing values are copied to the host and only incoming values are
  !! copied to the device. The vector is resized only if the particle count
  !! changes.
  subroutine plan_migrate_vector(this, v)
    class(lpt_migration_plan_t), intent(inout) :: this
    type(vector_t), intent(inout) :: v
    real(kind=dp) :: t0, t1, t2
    integer :: k

    t0 = MPI_Wtime()
    ! Pack: outgoing and retained values into the staging vectors
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_masked_gather_copy_0(this%st_out%x_d, v%x_d, &
            this%src_out_d, this%n_old, this%n_out)
       call device_masked_gather_copy_0(this%st_ret%x_d, v%x_d, &
            this%src_ret_d, this%n_old, this%n_ret)
       if (this%n_out .gt. 0) then
          call device_memcpy(this%st_out%x, this%st_out%x_d, this%n_out, &
               DEVICE_TO_HOST, sync = .false.)
       end if
       ! Also orders all previous device work on the staging vectors
       ! before the host writes to st_in below.
       call device_sync()
    else
       do k = 1, this%n_out
          this%st_out%x(k) = v%x(this%src_out(k))
       end do
       do k = 1, this%n_ret
          this%st_ret%x(k) = v%x(this%src_ret(k))
       end do
    end if
    t1 = MPI_Wtime()

    ! Exchange outgoing/incoming values (point-to-point, partners only)
    call this%comm%sendrecv(this%st_out%x, this%st_in%x, &
         max(1, this%n_out), max(1, this%n_in))
    t2 = MPI_Wtime()

    ! Merge: resize if needed, then place retained and incoming values
    if (v%size() .ne. this%n_new) call v%init(this%n_new)
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_masked_scatter_copy_0(v%x_d, this%st_ret%x_d, &
            this%dst_ret_d, this%n_new, this%n_ret)
       if (this%n_in .gt. 0) then
          call device_memcpy(this%st_in%x, this%st_in%x_d, this%n_in, &
               HOST_TO_DEVICE, sync = .false.)
       end if
       call device_masked_scatter_copy_0(v%x_d, this%st_in%x_d, &
            this%dst_in_d, this%n_new, this%n_in)
    else
       do k = 1, this%n_ret
          v%x(this%dst_ret(k)) = this%st_ret%x(k)
       end do
       do k = 1, this%n_in
          v%x(this%dst_in(k)) = this%st_in%x(k)
       end do
    end if

    this%t_pack = this%t_pack + (t1 - t0)
    this%t_comm = this%t_comm + (t2 - t1)
    this%t_merge = this%t_merge + (MPI_Wtime() - t2)
  end subroutine plan_migrate_vector

  !> Redistribute the particle ids (host only) according to the plan.
  !! Ids are exchanged as reals, as in the original implementation.
  subroutine plan_migrate_ids(this, ids)
    class(lpt_migration_plan_t), intent(inout) :: this
    integer, allocatable, intent(inout) :: ids(:)
    integer, allocatable :: new_ids(:)
    real(kind=rp), allocatable :: sbuf(:), rbuf(:)
    real(kind=dp) :: t0, t1, t2
    integer :: k

    t0 = MPI_Wtime()
    allocate(new_ids(this%n_new), sbuf(max(1, this%n_out)), &
         rbuf(max(1, this%n_in)))
    do k = 1, this%n_out
       sbuf(k) = real(ids(this%src_out(k)), rp)
    end do
    do k = 1, this%n_ret
       new_ids(this%dst_ret(k)) = ids(this%src_ret(k))
    end do
    t1 = MPI_Wtime()
    call this%comm%sendrecv(sbuf, rbuf, max(1, this%n_out), &
         max(1, this%n_in))
    t2 = MPI_Wtime()
    do k = 1, this%n_in
       new_ids(this%dst_in(k)) = nint(rbuf(k))
    end do
    call move_alloc(new_ids, ids)
    this%t_pack = this%t_pack + (t1 - t0)
    this%t_comm = this%t_comm + (t2 - t1)
    this%t_merge = this%t_merge + (MPI_Wtime() - t2)
  end subroutine plan_migrate_ids

  !> Wait for the outstanding device work of the merge step.
  subroutine plan_finish(this)
    class(lpt_migration_plan_t), intent(inout) :: this
    real(kind=dp) :: t0
    t0 = MPI_Wtime()
    if (NEKO_BCKND_DEVICE .eq. 1) call device_sync()
    this%t_merge = this%t_merge + (MPI_Wtime() - t0)
  end subroutine plan_finish

  !> Release the plan.
  subroutine plan_free(this)
    class(lpt_migration_plan_t), intent(inout) :: this

    if (NEKO_BCKND_DEVICE .eq. 1 .and. allocated(this%src_ret)) then
       call device_sync()
       call device_unmap(this%src_ret, this%src_ret_d)
       call device_unmap(this%dst_ret, this%dst_ret_d)
       call device_unmap(this%src_out, this%src_out_d)
       call device_unmap(this%dst_in, this%dst_in_d)
    end if
    if (allocated(this%src_ret)) deallocate(this%src_ret)
    if (allocated(this%dst_ret)) deallocate(this%dst_ret)
    if (allocated(this%src_out)) deallocate(this%src_out)
    if (allocated(this%dst_in)) deallocate(this%dst_in)
    if (this%comm_init) call this%comm%free()
    this%comm_init = .false.
    call this%st_ret%free()
    call this%st_out%free()
    call this%st_in%free()
    this%n_old = 0
    this%n_new = 0
    this%n_ret = 0
    this%n_out = 0
    this%n_in = 0
  end subroutine plan_free


end module lpt_migrate
