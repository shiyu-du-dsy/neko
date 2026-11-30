! Copyright (c) 2020-2025, The Neko Authors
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
!> Implements global_interpolation given a dofmap.
!!
module global_interpolation
  use num_types, only : rp, dp, xp
  use neko_config, only : NEKO_BCKND_DEVICE
  use space, only : space_t
  use stack, only : stack_i4_t
  use dofmap, only : dofmap_t
  use logger, only : neko_log, LOG_SIZE
  use json_utils, only : json_get_or_lookup_or_default, json_get_or_default
  use json_module, only : json_file
  use utils, only : neko_error
  use local_interpolation, only : local_interpolator_t
  use device, only : device_free, device_map, device_memcpy, &
       device_unmap, HOST_TO_DEVICE, DEVICE_TO_HOST, DEVICE_TO_DEVICE, &
       device_get_ptr
  use aabb_pe_finder, only : aabb_pe_finder_t
  use aabb_el_finder, only : aabb_el_finder_t
  use cartesian_el_finder, only : cartesian_el_finder_t
  use cartesian_pe_finder, only : cartesian_pe_finder_t
  use legendre_rst_finder, only : legendre_rst_finder_t
  use el_finder, only : el_finder_t
  use pe_finder, only : pe_finder_t
  use comm, only : NEKO_COMM
  use mpi_f08, only : MPI_SUM, MPI_COMM, MPI_Comm_rank, &
       MPI_Comm_size, MPI_Wtime, MPI_Allreduce, MPI_IN_PLACE, MPI_INTEGER, &
       MPI_MIN, MPI_MAX, MPI_Barrier, MPI_Reduce_Scatter_block, &
       MPI_alltoall, MPI_ISend, MPI_IRecv, MPI_DOUBLE_PRECISION
  use glb_intrp_comm, only : glb_intrp_comm_t
  use vector, only : vector_t
  use field, only : field_t
  use vector_math, only : vector_masked_gather_copy
  use matrix, only : matrix_t
  use math, only : copy, NEKO_EPS
  use mask, only : mask_t
  use structs, only : array_ptr_t
  use, intrinsic :: iso_c_binding, only : c_ptr, C_NULL_PTR, c_associated, &
       c_size_t, c_sizeof
  implicit none
  private

  integer, public, parameter :: GLOB_MAP_SIZE = 4096
  real(kind=dp), public, parameter :: GLOB_INTERP_TOL = NEKO_EPS*1e3_dp
  real(kind=dp), public, parameter :: GLOB_INTERP_PAD = 1e-2_dp

  !> Implements the settings helper data container for global interpolation.
  type, public :: global_interpolation_settings_t
     !> Global map size
     integer :: glob_map_size = GLOB_MAP_SIZE
     !> Tolerance for Newton iterations.
     real(kind=dp) :: tolerance = GLOB_INTERP_TOL
     !> Padding of the bounding boxes.
     real(kind=dp) :: padding = GLOB_INTERP_PAD
  end type global_interpolation_settings_t

  !> Implements global interpolation for arbitrary points in the domain.
  type, public :: global_interpolation_t
     !> X coordinates from which to interpolate.
     type(vector_t) :: x
     !> Y coordinates from which to interpolate.
     type(vector_t) :: y
     !> Z coordinates from which to interpolate.
     type(vector_t) :: z
     !> Geometric dimension of the simulation.
     integer :: gdim
     !> Number of elements.
     integer :: nelv
     !> Global number of elements.
     integer :: glb_nelv
     !> Which communicator to do interpolation on
     type(MPI_COMM) :: comm
     !> pe_rank in comm
     integer :: pe_rank
     !> pe_size of comm
     integer :: pe_size
     !> Space.
     type(space_t) :: Xh
     !> Components related to the points we want to evalute
     !> Number of points we want to evaluate
     integer :: n_points
     !> x,y,z coordinates
     real(kind=rp), allocatable :: xyz(:,:)
     !> r,s,t coordinates
     real(kind=rp), allocatable :: rst(:,:)
     !> List of owning processes.
     integer, allocatable :: pe_owner(:)
     !> array of stacks (to avoid expensive reinitialization)
     type(stack_i4_t), allocatable :: points_at_pe(:)
     !> List of owning elements.
     !! Note this is 0 indexed
     integer, allocatable :: el_owner0(:)
     type(c_ptr) :: el_owner0_d = C_NULL_PTR

     !> Local points (points in this ranks domain)
     integer :: n_points_local
     integer, allocatable :: el_owner0_local(:)
     type(c_ptr) :: el_owner0_local_d = C_NULL_PTR
     real(kind=rp), allocatable :: rst_local(:,:)
     real(kind=rp), allocatable :: xyz_local(:,:)
     !> Interpolator for local points.
     type(local_interpolator_t) :: local_interp
     !> If all points are local on this PE.
     !> Turns true if points are redistributed to their respective owners
     logical :: all_points_local = .false.
     !> Set by set_local_locations_device (LPT opt-in): the rank maps hold
     !! the identity (all points owned here, input order). Reset by every
     !! other point search.
     logical :: lpt_identity_maps = .false.
     !> Check point validity after finding rst coordinates. Defaults to true
     !! (behaviour of the non-JSON constructors, as before the option).
     logical :: check_after_rst = .true.
     !> Tolerance for Newton solve to find the correct rst coordinates.
     real(kind=dp) :: tolerance = GLOB_INTERP_TOL
     !> Padding
     real(kind=dp) :: padding = GLOB_INTERP_PAD

     !> Mapping of points to ranks.
     !> n_points_pe(pe_rank) = n_points I have at this rank
     !> Sum(n_points_pe) = n_points
     integer, allocatable :: n_points_pe(:)
     integer, allocatable :: n_points_offset_pe(:)
     !> n_points_pe_local(pe_rank) = Number local points to send to this rank.
     !> Sum(n_points_pe_local) = n_points_local
     integer, allocatable :: n_points_pe_local(:)
     integer, allocatable :: n_points_offset_pe_local(:)
     !> Finding elements
     !> Structure to find rank candidates
     class(pe_finder_t), allocatable :: pe_finder
     !> Structure to find element candidates
     class(el_finder_t), allocatable :: el_finder
     !> Object to find rst coordinates
     type(legendre_rst_finder_t) :: rst_finder
     !> Things for communication operation (sending interpolated values back
     !! and forth)
     type(glb_intrp_comm_t) :: glb_intrp_comm
     !> Working vectors for global interpolation
     type(vector_t) :: temp_local, temp
     integer :: n_dof = -1
     type(vector_t) :: masked_field
     !> Persistent workspace of find_local_points, sized by the number of
     !! element candidates (capacity based: grows with 25 % headroom, never
     !! shrinks, released by free()).
     integer, allocatable :: ws_cand(:)
     type(c_ptr) :: ws_cand_d = C_NULL_PTR
     integer, allocatable :: ws_ncand(:)
     type(vector_t) :: ws_x, ws_y, ws_z, ws_resx, ws_resy, ws_resz
     type(matrix_t) :: ws_rst

   contains
     !> Initialize the global interpolation object from a JSON subdict
     !! (xyz version).
     procedure, pass(this) :: init_json_xyz => &
          global_interpolation_init_json_xyz
     !> Initialize the global interpolation object from a JSON subdict
     !! (dof version).
     procedure, pass(this) :: init_json_dof => &
          global_interpolation_init_json_dof
     !> Initialize the global interpolation object based on a set of spectral
     !! elements.
     procedure, pass(this) :: init_xyz => global_interpolation_init_xyz
     !> Initialize the global interpolation object based on a dofmap.
     procedure, pass(this) :: init_dof => global_interpolation_init_dof
     !> Destructor
     procedure, pass(this) :: free => global_interpolation_free
     !> Destructor for arrays related to evaluation points
     procedure, pass(this) :: free_points => global_interpolation_free_points
     procedure, pass(this) :: free_points_local => &
          global_interpolation_free_points_local
     procedure, pass(this) :: find_points_and_redist => &
          global_interpolation_find_and_redist
     !> Finds the process owner, global element number,
     !! and local rst coordinates for each point.
     !! Sets up correct values to be able to evalute the points
     procedure, pass(this) :: find_points_coords => &
          global_interpolation_find_coords
     procedure, pass(this) :: find_points_coords1d => &
          global_interpolation_find_coords1d
     !> Subroutine to check if the points are within the tolerance
     procedure, pass(this) :: check_points => &
          global_interpolation_check_points
     procedure, pass(this) :: find_points_xyz => global_interpolation_find_xyz
     !> Locate points among the elements owned by this rank only
     !! (no PE search, no MPI communication).
     procedure, pass(this) :: find_local_points => &
          global_interpolation_find_local_points
     !> Same result contract as find_points, but first tries to locate all
     !! points on this rank and only falls back to the global search for
     !! the points that could not be located locally.
     procedure, pass(this) :: find_points_local_first => &
          global_interpolation_find_local_first
     !> Newton iteration for points in given (local) elements only; no
     !! element search and no communication. Explicitly invoked helper,
     !! e.g. for previous-element-first particle location.
     procedure, pass(this) :: find_points_in_elements => &
          global_interpolation_find_in_elements
     !> LPT opt-in finalization from device-resident locations (all points
     !! owned by this rank, in input order); see the routine.
     procedure, pass(this) :: set_local_locations_device => &
          global_interpolation_set_local_locations_device
     generic :: find_points => find_points_xyz, find_points_coords, &
          find_points_coords1d
     !> Evaluate the value of the field in each point.
     procedure, pass(this) :: evaluate_array => global_interpolation_evaluate
     procedure, pass(this) :: evaluate_vector_field => &
          global_interpolation_evaluate_vector_field
     procedure, pass(this) :: evaluate_vector_vector => &
          global_interpolation_evaluate_vector_vector
     generic :: evaluate => evaluate_array, evaluate_vector_field, &
          evaluate_vector_vector
     procedure, pass(this) :: evaluate_host => &
          global_interpolation_evaluate_host
     procedure, pass(this) :: evaluate_masked => &
          global_interpolation_evaluate_masked
     procedure, pass(this) :: init_redist_comm => &
          global_interpolation_init_redist_comm

     !> Generic constructor
     generic :: init => init_dof, init_xyz, init_json_xyz, init_json_dof

  end type global_interpolation_t

contains

  !> Initialize the global interpolation object on a set of coordinates,
  !! with configuration parameters given in a JSON subdirectory.
  !! @param x x-coordinates.
  !! @param y y-coordinates.
  !! @param z z-coordinates.
  !! @param gdim Geometric dimension.
  !! @param nelv Number of elements of the mesh in which to search for the
  !! points.
  !! @param Xh Space on which to interpolate.
  !! @param params_subdict A JSON object containing parameters to use for
  !! initialization instead of tol and pad.
  !! @param comm Communicator to use for initialization. If not given,
  !! NEKO_COMM is used.
  subroutine global_interpolation_init_json_xyz(this, x, y, z, gdim, nelv, Xh, &
       params_subdict, comm)
    class(global_interpolation_t), target, intent(inout) :: this
    real(kind=rp), intent(in) :: x(:)
    real(kind=rp), intent(in) :: y(:)
    real(kind=rp), intent(in) :: z(:)
    integer, intent(in) :: gdim
    integer, intent(in) :: nelv
    type(space_t), intent(in) :: Xh
    type(json_file), intent(inout) :: params_subdict
    type(MPI_COMM), intent(in), optional :: comm

    real(kind=dp) :: tol, pad

    call json_get_or_lookup_or_default(params_subdict, 'tolerance', &
         tol, GLOB_INTERP_TOL)
    call json_get_or_lookup_or_default(params_subdict, 'padding', &
         pad, GLOB_INTERP_PAD)
    call json_get_or_default(params_subdict, 'check_after_rst', &
         this%check_after_rst, .true.)

    call this%init_xyz(x, y, z, gdim, nelv, Xh, comm = comm, tol = tol, &
         pad = pad)

  end subroutine global_interpolation_init_json_xyz

  !> Initialize the global interpolation object on a dofmap.
  !! @param dof Dofmap on which the interpolation is to be carried out.
  !! @param params_subdict A JSON object containing parameters to use for
  !! initialization.
  !! @param comm Communicator to use for initialization. If not given,
  !! NEKO_COMM is used.
  !! @param mask Mask that indicates which portions of the domain to include.
  subroutine global_interpolation_init_json_dof(this, dof, params_subdict, &
       comm, mask)
    class(global_interpolation_t), target, intent(inout) :: this
    type(dofmap_t) :: dof
    type(json_file), intent(inout) :: params_subdict
    type(MPI_COMM), optional, intent(in) :: comm
    type(mask_t), intent(in), optional :: mask

    real(kind=dp) :: tol, pad

    call json_get_or_lookup_or_default(params_subdict, 'tolerance', &
         tol, GLOB_INTERP_TOL)
    call json_get_or_lookup_or_default(params_subdict, 'padding', &
         pad, GLOB_INTERP_PAD)

    call this%init_dof(dof, comm = comm, tol = tol, pad = pad, mask = mask)

  end subroutine global_interpolation_init_json_dof

  !> Initialize the global interpolation object on a dofmap.
  !! @param dof Dofmap on which the interpolation is to be carried out.
  !! @param tol Tolerance for Newton iterations.
  !! @param pad Padding of the bounding boxes.
  !! @param mask Mask that indicates which portions of the domain to include
  !! instead of tol and pad.
  subroutine global_interpolation_init_dof(this, dof, comm, tol, pad, mask)
    class(global_interpolation_t), target, intent(inout) :: this
    type(dofmap_t) :: dof
    type(MPI_COMM), optional, intent(in) :: comm
    real(kind=dp), optional :: tol
    real(kind=dp), optional :: pad
    type(mask_t), intent(in), optional :: mask

    integer :: temp_nelv

    ! Store the number of dofs
    this%n_dof = dof%size()
    ! NOTE: Passing dof%x%x(:,1,1,1), etc in init_xyz passes down the entire
    ! dof%x array and not a slice. It is done this way for
    ! to get the right dimension (see global_interpolation_init_xyz).
    if (.not. present(mask)) then
       call this%init_xyz(dof%x%x(:,1,1,1), dof%y%x(:,1,1,1), dof%z%x(:,1,1,1), &
            dof%msh%gdim, dof%msh%nelv, dof%Xh, comm = comm, &
            tol = tol, pad = pad)
    else

       ! Verify that the mask size is compatible with the dofmap
       temp_nelv = mask%size() / (dof%Xh%lx*dof%Xh%ly*dof%Xh%lz)
       if (mod(mask%size(), dof%Xh%lx*dof%Xh%ly*dof%Xh%lz) /= 0) then
          call neko_error("Mask size must be a multiple of the number of" // &
               " elements in the mesh.")
       end if
       ! Initialize with the masked coordinates
       call this%init_xyz(dof%x%x(mask%get(),1,1,1), dof%y%x(mask%get(),1,1,1), &
            dof%z%x(mask%get(),1,1,1), dof%msh%gdim, temp_nelv, dof%Xh, &
            comm = comm, tol = tol, pad = pad)
       ! Initialize a helper field with the size of the mask, after
       ! init_xyz since that frees the object
       call this%masked_field%init(mask%size())
    end if

  end subroutine global_interpolation_init_dof

  !> Initialize the global interpolation object on a set of coordinates.
  !! @param x x-coordinates.
  !! @param y y-coordinates.
  !! @param z z-coordinates.
  !! @param gdim Geometric dimension.
  !! @param nelv Number of elements of the mesh in which to search for the
  !! points.
  !! @param Xh Space on which to interpolate.
  !! @param tol Tolerance for Newton iterations.
  !! @param pad Padding of the bounding boxes.
  subroutine global_interpolation_init_xyz(this, x, y, z, gdim, nelv, Xh, &
       comm, tol, pad)
    class(global_interpolation_t), target, intent(inout) :: this
    real(kind=rp), intent(in) :: x(:)
    real(kind=rp), intent(in) :: y(:)
    real(kind=rp), intent(in) :: z(:)
    integer, intent(in) :: gdim
    integer, intent(in) :: nelv
    type(space_t), intent(in) :: Xh
    type(MPI_COMM), intent(in), optional :: comm
    real(kind=dp), intent(in), optional :: tol
    real(kind=dp), intent(in), optional :: pad

    integer :: lx, ly, lz, ierr, i, n
    character(len=8000) :: log_buf
    !real(kind=dp) :: padding ! <-- note that this padding is in dp
    real(kind=rp) :: time1, time_start
    character(len=255) :: mode_str
    integer :: boxdim, envvar_len

    call neko_log%section('Global Interpolation')
    call neko_log%message('Initializing global interpolation')

    call this%free()

    ! Set communicator
    if (present(comm)) then
       this%comm = comm
    else
       this%comm = NEKO_COMM
    end if

    ! Set point search parameters
    this%padding = GLOB_INTERP_PAD
    if (present(pad)) this%padding = pad

    this%tolerance = GLOB_INTERP_TOL
    if (present(tol)) this%tolerance = tol

    write(log_buf, '(A,E15.7)') &
         'Tolerance: ', this%tolerance
    call neko_log%message(log_buf)
    write(log_buf, '(A,E15.7)') &
         'Padding  : ', this%padding
    call neko_log%message(log_buf)

    time_start = MPI_Wtime()
    call MPI_Barrier(this%comm)

    call MPI_Comm_rank(this%comm, this%pe_rank, ierr)
    call MPI_Comm_size(this%comm, this%pe_size, ierr)

    this%gdim = gdim
    this%nelv = nelv

    call MPI_Allreduce(nelv, this%glb_nelv, 1, MPI_INTEGER, &
         MPI_SUM, this%comm, ierr)
    lx = Xh%lx
    ly = Xh%ly
    lz = Xh%lz
    n = nelv * lx*ly*lz
    call this%x%init(n)
    call this%y%init(n)
    call this%z%init(n)
    call copy(this%x%x, x, n)
    call this%x%copy_from(HOST_TO_DEVICE,.false.)
    call copy(this%y%x, y, n)
    call this%y%copy_from(HOST_TO_DEVICE,.false.)
    call copy(this%z%x, z, n)
    call this%z%copy_from(HOST_TO_DEVICE,.false.)
    call this%Xh%init(Xh%t, lx, ly, lz)

    ! Initialize n_dof if it was not started with a dof-based constructor
    if (this%n_dof == -1) then
       this%n_dof = n
    end if


    call get_environment_variable("NEKO_GLOBAL_INTERP_EL_FINDER", &
         mode_str, envvar_len)

    if (envvar_len .gt. 0) then
       if (mode_str(1:envvar_len) == 'AABB') then
          allocate(aabb_el_finder_t :: this%el_finder)
       end if
    end if
    call get_environment_variable("NEKO_GLOBAL_INTERP_PE_FINDER", &
         mode_str, envvar_len)

    if (envvar_len .gt. 0) then
       if (mode_str(1:envvar_len) == 'AABB') then
          allocate(aabb_pe_finder_t :: this%pe_finder)
       end if
    end if

    if (.not. allocated(this%el_finder)) then
       allocate(cartesian_el_finder_t :: this%el_finder)
    end if
    if (.not. allocated(this%pe_finder)) then
       allocate(cartesian_pe_finder_t :: this%pe_finder)
    end if
    select type (el_find => this%el_finder)
    type is (aabb_el_finder_t)
       call neko_log%message('Using AABB element finder')
       call el_find%init(x, y, z, nelv, Xh, this%padding)
    type is (cartesian_el_finder_t)
       call neko_log%message('Using Cartesian element finder')
       boxdim = max(lx*int(real(nelv, xp)**(1.0_xp / 3.0_xp)), 2)
       boxdim = min(boxdim, 300)
       call el_find%init(x, y, z, nelv, Xh, boxdim, this%padding)
    class default
       call neko_error('Unknown element finder type')
    end select

    select type (pe_find => this%pe_finder)
    type is (aabb_pe_finder_t)
       call neko_log%message('Using AABB PE finder')
       call pe_find%init(this%x%x, this%y%x, this%z%x, &
            nelv, Xh, this%comm, this%padding)
    type is (cartesian_pe_finder_t)
       call neko_log%message('Using Cartesian PE finder')
       boxdim = lx*int(real(this%glb_nelv, xp)**(1.0_xp / 3.0_xp))
       boxdim = max(boxdim, 32)
       boxdim = min(boxdim, &
            int(8.0_xp*(30000.0_xp * this%pe_size)**(1.0_xp / 3.0_xp)))
       call pe_find%init(this%x%x, this%y%x, this%z%x, &
            nelv, Xh, this%comm, boxdim, this%padding)
    class default
       call neko_error('Unknown PE finder type')
    end select

    call this%rst_finder%init(this%x%x, this%y%x, this%z%x, nelv, Xh, &
         this%tolerance)
    if (allocated(this%n_points_pe)) deallocate(this%n_points_pe)
    if (allocated(this%n_points_pe_local)) deallocate(this%n_points_pe_local)
    if (allocated(this%n_points_offset_pe_local)) &
         deallocate(this%n_points_offset_pe_local)
    if (allocated(this%n_points_offset_pe)) deallocate(this%n_points_offset_pe)
    allocate(this%n_points_pe(0:(this%pe_size-1)))
    allocate(this%n_points_offset_pe(0:(this%pe_size-1)))
    allocate(this%n_points_pe_local(0:(this%pe_size-1)))
    allocate(this%n_points_offset_pe_local(0:(this%pe_size-1)))
    allocate(this%points_at_pe(0:(this%pe_size-1)))
    do i = 0, this%pe_size-1
       call this%points_at_pe(i)%init()
    end do
    call MPI_Barrier(this%comm)
    time1 = MPI_Wtime()
    write(log_buf, '(A,E15.7)') &
         'Global interpolation initialized (s):', time1-time_start
    call neko_log%message(log_buf)
    call neko_log%end_section()
  end subroutine global_interpolation_init_xyz


  !> Destructor
  subroutine global_interpolation_free(this)
    class(global_interpolation_t), target, intent(inout) :: this
    integer :: i

    call this%x%free()
    call this%y%free()
    call this%z%free()
    call this%Xh%free()

    this%nelv = 0
    this%gdim = 0

    call this%free_points()
    call this%free_points_local()
    call this%local_interp%free()
    if (allocated(this%el_finder)) then
       call this%el_finder%free()
       deallocate(this%el_finder)
    end if
    if (allocated(this%pe_finder)) then
       call this%pe_finder%free()
       deallocate(this%pe_finder)
    end if
    call this%rst_finder%free()

    call this%temp_local%free()
    call this%temp%free()
    call this%masked_field%free()
    call global_interpolation_release_ws(this)
    if (allocated(this%points_at_pe)) then
       do i = 0, this%pe_size-1
          call this%points_at_pe(i)%free()
       end do
       deallocate(this%points_at_pe)
    end if
    if (allocated(this%n_points_pe)) deallocate(this%n_points_pe)
    if (allocated(this%n_points_pe_local)) deallocate(this%n_points_pe_local)
    if (allocated(this%n_points_offset_pe_local)) &
         deallocate(this%n_points_offset_pe_local)
    if (allocated(this%n_points_offset_pe)) deallocate(this%n_points_offset_pe)



  end subroutine global_interpolation_free

  !> Destructor for point arrays
  subroutine global_interpolation_free_points(this)
    class(global_interpolation_t), target, intent(inout) :: this

    this%n_points = 0
    this%all_points_local = .false.

    if (allocated(this%xyz)) deallocate(this%xyz)
    if (allocated(this%rst)) deallocate(this%rst)
    if (allocated(this%pe_owner)) deallocate(this%pe_owner)
    if (allocated(this%el_owner0)) then
       if (NEKO_BCKND_DEVICE .eq. 1) then
          call device_unmap(this%el_owner0, this%el_owner0_d)
       end if
       deallocate(this%el_owner0)
    end if

    call this%glb_intrp_comm%free()


  end subroutine global_interpolation_free_points


  subroutine global_interpolation_free_points_local(this)
    class(global_interpolation_t), target, intent(inout) :: this

    this%n_points_local = 0
    this%all_points_local = .false.
    this%lpt_identity_maps = .false.

    if (allocated(this%xyz_local)) deallocate(this%xyz_local)
    if (allocated(this%rst_local)) deallocate(this%rst_local)
    if (allocated(this%el_owner0_local)) then
       if (NEKO_BCKND_DEVICE .eq. 1) then
          call device_unmap(this%el_owner0_local, this%el_owner0_local_d)
       end if
       deallocate(this%el_owner0_local)
    end if

  end subroutine global_interpolation_free_points_local


  !> Common routine for finding the points.
  !! Consists of three phases:
  !! (a) global ownership resolution (`resolve_owners`),
  !! (b) redistribution of the owned points to their owning ranks
  !!     (`redist_owned`), which builds the point/rank maps,
  !! (c) setup of the evaluation data structures (`finalize_points`).
  subroutine global_interpolation_find_common(this)
    class(global_interpolation_t), target, intent(inout) :: this
    character(len=8000) :: log_buf
    integer :: ierr
    real(kind=rp) :: time2, time_start

    call neko_log%section('Global Interpolation')
    call MPI_Barrier(this%comm)
    time_start = MPI_Wtime()
    write(log_buf, '(A)') 'Global interpolation, finding points'
    call neko_log%message(log_buf)

    call global_interpolation_resolve_owners(this, this%xyz, this%n_points, &
         this%pe_owner, this%el_owner0, this%rst, time_start)
    call global_interpolation_redist_owned(this)
    call global_interpolation_finalize_points(this, .false.)
    ! General-purpose path: do not keep the point-search workspaces alive
    ! between calls (same memory footprint as the original implementation).
    ! They are only kept by the LPT entry points (find_points_local_first,
    ! find_points_in_elements).
    call global_interpolation_release_ws(this)

    call MPI_Barrier(this%comm, ierr)
    time2 = MPI_Wtime()
    write(log_buf, '(A,E15.7)') 'Global interpolation find points ' // &
         'done, time (s):', time2-time_start
    call neko_log%message(log_buf)
    call neko_log%end_section()
    call neko_log%newline()
  end subroutine global_interpolation_find_common

  !> Phase (a) of the point search: global ownership resolution.
  !! Finds PE candidates for the given points, sends the points to the
  !! candidates, locates them there with `find_local_points` and selects the
  !! best candidate over all ranks with `rst_cmp`.
  !! All ranks of this%comm must call this routine (collective).
  !! The rank maps (points_at_pe, n_points_pe, ..._local arrays) are used as
  !! working storage and hold candidate (not ownership) data on return;
  !! `redist_owned` rebuilds them from pe_owner.
  !! Must not access this%xyz, this%rst, this%pe_owner or this%el_owner0
  !! directly, since these may be passed as the actual arguments.
  !! @param xyz Coordinates of the points to resolve, (3, n).
  !! @param n Number of points on this rank (may be zero).
  !! @param pe_owner Owning rank, -1 if not found.
  !! @param el_owner0 Owning element (0-indexed) on pe_owner, -1 if not found.
  !! @param rst Reference coordinates in el_owner0.
  !! @param time_start Start time for the log messages.
  subroutine global_interpolation_resolve_owners(this, xyz, n, pe_owner, &
       el_owner0, rst, time_start)
    class(global_interpolation_t), target, intent(inout) :: this
    integer, intent(in) :: n
    ! inout only because glb_intrp_comm_t%sendrecv requires it; not modified
    real(kind=rp), intent(inout) :: xyz(3, n)
    integer, intent(inout) :: pe_owner(n)
    integer, intent(inout) :: el_owner0(n)
    real(kind=rp), intent(inout) :: rst(3, n)
    real(kind=rp), intent(in) :: time_start
    character(len=8000) :: log_buf
    type(matrix_t) :: res
    integer :: i, j
    integer, contiguous, pointer :: point_ids(:), send_recv(:)
    real(kind=rp), allocatable :: res_local(:,:)
    real(kind=rp), allocatable :: res_results(:,:)
    real(kind=rp), allocatable :: rst_results(:,:)
    integer, allocatable :: el_owner_results(:)
    integer :: ierr, ii, n_glb_point_cand, point_id, rank
    real(kind=rp) :: time1
    real(kind=dp) :: time_loc(2)
    type(glb_intrp_comm_t) :: glb_intrp_find, glb_intrp_find_back
    type(stack_i4_t) :: send_pe_find, recv_pe_find

    call glb_intrp_find%init_dofs(this%pe_size)
    call send_pe_find%init()
    call recv_pe_find%init()
    ! Find pe candidates that the points i want may be at
    ! Add number to n_points_pe_local
    !Working arrays
    this%n_points_pe = 0
    call this%pe_finder%find_batch(xyz, n, &
         this%points_at_pe, this%n_points_pe)
    call MPI_Barrier(this%comm)
    time1 = MPI_Wtime()
    write(log_buf, '(A,E15.7)') &
         'Found PE candidates time since start of findpts (s):', &
         time1 - time_start
    call neko_log%message(log_buf)

    !Send number of points I want to candidates
    ! n_points_local -> how many points might be at this rank
    ! n_points_pe_local -> how many points local on this rank that other pes
    !                      might want
    this%n_points_pe_local = 0
    this%n_points_local = 0
    call MPI_Reduce_scatter_block(this%n_points_pe, this%n_points_local, &
         1, MPI_INTEGER, MPI_SUM, this%comm, ierr)
    call MPI_Alltoall(this%n_points_pe, 1, MPI_INTEGER,&
         this%n_points_pe_local, 1, MPI_INTEGER, this%comm, ierr)

    !Set up offset arrays
    this%n_points_offset_pe_local(0) = 0
    this%n_points_offset_pe(0) = 0
    do i = 1, (this%pe_size - 1)
       this%n_points_offset_pe_local(i) = this%n_points_pe_local(i-1)&
            + this%n_points_offset_pe_local(i-1)
       this%n_points_offset_pe(i) = this%n_points_pe(i-1)&
            + this%n_points_offset_pe(i-1)
    end do
    do i = 0, (this%pe_size-1)
       if (this%n_points_pe(i) .gt. 0) then
          call send_pe_find%push(i)
          point_ids => this%points_at_pe(i)%array()
          do j = 1, this%n_points_pe(i)
             call glb_intrp_find%send_dof(i)%push(3*(point_ids(j)-1)+1)
             call glb_intrp_find%send_dof(i)%push(3*(point_ids(j)-1)+2)
             call glb_intrp_find%send_dof(i)%push(3*(point_ids(j)-1)+3)
          end do
       end if
       if (this%n_points_pe_local(i) .gt. 0) then
          call recv_pe_find%push(i)
          do j = 1, this%n_points_pe_local(i)
             call glb_intrp_find%recv_dof(i)%push(3*(j + &
                  this%n_points_offset_pe_local(i) - 1) + 1)
             call glb_intrp_find%recv_dof(i)%push(3*(j + &
                  this%n_points_offset_pe_local(i) - 1) + 2)
             call glb_intrp_find%recv_dof(i)%push(3*(j + &
                  this%n_points_offset_pe_local(i) - 1) + 3)
          end do
       end if
    end do



    call glb_intrp_find%init(send_pe_find, recv_pe_find, this%comm)

    call glb_intrp_find_back%init_dofs(this%pe_size)
    ii = 0
    do i = 0, (this%pe_size-1)
       send_recv => glb_intrp_find%recv_dof(i)%array()
       do j = 1, glb_intrp_find%recv_dof(i)%size()
          call glb_intrp_find_back%send_dof(i)%push(send_recv(j))
       end do
       send_recv => glb_intrp_find%send_dof(i)%array()
       do j = 1, glb_intrp_find%send_dof(i)%size()
          ii = ii + 1
          call glb_intrp_find_back%recv_dof(i)%push(ii)
       end do
    end do

    call glb_intrp_find_back%init(recv_pe_find, send_pe_find, this%comm)


    if (allocated(this%xyz_local)) then
       deallocate(this%xyz_local)
    end if
    allocate(this%xyz_local(3, this%n_points_local))
    call glb_intrp_find%sendrecv(xyz, this%xyz_local, n*3, &
         this%n_points_local*3)

    call MPI_Barrier(this%comm)
    time1 = MPI_Wtime()
    write(log_buf, '(A,E15.7)') &
         'Sent to points to PE candidates, time since start of ' &
         // 'find_points (s):', time1 - time_start
    call neko_log%message(log_buf)

    !Okay, now we need to find the rst...
    !Locate the received candidate points among the elements of this rank.
    !This step is purely rank-local (no MPI communication).
    if (allocated(this%rst_local)) deallocate(this%rst_local)
    if (allocated(this%el_owner0_local)) deallocate(this%el_owner0_local)
    allocate(this%rst_local(3, this%n_points_local))
    allocate(this%el_owner0_local(this%n_points_local))
    allocate(res_local(3, this%n_points_local))

    call this%find_local_points(this%xyz_local, this%n_points_local, &
         this%el_owner0_local, this%rst_local, res_local, &
         time_el_search = time_loc(1), time_newton = time_loc(2))

    ! Synchronise as the original implementation did before choosing the
    ! best candidates (barriers only; the times reported are rank-local).
    call MPI_Barrier(this%comm, ierr)
    write(log_buf, '(A,E15.7)') &
         'Element candidates found, now time for finding rst, time ' // &
         'since start of find_points (s):', time1 - time_start + time_loc(1)
    call neko_log%message(log_buf)
    write(log_buf, '(A,E15.7)') &
         'Found rst with Newton iteration, time (s):', time_loc(2)
    call neko_log%message(log_buf)
    write(log_buf, '(A)') &
         'Checking validity of points and choosing best candidates.'
    call neko_log%message(log_buf)

    call res%init(3, n)
    n_glb_point_cand = sum(this%n_points_pe)
    if (allocated(rst_results)) deallocate(rst_results)
    if (allocated(res_results)) deallocate(res_results)
    if (allocated(el_owner_results)) deallocate(el_owner_results)
    allocate(rst_results(3, n_glb_point_cand))
    allocate(res_results(3, n_glb_point_cand))
    allocate(el_owner_results(n_glb_point_cand))
    res = 1e2_rp
    rst = 1e2
    pe_owner = -1
    el_owner0 = -1
    call glb_intrp_find_back%sendrecv(res_local, res_results, &
         this%n_points_local*3, n_glb_point_cand*3)
    deallocate(res_local)
    call glb_intrp_find_back%sendrecv(this%rst_local, rst_results, &
         this%n_points_local*3, n_glb_point_cand*3)
    do i = 1, size(glb_intrp_find_back%send_pe)
       rank = glb_intrp_find_back%send_pe(i)
       call MPI_Isend(this%el_owner0_local( &
            this%n_points_offset_pe_local(rank) + 1), &
            this%n_points_pe_local(rank), &
            MPI_INTEGER, rank, 0, &
            this%comm, glb_intrp_find_back%send_buf(i)%request, ierr)
       glb_intrp_find_back%send_buf(i)%flag = .false.
    end do
    do i = 1, size(glb_intrp_find_back%recv_pe)
       rank = glb_intrp_find_back%recv_pe(i)
       call MPI_IRecv(el_owner_results(this%n_points_offset_pe(rank)+1),&
            this%n_points_pe(rank), &
            MPI_INTEGER, rank, 0, &
            this%comm, glb_intrp_find_back%recv_buf(i)%request, ierr)
       glb_intrp_find_back%recv_buf(i)%flag = .false.
    end do
    call glb_intrp_find_back%nbwait_no_op()
    ii = 0
    do i = 1, size(glb_intrp_find_back%recv_pe)
       point_ids => this%points_at_pe(glb_intrp_find_back%recv_pe(i))%array()
       do j = 1, this%n_points_pe(glb_intrp_find_back%recv_pe(i))
          point_id = point_ids(j)
          ii = ii + 1
          if (rst_cmp(rst(:, point_id), rst_results(:, ii), &
               res%x(:, point_id), res_results(:, ii), this%padding) .or. &
               pe_owner(point_ids(j)) .eq. -1 ) then
             rst(:, point_ids(j)) = rst_results(:, ii)
             res%x(:, point_ids(j)) = res_results(:, ii)
             pe_owner(point_ids(j)) = glb_intrp_find_back%recv_pe(i)
             el_owner0(point_ids(j)) = el_owner_results(ii)
          end if
       end do
    end do

    call glb_intrp_find%free()
    call glb_intrp_find_back%free()
    call send_pe_find%free()
    call recv_pe_find%free()
    call res%free()
    deallocate(rst_results)
    deallocate(res_results)
    deallocate(el_owner_results)
  end subroutine global_interpolation_resolve_owners

  !> Phase (b) of the point search: redistribution to the owning ranks.
  !! Rebuilds the rank maps (points_at_pe, n_points_pe, n_points_pe_local,
  !! offsets, n_points_local) from this%pe_owner, and sends xyz, rst and
  !! el_owner0 of each owned point to its owning rank, filling xyz_local,
  !! rst_local and el_owner0_local. Local points are ordered by source rank
  !! and, within a source rank, by increasing point index; this is the
  !! contract used by `init_redist_comm` and the LPT migration.
  !! All ranks of this%comm must call this routine (collective).
  subroutine global_interpolation_redist_owned(this)
    class(global_interpolation_t), target, intent(inout) :: this
    integer :: i, j, stupid_intent
    integer, contiguous, pointer :: point_ids(:)
    integer, allocatable :: el_owner_results(:)
    integer :: ierr, ii, rank
    type(glb_intrp_comm_t) :: glb_intrp_find
    type(stack_i4_t) :: send_pe_find, recv_pe_find

    !OK, now I know the correct rst values of the points I want We now
    !send the correct rsts to the correct rank (so a point only
    !belongs to one rank)
    do i = 0, this%pe_size-1
       call this%points_at_pe(i)%clear()
       this%n_points_pe(i) = 0
    end do

    do i = 1, this%n_points
       stupid_intent = i
       if (this%pe_owner(i) .eq. -1 .or. this%el_owner0(i) .eq. -1) then
          print *, 'No owning rank found for',&
               ' point ', stupid_intent, ' with coords', this%xyz(:,i), &
               ' Interpolation will always yield 0.0. Try increase padding.'
       else
          call this%points_at_pe(this%pe_owner(i))%push(stupid_intent)
          this%n_points_pe(this%pe_owner(i)) = &
               this%n_points_pe(this%pe_owner(i)) + 1
       end if
    end do
    call MPI_Reduce_scatter_block(this%n_points_pe, this%n_points_local, 1, &
         MPI_INTEGER, MPI_SUM, this%comm, ierr)
    call MPI_Alltoall(this%n_points_pe, 1, MPI_INTEGER, &
         this%n_points_pe_local, 1, MPI_INTEGER, this%comm, ierr)
    this%n_points_offset_pe_local(0) = 0
    this%n_points_offset_pe(0) = 0
    do i = 1, (this%pe_size - 1)
       this%n_points_offset_pe_local(i) = this%n_points_pe_local(i-1)&
            + this%n_points_offset_pe_local(i-1)
       this%n_points_offset_pe(i) = this%n_points_pe(i-1)&
            + this%n_points_offset_pe(i-1)
    end do
    ! The local arrays may still hold candidate data from phase (a). Their
    ! size is normally >= the number of owned points (every owned point was
    ! a candidate here). This is not guaranteed if phase (a) only handled a
    ! subset of the points (local-first search), hence grow them if needed.
    call global_interpolation_ensure_local_size(this, this%n_points_local)
    allocate(el_owner_results(sum(this%n_points_pe)))

    call send_pe_find%init()
    call recv_pe_find%init()
    call glb_intrp_find%init_dofs(this%pe_size)
    !setup comm to send xyz and rst to chosen ranks
    do i = 0, (this%pe_size-1)
       if (this%n_points_pe(i) .gt. 0) then
          call send_pe_find%push(i)
          point_ids => this%points_at_pe(i)%array()
          do j = 1, this%n_points_pe(i)
             call glb_intrp_find%send_dof(i)%push(3*(point_ids(j) - 1) + 1)
             call glb_intrp_find%send_dof(i)%push(3*(point_ids(j) - 1) + 2)
             call glb_intrp_find%send_dof(i)%push(3*(point_ids(j) - 1) + 3)
          end do
       end if
       if (this%n_points_pe_local(i) .gt. 0) then
          call recv_pe_find%push(i)
          do j = 1, this%n_points_pe_local(i)
             call glb_intrp_find%recv_dof(i)%push(3*(j + &
                  this%n_points_offset_pe_local(i) - 1) + 1)
             call glb_intrp_find%recv_dof(i)%push(3*(j + &
                  this%n_points_offset_pe_local(i) - 1) + 2)
             call glb_intrp_find%recv_dof(i)%push(3*(j + &
                  this%n_points_offset_pe_local(i) - 1) + 3)
          end do
       end if
    end do


    call glb_intrp_find%init(send_pe_find, recv_pe_find, this%comm)
    call glb_intrp_find%sendrecv(this%xyz, this%xyz_local, this%n_points*3, &
         this%n_points_local*3)
    call glb_intrp_find%sendrecv(this%rst, this%rst_local, this%n_points*3, &
         this%n_points_local*3)
    ii = 0
    do i = 1, size(glb_intrp_find%send_pe)
       rank = glb_intrp_find%send_pe(i)
       point_ids => this%points_at_pe(rank)%array()
       do j = 1, this%n_points_pe(rank)
          ii = ii + 1
          el_owner_results(ii) = this%el_owner0(point_ids(j))
       end do
       call MPI_Isend(el_owner_results(this%n_points_offset_pe(rank) + 1),&
            this%n_points_pe(rank), &
            MPI_INTEGER, rank, 0, &
            this%comm, glb_intrp_find%send_buf(i)%request, ierr)
       glb_intrp_find%send_buf(i)%flag = .false.
    end do
    do i = 1, size(glb_intrp_find%recv_pe)
       rank = glb_intrp_find%recv_pe(i)
       call MPI_IRecv(this%el_owner0_local( &
            this%n_points_offset_pe_local(rank) + 1), &
            this%n_points_pe_local(rank), &
            MPI_INTEGER, rank, 0, &
            this%comm, glb_intrp_find%recv_buf(i)%request, ierr)
       glb_intrp_find%recv_buf(i)%flag = .false.
    end do
    call glb_intrp_find%nbwait_no_op()

    call glb_intrp_find%free()
    call send_pe_find%free()
    call recv_pe_find%free()
    deallocate(el_owner_results)
  end subroutine global_interpolation_redist_owned

  !> Grow the local point arrays (xyz_local, rst_local, el_owner0_local) so
  !! that they hold at least n points. Existing allocations that are large
  !! enough are kept untouched. The contents are not preserved.
  subroutine global_interpolation_ensure_local_size(this, n)
    class(global_interpolation_t), intent(inout) :: this
    integer, intent(in) :: n

    if (allocated(this%xyz_local)) then
       if (size(this%xyz_local, 2) .lt. n) deallocate(this%xyz_local)
    end if
    if (.not. allocated(this%xyz_local)) allocate(this%xyz_local(3, n))
    if (allocated(this%rst_local)) then
       if (size(this%rst_local, 2) .lt. n) deallocate(this%rst_local)
    end if
    if (.not. allocated(this%rst_local)) allocate(this%rst_local(3, n))
    if (allocated(this%el_owner0_local)) then
       if (size(this%el_owner0_local) .lt. n) &
            deallocate(this%el_owner0_local)
    end if
    if (.not. allocated(this%el_owner0_local)) &
         allocate(this%el_owner0_local(n))
  end subroutine global_interpolation_ensure_local_size

  !> Phase (c) of the point search: set up the data structures used for
  !! evaluation (communicator, work arrays, local interpolator, device
  !! copies of the element indices) from the rank maps and local arrays.
  !! Performs no collective communication.
  !! @param all_local If true, all points are owned by this rank in their
  !! original order: the evaluation communicator and the global work array
  !! are not set up, and all_points_local is set.
  subroutine global_interpolation_finalize_points(this, all_local, persistent)
    class(global_interpolation_t), target, intent(inout) :: this
    logical, intent(in) :: all_local
    !> Optional (LPT entry points only): keep the interpolation weight
    !! buffers between calls (local_interpolator_t%refresh) instead of
    !! reallocating them. The all_local branch is only used by LPT and
    !! always does so.
    logical, intent(in), optional :: persistent
    integer :: i, j
    integer, contiguous, pointer :: point_ids(:)
    type(stack_i4_t) :: send_pe, recv_pe

    if (all_local) then
       this%all_points_local = .true.
       if (this%temp_local%size() .ne. this%n_points_local) &
            call this%temp_local%init(this%n_points_local)
       call this%local_interp%refresh(this%Xh, this%rst_local, &
            this%n_points_local)
       ! el_owner0_d is not used by the evaluation when all points are
       ! local (el_owner0 == el_owner0_local), so it is not copied here.
       if (NEKO_BCKND_DEVICE .eq. 1) then
          call device_map(this%el_owner0_local, this%el_owner0_local_d, &
               this%n_points_local)
          call device_memcpy(this%el_owner0_local, this%el_owner0_local_d, &
               this%n_points_local, HOST_TO_DEVICE, sync = .true.)
       end if
       if (this%check_after_rst) then
          call this%check_points(this%x%x, this%y%x, this%z%x)
       end if
       return
    end if

    !Set up final way of doing communication
    call send_pe%init()
    call recv_pe%init()
    call this%glb_intrp_comm%init_dofs(this%pe_size)
    do i = 0, (this%pe_size-1)
       if (this%n_points_pe(i) .gt. 0) then
          call recv_pe%push(i)
          point_ids => this%points_at_pe(i)%array()
          do j = 1, this%n_points_pe(i)
             call this%glb_intrp_comm%recv_dof(i)%push(point_ids(j))
          end do
       end if
       if (this%n_points_pe_local(i) .gt. 0) then
          call send_pe%push(i)
          do j = 1, this%n_points_pe_local(i)
             call this%glb_intrp_comm%send_dof(i)%push(j + &
                  this%n_points_offset_pe_local(i))
          end do
       end if
    end do
    call this%glb_intrp_comm%init(send_pe, recv_pe, this%comm)

    !Initialize working arrays for evaluation
    call this%temp_local%init(this%n_points_local)
    call this%temp%init(this%n_points)

    !Initialize interpolator for local interpolation
    if (present(persistent)) then
       if (persistent) then
          call this%local_interp%refresh(this%Xh, this%rst_local, &
               this%n_points_local)
       else
          call this%local_interp%init(this%Xh, this%rst_local, &
               this%n_points_local)
       end if
    else
       call this%local_interp%init(this%Xh, this%rst_local, &
            this%n_points_local)
    end if


    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_memcpy(this%el_owner0, this%el_owner0_d, &
            this%n_points, HOST_TO_DEVICE, sync = .true.)
       call device_map(this%el_owner0_local, this%el_owner0_local_d, &
            this%n_points_local)
       call device_memcpy(this%el_owner0_local, this%el_owner0_local_d, &
            this%n_points_local, HOST_TO_DEVICE, sync = .true.)
    end if

    if (this%check_after_rst) then
       call this%check_points(this%x%x, this%y%x, this%z%x)
    end if

    call send_pe%free()
    call recv_pe%free()
  end subroutine global_interpolation_finalize_points

  !> Locate points among the elements owned by this rank.
  !! For each point, all local element candidates are found with the element
  !! finder, the reference coordinates are computed in every candidate with
  !! Newton iteration, and the best candidate is selected with `rst_cmp`
  !! (a candidate inside [-1-padding, 1+padding]^3 is preferred, ties broken
  !! by the smallest residual norm).
  !! This routine performs no MPI communication and can be called
  !! independently on each rank. It does not modify the point state of the
  !! object (n_points, xyz, rst, el_owner0, ..._local arrays).
  !! @param xyz Physical coordinates of the points, (3, n_points).
  !! @param n_points Number of points (may be zero).
  !! @param el_owner0 Best local element (0-indexed), -1 if the point has no
  !! local element candidate.
  !! @param rst Reference coordinates in el_owner0. Set to 10 if the point
  !! has no local element candidate.
  !! @param res Residual x(rst) - xyz (componentwise) in el_owner0. Set to 10
  !! if the point has no local element candidate.
  !! @param valid Optional. True if el_owner0 >= 0 and rst lies within
  !! [-1-padding, 1+padding]^3, i.e. the criterion used by `rst_cmp`.
  !! @param time_el_search Optional. Rank-local wall time (s) spent in the
  !! element candidate search and candidate coordinate preparation.
  !! @param time_newton Optional. Rank-local wall time (s) spent in the
  !! Newton iteration (including host/device transfers).
  subroutine global_interpolation_find_local_points(this, xyz, n_points, &
       el_owner0, rst, res, valid, time_el_search, time_newton, fast)
    class(global_interpolation_t), target, intent(inout) :: this
    integer, intent(in) :: n_points
    real(kind=rp), intent(in) :: xyz(3, n_points)
    integer, intent(out) :: el_owner0(n_points)
    real(kind=rp), intent(out) :: rst(3, n_points)
    real(kind=rp), intent(out) :: res(3, n_points)
    logical, intent(out), optional :: valid(n_points)
    real(kind=dp), intent(out), optional :: time_el_search
    real(kind=dp), intent(out), optional :: time_newton
    !> Optional (LPT entry points only): use the fused CPU Newton evaluation
    !! and, on device backends with native support, the device-controlled
    !! Newton iteration (see legendre_rst_finder_t%find). Default: original
    !! numerics and host-controlled iteration.
    logical, intent(in), optional :: fast
    type(stack_i4_t), target :: all_el_candidates
    integer, contiguous, pointer :: el_cands(:)
    integer :: i, j, ii, n_point_cand, cap
    real(kind=dp) :: time0, time1, time2

    time0 = MPI_Wtime()

    if (allocated(this%ws_ncand)) then
       if (size(this%ws_ncand) .lt. n_points) deallocate(this%ws_ncand)
    end if
    if (.not. allocated(this%ws_ncand)) &
         allocate(this%ws_ncand(max(1, n_points + n_points / 4)))

    !> Find element candidates at this rank, into the persistent candidate
    !! array ws_cand (also on the device for device backends)
    select type (el_find => this%el_finder)
    type is (cartesian_el_finder_t)
       call el_find%find_batch_array(xyz, n_points, this%ws_ncand, &
            this%ws_cand, this%ws_cand_d, n_point_cand)
    class default
       call all_el_candidates%init()
       call this%el_finder%find_batch(xyz, n_points, &
            all_el_candidates, this%ws_ncand)
       n_point_cand = all_el_candidates%size()
       if (allocated(this%ws_cand)) then
          if (size(this%ws_cand) .lt. n_point_cand) then
             if (NEKO_BCKND_DEVICE .eq. 1) &
                  call device_unmap(this%ws_cand, this%ws_cand_d)
             deallocate(this%ws_cand)
          end if
       end if
       if (.not. allocated(this%ws_cand)) then
          allocate(this%ws_cand(max(1, n_point_cand + n_point_cand / 4)))
          if (NEKO_BCKND_DEVICE .eq. 1) call device_map(this%ws_cand, &
               this%ws_cand_d, size(this%ws_cand))
       end if
       if (n_point_cand .gt. 0) then
          el_cands => all_el_candidates%array()
          this%ws_cand(1:n_point_cand) = el_cands(1:n_point_cand)
          if (NEKO_BCKND_DEVICE .eq. 1) then
             call device_memcpy(this%ws_cand, this%ws_cand_d, n_point_cand, &
                  HOST_TO_DEVICE, .false.)
          end if
       end if
       call all_el_candidates%free()
    end select

    if (n_point_cand .gt. 1e8) then
       print *, 'Warning, many point candidates on rank', this%pe_rank, &
            'cands:', n_point_cand, &
            'Consider increasing number of ranks'
    end if

    ! Persistent candidate workspaces (capacity based, never shrink)
    if (this%ws_x%size() .lt. n_point_cand) then
       cap = n_point_cand + n_point_cand / 4
       call this%ws_x%init(cap)
       call this%ws_y%init(cap)
       call this%ws_z%init(cap)
       call this%ws_resx%init(cap)
       call this%ws_resy%init(cap)
       call this%ws_resz%init(cap)
       call this%ws_rst%init(3, cap)
    end if

    ii = 0
    !> Copy xyz coords to each element candidate
    do i = 1 , n_points
       do j = 1, this%ws_ncand(i)
          ii = ii + 1
          this%ws_x%x(ii) = xyz(1,i)
          this%ws_y%x(ii) = xyz(2,i)
          this%ws_z%x(ii) = xyz(3,i)
       end do
    end do

    time1 = MPI_Wtime()

    ! Find rst within all element candidates for target xyz
    if (NEKO_BCKND_DEVICE .eq. 1 .and. n_point_cand .gt. 0) then
       call device_memcpy(this%ws_x%x, this%ws_x%x_d, n_point_cand, &
            HOST_TO_DEVICE, .false.)
       call device_memcpy(this%ws_y%x, this%ws_y%x_d, n_point_cand, &
            HOST_TO_DEVICE, .false.)
       call device_memcpy(this%ws_z%x, this%ws_z%x_d, n_point_cand, &
            HOST_TO_DEVICE, .false.)
    end if

    if (n_point_cand .gt. 0) then
       call this%rst_finder%find(this%ws_rst, &
            this%ws_x, this%ws_y, this%ws_z, &
            this%ws_cand, n_point_cand, &
            this%ws_resx, this%ws_resy, this%ws_resz, fused = fast, &
            looped = fast)
    end if
    if (NEKO_BCKND_DEVICE .eq. 1 .and. n_point_cand .gt. 0) then
       call device_memcpy(this%ws_rst%x, this%ws_rst%x_d, 3 * n_point_cand, &
            DEVICE_TO_HOST, .false.)
       call device_memcpy(this%ws_resx%x, this%ws_resx%x_d, n_point_cand, &
            DEVICE_TO_HOST, .false.)
       call device_memcpy(this%ws_resy%x, this%ws_resy%x_d, n_point_cand, &
            DEVICE_TO_HOST, .false.)
       call device_memcpy(this%ws_resz%x, this%ws_resz%x_d, n_point_cand, &
            DEVICE_TO_HOST, .true.)
    end if
    time2 = MPI_Wtime()

    ! Choose the best candidate at this rank
    associate(rst_c => this%ws_rst%x, resx => this%ws_resx%x, &
         resy => this%ws_resy%x, resz => this%ws_resz%x, &
         cands => this%ws_cand)
      ii = 0
      do i = 1 , n_points
         res(1,i) = 10.0
         res(2,i) = 10.0
         res(3,i) = 10.0
         rst(1,i) = 10.0
         rst(2,i) = 10.0
         rst(3,i) = 10.0
         el_owner0(i) = -1
         do j = 1, this%ws_ncand(i)
            ii = ii + 1
            if (rst_cmp(rst(:, i), rst_c(:, ii), &
                 res(:, i), [resx(ii), resy(ii), resz(ii)], &
                 this%padding)) then
               rst(1, i) = rst_c(1, ii)
               rst(2, i) = rst_c(2, ii)
               rst(3, i) = rst_c(3, ii)
               res(1,i) = resx(ii)
               res(2,i) = resy(ii)
               res(3,i) = resz(ii)
               el_owner0(i) = cands(ii)
            end if
         end do
      end do
    end associate

    if (present(valid)) then
       do i = 1, n_points
          valid(i) = el_owner0(i) .ge. 0 .and. &
               abs(rst(1,i)) .le. 1.0_xp + this%padding .and. &
               abs(rst(2,i)) .le. 1.0_xp + this%padding .and. &
               abs(rst(3,i)) .le. 1.0_xp + this%padding
       end do
    end if
    if (present(time_el_search)) time_el_search = time1 - time0
    if (present(time_newton)) time_newton = time2 - time1

  end subroutine global_interpolation_find_local_points

  !> Check the points for validity
  !! This is used to check that the points are valid and that the interpolation
  !! is correct. It checks that the points are within the tolerance.
  subroutine global_interpolation_check_points(this, x, y, z)
    class(global_interpolation_t), target, intent(inout) :: this
    real(kind=rp), intent(inout) :: x(:)
    real(kind=rp), intent(inout) :: y(:)
    real(kind=rp), intent(inout) :: z(:)
    integer :: i, j
    character(len=8000) :: log_buf
    real(kind=rp) :: xdiff, ydiff, zdiff
    logical :: isdiff
    type(vector_t) :: x_check, y_check, z_check

    ! Nothing to check, and no communication involved in the evaluation.
    ! Otherwise, all ranks must evaluate (point-to-point exchange).
    if (this%all_points_local .and. this%n_points .eq. 0) return
    call x_check%init(this%n_points)
    call y_check%init(this%n_points)
    call z_check%init(this%n_points)
    call this%evaluate_array(x_check%x, x)
    call this%evaluate_array(y_check%x, y)
    call this%evaluate_array(z_check%x, z)
    ! With all points local, the device backends evaluate directly into the
    ! device copy of the result.
    if (NEKO_BCKND_DEVICE .eq. 1 .and. this%all_points_local) then
       call x_check%copy_from(DEVICE_TO_HOST, .false.)
       call y_check%copy_from(DEVICE_TO_HOST, .false.)
       call z_check%copy_from(DEVICE_TO_HOST, .true.)
    end if
    write(log_buf, '(A)') 'Checking validity of points.'
    call neko_log%message(log_buf)
    j = 0
    do i = 1 , this%n_points
       ! Check validity of points
       isdiff = .false.
       xdiff = x_check%x(i)-this%xyz(1,i)
       ydiff = y_check%x(i)-this%xyz(2,i)
       zdiff = z_check%x(i)-this%xyz(3,i)
       isdiff = norm2(real([xdiff, ydiff, zdiff], xp)) > this%tolerance
       if (isdiff) then
          write(*, *) 'Point ', i, 'at rank ', this%pe_rank, &
               'with coordinates: ', &
               this%xyz(1, i), this%xyz(2, i), this%xyz(3, i), &
               'Differ from interpolated coords: ', &
               x_check%x(i), y_check%x(i), z_check%x(i), &
               'Actual difference: ', &
               xdiff, ydiff, zdiff, norm2(real([xdiff, ydiff, zdiff], xp)), &
               'Process, element: ', &
               this%pe_owner(i), this%el_owner0(i)+1, &
               'Calculated rst: ', &
               this%rst(1,i), this%rst(2,i), this%rst(3,i)
          j = j + 1
       end if
    end do
    call x_check%free()
    call y_check%free()
    call z_check%free()

  end subroutine global_interpolation_check_points

  !> Finds the corresponding r,s,t coordinates
  !! in the correct global element as well as which process that owns the point.
  !! After this the values at these points can be evaluated.
  !! @param x The x-coordinates of the points.
  !! @param y The y-coordinates of the points.
  !! @param z The z-coordinates of the points.
  !! @param n_points The number of points.
  subroutine global_interpolation_find_coords(this, x, y, z, n_points)
    class(global_interpolation_t), intent(inout) :: this
    integer :: n_points
    !!Perhaps this should be kind dp
    !!this is to get around that x,y,z often is 4 dimensional...
    !!Should maybe add interface for 1d aswell
    real(kind=rp) :: x(n_points,1,1,1)
    real(kind=rp) :: y(n_points,1,1,1)
    real(kind=rp) :: z(n_points,1,1,1)
    integer :: i

    call this%free_points()
    call this%free_points_local()

    this%n_points = n_points

    call global_interpolation_init_point_arrays(this)

    !Deepcopy of coordinates
    do i = 1, n_points
       this%xyz(1, i) = x(i,1,1,1)
       this%xyz(2, i) = y(i,1,1,1)
       this%xyz(3, i) = z(i,1,1,1)
    end do

    call global_interpolation_find_common(this)

  end subroutine global_interpolation_find_coords
  !> Finds the corresponding r,s,t coordinates
  !! in the correct global element as well as which process that owns the point.
  !! After this the values at these points can be evaluated.
  !! @param x The x-coordinates of the points.
  !! @param y The y-coordinates of the points.
  !! @param z The z-coordinates of the points.
  !! @param n_points The number of points.
  subroutine global_interpolation_find_coords1d(this, x, y, z, n_points)
    class(global_interpolation_t), intent(inout) :: this
    integer :: n_points
    real(kind=rp) :: x(n_points)
    real(kind=rp) :: y(n_points)
    real(kind=rp) :: z(n_points)
    integer :: i

    call this%free_points()
    call this%free_points_local()

    this%n_points = n_points

    call global_interpolation_init_point_arrays(this)

    !Deepcopy of coordinates
    do i = 1, n_points
       this%xyz(1, i) = x(i)
       this%xyz(2, i) = y(i)
       this%xyz(3, i) = z(i)
    end do

    call global_interpolation_find_common(this)

  end subroutine global_interpolation_find_coords1d

  !> Locate points in given elements of this rank: one Newton solve per
  !! point (existing rst finder, initial guess, tolerance and iteration
  !! limit), no element search, no communication. Does not modify the point
  !! state of the object; only the find_local_points workspaces are reused.
  !! @param x, y, z Coordinates of the points.
  !! @param n Number of points (may be zero).
  !! @param el Local elements (0-based, in [0, nelv)) to search in.
  !! @param rst Resulting reference coordinates.
  !! @param res Resulting residual x(rst) - xyz.
  !! @param located True if the point lies inside its element:
  !! |r|,|s|,|t| <= 1 + tolerance and the residual norm is
  !! <= tolerance * max(1, |xyz|). This is stricter than the padded validity
  !! criterion, so located points also satisfy it.
  subroutine global_interpolation_find_in_elements(this, x, y, z, n, el, &
       rst, res, located, rst_guess)
    class(global_interpolation_t), target, intent(inout) :: this
    integer, intent(in) :: n
    real(kind=rp), intent(in) :: x(n), y(n), z(n)
    integer, intent(in) :: el(n)
    real(kind=rp), intent(out) :: rst(3, n), res(3, n)
    logical, intent(out) :: located(n)
    !> Optional initial guesses of the Newton iteration (warm start), e.g.
    !! the previous reference coordinates of the points in el. Without it
    !! the iteration starts from the element centre as usual.
    real(kind=rp), intent(in), optional :: rst_guess(3, n)
    real(kind=xp) :: lim
    integer :: i

    if (n .eq. 0) return
    call global_interpolation_reserve_ws(this, n)
    this%ws_x%x(1:n) = x
    this%ws_y%x(1:n) = y
    this%ws_z%x(1:n) = z
    this%ws_cand(1:n) = el
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_memcpy(this%ws_x%x, this%ws_x%x_d, n, &
            HOST_TO_DEVICE, .false.)
       call device_memcpy(this%ws_y%x, this%ws_y%x_d, n, &
            HOST_TO_DEVICE, .false.)
       call device_memcpy(this%ws_z%x, this%ws_z%x_d, n, &
            HOST_TO_DEVICE, .false.)
       call device_memcpy(this%ws_cand, this%ws_cand_d, n, &
            HOST_TO_DEVICE, .false.)
    end if
    if (present(rst_guess)) then
       this%ws_rst%x(:, 1:n) = rst_guess
       if (NEKO_BCKND_DEVICE .eq. 1) then
          call device_memcpy(this%ws_rst%x, this%ws_rst%x_d, 3 * n, &
               HOST_TO_DEVICE, .false.)
       end if
       call this%rst_finder%find_from_guess(this%ws_rst, this%ws_x, &
            this%ws_y, this%ws_z, this%ws_cand, n, this%ws_resx, &
            this%ws_resy, this%ws_resz, fused = .true., looped = .true.)
    else
       call this%rst_finder%find(this%ws_rst, this%ws_x, this%ws_y, &
            this%ws_z, this%ws_cand, n, this%ws_resx, this%ws_resy, &
            this%ws_resz, fused = .true., looped = .true.)
    end if
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_memcpy(this%ws_rst%x, this%ws_rst%x_d, 3 * n, &
            DEVICE_TO_HOST, .false.)
       call device_memcpy(this%ws_resx%x, this%ws_resx%x_d, n, &
            DEVICE_TO_HOST, .false.)
       call device_memcpy(this%ws_resy%x, this%ws_resy%x_d, n, &
            DEVICE_TO_HOST, .false.)
       call device_memcpy(this%ws_resz%x, this%ws_resz%x_d, n, &
            DEVICE_TO_HOST, .true.)
    end if

    lim = 1.0_xp + this%tolerance
    do i = 1, n
       rst(:, i) = this%ws_rst%x(:, i)
       res(1, i) = this%ws_resx%x(i)
       res(2, i) = this%ws_resy%x(i)
       res(3, i) = this%ws_resz%x(i)
       located(i) = abs(rst(1, i)) .le. lim .and. &
            abs(rst(2, i)) .le. lim .and. abs(rst(3, i)) .le. lim .and. &
            norm2(real(res(:, i), xp)) .le. this%tolerance * &
            max(1.0_xp, norm2(real([x(i), y(i), z(i)], xp)))
    end do
  end subroutine global_interpolation_find_in_elements

  !> LPT opt-in finalization: all n points are owned by this rank in their
  !! input order, and their final local elements (0-based) and reference
  !! coordinates are device-resident (el_d, rst_d (3, n)). Sets up the state
  !! used by the evaluation (all_points_local) without rebuilding it:
  !! identity rank maps (rebuilt only when they are not the identity for n
  !! points already), a persistently mapped el_owner0_local whose device copy
  !! receives el_d (device-to-device), and the interpolation weights
  !! recomputed from rst_d in persistent buffers (local_interpolator_t%
  !! refresh_device). No collective communication.
  !! @note The host copies of the point data (xyz, rst, el_owner0, pe_owner,
  !! xyz_local, rst_local and the host values of el_owner0_local) are not
  !! updated: the device data are authoritative. The validity check
  !! (check_after_rst) is not repeated, the locations having been validated
  !! by the caller. Any other point search resets this state.
  !! @param n Number of points (may be zero).
  !! @param el_d Device array of the local elements, n integers.
  !! @param rst_d Device array of the reference coordinates, 3*n reals.
  subroutine global_interpolation_set_local_locations_device(this, n, el_d, &
       rst_d)
    class(global_interpolation_t), target, intent(inout) :: this
    integer, intent(in) :: n
    type(c_ptr), intent(inout) :: el_d
    type(c_ptr), intent(in) :: rst_d
    integer :: i, me, cap

    if (NEKO_BCKND_DEVICE .ne. 1) &
         call neko_error('set_local_locations_device requires a device backend')
    me = this%pe_rank
    this%n_points = n
    this%n_points_local = n
    this%all_points_local = .true.

    ! Identity rank maps (only rebuilt when needed)
    if (.not. this%lpt_identity_maps .or. &
         this%points_at_pe(me)%size() .ne. n) then
       do i = 0, this%pe_size - 1
          call this%points_at_pe(i)%clear()
       end do
       call this%points_at_pe(me)%push_array([(i, i = 1, n)])
       this%n_points_pe = 0
       this%n_points_pe(me) = n
       this%n_points_pe_local = this%n_points_pe
       this%n_points_offset_pe(0) = 0
       do i = 1, this%pe_size - 1
          this%n_points_offset_pe(i) = this%n_points_offset_pe(i-1) + &
               this%n_points_pe(i-1)
       end do
       this%n_points_offset_pe_local = this%n_points_offset_pe
       this%lpt_identity_maps = .true.
    end if

    ! Element indices for the evaluation (persistently mapped, capacity
    ! based; filled on the device)
    if (allocated(this%el_owner0_local)) then
       if (size(this%el_owner0_local) .lt. max(n, 1)) then
          call device_unmap(this%el_owner0_local, this%el_owner0_local_d)
          deallocate(this%el_owner0_local)
       end if
    end if
    if (.not. allocated(this%el_owner0_local)) then
       cap = max(n + n / 4, 1)
       allocate(this%el_owner0_local(cap))
       this%el_owner0_local = 0
       call device_map(this%el_owner0_local, this%el_owner0_local_d, cap)
    end if
    if (n .gt. 0) then
       call device_memcpy(this%el_owner0_local_d, el_d, &
            int(n, c_size_t) * c_sizeof(n), DEVICE_TO_DEVICE, .false.)
    end if

    ! Interpolation weights from the device reference coordinates
    call this%local_interp%refresh_device(this%Xh, rst_d, n)
  end subroutine global_interpolation_set_local_locations_device

  !> Release the point-search workspaces (find_local_points candidate
  !! arrays, element finder and Newton work arrays).
  subroutine global_interpolation_release_ws(this)
    class(global_interpolation_t), target, intent(inout) :: this

    if (allocated(this%ws_cand)) then
       if (NEKO_BCKND_DEVICE .eq. 1) &
            call device_unmap(this%ws_cand, this%ws_cand_d)
       deallocate(this%ws_cand)
    end if
    if (allocated(this%ws_ncand)) deallocate(this%ws_ncand)
    call this%ws_x%free()
    call this%ws_y%free()
    call this%ws_z%free()
    call this%ws_resx%free()
    call this%ws_resy%free()
    call this%ws_resz%free()
    call this%ws_rst%free()
    if (allocated(this%el_finder)) then
       select type (el_find => this%el_finder)
       type is (cartesian_el_finder_t)
          call el_find%free_workspace()
       end select
    end if
    call this%rst_finder%free_workspace()
  end subroutine global_interpolation_release_ws

  !> Grow the find_local_points workspaces to hold n candidates (same
  !! capacity policy as find_local_points). Used by find_in_elements.
  subroutine global_interpolation_reserve_ws(this, n)
    class(global_interpolation_t), target, intent(inout) :: this
    integer, intent(in) :: n
    integer :: cap

    cap = n + n / 4
    if (allocated(this%ws_cand)) then
       if (size(this%ws_cand) .lt. n) then
          if (NEKO_BCKND_DEVICE .eq. 1) &
               call device_unmap(this%ws_cand, this%ws_cand_d)
          deallocate(this%ws_cand)
       end if
    end if
    if (.not. allocated(this%ws_cand)) then
       allocate(this%ws_cand(max(1, cap)))
       if (NEKO_BCKND_DEVICE .eq. 1) call device_map(this%ws_cand, &
            this%ws_cand_d, size(this%ws_cand))
    end if
    if (this%ws_x%size() .lt. n) then
       call this%ws_x%init(cap)
       call this%ws_y%init(cap)
       call this%ws_z%init(cap)
       call this%ws_resx%init(cap)
       call this%ws_resy%init(cap)
       call this%ws_resz%init(cap)
       call this%ws_rst%init(3, cap)
    end if
  end subroutine global_interpolation_reserve_ws

  !> Local-first point location.
  !! Produces the same state as `find_points` (per-point pe_owner,
  !! el_owner0 and rst in the input order, the rank maps used by
  !! `init_redist_comm`, the local arrays and the evaluation setup), but
  !! avoids the global PE search when the points are already on the rank
  !! that owns them, which is the common case for particle tracking.
  !!
  !! 1. Every point is located among the elements of this rank
  !!    (`find_local_points`). A point is accepted locally if its best local
  !!    candidate is valid under the criterion used by `rst_cmp`
  !!    (|r|,|s|,|t| <= 1 + padding) and the Newton residual norm is
  !!    <= tolerance * max(1, |xyz|) (guards against unconverged Newton
  !!    iterations). Other points are unresolved.
  !! 2. The global number of unresolved points is computed with one
  !!    MPI_Allreduce. All ranks take the same branch.
  !! 3. If it is zero, the PE search, all communicator setup and coordinate
  !!    exchange are skipped; all points are owned by this rank in their
  !!    input order and all_points_local is set.
  !! 4. Otherwise the global ownership resolution of `find_points` is run
  !!    on the unresolved subset only (all ranks participate), its results
  !!    are scattered back to the input ordering, and the standard
  !!    redistribution (rank maps) and evaluation setup are run on the full
  !!    set of points.
  !!
  !! Ownership tie-breaking: a point accepted locally is always owned by the
  !! calling rank. The global search instead compares the valid candidates
  !! of all ranks with `rst_cmp`, i.e. by the smallest residual norm (which
  !! for converged points is at round-off level). For points on, or within
  !! the padding of, a face shared by two ranks it may therefore assign the
  !! point to the other rank. Both choices satisfy the same validity
  !! criterion (|rst| <= 1 + padding), which is the same criterion that
  !! already decides between neighbouring elements within one rank.
  !! @param x The x-coordinates of the points.
  !! @param y The y-coordinates of the points.
  !! @param z The z-coordinates of the points.
  !! @param n_points The number of points on this rank (may be zero).
  !! @param known Optional. Points already located by the caller on this
  !! rank (e.g. with find_points_in_elements); they are not searched again.
  !! The following arguments must be present together with known.
  !! @param el_known Local element (0-based) of the known points.
  !! @param rst_known Reference coordinates of the known points.
  !! @param res_known Residuals of the known points.
  !! @param n_solves Optional, number of Newton solves (element candidates)
  !! performed by the local element search of this call.
  !! @param verbose Optional, write the log section (default true).
  subroutine global_interpolation_find_local_first(this, x, y, z, n_points, &
       known, el_known, rst_known, res_known, n_solves, verbose)
    class(global_interpolation_t), target, intent(inout) :: this
    integer, intent(in) :: n_points
    real(kind=rp), intent(in) :: x(n_points)
    real(kind=rp), intent(in) :: y(n_points)
    real(kind=rp), intent(in) :: z(n_points)
    logical, intent(in), optional :: known(n_points)
    integer, intent(in), optional :: el_known(n_points)
    real(kind=rp), intent(in), optional :: rst_known(3, n_points)
    real(kind=rp), intent(in), optional :: res_known(3, n_points)
    integer, intent(out), optional :: n_solves
    logical, intent(in), optional :: verbose
    logical :: verb
    real(kind=rp), allocatable :: res(:,:), xyz_sub(:,:), rst_sub(:,:)
    real(kind=rp), allocatable :: res_sub(:,:)
    integer, allocatable :: unres_idx(:), pe_sub(:), el_sub(:)
    logical, allocatable :: valid_sub(:)
    integer :: i, k, n_unres, ierr, n_unknown
    integer :: counts(3)
    real(kind=dp) :: t0, t1, t2, t3, t_setup, t_find, t_class
    real(kind=dp) :: t_pack
    real(kind=dp) :: t_el, t_newton
    logical, allocatable :: valid(:)
    character(len=8000) :: log_buf

    verb = .true.
    if (present(verbose)) verb = verbose
    t0 = MPI_Wtime()
    if (verb) call neko_log%section('Global Interpolation')
    write(log_buf, '(A)') 'Global interpolation, finding points (local first)'
    if (verb) call neko_log%message(log_buf)
    call this%free_points()
    call this%free_points_local()
    this%n_points = n_points
    call global_interpolation_init_point_arrays(this)
    do i = 1, n_points
       this%xyz(1, i) = x(i)
       this%xyz(2, i) = y(i)
       this%xyz(3, i) = z(i)
    end do

    ! 1. Local location of all points (no communication)
    t_setup = MPI_Wtime()
    allocate(res(3, n_points), valid(n_points))
    if (.not. present(known)) then
       call this%find_local_points(this%xyz, n_points, this%el_owner0, &
            this%rst, res, valid, time_el_search = t_el, &
            time_newton = t_newton, fast = .true.)
       n_unknown = n_points
    else
       ! Only the points not located by the caller are searched; the
       ! results are scattered back into the input ordering.
       n_unknown = count(.not. known)
       allocate(unres_idx(n_unknown), xyz_sub(3, n_unknown))
       allocate(el_sub(n_unknown), rst_sub(3, n_unknown))
       allocate(res_sub(3, n_unknown), valid_sub(n_unknown))
       k = 0
       do i = 1, n_points
          if (known(i)) then
             this%el_owner0(i) = el_known(i)
             this%rst(:, i) = rst_known(:, i)
             res(:, i) = res_known(:, i)
             valid(i) = .true.
          else
             k = k + 1
             unres_idx(k) = i
             xyz_sub(:, k) = this%xyz(:, i)
          end if
       end do
       call this%find_local_points(xyz_sub, n_unknown, el_sub, rst_sub, &
            res_sub, valid_sub, time_el_search = t_el, &
            time_newton = t_newton, fast = .true.)
       do k = 1, n_unknown
          i = unres_idx(k)
          this%el_owner0(i) = el_sub(k)
          this%rst(:, i) = rst_sub(:, k)
          res(:, i) = res_sub(:, k)
          valid(i) = valid_sub(k)
       end do
       deallocate(unres_idx, xyz_sub, el_sub, rst_sub, res_sub, valid_sub)
    end if
    if (present(n_solves)) then
       n_solves = 0
       if (n_unknown .gt. 0) n_solves = sum(this%ws_ncand(1:n_unknown))
    end if
    t_find = MPI_Wtime()
    ! Classification (host; the candidate results are on the host already):
    ! a point is accepted if valid and its residual is small.
    n_unres = 0
    do i = 1, n_points
       if (valid(i)) then
          valid(i) = norm2(real(res(:, i), xp)) .le. this%tolerance * &
               max(1.0_xp, norm2(real(this%xyz(:, i), xp)))
       end if
       if (valid(i)) then
          this%pe_owner(i) = this%pe_rank
       else
          n_unres = n_unres + 1
       end if
    end do
    ! Stable compaction of the unresolved point indices
    allocate(unres_idx(n_unres))
    if (n_unres .gt. 0) then
       k = 0
       do i = 1, n_points
          if (.not. valid(i)) then
             k = k + 1
             unres_idx(k) = i
          end if
       end do
    end if
    deallocate(res, valid)
    t_class = MPI_Wtime()

    ! 2. Global number of locally resolved / unresolved points
    counts(1) = n_points - n_unres
    counts(2) = n_unres
    counts(3) = n_points - n_unknown
    call MPI_Allreduce(MPI_IN_PLACE, counts, 3, MPI_INTEGER, MPI_SUM, &
         this%comm, ierr)
    t1 = MPI_Wtime()
    t_pack = 0.0_dp

    write(log_buf, '(A,E15.7)') &
         'Element candidates found, now time for finding rst, time ' // &
         'since start of find_points (s):', t_setup - t0 + t_el
    if (verb) call neko_log%message(log_buf)
    write(log_buf, '(A,E15.7)') &
         'Found rst with Newton iteration, time (s):', t_newton
    if (verb) call neko_log%message(log_buf)
    write(log_buf, '(A)') &
         'Checking validity of points and choosing best candidates.'
    if (verb) call neko_log%message(log_buf)
    write(log_buf, '(A,E15.7)') &
         'Chose best candidates and classified points, time (s):', &
         t_class - t_find + (t_find - t_setup - t_el - t_newton)
    if (verb) call neko_log%message(log_buf)
    if (present(known)) then
       write(log_buf, '(A,I0,A,I0)') &
            'Points located by the caller (not searched): ', &
            counts(3), ', searched: ', counts(1) + counts(2) - counts(3)
       if (verb) call neko_log%message(log_buf)
    end if
    write(log_buf, '(A,I0,A,I0,A,F7.3,A)') &
         'Points located on their current rank: ', counts(1), &
         ', unresolved: ', counts(2), ' (', 100.0_dp * &
         real(counts(2), dp) / real(max(1, counts(1) + counts(2)), dp), ' %)'
    if (verb) call neko_log%message(log_buf)
    write(log_buf, '(A,E15.7)') &
         'Local point location done, time since start of find_points (s):', &
         t1 - t0
    if (verb) call neko_log%message(log_buf)

    if (counts(2) .eq. 0) then
       ! 3. Every point is owned by this rank, in input order. Build the
       !    rank maps exactly as redist_owned would for this case.
       t2 = t1
       do i = 0, this%pe_size - 1
          call this%points_at_pe(i)%clear()
       end do
       call this%points_at_pe(this%pe_rank)%push_array( &
            [(i, i = 1, n_points)])
       this%n_points_pe = 0
       this%n_points_pe(this%pe_rank) = n_points
       this%n_points_pe_local = this%n_points_pe
       this%n_points_offset_pe(0) = 0
       do i = 1, this%pe_size - 1
          this%n_points_offset_pe(i) = this%n_points_offset_pe(i-1) + &
               this%n_points_pe(i-1)
       end do
       this%n_points_offset_pe_local = this%n_points_offset_pe
       this%n_points_local = n_points
       call global_interpolation_ensure_local_size(this, n_points)
       if (n_points .gt. 0) then
          this%xyz_local(:, 1:n_points) = this%xyz
          this%rst_local(:, 1:n_points) = this%rst
          this%el_owner0_local(1:n_points) = this%el_owner0
       end if
       call global_interpolation_finalize_points(this, .true.)
    else
       ! 4. Global fallback for the unresolved subset (collective)
       write(log_buf, '(A)') &
            'Global search for the unresolved points'
       if (verb) call neko_log%message(log_buf)
       allocate(xyz_sub(3, n_unres), rst_sub(3, n_unres))
       allocate(pe_sub(n_unres), el_sub(n_unres))
       do k = 1, n_unres
          xyz_sub(:, k) = this%xyz(:, unres_idx(k))
       end do
       t_pack = MPI_Wtime() - t1
       call global_interpolation_resolve_owners(this, xyz_sub, n_unres, &
            pe_sub, el_sub, rst_sub, real(t0, rp))
       t2 = MPI_Wtime()

       do k = 1, n_unres
          i = unres_idx(k)
          this%pe_owner(i) = pe_sub(k)
          this%el_owner0(i) = el_sub(k)
          this%rst(:, i) = rst_sub(:, k)
       end do
       deallocate(xyz_sub, rst_sub, pe_sub, el_sub)
       call global_interpolation_redist_owned(this)
       call global_interpolation_finalize_points(this, .false., &
            persistent = .true.)
    end if
    deallocate(unres_idx)
    t3 = MPI_Wtime()

    if (counts(2) .eq. 0) then
       write(log_buf, '(A)') &
            'No unresolved points, global search skipped.'
       if (verb) call neko_log%message(log_buf)
    else
       write(log_buf, '(A,E15.7)') &
            'Packed unresolved points, time (s):', t_pack
       if (verb) call neko_log%message(log_buf)
       write(log_buf, '(A,E15.7)') &
            'Global search for unresolved points, time (s):', t2 - t1
       if (verb) call neko_log%message(log_buf)
    end if
    write(log_buf, '(A,E15.7)') &
         'Merged local and global results, time (s):', t3 - t2
    if (verb) call neko_log%message(log_buf)
    write(log_buf, '(A,E15.7)') 'Global interpolation find points ' // &
         'done, time (s):', t3 - t0
    if (verb) call neko_log%message(log_buf)
    if (verb) call neko_log%end_section()
    if (verb) call neko_log%newline()


  end subroutine global_interpolation_find_local_first


  subroutine global_interpolation_init_point_arrays(this)
    class(global_interpolation_t) :: this

    if (allocated(this%xyz)) deallocate(this%xyz)
    if (allocated(this%rst)) deallocate(this%rst)
    if (allocated(this%pe_owner)) deallocate(this%pe_owner)
    if (allocated(this%el_owner0)) deallocate(this%el_owner0)

    allocate(this%pe_owner(this%n_points))
    allocate(this%el_owner0(this%n_points))
    allocate(this%xyz(3, this%n_points))
    allocate(this%rst(3, this%n_points))
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_map(this%el_owner0, this%el_owner0_d, this%n_points)
    end if

  end subroutine global_interpolation_init_point_arrays

  !> Finds the corresponding r,s,t coordinates
  !! in the correct global element as well as which process that owns the point.
  !! After this the values at these points can be evaluated.
  !! If the locations of the points change this must be called again.
  !! @param xyz The coordinates of the points.
  !! @param n_points The number of points.
  subroutine global_interpolation_find_xyz(this, xyz, n_points)
    class(global_interpolation_t), intent(inout) :: this
    integer, intent(in) :: n_points
    !!Perhaps this should be kind dp
    real(kind=rp), intent(inout) :: xyz(3, n_points)


    call this%free_points()
    call this%free_points_local()

    this%n_points = n_points

    call global_interpolation_init_point_arrays(this)

    !> make deep copy incase xyz goes out of scope or deallocated
    call copy(this%xyz, xyz, 3 * n_points)

    call global_interpolation_find_common(this)

  end subroutine global_interpolation_find_xyz

  !> Finds the corresponding r,s,t coordinates and redistributes the points to
  !! the owning rank in the correct global element as well as which process
  !! that owns the point.
  !! There will be some redundancy as for example xyz and xyz_local
  !! will have the same values
  !! After this the values at these points can be evaluated without MPI.
  !! @param xyz The coordinates of the points.
  !! @param n_points The number of points.
  subroutine global_interpolation_find_and_redist(this, xyz, n_points)
    class(global_interpolation_t), intent(inout) :: this
    integer, intent(inout) :: n_points
    !!Perhaps this should be kind dp
    real(kind=rp), allocatable, intent(inout) :: xyz(:,:)


    call this%free_points()
    call this%free_points_local()


    this%n_points = n_points
    call global_interpolation_init_point_arrays(this)

    !> make deep copy incase xyz goes out of scope or deallocated
    call copy(this%xyz, xyz, 3 * n_points)

    call global_interpolation_find_common(this)
    call this%free_points()
    this%n_points = this%n_points_local
    n_points = this%n_points_local
    call global_interpolation_init_point_arrays(this)
    if (allocated(xyz)) then
       deallocate(xyz)
    end if
    allocate(xyz(3, n_points))

    call copy(xyz, this%xyz_local, 3*n_points)
    call copy(this%rst, this%rst_local, 3*n_points)
    call copy(this%xyz, this%xyz_local, 3*n_points)
    this%pe_owner = this%pe_rank
    ! Candidate storage can exceed the final number of owned points.
    ! Keep the mapped destination allocation when copying the owned prefix.
    this%el_owner0(:) = this%el_owner0_local(1:this%n_points)
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_memcpy(this%el_owner0, this%el_owner0_d, &
            this%n_points, HOST_TO_DEVICE, sync = .true.)
    end if
    this%all_points_local = .true.

  end subroutine global_interpolation_find_and_redist

  !> Build a communicator that redistributes point-wise payloads from the
  !! original point ordering to the local owned-point ordering created by
  !! find_points_and_redist.
  subroutine global_interpolation_init_redist_comm(this, redist_comm)
    class(global_interpolation_t), intent(inout) :: this
    type(glb_intrp_comm_t), intent(inout) :: redist_comm
    type(stack_i4_t) :: send_pe
    type(stack_i4_t) :: recv_pe
    integer, pointer :: point_ids(:) => null()
    integer :: rank
    integer :: i

    call send_pe%init()
    call recv_pe%init()
    call redist_comm%init_dofs(this%pe_size)

    do rank = 0, this%pe_size - 1
       if (this%n_points_pe(rank) .gt. 0) then
          call send_pe%push(rank)
          point_ids => this%points_at_pe(rank)%array()
          do i = 1, this%n_points_pe(rank)
             call redist_comm%send_dof(rank)%push(point_ids(i))
          end do
       end if
       if (this%n_points_pe_local(rank) .gt. 0) then
          call recv_pe%push(rank)
          do i = 1, this%n_points_pe_local(rank)
             call redist_comm%recv_dof(rank)%push( &
                  this%n_points_offset_pe_local(rank) + i)
          end do
       end if
    end do

    call redist_comm%init(send_pe, recv_pe, this%comm)
    nullify(point_ids)
    call send_pe%free()
    call recv_pe%free()
  end subroutine global_interpolation_init_redist_comm

  !> Evaluate the interpolated value in a masked field
  !! @param interp_values Array of values in the given points.
  !! @param field Array of values used for interpolation.
  !! @param mask Mask for the field. Should coincide to that given at
  !! initialization of the global_interpolation object.
  subroutine global_interpolation_evaluate_masked(this, interp_values, &
       field, mask)
    class(global_interpolation_t), target, intent(inout) :: this
    real(kind=rp), intent(inout), target :: interp_values(this%n_points)
    real(kind=rp), intent(inout), target :: field(this%n_dof)
    type(mask_t), intent(in) :: mask

    call vector_masked_gather_copy(this%masked_field, field, mask, this%n_dof)
    call this%evaluate_array(interp_values, this%masked_field%x)

  end subroutine global_interpolation_evaluate_masked

  !> Evalute the interpolated value in the points given a field
  !! @param interp_values Array of values in the given points.
  !! @param field Array of values used for interpolation.
  subroutine global_interpolation_evaluate(this, interp_values, field)
    class(global_interpolation_t), target, intent(inout) :: this
    real(kind=rp), intent(inout), target :: interp_values(this%n_points)
    real(kind=rp), intent(inout), target :: field(this%nelv*this%Xh%lxyz)
    type(c_ptr) :: interp_d

    if (.not. this%all_points_local) then
       if (NEKO_BCKND_DEVICE .eq. 1) then
          call this%local_interp%evaluate_device(this%temp_local%x_d, &
               this%el_owner0_local_d, device_get_ptr(field))
          call device_memcpy(this%temp_local%x, this%temp_local%x_d, &
               this%n_points_local, DEVICE_TO_HOST, .true.)
       else
          call this%local_interp%evaluate(this%temp_local%x, &
               this%el_owner0_local, field, this%nelv)
       end if
       interp_values = 0.0_rp
       call this%glb_intrp_comm%sendrecv(this%temp_local%x, interp_values, &
            this%n_points_local, this%n_points)
       if (NEKO_BCKND_DEVICE .eq. 1 .and. this%n_points .gt. 0) then
          interp_d = device_get_ptr(interp_values)
          call device_memcpy(interp_values, interp_d, &
               this%n_points, HOST_TO_DEVICE, .false.)
       end if
    else
       if (NEKO_BCKND_DEVICE .eq. 1) then
          call this%local_interp%evaluate_device(device_get_ptr(interp_values), &
               this%el_owner0_local_d, device_get_ptr(field))
       else
          call this%local_interp%evaluate(interp_values, &
               this%el_owner0_local, field, this%nelv)
       end if
    end if

  end subroutine global_interpolation_evaluate

  !> Evaluate the field on the host, regardless of the configured backend.
  subroutine global_interpolation_evaluate_host(this, interp_values, field)
    class(global_interpolation_t), intent(inout) :: this
    real(kind=rp), intent(inout) :: interp_values(this%n_points)
    real(kind=rp), intent(inout) :: field(this%nelv*this%Xh%lxyz)

    if (.not. this%all_points_local) then
       call this%local_interp%evaluate_host(this%temp_local%x, &
            this%el_owner0_local, field, this%nelv)
       interp_values = 0.0_rp
       call this%glb_intrp_comm%sendrecv(this%temp_local%x, interp_values, &
            this%n_points_local, this%n_points)
    else
       call this%local_interp%evaluate_host(interp_values, &
            this%el_owner0_local, field, this%nelv)
    end if

  end subroutine global_interpolation_evaluate_host

  subroutine global_interpolation_evaluate_vector_field(this, interp_values, &
       field)
    class(global_interpolation_t), target, intent(inout) :: this
    type(vector_t), intent(inout) :: interp_values
    type(field_t), intent(inout) :: field
    call global_interpolation_evaluate_vector(this, interp_values, &
         field%x(1,1,1,1), field%x_d)
  end subroutine global_interpolation_evaluate_vector_field

  subroutine global_interpolation_evaluate_vector_vector(this, interp_values, &
       field)
    class(global_interpolation_t), target, intent(inout) :: this
    type(vector_t), intent(inout) :: interp_values
    type(vector_t), intent(inout) :: field
    call global_interpolation_evaluate_vector(this, interp_values, &
         field%x(1), field%x_d)
  end subroutine global_interpolation_evaluate_vector_vector

  subroutine global_interpolation_evaluate_vector(this, interp_values, &
       field, field_d)
    class(global_interpolation_t), target, intent(inout) :: this
    type(vector_t), intent(inout) :: interp_values
    real(kind=rp), intent(inout) :: field(this%nelv*this%Xh%lxyz)
    type(c_ptr), intent(in) :: field_d
    real(kind=rp) :: recv_dummy(1)
    if (.not. this%all_points_local) then
       if (NEKO_BCKND_DEVICE .eq. 1) then
          call this%local_interp%evaluate_device(this%temp_local%x_d, &
               this%el_owner0_local_d, field_d)
          call device_memcpy(this%temp_local%x, this%temp_local%x_d, &
               this%n_points_local, DEVICE_TO_HOST, .true.)
       else
          call this%local_interp%evaluate(this%temp_local%x, &
               this%el_owner0_local, field, this%nelv)
       end if
       ! With no points on this rank the (empty) vector has no storage, but
       ! the rank must still take part in the point-to-point exchange.
       if (this%n_points .gt. 0) then
          interp_values%x = 0.0_rp
          call this%glb_intrp_comm%sendrecv(this%temp_local%x, &
               interp_values%x, this%n_points_local, this%n_points)
          if (NEKO_BCKND_DEVICE .eq. 1) then
             call device_memcpy(interp_values%x, interp_values%x_d, &
                  this%n_points, HOST_TO_DEVICE, .false.)
          end if
       else
          call this%glb_intrp_comm%sendrecv(this%temp_local%x, recv_dummy, &
               this%n_points_local, 0)
       end if
    else
       if (NEKO_BCKND_DEVICE .eq. 1) then
          call this%local_interp%evaluate_device(interp_values%x_d, &
               this%el_owner0_local_d, field_d)
       else
          call this%local_interp%evaluate(interp_values%x, &
               this%el_owner0_local, field, this%nelv)
       end if
    end if
  end subroutine global_interpolation_evaluate_vector


  !> Compares two sets of rst coordinates and checks whether rst2 is
  !! better than rst1 given a tolerance res1 and res2 are the
  !! distances to the interpolated xyz coordinate and true xyz coord
  !! for point 1 and 2 tol specifies the range for the rst coordinate
  !! to be within: (r,s,t) in (-1+tol,1+tol)^3.
  !! @param rst1 local coordinates for point 1
  !! @param rst2 local coordinates for point 2
  !! @param rst1 distance between xyz(rst1) and the true xyz coordinate
  !! @param rst2 distance between xyz(rst2) and the true xyz coordinate
  !! @param tol Tolerance for how much rst1 and rst2 can over/undershoot [-1,1]
  function rst_cmp(rst1, rst2, res1, res2, tol) result(rst2_better)
    real(kind=rp) :: rst1(3), res1(3)
    real(kind=rp) :: rst2(3), res2(3)
    real(kind=dp) :: tol
    logical :: rst2_better
    !If rst1 is invalid and rst2 is valid, take rst2
    ! If both invalidl, take smallest residual
    if (abs(rst1(1)) .gt. 1.0_xp+tol .or. &
         abs(rst1(2)) .gt. 1.0_xp+tol .or. &
         abs(rst1(3)) .gt. 1.0_xp+tol) then
       if (abs(rst2(1)) .le. 1.0_xp+tol .and. &
            abs(rst2(2)) .le. 1.0_xp+tol .and. &
            abs(rst2(3)) .le. 1.0_xp+tol) then
          rst2_better = .true.
       else
          rst2_better = (norm2(real(res2, xp)) .lt. norm2(real(res1, xp)))
       end if
    else
       !> Else we check rst2 is inside and has a smaller distance
       rst2_better = (norm2(real(res2, xp)) .lt. norm2(real(res1, xp)) .and. &
            abs(rst2(1)) .le. 1.0_xp+tol .and. &
            abs(rst2(2)) .le. 1.0_xp+tol .and. &
            abs(rst2(3)) .le. 1.0_xp+tol)
    end if
  end function rst_cmp

end module global_interpolation
