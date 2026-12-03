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
!> @brief Oriented Bounding Box (obb).
!! @details A box with an arbitrary orientation, given by its centre, an
!! orthonormal frame (the columns of axes) and the half-extents along the
!! frame axes. It is the node type of obb_tree_t, the oriented counterpart
!! of aabb_t / aabb_tree_t; it encloses elongated or tilted objects (e.g.
!! curved surface patches) much more tightly than an axis aligned box or a
!! sphere.
module obb
  use num_types, only : dp
  use utils, only : neko_error
  implicit none
  private
  public :: obb_t, merge, obb_from_points

  !> @brief Merge two obbs.
  interface merge
     module procedure merge_obb
  end interface merge

  !> @brief Oriented Bounding Box (obb) data structure.
  !! A point x lies in the box iff |(x - center) . axes(:, d)| <= half(d)
  !! for d = 1, 2, 3.
  type :: obb_t
     private
     logical :: initialized = .false.
     real(kind=dp) :: center(3) = 0.0_dp
     !> Orthonormal frame, one axis per column.
     real(kind=dp) :: axes(3, 3) = 0.0_dp
     !> Half-extents along the axes.
     real(kind=dp) :: half(3) = -1.0_dp
   contains
     ! Initializers
     procedure, pass(this), public :: init => obb_init
     procedure, pass(this), public :: init_range => obb_init_range

     ! Getters
     procedure, pass(this), public :: is_initialized => obb_is_initialized
     procedure, pass(this), public :: get_center => obb_get_center
     procedure, pass(this), public :: get_axes => obb_get_axes
     procedure, pass(this), public :: get_half_extents => &
          obb_get_half_extents
     procedure, pass(this), public :: get_diameter => obb_get_diameter
     procedure, pass(this), public :: get_surface_area => &
          obb_get_surface_area
     procedure, pass(this), public :: get_volume => obb_get_volume
     procedure, pass(this), public :: get_corners => obb_get_corners

     procedure, pass(this), public :: add_padding => obb_add_padding

     ! Queries
     procedure, pass(this), public :: to_local => obb_to_local
     procedure, pass(this), public :: contains_point => obb_contains_point
     procedure, pass(this), public :: overlaps => obb_overlaps
     procedure, pass(this), public :: overlaps_segment => &
          obb_overlaps_segment
     procedure, pass(this), public :: overlaps_sphere => obb_overlaps_sphere
     procedure, pass(this), public :: min_distance => obb_min_distance
  end type obb_t

contains

  !> Initialize from the centre, an orthonormal frame and half-extents.
  !! @param center Box centre.
  !! @param axes Orthonormal frame, one axis per column.
  !! @param half Half-extents along the axes (>= 0).
  subroutine obb_init(this, center, axes, half)
    class(obb_t), intent(inout) :: this
    real(kind=dp), intent(in) :: center(3), axes(3, 3), half(3)

    if (any(half .lt. 0.0_dp)) call neko_error("obb: negative half-extent")
    this%center = center
    this%axes = axes
    this%half = half
    this%initialized = .true.

  end subroutine obb_init

  !> Initialize from an origin, an orthonormal frame and the ranges
  !! [lo(d), hi(d)] of (x - origin) . axes(:, d) covered by the box.
  subroutine obb_init_range(this, origin, axes, lo, hi)
    class(obb_t), intent(inout) :: this
    real(kind=dp), intent(in) :: origin(3), axes(3, 3), lo(3), hi(3)

    call this%init(origin + matmul(axes, 0.5_dp * (lo + hi)), axes, &
         max(0.0_dp, 0.5_dp * (hi - lo)))

  end subroutine obb_init_range

  pure function obb_is_initialized(this) result(res)
    class(obb_t), intent(in) :: this
    logical :: res
    res = this%initialized
  end function obb_is_initialized

  pure function obb_get_center(this) result(c)
    class(obb_t), intent(in) :: this
    real(kind=dp) :: c(3)
    c = this%center
  end function obb_get_center

  pure function obb_get_axes(this) result(a)
    class(obb_t), intent(in) :: this
    real(kind=dp) :: a(3, 3)
    a = this%axes
  end function obb_get_axes

  pure function obb_get_half_extents(this) result(h)
    class(obb_t), intent(in) :: this
    real(kind=dp) :: h(3)
    h = this%half
  end function obb_get_half_extents

  !> Length of the box diagonal.
  pure function obb_get_diameter(this) result(d)
    class(obb_t), intent(in) :: this
    real(kind=dp) :: d
    d = 2.0_dp * norm2(this%half)
  end function obb_get_diameter

  pure function obb_get_surface_area(this) result(s)
    class(obb_t), intent(in) :: this
    real(kind=dp) :: s
    s = 8.0_dp * (this%half(1) * this%half(2) + this%half(2) * &
         this%half(3) + this%half(3) * this%half(1))
  end function obb_get_surface_area

  pure function obb_get_volume(this) result(v)
    class(obb_t), intent(in) :: this
    real(kind=dp) :: v
    v = 8.0_dp * this%half(1) * this%half(2) * this%half(3)
  end function obb_get_volume

  !> The eight corners of the box, (3, 8).
  pure function obb_get_corners(this) result(x)
    class(obb_t), intent(in) :: this
    real(kind=dp) :: x(3, 8)
    integer :: k
    real(kind=dp) :: s(3)

    do k = 1, 8
       s = -1.0_dp
       if (iand(k - 1, 1) .ne. 0) s(1) = 1.0_dp
       if (iand(k - 1, 2) .ne. 0) s(2) = 1.0_dp
       if (iand(k - 1, 4) .ne. 0) s(3) = 1.0_dp
       x(:, k) = this%center + matmul(this%axes, s * this%half)
    end do
  end function obb_get_corners

  !> Grow the box by an absolute distance pad on every side (the Minkowski
  !! sum with a ball of radius pad is contained in the result).
  subroutine obb_add_padding(this, pad)
    class(obb_t), intent(inout) :: this
    real(kind=dp), intent(in) :: pad

    this%half = max(0.0_dp, this%half + pad)

  end subroutine obb_add_padding

  !> Coordinates of p in the box frame, relative to the centre.
  pure function obb_to_local(this, p) result(u)
    class(obb_t), intent(in) :: this
    real(kind=dp), intent(in) :: p(3)
    real(kind=dp) :: u(3)

    u = matmul(p - this%center, this%axes)

  end function obb_to_local

  pure function obb_contains_point(this, p) result(res)
    class(obb_t), intent(in) :: this
    real(kind=dp), intent(in) :: p(3)
    logical :: res

    res = all(abs(this%to_local(p)) .le. this%half)

  end function obb_contains_point

  !> Euclidean distance from p to the box (0 inside).
  pure function obb_min_distance(this, p) result(d)
    class(obb_t), intent(in) :: this
    real(kind=dp), intent(in) :: p(3)
    real(kind=dp) :: d

    d = norm2(max(0.0_dp, abs(this%to_local(p)) - this%half))

  end function obb_min_distance

  !> Whether the ball (c, r) meets the box.
  pure function obb_overlaps_sphere(this, c, r) result(res)
    class(obb_t), intent(in) :: this
    real(kind=dp), intent(in) :: c(3), r
    logical :: res

    res = this%min_distance(c) .le. r

  end function obb_overlaps_sphere

  !> Whether the segment p0 -> p1, swept by a ball of radius pad (default
  !! 0), meets the box. The box grown by pad on every side encloses the
  !! swept volume, so a false result is exact and a true result may be a
  !! false positive near the edges, within pad. Clipping of the segment
  !! parameter against the three slabs (Liang-Barsky).
  pure function obb_overlaps_segment(this, p0, p1, pad) result(res)
    class(obb_t), intent(in) :: this
    real(kind=dp), intent(in) :: p0(3), p1(3)
    real(kind=dp), intent(in), optional :: pad
    logical :: res
    real(kind=dp) :: u0(3), du(3), h(3), t0, t1, ta, tb, tmp
    integer :: d

    h = this%half
    if (present(pad)) h = h + pad
    u0 = this%to_local(p0)
    du = this%to_local(p1) - u0
    t0 = 0.0_dp
    t1 = 1.0_dp
    res = .false.
    do d = 1, 3
       if (du(d) .eq. 0.0_dp) then
          if (abs(u0(d)) .gt. h(d)) return
       else
          ta = (-h(d) - u0(d)) / du(d)
          tb = (h(d) - u0(d)) / du(d)
          if (ta .gt. tb) then
             tmp = ta
             ta = tb
             tb = tmp
          end if
          t0 = max(t0, ta)
          t1 = min(t1, tb)
          if (t0 .gt. t1) return
       end if
    end do
    res = .true.

  end function obb_overlaps_segment

  !> Whether two boxes overlap (separating axis test over the 3 + 3 face
  !! normals and the 9 edge cross products).
  pure function obb_overlaps(this, other) result(res)
    class(obb_t), intent(in) :: this
    class(obb_t), intent(in) :: other
    logical :: res
    real(kind=dp) :: r(3, 3), ar(3, 3), t(3), ra, rb, eps
    integer :: i, j

    res = .false.
    eps = 1.0e3_dp * epsilon(1.0_dp)
    ! Rotation from other to this frame, translation in this frame.
    r = matmul(transpose(this%axes), other%axes)
    ar = abs(r) + eps
    t = this%to_local(other%center)

    do i = 1, 3
       ra = this%half(i)
       rb = dot_product(other%half, ar(i, :))
       if (abs(t(i)) .gt. ra + rb) return
    end do
    do j = 1, 3
       ra = dot_product(this%half, ar(:, j))
       rb = other%half(j)
       if (abs(dot_product(t, r(:, j))) .gt. ra + rb) return
    end do
    do i = 1, 3
       do j = 1, 3
          ra = this%half(mod(i, 3) + 1) * ar(mod(i + 1, 3) + 1, j) + &
               this%half(mod(i + 1, 3) + 1) * ar(mod(i, 3) + 1, j)
          rb = other%half(mod(j, 3) + 1) * ar(i, mod(j + 1, 3) + 1) + &
               other%half(mod(j + 1, 3) + 1) * ar(i, mod(j, 3) + 1)
          if (abs(t(mod(i + 1, 3) + 1) * r(mod(i, 3) + 1, j) - &
               t(mod(i, 3) + 1) * r(mod(i + 1, 3) + 1, j)) .gt. ra + rb) &
               return
       end do
    end do
    res = .true.

  end function obb_overlaps

  !> Box with the given frame enclosing the points x(3, n).
  function obb_from_points(x, axes) result(box)
    real(kind=dp), intent(in) :: x(:,:), axes(3, 3)
    type(obb_t) :: box
    real(kind=dp) :: lo(3), hi(3), u(3)
    integer :: k

    if (size(x, 2) .lt. 1) call neko_error("obb: no points")
    lo = huge(1.0_dp)
    hi = -huge(1.0_dp)
    do k = 1, size(x, 2)
       u = matmul(x(:, k), axes)
       lo = min(lo, u)
       hi = max(hi, u)
    end do
    call box%init_range([0.0_dp, 0.0_dp, 0.0_dp], axes, lo, hi)

  end function obb_from_points

  !> A box enclosing both boxes, in the frame of the larger one (by
  !! volume), fitted to the 16 corners.
  function merge_obb(box1, box2) result(merged)
    type(obb_t), intent(in) :: box1, box2
    type(obb_t) :: merged
    real(kind=dp) :: x(3, 16)

    if (.not. box1%initialized) then
       merged = box2
       return
    else if (.not. box2%initialized) then
       merged = box1
       return
    end if
    x(:, 1:8) = box1%get_corners()
    x(:, 9:16) = box2%get_corners()
    if (box1%get_volume() .ge. box2%get_volume()) then
       merged = obb_from_points(x, box1%axes)
    else
       merged = obb_from_points(x, box2%axes)
    end if

  end function merge_obb

end module obb
