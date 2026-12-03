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
!> @brief Oriented Bounding Box (obb) Tree.
!! @details A static bounding volume hierarchy of oriented boxes, the
!! oriented counterpart of aabb_tree_t. It is built top down from a list of
!! object boxes: the objects of a node are split at the median of their
!! box centres along the direction of largest spread, and every inner node
!! holds a box enclosing its children (merge in obb.f90). Queries return
!! the indices of the objects whose boxes meet a box, a ball or a swept
!! segment.
module obb_tree
  use obb, only : obb_t, merge
  use num_types, only : dp
  use stack, only : stack_i4_t
  use utils, only : neko_error
  implicit none
  private

  integer, parameter, public :: OBB_NULL_NODE = -1

  !> @brief Node of the obb tree.
  type, public :: obb_node_t
     private
     type(obb_t), public :: obb
     !> Object index of a leaf, OBB_NULL_NODE for an inner node.
     integer :: object_index = OBB_NULL_NODE
     integer :: parent_node_index = OBB_NULL_NODE
     integer :: left_node_index = OBB_NULL_NODE
     integer :: right_node_index = OBB_NULL_NODE
   contains
     procedure, pass(this), public :: get_obb => obb_node_get_obb
     procedure, pass(this), public :: get_object_index => &
          obb_node_get_object_index
     procedure, pass(this), public :: get_parent_index => &
          obb_node_get_parent_index
     procedure, pass(this), public :: get_left_index => &
          obb_node_get_left_index
     procedure, pass(this), public :: get_right_index => &
          obb_node_get_right_index
     procedure, pass(this), public :: is_leaf => obb_node_is_leaf
     procedure, pass(this), public :: min_distance => obb_node_min_distance
  end type obb_node_t

  !> @brief Oriented Bounding Box (obb) Tree.
  type, public :: obb_tree_t
     private
     type(obb_node_t), allocatable :: nodes(:)
     integer :: root_node_index = OBB_NULL_NODE
     integer :: node_count = 0
     integer :: n_objects = 0
   contains
     procedure, pass(this), public :: init => obb_tree_init
     procedure, pass(this), public :: free => obb_tree_free
     procedure, pass(this), public :: build => obb_tree_build

     ! Getters
     procedure, pass(this), public :: get_size => obb_tree_get_size
     procedure, pass(this), public :: get_node_count => &
          obb_tree_get_node_count
     procedure, pass(this), public :: get_root_index => &
          obb_tree_get_root_index
     procedure, pass(this), public :: get_parent_index => &
          obb_tree_get_parent_index
     procedure, pass(this), public :: get_left_index => &
          obb_tree_get_left_index
     procedure, pass(this), public :: get_right_index => &
          obb_tree_get_right_index
     procedure, pass(this), public :: get_node => obb_tree_get_node
     procedure, pass(this), public :: get_obb => obb_tree_get_obb

     ! Queries
     procedure, pass(this), public :: query_overlaps => &
          obb_tree_query_overlaps
     procedure, pass(this), public :: query_sphere => obb_tree_query_sphere
     procedure, pass(this), public :: query_segment => &
          obb_tree_query_segment

     procedure, pass(this), public :: print => obb_tree_print
  end type obb_tree_t

  !> Query shapes of obb_tree_query.
  integer, parameter :: Q_BOX = 1, Q_SPHERE = 2, Q_SEGMENT = 3

contains

  ! ========================================================================== !
  ! Node methods

  pure function obb_node_get_obb(this) result(res)
    class(obb_node_t), intent(in) :: this
    type(obb_t) :: res
    res = this%obb
  end function obb_node_get_obb

  pure function obb_node_get_object_index(this) result(res)
    class(obb_node_t), intent(in) :: this
    integer :: res
    res = this%object_index
  end function obb_node_get_object_index

  pure function obb_node_get_parent_index(this) result(res)
    class(obb_node_t), intent(in) :: this
    integer :: res
    res = this%parent_node_index
  end function obb_node_get_parent_index

  pure function obb_node_get_left_index(this) result(res)
    class(obb_node_t), intent(in) :: this
    integer :: res
    res = this%left_node_index
  end function obb_node_get_left_index

  pure function obb_node_get_right_index(this) result(res)
    class(obb_node_t), intent(in) :: this
    integer :: res
    res = this%right_node_index
  end function obb_node_get_right_index

  pure function obb_node_is_leaf(this) result(res)
    class(obb_node_t), intent(in) :: this
    logical :: res
    res = this%left_node_index .eq. OBB_NULL_NODE .and. &
         this%right_node_index .eq. OBB_NULL_NODE
  end function obb_node_is_leaf

  !> Distance from p to the node box.
  pure function obb_node_min_distance(this, p) result(d)
    class(obb_node_t), intent(in) :: this
    real(kind=dp), intent(in) :: p(3)
    real(kind=dp) :: d
    d = this%obb%min_distance(p)
  end function obb_node_min_distance

  ! ========================================================================== !
  ! Tree methods

  !> Initialize an empty tree with room for n_objects leaves.
  subroutine obb_tree_init(this, n_objects)
    class(obb_tree_t), intent(inout) :: this
    integer, intent(in) :: n_objects

    call this%free()
    allocate(this%nodes(max(1, 2 * n_objects - 1)))

  end subroutine obb_tree_init

  subroutine obb_tree_free(this)
    class(obb_tree_t), intent(inout) :: this

    if (allocated(this%nodes)) deallocate(this%nodes)
    this%root_node_index = OBB_NULL_NODE
    this%node_count = 0
    this%n_objects = 0

  end subroutine obb_tree_free

  !> Build the tree over the object boxes; leaf object indices are the
  !! positions in objects. Every object needs an initialized box.
  subroutine obb_tree_build(this, objects)
    class(obb_tree_t), intent(inout) :: this
    type(obb_t), intent(in) :: objects(:)
    integer, allocatable :: idx(:), stk(:, :)
    real(kind=dp), allocatable :: key(:)
    real(kind=dp) :: lo(3), hi(3), c(3)
    integer :: n, top, node, first, last, mid, d, k, l, r

    n = size(objects)
    call this%init(n)
    this%n_objects = n
    if (n .eq. 0) return
    do k = 1, n
       if (.not. objects(k)%is_initialized()) then
          call neko_error("obb_tree: uninitialized object box")
       end if
    end do

    allocate(idx(n), key(n), stk(3, 2 * n))
    idx = [(k, k = 1, n)]

    ! Depth-first: each stack entry is (node, first, last) of idx.
    this%node_count = 1
    this%root_node_index = 1
    top = 1
    stk(:, 1) = [1, 1, n]
    do while (top .gt. 0)
       node = stk(1, top)
       first = stk(2, top)
       last = stk(3, top)
       top = top - 1

       if (first .eq. last) then
          this%nodes(node)%obb = objects(idx(first))
          this%nodes(node)%object_index = idx(first)
          cycle
       end if

       ! Split at the median centre along the direction of largest spread.
       lo = huge(1.0_dp)
       hi = -huge(1.0_dp)
       do k = first, last
          c = objects(idx(k))%get_center()
          lo = min(lo, c)
          hi = max(hi, c)
       end do
       d = maxloc(hi - lo, 1)
       do k = first, last
          c = objects(idx(k))%get_center()
          key(k) = c(d)
       end do
       mid = (first + last) / 2
       call select_kth(idx(first:last), key(first:last), mid - first + 1)

       l = this%node_count + 1
       r = this%node_count + 2
       this%node_count = this%node_count + 2
       this%nodes(node)%left_node_index = l
       this%nodes(node)%right_node_index = r
       this%nodes(l)%parent_node_index = node
       this%nodes(r)%parent_node_index = node
       top = top + 1
       stk(:, top) = [r, mid + 1, last]
       top = top + 1
       stk(:, top) = [l, first, mid]
    end do

    ! Inner boxes bottom up (children always have larger indices).
    do node = this%node_count, 1, -1
       if (this%nodes(node)%is_leaf()) cycle
       this%nodes(node)%obb = merge( &
            this%nodes(this%nodes(node)%left_node_index)%obb, &
            this%nodes(this%nodes(node)%right_node_index)%obb)
    end do

  end subroutine obb_tree_build

  !> Partial sort: reorder (idx, key) so that key(k) is the k-th smallest,
  !! with smaller keys before it and larger ones after (quickselect).
  subroutine select_kth(idx, key, k)
    integer, intent(inout) :: idx(:)
    real(kind=dp), intent(inout) :: key(:)
    integer, intent(in) :: k
    integer :: lo, hi, i, j, ti
    real(kind=dp) :: p, tk

    lo = 1
    hi = size(key)
    do while (lo .lt. hi)
       p = key((lo + hi) / 2)
       i = lo
       j = hi
       do while (i .le. j)
          do while (key(i) .lt. p)
             i = i + 1
          end do
          do while (key(j) .gt. p)
             j = j - 1
          end do
          if (i .le. j) then
             tk = key(i); key(i) = key(j); key(j) = tk
             ti = idx(i); idx(i) = idx(j); idx(j) = ti
             i = i + 1
             j = j - 1
          end if
       end do
       if (k .le. j) then
          hi = j
       else if (k .ge. i) then
          lo = i
       else
          exit
       end if
    end do

  end subroutine select_kth

  !> Number of objects (leaves).
  pure function obb_tree_get_size(this) result(res)
    class(obb_tree_t), intent(in) :: this
    integer :: res
    res = this%n_objects
  end function obb_tree_get_size

  pure function obb_tree_get_node_count(this) result(res)
    class(obb_tree_t), intent(in) :: this
    integer :: res
    res = this%node_count
  end function obb_tree_get_node_count

  pure function obb_tree_get_root_index(this) result(res)
    class(obb_tree_t), intent(in) :: this
    integer :: res
    res = this%root_node_index
  end function obb_tree_get_root_index

  pure function obb_tree_get_parent_index(this, node_index) result(res)
    class(obb_tree_t), intent(in) :: this
    integer, intent(in) :: node_index
    integer :: res
    res = this%nodes(node_index)%parent_node_index
  end function obb_tree_get_parent_index

  pure function obb_tree_get_left_index(this, node_index) result(res)
    class(obb_tree_t), intent(in) :: this
    integer, intent(in) :: node_index
    integer :: res
    res = this%nodes(node_index)%left_node_index
  end function obb_tree_get_left_index

  pure function obb_tree_get_right_index(this, node_index) result(res)
    class(obb_tree_t), intent(in) :: this
    integer, intent(in) :: node_index
    integer :: res
    res = this%nodes(node_index)%right_node_index
  end function obb_tree_get_right_index

  pure function obb_tree_get_node(this, node_index) result(res)
    class(obb_tree_t), intent(in) :: this
    integer, intent(in) :: node_index
    type(obb_node_t) :: res
    res = this%nodes(node_index)
  end function obb_tree_get_node

  pure function obb_tree_get_obb(this, node_index) result(res)
    class(obb_tree_t), intent(in) :: this
    integer, intent(in) :: node_index
    type(obb_t) :: res
    res = this%nodes(node_index)%obb
  end function obb_tree_get_obb

  !> Push the objects whose boxes overlap box onto overlaps, except
  !! object_index (pass OBB_NULL_NODE to keep all).
  subroutine obb_tree_query_overlaps(this, box, object_index, overlaps)
    class(obb_tree_t), intent(in) :: this
    type(obb_t), intent(in) :: box
    integer, intent(in) :: object_index
    type(stack_i4_t), intent(inout) :: overlaps
    real(kind=dp) :: z(3)

    z = 0.0_dp
    call obb_tree_query(this, Q_BOX, box, z, z, 0.0_dp, object_index, &
         overlaps)

  end subroutine obb_tree_query_overlaps

  !> Push the objects whose boxes meet the ball (c, r) onto hits.
  subroutine obb_tree_query_sphere(this, c, r, hits)
    class(obb_tree_t), intent(in) :: this
    real(kind=dp), intent(in) :: c(3), r
    type(stack_i4_t), intent(inout) :: hits
    type(obb_t) :: dummy

    call obb_tree_query(this, Q_SPHERE, dummy, c, c, r, OBB_NULL_NODE, hits)

  end subroutine obb_tree_query_sphere

  !> Push the objects whose boxes meet the segment p0 -> p1 swept by a
  !! ball of radius pad onto hits (conservative, see overlaps_segment).
  subroutine obb_tree_query_segment(this, p0, p1, pad, hits)
    class(obb_tree_t), intent(in) :: this
    real(kind=dp), intent(in) :: p0(3), p1(3), pad
    type(stack_i4_t), intent(inout) :: hits
    type(obb_t) :: dummy

    call obb_tree_query(this, Q_SEGMENT, dummy, p0, p1, pad, &
         OBB_NULL_NODE, hits)

  end subroutine obb_tree_query_segment

  !> Depth-first traversal shared by the queries.
  subroutine obb_tree_query(this, shape, box, p0, p1, r, skip, hits)
    class(obb_tree_t), intent(in) :: this
    integer, intent(in) :: shape, skip
    type(obb_t), intent(in) :: box
    real(kind=dp), intent(in) :: p0(3), p1(3), r
    type(stack_i4_t), intent(inout) :: hits
    integer, allocatable :: stk(:)
    integer :: top, node, obj
    logical :: hit

    if (this%root_node_index .eq. OBB_NULL_NODE) return
    allocate(stk(max(1, this%node_count)))
    top = 1
    stk(1) = this%root_node_index
    do while (top .gt. 0)
       node = stk(top)
       top = top - 1
       associate(nd => this%nodes(node))
         select case (shape)
         case (Q_BOX)
            hit = nd%obb%overlaps(box)
         case (Q_SPHERE)
            hit = nd%obb%overlaps_sphere(p0, r)
         case default
            hit = nd%obb%overlaps_segment(p0, p1, r)
         end select
         if (.not. hit) cycle
         if (nd%is_leaf()) then
            obj = nd%object_index
            if (obj .ne. skip) call hits%push(obj)
         else
            top = top + 1
            stk(top) = nd%right_node_index
            top = top + 1
            stk(top) = nd%left_node_index
         end if
       end associate
    end do

  end subroutine obb_tree_query

  !> Print the tree structure.
  subroutine obb_tree_print(this)
    class(obb_tree_t), intent(in) :: this
    integer :: i

    do i = 1, this%node_count
       write(*, *) "i = ", i
       write(*, *) "  Parent  : ", this%nodes(i)%parent_node_index
       write(*, *) "  Children: ", this%nodes(i)%left_node_index, &
            this%nodes(i)%right_node_index
       write(*, *) "  object_index = ", this%nodes(i)%object_index
       write(*, *) "  center = ", this%nodes(i)%obb%get_center()
       write(*, *) "  half   = ", this%nodes(i)%obb%get_half_extents()
    end do

  end subroutine obb_tree_print

end module obb_tree
