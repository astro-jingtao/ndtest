! Largest absolute difference between the fractions of the two samples in the quadrants around the points of the first sample.
! A quadrant holds every point on its low edges, so an origin is counted in its own quadrant. The points of each sample arrive in the order of their x coordinate, with the dense rank of their y coordinate. Two Fenwick trees over the y ranks hold the points with an x coordinate up to the current one, one tree per sample, so that every quadrant count is a sum over the ranks up to the rank of the origin.
subroutine maxdist(x1, rank1, x2, rank2, n1, n2, D_max)
    ! The wrapper releases the GIL around the call, so threads may run the kernel at the same time: the kernel must stay reentrant, with no saved state and its work arrays allocated on every call.
    !f2py threadsafe
    implicit none
    integer, parameter :: dp = selected_real_kind(15, 307)
    integer, intent(in) :: n1, n2, rank1(n1), rank2(n2)
    real(dp), intent(in) :: x1(n1), x2(n2)
    real(dp), intent(inout) :: D_max(1)
    integer :: i_indx1, i_indx2, i_end, i, j, k, m, below1, below2, this_rank
    integer, allocatable :: tree1(:), tree2(:), cum1(:), cum2(:)
    real(dp) :: x0
    real(dp) :: a1, b1, c1, d1, a2, b2, c2, d2, D(4)

    ! cum(k) is the number of points of a sample with a rank up to k
    m = max(maxval(rank1), maxval(rank2))
    allocate (cum1(m), cum2(m), tree1(m), tree2(m))
    cum1 = 0
    cum2 = 0
    do k = 1, n1
        cum1(rank1(k)) = cum1(rank1(k)) + 1
    end do
    do k = 1, n2
        cum2(rank2(k)) = cum2(rank2(k)) + 1
    end do
    do k = 2, m
        cum1(k) = cum1(k) + cum1(k - 1)
        cum2(k) = cum2(k) + cum2(k - 1)
    end do
    ! the trees start empty: no point is inserted yet
    tree1 = 0
    tree2 = 0

    D_max(1) = 0
    ! i_indx2 points of sample 2 and i_end points of sample 1 are in the trees
    i_indx2 = 0
    i_end = 0

    do i_indx1 = 1, n1
        x0 = x1(i_indx1)

        ! i_indx2 is the number of sample-2 points with x2 <= x0
        do while ((i_indx2 < n2) .and. (x2(i_indx2 + 1) <= x0))
            i_indx2 = i_indx2 + 1
            i = rank2(i_indx2)
            do while (i <= m)
                tree2(i) = tree2(i) + 1
                i = i + iand(i, -i)
            end do
        end do

        ! i_end is the last point of sample 1 with the x of the current point: the quadrant x <= x0
        ! holds the whole tie group, whichever member of the group is the origin
        if (i_indx1 > i_end) then
            i_end = i_indx1
            do while ((i_end < n1) .and. (x1(i_end + 1) == x0))
                i_end = i_end + 1
            end do
            do j = i_indx1, i_end
                i = rank1(j)
                do while (i <= m)
                    tree1(i) = tree1(i) + 1
                    i = i + iand(i, -i)
                end do
            end do
        end if

        ! below is the number of inserted points with a rank up to the rank of the origin
        this_rank = rank1(i_indx1)
        below1 = 0
        i = this_rank
        do while (i > 0)
            below1 = below1 + tree1(i)
            i = i - iand(i, -i)
        end do
        below2 = 0
        i = this_rank
        do while (i > 0)
            below2 = below2 + tree2(i)
            i = i - iand(i, -i)
        end do

        ! write(*,*) x0
        call quadct(i_end, below1, cum1(this_rank), n1, a1, b1, c1, d1)
        ! write(*,*) n1, a1, b1, c1, d1, a1 + b1 + c1 + d1

        call quadct(i_indx2, below2, cum2(this_rank), n2, a2, b2, c2, d2)
        ! write(*,*) n2, a2, b2, c2, d2, a2 + b2 + c2 + d2

        ! the origin lies in the quadrant x <= x0, y <= y0 and is counted there; every quadrant
        ! contributes the absolute difference of the fractions of the two samples
        D = [(a1 - a2), (b1 - b2), (c1 - c2), (d1 - d2)]
        D_max(1) = max(D_max(1), maxval(abs(D)))
    end do

    ! write(*,*) D_max

end subroutine

! i_indx points of a sample lie in x <= x0, below of them in y <= y0, and below_all points of the sample lie in y <= y0.
subroutine quadct(i_indx, below, below_all, n, a, b, c, d)
    implicit none
    integer, parameter :: dp = selected_real_kind(15, 307)
    integer, intent(in) :: i_indx, below, below_all, n
    real(dp), intent(out) :: a, b, c, d

    a = real(below, dp) / real(n, dp)
    b = real(i_indx, dp) / real(n, dp) - a
    c = real(below_all - below, dp) / real(n, dp)
    d = 1 - real(i_indx, dp) / real(n, dp) - c
end subroutine

! Corner counts of one split of a pooled sample of three dimensions, at every point of the pooled sample as an origin.
! The sample comes as its dense ranks, 1-based, in the order of the sweeps; `lab` is 1 for the points of the first sample. A
! corner is a set of the three dimensions and its count is the number of points of the first sample that lie at most the origin
! along each of its dimensions. Three sweeps along a rank give the corners of one dimension and of two dimensions that share the
! dimension of the sweep: a Fenwick tree over a second rank holds the points inserted so far. The corner of the three dimensions
! comes from a divide and conquer on the sweep along x: at every level the sweep is cut in blocks and the points of the left
! half of a block are inserted for the queries of the right half, in the order of y and over a Fenwick tree in z. The order of
! every sweep and of every level is a plan built once for every split; the arrays of a level hold it first.
subroutine ksnd3count(op, ze, pe, nlev, nn, spt, sop, sy, sz, ypt, &
                      yop, yz, zpt, zop, lab, n, my, mz, c0, c1, c2, c01, c02, c12, c012)
! The wrapper releases the GIL around the call, so threads may run the kernel at the same time: the kernel must stay reentrant,
! with no saved state and its work arrays allocated on every call.
    !f2py threadsafe
    implicit none
    integer, intent(in) :: nlev, nn, n, my, mz
    integer, intent(in) :: op(nn, nlev), ze(nn, nlev), pe(nn, nlev)
    integer, intent(in) :: spt(nn), sop(nn), sy(nn), sz(nn)
    integer, intent(in) :: ypt(nn), yop(nn), yz(nn)
    integer, intent(in) :: zpt(nn), zop(nn)
    integer, intent(in) :: lab(n)
    integer, intent(out) :: c0(n), c1(n), c2(n), c01(n), c02(n), c12(n), c012(n)
    integer, allocatable :: tree_y(:), tree_z(:), touched(:)
    integer :: j, k, l, r, half, p, cnt, i, s, top

    ! an insertion walks at most one cell per bit of a rank
    allocate (tree_y(my), tree_z(mz), touched(nn / 2 * (2 + bit_size(mz) - leadz(mz))))

    ! the sweep along x: c0 is the number of points inserted so far, c01 and c02 the sums of the two trees
    tree_y = 0
    tree_z = 0
    cnt = 0
    do j = 1, nn
        p = spt(j)
        if (sop(j) == 0) then
            if (lab(p) == 1) then
                cnt = cnt + 1
                call add(tree_y, my, sy(j), 1)
                call add(tree_z, mz, sz(j), 1)
            end if
        else
            c0(p) = cnt
            c01(p) = total(tree_y, sy(j))
            c02(p) = total(tree_z, sz(j))
        end if
    end do

    ! the sweep along y: c12 over a tree in z
    tree_z = 0
    cnt = 0
    do j = 1, nn
        p = ypt(j)
        if (yop(j) == 0) then
            if (lab(p) == 1) then
                cnt = cnt + 1
                call add(tree_z, mz, yz(j), 1)
            end if
        else
            c1(p) = cnt
            c12(p) = total(tree_z, yz(j))
        end if
    end do

    ! the sweep along z
    cnt = 0
    do j = 1, nn
        p = zpt(j)
        if (zop(j) == 0) then
            if (lab(p) == 1) cnt = cnt + 1
        else
            c2(p) = cnt
        end if
    end do

    ! the levels of the divide and conquer on the sweep along x; the cells of the tree that
    ! the insertions of a block touch are stacked, and cleared from the stack at its end
    c012 = 0
    tree_z = 0
    half = 1
    top = 0
    do k = 1, nlev
        half = half * 2
        do l = 1, nn, half
            r = min(l + half - 1, nn)
            ! the right half of the last block can be empty
            if (l + half / 2 > r) cycle
            do j = l, r
                if (op(j, k) == 1) then
                    p = pe(j, k)
                    if (lab(p) == 1) then
                        i = ze(j, k)
                        do while (i <= mz)
                            tree_z(i) = tree_z(i) + 1
                            top = top + 1
                            touched(top) = i
                            i = i + iand(i, -i)
                        end do
                    end if
                else if (op(j, k) == 2) then
                    p = pe(j, k)
                    i = ze(j, k)
                    s = 0
                    do while (i > 0)
                        s = s + tree_z(i)
                        i = i - iand(i, -i)
                    end do
                    c012(p) = c012(p) + s
                end if
            end do
            do while (top > 0)
                tree_z(touched(top)) = 0
                top = top - 1
            end do
        end do
    end do

contains

    ! the tree of the ranks up to m: rank i gains v
    subroutine add(tree, m, i, v)
        implicit none
        integer, intent(in) :: m, i, v
        integer, intent(inout) :: tree(m)
        integer :: k
        k = i
        do while (k <= m)
            tree(k) = tree(k) + v
            k = k + iand(k, -k)
        end do
    end subroutine

    ! the sum of the tree over the ranks up to i
    function total(tree, i)
        implicit none
        integer, intent(in) :: i
        integer, intent(in) :: tree(*)
        integer :: total, k
        total = 0
        k = i
        do while (k > 0)
            total = total + tree(k)
            k = k - iand(k, -k)
        end do
    end function

end subroutine

! The statistic of one split of a pooled sample of three dimensions: two whole numbers over n1 n2, the maxima of the terms of
! the points of each sample as origins.
! The points of the first sample are the n1 with `lab` equal to 1. `totals` holds, for every point, the corner counts of the
! whole pooled sample, so the corners of the second sample are the corners of the pool without those of the first sample. An
! orthant is named by the set of its low dimensions; its count is the alternating sum of the corners that contain the set, over
! the dimensions where the orthant is high.
subroutine ksnd3eval(op, ze, pe, nlev, nn, spt, sop, sy, sz, ypt, yop, yz, zpt, zop, lab, n, n1, my, mz, totals, num)
! The wrapper releases the GIL around the call, so threads may run the kernel at the same time: the kernel must stay reentrant,
! with no saved state and its work arrays allocated on every call.
    !f2py threadsafe
    implicit none
    integer, parameter :: i8 = selected_int_kind(18)
    integer, intent(in) :: nlev, nn, n, n1, my, mz
    integer, intent(in) :: op(nn, nlev), ze(nn, nlev), pe(nn, nlev)
    integer, intent(in) :: spt(nn), sop(nn), sy(nn), sz(nn)
    integer, intent(in) :: ypt(nn), yop(nn), yz(nn)
    integer, intent(in) :: zpt(nn), zop(nn)
    integer, intent(in) :: lab(n)
    integer, intent(in) :: totals(n, 7)
    integer(i8), intent(out) :: num(2)
    integer, allocatable :: c0(:), c1(:), c2(:), c01(:), c02(:), c12(:), c012(:)
    integer :: first(0:7), second(0:7)
    integer :: i, s, t, k1, k2, n2
    integer(i8) :: best, num1, num2

    n2 = n - n1
    allocate (c0(n), c1(n), c2(n), c01(n), c02(n), c12(n), c012(n))
    call ksnd3count(op, ze, pe, nlev, nn, spt, sop, sy, sz, ypt, yop, yz, zpt, zop, lab, n, my, mz, &
                    c0, c1, c2, c01, c02, c12, c012)

    num1 = 0
    num2 = 0
    do i = 1, n
        ! the corners are named 1 for x, 2 for y and 4 for z
        ! the empty corner holds the whole sample
        first(0) = n1
        second(0) = n2
        first(1:7) = [c0(i), c1(i), c01(i), c2(i), c02(i), c12(i), c012(i)]
        second(1:7) = totals(i, 1:7) - first(1:7)
        best = 0
        do s = 0, 7
            k1 = 0
            k2 = 0
            do t = s, 7
                if (iand(t, s) == s) then
                    if (mod(popcnt(ieor(t, s)), 2) == 0) then
                        k1 = k1 + first(t)
                        k2 = k2 + second(t)
                    else
                        k1 = k1 - first(t)
                        k2 = k2 - second(t)
                    end if
                end if
            end do
            ! the term of the orthant is the absolute difference of the fractions of the two samples, over n1 n2
            best = max(best, abs(int(k1, kind=i8) * n2 - int(k2, kind=i8) * n1))
        end do
        if (lab(i) == 1) then
            num1 = max(num1, best)
        else
            num2 = max(num2, best)
        end if
    end do
    num(1) = num1
    num(2) = num2
end subroutine

! Corner counts of one split of a pooled sample of four dimensions, at every point of the pooled sample as an origin.
! `corners(i, m)` holds the number of sample-1 points with rank <= origin i along every dimension in bitmask `m` (1..15,
! bits 0..3 for x, y, z, w). Four sweeps along a rank give all 1-D and 2-D corners; three packed divide-and-conquer streams
! give the four 3-D corners (`xy` shares one stream for `c012` and `c013`); one nested divide-and-conquer stream gives `c0123`.
! In a packed stream, `-p` inserts point `p` (when `lab(p) == 1`), `+p` queries point `p`, and `0` clears the Fenwick tree(s).
subroutine ksnd4count(pxy, zxy, wxy, nxy, pxz, wxz, nxz, pyz, wyz, nyz, p4, w4, n4, &
                      xpt, xop, xy, xz, xw, ypt, yop, yz, yw, zpt, zop, zw, wpt, wop, &
                      nn, lab, n, my, mz, mw, corners)
    !f2py threadsafe
    implicit none
    integer, intent(in) :: nxy, nxz, nyz, n4, nn, n, my, mz, mw
    integer, intent(in) :: pxy(nxy), zxy(nxy), wxy(nxy)
    integer, intent(in) :: pxz(nxz), wxz(nxz)
    integer, intent(in) :: pyz(nyz), wyz(nyz)
    integer, intent(in) :: p4(n4), w4(n4)
    integer, intent(in) :: xpt(nn), xop(nn), xy(nn), xz(nn), xw(nn)
    integer, intent(in) :: ypt(nn), yop(nn), yz(nn), yw(nn)
    integer, intent(in) :: zpt(nn), zop(nn), zw(nn)
    integer, intent(in) :: wpt(nn), wop(nn)
    integer, intent(in) :: lab(n)
    integer, intent(out) :: corners(n, 15)
    integer, allocatable :: tree_y(:), tree_z(:), tree_w(:), touched_z(:), touched_w(:)
    integer :: j, p, cnt

    allocate (tree_y(my), tree_z(mz), tree_w(mw))
    allocate (touched_z(n * (2 + bit_size(mz) - leadz(mz))))
    allocate (touched_w(n * (2 + bit_size(mw) - leadz(mw))))

    ! sweep along x: c0 (1), c01 (3), c02 (5), c03 (9)
    tree_y = 0
    tree_z = 0
    tree_w = 0
    cnt = 0
    do j = 1, nn
        p = xpt(j)
        if (xop(j) == 0) then
            if (lab(p) == 1) then
                cnt = cnt + 1
                call add(tree_y, my, xy(j), 1)
                call add(tree_z, mz, xz(j), 1)
                call add(tree_w, mw, xw(j), 1)
            end if
        else
            corners(p, 1) = cnt
            corners(p, 3) = total(tree_y, xy(j))
            corners(p, 5) = total(tree_z, xz(j))
            corners(p, 9) = total(tree_w, xw(j))
        end if
    end do

    ! sweep along y: c1 (2), c12 (6), c13 (10)
    tree_z = 0
    tree_w = 0
    cnt = 0
    do j = 1, nn
        p = ypt(j)
        if (yop(j) == 0) then
            if (lab(p) == 1) then
                cnt = cnt + 1
                call add(tree_z, mz, yz(j), 1)
                call add(tree_w, mw, yw(j), 1)
            end if
        else
            corners(p, 2) = cnt
            corners(p, 6) = total(tree_z, yz(j))
            corners(p, 10) = total(tree_w, yw(j))
        end if
    end do

    ! sweep along z: c2 (4), c23 (12)
    tree_w = 0
    cnt = 0
    do j = 1, nn
        p = zpt(j)
        if (zop(j) == 0) then
            if (lab(p) == 1) then
                cnt = cnt + 1
                call add(tree_w, mw, zw(j), 1)
            end if
        else
            corners(p, 4) = cnt
            corners(p, 12) = total(tree_w, zw(j))
        end if
    end do

    ! sweep along w: c3 (8)
    cnt = 0
    do j = 1, nn
        p = wpt(j)
        if (wop(j) == 0) then
            if (lab(p) == 1) cnt = cnt + 1
        else
            corners(p, 8) = cnt
        end if
    end do

    ! 3-D corners: c012 (7) and c013 (11) share the (x, y) divide-and-conquer stream
    call cdq_stream2(pxy, zxy, wxy, nxy, lab, n, mz, mw, tree_z, tree_w, &
                     touched_z, touched_w, corners(:, 7), corners(:, 11))
    ! c023 (13) and c123 (14)
    call cdq_stream(pxz, wxz, nxz, lab, n, mw, tree_w, touched_w, corners(:, 13))
    call cdq_stream(pyz, wyz, nyz, lab, n, mw, tree_w, touched_w, corners(:, 14))
    ! 4-D corner: c0123 (15)
    call cdq_stream(p4, w4, n4, lab, n, mw, tree_w, touched_w, corners(:, 15))

contains

    subroutine add(tree, m, i, v)
        implicit none
        integer, intent(in) :: m, i, v
        integer, intent(inout) :: tree(m)
        integer :: k
        k = i
        do while (k <= m)
            tree(k) = tree(k) + v
            k = k + iand(k, -k)
        end do
    end subroutine

    function total(tree, i)
        implicit none
        integer, intent(in) :: i
        integer, intent(in) :: tree(*)
        integer :: total, k
        total = 0
        k = i
        do while (k > 0)
            total = total + tree(k)
            k = k - iand(k, -k)
        end do
    end function

    subroutine cdq_stream(pe, re, nops, lab_arr, n_pts, mr, tree, touched, out)
        implicit none
        integer, intent(in) :: nops, n_pts, mr
        integer, intent(in) :: pe(nops), re(nops), lab_arr(n_pts)
        integer, intent(inout) :: tree(mr), touched(*)
        integer, intent(out) :: out(n_pts)
        integer :: jj, pp, ii, ss, top

        out = 0
        tree = 0
        top = 0
        do jj = 1, nops
            pp = pe(jj)
            if (pp < 0) then
                if (lab_arr(-pp) == 1) then
                    ii = re(jj)
                    do while (ii <= mr)
                        tree(ii) = tree(ii) + 1
                        top = top + 1
                        touched(top) = ii
                        ii = ii + iand(ii, -ii)
                    end do
                end if
            else if (pp > 0) then
                ii = re(jj)
                ss = 0
                do while (ii > 0)
                    ss = ss + tree(ii)
                    ii = ii - iand(ii, -ii)
                end do
                out(pp) = out(pp) + ss
            else
                do while (top > 0)
                    tree(touched(top)) = 0
                    top = top - 1
                end do
            end if
        end do
        do while (top > 0)
            tree(touched(top)) = 0
            top = top - 1
        end do
    end subroutine

    subroutine cdq_stream2(pe, ze, we, nops, lab_arr, n_pts, m_z, m_w, &
                           tr_z, tr_w, tch_z, tch_w, out_z, out_w)
        implicit none
        integer, intent(in) :: nops, n_pts, m_z, m_w
        integer, intent(in) :: pe(nops), ze(nops), we(nops), lab_arr(n_pts)
        integer, intent(inout) :: tr_z(m_z), tr_w(m_w), tch_z(*), tch_w(*)
        integer, intent(out) :: out_z(n_pts), out_w(n_pts)
        integer :: jj, pp, ii, ss, top_z, top_w

        out_z = 0
        out_w = 0
        tr_z = 0
        tr_w = 0
        top_z = 0
        top_w = 0
        do jj = 1, nops
            pp = pe(jj)
            if (pp < 0) then
                if (lab_arr(-pp) == 1) then
                    ii = ze(jj)
                    do while (ii <= m_z)
                        tr_z(ii) = tr_z(ii) + 1
                        top_z = top_z + 1
                        tch_z(top_z) = ii
                        ii = ii + iand(ii, -ii)
                    end do
                    ii = we(jj)
                    do while (ii <= m_w)
                        tr_w(ii) = tr_w(ii) + 1
                        top_w = top_w + 1
                        tch_w(top_w) = ii
                        ii = ii + iand(ii, -ii)
                    end do
                end if
            else if (pp > 0) then
                ii = ze(jj)
                ss = 0
                do while (ii > 0)
                    ss = ss + tr_z(ii)
                    ii = ii - iand(ii, -ii)
                end do
                out_z(pp) = out_z(pp) + ss
                ii = we(jj)
                ss = 0
                do while (ii > 0)
                    ss = ss + tr_w(ii)
                    ii = ii - iand(ii, -ii)
                end do
                out_w(pp) = out_w(pp) + ss
            else
                do while (top_z > 0)
                    tr_z(tch_z(top_z)) = 0
                    top_z = top_z - 1
                end do
                do while (top_w > 0)
                    tr_w(tch_w(top_w)) = 0
                    top_w = top_w - 1
                end do
            end if
        end do
        do while (top_z > 0)
            tr_z(tch_z(top_z)) = 0
            top_z = top_z - 1
        end do
        do while (top_w > 0)
            tr_w(tch_w(top_w)) = 0
            top_w = top_w - 1
        end do
    end subroutine

end subroutine

! The statistic of one split of a pooled sample of four dimensions: two whole numbers over n1 n2, the maxima of the terms of
! the points of each sample as origins.
subroutine ksnd4eval(pxy, zxy, wxy, nxy, pxz, wxz, nxz, pyz, wyz, nyz, p4, w4, n4, &
                     xpt, xop, xy, xz, xw, ypt, yop, yz, yw, zpt, zop, zw, wpt, wop, &
                     nn, lab, n, n1, my, mz, mw, totals, num)
    !f2py threadsafe
    implicit none
    integer, parameter :: i8 = selected_int_kind(18)
    integer, intent(in) :: nxy, nxz, nyz, n4, nn, n, n1, my, mz, mw
    integer, intent(in) :: pxy(nxy), zxy(nxy), wxy(nxy)
    integer, intent(in) :: pxz(nxz), wxz(nxz)
    integer, intent(in) :: pyz(nyz), wyz(nyz)
    integer, intent(in) :: p4(n4), w4(n4)
    integer, intent(in) :: xpt(nn), xop(nn), xy(nn), xz(nn), xw(nn)
    integer, intent(in) :: ypt(nn), yop(nn), yz(nn), yw(nn)
    integer, intent(in) :: zpt(nn), zop(nn), zw(nn)
    integer, intent(in) :: wpt(nn), wop(nn)
    integer, intent(in) :: lab(n)
    integer, intent(in) :: totals(n, 15)
    integer(i8), intent(out) :: num(2)
    integer, allocatable :: corners(:, :)
    integer :: first(0:15), second(0:15)
    integer :: i, bit, step, s, n2
    integer(i8) :: best, num1, num2

    n2 = n - n1
    allocate (corners(n, 15))
    call ksnd4count(pxy, zxy, wxy, nxy, pxz, wxz, nxz, pyz, wyz, nyz, p4, w4, n4, &
                    xpt, xop, xy, xz, xw, ypt, yop, yz, yw, zpt, zop, zw, wpt, wop, &
                    nn, lab, n, my, mz, mw, corners)

    num1 = 0
    num2 = 0
    do i = 1, n
        first(0) = n1
        second(0) = n2
        first(1:15) = corners(i, 1:15)
        second(1:15) = totals(i, 1:15) - first(1:15)
        do bit = 0, 3
            step = ishft(1, bit)
            do s = 0, 15
                if (iand(s, step) == 0) then
                    first(s) = first(s) - first(s + step)
                    second(s) = second(s) - second(s + step)
                end if
            end do
        end do
        best = 0
        do s = 0, 15
            best = max(best, abs(int(first(s), kind=i8) * n2 - int(second(s), kind=i8) * n1))
        end do
        if (lab(i) == 1) then
            num1 = max(num1, best)
        else
            num2 = max(num2, best)
        end if
    end do
    num(1) = num1
    num(2) = num2
end subroutine

! The statistics of splits of a pooled sample of one dimension: for every split two whole numbers over n1 n2, the maxima of the terms of
! the points of each sample as origins. The points come in the order of their coordinate as `rank`, their dense ranks, nondecreasing;
! column s of `lab` is 1 at the points of the first sample of split s. In one dimension an orthant is a ray: the ray at most the
! coordinate of the origin holds the whole tie group of the origin and the ray above it holds the rest, and the two rays give the same
! absolute difference of the fractions, |c1 n - hi n1| over n1 n2, with c1 the points of the first sample among the first hi points of
! the order and hi the end of the tie group; the origin lies in the ray at most its coordinate. Every split is one pass over its column
! of `lab`, so the splits of a block cost the block alone.
subroutine ksnd1eval(rank, lab, n, splits, n1, num)
    ! The wrapper releases the GIL around the call, so threads may run the kernel at the same time: the kernel must stay reentrant,
    ! with no saved state and its work arrays allocated on every call.
    !f2py threadsafe
    implicit none
    integer, parameter :: i8 = selected_int_kind(18)
    integer, intent(in) :: n, splits, n1
    integer, intent(in) :: rank(n), lab(n, splits)
    integer(i8), intent(out) :: num(2, splits)
    integer(i8) :: c1, term, num1, num2
    integer :: s, j, k, hi, group1

    do s = 1, splits
        c1 = 0
        num1 = 0
        num2 = 0
        j = 1
        do while (j <= n)
            hi = j
            do while (hi < n .and. rank(hi + 1) == rank(hi))
                hi = hi + 1
            end do
            group1 = 0
            do k = j, hi
                group1 = group1 + lab(k, s)
            end do
            c1 = c1 + group1
            term = abs(c1 * int(n, i8) - int(hi, i8) * int(n1, i8))
            if (group1 > 0) num1 = max(num1, term)
            if (hi - j + 1 > group1) num2 = max(num2, term)
            j = hi + 1
        end do
        num(1, s) = num1
        num(2, s) = num2
    end do
end subroutine
