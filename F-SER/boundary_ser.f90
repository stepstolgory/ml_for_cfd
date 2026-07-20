module boundary

    use precision

    implicit none

contains

    subroutine boundarypsi(psi, m, n, b, h, wr, wb, v_infill)

        integer :: m, n, b, h, wr, wb
        real(wp), dimension(0:m+1, 0:n+1) :: psi

        integer :: i, j

        double precision :: v_infill
        real(wp) :: flux, slope_r, slope_b

        !  Delta-psi across a hole is the volumetric flux through it, so fixing
        !  it at the inlet (speed v_infill over width wr) and reusing the same
        !  value at the outlet is what conserves mass. Each ramp then spans the
        !  whole flux over its own width, which keeps the boundary continuous
        !  for any wr, wb and makes the speeds v_infill in and flux/wb out.

        flux    = real(v_infill * dble(wr),            wp)
        slope_r = real(v_infill,                       wp)   ! flux/wr
        slope_b = real(v_infill * dble(wr) / dble(wb), wp)   ! flux/wb

        !  Set the boundary conditions on the bottom edge
        !  Using (x,y) indexing format for array where y starts at 0 at the bottom

        do i = b+1, b+wb-1
            psi(i, 0) = slope_b * real(i-b, wp)
        end do

        do i = b+wb, m
            psi(i, 0) = flux
        end do

        write(*,fmt='(''Characteristic speed: '', g12.7 )') v_infill

        !  Set the boundary conditions on the right hand side

        do j = 1, h

            psi(m+1,j) = flux

        end do

        do j = h+1, h+wr-1

            psi(m+1,j) = slope_r * real(h+wr-j, wp)

        end do

    end subroutine boundarypsi

    subroutine boundaryzet(zet, psi, m, n)

        integer :: m, n

        real(wp), dimension(0:m+1, 0:n+1) :: zet, psi

        integer :: i, j

        ! Set the zeta boundary conditions which depend on psi

        do j = 1, n

            zet(0,  j) = 2.0_wp*(psi(1,j) - psi(0,  j))
            zet(m+1,j) = 2.0_wp*(psi(m,j) - psi(m+1,j))

        end do

        do i = 1, m
            zet(i,0) = 2.0_wp*(psi(i,  1)-psi(i,0))
        end do

        do i = 1, m
            zet(i,n+1) = 2.0_wp*(psi(i,n)-psi(i,n+1))
        end do

    end subroutine boundaryzet

end module boundary
