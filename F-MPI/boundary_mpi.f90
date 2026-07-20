module boundary

    use precision
    use mpi

    implicit none

contains

    subroutine boundarypsi(psi, m, n, b, h, wr, wb, v_infill, comm)

        integer :: m, n, b, h, wr, wb, comm

        real(wp), dimension(0:m+1, 0:n+1) :: psi

        integer, dimension(MPI_STATUS_SIZE) :: status

        integer :: size, rank, ierr, i, j
        integer :: jstart, jstop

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

        call mpi_comm_size(comm, size, ierr)
        call mpi_comm_rank(comm, rank, ierr)

        jstart = n*rank + 1
        jstop  = jstart + n - 1

        !  Set the boundary conditions on the bottom edge

        if (rank == 0) then

            do i = b+1, b+wb-1
                psi(i, 0) = slope_b * real(i-b, wp)
            end do

            do i = b+wb, m
                psi(i, 0) = flux
            end do

            write(*,fmt='(''Characteristic speed: '', g12.7 )') v_infill

        end if

        !  Set the boundary conditions on the right hand side

        do j = 1, h

            if (j .ge. jstart .and. j .le. jstop) then
                psi(m+1,j-jstart+1) = flux
            end if

        end do

        do j = h+1, h+wr-1

            if (j .ge. jstart .and. j .le. jstop) then
                psi(m+1,j-jstart+1) = slope_r * real(h+wr-j, wp)
            end if

        end do
    end subroutine boundarypsi

    
    subroutine boundaryzet(zet, psi, m, n, comm)

        integer :: m, n, comm

        real(wp), dimension(0:m+1, 0:n+1) :: zet, psi

        integer, dimension(MPI_STATUS_SIZE) :: status

        integer :: size, rank, ierr, i, j

        call mpi_comm_size(comm, size, ierr)
        call mpi_comm_rank(comm, rank, ierr)

        ! Set the zeta boundary conditions which depend on psi

        do j = 1, n

            zet(0,  j) = 2.0_wp*(psi(1,j) - psi(0,  j))
            zet(m+1,j) = 2.0_wp*(psi(m,j) - psi(m+1,j))

        end do

        if (rank == 0) then

            do i = 1, m
                zet(i,0) = 2.0_wp*(psi(i,  1)-psi(i,0))
            end do

        end if

        if (rank == size-1) then

            do i = 1, m
                zet(i,n+1) = 2.0_wp*(psi(i,n)-psi(i,n+1))
            end do

        end if

    end subroutine boundaryzet

    subroutine haloswap(x, m, n, comm)

        integer :: m, n, comm, rank, uprank, dnrank, size, ierr

        real(wp) :: x(0:m+1, 0:n+1)

        integer, parameter :: tag = 1

        integer, dimension(MPI_STATUS_SIZE) :: status

        call mpi_comm_size(comm, size, ierr)
        call mpi_comm_rank(comm, rank, ierr)

        !  No need to halo swap for serial code

        if (size > 1) then

            !  Send upper boundaries and receive lower ones

            !  Counts are m*WP_COUNT: one count unit per element for single/
            !  double, and bytes for half (see precision_mpi.F90).

            if (rank == 0) then

                call mpi_send(x(1,n), m*WP_COUNT, MPI_WP, rank+1, &
                        tag, comm, ierr)

            else if (rank == size-1) then

                call mpi_recv(x(1,0), m*WP_COUNT, MPI_WP, rank-1, &
                        tag, comm, status, ierr)
            else

                call mpi_sendrecv(x(1,n), m*WP_COUNT, MPI_WP, rank+1, tag, &
                        x(1,0), m*WP_COUNT, MPI_WP, rank-1, tag, &
                        comm, status, ierr)

            end if

            !  Send lower boundaries and receive upper ones

            if (rank == 0) then

                call mpi_recv(x(1,n+1), m*WP_COUNT, MPI_WP, rank+1, &
                        tag, comm, status, ierr)

            else if (rank == size-1) then

                call mpi_send(x(1,1), m*WP_COUNT, MPI_WP, rank-1, &
                        tag, comm, ierr)

            else

                call mpi_sendrecv(x(1,1)  , m*WP_COUNT, MPI_WP, rank-1, tag, &
                        x(1,n+1), m*WP_COUNT, MPI_WP, rank+1, tag, &
                        comm, status, ierr)
            end if

        end if

    end subroutine haloswap

end module boundary
