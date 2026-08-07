module cfdio

    use precision
    use mpi

    implicit none

    ! In-solver gnuplot outputs (velocity_*.dat, colourmap_*.dat, and the .plt
    ! that plots them) are disabled: velocity is derived in post-processing
    ! (calc_vel) at full precision and plotting is done in Python. Set to
    ! .true. to restore them.
    logical, parameter :: write_field_outputs = .false.

contains

    subroutine writedatafiles(psi, m, n, wr, h, wb, b, re, v_infill, numiter, time, scale, nrun, tolerance, error, converged, outdir, comm)

        integer :: m, n, scale, nrun, comm

        integer :: wr, h, wb, b, numiter
        ! re is the unscaled Reynolds number kept in double so the metadata
        ! row is exact for every wp; error is the np convergence norm.
        double precision :: re, v_infill
        real(np) :: error
        logical :: converged
        double precision :: time, tolerance

        real(wp) ::  psi(0:m+1, 0:n+1)

        real(wp), allocatable :: vel(:,:,:)
        integer, allocatable :: rgb(:,:,:)

        real(wp) :: modvsq, hue
        integer :: size, rank, irank, i, j, k,  ierr, ix, iy

        integer, parameter :: tag = 1, iounitvel = 10, iounitcol = 11, iounitin = 12

        integer, dimension(MPI_STATUS_SIZE) :: status

        logical :: header_needed
        integer :: fsize
        character(len=256) :: datafile
        integer :: ln, stat

        character(len=*) :: outdir
        character(len=512) :: colour_file_name, velocity_file_name

        call mpi_comm_size(comm, size, ierr)
        call mpi_comm_rank(comm, rank, ierr)

        ! Compute local velocities and colours

        if (write_field_outputs) then

        allocate(rgb(3,m,n))
        allocate(vel(2,m,n))

        do i = 1, m
            do j = 1, n

                vel(1,i,j) =   (psi(i,j+1)-psi(i,j-1)) / 2.0_wp
                vel(2,i,j) = - (psi(i+1,j)-psi(i-1,j)) / 2.0_wp

                modvsq = vel(1,i,j)**2 + vel(2,i,j)**2
                hue = modvsq**0.4

                call hue2rgb(hue, rgb(1,i,j), rgb(2,i,j), rgb(3,i,j))

            end do
        end do

        end if

        !  Receive data

        if (rank == 0) then

            if (write_field_outputs) then

            if (len_trim(outdir) > 0) then
                write(colour_file_name, '(a,a,i0,a)') trim(outdir), '/colourmap_', nrun, '.dat'
                write(velocity_file_name, '(a,a,i0,a)') trim(outdir), '/velocity_', nrun, '.dat'
            else
                write(colour_file_name, '(a,i0,a)') 'colourmap_', nrun, '.dat'
                write(velocity_file_name, '(a,i0,a)') 'velocity_', nrun, '.dat'
            end if

            open(unit=iounitcol, file=colour_file_name, form='formatted')
            open(unit=iounitvel, file=velocity_file_name,  form='formatted')

            do irank = 0, size-1

                if (irank /= 0) then

                    call mpi_recv(rgb, 3*m*n, MPI_INTEGER, irank, tag, &
                            comm, status, ierr)

                    call mpi_recv(vel, 2*m*n*WP_COUNT, MPI_WP, irank, tag, &
                            comm, status, ierr)

                end if

                !  Write out

                do j = 1, n

                    iy = irank*n + j

                    do i = 1, m

                        ix = i

                        !  Write colour map of velocity magnitude at every point

                        write(iounitcol,fmt='(i4,1x,i4,1x,i3,1x,i3,1x,i3)') &
                                ix, iy, rgb(1,i,j), rgb(2,i,j), rgb(3,i,j)

                        !  Only write velocity vectors every "scale" points

                        if (mod(ix-1,scale) == (scale-1)/2 .and. &
                                mod(iy-1,scale) == (scale-1)/2         ) then

                            write(iounitvel,fmt='(i4,1x,i4,1x,g15.8,1x,g15.8)') &
                                    ix, iy, vel(1,i,j), vel(2,i,j)
                        end if

                    end do
                end do
            end do

            close(unit=iounitcol)
            close(unit=iounitvel)

            end if

            call get_environment_variable('CFD_INPUTS', datafile, ln, stat)
            if (stat /= 0 .or. ln == 0) datafile = '../inputs.dat'   ! fallback

            open(unit=iounitin, file=trim(datafile), form='formatted', status='unknown', &
                    access='sequential', position='append')

            ! Write input data header if file is empty
            inquire(unit=iounitin, size=fsize)

            ! If size <= 0 then the file either doesn't exist or is empty
            header_needed = (fsize <= 0)

            if (header_needed) then
                write(iounitin,'(a)') "# Hole width, location, and Reynold's number are given by their unscaled values."
                write(iounitin,'(a)') '# precision = 16 corresponds to half, 32 to single and 64 to double.'
                write(iounitin,'(a)') '# time taken in seconds'
                write(iounitin,'(a)') 'run_number,precision,n_ranks,r_width,r_loc,b_width,b_loc,re,v_infill,numiter,scale,tol,time,error,converged'
            end if

            ! Write input data to file
            write(iounitin,'(i0,",",i0,",",i0,",",i0,",",i0,",",i0,",",i0,",",f0.3,",",g11.4,",",i0,",",i0,",",g11.4,",",g11.4,",",g11.4,",",l1)') &
                    nrun, wp*8, size, wr, h, wb, b, re, v_infill, numiter, scale, tolerance, time, error, converged

            close(unit=iounitin)

        else

            if (write_field_outputs) then
            call mpi_ssend(rgb, 3*m*n, MPI_INTEGER, 0, tag, comm, ierr)
            call mpi_ssend(vel, 2*m*n*WP_COUNT, MPI_WP, 0, tag, comm, ierr)
            end if

        end if

    end subroutine writedatafiles

    subroutine writesnapindex(nrun, isnap, iter, error, outdir)

        !  One line per convergence snapshot: which iteration it was taken at and what
        !  the normalised error was there.  Rank 0 only; appends, so the file accumulates
        !  across the run and is complete when the run ends.
        !
        !  This exists because a snapshot field on its own is unusable -- the ML side has
        !  to know how converged each input was, and that is not recoverable from the
        !  field alone.  Written as its own file rather than appended to inputs.dat
        !  because inputs.dat is one row per run with a fixed schema, and several tools
        !  parse it positionally.

        integer :: nrun, isnap, iter
        real(np) :: error
        character(len=*) :: outdir
        character(len=512) :: fname
        integer, parameter :: iounit = 11
        logical :: exists

        if (len_trim(outdir) > 0) then
            write(fname, '(a,a,i0,a)') trim(outdir), '/snapshots_', nrun, '.txt'
        else
            write(fname, '(a,i0,a)') 'snapshots_', nrun, '.txt'
        end if

        inquire(file=fname, exist=exists)

        open(unit=iounit, file=fname, position='append', action='write')

        if (.not. exists) then
            write(iounit, '(a)') '# snapshot index for one run'
            write(iounit, '(a)') '# isnap iter error'
        end if

        write(iounit, '(i0,1x,i0,1x,e16.9)') isnap, iter, error

        close(iounit)

    end subroutine writesnapindex


    subroutine writerawfieldfiles(psi, m, n, nrun, outdir, comm, fieldname, nametag)

        !  Writes any [0:m+1, 0:n+1] slab-decomposed field to
        !      <outdir>/<fieldname>_<nrun><nametag>.dat
        !
        !  `fieldname` and `nametag` were added 2026-07-30 for the zeta dump and the
        !  convergence snapshots. The routine was already generic in its array argument
        !  but hardcoded the name 'psi_<nrun>.dat', so it could only ever write one field.
        !
        !  NAMING IS LOAD-BEARING, do not "tidy" it. scripts/dataset.py:112 globs
        !  **/psi_*.dat recursively and then keeps only names matching psi_(\d+)\.dat$.
        !  So:
        !    psi_7.dat        -> paired as run 7, as before
        !    zet_7.dat        -> never matched by the glob at all
        !    psi_7_s03.dat    -> matched by the glob, REJECTED by the regex, skipped
        !  A snapshot named psi_7.dat in a subdirectory would instead be picked up as a
        !  duplicate of run 7 and silently shadow it. Keep the nametag non-empty for
        !  anything that is not the converged field.

        integer :: m, n, nrun, comm    ! n is the local slab height (ln)
        integer, parameter :: iounit = 10, tag = 1

        real(wp) :: psi(0:m+1, 0:n+1)
        real(wp), allocatable :: buf(:,:)
        integer, dimension(MPI_STATUS_SIZE) :: status
        integer :: size, rank, ierr, irank, i, j

        character(len=*) :: outdir, fieldname, nametag
        character(len=512) :: psi_file_name

        !  Maximum record length for the field file. ONE GRID ROW IS ONE RECORD --
        !  '(*(g0,:,","))' writes all m values of a row as a single comma-separated
        !  record -- so the record grows with the grid, and a sequential formatted file
        !  opened without RECL gets the compiler's default maximum.
        !
        !  MEASURED under gfortran: g0 on a double is at most 15 characters here, and a
        !  1024^2 row comes to 15,750 bytes. Doubling the grid doubles that, so 2048^2
        !  lands around 31.5 KB -- and that is where it broke on ARCHER2 (job 14665363,
        !  2026-08-07), while every 1024^2 sweep before it was fine. The exact default
        !  is INFERRED rather than measured, since CCE's g0 may be wider than
        !  gfortran's, but it sits between the two: 1024^2 writes, 2048^2 does not.
        !
        !  The failure is not graceful. The run dies mid-write with
        !      lib-4211 : UNRECOVERABLE library error
        !      A WRITE operation tried to write a record that was too long.
        !  AFTER the solve has finished, so the entire job's compute is lost -- at
        !  2048^2 that is hours on 8 nodes.
        !
        !  Computed from m rather than hardcoded: a fixed number would have to be
        !  revisited at 4096^2 and would fail exactly the same way. 32 bytes per value
        !  is ~2x the measured worst case, which leaves room for a wider g0 under
        !  another compiler; the 256 covers the header line. RECL on a SEQUENTIAL file
        !  is a MAXIMUM, not a fixed size, so over-estimating costs nothing -- verified
        !  bit-identical output with and without it at the same rank count.
        integer :: reclen

        call mpi_comm_size(comm, size, ierr)
        call mpi_comm_rank(comm, rank, ierr)

        allocate(buf(m, n))

        if (rank == 0) then
            if (len_trim(outdir) > 0) then
                write(psi_file_name, '(a,a,a,a,i0,a,a)') trim(outdir), '/', &
                        trim(fieldname), '_', nrun, trim(nametag), '.dat'
            else
                write(psi_file_name, '(a,a,i0,a,a)') trim(fieldname), '_', nrun, &
                        trim(nametag), '.dat'
            end if

            reclen = 32*m + 256
            open(unit=iounit, file=psi_file_name, form='formatted', recl=reclen)

            ! Write header comments
            write(iounit, '(a)') '# x increases left to right, y increases top to bottom'
                
            do irank = 0, size-1

                if (irank == 0) then
                buf(1:m, 1:n) = psi(1:m, 1:n)      ! rank 0's own interior
                else
                call mpi_recv(buf, m*n*WP_COUNT, MPI_WP, irank, tag, comm, status, ierr)
                end if 
                do j = 1, n
                write(iounit, '(*(g0,:,","))') (buf(i,j), i = 1, m)
                end do

            end do
            close(unit=iounit)

        else

            buf(1:m, 1:n) = psi(1:m, 1:n)            ! pack interior contiguously
            call mpi_ssend(buf, m*n*WP_COUNT, MPI_WP, 0, tag, comm, ierr)

        end if

        deallocate(buf)

    end subroutine writerawfieldfiles

    subroutine writeplotfile(m, n, wr, wb, b, h, re, scale, nrun, outdir)

        integer :: m, n, wr, wb, b, h, scale, nrun
        real(wp) :: re
        integer, parameter :: iounit = 10

        character(len=*) :: outdir
        character(len=512) :: plot_file_name

        ! The .plt only drives gnuplot over the colourmap/velocity files; skip
        ! writing it when those are disabled (plotting is done in Python).
        if (.not. write_field_outputs) return

        if (len_trim(outdir) > 0) then
            plot_file_name = trim(outdir)//'/cfd_mpi.plt'
        else
            plot_file_name = 'cfd_mpi.plt'
        end if

        open(unit=iounit, file=plot_file_name, form='formatted')

        write(iounit,*) 'set size square'
        write(iounit,*) 'set key off'
        ! write(iounit,*) 'unset xtics'
        ! write(iounit,*) 'unset ytics'
        write(iounit,fmt='('' set title "m = '',i3,'', n = '', i3,'', scale = '',i2,&
            &'', r_{width} = '',i3, '', b_{width} = '', i3,'', r_{loc} = '', i3, &
            &'', b_{loc} = '', i3,'', re = '', f5.2,''\n '', i2, '' bit precision. " '')')&
            m/scale, n/scale, scale, wr, wb, h, b, re*scale, wp*8

        write(iounit,fmt='('' set xrange ['',i4,'':'',i4, '']'')') 1-scale, m+scale
        write(iounit,fmt='('' set yrange ['',i4,'':'',i4, '']'')') 1-scale, n+scale

        write(iounit,fmt='('' plot "colourmap_'',i0,''.dat" w rgbimage, "velocity_'',i0, ''.dat" u 1:2:&
                &('',i2,''*0.75*$3/sqrt($3**2+$4**2)):&
                &('',i2,''*0.75*$4/sqrt($3**2+$4**2)) &
                &with vectors  lc rgb "#ffffff"'')') nrun, nrun, scale, scale

        close(unit=iounit)

    end subroutine writeplotfile



    subroutine hue2rgb(hue, r, g, b)

        real(wp) :: hue

        integer :: r, g, b
        integer, parameter :: rgbmax = 255

        r = rgbmax*colfunc(hue-1.0)
        g = rgbmax*colfunc(hue-0.5)
        b = rgbmax*colfunc(hue    )

    end subroutine hue2rgb


    real(wp) function colfunc(x)

        real(wp) :: x, absx, val

        real(wp), parameter :: x1 = 0.2, x2 = 0.5

        absx = abs(x)

        if (absx .gt. x2) then
            val = 0.0
        else if (absx .lt. x1) then
            val = 1.0
        else
            val = 1.0 - ((absx-x1)/(x2-x1))**2
        end if

        colfunc = val

    end function colfunc

end module cfdio
