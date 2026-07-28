program cfd

    use mpi

    use precision
    use boundary
    use jacobi
    use cfdio

    implicit none

    ! Output frequency

    integer, parameter :: printfreq = 1000

    ! Variables associated with convergence.  Norms accumulate in np ("norm
    ! precision", == wp for single/double, double for half -- see precision).

    real(np) :: localerror, error, localbnorm, bnorm

    ! Convergence mode, selected with "-convmode point|window" (default point):
    !   point  - stop as soon as the instantaneous error drops below tolerance
    !            (the original behaviour)
    !   window - keep a rolling average of the error over the last `windowsize`
    !            iterations and declare convergence once that average stops
    !            changing between successive (adjacent, non-overlapping) windows
    !            by more than `tolerance` -- i.e. the error has plateaued.
    ! errwin is a circular buffer of the most recent errors and winsum is their
    ! running sum, giving the window average in O(1) per step; both are only
    ! used in window mode.  `error` is already globally reduced below, so every
    ! rank keeps an identical window and decides to exit on the same iteration.

    ! windowsize 10000, not 100. This file said 100 in every commit, but the
    ! ARCHER2 build that produced data/datasets/dataset_converged used 10000 and
    ! the change was never brought back into the repo. The recorded results say
    ! so unambiguously: window mode stops once the rolling average falls below
    ! roughly tolerance/(windowsize*(1-rho)), and with Jacobi's
    ! 1-rho ~ pi^2/(2N^2) that predicts a final error of 2.1e-7 at 1024^2 and
    ! 5.3e-8 at 512^2 for windowsize=10000, against 1.96e-7 and 3.86e-8 actually
    ! recorded in inputs.dat. windowsize=100 predicts values 100x larger.
    !
    ! Do not "tidy" this back to 100 without regenerating the dataset: the
    ! window width sets where a run stops, so it changes the data, not just the
    ! runtime.
    logical :: windowconv = .false.    ! .true. selects the sliding-window mode
    integer, parameter :: windowsize = 10000
    real(np) :: errwin(windowsize)     ! circular buffer of recent errors
    real(np) :: winsum = 0.0_np        ! running sum of the values in errwin
    real(np) :: curravg, prevavg = 0.0_np
    integer  :: nwin = 0               ! number of errors accumulated so far
    integer  :: widx                   ! current slot in the circular buffer
    logical  :: haveprev = .false.     ! has a previous window average been stored?

    ! Set tolerance for convergence; zero or negative means do not check

    double precision :: tolerance = 0.0d0

    ! Main arrays

    real(wp), allocatable ::  psi(:,:), zet(:,:)
    real(wp), allocatable ::  psitmp(:,:), zettmp(:,:)

    ! Command-line arguments

    integer :: scalefactor,  numiter, nrun = 1

    ! The Reynolds number is parsed and kept in double so the metadata records
    ! the exact requested value whatever wp is; the solver works with the
    ! wp copy re (scaled by the grid factor below).
    double precision :: re_in= -1.0d0  ! re = 3.7 seems to be stability limit with Jacobi

    ! Inflow speed through the right hole, in psi units per grid cell. This sets
    ! the entire psi boundary condition (see boundarypsi) and so is an input,
    ! not a measurement; 2.0 reproduces the boundary condition used previously.
    double precision :: v_infill = 1.0d0
    real(wp) :: re

    ! Command-line parsing variables
    integer :: nargs, i

    integer, parameter :: maxline = 32
    character(len=maxline) :: tmparg

    !  Convergence mode as read from the command line (see windowconv above)

    character(len=maxline) :: convmode = 'point'

    !  Output directory (empty means current directory)

    character(len=256) :: outdir = ''

    !  Basic sizes of simulation

    integer  :: bbase = 10 ! distance of bottom home from left boundary
    integer  :: hbase = 15 ! distance of right hole from bottom boundary

    integer  :: wrbase = 5 ! width of hole on right side
    integer  :: wbbase = 5 ! width of hole on bottom

    integer :: mbase = 32
    integer :: nbase = 32

    logical :: irrotational = .true., checkerr = .false., converged = .false.

    !  Some auxiliary parameters and variables

    integer :: m, n, ln, b, h, wr, wb
    integer :: iter

    double precision :: tstart, tstop, ttot, titer, modvsq, hue

    !  Variables needed for parallelisation

    integer :: comm, rank, size, ierr

    !  Are we stopping based on tolerance?

    

    !  Parallel initialisation

    comm = MPI_COMM_WORLD

    call mpi_init(ierr)

    call mpi_comm_rank(comm, rank, ierr)
    call mpi_comm_size(comm, size, ierr)

    !  Read in parameters

    if (command_argument_count() .lt. 2) then
        write(*,*) 'Usage: cfd <scale> <numiter> [-r reylonds] [-v infill speed] [-wrbase width of right hole] [-wbbase width of bottom hole] [-hbase location of right hole] [-bbase &
        location of bottom hole] [-mbase width of box] [-nbase height of box] [-nrun run number] [-tol tolerance] [-convmode point|window] [-outdir output directory]'
        stop
    end if

    if (rank == 0) then

        call get_command_argument(1, tmparg)
        read(tmparg,*) scalefactor
        call get_command_argument(2, tmparg)
        read(tmparg,*) numiter

        nargs = command_argument_count()
        i = 3

        do while (i .le. nargs)
            call get_command_argument(i, tmparg)

            select case (trim(tmparg))

                case ("-r")
                    if (i .lt. nargs) then
                        call get_command_argument(i+1, tmparg)
                        read(tmparg, *) re_in
                        irrotational = .false.
                        i = i + 1
                    end if

                case ("-v")
                    if (i .lt. nargs) then
                        call get_command_argument(i+1, tmparg)
                        read(tmparg, *) v_infill
                        i = i + 1
                    end if

                case ("-wrbase")
                    if (i .lt. nargs) then
                        call get_command_argument(i+1, tmparg)
                        read(tmparg, *) wrbase
                        i = i + 1
                    end if
                case ("-wbbase")
                    if (i .lt. nargs) then
                        call get_command_argument(i+1, tmparg)
                        read(tmparg, *) wbbase
                        i = i + 1
                    end if
                case ("-bbase")
                    if (i .lt. nargs) then
                        call get_command_argument(i+1,tmparg)
                        read(tmparg, *) bbase
                        i = i + 1
                    end if
                case ("-hbase")
                     if (i .lt. nargs) then
                        call get_command_argument(i+1, tmparg)
                        read(tmparg, *) hbase
                        i = i + 1
                    end if
                case ("-mbase")
                    if (i .lt. nargs) then
                        call get_command_argument(i+1, tmparg)
                        read(tmparg, *) mbase
                        i = i + 1
                    end if
                case ("-nbase")
                    if (i .lt. nargs) then
                        call get_command_argument(i+1, tmparg)
                        read(tmparg, *) nbase
                        i = i + 1
                    end if
                case ("-nrun")
                    if (i .lt. nargs) then
                        call get_command_argument(i+1, tmparg)
                        read(tmparg, *) nrun
                        i = i + 1
                    end if
                case ("-tol")
                    if (i .lt. nargs) then
                        call get_command_argument(i+1, tmparg)
                        read(tmparg, *) tolerance
                        i = i + 1
                    end if
                case ("-convmode")
                    if (i .lt. nargs) then
                        call get_command_argument(i+1, convmode)
                        i = i + 1
                    end if
                case ("-outdir")
                    if (i .lt. nargs) then
                        call get_command_argument(i+1, outdir)
                        i = i + 1
                    end if
            end select

            i = i + 1

        end do

        if (tolerance .gt. 0.0) checkerr = .true.

        !  Resolve the convergence mode (mpi_abort so all ranks die together
        !  on bad input rather than deadlocking on the broadcasts below)

        select case (trim(convmode))
            case ("point")
                windowconv = .false.
            case ("window")
                windowconv = .true.
            case default
                write(*,*) 'ERROR: unrecognised -convmode "', trim(convmode), &
                        '"; expected "point" or "window"'
                call mpi_abort(comm, 1, ierr)
        end select

        if (.not. checkerr) then
            write(*,fmt='('' Scale factor = '',i3,'', iterations = '', i6, '', r_width = '', i3, '', b_width = '', i3, '', r_loc = '', i3, '', b_loc = '', i3)') &
                    scalefactor, numiter, wrbase, wbbase, hbase, bbase
        else
            write(*,fmt='('' Scale factor = '',i3,'', iterations = '', i6, '', r_width = '', i3, '', b_width = '', i3, '', r_loc = '', i3, '', b_loc = '', i3, &
    '', tolerance = '', g11.4, '', convmode = '', a)') &
                    scalefactor, numiter, wrbase, wbbase, hbase, bbase, tolerance, trim(convmode)
        end if

        if (irrotational) then

            write(*,*) 'Irrotational flow'

        else

            write(*,fmt='('' Reynolds number = '', f6.3)') re_in

        end if

        if (bbase+wbbase >= mbase) then
            write(*, *) 'Warning: bottom hole is outside of the box.'
        end if

        if (hbase+wrbase >= nbase) then
            write(*, *) 'Warning: right hole is outside of the box.'
        end if

    end if

    !  Broadcast runtime parameters to all the other processors

    call mpi_bcast(scalefactor,  1, MPI_INTEGER, 0, comm, ierr)
    call mpi_bcast(numiter,      1, MPI_INTEGER, 0, comm, ierr)
    call mpi_bcast(re_in, 1,  MPI_DOUBLE_PRECISION, 0, comm, ierr)
    ! Every rank builds part of the right-hand edge, so all of them need this
    call mpi_bcast(v_infill, 1, MPI_DOUBLE_PRECISION, 0, comm, ierr)
    call mpi_bcast(irrotational, 1, MPI_LOGICAL, 0, comm, ierr)

    ! Need to broadcast the other runtime parameters

    call mpi_bcast(wrbase, 1, MPI_INTEGER, 0, comm, ierr)
    call mpi_bcast(wbbase, 1, MPI_INTEGER, 0, comm, ierr)
    call mpi_bcast(hbase,  1, MPI_INTEGER, 0, comm, ierr)
    call mpi_bcast(bbase,  1, MPI_INTEGER, 0, comm, ierr)
    call mpi_bcast(mbase,  1, MPI_INTEGER, 0, comm, ierr)
    call mpi_bcast(nbase,  1, MPI_INTEGER, 0, comm, ierr)
    call mpi_bcast(tolerance,  1, MPI_DOUBLE_PRECISION, 0, comm, ierr)
    call mpi_bcast(checkerr,  1, MPI_LOGICAL, 0, comm, ierr)
    call mpi_bcast(windowconv,  1, MPI_LOGICAL, 0, comm, ierr)

    !  Calculate b, h & w and m & n

    b = bbase*scalefactor
    h = hbase*scalefactor
    wr = wrbase*scalefactor
    wb = wbbase*scalefactor
    m = mbase*scalefactor
    n = nbase*scalefactor

    re = real(re_in / dble(scalefactor), wp)

    !  Calculate local size

    ln = n/size

    !  Consistency check

    if (size*ln /= n) then

        if (rank == 0) write(*,*) 'ERROR: n = ', n, ' does not divide onto ', &
                size, ' processes'

        call mpi_finalize(ierr)
        stop

    end if

    if (rank == 0) then
        write(*,fmt='('' Running CFD on '', i4, '' x '', i4, '' grid using '', &
                &i4, '' process(es) and '', i2, '' bit precision.'' )') m, n, size, wp*8
    end if

    !  Allocate arrays, including halos on psi and tmp

    allocate(psi(0:m+1, 0:ln+1))
    allocate(zet(0:m+1, 0:ln+1))

    allocate(psitmp(0:m+1, 0:ln+1))

    if (.not. irrotational) then

        allocate(zettmp(0:m+1, 0:ln+1))

    end if

    !  Zero the psi array

    psi(:,:) = 0.0
    zet(:,:) = 0.0

    !  Set the psi boundary condtions which are constant

    call boundarypsi(psi, m, ln, b, h, wr, wb, v_infill, comm)

    !  Compute normalisation factor for error (accumulated in np: a half
    !  precision sum of squares would overflow at 65504)

    localbnorm = sum(real(psi(:,:), np)**2)

    !  Do a boundary swap of psi

    call haloswap(psi, m, ln, comm)

    if (.not. irrotational) then

        !    Update the zeta boundary condtions which depend on psi

        call boundaryzet(zet, psi, m, ln, comm)

        !    Update the normalisation

        localbnorm = localbnorm + sum(real(zet(:,:), np)**2)

        !  Do a boundary swap of zeta

        call haloswap(zet, m, ln, comm)

    end if

    call mpi_allreduce(localbnorm, bnorm, 1, MPI_NP, &
            MPI_SUM, MPI_COMM_WORLD, ierr)

    bnorm = sqrt(bnorm)

    !  Begin iterative Jacobi loop

    if (rank == 0) then
        write(*,*)
        write(*,*) 'Starting main loop ...'
        write(*,*)
    end if

    !  Barriers purely to get consistent timing - not needed for correctness

    call mpi_barrier(comm, ierr)

    tstart = mpi_wtime()
    do iter = 1, numiter
        !  Compute the new psi based on the old one

        if (irrotational) then

            !  Call function with no vorticity

            call jacobistep(psitmp, psi, m, ln)

        else

            !  Call function containing vorticity

            call jacobistepvort(zettmp, psitmp, zet, psi, m, ln, re)

        end if

        !  Compute current error value if required

        if (checkerr .or. iter == numiter) then

            localerror = deltasq(psitmp, psi, m, ln)

            if (.not. irrotational) then

                localerror = localerror + deltasq(zettmp, zet, m, ln)

            end if

            call mpi_allreduce(localerror, error, 1, MPI_NP, &
                    MPI_SUM, MPI_COMM_WORLD, ierr)

            error = sqrt(error)

            error = error / bnorm

        end if

        !  Check for convergence and quit early if reached

        if (checkerr .and. .not. windowconv) then

            !  point mode: stop as soon as the error drops below tolerance

            if (error .lt. tolerance) then
                converged = .true.
                if (rank == 0) write(*,*) 'CONVERGED iteration ', iter, &
                        ': terminating'
                exit
            end if

        else if (checkerr) then

            !  window mode: update the rolling error average and quit early
            !  once it has stopped changing between successive windows

            widx = mod(iter-1, windowsize) + 1

            !  Drop the value leaving the window before adding the new one

            if (nwin .ge. windowsize) winsum = winsum - errwin(widx)

            errwin(widx) = error
            winsum       = winsum + error
            nwin         = nwin + 1

            !  Every time a full window has elapsed, compare this window's
            !  average with the previous window's; if they agree to within
            !  tolerance the error has plateaued and we are converged.  All
            !  ranks run this on identical data, so they exit together.

            if (mod(nwin, windowsize) == 0) then

                curravg = winsum / real(windowsize, np)

                if (haveprev .and. abs(curravg - prevavg) .lt. tolerance) then
                    converged = .true.
                    if (rank == 0) write(*,*) 'CONVERGED iteration ', iter, &
                            ': rolling error average steady at ', curravg, &
                            ' -- terminating'
                    exit
                end if

                prevavg  = curravg
                haveprev = .true.

            end if

        end if

        !  Copy back

        psi(1:m, 1:ln) = psitmp(1:m, 1:ln)

        if (.not. irrotational) then

            zet(1:m, 1:ln) = zettmp(1:m, 1:ln)

        end if

        !  Do a boundary swap

        call haloswap(psi, m, ln, comm)

        if (.not. irrotational) then

            call haloswap(zet, m, ln, comm)

            !    Update the zeta boundary condtions which depend on psi

            call boundaryzet(zet, psi, m, ln, comm)

        end if

        !  End iterative Jacobi loop

        if (mod(iter,printfreq) == 0) then

            if (rank == 0) then

                if (.not. checkerr) then
                    write(*,*) 'completed iteration ', iter
                else if (windowconv) then
                    write(*,*) 'completed iteration ', iter, ', error = ', error, &
                            ', rolling avg = ', winsum / real(min(nwin, windowsize), np)
                else
                    write(*,*) 'completed iteration ', iter, ', error = ', error
                end if

            end if
        end if

    end do

    if (iter .gt. numiter) iter = numiter

    call mpi_barrier(comm, ierr)

    tstop = mpi_wtime()

    ttot  = tstop-tstart
    titer = ttot/dble(iter)

    if (rank == 0) then

        write(*,*)
        write(*,*) '... finished'
        write(*,*)
        write(*,fmt='('' After    '', i6, '' iterations, error is '', g11.4)') &
                iter, error
        write(*,fmt='('' Time for '', i6, '' iterations was '',&
                &g11.4, '' seconds'')') iter, ttot
        write(*,fmt='('' Each individual iteration took '', g11.4, '' seconds'')') &
                titer
        write(*,*)
        write(*,*) 'Writing output file ...'

    end if

    !  Output results
    call writedatafiles(psi, m, ln, wrbase, hbase, wbbase, bbase, re_in, v_infill, iter, ttot, scalefactor, nrun, tolerance, error, converged, outdir, comm)
    call writerawfieldfiles(psi, m, ln, nrun, outdir, comm)
    !  Output gnuplot file

    if (rank == 0) then
        call writeplotfile(m, n, wrbase, wbbase, bbase, hbase, re, scalefactor, nrun, outdir)

    end if

    ! Finish

    call mpi_finalize(ierr)

    if (rank == 0) then
        write(*,*) ' ... finished'
        write(*,*)
        write(*,*) 'CFD completed'
        write(*,*)
    end if

end program cfd
