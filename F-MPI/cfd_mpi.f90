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
    ! windowsize is a RUNTIME argument (-windowsize), not a compile-time constant.
    ! It has to be, for two reasons. It sets where a run stops, so a build-time
    ! value is invisible in the data -- exactly how 100-vs-10000 drifted between
    ! this file and the ARCHER2 build without being detectable afterwards. And it
    ! must vary across a sweep: window mode stops once the rolling average falls
    ! below ~tolerance/(windowsize*(1-rho)), and with Jacobi's 1-rho ~ pi^2/(2N^2)
    ! that threshold grows as N^2. Once it rises above the float32 update floor
    ! (~eps = 1.19e-7) the test fires on the decay curve instead of on a genuine
    ! plateau, and the run stops before it has stagnated. Margin (floor/threshold)
    ! at tolerance = 1e-8, windowsize = 10000:
    !
    !     32^2  575x    256^2   9.0x    1024^2  0.56x  <- fires early
    !     64^2  144x    512^2   2.2x    2048^2  0.14x  <- fires early
    !    128^2   36x
    !
    ! Holding the margin fixed needs windowsize proportional to N^2: 10000 at
    ! 512^2 means 40000 at 1024^2 and 160000 at 2048^2. Five of the seventeen
    ! 1024^2 single-precision runs in dataset_dpconv stopped 3-4x early because
    ! of this; see docs/HANDOFF.md.
    logical :: windowconv = .false.    ! .true. selects the sliding-window mode
    integer :: windowsize = 10000      ! -windowsize; default is the historic value
    real(np), allocatable :: errwin(:) ! circular buffer of recent errors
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

    !  Convergence snapshots (-nsnap), added 2026-07-30, REWRITTEN 2026-07-31.
    !
    !  Dumps the field at nsnap points on its way to convergence, so the ML side gets
    !  samples of the correction operator at a range of residual magnitudes instead of
    !  only the converged one. The solver is deterministic, so these are exact and
    !  reproducible, not noisy replicas.
    !
    !  ---- Why the first design produced unequal counts, and what replaced it ----
    !
    !  v1 built a fixed ladder of nsnap thresholds, log-spaced from the error at the
    !  first check down to `tolerance`, and snapshotted the first time `error` crossed
    !  each. That silently produced FEWER than nsnap snapshots on the larger grids: on
    !  dataset_snap4ws every run at <= 128^2 got all 4 while 45 of 51 at >= 256^2 got 3.
    !
    !  The cause is that `tolerance` means two different things in the two convergence
    !  modes, and the ladder used it as though it meant one:
    !      point mode   stop when  error < tolerance             -- an ERROR LEVEL
    !      window mode  stop when  |avg_k - avg_{k-1}| < tolerance -- a PLATEAU WIDTH
    !  Single precision uses window mode, so `error` never has to reach `tolerance` at
    !  all; at 1024^2 it plateaus around 1e-5 while the window averages stop moving at
    !  1e-8. The bottom of the ladder was therefore in error territory the run never
    !  visits. Small grids got all their rungs by luck -- their error happens to fall
    !  that far anyway -- not by design.
    !
    !  v2 removes the endpoint entirely. A snapshot is taken every time the error has
    !  fallen by a factor of `snapratio` since the last one, into a RING BUFFER of nsnap
    !  slots, and the buffer is written out when the run ends. So:
    !
    !    * the retained snapshots are always the nsnap most converged ones, which is the
    !      deployment-relevant end -- see docs/HANDOFF.md, "Convergence snapshots";
    !    * every run gets exactly nsnap, provided it falls by snapratio^nsnap overall;
    !    * spacing is identical across runs and grids, so snapshot k always sits at
    !      snapratio^k times that run's final error. Under v1 each grid had its own
    !      ladder and the samples were not comparable across runs.
    !
    !  snapratio = 1.4 is measured, not guessed. Across dataset_snap4ws the span each run
    !  actually traverses (first check -> final error) is 1.54 decades in the worst case
    !  (1024^2, Re = 0.75) and 3.97 median. Guaranteeing 8 snapshots there needs
    !  log10(ratio) <= 1.54/8 = 0.19, i.e. ratio <= 1.56; 1.4 gives 10 available where 8
    !  are needed, a 25% margin, with the retained 8 spanning 1.17 decades.
    !
    !  Still requires -tol > 0 (checkerr): with no error computed there is nothing to
    !  space the snapshots along.
    integer :: nsnap = 0               ! -nsnap; 0 disables
    integer :: snapcount = 0           ! how many crossings have been taken
    integer :: snapslot = 0
    real(np) :: snapratio = 1.4_np     ! -snapratio; take one each time error falls by this
    real(np) :: nextsnap = 0.0_np      ! error level that triggers the next one
    logical :: snapready = .false.
    real(wp), allocatable :: snapbufpsi(:,:,:), snapbufzet(:,:,:)
    integer,  allocatable :: snapiter(:)
    real(np), allocatable :: snaperr(:)
    integer :: nkeep, kfirst, kslot
    character(len=32) :: snaptag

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
        location of bottom hole] [-mbase width of box] [-nbase height of box] [-nrun run number] [-tol tolerance] [-convmode point|window] [-windowsize N] [-nsnap N] [-snapratio R] [-outdir output directory]'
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
                case ("-windowsize")
                    if (i .lt. nargs) then
                        call get_command_argument(i+1, tmparg)
                        read(tmparg, *) windowsize
                        i = i + 1
                    end if
                case ("-nsnap")
                    if (i .lt. nargs) then
                        call get_command_argument(i+1, tmparg)
                        read(tmparg, *) nsnap
                        i = i + 1
                    end if
                case ("-snapratio")
                    if (i .lt. nargs) then
                        call get_command_argument(i+1, tmparg)
                        read(tmparg, *) snapratio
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

        !  Snapshots need an error to space themselves along; refuse rather than
        !  silently writing nothing, since a sweep that quietly produced no snapshots
        !  would look like a successful run.
        if (nsnap .gt. 0 .and. .not. checkerr) then
            write(*,*) 'ERROR: -nsnap requires -tol > 0 (snapshots are spaced by ', &
                    'convergence error, so there must be an error to threshold on)'
            call mpi_abort(comm, 1, ierr)
        end if

        !  A ratio of 1 or less never triggers, so every run would silently produce
        !  nothing but the converged field -- the same class of quiet failure the
        !  guard above exists to prevent.
        if (nsnap .gt. 0 .and. snapratio .le. 1.0_np) then
            write(*,*) 'ERROR: -snapratio must be > 1 (got ', snapratio, &
                    '); it is the factor the error must FALL BY between snapshots'
            call mpi_abort(comm, 1, ierr)
        end if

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

        if (windowconv .and. windowsize .lt. 2) then
            write(*,*) 'ERROR: -windowsize must be >= 2 (got ', windowsize, ')'
            call mpi_abort(comm, 1, ierr)
        end if

        if (.not. checkerr) then
            write(*,fmt='('' Scale factor = '',i3,'', iterations = '', i6, '', r_width = '', i3, '', b_width = '', i3, '', r_loc = '', i3, '', b_loc = '', i3)') &
                    scalefactor, numiter, wrbase, wbbase, hbase, bbase
        else
            write(*,fmt='('' Scale factor = '',i3,'', iterations = '', i6, '', r_width = '', i3, '', b_width = '', i3, '', r_loc = '', i3, '', b_loc = '', i3, &
    '', tolerance = '', g11.4, '', convmode = '', a)') &
                    scalefactor, numiter, wrbase, wbbase, hbase, bbase, tolerance, trim(convmode)
            if (windowconv) then
                write(*,fmt='('' windowsize = '', i9)') windowsize
            end if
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
    call mpi_bcast(windowsize,  1, MPI_INTEGER, 0, comm, ierr)
    ! Every rank must agree on nsnap: writerawfieldfiles is collective (rank 0 gathers
    ! each slab in turn), so a rank that thought snapshots were off would never post its
    ! send and the whole job would hang.
    call mpi_bcast(nsnap,  1, MPI_INTEGER, 0, comm, ierr)
    ! And on snapratio, for the same reason one step removed: it decides which
    ! iterations get buffered, so ranks disagreeing on it would keep different numbers
    ! of snapshots and enter the flush loop a different number of times. `error` is
    ! allreduced, so with a shared ratio every rank triggers on the same iteration.
    call mpi_bcast(snapratio, 1, MPI_NP, 0, comm, ierr)

    ! Allocated after the broadcast so every rank sizes its buffer identically.
    ! Only window mode reads it, but allocating unconditionally keeps the array
    ! defined on every path (a zero-size allocation in point mode is fine).
    if (windowconv) then
        allocate(errwin(windowsize))
    else
        allocate(errwin(0))
    end if
    errwin = 0.0_np

    !  Calculate b, h & w and m & n

    b = bbase*scalefactor
    h = hbase*scalefactor
    wr = wrbase*scalefactor
    wb = wbbase*scalefactor
    m = mbase*scalefactor
    n = nbase*scalefactor

    re = real(re_in / dble(scalefactor), wp)

    !  Consistency check: a hole must be at least one cell wide.
    !
    !  A zero-width hole is NOT "no hole", and the difference is silent. boundarypsi
    !  splits the wall into two level sets, psi=0 and psi=flux, joined by one ramp per
    !  hole; delta-psi across a ramp is the flux through it. At wb=0 the ramp loop runs
    !  zero times but the constant-flux loop still starts at i=b instead of i=b+wb, so
    !  the 0 -> flux transition survives, compressed into a SINGLE CELL. Measured at
    !  32^2: '-wbbase 0 -bbase 10' is bit-identical to '-wbbase 1 -bbase 9' -- a
    !  one-cell hole carrying the full flux, i.e. the fastest jet the grid can hold,
    !  shifted one cell left. The run converges and records b_width=0, so nothing
    !  downstream can tell.
    !
    !  There is no value that WOULD work, because this boundary condition cannot express
    !  one hole. The flux entering through the right hole has to leave somewhere; with a
    !  single hole there is no steady incompressible solution, and the discretisation
    !  answers by putting the whole jump in one cell rather than by failing. wr=0 is the
    !  other face of it: flux = v_infill*wr = 0 zeroes the entire boundary condition, so
    !  psi == 0 everywhere, bnorm = 0, and error = error/bnorm is NaN for the whole run.
    !
    !  To remove a hole you need a second outlet elsewhere (a top- or left-wall hole,
    !  which is new boundary code). To make a DIFFERENT geometry, move the holes with
    !  -bbase/-hbase and resize them with widths >= 1.
    !
    !  Checked after the broadcast so every rank has the values and stops together.

    if (wrbase < 1 .or. wbbase < 1) then

        if (rank == 0) then
            write(*,*) 'ERROR: -wrbase and -wbbase must both be >= 1 (got ', &
                    wrbase, ' and ', wbbase, ')'
            write(*,*) '       A width of 0 does not remove a hole -- it becomes a'
            write(*,*) '       one-cell hole carrying the full flux. Move the holes'
            write(*,*) '       with -bbase/-hbase instead.'
        end if

        call mpi_finalize(ierr)
        stop

    end if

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

        !  Convergence snapshots.  Placed here, after the copy-back and the halo swap,
        !  so psi and zet are the current fields with consistent halos -- the same state
        !  the converged write at the end of the run sees.
        !
        !  All ranks hold the same `error` (it is allreduced above), so they all decide
        !  to snapshot on the same iteration and enter the collective write together.

        if (nsnap .gt. 0 .and. checkerr) then

            !  Allocate the ring on the first checked iteration and arm the first
            !  trigger one `snapratio` step below the error observed there.  Buffers
            !  rather than files: which snapshots are worth keeping is not knowable
            !  until the run ends, so the write is deferred.  Cost is nsnap slabs per
            !  rank -- 8 x 1026 x 4 doubles x 2 fields = 0.5 MB per rank at 1024^2 on
            !  512 ranks -- against writing and then deleting most of them.

            if (.not. snapready) then
                allocate(snapbufpsi(0:m+1, 0:ln+1, nsnap))
                if (.not. irrotational) allocate(snapbufzet(0:m+1, 0:ln+1, nsnap))
                allocate(snapiter(nsnap), snaperr(nsnap))
                nextsnap  = error / snapratio
                snapready = .true.
                if (rank == 0) then
                    write(*,*) 'SNAPSHOTS: keeping the last ', nsnap, &
                            ', one per fall of ', snapratio, 'x, from error ', error
                end if
            end if

            !  One slot per fall of snapratio.  A single iteration can fall by more
            !  than that early on, so advance the trigger from the CURRENT error
            !  rather than dividing the old trigger -- otherwise a fast early drop
            !  would bank several slots at effectively the same state and waste the
            !  ring on iterations 1-3.
            !
            !  NOTE `error` comes from an allreduce, so its last couple of digits
            !  depend on the rank count through summation order.  Verified at 32^2 on
            !  2 vs 4 ranks: the trigger iterations and the snapshot fields are
            !  BIT-IDENTICAL (max |diff| = 0), and only the recorded error differs,
            !  in the 8th significant figure.  A trigger sitting within ~1e-13
            !  relative of the threshold could in principle fire one iteration apart
            !  on different rank counts; that is the same non-determinism the
            !  convergence test itself already has, and one Jacobi iteration apart is
            !  not a materially different sample.

            if (error .lt. nextsnap .and. error .gt. 0.0_np) then

                snapslot = mod(snapcount, nsnap) + 1
                snapbufpsi(:, :, snapslot) = psi
                if (.not. irrotational) snapbufzet(:, :, snapslot) = zet
                snapiter(snapslot) = iter
                snaperr(snapslot)  = error

                snapcount = snapcount + 1
                nextsnap  = error / snapratio

            end if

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
    call writerawfieldfiles(psi, m, ln, nrun, outdir, comm, 'psi', '')

    !  Dump the converged vorticity alongside psi.  This is what makes the PDE residual
    !  r_sp = lap(psi_sp) - zet_sp computable for Re >= 0: the Poisson identity for the
    !  correction, lap(c) = (zet_dp - zet_sp) - r_sp, carries a vorticity difference that
    !  the dataset previously could not form because it stored psi and never zet.  On the
    !  irrotational runs zet is identically zero, so nothing is written and nothing is
    !  lost -- the identity is already closed there.

    if (.not. irrotational) then
        call writerawfieldfiles(zet, m, ln, nrun, outdir, comm, 'zet', '')
    end if

    !  Flush the convergence-snapshot ring.
    !
    !  Deferred to here on purpose: the buffer holds the nsnap MOST CONVERGED states,
    !  and which those are is not known until the run stops.  Numbering is chronological
    !  (s01 = oldest retained, s<nsnap> = closest to converged) so the index reads the
    !  same way it did under the v1 ladder and nothing downstream changes.
    !
    !  If the run fell by less than snapratio^nsnap overall it produced fewer than nsnap
    !  crossings; write what there is and say so, rather than emitting empty slots.
    !  scripts/dataset.py qc reports short ladders.

    if (nsnap .gt. 0 .and. snapready) then

        nkeep = min(snapcount, nsnap)

        !  The ring is only wrapped once snapcount exceeds nsnap.  Walk it oldest-first
        !  from the slot after the newest, or from slot 1 if it never wrapped.
        if (snapcount .gt. nsnap) then
            kfirst = mod(snapcount, nsnap)
        else
            kfirst = 0
        end if

        do i = 1, nkeep

            kslot = mod(kfirst + i - 1, nsnap) + 1
            write(snaptag, '(a,i2.2)') '_s', i

            call writerawfieldfiles(snapbufpsi(:, :, kslot), m, ln, nrun, outdir, &
                    comm, 'psi', trim(snaptag))

            if (.not. irrotational) then
                call writerawfieldfiles(snapbufzet(:, :, kslot), m, ln, nrun, outdir, &
                        comm, 'zet', trim(snaptag))
            end if

            !  Record which iteration and which error each snapshot was taken at.
            !  Without this the snapshots are unusable: the ML side has to know how
            !  converged each input was, and it cannot recover that from the field.

            if (rank == 0) then
                call writesnapindex(nrun, i, snapiter(kslot), snaperr(kslot), outdir)
            end if

        end do

        if (rank == 0) then
            write(*,*) 'SNAPSHOTS: wrote ', nkeep, ' of ', nsnap, ' (', snapcount, &
                    ' crossings seen), errors ', snaperr(mod(kfirst, nsnap) + 1), &
                    ' down to ', snaperr(mod(kfirst + nkeep - 1, nsnap) + 1)
            if (nkeep .lt. nsnap) then
                write(*,*) 'SNAPSHOTS: WARNING only ', nkeep, ' of ', nsnap, &
                        ' -- the run did not fall by snapratio^nsnap overall.', &
                        ' Lower -snapratio or -nsnap for this configuration.'
            end if
        end if

    end if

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
