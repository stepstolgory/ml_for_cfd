program cfd

    use boundary
    use jacobi
    use cfdio
    use precision

    implicit none

    ! Output frequency

    integer, parameter :: printfreq = 1000

    ! Variables associated with convergence.  Norms accumulate in np ("norm
    ! precision", == wp for single/double, double for half -- see precision).

    real(np) :: error, bnorm

    ! Set tolerance for convergence; zero or negative means do not check
    ! (double precision: a half-precision tolerance like 1e-8 would
    ! underflow to zero and silently disable the check)

    double precision :: tolerance = 0.0d0

    ! Main arrays

    real(wp), allocatable ::  psi(:,:), zet(:,:)
    real(wp), allocatable ::  psitmp(:,:), zettmp(:,:)

    ! Command-line arguments

    integer :: scalefactor,  numiter, nrun = 1

    ! The Reynolds number is parsed and kept in double so the metadata records
    ! the exact requested value whatever wp is; the solver works with the
    ! wp copy re (scaled by the grid factor below).
    double precision :: re_in = -1.0d0  ! re = 3.7 seems to be stability limit with Jacobi

    ! Inflow speed through the right hole, in psi units per grid cell. This sets
    ! the entire psi boundary condition (see boundarypsi) and so is an input,
    ! not a measurement; 2.0 reproduces the boundary condition used previously.
    double precision :: v_infill = 2.0d0
    real(wp) :: re


    ! Command-line parsing variables

    integer :: nargs, i

    integer, parameter :: maxline = 32
    character(len=maxline) :: tmparg

    !  Output directory (empty means current directory)

    character(len=256) :: outdir = ''

    !  Basic sizes of simulation

    integer  :: bbase = 10 ! distance of bottom home from left boundary
    integer  :: hbase = 15 ! distance of right hole from bottom boundary

    integer  :: wrbase = 5 ! width of hole on right side
    integer  :: wbbase = 5 ! width of hole on bottom

    integer  :: mbase = 32
    integer  :: nbase = 32

    logical :: irrotational = .true., checkerr = .false., converged = .false.

    !  Some auxiliary parameters and variables

    integer :: m, n, b, h, wr, wb
    integer :: iter

    double precision :: tstart, tstop, ttot, titer, modvsq, hue

    !  Are we stopping based on tolerance?


    !  Parallel initialisation

    !  Read in parameters
    if (command_argument_count() .lt. 2) then
        write(*,*) 'Usage: cfd <scale> <numiter> [-r reylonds] [-v infill speed] [-wrbase width of right hole] [-wbbase width of bottom hole] [-hbase location of right hole] [-bbase &
        location of bottom hole] [-mbase width of box] [-nbase height of box] [-nrun run number] [-tol tolerance] [-outdir output directory]'
        stop
    end if

    call get_command_argument(1, tmparg)
    read(tmparg, *) scalefactor
    call get_command_argument(2, tmparg)
    read(tmparg, *) numiter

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
            case ("-outdir")
                if (i .lt. nargs) then
                    call get_command_argument(i+1, outdir)
                    i = i + 1
                end if
        end select

        i = i + 1

    end do

    if (tolerance .gt. 0.0) checkerr = .true.

    if (.not. checkerr) then
        write(*,fmt='('' Scale factor = '',i3,'', iterations = '', i6, '', r_width = '', i3, '', b_width = '', i3, '', r_loc = '', i3, '', b_loc = '', i3)') &
                scalefactor, numiter, wrbase, wbbase, hbase, bbase
    else
        write(*,fmt='('' Scale factor = '',i3,'', iterations = '', i6, '', r_width = '', i3, '', b_width = '', i3, '', r_loc = '', i3, '', b_loc = '', i3, &
    '', tolerance = '', g11.4)') &
                scalefactor, numiter, wrbase, wbbase, hbase, bbase, tolerance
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

    !  Calculate b, h, wr & wb and m & n

    b = bbase*scalefactor
    h = hbase*scalefactor
    wr = wrbase*scalefactor
    wb = wbbase*scalefactor
    m = mbase*scalefactor
    n = nbase*scalefactor

    re = real(re_in / dble(scalefactor), wp)

    !  Calculate local size
    write(*,fmt='('' Running CFD on '', i4, '' x '', i4, &
            &'' grid in serial and '', i2, '' bit precision.'')') m, n, wp*8

    !  Allocate arrays, including halos on psi and tmp

    allocate(psi(0:m+1, 0:n+1))
    allocate(zet(0:m+1, 0:n+1))

    allocate(psitmp(0:m+1, 0:n+1))

    if (.not. irrotational) then

        allocate(zettmp(0:m+1, 0:n+1))

    end if

    !  Zero the psi array

    psi(:,:) = 0.0
    zet(:,:) = 0.0

    !  Set the psi boundary condtions which are constant

    call boundarypsi(psi, m, n, b, h, wr, wb, v_infill)

    !  Compute normalisation factor for error (accumulated in np: a half
    !  precision sum of squares would overflow at 65504)

    bnorm = sum(real(psi(:,:), np)**2)

    !  Do a boundary swap of psi

    if (.not. irrotational) then

        !    Update the zeta boundary condtions which depend on psi

        call boundaryzet(zet, psi, m, n)

        !    Update the normalisation

        bnorm = bnorm + sum(real(zet(:,:), np)**2)

    end if

    bnorm = sqrt(bnorm)

    !  Begin iterative Jacobi loop

    write(*,*)
    write(*,*) 'Starting main loop ...'
    write(*,*)

    tstart = gettime()

    do iter = 1, numiter

        !  Compute the new psi based on the old one

        if (irrotational) then

            !  Call function with no vorticity

            call jacobistep(psitmp, psi, m, n)

        else

            !  Call function containing vorticity

            call jacobistepvort(zettmp, psitmp, zet, psi, m, n, re)

        end if

        !  Compute current error value if required

        if (checkerr .or. iter == numiter) then

            error = deltasq(psitmp, psi, m, n)

            if (.not. irrotational) then

                error = error + deltasq(zettmp, zet, m, n)

            end if

            error = sqrt(error)

            error = error / bnorm

        end if

        !  Quit early if we have reached required tolerance

        if (checkerr) then
            if (error .lt. tolerance) then
                converged = .true.
                write(*,*) 'CONVERGED iteration ', iter, ': terminating'
                exit
            end if
        end if

        !  Copy back

        psi(1:m, 1:n) = psitmp(1:m, 1:n)

        if (.not. irrotational) then

            zet(1:m, 1:n) = zettmp(1:m, 1:n)

        end if

        if (.not. irrotational) then

            !    Update the zeta boundary condtions which depend on psi

            call boundaryzet(zet, psi, m, n)

        end if

        !  End iterative Jacobi loop

        if (mod(iter,printfreq) == 0) then

            if (.not. checkerr) then
                write(*,*) 'completed iteration ', iter
            else
                write(*,*) 'completed iteration ', iter, ', error = ', error
            end if

        end if

    end do

    if (iter .gt. numiter) iter = numiter

    tstop = gettime()

    ttot  = tstop-tstart
    titer = ttot/dble(iter)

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

    !  Output results

    call writedatafiles(psi, m, n, wrbase, hbase, wbbase, bbase, re_in, v_infill, iter, ttot, scalefactor, nrun, tolerance, error, converged, outdir)

    ! Output raw field
    call writerawfieldfile(psi, m, n, nrun, outdir)

    !  Output gnuplot file

    call writeplotfile(m, n, wrbase, wbbase, bbase, hbase, re, scalefactor, nrun, outdir)

    ! Finish

    write(*,*) ' ... finished'
    write(*,*)
    write(*,*) 'CFD completed'
    write(*,*)

end program cfd
