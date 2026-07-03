module precision

    implicit none

!  Working precision (wp) of the solver arrays and arithmetic, selected at
!  build time:  make            -> double (default)
!               make PREC=single -> single
!               make PREC=half   -> IEEE-754 binary16 (16-bit)
!
!  np is the "norm precision" used to accumulate the sums of squares for the
!  convergence norms (matches the MPI version's precision module).
#if defined(HALF)

!  ------------------------------------------------------------------------
!  HALF PRECISION IS CURRENTLY DROPPED (PREC=half does not build).
!
!  Native IEEE binary16 is NOT available in Fortran on ARCHER2's CCE 16.0.1
!  (real kinds are 4 = single, 8 = double, 16 = 128-bit quad; there is no
!  16-bit real, and selected_real_kind(3, 4) returns 4).  The intended future
!  path is SOFTWARE-EMULATED binary16: store the fields in single precision
!  but round every value to the nearest binary16 after each update, which
!  reproduces half's ~3-digit precision and 65504 overflow (the numerically
!  meaningful part).  See F-MPI/precision_mpi.F90 for the full plan; keep the
!  serial and MPI implementations in step (MPI is the master).
!
!  To ENABLE the emulation later, delete the #error below, keep the wp / np
!  definitions that follow, add an elemental to_half(x) rounding function, and
!  apply it to psinew / zetnew and the boundary + initial data.
!  ------------------------------------------------------------------------
#error "PREC=half is dropped: native binary16 is unsupported on CCE and software emulation is not yet implemented (see precision_ser.f90 for the plan)"

    !  Emulation settings (single storage, double-precision norms), ready for
    !  when the #error above is removed.
    integer, parameter :: wp        = kind(1.0)
    integer, parameter :: np        = kind(1.0d0)

#elif defined(SINGLE)

    integer, parameter :: wp        = kind(1.0)
    integer, parameter :: np        = wp

#else

    integer, parameter :: wp        = kind(1.0d0)
    integer, parameter :: np        = wp

#endif

end module precision
