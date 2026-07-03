module precision

    use mpi

    implicit none

!  Working precision (wp) of the solver arrays and arithmetic, selected at
!  build time:  make            -> double (default)
!               make PREC=single -> single
!               make PREC=half   -> IEEE-754 binary16 (16-bit)
!
!  Each precision also defines:
!    MPI_WP   / WP_COUNT : datatype and per-element count used to transfer
!                          wp data in MPI calls (count = n*WP_COUNT).
!    np / MPI_NP         : "norm precision" used to accumulate sums of
!                          squares for the convergence norms.
#if defined(HALF)

!  ------------------------------------------------------------------------
!  HALF PRECISION IS CURRENTLY DROPPED (PREC=half does not build).
!
!  Native IEEE binary16 is NOT available in Fortran on ARCHER2's CCE 16.0.1:
!  the compiler's real kinds are 4 (single), 8 (double) and 16 (== 16 BYTES,
!  i.e. 128-bit quad) -- there is no 16-bit real type, and
!  selected_real_kind(3, 4) returns 4 (single).  HPE's "FP16" support is for
!  C/C++ _Float16 only, not Fortran.
!
!  The intended future path is SOFTWARE-EMULATED binary16: keep the fields in
!  single precision but round every value to the nearest binary16 after each
!  update.  That reproduces the numerically meaningful part of half precision
!  (~3 significant digits, overflow at 65504, and the resulting convergence /
!  accuracy behaviour) -- which is what the ML precision-correction dataset
!  needs.  It is not faster than single, but native half would not be faster
!  than single on this CPU either.
!
!  To ENABLE the emulation later, delete the #error below and then:
!    1. keep the wp / np definitions that follow -- single storage with
!       double-precision norms are already the right settings for emulation;
!    2. add an elemental  to_half(x)  function in this module that rounds a
!       single to the nearest binary16 value (float32 -> binary16 -> float32);
!    3. apply to_half() to psinew / zetnew after each jacobi step and to the
!       boundary + initial data (jacobi_mpi.f90, boundary_mpi.f90, cfd_mpi.f90);
!    4. report precision = 16 in the metadata row (cfdio_mpi.f90); wp*8 would
!       otherwise write 32 (single storage).
!  All the surrounding infrastructure -- Makefile PREC=half, submit_archer2.slurm,
!  dataset.py --precision half, plot_precision.py -- already handles precision 16.
!  ------------------------------------------------------------------------
#error "PREC=half is dropped: native binary16 is unsupported on CCE and software emulation is not yet implemented (see precision_mpi.F90 for the plan)"

    !  Emulation settings (single storage, double-precision norms), ready for
    !  when the #error above is removed.
    integer, parameter :: wp        = kind(1.0)
    integer, parameter :: MPI_WP    = MPI_REAL
    integer, parameter :: WP_COUNT  = 1

    integer, parameter :: np        = kind(1.0d0)
    integer, parameter :: MPI_NP    = MPI_DOUBLE_PRECISION

#elif defined(SINGLE)

    integer, parameter :: wp        = kind(1.0)
    integer, parameter :: MPI_WP    = MPI_REAL
    integer, parameter :: WP_COUNT  = 1

    integer, parameter :: np        = wp
    integer, parameter :: MPI_NP    = MPI_REAL

#else

    integer, parameter :: wp        = kind(1.0d0)
    integer, parameter :: MPI_WP    = MPI_DOUBLE_PRECISION
    integer, parameter :: WP_COUNT  = 1

    integer, parameter :: np        = wp
    integer, parameter :: MPI_NP    = MPI_DOUBLE_PRECISION

#endif

end module precision
