module precision

    use mpi

    implicit none

#ifdef SINGLE
    integer, parameter :: wp        = kind(1.0)
    integer, parameter :: MPI_WP    = MPI_REAL
#else
    integer, parameter :: wp        = kind(1.0d0)
    integer, parameter :: MPI_WP    = MPI_DOUBLE_PRECISION    
#endif

end module precision
