module jacobi

    use precision

    implicit none

contains

    subroutine jacobistep(psinew, psi, m, n)

        integer :: m, n
        real(wp), dimension(0:m+1, 0:n+1) :: psinew, psi
        ! These don't create new variables, but instead just tell the program their types

        psinew(1:m, 1:n) = 0.25_wp*(psi(2:m+1, 1:n) + psi(0:m-1, 1:n) + &
                psi(1:m, 2:n+1) + psi(1:m, 0:n-1)     )

    end subroutine jacobistep

    subroutine jacobistepvort(zetnew, psinew, zet, psi, m, n, re)

        integer :: m, n
        real(wp) :: re
        real(wp), dimension(0:m+1, 0:n+1) :: zetnew, zet, psinew, psi

        psinew(1:m, 1:n) = 0.25_wp*(psi(2:m+1, 1:n) + psi(0:m-1, 1:n) + &
                psi(1:m, 2:n+1) + psi(1:m, 0:n-1) - &
                zet(1:m,   1:n))

        zetnew(1:m, 1:n) = 0.25_wp*(zet(2:m+1, 1:n) + zet(0:m-1, 1:n) +     &
                zet(1:m, 2:n+1) + zet(1:m, 0:n-1)   ) - &
                re/16.0_wp*((psi(1:m, 2:n+1) - psi(1:m, 0:n-1)) *    &
                (zet(2:m+1, 1:n) - zet(0:m-1, 1:n)) -    &
                (psi(2:m+1, 1:n) - psi(0:m-1, 1:n)) *    &
                (zet(1:m, 2:n+1) - zet(1:m, 0:n-1))  )

    end subroutine jacobistepvort

    ! The difference is taken in wp (that is the precision experiment) but the
    ! sum of squares accumulates in np: for half precision a wp accumulator
    ! would overflow at 65504 and lose the small terms entirely.  For single
    ! and double np == wp, so their behaviour is unchanged.
    real(np) function deltasq(new, old, m, n)

        integer :: m, n
        real(wp), dimension(0:m+1, 0:n+1) :: new, old

        deltasq = sum(real(new(1:m,1:n)-old(1:m,1:n), np)**2)

    end function deltasq

end module jacobi
