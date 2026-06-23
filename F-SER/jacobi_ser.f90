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

    real(wp) function deltasq(new, old, m, n)

        integer :: m, n
        real(wp), dimension(0:m+1, 0:n+1) :: new, old

        integer :: ierr

        deltasq =   sum((new(1:m,1:n)-old(1:m,1:n))**2)

    end function deltasq

end module jacobi
