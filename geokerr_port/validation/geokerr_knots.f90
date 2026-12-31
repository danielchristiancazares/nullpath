! Call the unmodified double precision routine at its own inverse radii.
! Keep this in a separate process so a legacy STOP cannot end the survey.
program geokerr_knots
  use, intrinsic :: iso_fortran_env, only: real64
  implicit none
  integer, parameter :: n = 4096
  integer :: i, nup, ncase, tpm, tpr, npts, kext, polar(n), radial(n)
  real(real64) :: u0, uf, uout, mu0, muf, a, l, q, alpha, beta, su, sm, offset
  real(real64) :: u(n), mu(n), t(n), phi(n), affine(n)
  logical :: selected(n)

  read(*,*) u0, uf, mu0, a, l, q
  uout = u0
  muf = mu0
  su = merge(1d0, -1d0, uf >= u0)
  sm = merge(1d0, -1d0, mu0 <= 0d0)
  alpha = 0
  beta = 0
  offset = 0.5d0
  tpm = 0
  tpr = 1
  nup = n
  ncase = 0
  kext = 0
  npts = 0
  call geokerr(u0, uf, uout, mu0, muf, a, l, q, alpha, beta, tpm, tpr, su, sm, nup, offset, &
               .true., .false., .false., ncase, kext, npts, u, mu, t, phi, polar, radial, affine)
  if (nup /= n) error stop 'unexpected grid size'

  ! Include both neighbors of every radial turn, even for asymmetric paths.
  selected = .false.
  selected([1, n/64, n/8, n/4, n/2, 3*n/4, 7*n/8, 63*n/64, n]) = .true.
  do i = 2, n
    if (radial(i) /= radial(i-1)) selected(i-1:i) = .true.
  end do
  do i = 1, n
    if (selected(i)) write(*,'(4(i0,1x),5(es26.17e3,1x))') i, ncase, radial(i), polar(i), &
      affine(i), u(i), mu(i), t(i), phi(i)
  end do
end program geokerr_knots
