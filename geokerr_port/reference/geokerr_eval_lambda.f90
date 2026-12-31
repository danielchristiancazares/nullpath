module geokerr_ref_api
  use, intrinsic :: iso_c_binding
  use, intrinsic :: iso_fortran_env, only: real128
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none

  ! Preserve the original double precision sampler as a separate target.
  ! The precision build also resolves the large gap in affine time
  ! between adjacent samples at the radial turn.
#ifdef GEOKERR_NATIVE
  integer, parameter :: solver_real = c_double, min_knots = 4096, stencil = 8
#else
  integer, parameter :: solver_real = real128, min_knots = 8192, stencil = 16
#endif

  interface
    subroutine GEOKERR(U0,UF,UOUT,MU0,MUF,A,L,Q2,ALPHA,BETA,TPM,TPR,SU,SM,NUP,OFFSET,PHIT,USEGEOR,MUFILL,NCASE,KEXT,NPTS,&
                       UFI,MUFI,DTI,DPHI,TPMIv,TPRIv,LAMBDAI)
      import :: solver_real
      logical PHIT, USEGEOR, MUFILL
      integer NUP,NCASE,KEXT,NPTS,TPM,TPR
      real(solver_real) U0,UF,UOUT,MU0,MUF,A,L,Q2,ALPHA,BETA,SU,SM,OFFSET
      real(solver_real) UFI(*), MUFI(*), DTI(*), DPHI(*), LAMBDAI(*)
      integer TPMIv(*), TPRIv(*)
    end subroutine GEOKERR
  end interface
contains

  integer(c_int) function geokerr_precision() bind(C,name="geokerr_precision")
    geokerr_precision = storage_size(0.0_solver_real)
  end function geokerr_precision

  subroutine geokerr_eval_lambda(u0, mu0, uf, a, Lz, Q2, t0, &
                                 lam0, dlam, S,                &
                                 u, mu, t, phi, affine,        &
                                 tpmi, tpri, info) bind(C,name="geokerr_eval_lambda")
    ! inputs (by value for C ABI)
    real(c_double), value :: u0, mu0, uf, a, Lz, Q2, t0
    real(c_double), value :: lam0, dlam
    integer(c_int),  value :: S
    ! outputs (C passes pointers) — assumed-size for C interoperability
    real(c_double)          :: u(*), mu(*), t(*), phi(*), affine(*)
    integer(c_int)          :: tpmi, tpri
    integer(c_int)          :: info  ! 0 ok; >0 code+reason
    integer :: i, j, NUP, NCASE, KEXT, NPTS
    integer :: TPM, TPR
    real(solver_real) :: UOUT, MUF, SU, SM, OFFSET
    real(solver_real) :: ALPHA, BETA
    logical :: PHIT, USEGEOR, MUFILL

    real(solver_real), allocatable :: UFI(:), MUFI(:), DTI(:), DPHI(:), LAMI(:)
    integer, allocatable :: TPMI_arr(:), TPRI_arr(:)
    real(solver_real) :: lamk, weight, values(4,stencil)
    integer :: first, k, degree, left, right

    tpmi = -1
    tpri = -1
    if (S <= 0 .or. lam0 < 0 .or. (S > 1 .and. dlam <= 0) .or. &
        .not. all(ieee_is_finite([u0, mu0, uf, a, Lz, Q2, t0, lam0, dlam])) .or. &
        u0 <= 0 .or. uf < 0 .or. abs(mu0) > 1 .or. abs(a) >= 1) then
      info = 1_c_int
      return
    end if

    if (u0 >= 1 / (1 + sqrt(1 - a*a)) .or. uf > 1 / (1 + sqrt(1 - a*a))) then
      info = 1_c_int
      return
    end if

    ! A small requested grid still needs enough independent GeoKerr
    ! samples to represent curvature, including the radial turn.
    NUP = max(min_knots, S)
    UOUT = u0
    MUF = mu0
    ALPHA = 0.0_c_double
    BETA  = 0.0_c_double
    TPM = 0
    TPR = 1
    SU = merge(1.0_c_double, -1.0_c_double, (uf - u0) >= 0.0_c_double)
    SM = merge(1.0_c_double, -1.0_c_double, mu0 <= 0.0_c_double)
    OFFSET = 0.5_c_double
    PHIT = .true.
    USEGEOR = .false.
    MUFILL = .false.
    NCASE = 0
    KEXT = 0
    NPTS = 0

    allocate(UFI(0:NUP), MUFI(0:NUP), DTI(0:NUP), DPHI(0:NUP), LAMI(0:NUP))
    allocate(TPMI_arr(NUP), TPRI_arr(NUP))

    call GEOKERR(real(u0,solver_real), real(uf,solver_real), UOUT, real(mu0,solver_real), MUF, &
         real(a,solver_real), real(Lz,solver_real), real(Q2,solver_real), ALPHA, BETA, TPM, TPR, SU, SM, NUP, OFFSET, &
         PHIT, USEGEOR, MUFILL, NCASE, KEXT, NPTS, UFI(1:), MUFI(1:), DTI(1:), DPHI(1:), TPMI_arr, TPRI_arr, LAMI(1:))

    if (NUP < stencil - 1) then
      info = 3_c_int
      return
    end if

    ! GeoKerr returns affine times measured from the actual initial point.
    ! Its first sample is a midpoint in inverse radius, not the origin.
    LAMI(0) = 0
    UFI(0) = u0
    MUFI(0) = mu0
    DTI(0) = 0
    DPHI(0) = 0

    ! Interpolate at the original affine times, including on a delayed grid.
    ! Form each requested affine time in the same precision as the caller.
    j = 0
    do i = 1, S
      affine(i) = lam0 + dlam * real(i-1, kind=c_double)
      lamk = affine(i)
      if (.not. ieee_is_finite(lamk) .or. .not. (lamk <= LAMI(NUP))) then
        info = 2_c_int
        return
      end if
      do while (j < NUP)
        if (LAMI(j+1) >= lamk) exit
        j = j + 1
      end do
      first = max(0, min(j - stencil/2 + 1, NUP - stencil + 1))
      do k = 1, stencil
        left = first + k - 1
        values(:,k) = [UFI(left), MUFI(left), DTI(left), DPHI(left)]
      end do
      do degree = 1, stencil - 1
        do k = 1, stencil - degree
          left = first + k - 1
          right = left + degree
          if (.not. (LAMI(right) > LAMI(left))) then
            info = 3_c_int
            return
          end if
          weight = (lamk - LAMI(left)) / (LAMI(right) - LAMI(left))
          values(:,k) = values(:,k) + weight * (values(:,k+1) - values(:,k))
        end do
      end do
      u(i) = values(1,1)
      mu(i) = values(2,1)
      t(i) = t0 + values(3,1)
      phi(i) = values(4,1)
      if (.not. all(ieee_is_finite([u(i), mu(i), t(i), phi(i)]))) then
        info = 3_c_int
        return
      end if
    end do

    ! Map the first turn of each kind to the next requested time (zero based).
    do j = 1, NUP
      if (LAMI(j) > affine(S)) exit
      if (tpmi < 0 .and. TPMI_arr(j) > 0) tpmi = count(affine(1:S) < LAMI(j))
      if (tpri < 0 .and. TPRI_arr(j) > 0) tpri = count(affine(1:S) < LAMI(j))
      if (tpmi >= 0 .and. tpri >= 0) exit
    end do
    info = 0_c_int
  end subroutine geokerr_eval_lambda

  subroutine geokerr_estimate_periods(u0, mu0, a, Lz, Q2, Tr, Ttheta, info) bind(C,name="geokerr_estimate_periods")
    real(c_double), value :: u0, mu0, a, Lz, Q2
    real(c_double) :: Tr, Ttheta
    integer(c_int) :: info

    integer :: NUP, NCASE, KEXT, NPTS
    integer :: TPM, TPR
    real(solver_real) :: UOUT, MUF, SU, SM, OFFSET
    real(solver_real) :: ALPHA, BETA
    logical :: PHIT, USEGEOR, MUFILL
    real(solver_real), allocatable :: UFI(:), MUFI(:), DTI(:), DPHI(:), LAMI(:)
    integer, allocatable :: TPMI_arr(:), TPRI_arr(:)
    integer :: j
    integer :: prev_mu, prev_r
    integer :: idx_mu1, idx_mu2, idx_r1, idx_r2

    ! Choose a reasonably fine sampling to reliably hit both turning points
    NUP   = 4096
    UOUT  = u0
    MUF   = mu0
    ALPHA = 0.0_c_double
    BETA  = 0.0_c_double
    TPM   = 0
    TPR   = 1
    SU    = 1.0_c_double
    SM    = merge(1.0_c_double, -1.0_c_double, mu0 <= 0.0_c_double)
    OFFSET= 0.5_c_double
    PHIT  = .true.
    USEGEOR = .false.
    MUFILL  = .false.
    NCASE = 0
    KEXT  = 0
    NPTS  = 0

    allocate(UFI(NUP), MUFI(NUP), DTI(NUP), DPHI(NUP), LAMI(NUP))
    allocate(TPMI_arr(NUP), TPRI_arr(NUP))

    call GEOKERR(real(u0,solver_real), real(u0,solver_real), UOUT, real(mu0,solver_real), MUF, &
         real(a,solver_real), real(Lz,solver_real), real(Q2,solver_real), ALPHA, BETA, TPM, TPR, SU, SM, NUP, OFFSET, &
                 PHIT, USEGEOR, MUFILL, NCASE, KEXT, NPTS, UFI, MUFI, DTI, DPHI, TPMI_arr, TPRI_arr, LAMI)

    idx_mu1 = -1; idx_mu2 = -1
    idx_r1  = -1; idx_r2  = -1
    prev_mu = 0
    prev_r  = 0
    do j = 1, NUP
      if (idx_mu1 < 0 .and. prev_mu < 1 .and. TPMI_arr(j) >= 1) then
        idx_mu1 = j
      end if
      if (idx_mu2 < 0 .and. prev_mu < 2 .and. TPMI_arr(j) >= 2) then
        idx_mu2 = j
      end if
      if (idx_r1 < 0 .and. prev_r < 1 .and. TPRI_arr(j) >= 1) then
        idx_r1 = j
      end if
      if (idx_r2 < 0 .and. prev_r < 2 .and. TPRI_arr(j) >= 2) then
        idx_r2 = j
      end if
      prev_mu = max(prev_mu, TPMI_arr(j))
      prev_r  = max(prev_r,  TPRI_arr(j))
      if (idx_mu2 >= 0 .and. idx_r2 >= 0) exit
    end do

    if (idx_r1 >= 0 .and. idx_r2 >= 0) then
      Tr = 2 * (LAMI(idx_r2) - LAMI(idx_r1))
    else
      Tr = -1.0_c_double
    end if

    if (idx_mu1 >= 0 .and. idx_mu2 >= 0) then
      Ttheta = 2 * (LAMI(idx_mu2) - LAMI(idx_mu1))
    else
      Ttheta = -1.0_c_double
    end if

    deallocate(UFI, MUFI, DTI, DPHI, LAMI, TPMI_arr, TPRI_arr)
    info = 0_c_int
  end subroutine geokerr_estimate_periods

  real(c_double) function geokerr_phi_omega(u0, mu0, a, Lz, Q2) bind(C,name="geokerr_phi_omega")
    real(c_double), value :: u0, mu0, a, Lz, Q2
    real(c_double) :: r, delta, sigma, orbital
    r = 1.0_c_double / u0
    delta = r*r - 2*r + a*a
    sigma = r*r + a*a*mu0*mu0
    orbital = 0
    if (Lz /= 0) orbital = Lz / (1 - mu0*mu0)
    ! The adaptive grid uses affine time, so divide dphi/dtau by Sigma.
    geokerr_phi_omega = (orbital + a*(2*r - a*Lz)/delta) / sigma
  end function geokerr_phi_omega

end module geokerr_ref_api
