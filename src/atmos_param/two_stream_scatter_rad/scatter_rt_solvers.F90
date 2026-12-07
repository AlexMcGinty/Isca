!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!! Column radiative transfer solvers for two_stream_scatter_rad that  !!
!! stay stable in optically thick layers (clouds).                    !!
!!                                                                    !!
!! Adapted from Exo-FMS_column_semigrey by Elspeth K.H. Lee           !!
!! (https://github.com/ELeeAstro/Exo-FMS_column_semigrey, Nov 2026,   !!
!! GNU GPL v3):                                                       !!
!!   sw_adding_col <- sw_adding_mod: delta-Eddington layers           !!
!!       (Meador & Weaver 1980, as RRTMG reftra) combined by adding.  !!
!!   lw_toon89_col <- lw_Toon89_mod: Toon et al. (1989) two-stream    !!
!!       with source-function-technique fluxes (4-node Hogan 2024     !!
!!       quadrature), Planck function linear in tau within a layer.   !!
!!   lw_dda_col    <- lw_DDA_mod: four-stream discrete-ordinate       !!
!!       adding (4DDA, Zhang et al. 2013, 2016), delta-M scaled HG.   !!
!! All three use only decaying exponentials within a layer, so any   !!
!! layer optical depth is allowed (no Delta tau < 1 restriction).     !!
!!                                                                    !!
!! Changes from the originals:                                        !!
!!  - default real kind (Isca builds with -r8 / -fdefault-real-8).    !!
!!  - layer optical depths in (unscaled, >= 0); levels run from the   !!
!!    model top (1) to the surface (nlay+1). Each solver applies its  !!
!!    own delta scaling (delta-Eddington, f = g^2; DDA: delta-M,      !!
!!    f = g^4), so pass unscaled tau, omega and the Mie/HG g.         !!
!!  - lower boundary: Lambertian surface with albedo alb in the SW;   !!
!!    black surface emitting pi*B(T_surf) in the LW. (The originals   !!
!!    use a gas-giant boundary.)                                      !!
!!  - no incident LW at the model top (Isca's p_half(1) = 0); the     !!
!!    original Toon89 adds an isothermal layer above the top.         !!
!!  - SW: F_toa is the incident flux on a horizontal surface          !!
!!    (insolation = S*mu0); direct and diffuse downward fluxes are    !!
!!    returned separately. The direct beam is the delta-scaled beam.  !!
!!  - LW: the caller supplies B (= sigma T^4 / pi) at the top and    !!
!!    bottom of each layer (b_top, b_bot), linear in tau in between;  !!
!!    B may jump across a level. (Originals: B at shared levels.)     !!
!!                                                                    !!
!! Port: Alex McGinty, Dec 2026.                                      !!
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

module scatter_rt_solvers_mod

implicit none
private

public :: sw_adding_col, lw_toon89_col, lw_dda_col

real, parameter :: pi    = 3.14159265358979323846
real, parameter :: twopi = 2.0*pi

! ---- sw_adding ----
real, parameter :: e_max   = 100.0    ! maximum exponent
real, parameter :: res_eps = 1.0e-6   ! distance from the lambda*mu0 = 1 resonance before mu0 is nudged

! ---- lw_toon89 ----
real, parameter :: ubari     = 0.5
real, parameter :: w_max_t89 = 1.0 - 1.0e-12  ! w = 1 makes the tridiagonal system singular
integer, parameter :: nmu_t89 = 4
! Gauss-Jacobi-5 quadrature, 4 nodes (Hogan 2024); F = 2 pi sum(wu_t89 * I)
real, dimension(nmu_t89), parameter :: u_t89 = &
     (/0.0454586727, 0.2322334416, 0.5740198775, 0.9030775973/)
real, dimension(nmu_t89), parameter :: wu_t89 = 0.5 * &
     (/0.0092068785, 0.1285704278, 0.4323381850, 0.4298845087/)

! ---- lw_dda ----
integer, parameter :: nmu_dda  = 2
integer, parameter :: nmom_dda = 2*nmu_dda
real, dimension(nmu_dda), parameter :: u_dda = (/0.2113248654051871, 0.7886751345948129/)  ! double Gauss
real, dimension(nmu_dda), parameter :: w_dda = (/0.5, 0.5/)
real, parameter :: w_max_dda = 1.0 - 1.0e-6
real, parameter :: dtau_min  = 1.0e-10

contains

! ==================================================================================
! SHORTWAVE: delta-Eddington adding
! ==================================================================================

subroutine sw_adding_col(nlay, dtau_in, w_in, g_in, mu_in, F_toa, alb, f_dir, f_dif, f_up)

integer, intent(in) :: nlay
real, dimension(nlay), intent(in) :: dtau_in, w_in, g_in
real, intent(in) :: mu_in, F_toa, alb
real, dimension(nlay+1), intent(out) :: f_dir, f_dif, f_up

integer :: k, nlev
real :: f, den, D, ww
real, dimension(nlay) :: dtau, w0, hg, T_dir, R_b, T_b, R_d, T_d
real, dimension(nlay+1) :: T_beam, Ru_d, Ru_b, Rd_d, D_a

nlev = nlay + 1
f_dir = 0.0
f_dif = 0.0
f_up  = 0.0
if (mu_in <= 0.0 .or. F_toa <= 0.0) return

! delta-Eddington scaling (f = g^2)
do k = 1, nlay
  ww = min(max(w_in(k), 0.0), 1.0)
  f = g_in(k)**2
  dtau(k) = (1.0 - ww*f) * max(dtau_in(k), 0.0)
  w0(k)   = ww * (1.0 - f) / (1.0 - ww*f)
  hg(k)   = g_in(k) / (1.0 + g_in(k))
end do

! direct beam: running product of the layer transmissions
T_beam(1) = 1.0
do k = 1, nlay
  T_dir(k) = exp(-min(dtau(k)/mu_in, e_max))
  T_beam(k+1) = T_beam(k) * T_dir(k)
end do

! no scattering anywhere and a black surface: direct beam only
if (all(w0 <= 1.0e-12) .and. alb <= 0.0) then
  f_dir = F_toa * T_beam
  return
end if

do k = 1, nlay
  call sw_layer_rt(dtau(k), w0(k), hg(k), mu_in, T_dir(k), R_b(k), T_b(k), R_d(k), T_d(k))
end do

! upward pass: reflection of everything below each level, beam (Ru_b) and diffuse (Ru_d)
! Lambertian surface: beam and diffuse light both reflected diffusely with albedo alb
Ru_b(nlev) = alb
Ru_d(nlev) = alb
do k = nlay, 1, -1
  den = 1.0 / (1.0 - R_d(k)*Ru_d(k+1))
  Ru_d(k) = R_d(k) + T_d(k)**2 * Ru_d(k+1) * den
  Ru_b(k) = R_b(k) + T_d(k) * (T_dir(k)*Ru_b(k+1) + T_b(k)*Ru_d(k+1)) * den
end do

! downward pass: reflection of everything above each level (Rd_d) and the diffuse
! downward flux from the layers above (D_a)
Rd_d(1) = 0.0
D_a(1)  = 0.0
do k = 1, nlay
  den = 1.0 / (1.0 - Rd_d(k)*R_d(k))
  D = (D_a(k) + Rd_d(k)*T_beam(k)*R_b(k)) * den
  D_a(k+1)  = T_beam(k)*T_b(k) + T_d(k)*D
  Rd_d(k+1) = R_d(k) + T_d(k)**2 * Rd_d(k) * den
end do

! combine the slabs above and below each level
do k = 1, nlev
  D = (D_a(k) + Rd_d(k)*T_beam(k)*Ru_b(k)) / (1.0 - Rd_d(k)*Ru_d(k))
  f_dir(k) = F_toa * T_beam(k)
  f_dif(k) = F_toa * D
  f_up(k)  = F_toa * (T_beam(k)*Ru_b(k) + D*Ru_d(k))
end do

end subroutine sw_adding_col

! ----------------------------------------------------------------------------------
! Delta-Eddington reflection and transmission of one layer (as RRTMG reftra).
! R_b, T_b: beam reflection and diffuse transmission; R_d, T_d: diffuse reflection
! and transmission. Only decaying exponentials, so thick layers are stable.
subroutine sw_layer_rt(dtau, w0, g0, mu0, T_dir, R_b, T_b, R_d, T_d)

real, intent(in)  :: dtau, w0, g0, mu0, T_dir
real, intent(out) :: R_b, T_b, R_d, T_d

real :: g1, g2, g3, g4, a1, a2, lam, mu, lm, kmu
real :: e1, e2, den, Tm, r1, r2, r3, r4, r5, t1, t2, t3

! Eddington coefficients
g1 = 0.25*(7.0 - w0*(4.0 + 3.0*g0))
g2 = -0.25*(1.0 - w0*(4.0 - 3.0*g0))
! factored form avoids cancellation as w0 -> 1
lam = sqrt(3.0*(1.0 - w0)*(1.0 - w0*g0))

! diffuse reflection and transmission
e1 = exp(-min(lam*dtau, e_max))
e2 = e1**2
if (lam*dtau < 1.0e-8) then
  ! conservative scattering limit
  R_d = g1*dtau / (1.0 + g1*dtau)
  T_d = 1.0 / (1.0 + g1*dtau)
else
  den = 1.0 / ((lam + g1) + (lam - g1)*e2)
  R_d = g2*(1.0 - e2)*den
  T_d = 2.0*lam*e1*den
end if

! direct beam: nudge mu0 off the lambda*mu0 = 1 resonance (0/0 in the formula)
mu = mu0
kmu = lam*mu
if (abs(1.0 - kmu) < res_eps) then
  mu = mu0 + 2.0*res_eps/max(lam, 1.0e-30)
  kmu = lam*mu
end if
g3 = (2.0 - 3.0*g0*mu) / 4.0
g4 = 1.0 - g3

! conservative scattering limit (Meador & Weaver 1980): general formulas are 0/0 at lam = 0
if (lam*dtau < 1.0e-8) then
  R_b = (g1*dtau + (g3 - g1*mu0)*(1.0 - T_dir)) / (1.0 + g1*dtau)
  T_b = 1.0 - R_b - T_dir
  R_b = max(R_b, 0.0)
  T_b = max(T_b, 0.0)
  return
end if

a1 = g1*g4 + g2*g3
a2 = g1*g3 + g2*g4
lm = 1.0 - kmu**2

r1 = (1.0 - kmu)*(a2 + lam*g3)
r2 = (1.0 + kmu)*(a2 - lam*g3)
r3 = 2.0*lam*(g3 - a2*mu)
r4 = lm*(lam + g1)
r5 = lm*(lam - g1)
t1 = (1.0 + kmu)*(a1 + lam*g4)
t2 = (1.0 - kmu)*(a1 - lam*g4)
t3 = 2.0*lam*(g4 + a1*mu)

! beam transmission with the same (nudged) mu so the resonant terms cancel
Tm = T_dir
if (mu /= mu0) Tm = exp(-min(dtau/mu, e_max))

den = w0 / (r4 + r5*e2)
R_b = (r1 - r2*e2 - r3*e1*Tm)*den
T_b = -((t1 - t2*e2)*Tm - t3*e1)*den

R_b = max(R_b, 0.0)
T_b = max(T_b, 0.0)

end subroutine sw_layer_rt

! ==================================================================================
! LONGWAVE: Toon et al. (1989) two-stream, source function technique
! ==================================================================================

subroutine lw_toon89_col(nlay, dtau_in, w_in, g_in, b_top, b_bot, b_surf, flx_up, flx_down)

integer, intent(in) :: nlay
real, dimension(nlay), intent(in)   :: dtau_in, w_in, g_in
real, dimension(nlay), intent(in)   :: b_top, b_bot  ! B = sigma T^4 / pi at the top and bottom of each layer
real, intent(in) :: b_surf                      ! B(T_surf), black surface
real, dimension(nlay+1), intent(out) :: flx_up, flx_down

integer :: k, i, n, m, l, lm2, lm1, nlev
real :: u
real, dimension(nlay) :: dtau, w0, hg, B0, B1
real, dimension(nlay) :: lam, gam, alp, term
real, dimension(nlay) :: Cpm1, Cmm1, Cp, Cm
real, dimension(nlay) :: exptrm, Ep, Em, E1, E2, E3, E4
real, dimension(2*nlay) :: Af, Bf, Cf, Df, xkk
real, dimension(nlay) :: xk1, xk2
real, dimension(nlay) :: g, h, xj, xk, alpha1, alpha2, sigma1, sigma2
real, dimension(nlay) :: em2, rp, rm, dn_src, up_src
real, dimension(nlay+1) :: lw_up_g, lw_down_g

nlev = nlay + 1
l = 2*nlay
lm2 = l - 2
lm1 = l - 1

! delta-Eddington scaling
do k = 1, nlay
  w0(k)   = (1.0 - g_in(k)**2)*w_in(k) / (1.0 - w_in(k)*g_in(k)**2)
  w0(k)   = min(max(w0(k), 0.0), w_max_t89)
  dtau(k) = (1.0 - w_in(k)*g_in(k)**2) * max(dtau_in(k), 0.0)
  hg(k)   = g_in(k) / (1.0 + g_in(k))
end do

alp  = sqrt((1.0 - w0)/(1.0 - w0*hg))
lam  = alp*(1.0 - w0*hg)/ubari
gam  = (1.0 - alp)/(1.0 + alp)
term = ubari/(1.0 - w0*hg)

do k = 1, nlay
  if (dtau(k) <= 1.0e-6) then
    ! optically thin layer: isothermal
    B1(k) = 0.0
    B0(k) = 0.5*(b_top(k) + b_bot(k))
  else
    B1(k) = (b_bot(k) - b_top(k))/dtau(k)   ! linear in tau
    B0(k) = b_top(k)
  end if
end do

! C+ and C- at the top (Cpm1, Cmm1) and bottom (Cp, Cm) of each layer
Cpm1 = B0 + B1*term
Cmm1 = B0 - B1*term
Cp   = B0 + B1*dtau + B1*term
Cm   = B0 + B1*dtau - B1*term

exptrm = min(lam*dtau, 35.0)
Ep = exp(exptrm)
Em = 1.0/Ep
E1 = Ep + gam*Em
E2 = Ep - gam*Em
E3 = gam*Ep + Em
E4 = gam*Ep - Em

! top: no incident radiation
Af(1) = 0.0
Bf(1) = gam(1) + 1.0
Cf(1) = gam(1) - 1.0
Df(1) = 0.0 - Cmm1(1)

n = 0
do i = 2, lm2, 2
  n = n + 1
  Af(i) = (E1(n)+E3(n))*(gam(n+1) - 1.0)
  Bf(i) = (E2(n)+E4(n))*(gam(n+1) - 1.0)
  Cf(i) = 2.0*(1.0 - gam(n+1)**2)
  Df(i) = (gam(n+1) - 1.0)*(Cpm1(n+1) - Cp(n)) + (1.0 - gam(n+1))*(Cm(n) - Cmm1(n+1))
end do

n = 0
do i = 3, lm1, 2
  n = n + 1
  Af(i) = 2.0*(1.0 - gam(n)**2)
  Bf(i) = (E1(n)-E3(n))*(1.0 + gam(n+1))
  Cf(i) = (E1(n)+E3(n))*(gam(n+1) - 1.0)
  Df(i) = E3(n)*(Cpm1(n+1) - Cp(n)) + E1(n)*(Cm(n) - Cmm1(n+1))
end do

! bottom: black surface (surface albedo 0)
Af(l) = E1(nlay)
Bf(l) = E2(nlay)
Cf(l) = 0.0
Df(l) = b_surf - Cp(nlay)

call dtridgl(l, Af, Bf, Cf, Df, xkk)

do n = 1, nlay
  xk1(n) = xkk(2*n-1) + xkk(2*n)
  xk2(n) = xkk(2*n-1) - xkk(2*n)
  if (abs(xk2(n)) < 1.0e-30*abs(xkk(2*n-1))) xk2(n) = 0.0
end do

where (w0 <= 1.0e-4)
  g  = 0.0
  h  = 0.0
  xj = 0.0
  xk = 0.0
  alpha1 = twopi*B0
  alpha2 = twopi*B1
  sigma1 = alpha1
  sigma2 = alpha2
elsewhere
  g  = twopi*w0*xk1*(1.0 + hg*alp)/(1.0 + alp)
  h  = twopi*w0*xk2*(1.0 - hg*alp)/(1.0 + alp)
  xj = twopi*w0*xk1*(1.0 - hg*alp)/(1.0 + alp)
  xk = twopi*w0*xk2*(1.0 + hg*alp)/(1.0 + alp)
  alpha1 = twopi*(B0 + B1*(ubari*w0*hg/(1.0 - w0*hg)))
  alpha2 = twopi*B1
  sigma1 = twopi*(B0 - B1*(ubari*w0*hg/(1.0 - w0*hg)))
  sigma2 = alpha2
end where

flx_up   = 0.0
flx_down = 0.0

do m = 1, nmu_t89
  u = u_t89(m)
  em2 = exp(-min(dtau/u, e_max))

  rp = 1.0/(lam*u + 1.0)
  rm = 1.0/(lam*u - 1.0)
  dn_src = xj*rp*(Ep - em2) + xk*rm*(em2 - Em) &
         + sigma1*(1.0 - em2) + sigma2*(u*em2 + dtau - u)
  up_src = g*rm*(Ep*em2 - 1.0) + h*rp*(1.0 - Em*em2) &
         + alpha1*(1.0 - em2) + alpha2*(u - (dtau + u)*em2)

  ! downward sweep: no incident intensity at the top
  lw_down_g(1) = 0.0
  do k = 1, nlay
    lw_down_g(k+1) = lw_down_g(k)*em2(k) + dn_src(k)
  end do

  ! upward sweep: black surface emits isotropically
  lw_up_g(nlev) = twopi*b_surf
  do k = nlay, 1, -1
    lw_up_g(k) = lw_up_g(k+1)*em2(k) + up_src(k)
  end do

  flx_down = flx_down + lw_down_g*wu_t89(m)
  flx_up   = flx_up   + lw_up_g*wu_t89(m)
end do

end subroutine lw_toon89_col

! ----------------------------------------------------------------------------------
subroutine dtridgl(l, af, bf, cf, df, xk)

integer, intent(in) :: l
real, dimension(l), intent(in)  :: af, bf, cf, df
real, dimension(l), intent(out) :: xk

integer :: i
real :: x
real, dimension(l) :: as, ds

as(l) = af(l)/bf(l)
ds(l) = df(l)/bf(l)
do i = l-1, 1, -1
  x = 1.0/(bf(i) - cf(i)*as(i+1))
  as(i) = af(i)*x
  ds(i) = (df(i) - cf(i)*ds(i+1))*x
end do
xk(1) = ds(1)
do i = 2, l
  xk(i) = ds(i) - as(i)*xk(i-1)
end do

end subroutine dtridgl

! ==================================================================================
! LONGWAVE: four-stream discrete-ordinate adding (4DDA)
! ==================================================================================

subroutine lw_dda_col(nlay, dtau_in, w_in, g_in, b_top, b_bot, b_surf, flx_up, flx_down)

integer, intent(in) :: nlay
real, dimension(nlay), intent(in)   :: dtau_in, w_in, g_in
real, dimension(nlay), intent(in)   :: b_top, b_bot  ! B = sigma T^4 / pi at the top and bottom of each layer
real, intent(in) :: b_surf                      ! B(T_surf), black surface
real, dimension(nlay+1), intent(out) :: flx_up, flx_down

integer :: k, l, i, j, nlev
real, dimension(nmom_dda, nmu_dda) :: Plg
real, dimension(nmom_dda) :: c2l, chi
real, dimension(nmom_dda, nmu_dda, nmu_dda) :: PP
real, dimension(nlay) :: dtau, w0
real, dimension(nmu_dda, nmu_dda) :: Ws, Wd, Imat, Mi
real, dimension(nmu_dda, nmu_dda, nlay) :: R, T, Md
real, dimension(nmu_dda, nlay) :: Eu, Ed
real, dimension(nmu_dda, nmu_dda, nlay+1) :: Rbot
real, dimension(nmu_dda, nlay+1) :: Sup
real, dimension(nmu_dda) :: Iup, Idn
real :: pe_, po_, f

nlev = nlay + 1

! Legendre polynomials P_l(mu_i), l = 0..3 (stored at l+1)
Plg(1,:) = 1.0
Plg(2,:) = u_dda(:)
Plg(3,:) = 0.5*(3.0*u_dda(:)**2 - 1.0)
Plg(4,:) = 0.5*(5.0*u_dda(:)**3 - 3.0*u_dda(:))
do l = 0, nmom_dda-1
  c2l(l+1) = real(2*l+1)
end do
! PP(l,i,j) = w_j (2l+1) P_l(mu_i) P_l(mu_j)/2
do j = 1, nmu_dda
  do i = 1, nmu_dda
    PP(:,i,j) = 0.5*w_dda(j)*c2l(:)*Plg(:,i)*Plg(:,j)
  end do
end do

Imat = 0.0
do i = 1, nmu_dda
  Imat(i,i) = 1.0
end do

dtau = max(dtau_in, 0.0)
w0   = min(max(w_in, 0.0), w_max_dda)

do k = 1, nlay
  ! Henyey-Greenstein moments, delta-M scaled with the first truncated moment chi_4 = g^4
  do l = 0, nmom_dda-1
    chi(l+1) = g_in(k)**l
  end do
  f = g_in(k)**nmom_dda
  if (w0(k) > 0.0 .and. f > 1.0e-12 .and. f < 1.0 - 1.0e-12) then
    chi = (chi - f)/(1.0 - f)
    dtau(k) = (1.0 - w0(k)*f)*dtau(k)
    w0(k)   = w0(k)*(1.0 - f)/(1.0 - w0(k)*f)
  end if
  ! Ws(i,j) = w_j P(mu_i, mu_j)/2 (same hemisphere), Wd(i,j) = w_j P(mu_i,-mu_j)/2
  do j = 1, nmu_dda
    do i = 1, nmu_dda
      pe_ = sum(chi(1:nmom_dda:2)*PP(1:nmom_dda:2,i,j))
      po_ = sum(chi(2:nmom_dda:2)*PP(2:nmom_dda:2,i,j))
      Ws(i,j) = pe_ + po_
      Wd(i,j) = pe_ - po_
    end do
  end do
  call dda_layer_rt(dtau(k), w0(k), b_top(k), b_bot(k), Ws, Wd, Imat, R(:,:,k), T(:,:,k), Eu(:,k), Ed(:,k))
end do

! upward pass. Lower boundary: black surface, no reflection, isotropic emission B(T_surf)
Rbot(:,:,nlev) = 0.0
Sup(:,nlev) = b_surf
do k = nlay, 1, -1
  Mi = inv2(Imat - matmul(Rbot(:,:,k+1), R(:,:,k)))
  Rbot(:,:,k) = R(:,:,k) + matmul(T(:,:,k), matmul(Mi, matmul(Rbot(:,:,k+1), T(:,:,k))))
  Sup(:,k) = Eu(:,k) + matmul(T(:,:,k), matmul(Mi, Sup(:,k+1) + matmul(Rbot(:,:,k+1), Ed(:,k))))
  Md(:,:,k) = inv2(Imat - matmul(R(:,:,k), Rbot(:,:,k+1)))
end do

! downward pass: no incident intensity at the top
Idn = 0.0
do k = 1, nlev
  if (k > 1) then
    Idn = matmul(Md(:,:,k-1), matmul(T(:,:,k-1), Idn) + Ed(:,k-1) + matmul(R(:,:,k-1), Sup(:,k)))
  end if
  Iup = Sup(:,k) + matmul(Rbot(:,:,k), Idn)
  flx_down(k) = twopi*sum(w_dda*u_dda*Idn)
  flx_up(k)   = twopi*sum(w_dda*u_dda*Iup)
end do

end subroutine lw_dda_col

! ----------------------------------------------------------------------------------
! Analytic 4-stream discrete-ordinate solution of one homogeneous layer: R, T (2x2,
! incident from either side) and thermal sources Eu (up, at top), Ed (down, at bottom)
subroutine dda_layer_rt(dtau, w0, B_top, B_bot, Ws, Wd, Imat, R, T, Eu, Ed)

real, intent(in) :: dtau, w0, B_top, B_bot
real, dimension(nmu_dda,nmu_dda), intent(in)  :: Ws, Wd, Imat
real, dimension(nmu_dda,nmu_dda), intent(out) :: R, T
real, dimension(nmu_dda), intent(out) :: Eu, Ed

integer :: i, m
real, dimension(nmu_dda,nmu_dda) :: al, bt, amb, apb, Q, Gp, Gm, GmE, GpE, P1, P2, M1o, M2o
real, dimension(nmu_dda) :: kk, ex, X, Y, v1, v2, d, one, sum_o, dif_o
real :: tr, det, disc, lam1, lam, B1

if (dtau <= dtau_min) then
  R  = 0.0
  T  = Imat
  Eu = 0.0
  Ed = 0.0
  return
end if

do i = 1, nmu_dda
  al(i,:) = (Imat(i,:) - w0*Ws(i,:))/u_dda(i)
  bt(i,:) = w0*Wd(i,:)/u_dda(i)
end do
amb = al - bt
apb = al + bt
Q = matmul(apb, amb)

! eigenvalues k^2 of Q; smaller root via det/lam1 to avoid cancellation
tr   = Q(1,1) + Q(2,2)
det  = Q(1,1)*Q(2,2) - Q(1,2)*Q(2,1)
disc = sqrt(max(tr**2 - 4.0*det, 0.0))
lam1 = 0.5*(tr + disc)
kk(1) = sqrt(lam1)
kk(2) = sqrt(max(det/lam1, tiny(1.0)))

! decaying modes: I+ = Gp e^{-k tau}, I- = Gm e^{-k tau}
do m = 1, nmu_dda
  lam = kk(m)**2
  v1 = (/Q(1,2), lam - Q(1,1)/)
  v2 = (/lam - Q(2,2), Q(2,1)/)
  if (sum(v1**2) >= sum(v2**2)) then
    X = v1/sqrt(sum(v1**2))
  else
    X = v2/sqrt(sum(v2**2))
  end if
  Y = matmul(amb, X)/kk(m)
  Gp(:,m) = 0.5*(X - Y)
  Gm(:,m) = 0.5*(X + Y)
  ex(m) = exp(-min(kk(m)*dtau, e_max))   ! clamp: avoids denormals in thick layers
end do

! thermal particular solution, B(tau) = B_top + B1 tau: I+/- = B(tau) +/- d B1
B1 = (B_bot - B_top)/dtau
d  = matmul(inv2(Imat - w0*(Ws - Wd)), u_dda)

do m = 1, nmu_dda
  GmE(:,m) = Gm(:,m)*ex(m)
  GpE(:,m) = Gp(:,m)*ex(m)
end do
M1o = inv2(Gm + GpE)
M2o = inv2(Gm - GpE)
P1 = matmul(Gp + GmE, M1o)   ! R + T
P2 = matmul(Gp - GmE, M2o)   ! R - T

R = 0.5*(P1 + P2)
T = 0.5*(P1 - P2)

one   = 1.0
sum_o = (B_top + B_bot)*(one - matmul(P1, one))
dif_o = (B_top - B_bot)*(one - matmul(P2, one)) + 2.0*B1*(d + matmul(P2, d))
Eu = 0.5*(sum_o + dif_o)
Ed = 0.5*(sum_o - dif_o)

end subroutine dda_layer_rt

! ----------------------------------------------------------------------------------
pure function inv2(A) result(B)
real, dimension(2,2), intent(in) :: A
real, dimension(2,2) :: B
real :: rdet
rdet = 1.0/(A(1,1)*A(2,2) - A(1,2)*A(2,1))
B(1,1) =  A(2,2)*rdet
B(1,2) = -A(1,2)*rdet
B(2,1) = -A(2,1)*rdet
B(2,2) =  A(1,1)*rdet
end function inv2

end module scatter_rt_solvers_mod
