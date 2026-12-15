! Radiative-equilibrium column with the real two_stream_scatter_rad (FMS stubs).
! Settings of the 3D H2O runs (H2O_scatter_3d.py): grey kappa_th / kappa_v ('hemi' fit),
! LW 'hemi' + SW 'eddington' closures, omega = 0, black surface, Isca uneven-sigma grid.
! Solves heating = 0 in every layer and the surface balance by Newton (finite-difference
! Jacobian), so the result is the exact discrete equilibrium of each solver / resolution.
!
!   ./re_column <lw_solver: centred|dda|toon89> <nlev> <ps_bar> <out file> [mu0 [kappa_th kappa_v [opts.nml]]]
! Writes: p_full [Pa], T [K]; header line: OLR, Ts, iterations, final residual.
!
! opts.nml (optional, 'none' to skip) holds a &re_column_nml group, all entries optional:
!   f_abs         absorbed stellar flux = module insolation [W/m2] (default S_STAR/8, as before)
!   n_sw_bands, sw_band_frac, sw_abs_a_band     multi-band SW (v1.13), kappa in m2/kg (planet g)
!   n_lw_bands, lw_band_frac, lw_abs_a_band     multi-band LW (v1.14), kappa in m2/kg (planet g)
! Band kappas are rescaled to the stub's g like kappa_th / kappa_v. Bands need lw_solver dda|toon89
! (the module stops for centred). Example (joint picket-fence fit, AGNI dayside-mean forcing):
!   &re_column_nml f_abs = 1.6287e6, n_sw_bands = 4, sw_band_frac = 0.2332, 0.1785, 0.1801, 0.4082,
!     sw_abs_a_band = 9.3481e-07, 3.3197e-05, 5.5445e-04, 4.9107e-02,
!     n_lw_bands = 2, lw_band_frac = 0.1863, 0.8137, lw_abs_a_band = 4.1423e-05, 4.3298e-02 /
!   ./re_column dda 160 10 out.txt 0.667 1.2477e-3 5.1637e-4 opts.nml
program re_column
use two_stream_scatter_rad_mod
use time_manager_mod, only: time_type
use constants_mod, only: stefan, cp_air, grav
implicit none

real, parameter :: GRAV_PL = 6.67e-11*2.24*5.972e24/(1.4195*6.371e6)**2
real :: KTH = 1.2477e-3, KV = 5.1637e-4                   ! H2O_scatter_3d.py (hemi fit); args 6, 7 override
real, parameter :: S_STAR = 4715.0*1361.0
character(len=16) :: lws, sws, arg
character(len=256) :: fout, fopt
integer :: n, k, it, u, j, nstall, ls
! optional settings (&re_column_nml)
integer, parameter :: MAXB = 8
real :: f_abs = -1.0
integer :: n_sw_bands = 1, n_lw_bands = 1
real :: sw_band_frac(MAXB) = 0.0, sw_abs_a_band(MAXB) = -1.0
real :: lw_band_frac(MAXB) = 0.0, lw_abs_a_band(MAXB) = -1.0
namelist /re_column_nml/ f_abs, n_sw_bands, sw_band_frac, sw_abs_a_band, n_lw_bands, lw_band_frac, lw_abs_a_band
real :: ps, mu0
real, allocatable :: sig(:), ph(:), pf(:), t(:), x(:), y(:), xbest(:), xc(:), f0(:), f1(:), jac(:,:), dx(:)
real :: olr, res, ins, step, zeta, rbest, lam

call get_command_argument(1, lws)
call get_command_argument(2, arg); read(arg,*) n
call get_command_argument(3, arg); read(arg,*) ps
call get_command_argument(4, fout)
mu0 = 0.5
if (command_argument_count() >= 5) then
  call get_command_argument(5, arg); read(arg,*) mu0
end if
if (command_argument_count() >= 7) then
  call get_command_argument(6, arg); read(arg,*) KTH
  call get_command_argument(7, arg); read(arg,*) KV
end if
fopt = 'none'
if (command_argument_count() >= 8) call get_command_argument(8, fopt)
if (trim(fopt) /= 'none') then
  open(newunit=u, file=trim(fopt), status='old', action='read')
  read(u, nml=re_column_nml)
  close(u)
end if
if (f_abs <= 0.0) f_abs = S_STAR/8.0                       ! previous default: solar_constant = S_STAR/2
ps = ps*1.0e5
sws = merge('centred ', 'adding  ', trim(lws) == 'centred')

! Isca compute_uneven_sigma (surf_res 0.05, exponent 3, scale_heights 10), zero top
allocate(sig(n+1), ph(n+1), pf(n), t(n), x(n+1), y(n+1), xbest(n+1), xc(n+1), f0(n+1), f1(n+1), jac(n+1,n+1), dx(n+1))
do k = 1, n
  zeta = 1.0 - real(k-1)/real(n)
  sig(k) = exp(-(0.05*zeta + 0.95*zeta**3)*10.0)
end do
sig(1) = 0.0; sig(n+1) = 1.0
ph = sig*ps
pf(1) = 0.5*ph(2)
do k = 2, n
  pf(k) = (ph(k+1)-ph(k))/log(ph(k+1)/ph(k))
end do

! namelist: kappas rescaled so tau = kappa p / g is the 3D run's tau with the stub's g
open(newunit=u, file='input.nml', status='replace')
write(u,'(a)') '&two_stream_scatter_rad_nml'
! insolation = solar_constant/4 (default branch); coszen_fixed sets the slant path only
write(u,'(a,es14.6,a,f6.3,a)') ' solar_constant = ', 4.0*f_abs, ', coszen_fixed = ', mu0, ','
write(u,'(a)') ' del_sol = 0.0, sw_optical_depth = ''generic'','
write(u,'(a,es14.6,a)') ' lw_abs_a = ', KTH*grav/GRAV_PL, ', lw_abs_b = 0.0, lw_abs_c = 0.0,'
write(u,'(a)') ' lw_sca_a = 0.0, lw_sca_b = 0.0, lw_sca_c = 0.0,'
write(u,'(a,es14.6,a)') ' sw_abs_a = ', KV*grav/GRAV_PL, ', sw_abs_b = 0.0,'
write(u,'(a)') ' sw_sca_a = 0.0, sw_sca_b = 0.0, sw_sca_c = 0.0, g_asym = 0.0,'
write(u,'(a)') ' lw_two_stream_closure = ''hemi'', sw_two_stream_closure = ''eddington'', do_delta_scaling = .false.,'
write(u,'(a)') ' sw_solver = '''//trim(sws)//''', lw_solver = '''//trim(lws)//''', dt_rad = 0.0,'
if (n_sw_bands > 1) then
  write(u,'(a,i3,a)') ' n_sw_bands = ', n_sw_bands, ','
  write(u,'(a,*(es14.6,:,","))') ' sw_band_frac = ', sw_band_frac(1:n_sw_bands)
  write(u,'(a)') ','
  write(u,'(a,*(es14.6,:,","))') ' sw_abs_a_band = ', sw_abs_a_band(1:n_sw_bands)*grav/GRAV_PL
  write(u,'(a)') ','
end if
if (n_lw_bands > 1) then
  write(u,'(a,i3,a)') ' n_lw_bands = ', n_lw_bands, ','
  write(u,'(a,*(es14.6,:,","))') ' lw_band_frac = ', lw_band_frac(1:n_lw_bands)
  write(u,'(a)') ','
  write(u,'(a,*(es14.6,:,","))') ' lw_abs_a_band = ', lw_abs_a_band(1:n_lw_bands)*grav/GRAV_PL
  write(u,'(a)') ','
end if
write(u,'(a)') '/'
close(u)
call init_rad()

! first guess: grey RE-like profile
do k = 1, n
  t(k) = 2300.0*(0.75*(KTH*pf(k)/GRAV_PL + 2.0/3.0))**0.25
end do
x(1:n) = t; x(n+1) = t(n)

! Newton on y = T^4: pure-absorption RE is (nearly) linear in sigma T^4, so this converges in a few
! steps even for stiff picket-fence opacities (Newton on T stalls there). T may fall by at most 70%
! and rise by at most 300 K per step.
! The module's LW source (layer_source) has an MC-limited slope, which is only piecewise linear in
! T^4: where the profile has a local extremum the equilibrium can sit on a limiter kink and Newton
! then hops between branches with residual ~ 1e-4..1e-3 of the insolation (T changes < ~1 K).
! So: backtracking line search, keep the best iterate, stop if it has not improved for 8 steps
! once res < 1e-3.
xbest = x; rbest = huge(1.0); nstall = 0
do it = 1, 60
  call resid(x, f0, olr, ins)
  res = maxval(abs(f0))/ins
  if (res < rbest) then
    rbest = res; xbest = x; nstall = 0
  else
    nstall = nstall + 1
  end if
  if (res < 2.0e-7 .or. (rbest < 1.0e-3 .and. nstall >= 8)) exit
  y = x**4
  do j = 1, n+1
    step = 1.0e-3*y(j)
    x(j) = (y(j) + step)**0.25
    call resid(x, f1, olr, ins)
    x(j) = y(j)**0.25
    jac(:,j) = (f1 - f0)/step
  end do
  dx = -f0
  call gauss(n+1, jac, dx)
  ! backtracking line search on max |residual| (needed across limiter kinks)
  lam = 1.0
  do ls = 1, 8
    xc = min(max(y + lam*dx, (0.3*x)**4)**0.25, x + 300.0)
    call resid(xc, f1, olr, ins)
    if (maxval(abs(f1))/ins < (1.0 - 0.1*lam)*res) exit
    lam = 0.5*lam
  end do
  x = xc
end do
x = xbest
call resid(x, f0, olr, ins)
res = maxval(abs(f0))/ins

open(newunit=u, file=trim(fout), status='replace')
write(u,'(a,4es16.8,i5)') '# OLR/ins Ts ins res iters: ', olr/ins, x(n+1), ins, res, it
do k = 1, n
  write(u,'(2es18.10)') pf(k), x(k)
end do
close(u)
print '(a8,i5,a,f8.4,a,f9.2,a,es9.2,a,i3)', trim(lws), n, '  OLR/ins=', olr/ins, '  Ts=', x(n+1), &
      '  res=', res, '  it=', it

contains

subroutine init_rad()
  type(time_type) :: Time
  integer :: axes(4)
  real :: lonb(2,2), latb(2,2)
  axes = (/1,2,3,4/); lonb = 0.; latb = 0.
  call two_stream_scatter_rad_init(1, 1, 1, 1, n, axes, Time, lonb, latb, 60.0)
end subroutine

subroutine resid(xx, ff, olr_out, ins_out)
  ! ff(k) = radiative heating of layer k [W/m2]; ff(n+1) = surface balance [W/m2]
  real, intent(in) :: xx(:)
  real, intent(out) :: ff(:), olr_out, ins_out
  type(time_type) :: Time
  real :: ph3(1,1,n+1), pf3(1,1,n), t3(1,1,n), q3(1,1,n), tdt(1,1,n)
  real :: ts3(1,1), lat(1,1), lon(1,1), alb(1,1), swsfc(1,1), lwdn(1,1)
  real :: fnet(n+1)
  integer :: kk
  ph3(1,1,:) = ph; pf3(1,1,:) = pf; t3(1,1,:) = xx(1:n); ts3 = xx(n+1)
  q3 = 0.0; tdt = 0.0; lat = 0.; lon = 0.; alb = 0.0
  call two_stream_scatter_rad(1, 1, 1, 1, Time, lat, lon, ph3, pf3, ts3, t3, tdt, swsfc, lwdn, alb, q3)
  do kk = 1, n
    ff(kk) = tdt(1,1,kk)*cp_air*(ph(kk+1)-ph(kk))/grav
  end do
  ff(n+1) = swsfc(1,1) + lwdn(1,1) - stefan*xx(n+1)**4
  ! net upward flux at TOA = sum of everything below: OLR - ins (SW up = 0 here)
  fnet(n+1) = stefan*xx(n+1)**4 - lwdn(1,1) - swsfc(1,1)
  do kk = n, 1, -1
    fnet(kk) = fnet(kk+1) - ff(kk)
  end do
  ins_out = f_abs
  olr_out = fnet(1) + ins_out
end subroutine

subroutine gauss(m, a, b)
  ! in-place Gaussian elimination with partial pivoting; b <- a^-1 b (a destroyed)
  integer, intent(in) :: m
  real, intent(inout) :: a(m,m), b(m)
  integer :: i, p, r
  real :: fct, tmp(m), tb
  do i = 1, m
    p = maxloc(abs(a(i:m,i)), 1) + i - 1
    if (p /= i) then
      tmp = a(i,:); a(i,:) = a(p,:); a(p,:) = tmp
      tb = b(i); b(i) = b(p); b(p) = tb
    end if
    do r = i+1, m
      fct = a(r,i)/a(i,i)
      if (fct /= 0.0) then
        a(r,i:m) = a(r,i:m) - fct*a(i,i:m)
        b(r) = b(r) - fct*b(i)
      end if
    end do
  end do
  do i = m, 1, -1
    b(i) = (b(i) - sum(a(i,i+1:m)*b(i+1:m)))/a(i,i)
  end do
end subroutine

end program
