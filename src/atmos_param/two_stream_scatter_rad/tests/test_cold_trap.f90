! Unit test of the v1.9 vapour supply options (cld_vapour) of two_stream_scatter_rad,
! with the real module in one column through the FMS stubs (diagnostics read back with
! get_diag). LW only, dda solver, R&R MgSiO3 cloud parameters, 40 layers 10 Pa .. 1 bar.
! Every check prints PASS/FAIL; the program stops with status 1 if any check fails.
!   C1 warm column (T = Tcond + 300 K): no cloud in any mode
!   C2 'constant' reproduces the v1.8 tau formula (e = 1 in cells with T < Tcond)
!   C3 'excess': same flags as 'constant', e = 1 - r_sat (analytic), tau <= constant
!   C4 'excess' -> 'constant' far below Tcond (T = 0.6 Tcond)
!   C5 'cold_trap' (f_sed = 1), cold column: q_t and e match an independent sweep of
!      dq_t/d ln(1/p) = -f_sed max(q_t - r_sat, 0); q_t non-increasing upward, e <= q_t
!   C6 'cold_trap', f_sed = 0 is identical to 'excess'
!   C7 'cold_trap' far below Tcond (r_sat ~ 0): e = (p/p_bottom)**f_sed (A&M profile),
!      for f_sed = 1 and 3
!   C8 'cold_trap', cold isothermal column (r_sat grows with height): one contiguous
!      deck from the bottom up to where q_t falls below r_sat, clear above
!   C9 'cold_trap', cold layer at mid-height under a colder top: no cloud in the warm gap;
!      q_t above the cold layer between r_sat(cold layer) and 1; with f_sed = 50 (near the
!      pure vapour trap) q_t above the cold layer -> r_sat(cold layer) and the upper cloud
!      is limited by it; 'constant' has e = 1 there
!   C10 'cold_trap' with cld_extent = 'thick': cells above cld_thick_ptop stay clear
!   C11 v1.10 'tracer': x_cld = cld_x_gas everywhere is identical to 'excess'
!   C12 'tracer': x_cld = 0 gives no cloud
!   C13 'tracer': x_cld = 3 cld_x_gas: q_t = 3, e = max(3 - r_sat, 0), so cells up to
!       ~50 K warmer than cld_tcond condense (cld_cond_flag stays the reference T < Tcond)
program test_cold_trap
use two_stream_scatter_rad_mod
use diag_manager_mod, only: get_diag
use time_manager_mod, only: time_type
implicit none

integer, parameter :: n = 40
real, parameter :: A = 13.43, B = 28665.0, mh = 100.0, xg = 1.0e-3
real :: ph(n+1), pm(n), tc(n), t(n)
real, allocatable :: e(:), s(:), tau(:), flag(:), e1(:), s1(:), tau1(:), flag1(:), rs(:)
real :: sx(n), ex(n), fs, xc(n)
integer :: k, nfail, kc
character(len=40) :: tag

nfail = 0
ph(1) = 0.0
do k = 2, n+1
  ph(k) = 10.0 * (1.0e5/10.0)**(real(k-2)/real(n-1))
end do
pm = 0.5*(ph(1:n) + ph(2:n+1))
tc = B / (A - log10(pm/1.0e5) - log10(mh))
allocate(rs(n))

! ---------------------------------------------------------------- C1
t = tc + 300.0
do k = 1, 3
  tag = merge('constant ', 'excess   ', k == 1)
  if (k == 3) tag = 'cold_trap'
  call run(trim(tag), 'none', t, e, s, tau, flag)
  call check('C1 warm column, '//trim(tag)//': no cloud', maxval(flag) == 0.0 .and. maxval(tau) == 0.0)
end do

! ---------------------------------------------------------------- C2
t = tc - 200.0
t(1:10) = tc(1:10) + 100.0                       ! clear top, cloudy below
call run('constant', 'none', t, e1, s, tau1, flag1)
call check('C2 constant: flags = (T < Tcond)', all((flag1 > 0.5) .eqv. (t < tc)))
call check('C2 constant: e = 1 in cloudy cells, 0 elsewhere', all(abs(e1 - merge(1.0, 0.0, t < tc)) == 0.0))
call check('C2 constant: tau = v1.8 formula', maxval(abs(tau1 - tau_v18(flag1))) <= 1e-12*maxval(tau1))

! ---------------------------------------------------------------- C3
call run('excess', 'none', t, e, s, tau, flag)
rs = rsat(t)
call check('C3 excess: same flags as constant', all(flag == flag1))
call check('C3 excess: e = max(1 - r_sat, 0)', maxval(abs(e - max(1.0 - rs, 0.0))) < 1e-12)
call check('C3 excess: tau <= constant tau', all(tau <= tau1*(1.0 + 1e-12)))
call check('C3 excess: q_t = 1', all(s == 1.0))
print '(a,3es11.3)', '   excess / constant tau in the cloud base layer and two above: ', &
      tau(n)/tau1(n), tau(n-1)/tau1(n-1), tau(n-2)/tau1(n-2)

! ---------------------------------------------------------------- C4
t = 0.6*tc
call run('constant', 'none', t, e1, s, tau1, flag1)
call run('excess', 'none', t, e, s, tau, flag)
call check('C4 excess -> constant far below Tcond (|ratio - 1| < 1e-6)', &
           maxval(abs(tau/tau1 - 1.0)) < 1e-6)

! ---------------------------------------------------------------- C5
t = tc - 150.0                                   ! cold everywhere, T falls with height
call run('cold_trap', 'none', t, e, s, tau, flag, 1.0)
call sweep(t, 1.0, sx, ex)
call check('C5 cold trap: q_t and e match the independent sweep', &
           maxval(abs(s - sx)) < 1e-12 .and. maxval(abs(e - ex)) < 1e-12)
call check('C5 cold trap: q_t non-increasing upward, q_t(bottom) = 1', &
           all(s(1:n-1) <= s(2:n) + 1e-15) .and. s(n) == 1.0)
call check('C5 cold trap: 0 <= e <= q_t', all(e >= 0.0) .and. all(e <= s + 1e-15))
call run('excess', 'none', t, e1, s1, tau1, flag1)
call check('C5 cold trap: tau <= excess tau', all(tau <= tau1*(1.0 + 1e-12)))
print '(a,es10.3,a,es10.3,a,f7.4)', '   e bottom = ', e(n), ', e top = ', e(1), &
      ', column tau cold trap / excess = ', sum(tau)/sum(tau1)

! ---------------------------------------------------------------- C6
call run('cold_trap', 'none', t, e, s, tau, flag, 0.0)
call check('C6 cold trap with f_sed = 0 identical to excess', &
           all(e == e1) .and. all(tau == tau1) .and. all(flag == flag1))

! ---------------------------------------------------------------- C7
t = 0.3*tc                                       ! r_sat ~ 1e-27: no saturation limit
do k = 1, 2
  fs = merge(1.0, 3.0, k == 1)
  call run('cold_trap', 'none', t, e, s, tau, flag, fs)
  write(tag, '(f3.1)') fs
  call check('C7 far below Tcond, f_sed = '//trim(tag)//': e = (p/p_bottom)**f_sed', &
             maxval(abs(e/(pm/pm(n))**fs - 1.0)) < 1e-10)
end do

! ---------------------------------------------------------------- C8
t = minval(tc) - 100.0                           ! isothermal, colder than Tcond everywhere
call run('cold_trap', 'none', t, e, s, tau, flag, 1.0)
rs = rsat(t)
kc = n
do while (kc > 1)
  if (e(kc-1) <= 0.0) exit
  kc = kc - 1
end do
call check('C8 isothermal cold column: r_sat grows with height', all(rs(1:n-1) > rs(2:n)))
call check('C8 isothermal cold column: one contiguous deck from the bottom, clear above', &
           all(flag(kc:n) > 0.5) .and. all(flag(1:kc-1) == 0.0) .and. kc > 1 .and. kc < n)
call check('C8 isothermal cold column: clear where q_t <= r_sat', all((e > 0.0) .eqv. (s > rs)))
print '(a,f8.1,a)', '   deck top at ', pm(kc)/100., ' hPa'

! ---------------------------------------------------------------- C9
kc = 25                                          ! cold layer at ~0.06 bar
t = tc + 200.0                                   ! warm everywhere ...
t(kc) = tc(kc) - 150.0                           ! ... except one cold layer
t(1:8) = tc(1:8) - 400.0                         ! ... and a colder top
rs = rsat(t)
call run('cold_trap', 'none', t, e, s, tau, flag, 1.0)
call check('C9 cold trap: cloud in the cold layer and at the top only', &
           flag(kc) > 0.5 .and. all(flag(9:kc-1) == 0.0) .and. all(flag(kc+1:n) == 0.0))
call check('C9 cold trap: r_sat(cold layer) <= q_t <= 1 in the warm gap above it', &
           all(s(9:kc-1) >= rs(kc) - 1e-15) .and. all(s(9:kc-1) <= 1.0))
call run('cold_trap', 'none', t, e, s, tau, flag, 50.0)
call check('C9 cold trap, f_sed = 50: q_t above the cold layer within 1% of r_sat(cold layer)', &
           maxval(abs(s(9:kc-1)/rs(kc) - 1.0)) < 0.01)
call check('C9 cold trap, f_sed = 50: upper cloud limited by the cold layer', &
           maxval(e(1:8)) <= 1.01*rs(kc))
call run('constant', 'none', t, e1, s1, tau1, flag1)
call check('C9 constant: e = 1 in the upper cloud', all(e1(1:8) == 1.0))
print '(a,es10.3,a,es10.3)', '   r_sat(cold layer) = ', rs(kc), ', max upper e (f_sed = 50) = ', maxval(e(1:8))

! ---------------------------------------------------------------- C10
t = tc - 150.0
call run('cold_trap', 'thick', t, e, s, tau, flag, 1.0)
call check('C10 cold trap + thick (cap 10 hPa): no cloud above the cap', &
           all(flag(1:n) == 0.0 .or. pm >= 1.0e3))
call check('C10 cold trap + thick: tau = 0 above the cap', all(tau == 0.0 .or. pm >= 1.0e3))

! ---------------------------------------------------------------- C11-C13 (v1.10 tracer)
t = tc - 150.0
t(1:12) = tc(1:12) + 30.0                        ! upper layers just warmer than Tcond
call run('excess', 'none', t, e1, s1, tau1, flag1)
xc = xg
call run('tracer', 'none', t, e, s, tau, flag, x=xc)
call check('C11 tracer with x = cld_x_gas identical to excess', &
           all(e == e1) .and. all(tau == tau1) .and. all(flag == flag1) .and. all(s == 1.0))
xc = 0.0
call run('tracer', 'none', t, e, s, tau, flag, x=xc)
call check('C12 tracer with x = 0: no cloud', maxval(flag) == 0.0 .and. maxval(tau) == 0.0)
xc = 3.0*xg
call run('tracer', 'none', t, e, s, tau, flag, x=xc)
rs = rsat(t)
call check('C13 tracer with x = 3 x_gas: q_t = 3, e = max(3 - r_sat, 0)', &
           all(abs(s - 3.0) < 1e-12) .and. maxval(abs(e - max(3.0 - rs, 0.0))) < 1e-12)
call check('C13 tracer with x = 3 x_gas: cells 30 K above Tcond condense', all(flag(1:12) > 0.5))
call check('C13 tracer: tau = e times the v1.8 per-cell value', &
           maxval(abs(tau - e*tau_v18(merge(1.0, 0.0, e > 0.0)))) <= 1e-12*maxval(tau))

print '(a,i0)', '=== cold-trap tests: failures = ', nfail
if (nfail > 0) stop 1

contains

function rsat(tt) result(r)
  real, intent(in) :: tt(:)
  real :: r(size(tt))
  r = 10.0**min(max((A - log10(mh) - B/tt) - log10(pm/1.0e5), -30.0), 30.0)
end function

subroutine sweep(tt, fsed, qt, ee)
  ! independent implementation of the v1.9 cold-trap sweep
  real, intent(in) :: tt(:), fsed
  real, intent(out) :: qt(:), ee(:)
  real :: r(size(tt)), q, d
  integer :: k
  r = rsat(tt)
  q = 1.0
  do k = size(tt), 1, -1
    if (k < size(tt)) then
      d = sqrt((pm(k)/pm(k+1))**fsed)
      if (q > r(k+1)) q = r(k+1) + (q - r(k+1))*d
      if (q > r(k))   q = r(k)   + (q - r(k))*d
    end if
    qt(k) = q
    ee(k) = max(q - r(k), 0.0)
  end do
end subroutine

function tau_v18(fl) result(tv)
  ! v1.8: tau = Q 3 f_cond / (4 r rho) (dP/g) x_gas mu_gas/mu_atm in cloudy cells
  use constants_mod, only: grav, rdgas
  real, intent(in) :: fl(:)
  real :: tv(size(fl))
  tv = merge(1.0, 0.0, fl > 0.5) * 0.01 * 3.0*0.1/(4.0*0.2e-6*3200.0) &
       * (ph(2:n+1) - ph(1:n))/grav * xg * 100.39/(8314.4621/rdgas)
end function

subroutine check(name, ok)
  character(len=*), intent(in) :: name
  logical, intent(in) :: ok
  if (ok) then
    print '(a)', '   PASS  '//name
  else
    print '(a)', '   FAIL  '//name
    nfail = nfail + 1
  end if
end subroutine

subroutine run(vap, ext, tt, e_out, s_out, tau_out, flag_out, f_sed, x)
  character(len=*), intent(in) :: vap, ext
  real, intent(in) :: tt(:)
  real, intent(in), optional :: f_sed
  real, intent(in), optional :: x(:)          ! 'tracer': vapour mole fraction per layer
  real :: x3(1,1,n)
  real :: fsed
  real, allocatable, intent(out) :: e_out(:), s_out(:), tau_out(:), flag_out(:)
  integer :: u, axes(4), k
  type(time_type) :: Time
  real :: ph3(1,1,n+1), pf3(1,1,n), t3(1,1,n), q3(1,1,n), tdt(1,1,n)
  real :: ts(1,1), lat(1,1), lon(1,1), alb(1,1), swsfc(1,1), lwdn(1,1), lonb(2,2), latb(2,2)
  real, allocatable :: f(:,:,:)

  fsed = 1.0
  if (present(f_sed)) fsed = f_sed
  open(newunit=u, file='input.nml', status='replace')
  write(u,'(a)') '&two_stream_scatter_rad_nml'
  write(u,'(a)') ' solar_constant = 0.0, coszen_fixed = 0.5, del_sol = 0.0, sw_optical_depth = ''generic'','
  write(u,'(a)') ' lw_abs_a = 1.0e-4, lw_abs_b = 0.0, lw_abs_c = 0.0, lw_sca_a = 0.0, lw_sca_b = 0.0,'
  write(u,'(a)') ' sw_abs_a = 2.0e-5, sw_abs_b = 0.0, sw_sca_a = 0.0, sw_sca_b = 0.0, g_asym = 0.0,'
  write(u,'(a)') ' sw_two_stream_closure = ''eddington'', lw_two_stream_closure = ''hemi'','
  write(u,'(a)') ' sw_solver = ''adding'', lw_solver = ''dda'','
  write(u,'(a)') ' do_cld_condensation = .true., do_cld_lw_opacity = .true., do_cld_sw_opacity = .true.,'
  write(u,'(a)') ' cld_x_gas = 1.0e-3, cld_Q_lw_eff = 0.01, cld_Q_sw_eff = 2.76, cld_f_cond = 0.1,'
  write(u,'(a)') ' cld_ssa_sw = 0.99957, cld_ssa_lw = 0.16, cld_g_sw = 0.65, cld_g_lw = 0.03,'
  write(u,'(a)') ' cld_extent = '''//ext//''', cld_thick_ptop = 1000.0, cld_vapour = '''//vap//''','
  write(u,'(a,es12.5,a)') ' cld_f_sed = ', fsed, ','
  write(u,'(a)') '/'
  close(u)

  ph3(1,1,:) = ph
  do k = 1, n
    if (ph(k) > 0.0) then
      pf3(1,1,k) = (ph(k+1)-ph(k))/log(ph(k+1)/ph(k))
    else
      pf3(1,1,k) = 0.5*ph(k+1)
    end if
  end do
  t3(1,1,:) = tt; ts = tt(n) + 50.0; q3 = 0.0
  lat = 0.; lon = 0.; alb = 0.0; tdt = 0.; axes = (/1,2,3,4/); lonb = 0.; latb = 0.

  call two_stream_scatter_rad_init(1, 1, 1, 1, n, axes, Time, lonb, latb, 60.0)
  if (present(x)) then
    x3(1,1,:) = x
    call two_stream_scatter_rad(1, 1, 1, 1, Time, lat, lon, ph3, pf3, ts, t3, tdt, swsfc, lwdn, alb, q3, &
                                x_cld=x3)
  else
    call two_stream_scatter_rad(1, 1, 1, 1, Time, lat, lon, ph3, pf3, ts, t3, tdt, swsfc, lwdn, alb, q3)
  end if
  call two_stream_scatter_rad_end

  f = get_diag('cld_cond_frac'); e_out = f(1,1,:)
  f = get_diag('cld_qt_frac');   s_out = f(1,1,:)
  f = get_diag('cld_tau_lw');    tau_out = f(1,1,:)
  f = get_diag('cld_flag');      flag_out = f(1,1,:)
end subroutine

end program
