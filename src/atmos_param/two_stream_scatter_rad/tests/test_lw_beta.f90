! Unit test of the v1.15 calibrated picket fence of two_stream_scatter_rad: temperature-dependent
! Planck shares (lw_beta_file) and pressure-dependent band opacity (lw_alpha_band, lw_p_ref).
! Real module in one column through the FMS stubs, SW off. Usage: test_lw_beta [case]
!   (no argument) the checks below; PASS/FAIL, stops with status 1 on any FAIL
!     B1 a table with constant shares 0.3/0.7 = lw_band_frac 0.3, 0.7 (bit-identical), DDA and Toon89
!     B2 two bands with the same optics and T-dependent shares = one band, to round-off
!     B3 isothermal column (T = Ts), T-dependent shares, alpha > 0, thin and thick band: up = sigma T^4
!     B4 alpha: isothermal air over a warmer surface depends only on the column optical depth, so
!        alpha = 0.5 with kappa_a = alpha = 0 with kappa_a (p_s/p_ref)**alpha/(1 + alpha): same fluxes
!     B5 band assignment: a transparent band sees the surface, an opaque band the top layer:
!        OLR = beta_1(T_s) sigma T_s^4 + beta_2(T_a) sigma T_a^4
!   failure cases, each must stop with status 2 (FATAL), checked by run_tests.sh:
!     betacols   table with 3 shares for n_lw_bands = 2
!     betaorder  T not increasing
!     betan1     lw_beta_file with n_lw_bands = 1
!     betasum    a row whose shares do not sum to 1
!     alphaneg   lw_alpha_band < 0
program test_lw_beta
use two_stream_scatter_rad_mod
use diag_manager_mod, only: get_diag
use time_manager_mod, only: time_type
use constants_mod, only: stefan
implicit none

integer, parameter :: n = 40
real, parameter :: A = 13.43, B = 28665.0, mh = 100.0
real :: ph(n+1), pm(n), t(n), last_ts
real, allocatable :: r1(:), r2(:)
real, allocatable :: f(:,:,:)
integer :: k, nfail, isol
real :: err, ka, k0, olr_exp, ta, tsf, b1s, b2a
character(len=32) :: arg
character(len=8) :: solv(2) = ['dda     ', 'toon89  ']

ph(1) = 0.0
do k = 2, n+1
  ph(k) = 10.0 * (1.0e5/10.0)**(real(k-2)/real(n-1))
end do
pm = 0.5*(ph(1:n) + ph(2:n+1))
t = 1400.0 + 1200.0*(pm/1.0e5)**0.3                 ! warm deep, cool top

! tables: constant shares; T-dependent shares (bin 1 grows with T, as in the calibration)
call write_lines('beta_const.txt', [character(len=80) :: '# T beta1 beta2', &
  ' 500.0  0.3  0.7', '5000.0  0.3  0.7'])
call write_lines('beta_T.txt', [character(len=80) :: '# T_K beta1 beta2 | test table', &
  ' 500.0  0.05  0.95', '2000.0  0.20  0.80', '3000.0  0.35  0.65', '5000.0  0.50  0.50'])
call write_lines('beta_3col.txt', [character(len=80) :: ' 500.0  0.3  0.3  0.4', '5000.0  0.3  0.3  0.4'])
call write_lines('beta_order.txt', [character(len=80) :: '2000.0  0.3  0.7', '1000.0  0.3  0.7'])
call write_lines('beta_sum.txt', [character(len=80) :: ' 500.0  0.3  0.7', '5000.0  0.3  0.6'])

call get_command_argument(1, arg)
if (len_trim(arg) > 0) then
  select case (trim(arg))
  case ('betacols');  call run(r1, 'dda', bands='n_lw_bands = 2, lw_beta_file = ''beta_3col.txt'',')
  case ('betaorder'); call run(r1, 'dda', bands='n_lw_bands = 2, lw_beta_file = ''beta_order.txt'',')
  case ('betan1');    call run(r1, 'dda', bands='n_lw_bands = 1, lw_beta_file = ''beta_T.txt'',')
  case ('betasum');   call run(r1, 'dda', bands='n_lw_bands = 2, lw_beta_file = ''beta_sum.txt'',')
  case ('alphaneg');  call run(r1, 'dda', bands='n_lw_bands = 2, lw_band_frac = 0.5, 0.5, lw_alpha_band = -0.1, 0.0,')
  case default
    print *, 'unknown case '//trim(arg); stop 3
  end select
  print *, 'case '//trim(arg)//' did not stop'
  stop 1
endif

nfail = 0
do isol = 1, 2
  ! B1
  call run(r1, solv(isol), bands='n_lw_bands = 2, lw_band_frac = 0.3, 0.7, lw_abs_a_band = 1.0e-5, 3.0e-2,')
  call run(r2, solv(isol), bands='n_lw_bands = 2, lw_beta_file = ''beta_const.txt'', lw_abs_a_band = 1.0e-5, 3.0e-2,')
  call check('B1 '//trim(solv(isol))//': constant-share table = lw_band_frac (bit-identical)', all(r1 == r2))
  ! B2
  call run(r1, solv(isol), gas='lw_abs_a = 2.0e-4,')
  call run(r2, solv(isol), gas='lw_abs_a = 2.0e-4,', bands='n_lw_bands = 2, lw_beta_file = ''beta_T.txt'',')
  call check('B2 '//trim(solv(isol))//': identical bands with beta(T) = one band', close(r1, r2, 1e-12))
enddo

! B3
call run(r1, 'dda', iso=2000.0, bands='n_lw_bands = 2, lw_beta_file = ''beta_T.txt'', '// &
         'lw_abs_a_band = 1.0e-5, 1.0e-1, lw_alpha_band = 0.3, 0.8,')
f = get_diag('flux_lw_up')
err = maxval(abs(f(1,1,:)/(stefan*2000.0**4) - 1.0))
call check('B3 isothermal, beta(T) and alpha > 0: up = sigma T^4 at every level', err < 1e-10)
print '(a,es10.2)', '      max |flux / sigma T^4 - 1|:', err

! B4: same column optical depth, alpha = 0.5 vs alpha = 0
ka = 2.0e-4
k0 = ka * (1.0e5/1.0e4)**0.5 / 1.5
do isol = 1, 2
  call run(r1, solv(isol), iso=1500.0, tsurf=2500.0, bands='n_lw_bands = 2, lw_band_frac = 0.5, 0.5, '// &
           'lw_abs_a_band = 2.0e-4, 2.0e-4, lw_alpha_band = 0.5, 0.5, lw_p_ref = 1.0e4,')
  call run(r2, solv(isol), iso=1500.0, tsurf=2500.0, bands='n_lw_bands = 2, lw_band_frac = 0.5, 0.5, '// &
           'lw_abs_a_band = '//rstr(k0)//', '//rstr(k0)//',')
  err = max(abs(r1(n+1) - r2(n+1))/r2(n+1), abs(r1(3*n+2) - r2(3*n+2))/r2(3*n+2))
  call check('B4 '//trim(solv(isol))//': alpha = 0.5 = alpha 0 with the same column tau (OLR, surface down)', err < 1e-10)
  print '(a,es10.2)', '      max relative difference:', err
enddo

! B5: transparent band 1 sees the surface, opaque band 2 the (isothermal) top
ta = 1500.0; tsf = 2600.0
call run(r1, 'dda', iso=ta, tsurf=tsf, bands='n_lw_bands = 2, lw_beta_file = ''beta_T.txt'', '// &
         'lw_abs_a_band = 1.0e-14, 1.0e3,')
b1s = 0.20 + (tsf - 2000.0)/1000.0*0.15          ! beta_1(2600 K) from the table
b2a = 1.0 - (0.05 + (ta - 500.0)/1500.0*0.15)    ! beta_2(1500 K)
olr_exp = b1s*stefan*tsf**4 + b2a*stefan*ta**4
err = abs(r1(n+1)/olr_exp - 1.0)
call check('B5 band assignment: OLR = beta_1(Ts) sigma Ts^4 + beta_2(Ta) sigma Ta^4', err < 1e-8)
print '(a,es10.2)', '      relative OLR error:', err

if (nfail > 0) then
  print '(i0,a)', nfail, ' FAIL'
  stop 1
endif
print '(a)', 'all PASS'

contains

character(len=24) function rstr(x)
  real, intent(in) :: x
  write(rstr, '(es24.16)') x
end function

logical function close(a, b, rtol)
  real, intent(in) :: a(:), b(:), rtol
  close = maxval(abs(a - b)) <= rtol*max(maxval(abs(b)), tiny(1.0))
  if (.not. close) print '(a,es10.2)', '      max |difference| / max:', maxval(abs(a - b))/maxval(abs(b))
end function

subroutine check(name, ok)
  character(len=*), intent(in) :: name
  logical, intent(in) :: ok
  print '(a,a)', merge('PASS  ', 'FAIL  ', ok), name
  if (.not. ok) nfail = nfail + 1
end subroutine

subroutine write_lines(fname, lines)
  character(len=*), intent(in) :: fname
  character(len=*), intent(in) :: lines(:)
  integer :: u, i
  open(newunit=u, file=fname, status='replace')
  do i = 1, size(lines)
    write(u, '(a)') trim(lines(i))
  end do
  close(u)
end subroutine

! One column call, SW off; res = [tdt(1:n), lw_up(1:n+1), lw_down(1:n+1)]. Every band variable is
! reset first (the module keeps namelist values between init calls). tfac scales air and surface T;
! iso makes the column isothermal (air = surface).
subroutine run(res, solver, gas, bands, testcloud, cloud, table, tfac, iso, tsurf)
  real, allocatable, intent(out) :: res(:)
  character(len=*), intent(in) :: solver
  character(len=*), intent(in), optional :: gas, bands, table
  logical, intent(in), optional :: testcloud, cloud
  real, intent(in), optional :: tfac, iso, tsurf
  integer :: u, axes(4), k
  type(time_type) :: Time
  real :: ph3(1,1,n+1), pf3(1,1,n), t3(1,1,n), q3(1,1,n), tdt(1,1,n)
  real :: ts(1,1), lat(1,1), lon(1,1), alb(1,1), swsfc(1,1), lwdn(1,1), lonb(2,2), latb(2,2)
  real, allocatable :: fu(:,:,:), fd(:,:,:)
  real :: sc
  logical :: tcld, ccld

  tcld = .false.; if (present(testcloud)) tcld = testcloud
  ccld = .false.; if (present(cloud)) ccld = cloud
  sc = 1.0; if (present(tfac)) sc = tfac
  open(newunit=u, file='input.nml', status='replace')
  write(u,'(a)') '&two_stream_scatter_rad_nml'
  write(u,'(a)') ' solar_constant = 0.0, coszen_fixed = 0.5, del_sol = 0.0, sw_optical_depth = ''generic'','
  write(u,'(a)') ' lw_abs_a = 1.0e-4, lw_abs_b = 0.0, lw_abs_c = 0.0, lw_sca_a = 0.0, lw_sca_b = 0.0,'
  write(u,'(a)') ' sw_abs_a = 2.0e-5, sw_abs_b = 0.0, sw_sca_a = 0.0, sw_sca_b = 0.0, sw_sca_c = 0.0, g_asym = 0.0,'
  write(u,'(a)') ' sw_two_stream_closure = ''eddington'', lw_two_stream_closure = ''hemi'','
  write(u,'(a)') ' sw_solver = ''adding'', lw_solver = '''//solver//''','
  write(u,'(a)') ' do_test_cloud = .false., test_cld_p_top = 2.0e3, test_cld_p_bot = 2.0e4,'
  write(u,'(a)') ' test_cld_tau_sw = 0.0, test_cld_tau_lw = 0.0, test_cld_ssa_sw = 0.99, test_cld_ssa_lw = 0.0, test_cld_g_sw = -2.0,'
  write(u,'(a)') ' do_cld_condensation = .false., do_cld_lw_opacity = .false., do_cld_sw_opacity = .false.,'
  write(u,'(a)') ' cld_Q_sw_eff = 0.5, cld_ssa_sw = 0.5, cld_g_sw = 0.1, cld_Q_lw_eff = 0.0018, cld_ssa_lw = 0.4917, cld_g_lw = 0.0124,'
  write(u,'(a)') ' cld_optics_file = '''', cld_optics_species = '''','
  write(u,'(a)') ' n_sw_bands = 1, sw_band_frac = 8*-1.0, sw_abs_a_band = 8*-1.0, sw_sca_a_band = 8*-1.0,'
  write(u,'(a)') ' test_cld_tau_sw_band = 8*-1.0, test_cld_ssa_sw_band = 8*-1.0, test_cld_g_sw_band = 8*-2.0,'
  write(u,'(a)') ' cld_Q_sw_band = 8*-1.0, cld_ssa_sw_band = 8*-1.0, cld_g_sw_band = 8*-2.0,'
  write(u,'(a)') ' n_lw_bands = 1, lw_band_frac = 8*-1.0, lw_abs_a_band = 8*-1.0, lw_sca_a_band = 8*-1.0,'
  write(u,'(a)') ' test_cld_tau_lw_band = 8*-1.0, test_cld_ssa_lw_band = 8*-1.0,'
  write(u,'(a)') ' cld_Q_lw_band = 8*-1.0, cld_ssa_lw_band = 8*-1.0, cld_g_lw_band = 8*-2.0,'
  write(u,'(a)') ' lw_beta_file = '''', lw_alpha_band = 8*0.0, lw_p_ref = 1.0e4,'
  if (tcld) write(u,'(a)') ' do_test_cloud = .true.,'
  if (ccld) then
    write(u,'(a)') ' do_cld_condensation = .true., do_cld_lw_opacity = .true., do_cld_sw_opacity = .true.,'
    write(u,'(a)') ' cld_species = ''MgSiO3'', cld_x_gas = 1.0e-3, cld_f_cond = 0.01, cld_r_part = 2.0e-7,'
    write(u,'(a)') ' cld_Q_lw_eff = 0.43, cld_ssa_lw = 0.98, cld_g_lw = 0.33,'
    if (present(table)) write(u,'(a)') ' cld_optics_file = '''//table//''','
  endif
  if (present(gas)) write(u,'(a)') ' '//gas
  if (present(bands)) write(u,'(a)') ' '//bands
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
  t3(1,1,:) = t*sc; ts = (t(n) + 50.0)*sc
  if (present(iso)) then
    t3 = iso; ts = iso
  endif
  if (present(tsurf)) ts = tsurf
  q3 = 0.0
  lat = 0.; lon = 0.; alb = 0.0; tdt = 0.; axes = (/1,2,3,4/); lonb = 0.; latb = 0.

  call two_stream_scatter_rad_init(1, 1, 1, 1, n, axes, Time, lonb, latb, 60.0)
  call two_stream_scatter_rad(1, 1, 1, 1, Time, lat, lon, ph3, pf3, ts, t3, tdt, swsfc, lwdn, alb, q3)
  call two_stream_scatter_rad_end
  fu = get_diag('flux_lw_up'); fd = get_diag('flux_lw_down')
  res = [tdt(1,1,:), fu(1,1,:), fd(1,1,:)]
  last_ts = ts(1,1)
end subroutine

end program
