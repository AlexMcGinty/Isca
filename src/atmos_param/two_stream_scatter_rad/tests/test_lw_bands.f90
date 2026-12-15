! Unit test of the v1.14 multi-band ("picket fence") LW of two_stream_scatter_rad (DDA and Toon89),
! with the real module in one column through the FMS stubs. SW is switched off (solar_constant = 0).
! Usage: test_lw_bands [case]
!   (no argument) the checks below; prints PASS/FAIL, stops with status 1 on any FAIL
!     L1 n_lw_bands = 1 ignores the band arrays: bit-identical to a run without them
!     L2 two bands with the same optics (Planck shares 0.3/0.7) = one band, to round-off
!        (gas + LW-scattering test cloud; condensate cloud), DDA and Toon89
!     L3 two different bands (kappa_1, kappa_2 = 300 kappa_1) = the sum of two one-band runs whose
!        temperatures (air and surface) are scaled by share**(1/4), so pi B is scaled by the share;
!        per-band OLR diagnostics = those one-band runs. DDA and Toon89
!     L4 isothermal column (T = Ts), picket fence with a thin and a thick band: up flux = sigma T^4 everywhere
!     L5 optics-table rows lw1, lw2 = the same values in cld_*_lw_band (bit-identical)
!   failure cases, each must stop with status 2 (FATAL), checked by run_tests.sh:
!     lwsum      shares do not sum to 1
!     lwcentred  n_lw_bands > 1 with lw_solver = 'centred'
!     lwnofrac   a band without lw_band_frac
program test_lw_bands
use two_stream_scatter_rad_mod
use diag_manager_mod, only: get_diag
use time_manager_mod, only: time_type
use constants_mod, only: stefan
implicit none

integer, parameter :: n = 40
real, parameter :: A = 13.43, B = 28665.0, mh = 100.0
real :: ph(n+1), pm(n), tc(n), t(n), fr(2) = [0.3, 0.7]
real, allocatable :: r1(:), r2(:), rs(:)
real, allocatable :: f(:,:,:)
integer :: k, nfail, ib, isol
real :: err, olr_b
character(len=32) :: arg
character(len=8) :: solv(2) = ['dda     ', 'toon89  ']
character(len=200) :: gas, two

ph(1) = 0.0
do k = 2, n+1
  ph(k) = 10.0 * (1.0e5/10.0)**(real(k-2)/real(n-1))
end do
pm = 0.5*(ph(1:n) + ph(2:n+1))
tc = B / (A - log10(pm/1.0e5) - log10(mh))
t = 1400.0 + 1200.0*(pm/1.0e5)**0.3                 ! warm deep, cool top
t(25:40) = tc(25:40) - 150.0                         ! condensate cloud in the lower half

call write_lines('table.txt', [character(len=80) :: &
  'MgSiO3  0.2  sw   0.5394  2.1165  0.9919   0.6512', &
  'MgSiO3  0.2  lw   5.0000  0.0018  0.4917   0.0124', &
  'MgSiO3  0.2  lw1  8.0     0.004   0.30     0.02', &
  'MgSiO3  0.2  lw2  2.5     0.20    0.85     0.15'])

call get_command_argument(1, arg)
if (len_trim(arg) > 0) then
  select case (trim(arg))
  case ('lwsum');     call run(r1, 'dda', bands='n_lw_bands = 2, lw_band_frac = 0.5, 0.4,')
  case ('lwcentred'); call run(r1, 'centred', bands='n_lw_bands = 2, lw_band_frac = 0.5, 0.5,')
  case ('lwnofrac');  call run(r1, 'dda', bands='n_lw_bands = 2, lw_band_frac = 1.0,')
  case default
    print *, 'unknown case '//trim(arg); stop 3
  end select
  print *, 'case '//trim(arg)//' did not stop'
  stop 1
endif

nfail = 0
gas = 'lw_abs_a = 2.0e-4, lw_sca_a = 0.0, test_cld_tau_lw = 3.0, test_cld_ssa_lw = 0.6,'

do isol = 1, 2
  ! L1
  call run(r1, solv(isol), gas=gas, testcloud=.true.)
  call run(r2, solv(isol), gas=gas, testcloud=.true., bands='n_lw_bands = 1, lw_band_frac = 0.4, '// &
           'lw_abs_a_band = 1.0, lw_sca_a_band = 1.0, test_cld_tau_lw_band = 99.0, cld_Q_lw_band = 5.0,')
  call check('L1 '//trim(solv(isol))//': n_lw_bands = 1 ignores the band arrays (bit-identical)', all(r1 == r2))

  ! L2
  call run(r2, solv(isol), gas=gas, testcloud=.true., bands='n_lw_bands = 2, lw_band_frac = 0.3, 0.7,')
  call check('L2 '//trim(solv(isol))//': two identical bands = one band (gas + scattering test cloud)', &
             close(r1, r2, 1e-12))
  call run(r1, solv(isol), cloud=.true.)
  call run(r2, solv(isol), cloud=.true., bands='n_lw_bands = 2, lw_band_frac = 0.3, 0.7,')
  call check('L2 '//trim(solv(isol))//': two identical bands = one band (condensate cloud)', close(r1, r2, 1e-12))

  ! L3: picket fence vs two one-band runs with T scaled by share**(1/4)
  two = 'n_lw_bands = 2, lw_band_frac = 0.3, 0.7, lw_abs_a_band = 1.0e-4, 3.0e-2, '// &
        'test_cld_tau_lw_band = 2.0, 0.5, test_cld_ssa_lw_band = 0.6, 0.3,'
  call run(r1, solv(isol), gas=gas, testcloud=.true., bands=two)
  f = get_diag('olr_b2'); olr_b = f(1,1,1)
  rs = 0.0*r1; err = 0.0
  do ib = 1, 2
    if (ib == 1) then
      call run(r2, solv(isol), testcloud=.true., tfac=fr(1)**0.25, &
               gas='lw_abs_a = 1.0e-4, test_cld_tau_lw = 2.0, test_cld_ssa_lw = 0.6,')
    else
      call run(r2, solv(isol), testcloud=.true., tfac=fr(2)**0.25, &
               gas='lw_abs_a = 3.0e-2, test_cld_tau_lw = 0.5, test_cld_ssa_lw = 0.3,')
      f = get_diag('olr'); err = abs(f(1,1,1) - olr_b)/f(1,1,1)
    endif
    rs = rs + r2
  enddo
  call check('L3 '//trim(solv(isol))//': picket fence = sum of one-band runs with pi B x share', &
             close(r1(n+1:), rs(n+1:), 1e-11))
  call check('L3 '//trim(solv(isol))//': olr_b2 = the one-band run', err < 1e-11)
enddo

! L4: isothermal picket fence
call run(r1, 'dda', gas='lw_abs_a = 1.0e-4,', iso=2000.0, &
         bands='n_lw_bands = 2, lw_band_frac = 0.3, 0.7, lw_abs_a_band = 1.0e-5, 1.0e-2,')
f = get_diag('flux_lw_up')
err = maxval(abs(f(1,1,:)/(stefan*2000.0**4) - 1.0))
call check('L4 isothermal picket fence (one thin, one thick band): up = sigma T^4 at every level', err < 1e-10)
print '(a,es10.2)', '      max |flux / sigma T^4 - 1|:', err

! L5
call run(r1, 'dda', cloud=.true., table='table.txt', bands='n_lw_bands = 2, lw_band_frac = 0.3, 0.7,')
call run(r2, 'dda', cloud=.true., table='', bands='n_lw_bands = 2, lw_band_frac = 0.3, 0.7, '// &
         'cld_Q_lw_band = 0.004, 0.20, cld_ssa_lw_band = 0.30, 0.85, cld_g_lw_band = 0.02, 0.15,')
call check('L5 table rows lw1, lw2 = cld_*_lw_band namelist values (bit-identical)', all(r1 == r2))

if (nfail > 0) then
  print '(i0,a)', nfail, ' FAIL'
  stop 1
endif
print '(a)', 'all PASS'

contains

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
subroutine run(res, solver, gas, bands, testcloud, cloud, table, tfac, iso)
  real, allocatable, intent(out) :: res(:)
  character(len=*), intent(in) :: solver
  character(len=*), intent(in), optional :: gas, bands, table
  logical, intent(in), optional :: testcloud, cloud
  real, intent(in), optional :: tfac, iso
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
  q3 = 0.0
  lat = 0.; lon = 0.; alb = 0.0; tdt = 0.; axes = (/1,2,3,4/); lonb = 0.; latb = 0.

  call two_stream_scatter_rad_init(1, 1, 1, 1, n, axes, Time, lonb, latb, 60.0)
  call two_stream_scatter_rad(1, 1, 1, 1, Time, lat, lon, ph3, pf3, ts, t3, tdt, swsfc, lwdn, alb, q3)
  call two_stream_scatter_rad_end
  fu = get_diag('flux_lw_up'); fd = get_diag('flux_lw_down')
  res = [tdt(1,1,:), fu(1,1,:), fd(1,1,:)]
end subroutine

end program
