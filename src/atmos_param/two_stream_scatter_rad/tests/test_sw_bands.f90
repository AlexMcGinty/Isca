! Unit test of the v1.13 multi-band SW of two_stream_scatter_rad (adding solver), with the real
! module in one column through the FMS stubs. SW on a fixed atmosphere is linear in the incident
! flux, so most checks are exact.
! Usage: test_sw_bands [case]
!   (no argument) the checks below; prints PASS/FAIL, stops with status 1 on any FAIL
!     M1 n_sw_bands = 1 ignores the band arrays: bit-identical to a run without them
!     M2 three bands with the same optics (shares 0.2/0.3/0.5) = one band, to round-off:
!        a) gas + Rayleigh + test cloud with its own g, b) condensate cloud
!     M3 three different bands (gas kappa, Rayleigh, test-cloud tau/ssa/g per band) = the
!        sum of three one-band runs with insolation x share, to round-off; per-band
!        diagnostics (swup_toa_b<k>, swdn_sfc_b<k>, flux_sw_down_b<k>) = those one-band runs
!     M4 the same with the condensate cloud, optics from table rows sw1..sw3
!     M5 table rows sw1..sw3 = the same values in cld_*_sw_band: bit-identical
!     M6 energy closure in every band: reflected + absorbed (tdt_solar_b<k>) + surface = share x ins
!   failure cases, each must stop with status 2 (FATAL), checked by run_tests.sh:
!     sum      shares do not sum to 1
!     centred  n_sw_bands > 1 with sw_solver = 'centred'
!     nbands   n_sw_bands = 9
!     nofrac   a band without sw_band_frac
!     badband  optics-table band 'sw9'
program test_sw_bands
use two_stream_scatter_rad_mod
use diag_manager_mod, only: get_diag
use time_manager_mod, only: time_type
use constants_mod, only: cp_air, grav
implicit none

integer, parameter :: n = 40
real, parameter :: A = 13.43, B = 28665.0, mh = 100.0, S0 = 4000.0, INS = 0.25*S0, ALB = 0.3
real :: ph(n+1), pm(n), tc(n), t(n)
real, allocatable :: r1(:), r2(:), r3(:), rs(:), d1(:), d2(:), d3(:)
integer :: k, nfail, ib
character(len=32) :: arg
character(len=200) :: gas3, tc3, base1(3), base1c(3)
real :: fr(3) = [0.2, 0.3, 0.5]
real :: up_b, sfc_b, abs_b, err
real, allocatable :: f(:,:,:)

ph(1) = 0.0
do k = 2, n+1
  ph(k) = 10.0 * (1.0e5/10.0)**(real(k-2)/real(n-1))
end do
pm = 0.5*(ph(1:n) + ph(2:n+1))
tc = B / (A - log10(pm/1.0e5) - log10(mh))
t = tc - 200.0
t(1:8) = tc(1:8) + 100.0                           ! clear top, cloudy below (condensate cloud)

call write_lines('table.txt', [character(len=80) :: &
  'MgSiO3  0.2  sw   0.5394  2.1165  0.9919   0.6512', &
  'MgSiO3  0.2  lw   5.0000  0.0018  0.4917   0.0124', &
  'MgSiO3  0.2  sw1  0.45    2.6     0.9995   0.62  # band rows', &
  'MgSiO3  0.2  sw2  0.70    1.9     0.999    0.66', &
  'MgSiO3  0.2  sw3  1.50    0.4     0.98     0.55'])

call get_command_argument(1, arg)
if (len_trim(arg) > 0) then
  select case (trim(arg))
  case ('sum');     call run(r1, bands='n_sw_bands = 2, sw_band_frac = 0.5, 0.4,')
  case ('centred'); call run(r1, bands='n_sw_bands = 2, sw_band_frac = 0.5, 0.5,', solver='centred')
  case ('nbands');  call run(r1, bands='n_sw_bands = 9, sw_band_frac = 8*0.125,')
  case ('nofrac');  call run(r1, bands='n_sw_bands = 2, sw_band_frac = 1.0,')
  case ('badband')
    call write_lines('bad.txt', [character(len=80) :: 'MgSiO3 0.2 sw 0.5394 2.1165 0.9919 0.6512', &
         'MgSiO3 0.2 lw 5.0 0.0018 0.4917 0.0124', 'MgSiO3 0.2 sw9 0.5 2.0 0.99 0.6'])
    call run(r1, bands='n_sw_bands = 2, sw_band_frac = 0.5, 0.5,', cloud=.true., table='bad.txt')
  case default
    print *, 'unknown case '//trim(arg); stop 3
  end select
  print *, 'case '//trim(arg)//' did not stop'
  stop 1
endif

nfail = 0
gas3 = 'sw_abs_a = 3.0e-5, sw_sca_a = 2.0e-5, test_cld_tau_sw = 8.0, test_cld_ssa_sw = 0.999, test_cld_g_sw = 0.65,'

! M1
call run(r1, gas=gas3, testcloud=.true.)
call run(r2, gas=gas3, testcloud=.true., bands='n_sw_bands = 1, sw_band_frac = 0.3, sw_abs_a_band = 1.0, '// &
         'sw_sca_a_band = 1.0, test_cld_tau_sw_band = 99.0, cld_Q_sw_band = 5.0,')
call check('M1 n_sw_bands = 1 ignores the band arrays (bit-identical)', all(r1 == r2))

! M2a
call run(r1, gas=gas3, testcloud=.true.)
call run(r2, gas=gas3, testcloud=.true., bands='n_sw_bands = 3, sw_band_frac = 0.2, 0.3, 0.5,')
call check('M2a three identical bands = one band (gas, Rayleigh, test cloud)', close(r1, r2, 1e-12))
! M2b
call run(r1, cloud=.true.)
call run(r2, cloud=.true., bands='n_sw_bands = 3, sw_band_frac = 0.2, 0.3, 0.5,')
call check('M2b three identical bands = one band (condensate cloud)', close(r1, r2, 1e-12))

! M3: three different bands vs the sum of three one-band runs
tc3 = 'n_sw_bands = 3, sw_band_frac = 0.2, 0.3, 0.5, sw_abs_a_band = 1.0e-7, 4.0e-5, 2.0e-3, '// &
      'sw_sca_a_band = 6.0e-5, 1.0e-5, 1.0e-6,'
base1(1) = 'sw_abs_a = 1.0e-7, sw_sca_a = 6.0e-5, test_cld_tau_sw = 10.0, test_cld_ssa_sw = 0.9999, test_cld_g_sw = 0.60,'
base1(2) = 'sw_abs_a = 4.0e-5, sw_sca_a = 1.0e-5, test_cld_tau_sw = 5.0,  test_cld_ssa_sw = 0.999,  test_cld_g_sw = 0.70,'
base1(3) = 'sw_abs_a = 2.0e-3, sw_sca_a = 1.0e-6, test_cld_tau_sw = 1.0,  test_cld_ssa_sw = 0.99,   test_cld_g_sw = 0.80,'
call run(r1, gas=gas3, testcloud=.true., bands=trim(tc3)//' test_cld_tau_sw_band = 10.0, 5.0, 1.0, '// &
         'test_cld_ssa_sw_band = 0.9999, 0.999, 0.99, test_cld_g_sw_band = 0.60, 0.70, 0.80,')
f = get_diag('swup_toa_b2'); up_b = f(1,1,1)
f = get_diag('flux_sw_down_b3'); d3 = f(1,1,:)
rs = 0.0*r1
do ib = 1, 3
  call run(r2, gas=base1(ib), testcloud=.true., scon=S0*fr(ib))
  rs = rs + r2
  if (ib == 2) then
    f = get_diag('swup_toa'); err = abs(f(1,1,1) - up_b)/INS
  endif
  if (ib == 3) then
    f = get_diag('flux_sw_down'); d1 = f(1,1,:)
    f = get_diag('flux_sw_down_direct'); d2 = f(1,1,:)
  endif
enddo
call check('M3 three bands = sum of one-band runs (gas, Rayleigh, test cloud)', close(r1, rs, 1e-12))
call check('M3 band diagnostics = the one-band runs (swup_toa_b2, flux_sw_down_b3)', &
     err < 1e-12 .and. maxval(abs(d3 - (d1 + d2)))/INS < 1e-12)

! M4: condensate cloud, optics from table rows sw1..sw3
base1c(1) = 'sw_abs_a = 1.0e-7, sw_sca_a = 6.0e-5, cld_Q_sw_eff = 2.6, cld_ssa_sw = 0.9995, cld_g_sw = 0.62,'
base1c(2) = 'sw_abs_a = 4.0e-5, sw_sca_a = 1.0e-5, cld_Q_sw_eff = 1.9, cld_ssa_sw = 0.999,  cld_g_sw = 0.66,'
base1c(3) = 'sw_abs_a = 2.0e-3, sw_sca_a = 1.0e-6, cld_Q_sw_eff = 0.4, cld_ssa_sw = 0.98,   cld_g_sw = 0.55,'
call run(r1, cloud=.true., table='table.txt', bands=tc3)
rs = 0.0*r1
do ib = 1, 3
  call run(r2, cloud=.true., gas=base1c(ib), scon=S0*fr(ib), table='')
  rs = rs + r2
enddo
call check('M4 three bands with condensate cloud (table sw1..sw3) = sum of one-band runs', close(r1, rs, 1e-12))

! M5
call run(r2, cloud=.true., table='', bands=trim(tc3)//' cld_Q_sw_band = 2.6, 1.9, 0.4, '// &
         'cld_ssa_sw_band = 0.9995, 0.999, 0.98, cld_g_sw_band = 0.62, 0.66, 0.55,')
call check('M5 table rows sw1..sw3 = cld_*_sw_band namelist values (bit-identical)', all(r1 == r2))

! M6: energy closure per band (cloudy run of M4)
call run(r1, cloud=.true., table='table.txt', bands=tc3)
err = 0.0
do ib = 1, 3
  f = get_diag('swup_toa_b'//achar(48+ib)); up_b = f(1,1,1)
  f = get_diag('swdn_sfc_b'//achar(48+ib)); sfc_b = f(1,1,1)
  f = get_diag('tdt_solar_b'//achar(48+ib))
  abs_b = sum(f(1,1,:)*cp_air*(ph(2:n+1) - ph(1:n))/grav)
  err = max(err, abs(up_b + abs_b + sfc_b - fr(ib)*INS)/INS)
enddo
call check('M6 energy closure in every band (max error / ins < 1e-12)', err < 1e-12)
print '(a,es10.2)', '      max closure error / ins:', err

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

! One column call; res = SW only: [tdt_solar(1:n), net surface SW, flux_sw_up, flux_sw_down,
! flux_sw_down_direct]. Every band variable is reset first (the module keeps namelist values
! between init calls), then the gas, cloud and band settings are applied.
subroutine run(res, gas, bands, testcloud, cloud, table, scon, solver)
  real, allocatable, intent(out) :: res(:)
  character(len=*), intent(in), optional :: gas, bands, table, solver
  logical, intent(in), optional :: testcloud, cloud
  real, intent(in), optional :: scon
  integer :: u, axes(4), k
  type(time_type) :: Time
  real :: ph3(1,1,n+1), pf3(1,1,n), t3(1,1,n), q3(1,1,n), tdt(1,1,n)
  real :: ts(1,1), lat(1,1), lon(1,1), alb(1,1), swsfc(1,1), lwdn(1,1), lonb(2,2), latb(2,2)
  real, allocatable :: fu(:,:,:), fd(:,:,:), fdd(:,:,:), ts3(:,:,:)
  logical :: tcld, ccld
  real :: sval

  tcld = .false.; if (present(testcloud)) tcld = testcloud
  ccld = .false.; if (present(cloud)) ccld = cloud
  open(newunit=u, file='input.nml', status='replace')
  write(u,'(a)') '&two_stream_scatter_rad_nml'
  sval = S0
  if (present(scon)) sval = scon
  write(u,'(a,es14.7,a)') ' solar_constant = ', sval, ','
  write(u,'(a)') ' coszen_fixed = 0.5, del_sol = 0.0, sw_optical_depth = ''generic'','
  write(u,'(a)') ' lw_abs_a = 1.0e-4, lw_abs_b = 0.0, lw_abs_c = 0.0, lw_sca_a = 0.0, lw_sca_b = 0.0,'
  write(u,'(a)') ' sw_abs_a = 2.0e-5, sw_abs_b = 0.0, sw_sca_a = 0.0, sw_sca_b = 0.0, sw_sca_c = 0.0, g_asym = 0.0,'
  write(u,'(a)') ' sw_two_stream_closure = ''eddington'', lw_two_stream_closure = ''hemi'','
  if (present(solver)) then
    write(u,'(a)') ' sw_solver = '''//solver//''', lw_solver = ''dda'','
  else
    write(u,'(a)') ' sw_solver = ''adding'', lw_solver = ''dda'','
  endif
  ! reset everything that persists between init calls
  write(u,'(a)') ' do_test_cloud = .false., test_cld_p_top = 2.0e3, test_cld_p_bot = 2.0e4,'
  write(u,'(a)') ' test_cld_tau_sw = 0.0, test_cld_tau_lw = 0.0, test_cld_ssa_sw = 0.99, test_cld_ssa_lw = 0.0, test_cld_g_sw = -2.0,'
  write(u,'(a)') ' do_cld_condensation = .false., do_cld_lw_opacity = .false., do_cld_sw_opacity = .false.,'
  write(u,'(a)') ' cld_Q_sw_eff = 0.5, cld_ssa_sw = 0.5, cld_g_sw = 0.1, cld_Q_lw_eff = 0.0018, cld_ssa_lw = 0.4917, cld_g_lw = 0.0124,'
  write(u,'(a)') ' cld_optics_file = '''', cld_optics_species = '''','
  write(u,'(a)') ' n_sw_bands = 1, sw_band_frac = 8*-1.0, sw_abs_a_band = 8*-1.0, sw_sca_a_band = 8*-1.0,'
  write(u,'(a)') ' test_cld_tau_sw_band = 8*-1.0, test_cld_ssa_sw_band = 8*-1.0, test_cld_g_sw_band = 8*-2.0,'
  write(u,'(a)') ' cld_Q_sw_band = 8*-1.0, cld_ssa_sw_band = 8*-1.0, cld_g_sw_band = 8*-2.0,'
  if (tcld) write(u,'(a)') ' do_test_cloud = .true.,'
  if (ccld) then
    write(u,'(a)') ' do_cld_condensation = .true., do_cld_lw_opacity = .true., do_cld_sw_opacity = .true.,'
    write(u,'(a)') ' cld_species = ''MgSiO3'', cld_x_gas = 1.0e-3, cld_f_cond = 0.01, cld_r_part = 2.0e-7,'
    write(u,'(a)') ' cld_Q_sw_eff = 2.1165, cld_ssa_sw = 0.9919, cld_g_sw = 0.6512,'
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
  t3(1,1,:) = t; ts = t(n) + 50.0; q3 = 0.0
  lat = 0.; lon = 0.; alb = ALB; tdt = 0.; axes = (/1,2,3,4/); lonb = 0.; latb = 0.

  call two_stream_scatter_rad_init(1, 1, 1, 1, n, axes, Time, lonb, latb, 60.0)
  call two_stream_scatter_rad(1, 1, 1, 1, Time, lat, lon, ph3, pf3, ts, t3, tdt, swsfc, lwdn, alb, q3)
  call two_stream_scatter_rad_end
  ts3 = get_diag('tdt_solar'); fu = get_diag('flux_sw_up'); fd = get_diag('flux_sw_down')
  fdd = get_diag('flux_sw_down_direct')
  res = [ts3(1,1,:), swsfc(1,1), fu(1,1,:), fd(1,1,:), fdd(1,1,:)]
end subroutine

end program
