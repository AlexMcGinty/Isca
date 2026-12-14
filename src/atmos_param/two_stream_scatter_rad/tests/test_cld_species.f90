! Unit test of the v1.12 condensate-species table (cld_species_file) of two_stream_scatter_rad,
! with the real module in one cloudy column through the FMS stubs (SW adding + LW dda).
! Usage: test_cld_species [case]
!   (no argument) the checks below; prints PASS/FAIL, stops with status 1 on any FAIL
!     S1 SiO2 from the table is bit-identical (tdt, surface fluxes, cld_tcond, cld_flag,
!        cld_tau_sw/lw) to the same six values typed into the namelist
!     S2 cld_tcond = cld_B / (cld_A - cld_p_coeff log10 P - cld_mh_coeff log10 mh) with the
!        table's Mg2SiO4 row (p_coeff 1.2, mh_coeff 1.4), at cld_mh = 100, to round-off
!     S3 case-insensitive species ('mg2sio4'), comments, blank lines and trailing notes skipped
!     S4 species and optics tables together = all values in the namelist
!     S5 the table overrides the namelist (namelist MgSiO3 curve, table SiO2: cld_tcond differs)
!   failure cases, each must stop with status 2 (FATAL), checked by run_tests.sh:
!     missing_sp  species not in the file     dup      species listed twice
!     badline     a row with too few columns  nofile   file does not exist
program test_cld_species
use two_stream_scatter_rad_mod
use diag_manager_mod, only: get_diag
use time_manager_mod, only: time_type
implicit none

integer, parameter :: n = 40
real :: ph(n+1), pm(n), t(n)
real, allocatable :: r1(:), r2(:), tc(:)
real, parameter :: sio2(6) = [13.168, 28265.0, 1.0, 1.0, 2648.0, 60.0]
integer :: k, nfail
character(len=32) :: arg
real :: e

ph(1) = 0.0
do k = 2, n+1
  ph(k) = 10.0 * (1.0e5/10.0)**(real(k-2)/real(n-1))
end do
pm = 0.5*(ph(1:n) + ph(2:n+1))
do k = 1, n                                       ! cloudy below ~1 hPa for every curve here
  t(k) = merge(2600.0, 1500.0, pm(k) < 100.0)
end do

call write_lines('species.txt', [character(len=120) :: &
  '# species  cld_A  cld_B  p_coeff  mh_coeff  rho_part  mu_gas  source', &
  '', &
  'MgSiO3      13.43    28665    1        1         3192      100.4    Visscher et al. 2010 (Virga)', &
  'SiO2        13.168   28265    1        1         2648      60.0     PLACEHOLDER (Virga)  # comment', &
  'Mg2SiO4     14.88    32488    1.2      1.4       3214      140.7    Visscher et al. 2010 (Virga)'])
call write_lines('optics.txt', [character(len=120) :: &
  'SiO2    0.2  sw  0.5394  1.6238  0.9930  0.6649', &
  'SiO2    0.2  lw  5.0000  0.0013  0.4991  0.0120'])

call get_command_argument(1, arg)
if (len_trim(arg) > 0) then
  select case (trim(arg))
  case ('missing_sp'); call run('Al2O3', 'species.txt', '', r1)
  case ('dup')
    call write_lines('bad.txt', [character(len=80) :: 'SiO2 13.168 28265 1 1 2648 60.0', &
                                                      'SiO2 13.360 28265 1 1 2648 60.0'])
    call run('SiO2', 'bad.txt', '', r1)
  case ('badline')
    call write_lines('bad.txt', [character(len=80) :: 'SiO2 13.168 28265 1 1'])
    call run('SiO2', 'bad.txt', '', r1)
  case ('nofile');     call run('SiO2', 'no_such_file.txt', '', r1)
  case default
    print *, 'unknown case '//trim(arg); stop 3
  end select
  print *, 'case '//trim(arg)//' did not stop'
  stop 1
endif

nfail = 0
! S1
call run('SiO2', 'species.txt', '', r1)
call run('SiO2', '', '', r2, sp=sio2)
call check('S1 species table = namelist (SiO2)', all(r1 == r2) .and. maxval(r1(4*n+3:5*n+2)) > 0.0)
! S2
call run('Mg2SiO4', 'species.txt', '', r1, tcond=tc)
e = maxval(abs(tc - 32488.0 / (14.88 - 1.2*log10(pm/1.0e5) - 1.4*log10(100.0))) / tc)
print '(a,es10.3)', '      max relative Tcond error ', e
call check('S2 cld_tcond = Mg2SiO4 curve from the table', e < 1e-12)
! S3
call run('mg2sio4', 'species.txt', '', r2)
call check('S3 case-insensitive species, comments and notes skipped', all(r1 == r2))
! S4
call run('SiO2', 'species.txt', 'optics.txt', r1)
call run('SiO2', '', '', r2, sp=sio2, q=[1.6238, 0.9930, 0.6649, 0.0013, 0.4991, 0.0120])
call check('S4 species + optics tables = namelist', all(r1 == r2))
! S5
call run('SiO2', '', '', r1, sp=[13.43, 28665.0, 1.0, 1.0, 3192.0, 100.4], tcond=tc)   ! namelist: MgSiO3
call run('SiO2', 'species.txt', '', r2)
call check('S5 table overrides the namelist curve', any(r1 /= r2) .and. &
     abs(tc(n) - 28665.0/(13.43 - log10(pm(n)/1.0e5) - 2.0)) < 1e-9*tc(n))

if (nfail > 0) then
  print '(i0,a)', nfail, ' FAIL'
  stop 1
endif
print '(a)', 'all PASS'

contains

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

! res = [tdt(1:n), swsfc, lwdn, cld_tcond(1:n), cld_flag(1:n), cld_tau_sw(1:n), cld_tau_lw(1:n)]
! sp = [cld_A, cld_B, p_coeff, mh_coeff, rho_part, mu_gas] typed into the namelist (else the
! module defaults); q = [Q_sw, ssa_sw, g_sw, Q_lw, ssa_lw, g_lw] (else fixed values)
subroutine run(species, spfile, opfile, res, sp, q, tcond)
  character(len=*), intent(in) :: species, spfile, opfile
  real, allocatable, intent(out) :: res(:)
  real, intent(in), optional :: sp(6), q(6)
  real, allocatable, intent(out), optional :: tcond(:)
  real :: qq(6)
  integer :: u, axes(4), k
  type(time_type) :: Time
  real :: ph3(1,1,n+1), pf3(1,1,n), t3(1,1,n), q3(1,1,n), tdt(1,1,n)
  real :: ts(1,1), lat(1,1), lon(1,1), alb(1,1), swsfc(1,1), lwdn(1,1), lonb(2,2), latb(2,2)
  real, allocatable :: f1(:,:,:), f2(:,:,:), f3(:,:,:), f4(:,:,:)

  qq = [2.0, 0.99, 0.6, 0.01, 0.3, 0.05]
  if (present(q)) qq = q
  open(newunit=u, file='input.nml', status='replace')
  write(u,'(a)') '&two_stream_scatter_rad_nml'
  write(u,'(a)') ' solar_constant = 4000.0, coszen_fixed = 0.5, del_sol = 0.0, sw_optical_depth = ''generic'','
  write(u,'(a)') ' lw_abs_a = 1.0e-4, lw_abs_b = 0.0, lw_abs_c = 0.0, lw_sca_a = 0.0, lw_sca_b = 0.0,'
  write(u,'(a)') ' sw_abs_a = 2.0e-5, sw_abs_b = 0.0, sw_sca_a = 0.0, sw_sca_b = 0.0, g_asym = 0.0,'
  write(u,'(a)') ' sw_two_stream_closure = ''eddington'', lw_two_stream_closure = ''hemi'','
  write(u,'(a)') ' sw_solver = ''adding'', lw_solver = ''dda'','
  write(u,'(a)') ' do_cld_condensation = .true., do_cld_lw_opacity = .true., do_cld_sw_opacity = .true.,'
  write(u,'(a)') ' cld_species = '''//species//''', cld_x_gas = 1.0e-3, cld_f_cond = 0.01, cld_mh = 100.0,'
  write(u,'(a)') ' cld_r_part = 2.0e-7,'
  if (present(sp)) write(u,'(a,6(es16.9,a))') ' cld_A = ', sp(1), ', cld_B = ', sp(2), ', cld_p_coeff = ', &
       sp(3), ', cld_mh_coeff = ', sp(4), ', cld_rho_part = ', sp(5), ', cld_mu_gas = ', sp(6), ','
  write(u,'(a,6(es16.9,a))') ' cld_Q_sw_eff = ', qq(1), ', cld_ssa_sw = ', qq(2), ', cld_g_sw = ', qq(3), &
       ', cld_Q_lw_eff = ', qq(4), ', cld_ssa_lw = ', qq(5), ', cld_g_lw = ', qq(6), ','
  write(u,'(a)') ' cld_species_file = '''//spfile//''', cld_optics_file = '''//opfile//''','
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
  lat = 0.; lon = 0.; alb = 0.0; tdt = 0.; axes = (/1,2,3,4/); lonb = 0.; latb = 0.

  call two_stream_scatter_rad_init(1, 1, 1, 1, n, axes, Time, lonb, latb, 60.0)
  call two_stream_scatter_rad(1, 1, 1, 1, Time, lat, lon, ph3, pf3, ts, t3, tdt, swsfc, lwdn, alb, q3)
  call two_stream_scatter_rad_end
  f1 = get_diag('cld_tcond'); f2 = get_diag('cld_flag')
  f3 = get_diag('cld_tau_sw'); f4 = get_diag('cld_tau_lw')
  res = [tdt(1,1,:), swsfc(1,1), lwdn(1,1), f1(1,1,:), f2(1,1,:), f3(1,1,:), f4(1,1,:)]
  if (present(tcond)) tcond = f1(1,1,:)
end subroutine

end program
