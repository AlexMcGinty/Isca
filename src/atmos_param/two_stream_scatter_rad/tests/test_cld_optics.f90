! Unit test of the v1.11 cloud-optics table (cld_optics_file) of two_stream_scatter_rad,
! with the real module in one cloudy column through the FMS stubs (SW adding + LW dda).
! Usage: test_cld_optics [case]
!   (no argument) the checks below; prints PASS/FAIL, stops with status 1 on any FAIL
!     O1 table run, MgSiO3 r = 0.2 um, is bit-identical (tdt, surface fluxes, cld_tau_sw/lw)
!        to a run with the same Q, ssa, g typed into the namelist
!     O2 the same for r = 1 um (the other radius in the table)
!     O3 species match is case-insensitive ('mgsio3'), comments, blank lines and rows of
!        other species are skipped, and r = 0.2000001 um matches 0.2 um (cld_optics_rtol)
!     O4 empty cld_optics_file uses the namelist values (cloud tau_sw scales with cld_Q_sw_eff)
!     O5 v1.12.1 cld_optics_species: cld_species = 'MgSiO3_steam_x' with cld_optics_species =
!        'MgSiO3' is bit-identical to the MgSiO3 table run
!   failure cases, each must stop with status 2 (FATAL), checked by run_tests.sh:
!     missing_r     radius not in the table (0.5 um)
!     missing_sp    species not in the table
!     missing_band  only an sw row for the radius
!     dup           two sw rows for the radius
!     badline       a row with too few columns
!     badband       band 'vis'
!     nofile        file does not exist
program test_cld_optics
use two_stream_scatter_rad_mod
use diag_manager_mod, only: get_diag
use time_manager_mod, only: time_type
implicit none

integer, parameter :: n = 40
real, parameter :: A = 13.43, B = 28665.0, mh = 100.0
real :: ph(n+1), pm(n), tc(n), t(n)
real, allocatable :: r1(:), r2(:)
integer :: k, nfail
character(len=32) :: arg

ph(1) = 0.0
do k = 2, n+1
  ph(k) = 10.0 * (1.0e5/10.0)**(real(k-2)/real(n-1))
end do
pm = 0.5*(ph(1:n) + ph(2:n+1))
tc = B / (A - log10(pm/1.0e5) - log10(mh))
t = tc - 200.0
t(1:8) = tc(1:8) + 100.0                           ! clear top, cloudy below

call write_table('table.txt')
call get_command_argument(1, arg)
if (len_trim(arg) > 0) then
  select case (trim(arg))
  case ('missing_r');    call run('MgSiO3', 0.5e-6, 'table.txt', r1)
  case ('missing_sp');   call run('Al2O3', 0.2e-6, 'table.txt', r1)
  case ('missing_band')
    call write_lines('bad.txt', [character(len=80) :: 'MgSiO3 0.2 sw 0.5394 2.1165 0.9919 0.6512'])
    call run('MgSiO3', 0.2e-6, 'bad.txt', r1)
  case ('dup')
    call write_lines('bad.txt', [character(len=80) :: 'MgSiO3 0.2 sw 0.5394 2.1165 0.9919 0.6512', &
         'MgSiO3 0.2 sw 0.6000 2.0000 0.9900 0.6000', 'MgSiO3 0.2 lw 5.0000 0.0018 0.4917 0.0124'])
    call run('MgSiO3', 0.2e-6, 'bad.txt', r1)
  case ('badline')
    call write_lines('bad.txt', [character(len=80) :: 'MgSiO3 0.2 sw 0.5394 2.1165'])
    call run('MgSiO3', 0.2e-6, 'bad.txt', r1)
  case ('badband')
    call write_lines('bad.txt', [character(len=80) :: 'MgSiO3 0.2 vis 0.5394 2.1165 0.9919 0.6512'])
    call run('MgSiO3', 0.2e-6, 'bad.txt', r1)
  case ('nofile');       call run('MgSiO3', 0.2e-6, 'no_such_table.txt', r1)
  case default
    print *, 'unknown case '//trim(arg); stop 3
  end select
  print *, 'case '//trim(arg)//' did not stop'
  stop 1
endif

nfail = 0
! O1
call run('MgSiO3', 0.2e-6, 'table.txt', r1)
call run('MgSiO3', 0.2e-6, '', r2, q=[2.1165, 0.9919, 0.6512, 0.0018, 0.4917, 0.0124])
call check('O1 table = namelist, r = 0.2 um', all(r1 == r2) .and. maxval(r1(n+3:)) > 0.0)
! O2
call run('MgSiO3', 1.0e-6, 'table.txt', r1)
call run('MgSiO3', 1.0e-6, '', r2, q=[2.8904, 0.9651, 0.7965, 0.4302, 0.9839, 0.3300])
call check('O2 table = namelist, r = 1 um', all(r1 == r2))
! O3
call run('mgsio3', 0.2000001e-6, 'table.txt', r1)
call run('MgSiO3', 0.2000001e-6, '', r2, q=[2.1165, 0.9919, 0.6512, 0.0018, 0.4917, 0.0124])
call check('O3 case, comments, other species, radius tolerance', all(r1 == r2))
! O4: with no table the namelist placeholders are used: cloud tau_sw scales with Q_sw
call run('MgSiO3', 0.2e-6, '', r1)
call run('MgSiO3', 0.2e-6, 'table.txt', r2)
call check('O4 no table: namelist Q used (tau_sw ratio = 0.5 / 2.1165)', &
     maxval(abs(r1(n+3:2*n+2) * 2.1165 - r2(n+3:2*n+2) * 0.5)) <= 1e-12 * maxval(r2(n+3:2*n+2)) &
     .and. any(r1 /= r2))

! O5
call run('MgSiO3', 0.2e-6, 'table.txt', r1)
call run('MgSiO3_steam_x', 0.2e-6, 'table.txt', r2, osp='MgSiO3')
call check('O5 cld_optics_species selects the optics rows', all(r1 == r2))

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

subroutine write_table(fname)
  character(len=*), intent(in) :: fname
  call write_lines(fname, [character(len=80) :: &
    '# species  r_um  band  lambda_um  Q_ext  w0  g   Q_sca  Q_abs', &
    '', &
    'Dummy   0.2  sw  0.5394  1.0000  0.50     0.10  # another species: skipped', &
    'Dummy   0.2  lw  5.0000  1.0000  0.50     0.10', &
    'MgSiO3  0.2  sw  0.5394  2.1165  0.9919   0.6512  2.0994  0.0171', &
    'MgSiO3  0.2  lw  5.0000  0.0018  0.4917   0.0124  0.0009  0.0009', &
    'MgSiO3  1.0  sw  0.5394  2.8904  0.9651   0.7965  2.7896  0.1008', &
    'MgSiO3  1.0  lw  5.0000  0.4302  0.9839   0.3300  0.4233  0.0069'])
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

! One column call; res = [tdt(1:n), swsfc, lwdn, cld_tau_sw(1:n), cld_tau_lw(1:n)].
! q = [Q_sw, ssa_sw, g_sw, Q_lw, ssa_lw, g_lw] typed into the namelist (else placeholders,
! which the table must override).
subroutine run(species, r_part, table, res, q, osp)
  character(len=*), intent(in) :: species, table
  real, intent(in) :: r_part
  real, allocatable, intent(out) :: res(:)
  real, intent(in), optional :: q(6)
  character(len=*), intent(in), optional :: osp
  real :: qq(6)
  integer :: u, axes(4), k
  type(time_type) :: Time
  real :: ph3(1,1,n+1), pf3(1,1,n), t3(1,1,n), q3(1,1,n), tdt(1,1,n)
  real :: ts(1,1), lat(1,1), lon(1,1), alb(1,1), swsfc(1,1), lwdn(1,1), lonb(2,2), latb(2,2)
  real, allocatable :: f(:,:,:), g(:,:,:)

  qq = [0.5, 0.5, 0.1, 0.5, 0.5, 0.1]
  if (present(q)) qq = q
  open(newunit=u, file='input.nml', status='replace')
  write(u,'(a)') '&two_stream_scatter_rad_nml'
  write(u,'(a)') ' solar_constant = 4000.0, coszen_fixed = 0.5, del_sol = 0.0, sw_optical_depth = ''generic'','
  write(u,'(a)') ' lw_abs_a = 1.0e-4, lw_abs_b = 0.0, lw_abs_c = 0.0, lw_sca_a = 0.0, lw_sca_b = 0.0,'
  write(u,'(a)') ' sw_abs_a = 2.0e-5, sw_abs_b = 0.0, sw_sca_a = 0.0, sw_sca_b = 0.0, g_asym = 0.0,'
  write(u,'(a)') ' sw_two_stream_closure = ''eddington'', lw_two_stream_closure = ''hemi'','
  write(u,'(a)') ' sw_solver = ''adding'', lw_solver = ''dda'','
  write(u,'(a)') ' do_cld_condensation = .true., do_cld_lw_opacity = .true., do_cld_sw_opacity = .true.,'
  write(u,'(a)') ' cld_species = '''//species//''', cld_x_gas = 1.0e-3, cld_f_cond = 0.01,'
  write(u,'(a,es14.7,a)') ' cld_r_part = ', r_part, ','
  write(u,'(a,6(es14.7,a))') ' cld_Q_sw_eff = ', qq(1), ', cld_ssa_sw = ', qq(2), ', cld_g_sw = ', qq(3), &
       ', cld_Q_lw_eff = ', qq(4), ', cld_ssa_lw = ', qq(5), ', cld_g_lw = ', qq(6), ','
  write(u,'(a)') ' cld_optics_file = '''//table//''','
  if (present(osp)) then
    write(u,'(a)') ' cld_optics_species = '''//osp//''','
  else
    write(u,'(a)') ' cld_optics_species = '''','
  endif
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
  f = get_diag('cld_tau_sw'); g = get_diag('cld_tau_lw')
  res = [tdt(1,1,:), swsfc(1,1), lwdn(1,1), f(1,1,:), g(1,1,:)]
end subroutine

end program
