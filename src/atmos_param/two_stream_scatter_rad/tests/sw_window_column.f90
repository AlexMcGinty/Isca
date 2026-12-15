! Stage A of the two-band SW test: one SW-only call of the real two_stream_scatter_rad
! (FMS stubs) on a fixed column, for one band's optics. SW transfer on a fixed atmosphere
! is linear in the incident flux, so a two-band result is exactly the flux-weighted sum of
! two such calls (done in sw_window_sweep.py).
!
! Column: Isca uneven-sigma grid (as re_column.f90), black LW (T = 1 K, so the LW is
! negligible: sigma*1 K^4 ~ 6e-8 W/m2 against 1000 W/m2 insolation), adding SW solver.
! Gas: grey absorption kappa_v and Rayleigh scattering (g_asym = 0), both uniform per mass,
! so tau = kappa p / g. Optional cloud: do_test_cloud slab between p_top and p_bot with
! total extinction tau_c, single-scattering albedo ssa_c and its own g (test_cld_g_sw).
!
!   ./sw_window_column ps_bar mu0 nlev kappa_v tauR_per_bar tau_c p_top p_bot ssa_c g_c alb_sfc [profile_out]
!     kappa_v in planet units [m2/kg] (tau_v = kappa_v p / g_planet); tauR_per_bar = Rayleigh tau at 1 bar
!     p_top, p_bot in Pa; tau_c = 0 switches the cloud off
! Prints one line (fluxes per unit insolation):
!   albedo  absorbed_above_cloud  absorbed_in_cloud  absorbed_below_cloud  absorbed_surface  closure  p50
!   p50 = pressure [Pa] above which half of the atmospheric absorption happens
! profile_out (optional): p_full [Pa], absorbed per layer / insolation, heating per unit mass / insolation [1/kg]
program sw_window_column
use two_stream_scatter_rad_mod
use time_manager_mod, only: time_type
use constants_mod, only: stefan, cp_air, grav
implicit none

real, parameter :: GRAV_PL = 6.67e-11*2.24*5.972e24/(1.4195*6.371e6)**2   ! as re_column.f90
real, parameter :: INS = 1000.0                                           ! insolation = solar_constant/4
character(len=256) :: arg, fout
integer :: n, k, u
real :: ps, mu0, kv, taur, tauc, ptop, pbot, ssac, gc, alb0
real, allocatable :: sig(:), ph(:), pf(:), dfl(:), fnet(:)
real :: zeta, refl, a_above, a_in, a_below, a_sfc, closure, p50, cum, tot

call get_command_argument(1, arg); read(arg,*) ps
call get_command_argument(2, arg); read(arg,*) mu0
call get_command_argument(3, arg); read(arg,*) n
call get_command_argument(4, arg); read(arg,*) kv
call get_command_argument(5, arg); read(arg,*) taur
call get_command_argument(6, arg); read(arg,*) tauc
call get_command_argument(7, arg); read(arg,*) ptop
call get_command_argument(8, arg); read(arg,*) pbot
call get_command_argument(9, arg); read(arg,*) ssac
call get_command_argument(10, arg); read(arg,*) gc
call get_command_argument(11, arg); read(arg,*) alb0
fout = ''
if (command_argument_count() >= 12) call get_command_argument(12, fout)
ps = ps*1.0e5

! Isca compute_uneven_sigma (surf_res 0.05, exponent 3, scale_heights 10), zero top
allocate(sig(n+1), ph(n+1), pf(n), dfl(n), fnet(n+1))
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

! namelist: tau = coefficient * p / grav (stub g), so rescale kappa to the planet's g
open(newunit=u, file='input.nml', status='replace')
write(u,'(a)') '&two_stream_scatter_rad_nml'
write(u,'(a,es14.6,a,f8.5,a)') ' solar_constant = ', 4.0*INS, ', coszen_fixed = ', mu0, ','
write(u,'(a)') ' del_sol = 0.0, sw_optical_depth = ''generic'','
write(u,'(a)') ' lw_abs_a = 1.0e-3, lw_abs_b = 0.0, lw_abs_c = 0.0, lw_sca_a = 0.0, lw_sca_b = 0.0, lw_sca_c = 0.0,'
write(u,'(a,es14.6,a)') ' sw_abs_a = ', kv*grav/GRAV_PL, ', sw_abs_b = 0.0,'
write(u,'(a,es14.6,a)') ' sw_sca_a = ', taur*grav/1.0e5, ', sw_sca_b = 0.0, sw_sca_c = 0.0, g_asym = 0.0,'
write(u,'(a)') ' sw_two_stream_closure = ''eddington'', lw_two_stream_closure = ''hemi'', do_delta_scaling = .false.,'
write(u,'(a)') ' sw_solver = ''adding'', lw_solver = ''dda'', dt_rad = 0.0,'
if (tauc > 0.0) then
  write(u,'(a,2(es14.6,a))') ' do_test_cloud = .true., test_cld_p_top = ', ptop, ', test_cld_p_bot = ', pbot, ','
  write(u,'(a,es14.6,a,f10.7,a,f8.5,a)') ' test_cld_tau_sw = ', tauc, ', test_cld_tau_lw = 0.0, test_cld_ssa_sw = ', &
       ssac, ', test_cld_ssa_lw = 0.0, test_cld_g_sw = ', gc, ','
end if
write(u,'(a)') '/'
close(u)

call one_call(dfl, fnet)

refl = INS + fnet(1)                      ! net upward TOA = reflected - insolation (LW ~ 0)
a_sfc = -fnet(n+1)
a_above = 0.0; a_in = 0.0; a_below = 0.0
do k = 1, n
  if (tauc > 0.0 .and. pf(k) < ptop) then
    a_above = a_above + dfl(k)
  else if (tauc > 0.0 .and. pf(k) <= pbot) then
    a_in = a_in + dfl(k)
  else if (tauc > 0.0) then
    a_below = a_below + dfl(k)
  else
    a_above = a_above + dfl(k)            ! clear: everything counts as "above"
  end if
end do
closure = refl + a_above + a_in + a_below + a_sfc - INS
tot = sum(dfl); cum = 0.0; p50 = ps
do k = 1, n
  cum = cum + dfl(k)
  if (tot > 0.0 .and. cum >= 0.5*tot) then
    p50 = pf(k); exit
  end if
end do
print '(6es16.8,es14.6)', refl/INS, a_above/INS, a_in/INS, a_below/INS, a_sfc/INS, closure/INS, p50

if (len_trim(fout) > 0) then
  open(newunit=u, file=trim(fout), status='replace')
  write(u,'(a)') '# p_full [Pa], absorbed in layer / ins, heating per unit mass / ins [1/kg]'
  do k = 1, n
    write(u,'(3es18.10)') pf(k), dfl(k)/INS, dfl(k)/INS*grav/(ph(k+1)-ph(k))
  end do
  close(u)
end if

contains

subroutine one_call(dfl_out, fnet_out)
  ! one SW-only call; dfl_out(k) = SW absorbed in layer k [W/m2]; fnet_out = net upward flux
  real, intent(out) :: dfl_out(:), fnet_out(:)
  type(time_type) :: Time
  integer :: axes(4), kk
  real :: ph3(1,1,n+1), pf3(1,1,n), t3(1,1,n), q3(1,1,n), tdt(1,1,n)
  real :: ts3(1,1), lat(1,1), lon(1,1), alb(1,1), swsfc(1,1), lwdn(1,1), lonb(2,2), latb(2,2)
  axes = (/1,2,3,4/); lonb = 0.; latb = 0.
  call two_stream_scatter_rad_init(1, 1, 1, 1, n, axes, Time, lonb, latb, 60.0)
  ph3(1,1,:) = ph; pf3(1,1,:) = pf; t3 = 1.0; ts3 = 1.0; q3 = 0.0; tdt = 0.0
  lat = 0.; lon = 0.; alb = alb0
  call two_stream_scatter_rad(1, 1, 1, 1, Time, lat, lon, ph3, pf3, ts3, t3, tdt, swsfc, lwdn, alb, q3)
  call two_stream_scatter_rad_end
  do kk = 1, n
    dfl_out(kk) = tdt(1,1,kk)*cp_air*(ph(kk+1)-ph(kk))/grav
  end do
  fnet_out(n+1) = stefan*ts3(1,1)**4 - lwdn(1,1) - swsfc(1,1)
  do kk = n, 1, -1
    fnet_out(kk) = fnet_out(kk+1) - dfl_out(kk)
  end do
end subroutine

end program
