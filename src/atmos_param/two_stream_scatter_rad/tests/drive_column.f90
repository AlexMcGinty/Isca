! Column driver for two_stream_scatter_rad v1.7 (with FMS stubs).
! Fluxes are rebuilt from tdt and the surface outputs:
!   F_net(n+1) = sigma Ts^4 - lwdn_sfc - swnet_sfc,  F_net(k) = F_net(k+1) - tdt cp dp/g
program drive_column
use two_stream_scatter_rad_mod
use time_manager_mod, only: time_type
use constants_mod, only: stefan, cp_air, grav
implicit none

integer, parameter :: n0 = 40
real :: ph0(n0+1), t0(n0), q0(n0)
real, allocatable :: fc(:), f(:)
integer :: k, ncl(3), m
real :: dtau_cld

! ---- base column: p_half(1) = 0, log-spaced 10 Pa .. 10 bar
ph0(1) = 0.0
do k = 2, n0+1
  ph0(k) = 10.0 * (1.0e6/10.0)**(real(k-2)/real(n0-1))
end do
do k = 1, n0
  t0(k) = 1200.0 + 1300.0*(0.5*(ph0(k)+ph0(k+1))/1.0e6)**0.25
end do

! ---- Test A: clear sky (q = 0), centred vs new solvers
q0 = 0.0
print '(a)', '=== A. clear sky, omega = 0 (SW abs only, alb = 0.3)'
call compare('A_sw', ph0, t0, q0, sw_only=.true.)
call compare('A_lw', ph0, t0, q0, sw_only=.false.)

! ---- Test B: thick cloud deck, 3 layers near 0.1 bar, each with Delta tau = dtau_cld
ncl = (/22, 23, 24/)
do m = 1, 2
  dtau_cld = merge(3.0, 30.0, m == 1)
  q0 = 0.0
  do k = 1, 3
    q0(ncl(k)) = dtau_cld * grav / (ph0(ncl(k)+1) - ph0(ncl(k)))   ! b = 1 m2/kg per unit q
  end do
  print '(a,f5.1,a,f6.3,a)', '=== B. cloud deck: 3 layers x Delta tau = ', dtau_cld, ' around p = ', ph0(ncl(2))/1e5, ' bar'
  call compare('B_sw', ph0, t0, q0, sw_only=.true.)
  call compare('B_lw', ph0, t0, q0, sw_only=.false.)
end do

contains

subroutine compare(tag, ph, t, q, sw_only)
  character(len=*), intent(in) :: tag
  real, intent(in) :: ph(:), t(:), q(:)
  logical, intent(in) :: sw_only
  character(len=8) :: s_new(2), s
  real, allocatable :: fref(:), fcoarse(:), phr(:), tr(:), qr(:)
  integer :: idx(size(ph)), is, nsub
  nsub = 64
  call refine(ph, t, q, nsub, phr, tr, qr, idx)
  if (sw_only) then
    s_new = (/'centred ', 'adding  '/)
  else
    s_new = (/'centred ', 'dda     '/)
  end if
  print '(a)', '   solver     F_toa      F(cld top) F(cld bot) F_sfc   | error vs own 64x-refined run, % of |F_toa|: toa, top, bot, max'
  do is = 1, merge(2, 3, sw_only)
    if (is <= 2) then
      s = s_new(is)
    else
      s = 'toon89  '
    end if
    call run(s, sw_only, ph, t, q, fcoarse)
    call run(s, sw_only, phr, tr, qr, fref)
    fref = fref(idx)
    print '(3x,a8,4f11.1,a,4f10.2)', s, fcoarse(1), fcoarse(22), fcoarse(25), fcoarse(size(ph)), ' |', &
         100*(fcoarse(1)-fref(1))/abs(fref(1)), 100*(fcoarse(22)-fref(22))/abs(fref(1)), 100*(fcoarse(25)-fref(25))/abs(fref(1)), 100*maxval(abs(fcoarse-fref))/abs(fref(1))
  end do
end subroutine

subroutine refine(ph, t, q, nsub, phr, tr, qr, idx)
  ! split every layer with q > 0 into nsub sublayers (linear in p); q unchanged (per-mass extinction)
  real, intent(in) :: ph(:), t(:), q(:)
  integer, intent(in) :: nsub
  real, allocatable, intent(out) :: phr(:), tr(:), qr(:)
  integer, intent(out) :: idx(:)
  integer :: k, j, nn, c
  real :: pf
  nn = 0
  do k = 1, size(t)
    nn = nn + merge(nsub, 1, q(k) > 0.0)
  end do
  allocate(phr(nn+1), tr(nn), qr(nn))
  c = 1
  phr(1) = ph(1); idx(1) = 1
  do k = 1, size(t)
    if (q(k) > 0.0) then
      do j = 1, nsub
        phr(c+1) = ph(k) + (ph(k+1)-ph(k))*real(j)/real(nsub)
        pf = 0.5*(phr(c)+phr(c+1))
        tr(c) = tinterp(pf, ph, t)
        qr(c) = q(k)
        c = c + 1
      end do
    else
      phr(c+1) = ph(k+1); tr(c) = t(k); qr(c) = q(k); c = c + 1
    end if
    idx(k+1) = c
  end do
end subroutine

real function tinterp(p, ph, t)
  ! T at pressure p, linear in ln p between full-level values (full level = mid-layer)
  real, intent(in) :: p, ph(:), t(:)
  integer :: k, n
  real :: pk, pk1
  n = size(t)
  tinterp = t(n)
  do k = 1, n-1
    pk = 0.5*(ph(k)+ph(k+1)); pk1 = 0.5*(ph(k+1)+ph(k+2))
    if (p <= pk) then
      tinterp = t(k); return
    else if (p <= pk1) then
      tinterp = t(k) + (t(k+1)-t(k))*log(p/pk)/log(pk1/pk); return
    end if
  end do
end function

subroutine run(solver, sw_only, ph, t, q, fnet)
  character(len=*), intent(in) :: solver
  logical, intent(in) :: sw_only
  real, intent(in) :: ph(:), t(:), q(:)
  real, allocatable, intent(out) :: fnet(:)
  integer :: n, k, u, axes(4)
  type(time_type) :: Time
  real :: ph3(1,1,size(ph)), pf3(1,1,size(t)), t3(1,1,size(t)), q3(1,1,size(t)), tdt(1,1,size(t))
  real :: ts(1,1), lat(1,1), lon(1,1), alb(1,1), swsfc(1,1), lwdn(1,1), lonb(2,2), latb(2,2)
  character(len=16) :: sws, lws

  n = size(t)
  allocate(fnet(n+1))
  if (sw_only) then
    sws = solver; lws = 'centred'
  else
    sws = 'centred'; lws = solver
  end if
  open(newunit=u, file='input.nml', status='replace')
  write(u,'(a)') '&two_stream_scatter_rad_nml'
  if (sw_only) then
    write(u,'(a)') ' solar_constant = 4000.0, coszen_fixed = 0.5,'
  else
    write(u,'(a)') ' solar_constant = 0.0,'
  end if
  write(u,'(a)') ' del_sol = 0.0, sw_optical_depth = ''generic'','
  write(u,'(a)') ' lw_abs_a = 1.0e-4, lw_abs_b = 0.1, lw_abs_c = 0.0, lw_sca_a = 0.0, lw_sca_b = 0.9,'
  write(u,'(a)') ' sw_abs_a = 2.0e-5, sw_abs_b = 0.01, sw_sca_a = 0.0, sw_sca_b = 0.99, g_asym = 0.5,'
  write(u,'(a)') ' sw_two_stream_closure = ''eddington'', lw_two_stream_closure = ''hemi'', do_delta_scaling = .true.,'
  write(u,'(a)') ' sw_solver = '''//trim(sws)//''', lw_solver = '''//trim(lws)//''','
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
  q3(1,1,:) = q
  if (sw_only) then
    t3 = 1.0; ts = 1.0            ! switch the LW off (sigma * 1 K^4)
  else
    t3(1,1,:) = t; ts = t(n) + 50.0
  end if
  lat = 0.; lon = 0.; alb = 0.3; tdt = 0.; axes = (/1,2,3,4/); lonb = 0.; latb = 0.

  call two_stream_scatter_rad_init(1, 1, 1, 1, n, axes, Time, lonb, latb, 60.0)
  call two_stream_scatter_rad(1, 1, 1, 1, Time, lat, lon, ph3, pf3, ts, t3, tdt, swsfc, lwdn, alb, q3)
  call two_stream_scatter_rad_end

  fnet(n+1) = stefan*ts(1,1)**4 - lwdn(1,1) - swsfc(1,1)
  do k = n, 1, -1
    fnet(k) = fnet(k+1) - tdt(1,1,k)*cp_air*(ph(k+1)-ph(k))/grav
  end do
end subroutine

end program
