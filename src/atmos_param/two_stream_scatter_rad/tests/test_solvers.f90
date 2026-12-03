! Unit tests for scatter_rt_solvers_mod (exact limits, closure, layer splitting)
program test_solvers
use scatter_rt_solvers_mod
implicit none
real, parameter :: sb = 5.670374419e-8, pi = 3.14159265358979323846
integer :: nl, k, it
real, allocatable :: dt(:), w(:), g(:), be(:), up(:), dn(:), dir(:), dif(:)
real :: F, err, Ts, Ta, tau, olr_ex, e3, r1(2), r2(2)
real :: up1(2), dn1(2), upA, upB

print '(a)', '=== T1 SW energy closure, conservative (w=1, g=0.5, tau=100, 40 layers, black sfc)'
call setup(40)
dt = 100.0/40; w = 1.0; g = 0.5; F = 1000.0
call sw_adding_col(nl, dt, w, g, 0.5, F, 0.0, dir, dif, up)
print '(a,es10.2)', '   (up_toa + down_sfc)/F - 1 = ', (up(1) + dir(nl+1) + dif(nl+1))/F - 1.0
print '(a,f8.4)',  '   albedo = ', up(1)/F

print '(a)', '=== T2 SW layer splitting: 1 layer tau=50 vs 500 x 0.1 (w=0.9, g=0.6, alb=0.3)'
call setup(1); dt = 50.0; w = 0.9; g = 0.6
call sw_adding_col(nl, dt, w, g, 0.6, F, 0.3, dir, dif, up)
r1 = (/up(1), dir(2)+dif(2)/)
call setup(500); dt = 0.1; w = 0.9; g = 0.6
call sw_adding_col(nl, dt, w, g, 0.6, F, 0.3, dir, dif, up)
r2 = (/up(1), dir(nl+1)+dif(nl+1)/)
print '(a,2es10.2)', '   rel diff (up_toa, down_sfc) = ', (r1-r2)/max(abs(r2),1e-30)

print '(a)', '=== T3 LW Kirchhoff: isothermal T=Ts=1500 K, tau=100, 40 layers'
do it = 1, 2
  call setup(40); dt = 100.0/40; g = 0.0
  w = merge(0.0, 0.99, it == 1)
  be = sb*1500.0**4/pi
  call lw_toon89_col(nl, dt, w, g, be(1:nl), be(2:nl+1), be(1), up, dn); upA = maxval(abs(up/(sb*1500.0**4) - 1)); r1(1) = dn(nl+1)/(sb*1500.0**4) - 1
  call lw_dda_col   (nl, dt, w, g, be(1:nl), be(2:nl+1), be(1), up, dn); upB = maxval(abs(up/(sb*1500.0**4) - 1)); r1(2) = dn(nl+1)/(sb*1500.0**4) - 1
  print '(a,f5.2,a,2es10.2,a,2es10.2)', '   w=', w(1), ': max|up/sT^4-1| toon,dda =', upA, upB, &
       '   lwdn_sfc/sT^4-1 =', r1
end do

print '(a)', '=== T4 LW layer splitting: 1 layer tau=50, B linear in tau, w=0.5, g=0.3 vs 500 sublayers'
call setup(1); dt = 50.0; w = 0.5; g = 0.3
be(1) = sb*800.0**4/pi; be(2) = sb*2000.0**4/pi; Ts = 2000.0
call lw_toon89_col(nl, dt, w, g, be(1:nl), be(2:nl+1), sb*Ts**4/pi, up, dn); up1(1) = up(1); dn1(1) = dn(2)
call lw_dda_col   (nl, dt, w, g, be(1:nl), be(2:nl+1), sb*Ts**4/pi, up, dn); up1(2) = up(1); dn1(2) = dn(2)
call setup(500); dt = 0.1; w = 0.5; g = 0.3
do k = 1, nl+1
  be(k) = sb*800.0**4/pi + (sb*2000.0**4/pi - sb*800.0**4/pi)*real(k-1)/real(nl)
end do
call lw_toon89_col(nl, dt, w, g, be(1:nl), be(2:nl+1), sb*Ts**4/pi, up, dn)
print '(a,2es10.2)', '   toon rel diff (olr, dn_sfc) = ', up1(1)/up(1)-1, dn1(1)/dn(nl+1)-1
call lw_dda_col   (nl, dt, w, g, be(1:nl), be(2:nl+1), sb*Ts**4/pi, up, dn)
print '(a,2es10.2)', '   dda  rel diff (olr, dn_sfc) = ', up1(2)/up(1)-1, dn1(2)/dn(nl+1)-1

print '(a)', '=== T5 LW pure absorption, isothermal slab Ta=1000 over black Ts=2000 vs exact 2E3'
call slab(0.1); call slab(1.0); call slab(3.0); call slab(10.0)

print '(a)', '=== T6 LW conservative scattering (w=1, g=0): OLR independent of air T'
do it = 1, 2
  call setup(40); dt = 5.0/40; w = 1.0; g = 0.0
  Ta = merge(500.0, 3000.0, it == 1)
  be = sb*Ta**4/pi
  call lw_toon89_col(nl, dt, w, g, be(1:nl), be(2:nl+1), sb*2000.0**4/pi, up, dn); r1(it) = up(1)
  call lw_dda_col   (nl, dt, w, g, be(1:nl), be(2:nl+1), sb*2000.0**4/pi, up, dn); r2(it) = up(1)
end do
print '(a,2es10.2)', '   rel change of OLR, Ta 500 -> 3000 K (toon, dda): ', r1(2)/r1(1)-1, r2(2)/r2(1)-1
print '(a,2f8.4,a,f8.4)', '   OLR/sTs^4 (toon, dda) = ', r1(1)/(sb*2000.0**4), r2(1)/(sb*2000.0**4), &
      '   two-stream hemi 1/(1+tau) = ', 1.0/(1.0+5.0)

contains

subroutine setup(n)
  integer, intent(in) :: n
  nl = n
  if (allocated(dt)) deallocate(dt, w, g, be, up, dn, dir, dif)
  allocate(dt(n), w(n), g(n), be(n+1), up(n+1), dn(n+1), dir(n+1), dif(n+1))
end subroutine

subroutine slab(tt)
  real, intent(in) :: tt
  real :: o_t, o_d
  call setup(20); dt = tt/20; w = 0.0; g = 0.0
  be = sb*1000.0**4/pi
  call lw_toon89_col(nl, dt, w, g, be(1:nl), be(2:nl+1), sb*2000.0**4/pi, up, dn); o_t = up(1)
  call lw_dda_col   (nl, dt, w, g, be(1:nl), be(2:nl+1), sb*2000.0**4/pi, up, dn); o_d = up(1)
  e3 = 2.0*expint3(tt)
  olr_ex = sb*2000.0**4*e3 + sb*1000.0**4*(1.0 - e3)
  print '(a,f5.1,a,2f9.4,a)', '   tau=', tt, ': OLR rel err toon, dda = ', 100*(o_t/olr_ex-1), 100*(o_d/olr_ex-1), ' %'
end subroutine

real function expint3(x)
  ! E3(x) by Gauss-Legendre on mu in (0,1): E3(x) = int_0^1 mu exp(-x/mu) dmu
  real, intent(in) :: x
  integer :: i
  integer, parameter :: ng = 4000
  real :: mu
  expint3 = 0.0
  do i = 1, ng
    mu = (real(i) - 0.5)/real(ng)
    expint3 = expint3 + mu*exp(-x/mu)/real(ng)
  end do
end function

end program
