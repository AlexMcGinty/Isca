! Minimal FMS stand-ins so two_stream_scatter_rad.F90 compiles and runs in a column
module mpp_mod
implicit none
contains
integer function mpp_clock_id(name)
  character(len=*), intent(in) :: name
  mpp_clock_id = 1
end function
subroutine mpp_clock_begin(id)
  integer, intent(in) :: id
end subroutine
subroutine mpp_clock_end(id)
  integer, intent(in) :: id
end subroutine
end module

module fms_mod
implicit none
integer, parameter :: NOTE = 1, FATAL = 2
contains
integer function open_file(file, action)
  character(len=*), intent(in) :: file, action
  integer :: u
  if (action == 'read') then
    open(newunit=u, file=file, status='old', action='read')
  else
    open(newunit=u, file=file, position='append', action='write')
  end if
  open_file = u
end function
integer function check_nml_error(io, name)
  integer, intent(in) :: io
  character(len=*), intent(in) :: name
  if (io > 0) then
    print *, 'namelist read error ', io, ' in ', name
    stop 1
  end if
  check_nml_error = 0
end function
integer function mpp_pe()
  mpp_pe = 0
end function
subroutine close_file(u)
  integer, intent(in) :: u
  close(u)
end subroutine
subroutine error_mesg(r, m, l)
  character(len=*), intent(in) :: r, m
  integer, intent(in) :: l
  print *, trim(r)//': '//trim(m)
  if (l == FATAL) stop 2
end subroutine
function uppercase(s) result(o)
  character(len=*), intent(in) :: s
  character(len=len(s)) :: o
  integer :: i, c
  o = s
  do i = 1, len(s)
    c = iachar(s(i:i))
    if (c >= 97 .and. c <= 122) o(i:i) = achar(c - 32)
  end do
end function
end module

module constants_mod
implicit none
real, parameter :: stefan = 5.670374419e-8, cp_air = 1004.64, grav = 9.80, pstd_mks = 1.0e5, &
                   pstd_mks_earth = 1.0e5, seconds_per_sol = 86400., orbital_period = 86400., radius = 6.371e6, &
                   rdgas = 287.04
end module

module time_manager_mod
implicit none
type time_type
  integer :: s = 0
end type
interface operator(+)
  module procedure tadd
end interface
interface operator(-)
  module procedure tsub
end interface
interface operator(/=)
  module procedure tne
end interface
contains
type(time_type) function tadd(a, b)
  type(time_type), intent(in) :: a, b
  tadd%s = a%s + b%s
end function
type(time_type) function tsub(a, b)
  type(time_type), intent(in) :: a, b
  tsub%s = a%s - b%s
end function
logical function tne(a, b)
  type(time_type), intent(in) :: a, b
  tne = a%s /= b%s
end function
type(time_type) function length_of_year()
  length_of_year%s = 86400*360
end function
real function length_of_day()
  length_of_day = 86400.
end function
subroutine get_time(t, s, d)
  type(time_type), intent(in) :: t
  integer, intent(out) :: s
  integer, intent(out), optional :: d
  s = t%s
  if (present(d)) d = 0
end subroutine
end module

module diag_manager_mod
implicit none
interface register_diag_field
  module procedure reg_axes, reg_scalar
end interface
interface send_data
  module procedure sd0, sd2, sd3
end interface
contains
integer function reg_axes(m, n, axes, t, l, u, missing_value)
  use time_manager_mod
  character(len=*), intent(in) :: m, n, l, u
  integer, intent(in) :: axes(:)
  type(time_type), intent(in) :: t
  real, intent(in), optional :: missing_value
  reg_axes = 0
end function
integer function reg_scalar(m, n, t, l, u, missing_value)
  use time_manager_mod
  character(len=*), intent(in) :: m, n, l, u
  type(time_type), intent(in) :: t
  real, intent(in), optional :: missing_value
  reg_scalar = 0
end function
logical function sd0(id, f, t)
  use time_manager_mod
  integer, intent(in) :: id
  real, intent(in) :: f
  type(time_type), intent(in) :: t
  sd0 = .true.
end function
logical function sd2(id, f, t)
  use time_manager_mod
  integer, intent(in) :: id
  real, intent(in) :: f(:,:)
  type(time_type), intent(in) :: t
  sd2 = .true.
end function
logical function sd3(id, f, t)
  use time_manager_mod
  integer, intent(in) :: id
  real, intent(in) :: f(:,:,:)
  type(time_type), intent(in) :: t
  sd3 = .true.
end function
end module

module astronomy_mod
implicit none
contains
subroutine astronomy_init
end subroutine
subroutine diurnal_solar(lat, lon, gmt, tae, cz, fr, rr, dt)
  real, intent(in) :: lat(:,:), lon(:,:), gmt, tae
  real, intent(out) :: cz(:,:), fr(:,:), rr
  real, intent(in), optional :: dt
  cz = 0.5; fr = 1.0; rr = 1.0
end subroutine
end module

module interpolator_mod
implicit none
integer, parameter :: ZERO = 0
type interpolate_type
  integer :: dummy = 0
end type
contains
subroutine interpolator_init(c, f, lonb, latb, data_out_of_bounds)
  type(interpolate_type), intent(inout) :: c
  character(len=*), intent(in) :: f
  real, intent(in) :: lonb(:,:), latb(:,:)
  integer, intent(in) :: data_out_of_bounds(:)
end subroutine
subroutine interpolator(c, t, p, out, name)
  use time_manager_mod
  type(interpolate_type), intent(inout) :: c
  type(time_type), intent(in) :: t
  real, intent(in) :: p(:,:,:)
  real, intent(out) :: out(:,:,:)
  character(len=*), intent(in) :: name
  out = 360.
end subroutine
subroutine interpolator_end(c)
  type(interpolate_type), intent(inout) :: c
end subroutine
end module
