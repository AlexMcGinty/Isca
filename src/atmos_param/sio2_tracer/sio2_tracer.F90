module sio2_tracer_mod

!-----------------------------------------------------------------------
!  Passive rock-vapour (default SiO2) tracer for lava-planet runs.
!
!  The tracer is advected by the dynamical core like any field_table
!  tracer. This module supplies two physics tendencies:
!
!  1. Bottom boundary condition. The mole fraction in the lowest
!     n_bottom_levels model levels is relaxed towards x_eq(T_s), read
!     from an ASCII lookup table of surface temperature vs. mole
!     fraction (e.g. magma-ocean outgassing equilibrium). The
!     relaxation is written in exponential (unconditionally stable)
!     form, so tau_bottom = 0 sets the level exactly to the table value
!     each step (a Dirichlet condition).
!
!  2. Convective mixing. Isca's dry convection schemes (DRY and DRYADJ)
!     only adjust temperature. If do_conv_mixing is true, the caller
!     passes a mask of the levels the convection scheme adjusted this
!     step, and the tracer in each vertically contiguous run of masked
!     levels is relaxed towards that run's pressure-weighted mean. This
!     conserves the column tracer mass exactly.
!
!  The tracer is carried as a MOLE FRACTION (mol/mol). With a constant
!  mean molecular weight this is proportional to the mass mixing ratio,
!  so advection and diffusion are unaffected.
!
!  Table format (ASCII, '#' lines are comments, any order of rows):
!      # T_surf [K]    x_SiO2 [mol/mol]
!        1500.0        1.2e-12
!        ...
!-----------------------------------------------------------------------

#ifdef INTERNAL_FILE_NML
use mpp_mod, only: input_nml_file
#else
use fms_mod, only: open_namelist_file, close_file
#endif
use            fms_mod, only: error_mesg, FATAL, NOTE, file_exist, check_nml_error, &
                              stdlog, write_version_number, mpp_pe, mpp_root_pe
use   time_manager_mod, only: time_type
use   diag_manager_mod, only: register_diag_field, send_data
use  field_manager_mod, only: MODEL_ATMOS
use tracer_manager_mod, only: get_tracer_index, NO_TRACER

implicit none
private

public :: sio2_tracer_init, sio2_tracer, sio2_tracer_end

character(len=128) :: version = '$Id: sio2_tracer.F90 2026-11 lava_planet_mods $'
character(len=128) :: tagname = ''
character(len=*), parameter :: mod_name = 'sio2_tracer'

!---------------------------- namelist ---------------------------------
character(len=32)  :: tracer_name     = 'sio2'          ! name in field_table
character(len=256) :: table_file      = 'INPUT/sio2_table.txt'
logical :: interp_log         = .true.   ! interpolate log10(x) rather than x
logical :: interp_inverse_T   = .true.   ! interpolate against 1/T_s (Clausius-Clapeyron-like)
logical :: extrapolate        = .false.  ! .false.: clamp to end values of table
real    :: x_min              = 0.0      ! floor applied to the table value
real    :: tau_bottom         = 0.0      ! s; 0 => set exactly every step
integer :: n_bottom_levels    = 1        ! number of lowest levels forced
logical :: do_conv_mixing     = .true.   ! mix tracer in dry-convective columns
real    :: tau_conv_mix       = 0.0      ! s; 0 => full mixing every step

namelist /sio2_tracer_nml/ tracer_name, table_file, interp_log, interp_inverse_T, &
                           extrapolate, x_min, tau_bottom, n_bottom_levels,       &
                           do_conv_mixing, tau_conv_mix

!---------------------------- module data ------------------------------
integer :: ntr = NO_TRACER
integer :: ntab = 0
real, allocatable :: tab_xcoord(:), tab_ycoord(:)   ! transformed T and x, ascending in xcoord
real :: tab_tmin, tab_tmax
logical :: module_is_initialized = .false.

integer :: id_x_eq = -1, id_bc_tend = -1, id_conv_tend = -1, id_col = -1

contains

!=======================================================================
subroutine sio2_tracer_init(axes, Time, tracer_index)
  integer,         intent(in)  :: axes(4)
  type(time_type), intent(in)  :: Time
  integer,         intent(out) :: tracer_index

  integer :: io, ierr
#ifndef INTERNAL_FILE_NML
  integer :: nml_unit
#endif

  if (module_is_initialized) then
     tracer_index = ntr
     return
  endif

#ifdef INTERNAL_FILE_NML
  read (input_nml_file, nml=sio2_tracer_nml, iostat=io)
  ierr = check_nml_error(io, 'sio2_tracer_nml')
#else
  if (file_exist('input.nml')) then
     nml_unit = open_namelist_file()
     ierr = 1
     do while (ierr /= 0)
        read (nml_unit, nml=sio2_tracer_nml, iostat=io, end=10)
        ierr = check_nml_error(io, 'sio2_tracer_nml')
     enddo
10   call close_file(nml_unit)
  endif
#endif
  call write_version_number(version, tagname)
  if (mpp_pe() == mpp_root_pe()) write (stdlog(), nml=sio2_tracer_nml)

  if (n_bottom_levels < 1) call error_mesg(mod_name, 'n_bottom_levels must be >= 1', FATAL)
  if (tau_bottom < 0. .or. tau_conv_mix < 0.) &
       call error_mesg(mod_name, 'tau_bottom and tau_conv_mix must be >= 0', FATAL)

  ntr = get_tracer_index(MODEL_ATMOS, trim(tracer_name))
  if (ntr == NO_TRACER) call error_mesg(mod_name, &
       'tracer "'//trim(tracer_name)//'" not found in field_table', FATAL)
  tracer_index = ntr

  call read_table(trim(table_file))

  id_x_eq      = register_diag_field(mod_name, trim(tracer_name)//'_x_bottom', axes(1:2), Time, &
                   'lookup-table mole fraction at bottom boundary', 'mol/mol')
  id_bc_tend   = register_diag_field(mod_name, trim(tracer_name)//'_bc_tend', axes(1:3), Time, &
                   'tendency from bottom boundary condition', 'mol/mol/s')
  id_conv_tend = register_diag_field(mod_name, trim(tracer_name)//'_conv_tend', axes(1:3), Time, &
                   'tendency from convective mixing', 'mol/mol/s')
  id_col       = register_diag_field(mod_name, trim(tracer_name)//'_column', axes(1:2), Time, &
                   'column-integrated mole fraction, int x dp/g', 'kg/m2 (x-weighted)')

  module_is_initialized = .true.
end subroutine sio2_tracer_init

!=======================================================================
subroutine sio2_tracer(Time, delta_t, t_surf, p_half, tracer_prev, dt_tracers, grav, conv_mask)
  ! Adds bottom-BC and convective-mixing tendencies to dt_tracers(:,:,:,ntr).
  ! conv_mask (optional): .true. on levels adjusted by convection this step.
  type(time_type), intent(in)    :: Time
  real,            intent(in)    :: delta_t            ! leapfrog step (2*dt, or dt on first step)
  real,            intent(in)    :: t_surf(:,:)
  real,            intent(in)    :: p_half(:,:,:)
  real,            intent(in)    :: tracer_prev(:,:,:) ! tracer at 'previous' time level
  real,            intent(inout) :: dt_tracers(:,:,:,:)
  real,            intent(in)    :: grav
  logical, optional, intent(in)  :: conv_mask(:,:,:)

  real, dimension(size(t_surf,1), size(t_surf,2)) :: x_eq, colmass
  real    :: segmean
  real, dimension(size(tracer_prev,1), size(tracer_prev,2), size(tracer_prev,3)) :: x, bc_tend, conv_tend, dp
  real    :: fac
  integer :: i, j, k, nlev, kb, ktop, kbot
  logical :: used

  if (.not. module_is_initialized) call error_mesg(mod_name, 'sio2_tracer_init not called', FATAL)

  nlev = size(tracer_prev,3)
  kb   = max(1, nlev - n_bottom_levels + 1)
  do k = 1, nlev
     dp(:,:,k) = p_half(:,:,k+1) - p_half(:,:,k)
  enddo

  ! best estimate of the tracer after the tendencies already accumulated this step
  x = tracer_prev + delta_t*dt_tracers(:,:,:,ntr)

  !---------------- convective mixing (before the BC, so the BC wins at the bottom)
  conv_tend = 0.0
  if (do_conv_mixing .and. present(conv_mask)) then
     fac = relax_factor(delta_t, tau_conv_mix)
     do j = 1, size(x,2)
        do i = 1, size(x,1)
           k = 1
           do while (k <= nlev)
              if (.not. conv_mask(i,j,k)) then
                 k = k + 1
                 cycle
              endif
              ktop = k                                  ! start of a contiguous adjusted run
              do while (k < nlev)
                 if (.not. conv_mask(i,j,k+1)) exit
                 k = k + 1
              enddo
              kbot = k
              if (kbot > ktop) then                     ! need >= 2 levels to mix
                 segmean = sum(x(i,j,ktop:kbot)*dp(i,j,ktop:kbot)) / sum(dp(i,j,ktop:kbot))
                 conv_tend(i,j,ktop:kbot) = fac*(segmean - x(i,j,ktop:kbot))/delta_t
              endif
              k = kbot + 1
           enddo
        enddo
     enddo
     x = x + delta_t*conv_tend
  endif

  !---------------- bottom boundary condition from lookup table
  do j = 1, size(x,2)
     do i = 1, size(x,1)
        x_eq(i,j) = lookup_x(t_surf(i,j))
     enddo
  enddo
  fac = relax_factor(delta_t, tau_bottom)
  bc_tend = 0.0
  do k = kb, nlev
     bc_tend(:,:,k) = fac*(x_eq(:,:) - x(:,:,k))/delta_t
  enddo

  dt_tracers(:,:,:,ntr) = dt_tracers(:,:,:,ntr) + conv_tend + bc_tend

  if (id_x_eq      > 0) used = send_data(id_x_eq,      x_eq,      Time)
  if (id_bc_tend   > 0) used = send_data(id_bc_tend,   bc_tend,   Time)
  if (id_conv_tend > 0) used = send_data(id_conv_tend, conv_tend, Time)
  if (id_col > 0) then
     x = x + delta_t*bc_tend
     colmass = sum(x*dp, dim=3)/grav
     used = send_data(id_col, colmass, Time)
  endif
end subroutine sio2_tracer

!=======================================================================
subroutine sio2_tracer_end
  if (allocated(tab_xcoord)) deallocate(tab_xcoord, tab_ycoord)
  module_is_initialized = .false.
end subroutine sio2_tracer_end

!=======================================================================
pure real function relax_factor(dt, tau)
  ! fraction of the departure removed in one step of length dt
  real, intent(in) :: dt, tau
  if (tau <= 0.0) then
     relax_factor = 1.0
  else
     relax_factor = 1.0 - exp(-dt/tau)
  endif
end function relax_factor

!=======================================================================
real function lookup_x(ts)
  real, intent(in) :: ts
  real :: xc, w
  integer :: lo, hi, mid

  if (extrapolate) then
     xc = tcoord(max(ts, 1.0))
  else
     xc = tcoord(min(max(ts, tab_tmin), tab_tmax))
  endif

  ! tab_xcoord is ascending; binary search for bracketing interval
  if (xc <= tab_xcoord(1)) then
     lo = 1
  else if (xc >= tab_xcoord(ntab)) then
     lo = ntab - 1
  else
     lo = 1; hi = ntab
     do while (hi - lo > 1)
        mid = (lo + hi)/2
        if (tab_xcoord(mid) <= xc) then
           lo = mid
        else
           hi = mid
        endif
     enddo
  endif
  w = (xc - tab_xcoord(lo)) / (tab_xcoord(lo+1) - tab_xcoord(lo))
  lookup_x = (1.0 - w)*tab_ycoord(lo) + w*tab_ycoord(lo+1)
  if (interp_log) lookup_x = 10.0**lookup_x
  lookup_x = max(lookup_x, x_min)
end function lookup_x

pure real function tcoord(t)
  real, intent(in) :: t
  if (interp_inverse_T) then
     tcoord = -1.0/t          ! minus sign keeps the coordinate ascending with T
  else
     tcoord = t
  endif
end function tcoord

!=======================================================================
subroutine read_table(fname)
  character(len=*), intent(in) :: fname
  character(len=512) :: line
  real :: t, xv
  real, allocatable :: tt(:), xx(:)
  integer :: unit, ios, n, i, j

  if (.not. file_exist(fname)) call error_mesg(mod_name, 'table file '//fname//' not found', FATAL)

  ! pass 1: count data rows; pass 2: read them
  do i = 1, 2
     open(newunit=unit, file=fname, status='old', action='read', iostat=ios)
     if (ios /= 0) call error_mesg(mod_name, 'cannot open '//fname, FATAL)
     n = 0
     do
        read(unit, '(a)', iostat=ios) line
        if (ios /= 0) exit
        line = adjustl(line)
        if (len_trim(line) == 0 .or. line(1:1) == '#' .or. line(1:1) == '!') cycle
        read(line, *, iostat=ios) t, xv
        if (ios /= 0) call error_mesg(mod_name, 'bad line in '//fname//': '//trim(line), FATAL)
        n = n + 1
        if (i == 2) then
           tt(n) = t; xx(n) = xv
        endif
     enddo
     close(unit)
     if (i == 1) then
        if (n < 2) call error_mesg(mod_name, fname//' needs at least two data rows', FATAL)
        allocate(tt(n), xx(n))
     endif
  enddo
  ntab = n

  ! insertion sort by temperature
  do i = 2, ntab
     t = tt(i); xv = xx(i); j = i - 1
     do while (j >= 1)
        if (tt(j) <= t) exit
        tt(j+1) = tt(j); xx(j+1) = xx(j); j = j - 1
     enddo
     tt(j+1) = t; xx(j+1) = xv
  enddo
  do i = 2, ntab
     if (tt(i) <= tt(i-1)) call error_mesg(mod_name, 'duplicate temperatures in '//fname, FATAL)
  enddo
  if (any(tt <= 0.0)) call error_mesg(mod_name, 'temperatures must be > 0 K', FATAL)
  if (interp_log .and. any(xx <= 0.0)) call error_mesg(mod_name, &
       'interp_log=.true. needs all mole fractions > 0 (use a tiny value, e.g. 1e-30)', FATAL)

  allocate(tab_xcoord(ntab), tab_ycoord(ntab))
  do i = 1, ntab
     tab_xcoord(i) = tcoord(tt(i))
     if (interp_log) then
        tab_ycoord(i) = log10(xx(i))
     else
        tab_ycoord(i) = xx(i)
     endif
  enddo
  tab_tmin = tt(1); tab_tmax = tt(ntab)

  if (mpp_pe() == mpp_root_pe()) then
     write(stdlog(),'(a,i6,a,2f10.2,a)') 'sio2_tracer: read ', ntab, ' rows, T range ', &
          tab_tmin, tab_tmax, ' K'
     write(stdlog(),'(a,2es12.4)') 'sio2_tracer: x range ', minval(xx), maxval(xx)
  endif
  deallocate(tt, xx)
end subroutine read_table

end module sio2_tracer_mod
