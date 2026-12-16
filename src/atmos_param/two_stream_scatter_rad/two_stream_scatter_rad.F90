!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!! Two stream grey radiative transfer code with scattering solved    !!
!! following Pierrehumbert (2010), Principles of Planerary Climate.  !!
!! Chapter 5, Page 353.                                              !!
!!                                                                   !!
!! Forumulates radiative transfer equations as matrix problem and    !!
!! solves via LU decomposition.                                      !!
!!                                                                   !!
!! Code that carries out LU decomposition and solves for a generic   !!
!! system Ax = B was downloaded at the following link:               !!
!! http://jean-pierre.moreau.pagesperso-orange.fr/f_matrices.html    !!
!!                                                                   !!
!! Please direct any questions to Neil Lewis, Univ. Oxford, at       !! 
!! neil.lewis <at> physics.ox.ac.uk                                  !!
!!                                                                   !!
!! Distributed under GNU general public license, available here:     !!
!! http://www.gnu.org/licenses/gpl.txt                               !!
!!                                                                   !!
!! Modifications:                                                    !!
!!  - Tidally locked insolation (do_tl) and close-in finite stellar  !!
!!    disc (do_closein), ported from two_stream_gray_rad.            !!
!!  - Direct beam attenuated exactly, exp(-|dtau|/mu), instead of    !!
!!    the Pade factor (which goes negative when |dtau| > 2 mu).      !!
!!  - Direct-beam scattering source in the solver uses the actual    !!
!!    beam loss per layer, so scattered energy is conserved exactly. !!
!!  - IAMAX initialises its output index.                            !!
!!  - v1.3: solver builds the band matrix directly (no N x N arrays),!!
!!    optional radiation timestep dt_rad, timing clock.              !!
!!  - v1.4: coszen_fixed (fixed direct-beam mu, default branch).     !!
!!  - v1.5: book-consistent normalisation and asymmetric scattering: !!
!!    * half_tau_diffuse = .false.: the diffuse equations use the    !!
!!      full layer optical depth, so gamma, gammaprime and gamma+-   !!
!!      follow Pierrehumbert Eq. 5.30 exactly. .true. reproduces     !!
!!      v1.4 (diffuse equations saw dtau/2, gamma+- did not).        !!
!!    * two_stream_closure: 'hemi', 'quadrature', 'eddington' set    !!
!!      gamma, gammaprime, ghat_factor from Table 5.3 / Eq. 5.21     !!
!!      (and force half_tau_diffuse = .false.); 'custom' (default)   !!
!!      uses the namelist values.                                    !!
!!        closure      gamma       gammaprime  ghat_factor           !!
!!        hemi         1           1           3/2                   !!
!!        quadrature   sqrt(3)/2   sqrt(3)/2   1                     !!
!!        eddington    3/4         1           1                     !!
!!      ghat = ghat_factor * g_asym, g_asym = Mie asymmetry factor.  !!
!!      Eddington couples the streams at omega = 0 (gamma2 = -1/4),  !!
!!      so it does not reduce to the no-scattering scheme.           !!
!!    * do_delta_scaling: delta-Eddington (Joseph et al. 1976),      !!
!!      f = g^2, tau' = (1 - w f) tau, w' = (1 - f) w / (1 - w f),   !!
!!      g' = g / (1 + g); the direct beam is attenuated with tau'.   !!
!!    * one-time NOTE if gamma+ < 0 (unphysical upward split).       !!
!!  - v1.6: separate SW and LW closures:                            !!
!!    sw_two_stream_closure, lw_two_stream_closure ('' = inherit     !!
!!    two_stream_closure). Recommended: SW 'eddington' with          !!
!!    do_delta_scaling (forward-peaked cloud scattering), LW 'hemi'  !!
!!    (thermal IR; keeps the validated clear-sky LW).                !!
!!    One-time NOTE if ghat >= 1 in a band (two-stream breaks down:  !!
!!    1 - ghat*omega <= 0; use delta scaling or another closure).    !!
!!    LW opacity mapping: with half_tau_diffuse = .false. and hemi,  !!
!!    the diffuse coefficient is 2 (diffusivity 2), so a Frierson-   !!
!!    style optical depth tau_F (diffusivity folded in) maps to      !!
!!    lw_abs_a = (tau_F / 2) * g / p_ref.                            !!
!!  - v1.7: thick-layer solvers from Exo-FMS_column_semigrey         !!
!!    (E.K.H. Lee), in scatter_rt_solvers.F90:                       !!
!!    * sw_solver = 'centred' (default, Pierrehumbert matrix) or     !!
!!      'adding' (delta-Eddington adding).                           !!
!!    * lw_solver = 'centred' (default), 'toon89' (Toon et al. 1989  !!
!!      two-stream) or 'dda' (four-stream discrete-ordinate adding). !!
!!    The new solvers use analytic layer solutions, so they stay     !!
!!    stable for any layer Delta tau (the centred update oscillates  !!
!!    for gamma1*Delta tau/2 > 1). They apply their own delta        !!
!!    scaling and angular closure, so do_delta_scaling,              !!
!!    *_two_stream_closure, gamma, gammaprime, ghat_factor and       !!
!!    half_tau_diffuse do not affect them. Their tau is the true     !!
!!    vertical extinction optical depth (angular integration inside  !!
!!    the solver): for pure absorption they approach exact grey      !!
!!    transfer, i.e. the 'eddington' Guillot mapping, not 'hemi'.    !!
!!    LW source: linear in tau within each layer, with layer mean    !!
!!    B = sigma T_k^4/pi (each layer emits at its own temperature)   !!
!!    and an MC-limited slope from the neighbouring layers; layers   !!
!!    at local extrema and the top/bottom layers are isothermal.     !!
!!    (Half-level interpolated T made the 2-dz mode unstable: a      !!
!!    layer's emission then depends half on its neighbours.)         !!
!!    Black surface.
!!    * do_test_cloud: prescribed slab (test_cld_p_top/p_bot, tau,   !!
!!      ssa per band, g = g_asym) with resolution-independent total  !!
!!      tau, for solver comparisons (Scatter_thick_cloud_col.py).    !!
!!  - v1.8: condensate clouds (port of the two_stream_gray_rad       !!
!!    scheme, same cld_* namelist names and defaults):               !!
!!    * do_cld_condensation: Tcond = cld_B / (cld_A                  !!
!!      - cld_p_coeff log10(P_bar) - cld_mh_coeff log10(cld_mh)),    !!
!!      default MgSiO3 (Roman & Rauscher 2019); cld_cond_flag = 1    !!
!!      where T < Tcond. P is the half-level mean, as in the grey    !!
!!      module, so the flags match it exactly.                       !!
!!    * cld_extent 'none' | 'thick' (base up to cld_thick_ptop) |    !!
!!      'thin' (base up cld_thin_nscale scale heights) -> cld_flag.  !!
!!    * do_cld_lw_opacity / do_cld_sw_opacity: per cloudy layer      !!
!!      tau = 3 m_g Q f_cond / (4 r rho), m_g = (dP/g) x_gas         !!
!!      mu_gas/mu_atm, mu_atm = R*/rdgas (R&R 2019 Eqs. 1-2).        !!
!!    * Per-layer optics: the gas part stays a + b q; the cloud      !!
!!      layer tau is added as extinction tau g / dP, split into      !!
!!      scattering cld_ssa_* and absorption (1 - cld_ssa_*).         !!
!!      Defaults cld_ssa = 0 (pure absorber, the grey-cloud case).   !!
!!    * Per-layer asymmetry factor for the v1.7 solvers: g = sum of  !!
!!      g_i sca_i / sum sca_i, gas and test cloud g_i = g_asym,      !!
!!      condensate cloud g_i = cld_g_*. Without condensate cloud     !!
!!      opacity g_col = g_asym exactly (v1.7 results unchanged).     !!
!!      The centred solver keeps one g per band, so a scattering     !!
!!      cloud with cld_g_* /= g_asym on a centred band is FATAL.     !!
!!    * cld_sw_reflection and cld_toa_albedo are not ported: the     !!
!!      cloud scatters in the solver instead.                        !!
!!    * Diagnostics: cld_tcond, cld_cond_flag, cld_flag,             !!
!!      cld_p_cbase, cld_p_ctop, cld_mgas, cld_tau_lw, cld_tau_sw.   !!
!!  - v1.9: vapour supply option cld_vapour (default 'constant' =    !!
!!    v1.8, bit-identical). The condensation curve read as a         !!
!!    saturation curve gives the saturation vapour fraction relative !!
!!    to cld_x_gas: r_sat = x_sat/x_gas = P*(T)/P, log10 P*(bar) =   !!
!!    (cld_A - cld_mh_coeff log10 cld_mh - cld_B/T)/cld_p_coeff, so  !!
!!    r_sat = 1 exactly at T = Tcond. Condensing fraction e (cloud   !!
!!    mass = e x_gas in the R&R m_g; cld_flag = 1 where e > 0):      !!
!!    * 'constant' : e = 1 where T < Tcond (v1.8)                    !!
!!    * 'excess'   : e = max(1 - r_sat, 0): same flags, tau grows    !!
!!      smoothly from 0 at Tcond to the v1.8 value well below it     !!
!!    * 'cold_trap': column cold trap with condensate settling       !!
!!      (Ackerman & Marley 2001, L = H). q_t = total condensible     !!
!!      (vapour + condensate) / x_gas enters the bottom layer at 1   !!
!!      and is carried up; where it exceeds r_sat the excess         !!
!!      (condensate) settles out:                                    !!
!!        dq_t / d ln(1/p) = -cld_f_sed max(q_t - r_sat, 0),         !!
!!      integrated between full levels in two exact half-steps, each !!
!!      relaxing toward that level's r_sat; e = max(q_t - r_sat, 0). !!
!!      Vapour above a cold layer cannot exceed what got through it. !!
!!      cld_f_sed = 0 is 'excess'; cld_f_sed -> inf the pure vapour  !!
!!      trap (q_t = smallest r_sat below; its condensate would scale !!
!!      with layer thickness, so a finite f_sed is used). Far below  !!
!!      Tcond e = (p/p_bottom)**cld_f_sed. No horizontal transport:  !!
!!      the no-transport limit ('constant' = unlimited supply).      !!
!!    Diagnostics cld_qt_frac (q_t) and cld_cond_frac (e).           !!
!!  - v1.10: cld_vapour = 'tracer': the condensible vapour is the    !!
!!    advected rock-vapour tracer (sio2_tracer_mod, mole fraction),  !!
!!    passed in as the optional argument x_cld. q_t = x_cld /        !!
!!    cld_x_gas and e = max(q_t - r_sat, 0) in every cell (local     !!
!!    excess, no settling), so the cloud mass is f_cond times the    !!
!!    supersaturated vapour, (dp/g) max(x_cld - x_sat, 0) mu_g/mu.   !!
!!    The saturation mole fraction is x_sat = cld_x_gas P*(T)/P:     !!
!!    cld_x_gas is the vapour abundance for which the condensation   !!
!!    curve (cld_A, cld_B, cld_mh) applies, so a tracer above        !!
!!    cld_x_gas condenses at a higher temperature than cld_tcond.    !!
!!    e can exceed 1. The tracer is passive here (condensation does  !!
!!    not remove vapour). cld_mu_gas stays the condensate's (one     !!
!!    condensate formula unit per tracer molecule).                  !!
!!  - v1.11: cloud optics from a table (cld_optics_file). Rows:      !!
!!      species  r_um  band  lambda_um  Q_ext  w0  g  [ignored...]   !!
!!    band = sw | lw; '#' starts a comment. At init the rows with    !!
!!    species = cld_species (case-insensitive) and r_um = cld_r_part !!
!!    (in um, to relative tolerance cld_optics_rtol) set             !!
!!    cld_Q_sw_eff, cld_ssa_sw, cld_g_sw (sw row) and cld_Q_lw_eff,  !!
!!    cld_ssa_lw, cld_g_lw (lw row), overriding the namelist values. !!
!!    Exactly one row per band is required (FATAL otherwise, with   !!
!!    the radii the table has for that species): no interpolation   !!
!!    in radius, since Mie properties are not monotonic in r.        !!
!!    cld_rho_part and cld_mu_gas stay namelist inputs. Empty file   !!
!!    name (default): namelist values, bit-identical to v1.10.       !!
!!  - v1.12: condensate species from a table (cld_species_file).     !!
!!    Rows: species cld_A cld_B cld_p_coeff cld_mh_coeff             !!
!!          cld_rho_part[kg/m3] cld_mu_gas[g/mol] [note...]          !!
!!    The one row with species = cld_species (case-insensitive) sets !!
!!    those six values at init, overriding the namelist (FATAL if    !!
!!    the species is missing or listed twice). cld_mh stays a        !!
!!    namelist input. Empty file name (default): namelist values.    !!
!!    input/cloud_optics/cloud_species.txt holds the Virga curves.   !!
!!  - v1.12.1: cld_optics_species names the optics-table species     !!
!!    ('' = cld_species), so a species row such as                   !!
!!    SiO2_steam_IWm2_3000K can use the SiO2 optics rows.            !!
!!  - v1.12.2: test_cld_g_sw (default -2 = use g_asym) gives the SW  !!
!!    test cloud its own asymmetry factor via the per-layer g path   !!
!!    (adding solver only), so gas scattering (Rayleigh) keeps       !!
!!    g_asym = 0 beside a forward-scattering slab. Default runs are  !!
!!    bit-identical to v1.12.1.                                      !!
!!  - v1.13: multi-band SW (n_sw_bands > 1, adding solver only).     !!
!!    Band b gets sw_band_frac(b) of the insolation and its own gas  !!
!!    absorption (sw_abs_a_band), Rayleigh (sw_sca_a_band), test     !!
!!    cloud and condensate-cloud optics (cld_*_sw_band, or optics-   !!
!!    table rows sw1..sw8). The adding solver runs once per band and !!
!!    the fluxes are summed, so heating, surface and TOA fluxes and  !!
!!    all existing diagnostics see the band totals. Cloud flags and  !!
!!    condensible mass are band-independent. Per-band diagnostics    !!
!!    swup_toa_b<k>, swdn_sfc_b<k>, flux_sw_down_b<k>,               !!
!!    tdt_solar_b<k>. n_sw_bands = 1 (default) runs the v1.12 code.  !!
!!  - v1.14: multi-band LW, "picket fence" (n_lw_bands > 1, DDA or   !!
!!    Toon89 only). Band b emits lw_band_frac(b) of pi B(T) (fixed   !!
!!    Planck shares, Parmentier & Guillot 2014) and has its own gas  !!
!!    absorption (lw_abs_a_band), scattering, test cloud and cloud   !!
!!    optics (cld_*_lw_band, or optics-table rows lw1..lw8). Fluxes  !!
!!    are summed. Diagnostics olr_b<k>, lwdn_sfc_b<k>, tdt_lw_b<k>.  !!
!!    n_lw_bands = 1 (default) runs the v1.13 code.                  !!
!!  - v1.15: calibrated picket fence (n_lw_bands > 1). lw_beta_file: !!
!!    table "T beta_1 ... beta_n" (n = n_lw_bands, T ascending, '#'  !!
!!    comments); band b emits beta_b(T) pi B(T), beta linear in T    !!
!!    between rows, clamped at the ends, rows renormalised to sum 1, !!
!!    so sum_b beta_b(T) = 1 at every T. Replaces lw_band_frac.      !!
!!    lw_alpha_band(b) >= 0: gas absorption of band b is             !!
!!    lw_abs_a_band(b) (p/lw_p_ref)**alpha, integrated exactly over  !!
!!    each layer. Empty lw_beta_file and alpha = 0 (defaults) run    !!
!!    the v1.14 code. Calibration: AGNI_picket_calibration.ipynb.    !!
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

module two_stream_scatter_rad_mod

! ==================================================================================
! ==================================================================================

   use mpp_mod,               only: mpp_clock_id, mpp_clock_begin, mpp_clock_end

   use fms_mod,               only: open_file, check_nml_error, &
                                    mpp_pe, close_file, error_mesg, &
                                    NOTE, FATAL,  uppercase

   use constants_mod,         only: stefan, cp_air, grav, pstd_mks, pstd_mks_earth, &
                                    seconds_per_sol, orbital_period, radius, rdgas

   use    diag_manager_mod,   only: register_diag_field, send_data

   use    time_manager_mod,   only: time_type, length_of_year, length_of_day, &
                                    operator(+), operator(-), operator(/=), get_time

   use astronomy_mod,         only: astronomy_init, diurnal_solar

   use interpolator_mod,      only: interpolate_type, interpolator_init, interpolator, ZERO, interpolator_end

   use scatter_rt_solvers_mod, only: sw_adding_col, lw_toon89_col, lw_dda_col

!==================================================================================
implicit none
private
!==================================================================================

! version information

character(len=128) :: version='$Id: two_stream_scatter_rad.F90,v 1.12.1 2026/12/14$'
character(len=128) :: tag='Two-stream semi-gray atmosphere with scattering'


! public interfaces

public :: two_stream_scatter_rad_init, two_stream_scatter_rad, two_stream_scatter_rad_end
!==================================================================================


! module variables
logical :: initialized     = .false.

! astronomical parameters
real    :: solar_constant  = 1360.0
real    :: del_sol         = 1.4
real    :: del_sw          = 0.0
logical :: do_seasonal     = .false.
integer :: solday          = -10  !s Day of year to run perpetually if do_seasonal=True and solday>0
real    :: equinox_day     = 0.75 !s Fraction of year [0,1] where NH autumn equinox occurs (only really useful if calendar has defined months).
logical :: use_time_average_coszen = .false. !s if .true., then time-averaging is done on coszen so that insolation doesn't depend on timestep
real    :: dt_rad_avg     = -1
real :: diabatic_acce = 1.0 ! artefact from gp scheme in two_stream_grey_rad 
! fixed cosine of zenith angle for the direct beam (default insolation branch only).
! <= 0 (default): coszen = insolation / solar_constant (= 0.25 for del_sol = del_sw = 0).
! Lets a column use a physical mu (e.g. 0.5 dayside mean, 1 substellar) without
! changing the incident flux, which is still set by solar_constant/4.
real    :: coszen_fixed = -1.0

! radiation timestep (s). Radiative fluxes and heating are recomputed every
! dt_rad seconds and held fixed in between. <= 0 (default): every timestep.
! Must be a multiple of the model timestep.
real    :: dt_rad = 0.0
integer :: rad_step_interval = 1, rad_step_counter = 0
integer :: id_clock_rad

! tidally locked insolation (point source: substellar point at lat = 0, lon = 0;
! do_closein: substellar point at lon = 180 deg)
logical :: do_tl      = .false.
logical :: do_closein = .false.      ! finite stellar disc (requires do_tl)
real    :: R_stellar  = 476700000.   ! m
real    :: d_stellar  = 1117512000.0 ! m, star-planet separation

! co2 
real :: carbon_conc = 360.0 ! ppmv

character(len=32) :: sw_optical_depth = 'generic'
integer :: sw_flag 
integer, parameter :: sw_TRANSPARENT = 1
integer, parameter :: sw_GENERIC = 2

! parameters for lw optical depths etc (defaults to BOG... i.e. no scattering)
real :: lw_sca_a = 0.0
real :: lw_sca_b = 0.0
real :: lw_sca_c = 0.0 
real :: lw_abs_a = 0.1627 * 9.80 / 101325.0 ! dtau = a * dsigma   --->   dtau = 1/g * c * dp   where c = ga/p_s 
real :: lw_abs_b = 1997.9 * 9.80 / 101325.0 
real :: lw_abs_c = 0.17   * 9.80 / 101325.0

! parameters for sw optical depths (defaults to BOG... i.e. no scattering or absorption)
real :: sw_sca_a = 0.0
real :: sw_sca_b = 0.0
real :: sw_sca_c = 0.0
real :: sw_abs_a = 0.0
real :: sw_abs_b = 0.0 

real :: gamma = 1.0 ! associated with closure for integrating over all angles 
real :: gammaprime = 1.0 ! " " " (see discussion in Pierrehumbert, 2010, Chapter 5)
real :: g_asym = 0.0 ! asymmetry factor (Mie g, Pierrehumbert Eq. 5.17); used for SW and LW

! v1.5: closure, normalisation and asymmetric scattering
character(len=32) :: two_stream_closure = 'custom' ! 'custom' | 'hemi' | 'quadrature' | 'eddington'
real    :: ghat_factor      = 1.5      ! ghat = ghat_factor * g_asym (3/2 hemi, 1 Eddington/quadrature)
logical :: half_tau_diffuse = .true.   ! .true.: v1.4 behaviour (diffuse eqs see dtau/2); .false.: Eq. 5.30
logical :: do_delta_scaling = .false.  ! delta-Eddington scaling of tau, omega, g
real    :: tau_fac          = 0.5      ! set in init: 0.5 if half_tau_diffuse, else 1
logical :: warned_gammaplus = .false.

! v1.6: per-band closures ('' = use two_stream_closure). Resolved in init into the
! band coefficients below; 'custom' takes gamma, gammaprime, ghat_factor from the namelist.
character(len=32) :: sw_two_stream_closure = ''
character(len=32) :: lw_two_stream_closure = ''
real    :: sw_gamma, sw_gammaprime, sw_ghat_factor
real    :: lw_gamma, lw_gammaprime, lw_ghat_factor
logical :: warned_ghat_sw = .false., warned_ghat_lw = .false.

! v1.7: solver choice (see header). 'centred' keeps the v1.6 behaviour.
character(len=32) :: sw_solver = 'centred'   ! 'centred' | 'adding'
character(len=32) :: lw_solver = 'centred'   ! 'centred' | 'toon89' | 'dda'
integer, parameter :: SOLVER_CENTRED = 0, SOLVER_ADDING = 1, SOLVER_TOON89 = 2, SOLVER_DDA = 3
integer :: sw_solver_flag = SOLVER_CENTRED, lw_solver_flag = SOLVER_CENTRED

! v1.7: prescribed test cloud for solver comparisons. Adds a slab of total vertical
! extinction optical depth test_cld_tau_* spread uniformly in pressure between
! test_cld_p_top and test_cld_p_bot (Pa). Each layer gets tau in proportion to its
! pressure overlap with the slab, so the total is the same at any vertical resolution.
! Cloud asymmetry factor = g_asym (the gas has omega = 0, so g_asym only acts here).
logical :: do_test_cloud    = .false.
real    :: test_cld_p_top   = 5.0e3
real    :: test_cld_p_bot   = 1.5e4
real    :: test_cld_tau_sw  = 0.0
real    :: test_cld_tau_lw  = 0.0
real    :: test_cld_ssa_sw  = 0.99
real    :: test_cld_ssa_lw  = 0.5
! v1.12.2: SW test-cloud asymmetry factor; <= -1 (default) means g_asym (v1.7 behaviour)
real    :: test_cld_g_sw    = -2.0

! v1.13: multi-band SW (adding solver only). Per-band inputs; a negative value (g: <= -1)
! means "use the single-band value" (sw_abs_a, sw_sca_a, test_cld_*_sw, and for the
! condensate cloud the optics-table row sw<b> if present, else cld_Q_sw_eff/cld_ssa_sw/cld_g_sw).
integer, parameter :: MAX_SW_BANDS = 8
integer :: n_sw_bands = 1
real    :: sw_band_frac(MAX_SW_BANDS)         = -1.0   ! share of the insolation in each band (sum = 1)
real    :: sw_abs_a_band(MAX_SW_BANDS)        = -1.0   ! grey gas absorption per band [m2/kg]
real    :: sw_sca_a_band(MAX_SW_BANDS)        = -1.0   ! gas (Rayleigh) scattering per band [m2/kg]
real    :: test_cld_tau_sw_band(MAX_SW_BANDS) = -1.0
real    :: test_cld_ssa_sw_band(MAX_SW_BANDS) = -1.0
real    :: test_cld_g_sw_band(MAX_SW_BANDS)   = -2.0
real    :: cld_Q_sw_band(MAX_SW_BANDS)        = -1.0
real    :: cld_ssa_sw_band(MAX_SW_BANDS)      = -1.0
real    :: cld_g_sw_band(MAX_SW_BANDS)        = -2.0
! resolved per-band values (init) and optics-table band rows (read_cld_optics_table)
real    :: bsw_abs_a(MAX_SW_BANDS), bsw_sca_a(MAX_SW_BANDS)
real    :: btest_tau(MAX_SW_BANDS), btest_ssa(MAX_SW_BANDS), btest_g(MAX_SW_BANDS)
real    :: bcld_Q(MAX_SW_BANDS), bcld_ssa(MAX_SW_BANDS), bcld_g(MAX_SW_BANDS)
logical :: tab_sw_found(MAX_SW_BANDS) = .false.
real    :: tab_Q_sw(MAX_SW_BANDS), tab_ssa_sw(MAX_SW_BANDS), tab_g_sw(MAX_SW_BANDS), tab_lam_sw(MAX_SW_BANDS)
integer :: id_swup_toa_b(MAX_SW_BANDS) = 0, id_swdn_sfc_b(MAX_SW_BANDS) = 0
integer :: id_flux_sw_down_b(MAX_SW_BANDS) = 0, id_tdt_solar_b(MAX_SW_BANDS) = 0

! v1.14: multi-band ("picket fence") LW, DDA/Toon89 only. lw_band_frac(b) is the fixed share of
! pi B(T) emitted in band b (sum = 1). Unset values (< 0; g <= -1) use the single-band ones.
integer, parameter :: MAX_LW_BANDS = 8
integer :: n_lw_bands = 1
real    :: lw_band_frac(MAX_LW_BANDS)         = -1.0
real    :: lw_abs_a_band(MAX_LW_BANDS)        = -1.0
real    :: lw_sca_a_band(MAX_LW_BANDS)        = -1.0
real    :: test_cld_tau_lw_band(MAX_LW_BANDS) = -1.0
real    :: test_cld_ssa_lw_band(MAX_LW_BANDS) = -1.0
real    :: cld_Q_lw_band(MAX_LW_BANDS)        = -1.0
real    :: cld_ssa_lw_band(MAX_LW_BANDS)      = -1.0
real    :: cld_g_lw_band(MAX_LW_BANDS)        = -2.0
real    :: blw_abs_a(MAX_LW_BANDS), blw_sca_a(MAX_LW_BANDS), blw_test_tau(MAX_LW_BANDS), blw_test_ssa(MAX_LW_BANDS)
real    :: blw_cld_Q(MAX_LW_BANDS), blw_cld_ssa(MAX_LW_BANDS), blw_cld_g(MAX_LW_BANDS)
logical :: tab_lw_found(MAX_LW_BANDS) = .false.
real    :: tab_Q_lw(MAX_LW_BANDS), tab_ssa_lw(MAX_LW_BANDS), tab_g_lw(MAX_LW_BANDS), tab_lam_lw(MAX_LW_BANDS)
integer :: id_olr_b(MAX_LW_BANDS) = 0, id_lwdn_sfc_b(MAX_LW_BANDS) = 0, id_tdt_lw_b(MAX_LW_BANDS) = 0

! v1.15: temperature-dependent Planck shares (lw_beta_file) and pressure-dependent band opacity
! kappa_b(p) = lw_abs_a_band(b) (p/lw_p_ref)**lw_alpha_band(b). See the header.
character(len=256) :: lw_beta_file = ''
real    :: lw_alpha_band(MAX_LW_BANDS) = 0.0
real    :: lw_p_ref = 1.0e4
integer :: n_beta = 0
real, allocatable :: beta_T(:), beta_tab(:,:)    ! (n_beta), (n_beta, n_lw_bands)

! ---------------------------------------------------------------------------------
! v1.8: condensate cloud scheme, ported from two_stream_gray_rad (same names and
! defaults; default condensation curve = MgSiO3, Roman & Rauscher 2019)
! ---------------------------------------------------------------------------------
character(len=32) :: cld_species = 'MgSiO3'  ! label only (log messages, diag long names)

! condensation curve: Tcond = cld_B / (cld_A - cld_p_coeff*log10(P_bar) - cld_mh_coeff*log10(cld_mh))
logical :: do_cld_condensation = .false.
real    :: cld_mh       = 100.0    ! non-log metallicity relative to solar
real    :: cld_A        = 13.43    ! intercept (MgSiO3)
real    :: cld_B        = 28665.0  ! slope in 1/T, K (MgSiO3)
real    :: cld_p_coeff  = 1.0      ! coefficient on log10(P_bar)
real    :: cld_mh_coeff = 1.0      ! coefficient on log10(cld_mh)
real, parameter :: pa_per_bar = 1.0e5

! cloud vertical extent (applied to cld_flag, which sets the cloud opacity)
!   'none'  : every cell with T < Tcond is cloudy
!   'thick' : from the deepest T < Tcond level up to cld_thick_ptop
!   'thin'  : from the deepest T < Tcond level up cld_thin_nscale pressure
!             scale heights, i.e. to p_base * exp(-cld_thin_nscale)
character(len=16) :: cld_extent = 'none'
real    :: cld_thick_ptop  = 100.0   ! Pa (1 mbar), cloud top for 'thick'
real    :: cld_thin_nscale = 1.0     ! scale heights above cloud base for 'thin'
integer, parameter :: CLD_EXT_NONE = 0, CLD_EXT_THICK = 1, CLD_EXT_THIN = 2
integer :: cld_ext = CLD_EXT_NONE

! v1.9: vapour supply ('constant' | 'excess' | 'cold_trap'; see the header)
character(len=16) :: cld_vapour = 'constant'
integer, parameter :: CLD_VAP_CONSTANT = 0, CLD_VAP_EXCESS = 1, CLD_VAP_COLD_TRAP = 2, CLD_VAP_TRACER = 3
integer :: cld_vap = CLD_VAP_CONSTANT
real    :: cld_f_sed = 1.0                     ! 'cold_trap': sedimentation efficiency (A&M 2001)
real, parameter :: cld_log10_rsat_max = 30.0   ! clamp on log10(r_sat) (avoids overflow)

! cloud optical depth (Roman & Rauscher 2019, ApJ 872, 1, Eqs. 1-2)
logical :: do_cld_lw_opacity = .false.
logical :: do_cld_sw_opacity = .false.
real    :: cld_x_gas    = 0.0     ! mole fraction of the condensible gas (chi_g)
real    :: cld_mu_gas   = 100.39  ! molecular weight of the condensible species, g/mol (MgSiO3)
real    :: cld_Q_lw_eff = 0.01    ! particle extinction efficiency, LW (Q_e,LW)
real    :: cld_Q_sw_eff = 0.01    ! particle extinction efficiency, SW (Q_e,SW)
real    :: cld_f_cond   = 0.1     ! fraction of the condensible gas that forms condensate
real    :: cld_r_part   = 0.2e-6  ! particle radius, m
real    :: cld_rho_part = 3200.0  ! particle density, kg/m^3 (MgSiO3, R&R 2019 Table 2)

! cloud single-scattering albedo and asymmetry factor per band. The cloud layer tau
! (extinction) is split into scattering cld_ssa_* tau and absorption (1 - cld_ssa_*) tau.
! Defaults: pure absorber (reproduces the grey cloud opacity).
real    :: cld_ssa_sw = 0.0
real    :: cld_ssa_lw = 0.0
real    :: cld_g_sw   = 0.0
real    :: cld_g_lw   = 0.0

! v1.11: optional table of cloud optical properties (see the header). When set, the
! rows for cld_species at radius cld_r_part replace cld_Q_*_eff, cld_ssa_* and cld_g_*.
character(len=256) :: cld_optics_file = ''
! v1.12.1: species label of the optics rows; '' (default) = cld_species. Lets a species row named
! e.g. 'SiO2_steam_IWm2_3000K' in cld_species_file use the 'SiO2' optics rows.
character(len=64)  :: cld_optics_species = ''
real    :: cld_optics_rtol = 1.0e-3     ! relative tolerance on the radius match
! v1.12: optional table of condensate species (see the header). When set, the row for
! cld_species replaces cld_A, cld_B, cld_p_coeff, cld_mh_coeff, cld_rho_part, cld_mu_gas.
character(len=256) :: cld_species_file = ''

! universal gas constant, J/(kmol K); mu_atm = universal_gas_const / rdgas
real, parameter :: universal_gas_const = 8314.4621

real, allocatable, dimension(:,:,:) :: tcond_cld, cld_flag, cld_cond_flag
real, allocatable, dimension(:,:,:) :: qt_frac_cld, cond_frac_cld    ! v1.9: q_t and e
real, allocatable, dimension(:,:,:) :: mgas_cld, tau_lw_cld, tau_sw_cld
real, allocatable, dimension(:,:)   :: p_cbase_cld, p_ctop_cld   ! Pa, 0 if cloud-free


real, allocatable, dimension(:,:)   :: insolation, p2,  sw_tau_0 !s albedo now defined in mixed_layer_init
real, allocatable, dimension(:,:)   :: pi_B_surf
real, allocatable, dimension(:,:,:) :: pi_B, tdt_rad, tdt_solar
real, allocatable, dimension(:,:,:) :: lw_up, lw_down, lw_flux, &
                                       sw_up, sw_down, sw_down_direct, sw_flux, &
                                       rad_flux
real, allocatable, dimension(:,:,:) :: lw_tau, sw_tau, lw_del_tau, sw_del_tau
real, allocatable, dimension(:,:,:) :: lw_ss_albedo, sw_ss_albedo
real, allocatable, dimension(:,:,:) :: lw_abs_coeff, lw_scatter_coeff, &
                                       sw_abs_coeff, sw_scatter_coeff
real, allocatable, dimension(:,:,:) :: sw_gammab, sw_gammaone, sw_gammatwo, &
                                       sw_gammaminus, sw_gammaplus 
real, allocatable, dimension(:,:,:) :: lw_gammab, lw_gammaone, lw_gammatwo, &
                                       lw_gammaminus, lw_gammaplus 
real, allocatable, dimension(:,:)   :: olr, net_lw_surf, toa_sw_in, &
                                       toa_sw_out, coszen, fracsun


real, save :: pi, deg_to_rad , rad_to_deg

!extras for reading in co2 concentration
logical                             :: do_read_co2=.false.
type(interpolate_type),save         :: co2_interp           ! use external file for co2
character(len=256)                  :: co2_file='co2'       !  file name of co2 file to read
character(len=256)                  :: co2_variable_name='co2'       !  file name of co2 file to read


namelist/two_stream_scatter_rad_nml/ solar_constant, del_sol, del_sw, &
           do_seasonal, solday, equinox_day,  &
           use_time_average_coszen, dt_rad_avg,&
           diabatic_acce,& !Schneider Liu values 
           lw_abs_a, lw_abs_b, lw_abs_c, &
           lw_sca_a, lw_sca_b, lw_sca_c, &
           sw_abs_a, sw_abs_b, &
           sw_sca_a, sw_sca_b, sw_sca_c, &
           gamma, gammaprime, g_asym, &
           do_read_co2, co2_file, co2_variable_name, carbon_conc, &
           sw_optical_depth, &
           do_tl, do_closein, R_stellar, d_stellar, dt_rad, coszen_fixed, &
           two_stream_closure, ghat_factor, half_tau_diffuse, do_delta_scaling, &
           sw_two_stream_closure, lw_two_stream_closure, &
           sw_solver, lw_solver, &
           do_test_cloud, test_cld_p_top, test_cld_p_bot, test_cld_tau_sw, test_cld_tau_lw, &
           test_cld_ssa_sw, test_cld_ssa_lw, test_cld_g_sw, &
           cld_species, &
           do_cld_condensation, cld_mh, cld_A, cld_B, cld_p_coeff, cld_mh_coeff, &
           cld_extent, cld_thick_ptop, cld_thin_nscale, cld_vapour, cld_f_sed, &
           do_cld_lw_opacity, do_cld_sw_opacity, cld_x_gas, cld_mu_gas, &
           cld_Q_lw_eff, cld_Q_sw_eff, cld_f_cond, cld_r_part, cld_rho_part, &
           cld_ssa_sw, cld_ssa_lw, cld_g_sw, cld_g_lw, &
           cld_optics_file, cld_optics_rtol, cld_species_file, cld_optics_species, &
           n_sw_bands, sw_band_frac, sw_abs_a_band, sw_sca_a_band, &
           test_cld_tau_sw_band, test_cld_ssa_sw_band, test_cld_g_sw_band, &
           cld_Q_sw_band, cld_ssa_sw_band, cld_g_sw_band, &
           n_lw_bands, lw_band_frac, lw_abs_a_band, lw_sca_a_band, &
           test_cld_tau_lw_band, test_cld_ssa_lw_band, cld_Q_lw_band, cld_ssa_lw_band, cld_g_lw_band, &
           lw_beta_file, lw_alpha_band, lw_p_ref


!==================================================================================
!-------------------- diagnostics fields -------------------------------

integer :: id_olr, id_swdn_sfc, id_swdn_toa, id_swup_toa, &
           id_net_lw_surf, id_lwdn_sfc, &
           id_lwup_sfc, id_tdt_rad, id_tdt_solar, id_flux_rad, id_flux_lw, &
           id_flux_sw, id_coszen, id_fracsun, &
           id_flux_lw_up, id_flux_lw_down, id_flux_sw_up, id_flux_sw_down, &
           id_flux_sw_down_direct, id_co2, &
           id_tcond_cld, id_cld_cond_flag, id_cld_flag, id_p_cbase_cld, id_p_ctop_cld, &
           id_mgas_cld, id_tau_lw_cld, id_tau_sw_cld, id_qt_frac_cld, id_cond_frac_cld, id_rad_p_half

character(len=18), parameter :: mod_name = 'two_stream_scatter'

real :: missing_value = -999.


contains


! ==================================================================================
! ==================================================================================


subroutine two_stream_scatter_rad_init(is, ie, js, je, num_levels, axes, Time, lonb, latb, dt_real)

!-------------------------------------------------------------------------------------
integer, intent(in), dimension(4) :: axes
type(time_type), intent(in)       :: Time
integer, intent(in)               :: is, ie, js, je, num_levels
real ,dimension(:,:),intent(in),optional :: lonb,latb !s Changed to 2d arrays as 2013 interpolator expects this.
real, intent(in)                  :: dt_real !s atmospheric timestep, used for radiation averaging
!-------------------------------------------------------------------------------------
integer, dimension(3) :: half = (/1,2,4/)
integer :: ierr, io, unit
logical :: sw_preset, lw_preset
!-----------------------------------------------------------------------------------------
! read namelist and copy to logfile

unit = open_file ('input.nml', action='read')
ierr=1
do while (ierr /= 0)
   read  (unit, nml=two_stream_scatter_rad_nml, iostat=io, end=10)
   ierr = check_nml_error (io, 'two_stream_scatter_rad_nml')
enddo
10 call close_file (unit)

unit = open_file ('logfile.out', action='append')
if ( mpp_pe() == 0 ) then
  write (unit,'(/,80("="),/(a))') trim(version), trim(tag)
  write (unit, nml=two_stream_scatter_rad_nml)
endif
call close_file (unit)

pi         = 4. * atan(1.)
deg_to_rad = pi/180.
rad_to_deg = 180./pi

call astronomy_init

! v1.12 / v1.11: condensate species and cloud optics from tables, before every check below
! (which then apply to the table values). The species table also sets cld_rho_part and
! cld_mu_gas, which the optics table does not.
if (len_trim(cld_species_file) > 0) call read_cld_species_table()
tab_sw_found = .false.; tab_lw_found = .false.
if (len_trim(cld_optics_file) > 0) call read_cld_optics_table()

if (do_closein .and. .not. do_tl) then
  call error_mesg('two_stream_scatter_rad','do_closein requires do_tl = .true.', FATAL)
endif
if (do_tl .and. do_seasonal) then
  call error_mesg('two_stream_scatter_rad','do_tl and do_seasonal are mutually exclusive.', FATAL)
endif
if (coszen_fixed > 1.0) then
  call error_mesg('two_stream_scatter_rad','coszen_fixed must be <= 1.', FATAL)
endif
if (coszen_fixed > 0.0 .and. (do_tl .or. do_seasonal)) then
  call error_mesg('two_stream_scatter_rad', &
       'coszen_fixed only applies to the default insolation branch; ignored with do_tl/do_seasonal.', NOTE)
endif
if (len_trim(sw_two_stream_closure) == 0) sw_two_stream_closure = two_stream_closure
if (len_trim(lw_two_stream_closure) == 0) lw_two_stream_closure = two_stream_closure
call set_closure(sw_two_stream_closure, sw_gamma, sw_gammaprime, sw_ghat_factor, sw_preset)
call set_closure(lw_two_stream_closure, lw_gamma, lw_gammaprime, lw_ghat_factor, lw_preset)
if ((sw_preset .or. lw_preset) .and. half_tau_diffuse) then
  half_tau_diffuse = .false.
  call error_mesg('two_stream_scatter_rad', &
       'closure preset given: half_tau_diffuse set to .false. (Eq. 5.30 normalisation).', NOTE)
endif
if (half_tau_diffuse) then
  tau_fac = 0.5
else
  tau_fac = 1.0
endif
if (ghat_factor <= 0.0) call error_mesg('two_stream_scatter_rad','ghat_factor must be > 0.', FATAL)
if (mpp_pe() == 0) then
  write(*,'(a,3f9.5)') ' two_stream_scatter_rad: SW closure '//trim(sw_two_stream_closure)// &
       '  gamma, gammaprime, ghat_factor =', sw_gamma, sw_gammaprime, sw_ghat_factor
  write(*,'(a,3f9.5)') ' two_stream_scatter_rad: LW closure '//trim(lw_two_stream_closure)// &
       '  gamma, gammaprime, ghat_factor =', lw_gamma, lw_gammaprime, lw_ghat_factor
  write(*,'(a,l2,a,l2)') ' two_stream_scatter_rad: half_tau_diffuse =', half_tau_diffuse, &
       '   do_delta_scaling =', do_delta_scaling
endif
if (g_asym <= -1.0 .or. g_asym >= 1.0) call error_mesg('two_stream_scatter_rad','g_asym must lie in (-1, 1).', FATAL)

! v1.7 solver choice
select case (uppercase(trim(sw_solver)))
case ('CENTRED', 'CENTERED')
  sw_solver_flag = SOLVER_CENTRED
case ('ADDING')
  sw_solver_flag = SOLVER_ADDING
case default
  call error_mesg('two_stream_scatter_rad','"'//trim(sw_solver)//'" is not a valid sw_solver (centred, adding).', FATAL)
end select
select case (uppercase(trim(lw_solver)))
case ('CENTRED', 'CENTERED')
  lw_solver_flag = SOLVER_CENTRED
case ('TOON89', 'TOON')
  lw_solver_flag = SOLVER_TOON89
case ('DDA')
  lw_solver_flag = SOLVER_DDA
case default
  call error_mesg('two_stream_scatter_rad','"'//trim(lw_solver)//'" is not a valid lw_solver (centred, toon89, dda).', FATAL)
end select
if ((sw_solver_flag /= SOLVER_CENTRED .or. lw_solver_flag /= SOLVER_CENTRED) .and. do_delta_scaling) then
  call error_mesg('two_stream_scatter_rad', &
       'sw_solver/lw_solver adding, toon89, dda apply their own delta scaling; do_delta_scaling only '// &
       'affects bands using the centred solver.', NOTE)
endif
if (mpp_pe() == 0) then
  write(*,'(a)') ' two_stream_scatter_rad: sw_solver = '//trim(sw_solver)//', lw_solver = '//trim(lw_solver)
endif
if (do_test_cloud) then
  if (test_cld_p_bot <= test_cld_p_top .or. test_cld_p_top < 0.0) &
    call error_mesg('two_stream_scatter_rad','test cloud needs 0 <= test_cld_p_top < test_cld_p_bot.', FATAL)
  if (test_cld_tau_sw < 0.0 .or. test_cld_tau_lw < 0.0) &
    call error_mesg('two_stream_scatter_rad','test_cld_tau_sw/lw must be >= 0.', FATAL)
  if (test_cld_ssa_sw < 0.0 .or. test_cld_ssa_sw > 1.0 .or. test_cld_ssa_lw < 0.0 .or. test_cld_ssa_lw > 1.0) &
    call error_mesg('two_stream_scatter_rad','test_cld_ssa_sw/lw must lie in [0, 1].', FATAL)
  if (test_cld_g_sw > -1.0) then
    if (test_cld_g_sw >= 1.0) call error_mesg('two_stream_scatter_rad','test_cld_g_sw must lie in (-1, 1).', FATAL)
    if (sw_solver_flag == SOLVER_CENTRED) call error_mesg('two_stream_scatter_rad', &
         'test_cld_g_sw needs sw_solver = "adding" (the centred solver has one g per band).', FATAL)
  endif
  if (mpp_pe() == 0) write(*,'(a,2f10.1,a,2f9.3,a,2f7.4)') ' two_stream_scatter_rad: test cloud p (Pa) =', &
       test_cld_p_top, test_cld_p_bot, '  tau sw, lw =', test_cld_tau_sw, test_cld_tau_lw, &
       '  ssa sw, lw =', test_cld_ssa_sw, test_cld_ssa_lw
endif

! v1.8 condensate clouds
if (do_cld_condensation) then
  if (cld_mh <= 0.0) call error_mesg('two_stream_scatter_rad','cld_mh must be positive (non-log metallicity).', FATAL)
  if (cld_B <= 0.0)  call error_mesg('two_stream_scatter_rad','cld_B must be positive.', FATAL)
endif
select case (uppercase(trim(cld_extent)))
case ('NONE')
  cld_ext = CLD_EXT_NONE
case ('THICK')
  cld_ext = CLD_EXT_THICK
case ('THIN')
  cld_ext = CLD_EXT_THIN
case default
  call error_mesg('two_stream_scatter_rad','cld_extent must be "none", "thick" or "thin".', FATAL)
end select
if (cld_ext /= CLD_EXT_NONE .and. .not. do_cld_condensation) &
  call error_mesg('two_stream_scatter_rad','cld_extent /= "none" requires do_cld_condensation = .true.', FATAL)
select case (uppercase(trim(cld_vapour)))
case ('CONSTANT')
  cld_vap = CLD_VAP_CONSTANT
case ('EXCESS')
  cld_vap = CLD_VAP_EXCESS
case ('COLD_TRAP')
  cld_vap = CLD_VAP_COLD_TRAP
case ('TRACER')
  cld_vap = CLD_VAP_TRACER
case default
  call error_mesg('two_stream_scatter_rad','cld_vapour must be "constant", "excess", "cold_trap" or "tracer".', FATAL)
end select
if (cld_vap == CLD_VAP_TRACER .and. cld_x_gas <= 0.0) &
  call error_mesg('two_stream_scatter_rad','cld_vapour = "tracer" requires cld_x_gas > 0 (it sets x_sat).', FATAL)
if (cld_vap /= CLD_VAP_CONSTANT .and. .not. do_cld_condensation) &
  call error_mesg('two_stream_scatter_rad','cld_vapour /= "constant" requires do_cld_condensation = .true.', FATAL)
if (cld_vap /= CLD_VAP_CONSTANT .and. cld_p_coeff <= 0.0) &
  call error_mesg('two_stream_scatter_rad','cld_vapour /= "constant" requires cld_p_coeff > 0.', FATAL)
if (cld_f_sed < 0.0) call error_mesg('two_stream_scatter_rad','cld_f_sed must be >= 0.', FATAL)
if (cld_thick_ptop <= 0.0 .or. cld_thin_nscale <= 0.0) &
  call error_mesg('two_stream_scatter_rad','cld_thick_ptop and cld_thin_nscale must be positive.', FATAL)
if ((do_cld_lw_opacity .or. do_cld_sw_opacity) .and. .not. do_cld_condensation) &
  call error_mesg('two_stream_scatter_rad','do_cld_lw_opacity/do_cld_sw_opacity require do_cld_condensation = .true.', FATAL)
if (do_cld_sw_opacity .and. uppercase(trim(sw_optical_depth)) /= 'GENERIC') &
  call error_mesg('two_stream_scatter_rad','do_cld_sw_opacity requires sw_optical_depth = "generic".', FATAL)
if (do_cld_lw_opacity .or. do_cld_sw_opacity) then
  if (cld_r_part <= 0.0 .or. cld_rho_part <= 0.0 .or. cld_mu_gas <= 0.0) &
    call error_mesg('two_stream_scatter_rad','cld_r_part, cld_rho_part and cld_mu_gas must be positive.', FATAL)
  if (cld_Q_lw_eff < 0.0 .or. cld_Q_sw_eff < 0.0) &
    call error_mesg('two_stream_scatter_rad','cld_Q_lw_eff and cld_Q_sw_eff must be non-negative.', FATAL)
  if (cld_x_gas < 0.0 .or. cld_f_cond < 0.0 .or. cld_f_cond > 1.0) &
    call error_mesg('two_stream_scatter_rad','cld_x_gas must be non-negative and cld_f_cond must be in [0,1].', FATAL)
  if (rdgas <= 0.0) &
    call error_mesg('two_stream_scatter_rad','rdgas must be positive (mean molecular weight for the cloud opacity).', FATAL)
  if (cld_ssa_sw < 0.0 .or. cld_ssa_sw > 1.0 .or. cld_ssa_lw < 0.0 .or. cld_ssa_lw > 1.0) &
    call error_mesg('two_stream_scatter_rad','cld_ssa_sw/lw must lie in [0, 1].', FATAL)
  if (cld_g_sw <= -1.0 .or. cld_g_sw >= 1.0 .or. cld_g_lw <= -1.0 .or. cld_g_lw >= 1.0) &
    call error_mesg('two_stream_scatter_rad','cld_g_sw/lw must lie in (-1, 1).', FATAL)
endif
! the centred solver has one g per band (g_asym); a scattering cloud with another g needs a v1.7 solver
if (do_cld_sw_opacity .and. sw_solver_flag == SOLVER_CENTRED .and. cld_ssa_sw > 0.0 .and. cld_g_sw /= g_asym) &
  call error_mesg('two_stream_scatter_rad','scattering SW cloud with cld_g_sw /= g_asym needs sw_solver = "adding".', FATAL)
if (do_cld_lw_opacity .and. lw_solver_flag == SOLVER_CENTRED .and. cld_ssa_lw > 0.0 .and. cld_g_lw /= g_asym) &
  call error_mesg('two_stream_scatter_rad','scattering LW cloud with cld_g_lw /= g_asym needs lw_solver = "dda" or "toon89".', FATAL)
if (do_cld_condensation .and. mpp_pe() == 0) then
  write(*,'(a)') ' two_stream_scatter_rad: '//trim(cld_species)//' clouds, extent '//trim(cld_extent)// &
       ', vapour '//trim(cld_vapour)
  if (cld_vap == CLD_VAP_COLD_TRAP) write(*,'(a,f9.4)') ' two_stream_scatter_rad: cold trap, cld_f_sed =', cld_f_sed
  if (do_cld_sw_opacity) write(*,'(a,3f9.4)') ' two_stream_scatter_rad: cloud SW Q, ssa, g =', &
       cld_Q_sw_eff, cld_ssa_sw, cld_g_sw
  if (do_cld_lw_opacity) write(*,'(a,3f9.4)') ' two_stream_scatter_rad: cloud LW Q, ssa, g =', &
       cld_Q_lw_eff, cld_ssa_lw, cld_g_lw
endif

if(dt_rad_avg .le. 0) dt_rad_avg = dt_real !s if dt_rad_avg is set to a value in nml then it will be used instead of dt_real

if (dt_rad > 0.0) then
  rad_step_interval = nint(dt_rad / dt_real)
  if (rad_step_interval < 1 .or. abs(rad_step_interval*dt_real - dt_rad) > 1.e-6*dt_rad) then
    call error_mesg('two_stream_scatter_rad','dt_rad must be a positive multiple of the model timestep.', FATAL)
  endif
else
  rad_step_interval = 1
endif
rad_step_counter = 0
id_clock_rad = mpp_clock_id('Two-stream scatter radiation')

if(do_read_co2)then
   call interpolator_init (co2_interp, trim(co2_file)//'.nc', lonb, latb, data_out_of_bounds=(/ZERO/))
endif

if (uppercase(trim(sw_optical_depth)) == 'TRANSPARENT') then 
  sw_flag = sw_TRANSPARENT
elseif (uppercase(trim(sw_optical_depth)) == 'GENERIC') then
  sw_flag = sw_GENERIC
else
  call error_mesg('two_stream_scatter_rad','"'//trim(sw_optical_depth)//'"'//' is not a valid sw parametrisation.', FATAL)
endif

call setup_sw_bands()
call setup_lw_bands()

initialized = .true.

allocate (sw_tau_0         (ie-is+1, je-js+1))
allocate (insolation       (ie-is+1, je-js+1))
allocate (p2               (ie-is+1, je-js+1))

allocate (pi_B_surf        (ie-is+1, je-js+1))

allocate (pi_B             (ie-is+1, je-js+1, num_levels))
allocate (tdt_rad          (ie-is+1, je-js+1, num_levels))
allocate (tdt_solar        (ie-is+1, je-js+1, num_levels))

allocate (lw_up            (ie-is+1, je-js+1, num_levels+1))
allocate (lw_down          (ie-is+1, je-js+1, num_levels+1))
allocate (lw_flux          (ie-is+1, je-js+1, num_levels+1))
allocate (sw_up            (ie-is+1, je-js+1, num_levels+1))
allocate (sw_down          (ie-is+1, je-js+1, num_levels+1))
allocate (sw_down_direct   (ie-is+1, je-js+1, num_levels+1))
allocate (sw_flux          (ie-is+1, je-js+1, num_levels+1))
allocate (rad_flux         (ie-is+1, je-js+1, num_levels+1))

allocate (lw_tau           (ie-is+1, je-js+1, num_levels+1))
allocate (sw_tau           (ie-is+1, je-js+1, num_levels+1))
allocate (lw_del_tau       (ie-is+1, je-js+1, num_levels))
allocate (sw_del_tau       (ie-is+1, je-js+1, num_levels))

allocate (lw_ss_albedo     (ie-is+1, je-js+1, num_levels))
allocate (sw_ss_albedo     (ie-is+1, je-js+1, num_levels))

allocate (lw_abs_coeff     (ie-is+1, je-js+1, num_levels))
allocate (sw_abs_coeff     (ie-is+1, je-js+1, num_levels))
allocate (lw_scatter_coeff (ie-is+1, je-js+1, num_levels))
allocate (sw_scatter_coeff (ie-is+1, je-js+1, num_levels))

allocate (sw_gammab        (ie-is+1, je-js+1, num_levels))
allocate (sw_gammaminus    (ie-is+1, je-js+1, num_levels))
allocate (sw_gammaplus     (ie-is+1, je-js+1, num_levels))
allocate (sw_gammaone      (ie-is+1, je-js+1, num_levels))
allocate (sw_gammatwo      (ie-is+1, je-js+1, num_levels))

allocate (lw_gammab        (ie-is+1, je-js+1, num_levels))
allocate (lw_gammaminus    (ie-is+1, je-js+1, num_levels))
allocate (lw_gammaplus     (ie-is+1, je-js+1, num_levels))
allocate (lw_gammaone      (ie-is+1, je-js+1, num_levels))
allocate (lw_gammatwo      (ie-is+1, je-js+1, num_levels))

allocate (olr              (ie-is+1, je-js+1))
allocate (net_lw_surf      (ie-is+1, je-js+1))
allocate (toa_sw_in        (ie-is+1, je-js+1))
allocate (toa_sw_out       (ie-is+1, je-js+1))
allocate (coszen           (ie-is+1, je-js+1))
allocate (fracsun          (ie-is+1, je-js+1)) !jp from astronomy.f90 : fraction of sun on surface

if (do_cld_condensation) then
  allocate (tcond_cld      (ie-is+1, je-js+1, num_levels))
  allocate (cld_flag       (ie-is+1, je-js+1, num_levels))
  allocate (cld_cond_flag  (ie-is+1, je-js+1, num_levels))
  allocate (qt_frac_cld    (ie-is+1, je-js+1, num_levels))
  allocate (cond_frac_cld  (ie-is+1, je-js+1, num_levels))
  allocate (p_cbase_cld    (ie-is+1, je-js+1))
  allocate (p_ctop_cld     (ie-is+1, je-js+1))
endif
if (do_cld_lw_opacity .or. do_cld_sw_opacity) then
  allocate (mgas_cld       (ie-is+1, je-js+1, num_levels))
  allocate (tau_lw_cld     (ie-is+1, je-js+1, num_levels))
  allocate (tau_sw_cld     (ie-is+1, je-js+1, num_levels))
  tau_lw_cld = 0.0
  tau_sw_cld = 0.0
endif


!-----------------------------------------------------------------------
!------------ initialize diagnostic fields ---------------

    id_olr = &
    register_diag_field ( mod_name, 'olr', axes(1:2), Time, &
               'outgoing longwave radiation', &
               'W/m2', missing_value=missing_value               )
    id_swdn_sfc = &
    register_diag_field ( mod_name, 'swdn_sfc', axes(1:2), Time, &
               'Absorbed SW at surface', &
               'W/m2', missing_value=missing_value               )
    id_swdn_toa = &
    register_diag_field ( mod_name, 'swdn_toa', axes(1:2), Time, &
               'SW flux down at TOA', &
               'W/m2', missing_value=missing_value               )
    id_swup_toa = &
    register_diag_field ( mod_name, 'swup_toa', axes(1:2), Time, &
                'SW flux up at TOA', &
                'W/m2', missing_value=missing_value               )
    id_lwup_sfc = &
    register_diag_field ( mod_name, 'lwup_sfc', axes(1:2), Time, &
               'LW flux up at surface', &
               'W/m2', missing_value=missing_value               )

    id_lwdn_sfc = &
    register_diag_field ( mod_name, 'lwdn_sfc', axes(1:2), Time, &
               'LW flux down at surface', &
               'W/m2', missing_value=missing_value               )

    id_net_lw_surf = &
    register_diag_field ( mod_name, 'net_lw_surf', axes(1:2), Time, &
               'Net upward LW flux at surface', &
               'W/m2', missing_value=missing_value               )

    id_tdt_rad = &
        register_diag_field ( mod_name, 'tdt_rad', axes(1:3), Time, &
               'Temperature tendency due to radiation', &
               'K/s', missing_value=missing_value               )

    id_tdt_solar = &
        register_diag_field ( mod_name, 'tdt_solar', axes(1:3), Time, &
               'Temperature tendency due to solar radiation', &
               'K/s', missing_value=missing_value               )

    id_flux_rad = &
        register_diag_field ( mod_name, 'flux_rad', axes(half), Time, &
               'Total radiative flux (positive up)', &
               'W/m^2', missing_value=missing_value               )
    id_flux_lw = &
        register_diag_field ( mod_name, 'flux_lw', axes(half), Time, &
               'Net longwave radiative flux (positive up)', &
               'W/m^2', missing_value=missing_value               )
    id_flux_sw = &
        register_diag_field ( mod_name, 'flux_sw', axes(half), Time, &
               'Net shortwave radiative flux (positive up)', &
               'W/m^2', missing_value=missing_value               )

    id_rad_p_half = &
        register_diag_field ( mod_name, 'rad_p_half', axes(half), Time, &
               'Interface pressure used by radiation', 'Pa', missing_value=missing_value )

    id_flux_lw_up = &
        register_diag_field ( mod_name, 'flux_lw_up', axes(half), Time, &
               'Upward longwave radiative flux (positive up)', &
               'W/m^2', missing_value=missing_value               )
    id_flux_lw_down = &
        register_diag_field ( mod_name, 'flux_lw_down', axes(half), Time, &
               'Downward longwave radiative flux (positive down)', &
               'W/m^2', missing_value=missing_value               )
    id_flux_sw_up = &
        register_diag_field ( mod_name, 'flux_sw_up', axes(half), Time, &
               'Upward shortwave radiative flux (positive up)', &
               'W/m^2', missing_value=missing_value               )
    id_flux_sw_down = &
        register_diag_field ( mod_name, 'flux_sw_down', axes(half), Time, &
               'Downward (diffuse) shortwave radiative flux (positive down)', &
               'W/m^2', missing_value=missing_value               )
    id_flux_sw_down_direct = &
        register_diag_field ( mod_name, 'flux_sw_down_direct', axes(half), Time, &
               'Downward direct shortwave radiative flux (positive down)', &
               'W/m^2', missing_value=missing_value               )

    id_coszen  = &
               register_diag_field ( mod_name, 'coszen', axes(1:2), Time, &
                 'cosine of zenith angle', &
                 'none', missing_value=missing_value      )
    id_fracsun  = &
               register_diag_field ( mod_name, 'fracsun', axes(1:2), Time, &
                 'daylight fraction of time interval', &
                 'none', missing_value=missing_value      )

    id_co2  = &
               register_diag_field ( mod_name, 'co2', Time, &
                 'co2 concentration', &
                 'ppmv', missing_value=missing_value      )

    ! v1.8 condensate cloud diagnostics (same names as two_stream_gray_rad)
    id_tcond_cld = &
    register_diag_field ( mod_name, 'cld_tcond', axes(1:3), Time, &
               trim(cld_species)//' condensation temperature', &
               'K', missing_value=missing_value               )
    id_cld_cond_flag = &
    register_diag_field ( mod_name, 'cld_cond_flag', axes(1:3), Time, &
               trim(cld_species)//' condensation flag before vertical-extent limit (1 where T < Tcond)', &
               'none', missing_value=missing_value            )
    id_cld_flag = &
    register_diag_field ( mod_name, 'cld_flag', axes(1:3), Time, &
               trim(cld_species)//' cloud flag after vertical-extent limit (used by radiation)', &
               'none', missing_value=missing_value            )
    id_p_cbase_cld = &
    register_diag_field ( mod_name, 'cld_p_cbase', axes(1:2), Time, &
               trim(cld_species)//' cloud base pressure (0 if cloud-free)', &
               'Pa', missing_value=missing_value              )
    id_p_ctop_cld = &
    register_diag_field ( mod_name, 'cld_p_ctop', axes(1:2), Time, &
               trim(cld_species)//' cloud top pressure (0 if cloud-free)', &
               'Pa', missing_value=missing_value              )
    id_qt_frac_cld = &
    register_diag_field ( mod_name, 'cld_qt_frac', axes(1:3), Time, &
               trim(cld_species)//' total condensible (vapour + condensate), fraction of cld_x_gas (v1.9)', &
               'none', missing_value=missing_value            )
    id_cond_frac_cld = &
    register_diag_field ( mod_name, 'cld_cond_frac', axes(1:3), Time, &
               trim(cld_species)//' condensing fraction of cld_x_gas used for the cloud mass (v1.9)', &
               'none', missing_value=missing_value            )
    id_mgas_cld = &
    register_diag_field ( mod_name, 'cld_mgas', axes(1:3), Time, &
               'Mass of condensible gas ('//trim(cld_species)//' cloud) per unit area in cloudy cells', &
               'kg/m2', missing_value=missing_value            )
    id_tau_lw_cld = &
    register_diag_field ( mod_name, 'cld_tau_lw', axes(1:3), Time, &
               trim(cld_species)//' cloud LW extinction optical depth per layer', &
               'none', missing_value=missing_value            )
    id_tau_sw_cld = &
    register_diag_field ( mod_name, 'cld_tau_sw', axes(1:3), Time, &
               trim(cld_species)//' cloud SW extinction optical depth per layer', &
               'none', missing_value=missing_value            )

    call register_sw_band_diags(axes, Time)
    call register_lw_band_diags(axes, Time)

return
end subroutine two_stream_scatter_rad_init

! ==================================================================================

subroutine two_stream_scatter_rad (is, js, ie, je, Time_diag, lat, lon, &
                                   p_half, p_full, &
                                   t_surf, t, tdt, net_surf_sw_down, surf_lw_down, albedo, q, x_cld)


integer, intent(in)                 :: is, js, ie, je
type(time_type), intent(in)         :: Time_diag
real, intent(in), dimension(:,:)    :: lat, lon, albedo
real, intent(out), dimension(:,:)   :: net_surf_sw_down
real, intent(out), dimension(:,:)   :: surf_lw_down
real, intent(in), dimension(:,:,:)  :: t, q,  p_half, p_full
real, intent(in), dimension(:,:,:), optional :: x_cld   ! v1.10: condensible vapour mole fraction (tracer)
real, intent(in), dimension(:,:)    :: t_surf
real, intent(inout), dimension(:,:,:) :: tdt
integer :: i, j, k, n, dyofyr

integer :: seconds, year_in_s, days
real :: r_seconds, frac_of_day, frac_of_year, gmt, time_since_ae, rrsun, day_in_s, r_solday, r_total_seconds, r_days, r_dt_rad_avg, dt_rad_radians
logical :: used

real ,dimension(size(q,1),size(q,2),size(q,3)) :: co2f
real ,dimension(size(q,1),size(q,2),size(q,3)) :: ext_tmp   ! extinction coefficient (abs + sca)
real :: g_eff, ghat                                          ! delta-scaled g, ghat = ghat_factor*g_eff
real, dimension(size(q,3))   :: g_col                        ! v1.7 solvers: per-layer asymmetry factor
real ,dimension(size(q,1),size(q,2),size(q,3)) :: gsca      ! v1.8: sum of g_i * sca_i (per-layer g numerator)
logical :: use_g_lay                                         ! v1.8: per-layer g needed in this band
logical :: test_g_sw                                         ! v1.12.2: SW test cloud with its own g
integer :: b                                                 ! v1.13: SW band index
real, dimension(size(q,1),size(q,2),size(q,3))   :: tau_sw_b             ! v1.13: band cloud tau
real, dimension(size(q,1),size(q,2),size(q,3)+1) :: bdir, bdn, bup       ! v1.13: band fluxes
real, dimension(size(q,1),size(q,2),size(q,3))   :: tdt_b                ! v1.13: band heating
real, dimension(size(q,3))   :: b_top_col, b_bot_col         ! v1.7 LW: B = sigma T^4/pi at layer top and bottom
real, dimension(size(q,1),size(q,2),size(q,3)) :: afac      ! v1.15: layer-mean (p/lw_p_ref)**alpha
real :: a1                                                    ! v1.15: 1 + alpha
logical :: use_beta                                           ! v1.15: Planck shares from lw_beta_file
real :: bsurf                                                 ! v1.15: band surface source (pi B_s share / pi)

! close-in insolation
real :: ci_lat_f, ci_lat_d
real, dimension(size(q,1), size(q,2)) :: lat_tl_insol, ci_rho_dist, ci_J_f, ci_alpha, ci_beta, &
                                         ci_phi, ci_t, ci_l, ci_s, ci_delta1, ci_delta2, ci_J_p

n = size(t,3)

! Radiation timestep: on non-radiation steps reuse the stored heating rate and
! surface fluxes (module arrays from the last full calculation).
rad_step_counter = rad_step_counter + 1
if (rad_step_counter > 1 .and. mod(rad_step_counter-1, rad_step_interval) /= 0) then
  tdt = tdt + tdt_rad
  surf_lw_down     = lw_down(:, :, n+1)
  net_surf_sw_down = (sw_down_direct(:,:,n+1)+sw_down(:, :, n+1)) * (1. - albedo)
  return
endif

call mpp_clock_begin(id_clock_rad)

if(do_read_co2)then
  call interpolator( co2_interp, Time_diag, p_half, co2f, trim(co2_variable_name))
  carbon_conc = maxval(co2f) !Needs maxval just because co2f is a 3d array of a constant, so maxval is just a way to pick out one number
endif

! =================================================================================
! COMPUTE INSOLATION 

! insolation at TOA
if (do_seasonal) then
  ! Seasonal Cycle: Use astronomical parameters to calculate insolation
  call get_time(Time_diag, seconds, days)
  call get_time(length_of_year(), year_in_s)
  r_seconds = real(seconds)
  day_in_s = length_of_day()
  frac_of_day = r_seconds / day_in_s

  if(solday .ge. 0) then
      r_solday=real(solday)
      frac_of_year = (r_solday*day_in_s) / year_in_s
  else
      r_days=real(days)
      r_total_seconds=r_seconds+(r_days*day_in_s)
      frac_of_year = r_total_seconds / year_in_s
  endif

  gmt = abs(mod(frac_of_day, 1.0)) * 2.0 * pi

  time_since_ae = modulo(frac_of_year-equinox_day, 1.0) * 2.0 * pi

  if(use_time_average_coszen) then

     r_dt_rad_avg=real(dt_rad_avg)
     dt_rad_radians = (r_dt_rad_avg/day_in_s)*2.0*pi

     call diurnal_solar(lat, lon, gmt, time_since_ae, coszen, fracsun, rrsun, dt_rad_radians)
  else
     call diurnal_solar(lat, lon, gmt, time_since_ae, coszen, fracsun, rrsun)
  end if

  insolation = solar_constant * coszen

else if (do_tl) then
  ! Tidally locked: substellar point fixed at lat = 0, lon = 0

  if (do_closein) then
    ! finite stellar disc (close-in planet)
    lat_tl_insol = asin(cos(lat)*cos(lon)) + pi/2

    ci_lat_f = acos((radius + R_stellar) / d_stellar)
    ci_lat_d = acos((radius - R_stellar) / d_stellar)

    ci_rho_dist = sqrt(d_stellar**2 + radius**2 - 2*d_stellar*radius*cos(lat_tl_insol))

    ! J_f: fully illuminated region
    ci_J_f = (d_stellar*cos(lat_tl_insol) - radius) * R_stellar**2 / ci_rho_dist**3

    ! J_p: partially illuminated region
    ci_alpha  = acos((d_stellar*cos(lat_tl_insol) - radius) / ci_rho_dist)
    ci_beta   = pi/2 - ci_alpha
    ci_phi    = asin(R_stellar / ci_rho_dist)
    ci_t      = ci_rho_dist * cos(ci_phi)
    ci_l      = ci_t * sin(ci_phi)
    ci_s      = ci_t * sin(ci_phi) * cos(ci_alpha)
    ci_delta1 = acos(cos(ci_phi)/cos(ci_beta))
    ci_delta2 = acos(tan(ci_beta)/tan(ci_phi))
    ci_J_p    = ci_l*ci_s/pi/ci_t**2 * (pi - ci_delta2 + sin(ci_delta2)*cos(ci_delta2)) &
              + 1/pi * (ci_delta1 - sin(ci_delta1)*cos(ci_delta1))

    where (lat_tl_insol .le. ci_lat_f)
      insolation = solar_constant * (d_stellar/R_stellar)**2 * ci_J_f
    elsewhere ((lat_tl_insol .gt. ci_lat_f) .and. (lat_tl_insol .lt. ci_lat_d))
      insolation = solar_constant * (d_stellar/R_stellar)**2 * ci_J_p
    elsewhere
      insolation = 0.
    endwhere

    ! effective mu for the direct-beam slant path; clipped, since the close-in
    ! flux can exceed S*cos(theta) and remains non-zero beyond the geometric terminator
    coszen = min(max(insolation / solar_constant, 0.0), 1.0)

  else
    ! point-source star
    insolation = max(solar_constant * cos(lat) * cos(lon), 0.0)
    coszen     = insolation / solar_constant       ! = cos(lat)cos(lon) on the dayside: exact
  endif
else
  ! Default: Averaged Earth insolation at all longitudes
  p2          = (1. - 3.*sin(lat)**2)/4.
  insolation  = 0.25 * solar_constant * (1.0 + del_sol * p2 + del_sw * sin(lat))
  if (coszen_fixed > 0.0) then
   coszen = coszen_fixed                      ! slant path set independently of flux
  else
   coszen = insolation / solar_constant
  endif
end if


! =================================================================================
! v1.8 CONDENSATE CLOUDS: flags from the current T, then per-layer optical depths
if (cld_vap == CLD_VAP_TRACER .and. .not. present(x_cld)) &
  call error_mesg('two_stream_scatter_rad', 'cld_vapour = "tracer" but no tracer passed: set '// &
                  'do_sio2_tracer and sio2_cloud_vapour in idealized_moist_phys_nml.', FATAL)
if (do_cld_condensation) then
  if (present(x_cld)) then
    call cld_condensation(p_half, t, Time_diag, x_cld)
  else
    call cld_condensation(p_half, t, Time_diag)
  endif
endif
if (do_cld_lw_opacity .or. do_cld_sw_opacity) call cld_opacity(p_half, Time_diag)


! =================================================================================
! COMPUTE SHORTWAVE RADIATION

! zero fluxes before starting 
sw_down_direct = 0.0
sw_up          = 0.0
sw_down        = 0.0
sw_scatter_coeff = 0.0
sw_abs_coeff     = 0.0
sw_ss_albedo     = 0.0 


select case (sw_flag)
case(sw_TRANSPARENT)
  ! just reflect at surface (direct down is reflected into diffuse up)
  do k = 1, n+1
    sw_down_direct(:,:,k) = insolation(:,:)
  enddo 
  do k = 1, n+1
    sw_up(:,:,k) = albedo(:,:) * sw_down_direct(:,:,n+1)
  enddo 

case(sw_GENERIC)
  if (n_sw_bands > 1) then
  ! v1.13: multi-band SW. Band b gets sw_band_frac(b) of the insolation and its own gas
  ! absorption, gas (Rayleigh) scattering, test-cloud and condensate-cloud optics; the
  ! adding solver runs once per band and the band fluxes are summed into sw_down_direct,
  ! sw_down and sw_up, so everything downstream sees only the totals. Gas scatters with
  ! g_asym; the clouds with their own g through the per-layer g path (layer_g).
  do b = 1, n_sw_bands
    sw_scatter_coeff = bsw_sca_a(b) + sw_sca_b * q
    sw_abs_coeff     = bsw_abs_a(b) + sw_abs_b * q
    gsca = g_asym * sw_scatter_coeff
    if (do_test_cloud) then
      call add_test_cloud(p_half, btest_tau(b), btest_ssa(b), sw_abs_coeff, sw_scatter_coeff)
      call add_test_cloud_g(p_half, btest_tau(b), btest_ssa(b), btest_g(b), gsca)
    endif
    if (do_cld_sw_opacity) then
      tau_sw_b = bcld_Q(b) * (3.0*cld_f_cond/(4.0*cld_r_part*cld_rho_part)) * mgas_cld
      call add_cloud_optics(p_half, tau_sw_b, bcld_ssa(b), bcld_g(b), sw_abs_coeff, sw_scatter_coeff, gsca)
    endif
    ext_tmp = sw_abs_coeff + sw_scatter_coeff
    sw_ss_albedo = 0.0
    where (ext_tmp .ne. 0.0) sw_ss_albedo = sw_scatter_coeff / ext_tmp
    sw_del_tau = 1 / grav * ext_tmp * (p_half(:,:,1:n) - p_half(:,:,2:n+1))   ! negative
    do i = 1, (ie-is+1)
      do j = 1, (je-js+1)
        call layer_g(gsca(i,j,:), sw_scatter_coeff(i,j,:), g_col)
        call sw_adding_col(n, -sw_del_tau(i,j,:), sw_ss_albedo(i,j,:), g_col, coszen(i,j), &
                           sw_band_frac(b)*insolation(i,j), albedo(i,j), bdir(i,j,:), bdn(i,j,:), bup(i,j,:))
        where (bdir(i,j,:) < 1.e-20*insolation(i,j)) bdir(i,j,:) = 0.0
      enddo
    enddo
    sw_down_direct = sw_down_direct + bdir
    sw_down        = sw_down + bdn
    sw_up          = sw_up + bup
    if (id_swup_toa_b(b) > 0) used = send_data(id_swup_toa_b(b), bup(:,:,1), Time_diag)
    if (id_swdn_sfc_b(b) > 0) used = send_data(id_swdn_sfc_b(b), &
                                               (bdir(:,:,n+1) + bdn(:,:,n+1))*(1. - albedo), Time_diag)
    if (id_flux_sw_down_b(b) > 0) used = send_data(id_flux_sw_down_b(b), bdir + bdn, Time_diag)
    if (id_tdt_solar_b(b) > 0) then
      do k = 1, n
        tdt_b(:,:,k) = ((bup(:,:,k+1) - bdn(:,:,k+1) - bdir(:,:,k+1)) - (bup(:,:,k) - bdn(:,:,k) - bdir(:,:,k))) &
                       * grav/(cp_air*(p_half(:,:,k+1) - p_half(:,:,k)))
      enddo
      used = send_data(id_tdt_solar_b(b), tdt_b, Time_diag)
    endif
  enddo
  else  ! one SW band (v1.12 code, unchanged)
  ! Absorption and scattering in shortwave applied to both the upward and 
  ! downward beams. Total SW flux is made up of three components: a downward 
  ! direct component, and upward and downward diffuse components. Direct 
  ! radiation impinging on the surface is reflected into the upward diffuse 
  ! beam. 
  ! 
  ! First order differencing is applied to derivatives w.r.t tau. 
  !
  ! Once optical depths have been defined, the problem is solved as a matrix 
  ! equation of the form Ax = B, where x represents the upward and downward 
  ! fluxes (combined into a single vector). A is a banded matrix, and the problem 
  ! is solved by LU decomposition. This is carried out by the routine 
  ! two_stream_solver. 
  !
  ! Method follows Pierrehumbert (2010): Princples of Planetary Climate. Chapter 
  ! 5, Page 353. 

  
  ! Compute optical properties of atmosphere 
  ! Compute scattering coefficient (currently no contribution from carbon_conc, easily added though...)
  sw_scatter_coeff  = sw_sca_a + sw_sca_b * q 
  ! Compute absorption coefficient 
  sw_abs_coeff = sw_abs_a + sw_abs_b*q
  ! v1.12.2: with test_cld_g_sw set, gas scatters with g_asym and the test cloud with test_cld_g_sw
  test_g_sw = do_test_cloud .and. test_cld_g_sw > -1.0
  if (test_g_sw) gsca = g_asym * sw_scatter_coeff
  if (do_test_cloud) call add_test_cloud(p_half, test_cld_tau_sw, test_cld_ssa_sw, sw_abs_coeff, sw_scatter_coeff)
  if (test_g_sw) call add_test_cloud_g(p_half, test_cld_tau_sw, test_cld_ssa_sw, test_cld_g_sw, gsca)
  ! v1.8: condensate cloud, per layer. Gas and test cloud scatter with g_asym, the cloud with cld_g_sw.
  use_g_lay = do_cld_sw_opacity .or. test_g_sw
  if (do_cld_sw_opacity) then
    if (.not. test_g_sw) gsca = g_asym * sw_scatter_coeff
    call add_cloud_optics(p_half, tau_sw_cld, cld_ssa_sw, cld_g_sw, sw_abs_coeff, sw_scatter_coeff, gsca)
  endif
  ! Compute single scattering albedo
  ext_tmp = sw_abs_coeff + sw_scatter_coeff
  where(ext_tmp .ne. 0.0) 
    sw_ss_albedo = sw_scatter_coeff / ext_tmp
  endwhere

  if (sw_solver_flag == SOLVER_ADDING) then
  ! v1.7: delta-Eddington adding (scatter_rt_solvers). Unscaled optical properties
  ! go in; the solver applies delta-Eddington itself. Stable for any layer tau.
  sw_del_tau = 1 / grav * ext_tmp * (p_half(:,:,1:n) - p_half(:,:,2:n+1))   ! negative, as below
  sw_tau(:,:,n+1) = 0.0
  do k = 1, n
    sw_tau(:,:,n+1-k) = sw_tau(:,:,n+2-k) - sw_del_tau(:,:,n+1-k)
  enddo
  g_col = g_asym
  do i = 1, (ie-is+1)
    do j = 1, (je-js+1)
      if (use_g_lay) call layer_g(gsca(i,j,:), sw_scatter_coeff(i,j,:), g_col)
      call sw_adding_col(n, -sw_del_tau(i,j,:), sw_ss_albedo(i,j,:), g_col, coszen(i,j), &
                         insolation(i,j), albedo(i,j), sw_down_direct(i,j,:), sw_down(i,j,:), sw_up(i,j,:))
      ! flush a negligible beam to zero (avoids slow denormal arithmetic downstream)
      where (sw_down_direct(i,j,:) < 1.e-20*insolation(i,j)) sw_down_direct(i,j,:) = 0.0
    enddo
  enddo

  else  ! centred solver (v1.6)
  ! delta-Eddington scaling (forward peak treated as unscattered)
  call delta_scale(ext_tmp, sw_ss_albedo, g_eff)
  ghat = sw_ghat_factor * g_eff
  if (.not. warned_ghat_sw .and. ghat >= 1.0 .and. any(sw_ss_albedo > 0.0)) then
    warned_ghat_sw = .true.
    call error_mesg('two_stream_scatter_rad','SW ghat >= 1: two-stream breaks down (1 - ghat*omega <= 0); '// &
         'use do_delta_scaling or another sw_two_stream_closure.', NOTE)
  endif
  ! Compute SW del_tau (negative: tau = 0 at surface, increasing upward)
  sw_del_tau =  1 / grav * ext_tmp * & 
               (p_half(:,:,1:n) - p_half(:,:,2:n+1) )


  ! Compute SW optical depth 
  ! define optical depth to be zero at surface, following Pierrehumbert(2010)
  sw_tau(:,:,n+1) = 0.0 
  do k = 1, n
    sw_tau(:,:,n+1-k) = sw_tau(:,:,n+2-k) - sw_del_tau(:,:,n+1-k)
  enddo 

  !! gammas (as in Pierrehumbert, 2010)  
  ! Pierrehumbert Eq. 5.30 with ghat = sw_ghat_factor * g (custom, 3/2 reproduces v1.4)
  sw_gammaone = sw_gamma *(1.0 - ghat*sw_ss_albedo) + sw_gammaprime*(1-sw_ss_albedo)
  sw_gammatwo = sw_gamma *(1.0 - ghat*sw_ss_albedo) - sw_gammaprime*(1-sw_ss_albedo)
  sw_gammab = sw_gammaone - sw_gammatwo 
  do k = 1, n
    sw_gammaplus(:,:,k)  = 0.5*sw_ss_albedo(:,:,k) - sw_gamma*sw_ss_albedo(:,:,k)*ghat*coszen(:,:) 
    sw_gammaminus(:,:,k) = 0.5*sw_ss_albedo(:,:,k) + sw_gamma*sw_ss_albedo(:,:,k)*ghat*coszen(:,:) 
  enddo 
  if (.not. warned_gammaplus .and. any(sw_gammaplus < -1.e-12)) then
    warned_gammaplus = .true.
    call error_mesg('two_stream_scatter_rad', &
         'gamma+ < 0 somewhere (negative upward scattering of the direct beam): '// &
         'reduce g_asym or set do_delta_scaling = .true.', NOTE)
  endif

  ! Compute direct downward radiation: exact attenuation exp(-|dtau|/mu).
  ! sw_del_tau < 0, so exp(sw_del_tau/coszen) = exp(-|dtau|/mu). The exponent
  ! is always <= 0, so small coszen drives the beam to zero (no overflow, never negative).
  sw_down_direct(:,:,1) = insolation(:,:)
  do k = 1, n
    where (coszen > 0.0)
      sw_down_direct(:,:,k+1) = sw_down_direct(:,:,k) * exp(sw_del_tau(:,:,k) / coszen(:,:))
    elsewhere
      sw_down_direct(:,:,k+1) = 0.0
    endwhere
    ! flush a negligible beam to zero (avoids slow denormal arithmetic downstream)
    where (sw_down_direct(:,:,k+1) < 1.e-20*insolation) sw_down_direct(:,:,k+1) = 0.0
  enddo
  
  !!!! Zero blackbody radiation for shortwave !!!!
  pi_B_surf = 0.0
  pi_B = 0.0


  do i = 1, (ie-is+1)
    do j = 1, (je-js+1)
      if (coszen(i,j) .le. 0.0) then 
        sw_up(i,j,:) = 0.0
        sw_down(i,j,:) = 0.0
      else 
      call two_stream_solver(n, albedo(i,j), coszen(i,j), pi_B_surf(i,j), &
                           pi_B(i,j,:), sw_down_direct(i,j,:), &
                           sw_del_tau(i,j,:)*tau_fac, sw_gammaone(i,j,:), &
                           sw_gammatwo(i,j,:), sw_gammab(i,j,:), &
                           sw_gammaplus(i,j,:), sw_gammaminus(i,j,:), &
                           sw_up(i,j,:), sw_down(i,j,:)) ! zero contribution from in-atmosphere emission (see above)
                           ! tau_fac = 1 (Eq. 5.30) or 0.5 (v1.4 legacy, half_tau_diffuse); diffuse streams only
      endif

    enddo
  enddo
  endif ! sw_solver_flag
  endif ! n_sw_bands (v1.13)

end select


! =================================================================================
! LONGWAVE RADIATION
! Supports absorption and scattering in the longwave. 
! 
! First order differencing is applied to derivatives w.r.t tau. 
!
! Once optical depths have been defined, the problem is solved as a matrix 
! equation of the form Ax = B, where x represents the upward and downward 
! fluxes (combined into a single vector). A is a banded matrix, and the problem 
! is solved by LU decomposition. This is carried out by the routine 
! two_stream_solver. 
!
! Method follows Pierrehumbert (2010): Princples of Planetary Climate. Chapter 
! 5, Page 353. 

! zero fluxes before starting 
lw_up            = 0.0
lw_down          = 0.0 
lw_scatter_coeff = 0.0
lw_abs_coeff     = 0.0
lw_ss_albedo     = 0.0

if (n_lw_bands > 1) then
! v1.14: multi-band ("picket fence") LW. Band b emits lw_band_frac(b) of pi B(T) in the air
! and at the surface, with its own gas absorption/scattering and cloud optics; DDA or Toon89
! once per band, fluxes summed into lw_up and lw_down.
pi_B_surf = stefan * t_surf * t_surf * t_surf * t_surf
pi_B = stefan * t * t * t * t
use_beta = len_trim(lw_beta_file) > 0
do b = 1, n_lw_bands
  lw_scatter_coeff = blw_sca_a(b) + lw_sca_b * q
  if (lw_alpha_band(b) /= 0.0) then
    ! v1.15: kappa(p) = lw_abs_a_band (p/p_ref)**alpha; afac = layer mean of (p/p_ref)**alpha, so the
    ! layer optical depth is the exact integral of kappa(p) dp/g (p_half(:,:,1) = 0 is fine: alpha >= 0)
    a1 = 1.0 + lw_alpha_band(b)
    afac = lw_p_ref / a1 * ((p_half(:,:,2:n+1)/lw_p_ref)**a1 - (p_half(:,:,1:n)/lw_p_ref)**a1) &
           / (p_half(:,:,2:n+1) - p_half(:,:,1:n))
    lw_abs_coeff   = blw_abs_a(b) * afac + lw_abs_b * q + lw_abs_c * log(carbon_conc / 360.)
  else
    lw_abs_coeff   = blw_abs_a(b) + lw_abs_b * q + lw_abs_c * log(carbon_conc / 360.)
  endif
  gsca = g_asym * lw_scatter_coeff
  if (do_test_cloud) call add_test_cloud(p_half, blw_test_tau(b), blw_test_ssa(b), lw_abs_coeff, lw_scatter_coeff)
  if (do_test_cloud) call add_test_cloud_g(p_half, blw_test_tau(b), blw_test_ssa(b), g_asym, gsca)
  if (do_cld_lw_opacity) then
    tau_sw_b = blw_cld_Q(b) * (3.0*cld_f_cond/(4.0*cld_r_part*cld_rho_part)) * mgas_cld
    call add_cloud_optics(p_half, tau_sw_b, blw_cld_ssa(b), blw_cld_g(b), lw_abs_coeff, lw_scatter_coeff, gsca)
  endif
  ext_tmp = lw_abs_coeff + lw_scatter_coeff
  lw_ss_albedo = 0.0
  where (ext_tmp .ne. 0.0) lw_ss_albedo = lw_scatter_coeff / ext_tmp
  lw_del_tau = 1 / grav * ext_tmp * (p_half(:,:,1:n) - p_half(:,:,2:n+1))   ! negative
  do i = 1, (ie-is+1)
    do j = 1, (je-js+1)
      call layer_g(gsca(i,j,:), lw_scatter_coeff(i,j,:), g_col)
      if (use_beta) then
        ! v1.15: each layer emits beta_b(T_k) pi B(T_k); the surface beta_b(T_s) pi B(T_s)
        call layer_source(n, lw_beta(t(i,j,:), b)*pi_B(i,j,:)/pi, b_top_col, b_bot_col)
        bsurf = lw_beta(t_surf(i,j), b)*pi_B_surf(i,j)/pi
      else
        call layer_source(n, lw_band_frac(b)*pi_B(i,j,:)/pi, b_top_col, b_bot_col)
        bsurf = lw_band_frac(b)*pi_B_surf(i,j)/pi
      endif
      if (lw_solver_flag == SOLVER_TOON89) then
        call lw_toon89_col(n, -lw_del_tau(i,j,:), lw_ss_albedo(i,j,:), g_col, b_top_col, b_bot_col, &
                           bsurf, bup(i,j,:), bdn(i,j,:))
      else
        call lw_dda_col(n, -lw_del_tau(i,j,:), lw_ss_albedo(i,j,:), g_col, b_top_col, b_bot_col, &
                        bsurf, bup(i,j,:), bdn(i,j,:))
      endif
    enddo
  enddo
  lw_up   = lw_up + bup
  lw_down = lw_down + bdn
  if (id_olr_b(b) > 0) used = send_data(id_olr_b(b), bup(:,:,1), Time_diag)
  if (id_lwdn_sfc_b(b) > 0) used = send_data(id_lwdn_sfc_b(b), bdn(:,:,n+1), Time_diag)
  if (id_tdt_lw_b(b) > 0) then
    do k = 1, n
      tdt_b(:,:,k) = ((bup(:,:,k+1) - bdn(:,:,k+1)) - (bup(:,:,k) - bdn(:,:,k))) &
                     * grav/(cp_air*(p_half(:,:,k+1) - p_half(:,:,k)))
    enddo
    used = send_data(id_tdt_lw_b(b), tdt_b, Time_diag)
  endif
enddo
else  ! one LW band (v1.13 code, unchanged)

! Compute optical properties of atmosphere 
! Compute scattering coefficient (currently no contribution from carbon_conc, easily added though...)
lw_scatter_coeff  = lw_sca_a + lw_sca_b * q 
! Compute absorption coefficient 
lw_abs_coeff = lw_abs_a + lw_abs_b * q + lw_abs_c * log(carbon_conc / 360.)
if (do_test_cloud) call add_test_cloud(p_half, test_cld_tau_lw, test_cld_ssa_lw, lw_abs_coeff, lw_scatter_coeff)
! v1.8: condensate cloud, per layer. Gas and test cloud scatter with g_asym, the cloud with cld_g_lw.
use_g_lay = do_cld_lw_opacity
if (use_g_lay) then
  gsca = g_asym * lw_scatter_coeff
  call add_cloud_optics(p_half, tau_lw_cld, cld_ssa_lw, cld_g_lw, lw_abs_coeff, lw_scatter_coeff, gsca)
endif
! Compute single scattering albedo
ext_tmp = lw_abs_coeff + lw_scatter_coeff
where (ext_tmp .ne. 0.0)
  lw_ss_albedo = lw_scatter_coeff / ext_tmp
endwhere

! Black body radiation (pi_B_surf is also the lwup_sfc diagnostic)
pi_B_surf = stefan * t_surf * t_surf * t_surf * t_surf
pi_B = stefan * t * t * t * t

if (lw_solver_flag /= SOLVER_CENTRED) then
! v1.7: Toon89 or DDA (scatter_rt_solvers). Unscaled optical properties go in; the
! solver applies its own delta scaling. Layer-mean-preserving linear source (layer_source).
lw_del_tau = 1 / grav * ext_tmp * (p_half(:,:,1:n) - p_half(:,:,2:n+1))   ! negative, as below
lw_tau(:,:,n+1) = 0.0
do k = 1, n
  lw_tau(:,:,n+1-k) = lw_tau(:,:,n+2-k) - lw_del_tau(:,:,n+1-k)
enddo
g_col = g_asym
do i = 1, (ie-is+1)
  do j = 1, (je-js+1)
    if (use_g_lay) call layer_g(gsca(i,j,:), lw_scatter_coeff(i,j,:), g_col)
    call layer_source(n, pi_B(i,j,:)/pi, b_top_col, b_bot_col)
    if (lw_solver_flag == SOLVER_TOON89) then
      call lw_toon89_col(n, -lw_del_tau(i,j,:), lw_ss_albedo(i,j,:), g_col, b_top_col, b_bot_col, &
                         pi_B_surf(i,j)/pi, lw_up(i,j,:), lw_down(i,j,:))
    else
      call lw_dda_col(n, -lw_del_tau(i,j,:), lw_ss_albedo(i,j,:), g_col, b_top_col, b_bot_col, &
                      pi_B_surf(i,j)/pi, lw_up(i,j,:), lw_down(i,j,:))
    endif
  enddo
enddo

else  ! centred solver (v1.6)
! delta-Eddington scaling (no effect when lw_ss_albedo = 0)
call delta_scale(ext_tmp, lw_ss_albedo, g_eff)
ghat = lw_ghat_factor * g_eff
if (.not. warned_ghat_lw .and. ghat >= 1.0 .and. any(lw_ss_albedo > 0.0)) then
  warned_ghat_lw = .true.
  call error_mesg('two_stream_scatter_rad','LW ghat >= 1: two-stream breaks down (1 - ghat*omega <= 0); '// &
       'use do_delta_scaling or another lw_two_stream_closure.', NOTE)
endif

! Compute lw del_tau 
lw_del_tau = 1 / grav * ext_tmp * & 
             (p_half(:,:,1:n) - p_half(:,:,2:n+1))

! Compute lw optical depth 
!define optical depth to be zero at surface, following Pierrehumbert (2010)
lw_tau(:,:,n+1) = 0.0 
do k = 1, n
  lw_tau(:,:,n+1-k) = lw_tau(:,:,n+2-k) - lw_del_tau(:,:,n+1-k)
enddo 

!! gammas, as defined in Pierrehumbert (2010)
lw_gammaone = lw_gamma *(1.0 - ghat*lw_ss_albedo) + lw_gammaprime*(1-lw_ss_albedo)
lw_gammatwo = lw_gamma *(1.0 - ghat*lw_ss_albedo) - lw_gammaprime*(1-lw_ss_albedo)
lw_gammab = lw_gammaone - lw_gammatwo 
! no direct beam in the LW, so gamma+- only multiply zero; kept for the solver interface
do k = 1, n
  lw_gammaplus(:,:,k)  = 0.5*lw_ss_albedo(:,:,k)
  lw_gammaminus(:,:,k) = 0.5*lw_ss_albedo(:,:,k)
enddo 

do i = 1, (ie-is+1)
  do j = 1, (je-js+1)
  call two_stream_solver(n, 0.0, 1.0, pi_B_surf(i,j), &
                         pi_B(i,j,:), sw_down_direct(i,j,:)*0.0, &
                         lw_del_tau(i,j,:)*tau_fac, lw_gammaone(i,j,:), &
                         lw_gammatwo(i,j,:), lw_gammab(i,j,:), &
                         lw_gammaplus(i,j,:), lw_gammaminus(i,j,:), &
                         lw_up(i,j,:), lw_down(i,j,:))
  ! zero contribution from direct solar beam 
  ! tau_fac = 1 (Eq. 5.30) or 0.5 (v1.4 legacy, half_tau_diffuse)
  enddo
enddo
endif ! lw_solver_flag
endif ! n_lw_bands (v1.14)


! =================================================================================
! Compute net fluxes (positive up) and heating rates 

lw_flux  = lw_up - lw_down
sw_flux  = sw_up - sw_down - sw_down_direct
rad_flux = lw_flux + sw_flux

do k = 1, n
   tdt_rad(:,:,k)   = diabatic_acce * ( rad_flux(:,:,k+1) - rad_flux(:,:,k) )  &
        * grav/( cp_air*(p_half(:,:,k+1) - p_half(:,:,k)) )

   tdt_solar(:,:,k) = ( sw_flux(:,:,k+1) - sw_flux(:,:,k) )  &
        * grav/( cp_air*(p_half(:,:,k+1) - p_half(:,:,k)) )

   tdt(:,:,k) = tdt(:,:,k) + tdt_rad(:,:,k)
end do

! =================================================================================
surf_lw_down     = lw_down(:, :, n+1)
toa_sw_in        = sw_down_direct(:, :, 1)
toa_sw_out       = sw_up(:,:,1)
net_surf_sw_down = (sw_down_direct(:,:,n+1)+sw_down(:, :, n+1)) * (1. - albedo)
olr         = lw_up(:,:,1)
net_lw_surf = lw_flux(:, :, n+1)
! =================================================================================


!------- downward lw flux surface -------
if ( id_lwdn_sfc > 0 ) then
  used = send_data ( id_lwdn_sfc, surf_lw_down, Time_diag)
endif
!------- incoming sw flux toa -------
if ( id_swdn_toa > 0 ) then
  used = send_data ( id_swdn_toa, toa_sw_in, Time_diag)
endif
!------- outgoing sw flux toa -------
if ( id_swup_toa > 0 ) then
  used = send_data ( id_swup_toa, toa_sw_out, Time_diag)
endif
!------- downward sw flux surface -------
if ( id_swdn_sfc > 0 ) then
  used = send_data ( id_swdn_sfc, net_surf_sw_down, Time_diag)
endif

!------- cosine of zenith angle ------------
if ( id_coszen > 0 ) then
  used = send_data ( id_coszen, coszen, Time_diag)
endif

!------- carbon dioxide concentration ------------
if ( id_co2 > 0 ) then
  used = send_data ( id_co2, carbon_conc, Time_diag)
endif

!------- outgoing lw flux toa (olr) -------
if ( id_olr > 0 ) then
   used = send_data ( id_olr, olr, Time_diag)
endif
!------- upward lw flux surface -------
if ( id_lwup_sfc > 0 ) then
   used = send_data ( id_lwup_sfc, pi_B_surf, Time_diag)
endif
!------- net upward lw flux surface -------
if ( id_net_lw_surf > 0 ) then
   used = send_data ( id_net_lw_surf, net_lw_surf, Time_diag)
endif
!------- temperature tendency due to radiation ------------
if ( id_tdt_rad > 0 ) then
   used = send_data ( id_tdt_rad, tdt_rad, Time_diag)
endif
!------- temperature tendency due to solar radiation ------------
if ( id_tdt_solar > 0 ) then
   used = send_data ( id_tdt_solar, tdt_solar, Time_diag)
endif
!------- total radiative flux (at half levels) -----------
if ( id_flux_rad > 0 ) then
   used = send_data ( id_flux_rad, rad_flux, Time_diag)
endif
!------- longwave radiative flux (at half levels) --------
if ( id_flux_lw > 0 ) then
   used = send_data ( id_flux_lw, lw_flux, Time_diag)
endif
if ( id_flux_sw > 0 ) then
   used = send_data ( id_flux_sw, sw_flux, Time_diag)
endif
 if ( id_rad_p_half > 0 ) then
    used = send_data ( id_rad_p_half, p_half, Time_diag)
 endif
! Upward and downward fluxes 
if ( id_flux_lw_up > 0 ) then
  used = send_data ( id_flux_lw_up, lw_up, Time_diag)
endif
if ( id_flux_lw_down > 0 ) then
  used = send_data ( id_flux_lw_down, lw_down, Time_diag)
endif
if ( id_flux_sw_up > 0 ) then
  used = send_data ( id_flux_sw_up, sw_up, Time_diag)
endif
if ( id_flux_sw_down > 0 ) then
  used = send_data ( id_flux_sw_down, sw_down, Time_diag)
endif
if ( id_flux_sw_down_direct > 0 ) then
  used = send_data ( id_flux_sw_down_direct, sw_down_direct, Time_diag)
endif

call mpp_clock_end(id_clock_rad)

return
end subroutine two_stream_scatter_rad

! ==================================================================================


subroutine two_stream_scatter_rad_end

  deallocate (sw_tau_0         )
  deallocate (insolation       )
  deallocate (p2               )
  
  deallocate (pi_B_surf        )
  
  deallocate (pi_B             )
  deallocate (tdt_rad          )
  deallocate (tdt_solar        )
  
  deallocate (lw_up            )
  deallocate (lw_down          )
  deallocate (lw_flux          )
  if (allocated(beta_T))   deallocate (beta_T)      ! v1.15
  if (allocated(beta_tab)) deallocate (beta_tab)
  deallocate (sw_up            )
  deallocate (sw_down          )
  deallocate (sw_down_direct   )
  deallocate (sw_flux          )
  deallocate (rad_flux         )
  
  deallocate (lw_tau           )
  deallocate (sw_tau           )
  deallocate (lw_del_tau       )
  deallocate (sw_del_tau       )
  
  deallocate (lw_ss_albedo     )
  deallocate (sw_ss_albedo     )
  
  deallocate (lw_abs_coeff     )
  deallocate (sw_abs_coeff     )
  deallocate (lw_scatter_coeff )
  deallocate (sw_scatter_coeff )
  
  deallocate (sw_gammab        )
  deallocate (sw_gammaminus    )
  deallocate (sw_gammaplus     )
  deallocate (sw_gammaone      )
  deallocate (sw_gammatwo      )
  
  deallocate (lw_gammab        )
  deallocate (lw_gammaminus    )
  deallocate (lw_gammaplus     )
  deallocate (lw_gammaone      )
  deallocate (lw_gammatwo      )
  
  deallocate (olr              )
  deallocate (net_lw_surf      )
  deallocate (toa_sw_in        )
  deallocate (toa_sw_out       )
  deallocate (coszen           )
  deallocate (fracsun          )

  if (do_cld_condensation) deallocate (tcond_cld, cld_flag, cld_cond_flag, p_cbase_cld, p_ctop_cld, &
                                       qt_frac_cld, cond_frac_cld)
  if (do_cld_lw_opacity .or. do_cld_sw_opacity) deallocate (mgas_cld, tau_lw_cld, tau_sw_cld)

if(do_read_co2)call interpolator_end(co2_interp)

end subroutine two_stream_scatter_rad_end

! ==================================================================================

subroutine set_closure(name, g, gp, gh, preset)
! Resolve a closure name into (gamma, gammaprime, ghat_factor); Pierrehumbert
! Table 5.3 and Eq. 5.21. 'custom' uses the namelist gamma, gammaprime, ghat_factor.
character(len=*), intent(in) :: name
real, intent(out)    :: g, gp, gh
logical, intent(out) :: preset
preset = .true.
select case (uppercase(trim(name)))
case ('CUSTOM')
  g = gamma;             gp = gammaprime;            gh = ghat_factor;  preset = .false.
case ('HEMI', 'HEMI-ISOTROPIC', 'HEMI_ISOTROPIC')
  g = 1.0;               gp = 1.0;                   gh = 1.5
case ('QUADRATURE')
  g = 0.5*sqrt(3.0);     gp = 0.5*sqrt(3.0);         gh = 1.0
case ('EDDINGTON')
  g = 0.75;              gp = 1.0;                   gh = 1.0
case default
  call error_mesg('two_stream_scatter_rad','"'//trim(name)// &
       '" is not a valid closure (custom, hemi, quadrature, eddington).', FATAL)
end select
end subroutine set_closure

! ==================================================================================

subroutine delta_scale(ext, ssalb, g_out)
! delta-Eddington scaling (Joseph, Wiscombe & Weinman 1976), applied in place when
! do_delta_scaling: f = g^2, ext' = (1 - w f) ext, w' = (1 - f) w / (1 - w f),
! g' = (g - f)/(1 - f) = g/(1 + g). Without scaling, returns g_out = g_asym unchanged.
real, intent(inout), dimension(:,:,:) :: ext, ssalb
real, intent(out) :: g_out
real :: f
if (do_delta_scaling .and. g_asym /= 0.0) then
  f = g_asym * g_asym
  where (ssalb > 0.0)
    ext   = ext * (1.0 - ssalb*f)
    ssalb = (1.0 - f) * ssalb / (1.0 - ssalb*f)
  endwhere
  g_out = g_asym / (1.0 + g_asym)
else
  g_out = g_asym
endif
end subroutine delta_scale

! ==================================================================================

subroutine add_test_cloud(p_h, tau_cld, ssa_cld, abs_coeff, sca_coeff)
! v1.7: add the prescribed test-cloud slab to the absorption and scattering coefficients
! (m^2/kg). Layer k gets Delta tau = tau_cld * overlap_k / (p_bot - p_top).
real, intent(in), dimension(:,:,:)    :: p_h
real, intent(in)                      :: tau_cld, ssa_cld
real, intent(inout), dimension(:,:,:) :: abs_coeff, sca_coeff
real, dimension(size(abs_coeff,1),size(abs_coeff,2)) :: ov, ext_add
integer :: k
if (tau_cld <= 0.0) return
do k = 1, size(abs_coeff,3)
  ov = max(0.0, min(p_h(:,:,k+1), test_cld_p_bot) - max(p_h(:,:,k), test_cld_p_top))
  ext_add = tau_cld * grav / (test_cld_p_bot - test_cld_p_top) * ov / (p_h(:,:,k+1) - p_h(:,:,k))
  sca_coeff(:,:,k) = sca_coeff(:,:,k) + ssa_cld * ext_add
  abs_coeff(:,:,k) = abs_coeff(:,:,k) + (1.0 - ssa_cld) * ext_add
enddo
end subroutine add_test_cloud

! ==================================================================================

subroutine add_test_cloud_g(p_h, tau_cld, ssa_cld, g_cld, gsca)
! v1.12.2: g_cld * (test-cloud scattering coefficient) added to gsca, with the same
! layer overlap as add_test_cloud, so layer_g gives the scattering-weighted g.
real, intent(in), dimension(:,:,:)    :: p_h
real, intent(in)                      :: tau_cld, ssa_cld, g_cld
real, intent(inout), dimension(:,:,:) :: gsca
real, dimension(size(gsca,1),size(gsca,2)) :: ov, ext_add
integer :: k
if (tau_cld <= 0.0) return
do k = 1, size(gsca,3)
  ov = max(0.0, min(p_h(:,:,k+1), test_cld_p_bot) - max(p_h(:,:,k), test_cld_p_top))
  ext_add = tau_cld * grav / (test_cld_p_bot - test_cld_p_top) * ov / (p_h(:,:,k+1) - p_h(:,:,k))
  gsca(:,:,k) = gsca(:,:,k) + g_cld * ssa_cld * ext_add
enddo
end subroutine add_test_cloud_g

! ==================================================================================

subroutine add_cloud_optics(p_h, dtau_cld, ssa_cld, g_cld, abs_coeff, sca_coeff, gsca)
! v1.8: add a cloud given as a per-layer extinction optical depth dtau_cld(:,:,k)
! to the per-mass coefficients (m^2/kg): ext = dtau g / dP, split into scattering
! ssa_cld*ext and absorption (1 - ssa_cld)*ext. gsca accumulates g_i * sca_i, so the
! layer asymmetry factor is gsca / sca_coeff (layer_g).
real, intent(in),    dimension(:,:,:) :: p_h, dtau_cld
real, intent(in)                      :: ssa_cld, g_cld
real, intent(inout), dimension(:,:,:) :: abs_coeff, sca_coeff, gsca
real, dimension(size(abs_coeff,1),size(abs_coeff,2)) :: ext_add
integer :: k
do k = 1, size(abs_coeff,3)
  ext_add = dtau_cld(:,:,k) * grav / (p_h(:,:,k+1) - p_h(:,:,k))
  sca_coeff(:,:,k) = sca_coeff(:,:,k) + ssa_cld * ext_add
  abs_coeff(:,:,k) = abs_coeff(:,:,k) + (1.0 - ssa_cld) * ext_add
  gsca(:,:,k)      = gsca(:,:,k)      + g_cld * ssa_cld * ext_add
enddo
end subroutine add_cloud_optics

! ==================================================================================

subroutine layer_g(gsca_col, sca_col, g_out)
! v1.8: scattering-weighted asymmetry factor per layer, g = gsca / sca; g_asym where
! nothing scatters (g is then irrelevant). In layers without cloud scattering this is
! g_asym only to round-off (g_asym*sca/sca), so it is called only when the band has
! cloud opacity: clear-sky and test-cloud runs keep g_col = g_asym bit for bit.
real, intent(in),  dimension(:) :: gsca_col, sca_col
real, intent(out), dimension(:) :: g_out
where (sca_col > 0.0)
  g_out = gsca_col / sca_col
elsewhere
  g_out = g_asym
endwhere
end subroutine layer_g

! ==================================================================================

subroutine cld_condensation(p_half, t, Time_diag, x_cld)
! v1.8 (port of two_stream_gray_rad): condensation temperature and cloud flags.
! 1) Tcond = cld_B / (cld_A - cld_p_coeff*log10(P_bar) - cld_mh_coeff*log10(cld_mh)),
!    cld_cond_flag = 1 where T < Tcond. P is the mean of the bounding half levels
!    (as in the grey module, so both give the same flags for the same state).
! 2) Vertical extent -> cld_flag. Cloud base = deepest level with T < Tcond
!    (k = 1 is the model top). Cells with full-level pressure below p_lim are cleared:
!      'none' : p_lim = 0;  'thick': p_lim = cld_thick_ptop;
!      'thin' : p_lim = p_base * exp(-cld_thin_nscale)
!    Cells between the base and p_lim are cloudy only where T < Tcond.
! v1.9: before 2), the vapour supply option sets the condensing fraction e
!    (cond_frac_cld) and cld_flag = 1 where e > 0 (see the header):
!      r_sat = 10**((cld_A - cld_mh_coeff log10 cld_mh - cld_B/T)/cld_p_coeff - log10 P_bar)
!      'constant' : q_t = 1, e = cld_cond_flag (v1.8)
!      'excess'   : q_t = 1, e = max(1 - r_sat, 0)
!      'cold_trap': q_t(n) = 1; from level k+1 to k (dz = ln(p(k+1)/p(k))) in two
!                   half-steps, first toward r = r_sat(k+1), then toward r = r_sat(k):
!                   if q_t > r, q_t <- r + (q_t - r) exp(-cld_f_sed dz/2);
!                   e = max(q_t - r_sat, 0)
!      'tracer'   : q_t = x_cld / cld_x_gas (advected tracer), e = max(q_t - r_sat, 0)
!    The cloud base for 2) is the deepest cell with e > 0 (= the deepest T < Tcond
!    cell for 'constant' and 'excess').
real, intent(in), dimension(:,:,:) :: p_half, t
type(time_type), intent(in)        :: Time_diag
real, intent(in), dimension(:,:,:), optional :: x_cld   ! 'tracer': vapour mole fraction

integer :: i, j, k, n, kbase, ktop
real    :: log_mh, p_lim, s, decay
real, dimension(size(t,1), size(t,2))            :: p_bar, denom
real, dimension(size(t,1), size(t,2), size(t,3)) :: p_mid, r_sat
logical :: used

n      = size(t,3)
log_mh = log10(cld_mh)

! ---- 1) raw condensation flag ----
do k = 1, n
  p_mid(:,:,k) = 0.5 * (p_half(:,:,k) + p_half(:,:,k+1))
  p_bar = p_mid(:,:,k) / pa_per_bar
  denom = cld_A - cld_p_coeff*log10(p_bar) - cld_mh_coeff*log_mh
  if (any(denom <= 0.0)) then
    call error_mesg('two_stream_scatter_rad', &
         trim(cld_species)//' condensation: pressure and metallicity give non-positive Tcond denominator.', FATAL)
  endif
  tcond_cld(:,:,k) = cld_B / denom
  where (t(:,:,k) < tcond_cld(:,:,k))
    cld_cond_flag(:,:,k) = 1.0
  elsewhere
    cld_cond_flag(:,:,k) = 0.0
  endwhere
  if (cld_vap /= CLD_VAP_CONSTANT) then
    r_sat(:,:,k) = 10.0**min(max((cld_A - cld_mh_coeff*log_mh - cld_B/t(:,:,k))/cld_p_coeff &
                                 - log10(p_bar), -cld_log10_rsat_max), cld_log10_rsat_max)
  endif
end do

! ---- v1.9: vapour supply and condensing fraction ----
select case (cld_vap)
case (CLD_VAP_EXCESS)
  qt_frac_cld   = 1.0
  cond_frac_cld = max(1.0 - r_sat, 0.0)
case (CLD_VAP_COLD_TRAP)
  do j = 1, size(t,2)
    do i = 1, size(t,1)
      s = 1.0                                   ! q_t entering the bottom layer
      do k = n, 1, -1
        if (k < n) then                         ! carry q_t up from level k+1: settling
          decay = exp(-0.5 * cld_f_sed * log(p_mid(i,j,k+1)/p_mid(i,j,k)))
          if (s > r_sat(i,j,k+1)) s = r_sat(i,j,k+1) + (s - r_sat(i,j,k+1)) * decay
          if (s > r_sat(i,j,k))   s = r_sat(i,j,k)   + (s - r_sat(i,j,k))   * decay
        endif
        qt_frac_cld(i,j,k)   = s
        cond_frac_cld(i,j,k) = max(s - r_sat(i,j,k), 0.0)
      end do
    end do
  end do
case (CLD_VAP_TRACER)
  qt_frac_cld   = max(x_cld, 0.0) / cld_x_gas
  cond_frac_cld = max(qt_frac_cld - r_sat, 0.0)
case default
  qt_frac_cld   = 1.0
  cond_frac_cld = cld_cond_flag
end select

! ---- 2) vertical extent ----
where (cond_frac_cld > 0.0)
  cld_flag = 1.0
elsewhere
  cld_flag = 0.0
endwhere
p_cbase_cld = 0.0
p_ctop_cld  = 0.0

do j = 1, size(t,2)
  do i = 1, size(t,1)
    kbase = 0
    do k = n, 1, -1
      if (cld_flag(i,j,k) > 0.5) then
        kbase = k
        exit
      endif
    end do
    if (kbase == 0) cycle   ! no condensation in this column

    select case (cld_ext)
    case (CLD_EXT_THICK)
      p_lim = cld_thick_ptop
    case (CLD_EXT_THIN)
      p_lim = p_mid(i,j,kbase) * exp(-cld_thin_nscale)
    case default
      p_lim = 0.0
    end select
    where (p_mid(i,j,:) < p_lim) cld_flag(i,j,:) = 0.0

    ktop = 0
    do k = 1, kbase
      if (cld_flag(i,j,k) > 0.5) then
        ktop = k
        exit
      endif
    end do
    if (ktop == 0) cycle   ! e.g. 'thick' with the base already above cld_thick_ptop

    p_cbase_cld(i,j) = p_mid(i,j,kbase)
    p_ctop_cld(i,j)  = p_mid(i,j,ktop)
  end do
end do

if (id_tcond_cld     > 0) used = send_data(id_tcond_cld,     tcond_cld,     Time_diag)
if (id_cld_cond_flag > 0) used = send_data(id_cld_cond_flag, cld_cond_flag, Time_diag)
if (id_cld_flag      > 0) used = send_data(id_cld_flag,      cld_flag,      Time_diag)
if (id_p_cbase_cld   > 0) used = send_data(id_p_cbase_cld,   p_cbase_cld,   Time_diag)
if (id_p_ctop_cld    > 0) used = send_data(id_p_ctop_cld,    p_ctop_cld,    Time_diag)
if (id_qt_frac_cld   > 0) used = send_data(id_qt_frac_cld,   qt_frac_cld,   Time_diag)
if (id_cond_frac_cld > 0) used = send_data(id_cond_frac_cld, cond_frac_cld, Time_diag)

end subroutine cld_condensation

! ==================================================================================

subroutine cld_opacity(p_half, Time_diag)
! v1.8 (port of two_stream_gray_rad): per-layer cloud extinction optical depth in
! cloudy cells (cld_flag), Roman & Rauscher (2019) Eqs. 1-2:
!   m_g = (dP/g) x_gas (mu_gas/mu_atm),   tau = 3 m_g Q f_cond / (4 r rho)
! with Q = cld_Q_lw_eff (tau_lw_cld) or cld_Q_sw_eff (tau_sw_cld); mu_atm = R*/rdgas.
! A band whose opacity flag is off keeps tau = 0.
! v1.9: x_gas is scaled by the condensing fraction e (cond_frac_cld; e = 1 in cloudy
! cells for 'constant', so v1.8 is reproduced exactly).
real, intent(in), dimension(:,:,:) :: p_half
type(time_type), intent(in)        :: Time_diag

integer :: k, n
real    :: mu_atm, geom_fac
real, dimension(size(p_half,1), size(p_half,2)) :: delta_p
logical :: used

n        = size(p_half,3) - 1
mu_atm   = universal_gas_const / rdgas
geom_fac = 3.0 * cld_f_cond / (4.0 * cld_r_part * cld_rho_part)   ! m^2/kg per unit Q

do k = 1, n
  delta_p = p_half(:,:,k+1) - p_half(:,:,k)
  where (cld_flag(:,:,k) > 0.5)
    mgas_cld(:,:,k) = (delta_p/grav) * cld_x_gas * cond_frac_cld(:,:,k) * (cld_mu_gas/mu_atm)
  elsewhere
    mgas_cld(:,:,k) = 0.0
  endwhere
end do

if (do_cld_lw_opacity) tau_lw_cld = cld_Q_lw_eff * geom_fac * mgas_cld
if (do_cld_sw_opacity) tau_sw_cld = cld_Q_sw_eff * geom_fac * mgas_cld

if (id_mgas_cld > 0) used = send_data(id_mgas_cld, mgas_cld, Time_diag)
if (do_cld_lw_opacity .and. id_tau_lw_cld > 0) used = send_data(id_tau_lw_cld, tau_lw_cld, Time_diag)
if (do_cld_sw_opacity .and. id_tau_sw_cld > 0) used = send_data(id_tau_sw_cld, tau_sw_cld, Time_diag)

end subroutine cld_opacity

! ==================================================================================

subroutine layer_source(n, b, b_top, b_bot)
! v1.7: LW source for the Toon89/DDA solvers, linear in tau within each layer.
! The layer mean is the layer's own B = sigma T_k^4/pi, so every layer emits at its
! own temperature (as in the centred solver) and the 2-dz mode is damped. The jump
! across the layer, dB, is the MC-limited (monotonised central) slope from the
! neighbouring layers: dB = minmod((d1+d2)/2, 2 d1, 2 d2), d1 = B_k - B_k-1,
! d2 = B_k+1 - B_k. dB = 0 at local extrema and in the top and bottom layers.
! In thick layers the slope gives the diffusion-limit flux; B may jump at levels.
integer, intent(in) :: n
real, dimension(n), intent(in)  :: b
real, dimension(n), intent(out) :: b_top, b_bot
integer :: k
real :: d1, d2, db
b_top = b
b_bot = b
do k = 2, n-1
  d1 = b(k) - b(k-1)
  d2 = b(k+1) - b(k)
  if (d1*d2 <= 0.0) cycle
  db = sign(min(0.5*abs(d1 + d2), 2.0*abs(d1), 2.0*abs(d2)), d1)
  b_top(k) = b(k) - 0.5*db
  b_bot(k) = b(k) + 0.5*db
enddo
end subroutine layer_source

! ==================================================================================

subroutine two_stream_solver(nlevels, alpha_g, coszen, pi_B_surf, pi_B,  I_direct, del_tau, gammaone, & 
  gammatwo, gammab, gammaplus, gammaminus, I_up, I_down)

! del_tau is the layer optical depth times tau_fac (1 for Eq. 5.30, 0.5 in v1.4
! legacy mode; negative in this code's convention). I_direct is the direct-beam flux at half levels (zero for LW).
! coszen is retained in the interface (gammaplus/gammaminus depend on it via g*mu)
! but is no longer used in the source term.

integer, intent(in) :: nlevels 
real, intent(in)              :: alpha_g, coszen,  pi_B_surf  ! pi_B_surf zero if shortwave
real, intent(in), dimension(nlevels) :: pi_B,  del_tau, gammaone, gammatwo, &
         gammab, gammaplus, gammaminus 
         !pi_B zero if SW, I_direct zero if longwave  
real, intent(in), dimension(nlevels+1) :: I_direct


real, intent(out), dimension(nlevels+1) :: I_up, I_down  

integer :: N  ! N = 2*(nlevels + 1)
integer, parameter :: MU = 3, ML = 3 ! number of upper and lower diagonals 
! band storage only: LINPACK layout needs 2*ML+MU+1 rows (rows 1..ML for pivot fill-in)
integer, parameter :: LDB = 2*ML + MU + 1, MB = ML + MU + 1   ! MB = row of the main diagonal
real, dimension(LDB, 2*(nlevels+1)) :: B
real, dimension(2*(nlevels+1)) :: I_comb, source_term
integer :: i, lcounter1, lcounter2, IND
integer, dimension(2*(nlevels+1)) :: IPVT

N = 2*(nlevels + 1)


! MAKE MATRIX OF ABSORPTION / SCATTERING COEFFICIENTS - band diagonal matrix 
! entries stored directly in band form: full-matrix A(i,j) lives at B(i-j+MB, j)
B = 0.0
! fill main diagonal 
lcounter1 = 1
lcounter2 = 1
do i = 1, N
if (i.eq.2) then 
B((i)-(i)+MB, i) = 1 ! upper bc
elseif (i.eq.N-1) then 
B((i)-(i)+MB, i) = 1
else
if (mod(i,2).eq.1) then 
B((i)-(i)+MB, i) = -1 + gammaone(lcounter1) / 2 * del_tau(lcounter1)
lcounter1 = lcounter1 + 1
else 
B((i)-(i)+MB, i) = 1 - gammaone(lcounter2) / 2 * del_tau(lcounter2)
lcounter2 = lcounter2 + 1
endif 
endif 
enddo 

! fill first upper and lower diagonal 
lcounter1 = 1
lcounter2 = 1
do i = 1, N-1
if (mod(i,2).eq.1) then
if (i.eq.N-1) then 
B((i)-(i+1)+MB, i+1) = - alpha_g ! lower bc
else 
B((i)-(i+1)+MB, i+1) = -gammatwo(lcounter1) / 2 * del_tau(lcounter1)
lcounter1 = lcounter1 + 1
endif 
if (i.ne.1) then ! for i = 1, A(2,1) = 0 for upper bc
B((i+1)-(i)+MB, i) = gammatwo(lcounter2) / 2 * del_tau(lcounter2)
lcounter2 = lcounter2 + 1
endif 
endif 
enddo 

! fill second upper and lower diagonal 
lcounter1 = 1
lcounter2 = 1
do i = 1, N-2
if (mod(i,2).eq.1) then 
B((i)-(i+2)+MB, i+2) = 1+ gammaone(lcounter1) / 2 * del_tau(lcounter1)
lcounter1 = lcounter1 + 1
else 
B((i+2)-(i)+MB, i) = -1 - gammaone(lcounter2) / 2 * del_tau(lcounter2)
lcounter2 = lcounter2 + 1
endif 
enddo 

!fill third upper and lower diagonal 
lcounter1 = 1
lcounter2 = 1
do i = 1, N-3
if (mod(i,2).eq.1) then 
B((i)-(i+3)+MB, i+3) = - gammatwo(lcounter1) / 2 * del_tau(lcounter1)
lcounter1 = lcounter1 + 1
B((i+3)-(i)+MB, i) = gammatwo(lcounter2) / 2 * del_tau(lcounter2)
lcounter2 = lcounter2 + 1
endif 
enddo 


! Make source term
! Direct-beam scattering source uses the actual beam loss in each layer,
! dF(k) = I_direct(k) - I_direct(k+1) >= 0, split up/down by gammaplus/gammaminus
! (gammaplus + gammaminus = omega), so scattered energy is conserved exactly.
! Upward-equation rows (odd) take -gammaplus*dF; downward rows (even) take +gammaminus*dF.
source_term = 0.0
source_term(1) = del_tau(1) * gammab(1) * pi_B(1) &
               - gammaplus(1) * (I_direct(1) - I_direct(2))
lcounter1 = 2
lcounter2 = 1
do i = 3, N-2
  if (mod(i,2).eq.1) then
    source_term(i) = del_tau(lcounter1) * gammab(lcounter1) * pi_B(lcounter1) &
                   - gammaplus(lcounter1) * (I_direct(lcounter1) - I_direct(lcounter1+1))
    lcounter1 = lcounter1 + 1
  else
    source_term(i) = -del_tau(lcounter2) * gammab(lcounter2) * pi_B(lcounter2) &
                   + gammaminus(lcounter2) * (I_direct(lcounter2) - I_direct(lcounter2+1))
    lcounter2 = lcounter2 + 1
  endif
enddo
source_term(N-1) = alpha_g * I_direct(nlevels+1) + (1 - alpha_g) * pi_B_surf
source_term(N)   = -del_tau(nlevels) * gammab(nlevels) * pi_B(nlevels) &
                 + gammaminus(nlevels) * (I_direct(nlevels) - I_direct(nlevels+1))


! call LU factorization  
CALL NSBFAC(B,LDB,N,ML,MU,IPVT,IND)
! solve AX = B for X 
if (IND .ne. 0) then 
write(*,*) 'MATRIX IS ILL-CONDITIONED'
endif 
CALL NSBSLV(B,LDB,N,ML,MU,IPVT,source_term,I_comb)

lcounter1 = 1
lcounter2 = 1
do i = 1, N
if (mod(i,2).eq.1) then 
I_up(lcounter1) = I_comb(i)
lcounter1 = lcounter1 + 1
else 
I_down(lcounter2) = I_comb(i)
lcounter2 = lcounter2 + 1
endif 
enddo 


end subroutine two_stream_solver

SUBROUTINE NSBFAC(B,LDB,N,ML,MU,IPVT,IND)
!-------------------------------------------------------------------
!     LU factorization of a band matrix (non symmetric) with partial
!     pivoting.
!     INPUTS:
!     B  : banded matrix. The correspondance between full matrix
!     A(i,j) and band matrix B(k,l) is given by following sequence:
!     m=ml+mu+1
!     do j=1,n
!       i1=max(1,j-mu)
!       i2=min(n,j+ml)
!       do i=i1,i2
!         k=i-j+m
!         b(k,j)=a(i,j)
!       enddo
!     enddo
!     LDB : 1st dimension of B in calling program (ldb.ge.2ml+mu+1)
!     N   : size of B                             -----------------
!     ML  : number of lower diagonals
!     MU  : number of upper diagonals
!     OUTPUTS:
!     B   : banded matrix storing the LU elements, the ML first lines
!           of which are used for pivoting.
!     IPVT: integer vector of size N storing the pivoting indices.
!     IND : flag = 0,  B is non singular
!                = k,  B may be singular
!-------------------------------------------------------------------
INTEGER :: N, LDB, ML, MU, IND, OUT
INTEGER :: I, M, J0, J1, JZ, I0, J, JU, K, KP1, L, LM, MM, n_m_one 
REAL :: B(LDB,N),T
INTEGER IPVT(*)
M=ML+MU+1
IND=0

J0=MU+2
J1=MIN(N,M)-1
IF(J1.GE.J0) THEN
DO JZ=J0,J1
I0=M+1-JZ
DO I=I0,ML
B(I,JZ)=0.D0
ENDDO
ENDDO
ENDIF
JZ=J1
JU=0

n_m_one=N-1
IF(n_m_one.GE.1) THEN
DO K=1,n_m_one
KP1=K+1
JZ=JZ+1
IF(JZ.LE.N.AND.ML.GE.1) THEN
DO I=1,ML
B(I,JZ)=0.D0
ENDDO
ENDIF

LM=MIN(ML,N-K)
call IAMAX(B(M,K),LM+1, OUT)
L=OUT+M-1
IPVT(K)=L+K-M
IF(B(L,K).EQ.0.D0) GO TO 10
IF(L.NE.M) THEN
T=B(L,K)
B(L,K)=B(M,K)
B(M,K)=T
ENDIF
T=-1.D0/B(M,K)
CALL SCALE(LM,T,B(M+1,K))

JU=MIN(MAX(JU,MU+IPVT(K)),N)
MM=M
IF(JU.GE.KP1) THEN
DO J=KP1,JU
L=L-1
MM=MM-1
T=B(L,J)
IF(L.NE.MM) THEN
B(L,J)=B(MM,J)
B(MM,J)=T
ENDIF
CALL DAXPY(LM,T,B(M+1,K),B(MM+1,J))
ENDDO
ENDIF
GO TO 20
10     ind=k
20     CONTINUE
ENDDO
ENDIF
IPVT(N)=N
IF(B(M,N).EQ.0.D0) IND=N
END SUBROUTINE NSBFAC

SUBROUTINE DAXPY(N,A,X,Y)
INTEGER N, I
REAL X(*),Y(*),A
DO I=1,N
Y(I)=Y(I)+A*X(I)
ENDDO
END SUBROUTINE DAXPY 

SUBROUTINE IAMAX(A,N,FINAL)
INTEGER N, I, FINAL 
REAL A(*),T
T=0.d0
FINAL=1   ! defined result even if all entries are zero
DO I=1,N
IF(ABS(A(I)).GT.T) THEN
t=abs(A(I))
FINAL=I
ENDIF
enddo
END SUBROUTINE IAMAX 

SUBROUTINE SCALE(N,T,A)
INTEGER N, I
REAL A(*),T
DO I=1,N
A(I)=T*A(I)
ENDDO
END SUBROUTINE SCALE 

SUBROUTINE NSBSLV(A,LDA,N,ML,MU,IPVT,b,x)
!--------------------------------------------------------------------
!     Solve banded linear system Ax = b
!     INPUTS:
!     A   : banded matrix as output of LU factorization by NSBFAC
!           (see storing mode in NSBFAC subroutine).
!     LDA : 1st dimension of A in calling program (lda.ge.2ml+mu+1)
!     N   : order of A                             -----------------
!     ML  : number of lower diagonals
!     MU  : number of upper diagonals
!     IPVT: integer vector of size N storing the pivoting indices
!           as output of NSBFAC.
!     b   : second member vector
!     OUTPUT:
!     x   : solution vector
!---------------------------------------------------------------------

INTEGER :: N, ML, MU, LDA
REAL :: A(LDA,*),B(*),X(*),T
INTEGER IPVT(*)
INTEGER :: I, K, L, M, LM, LA, LB, n_m_one 
DO I=1,N
X(I)=B(I)
ENDDO
M=ML+MU+1
n_m_one=N-1
!     solve L*y = b
IF(ML.NE.0.AND.n_m_one.GE.1) THEN
DO K=1,n_m_one
LM=MIN(ML,N-K)
L=IPVT(K)
T=X(L)
IF(L.NE.K) THEN
X(L)=X(K)
X(K)=T
ENDIF
CALL DAXPY(LM,T,A(M+1,K),X(K+1))
ENDDO
ENDIF
!     solve U*y = x
DO K=N,1,-1
X(K)=X(K)/A(M,K)
LM=MIN(K,M)-1
LA=M-LM
LB=K-LM
T=-X(K)
CALL DAXPY(LM,T,A(LA,K),X(LB))
ENDDO
END SUBROUTINE NSBSLV

! ==================================================================================
! v1.11: cloud optical properties from a table
! ==================================================================================
subroutine read_cld_optics_table()
! Sets cld_Q_sw_eff, cld_ssa_sw, cld_g_sw and cld_Q_lw_eff, cld_ssa_lw, cld_g_lw from the
! rows of cld_optics_file for species cld_species and radius cld_r_part. Row format:
!   species  r_um  band(sw|lw)  lambda_um  Q_ext  w0  g  [anything after is ignored]
! Blank lines and text after '#' are skipped. Every PE reads the file (it is small).
integer, parameter :: nmax_r = 200
character(len=512) :: line
character(len=64)  :: sp, band
real    :: r_um, lam, q, w, g, r_want, radii(nmax_r)
real    :: lam_b(2), q_b(2), w_b(2), g_b(2)
integer :: u, io, nline, ib, nfound(2), nr, i, kb, io2
character(len=1024) :: msg
character(len=16) :: rtxt
character(len=64) :: osp            ! species label looked up in the optics table

osp = cld_optics_species
if (len_trim(osp) == 0) osp = cld_species
r_want = cld_r_part * 1.0e6
tab_sw_found = .false.                      ! v1.13: band rows sw1..sw8 of this read only
tab_lw_found = .false.                      ! v1.14: band rows lw1..lw8
nfound = 0; nr = 0; nline = 0
open(newunit=u, file=trim(cld_optics_file), status='old', action='read', iostat=io)
if (io /= 0) call error_mesg('two_stream_scatter_rad', 'cannot open cld_optics_file "'// &
                             trim(cld_optics_file)//'"', FATAL)
do
  read(u, '(a)', iostat=io) line
  if (io /= 0) exit
  nline = nline + 1
  i = index(line, '#')
  if (i > 0) line(i:) = ' '
  if (len_trim(line) == 0) cycle
  read(line, *, iostat=io) sp, r_um, band, lam, q, w, g
  if (io /= 0) then
    write(msg, '(a,i0,a)') 'cld_optics_file "'//trim(cld_optics_file)//'", line ', nline, &
         ': expected  species r_um band lambda_um Q_ext w0 g'
    call error_mesg('two_stream_scatter_rad', trim(msg), FATAL)
  endif
  if (uppercase(trim(sp)) /= uppercase(trim(osp))) cycle
  if (nr < nmax_r) then
    if (.not. any(abs(radii(1:nr) - r_um) <= cld_optics_rtol*max(r_um, tiny(r_um)))) then
      nr = nr + 1; radii(nr) = r_um
    endif
  endif
  if (abs(r_um - r_want) > cld_optics_rtol * r_want) cycle
  select case (uppercase(trim(band)))
  case ('SW'); ib = 1
  case ('LW'); ib = 2
  case default
    ! v1.13: band rows sw1..sw8 for the multi-band SW
    kb = 0
    if (len_trim(band) >= 3) then
      if (uppercase(band(1:2)) == 'SW' .or. uppercase(band(1:2)) == 'LW') then
        read(band(3:len_trim(band)), *, iostat=io2) kb
        if (io2 /= 0) kb = 0
      endif
    endif
    if (kb < 1 .or. kb > min(MAX_SW_BANDS, MAX_LW_BANDS)) then
      write(msg, '(a,i0,a,i0,a)') 'cld_optics_file "'//trim(cld_optics_file)//'", line ', nline, &
           ': band must be sw, lw, sw1..sw', MAX_SW_BANDS, ' or lw1..lw8, got "'//trim(band)//'"'
      call error_mesg('two_stream_scatter_rad', trim(msg), FATAL)
    endif
    if (uppercase(band(1:2)) == 'SW') then
      if (tab_sw_found(kb)) call error_mesg('two_stream_scatter_rad', 'cld_optics_file "'// &
          trim(cld_optics_file)//'" has more than one '//trim(band)//' row for '//trim(osp)// &
          ' at this radius', FATAL)
      tab_sw_found(kb) = .true.
      tab_lam_sw(kb) = lam; tab_Q_sw(kb) = q; tab_ssa_sw(kb) = w; tab_g_sw(kb) = g
    else
      if (tab_lw_found(kb)) call error_mesg('two_stream_scatter_rad', 'cld_optics_file "'// &
          trim(cld_optics_file)//'" has more than one '//trim(band)//' row for '//trim(osp)// &
          ' at this radius', FATAL)
      tab_lw_found(kb) = .true.
      tab_lam_lw(kb) = lam; tab_Q_lw(kb) = q; tab_ssa_lw(kb) = w; tab_g_lw(kb) = g
    endif
    cycle
  end select
  nfound(ib) = nfound(ib) + 1
  lam_b(ib) = lam; q_b(ib) = q; w_b(ib) = w; g_b(ib) = g
enddo
close(u)

write(rtxt, '(g12.5)') r_want
if (any(nfound > 1)) call error_mesg('two_stream_scatter_rad', 'cld_optics_file "'// &
    trim(cld_optics_file)//'" has more than one row per band for '//trim(osp)// &
    ' at r = '//trim(adjustl(rtxt))//' um', FATAL)
if (any(nfound == 0)) then
  if (nr == 0) then
    msg = 'no rows for species "'//trim(osp)//'"'
  else
    msg = 'radii in the table for '//trim(osp)//' (um):'
    do i = 1, nr
      write(rtxt, '(g12.5)') radii(i)
      msg = trim(msg)//' '//trim(adjustl(rtxt))
    enddo
  endif
  write(rtxt, '(g12.5)') r_want
  call error_mesg('two_stream_scatter_rad', 'cld_optics_file "'//trim(cld_optics_file)// &
       '": no '//trim(merge('sw', 'lw', nfound(1) == 0))//' row for '//trim(osp)// &
       ' at cld_r_part = '//trim(adjustl(rtxt))//' um; '//trim(msg), FATAL)
endif

cld_Q_sw_eff = q_b(1); cld_ssa_sw = w_b(1); cld_g_sw = g_b(1)
cld_Q_lw_eff = q_b(2); cld_ssa_lw = w_b(2); cld_g_lw = g_b(2)
if (mpp_pe() == 0) then
  write(*,'(a)') ' two_stream_scatter_rad: cloud optics from '//trim(cld_optics_file)//' for '// &
       trim(osp)//', r = '//trim(adjustl(rtxt))//' um (namelist Q, ssa, g overridden)'
  write(*,'(a,f8.4,a,3f9.4)') ' two_stream_scatter_rad:   SW row lambda =', lam_b(1), ' um: Q, ssa, g =', &
       q_b(1), w_b(1), g_b(1)
  write(*,'(a,f8.4,a,3f9.4)') ' two_stream_scatter_rad:   LW row lambda =', lam_b(2), ' um: Q, ssa, g =', &
       q_b(2), w_b(2), g_b(2)
endif

end subroutine read_cld_optics_table



! ==================================================================================
! v1.13: multi-band SW setup and diagnostics
! ==================================================================================
subroutine setup_sw_bands()
! Checks the band namelist and resolves the per-band values (bsw_*, btest_*, bcld_*).
integer :: k
logical :: from_tab, fallback
character(len=256) :: msg
if (n_sw_bands < 1 .or. n_sw_bands > MAX_SW_BANDS) then
  write(msg, '(a,i0)') 'n_sw_bands must lie in 1..', MAX_SW_BANDS
  call error_mesg('two_stream_scatter_rad', trim(msg), FATAL)
endif
if (n_sw_bands > 1) then
  if (sw_flag /= sw_GENERIC) call error_mesg('two_stream_scatter_rad', &
      'n_sw_bands > 1 needs sw_optical_depth = "generic".', FATAL)
  if (sw_solver_flag /= SOLVER_ADDING) call error_mesg('two_stream_scatter_rad', &
      'n_sw_bands > 1 needs sw_solver = "adding".', FATAL)
  if (any(sw_band_frac(1:n_sw_bands) < 0.0)) call error_mesg('two_stream_scatter_rad', &
      'n_sw_bands > 1: set sw_band_frac (>= 0) for every band.', FATAL)
  if (abs(sum(sw_band_frac(1:n_sw_bands)) - 1.0) > 1.0e-6) call error_mesg('two_stream_scatter_rad', &
      'sw_band_frac(1:n_sw_bands) must sum to 1.', FATAL)
endif
fallback = .false.
do k = 1, n_sw_bands
  bsw_abs_a(k) = sw_abs_a;        if (sw_abs_a_band(k) >= 0.0)        bsw_abs_a(k) = sw_abs_a_band(k)
  bsw_sca_a(k) = sw_sca_a;        if (sw_sca_a_band(k) >= 0.0)        bsw_sca_a(k) = sw_sca_a_band(k)
  btest_tau(k) = test_cld_tau_sw; if (test_cld_tau_sw_band(k) >= 0.0) btest_tau(k) = test_cld_tau_sw_band(k)
  btest_ssa(k) = test_cld_ssa_sw; if (test_cld_ssa_sw_band(k) >= 0.0) btest_ssa(k) = test_cld_ssa_sw_band(k)
  if (test_cld_g_sw_band(k) > -1.0) then
    btest_g(k) = test_cld_g_sw_band(k)
  elseif (test_cld_g_sw > -1.0) then
    btest_g(k) = test_cld_g_sw
  else
    btest_g(k) = g_asym
  endif
  from_tab = tab_sw_found(k)
  bcld_Q(k)   = cld_Q_sw_eff; if (from_tab) bcld_Q(k)   = tab_Q_sw(k)
  bcld_ssa(k) = cld_ssa_sw;   if (from_tab) bcld_ssa(k) = tab_ssa_sw(k)
  bcld_g(k)   = cld_g_sw;     if (from_tab) bcld_g(k)   = tab_g_sw(k)
  if (cld_Q_sw_band(k)   >= 0.0)  bcld_Q(k)   = cld_Q_sw_band(k)
  if (cld_ssa_sw_band(k) >= 0.0)  bcld_ssa(k) = cld_ssa_sw_band(k)
  if (cld_g_sw_band(k)   > -1.0)  bcld_g(k)   = cld_g_sw_band(k)
  if (.not. from_tab .and. (cld_Q_sw_band(k) < 0.0 .or. cld_ssa_sw_band(k) < 0.0 .or. cld_g_sw_band(k) <= -1.0)) &
    fallback = .true.
  if (bsw_abs_a(k) < 0.0 .or. bsw_sca_a(k) < 0.0 .or. bcld_Q(k) < 0.0) call error_mesg('two_stream_scatter_rad', &
      'SW band absorption, scattering and cloud Q must be non-negative.', FATAL)
  if (btest_ssa(k) > 1.0 .or. bcld_ssa(k) < 0.0 .or. bcld_ssa(k) > 1.0) call error_mesg('two_stream_scatter_rad', &
      'SW band single-scattering albedos must lie in [0, 1].', FATAL)
  if (btest_g(k) <= -1.0 .or. btest_g(k) >= 1.0 .or. bcld_g(k) <= -1.0 .or. bcld_g(k) >= 1.0) &
    call error_mesg('two_stream_scatter_rad', 'SW band asymmetry factors must lie in (-1, 1).', FATAL)
enddo
if (n_sw_bands > 1 .and. mpp_pe() == 0) then
  write(*,'(a,i0,a)') ' two_stream_scatter_rad: ', n_sw_bands, ' SW bands (adding solver)'
  write(*,'(a)') ' two_stream_scatter_rad:   band  frac      sw_abs_a    sw_sca_a    cld_Q     cld_ssa   cld_g'
  do k = 1, n_sw_bands
    write(*,'(a,i5,f8.4,2es12.4,3f10.5)') ' two_stream_scatter_rad: ', k, sw_band_frac(k), bsw_abs_a(k), &
         bsw_sca_a(k), bcld_Q(k), bcld_ssa(k), bcld_g(k)
  enddo
endif
if (n_sw_bands > 1 .and. do_cld_sw_opacity .and. fallback) call error_mesg('two_stream_scatter_rad', &
    'some SW bands have no cld_*_sw_band value or optics-table row sw<k>: they use the single-band '// &
    'cloud optics (cld_Q_sw_eff, cld_ssa_sw, cld_g_sw).', NOTE)
end subroutine setup_sw_bands

! ==================================================================================

subroutine register_sw_band_diags(axes, Time)
integer, intent(in), dimension(4) :: axes
type(time_type), intent(in)       :: Time
integer :: k
character(len=8) :: kt
if (n_sw_bands <= 1) return
do k = 1, n_sw_bands
  write(kt, '(i0)') k
  id_swup_toa_b(k) = register_diag_field(mod_name, 'swup_toa_b'//trim(kt), axes(1:2), Time, &
       'SW flux up at TOA, band '//trim(kt), 'W/m^2', missing_value=missing_value)
  id_swdn_sfc_b(k) = register_diag_field(mod_name, 'swdn_sfc_b'//trim(kt), axes(1:2), Time, &
       'Net SW absorbed at the surface, band '//trim(kt), 'W/m^2', missing_value=missing_value)
  id_flux_sw_down_b(k) = register_diag_field(mod_name, 'flux_sw_down_b'//trim(kt), (/axes(1), axes(2), axes(4)/), &
       Time, 'SW flux down (direct + diffuse), band '//trim(kt), 'W/m^2', missing_value=missing_value)
  id_tdt_solar_b(k) = register_diag_field(mod_name, 'tdt_solar_b'//trim(kt), axes(1:3), Time, &
       'Temperature tendency due to SW band '//trim(kt), 'K/s', missing_value=missing_value)
enddo
end subroutine register_sw_band_diags


! ==================================================================================
! v1.14: multi-band ("picket fence") LW setup and diagnostics
! ==================================================================================
subroutine setup_lw_bands()
integer :: k
character(len=256) :: msg
if (n_lw_bands < 1 .or. n_lw_bands > MAX_LW_BANDS) then
  write(msg, '(a,i0)') 'n_lw_bands must lie in 1..', MAX_LW_BANDS
  call error_mesg('two_stream_scatter_rad', trim(msg), FATAL)
endif
if (n_lw_bands > 1) then
  if (lw_solver_flag == SOLVER_CENTRED) call error_mesg('two_stream_scatter_rad', &
      'n_lw_bands > 1 needs lw_solver = "dda" or "toon89".', FATAL)
  if (len_trim(lw_beta_file) > 0) then
    call read_lw_beta_table()          ! v1.15: replaces lw_band_frac
  else
    if (any(lw_band_frac(1:n_lw_bands) < 0.0)) call error_mesg('two_stream_scatter_rad', &
        'n_lw_bands > 1: set lw_band_frac (>= 0) for every band.', FATAL)
    if (abs(sum(lw_band_frac(1:n_lw_bands)) - 1.0) > 1.0e-6) call error_mesg('two_stream_scatter_rad', &
        'lw_band_frac(1:n_lw_bands) must sum to 1.', FATAL)
  endif
  if (any(lw_alpha_band(1:n_lw_bands) < 0.0)) call error_mesg('two_stream_scatter_rad', &
      'lw_alpha_band must be >= 0.', FATAL)
  if (lw_p_ref <= 0.0) call error_mesg('two_stream_scatter_rad', 'lw_p_ref must be > 0.', FATAL)
else
  if (len_trim(lw_beta_file) > 0) call error_mesg('two_stream_scatter_rad', &
      'lw_beta_file needs n_lw_bands > 1.', FATAL)
endif
do k = 1, n_lw_bands
  blw_abs_a(k) = lw_abs_a;         if (lw_abs_a_band(k) >= 0.0)        blw_abs_a(k) = lw_abs_a_band(k)
  blw_sca_a(k) = lw_sca_a;         if (lw_sca_a_band(k) >= 0.0)        blw_sca_a(k) = lw_sca_a_band(k)
  blw_test_tau(k) = test_cld_tau_lw; if (test_cld_tau_lw_band(k) >= 0.0) blw_test_tau(k) = test_cld_tau_lw_band(k)
  blw_test_ssa(k) = test_cld_ssa_lw; if (test_cld_ssa_lw_band(k) >= 0.0) blw_test_ssa(k) = test_cld_ssa_lw_band(k)
  blw_cld_Q(k)   = cld_Q_lw_eff; if (tab_lw_found(k)) blw_cld_Q(k)   = tab_Q_lw(k)
  blw_cld_ssa(k) = cld_ssa_lw;   if (tab_lw_found(k)) blw_cld_ssa(k) = tab_ssa_lw(k)
  blw_cld_g(k)   = cld_g_lw;     if (tab_lw_found(k)) blw_cld_g(k)   = tab_g_lw(k)
  if (cld_Q_lw_band(k)   >= 0.0)  blw_cld_Q(k)   = cld_Q_lw_band(k)
  if (cld_ssa_lw_band(k) >= 0.0)  blw_cld_ssa(k) = cld_ssa_lw_band(k)
  if (cld_g_lw_band(k)   > -1.0)  blw_cld_g(k)   = cld_g_lw_band(k)
  if (blw_abs_a(k) < 0.0 .or. blw_sca_a(k) < 0.0 .or. blw_cld_Q(k) < 0.0) call error_mesg('two_stream_scatter_rad', &
      'LW band absorption, scattering and cloud Q must be non-negative.', FATAL)
  if (blw_test_ssa(k) > 1.0 .or. blw_cld_ssa(k) < 0.0 .or. blw_cld_ssa(k) > 1.0) call error_mesg('two_stream_scatter_rad', &
      'LW band single-scattering albedos must lie in [0, 1].', FATAL)
  if (blw_cld_g(k) <= -1.0 .or. blw_cld_g(k) >= 1.0) call error_mesg('two_stream_scatter_rad', &
      'LW band asymmetry factors must lie in (-1, 1).', FATAL)
enddo
if (n_lw_bands > 1 .and. mpp_pe() == 0) then
  write(*,'(a,i0,a)') ' two_stream_scatter_rad: ', n_lw_bands, ' LW bands (picket fence)'
  write(*,'(a)') ' two_stream_scatter_rad:   band  Planck share  lw_abs_a    lw_sca_a    cld_Q     cld_ssa   cld_g'
  do k = 1, n_lw_bands
    write(*,'(a,i5,f12.4,2es12.4,3f10.5)') ' two_stream_scatter_rad: ', k, lw_band_frac(k), blw_abs_a(k), &
         blw_sca_a(k), blw_cld_Q(k), blw_cld_ssa(k), blw_cld_g(k)
  enddo
  if (any(lw_alpha_band(1:n_lw_bands) /= 0.0)) write(*,'(a,8f8.4)') &
       ' two_stream_scatter_rad:   lw_alpha_band (kappa = lw_abs_a_band (p/lw_p_ref)**alpha):', lw_alpha_band(1:n_lw_bands)
  if (any(lw_alpha_band(1:n_lw_bands) /= 0.0)) write(*,'(a,es12.4,a)') ' two_stream_scatter_rad:   lw_p_ref =', lw_p_ref, ' Pa'
endif
end subroutine setup_lw_bands

! ==================================================================================

subroutine register_lw_band_diags(axes, Time)
integer, intent(in), dimension(4) :: axes
type(time_type), intent(in)       :: Time
integer :: k
character(len=8) :: kt
if (n_lw_bands <= 1) return
do k = 1, n_lw_bands
  write(kt, '(i0)') k
  id_olr_b(k) = register_diag_field(mod_name, 'olr_b'//trim(kt), axes(1:2), Time, &
       'Outgoing LW radiation, band '//trim(kt), 'W/m^2', missing_value=missing_value)
  id_lwdn_sfc_b(k) = register_diag_field(mod_name, 'lwdn_sfc_b'//trim(kt), axes(1:2), Time, &
       'LW flux down at the surface, band '//trim(kt), 'W/m^2', missing_value=missing_value)
  id_tdt_lw_b(k) = register_diag_field(mod_name, 'tdt_lw_b'//trim(kt), axes(1:3), Time, &
       'Temperature tendency due to LW band '//trim(kt), 'K/s', missing_value=missing_value)
enddo
end subroutine register_lw_band_diags

! ==================================================================================
! v1.12: condensate species from a table
! ==================================================================================
subroutine read_lw_beta_table()
! v1.15: reads lw_beta_file, rows "T beta_1 ... beta_n" with n = n_lw_bands exactly, T strictly
! increasing, beta >= 0. Blank lines and text after '#' are skipped. Rows are renormalised to sum to 1
! (FATAL if a row sum is off by more than 1e-3), so linear interpolation keeps sum_b beta_b(T) = 1.
! Every PE reads the file (it is small).
integer, parameter :: MAXROWS = 20000
character(len=1024) :: line
character(len=512)  :: msg
real, allocatable :: tt(:), bb(:,:)
real :: v(MAX_LW_BANDS + 1), s
integer :: u, io, io2, nline, m, i, b_

if (allocated(beta_T)) deallocate(beta_T)
if (allocated(beta_tab)) deallocate(beta_tab)
allocate(tt(MAXROWS), bb(MAXROWS, n_lw_bands))
m = 0; nline = 0
open(newunit=u, file=trim(lw_beta_file), status='old', action='read', iostat=io)
if (io /= 0) call error_mesg('two_stream_scatter_rad', 'cannot open lw_beta_file "'//trim(lw_beta_file)//'"', FATAL)
do
  read(u, '(a)', iostat=io) line
  if (io /= 0) exit
  nline = nline + 1
  i = index(line, '#')
  if (i > 0) line(i:) = ' '
  if (len_trim(line) == 0) cycle
  read(line, *, iostat=io) v(1:n_lw_bands+1)
  read(line, *, iostat=io2) v(1:n_lw_bands+2)       ! one value too many must fail
  if (io /= 0 .or. (io2 == 0 .and. n_lw_bands < MAX_LW_BANDS)) then
    write(msg, '(a,i0,a,i0,a)') 'lw_beta_file "'//trim(lw_beta_file)//'", line ', nline, &
         ': expected T and ', n_lw_bands, ' Planck shares (n_lw_bands)'
    call error_mesg('two_stream_scatter_rad', trim(msg), FATAL)
  endif
  m = m + 1
  if (m > MAXROWS) call error_mesg('two_stream_scatter_rad', 'lw_beta_file: too many rows', FATAL)
  tt(m) = v(1); bb(m,:) = v(2:n_lw_bands+1)
enddo
close(u)

if (m < 2) call error_mesg('two_stream_scatter_rad', 'lw_beta_file: needs at least 2 rows', FATAL)
if (any(tt(2:m) <= tt(1:m-1))) call error_mesg('two_stream_scatter_rad', &
    'lw_beta_file: T must increase strictly from row to row', FATAL)
if (any(bb(1:m,:) < 0.0)) call error_mesg('two_stream_scatter_rad', 'lw_beta_file: Planck shares must be >= 0', FATAL)
do i = 1, m
  s = sum(bb(i,:))
  if (abs(s - 1.0) > 1.0e-3) then
    write(msg, '(a,f10.2,a,f10.6)') 'lw_beta_file: shares at T =', tt(i), ' K sum to', s
    call error_mesg('two_stream_scatter_rad', trim(msg), FATAL)
  endif
  if (abs(s - 1.0) > 1.0e-12) bb(i,:) = bb(i,:) / s
enddo
n_beta = m
allocate(beta_T(m), beta_tab(m, n_lw_bands))
beta_T = tt(1:m); beta_tab = bb(1:m,:)
deallocate(tt, bb)
if (mpp_pe() == 0) then
  write(*,'(a,i0,a,f8.1,a,f8.1,a)') ' two_stream_scatter_rad: Planck shares beta_b(T) from '//trim(lw_beta_file)// &
       ' (', m, ' rows, ', beta_T(1), '-', beta_T(m), ' K; lw_band_frac ignored)'
  do i = 1, 4
    s = 1000.0 * i
    write(*,'(a,f7.0,a,8f8.4)') ' two_stream_scatter_rad:   beta(', s, ' K) =', &
         (lw_beta(s, b_), b_ = 1, n_lw_bands)
  enddo
endif
end subroutine read_lw_beta_table

! ==================================================================================

elemental real function lw_beta(tv, b)
! v1.15: Planck share of LW band b at temperature tv from the lw_beta_file table:
! linear in T between rows, clamped outside the table range.
real, intent(in)    :: tv
integer, intent(in) :: b
integer :: lo, hi, mid
real :: w
if (tv <= beta_T(1)) then
  lw_beta = beta_tab(1, b); return
endif
if (tv >= beta_T(n_beta)) then
  lw_beta = beta_tab(n_beta, b); return
endif
lo = 1; hi = n_beta
do while (hi - lo > 1)
  mid = (lo + hi) / 2
  if (beta_T(mid) <= tv) then
    lo = mid
  else
    hi = mid
  endif
enddo
w = (tv - beta_T(lo)) / (beta_T(hi) - beta_T(lo))
lw_beta = beta_tab(lo, b) + w * (beta_tab(hi, b) - beta_tab(lo, b))
end function lw_beta

! ==================================================================================

subroutine read_cld_species_table()
! Sets cld_A, cld_B, cld_p_coeff, cld_mh_coeff, cld_rho_part and cld_mu_gas from the row of
! cld_species_file whose first column is cld_species (case-insensitive). Row format:
!   species  cld_A  cld_B  cld_p_coeff  cld_mh_coeff  cld_rho_part  cld_mu_gas  [note ...]
! Blank lines and text after '#' are skipped. Every PE reads the file (it is small).
character(len=512)  :: line
character(len=64)   :: sp
character(len=1024) :: msg
real    :: v(6), vb(6)
integer :: u, io, nline, nfound, i

nfound = 0; nline = 0; msg = ''
open(newunit=u, file=trim(cld_species_file), status='old', action='read', iostat=io)
if (io /= 0) call error_mesg('two_stream_scatter_rad', 'cannot open cld_species_file "'// &
                             trim(cld_species_file)//'"', FATAL)
do
  read(u, '(a)', iostat=io) line
  if (io /= 0) exit
  nline = nline + 1
  i = index(line, '#')
  if (i > 0) line(i:) = ' '
  if (len_trim(line) == 0) cycle
  read(line, *, iostat=io) sp, v
  if (io /= 0) then
    write(msg, '(a,i0,a)') 'cld_species_file "'//trim(cld_species_file)//'", line ', nline, &
         ': expected  species cld_A cld_B cld_p_coeff cld_mh_coeff cld_rho_part cld_mu_gas'
    call error_mesg('two_stream_scatter_rad', trim(msg), FATAL)
  endif
  if (len_trim(msg) + len_trim(sp) + 2 < len(msg)) msg = trim(msg)//' '//trim(sp)
  if (uppercase(trim(sp)) /= uppercase(trim(cld_species))) cycle
  nfound = nfound + 1
  vb = v
enddo
close(u)

if (nfound == 0) call error_mesg('two_stream_scatter_rad', 'cld_species_file "'// &
    trim(cld_species_file)//'" has no row for cld_species = "'//trim(cld_species)// &
    '"; species in the file:'//trim(msg), FATAL)
if (nfound > 1) call error_mesg('two_stream_scatter_rad', 'cld_species_file "'// &
    trim(cld_species_file)//'" has more than one row for '//trim(cld_species), FATAL)

cld_A = vb(1); cld_B = vb(2); cld_p_coeff = vb(3); cld_mh_coeff = vb(4)
cld_rho_part = vb(5); cld_mu_gas = vb(6)
if (mpp_pe() == 0) then
  write(*,'(a)') ' two_stream_scatter_rad: '//trim(cld_species)//' from '//trim(cld_species_file)// &
       ' (namelist values overridden)'
  write(*,'(a,f9.4,f11.2,2f8.4,a,f9.2,a,f9.3)') ' two_stream_scatter_rad:   cld_A, cld_B, p_coeff, mh_coeff =', &
       cld_A, cld_B, cld_p_coeff, cld_mh_coeff, ';  rho_part =', cld_rho_part, ', mu_gas =', cld_mu_gas
endif

end subroutine read_cld_species_table

end module two_stream_scatter_rad_mod