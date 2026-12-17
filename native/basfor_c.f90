! C entry point for BASFOR. Resets all module variables first, because BASFOR keeps
! state between calls and would otherwise return different results on a second call.
!
! The arguments are explicit-shape arrays, not C pointers converted with c_f_pointer:
! flang would check those for contiguity at runtime, which Enzyme cannot differentiate.
subroutine BASFOR_C(params, matrix_weather, calendar_fert, calendar_ndep, &
                    calendar_prunt, calendar_thint, ndays, nout, y) bind(C, name="BASFOR_C")
  use, intrinsic :: iso_c_binding, only: c_int, c_double
  use reset, only: reset_all
  use parameters, only: NMAXDAYS
  implicit none

  integer(c_int), value :: ndays, nout
  real(c_double) :: params(100)
  real(c_double) :: matrix_weather(NMAXDAYS, 7)
  real(c_double) :: calendar_fert(100, 3), calendar_ndep(100, 3)
  real(c_double) :: calendar_prunt(100, 3), calendar_thint(100, 3)
  real(c_double) :: y(ndays, nout)

  call reset_all()

  call BASFOR(params, matrix_weather, calendar_fert, calendar_ndep, &
              calendar_prunt, calendar_thint, ndays, nout, y)
end subroutine BASFOR_C
