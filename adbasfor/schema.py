"""Names and sizes of the model's inputs and outputs, each stated once.

The enums index tensors directly: `params[Param.BETA]`, `weather[:, Weather.T]`,
`output[:, Output.GPP_gCm2d]`. Member names are BASFOR's own: `Param` follows
basfor/parameters/parameters.txt and basfor/model/set_params.f90, `Output` the order in which
basfor/model/BASFOR.f90 writes its output (named as in basfor/initialisation/initialise_BASFOR_general.R);
tests/test_schema.py checks both against those files.
"""

from enum import IntEnum
from typing import Generic, Literal, TypedDict, TypeVar, get_args

# BASFOR selects its variant at compile time, so each one is its own library: BASFOR_<variant>.so.
Variant = Literal["coniferous", "deciduous"]
VARIANTS: tuple[Variant, ...] = get_args(Variant)


def check_variant(variant: str) -> Variant:
    """`variant` if it names a variant, else ValueError."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    return variant


class Param(IntEnum):
    """The 59 parameters, in the order of set_params.f90."""

    # Trees
    BETA = 0
    CBTREE0 = 1
    CLTREE0 = 2
    CRTREE0 = 3
    CSTREE0 = 4
    FB = 5
    FLMAX = 6
    FNCLMIN = 7
    FS = 8
    FTCCLMIN = 9
    GAMMA = 10
    KAC = 11
    KACEXP = 12
    KBA = 13
    KEXT = 14
    KH = 15
    KHEXP = 16
    KNMIN = 17
    KNUPT = 18
    KRAININT = 19
    LUEMAX = 20
    NCLMAX = 21
    NCR = 22
    NCW = 23
    SLA = 24
    TCCB = 25
    TCCLMAX = 26
    TCCR = 27
    TOPT = 28
    TTOL = 29
    TRANCO = 30
    WOODDENS = 31
    # Soil
    CLITT0 = 32
    CSOM0 = 33
    CNLITT0 = 34
    CNSOMF0 = 35
    CNSOMS0 = 36
    FCSOMF0 = 37
    FLITTSOMF = 38
    FSOMFSOMS = 39
    RNLEACH = 40
    KNEMIT = 41
    NMIN0 = 42
    TCLITT = 43
    TCSOMF = 44
    TCSOMS = 45
    TMAXF = 46
    TSIGMAF = 47
    RFN2O = 48
    WFPS50N2O = 49
    # Soil water
    ROOTD = 50
    WCST = 51
    FWCAD = 52
    FWCWP = 53
    FWCFC = 54
    FWCWET = 55
    # Stand and site
    TREEDENS0 = 56
    LAT = 57
    LAIMAX = 58


class Weather(IntEnum):
    """Columns of the weather matrix, one row per day; as in basfor/weather/weather_<site>.txt."""

    year = 0
    doy = 1
    GR = 2  # global radiation
    T = 3  # temperature
    RAIN = 4
    WN = 5  # wind speed
    VP = 6  # vapour pressure


class Event(IntEnum):
    """Columns of a management calendar, one row per event."""

    year = 0
    doy = 1
    amount = 2  # nitrogen for fertilisation and deposition, a fraction for pruning and thinning


class Output(IntEnum):
    """The 36 outputs, one column per output and one row per day."""

    Time = 0  # decimal year
    year = 1
    doy = 2
    AC = 3
    dCLold = 4
    dCLsenNdef = 5
    dLAIold = 6
    dNLdeath = 7
    dNLlitt = 8
    LAI = 9
    LAIcrit = 10
    LAIsurv = 11
    NL = 12
    NLsurv = 13
    NLsurvMIN = 14
    recycNLold = 15
    retrNLMAX = 16
    CL = 17
    Cwood = 18
    CLBS = 19
    CR = 20
    CRES = 21
    WC = 22
    CLITT = 23
    CSOM = 24
    Csoil = 25
    Nsoil = 26
    DBH = 27
    H = 28
    Rsoil = 29
    NEE_gCm2d = 30
    GPP_gCm2d = 31
    Reco_gCm2d = 32
    ET_mmd = 33
    NemissionN2O = 34
    NemissionNO = 35


Array = TypeVar("Array")


class Drivers(TypedDict, Generic[Array]):
    """Everything but the parameters that a run takes, as keyword arguments, in the array type of
    the front end: `Drivers[np.ndarray]` for `adbasfor.run`, `Drivers[torch.Tensor]` for the module.

    `weather` has one row per day and the columns of `Weather`. Each calendar has one row per
    event, at most CALENDAR_ROWS, with the columns of `Event`; an empty calendar has shape (0, 3).
    """

    weather: Array
    fertilisation: Array
    n_deposition: Array
    pruning: Array
    thinning: Array


DRIVERS: tuple[str, ...] = tuple(Drivers.__annotations__)
CALENDARS = DRIVERS[1:]

NPARAMS = len(Param)
NWEATHER = len(Weather)
NEVENT = len(Event)
NOUT = len(Output)

# Array sizes fixed by the Fortran code; adbasfor._native pads the inputs to them.
NMAXDAYS = 60000  # rows of the weather matrix
PARAM_SLOTS = 100  # length of the parameter vector; the slots after the last parameter are unused
CALENDAR_ROWS = 100  # rows of each calendar; BASFOR marks unused rows with -1
NO_EVENT = -1.0
