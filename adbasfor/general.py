"""Variants, fixed dimensions and output names of the compiled model."""

from typing import Literal, get_args

# BASFOR selects its variant at compile time, so each one is its own library: BASFOR_<variant>.so.
Variant = Literal["coniferous", "deciduous"]
VARIANTS: tuple[Variant, ...] = get_args(Variant)

NMAXDAYS = 60000  # rows of the weather matrix, fixed by the Fortran code
NPARAMS = 100  # length of the parameter vector; unused trailing entries are zero
NCALENDAR = 100  # rows of each management calendar; unused rows are -1
NWEATHER = 7  # year, doy, GR, T, RAIN, WN, VP

OUTPUT_NAMES = (
    "Time", "year", "doy",
    "AC", "dCLold", "dCLsenNdef", "dLAIold",
    "dNLdeath", "dNLlitt", "LAI", "LAIcrit",
    "LAIsurv", "NL", "NLsurv", "NLsurvMIN",
    "recycNLold", "retrNLMAX",
    "CL", "Cwood", "CLBS", "CR",
    "CRES", "WC", "CLITT", "CSOM",
    "Csoil", "Nsoil", "DBH", "H",
    "Rsoil", "NEE_gCm2d", "GPP_gCm2d", "Reco_gCm2d",
    "ET_mmd", "NemissionN2O", "NemissionNO",
)  # fmt: skip
NOUT = len(OUTPUT_NAMES)


def check_variant(variant: str) -> Variant:
    """`variant` if it names a variant, else ValueError."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    return variant
