"""Radiocarbon unit conversions for historical literature notebooks (Stuiver & Polach 1977)."""

import numpy as np


def pmc_to_delta14c_permil(pmc):
    """C14 (% modern) → δ14C (‰ vs 1950 oxalic): (PMC/100 − 1) × 1000."""
    return (pmc / 100.0 - 1.0) * 1000.0


def pmc_unc_to_delta14c_unc(pmc_unc):
    """σ(% modern) → σ(δ14C); linear map with slope 10 ‰ per 1 % modern."""
    return 10.0 * pmc_unc


def delta14c_from_delta13(delta14c, delc13):
    """δ14C + δ13C → Δ14C (Stuiver & Polach 1977)."""
    return delta14c - 2 * (delc13 + 25) * (1 + delta14c / 1000)


def delta14c_unc_from_delta13(delta14c, delc13, delta14c_unc):
    """Propagate σ(δ14C) to σ(Δ14C); δ13C uncertainty assumed negligible."""
    d_delta_d_delta14 = 1 - 2 * (delc13 + 25) / 1000
    return np.abs(d_delta_d_delta14) * delta14c_unc
