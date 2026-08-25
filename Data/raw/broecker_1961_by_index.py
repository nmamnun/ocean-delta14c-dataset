"""Broecker & Olson (1961) Radiocarbon VIII Section II — by 1960 JGR chart index.

Manual transcription: column 2 = DELC13 (‰ PDB), column 3 = DELC14 / DELC14UNC (Δ ‰).
Parenthetical δ13C estimates in the paper are stored as given (e.g. -3.7).
Indices 138–165 omitted (not in Hist_C14_Obs Broecker et al. 1960).
"""

import numpy as np

BROECKER_1961_BY_INDEX = {
    1: {"DELC13": 0.1, "DELC14": -59, "DELC14UNC": 7},  # L-326A Gulf Stream
    2: {"DELC13": -3.7, "DELC14": -31, "DELC14UNC": 10},  # L-287E (est. δ13C)
    3: {"DELC13": -2.8, "DELC14": -49, "DELC14UNC": 6},  # L-326B Sargasso Sea
    4: {"DELC13": 3.3, "DELC14": -53, "DELC14UNC": 8},  # L-326C (est. δ13C)
    5: {"DELC13": -0.2, "DELC14": -51, "DELC14UNC": 5},  # L-465Z Sargasso Sea
    6: {"DELC13": 0.5, "DELC14": -56, "DELC14UNC": 5},  # L-367I Sargasso Sea
    7: {"DELC13": -1.0, "DELC14": -55, "DELC14UNC": 6},  # L-367K Sargasso Sea
    8: {"DELC13": -0.3, "DELC14": -41, "DELC14UNC": 6},  # L-367J Sargasso Sea
    9: {"DELC13": -0.7, "DELC14": -62, "DELC14UNC": 10},  # L-367L (est.)
    10: {"DELC13": 3.3, "DELC14": -32, "DELC14UNC": 8},  # L-464B (est. δ13C)
    11: {"DELC13": -3.5, "DELC14": -31, "DELC14UNC": 6},  # L-464D Sargasso Sea
    12: {"DELC13": 3.2, "DELC14": -51, "DELC14UNC": 6},  # L-326D Antilles Current
    13: {"DELC13": 0.6, "DELC14": -49, "DELC14UNC": 7},  # L-416A Florida Current
    14: {"DELC13": -0.9, "DELC14": -42, "DELC14UNC": 5},  # L-326E Antilles Current
    15: {"DELC13": 0.3, "DELC14": -41, "DELC14UNC": 10},  # L-326G Antilles Current
    16: {"DELC13": 5.8, "DELC14": -48, "DELC14UNC": 7},  # L-326F Antilles Current
    17: {"DELC13": 0.4, "DELC14": -43, "DELC14UNC": 5},  # L-326H Antilles Current
    18: {"DELC13": 2.4, "DELC14": -37, "DELC14UNC": 6},  # L-464O North Equatorial Current
    19: {"DELC13": 1.3, "DELC14": -52, "DELC14UNC": 9},  # L-326R West Caribbean (est. δ13C)
    20: {"DELC13": 5.5, "DELC14": -71, "DELC14UNC": 10},  # L-326P West Caribbean
    21: {"DELC13": -2.8, "DELC14": -49, "DELC14UNC": 7},  # L-326Q West Caribbean
    22: {"DELC13": 0.6, "DELC14": -43, "DELC14UNC": 6},  # L-326O East Caribbean
    23: {"DELC13": 3.8, "DELC14": -49, "DELC14UNC": 7},  # L-326L East Caribbean
    24: {"DELC13": 2.9, "DELC14": -52, "DELC14UNC": 7},  # L-326J East Caribbean
    25: {"DELC13": 3.4, "DELC14": -58, "DELC14UNC": 6},  # L-326I East Caribbean
    26: {"DELC13": 4.2, "DELC14": -48, "DELC14UNC": 7},  # L-326K East Caribbean
    27: {"DELC13": 2.5, "DELC14": -59, "DELC14UNC": 7},  # L-367Y East Mediterranean
    28: {"DELC13": -4.0, "DELC14": -93, "DELC14UNC": 7},  # L-367R Gulf of Corinth (Δ from δC14/δC13)
    29: {"DELC13": -3.7, "DELC14": -69, "DELC14UNC": 6},  # L-464R S. Equatorial (est. δ13C; δC14=-28±6)
    30: {"DELC13": -0.3, "DELC14": -52, "DELC14UNC": 6},  # L-334A S. Equatorial Current
    31: {"DELC13": -0.7, "DELC14": -61, "DELC14UNC": 10},  # L-334E (est.)
    32: {"DELC13": -2.1, "DELC14": -69, "DELC14UNC": 5},  # L-410D S. Equatorial Current
    33: {"DELC13": -5.0, "DELC14": -63, "DELC14UNC": 7},  # L-419B North Benguela Current
    34: {"DELC13": np.nan, "DELC14": -52, "DELC14UNC": 9},  # L-464T Brazil Current (est. Δ)
    35: {"DELC13": -5.9, "DELC14": -49, "DELC14UNC": 7},  # L-410E Brazil Current
    36: {"DELC13": -3.8, "DELC14": -36, "DELC14UNC": 7},  # L-465D Brazil Current
    37: {"DELC13": np.nan, "DELC14": -54, "DELC14UNC": 15},  # L-410JJ Central S. Atlantic (est. Δ)
    38: {"DELC13": -17.7, "DELC14": -78, "DELC14UNC": 15},  # L-444 Benguela plankton
    39: {"DELC13": -3.0, "DELC14": -56, "DELC14UNC": 5},  # L-410DD Central S. Atlantic
    40: {"DELC13": -2.6, "DELC14": -47, "DELC14UNC": 7},  # L-410AA Central S. Atlantic
    41: {"DELC13": -2.9, "DELC14": -52, "DELC14UNC": 6},  # L-465X Central S. Atlantic
    42: {"DELC13": -6.8, "DELC14": -38, "DELC14UNC": 7},  # L-410Y West Benguela
    43: {"DELC13": -0.7, "DELC14": -51, "DELC14UNC": 5},  # L-410S West Wind Drift
    44: {"DELC13": -8.3, "DELC14": -54, "DELC14UNC": 7},  # L-410W West Wind Drift
    45: {"DELC13": -3.9, "DELC14": -56, "DELC14UNC": 7},  # L-410X West Wind Drift
    46: {"DELC13": -1.1, "DELC14": -74, "DELC14UNC": 5},  # L-410Q Falkland Current
    47: {"DELC13": -3.3, "DELC14": -69, "DELC14UNC": 7},  # L-410R Falkland Current
    48: {"DELC13": -1.4, "DELC14": -73, "DELC14UNC": 6},  # L-410P Falkland Current
    49: {"DELC13": 3.9, "DELC14": -84, "DELC14UNC": 6},  # L-465S Antarctic Convergence
    50: {"DELC13": -5.9, "DELC14": -105, "DELC14UNC": 7},  # L-465M Drake Passage
    51: {"DELC13": -6.6, "DELC14": -113, "DELC14UNC": 5},  # L-465R Antarctic Surface Water
    52: {"DELC13": 1.2, "DELC14": -63, "DELC14UNC": 7},  # L-334U N. Atlantic Central Water
    53: {"DELC13": 2.5, "DELC14": -69, "DELC14UNC": 5},  # L-367EE N. Atlantic Central Water
    54: {"DELC13": -4.3, "DELC14": -69, "DELC14UNC": 6},  # L-334M N. Atlantic Central Water
    55: {"DELC13": -4.6, "DELC14": -88, "DELC14UNC": 9},  # L-334K Transition NACW-SACW
    56: {"DELC13": -2.6, "DELC14": -84, "DELC14UNC": 6},  # L-464P Transition NACW-SACW
    57: {"DELC13": -4.1, "DELC14": -59, "DELC14UNC": 7},  # L-419G S. Atlantic Central Water
    58: {"DELC13": -2.1, "DELC14": -79, "DELC14UNC": 7},  # L-334B S. Atlantic Central Water
    59: {"DELC13": -4.2, "DELC14": -78, "DELC14UNC": 7},  # L-419A Lower SACW
    60: {"DELC13": -3.6, "DELC14": -50, "DELC14UNC": 5},  # L-464Y S. Atlantic Central Water
    61: {"DELC13": -0.1, "DELC14": -54, "DELC14UNC": 6},  # L-464Z S. Atlantic Central Water
    62: {"DELC13": -3.2, "DELC14": -56, "DELC14UNC": 7},  # L-410HH S. Atlantic Central Water
    63: {"DELC13": -4.2, "DELC14": -45, "DELC14UNC": 7},  # L-410BB S. Atlantic Central Water
    64: {"DELC13": -3.7, "DELC14": -35, "DELC14UNC": 13},  # L-287G Lower NACW (est. δ13C)
    65: {"DELC13": 6.8, "DELC14": -102, "DELC14UNC": 10},  # L-367CC N. Atlantic Undefined
    66: {"DELC13": -3.7, "DELC14": -90, "DELC14UNC": 13},  # L-282M (est.)
    67: {"DELC13": np.nan, "DELC14": -90, "DELC14UNC": 8},  # L-334O (est. Δ)
    68: {"DELC13": np.nan, "DELC14": -73, "DELC14UNC": 6},  # L-464H
    69: {"DELC13": np.nan, "DELC14": -85, "DELC14UNC": 7},  # L-326U
    70: {"DELC13": np.nan, "DELC14": -94, "DELC14UNC": 6},  # L-334L
    71: {"DELC13": np.nan, "DELC14": -103, "DELC14UNC": 6},  # L-464M
    72: {"DELC13": np.nan, "DELC14": -104, "DELC14UNC": 5},  # L-334I
    73: {"DELC13": -3.0, "DELC14": -104, "DELC14UNC": 6},  # L-464S Antarctic Intermediate Water
    74: {"DELC13": -1.9, "DELC14": -119, "DELC14UNC": 6},  # L-334C Antarctic Intermediate Water
    75: {"DELC13": -14.4, "DELC14": -84, "DELC14UNC": 7},  # L-419O Antarctic Intermediate Water
    76: {"DELC13": -2.4, "DELC14": -127, "DELC14UNC": 6},  # L-464U Antarctic Intermediate Water
    77: {"DELC13": -3.8, "DELC14": -107, "DELC14UNC": 9},  # L-410II Upper AAIW
    78: {"DELC13": -4.1, "DELC14": -130, "DELC14UNC": 7},  # L-410CC Lower AAIW
    80: {"DELC13": -3.9, "DELC14": -63, "DELC14UNC": 5},  # L-450E Upper NADW
    81: {"DELC13": -3.7, "DELC14": -62, "DELC14UNC": 13},  # L-287F (est. δ13C)
    82: {"DELC13": -4.7, "DELC14": -74, "DELC14UNC": 10},  # L-464E (est. δ13C)
    83: {"DELC13": -3.4, "DELC14": -62, "DELC14UNC": 13},  # L-282K Upper NADW
    84: {"DELC13": -4.4, "DELC14": -46, "DELC14UNC": 6},  # L-529O Upper NADW
    87: {"DELC13": -14.7, "DELC14": -80, "DELC14UNC": 7},  # L-419J Upper NADW
    88: {"DELC13": -7.3, "DELC14": -77, "DELC14UNC": 6},  # L-419I Upper NADW
    89: {"DELC13": -17.6, "DELC14": -76, "DELC14UNC": 6},  # L-419II Upper NADW
    90: {"DELC13": -2.4, "DELC14": -99, "DELC14UNC": 5},  # L-367BB Upper NADW
    91: {"DELC13": -1.4, "DELC14": -104, "DELC14UNC": 6},  # L-367AA Upper NADW
    92: {"DELC13": 0.8, "DELC14": -102, "DELC14UNC": 7},  # L-334J Upper NADW
    93: {"DELC13": -2.5, "DELC14": -90, "DELC14UNC": 6},  # L-419D Upper NADW
    94: {"DELC13": -2.6, "DELC14": -96, "DELC14UNC": 8},  # L-464W Upper NADW
    95: {"DELC13": -8.3, "DELC14": -87, "DELC14UNC": 9},  # L-464X Upper NADW
    96: {"DELC13": -1.3, "DELC14": -106, "DELC14UNC": 7},  # L-465B Upper NADW
    97: {"DELC13": -5.0, "DELC14": -117, "DELC14UNC": 10},  # L-410GG Antarctic Deep Water
    98: {"DELC13": -1.0, "DELC14": -116, "DELC14UNC": 10},  # L-410Z Antarctic Deep Water
    99: {"DELC13": -6.0, "DELC14": -134, "DELC14UNC": 5},  # L-410T Antarctic Deep Water
    100: {"DELC13": -3.7, "DELC14": -84, "DELC14UNC": 10},  # L-287N NADW (est. δ13C)
    101: {"DELC13": -0.8, "DELC14": -107, "DELC14UNC": 6},  # L-334X NADW
    102: {"DELC13": -1.1, "DELC14": -107, "DELC14UNC": 8},  # L-367Z NADW
    103: {"DELC13": -0.8, "DELC14": -102, "DELC14UNC": 7},  # L-334S NADW
    104: {"DELC13": -3.7, "DELC14": -90, "DELC14UNC": 9},  # L-282R (est. δ13C)
    105: {"DELC13": -7.0, "DELC14": -87, "DELC14UNC": 6},  # L-464G NADW
    106: {"DELC13": -3.0, "DELC14": -103, "DELC14UNC": 6},  # L-464I NADW
    107: {"DELC13": -5.6, "DELC14": -105, "DELC14UNC": 7},  # L-464L NADW
    108: {"DELC13": -11.3, "DELC14": -79, "DELC14UNC": 5},  # L-410A NADW
    109: {"DELC13": 1.4, "DELC14": -123, "DELC14UNC": 7},  # L-334N NADW
    110: {"DELC13": -2.7, "DELC14": -91, "DELC14UNC": 6},  # L-334F NADW
    111: {"DELC13": -3.0, "DELC14": -103, "DELC14UNC": 7},  # L-419E NADW
    112: {"DELC13": -10.0, "DELC14": -99, "DELC14UNC": 6},  # L-410J NADW
    113: {"DELC13": -5.5, "DELC14": -98, "DELC14UNC": 7},  # L-410FF NADW
    114: {"DELC13": -4.0, "DELC14": -96, "DELC14UNC": 6},  # L-465H NADW
    115: {"DELC13": -3.7, "DELC14": -84, "DELC14UNC": 9},  # L-287A (est. δ13C)
    116: {"DELC13": -3.7, "DELC14": -98, "DELC14UNC": 9},  # L-287C (est. δ13C)
    117: {"DELC13": -3.7, "DELC14": -81, "DELC14UNC": 13},  # L-287H (est. δ13C)
    118: {"DELC13": -3.7, "DELC14": -112, "DELC14UNC": 13},  # L-287L (est. δ13C)
    119: {"DELC13": -3.7, "DELC14": -93, "DELC14UNC": 9},  # L-287M (est. δ13C)
    120: {"DELC13": -3.7, "DELC14": -98, "DELC14UNC": 9},  # L-287K (est. δ13C)
    121: {"DELC13": -3.7, "DELC14": -115, "DELC14UNC": 13},  # L-287I (est. δ13C)
    122: {"DELC13": -3.7, "DELC14": -100, "DELC14UNC": 13},  # L-282Y (est. δ13C)
    123: {"DELC13": -3.7, "DELC14": -96, "DELC14UNC": 9},  # L-282Z (est. δ13C)
    124: {"DELC13": -3.7, "DELC14": -92, "DELC14UNC": 10},  # L-282X (est. δ13C)
    125: {"DELC13": -3.7, "DELC14": -74, "DELC14UNC": 13},  # L-282W (est. δ13C)
    127: {"DELC13": -3.7, "DELC14": -93, "DELC14UNC": 20},  # L-282L (est. δ13C)
    128: {"DELC13": -9.0, "DELC14": -117, "DELC14UNC": 6},  # L-334T NADW
    129: {"DELC13": -0.2, "DELC14": -128, "DELC14UNC": 5},  # L-367DD NADW
    130: {"DELC13": -3.7, "DELC14": -98, "DELC14UNC": 8},  # L-282P (est. δ13C)
    131: {"DELC13": -3.7, "DELC14": -95, "DELC14UNC": 13},  # L-282N (est. δ13C)
    132: {"DELC13": -8.3, "DELC14": -118, "DELC14UNC": 6},  # L-334P NADW
    133: {"DELC13": 0.6, "DELC14": -113, "DELC14UNC": 7},  # L-410B NADW
    134: {"DELC13": -5.7, "DELC14": -118, "DELC14UNC": 9},  # L-464N NADW
    135: {"DELC13": -1.1, "DELC14": -142, "DELC14UNC": 7},  # L-334D Antarctic Bottom Water
    136: {"DELC13": -4.2, "DELC14": -142, "DELC14UNC": 6},  # L-410H Antarctic Bottom Water
    137: {"DELC13": -5.0, "DELC14": -124, "DELC14UNC": 5},  # L-410N Antarctic Bottom Water
}
