"""Coordinate helpers for transcribing DMS positions from literature tables."""


def dms_to_decimal(deg, minutes=0):
    """Degrees + decimal minutes → decimal degrees (unsigned)."""
    return deg + minutes / 60.0


def lat_n(deg, minutes=0):
    """Northern latitude (decimal degrees, positive)."""
    return dms_to_decimal(deg, minutes)


def lat_s(deg, minutes=0):
    """Southern latitude (decimal degrees, negative)."""
    return -dms_to_decimal(deg, minutes)


def lon(deg, minutes=0, east=True):
    """Longitude in decimal degrees (E positive, W negative)."""
    val = dms_to_decimal(deg, minutes)
    return val if east else -val


def lon_e(deg, minutes=0):
    """Eastern longitude (decimal degrees, positive)."""
    return dms_to_decimal(deg, minutes)
