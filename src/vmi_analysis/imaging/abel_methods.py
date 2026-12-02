"""Abel inversion methods and basis-set policy shared by the electron workflows."""

ABEL_METHODS = {
    "hansenlaw": "Hansen–Law",
    "three_point": "Three-point",
    "two_point": "Two-point",
    "onion_peeling": "Onion peeling",
    "direct": "Direct",
    "basex": "BASEX",
    "daun": "Daun",
}
BASIS_METHODS = {"three_point", "two_point", "onion_peeling", "basex", "daun"}


QUADRANT_ORDER = ("ur", "ul", "ll", "lr")
QUADRANT_LABELS = {"ur": "Upper right", "ul": "Upper left",
                   "ll": "Lower left", "lr": "Lower right"}
SYMMETRY_AXES = {"none": None, "vertical": 0, "horizontal": 1, "both": (0, 1)}


def parse_quadrants(value):
    """Convert a comma-separated quadrant list to PyAbel's Q0..Q3 booleans."""
    names = [name.strip().lower() for name in str(value or "").split(",") if name.strip()]
    unknown = [name for name in names if name not in QUADRANT_LABELS]
    if unknown:
        raise ValueError(f"Unknown quadrant(s): {', '.join(unknown)}. "
                         f"Choose from {', '.join(QUADRANT_ORDER)}.")
    selected = tuple(name in names for name in QUADRANT_ORDER)
    if not any(selected):
        raise ValueError("Select at least one detector quadrant.")
    return selected


def quadrant_transform_options(quadrants, symmetry_axis):
    """Validate coverage and translate the selected detector quadrants for PyAbel."""
    if symmetry_axis not in SYMMETRY_AXES:
        raise ValueError("Choose a supported symmetry axis.")
    q0, q1, q2, q3 = selected = parse_quadrants(quadrants)
    if symmetry_axis == "none" and not all(selected):
        raise ValueError("Select a symmetry axis when using only some quadrants.")
    if symmetry_axis == "vertical" and not ((q0 or q1) and (q2 or q3)):
        raise ValueError("Vertical symmetry needs at least one upper and one lower quadrant.")
    if symmetry_axis == "horizontal" and not ((q1 or q2) and (q0 or q3)):
        raise ValueError("Horizontal symmetry needs at least one left and one right quadrant.")
    return {"use_quadrants": selected, "symmetry_axis": SYMMETRY_AXES[symmetry_axis]}


def transform_options(method, *, daun_nonnegative=False):
    options = {"basis_dir": None} if method in BASIS_METHODS else {}
    if daun_nonnegative:
        if method != "daun":
            raise ValueError("Nonnegative regularization is available only for Daun.")
        options.update(reg="nonneg", verbose=False)
    return options
