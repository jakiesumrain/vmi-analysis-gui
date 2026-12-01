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


def transform_options(method, *, daun_nonnegative=False):
    options = {"basis_dir": None} if method in BASIS_METHODS else {}
    if daun_nonnegative:
        if method != "daun":
            raise ValueError("Nonnegative regularization is available only for Daun.")
        options.update(reg="nonneg", verbose=False)
    return options
