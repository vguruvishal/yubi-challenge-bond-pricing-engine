class PricingError(ValueError):
    """Invalid input or an unattainable pricing request."""


class MaturedError(PricingError):
    """Settlement is on/after the final payment date."""


class SolverError(PricingError):
    """Root finding failed (price unattainable or no convergence)."""
