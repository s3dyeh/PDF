"""Stable directed relationships used by graph and table consumers."""

COMPONENT = "has_component"
NUMERATOR = "has_numerator"
DENOMINATOR = "has_denominator"
RATIO_OPERANDS = (NUMERATOR, DENOMINATOR)
CALCULATION_EDGES = frozenset((COMPONENT, *RATIO_OPERANDS))
