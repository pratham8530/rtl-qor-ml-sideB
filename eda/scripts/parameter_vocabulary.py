"""Single source of truth for supported RTL elaboration parameters.

This module deliberately has no third-party dependencies and remains compatible
with the Python 3.6 Cadence host.  ``FEATURE_PARAMETERS`` receive dataset
columns.  ``DERIVED_PARAMETERS`` are passed to elaboration but intentionally do
not create model features because they are determined by another input.
"""

from __future__ import print_function


FEATURE_PARAMETERS = (
    "WIDTH",
    "DATA_WIDTH",
    "DEPTH",
    "ADDR_WIDTH",
    "CLK_DIV_WIDTH",
    "LENGTH_WIDTH",
    "NUM_LINES",
    "NUM_REGS",
    "NUM_REQUESTS",
    "NUM_SOURCES",
    "NUM_PORTS",
    "NUM_TAPS",
    "PRIORITY_WIDTH",
    "REFRESH_WIDTH",
    "CRC_WIDTH",
    "GROUP_SIZE",
)

# These are real elaboration inputs and must be sent to Genus/Yosys, but are
# not model columns because they are deterministic functions of other inputs.
DERIVED_PARAMETERS = (
    "INDEX_WIDTH",
    "POLY",
    "CODE_WIDTH",
    "PRODUCT_WIDTH",
)

PARAMETER_VOCABULARY = frozenset(FEATURE_PARAMETERS + DERIVED_PARAMETERS)


def unknown_parameter_names(names):
    """Return sorted names not in the supported vocabulary."""
    return sorted(set(str(name) for name in names) - PARAMETER_VOCABULARY)


def validate_parameter_names(names, context):
    """Fail before generation/extraction when a parameter would be ignored."""
    unknown = unknown_parameter_names(names)
    if unknown:
        raise ValueError(
            "Unknown RTL parameter(s) in {}: {}. Supported names: {}".format(
                context,
                ", ".join(unknown),
                ", ".join(sorted(PARAMETER_VOCABULARY)),
            )
        )
