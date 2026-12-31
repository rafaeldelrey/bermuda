"""
Whether auto-learned fingerprint data takes part in matching.

Every fingerprint value (ScannerPairCorrelation, ScannerAbsoluteRssi) keeps two
filters: one fed by button training and one by auto-learning. With the
auto-learning option off, the auto filter is left out of the estimate, the
variance and the sample count, so only button-trained data can match a room.
The stored auto data is kept; turning the option back on uses it again.

Bermuda allows a single config entry, so one process-wide switch is enough.
The area selection handler sets it from the options at the start of every
update cycle.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class _AutoDataState:
    """Holder for the switch (a mutable object, so no module-level ``global``)."""

    enabled: bool = True


_STATE = _AutoDataState()


def auto_data_enabled() -> bool:
    """Return True when auto-learned data is used for matching."""
    return _STATE.enabled


def set_auto_data_enabled(enabled: bool) -> None:  # noqa: FBT001
    """Use (True) or ignore (False) auto-learned data when matching."""
    _STATE.enabled = enabled
