"""The auto-learning option: off means no automatic learning and no auto-learned data in matching."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from custom_components.bermuda.const import CONF_AUTO_LEARNING
from custom_components.bermuda.correlation import AreaProfile, RoomProfile
from custom_components.bermuda.correlation.auto_data import auto_data_enabled, set_auto_data_enabled
from custom_components.bermuda.correlation.scanner_absolute import ScannerAbsoluteRssi
from custom_components.bermuda.correlation.scanner_pair import ScannerPairCorrelation

from .test_area_selection_auto_learning import FakeAdvert, FakeDevice, make_handler_with_mock
from .test_coordinator_methods import _make_coordinator

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from custom_components.bermuda.area_selection import AreaSelectionHandler

SCANNER_A = "11:22:33:44:55:01"
SCANNER_B = "11:22:33:44:55:02"
AUTO_SAMPLES = 40  # above the maturity threshold of both profile types


@pytest.fixture(autouse=True)
def _restore_switch() -> Iterator[None]:
    """The switch is process-wide: put it back after every test."""
    yield
    set_auto_data_enabled(True)


def _learn(handler: AreaSelectionHandler, area_id: str = "kitchen") -> FakeDevice:
    """Offer one auto-learning update that passes every quality filter."""
    device = FakeDevice(area_id=area_id, area_changed_at=1.0)
    device.adverts[SCANNER_A] = FakeAdvert(scanner_address=SCANNER_A, rssi=-50.0, stamp=1000.0, hist_velocity=[0.1])
    device.adverts[SCANNER_B] = FakeAdvert(scanner_address=SCANNER_B, rssi=-60.0, stamp=1000.0, hist_velocity=[0.1])
    with patch.object(handler, "_get_device_rssi_variance", return_value=5.0):
        handler._update_device_correlations(
            device=device,  # type: ignore[arg-type]
            area_id=area_id,
            primary_rssi=-50.0,
            primary_scanner_addr=SCANNER_A,
            other_readings={SCANNER_B: -60.0},
            nowstamp=1000.0,
        )
    return device


def _auto_only_absolute() -> ScannerAbsoluteRssi:
    profile = ScannerAbsoluteRssi(scanner_address=SCANNER_A)
    for _ in range(AUTO_SAMPLES):
        profile.update(-70.0)
    return profile


def _auto_only_pair() -> ScannerPairCorrelation:
    pair = ScannerPairCorrelation(scanner_address=SCANNER_B)
    for _ in range(AUTO_SAMPLES):
        pair.update(12.0)
    return pair


# --- writes ---------------------------------------------------------------


def test_learning_happens_by_default() -> None:
    """Without the option set, auto-learning works as before."""
    handler = make_handler_with_mock()

    device = _learn(handler)

    assert "kitchen" in handler.correlations[device.address]
    assert "kitchen" in handler.room_profiles
    assert handler._auto_learning_stats.updates_performed == 1


def test_learning_off_writes_nothing() -> None:
    """Option off: no device profile, no room profile, no statistics entry."""
    handler = make_handler_with_mock()
    handler.coordinator.options[CONF_AUTO_LEARNING] = False

    device = _learn(handler)

    assert device.address not in handler.correlations
    assert handler.room_profiles == {}
    assert handler._auto_learning_stats.updates_performed == 0
    assert handler._auto_learning_stats.total_skipped == 0


def test_learning_off_leaves_existing_profiles_untouched() -> None:
    """A room that already has data gets no auto samples while the option is off."""
    handler = make_handler_with_mock()
    handler.coordinator.options[CONF_AUTO_LEARNING] = False
    room = RoomProfile(area_id="kitchen")
    room.update_button({SCANNER_A: -50.0, SCANNER_B: -60.0})
    handler.room_profiles["kitchen"] = room

    _learn(handler)

    assert room.button_sample_count == 1
    assert all(pair.auto_sample_count == 0 for pair in room._scanner_pairs.values())


def test_each_cycle_sets_the_switch_from_the_options() -> None:
    """The area refresh applies the option before any device is matched."""
    handler = make_handler_with_mock()
    handler.coordinator.options[CONF_AUTO_LEARNING] = False

    handler.refresh_areas_by_min_distance()
    assert auto_data_enabled() is False

    handler.coordinator.options[CONF_AUTO_LEARNING] = True
    handler.refresh_areas_by_min_distance()
    assert auto_data_enabled() is True


# --- matching ---------------------------------------------------------------


@pytest.mark.parametrize("make", [_auto_only_absolute, _auto_only_pair])
def test_auto_only_value_is_ignored_when_off(make) -> None:  # noqa: ANN001
    """Auto data alone makes a value mature while on; with the option off it counts for nothing."""
    value = make()
    assert value.is_mature
    assert value.sample_count == AUTO_SAMPLES

    set_auto_data_enabled(False)

    assert not value.is_mature
    assert value.sample_count == 0
    assert value.auto_sample_count == AUTO_SAMPLES  # kept, only not used


def test_auto_only_estimates_fall_back_when_off() -> None:
    """With no button data the estimate is empty and the variance is the untrained one."""
    absolute, pair = _auto_only_absolute(), _auto_only_pair()
    untrained = ScannerAbsoluteRssi(scanner_address=SCANNER_A)
    set_auto_data_enabled(False)

    assert absolute.expected_rssi == 0.0
    assert pair.expected_delta == 0.0
    assert absolute.variance == untrained.variance


def test_button_value_uses_only_button_data_when_off() -> None:
    """Auto samples pull a trained value while on; off, the value is the button training alone."""
    absolute = ScannerAbsoluteRssi(scanner_address=SCANNER_A)
    pair = ScannerPairCorrelation(scanner_address=SCANNER_B)
    for _ in range(10):
        absolute.update_button(-60.0)
        pair.update_button(5.0)
    button_rssi, button_delta = absolute.expected_rssi, pair.expected_delta
    button_var_abs, button_var_pair = absolute.variance, pair.variance
    for _ in range(AUTO_SAMPLES):
        absolute.update(-80.0)
        pair.update(20.0)
    assert absolute.expected_rssi < button_rssi
    assert pair.expected_delta > button_delta

    set_auto_data_enabled(False)

    assert absolute.expected_rssi == pytest.approx(button_rssi)
    assert pair.expected_delta == pytest.approx(button_delta)
    assert absolute.variance == pytest.approx(button_var_abs)
    assert pair.variance == pytest.approx(button_var_pair)


def test_auto_only_profiles_drop_out_of_matching_when_off() -> None:
    """A device area and a room learned only automatically have no mature data with the option off."""
    area = AreaProfile(area_id="kitchen")
    room = RoomProfile(area_id="kitchen")
    for _ in range(AUTO_SAMPLES):
        area.update(primary_rssi=-50.0, other_readings={SCANNER_B: -60.0}, primary_scanner_addr=SCANNER_A)
        room.update({SCANNER_A: -50.0, SCANNER_B: -60.0})
    assert area.mature_absolute_count > 0
    assert room.mature_pair_count > 0

    set_auto_data_enabled(False)

    assert area.mature_absolute_count == 0
    assert room.mature_pair_count == 0


# --- options ----------------------------------------------------------------


def test_option_reaches_the_running_coordinator(hass: HomeAssistant) -> None:
    """An options change carries the auto-learning setting into the coordinator."""
    coordinator = _make_coordinator(hass)
    coordinator.config_entry = SimpleNamespace(options={CONF_AUTO_LEARNING: False})

    coordinator.reload_options()

    assert coordinator.options[CONF_AUTO_LEARNING] is False
