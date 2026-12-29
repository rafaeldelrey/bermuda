"""Button training of a room with its own scanner waits for that scanner to hear the device."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

from .test_coordinator_methods import _make_coordinator

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

NOW = 1000.0
DEVICE = "aa:bb:cc:dd:ee:ff"
ROOM_SCANNER = "11:22:33:44:55:01"
OTHER_SCANNER = "11:22:33:44:55:02"


def _reading(scanner: str, rssi: float) -> MagicMock:
    """A fresh advert from one scanner (only the fields training reads are real)."""
    return MagicMock(rssi=rssi, scanner_address=scanner, stamp=NOW - 1.0)


def _coordinator_with(hass: HomeAssistant, scanners: dict[str, str], readings: dict[str, float]):
    """Build a coordinator whose device has fresh readings from the given scanners."""
    coordinator = _make_coordinator(hass)
    coordinator._scanners = [SimpleNamespace(address=addr.upper(), area_id=area) for addr, area in scanners.items()]
    device = coordinator._get_or_create_device(DEVICE)
    device.adverts = {(DEVICE, scanner): _reading(scanner, rssi) for scanner, rssi in readings.items()}
    return coordinator


async def _train(coordinator, area_id: str):
    with patch("custom_components.bermuda.coordinator.monotonic_time_coarse", return_value=NOW):
        return await coordinator.async_train_fingerprint(DEVICE, area_id)


async def test_sample_waits_while_the_rooms_scanner_is_silent(hass: HomeAssistant) -> None:
    """Readings from other rooms only: no sample, the capture keeps waiting."""
    coordinator = _coordinator_with(hass, {ROOM_SCANNER: "backyard", OTHER_SCANNER: "kitchen"}, {OTHER_SCANNER: -85.0})

    success, stamps = await _train(coordinator, "backyard")

    assert success is False
    assert stamps == {OTHER_SCANNER: NOW - 1.0}
    assert DEVICE not in coordinator.correlations


async def test_sample_is_taken_when_the_rooms_scanner_hears_the_device(hass: HomeAssistant) -> None:
    """A fresh reading from the room's own scanner lets the sample through."""
    coordinator = _coordinator_with(
        hass, {ROOM_SCANNER: "backyard", OTHER_SCANNER: "kitchen"}, {ROOM_SCANNER: -70.0, OTHER_SCANNER: -85.0}
    )

    success, _stamps = await _train(coordinator, "backyard")

    assert success is True
    assert "backyard" in coordinator.correlations[DEVICE]


async def test_room_without_a_scanner_trains_as_before(hass: HomeAssistant) -> None:
    """A scannerless room takes samples from whatever scanners hear the device."""
    coordinator = _coordinator_with(hass, {OTHER_SCANNER: "kitchen"}, {OTHER_SCANNER: -85.0})

    success, _stamps = await _train(coordinator, "dining_room")

    assert success is True
    assert "dining_room" in coordinator.correlations[DEVICE]
