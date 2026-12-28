"""Tests for pattern devices: rules that follow a device whose Bluetooth identity keeps changing."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from homeassistant.data_entry_flow import FlowResultType

from custom_components.bermuda.const import (
    CONF_PATTERN_DEVICES,
    METADEVICE_PATTERN_DEVICE,
    METADEVICE_TYPE_PATTERN_SOURCE,
)
from custom_components.bermuda.metadevice_manager import MetadeviceManager
from custom_components.bermuda.pattern_rules import (
    PatternRule,
    PatternRuleError,
    full_uuid,
    parse_rules,
    validate_rules,
)

from .test_coordinator_methods import _make_coordinator

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant
    from pytest_homeassistant_custom_component.common import MockConfigEntry

FEED = "0000feed-0000-1000-8000-00805f9b34fb"
NAME_RULE = {"name": "Glucose sensor", "local_name_regex": "^DXCM[0-9A-Za-z]{2}$"}
TAG_RULE = {"name": "Tag", "service_uuid": "feed", "service_data_prefix": "0200"}


def _advert(local_name: str | None = None, service_data: dict[str, bytes] | None = None) -> SimpleNamespace:
    """Build the part of an AdvertisementData that pattern matching reads."""
    return SimpleNamespace(local_name=local_name, service_data=service_data or {})


class TestPatternRule:
    """Parsing and matching of a single rule."""

    def test_name_rule_matches_every_incarnation_and_nothing_else(self) -> None:
        """A name pattern follows each new sensor name and ignores look-alikes."""
        rule = PatternRule.from_option(NAME_RULE)

        assert rule.rule_id == "glucose_sensor"
        assert rule.metadevice_address == "pattern_glucose_sensor"
        assert rule.matches("DXCMq1", {})
        assert rule.matches("DXCMr2", {})
        assert not rule.matches("DexcomFU", {})
        assert not rule.matches("DXCMabc", {})
        assert not rule.matches(None, {})

    def test_service_rule_needs_the_uuid_and_the_prefix(self) -> None:
        """A service rule matches only its UUID's data starting with the prefix."""
        rule = PatternRule.from_option(TAG_RULE)

        assert rule.service_uuid == FEED
        assert rule.matches(None, {FEED: bytes.fromhex("0200112233445566aabb")})
        assert not rule.matches(None, {FEED: bytes.fromhex("0100112233445566aabb")})
        assert not rule.matches(None, {"0000feaa-0000-1000-8000-00805f9b34fb": bytes.fromhex("0200")})
        assert not rule.matches(None, {})

    def test_service_rule_without_prefix_matches_any_data(self) -> None:
        """Without a prefix, any data under the UUID matches."""
        rule = PatternRule.from_option({"name": "Any", "service_uuid": FEED.upper()})

        assert rule.matches(None, {FEED: b"\x01"})

    def test_all_given_conditions_must_match(self) -> None:
        """Name and service conditions combine with AND."""
        rule = PatternRule.from_option({"name": "Both", "local_name_regex": "^AB", "service_uuid": "feed"})

        assert rule.matches("ABC", {FEED: b"\x00"})
        assert not rule.matches("ABC", {})
        assert not rule.matches("XYZ", {FEED: b"\x00"})

    def test_explicit_id_wins_over_name(self) -> None:
        """An explicit id keeps the metadevice address stable when the name changes."""
        rule = PatternRule.from_option({"id": "Sensor 1", "name": "Renamed", "local_name_regex": "x"})

        assert rule.rule_id == "sensor_1"
        assert rule.name == "Renamed"

    @pytest.mark.parametrize(
        ("raw", "message"),
        [
            ({"local_name_regex": "x"}, "needs a name or an id"),
            ({"name": "No condition"}, "give local_name_regex or service_uuid"),
            ({"name": "Prefix only", "local_name_regex": "x", "service_data_prefix": "02"}, "needs service_uuid"),
            ({"name": "Bad regex", "local_name_regex": "("}, "local_name_regex"),
            ({"name": "Bad hex", "service_uuid": "feed", "service_data_prefix": "zz"}, "not hex"),
            ({"name": "Bad uuid", "service_uuid": "fe"}, "neither a 16-bit nor a 128-bit"),
        ],
    )
    def test_malformed_rules_raise(self, raw: dict[str, str], message: str) -> None:
        """Every malformed rule raises with a message naming the problem."""
        with pytest.raises(PatternRuleError, match=message):
            PatternRule.from_option(raw)

    def test_full_uuid_keeps_128_bit_uuids(self) -> None:
        """A 128-bit UUID passes through in lower case."""
        assert full_uuid(FEED.upper()) == FEED


class TestParseAndValidate:
    """Lists of rules, lenient at runtime and strict in the options flow."""

    def test_parse_skips_bad_and_duplicate_rules(self, caplog: pytest.LogCaptureFixture) -> None:
        """At runtime one bad rule does not stop the others."""
        with caplog.at_level(logging.ERROR):
            rules = parse_rules([NAME_RULE, {"name": "Broken"}, dict(NAME_RULE), TAG_RULE])

        assert [rule.rule_id for rule in rules] == ["glucose_sensor", "tag"]
        assert "malformed pattern device rule" in caplog.text
        assert "duplicate pattern device rule id glucose_sensor" in caplog.text

    def test_parse_of_nothing_is_empty(self) -> None:
        """No configured rules means no rules."""
        assert parse_rules(None) == []

    def test_validate_raises_on_duplicates(self) -> None:
        """The options flow rejects two rules with the same id."""
        with pytest.raises(PatternRuleError, match="duplicate rule ids: glucose_sensor"):
            validate_rules([NAME_RULE, NAME_RULE])

    def test_validate_returns_parsed_rules(self) -> None:
        """Valid rules come back parsed."""
        assert [rule.rule_id for rule in validate_rules([NAME_RULE, TAG_RULE])] == ["glucose_sensor", "tag"]


class TestPatternMetadevice:
    """Matching devices feed one stable metadevice."""

    @staticmethod
    def _coordinator(hass: HomeAssistant, rules: list[dict[str, str]]):
        coordinator = _make_coordinator(hass)
        coordinator.options[CONF_PATTERN_DEVICES] = rules
        coordinator.metadevice_manager = MetadeviceManager(coordinator)
        return coordinator

    def test_rotating_addresses_feed_one_metadevice(self, hass: HomeAssistant) -> None:
        """Each new address that matches becomes a source of the same tracked metadevice."""
        coordinator = self._coordinator(hass, [TAG_RULE])
        first = coordinator._get_or_create_device("aa:bb:cc:00:00:01")
        second = coordinator._get_or_create_device("aa:bb:cc:00:00:02")

        first.process_pattern_rules(_advert(service_data={FEED: bytes.fromhex("0200aa")}))
        second.process_pattern_rules(_advert(service_data={FEED: bytes.fromhex("0200bb")}))

        metadevice = coordinator.metadevices["pattern_tag"]
        assert METADEVICE_PATTERN_DEVICE in metadevice.metadevice_type
        assert metadevice.create_sensor
        assert metadevice.name == "Tag"
        assert metadevice.metadevice_sources == ["aa:bb:cc:00:00:02", "aa:bb:cc:00:00:01"]
        assert coordinator.devices["pattern_tag"] is metadevice
        assert METADEVICE_TYPE_PATTERN_SOURCE in first.metadevice_type

    def test_metadevice_takes_the_freshest_source(self, hass: HomeAssistant) -> None:
        """The update loop copies each source's last_seen into the metadevice."""
        coordinator = self._coordinator(hass, [NAME_RULE])
        old = coordinator._get_or_create_device("aa:bb:cc:00:00:03")
        new = coordinator._get_or_create_device("aa:bb:cc:00:00:04")
        old.process_pattern_rules(_advert(local_name="DXCMq1"))
        new.process_pattern_rules(_advert(local_name="DXCMs3"))
        old.last_seen = 100.0
        new.last_seen = 250.0

        coordinator.metadevice_manager.update_metadevices()

        assert coordinator.metadevices["pattern_glucose_sensor"].last_seen == 250.0

    def test_non_matching_devices_are_left_alone(self, hass: HomeAssistant) -> None:
        """A device that matches no rule gets no pattern metadevice."""
        coordinator = self._coordinator(hass, [NAME_RULE])
        device = coordinator._get_or_create_device("aa:bb:cc:dd:ee:ff")

        device.process_pattern_rules(_advert(local_name="Dexcom34"))

        assert coordinator.metadevices == {}
        assert METADEVICE_TYPE_PATTERN_SOURCE not in device.metadevice_type

    def test_nothing_happens_without_rules(self, hass: HomeAssistant) -> None:
        """Without configured rules the manager is never consulted."""
        coordinator = _make_coordinator(hass)
        device = coordinator._get_or_create_device("aa:bb:cc:dd:ee:ff")

        device.process_pattern_rules(_advert(local_name="DXCMq1"))

        assert coordinator.metadevices == {}

    def test_scanners_and_known_sources_are_skipped(self, hass: HomeAssistant) -> None:
        """Scanners never become sources, and a source is registered only once."""
        coordinator = self._coordinator(hass, [NAME_RULE])
        scanner = coordinator._get_or_create_device("11:22:33:44:55:66")
        scanner._is_scanner = True
        scanner.process_pattern_rules(_advert(local_name="DXCMq1"))
        assert coordinator.metadevices == {}

        device = coordinator._get_or_create_device("aa:bb:cc:dd:ee:ff")
        device.process_pattern_rules(_advert(local_name="DXCMq1"))
        device.process_pattern_rules(_advert(local_name="DXCMq1"))
        assert coordinator.metadevices["pattern_glucose_sensor"].metadevice_sources == ["aa:bb:cc:dd:ee:ff"]

    def test_rules_are_reparsed_when_options_change(self, hass: HomeAssistant) -> None:
        """Changing the configured list changes the rules in effect."""
        coordinator = self._coordinator(hass, [NAME_RULE])
        assert [rule.rule_id for rule in coordinator.metadevice_manager.pattern_rules] == ["glucose_sensor"]

        coordinator.options[CONF_PATTERN_DEVICES] = [TAG_RULE]

        assert [rule.rule_id for rule in coordinator.metadevice_manager.pattern_rules] == ["tag"]


async def _open_pattern_step(hass: HomeAssistant, entry: MockConfigEntry) -> dict:
    result = await hass.config_entries.options.async_init(entry.entry_id)
    return await hass.config_entries.options.async_configure(
        result["flow_id"], user_input={"next_step_id": "patterndevices"}
    )


async def test_options_flow_saves_valid_rules(hass: HomeAssistant, setup_bermuda_entry: MockConfigEntry) -> None:
    """Valid rules are stored in the options."""
    result = await _open_pattern_step(hass, setup_bermuda_entry)
    assert result.get("step_id") == "patterndevices"

    result = await hass.config_entries.options.async_configure(
        result["flow_id"], user_input={CONF_PATTERN_DEVICES: [NAME_RULE, TAG_RULE]}
    )

    assert result.get("type") == FlowResultType.CREATE_ENTRY
    assert setup_bermuda_entry.options[CONF_PATTERN_DEVICES] == [NAME_RULE, TAG_RULE]


async def test_options_flow_accepts_a_single_mapping(hass: HomeAssistant, setup_bermuda_entry: MockConfigEntry) -> None:
    """One rule given as a mapping is stored as a one-item list."""
    result = await _open_pattern_step(hass, setup_bermuda_entry)

    result = await hass.config_entries.options.async_configure(
        result["flow_id"], user_input={CONF_PATTERN_DEVICES: TAG_RULE}
    )

    assert result.get("type") == FlowResultType.CREATE_ENTRY
    assert setup_bermuda_entry.options[CONF_PATTERN_DEVICES] == [TAG_RULE]


@pytest.mark.parametrize("rules", [[{"name": "No condition"}], ["not a mapping"], [NAME_RULE, NAME_RULE]])
async def test_options_flow_rejects_invalid_rules(
    hass: HomeAssistant, setup_bermuda_entry: MockConfigEntry, rules: list
) -> None:
    """Invalid rules re-show the form with the reason and change nothing."""
    result = await _open_pattern_step(hass, setup_bermuda_entry)

    result = await hass.config_entries.options.async_configure(
        result["flow_id"], user_input={CONF_PATTERN_DEVICES: rules}
    )

    assert result.get("type") == FlowResultType.FORM
    assert result.get("errors") == {CONF_PATTERN_DEVICES: "invalid_pattern_rules"}
    assert result["description_placeholders"]["error"]
    assert CONF_PATTERN_DEVICES not in setup_bermuda_entry.options


def test_runtime_options_include_pattern_devices(hass: HomeAssistant) -> None:
    """An options change carries the pattern rules into the running coordinator."""
    coordinator = _make_coordinator(hass)
    coordinator.config_entry = SimpleNamespace(options={CONF_PATTERN_DEVICES: [TAG_RULE]})
    device = coordinator._get_or_create_device("aa:bb:cc:dd:ee:ff")

    coordinator.reload_options()

    assert coordinator.options[CONF_PATTERN_DEVICES] == [TAG_RULE]
    assert device.options[CONF_PATTERN_DEVICES] == [TAG_RULE]
