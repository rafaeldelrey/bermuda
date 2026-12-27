"""
Pattern rules: track a device whose Bluetooth identity keeps changing.

Some devices change their address (and sometimes their name or payload) so often
that neither the MAC nor an IRK or iBeacon id can follow them: a continuous glucose
sensor replaced every ten days advertises under a new address and name each time,
and an activated Tile tag rotates its address about every 15 minutes. A pattern
rule describes what every incarnation has in common (a name pattern, or a service
UUID with a payload prefix). Every advertising device that matches becomes a source
of one stable metadevice, so entities and training survive the change.

Two physical devices matching the same rule feed that one metadevice together.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from homeassistant.util import slugify

from .const import PATTERN_DEVICE_ADDRESS_PREFIX

if TYPE_CHECKING:
    from collections.abc import Iterable

_LOGGER = logging.getLogger(__name__)

RULE_ID = "id"
RULE_NAME = "name"
RULE_LOCAL_NAME_REGEX = "local_name_regex"
RULE_SERVICE_UUID = "service_uuid"
RULE_SERVICE_DATA_PREFIX = "service_data_prefix"

_UUID16 = re.compile(r"[0-9a-f]{4}")
_UUID128 = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


class PatternRuleError(ValueError):
    """A pattern rule is malformed."""


def full_uuid(uuid: str) -> str:
    """Expand a 16-bit UUID ("feed") to the 128-bit Bluetooth base form, in lower case."""
    text = uuid.strip().lower()
    if _UUID16.fullmatch(text):
        return f"0000{text}-0000-1000-8000-00805f9b34fb"
    if _UUID128.fullmatch(text):
        return text
    msg = f"service_uuid {uuid!r} is neither a 16-bit nor a 128-bit UUID"
    raise PatternRuleError(msg)


@dataclass(frozen=True)
class PatternRule:
    """One rule: every condition it gives must match an advertisement."""

    rule_id: str
    name: str
    local_name_regex: re.Pattern[str] | None = None
    service_uuid: str | None = None
    service_data_prefix: bytes | None = None

    @property
    def metadevice_address(self) -> str:
        """Return the stable address of the metadevice this rule feeds."""
        return f"{PATTERN_DEVICE_ADDRESS_PREFIX}{self.rule_id}"

    @classmethod
    def from_option(cls, raw: Mapping[str, Any]) -> PatternRule:
        """Build a rule from its options dict, raising PatternRuleError when malformed."""
        name = str(raw.get(RULE_NAME) or "").strip()
        rule_id = slugify(str(raw.get(RULE_ID) or name))
        if not rule_id or rule_id == "unknown":
            msg = "a rule needs a name or an id"
            raise PatternRuleError(msg)
        regex_text = raw.get(RULE_LOCAL_NAME_REGEX)
        uuid_text = raw.get(RULE_SERVICE_UUID)
        prefix_text = raw.get(RULE_SERVICE_DATA_PREFIX)
        if not regex_text and not uuid_text:
            msg = f"rule {rule_id}: give local_name_regex or service_uuid"
            raise PatternRuleError(msg)
        if prefix_text and not uuid_text:
            msg = f"rule {rule_id}: service_data_prefix needs service_uuid"
            raise PatternRuleError(msg)
        try:
            regex = re.compile(str(regex_text)) if regex_text else None
        except re.error as err:
            msg = f"rule {rule_id}: local_name_regex: {err}"
            raise PatternRuleError(msg) from err
        try:
            prefix = bytes.fromhex(str(prefix_text)) if prefix_text else None
        except ValueError as err:
            msg = f"rule {rule_id}: service_data_prefix is not hex"
            raise PatternRuleError(msg) from err
        return cls(
            rule_id=rule_id,
            name=name or rule_id,
            local_name_regex=regex,
            service_uuid=full_uuid(str(uuid_text)) if uuid_text else None,
            service_data_prefix=prefix,
        )

    def matches(self, local_name: str | None, service_data: Mapping[str, bytes]) -> bool:
        """Return True when the advertisement satisfies every condition of this rule."""
        if self.local_name_regex is not None and (
            local_name is None or self.local_name_regex.search(local_name) is None
        ):
            return False
        if self.service_uuid is not None:
            data = service_data.get(self.service_uuid)
            if data is None:
                return False
            if self.service_data_prefix is not None and not bytes(data).startswith(self.service_data_prefix):
                return False
        return True


def parse_rules(raw_rules: Iterable[Mapping[str, Any]] | None) -> list[PatternRule]:
    """
    Parse the configured rules, skipping malformed ones.

    The options flow validates rules before saving them, so a malformed rule here
    comes from a hand-edited or older config entry.
    """
    rules: list[PatternRule] = []
    seen: set[str] = set()
    for raw in raw_rules or []:
        try:
            rule = PatternRule.from_option(raw)
        except PatternRuleError:
            # Intentional degraded mode: one bad rule must not stop Bermuda from
            # tracking everything else; the error names the rule so it can be fixed.
            _LOGGER.exception("Ignoring a malformed pattern device rule")
            continue
        if rule.rule_id in seen:
            _LOGGER.error("Ignoring duplicate pattern device rule id %s", rule.rule_id)
            continue
        seen.add(rule.rule_id)
        rules.append(rule)
    return rules


def validate_rules(raw_rules: object) -> list[PatternRule]:
    """Parse rules strictly for the options flow, raising on the first problem."""
    if not isinstance(raw_rules, list) or not all(isinstance(raw, Mapping) for raw in raw_rules):
        msg = "give a list of rules, each a mapping"
        raise PatternRuleError(msg)
    rules = [PatternRule.from_option(raw) for raw in raw_rules]
    ids = [rule.rule_id for rule in rules]
    duplicates = sorted({rule_id for rule_id in ids if ids.count(rule_id) > 1})
    if duplicates:
        msg = f"duplicate rule ids: {', '.join(duplicates)}"
        raise PatternRuleError(msg)
    return rules
