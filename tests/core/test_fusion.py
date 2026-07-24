"""Rule 6: room fusion and home presence."""

from __future__ import annotations

import pytest

from custom_components.presence_conductor.core.events import (
    OccupantPresence,
    OccupantState,
    SensorAvailability,
)
from custom_components.presence_conductor.core.model import Activity

from .harness import (
    BORD,
    DEFAULT_OCCUPANTS,
    KONTOR,
    LEIK,
    PARTNER,
    SOFA,
    SOFAKROK,
    SPISEBORD,
    Harness,
    make_config,
    make_snapshot,
)

STRONG_STILL = {"still_d": 100.0, "still_e": 35.0, "still": True, "move_e": 5.0}


class TestRule61RoomOccupancy:
    def test_rule_6_1_any_healthy_member_occupies_the_room(self) -> None:
        h = Harness()
        assert h.room("stue").occupied is False
        h.occupy(SOFAKROK)
        assert h.room("stue").occupied is True
        assert not h.zone(BORD).occupied  # the other sensor stays out of it

    def test_rule_6_1_confidence_is_the_member_max(self) -> None:
        # Not noisy-OR: member zones are strongly dependent (shared gates,
        # the same person, cross-covering sensors), so independence-assuming
        # combination overstates the room (6.1).
        h = Harness()
        h.occupy(SOFAKROK)
        h.occupy(SPISEBORD)
        p1 = h.zone(SOFA).confidence
        p2 = h.zone(BORD).confidence
        assert h.room("stue").confidence == pytest.approx(max(p1, p2))
        assert h.room("stue").confidence < 1 - (1 - p1) * (1 - p2)


class TestRule62RoomActivity:
    def test_rule_6_2_activity_is_max_severity_and_settled_flag(self) -> None:
        h = Harness()
        h.occupy(SOFAKROK)
        h.sustain(SOFAKROK, 35, **STRONG_STILL)  # sofa: SETTLED
        h.occupy(SPISEBORD)  # bord: PASSING
        assert h.zone(SOFA).activity is Activity.SETTLED
        assert h.zone(BORD).activity is Activity.PASSING
        assert h.room("stue").activity is Activity.SETTLED  # settled > passing
        assert h.room("stue").settled is True

    def test_rule_6_2_settled_false_when_no_member_settled(self) -> None:
        h = Harness()
        h.occupy(SOFAKROK)
        assert h.room("stue").settled is False

    def test_rule_6_2_motion_follows_any_member_zone(self) -> None:
        h = Harness()
        assert h.room("stue").motion is False
        h.occupy(SOFAKROK)  # strong gated move: motion on (4.4)
        assert h.zone(SOFA).motion is True
        assert not h.zone(BORD).motion  # the other member stays quiet
        assert h.room("stue").motion is True

    def test_rule_6_2_motion_releases_with_the_member_channel(self) -> None:
        h = Harness()
        h.occupy(SOFAKROK)
        assert h.room("stue").motion is True
        h.sustain_quiet(SOFAKROK, 10)  # motion_hold (5 s) expires within this
        assert h.zone(SOFA).motion is False
        assert h.room("stue").motion is False


class TestRule63HealthExclusion:
    def test_rule_6_3_unknown_zone_is_excluded_from_fusion(self) -> None:
        h = Harness()
        h.occupy(SOFAKROK)
        assert h.room("stue").occupied is True
        h.submit(SensorAvailability(SOFAKROK, available=False))
        assert h.zone(SOFA).occupied  # 1.3: output holds its last state
        assert h.room("stue").occupied is False  # healthy member (bord) is empty

    def test_rule_6_3_all_members_unknown_publishes_unknown(self) -> None:
        h = Harness()
        h.submit(SensorAvailability(KONTOR, available=False))
        room = h.room("kontor")
        assert room.occupied is None
        assert room.motion is None
        assert room.confidence is None
        assert room.activity is None
        assert room.settled is None


class TestRule64Monotone:
    def test_rule_6_4_a_zone_never_vetoes_another(self) -> None:
        h = Harness()
        h.occupy(SOFAKROK)
        h.sustain_quiet(SPISEBORD, 10)  # strong absence at the other sensor
        # Sofa saw no observations meanwhile, so its belief only relaxes
        # toward the prior (3.8) — absence elsewhere never vetoes it (6.4).
        assert h.zone(SOFA).occupied  # hysteresis holds through the decay
        assert h.room("stue").occupied is True
        assert h.room("stue").confidence >= h.zone(SOFA).confidence * 0.99


class TestRule65HomePresence:
    def test_rule_6_5_anyone_home_rises_immediately_with_any_zone(self) -> None:
        h = Harness()
        assert h.state.anyone_home is False
        h.occupy(SOFAKROK)
        assert h.state.anyone_home is True  # same submit, no tick needed
        assert h.state.home_confidence >= 0.8

    def test_rule_6_5_home_decays_much_slower_than_zones(self) -> None:
        h = Harness()
        h.occupy(SOFAKROK)
        h.sustain_quiet(SOFAKROK, 25)  # zone drains in ~10 s
        assert not h.zone(SOFA).occupied
        assert h.state.anyone_home is True  # tau_home = 20 min
        h.run(300)
        assert h.state.anyone_home is True  # still holding after 5 min
        h.run(1300)
        assert h.state.anyone_home is False  # ~20+ min later: away

    def test_rule_6_5_home_holds_while_any_zone_is_occupied(self) -> None:
        h = Harness()
        h.occupy(SOFAKROK)
        h.sustain(SOFAKROK, 120, **STRONG_STILL)
        assert h.state.anyone_home is True
        assert h.state.home_confidence == pytest.approx(0.999, abs=0.002)

    def test_rule_6_5_all_zones_unhealthy_publishes_unknown(self) -> None:
        h = Harness()
        h.occupy(SOFAKROK)
        for sensor in (KONTOR, SOFAKROK, SPISEBORD):
            h.submit(SensorAvailability(sensor, available=False))
        assert h.state.anyone_home is None
        assert h.state.home_confidence is None
        h.occupy(SOFAKROK)  # a frame recovers health immediately (1.3)
        assert h.state.anyone_home is True


def occupant_harness(**tunable_overrides: float) -> Harness:
    return Harness(make_config(occupants=DEFAULT_OCCUPANTS, **tunable_overrides))


class TestRule66OccupantPresence:
    def test_rule_6_6_home_occupant_forces_anyone_home_on(self) -> None:
        h = occupant_harness()
        assert h.state.anyone_home is False
        h.submit(OccupantPresence(LEIK, OccupantState.HOME))
        assert h.state.anyone_home is True  # same submit, no radar needed
        assert h.state.home_confidence == pytest.approx(0.90)  # p_present floor

    def test_rule_6_6_floor_outlasts_radar_silence(self) -> None:
        # The balcony / brief-pass case: a 5 s pass through sofakrok, then
        # hours out of every sensor's reach — the phone keeps home on.
        h = occupant_harness()
        h.submit(OccupantPresence(LEIK, OccupantState.HOME))
        h.occupy(SOFAKROK)
        h.sustain_quiet(SOFAKROK, 25)  # the zone drains
        assert not h.zone(SOFA).occupied
        h.run(3600)  # 3 x tau_home of pure silence
        assert h.state.anyone_home is True
        assert h.state.home_confidence == pytest.approx(0.90)

    def test_rule_6_6_unknown_occupants_leave_6_5_unchanged(self) -> None:
        # Never-reported trackers must not change radar-only behavior:
        # same timeline as test_rule_6_5_home_decays_much_slower_than_zones.
        h = occupant_harness()
        h.occupy(SOFAKROK)
        h.sustain_quiet(SOFAKROK, 25)
        h.run(300)
        assert h.state.anyone_home is True  # tau_home still governs
        h.run(1300)
        assert h.state.anyone_home is False

    def test_rule_6_6_all_away_unlocks_fast_decay(self) -> None:
        h = occupant_harness()
        h.submit(OccupantPresence(LEIK, OccupantState.HOME))
        h.submit(OccupantPresence(PARTNER, OccupantState.AWAY))
        assert h.state.anyone_home is True
        h.submit(OccupantPresence(LEIK, OccupantState.AWAY))
        # Corroborated departure: every tracker away, every zone empty.
        # From the 0.90 floor, tau_away (120 s) reaches theta_home_off in
        # ~107 s; tau_home (1200 s) would need ~18 minutes.
        h.run(150)
        assert h.state.anyone_home is False

    def test_rule_6_6_partial_away_keeps_the_slow_decay(self) -> None:
        h = occupant_harness()
        h.submit(OccupantPresence(LEIK, OccupantState.HOME))
        h.submit(OccupantPresence(LEIK, OccupantState.AWAY))
        # PARTNER is UNKNOWN: not departed evidence (6.6), so no fast decay.
        h.run(300)
        assert h.state.anyone_home is True

    def test_rule_6_6_away_never_vetoes_an_occupied_zone(self) -> None:
        h = occupant_harness()
        h.submit(OccupantPresence(LEIK, OccupantState.AWAY))
        h.submit(OccupantPresence(PARTNER, OccupantState.AWAY))
        h.occupy(SOFAKROK)  # a guest without a tracked phone
        assert h.state.anyone_home is True
        h.sustain(SOFAKROK, 200, **STRONG_STILL)
        assert h.state.anyone_home is True  # occupied zone blocks the decay

    def test_rule_6_6_fast_decay_reverts_when_a_zone_reoccupies(self) -> None:
        h = occupant_harness()
        h.submit(OccupantPresence(LEIK, OccupantState.HOME))
        h.submit(OccupantPresence(LEIK, OccupantState.AWAY))
        h.run(60)  # mid fast-decay
        assert h.state.anyone_home is True
        h.occupy(SOFAKROK)  # radar contradicts the trackers
        h.sustain(SOFAKROK, 30, **STRONG_STILL)
        assert h.state.anyone_home is True
        assert h.state.home_confidence > 0.9

    def test_rule_6_6_home_occupant_keeps_blind_radar_published(self) -> None:
        h = occupant_harness()
        h.submit(OccupantPresence(LEIK, OccupantState.HOME))
        for sensor in (KONTOR, SOFAKROK, SPISEBORD):
            h.submit(SensorAvailability(sensor, available=False))
        # 6.6: identity evidence is decisive without radar coverage.
        assert h.state.anyone_home is True
        assert h.state.home_confidence == pytest.approx(0.90)
        # Away is not: fast decay needs empty-zone corroboration (6.5).
        h.submit(OccupantPresence(LEIK, OccupantState.AWAY))
        assert h.state.anyone_home is None
        assert h.state.home_confidence is None

    def test_rule_6_6_snapshot_seeds_occupant_presence(self) -> None:
        # 7.1: a phone already home at startup adopts without a cold start.
        config = make_config(occupants=DEFAULT_OCCUPANTS)
        snapshot = make_snapshot(config, occupants={LEIK: OccupantState.HOME})
        h = Harness(config, snapshot)
        assert h.state.anyone_home is True
        assert h.state.occupants[PARTNER] is OccupantState.UNKNOWN

    def test_rule_6_6_unknown_occupant_id_is_ignored(self) -> None:
        h = occupant_harness()
        h.submit(OccupantPresence("stranger", OccupantState.HOME))
        assert h.state.anyone_home is False
        assert "stranger" not in h.state.occupants
