"""Tests for config.py: stamp text and seeds."""

import config


def test_stamp_matches_required_text():
    """The stamp must list every member's full name and CMS ID exactly."""
    assert config.STAMP == (
        "Muhammad Hamza Haider (454989) | Muhammad Azfar (467959) | Abdullah Saeed (465115)"
    )


def test_cms_ids_follow_members():
    """CMS_IDS is derived from MEMBERS, in the same order."""
    assert config.CMS_IDS == ["454989", "467959", "465115"]


def test_seed_for_is_reproducible_and_distinct():
    """The same purpose always gives the same seed; different purposes differ."""
    assert config.seed_for("twists") == config.seed_for("twists")
    assert config.seed_for("twists") != config.seed_for("experiments")


def test_default_overrides_are_off():
    """main must always run on the official instance."""
    assert config.SLIP_PROBABILITY_OVERRIDE is None
    assert config.START_OVERRIDE is None
    assert config.DELIVERY_STOPS_OVERRIDE is None
