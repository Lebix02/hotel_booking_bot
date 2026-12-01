# tests/test_validation.py
# author: paul hinrichs

from copy import copy
from datetime import date

import pytest

from hotel_booking_bot.config import BookingField
from hotel_booking_bot.extraction import BookingCandidate
from hotel_booking_bot.state import BookingData
from hotel_booking_bot.validation import RuleBasedValidator


TODAY = date(2027, 1, 1)


@pytest.fixture
def validator():
    return RuleBasedValidator()


def make_candidate(
    field: BookingField,
    raw_value: str,
    requires_confirmation: bool = False,
) -> BookingCandidate:
    return BookingCandidate(
        field=field,
        raw_value=raw_value,
        source_text=raw_value,
        requires_confirmation=requires_confirmation,
    )


def test_empty_input_reports_missing_fields(validator):
    result = validator.validate_booking(
        booking=BookingData(),
        candidates=(),
        today=TODAY,
    )

    assert result.missing_fields == (
        "guest_name",
        "arrival_date",
        "departure_date",
        "guest_count",
        "suite_category",
    )
    assert not result.accepted_updates
    assert not result.confirmation_candidates
    assert not result.issues
    assert not result.is_ready_for_confirmation


@pytest.mark.parametrize(
    ("field", "raw_value", "expected"),
    [
        ("guest_name", "  Paul Hinrichs  ", "Paul Hinrichs"),
        ("guest_count", "Two", 2),
        ("guest_count", "4", 4),
        ("suite_category", "Family Suite", "family_suite"),
        ("arrival_date", "10.01.2027", date(2027, 1, 10)),
        ("departure_date", "12.01.2027", date(2027, 1, 12)),
    ],
)
def test_single_valid_candidate_is_accepted(
    validator,
    field,
    raw_value,
    expected,
):
    result = validator.validate_booking(
        booking=BookingData(),
        candidates=(make_candidate(field, raw_value),),
        today=TODAY,
    )

    assert not result.issues
    assert not result.confirmation_candidates
    assert len(result.accepted_updates) == 1

    accepted = result.accepted_updates[0]

    assert accepted.field == field
    assert accepted.value == expected
    assert not accepted.is_replacement
    assert field not in result.missing_fields


@pytest.mark.parametrize(
    ("field", "raw_value"),
    [
        ("guest_name", "   "),
        ("guest_count", "0"),
        ("guest_count", "-2"),
        ("guest_count", "2.5"),
        ("suite_category", "Presidential Suite"),
        ("arrival_date", "31.02.2027"),
        ("arrival_date", "1.1.2027"),
        ("arrival_date", "31.12.2026"),
    ],
)
def test_invalid_candidate_returns_issue(
    validator,
    field,
    raw_value,
):
    result = validator.validate_booking(
        booking=BookingData(),
        candidates=(make_candidate(field, raw_value),),
        today=TODAY,
    )

    assert result.issues
    assert not result.accepted_updates
    assert not result.confirmation_candidates
    assert field in result.missing_fields


@pytest.mark.parametrize(
    ("booking", "field", "raw_value", "expected_code"),
    [
        (
            BookingData(arrival_date=date(2027, 1, 10)),
            "departure_date",
            "09.01.2027",
            "departure_not_after_arrival",
        ),
        (
            BookingData(arrival_date=date(2027, 1, 10)),
            "departure_date",
            "10.01.2027",
            "departure_not_after_arrival",
        ),
        (
            BookingData(departure_date=date(2027, 1, 10)),
            "arrival_date",
            "11.01.2027",
            "departure_not_after_arrival",
        ),
        (
            BookingData(guest_count=3),
            "suite_category",
            "standard suite",
            "suite_capacity_exceeded",
        ),
        (
            BookingData(suite_category="standard_suite"),
            "guest_count",
            "3",
            "suite_capacity_exceeded",
        ),
    ],
)

def test_new_candidate_is_checked_against_accepted_context(
    validator,
    booking,
    field,
    raw_value,
    expected_code,
):
    original_booking = copy(booking)

    result = validator.validate_booking(
        booking=booking,
        candidates=(make_candidate(field, raw_value),),
        today=TODAY,
    )

    assert expected_code in {
        issue.code for issue in result.issues
    }
    assert not result.accepted_updates
    assert not result.confirmation_candidates
    assert booking == original_booking


def test_interpretation_confirmation_preserves_source(validator):
    candidate = make_candidate(
        "guest_name",
        "Paul Hinrichs",
        requires_confirmation=True,
    )

    result = validator.validate_booking(
        booking=BookingData(),
        candidates=(candidate,),
        today=TODAY,
    )

    assert not result.issues
    assert not result.accepted_updates
    assert len(result.confirmation_candidates) == 1

    proposal = result.confirmation_candidates[0]

    assert proposal.value == "Paul Hinrichs"
    assert proposal.source is candidate
    assert not proposal.is_replacement
    assert "guest_name" in result.missing_fields


def test_replacement_requires_confirmation_without_mutation(validator):
    booking = BookingData(
        guest_count=2,
        suite_category="family_suite",
    )
    candidate = make_candidate("guest_count", "3")

    result = validator.validate_booking(
        booking=booking,
        candidates=(candidate,),
        today=TODAY,
    )

    assert not result.issues
    assert not result.accepted_updates
    assert len(result.confirmation_candidates) == 1

    proposal = result.confirmation_candidates[0]

    assert proposal.value == 3
    assert proposal.is_replacement
    assert booking.guest_count == 2

    # Replacement approval should not alter extraction metadata.
    assert candidate.requires_confirmation is False


def test_identical_value_is_a_no_op(validator):
    result = validator.validate_booking(
        booking=BookingData(guest_count=2),
        candidates=(make_candidate("guest_count", "two"),),
        today=TODAY,
    )

    assert not result.issues
    assert not result.accepted_updates
    assert not result.confirmation_candidates


@pytest.mark.parametrize(
    "candidates",
    [
        (
            make_candidate("arrival_date", "10.01.2027"),
            make_candidate("departure_date", "12.01.2027"),
        ),
        (
            make_candidate("guest_count", "3"),
            make_candidate("suite_category", "family suite"),
        ),
    ],
)
def test_valid_related_pair_requires_joint_confirmation(
    validator,
    candidates,
):
    result = validator.validate_booking(
        booking=BookingData(),
        candidates=candidates,
        today=TODAY,
    )

    assert not result.issues
    assert not result.accepted_updates
    assert {
        candidate.field
        for candidate in result.confirmation_candidates
    } == {
        candidate.field
        for candidate in candidates
    }

    # Unapproved values must still count as missing.
    assert {
        candidate.field for candidate in candidates
    } <= set(result.missing_fields)


@pytest.mark.parametrize(
    ("candidates", "expected_code"),
    [
        (
            (
                make_candidate("arrival_date", "12.01.2027"),
                make_candidate("departure_date", "10.01.2027"),
            ),
            "departure_not_after_arrival",
        ),
        (
            (
                make_candidate("guest_count", "3"),
                make_candidate("suite_category", "standard suite"),
            ),
            "suite_capacity_exceeded",
        ),
    ],
)
def test_invalid_same_turn_pair_is_rejected(
    validator,
    candidates,
    expected_code,
):
    result = validator.validate_booking(
        booking=BookingData(),
        candidates=candidates,
        today=TODAY,
    )

    assert expected_code in {
        issue.code for issue in result.issues
    }
    assert not result.accepted_updates
    assert not result.confirmation_candidates


def test_independent_valid_candidate_survives_an_issue(validator):
    result = validator.validate_booking(
        booking=BookingData(),
        candidates=(
            make_candidate("arrival_date", "31.02.2027"),
            make_candidate("guest_count", "2"),
        ),
        today=TODAY,
    )

    assert result.issues
    assert len(result.accepted_updates) == 1
    assert result.accepted_updates[0].field == "guest_count"
    assert result.accepted_updates[0].value == 2


def test_complete_booking_is_ready_under_completeness_only_policy(
    validator,
):
    booking = BookingData(
        guest_name="Paul Hinrichs",
        arrival_date=date(2027, 1, 10),
        departure_date=date(2027, 1, 12),
        guest_count=2,
        suite_category="standard_suite",
    )

    result = validator.validate_booking(
        booking=booking,
        candidates=(),
        today=TODAY,
    )

    assert not result.missing_fields
    assert not result.issues
    assert result.is_ready_for_confirmation