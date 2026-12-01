# tests/test_extraction.py

import pytest

from hotel_booking_bot.extraction import RuleBasedExtractor


@pytest.fixture
def extractor():
    return RuleBasedExtractor()

@pytest.mark.parametrize(
    "text, requested_fields, labels, expected_candidates",
    [
        pytest.param(
            "We will be 4 people.",
            (),
            ("supply_guest_count",),
            (("guest_count", "4"),),
            id="explicit_guest_count",
        ),
        pytest.param(
            "4",
            ("guest_count",),
            (),
            (("guest_count", "4"),),
            id="contextual_guest_count",
        ),
        pytest.param(
            "My name is Paul Hinrichs",
            (),
            ("supply_guest_name",),
            (("guest_name", "Paul Hinrichs"),),
            id="explicit_guest_name",
        ),
        pytest.param(
            "The booking name is Anne-Marie O'Connor",
            (),
            ("supply_guest_name",),
            (("guest_name", "Anne-Marie O'Connor"),),
            id="name_with_hyphen_and_apostrophe",
        ),
        pytest.param(
            "The booking is under the name María García.",
            (),
            ("supply_guest_name",),
            (("guest_name", "María García"),),
            id="name_with_accents",
        ),
        pytest.param(
            "Paul Hinrichs",
            ("guest_name",),
            (),
            (("guest_name", "Paul Hinrichs"),),
            id="contextual_guest_name",
        ),
        pytest.param(
            "Paul Hinrichs",
            (),
            (),
            (),
            id="bare_name_without_context",
        ),
        pytest.param(
            "My name is Paul Hinrichs and we will be four people.",
            (),
            ("supply_guest_name","supply_guest_count",),
            (("guest_name", "Paul Hinrichs"),("guest_count", "four"),),
            id="name_and_guest_count",
        ),
        pytest.param(
            "I would like to book the Family Suite",
            (),
            ("supply_suite_category",),
            (("suite_category", "Family Suite"),),
            id="explicit_suite",
        ),
        pytest.param(
            "honeymoon",
            ("suite_category",),
            (),
            (("suite_category", "honeymoon"),),
            id="contextual_suite",
        ),
        pytest.param(
            "How much does the Family Suite cost?",
            (),
            (),
            (),
            id="suite_question_no_selection",
        ),
        pytest.param(
            "We will arive on the 01.01.2027",
            (),
            ("supply_arrival_date",),
            (("arrival_date", "01.01.2027"),),
            id="arrival_date_with_label",
        ),
        pytest.param(
            "We will leave on the 05.01.2027",
            (),
            ("supply_departure_date",),
            (("departure_date", "05.01.2027"),),
            id="departure_date_with_label",
        ),
        pytest.param(
            "01.01.2027",
            ("arrival_date",),
            (),
            (("arrival_date", "01.01.2027"),),
            id="arrival_date_with_request",
        ),
        pytest.param(
            "05.01.2027",
            (),
            ("supply_departure_date",),
            (("departure_date", "05.01.2027"),),
            id="departure_date_with_request",
        ),
        pytest.param(
            "We will arive on the 01.01.2027 and leave on the 05.01.2027",
            (),
            ("supply_departure_date", "supply_arrival_date",),
            (("arrival_date", "01.01.2027"),("departure_date", "05.01.2027"),),
            id="arrival_and_departure_dates_with_labels",
        ),
        pytest.param(
            "We will arive on the 01.01.2027 and leave on the 05.01.2027",
            ("departure_date", "arrival_date",),
            (),
            (("arrival_date", "01.01.2027"),("departure_date", "05.01.2027"),),
            id="arrival_and_departure_dates_with_requestss",
        ),
        pytest.param(
            "We will leave on the 05.01.2027.",
            (),
            ("supply_departure_date",),
            (("departure_date", "05.01.2027"),),
            id="departure_date_with_label_and_punctuation",
        ),
        pytest.param(
            "We will leave on the 05.01.2027",
            (),
            (),
            (),
            id="departure_date_without_label_or_request",
        ),
    ],
)

def test_extract_booking_candidates(
    extractor,
    text,
    requested_fields,
    labels,
    expected_candidates,
):
    result = extractor.extract(
        text=text,
        labels=labels,
        requested_fields=requested_fields,
    )

    actual_candidates = tuple(
        (candidate.field, candidate.raw_value)
        for candidate in result.candidates
    )

    assert actual_candidates == expected_candidates
    assert result.issues == ()

    for candidate in result.candidates:
        assert candidate.source_text.strip()
        assert candidate.source_text in text

