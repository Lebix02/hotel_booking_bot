# src/hotel_booking_bot/responses.py
# author: paul hinrichs

from datetime import date
import random
from collections.abc import Sequence

from hotel_booking_bot.config import BookingField, SUITE_CATALOGUE, DATE_INPUT_FORMAT
from hotel_booking_bot.state import PendingConfirmation, BookingData
from hotel_booking_bot.extraction import ExtractionIssue
from hotel_booking_bot.validation import ValidationIssue

_rng = random.Random()

EXTRACTION_CLARIFICATIONS: dict[str, str] = {
    "guest_count_not_found": (
        "Please provide the total number of guests as one number."
    ),
    "ambiguous_guest_count": (
        "Please proved the total as one number."
    ),
    "suite_category_not_found": (
        "Please choose a Standard Suite, Family Suite, or Honeymoon Suite."
    ),
    "ambiguous_suite_category": (
        "Please specify one of the suite categories: Standard Suite, Family Suite, or Honeymoon Suite."
    ),
    "date_not_found": (
        "Please provide the requested date in dd.mm.yyyy format."
    ),
    "unexpected_date_pair_count": (
        "Please provide exactly two dates in dd.mm.yyyy format: arrival first, departure second."
    ),
    "abiguous_date": (
        "I found more than one date. Please provide only the requested date in dd.mm.yyyy format."
    ),
    "ambiguous_guest_name": (
        "Please provide the guest name on its own."
    ),
    "guest_name_boundaries_unclear": (
        "The guest name could'nt be seperated from the other information. Please provide the guest name on its own."
    ),
    "guest_name_not_resolved": (
        "The guest name could'nt be identified. Please provide the guest name on its own."
    )
}

VALIDATION_CLARIFICATIONS: dict[str, str] = {
    "unresolved_candidate_field": "I could not assign one of the values ot a booking field.",
    "empty_guest_name_given": "The guest name must not be empty.",
    "invalid_date_format_given": "That is not a valid date. Please use the dd.mm.yyyy format.",
    "date_given_in_the_past": "The date lies in the past. Please provide a future date.",
    "invalid_guest_count_format_given": "I could not read the guest count number.",
    "guest_count_given_smaller_or_equal_zero": "The guest count must be at least 1.",
    "invlaid_suite_category_format_given": "I do not know that suite category.",
    "departure_not_after_arrival": "The departure date must be after the arrival date.",
    "suite_capacity_exceeded": "That suite cannot host this many guests. Please adjust the suite category or the guest count.",
}

_COLLECTION_PROMPTS:  dict[tuple[BookingField, ...], tuple[str]]= {
    ("guest_name",): (
        "What name should I enter for the booking request?",
        "Under which name should the booking request be made?",
        "May I have the guest name for the booking request?",
        "Whose name should be on the booking request?",
        "Please tell me the name I should put on the booking request."
    ),
    ("arrival_date", "departure_date",): (
        "What are your arrival and departure dates? Please use the dd.mm.yyyy format for both dates.",
        "When would you like to arrive and when will you leave? Please give both dates in dd.mm.yyyy format.",
        "Please tell me your arrival date first and your departure date second, both in the dd.mm.yyyy format.",
        "When would you like to stay? I need the arrival and the departure date in the dd.mm.yyyy format please.",
        "Which period should I book? Please provide the arrival and departure date in dd.mm.yyyy format."
    ),
    ("arrival_date",): (
        "On what date will you be arriving? Please use the dd.mm.yyyy format.",
        "When would you like to arrive? Please give the date in the dd.mm.yyyy format.",
        "Please tell me your arrival date in the dd.mm.yyyy format.",
        "Which day will your stay begin? Please use the dd.mm.yyyy format.",
        "What is your planned check-in date? Use the dd.mm.yyyy format please."
    ),
    ("departure_date",): (
        "On what date will you be leaving? Please use the dd.mm.yyyy format.",
        "When would you like to depart? Please give the date in the dd.mm.yyyy format.",
        "Please tell me your departure date in the dd.mm.yyyy format.",
        "Which day will you stay with us end? Use the dd.mm.yyyy format please.",
        "What is you planned check-out date? Please give the date in dd.mm.yyyy format."
    ),
    ("guest_count",): (
        "How many guests will you be in total?",
        "How many guest will be staying with us in total?",
        "Please tell me the total number of guests for the booking request.",
        "For how many guests should i make the booking request?",
        "What is the total numbr of guests, including yourself?"
    ),
    ("suite_category",): (
        "Which suite would you like to choose: Standard Suite, Family Suite, or Honeymoon Suite?",
        "Which suite category do you prefer: Standard Sutie, Family Suite, or Honeymoon Suite?",
        "Please choose one of our suites: Standard Sutie, Family Suite, or Honeymoon Suite.",
        "What kind of suite are you looking to book for your stay? We offer Standard Suties, Family Suites, and Honeymoon Suites.",
        "Which of our suite categories should I enter for you: Standard Sutie, Family Suite, or Honeymoon Suite?"
    ),
} 

_FIELD_LABELS: dict[str, str] = {
    "guest_name": "guest name",
    "arrival_date": "arrival date",
    "departure_date": "departure date",
    "guest_count": "guest count",
    "suite_category": "suite category",
}

def _pick(options: str | Sequence[str]) -> str:
    if isinstance(options, str):
        return options
    if not options:
        raise ValueError("Cannot pick from an empty collection of replies.")
    return _rng.choice(options)

def _format_value(field: str, value) -> str:
    if isinstance(value, date):
        return value.strftime(DATE_INPUT_FORMAT)
    if field == "suite_category":
        return SUITE_CATALOGUE[value].display_name
    return str(value)

def _booking_lines(booking: BookingData) -> str:
    parts = []
    for field in _FIELD_LABELS:
        value = getattr(booking, field)
        if value is not None:
            parts.append(f"{_FIELD_LABELS[field]}: {_format_value(field, value)}")
    return "\n".join(parts)

def render_collection_prompt(requested_fields: tuple[BookingField, ...],) -> str:
    """Render a random prompt from a collection of prompts for each supported collection step."""
    try:
        options = _COLLECTION_PROMPTS[requested_fields]
    except KeyError:
        raise ValueError(f"Unsupported collection fields: {requested_fields!r}") from None
    return _pick(options)

def render_issue_clarifications(
        extraction_issues: tuple[ExtractionIssue, ...],
        validation_issues: tuple[ValidationIssue, ...],
    ) -> str:
        messages: list[str] = []
        for issue in extraction_issues:
            msg = EXTRACTION_CLARIFICATIONS.get(issue.code)
            if msg and msg not in messages:
                messages.append(msg)

        for issue in validation_issues:
            msg = VALIDATION_CLARIFICATIONS.get(issue.code)
            if msg and msg not in messages:
                messages.append(msg)

        return " ".join(messages)

def render_confirmation_question(
        confirmation: PendingConfirmation,
        booking: BookingData = None,
        repeat: bool = False,
    ) -> str:
        match confirmation.kind:
            case "update":
                items = ", ".join(
                    f"{_FIELD_LABELS[u.field]}: {_format_value(u.field, u.value)}"
                    for u in confirmation.proposed_updates
                )
                verb = "change" if any(u.is_replacement for u in confirmation.proposed_updates) else "enter"
                return f"Should I {verb} the following? {items}"
            case "summary":
                details = _booking_lines(booking) if booking else ""
                return f"You succesfully supplied all information. Here is your booking request summary:\n {details}\n Is everything correct?"
            case "restart": 
                return f"Do you really want to restart? All entered data will be discarded."
            case "cancelation":
                return "Do you really want to cancel the booking request?"
        raise ValueError(f"Unsupported confirmation kind: {confirmation}")

def render_out_of_scope_turn(requested_fields: tuple[BookingField, ...],) -> str:
    text = "I can only help with your hotel booking request."
    if requested_fields:
        text += " " + render_collection_prompt(requested_fields)
    return text

def render_summary(booking: BookingData) -> str:
    suite = SUITE_CATALOGUE[booking.suite_category]
    nights = (booking.departure_date - booking.arrival_date).days
    total = nights * suite.price_eur
    return (
        f"\n"
        "Thank you! Your booking request has been recorded: \n"
        f"{_booking_lines(booking)}.\n"
        f"{nights} night(s) at {suite.price_eur} EUR = {total} EUR in total."
    )

def render_information_answer(requested_fields: tuple[BookingField, ...],) -> str:
    answers: list[str] = []
    for field in requested_fields:
        match field:
            case "suite_category":
                answers.append(
                    "We offer: " + "; ".join(
                        f"{s.display_name} (max. {s.max_guests} guests, {s.price_eur} EUR/night)"
                        for s in SUITE_CATALOGUE.values()
                    ) + "."
                )
                answers.append(f"\n")
                answers.append("All booking data will only be stored for the duration of this simulated conversation and deleted after.")
            case "guest_name":
                answers.append("I need at least a first and a last name under which the booking is entered.")
                answers.append(f"\n")
                answers.append("All booking data will only be stored for the duration of this simulated conversation and deleted after.")
            case "arrival_date" | "departure_date":
                answers.append("Dates are expected in the dd.mm.yyyy format.")
                answers.append(f"\n")
                answers.append("Please make sure that your arrival date is before the departure date.")
                answers.append(f"\n")
                answers.append("All booking data will only be stored for the duration of this simulated conversation and deleted after.")
            case "guest_count":
                answers.append("Please give the total number of guests.")
                answers.append(f"\n")
                answers.append("All booking data will only be stored for the duration of this simulated conversation and deleted after.")
    return " ".join(dict.fromkeys(answers))

def render_restart_notice() -> str:
    return "Okay, I restarted the booking request."

def render_cancelation_notice() -> str:
    return "The booking request was cancelled. Goodbye!"

def render_change_request() -> str:
    return "No problem. Which detail would you like to change?"