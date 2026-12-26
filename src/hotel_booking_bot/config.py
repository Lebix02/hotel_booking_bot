# src/hotel_booking_bot/config.py
# author: paul hinrichs

from typing import Literal, get_args
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "intents"
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_NAME = "setfit_v1"
MODEL_DIR = MODELS_DIR / DEFAULT_MODEL_NAME
LABELS_FILENAME = "labels.json"
DECISION_THRESHOLD = 0.4

type BookingField = Literal[
    "guest_name",
    "arrival_date",
    "departure_date",
    "guest_count",
    "suite_category",
]

type SuiteCategory = Literal[
    "standard_suite",
    "family_suite",
    "honeymoon_suite",
]

@dataclass(frozen=True)
class SuiteDefinition:
    display_name: str
    max_guests: int
    description: str
    price_eur: int

SUITE_CATALOGUE: dict[SuiteCategory, SuiteDefinition] = {
    "standard_suite": SuiteDefinition(
        display_name="Standard Suite",
        max_guests=2,
        description="The standard suite Category.",
        price_eur=160,
    ),
    "family_suite": SuiteDefinition(
        display_name="Family Suite",
        max_guests=4,
        description="Most spacious suite. Made for Families of up to 4 people.",
        price_eur=280,
    ),
    "honeymoon_suite": SuiteDefinition(
        display_name="Honeymoon Suite",
        max_guests=2,
        description="Most comfortable suite. Includes a king-size bed and a rain-shower.",
        price_eur=300,
    ),
}

# Each tuple represents one propting step of the conversation flow.
# The date step can request both dates or alternatively only the unresolved date.
COLLECTION_STEPS: tuple[tuple[BookingField, ...], ...] = (
    ("guest_name",),
    ("arrival_date", "departure_date"),
    ("guest_count",),
    ("suite_category",),
) 

type IntentLabel = Literal[
    "confirm",
    "deny",
    "supply_guest_name",
    "supply_arrival_date",
    "supply_departure_date",
    "supply_guest_count",
    "supply_suite_category",
    "request_information_guest_name",
    "request_information_arrival_date",
    "request_information_departure_date",
    "request_information_guest_count",
    "request_information_suite_category",
    "out_of_scope",
    "restart_conversation",
    "cancel_conversation",
]

type PredictedLabels = tuple[IntentLabel, ...]

CLASSIFIER_LABELS: tuple[str, ...] = get_args(IntentLabel.__value__)

REFERENCE_TIMEZONE = "Europe/Berlin"
DATE_INPUT_FORMAT = "%d.%m.%Y"
DATE_INPUT_PATTERN = r"[0-9]{2}\.[0-9]{2}\.[0-9]{4}"
