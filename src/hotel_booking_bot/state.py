# src/hotel_booking_bot/state.py
# author: paul hinrichs

from __future__ import annotations

from typing import Literal, TYPE_CHECKING
from datetime import date
from dataclasses import dataclass, field

from hotel_booking_bot.config import BookingField, SuiteCategory
if TYPE_CHECKING:
    from hotel_booking_bot.validation import ValidatedCandidate

type DialogueState = Literal[
    "collecting",
    "awaiting_confirmation",
    "confirmed",
    "cancelled",
]

type ConfirmationKind = Literal[
    "update",
    "summary",
    "restart",
    "cancelation",
]

# None means that no field is currently being requested.
# A tuple allows a joint arrival and departure question.
type RequestedFields = tuple[BookingField, ...] | None

@dataclass
class BookingData:
    guest_name: str | None = None
    arrival_date: date | None = None
    departure_date: date | None = None
    guest_count: int | None = None
    suite_category: SuiteCategory | None = None

@dataclass(frozen=True)
class PendingConfirmation: 
    kind: ConfirmationKind 
    proposed_updates: tuple[ValidatedCandidate, ...] = ()

    def __post_init__(self) -> None:
        if (self.kind == "update") != bool(self.proposed_updates):
            raise ValueError("Only update-confirmations carry proposed_updates.")

@dataclass
class SessionState:
    booking: BookingData = field(default_factory=BookingData)
    dialogue_state: DialogueState = "collecting"

    requested_fields: RequestedFields = None
    pending_confirmations: tuple[PendingConfirmation, ...] = ()

    active: bool = True