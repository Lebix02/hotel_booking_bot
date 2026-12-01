# src/hotel_booking_bot/dialogue.py
# author: paul hinrichs

from datetime import date
from typing import Callable, Literal
from dataclasses import dataclass


from hotel_booking_bot.config import COLLECTION_STEPS
from hotel_booking_bot.state import SessionState, BookingData, RequestedFields, PendingConfirmation
from hotel_booking_bot.responses import (
    render_collection_prompt,
    render_confirmation_question,
    render_issue_clarifications,
    render_out_of_scope_turn,
    render_summary,
    render_information_answer,
    render_restart_notice,
    render_cancelation_notice,
    render_change_request,
)

from hotel_booking_bot.extraction import BookingExtractor
from hotel_booking_bot.validation import BookingValidator, ValidatedCandidate
from hotel_booking_bot.classifier import IntentClassifier, ClassificationResult

@dataclass(frozen=True)
class TurnResult:
    response: str
    session: SessionState
    clear_history: bool = False

class ConversationManager:
    def __init__(
            self,
            classifier: IntentClassifier,
            extractor: BookingExtractor,
            validator: BookingValidator,
            today_provider: Callable[[], date] = date.today,
    ) -> None:
        self._classifier = classifier
        self._extractor = extractor
        self._validator = validator
        self._today = today_provider

    def start(self) -> TurnResult:
        """Starts the dialogue and with that the ordinary collection process."""
        session = SessionState()

        first_step = self._advance_dialogue(session=session)

        return TurnResult(
            response=(
                f"Welcome, my Name is InnSider. I am prepared to receive your (simulated) hotel-booking request. "
                f"\n"
                f"I need to collect the following booking information from you: " 
                f"Guest name, Arrival and departure dates, total guest count, chosen suite category."
                f"\n"
                f"Lets start: "
                + first_step.response
            ),
            session=first_step.session,
        )

    _CONTROL_LABELS = frozenset({"restart_conversation", "cancel_conversation"})

    def handle_response(
            self,
            text: str,
            session: SessionState,
    ) -> TurnResult:
        if not session.active:
            raise ValueError("Cannot handle a response in an inactive dialogue!")
        
        classification = self._classifier.predict(text)

        answer = self._handle_information_requests(classification)
        if not self._is_information_only(set(classification.labels)):
            result = self._route_turn(text, classification, session)
        else:
            result = TurnResult(
                response="",
                session=session,
            )

        return TurnResult(
            response=f"{answer} {result.response}".strip(),
            session=result.session,
            clear_history=result.clear_history,
        )

    @staticmethod
    def _is_information_only(labels: set[str]) -> bool:
        return bool(labels) and all(label.startswith("request_information_") for label in labels)

    def _route_turn(self, text: str, classification: ClassificationResult, session: SessionState) -> TurnResult:

        labels = set(classification.labels)
        pending = session.pending_confirmations
        answering_control = (
            bool(pending)
            and pending[0].kind in ("restart", "cancelation")
            and bool({"confirm", "deny"} & labels)
        )

        if (
            self._CONTROL_LABELS & labels 
            and not answering_control
        ):
            kind: Literal["restart", "cancelation"] = (
                "cancelation" if "cancel_conversation" in classification.labels else "restart"
            )
            return self._open_control_confirmation(kind, session)

        if session.pending_confirmations:
            return self._handle_confirmation_turn(classification, session)

        if "out_of_scope" in labels:
            return TurnResult(
                response=render_out_of_scope_turn(requested_fields=session.requested_fields),
                session=session,
            )

        return self._handle_collection_turn(text, classification, session)

    def _handle_information_requests(
            self,
            classification: ClassificationResult,
    ) -> str:
        fields = tuple(
            label.removeprefix("request_information_")
            for label in classification.labels
            if label.startswith("request_information_")
        )
        return render_information_answer(fields)

    def _handle_confirmation_turn(
            self,
            classification: ClassificationResult,
            session: SessionState,
    ) -> TurnResult:
        current_confirmation = session.pending_confirmations[0]
        confirmed = "confirm" in classification.labels
        denied = "deny" in classification.labels

        if confirmed == denied:
            return TurnResult(
                response=render_confirmation_question(current_confirmation, booking=session.booking, repeat=True),
                session=session,
            )

        if confirmed:
            match current_confirmation.kind:
                case "update":
                    self._commit_updates(session, current_confirmation.proposed_updates)
                case "summary":
                    return self._summarize_session(session)
                case "restart":
                    return self._restart_session(session)
                case "cancelation":
                    return self._cancel_session(session)

        elif current_confirmation.kind == "summary":
            session.pending_confirmations = ()
            session.dialogue_state = "collecting"
            session.requested_fields = None
            return TurnResult(
                response=render_change_request(),
                session=session,
            )

        session.pending_confirmations = session.pending_confirmations[1:]

        if session.pending_confirmations:
            return TurnResult(
                response=render_confirmation_question(session.pending_confirmations[0],),
                session=session,
            )
        
        session.dialogue_state = "collecting"
        return self._advance_dialogue(session)        

    def _restart_session(self, session: SessionState) -> TurnResult:
        session.booking = BookingData()
        session.dialogue_state = "collecting"
        session.requested_fields = None
        session.pending_confirmations = ()
        session.active = True

        first_step = self._advance_dialogue(session)
        return TurnResult(
            response=(
                f"{render_restart_notice()} "
                f"{first_step.response}"
            ),
            session=session,
            clear_history=True,
        )

    def _cancel_session(self, session: SessionState) -> TurnResult:
        session.pending_confirmations = ()
        session.requested_fields = None
        session.dialogue_state = "cancelled"
        session.active = False
        return TurnResult(
            response=render_cancelation_notice(),
            session=session,
            clear_history=True,
        )

    def _summarize_session(self, session: SessionState) -> TurnResult:
        session.dialogue_state = "confirmed"
        session.active = False
        session.pending_confirmations = ()
        session.requested_fields = None
        return TurnResult(
            response=render_summary(session.booking),
            session=session,
            clear_history=True,
        )

    def _handle_collection_turn(
            self,
            text: str,
            classification: ClassificationResult,
            session: SessionState,
    ) -> TurnResult:
        
        extraction = self._extractor.extract(
            text=text,
            labels=classification.labels,
            requested_fields=session.requested_fields,
        )
        validation = self._validator.validate_booking(
            booking=session.booking,
            candidates=extraction.candidates,
            today=self._today(),
        )
        self._commit_updates(session=session, updates=validation.accepted_updates)

        note = render_issue_clarifications(
            extraction_issues=extraction.issues,
            validation_issues=validation.issues,
        )

        if validation.confirmation_candidates:
            next_step = self._open_candidate_confirmation(
                candidates=validation.confirmation_candidates,
                session=session,
            )
        else:
            next_step = self._advance_dialogue(session)

        return TurnResult(
            response=f"{note} {next_step.response}".strip(),
            session=session,
        )

    def _commit_updates(self, session: SessionState, updates: tuple[ValidatedCandidate, ...]) -> None:
        for update in updates:
            setattr(session.booking, update.field, update.value)

    def _open_candidate_confirmation(
            self,
            candidates: tuple[ValidatedCandidate, ...],
            session: SessionState,
    ) -> TurnResult:
        if not candidates:
            raise ValueError("Cannot open a confirmation without candidates!")
        if session.pending_confirmations:
            raise ValueError("A confirmation queue is already open!")

        session.pending_confirmations = tuple(
            PendingConfirmation(kind="update", proposed_updates=group)
            for group in self._group_candidates(candidates)
        )

        session.dialogue_state = "awaiting_confirmation"
        session.requested_fields = None

        question = render_confirmation_question(session.pending_confirmations[0])
        return TurnResult(
            response=question,
            session=session
        )

    def _open_control_confirmation(
            self,
            kind: Literal["restart", "cancelation"],
            session: SessionState,
    ) -> TurnResult:
        session.pending_confirmations = (PendingConfirmation(kind=kind),)
        session.dialogue_state = "awaiting_confirmation"
        session.requested_fields = None

        return TurnResult(
            response=render_confirmation_question(session.pending_confirmations[0]),
            session=session,
        )

    _PAIRS: tuple[frozenset[str], ...] = (
        frozenset({"arrival_date", "departure_date"}),
        frozenset({"guest_count", "suite_category"}),
    )

    def _open_summary_confirmation(
            self,
            session: SessionState,
    ) -> TurnResult:
        session.pending_confirmations = (PendingConfirmation(kind="summary"),)
        session.dialogue_state = "awaiting_confirmation"
        session.requested_fields = None

        return TurnResult(
            response=render_confirmation_question(
                session.pending_confirmations[0],
                booking=session.booking,
            ),
            session=session,
        )

    @staticmethod
    def _group_candidates(candidates: tuple[ValidatedCandidate, ...],) -> tuple[tuple[ValidatedCandidate, ...], ...]:
        """One group per logical question: both dates together if given together, 
            guest count and suite category together if given together and everything else alone."""
        
        remaining = list(candidates)
        groups: list[tuple[ValidatedCandidate, ...]] = []

        for pair in ConversationManager._PAIRS:
            members = tuple(c for c in remaining if c.field in pair)
            if len(members) == len(pair):
                groups.append(members)
                remaining = [c for c in remaining if c not in members]

        groups.extend((c,) for c in remaining)
        return tuple(groups)

    def _advance_dialogue(
            self,
            session: SessionState,
    ) -> TurnResult:
        """Continue ordinary collection process after turn processing and all open clarifications are finished."""

        if not session.active:
            raise ValueError("Cannot advance an inactive dialogue!")

        if session.pending_confirmations:
            raise ValueError("Cannot advance a dialogue with an unsolved pending confirmation!")

        if session.dialogue_state != "collecting":
            raise ValueError("Cannot continue ordinary collection without the collecting dialogue state!")

        requested_fields = self._next_requested_fields(session.booking)

        if requested_fields is None:
            return self._open_summary_confirmation(session)

        session.requested_fields = requested_fields

        return TurnResult(
            response=render_collection_prompt(requested_fields=requested_fields),
            session=session,
        )

    @staticmethod
    def _next_requested_fields(booking: BookingData,) -> RequestedFields:
        """Return the unresolved fields of the current booking conversation."""

        for step in COLLECTION_STEPS:
            missing_fields = tuple(
                field
                for field in step
                if getattr(booking, field) is None
            )
            if missing_fields: 
                return missing_fields

        return None    