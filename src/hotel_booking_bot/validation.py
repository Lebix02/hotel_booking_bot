# src/hotel_booking_bot/validation.py
# author: paul hinrichs

from dataclasses import dataclass, replace
from typing import Protocol
from datetime import datetime, date
from copy import copy
import re

from hotel_booking_bot.config import (
    BookingField,
    SuiteCategory,
    COLLECTION_STEPS,
    SUITE_CATALOGUE,
    DATE_INPUT_FORMAT,
    DATE_INPUT_PATTERN,
) 
from hotel_booking_bot.extraction import BookingCandidate
from hotel_booking_bot.state import BookingData


type BookingValue = str | date | int


@dataclass(frozen=True)
class ValidatedCandidate:
    field: BookingField
    value: BookingValue
    source: BookingCandidate
    is_replacement: bool = False


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    fields: tuple[BookingField, ...]
    source: BookingCandidate | None = None

@dataclass(frozen=True)
class PendingValidation:
    code: str
    message: str
    fields: tuple[BookingField, ...]
    missing_fields: tuple[BookingField, ...]

@dataclass(frozen=True)
class ValidationResult:
    validated_candidates: tuple[ValidatedCandidate, ...] = ()
    issues: tuple[ValidationIssue, ...] = ()


@dataclass(frozen=True)
class BookingValidationResult:
    accepted_updates: tuple[ValidatedCandidate, ...] = ()
    confirmation_candidates: tuple[ValidatedCandidate, ...] = ()
    missing_fields: tuple[BookingField, ...] = ()
    issues: tuple[ValidationIssue, ...] = ()
    
    @property
    def is_ready_for_confirmation(self) -> bool:
        return (
            not self.missing_fields
            and not self.issues
            and not self.confirmation_candidates
        )

class BookingValidator(Protocol): 

    def validate_booking(
            self,
            booking: BookingData,
            candidates: tuple[BookingCandidate, ...],
            today: date,
    ) -> BookingValidationResult:
        ...

class RuleBasedValidator: 

    def _validate_candidates(
            self,
            candidates: tuple[BookingCandidate, ...],
            today: date,
    ) -> ValidationResult:
        """Validates the given candidates."""

        validated_candidates: list[ValidatedCandidate] = []
        validation_issues: list[ValidationIssue] = []

        for candidate in candidates:
            if not isinstance(candidate, BookingCandidate):
                raise TypeError("Every candidate must be a BookingCandidate.")

            if not isinstance(candidate.raw_value, str):
                raise TypeError("Every raw-value must be a str.")

            if candidate.field is None:
                validation_issues.append(
                        ValidationIssue(
                            code="unresolved_candidate_field",
                            fields=(),
                            source=candidate,
                    ),
                ),
                continue
                
            if candidate.field == "guest_name":
                candidate_result = self._validate_guest_name(candidate=candidate)
            elif candidate.field in ("arrival_date", "departure_date",):
                candidate_result = self._validate_date(candidate=candidate, today=today)
            elif candidate.field == "guest_count":
                candidate_result = self._validate_guest_count(candidate=candidate)
            elif candidate.field == "suite_category":
                candidate_result = self._validate_suite_category(candidate=candidate)
            else:
                raise ValueError(f"Unsupported candidate field: {candidate.field!r}")

            validated_candidates.extend(candidate_result.validated_candidates)
            validation_issues.extend(candidate_result.issues)

        return ValidationResult(
            validated_candidates=tuple(validated_candidates),
            issues=tuple(validation_issues),
        )

    def _validate_guest_name(self, candidate: BookingCandidate) -> ValidationResult:
        if candidate.field != "guest_name":
            raise ValueError("Guest name validation requires a guest_name.")

        guest_name = candidate.raw_value.strip()

        if not guest_name:
            return ValidationResult(
                issues=(
                    ValidationIssue(
                        code="empty_guest_name_given",
                        fields=(candidate.field,),
                        source=candidate,
                    ),
                ),
            )

        return ValidationResult(
            validated_candidates=(
                ValidatedCandidate(
                    field=candidate.field,
                    value=guest_name,
                    source=candidate,
                ),
            ),
        )

    def _validate_date(self, candidate: BookingCandidate, today: date) -> ValidationResult:
        if candidate.field not in ("arrival_date", "departure_date",):
            raise ValueError("Date validation requires a date.")
        
        try:
            if re.fullmatch(
                DATE_INPUT_PATTERN,
                candidate.raw_value,
            ) is None:
                raise ValueError("Date must be in dd.mm.yyyy format.")
            
            parsed_date = datetime.strptime(
                candidate.raw_value, 
                DATE_INPUT_FORMAT,
            ).date()

        except ValueError:
            return ValidationResult(
                issues=(
                    ValidationIssue(
                        code="invalid_date_format_given",
                        fields=(candidate.field,),
                        source=candidate,
                    ),
                ),
            )

        if parsed_date < today:
            return ValidationResult(
                issues=(
                    ValidationIssue(
                        code="date_given_in_the_past",
                        fields=(candidate.field,),
                        source=candidate,
                    ),
                ),
            )

        return ValidationResult(
            validated_candidates=(
                ValidatedCandidate(
                    field=candidate.field,
                    value=parsed_date,
                    source=candidate,
                ),
            ),
        )

    _NUMBER_WORDS = {
        "zero": 0,
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
    }

    def _validate_guest_count(self, candidate: BookingCandidate) -> ValidationResult:
        if candidate.field != "guest_count":
            raise ValueError("Guest-count validation requires a guest_count.")

        raw_guest_count = candidate.raw_value.strip().casefold()

        if raw_guest_count in self._NUMBER_WORDS:
            guest_count = self._NUMBER_WORDS[raw_guest_count]
        else: 
            try: 
                guest_count = int(raw_guest_count)
            except ValueError:
                return ValidationResult(
                    issues=(
                        ValidationIssue(
                            code="invalid_guest_count_format_given",
                            fields=(candidate.field,),
                            source=candidate,
                        ),
                    ),
                )

        if guest_count <= 0:
            return ValidationResult(
                issues=(
                    ValidationIssue(
                        code="guest_count_given_smaller_or_equal_zero",
                        fields=(candidate.field,),
                        source=candidate,
                    ),
                ),
            )

        return ValidationResult(
            validated_candidates=(
                ValidatedCandidate(
                    field=candidate.field,
                    value=guest_count,
                    source=candidate,
                ),
            ),
        )

    _SUITE_CATEGORY_ALIASES: dict[str, SuiteCategory] = {
        "standard": "standard_suite",
        "standard suite": "standard_suite",
        "family": "family_suite",
        "family suite": "family_suite",
        "honeymoon": "honeymoon_suite",
        "honeymoon suite": "honeymoon_suite",
    }

    def _validate_suite_category(self, candidate: BookingCandidate) -> ValidationResult:
        if candidate.field != "suite_category": 
            raise ValueError("Suite-category validation requires a suite_category.")

        normalised_value = " ".join(candidate.raw_value.casefold().split())

        if normalised_value in self._SUITE_CATEGORY_ALIASES:
            suite_category = self._SUITE_CATEGORY_ALIASES[normalised_value]
        else:
            return ValidationResult(
                issues=(
                    ValidationIssue(
                        code="invalid_suite_category_format_given",
                        fields=(candidate.field,),
                        source=candidate,
                    ),
                ),
            )

        return ValidationResult(
            validated_candidates=(
                ValidatedCandidate(
                    field=candidate.field,
                    value=suite_category,
                    source=candidate,
                ),
            ),
        )


    def _get_missing_fields(self, booking: BookingData) -> tuple[BookingField, ...]:
        missing_fields: list[BookingField] = []
        
        for step in COLLECTION_STEPS:
            for field_name in step:
                if getattr(booking, field_name) is None:
                    missing_fields.append(field_name)

        return tuple(missing_fields)

    def validate_booking(
            self,
            booking: BookingData,
            candidates: tuple[BookingCandidate, ...],
            today: date,
    ) -> BookingValidationResult:
        missing_fields = self._get_missing_fields(booking=booking)

        if not candidates:
            return BookingValidationResult(
                missing_fields=missing_fields,
            )

        # Type checking and transforming of the candidate values using the helper method
        candidate_valtidation_results = self._validate_candidates(candidates=candidates, today=today)

        accepted_candidates: list[ValidatedCandidate] = []
        confirmation_candidates: list[ValidatedCandidate] = []
        issues: list[ValidationIssue] = list(candidate_valtidation_results.issues)
        proposed_booking = copy(booking)
        blocked_fields: set[BookingField] = set()

        for candidate in candidate_valtidation_results.validated_candidates:
            setattr(proposed_booking, candidate.field, candidate.value)
            
        if(
            proposed_booking.arrival_date is not None
            and proposed_booking.departure_date is not None
            and proposed_booking.arrival_date >= proposed_booking.departure_date
        ):
            issues.append(
                ValidationIssue(
                    code="departure_not_after_arrival",
                    fields=("arrival_date", "departure_date",),
                )
            )
            blocked_fields.update(("arrival_date", "departure_date",))

        if(
            proposed_booking.guest_count is not None
            and proposed_booking.suite_category is not None
            and proposed_booking.guest_count > SUITE_CATALOGUE[proposed_booking.suite_category].max_guests
        ):
            issues.append(
                ValidationIssue(
                    code="suite_capacity_exceeded",
                    fields=("guest_count", "suite_category",),
                )
            )
            blocked_fields.update(("guest_count", "suite_category",))

        # Computation of all Bookingfields, that are validated for this turn
        validated_fields = {
            candidate.field
            for candidate in candidate_valtidation_results.validated_candidates
            if candidate.field not in blocked_fields
        }

        # Computation of all significant Pairs in the validated Fields of this turn
        pair_fields: set[BookingField] = set()

        if {"arrival_date", "departure_date"} <= validated_fields:
            pair_fields.update(("arrival_date", "departure_date"))

        if {"guest_count", "suite_category"} <= validated_fields:
            pair_fields.update(("guest_count", "suite_category"))

        for candidate in candidate_valtidation_results.validated_candidates:
            if candidate.field in blocked_fields:
                continue

            current_value = getattr(booking, candidate.field)

            if current_value == candidate.value:
                continue

            if current_value is not None:
                candidate = replace(
                    candidate,
                    is_replacement=True
                )

            # Check for the need of confirmation
            if (
                candidate.is_replacement
                or candidate.source.requires_confirmation
                or candidate.field in pair_fields
            ):
                confirmation_candidates.append(candidate)
            else:
                accepted_candidates.append(candidate)

        # Computation of missing fields after the newly accepted ones
        accepted_fields = {
            candidate.field
            for candidate in accepted_candidates
        }

        final_missing_fields = tuple(
            field_name
            for field_name in missing_fields
            if field_name not in accepted_fields
        )

        return BookingValidationResult(
            accepted_updates=tuple(accepted_candidates),
            confirmation_candidates=tuple(confirmation_candidates),
            missing_fields=final_missing_fields,
            issues=tuple(issues),
        )