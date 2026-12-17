# src/hotel_booking_bot/extraction.py
# author: paul hinrichs

from dataclasses import dataclass
from typing import Protocol, Literal
import unicodedata
import re

from hotel_booking_bot.config import BookingField, PredictedLabels
from hotel_booking_bot.state import RequestedFields


@dataclass(frozen=True)
class BookingCandidate:
    field: BookingField | None
    raw_value: str
    source_text: str
    requires_confirmation: bool = False

@dataclass(frozen=True)
class ExtractionIssue:
    code: str
    source_text: str
    field: BookingField | None = None

type ControlAction = Literal["cancel", "restart"]
type ConfirmationResponse = Literal["confirm", "deny"]

@dataclass(frozen=True)
class ExtractionResult:
    candidates: tuple[BookingCandidate, ...] = ()
    issues: tuple[ExtractionIssue, ...] = ()

class BookingExtractor(Protocol):

    def extract(
            self,
            text: str,
            labels: PredictedLabels,
            requested_fields: RequestedFields = (),
    ) -> ExtractionResult:

        ...

class RuleBasedExtractor:
    
    def extract(
            self,
            text: str,
            labels: PredictedLabels,
            requested_fields: RequestedFields = (),
    ) -> ExtractionResult:

        requested_fields = requested_fields or ()
    
        if not isinstance(text, str):
            raise TypeError("Extractor input must be str.")

        has_label = bool(labels)
        context_fields = () if has_label else requested_fields

        candidates: list[BookingCandidate] = []
        issues: list[ExtractionIssue] = []

        if (
            "supply_guest_name" in labels
            or "guest_name" in context_fields
        ):
            name_result = self._extract_guest_name(
                text=text,
                requested_fields=requested_fields,
            )
            candidates.extend(name_result.candidates)
            issues.extend(name_result.issues)

        if (
            "supply_guest_count" in labels
            or "guest_count" in context_fields
        ):
            count_result = self._extract_guest_count(text)
            candidates.extend(count_result.candidates)
            issues.extend(count_result.issues)

        if (
            "supply_suite_category" in labels
            or "suite_category" in context_fields
        ):
                    suite_result = self._extract_suite_category(text)
                    candidates.extend(suite_result.candidates)
                    issues.extend(suite_result.issues)     

        if (
            "supply_arrival_date" in labels
            or "supply_departure_date" in labels
            or "arrival_date" in context_fields
            or "departure_date" in context_fields
        ):
            date_result = self._extract_date(
                text=text,
                labels=labels,
                requested_fields=requested_fields,
            )

            candidates.extend(date_result.candidates)
            issues.extend(date_result.issues)

    
        return ExtractionResult(
            candidates=tuple(candidates),
            issues=tuple(issues),
        )


    _GUEST_COUNT_PATTERN = re.compile(
        r"(?<![\w.,/+-])"
        r"(?P<value>"
        r"[+-]?[0-9]+"
        r"|zero|one|two|three|four|five|six|seven|eight|nine|ten"
        r")"
        r"(?![\w+-]|[.,/][0-9])",
        flags=re.IGNORECASE,
    )        

    def _extract_guest_count(
            self,
            text: str,
    ) -> ExtractionResult:
        """Extract one number from a guest count labelled message."""
        
        matches = tuple(self._GUEST_COUNT_PATTERN.finditer(text))
        
        if not matches:
            return ExtractionResult(
                issues=(
                    ExtractionIssue(
                        code="guest_count_not_found",
                        source_text=text,
                        field="guest_count"
                    ),
                ),
            )

        if len(matches) > 1:
            return ExtractionResult(
                issues=(
                    ExtractionIssue(
                        code="ambiguous_guest_count",
                        source_text=text,
                        field="guest_count",
                    ),
                ),
            )
        
        return ExtractionResult(
            candidates=(
                BookingCandidate(
                    field="guest_count",
                    raw_value=matches[0].group("value"),
                    source_text=text,
                ),
            ),
        )

    _SUITE_CATEGORY_PATTERN = re.compile(
        r"(?<!\w)"
        r"(?P<value>"
        r"(?:standard|family|honeymoon)"
        r"(?:[ ]+suite)?"
        r")"
        r"(?!\w)",
        flags=re.IGNORECASE,
    )

    def _extract_suite_category(
            self,
            text: str,
        ) -> ExtractionResult:
        """Extract one suite category from a suite suplly labelled message."""

        matches = tuple(self._SUITE_CATEGORY_PATTERN.finditer(text))

        if not matches:
            return ExtractionResult(
                issues=(
                    ExtractionIssue(
                        code="suite_category_not_found",
                        source_text=text,
                        field="suite_category",
                    ),
                ),
            )

        if len(matches) > 1:
            return ExtractionResult(
                issues=(
                    ExtractionIssue(
                        code="ambiguous_suite_category",
                        source_text=text,
                        field="suite_category",
                    ),
                ),
            )

        return ExtractionResult(
            candidates=(
                BookingCandidate(
                    field="suite_category",
                    raw_value=matches[0].group("value"),
                    source_text=text,
                ),
            ),
        )

    _DATE_PATTERN = re.compile(
        r"(?<![\w./+-])"
        r"(?P<value>[0-9]{2}\.[0-9]{2}\.[0-9]{4})"
        r"(?![\w/+-]|\.[0-9])"
    )
    _LETTER_PATTERN = re.compile(r"[^\W\d_]")

    @classmethod
    def _is_plain_date_answer(
            cls,
            text: str,
            matches: tuple[re.Match[str], ...],
            requested_fields: RequestedFields,
    ) -> bool:
        open_dates = [
            f for f in requested_fields
            if f in ("arrival_date", "departure_date")
        ]
        if len(matches) != 1 or len(open_dates) != 1:
            return False
        remainder = text[:matches[0].start()] + text[matches[0].end():]
        return cls._LETTER_PATTERN.search(remainder) is None

    def _extract_date(
            self,
            text: str,
            labels: PredictedLabels,
            requested_fields: RequestedFields,
    ) -> ExtractionResult:
        """Extract dates for the supllied arrival/departure labels."""

        matches = tuple(self._DATE_PATTERN.finditer(text))
        plain_answer = self._is_plain_date_answer(text, matches, requested_fields)

        labelled_arrival = "supply_arrival_date" in labels
        labelled_departure = "supply_departure_date" in labels
        
        if (labelled_arrival or labelled_departure) and not plain_answer:
            arrival_supplied = labelled_arrival
            departure_supplied = labelled_departure
        else:
            arrival_supplied = "arrival_date" in requested_fields
            departure_supplied = "departure_date" in requested_fields
        
        both_supplied = arrival_supplied and departure_supplied

        field: BookingField | None

        if both_supplied:
            field = None
        elif arrival_supplied:
            field = "arrival_date"
        else: 
            field = "departure_date"

        if not matches:
            return ExtractionResult(
                issues=(
                    ExtractionIssue(
                        code="date_not_found",
                        source_text=text,
                        field=field,
                    ),
                ),
            )

        expected_count = 2 if both_supplied else 1

        if len(matches) != expected_count:
            return ExtractionResult(
                issues=(
                    ExtractionIssue(
                        code=(
                            "unexpected_date_pair_count"
                            if both_supplied
                            else "abiguous_date"
                        ),
                        source_text=text,
                        field=field,
                    ),
                ),
            )

        if both_supplied:
            return ExtractionResult(
                candidates=(
                    BookingCandidate(
                        field="arrival_date",
                        raw_value=matches[0].group("value"),
                        source_text=text,
                        requires_confirmation=True,
                    ),
                    BookingCandidate(
                        field="departure_date",
                        raw_value=matches[1].group("value"),
                        source_text=text,
                        requires_confirmation=True,
                    ),
                ),
            )

        return ExtractionResult(
            candidates=(
                BookingCandidate(
                    field=field,
                    raw_value=matches[0].group("value"),
                    source_text=text,
                ),
            ),
        )


    _NAME_PART_PATTERN = (
        r"[^\W\d_]+(?:[-'`][^\W\d_]+)*"
    )
    
    _NAME_PATTERN = (
        rf"{_NAME_PART_PATTERN}"
        rf"(?:[ ]+{_NAME_PART_PATTERN})*"
    )
    
    _NAME_INTRODUCTION_PATTERN = re.compile(
        r"\b(?:"
        r"my[ ]+name[ ]+is"
        r"|(?:the[ ]+)?booking[ ]+is[ ]+under[ ]+the[ ]+name"
        r"|(?:the[ ]+)?booking[ ]+name[ ]+is"
        r"|under[ ]+the[ ]+name"
        r")\b[ ]*",
        flags=re.IGNORECASE,
    )
    
    _NAME_END_PATTERN = re.compile(
        r"[,;\r\n]"
        r"|[ ]+(?:and|but)[ ]+(?:i|we|my|our|the|there)\b",
        flags=re.IGNORECASE,
    )

    @staticmethod
    def _is_plausible_name(text: str) -> bool:
        """Check supported name characters without claiming identity validity."""

        if not text:
            return False

        if not text[0].isalpha():
            return False

        if not (
            text[-1].isalpha()
            or unicodedata.category(text[-1]).startswith("M")
        ): 
            return False

        return all(
            character.isalpha()
            or unicodedata.category(character).startswith("M")
            or character in " -'´"
            for character in text
        )

    
    def _extract_guest_name(
            self,
            text: str,
            requested_fields: RequestedFields = None,
    ) -> ExtractionResult:
        """Extract one plausible guest name for later confirmation."""

        
        introductions = tuple(
            self._NAME_INTRODUCTION_PATTERN.finditer(text)
        )

        if len(introductions) > 1:
            return ExtractionResult(
                issues=(
                    ExtractionIssue(
                        code="ambiguous_guest_name",
                        source_text=text,
                        field="guest_name",
                    ),
                ),
            )

        if introductions:
            introduction = introductions[0]

            boundary = self._NAME_END_PATTERN.search(
                text,
                introduction.end(),
            )

            name_end = boundary.start() if boundary else len(text)

            name_text = text[introduction.end():name_end].strip()

            name_text = name_text.rstrip(".!?").rstrip()

        elif requested_fields == ("guest_name",):
            name_text = text.strip().rstrip(".!?)").rstrip()

        else:
            return ExtractionResult(
                issues=(
                    ExtractionIssue(
                        code="guest_name_boundaries_unclear",
                        source_text=text,
                        field="guest_name",
                    ),
                ),
            )

        if not self._is_plausible_name(name_text):
            return ExtractionResult(
                issues=(
                    ExtractionIssue(
                        code="guest_name_not_resolved",
                        source_text=text,
                        field="guest_name",
                    ),
                ),
            )

        return ExtractionResult(
            candidates=(
                BookingCandidate(
                    field="guest_name",
                    raw_value=name_text,
                    source_text=text,
                    requires_confirmation=True,
                ),
            ),
        )

