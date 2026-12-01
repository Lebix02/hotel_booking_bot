# src/hotel_booking_bot/app.py
# author: paul hinrichs

from datetime import date
from typing import Callable

from hotel_booking_bot.classifier import ClassificationResult, ScriptedClassifier, UnregisteredMessageError, SetFitClassifier
from hotel_booking_bot.dialogue import ConversationManager, TurnResult
from hotel_booking_bot.extraction import RuleBasedExtractor
from hotel_booking_bot.validation import RuleBasedValidator

def _result(*labels: str) -> ClassificationResult:
    return ClassificationResult(
        labels=labels,
        scores={
            label: 1.0 for label in labels
        }
    )

def build_scripted_classifier() -> ScriptedClassifier:
    return ScriptedClassifier(
        predictions={
            "yes": _result("confirm"),
            "no": _result("deny"),
            "cancel": _result("cancel_conversation"),
            "restart": _result("restart_conversation"),
            "no thanks": _result("out_of_scope"),
            "my name is Paul Hinrichs": _result("supply_guest_name"),
            "family suite please": _result("supply_suite_category"),
            "we will be four guests": _result("supply_guest_count"),
            "I will stay from the 01.01.2027 until the 03.01.2027.": _result("supply_arrival_date", "supply_departure_date"),
            "which suites do you offer": _result("request_information_suite_category"),
            "3": _result("supply_guest_count"),
        },
    )

def build_manager(today_provider: Callable[[], date] = date.today) -> ConversationManager:
    return ConversationManager(
        classifier=build_scripted_classifier(),
        extractor=RuleBasedExtractor(),
        validator=RuleBasedValidator(),
        today_provider=today_provider,
    )

def _print_turn(turn: TurnResult) -> None:
    if turn.clear_history:
        print("--- history cleared ---")
    print(f"InnSider: {turn.response}")

def run_script(inputs: list[str]) -> list[TurnResult]:
    manager = build_manager(today_provider=lambda: date(2026, 11, 20))
    turn = manager.start()
    turns = [turn]
    _print_turn(turn)

    for text in inputs:
        print(f"You: {text}")
        turn = manager.handle_response(text, turn.session)
        turns.append(turn)
        _print_turn(turn)
    return turns

def run_console() -> None:
    #classifier = build_scripted_classifier()
    classifier = SetFitClassifier(threshold=0.4)
    manager = ConversationManager(
        classifier=classifier,
        extractor=RuleBasedExtractor(),
        validator=RuleBasedValidator(),
    )
    #print("Scripted classifier: only these exact message are understood:")
    #for message in classifier.known_messages():
    #    print(f" - {message}")
    

    turn = manager.start()
    _print_turn(turn)

    while turn.session.active:
        text = input("You: ").strip()
        if text.casefold() in {":q", ":quit"}:
            break
        try:
            turn = manager.handle_response(text, turn.session)
        except UnregisteredMessageError:
            print("InnSider: Message not registered.")
            continue
        _print_turn(turn)


if __name__ == "__main__":
    run_console()