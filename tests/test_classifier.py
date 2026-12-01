from hotel_booking_bot.classifier import ClassificationResult, ScriptedClassifier


classifier = ScriptedClassifier(
    predictions={
        "My name is Paul Hinrichs.": ClassificationResult(
            labels=("supply_guest_name",),
            scores={"supply_guest_name": 1.0},
        ),
        "There will be four of us. Which suite would fit?": ClassificationResult(
            labels=("supply_guest_count", "request_information_suite_category",),
            scores={
                "supply_guest_count": 1.0,
                "request_information_suite_category": 1.0,
            },
        ),
        "Yes.": ClassificationResult(
            labels=("confirm",),
            scores={"confirm": 1.0},
        ),
        "Uninterpretable test message": ClassificationResult(
            labels=(),
            scores={},
        ),
    }
)

result = classifier.predict(
    "There will be four of us. Which suite would fit?"
)

print(result.labels)
print(result.scores)



