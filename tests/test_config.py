from hotel_booking_bot.config import CLASSIFIER_LABELS

EXPECTED_LABELS = (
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
)

def test_label_catalogue_is_frozen():
    assert CLASSIFIER_LABELS == EXPECTED_LABELS
    assert len(set(CLASSIFIER_LABELS)) == len(set(EXPECTED_LABELS)) == 15