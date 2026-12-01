# Hotel Booking Bot (InnSider)

Console-baseed dialogue system for simulated hotel suite bookings. The system combines:

- a **SetFit** multilabel intent classifier with 15 labels
- a **rule-based extraction** and **validator** for booking slots
- a **conversation manager** that controls the dialogue flow

Developed as part of the master's course *Project: AI Use Case*

## Requirements

- Python 3.12 or newer
- A trained model in 'models/setfit_v1/'
- Roughly 2 GB disk space for PyTorch and the transformer dependencies

## Installation 

```bash 
pip install -e .
```

## Running the application

```bash
python -m hotel_booking_bot.app
```