# Settings: override with e.g. `make tune KAPPA=4 Q=0.5 FLAGS=--no-calibration`
KAPPA ?= 2
Q ?= 0.5
FLAGS ?=
SEEDS ?= 42 1 2
STEPS ?= 400000
EXP = python -m overbooking.experiment

.PHONY: install score tune train report run main ablation sensitivity summary all test

install:
	pip install -r requirements-dev.txt

# Cancellation probabilities for the validation + test bookings, from the Hotel-Booking-Demand API
# (needs it running: `make serve` there). Resumable; takes several minutes the first time.
score:
	python -m overbooking.scoring

tune:
	$(EXP) tune --kappa $(KAPPA) --capacity-quantile $(Q) $(FLAGS)

train:
	$(EXP) train --kappa $(KAPPA) --capacity-quantile $(Q) --seeds $(SEEDS) --steps $(STEPS) $(FLAGS)

report:
	$(EXP) report --kappa $(KAPPA) --capacity-quantile $(Q) $(FLAGS)

run: tune train report

main:
	$(MAKE) run
ablation:
	$(MAKE) run FLAGS=--no-calibration
sensitivity:
	$(MAKE) run KAPPA=1 SEEDS=42
	$(MAKE) run KAPPA=4 SEEDS=42

summary:
	python -m overbooking.summary

all: main ablation sensitivity summary

test:
	pytest -q
