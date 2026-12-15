# Handoff: soc-alert-triage

## Goal
SOC alert triage: classify Microsoft GUIDE incidents (TruePositive / BenignPositive / FalsePositive) and decide whether to escalate, with drift monitoring and a deployed API.

## State (2026-12-15)
Done: data pipeline, incident-level features, time-based split, LightGBM vs baselines, cost-aware decisions, FastAPI service, Docker image, drift monitoring with simulated-shift demo, CI, 42 tests, README.
Deployed: Docker image on Docker Hub (shrey180304/soc-triage:v1), running on Render free tier.
Not done: AWS deployment (dropped, needs a card and the free account expires after 6 months).

## Key results (full data, 730,778 incidents)
Test macro-F1: LightGBM 0.788, logreg 0.754, majority 0.215.
Min-cost decision cost 1.012 vs 1.603 for escalate-all (37% saving under illustrative costs).

## Files
src/soc_triage/ (package), scripts/ (convert, build_features, train, evaluate, ablate, call_api, run_drift_check, simulate_drift), configs/drift.yaml, tests/, Dockerfile, Makefile.

## Recent changes
Calendar features (start_dow, start_is_weekend, start_hour) are shown in the drift report but excluded from the retrain decision, because short windows cover different weekdays.

## Known issues
Prediction drift is already in warn (PSI 0.199) on the held-out test set.
Render free tier sleeps when idle, so the first request takes about a minute.
Hugging Face Docker Spaces need a paid plan, so they were not used.
artifacts/ is git-ignored, so the model is baked into the Docker image, not the repo.

## Next
Project 2 (ride-demand pipeline), only when decided.
