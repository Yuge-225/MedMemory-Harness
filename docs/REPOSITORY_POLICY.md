# Repository and Data Policy

This repository contains research code and synthetic examples. Do not commit:

- API keys, SSH private keys, access tokens, or `.env` files
- Runtime session data under `data/`
- Generated benchmark results under `results/` unless explicitly curated and de-identified
- Model weights under `models/`
- Raw WAV files under `test_data/`
- Patient or participant identifiers

The default `.gitignore` enforces these exclusions. Before publishing a result artifact, verify its provenance, licensing, and de-identification status.

The software is a research prototype and is not intended for patient care or clinical decision-making.
