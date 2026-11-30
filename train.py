#!/usr/bin/env python3
"""Convenience entry point for the full DemandCast training pipeline.

Loads the raw demand history, builds features, trains and compares
baseline + ML forecasting models, selects the best by sMAPE, and persists
the model artifact + evaluation report.

Usage:
    python train.py
"""

from src.train import main

if __name__ == "__main__":
    main()
