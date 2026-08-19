"""
Thin wrapper that reproduces the final submission from scratch.
Equivalent to running train_model.py, kept separate so the "train" and
"predict" steps are clearly split, as in a real ML project.

Usage:
    python src/predict.py
"""
from train_model import main

if __name__ == "__main__":
    main()
