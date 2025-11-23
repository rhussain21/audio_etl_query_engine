#!/bin/bash
set -e  # stop on first error

# Path to Conda
CONDA_BASE="/opt/homebrew/anaconda3"

# Make sure conda is available in this shell
source "$CONDA_BASE/etc/profile.d/conda.sh"

# Activate your Python 3.10 env
echo "🔹 Activating conda environment: whisper-310"
conda activate whisper-310

# Install dependencies
echo "🔹 Installing dependencies from requirements.txt"
pip install -r requirements.txt

# Run your main script
echo "🔹 Running main.py"
python main.py

