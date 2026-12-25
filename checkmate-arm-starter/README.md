# Checkmate Arm

    python3.12 -m venv .venv && source .venv/bin/activate
    pip install -e ".[dev]"
    pytest
    sudo apt install stockfish      # macOS: brew install stockfish
    python play_fake.py

`checkmate/contracts.py` holds the interfaces every part shares.
