"""Impor konsisten untuk pytest dari folder mana pun."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
