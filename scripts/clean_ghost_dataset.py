
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from backend.services.ghost_data_service import (
    clean_ghost_data
)

if __name__ == "__main__":

    result = clean_ghost_data()

    print("\n" + "=" * 50)
    print("GHOST POPULATION - CLEANING COMPLETED")
    print("=" * 50)

    print(json.dumps(result, indent=4))

    print("\nAll cleaned datasets saved successfully.")
