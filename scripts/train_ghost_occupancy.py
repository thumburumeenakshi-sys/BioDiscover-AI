
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.services.ghost_occupancy_service import (
    train_ghost_occupancy
)

if __name__ == "__main__":

    print("=" * 55)
    print("GHOST POPULATION - OCCUPANCY AI TRAINING")
    print("=" * 55)

    result = train_ghost_occupancy()

    print(json.dumps(result, indent=4))

    print("\nOCCUPANCY AI TRAINING COMPLETED")
