
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.services.ghost_bias_service import (
    prepare_bias_datasets
)

if __name__ == "__main__":

    result = prepare_bias_datasets()

    print("=" * 50)
    print("GHOST POPULATION - BIAS FEATURES")
    print("=" * 50)

    print(json.dumps(result, indent=4))

    print("\nBias feature preparation completed.")
