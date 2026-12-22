
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.services.ghost_trend_service import (
    analyze_ghost_trends
)

if __name__ == "__main__":

    print("=" * 55)
    print("GHOST POPULATION - ECOLOGICAL INTELLIGENCE")
    print("=" * 55)

    result = analyze_ghost_trends()

    print(json.dumps(result, indent=4))

    print("\nECOLOGICAL TREND ANALYSIS COMPLETED")
