
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.services.ghost_audit_service import (
    optimize_field_verification
)

if __name__ == "__main__":

    print("=" * 55)
    print("GHOST POPULATION - FIELD VERIFICATION AI")
    print("=" * 55)

    result = optimize_field_verification()

    print(json.dumps(result, indent=4))

    print("\nFIELD VERIFICATION OPTIMIZATION COMPLETED")
