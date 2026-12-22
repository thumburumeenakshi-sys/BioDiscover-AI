
from pathlib import Path

import sys
import json


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "backend")
)


from services.adaptive_database import (
    initialize_database,
    get_database_summary
)


if __name__ == "__main__":

    print("=" * 60)

    print("BIODISCOVER AI - ADAPTIVE AI ENGINE")

    print("=" * 60)

    result = initialize_database()

    print(json.dumps(result, indent=4))

    print("\nDATABASE SUMMARY")

    print(
        json.dumps(
            get_database_summary(),
            indent=4
        )
    )

    print("\nAdaptive AI initialization completed.")
