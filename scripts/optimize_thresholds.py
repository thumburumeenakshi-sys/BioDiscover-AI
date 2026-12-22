
from pathlib import Path
import sys
import json


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "backend")
)


from services.threshold_service import (
    optimize_all_thresholds
)


if __name__ == "__main__":

    print("=" * 60)

    print("BIODISCOVER AI - THRESHOLD OPTIMIZATION")

    print("=" * 60)

    results = optimize_all_thresholds()

    for modality in ["image", "audio"]:

        print(
            f"\n{modality.upper()} "
            "THRESHOLD OPTIMIZATION SUMMARY"
        )

        print(
            json.dumps(
                results[modality],
                indent=4
            )
        )

    print("\nThreshold optimization completed.")

    print(
        "Candidate configurations saved "
        "in backend/storage/models/v2"
    )
