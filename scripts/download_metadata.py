
from pathlib import Path
import time
import requests
import pandas as pd

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "datasets" / "raw" / "metadata"

OUTPUT.mkdir(parents=True, exist_ok=True)

API = "https://api.gbif.org/v1/occurrence/search"
MATCH_API = "https://api.gbif.org/v1/species/match"

SPECIES = [
    "Pavo cristatus",
    "Acridotheres tristis",
    "Eudynamys scolopaceus",
    "Corvus splendens",
    "Psittacula krameri"
]

LIMIT = 100

def allowed_license(value):
    value = str(value or "").lower().strip()

    allowed = [
        "creativecommons.org/publicdomain/zero/",
        "creativecommons.org/licenses/by/",
        "creativecommons.org/licenses/by-nc/"
    ]

    return any(item in value for item in allowed) or value in {
        "cc0_1_0",
        "cc_by_4_0",
        "cc_by_nc_4_0"
    }

path = OUTPUT / "ecological_metadata.csv"

records = (
    pd.read_csv(path).to_dict("records")
    if path.exists()
    else []
)

seen = {str(row["gbif_id"]) for row in records}

session = requests.Session()

retry = Retry(
    total=5,
    connect=5,
    read=5,
    backoff_factor=2,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"]
)

session.mount(
    "https://",
    HTTPAdapter(max_retries=retry)
)

session.headers.update({
    "User-Agent": "BioDiscoverAI-ResearchPrototype/1.0"
})


def fetch(url, params):

    response = session.get(
        url,
        params=params,
        timeout=(20, 60)
    )

    response.raise_for_status()

    return response.json()


for species in SPECIES:

    print(f"\nCollecting: {species}")

    count = sum(
        row["species"] == species
        for row in records
    )

    if count >= LIMIT:
        print("Already completed")
        continue

    try:

        taxon = fetch(
            MATCH_API,
            {"name": species}
        )

        taxon_key = taxon.get("usageKey")

        if (
            not taxon_key
            or taxon.get("matchType") != "EXACT"
            or taxon.get("rank") != "SPECIES"
        ):
            print("Exact species match not found")
            continue

        print(f"Taxon key: {taxon_key}")

        offset = 0

        while count < LIMIT and offset < 2000:

            data = fetch(
                API,
                {
                    "taxonKey": taxon_key,
                    "country": "IN",
                    "hasCoordinate": "true",
                    "hasGeospatialIssue": "false",
                    "occurrenceStatus": "PRESENT",
                    "limit": 100,
                    "offset": offset
                }
            )

            results = data.get("results", [])

            print(
                f"API returned {len(results)} records"
            )

            if not results:
                break

            skipped_license = 0

            for item in results:

                if count >= LIMIT:
                    break

                gbif_id = item.get("key")

                if gbif_id is None:
                    continue

                if str(gbif_id) in seen:
                    continue

                if item.get("speciesKey") != taxon_key:
                    continue

                license_name = item.get("license", "")

                if not allowed_license(license_name):
                    skipped_license += 1
                    continue

                records.append({
                    "gbif_id": gbif_id,
                    "species": species,
                    "latitude": item.get(
                        "decimalLatitude"
                    ),
                    "longitude": item.get(
                        "decimalLongitude"
                    ),
                    "country": item.get("country"),
                    "state": item.get("stateProvince"),
                    "habitat": item.get("habitat"),
                    "year": item.get("year"),
                    "month": item.get("month"),
                    "event_date": item.get("eventDate"),
                    "basis_of_record": item.get(
                        "basisOfRecord"
                    ),
                    "coordinate_uncertainty": item.get(
                        "coordinateUncertaintyInMeters"
                    ),
                    "dataset_key": item.get("datasetKey"),
                    "recorded_by": item.get("recordedBy"),
                    "rights_holder": item.get("rightsHolder"),
                    "license": license_name,
                    "source_url": (
                        f"https://www.gbif.org/"
                        f"occurrence/{gbif_id}"
                    )
                })

                seen.add(str(gbif_id))
                count += 1

            print(
                f"Skipped by licence: {skipped_license}"
            )

            if records:
                pd.DataFrame(records).to_csv(
                    path, index=False
                )

            print(f"Progress: {count}/{LIMIT}")

            if data.get("endOfRecords"):
                break

            offset += 100
            time.sleep(2)

    except requests.RequestException as error:

        print(f"Connection failed: {error}")
        print("Continuing with next species...")

    print(f"Collected: {count}/{LIMIT}")


df = pd.DataFrame(records)

if df.empty:
    raise SystemExit(
        "No records collected. Check API diagnostics."
    )

df.to_csv(path, index=False)

print("\nMetadata collection finished!")
print(df.groupby("species").size())

print(f"\nTotal records: {len(df)}")
print(f"Saved to: {path}")
