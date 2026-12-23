from pathlib import Path
from io import BytesIO
import csv
import time
import requests
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "raw"

API = "https://api.inaturalist.org/v1/observations"

SPECIES = [
    ("Indian Peafowl", "Pavo cristatus", "known"),
    ("Common Myna", "Acridotheres tristis", "known"),
    ("Asian Koel", "Eudynamys scolopaceus", "known"),
    ("House Crow", "Corvus splendens", "known"),
    ("Rose-ringed Parakeet", "Psittacula krameri", "known"),
    ("White-throated Kingfisher", "Halcyon smyrnensis", "unknown"),
    ("Red-vented Bulbul", "Pycnonotus cafer", "unknown")
]

ALLOWED_LICENSES = {"cc0", "cc-by"}

# Small pilot collection
KNOWN_LIMIT = 100
UNKNOWN_LIMIT = 50
MAX_PAGES = 50

session = requests.Session()

session.headers.update({
    "User-Agent": "BioDiscoverAI-ResearchPrototype/1.0"
})

metadata_path = RAW / "metadata" / "image_manifest.csv"
metadata_path.parent.mkdir(parents=True, exist_ok=True)

FIELDS = [
    "observation_id",
    "photo_id",
    "species",
    "scientific_name",
    "category",
    "license",
    "attribution",
    "source_url",
    "photo_url",
    "file_path"
]


def collect_images():

    existing = {}

    if metadata_path.exists():
        with metadata_path.open(
            encoding="utf-8", newline=""
        ) as f:
            for row in csv.DictReader(f):
                existing[row["observation_id"]] = row

    seen_photos = {str(row["photo_id"]) for row in existing.values()}

    with metadata_path.open(
        "a", newline="", encoding="utf-8"
    ) as manifest:

        writer = csv.DictWriter(
            manifest, fieldnames=FIELDS
        )

        if manifest.tell() == 0:
            writer.writeheader()

        for common, scientific, category in SPECIES:

            limit = KNOWN_LIMIT if category == "known" else UNKNOWN_LIMIT
            print(f"\nCollecting: {common}")

            base = (
                RAW / "images"
                if category == "known"
                else RAW / "unknown" / "images"
            )

            folder = base / common.replace(" ", "_")
            folder.mkdir(parents=True, exist_ok=True)

            count = sum(
                row["species"] == common
                and (ROOT / row["file_path"]).is_file()
                for row in existing.values()
            )

            if count >= limit:
                print("Target already reached")
                continue

            for page in range(1, MAX_PAGES + 1):
                if count >= limit:
                    break
                response = session.get(
                    API,
                    params={
                        "taxon_name": scientific,
                        "quality_grade": "research",
                        "photo_license": "cc0,cc-by",
                        "photos": "true",
                        "per_page": 100,
                        "page": page,
                        "order_by": "id",
                        "order": "desc"
                    },
                    timeout=30
                )

                time.sleep(1.2)
                response.raise_for_status()

                observations = response.json()["results"]
                if not observations:
                    break

                for obs in tqdm(observations):

                    if count >= limit:
                        break

                    obs_id = str(obs["id"])

                    if obs_id in existing:
                        continue

                    if obs.get("taxon", {}).get("name") != scientific:
                        continue

                    for photo in obs.get("photos", []):

                        license_code = photo.get("license_code")

                        if str(photo.get("id")) in seen_photos:
                            continue
                        if license_code not in ALLOWED_LICENSES:
                            continue

                        url = photo.get("url") or ""

                        if not url.startswith(
                            "https://inaturalist-open-data.s3.amazonaws.com/"
                        ):
                            continue

                        url = url.replace(
                            "/square.", "/medium."
                        )

                        path = folder / f"{obs_id}.jpg"

                        try:
                            time.sleep(1.2)

                            image_response = session.get(
                                url, timeout=30
                            )

                            image_response.raise_for_status()

                            with Image.open(
                                BytesIO(image_response.content)
                            ) as image:
                                image.convert("RGB").save(
                                    path, quality=95
                                )

                            row = {
                                "observation_id": obs_id,
                                "photo_id": photo["id"],
                                "species": common,
                                "scientific_name": scientific,
                                "category": category,
                                "license": license_code,
                                "attribution": photo.get(
                                    "attribution", ""
                                ),
                                "source_url": (
                                    "https://www.inaturalist.org/"
                                    f"observations/{obs_id}"
                                ),
                                "photo_url": url,
                                "file_path": str(
                                    path.relative_to(ROOT)
                                )
                            }

                            writer.writerow(row)
                            manifest.flush()

                            existing[obs_id] = row
                            seen_photos.add(str(photo["id"]))
                            count += 1
                            break

                        except requests.HTTPError as error:
                            if error.response.status_code == 429:
                                raise

                            print(f"Download failed: {error}")

                        except Exception as error:
                            print(f"Skipped image: {error}")

            print(f"{common}: {count} images")

    print("\nImage collection finished!")
    print(f"Metadata saved: {metadata_path}")


if __name__ == "__main__":
    collect_images()
