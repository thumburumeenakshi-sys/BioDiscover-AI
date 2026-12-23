from pathlib import Path
from urllib.parse import urlparse
import os
import csv
import time

import requests
import soundfile as sf
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "raw"

load_dotenv(ROOT / "backend" / ".env")

API_KEY = os.getenv("XENO_CANTO_API_KEY")
API_URL = "https://xeno-canto.org/api/3/recordings"

if not API_KEY:
    raise SystemExit("API key missing. Check backend/.env")

KNOWN_LIMIT = 100
UNKNOWN_LIMIT = 50

SPECIES = [
    ("Indian Peafowl", "Pavo cristatus", "known"),
    ("Common Myna", "Acridotheres tristis", "known"),
    ("Asian Koel", "Eudynamys scolopaceus", "known"),
    ("House Crow", "Corvus splendens", "known"),
    ("Rose-ringed Parakeet", "Psittacula krameri", "known"),
    ("White-throated Kingfisher", "Halcyon smyrnensis", "unknown"),
    ("Red-vented Bulbul", "Pycnonotus cafer", "unknown")
]

MANIFEST = RAW / "metadata" / "audio_manifest.csv"
MANIFEST.parent.mkdir(parents=True, exist_ok=True)

FIELDS = [
    "recording_id",
    "species",
    "scientific_name",
    "category",
    "recordist",
    "country",
    "quality",
    "sound_type",
    "duration_seconds",
    "sample_rate",
    "license",
    "source_url",
    "file_path"
]

session = requests.Session()
session.headers.update({
    "User-Agent": "BioDiscoverAI-ResearchPrototype/1.0"
})

def allowed_license(url):
    url = url.lower().strip()

    allowed = [
        "creativecommons.org/licenses/by/",
        "creativecommons.org/licenses/by-sa/",
        "creativecommons.org/licenses/by-nc/",
        "creativecommons.org/licenses/by-nc-sa/",
        "creativecommons.org/publicdomain/zero/"
    ]

    return any(license_type in url for license_type in allowed)


def collect_audio():

    existing = {}

    if MANIFEST.exists():
        with MANIFEST.open(
            encoding="utf-8", newline=""
        ) as f:
            for row in csv.DictReader(f):
                existing[row["recording_id"]] = row

    with MANIFEST.open(
        "a", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(f, fieldnames=FIELDS)

        if f.tell() == 0:
            writer.writeheader()

        for common, scientific, category in SPECIES:

            limit = KNOWN_LIMIT if category == "known" else UNKNOWN_LIMIT
            print(f"\nCollecting: {common}")

            base = (
                RAW / "audio"
                if category == "known"
                else RAW / "unknown" / "audio"
            )

            folder = base / common.replace(" ", "_")
            folder.mkdir(parents=True, exist_ok=True)

            count = sum(
                row["species"] == common
                and (ROOT / row["file_path"]).is_file()
                for row in existing.values()
            )

            page = 1

            while count < limit and page <= 50:

                try:
                    response = session.get(
                        API_URL,
                        params={
                            "query": f'sp:"{scientific}"',
                            "key": API_KEY,
                            "page": page
                        },
                        timeout=30
                    )
                except requests.RequestException:
                    raise SystemExit("API connection failed.")

                if response.status_code != 200:
                    raise SystemExit(
                        f"API error: {response.status_code}"
                    )

                data = response.json()
                recordings = data.get("recordings", [])

                if not recordings:
                    break

                for rec in recordings:

                    if count >= limit:
                        break

                    rec_id = str(rec.get("id", ""))

                    if not rec_id.isdigit():
                        continue

                    if rec_id in existing:
                        continue

                    name = (
                        f"{rec.get('gen', '')} "
                        f"{rec.get('sp', '')}"
                    )

                    if name.lower() != scientific.lower():
                        continue

                    license_url = rec.get("lic") or ""

                    if not allowed_license(license_url):
                        continue

                    if rec.get("q") not in {"A", "B", "C","D"}:
                        continue

                    url = rec.get("file") or ""

                    if url.startswith("//"):
                        url = "https:" + url

                    parsed = urlparse(url)

                    if (
                        parsed.scheme != "https"
                        or parsed.hostname not in {
                            "xeno-canto.org",
                            "www.xeno-canto.org"
                        }
                    ):
                        continue

                    temp = folder / f"XC{rec_id}.tmp"

                    try:
                        time.sleep(1.5)

                        with session.get(
                            url, timeout=60, stream=True
                        ) as audio:

                            if audio.status_code == 429:
                                raise SystemExit(
                                    "Rate limit reached. Retry later."
                                )

                            audio.raise_for_status()

                            size = 0

                            with temp.open("wb") as output:
                                for chunk in audio.iter_content(
                                    chunk_size=65536
                                ):
                                    size += len(chunk)

                                    if size > 30 * 1024 * 1024:
                                        raise ValueError(
                                            "Recording too large"
                                        )

                                    output.write(chunk)

                        info = sf.info(str(temp))

                        extensions = {
                            "MP3": ".mp3",
                            "MPEG": ".mp3",
                            "WAV": ".wav",
                            "FLAC": ".flac",
                            "OGG": ".ogg"
                        }

                        extension = extensions.get(info.format)

                        if not extension or info.duration < 2:
                            raise ValueError("Unsupported audio")

                        path = folder / f"XC{rec_id}{extension}"
                        temp.replace(path)

                        row = {
                            "recording_id": rec_id,
                            "species": common,
                            "scientific_name": scientific,
                            "category": category,
                            "recordist": rec.get("rec", ""),
                            "country": rec.get("cnt", ""),
                            "quality": rec.get("q", ""),
                            "sound_type": rec.get("type", ""),
                            "duration_seconds": round(
                                info.duration, 2
                            ),
                            "sample_rate": info.samplerate,
                            "license": license_url,
                            "source_url": (
                                f"https://xeno-canto.org/{rec_id}"
                            ),
                            "file_path": str(
                                path.relative_to(ROOT)
                            )
                        }

                        writer.writerow(row)
                        f.flush()

                        existing[rec_id] = row
                        count += 1

                        print(
                            f"Downloaded XC{rec_id} "
                            f"({count}/{limit})"
                        )

                    except Exception as error:
                        print(f"Skipped XC{rec_id}: {type(error).__name__}")

                    finally:
                        temp.unlink(missing_ok=True)

                if page >= int(data.get("numPages", 1)):
                    break

                page += 1
                time.sleep(1.5)

            print(f"{common}: {count}/{limit} recordings")

    print("\nAudio collection finished!")
    print(f"Metadata saved: {MANIFEST}")


if __name__ == "__main__":
    collect_audio()
