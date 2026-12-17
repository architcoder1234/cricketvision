"""Download a small, license-checked Wikimedia Commons starter set."""

import csv
import html
import json
import re
import tempfile
import time
from datetime import date
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from PIL import Image, UnidentifiedImageError


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
MANIFEST = ROOT / "dataset_manifest.csv"
USER_AGENT = "CricketFaceIdentificationEducationalDemo/1.0 (dataset provenance helper)"

# Individual file pages and licenses are checked at run time using Commons API metadata.
SELECTIONS = [
    ("virat_kohli", "File:Virat Kohli portrait.jpg", "train", "virat_portrait.jpg"),
    ("virat_kohli", "File:Virat Kohli Batting (cropped).jpg", "test", "virat_batting.jpg"),
    ("rohit_sharma", "File:Rohit Sharma 2015 (cropped).jpg", "train", "rohit_2015.jpg"),
    ("rohit_sharma", "File:Rohit Sharma November 2016 (cropped).jpg", "test", "rohit_2016.jpg"),
    ("ms_dhoni", "File:MS Dhoni (late 2010s).jpg", "train", "dhoni_match.jpg"),
    ("ms_dhoni", "File:Mahendra Singh Dhoni.jpg", "test", "dhoni_2009.jpg"),
    ("jasprit_bumrah", "File:Jasprit Bumrah (1).jpg", "train", "bumrah_1.jpg"),
    ("jasprit_bumrah", "File:Jasprit Bumrah (2).jpg", "test", "bumrah_2.jpg"),
    ("hardik_pandya", "File:Hardik Pandya 2020.jpg", "train", "hardik_2020.jpg"),
    ("hardik_pandya", "File:Hardik Pandya (cropped).jpg", "test", "hardik_2015.jpg"),
]


def fetch_metadata(title: str) -> dict:
    query = urlencode({
        "action": "query", "titles": title, "prop": "imageinfo",
        "iiprop": "url|thumburl|extmetadata", "iiurlwidth": 700, "format": "json",
    })
    request = Request(f"https://commons.wikimedia.org/w/api.php?{query}", headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=30) as response:
        data = json.load(response)
    page = next(iter(data["query"]["pages"].values()))
    info = page["imageinfo"][0]
    metadata = info["extmetadata"]
    license_name = html.unescape(metadata.get("LicenseShortName", {}).get("value", "")).strip()
    if not license_name or license_name.lower() in {"unknown", "no license"}:
        raise ValueError(f"No usable license metadata for {title}")
    creator_html = metadata.get("Artist", {}).get("value", "")
    creator = re.sub(r"<[^>]+>", "", html.unescape(creator_html)).strip()
    page_url = info.get("descriptionurl", f"https://commons.wikimedia.org/wiki/{title.replace(' ', '_')}")
    return {"url": info.get("thumburl", info["url"]), "license": license_name, "creator": creator or "Not stated on file page", "source_url": page_url}


def save_manifest(records: list[dict[str, str]]) -> None:
    """Write the current image provenance rows to the dataset manifest."""
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=MANIFEST.parent, delete=False
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            writer = csv.DictWriter(
                temporary_file,
                fieldnames=[
                    "image_path", "player", "source_url", "creator", "license", "download_date", "split"
                ],
            )
            writer.writeheader()
            writer.writerows(records)
        temporary_path.replace(MANIFEST)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _is_readable_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except (OSError, UnidentifiedImageError):
        return False


def _download_image(url: str, destination: Path) -> None:
    """Download and verify an image before atomically replacing its destination."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={
        "User-Agent": USER_AGENT,
        "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
    })
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, suffix=destination.suffix, delete=False
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)
    try:
        with urlopen(request, timeout=60) as response, temporary_path.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        if not _is_readable_image(temporary_path):
            raise ValueError(f"Downloaded file is not a readable image: {destination.name}")
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> None:
    records = []
    if MANIFEST.is_file():
        with MANIFEST.open("r", encoding="utf-8-sig", newline="") as file:
            records = list(csv.DictReader(file))
    for player, title, split, filename in SELECTIONS:
        output = DATASET / player / filename
        relative_path = output.relative_to(ROOT).as_posix()
        record_index = next(
            (index for index, record in enumerate(records)
             if record.get("image_path") == relative_path),
            None,
        )
        if output.is_file() and record_index is not None and _is_readable_image(output):
            print(f"Already recorded: {relative_path}")
            continue
        if output.is_file() and record_index is None:
            raise FileExistsError(
                f"{relative_path} exists but is not recorded in {MANIFEST.name}; "
                "add and verify its provenance before replacing it."
            )

        metadata = fetch_metadata(title)
        output.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(6):
            try:
                _download_image(metadata["url"], output)
                break
            except (URLError, TimeoutError, OSError):
                if attempt == 5:
                    raise
                time.sleep(20 * (attempt + 1))
        record = {
            "image_path": relative_path,
            "player": player,
            "source_url": metadata["source_url"],
            "creator": metadata["creator"],
            "license": metadata["license"],
            "download_date": date.today().isoformat(),
            "split": split,
        }
        if record_index is None:
            records.append(record)
        else:
            records[record_index] = record
        save_manifest(records)
        print(f"Saved {relative_path} — {metadata['license']} — {metadata['creator']}")
        time.sleep(2)


if __name__ == "__main__":
    main()
