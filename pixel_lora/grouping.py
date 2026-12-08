from __future__ import annotations

from collections import Counter
import re
import sqlite3
import unicodedata
from pathlib import Path

from .common import iter_jsonl, stable_hash


def normalize_subject(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def metadata_family(dataset: str, row: dict) -> tuple[str, str]:
    if dataset == "pixel-art-16x16-1.4m" and row.get("subject"):
        return "atlas-subject:" + normalize_subject(str(row["subject"])), "subject"
    if dataset == "game-character-sprites-golden" and row.get("source"):
        # These records do not retain reliable per-character IDs. Keep each
        # upstream collection together rather than splitting animation variants.
        return "upstream:" + str(row["source"]), "upstream_collection"
    if dataset == "GAL" and row.get("source_file"):
        stem = Path(row["source_file"]).stem.casefold()
        actor = re.search(r"actor(\d+)[_-]0*(\d+)", stem)
        if actor:
            return f"gal-actor:{int(actor[1])}:{int(actor[2])}", "actor_id"
        return "gal-project:" + stem, "project"
    return "source:" + dataset, "coarse_source"


def create_metadata_index(connection: sqlite3.Connection, metadata_root: Path,
                          overrides: Path | None = None, aliases: dict | None = None) -> dict:
    connection.execute("CREATE TABLE families(dataset TEXT, image TEXT, family TEXT, kind TEXT, PRIMARY KEY(dataset,image))")
    connection.execute("CREATE TABLE overrides(dataset TEXT, image TEXT, family TEXT, PRIMARY KEY(dataset,image))")
    connection.execute("CREATE TABLE family_links(family TEXT PRIMARY KEY, parent TEXT)")
    counts = Counter()
    aliases = aliases or {}
    for manifest in sorted(metadata_root.glob("*/metadata.jsonl")):
        dataset = manifest.parent.name
        batch = []
        for row, reference in iter_jsonl([manifest]):
            if row is None:
                raise ValueError(f"Invalid metadata at {reference}")
            family, kind = metadata_family(dataset, row)
            family = aliases.get(family, family)
            batch.append((dataset, row["file_name"], family, kind))
            counts[kind] += 1
            if len(batch) >= 5000:
                connection.executemany("INSERT INTO families VALUES(?,?,?,?)", batch)
                connection.commit()
                batch.clear()
        if batch:
            connection.executemany("INSERT INTO families VALUES(?,?,?,?)", batch)
            connection.commit()
        print(f"Indexed grouping metadata: {dataset}", flush=True)
    if overrides:
        for row, reference in iter_jsonl([overrides]):
            if row is None or not isinstance(row.get("group_id"), str) or not row["group_id"].strip():
                raise ValueError(f"Invalid group override at {reference}")
            connection.execute("INSERT INTO overrides VALUES(?,?,?)", (row["source_dataset"], row["source_image"], row["group_id"]))
            original = connection.execute("SELECT family FROM families WHERE dataset=? AND image=?", (row["source_dataset"], row["source_image"])).fetchone()
            if original:
                # An override can merge a known family with another family, but
                # cannot move just one animation frame into a different split.
                merge_families(connection, original[0], row["group_id"])
        connection.commit()
    return dict(counts)


def canonical_family(connection: sqlite3.Connection, family: str) -> str:
    visited = []
    while True:
        row = connection.execute("SELECT parent FROM family_links WHERE family=?", (family,)).fetchone()
        if row is None or row[0] == family:
            break
        visited.append(family)
        family = row[0]
    for member in visited:
        connection.execute("UPDATE family_links SET parent=? WHERE family=?", (family, member))
    return family


def merge_families(connection: sqlite3.Connection, first: str, second: str) -> None:
    first, second = canonical_family(connection, first), canonical_family(connection, second)
    if first != second:
        parent, child = sorted((first, second))
        connection.execute("INSERT OR REPLACE INTO family_links VALUES(?,?)", (child, parent))


def family_for_record(connection: sqlite3.Connection, record: dict) -> tuple[str, str]:
    key = (str(record.get("source_dataset", "unknown")), str(record.get("source_image", "")))
    override = connection.execute("SELECT family FROM overrides WHERE dataset=? AND image=?", key).fetchone()
    if override:
        return canonical_family(connection, override[0]), "override"
    family = connection.execute("SELECT family,kind FROM families WHERE dataset=? AND image=?", key).fetchone()
    if family:
        return canonical_family(connection, family[0]), family[1]
    if record.get("group_id"):
        return canonical_family(connection, str(record["group_id"])), "explicit"
    return "source:" + key[0], "coarse_source"


def group_split(group_id: str, seed: int, fractions: dict[str, float]) -> str:
    value = int(stable_hash("split:" + group_id, seed)[:16], 16) / 2**64
    boundary = 0.0
    for name in ("train", "validation", "test"):
        boundary += fractions[name]
        if value < boundary:
            return name
    return "test"
