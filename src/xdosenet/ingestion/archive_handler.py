"""Safe, logged, non-overwriting archive extraction (TAR, TAR.GZ, ZIP, optional GZ)."""
from __future__ import annotations

import gzip
import json
import shutil
import tarfile
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from ..config import sha256_file
from ..logging_config import get_logger
from .format_detection import UnsupportedFormatError, detect_format

log = get_logger("archive")


class UnsafeArchiveError(RuntimeError):
    """Archive member would escape the destination or is otherwise unsafe."""


@dataclass
class ExtractionRecord:
    archive: str
    member: str
    size: int
    action: str
    destination: str = ""
    sha256: str = ""
    note: str = ""


def _safe_target(root: Path, member: str) -> Path:
    p = PurePosixPath(member.replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts or (p.parts and ":" in p.parts[0]):
        raise UnsafeArchiveError(f"Unsafe member path: {member!r}")
    target = (root / Path(*p.parts)).resolve()
    if not target.is_relative_to(root.resolve()):
        raise UnsafeArchiveError(f"Member escapes destination: {member!r}")
    return target


def _write(stream, target: Path, rec: ExtractionRecord, seen: dict[str, str]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".part")
    with open(tmp, "wb") as out:
        shutil.copyfileobj(stream, out, 1 << 22)
    rec.sha256 = sha256_file(tmp)
    if target.exists():
        same = sha256_file(target) == rec.sha256
        tmp.unlink()
        rec.action = "skipped_identical_exists" if same else "conflict_not_overwritten"
        rec.note = "" if same else "a different file with this name exists; nothing was overwritten"
    else:
        tmp.replace(target)
        rec.action = "extracted"
    if rec.sha256 in seen and seen[rec.sha256] != str(target):
        rec.note = (rec.note + f" duplicate content of {seen[rec.sha256]}").strip()
    seen.setdefault(rec.sha256, str(target))
    rec.destination = str(target)


def _stem(name: str) -> str:
    for s in (".gz", ".tgz", ".tar", ".zip"):
        if name.lower().endswith(s):
            name = name[: -len(s)]
    return name


def extract_archive(path: Path, dest_root: Path, max_member_mb: float = 64, decompress_gz: bool = False,
                    max_depth: int = 3, _depth: int = 0, _seen: dict | None = None) -> list[ExtractionRecord]:
    """Extract one archive (and nested TAR/ZIP archives) under dest_root/<archive name>."""
    path, dest_root = Path(path), Path(dest_root)
    seen = {} if _seen is None else _seen
    dest = dest_root / _stem(path.name)
    recs: list[ExtractionRecord] = []
    kind = detect_format(path)

    def handle(name: str, size: int, opener) -> None:
        rec = ExtractionRecord(path.name, name, size, "pending")
        recs.append(rec)
        target = _safe_target(dest, name)
        if size > max_member_mb * 1e6:
            rec.action, rec.note = "skipped_too_large", f"{size/1e6:.0f} MB exceeds --max-member-mb {max_member_mb:g}"
            return
        with opener() as s:
            _write(s, target, rec, seen)

    if kind == "tar":
        with tarfile.open(path) as tf:
            for m in tf.getmembers():
                if m.isdir():
                    continue
                if not m.isfile():
                    recs.append(ExtractionRecord(path.name, m.name, 0, "rejected", note="link or special file"))
                    continue
                handle(m.name, m.size, lambda m=m: tf.extractfile(m))
    elif kind == "zip":
        with zipfile.ZipFile(path) as zf:
            bad = zf.testzip()
            if bad:
                raise UnsafeArchiveError(f"{path.name}: CRC failure in member {bad}")
            for i in zf.infolist():
                if not i.is_dir():
                    handle(i.filename, i.file_size, lambda i=i: zf.open(i))
    elif path.suffix.lower() == ".gz":
        if decompress_gz:
            rec = ExtractionRecord(path.name, path.stem, path.stat().st_size, "pending")
            recs.append(rec)
            with gzip.open(path, "rb") as s:
                _write(s, _safe_target(dest_root, path.stem), rec, seen)
        return recs
    else:
        raise UnsupportedFormatError(f"{path.name} is not an archive ({kind}).")

    if _depth < max_depth:
        for r in list(recs):
            if r.action in ("extracted", "skipped_identical_exists"):
                p = Path(r.destination)
                try:
                    nested = detect_format(p) in ("tar", "zip")
                except UnsupportedFormatError:
                    nested = False
                if nested or (decompress_gz and p.suffix == ".gz"):
                    recs += extract_archive(p, p.parent, max_member_mb, decompress_gz, max_depth, _depth + 1, seen)
    return recs


def extract_all(raw_dir: Path, dest_root: Path, log_dir: Path, **kw) -> list[ExtractionRecord]:
    """Extract every archive under raw_dir and write a JSON extraction log."""
    out: list[ExtractionRecord] = []
    for p in sorted(Path(raw_dir).rglob("*")):
        if not p.is_file():
            continue
        try:
            kind = detect_format(p)
        except UnsupportedFormatError as e:
            log.warning("%s", e)
            continue
        if kind in ("tar", "zip") or (kw.get("decompress_gz") and p.suffix == ".gz"):
            log.info("Extracting %s", p.name)
            out += extract_archive(p, dest_root, **kw)
    log_dir.mkdir(parents=True, exist_ok=True)
    f = log_dir / f"extraction_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    f.write_text(json.dumps([asdict(r) for r in out], indent=1), encoding="utf-8")
    log.info("Extraction log: %s", f)
    return out
