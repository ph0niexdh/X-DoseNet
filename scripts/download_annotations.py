"""Download the public annotation files listed in annotation_provenance.SOURCES (skips files already present)."""
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xdosenet.annotation.annotation_provenance import SOURCES  # noqa: E402
from xdosenet.config import load_config  # noqa: E402

GEO = {
    "GSE126712_family.soft.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE126nnn/GSE126712/soft/GSE126712_family.soft.gz",
    "GSE264742_family.soft.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE264nnn/GSE264742/soft/GSE264742_family.soft.gz",
}


def fetch(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"present  {dest.name}")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "xdosenet-annotation-download"})
        with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as fh:
            while b := r.read(1 << 20):
                fh.write(b)
        tmp.replace(dest)
        print(f"ok       {dest.name}  {dest.stat().st_size} bytes")
        return True
    except OSError as e:
        tmp.unlink(missing_ok=True)
        print(f"FAILED   {dest.name}: {e}\n         manual download: {url}")
        return False


if __name__ == "__main__":
    cfg = load_config()
    ok = [fetch(u, cfg.path("annotation_sources") / f) for f, _, u in SOURCES.values()]
    ok += [fetch(u, cfg.path("raw") / f) for f, u in GEO.items()]
    sys.exit(0 if all(ok) else 1)
