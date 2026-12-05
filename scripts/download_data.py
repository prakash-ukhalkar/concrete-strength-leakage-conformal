"""Download the two public datasets into data/raw/ and verify their SHA-256 checksums.

Usage:  python scripts/download_data.py
"""
import hashlib, io, sys, urllib.request, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SOURCES = {
    "uci": dict(
        url="https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip",
        member="Concrete_Data.xls",
        dest=ROOT / "data/raw/uci/Concrete_Data.xls",
        sha256="710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4",
    ),
    "guangxi": dict(
        url="https://data.mendeley.com/public-files/datasets/zrsbhndz9f/files/"
            "fa2d7514-7297-487e-a044-f1b60411f291/file_downloaded",
        member=None,
        dest=ROOT / "data/raw/guangxi/guangxi.xlsx",
        sha256="f9a39a9e6f1745774966bb100eb498208968ab33831ad5c4a00d0d3b50c74d27",
    ),
}


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main():
    ok = True
    for name, s in SOURCES.items():
        if s["dest"].exists() and sha256(s["dest"].read_bytes()) == s["sha256"]:
            print(f"[{name}] already present, checksum OK")
            continue
        print(f"[{name}] downloading {s['url']}")
        with urllib.request.urlopen(s["url"], timeout=120) as r:
            data = r.read()
        if s["member"]:
            data = zipfile.ZipFile(io.BytesIO(data)).read(s["member"])
        s["dest"].parent.mkdir(parents=True, exist_ok=True)
        s["dest"].write_bytes(data)
        good = sha256(data) == s["sha256"]
        ok &= good
        print(f"[{name}] saved to {s['dest'].relative_to(ROOT)}; checksum {'OK' if good else 'MISMATCH'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
