"""Download and extract coursework datasets only (Python 3.12+)."""
import argparse
import hashlib
import http.client
import shutil
import tarfile
import time
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
IMDB = ["https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"]
GLOVE = [
    "https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip",
    "https://nlp.stanford.edu/data/wordvecs/glove.6B.zip",
]
GLOVE_SHA = "6471382cdd837544bf3ac72497a38715e845897d265b2b424b4761832009c837"

def validate(path, size=None, sha=None):
    if size is not None and path.stat().st_size != size:
        raise OSError("Unexpected archive size")
    if sha:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                raise OSError("Archive SHA256 mismatch")

def download(urls, directory, name, size=None, sha=None):
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / name
    partial = directory / (name + ".part")
    if target.exists():
        validate(target, size, sha)
        print(f"[OK] Existing archive: {target.name}")
        return target
    for url in urls:
        for attempt in range(1, 4):
            print(f"Downloading {name} (attempt {attempt}/3)\nSource: {url}", flush=True)
            try:
                start = time.monotonic()
                done = 0
                with urlopen(Request(url, headers={"User-Agent": "DL-Coursework/1.0"}), timeout=30) as response:
                    total = int(response.headers.get("Content-Length") or 0)
                    with partial.open("wb") as out:
                        while chunk := response.read(256 * 1024):
                            out.write(chunk)
                            done += len(chunk)
                            speed = done / max(time.monotonic() - start, 0.001)
                            if total:
                                pct = min(100, done / total * 100)
                                filled = int(pct * 30 / 100)
                                bar = "#" * filled + "-" * (30 - filled)
                                eta = max(0, total - done) / max(speed, 1)
                                msg = f"[{bar}] {pct:6.2f}% | {done/1e6:.2f}/{total/1e6:.2f} MB | {speed/1e6:.2f} MB/s | ETA {eta:.0f}s"
                            else:
                                msg = f"{done/1e6:.2f} MB | {speed/1e6:.2f} MB/s | total unknown"
                            print("\r" + msg + "    ", end="", flush=True)
                print()
                if total and done != total:
                    raise OSError(f"Incomplete download: {done}/{total} bytes")
                validate(partial, size, sha)
                partial.replace(target)
                print("[OK] Download complete.")
                return target
            except (OSError, http.client.HTTPException) as exc:
                print(f"\n[WARN] {exc}", flush=True)
                if attempt < 3:
                    time.sleep(3)
        print("[WARN] Trying next source if available.")
    raise RuntimeError(f"Download failed: {name}. Download manually into {directory}")

def imdb_counts(raw):
    return {
        f"{split}/{label}": (len(list((raw / "aclImdb" / split / label).glob("*.txt"))), expected)
        for split, label, expected in [
            ("train", "pos", 12500), ("train", "neg", 12500),
            ("test", "pos", 12500), ("test", "neg", 12500),
            ("train", "unsup", 50000)
        ]
    }

def prepare_imdb(raw):
    counts = imdb_counts(raw)
    if not all(a == e for a, e in counts.values()):
        archive = download(IMDB, raw, "aclImdb_v1.tar.gz", size=84125825)
        print("Extracting IMDb ...", flush=True)
        with tarfile.open(archive) as tar:
            tar.extractall(raw, filter="data")
        counts = imdb_counts(raw)
    else:
        print("[OK] IMDb already extracted.")
    print("\nIMDb dataset summary")
    for name, (actual, expected) in counts.items():
        print(f"  [{'OK' if actual == expected else 'WARN'}] {name:15} {actual:,}/{expected:,} reviews")
    if not all(a == e for a, e in counts.values()):
        raise RuntimeError("IMDb review counts do not match expected counts.")

def prepare_glove(dest):
    names = [f"glove.6B.{d}d.txt" for d in (50, 100, 200, 300)]
    archive = download(GLOVE, dest, "glove.6B.zip", sha=GLOVE_SHA)
    with zipfile.ZipFile(archive) as z:
        for name in names:
            info = z.getinfo(name)
            target = dest / name
            if target.exists() and target.stat().st_size == info.file_size:
                print(f"[OK] Already extracted: {name}")
                continue
            print(f"Extracting {name} ...", flush=True)
            partial = target.with_suffix(".txt.part")
            with z.open(info) as src, partial.open("wb") as out:
                shutil.copyfileobj(src, out)
            partial.replace(target)
    print("\nGloVe embeddings summary")
    for name in names:
        print(f"  [OK] {name:22} {(dest / name).stat().st_size / 1e6:,.2f} MB")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--glove", action="store_true", help="Also prepare GloVe embeddings")
    args = parser.parse_args()
    prepare_imdb(ROOT / "data" / "raw")
    if args.glove:
        prepare_glove(ROOT / "data" / "embeddings")
    print("\n[OK] Requested data preparation completed.")

if __name__ == "__main__":
    main()
