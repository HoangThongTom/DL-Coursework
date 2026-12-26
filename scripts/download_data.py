"""Download and extract official coursework datasets. No preprocessing."""
import argparse
from pathlib import Path
from urllib.request import urlretrieve
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]

def show_progress(block_count, block_size, total_size):
    downloaded = block_count * block_size
    if total_size > 0:
        downloaded = min(downloaded, total_size)
        percent = downloaded / total_size * 100
        filled = int(percent / 100 * 30)
        bar = "#" * filled + "-" * (30 - filled)
        message = (
            f"[{bar}] {percent:6.2f}% | "
            f"{downloaded / 1_000_000:.2f} / {total_size / 1_000_000:.2f} MB"
        )
    else:
        message = f"Downloaded: {downloaded / 1_000_000:.2f} MB (total unknown)"
    print("\r" + message, end="", flush=True)


def download(url, directory):
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / url.rsplit("/", 1)[-1]
    if not target.exists():
        partial = target.with_suffix(target.suffix + ".part")
        print(f"Downloading {target.name} ...", flush=True)
        try:
            urlretrieve(url, partial, reporthook=show_progress)
        finally:
            print(flush=True)
        partial.replace(target)
        print("Download complete.", flush=True)
    else:
        print(f"Using existing file: {target.name}", flush=True)
    return target

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--glove", action="store_true")
    args = parser.parse_args()
    raw = ROOT / "data" / "raw"
    archive = download("https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz", raw)
    print("Extracting IMDb ...", flush=True)
    with tarfile.open(archive) as tar:
        tar.extractall(raw, filter="data")
    print("IMDb extracted to", raw / "aclImdb")
    if args.glove:
        dest = ROOT / "data" / "embeddings"
        archive = download("https://nlp.stanford.edu/data/glove.6B.zip", dest)
        print("Extracting GloVe ...", flush=True)
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
        print("GloVe extracted to", dest)

if __name__ == "__main__":
    main()
