"""Download and extract official coursework datasets. No preprocessing."""
import argparse
from pathlib import Path
from urllib.request import urlretrieve
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]

def download(url, directory):
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / url.rsplit("/", 1)[-1]
    if not target.exists():
        partial = target.with_suffix(target.suffix + ".part")
        urlretrieve(url, partial)
        partial.replace(target)
    return target

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--glove", action="store_true")
    args = parser.parse_args()
    raw = ROOT / "data" / "raw"
    archive = download("https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz", raw)
    with tarfile.open(archive) as tar:
        tar.extractall(raw, filter="data")
    print("IMDb extracted to", raw / "aclImdb")
    if args.glove:
        dest = ROOT / "data" / "embeddings"
        archive = download("https://nlp.stanford.edu/data/glove.6B.zip", dest)
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
        print("GloVe extracted to", dest)

if __name__ == "__main__":
    main()
