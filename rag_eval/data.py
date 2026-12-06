"""Download and load the BEIR SciFact benchmark (scientific claim retrieval)."""
import hashlib
import json
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
SCIFACT_MD5 = "5f7d1de60b170fc8027bb7898e2efca1"


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_scifact(data_dir: Path = DATA_DIR) -> Path:
    """Make sure SciFact is unzipped in data_dir/scifact and return that folder.

    If data_dir/scifact.zip already exists (for example downloaded manually in a
    browser), it is used instead of downloading.
    """
    target = data_dir / "scifact"
    if (target / "corpus.jsonl").exists():
        return target
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "scifact.zip"

    if not zip_path.exists():
        print(f"Downloading {SCIFACT_URL} ...")
        try:
            urllib.request.urlretrieve(SCIFACT_URL, zip_path)
        except (urllib.error.URLError, OSError) as exc:
            raise SystemExit(
                f"Download failed: {exc}\n"
                f"Download the file in a browser from:\n  {SCIFACT_URL}\n"
                f"and save it as:\n  {zip_path}\n"
                "then run this command again."
            )

    if _md5(zip_path) != SCIFACT_MD5:
        print("WARNING: checksum differs from the published one; the file may be "
              "incomplete or may have been updated.")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(data_dir)
    zip_path.unlink()
    return target


def load_scifact(split: str = "test", folder=None):
    """Return (corpus, queries, qrels).

    corpus:  doc_id -> {"title": str, "text": str}
    queries: query_id -> text (only queries that have relevance labels in this split)
    qrels:   query_id -> {doc_id: relevance score}
    """
    folder = Path(folder) if folder else download_scifact()

    corpus = {}
    with open(folder / "corpus.jsonl", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                corpus[row["_id"]] = {"title": row.get("title", ""), "text": row["text"]}

    qrels = {}
    with open(folder / "qrels" / f"{split}.tsv", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3 or parts[0] == "query-id":
                continue  # skip blank lines and the header row
            qrels.setdefault(parts[0], {})[parts[1]] = int(parts[2])

    queries = {}
    with open(folder / "queries.jsonl", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if row["_id"] in qrels:
                    queries[row["_id"]] = row["text"]

    return corpus, queries, qrels


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    corpus, queries, qrels = load_scifact("test")
    judgments = sum(len(docs) for docs in qrels.values())
    print(f"documents: {len(corpus)}")
    print(f"test queries: {len(queries)}")
    print(f"relevance judgments: {judgments}")
    first = sorted(queries)[0]
    print(f"\nExample query {first}: {queries[first]}")
    for doc_id in qrels[first]:
        print(f"  relevant doc {doc_id}: {corpus[doc_id]['title']}")