"""Fetch a reproducible SpokenNativQA English subset through the local proxy.

Only the small index file and selected WAV members are downloaded. The dataset
revision and each WAV's Hub LFS SHA-256 are checked before the manifest is
written. Run inside the project Docker container.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import requests
import soundfile as sf


REPO = "QCRI/SpokenNativQA"
REVISION = "b2e9094344de59d7d2d67747a889c76a4bbeedf5"
INDEX_PATH = "english_qa/spokenqa_english_qa_test_whisper_asr.json"
PROXY = "http://127.0.0.1:11117"
BASE = "https://huggingface.co"


def session() -> requests.Session:
    s = requests.Session()
    s.trust_env = False
    s.proxies.update({"http": PROXY, "https": PROXY})
    s.headers["User-Agent"] = "vollm-dataset-subset/1.0"
    return s


def fetch_index(dest: Path) -> tuple[list[dict], str]:
    url = f"{BASE}/datasets/{REPO}/resolve/{REVISION}/{INDEX_PATH}"
    response = session().get(url, timeout=(20, 120))
    response.raise_for_status()
    raw = response.content
    (dest / "source-index.json").write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    rows = json.loads(raw)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected the public English test index to be a nonempty JSON list")
    return rows, digest


def fetch_tree() -> dict[str, dict]:
    url = (f"{BASE}/api/datasets/{REPO}/tree/{REVISION}/english_qa/speech"
           "?recursive=false&expand=true&limit=100")
    files: dict[str, dict] = {}
    s = session()
    while url:
        response = s.get(url, timeout=(20, 120))
        response.raise_for_status()
        for item in response.json():
            if item.get("type") == "file":
                files[Path(item["path"]).name] = item
        url = response.links.get("next", {}).get("url")
    return files


def fetch_audio(row: dict, item: dict, audio_dir: Path) -> dict:
    name = row["file_name"]
    expected_size = int(item["size"])
    expected_sha256 = item.get("lfs", {}).get("oid")
    if not expected_sha256 or len(expected_sha256) != 64:
        raise ValueError(f"Hub LFS SHA-256 is missing for {name}")
    url = f"{BASE}/datasets/{REPO}/resolve/{REVISION}/english_qa/speech/{quote(name, safe='')}"
    target = audio_dir / name
    content = target.read_bytes() if target.is_file() else None
    if content is None or len(content) != expected_size or hashlib.sha256(content).hexdigest() != expected_sha256:
        target.unlink(missing_ok=True)
        last_error = None
        for attempt in range(6):
            try:
                response = session().get(url, timeout=(20, 120))
                response.raise_for_status()
                content = response.content
                break
            except requests.RequestException as exc:
                last_error = exc
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status is not None and status < 500 and status != 429:
                    raise
                if attempt == 5:
                    raise
                time.sleep(min(2 ** attempt, 16))
        if content is None:
            raise RuntimeError(f"Download did not return bytes for {name}") from last_error
    actual_sha256 = hashlib.sha256(content).hexdigest()
    if len(content) != expected_size or actual_sha256 != expected_sha256:
        raise ValueError(f"WAV integrity check failed for {name}")
    info = sf.info(__import__("io").BytesIO(content))
    if info.format != "WAV" or info.frames <= 0 or info.samplerate <= 0:
        raise ValueError(f"Invalid WAV file: {name}")
    if not target.is_file():
        temporary = target.with_suffix(target.suffix + ".part")
        temporary.write_bytes(content)
        temporary.replace(target)
    return {
        "sample_id": f"spokennativqa-en-test:{row['data_id']}",
        "audio_path": str(target.resolve()),
        "source_audio_file": name,
        "source_audio_sha256": actual_sha256,
        "source_audio_bytes": len(content),
        "duration_seconds": info.frames / info.samplerate,
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "question": row["question"],
        "answer": row["answer"],
        "asr_transcription": row.get("question_asr_transcription"),
        "location": row.get("location"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", default="artifacts/data/spokennativqa")
    args = parser.parse_args()
    if not 1 <= args.limit <= 2000:
        raise ValueError("Subset size must be between 1 and 2000")
    if not 1 <= args.workers <= 16:
        raise ValueError("Download workers must be between 1 and 16")

    dest = Path(args.out)
    audio_dir = dest / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    rows, index_sha256 = fetch_index(dest)
    if any(r.get("lang") != "english" for r in rows):
        raise ValueError("English test index contains a non-English row")
    if len({r["data_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate IDs in pinned English test index")

    # The public JSON currently repeats one stale `file_path` value. The
    # repository's file_name values are unique and are verified against Hub's
    # pinned speech/ tree before selected WAVs are used.
    tree = fetch_tree()
    selected = random.Random(args.seed).sample(rows, min(args.limit, len(rows)))
    missing = [r["file_name"] for r in selected if r["file_name"] not in tree]
    if missing:
        raise ValueError(f"Selected file_name values missing from pinned audio tree: {missing[:3]}")

    completed: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(fetch_audio, row, tree[row["file_name"]], audio_dir): row
            for row in selected
        }
        for future in as_completed(futures):
            row = futures[future]
            completed[row["data_id"]] = future.result()

    samples = [completed[row["data_id"]] for row in selected]
    manifest = {
        "dataset": REPO,
        "revision": REVISION,
        "config": "English-ASR-Whisper",
        "split": "test",
        "license": "CC-BY-NC-SA-4.0",
        "subset": {
            "source_rows": len(rows),
            "selected_rows": len(samples),
            "selection": "uniform sample without replacement from pinned metadata order",
            "seed": args.seed,
            "index_sha256": index_sha256,
            "distinct_questions": len({s["question"] for s in samples}),
            "metadata_file_path_distinct_values": len({r.get("file_path") for r in rows}),
            "audio_mapping": "file_name, checked against pinned Hub audio tree and LFS SHA-256; file_path is repeated in source index",
            "proxy": "local reverse proxy only",
        },
        "samples": samples,
    }
    (dest / "samples.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({k: manifest[k] for k in ["dataset", "revision", "config", "split", "license", "subset"]}, indent=2))
    print(f"Saved and verified {len(samples)} WAVs totaling {sum(s['source_audio_bytes'] for s in samples)} bytes.")


if __name__ == "__main__":
    main()
