"""
Milestone 8.5: download the general-text sources listed in llm/data_mix.py.

Downloads only the specific files we use (~11 GB in total), not whole
datasets, into D:/llm-data/raw/<source>/ (or $LLM_DATA_DIR). An interrupted
download resumes where it stopped when you run the script again, and files that
are already complete are skipped.

Usage:
    python scripts/download_mix.py
    python scripts/download_mix.py --sources wikipedia code     # just some
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

from llm.data_mix import HELLASWAG_DIR, HELLASWAG_FILE, HELLASWAG_REPO, SOURCES  # noqa: E402


def download(repo, file_name, local_dir):
    """Download one file from a dataset repo, straight into local_dir (no cache copy on C:)."""
    target = local_dir / file_name
    start = time.perf_counter()
    # local_dir: the file is written directly to local_dir/<file_name>. If it
    # already exists and matches the repo's version, nothing is downloaded.
    hf_hub_download(repo_id=repo, filename=file_name, repo_type="dataset", local_dir=str(local_dir))
    seconds = time.perf_counter() - start
    size_mb = target.stat().st_size / 1e6
    speed = f"{size_mb / seconds:.0f} MB/s" if seconds > 1 else "already there"
    print(f"  {file_name}: {size_mb:,.0f} MB ({speed})", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Download the milestone 8.5 data mix.")
    parser.add_argument("--sources", nargs="*", default=None, help="source names (default: all)")
    args = parser.parse_args()

    api = HfApi()
    for source in SOURCES:
        if args.sources and source.name not in args.sources:
            continue
        if not source.repo:
            print(f"{source.name}: already local ({source.description})")
            continue
        # Show the total size first, so you know what's coming.
        info = api.dataset_info(source.repo, files_metadata=True)
        sizes = {sibling.rfilename: sibling.size or 0 for sibling in info.siblings}
        total_gb = sum(sizes[file_name] for file_name in source.files) / 1e9
        print(f"{source.name}: {len(source.files)} file(s), {total_gb:.1f} GB from {source.repo} "
              f"[{source.license}]", flush=True)
        for file_name in source.files:
            download(source.repo, file_name, source.local_dir)

    if not args.sources or "hellaswag" in args.sources:
        print(f"hellaswag (evaluation only): {HELLASWAG_REPO}", flush=True)
        download(HELLASWAG_REPO, HELLASWAG_FILE, HELLASWAG_DIR)
    print("done")


if __name__ == "__main__":
    main()
