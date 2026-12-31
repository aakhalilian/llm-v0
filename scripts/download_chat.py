"""
Milestone 10: download the two chat datasets listed in llm/chat_data.py (~970 MB).

Usage:
    python scripts/download_chat.py

Files go straight to D:/llm-data/raw/chat/<name>/ (or $LLM_DATA_DIR). Files that
are already complete are skipped, so it's safe to run again.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm.chat_data import CHAT_SOURCES  # noqa: E402
from scripts.download_mix import download  # noqa: E402


def main():
    for source in CHAT_SOURCES:
        print(f"{source.name}: {source.repo} [{source.license}]", flush=True)
        for file_name in source.train_files + source.validation_files:
            download(source.repo, file_name, source.local_dir)
    print("done")


if __name__ == "__main__":
    main()
