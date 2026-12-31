"""
Milestone 10: the chat datasets for supervised fine-tuning (SFT), and how to read them.

Both are openly licensed and the user approved them before download:

  smol-smoltalk   (HuggingFaceTB, Apache-2.0)  multi-turn conversations, made by
                  Hugging Face for its 135M and 360M SmolLM2 chat models: the
                  closest match to our 110M model. Synthetic (written by larger
                  LLMs). ~920 MB of parquet.
  everyday        (HuggingFaceTB/everyday-conversations-llama3.1-2k, Apache-2.0)
                  2.2k short small-talk conversations ("Hi! How are you?"),
                  written by Llama-3.1-70B. Teaches greetings and chit-chat.

Each record has a "messages" column: a list of {"role": ..., "content": ...}
dicts, with role "system", "user" or "assistant". That's the same structure
llm/chat_template.py renders.

Files go to D:/llm-data/raw/chat/<name>/ like the milestone 8.5 data.
"""

from dataclasses import dataclass

from llm.data_mix import DATA_ROOT, RAW_DIR

CHAT_RAW_DIR = RAW_DIR / "chat"
CHAT_DATA_DIR = DATA_ROOT / "chat_sft"     # prepare_chat.py writes the packed rows here


@dataclass
class ChatSource:
    name: str
    repo: str
    train_files: list
    validation_files: list
    license: str
    # Validation conversations to keep from validation_files (they're
    # larger than we need; a few thousand give a stable loss).
    max_validation_conversations: int

    @property
    def local_dir(self):
        return CHAT_RAW_DIR / self.name


CHAT_SOURCES = [
    ChatSource(
        name="smol_smoltalk",
        repo="HuggingFaceTB/smol-smoltalk",
        train_files=[f"data/train-0000{index}-of-00004.parquet" for index in range(4)],
        validation_files=["data/test-00000-of-00001.parquet"],
        license="Apache-2.0",
        max_validation_conversations=3000,
    ),
    ChatSource(
        name="everyday",
        repo="HuggingFaceTB/everyday-conversations-llama3.1-2k",
        train_files=["data/train_sft-00000-of-00001.parquet"],
        validation_files=["data/test_sft-00000-of-00001.parquet"],
        license="Apache-2.0",
        max_validation_conversations=200,
    ),
]


def iterate_conversations(source, split, batch_rows=5_000):
    """
    Yield each conversation of a source's "train" or "validation" files as a
    list of {"role", "content"} dicts. pyarrow reads only the messages column.
    """
    import pyarrow.parquet as parquet

    files = source.train_files if split == "train" else source.validation_files
    for file_name in files:
        parquet_file = parquet.ParquetFile(source.local_dir / file_name)
        for batch in parquet_file.iter_batches(batch_size=batch_rows, columns=["messages"]):
            for messages in batch.column("messages").to_pylist():
                yield [{"role": message["role"], "content": message["content"]} for message in messages]
