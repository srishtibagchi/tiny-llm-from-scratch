"""Download a fixed prefix of TinyStories for CPU-sized experiments."""

import urllib.request
from pathlib import Path

EOT = "<|endoftext|>"
TINYSTORIES_REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
TINYSTORIES_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/"
    f"{TINYSTORIES_REVISION}/TinyStoriesV2-GPT4-{{split}}.txt"
)


def download_tinystories(directory: str | Path, split: str, num_bytes: int) -> Path:
    """Cache the first `num_bytes` of a split, trimmed to the last complete story."""
    if split not in ("train", "valid") or num_bytes <= 0:
        raise ValueError("Expected split 'train' or 'valid' and a positive byte count")
    directory = Path(directory)
    path = directory / f"tinystories-{split}-{num_bytes}.txt"
    if path.exists():
        return path
    request = urllib.request.Request(
        TINYSTORIES_URL.format(split=split), headers={"Range": f"bytes=0-{num_bytes - 1}"}
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        data = response.read(num_bytes)
    boundary = data.rfind(EOT.encode())
    if boundary < 0:
        raise ValueError("No complete TinyStories document in the downloaded prefix")
    data = data[: boundary + len(EOT)]
    data.decode("utf-8")
    directory.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)
    return path
