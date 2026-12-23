# Tiny LLM From Scratch

Decoder-only LLM from scratch: BPE -> attention -> RoPE -> SwiGLU -> transformer block -> training

## Getting Started

1. From the repository root, create a Python 3.10+ environment and install this repo as a package:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[notebooks]'
```

2. Open the notebooks, selecting `.venv` as the notebook kernel. Open each notebook in order, one at a time, and run all cells. 

## Notebooks

| Notebook | Description |
| --- | --- |
| [01_bpe.ipynb](notebooks/01_bpe.ipynb) | How byte pair encoding works to compress text without losing information. |
| [02_attention.ipynb](notebooks/02_attention.ipynb) | What causal attention looks like and how RoPE encodes positional information. |
| [03_block.ipynb](notebooks/03_block.ipynb) | Residual stream norms through attention and SwiGLU, and gradients through a stacked decoder. |
| [04_train.ipynb](notebooks/04_train.ipynb) | A ~5 minute CPU demo on TinyStories, loss curves, and samples with greedy, temperature, and top-p decoding. |

The notebooks run small unit tests to show algorithmic correctness and then run small demos to illustrate functionality. They import implementations from [`src/tiny_llm/`](src/tiny_llm/). To run all four notebooks without opening them, run:

```bash
python -m nbconvert --execute --to notebook --output-dir "$(mktemp -d)" notebooks/*.ipynb
```

## Dataset

The training notebook downloads fixed prefixes of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) into `data/tinystories/` on first run (about 9 MB, gitignored; see [`data/README.md`](data/README.md)). The tokenizer and model are fit only on the training split, and the validation split is for evaluation.

To try a longer run, increase the download sizes, vocabulary target, and training steps in the training notebook. The BPE trainer counts pairs anew after each merge for clarity, so it is intended for small corpora; the notebook fits it on 1 MB of text.

## Implementation Details

This implementation uses `regex` for pre-tokenization, NumPy, PyTorch, and Matplotlib for plots. The tokenizer, attention, decoder, loss, AdamW update, and top-p sampling are implemented in `src/tiny_llm/`.
