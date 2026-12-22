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
| [04_train.ipynb](notebooks/04_train.ipynb) | A 100-step demo CPU run, loss curves, and generation samples. |

The notebooks run small unit tests to show algorithmic correctness and then run small demos to illustrate functionality. They import implementations from [`src/tiny_llm/`](src/tiny_llm/). To run all four notebooks without opening them, run:

```bash
python -m nbconvert --execute --to notebook --output-dir "$(mktemp -d)" notebooks/*.ipynb
```

## Dataset

[`data/`](data/) contains two short text samples generated for this demo. The tokenizer and decoder are fit only on the training split and the held-out split is for evaluation. 

To try different inputs, point the setup cell in the training notebook at your own train and validation files, then adjust the vocabulary
target, context length, model width, and training steps as needed. The BPE trainer counts pairs anew after each merge for clarity. It is intended for small corpora.

## Implementation Details

This implementation uses `regex` for pre-tokenization, NumPy, PyTorch, and Matplotlib for plots. The tokenizer, attention, decoder, loss, and AdamW update are implemented in `src/tiny_llm/`.
