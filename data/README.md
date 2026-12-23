# Data

`notebooks/04_train.ipynb` downloads fixed prefixes of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (`TinyStoriesV2-GPT4`, pinned revision, CDLA-Sharing-1.0) into `tinystories/` on first run: 8 MB of the train split and 1 MB of the validation split, each trimmed to the last complete story. The cache is gitignored.
