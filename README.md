# Mini GPT and Inference Engine
 
A character-level GPT written in PyTorch from the attention head upwards, trained on Tiny Shakespeare, with a KV cache, int8 weight quantization and a streaming web demo. It uses no model API.
 
![Demo](docs/demo.png)
 
## Contents
- [Goals](#goals)
- [Architecture](#architecture)
- [Model and training](#model-and-training)
- [Inference engine](#inference-engine)
- [Results](#results)
- [Project structure](#project-structure)
- [Setup](#setup)
- [Challenges and fixes](#challenges-and-fixes)
- [Limitations](#limitations)
- [Future improvements](#future-improvements)
 
## Goals
Understand how a language model works internally, then make its inference faster and smaller, and measure the effect of each change.
 
## Architecture
```mermaid
flowchart TD
  A[Characters] --> B[Token + position embeddings]
  B --> C[Transformer block x4]
  C --> D[LayerNorm]
  D --> E[Linear head: 65 logits]
  E --> F[Temperature and top-k sampling]
```
Each block:
```
x = x + MultiHeadAttention(LayerNorm(x))
x = x + FeedForward(LayerNorm(x))
```
- **Self-attention:** queries are compared with keys, scaled, masked and used to weight values.
- **Causal mask:** a position cannot see future characters.
- **Residual connections and LayerNorm:** keep training stable.
 
## Model and training
| Setting | Value |
|---|---|
| Dataset | Tiny Shakespeare, 1,115,394 characters |
| Split | 90% train, 10% validation |
| Vocabulary | 65 characters |
| Embedding size | 128 |
| Heads / layers | 4 / 4 |
| Context window | 64 characters |
| Parameters | about 0.8 million |
| Optimizer | AdamW, learning rate 0.001 |
| Batch size / steps | 32 / 5000 |
| Hardware | free Google Colab T4 GPU |
 
Validation loss started around 4.37 (close to random guessing) and reached **1.569**.
 
Sample output:
```
ROMEO:
What cars die the evils? Married they are better,
```
The model learned play layout and character names. Sentences often do not make sense.
 
## Inference engine
### KV cache
Without a cache, every new character recomputes keys and values for the whole context. With it, they are stored per head and only the new character is processed. A test confirms that cached and full forward passes give matching outputs. Once the 64-character window is full, generation falls back to the full window.
 
### int8 quantization
Each row of every weight matrix is stored as 8-bit integers plus a scale factor. Weights are converted back to float32 before use, so this **reduces file size, not inference time or runtime memory**.
 
### Sampling and serving
Temperature controls randomness, and top-k (in `generate.py`) limits choices to the most likely characters. FastAPI streams characters to a web page as they are generated.
 
## Results
| Measure | Before | After |
|---|---|---|
| CPU generation speed (KV cache) | 27 tokens/s | 69 tokens/s (2.6x) |
| Model file size (int8) | 3.56 MB | 0.98 MB (72% smaller) |
| Validation loss (int8) | 1.5667 | 1.5663 |
 
Speed was measured on an i3 laptop with 8 GB RAM.
 
## Project structure
| Path | Purpose |
|---|---|
| `download_data.py` | Downloads the dataset |
| `tokenizer.py` | Character tokenizer |
| `dataset.py` | Train/validation batches |
| `model.py` | Attention, blocks, GPT, KV cache |
| `train.py` | Training loop and checkpoints |
| `generate.py` | Sampling |
| `benchmark.py` | Cache speed test |
| `quantize.py`, `compare.py` | Quantization and quality check |
| `app.py`, `static/` | Streaming API and web page |
| `tests/` | Cache, tokenizer and quantization tests |
| `training_log.txt` | Colab training log |
 
## Setup
```bash
git clone https://github.com/Aman-Dev101/mini-gpt.git
cd mini-gpt
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python download_data.py
python train.py --steps 5000     # GPU recommended
python generate.py
uvicorn app:app                  # http://127.0.0.1:8000
python -m pytest tests
```
The trained weights (`gpt.pt`) are not in the repository, so train first.
 
## Challenges and fixes
| Problem | Cause | Fix |
|---|---|---|
| `ImportError: GPT` on Colab | Latest `model.py` was not committed | Committed, pushed and re-cloned |
| NumPy warning from PyTorch | NumPy not installed | Added it to requirements |
| Position errors are easy to make with a cache | New tokens need the correct position index | Offset positions by cache length and test against the full pass |
| Cache cannot slide past the context window | Position embeddings are fixed to the window | Fall back to full recomputation |
 
## Limitations
- Character-level, so text is often not meaningful
- 64-character context
- Small training set in a single style
- Cache helps only until the window is full
- Quantization saves storage only
 
## Future improvements
- BPE tokenizer and a 256-character context
- Rotary position embeddings with a sliding cache
- int8 matrix multiplication for a real speed gain
- Request batching
- Docker image and hosted demo
 