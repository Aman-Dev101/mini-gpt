# Mini GPT + Inference Engine
A GPT written from scratch in PyTorch, trained on Tiny Shakespeare,
with its own KV cache, int8 quantization and streaming web demo.

![Demo](docs/demo.png)

## What I built
- Self-attention, transformer blocks and a character-level GPT (about 0.8M parameters)
- Training on a free Colab GPU
- Temperature and top-k sampling
- KV cache, int8 weight quantization, FastAPI streaming

## Results
| Measure | Result |
|---|---|
| Validation loss (5000 steps) | 1.569 |
| Generation speed on CPU | 27 → 69 tokens/s with KV cache (2.6×) |
| Model file size | 3.56 → 0.98 MB with int8 (72% smaller) |
| Loss after quantization | 1.5667 → 1.5663 |

## Run it
```bash
pip install -r requirements.txt
python download_data.py
python train.py --steps 5000   # GPU recommended
uvicorn app:app
```
Open http://127.0.0.1:8000. Tests: `python -m pytest tests`

## Limitations
- Character-level, with a 64-character context window
- KV cache is used only until the window is full
- Quantization reduces storage, not speed