from pathlib import Path
import torch
from tokenizer import CharTokenizer

text = Path("data/input.txt").read_text()
tok = CharTokenizer(text)
data = torch.tensor(tok.encode(text), dtype=torch.long)
split_at = int(0.9 * len(data))
train_data, val_data = data[:split_at], data[split_at:]

def get_batch(split, block_size=64, batch_size=16):
    d = train_data if split == "train" else val_data
    starts = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in starts])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in starts])
    return x, y

if __name__ == "__main__":
    x, y = get_batch("train")
    print(x.shape, y.shape)
    print(repr(tok.decode(x[0].tolist())))