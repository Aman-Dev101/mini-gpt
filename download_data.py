from pathlib import Path
from urllib.request import urlretrieve

Path("data").mkdir(exist_ok=True)
urlretrieve("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
            "data/input.txt")
print(len(Path("data/input.txt").read_text()), "characters")