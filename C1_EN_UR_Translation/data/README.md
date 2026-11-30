# C1 — Data

**Dataset:** OPUS-100, English–Urdu (`en-ur`), Hugging Face.
**Pretrained baseline:** `Helsinki-NLP/opus-mt-en-ur` (MarianMT).

Nothing is downloaded by hand — the notebook fetches both at run time (internet required):

```python
from datasets import load_dataset
ds = load_dataset("Helsinki-NLP/opus-100", "en-ur")

from transformers import MarianMTModel, MarianTokenizer
mname = "Helsinki-NLP/opus-mt-en-ur"
```

* Official splits: ≈750k training pairs, 2,000 validation, 2,000 test.
* The notebook cleans the data (empty/duplicate pairs, length ratio > 3, > 30 tokens,
  targets with no Urdu script) and trains on a 50,000-pair subset; the official
  validation and test splits are kept intact.
* Run on a GPU (Colab T4 or Kaggle GPU) with internet enabled.

References:
* J. Tiedemann and S. Thottingal, "OPUS-MT — Building open translation services for the world," EAMT, 2020. <https://huggingface.co/datasets/Helsinki-NLP/opus-100>
* J. Tiedemann and S. Thottingal, "Helsinki-NLP/opus-mt-en-ur," Hugging Face. <https://huggingface.co/Helsinki-NLP/opus-mt-en-ur>
