# Building GPT From From Scratch

An implementation following Andrej Karpathy's ["Let's Build GPT: from scratch, in code, spelled out"](https://www.youtube.com/watch?v=kCc8FmEb1nY).

## What's Built
- Character-level bigram language model (baseline)
- Self-attention mechanism from scratch
- Multi-headed attention
- Full GPT Transformer (decoder-only)
- Trained on the Shakespeare dataset

## Concepts Covered
- Tokenization (character-level)
- Scaled dot-product self-attention
- Positional encodings
- Residual connections & Layer Norm
- Training loop with AdamW

## Setup
```bash
git clone https://github.com/akhaleghi/building-gpt-from-scratch
cd building-gpt-from-scratch
python -m venv venv && source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
python gpt.py
```

## Reference
- [Video](https://www.youtube.com/watch?v=kCc8FmEb1nY) by Andrej Karpathy
- [nanoGPT repo](https://github.com/karpathy/nanoGPT)
- Paper: ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762)