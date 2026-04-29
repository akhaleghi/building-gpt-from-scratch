import torch
from mpmath import ln

from bigram import BigramLanguageModel

# Open and read the input file
with open('data/input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# Create a sorted list of all the characters in the text
chars = sorted(list(set(text)))
vocab_size = len(chars)


# Create a mapping from characters to integers
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s]  # encoder takes a str, outputs a list of ints
decode = lambda l: ''.join([itos[i] for i in l]) # decoder takes a list of ints, outputs a str


# Encode text and wrap it in a torch tensor
data = torch.tensor(encode(text), dtype=torch.long)

# Split data into training and validation sets, with training using first 90%
n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]

torch.manual_seed(1337)
batch_size = 4 # number of sequences processed in parallel
block_size = 8 # block size, or context size, defines size of chunks used for training

# Generate a small batch of data of inputs x and targets y
def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x,y

xb, yb = get_batch('train')

for b in range(batch_size):
    for t in range(block_size):
        context = xb[b, :t+1]
        target = yb[b,t]

model = BigramLanguageModel(vocab_size)
logits, loss = model(xb, yb)
print(logits.shape)
print(loss)

expectedLoss = -ln(1/65)
print(expectedLoss)

idx = torch.zeros((1, 1), dtype=torch.long) # create a 1x1 (Batch x Time) tensor to start
print(decode(model.generate(idx, max_new_tokens=100)[0].tolist()))

# RESUME AT 29:00!!!