import torch

# open and read the input file
with open('data/input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# create a sorted list of all the characters in the text
chars = sorted(list(set(text)))
print(len(chars))

# create a mapping from characters to integers
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s]  # encoder takes a str, outputs a list of ints
decode = lambda l: ''.join([itos[i] for i in l]) # decoder takes a list of ints, outputs a str

print(encode('hi there'))
print(decode(encode('hi there')))

# encode text and wrap it in a torch tensor
data = torch.tensor(encode(text), dtype=torch.long)

