import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
names = open('./names.txt').read().splitlines()

# string to int, int to string
double_stoi = {}
stoi = {}
itos = {}
two_chs = []

chs = sorted(list(set(''.join(names))))
chs.append('.')

for i in chs:
  for j in chs:
    two_chs.append(i + j)

for i, c in enumerate(two_chs):
  double_stoi[c] = i

for i, c in enumerate(chs):
  stoi[c] = i
  itos[i] = c

# training set
xs, ys = [], []

for n in names:
  n = ['.'] + list(n) + ['.']
  for i in range(len(n) - 2):
    xs.append(double_stoi[n[i] + n[i + 1]])
    ys.append(stoi[n[i + 2]])

xs = torch.tensor(xs)
ys = torch.tensor(ys).to(device)

x_encode = F.one_hot(xs, 729).float().to(device)

# weights
w = torch.randn((729, 27), device=device, requires_grad=True)

# training loop
for k in range(100):
  # foward pass
  logits = x_encode @ w
  softmax = nn.LogSoftmax(1)
  prob = softmax(logits)
  loss_fn = nn.NLLLoss()
  loss = loss_fn(prob, ys)
  print(f'{k} {loss.item()}')

  # backward pass
  w.grad = None
  loss.backward()

  # update weights
  w.data += -50 * w.grad

# sampling
start_chs = ['.' + itos[i] for i in range(26)]

for chs in start_chs:
  while True:
    xenc = F.one_hot(torch.tensor([double_stoi[chs[-2:]]]), 729).float().to(device)
    logits = xenc @ w
    prob = F.softmax(logits, dim=1)
    ix = torch.multinomial(prob, 1, True).item()
    chs += itos[ix]

    if ix == 26:
      print(chs)
      break
