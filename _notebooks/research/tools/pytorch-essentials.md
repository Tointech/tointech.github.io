---
title: PyTorch Essentials
updated: 2027-01-02
order: 3
tags: [tools, pytorch, training]
aliases: [PyTorch, Autograd, Training Loop, DataLoader]
---

> **Why it matters.** PyTorch is a Python library for building and training neural networks. A training script needs only a few dozen lines of it, but much happens behind them. PyTorch records every calculation, so that one call computes all the gradients. Helper processes read the data in the background. Some layers behave differently during training and during evaluation. Many training bugs are one missing line, and the script often runs on without an error message. This note goes through the lines one by one, so that you can see which one is missing.

**Builds on:** [[Backpropagation]] · [[Stochastic Gradient Descent]] · [[Neural Networks]] · [[Matrices]]<br>**Leads to:** [[Debugging Training]] · [[Experiment Tracking and Reproducibility]] · [[Mixed-Precision Training]] · [[CUDA, Drivers and Python Environments]] · [[Data Parallelism]]
{: .nb-path}

## Tensors

A **tensor** is an array of numbers with any number of dimensions: a vector has one, a matrix two, a batch of images four. It is like an array in NumPy, Python's standard library for numerical arrays, but it can also be stored on a GPU, and it can remember how it was computed, which PyTorch needs for the gradients. Every tensor has three properties, and many error messages are about one of them:

- **shape**: the size of each dimension, e.g. `(32, 3, 224, 224)` for a *batch* (a group of examples processed together) of 32 images, each with 3 colour channels (red, green, blue) and 224 × 224 pixels;
- **dtype**: the number type. `torch.float32` is the default for numbers with a decimal point. `torch.int64` is the default for whole numbers and is used for class labels and token IDs (the numbers that stand for pieces of text). `torch.bool` holds true or false. `torch.bfloat16` and `torch.float16` use 16 bits per number instead of 32 ([[Mixed-Precision Training]]);
- **device**: where the data is stored, `cpu` or `cuda:0` (the first GPU).

```python
import torch

x = torch.tensor([1, 2, 3])          # dtype int64, inferred from the Python ints
y = torch.tensor([1.0, 2.0])         # dtype float32
z = torch.zeros(4, 3)                # float32, shape (4, 3)
print(z.shape, z.dtype, z.device)    # torch.Size([4, 3]) torch.float32 cpu

z = z.to(torch.float16)              # convert dtype (returns a new tensor)
z = z.to("cuda")                     # copy to the GPU (only if one is available)
```

Operations between tensors follow NumPy's **broadcasting** rules: if two tensors have different shapes, the shapes are written one under the other, aligned on the right. A dimension that is missing counts as 1, and a dimension of size 1 is repeated until it matches the other. Take `(32, 10)` plus `(10,)`. The second shape counts as `(1, 10)`, its single row is repeated 32 times, and so the vector is added to every row. If two sizes differ and neither is 1, PyTorch raises an error. Broadcasting can also repeat a dimension when you did not want it, a bug shown in [Common bugs](#common-bugs).

### Views and copies

A tensor is a block of memory together with a rule for reading it. The rule consists of a shape and **strides**: how many elements to move ahead in memory for one step along each dimension. Take the 2 × 3 tensor `[[0, 1, 2], [3, 4, 5]]`. In memory it is one row of numbers, `0 1 2 3 4 5`. One row down is 3 elements further and one column to the right is 1 further, so its strides are `(3, 1)`. The element in row 1, column 2 (counting from 0) is therefore at position 1 · 3 + 2 · 1 = 5 in memory, and that is the 5. To transpose the tensor (swap rows and columns), PyTorch leaves the memory as it is and swaps the numbers of the rule: shape `(3, 2)`, strides `(1, 3)`.

Several operations only change the rule and share the memory with the original. Their result is called a **view**. Examples are slicing such as `x[:, 0]`, `transpose` and `permute` (reorder dimensions), `squeeze` and `unsqueeze` (remove or add a dimension of size 1), `expand` (repeat such a dimension), `view` (another shape), and `reshape` when it can. Because the memory is shared, writing into a view changes the original:

```python
a = torch.arange(6.0).reshape(2, 3)   # [[0, 1, 2], [3, 4, 5]]
v = a.view(3, 2)                      # same memory, read as 3 x 2
v[0, 0] = 100.0
print(a)                              # tensor([[100., 1., 2.], [3., 4., 5.]])

t = a.t()                             # transpose: a view with swapped strides
print(t.is_contiguous())              # False: rows of t are not consecutive in memory
# t.view(6)                           # RuntimeError: view size is not compatible with input tensor's size and stride
print(t.reshape(6))                   # works: reshape copies when a view is impossible
c = a.clone()                         # an independent copy
```

`t.view(6)` fails because reading `t` row by row means jumping through the memory: first position 0, then 3, then 1, then 4. One stride cannot describe that. So `view` never copies and fails when a copy would be needed; `reshape` returns a view when possible and a copy otherwise; `contiguous()` makes a copy laid out row by row, unless the tensor already is; `clone()` always copies.

Functions whose name ends in an underscore work **in place** (`x.add_(1)`, `x.zero_()`): they change the tensor itself instead of returning a new one. This saves memory, but it can overwrite a number that is still needed to compute the gradients (next section). PyTorch then raises an error about a variable "modified by an inplace operation". In the code of a model, write `x = x + 1` rather than `x.add_(1)`.

## Autograd

Training needs the gradient of the loss with respect to every parameter: how much the loss changes when that parameter changes a little. [[Backpropagation]] computes all of them in one pass backwards through the computation graph, the record of which value was computed from which. The part of PyTorch that builds this graph and computes the gradients is called **autograd**. It builds the graph while your code runs. If a tensor is marked with `requires_grad=True`, the result of every operation that uses it gets a `grad_fn`, a node that knows how to pass a gradient back to the operation's inputs. The tensors you created yourself, where the graph starts, are its *leaves*. Calling `.backward()` on a scalar (a tensor with a single number, such as the loss) goes through the graph from the end to the start, applies the [[Chain Rule]] at each node, and adds the gradient of each marked leaf to its `.grad` field.

**By hand.** Take one weight, one bias and one training example: input $$x = 2$$, target $$t = 5$$, prediction $$y = wx + b$$ and squared error $$L = (y - t)^2$$, at $$w = 3$$, $$b = 1$$.

1. Forward, from the inputs to the loss: $$wx = 3 \cdot 2 = 6$$, $$y = 6 + 1 = 7$$, $$y - t = 7 - 5 = 2$$, $$L = 2^2 = 4$$.
2. Backward, from the loss to the inputs, starting from $$\partial L / \partial L = 1$$. The derivative of a square $$u^2$$ is $$2u$$, and here $$u = y - t = 2$$, so $$\partial L / \partial (y - t) = 2 \cdot 2 = 4$$. If $$y$$ or $$b$$ grows by a small amount, $$y - t$$ grows by the same amount, so addition and subtraction of a constant leave the gradient as it is: $$\partial L / \partial y = 4$$ and $$\partial L / \partial b = 4$$.
3. If $$w$$ grows by a small amount, $$wx$$ grows by $$x = 2$$ times that amount, so the gradient is multiplied by 2: $$\partial L / \partial w = 4 \cdot x = 8$$.

PyTorch gets the same numbers:

```python
x, t = torch.tensor(2.0), torch.tensor(5.0)
w = torch.tensor(3.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)

y = w * x + b                 # tensor(7., grad_fn=<AddBackward0>)
L = (y - t) ** 2              # tensor(4., grad_fn=<PowBackward0>)
L.backward()                  # fills w.grad and b.grad
print(w.grad, b.grad)         # tensor(8.) tensor(4.)
```

<figure class="nb-fig">
<svg viewBox="0 0 650 250" width="650" role="img" aria-label="The autograd graph of L = (w x + b − t) squared: leaves w, x, b, t; nodes MulBackward0, AddBackward0, SubBackward0, PowBackward0; forward values 6, 7, 2, 4; gradients 1, 4, 4, 4 back along the chain, 8 for w and 4 for b">
<defs><marker id="pt-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" orient="auto"><path fill="currentColor" fill-opacity="0.6" d="M0,0 L10,5 L0,10 Z"/></marker></defs>
<rect class="fm" x="20" y="40" width="96" height="44" rx="6"/><rect class="c1" x="20" y="40" width="96" height="44" rx="6"/>
<text class="tb tc" x="68" y="60">w = 3</text><text class="ts tc" x="68" y="76">requires_grad</text>
<text class="f2 tc" x="68" y="32" font-size="12" font-weight="700">w.grad = 8</text>
<rect class="fm" x="20" y="120" width="96" height="44" rx="6"/><rect class="cm" x="20" y="120" width="96" height="44" rx="6"/>
<text class="tb tc" x="68" y="140">x = 2</text><text class="ts tc" x="68" y="156">no grad</text>
<rect class="fm" x="160" y="80" width="96" height="44" rx="6"/><rect class="cm" x="160" y="80" width="96" height="44" rx="6"/>
<text class="tb tc" x="208" y="100">w·x = 6</text><text class="ts tc" x="208" y="116">MulBackward0</text>
<text class="f2 tc" x="208" y="72" font-size="12" font-weight="700">4</text>
<rect class="fm" x="160" y="160" width="96" height="44" rx="6"/><rect class="c1" x="160" y="160" width="96" height="44" rx="6"/>
<text class="tb tc" x="208" y="180">b = 1</text><text class="ts tc" x="208" y="196">requires_grad</text>
<text class="f2 tc" x="208" y="222" font-size="12" font-weight="700">b.grad = 4</text>
<rect class="fm" x="300" y="80" width="96" height="44" rx="6"/><rect class="cm" x="300" y="80" width="96" height="44" rx="6"/>
<text class="tb tc" x="348" y="100">y = 7</text><text class="ts tc" x="348" y="116">AddBackward0</text>
<text class="f2 tc" x="348" y="72" font-size="12" font-weight="700">4</text>
<rect class="fm" x="300" y="160" width="96" height="44" rx="6"/><rect class="cm" x="300" y="160" width="96" height="44" rx="6"/>
<text class="tb tc" x="348" y="180">t = 5</text><text class="ts tc" x="348" y="196">no grad</text>
<rect class="fm" x="436" y="80" width="94" height="44" rx="6"/><rect class="cm" x="436" y="80" width="94" height="44" rx="6"/>
<text class="tb tc" x="483" y="100">y − t = 2</text><text class="ts tc" x="483" y="116">SubBackward0</text>
<text class="f2 tc" x="483" y="72" font-size="12" font-weight="700">4</text>
<rect class="fm" x="550" y="80" width="96" height="44" rx="6"/><rect class="c2" x="550" y="80" width="96" height="44" rx="6"/>
<text class="tb tc" x="598" y="100">L = 4</text><text class="ts tc" x="598" y="116">PowBackward0</text>
<text class="f2 tc" x="598" y="72" font-size="12" font-weight="700">1</text>
<line class="cm" x1="116" y1="62" x2="158" y2="92" marker-end="url(#pt-arrow)"/>
<line class="cm" x1="116" y1="142" x2="158" y2="112" marker-end="url(#pt-arrow)"/>
<line class="cm" x1="256" y1="102" x2="298" y2="102" marker-end="url(#pt-arrow)"/>
<line class="cm" x1="256" y1="182" x2="298" y2="114" marker-end="url(#pt-arrow)"/>
<line class="cm" x1="396" y1="102" x2="434" y2="102" marker-end="url(#pt-arrow)"/>
<line class="cm" x1="396" y1="182" x2="434" y2="114" marker-end="url(#pt-arrow)"/>
<line class="cm" x1="530" y1="102" x2="548" y2="102" marker-end="url(#pt-arrow)"/>
<text class="ts" x="20" y="244">Black: forward values, computed left to right. Orange: ∂L/∂(node), computed right to left by L.backward().</text>
</svg>
<figcaption>Figure 1. The graph autograd records for L = (wx + b − t)². Each operation on a tensor that requires gradients creates a node (its <code>grad_fn</code>) that remembers its inputs. <code>L.backward()</code> starts from 1 at L and walks the arrows backwards: the square multiplies the gradient by 2(y − t) = 4, subtraction and addition pass it on unchanged, and the multiplication multiplies it by the other input, giving 4 × 2 = 8 for w. Only the leaves that asked for gradients (blue) get a <code>.grad</code>; x and t are plain data.</figcaption>
</figure>

The training loop below relies on four facts about autograd.

**Gradients accumulate.** `.backward()` *adds* to `.grad`; it does not replace what is there. Run the two lines that compute `y` and `L` again and call `L.backward()` again, and `w.grad` becomes 8 + 8 = 16. This is useful: if a parameter is used in several places, its gradient is the sum of the gradients from each place. It also lets you add up the gradients of several small batches when one large batch does not fit in memory (*gradient accumulation*). But it means that you must clear the gradients before each new step, which is what `optimizer.zero_grad()` does.

**The graph is freed after backward.** To save memory, `.backward()` releases the intermediate values stored for the backward pass. Calling it twice on the same graph raises an error unless the first call was `.backward(retain_graph=True)`. In a normal training loop each batch builds a new graph, so you do not need this.

**`torch.no_grad()` turns recording off.** Inside `with torch.no_grad():` no graph is built, results have `requires_grad=False`, and the forward pass uses less memory because nothing is kept for a backward pass. Use it for evaluation and for any manual update of parameters. `torch.inference_mode()` is a slightly faster version for when you only use a finished model. It is stricter: the tensors made inside it cannot be used later in a calculation that needs gradients.

**`.detach()` cuts a tensor out of the graph** (same values, no history), and `.item()` turns a one-element tensor into a plain Python number. Use one of them when you keep a value such as the loss for logging. Otherwise the value you keep also keeps its whole graph in memory.

## Modules and parameters

In PyTorch a model is a Python class based on `nn.Module`. You create its layers in `__init__` and say how to combine them in `forward`. When you store a layer as `self.something`, PyTorch registers the layer's **parameters**, the numbers that training changes (tensors with `requires_grad=True`). `model.parameters()` then finds all of them for the optimizer. Here is a small model that sorts a text into one of 4 classes, for example news topics. Each token (a piece of text, about a word) has an *embedding*, a vector of 64 learned numbers ([[Embeddings]]). The model averages these vectors over the document and turns the average into one score per class:

```python
import torch.nn as nn

class TextClassifier(nn.Module):
    def __init__(self, vocab_size, dim, num_classes):
        super().__init__()
        self.embed = nn.EmbeddingBag(vocab_size, dim)    # mean of the token embeddings of each document
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, tokens):                           # tokens: (batch, length), int64 token IDs
        return self.head(self.drop(self.embed(tokens)))  # logits: (batch, num_classes)

model = TextClassifier(vocab_size=20_000, dim=64, num_classes=4)
for name, p in model.named_parameters():
    print(name, tuple(p.shape))       # embed.weight (20000, 64), head.weight (4, 64), head.bias (4,)
print(sum(p.numel() for p in model.parameters()))     # 1,280,260
```

The printed total can be checked by hand. The embedding table has one row of 64 numbers for each of the 20,000 tokens of the vocabulary: 20,000 · 64 = 1,280,000. The linear layer has 4 · 64 = 256 weights and 4 biases. Together that is 1,280,260.

Call the model as `model(tokens)`, not `model.forward(tokens)`: the call also runs any **hooks**, extra functions attached to a module, which `forward` alone would skip. The model returns **logits**, scores that can be any number and are not yet probabilities. [[Softmax]] would turn them into probabilities, but do not put it at the end of the model: the loss used here, `nn.CrossEntropyLoss`, computes the softmax and its logarithm itself. ([[Loss Functions]] explains why doing both in one step avoids rounding errors.)

A module's **`state_dict()`** is a dictionary from names such as `head.weight` to tensors. It holds all the parameters and also the **buffers**, numbers that belong to the model and are saved with it but are not trained by the optimizer. An example is the average that a batch-norm layer keeps (see [Train and eval modes](#train-and-eval-modes)). To save a model, you save its state dict.

## The training loop, step by step

Training repeats one step many times: take a small batch of examples (a *mini-batch*), compute the loss, compute the gradients, and change each parameter a little in the direction that lowers the loss ([[Stochastic Gradient Descent]]). One pass over the whole training set is an *epoch*. The part of PyTorch that changes the parameters is the *optimizer*, here AdamW, and `lr` is its learning rate, which sets the size of a change. In code, each step does five things:

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)                     # move the parameters first ...
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)   # ... then build the optimizer
loss_fn = nn.CrossEntropyLoss()

for epoch in range(num_epochs):
    model.train()                            # dropout on, batch norm uses batch statistics
    for tokens, labels in train_loader:
        tokens, labels = tokens.to(device), labels.to(device)
        logits = model(tokens)               # 1. forward: build the graph
        loss = loss_fn(logits, labels)       # 2. loss: one scalar at the end of the graph
        optimizer.zero_grad()                # 3. clear the gradients of the previous step
        loss.backward()                      # 4. backward: fill p.grad for every parameter
        optimizer.step()                     # 5. update: p <- p - lr * (update computed from p.grad)
```

<figure class="nb-fig">
<svg viewBox="0 0 640 200" width="640" role="img" aria-label="One training step as five boxes in a row: forward, loss, zero_grad, backward, step, with what each changes: the graph, the loss scalar, the gradients set to None, the gradients filled, the parameters and optimizer state updated">
<defs><marker id="pt-arrow2" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" orient="auto"><path fill="currentColor" fill-opacity="0.6" d="M0,0 L10,5 L0,10 Z"/></marker></defs>
<text class="ts" x="10" y="26">a batch (x, y)</text>
<line class="cm" x1="40" y1="34" x2="40" y2="58" marker-end="url(#pt-arrow2)"/>
<rect class="fm" x="10" y="60" width="104" height="54" rx="6"/><rect class="c1" x="10" y="60" width="104" height="54" rx="6"/>
<text class="tb tc" x="62" y="82">1. forward</text><text class="ts tc" x="62" y="100">logits = model(x)</text>
<rect class="fm" x="136" y="60" width="104" height="54" rx="6"/><rect class="c1" x="136" y="60" width="104" height="54" rx="6"/>
<text class="tb tc" x="188" y="82">2. loss</text><text class="ts tc" x="188" y="100">loss_fn(logits, y)</text>
<rect class="fm" x="256" y="60" width="128" height="54" rx="6"/><rect class="cm" x="256" y="60" width="128" height="54" rx="6"/>
<text class="tb tc" x="320" y="82">3. zero_grad</text><text class="ts tc" x="320" y="100">optimizer.zero_grad()</text>
<rect class="fm" x="400" y="60" width="104" height="54" rx="6"/><rect class="c2" x="400" y="60" width="104" height="54" rx="6"/>
<text class="tb tc" x="452" y="82">4. backward</text><text class="ts tc" x="452" y="100">loss.backward()</text>
<rect class="fm" x="526" y="60" width="104" height="54" rx="6"/><rect class="c3" x="526" y="60" width="104" height="54" rx="6"/>
<text class="tb tc" x="578" y="82">5. step</text><text class="ts tc" x="578" y="100">optimizer.step()</text>
<line class="cm" x1="114" y1="87" x2="134" y2="87" marker-end="url(#pt-arrow2)"/>
<line class="cm" x1="240" y1="87" x2="254" y2="87" marker-end="url(#pt-arrow2)"/>
<line class="cm" x1="384" y1="87" x2="398" y2="87" marker-end="url(#pt-arrow2)"/>
<line class="cm" x1="504" y1="87" x2="524" y2="87" marker-end="url(#pt-arrow2)"/>
<text class="ts tc" x="62" y="136">records the graph,</text><text class="ts tc" x="62" y="150">keeps activations</text>
<text class="ts tc" x="188" y="136">one scalar at</text><text class="ts tc" x="188" y="150">the graph's end</text>
<text class="ts tc" x="320" y="136">p.grad = None for</text><text class="ts tc" x="320" y="150">every parameter</text>
<text class="ts tc" x="452" y="136">p.grad filled;</text><text class="ts tc" x="452" y="150">graph freed</text>
<text class="ts tc" x="578" y="136">p changes; Adam's</text><text class="ts tc" x="578" y="150">moments updated</text>
<path class="cm dash" d="M578,160 L578,184 L0,184 L0,87 L8,87" fill="none" marker-end="url(#pt-arrow2)"/>
<text class="ts tc" x="320" y="178">next batch</text>
</svg>
<figcaption>Figure 2. One training step and what each line changes. Steps 1 and 2 build the graph, step 3 clears the gradients left by the previous step, step 4 fills them, and step 5 is the only line that changes the weights. Step 3 can also come first in the loop or right after step 5. It must run once per update, and never between steps 4 and 5, where it would delete the new gradients.</figcaption>
</figure>

Each line has a reason:

- **`model.train()`** tells layers such as dropout and batch norm to behave as they should during training ([below](#train-and-eval-modes)). Despite its name, it does not train anything.
- **`.to(device)`** for the batch: the model and its inputs must be on the same device.
- **Forward and loss** build the graph. The loss must be a scalar to call `.backward()` on it; losses average over the batch by default (`reduction="mean"`).
- **`optimizer.zero_grad()`** clears the old gradients. Since PyTorch 2.0 it sets them to `None` rather than to zero tensors, which saves memory and saves the GPU the work of writing the zeros.
- **`loss.backward()`** computes $$\partial L / \partial p$$ for every parameter and stores it in `p.grad`.
- **`optimizer.step()`** reads `p.grad` and updates `p` in place. Plain SGD (stochastic gradient descent) does $$p \leftarrow p - \eta\, \partial L / \partial p$$, where $$\eta$$ is the learning rate. In the example above, with $$w = 3$$, gradient 8 and $$\eta = 0.01$$, the new weight is 3 − 0.01 · 8 = 2.92. AdamW also keeps two running averages for each parameter, one of the gradient and one of its square, and uses them to choose the size of the change ([[Momentum and Adam]]). These averages are the optimizer's *state*.

The optimizer does not copy the parameters. It remembers which tensors it was given and changes those. So move the model to its device *before* creating the optimizer; then you can be sure that both work with the same tensors. If you use a *scheduler*, which changes the learning rate during training, call `scheduler.step()` after `optimizer.step()`, once per step or once per epoch as its documentation says. Validation is a separate loop with the model in eval mode and gradients off, shown in the next sections.

## Datasets and DataLoaders

A **`Dataset`** answers two questions: how many examples are there (`__len__`) and what is example `i` (`__getitem__`). For images, it reads a file, decodes it (turns the compressed JPEG into pixel values), applies augmentations (random changes such as a crop or a flip) and returns a tensor and a label. A **`DataLoader`** groups these examples into mini-batches that you can loop over:

```python
from torch.utils.data import Dataset, DataLoader
from torchcodec.decoders import decode_image         # before TorchCodec 0.16: from torchvision.io import decode_image

class ImageFolderDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths, self.labels, self.transform = paths, labels, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = decode_image(self.paths[i], mode="RGB")   # uint8 tensor, shape (3, H, W); torchvision needs the mode
        return self.transform(image), self.labels[i]

train_loader = DataLoader(train_set, batch_size=128, shuffle=True, num_workers=8,
                          pin_memory=True, drop_last=True, persistent_workers=True)
val_loader = DataLoader(val_set, batch_size=256, shuffle=False, num_workers=8, pin_memory=True)
```

The arguments that matter:

- **`batch_size`**: examples per step. The default **collate** function stacks the returned tensors into one batch tensor, so every example must have the same shape. Texts of different lengths must first be filled up to the same length with a special token (*padding*), or you write your own `collate_fn`.
- **`shuffle=True`** draws a new random order every epoch. Use it for training, so that the batches differ from epoch to epoch. Evaluation does not need it, and a fixed order makes it easy to match each prediction with its example. The randomness comes from PyTorch's global generator, or from a `generator=` you pass, which matters for [[Experiment Tracking and Reproducibility|reproducibility]].
- **`num_workers`**: the number of worker *processes* that call `__getitem__` in parallel while the main process trains. With the default 0, loading happens in the main process and the GPU waits during it.
- **`pin_memory=True`** puts batches in page-locked CPU memory, memory that the operating system promises not to move. The GPU can copy from it directly, which is faster, and with `.to(device, non_blocking=True)` the program continues while the copy is running.
- **`drop_last=True`** drops the last batch if it is incomplete. With 1,000 examples and batches of 128, seven batches are full and the last would have only 104 examples. A batch of one example is worse: batch norm can raise an error, because a single value has no variance.
- **`persistent_workers=True`** keeps the workers alive between epochs instead of restarting them.

**Workers import your script again.** On macOS and Windows, and on Linux since Python 3.14, a worker does not start as a copy of the main process. It starts as a new, empty Python process that imports your training script, and it receives the dataset by **pickling**: Python turns the dataset object into bytes, sends them, and rebuilds the object in the worker. Three rules follow:

- **Put the code that builds the model and starts training under `if __name__ == "__main__":`.** Code under this line runs only when you start the file yourself, not when a worker imports it. Without it, every worker tries to start a training run of its own, and Python stops with a `RuntimeError`.
- **Keep the dataset picklable.** Pickling does not send the code of a class or function, only its name, and the worker looks the name up in the imported file. So define the class at the top level of a file, not inside a function, and do not pass a `lambda` (a function without a name) as a transform.
- **Keep large arrays out of the dataset object**, because each worker holds its own copy of it. Put them in memory-mapped files, which are read from disk as needed, and let each worker open the file itself on first use. A map opened in `__init__` is pickled too, and so copied in full to every worker.

How many workers? Enough that loading keeps up with training. Figure 3a measures this on a server CPU for a dataset of JPEG images. For each image, a worker decodes the file, cuts out a random part, flips it at random and normalizes it (rescales the pixel values to a standard range). A batch has 64 images.

**Loading alone** (blue). The main process loads about 740 images per second. One worker is slightly slower (630), because every batch now has to be handed over from another process, but from there, twice as many workers load almost twice as many images: 1,280 images per second with 2 workers, 2,620 with 4, 5,270 with 8 and 7,830 with 16.

**With a training step of 50 ms per batch** (orange). In real training, the batches are also used. Here the loop waits 50 ms after each batch, in place of a real training step.

- With `num_workers=0` the two times add up. Loading 64 images at 740 per second takes 64 / 740 ≈ 0.087 s, or 87 ms, and the step takes another 50 ms. That is 137 ms per batch, or 64 / 0.137 ≈ 467 images per second; 465 were measured.
- From 2 workers on, the next batch is loaded while the step is running, so only the step counts. At 50 ms per batch, no loop can pass $$64 / 0.05 = 1280$$ images per second. The main process also spends about 10 ms taking each batch from a worker. (A batch is 64 images of 3 · 224 · 224 numbers, 4 bytes each, which is 38.5 MB.) That makes 60 ms per batch, or about 1,060 images per second. More than 2 workers do not make this loop faster.

On a real job, look at the GPU's utilization, the share of time in which it is working ([[Monitoring GPUs]]). If it drops again and again, and rises when you add workers, the GPU was waiting for data.

<figure class="nb-fig">
<img src="/assets/img/notebook/pytorch-essentials-dataloader-memory.png" alt="Two panels. a: images per second against num_workers (0, 1, 2, 4, 8, 16) on a log scale. Loader alone: 739, 632, 1,279, 2,616, 5,267 and 7,825, close to a dashed line of linear scaling from 1 worker. With a 50 ms training step per batch: 465 with 0 workers, 618 with 1, then flat at about 1,050 to 1,090 from 2 workers on, under a dotted ceiling at 1,280 images per second. b: extra process memory over 60 validation batches. With total += loss it rises in a straight line to 1,921 MiB; with total += loss.item() it moves between about 73 and 113 MiB, and with torch.no_grad() it stays flat at about 72 MiB." width="680" loading="lazy">
<figcaption>Figure 3. Two measurements on a server CPU. (a) Images per second from a <code>DataLoader</code> as workers are added. Blue: loading only. Orange: with a pretend training step of 50 ms, which caps the rate at 1,280. Dashed: what it would be if every worker loaded as many images as the first. (b) Memory of a validation loop, explained in <a href="#common-bugs">Common bugs</a>: adding up the loss <em>tensors</em> keeps every batch's graph alive (1,921 MiB after 60 batches); <code>loss.item()</code> or <code>torch.no_grad()</code> keeps memory flat. <a href="#figure-3-numbers">All the numbers</a>
<span class="nb-credit">Data: synthetic images and inputs, timed on a server CPU (PyTorch 2.14, 128-core server, CPU only). Figure drawn for this notebook.</span></figcaption>
</figure>

## Train and eval modes

Two common layers behave differently during training and evaluation, and `model.train()` / `model.eval()` switch all of them in the model at once:

- **Dropout** in training mode sets each activation (each output number of the layer before it) to 0 with probability $$p$$, and multiplies the others by $$1/(1-p)$$. With $$p = 0.2$$, about 8 of 10 activations stay, and each is multiplied by 1 / 0.8 = 1.25. Since 8 · 1.25 = 10, the sum stays the same on average. In eval mode dropout does nothing. If you evaluate in training mode, part of the network is missing at random, so the predictions are usually a little worse, and two evaluations of the same model give different results.
- **Batch normalization** in training mode subtracts the mean of the current batch from each activation and divides by the batch's standard deviation. It also updates a running average of the mean and of the variance: by default, the new average is 0.9 times the old one plus 0.1 times the value of this batch. In eval mode it uses these averages, so a prediction does not depend on the other examples in the batch. If you forget `eval()`, your validation results depend on which examples share a batch, and every validation pass also changes the running averages.

`model.eval()` does **not** turn off gradient tracking, and `torch.no_grad()` does **not** switch layers to eval mode. A validation loop, which measures the model on examples it was not trained on, needs both. The loss function returns the average over a batch, so the loop multiplies it by the number of examples in the batch, adds up, and divides by the number of all examples at the end. Without this, a smaller last batch would count as much as a full one:

```python
model.eval()
correct, total_loss = 0, 0.0
with torch.no_grad():
    for tokens, labels in val_loader:
        tokens, labels = tokens.to(device), labels.to(device)
        logits = model(tokens)
        total_loss += loss_fn(logits, labels).item() * len(labels)   # .item(): a Python float
        correct += (logits.argmax(dim=1) == labels).sum().item()
n = len(val_loader.dataset)
print(f"val loss {total_loss / n:.3f}, val acc {correct / n:.3f}")
model.train()                                    # back to training mode before the next epoch
```

## Saving and loading checkpoints

A *checkpoint* is a file with the state of a training run, so that you can use the model later or continue the training. Save state dicts, not whole model objects. A state dict contains only names and tensors, so you can still load it after you move the model's code to another file. A whole model saved as an object contains the name of its class and of the file the class was in, and loading fails if either has changed. To continue training you need more than the weights: the optimizer state (Adam's running averages), the scheduler, and the number of the epoch or step. Save the states of the random-number generators too if the continued run should make the same random choices as an uninterrupted one.

```python
checkpoint = {
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "scheduler": scheduler.state_dict(),
    "epoch": epoch,
    "config": config,                      # the hyperparameters, as a plain dict
}
torch.save(checkpoint, "runs/exp42/last.pt")

# later, possibly on another machine: first build the model, optimizer and scheduler as before, then
checkpoint = torch.load("runs/exp42/last.pt", map_location="cpu")
model.load_state_dict(checkpoint["model"])
optimizer.load_state_dict(checkpoint["optimizer"])
scheduler.load_state_dict(checkpoint["scheduler"])
start_epoch = checkpoint["epoch"] + 1
```

**Load in the right order.** `map_location="cpu"` loads tensors to the CPU even if they were saved from a GPU, which avoids errors on a machine without that GPU. `load_state_dict` then copies the values to the device where the parameters already are. So move the model to its device and create the optimizer first, as in the training loop, and load after that. If you call `model.to(device)` only after `optimizer.load_state_dict`, Adam's averages stay on the CPU while the parameters are on the GPU, and the next `optimizer.step()` fails.

**Be careful with files from strangers.** A checkpoint is stored with pickle, and loading a pickle file can run code that someone has hidden in it. Since PyTorch 2.6, `torch.load` defaults to `weights_only=True`, which accepts only tensors and basic Python types such as numbers, strings and dictionaries. This makes it much harder for a malicious checkpoint to run code, but not impossible (one hole was closed only in PyTorch 2.10), so keep PyTorch up to date. Checkpoints that contain other objects need `weights_only=False`, and only for files you trust.

**Do not overwrite the last good file directly.** Write to a temporary name first, such as `last.tmp`, and then rename it to `last.pt`. If the job is killed while it is writing, only the temporary file is broken and the old `last.pt` is still complete ([[tmux and Long-Running Jobs]] and [[Job Schedulers and Slurm]] are about jobs that get killed).

`load_state_dict` is strict by default: if a name in the file is missing in the model, or the other way round, it raises an error. The error protects you, because a layer that was not loaded would keep its random starting weights. One common cause is a prefix. To train on several GPUs, a model is wrapped in `DataParallel` or `DistributedDataParallel`, and all its names then start with `module.`, so `head.weight` becomes `module.head.weight`. `torch.compile` adds `_orig_mod.` in the same way. Remove the prefix from the names. Do not pass `strict=False`: it skips every name that does not match without raising an error, and here that is all of them.

## Moving to the GPU

An operation runs where its inputs are, and all its inputs must be on the same device. For your code this means:

- create a `device` once and move the model with `model.to(device)` (modules move in place; tensors return a moved copy, so write `x = x.to(device)`);
- move every batch inside the loop;
- create new tensors on the right device directly: `torch.zeros(n, device=device)`, or `torch.zeros_like(x)` to copy the device and dtype of `x`.

GPU calls are **asynchronous**: Python puts each operation in a queue for the GPU and goes on to the next line before the GPU has finished. It waits only when it needs a result on the CPU, as in `.item()`, `.cpu()` and `print(tensor)`, or when you call `torch.cuda.synchronize()`. This matters in two cases:

- **Logging.** A `.item()` in every step makes Python wait in every step. Log every 50 steps, for example, instead.
- **Measuring time.** If you read the clock right after `model(x)`, you measure how long it took to queue the work, not to do it. Call `torch.cuda.synchronize()` before you read the clock.

Three other notes continue from here. [[CUDA, Drivers and Python Environments]] is about installing PyTorch so that it finds the GPU. [[Mixed-Precision Training]] is about using 16-bit numbers. [[Kernels and Compilers]] explains `model = torch.compile(model)`, which often makes the same loop faster by merging several small GPU operations into one.

## Common bugs

Most of these train without an error message and give a wrong or worse model. Two kinds stop the run: dtype and device bugs usually raise an error, and losses kept as tensors can fill the memory.

**Forgetting `zero_grad()`.** `.grad` then holds the sum of the gradients of all steps so far. If the gradient is about the same in each step, the 100th step of SGD is 100 times as large as it should be. And since most of the sum comes from old steps, it keeps pointing in the old direction after the right direction has changed. Adam divides by the size of the gradient, so its steps stay small, but they also follow the old gradients. The loss jumps up and down or grows without limit.

**Forgetting `model.eval()`** during validation: dropout stays on and batch norm uses batch statistics, so validation scores change from one evaluation to the next and are usually lower than they should be. The opposite mistake is not calling **`model.train()`** again afterwards: training then continues with dropout off.

**Shape broadcasting in the loss.** A regression model (one that predicts a number, such as a price) outputs shape `(8, 1)` for a batch of 8, and the targets have shape `(8,)`. In `pred - target`, the targets count as `(1, 8)`, both sides are repeated, and the result has shape `(8, 8)`: every prediction minus every target, 64 differences instead of 8. Their mean is a single number that still goes down during training, so nothing looks wrong. But it is lowest when every prediction equals the average of the targets, so the model learns to ignore its input. PyTorch's own `F.mse_loss` prints a warning in this case; a hand-written loss does not. `pred.squeeze(1)` removes the dimension of size 1. You can also add `assert pred.shape == target.shape`, which stops the program if the shapes differ:

```python
pred, target = torch.randn(8, 1), torch.randn(8)
print((pred - target).shape)          # torch.Size([8, 8]), not [8]
loss = ((pred.squeeze(1) - target) ** 2).mean()
```

**dtype mismatch.** If you add an int64 and a float32 tensor, PyTorch turns the integers into floats for you. Many functions do not: a matrix product of int64 and float32 raises an error, and `nn.CrossEntropyLoss` wants class labels as int64 numbers (0, 1, 2, ...), not as floats. Images are loaded as uint8, whole numbers from 0 to 255 in 8 bits. A larger result starts again from 0, so 200 + 100 gives 300 − 256 = 44, without an error. So convert images to float, and divide by 255 to get values from 0 to 1, before you calculate with them. The dataset's `__getitem__` is a good place for this.

**Data on different devices.** "Expected all tensors to be on the same device" means one tensor stayed on the CPU: often a tensor created inside `forward` with `torch.tensor(...)` without `device=`, or a constant tensor that the model uses, such as a fixed mask (true/false values that say which positions to use). Inside a module, register such constants as buffers (`self.register_buffer("w", w)`), so that `model.to(device)` moves them too.

**Leaking graphs by accumulating losses as tensors.** If `loss` is a tensor, so is `total`, and `total += loss` is an operation that autograd records. `total` is then connected to the graph of every loss added to it, and Python cannot free a graph that is still connected to something. In a validation loop without `torch.no_grad()`, each graph holds the activations of its batch. In Figure 3b that is about 32 MiB more for each batch, so 60 batches add 60 · 32 = 1,920 MiB, until at some point the memory is full. In a training loop, `backward()` has already freed the activations, but the nodes of the graph remain, so the memory still grows a little with each step. Accumulate `loss.item()` (a Python number) or `loss.detach()` (a tensor cut out of its graph), and run evaluation under `torch.no_grad()`.

**Applying softmax twice.** Putting `softmax` in the model and then using `nn.CrossEntropyLoss` (which applies log-softmax itself) still trains, but badly. The loss then receives probabilities, which lie between 0 and 1, and treats them as logits. Take 4 classes and a model that is completely sure and right: its probabilities are 1, 0, 0, 0. The second softmax turns them into 0.48, 0.17, 0.17, 0.17, so the loss is −ln 0.475 ≈ 0.74 where it should be 0. The gradients become small as well, and learning is slow. Return logits.

[[Debugging Training]] has the general method for finding bugs that are not in this list. It starts with two tests: whether the loss before training has the value you expect, and whether the model can learn a single batch by heart.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">`a = torch.arange(6.0).reshape(2, 3)` and `b = a[0]`. You run `b[1] = 7`. What is `a` now, and why?</summary>

`a` is `[[0, 7, 2], [3, 4, 5]]`. Indexing a row returns a view that shares memory with `a`, so writing into `b` writes into `a`. Use `a[0].clone()` if you need an independent copy.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In the example of Figure 1, you compute `L` and call `L.backward()` twice in a row, building the graph anew each time, without clearing gradients. What is `w.grad`?</summary>

**16.** Each backward pass adds its gradient (8) to `w.grad`, and nothing clears it in between, so it holds 8 + 8. This is why the training loop calls `optimizer.zero_grad()` once per step.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A colleague wraps their validation loop in `torch.no_grad()` but never calls `model.eval()`. Their model has dropout and batch norm. What goes wrong?</summary>

No graph is built, so memory is fine, but dropout still drops activations and batch norm still normalizes with batch statistics and updates its running averages. Validation scores change from one evaluation to the next, are usually too low, and depend on which examples share a batch. Each validation pass also changes the averages that batch norm will use later. `no_grad` and `eval` do different jobs; you need both.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Training is slow and `nvidia-smi` shows the GPU at 30% utilization with dips to 0. The DataLoader has `num_workers=0`. What do you try first, and how do you know it helped?</summary>

Loading is likely the bottleneck: with 0 workers the main process decodes and augments each batch while the GPU waits. Set `num_workers` to 4, for example (and `pin_memory=True`); if the steps per second rise and the dips disappear, loading was the problem. Once loading outruns the step time, more workers add nothing (Figure 3a).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your checkpoint has the model's `state_dict` only. After resuming, the loss jumps up for a few hundred steps before settling. What was missing?</summary>

The optimizer state, most likely, and possibly the scheduler. Adam restarts with empty running averages. In its first step it then changes almost every parameter by about the full learning rate, however small the gradient is, which disturbs the trained weights until the averages have filled up again. And a scheduler that restarts from step 0 may repeat its warm-up (the phase at the start in which the learning rate rises from a small value) or jump to the wrong learning rate. Save and load `optimizer.state_dict()`, the scheduler's state dict and the step counter with the model.

</details>

## Learn more

- [PyTorch tutorials, "Learn the Basics"](https://pytorch.org/tutorials/beginner/basics/intro.html): tensors, datasets and data loaders, building a model, autograd, the optimization loop, and saving models, one short page each.
- [Autograd mechanics](https://pytorch.org/docs/stable/notes/autograd.html): how the graph is recorded, when gradients are tracked, in-place operations, and `no_grad` versus `inference_mode`.
- [torch.utils.data documentation](https://pytorch.org/docs/stable/data.html): map-style and iterable datasets, samplers, collate functions, workers, memory pinning, and randomness in workers.
- [Saving and loading models](https://pytorch.org/tutorials/beginner/saving_loading_models.html): state dicts, checkpoints for resuming, `map_location`, and loading across devices.
- Paszke et al., [PyTorch: An Imperative Style, High-Performance Deep Learning Library](https://arxiv.org/abs/1912.01703) (NeurIPS 2019): the design behind eager execution, the autograd engine and the memory allocator.

<div class="nb-fignote" id="figure-3-numbers" markdown="1">

**Figure 3: all the numbers.** Two measurements on a server CPU.

(a) Images per second delivered by a <code>DataLoader</code> for a dataset of 2,000 JPEG images (256 × 256), where <code>\_\_getitem\_\_</code> decodes one image, takes a random 224 × 224 crop, flips it at random and normalizes it; batches of 64, median of three runs, log scale. Blue: the loop does nothing with the batches. Orange: the loop waits 50 ms per batch, standing in for a training step on a GPU, which caps it at 64 / 0.05 = 1,280 images per second. Dashed: perfect linear scaling from one worker.

(b) Extra memory of a validation loop over 60 batches of 512 examples through an MLP (a plain network of fully connected layers) with three layers, 1,024 inputs, two hidden layers of 4,096 and 10 outputs, in eval mode, without <code>torch.no\_grad()</code> unless stated. Adding each batch's loss tensor to a running total keeps every batch's graph, with its saved activations, alive: the process grows by about 32 MiB per batch, to 1,921 MiB after 60 batches. Adding <code>loss.item()</code> instead lets each graph be freed as soon as the next batch replaces it, so after the first few batches memory only moves between about 73 and 113 MiB. <code>torch.no\_grad()</code> never builds a graph and stays at about 72 MiB.

</div>
