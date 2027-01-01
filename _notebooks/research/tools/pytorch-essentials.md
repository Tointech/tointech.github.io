---
title: PyTorch Essentials
updated: 2027-01-01
order: 3
tags: [tools, pytorch, training]
aliases: [PyTorch, Autograd, Training Loop, DataLoader]
---

> **Why it matters.** Almost every model in this notebook is trained with a few dozen lines of PyTorch: tensors, a module, a loss, an optimizer, a data loader and a loop. Those lines hide a lot of machinery. Autograd records every operation so that one call computes all the gradients; the data loader runs worker processes in the background; a module switches behaviour between training and evaluation. When you know what each line does, most training bugs become easy to spot, and many of them are one missing line.

**Builds on:** [[Backpropagation]] · [[Stochastic Gradient Descent]] · [[Neural Networks]] · [[Matrices]]<br>**Leads to:** [[Debugging Training]] · [[Experiment Tracking and Reproducibility]] · [[Mixed-Precision Training]] · [[CUDA, Drivers and Python Environments]] · [[Data Parallelism]]
{: .nb-path}

## Tensors

A **tensor** is an n-dimensional array of numbers, like a NumPy array, with two extra powers: it can live on a GPU, and it can remember how it was computed so that gradients flow back through it. Every tensor has three properties you should always be able to name:

- **shape**: the size of each dimension, e.g. `(32, 3, 224, 224)` for a batch of 32 RGB images of 224 × 224 pixels;
- **dtype**: the number type, e.g. `torch.float32` (the default for floats), `torch.int64` (the default for integers, used for class labels and token IDs), `torch.bfloat16` or `torch.float16` for [[Mixed-Precision Training]], `torch.bool` for masks;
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

Operations between tensors follow NumPy's **broadcasting** rules: shapes are aligned from the right, and a dimension of size 1 is stretched to match the other. A tensor of shape `(32, 10)` plus one of shape `(10,)` adds the vector to every row. Broadcasting is convenient and also the source of a classic bug, shown in [Common bugs](#common-bugs).

### Views and copies

A tensor is a block of memory plus a recipe to read it: a shape and **strides** (how many elements to skip to move one step along each dimension). Take the 2 × 3 tensor `[[0, 1, 2], [3, 4, 5]]`. In memory it is one row of numbers, `0 1 2 3 4 5`. Moving one row down skips 3 elements and moving one column right skips 1, so its strides are `(3, 1)`. To transpose it, PyTorch leaves the memory alone and swaps the recipe: shape `(3, 2)`, strides `(1, 3)`.

Several operations only change the recipe and share the memory. They are **views**: `view`, `reshape` when it can, slicing like `x[:, 0]`, `transpose`, `permute`, `squeeze`, `unsqueeze`, `expand`. Writing into a view changes the original:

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

`view` never copies and fails when it cannot avoid copying; `reshape` returns a view when possible and a copy otherwise; `contiguous()` makes a copy laid out row by row; `clone()` always copies. Functions whose name ends in an underscore work **in place** (`x.add_(1)`, `x.zero_()`): they change the tensor itself instead of returning a new one. In-place operations save memory but can break autograd when they overwrite a value the backward pass still needs; PyTorch then raises an error about a variable "modified by an inplace operation". Avoid them in model code unless you know why you need them.

## Autograd

Training needs the gradient of the loss with respect to every parameter. [[Backpropagation]] computes all of them in one backward sweep through the computation graph, and PyTorch builds that graph for you as your code runs. Mark a tensor with `requires_grad=True`, and every operation that uses it records itself: the result gets a `grad_fn`, a node that knows how to pass gradients back to its inputs. Calling `.backward()` on a scalar walks this graph from the end to the start, applying the [[Chain Rule]] at each node, and adds each leaf's gradient into its `.grad` field.

**By hand.** Take one weight, one bias and one training example: input $$x = 2$$, target $$t = 5$$, prediction $$y = wx + b$$ and squared error $$L = (y - t)^2$$, at $$w = 3$$, $$b = 1$$.

1. Forward: $$wx = 6$$, $$y = 7$$, $$y - t = 2$$, $$L = 4$$.
2. Backward, starting from $$\partial L / \partial L = 1$$: $$\partial L / \partial (y - t) = 2(y - t) = 4$$. Subtraction and addition pass the gradient through unchanged, so $$\partial L / \partial y = 4$$ and $$\partial L / \partial b = 4$$.
3. Multiplication sends to each input the gradient times the other input: $$\partial L / \partial w = 4 \cdot x = 8$$.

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

Four facts about autograd explain most of what follows.

**Gradients accumulate.** `.backward()` *adds* into `.grad`; it does not overwrite. Run the two lines that compute `L` and call `L.backward()` again, and `w.grad` becomes 16. Accumulation is deliberate: a parameter used in several places receives the sum of its gradients, and you can add gradients over several small batches before one optimizer step (gradient accumulation). But it means you must clear the gradients before each new step, which is what `optimizer.zero_grad()` does.

**The graph is freed after backward.** To save memory, `.backward()` releases the intermediate values stored for the backward pass. Calling it twice on the same graph raises an error unless the first call passed `retain_graph=True`, which you rarely need.

**`torch.no_grad()` turns recording off.** Inside `with torch.no_grad():` no graph is built, results have `requires_grad=False`, and the forward pass uses less memory because nothing is kept for a backward pass. Use it for evaluation and for any manual update of parameters. `torch.inference_mode()` is a stricter, slightly faster version for pure inference.

**`.detach()` cuts a tensor out of the graph** (same values, no history), and `.item()` turns a one-element tensor into a plain Python number. Use them whenever you keep a value for logging.

## Modules and parameters

A model is an `nn.Module`. You declare its layers in `__init__` and say how to combine them in `forward`. Every layer assigned as an attribute registers its **parameters** (tensors with `requires_grad=True`), so `model.parameters()` finds all of them for the optimizer. Here is a small text classifier that averages the [[Embeddings]] of a document's tokens and maps the average to class scores:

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

Call the model as `model(tokens)`, not `model.forward(tokens)`: the call also runs any **hooks**, extra functions attached to a module, which `forward` alone would skip. The model returns **logits**, raw scores; `nn.CrossEntropyLoss` applies the log-[[Softmax]] itself, so do not put a softmax at the end of the model ([[Loss Functions]] explains why the combined version is numerically safer).

A module's **`state_dict()`** is an ordered dictionary from names such as `head.weight` to tensors: all the parameters plus the **buffers**, state that is saved but not trained, such as the running mean and variance of a batch-norm layer. Saving and loading models works on state dicts.

## The training loop, step by step

Training is [[Stochastic Gradient Descent]] written out. Each step takes one mini-batch and does five things:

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
<figcaption>Figure 2. One training step and what each line changes. Steps 1 and 2 build the graph, step 3 clears the gradients left by the previous step, step 4 fills them, and step 5 is the only line that changes the weights. Step 3 may sit anywhere before step 4 (many codebases call it first in the loop); what matters is that it runs once per update.</figcaption>
</figure>

Each line has a reason:

- **`model.train()`** sets the training behaviour of layers such as dropout and batch norm ([below](#train-and-eval-modes)). It does not train anything.
- **`.to(device)`** for the batch: the model and its inputs must be on the same device.
- **Forward and loss** build the graph. The loss must be a scalar to call `.backward()` on it; losses average over the batch by default (`reduction="mean"`).
- **`optimizer.zero_grad()`** clears the old gradients. Since PyTorch 2.0 it sets them to `None` rather than to zero tensors, which saves memory and a kernel launch.
- **`loss.backward()`** computes $$\partial L / \partial p$$ for every parameter and stores it in `p.grad`.
- **`optimizer.step()`** reads `p.grad` and updates `p` in place. Plain SGD does $$p \leftarrow p - \eta\, \partial L / \partial p$$; AdamW also keeps two running averages per parameter ([[Momentum and Adam]]), part of the optimizer's state.

The optimizer holds references to the parameter tensors it was given. Move the model to its device *before* creating the optimizer, so that the optimizer refers to the tensors that are actually trained. A learning-rate scheduler, if any, is stepped after `optimizer.step()`, once per step or per epoch as its documentation says. Validation is a separate loop with the model in eval mode and gradients off, shown in the next sections.

## Datasets and DataLoaders

A **`Dataset`** answers two questions: how many examples are there (`__len__`) and what is example `i` (`__getitem__`). It typically reads a file, decodes it, applies augmentations and returns tensors. A **`DataLoader`** turns a dataset into an iterator of mini-batches:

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

- **`batch_size`**: examples per step. The default **collate** function stacks the returned tensors into one batch tensor, so every example must have the same shape (variable-length text needs padding or a custom `collate_fn`).
- **`shuffle=True`** draws a new random order every epoch. Use it for training and never for evaluation. Its randomness comes from PyTorch's global generator, or from a `generator=` you pass, which matters for [[Experiment Tracking and Reproducibility|reproducibility]].
- **`num_workers`**: the number of worker *processes* that call `__getitem__` in parallel while the main process trains. With the default 0, loading happens in the main process and the GPU waits during it.
- **`pin_memory=True`** returns batches in page-locked CPU memory, from which the copy to the GPU is faster and can overlap with computation (`.to(device, non_blocking=True)`).
- **`drop_last=True`** drops a final incomplete batch, which avoids one odd-sized step (and a batch-norm error on a batch of one).
- **`persistent_workers=True`** keeps the workers alive between epochs instead of restarting them.

**Workers import your script again.** On macOS and Windows, and on Linux since Python 3.14, a worker does not start as a copy of the main process. It imports your training script, and it receives the dataset by **pickling**: Python turns the dataset object into bytes, sends them, and rebuilds the object in the worker. Three rules follow:

- **Put the code that builds the model and starts training under `if __name__ == "__main__":`.** Without it, every worker tries to start a training run of its own, and Python stops with a `RuntimeError`.
- **Keep the dataset picklable.** Define its class at the top level of a file, and do not pass a `lambda` as a transform.
- **Keep large arrays out of the dataset object**, because each worker holds its own copy of it. Put them in memory-mapped files, which are read from disk as needed, and let each worker open the file itself on first use. A map opened in `__init__` is pickled too, and so copied in full to every worker.

How many workers? Enough that loading keeps up with training. Figure 3a measures a typical image pipeline (decode a JPEG, random crop, flip, normalize) on a server CPU, with batches of 64 images.

**Loading alone** (blue). The main process loads about 740 images per second. One worker is slightly slower (630), because every batch now has to be handed over from another process, but from there throughput grows almost linearly: 1,280 images per second with 2 workers, 2,620 with 4, 5,270 with 8 and 7,830 with 16.

**With a training step of 50 ms per batch** (orange). Now the loader only has to stay ahead of the step.

- With `num_workers=0` the two costs add up: each batch takes almost 90 ms to load and then 50 ms to train. The loop manages only 460 images per second.
- From 2 workers on, loading overlaps with the step, and the step sets the speed. At 50 ms per batch, no loop can pass $$64 / 0.05 = 1280$$ images per second. The main process also spends about 10 ms taking each 38.5 MB batch from a worker, so the loop runs at about 1,060. More workers bring nothing.

The quick check on a real job: if the GPU's utilization ([[Monitoring GPUs]]) drops periodically and rises when you add workers, loading was the bottleneck.

<figure class="nb-fig">
<img src="/assets/img/notebook/pytorch-essentials-dataloader-memory.png" alt="Two panels. a: images per second against num_workers (0, 1, 2, 4, 8, 16) on a log scale. Loader alone: 739, 632, 1,279, 2,616, 5,267 and 7,825, close to a dashed line of linear scaling from 1 worker. With a 50 ms training step per batch: 465 with 0 workers, 618 with 1, then flat at about 1,050 to 1,090 from 2 workers on, under a dotted ceiling at 1,280 images per second. b: extra process memory over 60 validation batches. With total += loss it rises in a straight line to 1,921 MiB; with total += loss.item() it moves between about 73 and 113 MiB, and with torch.no_grad() it stays flat at about 72 MiB." width="680" loading="lazy">
<figcaption>Figure 3. Two measurements on a server CPU. (a) Images per second from a <code>DataLoader</code> as workers are added. Blue: loading only. Orange: with a pretend training step of 50 ms, which caps the rate at 1,280. Dashed: perfect scaling. (b) Memory of a validation loop: adding up the loss <em>tensors</em> keeps every batch's graph alive (1,921 MiB after 60 batches); <code>loss.item()</code> or <code>torch.no_grad()</code> keeps memory flat. <a href="#figure-3-numbers">All the numbers</a>
<span class="nb-credit">Data: synthetic images and inputs, timed on a server CPU (PyTorch 2.14, 128-core server, CPU only). Figure drawn for this notebook.</span></figcaption>
</figure>

## Train and eval modes

Two common layers behave differently during training and evaluation, and `model.train()` / `model.eval()` switch them (recursively, for every submodule):

- **Dropout** in training mode zeroes each activation with probability $$p$$ and multiplies the survivors by $$1/(1-p)$$, so the expected value is unchanged. In eval mode it does nothing. Evaluate in training mode and your predictions are noisy and slightly worse, and two evaluations of the same model disagree.
- **Batch normalization** in training mode normalizes with the mean and variance of the current batch, and updates running averages of them (with momentum 0.1 by default). In eval mode it uses the running averages, so a prediction does not depend on the other examples in the batch. Forget `eval()` and your validation results depend on the batch size and composition, and every validation pass also changes the running statistics.

`model.eval()` does **not** turn off gradient tracking, and `torch.no_grad()` does **not** switch layers to eval mode. A validation loop needs both:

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

Save state dicts, not whole model objects. A state dict is just named tensors, so it survives refactoring of your code, while pickling a whole model ties the file to the exact class and module path. To resume training you need more than the weights: the optimizer state (Adam's running averages), the scheduler, the epoch or step counter, and ideally the random-number-generator states.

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

**Load in the right order.** `map_location="cpu"` loads tensors to the CPU even if they were saved from a GPU, which avoids errors on a machine without that GPU. `load_state_dict` then copies the values to the device where the parameters already are. So move the model to its device and create the optimizer first, as in the training loop, and load after that. If you call `model.to(device)` only after `optimizer.load_state_dict`, Adam's averages stay on the CPU and the next `optimizer.step()` fails.

**Be careful with files from strangers.** A checkpoint is a pickle file, and unpickling can run code. Since PyTorch 2.6, `torch.load` defaults to `weights_only=True`, which only unpickles tensors and basic Python types. This makes it much harder for a malicious checkpoint to run code, but not impossible (one hole was closed only in PyTorch 2.10), so keep PyTorch up to date. Checkpoints that contain other objects need `weights_only=False`, and only for files you trust.

**Do not overwrite the last good file directly.** Write to a temporary name and rename, so that a job killed mid-write does not leave a corrupt `last.pt` ([[tmux and Long-Running Jobs]] and [[Job Schedulers and Slurm]] are about jobs that get killed).

`load_state_dict` is strict by default: a missing or unexpected key raises an error. That is a feature. If you load a checkpoint saved from a model wrapped in `DataParallel` or `DistributedDataParallel`, the keys start with `module.` (with `_orig_mod.` for a model wrapped by `torch.compile`); strip the prefix rather than passing `strict=False`, which would silently skip every mismatched layer.

## Moving to the GPU

The device rule is simple: an operation runs where its inputs are, and all inputs must be on the same device. In practice:

- create a `device` once and move the model with `model.to(device)` (modules move in place; tensors return a moved copy, so write `x = x.to(device)`);
- move every batch inside the loop;
- create new tensors on the right device directly: `torch.zeros(n, device=device)`, or `torch.zeros_like(x)` to copy the device and dtype of `x`.

GPU calls are **asynchronous**: Python queues kernels and moves on. The program only waits when it needs a result on the CPU: `.item()`, `.cpu()`, `print(tensor)`, or `torch.cuda.synchronize()`. Two consequences. A `.item()` in every step forces a wait every step, so log every few dozen steps instead. And timings without a synchronization measure only how fast Python queued the work. Everything about setting up CUDA itself (drivers, versions, which wheel to install) is in [[CUDA, Drivers and Python Environments]]; running in 16-bit precision is [[Mixed-Precision Training]]; and `model = torch.compile(model)`, which often makes the same loop faster by merging small operations into larger kernels, is explained in [[Kernels and Compilers]].

## Common bugs

Most of these train without an error message and give a wrong or worse model. The dtype and device bugs usually stop the run with an error, and leaked graphs end it when memory runs out.

**Forgetting `zero_grad()`.** Gradients from every past step pile up in `.grad`, so each step moves along the sum of all past gradients. With SGD that is effectively a huge, growing learning rate in a stale direction. Adam rescales its steps, so they stay small, but they still follow the old gradients. The loss behaves erratically or diverges.

**Forgetting `model.eval()`** during validation: dropout stays on and batch norm uses batch statistics, so validation scores are noisy and lower than they should be. Forgetting to call **`model.train()`** again afterwards is the mirror bug: training continues with dropout off.

**Shape broadcasting in the loss.** A regression model outputs `(batch, 1)` and the targets have shape `(batch,)`. Then `pred - target` has shape `(batch, batch)`: every prediction is compared with every target, and the mean of that matrix is a smooth, wrong loss that still goes down. `F.mse_loss` warns about it; a hand-written loss does not. Fix it with `pred.squeeze(1)` and assert shapes in the loss:

```python
pred, target = torch.randn(8, 1), torch.randn(8)
print((pred - target).shape)          # torch.Size([8, 8]), not [8]
loss = ((pred.squeeze(1) - target) ** 2).mean()
```

**dtype mismatch.** Arithmetic between an int64 and a float32 tensor promotes to float, but many functions refuse to mix: a matrix product of int64 and float32 raises an error, and `nn.CrossEntropyLoss` wants int64 class indices, not float labels. Images loaded as uint8 must be converted (and scaled) to float before the model; integer division or overflow in uint8 arithmetic (`200 + 100` wraps to 44) gives silent nonsense. Convert explicitly at the boundary, in the dataset.

**Data on different devices.** "Expected all tensors to be on the same device" means one tensor stayed on the CPU: often a tensor created inside `forward` with `torch.tensor(...)` without `device=`, or a constant such as class weights for the loss. Register such constants as buffers (`self.register_buffer("w", w)`), so `model.to(device)` moves them too.

**Leaking graphs by accumulating losses as tensors.** `total += loss` keeps a reference to `loss`, and through it to its graph. In a training loop, `backward()` has already freed each step's saved activations, but the graph's nodes stay chained to `total`, so memory creeps up step after step; in a validation loop without `torch.no_grad()` it keeps every batch's activations, and memory grows with each batch until the process runs out (Figure 3b: about 32 MiB more per batch for a mid-sized MLP). Accumulate `loss.item()` (a Python number) or `loss.detach()` (a tensor cut out of its graph), and run evaluation under `torch.no_grad()`.

**Applying softmax twice.** Putting `softmax` in the model and then using `nn.CrossEntropyLoss` (which applies log-softmax itself) still trains, but the gradients are squashed and learning is slow. Return logits.

[[Debugging Training]] has the general method for finding the bugs this list misses: check the loss at step 0, overfit one batch, and watch the right signals.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">`a = torch.arange(6.0).reshape(2, 3)` and `b = a[0]`. You run `b[1] = 7`. What is `a` now, and why?</summary>

`a` is `[[0, 7, 2], [3, 4, 5]]`. Indexing a row returns a view that shares memory with `a`, so writing into `b` writes into `a`. Use `a[0].clone()` if you need an independent copy.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In the example of Figure 1, you compute `L` and call `L.backward()` twice in a row, building the graph anew each time, without clearing gradients. What is `w.grad`?</summary>

**16.** Each backward pass adds its gradient (8) to `w.grad`; nothing resets it. This is why the training loop calls `optimizer.zero_grad()` once per step.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A colleague wraps their validation loop in `torch.no_grad()` but never calls `model.eval()`. Their model has dropout and batch norm. What goes wrong?</summary>

No graph is built, so memory is fine, but dropout still drops activations and batch norm still normalizes with batch statistics and updates its running averages. Validation scores are noisy, usually too low, depend on the batch size, and each validation pass changes the model's batch-norm state. `no_grad` and `eval` do different jobs; you need both.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Training is slow and `nvidia-smi` shows the GPU at 30% utilization with dips to 0. The DataLoader has `num_workers=0`. What do you try first, and how do you know it helped?</summary>

Loading is likely the bottleneck: with 0 workers the main process decodes and augments each batch while the GPU waits. Set `num_workers` to several workers (and `pin_memory=True`); if the steps per second rise and the dips disappear, loading was the problem. Once loading outruns the step time, more workers add nothing (Figure 3a).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your checkpoint has the model's `state_dict` only. After resuming, the loss jumps up for a few hundred steps before settling. What was missing?</summary>

The optimizer state, most likely, and possibly the scheduler. Adam restarts with zero running averages, so its first steps are badly scaled, and a scheduler that restarts from step 0 may rerun warm-up or jump to the wrong learning rate. Save and load `optimizer.state_dict()`, the scheduler's state dict and the step counter with the model.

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

(b) Extra memory of a validation loop over 60 batches of 512 examples through a three-layer MLP (1024-4096-4096-10) in eval mode, without <code>torch.no\_grad()</code> unless stated. Adding each batch's loss tensor to a running total keeps every batch's graph, with its saved activations, alive: the process grows by about 32 MiB per batch, to 1,921 MiB after 60 batches. Adding <code>loss.item()</code> instead lets each graph be freed as soon as the next batch replaces it, so after the first few batches memory only moves between about 73 and 113 MiB. <code>torch.no\_grad()</code> never builds a graph and stays at about 72 MiB.

</div>
