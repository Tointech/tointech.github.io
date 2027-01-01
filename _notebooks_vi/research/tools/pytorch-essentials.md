---
title: PyTorch Essentials
subtitle: "Những kiến thức PyTorch cốt lõi"
updated: 2027-01-01
order: 3
tags: [tools, pytorch, training]
aliases: [PyTorch, Autograd, Training Loop, DataLoader]
---

> **Vì sao quan trọng?** Gần như mọi mô hình trong notebook này đều được huấn luyện bằng vài chục dòng PyTorch: tensor, một module, một hàm mất mát, một optimizer, một data loader và một vòng lặp. Mấy dòng đó che giấu khá nhiều cơ chế. Autograd ghi lại mọi phép tính để chỉ một lệnh là tính được tất cả gradient; data loader chạy các tiến trình worker ở phía sau; một module đổi cách hoạt động giữa lúc huấn luyện và lúc đánh giá. Khi bạn hiểu từng dòng làm gì, phần lớn bug khi huấn luyện trở nên dễ nhận ra, và nhiều bug trong số đó chỉ là thiếu một dòng.

**Cần biết trước:** [[Backpropagation]] · [[Stochastic Gradient Descent]] · [[Neural Networks]] · [[Matrices]]<br>**Đọc tiếp:** [[Debugging Training]] · [[Experiment Tracking and Reproducibility]] · [[Mixed-Precision Training]] · [[CUDA, Drivers and Python Environments]] · [[Data Parallelism]]
{: .nb-path}

## Tensor {#tensors}

**Tensor** là một mảng số n chiều, giống mảng NumPy, nhưng có thêm hai khả năng: nó có thể nằm trên GPU, và nó có thể nhớ mình được tính ra như thế nào để gradient chảy ngược qua nó. Mỗi tensor có ba thuộc tính mà bạn luôn nên gọi tên được:

- **shape**: kích thước của từng chiều, ví dụ `(32, 3, 224, 224)` cho một batch gồm 32 ảnh RGB kích thước 224 × 224 pixel;
- **dtype**: kiểu số, ví dụ `torch.float32` (mặc định cho số thực), `torch.int64` (mặc định cho số nguyên, dùng cho nhãn lớp và ID của token), `torch.bfloat16` hoặc `torch.float16` cho [[Mixed-Precision Training]], `torch.bool` cho mask;
- **device**: nơi lưu dữ liệu, `cpu` hoặc `cuda:0` (GPU đầu tiên).

```python
import torch

x = torch.tensor([1, 2, 3])          # dtype int64, inferred from the Python ints
y = torch.tensor([1.0, 2.0])         # dtype float32
z = torch.zeros(4, 3)                # float32, shape (4, 3)
print(z.shape, z.dtype, z.device)    # torch.Size([4, 3]) torch.float32 cpu

z = z.to(torch.float16)              # convert dtype (returns a new tensor)
z = z.to("cuda")                     # copy to the GPU (only if one is available)
```

Phép toán giữa các tensor tuân theo quy tắc **broadcasting** của NumPy: shape được căn từ bên phải, và chiều nào có kích thước 1 sẽ được kéo giãn cho khớp với tensor kia. Một tensor shape `(32, 10)` cộng với một tensor shape `(10,)` nghĩa là cộng vector đó vào từng hàng. Broadcasting rất tiện, nhưng cũng là nguồn gốc của một bug kinh điển, xem ở [Các bug thường gặp](#common-bugs).

### View và bản sao {#views-and-copies}

Một tensor là một khối bộ nhớ cộng với một "công thức" để đọc nó: shape và **stride** (phải nhảy qua bao nhiêu phần tử để đi một bước theo mỗi chiều). Lấy tensor 2 × 3 `[[0, 1, 2], [3, 4, 5]]`. Trong bộ nhớ, nó là một dãy số liền nhau, `0 1 2 3 4 5`. Đi xuống một hàng phải nhảy qua 3 phần tử, đi sang phải một cột phải nhảy qua 1, nên stride của nó là `(3, 1)`. Để chuyển vị, PyTorch giữ nguyên bộ nhớ và chỉ đổi công thức: shape `(3, 2)`, stride `(1, 3)`.

Nhiều phép toán chỉ đổi công thức và dùng chung bộ nhớ. Chúng là **view**: `view`, `reshape` khi có thể, cắt lát như `x[:, 0]`, `transpose`, `permute`, `squeeze`, `unsqueeze`, `expand`. Ghi vào một view sẽ làm thay đổi tensor gốc:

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

`view` không bao giờ sao chép và sẽ báo lỗi khi không thể tránh việc sao chép; `reshape` trả về view khi được, nếu không thì trả về bản sao; `contiguous()` tạo một bản sao xếp theo từng hàng liên tiếp; `clone()` luôn sao chép. Các hàm có tên kết thúc bằng dấu gạch dưới làm việc **tại chỗ** (in place: `x.add_(1)`, `x.zero_()`): chúng thay đổi chính tensor đó thay vì trả về tensor mới. Phép toán tại chỗ tiết kiệm bộ nhớ nhưng có thể làm hỏng autograd khi ghi đè lên một giá trị mà bước backward còn cần; khi đó PyTorch báo lỗi về một biến "modified by an inplace operation". Hãy tránh chúng trong code mô hình, trừ khi bạn biết rõ vì sao mình cần.

## Autograd {#autograd}

Huấn luyện cần gradient của loss theo từng tham số. [[Backpropagation]] tính tất cả chúng trong một lượt quét ngược qua đồ thị tính toán, và PyTorch tự dựng đồ thị đó trong lúc code của bạn chạy. Đánh dấu một tensor bằng `requires_grad=True`, thế là mọi phép toán dùng đến nó đều tự ghi lại: kết quả có một `grad_fn`, tức một nút biết cách truyền gradient ngược về các đầu vào của nó. Gọi `.backward()` trên một số vô hướng (scalar) sẽ đi qua đồ thị này từ cuối về đầu, áp dụng [[Chain Rule]] tại mỗi nút, và cộng gradient của mỗi lá vào trường `.grad` của nó.

**Tính tay.** Lấy một trọng số, một bias và một mẫu huấn luyện: đầu vào $$x = 2$$, đích $$t = 5$$, dự đoán $$y = wx + b$$ và sai số bình phương $$L = (y - t)^2$$, tại $$w = 3$$, $$b = 1$$.

1. Forward: $$wx = 6$$, $$y = 7$$, $$y - t = 2$$, $$L = 4$$.
2. Backward, bắt đầu từ $$\partial L / \partial L = 1$$: $$\partial L / \partial (y - t) = 2(y - t) = 4$$. Phép trừ và phép cộng truyền gradient đi nguyên vẹn, nên $$\partial L / \partial y = 4$$ và $$\partial L / \partial b = 4$$.
3. Phép nhân gửi cho mỗi đầu vào gradient nhân với đầu vào còn lại: $$\partial L / \partial w = 4 \cdot x = 8$$.

PyTorch cho ra đúng các số đó:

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
<svg viewBox="0 0 650 250" width="650" role="img" aria-label="Đồ thị autograd của L = (w x + b − t) bình phương: các lá w, x, b, t; các nút MulBackward0, AddBackward0, SubBackward0, PowBackward0; giá trị forward 6, 7, 2, 4; gradient 1, 4, 4, 4 ngược theo chuỗi, 8 cho w và 4 cho b">
<defs><marker id="pt-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" orient="auto"><path fill="currentColor" fill-opacity="0.6" d="M0,0 L10,5 L0,10 Z"/></marker></defs>
<rect class="fm" x="20" y="40" width="96" height="44" rx="6"/><rect class="c1" x="20" y="40" width="96" height="44" rx="6"/>
<text class="tb tc" x="68" y="60">w = 3</text><text class="ts tc" x="68" y="76">requires_grad</text>
<text class="f2 tc" x="68" y="32" font-size="12" font-weight="700">w.grad = 8</text>
<rect class="fm" x="20" y="120" width="96" height="44" rx="6"/><rect class="cm" x="20" y="120" width="96" height="44" rx="6"/>
<text class="tb tc" x="68" y="140">x = 2</text><text class="ts tc" x="68" y="156">không grad</text>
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
<text class="tb tc" x="348" y="180">t = 5</text><text class="ts tc" x="348" y="196">không grad</text>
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
<text class="ts" x="20" y="244">Đen: giá trị forward, tính từ trái sang phải. Cam: ∂L/∂(nút), do L.backward() tính từ phải sang trái.</text>
</svg>
<figcaption>Hình 1. Đồ thị mà autograd ghi lại cho L = (wx + b − t)². Mỗi phép toán trên một tensor cần gradient tạo ra một nút (<code>grad_fn</code> của nó) nhớ các đầu vào của mình. <code>L.backward()</code> bắt đầu từ 1 tại L và đi ngược theo các mũi tên: phép bình phương nhân gradient với 2(y − t) = 4, phép trừ và phép cộng truyền nó đi nguyên vẹn, còn phép nhân nhân nó với đầu vào còn lại, cho 4 × 2 = 8 với w. Chỉ những lá đã yêu cầu gradient (xanh) mới có <code>.grad</code>; x và t chỉ là dữ liệu.</figcaption>
</figure>

Bốn điều về autograd giải thích phần lớn những gì sẽ nói tiếp theo.

**Gradient được cộng dồn.** `.backward()` *cộng* vào `.grad`, chứ không ghi đè. Chạy lại hai dòng tính `L` rồi gọi `L.backward()` lần nữa, `w.grad` sẽ thành 16. Việc cộng dồn là có chủ ý: một tham số được dùng ở nhiều chỗ sẽ nhận tổng các gradient của nó, và bạn có thể cộng gradient qua vài batch nhỏ trước một bước của optimizer (gradient accumulation). Nhưng điều đó có nghĩa là bạn phải xóa gradient trước mỗi bước mới, và đó chính là việc `optimizer.zero_grad()` làm.

**Đồ thị được giải phóng sau backward.** Để tiết kiệm bộ nhớ, `.backward()` giải phóng các giá trị trung gian đã lưu cho bước backward. Gọi nó hai lần trên cùng một đồ thị sẽ báo lỗi, trừ khi lần đầu có `retain_graph=True`, điều hiếm khi bạn cần.

**`torch.no_grad()` tắt việc ghi lại.** Bên trong `with torch.no_grad():` không có đồ thị nào được dựng, kết quả có `requires_grad=False`, và bước forward tốn ít bộ nhớ hơn vì không phải giữ gì cho backward. Hãy dùng nó khi đánh giá và khi tự tay cập nhật tham số. `torch.inference_mode()` là phiên bản chặt hơn, nhanh hơn một chút, dành cho suy luận (inference) thuần túy.

**`.detach()` cắt một tensor ra khỏi đồ thị** (cùng giá trị, không có lịch sử), còn `.item()` biến một tensor một phần tử thành một số Python bình thường. Hãy dùng chúng mỗi khi bạn giữ một giá trị lại để ghi log.

## Module và tham số {#modules-and-parameters}

Một mô hình là một `nn.Module`. Bạn khai báo các lớp (layer) trong `__init__` và nói cách kết hợp chúng trong `forward`. Mỗi lớp được gán làm thuộc tính sẽ đăng ký các **tham số** của nó (tensor có `requires_grad=True`), nên `model.parameters()` tìm được tất cả để đưa cho optimizer. Dưới đây là một bộ phân loại văn bản nhỏ: lấy trung bình các [[Embeddings]] của các token trong một văn bản rồi ánh xạ trung bình đó thành điểm số cho từng lớp:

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

Hãy gọi mô hình bằng `model(tokens)`, đừng gọi `model.forward(tokens)`: lời gọi trực tiếp chạy cả các **hook**, tức những hàm phụ gắn vào module, mà riêng `forward` sẽ bỏ qua. Mô hình trả về **logit**, tức điểm số thô; `nn.CrossEntropyLoss` tự áp dụng log-[[Softmax]], nên đừng đặt softmax ở cuối mô hình ([[Loss Functions]] giải thích vì sao phiên bản gộp ổn định hơn về số học).

**`state_dict()`** của một module là một từ điển có thứ tự, ánh xạ các tên như `head.weight` sang tensor: gồm mọi tham số cùng các **buffer**, tức trạng thái được lưu nhưng không được huấn luyện, như trung bình và phương sai chạy của một lớp batch norm. Việc lưu và nạp mô hình làm việc trên state dict.

## Vòng lặp huấn luyện, từng bước một {#the-training-loop-step-by-step}

Huấn luyện chính là [[Stochastic Gradient Descent]] viết ra thành code. Mỗi bước lấy một mini-batch và làm năm việc:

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
<svg viewBox="0 0 640 200" width="640" role="img" aria-label="Một bước huấn luyện gồm năm ô liên tiếp: forward, loss, zero_grad, backward, step, cùng với thứ mà mỗi ô thay đổi: đồ thị, số loss, gradient đặt về None, gradient được điền, tham số và trạng thái optimizer được cập nhật">
<defs><marker id="pt-arrow2" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" orient="auto"><path fill="currentColor" fill-opacity="0.6" d="M0,0 L10,5 L0,10 Z"/></marker></defs>
<text class="ts" x="10" y="26">một batch (x, y)</text>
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
<text class="ts tc" x="62" y="136">ghi lại đồ thị,</text><text class="ts tc" x="62" y="150">giữ activation</text>
<text class="ts tc" x="188" y="136">một số ở cuối</text><text class="ts tc" x="188" y="150">đồ thị</text>
<text class="ts tc" x="320" y="136">p.grad = None cho</text><text class="ts tc" x="320" y="150">mọi tham số</text>
<text class="ts tc" x="452" y="136">p.grad được điền;</text><text class="ts tc" x="452" y="150">đồ thị được giải phóng</text>
<text class="ts tc" x="578" y="136">p thay đổi; moment</text><text class="ts tc" x="578" y="150">của Adam cập nhật</text>
<path class="cm dash" d="M578,160 L578,184 L0,184 L0,87 L8,87" fill="none" marker-end="url(#pt-arrow2)"/>
<text class="ts tc" x="320" y="178">batch tiếp theo</text>
</svg>
<figcaption>Hình 2. Một bước huấn luyện và thứ mà mỗi dòng thay đổi. Bước 1 và 2 dựng đồ thị, bước 3 xóa gradient còn lại từ bước trước, bước 4 điền gradient mới, và bước 5 là dòng duy nhất thay đổi trọng số. Bước 3 có thể đặt ở bất cứ đâu trước bước 4 (nhiều codebase gọi nó đầu tiên trong vòng lặp); điều quan trọng là nó chạy đúng một lần cho mỗi lần cập nhật.</figcaption>
</figure>

Mỗi dòng đều có lý do:

- **`model.train()`** bật chế độ huấn luyện cho các lớp như dropout và batch norm ([xem bên dưới](#train-and-eval-modes)). Nó không huấn luyện gì cả.
- **`.to(device)`** cho batch: mô hình và đầu vào của nó phải nằm trên cùng một device.
- **Forward và loss** dựng đồ thị. Loss phải là một số vô hướng thì mới gọi `.backward()` được; mặc định loss được lấy trung bình trên batch (`reduction="mean"`).
- **`optimizer.zero_grad()`** xóa gradient cũ. Từ PyTorch 2.0, nó đặt gradient thành `None` thay vì thành tensor toàn số 0, tiết kiệm bộ nhớ và một lần gọi kernel.
- **`loss.backward()`** tính $$\partial L / \partial p$$ cho mọi tham số và lưu vào `p.grad`.
- **`optimizer.step()`** đọc `p.grad` và cập nhật `p` tại chỗ. SGD thuần làm $$p \leftarrow p - \eta\, \partial L / \partial p$$; AdamW còn giữ hai trung bình trượt cho mỗi tham số ([[Momentum and Adam]]), là một phần trạng thái của optimizer.

Optimizer giữ tham chiếu tới các tensor tham số mà nó được đưa vào. Hãy chuyển mô hình sang device của nó *trước khi* tạo optimizer, để optimizer trỏ tới đúng những tensor thực sự được huấn luyện. Nếu có bộ lập lịch learning rate (scheduler), hãy gọi nó sau `optimizer.step()`, mỗi bước hoặc mỗi epoch tùy tài liệu của nó. Validation là một vòng lặp riêng, với mô hình ở chế độ eval và gradient bị tắt, như các mục tiếp theo trình bày.

## Dataset và DataLoader {#datasets-and-dataloaders}

Một **`Dataset`** trả lời hai câu hỏi: có bao nhiêu mẫu (`__len__`) và mẫu thứ `i` là gì (`__getitem__`). Thường nó đọc một file, giải mã, áp dụng augmentation và trả về tensor. Một **`DataLoader`** biến dataset thành một iterator sinh ra các mini-batch:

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

Các tham số quan trọng:

- **`batch_size`**: số mẫu mỗi bước. Hàm **collate** mặc định xếp chồng các tensor trả về thành một tensor batch, nên mọi mẫu phải có cùng shape (văn bản có độ dài thay đổi cần padding hoặc một `collate_fn` riêng).
- **`shuffle=True`** rút một thứ tự ngẫu nhiên mới ở mỗi epoch. Dùng nó cho huấn luyện và không bao giờ dùng cho đánh giá. Tính ngẫu nhiên của nó lấy từ bộ sinh số ngẫu nhiên toàn cục của PyTorch, hoặc từ `generator=` mà bạn truyền vào, điều này quan trọng cho [[Experiment Tracking and Reproducibility|khả năng tái lập]].
- **`num_workers`**: số *tiến trình* worker gọi `__getitem__` song song trong khi tiến trình chính huấn luyện. Với giá trị mặc định 0, việc nạp dữ liệu diễn ra ngay trong tiến trình chính và GPU phải chờ.
- **`pin_memory=True`** trả batch về trong vùng bộ nhớ CPU bị khóa trang (page-locked), từ đó việc chép sang GPU nhanh hơn và có thể chạy chồng lên tính toán (`.to(device, non_blocking=True)`).
- **`drop_last=True`** bỏ batch cuối cùng nếu không đủ cỡ, tránh một bước có kích thước lạ (và lỗi batch norm khi batch chỉ có một mẫu).
- **`persistent_workers=True`** giữ các worker sống giữa các epoch thay vì khởi động lại chúng.

**Worker import lại script của bạn.** Trên macOS và Windows, và trên Linux từ Python 3.14, một worker không khởi động như một bản sao của tiến trình chính. Nó import lại script huấn luyện của bạn, và nhận dataset qua **pickle**: Python biến đối tượng dataset thành chuỗi byte, gửi đi, rồi dựng lại đối tượng đó trong worker. Từ đó có ba quy tắc:

- **Đặt phần code dựng mô hình và bắt đầu huấn luyện bên dưới `if __name__ == "__main__":`.** Nếu thiếu dòng đó, worker nào cũng sẽ cố khởi động một lần huấn luyện của riêng nó, và Python dừng lại với lỗi `RuntimeError`.
- **Giữ cho dataset pickle được.** Định nghĩa lớp của nó ở cấp ngoài cùng của một file, và đừng truyền một `lambda` làm transform.
- **Đừng để mảng lớn trong đối tượng dataset**, vì mỗi worker giữ một bản sao riêng của nó. Hãy đặt chúng trong file ánh xạ bộ nhớ (memory-mapped), loại file được đọc từ đĩa khi cần đến, và để mỗi worker tự mở file khi dùng lần đầu. Một ánh xạ mở sẵn trong `__init__` cũng bị pickle, nên bị chép trọn sang từng worker.

Bao nhiêu worker là đủ? Đủ để việc nạp dữ liệu theo kịp việc huấn luyện. Hình 3a đo một pipeline ảnh điển hình (giải mã JPEG, cắt ngẫu nhiên, lật, chuẩn hóa) trên CPU của máy chủ, với batch 64 ảnh.

**Chỉ nạp dữ liệu** (xanh). Tiến trình chính nạp được khoảng 740 ảnh mỗi giây. Một worker thì chậm hơn chút (630), vì giờ mỗi batch phải được chuyển giao từ một tiến trình khác, nhưng từ đó trở đi thông lượng (throughput) tăng gần như tuyến tính: 1,280 ảnh mỗi giây với 2 worker, 2,620 với 4, 5,270 với 8 và 7,830 với 16.

**Kèm một bước huấn luyện 50 ms cho mỗi batch** (cam). Giờ loader chỉ cần đi trước bước huấn luyện.

- Với `num_workers=0`, hai khoản chi phí cộng dồn: mỗi batch mất gần 90 ms để nạp rồi 50 ms để huấn luyện. Vòng lặp chỉ đạt 460 ảnh mỗi giây.
- Từ 2 worker trở lên, việc nạp chạy chồng lên bước huấn luyện, và chính bước huấn luyện quyết định tốc độ. Với 50 ms mỗi batch, không vòng lặp nào vượt được $$64 / 0.05 = 1280$$ ảnh mỗi giây. Tiến trình chính còn mất khoảng 10 ms để nhận mỗi batch 38.5 MB từ worker, nên vòng lặp chạy khoảng 1,060. Thêm worker cũng không được gì.

Cách kiểm tra nhanh trên một job thật: nếu mức sử dụng GPU ([[Monitoring GPUs]]) tụt xuống theo chu kỳ và tăng lên khi bạn thêm worker, thì việc nạp dữ liệu chính là nút thắt cổ chai.

<figure class="nb-fig">
<img src="/assets/img/notebook/pytorch-essentials-dataloader-memory.png" alt="Hai panel. a: số ảnh mỗi giây theo num_workers (0, 1, 2, 4, 8, 16), thang log. Chỉ riêng loader: 739, 632, 1,279, 2,616, 5,267 và 7,825, sát đường nét đứt của mức tăng tuyến tính tính từ 1 worker. Với một bước huấn luyện 50 ms cho mỗi batch: 465 với 0 worker, 618 với 1, rồi đi ngang ở khoảng 1,050 đến 1,090 từ 2 worker trở lên, dưới trần chấm chấm 1,280 ảnh mỗi giây. b: bộ nhớ tăng thêm của tiến trình qua 60 batch validation. Với total += loss nó tăng theo đường thẳng tới 1,921 MiB; với total += loss.item() nó dao động trong khoảng 73 đến 113 MiB, còn với torch.no_grad() nó đi ngang ở khoảng 72 MiB." width="680" loading="lazy">
<figcaption>Hình 3. Hai phép đo trên CPU của máy chủ. (a) Số ảnh mỗi giây từ một <code>DataLoader</code> khi thêm worker. Xanh: chỉ nạp dữ liệu. Cam: kèm một bước huấn luyện giả 50 ms, nên bị chặn ở 1,280. Nét đứt: mức tăng lý tưởng. (b) Bộ nhớ của một vòng lặp validation: cộng dồn các <em>tensor</em> loss giữ sống đồ thị của mọi batch (1,921 MiB sau 60 batch); dùng <code>loss.item()</code> hoặc <code>torch.no_grad()</code> thì bộ nhớ gần như không tăng. <a href="#figure-3-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: ảnh và đầu vào tổng hợp, đo thời gian trên CPU của máy chủ (PyTorch 2.14, máy chủ 128 lõi, chỉ dùng CPU). Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Chế độ train và eval {#train-and-eval-modes}

Hai lớp thông dụng hoạt động khác nhau khi huấn luyện và khi đánh giá, và `model.train()` / `model.eval()` chuyển đổi chúng (đệ quy, cho mọi module con):

- **Dropout** ở chế độ huấn luyện đặt mỗi activation về 0 với xác suất $$p$$ và nhân các giá trị còn lại với $$1/(1-p)$$, để kỳ vọng không đổi. Ở chế độ eval nó không làm gì. Nếu đánh giá ở chế độ huấn luyện, dự đoán sẽ bị nhiễu và kém đi một chút, và hai lần đánh giá cùng một mô hình sẽ cho kết quả khác nhau.
- **Batch normalization** ở chế độ huấn luyện chuẩn hóa bằng trung bình và phương sai của batch hiện tại, đồng thời cập nhật trung bình trượt của chúng (mặc định với momentum 0.1). Ở chế độ eval nó dùng các trung bình trượt, nên dự đoán không phụ thuộc vào các mẫu khác trong batch. Quên `eval()` thì kết quả validation phụ thuộc vào kích thước và thành phần của batch, và mỗi lượt validation còn làm thay đổi các thống kê chạy.

`model.eval()` **không** tắt việc theo dõi gradient, và `torch.no_grad()` **không** chuyển các lớp sang chế độ eval. Một vòng lặp validation cần cả hai:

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

## Lưu và nạp checkpoint {#saving-and-loading-checkpoints}

Hãy lưu state dict, đừng lưu nguyên đối tượng mô hình. State dict chỉ là các tensor có tên, nên nó vẫn dùng được khi bạn tái cấu trúc code, còn pickle nguyên cả mô hình thì buộc file vào đúng lớp và đường dẫn module lúc lưu. Để tiếp tục huấn luyện, bạn cần nhiều hơn trọng số: trạng thái của optimizer (các trung bình trượt của Adam), scheduler, bộ đếm epoch hoặc bước, và tốt nhất là cả trạng thái của các bộ sinh số ngẫu nhiên.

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

**Nạp theo đúng thứ tự.** `map_location="cpu"` nạp tensor lên CPU ngay cả khi chúng được lưu từ GPU, tránh lỗi trên máy không có GPU đó. Sau đó `load_state_dict` chép các giá trị sang device mà các tham số đang nằm. Vì vậy hãy chuyển mô hình sang device của nó và tạo optimizer trước, như trong vòng lặp huấn luyện, rồi mới nạp. Nếu bạn gọi `model.to(device)` sau `optimizer.load_state_dict`, các trung bình trượt của Adam vẫn nằm lại trên CPU và lần `optimizer.step()` tiếp theo sẽ báo lỗi.

**Cẩn thận với file từ người lạ.** Checkpoint là một file pickle, và việc unpickle có thể chạy code. Từ PyTorch 2.6, `torch.load` mặc định dùng `weights_only=True`, chỉ unpickle tensor và các kiểu Python cơ bản. Nhờ vậy một checkpoint độc hại khó chạy được code hơn nhiều, nhưng không phải là không thể (một lỗ hổng chỉ được vá từ PyTorch 2.10), nên hãy giữ PyTorch ở bản mới. Checkpoint chứa đối tượng khác cần `weights_only=False`, và chỉ dùng với file bạn tin tưởng.

**Đừng ghi đè trực tiếp lên file tốt gần nhất.** Hãy ghi ra một tên tạm rồi đổi tên, để một job bị dừng giữa lúc ghi không để lại một `last.pt` hỏng ([[tmux and Long-Running Jobs]] và [[Job Schedulers and Slurm]] nói về các job bị dừng giữa chừng).

`load_state_dict` mặc định là nghiêm ngặt: thiếu key hoặc thừa key đều báo lỗi. Đó là một tính năng. Nếu bạn nạp một checkpoint được lưu từ mô hình bọc trong `DataParallel` hoặc `DistributedDataParallel`, các key sẽ bắt đầu bằng `module.` (bằng `_orig_mod.` với mô hình bọc bởi `torch.compile`); hãy bỏ tiền tố đó đi thay vì truyền `strict=False`, vì cách đó sẽ âm thầm bỏ qua mọi lớp không khớp.

## Chuyển sang GPU {#moving-to-the-gpu}

Quy tắc về device rất đơn giản: một phép toán chạy ở nơi đầu vào của nó nằm, và mọi đầu vào phải ở cùng một device. Trong thực tế:

- tạo `device` một lần và chuyển mô hình bằng `model.to(device)` (module được chuyển tại chỗ; tensor thì trả về một bản đã chuyển, nên phải viết `x = x.to(device)`);
- chuyển từng batch bên trong vòng lặp;
- tạo tensor mới trực tiếp trên đúng device: `torch.zeros(n, device=device)`, hoặc `torch.zeros_like(x)` để lấy theo device và dtype của `x`.

Các lời gọi GPU là **bất đồng bộ**: Python xếp kernel vào hàng đợi rồi chạy tiếp. Chương trình chỉ chờ khi cần một kết quả trên CPU: `.item()`, `.cpu()`, `print(tensor)`, hoặc `torch.cuda.synchronize()`. Có hai hệ quả. Gọi `.item()` ở mỗi bước buộc chương trình chờ ở mỗi bước, nên hãy ghi log sau mỗi vài chục bước. Và đo thời gian mà không đồng bộ thì chỉ đo được tốc độ Python xếp việc vào hàng đợi. Mọi chuyện về cài đặt CUDA (driver, phiên bản, nên cài wheel nào) có trong [[CUDA, Drivers and Python Environments]]; chạy ở độ chính xác 16 bit là [[Mixed-Precision Training]]; còn `model = torch.compile(model)`, thường giúp chính vòng lặp đó chạy nhanh hơn nhờ gộp các phép toán nhỏ thành kernel lớn hơn, được giải thích trong [[Kernels and Compilers]].

## Các bug thường gặp {#common-bugs}

Với phần lớn các bug dưới đây, việc huấn luyện vẫn chạy mà không có thông báo lỗi nào, và cho ra một mô hình sai hoặc kém hơn. Riêng các bug về dtype và device thường làm chương trình dừng lại vì lỗi, còn rò rỉ đồ thị thì làm chương trình dừng khi hết bộ nhớ.

**Quên `zero_grad()`.** Gradient của mọi bước trước dồn lại trong `.grad`, nên mỗi bước đi theo tổng của tất cả gradient cũ. Với SGD, đó thực chất là một learning rate khổng lồ, ngày càng lớn, theo một hướng đã lỗi thời. Adam tự co giãn các bước nên chúng vẫn nhỏ, nhưng vẫn đi theo các gradient cũ. Loss dao động thất thường hoặc phân kỳ.

**Quên `model.eval()`** khi validation: dropout vẫn bật và batch norm dùng thống kê của batch, nên điểm validation bị nhiễu và thấp hơn đáng lẽ. Quên gọi lại **`model.train()`** sau đó là bug ngược lại: huấn luyện tiếp tục với dropout bị tắt.

**Broadcasting về shape trong hàm loss.** Một mô hình hồi quy trả ra `(batch, 1)` còn target có shape `(batch,)`. Khi đó `pred - target` có shape `(batch, batch)`: mọi dự đoán bị so với mọi target, và trung bình của ma trận đó là một loss trơn tru, sai, nhưng vẫn giảm. `F.mse_loss` có cảnh báo; loss tự viết thì không. Sửa bằng `pred.squeeze(1)` và assert shape trong hàm loss:

```python
pred, target = torch.randn(8, 1), torch.randn(8)
print((pred - target).shape)          # torch.Size([8, 8]), not [8]
loss = ((pred.squeeze(1) - target) ** 2).mean()
```

**Không khớp dtype.** Phép tính giữa tensor int64 và float32 được nâng lên kiểu số thực, nhưng nhiều hàm không chấp nhận trộn lẫn: nhân ma trận int64 với float32 báo lỗi, và `nn.CrossEntropyLoss` cần chỉ số lớp kiểu int64, không phải nhãn kiểu số thực. Ảnh nạp vào ở dạng uint8 phải được chuyển (và co giãn) sang số thực trước khi vào mô hình; phép chia nguyên hoặc tràn số trong phép tính uint8 (`200 + 100` quay vòng thành 44) cho ra kết quả vô nghĩa mà không báo gì. Hãy chuyển đổi tường minh ngay tại ranh giới, trong dataset.

**Dữ liệu nằm trên các device khác nhau.** Lỗi "Expected all tensors to be on the same device" nghĩa là có một tensor còn nằm trên CPU: thường là một tensor tạo bên trong `forward` bằng `torch.tensor(...)` mà không có `device=`, hoặc một hằng số như trọng số lớp cho hàm loss. Hãy đăng ký những hằng số như vậy làm buffer (`self.register_buffer("w", w)`), để `model.to(device)` chuyển cả chúng đi.

**Rò rỉ đồ thị khi cộng dồn loss dưới dạng tensor.** `total += loss` giữ một tham chiếu tới `loss`, và qua đó tới đồ thị của nó. Trong vòng lặp huấn luyện, `backward()` đã giải phóng các activation đã lưu của mỗi bước, nhưng các nút của đồ thị vẫn bị móc nối vào `total`, nên bộ nhớ tăng dần qua từng bước; trong vòng lặp validation không có `torch.no_grad()`, nó giữ lại activation của mọi batch, và bộ nhớ tăng theo từng batch cho tới khi tiến trình cạn bộ nhớ (Hình 3b: thêm khoảng 32 MiB mỗi batch với một MLP cỡ vừa). Hãy cộng dồn `loss.item()` (một số Python) hoặc `loss.detach()` (một tensor đã cắt khỏi đồ thị), và chạy đánh giá dưới `torch.no_grad()`.

**Áp dụng softmax hai lần.** Đặt `softmax` trong mô hình rồi dùng `nn.CrossEntropyLoss` (vốn đã tự áp dụng log-softmax) vẫn huấn luyện được, nhưng gradient bị nén lại và việc học chậm đi. Hãy trả về logit.

[[Debugging Training]] trình bày phương pháp chung để tìm những bug mà danh sách này bỏ sót: kiểm tra loss ở bước 0, overfit một batch, và theo dõi đúng tín hiệu.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">`a = torch.arange(6.0).reshape(2, 3)` và `b = a[0]`. Bạn chạy `b[1] = 7`. Bây giờ `a` là gì, và vì sao?</summary>

`a` là `[[0, 7, 2], [3, 4, 5]]`. Lấy chỉ số một hàng trả về một view dùng chung bộ nhớ với `a`, nên ghi vào `b` là ghi vào `a`. Dùng `a[0].clone()` nếu bạn cần một bản sao độc lập.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong ví dụ của Hình 1, bạn tính `L` rồi gọi `L.backward()` hai lần liên tiếp, mỗi lần dựng lại đồ thị, mà không xóa gradient. `w.grad` bằng bao nhiêu?</summary>

**16.** Mỗi lượt backward cộng gradient của nó (8) vào `w.grad`; không có gì đặt lại nó. Đó là lý do vòng lặp huấn luyện gọi `optimizer.zero_grad()` một lần mỗi bước.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đồng nghiệp bọc vòng lặp validation trong `torch.no_grad()` nhưng không bao giờ gọi `model.eval()`. Mô hình của họ có dropout và batch norm. Điều gì sai?</summary>

Không có đồ thị nào được dựng, nên bộ nhớ ổn, nhưng dropout vẫn bỏ bớt activation và batch norm vẫn chuẩn hóa bằng thống kê của batch và cập nhật trung bình trượt. Điểm validation bị nhiễu, thường thấp hơn thực tế, phụ thuộc vào kích thước batch, và mỗi lượt validation làm thay đổi trạng thái batch norm của mô hình. `no_grad` và `eval` làm hai việc khác nhau; bạn cần cả hai.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Huấn luyện chậm và `nvidia-smi` cho thấy GPU dùng 30%, có lúc tụt về 0. DataLoader đang để `num_workers=0`. Bạn thử gì trước, và làm sao biết là có ích?</summary>

Nhiều khả năng việc nạp dữ liệu là nút thắt: với 0 worker, tiến trình chính giải mã và augment từng batch trong khi GPU chờ. Đặt `num_workers` thành vài worker (và `pin_memory=True`); nếu số bước mỗi giây tăng lên và những lần tụt biến mất, thì việc nạp dữ liệu đúng là vấn đề. Khi việc nạp đã nhanh hơn thời gian một bước, thêm worker không giúp gì nữa (Hình 3a).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Checkpoint của bạn chỉ có `state_dict` của mô hình. Sau khi tiếp tục huấn luyện, loss nhảy vọt lên trong vài trăm bước rồi mới ổn định. Thiếu gì?</summary>

Nhiều khả năng là trạng thái của optimizer, và có thể cả scheduler. Adam khởi động lại với các trung bình trượt bằng 0, nên những bước đầu bị co giãn sai, còn một scheduler bắt đầu lại từ bước 0 có thể chạy lại warm-up hoặc nhảy tới sai learning rate. Hãy lưu và nạp `optimizer.state_dict()`, state dict của scheduler và bộ đếm bước cùng với mô hình.

</details>

## Tìm hiểu thêm {#learn-more}

- [PyTorch tutorials, "Learn the Basics"](https://pytorch.org/tutorials/beginner/basics/intro.html): tensor, dataset và data loader, dựng mô hình, autograd, vòng lặp tối ưu và lưu mô hình, mỗi chủ đề một trang ngắn.
- [Autograd mechanics](https://pytorch.org/docs/stable/notes/autograd.html): đồ thị được ghi lại thế nào, khi nào gradient được theo dõi, phép toán tại chỗ, và `no_grad` so với `inference_mode`.
- [torch.utils.data documentation](https://pytorch.org/docs/stable/data.html): dataset kiểu map và kiểu iterable, sampler, hàm collate, worker, ghim bộ nhớ (memory pinning), và tính ngẫu nhiên trong worker.
- [Saving and loading models](https://pytorch.org/tutorials/beginner/saving_loading_models.html): state dict, checkpoint để tiếp tục huấn luyện, `map_location`, và nạp qua các device khác nhau.
- Paszke et al., [PyTorch: An Imperative Style, High-Performance Deep Learning Library](https://arxiv.org/abs/1912.01703) (NeurIPS 2019): thiết kế đằng sau eager execution, engine autograd và bộ cấp phát bộ nhớ.

<div class="nb-fignote" id="figure-3-numbers" markdown="1">

**Hình 3: toàn bộ số đo.** Hai phép đo trên CPU của máy chủ.

(a) Số ảnh mỗi giây mà một <code>DataLoader</code> cung cấp cho một dataset gồm 2,000 ảnh JPEG (256 × 256), trong đó <code>\_\_getitem\_\_</code> giải mã một ảnh, cắt ngẫu nhiên một vùng 224 × 224, lật ngẫu nhiên và chuẩn hóa; batch 64 ảnh, trung vị của ba lần chạy, thang log. Xanh: vòng lặp không làm gì với các batch. Cam: vòng lặp chờ 50 ms mỗi batch, thay cho một bước huấn luyện trên GPU, nên bị chặn trên ở 64 / 0.05 = 1,280 ảnh mỗi giây. Nét đứt: mức tăng tuyến tính lý tưởng tính từ một worker.

(b) Bộ nhớ tăng thêm của một vòng lặp validation qua 60 batch, mỗi batch 512 mẫu, chạy qua một MLP ba lớp (1024-4096-4096-10) ở chế độ eval, không có <code>torch.no\_grad()</code> trừ khi ghi rõ. Cộng tensor loss của mỗi batch vào một biến tổng sẽ giữ sống đồ thị của mọi batch, cùng các activation đã lưu: tiến trình phình thêm khoảng 32 MiB mỗi batch, tới 1,921 MiB sau 60 batch. Cộng <code>loss.item()</code> thay vào đó cho phép mỗi đồ thị được giải phóng ngay khi batch tiếp theo thế chỗ, nên sau vài batch đầu bộ nhớ chỉ dao động trong khoảng 73 đến 113 MiB. <code>torch.no\_grad()</code> thì không bao giờ dựng đồ thị và giữ ở mức khoảng 72 MiB.

</div>
