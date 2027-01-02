---
title: PyTorch Essentials
subtitle: "Những kiến thức PyTorch cốt lõi"
updated: 2027-01-02
order: 3
tags: [tools, pytorch, training]
aliases: [PyTorch, Autograd, Training Loop, DataLoader]
---

> **Vì sao quan trọng?** PyTorch là một thư viện Python để dựng và huấn luyện mạng nơ-ron. Một script huấn luyện chỉ cần vài chục dòng PyTorch, nhưng phía sau chúng có nhiều việc diễn ra. PyTorch ghi lại mọi phép tính, để chỉ một lệnh là tính được tất cả gradient. Các tiến trình phụ đọc dữ liệu ở phía sau. Một số lớp hoạt động khác nhau khi huấn luyện và khi đánh giá. Nhiều bug khi huấn luyện chỉ là thiếu một dòng, và script thường vẫn chạy tiếp mà không báo lỗi. Bài này đi qua từng dòng một, để bạn nhận ra dòng nào đang thiếu.

**Cần biết trước:** [[Backpropagation]] · [[Stochastic Gradient Descent]] · [[Neural Networks]] · [[Matrices]]<br>**Đọc tiếp:** [[Debugging Training]] · [[Experiment Tracking and Reproducibility]] · [[Mixed-Precision Training]] · [[CUDA, Drivers and Python Environments]] · [[Data Parallelism]]
{: .nb-path}

## Tensor {#tensors}

**Tensor** là một mảng số có số chiều tùy ý: vector có một chiều, ma trận có hai, một batch ảnh có bốn. Nó giống mảng của NumPy, thư viện chuẩn của Python cho mảng số, nhưng còn có thể nằm trên GPU, và có thể nhớ mình được tính ra như thế nào, điều PyTorch cần để tính gradient. Mỗi tensor có ba thuộc tính, và nhiều thông báo lỗi nói về một trong ba:

- **shape**: kích thước của từng chiều, ví dụ `(32, 3, 224, 224)` cho một *batch* (một nhóm mẫu được xử lý cùng lúc) gồm 32 ảnh, mỗi ảnh có 3 kênh màu (đỏ, lục, lam) và 224 × 224 pixel;
- **dtype**: kiểu số. `torch.float32` là mặc định cho số có phần thập phân. `torch.int64` là mặc định cho số nguyên, dùng cho nhãn lớp và ID của token (con số đại diện cho một mẩu văn bản). `torch.bool` chứa đúng hoặc sai. `torch.bfloat16` và `torch.float16` dùng 16 bit cho mỗi số thay vì 32 ([[Mixed-Precision Training]]);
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

Phép toán giữa các tensor tuân theo quy tắc **broadcasting** của NumPy: nếu hai tensor có shape khác nhau, hai shape được viết chồng lên nhau, căn theo bên phải. Chiều nào thiếu được tính là 1, và chiều có kích thước 1 được lặp lại cho tới khi khớp với bên kia. Lấy `(32, 10)` cộng `(10,)`. Shape thứ hai được tính là `(1, 10)`, hàng duy nhất của nó được lặp lại 32 lần, và như vậy vector được cộng vào từng hàng. Nếu hai kích thước khác nhau mà không bên nào là 1, PyTorch báo lỗi. Broadcasting cũng có thể lặp lại một chiều khi bạn không muốn, một bug được trình bày ở [Các bug thường gặp](#common-bugs).

### View và bản sao {#views-and-copies}

Một tensor là một khối bộ nhớ cùng với một quy tắc để đọc nó. Quy tắc gồm shape và **stride**: phải tiến bao nhiêu phần tử trong bộ nhớ để đi một bước theo mỗi chiều. Lấy tensor 2 × 3 `[[0, 1, 2], [3, 4, 5]]`. Trong bộ nhớ, nó là một dãy số liền nhau, `0 1 2 3 4 5`. Xuống một hàng là tiến 3 phần tử, sang phải một cột là tiến 1, nên stride của nó là `(3, 1)`. Phần tử ở hàng 1, cột 2 (đếm từ 0) vì vậy nằm ở vị trí 1 · 3 + 2 · 1 = 5 trong bộ nhớ, và đó chính là số 5. Để chuyển vị tensor (đổi hàng thành cột), PyTorch giữ nguyên bộ nhớ và đổi chỗ các số trong quy tắc: shape `(3, 2)`, stride `(1, 3)`.

Nhiều phép toán chỉ đổi quy tắc và dùng chung bộ nhớ với tensor gốc. Kết quả của chúng gọi là một **view**. Ví dụ: cắt lát như `x[:, 0]`, `transpose` và `permute` (đổi thứ tự các chiều), `squeeze` và `unsqueeze` (bỏ hoặc thêm một chiều kích thước 1), `expand` (lặp lại một chiều như vậy), `view` (đổi sang shape khác), và `reshape` khi có thể. Vì bộ nhớ dùng chung, ghi vào một view sẽ làm thay đổi tensor gốc:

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

`t.view(6)` báo lỗi vì đọc `t` theo từng hàng nghĩa là nhảy qua lại trong bộ nhớ: đầu tiên là vị trí 0, rồi 3, rồi 1, rồi 4. Một stride duy nhất không mô tả được điều đó. Vì vậy `view` không bao giờ sao chép và báo lỗi khi cần phải sao chép; `reshape` trả về view khi được, nếu không thì trả về bản sao; `contiguous()` tạo một bản sao xếp theo từng hàng liên tiếp, trừ khi tensor đã như vậy; `clone()` luôn sao chép.

Các hàm có tên kết thúc bằng dấu gạch dưới làm việc **tại chỗ** (in place: `x.add_(1)`, `x.zero_()`): chúng thay đổi chính tensor đó thay vì trả về tensor mới. Cách này tiết kiệm bộ nhớ, nhưng có thể ghi đè lên một con số còn cần để tính gradient (mục tiếp theo). Khi đó PyTorch báo lỗi về một biến "modified by an inplace operation". Trong code của mô hình, hãy viết `x = x + 1` thay vì `x.add_(1)`.

## Autograd {#autograd}

Huấn luyện cần gradient của loss theo từng tham số: loss thay đổi bao nhiêu khi tham số đó thay đổi một chút. [[Backpropagation]] tính tất cả chúng trong một lượt đi ngược qua đồ thị tính toán, bản ghi cho biết giá trị nào được tính từ giá trị nào. Phần của PyTorch dựng đồ thị này và tính gradient gọi là **autograd**. Nó dựng đồ thị trong lúc code của bạn chạy. Nếu một tensor được đánh dấu bằng `requires_grad=True`, kết quả của mọi phép toán dùng đến nó có một `grad_fn`, tức một nút biết cách truyền gradient ngược về các đầu vào của phép toán. Những tensor do chính bạn tạo ra, nơi đồ thị bắt đầu, là các *lá* của nó. Gọi `.backward()` trên một số vô hướng (scalar, tensor chỉ có một số, như loss) sẽ đi qua đồ thị từ cuối về đầu, áp dụng [[Chain Rule]] tại mỗi nút, và cộng gradient của mỗi lá được đánh dấu vào trường `.grad` của nó.

**Tính tay.** Lấy một trọng số, một bias và một mẫu huấn luyện: đầu vào $$x = 2$$, đích $$t = 5$$, dự đoán $$y = wx + b$$ và sai số bình phương $$L = (y - t)^2$$, tại $$w = 3$$, $$b = 1$$.

1. Forward, từ đầu vào tới loss: $$wx = 3 \cdot 2 = 6$$, $$y = 6 + 1 = 7$$, $$y - t = 7 - 5 = 2$$, $$L = 2^2 = 4$$.
2. Backward, từ loss về đầu vào, bắt đầu từ $$\partial L / \partial L = 1$$. Đạo hàm của bình phương $$u^2$$ là $$2u$$, và ở đây $$u = y - t = 2$$, nên $$\partial L / \partial (y - t) = 2 \cdot 2 = 4$$. Nếu $$y$$ hoặc $$b$$ tăng một lượng nhỏ, $$y - t$$ tăng đúng lượng đó, nên phép cộng và phép trừ một hằng số giữ nguyên gradient: $$\partial L / \partial y = 4$$ và $$\partial L / \partial b = 4$$.
3. Nếu $$w$$ tăng một lượng nhỏ, $$wx$$ tăng gấp $$x = 2$$ lần lượng đó, nên gradient được nhân với 2: $$\partial L / \partial w = 4 \cdot x = 8$$.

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

Vòng lặp huấn luyện ở phần sau dựa vào bốn điều về autograd.

**Gradient được cộng dồn.** `.backward()` *cộng* vào `.grad`, chứ không thay thế giá trị đang có. Chạy lại hai dòng tính `y` và `L` rồi gọi `L.backward()` lần nữa, `w.grad` sẽ thành 8 + 8 = 16. Điều này có ích: nếu một tham số được dùng ở nhiều chỗ, gradient của nó là tổng các gradient từ từng chỗ. Nó cũng cho phép bạn cộng gradient của vài batch nhỏ khi một batch lớn không vừa bộ nhớ (*gradient accumulation*). Nhưng điều đó có nghĩa là bạn phải xóa gradient trước mỗi bước mới, và đó chính là việc `optimizer.zero_grad()` làm.

**Đồ thị được giải phóng sau backward.** Để tiết kiệm bộ nhớ, `.backward()` giải phóng các giá trị trung gian đã lưu cho bước backward. Gọi nó hai lần trên cùng một đồ thị sẽ báo lỗi, trừ khi lần đầu là `.backward(retain_graph=True)`. Trong vòng lặp huấn luyện thông thường, mỗi batch dựng một đồ thị mới, nên bạn không cần đến nó.

**`torch.no_grad()` tắt việc ghi lại.** Bên trong `with torch.no_grad():` không có đồ thị nào được dựng, kết quả có `requires_grad=False`, và bước forward tốn ít bộ nhớ hơn vì không phải giữ gì cho backward. Hãy dùng nó khi đánh giá và khi tự tay cập nhật tham số. `torch.inference_mode()` là phiên bản nhanh hơn một chút, dành cho lúc bạn chỉ dùng một mô hình đã huấn luyện xong (inference). Nó chặt hơn: các tensor tạo ra bên trong nó không dùng lại được trong một phép tính cần gradient.

**`.detach()` cắt một tensor ra khỏi đồ thị** (cùng giá trị, không có lịch sử), còn `.item()` biến một tensor một phần tử thành một số Python bình thường. Hãy dùng một trong hai khi bạn giữ lại một giá trị như loss để ghi log. Nếu không, giá trị bạn giữ sẽ kéo theo cả đồ thị của nó nằm lại trong bộ nhớ.

## Module và tham số {#modules-and-parameters}

Trong PyTorch, một mô hình là một lớp Python dựa trên `nn.Module`. Bạn tạo các lớp (layer) của nó trong `__init__` và nói cách kết hợp chúng trong `forward`. Khi bạn lưu một layer dưới dạng `self.something`, PyTorch đăng ký các **tham số** của layer đó, tức những con số mà việc huấn luyện thay đổi (tensor có `requires_grad=True`). Nhờ vậy `model.parameters()` tìm được tất cả để đưa cho optimizer. Dưới đây là một mô hình nhỏ xếp một văn bản vào một trong 4 lớp, ví dụ các chủ đề tin tức. Mỗi token (một mẩu văn bản, khoảng một từ) có một *embedding*, tức một vector gồm 64 số học được ([[Embeddings]]). Mô hình lấy trung bình các vector này trên cả văn bản rồi biến trung bình đó thành một điểm số cho mỗi lớp:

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

Con số tổng được in ra có thể kiểm tra bằng tay. Bảng embedding có một hàng 64 số cho mỗi token trong 20,000 token của từ vựng: 20,000 · 64 = 1,280,000. Lớp tuyến tính có 4 · 64 = 256 trọng số và 4 bias. Cộng lại là 1,280,260.

Hãy gọi mô hình bằng `model(tokens)`, đừng gọi `model.forward(tokens)`: lời gọi trực tiếp chạy cả các **hook**, tức những hàm phụ gắn vào module, mà riêng `forward` sẽ bỏ qua. Mô hình trả về **logit**, những điểm số có thể là số bất kỳ và chưa phải là xác suất. [[Softmax]] sẽ biến chúng thành xác suất, nhưng đừng đặt nó ở cuối mô hình: hàm loss dùng ở đây, `nn.CrossEntropyLoss`, tự tính softmax và logarit của nó. ([[Loss Functions]] giải thích vì sao làm cả hai trong một bước tránh được sai số làm tròn.)

**`state_dict()`** của một module là một từ điển đi từ các tên như `head.weight` tới tensor. Nó chứa mọi tham số và cả các **buffer**, tức những con số thuộc về mô hình và được lưu cùng nó nhưng không được optimizer huấn luyện. Một ví dụ là giá trị trung bình mà một lớp batch norm giữ lại (xem [Chế độ train và eval](#train-and-eval-modes)). Để lưu một mô hình, bạn lưu state dict của nó.

## Vòng lặp huấn luyện, từng bước một {#the-training-loop-step-by-step}

Huấn luyện là lặp lại một bước nhiều lần: lấy một batch nhỏ các mẫu (một *mini-batch*), tính loss, tính gradient, và thay đổi mỗi tham số một chút theo hướng làm giảm loss ([[Stochastic Gradient Descent]]). Một lượt đi qua toàn bộ tập huấn luyện là một *epoch*. Phần của PyTorch thay đổi các tham số là *optimizer*, ở đây là AdamW, và `lr` là learning rate của nó, quyết định mỗi lần thay đổi lớn bao nhiêu. Trong code, mỗi bước làm năm việc:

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
<figcaption>Hình 2. Một bước huấn luyện và thứ mà mỗi dòng thay đổi. Bước 1 và 2 dựng đồ thị, bước 3 xóa gradient còn lại từ bước trước, bước 4 điền gradient mới, và bước 5 là dòng duy nhất thay đổi trọng số. Bước 3 cũng có thể đứng đầu vòng lặp hoặc ngay sau bước 5. Nó phải chạy một lần cho mỗi lần cập nhật, và không bao giờ nằm giữa bước 4 và 5, vì ở đó nó sẽ xóa mất các gradient mới.</figcaption>
</figure>

Mỗi dòng đều có lý do:

- **`model.train()`** bảo các lớp như dropout và batch norm hoạt động theo cách dành cho lúc huấn luyện ([xem bên dưới](#train-and-eval-modes)). Dù có tên như vậy, nó không huấn luyện gì cả.
- **`.to(device)`** cho batch: mô hình và đầu vào của nó phải nằm trên cùng một device.
- **Forward và loss** dựng đồ thị. Loss phải là một số vô hướng thì mới gọi `.backward()` được; mặc định loss được lấy trung bình trên batch (`reduction="mean"`).
- **`optimizer.zero_grad()`** xóa gradient cũ. Từ PyTorch 2.0, nó đặt gradient thành `None` thay vì thành tensor toàn số 0, nhờ vậy tiết kiệm bộ nhớ và GPU không phải ghi các số 0 đó.
- **`loss.backward()`** tính $$\partial L / \partial p$$ cho mọi tham số và lưu vào `p.grad`.
- **`optimizer.step()`** đọc `p.grad` và cập nhật `p` tại chỗ. SGD thuần (stochastic gradient descent) làm $$p \leftarrow p - \eta\, \partial L / \partial p$$, trong đó $$\eta$$ là learning rate. Trong ví dụ ở trên, với $$w = 3$$, gradient 8 và $$\eta = 0.01$$, trọng số mới là 3 − 0.01 · 8 = 2.92. AdamW còn giữ hai trung bình trượt cho mỗi tham số, một của gradient và một của bình phương gradient, rồi dùng chúng để chọn mức thay đổi ([[Momentum and Adam]]). Các trung bình này là *trạng thái* (state) của optimizer.

Optimizer không sao chép các tham số. Nó nhớ mình đã được đưa những tensor nào và thay đổi chính các tensor đó. Vì vậy hãy chuyển mô hình sang device của nó *trước khi* tạo optimizer; như thế bạn chắc chắn cả hai làm việc trên cùng các tensor. Nếu bạn dùng một *scheduler*, thứ thay đổi learning rate trong lúc huấn luyện, hãy gọi `scheduler.step()` sau `optimizer.step()`, mỗi bước một lần hoặc mỗi epoch một lần tùy tài liệu của nó. Validation là một vòng lặp riêng, với mô hình ở chế độ eval và gradient bị tắt, như các mục tiếp theo trình bày.

## Dataset và DataLoader {#datasets-and-dataloaders}

Một **`Dataset`** trả lời hai câu hỏi: có bao nhiêu mẫu (`__len__`) và mẫu thứ `i` là gì (`__getitem__`). Với ảnh, nó đọc một file, giải mã (biến file JPEG nén thành giá trị pixel), áp dụng augmentation (thay đổi ngẫu nhiên như cắt hoặc lật ảnh) rồi trả về một tensor và một nhãn. Một **`DataLoader`** gom các mẫu này thành những mini-batch để bạn lặp qua:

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

- **`batch_size`**: số mẫu mỗi bước. Hàm **collate** mặc định xếp chồng các tensor trả về thành một tensor batch, nên mọi mẫu phải có cùng shape. Các văn bản dài ngắn khác nhau phải được điền thêm một token đặc biệt cho bằng độ dài (*padding*), hoặc bạn tự viết một `collate_fn`.
- **`shuffle=True`** rút một thứ tự ngẫu nhiên mới ở mỗi epoch. Dùng nó cho huấn luyện, để các batch khác nhau giữa các epoch. Đánh giá thì không cần, và thứ tự cố định giúp dễ ghép mỗi dự đoán với mẫu của nó. Tính ngẫu nhiên lấy từ bộ sinh số ngẫu nhiên toàn cục của PyTorch, hoặc từ `generator=` mà bạn truyền vào, điều này quan trọng cho [[Experiment Tracking and Reproducibility|khả năng tái lập]].
- **`num_workers`**: số *tiến trình* worker gọi `__getitem__` song song trong khi tiến trình chính huấn luyện. Với giá trị mặc định 0, việc nạp dữ liệu diễn ra ngay trong tiến trình chính và GPU phải chờ.
- **`pin_memory=True`** đặt batch vào vùng bộ nhớ CPU bị khóa trang (page-locked), vùng mà hệ điều hành hứa không di chuyển. GPU chép trực tiếp từ đó được, nên nhanh hơn, và với `.to(device, non_blocking=True)` chương trình chạy tiếp trong lúc đang chép.
- **`drop_last=True`** bỏ batch cuối cùng nếu nó không đủ cỡ. Với 1,000 mẫu và batch 128, bảy batch là đầy đủ còn batch cuối chỉ có 104 mẫu. Batch chỉ có một mẫu còn tệ hơn: batch norm có thể báo lỗi, vì một giá trị duy nhất thì không có phương sai.
- **`persistent_workers=True`** giữ các worker sống giữa các epoch thay vì khởi động lại chúng.

**Worker import lại script của bạn.** Trên macOS và Windows, và trên Linux từ Python 3.14, một worker không khởi động như một bản sao của tiến trình chính. Nó là một tiến trình Python mới, còn trống, import lại script huấn luyện của bạn, và nhận dataset qua **pickle**: Python biến đối tượng dataset thành chuỗi byte, gửi đi, rồi dựng lại đối tượng đó trong worker. Từ đó có ba quy tắc:

- **Đặt phần code dựng mô hình và bắt đầu huấn luyện bên dưới `if __name__ == "__main__":`.** Code nằm dưới dòng này chỉ chạy khi chính bạn khởi động file, không chạy khi một worker import nó. Nếu thiếu dòng đó, worker nào cũng sẽ cố khởi động một lần huấn luyện của riêng nó, và Python dừng lại với lỗi `RuntimeError`.
- **Giữ cho dataset pickle được.** Pickle không gửi code của một lớp hay hàm, chỉ gửi tên của nó, và worker tìm tên đó trong file đã import. Vì vậy hãy định nghĩa lớp ở cấp ngoài cùng của một file, không đặt trong một hàm, và đừng truyền một `lambda` (hàm không có tên) làm transform.
- **Đừng để mảng lớn trong đối tượng dataset**, vì mỗi worker giữ một bản sao riêng của nó. Hãy đặt chúng trong file ánh xạ bộ nhớ (memory-mapped), loại file được đọc từ đĩa khi cần đến, và để mỗi worker tự mở file khi dùng lần đầu. Một ánh xạ mở sẵn trong `__init__` cũng bị pickle, nên bị chép trọn sang từng worker.

Bao nhiêu worker là đủ? Đủ để việc nạp dữ liệu theo kịp việc huấn luyện. Hình 3a đo điều này trên CPU của máy chủ, với một dataset ảnh JPEG. Với mỗi ảnh, worker giải mã file, cắt ra một phần ngẫu nhiên, lật ngẫu nhiên và chuẩn hóa (đưa giá trị pixel về một khoảng chuẩn). Mỗi batch có 64 ảnh.

**Chỉ nạp dữ liệu** (xanh). Tiến trình chính nạp được khoảng 740 ảnh mỗi giây. Một worker thì chậm hơn chút (630), vì giờ mỗi batch phải được chuyển giao từ một tiến trình khác, nhưng từ đó trở đi, gấp đôi số worker thì nạp được gần gấp đôi số ảnh: 1,280 ảnh mỗi giây với 2 worker, 2,620 với 4, 5,270 với 8 và 7,830 với 16.

**Kèm một bước huấn luyện 50 ms cho mỗi batch** (cam). Khi huấn luyện thật, các batch còn được dùng đến. Ở đây vòng lặp chờ 50 ms sau mỗi batch, thay cho một bước huấn luyện thật.

- Với `num_workers=0`, hai khoảng thời gian cộng lại. Nạp 64 ảnh với tốc độ 740 ảnh mỗi giây mất 64 / 740 ≈ 0.087 s, tức 87 ms, và bước huấn luyện mất thêm 50 ms. Như vậy là 137 ms mỗi batch, tức 64 / 0.137 ≈ 467 ảnh mỗi giây; đo được 465.
- Từ 2 worker trở lên, batch tiếp theo được nạp trong lúc bước huấn luyện đang chạy, nên chỉ còn tính thời gian của bước huấn luyện. Với 50 ms mỗi batch, không vòng lặp nào vượt được $$64 / 0.05 = 1280$$ ảnh mỗi giây. Tiến trình chính còn mất khoảng 10 ms để nhận mỗi batch từ worker. (Một batch là 64 ảnh, mỗi ảnh 3 · 224 · 224 số, mỗi số 4 byte, tổng cộng 38.5 MB.) Như vậy là 60 ms mỗi batch, tức khoảng 1,060 ảnh mỗi giây. Dùng hơn 2 worker không làm vòng lặp này nhanh hơn.

Trên một job thật, hãy nhìn mức sử dụng GPU (utilization), tức tỉ lệ thời gian nó làm việc ([[Monitoring GPUs]]). Nếu nó tụt xuống lặp đi lặp lại, và tăng lên khi bạn thêm worker, thì GPU đã phải chờ dữ liệu.

<figure class="nb-fig">
<img src="/assets/img/notebook/pytorch-essentials-dataloader-memory.png" alt="Hai panel. a: số ảnh mỗi giây theo num_workers (0, 1, 2, 4, 8, 16), thang log. Chỉ riêng loader: 739, 632, 1,279, 2,616, 5,267 và 7,825, sát đường nét đứt của mức tăng tuyến tính tính từ 1 worker. Với một bước huấn luyện 50 ms cho mỗi batch: 465 với 0 worker, 618 với 1, rồi đi ngang ở khoảng 1,050 đến 1,090 từ 2 worker trở lên, dưới trần chấm chấm 1,280 ảnh mỗi giây. b: bộ nhớ tăng thêm của tiến trình qua 60 batch validation. Với total += loss nó tăng theo đường thẳng tới 1,921 MiB; với total += loss.item() nó dao động trong khoảng 73 đến 113 MiB, còn với torch.no_grad() nó đi ngang ở khoảng 72 MiB." width="680" loading="lazy">
<figcaption>Hình 3. Hai phép đo trên CPU của máy chủ. (a) Số ảnh mỗi giây từ một <code>DataLoader</code> khi thêm worker. Xanh: chỉ nạp dữ liệu. Cam: kèm một bước huấn luyện giả 50 ms, nên bị chặn ở 1,280. Nét đứt: kết quả nếu worker nào cũng nạp được nhiều ảnh như worker đầu tiên. (b) Bộ nhớ của một vòng lặp validation, được giải thích ở <a href="#common-bugs">Các bug thường gặp</a>: cộng dồn các <em>tensor</em> loss giữ sống đồ thị của mọi batch (1,921 MiB sau 60 batch); dùng <code>loss.item()</code> hoặc <code>torch.no_grad()</code> thì bộ nhớ gần như không tăng. <a href="#figure-3-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: ảnh và đầu vào tổng hợp, đo thời gian trên CPU của máy chủ (PyTorch 2.14, máy chủ 128 lõi, chỉ dùng CPU). Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Chế độ train và eval {#train-and-eval-modes}

Hai lớp thông dụng hoạt động khác nhau khi huấn luyện và khi đánh giá, và `model.train()` / `model.eval()` chuyển đổi tất cả chúng trong mô hình cùng một lúc:

- **Dropout** ở chế độ huấn luyện đặt mỗi activation (mỗi số đầu ra của lớp đứng trước nó) về 0 với xác suất $$p$$, và nhân các giá trị còn lại với $$1/(1-p)$$. Với $$p = 0.2$$, khoảng 8 trong 10 activation được giữ lại, và mỗi cái được nhân với 1 / 0.8 = 1.25. Vì 8 · 1.25 = 10, tổng giữ nguyên về trung bình. Ở chế độ eval, dropout không làm gì. Nếu bạn đánh giá ở chế độ huấn luyện, một phần của mạng bị thiếu một cách ngẫu nhiên, nên dự đoán thường kém đi một chút, và hai lần đánh giá cùng một mô hình cho kết quả khác nhau.
- **Batch normalization** ở chế độ huấn luyện lấy mỗi activation trừ đi trung bình của batch hiện tại rồi chia cho độ lệch chuẩn của batch. Nó còn cập nhật trung bình trượt của giá trị trung bình và của phương sai: mặc định, trung bình mới bằng 0.9 lần trung bình cũ cộng 0.1 lần giá trị của batch này. Ở chế độ eval nó dùng các trung bình trượt này, nên dự đoán không phụ thuộc vào các mẫu khác trong batch. Nếu bạn quên `eval()`, kết quả validation phụ thuộc vào việc những mẫu nào nằm chung một batch, và mỗi lượt validation còn làm thay đổi các trung bình trượt.

`model.eval()` **không** tắt việc theo dõi gradient, và `torch.no_grad()` **không** chuyển các lớp sang chế độ eval. Một vòng lặp validation, dùng để đo mô hình trên những mẫu nó không được huấn luyện, cần cả hai. Hàm loss trả về trung bình trên một batch, nên vòng lặp nhân nó với số mẫu trong batch, cộng dồn, rồi cuối cùng chia cho tổng số mẫu. Nếu không, một batch cuối nhỏ hơn sẽ có trọng lượng như một batch đầy đủ:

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

*Checkpoint* là một file chứa trạng thái của một lần huấn luyện, để về sau bạn dùng mô hình hoặc huấn luyện tiếp. Hãy lưu state dict, đừng lưu nguyên đối tượng mô hình. State dict chỉ chứa tên và tensor, nên bạn vẫn nạp được nó sau khi chuyển code của mô hình sang file khác. Cả mô hình lưu dưới dạng đối tượng thì chứa tên lớp và tên file chứa lớp đó, và việc nạp sẽ báo lỗi nếu một trong hai đã đổi. Để tiếp tục huấn luyện, bạn cần nhiều hơn trọng số: trạng thái của optimizer (các trung bình trượt của Adam), scheduler, và số thứ tự của epoch hoặc bước. Hãy lưu cả trạng thái của các bộ sinh số ngẫu nhiên nếu lần chạy tiếp cần có đúng các lựa chọn ngẫu nhiên như khi không bị ngắt.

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

**Nạp theo đúng thứ tự.** `map_location="cpu"` nạp tensor lên CPU ngay cả khi chúng được lưu từ GPU, tránh lỗi trên máy không có GPU đó. Sau đó `load_state_dict` chép các giá trị sang device mà các tham số đang nằm. Vì vậy hãy chuyển mô hình sang device của nó và tạo optimizer trước, như trong vòng lặp huấn luyện, rồi mới nạp. Nếu bạn gọi `model.to(device)` sau `optimizer.load_state_dict`, các trung bình trượt của Adam vẫn nằm lại trên CPU trong khi các tham số ở trên GPU, và lần `optimizer.step()` tiếp theo sẽ báo lỗi.

**Cẩn thận với file từ người lạ.** Checkpoint được lưu bằng pickle, và việc nạp một file pickle có thể chạy đoạn code mà ai đó đã giấu trong nó. Từ PyTorch 2.6, `torch.load` mặc định dùng `weights_only=True`, chỉ chấp nhận tensor và các kiểu Python cơ bản như số, chuỗi và từ điển. Nhờ vậy một checkpoint độc hại khó chạy được code hơn nhiều, nhưng không phải là không thể (một lỗ hổng chỉ được vá từ PyTorch 2.10), nên hãy giữ PyTorch ở bản mới. Checkpoint chứa đối tượng khác cần `weights_only=False`, và chỉ dùng với file bạn tin tưởng.

**Đừng ghi đè trực tiếp lên file tốt gần nhất.** Hãy ghi ra một tên tạm trước, ví dụ `last.tmp`, rồi đổi tên nó thành `last.pt`. Nếu job bị dừng giữa lúc ghi, chỉ file tạm bị hỏng còn `last.pt` cũ vẫn nguyên vẹn ([[tmux and Long-Running Jobs]] và [[Job Schedulers and Slurm]] nói về các job bị dừng giữa chừng).

`load_state_dict` mặc định là nghiêm ngặt: nếu một tên trong file không có trong mô hình, hoặc ngược lại, nó báo lỗi. Lỗi này bảo vệ bạn, vì một lớp không được nạp sẽ giữ nguyên các trọng số ngẫu nhiên ban đầu. Một nguyên nhân thường gặp là tiền tố. Để huấn luyện trên nhiều GPU, mô hình được bọc trong `DataParallel` hoặc `DistributedDataParallel`, và khi đó mọi tên của nó bắt đầu bằng `module.`, nên `head.weight` thành `module.head.weight`. `torch.compile` cũng thêm `_orig_mod.` theo cách đó. Hãy bỏ tiền tố khỏi các tên. Đừng truyền `strict=False`: nó bỏ qua mọi tên không khớp mà không báo lỗi, và ở đây đó là tất cả các tên.

## Chuyển sang GPU {#moving-to-the-gpu}

Một phép toán chạy ở nơi đầu vào của nó nằm, và mọi đầu vào phải ở cùng một device. Với code của bạn, điều này nghĩa là:

- tạo `device` một lần và chuyển mô hình bằng `model.to(device)` (module được chuyển tại chỗ; tensor thì trả về một bản đã chuyển, nên phải viết `x = x.to(device)`);
- chuyển từng batch bên trong vòng lặp;
- tạo tensor mới trực tiếp trên đúng device: `torch.zeros(n, device=device)`, hoặc `torch.zeros_like(x)` để lấy theo device và dtype của `x`.

Các lời gọi GPU là **bất đồng bộ** (asynchronous): Python xếp mỗi phép toán vào hàng đợi của GPU rồi chạy tiếp dòng sau khi GPU còn chưa làm xong. Nó chỉ chờ khi cần một kết quả trên CPU, như với `.item()`, `.cpu()` và `print(tensor)`, hoặc khi bạn gọi `torch.cuda.synchronize()`. Điều này quan trọng trong hai trường hợp:

- **Ghi log.** Gọi `.item()` ở mỗi bước làm Python phải chờ ở mỗi bước. Hãy ghi log sau mỗi 50 bước chẳng hạn.
- **Đo thời gian.** Nếu bạn xem đồng hồ ngay sau `model(x)`, bạn đo thời gian xếp việc vào hàng đợi, không phải thời gian làm việc đó. Hãy gọi `torch.cuda.synchronize()` trước khi xem đồng hồ.

Ba bài khác tiếp tục từ đây. [[CUDA, Drivers and Python Environments]] nói về cài đặt PyTorch sao cho nó tìm thấy GPU. [[Mixed-Precision Training]] nói về dùng số 16 bit. [[Kernels and Compilers]] giải thích `model = torch.compile(model)`, thường giúp chính vòng lặp đó chạy nhanh hơn nhờ gộp nhiều phép toán GPU nhỏ thành một.

## Các bug thường gặp {#common-bugs}

Với phần lớn các bug dưới đây, việc huấn luyện vẫn chạy mà không có thông báo lỗi nào, và cho ra một mô hình sai hoặc kém hơn. Có hai loại làm chương trình dừng lại: bug về dtype và device thường báo lỗi, còn loss giữ lại dưới dạng tensor có thể làm đầy bộ nhớ.

**Quên `zero_grad()`.** Khi đó `.grad` chứa tổng gradient của mọi bước từ đầu tới giờ. Nếu gradient ở mỗi bước xấp xỉ nhau, bước thứ 100 của SGD lớn gấp 100 lần mức đúng. Và vì phần lớn tổng đó đến từ các bước cũ, nó vẫn chỉ theo hướng cũ sau khi hướng đúng đã đổi. Adam chia cho độ lớn của gradient nên các bước vẫn nhỏ, nhưng chúng cũng đi theo các gradient cũ. Loss nhảy lên xuống hoặc tăng không giới hạn.

**Quên `model.eval()`** khi validation: dropout vẫn bật và batch norm dùng thống kê của batch, nên điểm validation thay đổi giữa các lần đánh giá và thường thấp hơn mức đúng. Lỗi ngược lại là quên gọi lại **`model.train()`** sau đó: khi ấy huấn luyện tiếp tục với dropout bị tắt.

**Broadcasting về shape trong hàm loss.** Một mô hình hồi quy (mô hình dự đoán một con số, như giá tiền) trả ra shape `(8, 1)` cho một batch 8 mẫu, còn target có shape `(8,)`. Trong `pred - target`, target được tính là `(1, 8)`, cả hai bên đều bị lặp lại, và kết quả có shape `(8, 8)`: mọi dự đoán trừ mọi target, 64 hiệu thay vì 8. Trung bình của chúng là một con số vẫn giảm trong lúc huấn luyện, nên không có gì trông sai cả. Nhưng nó nhỏ nhất khi mọi dự đoán đều bằng trung bình của các target, nên mô hình học cách bỏ qua đầu vào. Hàm `F.mse_loss` có sẵn của PyTorch in ra cảnh báo trong trường hợp này; loss tự viết thì không. `pred.squeeze(1)` bỏ chiều có kích thước 1. Bạn cũng có thể thêm `assert pred.shape == target.shape`, lệnh này dừng chương trình nếu hai shape khác nhau:

```python
pred, target = torch.randn(8, 1), torch.randn(8)
print((pred - target).shape)          # torch.Size([8, 8]), not [8]
loss = ((pred.squeeze(1) - target) ** 2).mean()
```

**Không khớp dtype.** Nếu bạn cộng một tensor int64 với một tensor float32, PyTorch tự đổi số nguyên thành số thực. Nhiều hàm thì không: nhân ma trận int64 với float32 báo lỗi, và `nn.CrossEntropyLoss` cần nhãn lớp là số kiểu int64 (0, 1, 2, ...), không phải số thực. Ảnh được nạp vào ở dạng uint8, tức số nguyên từ 0 đến 255 trong 8 bit. Kết quả lớn hơn sẽ quay lại từ 0, nên 200 + 100 cho ra 300 − 256 = 44, mà không báo lỗi. Vì vậy hãy chuyển ảnh sang số thực, và chia cho 255 để được giá trị từ 0 đến 1, trước khi tính toán với chúng. `__getitem__` của dataset là chỗ phù hợp để làm việc này.

**Dữ liệu nằm trên các device khác nhau.** Lỗi "Expected all tensors to be on the same device" nghĩa là có một tensor còn nằm trên CPU: thường là một tensor tạo bên trong `forward` bằng `torch.tensor(...)` mà không có `device=`, hoặc một tensor hằng số mà mô hình dùng, như một mask cố định (các giá trị đúng/sai cho biết dùng vị trí nào). Bên trong một module, hãy đăng ký những hằng số như vậy làm buffer (`self.register_buffer("w", w)`), để `model.to(device)` chuyển cả chúng đi.

**Rò rỉ đồ thị khi cộng dồn loss dưới dạng tensor.** Nếu `loss` là một tensor thì `total` cũng vậy, và `total += loss` là một phép toán được autograd ghi lại. Khi đó `total` nối với đồ thị của mọi loss đã cộng vào nó, và Python không thể giải phóng một đồ thị còn đang được nối với thứ gì đó. Trong vòng lặp validation không có `torch.no_grad()`, mỗi đồ thị giữ các activation của batch tương ứng. Trong Hình 3b, mỗi batch thêm khoảng 32 MiB, nên 60 batch thêm 60 · 32 = 1,920 MiB, cho tới lúc đầy bộ nhớ. Trong vòng lặp huấn luyện, `backward()` đã giải phóng các activation, nhưng các nút của đồ thị vẫn còn, nên bộ nhớ vẫn tăng một chút sau mỗi bước. Hãy cộng dồn `loss.item()` (một số Python) hoặc `loss.detach()` (một tensor đã cắt khỏi đồ thị), và chạy đánh giá dưới `torch.no_grad()`.

**Áp dụng softmax hai lần.** Đặt `softmax` trong mô hình rồi dùng `nn.CrossEntropyLoss` (vốn đã tự áp dụng log-softmax) vẫn huấn luyện được, nhưng kém. Khi đó hàm loss nhận các xác suất, nằm giữa 0 và 1, và coi chúng là logit. Lấy 4 lớp và một mô hình hoàn toàn chắc chắn và đúng: các xác suất của nó là 1, 0, 0, 0. Lần softmax thứ hai biến chúng thành 0.48, 0.17, 0.17, 0.17, nên loss là −ln 0.475 ≈ 0.74 trong khi đáng lẽ phải là 0. Gradient cũng trở nên nhỏ, và việc học chậm đi. Hãy trả về logit.

[[Debugging Training]] trình bày phương pháp chung để tìm những bug không có trong danh sách này. Nó bắt đầu bằng hai phép thử: loss trước khi huấn luyện có đúng giá trị mong đợi không, và mô hình có học thuộc lòng được một batch duy nhất không.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">`a = torch.arange(6.0).reshape(2, 3)` và `b = a[0]`. Bạn chạy `b[1] = 7`. Bây giờ `a` là gì, và vì sao?</summary>

`a` là `[[0, 7, 2], [3, 4, 5]]`. Lấy chỉ số một hàng trả về một view dùng chung bộ nhớ với `a`, nên ghi vào `b` là ghi vào `a`. Dùng `a[0].clone()` nếu bạn cần một bản sao độc lập.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong ví dụ của Hình 1, bạn tính `L` rồi gọi `L.backward()` hai lần liên tiếp, mỗi lần dựng lại đồ thị, mà không xóa gradient. `w.grad` bằng bao nhiêu?</summary>

**16.** Mỗi lượt backward cộng gradient của nó (8) vào `w.grad`, và ở giữa không có gì xóa nó, nên nó chứa 8 + 8. Đó là lý do vòng lặp huấn luyện gọi `optimizer.zero_grad()` một lần mỗi bước.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đồng nghiệp bọc vòng lặp validation trong `torch.no_grad()` nhưng không bao giờ gọi `model.eval()`. Mô hình của họ có dropout và batch norm. Điều gì sai?</summary>

Không có đồ thị nào được dựng, nên bộ nhớ ổn, nhưng dropout vẫn bỏ bớt activation và batch norm vẫn chuẩn hóa bằng thống kê của batch và cập nhật trung bình trượt. Điểm validation thay đổi giữa các lần đánh giá, thường thấp hơn thực tế, và phụ thuộc vào việc những mẫu nào nằm chung một batch. Mỗi lượt validation còn làm thay đổi các trung bình mà batch norm sẽ dùng về sau. `no_grad` và `eval` làm hai việc khác nhau; bạn cần cả hai.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Huấn luyện chậm và `nvidia-smi` cho thấy GPU dùng 30%, có lúc tụt về 0. DataLoader đang để `num_workers=0`. Bạn thử gì trước, và làm sao biết là có ích?</summary>

Nhiều khả năng việc nạp dữ liệu là nút thắt: với 0 worker, tiến trình chính giải mã và augment từng batch trong khi GPU chờ. Đặt `num_workers` thành 4 chẳng hạn (và `pin_memory=True`); nếu số bước mỗi giây tăng lên và những lần tụt biến mất, thì việc nạp dữ liệu đúng là vấn đề. Khi việc nạp đã nhanh hơn thời gian một bước, thêm worker không giúp gì nữa (Hình 3a).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Checkpoint của bạn chỉ có `state_dict` của mô hình. Sau khi tiếp tục huấn luyện, loss nhảy vọt lên trong vài trăm bước rồi mới ổn định. Thiếu gì?</summary>

Nhiều khả năng là trạng thái của optimizer, và có thể cả scheduler. Adam khởi động lại với các trung bình trượt còn trống. Khi đó ở bước đầu tiên nó thay đổi gần như mọi tham số một lượng xấp xỉ cả learning rate, dù gradient nhỏ tới đâu, và điều này làm xáo trộn các trọng số đã huấn luyện cho tới khi các trung bình đầy trở lại. Còn một scheduler bắt đầu lại từ bước 0 có thể lặp lại warm-up (giai đoạn đầu, khi learning rate tăng dần từ một giá trị nhỏ) hoặc nhảy tới sai learning rate. Hãy lưu và nạp `optimizer.state_dict()`, state dict của scheduler và bộ đếm bước cùng với mô hình.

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

(b) Bộ nhớ tăng thêm của một vòng lặp validation qua 60 batch, mỗi batch 512 mẫu, chạy qua một MLP (mạng chỉ gồm các lớp kết nối đầy đủ) có ba lớp, 1,024 đầu vào, hai lớp ẩn 4,096 và 10 đầu ra, ở chế độ eval, không có <code>torch.no\_grad()</code> trừ khi ghi rõ. Cộng tensor loss của mỗi batch vào một biến tổng sẽ giữ sống đồ thị của mọi batch, cùng các activation đã lưu: tiến trình phình thêm khoảng 32 MiB mỗi batch, tới 1,921 MiB sau 60 batch. Cộng <code>loss.item()</code> thay vào đó cho phép mỗi đồ thị được giải phóng ngay khi batch tiếp theo thế chỗ, nên sau vài batch đầu bộ nhớ chỉ dao động trong khoảng 73 đến 113 MiB. <code>torch.no\_grad()</code> thì không bao giờ dựng đồ thị và giữ ở mức khoảng 72 MiB.

</div>
