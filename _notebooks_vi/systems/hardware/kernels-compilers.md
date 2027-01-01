---
title: Kernels and Compilers
subtitle: "Kernel và trình biên dịch"
updated: 2027-01-01
order: 4
tags: [hardware, compilers]
aliases: [Triton, torch.compile, Kernel Fusion, CUDA Kernels]
---
> **Vì sao quan trọng?** Một dòng PyTorch như `y = torch.softmax(x, -1)` sẽ trở thành một hay nhiều *kernel*, tức các chương trình chạy trên GPU. Cách chia các kernel đó quyết định mô hình chạy ở 5% hay 60% hiệu năng đỉnh của phần cứng: quá nhiều kernel nhỏ thì GPU phải chờ CPU, quá nhiều kernel theo phần tử chạy riêng rẽ thì GPU phải chờ bộ nhớ. Gộp kernel (kernel fusion), Triton và `torch.compile` là những công cụ sửa được điều này mà không cần viết CUDA bằng tay, và chúng đứng sau phần lớn tốc độ của các hệ thống huấn luyện và phục vụ mô hình hiện đại.

**Cần biết trước:** [[How a GPU Works]] · [[Memory Hierarchy and Bandwidth]] · [[Arithmetic Intensity and the Roofline Model]]<br>**Đọc tiếp:** [[Activation Checkpointing]] · [[FlashAttention]] · [[Inference Serving]]
{: .nb-path}

## Từ một dòng Python đến các kernel trên GPU {#from-a-line-of-python-to-kernels-on-the-gpu}
Hãy chạy `y = torch.nn.functional.gelu(x @ W + b)` trong PyTorch thông thường (chế độ *eager*). Mỗi lần dòng này chạy, ba việc lần lượt xảy ra:

1. Trình thông dịch Python gọi `matmul`. Bộ điều phối (dispatcher) của PyTorch kiểm tra kiểu dữ liệu, thiết bị và kích thước, cấp phát bộ nhớ cho đầu ra, rồi yêu cầu driver CUDA **khởi chạy (launch)** một kernel nhân ma trận của cuBLAS. Lời gọi trả về ngay khi lệnh khởi chạy được xếp vào hàng đợi; GPU sẽ chạy nó sau.
2. Với `+ b` cũng vậy: thêm một lần điều phối, thêm một lần khởi chạy, một kernel theo phần tử đọc kết quả nhân ma trận từ HBM và ghi ra một tensor mới.
3. Với `gelu` cũng vậy: một kernel thứ ba đọc tensor đó và ghi ra `y`.

Như trong [[How a GPU Works#Kernels, warps and blocks|How a GPU Works]], một **kernel** là một hàm được một grid gồm các thread block chạy trên GPU. PyTorch eager ánh xạ (đại khái) mỗi toán tử thành một kernel. Cách này đơn giản và linh hoạt, vì mọi luồng điều khiển Python đều dùng được, nhưng phải trả hai cái giá. Mỗi kernel tốn một chi phí khởi chạy cố định ở phía CPU, và mỗi ranh giới giữa hai kernel là một chuyến đi qua HBM: kernel tạo ra dữ liệu ghi đầu ra vào bộ nhớ, kernel dùng dữ liệu lại đọc nó lên.

### Ba kiểu chậm {#three-ways-to-be-slow}
Bài "Making Deep Learning Go Brrrr" của Horace He chia thời gian của một bước vào ba nhóm, còn roofline cho ta công thức. Với một kernel làm $$F$$ FLOP và di chuyển $$B$$ byte trên một GPU có năng lực tính toán đỉnh $$\pi$$ và băng thông $$\beta$$:

$$
T_{\text{kernel}} \approx \max\!\left(\frac{F}{\pi}, \frac{B}{\beta}\right) ,
$$

và GPU chỉ chạy được kernel đó nếu CPU đã khởi chạy nó kịp lúc. Vì vậy một bước có thể:

- **compute-bound** (bị giới hạn bởi tính toán): $$F/\pi$$ chiếm ưu thế. Đó là các phép nhân ma trận lớn; cách chữa là kernel tốt hơn và độ chính xác thấp hơn.
- **memory-bound** (bị giới hạn bởi bộ nhớ): $$B/\beta$$ chiếm ưu thế. Đó là các phép toán theo phần tử, chuẩn hóa, rút gọn (reduction); cách chữa là **gộp kernel**, để di chuyển ít byte hơn.
- **overhead-bound** (bị giới hạn bởi chi phí phụ): CPU không phát kernel kịp tốc độ GPU chạy xong chúng. Đó là tensor nhỏ, rất nhiều phép toán tí hon, decode với batch 1; cách chữa là bớt số lần khởi chạy, dùng **CUDA graph**, hoặc tăng batch.

[[Arithmetic Intensity and the Roofline Model|Mô hình Roofline]] xử lý hai trường hợp đầu. Bài này chủ yếu nói về trường hợp thứ hai và thứ ba, nơi trình biên dịch thực sự phát huy tác dụng.

### Khi nào chi phí phụ trở nên đáng kể? {#when-does-overhead-matter}
Giả sử PyTorch eager tốn khoảng 10 µs thời gian CPU cho mỗi toán tử (gồm cả Python, dispatcher và driver; con số thật tùy máy và tùy toán tử, nên hãy đo bằng profiler). Một phép GELU trên tensor $$2^{20}$$ phần tử bf16 đọc 2 MiB và ghi 2 MiB. Trên A100 80GB với băng thông HBM khoảng 2.0 TB/s:

$$
T_{\text{GELU}} \approx \frac{4 \times 2^{20} \text{ bytes}}{2.0 \times 10^{12} \text{ bytes/s}} \approx 2.1\ \mu\text{s} .
$$

GPU chạy xong kernel nhanh gấp năm lần thời gian CPU cần để khởi chạy kernel tiếp theo, nên GPU để không (idle) khoảng 80% thời gian. Quy tắc nhẩm: khi một kernel điển hình chạy trên GPU mất ít thời gian hơn việc khởi chạy nó trên CPU, bạn đang overhead-bound, và không kernel nhanh hơn nào giúp được. Đó là lý do các mô hình nhỏ, batch nhỏ và việc decode từng token thường bị Python giới hạn, chứ không phải GPU.

## Gộp kernel {#kernel-fusion}
Các phép toán theo phần tử và phép rút gọn có cường độ số học thấp hơn rất nhiều so với điểm gãy khoảng 156 FLOP mỗi byte của A100, nên thời gian của chúng chính là thời gian di chuyển byte. Gộp một chuỗi các phép đó vào một kernel giúp giữ các giá trị trung gian trong register hoặc shared memory, và chỉ ghi ra kết quả cuối cùng.

<figure class="nb-fig">
<div class="nb-widget" data-widget="roofline" data-config='{"gpu":"a100","op":"layernorm","size":16777216}'></div>
<figcaption>Thử xem: LayerNorm làm khoảng 7 FLOP mỗi phần tử trong khi đọc và ghi mỗi chiều 2 byte, tức khoảng 1.75 FLOP mỗi byte, nằm bên trái điểm gãy tới hai bậc độ lớn. Tăng kích thước không bao giờ đẩy nó lên cao hơn trên đường dốc; chỉ có di chuyển ít byte hơn mới làm được, và đó chính là việc của gộp kernel.</figcaption>
</figure>

Hình 1 cho thấy cái giá đó trong một mô hình thật, một lớp encoder BERT viết bằng PyTorch: các phép chuẩn hóa (softmax, LayerNorm) và các phép toán theo phần tử (bias, dropout, hàm kích hoạt) chiếm khoảng 0.2% số FLOP nhưng gần 40% thời gian chạy, và toàn bộ thời gian đó là để di chuyển byte.

<figure class="nb-fig">
<img src="/assets/img/notebook/kernels-compilers-bert-flops-runtime.png" alt="Bảng gồm các cột loại toán tử, phần trăm FLOP và phần trăm thời gian chạy. Phép co tensor (tensor contraction): 99.80 phần trăm FLOP, 61.0 phần trăm thời gian chạy. Chuẩn hóa thống kê: 0.17 và 25.5. Theo phần tử: 0.03 và 13.5." width="420" loading="lazy">
<figcaption>Hình 1. Tỉ lệ FLOP và tỉ lệ thời gian chạy theo loại toán tử khi huấn luyện một lớp encoder BERT-large trong PyTorch. Phép nhân ma trận làm gần như toàn bộ phần tính toán nhưng chỉ chiếm 61% thời gian; các phép chuẩn hóa và phép toán theo phần tử, vốn memory-bound, chiếm 39% còn lại, và đó là phần thời gian mà gộp kernel có thể giành lại.
<span class="nb-credit">Nguồn: Ivanov et al. (2021), <a href="https://arxiv.org/abs/2007.00072">Data Movement Is All You Need: A Case Study on Optimizing Transformers</a>, Table 1.</span></figcaption>
</figure>

### Softmax, từng kernel một {#softmax-kernel-by-kernel}
Xét [[Softmax]] theo hàng của một tensor bf16 có $$M$$ phần tử, viết theo cách ổn định số học của [[Numerical Stability|Log-Sum-Exp]]: trừ đi giá trị lớn nhất của hàng, lấy mũ, rồi chia cho tổng của hàng. Ở chế độ eager, đó là năm kernel. Hãy đếm số byte HBM của từng kernel (mỗi phần tử 2 byte; giá trị lớn nhất và tổng của mỗi hàng rất nhỏ nên bỏ qua):

| kernel | đọc | ghi | số byte |
|---|---|---|---|
| `m = x.max(-1)` | $$x$$ | (một số cho mỗi hàng) | $$2M$$ |
| `t = x - m` | $$x$$ | $$t$$ | $$4M$$ |
| `e = t.exp()` | $$t$$ | $$e$$ | $$4M$$ |
| `s = e.sum(-1)` | $$e$$ | (một số cho mỗi hàng) | $$2M$$ |
| `y = e / s` | $$e$$ | $$y$$ | $$4M$$ |

Tổng cộng là $$16M$$ byte. Một kernel đã gộp, trong đó mỗi chương trình nạp cả một hàng vào SRAM, tính max, exp, tổng và phép chia ngay tại đó, rồi ghi hàng ra một lần, chỉ di chuyển

$$
\underbrace{2M}_{\text{read } x} + \underbrace{2M}_{\text{write } y} = 4M \text{ bytes},
$$

tức một phần tư lưu lượng, nên nhanh hơn khoảng 4 lần với cùng số FLOP. Nó cũng không bao giờ phải cấp phát $$t$$ và $$e$$.

<figure class="nb-fig">
<svg viewBox="0 0 600 170" width="600" role="img" aria-label="Lưu lượng HBM của softmax: năm kernel eager di chuyển 16M byte, một kernel gộp di chuyển 4M byte">
<text class="t" x="112" y="49" text-anchor="end">eager: 5 kernel</text>
<rect class="f1" fill-opacity="0.45" x="120.0" y="30" width="50.0" height="28"/>
<rect class="ax thin" x="120.0" y="30" width="50.0" height="28"/>
<text class="ts tc" x="145.0" y="48">max</text>
<text class="ts tc" x="145.0" y="72">đọc x</text>
<rect class="f2" fill-opacity="0.45" x="170.0" y="30" width="100.0" height="28"/>
<rect class="ax thin" x="170.0" y="30" width="100.0" height="28"/>
<text class="ts tc" x="220.0" y="48">sub</text>
<text class="ts tc" x="220.0" y="72">x → t</text>
<rect class="f3" fill-opacity="0.45" x="270.0" y="30" width="100.0" height="28"/>
<rect class="ax thin" x="270.0" y="30" width="100.0" height="28"/>
<text class="ts tc" x="320.0" y="48">exp</text>
<text class="ts tc" x="320.0" y="72">t → e</text>
<rect class="f1" fill-opacity="0.45" x="370.0" y="30" width="50.0" height="28"/>
<rect class="ax thin" x="370.0" y="30" width="50.0" height="28"/>
<text class="ts tc" x="395.0" y="48">sum</text>
<text class="ts tc" x="395.0" y="72">đọc e</text>
<rect class="f2" fill-opacity="0.45" x="420.0" y="30" width="100.0" height="28"/>
<rect class="ax thin" x="420.0" y="30" width="100.0" height="28"/>
<text class="ts tc" x="470.0" y="48">div</text>
<text class="ts tc" x="470.0" y="72">e → y</text>
<text class="tb" x="526.0" y="49">16M byte</text>
<text class="t" x="112" y="109" text-anchor="end">gộp: 1 kernel</text>
<rect class="f3" fill-opacity="0.45" x="120.0" y="90" width="100.0" height="28"/>
<rect class="ax thin" x="120.0" y="90" width="100.0" height="28"/>
<text class="ts tc" x="170.0" y="108">softmax</text>
<text class="ts tc" x="170.0" y="132">x → y</text>
<text class="tb" x="226.0" y="109">4M byte</text>
<line class="ax" x1="120" y1="150" x2="520" y2="150"/>
<line class="ax" x1="120" y1="150" x2="120" y2="154"/><text class="ts tc" x="120" y="166">0M</text>
<line class="ax" x1="220" y1="150" x2="220" y2="154"/><text class="ts tc" x="220" y="166">4M</text>
<line class="ax" x1="320" y1="150" x2="320" y2="154"/><text class="ts tc" x="320" y="166">8M</text>
<line class="ax" x1="420" y1="150" x2="420" y2="154"/><text class="ts tc" x="420" y="166">12M</text>
<line class="ax" x1="520" y1="150" x2="520" y2="154"/><text class="ts tc" x="520" y="166">16M</text>
</svg>
<figcaption>Hình 2. Lưu lượng HBM của softmax theo hàng trên M phần tử bf16. Năm kernel eager, mỗi kernel đọc và ghi toàn bộ tensor (tổng cộng 16M byte); một kernel gộp chỉ đọc x một lần và ghi y một lần (4M byte).</figcaption>
</figure>

Khi một hàng quá dài để vừa SRAM, muốn ghi ra softmax thì phải đi qua hàng đó hai lượt: một lượt để tìm tổng, và một lượt để chia cho tổng. Nhưng attention không cần bản thân softmax, mà chỉ cần một tổng có trọng số tính từ nó. Để tính tổng này, một lượt là đủ nhờ mẹo online softmax: giữ một giá trị max tạm thời (running max) và một tổng tạm thời, tổng này được điều chỉnh lại theo tỉ lệ mỗi khi max thay đổi. Đó chính là bước giúp [[FlashAttention]] gộp cả một lớp attention vào một kernel.

### Gộp vào phần epilogue của phép nhân ma trận {#fusing-into-a-matmuls-epilogue}
Phép nhân ma trận là compute-bound, nhưng *đầu ra* của nó vẫn phải đi qua HBM, và một phép toán theo phần tử ngay sau đó lại đọc đầu ra này lên. Việc đó tốn bao nhiêu? Xét lớp MLP đầu tiên của một mô hình cỡ 7B: $$m = 8192$$ token, $$d = 4096$$, ma trận trọng số $$d \times 4d$$, rồi đến bias và GELU.

1. Đầu ra của phép nhân ma trận có $$m \times 4d = 8192 \times 16{,}384 \approx 1.34 \times 10^8$$ số. Ở bf16 đó là khoảng 0.27 GB.
2. Ở chế độ eager, tensor này đi qua HBM thêm bốn lần: phép cộng bias đọc nó rồi ghi ra, sau đó GELU đọc nó rồi ghi ra.

Thừa số 2 ở đầu là 2 byte cho mỗi số, và mỗi số hạng trong ngoặc là một lần đọc và một lần ghi:

$$
\text{extra bytes} = 2 \times (2 \cdot 4md + 2 \cdot 4md) = 32\,md \approx 1.07 \text{ GB} .
$$

Ở 2 TB/s, lượng này mất khoảng 0.54 ms. Bản thân phép nhân ma trận là $$2 \cdot m \cdot d \cdot 4d \approx 1.1 \times 10^{12}$$ FLOP, khoảng 3.5 ms ở mức đỉnh 312 TFLOP/s, và gần 5 ms ở mức thực tế 70%. Như vậy hai phép toán theo phần tử tưởng "miễn phí" làm lớp này chậm thêm 10–15%.

Một **epilogue** (phần kết) được gộp sẽ tránh được điều này. Đó là một phần việc thêm ở cuối kernel nhân ma trận: kernel áp bias và GELU lên tile tích lũy khi tile còn nằm trong register, rồi mới ghi nó ra. Nhờ vậy lưu lượng thừa biến mất.

### Gộp kernel làm được gì và không làm được gì {#what-fusion-can-and-cannot-do}
Gộp kernel có ích khi có một bên tạo ra và một bên dùng cùng một tensor, và bên dùng là memory-bound: chuỗi các phép toán từng điểm (pointwise), một phép pointwise dẫn vào một phép rút gọn (như trong softmax hay LayerNorm), và phần epilogue hoặc prologue (phần mở đầu) của phép nhân ma trận. Nó không giúp được một phép toán đơn lẻ vốn đã memory-bound (một phép toán theo phần tử lớn đọc hai đầu vào), và không gộp được qua một điểm mà ở đó cả một phép rút gọn phải hoàn tất trước khi làm tiếp, trừ khi có một mẹo đại số như online softmax gỡ bỏ sự phụ thuộc đó. Việc tìm ra những mẹo như vậy phần lớn vẫn là việc của con người.

Khi huấn luyện còn một vướng mắc nữa. Lượt backward cần một số giá trị trung gian của lượt forward. Một kernel forward đã gộp, không bao giờ ghi $$t$$ hay $$e$$ ra bộ nhớ, thì hoặc vẫn phải lưu lại thứ gì đó cho lượt backward, hoặc phải tính lại ở lượt backward. Trình biên dịch quyết định điều này cho từng tensor, và đây là chỗ gộp kernel gắn với [[Activation Checkpointing]].

## Viết kernel bằng Triton {#writing-kernels-in-triton}
CUDA C++ bắt bạn lập trình từng thread: bạn chọn thread nào nạp phần tử nào, tự tay đưa các tile vào shared memory, đồng bộ hóa, tránh bank conflict, và sắp xếp để các lệnh đọc được coalesced. **Triton**, một ngôn ngữ nhúng trong Python kèm trình biên dịch do OpenAI phát triển, nâng đơn vị lập trình từ một thread lên một **block**. Bạn viết một *chương trình* (program) làm việc trên cả tile (vector hoặc ma trận nhỏ) cùng lúc, khởi chạy một grid gồm các bản thể (instance) của chương trình, và trình biên dịch tự quyết định thread, warp, register và shared memory sẽ thực hiện mỗi phép toán trên tile như thế nào.

### Mô hình lập trình theo block {#the-block-program-model}
Một kernel Triton là một hàm Python được gắn decorator `@triton.jit`. Bên trong hàm:

- `tl.program_id(axis)` cho biết đây là bản thể nào trong grid, giống `blockIdx` trong CUDA;
- `tl.arange(0, BLOCK)` tạo một vector các độ lệch (offset), nhờ đó một chương trình xử lý `BLOCK` phần tử;
- `tl.load(ptr + offsets, mask=...)` và `tl.store(...)` di chuyển cả tile giữa HBM và bộ nhớ trên chip; mask xử lý phần rìa bị lẻ;
- các phép số học, `tl.max`, `tl.sum`, `tl.exp` và `tl.dot` tác động lên cả tile.

Đây là phép softmax đã gộp ở Hình 2, mỗi hàng một chương trình:

```python
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(y_ptr, x_ptr, n_cols, row_stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)                       # one program instance per row
    cols = tl.arange(0, BLOCK)                   # BLOCK >= n_cols, a power of two
    mask = cols < n_cols
    x = tl.load(x_ptr + row * row_stride + cols, mask=mask, other=-float("inf"))
    x = x.to(tl.float32)                         # do the math in fp32
    x = x - tl.max(x, axis=0)                    # the row stays in registers
    num = tl.exp(x)
    y = num / tl.sum(num, axis=0)
    tl.store(y_ptr + row * row_stride + cols, y.to(y_ptr.dtype.element_ty), mask=mask)

# launch: a grid of n_rows programs
# softmax_kernel[(n_rows,)](y, x, n_cols, x.stride(0), BLOCK=triton.next_power_of_2(n_cols))
```

Trong đó không có chỗ nào nhắc đến thread hay warp. Trình biên dịch chia vector rộng `BLOCK` cho các thread của chương trình, làm cho các lệnh đọc được coalesced, và cài đặt `tl.max` cùng `tl.sum` thành các phép rút gọn qua những thread đó. Các làn bị mask che đi sẽ nạp `-inf`, mà hàm mũ biến thành 0, nên phần đệm không làm thay đổi tổng.

### Nhân ma trận chia tile chỉ trong vài dòng {#a-tiled-matmul-in-a-few-lines}
[[How a GPU Works#How a matmul reuses data|Phép nhân ma trận chia tile]] là nơi mô hình lập trình theo block phát huy rõ nhất. Mỗi chương trình tính một tile $$B_M \times B_N$$ của $$C = AB$$ và đi dọc theo $$K$$ theo từng bước $$B_K$$ (bản phác thảo này bỏ qua mask, nên giả định các kích thước chia hết):

```python
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                  s_am, s_ak, s_bk, s_bn, s_cm, s_cn,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)           # rows of this output tile
    rn = pid_n * BN + tl.arange(0, BN)           # columns of this output tile
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)   # fp32 accumulator in registers
    for k in range(0, K, BK):
        a = tl.load(a_ptr + rm[:, None] * s_am + (k + rk)[None, :] * s_ak)
        b = tl.load(b_ptr + (k + rk)[:, None] * s_bk + rn[None, :] * s_bn)
        acc += tl.dot(a, b)                      # runs on the Tensor Cores
    # epilogue: a bias add or activation could be applied to acc here, for free
    tl.store(c_ptr + rm[:, None] * s_cm + rn[None, :] * s_cn, acc.to(tl.bfloat16))
```

Hãy đếm mức dùng lại. Mỗi vòng lặp nạp $$B_M B_K + B_K B_N$$ số và làm $$2 B_M B_N B_K$$ FLOP. Với $$B_M = B_N = 128$$:

$$
\frac{2 \cdot 128 \cdot 128 \cdot B_K}{128 B_K + 128 B_K} = 128 \text{ FLOPs per number} = 64 \text{ FLOPs per byte in bf16},
$$

đúng bằng cường độ của kernel CUDA chia tile bằng tay trong [[How a GPU Works]], vì đây là cùng một thuật toán. Điều Triton thêm vào là: `tl.dot` được ánh xạ thành các lệnh Tensor Core, trình biên dịch tự xếp việc nạp lát $$B_K$$ tiếp theo chạy song song (pipeline) với `tl.dot` hiện tại, và dòng chú thích epilogue ở trên chính là chỗ đặt bias hay GELU được gộp vào.

### Tự động dò cấu hình (autotuning) {#autotuning}
Giá trị tốt nhất của $$B_M, B_N, B_K$$, số warp mỗi chương trình và độ sâu pipeline đều tùy thuộc vào GPU và kích thước dữ liệu: tile lớn hơn nghĩa là dùng lại nhiều hơn nhưng có ít chương trình hơn để chia cho các SM, và tile phải vừa register lẫn shared memory. Decorator `@triton.autotune` của Triton nhận một danh sách cấu hình, đo thời gian từng cấu hình ở lần gọi đầu tiên với một kích thước cho trước, rồi lưu lại cấu hình nhanh nhất. Các bài hướng dẫn của Triton còn sắp xếp lại thứ tự các chương trình để những chương trình chạy cùng lúc dùng chung các hàng của $$A$$ và các cột của $$B$$ trong cache L2, nhờ đó tiết kiệm thêm lưu lượng HBM với các phép nhân ma trận lớn.

Với phép nhân ma trận, một kernel Triton được tinh chỉnh tốt thường gần bằng cuBLAS. Giá trị thật của Triton nằm ở mọi thứ xung quanh: chuẩn hóa đã gộp, các biến thể attention đã gộp, phép nhân ma trận lượng tử hóa với bước giải lượng tử nằm trong prologue, optimizer tự viết. Đó là những kernel không thư viện nào có sẵn, được viết bằng vài chục dòng Python thay vì hàng trăm dòng CUDA.

## torch.compile {#torchcompile}
Viết kernel bằng tay cho từng mô hình là cách làm không scale được. Một **trình biên dịch** (compiler) nhìn vào toàn bộ phép tính, tìm các nhóm có thể gộp, và tự sinh ra kernel. `torch.compile(model)` trong PyTorch 2 làm việc này qua ba giai đoạn.

### Thu đồ thị bằng TorchDynamo {#graph-capture-with-torchdynamo}
Để tối ưu xuyên qua nhiều toán tử, trình biên dịch trước hết cần nhìn thấy chúng cùng lúc, dưới dạng một *đồ thị* (graph): bản ghi cho biết những phép toán nào được chạy và đầu ra nào đi vào đầu vào nào. Với `gelu(x @ W + b)`, đồ thị là matmul → add → GELU, và nhìn vào đó trình biên dịch thấy rằng phép cộng và GELU có thể gộp lại. PyTorch eager không có đồ thị như vậy: nó chỉ chạy Python, hết dòng này đến dòng khác.

**TorchDynamo** dựng đồ thị ngay khi hàm của bạn được gọi:

1. Nó chen vào ngay trước khi Python chạy hàm, qua một điểm móc (hook) mà CPython cung cấp (API PEP 523), rồi đọc bytecode của hàm, tức các lệnh cấp thấp mà Python sẽ thực thi.
2. Nó đi qua các lệnh này ở dạng ký hiệu (symbolic), dùng các ký hiệu giữ chỗ thay cho tensor thật, và ghi mọi phép toán tensor vào một đồ thị FX, định dạng của PyTorch cho loại đồ thị này.
3. Phần Python thông thường (vòng lặp qua các lớp, tra cứu thuộc tính, câu lệnh if trên các cờ cấu hình) được thực thi ngay lúc đó, gọi là lúc trace, và biến mất khỏi đồ thị. Chẳng hạn một vòng lặp qua 32 lớp để lại trong đồ thị các phép toán của 32 lớp, còn vòng lặp thì không còn.

Có hai cơ chế giúp cách làm này an toàn:

- **Guard (điều kiện kiểm tra).** Đồ thị chỉ đúng với những gì đã được giả định khi trace: kiểu dữ liệu của tensor, thiết bị, kích thước (hoặc chiều nào là động), giá trị của các cờ Python mà nó đã rẽ nhánh theo. Dynamo ghi lại những điều này thành guard và kiểm tra chúng ở mỗi lần gọi. Nếu một guard thất bại, chẳng hạn khi gặp độ dài chuỗi mới, nó sẽ trace và biên dịch lại. Biên dịch lại quá thường xuyên là một bug hiệu năng phổ biến; đánh dấu các chiều là động sẽ tránh được nó.
- **Graph break (đứt đồ thị).** Đoạn code mà Dynamo không trace được, chẳng hạn rẽ nhánh theo *giá trị* của một tensor (`if loss.item() > 0:`), một lệnh print, hay một lời gọi vào thư viện không được hỗ trợ, sẽ kết thúc đồ thị hiện tại. Đoạn code đó chạy bằng Python thông thường và một đồ thị mới bắt đầu sau nó. Chương trình vẫn đúng, nhưng gộp kernel không vượt qua được chỗ đứt, nên mô hình có nhiều graph break sẽ tăng tốc rất ít. `torch._dynamo.explain` và log biên dịch liệt kê các chỗ đứt này.

### Lượt backward với AOTAutograd {#the-backward-pass-with-aotautograd}
Khi huấn luyện, lượt backward cũng phải được biên dịch. **AOTAutograd** trace trước phần backward của autograd ứng với đồ thị forward đã thu, tạo ra một đồ thị chung cho cả forward và backward. Sau đó một bộ phân hoạch (*partitioner*) tách nó thành một đồ thị forward và một đồ thị backward.

Việc tách này phải giải quyết một câu hỏi. Lượt backward cần một số giá trị trung gian của lượt forward. Chẳng hạn với $$y = e^x$$, đạo hàm lại chính là $$e^x$$. Với mỗi giá trị như vậy có hai lựa chọn:

- lượt forward lưu tensor đó lại, tốn bộ nhớ;
- lượt backward tính lại nó, tốn FLOP.

Bộ phân hoạch coi lựa chọn này là một bài toán lát cắt cực tiểu (min-cut): nó tìm chỗ cắt đôi đồ thị chung sao cho các tensor đi qua lát cắt, tức những tensor phải lưu, có kích thước nhỏ nhất. Các kết quả pointwise rẻ thường được tính lại ngay trong các kernel backward đã gộp thay vì được lưu. Đây chính là [[Activation Checkpointing]] (tiết kiệm bộ nhớ bằng cách tính lại activation) được làm tự động, ở mức chi tiết từng toán tử.

### Sinh code bằng TorchInductor {#code-generation-with-torchinductor}
**TorchInductor** chuyển (lower) các đồ thị xuống thành kernel. Nó nhóm các phép pointwise và các phép rút gọn thành kernel gộp, rồi xuất chúng ra dưới dạng code Triton trên GPU (và C++ với OpenMP trên CPU). Phép nhân ma trận và tích chập thường được giao cho cuBLAS hoặc cuDNN, còn các phép pointwise đứng trước và sau chúng có thể được gộp vào các kernel lân cận. Trong thực tế có hai chế độ đáng chú ý:

- `mode="max-autotune"` còn đo hiệu năng các khuôn mẫu (template) nhân ma trận của Triton so với kernel của thư viện, rồi chọn cái nhanh nhất cho từng kích thước; chế độ này biên dịch lâu hơn, và trên GPU nó cũng bật CUDA graph, trừ khi bạn dùng `"max-autotune-no-cudagraphs"`;
- `mode="reduce-overhead"` bọc code đã biên dịch trong **CUDA graph** (xem bên dưới) để cắt giảm chi phí khởi chạy.

Kết quả điển hình là tăng tốc vừa phải với việc huấn luyện các mô hình lớn mà phép nhân ma trận chiếm ưu thế (vì các phép nhân ma trận vốn đã nhanh), và tăng tốc lớn hơn nhiều với các mô hình có nhiều phép toán nhỏ hoặc theo phần tử. JAX mặc định đi theo đúng hướng này: `jax.jit` trace cả một hàm thành biểu diễn trung gian của XLA, rồi trình biên dịch XLA gộp và lập lịch cho nó, trên cả TPU lẫn GPU.

## CUDA graph {#cuda-graphs}
Gộp kernel làm giảm số kernel. Nó không xóa được những kernel còn lại, và một bước decode của LLM vẫn chạy hàng trăm kernel: với mỗi lớp trong 32 lớp, có các phép nhân ma trận, attention, chuẩn hóa và phép cộng.

Một **CUDA graph** ghi lại một chuỗi các lần khởi chạy kernel một lần duy nhất, kèm theo đối số của chúng, rồi cho phép bạn phát lại (replay) cả chuỗi chỉ với một lần khởi chạy. Chi phí CPU của lần phát lại xấp xỉ một lần khởi chạy, và GPU chạy các kernel nối tiếp nhau không nghỉ. Trong PyTorch, bạn thu graph bằng `torch.cuda.graph(g)` bao quanh một lần gọi chạy thử, rồi sau đó gọi `g.replay()`.

<figure class="nb-fig">
<svg viewBox="0 0 600 230" width="600" role="img" aria-label="Dòng thời gian: ở chế độ eager, GPU phải chờ từng lần khởi chạy kernel; một CUDA graph khởi chạy mọi kernel cùng lúc">
<text class="tb" x="10" y="18">PyTorch eager</text>
<text class="t" x="122" y="45" text-anchor="end">CPU (Python)</text>
<text class="t" x="122" y="75" text-anchor="end">GPU</text>
<rect class="f2" fill-opacity="0.3" x="130.0" y="29" width="60.0" height="22"/>
<rect class="ax thin" x="130.0" y="29" width="60.0" height="22"/>
<text class="ts tc" x="160.0" y="44">launch 1</text>
<rect class="f1" fill-opacity="0.6" x="190.0" y="59" width="24.0" height="22"/>
<rect class="ax thin" x="190.0" y="59" width="24.0" height="22"/>
<text class="ts tc" x="202.0" y="74">k1</text>
<rect class="f2" fill-opacity="0.3" x="190.0" y="29" width="60.0" height="22"/>
<rect class="ax thin" x="190.0" y="29" width="60.0" height="22"/>
<text class="ts tc" x="220.0" y="44">launch 2</text>
<rect class="f1" fill-opacity="0.6" x="250.0" y="59" width="24.0" height="22"/>
<rect class="ax thin" x="250.0" y="59" width="24.0" height="22"/>
<text class="ts tc" x="262.0" y="74">k2</text>
<rect class="f2" fill-opacity="0.3" x="250.0" y="29" width="60.0" height="22"/>
<rect class="ax thin" x="250.0" y="29" width="60.0" height="22"/>
<text class="ts tc" x="280.0" y="44">launch 3</text>
<rect class="f1" fill-opacity="0.6" x="310.0" y="59" width="24.0" height="22"/>
<rect class="ax thin" x="310.0" y="59" width="24.0" height="22"/>
<text class="ts tc" x="322.0" y="74">k3</text>
<rect class="f2" fill-opacity="0.3" x="310.0" y="29" width="60.0" height="22"/>
<rect class="ax thin" x="310.0" y="29" width="60.0" height="22"/>
<text class="ts tc" x="340.0" y="44">launch 4</text>
<rect class="f1" fill-opacity="0.6" x="370.0" y="59" width="24.0" height="22"/>
<rect class="ax thin" x="370.0" y="59" width="24.0" height="22"/>
<text class="ts tc" x="382.0" y="74">k4</text>
<rect class="f2" fill-opacity="0.3" x="370.0" y="29" width="60.0" height="22"/>
<rect class="ax thin" x="370.0" y="29" width="60.0" height="22"/>
<text class="ts tc" x="400.0" y="44">launch 5</text>
<rect class="f1" fill-opacity="0.6" x="430.0" y="59" width="24.0" height="22"/>
<rect class="ax thin" x="430.0" y="59" width="24.0" height="22"/>
<text class="ts tc" x="442.0" y="74">k5</text>
<rect class="f2" fill-opacity="0.3" x="430.0" y="29" width="60.0" height="22"/>
<rect class="ax thin" x="430.0" y="29" width="60.0" height="22"/>
<text class="ts tc" x="460.0" y="44">launch 6</text>
<rect class="f1" fill-opacity="0.6" x="490.0" y="59" width="24.0" height="22"/>
<rect class="ax thin" x="490.0" y="59" width="24.0" height="22"/>
<text class="ts tc" x="502.0" y="74">k6</text>
<text class="ts" x="520.0" y="74">xong ở 64 µs</text>
<text class="tb" x="10" y="118">CUDA graph</text>
<text class="t" x="122" y="145" text-anchor="end">CPU (Python)</text>
<text class="t" x="122" y="175" text-anchor="end">GPU</text>
<rect class="f2" fill-opacity="0.3" x="130.0" y="129" width="60.0" height="22"/>
<rect class="ax thin" x="130.0" y="129" width="60.0" height="22"/>
<text class="ts tc" x="160.0" y="144">replay</text>
<rect class="f1" fill-opacity="0.6" x="190.0" y="159" width="24.0" height="22"/>
<rect class="ax thin" x="190.0" y="159" width="24.0" height="22"/>
<text class="ts tc" x="202.0" y="174">k1</text>
<rect class="f1" fill-opacity="0.6" x="214.0" y="159" width="24.0" height="22"/>
<rect class="ax thin" x="214.0" y="159" width="24.0" height="22"/>
<text class="ts tc" x="226.0" y="174">k2</text>
<rect class="f1" fill-opacity="0.6" x="238.0" y="159" width="24.0" height="22"/>
<rect class="ax thin" x="238.0" y="159" width="24.0" height="22"/>
<text class="ts tc" x="250.0" y="174">k3</text>
<rect class="f1" fill-opacity="0.6" x="262.0" y="159" width="24.0" height="22"/>
<rect class="ax thin" x="262.0" y="159" width="24.0" height="22"/>
<text class="ts tc" x="274.0" y="174">k4</text>
<rect class="f1" fill-opacity="0.6" x="286.0" y="159" width="24.0" height="22"/>
<rect class="ax thin" x="286.0" y="159" width="24.0" height="22"/>
<text class="ts tc" x="298.0" y="174">k5</text>
<rect class="f1" fill-opacity="0.6" x="310.0" y="159" width="24.0" height="22"/>
<rect class="ax thin" x="310.0" y="159" width="24.0" height="22"/>
<text class="ts tc" x="322.0" y="174">k6</text>
<text class="ts" x="340.0" y="174">xong ở 34 µs</text>
<line class="ax" x1="130" y1="200" x2="550" y2="200"/>
<line class="ax" x1="130" y1="200" x2="130" y2="204"/><text class="ts tc" x="130" y="216">0</text>
<line class="ax" x1="190" y1="200" x2="190" y2="204"/><text class="ts tc" x="190" y="216">10</text>
<line class="ax" x1="250" y1="200" x2="250" y2="204"/><text class="ts tc" x="250" y="216">20</text>
<line class="ax" x1="310" y1="200" x2="310" y2="204"/><text class="ts tc" x="310" y="216">30</text>
<line class="ax" x1="370" y1="200" x2="370" y2="204"/><text class="ts tc" x="370" y="216">40</text>
<line class="ax" x1="430" y1="200" x2="430" y2="204"/><text class="ts tc" x="430" y="216">50</text>
<line class="ax" x1="490" y1="200" x2="490" y2="204"/><text class="ts tc" x="490" y="216">60</text>
<line class="ax" x1="550" y1="200" x2="550" y2="204"/><text class="ts tc" x="550" y="216">70</text>
<text class="ts" x="546" y="228" text-anchor="end">µs</text>
</svg>
<figcaption>Hình 3. Sáu kernel nhỏ, mỗi kernel 4 µs, với 10 µs thời gian CPU cho mỗi lần khởi chạy (số liệu minh họa). Ở chế độ eager, mỗi kernel chỉ bắt đầu khi CPU đã khởi chạy nó, nên GPU chỉ bận 24 µs trên tổng 64 µs. Một CUDA graph khởi chạy cả sáu kernel bằng một lần replay, và GPU chạy chúng nối tiếp nhau không nghỉ.</figcaption>
</figure>

Hình 4 cho thấy cùng hiện tượng đó trong một bản trace thật của PyTorch profiler, cùng với trường hợp ngược lại, khi các kernel đủ lớn để CPU luôn đi trước.

<figure class="nb-fig">
<img src="/assets/img/notebook/kernels-compilers-overhead-trace.png" alt="Hai dòng thời gian của PyTorch profiler. Trên: một hàng CPU gồm các lời gọi aten::cos, mỗi lời gọi được nối bằng mũi tên tới một kernel GPU rất nhỏ ở hàng bên dưới, giữa các kernel là những khoảng trống dài. Dưới: vẫn các lời gọi aten::cos đó trên CPU, nhưng hàng GPU được lấp kín bởi các kernel theo phần tử dài nối tiếp nhau, với các mũi tên chỉ xa về phía sau theo thời gian." width="680" loading="lazy">
<figcaption>Hình 4. Hai bản trace profiler của các lời gọi <code>torch.cos</code> lặp lại; trong mỗi bản, các hàng trên là việc của CPU (xanh dương: toán tử PyTorch, hồng: lần khởi chạy) và hàng dưới cùng là GPU. Trên, tensor nhỏ: mỗi kernel GPU (các vệt mảnh màu cam) kéo dài vài µs rồi chờ lần khởi chạy tiếp theo, nên GPU gần như luôn rảnh; đây là trường hợp overhead-bound của Hình 3. Dưới, tensor lớn: các kernel chạy lâu, CPU xếp hàng các lần khởi chạy đi trước GPU rất xa, và GPU không bao giờ phải chờ.
<span class="nb-credit">Nguồn: Horace He (2022), <a href="https://horace.io/brrr_intro.html">Making Deep Learning Go Brrrr From First Principles</a>.</span></figcaption>
</figure>

Cái giá phải trả là sự cứng nhắc. Một graph phát lại đúng y những gì đã được ghi:

- **Kích thước cố định**, vì đối số của kernel, kích thước grid và lựa chọn kernel đều bị đóng băng. Các server thu một graph cho mỗi kích thước batch trong một tập (ví dụ 1, 2, 4, 8, ...) và đệm mỗi batch lên kích thước đã thu gần nhất. vLLM làm như vậy cho bước decode.
- **Địa chỉ bộ nhớ cố định.** Đầu vào phải được chép vào cùng các bộ đệm tĩnh trước mỗi lần phát lại, và đầu ra sẽ bị lần phát lại tiếp theo ghi đè.
- **Không có việc của CPU ở bên trong**: không rẽ nhánh Python theo giá trị tensor, không đồng bộ giữa host và device, không cấp phát bộ nhớ nào mà graph chưa thấy lúc thu.

Điều đó gần như khớp hoàn hảo với vòng lặp decode trong [[Inference Serving]]: cùng những kernel nhỏ, cùng kích thước, lặp lại hàng nghìn lần mỗi giây.

### Bước decode có bị overhead-bound không? {#is-decoding-overhead-bound}
Xét việc decode với batch 1 cho mô hình 7B ở bf16 trên A100 80GB. Mỗi bước phải đọc toàn bộ 14 GB trọng số, nên thời gian GPU tối thiểu là $$14 \text{ GB} / 2.0 \text{ TB/s} = 7$$ ms ([[KV Cache]]). Giả sử mỗi lớp có khoảng 15 kernel, tức 480 kernel cho 32 lớp. Khi đó trung bình mỗi kernel chạy khoảng $$7 \text{ ms} / 480 \approx 15\ \mu\text{s}$$ trên GPU, nên với 10 µs mỗi lần khởi chạy, CPU vẫn theo kịp, nhưng chỉ vừa sát.

Giờ xét một mô hình 1B với 16 lớp. Trọng số là 2 GB, mỗi bước tốn ít nhất 1 ms, và 240 kernel trung bình mỗi cái chạy khoảng 4 µs. CPU không thể khởi chạy 240 kernel trong 1 ms với 10 µs mỗi kernel; nó cần 2.4 ms, nên bước decode tốn ít nhất chừng đó và GPU để không hơn một nửa thời gian. CUDA graph đưa bước này về lại khoảng 1 ms do băng thông quyết định. Mô hình càng nhỏ thì *càng* overhead-bound, chứ không phải ngược lại, và đó là lý do các hệ thống phục vụ mô hình ưu tiên biên dịch và thu graph cho chúng trước tiên.

## Bắt đầu từ đâu trong thực tế {#where-to-start-in-practice}
1. **Profile trước khi tối ưu.** `torch.profiler` (hoặc Nsight Systems) cho thấy dòng thời gian của các lần khởi chạy trên CPU và các kernel trên GPU. Khoảng trống giữa các kernel ở hàng GPU nghĩa là có chi phí phụ; nhiều kernel theo phần tử ngắn nghĩa là thiếu gộp kernel; một phép nhân ma trận đạt thấp hơn hẳn số TFLOP/s mong đợi nghĩa là kích thước không tốt (các chiều không phải bội của khoảng 64) hoặc dùng sai độ chính xác.
2. **Thử `torch.compile`** trên mô hình hoặc trên hàm chạy nhiều nhất, kiểm tra graph break và việc biên dịch lại, rồi thử `mode="reduce-overhead"` cho suy luận và batch nhỏ.
3. **Dùng kernel của thư viện cho những phần khó**: attention đã gộp ([[FlashAttention]], qua `scaled_dot_product_attention`), optimizer đã gộp, cross-entropy đã gộp.
4. **Chỉ viết kernel Triton** khi profiling cho thấy có một chỗ gộp kernel mà trình biên dịch bỏ sót và chỗ đó thực sự đáng kể.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Ba phép theo phần tử (nhân hệ số, cộng bias, GELU) chạy nối tiếp trên một tensor bf16 gồm $$10^9$$ phần tử trên A100 (2.0 TB/s). Chúng mất bao lâu khi là ba kernel eager, và khi gộp thành một kernel?</summary>

Mỗi kernel eager đọc và ghi toàn bộ tensor, tức $$4 \times 10^9$$ byte, nên ba kernel di chuyển 12 GB: khoảng 6 ms. Kernel đã gộp đọc $$x$$ một lần và ghi kết quả một lần, 4 GB: khoảng 2 ms. Cùng số FLOP mà thời gian chỉ còn một phần ba, vì thời gian của các phép này chính là số byte của chúng.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một trace của profiler cho thấy các kernel ngắn trên hàng GPU, xen giữa là những khoảng trống dài, và GPU chỉ bận khoảng 20% thời gian. Một GPU nhanh hơn có giúp được không?</summary>

Không. GPU đang chờ CPU khởi chạy kernel tiếp theo: bước này bị overhead-bound, và GPU nhanh hơn chỉ làm các khoảng trống dài ra một cách tương đối. Cách sửa là giảm số lần khởi chạy hoặc để mỗi lần làm nhiều việc hơn: gộp kernel, CUDA graph (`mode="reduce-overhead"`) hoặc batch lớn hơn ([Khi nào chi phí phụ trở nên đáng kể?](#when-does-overhead-matter)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bài đã tính rằng decode batch size 1 mô hình 7B trên A100 chỉ vừa đủ theo kịp chi phí khởi chạy 10 µs với 480 kernel. Cũng mô hình đó trên H100 (3.35 TB/s) có bị overhead-bound không?</summary>

Có. Đọc 14 GB trọng số mất $$14 / 3.35 \approx 4.2$$ ms, nên 480 kernel trung bình mỗi cái chạy khoảng 8.7 µs, ít hơn 10 µs khởi chạy. CPU cần $$480 \times 10\ \mu\text{s} = 4.8$$ ms để khởi chạy hết, nên bộ nhớ nhanh hơn bị phí, trừ khi bước decode được thu vào một CUDA graph.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Sau khi bọc mô hình bằng `torch.compile`, phần lớn các batch chạy nhanh, nhưng batch nào có độ dài chuỗi mới cũng bị khựng lại vài giây. Chuyện gì đang xảy ra?</summary>

Các guard của Dynamo ghi lại kích thước lúc trace đồ thị; độ dài chuỗi mới làm một guard thất bại, nên hàm bị trace và biên dịch lại. Hãy đánh dấu chiều đó là dynamic, hoặc đệm các chuỗi về vài độ dài cố định, để một đồ thị đã biên dịch phục vụ được tất cả ([Thu đồ thị](#graph-capture-with-torchdynamo)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao một server dùng CUDA graph để decode lại thu mỗi batch size một graph (1, 2, 4, 8, ...) và đệm từng batch lên cho vừa?</summary>

CUDA graph phát lại đúng những gì đã ghi, kể cả tham số kernel, kích thước grid và việc chọn kernel nào, nên kích thước bị cố định. Một batch 5 không có graph riêng; đệm nó lên 8 cho phép server phát lại graph cỡ 8, tốn thêm một ít việc thừa nhưng rẻ hơn nhiều so với khởi chạy hàng trăm kernel từ Python.

</details>

## Tìm hiểu thêm {#learn-more}
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): các chế độ compute-bound, memory-bound và overhead-bound, gộp toán tử, và vì sao chi phí phụ của Python lại quan trọng, kèm số đo trên PyTorch.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): các bài giảng về GPU và kernel, cùng bài tập lớn trong đó bạn viết một kernel Triton cho FlashAttention.
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/): mô hình lập trình (grid, block, shared memory) và mục về CUDA graph.
- [CS149 Parallel Computing](https://gfxcourses.stanford.edu/cs149/): các bài giảng về kiến trúc GPU và CUDA, để hiểu mô hình ở mức thread mà Triton đã trừu tượng hóa đi.
- Tillet, Kung and Cox, "Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations" (MAPL 2019): bài báo gốc về Triton và mô hình lập trình ở mức block của nó.
