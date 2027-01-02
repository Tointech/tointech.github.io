---
title: Kernels and Compilers
subtitle: "Kernel và trình biên dịch"
updated: 2027-01-02
order: 4
tags: [hardware, compilers]
aliases: [Triton, torch.compile, Kernel Fusion, CUDA Kernels]
---
> **Vì sao quan trọng?** Một dòng PyTorch như `y = torch.softmax(x, -1)` sẽ trở thành một hay nhiều *kernel*, tức các chương trình chạy trên GPU. Cách chia công việc thành các kernel có thể quyết định một mô hình chạy ở 5% hay 60% tốc độ đỉnh của GPU. Nếu có rất nhiều kernel nhỏ, GPU phải chờ CPU, vì CPU phải khởi động từng kernel một. Nếu có nhiều kernel riêng rẽ mà mỗi kernel chỉ tính rất ít trên mỗi con số, GPU phải chờ bộ nhớ của nó. Bài này giải thích các cách chữa. Gộp kernel (kernel fusion) ghép vài kernel thành một. Triton là ngôn ngữ để viết kernel bằng Python, không cần CUDA, ngôn ngữ C++ của chính NVIDIA cho GPU. `torch.compile` là trình biên dịch của PyTorch, tự động viết và ghép các kernel.

**Cần biết trước:** [[How a GPU Works]] · [[Memory Hierarchy and Bandwidth]] · [[Arithmetic Intensity and the Roofline Model]]<br>**Đọc tiếp:** [[Activation Checkpointing]] · [[FlashAttention]] · [[Inference Serving]]
{: .nb-path}

## Từ một dòng Python đến các kernel trên GPU {#from-a-line-of-python-to-kernels-on-the-gpu}
Hãy chạy `y = torch.nn.functional.gelu(x @ W + b)` trong PyTorch thông thường. Dòng này nhân tensor `x` với ma trận trọng số `W`, cộng bias `b` rồi áp hàm kích hoạt GELU, đúng như một lớp của MLP. PyTorch thông thường được gọi là *eager* (háo hức), vì nó chạy mọi phép toán ngay lập tức mà không nhìn xem phía sau còn gì. Mỗi lần dòng này chạy, ba việc lần lượt xảy ra:

1. Trình thông dịch Python gọi `matmul`. Bộ điều phối (dispatcher), phần của PyTorch chuyên chọn kernel phù hợp, kiểm tra định dạng số, kích thước và nơi chứa các tensor, rồi dành sẵn bộ nhớ cho đầu ra. Sau đó nó yêu cầu driver CUDA, phần mềm chuyển lệnh tới GPU, **khởi chạy (launch)** một kernel nhân ma trận của cuBLAS, thư viện kernel ma trận làm sẵn của NVIDIA. Lệnh khởi chạy chỉ được xếp vào hàng đợi và Python đi tiếp ngay; GPU sẽ chạy kernel đó sau.
2. Với `+ b` cũng vậy: thêm một lần điều phối, thêm một lần khởi chạy, một kernel theo phần tử (xử lý riêng từng con số) đọc kết quả nhân ma trận từ HBM, bộ nhớ chính của GPU, và ghi một tensor mới vào đó.
3. Với `gelu` cũng vậy: một kernel thứ ba đọc tensor đó và ghi ra `y`.

Như trong [[How a GPU Works#Kernels, warps and blocks|How a GPU Works]], một **kernel** là một hàm mà nhiều thread cùng chạy trên GPU, mỗi thread trên dữ liệu riêng. PyTorch eager biến (đại khái) mỗi phép toán thành một kernel. Cách này đơn giản và linh hoạt, vì giữa các phép toán, chương trình có thể dùng bất kỳ code Python nào, như vòng lặp và câu lệnh `if`. Nhưng phải trả hai cái giá. Mỗi lần khởi chạy tốn của CPU một khoảng thời gian cố định, dù kernel nhỏ đến đâu. Và giữa hai kernel, dữ liệu phải đi vòng qua HBM: kernel đầu ghi kết quả ra bộ nhớ, kernel sau lại đọc nó lên.

### Ba kiểu chậm {#three-ways-to-be-slow}
Bài "Making Deep Learning Go Brrrr" của Horace He nêu ra ba thứ có thể quyết định thời gian của một bước (một lượt huấn luyện, hoặc một token được sinh ra). [[Arithmetic Intensity and the Roofline Model|Mô hình Roofline]] cho công thức của hai thứ đầu. Một kernel làm $$F$$ FLOP và di chuyển $$B$$ byte, trên một GPU mỗi giây làm được tối đa $$\pi$$ FLOP và chuyển được tối đa $$\beta$$ byte, mất khoảng

$$
T_{\text{kernel}} \approx \max\!\left(\frac{F}{\pi}, \frac{B}{\beta}\right) ,
$$

vì GPU vừa tính vừa di chuyển dữ liệu cùng lúc, nên chỉ việc nào chậm hơn mới tính. Ngoài ra, GPU chỉ bắt đầu được một kernel sau khi CPU đã khởi chạy nó. Vì vậy một bước có thể:

- **compute-bound** (bị giới hạn bởi tính toán): $$F/\pi$$ là số hạng lớn hơn. Đó là trường hợp của các phép nhân ma trận lớn. Kernel chạy sát tốc độ đỉnh hơn, hoặc định dạng số ít bit hơn, sẽ làm chúng nhanh lên.
- **memory-bound** (bị giới hạn bởi bộ nhớ): $$B/\beta$$ là số hạng lớn hơn. Đó là trường hợp của các phép toán theo phần tử, các phép chuẩn hóa và rút gọn (reduction, biến nhiều số thành một, như tổng hay giá trị lớn nhất). Ở đây **gộp kernel** có ích, vì nó di chuyển ít byte hơn.
- **overhead-bound** (bị giới hạn bởi chi phí phụ): CPU khởi chạy kernel chậm hơn GPU chạy xong chúng. Điều này xảy ra với tensor nhỏ, với rất nhiều phép toán tí hon, và khi LLM sinh văn bản cho một người dùng duy nhất. Cách chữa là bớt số lần khởi chạy, dùng **CUDA graph** (nhiều lần khởi chạy được ghi lại thành một, giải thích [bên dưới](#cuda-graphs)), hoặc tăng batch để mỗi kernel chạy lâu hơn.

Bài này chủ yếu nói về trường hợp thứ hai và thứ ba, vì đó là chỗ trình biên dịch giúp được.

### Khi nào chi phí phụ trở nên đáng kể? {#when-does-overhead-matter}
Giả sử PyTorch eager tốn khoảng 10 µs thời gian CPU cho mỗi phép toán (gồm cả Python, dispatcher và driver). Con số thật tùy máy và tùy phép toán; profiler của PyTorch, công cụ ghi lại thời điểm mỗi kernel được khởi chạy và được chạy, sẽ cho biết nó. Xét một phép GELU trên tensor $$2^{20}$$ (khoảng một triệu) phần tử ở bf16, mỗi phần tử 2 byte. Nó đọc $$2 \times 2^{20}$$ byte và ghi cũng chừng ấy. A100 80GB, GPU ví dụ của các ghi chú này, có băng thông HBM khoảng 2.0 TB/s, nên

$$
T_{\text{GELU}} \approx \frac{4 \times 2^{20} \text{ bytes}}{2.0 \times 10^{12} \text{ bytes/s}} \approx 2.1\ \mu\text{s} .
$$

GPU cần 2.1 µs cho kernel này, còn CPU cần 10 µs để khởi chạy kernel tiếp theo. Nếu các kernel như vậy nối tiếp nhau, cứ 10 µs thì GPU chỉ làm việc 2.1 µs và ngồi không khoảng 80% thời gian. Vậy khi phần lớn kernel chạy trên GPU mất ít thời gian hơn một lần khởi chạy trên CPU, bước đó là overhead-bound, và kernel nhanh hơn cũng không giúp được. Đó là lý do các mô hình nhỏ, batch nhỏ và việc sinh văn bản từng token thường bị Python giới hạn, chứ không phải GPU.

## Gộp kernel {#kernel-fusion}
A100 cần khoảng 156 FLOP cho mỗi byte được di chuyển thì các đơn vị tính toán mới luôn bận (điểm gãy của [roofline](#three-ways-to-be-slow)). Các phép toán theo phần tử và phép rút gọn chỉ làm vài FLOP mỗi byte, nên thời gian của chúng chính là thời gian di chuyển byte. Gộp một chuỗi các phép đó vào một kernel giúp giữ các giá trị trung gian trong register hoặc shared memory, những bộ nhớ nhỏ và nhanh trên chip, và chỉ ghi kết quả cuối cùng ra HBM.

<figure class="nb-fig">
<div class="nb-widget" data-widget="roofline" data-config='{"gpu":"a100","op":"layernorm","size":16777216}'></div>
<figcaption>Thử xem: LayerNorm làm khoảng 7 FLOP mỗi phần tử, đọc 2 byte và ghi 2 byte, tức 7 / 4 = 1.75 FLOP mỗi byte, ít hơn khoảng 90 lần so với mức 156 ở điểm gãy. Tensor lớn hơn không làm thay đổi tỉ số này, vì số FLOP và số byte cùng tăng. Chỉ có di chuyển ít byte hơn mới làm được, và đó chính là mục đích của gộp kernel.</figcaption>
</figure>

Hình 1 cho thấy cái giá đó trong một mô hình thật: một lớp của BERT, một Transformer dùng để đọc văn bản, được huấn luyện trong PyTorch. Các phép chuẩn hóa (softmax, LayerNorm) và các phép toán theo phần tử (cộng bias, dropout, hàm kích hoạt) chỉ làm khoảng 0.2% số FLOP nhưng chiếm gần 40% thời gian chạy, và gần như toàn bộ thời gian đó là để di chuyển byte.

<figure class="nb-fig">
<img src="/assets/img/notebook/kernels-compilers-bert-flops-runtime.png" alt="Bảng gồm các cột loại toán tử, phần trăm FLOP và phần trăm thời gian chạy. Phép co tensor (tensor contraction): 99.80 phần trăm FLOP, 61.0 phần trăm thời gian chạy. Chuẩn hóa thống kê: 0.17 và 25.5. Theo phần tử: 0.03 và 13.5." width="420" loading="lazy">
<figcaption>Hình 1. Tỉ lệ FLOP và tỉ lệ thời gian chạy theo loại toán tử khi huấn luyện một lớp encoder BERT-large trong PyTorch. Phép nhân ma trận ("tensor contraction" trong bảng) làm gần như toàn bộ phần tính toán nhưng chỉ chiếm 61% thời gian; các phép chuẩn hóa và phép toán theo phần tử, vốn memory-bound, chiếm 39% còn lại, và đó là phần thời gian mà gộp kernel có thể giành lại.
<span class="nb-credit">Nguồn: Ivanov et al. (2021), <a href="https://arxiv.org/abs/2007.00072">Data Movement Is All You Need: A Case Study on Optimizing Transformers</a>, Table 1.</span></figcaption>
</figure>

### Softmax, từng kernel một {#softmax-kernel-by-kernel}
Xét [[Softmax]] theo từng hàng của một tensor bf16 `x` có tổng cộng $$M$$ phần tử. Ta viết nó ra từng bước: trừ đi giá trị lớn nhất của hàng để hàm mũ không bị tràn ([[Numerical Stability]]), lấy mũ, rồi chia cho tổng của hàng. Ở chế độ eager, đó là năm kernel. Hãy đếm số byte mà mỗi kernel di chuyển giữa HBM và chip, với 2 byte mỗi phần tử. Giá trị lớn nhất và tổng chỉ là một số cho mỗi hàng, nên ta bỏ qua số byte của chúng:

| kernel | đọc | ghi | số byte |
|---|---|---|---|
| `m = x.max(-1)` | $$x$$ | (một số cho mỗi hàng) | $$2M$$ |
| `t = x - m` | $$x$$ | $$t$$ | $$4M$$ |
| `e = t.exp()` | $$t$$ | $$e$$ | $$4M$$ |
| `s = e.sum(-1)` | $$e$$ | (một số cho mỗi hàng) | $$2M$$ |
| `y = e / s` | $$e$$ | $$y$$ | $$4M$$ |

Tổng cộng là $$16M$$ byte. Trong một kernel đã gộp, một block thread nạp cả một hàng vào bộ nhớ nhanh trên chip (SRAM), tính giá trị lớn nhất, các hàm mũ, tổng và phép chia ngay tại đó, rồi ghi hàng ra một lần. Nó chỉ di chuyển

$$
\underbrace{2M}_{\text{read } x} + \underbrace{2M}_{\text{write } y} = 4M \text{ bytes},
$$

tức một phần tư lưu lượng, nên nhanh hơn khoảng 4 lần với cùng số FLOP. Nó cũng không cần chỗ trong HBM cho các tensor trung gian $$t$$ và $$e$$.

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
<figcaption>Hình 2. Lưu lượng HBM của softmax theo hàng trên M phần tử bf16. Mỗi kernel trong năm kernel eager đọc toàn bộ tensor, và ba kernel trong số đó còn ghi nó ra (tổng cộng 16M byte); một kernel gộp chỉ đọc x một lần và ghi y một lần (4M byte).</figcaption>
</figure>

Khi một hàng quá dài để vừa SRAM, muốn ghi ra softmax thì phải đi qua hàng đó hai lượt: một lượt để tìm tổng, và một lượt để chia cho tổng. Nhưng attention không cần bản thân softmax, mà chỉ cần một tổng có trọng số tính từ nó. Để tính tổng này, một lượt là đủ nhờ mẹo online softmax: giữ giá trị lớn nhất gặp được cho đến lúc này và tổng tính theo nó, và mỗi khi gặp giá trị lớn hơn thì nhân tổng với một hệ số hiệu chỉnh ([[Numerical Stability]] có một ví dụ tính đầy đủ). Chính mẹo này giúp [[FlashAttention]] gộp cả một lớp attention vào một kernel.

### Gộp vào phần epilogue của phép nhân ma trận {#fusing-into-a-matmuls-epilogue}
Thời gian của một phép nhân ma trận lớn do phần tính quyết định, nhưng *đầu ra* của nó vẫn phải ghi ra HBM, và một phép toán theo phần tử ngay sau đó lại đọc đầu ra này lên. Việc đó tốn bao nhiêu? Xét lớp đầu tiên trong MLP của một Transformer có khoảng 7 tỷ tham số. Nó nhân $$m = 8192$$ token, tức các vector dài $$d = 4096$$, với ma trận trọng số $$d \times 4d$$, rồi cộng bias và áp GELU.

1. Đầu ra của phép nhân ma trận có $$m \times 4d = 8192 \times 16{,}384 \approx 1.34 \times 10^8$$ số. Ở bf16 đó là khoảng 0.27 GB.
2. Ở chế độ eager, một tensor cỡ này bị di chuyển thêm bốn lần: phép cộng bias đọc nó rồi ghi ra, sau đó GELU đọc nó rồi ghi ra.

Trong công thức, số 2 ở đầu là 2 byte cho mỗi số. Mỗi số hạng trong ngoặc là một lần đọc và một lần ghi $$4md$$ số, số hạng đầu cho bias, số hạng sau cho GELU:

$$
\text{extra bytes} = 2 \times (2 \cdot 4md + 2 \cdot 4md) = 32\,md \approx 1.07 \text{ GB} .
$$

Ở 2 TB/s, lượng này mất khoảng 0.54 ms. Bản thân phép nhân ma trận làm $$2 \cdot m \cdot d \cdot 4d \approx 1.1 \times 10^{12}$$ FLOP. Việc đó mất khoảng 3.5 ms ở mức đỉnh 312 TFLOP/s của A100, và khoảng 5 ms ở 70% mức đỉnh, là mức các phép nhân ma trận thật đạt được. Như vậy hai phép toán theo phần tử, dù gần như không tính toán gì, làm lớp này chậm thêm 10–15% ($$0.54 / 5$$ và $$0.54 / 3.5$$).

Một **epilogue** (phần kết) được gộp sẽ tránh được điều này. Đó là một phần việc thêm ở cuối kernel nhân ma trận. Kernel tính đầu ra theo từng tile vuông nhỏ mà nó giữ trong register. Trước khi ghi một tile đã xong ra HBM, nó cộng bias và áp GELU lên tile đó. Bốn lượt đi qua HBM thừa ra biến mất.

### Gộp kernel làm được gì và không làm được gì {#what-fusion-can-and-cannot-do}
Gộp kernel có ích khi một phép toán tạo ra một tensor, phép tiếp theo dùng nó, và phép thứ hai là memory-bound. Có ba trường hợp thường gặp: một chuỗi các phép toán theo phần tử (còn gọi là pointwise); một phép theo phần tử rồi đến một phép rút gọn, như trong softmax hay LayerNorm; và các phép theo phần tử ngay trước phép nhân ma trận (prologue, phần mở đầu) hoặc ngay sau nó (epilogue).

Gộp kernel không giúp được một phép toán đơn lẻ, chẳng hạn một phép cộng hai tensor lớn, vì không có kết quả trung gian nào để tiết kiệm. Nó cũng phải dừng ở chỗ một phép rút gọn trên toàn bộ dữ liệu phải xong thì bước sau mới bắt đầu được: softmax của một hàng rất dài cần có tổng đầy đủ trước phép chia đầu tiên. Đôi khi một mẹo toán học như online softmax gỡ được vướng mắc này, nhưng việc tìm ra những mẹo như vậy phần lớn vẫn là việc của con người.

Khi huấn luyện còn một khó khăn nữa. Lượt backward cần một số giá trị trung gian của lượt forward, mà một kernel forward đã gộp không bao giờ ghi $$t$$ hay $$e$$ ra bộ nhớ. Hoặc nó vẫn phải ghi các giá trị cần thiết ra, hoặc lượt backward phải tính lại chúng. Trình biên dịch quyết định điều này cho từng tensor; tính lại các giá trị để tiết kiệm bộ nhớ chính là ý tưởng của [[Activation Checkpointing]].

## Viết kernel bằng Triton {#writing-kernels-in-triton}
Với CUDA C++, bạn phải nói rõ từng thread làm gì. Bạn chọn thread nào nạp phần tử nào, tự chép từng mảnh dữ liệu vào shared memory, bắt các thread chờ nhau ở chỗ cần thiết, và sắp xếp các lần đọc sao cho những thread cạnh nhau đọc những số cạnh nhau ([[Memory Hierarchy and Bandwidth#Access patterns and coalescing|coalescing]]). **Triton**, một ngôn ngữ kèm trình biên dịch của OpenAI, dùng ngay trong Python, làm việc ở mức cao hơn: bạn nói cả một **block** thread làm gì. Bạn viết một *chương trình* (program) làm việc trên cả tile (ở đây là vector hoặc ma trận nhỏ) cùng lúc, rồi khởi chạy nhiều bản sao của nó, mỗi bản cho một mảnh dữ liệu. Trình biên dịch quyết định các thread, register và shared memory thực hiện mỗi phép toán trên tile như thế nào.

### Mô hình lập trình theo block {#the-block-program-model}
Một kernel Triton là một hàm Python được gắn decorator `@triton.jit`. Bên trong hàm:

- `tl.program_id(axis)` cho số thứ tự của bản sao chương trình này (0, 1, 2, ...), để mỗi bản sao làm việc trên phần dữ liệu riêng;
- `tl.arange(0, BLOCK)` tạo vector 0, 1, 2, ..., `BLOCK` − 1. Đó là vị trí của `BLOCK` phần tử mà một chương trình xử lý;
- `tl.load(ptr + offsets, mask=...)` và `tl.store(...)` di chuyển cả tile giữa HBM và chip. Ở đây `ptr` là địa chỉ bắt đầu của tensor. Mask đánh dấu những vị trí thật sự tồn tại, phòng khi dữ liệu kết thúc ở giữa một tile;
- các phép số học, `tl.max`, `tl.sum`, `tl.exp` và `tl.dot` (phép nhân ma trận) tác động lên cả tile.

Đây là phép softmax đã gộp ở Hình 2, mỗi hàng một chương trình. Một hàng có `n_cols` phần tử, và `row_stride` là khoảng cách trong bộ nhớ từ hàng này đến hàng sau. `BLOCK` là `n_cols` làm tròn lên thành một lũy thừa của hai, vì Triton yêu cầu như vậy với kích thước tile:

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

Trong đó không có chỗ nào nhắc đến từng thread. Trình biên dịch chia vector `BLOCK` phần tử cho các thread của chương trình, cho các thread cạnh nhau đọc những phần tử cạnh nhau, và bắt các thread ghép kết quả của mình lại cho `tl.max` và `tl.sum`. Những vị trí vượt quá cuối hàng được điền `-inf`. Hàm mũ biến chúng thành 0, nên chúng không làm thay đổi tổng.

### Nhân ma trận chia tile chỉ trong vài dòng {#a-tiled-matmul-in-a-few-lines}
[[How a GPU Works#How a matmul reuses data|Phép nhân ma trận chia tile]] cần hàng trăm dòng trong CUDA mà chỉ vài dòng trong Triton. Với $$C = AB$$, trong đó $$A$$ là $$M \times K$$ và $$B$$ là $$K \times N$$, mỗi chương trình tính một tile $$B_M \times B_N$$ của $$C$$. Nó đi dọc theo $$K$$ theo từng bước $$B_K$$, nạp các mảnh tương ứng của $$A$$ và $$B$$, rồi cộng tích của chúng vào tile. Trong code, `s_am` là khoảng cách trong bộ nhớ giữa hai hàng kề nhau của $$A$$, `s_ak` là khoảng cách giữa hai cột kề nhau, và bốn biến còn lại cũng tương tự. Để cho ngắn, code không có mask, nên $$M$$, $$N$$ và $$K$$ phải là bội của các kích thước tile:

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

Mỗi số được nạp vào được dùng bao nhiêu lần? Mỗi vòng lặp nạp $$B_M B_K + B_K B_N$$ số và làm $$2 B_M B_N B_K$$ FLOP. Với $$B_M = B_N = 128$$:

$$
\frac{2 \cdot 128 \cdot 128 \cdot B_K}{128 B_K + 128 B_K} = 128 \text{ FLOPs per number} = 64 \text{ FLOPs per byte in bf16},
$$

đúng bằng cường độ của kernel CUDA chia tile bằng tay trong [[How a GPU Works]], vì đây là cùng một thuật toán. Nhưng Triton lo thay bạn những phần khó. Nó biến `tl.dot` thành các lệnh cho Tensor Core, đơn vị nhân ma trận của GPU, và nạp sẵn lát $$B_K$$ cột tiếp theo trong khi `tl.dot` hiện tại còn đang chạy. Dòng có chú thích "epilogue" là chỗ đặt bias hay GELU được gộp vào.

### Tự động dò cấu hình (autotuning) {#autotuning}
Kích thước tile $$B_M, B_N, B_K$$ nào nhanh nhất còn tùy vào GPU và kích thước của các ma trận. Tile lớn hơn thì mỗi số nạp vào được dùng nhiều lần hơn. Nhưng nó phải vừa register và shared memory, và khi đó có ít chương trình hơn, có thể không đủ để mọi SM (những bộ xử lý nhỏ của GPU) luôn bận. Số thread mỗi chương trình và số lát được nạp trước cũng ảnh hưởng. Vì vậy người ta thử trực tiếp: `@triton.autotune` của Triton nhận một danh sách các thiết lập, đo từng thiết lập khi kernel được gọi lần đầu với một kích thước cho trước, rồi nhớ thiết lập nhanh nhất. Các bài hướng dẫn của Triton còn đổi thứ tự các chương trình, để những chương trình chạy cùng lúc cần cùng những hàng của $$A$$ và cột của $$B$$ và tìm thấy chúng trong cache L2 mà mọi SM dùng chung. Với các phép nhân ma trận lớn, cách này bớt thêm được các lần đọc từ HBM.

Với phép nhân ma trận thông thường, một kernel Triton được tinh chỉnh tốt thường nhanh gần bằng cuBLAS, nên ít có lý do để tự viết. Triton có ích cho những kernel mà không thư viện nào có sẵn: các phép chuẩn hóa đã gộp, các biến thể attention mới, phép nhân ma trận với trọng số được lưu ở 4 hoặc 8 bit và được đổi trở lại ngay trước khi nhân (trong prologue), hay một optimizer mới. Chúng chỉ cần vài chục dòng Python, trong khi CUDA cần hàng trăm dòng.

## torch.compile {#torchcompile}
Viết kernel bằng tay cho từng mô hình thì quá tốn công. Một **trình biên dịch** (compiler) nhìn vào toàn bộ phép tính, tìm các nhóm phép toán có thể gộp, và tự viết ra kernel. `torch.compile(model)` trong PyTorch 2 làm việc này qua ba giai đoạn: TorchDynamo ghi lại các phép toán, AOTAutograd chuẩn bị lượt backward, và TorchInductor viết các kernel.

### Thu đồ thị bằng TorchDynamo {#graph-capture-with-torchdynamo}
Để tối ưu xuyên qua nhiều toán tử, trình biên dịch trước hết cần nhìn thấy chúng cùng lúc, dưới dạng một *đồ thị* (graph): bản ghi cho biết những phép toán nào được chạy và đầu ra nào đi vào đầu vào nào. Với `gelu(x @ W + b)`, đồ thị là matmul → add → GELU, và nhìn vào đó trình biên dịch thấy rằng phép cộng và GELU có thể gộp lại. PyTorch eager không có đồ thị như vậy: nó chỉ chạy Python, hết dòng này đến dòng khác.

**TorchDynamo** dựng đồ thị ngay khi hàm của bạn được gọi:

1. Nó chen vào ngay trước khi Python chạy hàm, tại một chỗ mà trình thông dịch Python tiêu chuẩn dành sẵn cho việc này (định nghĩa trong tài liệu PEP 523), rồi đọc bytecode của hàm, tức các lệnh cấp thấp mà Python sẽ thực thi.
2. Nó đi qua các lệnh này mà không tính gì cả: thay cho tensor thật, nó dùng các ký hiệu giữ chỗ chỉ biết kích thước và định dạng số. Mọi phép toán trên tensor đều được ghi vào đồ thị (định dạng của PyTorch cho nó tên là FX).
3. Phần Python thông thường (vòng lặp qua các lớp, tra cứu thuộc tính, câu lệnh if trên các cờ cấu hình) được thực thi ngay lúc đó, và chỉ kết quả của nó được tính. Việc ghi lại các phép toán theo cách này gọi là trace. Chẳng hạn một vòng lặp qua 32 lớp để lại trong đồ thị các phép toán của 32 lớp, còn vòng lặp thì không còn.

Đồ thị đã ghi được dùng lại ở các lần gọi sau. Có hai cơ chế bảo đảm kết quả vẫn đúng:

- **Guard (điều kiện kiểm tra).** Đồ thị chỉ đúng với những gì đúng vào lúc trace: định dạng số của các tensor, thiết bị chứa chúng, kích thước của chúng, và giá trị của các cờ Python được dùng trong một lệnh `if`. Dynamo ghi lại các điều kiện này thành guard và kiểm tra chúng ở mỗi lần gọi. Nếu một guard không còn đúng, chẳng hạn vì một chuỗi có độ dài mới, Dynamo sẽ trace và biên dịch lại. Việc đó mất vài giây hoặc lâu hơn, nên chương trình nào hay gây ra nó sẽ chạy chậm. Cách chữa là đánh dấu chiều đó là động (dynamic), để trình biên dịch biết kích thước của nó có thể thay đổi.
- **Graph break (đứt đồ thị).** Có những đoạn code không trace được. Một ví dụ là lệnh `if` phụ thuộc vào *giá trị* của một tensor (`if loss.item() > 0:`), vì ký hiệu giữ chỗ không có giá trị; các ví dụ khác là một lệnh print hay một lời gọi vào thư viện mà Dynamo không biết. Đoạn code như vậy kết thúc đồ thị hiện tại, chạy bằng Python thông thường, và một đồ thị mới bắt đầu sau nó. Kết quả vẫn đúng, nhưng các phép toán ở trước và sau chỗ đứt không gộp được với nhau, nên mô hình có nhiều graph break chỉ nhanh lên rất ít. `torch._dynamo.explain` và log biên dịch liệt kê các chỗ đứt này.

### Lượt backward với AOTAutograd {#the-backward-pass-with-aotautograd}
Khi huấn luyện, lượt backward cũng phải được biên dịch. Ở chế độ eager, autograd dựng lượt backward trong lúc chương trình chạy. **AOTAutograd** ("ahead-of-time autograd", tức autograd làm trước) làm việc này trước khi chạy: nó lấy đồ thị forward đã ghi, thêm các phép toán của lượt backward và được một đồ thị chung. Sau đó một chương trình gọi là bộ phân hoạch (*partitioner*) tách nó thành một đồ thị forward và một đồ thị backward.

Việc tách này phải giải quyết một câu hỏi. Lượt backward cần một số giá trị trung gian của lượt forward. Chẳng hạn với $$y = e^x$$, đạo hàm lại chính là $$e^x$$. Với mỗi giá trị như vậy có hai lựa chọn:

- lượt forward lưu tensor đó lại, tốn bộ nhớ;
- lượt backward tính lại nó, tốn FLOP.

Bộ phân hoạch tìm chỗ cắt đôi đồ thị chung sao cho các tensor đi qua lát cắt có tổng kích thước nhỏ nhất. Đó là những tensor phải lưu. (Đây là một bài toán nổi tiếng trên đồ thị, gọi là lát cắt cực tiểu, min-cut.) Những kết quả chỉ tốn vài FLOP mỗi phần tử, như hàm mũ ở trên, thường được tính lại ngay trong các kernel backward đã gộp chứ không được lưu. Đây chính là [[Activation Checkpointing]] (tiết kiệm bộ nhớ bằng cách tính lại activation), được làm tự động cho từng phép toán.

### Sinh code bằng TorchInductor {#code-generation-with-torchinductor}
**TorchInductor** biến các đồ thị thành kernel. Nó nhóm các phép theo phần tử và các phép rút gọn thành kernel gộp, rồi viết chúng ra dưới dạng code Triton cho GPU (và code C++ cho CPU). Phép nhân ma trận và tích chập thường được giao cho các thư viện làm sẵn của NVIDIA là cuBLAS và cuDNN, còn các phép theo phần tử đứng trước và sau chúng được gộp với những phép lân cận khác. Có hai chế độ nên biết:

- `mode="max-autotune"` còn viết vài kernel Triton cho mỗi phép nhân ma trận, đo chúng so với kernel của thư viện rồi giữ cái nhanh nhất cho từng kích thước, nên biên dịch lâu hơn; trên GPU nó cũng bật CUDA graph, trừ khi bạn dùng `"max-autotune-no-cudagraphs"`;
- `mode="reduce-overhead"` bọc code đã biên dịch trong **CUDA graph** (xem bên dưới) để cắt giảm chi phí khởi chạy.

Mô hình nhanh lên bao nhiêu còn tùy trước đó thời gian của nó nằm ở đâu. Khi huấn luyện một mô hình lớn, phần lớn thời gian dành cho các phép nhân ma trận vốn đã nhanh, nên lợi ích nhỏ. Các mô hình có nhiều phép toán nhỏ hoặc theo phần tử được lợi nhiều hơn hẳn. JAX, thư viện học máy của Google, cũng làm như vậy: `jax.jit` trace cả một hàm, rồi trình biên dịch XLA gộp các phép toán và sắp thứ tự cho chúng, cho cả GPU lẫn TPU, loại chip riêng của Google.

## CUDA graph {#cuda-graphs}
Gộp kernel làm giảm số kernel, nhưng vẫn còn lại nhiều. Một LLM sinh ra một token (một bước decode) vẫn chạy hàng trăm kernel: với mỗi lớp trong, chẳng hạn, 32 lớp, có các phép nhân ma trận, attention, chuẩn hóa và phép cộng.

Một **CUDA graph** ghi lại một chuỗi các lần khởi chạy kernel một lần duy nhất, kèm theo đối số của chúng (địa chỉ bộ nhớ và kích thước giao cho mỗi kernel), rồi bắt đầu cả chuỗi chỉ với một lần khởi chạy, gọi là phát lại (replay). Chi phí CPU của lần phát lại xấp xỉ một lần khởi chạy, và GPU chạy các kernel nối tiếp nhau không nghỉ. Trong PyTorch, bạn chạy đoạn code một lần bên trong `with torch.cuda.graph(g):` để ghi lại nó, rồi sau đó gọi `g.replay()`.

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
<figcaption>Hình 3. Sáu kernel nhỏ, mỗi kernel 4 µs, với 10 µs thời gian CPU cho mỗi lần khởi chạy (số liệu minh họa). Ở chế độ eager, mỗi kernel chỉ bắt đầu khi CPU đã khởi chạy nó, nên GPU chỉ bận 6 × 4 = 24 µs trên tổng 64 µs. Một CUDA graph khởi chạy cả sáu kernel bằng một lần replay mất 10 µs, và GPU chạy chúng liền một mạch, nên xong sau 10 + 24 = 34 µs.</figcaption>
</figure>

Hình 4 cho thấy cùng hiện tượng đó trong một bản ghi thật (trace) của PyTorch profiler, cùng với trường hợp ngược lại, khi các kernel đủ lớn để CPU luôn đi trước.

<figure class="nb-fig">
<img src="/assets/img/notebook/kernels-compilers-overhead-trace.png" alt="Hai dòng thời gian của PyTorch profiler. Trên: một hàng CPU gồm các lời gọi aten::cos, mỗi lời gọi được nối bằng mũi tên tới một kernel GPU rất nhỏ ở hàng bên dưới, giữa các kernel là những khoảng trống dài. Dưới: vẫn các lời gọi aten::cos đó trên CPU, nhưng hàng GPU được lấp kín bởi các kernel theo phần tử dài nối tiếp nhau, với các mũi tên chỉ xa về phía sau theo thời gian." width="680" loading="lazy">
<figcaption>Hình 4. Hai bản trace profiler của các lời gọi <code>torch.cos</code> lặp lại; trong mỗi bản, các hàng trên là việc của CPU (xanh dương: toán tử PyTorch, hồng: lần khởi chạy) và hàng dưới cùng là GPU. Trên, tensor nhỏ: mỗi kernel GPU (các vệt mảnh màu cam) kéo dài vài µs rồi chờ lần khởi chạy tiếp theo, nên GPU gần như luôn rảnh; đây là trường hợp overhead-bound của Hình 3. Dưới, tensor lớn: các kernel chạy lâu, CPU xếp hàng các lần khởi chạy đi trước GPU rất xa, và GPU không bao giờ phải chờ.
<span class="nb-credit">Nguồn: Horace He (2022), <a href="https://horace.io/brrr_intro.html">Making Deep Learning Go Brrrr From First Principles</a>.</span></figcaption>
</figure>

Cái giá phải trả là không được thay đổi gì. Một graph phát lại đúng y những gì đã được ghi:

- **Kích thước cố định**, vì kích thước giao cho mỗi kernel, số thread và lựa chọn kernel cũng đã được ghi lại. Vì vậy một server LLM ghi sẵn một graph cho mỗi kích thước batch trong vài kích thước, ví dụ 1, 2, 4, 8, và thêm các phần tử giả (đệm, padding) để lấp mỗi batch cho đủ kích thước đã ghi kế tiếp. vLLM, một chương trình phục vụ LLM được dùng rộng rãi, làm như vậy cho bước decode.
- **Địa chỉ bộ nhớ cố định.** Các kernel lần nào cũng đọc và ghi cùng những địa chỉ. Vì vậy đầu vào mới phải được chép vào đúng chỗ đã ghi trước mỗi lần phát lại, và lần phát lại tiếp theo sẽ ghi đè lên đầu ra.
- **Không có việc của CPU ở bên trong**: không có lệnh `if` nào của Python phụ thuộc vào giá trị của tensor, không có chỗ nào CPU chờ GPU, và không cần thêm bộ nhớ mới nào chưa được dành sẵn lúc ghi.

Vòng lặp decode trong [[Inference Serving]] đáp ứng tốt các điều kiện này, vì với mỗi token nó chạy cùng những kernel nhỏ với cùng kích thước.

### Bước decode có bị overhead-bound không? {#is-decoding-overhead-bound}
Cho một mô hình 7 tỷ tham số (7B) ở bf16 sinh văn bản cho một người dùng duy nhất trên A100 80GB. Mỗi bước phải đọc toàn bộ 14 GB trọng số, nên thời gian GPU tối thiểu là $$14 \text{ GB} / 2.0 \text{ TB/s} = 7$$ ms ([[KV Cache]]). Giả sử mỗi lớp có khoảng 15 kernel, tức 480 kernel cho 32 lớp. Khi đó trung bình mỗi kernel chạy khoảng $$7 \text{ ms} / 480 \approx 15\ \mu\text{s}$$ trên GPU. Một lần khởi chạy mất 10 µs như đã giả định ở trên, nên CPU chỉ vừa đủ nhanh.

Giờ xét một mô hình 1 tỷ tham số với 16 lớp. Đọc 2 GB trọng số của nó mất ít nhất 1 ms, và $$16 \times 15 = 240$$ kernel của nó chạy khoảng 4 µs mỗi cái. Nhưng khởi chạy 240 kernel với 10 µs mỗi cái khiến CPU mất 2.4 ms. Vì vậy bước này mất ít nhất 2.4 ms, và GPU ngồi không hơn một nửa thời gian. Với CUDA graph, việc khởi chạy gần như không tốn gì, và bước này trở về khoảng 1 ms do băng thông quyết định. Vậy mô hình càng nhỏ thì càng bị chi phí phụ giới hạn, và càng được lợi nhiều từ CUDA graph.

## Bắt đầu từ đâu trong thực tế {#where-to-start-in-practice}
1. **Profile trước khi tối ưu.** Profile nghĩa là ghi lại việc gì mất bao lâu. `torch.profiler` (hoặc Nsight Systems của NVIDIA) cho thấy dòng thời gian của các lần khởi chạy trên CPU và các kernel trên GPU, như Hình 4. Khoảng trống giữa các kernel ở hàng GPU nghĩa là có chi phí phụ. Nhiều kernel theo phần tử ngắn nối tiếp nhau nghĩa là còn chỗ để gộp. Một phép nhân ma trận đạt thấp hơn hẳn 70% số TFLOP/s đỉnh của GPU thường có nghĩa là các chiều không phù hợp (không phải bội của khoảng 64), hoặc dùng fp32 ở chỗ đáng lẽ là bf16.
2. **Thử `torch.compile`** trên mô hình hoặc trên hàm chiếm nhiều thời gian nhất, kiểm tra graph break và việc biên dịch lại, rồi thử `mode="reduce-overhead"` cho suy luận và batch nhỏ.
3. **Dùng kernel của thư viện cho những phần khó**: attention đã gộp ([[FlashAttention]], qua `scaled_dot_product_attention`), optimizer đã gộp, cross-entropy đã gộp.
4. **Chỉ viết kernel Triton** khi kết quả profile cho thấy có một nhóm kernel mà trình biên dịch chưa gộp và nhóm đó chiếm một phần thời gian đáng kể.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Ba phép theo phần tử (nhân hệ số, cộng bias, GELU) chạy nối tiếp trên một tensor bf16 gồm $$10^9$$ phần tử trên A100 (2.0 TB/s). Chúng mất bao lâu khi là ba kernel eager, và khi gộp thành một kernel?</summary>

Mỗi kernel eager đọc toàn bộ tensor (2 GB) và ghi nó ra (2 GB), tức $$4 \times 10^9$$ byte, nên ba kernel di chuyển 12 GB: khoảng 6 ms. Kernel đã gộp đọc $$x$$ một lần và ghi kết quả một lần, 4 GB: khoảng 2 ms. Cùng số FLOP mà thời gian chỉ còn một phần ba, vì thời gian của các phép này chính là thời gian di chuyển byte.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một trace của profiler cho thấy các kernel ngắn trên hàng GPU, xen giữa là những khoảng trống dài, và GPU chỉ bận khoảng 20% thời gian. Một GPU nhanh hơn có giúp được không?</summary>

Không. GPU đang chờ CPU khởi chạy kernel tiếp theo: bước này là overhead-bound. Một GPU nhanh hơn sẽ xong mỗi kernel sớm hơn rồi lại chờ lần khởi chạy tiếp theo lâu hơn. Cách sửa là giảm số lần khởi chạy hoặc để mỗi lần làm nhiều việc hơn: gộp kernel, CUDA graph (`mode="reduce-overhead"`) hoặc batch lớn hơn ([Khi nào chi phí phụ trở nên đáng kể?](#when-does-overhead-matter)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong bài, một mô hình 7B ở bf16 sinh văn bản cho một người dùng trên A100 với 480 kernel mỗi token, và CPU, với 10 µs mỗi lần khởi chạy, chỉ vừa đủ nhanh. Cũng mô hình đó trên H100, thế hệ GPU tiếp theo với 3.35 TB/s, có bị overhead-bound không?</summary>

Có. Đọc 14 GB trọng số mất $$14 / 3.35 \approx 4.2$$ ms, nên 480 kernel trung bình mỗi cái chạy khoảng 8.7 µs, ít hơn 10 µs khởi chạy. CPU cần $$480 \times 10\ \mu\text{s} = 4.8$$ ms để khởi chạy hết, nên bộ nhớ nhanh hơn bị phí, trừ khi bước decode được thu vào một CUDA graph.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Sau khi bọc mô hình bằng `torch.compile`, phần lớn các batch chạy nhanh, nhưng batch nào có độ dài chuỗi mới cũng bị khựng lại vài giây. Chuyện gì đang xảy ra?</summary>

Các guard của Dynamo ghi lại kích thước lúc trace đồ thị; độ dài chuỗi mới làm một guard thất bại, nên hàm bị trace và biên dịch lại. Hãy đánh dấu chiều đó là dynamic, hoặc đệm các chuỗi về vài độ dài cố định, để một đồ thị đã biên dịch phục vụ được tất cả ([Thu đồ thị](#graph-capture-with-torchdynamo)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao một server dùng CUDA graph để decode lại thu mỗi batch size một graph (1, 2, 4, 8, ...) và đệm từng batch lên cho vừa?</summary>

CUDA graph phát lại đúng những gì đã ghi, kể cả kích thước giao cho mỗi kernel và việc chọn kernel nào, nên kích thước không thay đổi được. Một batch 5 không có graph riêng; đệm nó lên 8 cho phép server phát lại graph cỡ 8, tốn thêm một ít việc thừa nhưng rẻ hơn nhiều so với khởi chạy hàng trăm kernel từ Python.

</details>

## Tìm hiểu thêm {#learn-more}
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): các chế độ compute-bound, memory-bound và overhead-bound, gộp toán tử, và vì sao chi phí phụ của Python lại quan trọng, kèm số đo trên PyTorch.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): các bài giảng về GPU và kernel, cùng bài tập lớn trong đó bạn viết một kernel Triton cho FlashAttention.
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/): mô hình lập trình (grid, block, shared memory) và mục về CUDA graph.
- [CS149 Parallel Computing](https://gfxcourses.stanford.edu/cs149/): các bài giảng về kiến trúc GPU và CUDA, để hiểu mô hình ở mức thread mà Triton đã trừu tượng hóa đi.
- Tillet, Kung and Cox, "Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations" (MAPL 2019): bài báo gốc về Triton và mô hình lập trình ở mức block của nó.
