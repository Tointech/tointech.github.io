---
title: Tensor and Pipeline Parallelism
subtitle: "Song song tensor và pipeline"
updated: 2027-01-02
order: 7
tags: [scaling, distributed]
aliases: [Model Parallelism]
---
> **Vì sao quan trọng?** Có khi một mô hình không vừa một GPU, hoặc một GPU tính nó quá chậm. Khi đó ta phải chia chính mô hình cho nhiều GPU. Tensor parallelism giao cho mỗi GPU một phần của mọi phép nhân ma trận; pipeline parallelism giao cho mỗi GPU một số lớp. Kết hợp với [[Data Parallelism|song song dữ liệu]], chúng tạo thành "3D parallelism" (song song 3D), cách dùng để huấn luyện những Transformer lớn nhất. Tensor parallelism cũng là cách để phục vụ một mô hình 70 tỉ tham số (70B) trên nhiều GPU cùng lúc.

**Cần biết trước:** [[Matrix Multiplication]] · [[Transformer]] · [[How a GPU Works]] · [[FLOPs and Memory of a Transformer]] · [[Data Parallelism]] · [[Mixture of Experts]]<br>**Đọc tiếp:** [[FlashAttention]] · [[KV Cache]] · [[Collective Communication]]
{: .nb-path}

## Khi nhân bản mô hình là chưa đủ {#when-copies-of-the-model-are-not-enough}
[[Data Parallelism|Song song dữ liệu]] đưa cho mỗi GPU toàn bộ mô hình và chia batch ra. Biến thể ZeRO-3 còn rải cả trọng số, gradient và trạng thái optimizer ra các GPU. Nhưng mỗi GPU vẫn phải *tính* mọi lớp cho các mẫu của mình, giữ activation của riêng mình (các kết quả trung gian giữ lại cho backward pass), và phải gom đủ từng lớp trước khi dùng. Trong ba trường hợp sau, như vậy là chưa đủ:

- **Một mô hình 70B phục vụ ở bf16 có 140 GB trọng số**, mỗi tham số 2 byte. Nó không vừa một GPU 80 GB. ZeRO cũng không giúp được nhiều ở đây: suy luận không có trạng thái optimizer nào để rải, và mỗi token đều cần mọi trọng số, nên trọng số sẽ phải gửi đi gửi lại liên tục.
- **Activation tăng theo độ dài chuỗi và độ rộng mô hình**, và song song dữ liệu không bao giờ chia nhỏ chúng.
- **Thời gian cho một chuỗi.** Với song song dữ liệu, thêm GPU thì xử lý được nhiều chuỗi hơn cùng lúc, nhưng mỗi chuỗi vẫn đi qua mô hình với tốc độ của một GPU. Nếu nhiều GPU chia nhau công việc của mỗi lớp, một chuỗi sẽ đi qua nhanh hơn.

Trong những trường hợp này, ta chia nhỏ mô hình. Có hai cách cắt: cắt *bên trong* một lớp, bằng cách chia các ma trận của nó (**tensor parallelism**), và cắt *giữa* các lớp, bằng cách giao các lớp liên tiếp cho những GPU khác nhau (**pipeline parallelism**).

## Chia một phép nhân ma trận {#splitting-one-matrix-multiplication}
Mọi thứ trong tensor parallelism đều đến từ hai cách cắt một phép nhân ma trận cho hai GPU. Đây là một phép nhân đủ nhỏ để tính tay:

$$
[\,1 \;\; 2\,] \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} = [\,7 \;\; 10\,] .
$$

- **Cắt ma trận thành các cột.** GPU 1 lấy cột $$(1, 3)$$ và tính $$1 \cdot 1 + 2 \cdot 3 = 7$$. GPU 2 lấy $$(2, 4)$$ và tính $$1 \cdot 2 + 2 \cdot 4 = 10$$. Mỗi GPU có một nửa output đã hoàn chỉnh.
- **Cắt ma trận thành các hàng.** GPU 1 lấy hàng $$(1, 2)$$ cùng số 1 của input, và được $$1 \cdot (1, 2) = (1, 2)$$. GPU 2 lấy hàng $$(3, 4)$$ cùng số 2 của input, và được $$2 \cdot (3, 4) = (6, 8)$$. Chưa bên nào là đáp án, nhưng tổng của chúng thì đúng: $$(7, 10)$$.

Hai cách cắt này cũng đúng với các khối có kích thước bất kỳ ([[Matrices]]). Viết phép nhân là $$Y = XW$$. Input $$X$$ có kích thước $$n \times d_{\text{in}}$$: mỗi token trong $$n$$ token là một hàng, tức một vector $$d_{\text{in}}$$ số. Ma trận trọng số $$W$$ có kích thước $$d_{\text{in}} \times d_{\text{out}}$$ và biến mỗi vector đó thành $$d_{\text{out}}$$ số.

**Chia theo cột.** Cắt $$W$$ thành các khối cột, $$W = [\,W_1 \;\; W_2\,]$$, mỗi khối kích thước $$d_{\text{in}} \times d_{\text{out}}/2$$. Khi đó

$$
XW = X [\,W_1 \;\; W_2\,] = [\,XW_1 \;\; XW_2\,] .
$$

GPU 1 tính $$XW_1$$, GPU 2 tính $$XW_2$$. Mỗi GPU cần toàn bộ input $$X$$, làm một nửa số FLOPs và cho ra **một nửa số cột của output**. Không cần giao tiếp gì cả; output cứ để nguyên ở dạng bị chia.

**Chia theo hàng.** Cắt $$W$$ thành các khối hàng, $$W = \begin{bmatrix} W_1 \\ W_2 \end{bmatrix}$$, mỗi khối kích thước $$d_{\text{in}}/2 \times d_{\text{out}}$$, và cắt input cho khớp, $$X = [\,X_1 \;\; X_2\,]$$. Khi đó

$$
XW = [\,X_1 \;\; X_2\,] \begin{bmatrix} W_1 \\ W_2 \end{bmatrix} = X_1 W_1 + X_2 W_2 .
$$

GPU $$k$$ chỉ cần nửa số cột input của mình, và cho ra một **tổng riêng phần có kích thước đầy đủ** $$X_k W_k$$. Output thật là tổng của chúng, nên các GPU phải cộng kết quả lại với nhau. Phép cộng các mảng của mọi GPU và để lại tổng trên từng GPU gọi là **all-reduce** ([[Collective Communication]]).

Hai cách cắt này khớp nhau. Chia theo cột để lại output bị chia theo cột; đó đúng là dạng input mà chia theo hàng cần. Nối chúng lại, ta được hai phép nhân ma trận mà chỉ cần giao tiếp một lần ở cuối.

## Tensor parallelism trong một khối Transformer {#tensor-parallelism-in-a-transformer-block}
Một khối [[Transformer]] gồm phần attention và phần MLP. Megatron-LM, thư viện của NVIDIA để huấn luyện các Transformer lớn, chia cả hai cho $$t$$ GPU bằng cặp cắt này, trước theo cột, sau theo hàng. Các công thức dưới đây dùng $$t = 2$$.

### Chia MLP {#splitting-the-mlp}
MLP tính $$Z = \mathrm{GELU}(XA)\,B$$. Mỗi hàng của $$X$$ là vector của một token, dài $$d$$ số. Ma trận $$A$$ ($$d \times 4d$$) mở rộng nó thành $$4d$$ số, hàm kích hoạt GELU được áp lên từng số, rồi $$B$$ ($$4d \times d$$) đưa nó về lại $$d$$ số. Chia $$A$$ theo cột và $$B$$ theo hàng:

$$
\mathrm{GELU}\big(X [\,A_1 \;\; A_2\,]\big) = [\,\mathrm{GELU}(XA_1) \;\; \mathrm{GELU}(XA_2)\,] = [\,Y_1 \;\; Y_2\,] ,
$$

$$
Z = [\,Y_1 \;\; Y_2\,] \begin{bmatrix} B_1 \\ B_2 \end{bmatrix} = Y_1 B_1 + Y_2 B_2 .
$$

Dòng thứ nhất đúng vì GELU tác động lên từng phần tử: áp nó lên từng nhóm cột riêng cũng giống như áp lên cả ma trận. GPU $$k$$ tự tính $$Y_k = \mathrm{GELU}(XA_k)$$ và $$Y_k B_k$$ mà không cần ai khác, rồi một phép all-reduce cộng các kết quả riêng phần lại.

**Sao không làm theo thứ tự ngược lại?** Nếu chia $$A$$ theo hàng, mỗi GPU sẽ giữ một tổng riêng phần $$X_k A_k$$, và

$$
\mathrm{GELU}(X_1 A_1 + X_2 A_2) \neq \mathrm{GELU}(X_1 A_1) + \mathrm{GELU}(X_2 A_2) ,
$$

nên các GPU sẽ phải all-reduce *trước* hàm phi tuyến, rồi lại all-reduce sau $$B$$: hai all-reduce thay vì một. Với cột trước, hàng sau, mỗi GPU tự áp được GELU mà không cần GPU khác. Cách này cũng dùng được cho MLP kiểu SwiGLU. Loại này có hai ma trận mở rộng vector, và hai kết quả được nhân với nhau theo từng số. Cả hai ma trận đều được chia theo cột, nên mỗi GPU tự làm được phép nhân này cho các cột của mình.

<figure class="nb-fig">
<svg viewBox="0 0 640 230" width="640" role="img" aria-label="MLP dùng tensor parallelism kiểu Megatron trên hai GPU: ma trận thứ nhất chia theo cột, ma trận thứ hai chia theo hàng, một phép all-reduce">
<defs><marker id="mp-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="f1" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect class="fm" x="10" y="90" width="70" height="44" rx="4"/><rect class="ax thin" x="10" y="90" width="70" height="44" rx="4"/>
<text class="t tc" x="45.0" y="110.0">X</text><text class="ts tc" x="45.0" y="124.0">b·s × d</text>
<text class="tb" x="110" y="22">GPU 0</text>
<rect class="f1" fill-opacity="0.3" x="110" y="30" width="110" height="44" rx="4"/><rect class="ax thin" x="110" y="30" width="110" height="44" rx="4"/>
<text class="t tc" x="165.0" y="50.0">X A1</text><text class="ts tc" x="165.0" y="64.0">A1 = cột của A</text>
<rect class="fm" x="250" y="30" width="90" height="44" rx="4"/><rect class="ax thin" x="250" y="30" width="90" height="44" rx="4"/>
<text class="t tc" x="295.0" y="50.0">GELU</text><text class="ts tc" x="295.0" y="64.0">từng phần tử</text>
<rect class="f3" fill-opacity="0.35" x="370" y="30" width="110" height="44" rx="4"/><rect class="ax thin" x="370" y="30" width="110" height="44" rx="4"/>
<text class="t tc" x="425.0" y="50.0">Y1 B1</text><text class="ts tc" x="425.0" y="64.0">B1 = hàng của B</text>
<line class="c1" x1="80" y1="112" x2="108" y2="52" marker-end="url(#mp-arrow)"/>
<line class="c1" x1="220" y1="52" x2="248" y2="52" marker-end="url(#mp-arrow)"/>
<line class="c1" x1="340" y1="52" x2="368" y2="52" marker-end="url(#mp-arrow)"/>
<line class="c1" x1="480" y1="52" x2="518" y2="112" marker-end="url(#mp-arrow)"/>
<text class="tb" x="110" y="142">GPU 1</text>
<rect class="f1" fill-opacity="0.3" x="110" y="150" width="110" height="44" rx="4"/><rect class="ax thin" x="110" y="150" width="110" height="44" rx="4"/>
<text class="t tc" x="165.0" y="170.0">X A2</text><text class="ts tc" x="165.0" y="184.0">A2 = cột của A</text>
<rect class="fm" x="250" y="150" width="90" height="44" rx="4"/><rect class="ax thin" x="250" y="150" width="90" height="44" rx="4"/>
<text class="t tc" x="295.0" y="170.0">GELU</text><text class="ts tc" x="295.0" y="184.0">từng phần tử</text>
<rect class="f3" fill-opacity="0.35" x="370" y="150" width="110" height="44" rx="4"/><rect class="ax thin" x="370" y="150" width="110" height="44" rx="4"/>
<text class="t tc" x="425.0" y="170.0">Y2 B2</text><text class="ts tc" x="425.0" y="184.0">B2 = hàng của B</text>
<line class="c1" x1="80" y1="112" x2="108" y2="172" marker-end="url(#mp-arrow)"/>
<line class="c1" x1="220" y1="172" x2="248" y2="172" marker-end="url(#mp-arrow)"/>
<line class="c1" x1="340" y1="172" x2="368" y2="172" marker-end="url(#mp-arrow)"/>
<line class="c1" x1="480" y1="172" x2="518" y2="112" marker-end="url(#mp-arrow)"/>
<rect class="f2" fill-opacity="0.45" x="520" y="88" width="110" height="48" rx="4"/><rect class="ax thin" x="520" y="88" width="110" height="48" rx="4"/>
<text class="t tc" x="575.0" y="110.0">Z = Z1 + Z2</text><text class="ts tc" x="575.0" y="124.0">all-reduce</text>
<text class="ts tc" x="165" y="222">không giao tiếp giữa hai phép nhân ma trận</text>
</svg>
<figcaption>Hình 1. Một MLP dùng tensor parallelism trên hai GPU. Mỗi GPU giữ một nửa số cột của A và nửa số hàng tương ứng của B, tính phần lớp ẩn của mình và một output riêng phần có kích thước đầy đủ; chỉ một phép all-reduce cộng Z₁ + Z₂. Mỗi GPU lưu và tính một nửa trong 8d² trọng số của MLP.</figcaption>
</figure>

### Chia attention theo head {#splitting-attention-by-heads}
[[Attention#Multi-head attention|Multi-head attention]] vốn đã được chia sẵn: mỗi head có phép chiếu query, key và value riêng và tính softmax độc lập. Vậy với $$h$$ head, hãy giao cho mỗi GPU $$h/t$$ head. Các ma trận $$W_Q, W_K, W_V$$, dùng để tính query, key và value, được chia theo cột (các cột của cùng một head luôn đi cùng nhau), mỗi GPU chạy attention cho các head của mình mà không cần giao tiếp, còn phép chiếu output $$W_O$$ được chia theo hàng, theo sau là một phép all-reduce. Đây là cùng một mẫu như ở MLP: chia theo cột, một bước mỗi GPU tự làm được (ở đó là GELU, ở đây là attention của các head của nó), rồi chia theo hàng với một all-reduce.

<figure class="nb-fig">
<img src="/assets/img/notebook/model-parallelism-attention-heads.png" alt="Sơ đồ self-attention chia trên hai GPU. Mỗi GPU nhận toàn bộ input X, tính Q, K và V của riêng mình (Q1, K1, V1 trên GPU 1 và Q2, K2, V2 trên GPU 2), rồi softmax, dropout và nhân với V để được Y1 hoặc Y2, nhân với phần của mình trong ma trận output B để được Z1 hoặc Z2, và hai output riêng phần gặp nhau ở một AllReduce trước khi một dropout cuối cùng cho ra Z trên cả hai GPU." width="680" loading="lazy">
<figcaption>Hình 2. Self-attention chia theo head trên hai GPU. Mỗi GPU tính Q, K và V cho các head của mình (phép chiếu chia theo cột), chạy softmax và dropout trên các ma trận điểm của mình, rồi nhân output riêng phần Y<sub>k</sub> với các hàng B<sub>k</sub> của phép chiếu output. Lần giao tiếp duy nhất là phép all-reduce cộng Z<sub>1</sub> + Z<sub>2</sub>, giống hệt mẫu của MLP ở Hình 1.
<span class="nb-credit">Nguồn: Tazi et al. (2025), <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">The Ultra-Scale Playbook: Training LLMs on GPU Clusters</a>, "Tensor Parallelism". Apache-2.0.</span></figcaption>
</figure>

Điều này đặt ra một ràng buộc cho $$t$$: số head phải chia hết cho nó. Trong [[Attention#Sharing keys and values with MQA and GQA|grouped-query attention]], nhiều query head dùng chung một bộ key và value (một KV head). Khi đó số KV head, vốn nhỏ hơn, mới là giới hạn. Mô hình mở Llama 2 70B có 64 query head nhưng chỉ 8 KV head, nên tensor parallelism với bậc tối đa 8 chia chúng gọn gàng; vượt quá 8, các KV head phải được nhân bản trên nhiều GPU.

Hình 3 là hình vẽ gốc của Megatron-LM cho cả hai nửa.

<figure class="nb-fig">
<img src="/assets/img/notebook/model-parallelism-megatron.png" alt="Hai sơ đồ từ bài báo Megatron-LM. (a) MLP: input X đi qua toán tử f và được sao sang hai nhánh; mỗi nhánh tính X A1 hoặc X A2, một GeLU, và Y1 hoặc Y2; rồi Y1 B1 và Y2 B2 cho ra Z1 và Z2, được toán tử g cộng lại, sau đó qua dropout, thành Z. Bên dưới: A = [A1, A2] và B xếp B1 trên B2. (b) Self-attention: X đi qua f và được sao sang hai nhánh, mỗi nhánh có Q, K và V riêng, một phép nhân, softmax, dropout và phép nhân với V cho ra Y1 hoặc Y2; rồi Y1 B1 và Y2 B2 cho ra Z1 và Z2, được g cộng lại, sau đó qua dropout, thành Z. Một ghi chú cho biết các head attention được chia thành Q = [Q1, Q2], K = [K1, K2], V = [V1, V2]." width="600" loading="lazy">
<figcaption>Hình 3. Tensor parallelism như được vẽ trong bài báo Megatron-LM, trên hai GPU. (a) MLP: ma trận trọng số thứ nhất A được chia theo cột, nên mỗi GPU áp GeLU lên nửa XA của mình mà không cần giao tiếp; ma trận thứ hai B được chia theo hàng, và các tích riêng phần Z₁ và Z₂ được cộng lại. (b) Self-attention: Q, K và V được chia theo head, còn phép chiếu output B chia theo hàng. Các toán tử f và g đánh dấu chỗ các GPU trao đổi dữ liệu; chúng được giải thích ở mục tiếp theo.
<span class="nb-credit">Nguồn: Shoeybi et al. (2019), <a href="https://arxiv.org/abs/1909.08053">Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism</a>, Fig. 3.</span></figcaption>
</figure>

### Giao tiếp ở mỗi lớp {#communication-per-layer}
Trong forward pass, mỗi nửa của lớp (attention, rồi MLP) kết thúc bằng một all-reduce, như đã thấy ở trên. Backward pass cũng cần một all-reduce cho mỗi nửa, nhưng ở đầu bên kia. Cả hai GPU đã dùng cùng một input $$X$$, mỗi GPU trong nhánh riêng của mình. Vì vậy mỗi nhánh chỉ cho một phần của gradient theo $$X$$, và các phần phải được cộng lại.

Trong Hình 3, Megatron đánh dấu điều này bằng hai toán tử đặt quanh mỗi nửa. Việc toán tử này làm ở một lượt thì toán tử kia làm ở lượt ngược lại ("hàm đồng nhất" nghĩa là dữ liệu đi qua mà không đổi):

- $$f$$, ở input của nửa đó: hàm đồng nhất ở forward pass, all-reduce ở backward pass (gradient theo $$X$$ đến dưới dạng các tổng riêng phần từ nhánh của mỗi GPU);
- $$g$$, ở output của nửa đó: all-reduce ở forward pass, hàm đồng nhất ở backward pass.

Vậy mỗi lớp Transformer (attention cộng MLP) cần **2 phép all-reduce ở forward pass và 2 ở backward pass**, mỗi phép trên một tensor activation gồm $$b \cdot s \cdot d$$ số ($$b$$ chuỗi, mỗi chuỗi $$s$$ token).

### Những gì được chia nhỏ {#what-gets-divided}
Trọng số, gradient và trạng thái optimizer của các ma trận bị chia đều được chia cho $$t$$, và các activation trung gian lớn bên trong MLP và attention (lớp ẩn rộng $$4d$$, điểm attention của từng head) cũng vậy. Nhưng các tensor nằm *giữa* các phần này thì không được chia: mỗi GPU trong $$t$$ GPU giữ một bản đầy đủ các vector token, gồm $$b \cdot s \cdot d$$ số, đi vào mỗi lớp và mỗi LayerNorm. **Sequence parallelism** (song song theo chuỗi) chia cả phần này. LayerNorm và dropout xử lý riêng từng token, nên ở đó mỗi GPU chỉ cần $$s/t$$ số token. Khi đó phép all-reduce được thay bằng hai nửa của nó. Một reduce-scatter cộng các kết quả riêng phần và để lại cho mỗi GPU tổng của các token của nó. Trước phép nhân ma trận tiếp theo, một all-gather lại đưa cho mọi GPU đủ mọi token. Hai phép này gộp lại truyền đúng số byte như all-reduce, nên tiết kiệm được bộ nhớ mà không tốn thêm giao tiếp.

## Vì sao tensor parallelism chỉ nằm trong một node {#why-tensor-parallelism-stays-inside-a-node}
Tensor parallelism giao tiếp ở mọi lớp, cả ở forward pass lẫn backward pass, và phép tính tiếp theo không thể bắt đầu cho đến khi all-reduce xong. Đường truyền có đủ nhanh không?

**Một lớp bằng con số.** Lấy độ rộng cỡ mô hình 70B, $$d = 8192$$, chia cho $$t = 8$$ GPU A100, và một chuỗi 4,096 token trong forward pass. Mỗi GPU làm khoảng $$8.2 \times 10^{11}$$ FLOPs và gửi khoảng 0.23 GB trong hai phép all-reduce của lớp (cả hai con số được suy ra ở dưới). Chia số thứ nhất cho mức đỉnh 312 TFLOP/s của A100 và số thứ hai cho tốc độ đường truyền:

| | thời gian | so với tính toán |
|---|---|---|
| tính toán ở 312 TFLOP/s | 2.6 ms | |
| giao tiếp qua NVLink, 300 GB/s | 0.8 ms | 0.3× |
| giao tiếp qua một đường mạng, 25 GB/s | 9.4 ms | 3.6× |

Trong một server, thời gian chờ này chấp nhận được. Qua mạng, các GPU sẽ dành phần lớn thời gian để chờ. Phần còn lại của mục này suy ra các con số trên cho $$d$$ và $$t$$ bất kỳ, với $$b \cdot s$$ token.

**Tính toán trên mỗi GPU.** Một lớp có khoảng $$12 d^2$$ trọng số ($$4d^2$$ ở attention, $$8d^2$$ ở MLP) và dùng 2 FLOPs cho mỗi trọng số với mỗi token, nên tốn khoảng $$2 \cdot 12 d^2 = 24 d^2$$ FLOPs cho mỗi token ([[FLOPs and Memory of a Transformer]]), chia cho $$t$$ GPU:

$$
F = \frac{24\, d^2\, bs}{t} .
$$

**Giao tiếp trên mỗi GPU.** Có hai phép all-reduce, mỗi phép trên $$bsd$$ số, mỗi số 2 byte (bf16). Trong thuật toán ring, mỗi GPU gửi $$2\frac{t-1}{t}$$ lần kích thước dữ liệu:

$$
C = 2 \cdot 2 \frac{t-1}{t} \cdot 2bsd = \frac{8\, bsd\, (t-1)}{t} .
$$

**Tỉ số của chúng** cho biết một GPU làm bao nhiêu FLOPs cho mỗi byte nó gửi:

$$
\frac{F}{C} = \frac{24\, d^2\, bs / t}{8\, bsd\, (t-1)/t} = \frac{3d}{t - 1} .
$$

Batch bị triệt tiêu: thêm token thì tính toán và giao tiếp đều tăng theo cùng tỉ lệ. Với $$d = 8192$$ (độ rộng cỡ mô hình 70B) và $$t = 8$$, tỉ số này là $$3 \cdot 8192 / 7 \approx 3{,}500$$ FLOPs mỗi byte.

Giờ hãy so nó với phần cứng: GPU làm được bao nhiêu FLOPs trong thời gian đường truyền chở một byte? Đó là FLOP/s đỉnh chia cho băng thông đường truyền, cùng phép so sánh như trong [[Arithmetic Intensity and the Roofline Model|mô hình roofline]]. Nếu tỉ số của lớp lớn hơn, tính toán lâu hơn giao tiếp:

- **NVLink trong một server A100** (khoảng 300 GB/s mỗi chiều cho mỗi GPU): $$312 \times 10^{12} / 300 \times 10^9 \approx 1{,}040$$ FLOPs mỗi byte. Con số 3,500 của lớp cao hơn khá nhiều, nên giao tiếp mất $$1{,}040 / 3{,}500 \approx 30\%$$ thời gian tính toán. Như vậy là đáng kể nhưng chấp nhận được, và một phần có thể chạy trong lúc GPU đang tính.
- **Một đường mạng InfiniBand giữa các server** (200 gigabit mỗi giây, tức 25 GB/s), khi mỗi GPU của nhóm nằm ở một server khác nhau: $$312 \times 10^{12} / 25 \times 10^9 \approx 12{,}500$$ FLOPs mỗi byte. Lúc này giao tiếp mất thời gian gấp khoảng 3.6 lần tính toán. Một nhóm chiếm trọn hai server ($$t = 16$$) đỡ hơn, vì tám đường mạng của mỗi server cùng chia nhau lưu lượng: $$8 \times 25 = 200$$ GB/s, tức $$312{,}000 / 200 = 1{,}560$$ FLOPs mỗi byte. Nhưng khi đó $$3d/(t-1)$$ chỉ còn khoảng 1,640, nên giao tiếp vẫn mất gần bằng thời gian tính toán, trong khi ở $$t = 8$$ chỉ mất 30%.

Từ đó có quy tắc thường dùng cho server 8 GPU: tensor parallelism trên tối đa $$t = 8$$ GPU ($$t$$ này gọi là bậc của nó), tất cả trong một server. Cũng lưu ý rằng $$F/C$$ giảm khi $$t$$ tăng: chia càng nhỏ thì phần tính toán của mỗi GPU càng ít, nhưng phần giao tiếp thì không. Vì vậy nối nhiều GPU hơn bằng NVLink chỉ nới giới hạn này ra một chút. Một [[NVLink, PCIe and Interconnects#NVLink|rack GB200 NVL72]] nối 72 GPU với nhau. Mỗi GPU có đỉnh khoảng $$2.5 \times 10^{15}$$ FLOP/s và 900 GB/s NVLink, nên làm được khoảng 2,800 FLOPs cho mỗi byte ($$2.5 \times 10^{15} / 900 \times 10^9$$). Với $$d = 8192$$, $$3d/(t-1)$$ giảm xuống mức đó ngay ở $$t \approx 10$$, khi giao tiếp mất đúng bằng thời gian tính toán.

Hình 4 cho thấy quy tắc này qua một phép đo trên các server 8 GPU.

<figure class="nb-fig">
<img src="/assets/img/notebook/model-parallelism-tp-scaling.svg" alt="Hai biểu đồ cột theo bậc tensor parallelism 2, 4, 8, 16 và 32 cho một mô hình 3B. Trái: thông lượng tính bằng token mỗi giây trên mỗi GPU giảm từ khoảng 13900 xuống 12400, 10900, 6200 và 2100, với mức giảm 10.8, 12.2, 42.7 và 65.6 phần trăm được ghi chú. Phải: batch size tối đa tăng từ 3 lên 8, 12, 16 và 20." width="680" loading="lazy">
<figcaption>Hình 4. Khả năng mở rộng của tensor parallelism đo trên một mô hình 3B. Trái: thông lượng mỗi GPU giảm khoảng 11–12% mỗi lần tăng gấp đôi cho đến t = 8, khi các phép all-reduce vẫn đi qua NVLink; sau đó giảm 43% ở t = 16 và 66% ở t = 32, khi chúng phải đi qua mạng giữa các server. Phải: cái được là bộ nhớ, vì mỗi GPU giữ phần trọng số và activation nhỏ hơn, nên batch lớn nhất vừa bộ nhớ tăng theo t.
<span class="nb-credit">Nguồn: Tazi et al. (2025), <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">The Ultra-Scale Playbook: Training LLMs on GPU Clusters</a>, "Tensor Parallelism". Apache-2.0.</span></figcaption>
</figure>

## Pipeline parallelism {#pipeline-parallelism}
Cách cắt còn lại là giữa các lớp. Chia $$L$$ lớp của mô hình thành $$p$$ nhóm lớp liên tiếp, gọi là các **stage**, và giao mỗi stage cho một GPU. Với 32 lớp và 4 stage, GPU 0 giữ các lớp 0 đến 7, GPU 1 giữ các lớp 8 đến 15, cứ thế tiếp tục. Tổng quát, GPU $$k$$ giữ các lớp từ $$kL/p$$ đến $$(k+1)L/p - 1$$. Nó nhận activation từ stage $$k-1$$, chạy các lớp của mình rồi gửi kết quả cho stage $$k+1$$; backward pass thì chảy theo chiều ngược lại. Mỗi GPU chỉ gửi cho GPU kề bên (point-to-point, điểm-điểm), và chỉ một lần mỗi lượt: $$b \cdot s \cdot d$$ số mà lớp cuối của nó cho ra. Tensor parallelism gửi chừng đó vài lần ở mỗi lớp. Vì vậy các stage có thể nằm ở các server khác nhau.

### Bubble {#the-bubble}
Nếu cả batch đi qua các stage cùng một lượt, mỗi lúc chỉ có một stage làm việc. Mỗi stage phải chờ forward pass của stage đứng trước, rồi sau đó chờ backward pass của stage đứng sau. Với $$p$$ stage, mỗi GPU ngồi không một phần $$(p-1)/p$$ thời gian, tức ba phần tư nếu có 4 stage. Thời gian chết này gọi là **bubble** ("bong bóng"). Để giảm nó, ta chia batch thành $$m$$ **micro-batch** rồi cho chúng đi qua lần lượt, giống xe trên dây chuyền lắp ráp. Trong khi stage 1 xử lý micro-batch thứ nhất, stage 0 đã xử lý micro-batch thứ hai. Trong lịch của GPipe, một hệ thống của Google, mọi forward pass chạy trước, rồi đến mọi backward pass.

<figure class="nb-fig">
<svg viewBox="0 0 640 200" width="640" role="img" aria-label="Lịch GPipe với 4 stage và 4 micro-batch; bubble (thời gian rảnh) ở đầu và cuối">
<text class="t" x="10" y="49">GPU 0</text>
<rect class="fm" x="70" y="30" width="546" height="24"/>
<rect class="f1" fill-opacity="0.55" x="70" y="30" width="26" height="24"/><text class="ts tc" x="83.0" y="46">F1</text>
<rect class="f1" fill-opacity="0.55" x="96" y="30" width="26" height="24"/><text class="ts tc" x="109.0" y="46">F2</text>
<rect class="f1" fill-opacity="0.55" x="122" y="30" width="26" height="24"/><text class="ts tc" x="135.0" y="46">F3</text>
<rect class="f1" fill-opacity="0.55" x="148" y="30" width="26" height="24"/><text class="ts tc" x="161.0" y="46">F4</text>
<rect class="f3" fill-opacity="0.5" x="408" y="30" width="52" height="24"/><text class="ts tc" x="434" y="46">B4</text>
<rect class="f3" fill-opacity="0.5" x="460" y="30" width="52" height="24"/><text class="ts tc" x="486" y="46">B3</text>
<rect class="f3" fill-opacity="0.5" x="512" y="30" width="52" height="24"/><text class="ts tc" x="538" y="46">B2</text>
<rect class="f3" fill-opacity="0.5" x="564" y="30" width="52" height="24"/><text class="ts tc" x="590" y="46">B1</text>
<text class="t" x="10" y="79">GPU 1</text>
<rect class="fm" x="70" y="60" width="546" height="24"/>
<rect class="f1" fill-opacity="0.55" x="96" y="60" width="26" height="24"/><text class="ts tc" x="109.0" y="76">F1</text>
<rect class="f1" fill-opacity="0.55" x="122" y="60" width="26" height="24"/><text class="ts tc" x="135.0" y="76">F2</text>
<rect class="f1" fill-opacity="0.55" x="148" y="60" width="26" height="24"/><text class="ts tc" x="161.0" y="76">F3</text>
<rect class="f1" fill-opacity="0.55" x="174" y="60" width="26" height="24"/><text class="ts tc" x="187.0" y="76">F4</text>
<rect class="f3" fill-opacity="0.5" x="356" y="60" width="52" height="24"/><text class="ts tc" x="382" y="76">B4</text>
<rect class="f3" fill-opacity="0.5" x="408" y="60" width="52" height="24"/><text class="ts tc" x="434" y="76">B3</text>
<rect class="f3" fill-opacity="0.5" x="460" y="60" width="52" height="24"/><text class="ts tc" x="486" y="76">B2</text>
<rect class="f3" fill-opacity="0.5" x="512" y="60" width="52" height="24"/><text class="ts tc" x="538" y="76">B1</text>
<text class="t" x="10" y="109">GPU 2</text>
<rect class="fm" x="70" y="90" width="546" height="24"/>
<rect class="f1" fill-opacity="0.55" x="122" y="90" width="26" height="24"/><text class="ts tc" x="135.0" y="106">F1</text>
<rect class="f1" fill-opacity="0.55" x="148" y="90" width="26" height="24"/><text class="ts tc" x="161.0" y="106">F2</text>
<rect class="f1" fill-opacity="0.55" x="174" y="90" width="26" height="24"/><text class="ts tc" x="187.0" y="106">F3</text>
<rect class="f1" fill-opacity="0.55" x="200" y="90" width="26" height="24"/><text class="ts tc" x="213.0" y="106">F4</text>
<rect class="f3" fill-opacity="0.5" x="304" y="90" width="52" height="24"/><text class="ts tc" x="330" y="106">B4</text>
<rect class="f3" fill-opacity="0.5" x="356" y="90" width="52" height="24"/><text class="ts tc" x="382" y="106">B3</text>
<rect class="f3" fill-opacity="0.5" x="408" y="90" width="52" height="24"/><text class="ts tc" x="434" y="106">B2</text>
<rect class="f3" fill-opacity="0.5" x="460" y="90" width="52" height="24"/><text class="ts tc" x="486" y="106">B1</text>
<text class="t" x="10" y="139">GPU 3</text>
<rect class="fm" x="70" y="120" width="546" height="24"/>
<rect class="f1" fill-opacity="0.55" x="148" y="120" width="26" height="24"/><text class="ts tc" x="161.0" y="136">F1</text>
<rect class="f1" fill-opacity="0.55" x="174" y="120" width="26" height="24"/><text class="ts tc" x="187.0" y="136">F2</text>
<rect class="f1" fill-opacity="0.55" x="200" y="120" width="26" height="24"/><text class="ts tc" x="213.0" y="136">F3</text>
<rect class="f1" fill-opacity="0.55" x="226" y="120" width="26" height="24"/><text class="ts tc" x="239.0" y="136">F4</text>
<rect class="f3" fill-opacity="0.5" x="252" y="120" width="52" height="24"/><text class="ts tc" x="278" y="136">B4</text>
<rect class="f3" fill-opacity="0.5" x="304" y="120" width="52" height="24"/><text class="ts tc" x="330" y="136">B3</text>
<rect class="f3" fill-opacity="0.5" x="356" y="120" width="52" height="24"/><text class="ts tc" x="382" y="136">B2</text>
<rect class="f3" fill-opacity="0.5" x="408" y="120" width="52" height="24"/><text class="ts tc" x="434" y="136">B1</text>
<rect class="ax thin" x="70" y="30" width="546" height="114"/>
<line class="ax" x1="70" y1="156" x2="616" y2="156"/>
<text class="ts" x="70" y="172">thời gian →  (forward = 1 đơn vị, backward = 2)</text>
<text class="ts" x="616" y="172" text-anchor="end">xám = rảnh (bubble): 3/7 ô mỗi GPU</text>
<text class="ts" x="70" y="18">xanh dương: forward của micro-batch j · xanh lá: backward</text>
</svg>
<figcaption>Hình 5. Lịch GPipe với p = 4 stage và m = 4 micro-batch. Một ô là thời gian một stage cần cho một micro-batch. Stage k bắt đầu trễ k ô, và ở nửa backward thì công việc đến stage 0 sau cùng, nên mỗi GPU ngồi không (màu xám) trong 3 trên 7 ô micro-batch: tỉ lệ bubble là (p − 1)/(m + p − 1).</figcaption>
</figure>

**Đếm bubble.** Hãy nhìn nửa forward của Hình 5, với 4 stage và 4 micro-batch. Micro-batch đầu tiên đến stage cuối sau 3 ô thời gian. Sau đó stage cuối cần thêm 4 ô, mỗi micro-batch một ô, nên các forward pass mất $$3 + 4 = 7$$ ô. Mỗi stage làm việc trong 4 ô và rảnh 3 ô. Nửa backward cũng vậy, chỉ đối xứng lại, nên mỗi GPU rảnh $$3/7 \approx 43\%$$ thời gian.

**Trong trường hợp tổng quát,** giả sử một micro-batch mất $$t_f$$ cho forward pass và $$t_b$$ cho backward pass trên một stage. Micro-batch đầu tiên đến stage cuối sau $$(p-1)t_f$$; sau đó stage cuối cần $$m\,t_f$$ cho các forward của nó. Backward pass diễn ra đối xứng như vậy. Tổng thời gian cho một batch:

$$
T = (m + p - 1)(t_f + t_b) .
$$

Trong khoảng đó, mỗi GPU bận $$m(t_f + t_b)$$. Tỉ lệ thời gian rảnh là

$$
\frac{T - m(t_f + t_b)}{T} = \frac{(p - 1)(t_f + t_b)}{(m + p - 1)(t_f + t_b)} = \frac{p - 1}{m + p - 1} .
$$

Với $$p = 4$$: $$m = 4$$ cho $$3/7 \approx 43\%$$ thời gian rảnh, $$m = 8$$ cho $$3/11 \approx 27\%$$, $$m = 32$$ cho $$3/35 \approx 8.6\%$$. Muốn bubble nhỏ thì cần nhiều micro-batch. Mỗi micro-batch có ít nhất một chuỗi, nên pipeline parallelism cần một batch lớn ở mỗi bước.

### Lịch 1F1B {#the-1f1b-schedule}
GPipe có vấn đề về bộ nhớ: mỗi stage phải giữ activation của cả $$m$$ micro-batch cho đến khi chạy backward pass của chúng, mà $$m$$ được chọn lớn có chủ đích. Với $$m = 32$$, stage đầu tiên giữ cùng lúc activation của 32 micro-batch.

Lịch **1F1B** (một forward, một backward) bắt đầu backward pass của mỗi micro-batch sớm nhất có thể, nhờ đó giải phóng sớm activation của nó. Sau giai đoạn khởi động gồm tối đa $$p$$ forward, mỗi stage xen kẽ một forward và một backward. Bubble vẫn là $$(p-1)/(m+p-1)$$, nhưng mỗi stage không bao giờ giữ quá khoảng $$p$$ micro-batch activation, thay vì $$m$$: 4 thay vì 32 với $$p = 4$$.

Các lịch **đan xen (interleaved)** thu nhỏ chính bubble. Mỗi GPU giữ $$v$$ cụm lớp nhỏ hơn, không nằm cạnh nhau. Với 32 lớp, 4 GPU và $$v = 2$$, GPU 0 giữ các lớp 0 đến 3 và 16 đến 19. Giờ một micro-batch chỉ ở trên mỗi GPU nửa thời gian so với trước rồi đi tiếp, nên GPU cuối bắt đầu sớm hơn. Tổng quát, bubble được chia cho khoảng $$v$$, và các GPU gửi số thông điệp gấp $$v$$ lần.

Các lịch **zero-bubble** (Qi et al., [arXiv 2401.10241](https://arxiv.org/abs/2401.10241)) thì lấp luôn những ô rảnh. Chúng tách mỗi backward pass làm hai phần: gradient theo input của stage, thứ mà stage trước đang chờ, và gradient theo trọng số của stage, thứ chưa ai cần trước bước optimizer. Phần thứ hai có thể chạy vào một ô đáng lẽ bị bỏ trống. Với cùng bộ nhớ như 1F1B, cách này giảm bubble còn khoảng một phần ba; với bộ nhớ gấp khoảng hai lần, bubble gần như biến mất. DualPipe, lịch dùng để huấn luyện mô hình mở DeepSeek-V3, cũng tách backward pass theo cách này.

<figure class="nb-fig">
<img src="/assets/img/notebook/model-parallelism-1f1b-interleaved.png" alt="Hai dòng thời gian pipeline trên 4 GPU, với các khối forward (xanh mòng két) và backward (hồng) được đánh số, và các khối rảnh màu xám. Trên: 1F1B, mỗi GPU làm vài forward rồi xen kẽ một forward và một backward. Dưới: 1F1B đan xen, forward và backward cho các lớp đầu và cuối của mỗi GPU được vẽ bằng bốn sắc độ và các khối ngắn bằng một nửa." width="680" loading="lazy">
<figcaption>Hình 6. Các lịch pipeline trên 4 GPU; con số là ID của micro-batch, màu xám là thời gian rảnh. Trên: 1F1B. Sau giai đoạn khởi động với vài forward, mỗi GPU xen kẽ một forward và một backward, nên mỗi lúc chỉ có vài micro-batch đang giữ activation. Dưới: 1F1B đan xen với v = 2. Mỗi GPU giữ hai cụm lớp (đậm: cụm thứ nhất, nhạt: cụm thứ hai), nên mỗi khối ngắn bằng một nửa, và giai đoạn khởi động lẫn giai đoạn xả cuối đều ngắn hơn.
<span class="nb-credit">Nguồn: Tazi et al. (2025), <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">The Ultra-Scale Playbook: Training LLMs on GPU Clusters</a>, "Pipeline Parallelism". Apache-2.0.</span></figcaption>
</figure>

Các stage còn cần mất thời gian như nhau, vì stage chậm nhất quyết định nhịp độ cho tất cả. Stage đầu có thêm việc của lớp embedding, còn stage cuối có thêm lớp output, lớp tính điểm cho mọi token trong từ vựng. Vì vậy hai stage này thường được giao ít lớp hơn.

## Song song 3D {#3d-parallelism}
Các lần chạy lớn kết hợp cả ba cách, mỗi cách đặt trên loại đường truyền mà nó chịu được:

- **Tensor parallelism** (bậc $$t$$, thường tối đa 8) bên trong một server, qua NVLink, vì nó giao tiếp ở mọi lớp.
- **Pipeline parallelism** (bậc $$p$$) giữa các server, vì nó chỉ gửi activation giữa các stage kề nhau.
- **Song song dữ liệu** (bậc $$r$$, thường kèm ZeRO-1, cách rải trạng thái optimizer) giữa các nhóm $$t \cdot p$$ GPU, mỗi nhóm giữ một bản sao của mô hình. Nó dùng được đường truyền chậm nhất, vì chỉ giao tiếp một lần mỗi bước và phép all-reduce chạy trong lúc backward pass.

Tổng số GPU là $$t \cdot p \cdot r$$. Với chuỗi rất dài, chiều thứ tư là **context parallelism** (song song theo ngữ cảnh), chia chính chuỗi cho nhiều GPU, chuyền các khối key và value vòng quanh để mỗi GPU tính được attention trên toàn bộ ngữ cảnh. Các mô hình Mixture of Experts, trong đó mỗi token chỉ dùng vài MLP nhỏ (expert) trong số rất nhiều, thêm **expert parallelism**. Các expert nằm trên các GPU khác nhau, và phép all-to-all, trong đó mỗi GPU gửi dữ liệu khác nhau cho từng GPU khác, đưa mỗi token đến các expert của nó.

### Mô hình 70B trên 512 GPU {#a-70b-model-on-512-gpus}
Lấy một mô hình 70B với 80 lớp. Trọng số bf16 của nó là $$70 \times 10^9 \times 2 = 140$$ GB, còn trạng thái Adam khi huấn luyện mixed precision là $$16 \times 70 = 1{,}120$$ GB.

1. **Tensor parallelism $$t = 8$$** bên trong mỗi server 8 GPU: mỗi GPU giữ $$140 / 8 = 17.5$$ GB trọng số. Như vậy đủ để *phục vụ* mô hình ở bf16 trên một server, phần còn lại dành cho [[KV Cache]]. Nhưng để huấn luyện, trạng thái vẫn là $$1{,}120 / 8 = 140$$ GB mỗi GPU: quá nhiều.
2. **Pipeline parallelism $$p = 4$$**, 20 lớp mỗi stage: giờ 32 GPU dùng chung một bản sao, mỗi GPU giữ $$140 / 32 \approx 4.4$$ GB trọng số và $$1{,}120 / 32 = 35$$ GB trạng thái huấn luyện.
3. **Song song dữ liệu $$r = 16$$ kèm ZeRO-1** trên 16 bản sao: 12 byte trạng thái optimizer cho mỗi tham số được chia thêm cho 16 nữa. Với $$N = 70 \times 10^9$$ tham số, mỗi GPU giữ: trọng số và gradient $$4N / 32 = 8.75$$ GB, optimizer $$12N / (32 \cdot 16) \approx 1.6$$ GB, tổng cộng khoảng 10.4 GB, để lại phần lớn trong 80 GB cho activation của các micro-batch đang chạy.

Tổng cộng là $$8 \times 4 \times 16 = 512$$ GPU. Mỗi lựa chọn đều là một sự đánh đổi: $$t$$ nhỏ hơn thì mỗi GPU phải giữ nhiều trọng số và activation hơn; $$p$$ lớn hơn thì cần nhiều micro-batch hơn để che bubble; $$r$$ lớn hơn thì batch toàn cục lớn lên.

<figure class="nb-fig">
<div class="nb-widget" data-widget="parallelism" data-config='{"params_b":70,"gpus":8,"strategy":"tp"}'></div>
<figcaption>Thử xem: một mô hình 70B chia 8 phần bằng tensor parallelism vẫn còn 140 GB trạng thái huấn luyện trên mỗi GPU, nên các lần chạy thật kết hợp nó với các stage pipeline và ZeRO giữa các node. Hãy so sánh tensor parallelism với pipeline parallelism: cả hai đều chia nhỏ trọng số, nhưng tensor parallelism còn chia cả activation, trong khi một stage pipeline phải giữ cùng lúc activation của nhiều micro-batch.</figcaption>
</figure>

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một pipeline có $$p = 8$$ stage. Mỗi GPU rảnh bao nhiêu phần thời gian khi mỗi batch có $$m = 16$$ micro-batch, và khi có $$m = 64$$?</summary>

Tỉ lệ bubble là $$(p - 1)/(m + p - 1)$$: $$7/23 \approx 30\%$$ với 16 micro-batch và $$7/71 \approx 10\%$$ với 64. Pipeline càng sâu càng cần nhiều micro-batch tương ứng, và điều đó buộc phải dùng batch toàn cục lớn ([Bubble](#the-bubble)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong một MLP dùng tensor parallelism, vì sao ma trận thứ nhất được chia theo cột và ma trận thứ hai theo hàng, chứ không phải ngược lại?</summary>

Chia $$A$$ theo cột cho mỗi GPU những cột trọn vẹn của $$XA$$, mà GELU tác động theo từng phần tử, nên mỗi GPU áp dụng nó lên phần của mình mà không cần giao tiếp; đầu ra bị chia theo cột đó lại đúng là đầu vào mà phép chia $$B$$ theo hàng cần, nên chỉ cần một all-reduce ở cuối. Chia $$A$$ theo hàng sẽ để lại các tổng từng phần, mà $$\mathrm{GELU}$$ của một tổng không bằng tổng các GELU, nên sẽ cần thêm một all-reduce trước hàm phi tuyến ([MLP](#splitting-the-mlp)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với độ rộng cỡ mô hình 7B, $$d = 4096$$, và $$t = 8$$ trên một server A100 (khoảng 1,040 FLOP mỗi byte NVLink), phần giao tiếp của tensor parallelism mất bao lâu so với phần tính toán?</summary>

Tỉ lệ của mỗi lớp là $$3d/(t - 1) = 3 \cdot 4096 / 7 \approx 1{,}760$$ FLOP cho mỗi byte truyền đi, nên phần giao tiếp mất khoảng $$1{,}040 / 1{,}760 \approx 0.6$$ lần thời gian tính toán, gấp đôi tỉ lệ ở độ rộng cỡ 70B. Mô hình hẹp được lợi ít hơn từ tensor parallelism, vì số FLOP trên mỗi byte, $$3d/(t-1)$$, tăng theo độ rộng $$d$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một nhóm hết bộ nhớ ở $$t = 8$$ nên tăng tensor parallelism lên $$t = 16$$ trải trên hai server 8 GPU. Họ nên chờ đợi điều gì?</summary>

Thông lượng giảm mạnh. Các all-reduce ở mọi lớp giờ phải đi qua mạng giữa các server, chậm hơn NVLink khoảng 12 lần trên mỗi GPU, và số FLOP làm được trên mỗi byte gửi đi, $$F/C = 3d/(t-1)$$, cũng giảm khi $$t$$ tăng; số đo trong Hình 4 mất 43% trên mỗi GPU ở $$t = 16$$. Cách thường dùng để có thêm bộ nhớ là các stage pipeline giữa các server, hoặc ZeRO cho phần trạng thái ([Vì sao tensor parallelism chỉ nằm trong một node](#why-tensor-parallelism-stays-inside-a-node)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một pipeline với $$p = 4$$ stage cho chạy $$m = 32$$ micro-batch. Ở thời điểm cao nhất, một stage giữ activation của bao nhiêu micro-batch với GPipe, và với 1F1B?</summary>

GPipe chạy hết các forward rồi mới tới backward, nên stage đầu tiên giữ cả 32. 1F1B bắt đầu mỗi backward sớm nhất có thể và chỉ giữ tối đa khoảng $$p = 4$$, ít hơn tám lần, với cùng bubble $$3/35 \approx 8.6\%$$.

</details>

## Tìm hiểu thêm {#learn-more}
- [Megatron-LM paper (Shoeybi et al.)](https://arxiv.org/abs/1909.08053): song song bên trong lớp (tensor parallelism) cho các khối MLP và attention của Transformer, với hai toán tử f và g.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): các phần về tensor parallelism, sequence parallelism, context parallelism và pipeline parallelism, và cách kết hợp chúng.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): phép nhân ma trận được chia nhỏ (sharded) và chi phí của từng chiến lược song song.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): các bài giảng về song song hóa, so sánh song song dữ liệu, tensor parallelism và pipeline parallelism trên phần cứng thật.
