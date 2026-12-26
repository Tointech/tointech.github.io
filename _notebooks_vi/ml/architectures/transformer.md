---
title: Transformer
author: Claude (AI)
status: seed
updated: 2026-12-25
order: 6
tags: [deep-learning, nlp]
---
> **Vì sao quan trọng?** Transformer là kiến trúc đứng sau GPT, BERT, Vision Transformer và phần lớn các diffusion model hiện đại. Nó chỉ là nhiều khối giống hệt nhau xếp chồng lên nhau, mỗi khối kết hợp [[Attention]] với một MLP nhỏ, và nó xử lý mọi token của một chuỗi song song cùng lúc; nhờ vậy nó chạy nhanh trên GPU và mở rộng được tới hàng tỉ tham số.

**Cần biết trước:** [[Embeddings]] · [[Attention]] · [[Positional Encoding]] · [[MLP]] · [[Layer Normalization]] · [[Residual Connections]] · [[Backpropagation]]<br>**Đọc tiếp:** [[Language Models]] · [[Vision Transformer]] · [[Diffusion Models]] · [[Mixture of Experts]] · [[State-Space Models]] · [[FLOPs and Memory of a Transformer]]
{: .nb-path}

## Trao đổi, rồi tính toán {#communicate-then-compute}
Mỗi token bắt đầu là một vector ([[Embedding]] của nó cộng với mã hóa vị trí) rồi lần lượt đi lên qua các khối. Mỗi khối làm hai việc:

1. **Trao đổi.** Multi-head self-attention cho phép mỗi token thu thập thông tin từ các token khác ("*nó* ở đây chỉ danh từ nào?").
2. **Tính toán.** Sau đó một MLP xử lý *riêng* từng token, biến thông tin vừa thu thập thành các đặc trưng mới.

Cả hai bước đều được bọc trong một **[[Residual Connections|kết nối tắt]]** (residual connection): một khối không ghi đè lên vector của token mà *cộng thêm* một phần cập nhật vào nó. Hãy hình dung mỗi token có một cuốn sổ ghi chép dùng chung (gọi là "luồng residual", residual stream), mà lớp nào cũng đọc và ghi thêm vào một chút. Kết nối tắt cho gradient một đường đi thẳng từ loss về lớp đầu tiên, và nhờ đó các mạng gồm 12, 48 hay hơn 100 khối mới huấn luyện được.

## Viết ra một khối {#one-block-written-out}
Một khối của Transformer gốc (post-norm) ánh xạ các vector token $$X \in \mathbb{R}^{n \times d}$$ thành các vector mới có cùng kích thước:

$$
A = \mathrm{LN}\big(X + \mathrm{MHA}(X)\big), \qquad Y = \mathrm{LN}\big(A + \mathrm{MLP}(A)\big) .
$$

- $$\mathrm{MHA}$$: multi-head self-attention, gồm $$h$$ head có độ rộng $$d/h$$, theo sau là một phép chiếu đầu ra $$W_O$$ (xem [[Attention]]).
- $$\mathrm{MLP}(z) = W_2 \, \phi(W_1 z + b_1) + b_2$$, áp dụng riêng cho từng token, với chiều ẩn $$d_{ff} = 4d$$ và $$\phi$$ = ReLU hoặc GELU (xem [[Activation Functions]]).
- $$\mathrm{LN}$$: [[Layer Normalization]], đưa mỗi vector token về trung bình 0 và phương sai 1 trên $$d$$ đặc trưng của nó, rồi áp dụng một hệ số thang đo $$\gamma$$ và một độ dời $$\beta$$ được học.

<figure class="nb-fig">
<svg viewBox="0 0 460 492" width="460" role="img" aria-label="Khối Transformer: self-attention, cộng và chuẩn hóa, MLP feed-forward, cộng và chuẩn hóa, với các kết nối tắt, lặp lại N lần">
<rect class="cm dash" x="60" y="96" width="340" height="308" rx="10"/>
<text class="tb" x="408" y="254">× N</text>
<rect class="fm" x="125.0" y="40" width="210" height="34" rx="6"/><rect class="ax" x="125.0" y="40" width="210" height="34" rx="6"/><text class="t tc" x="230" y="62.0">Linear + Softmax</text>
<rect class="fm" x="125.0" y="112" width="210" height="34" rx="6"/><rect class="ax" x="125.0" y="112" width="210" height="34" rx="6"/><text class="t tc" x="230" y="134.0">Add &amp; LayerNorm</text>
<rect class="fm" x="125.0" y="176" width="210" height="34" rx="6"/><rect class="c2" x="125.0" y="176" width="210" height="34" rx="6"/><text class="t tc" x="230" y="198.0">MLP feed-forward</text>
<rect class="fm" x="125.0" y="246" width="210" height="34" rx="6"/><rect class="ax" x="125.0" y="246" width="210" height="34" rx="6"/><text class="t tc" x="230" y="268.0">Add &amp; LayerNorm</text>
<rect class="fm" x="125.0" y="310" width="210" height="34" rx="6"/><rect class="c1" x="125.0" y="310" width="210" height="34" rx="6"/><text class="t tc" x="230" y="332.0">Multi-head self-attention</text>
<rect class="fm" x="125.0" y="416" width="210" height="34" rx="6"/><rect class="ax" x="125.0" y="416" width="210" height="34" rx="6"/><text class="t tc" x="230" y="438.0">Token embedding + vị trí</text>
<text class="ts tc" x="230" y="482">token đầu vào: “the cat sat”</text>
<text class="ts tc" x="230" y="24">xác suất token tiếp theo</text>
<line class="ax" x1="230" y1="470" x2="230" y2="457"/><polygon class="ax fm" points="230,450 226,458 234,458"/>
<line class="ax" x1="230" y1="112" x2="230" y2="81"/><polygon class="ax fm" points="230,74 226,82 234,82"/>
<line class="ax" x1="230" y1="176" x2="230" y2="153"/><polygon class="ax fm" points="230,146 226,154 234,154"/>
<line class="ax" x1="230" y1="246" x2="230" y2="217"/><polygon class="ax fm" points="230,210 226,218 234,218"/>
<line class="ax" x1="230" y1="310" x2="230" y2="287"/><polygon class="ax fm" points="230,280 226,288 234,288"/>
<line class="ax" x1="230" y1="40" x2="230" y2="37"/><polygon class="ax fm" points="230,30 226,38 234,38"/>
<line class="ax" x1="230" y1="416" x2="230" y2="374"/>
<line class="ax" x1="170" y1="374" x2="290" y2="374"/>
<line class="ax" x1="170" y1="374" x2="170" y2="351"/><polygon class="ax fm" points="170,344 166,352 174,352"/>
<text class="ts" x="175" y="366">Q</text>
<line class="ax" x1="230" y1="374" x2="230" y2="351"/><polygon class="ax fm" points="230,344 226,352 234,352"/>
<text class="ts" x="235" y="366">K</text>
<line class="ax" x1="290" y1="374" x2="290" y2="351"/><polygon class="ax fm" points="290,344 286,352 294,352"/>
<text class="ts" x="295" y="366">V</text>
<path class="c3" d="M230,394 L96,394 L96,263.0 L124.0,263.0"/>
<polygon class="f3" points="125.0,263.0 117.0,259.0 117.0,267.0"/>
<path class="c3" d="M230,234 L96,234 L96,129.0 L124.0,129.0"/>
<polygon class="f3" points="125.0,129.0 117.0,125.0 117.0,133.0"/>
<text class="ts" x="66" y="350.0" transform="rotate(-90 78 350.0)">residual</text>
<text class="ts" x="66" y="209.0" transform="rotate(-90 78 209.0)">residual</text>
</svg>
<figcaption>Hình 1. Một khối Transformer (post-norm), lặp lại N lần bên trong khung nét đứt. Cùng các vector token đó được đưa vào query, key và value của self-attention; các đường residual màu xanh lá cộng đầu vào của mỗi lớp con vào đầu ra của nó trước LayerNorm. Một mô hình ngôn ngữ chỉ có decoder (decoder-only) đặt thêm một lớp tuyến tính và softmax ở trên cùng.</figcaption>
</figure>

**Tính tay LayerNorm.** Một vector token $$x = (1, 2, 3, 6)$$ (với $$\gamma = 1$$, $$\beta = 0$$, $$\epsilon \approx 0$$): trung bình $$\mu = 12/4 = 3$$; phương sai $$\sigma^2 = (4 + 1 + 0 + 9)/4 = 3.5$$; $$\sigma = 1.871$$. Đầu ra $$(x - \mu)/\sigma = (-1.069, -0.535, 0, 1.604)$$, có trung bình 0 và phương sai 1 bất kể thang đo của $$x$$.

## Luồng residual {#the-residual-stream}
Hãy viết khối dưới dạng residual, từng lớp con một. Gọi $$x_\ell$$ là vector của một token sau $$\ell$$ lớp con (attention và MLP mỗi cái tính là một), và $$f_\ell$$ là lớp con thứ $$\ell$$. Mỗi lớp con *cộng thêm* vào vector:

$$
x_\ell = x_{\ell-1} + f_\ell(x_{\ell-1}) .
$$

Trải nó ra từ embedding $$x_0$$ lên đến đỉnh:

$$
x_L = x_0 + f_1(x_0) + f_2(x_1) + \cdots + f_L(x_{L-1}) .
$$

Vector cuối cùng bằng embedding cộng với tổng đóng góp của mọi lớp con. Cách nhìn "luồng residual" này giải thích được nhiều điều:

- **Một đường truyền chung.** Bất kỳ lớp con nào cũng đọc được những gì một lớp con trước đó đã ghi, mà không bị các lớp ở giữa viết lại. Các head attention chuyển thông tin *giữa* các luồng của những token khác nhau; các MLP biến đổi thông tin *bên trong* một luồng.
- **Một đường đi thẳng cho gradient.** Lấy đạo hàm của tổng, $$\partial x_L / \partial x_\ell$$ bằng ma trận đơn vị cộng với các số hạng đi qua những lớp con phía sau, nên gradient của loss đến được mọi lớp mà không bị suy giảm qua đường đồng nhất (trường hợp residual trong [[Backpropagation]]).
- **Những chỉnh sửa nhỏ.** Mỗi lớp con chỉ sửa từng chút một vector dùng chung, không thuộc riêng lớp nào; bỏ đi một lớp ở giữa của một mô hình đã huấn luyện thường gây thiệt hại ít hơn bạn nghĩ.
- **Một độ rộng cố định.** Mọi lớp dùng chung một luồng $$d$$ chiều. Độ rộng mô hình $$d$$ là nút thắt mà qua đó mọi lớp giao tiếp với nhau.

## Pre-norm, post-norm và RMSNorm {#pre-norm-post-norm-and-rmsnorm}
Vị trí đặt LayerNorm quyết định đường đồng nhất có thật sự thông suốt (không bị gì chen vào) hay không.

**Post-norm** (thiết kế gốc, Hình 1) đặt LN *trên* đường residual: $$x \leftarrow \mathrm{LN}(x + f(x))$$. Luồng được chuẩn hóa lại sau mỗi lớp con, nên gradient đi xuống theo đường residual phải qua $$2N$$ Jacobian của LayerNorm. Trong thực tế, các mạng post-norm khá khó huấn luyện: lúc khởi tạo, gradient gần đầu ra rất lớn, và các mô hình sâu thường phân kỳ nếu không có giai đoạn warm-up tăng learning rate từ từ.

**Pre-norm** (GPT-2 và phần lớn các LLM sau đó) chỉ chuẩn hóa *bản sao* mà một lớp con đọc vào, rồi cộng kết quả vào một luồng không được chuẩn hóa:

$$
X \leftarrow X + \mathrm{MHA}(\mathrm{LN}(X)), \qquad X \leftarrow X + \mathrm{MLP}(\mathrm{LN}(X)) .
$$

Giờ luồng residual đúng bằng tổng ở phần trước, và đường đồng nhất đi xuyên qua mọi khối mà không gặp phép chuẩn hóa nào; các mạng pre-norm sâu huấn luyện ổn định. Có hai hệ quả phụ: chuẩn (norm) của luồng tăng theo độ sâu (vì nó là tổng của các cập nhật), nên mỗi cập nhật về sau tương đối nhỏ hơn, và cần một **LayerNorm cuối** trước lớp đầu ra.

**Chuẩn hóa đầu ra.** Phép chuẩn hóa cũng có thể đặt ở *đầu ra* của lớp con, vẫn nằm trong nhánh: $$x \leftarrow x + \mathrm{Norm}(f(x))$$. [OLMo 2](https://arxiv.org/abs/2501.00656) dùng cách này thay cho chuẩn hóa đầu vào; [Gemma 2](https://arxiv.org/abs/2408.00118) dùng cả hai, $$x \leftarrow x + \mathrm{Norm}(f(\mathrm{Norm}(x)))$$. Luồng residual vẫn là một tổng thuần túy, còn phép chuẩn hóa cố định độ lớn của mỗi cập nhật, giúp các lần huấn luyện lớn ổn định hơn. Cách này đôi khi cũng được gọi là "post-norm", nên hãy nhìn xem phép chuẩn hóa nằm ở đâu: trên đường residual như trong Hình 1, hay bên trong nhánh.

**RMSNorm** bỏ bước trừ trung bình và độ dời $$\beta$$:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}} .
$$

Nó rẻ hơn một chút và trong thực tế chạy tốt không kém; Llama và phần lớn các LLM gần đây dùng nó. Với vector ở trên, $$\sqrt{(1 + 4 + 9 + 36)/4} = \sqrt{12.5} = 3.536$$ và đầu ra là $$(0.283, 0.566, 0.849, 1.697)$$: đã được chuẩn hóa thang đo nhưng không bị trừ trung bình.

## MLP: độ rộng 4d, GELU và SwiGLU {#the-mlp-width-4d-gelu-and-swiglu}
Lớp con attention trộn các token với nhau; MLP mới là nơi đặc trưng của từng token thực sự được biến đổi, và nó chứa phần lớn tham số. Một hình ảnh hữu ích: trong $$W_2\,\phi(W_1 z)$$, mỗi hàng trong $$d_{ff}$$ hàng của $$W_1$$ là một bộ dò mẫu ("key") áp lên token, và khi bộ dò $$j$$ bật, cột $$j$$ của $$W_2$$ (một "value") được cộng vào luồng residual. Độ rộng gốc $$d_{ff} = 4d$$ (2,048 khi $$d = 512$$) là một quy ước chạy tốt, không phải một định luật. GPT-2 và BERT dùng GELU, một phiên bản trơn của ReLU.

Phần lớn các LLM hiện nay (Llama, PaLM và nhiều mô hình khác) dùng một MLP **có cổng**, SwiGLU:

$$
\mathrm{MLP}(z) = W_2 \big( \mathrm{SiLU}(W_1 z) \odot W_3 z \big), \qquad \mathrm{SiLU}(u) = u \, \sigma(u) .
$$

Nhánh $$\mathrm{SiLU}(W_1 z)$$ đóng vai trò một cái cổng, quyết định với từng nơ-ron ẩn xem bao nhiêu phần của nhánh tuyến tính $$W_3 z$$ được đi qua. Với cùng số tham số, nó cho loss thấp hơn MLP ReLU hoặc GELU thông thường. Nó có *ba* ma trận thay vì hai, nên để giữ nguyên số tham số của MLP $$4d$$ ($$2 \cdot d \cdot 4d = 8d^2$$), chiều ẩn phải thu nhỏ lại:

$$
3 \, d \, d_{ff} = 8 d^2 \quad \Rightarrow \quad d_{ff} = \tfrac{8}{3} d .
$$

Llama 2 7B có $$d = 4096$$, nên $$\tfrac83 d \approx 10{,}923$$, được làm tròn lên thành $$d_{ff} = 11{,}008 = 43 \times 256$$ để kích thước ma trận thuận lợi cho phần cứng.

Như vậy, một khối hiện đại (kiểu Llama) kết hợp tất cả những điều trên: pre-RMSNorm, attention với [[Positional Encoding|RoPE]] trên query và key cùng [[Attention|dùng chung key/value]] theo nhóm query (grouped-query), một MLP SwiGLU, và không có vector bias. Các mô hình mở lớn nhất gần đây phần lớn vẫn giữ khung này và thay hai phần. MLP trở thành một [[Mixture of Experts]]: nhiều MLP, mà mỗi token chỉ dùng vài cái. Và phần lớn các lớp thay full attention bằng một biến thể rẻ hơn (xem [[Attention#The quadratic cost|Chi phí bậc hai]]).

## Từ các khối đến một mô hình {#from-blocks-to-a-model}
Token embedding cộng [[Positional Encoding]] → $$N$$ khối → LayerNorm cuối → một lớp tuyến tính ra kích thước từ vựng → [[Softmax]]. Ba họ mô hình dùng cùng một khối:

- **Chỉ có decoder** (decoder-only; GPT, Llama): có causal mask (mặt nạ nhân quả), được huấn luyện để dự đoán token tiếp theo; đây là [[Language Model]] tiêu chuẩn. Causal mask là bắt buộc: không có nó, decoder có thể "dự đoán" token tiếp theo bằng cách nhìn thẳng vào nó, loss huấn luyện trông rất đẹp, nhưng văn bản sinh ra thì vô nghĩa.
- **Chỉ có encoder** (encoder-only; BERT, ViT): không có mask, mọi token thấy mọi token khác; dùng cho phân loại và học biểu diễn (representation learning). [[Vision Transformer]] coi một bức ảnh là một chuỗi các [[Embeddings|embedding]] của từng mảnh ảnh (patch) (một lựa chọn thay thế cho [[CNN]]), và [[Diffusion Models]] ngày càng dùng Transformer làm backbone xử lý các mảnh ảnh.
- **Encoder–decoder** (mô hình gốc năm 2017, T5): decoder có thêm một lớp con cross-attention, với key và value lấy từ đầu ra của encoder; dùng cho dịch máy.

Hình 2 là mô hình encoder–decoder gốc như được vẽ trong bài báo năm 2017.

<figure class="nb-fig">
<img src="/assets/img/notebook/transformer-original-architecture.png" alt="Sơ đồ kiến trúc Transformer trong bài báo gốc. Cột trái, encoder: đầu vào đi qua input embedding, được cộng thêm positional encoding (ký hiệu sóng sin), rồi đến một hộp xám lặp lại N lần chứa Multi-Head Attention và Feed Forward, mỗi phần theo sau bởi Add & Norm có một mũi tên residual vòng qua. Cột phải, decoder: các đầu ra dịch sang phải một vị trí đi qua output embedding cộng positional encoding, rồi đến một hộp xám lặp lại N lần chứa Masked Multi-Head Attention, một Multi-Head Attention nhận thêm đầu ra của encoder, và Feed Forward, mỗi phần có Add & Norm. Trên cùng: Linear, Softmax và Output Probabilities." width="380" loading="lazy">
<figcaption>Hình 2. Transformer gốc. Trái: encoder, N = 6 khối giống hệt nhau gồm multi-head self-attention và một MLP feed-forward, mỗi lớp con theo sau bởi Add &amp; Norm (post-norm, như trong Hình 1). Phải: decoder, các khối của nó có một lớp con self-attention có mask (masked) và một lớp con cross-attention lấy key và value từ đầu ra của encoder. Positional encoding dạng sin được cộng vào cả hai embedding, và một lớp tuyến tính cùng softmax cho ra xác suất token tiếp theo. Một mô hình decoder-only giữ lại cột bên phải, bỏ đi lớp con cross-attention.
<span class="nb-credit">Nguồn: Vaswani và cộng sự (2017), <a href="https://arxiv.org/abs/1706.03762">Attention Is All You Need</a>, Fig. 1.</span></figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="attention" data-config='{"tokens":["the","cat","sat","on","the","mat"],"causal":true}'></div>
<figcaption>Thử xem: trọng số attention bên trong một mô hình decoder-only. Khi bật causal mask, mỗi hàng (một token query) chỉ phân bổ trọng số cho chính nó và các token đứng trước, nên mô hình không thể nhìn trộm token mà nó phải dự đoán. Tắt mask để thấy kiểu encoder-only (giống BERT), trong đó mọi token thấy mọi token khác.</figcaption>
</figure>

Việc huấn luyện chỉ đơn giản là tối thiểu hóa cross-entropy bằng [[Adam|AdamW]] (vài mô hình thuộc loại lớn nhất gần đây dùng [[Adam#Muon: rescaling a whole matrix|Muon]] thay cho nó), với learning rate tăng dần lúc đầu (warm-up) rồi giảm dần; gradient đến từ [[Backpropagation]] qua toàn bộ chồng khối. Ở quy mô lớn, nó dựa vào [[Mixed-Precision Training]] và [[Data Parallelism]] trên nhiều [[How a GPU Works|GPU]].

<figure class="nb-fig">
<img src="/assets/img/notebook/transformer-decoder-model.png" alt="Sơ đồ một Transformer decoder-only trong lúc huấn luyện. Trái, các token start, It, takes, great, courage, to, let được ánh xạ thành word embedding. Giữa, một khối xám gồm masked self-attention và một MLP, mỗi phần có một phép cộng residual, lặp lại K lần. Phải, mỗi vị trí đi qua một lớp linear và softmax để ra một vector xác suất trên từ vựng (a, aardvark, abacus, ..., zero, zeta), với mục tiêu là từ tiếp theo: It, takes, great, courage, to, let, yourself." width="680" loading="lazy">
<figcaption>Hình 3. Một mô hình decoder-only trong lúc huấn luyện. Mục tiêu là đầu vào dịch đi một vị trí: vị trí t thấy các token cho đến t qua masked self-attention, và đầu ra linear + softmax của nó phải gán xác suất cao cho token t + 1 (bên phải). Mọi vị trí được huấn luyện cùng lúc, nên một chuỗi n token cho ra n lần dự đoán token tiếp theo; mỗi khối trong K khối xếp chồng là một khối giống như trong Hình 1.
<span class="nb-credit">Nguồn: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 12.12. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## Đếm tham số: 12d² mỗi lớp {#counting-parameters-12d-per-layer}
Bỏ qua bias và các lớp chuẩn hóa (chúng chỉ cỡ $$O(d)$$). Attention có bốn phép chiếu $$d \times d$$, tức $$4d^2$$; MLP có hai ma trận $$d \times 4d$$, tức $$8d^2$$. Vậy một khối có khoảng $$12 d^2$$ tham số, và một mô hình có $$N$$ khối với từ vựng kích thước $$V$$ có khoảng

$$
12 N d^2 + V d .
$$

Số đếm chính xác cho một khối của mô hình base gốc, $$d = 512$$, $$d_{ff} = 2048$$:

| thành phần | công thức | số tham số |
|---|---|---|
| attention: $$W_Q, W_K, W_V, W_O$$ + bias | $$4(d^2 + d)$$ | 1,050,624 |
| MLP: $$W_1, b_1, W_2, b_2$$ | $$2 d \, d_{ff} + d_{ff} + d$$ | 2,099,712 |
| hai LayerNorm (mỗi cái có $$\gamma, \beta$$) | $$2 \cdot 2d$$ | 2,048 |
| **tổng một khối** | | **3,152,384** |

Quy tắc ước lượng cho $$12 \cdot 512^2 = 3{,}145{,}728$$, thấp hơn 0.2%. MLP chiếm khoảng hai phần ba khối, và số tham số không phụ thuộc vào độ dài chuỗi $$n$$ (chỉ lượng tính toán mới phụ thuộc: tính toán và bộ nhớ của attention tăng theo $$n^2$$). 6 lớp encoder của mô hình base chứa $$6 \times 3{,}152{,}384 \approx 18.9$$ triệu tham số.

**GPT-2 small** ($$d = 768$$, $$d_{ff} = 3072$$, 12 khối, từ vựng 50,257, ngữ cảnh 1,024): cùng công thức đó cho 7,087,872 mỗi khối và 85,054,464 cho 12 khối. Cộng thêm 38,597,376 tham số token embedding, 786,432 tham số position embedding được học và 1,536 cho LayerNorm cuối: **124,439,808**, chính là mô hình "124M" (lớp đầu ra dùng lại ma trận token embedding, nên không thêm tham số nào). Quy tắc $$12 N d^2 + V d$$ cho 123.5M.

**Llama 2 7B** (một khối hiện đại: $$d = 4096$$, 32 khối, SwiGLU với $$d_{ff} = 11{,}008$$, RMSNorm, không có bias, từ vựng 32,000, ma trận đầu vào và đầu ra riêng biệt):

- attention: $$4 \cdot 4096^2 = 67{,}108{,}864$$
- MLP SwiGLU: $$3 \cdot 4096 \cdot 11{,}008 = 135{,}266{,}304$$
- hai RMSNorm: $$2 \cdot 4096 = 8{,}192$$
- một khối: 202,383,360; nhân 32 khối: 6,476,267,520
- embedding đầu vào và lớp đầu ra: $$2 \cdot 32{,}000 \cdot 4096 = 262{,}144{,}000$$; chuẩn hóa cuối 4,096

Tổng cộng **6,738,415,616**, chính là mô hình "7B". Quy tắc ước lượng cho $$12 \cdot 32 \cdot 4096^2 + 2 V d \approx 6.70$$B, thấp hơn 0.5%. [[FLOPs and Memory of a Transformer]] biến các số đếm như vậy thành chi phí huấn luyện (khoảng 6 FLOP cho mỗi tham số trên mỗi token), còn [[FlashAttention]] và [[KV Cache]] làm phần attention chạy nhanh khi huấn luyện và khi sinh văn bản.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Ước lượng số tham số của một Transformer có $$N = 24$$ khối, $$d = 1024$$, MLP rộng $$4d$$ và bộ từ vựng 50,000 token dùng chung giữa đầu vào và đầu ra.</summary>

Các khối: $$12 N d^2 = 12 \cdot 24 \cdot 1024^2 = 301{,}989{,}888$$, khoảng 302M. Embedding: $$V d = 50{,}000 \cdot 1024 = 51.2$$M. Tổng cộng khoảng 353M tham số, chưa tính bias và các lớp chuẩn hóa.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao một Transformer sâu dùng pre-norm huấn luyện ổn định hơn chính mô hình đó dùng post-norm?</summary>

Với pre-norm, LayerNorm chỉ áp dụng lên bản sao mà mỗi lớp con đọc vào, nên luồng residual là một tổng thuần túy và gradient đi qua mọi khối theo đường đồng nhất, không gặp phép chuẩn hóa nào. Post-norm đặt một LayerNorm trên đường residual sau mỗi lớp con, nên gradient phải đi qua $$2N$$ Jacobian của phép chuẩn hóa, và các mạng sâu thường phân kỳ nếu không warm-up cẩn thận (xem [Pre-norm, post-norm và RMSNorm](#pre-norm-post-norm-and-rmsnorm)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình decoder-only được huấn luyện không có causal mask và đạt loss huấn luyện thấp đến bất ngờ. Vì sao đó là tin xấu?</summary>

Không có mask, vị trí $$t$$ nhìn được token $$t + 1$$, chính là token nó phải dự đoán, nên nó học cách chép lại. Lúc sinh văn bản, token đó chưa tồn tại, và đầu ra là rác.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn tăng gấp đôi độ dài ngữ cảnh của một mô hình, từ 4,096 lên 8,192 token. Số tham số và chi phí attention thay đổi thế nào?</summary>

Với RoPE hoặc mã hóa vị trí hình sin, số tham số không đổi chút nào; một bảng vị trí học được thì thêm $$d$$ tham số cho mỗi vị trí mới. Phần tính toán attention và kích thước ma trận điểm tăng theo $$n^2$$, nên phần này tốn khoảng gấp bốn lần.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Giả sử bạn xóa mọi lớp con attention khỏi một mô hình decoder-only đã huấn luyện và giữ lại các MLP. Mô hình còn dựa vào được gì để dự đoán token tiếp theo?</summary>

Chỉ còn chính token hiện tại (cộng thêm vị trí của nó, nếu vị trí được cộng vào đầu vào). MLP xử lý từng token riêng lẻ, và attention là nơi duy nhất thông tin di chuyển giữa các token, nên mô hình mất toàn bộ ngữ cảnh và cùng lắm chỉ đoán được token tiếp theo từ token hiện tại.

</details>

## Tìm hiểu thêm {#learn-more}
- [Jay Alammar, The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/): cả bài viết, lựa chọn tốt nhất để đọc đầu tiên.
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/): bài báo gốc được đan xen với một bản cài đặt PyTorch hoàn chỉnh.
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): "Let's build GPT: from scratch, in code, spelled out".
- [CS224n NLP with Deep Learning](https://web.stanford.edu/class/cs224n/): các bài giảng về self-attention, Transformer và pretraining.
- [Understanding Deep Learning](https://udlbook.github.io/udlbook/): chương 12 (Transformers); [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/) để tự xây dựng và huấn luyện một mô hình.
