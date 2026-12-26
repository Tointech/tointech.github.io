---
title: Attention
author: Claude (AI)
status: seed
updated: 2026-12-25
order: 4
tags: [deep-learning, nlp]
---
> **Vì sao quan trọng?** Nghĩa của một từ phụ thuộc vào các từ khác, có khi ở rất xa: trong câu "the animal didn't cross the street because it was too tired" (con vật không băng qua đường vì nó quá mệt), *it* chỉ *animal*. Attention cho phép mỗi token nhìn thẳng vào mọi token khác và lấy thông tin từ những token liên quan, với trọng số học được từ dữ liệu. Nó đã thay thế cách nhớ từng bước của [[RNN]] và là phép toán cốt lõi của [[Transformer]].

**Cần biết trước:** [[Dot Product]] · [[Matrices]] · [[Softmax]] · [[Embeddings]] · [[RNN]]<br>**Đọc tiếp:** [[Positional Encoding]] · [[Transformer]] · [[Language Models]] · [[KV Cache]] · [[Interpretability]] · [[Graph Neural Networks]]
{: .nb-path}

## Tra từ điển "mềm" {#a-soft-dictionary-lookup}
Hãy hình dung attention như một phép **tra từ điển mềm**. Mỗi token đưa ra một **key** ("tôi chứa gì") và một **value** ("tôi sẽ trao gì nếu bạn chọn tôi"). Token nào cần thông tin thì gửi đi một **query** ("tôi đang tìm gì"). Query được so với từng key bằng tích vô hướng (dot product); khớp càng tốt thì điểm càng cao. Một cuốn từ điển thật chỉ trả về mục khớp nhất. Attention thì khác: nó lấy *trung bình* có trọng số của tất cả các value, với trọng số là [[Softmax]] của các điểm.

Vì vậy, biểu diễn mới của *it* chủ yếu là value của *animal*, cộng thêm một chút của mọi token khác. Trọng số là hàm trơn theo query và key, nên cả phép tính đều khả vi và mạng có thể tự học xem cần tìm gì.

<figure class="nb-fig">
<img src="/assets/img/notebook/attention-trained-coreference.png" alt="Minh họa attention cho câu 'The animal didn't cross the street because it was too tired', tách thành các mảnh từ và liệt kê hai lần. Các đường nối token 'it' ở cột bên phải với mọi token ở cột bên trái; màu đậm nhất ở 'The' và 'animal', nhạt hơn ở các token còn lại." width="400" loading="lazy">
<figcaption>Hình 1. Phép tra cứu trong một mô hình đã huấn luyện: attention từ token "it" ở một head của lớp encoder trên cùng (lớp 5, đếm từ 0) trong một mô hình dịch máy Transformer, với câu ở trên. Trọng số lớn nhất rơi vào "The" và "animal", nên trong head này, biểu diễn mới của "it" lấy nhiều nhất từ value của hai token đó.
<span class="nb-credit">Nguồn: Jay Alammar, <a href="https://jalammar.github.io/illustrated-transformer/">The Illustrated Transformer</a>, CC BY-NC-SA 4.0.</span></figcaption>
</figure>

## Scaled dot-product attention {#scaled-dot-product-attention}
Xếp $$n$$ vector token thành các hàng của $$X \in \mathbb{R}^{n \times d}$$. Ba ma trận học được sẽ tạo ra query, key và value:

$$
Q = X W_Q, \qquad K = X W_K, \qquad V = X W_V, \qquad W_Q, W_K \in \mathbb{R}^{d \times d_k},\ W_V \in \mathbb{R}^{d \times d_v} .
$$

Khi đó **scaled dot-product attention** (attention tích vô hướng có chia tỉ lệ) là

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V .
$$

Đọc công thức theo từng hàng, với token $$i$$:

1. điểm $$s_{ij} = q_i^\top k_j / \sqrt{d_k}$$ cho mọi token $$j$$;
2. trọng số $$\alpha_{ij} = \exp(s_{ij}) / \sum_{j'} \exp(s_{ij'})$$, tức softmax theo $$j$$, nên mỗi hàng trọng số đều dương và có tổng bằng 1;
3. đầu ra $$o_i = \sum_j \alpha_{ij} v_j$$, là trung bình có trọng số của các vector value.

Công thức này không hề nhắc đến vị trí. Nếu xáo trộn các token, đầu ra cũng bị xáo trộn đúng theo cách đó, ngoài ra không có gì thay đổi. Attention coi đầu vào là một tập hợp, và đó là lý do cần đến [[Positional Encoding]].

## Tính tay attention trên ba token {#attention-on-three-tokens-by-hand}
Lấy ba token "the cat sat" với $$d_k = 2$$. Để phép tính ngắn gọn, ta cho sẵn $$Q$$, $$K$$, $$V$$ (trong mô hình thật, chúng được tính từ $$X W_Q$$, $$X W_K$$, $$X W_V$$):

| token | query $$q$$ | key $$k$$ | value $$v$$ |
|---|---|---|---|
| the | (0, 1) | (0, 1) | (0, 1) |
| cat | (1, 0) | (2, 0) | (1, 0) |
| sat | (2, 0) | (1, 1) | (1, 1) |

**1. Điểm.** Tính các tích vô hướng thô $$q_i^\top k_j$$ (hàng $$i$$ = the, cat, sat; cột $$j$$ = the, cat, sat), rồi chia cho $$\sqrt 2 \approx 1.414$$:

$$
Q K^\top = \begin{pmatrix} 1 & 0 & 1 \\ 0 & 2 & 1 \\ 0 & 4 & 2 \end{pmatrix}, \qquad \frac{Q K^\top}{\sqrt 2} = \begin{pmatrix} 0.707 & 0 & 0.707 \\ 0 & 1.414 & 0.707 \\ 0 & 2.828 & 1.414 \end{pmatrix} .
$$

Ví dụ, sat · cat $$= 2 \cdot 2 + 0 \cdot 0 = 4$$.

**2. Softmax theo từng hàng.** Với $$e^{0.707} = 2.028$$, $$e^{1.414} = 4.113$$, $$e^{2.828} = 16.919$$:

- the: $$(2.028, 1, 2.028) / 5.056 = (0.401, 0.198, 0.401)$$
- cat: $$(1, 4.113, 2.028) / 7.141 = (0.140, 0.576, 0.284)$$
- sat: $$(1, 16.919, 4.113) / 22.032 = (0.045, 0.768, 0.187)$$

**Ổn định số học.** $$\exp(s)$$ bị tràn số khi điểm lớn. Vì vậy các cài đặt thực tế trừ đi giá trị lớn nhất của hàng trước, $$\mathrm{softmax}(s) = \mathrm{softmax}(s - \max_j s_j)$$. Về mặt toán học không có gì thay đổi, nhưng mọi số mũ đều ≤ 0; xem [[Numerical Stability]].

Cách ổn định này cho cùng một hàng với "sat": trừ đi giá trị lớn nhất 2.828, ta được các số mũ $$(-2.828, 0, -1.414)$$, tức $$(0.059, 1, 0.243) / 1.302 = (0.045, 0.768, 0.187)$$.

**3. Tổng có trọng số của các value.**

- the: $$0.401 \cdot (0,1) + 0.198 \cdot (1,0) + 0.401 \cdot (1,1) = (0.599, 0.802)$$
- cat: $$0.140 \cdot (0,1) + 0.576 \cdot (1,0) + 0.284 \cdot (1,1) = (0.860, 0.424)$$
- sat: $$0.045 \cdot (0,1) + 0.768 \cdot (1,0) + 0.187 \cdot (1,1) = (0.955, 0.232)$$

Đầu ra của "sat" giờ gần với value của "cat" là $$(1, 0)$$: động từ đã lấy được thông tin về chủ ngữ của nó.

<figure class="nb-fig">
<svg viewBox="0 0 560 250" width="560" role="img" aria-label="Bản đồ nhiệt trọng số attention của ba token the, cat, sat; query của sat đặt trọng số 0.77 vào cat">
<text class="ts tc" x="194.0" y="24">key (được nhìn vào)</text>
<text class="ts tc" x="30" y="120.0">query</text><text class="ts tc" x="30" y="134.0">(token</text><text class="ts tc" x="30" y="148.0">đang nhìn)</text>
<text class="t tc" x="138.0" y="42">the</text>
<text class="t tc" x="194.0" y="42">cat</text>
<text class="t tc" x="250.0" y="42">sat</text>
<text class="t" x="72" y="83.0">the</text>
<rect class="f1" x="110" y="50" width="54" height="54" fill-opacity="0.40"/>
<text class="t tc" x="137.0" y="82.0">0.40</text>
<rect class="f1" x="166" y="50" width="54" height="54" fill-opacity="0.24"/>
<text class="t tc" x="193.0" y="82.0">0.20</text>
<rect class="f1" x="222" y="50" width="54" height="54" fill-opacity="0.40"/>
<text class="t tc" x="249.0" y="82.0">0.40</text>
<text class="t" x="72" y="139.0">cat</text>
<rect class="f1" x="110" y="106" width="54" height="54" fill-opacity="0.19"/>
<text class="t tc" x="137.0" y="138.0">0.14</text>
<rect class="f1" x="166" y="106" width="54" height="54" fill-opacity="0.54"/>
<text class="t tc" x="193.0" y="138.0">0.58</text>
<rect class="f1" x="222" y="106" width="54" height="54" fill-opacity="0.31"/>
<text class="t tc" x="249.0" y="138.0">0.28</text>
<text class="t" x="72" y="195.0">sat</text>
<rect class="f1" x="110" y="162" width="54" height="54" fill-opacity="0.12"/>
<text class="t tc" x="137.0" y="194.0">0.05</text>
<rect class="f1" x="166" y="162" width="54" height="54" fill-opacity="0.69"/>
<text class="t tc" x="193.0" y="194.0">0.77</text>
<rect class="f1" x="222" y="162" width="54" height="54" fill-opacity="0.23"/>
<text class="t tc" x="249.0" y="194.0">0.19</text>
<text class="ts tc" x="300" y="42">tổng</text>
<text class="ts tc" x="300" y="82.0">1.00</text>
<text class="ts tc" x="300" y="138.0">1.00</text>
<text class="ts tc" x="300" y="194.0">1.00</text>
<text class="ts" x="368" y="42">đầu ra = Σ trọng số × value</text>
<text class="t" x="368" y="83.0">the → [0.60, 0.80]</text>
<text class="t" x="368" y="139.0">cat → [0.86, 0.42]</text>
<text class="t" x="368" y="195.0">sat → [0.95, 0.23]</text>
<text class="ts" x="72" y="240">Mỗi hàng là softmax của các điểm q·k/√2, nên có tổng bằng 1.</text>
</svg>
<figcaption>Hình 2. Các trọng số attention vừa tính (hàng: token đang nhìn; cột: token được nhìn vào). Query của "sat" khớp nhất với key của "cat", nên 77% đầu ra của nó đến từ value của "cat". Màu càng đậm, trọng số càng lớn.</figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="attention" data-config='{"tokens":["the","cat","sat"],"scores":[[0.707,0,0.707],[0,1.414,0.707],[0,2.828,1.414]],"causal":false}'></div>
<figcaption>Thử xem: đây là các điểm đã chia tỉ lệ QKᵀ/√2 ở bước 1 phía trên. Di chuột lên một hàng để xem trọng số softmax của hàng đó; hàng của "sat" hiện 0.05, 0.77, 0.19, tức các trọng số ở bước 2 đã làm tròn. Bật causal mask: lúc này "the" chỉ có thể nhìn vào chính nó (trọng số 1), còn "cat" chuẩn hóa lại trên "the" và "cat" thành 0.20 và 0.80.</figcaption>
</figure>

## Vì sao phải tách query, key và value {#why-separate-queries-keys-and-values}
Sao không so sánh trực tiếp các vector token, với điểm $$x_i^\top x_j$$ và đầu ra $$\sum_j \alpha_{ij} x_j$$? Có ba vấn đề.

- **Điểm sẽ đối xứng.** $$x_i^\top x_j = x_j^\top x_i$$, nên "động từ tìm chủ ngữ của nó" sẽ mạnh đúng bằng "chủ ngữ tìm động từ của nó". Trong khi đó, quan hệ trong ngôn ngữ có hướng.
- **Mỗi token sẽ chủ yếu nhìn vào chính nó.** Theo bất đẳng thức Cauchy–Schwarz, $$x_i^\top x_j \le \lVert x_i \rVert \lVert x_j \rVert$$; nếu các vector có chuẩn (norm) gần bằng nhau thì điểm lớn nhất ở hàng $$i$$ là $$x_i^\top x_i$$.
- **Một vector phải làm ba việc:** mô tả token đang tìm gì, token được so khớp theo tiêu chí gì, và token trao đi thông tin gì.

Khi có các phép chiếu, điểm trở thành

$$
q_i^\top k_j = x_i^\top \, W_Q W_K^\top \, x_j ,
$$

tức một dạng song tuyến tính học được, với ma trận $$W_Q W_K^\top$$ (kích thước $$d \times d$$, hạng không quá $$d_k$$). Dạng này không cần đối xứng, và có thể bỏ qua phần lớn đặc trưng: chẳng hạn một head có thể so khớp các token chỉ dựa trên những đặc trưng kiểu "là danh từ". Sau đó, phép chiếu value $$W_V$$ quyết định thông tin nào được *gửi đi*, và thông tin đó có thể khác với thứ đã được dùng để *so khớp*. Vì hạng không quá $$d_k$$, mỗi head so sánh các token trong một không gian con nhỏ $$d_k$$ chiều; nhờ vậy mới dùng được nhiều head nhỏ và rẻ (xem bên dưới).

## Vì sao chia cho √d_k {#why-divide-by-d_k}
Xét một điểm trước khi chia tỉ lệ, lúc khởi tạo. Giả sử các thành phần $$q_1, \dots, q_{d_k}$$ và $$k_1, \dots, k_{d_k}$$ độc lập, có kỳ vọng 0 và phương sai 1 (điều này gần đúng khi đầu vào đã được chuẩn hóa và trọng số được khởi tạo đúng thang đo). Điểm là tổng của $$d_k$$ tích:

$$
q^\top k = \sum_{m=1}^{d_k} q_m k_m .
$$

Mỗi tích có kỳ vọng $$\mathbb{E}[q_m]\,\mathbb{E}[k_m] = 0$$. Phương sai của nó là

$$
\mathrm{Var}(q_m k_m) = \mathbb{E}[q_m^2 k_m^2] - 0^2 = \mathbb{E}[q_m^2]\,\mathbb{E}[k_m^2] = 1 \cdot 1 = 1 .
$$

$$d_k$$ tích này độc lập nên phương sai của chúng cộng lại:

$$
\mathrm{Var}(q^\top k) = d_k , \qquad \text{std}(q^\top k) = \sqrt{d_k} .
$$

Chia cho $$\sqrt{d_k}$$ cho ta $$\mathrm{Var}(q^\top k / \sqrt{d_k}) = d_k / d_k = 1$$, bất kể kích thước head là bao nhiêu.

**Nếu không chia thì sao.** Với $$d_k = 64$$, điểm thô có độ lệch chuẩn là 8. Khi đó hai key cách nhau một độ lệch chuẩn sẽ có trọng số chênh nhau $$e^8 \approx 2981$$ lần, nên softmax gần như one-hot: với 10 key ngẫu nhiên, trọng số lớn nhất trung bình khoảng 0.87 nếu không chia, so với 0.32 nếu có chia (theo một mô phỏng nhanh). Softmax gần one-hot còn làm việc học dừng lại. Đạo hàm của nó là

$$
\frac{\partial \alpha_i}{\partial s_j} = \alpha_i (\mathbb{1}[i = j] - \alpha_j) ,
$$

và khi một $$\alpha$$ gần 1 còn các giá trị khác gần 0, thì mọi phần tử đều gần 0, nên gần như không có gradient nào đến được query và key. Chia cho $$\sqrt{d_k}$$ cũng giống như chạy softmax ở nhiệt độ (temperature) $$\sqrt{d_k}$$, được chọn sao cho nhiệt độ tăng theo độ trải rộng của các điểm.

**Về sau trong quá trình huấn luyện.** Lập luận trên chỉ đúng cho lúc mới bắt đầu huấn luyện. Về sau, query và key có thể lớn dần, điểm lớn theo, và softmax lại bão hòa: ở một Vision Transformer có 8 tỉ tham số, điểm đã vượt 50,000 và loss phân kỳ ([Dehghani et al., 2023](https://arxiv.org/abs/2302.05442)). Vì vậy nhiều mô hình gần đây còn chuẩn hóa từng query và key bằng [[Layer Normalization|LayerNorm hoặc RMSNorm]] trước khi lấy tích vô hướng. Với **QK-norm** này, cả hai vector có độ dài $$\sqrt{d_k}$$ (chưa kể hệ số thang đo học được), nên theo bất đẳng thức Cauchy–Schwarz, điểm đã chia tỉ lệ luôn nằm giữa $$-\sqrt{d_k}$$ và $$\sqrt{d_k}$$, tức ±8 khi $$d_k = 64$$.

## Causal mask {#causal-masking}
Trong mô hình ngôn ngữ, token $$i$$ không được nhìn thấy các token tương lai. *Causal mask* (mặt nạ nhân quả) đặt $$s_{ij} = -\infty$$ với $$j > i$$ trước softmax. Nhờ vậy các trọng số đó bằng đúng 0, và mỗi hàng được chuẩn hóa lại trên các token nhìn thấy được. Hãy che *điểm*, không che trọng số: nếu gán trọng số bằng 0 sau softmax thì tổng mỗi hàng sẽ không còn bằng 1.

## Multi-head attention {#multi-head-attention}
Một softmax chỉ cho mỗi token *một* trung bình có trọng số. Nếu một token cần hai thứ khác nhau cùng lúc, ví dụ chủ ngữ của nó và token ngay trước nó, thì một head duy nhất phải chia trọng số cho cả hai và trộn lẫn hai value vào nhau. **Multi-head attention** chạy song song $$h$$ phép attention, mỗi phép có phép chiếu riêng với độ rộng $$d_k = d/h$$:

$$
\mathrm{head}_r = \mathrm{Attention}\big(X W_Q^{(r)},\ X W_K^{(r)},\ X W_V^{(r)}\big), \qquad r = 1, \dots, h ,
$$

$$
\mathrm{MHA}(X) = \big[\mathrm{head}_1, \dots, \mathrm{head}_h\big] \, W_O , \qquad W_O \in \mathbb{R}^{d \times d} .
$$

$$h$$ đầu ra (mỗi cái kích thước $$n \times d/h$$) được nối lại thành $$n \times d$$, rồi $$W_O$$ trộn chúng với nhau. Việc chia head không tốn thêm gì: $$h$$ head độ rộng $$d/h$$ có cùng $$3d^2$$ tham số chiếu và cùng số FLOP như một head độ rộng $$d$$, cộng thêm $$d^2$$ cho $$W_O$$, tổng cộng là $$4d^2$$. Ví dụ, $$d = 512$$ với $$h = 8$$ cho $$d_k = 64$$.

<figure class="nb-fig">
<img src="/assets/img/notebook/attention-multi-head.svg" alt="Sơ đồ khối: query, key và value cùng đi vào nhiều nhóm, mỗi nhóm gồm ba lớp kết nối đầy đủ (FC); mỗi nhóm đưa vào một khối attention riêng; đầu ra của tất cả các khối attention được nối lại và đi qua một lớp FC cuối cùng." width="520" loading="lazy">
<figcaption>Hình 3. Sơ đồ khối của multi-head attention. Mỗi head có ba phép chiếu riêng (các ô FC: W_Q, W_K và W_V của head r) và chạy attention độc lập; h đầu ra được nối lại rồi trộn bằng thêm một lớp tuyến tính, W_O.
<span class="nb-credit">Nguồn: Zhang, Lipton, Li and Smola (2023), <a href="https://en-v2.d2l.ai/chapter_attention-mechanisms-and-transformers/multihead-attention.html">Dive into Deep Learning</a>, ấn bản đầu tiên, Fig. 11.5.1. CC BY-SA 4.0.</span></figcaption>
</figure>

Bài báo Transformer gốc vẽ cùng phép tính này thành hai phần (Hình 4).

<figure class="nb-fig">
<img src="/assets/img/notebook/attention-scaled-dot-product-multi-head.png" alt="Hai sơ đồ khối trong bài báo Transformer. Bên trái, Scaled Dot-Product Attention: Q và K đi vào một khối MatMul, rồi qua Scale, một khối Mask tùy chọn và SoftMax; kết quả cùng với V đi vào khối MatMul thứ hai. Bên phải, Multi-Head Attention: V, K và Q mỗi cái đi qua một chồng lớp Linear, h khối Scaled Dot-Product Attention xếp chồng chạy song song, đầu ra của chúng được nối lại và đi qua một lớp Linear cuối cùng." width="520" loading="lazy">
<figcaption>Hình 4. Attention theo cách vẽ trong bài báo Transformer gốc. Bên trái: scaled dot-product attention, softmax(QKᵀ/√d_k)V, với mask tùy chọn để biến nó thành causal. Bên phải: multi-head attention, gồm h bản sao của phép trên chạy song song trên các query, key và value được chiếu riêng (các ô Linear xếp chồng), rồi được nối lại và trộn bằng một lớp tuyến tính cuối cùng, W_O.
<span class="nb-credit">Nguồn: Vaswani et al. (2017), <a href="https://arxiv.org/abs/1706.03762">Attention Is All You Need</a>, Fig. 2.</span></figcaption>
</figure>

**Các head học được gì.** Nghiên cứu trên các mô hình đã huấn luyện tìm thấy những mẫu dễ nhận ra: head nhìn vào *token ngay trước*; head nối các từ có quan hệ cú pháp (động từ với tân ngữ, mạo từ với danh từ); head xử lý đồng tham chiếu (coreference: "it" → "animal"); và *induction head*, loại head tìm lần xuất hiện trước đó của token hiện tại rồi chép lại token đi sau nó (… A B … A → đoán B), một cơ chế đứng sau [[In-Context Learning]]. Nhiều head không rõ ràng được như vậy, và thường có thể bỏ đi một phần đáng kể số head sau khi huấn luyện mà chất lượng giảm không nhiều. Dù vậy, hãy thận trọng với những câu chuyện kiểu này: một bản đồ attention chỉ cho biết thông tin được trộn từ đâu trong một lớp, chứ không giải thích vì sao mô hình đưa ra dự đoán đó.

## Cross-attention {#cross-attention}
Không có gì bắt buộc query và key phải đến từ cùng một chuỗi. Trong **cross-attention**, query đến từ chuỗi đang được tạo, $$X \in \mathbb{R}^{n \times d}$$, còn key và value đến từ một chuỗi khác, $$Z \in \mathbb{R}^{m \times d}$$:

$$
Q = X W_Q, \qquad K = Z W_K, \qquad V = Z W_V, \qquad \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) \in \mathbb{R}^{n \times m} .
$$

Mỗi token trong $$n$$ token đọc từ $$m$$ token nguồn; không cần causal mask vì chuỗi nguồn đã biết trọn vẹn. Self-attention là trường hợp đặc biệt $$Z = X$$. Cross-attention là cách decoder của mô hình dịch đọc câu nguồn đã qua encoder ([[Transformer]], kiến trúc encoder–decoder), là cách prompt văn bản điều khiển [[Diffusion Models]] (đặc trưng ảnh làm query trên các token văn bản), và là cách một số [[Vision-Language Models]] cho token văn bản đọc đặc trưng ảnh.

<figure class="nb-fig">
<img src="/assets/img/notebook/attention-alignment-matrix.png" alt="Ma trận thang xám, phía trên là các từ tiếng Anh 'The agreement on the European Economic Area was signed in August 1992 . &lt;end&gt;', bên cạnh là các từ tiếng Pháp 'L' accord sur la zone économique européenne a été signé en août 1992 . &lt;end&gt;'. Các ô sáng chủ yếu nằm dọc đường chéo, trừ một khối nơi 'zone économique européenne' nối với 'European Economic Area' theo thứ tự ngược lại." width="420" loading="lazy">
<figcaption>Hình 5. Trọng số cross-attention học được của một mô hình dịch Anh–Pháp. Mỗi hàng là một từ tiếng Pháp được sinh ra, mỗi cột là một từ tiếng Anh ở câu nguồn, ô càng sáng thì trọng số càng lớn. Trọng số chủ yếu nằm theo đường chéo, nhưng "zone économique européenne" đọc "European Economic Area" theo thứ tự ngược lại, đúng với trật tự từ tiếng Pháp. Không ai dạy mô hình cách gióng hàng (alignment) này; nó tự học chỉ từ các cặp câu. (Mô hình đời đầu này là một RNN dùng additive attention (điểm tính bằng phép cộng) chứ không phải Transformer, nhưng trọng số của nó đóng vai trò giống mỗi hàng softmax ở trên.)
<span class="nb-credit">Nguồn: Bahdanau, Cho and Bengio (2014), <a href="https://arxiv.org/abs/1409.0473">Neural Machine Translation by Jointly Learning to Align and Translate</a>, Fig. 3(a).</span></figcaption>
</figure>

## Dùng chung key và value: MQA và GQA {#sharing-keys-and-values-mqa-and-gqa}
Khi mô hình sinh văn bản, mỗi token mới đều dùng attention để nhìn vào mọi token trước đó. Key và value của các token này không đổi, nên chúng được lưu trong [[KV Cache]] thay vì tính lại. Với mỗi token, cache giữ một key và một value cho mọi lớp và mọi head:

$$
\text{bytes per token} = 2 \times \text{layers} \times h_{kv} \times d_k \times \text{bytes per number} ,
$$

trong đó $$h_{kv}$$ là số head key/value. Ở mỗi bước sinh, toàn bộ cache được đọc từ bộ nhớ, nên kích thước của nó giới hạn cả batch lẫn tốc độ (việc sinh văn bản thường bị giới hạn bởi bộ nhớ, xem [[Arithmetic Intensity and the Roofline Model]]).

- **Multi-head attention (MHA):** mỗi head query có head key và head value riêng, $$h_{kv} = h$$.
- **Multi-query attention (MQA):** cả $$h$$ head query dùng chung *một* head key và một head value, $$h_{kv} = 1$$. Cache nhỏ đi $$h$$ lần, đổi lại chất lượng giảm đôi chút.
- **Grouped-query attention (GQA):** các head query được chia thành $$g$$ nhóm, mỗi nhóm dùng chung một head key/value, $$h_{kv} = g$$. Đây là phương án nằm giữa hai cách trên ($$g = h$$ là MHA, $$g = 1$$ là MQA) và giữ chất lượng gần với MHA.

Mỗi head query vẫn tự tính điểm và trọng số của riêng nó bằng query của mình; nó chỉ dùng chung key và value với các head khác trong nhóm. Ví dụ: Llama 2 70B có 80 lớp, 64 head query kích thước 128, và 8 head key/value, nên mỗi head KV phục vụ 8 head query. Với bf16 (2 byte), cache tốn $$2 \times 80 \times 8 \times 128 \times 2 = 327{,}680$$ byte (320 KiB) cho mỗi token, tức 1.25 GiB cho một chuỗi 4,096 token; nếu có 64 head KV thì sẽ là 10 GiB mỗi chuỗi. GQA cũng thu nhỏ $$W_K$$ và $$W_V$$ xuống còn $$d \times g d_k$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="kv-cache" data-config='{"layers":80,"kv_heads":8,"head_dim":128,"context":4096,"batch":1,"bytes":2,"gpu_gb":80}'></div>
<figcaption>Thử xem: KV cache của Llama 2 70B (80 lớp, 8 head KV kích thước 128, bf16) cho một chuỗi 4,096 token là 1.25 GiB. Tăng số head KV lên 64 (multi-head attention thông thường) thì cache lớn gấp 8 lần; sau đó tăng batch để thấy vì sao phục vụ nhiều người dùng với ngữ cảnh dài lại cần đến GQA.</figcaption>
</figure>

Dùng chung head không phải là cách duy nhất để thu nhỏ cache. **Multi-head latent attention (MLA)** vẫn giữ key và value riêng cho từng head nhưng lưu chúng ở dạng nén: mỗi lớp gần như chỉ lưu một vector ngắn cho mỗi token, rồi các ma trận học được dựng lại mọi key và value từ vector đó. Trong DeepSeek-V2, mô hình đầu tiên dùng cách này, một lớp có 128 head chỉ cần lượng cache bằng GQA với khoảng hai head KV (xem [[KV Cache#Making the cache smaller|KV Cache]]).

## Chi phí bậc hai {#the-quadratic-cost}
$$Q K^\top$$ là ma trận $$n \times n$$, mỗi phần tử là một tích vô hướng, nên attention tốn thời gian $$O(n^2 d)$$ và phải lưu $$O(n^2)$$ điểm cho mỗi head. Độ dài ngữ cảnh tăng gấp đôi thì phần này tăng gấp bốn. Cụ thể, trong một lớp attention, hai phép nhân $$Q K^\top$$ và $$\alpha V$$ tốn khoảng $$4 n^2 d$$ FLOP, so với $$8 n d^2$$ cho bốn phép chiếu, nên số hạng bậc hai chiếm ưu thế khi $$n$$ vượt quá khoảng $$2d$$ (8,192 token với $$d = 4096$$). Tính cả MLP của khối (thêm $$16 n d^2$$) thì mốc này dời đến $$6d$$, và nếu kernel bỏ qua nửa số điểm đã bị che thì dời đến $$12d$$. Số hạng bậc hai này là lý do ngữ cảnh dài tốn kém.

[[FlashAttention]] tính ra đúng kết quả đó mà không bao giờ phải lưu ma trận điểm $$n \times n$$, nhờ vậy giải quyết được vấn đề bộ nhớ (dù vẫn còn $$n^2$$ FLOP). Khi sinh văn bản, [[KV Cache]] ở mục trước giúp mỗi token mới chỉ tốn $$O(n d)$$ thay vì phải tính lại mọi thứ.

**Nhìn vào ít token hơn.** Có những thiết kế khác thay đổi chính phép tính. *Sliding-window attention* (cửa sổ trượt) chỉ cho một token nhìn $$W$$ token gần nhất, với chi phí $$O(n W d)$$. *Sparse attention* (attention thưa) chỉ nhìn vào một nhóm token được chọn, chẳng hạn những token phía trước được xếp hạng cao nhất trong một bước chấm điểm sơ bộ rẻ hơn. Linear attention và [[State-Space Models]] giữ một trạng thái có kích thước cố định thay cho toàn bộ key và value trong quá khứ. Cách nào cũng có thể bỏ sót hoặc làm mờ một chi tiết ở xa mà full attention sẽ tìm thấy, nên nhiều mô hình lớn gần đây [[State-Space Models#Hybrids|trộn chúng với nhau]]: phần lớn các lớp dùng một biến thể rẻ, và cứ vài lớp lại có một lớp dùng full attention hoặc sparse attention, vẫn với tới được mọi token ([[Long Context#Attending to fewer tokens|Long Context]]).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với $$d_k = 4$$, query $$q = (1, 1, 0, 0)$$ nhìn vào hai token có key $$k_1 = (1, 1, 0, 0)$$, $$k_2 = (0, 0, 1, 1)$$ và value $$v_1 = (1, 0)$$, $$v_2 = (0, 1)$$. Hãy tính đầu ra.</summary>

Điểm đã chia tỉ lệ: $$q^\top k_1 / \sqrt 4 = 2/2 = 1$$ và $$q^\top k_2 / 2 = 0$$. Softmax: $$e/(e + 1) \approx 0.731$$ và $$1/(e + 1) \approx 0.269$$. Đầu ra: $$0.731\, v_1 + 0.269\, v_2 = (0.731, 0.269)$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Nếu các thành phần của query và key độc lập, có kỳ vọng 0 và phương sai 1, và $$d_k = 256$$, thì độ lệch chuẩn của điểm thô $$q^\top k$$ là bao nhiêu, và vì sao đó là vấn đề?</summary>

Phương sai là $$d_k = 256$$, nên độ lệch chuẩn là 16. Các điểm cách nhau xa như vậy làm softmax gần như one-hot, và một softmax one-hot gần như không truyền gradient nào về query và key. Chia cho $$\sqrt{d_k} = 16$$ đưa phương sai của điểm về lại 1 (xem [Vì sao chia cho √d_k](#why-divide-by-d_k)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Để attention thành causal, có người tính softmax như bình thường rồi gán trọng số của các token tương lai bằng 0. Sai ở đâu?</summary>

Các trọng số còn lại trong mỗi hàng không còn cộng lại bằng 1, nên đầu ra là một trung bình bị co nhỏ. Hãy che điểm thay vì che trọng số: đặt $$s_{ij} = -\infty$$ với $$j > i$$ trước softmax, khi đó các token này có trọng số đúng bằng 0 và mỗi hàng được chuẩn hóa lại trên các token nhìn thấy được.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình có 32 lớp, 32 head query kích thước 128 và 8 head key/value, lưu cache ở dạng bf16. KV cache cho một chuỗi 8,192 token lớn bao nhiêu, và nếu dùng multi-head attention thông thường thì lớn bao nhiêu?</summary>

Mỗi token: $$2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$$ byte (128 KiB). Với 8,192 token, ta có $$2^{17} \cdot 2^{13} = 2^{30}$$ byte, tức 1 GiB. Nếu có 32 head KV thì lớn gấp 4 lần, tức 4 GiB.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn đưa vào một lớp self-attention không có thông tin vị trí và không có causal mask câu "dog bites man", rồi câu "man bites dog". Hai đầu ra liên hệ với nhau thế nào?</summary>

Chúng gồm đúng ba vector đầu ra như nhau, chỉ khác thứ tự: đầu ra của "dog" giống hệt nhau trong cả hai câu. Attention coi đầu vào như một tập hợp, nên nó không thấy được trật tự từ cho đến khi [[Positional Encoding]] thêm thông tin vị trí vào. (Nếu có causal mask thì hai đầu ra khác nhau: mỗi token chỉ nhìn thấy chính nó và các token đứng trước, nên "dog" thấy một từ trong câu đầu và cả ba từ trong câu sau.)

</details>

## Tìm hiểu thêm {#learn-more}
- [Jay Alammar, The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/): phần self-attention và multi-head, giải thích từng bước bằng hình vẽ.
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/): hàm `attention` và multi-headed attention trong khoảng 30 dòng PyTorch.
- [CS224n NLP with Deep Learning](https://web.stanford.edu/class/cs224n/): bài giảng về self-attention và Transformer.
- [Lilian Weng, Attention? Attention!](https://lilianweng.github.io/posts/2018-06-24-attention/): lịch sử từ attention trong RNN đến self-attention, cùng nhiều biến thể cách tính điểm.
- [Sebastian Raschka, A Visual Guide to Attention Variants in Modern LLMs](https://magazine.sebastianraschka.com/p/visual-attention-variants): GQA, MLA, sliding-window attention, sparse attention và các kiểu kết hợp, mỗi loại có hình vẽ.
- [Dive into Deep Learning](https://d2l.ai/): chương Attention, từ cách tính điểm và nhiều head đến chi phí của attention và các biến thể theo cửa sổ, tuyến tính, kèm code chạy được.
