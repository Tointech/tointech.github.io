---
title: Attention
updated: 2027-01-02
order: 4
tags: [deep-learning, nlp]
---
> **Vì sao quan trọng?** Nghĩa của một từ phụ thuộc vào các từ khác, có khi ở rất xa: trong câu "the animal didn't cross the street because it was too tired" (con vật không băng qua đường vì nó quá mệt), *it* chỉ *animal*. Attention cho phép mỗi **token** (một từ hoặc một mẩu của từ) nhìn thẳng vào mọi token khác và lấy thông tin từ những token liên quan. Quá trình huấn luyện quyết định token nào được coi là liên quan. Attention đã thay thế cách nhớ từng bước của [[RNN]] và là phép toán chính của [[Transformer]], loại mạng đứng sau các mô hình ngôn ngữ ngày nay.

**Cần biết trước:** [[Dot Product]] · [[Matrices]] · [[Softmax]] · [[Embeddings]] · [[RNN]]<br>**Đọc tiếp:** [[Positional Encoding]] · [[Transformer]] · [[Language Models]] · [[KV Cache]] · [[Interpretability]] · [[Graph Neural Networks]]
{: .nb-path}

## Tra từ điển "mềm" {#a-soft-dictionary-lookup}
Attention hoạt động giống như tra từ điển, nhưng là một cuốn từ điển "mềm". Mỗi token có ba vector. **Key** cho biết nó chứa gì, **value** là thứ nó trao đi, còn **query** cho biết nó đang tìm gì. Để cập nhật một token, query của nó được so với key của mọi token bằng tích vô hướng. Khớp càng tốt thì điểm càng cao. Một cuốn từ điển thật chỉ trả về mục khớp nhất. Attention thì biến các điểm thành trọng số bằng [[Softmax]] rồi lấy *trung bình* có trọng số của tất cả các value.

Trong câu ở trên, query của *it* cần khớp nhất với key của *animal*. Khi đó vector mới của *it* chủ yếu là value của *animal*, cộng thêm một chút của mọi value khác. Nếu các điểm thay đổi một chút, trọng số cũng chỉ thay đổi một chút. Vì vậy kết quả có gradient, và mạng có thể học bằng [[Backpropagation]] xem nên dùng query, key và value nào.

<figure class="nb-fig">
<img src="/assets/img/notebook/attention-trained-coreference.png" alt="Minh họa attention cho câu 'The animal didn't cross the street because it was too tired', tách thành các mảnh từ và liệt kê hai lần. Các đường nối token 'it' ở cột bên phải với mọi token ở cột bên trái; màu đậm nhất ở 'The' và 'animal', nhạt hơn ở các token còn lại." width="400" loading="lazy">
<figcaption>Hình 1. Phép tra cứu trong một mô hình đã huấn luyện: các trọng số attention của token "it" trong một Transformer được huấn luyện để dịch, với câu ở trên. Một mô hình như vậy tính attention nhiều lần, ở nhiều lớp và trong nhiều bản song song gọi là head. Đây là một head ở lớp cuối trong sáu lớp đọc câu đầu vào. Trọng số lớn nhất rơi vào "The" và "animal", nên trong head này, vector mới của "it" được tạo chủ yếu từ value của hai token đó.
<span class="nb-credit">Nguồn: Jay Alammar, <a href="https://jalammar.github.io/illustrated-transformer/">The Illustrated Transformer</a>, CC BY-NC-SA 4.0.</span></figcaption>
</figure>

## Scaled dot-product attention {#scaled-dot-product-attention}
Lấy một chuỗi gồm $$n$$ token, mỗi token là một vector gồm $$d$$ con số, chẳng hạn [[Embeddings|embedding]] của nó. Viết chúng từ trên xuống thành các hàng của ma trận $$X$$ có $$n$$ hàng và $$d$$ cột. Nhân $$X$$ với ba ma trận học được $$W_Q$$, $$W_K$$ và $$W_V$$ cho ta query, key và value của mọi token cùng lúc:

$$
Q = X W_Q, \qquad K = X W_K, \qquad V = X W_V, \qquad W_Q, W_K \in \mathbb{R}^{d \times d_k},\ W_V \in \mathbb{R}^{d \times d_v} .
$$

Hàng $$i$$ của $$Q$$ là query $$q_i$$ của token $$i$$, tương tự với key $$k_i$$ và value $$v_i$$ của nó. Query và key đều có $$d_k$$ thành phần, vì chúng được so sánh bằng tích vô hướng. Value có $$d_v$$ thành phần.

Khi đó **scaled dot-product attention** (attention tích vô hướng có chia tỉ lệ) là

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V .
$$

Softmax được áp dụng riêng cho từng hàng. Với một token $$i$$, công thức nói rằng:

1. tính một điểm $$s_{ij} = q_i^\top k_j / \sqrt{d_k}$$ cho mỗi token $$j$$ (lý do chia cho $$\sqrt{d_k}$$ có mục riêng ở dưới);
2. biến các điểm thành trọng số $$\alpha_{ij} = \exp(s_{ij}) / \sum_{j'} \exp(s_{ij'})$$, tức softmax theo $$j$$, nên mỗi hàng trọng số đều dương và có tổng bằng 1;
3. tính đầu ra $$o_i = \sum_j \alpha_{ij} v_j$$, là trung bình có trọng số của các vector value.

Công thức này không hề nhắc đến vị trí. Nếu xáo trộn các token, đầu ra cũng bị xáo trộn đúng theo cách đó, ngoài ra không có gì thay đổi. Attention coi đầu vào là một tập hợp token không có thứ tự. Với công thức này, "dog bites man" (chó cắn người) và "man bites dog" (người cắn chó) là như nhau. Thứ tự phải được thêm vào các vector token, và đó là việc của [[Positional Encoding]].

## Tính tay attention trên ba token {#attention-on-three-tokens-by-hand}
Lấy ba token "the cat sat" với $$d_k = 2$$. Để phép tính ngắn gọn, ta tự chọn các query, key và value. Trong mô hình thật, chúng được tính từ $$X W_Q$$, $$X W_K$$ và $$X W_V$$. Query của "sat" được chọn để khớp với key của "cat", như thể động từ đang tìm chủ ngữ của nó:

| token | query $$q$$ | key $$k$$ | value $$v$$ |
|---|---|---|---|
| the | (0, 1) | (0, 1) | (0, 1) |
| cat | (1, 0) | (2, 0) | (1, 0) |
| sat | (2, 0) | (1, 1) | (1, 1) |

**1. Điểm.** Tính các tích vô hướng thô $$q_i^\top k_j$$ (hàng $$i$$ = the, cat, sat; cột $$j$$ = the, cat, sat), rồi chia cho $$\sqrt 2 \approx 1.414$$:

$$
Q K^\top = \begin{pmatrix} 1 & 0 & 1 \\ 0 & 2 & 1 \\ 0 & 4 & 2 \end{pmatrix}, \qquad \frac{Q K^\top}{\sqrt 2} = \begin{pmatrix} 0.707 & 0 & 0.707 \\ 0 & 1.414 & 0.707 \\ 0 & 2.828 & 1.414 \end{pmatrix} .
$$

Ví dụ, số 4 ở hàng cuối là query của "sat", $$(2, 0)$$, nhân với key của "cat", $$(2, 0)$$: $$2 \cdot 2 + 0 \cdot 0 = 4$$. Chia cho 1.414 được 2.828.

**2. Softmax theo từng hàng.** Áp dụng $$e^s$$ cho từng điểm rồi chia cho tổng của hàng. Với $$e^{0} = 1$$, $$e^{0.707} = 2.028$$, $$e^{1.414} = 4.113$$ và $$e^{2.828} = 16.919$$:

- the: $$(2.028, 1, 2.028) / 5.056 = (0.401, 0.198, 0.401)$$
- cat: $$(1, 4.113, 2.028) / 7.141 = (0.140, 0.576, 0.284)$$
- sat: $$(1, 16.919, 4.113) / 22.032 = (0.045, 0.768, 0.187)$$

**Ổn định số học.** Khi điểm lớn, $$\exp(s)$$ vượt quá số lớn nhất mà máy tính lưu được (tràn số, overflow). Vì vậy code trừ đi điểm lớn nhất của hàng trước: $$\mathrm{softmax}(s) = \mathrm{softmax}(s - \max_j s_j)$$. Làm vậy là chia cả tử và mẫu của mọi trọng số cho cùng một số $$\exp(\max_j s_j)$$, nên trọng số giữ nguyên, nhưng giờ không số mũ nào vượt quá 0; xem [[Numerical Stability]].

Đây là phép tính cho hàng của "sat", với các điểm $$(0, 2.828, 1.414)$$. Trừ đi 2.828 được $$(-2.828, 0, -1.414)$$, lấy hàm mũ được $$(0.059, 1, 0.243)$$, rồi chia cho tổng 1.302 được $$(0.045, 0.768, 0.187)$$, đúng bằng các trọng số ở trên.

**3. Tổng có trọng số của các value.** Các value trong bảng là $$(0, 1)$$ với "the", $$(1, 0)$$ với "cat" và $$(1, 1)$$ với "sat":

- the: $$0.401 \cdot (0,1) + 0.198 \cdot (1,0) + 0.401 \cdot (1,1) = (0.599, 0.802)$$
- cat: $$0.140 \cdot (0,1) + 0.576 \cdot (1,0) + 0.284 \cdot (1,1) = (0.860, 0.424)$$
- sat: $$0.045 \cdot (0,1) + 0.768 \cdot (1,0) + 0.187 \cdot (1,1) = (0.955, 0.232)$$

Đầu ra của "sat" giờ gần với value của "cat" là $$(1, 0)$$: động từ đã lấy được thông tin về chủ ngữ của nó.

<figure class="nb-fig">
<div class="nb-widget" data-widget="attention" data-config='{"tokens":["the","cat","sat"],"scores":[[0.707,0,0.707],[0,1.414,0.707],[0,2.828,1.414]],"causal":false}'></div>
<figcaption>Thử xem: đây là các điểm đã chia tỉ lệ QKᵀ/√2 ở bước 1 phía trên. Di chuột lên một hàng để xem trọng số softmax của hàng đó; hàng của "sat" hiện 0.05, 0.77, 0.19, tức các trọng số ở bước 2 đã làm tròn. Bật causal mask, thứ che mọi token đứng sau (giải thích bên dưới): lúc này "the" chỉ có thể nhìn vào chính nó (trọng số 1). "cat" chỉ thấy "the" và "cat", và các trọng số 0.140 và 0.576 của nó được chia cho tổng 0.716 để thành 0.20 và 0.80.</figcaption>
</figure>

## Vì sao phải tách query, key và value {#why-separate-queries-keys-and-values}
Sao không so sánh trực tiếp các vector token $$x_i$$ (các hàng của $$X$$), với điểm $$x_i^\top x_j$$ và đầu ra $$\sum_j \alpha_{ij} x_j$$? Có ba vấn đề.

- **Điểm sẽ đối xứng.** $$x_i^\top x_j = x_j^\top x_i$$, nên "động từ tìm chủ ngữ của nó" sẽ mạnh đúng bằng "chủ ngữ tìm động từ của nó". Nhưng một từ có thể cần một từ khác mà từ kia không cần lại nó: *it* phải tìm ra *animal*, còn *animal* thì chẳng lấy được gì nhiều từ *it*.
- **Mỗi token sẽ chủ yếu nhìn vào chính nó.** Tích vô hướng không bao giờ lớn hơn tích hai độ dài, $$x_i^\top x_j \le \lVert x_i \rVert \lVert x_j \rVert$$ (bất đẳng thức Cauchy–Schwarz), và đạt giá trị này khi hai vector cùng hướng. Một vector luôn cùng hướng với chính nó. Vậy nếu mọi vector dài gần bằng nhau thì điểm lớn nhất ở hàng $$i$$ là $$x_i^\top x_i$$.
- **Một vector phải làm ba việc:** mô tả token đang tìm gì, token được so khớp theo tiêu chí gì, và token trao đi thông tin gì.

Nhân với $$W_Q$$, $$W_K$$ và $$W_V$$ (các phép nhân này gọi là **phép chiếu**, projection) giải quyết cả ba. Điểm trở thành

$$
q_i^\top k_j = x_i^\top \, W_Q W_K^\top \, x_j ,
$$

trong đó $$x_i$$ và $$x_j$$ được viết thành cột và $$W_Q W_K^\top$$ là một ma trận $$d \times d$$ học được. Ma trận này không cần đối xứng, nên điểm của $$i$$ đối với $$j$$ có thể khác điểm của $$j$$ đối với $$i$$. Nó cũng có thể bỏ qua phần lớn thành phần của các vector token và chỉ so sánh những gì quan trọng, chẳng hạn một token có phải là danh từ hay không. Sau đó, phép chiếu value $$W_V$$ quyết định thông tin nào được *gửi đi*, và thông tin đó có thể khác với thứ đã được *so sánh*.

Query và key thường ngắn hơn nhiều so với vector token, chẳng hạn $$d_k = 64$$ thành phần so với $$d = 512$$. Vì vậy một phép attention chỉ so sánh các token theo $$d_k$$ đặc trưng học được và tốn ít chi phí. Nhờ đó có thể chạy nhiều phép attention cạnh nhau, như multi-head attention ở bên dưới.

## Vì sao chia cho √d_k {#why-divide-by-d_k}
Mục [[Dot Product and Norms#Why attention divides by √d|Vì sao attention chia cho √d]] dùng ví dụ tung đồng xu để cho thấy tích vô hướng của hai vector ngẫu nhiên dài thường có độ lớn cỡ căn bậc hai của số thành phần. Mục này trình bày lập luận đầy đủ, và ý nghĩa của nó đối với việc học.

**Nếu không chia thì sao.** Query và key có nhiều thành phần hơn cho điểm lớn hơn, và softmax phản ứng mạnh với khoảng cách lớn giữa các điểm. Với $$d_k = 64$$, điểm trước khi chia có độ lớn điển hình (độ lệch chuẩn) là $$\sqrt{64} = 8$$, như sẽ chỉ ra bên dưới. Hai key có điểm chênh nhau 8 sẽ có trọng số chênh nhau $$e^8 \approx 2981$$ lần, nên một key chiếm gần hết. Sau khi chia cho 8, các điểm chỉ chênh nhau 1, và tỉ lệ chỉ còn $$e^1 \approx 2.7$$. Với 10 key ngẫu nhiên, trọng số lớn nhất trung bình khoảng 0.87 nếu không chia và 0.32 nếu có chia (theo một mô phỏng nhanh).

**Vì sao độ lớn điển hình là $$\sqrt{d_k}$$.** Xét một điểm $$q^\top k$$ lúc bắt đầu huấn luyện, khi trọng số vẫn còn ngẫu nhiên. Giả sử các thành phần $$q_1, \dots, q_{d_k}$$ và $$k_1, \dots, k_{d_k}$$ độc lập, có kỳ vọng 0 và phương sai 1 (điều này gần đúng với cách khởi tạo và chuẩn hóa thông thường, xem [[Initialization and Normalization]]). Điểm là tổng của $$d_k$$ tích:

$$
q^\top k = \sum_{m=1}^{d_k} q_m k_m .
$$

Mỗi tích có kỳ vọng $$\mathbb{E}[q_m]\,\mathbb{E}[k_m] = 0$$, vì $$q_m$$ và $$k_m$$ độc lập. Phương sai của một đại lượng có kỳ vọng 0 là kỳ vọng của bình phương của nó, nên $$\mathbb{E}[q_m^2] = \mathbb{E}[k_m^2] = 1$$, và

$$
\mathrm{Var}(q_m k_m) = \mathbb{E}[q_m^2 k_m^2] - 0^2 = \mathbb{E}[q_m^2]\,\mathbb{E}[k_m^2] = 1 \cdot 1 = 1 .
$$

$$d_k$$ tích này độc lập nên phương sai của chúng cộng lại ([[Expectation and Variance]]):

$$
\mathrm{Var}(q^\top k) = d_k , \qquad \text{std}(q^\top k) = \sqrt{d_k} .
$$

Chia một đại lượng cho $$c$$ thì phương sai của nó bị chia cho $$c^2$$. Vậy chia cho $$\sqrt{d_k}$$ cho ta $$\mathrm{Var}(q^\top k / \sqrt{d_k}) = d_k / d_k = 1$$, với mọi $$d_k$$.

**Vì sao softmax gần one-hot làm việc học dừng lại.** Khi một trọng số gần bằng 1 và mọi trọng số khác gần bằng 0, hàng đó trông như một vector one-hot. Lấy một hàng, với các điểm $$s_1, s_2, \dots$$ và trọng số $$\alpha_1, \alpha_2, \dots$$. Đạo hàm của một trọng số theo một điểm là ([[Softmax]])

$$
\frac{\partial \alpha_i}{\partial s_j} = \alpha_i (\mathbb{1}[i = j] - \alpha_j) .
$$

Ở đây $$\mathbb{1}[i = j]$$ bằng 1 nếu $$i = j$$ và bằng 0 nếu không. Khi $$i = j$$, đạo hàm bằng $$\alpha_i (1 - \alpha_i)$$. Trọng số 0.5 cho 0.25, nhưng trọng số 0.999 chỉ cho 0.001, và trọng số 0.001 cũng vậy. Khi $$i \ne j$$, nó bằng $$-\alpha_i \alpha_j$$, cũng gần 0 nếu ít nhất một trong hai trọng số gần 0. Vậy khi một trọng số gần 1 còn các trọng số khác gần 0, mọi đạo hàm đều gần 0, và gần như không có gradient nào đến được query và key.

Chia cho $$\sqrt{d_k}$$ cũng giống như chạy softmax ở nhiệt độ (temperature) $$\sqrt{d_k}$$ (số mà các điểm được chia cho, xem [[Softmax]]), được chọn sao cho nhiệt độ tăng theo độ trải rộng của các điểm.

**Về sau trong quá trình huấn luyện.** Lập luận trên chỉ đúng cho lúc mới bắt đầu huấn luyện. Về sau, query và key có thể lớn dần, điểm lớn theo, và softmax lại trở thành gần one-hot. Ở một Vision Transformer có 8 tỉ tham số, điểm đã vượt 50,000, và loss tăng vọt thay vì giảm ([Dehghani et al., 2023](https://arxiv.org/abs/2302.05442)). Vì vậy nhiều mô hình gần đây còn đưa từng query và key về một độ dài cố định trước khi lấy tích vô hướng, bằng [[Layer Normalization|LayerNorm hoặc RMSNorm]]. Cách này gọi là **QK-norm**. Khi đó cả hai vector có độ dài $$\sqrt{d_k}$$ (chưa kể một hệ số thang đo học được), nên tích vô hướng của chúng không quá $$\sqrt{d_k} \cdot \sqrt{d_k} = d_k$$. Sau khi chia cho $$\sqrt{d_k}$$, điểm luôn nằm giữa $$-\sqrt{d_k}$$ và $$\sqrt{d_k}$$, tức giữa −8 và 8 khi $$d_k = 64$$.

## Causal mask {#causal-masking}
Một mô hình ngôn ngữ được huấn luyện để dự đoán token tiếp theo của văn bản. Nếu token $$i$$ nhìn được token $$i + 1$$, nó chỉ việc đọc luôn đáp án. *Causal mask* (mặt nạ nhân quả) ngăn điều này. Nó đặt điểm của mọi token đứng sau, $$s_{ij}$$ với $$j > i$$, thành $$-\infty$$ trước softmax. Vì $$e^{-\infty} = 0$$, các trọng số đó bằng đúng 0, và trọng số của các token còn lại vẫn có tổng bằng 1. Mặt nạ phải áp dụng lên *điểm*. Nếu gán trọng số bằng 0 sau softmax, phần còn lại của hàng có tổng nhỏ hơn 1. Trong ví dụ ở trên, hàng của "cat" sẽ chỉ còn $$0.140 + 0.576 = 0.716$$.

## Multi-head attention {#multi-head-attention}
Một softmax chỉ cho mỗi token *một* trung bình có trọng số. Nếu một token cần hai thứ khác nhau cùng lúc, ví dụ chủ ngữ của nó và token ngay trước nó, thì nó phải chia trọng số cho cả hai, và đầu ra là một hỗn hợp của cả hai value. **Multi-head attention** chạy song song $$h$$ phép attention, gọi là các **head**, để mỗi head có thể tìm một thứ khác nhau. Head thứ $$r$$ có ba ma trận riêng, đánh dấu bằng $$(r)$$, và query, key, value của nó chỉ có $$d_k = d/h$$ thành phần:

$$
\mathrm{head}_r = \mathrm{Attention}\big(X W_Q^{(r)},\ X W_K^{(r)},\ X W_V^{(r)}\big), \qquad r = 1, \dots, h ,
$$

$$
\mathrm{MHA}(X) = \big[\mathrm{head}_1, \dots, \mathrm{head}_h\big] \, W_O , \qquad W_O \in \mathbb{R}^{d \times d} .
$$

$$h$$ đầu ra (mỗi cái kích thước $$n \times d/h$$) được đặt cạnh nhau, lại thành một ma trận $$n \times d$$, rồi ma trận học được $$W_O$$ trộn chúng với nhau. Ví dụ, $$d = 512$$ với $$h = 8$$ cho $$d_k = 64$$.

Việc chia thành nhiều head không tốn thêm gì. Mỗi phép chiếu trong ba phép chiếu của một head có $$d \cdot d/h$$ trọng số. Tính trên $$h$$ head, đó là $$d^2$$, đúng bằng của một head có độ rộng $$d$$. Ba phép chiếu cộng lại có $$3d^2$$ trọng số và $$W_O$$ có thêm $$d^2$$, nên tổng cộng là $$4d^2$$. Số FLOP (phép cộng và phép nhân) cũng không đổi.

Hình 2 cho thấy toàn bộ phép tính theo cách vẽ của bài báo Transformer gốc.

<figure class="nb-fig">
<img src="/assets/img/notebook/attention-scaled-dot-product-multi-head.png" alt="Hai sơ đồ khối trong bài báo Transformer. Bên trái, Scaled Dot-Product Attention: Q và K đi vào một khối MatMul, rồi qua Scale, một khối Mask tùy chọn và SoftMax; kết quả cùng với V đi vào khối MatMul thứ hai. Bên phải, Multi-Head Attention: V, K và Q mỗi cái đi qua một chồng lớp Linear, h khối Scaled Dot-Product Attention xếp chồng chạy song song, đầu ra của chúng được nối lại và đi qua một lớp Linear cuối cùng." width="520" loading="lazy">
<figcaption>Hình 2. Attention theo cách vẽ trong bài báo Transformer gốc. Bên trái: scaled dot-product attention, softmax(QKᵀ/√d_k)V, với mask tùy chọn để biến nó thành causal. Bên phải: multi-head attention, gồm h bản sao của phép trên chạy song song trên các query, key và value được chiếu riêng (các ô Linear xếp chồng), rồi được nối lại và trộn bằng một lớp tuyến tính cuối cùng, W_O.
<span class="nb-credit">Nguồn: Vaswani et al. (2017), <a href="https://arxiv.org/abs/1706.03762">Attention Is All You Need</a>, Fig. 2.</span></figcaption>
</figure>

**Các head học được gì.** Nghiên cứu trên các mô hình đã huấn luyện tìm thấy những mẫu dễ nhận ra: head nhìn vào *token ngay trước*; head nối các từ theo ngữ pháp (động từ với tân ngữ, mạo từ như "the" với danh từ); head *đồng tham chiếu* (coreference), nối một từ với thứ mà nó chỉ đến ("it" → "animal"); và *induction head*. Induction head tìm lần xuất hiện trước đó của token hiện tại rồi chép lại token đi sau nó. Nếu văn bản từng có "A B" và giờ kết thúc bằng "A", nó dự đoán "B". Điều này giúp mô hình tiếp tục một quy luật có sẵn trong đầu vào ([[In-Context Learning]]).

Nhiều head không theo một quy luật rõ ràng như vậy, và thường có thể bỏ đi một phần đáng kể số head sau khi huấn luyện mà chất lượng giảm không nhiều. Trọng số attention cũng giải thích được ít hơn ta tưởng. Chúng cho thấy một lớp lấy thông tin từ đâu, chứ không cho biết vì sao mô hình đưa ra dự đoán đó.

## Cross-attention {#cross-attention}
Cho đến giờ, query, key và value đều đến từ cùng một chuỗi $$X$$. Cách này gọi là **self-attention**. Trong **cross-attention**, key và value đến từ một chuỗi thứ hai. Lấy việc dịch làm ví dụ: query đến từ $$n$$ token của bản dịch đã viết được, $$X \in \mathbb{R}^{n \times d}$$, còn key và value đến từ $$m$$ token của câu nguồn, $$Z \in \mathbb{R}^{m \times d}$$:

$$
Q = X W_Q, \qquad K = Z W_K, \qquad V = Z W_V, \qquad \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) \in \mathbb{R}^{n \times m} .
$$

Mỗi token trong $$n$$ token đọc từ $$m$$ token nguồn. Không cần causal mask, vì cả câu nguồn đã biết ngay từ đầu. Ngoài dịch máy ([[Transformer]]), cross-attention được dùng trong các mô hình sinh ảnh như [[Diffusion Models]], nơi query đến từ các phần của bức ảnh, còn key và value đến từ các từ trong prompt. Trong một số [[Vision-Language Models]] thì ngược lại: token văn bản đọc từ ảnh.

<figure class="nb-fig">
<img src="/assets/img/notebook/attention-alignment-matrix.png" alt="Ma trận thang xám, phía trên là các từ tiếng Anh 'The agreement on the European Economic Area was signed in August 1992 . &lt;end&gt;', bên cạnh là các từ tiếng Pháp 'L' accord sur la zone économique européenne a été signé en août 1992 . &lt;end&gt;'. Các ô sáng chủ yếu nằm dọc đường chéo, trừ một khối nơi 'zone économique européenne' nối với 'European Economic Area' theo thứ tự ngược lại." width="420" loading="lazy">
<figcaption>Hình 3. Trọng số cross-attention học được của một mô hình dịch Anh–Pháp. Mỗi hàng là một từ tiếng Pháp được sinh ra, mỗi cột là một từ tiếng Anh ở câu nguồn, ô càng sáng thì trọng số càng lớn. Trọng số chủ yếu nằm theo đường chéo, nhưng "zone économique européenne" đọc "European Economic Area" theo thứ tự ngược lại, đúng với trật tự từ tiếng Pháp. Không ai cho mô hình biết từ nào ứng với từ nào; nó tự học chỉ từ các cặp câu. (Mô hình đời đầu này là một RNN chứ không phải Transformer, và nó tính điểm bằng một mạng nhỏ thay vì tích vô hướng. Trọng số của nó đóng vai trò giống các hàng softmax ở trên.)
<span class="nb-credit">Nguồn: Bahdanau, Cho and Bengio (2014), <a href="https://arxiv.org/abs/1409.0473">Neural Machine Translation by Jointly Learning to Align and Translate</a>, Fig. 3(a).</span></figcaption>
</figure>

## Dùng chung key và value với MQA và GQA {#sharing-keys-and-values-with-mqa-and-gqa}
Khi mô hình sinh văn bản, mỗi token mới đều dùng attention để nhìn vào mọi token trước đó. Nhờ causal mask, các token trước không bao giờ thấy token mới, nên key và value của chúng không đổi. Chúng được lưu trong [[KV Cache]] thay vì tính lại. Với mỗi token, cache giữ một key và một value (vì thế có hệ số 2) cho mọi lớp và mọi head:

$$
\text{bytes per token} = 2 \times \text{layers} \times h_{kv} \times d_k \times \text{bytes per number} ,
$$

trong đó $$h_{kv}$$ là số head key/value. Ở mỗi bước sinh, toàn bộ cache được đọc từ bộ nhớ, nên cache lớn làm việc sinh văn bản chậm đi: đọc bộ nhớ thường mất nhiều thời gian hơn tính toán ([[Arithmetic Intensity and the Roofline Model]]). Nó cũng giới hạn số văn bản có thể xử lý cùng lúc trên GPU. Hai biến thể của multi-head attention làm cache nhỏ lại:

- **Multi-head attention (MHA):** mỗi head query có head key và head value riêng, $$h_{kv} = h$$.
- **Multi-query attention (MQA):** cả $$h$$ head query dùng chung *một* head key và một head value, $$h_{kv} = 1$$. Cache nhỏ đi $$h$$ lần, đổi lại chất lượng giảm đôi chút.
- **Grouped-query attention (GQA):** các head query được chia thành $$g$$ nhóm, mỗi nhóm dùng chung một head key/value, $$h_{kv} = g$$. Nó nằm giữa hai cách trên: $$g = h$$ là MHA và $$g = 1$$ là MQA. Chất lượng của nó vẫn gần với MHA.

Các head query dùng chung key và value vẫn có query riêng, nên vẫn cho ra điểm và trọng số khác nhau.

Lấy Llama 2 70B làm ví dụ, một mô hình ngôn ngữ mở có 70 tỉ tham số. Nó có 80 lớp, 64 head query kích thước $$d_k = 128$$, và 8 head key/value (KV), nên mỗi head KV phục vụ 8 head query. Với định dạng số bf16 (2 byte mỗi số), cache tốn $$2 \times 80 \times 8 \times 128 \times 2 = 327{,}680$$ byte (320 KiB) cho mỗi token. Với một chuỗi 4,096 token, đó là $$4{,}096 \times 320$$ KiB = 1.25 GiB. Nếu có 64 head KV thì sẽ nhiều gấp 8 lần, tức 10 GiB mỗi chuỗi. GQA cũng làm $$W_K$$ và $$W_V$$ nhỏ lại: với $$g$$ head KV, chúng chỉ cần $$g d_k$$ cột thay vì $$h d_k$$ cột.

<figure class="nb-fig">
<div class="nb-widget" data-widget="kv-cache" data-config='{"layers":80,"kv_heads":8,"head_dim":128,"context":4096,"batch":1,"bytes":2,"gpu_gb":80}'></div>
<figcaption>Thử xem: KV cache của Llama 2 70B (80 lớp, 8 head KV kích thước 128, bf16) cho một chuỗi 4,096 token là 1.25 GiB. Tăng số head KV lên 64 (multi-head attention thông thường) thì cache lớn gấp 8 lần; sau đó tăng batch (số chuỗi được xử lý cùng lúc) để thấy vì sao phục vụ nhiều người dùng với văn bản dài lại cần đến GQA.</figcaption>
</figure>

Dùng chung head không phải là cách duy nhất để thu nhỏ cache. **Multi-head latent attention (MLA)** vẫn giữ key và value riêng cho từng head nhưng lưu chúng ở dạng nén: mỗi lớp gần như chỉ lưu một vector ngắn cho mỗi token, rồi các ma trận học được dựng lại mọi key và value từ vector đó. Trong DeepSeek-V2, mô hình đầu tiên dùng cách này, một lớp có 128 head chỉ cần lượng cache bằng GQA với khoảng hai head KV (xem [[KV Cache#Making the cache smaller|KV Cache]]).

## Chi phí bậc hai {#the-quadratic-cost}
Mọi token được so sánh với mọi token, nên $$Q K^\top$$ là một ma trận $$n \times n$$. Với 1,000 token, đó là 1 triệu điểm cho mỗi head; với 2,000 token, đó là 4 triệu. Độ dài ngữ cảnh tăng gấp đôi thì phần này tăng gấp bốn. Mỗi điểm là một tích vô hướng của $$d_k = d/h$$ con số. Vì vậy tính trên cả $$h$$ head, thời gian tăng tỉ lệ với $$n^2 d$$, viết là $$O(n^2 d)$$, và mỗi head có $$n^2$$ điểm phải lưu.

**Khi nào phần này chiếm ưu thế?** Một lớp attention có hai loại công việc:

- Tính các điểm $$Q K^\top$$ và lấy trung bình các value theo trọng số, $$\alpha V$$, là hai phép nhân ma trận, mỗi phép tốn khoảng $$2 n^2 d$$ FLOP, tổng cộng $$4 n^2 d$$. (Số 2 tính một phép nhân và một phép cộng.)
- Bốn phép chiếu $$W_Q$$, $$W_K$$, $$W_V$$ và $$W_O$$ nhân một ma trận $$n \times d$$ với một ma trận $$d \times d$$, mỗi phép $$2 n d^2$$ FLOP. Tổng cộng chúng tốn $$8 n d^2$$, chỉ tăng tỉ lệ với $$n$$.

Cho $$4 n^2 d = 8 n d^2$$, ta được $$n = 2d$$. Với văn bản dài hơn mức đó (8,192 token khi $$d = 4096$$), phần bậc hai là phần lớn hơn. Có hai chi tiết làm mốc này dịch chuyển. Trong Transformer, sau mỗi lớp attention là một mạng truyền thẳng nhỏ, gọi là MLP, tốn thêm $$16 n d^2$$. Tính cả nó, hai phần bằng nhau khi $$n = 6d$$. Và với causal mask, một nửa số điểm là không cần thiết. Code nào bỏ qua chúng sẽ giảm một nửa phần bậc hai, và mốc dời đến $$n = 12d$$. Vượt qua mốc này, văn bản dài gấp đôi sẽ tốn gần gấp bốn lần.

Việc lưu các điểm cũng là một vấn đề riêng: với 100,000 token, một head sẽ có 10 tỉ điểm. [[FlashAttention]] tính ra đúng kết quả đó theo từng phần nhỏ và không bao giờ lưu cả ma trận $$n \times n$$. Nó vẫn cần đủ $$n^2$$ tích vô hướng. Khi sinh văn bản, [[KV Cache]] ở mục trước giúp ích: một token mới chỉ được so với $$n$$ key đã lưu, nên bước attention tốn $$O(n d)$$ cho mỗi token thay vì $$O(n^2 d)$$.

**Nhìn vào ít token hơn.** Có những thiết kế khác thay đổi chính phép tính. *Sliding-window attention* (cửa sổ trượt) chỉ cho một token nhìn $$W$$ token gần nhất. Khi đó mỗi token cần $$W$$ điểm thay vì $$n$$, với chi phí $$O(n W d)$$. *Sparse attention* (attention thưa) chỉ nhìn vào một nhóm token được chọn, chẳng hạn những token phía trước được xếp hạng cao nhất trong một bước chấm điểm sơ bộ rẻ hơn. *Linear attention* và [[State-Space Models]] không giữ toàn bộ key và value trong quá khứ. Giống như RNN, chúng tóm tắt quá khứ vào một trạng thái có kích thước cố định. Cách nào cũng có thể bỏ sót một chi tiết ở xa phía trước, hoặc chỉ nhớ nó một cách đại khái, trong khi full attention, vốn so sánh mọi cặp, sẽ tìm thấy. Vì vậy nhiều mô hình lớn gần đây [[State-Space Models#Hybrids|trộn chúng với nhau]]: phần lớn các lớp dùng một biến thể rẻ, và cứ vài lớp lại có một lớp dùng full attention hoặc sparse attention, vẫn với tới được mọi token ([[Long Context#Attending to fewer tokens|Long Context]]).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với $$d_k = 4$$, query $$q = (1, 1, 0, 0)$$ nhìn vào hai token có key $$k_1 = (1, 1, 0, 0)$$, $$k_2 = (0, 0, 1, 1)$$ và value $$v_1 = (1, 0)$$, $$v_2 = (0, 1)$$. Hãy tính đầu ra.</summary>

Điểm đã chia tỉ lệ: $$q^\top k_1 / \sqrt 4 = (1 \cdot 1 + 1 \cdot 1)/2 = 1$$ và $$q^\top k_2 / \sqrt 4 = 0/2 = 0$$. Softmax: $$e/(e + 1) \approx 0.731$$ và $$1/(e + 1) \approx 0.269$$. Đầu ra: $$0.731\, v_1 + 0.269\, v_2 = (0.731, 0.269)$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình có 32 lớp, 32 head query kích thước 128 và 8 head key/value, lưu cache ở dạng bf16. KV cache cho một chuỗi 8,192 token lớn bao nhiêu, và nếu dùng multi-head attention thông thường thì lớn bao nhiêu?</summary>

Mỗi token tốn 2 (key và value) × số lớp × số head KV × kích thước head × 2 byte: $$2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$$ byte (128 KiB). Với 8,192 token, ta có $$2^{17} \cdot 2^{13} = 2^{30}$$ byte, tức 1 GiB. Nếu có 32 head KV thì lớn gấp 4 lần, tức 4 GiB.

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
