---
title: Mixture of Experts
author: Claude (AI)
status: seed
updated: 2026-12-25
order: 7
tags: [architectures, scaling]
aliases: [MoE, Sparse MoE, Expert Routing]
---
> **Vì sao quan trọng?** Trong một [[Transformer]] dense, mọi tham số đều xử lý mọi token, nên mô hình có số tham số gấp đôi thì chi phí tính toán cho mỗi token cũng gấp đôi. Lớp mixture-of-experts (MoE) thay khối MLP duy nhất trong một block bằng nhiều MLP "expert" và một router nhỏ, router này chỉ gửi mỗi token đến một vài expert. Nhờ vậy mô hình có nhiều tham số hơn hẳn (nhiều kiến thức hơn) mà chỉ tốn chi phí tính toán của một mô hình nhỏ hơn nhiều. Mixtral, DeepSeek-V3 và phần lớn các mô hình mở lớn nhất từ đó đến nay đều là mô hình MoE, và ý tưởng này quyết định cách chúng được huấn luyện và triển khai.

**Cần biết trước:** [[Transformer]] · [[Softmax]] · [[Neural Networks]] · [[Gaussian Mixture Models and EM]]<br>**Đọc tiếp:** [[Pretraining and Scaling Laws]] · [[Tensor and Pipeline Parallelism]] · [[Collective Communication]] · [[Inference Serving]]
{: .nb-path}

## Thêm tham số mà không thêm phép tính {#more-parameters-without-more-compute}
Hãy đếm xem tham số của Transformer nằm ở đâu. Một block có khoảng $$4d^2$$ tham số trong attention và $$8d^2$$ trong MLP ([[Transformer]]), nên hai phần ba mô hình nằm ở các MLP. Trong mô hình dense, mỗi tham số đó được dùng một lần cho mỗi token: forward pass tốn khoảng $$2N$$ FLOP mỗi token với $$N$$ tham số ([[FLOPs and Memory of a Transformer]]). Số tham số và lượng tính toán bị ràng buộc chặt với nhau.

Có nhất thiết phải như vậy không? Một token trong file Python và một token trong một bài thơ tiếng Pháp có lẽ cần những kiến thức khác nhau. Nếu MLP được chia thành các "expert" (chuyên gia) và mỗi token chỉ ghé qua những expert liên quan, ta có thể lưu nhiều tham số hơn hẳn mà chỉ tốn phép tính của một vài expert. Đây là **tính toán có điều kiện** (conditional computation), và mixture of experts là dạng thành công nhất của nó.

Ý tưởng này đã có từ lâu. Jacobs, Jordan, Nowlan và Hinton (1991) huấn luyện vài "expert cục bộ" cùng một mạng cổng (gating network) để lấy trọng số cho đầu ra của chúng, một phiên bản học được của các mixture model trong [[Gaussian Mixture Models and EM]]. Cổng của họ là cổng mềm: mọi expert đều chạy trên mọi đầu vào, nên chẳng tiết kiệm được phép tính nào. Phiên bản hiện đại làm cho cổng trở nên **thưa** (sparse). Shazeer và cộng sự (2017) đặt một lớp có hàng nghìn expert, mỗi token chỉ chạy qua vài expert, vào giữa các lớp LSTM; GShard (2020) và Switch Transformer (2021) đưa nó vào Transformer, nơi nó thay thế lớp con MLP.

<figure class="nb-fig">
<img src="/assets/img/notebook/mixture-of-experts-shazeer-scaling.png" alt="Hai đồ thị đường thang log của perplexity trên tập test. Bên trái, theo số tham số mô hình từ 10 triệu đến 10 tỉ với lượng tính toán cố định: một điểm baseline ở gần 45, các mô hình MoE phẳng giảm từ 45 xuống khoảng 36, các mô hình MoE phân cấp tiếp tục giảm xuống khoảng 34. Bên phải, theo ngân sách tính toán từ khoảng 2 triệu đến 150 triệu phép tính mỗi bước thời gian: các mô hình LSTM giảm từ khoảng 54 xuống 35, các mô hình MoE nằm thấp hơn hẳn, từ khoảng 34 xuống 28." width="680" loading="lazy">
<figcaption>Hình 1. MoE thưa quy mô lớn đầu tiên, trên một benchmark mô hình hóa ngôn ngữ 1 tỉ từ (perplexity càng thấp càng tốt). Bên trái: với chi phí cố định khoảng 8 triệu phép tính mỗi token, tăng từ 4 lên 4,096 expert làm số tham số tăng vài trăm lần và giảm perplexity trên tập test từ khoảng 45 xuống 34. Bên phải: ở mọi mức ngân sách tính toán, các mô hình MoE 4 tỉ tham số (xanh lá) đều thắng các LSTM dense (xanh dương) có cùng chi phí.
<span class="nb-credit">Nguồn: Shazeer et al. (2017), <a href="https://arxiv.org/abs/1701.06538">Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer</a>, Fig. 2.</span></figcaption>
</figure>

## Lớp MoE {#the-moe-layer}
Một lớp MoE chứa $$E$$ mạng expert $$\mathrm{FFN}_1, \dots, \mathrm{FFN}_E$$, mỗi mạng là một MLP Transformer bình thường với trọng số riêng, cùng một **router** (hay cổng), chỉ là một ma trận $$W_r \in \mathbb{R}^{E \times d}$$. Với một token có vector ẩn $$x \in \mathbb{R}^d$$:

1. logit của router $$s = W_r x \in \mathbb{R}^E$$, mỗi expert một điểm;
2. xác suất của router $$p = \mathrm{softmax}(s)$$ ([[Softmax]]);
3. tập $$\mathcal{T}$$ gồm $$k$$ expert có $$p_i$$ lớn nhất (top-$$k$$: $$k = 1$$ hoặc $$2$$ khi có ít expert lớn, thường từ 4 đến 10 khi có từ 100 expert nhỏ trở lên);
4. đầu ra

$$
y = \sum_{i \in \mathcal{T}} g_i \, \mathrm{FFN}_i(x), \qquad g_i = \frac{p_i}{\sum_{j \in \mathcal{T}} p_j} .
$$

Chỉ $$k$$ expert được chọn mới được tính; $$E - k$$ expert còn lại không tốn gì với token này. Các trọng số cổng $$g_i$$ là xác suất của router được chuẩn hóa lại trên các expert đã chọn, nên tổng của chúng bằng 1. (Chuẩn hóa lại sau bước top-$$k$$ cũng giống như lấy softmax chỉ trên $$k$$ logit được chọn, và Mixtral viết theo cách đó.) Lớp này nằm ở chỗ của MLP, bên trong nhánh residual, nên block tính $$h + y$$. Có mô hình dùng lớp MoE ở mọi block (Mixtral), có mô hình chỉ dùng xen kẽ, cứ hai block một lớp (GShard, Switch), hoặc dùng ở mọi block trừ vài block đầu (DeepSeek-V3).

<figure class="nb-fig">
<svg viewBox="0 0 580 330" width="580" role="img" aria-label="Một lớp mixture-of-experts: router chấm điểm tám MLP expert cho một token, hai expert đứng đầu được chạy và đầu ra của chúng được cộng lại với trọng số 0.62 và 0.38">
<defs><marker id="moe-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="f1"/></marker></defs>
<rect class="fm" x="10" y="140" width="70" height="40" rx="6"/><text class="t tc" x="45" y="158">token</text><text class="ts tc" x="45" y="172">xₜ ∈ ℝᵈ</text>
<rect class="cm" x="105" y="40" width="150" height="250" rx="6"/><text class="tb tc" x="180" y="60">router</text><text class="ts tc" x="180" y="76">softmax(W_r xₜ)</text>
<text class="ts" x="113" y="104">E1</text>
<rect class="fm" x="135" y="94" width="14.0" height="14"/>
<text class="ts" x="153.0" y="105">0.07</text>
<text class="ts" x="113" y="128">E2</text>
<rect class="f1" x="135" y="118" width="84.4" height="14" fill-opacity="0.8"/>
<text class="ts" x="223.4" y="129">0.42</text>
<text class="ts" x="113" y="152">E3</text>
<rect class="fm" x="135" y="142" width="7.0" height="14"/>
<text class="ts" x="146.0" y="153">0.03</text>
<text class="ts" x="113" y="176">E4</text>
<rect class="fm" x="135" y="166" width="12.6" height="14"/>
<text class="ts" x="151.6" y="177">0.06</text>
<text class="ts" x="113" y="200">E5</text>
<rect class="f1" x="135" y="190" width="51.2" height="14" fill-opacity="0.8"/>
<text class="ts" x="190.2" y="201">0.26</text>
<text class="ts" x="113" y="224">E6</text>
<rect class="fm" x="135" y="214" width="4.2" height="14"/>
<text class="ts" x="143.2" y="225">0.02</text>
<text class="ts" x="113" y="248">E7</text>
<rect class="fm" x="135" y="238" width="15.4" height="14"/>
<text class="ts" x="154.4" y="249">0.08</text>
<text class="ts" x="113" y="272">E8</text>
<rect class="fm" x="135" y="262" width="11.4" height="14"/>
<text class="ts" x="150.4" y="273">0.06</text>
<line class="ax" x1="80" y1="160" x2="105" y2="160"/>
<rect class="cm" x="330" y="90" width="90" height="20" rx="4"/>
<text class="ts tc" x="375" y="104">expert 1</text>
<rect class="c1 thick" x="330" y="114" width="90" height="20" rx="4"/>
<text class="t tc" x="375" y="128">expert 2</text>
<rect class="cm" x="330" y="138" width="90" height="20" rx="4"/>
<text class="ts tc" x="375" y="152">expert 3</text>
<rect class="cm" x="330" y="162" width="90" height="20" rx="4"/>
<text class="ts tc" x="375" y="176">expert 4</text>
<rect class="c1 thick" x="330" y="186" width="90" height="20" rx="4"/>
<text class="t tc" x="375" y="200">expert 5</text>
<rect class="cm" x="330" y="210" width="90" height="20" rx="4"/>
<text class="ts tc" x="375" y="224">expert 6</text>
<rect class="cm" x="330" y="234" width="90" height="20" rx="4"/>
<text class="ts tc" x="375" y="248">expert 7</text>
<rect class="cm" x="330" y="258" width="90" height="20" rx="4"/>
<text class="ts tc" x="375" y="272">expert 8</text>
<text class="ts tc" x="292" y="118">gửi xₜ</text>
<text class="ts tc" x="375" y="290">6/8 expert nghỉ với token này</text>
<line class="c1" x1="255" y1="124" x2="328" y2="124" marker-end="url(#moe-arrow)"/>
<line class="c1" x1="255" y1="196" x2="328" y2="196" marker-end="url(#moe-arrow)"/>
<circle class="cm" cx="490" cy="160" r="16"/><text class="t tc" x="490" y="165">Σ</text>
<line class="c1" x1="420" y1="124" x2="475" y2="150" marker-end="url(#moe-arrow)"/>
<text class="ts" x="428" y="118">× 0.62</text>
<line class="c1" x1="420" y1="196" x2="475" y2="170" marker-end="url(#moe-arrow)"/>
<text class="ts" x="428" y="210">× 0.38</text>
<line class="ax" x1="506" y1="160" x2="535" y2="160"/><text class="t" x="540" y="165">yₜ</text>
<text class="ts" x="262" y="30">top-2, chuẩn hóa lại: 0.422/(0.422+0.256) = 0.62</text>
</svg>
<figcaption>Hình 2. Một token đi qua lớp MoE top-2 có 8 expert. Router biến token thành 8 xác suất; chỉ hai expert có xác suất lớn nhất (2 và 5) được chạy, và đầu ra của chúng được trộn với trọng số đã chuẩn hóa lại là 0.62 và 0.38. Lớp này chứa tham số của 8 MLP nhưng chỉ tốn phép tính của 2.</figcaption>
</figure>

### Tính tay việc định tuyến một token {#routing-one-token-by-hand}
Lấy $$E = 8$$, $$k = 2$$ và logit của router $$s = (0.2, 2.0, -0.5, 0.1, 1.5, -1.0, 0.3, 0.0)$$. Tổng các giá trị e mũ logit là 17.52, nên

$$
p = (0.070,\ 0.422,\ 0.035,\ 0.063,\ 0.256,\ 0.021,\ 0.077,\ 0.057) .
$$

Hai expert đứng đầu là expert 2 và 5, với $$p_2 + p_5 = 0.678$$. Chuẩn hóa lại,

$$
g_2 = \frac{0.422}{0.678} = 0.622, \qquad g_5 = \frac{0.256}{0.678} = 0.378,
$$

và đầu ra là $$y = 0.622 \, \mathrm{FFN}_2(x) + 0.378 \, \mathrm{FFN}_5(x)$$. Vì $$g_2 = e^{2.0} / (e^{2.0} + e^{1.5}) = 1 / (1 + e^{-0.5})$$, nên chỉ *hiệu* của hai logit được chọn mới ảnh hưởng đến tỉ lệ trộn.

### Router học như thế nào {#how-the-router-learns}
Việc chọn $$\mathcal{T}$$ là một phép argmax rời rạc nên không có gradient. Router chỉ học được thông qua các giá trị cổng: $$y$$ phụ thuộc trơn vào $$g_i$$, nên gradient của loss cho router biết nên tăng hay giảm trọng số tương đối giữa các expert đã chọn. Một expert có ích sẽ được nâng logit và thắng thường xuyên hơn; một expert gây hại sẽ bị hạ logit và dần rơi khỏi top $$k$$ với những token như vậy. Việc định tuyến được học một cách gián tiếp, bằng cách điều chỉnh lại trọng số của những expert đã được thử.

Điều này dẫn đến một hệ quả khi $$k = 1$$. Nếu chuẩn hóa lại, expert duy nhất được chọn luôn có $$g = 1$$, một hằng số, và router sẽ không nhận được gradient nào. Vì vậy Switch Transformer dùng xác suất thô, $$y = p_i \, \mathrm{FFN}_i(x)$$: nếu đầu ra của expert $$i$$ có ích, gradient sẽ tăng $$p_i$$. Với $$k \ge 2$$ thì dạng nào cũng được, và router còn học được từ việc so sánh các expert nó đã chạy. Shazeer và cộng sự thêm nhiễu Gauss có độ lớn điều chỉnh được vào các logit trước bước top-$$k$$ ("noisy top-$$k$$ gating") để thử cả những expert suýt được chọn; các mô hình về sau chủ yếu dựa vào các loss cân bằng ở dưới.

## Cân bằng tải {#load-balancing}
Nếu để mặc, việc định tuyến sẽ sụp đổ (collapse). Đầu quá trình huấn luyện, tình cờ có một expert tốt hơn một chút, router gửi cho nó nhiều token hơn, nó học nhanh hơn và càng tốt hơn. Chẳng bao lâu, một vài expert nhận phần lớn token, còn các expert khác trở thành tham số lãng phí. Đây chính là động lực "giàu càng giàu thêm" của k-means khi khởi tạo tệ ([[k-Means Clustering]]), và nó còn phá hỏng hiệu quả phần cứng, vì các expert nằm trên những GPU khác nhau và GPU bận nhất quyết định tốc độ chung.

### Loss phụ để cân bằng tải {#the-auxiliary-balancing-loss}
Cách sửa tiêu chuẩn (Switch Transformer, dựa trên GShard) là thêm một loss phụ (auxiliary loss) đạt nhỏ nhất khi tải được chia đều. Trên một batch gồm $$T$$ token, với mỗi expert $$i$$, định nghĩa

- $$f_i$$, tỉ lệ token có lựa chọn hàng đầu là expert $$i$$ (với top-$$k$$: tỉ lệ các lượt định tuyến), là một phép đếm không có gradient;
- $$P_i = \frac{1}{T} \sum_{t} p_i(x_t)$$, xác suất trung bình mà router dành cho expert $$i$$, đại lượng này khả vi.

Loss là

$$
L_{\text{aux}} = \alpha \, E \sum_{i=1}^{E} f_i \, P_i ,
$$

với một hệ số nhỏ ($$\alpha = 10^{-2}$$ trong Switch Transformer).

**Vì sao nó hiệu quả.** Giả sử router nhất quán với chính nó, $$f_i = P_i$$. Khi đó $$\sum_i f_i P_i = \sum_i P_i^2$$, và với $$\sum_i P_i = 1$$ thì tổng bình phương đạt nhỏ nhất tại vector đều. Theo bất đẳng thức Cauchy–Schwarz,

$$
1 = \Big( \sum_{i=1}^{E} P_i \cdot 1 \Big)^2 \le E \sum_{i=1}^{E} P_i^2 ,
$$

nên $$E \sum_i P_i^2 \ge 1$$, dấu bằng xảy ra đúng khi mọi $$P_i = 1/E$$. Hệ số $$E$$ làm cho giá trị khi cân bằng luôn bằng 1 bất kể số expert, nên không cần chỉnh lại $$\alpha$$ khi $$E$$ thay đổi.

**Gradient đi về đâu.** Chỉ $$P_i$$ mang gradient, và

$$
\frac{\partial L_{\text{aux}}}{\partial P_i} = \alpha \, E \, f_i .
$$

Lực đẩy làm giảm xác suất của expert $$i$$ tỉ lệ với số token mà expert đó đang nhận. Các expert quá tải bị đẩy xuống mạnh nhất, các expert rảnh hầu như không bị đẩy, và lực đẩy này tác động qua softmax lên đầu ra router của mọi token.

**Một ví dụ bằng số.** Với $$E = 4$$, tải $$f = (0.50, 0.25, 0.15, 0.10)$$ và xác suất trung bình $$P = (0.40, 0.30, 0.20, 0.10)$$,

$$
E \sum_i f_i P_i = 4 \times (0.200 + 0.075 + 0.030 + 0.010) = 4 \times 0.315 = 1.26,
$$

cao hơn 26% so với giá trị cân bằng là 1, và gradient lớn nhất rơi vào expert 1.

### Các cách cân bằng khác {#other-balancing-schemes}
- **Router z-loss** (ST-MoE): một khoản phạt trên bình phương log-sum-exp của các logit router, giúp giữ logit nhỏ. Logit lớn làm softmax của router kém ổn định khi tính ở độ chính xác thấp ([[Numerical Stability]]); cũng vì lý do này, Switch Transformer tính router ở fp32 ngay cả khi phần còn lại chạy ở bf16 ([[Mixed-Precision Training]]).
- **Expert-choice routing**: đảo ngược việc chọn, để mỗi expert tự chọn các token hàng đầu của nó trong batch. Tải luôn cân bằng nhờ chính cách thiết kế, nhưng một token có thể không được expert nào chọn hoặc được nhiều expert chọn, và lựa chọn phụ thuộc vào các token khác trong batch, điều rất bất tiện khi giải mã tự hồi quy (autoregressive decoding).
- **Cân bằng bằng bias** (DeepSeek-V3): cộng một bias riêng cho từng expert vào các điểm, *chỉ dùng để chọn* top $$k$$; sau mỗi bước, bias được nhích lên với expert thiếu tải và nhích xuống với expert quá tải. Các giá trị cổng vẫn được tính từ điểm không có bias, nên việc cân bằng không "giằng co" với loss mô hình hóa ngôn ngữ qua gradient. DeepSeek-V3 còn chấm điểm mỗi expert bằng một hàm sigmoid riêng thay vì một softmax trên mọi expert, nên điểm của expert này không phụ thuộc vào các expert khác; điểm của những expert được chọn sau đó được chuẩn hóa lại như ở trên. Phần lớn các mô hình theo cách này cũng làm vậy, nhưng DeepSeek-V4 dùng căn bậc hai của softplus, còn ERNIE 4.5 dùng softmax.

## Capacity factor và token bị loại {#capacity-factor-and-dropped-tokens}
Các bộ tăng tốc phần cứng (accelerator) cần tensor có kích thước cố định: mỗi expert xử lý một buffer token có kích thước cố định. Với $$T$$ token, top-$$k$$ và $$E$$ expert, tải trung bình là $$kT/E$$ lượt định tuyến cho mỗi expert, và kích thước buffer được đặt là

$$
C = \mathrm{CF} \cdot \frac{k T}{E},
$$

trong đó **capacity factor** (hệ số dung lượng) CF lớn hơn 1 một chút. Một token được gửi đến một expert đã đầy buffer sẽ bị expert đó **loại** (drop): nó bỏ qua MLP và đi tiếp qua kết nối tắt (residual connection) mà không đổi. Thỉnh thoảng xảy ra thì vô hại, nhưng nếu xảy ra thường xuyên thì sẽ mất thông tin.

<figure class="nb-fig">
<img src="/assets/img/notebook/mixture-of-experts-capacity-factor.svg" alt="Bên trái, một bảng thuật ngữ định nghĩa expert, expert capacity bằng số token mỗi batch chia cho số expert rồi nhân với capacity factor, và capacity factor. Ở giữa, capacity factor 1.0: sáu token có màu trên thiết bị 0 được các mũi tên định tuyến tới ba expert trên các thiết bị 0 đến 2, mỗi expert có hai ô; ba token chọn expert 1, nên một mũi tên được vẽ bằng nét đứt màu đỏ. Bên phải, capacity factor 1.5: mỗi expert có ba ô, mọi token đều vừa, và vài ô còn trống." width="680" loading="lazy">
<figcaption>Hình 3. Capacity factor với định tuyến top-1: sáu token, ba expert trên ba thiết bị. Với CF = 1.0 (ở giữa), mỗi expert có 6/3 = 2 ô; ba token chọn expert 1, nên một token bị tràn (đường nét đứt màu đỏ) và bị loại. Với CF = 1.5 (bên phải), mỗi expert có 3 ô và không token nào bị loại, nhưng các ô trống (màu trắng) là phần đệm (padding) vẫn tốn bộ nhớ và phép tính.
<span class="nb-credit">Nguồn: Fedus, Zoph and Shazeer (2021), <a href="https://arxiv.org/abs/2101.03961">Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity</a>, Fig. 3.</span></figcaption>
</figure>

**CF phải lớn đến đâu?** Lấy $$T = 4096$$ token, $$E = 64$$, $$k = 2$$. Tải trung bình là $$8192 / 64 = 128$$ lượt, và CF = 1.25 cho $$C = 160$$. Ngay cả khi định tuyến ngẫu nhiên đều *hoàn hảo*, tải vẫn dao động: tải của mỗi expert xấp xỉ phân phối nhị thức với độ lệch chuẩn $$\sqrt{8192 \cdot \tfrac{1}{64} \cdot \tfrac{63}{64}} \approx 11.2$$, và expert bận nhất trong 64 expert nằm quanh mức trung bình cộng thêm khoảng $$\sqrt{2 \ln 64} \approx 2.9$$ độ lệch chuẩn. Mô phỏng trường hợp này cho thấy expert bận nhất trung bình nhận khoảng 155 lượt (phân vị thứ 5–95 là 148–164), nên ngay cả định tuyến lý tưởng cũng cần CF ≈ 1.2 thì mới tránh được phần lớn các lần loại token; router thật còn kém đều hơn thế. CF lớn hơn thì lãng phí phép tính và bộ nhớ cho phần đệm; CF nhỏ hơn thì token bị loại. Khi huấn luyện, người ta thường dùng CF từ 1 đến 2, còn khi đánh giá thì dùng giá trị lớn hơn.

Các cài đặt "dropless" (không loại token) tránh được sự đánh đổi này bằng cách cho mỗi expert một số lượng token thay đổi được, dùng phép nhân ma trận theo nhóm (grouped GEMM) hoặc thưa theo khối (block-sparse) thay cho buffer cố định (MegaBlocks là một thiết kế như vậy). Huấn luyện dropless kết hợp với cân bằng tải tốt giờ đã phổ biến.

## Tham số hoạt động và tổng số tham số {#active-versus-total-parameters}
Một mô hình MoE có hai con số tham số:

- **tổng** số tham số: mọi thứ được lưu trữ, tính cả mọi expert, quyết định lượng bộ nhớ;
- tham số **hoạt động** (active): những tham số mà một token đơn lẻ chạm tới (attention, embedding, router và $$k$$ expert ở mỗi lớp), quyết định số FLOP mỗi token, khoảng $$2 \times$$ số tham số hoạt động ở forward pass.

### Tính tay Mixtral 8x7B {#mixtral-8x7b-by-hand}
Mixtral dùng các block kiểu Llama với $$d = 4096$$, 32 lớp, MLP SwiGLU có độ rộng ẩn 14,336, grouped-query attention với 8 head key/value kích thước 128, bộ từ vựng 32,000 token, và $$E = 8$$ expert với $$k = 2$$ ở mọi lớp.

- một expert (SwiGLU, ba ma trận): $$3 \cdot 4096 \cdot 14{,}336 = 176{,}160{,}768$$;
- attention mỗi lớp: $$2 \cdot 4096^2 + 2 \cdot 4096 \cdot 1024 = 41{,}943{,}040$$ (query và đầu ra có kích thước đầy đủ, key và value cho 8 head kích thước 128);
- embedding và ma trận đầu ra: $$2 \cdot 32{,}000 \cdot 4096 \approx 0.26$$B.

Khi đó

$$
\text{total} \approx 32 \, (8 \cdot 176.2\text{M} + 41.9\text{M}) + 0.26\text{B} \approx 46.7\text{B},
$$

$$
\text{active} \approx 32 \, (2 \cdot 176.2\text{M} + 41.9\text{M}) + 0.26\text{B} \approx 12.9\text{B} .
$$

Cái tên "8x7B" gợi ý con số 56B, nhưng attention và embedding được dùng chung, nên tổng chỉ là 46.7B. Mỗi token tốn chi phí xấp xỉ một mô hình dense 13B, trong khi trọng số chiếm bộ nhớ như một mô hình 47B (khoảng 93 GB ở bf16). DeepSeek-V3 còn đẩy tỉ lệ này xa hơn: tổng 671B tham số, 37B tham số hoạt động mỗi token (5.5%, so với 28% của Mixtral). Phần lớn các mô hình mở lớn ra đời sau đó chỉ dùng khoảng 3 đến 10% số tham số của mình cho mỗi token.

### Expert chia nhỏ và expert dùng chung {#fine-grained-and-shared-experts}
Nên chia một ngân sách tham số expert cố định như thế nào? DeepSeekMoE chủ trương dùng **nhiều expert nhỏ**. Tách mỗi expert trong 16 expert thành 4 expert có độ rộng bằng một phần tư, rồi gửi mỗi token đến 8 trong 64 expert thay vì 2 trong 16: số tham số và FLOP không đổi, nhưng số tổ hợp expert có thể có tăng từ $$\binom{16}{2} = 120$$ lên $$\binom{64}{8} \approx 4.4 \times 10^9$$, nên các expert có thể chuyên môn hóa tinh tế hơn. Một **expert dùng chung** (shared expert) mà token nào cũng luôn đi qua có thể chứa kiến thức chung (cú pháp, các từ hay gặp), nếu không có nó thì expert được định tuyến nào cũng phải tự học lại những kiến thức đó. Đây hiện là cách bố trí thông dụng: từ một trăm expert nhỏ trở lên ở mỗi lớp, vài expert được chọn cho mỗi token, thường kèm thêm một expert dùng chung.

### Các expert học được gì {#what-experts-learn}
Chữ "expert" (chuyên gia) gợi ý các chủ đề. Ở Mixtral, sự chuyên môn hóa chủ yếu ở mức nông: việc định tuyến tương quan với loại token, cú pháp và vị trí nhiều hơn là với lĩnh vực nội dung, và trong phân tích của chính bài báo, cách gán expert nhìn chung khá giống nhau giữa các lĩnh vực như bài báo arXiv, văn bản sinh học và triết học. Các mô hình có nhiều expert nhỏ chuyên môn hóa rõ hơn. Ở OLMoE (64 expert mỗi lớp, huấn luyện từ đầu), một số expert được dùng nhiều hơn hoặc ít hơn hẳn mức ngẫu nhiên khi gặp bài báo arXiv hay mã nguồn GitHub, và DeepSeek-V3 cho biết sự phân hóa theo lĩnh vực rõ hơn khi cân bằng tải bằng bias thay vì bằng loss phụ. Dù vậy, các expert vẫn là một cách rẻ để tăng năng lực cho mô hình, chứ không phải những "chuyên gia" có thể diễn giải dễ dàng.

<figure class="nb-fig">
<img src="/assets/img/notebook/mixture-of-experts-mixtral-routing.png" alt="Ba mẫu văn bản: code Python cho một lớp MoE, các câu hỏi toán kèm đáp án, và một câu hỏi trắc nghiệm vật lý bằng tiếng Anh; nền của mỗi token được tô màu theo expert mà nó được gửi tới ở lớp 31. Trong đoạn code, phần thụt lề ở đầu mỗi dòng gần như đều cùng một màu vàng." width="400" loading="lazy">
<figcaption>Hình 4. Router làm gì trong thực tế: các token của ba văn bản (code Python, bài toán, văn xuôi tiếng Anh) được tô màu theo expert đầu tiên mà chúng được gửi tới, ở lớp cuối cùng của Mixtral 8x7B. Cách gán bám theo loại token nhiều hơn là chủ đề: phần thụt lề ở đầu mỗi dòng code gần như lần nào cũng đến cùng một expert, và những từ lặp lại như “Question” thường được định tuyến giống nhau, bất kể chủ đề là gì.
<span class="nb-credit">Nguồn: phỏng theo Jiang et al. (2024), <a href="https://arxiv.org/abs/2401.04088">Mixtral of Experts</a>, Fig. 8 (chỉ lấy cột lớp 31). CC BY 4.0.</span></figcaption>
</figure>

### Chất lượng tính trên FLOP, không phải trên tham số {#quality-per-flop-not-per-parameter}
Với cùng lượng tính toán khi huấn luyện, mô hình MoE đạt loss thấp hơn mô hình dense, và thêm expert vẫn có ích dù lợi ích giảm dần; đó là lý do phần lớn các mô hình rất lớn đều thưa ([[Pretraining and Scaling Laws]]). Còn khi so ở cùng *tổng* số tham số, mô hình dense thường tốt hơn, vì mọi tham số đều thấy mọi token. Cách so sánh công bằng tùy thuộc vào tài nguyên nào đang khan hiếm: nếu thiếu FLOP thì MoE có lợi, nếu thiếu bộ nhớ thì dense có lợi.

## Song song expert {#expert-parallelism}
Với hàng chục expert ở mỗi lớp, các expert không vừa trên một GPU, và nếu nhân bản chúng thì sẽ phí mất lợi ích của tính thưa. **Song song expert** (expert parallelism) đặt các expert khác nhau lên các GPU khác nhau. Khi đó mỗi lớp MoE chạy theo bốn bước:

1. định tuyến: mỗi GPU tính đầu ra router cho các token của riêng nó;
2. **dispatch** (phân phát): một phép all-to-all gửi vector ẩn của mỗi token đến các GPU đang giữ những expert mà token đó đã chọn ([[Collective Communication]]);
3. tính toán: mỗi GPU chạy các expert của mình trên những token nó nhận được;
4. **combine** (gộp lại): một phép all-to-all thứ hai trả các đầu ra về, rồi chúng được nhân trọng số $$g_i$$ và cộng lại.

Vector $$d$$ chiều của mỗi token đi đến $$k$$ expert rồi quay về. Với $$d = 4096$$, $$k = 2$$ và bf16, lượng dữ liệu là $$2 \cdot 2 \cdot 4096 \cdot 2 = 32{,}768$$ byte, tức 32 KiB mỗi token cho mỗi lớp MoE, đi qua all-to-all, phép giao tiếp tập thể gây áp lực lên mạng nhiều nhất vì GPU nào cũng phải nói chuyện với mọi GPU khác. Vì vậy song song expert thường được giữ trong phạm vi một miền NVLink nhanh, và các cài đặt tốt sẽ cho all-to-all chạy chồng lên phần tính toán. Mất cân bằng tải gây hại hai lần ở đây: GPU giữ những expert bận nhất xong sau cùng, và mọi GPU khác phải chờ.

Các lớp attention vốn dense được song song hóa như thường lệ bằng song song dữ liệu, song song tensor và song song pipeline ([[Data Parallelism]], [[Tensor and Pipeline Parallelism]]); song song expert là chiều thứ tư, chỉ áp dụng cho các lớp MoE.

## Triển khai mô hình MoE {#serving-an-moe-model}
Khi suy luận (inference), tính thưa tiết kiệm FLOP nhưng không tiết kiệm bộ nhớ: mọi expert đều phải nằm sẵn trong bộ nhớ, vì token tiếp theo có thể cần bất kỳ expert nào. Trong lúc giải mã (decoding), công việc thường bị giới hạn bởi bộ nhớ ([[Inference Serving]]): thời gian mỗi bước là thời gian đọc những trọng số được dùng tới. Một token đơn lẻ chỉ đọc $$k$$ expert của nó, và đó là lợi thế của MoE. Tuy nhiên, một batch gồm $$B$$ token sẽ chạm tới hợp của tất cả các expert mà chúng chọn. Nếu mỗi token chọn $$k$$ trong $$E$$ expert một cách gần như ngẫu nhiên, thì số expert khác nhau được chạm tới có kỳ vọng là

$$
E \left( 1 - \Big( 1 - \frac{k}{E} \Big)^{B} \right) .
$$

Với Mixtral ($$E = 8$$, $$k = 2$$), con số này là 2 expert khi $$B = 1$$, 5.5 khi $$B = 4$$ và 7.9 khi $$B = 16$$: chỉ cần batch lớn hơn một chút là gần như mọi expert đều bị đọc ở mỗi bước, và bước giải mã tốn lưu lượng bộ nhớ gần bằng một mô hình dense có kích thước bằng tổng số tham số. Vì vậy MoE được phục vụ hiệu quả nhất khi batch lớn và có song song expert, lúc đó expert nào cũng có đủ token để bị giới hạn bởi tính toán (compute-bound); đây cũng là cách các mô hình MoE lớn được triển khai.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một router top-2 trên 4 expert cho ra logit $$s = (0.0, 2.0, 1.0, -1.0)$$. Những expert nào được chạy, với trọng số cổng bao nhiêu?</summary>

Expert 2 và 3 có hai logit lớn nhất. Chuẩn hóa lại trên hai expert này, $$g_2 = e^{2}/(e^{2} + e^{1}) = 1/(1 + e^{-1}) \approx 0.731$$ và $$g_3 \approx 0.269$$. Chỉ hiệu của hai logit được chọn là quan trọng.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Nếu không có loss cân bằng, vì sao việc định tuyến có xu hướng dồn hết vào một vài expert?</summary>

Đó là vòng lặp "giàu càng giàu thêm": một expert tình cờ tốt hơn một chút lúc đầu sẽ nhận nhiều token hơn, nên học nhanh hơn, càng tốt hơn và càng hút thêm token. Các expert khác trở thành tham số lãng phí, và GPU chứa các expert bận rộn quyết định tốc độ của tất cả (xem [Cân bằng tải](#load-balancing)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Mixtral 8x7B tốn lượng tính toán cho mỗi token gần bằng một mô hình dense 13B. Nó có vừa với một GPU chỉ vừa đủ chứa một mô hình dense 13B không?</summary>

Không. Mọi expert đều phải nằm trong bộ nhớ, vì token tiếp theo có thể được gửi tới bất kỳ expert nào, nên bộ nhớ tính theo tổng khoảng 46.7B tham số, tức khoảng 93 GB ở dạng bf16. Tính thưa tiết kiệm FLOP chứ không tiết kiệm bộ nhớ (xem [Tham số hoạt động và tổng số tham số](#active-versus-total-parameters)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một batch 2,048 token đi qua một lớp MoE có 16 expert, định tuyến top-2 và capacity factor 1.25. Buffer của mỗi expert chứa được bao nhiêu chỗ cho token?</summary>

Tải trung bình là $$kT/E = 2 \cdot 2048 / 16 = 256$$ chỗ, nên $$C = 1.25 \cdot 256 = 320$$. Một token được gửi tới expert đã đầy 320 chỗ sẽ bị loại và chỉ đi qua kết nối tắt (residual connection).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với định tuyến top-1, vì sao Switch Transformer nhân đầu ra của expert với xác suất thô $$p_i$$ của router chứ không dùng trọng số cổng đã chuẩn hóa lại?</summary>

Chuẩn hóa lại trên một expert duy nhất luôn cho $$g = 1$$, một hằng số, nên router sẽ không nhận được gradient nào. Với $$y = p_i \, \mathrm{FFN}_i(x)$$, loss có thể tăng hoặc giảm $$p_i$$ tùy theo expert được chọn có ích hay không.

</details>

## Tìm hiểu thêm {#learn-more}
- Shazeer et al., [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538): cổng top-$$k$$, cổng có nhiễu và các loss cân bằng đầu tiên.
- Fedus, Zoph and Shazeer, [Switch Transformers](https://arxiv.org/abs/2101.03961): định tuyến top-1, loss cân bằng $$f_i P_i$$, capacity factor và việc chỉ tính router ở fp32.
- Lepikhin et al., [GShard](https://arxiv.org/abs/2006.16668): Transformer MoE top-2 được huấn luyện với song song expert.
- Jiang et al., [Mixtral of Experts](https://arxiv.org/abs/2401.04088): kiến trúc đã tính ở trên và phân tích về định tuyến.
- Dai et al., [DeepSeekMoE](https://arxiv.org/abs/2401.06066): expert chia nhỏ và expert dùng chung. Điểm sigmoid và cách cân bằng bằng bias nằm trong [báo cáo DeepSeek-V3](https://arxiv.org/abs/2412.19437).
- Muennighoff et al., [OLMoE](https://arxiv.org/abs/2409.02060): một MoE mở hoàn toàn, với các thí nghiệm ablation cho những lựa chọn thiết kế này và phần phân tích xem các expert của nó chuyên về gì.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): phần song song expert, và cách nó kết hợp với các chiều song song khác.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): bài giảng về mixture of experts.
