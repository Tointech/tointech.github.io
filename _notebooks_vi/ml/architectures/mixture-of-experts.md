---
title: Mixture of Experts
updated: 2027-01-02
order: 7
tags: [architectures, scaling]
aliases: [MoE, Sparse MoE, Expert Routing]
---
> **Vì sao quan trọng?** Trong [[Transformer]] thông thường, gọi là **dense**, mọi tham số đều được dùng cho mọi token, nên mô hình có số tham số gấp đôi cần số phép tính cho mỗi token gấp đôi. Lớp mixture-of-experts (MoE) thay MLP duy nhất trong một khối bằng nhiều MLP, gọi là các expert, và một router nhỏ chỉ gửi mỗi token đến một vài expert. Nhờ vậy mô hình lưu được nhiều tham số hơn hẳn, và cùng với chúng là nhiều điều đã học hơn, mà không cần thêm phép tính cho mỗi token. Các mô hình ngôn ngữ mở Mixtral, DeepSeek-V3 và phần lớn các mô hình mở lớn nhất từ đó đến nay được xây theo cách này.

**Cần biết trước:** [[Transformer]] · [[Softmax]] · [[Neural Networks]] · [[Gaussian Mixture Models and EM]]<br>**Đọc tiếp:** [[Pretraining and Scaling Laws]] · [[Tensor and Pipeline Parallelism]] · [[Collective Communication]] · [[Inference Serving]]
{: .nb-path}

## Thêm tham số mà không thêm phép tính {#more-parameters-without-more-compute}
Tham số của một Transformer nằm ở đâu? Với vector token gồm $$d$$ con số, một khối có khoảng $$4d^2$$ tham số trong attention và $$8d^2$$ trong MLP ([[Transformer]]), nên hai phần ba số tham số nằm ở các MLP. Trong mô hình dense, mỗi tham số được dùng một lần cho mỗi token, cho một phép nhân và một phép cộng. Vì vậy với $$N$$ tham số, tính đầu ra cho một token tốn khoảng $$2N$$ FLOP, tức phép cộng và phép nhân ([[FLOPs and Memory of a Transformer]]). Nhiều tham số hơn luôn kéo theo nhiều phép tính hơn.

Có nhất thiết phải như vậy không? Một token trong file Python và một token trong một bài thơ tiếng Pháp có lẽ cần những kiến thức khác nhau. Nếu MLP được chia thành các "expert" (chuyên gia) và mỗi token chỉ ghé qua những expert liên quan, ta có thể lưu nhiều tham số hơn hẳn mà chỉ tốn phép tính của một vài expert. Việc chỉ chạy những phần của mạng mà một đầu vào cần đến gọi là **tính toán có điều kiện** (conditional computation). Mixture of experts là dạng được dùng nhiều nhất trong các mô hình ngôn ngữ lớn.

Ý tưởng này đã có từ lâu. Jacobs, Jordan, Nowlan và Hinton (1991) huấn luyện vài "expert cục bộ" cùng một mạng cổng (gating network) để lấy trọng số cho đầu ra của chúng, một phiên bản học được của các mixture model trong [[Gaussian Mixture Models and EM]]. Cổng của họ là cổng mềm: mọi expert đều chạy trên mọi đầu vào và nhận một trọng số lớn hơn 0, nên chẳng tiết kiệm được phép tính nào. Phiên bản ngày nay làm cho cổng trở nên **thưa** (sparse): phần lớn expert nhận trọng số 0 và không được chạy. Shazeer và cộng sự (2017) đặt một lớp như vậy, có hàng nghìn expert mà mỗi token chỉ chạy qua vài expert, vào giữa các lớp của một LSTM ([[RNN]]). Hai mô hình của Google, GShard (2020) và Switch Transformer (2021), đưa nó vào Transformer, nơi nó thay thế MLP.

<figure class="nb-fig">
<img src="/assets/img/notebook/mixture-of-experts-shazeer-scaling.png" alt="Hai đồ thị đường thang log của perplexity trên tập test. Bên trái, theo số tham số mô hình từ 10 triệu đến 10 tỉ với lượng tính toán cố định: một điểm baseline ở gần 45, các mô hình MoE phẳng giảm từ 45 xuống khoảng 36, các mô hình MoE phân cấp tiếp tục giảm xuống khoảng 34. Bên phải, theo ngân sách tính toán từ khoảng 2 triệu đến 150 triệu phép tính mỗi bước thời gian: các mô hình LSTM giảm từ khoảng 54 xuống 35, các mô hình MoE nằm thấp hơn hẳn, từ khoảng 34 xuống 28." width="680" loading="lazy">
<figcaption>Hình 1. MoE thưa quy mô lớn đầu tiên, được thử trên một bộ văn bản chuẩn gồm 1 tỉ từ. Perplexity cho biết trung bình mô hình đang phân vân giữa bao nhiêu từ có khả năng như nhau, nên càng thấp càng tốt. Bên trái: với chi phí cố định khoảng 8 triệu phép tính mỗi token, tăng từ 4 lên 4,096 expert làm số tham số tăng vài trăm lần và giảm perplexity trên tập test từ khoảng 45 xuống 34. Bên phải: ở mọi mức ngân sách tính toán, các mô hình MoE 4 tỉ tham số (xanh lá) đều thắng các LSTM dense (xanh dương) có cùng chi phí.
<span class="nb-credit">Nguồn: Shazeer et al. (2017), <a href="https://arxiv.org/abs/1701.06538">Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer</a>, Fig. 2.</span></figcaption>
</figure>

## Lớp MoE {#the-moe-layer}
Một lớp MoE có $$E$$ expert $$\mathrm{FFN}_1, \dots, \mathrm{FFN}_E$$ (FFN là viết tắt của feedforward network, mạng truyền thẳng). Mỗi expert là một MLP Transformer bình thường với trọng số riêng. **Router**, còn gọi là cổng (gate), là một ma trận học được duy nhất $$W_r$$, có một hàng gồm $$d$$ con số cho mỗi expert. Gọi $$x$$ là vector của một token, gồm $$d$$ con số. Lớp này tính:

1. các điểm số (logit) của router $$s = W_r x$$, mỗi expert một điểm;
2. xác suất của router $$p = \mathrm{softmax}(s)$$ ([[Softmax]]);
3. tập $$\mathcal{T}$$ gồm $$k$$ expert có $$p_i$$ lớn nhất (top-$$k$$: $$k = 1$$ hoặc $$2$$ khi có ít expert lớn, thường từ 4 đến 10 khi có từ 100 expert nhỏ trở lên);
4. đầu ra, một tổng có trọng số trên các expert được chọn

$$
y = \sum_{i \in \mathcal{T}} g_i \, \mathrm{FFN}_i(x), \qquad g_i = \frac{p_i}{\sum_{j \in \mathcal{T}} p_j} .
$$

Chỉ $$k$$ expert được chọn mới được tính; $$E - k$$ expert còn lại không tốn gì với token này. Các trọng số cổng $$g_i$$ là xác suất của các expert được chọn chia cho tổng của chúng, nên cộng lại bằng 1. Việc này gọi là chuẩn hóa lại. (Chuẩn hóa lại sau bước top-$$k$$ cũng giống như lấy softmax chỉ trên $$k$$ logit được chọn, và Mixtral viết theo cách đó.) Lớp này nằm ở chỗ của MLP trong khối, nên đầu ra $$y$$ của nó được kết nối tắt cộng vào vector của token, giống như đầu ra của MLP trước đây. Có mô hình dùng lớp MoE ở mọi block (Mixtral), có mô hình chỉ dùng xen kẽ, cứ hai block một lớp (GShard, Switch), hoặc dùng ở mọi block trừ vài block đầu (DeepSeek-V3).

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
Lấy $$E = 8$$, $$k = 2$$ và logit của router $$s = (0.2, 2.0, -0.5, 0.1, 1.5, -1.0, 0.3, 0.0)$$. Các con số được chọn cho ví dụ này. Để áp dụng softmax, ta tính $$e^{s_i}$$ cho từng logit, chẳng hạn $$e^{2.0} = 7.389$$ với expert 2 và $$e^{1.5} = 4.482$$ với expert 5. Cả tám giá trị có tổng 17.52. Chia cho tổng này được $$p_2 = 7.389/17.52 = 0.422$$, và tất cả là

$$
p = (0.070,\ 0.422,\ 0.035,\ 0.063,\ 0.256,\ 0.021,\ 0.077,\ 0.057) .
$$

Hai expert đứng đầu là expert 2 và 5, với $$p_2 + p_5 = 0.678$$. Chuẩn hóa lại,

$$
g_2 = \frac{0.422}{0.678} = 0.622, \qquad g_5 = \frac{0.256}{0.678} = 0.378,
$$

và đầu ra là $$y = 0.622 \, \mathrm{FFN}_2(x) + 0.378 \, \mathrm{FFN}_5(x)$$. Vì $$g_2 = e^{2.0} / (e^{2.0} + e^{1.5}) = 1 / (1 + e^{-0.5})$$, nên chỉ *hiệu* của hai logit được chọn, $$2.0 - 1.5 = 0.5$$, mới ảnh hưởng đến tỉ lệ trộn. Các logit 3.0 và 2.5 sẽ cho cùng trọng số.

### Router học như thế nào {#how-the-router-learns}
Một expert hoặc nằm trong tập $$\mathcal{T}$$, hoặc không. Thay đổi logit một chút xíu thường không làm điều này thay đổi, nên bản thân việc chọn không có gradient hữu ích. Router học thông qua các trọng số cổng. Đầu ra $$y$$ thay đổi một chút khi $$g_i$$ thay đổi một chút, nên gradient của loss cho router biết expert nào trong số đã chọn nên có trọng số lớn hơn, expert nào nhỏ hơn. Một expert có ích được tăng logit và được chọn thường xuyên hơn. Một expert gây hại bị giảm logit và sau đủ số lần cập nhật sẽ không còn được chọn cho những token như vậy. Vậy router chỉ học được từ những expert nó đã thử.

Điều này dẫn đến một hệ quả khi $$k = 1$$. Nếu chuẩn hóa lại, expert duy nhất được chọn luôn có $$g = 1$$, một hằng số, và router sẽ không nhận được gradient nào. Vì vậy Switch Transformer, vốn dùng $$k = 1$$, nhân với chính xác suất đó mà không chuẩn hóa lại, $$y = p_i \, \mathrm{FFN}_i(x)$$. Nếu đầu ra của expert $$i$$ có ích, gradient sẽ tăng $$p_i$$. Với $$k \ge 2$$ thì cả hai dạng đều dùng được, vì router có thể so sánh các expert nó đã chạy.

Shazeer và cộng sự còn thêm nhiễu Gauss ngẫu nhiên vào các logit trước khi chọn top $$k$$ ("noisy top-$$k$$ gating"). Khi hai expert có logit gần bằng nhau, nhiễu làm cho lúc thì expert này, lúc thì expert kia được chọn, nên cả hai đều được thử. Các mô hình về sau chủ yếu dùng các loss cân bằng ở dưới thay cho cách này.

## Cân bằng tải {#load-balancing}
Nếu không có biện pháp ngăn chặn, router rốt cuộc chỉ dùng một vài expert. Đầu quá trình huấn luyện, tình cờ có một expert tốt hơn một chút. Router gửi cho nó nhiều token hơn, nên nó được huấn luyện nhiều hơn và càng tốt hơn. Chẳng bao lâu, một vài expert nhận phần lớn token, còn tham số của các expert khác bị lãng phí. (Điều tương tự xảy ra trong [[k-Means Clustering]] khi một tâm cụm đặt sai chỗ không bao giờ nhận được điểm nào.) Nó cũng làm phần cứng chậm đi. Các expert được chia ra nhiều GPU, và mọi GPU phải chờ GPU có các expert nhận nhiều token nhất.

### Loss phụ để cân bằng tải {#the-auxiliary-balancing-loss}
Cách khắc phục tiêu chuẩn đến từ Switch Transformer, dựa trên GShard. Nó thêm vào loss huấn luyện một số hạng thứ hai, gọi là **loss phụ** (auxiliary loss), tăng lên khi một vài expert nhận phần lớn token. Lấy một batch gồm $$T$$ token và tính cho mỗi expert $$i$$

- $$f_i$$, tỉ lệ token được gửi đến expert $$i$$. Với top-$$k$$, mỗi token có $$k$$ lượt chọn, và $$f_i$$ là tỉ lệ trong tất cả $$kT$$ lượt chọn. Đây là một phép đếm nên không có gradient.
- $$P_i = \frac{1}{T} \sum_{t} p_i(x_t)$$, xác suất của expert $$i$$ do router tính ra, lấy trung bình trên các token $$x_t$$ của batch. Đại lượng này có gradient.

Loss phụ là

$$
L_{\text{aux}} = \alpha \, E \sum_{i=1}^{E} f_i \, P_i ,
$$

trong đó hệ số nhỏ $$\alpha$$ quyết định việc cân bằng quan trọng đến đâu so với lỗi dự đoán ($$\alpha = 10^{-2}$$ trong Switch Transformer).

**Ba trường hợp bằng số.** Lấy $$E = 4$$ expert và xét $$E \sum_i f_i P_i$$, tức loss khi chưa nhân $$\alpha$$.

- Cân bằng hoàn hảo: mọi $$f_i$$ và mọi $$P_i$$ đều là 0.25, nên tổng có 4 số hạng $$0.25 \times 0.25$$, và với hệ số $$E = 4$$, kết quả là $$4 \times 4 \times 0.0625 = 1$$.
- Dồn hết về một chỗ: một expert có $$f_i = P_i = 1$$ còn các expert khác là 0, cho $$4 \times 1 = 4$$.
- Ở giữa: tải $$f = (0.50, 0.25, 0.15, 0.10)$$ và xác suất trung bình $$P = (0.40, 0.30, 0.20, 0.10)$$ cho

$$
E \sum_i f_i P_i = 4 \times (0.200 + 0.075 + 0.030 + 0.010) = 4 \times 0.315 = 1.26,
$$

cao hơn 26% so với giá trị khi cân bằng.

**Gradient đi về đâu.** Chỉ $$P_i$$ mang gradient, và

$$
\frac{\partial L_{\text{aux}}}{\partial P_i} = \alpha \, E \, f_i .
$$

Lực đẩy làm giảm xác suất của expert $$i$$ tỉ lệ với số token mà expert đó đang nhận. Trong trường hợp cuối ở trên, expert 1 bị đẩy xuống mạnh gấp năm lần expert 4 (0.50 so với 0.10). Vì $$P_i$$ là trung bình của các xác suất softmax, gradient đi tiếp qua softmax và thay đổi logit của mọi token trong batch.

**Vì sao cân bằng cho giá trị nhỏ nhất.** Để đơn giản, giả sử mỗi expert nhận token tỉ lệ với xác suất trung bình của nó, $$f_i = P_i$$. Khi đó $$\sum_i f_i P_i = \sum_i P_i^2$$. Các $$P_i$$ có tổng bằng 1. Bất đẳng thức Cauchy–Schwarz nói rằng tích vô hướng không vượt quá tích hai độ dài. Áp dụng cho hai vector $$(P_1, \dots, P_E)$$ và $$(1, \dots, 1)$$ rồi bình phương hai vế:

$$
1 = \Big( \sum_{i=1}^{E} P_i \cdot 1 \Big)^2 \le E \sum_{i=1}^{E} P_i^2 ,
$$

nên $$E \sum_i P_i^2 \ge 1$$, dấu bằng xảy ra đúng khi mọi $$P_i = 1/E$$. Hệ số $$E$$ làm cho giá trị khi cân bằng luôn bằng 1 bất kể số expert, nên không cần chỉnh lại $$\alpha$$ khi $$E$$ thay đổi.

### Các cách cân bằng khác {#other-balancing-schemes}
- **Router z-loss** (từ mô hình ST-MoE): một khoản phạt trên $$\big(\log \sum_i e^{s_i}\big)^2$$, giúp giữ logit của router nhỏ. Mô hình thường được tính bằng số 16-bit, chỉ có 2 hoặc 3 chữ số đúng. Với logit lớn, sai số làm tròn cũng lớn, và hàm mũ trong softmax khuếch đại nó lên ([[Numerical Stability]]). Cũng vì lý do này, Switch Transformer tính router bằng số 32-bit (fp32) ngay cả khi phần còn lại dùng 16 bit (bf16, xem [[Mixed-Precision Training]]).
- **Expert-choice routing**: ở đây các expert là bên chọn. Mỗi expert lấy cùng một số token từ batch, là những token có điểm cao nhất đối với nó. Khi đó tải luôn bằng nhau, nhưng một token có thể không được expert nào chọn hoặc được nhiều expert chọn. Lựa chọn còn phụ thuộc vào các token khác trong batch, kể cả những token đứng sau. Đó là vấn đề khi mô hình viết văn bản từng token một, vì các token đứng sau chưa tồn tại.
- **Cân bằng bằng bias** (DeepSeek-V3): mỗi expert có thêm một con số, gọi là bias, được cộng vào điểm của nó *chỉ khi chọn* top $$k$$. Sau mỗi bước huấn luyện, bias được tăng một chút với những expert nhận quá ít token và giảm một chút với những expert nhận quá nhiều. Các trọng số cổng vẫn được tính từ điểm không có bias. Vì vậy không có số hạng loss thứ hai nào mà gradient của nó có thể kéo trọng số ra xa các dự đoán tốt. DeepSeek-V3 còn thay softmax: mỗi điểm đi qua một hàm [[Sigmoid]] riêng, nên điểm của expert này không phụ thuộc vào các expert khác. Điểm của những expert được chọn sau đó được chuẩn hóa lại như ở trên. Phần lớn các mô hình dùng lại cách này cũng làm vậy. Hai ngoại lệ là DeepSeek-V4, dùng $$\sqrt{\log(1 + e^{s_i})}$$ (căn bậc hai của hàm softplus), và ERNIE 4.5, dùng softmax.

## Capacity factor và token bị loại {#capacity-factor-and-dropped-tokens}
GPU và các chip tương tự tính nhanh nhất khi biết trước kích thước của mọi ma trận. Vì vậy nhiều cài đặt cho mỗi expert một **buffer**, tức một bảng có số chỗ cố định, mỗi chỗ cho một token. $$T$$ token, mỗi token chọn $$k$$ expert, cần tổng cộng $$kT$$ chỗ, trung bình là $$kT/E$$ cho mỗi expert. Kích thước của mỗi buffer được đặt là

$$
C = \mathrm{CF} \cdot \frac{k T}{E},
$$

trong đó **capacity factor** (hệ số dung lượng) CF lớn hơn 1 một chút. Một token được gửi đến một expert đã đầy buffer sẽ bị expert đó **loại** (drop): expert đó không cộng gì vào vector của token. Nếu cả $$k$$ expert của nó đều đầy, token đi qua lớp này mà không đổi, theo kết nối tắt (residual connection). Nếu chỉ vài token gặp cảnh này thì ít hại. Nếu xảy ra thường xuyên, nhiều token không được xử lý như cần thiết, và dự đoán kém đi.

<figure class="nb-fig">
<img src="/assets/img/notebook/mixture-of-experts-capacity-factor.svg" alt="Bên trái, một bảng thuật ngữ định nghĩa expert, expert capacity bằng số token mỗi batch chia cho số expert rồi nhân với capacity factor, và capacity factor. Ở giữa, capacity factor 1.0: sáu token có màu trên thiết bị 0 được các mũi tên định tuyến tới ba expert trên các thiết bị 0 đến 2, mỗi expert có hai ô; ba token chọn expert 1, nên một mũi tên được vẽ bằng nét đứt màu đỏ. Bên phải, capacity factor 1.5: mỗi expert có ba ô, mọi token đều vừa, và vài ô còn trống." width="680" loading="lazy">
<figcaption>Hình 3. Capacity factor với định tuyến top-1: sáu token, ba expert trên ba thiết bị. Với CF = 1.0 (ở giữa), mỗi expert có 6/3 = 2 ô; ba token chọn expert 1, nên một token bị tràn (đường nét đứt màu đỏ) và bị loại. Với CF = 1.5 (bên phải), mỗi expert có 3 ô và không token nào bị loại, nhưng các ô trống (màu trắng) là phần đệm (padding) vẫn tốn bộ nhớ và phép tính.
<span class="nb-credit">Nguồn: Fedus, Zoph and Shazeer (2021), <a href="https://arxiv.org/abs/2101.03961">Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity</a>, Fig. 3.</span></figcaption>
</figure>

**CF phải lớn đến đâu?** Lấy $$T = 4096$$ token, $$E = 64$$, $$k = 2$$.

1. Các token có $$2 \cdot 4096 = 8192$$ lượt chọn, nên tải trung bình là $$8192 / 64 = 128$$ chỗ cho mỗi expert. Với CF = 1, buffer chứa đúng 128.
2. Tải không bao giờ đều tuyệt đối. Giả sử mỗi lượt chọn rơi vào expert nào cũng với cùng xác suất 1/64. Khi đó tải của một expert giống như số lần thành công trong 8192 lần thử với xác suất thành công 1/64 (phân phối nhị thức). Độ lệch chuẩn của nó là $$\sqrt{8192 \cdot \tfrac{1}{64} \cdot \tfrac{63}{64}} \approx 11.2$$.
3. Điều quan trọng là expert bận nhất trong 64 expert. Theo quy tắc ước lượng, số lớn nhất trong $$m$$ số ngẫu nhiên như vậy bằng trung bình cộng thêm khoảng $$\sqrt{2 \ln m}$$ độ lệch chuẩn, ở đây là $$\sqrt{2 \ln 64} \approx 2.9$$. Kết quả là $$128 + 2.9 \cdot 11.2 \approx 160$$. Mô phỏng trường hợp này cho trung bình khoảng 155 chỗ, và từ 148 đến 164 trong 90% số lần chạy.
4. Vậy ngay cả khi chọn hoàn toàn ngẫu nhiên, expert bận nhất cần khoảng $$155/128 \approx 1.2$$ lần tải trung bình. CF = 1.25 cho $$C = 1.25 \cdot 128 = 160$$ chỗ, tránh được phần lớn các lần loại token.

Router thật còn kém đều hơn thế. CF lớn hơn thì lãng phí phép tính và bộ nhớ cho phần đệm; CF nhỏ hơn thì token bị loại. Khi huấn luyện, người ta thường dùng CF từ 1 đến 2, còn khi đánh giá thì dùng giá trị lớn hơn.

Các cài đặt "dropless" (không loại token), chẳng hạn MegaBlocks, tránh được lựa chọn này. Chúng không có buffer cố định. Các phép nhân ma trận đặc biệt cho phép mỗi expert xử lý đúng những token nó nhận được, dù nhiều hay ít. Huấn luyện không loại token, kết hợp với một trong các cách cân bằng ở trên, giờ đã phổ biến.

## Tham số hoạt động và tổng số tham số {#active-versus-total-parameters}
Một mô hình MoE có hai con số tham số:

- **tổng** số tham số: mọi thứ được lưu trữ, tính cả mọi expert, quyết định lượng bộ nhớ;
- tham số **hoạt động** (active): những tham số mà một token đơn lẻ chạm tới (attention, embedding, router và $$k$$ expert ở mỗi lớp), quyết định số phép tính mỗi token, khoảng 2 FLOP cho mỗi tham số hoạt động.

### Tính tay Mixtral 8x7B {#mixtral-8x7b-by-hand}
Mixtral 8x7B có 32 lớp, vector token gồm $$d = 4096$$ con số, và bộ từ vựng 32,000 token. Mỗi lớp có $$E = 8$$ expert và dùng $$k = 2$$ trong số đó cho mỗi token. Mỗi expert là một SwiGLU, tức MLP có ba ma trận ([[Transformer]]), với độ rộng ẩn 14,336. Trong attention, vài head query dùng chung một head key/value; có 8 head key/value kích thước 128, nên key và value có $$8 \cdot 128 = 1024$$ con số mỗi token ([[Attention]]).

- một expert (SwiGLU, ba ma trận): $$3 \cdot 4096 \cdot 14{,}336 = 176{,}160{,}768$$;
- attention mỗi lớp: $$2 \cdot 4096^2 + 2 \cdot 4096 \cdot 1024 = 41{,}943{,}040$$ ($$W_Q$$ và $$W_O$$ có kích thước $$4096 \times 4096$$, $$W_K$$ và $$W_V$$ có kích thước $$4096 \times 1024$$);
- embedding và ma trận đầu ra: $$2 \cdot 32{,}000 \cdot 4096 \approx 0.26$$B.

Tính theo triệu (M) và tỉ (B), tổng (total) tính cả 8 expert mỗi lớp, còn số hoạt động (active) chỉ tính 2:

$$
\text{total} \approx 32 \, (8 \cdot 176.2\text{M} + 41.9\text{M}) + 0.26\text{B} \approx 46.7\text{B},
$$

$$
\text{active} \approx 32 \, (2 \cdot 176.2\text{M} + 41.9\text{M}) + 0.26\text{B} \approx 12.9\text{B} .
$$

Cái tên "8x7B" gợi ý con số 56 tỉ. Nhưng chỉ các MLP có 8 bản; attention và embedding chỉ có một bản, nên tổng là 46.7 tỉ. Mỗi token cần số phép tính xấp xỉ một mô hình dense 13 tỉ tham số. Nhưng trọng số chiếm bộ nhớ như của một mô hình 47 tỉ tham số, khoảng 93 GB với 2 byte mỗi số. DeepSeek-V3 còn đẩy tỉ lệ này xa hơn: tổng 671B tham số, 37B tham số hoạt động mỗi token (5.5%, so với 28% của Mixtral). Phần lớn các mô hình mở lớn ra đời sau đó chỉ dùng khoảng 3 đến 10% số tham số của mình cho mỗi token.

### Expert chia nhỏ và expert dùng chung {#fine-grained-and-shared-experts}
Với cùng số tham số, nên có ít expert lớn hay nhiều expert nhỏ? Các tác giả của DeepSeekMoE chủ trương dùng **nhiều expert nhỏ**. Lấy 16 expert, mỗi token dùng 2. Tách mỗi expert thành 4 expert có độ rộng ẩn bằng một phần tư, rồi để mỗi token dùng 8 trong 64 expert. Số tham số và số phép tính vẫn như cũ. Nhưng có $$\binom{16}{2} = \frac{16 \cdot 15}{2} = 120$$ cách chọn 2 trong 16 expert, và $$\binom{64}{8} \approx 4.4 \times 10^9$$ cách chọn 8 trong 64. Vì vậy mô hình có thể ghép ra một bộ expert vừa vặn hơn nhiều cho từng token. Một **expert dùng chung** (shared expert) mà token nào cũng luôn đi qua có thể chứa kiến thức chung (cú pháp, các từ hay gặp), nếu không có nó thì expert được định tuyến nào cũng phải tự học lại những kiến thức đó. Đây hiện là cách bố trí thông dụng: từ một trăm expert nhỏ trở lên ở mỗi lớp, vài expert được chọn cho mỗi token, thường kèm thêm một expert dùng chung.

### Các expert học được gì {#what-experts-learn}
Chữ "expert" (chuyên gia) gợi ý các chủ đề. Ở Mixtral thì phần lớn không phải vậy. Một token đi đến expert nào phụ thuộc vào loại token, ngữ pháp và vị trí nhiều hơn là vào chủ đề. Trong phân tích của bài báo Mixtral, bài báo khoa học, văn bản sinh học và văn bản triết học dùng các expert với tỉ lệ nhìn chung khá giống nhau. Các mô hình có nhiều expert nhỏ chuyên môn hóa rõ hơn. Ở OLMoE, một mô hình mở có 64 expert mỗi lớp, một số expert được dùng nhiều hơn hoặc ít hơn hẳn trên bài báo khoa học hay trên code so với khi định tuyến ngẫu nhiên. Báo cáo về DeepSeek-V3 cho thấy khác biệt giữa các chủ đề rõ hơn khi cân bằng tải bằng bias thay vì bằng loss phụ. Dù vậy, phần lớn expert không thể được đặt tên kiểu như "chuyên gia sinh học". Mục đích của chúng là thêm tham số mà không thêm phép tính.

<figure class="nb-fig">
<img src="/assets/img/notebook/mixture-of-experts-mixtral-routing.png" alt="Ba mẫu văn bản: code Python cho một lớp MoE, các câu hỏi toán kèm đáp án, và một câu hỏi trắc nghiệm vật lý bằng tiếng Anh; nền của mỗi token được tô màu theo expert mà nó được gửi tới ở lớp 31. Trong đoạn code, phần thụt lề ở đầu mỗi dòng gần như đều cùng một màu vàng." width="400" loading="lazy">
<figcaption>Hình 4. Router làm gì trong thực tế: các token của ba văn bản (code Python, bài toán, văn xuôi tiếng Anh) được tô màu theo expert đầu tiên mà chúng được gửi tới, ở lớp cuối cùng của Mixtral 8x7B. Cách gán bám theo loại token nhiều hơn là chủ đề: phần thụt lề ở đầu mỗi dòng code gần như lần nào cũng đến cùng một expert, và những từ lặp lại như “Question” thường được định tuyến giống nhau, bất kể chủ đề là gì.
<span class="nb-credit">Nguồn: phỏng theo Jiang et al. (2024), <a href="https://arxiv.org/abs/2401.04088">Mixtral of Experts</a>, Fig. 8 (chỉ lấy cột lớp 31). CC BY 4.0.</span></figcaption>
</figure>

### Chất lượng tính trên mỗi FLOP {#quality-per-flop}
Khi một mô hình MoE và một mô hình dense được huấn luyện với cùng số phép tính, mô hình MoE đạt loss thấp hơn. Thêm expert còn làm loss giảm nữa, nhưng mỗi lần tăng gấp đôi lại được ít hơn lần trước. Đó là lý do phần lớn các mô hình rất lớn là MoE ([[Pretraining and Scaling Laws]]). Khi cả hai có cùng *tổng* số tham số, mô hình dense thường tốt hơn, vì mọi tham số đều được huấn luyện trên mọi token. Vậy MoE là lựa chọn tốt hơn nếu phép tính là giới hạn, còn dense tốt hơn nếu bộ nhớ là giới hạn.

## Song song expert {#expert-parallelism}
Với hàng chục expert ở mỗi lớp, các expert của một mô hình lớn không vừa trên một GPU. Chép mọi expert lên từng GPU cũng không giúp được gì, vì khi đó mỗi GPU phải có đủ bộ nhớ cho tất cả. **Song song expert** (expert parallelism) đặt các expert khác nhau lên các GPU khác nhau. Khi đó mỗi lớp MoE chạy theo bốn bước:

1. định tuyến: mỗi GPU tính đầu ra router cho các token của riêng nó;
2. **dispatch** (phân phát): vector của mỗi token được gửi đến các GPU đang giữ những expert mà token đó đã chọn. GPU nào cũng có thể có dữ liệu gửi cho mọi GPU khác; kiểu trao đổi này gọi là **all-to-all** ([[Collective Communication]]);
3. tính toán: mỗi GPU chạy các expert của mình trên những token nó nhận được;
4. **combine** (gộp lại): một phép all-to-all thứ hai trả các đầu ra về, rồi chúng được nhân trọng số $$g_i$$ và cộng lại.

Đó là bao nhiêu dữ liệu? Vector của mỗi token đi đến $$k$$ expert rồi quay về. Với $$k = 2$$, $$d = 4096$$ và 2 byte mỗi số, đó là 2 chiều × 2 expert × 4096 con số × 2 byte = 32,768 byte, tức 32 KiB cho mỗi token và mỗi lớp MoE. Vì GPU nào cũng gửi cho mọi GPU khác, việc này gây tải nặng cho mạng. Vì vậy các expert của một lớp thường được đặt trên những GPU nối với nhau bằng NVLink, một kết nối trực tiếp tốc độ cao bên trong một máy hoặc một tủ máy. Các cài đặt tốt còn cho GPU tính toán trong lúc dữ liệu đang trên đường đi. Tải không đều ở đây cũng làm mất thời gian: GPU giữ những expert bận nhất xong sau cùng, và mọi GPU khác phải chờ.

Các lớp attention giống như trong mô hình dense và được chia ra nhiều GPU bằng các phương pháp thông thường: song song dữ liệu, song song tensor và song song pipeline ([[Data Parallelism]], [[Tensor and Pipeline Parallelism]]). Song song expert được kết hợp với chúng và chỉ áp dụng cho các lớp MoE.

## Triển khai mô hình MoE {#serving-an-moe-model}
Khi đem ra sử dụng, một mô hình MoE đã huấn luyện tiết kiệm phép tính nhưng không tiết kiệm bộ nhớ. Mọi expert đều phải nằm trong bộ nhớ, vì token tiếp theo có thể cần bất kỳ expert nào. Trong lúc mô hình sinh văn bản, việc đọc trọng số từ bộ nhớ thường mất nhiều thời gian hơn tính toán ([[Inference Serving]]). Vì vậy thời gian mỗi bước phụ thuộc vào số trọng số phải đọc. Với một token đơn lẻ, chỉ $$k$$ expert của nó được đọc, và đó là lợi thế so với một mô hình dense có cùng tổng số tham số.

Trong thực tế, một máy chủ xử lý văn bản của nhiều người dùng cùng lúc, mỗi bước thêm một token mới cho từng người. Một batch như vậy làm lợi thế này yếu đi, vì các token khác nhau chọn các expert khác nhau, và mọi expert được chọn đều phải được đọc. Có bao nhiêu expert như vậy? Giả sử mỗi token trong $$B$$ token chọn $$k$$ trong $$E$$ expert một cách gần như ngẫu nhiên. Với Mixtral ($$E = 8$$, $$k = 2$$):

1. Một token không chọn một expert cho trước với xác suất $$1 - 2/8 = 0.75$$.
2. Cả 4 token của một batch nhỏ đều không chọn nó với xác suất $$0.75^4 \approx 0.32$$, nên nó bị đọc với xác suất $$1 - 0.32 = 0.68$$.
3. Tính trên 8 expert, đó là $$8 \times 0.68 \approx 5.5$$ expert bị đọc.

Tổng quát, số expert khác nhau được chạm tới có kỳ vọng là

$$
E \left( 1 - \Big( 1 - \frac{k}{E} \Big)^{B} \right) .
$$

Với Mixtral, con số này là 2 expert khi $$B = 1$$, 5.5 khi $$B = 4$$ và 7.9 khi $$B = 16$$. Vậy từ khoảng 16 token trở lên, gần như mọi expert đều bị đọc ở mỗi bước, và một bước phải đọc từ bộ nhớ gần bằng một mô hình dense có cùng tổng số tham số.

Với batch lớn, điều này không còn quan trọng lắm. Mỗi expert chỉ bị đọc một lần nhưng được dùng cho nhiều token, nên tính toán mất nhiều thời gian hơn đọc, và ở phần đó mô hình MoE tiết kiệm được thời gian. Vì vậy các mô hình MoE lớn được chạy với batch lớn và với các expert chia ra nhiều GPU.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một router top-2 trên 4 expert cho ra logit $$s = (0.0, 2.0, 1.0, -1.0)$$. Những expert nào được chạy, với trọng số cổng bao nhiêu?</summary>

Expert 2 và 3 có hai logit lớn nhất. Chuẩn hóa lại trên hai expert này, $$g_2 = e^{2}/(e^{2} + e^{1}) = 1/(1 + e^{-1}) \approx 0.731$$ và $$g_3 \approx 0.269$$. Chỉ hiệu của hai logit được chọn là quan trọng.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Mixtral 8x7B tốn lượng tính toán cho mỗi token gần bằng một mô hình dense 13B. Nó có vừa với một GPU chỉ vừa đủ chứa một mô hình dense 13B không?</summary>

Không. Mọi expert đều phải nằm trong bộ nhớ, vì token tiếp theo có thể được gửi tới bất kỳ expert nào, nên bộ nhớ tính theo tổng khoảng 46.7B tham số, tức khoảng 93 GB ở dạng bf16. Chỉ dùng 2 expert mỗi token thì tiết kiệm phép tính chứ không tiết kiệm bộ nhớ (xem [Tham số hoạt động và tổng số tham số](#active-versus-total-parameters)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một batch 2,048 token đi qua một lớp MoE có 16 expert, định tuyến top-2 và capacity factor 1.25. Buffer của mỗi expert chứa được bao nhiêu chỗ cho token?</summary>

Tải trung bình là $$kT/E = 2 \cdot 2048 / 16 = 256$$ chỗ, nên $$C = 1.25 \cdot 256 = 320$$. Một token được gửi tới expert đã đầy 320 chỗ sẽ bị loại và chỉ đi qua kết nối tắt (residual connection).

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
