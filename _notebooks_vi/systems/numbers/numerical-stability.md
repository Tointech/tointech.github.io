---
title: Numerical Stability
subtitle: "Ổn định số học"
updated: 2027-01-01
order: 2
tags: [numerics]
aliases: [Log-Sum-Exp]
---

> **Vì sao quan trọng?** Hai công thức bằng nhau trên giấy có thể cho kết quả hoàn toàn khác nhau khi tính bằng số dấu phẩy động (floating-point): một công thức trả về đúng xác suất, công thức kia trả về `NaN` sau ba tiếng huấn luyện. Những cách viết lại ổn định về số học (numerically stable), mà nổi bật nhất là mẹo log-sum-exp, chính là lý do mọi framework tính softmax, cross-entropy và log-likelihood trực tiếp từ logit, và là lý do các kernel attention luôn cập nhật một giá trị max tạm thời (running max).

**Cần biết trước:** [[Floating-Point Numbers]] · [[Softmax]] · [[Cross-Entropy and KL Divergence]] · [[Logistic Regression]]<br>**Đọc tiếp:** [[Mixed-Precision Training]] · [[Quantization]] · [[FlashAttention]]
{: .nb-path}

## Ba cách số float bị hỏng {#three-ways-floats-fail}

Một phép tính dấu phẩy động có thể sai theo ba cách:

- **Tràn trên (overflow):** kết quả lớn hơn số float lớn nhất và trở thành `inf` (sau đó `inf − inf` hay `inf / inf` cho ra `NaN`).
- **Tràn dưới (underflow):** kết quả gần 0 hơn số float nhỏ nhất và trở thành đúng bằng 0 (sau đó `log 0 = −inf`, `0/0 = NaN`).
- **Triệt tiêu (cancellation):** trừ hai số gần bằng nhau sẽ xóa sạch những chữ số có nghĩa mà chúng có chung.

Cách chữa gần như không bao giờ là "dùng thêm bit". Cách chữa là **viết lại công thức để các giá trị trung gian luôn ở mức vừa phải**, dựa vào một đẳng thức đúng tuyệt đối khi tính trên số thực. Ví dụ tiêu biểu nhất: softmax không đổi khi ta trừ cùng một hằng số khỏi mọi logit, vậy hãy trừ đi logit lớn nhất.

## Softmax không bị tràn {#softmax-without-overflow}

Bắt đầu bằng một trường hợp hỏng cụ thể. Những logit như $$z = (1000, 1001, 1002)$$ xuất hiện khi mô hình có thang giá trị (scale) không tốt hoặc đang phân kỳ, và công thức sách giáo khoa cho softmax của chúng trả về `NaN`:

<figure class="nb-fig">
<svg viewBox="0 0 620 200" width="620" role="img" aria-label="Softmax tính trực tiếp bị tràn thành NaN; trừ max trước thì cho xác suất đúng">
<text class="tb tc" x="80" y="18">logit z</text>
<text class="tb tc" x="235" y="18">z − max(z)</text>
<text class="tb tc" x="390" y="18">exp(·)</text>
<text class="tb tc" x="545" y="18">÷ tổng → softmax</text>
<text class="ts" x="20" y="46">trực tiếp</text>
<rect class="cm" x="20" y="56" width="40" height="24"/>
<text class="t tc" x="40.0" y="72">1000</text>
<rect class="cm" x="60" y="56" width="40" height="24"/>
<text class="t tc" x="80.0" y="72">1001</text>
<rect class="cm" x="100" y="56" width="40" height="24"/>
<text class="t tc" x="120.0" y="72">1002</text>
<line class="ax" x1="142" y1="68" x2="322" y2="68"/>
<polygon class="fm" points="328,68 321,64 321,72"/>
<polygon class="ax" points="328,68 321,64 321,72"/>
<text class="ts tc" x="235.0" y="60">exp(1000) > 1.8×10³⁰⁸</text>
<rect class="c2 thick" x="330" y="56" width="40" height="24"/>
<text class="t tc" x="350.0" y="72">inf</text>
<rect class="c2 thick" x="370" y="56" width="40" height="24"/>
<text class="t tc" x="390.0" y="72">inf</text>
<rect class="c2 thick" x="410" y="56" width="40" height="24"/>
<text class="t tc" x="430.0" y="72">inf</text>
<line class="ax" x1="452" y1="68" x2="477" y2="68"/>
<polygon class="fm" points="483,68 476,64 476,72"/>
<polygon class="ax" points="483,68 476,64 476,72"/>
<text class="ts tc" x="467.5" y="60">inf / inf</text>
<rect class="c2 thick" x="485" y="56" width="40" height="24"/>
<text class="t tc" x="505.0" y="72">NaN</text>
<rect class="c2 thick" x="525" y="56" width="40" height="24"/>
<text class="t tc" x="545.0" y="72">NaN</text>
<rect class="c2 thick" x="565" y="56" width="40" height="24"/>
<text class="t tc" x="585.0" y="72">NaN</text>
<text class="ts" x="20" y="130">dịch theo max (mẹo log-sum-exp)</text>
<rect class="cm" x="20" y="140" width="40" height="24"/>
<text class="t tc" x="40.0" y="156">1000</text>
<rect class="cm" x="60" y="140" width="40" height="24"/>
<text class="t tc" x="80.0" y="156">1001</text>
<rect class="cm" x="100" y="140" width="40" height="24"/>
<text class="t tc" x="120.0" y="156">1002</text>
<line class="ax" x1="142" y1="152" x2="167" y2="152"/>
<polygon class="fm" points="173,152 166,148 166,156"/>
<polygon class="ax" points="173,152 166,148 166,156"/>
<text class="ts tc" x="157.5" y="144">− 1002</text>
<rect class="c1" x="175" y="140" width="40" height="24"/>
<text class="t tc" x="195.0" y="156">−2</text>
<rect class="c1" x="215" y="140" width="40" height="24"/>
<text class="t tc" x="235.0" y="156">−1</text>
<rect class="c1" x="255" y="140" width="40" height="24"/>
<text class="t tc" x="275.0" y="156">0</text>
<line class="ax" x1="297" y1="152" x2="322" y2="152"/>
<polygon class="fm" points="328,152 321,148 321,156"/>
<polygon class="ax" points="328,152 321,148 321,156"/>
<rect class="c1" x="330" y="140" width="40" height="24"/>
<text class="t tc" x="350.0" y="156">0.135</text>
<rect class="c1" x="370" y="140" width="40" height="24"/>
<text class="t tc" x="390.0" y="156">0.368</text>
<rect class="c1" x="410" y="140" width="40" height="24"/>
<text class="t tc" x="430.0" y="156">1</text>
<line class="ax" x1="452" y1="152" x2="477" y2="152"/>
<polygon class="fm" points="483,152 476,148 476,156"/>
<polygon class="ax" points="483,152 476,148 476,156"/>
<text class="ts tc" x="467.5" y="144">÷ 1.503</text>
<rect class="c3 thick" x="485" y="140" width="40" height="24"/>
<text class="t tc" x="505.0" y="156">0.090</text>
<rect class="c3 thick" x="525" y="140" width="40" height="24"/>
<text class="t tc" x="545.0" y="156">0.245</text>
<rect class="c3 thick" x="565" y="140" width="40" height="24"/>
<text class="t tc" x="585.0" y="156">0.665</text>
<text class="ts" x="20" y="190">Số mũ lớn nhất giờ là e⁰ = 1 nên không gì bị tràn; có ít nhất một số hạng bằng 1, nên tổng ≥ 1, không bao giờ bằng 0.</text>
</svg>
<figcaption>Hình 1. Softmax của các logit (1000, 1001, 1002). Cách tính trực tiếp bị tràn ngay cả với fp64 và trả về NaN (màu cam). Trừ max trước thì cho đáp án chính xác (màu xanh lá), vì softmax không đổi khi dịch mọi logit đi cùng một hằng số.</figcaption>
</figure>

### Vì sao phép dịch là chính xác {#why-the-shift-is-exact}

Với các logit $$z \in \mathbb{R}^K$$, chọn một hằng số $$c$$ bất kỳ. Nhân cả tử và mẫu của softmax với cùng một số $$e^{-c}$$:

$$
\mathrm{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}} = \frac{e^{z_i} \, e^{-c}}{\sum_j e^{z_j} \, e^{-c}} = \frac{e^{z_i - c}}{\sum_j e^{z_j - c}} .
$$

Kết quả đúng với mọi $$c$$, nên ta chọn $$c$$ có lợi nhất khi tính bằng số float: $$c = m = \max_j z_j$$. Sau khi dịch:

- mọi số mũ $$z_j - m$$ đều $$\le 0$$, nên mọi $$e^{z_j - m}$$ nằm trong $$(0, 1]$$ và không gì bị tràn;
- số hạng lớn nhất là $$e^0 = 1$$, nên mẫu số ít nhất bằng 1: không có phép chia cho 0, kể cả khi mọi số hạng khác đều tràn dưới.

Những số hạng thực sự tràn dưới về 0 là của các logit thấp hơn max khoảng 104 trở lên (trong fp32, tính cả số subnormal), mà xác suất thật của chúng vốn đã nhỏ hơn $$10^{-45}$$. Không mất gì đáng kể.

### Tràn bắt đầu từ đâu {#where-overflow-starts}

Đối số lớn nhất mà $$e^x$$ nhận được trước khi tràn là $$\log(1.8 \times 10^{308}) \approx 709.8$$ trong fp64, 88.7 trong fp32 và bf16, và chỉ 11.1 trong fp16. Vì vậy, ở fp16, chỉ cần logit cỡ vừa phải là đã tràn nếu không dịch.

Vấn đề ngược lại: với $$z = (-1000, -1001, -1002)$$, mọi $$e^{z_j}$$ đều tràn dưới về 0 và softmax tính trực tiếp thành $$0/0$$ = `NaN`; bản đã dịch vẫn cho đúng $$(0.6652, 0.2447, 0.0900)$$, chỉ theo thứ tự ngược lại.

## Log-sum-exp {#log-sum-exp}

Phép dịch cho ra xác suất đúng, nhưng loss cần *logarit* của chúng, và bước này vẫn có thể hỏng. Lấy các logit $$z = (0, 120)$$ trong fp32, với lớp đầu tiên là lớp đúng. Xác suất của nó khoảng $$e^{-120} \approx 10^{-52}$$. Giá trị này nhỏ hơn số fp32 dương nhỏ nhất, nên nó được lưu thành 0, và loss $$-\log 0$$ thành `inf`. Loss thật là một con số bình thường, 120.

Cách thoát ra là lấy logarit trên giấy, trước khi tính bất kỳ con số nào. Log của một phân số bằng log của tử trừ log của mẫu:

$$
\log \mathrm{softmax}(z)_i = \log \frac{e^{z_i}}{\sum_j e^{z_j}} = z_i - \log \sum_j e^{z_j} .
$$

Xác suất tí hon kia không còn xuất hiện nữa. Thứ còn phải tính là log của một tổng các hàm mũ, gọi là **log-sum-exp**. Tổng này vẫn có thể tràn, nên ta rút $$e^{m}$$ ra ngoài theo cùng cách như trước:

$$
\mathrm{LSE}(z) = \log \sum_j e^{z_j} = \log \Big( e^{m} \sum_j e^{z_j - m} \Big) = m + \log \sum_j e^{z_j - m} .
$$

Phần giá trị lớn là $$m$$ được cộng ở ngoài hàm mũ; chỉ những số vừa phải mới đi qua hàm mũ. Với $$z = (0, 120)$$, công thức này cho $$120 + \log(e^{-120} + 1) = 120$$, và loss là $$120 - 0 = 120$$, đúng như mong đợi.

Các công thức dùng trong bài toán phân loại đều suy ra từ đây:

- log-softmax: $$\log \mathrm{softmax}(z)_i = z_i - \mathrm{LSE}(z)$$,
- loss [[Cross-Entropy and KL Divergence|cross-entropy]] với lớp đúng $$y$$: $$-\log p_y = \mathrm{LSE}(z) - z_y$$. Đừng bao giờ tính $$p$$ rồi mới lấy log,
- trường hợp nhị phân ([[Logistic Regression|sigmoid]]): $$\log \sigma(x) = -\log(1 + e^{-x}) = -\mathrm{LSE}(0, -x)$$, tính bằng $$-\big(\max(0,-x) + \log(1 + e^{-\lvert x \rvert})\big)$$.

**Có luôn loss mà không tốn thêm gì.** Với $$z = (1000, 1001, 1002)$$ và lớp đầu tiên là lớp đúng, $$\mathrm{LSE}(z) = 1002 + \log 1.5032 = 1002.4076$$ và $$-\log p_1 = 1002.4076 - 1000 = 2.4076$$ (kiểm tra: $$-\log 0.0900 = 2.408$$), mà không cần tính $$p_1$$ lần nào. Đó là lý do `cross_entropy` của PyTorch nhận logit và tự áp dụng log-softmax bên trong, và cũng là lý do việc kẹp giá trị (clamp) như `log(p + 1e-8)` là cách sửa không đúng: nó che giấu vấn đề và làm loss bị lệch.

**Sigmoid trong fp32.** Với $$x = -100$$, công thức trực tiếp $$1/(1 + e^{100})$$ làm tràn mẫu số ($$e^{100} \approx 2.7 \times 10^{43}$$), trả về 0, và $$\log 0 = -\infty$$. Dạng ổn định cho $$\log \sigma(-100) = -(100 + \log(1 + e^{-100})) = -100.0$$. Hãy dùng `BCEWithLogitsLoss` (có $$\log \sigma$$ ổn định) thay vì gọi sigmoid rồi mới dùng `BCELoss`.

<figure class="nb-fig">
<div class="nb-widget" data-widget="logsumexp" data-config='{"format":"fp16","max":12,"gap":1}'></div>
<figcaption>Thử xem: softmax, log-sum-exp và loss cross-entropy của ba logit cách nhau 1, tính trực tiếp và tính sau khi trừ max, với mọi kết quả trung gian được làm tròn về định dạng đã chọn. Trong fp16, các logit (10, 11, 12) đã làm hỏng softmax tính trực tiếp, vì e¹² ≈ 1.6 × 10⁵ vượt giá trị lớn nhất 65,504 của fp16; bản trừ max vẫn cho (0.090, 0.245, 0.665). Chuyển sang fp32 rồi kéo m lên 89 để thấy tràn, hoặc xuống −104 để thấy tràn dưới và 0/0. Với m = 0 và khoảng cách 100, loss tính trực tiếp −log p₁ thành inf, còn LSE − z₁ = 200 vẫn chính xác. Trong bf16, ngay cả các logit (1000, 1001, 1002) cũng bị làm tròn, tất cả thành 1000.</figcaption>
</figure>

### LSE là một hàm max trơn {#lse-is-a-smooth-maximum}

Gọi tổng sau khi dịch là $$S = \sum_j e^{z_j - m}$$. Một số hạng (số hạng ứng với max) bằng 1 và mỗi số hạng trong $$K$$ số hạng đều không quá 1, nên

$$
1 \le S \le K .
$$

Lấy log rồi cộng $$m$$:

$$
\max_j z_j \le \mathrm{LSE}(z) \le \max_j z_j + \log K .
$$

Cận trên đạt được khi mọi logit bằng nhau; khi một logit vượt trội hẳn, LSE gần như đúng bằng max (Hình 2). Thêm hai tính chất nữa khiến LSE là một "max mềm" rất tự nhiên:

- Gradient của nó chính là softmax: $$\partial\, \mathrm{LSE}(z) / \partial z_i = e^{z_i} / \sum_j e^{z_j} = \mathrm{softmax}(z)_i$$. Đó là lý do gradient của cross-entropy là $$\mathrm{softmax}(z) - \text{onehot}(y)$$.
- Với nhiệt độ (temperature) $$\tau$$, các cận trở thành $$\max_j z_j \le \tau\, \mathrm{LSE}(z/\tau) \le \max_j z_j + \tau \log K$$, nên $$\tau\, \mathrm{LSE}(z/\tau) \to \max_j z_j$$ khi $$\tau \to 0$$.

<figure class="nb-fig">
<svg viewBox="0 0 420 250" width="420" role="img" aria-label="log(e^x + 1) là một phiên bản trơn của max(x, 0)">
<text class="ts tc" x="50.0" y="226">-4</text>
<text class="ts tc" x="135.0" y="226">-2</text>
<text class="ts tc" x="220.0" y="226">0</text>
<text class="ts tc" x="305.0" y="226">2</text>
<text class="ts tc" x="390.0" y="226">4</text>
<line class="grid" x1="50" y1="210.0" x2="390" y2="210.0"/>
<text class="ts" x="36" y="214.0">0</text>
<line class="grid" x1="50" y1="167.8" x2="390" y2="167.8"/>
<text class="ts" x="36" y="171.8">1</text>
<line class="grid" x1="50" y1="125.6" x2="390" y2="125.6"/>
<text class="ts" x="36" y="129.6">2</text>
<line class="grid" x1="50" y1="83.3" x2="390" y2="83.3"/>
<text class="ts" x="36" y="87.3">3</text>
<line class="grid" x1="50" y1="41.1" x2="390" y2="41.1"/>
<text class="ts" x="36" y="45.1">4</text>
<line class="ax" x1="50" y1="210" x2="390" y2="210"/>
<line class="ax" x1="220.0" y1="210" x2="220.0" y2="20"/>
<path class="c2 thick dash" d="M50.0,210.0 L220.0,210.0 L390.0,41.1"/>
<path class="c1 thick" d="M50.0,209.2 L58.5,209.1 L67.0,208.9 L75.5,208.6 L84.0,208.3 L92.5,207.9 L101.0,207.5 L109.5,207.0 L118.0,206.3 L126.5,205.6 L135.0,204.6 L143.5,203.5 L152.0,202.2 L160.5,200.7 L169.0,198.9 L177.5,196.8 L186.0,194.3 L194.5,191.5 L203.0,188.3 L211.5,184.7 L220.0,180.7 L228.5,176.3 L237.0,171.5 L245.5,166.2 L254.0,160.6 L262.5,154.6 L271.0,148.2 L279.5,141.6 L288.0,134.7 L296.5,127.5 L305.0,120.2 L313.5,112.7 L322.0,105.0 L330.5,97.2 L339.0,89.3 L347.5,81.3 L356.0,73.2 L364.5,65.1 L373.0,56.9 L381.5,48.6 L390.0,40.3"/>
<line class="c3 thick" x1="220.0" y1="210.0" x2="220.0" y2="180.7"/>
<text class="ts" x="226.0" y="192.7">chênh = log 2</text>
<text class="t" x="271.0" y="58.0">log(eˣ + e⁰)</text>
<text class="t" x="330.5" y="129.8">max(x, 0)</text>
<text class="t tc" x="220.0" y="242">x</text>
</svg>
<figcaption>Hình 2. LSE là một hàm max trơn với hai đầu vào (x và 0): log(eˣ + e⁰) (xanh dương) bám sát max(x, 0) (cam, nét đứt) và không bao giờ cao hơn nó quá log 2. Khoảng chênh lớn nhất ở chỗ hai đầu vào bằng nhau, tại x = 0. LSE hai đầu vào này cũng chính là hàm softplus.</figcaption>
</figure>

## Làm việc trong không gian log {#stay-in-log-space}

Một [[Language Models|mô hình ngôn ngữ]] gán cho mỗi token trong 1000 token xác suất 0.1. Tích $$0.1^{1000} = 10^{-1000}$$ tràn dưới về 0 ngay cả với fp64 (số dương nhỏ nhất $$\approx 5 \times 10^{-324}$$). Còn tổng các log, $$1000 \log 0.1 = -2302.59$$, thì biểu diễn được hoàn toàn bình thường. Vì vậy hãy luôn làm việc với log-xác suất.

Thói quen này có mặt khắp nơi trong ML: KL divergence được tính từ log-xác suất, và [[VAE]] dự đoán $$\log \sigma^2$$ chứ không phải $$\sigma^2$$, nhờ vậy phương sai luôn dương và chỉ lấy mũ khi thật sự cần.

## Online softmax {#online-softmax}

Phép dịch cần biết logit lớn nhất, nhưng đôi khi các logit đến theo từng khối và bạn không thể thấy hết từ trước. Chẳng hạn, [[FlashAttention]] xử lý mỗi hàng điểm số [[Attention|attention]] theo từng khối một.

Lấy $$z = (1000, 1001 \mid 1002)$$, đến theo hai khối.

1. **Khối thứ nhất.** Logit lớn nhất tính đến lúc này là $$m = 1001$$. Dịch theo nó rồi cộng lại: $$\ell = e^{-1} + 1 = 1.3679$$.
2. **Khối thứ hai.** Nó mang đến một logit lớn hơn, 1002. Các số hạng cũ đã được dịch đi 1001, giờ phải dịch đi 1002, tức thêm 1 nữa. Trừ 1 ở mọi số mũ cũng chính là nhân tổng cũ với $$e^{-1}$$.
3. **Cập nhật.** Tổng mới là $$1.3679\, e^{-1} + 1 = 1.5032$$, đúng bằng tổng ở Hình 1.

Vậy chỉ cần duy trì hai con số: max tính đến hiện tại $$m$$, và tổng đã dịch tính đến hiện tại $$\ell = \sum_{\text{seen}} e^{z_j - m}$$. Khi một khối mới $$B$$ đến với max riêng $$m_B$$:

$$
m' = \max(m, m_B), \qquad \ell' = \ell \, e^{m - m'} + \sum_{j \in B} e^{z_j - m'} .
$$

Hệ số hiệu chỉnh là chính xác, vì nhân mỗi số hạng cũ với $$e^{m - m'}$$ đơn giản là dịch lại nó theo max mới:

$$
\ell \, e^{m - m'} = \sum_{\text{seen}} e^{z_j - m} \, e^{m - m'} = \sum_{\text{seen}} e^{z_j - m'} .
$$

FlashAttention cũng nhân lại vector đầu ra đang tích lũy với cùng hệ số $$e^{m - m'}$$.

## Triệt tiêu nghiêm trọng (catastrophic cancellation) {#catastrophic-cancellation}

Tràn trên và tràn dưới thì dễ thấy: bạn thấy ngay `inf` hoặc `NaN`. Triệt tiêu thì lặng lẽ: bạn nhận về một con số sai. [[Floating-Point Numbers#Machine epsilon and the rounding error|Mô hình sai số làm tròn]] cho thấy vì sao.

**Một ví dụ nhỏ.** Giả sử máy tính chỉ giữ 4 chữ số có nghĩa. Lấy $$a = 1000.4$$ và $$b = 999.6$$.

- $$a$$ được lưu thành 1000, sai số chỉ 0.04%. $$b$$ được lưu chính xác.
- Hiệu thật là 0.8. Hiệu tính được là $$1000 - 999.6 = 0.4$$, sai tới 50%.

Bản thân phép trừ không gây ra sai số nào. Sai số 0.4 đã nằm sẵn trong giá trị $$a$$ được lưu. Nó nhỏ khi đặt cạnh 1000, và lớn khi đặt cạnh 0.8.

**Tổng quát**, giả sử $$a$$ và $$b$$ đã bị làm tròn, nên thứ ta đang giữ là $$\hat a = a(1 + \delta_a)$$ và $$\hat b = b(1 + \delta_b)$$ với $$\lvert \delta_a \rvert, \lvert \delta_b \rvert \le u = \varepsilon/2$$. Trừ hai số:

$$
\hat a - \hat b = (a - b) + a\delta_a - b\delta_b .
$$

Do đó sai số tương đối của hiệu là

$$
\frac{\lvert (\hat a - \hat b) - (a - b) \rvert}{\lvert a - b \rvert} = \frac{\lvert a\delta_a - b\delta_b \rvert}{\lvert a - b \rvert} \le u \cdot \frac{\lvert a \rvert + \lvert b \rvert}{\lvert a - b \rvert} .
$$

Hệ số $$\kappa = (\lvert a \rvert + \lvert b \rvert)/\lvert a - b \rvert$$ là **số điều kiện (condition number)** của phép trừ. Khi $$a \approx b$$ nó rất lớn: phép trừ không tạo ra sai số, mà nó *làm lộ ra* sai số vốn đã nằm sẵn trong $$a$$ và $$b$$, giờ trở nên lớn so với kết quả nhỏ.

**Ví dụ: phương sai trong fp32.** Lấy $$x = (9999.9,\ 10000,\ 10000.1)$$, phương sai của nó là $$0.02/3 \approx 0.0067$$. Có hai cách tính.

- **Một lượt:** $$\mathbb{E}[x^2] - \mathbb{E}[x]^2$$ trừ hai số cỡ $$10^8$$. Quanh $$10^8$$, khoảng cách giữa hai số fp32 liền nhau là 8, nên mỗi số hạng chỉ đúng tới khoảng ±4, lớn hơn nhiều so với chính đáp số ($$\kappa \approx 2 \times 10^8 / 0.0067 \approx 3 \times 10^{10}$$). Cả hai số hạng đều làm tròn thành đúng $$100{,}000{,}000$$ và kết quả bằng 0.
- **Hai lượt:** $$\mathbb{E}[(x - \bar x)^2]$$ trừ giá trị trung bình *trước khi* bình phương. Phép trừ này chính xác, nó chỉ làm lộ ra phần làm tròn đã có sẵn trong đầu vào: fp32 lưu 9999.9 thành 9999.9004, nên các độ lệch là $$(-0.0996, 0, 0.0996)$$. Kết quả là 0.0066, thấp hơn 0.8% thay vì sai 100%.

Thuật toán Welford cũng tránh được vấn đề này, và chỉ cần một lượt duyệt, cập nhật dần từng giá trị (streaming).

Bài học chung: **hãy trừ các đại lượng gần bằng nhau càng sớm càng tốt, khi chúng còn chính xác**, hoặc viết lại công thức để phép trừ biến mất. `log1p(x)` và `expm1(x)` là những cách viết lại như vậy cho $$\log(1+x)$$ và $$e^x - 1$$ khi $$x$$ nhỏ. Trong fp64, `log(1 + 1e-17)` đúng bằng 0 vì $$1 + 10^{-17}$$ bị làm tròn thành 1, trong khi `log1p(1e-17)` trả về $$10^{-17}$$.

Hình 3 so sánh các cách viết lại này với cách tính trực tiếp trên cả một dải đầu vào.

<figure class="nb-fig">
<img src="/assets/img/notebook/numerical-stability-naive-vs-stable.png" alt="Ba khung. a: sai số tương đối của log(1 + x) theo x từ 1e-18 đến 1, trên trục log; công thức trực tiếp sai 100 phần trăm khi x dưới khoảng 6e-8 trong fp32 và 1e-16 trong fp64, phía trên đó sai số giảm theo u chia x, còn log1p luôn dưới đơn vị làm tròn của từng định dạng. b: sai số tương đối của phương sai khối lượng cơ thể chim cánh cụt theo một độ dịch cộng vào mọi khối lượng, từ 1 đến 10 triệu gam; công thức một lượt bám theo đường số điều kiện nét đứt, lên tới hơn 100 phần trăm sai số, Welford tăng tới khoảng 0.2 phần trăm, công thức hai lượt giữ quanh 1e-7. c: loss cross-entropy cho các logit (0, m) theo m từ 0 đến 120; dạng log-sum-exp bám theo loss thật, khoảng bằng m, suốt cả dải; softmax trực tiếp thành vô cùng ở 88.8 và softmax đã dịch theo max thành vô cùng ở 104; kẹp p với 1e-8 làm loss phẳng ở 18.4." loading="lazy">
<figcaption>Hình 3. Công thức trực tiếp so với cách viết lại ổn định. (a) Sai số của log(1 + x): dạng trực tiếp hỏng khi x nhỏ, log1p thì không bao giờ. (b) Phương sai khối lượng của 342 con chim cánh cụt trong fp32, sau khi cộng cùng một độ dịch vào mọi giá trị: công thức một lượt hỏng dần khi độ dịch tăng (nét đứt: sai số dự đoán), công thức hai lượt thì không. (c) Loss với logit (0, m), đáng lẽ phải khoảng m: softmax sách giáo khoa bị tràn ở m = 88.8, kẹp giá trị sai một cách lặng lẽ khi m lớn hơn khoảng 18, và chỉ có LSE(z) − z_y là đúng ở mọi nơi. <a href="#figure-3-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu (b): Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Những gì vẫn giữ ở fp32 {#what-stays-in-fp32}

Các cách viết lại loại bỏ được phần lớn lỗi, nhưng một số phép toán vẫn được giữ ở độ chính xác cao hơn. [[Mixed-Precision Training|Huấn luyện mixed precision]] chạy softmax, thống kê của bước chuẩn hóa và loss bằng fp32 kể cả khi matmul chạy bằng bf16, còn [[Initialization and Normalization|LayerNorm]] cộng thêm một $$\epsilon$$ bên trong căn bậc hai để tránh chia cho 0.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Hai lớp có logit $$z = (500, 500)$$ và lớp thứ nhất là lớp đúng. Công thức softmax trong sách cho kết quả gì ở fp32, và cross-entropy tính theo $$\mathrm{LSE}(z) - z_y$$ bằng bao nhiêu?</summary>

$$e^{500}$$ tràn fp32 (giới hạn là khoảng $$e^{88.7}$$), nên công thức trong sách cho `inf / inf` = `NaN`. Với phép dịch, $$\mathrm{LSE}(z) = 500 + \log(1 + 1) = 500 + \log 2$$, và loss bằng $$\log 2 \approx 0.693$$, đúng như hai lớp ngang nhau phải cho.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trừ đi logit lớn nhất làm thay đổi mọi số được đưa vào $$e^x$$. Vì sao softmax không đổi, và vì sao lại chọn max chứ không chọn, chẳng hạn, giá trị trung bình?</summary>

Dịch đi một hằng số $$c$$ bất kỳ là nhân cả tử lẫn mẫu với cùng một số $$e^{-c}$$, và hai thừa số này triệt tiêu nhau ([Vì sao phép dịch là chính xác](#why-the-shift-is-exact)). Với $$c = \max_j z_j$$, mọi số mũ đều không vượt quá 0 nên không gì bị tràn, và số hạng lớn nhất đúng bằng 1 nên tổng ít nhất là 1, không bao giờ bằng 0. Giá trị trung bình không đảm bảo được điều nào: các logit cao hơn hẳn trung bình vẫn có thể tràn.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Để tránh `log(0)`, một đồng nghiệp tính loss bằng `-log(p + 1e-8)` từ xác suất softmax. Cách đó sai ở đâu?</summary>

Nó không bao giờ báo lỗi, nhưng chặn loss ở $$-\log 10^{-8} \approx 18.4$$, nên với những dự đoán sai nặng, cả loss lẫn gradient đều sai mà không ai hay, và mọi $$p$$ nhỏ đều bị lệch. Cách sửa là tính từ logit, $$-\log p_y = \mathrm{LSE}(z) - z_y$$, đúng như `cross_entropy` vẫn làm.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Chạy online softmax trên $$z = (2 \mid 0, 4)$$ theo hai block. Giá trị max và tổng tích lũy sau mỗi block là bao nhiêu, và $$\mathrm{LSE}(z)$$ bằng bao nhiêu?</summary>

Sau block thứ nhất, $$m = 2$$ và $$\ell = 1$$. Block thứ hai có max bằng 4, nên $$m' = 4$$ và $$\ell' = 1 \cdot e^{2-4} + e^{0-4} + e^{4-4} \approx 0.1353 + 0.0183 + 1 = 1.1536$$. Khi đó $$\mathrm{LSE}(z) = 4 + \log 1.1536 \approx 4.143$$, trùng với $$\log(e^2 + e^0 + e^4)$$ tính trực tiếp.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Số đo của một cảm biến quanh 1000, dao động với độ lệch chuẩn 0.01. Vì sao $$\mathbb{E}[x^2] - \mathbb{E}[x]^2$$ ở fp32 cho phương sai vô nghĩa, và nên dùng cách nào thay thế?</summary>

Cả hai số hạng đều quanh $$10^6$$, nơi khoảng cách giữa hai số fp32 liền nhau là $$2^{-4} = 0.0625$$, nên mỗi số hạng mang sai số làm tròn lớn hơn phương sai thật $$10^{-4}$$ hàng trăm lần; phép trừ chỉ làm lộ sai số đó ra. Hãy dùng công thức hai lượt $$\mathbb{E}[(x - \bar x)^2]$$ hoặc thuật toán Welford, vốn trừ giá trị trung bình trước khi bình phương ([Triệt tiêu nghiêm trọng](#catastrophic-cancellation)).

</details>

## Tìm hiểu thêm {#learn-more}

- [Deep Learning book](https://www.deeplearningbook.org/), chương 4 (Numerical Computation), mục 4.1 (Overflow and Underflow): phép dịch softmax được giải thích gọn trong hai đoạn văn.
- [CS231n notes, Linear Classification](https://cs231n.github.io/linear-classify/): khung "Practical issues: Numeric stability" cho bộ phân loại softmax.
- [FlashAttention (Dao et al.)](https://arxiv.org/abs/2205.14135): mục 3.1 cho thấy cách tính softmax đã dịch theo max theo từng khối.

<div class="nb-fignote" id="figure-3-numbers" markdown="1">

**Hình 3: toàn bộ số đo.** Công thức trực tiếp so với cách viết lại ổn định (tính toán).

(a) log(1 + x) tính trực tiếp và bằng log1p. Dạng trực tiếp trả về đúng 0 khi x nhỏ hơn đơn vị làm tròn u (khoảng 6 × 10⁻⁸ trong fp32, 1.1 × 10⁻¹⁶ trong fp64), và phía trên đó sai số tương đối của nó khoảng u/x: đó là sự triệt tiêu trong 1 + x. log1p luôn dưới u (trường hợp xấu nhất là 5.6 × 10⁻⁸ trong fp32).

(b) Phương sai khối lượng cơ thể của 342 con chim cánh cụt (trung bình 4,202 g, độ lệch chuẩn 801 g) tính bằng fp32 sau khi cộng cùng một độ dịch vào mọi khối lượng; việc này không làm đổi phương sai thật. Sai số của công thức một lượt bám theo u·(x̄² + s²)/s² (nét đứt): đó là sai số làm tròn của E\[x²\], bị khuếch đại vì kết quả nhỏ hơn rất nhiều. Nó vượt 10% ở độ dịch 7.5 × 10⁵ g, và ở gần những độ dịch lớn nhất thì kết quả không còn ý nghĩa gì: âm ở 4.2 × 10⁶ g, gấp 13 lần phương sai thật ở 7.5 × 10⁶ g và bằng 0 ở 10⁷ g. Công thức hai lượt giữ sai số trong khoảng 1.2 × 10⁻⁷ suốt cả dải; cách cập nhật dần (streaming) của Welford giữ trong khoảng 2.5 × 10⁻³.

(c) Cross-entropy cho hai logit z = (0, m) với lớp đầu là lớp đúng, trong fp32; loss thật là log(1 + eᵐ) ≈ m. Softmax sách giáo khoa bị tràn ở m = 88.8 và loss thành inf; softmax đã dịch theo max rồi lấy log vẫn đúng cho tới khi p tràn dưới ở m = 104. Kẹp bằng log(p + 10⁻⁸) không bao giờ hỏng một cách lộ liễu, nhưng chặn loss ở 18.4, sai một cách lặng lẽ với mọi m lớn hơn khoảng 18. Chỉ có LSE(z) − z\_y là đúng ở mọi nơi (sai số trong khoảng 5 × 10⁻⁷).

</div>
