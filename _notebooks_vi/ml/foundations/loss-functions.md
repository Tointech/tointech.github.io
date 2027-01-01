---
title: Loss Functions
subtitle: "Hàm mất mát"
updated: 2027-01-01
order: 2
tags: [foundations]
aliases: [Loss Function, Loss]
---

> **Vì sao quan trọng?** Mô hình chỉ học những gì hàm mất mát của nó khen thưởng. Hàm mất mát biến "dự đoán tốt" thành một con số mà ta có thể lấy đạo hàm và cực tiểu hóa. Lựa chọn hàm nào (bình phương, trị tuyệt đối, cross-entropy) quyết định cách đối xử với các điểm ngoại lai, mức phạt cho những lỗi sai mà mô hình rất tự tin, và mô hình nhiễu mà ta đang giả định.

**Cần biết trước:** [[What Is Machine Learning]] · [[Gaussian Distribution]] · [[Maximum Likelihood Estimation]] · [[Cross-Entropy and KL Divergence]]<br>**Đọc tiếp:** [[Linear Regression]] · [[Logistic Regression]] · [[Softmax]] · [[Gradient Descent]]
{: .nb-path}

## Ba cách tính phạt {#three-penalty-schedules}

Hàm mất mát (loss function) là một quy tắc tính phạt. Loss bình phương là một giáo viên khó tính: lệch 2 đơn vị bị phạt gấp bốn lần lệch 1 đơn vị, nên chỉ một lần trượt xa là đủ chi phối tất cả. Loss trị tuyệt đối thì điềm tĩnh hơn: mỗi đơn vị sai số bị phạt như nhau. Cross-entropy, dùng cho các bộ phân loại trả về xác suất, không khoan nhượng với những lỗi sai *tự tin*: nói "chỉ 1% khả năng" cho một việc rồi việc đó lại xảy ra thì bị phạt rất nặng.

Một loss $$\ell(\hat{y}, y)$$ so sánh một dự đoán với giá trị đích của nó; huấn luyện là cực tiểu hóa trung bình của loss trên dữ liệu (rủi ro thực nghiệm). Với bài toán hồi quy, ta gọi **phần dư (residual)** là $$r = \hat{y} - y$$.

Bảng dưới đây liệt kê các loss thông dụng. Hai cột trong bảng dùng những ý sẽ được giải thích sau:

- **Gradient.** Ở hai hàng cuối, gradient được tính theo **logit**, tức điểm số thô mà bộ phân loại biến thành xác suất ([[Logistic Regression]]). Với $$K$$ lớp thì mỗi lớp có một logit, và $$\text{onehot}(y)$$ là một dãy số có 1 ở lớp đúng và 0 ở các lớp khác.
- **Mô hình nhiễu.** Cột này được giải thích ở mục [Mỗi loss là một negative log-likelihood](#each-loss-is-a-negative-log-likelihood).

| Loss | Công thức | Gradient | Mô hình nhiễu được giả định (MLE) |
|---|---|---|---|
| Bình phương (L2), MSE | $$r^2$$ | $$2r$$ | Gauss |
| Trị tuyệt đối (L1), MAE | $$\lvert r \rvert$$ | $$\operatorname{sign}(r)$$ | Laplace |
| Huber với ngưỡng $$\delta$$ | $$\tfrac12 r^2$$ nếu $$\lvert r \rvert \le \delta$$, ngược lại $$\delta \lvert r \rvert - \tfrac12 \delta^2$$ | $$r$$ bị cắt vào $$[-\delta, \delta]$$ | Gauss ở giữa, Laplace ở hai đuôi |
| Cross-entropy nhị phân | $$-y \log p - (1 - y)\log(1 - p)$$ | $$p - y$$ (theo logit) | Bernoulli |
| Cross-entropy, $$K$$ lớp | $$-\log p_{y}$$ | $$p - \text{onehot}(y)$$ (theo các logit) | Categorical |

<figure class="nb-fig">
<svg viewBox="0 0 600 262" width="600" role="img" aria-label="Loss bình phương, trị tuyệt đối và Huber theo phần dư; cross-entropy và sai số bình phương theo xác suất dự đoán cho lớp đúng">
<line class="ax" x1="40" y1="220" x2="280" y2="220"/>
<line class="ax" x1="160" y1="220" x2="160" y2="50"/>
<text class="ts tc" x="40" y="235">−3</text>
<text class="ts tc" x="80" y="235">−2</text>
<text class="ts tc" x="120" y="235">−1</text>
<text class="ts tc" x="200" y="235">1</text>
<text class="ts tc" x="240" y="235">2</text>
<text class="ts tc" x="280" y="235">3</text>
<line class="grid" x1="40" y1="177.5" x2="280" y2="177.5"/>
<text class="ts" x="28" y="181.5">1</text>
<line class="grid" x1="40" y1="135" x2="280" y2="135"/>
<text class="ts" x="28" y="139">2</text>
<line class="grid" x1="40" y1="92.5" x2="280" y2="92.5"/>
<text class="ts" x="28" y="96.5">3</text>
<line class="grid" x1="40" y1="50" x2="280" y2="50"/>
<text class="ts" x="28" y="54">4</text>
<path class="c1 thick" d="M80,50 L84,66.6 L88,82.3 L92,97.2 L96,111.2 L100,124.4 L104,136.7 L108,148.2 L112,158.8 L116,168.6 L120,177.5 L124,185.6 L128,192.8 L132,199.2 L136,204.7 L140,209.4 L144,213.2 L148,216.2 L152,218.3 L156,219.6 L160,220 L164,219.6 L168,218.3 L172,216.2 L176,213.2 L180,209.4 L184,204.7 L188,199.2 L192,192.8 L196,185.6 L200,177.5 L204,168.6 L208,158.8 L212,148.2 L216,136.7 L220,124.4 L224,111.2 L228,97.2 L232,82.3 L236,66.6 L240,50"/>
<path class="c2 thick" d="M40,92.5 L160,220 L280,92.5"/>
<path class="c3 thick dash" d="M40,113.8 L120,198.8 L124,202.8 L128,206.4 L132,209.6 L136,212.3 L140,214.7 L144,216.6 L148,218.1 L152,219.2 L156,219.8 L160,220 L164,219.8 L168,219.2 L172,218.1 L176,216.6 L180,214.7 L184,212.3 L188,209.6 L192,206.4 L196,202.8 L200,198.8 L280,113.8"/>
<text class="t tc" x="160" y="254">phần dư r = ŷ − y</text>
<line class="c1 thick" x1="48" y1="36" x2="64" y2="36"/>
<text class="ts" x="68" y="40">bình phương</text>
<line class="c2 thick" x1="142" y1="36" x2="158" y2="36"/>
<text class="ts" x="162" y="40">tuyệt đối ∣r∣</text>
<line class="c3 thick dash" x1="248" y1="36" x2="264" y2="36"/>
<text class="ts" x="268" y="40">Huber</text>
<line class="ax" x1="360" y1="220" x2="590" y2="220"/>
<line class="ax" x1="360" y1="220" x2="360" y2="50"/>
<text class="ts tc" x="360" y="235">0</text>
<text class="ts tc" x="475" y="235">0.5</text>
<text class="ts tc" x="590" y="235">1</text>
<line class="grid" x1="360" y1="177.5" x2="590" y2="177.5"/>
<text class="ts" x="348" y="181.5">1</text>
<line class="grid" x1="360" y1="135" x2="590" y2="135"/>
<text class="ts" x="348" y="139">2</text>
<line class="grid" x1="360" y1="92.5" x2="590" y2="92.5"/>
<text class="ts" x="348" y="96.5">3</text>
<line class="grid" x1="360" y1="50" x2="590" y2="50"/>
<text class="ts" x="348" y="54">4</text>
<path class="c1 thick" d="M364.2,50 L364.6,53.9 L365.1,57.7 L365.5,61.6 L366.1,65.5 L366.6,69.3 L367.3,73.2 L368,77 L368.7,80.9 L369.5,84.8 L370.5,88.6 L371.5,92.5 L372.5,96.4 L373.7,100.2 L375,104.1 L376.5,108 L378,111.8 L379.8,115.7 L381.6,119.5 L383.7,123.4 L386,127.3 L388.4,131.1 L391.1,135 L394.1,138.9 L397.3,142.7 L400.9,146.6 L404.8,150.5 L409,154.3 L413.7,158.2 L418.8,162 L424.4,165.9 L430.5,169.8 L437.3,173.6 L444.6,177.5 L452.7,181.4 L461.5,185.2 L471.1,189.1 L481.7,193 L493.3,196.8 L506,200.7 L519.9,204.5 L535.1,208.4 L551.8,212.3 L570,216.1 L590,220"/>
<path class="c2 thick dash" d="M360,177.5 L371.5,181.6 L383,185.6 L394.5,189.3 L406,192.8 L417.5,196.1 L429,199.2 L440.5,202 L452,204.7 L463.5,207.1 L475,209.4 L486.5,211.4 L498,213.2 L509.5,214.8 L521,216.2 L532.5,217.3 L544,218.3 L555.5,219 L567,219.6 L578.5,219.9 L590,220"/>
<text class="t tc" x="475" y="254">xác suất cho lớp đúng p</text>
<line class="c1 thick" x1="456.6" y1="75.5" x2="472.6" y2="75.5"/>
<text class="ts" x="476.6" y="79.5">cross-entropy −log p</text>
<line class="c2 thick dash" x1="456.6" y1="96.8" x2="472.6" y2="96.8"/>
<text class="ts" x="476.6" y="100.8">bình phương (1 − p)²</text>
<text class="tb tc" x="160" y="18">Loss cho hồi quy</text>
<text class="tb tc" x="475" y="18">Phân loại (nhãn thật y = 1)</text>
</svg>
<figcaption>Hình 1. Trái: loss bình phương (r²) tăng theo hàm bậc hai, nên các phần dư lớn chiếm ưu thế; loss trị tuyệt đối tăng tuyến tính; Huber là bậc hai khi ∣r∣ ≤ 1 và tuyến tính khi vượt ra ngoài. Phải: cross-entropy −log p vọt lên khi xác suất của lớp đúng tiến về 0, còn sai số bình phương trên một xác suất thì không bao giờ vượt quá 1.</figcaption>
</figure>

## Một lần trượt xa, tính bằng số {#one-big-miss-by-the-numbers}

Giá trị đích $$y = (3, -1, 2)$$, dự đoán $$\hat{y} = (2.5, 0, 4)$$, nên phần dư là $$r = (-0.5, 1, 2)$$.

$$
\text{MSE} = \tfrac13(0.25 + 1 + 4) = 1.75, \qquad \text{MAE} = \tfrac13(0.5 + 1 + 2) = 1.167.
$$

Chỉ riêng phần dư bằng 2 đã chiếm $$4 / 5.25 = 76\%$$ MSE, nhưng chỉ chiếm $$2 / 3.5 = 57\%$$ MAE: loss bình phương để điểm tệ nhất lái cả đường khớp. Cũng lưu ý rằng MSE phụ thuộc vào đơn vị (đổi từ mét sang milimét làm nó thay đổi $$10^6$$ lần); hãy so sánh các mô hình trên cùng một thang đo.

## Một lỗi sai tự tin, tính bằng số {#one-confident-mistake-by-the-numbers}

Một bộ phân loại gán xác suất cho lớp đúng là $$p = 0.9, 0.6, 0.1$$ trên ba ví dụ. Ví dụ thứ ba là một lỗi sai tự tin. Mỗi ví dụ bị phạt như sau:

| $$p$$ | Cross-entropy, $$-\log p$$ | Sai số bình phương, $$(1-p)^2$$ |
|---|---|---|
| 0.9 | 0.105 | 0.01 |
| 0.6 | 0.511 | 0.16 |
| 0.1 | 2.303 | 0.81 |

Cross-entropy trung bình là $$0.973$$. Lỗi sai tự tin bị phạt 2.3 theo cross-entropy nhưng chưa tới 1 theo sai số bình phương.

Huấn luyện đi theo gradient, nên hãy so sánh cả gradient. Trước hết bộ phân loại tính một logit $$z$$. Sau đó hàm sigmoid biến nó thành xác suất, $$p = \sigma(z)$$, và độ dốc của hàm sigmoid là $$p(1 - p)$$ (xem cách tính trong bài [[Logistic Regression]]). Với ví dụ thứ ba, gradient theo $$z$$ là:

- **Cross-entropy:** $$p - 1 = -0.9$$.
- **Sai số bình phương:** $$2(p - 1)\,p(1 - p) = -0.162$$. Ở đây có thêm một thừa số là độ dốc của hàm sigmoid.

Thừa số đó tiến về 0 khi $$p \to 0$$. Vì vậy khi $$p$$ xuống dưới 1/3, lỗi càng tự tin thì sai số bình phương càng học được ít từ nó. Cross-entropy thì học nhiều nhất từ những lỗi tệ nhất của nó. Đó là lý do các bộ phân loại được huấn luyện bằng cross-entropy.

## Mỗi loss là một negative log-likelihood {#each-loss-is-a-negative-log-likelihood}

Vì sao lại là những công thức này mà không phải công thức khác? Vì mỗi công thức chính là kết quả của [[Maximum Likelihood Estimation|ước lượng hợp lý cực đại]] khi bạn đã nói rõ giá trị đích phân tán quanh dự đoán như thế nào. Cách làm lúc nào cũng giống nhau: viết xác suất của giá trị đích quan sát được, lấy $$-\log$$, rồi bỏ đi các số hạng không phụ thuộc vào dự đoán.

**Nhiễu Gauss cho loss bình phương.** Giả sử $$y = \hat{y} + \varepsilon$$ với $$\varepsilon \sim \mathcal{N}(0, \sigma^2)$$ ([[Gaussian Distribution]]). Khi đó

$$
p(y \mid x) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\Big(-\frac{(y - \hat{y})^2}{2\sigma^2}\Big),
$$

$$
-\log p(y \mid x) = \frac{(y - \hat{y})^2}{2\sigma^2} + \tfrac12 \log(2\pi\sigma^2).
$$

Với $$\sigma$$ cố định, số hạng thứ hai là hằng số, còn số hạng thứ nhất là sai số bình phương nhân với $$1/(2\sigma^2)$$, không làm dịch chuyển điểm cực tiểu. Ước lượng hợp lý cực đại *chính là* bình phương tối thiểu.

**Nhiễu Laplace cho loss trị tuyệt đối.** Mật độ Laplace với tham số tỉ lệ $$b$$ là $$p(y \mid x) = \frac{1}{2b}\exp\big(-\lvert y - \hat{y} \rvert / b\big)$$, nên $$-\log p = \lvert y - \hat{y} \rvert / b + \log 2b$$: chính là sai số tuyệt đối, sai khác một hệ số nhân và một hằng số cộng.

Hai mô hình nhiễu này khác nhau ở phần đuôi, và điều đó giải thích tính bền vững (robustness). Phân phối Gauss nói rằng một phần dư bằng 10 lần độ rộng nhiễu có mật độ tỉ lệ với $$e^{-50}$$, gần như không thể xảy ra, nên đường khớp phải uốn rất nhiều để tránh nó. Phân phối Laplace nói $$e^{-10}$$: khó xảy ra nhưng chấp nhận được, nên một điểm ngoại lai kéo đường khớp ít hơn nhiều.

**Đầu ra Bernoulli cho cross-entropy nhị phân.** Với $$y \in \{0, 1\}$$ và xác suất dự đoán $$p = P(y = 1 \mid x)$$, một công thức gói được cả hai trường hợp: $$P(y \mid x) = p^{y}(1 - p)^{1 - y}$$ (bằng $$p$$ khi $$y = 1$$ và bằng $$1 - p$$ khi $$y = 0$$). Lấy $$-\log$$:

$$
-\log P(y \mid x) = -y \log p - (1 - y)\log(1 - p).
$$

**Đầu ra categorical cho cross-entropy.** Với $$K$$ lớp và các xác suất dự đoán $$p_1, \dots, p_K$$, xác suất của lớp quan sát được đơn giản là $$p_y$$, nên loss là $$-\log p_y$$ ([[Cross-Entropy and KL Divergence]]).

**Từ một ví dụ đến cả tập dữ liệu.** Với các ví dụ độc lập, likelihood là một tích, và $$-\log$$ biến tích thành tổng: $$-\log \prod_i p(y_i \mid x_i) = \sum_i -\log p(y_i \mid x_i)$$. Vậy loss trung bình đúng bằng negative log-likelihood của từng ví dụ, lấy trung bình. Chọn một loss tức là chọn một mô hình nhiễu.

## Mỗi loss ước lượng điều gì {#what-each-loss-estimates}

Giả sử mô hình chỉ được phép dự đoán một hằng số $$c$$ cho cả $$n$$ giá trị đích. Mỗi loss sẽ chọn $$c$$ nào?

**Loss bình phương chọn giá trị trung bình.** Cho đạo hàm của loss trung bình bằng 0:

$$
\frac{d}{dc}\,\frac{1}{n}\sum_i (y_i - c)^2 = -\frac{2}{n}\sum_i (y_i - c) = 0 \quad\Longrightarrow\quad c = \frac{1}{n}\sum_i y_i = \bar{y}.
$$

**Loss trị tuyệt đối chọn trung vị.** Mỗi số hạng $$\lvert y_i - c \rvert$$ có độ dốc $$-1$$ nếu $$y_i > c$$ và $$+1$$ nếu $$y_i < c$$. Tổng độ dốc bằng (số giá trị đích nằm dưới $$c$$) trừ (số giá trị đích nằm trên $$c$$). Nó bằng 0 khi số giá trị đích nằm dưới $$c$$ bằng số nằm trên: đó là trung vị.

Với các giá trị đích $$(1, 2, 3, 4, 100)$$, trung bình là $$22$$ còn trung vị là $$3$$. Một điểm ngoại lai kéo trung bình ra xa mọi điểm còn lại, nhưng không ảnh hưởng gì đến trung vị. Đó là lý do MAE và Huber được gọi là bền vững (robust).

Điều này vẫn đúng với các mô hình linh hoạt, xét tại từng đầu vào: hàm cực tiểu hóa loss bình phương kỳ vọng là trung bình có điều kiện $$\mathbb{E}[y \mid x]$$, còn với loss trị tuyệt đối thì đó là trung vị có điều kiện. Với cross-entropy, loss kỳ vọng dưới xác suất thật $$q$$ của các lớp tách thành $$-\sum_k q_k \log p_k = H(q) + \mathrm{KL}(q \,\Vert\, p)$$ ([[Entropy]]). Số hạng KL chỉ bằng 0 khi $$p = q$$, nên cross-entropy đạt cực tiểu khi dự đoán đúng xác suất *thật*: nó thưởng cho những xác suất trung thực, được hiệu chuẩn tốt (calibrated).

Hình 2 cho thấy cả hai hành vi trên dữ liệu thật: vài giá trị đích sai kéo từng loss hồi quy đi như thế nào, và cross-entropy với sai số bình phương phục hồi sau các lỗi sai tự tin ra sao.

<figure class="nb-fig">
<img src="/assets/img/notebook/loss-functions-robustness.png" alt="Ba hình con. a: cân nặng chim cánh cụt theo chiều dài vây, trong đó 17 trên 342 giá trị cân nặng bị thay bằng giá trị tính theo pound, nằm cao hẳn so với phần còn lại; đường khớp theo loss bình phương bị kéo lên, còn đường theo trị tuyệt đối và Huber nằm chồng lên đường bình phương tối thiểu khớp trên dữ liệu sạch. b: sai số của từng đường khớp so với cân nặng thật khi tỉ lệ dòng ghi theo pound tăng từ 0 đến 30%; sai số của loss bình phương tăng từ 0.39 lên 1.61 kg, còn sai số của trị tuyệt đối và Huber luôn dưới 0.49 kg. c: accuracy huấn luyện của logistic regression trên chữ số 3 và 8 theo số bước gradient, bắt đầu từ bộ trọng số đoán sai mọi ảnh một cách tự tin; với cross-entropy, accuracy vượt 90% sau 10 bước ở learning rate 1 và 2 bước ở learning rate 10, với sai số bình phương trên xác suất thì cần 106 và 13 bước." loading="lazy">
<figcaption>Hình 2. Lựa chọn loss tác động thế nào, trên dữ liệu thật. (a) Cân nặng của 342 con chim cánh cụt, trong đó 5% bị nhập nhầm theo pound: đường bình phương tối thiểu bị kéo về phía các dòng sai, còn loss trị tuyệt đối và Huber hầu như không đổi. (b) Mức ảnh hưởng khi ngày càng nhiều dòng bị sai: bình phương tối thiểu tệ dần, hai loss kia vẫn giữ vững. (c) Một bộ phân loại bắt đầu ở trạng thái sai mà rất tự tin: với cross-entropy nó sửa được sau 10 bước, với sai số bình phương cần tới 106 bước. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0 (lỗi nhập liệu là mô phỏng); Optical Recognition of Handwritten Digits, Alpaydin and Kaynak (1998), UCI, CC BY 4.0, đi kèm scikit-learn. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Dự đoán một khoảng giá trị {#predicting-a-range}

Các loss ở trên trả về một con số cho mỗi đầu vào. Có hai loss thông dụng còn cho biết con số đó có thể lệch bao xa.

**Quantile loss** (loss phân vị, còn gọi là pinball loss) dành cho trường hợp hai hướng sai bị phạt khác nhau.

*Ví dụ.* Một tiệm bánh mất 3 € cho mỗi ổ bánh đáng lẽ bán được mà không có, và 1 € cho mỗi ổ bị ế. Trong năm ngày vừa qua, tiệm có thể bán được $$8, 10, 12, 14, 30$$ ổ. Mỗi ngày tiệm nên làm bao nhiêu ổ?

| Số ổ làm ra | Tổng thiệt hại trong năm ngày |
|---|---|
| 10 | $$2 + 0 + 6 + 12 + 60 = 80$$ € |
| 12 (trung vị) | $$4 + 2 + 0 + 6 + 54 = 66$$ € |
| 14 | $$6 + 4 + 2 + 0 + 48 = 60$$ € |
| 30 | $$22 + 20 + 18 + 16 + 0 = 76$$ € |

Làm 14 ổ là rẻ nhất trong mọi lựa chọn. Thiếu một ổ thiệt hại gấp ba lần ế một ổ, nên làm nhiều hơn trung vị thì có lợi.

Loss tổng quát có một mức $$q$$ nằm giữa 0 và 1. Dự đoán quá thấp bị phạt $$q$$ cho mỗi đơn vị, còn dự đoán quá cao bị phạt $$1 - q$$:

$$
\ell_q(\hat y, y) = \begin{cases} q\,(y - \hat y) & y \ge \hat y \\ (1 - q)\,(\hat y - y) & y < \hat y \end{cases}
$$

Với tiệm bánh, $$q = 3/(3 + 1) = 0.75$$ (thiệt hại của tiệm bằng loss này nhân 4).

Dự đoán tốt nhất là **phân vị mức $$q$$**, tức giá trị có một tỉ lệ $$q$$ số giá trị đích nằm dưới nó. Để thấy vì sao, hãy lặp lại lập luận về độ dốc ở trên. Tổng độ dốc bằng $$(1 - q)$$ nhân số giá trị đích nằm dưới $$\hat y$$, trừ $$q$$ nhân số nằm trên, và nó cân bằng khi một tỉ lệ $$q$$ số giá trị đích nằm bên dưới. Khi $$q = 0.5$$, loss này bằng một nửa loss trị tuyệt đối, và phân vị chính là trung vị.

Vậy chính các chi phí chọn ra $$q$$, không cần chạy thử để tinh chỉnh. Huấn luyện một đầu ra ở $$q = 0.05$$ và một đầu ra ở $$q = 0.95$$ sẽ cho một khoảng 90% trên danh nghĩa mà không cần giả định gì về hình dạng của nhiễu; hãy kiểm tra độ phủ thật của nó trên dữ liệu giữ lại, hoặc hiệu chỉnh bằng conformal prediction ([[Calibration and Uncertainty]]).

**Hợp lý Gauss với phương sai được học.** Phép suy ra loss bình phương ở trên giả định một $$\sigma$$ cố định. Nếu nhiễu thay đổi theo đầu vào (nhiễu **heteroscedastic**, tức phương sai không đều: chuyến đi 5 phút dễ đoán giờ hơn chuyến đi 5 tiếng), hãy để mạng xuất ra cả $$\mu(x)$$ lẫn $$\sigma(x)^2$$, và giữ lại các số hạng ta đã bỏ:

$$
-\log p(y \mid x) = \frac{(y - \mu(x))^2}{2\sigma(x)^2} + \tfrac12 \log \sigma(x)^2 + \text{const}.
$$

Số hạng thứ nhất cho phép mô hình bào chữa một sai số lớn bằng cách khai $$\sigma$$ lớn; số hạng thứ hai bắt nó trả giá cho lời khai đó. Với sai số bằng 2, loss (bỏ qua hằng số) là $$2.0$$ khi $$\sigma = 1$$, $$1.19$$ khi $$\sigma = 2$$ và $$1.51$$ khi $$\sigma = 4$$: $$\sigma$$ tốt nhất đúng bằng độ lớn thật của sai số. Trong thực tế, mạng dự đoán $$\log \sigma^2$$, vì đại lượng này nhận được mọi giá trị và tránh phép chia cho 0 (Kendall and Gal, 2017).

Có một cái bẫy. Gradient theo $$\mu$$ là $$(\mu - y)/\sigma^2$$, nên những vùng mô hình khớp kém sẽ có $$\sigma$$ lớn, rồi gradient nhỏ, và có thể không bao giờ được khớp tốt (Seitzer et al., 2022). Nếu giá trị trung bình dự đoán được lại kém hơn một mô hình chỉ dùng loss bình phương, hãy nghi ngờ điều này. Ngoài ra, $$\sigma(x)$$ mô tả nhiễu trong dữ liệu, chứ không phải sự thiếu hiểu biết của mô hình về những đầu vào nó chưa từng thấy.

## Các loss khác, và thước đo bạn báo cáo {#other-losses-and-the-metric-you-report}

- [[Support Vector Machines]] dùng hinge loss $$\max(0, 1 - y s)$$ trên một điểm số $$s$$ và nhãn $$y \in \{-1, +1\}$$.
- [[Regularization|Chính quy hóa]] cộng thêm vào loss một khoản phạt trên các trọng số.
- [[Language Models|Mô hình ngôn ngữ]] cực tiểu hóa cross-entropy của token tiếp theo; lũy thừa e của nó chính là perplexity.
- **Focal loss** (Lin et al., 2017), $$-(1 - p)^\gamma \log p$$ với $$p$$ là xác suất của lớp đúng, giảm trọng lượng của các ví dụ dễ để hàng nghìn ví dụ dễ không lấn át vài ví dụ khó. Với $$\gamma = 2$$, một ví dụ có $$p = 0.9$$ được tính nhẹ hơn 100 lần so với cross-entropy. Trong mô hình phát hiện vật thể của bài báo, nơi gần như mọi khung ứng viên đều là nền, nó nâng average precision từ 31.1 lên 34.0. Cái giá phải trả: loss này không còn đạt cực tiểu tại xác suất thật. Nếu xác suất thật là 0.9 thì đầu ra tối ưu với $$\gamma = 2$$ chỉ khoảng 0.69 (tính toán). Xem [[Object Detection]] và [[Data Quality]].
- **Loss xếp hạng và loss contrastive** chấm điểm các *phép so sánh*, dùng khi không có giá trị đúng cho từng mục riêng lẻ. Loss theo cặp $$-\log \sigma(s_{+} - s_{-})$$ chỉ đòi mục được ưa thích hơn có điểm cao hơn; nó dùng để huấn luyện reward model trong [[RLHF and DPO]]. InfoNCE là cross-entropy với các lớp là những ứng viên ghép cặp: chọn ra cặp đúng trong nhiều ứng viên ([[Contrastive Learning]]).

Loss bạn dùng để huấn luyện không nhất thiết phải là thước đo bạn báo cáo (accuracy, F1, BLEU); loss chỉ là một đại lượng thay thế (surrogate) trơn và dễ tối ưu cho thước đo đó.

**Chọn thế nào.** Hãy bắt đầu từ mục đích sử dụng của dự đoán:

| Bạn cần | Bắt đầu với |
|---|---|
| Giá trị trung bình (tổng lượng, điện năng tiêu thụ) | Loss bình phương |
| Giá trị điển hình, khi có vài giá trị đích sai hoặc cực đoan | Loss trị tuyệt đối hoặc Huber |
| Một mức an toàn hoặc một khoảng; sai một phía đắt hơn phía kia | Quantile loss |
| Một con số kèm mức nhiễu, khi nhiễu gần với Gauss | Hợp lý Gauss với phương sai được học |
| Xác suất của các lớp | Cross-entropy |
| Như trên, nhưng có quá nhiều ví dụ dễ | Cross-entropy trước, rồi thử focal loss |
| Thứ tự hoặc sự ghép cặp giữa các mục | Loss theo cặp hoặc loss contrastive |

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình chỉ được dự đoán một hằng số $$c$$ cho các giá trị đích $$1, 2, 6$$. Giá trị $$c$$ nào cực tiểu hóa MSE, giá trị nào cực tiểu hóa MAE, và mỗi loss bằng bao nhiêu tại điểm cực tiểu của nó?</summary>

MSE đạt cực tiểu tại trung bình, $$c = 3$$: các bình phương sai số là $$4, 1, 9$$, MSE $$= 14/3 \approx 4.67$$. MAE đạt cực tiểu tại trung vị, $$c = 2$$: các sai số tuyệt đối là $$1, 0, 4$$, MAE $$= 5/3 \approx 1.67$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một bộ phân loại dùng sigmoid gán cho lớp đúng xác suất $$p = 0.01$$. Hãy so sánh gradient theo logit khi dùng cross-entropy và khi dùng sai số bình phương $$(1 - p)^2$$, rồi cho biết điều đó ảnh hưởng thế nào tới việc huấn luyện.</summary>

Cross-entropy cho $$p - 1 = -0.99$$. Sai số bình phương cho $$2(p - 1)\,p(1 - p) = 2 \times (-0.99) \times 0.01 \times 0.99 \approx -0.0196$$, nhỏ hơn năm mươi lần, vì bị nhân với độ dốc $$p(1 - p)$$ của sigmoid. Cross-entropy đẩy mạnh nhất ở các lỗi sai tự tin; sai số bình phương trên xác suất thì gần như không nhúc nhích được chúng (Hình 2c).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"Muốn cross-entropy thấp, bộ phân loại nên luôn đặt xác suất 1 cho lớp nó đoán." Câu này sai ở đâu?</summary>

Nếu các đầu vào kiểu này chỉ thuộc lớp được đoán trong 70% trường hợp, thì 30% còn lại sẽ bị phạt $$-\log 0 = \infty$$. Loss kỳ vọng bằng $$H(q) + \mathrm{KL}(q \,\Vert\, p)$$, nhỏ nhất khi $$p$$ bằng đúng xác suất thật $$q$$, nên cross-entropy thưởng cho sự tự tin trung thực chứ không phải tự tin tối đa (xem [Mỗi loss ước lượng điều gì](#what-each-loss-estimates)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn dự đoán thời gian giao hàng; phần lớn đơn mất 20 đến 40 phút nhưng có vài đơn bị trễ hàng giờ. Bạn muốn mô hình dự đoán thời gian điển hình. Nên huấn luyện bằng loss nào?</summary>

Loss trị tuyệt đối (hoặc Huber). Điểm cực tiểu của nó là trung vị có điều kiện, không quan tâm các ca trễ hiếm hoi xa đến đâu, còn loss bình phương ước lượng trung bình có điều kiện, vốn bị vài ca trễ rất lớn kéo lên. Nói theo likelihood, phần đuôi của phân phối Laplace chấp nhận được những phần dư lớn nhưng hiếm.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Cực tiểu hóa sai số bình phương tương đương với ước lượng hợp lý cực đại dưới mô hình nhiễu nào, và vì sao mức nhiễu $$\sigma$$ không làm thay đổi các dự đoán khớp được?</summary>

Nhiễu Gauss, $$y = \hat y + \varepsilon$$ với $$\varepsilon \sim \mathcal{N}(0, \sigma^2)$$. Negative log-likelihood bằng $$(y - \hat y)^2 / (2\sigma^2)$$ cộng một hằng số; khi $$\sigma$$ cố định, thừa số $$1/(2\sigma^2)$$ chỉ co giãn loss chứ không dịch chuyển điểm cực tiểu.

</details>

## Tìm hiểu thêm {#learn-more}

- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): phần "probabilistic interpretation" của linear regression (bình phương tối thiểu = MLE với nhiễu Gauss) và mục logistic regression.
- [CS229 supervised learning cheatsheet](https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-supervised-learning): bảng tóm tắt gọn các hàm mất mát thông dụng.
- [Deep Learning book](https://www.deeplearningbook.org/), chương 6, mục 6.2 "Gradient-Based Learning": các hàm chi phí suy ra từ ước lượng hợp lý cực đại, và các đơn vị đầu ra.
- [Probabilistic Machine Learning](https://probml.github.io/pml-book/) (Murphy, quyển 1): mục robust linear regression (loss Laplace và Huber).
- [Kendall and Gal, What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?](https://arxiv.org/abs/1703.04977): mức nhiễu được học, và nó khác độ bất định của mô hình ở chỗ nào.
- [Seitzer et al., On the Pitfalls of Heteroscedastic Uncertainty Estimation](https://arxiv.org/abs/2203.09168): vì sao loss với phương sai được học có thể bị kẹt, và một cách đánh lại trọng số đơn giản giúp khắc phục.
- [Lin et al., Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002): nguồn của các con số về focal loss ở trên.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Lựa chọn loss tác động thế nào, trên dữ liệu thật.

(a) Cân nặng theo chiều dài vây của 342 con chim cánh cụt Palmer, trong đó 17 giá trị cân nặng (5%) bị thay bằng giá trị tính theo pound, mô phỏng lỗi nhập liệu. Đường bình phương tối thiểu bị kéo về phía các dòng sai (độ dốc 51.5 g/mm thay vì 49.7 trên dữ liệu sạch); loss trị tuyệt đối và Huber (δ = 0.5 kg) cho các đường gần như trùng với đường khớp trên dữ liệu sạch.

(b) Mức ảnh hưởng khi ngày càng nhiều dòng bị sai, đo bằng RMSE của từng đường khớp so với cân nặng thật (trung bình qua 20 lần chọn ngẫu nhiên các dòng sai). Bình phương tối thiểu đi từ 0.39 kg lên 0.48 khi 5% dòng sai, 0.66 khi 10% và 1.61 khi 30%. Trị tuyệt đối luôn ở mức 0.45 trở xuống, Huber ở mức 0.48 trở xuống.

(c) Logistic regression phân biệt chữ số 3 với 8 trên 357 ảnh chữ số của scikit-learn, bắt đầu từ bộ trọng số gán cho lớp đúng xác suất trung bình chỉ 0.008. Với cross-entropy, accuracy huấn luyện vượt 90% sau 10 bước gradient ở learning rate 1 (2 bước ở learning rate 10). Sai số bình phương trên xác suất cần 106 bước (13 bước ở learning rate 10), vì gradient của nó mang thừa số p(1 − p), gần như bằng 0 với các lỗi sai tự tin.

</div>
