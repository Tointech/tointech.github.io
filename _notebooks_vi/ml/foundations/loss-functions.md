---
title: Loss Functions
subtitle: "Hàm mất mát"
updated: 2027-01-02
order: 2
tags: [foundations]
aliases: [Loss Function, Loss]
---

> **Vì sao quan trọng?** Mô hình chỉ học cách làm cho hàm mất mát của nó nhỏ đi. Hàm mất mát biến câu hỏi "dự đoán này tệ đến mức nào?" thành một con số, và huấn luyện thay đổi các tham số từng bước để giảm con số đó. Lựa chọn hàm nào (bình phương, trị tuyệt đối, cross-entropy) quyết định vài giá trị cực đoan, gọi là điểm ngoại lai (outlier), kéo mô hình mạnh đến đâu, một lỗi sai tự tin bị phạt nặng thế nào, và ta đang giả định gì về nhiễu trong dữ liệu.

**Cần biết trước:** [[What Is Machine Learning]] · [[Gaussian Distribution]] · [[Maximum Likelihood Estimation]] · [[Cross-Entropy and KL Divergence]]<br>**Đọc tiếp:** [[Linear Regression]] · [[Logistic Regression]] · [[Softmax]] · [[Gradient Descent]]
{: .nb-path}

## Ba cách tính phạt {#three-penalty-schedules}

Hàm mất mát (loss function) cho biết mỗi mức sai bị phạt bao nhiêu. Ba loss được dùng nhiều nhất là:

- **Loss bình phương** lấy bình phương của sai số. Lệch 1 đơn vị bị phạt $$1^2 = 1$$, còn lệch 2 đơn vị bị phạt $$2^2 = 4$$. Vì vậy một lần trượt xa có thể bị phạt nhiều hơn rất nhiều lần trượt nhỏ cộng lại.
- **Loss trị tuyệt đối** là độ lớn của sai số, bỏ dấu. Lệch 2 đơn vị bị phạt 2, gấp đôi lệch 1 đơn vị.
- **Cross-entropy** dùng cho các bộ phân loại trả về xác suất. Nó bằng $$-\log$$ của xác suất mà bộ phân loại đã gán cho điều thực sự xảy ra (logarit tự nhiên, như ở mọi chỗ trong bài này). Nếu gán 90% thì bị phạt $$-\log 0.9 \approx 0.1$$. Nếu chỉ gán 1% thì bị phạt $$-\log 0.01 \approx 4.6$$. Vì vậy một lỗi sai *tự tin* bị phạt nặng.

Một loss $$\ell(\hat{y}, y)$$ so sánh một dự đoán $$\hat{y}$$ với **giá trị đích** (target) $$y$$ của nó, tức giá trị thật hoặc lớp thật. Huấn luyện cực tiểu hóa loss trung bình trên các ví dụ huấn luyện (rủi ro thực nghiệm trong bài [[What Is Machine Learning]]). Khi giá trị đích là một con số, hiệu $$r = \hat{y} - y$$ gọi là **phần dư** (residual). Dự đoán 4 trong khi giá trị thật là 2 thì $$r = 2$$.

Bảng dưới đây liệt kê các loss thông dụng. Cách đọc bảng như sau:

- **Tên gọi.** MSE (**mean squared error**, sai số bình phương trung bình) là loss bình phương lấy trung bình trên dữ liệu, còn MAE (**mean absolute error**, sai số tuyệt đối trung bình) là loss trị tuyệt đối lấy trung bình. Loss **Huber** pha trộn cả hai: bình phương với phần dư có độ lớn tới $$\delta$$ do bạn chọn, và trị tuyệt đối khi vượt quá mức đó.
- **Ký hiệu.** Ở hai hàng cuối, $$p$$ là xác suất dự đoán. Với hai lớp, ghi là 0 và 1, nó là xác suất của lớp 1. Với $$K$$ lớp thì có cả một dãy xác suất, và $$p_y$$ là xác suất gán cho lớp đúng $$y$$.
- **Gradient.** Đây là độ dốc của loss khi dự đoán thay đổi, nên nó cho biết huấn luyện đẩy mạnh đến đâu. $$\operatorname{sign}(r)$$ bằng +1 với phần dư dương và −1 với phần dư âm. "Cắt" nghĩa là giá trị nằm ngoài $$[-\delta, \delta]$$ được thay bằng đầu mút gần nhất. Ở hai hàng cuối, gradient được tính theo **logit**, tức điểm số thô mà bộ phân loại biến thành xác suất ([[Logistic Regression]]). Với $$K$$ lớp thì mỗi lớp có một logit, và $$\text{onehot}(y)$$ là một dãy số có 1 ở lớp đúng và 0 ở các lớp khác.
- **Mô hình nhiễu.** Đây là phân phối của các giá trị đích quanh dự đoán mà với nó, loss này là lựa chọn tự nhiên theo ước lượng hợp lý cực đại (maximum likelihood estimation, MLE). Cột này được giải thích ở mục [Mỗi loss là một negative log-likelihood](#each-loss-is-a-negative-log-likelihood).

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
<figcaption>Hình 1. Trái: loss bình phương (r²) tăng theo hàm bậc hai, nên các phần dư lớn chiếm ưu thế; loss trị tuyệt đối tăng tuyến tính; Huber (ở đây với δ = 1) là bậc hai khi ∣r∣ ≤ 1 và tuyến tính khi vượt ra ngoài. Phải: p là xác suất gán cho lớp đúng. Cross-entropy −log p tăng không giới hạn khi p tiến về 0, còn sai số bình phương (1 − p)² không bao giờ vượt quá 1, giá trị của nó tại p = 0.</figcaption>
</figure>

## Một lần trượt xa, tính bằng số {#one-big-miss-by-the-numbers}

Lấy ba ví dụ có giá trị đích $$y = (3, -1, 2)$$ và dự đoán $$\hat{y} = (2.5, 0, 4)$$. Trừ đi, ta được các phần dư: $$r = (2.5 - 3,\ 0 - (-1),\ 4 - 2) = (-0.5, 1, 2)$$. Bình phương của chúng là $$0.25, 1, 4$$ và trị tuyệt đối là $$0.5, 1, 2$$, nên

$$
\text{MSE} = \tfrac13(0.25 + 1 + 4) = 1.75, \qquad \text{MAE} = \tfrac13(0.5 + 1 + 2) = 1.167.
$$

Tổng các bình phương là 5.25, và riêng phần dư bằng 2 đã góp 4, tức $$4 / 5.25 = 76\%$$ của MSE. Tổng các trị tuyệt đối là 3.5, và cũng phần dư đó chỉ góp $$2 / 3.5 = 57\%$$ của MAE. Vì vậy với loss bình phương, điểm tệ nhất có tiếng nói lớn hơn trong việc quyết định đường khớp đi đâu. Cũng lưu ý rằng MSE phụ thuộc vào đơn vị: 1 mét là 1000 milimét, nên cùng những sai số đó tính theo milimét cho MSE lớn hơn $$1000^2 = 10^6$$ lần. Chỉ so sánh các mô hình khi giá trị đích của chúng dùng cùng một đơn vị.

## Một lỗi sai tự tin, tính bằng số {#one-confident-mistake-by-the-numbers}

Một bộ phân loại gán xác suất cho lớp đúng là $$p = 0.9, 0.6, 0.1$$ trên ba ví dụ. Ví dụ thứ ba là một lỗi sai tự tin: chỉ gán 0.1 cho lớp đúng nghĩa là nó đã đặt 0.9 vào phía sai. Mỗi ví dụ bị phạt như sau:

| $$p$$ | Cross-entropy, $$-\log p$$ | Sai số bình phương, $$(1-p)^2$$ |
|---|---|---|
| 0.9 | 0.105 | 0.01 |
| 0.6 | 0.511 | 0.16 |
| 0.1 | 2.303 | 0.81 |

Cross-entropy trung bình là $$(0.105 + 0.511 + 2.303)/3 = 0.973$$. Lỗi sai tự tin bị phạt 2.3 theo cross-entropy nhưng chưa tới 1 theo sai số bình phương.

Huấn luyện thay đổi các tham số tỉ lệ với gradient, nên một loss có gradient nhỏ dạy được rất ít. Vì vậy hãy so sánh cả gradient. Trước hết bộ phân loại tính một điểm số thô, gọi là logit $$z$$, có thể là số bất kỳ. Sau đó hàm **sigmoid** $$\sigma$$ biến nó thành một xác suất nằm giữa 0 và 1, $$p = \sigma(z)$$. Ở đây ta coi lớp đúng là lớp 1, nên $$p$$ là xác suất của lớp đúng. Độ dốc của hàm sigmoid là $$p(1 - p)$$ (xem cách tính trong bài [[Logistic Regression]]). Với ví dụ thứ ba, $$p = 0.1$$, gradient theo $$z$$ là:

- **Cross-entropy:** độ dốc của $$-\log p$$ là $$-1/p$$. Nhân với độ dốc của sigmoid, ta được $$-\frac{1}{p} \cdot p(1 - p) = p - 1 = 0.1 - 1 = -0.9$$. Thừa số $$p$$ bị triệt tiêu.
- **Sai số bình phương:** độ dốc của $$(1 - p)^2$$ là $$2(p - 1)$$. Nhân với độ dốc của sigmoid, ta được $$2(p - 1)\,p(1 - p) = 2 \cdot (-0.9) \cdot 0.1 \cdot 0.9 = -0.162$$. Ở đây thừa số $$p(1 - p)$$ vẫn còn.

Thừa số đó tiến về 0 khi $$p \to 0$$. Độ lớn của gradient sai số bình phương, $$2p(1 - p)^2$$, lớn nhất tại $$p = 1/3$$. Dưới mức này, lỗi càng tự tin thì sai số bình phương càng học được ít từ nó. Gradient của cross-entropy có độ lớn $$1 - p$$, lớn nhất với những lỗi tệ nhất. Đó là lý do chính khiến các bộ phân loại thường được huấn luyện bằng cross-entropy.

## Mỗi loss là một negative log-likelihood {#each-loss-is-a-negative-log-likelihood}

Vì sao lại là những công thức này mà không phải công thức khác? Vì mỗi công thức chính là kết quả của [[Maximum Likelihood Estimation|ước lượng hợp lý cực đại]] khi bạn đã nói rõ giá trị đích phân tán quanh dự đoán như thế nào. Ước lượng hợp lý cực đại chọn mô hình mà theo đó dữ liệu quan sát được có xác suất cao nhất. Cách làm lúc nào cũng giống nhau: viết xác suất của giá trị đích quan sát được, lấy $$-\log$$ (để "xác suất cao nhất" trở thành "nhỏ nhất"), rồi bỏ đi các số hạng không phụ thuộc vào dự đoán, vì chúng không làm thay đổi dự đoán nào là tốt nhất.

**Nhiễu Gauss cho loss bình phương.** Giả sử $$y = \hat{y} + \varepsilon$$ với $$\varepsilon \sim \mathcal{N}(0, \sigma^2)$$. Nói bằng lời: mỗi giá trị đích bằng dự đoán cộng một sai lệch ngẫu nhiên $$\varepsilon$$ (epsilon), tuân theo đường cong hình chuông có trung bình 0 và độ lệch chuẩn $$\sigma$$ ([[Gaussian Distribution]]). Thay vào công thức của đường cong hình chuông, rồi lấy $$-\log$$:

$$
p(y \mid x) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\Big(-\frac{(y - \hat{y})^2}{2\sigma^2}\Big),
$$

$$
-\log p(y \mid x) = \frac{(y - \hat{y})^2}{2\sigma^2} + \tfrac12 \log(2\pi\sigma^2).
$$

Với $$\sigma$$ cố định, số hạng thứ hai là hằng số, còn số hạng thứ nhất là sai số bình phương nhân với $$1/(2\sigma^2)$$, một thừa số dương không làm dịch chuyển điểm cực tiểu. Vậy với nhiễu Gauss, cực đại hóa likelihood và cực tiểu hóa sai số bình phương (gọi là **bình phương tối thiểu**, least squares) cho cùng các dự đoán.

**Nhiễu Laplace cho loss trị tuyệt đối.** Phân phối Laplace có đỉnh nhọn ở giữa và giảm chậm hơn đường cong hình chuông. Độ rộng của nó do một số $$b > 0$$ quyết định, gọi là tham số tỉ lệ. Mật độ của nó là $$p(y \mid x) = \frac{1}{2b}\exp\big(-\lvert y - \hat{y} \rvert / b\big)$$, nên $$-\log p = \lvert y - \hat{y} \rvert / b + \log 2b$$: chính là sai số tuyệt đối, chia cho một hằng số và cộng thêm một hằng số.

Hai phân phối này khác nhau nhiều nhất ở **phần đuôi**, tức phần nằm xa tâm, và điều đó giải thích mỗi loss đối xử với điểm ngoại lai ra sao. Lấy một phần dư bằng 10 lần độ rộng của nhiễu. Với phân phối Gauss, đó là $$r = 10\sigma$$, nên mật độ chứa thừa số $$e^{-10^2/2} = e^{-50}$$, khoảng $$2 \times 10^{-22}$$. Một điểm như vậy gần như không bao giờ xảy ra, nên đường khớp phải dịch rất nhiều về phía nó để phần dư nhỏ lại. Với phân phối Laplace, $$\lvert r \rvert = 10b$$ cho thừa số $$e^{-10}$$, khoảng $$0.00005$$. Điều đó hiếm nhưng vẫn có thể xảy ra, nên một điểm ngoại lai kéo đường khớp ít hơn nhiều.

**Đầu ra Bernoulli cho cross-entropy nhị phân.** Biến Bernoulli chỉ nhận hai giá trị 0 và 1, như khi tung đồng xu. Vậy giả sử nhãn $$y$$ là 0 hoặc 1, và $$p = P(y = 1 \mid x)$$ là xác suất dự đoán rằng nhãn bằng 1 với đầu vào $$x$$. Một công thức gói được cả hai trường hợp: $$P(y \mid x) = p^{y}(1 - p)^{1 - y}$$ (bằng $$p$$ khi $$y = 1$$ và bằng $$1 - p$$ khi $$y = 0$$). Lấy $$-\log$$:

$$
-\log P(y \mid x) = -y \log p - (1 - y)\log(1 - p).
$$

**Đầu ra categorical cho cross-entropy.** Biến categorical nhận một trong $$K$$ giá trị, như khi gieo một con xúc xắc có $$K$$ mặt. Nếu các xác suất dự đoán là $$p_1, \dots, p_K$$ và lớp quan sát được là $$y$$, thì xác suất của điều ta quan sát được là $$p_y$$, nên loss là $$-\log p_y$$ ([[Cross-Entropy and KL Divergence]]).

**Từ một ví dụ đến cả tập dữ liệu.** Với các ví dụ độc lập, likelihood là một tích, và $$-\log$$ biến tích thành tổng: $$-\log \prod_i p(y_i \mid x_i) = \sum_i -\log p(y_i \mid x_i)$$. ($$\prod$$ nghĩa là nhân trên mọi ví dụ, $$\sum$$ nghĩa là cộng.) Vậy cực tiểu hóa loss trung bình cũng chính là cực đại hóa likelihood của cả tập dữ liệu. Theo nghĩa này, chọn một trong các loss trên tức là giả định mô hình nhiễu tương ứng.

## Mỗi loss ước lượng điều gì {#what-each-loss-estimates}

Giả sử mô hình chỉ được phép dự đoán một hằng số $$c$$ cho cả $$n$$ giá trị đích. Mỗi loss sẽ chọn $$c$$ nào?

**Loss bình phương chọn giá trị trung bình.** Cho đạo hàm của loss trung bình bằng 0:

$$
\frac{d}{dc}\,\frac{1}{n}\sum_i (y_i - c)^2 = -\frac{2}{n}\sum_i (y_i - c) = 0 \quad\Longrightarrow\quad c = \frac{1}{n}\sum_i y_i = \bar{y}.
$$

**Loss trị tuyệt đối chọn trung vị.** Mỗi số hạng $$\lvert y_i - c \rvert$$ có độ dốc $$-1$$ nếu $$y_i > c$$ và $$+1$$ nếu $$y_i < c$$. Cộng tất cả lại, độ dốc của tổng bằng (số giá trị đích nằm dưới $$c$$) trừ (số giá trị đích nằm trên $$c$$). Nó đổi từ âm sang dương tại điểm có số giá trị đích nằm dưới bằng số nằm trên. Đó là **trung vị** (median), giá trị đứng giữa khi sắp các giá trị đích theo thứ tự.

Với các giá trị đích $$(1, 2, 3, 4, 100)$$, trung bình là $$110/5 = 22$$ còn trung vị là $$3$$. Điểm ngoại lai duy nhất, 100, kéo trung bình ra xa bốn điểm còn lại. Trung vị vẫn bằng 3 dù số 100 có là 1,000 đi nữa. Một loss cho kết quả ít thay đổi vì vài điểm ngoại lai được gọi là **bền vững** (robust). Loss trị tuyệt đối là bền vững, và loss Huber cũng vậy, vì nó cũng tuyến tính với các phần dư lớn.

Điều này vẫn đúng với mô hình có dự đoán phụ thuộc vào đầu vào $$x$$. Hãy nghĩ đến mọi giá trị đích xuất hiện cùng một $$x$$ cụ thể, chẳng hạn cân nặng của tất cả những con chim có vây dài 200 mm. Với loss bình phương, dự đoán tốt nhất cho $$x$$ đó là trung bình của chúng, viết là $$\mathbb{E}[y \mid x]$$ và gọi là **trung bình có điều kiện**. Với loss trị tuyệt đối thì đó là trung vị của chúng, gọi là **trung vị có điều kiện**.

Với cross-entropy, dự đoán tốt nhất là dãy các xác suất thật. Gọi $$q_k$$ là xác suất thật của lớp $$k$$ với đầu vào này, và $$p_k$$ là xác suất dự đoán. Loss kỳ vọng là $$-\sum_k q_k \log p_k = H(q) + \mathrm{KL}(q \,\Vert\, p)$$, tổng của hai phần ([[Cross-Entropy and KL Divergence]]). Entropy $$H(q)$$ không phụ thuộc vào dự đoán. Phân kỳ KL đo $$p$$ cách $$q$$ bao xa và chỉ bằng 0 khi $$p = q$$. Vậy loss nhỏ nhất khi mô hình dự đoán đúng các xác suất thật. Nếu những đầu vào kiểu này là spam trong 70% trường hợp thì câu trả lời tốt nhất là 0.7, không phải 1. Các xác suất khớp với tần suất thật như vậy được gọi là **được hiệu chuẩn** (calibrated).

Hình 2 cho thấy cả hai hành vi trên dữ liệu thật: vài giá trị đích sai kéo từng loss hồi quy đi như thế nào, và cross-entropy với sai số bình phương phục hồi sau các lỗi sai tự tin ra sao.

<figure class="nb-fig">
<img src="/assets/img/notebook/loss-functions-robustness.png" alt="Ba hình con. a: cân nặng chim cánh cụt theo chiều dài vây, trong đó 17 trên 342 giá trị cân nặng bị thay bằng giá trị tính theo pound, nằm cao hẳn so với phần còn lại; đường khớp theo loss bình phương bị kéo lên, còn đường theo trị tuyệt đối và Huber nằm chồng lên đường bình phương tối thiểu khớp trên dữ liệu sạch. b: sai số của từng đường khớp so với cân nặng thật khi tỉ lệ dòng ghi theo pound tăng từ 0 đến 30%; sai số của loss bình phương tăng từ 0.39 lên 1.61 kg, còn sai số của trị tuyệt đối và Huber luôn dưới 0.49 kg. c: accuracy huấn luyện của logistic regression trên chữ số 3 và 8 theo số bước gradient, bắt đầu từ bộ trọng số đoán sai mọi ảnh một cách tự tin; với cross-entropy, accuracy vượt 90% sau 10 bước ở learning rate 1 và 2 bước ở learning rate 10, với sai số bình phương trên xác suất thì cần 106 và 13 bước." loading="lazy">
<figcaption>Hình 2. Lựa chọn loss tác động thế nào, trên dữ liệu thật. (a) Cân nặng của 342 con chim cánh cụt, trong đó 5% bị nhập nhầm theo pound: đường bình phương tối thiểu bị kéo về phía các dòng sai, còn loss trị tuyệt đối và Huber hầu như không đổi. (b) Sai số so với cân nặng thật khi ngày càng nhiều dòng bị sai: bình phương tối thiểu đi từ 0.39 kg lên 1.61 kg khi 30% dòng sai, hai loss kia luôn dưới 0.49 kg. (c) Một bộ phân loại chữ số viết tay 3 và 8, bắt đầu ở trạng thái sai mọi ảnh một cách rất tự tin: với cross-entropy nó đúng hơn 90% sau 10 bước huấn luyện, với sai số bình phương cần tới 106 bước. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0 (lỗi nhập liệu là mô phỏng); Optical Recognition of Handwritten Digits, Alpaydin and Kaynak (1998), UCI, CC BY 4.0, đi kèm scikit-learn. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Dự đoán một khoảng giá trị {#predicting-a-range}

Các loss ở trên trả về một con số cho mỗi đầu vào. Có hai loss thông dụng còn cho biết con số đó có thể lệch bao xa.

**Quantile loss** (loss phân vị, còn gọi là pinball loss) dành cho trường hợp hai hướng sai bị phạt khác nhau.

*Ví dụ.* Một tiệm bánh mất 3 € cho mỗi ổ bánh đáng lẽ bán được mà không có, và 1 € cho mỗi ổ bị ế. Trong năm ngày vừa qua, tiệm có thể bán được $$8, 10, 12, 14, 30$$ ổ. Mỗi ngày tiệm nên làm bao nhiêu ổ? Lấy 12 ổ làm ví dụ. Vào ngày có thể bán 8 ổ, tiệm ế 4 ổ, mất $$4 \cdot 1 = 4$$ €. Vào ngày có thể bán 30 ổ, tiệm thiếu 18 ổ, mất $$18 \cdot 3 = 54$$ €. Bảng dưới cộng cả năm ngày theo thứ tự trên:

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

Chỉ tỉ lệ giữa hai mức phạt là quan trọng. Tiệm bánh mất 3 € so với 1 €, nên $$q = 3/(3 + 1) = 0.75$$ và $$1 - q = 0.25$$. Nhân với 4, ta được đúng 3 € và 1 €.

Dự đoán tốt nhất là **phân vị mức $$q$$**, tức giá trị có một tỉ lệ $$q$$ số giá trị đích nằm dưới nó. Để thấy vì sao, hãy lặp lại lập luận về độ dốc ở trên. Tổng độ dốc bằng $$(1 - q)$$ nhân số giá trị đích nằm dưới $$\hat y$$, trừ $$q$$ nhân số nằm trên, và nó bằng 0 khi một tỉ lệ $$q$$ số giá trị đích nằm bên dưới. Ở tiệm bánh, có ba trong năm ngày nằm dưới 14 (60%), còn dưới giá trị kế tiếp, 30, có bốn ngày (80%). Vì vậy độ dốc đổi dấu tại 14, nơi tỉ lệ này vượt qua 75%. Khi $$q = 0.5$$, loss này bằng một nửa loss trị tuyệt đối, và phân vị chính là trung vị.

Vậy hai mức phạt đã quyết định $$q$$, bạn không cần thử nhiều giá trị. Loss này còn cho ta một khoảng. Hãy huấn luyện một đầu ra ở $$q = 0.05$$ và một đầu ra ở $$q = 0.95$$: nếu cả hai đều đúng, 5% giá trị đích nằm dưới đầu ra thứ nhất và 5% nằm trên đầu ra thứ hai, nên 90% nằm giữa hai đầu ra. Cách này không cần giả định gì về hình dạng của nhiễu. Nhưng 90% mới chỉ là mức ta nhắm tới. Trên những ví dụ không dùng để huấn luyện, hãy đếm xem bao nhiêu giá trị đích thật sự rơi vào khoảng đó (gọi là **độ phủ**, coverage). Nếu không phải 90%, một phương pháp tên là conformal prediction có thể nới rộng hoặc thu hẹp khoảng cho đến khi đạt được ([[Calibration and Uncertainty]]).

**Hợp lý Gauss với phương sai được học.** Phép suy ra loss bình phương ở trên giả định một $$\sigma$$ cố định. Nếu nhiễu thay đổi theo đầu vào (nhiễu **heteroscedastic**, tức phương sai không đều: chuyến đi 5 phút dễ đoán giờ hơn chuyến đi 5 tiếng), hãy để mô hình xuất ra hai con số cho mỗi đầu vào: chính dự đoán, giờ viết là $$\mu(x)$$, và phương sai của nhiễu $$\sigma(x)^2$$. Số hạng chứa $$\log \sigma^2$$ giờ phụ thuộc vào đầu ra của mô hình, nên ta không bỏ nó được nữa ("const" là phần $$\tfrac12 \log 2\pi$$ không bao giờ thay đổi):

$$
-\log p(y \mid x) = \frac{(y - \mu(x))^2}{2\sigma(x)^2} + \tfrac12 \log \sigma(x)^2 + \text{const}.
$$

Số hạng thứ nhất cho phép mô hình bào chữa một sai số lớn bằng cách khai $$\sigma$$ lớn; số hạng thứ hai bắt nó trả giá cho lời khai đó. Với sai số $$y - \mu(x) = 2$$, ta bỏ hằng số đi và tính loss $$\frac{2^2}{2\sigma^2} + \log \sigma$$ cho ba giá trị của $$\sigma$$:

- $$\sigma = 1$$: $$2 + 0 = 2.0$$
- $$\sigma = 2$$: $$0.5 + 0.69 = 1.19$$
- $$\sigma = 4$$: $$0.125 + 1.386 = 1.51$$

$$\sigma$$ tốt nhất đúng bằng độ lớn thật của sai số, là 2. Trong thực tế, mô hình xuất ra $$\log \sigma^2$$ thay vì $$\sigma^2$$. Logarit có thể là số bất kỳ, dương hay âm, còn phương sai thì phải luôn dương, và loss khi đó không bao giờ chia cho 0 (Kendall and Gal, 2017).

Loss này có thể bị kẹt. Gradient của nó theo $$\mu$$ là $$(\mu - y)/\sigma^2$$. Ở những vùng ban đầu khớp kém, mô hình học một $$\sigma$$ lớn. Chia cho $$\sigma^2$$ lớn làm gradient nhỏ đi, nên dự đoán ở đó hầu như không cải thiện và có thể cứ kém mãi (Seitzer et al., 2022). Để kiểm tra, hãy huấn luyện cùng mô hình đó với loss bình phương thông thường. Nếu dự đoán của nó có sai số bình phương thấp hơn $$\mu(x)$$, thì phương sai được học đang cản trở $$\mu(x)$$. Ngoài ra, $$\sigma(x)$$ mô tả nhiễu trong dữ liệu, chứ không phải sự thiếu hiểu biết của mô hình về những đầu vào nó chưa từng thấy.

## Các loss khác, và thước đo bạn báo cáo {#other-losses-and-the-metric-you-report}

- [[Support Vector Machines]] dùng hinge loss $$\max(0, 1 - y s)$$ trên một điểm số $$s$$ và nhãn $$y$$ bằng $$-1$$ hoặc $$+1$$. Nó bằng 0 khi điểm số có dấu đúng và độ lớn ít nhất là 1, còn lại thì tăng tuyến tính.
- [[Regularization|Chính quy hóa]] cộng thêm vào loss một khoản phạt khi các trọng số lớn (trọng số là những tham số nhân với đầu vào).
- [[Language Models|Mô hình ngôn ngữ]] dự đoán từ hoặc mẩu từ (token) tiếp theo của một văn bản, và được huấn luyện bằng cross-entropy, trong đó các lớp là mọi token mà nó biết. Nếu loss trung bình là $$L$$ thì con số $$e^{L}$$ gọi là **perplexity**. Perplexity bằng 20 nghĩa là mô hình phân vân như thể chọn đều giữa 20 token.
- **Focal loss** (Lin et al., 2017) là $$-(1 - p)^\gamma \log p$$, với $$p$$ là xác suất của lớp đúng và $$\gamma$$ (gamma) là một số do bạn chọn. Nó bằng cross-entropy nhân với thừa số $$(1 - p)^\gamma$$, thừa số này gần 0 với những ví dụ mô hình đã làm đúng. Nếu không có nó, hàng nghìn ví dụ dễ cộng lại có thể cho loss lớn hơn vài ví dụ khó. Với $$\gamma = 2$$, một ví dụ có $$p = 0.9$$ nhận thừa số $$0.1^2 = 0.01$$, nên được tính nhẹ hơn 100 lần. Bài báo dùng loss này trong một mô hình phát hiện vật thể, loại mô hình tìm vật trong ảnh bằng cách kiểm tra rất nhiều khung ứng viên, mà gần như mọi khung chỉ chứa nền. Ở đó nó nâng average precision, một điểm số từ 0 đến 100 được giải thích trong [[Evaluation Metrics]], từ 31.1 lên 34.0. Cái giá phải trả là loss này không còn nhỏ nhất tại xác suất thật. Nếu xác suất thật là 0.9 thì đầu ra có loss kỳ vọng nhỏ nhất với $$\gamma = 2$$ chỉ khoảng 0.69 (tìm được bằng cách tính loss với mọi giá trị của $$p$$), nên xác suất của mô hình trở nên quá dè dặt. Xem [[Object Detection]] và [[Data Quality]].
- **Loss xếp hạng và loss contrastive** chấm điểm các *phép so sánh*, dùng khi không có giá trị đúng cho từng mục riêng lẻ. Giả sử người ta thích câu trả lời A hơn câu trả lời B, và mô hình cho chúng điểm số $$s_{+}$$ và $$s_{-}$$. Loss theo cặp $$-\log \sigma(s_{+} - s_{-})$$, với $$\sigma$$ là hàm sigmoid ở trên, nhỏ khi mục được ưa thích hơn có điểm cao hơn. Nó dùng để huấn luyện các mô hình chấm điểm câu trả lời của chatbot, gọi là reward model ([[RLHF and DPO]]). InfoNCE là cross-entropy với các lớp là những ứng viên ghép cặp: chẳng hạn, cho một bức ảnh, hãy chọn đúng chú thích của nó trong nhiều chú thích ([[Contrastive Learning]]).

Loss bạn dùng để huấn luyện không nhất thiết phải là con số bạn báo cáo. Bạn có thể báo cáo accuracy, tức tỉ lệ trả lời đúng, hoặc các điểm số khác trong bài [[Evaluation Metrics]]. Không thể dùng accuracy để huấn luyện trực tiếp: một thay đổi rất nhỏ của tham số thường không làm đổi câu trả lời nào, nên độ dốc của nó bằng 0 gần như ở mọi nơi. Một loss như cross-entropy thay đổi trơn tru và được dùng thay cho nó.

**Chọn thế nào.** Hãy bắt đầu từ mục đích sử dụng của dự đoán:

| Bạn cần | Bắt đầu với |
|---|---|
| Giá trị trung bình (tổng lượng, điện năng tiêu thụ) | Loss bình phương |
| Giá trị điển hình, khi có vài giá trị đích sai hoặc cực đoan | Loss trị tuyệt đối hoặc Huber |
| Một mức an toàn hoặc một khoảng; sai một phía đắt hơn phía kia | Quantile loss |
| Một con số kèm mức nhiễu, khi nhiễu gần với Gauss | Hợp lý Gauss với phương sai được học |
| Xác suất của các lớp | Cross-entropy |
| Xác suất của các lớp, khi phần lớn ví dụ là dễ và chỉ vài ví dụ khó | Cross-entropy trước, rồi thử focal loss |
| Thứ tự hoặc sự ghép cặp giữa các mục | Loss theo cặp hoặc loss contrastive |

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình chỉ được dự đoán một hằng số $$c$$ cho các giá trị đích $$1, 2, 6$$. Giá trị $$c$$ nào cực tiểu hóa MSE, giá trị nào cực tiểu hóa MAE, và mỗi loss bằng bao nhiêu tại điểm cực tiểu của nó?</summary>

MSE đạt cực tiểu tại trung bình, $$c = (1 + 2 + 6)/3 = 3$$. Các bình phương sai số là $$4, 1, 9$$, nên MSE bằng $$14/3 \approx 4.67$$. MAE đạt cực tiểu tại trung vị, giá trị đứng giữa $$c = 2$$. Các sai số tuyệt đối là $$1, 0, 4$$, nên MAE bằng $$5/3 \approx 1.67$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một bộ phân loại dùng sigmoid gán cho lớp đúng xác suất $$p = 0.01$$. Hãy so sánh gradient theo logit khi dùng cross-entropy và khi dùng sai số bình phương $$(1 - p)^2$$, rồi cho biết điều đó ảnh hưởng thế nào tới việc huấn luyện.</summary>

Cross-entropy cho $$p - 1 = -0.99$$. Sai số bình phương cho $$2(p - 1)\,p(1 - p) = 2 \times (-0.99) \times 0.01 \times 0.99 \approx -0.0196$$, nhỏ hơn năm mươi lần, vì bị nhân với độ dốc $$p(1 - p)$$ của sigmoid. Cross-entropy đẩy mạnh nhất ở các lỗi sai tự tin; sai số bình phương trên xác suất thì gần như không nhúc nhích được chúng (Hình 2c).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"Muốn cross-entropy thấp, bộ phân loại nên luôn đặt xác suất 1 cho lớp nó đoán." Câu này sai ở đâu?</summary>

Nếu các đầu vào kiểu này chỉ thuộc lớp được đoán trong 70% trường hợp, thì 30% còn lại sẽ bị phạt $$-\log 0 = \infty$$. Chỉ một trường hợp như vậy là đủ làm loss trung bình bằng vô cùng. Loss kỳ vọng bằng $$H(q) + \mathrm{KL}(q \,\Vert\, p)$$: một phần không phụ thuộc vào dự đoán, cộng với khoảng cách từ xác suất dự đoán $$p$$ tới xác suất thật $$q$$. Nó nhỏ nhất khi $$p = q$$, ở đây nghĩa là dự đoán 0.7 (xem [Mỗi loss ước lượng điều gì](#what-each-loss-estimates)).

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

(b) Mức ảnh hưởng khi ngày càng nhiều dòng bị sai, đo bằng RMSE (căn bậc hai của MSE, nên có đơn vị kg) của từng đường khớp so với cân nặng thật (trung bình qua 20 lần chọn ngẫu nhiên các dòng sai). Bình phương tối thiểu đi từ 0.39 kg lên 0.48 khi 5% dòng sai, 0.66 khi 10% và 1.61 khi 30%. Trị tuyệt đối luôn ở mức 0.45 trở xuống, Huber ở mức 0.48 trở xuống.

(c) [[Logistic Regression]], một bộ phân loại tuyến tính có sigmoid ở cuối, phân biệt chữ số 3 với 8 trên 357 ảnh chữ số của scikit-learn. Learning rate quyết định độ lớn của mỗi bước huấn luyện. Mô hình bắt đầu từ bộ trọng số gán cho lớp đúng xác suất trung bình chỉ 0.008. Với cross-entropy, accuracy huấn luyện vượt 90% sau 10 bước gradient ở learning rate 1 (2 bước ở learning rate 10). Sai số bình phương trên xác suất cần 106 bước (13 bước ở learning rate 10), vì gradient của nó mang thừa số p(1 − p), gần như bằng 0 với các lỗi sai tự tin.

</div>
