---
title: Logistic Regression
subtitle: "Hồi quy logistic"
updated: 2027-01-01
order: 2
tags: [supervised, classification]
aliases: [Sigmoid]
---

> **Vì sao quan trọng?** Phần lớn các câu hỏi có/không trong học máy (thư rác hay không, người dùng có nhấp hay không, token tiếp theo có phải là "the" hay không) cần một *xác suất*, chứ không chỉ một nhãn. Logistic regression (hồi quy logistic) là mô hình đơn giản nhất cho ra một xác suất: một điểm số tuyến tính được "nén" qua hàm sigmoid, và được huấn luyện bằng cross-entropy. Nó cũng chính là một nơ-ron đơn lẻ trong mạng nơ-ron.

**Cần biết trước:** [[Dot Product and Norms]] · [[Maximum Likelihood Estimation]] · [[Cross-Entropy and KL Divergence]] · [[Loss Functions]] · [[Linear Regression]]<br>**Đọc tiếp:** [[Softmax]] · [[Neural Networks]] · [[Support Vector Machines]] · [[Gradient Descent]]
{: .nb-path}

## Từ điểm số đến xác suất {#from-a-score-to-a-probability}

Tính một điểm số như trong [[Linear Regression|linear regression]]: số dương lớn nghĩa là "chắc chắn thuộc lớp 1", số âm lớn nghĩa là "chắc chắn thuộc lớp 0". Điểm số có thể là bất kỳ số thực nào, còn xác suất thì phải nằm trong $$[0, 1]$$, nên ta cho điểm số đi qua một hàm nén hình chữ S, gọi là **sigmoid**. Tập các đầu vào có điểm số đúng bằng 0 (xác suất 0.5) là một đường thẳng (một siêu phẳng): đó là **biên quyết định** (decision boundary).

**Mô hình.** Với đầu vào $$x$$ (có $$x_0 = 1$$ ứng với hệ số chặn, hay bias) và nhãn $$y \in \{0, 1\}$$,

$$
z = \theta^\top x, \qquad p = P(y = 1 \mid x) = \sigma(z) = \frac{1}{1 + e^{-z}}.
$$

Vài tính chất hữu ích của sigmoid: $$\sigma(0) = 0.5$$, $$\sigma(-z) = 1 - \sigma(z)$$, và $$\sigma'(z) = \sigma(z)(1 - \sigma(z))$$. Hàm ngược của nó là log-odds (logarit của tỉ số odds), $$z = \log\frac{p}{1 - p}$$, nên mô hình này nói rằng "log-odds tuyến tính theo $$x$$".

**Quy tắc quyết định.** Dự đoán 1 khi $$p \ge 0.5$$, điều này tương đương với $$\theta^\top x \ge 0$$. Biên $$\theta^\top x = 0$$ tuyến tính theo $$x$$. Tuy vậy, ngưỡng 0.5 chỉ là một lựa chọn: khi các lớp mất cân bằng, hoặc khi hai loại lỗi có cái giá khác nhau, hãy chọn ngưỡng dựa trên dữ liệu validation.

<figure class="nb-fig">
<svg viewBox="0 0 600 252" width="600" role="img" aria-label="Đường cong sigmoid với ngưỡng tại z = 0, và một biên quyết định tuyến tính tách hai lớp trong mặt phẳng">
<rect class="fm" x="155" y="40" width="115" height="170"/>
<line class="ax" x1="40" y1="210" x2="270" y2="210"/>
<line class="ax" x1="40" y1="210" x2="40" y2="40"/>
<line class="grid" x1="40" y1="125" x2="270" y2="125"/>
<line class="grid" x1="40" y1="40" x2="270" y2="40"/>
<text class="ts" x="34" y="214" text-anchor="end">0</text>
<text class="ts" x="34" y="129" text-anchor="end">0.5</text>
<text class="ts" x="34" y="44" text-anchor="end">1</text>
<text class="ts tc" x="40" y="224">−6</text>
<text class="ts tc" x="97.5" y="224">−3</text>
<text class="ts tc" x="155" y="224">0</text>
<text class="ts tc" x="212.5" y="224">3</text>
<text class="ts tc" x="270" y="224">6</text>
<path class="c1 thick" d="M40,209.6 L42.4,209.5 L44.8,209.5 L47.2,209.4 L49.6,209.3 L52,209.2 L54.4,209.1 L56.8,209 L59.2,208.9 L61.6,208.7 L64,208.5 L66.4,208.3 L68.8,208.1 L71.1,207.9 L73.5,207.6 L75.9,207.3 L78.3,206.9 L80.7,206.5 L83.1,206.1 L85.5,205.6 L87.9,205 L90.3,204.4 L92.7,203.7 L95.1,202.8 L97.5,201.9 L99.9,200.9 L102.3,199.8 L104.7,198.5 L107.1,197.1 L109.5,195.5 L111.9,193.8 L114.3,191.9 L116.7,189.7 L119.1,187.4 L121.5,184.8 L123.9,182 L126.2,179 L128.6,175.7 L131,172.1 L133.4,168.3 L135.8,164.3 L138.2,160 L140.6,155.5 L143,150.7 L145.4,145.8 L147.8,140.8 L150.2,135.6 L152.6,130.3 L155,125 L157.4,119.7 L159.8,114.4 L162.2,109.2 L164.6,104.2 L167,99.3 L169.4,94.5 L171.8,90 L174.2,85.7 L176.6,81.7 L179,77.9 L181.4,74.3 L183.8,71 L186.1,68 L188.5,65.2 L190.9,62.6 L193.3,60.3 L195.7,58.1 L198.1,56.2 L200.5,54.5 L202.9,52.9 L205.3,51.5 L207.7,50.2 L210.1,49.1 L212.5,48.1 L214.9,47.2 L217.3,46.3 L219.7,45.6 L222.1,45 L224.5,44.4 L226.9,43.9 L229.3,43.5 L231.7,43.1 L234.1,42.7 L236.5,42.4 L238.9,42.1 L241.2,41.9 L243.6,41.7 L246,41.5 L248.4,41.3 L250.8,41.1 L253.2,41 L255.6,40.9 L258,40.8 L260.4,40.7 L262.8,40.6 L265.2,40.5 L267.6,40.5 L270,40.4"/>
<line class="c2 dash" x1="155" y1="210" x2="155" y2="40"/>
<line class="cm dash" x1="40" y1="125" x2="270" y2="125"/>
<circle class="f2" cx="145.4" cy="145.8" r="4"/>
<text class="ts" x="139.4" y="149.8" text-anchor="end">σ(−0.5) = 0.38</text>
<text class="ts tc" x="97.5" y="104">dự đoán 0</text>
<text class="ts tc" x="218" y="104">dự đoán 1</text>
<text class="t tc" x="155" y="242">z = θᵀx</text>
<text class="tb tc" x="155" y="20">σ(z) = 1 / (1 + e⁻ᶻ)</text>
<line class="ax" x1="345" y1="210" x2="573" y2="210"/>
<line class="ax" x1="345" y1="210" x2="345" y2="35.2"/>
<text class="ts tc" x="383" y="224">1</text>
<text class="ts tc" x="421" y="224">2</text>
<text class="ts tc" x="459" y="224">3</text>
<text class="ts tc" x="497" y="224">4</text>
<text class="ts tc" x="535" y="224">5</text>
<text class="ts tc" x="335" y="176">1</text>
<text class="ts tc" x="335" y="138">2</text>
<text class="ts tc" x="335" y="100">3</text>
<text class="ts tc" x="335" y="62">4</text>
<line class="cm dash" x1="345" y1="179.5" x2="375.5" y2="210"/>
<line class="c2 thick" x1="345" y1="96" x2="459" y2="210"/>
<line class="cm dash" x1="371.5" y1="39" x2="542.5" y2="210"/>
<circle class="f1" cx="440" cy="134" r="4.5"/>
<circle class="f1" cx="466.6" cy="156.8" r="4.5"/>
<circle class="f1" cx="405.8" cy="92.2" r="4.5"/>
<circle class="f1" cx="474.2" cy="99.8" r="4.5"/>
<circle class="f1" cx="428.6" cy="69.4" r="4.5"/>
<circle class="f1" cx="504.6" cy="172" r="4.5"/>
<circle class="f1" cx="519.8" cy="118.8" r="4.5"/>
<circle class="f1" cx="459" cy="58" r="4.5"/>
<rect class="f2" x="360" y="168" width="8" height="8"/>
<rect class="f2" x="382.8" y="187" width="8" height="8"/>
<rect class="f2" x="401.8" y="171.8" width="8" height="8"/>
<rect class="f2" x="367.6" y="130" width="8" height="8"/>
<rect class="f2" x="352.4" y="190.8" width="8" height="8"/>
<rect class="f2" x="420.8" y="190.8" width="8" height="8"/>
<rect class="f2" x="356.2" y="92" width="8" height="8"/>
<rect class="f2" x="439.8" y="171.8" width="8" height="8"/>
<circle class="fb" cx="383" cy="153" r="6"/>
<circle class="c1 thick" cx="383" cy="153" r="5"/>
<text class="ts tc" x="386" y="170">(1, 1.5)</text>
<text class="ts" x="462" y="205.4">p = 0.5</text>
<text class="ts" x="545.6" y="205.4">p = 0.9</text>
<text class="ts" x="377.7" y="205.4">0.1</text>
<rect class="f2" x="345" y="234" width="8" height="8"/>
<text class="ts" x="357" y="242">lớp 0</text>
<circle class="f1" cx="530" cy="238" r="4.5"/>
<text class="ts" x="538" y="242">lớp 1</text>
<text class="tb tc" x="450" y="20">Biên θᵀx = 0 trong không gian x</text>
<text class="t tc" x="450" y="242">x₁</text>
<text class="t tc" x="335" y="40">x₂</text>
</svg>
<figcaption>Hình 1. Bên trái: sigmoid nén điểm số z = θᵀx thành một xác suất; dự đoán 1 khi σ(z) ≥ 0.5 cũng chính là khi z ≥ 0 (vùng tô bóng). Bên phải: với θ = (−3, 1, 1), biên z = 0 là đường thẳng x₁ + x₂ = 3 (màu cam); các đường nét đứt là nơi p = 0.1 và p = 0.9. Điểm được khoanh tròn (1, 1.5) sẽ được tính tay ở phần dưới.</figcaption>
</figure>

## Sigmoid từ đâu mà ra {#where-the-sigmoid-comes-from}

Vì sao lại là đúng hàm hình chữ S này? Nó tự xuất hiện khi bạn tính xác suất của một lớp bằng [[Bayes' Theorem|định lý Bayes]].

Lấy 1,000 tin nhắn, trong đó 400 tin là spam. Một từ nào đó xuất hiện trong 20% số tin spam và trong 2% số tin còn lại. Vậy có 80 tin spam và 12 tin thường chứa từ này, và một tin chứa từ này là spam với xác suất $$80 / (80 + 12) = 0.87$$. Tỉ lệ cược (odds) là 80 trên 12, và log của nó là $$\log(80/12) = 1.90$$. Đưa số này vào sigmoid: $$\sigma(1.90) = 0.87$$, đúng bằng xác suất ở trên.

Điều này đúng với mọi bài toán hai lớp. Chỉ cần thay các số đếm bằng hai tích "lớp đó phổ biến đến đâu" nhân với "$$x$$ dễ xuất hiện đến đâu trong lớp đó":

$$
P(y = 1 \mid x) = \frac{p(x \mid 1)\,\pi_1}{p(x \mid 1)\,\pi_1 + p(x \mid 0)\,\pi_0} = \frac{1}{1 + e^{-a(x)}}, \qquad a(x) = \log\frac{p(x \mid 1)\,\pi_1}{p(x \mid 0)\,\pi_0},
$$

trong đó $$\pi_k$$ là xác suất tiên nghiệm (prior) của các lớp (chia cả tử và mẫu cho tử số là thấy ngay). Như vậy xác suất hậu nghiệm (posterior) thật *luôn luôn* là sigmoid của log-odds $$a(x)$$.

Logistic regression chỉ đặt thêm một giả định: $$a(x)$$ tuyến tính theo $$x$$. Đây là một trường hợp mà giả định này đúng hoàn toàn. Cho $$x$$ là một con số, có phân phối $$\mathcal{N}(2, 1)$$ ở lớp 1 và $$\mathcal{N}(0, 1)$$ ở lớp 0, với hai xác suất tiên nghiệm bằng nhau. Khi đó

$$
a(x) = -\tfrac12 (x - 2)^2 + \tfrac12 x^2 = 2x - 2 .
$$

Các số hạng $$x^2$$ triệt tiêu nhau và chỉ còn lại một đường thẳng. Điều tương tự xảy ra với số chiều bất kỳ khi cả hai lớp đều có phân phối Gauss với cùng một ma trận hiệp phương sai.

## Cross-entropy từ hàm hợp lý Bernoulli {#cross-entropy-from-the-bernoulli-likelihood}

Coi $$y$$ là một biến Bernoulli với tham số $$p$$: $$P(y \mid x) = p^{y}(1 - p)^{1 - y}$$, bằng $$p$$ khi $$y = 1$$ và bằng $$1 - p$$ khi $$y = 0$$. Âm log-hợp lý (negative log-likelihood) của nó ([[Maximum Likelihood Estimation]]) chính là [[Cross-Entropy and KL Divergence|cross-entropy]] nhị phân:

$$
\ell(\theta) = -\big[y \log p + (1 - y)\log(1 - p)\big].
$$

Nó gần bằng 0 khi mô hình gán cho nhãn đúng một xác suất gần 1, và tăng lên vô hạn khi xác suất đó tiến về 0 (bài [[Loss Functions]] so sánh nó với sai số bình phương).

## Gradient, từng bước một {#the-gradient-step-by-step}

Xét một mẫu và áp dụng [[Chain Rule|quy tắc chuỗi]] dọc theo $$\theta \to z \to p \to \ell$$:

$$
\frac{\partial \ell}{\partial \theta} = \frac{\partial \ell}{\partial p} \cdot \frac{dp}{dz} \cdot \frac{\partial z}{\partial \theta}.
$$

**Đạo hàm của loss theo xác suất.** Lấy đạo hàm hai số hạng log rồi quy đồng mẫu số:

$$
\frac{\partial \ell}{\partial p} = -\frac{y}{p} + \frac{1 - y}{1 - p} = \frac{-y(1 - p) + (1 - y)p}{p(1 - p)} = \frac{p - y}{p(1 - p)}.
$$

**Đạo hàm của xác suất theo điểm số.** Viết $$\sigma(z) = (1 + e^{-z})^{-1}$$ rồi lấy đạo hàm:

$$
\sigma'(z) = \frac{e^{-z}}{(1 + e^{-z})^2} = \frac{1}{1 + e^{-z}} \cdot \frac{e^{-z}}{1 + e^{-z}} = \sigma(z)\,\big(1 - \sigma(z)\big) = p(1 - p).
$$

**Đạo hàm của điểm số theo trọng số.** $$z = \theta^\top x$$, nên $$\partial z / \partial \theta = x$$.

Nhân ba thừa số lại. Thừa số $$p(1 - p)$$ triệt tiêu:

$$
\nabla_\theta \ell = \frac{p - y}{p(1 - p)} \cdot p(1 - p) \cdot x = (p - y)\, x.
$$

Đây là "sai số nhân đầu vào", cùng dạng với gradient của linear regression. Trên $$n$$ mẫu, loss trung bình có gradient $$\frac{1}{n} X^\top (p - y)$$, với $$p$$ và $$y$$ giờ là các vector.

**Một cách kiểm tra nhanh hơn.** Thay $$p = \sigma(z)$$ vào loss. Nó rút gọn thành $$\ell = \log(1 + e^{z}) - yz$$, và đạo hàm theo $$z$$ ra ngay $$\sigma(z) - y$$.

Đây cũng là dạng nên dùng khi viết code, vì nó không bao giờ phải lấy log của một $$p$$ hay $$1 - p$$ đã bị làm tròn về 0. Các thư viện cung cấp nó dưới dạng một hàm gộp, thường gọi là "BCE with logits". Chúng tính nó theo công thức $$\max(z, 0) - yz + \log(1 + e^{-\lvert z \rvert})$$, để $$e^{z}$$ cũng không thể bị tràn số; xem [[Numerical Stability]].

**Vì sao sự triệt tiêu này quan trọng.** Sigmoid phẳng ở hai đầu: $$p(1 - p)$$ rất nhỏ khi $$p$$ gần 0 hoặc gần 1. Nếu ta dùng sai số bình phương $$(p - y)^2$$ trên xác suất, gradient theo $$z$$ sẽ là $$2(p - y)\,p(1 - p)$$ và vẫn mang thừa số nhỏ đó. Với một dự đoán sai mà rất tự tin, $$p = 0.01$$ trong khi $$y = 1$$, gradient này là $$-0.0196$$, còn cross-entropy cho $$p - y = -0.99$$, lớn hơn năm mươi lần. Hàm log trong cross-entropy bù trừ đúng phần phẳng của sigmoid, nhờ vậy mô hình học nhanh nhất từ chính những lỗi mà nó tự tin nhất ([[Loss Functions]]).

## Tính tay một bước gradient {#one-gradient-step-by-hand}

Cho $$\theta = (\theta_0, \theta_1, \theta_2) = (-3, 1, 1)$$, nên biên là $$x_1 + x_2 = 3$$ (Hình 1, bên phải). Xét mẫu $$x = (1, 1.5)$$ với nhãn thật $$y = 1$$.

1. Điểm số: $$z = -3 + 1 \cdot 1 + 1 \cdot 1.5 = -0.5$$.
2. Xác suất: $$p = \sigma(-0.5) = 1/(1 + e^{0.5}) = 1/2.6487 = 0.378$$. Mô hình dự đoán lớp 0: một lỗi.
3. Loss: $$-\log 0.378 = 0.974$$.
4. Gradient (với $$x_0 = 1$$): $$(p - y)\,x = -0.622 \times (1, 1, 1.5) = (-0.622, -0.622, -0.934)$$.
5. Một bước gradient với learning rate $$\eta = 0.5$$: $$\theta \leftarrow \theta - \eta \nabla = (-2.689, 1.311, 1.467)$$.

Giờ $$z = -2.689 + 1.311 + 1.5 \times 1.467 = 0.823$$ và $$p = \sigma(0.823) = 0.695$$: điểm này đã được phân loại đúng và loss giảm xuống $$0.364$$. Biên đã dịch về phía các điểm lớp 0, và điểm này giờ nằm ở phía lớp 1.

<figure class="nb-fig">
<div class="nb-widget" data-widget="logistic" data-config='{"dim":2,"w":[1,1],"b":-3}'></div>
<figcaption>Hình 2. Thử xem: các thanh trượt bắt đầu ở θ = (−3, 1, 1), đúng như bước tính tay ở trên; điểm (1, 1.5) là một trong các điểm bị phân loại sai được khoanh tròn (như ở Hình 1, lớp 1 là các hình tròn màu xanh dương). Thay đổi b thì biên trượt đi; xoay các trọng số thì biên quay. Nhân cả ba với cùng một hệ số thì đường thẳng đứng yên, nhưng hai đường nét đứt p = 0.1 và p = 0.9 sát lại gần nhau: mô hình trở nên tự tin hơn, làm giảm loss trên các điểm đúng và tăng loss trên các điểm sai. Nhấn Khớp để chạy gradient descent trên log-loss trung bình, 50 bước mỗi lần nhấn.</figcaption>
</figure>

## Hàm lồi, nên gradient descent tìm được nghiệm tối ưu {#convex-so-gradient-descent-finds-the-optimum}

Lấy đạo hàm của gradient $$(\sigma(\theta^\top x) - y)\,x$$ thêm một lần nữa: chỉ có $$\sigma$$ phụ thuộc vào $$\theta$$, nên mỗi mẫu đóng góp $$p(1 - p)\, x x^\top$$ vào ma trận [[Hessian]]:

$$
H = \frac{1}{n} \sum_{i=1}^n p_i (1 - p_i)\, x_i x_i^\top = \frac{1}{n} X^\top S X, \qquad S = \operatorname{diag}\big(p_i(1 - p_i)\big).
$$

Với mọi hướng $$v$$, $$v^\top H v = \frac{1}{n}\sum_i p_i(1 - p_i)(x_i^\top v)^2 \ge 0$$, vì mọi thừa số trong tổng đều bằng 0 hoặc dương. Vậy loss không cong xuống theo bất kỳ hướng nào: nó là hàm [[Convexity|lồi]] theo $$\theta$$, và không có cực tiểu cục bộ xấu nào.

Bài toán không có nghiệm dạng đóng, vì cho $$X^\top(p - y) = 0$$ ta được các phương trình phi tuyến theo $$\theta$$. Nhưng [[Gradient Descent]], tức lặp lại bước nhỏ đã tính tay ở trên, vẫn đến được cực tiểu toàn cục.

Có một ngoại lệ: nếu các lớp tách được hoàn toàn, sẽ không có cực tiểu hữu hạn. Nhân $$\theta$$ với một số lớn thì biên vẫn nằm yên chỗ cũ nhưng mọi dự đoán đều tự tin hơn, nên loss cứ giảm mãi khi $$\lVert \theta \rVert \to \infty$$ và các trọng số tăng không giới hạn. [[Regularization|Chính quy hóa]] giúp lấy lại một nghiệm tối ưu hữu hạn.

Có hai điểm thực hành về các bộ giải, được giải thích đầy đủ trong những bài sau:

- **Bước lớn đến đâu thì an toàn.** Vì $$p(1 - p) \le \tfrac14$$, độ cong không bao giờ lớn hơn độ cong của hàm bậc hai cố định có Hessian $$\frac{1}{4n} X^\top X$$. Do đó một learning rate nhỏ hơn $$2$$ chia cho trị riêng lớn nhất của ma trận đó là an toàn (xem [[Gradient Descent]]).
- **Phương pháp Newton.** Các bộ giải cổ điển dùng độ cong để chọn bước đi, $$\theta \leftarrow \theta - H^{-1}\nabla$$. Mỗi bước Newton giải một bài toán bình phương tối thiểu có trọng số $$S$$, vì thế cách làm này còn có tên là iteratively reweighted least squares (bình phương tối thiểu có trọng số lặp lại).

Hình 3 đưa tất cả những điều trên vào dữ liệu thật: các xác suất mà mô hình đưa ra, có thể tin chúng như xác suất thật hay không, và chuyện gì xảy ra khi các lớp tách được hoàn toàn.

<figure class="nb-fig">
<img src="/assets/img/notebook/logistic-regression-penguins.png" alt="Ba ô hình. a: 333 con chim cánh cụt vẽ theo khối lượng cơ thể (trục x, kg) và độ dày mỏ (trục y, mm), con cái màu cam và con đực màu xanh dương, chia thành hai cụm (Adelie và Chinstrap ở góc trên bên trái, Gentoo ở góc dưới bên phải); một đường chéo liền có hệ số góc âm đánh dấu p = 0.5 và hai đường nét đứt song song đánh dấu p = 0.1 và p = 0.9, tách hai giới tính trong cả hai cụm. b: biểu đồ độ tin cậy; trục x là xác suất dự đoán trên dữ liệu giữ lại, trục y là tỉ lệ chim cánh cụt thực sự là con đực, mười khoảng chia có thanh sai số nằm sát đường chéo, với 110 và 112 con ở hai khoảng ngoài cùng và 7 đến 23 con ở các khoảng giữa. c: chuẩn L2 của trọng số theo số bước gradient descent trên trục log từ 1 đến 100000, cho một bài toán tách được; không có phạt (màu đỏ) thì chuẩn cứ tăng lên đến khoảng 23, có phạt L2 (màu xanh dương) thì nó chững lại gần 3.2 sau khoảng 100 bước." loading="lazy">
<figcaption>Hình 3. Logistic regression trên dữ liệu chim cánh cụt thật. (a) Đực hay cái, dựa vào khối lượng cơ thể và độ dày mỏ: biên là một đường thẳng, và mô hình không chắc chắn trong dải quanh nó. (b) Có tin được các xác suất không? Trong số những con được gán p ≈ 0.75, khoảng 76% là con đực, nên các điểm bám theo đường chéo. (c) Hai loài mà một đường thẳng tách được hoàn toàn: không có phạt thì trọng số tăng mãi, còn một mức phạt L2 nhỏ cho nghiệm hữu hạn. <a href="#figure-3-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Gorman, Williams và Fraser (2014), chim cánh cụt quần đảo Palmer, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Một nơ-ron, nhiều hậu duệ {#one-neuron-many-descendants}

- [[Softmax]] tổng quát hóa sigmoid cho $$K$$ lớp; khi chỉ có hai lớp, softmax chính là sigmoid của hiệu hai điểm số.
- [[Neural Networks]]: một nơ-ron đơn với hàm sigmoid chính là logistic regression; một mạng nơ-ron là logistic regression trên các đặc trưng mà nó tự học ra.
- [[Support Vector Machines]] dùng cùng một biên tuyến tính nhưng với hinge loss, loại loss chỉ quan tâm đến lề (margin).
- [[Language Models]] và [[Attention]] dựa trên cùng một khuôn mẫu "tính điểm số, rồi chuẩn hóa thành xác suất".
- Các bộ phân loại nhị phân ở khắp nơi (dự đoán lượt nhấp, điểm rủi ro y khoa) vẫn thường là logistic regression, vì các trọng số dễ diễn giải dưới dạng log-odds.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình một đặc trưng có $$\theta = (\theta_0, \theta_1) = (-1, 2)$$. Với ví dụ $$x = 1$$ có nhãn $$y = 0$$, hãy tính $$p$$, loss và gradient.</summary>

$$z = -1 + 2 = 1$$, nên $$p = \sigma(1) = 0.731$$. Loss bằng $$-\log(1 - 0.731) = -\log 0.269 = 1.31$$. Với $$x_0 = 1$$, gradient là $$(p - y)\,x = 0.731 \times (1, 1) = (0.731, 0.731)$$, nên một bước gradient sẽ làm cả hai trọng số giảm xuống.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong một mô hình đã khớp, trọng số của một đặc trưng là $$0.7$$. Khi đặc trưng đó tăng thêm 1 còn các đặc trưng khác giữ nguyên, tỉ số odds dự đoán $$p/(1 - p)$$ thay đổi thế nào?</summary>

Log-odds $$z = \theta^\top x$$ tăng 0.7, nên odds được nhân với $$e^{0.7} \approx 2.0$$. Còn bản thân xác suất thay đổi bao nhiêu thì tùy vào điểm xuất phát, vì sigmoid phẳng ở cả hai đầu.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trên một tập huấn luyện mà hai lớp tách được hoàn toàn, gradient descent thuần trên log-loss có vẻ không bao giờ hội tụ. Vì sao?</summary>

Không tồn tại điểm cực tiểu hữu hạn. Phóng to $$\theta$$ giữ nguyên vị trí đường biên nhưng làm mọi dự đoán tự tin hơn, nên loss cứ giảm dần về 0 khi $$\lVert \theta \rVert \to \infty$$. Một khoản phạt L2 sẽ khôi phục nghiệm tối ưu hữu hạn (Hình 3c).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Gradient descent trên loss logistic có thể bị kẹt ở một cực tiểu cục bộ tồi không?</summary>

Không. Ma trận Hessian là $$\frac1n X^\top S X$$ với các trọng số không âm $$p_i(1 - p_i)$$, nên $$v^\top H v \ge 0$$ theo mọi hướng và loss là hàm lồi: mọi điểm cực tiểu đều là cực tiểu toàn cục (xem [Hàm lồi, nên gradient descent tìm được nghiệm tối ưu](#convex-so-gradient-descent-finds-the-optimum)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình logistic đánh dấu các giao dịch gian lận; bỏ sót một vụ gian lận tốn kém hơn nhiều so với kiểm tra một giao dịch trung thực. Có nên đánh dấu khi $$p \ge 0.5$$ không?</summary>

Chưa chắc. Ngưỡng 0.5 cực tiểu hóa số lỗi, và đó chỉ là mục tiêu đúng khi hai loại sai lầm có chi phí như nhau. Gọi $$c_{\text{FN}}$$ là chi phí khi bỏ sót một vụ gian lận và $$c_{\text{FP}}$$ là chi phí khi kiểm tra một giao dịch trung thực. Cho giao dịch đi qua tốn trung bình $$p\, c_{\text{FN}}$$, còn đánh dấu nó tốn trung bình $$(1 - p)\, c_{\text{FP}}$$, nên hãy đánh dấu khi $$p > c_{\text{FP}}/(c_{\text{FP}} + c_{\text{FN}})$$. Nếu bỏ sót một vụ gian lận tốn gấp 19 lần một lần kiểm tra thừa, ngưỡng là $$1/20 = 0.05$$ (xem phần [[Data Quality#Threshold moving|dời ngưỡng]]). Cách này cần các xác suất đã được hiệu chuẩn; nếu không có, hãy chọn ngưỡng trên dữ liệu validation theo các chi phí đó.

</details>

## Tìm hiểu thêm {#learn-more}

- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): phần "Classification and logistic regression" (sigmoid, hàm hợp lý, gradient ascent, phương pháp Newton).
- [An Introduction to Statistical Learning](https://www.statlearning.com/), chương 4 "Classification", mục 4.3 "Logistic Regression".
- [Probabilistic Machine Learning](https://probml.github.io/pml-book/) (Murphy, quyển 1): chương về logistic regression (trường hợp nhị phân, MLE, chính quy hóa).
- [CS229 supervised learning cheatsheet](https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-supervised-learning): sigmoid và logistic regression gói gọn trong vài dòng.

<div class="nb-fignote" id="figure-3-numbers" markdown="1">

**Hình 3: toàn bộ số đo.** Logistic regression trên 333 con chim cánh cụt Palmer, khớp bằng gradient descent trên log-loss trung bình với các đặc trưng đã chuẩn hóa.

(a) Dự đoán giới tính (đực = 1) từ khối lượng cơ thể và độ dày mỏ trên cả ba loài: biên p = 0.5 là một đường thẳng, và dải nằm giữa p = 0.1 và p = 0.9 là vùng mô hình không chắc chắn; 89% số chim nằm đúng phía.

(b) Độ hiệu chuẩn (calibration) của các xác suất trên dữ liệu giữ lại, lấy từ 10-fold cross-validation (thanh sai số: ±1 sai số chuẩn): trong số những con được gán p ≈ 0.75, khoảng 76% là con đực; các khoảng chia bám theo đường chéo, các khoảng nhỏ ở giữa (7 đến 23 con) dao động trong phạm vi bình thường với số mẫu ít như vậy, và độ lệch trung bình là 0.03; có thể đọc các xác suất của mô hình như tần suất, và đó đúng là điều log-loss khuyến khích.

(c) Adelie với Gentoo theo chiều dài và độ dày mỏ, một cặp tách được hoàn toàn (n = 274). Không có phạt, gradient descent không bao giờ dừng: sau 100,000 bước, chuẩn của trọng số là 23.5 và vẫn đang tăng, trong khi loss đã xuống 0.0004. Phạt L2 với λ = 0.01 cho một nghiệm tối ưu hữu hạn với chuẩn 3.2.

</div>
