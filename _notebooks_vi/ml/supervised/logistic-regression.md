---
title: Logistic Regression
subtitle: "Hồi quy logistic"
updated: 2027-01-02
order: 2
tags: [supervised, classification]
aliases: [Sigmoid]
---

> **Vì sao quan trọng?** Phần lớn các câu hỏi có/không trong học máy (thư rác hay không, người dùng có nhấp hay không, token tiếp theo có phải là "the" hay không) cần một *xác suất*, chứ không chỉ một nhãn. Logistic regression (hồi quy logistic) là mô hình thông dụng đơn giản nhất cho ra một xác suất. Nó tính một tổng có trọng số của các đầu vào, như [[Linear Regression]], rồi biến tổng đó thành một số nằm giữa 0 và 1 bằng một hàm hình chữ S, gọi là sigmoid. Nó được huấn luyện bằng loss cross-entropy, loại loss phạt khi câu trả lời đúng nhận xác suất thấp. Một nơ-ron đơn lẻ trong mạng nơ-ron có thể làm đúng phép tính này.

**Cần biết trước:** [[Dot Product and Norms]] · [[Maximum Likelihood Estimation]] · [[Cross-Entropy and KL Divergence]] · [[Loss Functions]] · [[Linear Regression]]<br>**Đọc tiếp:** [[Softmax]] · [[Neural Networks]] · [[Support Vector Machines]] · [[Gradient Descent]]
{: .nb-path}

## Từ điểm số đến xác suất {#from-a-score-to-a-probability}

Gọi hai câu trả lời có thể có là lớp 1 (chẳng hạn spam) và lớp 0 (không phải spam). Tính một điểm số cho đầu vào như trong [[Linear Regression|linear regression]]: nhân mỗi đặc trưng với một trọng số rồi cộng lại. Ta muốn điểm số lớn hơn 0 nhiều nghĩa là "gần như chắc chắn thuộc lớp 1", và điểm số nhỏ hơn 0 nhiều nghĩa là "gần như chắc chắn thuộc lớp 0". Điểm số có thể là bất kỳ số thực nào, còn xác suất thì phải nằm giữa 0 và 1. Vì vậy ta cho điểm số đi qua một hàm hình chữ S, gọi là **sigmoid**, viết là $$\sigma$$ (sigma). Nó biến điểm số 2 thành 0.88, điểm số 0 thành 0.5 và điểm số −2 thành 0.12.

**Mô hình.** Gọi $$x$$ là đầu vào, vẫn có hằng số $$x_0 = 1$$ ở đầu như trước, $$\theta$$ là các trọng số, và $$y$$ là nhãn thật, bằng 0 hoặc 1. Điểm số là $$z$$, còn $$p$$ là xác suất dự đoán rằng $$y = 1$$ với đầu vào này, viết là $$P(y = 1 \mid x)$$:

$$
z = \theta^\top x, \qquad p = P(y = 1 \mid x) = \sigma(z) = \frac{1}{1 + e^{-z}}.
$$

Ở đây $$e \approx 2.718$$ là cơ số của logarit tự nhiên, và trong bài này $$\log$$ luôn là logarit đó. Khi $$z$$ rất âm, $$e^{-z}$$ rất lớn và $$p$$ gần 0. Khi $$z$$ rất dương, $$e^{-z}$$ gần 0 và $$p$$ gần 1. Ba tính chất sẽ cần đến về sau:

- $$\sigma(0) = 0.5$$: điểm số 0 nghĩa là mô hình không nghiêng về bên nào.
- $$\sigma(-z) = 1 - \sigma(z)$$: điểm số 2 và −2 cho 0.88 và $$1 - 0.88 = 0.12$$.
- Độ dốc của sigmoid là $$\sigma'(z) = \sigma(z)(1 - \sigma(z))$$, được chứng minh ở phần dưới.

**Ý nghĩa của điểm số.** **Odds** (tỉ lệ cược) so sánh một xác suất với xác suất ngược lại: $$p = 0.8$$ cho odds $$0.8 / 0.2 = 4$$, tức "4 chọi 1". Giải $$p = \sigma(z)$$ theo $$z$$, ta được $$z = \log\frac{p}{1 - p}$$, logarit của odds, gọi là **log-odds**. Vậy điểm số chính là log-odds của lớp 1, và mô hình giả định rằng đại lượng này là một tổng có trọng số của các đặc trưng.

**Quy tắc quyết định.** Dự đoán 1 khi $$p \ge 0.5$$, điều này tương đương với $$z = \theta^\top x \ge 0$$. Các đầu vào có điểm số đúng bằng 0 tạo thành **biên quyết định** (decision boundary) giữa hai lớp. Với hai đặc trưng, phương trình $$\theta_0 + \theta_1 x_1 + \theta_2 x_2 = 0$$ mô tả một đường thẳng. Với ba đặc trưng nó là một mặt phẳng, và với nhiều hơn nữa thì gọi là siêu phẳng.

Ngưỡng 0.5 chỉ là một lựa chọn. Nếu một lớp hiếm gặp, hoặc một loại lỗi gây tốn kém hơn loại kia, một ngưỡng khác có thể phù hợp hơn. Hãy so sánh vài ngưỡng trên dữ liệu validation, tức những mẫu không dùng để huấn luyện.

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
<figcaption>Hình 1. Bên trái: sigmoid nén điểm số z = θᵀx thành một xác suất; dự đoán 1 khi σ(z) ≥ 0.5 cũng chính là khi z ≥ 0 (vùng tô bóng). Bên phải: một ví dụ với hai đặc trưng và trọng số θ = (−3, 1, 1). Điểm số là z = −3 + x₁ + x₂, nên biên z = 0 là đường thẳng x₁ + x₂ = 3 (màu cam). Các đường nét đứt là nơi p = 0.1 và p = 0.9. Điểm được khoanh tròn (1, 1.5) là một mẫu lớp 1 nằm sai phía của đường thẳng; nó sẽ được tính tay ở phần dưới.</figcaption>
</figure>

## Sigmoid từ đâu mà ra {#where-the-sigmoid-comes-from}

Có nhiều hàm hình chữ S. Vì sao lại là hàm này? Nó tự xuất hiện khi bạn tính xác suất của một lớp bằng [[Bayes' Theorem|định lý Bayes]], định lý biến câu hỏi "từ này hay gặp trong spam đến đâu?" thành "một tin chứa từ này có khả năng là spam đến đâu?".

Lấy 1,000 tin nhắn, trong đó 400 tin là spam và 600 tin thường. Một từ nào đó xuất hiện trong 20% số tin spam và trong 2% số tin thường. Vậy có $$0.20 \cdot 400 = 80$$ tin spam và $$0.02 \cdot 600 = 12$$ tin thường chứa từ này, và một tin chứa từ này là spam với xác suất $$80 / (80 + 12) = 0.87$$. Odds là 80 trên 12, và log của nó là $$\log(80/12) = 1.90$$. Đưa số này vào sigmoid: $$\sigma(1.90) = 0.87$$, đúng bằng xác suất ở trên.

Điều này đúng với mọi bài toán hai lớp. Số đếm 80 có được từ "lớp đó phổ biến đến đâu" nhân với "đầu vào này dễ xuất hiện đến đâu trong lớp đó". Tổng quát, gọi $$\pi_1$$ và $$\pi_0$$ là mức phổ biến của hai lớp (ở đây là 0.4 và 0.6; chúng được gọi là các xác suất **tiên nghiệm**, prior, và $$\pi$$ chỉ là một cái tên, không phải 3.14). Gọi $$p(x \mid 1)$$ và $$p(x \mid 0)$$ là khả năng xuất hiện của đầu vào $$x$$ trong lớp 1 và lớp 0 (ở đây là 0.20 và 0.02). Khi đó

$$
P(y = 1 \mid x) = \frac{p(x \mid 1)\,\pi_1}{p(x \mid 1)\,\pi_1 + p(x \mid 0)\,\pi_0} = \frac{1}{1 + e^{-a(x)}}, \qquad a(x) = \log\frac{p(x \mid 1)\,\pi_1}{p(x \mid 0)\,\pi_0}.
$$

Để có dạng thứ hai, hãy chia cả tử và mẫu của phân số cho tử số. Mẫu số trở thành 1 cộng với tích của lớp 0 chia cho tích của lớp 1, và tỉ số đó là $$e^{-a(x)}$$. Như vậy xác suất thật của lớp 1 khi đã biết đầu vào *luôn luôn* là sigmoid của log-odds $$a(x)$$.

Logistic regression chỉ đặt thêm một giả định: $$a(x)$$ là một tổng có trọng số của các đặc trưng cộng với một hằng số. Đây là một trường hợp mà giả định này đúng hoàn toàn. Cho $$x$$ là một con số tuân theo [[Gaussian Distribution|phân phối Gauss]] có phương sai 1 ở cả hai lớp, với trung bình 2 ở lớp 1 và trung bình 0 ở lớp 0. Cho hai lớp phổ biến như nhau, nên $$\pi_1$$ và $$\pi_0$$ triệt tiêu. Mật độ với trung bình $$\mu$$ bằng một hằng số nhân với $$e^{-(x - \mu)^2/2}$$. Hằng số này giống nhau ở cả hai lớp nên cũng triệt tiêu, và log của tỉ số hai hàm mũ là hiệu của hai số mũ:

$$
a(x) = -\tfrac12 (x - 2)^2 + \tfrac12 x^2 = 2x - 2 .
$$

Các số hạng $$x^2$$ triệt tiêu nhau, và phần còn lại, $$2x - 2$$, là trọng số 2 nhân với đặc trưng cộng hằng số −2. Tại $$x = 1$$, ngay giữa hai trung bình, nó bằng 0 và xác suất là 0.5. Sự triệt tiêu này cũng xảy ra khi có nhiều đặc trưng, nếu cả hai lớp đều có phân phối Gauss với cùng một ma trận hiệp phương sai, tức là hai đám điểm có cùng hình dạng và chỉ khác nhau về vị trí.

## Cross-entropy từ hàm hợp lý Bernoulli {#cross-entropy-from-the-bernoulli-likelihood}

Để huấn luyện mô hình, ta cần một loss. Coi nhãn $$y$$ là kết quả của một lần tung đồng xu cho ra 1 với xác suất $$p$$ (một biến Bernoulli). Xác suất của nhãn mà ta thực sự quan sát được là $$p$$ nếu $$y = 1$$ và $$1 - p$$ nếu $$y = 0$$. Cả hai trường hợp gộp được vào một công thức, $$P(y \mid x) = p^{y}(1 - p)^{1 - y}$$, vì lũy thừa bậc 0 bằng 1. [[Maximum Likelihood Estimation|Ước lượng hợp lý cực đại]] chọn các trọng số làm xác suất này lớn nhất có thể. Lấy log rồi thêm dấu trừ biến nó thành một loss $$\ell$$ cần làm nhỏ, gọi là [[Cross-Entropy and KL Divergence|cross-entropy]] nhị phân, hay log-loss:

$$
\ell(\theta) = -\big[y \log p + (1 - y)\log(1 - p)\big].
$$

Một trong hai số hạng luôn bằng 0, và loss bằng âm log của xác suất mà mô hình gán cho nhãn đúng. Nếu xác suất đó là 0.99, loss bằng $$-\log 0.99 = 0.01$$. Nếu nó là 0.01, loss bằng $$-\log 0.01 = 4.61$$, và loss tăng lên vô hạn khi xác suất tiến về 0. Bài [[Loss Functions]] so sánh loss này với sai số bình phương.

## Gradient, từng bước một {#the-gradient-step-by-step}

Để giảm loss bằng [[Gradient Descent]] (những bước nhỏ xuống dốc), ta cần gradient của nó theo các trọng số $$\theta$$. Với một mẫu, trọng số làm thay đổi điểm số, điểm số làm thay đổi xác suất, và xác suất làm thay đổi loss: $$\theta \to z \to p \to \ell$$. [[Chain Rule|Quy tắc chuỗi]] nhân ba tốc độ thay đổi này với nhau:

$$
\frac{\partial \ell}{\partial \theta} = \frac{\partial \ell}{\partial p} \cdot \frac{dp}{dz} \cdot \frac{\partial z}{\partial \theta}.
$$

**Đạo hàm của loss theo xác suất.** Đạo hàm của $$\log p$$ là $$1/p$$, và của $$\log(1 - p)$$ là $$-1/(1 - p)$$. Quy đồng mẫu số hai số hạng:

$$
\frac{\partial \ell}{\partial p} = -\frac{y}{p} + \frac{1 - y}{1 - p} = \frac{-y(1 - p) + (1 - y)p}{p(1 - p)} = \frac{p - y}{p(1 - p)}.
$$

**Đạo hàm của xác suất theo điểm số.** Viết $$\sigma(z) = (1 + e^{-z})^{-1}$$ rồi lấy đạo hàm:

$$
\sigma'(z) = \frac{e^{-z}}{(1 + e^{-z})^2} = \frac{1}{1 + e^{-z}} \cdot \frac{e^{-z}}{1 + e^{-z}} = \sigma(z)\,\big(1 - \sigma(z)\big) = p(1 - p).
$$

Thừa số thứ hai là $$1 - \sigma(z)$$ vì hai phân số $$\frac{1}{1 + e^{-z}}$$ và $$\frac{e^{-z}}{1 + e^{-z}}$$ có tổng bằng 1.

**Đạo hàm của điểm số theo trọng số.** $$z = \theta^\top x$$, nên $$\partial z / \partial \theta = x$$.

Nhân ba thừa số lại. Thừa số $$p(1 - p)$$ triệt tiêu:

$$
\nabla_\theta \ell = \frac{p - y}{p(1 - p)} \cdot p(1 - p) \cdot x = (p - y)\, x.
$$

Đây là "sai số nhân đầu vào", cùng dạng với linear regression, nơi mỗi mẫu đóng góp (dự đoán − mục tiêu) nhân với $$x$$. Với $$n$$ mẫu, viết các đầu vào thành các hàng của một ma trận $$X$$, rồi gom $$n$$ xác suất dự đoán và $$n$$ nhãn vào hai vector, cũng gọi là $$p$$ và $$y$$. Khi đó gradient của loss trung bình là $$\frac{1}{n} X^\top (p - y)$$.

**Một cách kiểm tra nhanh hơn.** Thay $$p = \sigma(z)$$ vào loss. Nó rút gọn thành $$\ell = \log(1 + e^{z}) - yz$$, và đạo hàm theo $$z$$ ra ngay $$\sigma(z) - y$$.

Dạng này, vốn xuất phát từ điểm số $$z$$, cũng là dạng nên dùng khi viết code. Máy tính chỉ lưu một số lượng chữ số có hạn, nên với một điểm số quá lớn hoặc quá nhỏ, $$p$$ hay $$1 - p$$ có thể bị làm tròn về đúng 0, và log của 0 là âm vô cùng. Vì vậy các thư viện cung cấp một hàm nhận thẳng điểm số. Nó thường được gọi là "BCE with logits": BCE là viết tắt của binary cross-entropy (cross-entropy nhị phân), còn **logit** là tên khác của điểm số $$z$$. Với $$z$$ lớn, chẳng hạn 1000, $$e^{z}$$ cũng quá lớn để lưu được. Vì thế hàm này tính cùng giá trị đó theo công thức $$\max(z, 0) - yz + \log(1 + e^{-\lvert z \rvert})$$, trong đó số mũ không bao giờ dương; xem [[Numerical Stability]].

**Vì sao sự triệt tiêu này quan trọng.** Sigmoid phẳng ở hai đầu: độ dốc $$p(1 - p)$$ của nó rất nhỏ khi $$p$$ gần 0 hoặc gần 1. Giả sử thay vào đó ta dùng sai số bình phương $$(p - y)^2$$ trên xác suất. Gradient của nó theo $$z$$ là $$2(p - y)\,p(1 - p)$$, vẫn mang thừa số nhỏ đó. Xét một dự đoán sai nhưng rất tự tin: $$p = 0.01$$ trong khi sự thật là $$y = 1$$. Sai số bình phương cho $$2 \cdot (-0.99) \cdot 0.01 \cdot 0.99 = -0.0196$$, nên điểm số hầu như không nhúc nhích. Cross-entropy cho $$p - y = -0.99$$, lớn hơn năm mươi lần. Hàm log trong cross-entropy triệt tiêu đúng độ dốc phẳng của sigmoid, nhờ vậy mô hình sửa mạnh nhất ở chính những chỗ nó sai mà lại tự tin nhất ([[Loss Functions]]).

## Tính tay một bước gradient {#one-gradient-step-by-hand}

Dùng mô hình ở Hình 1 (bên phải), với trọng số $$\theta = (\theta_0, \theta_1, \theta_2) = (-3, 1, 1)$$ và biên $$x_1 + x_2 = 3$$. Lấy điểm được khoanh tròn, tức mẫu có đặc trưng $$x_1 = 1$$ và $$x_2 = 1.5$$ với nhãn thật $$y = 1$$.

1. Điểm số: $$z = -3 + 1 \cdot 1 + 1 \cdot 1.5 = -0.5$$.
2. Xác suất: $$p = \sigma(-0.5) = 1/(1 + e^{0.5}) = 1/2.6487 = 0.378$$. Số này nhỏ hơn 0.5 nên mô hình dự đoán lớp 0: một lỗi.
3. Loss: nhãn thật là 1, nên loss bằng $$-\log p = -\log 0.378 = 0.974$$.
4. Gradient: sai số là $$p - y = 0.378 - 1 = -0.622$$. Đầu vào với hằng số 1 ở đầu là $$(1, 1, 1.5)$$, nên gradient là $$-0.622 \times (1, 1, 1.5) = (-0.622, -0.622, -0.934)$$.
5. Một bước ngược chiều gradient. Độ dài bước $$\eta$$ (eta), gọi là learning rate, do ta chọn; lấy $$\eta = 0.5$$. Các trọng số mới là $$\theta - \eta \nabla_\theta \ell = (-3 + 0.311,\ 1 + 0.311,\ 1 + 0.467) = (-2.689, 1.311, 1.467)$$.

Giờ tính lại cho cùng điểm đó. Điểm số là $$z = -2.689 + 1.311 \times 1 + 1.467 \times 1.5 = 0.823$$ và $$p = \sigma(0.823) = 0.695$$. Số này lớn hơn 0.5 nên điểm đã được phân loại đúng, và loss của nó giảm từ 0.974 xuống $$-\log 0.695 = 0.364$$. Biên đã dịch qua điểm này, về phía các điểm lớp 0.

<figure class="nb-fig">
<div class="nb-widget" data-widget="logistic" data-config='{"dim":2,"w":[1,1],"b":-3}'></div>
<figcaption>Hình 2. Thử xem: các thanh trượt bắt đầu ở θ = (−3, 1, 1), đúng như bước tính tay ở trên; điểm (1, 1.5) là một trong các điểm bị phân loại sai được khoanh tròn (như ở Hình 1, lớp 1 là các hình tròn màu xanh dương). Thanh trượt b là θ₀, hai thanh còn lại là θ₁ và θ₂. Thay đổi b thì biên trượt đi; xoay các trọng số thì biên quay. Nhân cả ba với cùng một hệ số thì đường thẳng đứng yên, nhưng hai đường nét đứt p = 0.1 và p = 0.9 sát lại gần nhau: mô hình trở nên tự tin hơn, làm giảm loss trên các điểm đúng và tăng loss trên các điểm sai. Nhấn Khớp để chạy gradient descent trên cross-entropy trung bình của tất cả các điểm, 50 bước mỗi lần nhấn.</figcaption>
</figure>

## Hàm lồi, nên gradient descent tìm được nghiệm tối ưu {#convex-so-gradient-descent-finds-the-optimum}

Lặp lại bước này có dẫn đến các trọng số tốt nhất không, hay có thể bị kẹt ở một chỗ tồi hơn? Điều đó tùy vào cách loss uốn cong. Độ cong được cho bởi [[Hessian]] $$H$$, ma trận các đạo hàm bậc hai. Lấy đạo hàm của gradient $$(\sigma(\theta^\top x) - y)\,x$$ thêm một lần nữa. Chỉ có $$\sigma$$ phụ thuộc vào $$\theta$$, và đạo hàm của nó là $$p(1 - p)$$ nhân với $$x$$. Vậy mỗi mẫu đóng góp ma trận $$x x^\top$$ (tích của mọi cặp đặc trưng) nhân với $$p(1 - p)$$. Ở đây $$x_i$$ và $$p_i$$ thuộc về mẫu $$i$$, còn $$S$$ là ma trận đường chéo có các số $$p_i(1 - p_i)$$ trên đường chéo:

$$
H = \frac{1}{n} \sum_{i=1}^n p_i (1 - p_i)\, x_i x_i^\top = \frac{1}{n} X^\top S X, \qquad S = \operatorname{diag}\big(p_i(1 - p_i)\big).
$$

Độ cong theo một hướng $$v$$ là $$v^\top H v = \frac{1}{n}\sum_i p_i(1 - p_i)(x_i^\top v)^2 \ge 0$$, vì mọi thừa số trong tổng đều bằng 0 hoặc dương. Vậy loss không cong xuống theo bất kỳ hướng nào. Nó là hàm [[Convexity|lồi]] theo $$\theta$$, nghĩa là mọi điểm cực tiểu đều là điểm thấp nhất của cả hàm loss.

Khác với linear regression, ở đây không có công thức cho các trọng số tốt nhất. Cho gradient $$X^\top(p - y)$$ bằng 0, ta được các phương trình mà $$\theta$$ nằm bên trong sigmoid, và không giải được chúng bằng đại số ma trận. Nhưng [[Gradient Descent]], tức lặp lại bước nhỏ đã tính tay ở trên, sẽ tiến tới mức loss thấp nhất nếu độ dài bước đủ nhỏ.

Có một ngoại lệ: nếu một đường thẳng tách được hoàn toàn hai lớp của tập huấn luyện, không tồn tại $$\theta$$ tốt nhất. Hãy nhân một $$\theta$$ như vậy với 10. Biên $$\theta^\top x = 0$$ vẫn nằm yên, nhưng mọi điểm số lớn gấp 10 lần, nên mọi dự đoán, vốn đều đúng, trở nên tự tin hơn và loss giảm. Chuyện này không bao giờ dừng: loss cứ giảm dần về 0 trong khi độ dài $$\lVert \theta \rVert$$ của vector trọng số tăng không giới hạn. [[Regularization|Chính quy hóa]], tức cộng vào loss một khoản phạt cho các trọng số lớn, làm cho cực tiểu lại hữu hạn.

Có hai điểm thực hành về các bộ giải, được giải thích đầy đủ trong những bài sau:

- **Bước lớn đến đâu thì an toàn.** Một bước quá dài sẽ nhảy qua thung lũng và có thể làm loss tăng. Loss càng cong thì bước càng phải ngắn. Thừa số $$p(1 - p)$$ lớn nhất khi $$p = 0.5$$, lúc đó nó bằng $$\tfrac14$$, nên độ cong không bao giờ lớn hơn độ cong của ma trận $$\frac{1}{4n} X^\top X$$, vốn không phụ thuộc vào $$\theta$$. Trị riêng lớn nhất của ma trận này là độ cong của nó theo hướng dốc nhất. Mọi learning rate nhỏ hơn 2 chia cho trị riêng này đều an toàn; bài [[Gradient Descent]] cho thấy vì sao.
- **Phương pháp Newton.** Một số bộ giải cổ điển dùng chính độ cong để chọn bước đi: chúng thay learning rate bằng nghịch đảo của Hessian, $$\theta \leftarrow \theta - H^{-1}\nabla$$, trong đó $$\nabla$$ là gradient. Chúng đi bước dài ở chỗ loss phẳng và bước ngắn ở chỗ loss cong mạnh. Mỗi bước như vậy tương đương với một bài toán bình phương tối thiểu trong đó mẫu $$i$$ có trọng số $$p_i(1 - p_i)$$. Các trọng số này thay đổi sau mỗi bước, nên phương pháp còn có tên là iteratively reweighted least squares (bình phương tối thiểu có trọng số lặp lại).

Hình 3 cho thấy ba điều trên dữ liệu thật: các xác suất mà mô hình đưa ra, chúng có khớp với những gì thực sự xảy ra không, và các trọng số tăng thế nào khi hai lớp tách được hoàn toàn.

<figure class="nb-fig">
<img src="/assets/img/notebook/logistic-regression-penguins.png" alt="Ba ô hình. a: 333 con chim cánh cụt vẽ theo khối lượng cơ thể (trục x, kg) và độ dày mỏ (trục y, mm), con cái màu cam và con đực màu xanh dương, chia thành hai cụm (Adelie và Chinstrap ở góc trên bên trái, Gentoo ở góc dưới bên phải); một đường chéo liền có hệ số góc âm đánh dấu p = 0.5 và hai đường nét đứt song song đánh dấu p = 0.1 và p = 0.9, tách hai giới tính trong cả hai cụm. b: biểu đồ độ tin cậy; trục x là xác suất dự đoán trên dữ liệu giữ lại, trục y là tỉ lệ chim cánh cụt thực sự là con đực, mười khoảng chia có thanh sai số nằm sát đường chéo, với 110 và 112 con ở hai khoảng ngoài cùng và 7 đến 23 con ở các khoảng giữa. c: chuẩn L2 của trọng số theo số bước gradient descent trên trục log từ 1 đến 100000, cho một bài toán tách được; không có phạt (màu đỏ) thì chuẩn cứ tăng lên đến khoảng 23, có phạt L2 (màu xanh dương) thì nó chững lại gần 3.2 sau khoảng 100 bước." loading="lazy">
<figcaption>Hình 3. Logistic regression trên dữ liệu chim cánh cụt thật. (a) Đực (lớp 1) hay cái, dựa vào khối lượng cơ thể và độ dày mỏ: biên là một đường thẳng, và giữa hai đường nét đứt p nằm từ 0.1 đến 0.9 nên mô hình không chắc chắn. (b) Có tin được các xác suất không? Mỗi điểm gom những con chim có p dự đoán gần nhau và không được dùng để huấn luyện, rồi cho biết bao nhiêu con trong số đó là con đực. Trong số những con được gán p ≈ 0.75, khoảng 76% là con đực, nên các điểm bám theo đường chéo. (c) Hai loài mà một đường thẳng tách được hoàn toàn: không có phạt thì độ dài của vector trọng số (chuẩn) cứ tăng mãi. Với một mức phạt L2 nhỏ, tức cộng vào loss một bội số của bình phương độ dài đó, nó dừng lại ở một giá trị hữu hạn. <a href="#figure-3-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Gorman, Williams và Fraser (2014), chim cánh cụt quần đảo Palmer, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Một nơ-ron, nhiều hậu duệ {#one-neuron-many-descendants}

- [[Softmax]] mở rộng sigmoid từ 2 lớp sang $$K$$ lớp bất kỳ. Khi chỉ có hai lớp, nó cho ra sigmoid của hiệu hai điểm số.
- [[Neural Networks]]: một nơ-ron đơn với hàm sigmoid chính là logistic regression. Một mạng nơ-ron cho câu hỏi có/không kết thúc bằng một nơ-ron như vậy, nhưng đầu vào của nơ-ron này là các đặc trưng do các lớp trước tính ra và được học từ dữ liệu.
- [[Support Vector Machines]] dùng cùng loại biên thẳng nhưng với một loss khác, gọi là hinge loss. Nó bằng đúng 0 với mọi mẫu nằm đúng phía và đủ xa biên.
- [[Language Models]] và [[Attention]] cũng tính điểm số trước, rồi biến chúng thành những số dương có tổng bằng 1.
- Dự đoán lượt nhấp và tính điểm rủi ro y khoa vẫn thường dùng logistic regression, vì có thể đọc trực tiếp các trọng số: tăng một đặc trưng thêm 1 sẽ cộng trọng số của nó vào log-odds.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình một đặc trưng có $$\theta = (\theta_0, \theta_1) = (-1, 2)$$. Với mẫu $$x = 1$$ có nhãn $$y = 0$$, hãy tính $$p$$, loss và gradient.</summary>

Điểm số là $$z = -1 + 2 \cdot 1 = 1$$, nên $$p = \sigma(1) = 0.731$$. Nhãn thật là 0, và mô hình gán cho nó xác suất $$1 - 0.731 = 0.269$$, nên loss bằng $$-\log 0.269 = 1.31$$. Đầu vào với hằng số 1 ở đầu là $$(1, 1)$$, và gradient là $$(p - y)\,x = 0.731 \times (1, 1) = (0.731, 0.731)$$. Bước gradient đi ngược chiều gradient, nên nó làm cả hai trọng số giảm, và $$p$$ dịch về phía 0 như ta muốn.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong một mô hình đã khớp, trọng số của một đặc trưng là $$0.7$$. Khi đặc trưng đó tăng thêm 1 còn các đặc trưng khác giữ nguyên, tỉ số odds dự đoán $$p/(1 - p)$$ thay đổi thế nào?</summary>

Điểm số $$z = \theta^\top x$$ là log của odds, và nó tăng 0.7. Cộng 0.7 vào log của một số nghĩa là nhân số đó với $$e^{0.7} \approx 2.0$$, nên odds tăng gấp đôi. Còn xác suất thay đổi bao nhiêu thì tùy vào điểm xuất phát, vì sigmoid phẳng ở cả hai đầu. Từ điểm số 0, nó tăng từ 0.50 lên $$\sigma(0.7) = 0.67$$; từ điểm số 4, nó chỉ tăng từ 0.98 lên 0.99.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trên một tập huấn luyện mà hai lớp tách được hoàn toàn, gradient descent thuần trên log-loss có vẻ không bao giờ hội tụ. Vì sao?</summary>

Không tồn tại $$\theta$$ tốt nhất. Khi một đường thẳng đã tách được hai lớp, nhân $$\theta$$ với một số lớn hơn 1 giữ nguyên vị trí đường biên nhưng đẩy mọi điểm số ra xa 0 hơn. Mọi dự đoán đều đúng và càng tự tin hơn, nên loss cứ giảm dần về 0 trong khi độ dài của $$\theta$$ tăng mãi. Một khoản phạt L2, tức bắt trả giá cho các trọng số lớn, chặn việc này lại ở một $$\theta$$ hữu hạn (Hình 3c).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Gradient descent trên loss logistic có thể bị kẹt ở một cực tiểu cục bộ tồi không?</summary>

Không. Độ cong theo một hướng $$v$$ bất kỳ là $$\frac{1}{n}\sum_i p_i(1 - p_i)(x_i^\top v)^2$$, một tổng gồm những số hạng bằng 0 hoặc dương. Một loss không bao giờ cong xuống là hàm lồi, và mọi cực tiểu của một hàm lồi đều là điểm thấp nhất của cả hàm (xem [Hàm lồi, nên gradient descent tìm được nghiệm tối ưu](#convex-so-gradient-descent-finds-the-optimum)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình logistic đánh dấu các giao dịch gian lận; bỏ sót một vụ gian lận tốn kém hơn nhiều so với kiểm tra một giao dịch trung thực. Có nên đánh dấu khi $$p \ge 0.5$$ không?</summary>

Chưa chắc. Ngưỡng 0.5 cực tiểu hóa số lỗi, và đó chỉ là mục tiêu đúng khi hai loại sai lầm có chi phí như nhau. Gọi $$c_{\text{FN}}$$ là chi phí khi bỏ sót một vụ gian lận và $$c_{\text{FP}}$$ là chi phí khi kiểm tra một giao dịch trung thực. Ở đây $$p$$ là xác suất gian lận mà mô hình dự đoán, còn FN và FP là viết tắt của false negative (âm tính giả, một vụ gian lận bị coi là trung thực) và false positive (dương tính giả, một giao dịch trung thực bị coi là gian lận). Cho giao dịch đi qua tốn trung bình $$p\, c_{\text{FN}}$$, còn đánh dấu nó tốn trung bình $$(1 - p)\, c_{\text{FP}}$$. Đánh dấu rẻ hơn khi $$(1 - p)\, c_{\text{FP}} < p\, c_{\text{FN}}$$, từ đó $$p > c_{\text{FP}}/(c_{\text{FP}} + c_{\text{FN}})$$. Nếu bỏ sót một vụ gian lận tốn gấp 19 lần một lần kiểm tra thừa, ngưỡng là $$1/(1 + 19) = 1/20 = 0.05$$ (xem phần [[Data Quality#Threshold moving|dời ngưỡng]]). Cách này cần các xác suất đã được hiệu chuẩn: trong số các giao dịch được gán $$p = 0.05$$, khoảng 5% phải thực sự là gian lận. Nếu không có, hãy thử vài ngưỡng trên dữ liệu validation và giữ ngưỡng có tổng chi phí thấp nhất.

</details>

## Tìm hiểu thêm {#learn-more}

- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): phần "Classification and logistic regression" (sigmoid, hàm hợp lý, gradient ascent, phương pháp Newton).
- [An Introduction to Statistical Learning](https://www.statlearning.com/), chương 4 "Classification", mục 4.3 "Logistic Regression".
- [Probabilistic Machine Learning](https://probml.github.io/pml-book/) (Murphy, quyển 1): chương về logistic regression (trường hợp nhị phân, MLE, chính quy hóa).
- [CS229 supervised learning cheatsheet](https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-supervised-learning): sigmoid và logistic regression gói gọn trong vài dòng.

<div class="nb-fignote" id="figure-3-numbers" markdown="1">

**Hình 3: toàn bộ số đo.** Logistic regression trên 333 con chim cánh cụt Palmer, khớp bằng gradient descent trên log-loss trung bình. Các đặc trưng đã được chuẩn hóa: trừ đi trung bình rồi chia cho độ lệch chuẩn.

(a) Dự đoán giới tính (đực = 1) từ khối lượng cơ thể và độ dày mỏ trên cả ba loài: biên p = 0.5 là một đường thẳng, và dải nằm giữa p = 0.1 và p = 0.9 là vùng mô hình không chắc chắn; 89% số chim nằm đúng phía.

(b) Độ hiệu chuẩn (calibration), tức là những sự kiện được gán xác suất p có thực sự xảy ra với tần suất p hay không. Các xác suất lấy từ 10-fold cross-validation: dữ liệu được chia thành 10 phần, và mỗi phần được dự đoán bởi một mô hình huấn luyện trên chín phần còn lại. Thanh sai số là ±1 sai số chuẩn, mức sai ngẫu nhiên điển hình của một tỉ lệ phần trăm tính từ chừng ấy con chim. Kết quả: trong số những con được gán p ≈ 0.75, khoảng 76% là con đực; các khoảng chia bám theo đường chéo, các khoảng nhỏ ở giữa (7 đến 23 con) dao động trong phạm vi bình thường với số mẫu ít như vậy, và độ lệch trung bình là 0.03; có thể đọc các xác suất của mô hình như tần suất, và đó đúng là điều log-loss khuyến khích.

(c) Adelie với Gentoo theo chiều dài và độ dày mỏ, một cặp tách được hoàn toàn (n = 274). Không có phạt, gradient descent không bao giờ dừng: sau 100,000 bước, chuẩn của trọng số là 23.5 và vẫn đang tăng, trong khi loss đã xuống 0.0004. Phạt L2 với λ = 0.01 cho một nghiệm tối ưu hữu hạn với chuẩn 3.2.

</div>
