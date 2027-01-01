---
title: Support Vector Machines
subtitle: "Máy vector hỗ trợ"
updated: 2027-01-01
order: 5
tags: [supervised, classification]
aliases: [SVM]
---

> **Vì sao quan trọng?** Trong tất cả các đường thẳng tách được hai lớp, Support Vector Machine (SVM) chọn đường có lề rộng nhất, và đường này thường tổng quát hóa tốt; nhờ kernel trick, nó vẽ được các biên phi tuyến mà vẫn chỉ phải giải một bài toán lồi. SVM từng là phương pháp tốt nhất trước thời deep learning, và đến nay vẫn là ví dụ gọn gàng nhất để hiểu về lề, đối ngẫu và kernel.

**Cần biết trước:** [[Logistic Regression]] · [[Dot Product and Norms]] · [[Loss Functions]] · [[Euclidean Distance]] · [[Lagrange Multipliers]]<br>**Đọc tiếp:** [[Convexity]] · [[Neural Networks]] · [[Gaussian Processes]]
{: .nb-path}

## Chọn đường tách nào? {#which-separating-line}

Khi hai lớp có thể tách được bằng một đường thẳng, sẽ có vô số đường thẳng làm được việc đó. [[Logistic Regression|Logistic regression]] chọn một đường theo ước lượng hợp lý cực đại; thuật toán perceptron dừng lại ở đường nào nó tìm thấy đầu tiên. **Support Vector Machine** (SVM, máy vector hỗ trợ) thì đặt ra một câu hỏi hình học: đường nào nằm xa nhất có thể so với các điểm huấn luyện gần nhất ở cả hai phía? Một đường thẳng chỉ vừa sượt qua một điểm huấn luyện sẽ phân loại sai một điểm test chỉ lệch sang bên kia một chút; còn một đường thẳng có một hành lang trống rộng bao quanh thì chịu được nhiều nhiễu hơn. Hành lang đó là **lề** (margin), và SVM làm cho nó rộng nhất có thể.

Các nhãn là $$y_i \in \{-1, +1\}$$, và bộ phân loại là $$\hat y = \operatorname{sign}(w^\top x + b)$$ với vector trọng số $$w$$ và hệ số chặn (bias) $$b$$.

## SVM lề cứng {#the-hard-margin-svm}

### Khoảng cách tới siêu phẳng {#distance-to-the-hyperplane}

Biên quyết định là siêu phẳng $$w^\top x + b = 0$$, và $$w$$ vuông góc với nó (với hai điểm $$x, x'$$ nằm trên siêu phẳng, $$w^\top (x - x') = 0$$). Để tìm khoảng cách từ một điểm $$x_i$$ tới biên, hãy đi từ $$x_i$$ theo vector pháp tuyến đơn vị $$w / \lVert w \rVert$$ cho đến khi chạm mặt phẳng: điểm $$x_i - \gamma\, w / \lVert w \rVert$$ phải thỏa mãn phương trình của mặt phẳng,

$$
w^\top \Big(x_i - \gamma \frac{w}{\lVert w \rVert}\Big) + b = 0 \quad\Rightarrow\quad w^\top x_i + b - \gamma \lVert w \rVert = 0 \quad\Rightarrow\quad \gamma = \frac{w^\top x_i + b}{\lVert w \rVert} .
$$

Nhân với nhãn, ta được một đại lượng dương khi và chỉ khi $$x_i$$ nằm đúng phía:

$$
\gamma_i = \frac{y_i\,(w^\top x_i + b)}{\lVert w \rVert} ,
$$

đó là **lề hình học** (geometric margin) của điểm $$i$$. Lề của bộ phân loại là giá trị nhỏ nhất trong số đó, $$\min_i \gamma_i$$.

### Cố định thang đo {#fixing-the-scale}

Công thức tính lề chia cho $$\lVert w \rVert$$, mà cùng một đường thẳng có thể viết bằng nhiều $$w$$ khác nhau. Ví dụ, $$w = (1, 1)$$, $$b = -5$$ và $$w = (2, 2)$$, $$b = -10$$ mô tả cùng một đường thẳng. Tại điểm $$(3, 3)$$, cách viết thứ nhất cho $$w^\top x + b = 1$$ còn cách viết thứ hai cho 2. Chỉ có khoảng cách là giống nhau: $$1/\sqrt2 = 2/\sqrt8 = 0.707$$.

Vì $$(w, b)$$ và $$(c\,w, c\,b)$$ mô tả cùng một siêu phẳng với mọi $$c > 0$$, ta được tự chọn thang đo sao cho các công thức đơn giản nhất:

1. Chọn sao cho các điểm gần nhất thỏa mãn $$y_i (w^\top x_i + b) = 1$$. Không điểm nào khác có giá trị nhỏ hơn, nên $$y_i (w^\top x_i + b) \ge 1$$ với tất cả các điểm.
2. Khoảng cách từ các điểm gần nhất tới biên, tức là lề, giờ bằng $$1 / \lVert w \rVert$$ ở mỗi phía. Hành lang giữa hai **siêu phẳng lề** $$w^\top x + b = \pm 1$$ rộng $$2 / \lVert w \rVert$$.
3. Hành lang rộng nhất ứng với $$\lVert w \rVert$$ nhỏ nhất. Cực tiểu hóa $$\lVert w \rVert^2$$ cho cùng đáp án và dễ hơn, vì đây là một hàm trơn và lồi.

Như vậy câu hỏi hình học trở thành một bài toán tối ưu:

$$
\min_{w, b}\ \tfrac12 \lVert w \rVert^2 \quad \text{subject to} \quad y_i\,(w^\top x_i + b) \ge 1, \quad i = 1, \dots, n .
$$

Đây là một bài toán quy hoạch toàn phương (quadratic program): hàm mục tiêu bậc hai lồi với các ràng buộc tuyến tính, nên nó có đúng một nghiệm tối ưu toàn cục và có các bộ giải đáng tin cậy ([[Convexity]]). Các điểm huấn luyện mà tại đó ràng buộc xảy ra dấu bằng, $$y_i (w^\top x_i + b) = 1$$, nằm trên các siêu phẳng lề và được gọi là các **support vector** (vector hỗ trợ).

<figure class="nb-fig">
<svg viewBox="0 0 600 290" width="600" role="img" aria-label="Bên trái: một đường tách có lề cực đại cùng hai đường lề và ba support vector được khoanh tròn. Bên phải: loss 0–1, hinge loss và logistic loss theo lề">
<line class="ax" x1="40" y1="250" x2="268" y2="250"/><line class="ax" x1="40" y1="250" x2="40" y2="22"/>
<line class="c3 thick" x1="40.0" y1="60.0" x2="230.0" y2="250.0"/>
<line class="cm dash" x1="40.0" y1="98.0" x2="192.0" y2="250.0"/>
<line class="cm dash" x1="40.0" y1="22.0" x2="268.0" y2="250.0"/>
<circle class="f1" cx="78.0" cy="136.0" r="4.5"/>
<circle class="f1" cx="154.0" cy="212.0" r="4.5"/>
<circle class="f1" cx="40.0" cy="212.0" r="4.5"/>
<circle class="f1" cx="78.0" cy="212.0" r="4.5"/>
<circle class="f1" cx="40.0" cy="155.0" r="4.5"/>
<circle class="f1" cx="116.0" cy="231.0" r="4.5"/>
<rect class="f2" x="149.5" y="131.5" width="9" height="9"/>
<rect class="f2" x="187.5" y="131.5" width="9" height="9"/>
<rect class="f2" x="149.5" y="74.5" width="9" height="9"/>
<rect class="f2" x="225.5" y="169.5" width="9" height="9"/>
<rect class="f2" x="206.5" y="74.5" width="9" height="9"/>
<circle class="ax" cx="78.0" cy="136.0" r="10"/>
<circle class="ax" cx="154.0" cy="212.0" r="10"/>
<circle class="ax" cx="154.0" cy="136.0" r="10"/>
<line class="ax" x1="117.9" y1="172.1" x2="152.1" y2="137.9"/>
<text class="ts" x="114" y="188" text-anchor="end">2/‖w‖ = 1.41</text>
<text class="ts tc" x="198" y="213" transform="rotate(45 198 218)">wᵀx + b = 0</text>
<text class="ts" x="76" y="41">khoanh tròn: support vector</text>
<text class="ts" x="256" y="266">x₁</text><text class="ts" x="24" y="26">x₂</text>
<line class="ax" x1="340" y1="250" x2="580" y2="250"/><line class="ax" x1="412" y1="250" x2="412" y2="52"/>
<path class="c1 thick" d="M340.0,112.5 L460.0,250.0 L580.0,250.0"/>
<path class="c2 thick" d="M340.0,115.0 L344.8,121.4 L349.6,127.7 L354.4,133.9 L359.2,139.9 L364.0,145.8 L368.8,151.5 L373.6,157.1 L378.4,162.5 L383.2,167.7 L388.0,172.7 L392.8,177.6 L397.6,182.2 L402.4,186.7 L407.2,190.9 L412.0,195.0 L416.8,198.9 L421.6,202.5 L426.4,206.0 L431.2,209.3 L436.0,212.4 L440.8,215.3 L445.6,218.0 L450.4,220.6 L455.2,222.9 L460.0,225.1 L464.8,227.2 L469.6,229.1 L474.4,230.9 L479.2,232.5 L484.0,234.0 L488.8,235.4 L493.6,236.7 L498.4,237.9 L503.2,238.9 L508.0,239.9 L512.8,240.8 L517.6,241.7 L522.4,242.4 L527.2,243.1 L532.0,243.7 L536.8,244.3 L541.6,244.8 L546.4,245.3 L551.2,245.7 L556.0,246.1 L560.8,246.5 L565.6,246.8 L570.4,247.1 L575.2,247.4 L580.0,247.6"/>
<path class="cm thick dash" d="M340.0,195.0 L412.0,195.0 L412.0,250.0 L580.0,250.0"/>
<text class="ts tc" x="364" y="265">−1</text>
<text class="ts tc" x="412" y="265">0</text>
<text class="ts tc" x="460" y="265">1</text>
<text class="ts tc" x="508" y="265">2</text>
<text class="ts tc" x="556" y="265">3</text>
<text class="ts" x="334" y="199" text-anchor="end">1</text>
<text class="ts" x="334" y="144" text-anchor="end">2</text>
<text class="ts tc" x="460" y="282">lề m = y·f(x)</text>
<text class="ts" x="458" y="129">hinge max(0, 1 − m)</text>
<text class="ts" x="458" y="146">logistic log₂(1 + e⁻ᵐ)</text>
<text class="ts" x="458" y="162">loss 0–1 (nét đứt)</text>
<line class="c1 thick" x1="438" y1="126" x2="453" y2="126"/>
<line class="c2 thick" x1="438" y1="143" x2="453" y2="143"/>
</svg>
<figcaption>Hình 1. Bên trái: đường lề cực đại x₁ + x₂ = 5 (màu xanh lá) cho các điểm xanh dương (−1) và cam (+1), cùng hai đường lề x₁ + x₂ = 4 và 6 (nét đứt). Chỉ ba support vector được khoanh tròn là chạm vào lề; di chuyển bất kỳ điểm nào khác (miễn không vượt qua đường nét đứt) đều không làm thay đổi nghiệm. Bên phải: các hàm loss theo lề m = y·f(x). Hinge loss (màu xanh dương) bằng đúng 0 khi m ≥ 1; logistic loss (màu cam, tính theo bit để bằng 1 tại m = 0) thì không bao giờ bằng 0. Cả hai đều là cận trên lồi của loss 0–1 (nét đứt).</figcaption>
</figure>

### Tính tay lề và các support vector {#margin-and-support-vectors-by-hand}

Hình 1 dùng 11 điểm liệt kê dưới đây, với nghiệm $$w = (1, 1)$$, $$b = -5$$. Hãy kiểm tra lại. Lề hàm (functional margin) của một điểm là $$y_i (x_{i1} + x_{i2} - 5)$$:

- các điểm âm $$(1, 3)$$ và $$(3, 1)$$: $$-1 \times (4 - 5) = 1$$; điểm dương $$(3, 3)$$: $$+1 \times (6 - 5) = 1$$. Xảy ra dấu bằng: đây là các support vector.
- các điểm âm còn lại, $$(0, 1), (1, 1), (0, 2.5), (2, 0.5)$$: lề lần lượt là $$4, 3, 2.5, 2.5$$;
- các điểm dương còn lại, $$(4, 3), (3, 4.5), (5, 2), (4.5, 4.5)$$: lề lần lượt là $$2, 2.5, 2, 4$$.

Mọi ràng buộc đều thỏa mãn, ba ràng buộc xảy ra dấu bằng. $$\lVert w \rVert = \sqrt 2$$, nên hành lang rộng $$2/\sqrt 2 = 1.41$$: đó là khoảng cách giữa hai đường $$x_1 + x_2 = 4$$ và $$x_1 + x_2 = 6$$. Bài toán đối ngẫu ở phần dưới sẽ xác nhận rằng $$w$$ này đúng là nghiệm tối ưu, chứ không chỉ thỏa mãn ràng buộc.

## Lề mềm và hinge loss {#the-soft-margin-and-the-hinge-loss}

Dữ liệu thực tế hiếm khi tách được, và ngay cả khi tách được, chỉ một điểm ngoại lai cũng có thể ép lề hẹp đi rất nhiều. SVM **lề mềm** (soft margin) cho phép điểm $$i$$ vi phạm ràng buộc của nó một lượng **biến bù** (slack) $$\xi_i \ge 0$$, nhưng phải trả giá:

$$
\min_{w, b, \xi}\ \tfrac12 \lVert w \rVert^2 + C \sum_{i=1}^n \xi_i \quad \text{subject to} \quad y_i\,(w^\top x_i + b) \ge 1 - \xi_i, \quad \xi_i \ge 0 .
$$

$$0 < \xi_i \le 1$$ nghĩa là điểm nằm trong hành lang nhưng vẫn ở đúng phía; $$\xi_i > 1$$ nghĩa là điểm bị phân loại sai. $$C > 0$$ quy định cái giá của các vi phạm: $$C$$ lớn tiến gần đến lề cứng, $$C$$ nhỏ chấp nhận nhiều vi phạm để đổi lấy một lề rộng hơn.

Tại nghiệm tối ưu, mỗi biến bù nhận giá trị nhỏ nhất mà các ràng buộc cho phép, $$\xi_i = \max\big(0,\ 1 - y_i (w^\top x_i + b)\big)$$. Thay biểu thức này vào và chia cho $$Cn$$, ta được một bài toán không ràng buộc:

$$
\min_{w, b}\ \frac{1}{n} \sum_{i=1}^n \max\big(0,\ 1 - y_i\, f(x_i)\big) + \lambda \lVert w \rVert^2, \qquad f(x) = w^\top x + b, \quad \lambda = \frac{1}{2Cn} .
$$

Như vậy SVM là một mô hình tuyến tính được huấn luyện với **hinge loss** cộng một số hạng phạt L2 ([[Regularization]]). Nó có thể được huấn luyện bằng [[Stochastic Gradient Descent|SGD]] như mọi mô hình khác (dùng subgradient tại điểm gãy).

**So sánh với logistic regression.** Logistic regression cực tiểu hóa $$\log(1 + e^{-y f(x)})$$ cộng cùng số hạng phạt đó. Cả hai loss chỉ phụ thuộc vào lề $$m = y f(x)$$, có giá trị âm khi trả lời sai và lớn khi trả lời đúng một cách tự tin (Hình 1, bên phải, với logistic loss tính theo bit):

| Lề $$m$$ | Hinge loss | Logistic loss (bit) |
| --- | --- | --- |
| −2 (sai) | 3 | 3.07 |
| 0.5 (đúng, trong hành lang) | 0.5 | 0.68 |
| 1 (trên lề) | 0 | 0.45 |
| 3 (đúng, ở xa bên ngoài) | 0 | 0.07 |

Với các câu trả lời sai, hai loss giống nhau: cả hai tăng gần như tuyến tính, và cả hai đều là cận trên lồi của loss 0–1 (logistic loss thì phải tính theo bit).

Chúng khác nhau ở các câu trả lời đúng. Hinge loss bằng *đúng* 0 khi một điểm đã vượt ra ngoài lề, nên những điểm đó không đóng góp gì vào gradient hay vào nghiệm. Logistic loss không bao giờ bằng 0, nên nó vẫn kéo nhẹ mọi điểm. Đó là lý do SVM chỉ phụ thuộc vào một số điểm huấn luyện, và cũng là lý do SVM không cho ra xác suất, trong khi logistic regression thì có.

Hình 2 cho thấy $$C$$ tác động thế nào trên dữ liệu thật có các lớp chồng lấn nhau, và (xem trước phần [kernel trick](#the-kernel-trick)) cùng bộ máy đó làm được gì với kernel Gauss.

<figure class="nb-fig">
<img src="/assets/img/notebook/support-vector-machines-penguins.png" alt="Ba ô hình vẽ các con chim cánh cụt theo chiều dài mỏ (trục x, mm) và độ dày mỏ (trục y, mm), với biên quyết định f = 0 là đường liền, các đường lề f = ±1 là nét đứt, và các support vector được khoanh tròn màu đen. a: Adelie (màu cam) với Chinstrap (màu xanh dương), SVM tuyến tính với C = 0.03; một hành lang rộng chứa 84 support vector được khoanh tròn, nhiều điểm nằm bên trong lề. b: cùng dữ liệu với C = 100; hành lang hẹp và chỉ còn 12 support vector được khoanh tròn gần biên. c: Chinstrap (màu xanh dương) với Adelie và Gentoo gộp chung (màu cam), dùng kernel RBF; biên liền là một đường cong khép kín bao quanh cụm Chinstrap ở góc trên bên phải, và 53 support vector được khoanh tròn nằm trên các đường lề nét đứt hoặc giữa chúng, vài điểm ở rìa ngoài của các cụm khác, cách xa biên liền." loading="lazy">
<figcaption>Hình 2. SVM lề mềm trên dữ liệu chim cánh cụt thật; các support vector được khoanh tròn. (a) Vi phạm bị phạt nhẹ (C = 0.03): hành lang rộng với 84 support vector. (b) Vi phạm bị phạt nặng (C = 100): hành lang co lại và chỉ còn 12 support vector. Cả hai phân loại các con chim giữ lại tốt như nhau, nên C là nút vặn cần tinh chỉnh, chứ không phải cứ vặn lên là tốt hơn. (c) Một loài mà không đường thẳng nào tách được: kernel RBF tạo một biên khép kín bao quanh nó. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Gorman, Williams và Fraser (2014), chim cánh cụt quần đảo Palmer, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Bài toán đối ngẫu {#the-dual-problem}

### Dẫn ra bài toán đối ngẫu {#deriving-it}

Bài toán lề cứng có thể được viết lại dưới một dạng thứ hai, gọi là **bài toán đối ngẫu** (dual problem). Nó có cùng nghiệm, và cho thấy hai điều mà dạng thứ nhất che khuất: những điểm huấn luyện nào quyết định biên, và dữ liệu chỉ cần đến qua các tích vô hướng. Điều thứ hai làm cho kernel trick trở nên khả thi.

Việc viết lại dùng [[Lagrange Multipliers|nhân tử Lagrange]]. Gán cho mỗi điểm huấn luyện một nhân tử $$\alpha_i \ge 0$$, tức cái giá của việc vi phạm ràng buộc của điểm đó. Cực tiểu hóa theo $$w$$ và $$b$$ cho $$w = \sum_i \alpha_i y_i x_i$$: vector trọng số là một tổng có trọng số của các điểm huấn luyện. Vậy chỉ cần tìm các nhân tử, bằng cách giải

$$
\max_{\alpha}\ \sum_i \alpha_i - \tfrac12 \sum_{i,j} \alpha_i \alpha_j\, y_i y_j\, x_i^\top x_j \quad \text{subject to} \quad \alpha_i \ge 0, \quad \sum_i \alpha_i y_i = 0 .
$$

<details class="nb-more" markdown="1">
<summary markdown="span">Các bước dẫn ra</summary>

Đưa vào mỗi ràng buộc một nhân tử $$\alpha_i \ge 0$$, với ràng buộc được viết dưới dạng $$1 - y_i (w^\top x_i + b) \le 0$$:

$$
\mathcal{L}(w, b, \alpha) = \tfrac12 \lVert w \rVert^2 - \sum_i \alpha_i \big( y_i\,(w^\top x_i + b) - 1 \big) .
$$

Cực tiểu hóa theo $$w$$ và $$b$$ bằng cách cho các gradient bằng 0:

$$
\nabla_w \mathcal{L} = w - \sum_i \alpha_i y_i x_i = 0 \quad\Rightarrow\quad w = \sum_i \alpha_i y_i x_i ,
$$

$$
\frac{\partial \mathcal{L}}{\partial b} = -\sum_i \alpha_i y_i = 0 .
$$

Thay $$w$$ trở lại. Số hạng đầu trở thành $$\tfrac12 \sum_{i,j} \alpha_i \alpha_j y_i y_j x_i^\top x_j$$, số hạng chứa $$w$$ trong tổng trở thành $$-\sum_{i,j} \alpha_i \alpha_j y_i y_j x_i^\top x_j$$, số hạng chứa $$b$$ biến mất vì $$\sum_i \alpha_i y_i = 0$$, và còn lại $$\sum_i \alpha_i$$. Phần còn lại chính là bài toán đối ngẫu ở trên.

</details>

Với lề mềm, thay đổi duy nhất là ràng buộc hộp $$0 \le \alpha_i \le C$$. Bài toán là lồi và thỏa mãn các điều kiện chính quy thông thường, nên giá trị tối ưu của bài toán gốc (primal) và bài toán đối ngẫu bằng nhau (đối ngẫu mạnh, strong duality).

### Bài toán đối ngẫu cho ta biết gì {#what-the-dual-says}

**Các support vector.** Tại nghiệm tối ưu, mọi điểm huấn luyện đều thỏa mãn

$$
\alpha_i \big(y_i (w^\top x_i + b) - 1\big) = 0 .
$$

Đây là điều kiện bù (complementary slackness), một trong các điều kiện tối ưu (KKT) ở bài [[Lagrange Multipliers|nhân tử Lagrange]]. Một tích chỉ bằng 0 khi một thừa số của nó bằng 0, nên có hai trường hợp:

- Điểm nằm hẳn bên ngoài lề. Biểu thức trong ngoặc dương, nên $$\alpha_i = 0$$. Trong Hình 1, điểm $$(4, 3)$$ có lề bằng 2, nên biểu thức trong ngoặc là $$2 - 1 = 1$$ và nhân tử của nó phải bằng 0.
- Điểm nằm trên lề. Biểu thức trong ngoặc bằng 0, nên $$\alpha_i$$ có thể dương. Với lề mềm, các điểm nằm trong hành lang hoặc bị phân loại sai cũng có thể có $$\alpha_i > 0$$.

Vì $$w = \sum_i \alpha_i y_i x_i$$, các điểm có $$\alpha_i = 0$$ không đóng góp gì vào $$w$$. Nghiệm chỉ là tổ hợp của riêng các support vector; xóa hết mọi điểm huấn luyện khác rồi khớp lại, sẽ không có gì thay đổi.

**Kiểm tra Hình 1.** Các support vector là $$(3, 3)$$ với $$y = +1$$, và $$(1, 3)$$, $$(3, 1)$$ với $$y = -1$$. Thử $$\alpha = (1, 0.5, 0.5)$$ theo đúng thứ tự đó. Ràng buộc được thỏa mãn: $$1 - 0.5 - 0.5 = 0$$. Và

$$
w = 1 \cdot (3, 3) - 0.5 \cdot (1, 3) - 0.5 \cdot (3, 1) = (3 - 0.5 - 1.5,\ 3 - 1.5 - 0.5) = (1, 1) .
$$

Hàm mục tiêu đối ngẫu bằng $$\sum_i \alpha_i - \tfrac12 \lVert w \rVert^2 = 2 - 1 = 1$$, bằng đúng hàm mục tiêu gốc $$\tfrac12 \lVert w \rVert^2 = 1$$. Một nghiệm khả thi của bài toán gốc và một nghiệm khả thi của bài toán đối ngẫu có cùng giá trị thì cả hai đều tối ưu, nên $$w = (1, 1)$$, $$b = -5$$ là nghiệm lề cực đại.

**Chỉ cần tích vô hướng.** Dữ liệu chỉ đi vào bài toán đối ngẫu qua các tích vô hướng $$x_i^\top x_j$$, và dự đoán cho một điểm mới là

$$
f(x) = w^\top x + b = \sum_i \alpha_i y_i\, x_i^\top x + b ,
$$

lại chỉ là các tích vô hướng, giờ là giữa điểm cần dự đoán và các support vector. Nhận xét này chính là chìa khóa dẫn đến kernel trick.

## Kernel trick {#the-kernel-trick}

Một biên tuyến tính thường là chưa đủ. Cách sửa kinh điển là dùng một ánh xạ đặc trưng (feature map) $$\phi(x)$$ đưa dữ liệu vào một không gian phong phú hơn, rồi dùng một bộ phân loại tuyến tính ở đó. Với đầu vào 2 chiều, $$\phi(x) = (x_1^2, \sqrt 2\, x_1 x_2, x_2^2)$$ biến các đường tròn và elip có tâm ở gốc tọa độ thành các mặt phẳng. Nhưng bài toán đối ngẫu chỉ cần tích vô hướng, và với ánh xạ này

$$
\phi(x)^\top \phi(z) = x_1^2 z_1^2 + 2 x_1 x_2 z_1 z_2 + x_2^2 z_2^2 = (x_1 z_1 + x_2 z_2)^2 = (x^\top z)^2 .
$$

Kiểm tra với $$x = (1, 2)$$, $$z = (3, 1)$$: $$x^\top z = 5$$, nên $$(x^\top z)^2 = 25$$; còn $$\phi(x) = (1, 2\sqrt 2, 4)$$, $$\phi(z) = (9, 3\sqrt 2, 1)$$, có tích vô hướng là $$9 + 12 + 4 = 25$$.

Vậy ta không bao giờ cần đến chính $$\phi$$: chỉ việc thay mọi $$x_i^\top x_j$$ trong bài toán đối ngẫu và trong $$f(x)$$ bằng một **kernel** $$K(x_i, x_j) = \phi(x_i)^\top \phi(x_j)$$. Cách này tiết kiệm rất nhiều phép tính. Với 100 đặc trưng đầu vào, có 5,050 tích $$x_i x_j$$ khác nhau, nên $$\phi(x)$$ có 5,050 phần tử, nhưng $$(x^\top z)^2$$ chỉ cần một tích vô hướng độ dài 100 và một phép bình phương.

Có hai kernel được dùng nhiều nhất. Kernel đa thức $$(x^\top z + c)^p$$ ứng với tất cả các đơn thức có bậc tới $$p$$, một không gian đặc trưng có số chiều tăng theo kiểu tổ hợp, mà vẫn chỉ tốn một phép tích vô hướng. Kernel **RBF** (kernel Gauss)

$$
K(x, z) = \exp\big(-\gamma \lVert x - z \rVert^2\big)
$$

ứng với một không gian đặc trưng vô hạn chiều. Với kernel này, $$f(x) = \sum_i \alpha_i y_i K(x_i, x) + b$$ là một tổng có trọng số của các "ụ" Gauss đặt tại các support vector: một biên trơn và linh hoạt. $$\gamma$$ quy định độ rộng của các ụ ($$\gamma$$ lớn: ụ hẹp, biên ngoằn ngoèo, phương sai cao), và cùng với $$C$$, nó được tinh chỉnh bằng cross-validation ([[Train, Validation and Test Sets]]).

Hàm nào là kernel hợp lệ? Chính xác là những hàm mà mọi ma trận Gram $$[K(x_i, x_j)]_{ij}$$ của nó đều đối xứng và nửa xác định dương (điều kiện Mercer). Điều kiện này bảo đảm có tồn tại một không gian đặc trưng tương ứng, và bài toán đối ngẫu vẫn là bài toán lồi.

Mẹo này không chỉ dành riêng cho SVM. Bất kỳ thuật toán nào chỉ chạm vào dữ liệu qua tích vô hướng đều có thể "kernel hóa": ridge regression, PCA, k-means. Gaussian process cũng được xây dựng trên chính những đối tượng này.

## Điểm mạnh, chi phí và vị trí của SVM ngày nay {#strengths-costs-and-where-svms-stand}

Bài toán tối ưu của SVM là lồi, nên không có cực tiểu cục bộ và không phải lo về cách khởi tạo, và việc cực đại hóa lề hoạt động tốt khi có ít mẫu nhưng nhiều đặc trưng. Lề là một khoảng cách Euclid, nên đặc trưng có khoảng giá trị lớn sẽ lấn át các đặc trưng khác, giống như trong [[k-Nearest Neighbors]]: hãy chuẩn hóa các đặc trưng trước, như ở Hình 2. Phân loại văn bản với đặc trưng bag-of-words từng là thế mạnh lâu năm của SVM, và với một kernel tốt, SVM là phương pháp dẫn đầu trên nhiều benchmark trong những năm 2000.

Cái giá phải trả là ma trận kernel: $$n^2$$ phần tử cần lưu trữ và, với các bộ giải tiêu chuẩn, khoảng từ $$n^2$$ đến $$n^3$$ phép tính để huấn luyện. Với $$n = 100{,}000$$, riêng ma trận Gram đã có $$10^{10}$$ phần tử. Hơn nữa, kernel phải được chọn tay từ trước khi huấn luyện, trong khi [[Neural Networks]] tự học ánh xạ đặc trưng $$\phi$$ từ dữ liệu và huấn luyện bằng SGD với thời gian tuyến tính theo $$n$$. Trên các tập dữ liệu lớn về ảnh, âm thanh và văn bản, đặc trưng học được đã thắng. Lớp cuối của một mạng nơ-ron vẫn là một bộ phân loại tuyến tính trên các đặc trưng học được, và một số mạng thậm chí còn được huấn luyện với hinge loss; ý tưởng về lề vẫn sống tiếp trong metric learning và [[Contrastive Learning]], nơi các hàm loss đòi hỏi những cặp khớp nhau phải có điểm số cao hơn những cặp không khớp ít nhất một khoảng lề nào đó.

Khi có nhiều hơn hai lớp, cách thông thường là kết hợp các SVM nhị phân. **One-vs-rest** (một lớp với phần còn lại) huấn luyện mỗi lớp một bộ phân loại để tách lớp đó khỏi tất cả các lớp khác, rồi dự đoán lớp có $$f(x)$$ lớn nhất. **One-vs-one** (từng cặp lớp) huấn luyện một bộ phân loại cho mỗi cặp lớp (45 bộ khi có mười lớp), mỗi bộ trên một tập dữ liệu nhỏ hơn, rồi cho chúng bỏ phiếu; `SVC` của scikit-learn làm theo cách này.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một SVM tuyến tính có $$w = (2, 0)$$ và $$b = -4$$. Hành lang lề của nó rộng bao nhiêu, và các điểm $$(3, 1)$$ với $$y = +1$$, $$(2.25, 0)$$ với $$y = +1$$ và $$(2.2, 3)$$ với $$y = -1$$ chịu hinge loss bao nhiêu?</summary>

Hành lang rộng $$2/\lVert w \rVert = 1$$, nằm giữa $$x_1 = 1.5$$ và $$x_1 = 2.5$$. Các điểm số $$f = 2x_1 - 4$$ là $$2, 0.5, 0.4$$, nên các lề $$y f$$ là $$2, 0.5, -0.4$$ và hinge loss $$\max(0, 1 - yf)$$ lần lượt là $$0$$, $$0.5$$ (nằm trong hành lang) và $$1.4$$ (bị phân loại sai).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao xóa mọi điểm huấn luyện không phải support vector rồi khớp lại vẫn cho đúng SVM cũ?</summary>

Điều kiện bù (complementary slackness) cho $$\alpha_i = 0$$ với mọi điểm nằm hẳn ngoài lề, và $$w = \sum_i \alpha_i y_i x_i$$ chỉ gồm các điểm có $$\alpha_i > 0$$. Nói theo loss, hinge loss của những điểm đó bằng đúng 0, nên chúng không kéo nghiệm đi chút nào (xem [Bài toán đối ngẫu cho ta biết gì](#what-the-dual-says)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"$$C$$ càng lớn càng tốt, vì sẽ có ít điểm huấn luyện vi phạm lề hơn." Câu này có đúng không?</summary>

Không. $$C$$ đánh đổi độ rộng của lề với số vi phạm, tức là một nút vặn độ chệch – phương sai: $$C$$ lớn chạy theo từng điểm với hành lang hẹp, $$C$$ nhỏ chấp nhận vi phạm để có hành lang rộng hơn. Trong Hình 2, $$C = 0.03$$ và $$C = 100$$ cho cùng accuracy 96% trên dữ liệu giữ lại; hãy chọn $$C$$ bằng cross-validation.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Lớp $$+1$$ nằm trong đường tròn $$x_1^2 + x_2^2 = 1$$ và lớp $$-1$$ nằm ngoài. Một SVM tuyến tính thất bại. Vì sao kernel $$K(x, z) = (x^\top z)^2$$ lại làm được?</summary>

Nó bằng $$\phi(x)^\top \phi(z)$$ với $$\phi(x) = (x_1^2, \sqrt2\, x_1 x_2, x_2^2)$$. Trong không gian đặc trưng đó, đường tròn $$x_1^2 + x_2^2 = 1$$ là một mặt phẳng, tuyến tính theo các tọa độ mới, nên một mặt tách tuyến tính ở đó chính là một đường tròn trong không gian gốc, và bài toán đối ngẫu chỉ cần $$K$$, không bao giờ cần $$\phi$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Ma trận kernel đầy đủ cho $$n = 200{,}000$$ điểm huấn luyện ở dạng float64 chiếm bao nhiêu bộ nhớ?</summary>

$$n^2 = 4 \times 10^{10}$$ phần tử, mỗi phần tử 8 byte, khoảng 320 GB. Đó là lý do SVM dùng kernel gặp khó khi vượt quá khoảng $$10^5$$ ví dụ, trong khi mô hình tuyến tính và mạng nơ-ron huấn luyện bằng SGD có chi phí tăng tuyến tính theo $$n$$.

</details>

## Tìm hiểu thêm {#learn-more}

- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): các chương về kernel method và support vector machine.
- [Mathematics for Machine Learning](https://mml-book.github.io/), chương 12 "Classification with Support Vector Machines".
- [An Introduction to Statistical Learning](https://www.statlearning.com/), chương 9 "Support Vector Machines".

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** SVM lề mềm trên dữ liệu chim cánh cụt Palmer, các đặc trưng được chuẩn hóa trước khi khớp.

(a) Adelie (−1) với Chinstrap (+1), 219 con, kernel tuyến tính, vi phạm chỉ bị phạt nhẹ, C = 0.03: hành lang giữa f = −1 và f = +1 (nét đứt) rộng 1.68 độ lệch chuẩn và có 84 điểm chạm hoặc lọt vào trong; mỗi điểm như vậy đều là một support vector (khoanh tròn).

(b) Cùng dữ liệu với C = 100: vi phạm trở nên đắt đỏ, hành lang co lại còn 0.29 độ lệch chuẩn và chỉ còn 12 support vector. Biên bị nghiêng đi, nhưng cả hai thiết lập đều phân loại các con chim giữ lại để kiểm tra tốt như nhau (96% theo 10-fold cross-validation); C là nút vặn cân bằng độ chệch và phương sai, cần được tinh chỉnh, chứ không phải cứ vặn lên là mô hình tốt hơn.

(c) Chinstrap với hai loài còn lại (342 con), không có đường thẳng nào tách được: kernel RBF với γ = 1 tạo một biên khép kín bao quanh cụm Chinstrap, dùng 53 support vector, và đạt accuracy 95% trên dữ liệu giữ lại, so với 88% của SVM tuyến tính.

</div>
