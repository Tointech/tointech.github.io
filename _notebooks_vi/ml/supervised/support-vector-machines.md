---
title: Support Vector Machines
subtitle: "Máy vector hỗ trợ"
updated: 2027-01-02
order: 5
tags: [supervised, classification]
aliases: [SVM]
---

> **Vì sao quan trọng?** Có nhiều đường thẳng tách được hai nhóm điểm. Support vector machine (SVM) chọn đường giữ được dải trống rộng nhất, gọi là lề (margin), giữa hai nhóm, vì đường như vậy ít có khả năng sai trên những điểm mới nằm gần nó. Với một kỹ thuật gọi là kernel trick, nó còn vẽ được các biên cong. Việc huấn luyện không có cực tiểu giả nào để mắc kẹt, vì bài toán là lồi. Trước thời deep learning, SVM nằm trong số những bộ phân loại chính xác nhất trên nhiều bài toán, và các ý tưởng của nó vẫn được dùng ở những nơi khác.

**Cần biết trước:** [[Logistic Regression]] · [[Dot Product and Norms]] · [[Loss Functions]] · [[Euclidean Distance]] · [[Lagrange Multipliers]]<br>**Đọc tiếp:** [[Convexity]] · [[Neural Networks]] · [[Gaussian Processes]]
{: .nb-path}

## Chọn đường tách nào? {#which-separating-line}

Khi hai lớp có thể tách được bằng một đường thẳng, sẽ có vô số đường thẳng làm được việc đó, vì một đường không chạm điểm nào luôn có thể dịch hay xoay đi một chút. [[Logistic Regression|Logistic regression]] chọn theo xác suất: nó lấy đường làm cho các nhãn đã quan sát có xác suất cao nhất. Perceptron, một thuật toán đời đầu sửa đường thẳng của nó sau mỗi lần sai, dừng lại ở đường đầu tiên không còn lỗi. **Support vector machine** (SVM, máy vector hỗ trợ) thì đặt ra một câu hỏi hình học: đường nào nằm xa nhất có thể so với các điểm huấn luyện gần nhất ở cả hai phía?

Vì sao đó là một ý hay? Nếu đường thẳng đi rất sát một điểm huấn luyện, một điểm mới gần như giống hệt cũng đã có thể rơi sang phía sai. Nếu quanh đường thẳng có một hành lang trống rộng, một điểm mới có thể khác các điểm huấn luyện nhiều hơn mà vẫn được phân loại đúng. Khoảng cách từ đường thẳng tới điểm huấn luyện gần nhất là **lề** (margin), và SVM làm cho nó lớn nhất có thể.

Như trong logistic regression, mô hình tính một điểm số $$w^\top x + b$$, trong đó $$w$$ chứa một trọng số cho mỗi đặc trưng và số $$b$$ (bias) làm dịch đường thẳng. Hai nhãn giờ được viết là $$y_i = -1$$ và $$y_i = +1$$ thay vì 0 và 1, để các công thức ngắn hơn. Dự đoán $$\hat y$$ là dấu của điểm số: $$+1$$ nếu nó dương, $$-1$$ nếu nó âm.

## SVM lề cứng {#the-hard-margin-svm}

### Khoảng cách tới siêu phẳng {#distance-to-the-hyperplane}

Để làm lề lớn, trước hết ta cần công thức tính khoảng cách từ một điểm tới biên. Biên là nơi điểm số bằng 0, $$w^\top x + b = 0$$. Với hai đặc trưng, đó là một đường thẳng; với nhiều hơn, nó được gọi là một **siêu phẳng** (hyperplane).

Vector $$w$$ vuông góc với biên. Lấy hai điểm $$x$$ và $$x'$$ nằm trên biên. Cả hai đều thỏa mãn phương trình, và lấy phương trình này trừ phương trình kia ta được $$w^\top (x - x') = 0$$: hướng đi từ điểm này tới điểm kia có tích vô hướng với $$w$$ bằng 0.

Vậy đường ngắn nhất từ một điểm $$x_i$$ tới biên là đi dọc theo $$w$$. Chia $$w$$ cho độ dài $$\lVert w \rVert$$ của nó, ta được một mũi tên dài 1 theo hướng đó. Đi ngược mũi tên này một đoạn $$\gamma$$ (gamma), từ $$x_i$$ tới điểm $$x_i - \gamma\, w / \lVert w \rVert$$. Ta chạm tới biên khi điểm này thỏa mãn phương trình của biên. Thay vào rồi giải theo $$\gamma$$, dùng $$w^\top w = \lVert w \rVert^2$$:

$$
w^\top \Big(x_i - \gamma \frac{w}{\lVert w \rVert}\Big) + b = 0 \quad\Rightarrow\quad w^\top x_i + b - \gamma \lVert w \rVert = 0 \quad\Rightarrow\quad \gamma = \frac{w^\top x_i + b}{\lVert w \rVert} .
$$

Chẳng hạn, với $$w = (1, 1)$$ và $$b = -5$$, điểm $$(3, 3)$$ có điểm số $$3 + 3 - 5 = 1$$, và khoảng cách từ nó tới đường thẳng là $$1/\sqrt2 = 0.707$$. Với một điểm ở phía âm, điểm số, và do đó $$\gamma$$, là số âm. Nhân với nhãn $$y_i$$, ta được một đại lượng dương khi và chỉ khi $$x_i$$ nằm đúng phía:

$$
\gamma_i = \frac{y_i\,(w^\top x_i + b)}{\lVert w \rVert} .
$$

Đó là **lề hình học** (geometric margin) của điểm $$i$$. Lề của bộ phân loại là giá trị nhỏ nhất trong số đó trên mọi điểm huấn luyện, $$\min_i \gamma_i$$.

### Cố định thang đo {#fixing-the-scale}

Công thức tính lề chia cho $$\lVert w \rVert$$, mà cùng một đường thẳng có thể viết bằng nhiều $$w$$ khác nhau. Ví dụ, $$w = (1, 1)$$, $$b = -5$$ và $$w = (2, 2)$$, $$b = -10$$ mô tả cùng một đường thẳng. Tại điểm $$(3, 3)$$, cách viết thứ nhất cho $$w^\top x + b = 1$$ còn cách viết thứ hai cho 2. Chỉ có khoảng cách là giống nhau. Độ dài của hai vector là $$\sqrt{1 + 1} = \sqrt2$$ và $$\sqrt{4 + 4} = \sqrt8$$, và $$1/\sqrt2 = 2/\sqrt8 = 0.707$$.

Vì $$(w, b)$$ và $$(c\,w, c\,b)$$ mô tả cùng một siêu phẳng với mọi $$c > 0$$, ta được tự chọn thang đo sao cho các công thức đơn giản nhất:

1. Chọn sao cho các điểm gần nhất thỏa mãn $$y_i (w^\top x_i + b) = 1$$. Không điểm nào khác có giá trị nhỏ hơn, nên $$y_i (w^\top x_i + b) \ge 1$$ với tất cả các điểm.
2. Đưa số 1 này vào tử số của công thức khoảng cách: các điểm gần nhất cách biên $$1 / \lVert w \rVert$$. Chúng nằm trên hai **siêu phẳng lề** $$w^\top x + b = +1$$ và $$w^\top x + b = -1$$, mỗi phía một siêu phẳng. Hành lang giữa chúng rộng $$2 / \lVert w \rVert$$.
3. Hành lang rộng nhất ứng với $$\lVert w \rVert$$ nhỏ nhất. Độ dài nhỏ nhất thì bình phương cũng nhỏ nhất, nên ta có thể cực tiểu hóa $$\lVert w \rVert^2$$. Đó chỉ là một tổng các bình phương, không có căn, và dễ lấy đạo hàm hơn. Thừa số $$\tfrac12$$ ở trước triệt tiêu số 2 xuất hiện khi lấy đạo hàm.

Như vậy câu hỏi hình học trở thành một bài toán tối ưu. Tìm $$w$$ và $$b$$ có $$\lVert w \rVert^2$$ nhỏ nhất trong số những cặp thỏa mãn điều kiện ở bước 1 với cả $$n$$ điểm ("subject to" nghĩa là "với các điều kiện"):

$$
\min_{w, b}\ \tfrac12 \lVert w \rVert^2 \quad \text{subject to} \quad y_i\,(w^\top x_i + b) \ge 1, \quad i = 1, \dots, n .
$$

Đại lượng cần cực tiểu hóa là bậc hai theo $$w$$ và có dạng cái bát (lồi), còn các điều kiện thì tuyến tính theo $$w$$ và $$b$$. Một bài toán như vậy gọi là **quy hoạch toàn phương** (quadratic program). Nó không có cực tiểu giả, và phần mềm tiêu chuẩn giải được nó một cách đáng tin cậy ([[Convexity]]).

Phiên bản này gọi là SVM **lề cứng** (hard margin), vì không điểm nào được phép lọt vào hành lang. Các điểm huấn luyện nằm đúng trên một siêu phẳng lề, với $$y_i (w^\top x_i + b) = 1$$, được gọi là các **support vector** (vector hỗ trợ). Chúng giữ hành lang ở yên một chỗ: nó không thể rộng thêm mà không có một điểm trong số đó rơi vào trong.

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
<figcaption>Hình 1. Bên trái: đường lề cực đại x₁ + x₂ = 5 (màu xanh lá) cho các điểm xanh dương (−1) và cam (+1), cùng hai đường lề x₁ + x₂ = 4 và 6 (nét đứt). Chỉ ba support vector được khoanh tròn là chạm vào lề; di chuyển bất kỳ điểm nào khác (miễn không vượt qua đường nét đứt) đều không làm thay đổi nghiệm. Bên phải, dành cho phần lề mềm bên dưới: ba loss cho một điểm, theo m = y·f(x), tức nhãn nhân với điểm số f(x) = wᵀx + b. Loss 0–1 (nét đứt) bằng 1 khi trả lời sai và 0 khi trả lời đúng. Hinge loss (màu xanh dương) bằng đúng 0 khi m ≥ 1. Logistic loss (màu cam, tính với log cơ số 2, theo bit, để bằng 1 tại m = 0) không bao giờ bằng 0. Cả hai đường đều nằm trên hoặc trùng với loss 0–1 ở mọi chỗ.</figcaption>
</figure>

### Tính tay lề và các support vector {#margin-and-support-vectors-by-hand}

Hình 1 dùng 11 điểm liệt kê dưới đây, với nghiệm $$w = (1, 1)$$, $$b = -5$$. Hãy kiểm tra rằng mọi điểm đều thỏa mãn điều kiện của nó. Điểm số của một điểm bằng tổng hai tọa độ trừ 5. Điểm số nhân với nhãn, $$y_i (w^\top x_i + b)$$, gọi là **lề hàm** (functional margin) và phải ít nhất bằng 1:

- Các điểm âm $$(1, 3)$$ và $$(3, 1)$$ có điểm số $$4 - 5 = -1$$, và $$-1 \times (-1) = 1$$. Điểm dương $$(3, 3)$$ có điểm số $$6 - 5 = 1$$, và $$+1 \times 1 = 1$$. Cả ba đều bằng đúng 1, nên đây là các support vector.
- Các điểm âm còn lại, $$(0, 1), (1, 1), (0, 2.5), (2, 0.5)$$, có lề hàm lần lượt là $$4, 3, 2.5, 2.5$$. Với $$(0, 1)$$, đó là $$-1 \times (1 - 5) = 4$$.
- Các điểm dương còn lại, $$(4, 3), (3, 4.5), (5, 2), (4.5, 4.5)$$, có lề hàm lần lượt là $$2, 2.5, 2, 4$$.

Độ dài của $$w$$ là $$\lVert w \rVert = \sqrt{1^2 + 1^2} = \sqrt 2$$, nên hành lang rộng $$2/\sqrt 2 = 1.41$$. Đó là khoảng cách giữa hai đường nét đứt, $$x_1 + x_2 = 4$$ và $$x_1 + x_2 = 6$$. Đến đây ta mới chỉ biết rằng $$w$$ này hợp lệ. Phần về bài toán đối ngẫu ở dưới sẽ cho thấy không có $$w$$ hợp lệ nào khác cho hành lang rộng hơn.

## Lề mềm và hinge loss {#the-soft-margin-and-the-hinge-loss}

Trong thực tế các lớp thường chồng lấn nhau, khi đó không đường thẳng nào tách được chúng và bài toán lề cứng không có nghiệm. Ngay cả khi có một đường như vậy, chỉ một điểm bất thường nằm gần lớp kia cũng có thể ép hành lang trở nên rất hẹp. Vì vậy SVM **lề mềm** (soft margin) cho phép vi phạm nhưng bắt trả giá. Điểm $$i$$ được phép thiếu so với mức 1 cần đạt một lượng $$\xi_i \ge 0$$ (xi), gọi là **biến bù** (slack) của nó. Tổng mọi biến bù, nhân với một hằng số $$C$$, được cộng vào đại lượng cần cực tiểu hóa:

$$
\min_{w, b, \xi}\ \tfrac12 \lVert w \rVert^2 + C \sum_{i=1}^n \xi_i \quad \text{subject to} \quad y_i\,(w^\top x_i + b) \ge 1 - \xi_i, \quad \xi_i \ge 0 .
$$

Một điểm có $$\xi_i = 0$$ tuân thủ quy tắc ban đầu. Với $$0 < \xi_i < 1$$, điểm nằm trong hành lang nhưng vẫn ở đúng phía của biên. Với $$\xi_i > 1$$, nó ở sai phía. Số $$C > 0$$, do ta chọn, quy định cái giá của các vi phạm. Với $$C$$ rất lớn, hầu như không vi phạm nào được chấp nhận, giống như SVM lề cứng. Với $$C$$ nhỏ, nhiều vi phạm được chấp nhận để đổi lấy một hành lang rộng hơn.

Vì biến bù phải trả giá, tại nghiệm tốt nhất mỗi biến bù nhận giá trị nhỏ nhất mà các điều kiện cho phép. Một điểm có lề hàm từ 1 trở lên không cần biến bù. Một điểm có lề hàm 0.4 cần $$1 - 0.4 = 0.6$$. Gộp vào một công thức, $$\xi_i = \max\big(0,\ 1 - y_i (w^\top x_i + b)\big)$$. Thay vào bài toán rồi chia tất cả cho $$Cn$$, việc này không làm thay đổi $$w$$ nào là tốt nhất. Các điều kiện biến mất, và còn lại là một loss lấy trung bình trên các điểm cộng với một khoản phạt. Ở đây $$f(x)$$ là cách viết gọn của điểm số, và $$\lambda$$ (lambda) là thừa số đứng trước khoản phạt:

$$
\min_{w, b}\ \frac{1}{n} \sum_{i=1}^n \max\big(0,\ 1 - y_i\, f(x_i)\big) + \lambda \lVert w \rVert^2, \qquad f(x) = w^\top x + b, \quad \lambda = \frac{1}{2Cn} .
$$

Loss $$\max(0, 1 - y f(x))$$ được gọi là **hinge loss** (hinge là bản lề), vì đồ thị của nó gồm hai đoạn thẳng nối nhau ở một chỗ gập, giống một cái bản lề (Hình 1, bên phải). Số hạng $$\lambda \lVert w \rVert^2$$ là khoản phạt L2 trong bài [[Regularization]], giữ cho các trọng số nhỏ. Vậy SVM là một tổng có trọng số được huấn luyện bằng hinge loss cộng một khoản phạt L2. Có thể huấn luyện nó bằng những bước gradient nhỏ ([[Stochastic Gradient Descent]]). Tại chỗ gập, nơi độ dốc nhảy từ −1 lên 0, ta có thể dùng bất kỳ giá trị nào nằm giữa hai số đó (gọi là một subgradient).

**So sánh với logistic regression.** Với nhãn ±1, loss cross-entropy của logistic regression viết được thành $$\log(1 + e^{-y f(x)})$$, và người ta thường cộng thêm cùng khoản phạt đó. Cả hai loss chỉ phụ thuộc vào lề hàm $$m = y f(x)$$. Nó âm khi trả lời sai và lớn khi trả lời đúng ở xa biên. Bảng dưới so sánh chúng, với logistic loss tính theo bit ($$\log_2$$) như trong Hình 1. Với $$m = -2$$, hinge loss bằng $$1 - (-2) = 3$$, còn logistic loss bằng $$\log_2(1 + e^{2}) = \log_2 8.39 = 3.07$$:

| Lề $$m$$ | Hinge loss | Logistic loss (bit) |
| --- | --- | --- |
| −2 (sai) | 3 | 3.07 |
| 0.5 (đúng, trong hành lang) | 0.5 | 0.68 |
| 1 (trên lề) | 0 | 0.45 |
| 3 (đúng, ở xa bên ngoài) | 0 | 0.07 |

Với các câu trả lời sai, hai loss giống nhau: cả hai tăng gần như theo đường thẳng khi điểm đi xa dần về phía sai.

Chúng khác nhau ở các câu trả lời đúng. Hinge loss bằng *đúng* 0 khi một điểm đã nằm ngoài hành lang ở phía của nó. Khi đó gradient của loss cũng bằng 0, nên điểm đó không ảnh hưởng gì đến nghiệm, và SVM chỉ phụ thuộc vào một số điểm huấn luyện. Logistic loss không bao giờ bằng 0, nên mọi điểm đều giữ một ảnh hưởng nhỏ. Logistic regression còn cho ra một xác suất, vì loss của nó được suy ra từ một xác suất. Hinge loss thì không, và điểm số của SVM không phải là xác suất.

Hình 2 cho thấy tác động của $$C$$ trên dữ liệu thật có các lớp chồng lấn nhau. Ô thứ ba dùng một biên cong, được giải thích ở phần [kernel trick](#the-kernel-trick) bên dưới.

<figure class="nb-fig">
<img src="/assets/img/notebook/support-vector-machines-penguins.png" alt="Ba ô hình vẽ các con chim cánh cụt theo chiều dài mỏ (trục x, mm) và độ dày mỏ (trục y, mm), với biên quyết định f = 0 là đường liền, các đường lề f = ±1 là nét đứt, và các support vector được khoanh tròn màu đen. a: Adelie (màu cam) với Chinstrap (màu xanh dương), SVM tuyến tính với C = 0.03; một hành lang rộng chứa 84 support vector được khoanh tròn, nhiều điểm nằm bên trong lề. b: cùng dữ liệu với C = 100; hành lang hẹp và chỉ còn 12 support vector được khoanh tròn gần biên. c: Chinstrap (màu xanh dương) với Adelie và Gentoo gộp chung (màu cam), dùng kernel RBF; biên liền là một đường cong khép kín bao quanh cụm Chinstrap ở góc trên bên phải, và 53 support vector được khoanh tròn nằm trên các đường lề nét đứt hoặc giữa chúng, vài điểm ở rìa ngoài của các cụm khác, cách xa biên liền." loading="lazy">
<figcaption>Hình 2. SVM lề mềm trên dữ liệu chim cánh cụt thật; các support vector được khoanh tròn. (a) Vi phạm bị phạt nhẹ (C = 0.03): hành lang rộng với 84 support vector. (b) Vi phạm bị phạt nặng (C = 100): hành lang co lại và chỉ còn 12 support vector. Cả hai phân loại những con chim không dùng để huấn luyện tốt như nhau (đúng 96%), nên C cao hơn không tự động tốt hơn. (c) Một loài mà không đường thẳng nào tách được khỏi hai loài kia: với kernel RBF (giải thích bên dưới), biên là một đường cong khép kín bao quanh nó. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Gorman, Williams và Fraser (2014), chim cánh cụt quần đảo Palmer, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Bài toán đối ngẫu {#the-dual-problem}

### Dẫn ra bài toán đối ngẫu {#deriving-it}

Bài toán lề cứng có thể được viết lại dưới một dạng thứ hai, gọi là **bài toán đối ngẫu** (dual problem). Nó có cùng nghiệm, và cho thấy hai điều mà dạng thứ nhất che khuất: những điểm huấn luyện nào quyết định biên, và dữ liệu chỉ cần đến qua các tích vô hướng giữa từng cặp điểm. Điều thứ hai làm cho các biên cong trở nên khả thi, như phần tiếp theo cho thấy.

Việc viết lại dùng [[Lagrange Multipliers|nhân tử Lagrange]], một cách xử lý bài toán cực tiểu hóa có điều kiện. Gán cho mỗi điểm huấn luyện một số $$\alpha_i \ge 0$$ (alpha), gọi là nhân tử của nó. Số này đo xem điều kiện của điểm đó đẩy nghiệm mạnh đến đâu, và bằng 0 nếu điều kiện đó không có tác dụng. Cực tiểu hóa theo $$w$$ và $$b$$ khi đó cho $$w = \sum_i \alpha_i y_i x_i$$: vector trọng số là một tổng có trọng số của các điểm huấn luyện. Vậy chỉ cần tìm các nhân tử. Chúng là nghiệm của bài toán sau, trong đó tổng theo $$i, j$$ chạy qua mọi cặp điểm huấn luyện:

$$
\max_{\alpha}\ \sum_i \alpha_i - \tfrac12 \sum_{i,j} \alpha_i \alpha_j\, y_i y_j\, x_i^\top x_j \quad \text{subject to} \quad \alpha_i \ge 0, \quad \sum_i \alpha_i y_i = 0 .
$$

<details class="nb-more" markdown="1">
<summary markdown="span">Các bước dẫn ra</summary>

Viết mỗi điều kiện dưới dạng $$1 - y_i (w^\top x_i + b) \le 0$$, nhân nó với $$\alpha_i \ge 0$$ của nó, rồi cộng tất cả vào đại lượng cần cực tiểu hóa. Kết quả được gọi là hàm Lagrange $$\mathcal{L}$$:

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

Thay $$w$$ trở lại. Vì $$\lVert w \rVert^2 = w^\top w$$ là tích của hai tổng như vậy, số hạng đầu trở thành $$\tfrac12 \sum_{i,j} \alpha_i \alpha_j y_i y_j x_i^\top x_j$$, số hạng chứa $$w$$ trong tổng trở thành $$-\sum_{i,j} \alpha_i \alpha_j y_i y_j x_i^\top x_j$$, số hạng chứa $$b$$ biến mất vì $$\sum_i \alpha_i y_i = 0$$, và còn lại $$\sum_i \alpha_i$$. Phần còn lại chính là bài toán đối ngẫu ở trên.

</details>

Với lề mềm, thay đổi duy nhất là một giới hạn trên, $$0 \le \alpha_i \le C$$: không điểm nào được đẩy mạnh hơn $$C$$. Dạng thứ nhất được gọi là bài toán **gốc** (primal). Với SVM, giá trị nhỏ nhất của bài toán gốc và giá trị lớn nhất của bài toán đối ngẫu bằng nhau, gọi là **đối ngẫu mạnh** (strong duality). Điều này đúng vì bài toán là lồi và các điều kiện của nó là tuyến tính.

### Bài toán đối ngẫu cho ta biết gì {#what-the-dual-says}

**Các support vector.** Tại nghiệm tối ưu, mọi điểm huấn luyện đều thỏa mãn

$$
\alpha_i \big(y_i (w^\top x_i + b) - 1\big) = 0 .
$$

Quy tắc này gọi là điều kiện bù (complementary slackness). Nó là một trong những điều kiện mà mọi nghiệm tốt nhất của bài toán có ràng buộc phải thỏa mãn (các điều kiện KKT trong bài [[Lagrange Multipliers|nhân tử Lagrange]]). Một tích chỉ bằng 0 khi một thừa số của nó bằng 0, nên có hai trường hợp:

- Điểm nằm ngoài hành lang. Lề hàm của nó lớn hơn 1, nên biểu thức trong ngoặc dương và $$\alpha_i$$ phải bằng 0. Trong Hình 1, điểm $$(4, 3)$$ có lề hàm bằng 2, nên biểu thức trong ngoặc là $$2 - 1 = 1$$ và nhân tử của nó bằng 0.
- Điểm nằm đúng trên mép hành lang. Biểu thức trong ngoặc bằng 0, nên $$\alpha_i$$ có thể dương. Với lề mềm, các điểm nằm trong hành lang hoặc ở sai phía cũng có $$\alpha_i > 0$$, và chúng cũng được tính là support vector.

Vì $$w = \sum_i \alpha_i y_i x_i$$, các điểm có $$\alpha_i = 0$$ không đóng góp gì vào $$w$$. Nghiệm chỉ được tạo nên từ các support vector. Xóa hết mọi điểm huấn luyện khác rồi huấn luyện lại, biên vẫn như cũ.

**Kiểm tra Hình 1.** Giờ ta có thể chứng tỏ rằng $$w = (1, 1)$$ là nghiệm tốt nhất ở đó. Các support vector là $$(3, 3)$$ với $$y = +1$$, và $$(1, 3)$$, $$(3, 1)$$ với $$y = -1$$. Một bộ giải cho chúng các nhân tử 1, 0.5 và 0.5, còn mọi điểm khác bằng 0. Điều kiện $$\sum_i \alpha_i y_i = 0$$ được thỏa mãn: $$1 - 0.5 - 0.5 = 0$$. Vector trọng số là

$$
w = 1 \cdot (3, 3) - 0.5 \cdot (1, 3) - 0.5 \cdot (3, 1) = (3 - 0.5 - 1.5,\ 3 - 1.5 - 0.5) = (1, 1) .
$$

Tổng kép trong bài toán đối ngẫu bằng $$\lVert w \rVert^2 = 2$$, nên bài toán đối ngẫu có giá trị $$\sum_i \alpha_i - \tfrac12 \lVert w \rVert^2 = 2 - 1 = 1$$. Bài toán gốc có giá trị $$\tfrac12 \lVert w \rVert^2 = 1$$, cùng một con số. Giá trị đối ngẫu không bao giờ vượt quá giá trị gốc, miễn là cả hai đều thỏa mãn các điều kiện của mình. Vậy không $$w$$ hợp lệ nào cho được giá trị gốc nhỏ hơn 1, và $$w = (1, 1)$$, $$b = -5$$ có hành lang rộng nhất có thể.

**Chỉ cần tích vô hướng.** Dữ liệu chỉ đi vào bài toán đối ngẫu qua các tích vô hướng $$x_i^\top x_j$$, và dự đoán cho một điểm mới là

$$
f(x) = w^\top x + b = \sum_i \alpha_i y_i\, x_i^\top x + b ,
$$

trong đó $$x$$ là điểm mới. Lại chỉ có các tích vô hướng xuất hiện, giờ là giữa điểm mới và các support vector.

## Kernel trick {#the-kernel-trick}

Giả sử một lớp nằm bên trong một đường tròn và lớp kia nằm bên ngoài. Không đường thẳng nào tách được chúng. Cách xử lý thông thường là tính các đặc trưng mới từ các đặc trưng cũ, rồi vẽ một biên thẳng trong không gian của các đặc trưng mới. Hàm tính ra chúng gọi là **ánh xạ đặc trưng** (feature map) $$\phi(x)$$ (phi). Lấy ví dụ $$\phi(x) = (x_1^2, \sqrt 2\, x_1 x_2, x_2^2)$$, biến 2 đặc trưng thành 3. Đường tròn $$x_1^2 + x_2^2 = 1$$ trở thành "đặc trưng mới thứ nhất cộng đặc trưng mới thứ ba bằng 1". Đó là phương trình của một mặt phẳng trong không gian mới, nên một SVM thông thường tìm được nó ở đó.

Tính nhiều đặc trưng mới có thể tốn kém. Nhưng bài toán đối ngẫu chỉ cần các tích vô hướng, và tích vô hướng của hai điểm đã ánh xạ $$\phi(x)$$ và $$\phi(z)$$ có một công thức ngắn. Nhân các thành phần tương ứng rồi cộng lại:

$$
\phi(x)^\top \phi(z) = x_1^2 z_1^2 + 2 x_1 x_2 z_1 z_2 + x_2^2 z_2^2 = (x_1 z_1 + x_2 z_2)^2 = (x^\top z)^2 .
$$

Kiểm tra với $$x = (1, 2)$$ và $$z = (3, 1)$$. Cách ngắn: $$x^\top z = 1 \cdot 3 + 2 \cdot 1 = 5$$, nên $$(x^\top z)^2 = 25$$. Cách dài: $$\phi(x) = (1, 2\sqrt 2, 4)$$, $$\phi(z) = (9, 3\sqrt 2, 1)$$, có tích vô hướng là $$9 + 12 + 4 = 25$$.

Vậy ta không bao giờ cần tính chính $$\phi$$. Một hàm cho thẳng tích vô hướng của hai điểm đã ánh xạ, $$K(x_i, x_j) = \phi(x_i)^\top \phi(x_j)$$, được gọi là một **kernel**. Thay mọi $$x_i^\top x_j$$ trong bài toán đối ngẫu và trong $$f(x)$$ bằng $$K(x_i, x_j)$$ chính là **kernel trick** (mẹo kernel). Cách này tiết kiệm rất nhiều phép tính. Với 100 đặc trưng đầu vào, có $$100 \cdot 101 / 2 = 5{,}050$$ tích khác nhau của hai đặc trưng (một đặc trưng có thể nhân với chính nó), nên $$\phi(x)$$ có 5,050 thành phần. Nhưng $$(x^\top z)^2$$ chỉ cần một tích vô hướng độ dài 100 và một phép bình phương.

Có hai kernel được dùng nhiều nhất. **Kernel đa thức** $$(x^\top z + c)^p$$, với các hằng số $$c > 0$$ và $$p$$, ứng với các đặc trưng mới là mọi tích của tối đa $$p$$ đặc trưng cũ. Số lượng của chúng tăng rất nhanh theo $$p$$, nhưng kernel vẫn chỉ tốn một tích vô hướng và một phép lũy thừa. **Kernel RBF** (radial basis function, còn gọi là kernel Gauss)

$$
K(x, z) = \exp\big(-\gamma \lVert x - z \rVert^2\big)
$$

đo xem hai điểm gần nhau đến đâu. Nó bằng 1 khi hai điểm trùng nhau và giảm dần về 0 khi chúng rời xa nhau. Nó ứng với vô hạn đặc trưng mới, không ai viết ra được, nhưng bản thân kernel thì dễ tính. Với nó, điểm số $$f(x) = \sum_i \alpha_i y_i K(x_i, x) + b$$ cộng mỗi support vector một ụ: một ngọn đồi quanh mỗi điểm dương và một chỗ trũng quanh mỗi điểm âm. Biên là đường cong mà ở đó các ngọn đồi và chỗ trũng, cùng với $$b$$, triệt tiêu về 0.

Ở đây $$\gamma$$ là một thiết lập do ta chọn, không phải khoảng cách $$\gamma$$ ở phần trước. Nó quy định một ụ giảm nhanh đến đâu. $$\gamma$$ lớn cho các ụ hẹp và một biên uốn quanh từng điểm, có nguy cơ overfitting. $$\gamma$$ nhỏ cho các ụ rộng và một biên trơn hơn. Hãy chọn $$\gamma$$ và $$C$$ cùng nhau, bằng cách so sánh vài cặp giá trị qua cross-validation ([[Train, Validation and Test Sets]]).

Không phải hàm $$K$$ nào cũng là một kernel. Tính $$K$$ cho mọi cặp của một số điểm rồi viết các giá trị vào một bảng, phần tử $$(i, j)$$ cho cặp $$x_i, x_j$$. Bảng này gọi là **ma trận Gram**. $$K$$ là một kernel hợp lệ khi và chỉ khi ma trận này luôn đối xứng và **nửa xác định dương**, dù ta lấy những điểm nào. Nửa xác định dương nghĩa là nó không có trị riêng âm, điều phải đúng với một bảng gồm các tích vô hướng thật. Đây là điều kiện Mercer. Nó bảo đảm có tồn tại một ánh xạ đặc trưng $$\phi$$, và bài toán đối ngẫu không có nghiệm tối ưu giả.

Mẹo này cũng dùng được cho các phương pháp khác chỉ cần dữ liệu qua tích vô hướng, chẳng hạn ridge regression, phân tích thành phần chính ([[Principal Component Analysis|PCA]]) và [[k-Means Clustering|k-means]]. [[Gaussian Processes]] cũng dùng kernel, để nói rằng đầu ra tại hai đầu vào nên giống nhau đến đâu.

## Điểm mạnh, chi phí và vị trí của SVM ngày nay {#strengths-costs-and-where-svms-stand}

Bài toán SVM là lồi, nên kết quả không phụ thuộc vào việc bắt đầu tìm kiếm từ đâu. Phương pháp này cũng xoay xở được khi có ít mẫu nhưng nhiều đặc trưng. Văn bản là trường hợp kinh điển: mỗi tài liệu được mô tả bằng số lần xuất hiện của từng từ trong từ vựng (gọi là **bag of words**, túi từ), cho ra hàng nghìn đặc trưng mỗi tài liệu. SVM từng là lựa chọn tiêu chuẩn để phân loại những tài liệu như vậy, và với một kernel phù hợp, chúng dẫn đầu trên nhiều benchmark trong những năm 2000. Có một điều cần chú ý: lề là một khoảng cách Euclid, nên đặc trưng có khoảng giá trị lớn sẽ lấn át các đặc trưng khác, giống như trong [[k-Nearest Neighbors]]. Hãy chuẩn hóa các đặc trưng trước, như đã làm cho Hình 2.

Điểm yếu nằm ở số mẫu $$n$$. Ma trận kernel có một phần tử cho mỗi cặp mẫu, tổng cộng $$n^2$$, và các bộ giải tiêu chuẩn cần khoảng từ $$n^2$$ đến $$n^3$$ phép tính. Với $$n = 100{,}000$$, ma trận có $$10^{10}$$ phần tử. Ngoài ra, kernel phải được chọn trước khi huấn luyện. [[Neural Networks]] thì tự học các đặc trưng $$\phi$$ từ dữ liệu, và một lượt đi qua dữ liệu huấn luyện tốn khối lượng tính toán tỉ lệ với $$n$$. Trên các tập dữ liệu lớn về ảnh, âm thanh và văn bản, chúng đã trở nên chính xác hơn SVM.

Các ý tưởng của SVM vẫn được dùng tiếp. Lớp cuối của một mạng nơ-ron phân loại vẫn là một bộ phân loại tuyến tính, làm việc trên các đặc trưng học được. Và một số mạng được huấn luyện bằng một loss có chứa lề. Chẳng hạn, [[Contrastive Learning]] huấn luyện một mạng sao cho hai phiên bản khác nhau của cùng một bức ảnh có điểm tương đồng cao hơn hai bức ảnh khác nhau. Một số loss của nó đòi hỏi chênh lệch phải ít nhất bằng một lượng cố định.

Một SVM tách hai lớp. Khi có nhiều lớp hơn, ta kết hợp nhiều SVM. **One-vs-rest** (một lớp với phần còn lại) huấn luyện mỗi lớp một SVM để tách lớp đó khỏi tất cả các lớp khác, rồi dự đoán lớp có điểm số $$f(x)$$ cao nhất. **One-vs-one** (từng cặp lớp) huấn luyện một SVM cho mỗi cặp lớp, tức là $$10 \cdot 9 / 2 = 45$$ khi có mười lớp. Mỗi SVM chỉ được huấn luyện trên các mẫu thuộc hai lớp của nó, rồi chúng bỏ phiếu. Bộ phân loại `SVC` của thư viện Python scikit-learn làm theo cách này.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một SVM tuyến tính có $$w = (2, 0)$$ và $$b = -4$$. Hành lang lề của nó rộng bao nhiêu, và các điểm $$(3, 1)$$ với $$y = +1$$, $$(2.25, 0)$$ với $$y = +1$$ và $$(2.2, 3)$$ với $$y = -1$$ chịu hinge loss bao nhiêu?</summary>

Độ dài của $$w$$ là 2, nên hành lang rộng $$2/\lVert w \rVert = 2/2 = 1$$. Hai mép của nó là nơi điểm số $$f = 2x_1 - 4$$ bằng −1 và +1, tức là tại $$x_1 = 1.5$$ và $$x_1 = 2.5$$. Điểm số của ba điểm là $$2, 0.5, 0.4$$. Nhân với nhãn, các lề hàm $$y f$$ là $$2, 0.5, -0.4$$. Hinge loss $$\max(0, 1 - yf)$$ lần lượt là $$0$$ (ngoài hành lang, đúng phía), $$0.5$$ (trong hành lang) và $$1.4$$ (ở sai phía).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao xóa mọi điểm huấn luyện không phải support vector rồi khớp lại vẫn cho đúng SVM cũ?</summary>

Tại nghiệm, mọi điểm nằm ngoài hành lang đều có nhân tử $$\alpha_i = 0$$ (điều kiện bù, complementary slackness). Vì vậy vector trọng số $$w = \sum_i \alpha_i y_i x_i$$ chỉ là tổng trên các support vector, và bỏ các điểm khác đi chỉ là bỏ các số 0. Hinge loss cũng nói như vậy: với những điểm đó nó bằng đúng 0, kể cả khi $$w$$ và $$b$$ thay đổi một chút, nên chúng không ảnh hưởng gì đến nghiệm (xem [Bài toán đối ngẫu cho ta biết gì](#what-the-dual-says)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"$$C$$ càng lớn càng tốt, vì sẽ có ít điểm huấn luyện vi phạm lề hơn." Câu này có đúng không?</summary>

Không. Điều quan trọng là lỗi trên các điểm mới, không phải số vi phạm trong tập huấn luyện. $$C$$ lớn làm hành lang hẹp và để vài điểm huấn luyện gần biên quyết định vị trí của nó (phương sai cao). $$C$$ nhỏ chấp nhận nhiều vi phạm hơn và cho hành lang rộng hơn, và nếu quá nhỏ thì biên có thể bỏ qua dữ liệu quá nhiều (độ chệch cao). Trong Hình 2, $$C = 0.03$$ và $$C = 100$$ đều phân loại đúng 96% số chim không dùng để huấn luyện. Hãy chọn $$C$$ bằng cross-validation.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Lớp $$+1$$ nằm trong đường tròn $$x_1^2 + x_2^2 = 1$$ và lớp $$-1$$ nằm ngoài. Một SVM tuyến tính thất bại. Vì sao kernel $$K(x, z) = (x^\top z)^2$$ lại làm được?</summary>

Nó bằng $$\phi(x)^\top \phi(z)$$ với các đặc trưng mới $$\phi(x) = (x_1^2, \sqrt2\, x_1 x_2, x_2^2)$$. Theo các đặc trưng mới, đường tròn $$x_1^2 + x_2^2 = 1$$ đọc là "thành phần thứ nhất cộng thành phần thứ ba bằng 1", tức là một mặt phẳng. Vậy một SVM tuyến tính trong không gian mới tách được hai lớp, và biên của nó, nhìn theo hai đặc trưng ban đầu, chính là đường tròn. Bài toán đối ngẫu chỉ cần các giá trị $$K(x_i, x_j)$$, nên không bao giờ phải tính $$\phi$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Ma trận kernel đầy đủ cho $$n = 200{,}000$$ điểm huấn luyện ở dạng float64 chiếm bao nhiêu bộ nhớ?</summary>

Mỗi cặp điểm có một phần tử, tổng cộng $$n^2 = 4 \times 10^{10}$$. Một số float64 chiếm 8 byte, nên tất cả là $$3.2 \times 10^{11}$$ byte, tức 320 GB, nhiều hơn bộ nhớ của hầu hết máy tính. Đó là lý do SVM dùng kernel trở nên không khả thi khi vượt quá khoảng $$10^5$$ mẫu. Mô hình tuyến tính và mạng nơ-ron huấn luyện bằng SGD không cần ma trận như vậy, và một lượt đi qua dữ liệu tốn khối lượng tính toán tỉ lệ với $$n$$.

</details>

## Tìm hiểu thêm {#learn-more}

- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): các chương về kernel method và support vector machine.
- [Mathematics for Machine Learning](https://mml-book.github.io/), chương 12 "Classification with Support Vector Machines".
- [An Introduction to Statistical Learning](https://www.statlearning.com/), chương 9 "Support Vector Machines".

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** SVM lề mềm trên dữ liệu chim cánh cụt Palmer, các đặc trưng được chuẩn hóa trước khi khớp.

(a) Adelie (−1) với Chinstrap (+1), 219 con, kernel tuyến tính, vi phạm chỉ bị phạt nhẹ, C = 0.03: hành lang giữa f = −1 và f = +1 (nét đứt) rộng 1.68 độ lệch chuẩn và có 84 điểm chạm hoặc lọt vào trong; mỗi điểm như vậy đều là một support vector (khoanh tròn).

(b) Cùng dữ liệu với C = 100: vi phạm bị phạt nặng, hành lang co lại còn 0.29 độ lệch chuẩn và chỉ còn 12 support vector. Biên bị nghiêng đi, nhưng cả hai thiết lập đều phân loại các con chim giữ lại để kiểm tra tốt như nhau (96% theo 10-fold cross-validation: chia dữ liệu thành 10 phần rồi dự đoán mỗi phần bằng một mô hình huấn luyện trên chín phần còn lại). C cần được tinh chỉnh; giá trị cao hơn không tự động tốt hơn.

(c) Chinstrap với hai loài còn lại (342 con), không có đường thẳng nào tách được: kernel RBF với γ = 1 tạo một biên khép kín bao quanh cụm Chinstrap, dùng 53 support vector, và đạt accuracy 95% trên dữ liệu giữ lại, so với 88% của SVM tuyến tính.

</div>
