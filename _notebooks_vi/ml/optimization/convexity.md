---
title: Convexity
subtitle: "Tính lồi"
updated: 2027-01-02
order: 1
tags: [optimization]
aliases: [Convex]
---

> **Vì sao quan trọng?** Huấn luyện một mô hình nghĩa là tìm các tham số cho loss thấp nhất. Một loss **lồi** (convex) có hình dạng của một thung lũng duy nhất, nên một phương pháp đi xuống dốc với bước đi phù hợp, như [[Gradient Descent]], sẽ tiến gần tới giá trị thấp nhất, và ta nói trước được bao nhiêu bước là đủ. Linear regression, logistic regression và SVM có loss lồi; mạng nơ-ron thì không. Bài này cho thấy cách nhận ra một loss lồi, nó bảo đảm điều gì, và người ta biết gì về việc huấn luyện khi không có bảo đảm đó.

**Cần biết trước:** [[Gradient Descent]] · [[Hessian]] · [[Eigenvalues]] · [[Linear Regression]] · [[Logistic Regression]]<br>**Đọc tiếp:** [[Neural Networks]] · [[Backpropagation]]
{: .nb-path}

## Một thung lũng hay nhiều thung lũng? {#one-valley-or-many}

[[Gradient Descent]], chủ đề của bài tiếp theo, tìm điểm thấp nhất của một hàm loss bằng cách đi từng bước nhỏ xuống dốc. Nó chỉ dùng độ dốc tại điểm nó đang đứng. Trên đường cong bên phải của Hình 1, nó có thể đi vào thung lũng nông bên phải rồi dừng lại ở đó. Độ dốc ở đáy bằng 0, và không có gì tại điểm đó cho nó biết còn một thung lũng sâu hơn ở phía trái. Đáy của thung lũng nông là một **cực tiểu cục bộ** (local minimum): thấp hơn mọi điểm ở gần nó. Điểm thấp nhất của cả đường cong là **cực tiểu toàn cục** (global minimum). Trên đường cong bên trái chỉ có một thung lũng, và dù bắt đầu từ đâu, cứ đi xuống dốc là sẽ tới đáy của nó.

Hai đường cong khác nhau ở điểm nào? Chọn hai điểm bất kỳ trên đồ thị và nối chúng bằng một đoạn thẳng, gọi là **dây cung**. Ở bên trái, dây cung không bao giờ xuống dưới đồ thị, dù chọn hai điểm nào. Ở bên phải, dây cung nối hai cực tiểu đi bên dưới cái gò ở giữa chúng. Các hàm thuộc loại thứ nhất được gọi là **lồi** (convex). Phần còn lại của bài cho thấy vì sao một điều kiện này loại bỏ được các thung lũng giả.

<figure class="nb-fig">
<svg viewBox="0 0 600 260" width="600" role="img" aria-label="Trái: một hàm lồi với dây cung nằm phía trên đồ thị. Phải: một hàm không lồi có hai cực tiểu cục bộ và một dây cung chui xuống dưới đồ thị">
<line class="ax" x1="20" y1="215" x2="280" y2="215"/>
<path class="c1 thick" d="M20.0,98.0 L23.8,104.5 L27.5,110.7 L31.3,116.7 L35.1,122.5 L38.8,128.1 L42.6,133.4 L46.4,138.5 L50.1,143.5 L53.9,148.1 L57.7,152.6 L61.4,156.9 L65.2,160.9 L69.0,164.7 L72.8,168.3 L76.5,171.7 L80.3,174.8 L84.1,177.7 L87.8,180.4 L91.6,182.9 L95.4,185.2 L99.1,187.3 L102.9,189.1 L106.7,190.7 L110.4,192.1 L114.2,193.2 L118.0,194.2 L121.7,194.9 L125.5,195.4 L129.3,195.7 L133.0,195.8 L136.8,195.6 L140.6,195.2 L144.3,194.6 L148.1,193.8 L151.9,192.8 L155.7,191.5 L159.4,190.1 L163.2,188.4 L167.0,186.4 L170.7,184.3 L174.5,181.9 L178.3,179.4 L182.0,176.6 L185.8,173.5 L189.6,170.3 L193.3,166.9 L197.1,163.2 L200.9,159.3 L204.6,155.2 L208.4,150.8 L212.2,146.3 L215.9,141.5 L219.7,136.5 L223.5,131.2 L227.2,125.8 L231.0,120.1 L234.8,114.3 L238.6,108.2 L242.3,101.8 L246.1,95.3 L249.9,88.5 L253.6,81.6 L257.4,74.3 L261.2,66.9 L264.9,59.3 L268.7,51.4 L272.5,43.3 L276.2,35.0 L280.0,26.5"/>
<line class="c2 thick" x1="43.6" y1="134.8" x2="244.5" y2="98.0"/>
<circle class="f2" cx="43.6" cy="134.8" r="4"/>
<circle class="f2" cx="244.5" cy="98.0" r="4"/>
<text class="tb tc" x="150" y="248">lồi: mọi dây cung nằm phía trên</text>
<text class="t" x="112.3" y="110.2">dây cung</text>
<line class="ax" x1="320" y1="215" x2="580" y2="215"/>
<path class="c1 thick" d="M320.0,114.4 L323.8,133.6 L327.5,150.3 L331.3,164.5 L335.1,176.5 L338.8,186.4 L342.6,194.5 L346.4,200.8 L350.1,205.5 L353.9,208.7 L357.7,210.7 L361.4,211.5 L365.2,211.2 L369.0,210.0 L372.8,208.0 L376.5,205.3 L380.3,202.1 L384.1,198.3 L387.8,194.2 L391.6,189.8 L395.4,185.2 L399.1,180.4 L402.9,175.7 L406.7,170.9 L410.4,166.2 L414.2,161.6 L418.0,157.3 L421.7,153.2 L425.5,149.4 L429.3,145.9 L433.0,142.8 L436.8,140.0 L440.6,137.7 L444.3,135.8 L448.1,134.3 L451.9,133.3 L455.7,132.7 L459.4,132.5 L463.2,132.8 L467.0,133.5 L470.7,134.5 L474.5,135.9 L478.3,137.7 L482.0,139.7 L485.8,142.0 L489.6,144.4 L493.3,147.0 L497.1,149.7 L500.9,152.5 L504.6,155.1 L508.4,157.7 L512.2,160.0 L515.9,162.1 L519.7,163.7 L523.5,164.9 L527.2,165.5 L531.0,165.4 L534.8,164.6 L538.6,162.7 L542.3,159.9 L546.1,155.9 L549.9,150.5 L553.6,143.8 L557.4,135.4 L561.2,125.3 L564.9,113.3 L568.7,99.2 L572.5,82.9 L576.2,64.2 L580.0,42.9"/>
<line class="c2 thick" x1="362.2" y1="211.5" x2="528.8" y2="165.6"/>
<circle class="f2" cx="362.2" cy="211.5" r="4"/>
<circle class="f2" cx="528.8" cy="165.6" r="4"/>
<text class="tb tc" x="450" y="248">không lồi: có dây cung nằm dưới</text>
<text class="ts tc" x="362.2" y="229.5">min toàn cục</text>
<text class="ts tc" x="528.8" y="183.6">min cục bộ</text>
</svg>
<figcaption>Hình 1. Trái: một hàm lồi và một dây cung của nó. Phải: một hàm không lồi có một cực tiểu toàn cục và một cực tiểu cục bộ, cùng dây cung nối hai điểm đó.</figcaption>
</figure>

## Tập lồi và hàm lồi {#convex-sets-and-convex-functions}

Trước hết ta cần một cách viết cho "một điểm nằm giữa $$x$$ và $$y$$". Đó là $$\lambda x + (1 - \lambda) y$$ với một số $$\lambda$$ (lambda) từ 0 đến 1. Với $$\lambda = 1$$ nó là $$x$$, với $$\lambda = 0$$ nó là $$y$$, và với $$\lambda = \tfrac12$$ nó là trung điểm.

Một tập $$C$$ là **lồi** nếu đoạn thẳng nối hai điểm bất kỳ của nó vẫn nằm trọn trong nó: với $$x, y \in C$$ và $$0 \le \lambda \le 1$$, điểm $$\lambda x + (1 - \lambda) y$$ thuộc $$C$$. Một hình tròn đặc là lồi. Toàn bộ phần nằm về một phía của một đường thẳng hay mặt phẳng, gọi là **nửa không gian** $$\{x : a^\top x \le b\}$$, cũng lồi, và tập mọi vector xác suất (các thành phần không âm có tổng bằng 1) cũng vậy. Hình vành khăn không lồi, vì đoạn thẳng nối hai điểm đối diện đi qua cái lỗ. Nếu một điểm phải nằm trong nhiều tập lồi cùng lúc, các điểm được phép lại tạo thành một tập lồi. Vì vậy một tập được mô tả bởi nhiều bất đẳng thức tuyến tính, mỗi bất đẳng thức là một nửa không gian, là tập lồi. Tập các điểm được phép trong các [[Constrained Optimization and Lagrange Multipliers|bài toán có ràng buộc]] thường thuộc loại này.

Một hàm $$f$$ (xác định trên một tập lồi, để nó có giá trị ở mọi chỗ giữa hai điểm) là **lồi** nếu không dây cung nào xuống dưới đồ thị:

$$
f\big(\lambda x + (1 - \lambda) y\big) \le \lambda f(x) + (1 - \lambda) f(y) \qquad \text{for all } x, y \text{ and } 0 \le \lambda \le 1 .
$$

Vế trái là giá trị của hàm tại một điểm nằm giữa $$x$$ và $$y$$; vế phải là độ cao của dây cung tại cùng điểm đó. Với $$f(x) = x^2$$, lấy hai điểm 0 và 2 và $$\lambda = \tfrac12$$. Trung điểm là 1, tại đó hàm có giá trị $$f(1) = 1$$. Dây cung nối hai độ cao $$f(0) = 0$$ và $$f(2) = 4$$, nên ở chính giữa nó có độ cao $$(0 + 4)/2 = 2$$, cao hơn.

Hàm là **lồi chặt** (strictly convex) nếu dây cung thật sự nằm trên đồ thị ở mọi chỗ giữa hai đầu mút của nó ($$<$$ thay cho $$\le$$ với $$x \neq y$$ và $$0 < \lambda < 1$$). Khi đó đồ thị không có đoạn thẳng nào: $$x^2$$ lồi chặt, còn $$\lvert x \rvert$$ lồi nhưng không lồi chặt. Hàm $$f$$ là **lõm** (concave) nếu $$-f$$ lồi, giống một ngọn đồi thay vì một thung lũng. Tìm đỉnh của một hàm lõm cũng chính là bài toán tìm đáy của một hàm lồi.

Định nghĩa dùng hai điểm với trọng số $$\lambda$$ và $$1 - \lambda$$. Điều tương tự cũng đúng với nhiều điểm có trọng số là các xác suất, và khi đó gọi là **bất đẳng thức Jensen**: $$f(\mathbb{E}[X]) \le \mathbb{E}[f(X)]$$ với $$f$$ lồi. Trong ví dụ trên, cho $$X$$ bằng 0 hoặc 2, mỗi giá trị với xác suất $$\tfrac12$$. Bình phương của trung bình là 1, còn trung bình của các bình phương là 2. Bất đẳng thức này đã được dùng để chứng minh KL divergence không bao giờ âm ([[Cross-Entropy and KL Divergence]]).

## Ba cách kiểm tra tương đương {#three-equivalent-tests}

Cách kiểm tra thứ nhất chính là định nghĩa. Nhưng kiểm tra mọi dây cung thì rất mất công. Với các hàm có đạo hàm, có hai cách khác cho cùng câu trả lời mà dễ hơn.

### Điều kiện bậc nhất {#the-first-order-condition}

Hãy vẽ một tiếp tuyến của đường cong lồi tại một điểm bất kỳ. Đường cong không bao giờ xuống thấp hơn tiếp tuyến đó. Với $$f(x) = x^2$$ tại $$x = 1$$, độ dốc là 2, nên tiếp tuyến có độ cao $$1 + 2(y - 1) = 2y - 1$$ tại $$y$$. Tại $$y = 3$$, tiếp tuyến ở độ cao 5 còn đường cong ở độ cao 9. Tại $$y$$ bất kỳ, khoảng chênh là $$y^2 - (2y - 1) = (y - 1)^2$$, một bình phương, nên không bao giờ âm.

Khi có nhiều đầu vào, gradient $$\nabla f(x)$$ thay cho độ dốc, và mặt phẳng tiếp xúc thay cho tiếp tuyến. Một hàm có gradient ở mọi nơi là lồi khi và chỉ khi không mặt phẳng tiếp xúc nào vượt lên trên đồ thị:

$$
f(y) \ge f(x) + \nabla f(x)^\top (y - x) \qquad \text{for all } x, y .
$$

**Vì sao định nghĩa suy ra được điều này.** Viết lại bất đẳng thức dây cung với $$t = 1 - \lambda$$ thành $$f(x + t(y - x)) \le f(x) + t\,\big(f(y) - f(x)\big)$$. Chuyển $$f(x)$$ sang vế trái và chia cho $$t > 0$$:

$$
\frac{f\big(x + t(y - x)\big) - f(x)}{t} \le f(y) - f(x) .
$$

Vế trái là độ dốc trung bình của $$f$$ trên một đoạn đi ngắn từ $$x$$ về phía $$y$$. Khi $$t \to 0$$, nó trở thành độ dốc tại $$x$$ theo hướng đó, $$\nabla f(x)^\top (y - x)$$. Chuyển $$f(x)$$ về lại vế kia, ta được bất đẳng thức tiếp tuyến.

Dạng này được dùng trong hầu hết các chứng minh về hàm lồi. Mặt phẳng tiếp xúc là xấp xỉ tuyến tính tốt nhất gần $$x$$ ([[Taylor Series]]), và nó được tính chỉ từ giá trị và gradient tại một điểm. Với một hàm bất kỳ, nó không nói gì về những chỗ ở xa. Với một hàm lồi, nó cho một giá trị mà $$f$$ không bao giờ xuống thấp hơn, ở bất cứ đâu (một **cận dưới toàn cục**).

### Điều kiện bậc hai {#the-second-order-condition}

Với một đầu vào, đạo hàm bậc hai $$f''(x)$$ cho biết độ dốc thay đổi ra sao. Nếu $$f''(x) \ge 0$$ ở mọi nơi, độ dốc không bao giờ giảm khi đi từ trái sang phải, đường cong chỉ uốn lên, và $$f$$ lồi. Với $$x^2$$, nó bằng 2 ở mọi nơi. Với nhiều đầu vào, các đạo hàm bậc hai tạo thành một ma trận, [[Hessian]] $$\nabla^2 f(x)$$, và đường cong không được uốn xuống theo bất kỳ hướng $$\mathbf{h}$$ nào. Một hàm có đạo hàm bậc hai là lồi khi và chỉ khi Hessian của nó **nửa xác định dương** (positive semidefinite) ở mọi nơi, nghĩa là

$$
\mathbf{h}^\top \nabla^2 f(x)\, \mathbf{h} \ge 0 \qquad \text{for all } x \text{ and all directions } \mathbf{h}.
$$

Số $$\mathbf{h}^\top \nabla^2 f\, \mathbf{h}$$ là đạo hàm bậc hai của $$f$$ dọc theo đường thẳng đi qua $$x$$ theo hướng $$\mathbf{h}$$. Vậy điều kiện này nói rằng $$f$$ lồi dọc theo mọi đường thẳng, mà dây cung nào cũng nằm trên một đường thẳng nào đó. Một điều kiện tương đương là mọi [[Eigenvalues|trị riêng]] của $$\nabla^2 f(x)$$ đều $$\ge 0$$.

Dưới đây là phép kiểm tra trên hai hàm từ các bài trước:

- **Softplus**, $$f(z) = \log(1 + e^z)$$. Đây là loss của [[Logistic Regression]] cho một mẫu có nhãn 0 và điểm số $$z$$. Đạo hàm của nó là sigmoid, $$f'(z) = \sigma(z)$$, và đạo hàm của sigmoid là $$f''(z) = \sigma(z)(1 - \sigma(z))$$. Cả hai thừa số đều nằm giữa 0 và 1, nên tích dương, và softplus lồi.
- **Log-sum-exp**, $$f(z) = \log \sum_k e^{z_k}$$, logarit của mẫu số trong [[Softmax]]. Hessian của nó là $$\operatorname{diag}(p) - p\,p^\top$$, trong đó $$p = \operatorname{softmax}(z)$$ là vector xác suất và $$\operatorname{diag}(p)$$ là ma trận có $$p$$ trên đường chéo và 0 ở những chỗ khác. Với mọi $$\mathbf{h}$$,

$$
\mathbf{h}^\top \big(\operatorname{diag}(p) - p\,p^\top\big) \mathbf{h} = \sum_k p_k h_k^2 - \Big(\sum_k p_k h_k\Big)^2 .
$$

Đây là một phương sai. Rút ngẫu nhiên một chỉ số $$K$$, với $$K = k$$ có xác suất $$p_k$$, rồi xét số $$h_K$$. Tổng thứ nhất là trung bình của bình phương của nó, và phần thứ hai là bình phương của trung bình của nó. Phương sai luôn $$\ge 0$$, nên log-sum-exp là hàm lồi.

## Vì sao mọi cực tiểu cục bộ đều là toàn cục {#why-every-local-minimum-is-global}

Giả sử $$x$$ là một cực tiểu cục bộ của hàm lồi $$f$$, và giả sử có một điểm $$y$$ ở xa thấp hơn, $$f(y) < f(x)$$. Ta sẽ chỉ ra rằng điều này không thể xảy ra. Hãy đi từ $$x$$ về phía $$y$$. Dây cung đi xuống suốt từ $$f(x)$$ đến $$f(y)$$, và đồ thị không nằm trên dây cung. Vậy tại mọi điểm $$\lambda x + (1 - \lambda) y$$ với $$0 \le \lambda < 1$$,

$$
f\big(\lambda x + (1 - \lambda) y\big) \le \lambda f(x) + (1 - \lambda) f(y) < f(x) .
$$

Với $$\lambda$$ gần 1, chẳng hạn 0.999, một điểm như vậy rất gần $$x$$ mà vẫn thấp hơn $$x$$. Nhưng một cực tiểu cục bộ thì thấp hơn hoặc bằng mọi điểm ở gần nó. Vậy $$x$$ không thể là cực tiểu cục bộ, và không thể có điểm $$y$$ nào thấp hơn.

Cách kiểm tra bằng tiếp tuyến cho thêm một điều hữu ích. Nếu $$\nabla f(x) = 0$$, bất đẳng thức tiếp tuyến trở thành $$f(y) \ge f(x)$$ với mọi $$y$$. Vậy với một hàm lồi, **một điểm có gradient bằng 0 là một cực tiểu toàn cục**. Với các hàm khác, nó cũng có thể là một cực tiểu cục bộ, một cực đại hoặc không phải cả hai.

Từ đó suy ra thêm hai điều:

- Nếu hai điểm cùng có giá trị thấp nhất, dây cung giữa chúng nằm ngang, và đồ thị không thể nằm trên nó mà cũng không thể nằm dưới giá trị thấp nhất. Vậy mọi điểm ở giữa cũng có giá trị thấp nhất. Do đó các điểm thấp nhất hoặc là một điểm duy nhất, hoặc là một vùng phẳng liền mạch, không bao giờ là hai thung lũng tách rời. (Một hàm lồi cũng có thể không có điểm thấp nhất: $$e^x$$ cứ giảm mãi về 0 mà không bao giờ chạm tới.)
- Một hàm lồi chặt có nhiều nhất một điểm thấp nhất, vì nếu có hai điểm thì giá trị của hàm tại trung điểm sẽ phải thấp hơn giá trị thấp nhất.

## Gradient descent hội tụ nhanh đến đâu {#how-fast-gradient-descent-converges}

Với một loss lồi, gradient descent với bước đủ nhỏ tiến gần tới giá trị thấp nhất. Nhanh đến đâu thì tùy vào **độ cong** (đạo hàm bậc hai) khác nhau bao nhiêu giữa các hướng. Gọi $$\theta_t$$ là các tham số sau $$t$$ bước. Một bước của gradient descent là $$\theta_{t+1} = \theta_t - \eta\,\nabla L(\theta_t)$$. Nó đi ngược hướng gradient, và **learning rate** $$\eta$$ (eta) quyết định độ lớn của bước.

**Một ví dụ.** Lấy cái bát $$L(x, y) = \tfrac12(x^2 + 10y^2)$$. Đạo hàm bậc hai của nó là 1 theo $$x$$ và 10 theo $$y$$, và điểm thấp nhất của nó là $$(0, 0)$$. Gradient của nó là $$(x, 10y)$$. Một bước biến $$x$$ thành $$x - \eta x$$ và $$y$$ thành $$y - 10\eta y$$, nên nó nhân $$x$$ với $$1 - \eta$$ và $$y$$ với $$1 - 10\eta$$.

1. Hướng dốc $$y$$ cần learning rate nhỏ. Nếu $$\eta$$ lớn hơn $$2/10$$, hệ số $$1 - 10\eta$$ nhỏ hơn −1, và $$y$$ lớn lên sau mỗi bước. Với $$\eta = 1/10$$, hệ số bằng 0, và $$y$$ về 0 sau một bước.
2. Hướng thoải $$x$$ phải dùng cùng $$\eta$$ đó. Với $$\eta = 1/10$$, hệ số của nó là 0.9, nên sau 10 bước $$x$$ vẫn còn $$0.9^{10} = 0.35$$ giá trị ban đầu.

Tỉ số giữa hai độ cong, ở đây là 10, càng lớn thì hướng thoải càng mất nhiều thời gian.

**Tổng quát.** Giả sử theo mọi hướng và tại mọi điểm, độ cong ít nhất là $$\mu > 0$$ (mu) và nhiều nhất là $$\beta$$ (beta). Nói cách khác, mọi trị riêng của Hessian nằm giữa hai số này. Giới hạn trên gọi là **tính $$\beta$$-trơn** (smoothness), và giới hạn dưới gọi là **tính $$\mu$$-lồi mạnh** (strong convexity). Tỉ số $$\kappa = \beta/\mu$$ (kappa) của chúng là **số điều kiện** (condition number). Trong ví dụ, $$\mu = 1$$, $$\beta = 10$$ và $$\kappa = 10$$.

Gọi $$L^\ast$$ là giá trị thấp nhất của loss. Có hai điều kết hợp với nhau. Mỗi bước làm loss giảm một lượng tăng theo bình phương độ dài của gradient. Và tính lồi mạnh buộc gradient phải dài mỗi khi loss còn cao hơn nhiều so với $$L^\ast$$. Với learning rate $$\eta = 1/\beta$$, ta được

$$
L(\theta_{t+1}) - L^\ast \le \Big(1 - \frac{\mu}{\beta}\Big) \big(L(\theta_t) - L^\ast\big) = \Big(1 - \frac{1}{\kappa}\Big) \big(L(\theta_t) - L^\ast\big) .
$$

<details class="nb-more" markdown="1">
<summary markdown="span">Hệ số này từ đâu ra, qua ba bước</summary>

**Bước 1: mỗi bước đều có tiến triển.** Vì độ cong nhiều nhất là $$\beta$$, loss nằm dưới một cái bát hình parabol có độ cong $$\beta$$ tiếp xúc với nó tại $$\theta_t$$. Bước đi với $$\eta = 1/\beta$$ tới đúng điểm thấp nhất của cái bát này, thấp hơn điểm xuất phát $$\lVert \nabla L(\theta_t) \rVert^2 / (2\beta)$$. Tại đó loss ít nhất cũng thấp như vậy. (Bài tiếp theo suy ra điều này, dưới tên bổ đề giảm dần.)

$$
L(\theta_{t+1}) \le L(\theta_t) - \frac{1}{2\beta}\, \lVert \nabla L(\theta_t) \rVert^2 .
$$

**Bước 2: khoảng cách lớn buộc gradient phải lớn.** Vì độ cong ít nhất là $$\mu$$, loss cũng nằm trên một cái bát có độ cong $$\mu$$ tiếp xúc với nó tại một điểm $$\theta$$. Với $$g = \nabla L(\theta)$$, điều sau đúng với mọi điểm $$\theta'$$ khác:

$$
L(\theta') \ge L(\theta) + g^\top (\theta' - \theta) + \frac{\mu}{2}\, \lVert \theta' - \theta \rVert^2 .
$$

Vế phải nhỏ nhất tại $$\theta' = \theta - g/\mu$$, khi đó nó bằng $$L(\theta) - \lVert g \rVert^2 / (2\mu)$$. Vế trái luôn ít nhất bằng giá trị cực tiểu $$L^\ast$$ với mọi $$\theta'$$, nên

$$
L^\ast \ge L(\theta) - \frac{\lVert g \rVert^2}{2\mu} \quad \Rightarrow \quad \lVert g \rVert^2 \ge 2\mu\, \big(L(\theta) - L^\ast\big) .
$$

**Bước 3: kết hợp lại.** Thay bước 2 vào bước 1 rồi trừ $$L^\ast$$ ở cả hai vế. Kết quả chính là giới hạn ở trên.

</details>

Vậy mỗi bước nhân khoảng cách $$L(\theta_t) - L^\ast$$ với nhiều nhất $$1 - 1/\kappa$$. Điều này gọi là **hội tụ tuyến tính**, vì khoảng cách trở thành một đường thẳng khi vẽ logarit của nó theo số bước.

Với $$\kappa = 10$$, hệ số là $$0.9$$. Để khoảng cách nhỏ đi một triệu lần, ta cần $$0.9^T \le 10^{-6}$$, điều này đạt được sau $$\ln(10^6)/(-\ln 0.9) \approx 131$$ bước. Với $$\kappa = 1000$$, hệ số là 0.999, và cùng công thức đó cho khoảng 13,800 bước. Đây là các giới hạn trên. Trong cái bát của ví dụ, $$x$$ co lại theo hệ số 0.9 mỗi bước và loss chứa $$x^2$$, nên khoảng cách co lại theo $$0.9^2$$, và chỉ cần một nửa số bước. (Hình 2 trong [[Gradient Descent]] đo điều này.)

Số lượng tham số không xuất hiện trong giới hạn này, chỉ có số điều kiện. $$\kappa$$ lớn nghĩa là một thung lũng dài và hẹp, và ở đó gradient descent chậm. Có hai cách khắc phục ở các phần sau. [[Momentum and Adam|Momentum]] ghi nhớ các bước trước đó, và trên các loss hình cái bát, số bước khi đó tăng theo $$\sqrt\kappa$$ thay vì $$\kappa$$. **Preconditioning** (tiền điều kiện) dùng độ lớn bước khác nhau cho mỗi hướng, để thung lũng trở nên tròn hơn.

Nếu một số hướng hoàn toàn phẳng ($$\mu = 0$$), gradient descent trên một loss lồi vẫn tiến gần tới giá trị thấp nhất, miễn là có một điểm thấp nhất $$\theta^\ast$$, nhưng chậm hơn. Sau $$T$$ bước với $$\eta = 1/\beta$$, điều được bảo đảm là $$L(\theta_T) - L^\ast \le \beta\, \lVert \theta_0 - \theta^\ast \rVert^2 / (2T)$$. Muốn giới hạn này giảm một nửa, $$T$$ phải gấp đôi, nên mỗi lần giảm một nửa tiếp theo tốn số bước gấp đôi lần trước.

## Những hàm loss nào trong ML là lồi {#which-ml-losses-are-convex}

Ta không cần tính Hessian cho từng loss. Ba quy tắc sau tạo ra các hàm lồi mới từ những hàm lồi đã biết:

- **Tổng không âm**: nếu $$f$$ và $$g$$ lồi và $$a, b \ge 0$$, thì $$af + bg$$ lồi. Loss huấn luyện là trung bình của loss trên từng mẫu, nên nó lồi nếu từng loss thành phần đều lồi.
- **Một hàm tuyến tính ở bên trong**: nếu $$f$$ lồi thì $$f(A\theta + b)$$ là một hàm lồi của $$\theta$$, với mọi ma trận $$A$$ và vector $$b$$. (Một hàm có dạng $$A\theta + b$$ gọi là **affine**.) Khi $$\theta$$ di chuyển theo một đường thẳng thì $$A\theta + b$$ cũng vậy, nên một dây cung của hàm mới là một dây cung của $$f$$.
- **Giá trị lớn nhất của hai hàm**: nếu $$f$$ và $$g$$ lồi thì hàm lấy giá trị lớn hơn trong hai giá trị tại mỗi điểm, $$\max(f, g)$$, cũng lồi. Dây cung của nó không thấp hơn dây cung của $$f$$ lẫn của $$g$$, nên không thấp hơn đồ thị nào trong hai đồ thị.

Với các quy tắc này, mỗi mô hình ở các bài trước chỉ cần một dòng. Trong mọi trường hợp, mô hình tính một điểm số **tuyến tính theo tham số**, và loss là một hàm lồi của điểm số đó. Trong bảng, $$x$$ và $$y$$ là đầu vào và giá trị mục tiêu của một mẫu, tức những con số cố định, còn $$w$$ hoặc $$W$$ chứa các tham số. Với logistic regression và SVM, nhãn $$y$$ là +1 hoặc −1. Với softmax, $$y$$ là số thứ tự của lớp đúng, nên $$z_y$$ là điểm số của nó.

| mô hình | loss trên mỗi mẫu | vì sao lồi |
|---|---|---|
| [[Linear Regression]] | $$(y - w^\top x)^2$$ | bình phương (lồi) của một hàm affine theo $$w$$ |
| [[Logistic Regression]] | $$\log(1 + e^{-y\, w^\top x})$$ | softplus (lồi) của một hàm affine |
| [[Softmax]] regression | $$-z_y + \log \sum_k e^{z_k}$$, $$z = Wx$$ | log-sum-exp (lồi) cộng một số hạng tuyến tính |
| [[Support Vector Machines]] | $$\max(0,\ 1 - y\, w^\top x)$$ | cực đại của hai hàm affine |
| [[Regularization|Chính quy hóa]] L2 hoặc L1 | $$\lambda \lVert w \rVert_2^2$$ hoặc $$\lambda \lVert w \rVert_1$$ | chuẩn (norm) là hàm lồi |

Một loss lồi không phải lúc nào cũng có đúng một nghiệm tốt nhất. Có thể có nhiều. Chẳng hạn, nếu dữ liệu của một bài toán linear regression ghi cùng một chiều dài hai lần, một lần theo mét và một lần theo xentimét, thì có nhiều cặp trọng số cho cùng các dự đoán, và chúng tạo thành một đường thẳng gồm các nghiệm tốt ngang nhau. Nói theo Hessian: với tổng bình phương sai số, nó là $$2X^\top X$$, trong đó $$X$$ là ma trận có mỗi hàng là một mẫu. Các trị riêng của nó không bao giờ âm. Chúng đều dương chỉ khi không cột đặc trưng nào là tổ hợp của các cột khác ([[Span, Basis and Rank]]), và khi đó nghiệm là duy nhất. Thêm khoản phạt L2 $$\lambda \lVert w \rVert_2^2$$ sẽ cộng $$2\lambda$$ vào mọi trị riêng. Khi đó mọi độ cong ít nhất là $$2\lambda$$, loss lồi mạnh, và có đúng một nghiệm tốt nhất.

Cũng có thể không có nghiệm nào. Nếu một đường thẳng tách hai lớp hoàn hảo, loss của logistic regression không có khoản phạt cứ giảm mãi về 0 khi các trọng số lớn lên, và không có bộ trọng số hữu hạn nào là tốt nhất.

Tính lồi cũng có ích ngay trong deep learning. Giả sử ta lấy một mạng nơ-ron đã huấn luyện xong, giữ cố định các trọng số của nó (**đóng băng**, frozen), dùng đầu ra của nó làm đặc trưng, và chỉ huấn luyện một mô hình linear regression hay logistic regression ở trên. Cách này gọi là **linear probe**, dùng để kiểm tra xem các đặc trưng chứa bao nhiêu thông tin. Vì các đặc trưng giờ là những con số cố định, loss là hàm lồi của các trọng số mới. Mọi cực tiểu đều là toàn cục, và với khoản phạt L2 thì chỉ có một cực tiểu, nên kết quả không phụ thuộc vào điểm xuất phát.

## Mạng nơ-ron không lồi {#neural-networks-are-not-convex}

Một mạng nơ-ron đưa đầu vào đi qua nhiều lớp, và mỗi lớp nhân với các trọng số riêng của nó. Ngay trường hợp nhỏ nhất cũng không lồi. Lấy hai trọng số nối tiếp nhau: đầu vào $$x$$ được nhân với $$w_1$$, rồi kết quả được nhân với $$w_2$$, nên dự đoán là $$w_1 w_2 x$$. Huấn luyện nó trên một mẫu duy nhất có $$x = 1$$ và $$y = 1$$, dùng loss bình phương:

$$
L(w_1, w_2) = (w_1 w_2 - 1)^2 .
$$

Cả $$(1, 1)$$ và $$(-1, -1)$$ đều cho tích bằng 1, nên loss bằng 0. Trung điểm $$(0, 0)$$ của chúng cho loss $$(0 - 1)^2 = 1$$, cao hơn dây cung giữa chúng, vốn có độ cao 0. Vậy $$L$$ không lồi.

Điểm $$(0, 0)$$ rất đáng chú ý. Gradient của nó, $$\big(2(w_1 w_2 - 1)\,w_2,\ 2(w_1 w_2 - 1)\,w_1\big)$$, bằng 0 tại đó, nhưng nó không phải là cực tiểu. Nếu cả hai trọng số tăng lên 0.1, loss giảm xuống $$(0.01 - 1)^2 = 0.980$$. Nếu một trọng số thành 0.1 và trọng số kia thành −0.1, loss tăng lên $$(-0.01 - 1)^2 = 1.020$$. Một điểm như vậy, thấp hơn theo một số hướng và cao hơn theo các hướng khác, là một **điểm yên ngựa** (saddle point). Trong Hessian, điều này thể hiện ở các trị riêng có cả hai dấu: ở đây nó là $$\begin{bmatrix} 0 & -2 \\ -2 & 0 \end{bmatrix}$$, với các trị riêng $$+2$$ và $$-2$$.

Mạng thực tế có cùng những tính chất này với nhiều trọng số hơn rất nhiều.

- **Các bản sao ngang nhau của mỗi nghiệm.** Lấy một lớp của một [[Neural Networks|mạng nơ-ron]] và đổi chỗ hai đơn vị (nơ-ron) của nó cùng với toàn bộ trọng số đi vào và đi ra của chúng. Mạng vẫn tính cùng một hàm, nhưng bộ trọng số là một điểm khác. Một lớp có $$n$$ đơn vị có thể sắp thứ tự theo $$n!$$ cách, nên chỉ 10 đơn vị đã cho $$10! = 3{,}628{,}800$$ bản sao của một nghiệm. Nếu loss lồi, trung bình của hai bản sao sẽ tốt ngang chúng. Trong thực tế, một trung bình như vậy trộn lẫn những đơn vị không liên quan và thường cho ra một mạng tệ.
- **Điểm yên ngựa.** Những điểm có gradient bằng 0 và một số trị riêng của Hessian âm rất phổ biến, chủ yếu ở nơi loss còn cao.
- **Tích của các trọng số.** Mỗi lớp nhân kết quả của lớp trước, nên đầu ra chứa các tích như $$w_1 w_2$$ ở trên, và đầu ra không còn tuyến tính theo tham số. Quy tắc dùng cho bảng ở trên không áp dụng được.

## Vì sao gradient descent vẫn chạy tốt {#why-gradient-descent-works-anyway}

Vậy không bảo đảm nào ở trên đúng với mạng nơ-ron. Thế nhưng chúng vẫn được huấn luyện hằng ngày bằng [[Stochastic Gradient Descent]] (SGD), tức gradient descent với gradient được ước lượng từ vài mẫu mỗi lần. Vì sao cách này hiệu quả thì chưa được hiểu hết, nhưng đã có vài câu trả lời từng phần với bằng chứng khá vững.

- **Điểm yên ngựa không giữ được optimizer (thuật toán tối ưu, ở đây là SGD).** Tại một điểm yên ngựa, có hướng nào đó dẫn xuống. Chỉ cần một cú đẩy rất nhỏ theo hướng đó, gradient descent sẽ đi ra ngày càng xa. Điểm xuất phát ngẫu nhiên và nhiễu của SGD tạo ra cú đẩy như vậy. Vì thế trong thực tế, quá trình huấn luyện không dừng lại ở một điểm yên ngựa có hướng cong xuống, nhưng nó có thể chậm đi khi ở gần đó.
- **Cực tiểu cục bộ tồi có vẻ hiếm ở mạng lớn.** Người ta đã thí nghiệm với những mạng có nhiều tham số hơn mức cần để khớp dữ liệu huấn luyện (mạng **quá tham số hóa**, over-parameterized). Các lần chạy SGD lặp lại kết thúc với loss huấn luyện thấp tương đương nhau. Các nghiệm khác nhau thường nối được với nhau bằng một con đường mà loss luôn thấp. Vậy các nghiệm tốt có vẻ tạo thành những vùng lớn liền mạch chứ không phải những cái hố tách biệt.
- **Gần một cực tiểu, loss trông như lồi.** Quanh một cực tiểu, loss xấp xỉ một cái bát, không có độ cong âm ([[Taylor Series]]). Vì vậy phân tích tốc độ ở trên mô tả gần đúng giai đoạn cuối của quá trình huấn luyện, dù không mô tả được giai đoạn đầu.
- **Không cần đến loss huấn luyện thấp nhất.** Điều đáng kể là lỗi trên dữ liệu mới ([[Overfitting and Generalization]]). Nhiều cực tiểu khớp được dữ liệu huấn luyện, và chúng có thể khác nhau về lỗi này. Optimizer đến được cực tiểu nào thì tùy vào learning rate, vào số mẫu dùng cho mỗi bước, và vào cấu trúc của mạng.

Sự chậm lại gần điểm yên ngựa dễ thấy trên một ví dụ hai chiều (Hình 2).

<figure class="nb-fig">
<img src="/assets/img/notebook/convexity-optimizers-saddle-point.png" alt="Một mặt yên ngựa 3 chiều, cong lên theo một trục ngang và cong xuống theo trục kia, có vẽ đường đi của các optimizer trên đó. Chú thích: SGD (đỏ), Momentum (xanh lá), NAG (đỏ tươi), Adagrad (xanh dương), Adadelta (vàng), RMSprop (đen). Đường đỏ vẫn đứng ở điểm yên ngựa, đường xanh lá và đỏ tươi mới di chuyển một chút, đường xanh dương và đen chạy xuống phía sườn dốc xuống, còn đường vàng đã ra khỏi phần mặt được vẽ." width="480" loading="lazy">
<figcaption>Hình 2. Sáu optimizer xuất phát gần điểm yên ngựa của một mặt cong lên theo một hướng và cong xuống theo hướng kia, chụp lại giữa chừng quá trình chạy. Gradient descent thông thường (đỏ, ghi là SGD) gần như không nhúc nhích, vì gần điểm yên ngựa, gradient theo hướng đi xuống rất nhỏ. Năm optimizer còn lại là các biến thể của gradient descent, và phần lớn được giải thích trong bài Momentum and Adam. Momentum và biến thể NAG của nó (xanh lá, đỏ tươi) cộng dồn các bước trước và ở đây chỉ tăng tốc từ từ. Adagrad, RMSprop và Adadelta (xanh dương, đen, vàng) điều chỉnh độ lớn bước riêng cho từng tọa độ. Chúng phóng to bước đi theo hướng có gradient rất nhỏ và đi xuống phía đó.
<span class="nb-credit">Nguồn: Sebastian Ruder (2016), <a href="https://arxiv.org/abs/1609.04747">An overview of gradient descent optimization algorithms</a>, Hình 4b (khung hình từ hình động của Alec Radford).</span></figcaption>
</figure>

Trong thực tế, điều này có nghĩa như sau. Nếu một mô hình lồi cho kết quả kém, không phải vì optimizer đã dừng ở nhầm thung lũng. Hoặc nó chưa chạy đủ lâu, hoặc vấn đề nằm ở mô hình hay dữ liệu. Với một mạng nơ-ron, kết quả có thể phụ thuộc vào điểm xuất phát và vào các thiết lập của optimizer. Lý thuyết lồi vẫn giúp ta hiểu điều xảy ra trong vài bước: learning rate nào là quá lớn, vì sao thung lũng hẹp lại chậm, và vì sao các phương pháp trong [[Momentum and Adam]] giúp ích. Cách chọn trọng số ban đầu và cách xây dựng mạng cũng quan trọng; các chương sau sẽ nói về cả hai.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Hàm $$f(x, y) = x^2 + 3xy + y^2$$ có lồi không?</summary>

Không. Các đạo hàm bậc hai của nó tạo thành Hessian $$\begin{bmatrix} 2 & 3 \\ 3 & 2 \end{bmatrix}$$, có các trị riêng $$2 \pm 3$$, tức $$5$$ và $$-1$$. Một trong hai là số âm. Vector riêng của nó là $$(1, -1)$$, và theo hướng này hàm cong xuống: $$f(t, -t) = t^2 - 3t^2 + t^2 = -t^2$$. Nếu chỉ đi theo $$x$$ hoặc chỉ theo $$y$$ thì hàm cong lên (các số 2 trên đường chéo), nhưng như vậy chưa đủ; không hướng nào được cong xuống.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Chạy gradient descent với $$\eta = 1/\beta$$ trên một loss lồi mạnh có số điều kiện $$\kappa = 100$$: bao nhiêu bước là đủ để khoảng cách tới giá trị tối ưu giảm đi $$10^4$$ lần?</summary>

Mỗi bước nhân khoảng cách với nhiều nhất $$1 - 1/\kappa = 0.99$$. Mức giảm này chắc chắn đạt được khi $$0.99^T \le 10^{-4}$$, tức là sau $$T \ge \ln(10^4)/(-\ln 0.99) \approx 9.21/0.01005 \approx 917$$ bước. Có thể nhanh hơn: trên một loss hình cái bát (bậc hai), mỗi bước khoảng cách co lại ít nhất theo bình phương của hệ số này, nên chỉ cần nhiều nhất một nửa số bước.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"Bình phương tối thiểu là bài toán lồi, nên nó luôn có đúng một vector trọng số tốt nhất." Có đúng không?</summary>

Không. Tính lồi bảo đảm mọi cực tiểu đều là toàn cục, chứ không bảo đảm chỉ có một. Nếu một đặc trưng là tổ hợp của các đặc trưng khác, chẳng hạn cùng một chiều dài tính theo mét và theo xentimét, các vector trọng số khác nhau cho cùng các dự đoán. Khi đó $$X^\top X$$ có một trị riêng bằng 0, và các vector trọng số tốt nhất tạo thành cả một đường thẳng hay mặt phẳng. Khoản phạt L2 làm mọi trị riêng dương, và khi đó chỉ đúng một vector trọng số là tốt nhất.

</details>

## Tìm hiểu thêm {#learn-more}

- [EE364a Convex Optimization](https://web.stanford.edu/class/ee364a/) và [Boyd & Vandenberghe's book](https://web.stanford.edu/~boyd/cvxbook/): chương 2 (Convex sets) và chương 3 (Convex functions).
- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 7 (Continuous Optimization), mục 7.3 về tối ưu lồi.
- [Deep Learning book](https://www.deeplearningbook.org/): chương 8 (Optimization for Training Deep Models) về cực tiểu cục bộ, điểm yên ngựa và tính không lồi.
