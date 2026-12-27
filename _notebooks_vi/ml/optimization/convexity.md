---
title: Convexity
subtitle: "Tính lồi"
updated: 2026-12-27
order: 1
tags: [optimization]
aliases: [Convex]
---

> **Vì sao quan trọng?** Với một hàm loss lồi, mọi cực tiểu cục bộ đều là cực tiểu toàn cục, nên [[Gradient Descent]] chắc chắn tìm ra đáp án tốt nhất, với tốc độ có thể dự đoán trước. Linear regression, logistic regression và SVM là các bài toán lồi; mạng nơ-ron thì không. Hiểu sự khác biệt này giúp bạn biết những bảo đảm nào có thể tin cậy, và vì sao deep learning vẫn chạy tốt dù không có chúng.

**Cần biết trước:** [[Gradient Descent]] · [[Hessian]] · [[Eigenvalues]] · [[Linear Regression]] · [[Logistic Regression]]<br>**Đọc tiếp:** [[Neural Networks]] · [[Backpropagation]]
{: .nb-path}

## Một thung lũng hay nhiều thung lũng? {#one-valley-or-many}

Gradient descent chỉ nhìn thấy độ dốc tại chỗ nó đang đứng. Trên đường cong bên phải của Hình 1, nó có thể lăn vào thung lũng nông bên phải rồi dừng lại ở đó, mà không có tín hiệu cục bộ nào cho biết còn một thung lũng sâu hơn. Trên đường cong bên trái, điều đó không thể xảy ra: chỉ có một thung lũng, và dù bắt đầu từ đâu, cứ đi xuống dốc là sẽ tới nó.

Điều phân biệt hai trường hợp này nằm ở các dây cung. Chọn hai điểm bất kỳ trên đồ thị và nối chúng bằng một đoạn thẳng. Ở bên trái, đoạn thẳng luôn nằm phía trên đồ thị. Ở bên phải, đoạn thẳng nối hai điểm cực tiểu lại chui xuống dưới cái gò ở giữa chúng. Các hàm thuộc loại thứ nhất được gọi là **lồi** (convex), và chỉ riêng điều kiện hình học đó đã làm cho việc tối ưu trở nên dễ dàng.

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
<figcaption>Hình 1. Trái: một hàm lồi; dây cung nối hai điểm bất kỳ của đồ thị luôn nằm trên hoặc chạm đồ thị, và chỉ có một cực tiểu duy nhất. Phải: một hàm không lồi có một cực tiểu toàn cục và một cực tiểu cục bộ. Dây cung nối hai cực tiểu đi qua bên dưới cái gò ở giữa, vi phạm tính lồi. Gradient descent xuất phát ở bên phải cái gò sẽ kết thúc trong thung lũng kém hơn.</figcaption>
</figure>

## Tập lồi và hàm lồi {#convex-sets-and-convex-functions}

Một tập $$C$$ là **lồi** nếu đoạn thẳng nối hai điểm bất kỳ của nó vẫn nằm trọn trong nó: với $$x, y \in C$$ và $$0 \le \lambda \le 1$$, điểm $$\lambda x + (1 - \lambda) y$$ thuộc $$C$$. Hình cầu, nửa không gian $$\{x : a^\top x \le b\}$$, đơn hình xác suất và mọi không gian con đều lồi. Một hình vành khăn hay một hình lưỡi liềm thì không. Giao của các tập lồi là tập lồi, nên một tập được mô tả bởi nhiều ràng buộc bất đẳng thức tuyến tính là tập lồi: tập khả thi của các [[Constrained Optimization and Lagrange Multipliers|bài toán có ràng buộc]] thường là như vậy.

Một hàm $$f$$ (xác định trên một tập lồi) là **lồi** nếu mọi dây cung đều nằm phía trên đồ thị:

$$
f\big(\lambda x + (1 - \lambda) y\big) \le \lambda f(x) + (1 - \lambda) f(y) \qquad \text{for all } x, y \text{ and } 0 \le \lambda \le 1 .
$$

Vế trái là giá trị của hàm tại một điểm nằm giữa $$x$$ và $$y$$; vế phải là giá trị của dây cung tại cùng điểm đó. Hàm là **lồi chặt** (strictly convex) nếu bất đẳng thức là chặt với $$x \neq y$$ và $$0 < \lambda < 1$$ (không có đoạn nào phẳng). Hàm là **lõm** (concave) nếu $$-f$$ lồi; tìm cực đại của một hàm lõm cũng chính là bài toán tìm cực tiểu của một hàm lồi.

Áp dụng cho nhiều điểm có trọng số thay vì chỉ hai điểm, định nghĩa trở thành **bất đẳng thức Jensen**, $$f(\mathbb{E}[X]) \le \mathbb{E}[f(X)]$$ với $$f$$ lồi. Đó là bước chứng minh KL divergence không bao giờ âm ([[Cross-Entropy and KL Divergence]]) và cũng là bước then chốt để có evidence lower bound (ELBO, cận dưới của evidence) của [[Autoencoders and VAEs|VAE]].

## Ba cách kiểm tra tương đương {#three-equivalent-tests}

Kiểm tra trực tiếp từng dây cung khá bất tiện. Với hàm khả vi, có hai cách kiểm tra dễ hơn.

### Bậc nhất: tiếp tuyến nằm bên dưới {#first-order-tangents-lie-below}

Một hàm khả vi $$f$$ là lồi khi và chỉ khi mọi mặt phẳng tiếp xúc đều nằm dưới đồ thị:

$$
f(y) \ge f(x) + \nabla f(x)^\top (y - x) \qquad \text{for all } x, y .
$$

**Vì sao định nghĩa suy ra được điều này.** Viết lại bất đẳng thức dây cung với $$t = 1 - \lambda$$ thành $$f(x + t(y - x)) \le f(x) + t\,\big(f(y) - f(x)\big)$$. Chuyển $$f(x)$$ sang vế trái và chia cho $$t > 0$$:

$$
\frac{f\big(x + t(y - x)\big) - f(x)}{t} \le f(y) - f(x) .
$$

Khi $$t \to 0$$, vế trái trở thành đạo hàm theo hướng $$\nabla f(x)^\top (y - x)$$, và sắp xếp lại ta được bất đẳng thức tiếp tuyến.

Đây là dạng hữu ích nhất. Nó nói rằng xấp xỉ tuyến tính cục bộ ([[Taylor Series]]) là một **cận dưới toàn cục**: những gì gradient nhìn thấy tại một điểm cho ta một cận dưới được bảo đảm ở mọi nơi.

### Bậc hai: độ cong không bao giờ âm {#second-order-curvature-is-never-negative}

Một hàm khả vi hai lần $$f$$ là lồi khi và chỉ khi [[Hessian]] của nó nửa xác định dương ở mọi nơi:

$$
\mathbf{h}^\top \nabla^2 f(x)\, \mathbf{h} \ge 0 \qquad \text{for all } x \text{ and all directions } \mathbf{h},
$$

hay tương đương, mọi [[Eigenvalues|trị riêng]] của $$\nabla^2 f(x)$$ đều $$\ge 0$$. Trong một chiều, điều này là $$f''(x) \ge 0$$: độ dốc không bao giờ giảm. Ý tưởng là $$\mathbf{h}^\top \nabla^2 f\, \mathbf{h}$$ chính là đạo hàm bậc hai của $$f$$ dọc theo đường thẳng đi qua $$x$$ theo hướng $$\mathbf{h}$$, và một hàm là lồi khi và chỉ khi nó lồi dọc theo mọi đường thẳng.

Hai ví dụ kiểm tra:

- **Softplus** $$f(z) = \log(1 + e^z)$$, tức logistic loss viết theo lề (margin). $$f'(z) = \sigma(z)$$ và $$f''(z) = \sigma(z)(1 - \sigma(z)) > 0$$. Lồi.
- **Log-sum-exp** $$f(z) = \log \sum_k e^{z_k}$$, hằng số chuẩn hóa của [[Softmax]]. Hessian của nó là $$\operatorname{diag}(p) - p\,p^\top$$ với $$p = \operatorname{softmax}(z)$$. Với mọi $$\mathbf{h}$$,

$$
\mathbf{h}^\top \big(\operatorname{diag}(p) - p\,p^\top\big) \mathbf{h} = \sum_k p_k h_k^2 - \Big(\sum_k p_k h_k\Big)^2 ,
$$

đây chính là phương sai của $$h_K$$ khi chỉ số $$K$$ được rút ra theo phân phối $$p$$. Phương sai luôn $$\ge 0$$, nên log-sum-exp là hàm lồi.

## Vì sao mọi cực tiểu cục bộ đều là toàn cục {#why-every-local-minimum-is-global}

Giả sử $$x$$ là một cực tiểu cục bộ của hàm lồi $$f$$ nhưng có một điểm $$y$$ với $$f(y) < f(x)$$. Hãy đi từ $$x$$ về phía $$y$$. Theo bất đẳng thức dây cung, tại mọi điểm $$\lambda x + (1 - \lambda) y$$ với $$\lambda < 1$$,

$$
f\big(\lambda x + (1 - \lambda) y\big) \le \lambda f(x) + (1 - \lambda) f(y) < f(x) .
$$

Có những điểm gần $$x$$ tùy ý (lấy $$\lambda$$ gần 1) mà giá trị thấp hơn hẳn, nên $$x$$ không thể là cực tiểu cục bộ. Mâu thuẫn. Dùng cách kiểm tra bậc nhất thì còn ngắn hơn: nếu $$\nabla f(x) = 0$$, bất đẳng thức tiếp tuyến trở thành $$f(y) \ge f(x)$$ với mọi $$y$$. **Gradient bằng 0 là đủ để khẳng định đã đạt cực tiểu toàn cục.**

Thêm hai hệ quả nữa. Tập các điểm cực tiểu là tập lồi (nếu hai điểm cùng tối ưu thì cả đoạn thẳng nối chúng cũng vậy), nên hoặc chỉ có một cực tiểu, hoặc có cả một vùng phẳng liền mạch gồm các cực tiểu, không bao giờ có những thung lũng tách rời cạnh tranh nhau. Và một hàm lồi chặt có nhiều nhất một điểm cực tiểu.

## Gradient descent hội tụ nhanh đến đâu {#how-fast-gradient-descent-converges}

Tính lồi cho biết gradient descent sẽ dừng ở đâu; hai con số nữa cho biết nó đến đó nhanh thế nào. Giả sử độ cong bị chặn cả hai phía: mọi trị riêng của Hessian nằm giữa $$\mu > 0$$ và $$\beta$$. Chặn trên gọi là **tính $$\beta$$-trơn** (smoothness; bài [[Gradient Descent]] dùng nó cho bổ đề giảm dần); chặn dưới gọi là **tính $$\mu$$-lồi mạnh** (strong convexity). Tỷ số $$\kappa = \beta/\mu$$ của chúng là **số điều kiện** (condition number).

Có hai điều kết hợp với nhau. Mỗi bước tiến được một đoạn tỉ lệ với bình phương gradient, và tính lồi mạnh buộc gradient phải lớn mỗi khi loss còn cao hơn nhiều so với cực tiểu $$L^\ast$$. Với learning rate $$\eta = 1/\beta$$, ta được

$$
L(\theta_{t+1}) - L^\ast \le \Big(1 - \frac{\mu}{\beta}\Big) \big(L(\theta_t) - L^\ast\big) = \Big(1 - \frac{1}{\kappa}\Big) \big(L(\theta_t) - L^\ast\big) .
$$

<details class="nb-more" markdown="1">
<summary markdown="span">Hệ số này từ đâu ra, qua ba bước</summary>

**Bước 1: mỗi bước đều có tiến triển.** Với learning rate $$\eta = 1/\beta$$, bổ đề giảm dần cho ta

$$
L(\theta_{t+1}) \le L(\theta_t) - \frac{1}{2\beta}\, \lVert \nabla L(\theta_t) \rVert^2 .
$$

**Bước 2: khoảng cách lớn buộc gradient phải lớn.** Lồi mạnh nghĩa là quanh bất kỳ điểm $$\theta$$ nào, loss luôn nằm trên một hàm bậc hai, với $$g = \nabla L(\theta)$$:

$$
L(\theta') \ge L(\theta) + g^\top (\theta' - \theta) + \frac{\mu}{2}\, \lVert \theta' - \theta \rVert^2 .
$$

Vế phải nhỏ nhất tại $$\theta' = \theta - g/\mu$$, khi đó nó bằng $$L(\theta) - \lVert g \rVert^2 / (2\mu)$$. Vế trái luôn ít nhất bằng giá trị cực tiểu $$L^\ast$$ với mọi $$\theta'$$, nên

$$
L^\ast \ge L(\theta) - \frac{\lVert g \rVert^2}{2\mu} \quad \Rightarrow \quad \lVert g \rVert^2 \ge 2\mu\, \big(L(\theta) - L^\ast\big) .
$$

**Bước 3: kết hợp lại.** Thay bước 2 vào bước 1 rồi trừ $$L^\ast$$ ở cả hai vế. Kết quả chính là cận ở trên.

</details>

Khoảng cách tới giá trị tối ưu co lại ít nhất theo một hệ số cố định sau mỗi bước: **hội tụ tuyến tính** (trông như đường thẳng trên đồ thị thang log). Với $$\kappa = 10$$, hệ số là $$0.9$$, và để giảm khoảng cách đi $$10^6$$ lần cần nhiều nhất $$\ln(10^6)/(-\ln 0.9) \approx 131$$ bước. Với $$\kappa = 1000$$ thì cần nhiều nhất khoảng 13,800 bước. (Trên một cái bát bậc hai, khoảng cách co lại theo bình phương của hệ số này, $$(1 - 1/\kappa)^2$$, nên chỉ cần một nửa số bước; Hình 2 trong [[Gradient Descent]] đo đúng tốc độ đó.) Chính số điều kiện, chứ không phải số chiều, quyết định chi phí; đó là lý do các thung lũng hẹp trong [[Gradient Descent]] lại chậm, và vì sao [[Momentum and Adam|momentum]] (cải thiện sự phụ thuộc thành $$\sqrt\kappa$$ trên hàm bậc hai) và preconditioning (tiền điều kiện) lại giúp ích.

Không có lồi mạnh ($$\mu = 0$$, cho phép có các hướng phẳng), gradient descent vẫn hội tụ, nhưng chỉ theo tốc độ $$L(\theta_T) - L^\ast \le \beta\, \lVert \theta_0 - \theta^\ast \rVert^2 / (2T)$$: muốn giảm khoảng cách đi một nửa thì phải gấp đôi số bước.

## Những hàm loss nào trong ML là lồi {#which-ml-losses-are-convex}

Thay vì mỗi lần lại đi kiểm tra Hessian, ta xây các hàm lồi từ vài quy tắc:

- **Tổng không âm**: nếu $$f$$ và $$g$$ lồi và $$a, b \ge 0$$, thì $$af + bg$$ lồi. Loss huấn luyện là trung bình của loss trên từng mẫu, nên nó lồi nếu từng loss thành phần đều lồi.
- **Ghép với một ánh xạ affine ở bên trong**: nếu $$f$$ lồi thì $$\theta \mapsto f(A\theta + b)$$ cũng lồi. Một đường thẳng theo $$\theta$$ biến thành một đường thẳng theo $$A\theta + b$$, nên các dây cung được bảo toàn.
- **Cực đại theo từng điểm**: $$\max(f, g)$$ của các hàm lồi là hàm lồi. Một dây cung nằm trên cả hai đồ thị thì cũng nằm trên đồ thị của hàm max.

Giờ thì mỗi mô hình cổ điển chỉ cần một dòng để kiểm tra. Khuôn mẫu chung: một hàm lồi của một đại lượng **tuyến tính theo tham số**.

| mô hình | loss trên mỗi mẫu | vì sao lồi |
|---|---|---|
| [[Linear Regression]] | $$(y - w^\top x)^2$$ | bình phương (lồi) của một hàm affine theo $$w$$ |
| [[Logistic Regression]] | $$\log(1 + e^{-y\, w^\top x})$$ | softplus (lồi) của một hàm affine |
| [[Softmax]] regression | $$-z_y + \log \sum_k e^{z_k}$$, $$z = Wx$$ | log-sum-exp (lồi) cộng một số hạng tuyến tính |
| [[Support Vector Machines]] | $$\max(0,\ 1 - y\, w^\top x)$$ | cực đại của hai hàm affine |
| [[Regularization|Chính quy hóa]] L2 hoặc L1 | $$\lambda \lVert w \rVert_2^2$$ hoặc $$\lambda \lVert w \rVert_1$$ | chuẩn là hàm lồi |

Lồi không đồng nghĩa với có cực tiểu duy nhất. Bình phương tối thiểu có Hessian $$2X^\top X$$, luôn nửa xác định dương, nhưng chỉ xác định dương (lồi chặt) khi các cột đặc trưng độc lập tuyến tính ([[Span, Basis and Rank]]). Khi các đặc trưng cộng tuyến, các điểm cực tiểu tạo thành một đường thẳng, đúng như tính lồi cho phép. Thêm số hạng phạt L2 sẽ cộng $$2\lambda$$ vào mọi trị riêng, làm bài toán trở thành lồi mạnh với $$\mu \ge 2\lambda$$. Tương tự, logistic regression trên dữ liệu tách được tuyến tính không hề có điểm cực tiểu: loss cứ giảm mãi khi $$\lVert w \rVert \to \infty$$.

Một hệ quả có ích cho deep learning: chỉ huấn luyện một lớp tuyến tính (hoặc một đầu logistic) trên các đặc trưng đã **đóng băng** (frozen) là một bài toán lồi. Vì lý do đó, linear probe, thường dùng để đánh giá các biểu diễn học bằng [[Contrastive Learning|self-supervised learning]], không có cực tiểu cục bộ xấu; thêm số hạng phạt L2 thì nghiệm tối ưu còn là duy nhất, nên kết quả tái lập được.

## Mạng nơ-ron không lồi {#neural-networks-are-not-convex}

Ngay "mạng" đơn giản nhất có thể đã phá vỡ tính lồi. Lấy hai trọng số nối tiếp nhau, dự đoán $$w_1 w_2 x$$, và khớp với một mẫu duy nhất $$x = 1$$, $$y = 1$$ bằng loss bình phương:

$$
L(w_1, w_2) = (w_1 w_2 - 1)^2 .
$$

Cả $$(1, 1)$$ và $$(-1, -1)$$ đều cho loss bằng 0. Trung điểm $$(0, 0)$$ của chúng cho loss bằng $$1$$, cao hơn giá trị 0 của dây cung, nên $$L$$ không lồi. Tại gốc tọa độ, gradient bằng 0 nhưng Hessian là $$\begin{bmatrix} 0 & -2 \\ -2 & 0 \end{bmatrix}$$, với các trị riêng $$+2$$ và $$-2$$: một **điểm yên ngựa** (saddle point). Các điểm cực tiểu tạo thành hyperbol $$w_1 w_2 = 1$$, không phải một tập lồi.

Mạng thực tế có đúng những đặc điểm này, nhưng ở quy mô khổng lồ.

- **Tính đối xứng.** Hoán đổi hai nơ-ron ẩn của một [[Neural Networks|MLP]] (đổi cả trọng số đi vào lẫn đi ra của chúng) thì hàm số không đổi. Một lớp có $$n$$ nơ-ron ẩn có $$n!$$ bản sao của mỗi cực tiểu. Lấy trung bình hai bản sao thường trộn lẫn những nơ-ron không liên quan và cho ra một mạng tệ, nên loss không thể lồi. Mạng ReLU còn có một kiểu đối xứng nữa: nhân trọng số đầu vào của một nơ-ron với $$c > 0$$ và trọng số đầu ra của nó với $$1/c$$.
- **Điểm yên ngựa.** Những điểm có gradient bằng 0 nhưng một số trị riêng của Hessian âm xuất hiện rất nhiều, nhất là ở vùng loss cao.
- **Cấu trúc tích.** Ghép các lớp nối tiếp nhau là nhân các trọng số với nhau, như $$w_1 w_2$$ ở trên, và tích của các tham số thì không lồi.

## Vì sao gradient descent vẫn chạy tốt {#why-gradient-descent-works-anyway}

Không bảo đảm nào của trường hợp lồi còn áp dụng được, vậy mà SGD vẫn huấn luyện mạng một cách đáng tin cậy. Câu trả lời đầy đủ vẫn còn bỏ ngỏ, nhưng đã có vài mảnh ghép với bằng chứng khá vững.

- **Điểm yên ngựa không ổn định.** Một điểm yên ngựa có một hướng với độ cong âm, và dọc theo hướng đó gradient descent bị đẩy ra xa; với khởi tạo ngẫu nhiên và nhiễu của [[Stochastic Gradient Descent|SGD]], trong thực tế các bước lặp không bị kẹt ở những điểm yên ngựa chặt (strict saddle), dù chúng có thể chậm lại khi đi gần đó.
- **Cực tiểu cục bộ tồi có vẻ hiếm ở mạng lớn.** Các nghiên cứu thực nghiệm trên những mạng lớn, quá tham số hóa (over-parameterized) cho thấy các cực tiểu cục bộ mà SGD đạt tới có loss huấn luyện thấp và tương đương nhau, và các nghiệm khác nhau thường được nối với nhau bằng những đường đi có loss thấp. Có rất nhiều bộ tham số khớp được dữ liệu, và chúng tạo thành những vùng lớn liền mạch chứ không phải những cái hố tách biệt.
- **Nhìn cục bộ thì trông như lồi.** Gần một cực tiểu hợp lý, loss xấp xỉ một hàm bậc hai có Hessian nửa xác định dương ([[Taylor Series]]), nên phân tích lồi ở trên mô tả được giai đoạn cuối của quá trình huấn luyện, dù không mô tả được giai đoạn đầu.
- **Mục tiêu không phải là cực tiểu toàn cục.** Xét về [[Overfitting and Generalization|khả năng tổng quát hóa]], nghiệm tối ưu chính xác trên tập huấn luyện không quan trọng lắm; điều quan trọng hơn là optimizer tìm ra cực tiểu nào trong số rất nhiều cực tiểu tốt, và điều đó do learning rate, batch size và kiến trúc định hình.

Sự chậm lại gần điểm yên ngựa dễ thấy trên một ví dụ hai chiều (Hình 2).

<figure class="nb-fig">
<img src="/assets/img/notebook/convexity-optimizers-saddle-point.png" alt="Một mặt yên ngựa 3 chiều, cong lên theo một trục ngang và cong xuống theo trục kia, có vẽ đường đi của các optimizer trên đó. Chú thích: SGD (đỏ), Momentum (xanh lá), NAG (đỏ tươi), Adagrad (xanh dương), Adadelta (vàng), RMSprop (đen). Đường đỏ vẫn đứng ở điểm yên ngựa, đường xanh lá và đỏ tươi mới di chuyển một chút, đường xanh dương và đen chạy xuống phía sườn dốc xuống, còn đường vàng đã ra khỏi phần mặt được vẽ." width="480" loading="lazy">
<figcaption>Hình 2. Sáu optimizer xuất phát gần điểm yên ngựa của một mặt cong lên theo một hướng và cong xuống theo hướng kia, chụp lại giữa chừng quá trình chạy. Gradient descent thông thường (đỏ) gần như không nhúc nhích: gần điểm yên ngựa, thành phần gradient theo hướng thoát ra rất nhỏ. Momentum và Nesterov (xanh lá, đỏ tươi) chỉ tăng tốc từ từ, trong khi các phương pháp có learning rate thích nghi theo từng tọa độ (Adagrad, RMSprop, Adadelta) phóng to thành phần nhỏ đó và lao xuống phía có độ cong âm.
<span class="nb-credit">Nguồn: Sebastian Ruder (2016), <a href="https://arxiv.org/abs/1609.04747">An overview of gradient descent optimization algorithms</a>, Hình 4b (khung hình từ ảnh động của Alec Radford).</span></figcaption>
</figure>

Vậy bài học thực tế là: với mô hình lồi, hãy tin optimizer và chỉ cần tinh chỉnh để nó chạy nhanh hơn; với mạng nơ-ron, bức tranh lồi giải thích hành vi cục bộ (kích thước bước, điều kiện của bài toán, vì sao [[Momentum and Adam]] giúp ích), còn khởi tạo, chuẩn hóa và kiến trúc quyết định hình dạng toàn cục của hàm loss.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Hàm $$f(x, y) = x^2 + 3xy + y^2$$ có lồi không?</summary>

Không. Ma trận Hessian của nó là $$\begin{bmatrix} 2 & 3 \\ 3 & 2 \end{bmatrix}$$, có các trị riêng $$2 \pm 3$$, tức $$5$$ và $$-1$$. Theo hướng $$(1, -1)$$, hàm cong xuống: $$f(t, -t) = -t^2$$. Đường chéo dương là chưa đủ; mọi trị riêng đều phải không âm.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Chạy gradient descent với $$\eta = 1/\beta$$ trên một loss lồi mạnh có số điều kiện $$\kappa = 100$$: bao nhiêu bước là đủ để khoảng cách tới giá trị tối ưu giảm đi $$10^4$$ lần?</summary>

Mỗi bước nhân khoảng cách với nhiều nhất $$1 - 1/\kappa = 0.99$$. Mức giảm này chắc chắn đạt được khi $$0.99^T \le 10^{-4}$$, tức là sau $$T \ge \ln(10^4)/(-\ln 0.99) \approx 9.21/0.01005 \approx 917$$ bước. Có thể nhanh hơn: trên hàm bậc hai chỉ cần nhiều nhất một nửa số bước đó.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với một loss lồi khả vi, vì sao một điểm có gradient bằng 0 chắc chắn là cực tiểu toàn cục?</summary>

Tính lồi nghĩa là mọi mặt phẳng tiếp xúc đều nằm dưới đồ thị: $$f(y) \ge f(x) + \nabla f(x)^\top (y - x)$$ với mọi $$y$$. Khi $$\nabla f(x) = 0$$, bất đẳng thức này thành $$f(y) \ge f(x)$$ ở mọi nơi (xem [Vì sao mọi cực tiểu cục bộ đều là toàn cục](#why-every-local-minimum-is-global)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"Bình phương tối thiểu là bài toán lồi, nên nó luôn có đúng một vector trọng số tốt nhất." Có đúng không?</summary>

Không. Tính lồi đảm bảo mọi cực tiểu đều là toàn cục, chứ không đảm bảo chỉ có một. Khi các đặc trưng cộng tuyến, $$X^\top X$$ suy biến và các điểm cực tiểu tạo thành cả một đường thẳng hay mặt phẳng. Thêm phạt L2 sẽ làm bài toán lồi mạnh và điểm cực tiểu trở nên duy nhất.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Sai số bình phương là hàm lồi theo giá trị dự đoán. Vì sao loss huấn luyện của một mạng hai lớp dùng sai số bình phương vẫn không lồi theo các trọng số?</summary>

Tính lồi được giữ khi hợp với một ánh xạ affine của tham số, nhưng dự đoán của mạng không affine theo trọng số: các lớp nhân các trọng số với nhau. Ngay cả $$(w_1 w_2 - 1)^2$$ đã có cực tiểu tại $$(1, 1)$$ và $$(-1, -1)$$ nhưng loss bằng 1 tại trung điểm của chúng. Ngược lại, chỉ huấn luyện một lớp đầu ra tuyến tính trên các đặc trưng đã đóng băng thì là bài toán lồi.

</details>

## Tìm hiểu thêm {#learn-more}

- [EE364a Convex Optimization](https://web.stanford.edu/class/ee364a/) và [Boyd & Vandenberghe's book](https://web.stanford.edu/~boyd/cvxbook/): chương 2 (Convex sets) và chương 3 (Convex functions).
- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 7 (Continuous Optimization), mục 7.3 về tối ưu lồi.
- [Deep Learning book](https://www.deeplearningbook.org/): chương 8 (Optimization for Training Deep Models) về cực tiểu cục bộ, điểm yên ngựa và tính không lồi.
