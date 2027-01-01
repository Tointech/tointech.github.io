---
title: Linear Regression
subtitle: "Hồi quy tuyến tính"
updated: 2027-01-01
order: 1
tags: [supervised, regression]
---
> **Vì sao quan trọng?** Linear regression (hồi quy tuyến tính) là một trong những mô hình học máy đơn giản nhất và đến nay vẫn được dùng rất nhiều. Nó có nghiệm dạng đóng (closed-form), có một cách hiểu theo xác suất rất gọn (bình phương sai số = nhiễu Gauss), và nó chính là lớp cuối cùng của hầu hết các mạng nơ-ron. Mọi ý tưởng bạn sẽ gặp sau này (loss, gradient, chính quy hóa, khả năng tổng quát hóa) đều dễ thấy nhất ở đây.

**Cần biết trước:** [[Matrices]] · [[Partial Derivatives and Gradients]] · [[Gaussian Distribution]] · [[Maximum Likelihood Estimation]] · [[Loss Functions]]<br>**Đọc tiếp:** [[Logistic Regression]] · [[Gradient Descent]] · [[Regularization]] · [[Neural Networks]]
{: .nb-path}

## Đường thẳng gần các điểm nhất {#the-line-closest-to-the-points}

Hãy vẽ một đường thẳng đi "gần nhất có thể" qua một đám điểm. Độ gần được đo theo phương thẳng đứng: với mỗi điểm, khoảng chênh giữa giá trị $$y$$ thực tế và giá trị mà đường thẳng dự đoán gọi là **phần dư** (residual). Phương pháp bình phương tối thiểu (least squares) chọn đường thẳng có tổng bình phương các phần dư nhỏ nhất, hiểu theo đúng nghĩa đen: tổng diện tích các hình vuông trong Hình 1 là nhỏ nhất.

<figure class="nb-fig">
<div class="nb-widget" data-widget="regression" data-config='{"points":[[0,1],[1,3],[2,2],[3,6]],"degree":1,"squares":true}'></div>
<figcaption>Hình 1. Bình phương tối thiểu trên bốn điểm sẽ được tính tay ở phần dưới. Các nét đứt màu cam là phần dư, mỗi hình vuông xám có diện tích rᵢ²; đường thẳng khớp được ŷ = 0.9 + 1.4x làm tổng diện tích xám nhỏ nhất có thể (MSE 1.05). Thử xem: kéo một điểm và đường thẳng được khớp lại ngay lập tức; kéo điểm (2, 2) xuống thật xa và quan sát một điểm ngoại lai (outlier) làm nghiêng cả đường thẳng, vì hình vuông của nó lớn lên theo bình phương. Nhấp chuột để thêm điểm, nhấp đúp để xóa điểm, và tăng bậc để khớp một đa thức — đó vẫn là linear regression, chỉ là trên các đặc trưng 1, x, x², …</figcaption>
</figure>

**Mô hình.** Với đặc trưng (feature) $$x \in \mathbb{R}^d$$ và tham số $$\theta$$,

$$
\hat{y} = h_\theta(x) = \theta_0 + \theta_1 x_1 + \dots + \theta_d x_d = \theta^\top x,
$$

trong đó ta thêm vào đầu một đặc trưng hằng $$x_0 = 1$$ để hệ số chặn (intercept) $$\theta_0$$ trở thành một phần của $$\theta$$. Xếp $$n$$ đầu vào thành các hàng của một [[Matrices|ma trận]] thiết kế (design matrix) $$X \in \mathbb{R}^{n \times (d+1)}$$ và các giá trị mục tiêu thành $$y \in \mathbb{R}^n$$; khi đó toàn bộ dự đoán là $$X\theta$$.

"Tuyến tính" nghĩa là tuyến tính theo $$\theta$$, không phải theo $$x$$: ta được phép dùng các đặc trưng như $$x^2$$ hay $$\sin x$$. Các đường cong đa thức trong bài [[Overfitting and Generalization]] được khớp đúng theo cách này.

**Loss.** Sai số bình phương trung bình (mean squared error, MSE):

$$
J(\theta) = \frac{1}{n} \lVert X\theta - y \rVert^2 = \frac{1}{n}\sum_{i=1}^n (\theta^\top x_i - y_i)^2.
$$

## Hệ phương trình chuẩn, từng bước một {#the-normal-equations-step-by-step}

Ta cần tìm $$\theta$$ ở đáy "cái bát" $$J$$, nơi mặt bát phẳng. Tạm bỏ hằng số $$\frac{1}{n}$$ (nó không làm dịch chuyển điểm cực tiểu) và khai triển bình phương độ dài:

$$
\lVert X\theta - y \rVert^2 = (X\theta - y)^\top (X\theta - y)
$$

$$
= \theta^\top X^\top X \theta - \theta^\top X^\top y - y^\top X \theta + y^\top y
$$

$$
= \theta^\top X^\top X \theta - 2\, y^\top X \theta + y^\top y.
$$

Bước cuối dùng nhận xét rằng $$y^\top X\theta$$ chỉ là một con số, nên nó bằng chính chuyển vị của nó là $$\theta^\top X^\top y$$. Giờ lấy [[Partial Derivatives and Gradients|gradient]] từng số hạng, dùng hai quy tắc trong [[Matrix Calculus]]: $$\nabla_\theta(\theta^\top A \theta) = 2A\theta$$ với $$A$$ đối xứng, và $$\nabla_\theta(b^\top \theta) = b$$. Với $$A = X^\top X$$ và $$b = X^\top y$$:

$$
\nabla_\theta \lVert X\theta - y \rVert^2 = 2 X^\top X \theta - 2 X^\top y = 2 X^\top (X\theta - y).
$$

Vậy $$\nabla_\theta J = \frac{2}{n} X^\top (X\theta - y)$$. Nói bằng lời, thành phần thứ $$j$$ là $$\frac{2}{n}\sum_i (\theta^\top x_i - y_i)\, x_{ij}$$: nó đo mức độ các sai số dự đoán "cùng chiều" với đặc trưng $$j$$. Cho gradient bằng 0, ta được **hệ phương trình chuẩn** (normal equations):

$$
X^\top X \, \theta = X^\top y \quad\Longrightarrow\quad \hat\theta = (X^\top X)^{-1} X^\top y.
$$

**Vì sao đây là cực tiểu, và khi nào nó duy nhất.** Ma trận [[Hessian]] của $$J$$ là $$\frac{2}{n} X^\top X$$. Với mọi hướng $$v$$, $$v^\top X^\top X v = \lVert Xv \rVert^2 \ge 0$$, nên cái bát không bao giờ cong xuống: $$J$$ là hàm [[Convexity|lồi]] và mọi điểm phẳng đều là cực tiểu toàn cục.

Tuy vậy, vẫn có thể có nhiều hơn một cực tiểu. Giả sử bạn đưa cùng một đặc trưng $$x$$ vào hai lần, nên mô hình là $$\theta_0 + \theta_1 x + \theta_2 x$$. Chỉ có tổng $$\theta_1 + \theta_2$$ ảnh hưởng đến dự đoán. Nếu hệ số góc tốt nhất là 1.4 thì $$(\theta_1, \theta_2) = (1.4, 0)$$, $$(0.7, 0.7)$$ và $$(5, -3.6)$$ đều cho đúng cùng một đường thẳng, và dữ liệu không thể chọn giữa chúng.

Tổng quát, cực tiểu là duy nhất khi và chỉ khi $$Xv \ne 0$$ với mọi $$v \ne 0$$, nghĩa là không có cách thay đổi $$\theta$$ nào giữ nguyên mọi dự đoán. Điều này xảy ra khi các cột của $$X$$ độc lập tuyến tính ([[Span, Basis and Rank|hạng cột đầy đủ]]). Nó không còn đúng nếu có hai đặc trưng là bản sao của nhau, hoặc nếu số mẫu ít hơn số tham số ($$n < d + 1$$).

Khi đó có vô số $$\theta$$ khớp tốt như nhau, và phải có một tiêu chí khác để chọn. Ma trận giả nghịch đảo (pseudo-inverse, tính qua [[Singular Value Decomposition|SVD]]) chọn nghiệm có chuẩn nhỏ nhất, trong ví dụ trên là $$(0.7, 0.7)$$. [[Regularization]] cũng chọn ra được một nghiệm duy nhất.

## Góc nhìn hình học {#the-geometric-view}

Hãy nhìn bài toán trong $$\mathbb{R}^n$$, mỗi trục ứng với một mẫu huấn luyện. Vector mục tiêu $$y$$ là một điểm trong không gian đó. Các dự đoán $$X\theta = \theta_0 x^{(0)} + \theta_1 x^{(1)} + \dots$$ là tổ hợp của các cột $$x^{(j)}$$ của $$X$$, nên dù chọn $$\theta$$ nào thì $$X\theta$$ cũng nằm trong **không gian cột** (column space) của $$X$$: một không gian con phẳng có số chiều $$d + 1$$ nằm trong $$\mathbb{R}^n$$. Thường thì $$y$$ không nằm trong đó (vì dữ liệu có nhiễu), nên không có $$\theta$$ nào khớp hoàn toàn.

Bình phương tối thiểu đi tìm điểm trong không gian con có [[Euclidean Distance|khoảng cách Euclid]] tới $$y$$ nhỏ nhất. Trên một mặt phẳng, điểm gần nhất chính là chân đường vuông góc hạ xuống mặt phẳng đó (Hình 2). Vì vậy phần dư $$y - X\hat\theta$$ phải vuông góc với mọi cột:

$$
X^\top (y - X\hat\theta) = 0.
$$

Đây lại chính là hệ phương trình chuẩn, nhưng giờ có thêm ý nghĩa: **tại nghiệm tối ưu, phần dư trực giao với mọi đặc trưng**. Nếu phần dư vẫn còn tương quan với một đặc trưng nào đó, ta vẫn có thể dịch dự đoán theo hướng của đặc trưng đó để phần dư nhỏ đi nữa. Từ đây có ba hệ quả:

- Khi có hệ số chặn, ma trận thiết kế có một cột toàn số 1, nên $$\mathbf{1}^\top r = 0$$: tổng các phần dư bằng 0.
- Ánh xạ $$y \mapsto \hat y = X(X^\top X)^{-1}X^\top y = Py$$ là một phép chiếu: $$P^2 = P$$ (chiếu hai lần cũng không thay đổi gì) và $$P^\top = P$$.
- Khi có hệ số chặn, $$\bar y \mathbf{1}$$ cũng nằm trong không gian cột, nên định lý Pythagoras tách dữ liệu thành hai phần: $$\lVert y - \bar y \mathbf{1} \rVert^2 = \lVert \hat y - \bar y \mathbf{1} \rVert^2 + \lVert y - \hat y \rVert^2$$ (tổng bình phương toàn phần = phần được giải thích + tổng bình phương phần dư). Tỉ lệ được giải thích, $$R^2 = 1 - \text{RSS}/\text{TSS}$$, là con số quen thuộc để đo độ khớp.

<figure class="nb-fig">
<svg viewBox="0 0 560 250" width="560" role="img" aria-label="Vector mục tiêu y được chiếu vuông góc lên mặt phẳng sinh bởi các cột của X; phần dư vuông góc với mặt phẳng">
<path class="fm" d="M89.2,228.6 L386.8,228.6 L510.8,157 L213.2,157 Z"/>
<path class="cm thin" d="M89.2,228.6 L386.8,228.6 L510.8,157 L213.2,157 Z"/>
<text class="ts" x="436" y="212">không gian cột của X:</text>
<text class="ts" x="436" y="226">mọi dự đoán Xθ</text>
<line class="c3 thick" x1="150" y1="215" x2="234" y2="215"/>
<polygon class="f3" points="243,215 234,219 234,211"/>
<text class="ts" x="214" y="226">x⁽⁰⁾</text>
<line class="c3 thick" x1="150" y1="215" x2="207.2" y2="182"/>
<polygon class="f3" points="215,177.5 209.2,185.5 205.2,178.5"/>
<text class="ts" x="220" y="185">x⁽¹⁾</text>
<line class="c1 thick" x1="150" y1="215" x2="368.5" y2="46"/>
<polygon class="f1" points="375.6,40.5 370.9,49.2 366,42.8"/>
<text class="tb" x="382" y="44">y (mục tiêu)</text>
<line class="c2 thick" x1="150" y1="215" x2="366.8" y2="172.4"/>
<polygon class="f2" points="375.6,170.7 367.5,176.4 366,168.5"/>
<text class="tb" x="384" y="182">ŷ = Xθ̂</text>
<line class="c2 thick dash" x1="375.6" y1="170.7" x2="375.6" y2="40.5"/>
<path class="ax" d="M361.6,173.4 L361.6,159.8 L375.6,157"/>
<text class="t" x="383" y="110">r = y − ŷ</text>
<text class="ts" x="383" y="126">⊥ mọi cột: Xᵀr = 0</text>
<circle class="f1" cx="235.3" cy="198" r="3.5"/>
<line class="cm dash" x1="235.3" y1="198" x2="375.6" y2="40.5"/>
<text class="ts" x="196" y="104">Xθ với θ khác:</text>
<text class="ts" x="196" y="118">xa y hơn</text>
<circle class="f1" cx="150" cy="215" r="3"/>
<text class="ts" x="132" y="214">0</text>
</svg>
<figcaption>Hình 2. Bình phương tối thiểu nhìn như một phép chiếu, vẽ cho n = 3 mẫu và hai cột. Mọi vector dự đoán Xθ đều nằm trong mặt phẳng tô bóng, sinh bởi các cột của X (màu xanh lá). Vector gần y nhất là hình chiếu vuông góc ŷ của nó (màu cam); phần dư (nét đứt) gặp mặt phẳng theo một góc vuông. Theo định lý Pythagoras, mọi Xθ khác (chấm xanh dương) đều ở xa hơn.</figcaption>
</figure>

## Tính tay với bốn điểm {#four-points-by-hand}

Bốn điểm: $$(0, 1), (1, 3), (2, 2), (3, 6)$$.

$$
X = \begin{pmatrix} 1 & 0 \\ 1 & 1 \\ 1 & 2 \\ 1 & 3 \end{pmatrix}, \quad
X^\top X = \begin{pmatrix} 4 & 6 \\ 6 & 14 \end{pmatrix}, \quad
X^\top y = \begin{pmatrix} 12 \\ 25 \end{pmatrix}.
$$

Định thức là $$4 \cdot 14 - 6 \cdot 6 = 20$$, nên

$$
\hat\theta = \frac{1}{20}\begin{pmatrix} 14 & -6 \\ -6 & 4 \end{pmatrix}\begin{pmatrix} 12 \\ 25 \end{pmatrix} = \frac{1}{20}\begin{pmatrix} 18 \\ 28 \end{pmatrix} = \begin{pmatrix} 0.9 \\ 1.4 \end{pmatrix}.
$$

Đường thẳng khớp được là $$\hat{y} = 0.9 + 1.4x$$. Các dự đoán là $$0.9, 2.3, 3.7, 5.1$$; các phần dư $$y - \hat{y} = 0.1, 0.7, -1.7, 0.9$$ (tổng bằng 0, điều luôn đúng khi có hệ số chặn). Tổng bình phương là $$0.01 + 0.49 + 2.89 + 0.81 = 4.2$$, nên MSE bằng $$1.05$$.

**Kiểm tra lại hình học.** Vector phần dư $$r = (0.1, 0.7, -1.7, 0.9)$$ phải trực giao với cả hai cột của $$X$$. Với cột toàn số 1: $$0.1 + 0.7 - 1.7 + 0.9 = 0$$. Với cột $$x$$: $$0 \cdot 0.1 + 1 \cdot 0.7 + 2 \cdot (-1.7) + 3 \cdot 0.9 = 0.7 - 3.4 + 2.7 = 0$$. Cả hai đều bằng 0, đúng như đã nói.

**Đường thẳng giải thích được bao nhiêu?** Với $$\bar y = 3$$, tổng bình phương toàn phần là $$(1-3)^2 + (3-3)^2 + (2-3)^2 + (6-3)^2 = 14$$. Các giá trị khớp trừ đi trung bình là $$(-2.1, -0.7, 0.7, 2.1)$$, tổng bình phương bằng $$9.8$$. Quả thật $$14 = 9.8 + 4.2$$ (Pythagoras), và $$R^2 = 1 - 4.2/14 = 0.7$$: đường thẳng giải thích được 70% sự biến thiên của $$y$$.

Công thức nhanh khi chỉ có một đặc trưng: hệ số góc $$= \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2} = \frac{7}{5} = 1.4$$ và hệ số chặn $$= \bar{y} - 1.4\bar{x} = 3 - 2.1 = 0.9$$.

## Vì sao lại là bình phương? Nhiễu Gauss {#why-squares-gaussian-noise}

Giả sử mỗi giá trị mục tiêu bằng đường thẳng cộng thêm nhiễu Gauss, $$y_i = \theta^\top x_i + \varepsilon_i$$ với các $$\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$$ độc lập ([[Gaussian Distribution]]). Khi đó mật độ của một giá trị mục tiêu là

$$
p(y_i \mid x_i, \theta) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\Big(-\frac{(y_i - \theta^\top x_i)^2}{2\sigma^2}\Big).
$$

Các mẫu độc lập với nhau, nên hàm hợp lý (likelihood) là tích của các mật độ này, và lấy log sẽ biến tích thành tổng:

$$
\log p(y \mid X, \theta) = -\frac{1}{2\sigma^2} \sum_{i=1}^n (y_i - \theta^\top x_i)^2 - \frac{n}{2}\log(2\pi\sigma^2).
$$

Chỉ số hạng đầu phụ thuộc vào $$\theta$$, và nó bằng âm của một hằng số dương nhân với tổng bình phương. Vì vậy [[Maximum Likelihood Estimation|ước lượng hợp lý cực đại]] cho $$\theta$$ chính xác là bình phương tối thiểu, bất kể $$\sigma$$ bằng bao nhiêu. Nếu cực đại hóa theo cả $$\sigma^2$$, ta được $$\hat\sigma^2 = \frac{1}{n}\sum_i r_i^2$$, tức MSE trên tập huấn luyện. Mặt trái của điều này: loss bình phương là lựa chọn đúng khi nhiễu gần với phân phối Gauss, và là lựa chọn kém khi nhiễu có đuôi dày (heavy tails). Các điểm ngoại lai kéo đường thẳng rất mạnh vì sai số của chúng bị bình phương lên (thử kéo một điểm ra thật xa trong Hình 1); các loss bền vững (robust) trong bài [[Loss Functions]] hạn chế lực kéo này.

Hình 3 áp dụng toàn bộ quy trình này lên số liệu đo thực tế.

<figure class="nb-fig">
<img src="/assets/img/notebook/linear-regression-penguins.png" alt="Ba ô hình. a: khối lượng cơ thể theo chiều dài vây của 342 con chim cánh cụt, cùng đường thẳng bình phương tối thiểu và các phần dư thẳng đứng màu cam. b: biểu đồ tần suất của các phần dư, phía trên là đường cong Gauss có độ lệch chuẩn 0.39 kg. c: các đường đồng mức hình tròn của loss bình phương theo hệ số chặn và hệ số góc, với đường đi của gradient descent gồm các chấm màu cam chạy thẳng tới điểm cực tiểu tìm được bằng hệ phương trình chuẩn." loading="lazy">
<figcaption>Hình 3. Bình phương tối thiểu trên 342 con chim cánh cụt Palmer: dự đoán khối lượng cơ thể từ chiều dài vây. (a) Đường thẳng khớp được: vây dài thêm 20 mm thì khối lượng cơ thể tăng khoảng 1 kg. Chỉ nên đọc hệ số góc theo chiều này: nếu hồi quy ngược lại, dự đoán chiều dài vây từ khối lượng, ta được 15 mm cho mỗi kilogam chứ không phải 20. (b) Các phần dư có dạng gần hình chuông và tập trung quanh 0, đúng dạng nhiễu mà với nó, loss bình phương chính là lựa chọn theo ước lượng hợp lý cực đại. (c) Loss J(θ) theo hệ số chặn và hệ số góc. Khi đặc trưng được chuẩn hóa, cái bát có dạng tròn nên gradient descent đi thẳng tới điểm cực tiểu mà nghiệm dạng đóng cho ra; nếu để nguyên đơn vị milimét, nó sẽ là một thung lũng dài và hẹp.
<span class="nb-credit">Dữ liệu: Gorman, Williams và Fraser (2014), chim cánh cụt quần đảo Palmer, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Nghiệm dạng đóng hay gradient descent? {#closed-form-or-gradient-descent}

Tính ma trận $$X^\top X$$ tốn khoảng $$n d^2$$ phép tính, và giải hệ $$d \times d$$ tốn khoảng $$d^3$$. Với $$d$$ cỡ vài trăm thì việc này gần như tức thì, nhưng với một triệu đặc trưng thì không, hoặc khi dữ liệu không vừa bộ nhớ. Một bước [[Gradient Descent]] chỉ tốn khoảng $$nd$$ (hai phép nhân ma trận với vector), còn một bước trên [[Stochastic Gradient Descent|mini-batch]] thì rẻ hơn nhiều; vì $$J$$ lồi, cả hai đều đến cùng một điểm cực tiểu. Tốc độ hội tụ phụ thuộc vào độ "thuôn dài" của cái bát, vốn do các trị riêng của $$X^\top X$$ quyết định: các đặc trưng tương quan với nhau hoặc không được chuẩn hóa thang đo sẽ biến cái bát thành một thung lũng hẹp.

Nghiệm dạng đóng có một điểm yếu về mặt số học. Khi hai đặc trưng gần như là bản sao của nhau, $$X^\top X$$ gần suy biến: nhiều $$\theta$$ khác nhau khớp gần như tốt ngang nhau, nên chỉ một thay đổi rất nhỏ trong dữ liệu, hay một sai số làm tròn, cũng có thể làm $$\hat\theta$$ dịch đi rất xa.

Việc lập $$X^\top X$$ còn làm tình hình tệ hơn. **Số điều kiện** (condition number) của $$X$$ là giá trị kỳ dị lớn nhất chia cho giá trị kỳ dị nhỏ nhất, và nó đo mức độ các sai số nhỏ có thể bị khuếch đại ([[Singular Value Decomposition]]). Lập $$X^\top X$$ làm số này bị bình phương: số điều kiện $$10^6$$ trở thành $$10^{12}$$, trong khi một số float64 chỉ giữ được khoảng 16 chữ số. Khi viết code, hãy dùng một bộ giải bình phương tối thiểu làm việc trực tiếp trên $$X$$ qua phân rã QR hoặc SVD, đừng bao giờ tính nghịch đảo một cách tường minh.

[[Regularization|Ridge]] regression xử lý chính sự gần suy biến đó. Nó cộng thêm $$\lambda \lVert \theta \rVert^2$$ vào tổng bình phương $$\lVert X\theta - y \rVert^2$$, cho ra $$\hat\theta = (X^\top X + \lambda I)^{-1} X^\top y$$, và ma trận này luôn khả nghịch một cách an toàn với mọi $$\lambda > 0$$.

## Viên gạch cho những mô hình lớn hơn {#a-building-block-for-bigger-models}

Linear regression xuất hiện trở lại nhiều lần bên trong các mô hình lớn hơn. [[Neural Networks|Mạng nơ-ron]] kết thúc bằng một lớp tuyến tính, nên một mạng nơ-ron chính là linear regression trên các đặc trưng mà nó tự học ra. [[Principal Component Analysis]] cũng cực tiểu hóa sai số bình phương, nhưng đo theo phương vuông góc với một không gian con thay vì theo phương thẳng đứng. Còn [[Logistic Regression]] giữ nguyên điểm số tuyến tính nhưng thay mô hình nhiễu, từ Gauss sang Bernoulli.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Hãy khớp một đường thẳng bình phương tối thiểu cho các điểm $$(0, 1), (1, 2), (2, 6)$$ và kiểm tra rằng các phần dư trực giao với cả hai cột của $$X$$.</summary>

Với $$\bar x = 1$$ và $$\bar y = 3$$, hệ số góc là $$\frac{(-1)(-2) + 0 + (1)(3)}{1 + 0 + 1} = 2.5$$ và hệ số chặn là $$3 - 2.5 = 0.5$$. Các dự đoán $$0.5, 3, 5.5$$ cho phần dư $$0.5, -1, 0.5$$: tổng của chúng bằng 0 (cột toàn số 1), và $$0 \times 0.5 + 1 \times (-1) + 2 \times 0.5 = 0$$ (cột $$x$$).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao phần dư của bình phương tối thiểu phải trực giao với mọi cột đặc trưng?</summary>

Các dự đoán $$X\theta$$ chạy khắp không gian cột của $$X$$, và điểm gần $$y$$ nhất trong một không gian con là chân đường vuông góc. Nếu phần dư vẫn còn tương quan với một đặc trưng nào đó, dịch $$\theta$$ theo đặc trưng đó sẽ làm nó nhỏ đi. Viết điều kiện này ra, $$X^\top(y - X\hat\theta) = 0$$, ta được chính hệ phương trình chuẩn (xem [Góc nhìn hình học](#the-geometric-view)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"Linear regression chỉ khớp được đường thẳng." Có đúng không?</summary>

Không. "Tuyến tính" nghĩa là tuyến tính theo tham số $$\theta$$, không phải theo $$x$$. Với các đặc trưng $$1, x, x^2, x^3$$, mô hình khớp một đa thức bậc ba, và vẫn giải bằng đúng hệ phương trình chuẩn đó; các đường cong đa thức trong bài [[Overfitting and Generalization]] được khớp theo cách này.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình có hệ số chặn dùng hai đặc trưng: nhiệt độ theo °C và cũng nhiệt độ đó theo °F. Hệ phương trình chuẩn gặp chuyện gì, và bạn có thể làm gì?</summary>

Vì $$F = 1.8\,C + 32$$, cột °F là tổ hợp của cột °C và cột toàn số 1, nên $$X$$ không có hạng cột đầy đủ và $$X^\top X$$ suy biến: có vô số $$\theta$$ khớp tốt như nhau. Hãy bỏ một trong hai cột, dùng giả nghịch đảo (nghiệm có chuẩn nhỏ nhất), hoặc thêm phạt ridge để $$X^\top X + \lambda I$$ khả nghịch.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn có một triệu đặc trưng và mười triệu ví dụ. Vì sao nên khớp bằng gradient descent thay vì nghiệm dạng đóng?</summary>

Nghiệm dạng đóng cần $$X^\top X$$, tốn khoảng $$n d^2 = 10^{19}$$ phép tính và một ma trận $$10^6 \times 10^6$$, rồi còn thêm bước giải tốn $$d^3$$. Một bước gradient chỉ tốn khoảng $$nd = 10^{13}$$, một bước mini-batch còn ít hơn nhiều, và vì loss lồi nên chúng đến cùng một điểm cực tiểu.

</details>

## Tìm hiểu thêm {#learn-more}

- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): Phần I, linear regression (LMS, hệ phương trình chuẩn, cách giải thích theo xác suất).
- [An Introduction to Statistical Learning](https://www.statlearning.com/), chương 3 "Linear Regression".
- [Mathematics for Machine Learning](https://mml-book.github.io/), chương 9 "Linear Regression" (MLE, MAP và góc nhìn Bayes, kèm hình ảnh phép chiếu).
- [Dive into Deep Learning](https://d2l.ai/): chương "Linear Regression", để xem cách cài đặt bằng SGD theo mini-batch.
