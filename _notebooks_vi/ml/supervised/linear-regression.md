---
title: Linear Regression
subtitle: "Hồi quy tuyến tính"
updated: 2027-01-02
order: 1
tags: [supervised, regression]
---
> **Vì sao quan trọng?** Linear regression (hồi quy tuyến tính) dự đoán một con số, chẳng hạn giá một căn nhà, bằng một tổng có trọng số của các đầu vào. Đây là một trong những mô hình học máy đơn giản nhất và đến nay vẫn được dùng rất nhiều. Các trọng số tốt nhất của nó tính được trực tiếp bằng một công thức (**nghiệm dạng đóng**, closed-form solution), không cần huấn luyện từng bước. Cũng chính tổng có trọng số này là lớp cuối cùng của hầu hết các mạng nơ-ron. Những ý tưởng bạn sẽ gặp lại sau này cũng dễ thấy nhất ở đây: loss (một con số cho biết mô hình sai bao nhiêu), gradient của nó, và chính quy hóa (regularization, tức phạt các trọng số lớn).

**Cần biết trước:** [[Matrices]] · [[Partial Derivatives and Gradients]] · [[Gaussian Distribution]] · [[Maximum Likelihood Estimation]] · [[Loss Functions]]<br>**Đọc tiếp:** [[Logistic Regression]] · [[Gradient Descent]] · [[Regularization]] · [[Neural Networks]]
{: .nb-path}

## Đường thẳng gần các điểm nhất {#the-line-closest-to-the-points}

Hãy vẽ một đường thẳng đi "gần nhất có thể" qua một đám điểm. Độ gần được đo theo phương thẳng đứng. Với mỗi điểm, lấy giá trị $$y$$ thực tế trừ đi giá trị mà đường thẳng dự đoán tại cùng $$x$$ đó. Khoảng chênh này gọi là **phần dư** (residual) của điểm. Chẳng hạn, nếu điểm là $$(1, 3)$$ và đường thẳng có độ cao 2.3 tại $$x = 1$$ thì phần dư là $$3 - 2.3 = 0.7$$.

Phương pháp **bình phương tối thiểu** (least squares) bình phương từng phần dư, cộng lại, rồi chọn đường thẳng cho tổng nhỏ nhất. Trong Hình 1, mỗi bình phương phần dư được vẽ thành một hình vuông có cạnh bằng phần dư, nên đường thẳng tốt nhất là đường có tổng diện tích xám nhỏ nhất.

<figure class="nb-fig">
<div class="nb-widget" data-widget="regression" data-config='{"points":[[0,1],[1,3],[2,2],[3,6]],"degree":1,"squares":true}'></div>
<figcaption>Hình 1. Bình phương tối thiểu trên bốn điểm sẽ được tính tay ở phần dưới. Các nét đứt màu cam là phần dư, và hình vuông xám ở điểm thứ i có diện tích rᵢ², tức bình phương phần dư rᵢ của điểm đó. Đường thẳng khớp được ŷ = 0.9 + 1.4x (ŷ, đọc là "y mũ", là giá trị dự đoán) làm tổng diện tích xám nhỏ nhất có thể. Diện tích đó là 4.2, chia cho 4 điểm ta được sai số bình phương trung bình (MSE) 1.05. Thử xem: kéo một điểm và đường thẳng được khớp lại ngay lập tức. Kéo điểm (2, 2) xuống thật xa và xem riêng điểm lệch xa này, gọi là điểm ngoại lai (outlier), làm nghiêng cả đường thẳng: phần dư dài gấp đôi thì hình vuông to gấp bốn. Nhấp chuột để thêm điểm, nhấp đúp để xóa điểm, và tăng bậc để khớp một đường cong như a + bx + cx² (bậc 2). Đó vẫn là linear regression, như giải thích bên dưới.</figcaption>
</figure>

**Mô hình.** Trong Hình 1, đầu vào là một con số $$x$$. Nói chung, một đầu vào có $$d$$ con số $$x_1, \dots, x_d$$, gọi là các **đặc trưng** (feature): với một căn nhà, đó có thể là diện tích sàn, số phòng ngủ và tuổi nhà ($$d = 3$$). Mô hình nhân mỗi đặc trưng $$x_j$$ với một con số riêng $$\theta_j$$ (theta) rồi cộng thêm một giá trị xuất phát $$\theta_0$$. Các số $$\theta_0, \dots, \theta_d$$ là các **tham số** mà ta muốn tìm từ dữ liệu:

$$
\hat{y} = h_\theta(x) = \theta_0 + \theta_1 x_1 + \dots + \theta_d x_d = \theta^\top x .
$$

Ở đây $$h_\theta$$ là tên của hàm biến một đầu vào thành một dự đoán $$\hat{y}$$. Trong Hình 1, $$\theta_0 = 0.9$$ là **hệ số chặn** (intercept), tức độ cao của đường thẳng tại $$x = 0$$, còn $$\theta_1 = 1.4$$ là hệ số góc. Để viết cả tổng thành một tích vô hướng $$\theta^\top x$$, ta đặt thêm một đặc trưng hằng $$x_0 = 1$$ vào đầu mỗi đầu vào, để $$\theta_0$$ được nhân với 1. Đầu vào $$x = 2$$ trở thành $$(1, 2)$$, và dự đoán là $$0.9 \cdot 1 + 1.4 \cdot 2 = 3.7$$.

Bây giờ lấy tất cả $$n$$ mẫu huấn luyện cùng một lúc. Viết đầu vào thứ $$i$$, với số 1 ở đầu, thành hàng $$i$$ của một [[Matrices|ma trận]] $$X$$, gọi là **ma trận thiết kế** (design matrix). Nó có $$n$$ hàng và $$d + 1$$ cột. Gom $$n$$ giá trị thật, gọi là các giá trị **mục tiêu** (target), vào một vector $$y$$. Hàng $$i$$ của $$X$$ nhân với $$\theta$$ chính là dự đoán cho mẫu $$i$$, nên vector $$X\theta$$ chứa đủ $$n$$ dự đoán.

"Tuyến tính" nghĩa là dự đoán là một tổng có trọng số, với trọng số là các tham số $$\theta$$. Bản thân các đặc trưng có thể là bất cứ thứ gì tính được từ đầu vào. Với các đặc trưng $$1, x, x^2$$, dự đoán $$\theta_0 + \theta_1 x + \theta_2 x^2$$ là một đường cong theo $$x$$ nhưng vẫn là một tổng có trọng số. Các đường cong đa thức trong bài [[Overfitting and Generalization]] được khớp theo cách này.

**Loss.** Ta đo một lựa chọn $$\theta$$ sai đến mức nào bằng **sai số bình phương trung bình** (mean squared error, MSE), tức trung bình của các bình phương phần dư trên $$n$$ mẫu. Ở đây $$x_i$$ là đầu vào của mẫu $$i$$ (với số 1 ở đầu) và $$y_i$$ là giá trị mục tiêu của nó. Hai gạch đứng kép là độ dài của một vector, và bình phương độ dài bằng tổng bình phương các thành phần:

$$
J(\theta) = \frac{1}{n} \lVert X\theta - y \rVert^2 = \frac{1}{n}\sum_{i=1}^n (\theta^\top x_i - y_i)^2.
$$

## Hệ phương trình chuẩn, từng bước một {#the-normal-equations-step-by-step}

Khi $$\theta$$ thay đổi, loss $$J(\theta)$$ tạo thành một cái bát, vì nó là một tổng các bình phương. Ta muốn tìm điểm thấp nhất. Ở đó mặt bát phẳng, nên gradient (vector gồm độ dốc của $$J$$ theo từng $$\theta_j$$) bằng 0. Tạm bỏ hằng số $$\frac{1}{n}$$: chia mọi loss cho cùng một số $$n$$ không làm thay đổi $$\theta$$ nào là tốt nhất. Bình phương độ dài là tích vô hướng của một vector với chính nó, $$\lVert v \rVert^2 = v^\top v$$, nên ta khai triển được:

$$
\lVert X\theta - y \rVert^2 = (X\theta - y)^\top (X\theta - y)
$$

$$
= \theta^\top X^\top X \theta - \theta^\top X^\top y - y^\top X \theta + y^\top y
$$

$$
= \theta^\top X^\top X \theta - 2\, y^\top X \theta + y^\top y.
$$

Bước cuối dùng nhận xét rằng $$y^\top X\theta$$ chỉ là một con số, nên nó bằng chính chuyển vị của nó là $$\theta^\top X^\top y$$. Giờ lấy [[Partial Derivatives and Gradients|gradient]] theo $$\theta$$, viết là $$\nabla_\theta$$, cho từng số hạng. Chỉ cần hai quy tắc trong [[Matrix Calculus]]. Chúng là dạng vector của "đạo hàm của $$a\theta^2$$ là $$2a\theta$$" và "đạo hàm của $$b\theta$$ là $$b$$": $$\nabla_\theta(\theta^\top A \theta) = 2A\theta$$ với $$A$$ là ma trận đối xứng, và $$\nabla_\theta(b^\top \theta) = b$$. Số hạng thứ nhất có $$A = X^\top X$$. Số hạng thứ hai có $$b = X^\top y$$, vì $$b^\top = y^\top X$$. Số hạng thứ ba, $$y^\top y$$, không chứa $$\theta$$ nên gradient của nó bằng 0:

$$
\nabla_\theta \lVert X\theta - y \rVert^2 = 2 X^\top X \theta - 2 X^\top y = 2 X^\top (X\theta - y).
$$

Đưa $$\frac{1}{n}$$ trở lại, $$\nabla_\theta J = \frac{2}{n} X^\top (X\theta - y)$$. Thành phần thứ $$j$$ của nó là $$\frac{2}{n}\sum_i (\theta^\top x_i - y_i)\, x_{ij}$$, trong đó $$x_{ij}$$ là đặc trưng $$j$$ của mẫu $$i$$. Mỗi sai số được nhân với đặc trưng đó rồi cộng lại. Tổng này xa 0 khi đường thẳng dự đoán quá cao ở những mẫu có $$x_{ij}$$ cao và quá thấp ở những mẫu có giá trị này thấp; khi đó thay đổi $$\theta_j$$ sẽ làm loss giảm. Cho gradient bằng 0, ta được **hệ phương trình chuẩn** (normal equations), và nhân hai vế với nghịch đảo của $$X^\top X$$ sẽ giải được hệ. Nghiệm được gọi là $$\hat\theta$$:

$$
X^\top X \, \theta = X^\top y \quad\Longrightarrow\quad \hat\theta = (X^\top X)^{-1} X^\top y.
$$

**Vì sao đây là cực tiểu, và khi nào nó duy nhất.** Một điểm phẳng cũng có thể là cực đại, nên ta kiểm tra độ cong. [[Hessian]], ma trận các đạo hàm bậc hai, cho biết $$J$$ cong thế nào. Ở đây nó là $$\frac{2}{n} X^\top X$$. Theo một hướng $$v$$, độ cong là $$\frac{2}{n} v^\top X^\top X v = \frac{2}{n}\lVert Xv \rVert^2$$, một bình phương độ dài nên không bao giờ âm. Loss không cong xuống theo bất kỳ hướng nào. Một hàm như vậy gọi là hàm [[Convexity|lồi]], và mọi điểm phẳng của nó đều là cực tiểu toàn cục: không có $$\theta$$ nào khác cho loss thấp hơn.

Tuy vậy, vẫn có thể có nhiều hơn một cực tiểu. Giả sử bạn đưa cùng một đặc trưng $$x$$ vào hai lần, nên mô hình là $$\theta_0 + \theta_1 x + \theta_2 x$$. Chỉ có tổng $$\theta_1 + \theta_2$$ ảnh hưởng đến dự đoán. Nếu hệ số góc tốt nhất là 1.4, như trong Hình 1, thì $$(\theta_1, \theta_2) = (1.4, 0)$$, $$(0.7, 0.7)$$ và $$(5, -3.6)$$ đều có tổng bằng 1.4. Chúng cho đúng cùng một đường thẳng, và dữ liệu không thể chọn giữa chúng.

Tổng quát, thay đổi $$\theta$$ một lượng là vector $$v$$ sẽ làm các dự đoán thay đổi $$Xv$$. Cực tiểu là duy nhất khi và chỉ khi $$Xv \ne 0$$ với mọi $$v \ne 0$$, nghĩa là không có cách thay đổi $$\theta$$ nào giữ nguyên mọi dự đoán. Điều này xảy ra khi không cột nào của $$X$$ là tổng có trọng số của các cột còn lại. Khi đó các cột được gọi là độc lập tuyến tính, và $$X$$ có [[Span, Basis and Rank|hạng cột đầy đủ]]. Nó không còn đúng nếu có hai đặc trưng là bản sao của nhau, hoặc nếu số mẫu ít hơn số tham số ($$n < d + 1$$): chẳng hạn, một điểm không đủ để xác định một đường thẳng có hai tham số.

Khi điều kiện này không thỏa, có vô số $$\theta$$ khớp tốt như nhau, $$X^\top X$$ không có nghịch đảo, và phải có một tiêu chí khác để chọn. **Giả nghịch đảo** (pseudo-inverse), một thứ thay cho nghịch đảo mà lúc nào cũng tồn tại và được tính bằng [[Singular Value Decomposition]] (SVD), chọn $$\theta$$ có độ dài nhỏ nhất. Trong ba cặp ở trên, đó là $$(0.7, 0.7)$$: bình phương độ dài của nó là $$0.49 + 0.49 = 0.98$$, so với $$1.96$$ của $$(1.4, 0)$$ và $$37.96$$ của $$(5, -3.6)$$. [[Regularization]], tức phạt các trọng số lớn, cũng chỉ để lại một $$\theta$$ tốt nhất.

## Góc nhìn hình học {#the-geometric-view}

Từ đầu đến giờ, mỗi mẫu huấn luyện là một điểm trong hình. Bây giờ hãy nhìn cùng bài toán đó trong một không gian khác, $$\mathbb{R}^n$$, nơi mỗi trục ứng với một mẫu huấn luyện. Cả $$n$$ giá trị mục tiêu gộp lại là một vector $$y$$ duy nhất trong đó. Với ba mẫu có giá trị mục tiêu 1, 3 và 2, nó là điểm $$(1, 3, 2)$$.

Các dự đoán cũng là một vector trong không gian này. Gọi $$x^{(j)}$$ là cột $$j$$ của $$X$$, tức các giá trị của đặc trưng $$j$$ trên mọi mẫu. Khi đó $$X\theta = \theta_0 x^{(0)} + \theta_1 x^{(1)} + \dots$$ là một tổng có trọng số của các cột. Tất cả các vector có thể đạt được như vậy, với mọi $$\theta$$ có thể, tạo thành **không gian cột** (column space) của $$X$$. Với hai cột độc lập, đó là một mặt phẳng đi qua gốc tọa độ; với $$d + 1$$ cột độc lập, đó là một không gian phẳng có $$d + 1$$ chiều. Thường thì $$y$$ không nằm trong đó, vì các điểm không nằm đúng trên một đường thẳng, nên không có $$\theta$$ nào khớp hoàn toàn.

Độ dài của $$y - X\theta$$ là [[Euclidean Distance|khoảng cách Euclid]] giữa các giá trị mục tiêu và các dự đoán, và bình phương của nó là tổng bình phương các phần dư. Vậy bình phương tối thiểu đi tìm điểm trong không gian cột gần $$y$$ nhất. Trên một mặt phẳng, điểm gần nhất là điểm nằm thẳng ngay bên dưới, nơi đoạn nối gặp mặt phẳng theo góc vuông (Hình 2). Vì thế vector các phần dư $$r = y - X\hat\theta$$ phải vuông góc với mọi cột. Hai vector vuông góc khi tích vô hướng của chúng bằng 0, và $$X^\top r$$ gom các tích vô hướng của $$r$$ với tất cả các cột:

$$
X^\top (y - X\hat\theta) = 0.
$$

Nhân ra, ta được $$X^\top X \hat\theta = X^\top y$$, lại chính là hệ phương trình chuẩn, nhưng giờ có thêm ý nghĩa: **tại $$\theta$$ tốt nhất, vector phần dư vuông góc (trực giao) với mọi cột đặc trưng**. Nếu tích vô hướng của nó với một cột nào đó khác 0, ta có thể cộng vào các dự đoán một bội số nhỏ của cột đó, theo chiều thích hợp, để vector phần dư ngắn lại. Từ đây có ba hệ quả:

- Khi có hệ số chặn, một cột của $$X$$ là $$\mathbf{1}$$, vector toàn số 1. Tích vô hướng của nó với $$r$$ là tổng các phần dư, nên $$\mathbf{1}^\top r = 0$$ nói rằng tổng các phần dư bằng 0.
- Các dự đoán là $$\hat y = X\hat\theta = X(X^\top X)^{-1}X^\top y$$. Gọi ma trận đứng trước $$y$$ bằng một chữ cái, $$P$$, thì $$\hat y = Py$$. Nó hạ $$y$$ thẳng xuống không gian cột, và phép này gọi là **phép chiếu vuông góc**. Một điểm đã nằm sẵn trong không gian đó thì đứng yên, nên chiếu hai lần cũng không thay đổi gì: $$P^2 = P$$. Ngoài ra $$P^\top = P$$.
- Khi có hệ số chặn, ta đo được đường thẳng giải thích bao nhiêu phần biến thiên của $$y$$. Gọi $$\bar y$$ là trung bình các giá trị mục tiêu. Vector $$\bar y \mathbf{1}$$ dự đoán giá trị trung bình này cho mọi mẫu, và nó cũng nằm trong không gian cột. Vì vậy $$y$$, $$\hat y$$ và $$\bar y \mathbf{1}$$ tạo thành một tam giác vuông tại $$\hat y$$, và định lý Pythagoras cho $$\lVert y - \bar y \mathbf{1} \rVert^2 = \lVert \hat y - \bar y \mathbf{1} \rVert^2 + \lVert y - \hat y \rVert^2$$. Vế trái là tổng bình phương toàn phần (TSS), số hạng đầu ở vế phải là phần được giải thích, và số hạng cuối là tổng bình phương phần dư (RSS). Tỉ lệ được giải thích gọi là $$R^2 = 1 - \text{RSS}/\text{TSS}$$. Nó bằng 1 khi đường thẳng đi qua mọi điểm và bằng 0 khi đường thẳng dự đoán không tốt hơn giá trị trung bình.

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

Bây giờ hãy tự tay khớp đường thẳng trong Hình 1. Bốn điểm là $$(0, 1), (1, 3), (2, 2), (3, 6)$$. Số thứ nhất của mỗi điểm là $$x$$, số thứ hai là $$y$$, nên cột đầu của $$X$$ toàn số 1, cột thứ hai chứa $$0, 1, 2, 3$$, và $$y = (1, 3, 2, 6)$$. Các phần tử của $$X^\top X$$ là tích vô hướng giữa các cột này:

- cột số 1 với cột số 1: $$1 + 1 + 1 + 1 = 4$$
- cột số 1 với cột $$x$$: $$0 + 1 + 2 + 3 = 6$$
- cột $$x$$ với cột $$x$$: $$0 + 1 + 4 + 9 = 14$$

Các phần tử của $$X^\top y$$ là tích vô hướng của hai cột với $$y$$: $$1 + 3 + 2 + 6 = 12$$ và $$0 \cdot 1 + 1 \cdot 3 + 2 \cdot 2 + 3 \cdot 6 = 25$$.

$$
X = \begin{pmatrix} 1 & 0 \\ 1 & 1 \\ 1 & 2 \\ 1 & 3 \end{pmatrix}, \quad
X^\top X = \begin{pmatrix} 4 & 6 \\ 6 & 14 \end{pmatrix}, \quad
X^\top y = \begin{pmatrix} 12 \\ 25 \end{pmatrix}.
$$

Để nghịch đảo ma trận 2×2 $$X^\top X$$, ta đổi chỗ hai phần tử trên đường chéo, đổi dấu hai phần tử còn lại, rồi chia cho định thức $$4 \cdot 14 - 6 \cdot 6 = 20$$. Sau đó nhân với $$X^\top y$$:

$$
\hat\theta = \frac{1}{20}\begin{pmatrix} 14 & -6 \\ -6 & 4 \end{pmatrix}\begin{pmatrix} 12 \\ 25 \end{pmatrix} = \frac{1}{20}\begin{pmatrix} 18 \\ 28 \end{pmatrix} = \begin{pmatrix} 0.9 \\ 1.4 \end{pmatrix}.
$$

Số 18 là $$14 \cdot 12 - 6 \cdot 25$$ và số 28 là $$-6 \cdot 12 + 4 \cdot 25$$. Đường thẳng khớp được là $$\hat{y} = 0.9 + 1.4x$$. Thay $$x = 0, 1, 2, 3$$ vào:

| $$x$$ | Mục tiêu $$y$$ | Dự đoán $$\hat y$$ | Phần dư $$y - \hat y$$ | Bình phương |
| --- | --- | --- | --- | --- |
| 0 | 1 | 0.9 | 0.1 | 0.01 |
| 1 | 3 | 2.3 | 0.7 | 0.49 |
| 2 | 2 | 3.7 | −1.7 | 2.89 |
| 3 | 6 | 5.1 | 0.9 | 0.81 |
| | | | **Tổng: 0** | **Tổng: 4.2** |

MSE là $$4.2 / 4 = 1.05$$.

**Kiểm tra lại hình học.** Vector phần dư $$r = (0.1, 0.7, -1.7, 0.9)$$ phải trực giao với cả hai cột của $$X$$. Với cột toàn số 1: $$0.1 + 0.7 - 1.7 + 0.9 = 0$$. Với cột $$x$$: $$0 \cdot 0.1 + 1 \cdot 0.7 + 2 \cdot (-1.7) + 3 \cdot 0.9 = 0.7 - 3.4 + 2.7 = 0$$. Cả hai đều bằng 0, đúng như hệ phương trình chuẩn đòi hỏi.

**Đường thẳng giải thích được bao nhiêu?** Trung bình các giá trị mục tiêu là $$\bar y = (1 + 3 + 2 + 6)/4 = 3$$, nên tổng bình phương toàn phần là $$(1-3)^2 + (3-3)^2 + (2-3)^2 + (6-3)^2 = 4 + 0 + 1 + 9 = 14$$. Các dự đoán trừ đi trung bình này là $$(-2.1, -0.7, 0.7, 2.1)$$, và tổng bình phương của chúng là $$4.41 + 0.49 + 0.49 + 4.41 = 9.8$$. Cộng thêm 4.2 của các phần dư ta lại được 14, đúng như định lý Pythagoras. Vậy $$R^2 = 1 - 4.2/14 = 0.7$$: đường thẳng giải thích được 70% sự biến thiên của $$y$$.

**Một cách tính nhanh.** Khi chỉ có một đặc trưng, hệ phương trình chuẩn rút gọn thành một công thức không cần ma trận. Trung bình các đầu vào là $$\bar x = (0 + 1 + 2 + 3)/4 = 1.5$$. Với mỗi điểm, nhân "độ lệch của $$x$$ so với trung bình" với "độ lệch của $$y$$ so với trung bình": $$(-1.5)(-2) + (-0.5)(0) + (0.5)(-1) + (1.5)(3) = 7$$. Chia cho tổng bình phương các độ lệch của $$x$$: $$2.25 + 0.25 + 0.25 + 2.25 = 5$$. Đó là hệ số góc, $$\theta_1 = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2} = \frac{7}{5} = 1.4$$. Đường thẳng luôn đi qua điểm trung bình $$(\bar x, \bar y)$$, và từ đó ta có hệ số chặn $$\theta_0 = \bar{y} - 1.4\bar{x} = 3 - 2.1 = 0.9$$.

## Vì sao lại là bình phương? Nhiễu Gauss {#why-squares-gaussian-noise}

Vì sao lại cộng các bình phương, mà không phải chẳng hạn các giá trị tuyệt đối? Một lý do đến từ xác suất. Giả sử mỗi giá trị mục tiêu bằng giá trị trên đường thẳng cộng một sai số ngẫu nhiên, $$y_i = \theta^\top x_i + \varepsilon_i$$. Các sai số $$\varepsilon_i$$ (epsilon), gọi là **nhiễu** (noise), độc lập với nhau và tuân theo [[Gaussian Distribution|phân phối Gauss]] có trung bình 0 và phương sai $$\sigma^2$$, viết là $$\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$$. Khi đó $$y_i$$ cũng có phân phối Gauss, cùng phương sai nhưng có trung bình nằm trên đường thẳng, tại $$\theta^\top x_i$$. Mật độ của nó là công thức Gauss với trung bình đó:

$$
p(y_i \mid x_i, \theta) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\Big(-\frac{(y_i - \theta^\top x_i)^2}{2\sigma^2}\Big).
$$

**Hàm hợp lý** (likelihood) là mật độ của tất cả các giá trị mục tiêu đã quan sát được, xem như một hàm của $$\theta$$. Các mẫu độc lập với nhau, nên nó là tích của $$n$$ mật độ ở trên. Lấy log sẽ biến tích thành tổng:

$$
\log p(y \mid X, \theta) = -\frac{1}{2\sigma^2} \sum_{i=1}^n (y_i - \theta^\top x_i)^2 - \frac{n}{2}\log(2\pi\sigma^2).
$$

Chỉ số hạng đầu phụ thuộc vào $$\theta$$, và nó bằng âm của một hằng số dương nhân với tổng bình phương. [[Maximum Likelihood Estimation|Ước lượng hợp lý cực đại]] chọn $$\theta$$ làm đại lượng này lớn nhất có thể, tức là làm tổng bình phương nhỏ nhất có thể. Đó chính xác là bình phương tối thiểu, bất kể $$\sigma$$ bằng bao nhiêu. Nếu cực đại hóa theo cả $$\sigma^2$$, ta được $$\hat\sigma^2 = \frac{1}{n}\sum_i r_i^2$$, trong đó $$r_i$$ là phần dư của mẫu $$i$$. Đây chính là MSE trên tập huấn luyện.

Lập luận này chỉ đứng vững khi nhiễu gần với phân phối Gauss. Nhiễu Gauss hầu như không bao giờ tạo ra một sai số cỡ mười lần $$\sigma$$ chẳng hạn. Với dữ liệu mà những sai số cực lớn như vậy có xảy ra (khi đó nhiễu có **đuôi dày**, heavy tails), loss bình phương là lựa chọn kém: vài điểm ngoại lai kéo đường thẳng rất mạnh về phía chúng vì sai số của chúng bị bình phương lên, như bạn đã thấy khi kéo một điểm trong Hình 1. Các loss bền vững (robust) trong bài [[Loss Functions]] hạn chế lực kéo này bằng cách không bình phương các sai số lớn.

Hình 3 cho thấy đường thẳng khớp được, các phần dư và loss trên số liệu đo thực tế.

<figure class="nb-fig">
<img src="/assets/img/notebook/linear-regression-penguins.png" alt="Ba ô hình. a: khối lượng cơ thể theo chiều dài vây của 342 con chim cánh cụt, cùng đường thẳng bình phương tối thiểu và các phần dư thẳng đứng màu cam. b: biểu đồ tần suất của các phần dư, phía trên là đường cong Gauss có độ lệch chuẩn 0.39 kg. c: các đường đồng mức hình tròn của loss bình phương theo hệ số chặn và hệ số góc, với đường đi của gradient descent gồm các chấm màu cam chạy thẳng tới điểm cực tiểu tìm được bằng hệ phương trình chuẩn." loading="lazy">
<figcaption>Hình 3. Bình phương tối thiểu trên 342 con chim cánh cụt Palmer: dự đoán khối lượng cơ thể từ chiều dài vây. (a) Đường thẳng khớp được: vây dài thêm 20 mm thì khối lượng cơ thể tăng khoảng 1 kg. Chỉ nên đọc hệ số góc theo chiều này. Một hồi quy thứ hai, dự đoán chiều dài vây từ khối lượng, cho 15 mm với mỗi kilogam chứ không phải 20, vì nó cực tiểu hóa sai số của chiều dài vây thay vì sai số của khối lượng. (b) Các phần dư có dạng gần hình chuông và tập trung quanh 0, đúng như mô hình nhiễu Gauss giả định. (c) Loss J(θ) theo hệ số chặn và hệ số góc, nhìn từ trên xuống; mỗi vòng nối các điểm có loss bằng nhau. Chiều dài vây đã được chuẩn hóa trước (trừ đi trung bình rồi chia cho độ lệch chuẩn). Khi đó cái bát có dạng tròn, nên gradient descent, thuật toán đi xuống dốc từng bước một, đi thẳng tới điểm cực tiểu mà hệ phương trình chuẩn cho ra. Nếu để nguyên đơn vị milimét, cái bát sẽ là một thung lũng dài và hẹp.
<span class="nb-credit">Dữ liệu: Gorman, Williams và Fraser (2014), chim cánh cụt quần đảo Palmer, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Nghiệm dạng đóng hay gradient descent? {#closed-form-or-gradient-descent}

Ma trận $$X^\top X$$ có khoảng $$d^2$$ phần tử, mỗi phần tử là một tích vô hướng qua $$n$$ mẫu, nên tính nó tốn khoảng $$n d^2$$ phép tính. Sau đó, giải hệ gồm khoảng $$d$$ phương trình tốn khoảng $$d^3$$. Với $$d = 100$$ đặc trưng, bước giải tốn khoảng một triệu phép tính, máy tính làm xong trong một phần nhỏ của giây. Với một triệu đặc trưng, con số đó là $$10^{18}$$.

[[Gradient Descent]] tránh được cả hai chi phí này. Nó bắt đầu từ một $$\theta$$ nào đó rồi lặp lại những bước nhỏ xuống dốc, ngược chiều gradient $$\frac{2}{n} X^\top (X\theta - y)$$. Một bước cần một phép nhân với $$X$$ và một phép nhân với $$X^\top$$, mỗi phép khoảng $$nd$$ phép tính. Một bước trên [[Stochastic Gradient Descent|mini-batch]] chỉ ước lượng gradient từ vài mẫu, chẳng hạn 100 mẫu thay vì cả $$n$$ mẫu, nên rẻ hơn đúng bấy nhiêu lần. Nó cũng không bao giờ cần đưa toàn bộ dữ liệu vào bộ nhớ cùng lúc. Vì $$J$$ lồi nên không có cực tiểu giả nào để mắc kẹt: gradient descent với bước đủ nhỏ sẽ tiến tới cùng mức loss nhỏ nhất, và các bước mini-batch cũng vậy nếu độ dài bước được giảm dần theo thời gian.

Cần bao nhiêu bước thì phụ thuộc vào cái bát bị kéo dài đến đâu. Các trị riêng của $$X^\top X$$ cho biết độ cong theo các trục chính của cái bát. Nếu trị riêng lớn nhất lớn hơn nhiều so với trị riêng nhỏ nhất, cái bát là một thung lũng hẹp và việc đi dọc theo nó rất chậm. Điều này xảy ra khi các đặc trưng tương quan mạnh với nhau, hoặc có thang đo rất khác nhau, chẳng hạn một cái tính bằng milimét và một cái tính bằng kilômét.

Nghiệm dạng đóng có một điểm yếu về mặt số học. Khi hai đặc trưng gần như là bản sao của nhau, $$X^\top X$$ gần suy biến, tức là gần với một ma trận không có nghịch đảo. Khi đó nhiều $$\theta$$ khác nhau khớp gần như tốt ngang nhau, nên chỉ một thay đổi rất nhỏ trong dữ liệu, hay một sai số làm tròn, cũng có thể làm $$\hat\theta$$ dịch đi rất xa.

Việc lập $$X^\top X$$ còn làm tình hình tệ hơn. Các giá trị kỳ dị của $$X$$ cho biết $$X$$ kéo giãn các vector bao nhiêu theo những hướng chính của nó ([[Singular Value Decomposition]]). **Số điều kiện** (condition number) của $$X$$ là giá trị lớn nhất chia cho giá trị nhỏ nhất, và nó đo mức độ các sai số tương đối nhỏ có thể bị khuếch đại. Lập $$X^\top X$$ làm số này bị bình phương: số điều kiện $$10^6$$ trở thành $$10^{12}$$. Một số float64, kiểu số 64 bit thường dùng trong code khoa học, chỉ giữ được khoảng 16 chữ số, nên có thể mất tới 12 chữ số và chỉ còn khoảng 4 chữ số đáng tin. Khi viết code, hãy dùng một bộ giải bình phương tối thiểu, chẳng hạn `numpy.linalg.lstsq`, thay vì tính nghịch đảo. Các bộ giải này tách chính $$X$$ thành những ma trận đơn giản hơn, bằng SVD hoặc phân rã QR (một ma trận trực giao nhân một ma trận tam giác), và không bao giờ lập $$X^\top X$$.

[[Regularization|Ridge]] regression xử lý chính sự gần suy biến đó. Nó cộng thêm một khoản phạt $$\lambda \lVert \theta \rVert^2$$ vào tổng bình phương $$\lVert X\theta - y \rVert^2$$, trong đó số $$\lambda > 0$$ (lambda) quyết định các trọng số lớn bị phạt nặng đến đâu. Lặp lại phép tính gradient, ta được $$\hat\theta = (X^\top X + \lambda I)^{-1} X^\top y$$, trong đó $$I$$ là ma trận đơn vị. Cộng $$\lambda I$$ làm mọi trị riêng của $$X^\top X$$ tăng thêm $$\lambda$$. Trước đó chúng ít nhất bằng 0, nên giờ tất cả đều ít nhất bằng $$\lambda$$, và một ma trận không có trị riêng nào bằng 0 thì luôn có nghịch đảo.

## Viên gạch cho những mô hình lớn hơn {#a-building-block-for-bigger-models}

Linear regression xuất hiện trở lại nhiều lần bên trong các mô hình lớn hơn. Một [[Neural Networks|mạng nơ-ron]] dự đoán một con số thường kết thúc bằng một tổng có trọng số như ở đây, nhưng các lớp trước đó tự tính ra các đặc trưng từ dữ liệu thay vì nhận chúng có sẵn. [[Principal Component Analysis]] cũng tìm đường thẳng (hoặc mặt phẳng) gần các điểm nhất, nhưng đo khoảng cách theo phương vuông góc với đường đó thay vì theo phương thẳng đứng. Còn [[Logistic Regression]], bài tiếp theo, giữ nguyên tổng có trọng số nhưng dự đoán một câu trả lời có/không. Giá trị mục tiêu của nó tuân theo phân phối Bernoulli (tung một đồng xu có xác suất $$p$$) thay vì phân phối Gauss.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Hãy khớp một đường thẳng bình phương tối thiểu cho các điểm $$(0, 1), (1, 2), (2, 6)$$ và kiểm tra rằng các phần dư trực giao với cả hai cột của $$X$$.</summary>

Dùng cách tính nhanh cho một đặc trưng. Các trung bình là $$\bar x = (0 + 1 + 2)/3 = 1$$ và $$\bar y = (1 + 2 + 6)/3 = 3$$. Hệ số góc là $$\frac{(-1)(-2) + (0)(-1) + (1)(3)}{1 + 0 + 1} = \frac{5}{2} = 2.5$$, và hệ số chặn là $$\bar y - 2.5\,\bar x = 3 - 2.5 = 0.5$$. Đường thẳng $$0.5 + 2.5x$$ dự đoán $$0.5, 3, 5.5$$, nên các phần dư là $$1 - 0.5 = 0.5$$, $$2 - 3 = -1$$ và $$6 - 5.5 = 0.5$$. Tích vô hướng của chúng với cột toàn số 1 là $$0.5 - 1 + 0.5 = 0$$, và với cột $$x$$ là $$0 \times 0.5 + 1 \times (-1) + 2 \times 0.5 = 0$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao phần dư của bình phương tối thiểu phải trực giao với mọi cột đặc trưng?</summary>

Các dự đoán $$X\theta$$ là những tổng có trọng số của các cột của $$X$$, và gộp lại chúng lấp đầy một không gian phẳng, gọi là không gian cột. Điểm của một không gian phẳng gần $$y$$ nhất là điểm mà đoạn nối, tức vector phần dư, gặp không gian đó theo góc vuông. Nếu phần dư vẫn còn tích vô hướng khác 0 với một cột đặc trưng nào đó, thay đổi $$\theta_j$$ của đặc trưng ấy một chút sẽ làm phần dư ngắn lại. Viết "mọi tích vô hướng đều bằng 0" thành một phương trình, $$X^\top(y - X\hat\theta) = 0$$, ta được chính hệ phương trình chuẩn (xem [Góc nhìn hình học](#the-geometric-view)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"Linear regression chỉ khớp được đường thẳng." Có đúng không?</summary>

Không. "Tuyến tính" nghĩa là dự đoán là một tổng có trọng số, với trọng số là các tham số $$\theta$$; còn các đặc trưng có thể là những hàm cong của $$x$$. Với các đặc trưng $$1, x, x^2, x^3$$, mô hình là đường cong bậc ba $$\theta_0 + \theta_1 x + \theta_2 x^2 + \theta_3 x^3$$. Mỗi đặc trưng là một cột của $$X$$, và vẫn hệ phương trình chuẩn đó cho ta $$\theta$$ tốt nhất; các đường cong đa thức trong bài [[Overfitting and Generalization]] được khớp theo cách này.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình có hệ số chặn dùng hai đặc trưng: nhiệt độ theo °C và cũng nhiệt độ đó theo °F. Hệ phương trình chuẩn gặp chuyện gì, và bạn có thể làm gì?</summary>

Nhiệt độ $$C$$ độ Celsius bằng $$F = 1.8\,C + 32$$ độ Fahrenheit. Vậy cột °F bằng 1.8 lần cột °C cộng 32 lần cột toàn số 1, và nó không mang thêm điều gì mới. Các cột không độc lập tuyến tính, $$X^\top X$$ không có nghịch đảo, và có vô số $$\theta$$ khớp tốt như nhau. Hãy bỏ một trong hai cột nhiệt độ. Hoặc dùng giả nghịch đảo, vốn chọn $$\theta$$ ngắn nhất trong số đó, hoặc thêm phạt ridge, vì $$X^\top X + \lambda I$$ có nghịch đảo.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn có một triệu đặc trưng và mười triệu mẫu. Vì sao nên khớp bằng gradient descent thay vì nghiệm dạng đóng?</summary>

Ở đây $$d = 10^6$$ và $$n = 10^7$$. Nghiệm dạng đóng cần $$X^\top X$$, tốn khoảng $$n d^2 = 10^7 \cdot 10^{12} = 10^{19}$$ phép tính và là một ma trận có $$10^6 \times 10^6 = 10^{12}$$ phần tử. Giải hệ tốn thêm khoảng $$d^3 = 10^{18}$$. Một bước gradient tốn khoảng $$nd = 10^{13}$$, ít hơn một triệu lần so với việc lập $$X^\top X$$, còn một mini-batch gồm 100 mẫu tốn khoảng $$100\,d = 10^8$$. Vì loss lồi, các bước này dẫn đến cùng mức loss thấp nhất.

</details>

## Tìm hiểu thêm {#learn-more}

- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): Phần I, linear regression (LMS, hệ phương trình chuẩn, cách giải thích theo xác suất).
- [An Introduction to Statistical Learning](https://www.statlearning.com/), chương 3 "Linear Regression".
- [Mathematics for Machine Learning](https://mml-book.github.io/), chương 9 "Linear Regression" (MLE, MAP và góc nhìn Bayes, kèm hình ảnh phép chiếu).
- [Dive into Deep Learning](https://d2l.ai/): chương "Linear Regression", để xem cách cài đặt bằng SGD theo mini-batch.
