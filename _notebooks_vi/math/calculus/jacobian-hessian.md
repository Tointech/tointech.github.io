---
title: "Jacobian, Hessian and Matrix Calculus"
subtitle: "Jacobian, Hessian và giải tích ma trận"
updated: 2027-01-01
order: 4
tags: [calculus, linear-algebra]
aliases: [Jacobian and Hessian, Matrix Calculus, Jacobian, Hessian]
---

> **Vì sao quan trọng?** Một lớp (layer) biến một vector thành một vector, và các trọng số của nó tạo thành một ma trận, nên đạo hàm của nó cũng là ma trận. Ma trận Jacobian là đạo hàm của cả một lớp (backpropagation là một chuỗi phép nhân các ma trận Jacobian), giải tích ma trận cho ta gradient theo một ma trận trọng số (hai phép nhân ma trận trong mọi backward pass), còn ma trận Hessian là độ cong của loss, giải thích vì sao việc huấn luyện đi nhanh theo một số hướng nhưng lại chậm theo những hướng khác.

**Cần biết trước:** [[Partial Derivatives and Gradients]] · [[Chain Rule]] · [[Matrices]] · [[Eigenvalues and Eigenvectors]]<br>**Đọc tiếp:** [[Taylor Series]] · [[Backpropagation]] · [[Linear Regression]] · [[Convexity]] · [[Momentum and Adam]]
{: .nb-path}

## Từ độ dốc đến gradient đến ma trận Jacobian {#from-slope-to-gradient-to-jacobian}

Đạo hàm là xấp xỉ tuyến tính tốt nhất của một hàm ở gần một điểm. Với một đầu vào và một đầu ra, xấp xỉ đó là một con số (độ dốc). Với $$n$$ đầu vào và một đầu ra, nó là một vector (gradient). Với $$n$$ đầu vào và $$m$$ đầu ra, nó phải là một ánh xạ tuyến tính từ $$\mathbb{R}^n$$ vào $$\mathbb{R}^m$$. Ánh xạ đó là một ma trận, gọi là **ma trận Jacobian**.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/jacobian-hessian.svg" alt="" width="120" height="84">
<div markdown="1">

**Dưới kính lúp.** Một hàm số bẻ cong một lưới ô vuông ngay ngắn. Bây giờ hãy phóng to vào một điểm, mỗi lúc một gần hơn. Các đường có còn cong không?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="jacobian" data-config='{"p":[-2,1]}'></div>
<figcaption>Bấm nút Phóng to. Trái: một ô vuông nhỏ quanh điểm (−2, 1). Phải: hình mà ánh xạ cong f(x, y) = (x + sin y, y + sin x) biến nó thành. Lưới nét đứt màu cam là hình mà chỉ một ma trận J biến nó thành.</figcaption>
</figure>

Bạn thấy gì?

- **Nhìn từ xa, các đường bị cong**, và hai lưới khác nhau rõ rệt.
- **Nhìn thật gần, chúng thẳng, song song và cách đều.** Đó đúng là điều một ma trận làm với một lưới.
- **Mỗi điểm có ma trận riêng.** Chọn điểm khác thì J thay đổi.

## Ma trận Jacobian của một lớp {#the-jacobian-of-a-layer}

Với $$f: \mathbb{R}^n \to \mathbb{R}^m$$, ma trận Jacobian là ma trận $$m \times n$$ gồm mọi đạo hàm riêng bậc nhất,

$$
J_{ij} = \frac{\partial f_i}{\partial x_j}, \qquad f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + J\,\mathbf{h}.
$$

Hàng $$i$$ là gradient của đầu ra $$i$$; cột $$j$$ cho biết mọi đầu ra phản ứng thế nào với đầu vào $$j$$.

Lấy ánh xạ trong hình ở trên, $$f(x, y) = (x + \sin y,\ y + \sin x)$$, tại điểm $$(-2, 1)$$. Hàng đầu chứa các đạo hàm của $$x + \sin y$$, hàng thứ hai chứa các đạo hàm của $$y + \sin x$$:

$$
J = \begin{bmatrix} 1 & \cos y \\ \cos x & 1 \end{bmatrix} \approx \begin{bmatrix} 1 & 0.54 \\ -0.42 & 1 \end{bmatrix} .
$$

Giờ hãy dịch một bước $$\mathbf{h} = (0.01, 0.02)$$. Ma trận dự đoán các đầu ra thay đổi $$J\mathbf{h} \approx (0.0208, 0.0158)$$. Thay đổi thật là $$(0.0206, 0.0159)$$.

Ba ma trận Jacobian bạn gặp trong mọi mạng:

- **Lớp tuyến tính** $$\mathbf{y} = W\mathbf{x} + \mathbf{b}$$: $$J = W$$. Một ánh xạ tuyến tính chính là xấp xỉ tuyến tính tốt nhất của chính nó.
- **Hàm kích hoạt theo từng phần tử** như ReLU: đầu ra $$i$$ chỉ phụ thuộc vào đầu vào $$i$$, nên $$J$$ là ma trận đường chéo, bằng $$1$$ ở chỗ $$x_i > 0$$ và bằng $$0$$ ở những chỗ khác.
- **Softmax** $$\mathbf{s} = \mathrm{softmax}(\mathbf{z})$$, hàm biến các điểm số $$\mathbf{z}$$ thành các xác suất $$\mathbf{s}$$: $$\partial s_i / \partial z_j = s_i(\delta_{ij} - s_j)$$, trong đó $$\delta_{ij}$$ bằng 1 nếu $$i = j$$ và bằng 0 trong các trường hợp còn lại. Viết thành ma trận, $$J = \mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$$. Mọi đầu ra đều phụ thuộc vào mọi đầu vào, vì các xác suất phải có tổng bằng 1.

### Tính ma trận Jacobian của softmax {#deriving-the-softmax-jacobian}

Tăng một điểm số thì phần của chính nó tăng lên, nhưng mọi phần khác phải giảm đi, vì các phần luôn cộng lại bằng 1. Công thức $$s_i\delta_{ij} - s_i s_j$$ nói đúng điều này. Với các phần $$(0.7, 0.2, 0.1)$$, khi tăng điểm số thứ nhất, chúng thay đổi với tốc độ $$0.7 - 0.7 \cdot 0.7 = 0.21$$, $$-0.2 \cdot 0.7 = -0.14$$ và $$-0.1 \cdot 0.7 = -0.07$$, cộng lại bằng 0.

<details class="nb-more" markdown="1">
<summary markdown="span">Phép suy ra, hai phép kiểm tra và mối liên hệ với cross-entropy</summary>

Viết $$s_i = e^{z_i} / S$$ với hằng số chuẩn hóa $$S = \sum_k e^{z_k}$$. Để ý rằng $$\partial S / \partial z_j = e^{z_j}$$. Áp dụng quy tắc đạo hàm của thương $$(u/v)' = (u'v - uv')/v^2$$ với $$u = e^{z_i}$$, $$v = S$$:

$$
\frac{\partial s_i}{\partial z_j} = \frac{\delta_{ij}\, e^{z_i}\, S - e^{z_i}\, e^{z_j}}{S^2}
$$

$$
= \delta_{ij}\, \frac{e^{z_i}}{S} - \frac{e^{z_i}}{S}\cdot\frac{e^{z_j}}{S} = s_i\, \delta_{ij} - s_i s_j .
$$

Ở đây $$\delta_{ij}$$ bằng 1 nếu $$i = j$$ và bằng 0 trong các trường hợp còn lại: tử số của $$s_i$$ chỉ phụ thuộc vào $$z_i$$, nhưng mẫu số dùng chung thì phụ thuộc vào mọi $$z_j$$. Từ công thức này có hai phép kiểm tra nhanh. Tổng mỗi cột bằng 0 ($$\sum_i (s_i\delta_{ij} - s_i s_j) = s_j - s_j = 0$$): các xác suất luôn cộng lại bằng 1, nên tổng các thay đổi của chúng bằng 0. Tổng mỗi hàng cũng bằng 0: cộng cùng một hằng số vào mọi logit không làm softmax thay đổi. Phần thưởng xuất hiện khi theo sau softmax là cross-entropy với một nhãn one-hot $$\mathbf{y}$$: tích vector–Jacobian rút gọn thành $$\partial L / \partial \mathbf{z} = \mathbf{s} - \mathbf{y}$$, gradient gọn gàng được dùng trong [[Softmax]] và [[Logistic Regression]].

</details>

## Backpropagation nhân các ma trận Jacobian mà không cần dựng chúng ra {#backpropagation-multiplies-jacobians-without-building-them}

**Vấn đề: ma trận Jacobian rất lớn.** Một lớp ReLU có 4096 đầu vào và 4096 đầu ra có ma trận Jacobian với $$4096^2 \approx 16.8$$ triệu phần tử, và tất cả trừ 4096 phần tử đều bằng 0. Dựng một ma trận như vậy cho mọi lớp rồi nhân hết chúng với nhau thì rất lãng phí.

**Chỉ cần một hàng.** Với một hàm hợp, các ma trận Jacobian nhân với nhau: $$J_{f \circ g}(\mathbf{x}) = J_f(g(\mathbf{x}))\, J_g(\mathbf{x})$$. Đó là phép cộng theo các đường đi của [[Chain Rule|quy tắc chuỗi]], được thực hiện bằng phép nhân ma trận. Khi hàm cuối cùng là một loss vô hướng $$L$$, thừa số ngoài cùng bên trái là một vector hàng $$\partial L / \partial \mathbf{y}$$. Một hàng nhân một ma trận lại là một hàng, nên nếu bắt đầu từ loss, bạn luôn chỉ phải mang theo một hàng. Mỗi bước là một tích $$\frac{\partial L}{\partial \mathbf{y}} J$$, gọi là **tích vector–Jacobian** (vector–Jacobian product).

**Mỗi lớp có một cách tính tắt cho tích của nó**, nên không bao giờ phải dựng ma trận $$J$$:

- **ReLU:** giữ các phần tử của hàng ở những chỗ đầu vào dương và cho các phần tử khác bằng 0. Với đầu vào $$(0.5, -2, 1)$$, hàng $$(3, -1, 2)$$ trở thành $$(3, 0, 2)$$.
- **Lớp tuyến tính:** nhân với $$W$$, ma trận mà lớp đã lưu sẵn.

[[Backpropagation]] tính đúng những tích này, đi ngược từ loss.

**Hàng hay cột?** Vì mỗi đầu ra ứng với một hàng, đạo hàm của một loss vô hướng là một hàng $$1 \times n$$, và quy tắc chuỗi được viết là $$\frac{\partial L}{\partial \mathbf{x}} = \frac{\partial L}{\partial \mathbf{y}} J$$. Với lớp tuyến tính, đó là $$\boldsymbol\delta^\top W$$, trong đó $$\boldsymbol\delta$$ là vector cột gồm các số $$\partial L / \partial y_i$$. Gradient thường được lưu thành cột, nên phần lớn thời gian bạn sẽ gặp dạng chuyển vị, $$\nabla_{\mathbf{x}} L = J^\top \nabla_{\mathbf{y}} L$$, ở đây là $$W^\top \boldsymbol\delta$$. Mỗi sách viết một kiểu: Mathematics for Machine Learning viết gradient thành hàng, Deep Learning book viết thành cột. Các con số vẫn như nhau, nên hãy kiểm tra shape trước khi chép một đẳng thức. Từ đây trở đi, gradient là vector cột.

## Gradient theo một ma trận trọng số {#gradients-with-respect-to-a-weight-matrix}

Với một loss vô hướng $$L$$ và một ma trận trọng số $$W \in \mathbb{R}^{m \times n}$$, gradient $$\partial L / \partial W$$ là ma trận $$m \times n$$ gồm các đạo hàm riêng $$\partial L / \partial W_{ij}$$ — **có cùng kích thước (shape) với $$W$$** (đó chính là thứ mà `W.grad` lưu). Chỉ cần kiểm tra shape là bắt được phần lớn lỗi. Vài đẳng thức sau là đủ cho hầu hết các phép tính (vector cột, $$A$$ là ma trận hằng):

$$
\nabla_{\mathbf{x}}\, (\mathbf{a}^\top \mathbf{x}) = \mathbf{a}, \qquad
\nabla_{\mathbf{x}}\, (\mathbf{x}^\top A \mathbf{x}) = (A + A^\top)\,\mathbf{x}, \qquad
\nabla_{\mathbf{x}}\, \lVert A\mathbf{x} - \mathbf{b} \rVert^2 = 2A^\top (A\mathbf{x} - \mathbf{b}).
$$

### Các đẳng thức này từ đâu ra {#where-the-identities-come-from}

Mỗi đẳng thức chỉ là các đạo hàm riêng quen thuộc, viết thành tổng rồi gói lại thành ma trận. Đẳng thức ở giữa là phiên bản nhiều biến của một quy tắc bạn đã biết, $$\frac{d}{dx} a x^2 = 2ax$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Ba phép suy ra</summary>

Đẳng thức thứ nhất: $$\mathbf{a}^\top \mathbf{x} = \sum_i a_i x_i$$, nên $$\partial / \partial x_k = a_k$$. Với đẳng thức thứ hai, hãy viết tổng kép

$$
\mathbf{x}^\top A \mathbf{x} = \sum_i \sum_j x_i\, A_{ij}\, x_j .
$$

Biến $$x_k$$ xuất hiện trong hai loại số hạng: những số hạng có $$i = k$$, đóng góp $$\sum_j A_{kj} x_j = (A\mathbf{x})_k$$, và những số hạng có $$j = k$$, đóng góp $$\sum_i x_i A_{ik} = (A^\top \mathbf{x})_k$$. (Số hạng có $$i = j = k$$ là $$A_{kk} x_k^2$$, với đạo hàm $$2A_{kk}x_k$$ được chia đôi cho hai loại.) Vậy

$$
\frac{\partial}{\partial x_k}\, \mathbf{x}^\top A \mathbf{x} = (A\mathbf{x})_k + (A^\top \mathbf{x})_k
\quad\Longrightarrow\quad
\nabla_{\mathbf{x}}\, (\mathbf{x}^\top A \mathbf{x}) = (A + A^\top)\,\mathbf{x},
$$

và bằng $$2A\mathbf{x}$$ khi $$A$$ đối xứng. Đẳng thức thứ ba suy ra từ hai đẳng thức đầu. Khai triển bình phương:

$$
\lVert A\mathbf{x} - \mathbf{b} \rVert^2 = \mathbf{x}^\top (A^\top A)\, \mathbf{x} - 2\, (A^\top \mathbf{b})^\top \mathbf{x} + \mathbf{b}^\top \mathbf{b} .
$$

Số hạng đầu là một dạng toàn phương với ma trận đối xứng $$A^\top A$$ (gradient $$2A^\top A\mathbf{x}$$), số hạng thứ hai là tuyến tính (gradient $$-2A^\top \mathbf{b}$$), số hạng thứ ba là hằng số. Cộng lại ta được $$2A^\top (A\mathbf{x} - \mathbf{b})$$, đúng kết quả mà [[Partial Derivatives and Gradients]] tính từng phần tử một cho bài toán bình phương tối thiểu.

</details>

### Một lớp tuyến tính bên trong mạng {#a-linear-layer-inside-a-network}

Cho $$\mathbf{y} = W\mathbf{x}$$ và cho $$\boldsymbol\delta = \partial L / \partial \mathbf{y}$$ được truyền xuống từ các lớp phía trên. Vì $$y_i = \sum_j W_{ij} x_j$$, trọng số $$W_{ij}$$ chỉ tác động lên $$y_i$$, với độ dốc $$x_j$$, nên $$\partial L / \partial W_{ij} = \delta_i x_j$$. Ở dạng ma trận:

$$
\frac{\partial L}{\partial W} = \boldsymbol\delta\, \mathbf{x}^\top \ (m \times n), \qquad
\frac{\partial L}{\partial \mathbf{x}} = W^\top \boldsymbol\delta \ (n).
$$

Với một batch lưu theo hàng, $$Y = X W^\top$$ với $$X \in \mathbb{R}^{B \times n}$$, lập luận tương tự cho $$\partial L / \partial W = \Delta^\top X$$ và $$\partial L / \partial X = \Delta W$$, trong đó các hàng của $$\Delta$$ là các $$\boldsymbol\delta$$. Đây là hai phép nhân ma trận trong mọi backward pass, và chỉ cần cho các shape khớp nhau là gần như suy ra được công thức.

<figure class="nb-fig">
<svg viewBox="0 0 470 205" width="470" role="img" aria-label="Tích ngoài của cột delta 3 x 1 và hàng x chuyển vị 1 x 2 cho ra gradient 3 x 2, cùng shape với W">
<rect class="fm cm thin" x="30" y="50" width="30" height="90"/>
<line class="cm thin" x1="30" y1="80" x2="60" y2="80"/>
<line class="cm thin" x1="30" y1="110" x2="60" y2="110"/>
<text class="t tc" x="45" y="70">1</text>
<text class="t tc" x="45" y="100">−2</text>
<text class="t tc" x="45" y="130">0</text>
<text class="tb tc" x="45" y="30">δ</text>
<text class="ts tc" x="45" y="44">3×1</text>
<text class="t tc" x="80" y="100">×</text>
<rect class="fm cm thin" x="100" y="80" width="60" height="30"/>
<line class="cm thin" x1="130" y1="80" x2="130" y2="110"/>
<text class="t tc" x="115" y="100">1</text>
<text class="t tc" x="145" y="100">2</text>
<text class="tb tc" x="130" y="60">xᵀ</text>
<text class="ts tc" x="130" y="74">1×2</text>
<text class="t tc" x="185" y="100">=</text>
<rect class="f2" fill-opacity="0.18" x="210" y="50" width="60" height="90"/>
<rect class="c2" x="210" y="50" width="60" height="90"/>
<line class="c2 thin" x1="240" y1="50" x2="240" y2="140"/>
<line class="c2 thin" x1="210" y1="80" x2="270" y2="80"/>
<line class="c2 thin" x1="210" y1="110" x2="270" y2="110"/>
<text class="t tc" x="225" y="70">1</text>
<text class="t tc" x="255" y="70">2</text>
<text class="t tc" x="225" y="100">−2</text>
<text class="t tc" x="255" y="100">−4</text>
<text class="t tc" x="225" y="130">0</text>
<text class="t tc" x="255" y="130">0</text>
<text class="tb tc" x="240" y="30">∂L/∂W</text>
<text class="ts tc" x="240" y="44">3×2</text>
<rect class="f1" fill-opacity="0.18" x="350" y="50" width="60" height="90"/>
<rect class="c1" x="350" y="50" width="60" height="90"/>
<line class="c1 thin" x1="380" y1="50" x2="380" y2="140"/>
<line class="c1 thin" x1="350" y1="80" x2="410" y2="80"/>
<line class="c1 thin" x1="350" y1="110" x2="410" y2="110"/>
<text class="t tc" x="365" y="70">1</text>
<text class="t tc" x="395" y="70">2</text>
<text class="t tc" x="365" y="100">0</text>
<text class="t tc" x="395" y="100">−1</text>
<text class="t tc" x="365" y="130">3</text>
<text class="t tc" x="395" y="130">1</text>
<text class="tb tc" x="380" y="30">W</text>
<text class="ts tc" x="380" y="44">3×2</text>
<text class="ts tc" x="310" y="100">cùng shape</text>
<text class="ts tc" x="235" y="172">phần tử (i, j) của gradient là δᵢ · xⱼ: phần lỗi quy cho đầu ra i,</text>
<text class="ts tc" x="235" y="188">nhân với độ mạnh của đầu vào j khi chảy qua Wᵢⱼ</text>
</svg>
<figcaption>Hình 1. Gradient theo trọng số của một lớp tuyến tính là một tích ngoài (outer product): một cột δ kích thước 3×1 nhân với một hàng xᵀ kích thước 1×2 cho ra một ma trận 3×2, đúng bằng shape của W. Các con số lấy từ phép tính tay bên dưới.</figcaption>
</figure>

### Tính tay gradient của một lớp tuyến tính {#a-linear-layers-gradients-by-hand}

Các con số trong Hình 1. Cho

$$
W = \begin{bmatrix} 1 & 2 \\ 0 & -1 \\ 3 & 1 \end{bmatrix}, \qquad \mathbf{x} = \begin{bmatrix} 1 \\ 2 \end{bmatrix}, \qquad L = \tfrac12 \lVert W\mathbf{x} - \mathbf{t} \rVert^2, \quad \mathbf{t} = (4, 0, 5).
$$

- Lượt xuôi: $$\mathbf{y} = W\mathbf{x} = (5, -2, 5)$$ và $$L = \tfrac12 (1 + 4 + 0) = 2.5$$.
- Từ phía trên truyền xuống: $$\boldsymbol\delta = \mathbf{y} - \mathbf{t} = (1, -2, 0)$$.
- Trọng số: $$\partial L / \partial W = \boldsymbol\delta \mathbf{x}^\top = \begin{bmatrix} 1 & 2 \\ -2 & -4 \\ 0 & 0 \end{bmatrix}$$. Hàng cuối bằng 0: đầu ra 3 đã đúng rồi, nên các trọng số của nó không bị quy lỗi.
- Đầu vào: $$\partial L / \partial \mathbf{x} = W^\top \boldsymbol\delta$$ $$= (1 \cdot 1 + 0 \cdot (-2) + 3 \cdot 0,\ 2 \cdot 1 + (-1)(-2) + 1 \cdot 0)$$ $$= (1, 4)$$.
- Kiểm tra một phần tử: tăng $$W_{21}$$ từ 0 lên 0.001. Khi đó $$y_2 = -1.999$$, $$L = \tfrac12 (1 + 3.996001) = 2.4980005$$, và độ dốc là $$-0.0019995 / 0.001 \approx -2$$, đúng phần tử $$(2, 1)$$. ✓

## Ma trận Hessian {#the-hessian-matrix}

Lấy đạo hàm thêm một bậc nữa cho loss vô hướng: bản thân gradient thay đổi thế nào khi bạn di chuyển? Câu trả lời lại là một ma trận, **ma trận Hessian**. Nó đo độ cong: một cái bát dốc theo một hướng và phẳng theo hướng khác có các trị riêng Hessian rất khác nhau, và gradient descent gặp khó trên đó.

Với một hàm vô hướng $$f(\mathbf{x})$$, ma trận Hessian là ma trận $$n \times n$$ gồm các đạo hàm riêng bậc hai — tức ma trận Jacobian của gradient:

$$
H_{ij} = \frac{\partial^2 f}{\partial x_i\, \partial x_j}, \qquad
f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h} + \tfrac12\, \mathbf{h}^\top H\, \mathbf{h}.
$$

Với các hàm trơn, thứ tự lấy đạo hàm không quan trọng, nên $$H$$ đối xứng, có các trị riêng thực và các [[Eigenvalues and Eigenvectors|vector riêng]] trực giao. Ba mục tiếp theo nói về ý nghĩa của các trị riêng đó.

### Cực tiểu, cực đại hay điểm yên ngựa {#minimum-maximum-or-saddle}

Tại một điểm có gradient bằng 0, số hạng tuyến tính biến mất và chỉ riêng ma trận Hessian quyết định chuyện gì xảy ra ở lân cận: $$f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \tfrac12\, \mathbf{h}^\top H\, \mathbf{h}$$. Viết trong hệ tọa độ vector riêng $$\mathbf{y}$$ của $$H$$, dạng toàn phương trở thành $$\mathbf{h}^\top H \mathbf{h} = \sum_i \lambda_i y_i^2$$ ([[Eigenvalues and Eigenvectors]]), nên mỗi trị riêng là **độ cong** dọc theo vector riêng của nó.

- Mọi trị riêng đều dương: mọi hướng đều cong lên, như một cái bát, nên điểm đó là cực tiểu cục bộ. Mọi trị riêng đều âm: cực đại.
- Dấu lẫn lộn: một **điểm yên ngựa** (saddle point), như với $$f = x^2 - y^2$$ có $$H = \mathrm{diag}(2, -2)$$, cong lên theo $$x$$ và cong xuống theo $$y$$.
- Có trị riêng bằng 0: có những hướng phẳng, ở đó phép kiểm tra bậc hai không kết luận được.

### Vì sao số điều kiện lớn làm gradient descent chậm lại {#why-a-large-condition-number-slows-gradient-descent}

**Cái bát và hẻm núi.** Có hai thung lũng: một cái tròn như cái bát, một cái dài và hẹp như hẻm núi. Bạn đi xuống theo cùng một quy tắc chọn độ dài bước. Ở thung lũng nào bạn tới đáy sớm hơn?

**Số điều kiện** (condition number) $$\kappa = \lambda_{\max} / \lambda_{\min}$$ đo cái bát bị kéo dài đến mức nào. Để thấy chính xác tác động của nó, hãy chạy gradient descent trên một cái bát bậc hai có cực tiểu tại $$\mathbf{0}$$:

$$
f(\mathbf{x}) = \tfrac12\, \mathbf{x}^\top H \mathbf{x}, \qquad \nabla f(\mathbf{x}) = H\mathbf{x} .
$$

Hãy nhìn dọc theo từng vector riêng một. Ở đó bài toán chỉ có một biến, và mỗi bước nhân khoảng cách còn lại với cùng một con số, $$1 - \eta\lambda_i$$.

**Một ví dụ.** Cho độ cong bằng 1 theo hướng phẳng và bằng 10 theo hướng dốc, và bắt đầu ở khoảng cách 1 so với cực tiểu theo cả hai hướng. Mỗi learning rate cho kết quả như sau:

| $$\eta$$ | Hướng phẳng: mỗi bước nhân với | Hướng dốc: mỗi bước nhân với | Khoảng cách sau 10 bước (phẳng, dốc) |
| --- | --- | --- | --- |
| 0.05 | 0.95 | 0.5 | 0.60, 0.001 |
| 0.18 | 0.82 | −0.8 | 0.14, 0.11 |
| 0.25 | 0.75 | −1.5 | 0.06, 57.7 |

Với $$\eta = 0.05$$, hướng dốc xong rất nhanh, nhưng hướng phẳng hầu như chưa nhúc nhích. Với $$\eta = 0.25$$, hướng phẳng đi nhanh hơn, nhưng hướng dốc lại tăng vọt ra xa. Một learning rate phải dùng chung cho cả hai hướng, và độ cong càng chênh lệch thì thỏa hiệp càng tệ.

**Trường hợp tổng quát.** Bảng trên đến từ một phép tính ngắn.

Một bước với learning rate $$\eta$$ là

$$
\mathbf{x}_{t+1} = \mathbf{x}_t - \eta H \mathbf{x}_t = (I - \eta H)\, \mathbf{x}_t .
$$

Trong hệ tọa độ vector riêng của $$H$$, ma trận này là ma trận đường chéo, nên bài toán tách thành các bài toán một chiều độc lập. Tọa độ $$y_i$$ dọc theo vector riêng $$i$$ biến đổi theo

$$
y_{i,t+1} = (1 - \eta \lambda_i)\, y_{i,t}, \qquad \text{so} \qquad y_{i,t} = (1 - \eta \lambda_i)^t\, y_{i,0} .
$$

Thừa số $$1 - \eta\lambda_i$$ cho biết điều gì xảy ra theo từng hướng:

- **Ổn định.** Mọi tọa độ chỉ co lại nếu $$\lvert 1 - \eta \lambda_i \rvert < 1$$, tức là $$0 < \eta < 2/\lambda_i$$, với mọi $$i$$. Hướng dốc nhất đặt ra giới hạn chặt nhất: $$\eta < 2/\lambda_{\max}$$.
- **Zig-zag.** Nếu $$\eta\lambda_{\max} > 1$$, thừa số của hướng dốc là số âm: điểm lặp vọt quá và đổi phía sau mỗi bước.
- **Bò chậm.** Hướng phẳng nhất co lại theo thừa số $$1 - \eta\lambda_{\min}$$ mỗi bước. Với $$\eta$$ vừa dưới $$2/\lambda_{\max}$$, thừa số đó chỉ nhỉnh hơn $$1 - 2\lambda_{\min}/\lambda_{\max} = 1 - 2/\kappa$$ một chút: rất gần 1 khi $$\kappa$$ lớn.

Learning rate cố định tốt nhất cân bằng hai đầu: $$\eta = 2/(\lambda_{\min} + \lambda_{\max})$$, khi đó hướng phẳng nhất và hướng dốc nhất co lại theo cùng một thừa số, có độ lớn $$(\kappa - 1)/(\kappa + 1)$$. Ngay cả với lựa chọn tốt nhất này, $$\kappa$$ lớn vẫn chậm:

- Với $$\kappa = 10$$, thừa số là $$9/11 \approx 0.82$$, và để giảm sai số 100 lần cần khoảng 23 bước.
- Với $$\kappa = 1000$$, thừa số là $$0.998$$, và cần khoảng 2,300 bước.

Một bài toán có $$\kappa$$ lớn được gọi là có **điều kiện xấu** (ill-conditioned). Việc chuẩn hóa đầu vào, các lớp chuẩn hóa (normalization layer) và phép co giãn theo từng tọa độ của [[Momentum and Adam|Adam]] đều một phần nhằm làm $$\kappa$$ hiệu dụng nhỏ đi.

<figure class="nb-fig">
<div class="nb-widget" data-widget="gradient-descent" data-config='{"a":1,"b":10,"lr":0.18,"momentum":0,"steps":30,"start":[-4,2]}'></div>
<figcaption>Thử xem: f(x, y) = ½(x² + 10y²) có ma trận Hessian diag(1, 10) và số điều kiện 10. Gradient descent phải giữ η dưới 2/10 = 0.2 để ổn định theo hướng y dốc; η = 0.18 gần với bước cố định tốt nhất 2/11: sai số theo y đổi dấu và chỉ còn 0.8 lần sau mỗi bước, sai số theo x còn 0.82 lần, nên không hướng nào đi nhanh hơn được mà không làm hướng kia chậm lại. Giảm η thì hết zig-zag nhưng x lại bò còn chậm hơn; thêm momentum để tăng tốc theo hướng phẳng.</figcaption>
</figure>

### Phương pháp Newton, và vì sao học sâu không dùng nó {#newtons-method-and-why-deep-learning-does-without-it}

**Phương pháp Newton** nhảy thẳng tới cực tiểu của xấp xỉ bậc hai, $$\mathbf{h} = -H^{-1} \nabla f$$. (Điểm đó chỉ là cực tiểu nếu mọi trị riêng của $$H$$ đều dương; nếu không, nó là điểm yên ngựa hoặc cực đại, xem [[Taylor Series]].) Trên một cái bát bậc hai, nó đáp đúng vào cực tiểu chỉ sau một bước, bất kể $$\kappa$$ là bao nhiêu. Tuy nhiên, với một mạng có $$n$$ tham số, $$H$$ có $$n^2$$ phần tử ($$10^{18}$$ với một tỷ tham số), nên học sâu dùng các phương pháp bậc nhất, còn [[Momentum and Adam]] thêm một phép co giãn rẻ theo từng tọa độ để thay cho độ cong thật.

Thứ bạn vẫn tính được là tích của $$H$$ với một vector. Ma trận Hessian là ma trận Jacobian của gradient, nên một bước nhỏ theo $$\mathbf{v}$$ làm gradient thay đổi như sau:

$$
\nabla f(\mathbf{x} + \epsilon \mathbf{v}) \approx \nabla f(\mathbf{x}) + \epsilon H\mathbf{v} .
$$

Vì vậy **tích Hessian–vector** (Hessian–vector product) $$H\mathbf{v}$$ cho biết gradient thay đổi thế nào khi bạn đi theo $$\mathbf{v}$$. Vi phân tự động (automatic differentiation) tính nó chính xác, với chi phí chỉ gấp vài lần chi phí tính một gradient, và không bao giờ phải lưu $$H$$.

Chừng đó là đủ để tìm $$\lambda_{\max}$$, con số quyết định learning rate ổn định lớn nhất, kể cả với một mạng lớn. Cách làm là power iteration ([[Eigenvalues and Eigenvectors]]):

1. Bắt đầu từ một vector ngẫu nhiên và lặp lại $$\mathbf{v} \leftarrow H\mathbf{v} / \lVert H\mathbf{v} \rVert$$. Cách này tìm ra trị riêng có trị tuyệt đối lớn nhất.
2. Nếu nó dương thì đó là $$\lambda_{\max}$$, và bạn đã xong.
3. Nếu nó âm, chẳng hạn $$-c$$, hãy chạy lại phép lặp đó trên $$H + cI$$. Cộng $$cI$$ làm mọi trị riêng tăng thêm $$c$$, nên không còn trị riêng nào âm và phép lặp tìm ra $$\lambda_{\max} + c$$. Trừ $$c$$ khỏi kết quả.

### Gradient và Hessian của bình phương tối thiểu {#gradient-and-hessian-of-least-squares}

Khớp một đường thẳng với ba điểm đủ nhỏ để tính mọi thứ bằng tay: gradient, độ cong, đường thẳng tốt nhất, và bước đi được phép lớn đến đâu.

<details class="nb-more" markdown="1">
<summary markdown="span">Thử tính tay: đường thẳng nào khớp nhất với $$(0, 1)$$, $$(1, 2)$$, $$(2, 4)$$?</summary>

Khớp một đường thẳng $$\hat y = w_0 + w_1 x$$ với các điểm $$(0, 1), (1, 2), (2, 4)$$. Với ma trận thiết kế (design matrix) $$X$$ (các hàng $$(1, x_i)$$), loss là $$L(\mathbf{w}) = \lVert X\mathbf{w} - \mathbf{y} \rVert^2$$, nên theo đẳng thức ở trên

$$
\nabla L = 2X^\top (X\mathbf{w} - \mathbf{y}), \qquad H = 2X^\top X = \begin{bmatrix} 6 & 6 \\ 6 & 10 \end{bmatrix}.
$$

- Cho gradient bằng 0, ta được **phương trình chuẩn** (normal equations) $$X^\top X \mathbf{w} = X^\top \mathbf{y}$$: $$\begin{bmatrix} 3 & 3 \\ 3 & 5 \end{bmatrix} \mathbf{w} = \begin{bmatrix} 7 \\ 10 \end{bmatrix}$$, nên $$\mathbf{w} = (5/6,\ 3/2) \approx (0.83, 1.5)$$.
- Kiểm tra: các phần dư $$X\mathbf{w} - \mathbf{y} = (-1/6,\ 1/3,\ -1/6)$$ có tổng bằng 0 và trực giao với cột $$x$$: $$0 \cdot (-\tfrac16) + 1 \cdot \tfrac13 + 2 \cdot (-\tfrac16) = 0$$. ✓
- Ma trận Hessian là hằng số (vì loss là hàm bậc hai), với các trị riêng $$8 \pm \sqrt{40} \approx 14.3$$ và $$1.7$$: cả hai đều dương, nên đây là cực tiểu duy nhất, và $$\kappa \approx 8.5$$. Gradient descent trên loss này cần $$\eta < 2/14.3 \approx 0.14$$, và ngay cả với bước cố định tốt nhất, sai số chỉ co lại theo thừa số $$(\kappa - 1)/(\kappa + 1) \approx 0.79$$ mỗi bước, trong khi phương pháp Newton giải xong trong một bước (chính là giải phương trình chuẩn).

</details>

Phân tích tương tự áp dụng được cho một bài hồi quy thật với 12 đặc trưng (Hình 2). Loss giờ được lấy trung bình trên $$n$$ mẫu, nên ma trận Hessian là $$2X^\top X / n$$, có kích thước 12 × 12, và mọi dự đoán trong mục về số điều kiện đều kiểm chứng được bằng một lần chạy gradient descent thật.

<figure class="nb-fig">
<img src="/assets/img/notebook/jacobian-hessian-wine-curvature.png" alt="Ba ô hình. a: 12 trị riêng của ma trận Hessian bình phương tối thiểu cho dữ liệu rượu vang, theo thang log, đã sắp xếp; với đơn vị gốc chúng giảm từ khoảng 200,000 xuống 0.016, với đặc trưng đã chuẩn hóa thì từ 9.3 xuống 0.21. b: sai số tuyệt đối của gradient descent theo ba vector riêng, theo số bước, trên thang log; các vòng tròn đo được nằm đúng trên các đường thẳng; hướng có trị riêng lớn nhất và nhỏ nhất co lại chậm với thừa số −0.96 và +0.96, hướng thứ sáu co lại nhanh với thừa số 0.74. c: phần loss vượt trên giá trị cực tiểu theo số bước, trên thang log; gradient descent lúc đầu giảm nhanh rồi giảm theo một đường thẳng chậm, luôn nằm dưới đường nét đứt của trường hợp xấu nhất; một mũi tên đánh dấu rằng phương pháp Newton tới cực tiểu sau một bước." loading="lazy">
<figcaption>Hình 2. Độ cong của một loss thật: dự đoán độ cồn của 178 loại rượu vang. (a) Các trị riêng của Hessian: đưa các đặc trưng về cùng thang đo làm số điều kiện giảm từ 1.2·10⁷ xuống 45. (b) Dọc theo mỗi vector riêng, sai số co lại theo một hệ số cố định riêng ở mỗi bước. (c) Gradient descent cần nhiều bước; một bước Newton đáp đúng xuống cực tiểu. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Wine recognition data, Forina và cộng sự, UCI Machine Learning Repository, CC BY 4.0 (bản đi kèm scikit-learn). Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một lớp tuyến tính $$\mathbf{y} = W\mathbf{x}$$ có $$W = \begin{bmatrix} 1 & 0 & 2 \\ 1 & 1 & 0 \end{bmatrix}$$, đầu vào $$\mathbf{x} = (3, 1, 0)$$, và nhận về $$\boldsymbol\delta = \partial L / \partial \mathbf{y} = (2, -1)$$. Hãy tính $$\partial L / \partial W$$ và $$\partial L / \partial \mathbf{x}$$.</summary>

$$\partial L / \partial W = \boldsymbol\delta\, \mathbf{x}^\top = \begin{bmatrix} 6 & 2 & 0 \\ -3 & -1 & 0 \end{bmatrix}$$, một ma trận $$2 \times 3$$ giống $$W$$. $$\partial L / \partial \mathbf{x} = W^\top \boldsymbol\delta = (2 - 1,\ 0 - 1,\ 4 + 0) = (1, -1, 4)$$, có ba phần tử giống $$\mathbf{x}$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Tại một điểm có gradient bằng 0, ma trận Hessian là $$H = \begin{bmatrix} 2 & 4 \\ 4 & 2 \end{bmatrix}$$. Cả hai phần tử trên đường chéo đều dương; điểm đó có phải cực tiểu không?</summary>

Không. Các trị riêng là $$2 + 4 = 6$$ (vector riêng $$(1, 1)$$) và $$2 - 4 = -2$$ (vector riêng $$(1, -1)$$). Trị riêng trái dấu nên đây là điểm yên ngựa: với $$f = x^2 + 4xy + y^2$$, đi theo hướng $$(1, -1)$$ cho $$f(t, -t) = -2t^2$$. Dấu của các trị riêng mới là thứ quyết định, không phải các phần tử trên đường chéo.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một loss bậc hai có ma trận Hessian với các trị riêng 0.5 và 50. Learning rate lớn nhất để gradient descent còn ổn định là bao nhiêu, và với learning rate cố định tốt nhất thì sai số giảm nhanh cỡ nào?</summary>

Để ổn định cần $$\eta < 2/\lambda_{\max} = 0.04$$. Số điều kiện là $$\kappa = 100$$, nên ngay cả bước cố định tốt nhất $$\eta = 2/(\lambda_{\min} + \lambda_{\max})$$ cũng chỉ làm sai số co lại $$99/101 \approx 0.98$$ lần mỗi bước: cần khoảng 230 bước để giảm sai số 100 lần (xem [Vì sao số điều kiện lớn làm gradient descent chậm lại](#why-a-large-condition-number-slows-gradient-descent)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Phương pháp Newton giải một bài toán bậc hai trong một bước, bất kể số điều kiện. Vậy vì sao các mạng sâu vẫn huấn luyện bằng phương pháp bậc một?</summary>

Newton cần ma trận Hessian, mà ma trận này có $$n^2$$ phần tử với $$n$$ tham số: $$10^{18}$$ phần tử cho một tỷ tham số, quá nhiều để lưu, nói gì đến nghịch đảo. Các phương pháp gradient chỉ cần $$n$$ con số mỗi bước, và các optimizer như Adam thêm một phép co giãn rẻ theo từng tọa độ thay cho độ cong thật.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một lớp ReLU rộng 4096 nằm giữa một mạng. Backpropagation làm gì với ma trận Jacobian của nó?</summary>

Nó không bao giờ dựng ma trận đó ra. Ma trận Jacobian là ma trận chéo, bằng 1 ở chỗ đầu vào dương và 0 ở chỗ còn lại, nên tích vector–Jacobian $$\boldsymbol\delta^\top J$$ chỉ là $$\boldsymbol\delta$$ được nhân với một mặt nạ theo từng phần tử. Dựng nó ra nghĩa là khoảng 16.8 triệu phần tử, trong đó chỉ 4096 phần tử khác 0.

</details>

## Tìm hiểu thêm {#learn-more}

- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 5 (Vector Calculus), các mục về gradient của hàm có giá trị vector (ma trận Jacobian), gradient của ma trận, các đẳng thức hữu ích và đạo hàm bậc cao.
- [Deep Learning book](https://www.deeplearningbook.org/): chương 4, mục 4.3.1 (Beyond the Gradient: Jacobian and Hessian Matrices); chương 6, mục 6.5 (Back-Propagation) về gradient của tensor.
- [CS229 cheatsheets](https://stanford.edu/~shervine/teaching/cs-229/): "Linear algebra and calculus refresher", phần giải tích ma trận (gradient, Hessian, các đẳng thức hữu ích).
- [Boyd & Vandenberghe, Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/): chương 9 (Unconstrained Minimization), về gradient descent, số điều kiện và phương pháp Newton.
- [JAX, The Autodiff Cookbook](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html): các tích Jacobian–vector, vector–Jacobian và Hessian–vector chỉ trong vài dòng code.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Ma trận Hessian của một loss bình phương tối thiểu thật: dự đoán nồng độ cồn của 178 mẫu rượu vang từ 12 số đo hóa học còn lại của chúng. (a) Các trị riêng của H = (2/n) XᵀX. Với đơn vị gốc, số điều kiện là 1.2·10⁷: trị riêng lớn nhất gần như hoàn toàn đến từ proline, đo bằng mg/L với giá trị hàng trăm. Sau khi chuẩn hóa từng đặc trưng, κ = 45.

(b) Gradient descent trên loss đã chuẩn hóa với bước cố định tốt nhất η = 2/(λ\_min + λ\_max) = 0.21, với sai số w − w\* viết trong hệ tọa độ vector riêng của H. Mỗi tọa độ co lại đúng theo thừa số riêng 1 − ηλᵢ của nó sau mỗi bước: −0.96 theo hướng dốc nhất (sai số đổi dấu mỗi bước), +0.96 theo hướng phẳng nhất, và +0.74 theo một hướng ở giữa, hướng này xuống dưới 10⁻⁸ trong vòng 60 bước.

(c) Vì vậy loss cần 25 bước để giảm 100 lần và sau 60 bước vẫn còn cao hơn cực tiểu 1.6·10⁻⁴. Đường nét đứt là trường hợp xấu nhất ((κ − 1)/(κ + 1))²ᵗ. Một bước Newton, w = −H⁻¹∇L(0), đáp đúng vào cực tiểu, chỉ sai khác do làm tròn.

</div>
