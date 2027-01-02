---
title: "Jacobian, Hessian and Matrix Calculus"
subtitle: "Jacobian, Hessian và giải tích ma trận"
updated: 2027-01-02
order: 4
tags: [calculus, linear-algebra]
aliases: [Jacobian and Hessian, Matrix Calculus, Jacobian, Hessian]
---

> **Vì sao quan trọng?** Một lớp của mạng nhận một vector và trả về một vector, nên nó có một đạo hàm cho mỗi cặp gồm một đầu ra và một đầu vào. Các đạo hàm này tạo thành một ma trận, gọi là ma trận Jacobian. Backpropagation nhân các ma trận Jacobian của mọi lớp. Trọng số của một lớp cũng là một ma trận, và bài này cho thấy cách lấy đạo hàm của loss theo tất cả các trọng số đó cùng lúc. Ma trận Hessian là ma trận các đạo hàm bậc hai. Nó cho biết loss cong mạnh đến đâu theo từng hướng, nhờ đó giải thích vì sao việc huấn luyện nhanh theo một số hướng và chậm theo những hướng khác.

**Cần biết trước:** [[Partial Derivatives and Gradients]] · [[Chain Rule]] · [[Matrices]] · [[Eigenvalues and Eigenvectors]]<br>**Đọc tiếp:** [[Taylor Series]] · [[Backpropagation]] · [[Linear Regression]] · [[Convexity]] · [[Momentum and Adam]]
{: .nb-path}

## Từ độ dốc đến gradient đến ma trận Jacobian {#from-slope-to-gradient-to-jacobian}

Đạo hàm dự đoán đầu ra thay đổi thế nào khi đầu vào dịch đi một bước nhỏ. Đạo hàm là một số, một vector hay một ma trận tùy theo hàm có bao nhiêu đầu vào và bao nhiêu đầu ra:

- **Một đầu vào, một đầu ra.** Đạo hàm là một con số, tức độ dốc. Nhân nó với bước đi.
- **$$n$$ đầu vào, một đầu ra.** Nó là một vector gồm $$n$$ độ dốc, tức gradient. Lấy tích vô hướng của nó với bước đi.
- **$$n$$ đầu vào, $$m$$ đầu ra.** Mỗi đầu ra có gradient riêng với $$n$$ thành phần. Xếp chúng thành các hàng, ta được một ma trận có $$m$$ hàng và $$n$$ cột, gọi là **ma trận Jacobian**. Nhân nó với bước đi để có mức thay đổi của cả $$m$$ đầu ra.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/jacobian-hessian.svg" alt="" width="120" height="84">
<div markdown="1">

**Dưới kính lúp.** Một hàm số bẻ cong một lưới ô vuông ngay ngắn. Bây giờ hãy phóng to vào một điểm, mỗi lúc một gần hơn. Các đường có còn cong không?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="jacobian" data-config='{"p":[-2,1]}'></div>
<figcaption>Bấm nút Phóng to. Trái: một ô vuông nhỏ quanh điểm (−2, 1). Phải: hình mà hàm f(x, y) = (x + sin y, y + sin x) biến ô vuông đó thành. Hàm này nhận hai số và trả về hai số, và nó bẻ cong các đường của lưới. Lưới nét đứt màu cam là dự đoán của một ma trận J, tức ma trận Jacobian tại (−2, 1).</figcaption>
</figure>

Bạn thấy gì?

- **Nhìn từ xa, các đường bị cong**, và hai lưới khác nhau rõ rệt.
- **Nhìn thật gần, chúng thẳng, song song và cách đều.** Đó là điều một ma trận làm với một lưới ([[Matrices]]), nên khi nhìn gần, hàm này và ma trận J của nó cho kết quả gần như nhau.
- **Mỗi điểm có ma trận riêng.** Chọn điểm khác thì J thay đổi.

## Ma trận Jacobian của một lớp {#the-jacobian-of-a-layer}

Cho $$f$$ nhận $$n$$ số và trả về $$m$$ số $$f_1, \dots, f_m$$. Ma trận Jacobian $$J$$ là ma trận $$m \times n$$ có phần tử ở hàng $$i$$, cột $$j$$ là đạo hàm riêng của đầu ra $$i$$ theo đầu vào $$j$$. Với một bước nhỏ $$\mathbf{h}$$, nó dự đoán mức thay đổi của các đầu ra:

$$
J_{ij} = \frac{\partial f_i}{\partial x_j}, \qquad f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + J\,\mathbf{h}.
$$

Hàng $$i$$ là gradient của đầu ra $$i$$. Cột $$j$$ cho biết mọi đầu ra thay đổi thế nào khi chỉ đầu vào $$j$$ thay đổi.

Lấy hàm trong hình ở trên, $$f(x, y) = (x + \sin y,\ y + \sin x)$$, tại điểm $$(-2, 1)$$. Hàng đầu chứa các đạo hàm của $$x + \sin y$$ theo $$x$$ và $$y$$, hàng thứ hai chứa các đạo hàm của $$y + \sin x$$. Các con số có được từ $$\cos 1 \approx 0.54$$ và $$\cos(-2) \approx -0.42$$:

$$
J = \begin{bmatrix} 1 & \cos y \\ \cos x & 1 \end{bmatrix} \approx \begin{bmatrix} 1 & 0.54 \\ -0.42 & 1 \end{bmatrix} .
$$

Giờ hãy dịch một bước $$\mathbf{h} = (0.01, 0.02)$$. Ma trận dự đoán các mức thay đổi $$1 \cdot 0.01 + 0.54 \cdot 0.02 \approx 0.0208$$ và $$-0.42 \cdot 0.01 + 1 \cdot 0.02 = 0.0158$$. Tính $$f$$ tại cả hai điểm cho ta các mức thay đổi thật, $$0.0206$$ và $$0.0159$$.

Có ba loại hàm xuất hiện trong phần lớn các mạng. Ma trận Jacobian của chúng là:

- **Lớp tuyến tính** $$\mathbf{y} = W\mathbf{x} + \mathbf{b}$$, với trọng số $$W$$ và một vector cố định $$\mathbf{b}$$: $$J = W$$. Đầu ra $$i$$ là $$\sum_j W_{ij} x_j + b_i$$, và đạo hàm của nó theo $$x_j$$ là $$W_{ij}$$.
- **Hàm áp dụng riêng cho từng thành phần**, như ReLU, hàm giữ nguyên các số dương và thay các số âm bằng 0. Đầu ra $$i$$ chỉ phụ thuộc vào đầu vào $$i$$, nên mọi phần tử của $$J$$ ngoài đường chéo đều bằng 0. Trên đường chéo là $$1$$ ở chỗ $$x_i > 0$$ và $$0$$ ở chỗ $$x_i < 0$$.
- **Softmax** biến một vector điểm số $$\mathbf{z}$$ thành các tỉ lệ dương $$\mathbf{s}$$ có tổng bằng 1, nhờ đó có thể xem chúng là các xác suất: $$s_i = e^{z_i} / \sum_k e^{z_k}$$. Các đạo hàm của nó là $$\partial s_i / \partial z_j = s_i(\delta_{ij} - s_j)$$, trong đó ký hiệu $$\delta_{ij}$$ bằng 1 nếu $$i = j$$ và bằng 0 trong các trường hợp còn lại. Viết thành ma trận, $$J = \mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$$, trong đó $$\mathrm{diag}(\mathbf{s})$$ có các thành phần của $$\mathbf{s}$$ trên đường chéo và số 0 ở những chỗ khác.

### Tính ma trận Jacobian của softmax {#deriving-the-softmax-jacobian}

Tăng một điểm số thì tỉ lệ của chính nó tăng lên. Mọi tỉ lệ khác giảm đi, vì các tỉ lệ luôn cộng lại bằng 1. Lấy các tỉ lệ $$\mathbf{s} = (0.7, 0.2, 0.1)$$ và tăng điểm số thứ nhất, nên $$j = 1$$ và $$s_j = 0.7$$. Theo công thức $$s_i\delta_{ij} - s_i s_j$$, ba tỉ lệ thay đổi với tốc độ $$0.7 - 0.7 \cdot 0.7 = 0.21$$, $$-0.2 \cdot 0.7 = -0.14$$ và $$-0.1 \cdot 0.7 = -0.07$$. Chúng cộng lại bằng 0, đúng như phải thế.

<details class="nb-more" markdown="1">
<summary markdown="span">Phép suy ra, hai phép kiểm tra và mối liên hệ với cross-entropy</summary>

Viết $$s_i = e^{z_i} / S$$ trong đó $$S = \sum_k e^{z_k}$$ là tổng ở mẫu số. Chỉ một số hạng của $$S$$ chứa $$z_j$$, nên $$\partial S / \partial z_j = e^{z_j}$$. Đạo hàm của một phân số là $$(u/v)' = (u'v - uv')/v^2$$. Dùng công thức này với $$u = e^{z_i}$$, $$v = S$$:

$$
\frac{\partial s_i}{\partial z_j} = \frac{\delta_{ij}\, e^{z_i}\, S - e^{z_i}\, e^{z_j}}{S^2}
$$

$$
= \delta_{ij}\, \frac{e^{z_i}}{S} - \frac{e^{z_i}}{S}\cdot\frac{e^{z_j}}{S} = s_i\, \delta_{ij} - s_i s_j .
$$

Thừa số $$\delta_{ij}$$ xuất hiện vì tử số $$e^{z_i}$$ chỉ thay đổi theo $$z_j$$ khi $$i = j$$, còn mẫu số thay đổi theo mọi $$z_j$$. Hai phép kiểm tra công thức: Tổng mỗi cột bằng 0 ($$\sum_i (s_i\delta_{ij} - s_i s_j) = s_j - s_j = 0$$): các xác suất luôn cộng lại bằng 1, nên tổng các thay đổi của chúng bằng 0. Tổng mỗi hàng cũng bằng 0: cộng cùng một hằng số vào mọi điểm số không làm các tỉ lệ thay đổi.

Softmax chủ yếu được dùng cùng với một loss gọi là **cross-entropy**, $$L = -\ln s_c$$, trong đó $$c$$ là số thứ tự của lớp đúng (ở đây "lớp" là class, tức loại mà mẫu thuộc về): loss nhỏ khi tỉ lệ của lớp đúng gần bằng 1. Vì đạo hàm của $$-\ln s_c$$ là $$-1/s_c$$, quy tắc chuỗi cho $$\partial L / \partial z_j = -\frac{1}{s_c}\, s_c(\delta_{cj} - s_j) = s_j - \delta_{cj}$$. Gọi $$\mathbf{y}$$ là vector có số 1 ở vị trí $$c$$ và số 0 ở những chỗ khác. Khi đó $$\partial L / \partial \mathbf{z} = \mathbf{s} - \mathbf{y}$$, tức các tỉ lệ trừ đi câu trả lời đúng. [[Softmax]] và [[Logistic Regression]] dùng kết quả này.

</details>

## Backpropagation nhân các ma trận Jacobian mà không cần dựng chúng ra {#backpropagation-multiplies-jacobians-without-building-them}

**Vấn đề: ma trận Jacobian rất lớn.** Một lớp ReLU có 4096 đầu vào và 4096 đầu ra có ma trận Jacobian với $$4096^2 \approx 16.8$$ triệu phần tử. Mọi phần tử ngoài đường chéo đều bằng 0, nên nhiều nhất chỉ 4096 phần tử khác 0. Dựng một ma trận như vậy cho mọi lớp rồi nhân hết chúng với nhau sẽ lãng phí bộ nhớ và thời gian.

**Chỉ cần một hàng.** [[Chain Rule|Quy tắc chuỗi]] nói rằng đạo hàm của một chuỗi các lớp là tích các ma trận Jacobian của chúng, với lớp cuối ở bên trái. Khi huấn luyện, hàm cuối cùng là loss $$L$$, một con số duy nhất. Vì vậy thừa số ngoài cùng bên trái chỉ là một hàng, $$\partial L / \partial \mathbf{y}$$: các đạo hàm của loss theo các đầu ra $$\mathbf{y}$$ của lớp cuối. Một hàng nhân một ma trận lại là một hàng. Do đó, nếu bắt đầu nhân từ loss, bạn không bao giờ cần nhiều hơn một hàng. Mỗi bước là một tích $$\frac{\partial L}{\partial \mathbf{y}} J$$, gọi là **tích vector–Jacobian** (vector–Jacobian product).

**Ma trận $$J$$ không bao giờ được dựng ra**, vì mỗi loại lớp có một cách nhanh hơn để tính tích của nó:

- **ReLU:** giữ các phần tử của hàng ở những chỗ đầu vào dương và cho các phần tử khác bằng 0. Với đầu vào $$(0.5, -2, 1)$$, ma trận Jacobian có đường chéo $$1, 0, 1$$, nên hàng $$(3, -1, 2)$$ trở thành $$(3, 0, 2)$$.
- **Lớp tuyến tính:** nhân hàng đó với $$W$$. Ma trận này chính là ma trận Jacobian, và lớp vốn đã có nó trong bộ nhớ.

[[Backpropagation]] tính các tích này, hết lớp này đến lớp khác, bắt đầu từ loss.

**Hàng hay cột?** Vì mỗi đầu ra ứng với một hàng, đạo hàm của loss theo $$n$$ đầu vào là một hàng $$1 \times n$$, và quy tắc chuỗi được viết là $$\frac{\partial L}{\partial \mathbf{x}} = \frac{\partial L}{\partial \mathbf{y}} J$$. Nhưng gradient thường được viết thành cột. Gọi $$\boldsymbol\delta$$ (chữ Hy Lạp delta) là cột gồm các số $$\partial L / \partial y_i$$. Với lớp tuyến tính, $$J = W$$, hàng đó là $$\boldsymbol\delta^\top W$$, còn nếu viết các số ấy thành cột thì được $$W^\top \boldsymbol\delta$$. Tổng quát, $$\nabla_{\mathbf{x}} L = J^\top \nabla_{\mathbf{y}} L$$, trong đó $$\nabla_{\mathbf{x}}$$ nghĩa là gradient theo $$\mathbf{x}$$. Mỗi sách viết một kiểu: Mathematics for Machine Learning viết gradient thành hàng, Deep Learning book viết thành cột. Vì vậy hãy kiểm tra kích thước (shape) trước khi chép một công thức. Từ đây trở đi, gradient là vector cột.

## Gradient theo một ma trận trọng số {#gradients-with-respect-to-a-weight-matrix}

Loss $$L$$ là một con số, và nó phụ thuộc vào mọi phần tử của ma trận trọng số $$W$$. Các đạo hàm $$\partial L / \partial W_{ij}$$ của nó được xếp giống như chính các trọng số: nếu $$W$$ có $$m$$ hàng và $$n$$ cột thì $$\partial L / \partial W$$ cũng là một ma trận $$m \times n$$, **có cùng kích thước với $$W$$**. Trong PyTorch, đây là ma trận được lưu trong `W.grad`. Nếu một công thức cho ra kích thước khác thì nó sai.

Ba công thức sau đủ cho nhiều phép tính. Trong đó $$\mathbf{a}$$, $$\mathbf{b}$$ và ma trận $$A$$ là hằng, còn $$\mathbf{x}$$ thay đổi:

$$
\nabla_{\mathbf{x}}\, (\mathbf{a}^\top \mathbf{x}) = \mathbf{a}, \qquad
\nabla_{\mathbf{x}}\, (\mathbf{x}^\top A \mathbf{x}) = (A + A^\top)\,\mathbf{x}, \qquad
\nabla_{\mathbf{x}}\, \lVert A\mathbf{x} - \mathbf{b} \rVert^2 = 2A^\top (A\mathbf{x} - \mathbf{b}).
$$

### Các đẳng thức này từ đâu ra {#where-the-identities-come-from}

Công thức thứ nhất nói rằng gradient của một tổng có trọng số chính là vector các trọng số: $$3x_1 + 5x_2$$ có gradient $$(3, 5)$$.

Công thức thứ hai là phiên bản nhiều biến của một quy tắc bạn đã biết, $$\frac{d}{dx} a x^2 = 2ax$$. Hàm $$x_1^2 + 3x_2^2$$ là $$\mathbf{x}^\top A \mathbf{x}$$ với $$A = \begin{bmatrix} 1 & 0 \\ 0 & 3 \end{bmatrix}$$. Ở đây $$A^\top = A$$, nên công thức cho $$2A\mathbf{x} = (2x_1, 6x_2)$$, đúng gradient đã tìm được trong [[Partial Derivatives and Gradients]].

Công thức thứ ba là bình phương độ dài của một sai số, loại loss dùng trong bình phương tối thiểu. Cả ba đều được chứng minh bằng cách viết các tổng ra rồi lấy đạo hàm riêng như bình thường.

<details class="nb-more" markdown="1">
<summary markdown="span">Ba phép suy ra</summary>

Đẳng thức thứ nhất: $$\mathbf{a}^\top \mathbf{x} = \sum_i a_i x_i$$, nên đạo hàm của nó theo $$x_k$$ là $$a_k$$. Với đẳng thức thứ hai, hãy viết tích thành một tổng kép

$$
\mathbf{x}^\top A \mathbf{x} = \sum_i \sum_j x_i\, A_{ij}\, x_j .
$$

Biến $$x_k$$ xuất hiện trong hai loại số hạng: những số hạng có $$i = k$$, đóng góp $$\sum_j A_{kj} x_j = (A\mathbf{x})_k$$, và những số hạng có $$j = k$$, đóng góp $$\sum_i x_i A_{ik} = (A^\top \mathbf{x})_k$$. (Số hạng có $$i = j = k$$ là $$A_{kk} x_k^2$$, với đạo hàm $$2A_{kk}x_k$$ được chia đôi cho hai loại.) Vậy

$$
\frac{\partial}{\partial x_k}\, \mathbf{x}^\top A \mathbf{x} = (A\mathbf{x})_k + (A^\top \mathbf{x})_k
\quad\Longrightarrow\quad
\nabla_{\mathbf{x}}\, (\mathbf{x}^\top A \mathbf{x}) = (A + A^\top)\,\mathbf{x},
$$

và bằng $$2A\mathbf{x}$$ khi $$A$$ đối xứng ($$A^\top = A$$). Đẳng thức thứ ba suy ra từ hai đẳng thức đầu. Bình phương độ dài là tích vô hướng của một vector với chính nó. Nhân ra:

$$
\lVert A\mathbf{x} - \mathbf{b} \rVert^2 = \mathbf{x}^\top (A^\top A)\, \mathbf{x} - 2\, (A^\top \mathbf{b})^\top \mathbf{x} + \mathbf{b}^\top \mathbf{b} .
$$

Số hạng đầu có dạng của công thức thứ hai, với ma trận đối xứng $$A^\top A$$, nên gradient của nó là $$2A^\top A\mathbf{x}$$. Số hạng thứ hai là một tổng có trọng số của các $$x_i$$, với gradient $$-2A^\top \mathbf{b}$$. Số hạng thứ ba không chứa $$\mathbf{x}$$. Cộng lại ta được $$2A^\top (A\mathbf{x} - \mathbf{b})$$, đúng kết quả mà [[Partial Derivatives and Gradients]] tính từng thành phần một cho bài toán bình phương tối thiểu.

</details>

### Một lớp tuyến tính bên trong mạng {#a-linear-layer-inside-a-network}

Lấy một lớp tuyến tính $$\mathbf{y} = W\mathbf{x}$$ có $$n$$ đầu vào và $$m$$ đầu ra. Giả sử backpropagation đã tính xong $$\boldsymbol\delta = \partial L / \partial \mathbf{y}$$, các đạo hàm của loss theo đầu ra của lớp. Ta cần các đạo hàm theo trọng số và theo đầu vào của nó. Đầu ra $$i$$ là $$y_i = \sum_j W_{ij} x_j$$. Trọng số $$W_{ij}$$ chỉ xuất hiện trong đầu ra này, nơi nó được nhân với $$x_j$$. Vậy theo quy tắc chuỗi, $$\partial L / \partial W_{ij} = \delta_i x_j$$. Ma trận có các phần tử này là một cột nhân với một hàng, gọi là **tích ngoài** (outer product). Đạo hàm theo đầu vào là tích $$W^\top \boldsymbol\delta$$ ở trên. Kích thước được ghi trong ngoặc:

$$
\frac{\partial L}{\partial W} = \boldsymbol\delta\, \mathbf{x}^\top \ (m \times n), \qquad
\frac{\partial L}{\partial \mathbf{x}} = W^\top \boldsymbol\delta \ (n).
$$

Khi huấn luyện, một lớp xử lý $$B$$ mẫu cùng lúc, gọi là một batch. Xếp chúng thành các hàng của một ma trận $$X$$ có kích thước $$B \times n$$, và xếp các đầu ra thành các hàng của $$Y = X W^\top$$. Gọi $$\Delta$$ là ma trận $$B \times m$$ có các hàng là vector $$\boldsymbol\delta$$ của từng mẫu. Cộng tích ngoài của tất cả các mẫu lại, ta được $$\partial L / \partial W = \Delta^\top X$$, còn đầu vào nhận $$\partial L / \partial X = \Delta W$$. Đây là hai phép nhân ma trận mà mỗi lớp tuyến tính cần trong backward pass. Bạn có thể kiểm tra kích thước: $$(m \times B)(B \times n) = m \times n$$, giống $$W$$, và $$(B \times m)(m \times n) = B \times n$$, giống $$X$$.

<figure class="nb-fig">
<svg viewBox="0 0 470 205" width="470" role="img" aria-label="Tích ngoài của cột delta 3 x 1 và hàng x chuyển vị 1 x 2 cho ra gradient 3 x 2, cùng kích thước với W">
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
<text class="ts tc" x="310" y="100">cùng cỡ</text>
<text class="ts tc" x="235" y="172">phần tử (i, j) của gradient là δᵢ · xⱼ: phần lỗi quy cho đầu ra i,</text>
<text class="ts tc" x="235" y="188">nhân với độ mạnh của đầu vào j khi chảy qua Wᵢⱼ</text>
</svg>
<figcaption>Hình 1. Gradient theo trọng số của một lớp tuyến tính là một tích ngoài (outer product): một cột δ kích thước 3×1 nhân với một hàng xᵀ kích thước 1×2 cho ra một ma trận 3×2, cùng kích thước với W. Các con số lấy từ phép tính bên dưới.</figcaption>
</figure>

### Tính tay gradient của một lớp tuyến tính {#a-linear-layers-gradients-by-hand}

Đây là phép tính đằng sau Hình 1. Lớp có 2 đầu vào và 3 đầu ra, $$\mathbf{t}$$ là vector các giá trị đích của đầu ra, và loss là một nửa bình phương khoảng cách giữa đầu ra và giá trị đích:

$$
W = \begin{bmatrix} 1 & 2 \\ 0 & -1 \\ 3 & 1 \end{bmatrix}, \qquad \mathbf{x} = \begin{bmatrix} 1 \\ 2 \end{bmatrix}, \qquad L = \tfrac12 \lVert W\mathbf{x} - \mathbf{t} \rVert^2, \quad \mathbf{t} = (4, 0, 5).
$$

- Lượt xuôi: $$\mathbf{y} = W\mathbf{x} = (1 + 4,\ 0 - 2,\ 3 + 2) = (5, -2, 5)$$. Các sai số là $$\mathbf{y} - \mathbf{t} = (1, -2, 0)$$, nên $$L = \tfrac12 (1 + 4 + 0) = 2.5$$.
- Đầu ra: đạo hàm của $$\tfrac12 (y_i - t_i)^2$$ theo $$y_i$$ là $$y_i - t_i$$, nên $$\boldsymbol\delta = \mathbf{y} - \mathbf{t} = (1, -2, 0)$$.
- Trọng số: $$\partial L / \partial W = \boldsymbol\delta \mathbf{x}^\top = \begin{bmatrix} 1 & 2 \\ -2 & -4 \\ 0 & 0 \end{bmatrix}$$. Hàng cuối bằng 0, vì đầu ra 3 đã bằng giá trị đích và các trọng số của nó không cần thay đổi.
- Đầu vào: $$\partial L / \partial \mathbf{x} = W^\top \boldsymbol\delta$$ $$= (1 \cdot 1 + 0 \cdot (-2) + 3 \cdot 0,\ 2 \cdot 1 + (-1)(-2) + 1 \cdot 0)$$ $$= (1, 4)$$.
- Kiểm tra một phần tử: tăng $$W_{21}$$ từ 0 lên 0.001. Vì $$x_1 = 1$$, $$y_2$$ tăng từ $$-2$$ lên $$-1.999$$, và $$L = \tfrac12 (1 + 3.996001) = 2.4980005$$. Loss thay đổi $$-0.0019995$$, nên độ dốc là $$-0.0019995 / 0.001 \approx -2$$. Đây đúng là phần tử ở hàng 2, cột 1. ✓

## Ma trận Hessian {#the-hessian-matrix}

Gradient cho biết hàm dốc đến mức nào tại một điểm. Khi bạn di chuyển, gradient cũng thay đổi, và **ma trận Hessian** mô tả nó thay đổi thế nào. Lấy $$f(x, y) = x^2 + 3y^2$$ có gradient $$(2x, 6y)$$. Lấy đạo hàm từng thành phần của gradient theo $$x$$ và $$y$$ thêm một lần nữa:

$$
H = \begin{bmatrix} 2 & 0 \\ 0 & 6 \end{bmatrix} .
$$

Độ dốc theo hướng $$x$$ thay đổi 2 trên mỗi đơn vị $$x$$, độ dốc theo hướng $$y$$ thay đổi 6 trên mỗi đơn vị $$y$$. Vậy $$f$$ cong theo $$y$$ mạnh gấp ba lần theo $$x$$.

Tổng quát, với một hàm $$f$$ có $$n$$ biến và cho ra một con số, ma trận Hessian là ma trận $$n \times n$$ gồm các đạo hàm riêng bậc hai. Phần tử $$H_{ij}$$ có được bằng cách lấy đạo hàm theo $$x_j$$ trước, rồi theo $$x_i$$. Nói cách khác, nó là ma trận Jacobian của gradient. Nhờ nó, xấp xỉ tuyến tính có thêm một số hạng, phiên bản nhiều biến của $$\tfrac12 f''(x)\, h^2$$ trong [[Derivatives]]:

$$
H_{ij} = \frac{\partial^2 f}{\partial x_i\, \partial x_j}, \qquad
f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h} + \tfrac12\, \mathbf{h}^\top H\, \mathbf{h}.
$$

Kiểm tra với ví dụ trên tại $$(1, 1)$$ với bước đi $$\mathbf{h} = (0.1, 0.2)$$. Ở đó $$f = 4$$ và $$\nabla f = (2, 6)$$. Số hạng gradient là $$2 \cdot 0.1 + 6 \cdot 0.2 = 1.4$$. Số hạng Hessian là $$\tfrac12 (2 \cdot 0.1^2 + 6 \cdot 0.2^2) = 0.13$$. Tổng $$4 + 1.4 + 0.13 = 5.53$$ đúng bằng $$f(1.1, 1.2)$$, vì $$f$$ chỉ chứa các bình phương. Với các hàm khác, vẫn còn lại một sai số nhỏ.

Với các hàm trơn, lấy đạo hàm theo biến nào trước cũng được, nên $$H_{ij} = H_{ji}$$ và $$H$$ đối xứng. Một ma trận đối xứng có các [[Eigenvalues and Eigenvectors|vector riêng]] vuông góc với nhau. Đó là những hướng mà ma trận chỉ kéo giãn, mỗi hướng theo một hệ số gọi là trị riêng. Ba mục tiếp theo dùng các trị riêng này.

### Cực tiểu, cực đại hay điểm yên ngựa {#minimum-maximum-or-saddle}

Tại một điểm có gradient bằng 0, số hạng gradient biến mất. Khi đó chỉ riêng ma trận Hessian quyết định chuyện gì xảy ra ở gần đó: $$f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \tfrac12\, \mathbf{h}^\top H\, \mathbf{h}$$. Hãy mô tả bước đi $$\mathbf{h}$$ bằng việc nó đi bao xa dọc theo từng vector riêng của $$H$$, và gọi các khoảng cách này là $$y_1, \dots, y_n$$. Khi đó $$\mathbf{h}^\top H \mathbf{h} = \sum_i \lambda_i y_i^2$$, trong đó $$\lambda_i$$ là các trị riêng ([[Eigenvalues and Eigenvectors]]). Vậy mỗi trị riêng là **độ cong**, tức đạo hàm bậc hai của $$f$$, dọc theo vector riêng của nó.

- Mọi trị riêng đều dương: $$f$$ đi lên theo mọi hướng, như một cái bát, nên điểm đó là cực tiểu, ít nhất là so với các điểm xung quanh (**cực tiểu cục bộ**). Mọi trị riêng đều âm: $$f$$ đi xuống theo mọi hướng, và điểm đó là cực đại cục bộ.
- Có trị riêng dương, có trị riêng âm: một **điểm yên ngựa** (saddle point). Một ví dụ là $$f = x^2 - y^2$$ tại $$(0, 0)$$, có $$H = \mathrm{diag}(2, -2)$$. Nó đi lên theo $$x$$ và đi xuống theo $$y$$.
- Có trị riêng bằng 0 và các trị riêng còn lại cùng dấu: dọc theo các vector riêng có trị riêng 0, số hạng Hessian bằng 0, nên phép kiểm tra này không kết luận được. Chẳng hạn, $$x^4$$ và $$x^3$$ đều có đạo hàm bậc hai bằng 0 tại 0, nhưng chỉ hàm thứ nhất có cực tiểu ở đó.

### Vì sao số điều kiện lớn làm gradient descent chậm lại {#why-a-large-condition-number-slows-gradient-descent}

**Cái bát và hẻm núi.** Hãy tưởng tượng hai thung lũng, một cái tròn như cái bát, một cái dài và hẹp như hẻm núi. Bạn đi xuống cả hai bằng gradient descent, tức là mỗi bước bằng learning rate nhân với độ dốc. Ở thung lũng nào bạn tới đáy sớm hơn?

Hình dạng của thung lũng được đo bằng **số điều kiện** (condition number) $$\kappa = \lambda_{\max} / \lambda_{\min}$$ (chữ Hy Lạp kappa), tức trị riêng lớn nhất của ma trận Hessian chia cho trị riêng nhỏ nhất. Với một cái bát tròn, nó bằng 1. Với $$x^2 + 3y^2$$, nó bằng $$6/2 = 3$$. Để thấy tác động của nó, hãy chạy gradient descent trên một hàm chỉ gồm các số hạng bậc hai và có cực tiểu tại $$\mathbf{0}$$. Mọi trị riêng của $$H$$ đều dương, và gradient có được từ công thức thứ hai ở trên, vì $$H$$ đối xứng:

$$
f(\mathbf{x}) = \tfrac12\, \mathbf{x}^\top H \mathbf{x}, \qquad \nabla f(\mathbf{x}) = H\mathbf{x} .
$$

Hãy nhìn dọc theo từng vector riêng một. Ở đó $$f$$ là $$\tfrac12 \lambda y^2$$, trong đó $$y$$ là khoảng cách tới cực tiểu và $$\lambda$$ là trị riêng. Đạo hàm của nó là $$\lambda y$$, nên một bước với learning rate $$\eta$$ đưa ta tới $$y - \eta\lambda y = (1 - \eta\lambda)\, y$$. Mỗi bước nhân khoảng cách với cùng một con số, $$1 - \eta\lambda$$.

**Một ví dụ.** Cho độ cong là $$\lambda = 1$$ theo hướng phẳng và $$\lambda = 10$$ theo hướng dốc, và bắt đầu ở khoảng cách 1 so với cực tiểu theo cả hai hướng. Bảng dưới đây cho ba learning rate. Ở cột cuối, $$0.60$$ là $$0.95^{10}$$, và dấu được bỏ đi:

| $$\eta$$ | Hướng phẳng: mỗi bước nhân với | Hướng dốc: mỗi bước nhân với | Khoảng cách sau 10 bước (phẳng, dốc) |
| --- | --- | --- | --- |
| 0.05 | 0.95 | 0.5 | 0.60, 0.001 |
| 0.18 | 0.82 | −0.8 | 0.14, 0.11 |
| 0.25 | 0.75 | −1.5 | 0.06, 57.7 |

Với $$\eta = 0.05$$, hướng dốc xong sau vài bước, nhưng theo hướng phẳng vẫn còn 60% khoảng cách. Với $$\eta = 0.25$$, hướng phẳng đi nhanh hơn, nhưng theo hướng dốc khoảng cách lại tăng lên ở mỗi bước. Một learning rate phải dùng chung cho cả hai hướng. Độ cong càng chênh lệch thì thỏa hiệp tốt nhất càng chậm.

**Trường hợp tổng quát.** Bây giờ làm lại điều đó với ma trận.

Gọi $$\mathbf{x}_t$$ là điểm sau $$t$$ bước. Một bước với learning rate $$\eta$$ trừ đi $$\eta$$ lần gradient $$H\mathbf{x}_t$$ ($$I$$ là ma trận đơn vị, không làm thay đổi gì):

$$
\mathbf{x}_{t+1} = \mathbf{x}_t - \eta H \mathbf{x}_t = (I - \eta H)\, \mathbf{x}_t .
$$

Hãy mô tả $$\mathbf{x}_t$$ bằng các tọa độ của nó dọc theo các vector riêng của $$H$$, và gọi tọa độ dọc theo vector riêng $$i$$ là $$y_{i,t}$$. Ở mỗi bước, mỗi tọa độ được nhân với con số riêng của nó và không ảnh hưởng đến các tọa độ khác. Sau $$t$$ bước, con số đó đã được nhân $$t$$ lần:

$$
y_{i,t+1} = (1 - \eta \lambda_i)\, y_{i,t}, \qquad \text{so} \qquad y_{i,t} = (1 - \eta \lambda_i)^t\, y_{i,0} .
$$

Thừa số $$1 - \eta\lambda_i$$ cho biết điều gì xảy ra theo từng hướng:

- **Giới hạn của learning rate.** Tọa độ $$y_i$$ chỉ co lại nếu $$1 - \eta \lambda_i$$ nằm giữa $$-1$$ và 1, tức là $$0 < \eta < 2/\lambda_i$$. Điều này phải đúng với mọi $$i$$. Trị riêng lớn nhất cho giới hạn chặt nhất: $$\eta < 2/\lambda_{\max}$$. Learning rate nằm dưới giới hạn này được gọi là **ổn định** (stable).
- **Zig-zag.** Nếu $$\eta\lambda_{\max} > 1$$, thừa số của hướng dốc nhất là số âm. Khi đó mỗi bước điểm lại nhảy sang phía bên kia cực tiểu.
- **Tiến chậm theo hướng phẳng nhất.** Ở đó mỗi bước nhân khoảng cách với $$1 - \eta\lambda_{\min}$$. Ngay cả ở giới hạn $$\eta = 2/\lambda_{\max}$$, nó bằng $$1 - 2\lambda_{\min}/\lambda_{\max} = 1 - 2/\kappa$$. Với $$\kappa = 1000$$, đó là 0.998, nên một bước chỉ bớt được 0.2% khoảng cách.

Learning rate cố định tốt nhất làm cho hướng chậm nhất nhanh hết mức có thể. Điều này xảy ra khi hướng phẳng nhất và hướng dốc nhất co lại nhanh như nhau, $$1 - \eta\lambda_{\min} = -(1 - \eta\lambda_{\max})$$. Giải ra $$\eta$$, ta được $$\eta = 2/(\lambda_{\min} + \lambda_{\max})$$, và cả hai thừa số khi đó có độ lớn $$(\kappa - 1)/(\kappa + 1)$$. Ngay cả với lựa chọn này, $$\kappa$$ lớn vẫn chậm:

- Với $$\kappa = 10$$, thừa số là $$9/11 \approx 0.82$$, và cần khoảng 23 bước để khoảng cách nhỏ đi 100 lần ($$0.82^{23} \approx 0.01$$).
- Với $$\kappa = 1000$$, thừa số là $$999/1001 \approx 0.998$$, và cần khoảng 2,300 bước.

Một bài toán có $$\kappa$$ lớn được gọi là có **điều kiện xấu** (ill-conditioned). Có vài kỹ thuật thông dụng được dùng một phần vì chúng có thể làm $$\kappa$$ nhỏ đi: chuẩn hóa các đặc trưng đầu vào, các lớp chuẩn hóa (normalization layer) vốn đưa các giá trị bên trong mạng về cùng thang đo, và [[Momentum and Adam|Adam]], phương pháp điều chỉnh độ dài bước cho từng tọa độ.

<figure class="nb-fig">
<div class="nb-widget" data-widget="gradient-descent" data-config='{"a":1,"b":10,"lr":0.18,"momentum":0,"steps":30,"start":[-4,2]}'></div>
<figcaption>Thử xem: f(x, y) = ½(x² + 10y²) là ví dụ trong bảng: độ cong 1 theo x, 10 theo y, số điều kiện 10. Gradient descent ổn định khi η nhỏ hơn 2/10 = 0.2. Giá trị η = 0.18 gần với giá trị tốt nhất, 2/11. Mỗi bước nhân y với −0.8, nên y đổi dấu, và nhân x với 0.82. Giảm η xuống dưới 0.1 thì hết zig-zag, nhưng x co lại còn chậm hơn. Momentum, tức cộng thêm một phần của bước trước vào mỗi bước mới, làm hướng phẳng đi nhanh hơn.</figcaption>
</figure>

### Phương pháp Newton, và vì sao học sâu không dùng nó {#newtons-method-and-why-deep-learning-does-without-it}

Gradient descent chỉ biết độ dốc. **Phương pháp Newton** dùng cả độ cong. Nó lấy xấp xỉ có ma trận Hessian ở trên và đi thẳng tới điểm mà gradient của xấp xỉ đó bằng 0. Sau một bước $$\mathbf{h}$$, gradient vào khoảng $$\nabla f + H\mathbf{h}$$. Cho nó bằng 0, ta được $$\mathbf{h} = -H^{-1} \nabla f$$, trong đó $$H^{-1}$$ là ma trận nghịch đảo.

Trong ví dụ có độ cong 1 và 10, gradient tại $$(1, 1)$$ là $$(1, 10)$$. Phương pháp Newton chia mỗi thành phần cho độ cong của nó, nên $$\mathbf{h} = (-1, -1)$$ và một bước là tới cực tiểu. Điều này đúng với mọi $$\kappa$$, miễn là $$f$$ chỉ chứa các số hạng đến bậc hai. (Nếu $$H$$ có trị riêng âm, điểm mà nó đi tới là điểm yên ngựa hoặc cực đại, xem [[Taylor Series]].)

Nhưng ma trận Hessian của một mạng có $$n$$ tham số có $$n^2$$ phần tử. Với một tỷ tham số, đó là $$10^{18}$$, quá nhiều để lưu. Vì vậy học sâu dùng các **phương pháp bậc nhất**, chỉ cần gradient. Adam ([[Momentum and Adam]]) cũng chia mỗi tọa độ cho một con số riêng, nhưng nó tính con số này từ các gradient trước đó chứ không từ độ cong.

Thứ tính được là tích của $$H$$ với một vector $$\mathbf{v}$$. Ma trận Hessian là ma trận Jacobian của gradient, nên một bước nhỏ $$\epsilon\mathbf{v}$$, với $$\epsilon$$ là một số nhỏ, làm gradient thay đổi như sau:

$$
\nabla f(\mathbf{x} + \epsilon \mathbf{v}) \approx \nabla f(\mathbf{x}) + \epsilon H\mathbf{v} .
$$

Vậy **tích Hessian–vector** (Hessian–vector product) $$H\mathbf{v}$$ cho biết gradient thay đổi nhanh đến đâu khi bạn đi theo $$\mathbf{v}$$. Phần mềm lấy đạo hàm của chương trình bằng quy tắc chuỗi (**vi phân tự động**, automatic differentiation) tính được nó mà không bao giờ phải lưu $$H$$. Chi phí chỉ gấp vài lần chi phí tính một gradient.

Chừng đó là đủ để tìm $$\lambda_{\max}$$, và từ đó tìm giới hạn $$2/\lambda_{\max}$$ của learning rate, kể cả với một mạng lớn. Cách làm là power iteration: nhân một vector với ma trận hết lần này đến lần khác, và nó quay dần về vector riêng có trị riêng với trị tuyệt đối lớn nhất ([[Eigenvalues and Eigenvectors]]).

1. Bắt đầu từ một vector ngẫu nhiên và lặp lại $$\mathbf{v} \leftarrow H\mathbf{v} / \lVert H\mathbf{v} \rVert$$. Việc chia cho độ dài giữ cho $$\mathbf{v}$$ luôn có độ dài 1. Cuối cùng, hệ số mà $$H$$ kéo giãn $$\mathbf{v}$$ chính là trị riêng.
2. Nếu nó dương thì đó là $$\lambda_{\max}$$, và bạn đã xong.
3. Nếu nó âm, chẳng hạn $$-c$$, hãy chạy lại phép lặp đó trên $$H + cI$$. Việc này cộng $$c$$ vào mọi trị riêng, vì $$(H + cI)\mathbf{v} = \lambda\mathbf{v} + c\mathbf{v}$$ với một vector riêng $$\mathbf{v}$$. Bây giờ không còn trị riêng nào âm, và phép lặp tìm ra trị riêng lớn nhất, $$\lambda_{\max} + c$$. Trừ $$c$$ khỏi kết quả.

### Gradient và Hessian của bình phương tối thiểu {#gradient-and-hessian-of-least-squares}

Bình phương tối thiểu (least squares) nghĩa là chọn các trọng số sao cho tổng bình phương các sai số nhỏ nhất có thể. Với một đường thẳng qua ba điểm, có thể tính mọi thứ bằng tay: gradient, độ cong, đường thẳng tốt nhất, và learning rate được phép lớn đến đâu.

<details class="nb-more" markdown="1">
<summary markdown="span">Thử tính tay: đường thẳng nào khớp nhất với $$(0, 1)$$, $$(1, 2)$$, $$(2, 4)$$?</summary>

Đường thẳng là $$\hat y = w_0 + w_1 x$$, trong đó $$\hat y$$ là dự đoán, $$w_0$$ là hệ số chặn và $$w_1$$ là độ dốc. Mỗi điểm cho một hàng $$(1, x_i)$$ của ma trận $$X$$, và $$\mathbf{y} = (1, 2, 4)$$ chứa các giá trị đích. Loss là tổng bình phương các sai số, $$L(\mathbf{w}) = \lVert X\mathbf{w} - \mathbf{y} \rVert^2$$. (Trong [[Partial Derivatives and Gradients]], loss là trung bình, chỉ khác ở thừa số $$1/3$$.) Theo công thức thứ ba, với $$\mathbf{w}$$ thay cho $$\mathbf{x}$$:

$$
\nabla L = 2X^\top (X\mathbf{w} - \mathbf{y}), \qquad H = 2X^\top X = \begin{bmatrix} 6 & 6 \\ 6 & 10 \end{bmatrix}.
$$

- Các phần tử của $$X^\top X$$ là các tổng trên ba điểm: số điểm, 3, tổng các $$x_i$$, $$0 + 1 + 2 = 3$$, và tổng các bình phương của chúng, $$0 + 1 + 4 = 5$$. Tương tự, $$X^\top \mathbf{y} = (1 + 2 + 4,\ 0 + 2 + 8) = (7, 10)$$.
- Tại cực tiểu, gradient bằng 0. Điều này cho ta **phương trình chuẩn** (normal equations) $$X^\top X \mathbf{w} = X^\top \mathbf{y}$$: $$\begin{bmatrix} 3 & 3 \\ 3 & 5 \end{bmatrix} \mathbf{w} = \begin{bmatrix} 7 \\ 10 \end{bmatrix}$$. Lấy phương trình thứ hai trừ phương trình thứ nhất còn lại $$2w_1 = 3$$, nên $$w_1 = 3/2$$. Khi đó $$3w_0 = 7 - 4.5$$, nên $$w_0 = 5/6 \approx 0.83$$.
- Kiểm tra: các sai số, dự đoán trừ giá trị đích, là $$X\mathbf{w} - \mathbf{y} = (-1/6,\ 1/3,\ -1/6)$$. Gradient bằng 0 nếu cả hai cột của $$X$$ có tích vô hướng với chúng bằng 0. Với cột toàn số 1, đó là tổng của chúng, $$-\tfrac16 + \tfrac13 - \tfrac16 = 0$$, và với cột $$x$$ là $$0 \cdot (-\tfrac16) + 1 \cdot \tfrac13 + 2 \cdot (-\tfrac16) = 0$$. ✓
- Ma trận Hessian không phụ thuộc vào $$\mathbf{w}$$, vì loss chỉ chứa các số hạng đến bậc hai. Các trị riêng của một ma trận $$2 \times 2$$ có tổng bằng tổng đường chéo, ở đây là $$16$$, và có tích bằng định thức, ở đây là $$60 - 36 = 24$$. Từ đó ta được $$8 \pm \sqrt{40}$$, khoảng $$14.3$$ và $$1.7$$. Cả hai đều dương, nên loss là một cái bát và đây là cực tiểu duy nhất của nó. Số điều kiện là $$\kappa \approx 8.5$$.
- Gradient descent trên loss này cần $$\eta < 2/14.3 \approx 0.14$$. Ngay cả với learning rate cố định tốt nhất, hướng chậm nhất chỉ co lại theo thừa số $$(\kappa - 1)/(\kappa + 1) \approx 0.79$$ mỗi bước. Phương pháp Newton cần một bước.

</details>

Hình 2 làm điều tương tự với dữ liệu thật: dự đoán nồng độ cồn của rượu vang từ 12 đặc trưng. Loss giờ được lấy trung bình trên $$n$$ mẫu, nên ma trận Hessian là $$2X^\top X / n$$, một ma trận 12 × 12. Các vòng tròn được đo trong một lần chạy gradient descent thật, còn các đường là dự đoán của mục về số điều kiện.

<figure class="nb-fig">
<img src="/assets/img/notebook/jacobian-hessian-wine-curvature.png" alt="Ba ô hình. a: 12 trị riêng của ma trận Hessian bình phương tối thiểu cho dữ liệu rượu vang, theo thang log, đã sắp xếp; với đơn vị gốc chúng giảm từ khoảng 200,000 xuống 0.016, với đặc trưng đã chuẩn hóa thì từ 9.3 xuống 0.21. b: sai số tuyệt đối của gradient descent theo ba vector riêng, theo số bước, trên thang log; các vòng tròn đo được nằm đúng trên các đường thẳng; hướng có trị riêng lớn nhất và nhỏ nhất co lại chậm với thừa số −0.96 và +0.96, hướng thứ sáu co lại nhanh với thừa số 0.74. c: phần loss vượt trên giá trị cực tiểu theo số bước, trên thang log; gradient descent lúc đầu giảm nhanh rồi giảm theo một đường thẳng chậm, luôn nằm dưới đường nét đứt của trường hợp xấu nhất; một mũi tên đánh dấu rằng phương pháp Newton tới cực tiểu sau một bước." loading="lazy">
<figcaption>Hình 2. Độ cong của một loss thật: dự đoán nồng độ cồn của 178 mẫu rượu vang. (a) 12 trị riêng của ma trận Hessian. Chuẩn hóa các đặc trưng làm số điều kiện giảm từ 1.2·10⁷ xuống 45. (b) Dọc theo mỗi vector riêng, khoảng cách tới bộ trọng số tốt nhất được nhân với một thừa số cố định ở mỗi bước. (c) Phần loss vượt trên giá trị cực tiểu. Gradient descent cần 25 bước để làm nó nhỏ đi 100 lần. Một bước Newton là tới cực tiểu. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Wine recognition data, Forina và cộng sự, UCI Machine Learning Repository, CC BY 4.0 (bản đi kèm scikit-learn). Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một lớp tuyến tính $$\mathbf{y} = W\mathbf{x}$$ có $$W = \begin{bmatrix} 1 & 0 & 2 \\ 1 & 1 & 0 \end{bmatrix}$$, đầu vào $$\mathbf{x} = (3, 1, 0)$$, và các đạo hàm của loss theo đầu ra là $$\boldsymbol\delta = \partial L / \partial \mathbf{y} = (2, -1)$$. Hãy tính $$\partial L / \partial W$$ và $$\partial L / \partial \mathbf{x}$$.</summary>

Phần tử $$(i, j)$$ là $$\delta_i x_j$$, nên $$\partial L / \partial W = \boldsymbol\delta\, \mathbf{x}^\top = \begin{bmatrix} 2 \cdot 3 & 2 \cdot 1 & 2 \cdot 0 \\ -1 \cdot 3 & -1 \cdot 1 & -1 \cdot 0 \end{bmatrix} = \begin{bmatrix} 6 & 2 & 0 \\ -3 & -1 & 0 \end{bmatrix}$$, một ma trận $$2 \times 3$$ giống $$W$$. Với đầu vào, lấy tích vô hướng của từng cột của $$W$$ với $$\boldsymbol\delta$$: $$\partial L / \partial \mathbf{x} = W^\top \boldsymbol\delta = (2 - 1,\ 0 - 1,\ 4 + 0) = (1, -1, 4)$$, có ba thành phần giống $$\mathbf{x}$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Tại một điểm có gradient bằng 0, ma trận Hessian là $$H = \begin{bmatrix} 2 & 4 \\ 4 & 2 \end{bmatrix}$$. Cả hai phần tử trên đường chéo đều dương; điểm đó có phải cực tiểu không?</summary>

Không. Nhân ra ta thấy $$H(1, 1) = (6, 6)$$ và $$H(1, -1) = (-2, 2)$$, nên các trị riêng là 6 dọc theo $$(1, 1)$$ và $$-2$$ dọc theo $$(1, -1)$$. Một trị riêng dương và một trị riêng âm, nên đây là điểm yên ngựa. Một ví dụ có ma trận Hessian này là $$f = x^2 + 4xy + y^2$$ tại $$(0, 0)$$. Dọc theo $$(1, -1)$$ nó đi xuống: $$f(t, -t) = t^2 - 4t^2 + t^2 = -2t^2$$. Các phần tử trên đường chéo chỉ mô tả độ cong dọc theo trục $$x$$ và trục $$y$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một loss chỉ gồm các số hạng đến bậc hai có ma trận Hessian với các trị riêng 0.5 và 50. Learning rate phải nhỏ hơn bao nhiêu để gradient descent ổn định, và với learning rate cố định tốt nhất thì khoảng cách tới cực tiểu co lại nhanh cỡ nào?</summary>

Nó ổn định khi $$\eta < 2/\lambda_{\max} = 2/50 = 0.04$$. Số điều kiện là $$\kappa = 50/0.5 = 100$$. Với learning rate cố định tốt nhất $$\eta = 2/(\lambda_{\min} + \lambda_{\max})$$, mỗi bước nhân khoảng cách theo những hướng chậm nhất với $$(\kappa - 1)/(\kappa + 1) = 99/101 \approx 0.98$$. Cần khoảng 230 bước để nó nhỏ đi 100 lần (xem [Vì sao số điều kiện lớn làm gradient descent chậm lại](#why-a-large-condition-number-slows-gradient-descent)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với một loss chỉ gồm các số hạng đến bậc hai, phương pháp Newton chỉ cần một bước, bất kể số điều kiện. Vậy vì sao các mạng sâu vẫn được huấn luyện bằng các phương pháp bậc nhất, chỉ dùng gradient?</summary>

Newton cần ma trận Hessian, mà ma trận này có $$n^2$$ phần tử với $$n$$ tham số: $$10^{18}$$ phần tử cho một tỷ tham số, quá nhiều để lưu, mà phương pháp này còn phải giải một hệ phương trình với ma trận đó. Gradient chỉ có $$n$$ thành phần. Các phương pháp huấn luyện như Adam giữ thêm vài con số cho mỗi tham số để điều chỉnh độ dài bước của từng tham số.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mạng có một lớp ReLU với 4096 đầu vào và 4096 đầu ra. Backpropagation làm gì với ma trận Jacobian của nó?</summary>

Nó không bao giờ dựng ma trận đó ra. Ma trận Jacobian có số 1 trên đường chéo ở chỗ đầu vào dương, và số 0 ở mọi chỗ khác. Vì vậy, để nhân hàng $$\boldsymbol\delta^\top$$ với $$J$$, chỉ cần cho các thành phần của $$\boldsymbol\delta$$ bằng 0 ở chỗ đầu vào âm. Ma trận đầy đủ sẽ có khoảng 16.8 triệu phần tử, và nhiều nhất chỉ 4096 phần tử khác 0.

</details>

## Tìm hiểu thêm {#learn-more}

- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 5 (Vector Calculus), các mục về gradient của hàm có giá trị vector (ma trận Jacobian), gradient của ma trận, các đẳng thức hữu ích và đạo hàm bậc cao.
- [Deep Learning book](https://www.deeplearningbook.org/): chương 4, mục 4.3.1 (Beyond the Gradient: Jacobian and Hessian Matrices); chương 6, mục 6.5 (Back-Propagation) về gradient của tensor.
- [CS229 cheatsheets](https://stanford.edu/~shervine/teaching/cs-229/): "Linear algebra and calculus refresher", phần giải tích ma trận (gradient, Hessian, các đẳng thức hữu ích).
- [Boyd & Vandenberghe, Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/): chương 9 (Unconstrained Minimization), về gradient descent, số điều kiện và phương pháp Newton.
- [JAX, The Autodiff Cookbook](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html): các tích Jacobian–vector, vector–Jacobian và Hessian–vector chỉ trong vài dòng code.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Ma trận Hessian của một loss bình phương tối thiểu thật: dự đoán nồng độ cồn của 178 mẫu rượu vang từ 12 số đo hóa học còn lại của chúng. (a) Các trị riêng của H = (2/n) XᵀX. Khi các đặc trưng ở đơn vị gốc, số điều kiện là 1.2·10⁷. Trị riêng lớn nhất gần như hoàn toàn đến từ một đặc trưng, lượng proline (một axit amin), được đo bằng mg/L và có giá trị hàng trăm. Sau khi chuẩn hóa từng đặc trưng, κ = 45.

(b) Gradient descent với các đặc trưng đã chuẩn hóa và learning rate cố định tốt nhất η = 2/(λ\_min + λ\_max) = 0.21. Ở đây w\* là bộ trọng số tốt nhất, và sai số w − w\* được mô tả bằng các tọa độ của nó dọc theo các vector riêng của H. Mỗi tọa độ được nhân với thừa số riêng 1 − ηλᵢ của nó ở mỗi bước: −0.96 theo hướng dốc nhất (sai số đổi dấu mỗi bước), +0.96 theo hướng phẳng nhất, và +0.74 theo một hướng ở giữa, hướng này xuống dưới 10⁻⁸ trong vòng 60 bước.

(c) Vì vậy loss cần 25 bước để giảm 100 lần và sau 60 bước vẫn còn cao hơn cực tiểu 1.6·10⁻⁴. Đường nét đứt là trường hợp xấu nhất ((κ − 1)/(κ + 1))²ᵗ sau t bước; số mũ là 2t chứ không phải t, vì loss tăng theo bình phương khoảng cách. Một bước Newton từ w = 0, cho ra w = −H⁻¹∇L(0), tới đúng cực tiểu, chỉ lệch do sai số làm tròn.

</div>
