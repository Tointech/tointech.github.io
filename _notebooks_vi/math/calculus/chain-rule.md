---
title: Chain Rule
subtitle: "Quy tắc chuỗi"
updated: 2027-01-02
order: 3
tags: [calculus]
---

> **Vì sao quan trọng?** Một mạng nơ-ron là một chuỗi dài các hàm đơn giản. Mỗi lớp nhân các đầu vào với trọng số, cộng kết quả lại rồi áp dụng một hàm có đồ thị không phải là đường thẳng. Ở cuối chuỗi, loss được tính ra. Quy tắc chuỗi (chain rule) cho biết cách lấy đạo hàm của cả chuỗi từ đạo hàm của từng mắt xích. Backpropagation (lan truyền ngược), thuật toán dùng để huấn luyện các mạng sâu, chính là quy tắc chuỗi áp dụng theo một thứ tự cần ít phép tính.

**Cần biết trước:** [[Derivatives]] · [[Partial Derivatives and Gradients]] · [[Matrices]]<br>**Đọc tiếp:** [[Jacobian, Hessian and Matrix Calculus]] · [[Backpropagation]] · [[Neural Networks]]
{: .nb-path}

## Tốc độ thay đổi thì nhân với nhau {#rates-multiply}

Một chuỗi hàm số hoạt động như một chuỗi bánh răng. Nếu bánh răng $$u$$ quay nhanh gấp 3 lần bánh răng $$x$$, và bánh răng $$z$$ quay nhanh gấp 2 lần $$u$$, thì $$z$$ quay nhanh gấp $$3 \times 2 = 6$$ lần $$x$$. Các tốc độ nhân với nhau, và đó là điều quy tắc chuỗi nói về đạo hàm.

Với hàm số, tốc độ chính là đạo hàm: đầu ra thay đổi bao nhiêu trên mỗi đơn vị thay đổi của đầu vào. Lấy $$z = \sin(x^2)$$. Đó là hai cỗ máy nối tiếp: máy thứ nhất bình phương $$x$$ để ra $$u$$, máy thứ hai lấy sin của $$u$$ để ra $$z$$.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/chain-rule.svg" alt="" width="120" height="84">
<div markdown="1">

**Một cú đẩy nhẹ.** Đẩy $$x$$ sang phải một chút, từ 1 đến 1.3. $$u$$ dịch đi bao xa? Còn $$z$$ thì sao?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="chain" data-config='{"fn":"sin","x":1,"h":0.3}'></div>
<figcaption>Bấm nút và theo dõi thanh màu. Nó cho thấy mức thay đổi của x, rồi của u, rồi của z. Ba trục số có cùng tỉ lệ, nên bạn có thể so sánh các độ dài. Sau đó cho Δx, mức thay đổi của x, nhỏ lại và so sánh hai con số ở dưới cùng.</figcaption>
</figure>

Bạn thấy gì?

- **Mức thay đổi có độ dài mới sau mỗi cỗ máy.** Khi $$x$$ đi từ 1 đến 1.3, tức thay đổi 0.3, $$u = x^2$$ đi từ 1 đến 1.69, tức thay đổi 0.69. Khi đó $$z = \sin u$$ đi từ 0.841 đến 0.993, tức thay đổi khoảng 0.151. Máy thứ nhất kéo dài mức thay đổi, máy thứ hai thu ngắn nó.
- **Các hệ số nhân với nhau.** Hai hệ số là $$0.69/0.3 = 2.3$$ và $$0.151/0.69 \approx 0.22$$. Kết hợp lại ta được $$2.3 \cdot 0.22 \approx 0.5$$, và quả thật $$0.151/0.3 \approx 0.5$$.
- **Khi mức thay đổi của $$x$$ nhỏ dần, mỗi hệ số tiến về một đạo hàm.** Với máy thứ nhất, đó là $$2x$$, bằng 2 tại $$x = 1$$. Với máy thứ hai, đó là $$\cos u$$, bằng $$\cos 1 \approx 0.54$$ tại $$u = 1$$.

Tổng quát, gọi $$u = g(x)$$ là máy thứ nhất và $$z = f(u)$$ là máy thứ hai. Cùng nhau, chúng tính $$z = f(g(x))$$, gọi là **hàm hợp** (composition) của $$f$$ và $$g$$. Thay đổi $$x$$ một lượng rất nhỏ thì $$u$$ thay đổi gấp $$g'(x)$$ lần. Thay đổi này của $$u$$ lại làm $$z$$ thay đổi gấp $$f'(u)$$ lần nữa:

$$
\frac{dz}{dx} = \frac{dz}{du} \cdot \frac{du}{dx}, \qquad \text{i.e.} \qquad \big(f(g(x))\big)' = f'(g(x))\, g'(x).
$$

### Vì sao các tốc độ nhân với nhau {#why-the-rates-multiply}

Ở gần một điểm, một đường cong trơn gần như trùng với tiếp tuyến của nó ([[Derivatives]]). Trên tiếp tuyến, mức thay đổi của đầu ra bằng mức thay đổi của đầu vào nhân với một số cố định, tức độ dốc. Hai phép nhân như vậy nối tiếp nhau cũng giống như một phép nhân với tích của hai độ dốc.

Đây là lập luận đó viết bằng ký hiệu. Thay đổi $$x$$ một lượng nhỏ $$h$$. Ký hiệu $$\Delta u$$ nghĩa là "mức thay đổi của $$u$$". Hàm bên trong $$g$$ thay đổi

$$
\Delta u = g(x + h) - g(x) \approx g'(x)\, h .
$$

Hàm bên ngoài $$f$$ nhận một đầu vào đã dịch đi $$\Delta u$$, nên đầu ra của nó thay đổi

$$
\Delta z \approx f'(u)\, \Delta u \approx f'(u)\, g'(x)\, h .
$$

Vậy đầu ra thay đổi $$f'(u)\, g'(x)$$ nhân với $$h$$, và con số đứng trước $$h$$ chính là đạo hàm. Với $$u = g(x)$$, nó là $$f'(g(x))\, g'(x)$$. (Một chứng minh đầy đủ còn phải chỉ ra rằng các sai số ẩn trong hai dấu ≈ biến mất khi $$h \to 0$$.)

### Ví dụ: sin(x²) {#example-sinx}

Hãy áp dụng công thức cho hàm trong hình động. Hàm trong là $$u = x^2$$, có đạo hàm $$2x$$. Hàm ngoài là $$z = \sin u$$, có đạo hàm $$\cos u$$. Vậy $$\frac{dz}{dx} = \cos(x^2) \cdot 2x$$, và tại $$x = 1$$ nó bằng $$2\cos 1 \approx 1.081$$.

Kiểm tra bằng một bước nhỏ 0.001: $$\big(\sin(1.001^2) - \sin 1\big)/0.001 \approx 1.079$$. ✓

Một lỗi hay gặp là quên đạo hàm của hàm trong. Với $$e^{3x}$$, hàm trong là $$3x$$ có đạo hàm 3, nên $$\frac{d}{dx} e^{3x} = 3e^{3x}$$, chứ không phải $$e^{3x}$$.

## Cộng theo nhiều đường đi {#adding-up-several-paths}

**Hai cỗ máy đặt cạnh nhau.** Cho tới giờ, các máy đứng nối tiếp nhau. Bây giờ giả sử $$x$$ đi vào hai cỗ máy, và đầu ra của cả hai cùng đi vào $$z$$. Khi đó một thay đổi của $$x$$ tới được $$z$$ theo hai đường.

Lấy $$u_1 = 2x$$, $$u_2 = x + 1$$ và $$z = u_1 u_2$$. Tại $$x = 1$$, ta có $$u_1 = 2$$, $$u_2 = 2$$ và $$z = 4$$. Tăng $$x$$ thêm 0.01 rồi đi theo từng đường, giữ máy còn lại cố định:

1. Qua $$u_1$$: $$u_1 = 2x$$ tăng 0.02. Trong $$z = u_1 u_2$$, nó được nhân với $$u_2 = 2$$, nên $$z$$ tăng 0.04.
2. Qua $$u_2$$: $$u_2 = x + 1$$ tăng 0.01. Nó được nhân với $$u_1 = 2$$, nên $$z$$ tăng 0.02.

Cộng lại, $$z$$ tăng 0.06. Mức này gấp sáu lần thay đổi của $$x$$, nên đạo hàm là $$4 + 2 = 6$$. Nhân ra cũng được kết quả ấy: $$z = 2x(x + 1) = 2x^2 + 2x$$ có độ dốc $$4x + 2$$, bằng 6 tại $$x = 1$$. (Giá trị mới chính xác là $$2.02 \cdot 2.01 = 4.0602$$. Phần thừa 0.0002 là tích $$0.02 \cdot 0.01$$ của hai thay đổi nhỏ. Khi bước nhỏ hơn, nó trở nên không đáng kể so với phần còn lại.)

Tổng quát, nếu $$x$$ ảnh hưởng đến $$z$$ qua nhiều biến trung gian $$u_1, \dots, u_k$$, ta nhân dọc theo từng đường đi rồi cộng các kết quả lại. Chữ $$\partial$$ cong là ký hiệu của đạo hàm riêng, khi các biến khác được giữ cố định:

$$
\frac{\partial z}{\partial x} = \sum_{j=1}^{k} \frac{\partial z}{\partial u_j} \, \frac{\partial u_j}{\partial x}.
$$

Lý do cũng giống như trong ví dụ. Thay đổi $$x$$ một lượng $$h$$ làm mỗi $$u_j$$ dịch đi khoảng $$\Delta u_j = \frac{\partial u_j}{\partial x} h$$. Còn $$z$$ là hàm của tất cả các $$u_j$$, nên theo xấp xỉ tuyến tính cho nhiều biến ([[Partial Derivatives and Gradients]]), nó thay đổi khoảng $$\Delta z \approx \sum_j \frac{\partial z}{\partial u_j}\, \Delta u_j$$. Chia cho $$h$$, ta được công thức trên.

Các đường đi cũng có thể gặp nhau ở một con số được dùng hai lần. Lấy $$L = (wx)^2 + wx$$ với $$w = 3$$ và $$x = 2$$, và viết $$u = wx = 6$$, nên $$L = u^2 + u$$. Một đường đi từ $$u$$ qua phép bình phương, với đạo hàm $$2u = 12$$. Đường kia đi thẳng từ $$u$$ vào tổng, với đạo hàm 1. Cộng lại, $$\partial L/\partial u = 2u + 1 = 13$$. Vì $$\partial u/\partial w = x = 2$$, ta được $$\partial L / \partial w = 13 \cdot 2 = 26$$.

Bỏ sót một trong các đường đi là một lỗi thật sự hay xảy ra trong code. Mỗi khi một giá trị được dùng ở hai chỗ, đạo hàm theo nó là tổng của cả hai đóng góp. Trong các mạng, chuyện này rất thường gặp: cùng một trọng số có thể được dùng ở nhiều vị trí, hoặc đầu vào của một khối vừa được xử lý, vừa được cộng vào đầu ra của khối đó (gọi là [[Residual Connections|kết nối tắt]]).

Các phép tính lớn có rất nhiều đường đi, nhưng ta không bao giờ phải liệt kê chúng. Hình 1 cho một ví dụ. Có ba cách đi từ $$X$$ đến $$Y$$ và ba cách đi từ $$Y$$ đến $$Z$$. Các chữ Hy Lạp là đạo hàm dọc theo từng đoạn nối. Mỗi cách đến $$Y$$ ghép được với mỗi cách đi tiếp, tạo thành $$3 \cdot 3 = 9$$ đường đi với các tích như $$\alpha\delta$$. Nhưng tổng của cả chín tích bằng $$(\alpha + \beta + \gamma)(\delta + \epsilon + \zeta)$$. Vì vậy chỉ cần cộng ba đóng góp đi tới $$Y$$ rồi đi tiếp với một con số duy nhất đó.

<figure class="nb-fig">
<img src="/assets/img/notebook/chain-rule-forward-reverse-paths.png" alt="Hai bản sao của một đồ thị với các nút X, Y và Z, ba cạnh từ X đến Y ghi alpha, beta, gamma và ba cạnh từ Y đến Z ghi delta, epsilon, zeta. Phía trên, chế độ xuôi (mũi tên chỉ sang phải): các nút chứa dX/dX = 1, dY/dX = alpha + beta + gamma, và dZ/dX = (alpha + beta + gamma)(delta + epsilon + zeta). Phía dưới, chế độ ngược (mũi tên chỉ sang trái): các nút chứa dZ/dZ = 1, dZ/dY = delta + epsilon + zeta, và dZ/dX bằng cùng tích đó." width="600" loading="lazy">
<figcaption>Hình 1. Cộng các đường đi tại từng nút. Trên: đi từ trái sang phải, gọi là chế độ xuôi (forward mode), mỗi nút nhận đạo hàm của giá trị của chính nó theo X. Dưới: đi từ phải sang trái, gọi là chế độ ngược (reverse mode), mỗi nút nhận đạo hàm của Z theo giá trị của nó. Cả hai đều kết thúc ở (α + β + γ)(δ + ε + ζ) mà không cần liệt kê chín đường đi. Mục về chế độ xuôi và chế độ ngược bên dưới so sánh hai chiều này.
<span class="nb-credit">Nguồn: Christopher Olah (2015), <a href="https://colah.github.io/posts/2015-08-Backprop/">Calculus on Computational Graphs: Backpropagation</a>, mục "Factoring Paths".</span></figcaption>
</figure>

## Quy tắc chuỗi cho vector {#the-chain-rule-for-vectors}

Trong một mạng, mỗi cỗ máy nhận một vector và trả về một vector: $$\mathbf{u} = g(\mathbf{x})$$ và $$\mathbf{z} = f(\mathbf{u})$$. Khi đó mỗi cặp gồm một thành phần đầu ra và một thành phần đầu vào có một đạo hàm. Ta gom chúng vào một ma trận, mỗi đầu ra một hàng, mỗi đầu vào một cột. Ma trận này gọi là **ma trận Jacobian** (bài [[Jacobian, Hessian and Matrix Calculus]] nói kỹ về nó).

**Tính tay.** Cho máy thứ nhất tính hai số, $$u_1 = x_1 x_2$$ và $$u_2 = x_1 + x_2$$. Máy thứ hai nhân chúng để được một số, $$z = u_1 u_2$$. Tại $$\mathbf{x} = (2, 1)$$, ta có $$\mathbf{u} = (2 \cdot 1,\ 2 + 1) = (2, 3)$$.

Ma trận Jacobian $$J_g$$ của máy thứ nhất có một hàng cho $$u_1$$ và một hàng cho $$u_2$$. Đạo hàm của $$u_1 = x_1 x_2$$ theo $$x_1$$ và $$x_2$$ là $$x_2 = 1$$ và $$x_1 = 2$$. Đạo hàm của $$u_2 = x_1 + x_2$$ là 1 và 1. Ma trận Jacobian $$J_f$$ của máy thứ hai chỉ có một hàng, vì chỉ có một đầu ra. Các phần tử của nó là đạo hàm của $$u_1 u_2$$ theo $$u_1$$ và $$u_2$$, tức là $$u_2 = 3$$ và $$u_1 = 2$$:

$$
J_g = \begin{bmatrix} x_2 & x_1 \\ 1 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 2 \\ 1 & 1 \end{bmatrix}, \qquad
J_f = \begin{bmatrix} u_2 & u_1 \end{bmatrix} = \begin{bmatrix} 3 & 2 \end{bmatrix} .
$$

Giờ hãy hỏi $$z$$ thay đổi thế nào theo $$x_1$$. Có hai đường đi, nên ta nhân dọc từng đường rồi cộng lại: $$3 \cdot 1$$ qua $$u_1$$ cộng $$2 \cdot 1$$ qua $$u_2$$ được 5. Với $$x_2$$, hai đường đi cho $$3 \cdot 2 + 2 \cdot 1 = 8$$. Phép nhân hai ma trận, hàng nhân cột, tính đúng các tổng này:

$$
J_f J_g = \begin{bmatrix} 3 & 2 \end{bmatrix} \begin{bmatrix} 1 & 2 \\ 1 & 1 \end{bmatrix} = \begin{bmatrix} 5 & 8 \end{bmatrix} .
$$

Kiểm tra trực tiếp: $$z = x_1 x_2 (x_1 + x_2) = x_1^2 x_2 + x_1 x_2^2$$. Tại $$(2, 1)$$, $$\partial z / \partial x_1 = 2x_1 x_2 + x_2^2 = 4 + 1 = 5$$ và $$\partial z / \partial x_2 = x_1^2 + 2x_1 x_2 = 4 + 4 = 8$$. ✓

**Tổng quát.** Cho $$\mathbf{x}$$ có $$n$$ thành phần, $$\mathbf{u} = g(\mathbf{x})$$ có $$k$$ thành phần và $$\mathbf{z} = f(\mathbf{u})$$ có $$m$$ thành phần. Khi đó $$J_g$$ có $$k$$ hàng và $$n$$ cột, và phần tử ở hàng $$l$$, cột $$j$$ của nó là $$\partial u_l / \partial x_j$$. $$J_f$$ có $$m$$ hàng và $$k$$ cột, với các phần tử $$\partial z_i / \partial u_l$$. Lấy một đầu ra $$z_i$$ và một đầu vào $$x_j$$. Có một đường đi qua mỗi thành phần $$u_l$$ trong $$k$$ thành phần, nên quy tắc nhiều đường đi cho

$$
\frac{\partial z_i}{\partial x_j} = \sum_{l=1}^{k} \frac{\partial z_i}{\partial u_l} \, \frac{\partial u_l}{\partial x_j} = \sum_{l=1}^{k} (J_f)_{il}\, (J_g)_{lj} = (J_f J_g)_{ij} .
$$

Tổng ở giữa là quy tắc "hàng nhân cột" của phép nhân ma trận. Vậy ma trận Jacobian của cả chuỗi, viết là $$J_{f \circ g}$$ trong đó $$f \circ g$$ nghĩa là "$$g$$ trước, rồi $$f$$", là tích

$$
J_{f \circ g} = J_f \, J_g .
$$

Bài [[Matrices]] đã cho thấy: làm một phép biến đổi tuyến tính rồi làm tiếp một phép khác thì nhân các ma trận của chúng. Ở đây cũng vậy. Với một bước nhỏ $$\mathbf{h}$$, đầu ra của $$g$$ thay đổi khoảng $$J_g \mathbf{h}$$. Hàm $$f$$ biến thay đổi này thành khoảng $$J_f (J_g \mathbf{h}) = (J_f J_g)\, \mathbf{h}$$.

Các kích thước $$(m \times k)(k \times n)$$ khớp nhau vì đầu ra của $$g$$ là đầu vào của $$f$$, với $$k$$ thành phần. Thứ tự rất quan trọng: hàm được áp dụng sau cùng đứng bên trái. Theo thứ tự ngược lại, $$J_g J_f$$, các kích thước thường còn không khớp nhau.

## Backward pass trên đồ thị tính toán {#the-backward-pass-on-a-computation-graph}

Để áp dụng quy tắc chuỗi cho một phép tính dài, hãy vẽ nó thành một **đồ thị tính toán** (computation graph): các đầu vào ở bên trái, mỗi phép toán đơn giản là một nút, và loss ở bên phải. Hình 2 vẽ một đồ thị như vậy. Đi qua đồ thị hai lượt là có mọi đạo hàm:

- **Forward pass (lượt xuôi):** tính giá trị của mọi nút, từ trái sang phải.
- **Backward pass (lượt ngược):** tính đạo hàm của loss $$L$$ theo giá trị của mọi nút, từ phải sang trái. Bắt đầu với $$\partial L / \partial L = 1$$, vì $$L$$ thay đổi đúng bằng chính nó. Tại mỗi nút, lấy đạo hàm đi tới từ bên phải. Nhân nó với **đạo hàm cục bộ** (local derivative) của nút, tức đạo hàm của đầu ra của nút theo một đầu vào của nó, rồi chuyển kết quả cho đầu vào đó. Khi một giá trị đi vào nhiều nút, hãy **cộng** các đạo hàm quay về từ những nút đó, như trong mục về nhiều đường đi.

<figure class="nb-fig">
<svg viewBox="0 0 620 255" width="620" role="img" aria-label="Đồ thị tính toán của L=(wx+b-y)^2 với các giá trị lượt xuôi và gradient lượt ngược">
<circle class="ax fb" cx="45" cy="50" r="18"/>
<text class="tb tc" x="45" y="49">w</text>
<text class="ts tc" x="45" y="62">3</text>
<circle class="ax fb" cx="45" cy="130" r="18"/>
<text class="tb tc" x="45" y="129">x</text>
<text class="ts tc" x="45" y="142">2</text>
<circle class="ax fb" cx="215" cy="175" r="18"/>
<text class="tb tc" x="215" y="174">b</text>
<text class="ts tc" x="215" y="187">1</text>
<circle class="ax fb" cx="385" cy="175" r="18"/>
<text class="tb tc" x="385" y="174">y</text>
<text class="ts tc" x="385" y="187">5</text>
<line class="c1 thin" x1="63" y1="55" x2="153.3" y2="80.1"/>
<polygon class="f1" points="160,82 152.4,83.2 154.1,77.1"/>
<line class="c1 thin" x1="63" y1="125" x2="153.3" y2="99.9"/>
<polygon class="f1" points="160,98 154.1,102.9 152.4,96.8"/>
<line class="c1 thin" x1="270" y1="90" x2="323" y2="90"/>
<polygon class="f1" points="330,90 323,93.2 323,86.8"/>
<line class="c1 thin" x1="233" y1="169" x2="324.2" y2="107.9"/>
<polygon class="f1" points="330,104 325.9,110.5 322.4,105.3"/>
<line class="c1 thin" x1="440" y1="90" x2="493" y2="90"/>
<polygon class="f1" points="500,90 493,93.2 493,86.8"/>
<line class="c1 thin" x1="403" y1="169" x2="494.2" y2="107.9"/>
<polygon class="f1" points="500,104 495.9,110.5 492.4,105.3"/>
<rect class="ax fb" x="160" y="68" width="110" height="44" rx="8"/>
<text class="tb tc" x="215" y="88">u = w·x</text>
<text class="ts tc" x="215" y="104">= 6</text>
<rect class="ax fb" x="330" y="68" width="110" height="44" rx="8"/>
<text class="tb tc" x="385" y="88">z = u + b</text>
<text class="ts tc" x="385" y="104">= 7</text>
<rect class="ax fb" x="500" y="68" width="110" height="44" rx="8"/>
<text class="tb tc" x="555" y="88">L = (z − y)²</text>
<text class="ts tc" x="555" y="104">= 4</text>
<text class="f2" x="112" y="50" font-size="12" text-anchor="middle" font-weight="700">∂L/∂w = 8</text>
<text class="f2" x="112" y="146" font-size="12" text-anchor="middle" font-weight="700">∂L/∂x = 12</text>
<text class="f2" x="300" y="76" font-size="12" text-anchor="middle" font-weight="700">∂L/∂u = 4</text>
<text class="f2" x="194" y="180" font-size="12" text-anchor="end" font-weight="700">∂L/∂b = 4</text>
<text class="f2" x="470" y="76" font-size="12" text-anchor="middle" font-weight="700">∂L/∂z = 4</text>
<text class="f2" x="555" y="135" font-size="12" text-anchor="middle" font-weight="700">∂L/∂L = 1</text>
<text class="ts" x="20" y="228">Xuôi (mũi tên xanh): tính các giá trị từ trái → phải.</text>
<text class="ts" x="20" y="244">Ngược (cam): nhân đạo hàm cục bộ từ phải → trái, vd. ∂L/∂w = ∂L/∂z · ∂z/∂u · ∂u/∂w = 4 · 1 · 2 = 8.</text>
</svg>
<figcaption>Hình 2. Đồ thị tính toán của L = (w·x + b − y)² với w = 3, x = 2, b = 1, y = 5. Các giá trị được tính từ trái sang phải. Các đạo hàm của L (màu cam) được tính từ phải sang trái, mỗi đạo hàm bằng đạo hàm ở bên phải nó nhân với một đạo hàm cục bộ.</figcaption>
</figure>

### Tính tay một mô hình tí hon {#a-tiny-model-by-hand}

Đây là các bước trong Hình 2. Mô hình dự đoán $$z = w x + b$$, với trọng số $$w = 3$$ và một hằng số $$b = 1$$ gọi là bias. Đầu vào là $$x = 2$$ và câu trả lời đúng, tức giá trị đích, là $$y = 5$$. Loss là bình phương của sai số, $$L = (z - y)^2$$.

Lượt xuôi: $$u = w x = 3 \cdot 2 = 6$$, rồi $$z = u + b = 6 + 1 = 7$$, rồi $$L = (7 - 5)^2 = 4$$.

Lượt ngược, từ phải sang trái:

1. Phép bình phương: $$\partial L / \partial z = 2(z - y) = 2 \cdot 2 = 4$$.
2. Nút $$+$$ tính $$z = u + b$$. Nếu $$u$$ hoặc $$b$$ tăng một lượng, $$z$$ tăng đúng lượng đó, nên cả hai đạo hàm cục bộ đều bằng 1: $$\partial L / \partial u = 4 \cdot 1 = 4$$ và $$\partial L / \partial b = 4 \cdot 1 = 4$$.
3. Nút $$\times$$ tính $$u = w x$$. Các đạo hàm cục bộ của nó là $$\partial u / \partial w = x = 2$$ và $$\partial u / \partial x = w = 3$$. Vậy $$\partial L / \partial w = 4 \cdot 2 = 8$$ và $$\partial L / \partial x = 4 \cdot 3 = 12$$.

Kiểm tra $$\partial L / \partial w = 8$$ bằng một bước nhỏ: với $$w = 3.001$$, dự đoán là $$z = 3.001 \cdot 2 + 1 = 7.002$$ và loss là $$2.002^2 = 4.008004$$. Nó tăng $$0.008004$$, nên độ dốc là $$0.008004 / 0.001 \approx 8.004$$. ✓

Giờ hãy dùng các đạo hàm để cải thiện mô hình. Một bước gradient descent với learning rate $$\eta = 0.01$$ trừ đi $$\eta$$ lần đạo hàm: $$w$$ thành $$3 - 0.01 \cdot 8 = 2.92$$ và $$b$$ thành $$1 - 0.01 \cdot 4 = 0.96$$. Dự đoán bây giờ là $$2.92 \cdot 2 + 0.96 = 6.8$$ thay vì 7, gần giá trị đích 5 hơn, và loss giảm từ 4 xuống $$1.8^2 = 3.24$$.

## Chế độ xuôi và chế độ ngược {#forward-mode-and-reverse-mode}

Lấy một mạng có ba lớp. Đầu vào $$\mathbf{x}$$ đi qua lớp thứ nhất cho ra vector $$\mathbf{h}_1$$, qua lớp thứ hai cho ra $$\mathbf{h}_2$$ và qua lớp thứ ba cho ra $$\mathbf{h}_3$$. Từ $$\mathbf{h}_3$$ ta tính loss $$L$$, một con số duy nhất. Gọi $$J_1, J_2, J_3$$ là ma trận Jacobian của ba lớp. Quy tắc chuỗi cho vector cho ta đạo hàm của loss dưới dạng một tích dài:

$$
\frac{\partial L}{\partial \mathbf{x}} = \frac{\partial L}{\partial \mathbf{h}_3}\; J_3\; J_2\; J_1 .
$$

Với ma trận, $$(AB)C = A(BC)$$. Vì vậy ta có thể bắt đầu nhân từ đầu nào cũng được, và kết quả như nhau. Nhưng **số phép nhân** thì khác. Giả sử mọi vector trong chuỗi có $$d$$ thành phần. Khi đó mỗi $$J$$ là một ma trận $$d \times d$$. Thừa số đầu tiên $$\partial L / \partial \mathbf{h}_3$$ có một đầu ra và $$d$$ đầu vào, nên nó chỉ là một hàng, $$1 \times d$$. Gọi hàng này là $$\mathbf{r}$$.

Hãy đếm với $$d = 3$$. Một hàng $$1 \times 3$$ nhân một ma trận $$3 \times 3$$ cho 3 phần tử, mỗi phần tử cần 3 phép nhân, tổng cộng 9. Một ma trận $$3 \times 3$$ nhân một ma trận $$3 \times 3$$ cho 9 phần tử, mỗi phần tử cần 3 phép nhân, tổng cộng 27.

| Thứ tự | Tích thứ nhất | Thứ hai | Thứ ba | Tổng |
| --- | --- | --- | --- | --- |
| Từ loss: $$((\mathbf{r} J_3) J_2) J_1$$ | 9 | 9 | 9 | 27 |
| Từ đầu vào: $$\mathbf{r} (J_3 (J_2 J_1))$$ | 27 | 27 | 9 | 63 |

Hai thứ tự này có tên riêng:

- **Chế độ ngược** (reverse mode) bắt đầu ở loss. Kết quả trung gian luôn chỉ là một hàng, nên bước nào cũng rẻ. Đây chính là backward pass ở mục trước.
- **Chế độ xuôi** (forward mode) bắt đầu ở đầu vào. Kết quả trung gian là một ma trận vuông đầy đủ, nên bước nào cũng đắt, trừ bước cuối.

<details class="nb-more" markdown="1">
<summary markdown="span">Thử tính: với $$d = 1000$$, mỗi thứ tự cần bao nhiêu phép nhân?</summary>

- **Chế độ ngược** (reverse mode) nhân từ bên trái, bắt đầu ở loss. Hàng đó nhân $$J_3$$ lại là một hàng, hàng này nhân $$J_2$$ lại là một hàng, cứ thế tiếp tục. Mỗi bước gọi là một **tích vector–Jacobian** (vector–Jacobian product) và cần $$d^2$$ phép nhân. Ba bước cần $$3d^2$$.
- **Chế độ xuôi** (forward mode) nhân từ bên phải, bắt đầu ở đầu vào. $$J_2 J_1$$ là một ma trận $$d \times d$$ đầy đủ và cần $$d^3$$ phép nhân. Sau đó $$J_3 (J_2 J_1)$$ cần thêm $$d^3$$. Chỉ bước cuối, với hàng $$\mathbf{r}$$, cần $$d^2$$.

Với $$d = 1000$$, đó là $$3 \times 10^6$$ (3 triệu) so với khoảng $$2 \times 10^9$$ (2 tỷ) phép nhân. Quy tắc chung: chế độ xuôi tốn khoảng một lượt đi qua mạng **cho mỗi đầu vào** mà bạn cần đạo hàm, chế độ ngược tốn khoảng một lượt **cho mỗi đầu ra**. Loss là một đầu ra, còn đầu vào là các tham số, hàng triệu hay hàng tỷ tham số. Vì vậy chế độ ngược cần một lượt ở nơi mà chế độ xuôi cần hàng triệu hay hàng tỷ lượt. [[Backpropagation]] chính là chế độ ngược.

</details>

<figure class="nb-fig">
<svg viewBox="0 0 560 250" width="560" role="img" aria-label="Chế độ ngược nhân một vector hàng với một ma trận Jacobian vuông và được một vector hàng; chế độ xuôi nhân hai ma trận Jacobian vuông và được một ma trận vuông">
<text class="tb" x="20" y="22">Chế độ ngược: bắt đầu từ phía loss</text>
<rect class="f2" fill-opacity="0.25" x="20" y="66" width="70" height="10"/>
<rect class="c2" x="20" y="66" width="70" height="10"/>
<text class="ts tc" x="55" y="96">∂L/∂h₃ (1×d)</text>
<text class="t tc" x="108" y="76">×</text>
<rect class="fm cm thin" x="126" y="36" width="70" height="70"/>
<text class="t tc" x="161" y="76">J₃</text>
<text class="ts tc" x="161" y="122">d×d</text>
<text class="t tc" x="216" y="76">=</text>
<rect class="f2" fill-opacity="0.25" x="236" y="66" width="70" height="10"/>
<rect class="c2" x="236" y="66" width="70" height="10"/>
<text class="ts tc" x="271" y="96">∂L/∂h₂ (1×d)</text>
<text class="t" x="330" y="66">d² phép nhân-cộng;</text>
<text class="t" x="330" y="84">kết quả vẫn là một hàng,</text>
<text class="t" x="330" y="102">nên bước nào cũng tốn d².</text>
<text class="tb" x="20" y="152">Chế độ xuôi: bắt đầu từ phía đầu vào</text>
<rect class="fm cm thin" x="20" y="166" width="70" height="70"/>
<text class="t tc" x="55" y="206">J₂</text>
<text class="t tc" x="108" y="206">×</text>
<rect class="fm cm thin" x="126" y="166" width="70" height="70"/>
<text class="t tc" x="161" y="206">J₁</text>
<text class="t tc" x="216" y="206">=</text>
<rect class="f1" fill-opacity="0.18" x="236" y="166" width="70" height="70"/>
<rect class="c1" x="236" y="166" width="70" height="70"/>
<text class="t tc" x="271" y="206">J₂J₁</text>
<text class="t" x="330" y="190">d³ phép nhân-cộng;</text>
<text class="t" x="330" y="208">kết quả là ma trận d×d</text>
<text class="t" x="330" y="226">đầy đủ cho bước tiếp theo.</text>
</svg>
<figcaption>Hình 3. Cùng một chuỗi ∂L/∂h₃ · J₃ · J₂ · J₁, nhân theo hai thứ tự. Bắt đầu từ loss, một con số duy nhất (trên), kết quả của mỗi bước chỉ là một hàng. Bắt đầu từ đầu vào (dưới), kết quả là một ma trận vuông đầy đủ, cần gấp d lần số phép nhân. Một phép nhân-cộng là một phép nhân rồi cộng kết quả vào một tổng.</figcaption>
</figure>

Hai hệ quả đối với việc huấn luyện:

- **Backward pass tốn khoảng gấp đôi forward pass.** Ở forward pass, một lớp làm một phép nhân ma trận: trọng số nhân với đầu vào. Ở backward pass, nó làm hai phép nhân cùng cỡ như vậy, một cho đạo hàm theo đầu vào và một cho đạo hàm theo trọng số ([[Jacobian, Hessian and Matrix Calculus]]). Với các mô hình ngôn ngữ, điều này dẫn tới một ước lượng quen thuộc. Một FLOP là một phép cộng hoặc một phép nhân. Ở forward pass, mỗi tham số tham gia một phép nhân và một phép cộng cho mỗi token (một mẩu văn bản, cỡ một từ), tức là 2 FLOP. Backward pass cần 4. Tổng cộng là khoảng 6 FLOP cho mỗi tham số trên mỗi token huấn luyện ([[FLOPs and Memory of a Transformer]]).
- **Chế độ ngược cần nhiều bộ nhớ.** Các đạo hàm cục bộ phụ thuộc vào những giá trị ở forward pass: nút $$\times$$ trong Hình 2 cần $$x$$ và $$w$$. Vì vậy đầu ra của mọi lớp, gọi là các **activation**, phải được lưu lại cho tới khi backward pass đi tới chúng. Mạng được huấn luyện trên một batch gồm nhiều mẫu cùng lúc, và phải lưu activation cho từng mẫu. Thường thì chính bộ nhớ này, chứ không phải bộ nhớ cho tham số, giới hạn batch lớn được đến đâu. Một cách khắc phục là **activation checkpointing**: chỉ lưu một số activation và tính lại các activation còn lại khi cần. Cách này tiết kiệm bộ nhớ nhưng phải tính thêm.

Chế độ xuôi là lựa chọn tốt hơn khi có ít đầu vào và nhiều đầu ra. Nó tính tích của một ma trận Jacobian với một vector cột, và tích này cũng được dùng trong những phép tính khác, chẳng hạn [[Jacobian, Hessian and Matrix Calculus|tích Hessian–vector]] ở bài tiếp theo. Các thư viện cung cấp cả hai chế độ. Trong JAX, một thư viện Python cho những phép tính như vậy, chúng có tên là `jax.jvp` (Jacobian–vector product, chế độ xuôi) và `jax.vjp` (vector–Jacobian product, chế độ ngược).

## Chuỗi dài trong các mạng thực tế {#long-chains-in-real-networks}

Trong một mạng sâu, đạo hàm theo một lớp ở đầu mạng là một tích có một thừa số cho mỗi lớp đứng sau. Tích của nhiều số nhanh chóng trở nên rất nhỏ hoặc rất lớn: $$0.9^{100} \approx 0.00003$$, nhưng $$1.1^{100} \approx 14{,}000$$. Khi tích trở nên rất nhỏ, ta gọi là **gradient biến mất** (vanishing gradients), và các lớp đầu hầu như không học được. Khi nó trở nên rất lớn, ta gọi là **gradient bùng nổ** (exploding gradients), và các bước huấn luyện trở nên quá dài.

- [[Neural Networks]]: một lớp tính $$\mathbf{z} = W\mathbf{x}$$ với ma trận trọng số $$W$$. Gọi $$\boldsymbol\delta$$ là các đạo hàm của loss theo $$\mathbf{z}$$, đi tới từ các lớp sau. Nhân với đạo hàm cục bộ, chúng cho ta các đạo hàm theo trọng số: $$\partial L / \partial W = \boldsymbol\delta\, \mathbf{x}^\top$$.
- [[Recurrent Neural Networks]] đọc một chuỗi dữ liệu, chẳng hạn một câu, bằng cách áp dụng lại cùng một lớp ở mỗi vị trí. Chuỗi hàm khi đó dài bằng chuỗi dữ liệu, nên gradient biến mất và gradient bùng nổ là vấn đề nghiêm trọng ở đây.
- [[VAE|VAE]] là những mô hình tạo ra dữ liệu mới, chẳng hạn ảnh, từ các số ngẫu nhiên. Rút một số ngẫu nhiên là một bước không có đạo hàm. Reparameterization trick (thủ thuật tái tham số hóa) viết lại bước này sao cho phần ngẫu nhiên trở thành một đầu vào bổ sung, và quy tắc chuỗi đi qua được phần còn lại.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tính đạo hàm của $$h(x) = (x^2 + 1)^3$$ và giá trị $$h'(1)$$.</summary>

Hàm ngoài $$f(u) = u^3$$, hàm trong $$u = x^2 + 1$$, nên $$h'(x) = 3(x^2 + 1)^2 \cdot 2x$$. Tại $$x = 1$$: $$3 \cdot 2^2 \cdot 2 = 24$$. Nếu quên đạo hàm $$2x$$ của hàm trong, bạn sẽ được 12, và đó là kết quả sai.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Cho $$z = u_1 u_2$$ với $$u_1 = x^2$$ và $$u_2 = 3x$$. Hãy tính $$dz/dx$$ tại $$x = 1$$ bằng cách cộng theo các đường đi, rồi kiểm tra lại bằng cách nhân thẳng ra.</summary>

Tại $$x = 1$$, ta có $$u_1 = 1$$ và $$u_2 = 3$$. Qua $$u_1$$: $$\frac{\partial z}{\partial u_1}\frac{du_1}{dx} = u_2 \cdot 2x = 3 \cdot 2 = 6$$. Qua $$u_2$$: $$\frac{\partial z}{\partial u_2}\frac{du_2}{dx} = u_1 \cdot 3 = 1 \cdot 3 = 3$$. Tổng là 9. Tính thẳng: $$z = x^2 \cdot 3x = 3x^3$$ có đạo hàm $$9x^2 = 9$$. Chỉ giữ một đường đi, được 6 hoặc 3, chính là lỗi đã nói ở mục [Cộng theo nhiều đường đi](#adding-up-several-paths).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Hàm $$g$$ nhận 5 số và trả về 3 số. Hàm $$f$$ nhận 3 số đó và trả về 2 số. Ma trận Jacobian của $$f \circ g$$ ($$g$$ trước, rồi $$f$$) có kích thước bao nhiêu, và hai ma trận Jacobian được nhân theo thứ tự nào?</summary>

$$J_{f \circ g} = J_f\, J_g$$. Ma trận Jacobian có mỗi đầu ra một hàng và mỗi đầu vào một cột, nên $$J_f$$ là $$2 \times 3$$ và $$J_g$$ là $$3 \times 5$$. Tích của chúng là $$2 \times 5$$: cả chuỗi có 2 đầu ra và 5 đầu vào. Theo thứ tự ngược lại, $$J_g J_f$$ sẽ là $$3 \times 5$$ nhân $$2 \times 3$$, và các kích thước này không khớp, vì 5 khác 2.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Chế độ xuôi và chế độ ngược cho cùng một gradient. Vậy vì sao các thư viện học sâu lại huấn luyện bằng chế độ ngược?</summary>

Chế độ xuôi tốn khoảng một lượt cho mỗi đầu vào, chế độ ngược khoảng một lượt cho mỗi đầu ra. Loss chỉ là một con số nhưng phụ thuộc vào hàng triệu, hàng tỷ tham số, nên chế độ ngược lấy được cả gradient chỉ trong một backward pass. Chế độ xuôi sẽ cần khoảng một lượt cho mỗi tham số (xem [Chế độ xuôi và chế độ ngược](#forward-mode-and-reverse-mode)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Huấn luyện bị hết bộ nhớ GPU dù các tham số chỉ chiếm một phần nhỏ. Backward pass cần thứ gì khiến chuyện này xảy ra?</summary>

Các đạo hàm cục bộ phụ thuộc vào giá trị của lượt xuôi (nút $$\times$$ cần $$w$$ và $$x$$), nên các activation, tức đầu ra của mọi lớp, phải được giữ lại cho đến khi backward pass đi tới chúng. Phần bộ nhớ này tăng theo số lớp và theo kích thước batch, tức số mẫu được xử lý cùng lúc. Batch nhỏ hơn sẽ làm nó giảm. Activation checkpointing, tức tính lại một số activation thay vì lưu chúng, cũng vậy.

</details>

## Tìm hiểu thêm {#learn-more}

- [colah's blog](https://colah.github.io/): "Calculus on Computational Graphs: Backpropagation" — hình ảnh rõ ràng nhất về chế độ xuôi so với chế độ ngược và về việc cộng theo các đường đi.
- [CS231n](https://cs231n.github.io/): bài giảng "Backpropagation, Intuitions" (ở đó các nút của đồ thị được gọi là cổng, gate).
- [3Blue1Brown, Essence of Calculus](https://www.3blue1brown.com/topics/calculus): chương 4, "Visualizing the chain rule and product rule".
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): bài giảng 1, xây dựng micrograd, một chương trình nhỏ áp dụng quy tắc chuỗi trên một đồ thị tính toán.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 5, các mục về quy tắc chuỗi, về backpropagation và vi phân tự động (automatic differentiation).
