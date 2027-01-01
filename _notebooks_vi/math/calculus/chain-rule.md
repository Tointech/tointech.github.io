---
title: Chain Rule
subtitle: "Quy tắc chuỗi"
updated: 2027-01-01
order: 3
tags: [calculus]
---

> **Vì sao quan trọng?** Một mạng nơ-ron là một chuỗi dài các hàm đơn giản: nhân, cộng, áp một hàm phi tuyến, lặp lại, rồi tính loss. Quy tắc chuỗi (chain rule) cho biết cách lấy đạo hàm của cả chuỗi từ đạo hàm của từng mắt xích. Backpropagation (lan truyền ngược), thuật toán dùng để huấn luyện các mạng sâu, áp dụng quy tắc chuỗi theo một thứ tự tính toán hiệu quả.

**Cần biết trước:** [[Derivatives]] · [[Partial Derivatives and Gradients]] · [[Matrices]]<br>**Đọc tiếp:** [[Jacobian, Hessian and Matrix Calculus]] · [[Backpropagation]] · [[Neural Networks]]
{: .nb-path}

## Tốc độ thay đổi thì nhân với nhau {#rates-multiply}

Một chuỗi hàm số hoạt động như một chuỗi bánh răng. Nếu bánh răng $$u$$ quay nhanh gấp 3 lần bánh răng $$x$$, và bánh răng $$z$$ quay nhanh gấp 2 lần $$u$$, thì $$z$$ quay nhanh gấp $$3 \times 2 = 6$$ lần $$x$$. Các tốc độ nhân với nhau. Đó chính là quy tắc chuỗi.

Hàm số cũng vậy. Lấy $$z = \sin(x^2)$$. Đó là hai cỗ máy nối tiếp: máy thứ nhất bình phương $$x$$ để ra $$u$$, máy thứ hai lấy sin của $$u$$ để ra $$z$$.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/chain-rule.svg" alt="" width="120" height="84">
<div markdown="1">

**Một cú đẩy nhẹ.** Đẩy $$x$$ sang phải một chút, từ 1 đến 1.3. $$u$$ dịch đi bao xa? Còn $$z$$ thì sao?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="chain" data-config='{"fn":"sin","x":1,"h":0.3}'></div>
<figcaption>Bấm nút và theo dõi thanh màu. Ba trục số có cùng tỉ lệ, nên độ dài của thanh chính là độ lớn của cú nhích. Sau đó cho Δx nhỏ lại và so sánh hai con số ở dưới cùng.</figcaption>
</figure>

Bạn thấy gì?

- **Cú nhích đổi độ dài ở mỗi cỗ máy.** Máy thứ nhất kéo dài nó, máy thứ hai thu ngắn nó.
- **Các hệ số nhân với nhau.** Cú nhích tới được $$z$$ bằng cú nhích ban đầu nhân hệ số thứ nhất rồi nhân hệ số thứ hai.
- **Khi cú nhích nhỏ dần, mỗi hệ số tiến về một đạo hàm**: $$2x$$ ở máy thứ nhất, $$\cos u$$ ở máy thứ hai.

Với một hàm hợp $$z = f(u)$$, trong đó $$u = g(x)$$: nhích $$x$$ một chút thì $$u$$ nhích theo, gấp $$g'(x)$$ lần; rồi thay đổi đó của $$u$$ lại làm $$z$$ thay đổi gấp $$f'(u)$$ lần nữa:

$$
\frac{dz}{dx} = \frac{dz}{du} \cdot \frac{du}{dx}, \qquad \text{i.e.} \qquad \big(f(g(x))\big)' = f'(g(x))\, g'(x).
$$

### Vì sao các tốc độ nhân với nhau {#why-the-rates-multiply}

Phóng to đủ gần thì mọi đường cong trơn đều trông như tiếp tuyến của nó, mà tiếp tuyến chỉ là phép nhân với một số. Hai phép nhân nối tiếp thì các số nhân với nhau.

Hình ảnh bánh răng trở thành một chứng minh hai dòng nếu ta thay mỗi hàm bằng tiếp tuyến của nó ([[Derivatives]]). Nhích $$x$$ một lượng nhỏ $$h$$. Hàm bên trong thay đổi một lượng

$$
\Delta u = g(x + h) - g(x) \approx g'(x)\, h .
$$

Hàm bên ngoài thấy đầu vào của nó thay đổi $$\Delta u$$, nên nó thay đổi

$$
\Delta z \approx f'(u)\, \Delta u \approx f'(u)\, g'(x)\, h .
$$

Hệ số của $$h$$ là đạo hàm của hàm hợp: $$f'(g(x))\, g'(x)$$. Nói cách khác, tiếp tuyến của một hàm hợp là hợp của các tiếp tuyến, và ghép hai phép "nhân với một số" thì các số đó nhân với nhau. (Một chứng minh chặt chẽ hoàn toàn còn phải xử lý trường hợp $$\Delta u$$ đúng bằng 0, nhưng ý tưởng chính vẫn như vậy.)

### Ví dụ: sin(x²) {#example-sinx}

Giờ hãy gắn con số vào hình động. $$h(x) = \sin(x^2)$$. Hàm ngoài $$f(u) = \sin u$$, hàm trong $$u = x^2$$. Vậy $$h'(x) = \cos(x^2) \cdot 2x$$. Tại $$x = 1$$: $$h'(1) = 2\cos 1 \approx 1.081$$. Kiểm tra bằng sai phân hữu hạn: $$\big(\sin(1.001^2) - \sin 1\big)/0.001 \approx 1.079$$. ✓ Lỗi hay gặp nhất là quên nhân đạo hàm của hàm trong: $$\frac{d}{dx} e^{3x} = 3e^{3x}$$, chứ không phải $$e^{3x}$$.

## Cộng theo nhiều đường đi {#adding-up-several-paths}

**Hai cỗ máy.** Nếu $$x$$ đi vào hai cỗ máy, và cả hai cùng đi vào $$z$$ thì sao? Bây giờ cú nhích tới nơi hai lần.

Lấy $$u_1 = 2x$$, $$u_2 = x + 1$$ và $$z = u_1 u_2$$. Tại $$x = 1$$, ta có $$u_1 = 2$$, $$u_2 = 2$$ và $$z = 4$$. Nhích $$x$$ thêm 0.01 rồi đi theo từng đường:

1. Qua $$u_1$$: $$u_1$$ tăng 0.02, và $$z$$ tăng gấp $$u_2 = 2$$ lần mức đó, tức 0.04.
2. Qua $$u_2$$: $$u_2$$ tăng 0.01, và $$z$$ tăng gấp $$u_1 = 2$$ lần mức đó, tức 0.02.

Cộng lại, $$z$$ tăng 0.06, gấp sáu lần cú nhích, nên đạo hàm là $$4 + 2 = 6$$. Nhân ra cũng được kết quả ấy: $$z = 2x^2 + 2x$$ có độ dốc $$4x + 2 = 6$$. (Giá trị mới chính xác là $$2.02 \cdot 2.01 = 4.0602$$. Phần dư 0.0002 là tích của hai thay đổi nhỏ, và nó biến mất khi cú nhích nhỏ dần.)

Tổng quát, nếu $$x$$ ảnh hưởng đến $$z$$ qua nhiều biến trung gian $$u_1, \dots, u_k$$, ta cộng đóng góp của mọi đường đi:

$$
\frac{\partial z}{\partial x} = \sum_{j=1}^{k} \frac{\partial z}{\partial u_j} \, \frac{\partial u_j}{\partial x}.
$$

Lập luận "nhích một chút" ở trên cũng giải thích vì sao phải cộng. Nhích $$x$$ một lượng $$h$$ làm mỗi $$u_j$$ thay đổi khoảng $$\frac{\partial u_j}{\partial x} h$$. Khi đó $$z$$, vốn là hàm của tất cả các $$u_j$$, thay đổi một lượng bằng tích vô hướng của gradient với các thay đổi đó ([[Partial Derivatives and Gradients]]): $$\Delta z \approx \sum_j \frac{\partial z}{\partial u_j}\, \Delta u_j$$. Các thay đổi nhỏ đi theo những đường khác nhau chỉ đơn giản cộng lại, vì ở bậc nhất chúng không ảnh hưởng lẫn nhau.

Ví dụ: nếu $$L = (wx)^2 + wx$$, thì $$w$$ đến được $$L$$ qua một nút $$u = wx$$ được dùng hai lần. $$\partial L/\partial u = 2u + 1$$, nên $$\partial L / \partial w = (2u + 1)\,x$$. Tại $$w = 3$$, $$x = 2$$: $$(12 + 1) \cdot 2 = 26$$. Bỏ sót một đường đi là một bug thật sự, rất dễ mắc: mỗi khi một giá trị được dùng ở hai chỗ (một trọng số dùng chung, đầu vào của một khối có kết nối tắt), gradient của nó là tổng của cả hai đóng góp.

Khi có nhiều nút trung gian, số đường đi tăng theo cấp số nhân, nhưng ta không bao giờ phải cộng lần lượt từng đường một. Hình 1 có ba đường từ $$X$$ đến $$Y$$ và ba đường từ $$Y$$ đến $$Z$$: tổng cộng chín đường, nhưng tổng của chúng tách được thành tích $$(\alpha + \beta + \gamma)(\delta + \epsilon + \zeta)$$ một khi các đóng góp được gộp lại tại $$Y$$.

<figure class="nb-fig">
<img src="/assets/img/notebook/chain-rule-forward-reverse-paths.png" alt="Hai bản sao của một đồ thị với các nút X, Y và Z, ba cạnh từ X đến Y ghi alpha, beta, gamma và ba cạnh từ Y đến Z ghi delta, epsilon, zeta. Phía trên, chế độ xuôi (mũi tên chỉ sang phải): các nút chứa dX/dX = 1, dY/dX = alpha + beta + gamma, và dZ/dX = (alpha + beta + gamma)(delta + epsilon + zeta). Phía dưới, chế độ ngược (mũi tên chỉ sang trái): các nút chứa dZ/dZ = 1, dZ/dY = delta + epsilon + zeta, và dZ/dX bằng cùng tích đó." width="600" loading="lazy">
<figcaption>Hình 1. Cộng theo các đường đi bằng cách gộp tại từng nút. Trên: chế độ xuôi (forward mode) mang ∂(·)/∂X từ trái sang phải, cộng các cạnh đi vào tại mỗi nút. Dưới: chế độ ngược (reverse mode) mang ∂Z/∂(·) từ phải sang trái. Cả hai đều ra (α + β + γ)(δ + ε + ζ) mà không cần liệt kê chín đường đi; khác biệt giữa hai chiều là chủ đề của mục về chế độ xuôi và chế độ ngược bên dưới.
<span class="nb-credit">Nguồn: Christopher Olah (2015), <a href="https://colah.github.io/posts/2015-08-Backprop/">Calculus on Computational Graphs: Backpropagation</a>, mục "Factoring Paths".</span></figcaption>
</figure>

## Quy tắc chuỗi cho vector {#the-chain-rule-for-vectors}

Trong một mạng, $$\mathbf{x}$$, $$\mathbf{u}$$ và $$\mathbf{z}$$ là các vector. Khi đó mỗi cặp gồm một đầu ra và một đầu vào có một đạo hàm, và ta gom chúng vào một ma trận, mỗi đầu ra một hàng, mỗi đầu vào một cột. Ma trận này gọi là **ma trận Jacobian** (bài [[Jacobian, Hessian and Matrix Calculus]] nói kỹ về nó).

**Tính tay.** Lấy $$g(x_1, x_2) = (x_1 x_2,\ x_1 + x_2)$$ và $$f(u_1, u_2) = u_1 u_2$$ tại $$\mathbf{x} = (2, 1)$$, nên $$\mathbf{u} = (2, 3)$$. Ma trận Jacobian của hai hàm là

$$
J_g = \begin{bmatrix} x_2 & x_1 \\ 1 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 2 \\ 1 & 1 \end{bmatrix}, \qquad
J_f = \begin{bmatrix} u_2 & u_1 \end{bmatrix} = \begin{bmatrix} 3 & 2 \end{bmatrix} .
$$

Giờ hãy hỏi $$z$$ phản ứng thế nào với $$x_1$$. Có hai đường đi, nên ta cộng chúng: $$3 \cdot 1$$ qua $$u_1$$ cộng $$2 \cdot 1$$ qua $$u_2$$ được 5. Với $$x_2$$, hai đường đi cho $$3 \cdot 2 + 2 \cdot 1 = 8$$. Đây chính là các tổng "hàng nhân cột" của một phép nhân ma trận:

$$
J_f J_g = \begin{bmatrix} 3 & 2 \end{bmatrix} \begin{bmatrix} 1 & 2 \\ 1 & 1 \end{bmatrix} = \begin{bmatrix} 5 & 8 \end{bmatrix} .
$$

Kiểm tra trực tiếp: $$z = x_1^2 x_2 + x_1 x_2^2$$, nên $$\partial z / \partial x_1 = 2x_1 x_2 + x_2^2 = 5$$ và $$\partial z / \partial x_2 = x_1^2 + 2x_1 x_2 = 8$$. ✓

**Tổng quát.** Cho $$\mathbf{x} \in \mathbb{R}^n \to \mathbf{u} = g(\mathbf{x}) \in \mathbb{R}^k \to \mathbf{z} = f(\mathbf{u}) \in \mathbb{R}^m$$. Khi đó $$J_g$$ là ma trận $$k \times n$$ với các phần tử $$\partial u_l / \partial x_j$$, còn $$J_f$$ là ma trận $$m \times k$$ với các phần tử $$\partial z_i / \partial u_l$$. Áp dụng quy tắc nhiều đường đi cho một đầu ra $$z_i$$ và một đầu vào $$x_j$$. Các đường đi lần lượt qua từng tọa độ trung gian $$u_l$$ trong $$k$$ tọa độ:

$$
\frac{\partial z_i}{\partial x_j} = \sum_{l=1}^{k} \frac{\partial z_i}{\partial u_l} \, \frac{\partial u_l}{\partial x_j} = \sum_{l=1}^{k} (J_f)_{il}\, (J_g)_{lj} = (J_f J_g)_{ij} .
$$

Mỗi phần tử của đạo hàm chung cộng mọi đường đi từ một đầu vào đến một đầu ra. Tổng đó là công thức "hàng nhân cột" của phép nhân ma trận, nên

$$
J_{f \circ g} = J_f \, J_g .
$$

Đây lại là quy tắc hợp thành trong [[Matrices]]: xấp xỉ tuyến tính tốt nhất của $$g$$ là $$\mathbf{h} \mapsto J_g \mathbf{h}$$, của $$f$$ là $$J_f$$, và ghép các ánh xạ tuyến tính thì nhân các ma trận của chúng.

Các kích thước $$(m \times k)(k \times n)$$ khớp nhau vì đầu ra của $$g$$ là đầu vào của $$f$$. Thứ tự cũng quan trọng: $$J_f J_g$$ không phải là $$J_g J_f$$, và thường thì tích sau thậm chí không có kích thước hợp lệ.

## Backward pass trên đồ thị tính toán {#the-backward-pass-on-a-computation-graph}

Viết phép tính thành một đồ thị: đầu vào ở bên trái, mỗi nút là một phép toán đơn giản, loss ở bên phải. Khi đó:

- **Forward pass (lượt xuôi):** tính giá trị của mọi nút, từ trái sang phải.
- **Backward pass (lượt ngược):** bắt đầu với $$\partial L / \partial L = 1$$ và đi từ phải sang trái. Tại mỗi nút, nhân gradient đi vào với **đạo hàm cục bộ** (local derivative) của nút đó rồi chuyển cho các đầu vào của nó. Khi một biến đi vào nhiều nút, hãy **cộng** các gradient quay về.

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
<figcaption>Hình 2. Đồ thị tính toán của L = (w·x + b − y)² với w = 3, x = 2, b = 1, y = 5. Các giá trị chảy theo chiều xuôi; các gradient (màu cam) chảy theo chiều ngược, mỗi gradient bằng gradient ở bên phải nó nhân với một đạo hàm cục bộ.</figcaption>
</figure>

### Tính tay một mô hình tí hon {#a-tiny-model-by-hand}

Tính lại Hình 2 bằng con số cụ thể. Dự đoán $$z = w x + b$$, loss bình phương $$L = (z - y)^2$$, với $$w = 3$$, $$x = 2$$, $$b = 1$$, giá trị đích $$y = 5$$.

Lượt xuôi: $$u = w x = 6$$, $$z = u + b = 7$$, $$L = (7 - 5)^2 = 4$$.

Lượt ngược, từ phải sang trái:

1. $$\partial L / \partial z = 2(z - y) = 2 \cdot 2 = 4$$.
2. Nút $$+$$ có đạo hàm cục bộ bằng 1 đối với cả hai đầu vào: $$\partial L / \partial u = 4 \cdot 1 = 4$$ và $$\partial L / \partial b = 4 \cdot 1 = 4$$.
3. Nút $$\times$$: $$\partial u / \partial w = x = 2$$ và $$\partial u / \partial x = w = 3$$. Vậy $$\partial L / \partial w = 4 \cdot 2 = 8$$ và $$\partial L / \partial x = 4 \cdot 3 = 12$$.

Kiểm tra $$\partial L / \partial w$$ bằng số: với $$w = 3.001$$, $$z = 7.002$$ và $$L = 2.002^2 = 4.008004$$, nên độ dốc là $$0.008004 / 0.001 \approx 8.004$$. ✓

Một bước gradient với $$\eta = 0.01$$ đưa $$w$$ về $$3 - 0.08 = 2.92$$ và $$b$$ về $$1 - 0.04 = 0.96$$: dự đoán giảm xuống, gần giá trị đích hơn, đúng như mong đợi.

## Chế độ xuôi và chế độ ngược {#forward-mode-and-reverse-mode}

Xem một mạng như một chuỗi $$\mathbf{x} \to \mathbf{h}_1 \to \mathbf{h}_2 \to \mathbf{h}_3 \to L$$, với các ma trận Jacobian $$J_1, J_2, J_3$$ và một loss vô hướng ở cuối. Quy tắc chuỗi dạng vector cho ta gradient dưới dạng một tích dài:

$$
\frac{\partial L}{\partial \mathbf{x}} = \frac{\partial L}{\partial \mathbf{h}_3}\; J_3\; J_2\; J_1 .
$$

Phép nhân ma trận có tính kết hợp, nên đặt ngoặc ở đâu cũng được và kết quả không đổi. Nhưng **chi phí** thì khác nhau. Giả sử mọi lớp đều có độ rộng $$d$$, nên mỗi $$J$$ có kích thước $$d \times d$$, và thừa số đầu tiên $$\partial L / \partial \mathbf{h}_3$$ là một hàng $$1 \times d$$ (một đầu ra, $$d$$ đầu vào). Gọi hàng này là $$\mathbf{r}$$.

Hãy đếm số phép nhân khi $$d = 3$$. Một hàng $$1 \times 3$$ nhân một ma trận $$3 \times 3$$ cần 9 phép. Một ma trận $$3 \times 3$$ nhân một ma trận $$3 \times 3$$ cần 27 phép.

| Thứ tự | Tích thứ nhất | Thứ hai | Thứ ba | Tổng |
| --- | --- | --- | --- | --- |
| Từ loss: $$((\mathbf{r} J_3) J_2) J_1$$ | 9 | 9 | 9 | 27 |
| Từ đầu vào: $$\mathbf{r} (J_3 (J_2 J_1))$$ | 27 | 27 | 9 | 63 |

Hai thứ tự này có tên riêng:

- **Chế độ ngược** (reverse mode) bắt đầu ở loss và luôn chỉ mang theo một hàng số mỏng: bước nào cũng rẻ.
- **Chế độ xuôi** (forward mode) bắt đầu ở đầu vào và phải dựng các ma trận vuông đầy đủ: bước nào cũng đắt, trừ bước cuối.

<details class="nb-more" markdown="1">
<summary markdown="span">Thử tính: với $$d = 1000$$, mỗi thứ tự cần bao nhiêu phép nhân?</summary>

- **Chế độ ngược** (reverse mode) nhân từ bên trái, bắt đầu ở loss: hàng nhân $$J_3$$ lại là một hàng, hàng đó nhân $$J_2$$ lại là một hàng, cứ thế tiếp tục. Mỗi bước là một **tích vector–Jacobian** (vector–Jacobian product) tốn khoảng $$d^2$$ phép nhân-cộng, tổng cộng $$3d^2$$.
- **Chế độ xuôi** (forward mode) nhân từ bên phải, bắt đầu ở đầu vào: $$J_2 J_1$$ là một ma trận $$d \times d$$ đầy đủ ($$d^3$$ phép nhân-cộng), rồi $$J_3 (J_2 J_1)$$ thêm $$d^3$$ nữa. Chỉ đến bước cuối kết quả mới co lại thành một hàng.

Với $$d = 1000$$, đó là $$3 \times 10^6$$ so với khoảng $$2 \times 10^9$$ phép tính. Quy tắc chung: chế độ xuôi tốn khoảng một lượt tính **cho mỗi đầu vào** mà bạn cần đạo hàm, chế độ ngược tốn khoảng một lượt **cho mỗi đầu ra**. Một loss có một đầu ra và hàng triệu hay hàng tỷ đầu vào (các tham số), nên chế độ ngược nhanh hơn đúng chừng ấy lần. [[Backpropagation]] chính là chế độ ngược.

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
<figcaption>Hình 3. Cùng một chuỗi ∂L/∂h₃ · J₃ · J₂ · J₁, nhân theo hai thứ tự. Bắt đầu từ loss vô hướng (trên) thì ở mỗi bước ta chỉ phải giữ một vector hàng; bắt đầu từ đầu vào (dưới) thì phải dựng các ma trận vuông đầy đủ, tốn gấp d lần công sức ở mỗi bước.</figcaption>
</figure>

Hai hệ quả thực tế:

- **Backward pass tốn khoảng gấp đôi forward pass.** Ở lượt ngược, một lớp tuyến tính làm hai phép nhân ma trận, mỗi phép cùng cỡ với phép nhân ở lượt xuôi: một cho gradient theo đầu vào và một cho gradient theo trọng số ([[Jacobian, Hessian and Matrix Calculus]]). Đó là nguồn gốc của ước lượng quen thuộc khoảng 6 FLOP cho mỗi tham số trên mỗi token huấn luyện: 2 cho lượt xuôi, 4 cho lượt ngược ([[FLOPs and Memory of a Transformer]]).
- **Chế độ ngược phải trả giá bằng bộ nhớ.** Các đạo hàm cục bộ phụ thuộc vào giá trị của lượt xuôi (nút $$\times$$ trong Hình 2 cần $$x$$ và $$w$$), nên forward pass phải lưu các activation cho đến khi backward pass đi tới chúng. Bộ nhớ cho activation, chứ không phải bộ nhớ cho tham số, thường là thứ giới hạn kích thước batch; tính lại một số activation thay vì lưu chúng (activation checkpointing) là chấp nhận tính thêm để tiết kiệm bộ nhớ.

Chế độ xuôi vẫn hữu ích khi có ít đầu vào và nhiều đầu ra, và cho các tích Jacobian–vector (Jacobian–vector product) như [[Jacobian, Hessian and Matrix Calculus|tích Hessian–vector]]; các framework cung cấp cả hai (ví dụ `jax.jvp` và `jax.vjp`).

## Chuỗi dài trong các mạng thực tế {#long-chains-in-real-networks}

Huấn luyện một mạng sâu nghĩa là truyền các cú nhích qua một chuỗi hàng trăm cỗ máy. Nếu phần lớn hệ số nhỏ hơn 1, tín hiệu tắt dần; nếu phần lớn lớn hơn 1, nó bùng nổ.

- [[Neural Networks]]: gradient theo trọng số của một lớp là "gradient từ phía trên × đạo hàm cục bộ của lớp", ví dụ $$\partial L / \partial W = \boldsymbol\delta\, \mathbf{x}^\top$$ với $$\mathbf{z} = W\mathbf{x}$$.
- [[Recurrent Neural Networks]]: chuỗi theo thời gian nhân rất nhiều ma trận Jacobian với nhau — gốc rễ của hiện tượng gradient biến mất (vanishing) và bùng nổ (exploding).
- [[VAE|VAE]] dựa vào reparameterization trick (thủ thuật tái tham số hóa) để quy tắc chuỗi đi xuyên qua được bước lấy mẫu ngẫu nhiên.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tính đạo hàm của $$h(x) = (x^2 + 1)^3$$ và giá trị $$h'(1)$$.</summary>

Hàm ngoài $$f(u) = u^3$$, hàm trong $$u = x^2 + 1$$, nên $$h'(x) = 3(x^2 + 1)^2 \cdot 2x$$. Tại $$x = 1$$: $$3 \cdot 4 \cdot 2 = 24$$. Nếu quên thừa số $$2x$$ của hàm trong, bạn sẽ được 12, đúng cái lỗi kinh điển.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Cho $$z = u_1 u_2$$ với $$u_1 = x^2$$ và $$u_2 = 3x$$. Hãy tính $$dz/dx$$ tại $$x = 1$$ bằng cách cộng theo các đường đi, rồi kiểm tra lại bằng cách nhân thẳng ra.</summary>

Có hai đường đi: $$\frac{\partial z}{\partial u_1}\frac{du_1}{dx} + \frac{\partial z}{\partial u_2}\frac{du_2}{dx} = u_2 \cdot 2x + u_1 \cdot 3 = 6 + 3 = 9$$. Tính thẳng: $$z = 3x^3$$ nên $$z' = 9x^2 = 9$$. Chỉ giữ một đường đi (được 6 hoặc 3) chính là lỗi đã nói ở mục [Cộng theo nhiều đường đi](#adding-up-several-paths).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Cho $$g: \mathbb{R}^5 \to \mathbb{R}^3$$ và $$f: \mathbb{R}^3 \to \mathbb{R}^2$$. Ma trận Jacobian của $$f \circ g$$ có kích thước bao nhiêu, và hai ma trận Jacobian được nhân theo thứ tự nào?</summary>

$$J_{f \circ g} = J_f\, J_g$$, một ma trận $$(2 \times 3)(3 \times 5) = 2 \times 5$$: mỗi đầu ra một hàng, mỗi đầu vào một cột. Nhân theo thứ tự ngược lại, $$J_g J_f$$, sẽ là $$(3 \times 5)(2 \times 3)$$, kích thước còn không khớp.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Chế độ xuôi và chế độ ngược cho cùng một gradient. Vậy vì sao các framework deep learning lại huấn luyện bằng chế độ ngược?</summary>

Chế độ xuôi tốn khoảng một lượt cho mỗi đầu vào, chế độ ngược khoảng một lượt cho mỗi đầu ra. Loss chỉ là một con số nhưng phụ thuộc vào hàng triệu, hàng tỷ tham số, nên chế độ ngược lấy được cả gradient chỉ trong một backward pass, và suốt chuỗi chỉ phải mang theo một vector hàng (xem [Chế độ xuôi và chế độ ngược](#forward-mode-and-reverse-mode)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Huấn luyện bị hết bộ nhớ GPU dù các tham số chỉ chiếm một phần nhỏ. Backward pass cần thứ gì khiến chuyện này xảy ra?</summary>

Các đạo hàm cục bộ phụ thuộc vào giá trị của lượt xuôi (nút $$\times$$ cần $$w$$ và $$x$$), nên activation của mọi lớp phải được giữ lại cho đến khi backward pass đi tới chúng. Phần bộ nhớ này tăng theo kích thước batch và độ sâu của mạng. Giảm batch, hoặc tính lại activation thay vì lưu (activation checkpointing), sẽ làm nó nhỏ đi.

</details>

## Tìm hiểu thêm {#learn-more}

- [colah's blog](https://colah.github.io/): "Calculus on Computational Graphs: Backpropagation" — hình ảnh rõ ràng nhất về chế độ xuôi so với chế độ ngược và về việc cộng theo các đường đi.
- [CS231n](https://cs231n.github.io/): bài giảng "Backpropagation, Intuitions" (các cổng, gradient cục bộ, những quy luật hay gặp khi gradient chảy ngược).
- [3Blue1Brown, Essence of Calculus](https://www.3blue1brown.com/topics/calculus): chương 4, "Visualizing the chain rule and product rule".
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): bài giảng 1, xây dựng micrograd — quy tắc chuỗi được cài đặt bằng tay trên một đồ thị tính toán.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 5, các mục về quy tắc chuỗi, về backpropagation và vi phân tự động (automatic differentiation).
