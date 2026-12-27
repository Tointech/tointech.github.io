---
title: Neural Networks
subtitle: "Mạng nơ-ron"
updated: 2026-12-27
order: 1
tags: [deep-learning]
aliases: [MLP, Multilayer Perceptron]
---

> **Vì sao quan trọng?** Các mô hình tuyến tính như [[Logistic Regression]] chỉ vẽ được ranh giới quyết định thẳng trên những đặc trưng bạn đưa cho chúng. Một mạng nơ-ron xếp chồng các ánh xạ tuyến tính, xen giữa là những hàm phi tuyến đơn giản, nhờ đó nó *tự học lấy đặc trưng* từ dữ liệu. Chỉ một ý tưởng này, huấn luyện bằng [[Gradient Descent]], là nền tảng của các mô hình ảnh, mô hình giọng nói và mô hình ngôn ngữ lớn.

**Cần biết trước:** [[Matrices]] · [[Logistic Regression]] · [[Softmax]] · [[Loss Functions]] · [[Stochastic Gradient Descent]]<br>**Đọc tiếp:** [[Activation Functions]] · [[Backpropagation]] · [[Initialization and Normalization]] · [[Transformer]]
{: .nb-path}

## Nơ-ron, lớp và đặc trưng tự học {#neurons-layers-and-learned-features}

Một **nơ-ron** đơn lẻ là một mô hình tuyến tính tí hon: lấy tổng có trọng số của các đầu vào, cộng thêm bias, rồi cho kết quả đi qua một hàm phi tuyến (chẳng hạn đặt các giá trị âm về 0). Nó trả lời một câu hỏi đơn giản về đầu vào, kiểu như "bên trái có sáng hơn bên phải không?".

Một **lớp** (layer) gồm nhiều nơ-ron cùng nhìn song song vào một đầu vào, mỗi nơ-ron hỏi một câu khác nhau. Một **multilayer perceptron** (MLP, perceptron nhiều lớp) dùng câu trả lời của lớp này làm đầu vào cho lớp tiếp theo, nên các lớp sau đặt câu hỏi về câu trả lời của các lớp trước. Không ai thiết kế các câu hỏi này: gradient descent chỉnh dần trọng số để loss nhỏ đi, và các đặc trưng hữu ích tự xuất hiện.

Hàm phi tuyến giữa các lớp là thứ không thể thiếu, còn độ sâu giúp các đặc trưng được dùng lại; cả hai điều này được giải thích ở phần dưới.

## Multilayer perceptron {#the-multilayer-perceptron}

Một MLP hai lớp với đầu vào $$x \in \mathbb{R}^{d}$$, chiều ẩn $$m$$ và $$k$$ đầu ra tính

$$
h = \phi\big(W^{(1)} x + b^{(1)}\big), \qquad \hat y = W^{(2)} h + b^{(2)} .
$$

- $$W^{(1)} \in \mathbb{R}^{m \times d}$$, $$b^{(1)} \in \mathbb{R}^{m}$$: trọng số và bias của lớp thứ nhất; hàng $$j$$ của $$W^{(1)}$$ chứa trọng số của nơ-ron ẩn thứ $$j$$.
- $$\phi$$: một [[Activation Functions|hàm kích hoạt]] áp dụng theo từng phần tử, thường gặp nhất là [[ReLU]] $$\phi(z) = \max(0, z)$$.
- $$h \in \mathbb{R}^{m}$$: biểu diễn ẩn (chính là các đặc trưng học được).
- $$W^{(2)} \in \mathbb{R}^{k \times m}$$, $$b^{(2)} \in \mathbb{R}^{k}$$: lớp đầu ra, thực chất chỉ là một mô hình tuyến tính áp lên $$h$$.

Mạng sâu hơn lặp lại cùng một dạng $$h^{(\ell)} = \phi(W^{(\ell)} h^{(\ell-1)} + b^{(\ell)})$$. Lớp cuối được chọn cho hợp với bài toán: để nguyên đầu ra (không có hàm kích hoạt) cho bài toán hồi quy với loss bình phương, sigmoid cho phân loại nhị phân, [[Softmax]] kèm cross-entropy cho $$k$$ lớp. Trong code, một batch đầu vào được xếp thành ma trận $$X$$ (mỗi hàng là một ví dụ), và mỗi lớp là một phép nhân ma trận, $$H = \phi(X W^{(1)\top} + b^{(1)})$$; đó là lý do GPU làm việc này giỏi đến vậy.

## XOR: một lớp ẩn mang lại điều gì {#xor-what-one-hidden-layer-buys}

**Mô hình tuyến tính không làm được XOR.** Giả sử một hàm điểm tuyến tính $$s = w_1 x_1 + w_2 x_2 + b$$ tách được XOR với ngưỡng $$\tfrac12$$: ta cần $$s(1,0) > \tfrac12$$ và $$s(0,1) > \tfrac12$$, cộng lại cho $$w_1 + w_2 + 2b > 1$$; và cần $$s(0,0) < \tfrac12$$ và $$s(1,1) < \tfrac12$$, cộng lại cho $$w_1 + w_2 + 2b < 1$$. Mâu thuẫn.

<figure class="nb-fig">
<svg viewBox="0 0 520 244" width="520" role="img" aria-label="Một mạng hai lớp gồm hai đầu vào, hai nơ-ron ẩn ReLU và một đầu ra, trọng số ghi trên các cạnh, tính được XOR">
<line class="cm" x1="94.0" y1="70.0" x2="236.0" y2="70.0"/><polygon class="ax fm" points="236.0,70.0 228.0,74.0 228.0,66.0"/><rect class="fb" x="152.0" y="60.0" width="26" height="16"/><text class="t tc" x="165.0" y="73.0">1</text>
<line class="cm" x1="91.2" y1="81.2" x2="238.8" y2="158.8"/><polygon class="ax fm" points="238.8,158.8 229.8,158.6 233.5,151.6"/><rect class="fb" x="122.5" y="94.5" width="26" height="16"/><text class="t tc" x="135.5" y="107.5">1</text>
<line class="cm" x1="91.2" y1="158.8" x2="238.8" y2="81.2"/><polygon class="ax fm" points="238.8,81.2 233.5,88.4 229.8,81.4"/><rect class="fb" x="122.5" y="125.5" width="26" height="16"/><text class="t tc" x="135.5" y="138.5">1</text>
<line class="cm" x1="94.0" y1="170.0" x2="236.0" y2="170.0"/><polygon class="ax fm" points="236.0,170.0 228.0,174.0 228.0,166.0"/><rect class="fb" x="152.0" y="160.0" width="26" height="16"/><text class="t tc" x="165.0" y="173.0">1</text>
<line class="c1" x1="283.2" y1="76.1" x2="426.8" y2="113.9"/><polygon class="f1" points="426.8,113.9 418.0,115.7 420.1,108.0"/><rect class="fb" x="342.0" y="85.0" width="26" height="16"/><text class="t tc" x="355.0" y="98.0">1</text>
<line class="c2" x1="283.2" y1="163.9" x2="426.8" y2="126.1"/><polygon class="f2" points="426.8,126.1 420.1,132.0 418.0,124.3"/><rect class="fb" x="342.0" y="135.0" width="26" height="16"/><text class="t tc" x="355.0" y="148.0">−2</text>
<circle class="fm" cx="70" cy="70" r="24"/><circle class="ax" cx="70" cy="70" r="24"/><text class="t tc" x="70" y="75">x₁</text>
<circle class="fm" cx="70" cy="170" r="24"/><circle class="ax" cx="70" cy="170" r="24"/><text class="t tc" x="70" y="175">x₂</text>
<circle class="fm" cx="260" cy="70" r="24"/><circle class="ax" cx="260" cy="70" r="24"/><text class="t tc" x="260" y="75">h₁</text><text class="ts tc" x="260" y="110">ReLU, b=0</text>
<circle class="fm" cx="260" cy="170" r="24"/><circle class="ax" cx="260" cy="170" r="24"/><text class="t tc" x="260" y="175">h₂</text><text class="ts tc" x="260" y="210">ReLU, b=−1</text>
<circle class="fm" cx="450" cy="120" r="24"/><circle class="ax" cx="450" cy="120" r="24"/><text class="t tc" x="450" y="125">ŷ</text><text class="ts tc" x="450" y="160">tuyến tính</text>
<text class="ts tc" x="70" y="238">lớp đầu vào</text><text class="ts tc" x="260" y="238">lớp ẩn: W⁽¹⁾, b⁽¹⁾</text><text class="ts tc" x="450" y="238">đầu ra: W⁽²⁾</text>
</svg>
<figcaption>Hình 1. Một mạng 2-2-1 tính XOR. Mỗi nơ-ron ẩn là ReLU của một tổng có trọng số; các số trên cạnh là trọng số. h₁ = ReLU(x₁ + x₂) đếm số chữ số 1, h₂ = ReLU(x₁ + x₂ − 1) chỉ bật khi cả hai đầu vào bằng 1, và ŷ = h₁ − 2h₂ trừ bỏ đúng trường hợp đó.</figcaption>
</figure>

**Thêm một lớp ẩn là đủ.** Dùng các trọng số trong Hình 1:

$$
W^{(1)} = \begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix}, \quad b^{(1)} = \begin{pmatrix} 0 \\ -1 \end{pmatrix}, \quad W^{(2)} = \begin{pmatrix} 1 & -2 \end{pmatrix}, \quad b^{(2)} = 0 .
$$

| đầu vào $$(x_1, x_2)$$ | $$W^{(1)} x + b^{(1)}$$ | $$h$$ sau ReLU | $$\hat y = h_1 - 2 h_2$$ | XOR |
|---|---|---|---|---|
| (0, 0) | (0, −1) | (0, 0) | 0 | 0 |
| (0, 1) | (1, 0) | (1, 0) | 1 | 1 |
| (1, 0) | (1, 0) | (1, 0) | 1 | 1 |
| (1, 1) | (2, 1) | (2, 1) | 2 − 2 = 0 | 0 |

Trong không gian ẩn, bốn đầu vào chỉ còn ứng với ba điểm, $$(0,0)$$, $$(1,0)$$ và $$(2,1)$$, và hai đầu vào có XOR=1 rơi vào cùng một điểm. Giờ thì một đường thẳng đã tách được hai lớp: "học đặc trưng" chính là như vậy.

**Bỏ ReLU đi thì lại hỏng.** Không có $$\phi$$, hai lớp gộp lại thành $$W = W^{(2)} W^{(1)} = (1 - 2,\ 1 - 2) = (-1, -1)$$ và $$b = W^{(2)} b^{(1)} = 1 \cdot 0 + (-2) \cdot (-1) = 2$$, nên $$\hat y = 2 - x_1 - x_2$$. Trên bốn đầu vào, ta được 2, 1, 1, 0: một mặt phẳng, và không có ngưỡng nào trên một mặt phẳng tính được XOR. Chính ReLU cho phép $$h_2$$ đứng yên ở 0 với ba đầu vào và chỉ bật lên với $$(1, 1)$$.

## Vì sao không thể thiếu hàm phi tuyến {#why-the-nonlinearity-is-essential}

Chuyện mạng XOR ở trên sụp về một hàm tuyến tính không phải ngẫu nhiên. Bỏ $$\phi$$ khỏi một mạng bất kỳ, hai lớp tuyến tính sẽ tính

$$
W^{(2)}\big(W^{(1)} x + b^{(1)}\big) + b^{(2)} = \underbrace{W^{(2)} W^{(1)}}_{W} \, x + \underbrace{W^{(2)} b^{(1)} + b^{(2)}}_{b} ,
$$

tức là chỉ một lớp tuyến tính với trọng số $$W$$ và bias $$b$$. Bằng quy nạp, chồng bao nhiêu lớp tuyến tính đi nữa thì vẫn chỉ là một ánh xạ tuyến tính. Độ sâu mà không có phi tuyến thì chẳng được gì, thậm chí còn có thể thiệt: $$W = W^{(2)} W^{(1)}$$ có hạng không vượt quá chiều ẩn hẹp nhất, nên một lớp giữa hẹp chỉ *hạn chế* thêm ánh xạ.

Với ReLU, mỗi nơ-ron ẩn chia không gian đầu vào bằng một siêu phẳng ($$w_j^\top x + b_j = 0$$) và là tuyến tính ở mỗi phía. Vì vậy toàn bộ mạng là **tuyến tính từng khúc**: các siêu phẳng cắt không gian đầu vào thành các vùng, và bên trong mỗi vùng, mạng là một hàm tuyến tính bình thường. Học nghĩa là đặt các đường cắt và chọn các độ dốc.

Hình 2 dựng một hàm như vậy từng bước cho một đầu vào vô hướng và ba nơ-ron ẩn: mỗi nơ-ron tính một đường thẳng, ReLU cắt nó tại 0 (tạo ra một điểm gãy), lớp đầu ra nhân các đường đã cắt với hệ số, và tổng của chúng là một đường cong tuyến tính từng khúc với mỗi nơ-ron ẩn một điểm gãy.

<figure class="nb-fig">
<img src="/assets/img/notebook/neural-networks-relu-build-up.png" alt="Mười đồ thị nhỏ của đầu ra theo đầu vào x trên khoảng 0 đến 2. Hàng một: ba đường thẳng theta_10 + theta_11 x, theta_20 + theta_21 x và theta_30 + theta_31 x. Hàng hai: cũng các đường đó sau ReLU, mỗi đường phẳng tại 0 ở một phía của điểm gãy. Hàng ba: các đường đã cắt nhân với trọng số phi_1, phi_2, phi_3. Dưới cùng: tổng của chúng cộng phi_0, một đường cong tuyến tính từng khúc có ba điểm gãy; một vùng tuyến tính giữa hai điểm gãy được tô xám." width="560" loading="lazy">
<figcaption>Hình 2. Tháo rời một mạng có một đầu vào, ba nơ-ron ẩn ReLU và một đầu ra. (a–c) Ba giá trị tiền kích hoạt là các đường thẳng theo x. (d–f) ReLU đưa mỗi đường về 0 ở chỗ nó âm, nên mỗi nơ-ron ẩn có một điểm gãy. (g–i) Các trọng số đầu ra φ_k nhân chúng với hệ số. (j) Tổng, cộng thêm bias φ_0, là hàm tuyến tính từng khúc với ba điểm gãy và bốn vùng tuyến tính; bên trong mỗi vùng (một vùng được tô xám), mạng là một hàm tuyến tính bình thường.
<span class="nb-credit">Nguồn: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 3.3. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## Rộng hay sâu {#width-versus-depth}

*Định lý xấp xỉ vạn năng* (universal approximation theorem) nói rằng một lớp ẩn với đủ nhiều nơ-ron có thể xấp xỉ mọi hàm liên tục trên một miền đóng và bị chặn với độ chính xác tùy ý. Định lý không nói gì về việc cần bao nhiêu nơ-ron, hay SGD có tìm ra được các trọng số đó hay không.

Độ sâu quan trọng vì phép hợp hàm *nhân* số khúc lên, còn độ rộng chỉ *cộng* thêm. Với đầu vào vô hướng, một lớp ẩn gồm $$m$$ ReLU có nhiều nhất $$m$$ điểm gãy, tức nhiều nhất $$m + 1$$ khúc tuyến tính. Giờ hãy lấy hàm "lều" $$g(x) = 2\,\mathrm{ReLU}(x) - 4\,\mathrm{ReLU}(x - \tfrac12)$$, đi lên từ 0 đến 1 trên $$[0, \tfrac12]$$ rồi đi xuống trở lại trên $$[\tfrac12, 1]$$. Nó phủ $$[0, 1]$$ lên chính nó hai lần, nên đưa đầu ra của nó vào thêm một bản sao của $$g$$ sẽ làm số răng cưa tăng gấp đôi:

<figure class="nb-fig">
<svg viewBox="0 0 560 190" width="560" role="img" aria-label="Hàm lều g và các hàm hợp g của g, g của g của g trên khoảng 0 đến 1, với 2, 4 và 8 khúc tuyến tính">
<line class="ax" x1="30" y1="130" x2="180" y2="130"/><line class="ax" x1="30" y1="30" x2="30" y2="130"/>
<path class="c1 thick" d="M30.0,130.0 L105.0,30.0 L180.0,130.0"/>
<text class="ts" x="26" y="144">0</text><text class="ts" x="176" y="144">1</text><text class="ts" x="18" y="34">1</text>
<text class="t tc" x="105.0" y="164">g(x): 2 ReLU, 2 khúc</text>
<line class="ax" x1="215" y1="130" x2="365" y2="130"/><line class="ax" x1="215" y1="30" x2="215" y2="130"/>
<path class="c1 thick" d="M215.0,130.0 L252.5,30.0 L290.0,130.0 L327.5,30.0 L365.0,130.0"/>
<text class="ts" x="211" y="144">0</text><text class="ts" x="361" y="144">1</text><text class="ts" x="203" y="34">1</text>
<text class="t tc" x="290.0" y="164">g(g(x)): 4 ReLU, 4 khúc</text>
<line class="ax" x1="400" y1="130" x2="550" y2="130"/><line class="ax" x1="400" y1="30" x2="400" y2="130"/>
<path class="c1 thick" d="M400.0,130.0 L418.8,30.0 L437.5,130.0 L456.2,30.0 L475.0,130.0 L493.8,30.0 L512.5,130.0 L531.2,30.0 L550.0,130.0"/>
<text class="ts" x="396" y="144">0</text><text class="ts" x="546" y="144">1</text><text class="ts" x="388" y="34">1</text>
<text class="t tc" x="475.0" y="164">g(g(g(x))): 6 ReLU, 8 khúc</text>
<text class="ts" x="30" y="18">mỗi lớp thêm 2 ReLU làm số khúc tuyến tính tăng gấp đôi</text>
</svg>
<figcaption>Hình 3. Độ sâu thì nhân, độ rộng thì cộng. Hàm lều g(x) = 2·ReLU(x) − 4·ReLU(x − ½) gập [0, 1] lên chính nó. Hợp nó k lần chỉ tốn 2k nơ-ron ReLU nhưng cho 2ᵏ khúc tuyến tính; một lớp ẩn duy nhất cần ít nhất 2ᵏ − 1 nơ-ron cho cùng hàm đó, vì mỗi nơ-ron chỉ thêm được nhiều nhất một điểm gãy.</figcaption>
</figure>

Vậy $$k$$ lớp, mỗi lớp 2 nơ-ron, tạo ra $$2^k$$ khúc, trong khi một lớp ẩn duy nhất cần ít nhất $$2^k - 1$$ nơ-ron cho cùng hàm đó. Với $$k = 20$$, đó là 40 nơ-ron so với khoảng một triệu. Dữ liệu thật không phải hàm răng cưa, nhưng bài học vẫn đúng: mạng sâu hơn dựng nên các hàm phức tạp bằng cách dùng lại các đặc trưng trung gian (cạnh → kết cấu → bộ phận → vật thể trong một mô hình ảnh), và trong thực tế chúng đạt cùng độ chính xác với ít tham số hơn nhiều so với các mạng rộng mà nông.

Lập luận đếm này mở rộng được cho các mạng tổng quát. Hình 4 vẽ số vùng tuyến tính mà một mạng có thể đạt tới theo số tham số của nó, cho các độ sâu K = 1 đến 5. Với một đầu vào, các đường này là giá trị lớn nhất chính xác: ở 1,000 tham số, nó tăng từ khoảng 330 vùng ở K = 1 lên khoảng một triệu ở K = 5. Với 10 đầu vào, chúng cho thấy con số mà một cách dựng đã biết đạt được; khi có hơn một lớp ẩn, giá trị lớn nhất thật có thể còn cao hơn ([Serra et al., 2018](https://arxiv.org/abs/1711.02114)). Ở 20,000 tham số, cách dựng này tăng từ khoảng $$10^{26}$$ lên khoảng $$10^{47}$$: lớp ẩn thứ hai của nó hầu như không thêm được gì, còn mỗi lớp sau đó thêm khoảng bảy bậc độ lớn.

<figure class="nb-fig">
<img src="/assets/img/notebook/neural-networks-linear-regions-depth.png" alt="Hai đồ thị thang log của số vùng tuyến tính lớn nhất theo số tham số, mỗi độ sâu K = 1 đến 5 một đường. Trái: số chiều đầu vào 1, tham số đến 1000, số vùng đến 10 mũ 6. Phải: số chiều đầu vào 10, tham số đến 20000, số vùng đến 10 mũ 50. Ở cả hai, mạng sâu hơn nằm cao hơn hẳn mạng nông hơn, trừ K = 1 và K = 2 gần như trùng nhau ở hình bên phải." width="640" loading="lazy">
<figcaption>Hình 4. Số vùng tuyến tính mà một mạng ReLU có thể đạt tới theo số tham số của nó, với độ sâu K = 1 (một lớp ẩn) đến K = 5, cho (a) đầu vào 1 chiều và (b) đầu vào 10 chiều. Lưu ý trục đứng theo thang logarit: với cùng số tham số, mạng sâu hơn có thể biểu diễn nhiều khúc hơn rất nhiều. Hai chấm lớn là các mạng K = 5 với 471 tham số (161,051 vùng) và 10,801 tham số (hơn 10⁴⁰ vùng). Đây là con số mà các trọng số được chọn khéo đạt tới, không phải điều mà huấn luyện thực sự đạt được, nhưng nó là dạng tổng quát của lập luận hàm lều.
<span class="nb-credit">Nguồn: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 4.7 (bản in đã sửa). CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## Khởi tạo: vì sao thang đo của trọng số lại quan trọng {#initialization-why-the-scale-of-the-weights-matters}

Trước khi huấn luyện, trọng số là ngẫu nhiên. Độ lớn (thang đo) của chúng quyết định tín hiệu có đi qua được nhiều lớp mà không bị mất hay không. Với $$n$$ đầu vào cho mỗi đơn vị, trọng số ngẫu nhiên có phương sai $$\sigma^2$$ và ReLU, mỗi lớp nhân phương sai của tín hiệu $$z^{(\ell)}$$ với một hệ số cố định:

$$
\mathrm{Var}\big(z^{(\ell)}\big) = \frac{n \sigma^2}{2} \, \mathrm{Var}\big(z^{(\ell-1)}\big) .
$$

<details class="nb-more" markdown="1">
<summary markdown="span">Hệ số này từ đâu ra</summary>

Xét một lớp $$z = W h$$ có các trọng số $$W_{ij}$$ độc lập, kỳ vọng 0 và phương sai $$\sigma^2$$, đồng thời độc lập với đầu vào $$h \in \mathbb{R}^{n}$$. Một tọa độ đầu ra là tổng của $$n$$ số hạng:

$$
z_i = \sum_{j=1}^{n} W_{ij} h_j .
$$

Mỗi số hạng có kỳ vọng $$\mathbb{E}[W_{ij}]\,\mathbb{E}[h_j] = 0$$ và phương sai

$$
\mathrm{Var}(W_{ij} h_j) = \mathbb{E}[W_{ij}^2]\, \mathbb{E}[h_j^2] = \sigma^2\, \mathbb{E}[h_j^2] .
$$

Các số hạng không tương quan với nhau (mỗi số hạng chứa một trọng số khác, có kỳ vọng 0), nên phương sai của chúng cộng lại được:

$$
\mathrm{Var}(z_i) = n \sigma^2 \, \mathbb{E}[h_j^2] .
$$

Nếu $$h = \mathrm{ReLU}(z')$$ với một tiền kích hoạt $$z'$$ ở lớp trước, đối xứng quanh 0, thì ReLU đưa một nửa của nó về 0, nên $$\mathbb{E}[h_j^2] = \tfrac12 \mathrm{Var}(z')$$. Ghép hai điều này lại, ta được hệ số ở trên.

</details>

Sau $$L$$ lớp, hệ số này là $$(n\sigma^2/2)^L$$: một cấp số nhân, nên bất cứ giá trị nào khác 1 cũng sẽ bùng nổ hoặc biến mất. Với độ rộng $$n = 512$$ và 50 lớp (đã kiểm tra bằng mô phỏng):

- $$\sigma^2 = 1/n$$: hệ số ½ mỗi lớp; bình phương trung bình của tín hiệu giảm xuống khoảng $$10^{-15}$$.
- $$\sigma = 0.01$$ ("các số ngẫu nhiên nhỏ"): hệ số 0.026 mỗi lớp; đầu ra bằng 0 về mặt số học.
- $$\sigma = 1$$: hệ số 256 mỗi lớp; các giá trị tràn số float32.
- $$\sigma^2 = 2/n$$: hệ số đúng bằng 1; bình phương trung bình giữ gần giá trị ban đầu ở mọi độ sâu.

Lựa chọn cuối cùng là **khởi tạo He (Kaiming)**, cách làm tiêu chuẩn cho các mạng ReLU. Áp dụng cùng lập luận đó theo chiều ngược (gradient đi qua $$W^\top$$, một tổng trên $$n_{\text{out}}$$ đầu ra) ta được điều kiện $$n_{\text{out}} \sigma^2 / 2 = 1$$ cho gradient. Khởi tạo *Glorot (Xavier)*, $$\sigma^2 = 2/(n_{\text{in}} + n_{\text{out}})$$, là cùng cách lập luận cho các hàm kích hoạt kiểu tanh (không có hệ số ½), dung hòa giữa điều kiện của forward pass và backward pass. Khởi tạo tốt chỉ lo được lúc bắt đầu huấn luyện. Các [[Initialization and Normalization|lớp chuẩn hóa]] giữ cho activation có thang đo hợp lý suốt quá trình, [[Residual Connections|kết nối tắt]] cho gradient một đường đi thẳng về các lớp đầu, còn [[Backpropagation]] cho thấy cùng hiệu ứng cấp số nhân đó trên gradient.

## Huấn luyện, và mạng lớn đến đâu {#training-it-and-how-big-it-gets}

Chọn một loss, rồi cực tiểu hóa nó trên mọi trọng số bằng [[SGD]]. Gradient theo từng trọng số ở từng lớp được tính bằng [[Backpropagation]]. Một cái bẫy: phần lớn các hàm loss cross-entropy trong các thư viện đều nhận điểm thô (logit) và tự áp dụng sigmoid hoặc softmax bên trong, nên đừng tự thêm một lần nữa.

**Đếm tham số.** Một MLP cho chữ số MNIST với 784 đầu vào, 128 nơ-ron ẩn và 10 đầu ra có $$784 \cdot 128 + 128 = 100{,}480$$ tham số ở lớp thứ nhất và $$128 \cdot 10 + 10 = 1{,}290$$ ở lớp thứ hai: tổng cộng 101,770. Gần như tất cả nằm trong ma trận trọng số lớn đầu tiên.

**Xem một mạng học.** Với XOR, chọn trọng số bằng tay là được; trong thực tế, gradient descent sẽ tìm ra chúng. Dưới đây, một mạng nhỏ tự học đặc trưng của nó trên ba tập dữ liệu đơn giản.

<figure class="nb-fig">
<div class="nb-widget" data-widget="neural-net" data-config='{"data":"circles","hidden":4,"activation":"tanh","lr":0.5}'></div>
<figcaption>Thử xem: một mạng 2 → m → 1 được huấn luyện trực tiếp bằng gradient descent trên loss cross-entropy. Bấm nút Huấn luyện và xem các vùng quyết định uốn quanh dữ liệu. Sau đó đặt m = 2 với dữ liệu hình tròn (mạng không thể khoanh vùng được phần tâm), hoặc quay lại m = 4 và chuyển sang ReLU (ranh giới trở thành tuyến tính từng khúc). Với ReLU, kéo learning rate lên mức cao nhất rồi bấm Đặt lại và Huấn luyện: loss giảm, vọt lên sau khoảng 25 epoch rồi lại giảm xuống.</figcaption>
</figure>

Cùng một khối cơ bản này xuất hiện lại ở khắp nơi: [[CNN]] và [[RNN]] là các MLP có trọng số dùng chung theo không gian hoặc thời gian, và mỗi khối [[Transformer]] đều chứa một MLP áp dụng riêng cho từng token, chiếm khoảng hai phần ba số tham số của khối.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một MLP có 20 đầu vào, một lớp ẩn 64 nơ-ron và 3 đầu ra thì có bao nhiêu tham số?</summary>

Lớp thứ nhất: $$20 \cdot 64 + 64 = 1{,}344$$ (trọng số cộng bias). Lớp thứ hai: $$64 \cdot 3 + 3 = 195$$. Tổng cộng: $$1{,}539$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mạng ReLU có độ rộng $$n = 256$$ ở mọi lớp. Phương sai trọng số bằng bao nhiêu thì activation giữ nguyên thang đo, và nếu dùng $$\sigma^2 = 1/n$$ thì sau 50 lớp chuyện gì xảy ra?</summary>

Khởi tạo He, $$\sigma^2 = 2/n = 1/128$$, làm hệ số mỗi lớp $$n\sigma^2/2$$ đúng bằng 1. Với $$\sigma^2 = 1/n$$, hệ số này là $$1/2$$, nên sau 50 lớp phương sai bị co lại $$2^{-50} \approx 10^{-15}$$ lần (xem [Khởi tạo](#initialization-why-the-scale-of-the-weights-matters)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Chỉ một lớp ẩn đã đủ để xấp xỉ mọi hàm liên tục. Vậy sao ta vẫn xây mạng sâu?</summary>

Định lý không nói cần bao nhiêu nơ-ron. Ghép hàm thì số mảnh tuyến tính được nhân lên, còn tăng độ rộng chỉ cộng thêm: ghép $$k$$ hàm hình lều tốn $$2k$$ ReLU cho $$2^k$$ mảnh, trong khi một lớp ẩn cần ít nhất $$2^k - 1$$ nơ-ron. Mạng sâu dùng lại các đặc trưng trung gian và đạt cùng độ chính xác với ít tham số hơn nhiều (xem [Rộng hay sâu](#width-versus-depth)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn kết thúc bộ phân loại bằng một lớp softmax rồi đưa đầu ra vào hàm loss cross-entropy của thư viện. Sai ở đâu?</summary>

Phần lớn các hàm cross-entropy trong thư viện nhận logit thô và tự áp dụng softmax bên trong, nên softmax bị áp dụng hai lần. Điểm số bị nén lại cho ra loss sai và gradient yếu; hãy bỏ lớp softmax của bạn và đưa thẳng logit vào.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mạng ReLU $$2 \to m \to 1$$ phải tách các điểm nằm trong một hình tròn khỏi vành khuyên bao quanh chúng. Vì sao $$m = 2$$ không làm được?</summary>

Dọc theo một đường thẳng bất kỳ, phần đóng góp của một nơ-ron ẩn vào đầu ra (ReLU của nó nhân với trọng số đầu ra) chỉ tăng hoặc chỉ giảm, không bao giờ đổi chiều. Vì vậy mỗi nơ-ron chặn được nhiều nhất một nửa số hướng đi ra từ tâm: nửa mà ở đó nó đẩy đầu ra về phía lớp (class) kia. Hai nơ-ron không thể chặn hết mọi hướng, nên luôn có một hướng để đi ra ngoài, xuyên qua vành khuyên, mà không đổi lớp, và vùng quanh tâm không bao giờ khép kín. Ba nơ-ron đã có thể tạo một tam giác bao quanh tâm, và càng nhiều nơ-ron thì ranh giới càng tròn dần thành một đa giác.

</details>

## Tìm hiểu thêm {#learn-more}

- [CS231n course notes](https://cs231n.github.io/): "Neural Networks Part 1: Setting up the Architecture" (nơ-ron, lớp, khả năng biểu diễn).
- [Deep Learning book](https://www.deeplearningbook.org/): chương 6 (Deep Feedforward Networks); mục 6.1 giải XOR bằng đúng các trọng số ở trên.
- [3Blue1Brown, Neural Networks](https://www.3blue1brown.com/topics/neural-networks): chương 1, "But what is a neural network?".
- [Understanding Deep Learning](https://udlbook.github.io/udlbook/): chương 3 (Shallow neural networks) và chương 4 (Deep neural networks), với những hình minh họa rất hay về mạng ReLU như các hàm tuyến tính từng khúc.
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): tự xây một mô hình ngôn ngữ MLP từ đầu trong các bài giảng makemore.
