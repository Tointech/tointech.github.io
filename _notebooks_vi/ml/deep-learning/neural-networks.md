---
title: Neural Networks
subtitle: "Mạng nơ-ron"
updated: 2027-01-02
order: 1
tags: [deep-learning]
aliases: [MLP, Multilayer Perceptron]
---

> **Vì sao quan trọng?** Các mô hình tuyến tính như [[Logistic Regression]] chỉ tách được hai lớp bằng một ranh giới thẳng (một đường thẳng, hoặc một mặt phẳng khi có nhiều đầu vào hơn), và chỉ dựa trên các **đặc trưng** bạn đưa cho chúng, tức những con số mô tả mỗi đầu vào. Một mạng nơ-ron xếp chồng nhiều ánh xạ tuyến tính và đặt một hàm phi tuyến đơn giản sau mỗi ánh xạ. Nhờ đó nó tính được các đặc trưng mới từ đầu vào, và nó *học từ dữ liệu xem nên tính những đặc trưng nào*. Những mạng như vậy, huấn luyện bằng [[Gradient Descent]], được dùng trong các mô hình ảnh, mô hình giọng nói và mô hình ngôn ngữ lớn.

**Cần biết trước:** [[Matrices]] · [[Logistic Regression]] · [[Softmax]] · [[Loss Functions]] · [[Stochastic Gradient Descent]]<br>**Đọc tiếp:** [[Activation Functions]] · [[Backpropagation]] · [[Initialization and Normalization]] · [[Transformer]]
{: .nb-path}

## Nơ-ron, lớp và đặc trưng tự học {#neurons-layers-and-learned-features}

Một **nơ-ron** đơn lẻ là một mô hình tuyến tính tí hon kèm thêm một bước. Nó lấy tổng có trọng số của các đầu vào, cộng thêm một hằng số gọi là **bias**, rồi cho kết quả đi qua một hàm phi tuyến, chẳng hạn "thay số âm bằng 0". Lấy hai đầu vào là độ sáng của nửa trái và của nửa phải một bức ảnh, với trọng số 1 và −1, bias bằng 0. Với độ sáng 0.9 và 0.2, nơ-ron cho ra $$1 \cdot 0.9 - 1 \cdot 0.2 + 0 = 0.7$$. Với 0.2 và 0.9, tổng là −0.7 nên nó cho ra 0. Nơ-ron này trả lời câu hỏi "bên trái bức ảnh có sáng hơn bên phải không, và sáng hơn bao nhiêu?".

Một **lớp** (layer) gồm nhiều nơ-ron cùng nhận một đầu vào, mỗi nơ-ron có trọng số riêng nên trả lời một câu hỏi khác nhau. Một **multilayer perceptron** (MLP, perceptron nhiều lớp) đưa đầu ra của lớp này vào lớp tiếp theo. Nhờ vậy, một nơ-ron ở lớp thứ hai có thể kết hợp các câu trả lời trước đó, như "sáng hơn ở bên trái" và "sáng hơn ở phía trên", thành "sáng hơn ở góc trên bên trái". Không ai chọn các câu hỏi này bằng tay. Các trọng số ban đầu là ngẫu nhiên, và [[Gradient Descent]] thay đổi chúng từng bước để loss (con số đo mức sai) nhỏ đi. Những câu hỏi mà các nơ-ron đi đến sau cùng chính là các đặc trưng học được.

## Multilayer perceptron {#the-multilayer-perceptron}

Lấy một mạng có $$d$$ số đầu vào, một lớp $$m$$ nơ-ron ở giữa và $$k$$ số đầu ra. Lớp ở giữa gọi là lớp **ẩn**, vì các giá trị của nó không có sẵn trong dữ liệu và cũng không phải là đáp án; $$m$$ là **độ rộng** của nó. Một mạng như vậy gọi là MLP hai lớp, vì nó có hai lớp trọng số. Nó tính

$$
h = \phi\big(W^{(1)} x + b^{(1)}\big), \qquad \hat y = W^{(2)} h + b^{(2)} .
$$

- $$x \in \mathbb{R}^{d}$$: đầu vào, một dãy gồm $$d$$ số thực.
- $$W^{(1)} \in \mathbb{R}^{m \times d}$$, $$b^{(1)} \in \mathbb{R}^{m}$$: trọng số của lớp thứ nhất, một ma trận $$m$$ hàng và $$d$$ cột, cùng $$m$$ bias của lớp này. Hàng $$j$$ của $$W^{(1)}$$ chứa trọng số của nơ-ron ẩn thứ $$j$$. Số trong ngoặc là số thứ tự của lớp, không phải số mũ.
- $$\phi$$: hàm phi tuyến, gọi là [[Activation Functions|hàm kích hoạt]]. Nó được áp dụng riêng cho từng số trong $$m$$ số. Một lựa chọn phổ biến là [[ReLU]], $$\phi(z) = \max(0, z)$$: giữ nguyên số dương và thay số âm bằng 0.
- $$h \in \mathbb{R}^{m}$$: đầu ra của $$m$$ nơ-ron ẩn, chính là các đặc trưng học được.
- $$W^{(2)} \in \mathbb{R}^{k \times m}$$, $$b^{(2)} \in \mathbb{R}^{k}$$: trọng số và bias của lớp đầu ra. Lớp này là một mô hình tuyến tính nhận $$h$$ làm đầu vào thay cho $$x$$.
- $$\hat y \in \mathbb{R}^{k}$$: dự đoán. Dấu mũ để phân biệt nó với đáp án thật $$y$$.

Mạng sâu hơn có nhiều lớp ẩn hơn. Lớp thứ $$\ell$$ nhận đầu ra $$h^{(\ell-1)}$$ của lớp ngay trước nó và tính $$h^{(\ell)} = \phi(W^{(\ell)} h^{(\ell-1)} + b^{(\ell)})$$, bắt đầu từ đầu vào $$h^{(0)} = x$$.

Việc xử lý đầu ra cuối cùng tùy vào bài toán:

- Để dự đoán một con số (hồi quy), dùng thẳng đầu ra, với loss bình phương.
- Để chọn giữa hai lớp (class), áp dụng sigmoid, hàm biến một số bất kỳ thành xác suất giữa 0 và 1.
- Để chọn một trong $$k$$ lớp (class), áp dụng [[Softmax]], hàm biến $$k$$ số thành $$k$$ xác suất có tổng bằng 1, và huấn luyện với loss cross-entropy.

Trong code, nhiều ví dụ được xử lý cùng lúc. Chúng được xếp thành ma trận $$X$$, mỗi hàng là một ví dụ, và lớp ẩn cho tất cả các ví dụ là một phép nhân ma trận, $$H = \phi(X W^{(1)\top} + b^{(1)})$$. Ma trận trọng số được chuyển vị (ký hiệu $$\top$$) vì giờ mỗi ví dụ là một hàng thay vì một cột. Một phép nhân ma trận gồm rất nhiều phép nhân và cộng độc lập với nhau, và GPU được thiết kế để làm những việc đó song song, nên chúng chạy các lớp này rất nhanh.

## Giải XOR bằng một lớp ẩn {#solving-xor-with-one-hidden-layer}

XOR của hai bit bằng 1 khi đúng một trong hai bit bằng 1, và bằng 0 trong các trường hợp còn lại. Vậy đầu ra phải là 1 với các đầu vào (0, 1) và (1, 0), và là 0 với (0, 0) và (1, 1).

**Mô hình tuyến tính không làm được XOR.** Giả sử một hàm điểm tuyến tính $$s = w_1 x_1 + w_2 x_2 + b$$ làm được việc này, trả lời 1 mỗi khi $$s > \tfrac12$$ và trả lời 0 mỗi khi $$s < \tfrac12$$. (Ngưỡng khác cũng cho cùng kết quả, vì có thể gộp nó vào $$b$$.) Hãy thay bốn đầu vào vào $$s$$:

1. Hai đầu vào (1, 0) và (0, 1) có XOR = 1, nên cần $$w_1 + b > \tfrac12$$ và $$w_2 + b > \tfrac12$$. Cộng hai điều kiện lại được $$w_1 + w_2 + 2b > 1$$.
2. Hai đầu vào (0, 0) và (1, 1) có XOR = 0, nên cần $$b < \tfrac12$$ và $$w_1 + w_2 + b < \tfrac12$$. Cộng hai điều kiện lại được $$w_1 + w_2 + 2b < 1$$.

Cùng một số, $$w_1 + w_2 + 2b$$, sẽ phải vừa lớn hơn 1 vừa nhỏ hơn 1, nên không có bộ trọng số nào như vậy.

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
<figcaption>Hình 1. Một mạng 2-2-1 (2 đầu vào, 2 nơ-ron ẩn, 1 đầu ra) tính XOR. Mỗi nơ-ron ẩn là ReLU của một tổng có trọng số. Các số trên cạnh là trọng số, còn b là bias. h₁ = ReLU(x₁ + x₂) đếm xem có bao nhiêu đầu vào bằng 1. h₂ = ReLU(x₁ + x₂ − 1) chỉ lớn hơn 0 khi cả hai đầu vào bằng 1. Trong trường hợp đó h₁ = 2 và h₂ = 1, và ŷ = h₁ − 2h₂ đưa đầu ra trở về 0.</figcaption>
</figure>

**Thêm một lớp ẩn là đủ.** Dùng các trọng số trong Hình 1:

$$
W^{(1)} = \begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix}, \quad b^{(1)} = \begin{pmatrix} 0 \\ -1 \end{pmatrix}, \quad W^{(2)} = \begin{pmatrix} 1 & -2 \end{pmatrix}, \quad b^{(2)} = 0 .
$$

Lấy đầu vào (1, 1). Nơ-ron thứ nhất tính $$1 \cdot 1 + 1 \cdot 1 + 0 = 2$$ và nơ-ron thứ hai tính $$1 \cdot 1 + 1 \cdot 1 - 1 = 1$$. Cả hai đều dương nên ReLU giữ nguyên chúng, và $$h = (2, 1)$$. Đầu ra là $$1 \cdot 2 - 2 \cdot 1 = 0$$, đúng như cần. Bảng dưới đây làm như vậy cho cả bốn đầu vào:

| đầu vào $$(x_1, x_2)$$ | $$W^{(1)} x + b^{(1)}$$ | $$h$$ sau ReLU | $$\hat y = h_1 - 2 h_2$$ | XOR |
|---|---|---|---|---|
| (0, 0) | (0, −1) | (0, 0) | 0 | 0 |
| (0, 1) | (1, 0) | (1, 0) | 1 | 1 |
| (1, 0) | (1, 0) | (1, 0) | 1 | 1 |
| (1, 1) | (2, 1) | (2, 1) | 2 − 2 = 0 | 0 |

Hãy vẽ $$h = (h_1, h_2)$$ thành một điểm trong một mặt phẳng mới. Ở đó bốn đầu vào chỉ còn là ba điểm, $$(0,0)$$, $$(1,0)$$ và $$(2,1)$$, vì cả hai đầu vào có XOR = 1 đều rơi vào $$(1, 0)$$. Giờ thì một đường thẳng tách được hai lớp: với đường $$h_1 - 2h_2 = \tfrac12$$, điểm $$(1, 0)$$ nằm ở một phía (giá trị của nó là 1) còn hai điểm kia nằm ở phía bên kia (giá trị của chúng là 0). Lớp ẩn đã biến một bài toán mà không mô hình tuyến tính nào giải được thành một bài toán mà mô hình tuyến tính giải được. Đó là việc mà các đặc trưng hữu ích làm.

**Bỏ ReLU đi thì lại hỏng.** Không có $$\phi$$, các giá trị ẩn là $$h_1 = x_1 + x_2$$ và $$h_2 = x_1 + x_2 - 1$$ với mọi đầu vào. Khi đó đầu ra là

$$
\hat y = h_1 - 2h_2 = (x_1 + x_2) - 2(x_1 + x_2 - 1) = 2 - x_1 - x_2 .
$$

Với các đầu vào (0, 0), (0, 1), (1, 0), (1, 1), nó cho 2, 1, 1, 0 thay vì 0, 1, 1, 0. Đầu ra lại là một hàm tuyến tính của đầu vào, mà ta vừa chứng minh rằng không hàm tuyến tính nào tính được XOR. Đầu vào bị sai là (0, 0). Ở đó $$h_2$$ bằng −1, và chỉ có ReLU mới thay được nó bằng 0.

## Vì sao không thể thiếu hàm phi tuyến {#why-the-nonlinearity-is-essential}

Điều tương tự xảy ra với mọi mạng, không riêng ví dụ XOR. Không có $$\phi$$, hai lớp tính

$$
W^{(2)}\big(W^{(1)} x + b^{(1)}\big) + b^{(2)} = \underbrace{W^{(2)} W^{(1)}}_{W} \, x + \underbrace{W^{(2)} b^{(1)} + b^{(2)}}_{b} ,
$$

tức là chỉ một lớp tuyến tính với trọng số $$W$$ và bias $$b$$. Lớp tuyến tính thứ ba có thể gộp vào lớp này theo đúng cách đó, rồi đến lớp thứ tư, nên chồng bao nhiêu lớp tuyến tính thì vẫn chỉ là một lớp tuyến tính. Thêm lớp mà không có $$\phi$$ thì không được gì, và một lớp hẹp còn làm mất đi. Nếu đầu vào có 100 số mà lớp ẩn chỉ có 5 nơ-ron, mọi thứ phải đi qua 5 con số. Khi đó ma trận $$W = W^{(2)} W^{(1)}$$ có hạng nhiều nhất là 5 (đầu ra của nó trải ra nhiều nhất 5 hướng độc lập, xem [[Span, Basis and Rank]]).

Giờ hãy đặt ReLU trở lại. Nơ-ron ẩn thứ $$j$$ tính $$\mathrm{ReLU}(w_j^\top x + b_j)$$, trong đó $$w_j$$ là dãy trọng số của nó và $$b_j$$ là bias. Nó bằng 0 ở nơi $$w_j^\top x + b_j$$ âm và là một hàm tuyến tính ở nơi số đó dương. Ranh giới giữa hai phần, nơi $$w_j^\top x + b_j = 0$$, là một điểm khi có một đầu vào, một đường thẳng khi có hai đầu vào và một mặt phẳng khi có ba đầu vào. Tên gọi chung là **siêu phẳng** (hyperplane). Trong mạng XOR, nơ-ron $$h_2$$ đổi từ phần này sang phần kia tại đường thẳng $$x_1 + x_2 = 1$$.

Ranh giới của tất cả các nơ-ron cùng nhau cắt không gian đầu vào thành các vùng. Bên trong một vùng, mỗi nơ-ron hoặc bằng 0 hoặc là tuyến tính, nên cả mạng là một hàm tuyến tính ở đó, và vùng bên cạnh có một hàm khác. Một hàm như vậy gọi là **tuyến tính từng khúc**. Huấn luyện làm dịch chuyển các ranh giới và thay đổi độ dốc bên trong các vùng.

Hình 2 dựng một hàm như vậy từng bước, cho đầu vào là một số duy nhất $$x$$ và ba nơ-ron ẩn. Trong hình, $$\theta_{10}$$ là bias của nơ-ron thứ nhất và $$\theta_{11}$$ là trọng số của nó, hai nơ-ron kia cũng vậy. Các trọng số và bias của lớp đầu ra được ký hiệu là $$\phi_1, \phi_2, \phi_3$$ và $$\phi_0$$, nên ở đó $$\phi$$ không phải là hàm kích hoạt.

<figure class="nb-fig">
<img src="/assets/img/notebook/neural-networks-relu-build-up.png" alt="Mười đồ thị nhỏ của đầu ra theo đầu vào x trên khoảng 0 đến 2. Hàng một: ba đường thẳng theta_10 + theta_11 x, theta_20 + theta_21 x và theta_30 + theta_31 x. Hàng hai: cũng các đường đó sau ReLU, mỗi đường phẳng tại 0 ở một phía của điểm gãy. Hàng ba: các đường đã cắt nhân với trọng số phi_1, phi_2, phi_3. Dưới cùng: tổng của chúng cộng phi_0, một đường cong tuyến tính từng khúc có ba điểm gãy; một vùng tuyến tính giữa hai điểm gãy được tô xám." width="560" loading="lazy">
<figcaption>Hình 2. Tháo rời một mạng có một đầu vào, ba nơ-ron ẩn ReLU và một đầu ra. (a–c) Ba giá trị tiền kích hoạt (tổng có trọng số cộng bias, trước khi qua ReLU) là các đường thẳng theo x. (d–f) ReLU đưa mỗi đường về 0 ở chỗ nó âm, nên mỗi nơ-ron ẩn có một điểm gãy, tức điểm mà độ dốc đổi đột ngột. (g–i) Mỗi đường được nhân với trọng số đầu ra φ₁, φ₂ hoặc φ₃ của nó. (j) Tổng, cộng thêm bias φ_0, là hàm tuyến tính từng khúc với ba điểm gãy và bốn vùng tuyến tính; bên trong mỗi vùng (một vùng được tô xám), mạng là một hàm tuyến tính bình thường.
<span class="nb-credit">Nguồn: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 3.3. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## Rộng hay sâu {#width-versus-depth}

*Định lý xấp xỉ vạn năng* (universal approximation theorem) nói rằng một lớp ẩn với đủ nhiều nơ-ron có thể xấp xỉ mọi hàm liên tục (hàm không có bước nhảy) trên một miền đóng và bị chặn, chẳng hạn mọi $$x$$ từ 0 đến 1, với độ chính xác tùy ý. Định lý không nói gì về việc cần bao nhiêu nơ-ron, hay [[SGD]] (gradient descent trên các batch nhỏ ngẫu nhiên) có tìm ra được các trọng số đó hay không.

Vậy vì sao cần nhiều lớp? Một lý do là thêm nơ-ron vào cùng một lớp chỉ *cộng* thêm khúc tuyến tính, còn thêm một lớp mới có thể *nhân* số khúc lên.

**Độ rộng thì cộng.** Giả sử đầu vào là một số duy nhất. Mỗi ReLU góp một điểm gãy, và $$m$$ điểm gãy cắt một đường thành $$m + 1$$ khúc. Vì vậy một lớp ẩn gồm $$m$$ ReLU cho nhiều nhất $$m + 1$$ khúc tuyến tính.

**Độ sâu thì nhân.** Hãy lấy hàm "lều" $$g(x) = 2\,\mathrm{ReLU}(x) - 4\,\mathrm{ReLU}(x - \tfrac12)$$, gồm hai ReLU.

- Với $$x$$ từ 0 đến $$\tfrac12$$, ReLU thứ hai bằng 0, nên $$g(x) = 2x$$ đi lên từ 0 đến 1.
- Với $$x$$ từ $$\tfrac12$$ đến 1, cả hai đều bật, nên $$g(x) = 2x - 4(x - \tfrac12) = 2 - 2x$$ đi xuống từ 1 về 0.

Giờ đưa đầu ra của nó vào một bản sao thứ hai của $$g$$:

- Khi $$x$$ đi từ 0 đến $$\tfrac12$$, đầu ra của lều thứ nhất đi từ 0 đến 1, nên bản sao thứ hai vẽ trọn một cái lều.
- Khi $$x$$ đi từ $$\tfrac12$$ đến 1, đầu ra của lều thứ nhất đi từ 1 về 0, nên bản sao thứ hai vẽ thêm trọn một cái lều nữa.

Ví dụ, $$g(\tfrac14) = 2 \cdot \tfrac14 = \tfrac12$$ và $$g(\tfrac34) = 2 - 2 \cdot \tfrac34 = \tfrac12$$. Sau đó bản sao thứ hai cho $$g(\tfrac12) = 1$$ ở cả hai trường hợp. Vậy $$g(g(x))$$ đạt giá trị cao nhất 1 tại hai chỗ thay vì một. Cứ thêm một bản sao thì số đỉnh lại tăng gấp đôi:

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
<figcaption>Hình 3. Hàm lều g(x) = 2·ReLU(x) − 4·ReLU(x − ½) trên đoạn từ 0 đến 1, áp dụng một lần, hai lần và ba lần. Áp dụng nó k lần chỉ tốn 2k nơ-ron ReLU nhưng cho 2ᵏ khúc tuyến tính. Bên trong đoạn này, các khúc nối với nhau tại 2ᵏ − 1 điểm gãy, nên một lớp ẩn duy nhất cần ít nhất 2ᵏ − 1 nơ-ron cho cùng hàm đó, vì mỗi nơ-ron chỉ thêm được nhiều nhất một điểm gãy.</figcaption>
</figure>

Vậy $$k$$ lớp, mỗi lớp 2 nơ-ron, tạo ra $$2^k$$ khúc, trong khi một lớp ẩn duy nhất cần ít nhất $$2^k - 1$$ nơ-ron cho cùng hàm đó. Với $$k = 20$$, đó là $$2 \cdot 20 = 40$$ nơ-ron so với $$2^{20} - 1 = 1{,}048{,}575$$, tức khoảng một triệu. Trong thực tế không ai cần học một hàm răng cưa như vậy, nhưng ý tưởng đằng sau nó thì tổng quát: lớp sau dùng lại những gì lớp trước đã tính. Chẳng hạn trong một mô hình ảnh, các lớp đầu phát hiện cạnh, các lớp sau ghép cạnh thành kết cấu, kết cấu thành bộ phận như một con mắt, và bộ phận thành vật thể. Trong thực tế, mạng sâu đạt cùng độ chính xác với ít tham số (trọng số và bias) hơn nhiều so với mạng rộng chỉ có một lớp ẩn.

Có thể đếm như vậy cho các mạng ReLU khác. Hình 4 vẽ số vùng tuyến tính mà một mạng có thể có theo số tham số của nó. Mỗi đường ứng với một số lớp ẩn K khác nhau, từ 1 đến 5.

- **Một đầu vào (trái).** Các đường cho giá trị lớn nhất chính xác. Với K = 1, mỗi nơ-ron ẩn có 3 tham số: trọng số, bias và trọng số đầu ra của nó. Vậy 1,000 tham số đủ cho 333 nơ-ron cộng thêm bias của đầu ra, và cho 334 vùng. Cũng với 1,000 tham số mà K = 5, giá trị lớn nhất là khoảng một triệu.
- **Mười đầu vào (phải).** Các đường cho thấy con số mà một cách chọn trọng số đã biết đạt được. Khi có hơn một lớp ẩn, giá trị lớn nhất thật có thể còn cao hơn ([Serra et al., 2018](https://arxiv.org/abs/1711.02114)). Ở 20,000 tham số, số vùng tăng từ khoảng $$10^{26}$$ ở K = 1 lên khoảng $$10^{47}$$ ở K = 5. Ở đây lớp ẩn thứ hai hầu như không thêm được gì, còn mỗi lớp sau đó nhân con số này lên khoảng $$10^7$$ lần.

<figure class="nb-fig">
<img src="/assets/img/notebook/neural-networks-linear-regions-depth.png" alt="Hai đồ thị thang log của số vùng tuyến tính lớn nhất theo số tham số, mỗi độ sâu K = 1 đến 5 một đường. Trái: số chiều đầu vào 1, tham số đến 1000, số vùng đến 10 mũ 6. Phải: số chiều đầu vào 10, tham số đến 20000, số vùng đến 10 mũ 50. Ở cả hai, mạng sâu hơn nằm cao hơn hẳn mạng nông hơn, trừ K = 1 và K = 2 gần như trùng nhau ở hình bên phải." width="640" loading="lazy">
<figcaption>Hình 4. Số vùng tuyến tính mà một mạng ReLU có thể đạt tới theo số tham số của nó, với độ sâu K = 1 (một lớp ẩn) đến K = 5, cho (a) đầu vào 1 chiều và (b) đầu vào 10 chiều. Trục đứng theo thang logarit: mỗi nấc đi lên bằng nhau nhân số vùng với cùng một hệ số. Hai chấm lớn là các mạng K = 5 với 471 tham số (161,051 vùng) và 10,801 tham số (hơn 10⁴⁰ vùng). Các con số này ứng với những trọng số được chọn riêng, như trong ví dụ hàm lều. Huấn luyện không nhất thiết đạt tới chúng.
<span class="nb-credit">Nguồn: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 4.7 (bản in đã sửa). CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## Khởi tạo trọng số {#weight-initialization}

Trước khi huấn luyện, các trọng số là những số ngẫu nhiên. Độ lớn điển hình của chúng quan trọng, vì các số tính được ở một lớp (gọi là **tín hiệu**) được nhân với trọng số của lớp sau, hết lớp này đến lớp khác. Tính trung bình, mỗi lớp làm tín hiệu lớn lên hoặc nhỏ đi theo một hệ số, và hệ số của tất cả các lớp nhân dồn vào nhau. Qua 50 lớp, hệ số 0.9 mỗi lớp chỉ để lại $$0.9^{50} \approx 0.005$$, tức 0.5% tín hiệu. Hệ số 1.1 làm nó lớn lên $$1.1^{50} \approx 117$$ lần. Muốn tín hiệu giữ ổn định, hệ số phải bằng 1.

Hệ số này phụ thuộc vào hai thứ: số đầu vào của mỗi nơ-ron, $$n$$, và phương sai $$\sigma^2$$ của các trọng số ngẫu nhiên (trung bình của chúng là 0, và $$\sigma$$ là độ lớn điển hình của chúng). Ký hiệu $$z^{(\ell)}$$ là các số ở lớp $$\ell$$ trước khi qua ReLU. Phương sai $$\mathrm{Var}(z^{(\ell)})$$ của chúng là trung bình của các bình phương, vì trung bình của chúng bằng 0. Với ReLU, phương sai này thay đổi từ lớp này sang lớp sau như sau (chứng minh trong [[Initialization and Normalization]]):

$$
\mathrm{Var}\big(z^{(\ell)}\big) = \frac{n \sigma^2}{2} \, \mathrm{Var}\big(z^{(\ell-1)}\big) .
$$

Có $$n$$ vì mỗi nơ-ron cộng $$n$$ số hạng, và có ½ vì ReLU đưa khoảng một nửa các số về 0. Sau $$L$$ lớp, phương sai đã được nhân với $$(n\sigma^2/2)^L$$. Nếu $$n\sigma^2/2$$ lớn hơn 1, con số này tăng mãi không giới hạn khi thêm lớp (nó **bùng nổ**). Nếu nhỏ hơn 1, nó co dần về 0 (nó **biến mất**). Dưới đây là bốn lựa chọn cho một mạng có $$n = 512$$ nơ-ron ở mỗi lớp trong 50 lớp (đã kiểm tra bằng mô phỏng):

- $$\sigma^2 = 1/n$$: hệ số là ½ mỗi lớp. Trung bình bình phương của tín hiệu giảm xuống còn khoảng $$(\tfrac12)^{50} \approx 10^{-15}$$ giá trị ban đầu.
- $$\sigma = 0.01$$, trông như một số nhỏ vô hại: hệ số là $$512 \cdot 0.0001 / 2 \approx 0.026$$ mỗi lớp. Sau 50 lớp, trung bình bình phương chỉ còn khoảng $$10^{-80}$$ giá trị ban đầu, nên đầu ra thực tế bằng 0.
- $$\sigma = 1$$: hệ số là $$512 \cdot 1 / 2 = 256$$ mỗi lớp. Các giá trị trở nên quá lớn đối với float32, định dạng số 32 bit thông dụng, và bị lưu thành vô cực.
- $$\sigma^2 = 2/n$$: hệ số đúng bằng 1. Trung bình bình phương giữ gần giá trị ban đầu ở mọi độ sâu.

Lựa chọn cuối cùng gọi là **khởi tạo He** (còn gọi là khởi tạo Kaiming), cách làm tiêu chuẩn cho các mạng ReLU.

**Cùng vấn đề đó theo chiều ngược lại.** Việc huấn luyện cần gradient của loss theo các trọng số ở mọi lớp. Gradient được tính từ đầu ra ngược về lớp đầu tiên, và cũng bị nhân với một hệ số ở mỗi lớp ([[Backpropagation]] giải thích vì sao). Khi đi ngược, số nơ-ron mà một lớp truyền tới, $$n_{\text{out}}$$, thay chỗ cho số đầu vào của nó, $$n_{\text{in}}$$ (chính là $$n$$ ở trên). Vậy gradient giữ được độ lớn khi $$n_{\text{out}} \sigma^2 / 2 = 1$$.

Với các hàm kích hoạt như tanh, vốn gần với $$\phi(z) = z$$ ở quanh 0 và không bỏ đi một nửa các số, hệ số ½ không có mặt. Khi đó tín hiệu cần $$\sigma^2 = 1/n_{\text{in}}$$ còn gradient cần $$\sigma^2 = 1/n_{\text{out}}$$. Cả hai chỉ cùng đúng khi hai số này bằng nhau. *Khởi tạo Glorot* (còn gọi là khởi tạo Xavier) dùng một giá trị ở giữa, $$\sigma^2 = 2/(n_{\text{in}} + n_{\text{out}})$$.

Khởi tạo chỉ đặt thang đo lúc bắt đầu, sau đó huấn luyện làm trọng số thay đổi. Hai bài sau xử lý việc này: các [[Initialization and Normalization|lớp chuẩn hóa]] chỉnh lại thang đo của tín hiệu ở mọi bước huấn luyện, và [[Residual Connections|kết nối tắt]] thêm một đường để gradient đi vòng qua các lớp.

## Huấn luyện, và mạng lớn đến đâu {#training-it-and-how-big-it-gets}

Chọn một loss, rồi làm nó nhỏ đi bằng cách thay đổi mọi trọng số với [[SGD]]. Các gradient cần cho việc đó, mỗi trọng số ở mỗi lớp một số, được tính bằng [[Backpropagation]].

Trong code có một lỗi thường gặp. Đầu ra thô của lớp cuối gọi là **logit**. Phần lớn các hàm loss cross-entropy trong các thư viện nhận những logit này và tự áp dụng sigmoid hoặc softmax. Nếu bạn cũng áp dụng nó trong mạng của mình thì nó được áp dụng hai lần và loss bị sai, mà không có thông báo lỗi nào.

**Đếm tham số.** MNIST là một bộ dữ liệu gồm các ảnh xám nhỏ chụp chữ số viết tay, mỗi ảnh $$28 \times 28 = 784$$ pixel. Một MLP cho nó có thể có 784 đầu vào, 128 nơ-ron ẩn và 10 đầu ra, mỗi chữ số một đầu ra. Mỗi nơ-ron ẩn có 784 trọng số và một bias, nên mạng có $$784 \cdot 128 + 128 = 100{,}480$$ tham số ở lớp thứ nhất và $$128 \cdot 10 + 10 = 1{,}290$$ ở lớp thứ hai: tổng cộng 101,770. Khoảng 99% trong số đó nằm ở lớp thứ nhất.

**Xem một mạng học.** Với XOR, ta đã chọn trọng số bằng tay. Trong thực tế, gradient descent tìm ra chúng. Dưới đây, một mạng nhỏ học cách tách hai lớp điểm trong mặt phẳng, trên ba tập dữ liệu nhỏ tự tạo.

<figure class="nb-fig">
<div class="nb-widget" data-widget="neural-net" data-config='{"data":"circles","hidden":4,"activation":"tanh","lr":0.5}'></div>
<figcaption>Thử xem: một mạng 2 → m → 1 (2 đầu vào, m nơ-ron ẩn, 1 đầu ra) được huấn luyện trực tiếp bằng gradient descent trên loss cross-entropy. Bấm nút Huấn luyện và xem hai vùng màu, nơi mạng dự đoán lớp này hoặc lớp kia, uốn quanh dữ liệu ra sao. Sau đó đặt m = 2 với dữ liệu hình tròn: mạng không còn vẽ được một ranh giới khép kín quanh tâm. Hoặc quay lại m = 4 và chuyển sang ReLU: ranh giới giờ gồm các đoạn thẳng. Với ReLU, kéo learning rate (độ dài bước) lên mức cao nhất rồi bấm Đặt lại và Huấn luyện: loss giảm, vọt lên sau khoảng 25 epoch (số lượt đi qua toàn bộ dữ liệu) rồi lại giảm xuống.</figcaption>
</figure>

Các bài sau dùng lại khối cơ bản này. Trong một [[CNN|mạng tích chập]], các nơ-ron của một lớp dùng cùng bộ trọng số tại mọi vị trí của ảnh. Một [[RNN|mạng hồi quy]] dùng cùng bộ trọng số ở mọi bước của một chuỗi. [[Transformer]], mạng đứng sau các mô hình ngôn ngữ ngày nay, là một chồng các khối. Mỗi khối chứa một MLP được áp dụng riêng cho từng token (một mẩu văn bản, cỡ một từ), và MLP này chiếm khoảng hai phần ba số tham số của khối.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một MLP có 20 đầu vào, một lớp ẩn 64 nơ-ron và 3 đầu ra thì có bao nhiêu tham số?</summary>

Lớp thứ nhất: $$20 \cdot 64 + 64 = 1{,}344$$ (trọng số cộng bias). Lớp thứ hai: $$64 \cdot 3 + 3 = 195$$. Tổng cộng: $$1{,}539$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mạng ReLU có độ rộng $$n = 256$$ ở mọi lớp. Phương sai trọng số $$\sigma^2$$ bằng bao nhiêu thì phương sai của tín hiệu không đổi từ lớp này sang lớp sau, và nếu dùng $$\sigma^2 = 1/n$$ thì sau 50 lớp chuyện gì xảy ra?</summary>

Khởi tạo He, $$\sigma^2 = 2/n = 1/128$$, làm hệ số mỗi lớp $$n\sigma^2/2$$ đúng bằng 1. Với $$\sigma^2 = 1/n$$, hệ số này là $$1/2$$, nên sau 50 lớp phương sai đã bị nhân với $$(1/2)^{50} \approx 10^{-15}$$ (xem [Khởi tạo](#weight-initialization)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mạng ReLU $$2 \to m \to 1$$ phải tách các điểm nằm trong một hình tròn khỏi vành khuyên bao quanh chúng. Vì sao $$m = 2$$ không làm được?</summary>

Hãy bắt đầu ở tâm, nơi mạng phải trả lời "bên trong", rồi đi thẳng ra ngoài. Để đúng với vành khuyên, câu trả lời phải đổi thành "bên ngoài" theo mọi hướng bạn có thể đi.

Dọc theo một đường thẳng, phần đóng góp của một nơ-ron ẩn vào đầu ra (ReLU của nó nhân với trọng số đầu ra) hoặc không bao giờ giảm, hoặc không bao giờ tăng, vì ReLU phẳng ở một phía và có một độ dốc cố định ở phía kia. Nếu nó đẩy đầu ra về phía "bên ngoài" khi bạn đi theo một hướng, nó không thể làm vậy khi bạn đi theo hướng ngược lại. Vì vậy mỗi nơ-ron chỉ giúp được ở nhiều nhất một nửa số hướng. Hai nửa luôn bỏ sót ít nhất một hướng: kể cả khi chúng đối diện nhau hoàn toàn, không nửa nào chứa hướng đi dọc theo đường phân chia giữa chúng. Theo một hướng bị bỏ sót, bạn đi ra xuyên qua vành khuyên mà câu trả lời không đổi, nên vùng quanh tâm không bao giờ khép kín. Ba nơ-ron có thể khép kín nó bằng một tam giác, và nhiều nơ-ron hơn cho một đa giác nhiều cạnh hơn, gần với hình tròn hơn.

</details>

## Tìm hiểu thêm {#learn-more}

- [CS231n course notes](https://cs231n.github.io/): "Neural Networks Part 1: Setting up the Architecture" (nơ-ron, lớp, khả năng biểu diễn).
- [Deep Learning book](https://www.deeplearningbook.org/): chương 6 (Deep Feedforward Networks); mục 6.1 giải XOR bằng đúng các trọng số ở trên.
- [3Blue1Brown, Neural Networks](https://www.3blue1brown.com/topics/neural-networks): chương 1, "But what is a neural network?".
- [Understanding Deep Learning](https://udlbook.github.io/udlbook/): chương 3 (Shallow neural networks) và chương 4 (Deep neural networks), với những hình minh họa rất hay về mạng ReLU như các hàm tuyến tính từng khúc.
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): tự xây một mô hình ngôn ngữ dùng MLP từ đầu, trong các bài giảng về "makemore", một chương trình đặt ra những cái tên mới theo từng chữ cái.
