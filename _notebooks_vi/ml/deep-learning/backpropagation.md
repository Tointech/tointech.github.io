---
title: Backpropagation
author: Claude (AI)
subtitle: "Lan truyền ngược"
status: seed
updated: 2026-12-25
order: 3
tags: [deep-learning, optimization]
---
> **Vì sao quan trọng?** [[Gradient Descent]] cần đạo hàm của loss theo *từng* trọng số, mà một mạng hiện đại có từ hàng triệu đến hàng tỉ trọng số. Backpropagation (lan truyền ngược) tính tất cả các đạo hàm này trong một lượt đi ngược, với chi phí chỉ khoảng gấp đôi một lượt xuôi. Về bản chất nó chỉ là [[Chain Rule]] áp dụng theo một thứ tự khéo léo, và đó chính là việc mọi framework deep learning làm khi bạn gọi `loss.backward()`.

**Cần biết trước:** [[Chain Rule]] · [[Gradients]] · [[Jacobian]] · [[Neural Networks]] · [[Stochastic Gradient Descent]]<br>**Đọc tiếp:** [[Initialization and Normalization]] · [[Residual Connections]] · [[RNN]] · [[Transformer]] · [[PyTorch Essentials]]
{: .nb-path}

## Gradient chảy ngược qua một đồ thị {#gradients-flow-backwards-through-a-graph}
Hãy viết phép tính dưới dạng một **đồ thị**: đầu vào và trọng số đi qua các phép toán đơn giản (nhân, cộng, ReLU, ...) để ra một con số duy nhất là loss. Lượt xuôi (forward pass) tính và *lưu lại* giá trị tại mọi nút.

Sau đó, lượt ngược (backward pass) trả lời câu hỏi sau cho mọi nút: "nếu giá trị này tăng lên một chút, loss sẽ tăng bao nhiêu?". Nó bắt đầu từ loss (gradient của loss theo chính nó bằng 1) và đi ngược lại trên đồ thị. Mỗi nút nhận một gradient từ phía trên (gradient **thượng nguồn**, upstream), nhân nó với đạo hàm **cục bộ** của chính mình, rồi chuyển kết quả xuống các đầu vào. Không nút nào cần biết gì về phần còn lại của mạng: chính vì mọi việc đều cục bộ mà backprop đơn giản và nhanh.

Vài quy tắc cục bộ sau đây đủ dùng cho hầu hết những gì bạn sẽ gặp:

- **cộng** $$z = a + b$$: chuyển nguyên gradient thượng nguồn cho cả hai đầu vào;
- **nhân** $$z = a b$$: gửi $$\text{upstream} \times b$$ cho $$a$$ và $$\text{upstream} \times a$$ cho $$b$$ (nó hoán đổi hai đầu vào);
- **ReLU** $$z = \max(0, a)$$: cho gradient đi qua nếu $$a > 0$$, ngược lại thì chặn nó (gửi 0);
- **rẽ nhánh** (fan-out): nếu một giá trị đi vào nhiều nút, các gradient từ những nút đó quay về sẽ được *cộng* lại.

Vì vậy, một trọng số hay một giá trị được dùng ở nhiều chỗ (trọng số dùng chung, đầu vào của một khối residual) sẽ nhận *tổng* các gradient của nó. Trong code, gradient được cộng dồn bằng `+=`, và đó cũng là lý do PyTorch cần gọi `optimizer.zero_grad()` ở mỗi bước.

## Tính tay backprop trên một mạng nhỏ {#backprop-on-a-tiny-network-by-hand}
Lấy mạng nhỏ $$\hat y = w_2 \, \mathrm{ReLU}(w_1 x + b_1)$$ (widget bên dưới vẽ đúng đồ thị này) với đầu vào $$x = 2$$, mục tiêu $$y = 2.5$$, trọng số $$w_1 = 1.5$$, $$w_2 = 0.5$$ và bias $$b_1 = 0$$.

**Lượt xuôi** (lưu mọi giá trị):

- $$z = w_1 x + b_1 = 1.5 \cdot 2 + 0 = 3$$.
- $$h = \mathrm{ReLU}(z) = 3$$.
- $$\hat y = w_2 h = 0.5 \cdot 3 = 1.5$$.
- $$L = \tfrac12 (\hat y - y)^2 = \tfrac12 (1.5 - 2.5)^2 = 0.5$$.

**Lượt ngược** (mỗi dòng = gradient thượng nguồn × đạo hàm cục bộ):

- $$\partial L / \partial \hat y = \hat y - y = -1$$.
- $$\partial L / \partial w_2 = (-1) \cdot h = -3$$ và $$\partial L / \partial h = (-1) \cdot w_2 = -0.5$$ (nút nhân hoán đổi hai đầu vào)
- $$\partial L / \partial z = (-0.5) \cdot 1 = -0.5$$ (ReLU đang hoạt động vì $$z = 3 > 0$$), và $$\partial L / \partial b_1 = \partial L / \partial z = -0.5$$ (nút cộng chuyển nguyên gradient đi)
- $$\partial L / \partial w_1 = (-0.5) \cdot x = -1$$ và $$\partial L / \partial x = (-0.5) \cdot w_1 = -0.75$$.

**Kiểm tra bằng số.** Nhích $$w_1$$ lên $$1.501$$: khi đó $$\hat y = 0.5 \cdot 3.002 = 1.501$$ và $$L = \tfrac12 (0.999)^2 = 0.4990005$$, tức thay đổi $$-0.0009995 \approx -1 \times 0.001$$. Khớp. Mỗi khi tự cài đặt một lượt ngược, hãy chạy phép kiểm tra này trên vài trọng số, tốt nhất là với sai phân trung tâm $$(L(w + \epsilon) - L(w - \epsilon))/(2\epsilon)$$ (widget có hiển thị giá trị này cho $$w_1$$).

**Dùng kết quả.** Một bước gradient descent với $$\eta = 0.1$$ cho $$w_1 = 1.5 + 0.1 = 1.6$$, $$b_1 = 0 + 0.05 = 0.05$$ và $$w_2 = 0.5 + 0.3 = 0.8$$. Bây giờ $$z = 1.6 \cdot 2 + 0.05 = 3.25$$, $$\hat y = 0.8 \cdot 3.25 = 2.6$$ và $$L = \tfrac12 (0.1)^2 = 0.005$$, giảm từ 0.5. Hãy để ý cách chia việc: backprop chỉ tính gradient; còn cập nhật trọng số thế nào là việc của optimizer ([[Gradient Descent]], [[Adam]]).

<figure class="nb-fig">
<div class="nb-widget" data-widget="backprop" data-config='{"x":2,"w1":1.5,"b1":0,"w2":0.5,"y":2.5,"backward":true}'></div>
<figcaption>Thử xem: đồ thị tính toán của ŷ = w₂·ReLU(w₁x + b₁) với loss L = ½(ŷ − y)². Ô xanh lá là giá trị lượt xuôi (từ trái sang phải), ô cam là gradient ∂L/∂(·) của lượt ngược (từ phải sang trái); bấm vào một cạnh để thấy con số màu cam của nó được viết thành gradient thượng nguồn × đạo hàm cục bộ. Kéo b₁ về âm cho đến khi ReLU tắt, và quan sát gradient của w₁ và b₁ rơi về 0.</figcaption>
</figure>

## Quy tắc chuỗi trên một đồ thị {#the-chain-rule-on-a-graph}
Gọi $$v$$ là một giá trị trung gian bất kỳ, và $$c_1, \dots, c_k$$ là các nút dùng đến nó. Quy tắc chuỗi cho hàm nhiều biến cho ta

$$
\frac{\partial L}{\partial v} = \sum_{j=1}^{k} \frac{\partial L}{\partial c_j} \, \frac{\partial c_j}{\partial v} .
$$

Backprop tính biểu thức này cho mọi nút, duyệt các nút theo **thứ tự tô-pô ngược** (mỗi nút được xét sau tất cả các nút dùng đến nó), để mỗi $$\partial L / \partial c_j$$ đã sẵn sàng khi cần. Mỗi nút chỉ được xét một lần, nên lượt ngược chỉ tốn gấp một hằng số nhỏ so với lượt xuôi (khoảng 2× số FLOP với phép nhân ma trận, như sẽ thấy ở dưới).

## Tích vector–Jacobian {#vectorjacobian-products}
Các nút thật nhận vào và trả ra vector, nên viết lại quy tắc đó dưới dạng ma trận sẽ tiện hơn. Một nút ánh xạ $$x \in \mathbb{R}^{n}$$ thành $$y = f(x) \in \mathbb{R}^{m}$$. [[Jacobian]] của nó, $$J = \partial y / \partial x$$, là ma trận $$m \times n$$ với các phần tử $$J_{ij} = \partial y_i / \partial x_j$$. Với loss vô hướng $$L$$, quy tắc chuỗi cho một tọa độ đầu vào là

$$
\frac{\partial L}{\partial x_j} = \sum_{i=1}^{m} \frac{\partial L}{\partial y_i} \, \frac{\partial y_i}{\partial x_j} ,
$$

và xếp chồng mọi $$j$$ lại ta được

$$
\frac{\partial L}{\partial x} = J^\top \frac{\partial L}{\partial y} .
$$

Đây là một **tích vector–Jacobian** (vector–Jacobian product, VJP): gradient thượng nguồn (một vector) nhân với Jacobian của nút. Một mạng $$K$$ lớp xâu chuỗi các tích này lại,

$$
\frac{\partial L}{\partial x} = J_1^\top J_2^\top \cdots J_K^\top \, \frac{\partial L}{\partial y_K} ,
$$

và backprop tính tích này từ bên phải. Khi đó mỗi bước là một ma trận nhân với một *vector*; nếu tính từ bên trái, ta sẽ phải nhân các *ma trận* Jacobian với nhau, tốn kém hơn rất nhiều.

Điểm mấu chốt trong thực tế: **Jacobian không bao giờ được tạo ra thật sự.** Mỗi phép toán chỉ cần một hàm nhận gradient thượng nguồn và trả về VJP. Với ReLU trên một vector 4,096 chiều, $$J$$ sẽ là một ma trận đường chéo 4,096 × 4,096 (16.8 triệu phần tử, nhiều nhất 4,096 phần tử khác 0); trong khi VJP của nó chỉ là "nhân từng phần tử với $$\mathbb{1}[z > 0]$$". Với ánh xạ tuyến tính $$y = W x$$, $$J = W$$ và VJP là $$W^\top \delta$$. Mọi phép toán trong framework đều đi kèm đúng một hàm backward như vậy; các quy tắc cục bộ ở [mục đầu tiên](#gradients-flow-backwards-through-a-graph) (cộng, nhân, ReLU) chính là VJP của những nút nhỏ.

## Một lớp dense: theo dõi kích thước {#a-dense-layer-shape-bookkeeping}
Với $$z = W h + b$$, trong đó $$W \in \mathbb{R}^{m \times n}$$ và gradient thượng nguồn $$\delta = \partial L / \partial z \in \mathbb{R}^{m}$$, hãy viết ra một tọa độ: $$z_i = \sum_j W_{ij} h_j + b_i$$. Trọng số $$W_{ij}$$ chỉ xuất hiện trong $$z_i$$, với độ dốc $$h_j$$; đầu vào $$h_j$$ xuất hiện trong mọi $$z_i$$, với độ dốc $$W_{ij}$$. Do đó

$$
\frac{\partial L}{\partial W_{ij}} = \delta_i \, h_j , \qquad \frac{\partial L}{\partial h_j} = \sum_i \delta_i W_{ij} ,
$$

và viết dưới dạng ma trận là

$$
\frac{\partial L}{\partial W} = \delta \, h^\top \ (m \times n), \qquad \frac{\partial L}{\partial b} = \delta \ (m), \qquad \frac{\partial L}{\partial h} = W^\top \delta \ (n) .
$$

Gradient luôn có cùng kích thước với biến tương ứng, và chỉ riêng điều đó gần như đã quyết định luôn các công thức: cách duy nhất để tạo một ma trận $$m \times n$$ từ $$\delta$$ ($$m$$) và $$h$$ ($$n$$) là tích ngoài $$\delta h^\top$$. Hãy đọc nó là "lỗi ở đầu ra nhân với mức hoạt động ở đầu vào": một trọng số chỉ thay đổi nhiều khi đầu vào của nó đang hoạt động *và* đầu ra của nó sai. (Phần chứng minh từng phần tử một, kèm hình minh họa, nằm trong [[Matrix Calculus]].)

Với hàm kích hoạt theo từng phần tử $$h = \phi(z)$$, gradient được nhân theo từng phần tử: $$\partial L / \partial z = \partial L / \partial h \odot \phi'(z)$$. Ở lớp trên cùng của một bộ phân loại, softmax và cross-entropy gộp lại thành VJP đơn giản nhất, $$\partial L / \partial \text{logits} = p - y$$ (dự đoán trừ nhãn one-hot, xem [[Softmax]]); vector này là $$\delta$$ đầu tiên của lượt ngược.

**Mini-batch.** Trong code, một batch gồm $$B$$ đầu vào được lưu theo hàng, $$H \in \mathbb{R}^{B \times n}$$, và lớp được viết là $$Z = H W^\top + b$$. Với $$\Delta = \partial L / \partial Z \in \mathbb{R}^{B \times m}$$ (hàng $$r$$ chứa $$\delta$$ của ví dụ $$r$$):

$$
\frac{\partial L}{\partial W} = \Delta^\top H = \sum_{r=1}^{B} \delta_r h_r^\top , \qquad \frac{\partial L}{\partial b} = \sum_{r=1}^{B} \delta_r , \qquad \frac{\partial L}{\partial H} = \Delta W .
$$

Gradient của trọng số là tổng các tích ngoài của từng ví dụ, vì mọi ví dụ đều dùng chung một $$W$$ (lại là rẽ nhánh). Kiểm tra kích thước: $$\Delta^\top H$$ là $$(m \times B)(B \times n) = m \times n$$, và $$\Delta W$$ là $$(B \times m)(m \times n) = B \times n$$.

**Con số "2×" từ đâu ra.** Tích lượt xuôi $$H W^\top$$ tốn khoảng $$2Bnm$$ FLOP. Lượt ngược cần hai tích cùng kích thước, $$\Delta^\top H$$ cho trọng số và $$\Delta W$$ cho đầu vào, nên tốn khoảng $$4Bnm$$: gấp đôi lượt xuôi. Đây chính là nguồn gốc của câu "huấn luyện tốn 6 FLOP cho mỗi tham số trên mỗi token" trong [[FLOPs and Memory of a Transformer]].

## Vì sao đi ngược, và cái giá về bộ nhớ {#why-backwards-and-what-it-costs-in-memory}
Loss là một số vô hướng duy nhất, còn tham số thì rất nhiều. Đi ngược từ đầu ra duy nhất đó cho ta đạo hàm theo mọi tham số chỉ trong một lượt (*reverse-mode* autodiff, vi phân tự động chế độ ngược). Đi xuôi thì cần một lượt cho mỗi tham số (Hình 1). Cái giá phải trả là bộ nhớ: mọi activation của lượt xuôi phải được giữ lại cho đến khi lượt ngược dùng đến. *Activation checkpointing* đổi tính toán lấy bộ nhớ: nó chỉ lưu một phần activation và tính lại phần còn lại trong lượt ngược.

<figure class="nb-fig">
<img src="/assets/img/notebook/backpropagation-forward-vs-reverse-mode.png" alt="Hai bản sao của cùng một đồ thị tính toán, đầu vào a và b ở dưới, c và d ở giữa, e ở trên cùng; các cạnh mang đạo hàm cục bộ dc/da = 1, dc/db = 1, dd/db = 1, de/dc = 2, de/dd = 3. Bản trên: các nút chứa đạo hàm theo b: da/db = 0, db/db = 1, dc/db = 1, dd/db = 1, de/db = 5. Bản dưới: các nút chứa đạo hàm của e: de/de = 1, de/dc = 2, de/dd = 3, de/da = 2, de/db = 5." width="460" loading="lazy">
<figcaption>Hình 1. Hai chế độ trên e = (a + b)(b + 1) tại a = 2, b = 1, với c = a + b và d = b + 1; các ô trên cạnh là đạo hàm cục bộ. Trên: chế độ xuôi khởi đầu tại b; một lượt đi lên cho đạo hàm của mọi nút nhưng chỉ theo b, nên muốn có ∂e/∂a phải chạy thêm một lượt nữa. Dưới: chế độ ngược khởi đầu tại e; một lượt đi xuống cho cùng lúc ∂e/∂a = 2 và ∂e/∂b = 5. Với một loss và hàng triệu tham số, chế độ ngược cần một lượt, trong khi chế độ xuôi cần hàng triệu lượt.
<span class="nb-credit">Nguồn: Christopher Olah (2015), <a href="https://colah.github.io/posts/2015-08-Backprop/">Calculus on Computational Graphs: Backpropagation</a>, mục "Computational Victories" (hai hình xếp chồng).</span></figcaption>
</figure>

Chính những activation được lưu lại này, chứ không phải trọng số, thường chiếm phần lớn bộ nhớ khi huấn luyện; xem [[FLOPs and Memory of a Transformer]]. Gradient cũng có thể rất nhỏ, đó là lý do [[Mixed-Precision Training]] nhân loss lên để gradient fp16 không bị làm tròn về 0.

## Gradient biến mất và gradient bùng nổ {#vanishing-and-exploding-gradients}
Với một mạng sâu thông thường $$h^{(\ell)} = \phi(W^{(\ell)} h^{(\ell-1)})$$, Jacobian của mỗi lớp là $$J_\ell = \mathrm{diag}\big(\phi'(z^{(\ell)})\big) W^{(\ell)}$$, và gradient đến được lớp đầu tiên là tích của tất cả chúng, như trong chuỗi VJP ở trên. Nếu mỗi thừa số làm chuẩn (norm) của gradient thay đổi khoảng $$\rho$$ lần, thì sau $$K$$ lớp hệ số đó là $$\rho^K$$: với 50 lớp, $$0.9^{50} \approx 0.005$$ còn $$1.1^{50} \approx 117$$. Sigmoid còn làm tình hình tệ hơn, vì $$\sigma'(z) \le \tfrac14$$: mười lớp sigmoid có thể làm gradient co lại $$4^{-10} \approx 10^{-6}$$ lần.

Mọi cách chữa đều nhắm tới $$\rho \approx 1$$: [[ReLU]] có độ dốc đúng bằng 1 ở vùng hoạt động; khởi tạo He chọn thang đo trọng số sao cho hệ số mỗi lớp trung bình bằng 1 (chứng minh trong [[Neural Networks]]); chuẩn hóa (normalization) điều chỉnh lại thang đo của activation ở mọi lớp ([[Initialization and Normalization]]). [[Residual Connections]] thì thay đổi chính Jacobian: với $$y = x + f(x)$$,

$$
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} + J_f^\top \frac{\partial L}{\partial y} ,
$$

nên gradient thượng nguồn luôn đến được $$x$$ nguyên vẹn qua số hạng đồng nhất, dù $$J_f$$ nhỏ đến đâu.

Mạng hồi quy được huấn luyện bằng *backpropagation through time* (BPTT): trải vòng lặp ra theo chiều dài chuỗi rồi backprop qua đồ thị đã trải ra. Vì vậy trong một [[RNN]], *cùng một* ma trận được nhân vào ở mọi bước thời gian, nên gradient biến đổi như các lũy thừa của ma trận đó, và lớn lên hay co lại tùy theo độ lớn của [[Eigenvalues|trị riêng]] lớn nhất của nó.

Cách tiêu chuẩn để chặn gradient bùng nổ, ở cả RNN lẫn Transformer, là **gradient clipping** (cắt gradient): nếu chuẩn của toàn bộ gradient vượt quá một ngưỡng, ta co gradient lại cho chuẩn đúng bằng ngưỡng đó trước khi cập nhật (công thức nằm trong bài [[RNN]], cách dùng nằm trong bài [[Debugging Training]]).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với $$\hat y = w_2 \, \mathrm{ReLU}(w_1 x + b_1)$$ và $$L = \tfrac12 (\hat y - y)^2$$, lấy $$x = 1$$, $$y = 1$$, $$w_1 = 2$$, $$b_1 = 0$$, $$w_2 = 1$$. Hãy tính $$\partial L / \partial w_2$$ và $$\partial L / \partial w_1$$.</summary>

Lượt xuôi: $$z = 2$$, $$h = 2$$, $$\hat y = 2$$, $$L = 0.5$$. Lượt ngược: $$\partial L / \partial \hat y = 2 - 1 = 1$$, nên $$\partial L / \partial w_2 = 1 \cdot h = 2$$ và $$\partial L / \partial h = 1 \cdot w_2 = 1$$. ReLU đang hoạt động ($$z > 0$$), nên $$\partial L / \partial z = 1$$ và $$\partial L / \partial w_1 = 1 \cdot x = 1$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao ta tính đạo hàm theo chiều ngược, từ loss trở về, chứ không theo chiều xuôi từ đầu vào?</summary>

Chỉ có một loss vô hướng nhưng lại có rất nhiều tham số. Một lượt ngược từ loss cho đạo hàm theo mọi tham số cùng lúc, còn một lượt xuôi chỉ cho đạo hàm theo một đầu vào, nên chế độ xuôi cần một lượt cho mỗi tham số (xem [Vì sao đi ngược, và cái giá về bộ nhớ](#why-backwards-and-what-it-costs-in-memory)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một vòng lặp huấn luyện PyTorch gọi `loss.backward()` và `optimizer.step()` ở mỗi bước nhưng không bao giờ gọi `optimizer.zero_grad()`. Chuyện gì sẽ xảy ra?</summary>

Framework cộng dồn gradient bằng `+=`, nên gradient của mỗi bước bị cộng vào tất cả các gradient trước đó. Bước cập nhật khi đó dùng tổng của mọi gradient cũ thay vì gradient hiện tại, và quá trình huấn luyện sớm trở nên thất thường.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Giá trị $$v = 2$$ đi vào hai nút, $$c_1 = 3v$$ và $$c_2 = v^2$$. Nếu $$\partial L / \partial c_1 = 1$$ và $$\partial L / \partial c_2 = 0.5$$ thì $$\partial L / \partial v$$ bằng bao nhiêu?</summary>

Khi một giá trị rẽ nhánh, gradient từ các nhánh được cộng lại:

$$
\frac{\partial L}{\partial v} = 1 \cdot 3 + 0.5 \cdot 2v = 3 + 2 = 5 .
$$

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao huấn luyện mạng trên một batch tốn bộ nhớ hơn nhiều so với chạy suy luận trên chính batch đó?</summary>

Lượt ngược cần các giá trị lượt xuôi của mọi lớp (ví dụ $$h$$ trong $$\partial L / \partial W = \delta h^\top$$), nên mọi activation phải được giữ lại cho đến khi lượt ngược dùng đến. Khi suy luận, mỗi activation có thể bỏ đi ngay khi lớp sau đã đọc xong. Activation checkpointing đổi phần bộ nhớ này lấy việc tính lại.

</details>

## Tìm hiểu thêm {#learn-more}
- [colah, Calculus on Computational Graphs: Backpropagation](https://colah.github.io/posts/2015-08-Backprop/): vì sao chế độ ngược thắng chế độ xuôi, với các hình vẽ đồ thị rất rõ ràng.
- [CS231n course notes](https://cs231n.github.io/): "Backpropagation, Intuitions" (quy tắc cho các cổng cộng/nhân/max và cách tính theo từng giai đoạn).
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): bài giảng 1 tự xây micrograd, một engine autograd nhỏ, từ đầu; bài giảng "becoming a backprop ninja" làm lại việc đó bằng tay cho một MLP.
- [3Blue1Brown, Neural Networks](https://www.3blue1brown.com/topics/neural-networks): các chương "Backpropagation, intuitively" và "Backpropagation calculus".
- [Deep Learning book](https://www.deeplearningbook.org/): chương 6, mục 6.5 (Back-Propagation and Other Differentiation Algorithms).
