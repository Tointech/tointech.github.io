---
title: Backpropagation
subtitle: "Lan truyền ngược"
updated: 2027-01-02
order: 3
tags: [deep-learning, optimization]
---
> **Vì sao quan trọng?** [[Gradient Descent]] cần đạo hàm của loss theo *từng* trọng số, mà một mạng hiện đại có từ hàng triệu đến hàng tỉ trọng số. Việc tính loss từ đầu vào gọi là **lượt xuôi** (forward pass). Sau đó backpropagation (lan truyền ngược) tính tất cả các đạo hàm trong một **lượt ngược** (backward pass), từ loss ngược về đầu vào, với chi phí chỉ khoảng gấp đôi lượt xuôi. Nó chính là [[Chain Rule]], áp dụng từng bước một. Trong PyTorch, thư viện được dùng nhiều nhất cho mạng nơ-ron, nó chạy khi bạn gọi `loss.backward()`.

**Cần biết trước:** [[Chain Rule]] · [[Gradients]] · [[Jacobian]] · [[Neural Networks]] · [[Stochastic Gradient Descent]]<br>**Đọc tiếp:** [[Initialization and Normalization]] · [[Residual Connections]] · [[RNN]] · [[Transformer]] · [[PyTorch Essentials]]
{: .nb-path}

## Gradient chảy ngược qua một đồ thị {#gradients-flow-backwards-through-a-graph}
Một mạng tính loss bằng một chuỗi các phép toán đơn giản: nhân, cộng, ReLU và tương tự. Hãy vẽ mỗi phép toán thành một điểm (một **nút**) và nối nó bằng mũi tên với các phép toán dùng kết quả của nó. Hình vẽ này gọi là **đồ thị tính toán** (computation graph). Đầu vào và trọng số đi vào ở một đầu, và một con số duy nhất, loss, đi ra ở đầu kia. Lượt xuôi tính giá trị tại mọi nút và *lưu lại* chúng.

Sau đó, lượt ngược trả lời một câu hỏi cho mọi giá trị: "nếu giá trị này tăng lên một chút, loss sẽ tăng bao nhiêu?". Đó là đạo hàm của loss theo giá trị này, và ta gọi nó là **gradient** của giá trị đó. Lượt ngược bắt đầu từ loss. Gradient của chính loss bằng 1, vì khi loss tăng 0.01 thì loss tăng 0.01. Từ đó nó đi ngược theo các mũi tên, và mọi nút đều làm ba việc như nhau:

1. Nhận gradient của đầu ra của mình. Nó gọi là gradient **thượng nguồn** (upstream).
2. Nhân nó với đạo hàm **cục bộ** (local) của chính mình, tức là đầu ra của nút thay đổi bao nhiêu khi đầu vào thay đổi.
3. Chuyển kết quả cho các đầu vào của mình.

Một nút chỉ cần gradient thượng nguồn và các giá trị đã lưu của chính nó, không cần biết gì về phần còn lại của mạng. Vì vậy một thư viện có thể dựng lượt ngược của bất kỳ mạng nào từ vài quy tắc nhỏ, mỗi phép toán một quy tắc:

- **cộng** $$z = a + b$$: nếu $$a$$ hoặc $$b$$ tăng 0.01 thì $$z$$ tăng 0.01. Các đạo hàm cục bộ bằng 1, nên cả hai đầu vào nhận nguyên gradient thượng nguồn.
- **nhân** $$z = a b$$: với $$a = 2$$ và $$b = 5$$, tăng $$a$$ thêm 0.01 làm $$z$$ tăng 0.05. Đạo hàm cục bộ theo $$a$$ là $$b$$, và theo $$b$$ là $$a$$. Vậy $$a$$ nhận $$\text{upstream} \times b$$ và $$b$$ nhận $$\text{upstream} \times a$$.
- **ReLU** $$z = \max(0, a)$$: với $$a > 0$$, đạo hàm cục bộ bằng 1, nên gradient đi qua nguyên vẹn. Với $$a < 0$$, nó bằng 0, nên đầu vào nhận 0.
- **rẽ nhánh** (fan-out): nếu một giá trị được nhiều nút dùng, nó làm loss thay đổi qua từng nút đó, nên các gradient quay về được *cộng* lại.

Quy tắc cuối cùng quan trọng khi viết code. PyTorch cộng mỗi gradient mới vào gradient đã lưu (`+=`), để một trọng số được dùng ở nhiều chỗ nhận được tổng. Nhưng nó cũng giữ lại gradient của bước huấn luyện trước, nên bạn phải đặt chúng về 0 bằng `optimizer.zero_grad()` ở mỗi bước.

## Tính tay backprop trên một mạng nhỏ {#backprop-on-a-tiny-network-by-hand}
Lấy mạng nhỏ $$\hat y = w_2 \, \mathrm{ReLU}(w_1 x + b_1)$$ (widget bên dưới vẽ đúng đồ thị này). Nó có một đầu vào $$x$$, một nơ-ron ẩn với trọng số $$w_1$$ và bias $$b_1$$, và một trọng số đầu ra $$w_2$$. Ta chọn đầu vào $$x = 2$$ và đáp án đúng (gọi là **mục tiêu**) $$y = 2.5$$. Các trọng số hiện tại là $$w_1 = 1.5$$ và $$w_2 = 0.5$$, còn bias là $$b_1 = 0$$. Loss $$L$$ là một nửa bình phương sai số.

**Lượt xuôi** (lưu mọi giá trị):

- $$z = w_1 x + b_1 = 1.5 \cdot 2 + 0 = 3$$.
- $$h = \mathrm{ReLU}(z) = 3$$.
- $$\hat y = w_2 h = 0.5 \cdot 3 = 1.5$$.
- $$L = \tfrac12 (\hat y - y)^2 = \tfrac12 (1.5 - 2.5)^2 = 0.5$$.

**Lượt ngược** (mỗi gradient = gradient thượng nguồn × đạo hàm cục bộ). Ta viết $$\partial L / \partial w_2$$ cho gradient của $$w_2$$, và tương tự cho các giá trị khác.

- **Loss.** Đạo hàm của $$\tfrac12 (\hat y - y)^2$$ theo $$\hat y$$ là $$\hat y - y$$, nên $$\partial L / \partial \hat y = 1.5 - 2.5 = -1$$.
- **Tích $$w_2 h$$.** Gradient thượng nguồn là −1. Theo quy tắc nhân, $$\partial L / \partial w_2 = (-1) \cdot h = (-1) \cdot 3 = -3$$ và $$\partial L / \partial h = (-1) \cdot w_2 = (-1) \cdot 0.5 = -0.5$$.
- **ReLU.** Đầu vào $$z = 3$$ của nó dương, nên gradient đi qua nguyên vẹn: $$\partial L / \partial z = -0.5$$.
- **Tổng $$w_1 x + b_1$$.** Quy tắc cộng chuyển −0.5 cho cả hai số hạng, nên $$\partial L / \partial b_1 = -0.5$$, và tích $$w_1 x$$ cũng nhận −0.5.
- **Tích $$w_1 x$$.** Theo quy tắc nhân, $$\partial L / \partial w_1 = (-0.5) \cdot x = (-0.5) \cdot 2 = -1$$ và $$\partial L / \partial x = (-0.5) \cdot w_1 = (-0.5) \cdot 1.5 = -0.75$$.

**Kiểm tra bằng số.** Ta đã tìm được $$\partial L / \partial w_1 = -1$$. Vậy nếu $$w_1$$ tăng 0.001, loss phải giảm khoảng 0.001. Hãy thử: với $$w_1 = 1.501$$, ta có $$z = 1.501 \cdot 2 = 3.002$$, rồi $$\hat y = 0.5 \cdot 3.002 = 1.501$$ và $$L = \tfrac12 (1.501 - 2.5)^2 = \tfrac12 (-0.999)^2 = 0.4990005$$. Trước đó loss là 0.5, nên nó thay đổi $$-0.0009995$$, rất gần −0.001.

Mỗi khi tự viết một lượt ngược, hãy chạy phép kiểm tra này trên vài trọng số. Chính xác hơn là dịch trọng số một khoảng nhỏ $$\epsilon$$ lên và xuống rồi so sánh hai loss, $$(L(w + \epsilon) - L(w - \epsilon))/(2\epsilon)$$. Cách này gọi là **sai phân trung tâm** (centred difference), và widget hiển thị nó cho $$w_1$$.

**Dùng kết quả.** Gradient descent lấy mỗi trọng số trừ đi gradient nhân với learning rate $$\eta$$. Với $$\eta = 0.1$$:

- $$w_1 = 1.5 - 0.1 \cdot (-1) = 1.6$$
- $$b_1 = 0 - 0.1 \cdot (-0.5) = 0.05$$
- $$w_2 = 0.5 - 0.1 \cdot (-3) = 0.8$$

Bây giờ $$z = 1.6 \cdot 2 + 0.05 = 3.25$$ và $$\hat y = 0.8 \cdot 3.25 = 2.6$$, gần mục tiêu 2.5 hơn nhiều. Loss là $$L = \tfrac12 (2.6 - 2.5)^2 = 0.005$$, giảm từ 0.5. Backpropagation chỉ tính gradient. Dùng chúng để thay đổi trọng số thế nào là việc của optimizer, chẳng hạn [[Gradient Descent]] hoặc [[Adam]].

<figure class="nb-fig">
<div class="nb-widget" data-widget="backprop" data-config='{"x":2,"w1":1.5,"b1":0,"w2":0.5,"y":2.5,"backward":true}'></div>
<figcaption>Thử xem: đồ thị tính toán của ŷ = w₂·ReLU(w₁x + b₁) với loss L = ½(ŷ − y)². Ô xanh lá là giá trị lượt xuôi (từ trái sang phải), ô cam là gradient ∂L/∂(·) của lượt ngược (từ phải sang trái); bấm vào một cạnh để thấy con số màu cam của nó được viết thành gradient thượng nguồn × đạo hàm cục bộ. Kéo b₁ xuống cho đến khi w₁x + b₁ âm. Khi đó ReLU cho ra 0, và gradient của w₁ và b₁ trở thành 0.</figcaption>
</figure>

## Quy tắc chuỗi trên một đồ thị {#the-chain-rule-on-a-graph}
Đây là quy tắc tổng quát đằng sau ví dụ trên. Gọi $$v$$ là một giá trị bất kỳ trong đồ thị, và $$c_1, \dots, c_k$$ là kết quả của $$k$$ nút dùng đến nó. Khi $$v$$ thay đổi, mỗi $$c_j$$ thay đổi, và mỗi $$c_j$$ lại làm loss thay đổi. Quy tắc chuỗi cho hàm nhiều biến cộng các tác động này lại:

$$
\frac{\partial L}{\partial v} = \sum_{j=1}^{k} \frac{\partial L}{\partial c_j} \, \frac{\partial c_j}{\partial v} .
$$

Trong mỗi số hạng, $$\partial L / \partial c_j$$ là gradient thượng nguồn và $$\partial c_j / \partial v$$ là đạo hàm cục bộ. Nếu $$v$$ được hai nút dùng, với gradient thượng nguồn 2 và 3, đạo hàm cục bộ 4 và 1, thì gradient của nó là $$2 \cdot 4 + 3 \cdot 1 = 11$$.

Để dùng công thức này cho $$v$$, ta phải biết trước mọi $$\partial L / \partial c_j$$. Vì vậy backpropagation chỉ xét một nút sau khi đã xét tất cả các nút dùng kết quả của nó. Thứ tự này gọi là **thứ tự tô-pô ngược** (reverse topological order). Mỗi nút được xét một lần, nên lượt ngược tốn khối lượng tính toán tương tự lượt xuôi. Với các lớp gồm phép nhân ma trận, nó tốn khoảng gấp đôi, như ta sẽ đếm ở dưới.

## Tích vector–Jacobian {#vectorjacobian-products}
Trong các mạng thật, phép toán làm việc trên cả vector, chẳng hạn các đầu ra của một lớp. Quy tắc vẫn như cũ: mỗi phần tử đầu vào cộng các phần đóng góp từ mọi phần tử đầu ra phụ thuộc vào nó. Đây là một nút có hai số đầu vào và hai số đầu ra:

$$
y_1 = x_1 + 2 x_2 , \qquad y_2 = 3 x_1 + 4 x_2 .
$$

Giả sử gradient thượng nguồn là $$\partial L / \partial y = (1, 0.5)$$: loss có độ dốc 1 theo $$y_1$$ và 0.5 theo $$y_2$$. Đầu vào $$x_1$$ xuất hiện trong $$y_1$$ với độ dốc 1 và trong $$y_2$$ với độ dốc 3. Đầu vào $$x_2$$ xuất hiện với độ dốc 2 và 4. Vậy

$$
\frac{\partial L}{\partial x_1} = 1 \cdot 1 + 0.5 \cdot 3 = 2.5 , \qquad \frac{\partial L}{\partial x_2} = 1 \cdot 2 + 0.5 \cdot 4 = 4 .
$$

Ma trận cho phép viết tất cả các tổng này cùng một lúc. Tổng quát, một nút biến một vector $$x$$ gồm $$n$$ số thành một vector $$y = f(x)$$ gồm $$m$$ số. Các độ dốc tạo thành một ma trận $$m$$ hàng và $$n$$ cột, gọi là [[Jacobian]] $$J$$. Phần tử $$J_{ij} = \partial y_i / \partial x_j$$ cho biết đầu ra $$i$$ thay đổi bao nhiêu theo đầu vào $$j$$. Trong ví dụ trên, các hàng của nó là $$(1, 2)$$ và $$(3, 4)$$. Quy tắc chuỗi cho một phần tử đầu vào là

$$
\frac{\partial L}{\partial x_j} = \sum_{i=1}^{m} \frac{\partial L}{\partial y_i} \, \frac{\partial y_i}{\partial x_j} .
$$

Công thức này nhân cột $$j$$ của $$J$$ với gradient thượng nguồn. Cột 1 trong ví dụ là $$(1, 3)$$, cho ta $$1 \cdot 1 + 3 \cdot 0.5 = 2.5$$. Các cột của $$J$$ là các hàng của ma trận chuyển vị $$J^\top$$, nên với mọi $$j$$ cùng lúc ta được

$$
\frac{\partial L}{\partial x} = J^\top \frac{\partial L}{\partial y} .
$$

Đây gọi là **tích vector–Jacobian** (vector–Jacobian product, VJP): gradient thượng nguồn, một vector, được nhân với Jacobian của nút. Trong một mạng $$K$$ lớp, gọi $$J_1, \dots, J_K$$ là Jacobian của các lớp và $$y_K$$ là đầu ra của lớp cuối. Áp dụng quy tắc này cho từng lớp, ta được

$$
\frac{\partial L}{\partial x} = J_1^\top J_2^\top \cdots J_K^\top \, \frac{\partial L}{\partial y_K} .
$$

Kết quả không phụ thuộc vào thứ tự nhân, nhưng khối lượng tính toán thì có. Backpropagation bắt đầu từ bên phải, với vector $$\partial L / \partial y_K$$. Khi đó mỗi bước là một ma trận nhân với một *vector*, và kết quả lại là một vector. Nếu bắt đầu từ bên trái, ta sẽ phải nhân các *ma trận* Jacobian với nhau. Nếu mỗi lớp có 1,000 nơ-ron, một ma trận nhân một vector tốn $$1{,}000^2$$ = 1 triệu phép nhân, còn một ma trận nhân một ma trận tốn $$1{,}000^3$$ = 1 tỉ phép nhân.

Trong thực tế, **Jacobian hầu như không bao giờ được tạo ra** dưới dạng ma trận. Mỗi phép toán chỉ cần một hàm nhận gradient thượng nguồn và trả về VJP. Hai ví dụ:

- **ReLU** trên một vector $$z$$ gồm 4,096 số. Mỗi đầu ra chỉ phụ thuộc vào đầu vào ở cùng vị trí, nên $$J$$ sẽ là một ma trận $$4{,}096^2 \approx 16.8$$ triệu phần tử, tất cả bằng 0 trừ các phần tử trên đường chéo. VJP chỉ cần 4,096 phép nhân: mỗi phần tử của gradient thượng nguồn được giữ lại nếu $$z_i > 0$$ và đặt về 0 nếu không.
- **Ánh xạ tuyến tính** $$y = W x$$. Jacobian của nó chính là $$W$$, nên VJP là $$W^\top \delta$$, với $$\delta$$ là gradient thượng nguồn.

Các thư viện như PyTorch có sẵn một hàm ngược như vậy cho mọi phép toán. Các quy tắc cộng, nhân và ReLU ở [mục đầu tiên](#gradients-flow-backwards-through-a-graph) là VJP của những nút rất nhỏ.

## Kích thước trong một lớp dense {#shapes-in-a-dense-layer}
Một **lớp dense** (còn gọi là lớp kết nối đầy đủ hoặc lớp tuyến tính) tính $$z = W h + b$$: mỗi đầu ra dùng mọi đầu vào. Giả sử nó có $$n$$ đầu vào $$h$$ và $$m$$ đầu ra $$z$$, nên $$W$$ có $$m$$ hàng và $$n$$ cột. Gọi gradient thượng nguồn là $$\delta = \partial L / \partial z$$, mỗi đầu ra một số. Đầu ra thứ $$i$$ là $$z_i = \sum_j W_{ij} h_j + b_i$$. Trọng số $$W_{ij}$$ chỉ xuất hiện trong $$z_i$$, ở đó nó được nhân với $$h_j$$. Đầu vào $$h_j$$ xuất hiện trong mọi đầu ra $$z_i$$, được nhân với $$W_{ij}$$. Vậy theo quy tắc nhân và quy tắc rẽ nhánh

$$
\frac{\partial L}{\partial W_{ij}} = \delta_i \, h_j , \qquad \frac{\partial L}{\partial h_j} = \sum_i \delta_i W_{ij} ,
$$

và viết dưới dạng ma trận là

$$
\frac{\partial L}{\partial W} = \delta \, h^\top \ (m \times n), \qquad \frac{\partial L}{\partial b} = \delta \ (m), \qquad \frac{\partial L}{\partial h} = W^\top \delta \ (n) .
$$

Kích thước ghi trong ngoặc. Ma trận $$\delta h^\top$$ là **tích ngoài** (outer product) của hai vector: mỗi phần tử của $$\delta$$ nhân với mỗi phần tử của $$h$$. Với một lớp có hai đầu ra, ba đầu vào, $$\delta = (-1, 2)$$ và $$h = (3, 0, 1)$$, nó là

$$
\delta \, h^\top = \begin{pmatrix} -1 \\ 2 \end{pmatrix} \begin{pmatrix} 3 & 0 & 1 \end{pmatrix} = \begin{pmatrix} -3 & 0 & -1 \\ 6 & 0 & 2 \end{pmatrix} .
$$

Cột giữa bằng 0 vì đầu vào thứ hai bằng 0: những trọng số bị nhân với 0 không ảnh hưởng gì đến loss. Nói chung, một trọng số chỉ nhận gradient lớn nếu đầu vào $$h_j$$ của nó lớn *và* loss nhạy với đầu ra của nó ($$\delta_i$$ lớn). Gradient luôn có cùng kích thước với thứ mà nó thuộc về, ở đây là 2 × 3 như $$W$$, nên đây là một phép kiểm tra tốt khi viết code. (Phần chứng minh từng phần tử một, kèm hình minh họa, nằm trong [[Matrix Calculus]].)

Cần thêm hai quy tắc nữa là đủ cho một MLP:

- **Hàm kích hoạt.** Với $$h = \phi(z)$$, áp dụng riêng cho từng phần tử, mỗi phần tử của gradient thượng nguồn được nhân với độ dốc tại phần tử đó: $$\partial L / \partial z = \partial L / \partial h \odot \phi'(z)$$, trong đó $$\odot$$ nghĩa là nhân theo từng phần tử.
- **Loss của một bộ phân loại.** Lớp cuối cho ra một điểm thô (logit) cho mỗi lớp (class), softmax biến các điểm này thành xác suất $$p$$, và cross-entropy so sánh $$p$$ với mục tiêu $$y$$, bằng 1 ở lớp đúng và bằng 0 ở các lớp khác. Gộp lại, gradient của chúng là $$\partial L / \partial \text{logits} = p - y$$ (xem [[Softmax]]). Với $$p = (0.7, 0.2, 0.1)$$ và lớp thứ hai là lớp đúng, nó bằng $$(0.7, -0.8, 0.1)$$. Vector này là $$\delta$$ đầu tiên của lượt ngược.

**Mini-batch.** Trong code, một lớp xử lý cùng lúc một batch gồm $$B$$ ví dụ. Các đầu vào của chúng là các hàng của một ma trận $$H$$ có $$B$$ hàng và $$n$$ cột, và lớp tính $$Z = H W^\top + b$$. Gradient thượng nguồn giờ cũng là một ma trận, $$\Delta = \partial L / \partial Z$$, có $$B$$ hàng và $$m$$ cột. Hàng $$r$$ của nó chứa $$\delta$$ của ví dụ $$r$$, viết là $$\delta_r$$, và $$h_r$$ là đầu vào của ví dụ $$r$$. Khi đó

$$
\frac{\partial L}{\partial W} = \Delta^\top H = \sum_{r=1}^{B} \delta_r h_r^\top , \qquad \frac{\partial L}{\partial b} = \sum_{r=1}^{B} \delta_r , \qquad \frac{\partial L}{\partial H} = \Delta W .
$$

Gradient của $$W$$ là tổng của các tích ngoài, mỗi ví dụ một tích, vì mọi ví dụ đều dùng chung một $$W$$ (lại là quy tắc rẽ nhánh). Các kích thước khớp nhau: $$\Delta^\top H$$ là $$(m \times B)(B \times n) = m \times n$$, đúng kích thước của $$W$$, và $$\Delta W$$ là $$(B \times m)(m \times n) = B \times n$$, đúng kích thước của $$H$$.

**Vì sao lượt ngược tốn gấp đôi lượt xuôi.** Hãy đếm số FLOP, tức số phép cộng và phép nhân đơn lẻ. Tích lượt xuôi $$H W^\top$$ có $$B \cdot m$$ phần tử, mỗi phần tử cần $$n$$ phép nhân và khoảng $$n$$ phép cộng, nên nó tốn khoảng $$2Bnm$$ FLOP. Lượt ngược cần hai tích cùng cỡ, $$\Delta^\top H$$ cho trọng số và $$\Delta W$$ cho đầu vào. Nó tốn khoảng $$4Bnm$$, gấp đôi. Cả lượt xuôi lẫn lượt ngược là $$6Bnm$$, mà lớp này có $$nm$$ trọng số, nên đó là 6 FLOP cho mỗi trọng số và mỗi ví dụ. Bài [[FLOPs and Memory of a Transformer]] dùng con số này để ước lượng chi phí huấn luyện một mô hình ngôn ngữ.

## Vì sao đi ngược, và cái giá về bộ nhớ {#why-backwards-and-what-it-costs-in-memory}
Quy tắc chuỗi cũng có thể áp dụng theo chiều kia, từ đầu vào đến loss. Khi đó một lượt bắt đầu ở một tham số duy nhất (một trọng số hoặc bias) và tính xem mọi giá trị phía sau, cuối cùng là loss, thay đổi ra sao theo riêng tham số này. Cách này gọi là *chế độ xuôi* (forward mode). Một mạng có một triệu tham số sẽ cần một triệu lượt như vậy. Đi ngược (*chế độ ngược*, reverse mode) bắt đầu từ loss, một con số duy nhất, và một lượt cho ta đạo hàm theo mọi tham số. Hình 1 so sánh hai cách.

Nhược điểm của việc đi ngược là bộ nhớ. Lượt ngược cần các giá trị của lượt xuôi: chẳng hạn gradient của $$W$$ là $$\delta h^\top$$ nên cần $$h$$. Vì vậy đầu ra của mọi lớp, gọi là các **activation**, phải được giữ lại cho đến khi lượt ngược dùng xong. Một phương pháp tên là *activation checkpointing* chỉ lưu một phần trong số đó và tính lại phần còn lại trong lượt ngược. Nó tiết kiệm bộ nhớ và tốn thêm thời gian tính toán.

<figure class="nb-fig">
<img src="/assets/img/notebook/backpropagation-forward-vs-reverse-mode.png" alt="Hai bản sao của cùng một đồ thị tính toán, đầu vào a và b ở dưới, c và d ở giữa, e ở trên cùng; các cạnh mang đạo hàm cục bộ dc/da = 1, dc/db = 1, dd/db = 1, de/dc = 2, de/dd = 3. Bản trên: các nút chứa đạo hàm theo b: da/db = 0, db/db = 1, dc/db = 1, dd/db = 1, de/db = 5. Bản dưới: các nút chứa đạo hàm của e: de/de = 1, de/dc = 2, de/dd = 3, de/da = 2, de/db = 5." width="460" loading="lazy">
<figcaption>Hình 1. Hai chế độ trên e = (a + b)(b + 1) tại a = 2, b = 1, với c = a + b và d = b + 1; các ô trên cạnh là đạo hàm cục bộ. Vì e = c · d với c = 3 và d = 2, ta có ∂e/∂c = d = 2 và ∂e/∂d = c = 3. Trên, chế độ xuôi: một lượt đi lên, bắt đầu từ b, cho đạo hàm của mọi nút nhưng chỉ theo b, nên muốn có ∂e/∂a phải chạy thêm một lượt nữa. Dưới, chế độ ngược: một lượt đi xuống, bắt đầu từ e, cho cả ∂e/∂a = 2 · 1 = 2 lẫn ∂e/∂b = 2 · 1 + 3 · 1 = 5. Giá trị b được cả c và d dùng, nên hai phần đóng góp của nó được cộng lại.
<span class="nb-credit">Nguồn: Christopher Olah (2015), <a href="https://colah.github.io/posts/2015-08-Backprop/">Calculus on Computational Graphs: Backpropagation</a>, mục "Computational Victories" (hai hình xếp chồng).</span></figcaption>
</figure>

Khi huấn luyện, những activation được lưu lại này thường tốn nhiều bộ nhớ hơn trọng số, vì mỗi ví dụ trong batch có activation riêng, còn trọng số chỉ lưu một lần (xem [[FLOPs and Memory of a Transformer]]).

Gradient cũng có thể là những số rất nhỏ. Định dạng số 16 bit fp16, được dùng để tiết kiệm bộ nhớ và thời gian, làm tròn các số nhỏ hơn khoảng $$3 \cdot 10^{-8}$$ về 0. Vì vậy [[Mixed-Precision Training]] trước hết nhân loss với một số lớn, khiến mọi gradient lớn lên cùng một hệ số, rồi chia lại cho số đó trước khi cập nhật.

## Gradient biến mất và gradient bùng nổ {#vanishing-and-exploding-gradients}
Trên đường quay về, gradient được nhân với hết Jacobian này đến Jacobian khác. Giả sử mỗi lớp làm độ dài (chuẩn, norm) của gradient gấp khoảng $$\rho$$ lần. Sau $$K$$ lớp, nó dài gấp $$\rho^K$$ lần, nên trong một mạng sâu, cả những giá trị gần 1 cũng có tác động mạnh. Với 50 lớp, $$0.9^{50} \approx 0.005$$: chỉ 0.5% gradient đến được lớp đầu tiên. Nó **biến mất**, và các lớp đầu hầu như không học. Còn $$1.1^{50} \approx 117$$: gradient **bùng nổ**, và các bước cập nhật cho những lớp đầu trở nên quá lớn.

Điều gì quyết định $$\rho$$? Lấy một mạng có các lớp tính $$h^{(\ell)} = \phi(z^{(\ell)})$$ với $$z^{(\ell)} = W^{(\ell)} h^{(\ell-1)}$$, trong đó $$\ell$$ là số thứ tự của lớp. Jacobian của lớp $$\ell$$ là

$$
J_\ell = \mathrm{diag}\big(\phi'(z^{(\ell)})\big) W^{(\ell)} ,
$$

trong đó $$\mathrm{diag}(\cdot)$$ là ma trận có các độ dốc này trên đường chéo và 0 ở mọi chỗ khác. Vậy $$\rho$$ phụ thuộc vào hai thứ: độ dốc của hàm kích hoạt và độ lớn của trọng số. Độ dốc của sigmoid nhiều nhất là $$\tfrac14$$. Vì vậy qua mười lớp sigmoid, chỉ riêng các độ dốc đã khiến gradient còn lại nhiều nhất $$(\tfrac14)^{10} \approx 10^{-6}$$, một phần triệu.

Ba cách khắc phục phổ biến đều cố giữ $$\rho$$ gần 1:

- [[ReLU]] có độ dốc đúng bằng 1 với đầu vào dương.
- Khởi tạo He chọn độ lớn của các trọng số ngẫu nhiên ban đầu sao cho hệ số của mỗi lớp trung bình bằng 1 ([[Initialization and Normalization]], bài tiếp theo).
- Các lớp chuẩn hóa (normalization) chỉnh lại thang đo của activation ở mọi lớp (cùng bài đó).

[[Residual Connections]] dùng một ý tưởng khác. Một lớp residual tính một phần thay đổi $$f(x)$$ rồi cộng đầu vào của nó vào, $$y = x + f(x)$$. Ở đây $$x$$ được dùng hai lần, một lần trực tiếp và một lần bên trong $$f$$, nên theo quy tắc rẽ nhánh, hai gradient được cộng lại. Với $$J_f$$ là Jacobian của $$f$$:

$$
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} + J_f^\top \frac{\partial L}{\partial y} .
$$

Số hạng thứ nhất chính là gradient thượng nguồn. Nó đến được $$x$$ nguyên vẹn, kể cả khi $$J_f$$ nhỏ đến mức số hạng thứ hai gần như bằng 0.

Một mạng hồi quy, hay [[RNN]], đọc một chuỗi từng bước một và dùng cùng bộ trọng số ở mọi bước. Để huấn luyện nó, các bước được viết nối tiếp nhau thành một đồ thị dài, giống như một mạng có mỗi bước là một lớp, và backpropagation chạy qua đồ thị đó. Cách này gọi là *backpropagation through time* (BPTT). Gradient được nhân với *cùng một* ma trận trọng số ở mọi bước. Nếu [[Eigenvalues|trị riêng]] lớn nhất của ma trận này có độ lớn 1.1, gradient có thể tăng khoảng 1.1 lần mỗi bước, còn nếu là 0.9 thì nó co lại. Vì vậy các chuỗi dài gặp đúng vấn đề của các mạng sâu.

Để chống gradient bùng nổ, RNN và Transformer dùng **gradient clipping** (cắt gradient). Bạn chọn một độ dài lớn nhất được phép, chẳng hạn 1. Nếu toàn bộ gradient, gồm các phần tử của mọi trọng số, dài hơn thế, nó được rút ngắn về độ dài này và giữ nguyên hướng: một gradient dài 5 được chia cho 5. Bài [[RNN]] đưa ra công thức, và bài [[Debugging Training]] chỉ cách dùng.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với $$\hat y = w_2 \, \mathrm{ReLU}(w_1 x + b_1)$$ và $$L = \tfrac12 (\hat y - y)^2$$, lấy $$x = 1$$, $$y = 1$$, $$w_1 = 2$$, $$b_1 = 0$$, $$w_2 = 1$$. Hãy tính $$\partial L / \partial w_2$$ và $$\partial L / \partial w_1$$.</summary>

Viết $$z = w_1 x + b_1$$ và $$h = \mathrm{ReLU}(z)$$ như trong ví dụ ở trên. Lượt xuôi: $$z = 2 \cdot 1 + 0 = 2$$, $$h = 2$$, $$\hat y = 1 \cdot 2 = 2$$, $$L = \tfrac12 (2 - 1)^2 = 0.5$$. Lượt ngược: $$\partial L / \partial \hat y = 2 - 1 = 1$$, nên $$\partial L / \partial w_2 = 1 \cdot h = 2$$ và $$\partial L / \partial h = 1 \cdot w_2 = 1$$. ReLU đang hoạt động ($$z > 0$$), nên $$\partial L / \partial z = 1$$ và $$\partial L / \partial w_1 = 1 \cdot x = 1$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một vòng lặp huấn luyện PyTorch gọi `loss.backward()` và `optimizer.step()` ở mỗi bước nhưng không bao giờ gọi `optimizer.zero_grad()`. Chuyện gì sẽ xảy ra?</summary>

PyTorch cộng mỗi gradient mới vào gradient đã lưu (`+=`), nên gradient của mỗi bước bị cộng vào tất cả các gradient trước đó. Khi đó bước cập nhật dùng tổng của mọi gradient cũ, mà phần lớn trong số đó được tính cho những trọng số nay đã thay đổi. Các bước đi theo những hướng đã lỗi thời và thường trở nên quá lớn, nên loss có thể nhảy lên nhảy xuống hoặc tăng lên.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Giá trị $$v = 2$$ đi vào hai nút, $$c_1 = 3v$$ và $$c_2 = v^2$$. Nếu $$\partial L / \partial c_1 = 1$$ và $$\partial L / \partial c_2 = 0.5$$ thì $$\partial L / \partial v$$ bằng bao nhiêu?</summary>

Giá trị $$v$$ được dùng hai lần, nên hai gradient được cộng lại. Độ dốc của $$3v$$ là 3, và độ dốc của $$v^2$$ là $$2v = 4$$:

$$
\frac{\partial L}{\partial v} = 1 \cdot 3 + 0.5 \cdot 4 = 3 + 2 = 5 .
$$

</details>

## Tìm hiểu thêm {#learn-more}
- [colah, Calculus on Computational Graphs: Backpropagation](https://colah.github.io/posts/2015-08-Backprop/): vì sao chế độ ngược thắng chế độ xuôi, với các hình vẽ đồ thị rất rõ ràng.
- [CS231n course notes](https://cs231n.github.io/): "Backpropagation, Intuitions" (quy tắc cho phép cộng, nhân và max, và cách chia một công thức dài thành các bước nhỏ).
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): bài giảng 1 tự xây micrograd, một chương trình nhỏ tự động tính gradient, từ đầu; bài giảng "becoming a backprop ninja" làm lại việc đó bằng tay cho một MLP.
- [3Blue1Brown, Neural Networks](https://www.3blue1brown.com/topics/neural-networks): các chương "Backpropagation, intuitively" và "Backpropagation calculus".
- [Deep Learning book](https://www.deeplearningbook.org/): chương 6, mục 6.5 (Back-Propagation and Other Differentiation Algorithms).
