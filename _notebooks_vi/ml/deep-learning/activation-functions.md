---
title: Activation Functions
subtitle: "Hàm kích hoạt"
updated: 2027-01-02
order: 2
tags: [deep-learning]
aliases: [ReLU]
---

> **Vì sao quan trọng?** Hàm kích hoạt là hàm phi tuyến đứng sau mỗi lớp tuyến tính. Không có nó, một [[Neural Networks|mạng nơ-ron]] chỉ là một ánh xạ tuyến tính lớn. Độ dốc của nó còn quyết định bao nhiêu phần gradient đến được các lớp đầu của một mạng sâu khi huấn luyện. Với sigmoid, một hàm hình chữ S, phần đến được rất ít nên mạng sâu khó huấn luyện. ReLU, hàm thay số âm bằng 0, khiến việc này dễ hơn nhiều. Các [[Transformer|Transformer]] ngày nay, những mạng đứng sau các mô hình ngôn ngữ lớn, dùng các hàm họ hàng của ReLU tên là GELU và SwiGLU.

**Cần biết trước:** [[Neural Networks]] · [[Sigmoid]] · [[Derivatives]]<br>**Đọc tiếp:** [[Backpropagation]] · [[Initialization and Normalization]] · [[Transformer]]
{: .nb-path}

## Một hàm nhỏ, hai nhiệm vụ {#two-jobs-for-one-small-function}

Một lớp ẩn với đầu vào $$x$$, trọng số $$W$$ và bias $$b$$ tính $$h = \phi(W x + b)$$. Trước hết là một ánh xạ tuyến tính, rồi đến một hàm $$\phi$$ được áp dụng riêng cho từng số vừa tính được. $$\phi$$ chính là **hàm kích hoạt** (activation function). Nó có hai nhiệm vụ. Nhiệm vụ thứ nhất cần một hàm không phải đường thẳng, còn nhiệm vụ thứ hai cần một hàm có độ dốc luôn gần 1, điều mà một đường thẳng có thể có.

**Nhiệm vụ 1: phá vỡ tính tuyến tính.** Không có $$\phi$$, hai lớp với trọng số $$W^{(1)}$$ và $$W^{(2)}$$ giống hệt một lớp với trọng số $$W = W^{(2)} W^{(1)}$$:

$$
W^{(2)} \big( W^{(1)} x \big) = \big( W^{(2)} W^{(1)} \big) x = W x .
$$

Chồng một trăm lớp tuyến tính thì bạn vẫn chỉ có một ma trận (lập luận đầy đủ, kể cả bias, nằm trong bài [[Neural Networks]]). Gần như hàm phi tuyến $$\phi$$ nào cũng sửa được điều này. Định lý xấp xỉ vạn năng (universal approximation theorem) nói rằng một mạng có một lớp ẩn đủ rộng có thể tiến gần tùy ý đến mọi hàm liên tục, và nó đúng với mọi $$\phi$$ liên tục không phải đa thức (tổng các lũy thừa như $$z^2 + 3z$$). Vậy nhiệm vụ thứ nhất không giúp ta chọn giữa các hàm kích hoạt.

**Nhiệm vụ 2: cho gradient đi qua.** Để huấn luyện một trọng số ở lớp đầu, gradient descent phải biết trọng số đó ảnh hưởng đến loss ra sao. Ảnh hưởng này đi qua mọi lớp phía sau, và theo [[Chain Rule]], mỗi lớp nhân nó với độ dốc của riêng lớp đó. Một phần của độ dốc đến từ các trọng số. Phần còn lại là $$\phi'(z)$$, độ dốc của hàm kích hoạt tại con số $$z = w^\top x + b$$ mà nơ-ron tính được trước khi áp dụng $$\phi$$. Vì vậy qua $$L$$ lớp, độ dốc của hàm kích hoạt xuất hiện $$L$$ lần trong một tích:

- Nếu mỗi độ dốc là 0.25, mười lớp chỉ để lại $$0.25^{10} \approx 0.000001$$ của gradient, và các lớp đầu hầu như không học được.
- Nếu mỗi độ dốc là 1, các hàm kích hoạt chuyển gradient đi nguyên vẹn.
- Nếu một độ dốc bằng đúng 0, không có gradient nào đi qua được nơ-ron đó.

Vậy các hàm kích hoạt khác nhau chủ yếu ở chỗ làm nhiệm vụ thứ hai tốt đến đâu, và phần lớn bài này nói về điều đó. Bài tiếp theo, [[Backpropagation]], tính đầy đủ tích này cho các lớp có nhiều nơ-ron.

## Sigmoid và tanh {#sigmoid-and-tanh}

Trong một thời gian dài, mạng nơ-ron dùng [[Sigmoid|hàm sigmoid logistic]] $$\sigma$$, hàm mà [[Logistic Regression]] dùng để biến một số thành xác suất. Nó cũng được xem là một mô hình đơn giản của tế bào não, hoặc "tắt" (gần 0) hoặc "phát xung" (gần 1). Một hàm họ hàng gần là hàm tang hyperbolic, viết là $$\tanh$$:

$$
\sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1), \qquad \tanh(z) = \frac{e^{z} - e^{-z}}{e^{z} + e^{-z}} = 2\sigma(2z) - 1 \in (-1, 1) .
$$

Cả hai đều là đường cong hình chữ S, và công thức $$2\sigma(2z) - 1$$ cho thấy cách đi từ hàm này sang hàm kia. Nhân với 2 rồi trừ 1 biến khoảng giá trị $$(0, 1)$$ thành $$(-1, 1)$$, còn $$2z$$ làm đường cong đi lên nhanh gấp đôi khi đi từ trái sang phải.

<figure class="nb-fig">
<div class="nb-widget" data-widget="activations" data-config='{"fns":["relu","leaky","sigmoid","tanh","gelu","silu"],"derivative":true}'></div>
<figcaption>Thử xem: chọn một hàm (hoặc bấm vào tên của nó) để thấy hàm f(x) ở trên và độ dốc f′(x) của nó ở dưới. Rê chuột để di chuyển x. Độ dốc của sigmoid không bao giờ vượt quá 0.25, của tanh không bao giờ vượt quá 1, và cả hai độ dốc đều tiến về 0 khi đi xa sang trái hoặc sang phải. Độ dốc của ReLU bằng đúng 1 khi x &gt; 0 và bằng đúng 0 khi x &lt; 0. Leaky ReLU, GELU và SiLU được giải thích ở phần sau của bài. GELU và SiLU xuống dưới 0 một chút trước khi đi lên.</figcaption>
</figure>

### Độ dốc của sigmoid không quá 1/4 {#the-sigmoids-slope-is-at-most-14}

Lấy đạo hàm $$\sigma(z) = (1 + e^{-z})^{-1}$$ bằng quy tắc chuỗi (chain rule). Hàm ngoài $$u^{-1}$$ có đạo hàm $$-u^{-2}$$, hàm trong $$u = 1 + e^{-z}$$ có đạo hàm $$-e^{-z}$$, nên hai dấu trừ triệt tiêu nhau. Sau đó tách phân số thành hai thừa số. Thừa số thứ hai chính là $$1 - \sigma(z)$$, vì $$1 - \frac{1}{1 + e^{-z}} = \frac{e^{-z}}{1 + e^{-z}}$$:

$$
\sigma'(z) = \frac{e^{-z}}{(1 + e^{-z})^2}
$$

$$
= \frac{1}{1 + e^{-z}} \cdot \frac{e^{-z}}{1 + e^{-z}}
$$

$$
= \sigma(z)\,\big(1 - \sigma(z)\big) .
$$

Đặt $$p = \sigma(z)$$, một số giữa 0 và 1. Tích $$p(1 - p)$$ lớn nhất tại $$p = 1/2$$, khi đó nó bằng $$1/4$$, và $$\sigma(z) = 1/2$$ xảy ra tại $$z = 0$$. Vậy **mỗi lớp sigmoid nhân gradient với nhiều nhất 0.25**, chưa kể ảnh hưởng của trọng số. Ở xa 0, hệ số này nhỏ hơn nhiều. Chẳng hạn tại $$z = 5$$, $$\sigma(5) \approx 0.9933$$ và độ dốc là $$0.9933 \cdot 0.0067 \approx 0.0066$$. Ở đó đường cong gần như phẳng, và nơ-ron được gọi là **bão hòa** (saturated): thay đổi trọng số của nó một chút hầu như không làm thay đổi đầu ra, nên gradient của nó gần bằng 0 và nó hầu như không học được gì.

Với tanh, độ dốc là $$\tanh'(z) = 1 - \tanh^2(z)$$. Tại $$z = 0$$ nó bằng 1, gấp bốn lần giá trị tốt nhất của sigmoid. Nhưng tanh cũng bão hòa: tại $$z = 5$$, độ dốc của nó chỉ còn khoảng 0.0002.

### Vì sao đầu ra quanh số 0 lại có lợi {#why-zero-centred-outputs-help}

Đầu ra của sigmoid luôn dương. Xét một nơ-ron ở lớp kế tiếp, tính $$z = w^\top h + b$$ từ các số dương $$h$$ này. Gradient của loss $$L$$ theo các trọng số $$w$$ của nó là

$$
\frac{\partial L}{\partial w} = \frac{\partial L}{\partial z} \, h ,
$$

vì thay đổi một trọng số làm $$z$$ thay đổi theo đúng đầu vào mà trọng số đó nhân với. Gradient là một số nhân với một vector dương, nên mọi phần tử của nó cùng dấu. Chẳng hạn với $$h = (0.5, 0.8)$$, gradient là $$(0.5, 0.8)$$ nếu $$\partial L / \partial z = 1$$ và là $$(-0.5, -0.8)$$ nếu $$\partial L / \partial z = -1$$.

Vì vậy mỗi ví dụ huấn luyện đẩy mọi trọng số của nơ-ron cùng tăng hoặc cùng giảm. Giả sử các giá trị tốt nhất đòi hỏi trọng số thứ nhất tăng và trọng số thứ hai giảm. Không ví dụ đơn lẻ nào đẩy được theo hướng đó. Các trọng số chỉ có thể đến đích bằng cách cùng tăng, rồi cùng giảm với những lượng khác nhau, theo đường zigzag. (Mỗi bước huấn luyện lấy trung bình gradient của một mini-batch, tức một nhóm nhỏ các ví dụ. Có ví dụ đẩy lên, có ví dụ đẩy xuống, nên trung bình có thể gồm cả hai dấu, và vấn đề nhẹ đi.)

Đầu ra của tanh có thể dương hoặc âm, nên gradient có thể gồm cả hai dấu ngay cả với một ví dụ. Đây là lý do chính khiến tanh thay thế sigmoid ở các lớp ẩn. Các [[RNN|mạng hồi quy]] của thập niên 1990 và 2000, loại mạng đọc một chuỗi từng bước một, cũng dùng tanh.

## Mười lớp sigmoid so với mười lớp ReLU {#ten-sigmoid-layers-versus-ten-relu-layers}

Lấy mạng sâu đơn giản nhất có thể: mười lớp, mỗi lớp một nơ-ron, mọi trọng số bằng 1 và mọi bias bằng 0. Lớp $$\ell$$ nhận số $$h_{\ell-1}$$ từ lớp trước và tính $$h_\ell = \phi(h_{\ell-1})$$. Đầu vào là $$h_0 = 0$$. Theo [[Chain Rule]], đạo hàm của đầu ra $$h_{10}$$ theo đầu vào là tích của mười độ dốc:

$$
\frac{\partial h_{10}}{\partial h_0} = \prod_{\ell=1}^{10} \phi'(h_{\ell-1}) .
$$

**Sigmoid.** Lớp thứ nhất nhận $$z = 0$$ và có độ dốc $$0.25$$. Đầu ra của nó là $$0.5$$, nên lớp thứ hai nhận $$z = 0.5$$ và có độ dốc $$\sigma(0.5)(1 - \sigma(0.5)) = 0.6225 \cdot 0.3775 = 0.235$$. Lớp thứ ba nhận $$z = 0.6225$$ và có độ dốc 0.227. Sau đó các giá trị hầu như không đổi: chúng dừng ở quanh 0.659, vì $$\sigma(0.659) \approx 0.659$$, và độ dốc ở đó là $$0.2247$$. Tích của mười độ dốc là

$$
0.25 \times 0.235 \times 0.227 \times \cdots \times 0.2247 \approx 3.9 \times 10^{-7} .
$$

Con số này chưa bằng một nửa $$0.25^{10} \approx 9.5 \times 10^{-7}$$, giá trị ta có nếu mọi độ dốc đều đạt mức lớn nhất. Gradient đến được đầu vào chưa bằng một phần triệu gradient ở đầu ra. Mọi lớp dùng chung một learning rate, nên trọng số của các lớp đầu hầu như không nhúc nhích. Đây là **bài toán gradient biến mất** (vanishing gradient problem). Nó là một lý do khiến các mạng sâu hơn vài lớp rất khó huấn luyện trước khoảng năm 2010.

**ReLU.** Giờ bắt đầu từ $$h_0 = 1$$. ReLU giữ nguyên số dương, nên mọi lớp lại cho ra 1, và mọi độ dốc bằng đúng 1:

$$
\frac{\partial h_{10}}{\partial h_0} = 1^{10} = 1 .
$$

Toàn bộ gradient đến được nơi. Trong một mạng thật, trọng số cũng góp mặt trong tích này. Giữ phần đóng góp của *chúng* ở quanh 1 là việc của cách chọn trọng số ban đầu ([[Initialization and Normalization]]). Nhưng với các nơ-ron có đầu vào dương, bản thân hàm kích hoạt không còn làm gradient nhỏ đi nữa.

## ReLU {#relu}

**Rectified linear unit** (ReLU, đơn vị tuyến tính chỉnh lưu) là

$$
\mathrm{ReLU}(z) = \max(0, z), \qquad \mathrm{ReLU}'(z) = \begin{cases} 1 & z > 0 \\ 0 & z < 0 \end{cases}
$$

Tại đúng $$z = 0$$, đường cong có một góc nhọn và không có đạo hàm. Các thư viện như PyTorch dùng giá trị 0 ở đó, và điều này hầu như không quan trọng, vì $$z$$ gần như không bao giờ đúng bằng 0. ReLU trở thành lựa chọn thông thường sau năm 2012, khi AlexNet, một mạng sâu dùng nó, thắng một cuộc thi nhận dạng ảnh lớn với khoảng cách rất xa (xem [[CNN]]). Nó có bốn tính chất hữu ích:

- **Không bão hòa với đầu vào dương.** Một nơ-ron có $$z > 0$$ gọi là **đang hoạt động** (active). Nó cho gradient đi qua nguyên vẹn, như trong ví dụ ở trên.
- **Rẻ.** Nó chỉ cần một phép so sánh với 0. Sigmoid và tanh cần đến hàm mũ.
- **Thưa.** Thưa (sparse) nghĩa là nhiều giá trị bằng đúng 0. Nếu các giá trị $$z$$ trải đều quanh 0, khoảng một nửa số nơ-ron cho ra 0 với một ví dụ bất kỳ, và các ví dụ khác nhau bật các nơ-ron khác nhau.
- **Tuyến tính từng khúc.** Mỗi nơ-ron là tuyến tính ở cả hai phía của góc nhọn. Vì vậy cả mạng là một hàm tuyến tính bên trong mỗi vùng của không gian đầu vào, với độ dốc khác ở vùng bên cạnh ([[Neural Networks]]).

Bài báo AlexNet cho thấy tác động lên tốc độ huấn luyện. Một mạng tích chập nhỏ (loại mạng dành cho ảnh) dùng ReLU đạt lỗi huấn luyện 25%, tức sai một trong bốn câu trả lời, nhanh gấp sáu lần so với cùng mạng đó dùng tanh (Hình 1).

<figure class="nb-fig">
<img src="/assets/img/notebook/activation-functions-relu-vs-tanh-convergence.jpg" alt="Tỉ lệ lỗi huấn luyện từ 0 đến 0.75 theo số epoch từ 0 đến 40. Một đường liền giảm dốc và chạm 0.25 vào khoảng epoch 6; một đường nét đứt giảm chậm hơn và chạm 0.25 vào khoảng epoch 36." width="400" loading="lazy">
<figcaption>Hình 1. Lỗi huấn luyện trên CIFAR-10, một bộ dữ liệu ảnh màu nhỏ thuộc 10 lớp, của một mạng tích chập bốn lớp dùng ReLU (đường liền) và dùng tanh (nét đứt). Mỗi mạng dùng learning rate tốt nhất của riêng nó và không có chính quy hóa (không có biện pháp nào thêm vào để chống overfitting). Mạng ReLU đạt lỗi huấn luyện 25% sau khoảng 6 epoch (lượt đi qua toàn bộ dữ liệu huấn luyện), mạng tanh sau khoảng 36 epoch.
<span class="nb-credit">Nguồn: Krizhevsky, Sutskever và Hinton (2012), <a href="https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html">ImageNet Classification with Deep Convolutional Neural Networks</a>, Fig. 1, qua <a href="https://cs231n.github.io/neural-networks-1/">CS231n</a>.</span></figcaption>
</figure>

### ReLU chết {#dead-relus}

Phần phẳng cũng có nhược điểm. Giả sử giá trị trước khi qua ReLU của một nơ-ron, $$z = w^\top x + b$$, âm với *mọi* đầu vào huấn luyện. Khi đó đầu ra của nó luôn bằng 0 và độ dốc cũng luôn bằng 0, nên gradient theo mọi trọng số và bias của nó đều bằng 0. Gradient descent không thay đổi chúng nữa, và nơ-ron nằm mãi ở 0: nó đã **chết** (dead).

Nguyên nhân thường gặp là một bước cập nhật rất lớn, do learning rate quá cao hoặc gradient đột ngột rất lớn. Một bước như vậy có thể đẩy $$b$$ từ, chẳng hạn, 0.1 xuống −50, và khi đó không đầu vào bình thường nào làm $$z$$ dương trở lại được. Phần còn lại của mạng vẫn học tiếp, nhưng các nơ-ron chết không còn đóng góp gì.

Một số hàm tránh điều này bằng cách cho phía âm một độ dốc khác 0:

- **Leaky ReLU**: $$\max(\alpha z, z)$$ với $$\alpha$$ là một số nhỏ cố định, thường là $$0.01$$. Với $$z = -3$$, nó cho $$-0.03$$ thay vì 0, và độ dốc ở đó là 0.01.
- **PReLU**: cùng công thức, nhưng $$\alpha$$ được học trong lúc huấn luyện như một trọng số.
- **ELU**: bằng $$z$$ khi $$z > 0$$ và bằng $$\alpha(e^{z} - 1)$$ khi $$z \le 0$$. Với $$z$$ âm, nó đi xuống một cách trơn về phía $$-\alpha$$, nên đầu ra trung bình gần 0 hơn so với ReLU. Với giá trị thường dùng $$\alpha = 1$$, độ dốc bằng 1 ở cả hai phía sát 0, nên không có góc nhọn.

Trong thực tế, ReLU thường là đủ tốt khi trọng số ban đầu và learning rate được chọn hợp lý. Các biến thể leaky cải thiện kết quả một chút, hoặc không cải thiện gì.

## GELU và SiLU {#gelu-and-silu}

Phần lớn các Transformer dùng những hàm trông giống ReLU ở xa 0, nhưng cong một cách trơn ở gần 0 thay vì có một góc nhọn.

**GELU** (Gaussian Error Linear Unit) được dùng trong các mô hình ngôn ngữ BERT và GPT-2. Nó nhân đầu vào $$z$$ với $$\Phi(z)$$, xác suất để một số ngẫu nhiên $$Z$$ từ phân phối chuẩn tắc (trung bình 0, phương sai 1) không vượt quá $$z$$:

$$
\mathrm{GELU}(z) = z \, \Phi(z), \qquad \Phi(z) = P(Z \le z), \quad Z \sim \mathcal{N}(0, 1) .
$$

ReLU cũng viết được dưới dạng này: nó nhân $$z$$ với $$\mathbb{1}[z > 0]$$, bằng 1 nếu $$z > 0$$ và bằng 0 nếu không. Một thừa số nằm giữa 0 và 1 như vậy gọi là **cổng** (gate), vì nó quyết định bao nhiêu phần của $$z$$ được đi qua. Cổng của ReLU hoặc đóng hoặc mở. Cổng $$\Phi(z)$$ của GELU lấy từ phân phối [[Gaussian]] và mở ra từ từ:

- Tại $$z = 3$$, cổng là $$\Phi(3) \approx 0.999$$, nên đầu vào đi qua gần như nguyên vẹn.
- Tại $$z = 1$$, cổng là 0.841, nên $$\mathrm{GELU}(1) = 1 \cdot 0.841 = 0.841$$.
- Tại $$z = -1$$, cổng là 0.159, nên $$\mathrm{GELU}(-1) = -1 \cdot 0.159 = -0.159$$.
- Với $$z$$ rất âm, cổng gần như bằng 0, và đầu ra cũng vậy.

Không có công thức nào cho $$\Phi$$ theo các hàm cơ bản, nên đôi khi GELU được tính bằng công thức xấp xỉ $$0.5\,z\,\big(1 + \tanh\big(\sqrt{2/\pi}\,(z + 0.044715\, z^3)\big)\big)$$.

**SiLU** (Sigmoid Linear Unit), còn gọi là **Swish**, dùng sigmoid làm cổng:

$$
\mathrm{SiLU}(z) = z \, \sigma(z) .
$$

Hai cổng này có hình dạng gần như nhau, vì $$\Phi(z) \approx \sigma(1.702\, z)$$. Hệ số 1.702 nghĩa là cổng của GELU mở nhanh hơn. Tại $$z = 1$$, cổng của SiLU là $$\sigma(1) = 0.731$$, nên $$\mathrm{SiLU}(1) = 0.731$$, so với 0.841 của GELU.

Đi từ trái sang phải, cả hai hàm trước hết xuống dưới 0 một chút rồi mới đi lên. Giá trị thấp nhất của GELU khoảng $$-0.170$$ tại $$z \approx -0.75$$, của SiLU khoảng $$-0.278$$ tại $$z \approx -1.28$$. Ngoài điểm thấp nhất đó, độ dốc của chúng không đúng bằng 0 với đầu vào âm, nên một nơ-ron ở đó vẫn nhận được chút gradient và có thể hồi phục. Chúng cũng không có góc nhọn, điều mà nhiều người tin là giúp việc huấn luyện dễ hơn.

Mức cải thiện so với ReLU chỉ được biết qua thực nghiệm, và thường nhỏ. Trong bài báo về GELU (Hendrycks and Gimpel, 2016), sai số kiểm tra trên CIFAR-100 (ảnh nhỏ thuộc 100 lớp) là 20.74% với GELU và 21.77% với ReLU. Trên CIFAR-10 là 7.89% so với 8.16%. Trong phép so sánh trên Transformer ở dưới, khi huấn luyện xong, cả GELU lẫn SiLU đều không tốt hơn ReLU.

## Gated linear unit và SwiGLU {#gated-linear-units-and-swiglu}

Mỗi khối của Transformer chứa một MLP nhỏ, gồm một lớp tuyến tính, một hàm kích hoạt và một lớp tuyến tính thứ hai. Nhiều Transformer gần đây để mạng tự *học* cái cổng trong MLP này. Một **gated linear unit** (GLU, đơn vị tuyến tính có cổng) tính hai ánh xạ tuyến tính của đầu vào $$x$$ rồi nhân hai kết quả với nhau theo từng phần tử. Phiên bản có tên SwiGLU áp dụng SiLU (Swish) lên một trong hai kết quả:

$$
\mathrm{SwiGLU}(x) = W_2 \big( \mathrm{SiLU}(W_1 x) \odot W_3 x \big) .
$$

Ở đây $$W_1$$ và $$W_3$$ là hai ma trận trọng số biến $$x$$ thành hai vector có độ dài bằng chiều ẩn, $$\odot$$ nhân hai vector này theo từng phần tử, và $$W_2$$ đưa kết quả trở lại độ dài của $$x$$.

Trong GELU, cổng là một hàm cố định của $$z$$, chính con số mà nó nhân vào. Trong SwiGLU, cổng $$\mathrm{SiLU}(W_1 x)$$ và tín hiệu $$W_3 x$$ đến từ hai bộ trọng số khác nhau, nên mạng có thể học riêng điều gì mở cổng và điều gì đi qua cổng. Chẳng hạn với hai nơ-ron ẩn, cổng $$(0, 2)$$ và tín hiệu $$(5, 3)$$ cho $$(0 \cdot 5,\ 2 \cdot 3) = (0, 6)$$: tín hiệu thứ nhất bị tắt. Cổng này không bị giới hạn trong khoảng từ 0 đến 1. Vì vậy SwiGLU không chỉ là một hàm kích hoạt. Nó là một lớp nhỏ nhân các đặc trưng học được với nhau, điều mà một lớp dùng ReLU không làm trực tiếp được.

SwiGLU cần ba ma trận, còn một MLP thông thường cần hai. Gọi $$d$$ là độ dài của $$x$$. Một MLP thông thường trong Transformer có chiều ẩn $$4d$$. Để giữ nguyên số tham số khi có ba ma trận, chiều ẩn được giảm theo hệ số $$\tfrac23$$, xuống $$\tfrac{2}{3} \cdot 4d = \tfrac{8}{3} d \approx 2.67d$$. Bài [[Transformer]] có phép đếm này.

### Cái cổng có thật sự giúp ích? {#does-the-gate-really-help}

Shazeer (2020) huấn luyện cùng một Transformer cho văn bản với các loại MLP khác nhau. Nó có 12 lớp ở phần đọc đầu vào (encoder) và 12 lớp ở phần viết đầu ra (decoder). Các MLP có cổng chỉ được 2/3 chiều ẩn, nên mọi mô hình có cùng kích thước và chi phí. Bảng cho thấy loss trên phần văn bản không dùng để huấn luyện (dữ liệu giữ lại). Càng thấp càng tốt. Bilinear, ReGLU và GEGLU có cùng công thức với SwiGLU, chỉ thay SiLU bằng một hàm khác:

| Loại MLP, cùng số tham số và lượng tính toán | Cổng | Loss trên dữ liệu giữ lại |
|---|---|---|
| ReLU | không có | 1.677 |
| GELU | không có | 1.679 |
| Swish (SiLU) | không có | 1.683 |
| Bilinear | $$W_1 x$$, không phi tuyến | 1.648 |
| ReGLU | $$\mathrm{ReLU}(W_1 x)$$ | 1.645 |
| SwiGLU | $$\mathrm{SiLU}(W_1 x)$$ | 1.636 |
| GEGLU | $$\mathrm{GELU}(W_1 x)$$ | 1.633 |

Các hàm trơn GELU và SiLU không làm loss thấp hơn so với ReLU, còn mọi bản có cổng thì có. Bản bilinear, tích của hai ánh xạ tuyến tính mà không có hàm nào khác, đã giảm loss từ 1.677 xuống 1.648. Đó là 0.029 trong số 0.044 mà bản tốt nhất, GEGLU, đạt được. Vậy phần lớn lợi ích có vẻ đến từ *phép nhân*, không phải từ hình dạng chính xác của đường cong trong cổng.

Mức cải thiện khoảng 0.04 là nhỏ, nhưng lớn hơn chênh lệch ngẫu nhiên giữa các lần chạy: trong các lần chạy ngắn hơn, lặp lại bốn lần, loss chỉ dao động 0.01 trở xuống. Một nghiên cứu độc lập của Narang et al. (2021) thử nhiều thay đổi từng được đề xuất cho Transformer. Ít thay đổi có ích, nhưng SwiGLU và GEGLU thì có, và chúng không làm mô hình chậm đi.

Chưa có lời giải thích nào được chấp nhận rộng rãi. Một lý do có thể là phép nhân cho phép một đặc trưng trực tiếp bật hoặc tắt một đặc trưng khác, trong khi MLP dùng ReLU cần nhiều nơ-ron để làm việc đó. Bài báo của Shazeer không đưa ra lời giải thích nào và nói đùa rằng đó là nhờ "divine benevolence" (lòng nhân từ của thánh thần).

### Các mô hình hiện nay dùng gì {#what-current-models-use}

Các mô hình trong bảng này là mô hình ngôn ngữ. Cột cuối là chiều ẩn của MLP chia cho $$d$$, nên 4 nghĩa là $$4d$$.

| Mô hình | Hàm kích hoạt trong MLP | Chiều ẩn / $$d$$ |
|---|---|---|
| BERT-base (2018) | GELU | 4 |
| Llama 3.1 8B (2024) | SwiGLU | 3.5 |
| OLMo 2 7B (2024) | SwiGLU | 2.69 |
| Gemma 3 4B (2025) | GEGLU | 4 |
| Qwen3 8B (2025) | SwiGLU | 3 |

Phần lớn các mô hình gần đây đều dùng cổng: khóa học CS336 của Stanford (2026) gọi các đơn vị có cổng là lựa chọn đồng thuận và ghi nhận rằng phần lớn mô hình từ 2023 dùng SwiGLU, còn các mô hình Gemma dùng GEGLU. Chiều ẩn thì chưa thống nhất, và nhiều mô hình dùng lớn hơn $$\tfrac83 d$$. Cũng có những mô hình tốt không dùng cổng. GPT-3 dùng GELU thường, còn Nemotron-4 (2024) dùng bình phương của ReLU, $$\max(0, z)^2$$.

ReLU có một lợi thế mà các hàm trơn không có: nhiều đầu ra của nó đúng bằng 0. Trong OPT, một mô hình ngôn ngữ dùng ReLU, hơn 90% đầu ra của hàm kích hoạt bằng 0. Các phép nhân với 0 có thể bỏ qua, nhờ đó tiết kiệm 32% lượng tính toán cho mỗi token, một mẩu văn bản cỡ một từ (Mirzadeh et al., 2023). Với đầu vào âm, SiLU và GELU cho những số nhỏ gần như không bao giờ đúng bằng 0, nên không bỏ qua được gì. Điều này quan trọng khi một mô hình đã huấn luyện phải chạy trên thiết bị nhỏ như điện thoại.

**Trong thực tế:** với một Transformer mới, hãy dùng SwiGLU hoặc GEGLU với chiều ẩn $$\tfrac83 d$$. Với một CNN (mạng dành cho ảnh) hay MLP nhỏ, hãy bắt đầu bằng ReLU. Các lựa chọn khác, chẳng hạn learning rate, thường làm kết quả thay đổi nhiều hơn so với hàm kích hoạt. Khi bạn huấn luyện tiếp một mô hình mà người khác đã huấn luyện (fine-tuning), hãy giữ nguyên hàm kích hoạt của nó, vì các trọng số đã được học cho đúng hàm đó.

## Hàm kích hoạt ở đầu ra là chuyện khác {#output-activations-are-a-different-question}

Mọi điều ở trên nói về các lớp **ẩn**, nơi mục tiêu là cho gradient đi qua. Hàm đứng sau lớp **cuối cùng** được chọn vì một lý do khác: đầu ra phải có dạng mà bài toán cần, chẳng hạn một xác suất. Mỗi lựa chọn đi cùng với một loss ([[Loss Functions]]):

| bài toán | hàm kích hoạt đầu ra | loss |
|---|---|---|
| dự đoán một con số (hồi quy) | không có | sai số bình phương |
| một câu hỏi có/không, hoặc nhiều câu độc lập | sigmoid cho từng đầu ra | binary cross-entropy |
| một trong $$K$$ lớp | [[Softmax]] | cross-entropy |

Trong cả ba trường hợp, gradient của loss theo con số mà lớp tuyến tính cuối cùng tính ra bằng dự đoán trừ mục tiêu, $$\hat y - y$$. (Với sai số bình phương, điều này đúng khi loss được viết là $$\tfrac12 (\hat y - y)^2$$.) Với sigmoid và softmax, điều này đến từ một sự triệt tiêu: loss chứa một hàm logarit, và đạo hàm của nó triệt tiêu độ dốc nhỏ của hàm đầu ra (được chứng minh trong [[Logistic Regression]] và [[Softmax]]).

Vì vậy sigmoid không gây rắc rối ở đầu ra, dù nó là một lựa chọn kém cho các lớp ẩn. Giả sử mục tiêu là 1 và mạng tính ra $$z = -5$$, nên nó dự đoán $$\sigma(-5) \approx 0.007$$. Ở đó sigmoid bị bão hòa, với độ dốc 0.0066. Nhưng gradient là $$0.007 - 1 = -0.993$$, một giá trị lớn, nên mạng sửa được lỗi của mình.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tính độ dốc $$\sigma'(z)$$ của sigmoid tại $$z = 0$$ và tại $$z = \ln 3$$.</summary>

Dùng $$\sigma'(z) = \sigma(z)(1 - \sigma(z))$$. Tại $$z = 0$$, $$\sigma = 1/2$$ nên độ dốc là $$1/2 \cdot 1/2 = 1/4$$, cũng là giá trị lớn nhất. Tại $$z = \ln 3$$, $$e^{-z} = 1/3$$, nên $$\sigma = 1/(1 + 1/3) = 3/4$$ và độ dốc là $$3/4 \cdot 1/4 = 3/16 \approx 0.19$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Sau một bước gradient rất lớn, một phần ba số nơ-ron trong một lớp ReLU cho ra 0 với mọi mẫu huấn luyện. Vì sao chúng không tự hồi phục, và làm gì để tránh chuyện này?</summary>

Đầu ra bằng 0 khi $$z = w^\top x + b$$ âm. Nếu điều đó đúng với mọi mẫu huấn luyện, độ dốc của ReLU bằng 0 với mọi mẫu. Khi đó mọi trọng số của nơ-ron nhận gradient bằng 0, nên gradient descent không bao giờ thay đổi chúng: các nơ-ron đó đã chết. Learning rate nhỏ hơn làm cho một bước lớn như vậy khó xảy ra hơn, và cắt gradient (gradient clipping, rút ngắn gradient khi nó dài hơn một giới hạn đã chọn) cũng vậy. Leaky ReLU, ELU, GELU hay SiLU thì vẫn cho các nơ-ron này chút gradient khi $$z$$ âm.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một Transformer dùng các vector có độ dài $$d = 768$$ và có MLP dùng ReLU với chiều ẩn $$4d$$. Nếu chuyển sang SwiGLU, chiều ẩn phải là bao nhiêu để số tham số không đổi? (Bỏ qua các bias.)</summary>

MLP dùng ReLU có một ma trận đi từ $$d$$ số lên $$4d$$ số và một ma trận đi ngược lại, mỗi ma trận có $$4d^2$$ trọng số, nên tổng cộng là $$8d^2$$. Gọi chiều ẩn mới là $$m$$. SwiGLU có ba ma trận, mỗi ma trận $$d \cdot m$$ trọng số, tổng cộng $$3dm$$. Đặt $$3dm = 8d^2$$, ta được $$m = 8d/3 = 8 \cdot 768 / 3 = 2048$$.

</details>

## Tìm hiểu thêm {#learn-more}

- [CS231n course notes](https://cs231n.github.io/): "Neural Networks Part 1", phần nói về các hàm kích hoạt thường dùng.
- [Deep Learning book](https://www.deeplearningbook.org/): chương 6 (Deep Feedforward Networks), phần về các nơ-ron ẩn (hidden units).
- [Dive into Deep Learning](https://d2l.ai/): chương Multilayer Perceptrons, các hàm kích hoạt kèm đồ thị đạo hàm của chúng.
- [Shazeer, GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202): năm trang, nguồn của bảng so sánh.
- [Narang et al., Do Transformer Modifications Transfer Across Implementations and Applications?](https://arxiv.org/abs/2102.11972): kiểm chứng độc lập xem thay đổi kiến trúc nào thật sự có ích.
- [Stanford CS336](https://cs336.stanford.edu/), bài giảng 3 về kiến trúc: các mô hình ngôn ngữ gần đây dùng gì, và bằng chứng cho từng lựa chọn.
- [Mirzadeh et al., ReLU Strikes Back](https://arxiv.org/abs/2310.04564): lập luận ủng hộ ReLU khi chi phí inference quan trọng.
