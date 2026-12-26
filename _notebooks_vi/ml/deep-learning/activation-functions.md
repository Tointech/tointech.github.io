---
title: Activation Functions
author: Claude (AI)
subtitle: "Hàm kích hoạt"
status: seed
updated: 2026-12-26
order: 2
tags: [deep-learning]
aliases: [ReLU]
---
> **Vì sao quan trọng?** Nhờ có phần phi tuyến giữa các lớp, một [[Neural Networks|mạng nơ-ron]] mới không chỉ là một ánh xạ tuyến tính lớn. Hình dạng của nó còn quyết định gradient truyền qua nhiều lớp chồng lên nhau tốt đến đâu khi chạy [[Backpropagation]]. Có thể kể lại lịch sử deep learning chỉ qua lựa chọn này: sigmoid làm mạng sâu khó huấn luyện, ReLU khiến việc đó trở nên dễ dàng, còn các biến thể ReLU trơn hoặc có cổng (GELU, SwiGLU) là thứ mà các [[Transformer|Transformer]] ngày nay đang dùng.

**Cần biết trước:** [[Neural Networks]] · [[Sigmoid]] · [[Derivatives]]<br>**Đọc tiếp:** [[Backpropagation]] · [[Initialization and Normalization]] · [[Transformer]]
{: .nb-path}

## Một hàm nhỏ, hai nhiệm vụ {#two-jobs-for-one-small-function}
Một lớp ẩn tính $$h = \phi(W x + b)$$: một ánh xạ tuyến tính, rồi đến một hàm một biến $$\phi$$ áp dụng lên từng tọa độ. $$\phi$$ chính là **hàm kích hoạt** (activation function). Nó có hai nhiệm vụ, và hai nhiệm vụ này đòi hỏi những điều khác nhau.

**Nhiệm vụ 1: phá vỡ tính tuyến tính.** Không có $$\phi$$, hai lớp sẽ gộp lại thành một:

$$
W^{(2)} \big( W^{(1)} x \big) = \big( W^{(2)} W^{(1)} \big) x = W x .
$$

Chồng một trăm lớp tuyến tính thì bạn vẫn chỉ có một ma trận (lập luận đầy đủ, kể cả bias, nằm trong bài [[Neural Networks]]). Gần như hàm phi tuyến $$\phi$$ nào cũng sửa được điều này: định lý xấp xỉ vạn năng (universal approximation theorem) đúng với mọi hàm kích hoạt không phải đa thức. Vậy có được khả năng biểu diễn là chuyện khá dễ.

**Nhiệm vụ 2: cho gradient đi qua.** Trong backward pass (lượt ngược), mỗi lớp nhân gradient với ma trận Jacobian cục bộ của nó, $$\mathrm{diag}\big(\phi'(z)\big) W$$ ([[Backpropagation]]). Độ dốc $$\phi'(z)$$ xuất hiện một lần ở mỗi lớp, nên qua $$L$$ lớp nó xuất hiện $$L$$ lần trong một tích. Nếu các độ dốc này thường nhỏ hơn 1, gradient co lại theo cấp số nhân; nếu có độ dốc bằng đúng 0, đường truyền bị cắt đứt. Chính nhiệm vụ thứ hai này phân biệt hàm kích hoạt tốt với hàm kích hoạt tồi, và phần còn lại của bài nói về nó.

## Sigmoid và tanh: trơn, bị chặn, dễ bão hòa {#sigmoid-and-tanh-smooth-bounded-saturating}
Những mạng nơ-ron đầu tiên dùng [[Sigmoid|hàm sigmoid logistic]], mượn từ [[Logistic Regression]] và từ hình ảnh một nơ-ron chỉ có hai trạng thái "tắt" hoặc "phát xung":

$$
\sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1), \qquad \tanh(z) = \frac{e^{z} - e^{-z}}{e^{z} + e^{-z}} = 2\sigma(2z) - 1 \in (-1, 1) .
$$

Hai hàm này thực ra là cùng một đường cong, chỉ khác tỉ lệ: tanh là sigmoid được kéo giãn ra khoảng $$(-1, 1)$$ và nén theo trục $$z$$ đi 2 lần.

### Độ dốc của sigmoid không quá 1/4 {#the-sigmoids-slope-is-at-most-14}
Lấy đạo hàm $$\sigma(z) = (1 + e^{-z})^{-1}$$ bằng quy tắc chuỗi (chain rule):

$$
\sigma'(z) = \frac{e^{-z}}{(1 + e^{-z})^2}
$$

$$
= \frac{1}{1 + e^{-z}} \cdot \frac{e^{-z}}{1 + e^{-z}}
$$

$$
= \sigma(z)\,\big(1 - \sigma(z)\big) .
$$

Tích $$p(1 - p)$$ với $$p \in (0, 1)$$ lớn nhất tại $$p = 1/2$$, tức là tại $$z = 0$$, và khi đó bằng $$1/4$$. Vậy **mỗi lớp sigmoid nhân gradient với nhiều nhất 0.25**, và với một số nhỏ hơn rất nhiều khi $$\lvert z \rvert$$ lớn: $$\sigma'(5) \approx 0.0066$$. Một nơ-ron có đầu vào nằm xa ở phần đuôi phẳng được gọi là **bão hòa** (saturated): thay đổi trọng số của nó hầu như không làm thay đổi đầu ra, nên nó hầu như không học được gì.

Với tanh, $$\tanh'(z) = 1 - \tanh^2(z)$$, đạt giá trị 1 tại $$z = 0$$. Gần gốc tọa độ, con số này tốt gấp bốn lần sigmoid, nhưng ở hai đuôi tanh vẫn bão hòa giống hệt sigmoid.

### Vì sao đầu ra quanh số 0 lại có lợi {#why-zero-centred-outputs-help}
Đầu ra của sigmoid luôn dương. Xét một nơ-ron ở lớp kế tiếp, $$z = w^\top h + b$$, có mọi đầu vào $$h$$ đều dương. Gradient theo trọng số của nó là $$\partial L / \partial w = (\partial L / \partial z)\, h$$: một số vô hướng nhân với một vector dương. Vì vậy mỗi ví dụ huấn luyện đẩy mọi trọng số của nơ-ron cùng tăng hoặc cùng giảm. Nếu điểm cần đến đòi hỏi tăng một số trọng số và giảm những trọng số khác, nó phải đi theo đường zig-zag. (Lấy trung bình trên một mini-batch trộn hai dấu lại với nhau, nên vấn đề nhẹ đi.) Đầu ra của tanh có tâm tại 0 nên tránh được vấn đề này. Đó là lý do chính khiến tanh thay thế sigmoid ở các lớp ẩn (và vì sao các [[RNN]] của thập niên 1990 và 2000 dùng tanh).

<figure class="nb-fig">
<div class="nb-widget" data-widget="activations" data-config='{"fns":["relu","leaky","sigmoid","tanh","gelu","silu"],"derivative":true}'></div>
<figcaption>Thử xem: chọn một hàm (hoặc bấm vào tên của nó) để thấy f(x) ở trên và độ dốc f′(x) ở dưới; rê chuột để di chuyển x. Độ dốc của sigmoid không bao giờ vượt quá 0.25, của tanh không bao giờ vượt quá 1; cả hai đều tắt dần về 0 ở hai đuôi (bão hòa). Độ dốc của ReLU bằng đúng 1 khi x &gt; 0 và bằng đúng 0 khi x &lt; 0 (một ReLU chết sẽ nằm mãi ở đó). GELU và SiLU hơi trũng xuống dưới 0 trước khi đi lên.</figcaption>
</figure>

## Mười lớp sigmoid so với mười lớp ReLU {#ten-sigmoid-layers-versus-ten-relu-layers}
Lấy mạng sâu đơn giản nhất có thể: một chuỗi lớp vô hướng $$h_\ell = \phi(h_{\ell-1})$$, mọi trọng số bằng 1, đầu vào $$h_0 = 0$$. Theo [[Chain Rule]], đạo hàm của đầu ra theo đầu vào là tích các độ dốc cục bộ:

$$
\frac{\partial h_{10}}{\partial h_0} = \prod_{\ell=1}^{10} \phi'(h_{\ell-1}) .
$$

**Sigmoid.** Lớp thứ nhất nhận $$z = 0$$ và có độ dốc $$0.25$$. Đầu ra của nó là $$0.5$$, nên lớp thứ hai nhận $$z = 0.5$$ và có độ dốc $$\sigma(0.5)(1 - \sigma(0.5)) = 0.235$$. Các giá trị nhanh chóng hội tụ về điểm bất động $$z \approx 0.659$$, nơi độ dốc bằng $$0.2247$$. Tích của mười độ dốc là

$$
0.25 \times 0.235 \times 0.227 \times \cdots \times 0.2247 \approx 3.9 \times 10^{-7} .
$$

Con số này còn nhỏ hơn cả cận thô $$0.25^{10} \approx 9.5 \times 10^{-7}$$. Gradient đến được lớp đầu tiên chưa bằng một phần triệu gradient ở lớp cuối. Nếu mọi lớp dùng chung một learning rate, các lớp đầu gần như không được huấn luyện. Đây là **bài toán gradient biến mất** (vanishing gradient problem), và là lý do các mạng sâu hơn vài lớp rất khó huấn luyện trước khoảng năm 2010.

**ReLU.** Giờ bắt đầu từ $$h_0 = 1$$ (dương, nên mọi nơ-ron đều hoạt động). Mỗi độ dốc bằng đúng 1 và

$$
\frac{\partial h_{10}}{\partial h_0} = 1^{10} = 1 .
$$

Gradient đến nơi nguyên vẹn. Trong một mạng thật, trọng số cũng góp mặt trong tích này, và giữ phần đóng góp của *chúng* ở quanh 1 là việc của một cách khởi tạo tốt ([[Initialization and Normalization]]); nhưng bản thân hàm kích hoạt không còn làm gradient co lại nữa.

## ReLU: độ dốc bằng một hoặc bằng không {#relu-slope-one-or-zero}
**Rectified linear unit** (ReLU, đơn vị tuyến tính chỉnh lưu) là

$$
\mathrm{ReLU}(z) = \max(0, z), \qquad \mathrm{ReLU}'(z) = \begin{cases} 1 & z > 0 \\ 0 & z < 0 \end{cases}
$$

(tại đúng $$z = 0$$ đạo hàm không xác định; các framework dùng giá trị 0, và trong thực tế điều này gần như không bao giờ quan trọng). ReLU trở thành lựa chọn mặc định, chỗ đứng được AlexNet củng cố vào năm 2012 (xem [[CNN]]), nhờ bốn tính chất:

- **Không bão hòa với đầu vào dương.** Các nơ-ron đang hoạt động cho gradient đi qua nguyên vẹn, như trong ví dụ ở trên.
- **Rẻ.** Chỉ một phép so sánh, không có hàm mũ, ở cả forward pass lẫn backward pass.
- **Thưa.** Khi đầu vào đối xứng quanh 0, khoảng một nửa số nơ-ron cho ra đúng 0 với một ví dụ bất kỳ. Mỗi đầu vào kích hoạt một tập con nơ-ron khác nhau.
- **Tuyến tính từng khúc.** Cả mạng là một hàm tuyến tính từng khúc theo đầu vào: siêu phẳng $$w_j^\top x + b_j = 0$$ của mỗi nơ-ron cắt không gian đầu vào, và bên trong mỗi vùng mạng là tuyến tính ([[Neural Networks]]).

Tính chất đầu tiên thể hiện ngay ở tốc độ huấn luyện. Trong bài báo AlexNet, một CNN nhỏ dùng ReLU đạt lỗi huấn luyện 25% nhanh gấp sáu lần so với cùng mạng đó dùng tanh (Hình 1).

<figure class="nb-fig">
<img src="/assets/img/notebook/activation-functions-relu-vs-tanh-convergence.jpg" alt="Tỉ lệ lỗi huấn luyện từ 0 đến 0.75 theo số epoch từ 0 đến 40. Một đường liền giảm dốc và chạm 0.25 vào khoảng epoch 6; một đường nét đứt giảm chậm hơn và chạm 0.25 vào khoảng epoch 36." width="400" loading="lazy">
<figcaption>Hình 1. Lỗi huấn luyện trên CIFAR-10 của một CNN bốn lớp dùng ReLU (đường liền) và dùng tanh (nét đứt), mỗi mạng với learning rate tốt nhất của riêng nó và không có chính quy hóa. Mạng ReLU đạt lỗi huấn luyện 25% sau khoảng 6 epoch, mạng tanh sau khoảng 36 epoch.
<span class="nb-credit">Nguồn: Krizhevsky, Sutskever và Hinton (2012), <a href="https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html">ImageNet Classification with Deep Convolutional Neural Networks</a>, Fig. 1, qua <a href="https://cs231n.github.io/neural-networks-1/">CS231n</a>.</span></figcaption>
</figure>

### ReLU chết {#dead-relus}
Phần phẳng cũng có cái giá của nó. Nếu tiền kích hoạt (pre-activation) $$z = w^\top x + b$$ của một nơ-ron âm với *mọi* đầu vào huấn luyện, đầu ra của nó luôn bằng 0, và gradient theo mọi trọng số đi vào nó cũng vậy. Không gì kéo nó sống lại được: nơ-ron đó đã **chết** (dead). Nguyên nhân thường gặp là một bước cập nhật lớn (learning rate đặt quá cao, hoặc gradient tăng vọt) đẩy $$b$$ về rất âm. Nơ-ron chết làm phí năng lực của mạng nhưng không làm hỏng quá trình huấn luyện; trong một mạng chọn siêu tham số kém, một tỉ lệ đáng kể nơ-ron có thể chết.

Cách khắc phục là cho phía âm một độ dốc nhỏ, để gradient không bao giờ biến mất hoàn toàn:

- **Leaky ReLU**: $$\max(\alpha z, z)$$ với $$\alpha$$ nhỏ và cố định, thường là $$0.01$$.
- **PReLU**: giống như trên, nhưng $$\alpha$$ được học riêng cho từng kênh.
- **ELU**: bằng $$z$$ khi $$z > 0$$ và bằng $$\alpha(e^{z} - 1)$$ khi $$z \le 0$$, có đầu ra gần với trung bình 0 hơn và, với giá trị thường dùng $$\alpha = 1$$, không bị gãy tại 0.

Trong thực tế, ReLU thường, với cách khởi tạo và learning rate hợp lý, đã chạy tốt; các biến thể leaky chỉ cải thiện chút ít, nếu có.

## ReLU trơn: GELU và SiLU {#smooth-relus-gelu-and-silu}
Transformer chủ yếu dùng các hàm trơn, trông giống ReLU khi $$\lvert z \rvert$$ lớn nhưng cong mềm quanh 0.

**GELU** (Gaussian Error Linear Unit, dùng trong BERT và GPT-2) nhân đầu vào với hàm phân phối tích lũy (CDF) $$\Phi$$ của phân phối chuẩn tắc:

$$
\mathrm{GELU}(z) = z \, \Phi(z), \qquad \Phi(z) = P(Z \le z), \quad Z \sim \mathcal{N}(0, 1) .
$$

Có thể hiểu thế này: ReLU nhân $$z$$ với một cổng cứng $$\mathbb{1}[z > 0]$$; GELU nhân nó với *xác suất* để một biến [[Gaussian]] chuẩn tắc nhỏ hơn $$z$$, tức là một cổng mềm mở ra từ từ. Đầu vào dương lớn đi qua gần như nguyên vẹn ($$\Phi(3) \approx 0.999$$), đầu vào âm lớn bị đưa về 0, còn ở khoảng giữa, đầu ra chuyển tiếp một cách trơn: $$\mathrm{GELU}(1) = 0.841$$ và $$\mathrm{GELU}(-1) = -0.159$$. Vì $$\Phi$$ cần đến hàm lỗi (error function), GELU thường được tính bằng công thức xấp xỉ $$0.5\,z\,\big(1 + \tanh\big(\sqrt{2/\pi}\,(z + 0.044715\, z^3)\big)\big)$$.

**SiLU**, còn gọi là **Swish**, dùng sigmoid làm cổng mềm:

$$
\mathrm{SiLU}(z) = z \, \sigma(z) .
$$

Vì $$\Phi(z) \approx \sigma(1.702\, z)$$, GELU và SiLU là họ hàng gần: $$\mathrm{SiLU}(1) = 0.731$$, thấp hơn GELU một chút vì cổng của nó mở chậm hơn.

Cả hai đều **không đơn điệu**: chúng trũng xuống dưới 0 trước khi đi lên. Cực tiểu của GELU khoảng $$-0.170$$ tại $$z \approx -0.75$$; của SiLU khoảng $$-0.278$$ tại $$z \approx -1.28$$. Độ dốc của chúng khác 0 với các đầu vào hơi âm, nên nơ-ron không chết, và chúng trơn ở mọi nơi, điều được cho là giúp việc tối ưu dễ hơn. Mức cải thiện so với ReLU chỉ thấy qua thực nghiệm và thường nhỏ. Trong bài báo về GELU (Hendrycks and Gimpel, 2016), sai số kiểm tra trên CIFAR-100 là 20.74% với GELU và 21.77% với ReLU, còn trên CIFAR-10 là 7.89% so với 8.16%. Trong phép so sánh trên Transformer ở dưới, khi huấn luyện xong, cả GELU lẫn SiLU đều không hơn ReLU.

## Gated linear unit: SwiGLU {#gated-linear-units-swiglu}
Khối MLP trong Transformer hiện đại tiến thêm một bước: để mạng tự *học* cái cổng của mình. Một **gated linear unit** (GLU, đơn vị tuyến tính có cổng) tính hai ánh xạ tuyến tính của đầu vào rồi nhân chúng với nhau theo từng phần tử:

$$
\mathrm{SwiGLU}(x) = W_2 \big( \mathrm{SiLU}(W_1 x) \odot W_3 x \big) .
$$

Ở đây $$W_1 x$$ và $$W_3 x$$ là hai phép chiếu lên chiều ẩn, $$\odot$$ là tích theo từng phần tử, và $$W_2$$ chiếu trở lại. Hãy so với GELU, vốn dùng một hàm cố định của chính $$z$$ làm cổng cho $$z$$: trong SwiGLU, cổng $$\mathrm{SiLU}(W_1 x)$$ và tín hiệu đi qua cổng $$W_3 x$$ là hai đặc trưng riêng biệt, đều được học. Vì vậy nó không còn là một "hàm kích hoạt" theo nghĩa hẹp nữa, mà là một lớp nhỏ có phép nhân. Tích của hai số hạng tuyến tính khiến MLP có dạng bậc hai theo đầu vào ở gần 0, một khối cơ bản phong phú hơn một đường dốc (ramp) như ReLU.

Vì SwiGLU có ba ma trận thay vì hai, chiều ẩn được giảm xuống khoảng $$\tfrac{2}{3} \cdot 4d = \tfrac{8}{3} d$$ để giữ nguyên số tham số của một MLP $$4d$$ tiêu chuẩn; bài [[Transformer]] có phép đếm này.

### Cái cổng có thật sự giúp ích? {#does-the-gate-really-help}
Shazeer (2020) huấn luyện cùng một Transformer encoder-decoder 12 lớp với các loại MLP khác nhau, thu các bản có cổng còn 2/3 chiều ẩn để mọi mô hình có cùng kích thước và chi phí:

| Loại MLP, cùng số tham số và lượng tính toán | Cổng | Loss trên dữ liệu giữ lại |
|---|---|---|
| ReLU | không có | 1.677 |
| GELU | không có | 1.679 |
| Swish (SiLU) | không có | 1.683 |
| Bilinear | $$W_1 x$$, không phi tuyến | 1.648 |
| ReGLU | $$\mathrm{ReLU}(W_1 x)$$ | 1.645 |
| SwiGLU | $$\mathrm{SiLU}(W_1 x)$$ | 1.636 |
| GEGLU | $$\mathrm{GELU}(W_1 x)$$ | 1.633 |

Có hai điều đáng chú ý. Thay ReLU bằng một hàm trơn không đem lại gì, trong khi mọi bản có cổng trong bảng đều tốt hơn. Và bản bilinear, chỉ là tích của hai ánh xạ tuyến tính, đã đạt phần lớn mức cải thiện. Vậy lợi ích có vẻ đến từ *phép nhân*, không phải từ hình dạng chính xác của đường cong trong cổng. Mức cải thiện nhỏ, khoảng 0.04 về loss, nhưng vượt trên mức nhiễu: trong các lần chạy ngắn hơn, lặp lại bốn lần, loss chỉ dao động 0.01 trở xuống. Một nghiên cứu độc lập của Narang et al. (2021) thử nhiều thay đổi từng được đề xuất cho Transformer; ít thay đổi có ích, nhưng SwiGLU và GEGLU thì có, mà không làm chậm đi.

Chưa ai có lời giải thích được mọi người chấp nhận. Một cách giải thích hợp lý: phép nhân cho phép một đặc trưng trực tiếp bật hoặc tắt một đặc trưng khác, điều mà MLP dùng ReLU phải ghép từ nhiều nơ-ron. Bài báo của Shazeer không đưa ra lời giải thích nào và quy công cho "divine benevolence" (lòng nhân từ của thánh thần).

### Các mô hình hiện nay dùng gì {#what-current-models-use}

| Mô hình | Hàm kích hoạt trong MLP | Chiều ẩn / $$d$$ |
|---|---|---|
| BERT-base (2018) | GELU | 4 |
| Llama 3.1 8B (2024) | SwiGLU | 3.5 |
| OLMo 2 7B (2024) | SwiGLU | 2.69 |
| Gemma 3 4B (2025) | GEGLU | 4 |
| Qwen3 8B (2025) | SwiGLU | 3 |

Việc chọn hàm kích hoạt gần như đã ngã ngũ: khóa CS336 của Stanford (2026) gọi các đơn vị có cổng là lựa chọn đồng thuận và ghi nhận rằng phần lớn mô hình từ 2023 dùng SwiGLU, còn Gemma dùng GEGLU. Chiều ẩn thì chưa thống nhất; nhiều mô hình dùng lớn hơn $$\tfrac83 d$$. Cổng cũng không phải điều bắt buộc: GPT-3 dùng GELU thường, còn Nemotron-4 (2024) dùng ReLU bình phương, $$\max(0, z)^2$$, không có cổng.

ReLU còn giữ một lợi thế: những số 0 tuyệt đối. Trong OPT, một mô hình ngôn ngữ dùng ReLU, hơn 90% giá trị kích hoạt của MLP bằng 0, và bỏ qua chúng giúp giảm 32% lượng tính toán cho mỗi token (Mirzadeh et al., 2023). Đầu ra của SiLU và GELU tuy nhỏ nhưng gần như không bao giờ đúng bằng 0, nên không bỏ qua được gì. Điều này quan trọng khi nút thắt là chạy mô hình trên một thiết bị nhỏ.

**Trong thực tế:** với một Transformer mới, hãy dùng SwiGLU hoặc GEGLU ở $$\tfrac83 d$$. Với một CNN hay MLP nhỏ, hãy bắt đầu bằng ReLU; đổi hàm kích hoạt hiếm khi là cách dùng thời gian tinh chỉnh tốt nhất. Khi fine-tune một mô hình đã pretrain, hãy giữ nguyên hàm kích hoạt mà nó được huấn luyện cùng.

## Hàm kích hoạt ở đầu ra là chuyện khác {#output-activations-are-a-different-question}
Mọi điều ở trên nói về các lớp **ẩn**, nơi mục tiêu là cho gradient đi qua. Hàm kích hoạt ở **đầu ra** được chọn theo dạng của mục tiêu và theo loss ([[Loss Functions]]), và đi cặp với loss đó để gradient có dạng đơn giản:

| bài toán | hàm kích hoạt đầu ra | loss |
|---|---|---|
| hồi quy | không có (hàm đồng nhất) | sai số bình phương |
| nhị phân hoặc đa nhãn | sigmoid cho từng đầu ra | binary cross-entropy |
| một trong $$K$$ lớp | [[Softmax]] | cross-entropy |

Trong mỗi trường hợp, gradient theo đầu ra của lớp tuyến tính cuối cùng đều là "dự đoán trừ mục tiêu" (khi viết sai số bình phương là $$\tfrac12 (\hat y - y)^2$$). Với sigmoid và softmax, đó là vì đạo hàm của hàm log trong loss triệt tiêu đạo hàm của hàm kích hoạt đầu ra (được chứng minh trong [[Logistic Regression]] và [[Softmax]]). Sự triệt tiêu này cũng giải thích vì sao sigmoid dùng ở đầu ra vẫn ổn dù nó là một lựa chọn tồi cho lớp ẩn: ở đầu ra, loss xóa đi tác hại của hiện tượng bão hòa.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tính độ dốc $$\sigma'(z)$$ của sigmoid tại $$z = 0$$ và tại $$z = \ln 3$$.</summary>

Dùng $$\sigma'(z) = \sigma(z)(1 - \sigma(z))$$. Tại $$z = 0$$, $$\sigma = 1/2$$ nên độ dốc là $$1/4$$, cũng là giá trị lớn nhất. Tại $$z = \ln 3$$, $$e^{-z} = 1/3$$, nên $$\sigma = 1/(1 + 1/3) = 3/4$$ và độ dốc là $$3/4 \cdot 1/4 = 3/16 \approx 0.19$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao một mạng gồm hai mươi lớp tuyến tính, không có hàm kích hoạt, cũng chỉ biểu diễn được những gì một lớp tuyến tính làm được?</summary>

Hợp của các ánh xạ tuyến tính vẫn là tuyến tính: $$W^{(2)} W^{(1)} x = W x$$ với $$W = W^{(2)} W^{(1)}$$, và khi có bias thì kết quả vẫn chỉ là một ánh xạ affine. Chỉ cần đặt một hàm $$\phi$$ không phải đa thức giữa các lớp là phép gộp này không còn đúng nữa (xem [Một hàm nhỏ, hai nhiệm vụ](#two-jobs-for-one-small-function)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Sigmoid là lựa chọn tồi cho lớp ẩn. Vậy có nên bỏ luôn sigmoid ở đầu ra của một bộ phân loại nhị phân không?</summary>

Không. Ở đầu ra, sigmoid đi cặp với binary cross-entropy, và gradient theo logit chỉ đơn giản là $$p - y$$: hàm log trong loss triệt tiêu hai đuôi phẳng của sigmoid. Bão hòa chỉ gây hại khi sigmoid được xếp chồng trong các lớp ẩn (xem [Hàm kích hoạt ở đầu ra là chuyện khác](#output-activations-are-a-different-question)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Sau một lần gradient tăng vọt, một phần ba số nơ-ron trong một lớp ReLU cho ra 0 với mọi mẫu huấn luyện. Vì sao chúng không tự hồi phục, và làm gì để tránh chuyện này?</summary>

Khi $$z = w^\top x + b < 0$$ với mọi đầu vào, độ dốc của nơ-ron bằng 0 ở khắp nơi, nên mọi trọng số đi vào nó đều nhận gradient bằng 0 và không gì kéo nó về được: các nơ-ron đó đã chết. Learning rate nhỏ hơn (hoặc cắt gradient) giúp tránh cú tăng vọt, còn Leaky ReLU, ELU, GELU hay SiLU giữ độ dốc khác 0 cho đầu vào âm.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một Transformer với $$d = 768$$ có MLP dùng ReLU với chiều ẩn $$4d$$. Nếu chuyển sang SwiGLU, chiều ẩn phải là bao nhiêu để số tham số không đổi?</summary>

MLP dùng ReLU có hai ma trận $$d \times 4d$$, tức $$8d^2$$ trọng số. SwiGLU có ba ma trận $$d \times h$$, tức $$3dh$$ trọng số, nên $$h = 8d/3 = 2048$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đồng nghiệp nói: "SwiGLU hơn ReLU vì SiLU trơn." Những dòng nào trong bảng so sánh phản bác điều này?</summary>

MLP dùng SiLU không có cổng (1.683) không hơn ReLU (1.677), nên ở đó chỉ riêng tính trơn không giúp gì. ReGLU, có cổng bị gãy khúc, đạt 1.645, còn lớp bilinear, có cổng không hề phi tuyến, đạt 1.648. Điểm chung của các mô hình tốt hơn là tích của hai phép chiếu được học (xem [Cái cổng có thật sự giúp ích?](#does-the-gate-really-help)).

</details>

## Tìm hiểu thêm {#learn-more}
- [CS231n course notes](https://cs231n.github.io/): "Neural Networks Part 1", phần nói về các hàm kích hoạt thường dùng.
- [Deep Learning book](https://www.deeplearningbook.org/): chương 6 (Deep Feedforward Networks), phần về các nơ-ron ẩn (hidden units).
- [Dive into Deep Learning](https://d2l.ai/): chương Multilayer Perceptrons, các hàm kích hoạt kèm đồ thị đạo hàm của chúng.
- [Shazeer, GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202): năm trang, nguồn của bảng so sánh.
- [Narang et al., Do Transformer Modifications Transfer Across Implementations and Applications?](https://arxiv.org/abs/2102.11972): kiểm chứng độc lập xem thay đổi kiến trúc nào thật sự có ích.
- [Stanford CS336](https://cs336.stanford.edu/), bài giảng 3 về kiến trúc: các mô hình ngôn ngữ gần đây dùng gì, và bằng chứng cho từng lựa chọn.
- [Mirzadeh et al., ReLU Strikes Back](https://arxiv.org/abs/2310.04564): lập luận ủng hộ ReLU khi chi phí inference quan trọng.
