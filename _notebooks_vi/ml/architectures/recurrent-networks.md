---
title: Recurrent Neural Networks
subtitle: "Mạng nơ-ron hồi quy"
updated: 2027-01-02
order: 2
tags: [deep-learning, sequences]
aliases: [RNN]
---
> **Vì sao quan trọng?** Văn bản, tiếng nói và chuỗi thời gian đều là những chuỗi có độ dài thay đổi. Recurrent neural network (RNN, mạng nơ-ron hồi quy) đọc chúng từng bước một, đồng thời mang theo một trạng thái ẩn (hidden state), một bản tóm tắt được cập nhật liên tục về mọi thứ đã thấy cho tới lúc đó. RNN, và một dạng cải tiến của nó gọi là LSTM, là mô hình chuỗi tiêu chuẩn cho đến khoảng năm 2017. Chúng có hai điểm yếu. Tín hiệu huấn luyện từ các bước đầu phai dần khi đi qua chuỗi, và các bước phải được tính lần lượt, vốn chậm trên GPU. Hai điểm yếu này giải thích vì sao [[Attention]] và [[Transformer]] đã thay thế chúng.

**Cần biết trước:** [[Neural Networks]] · [[Activation Functions]] · [[Backpropagation]]<br>**Đọc tiếp:** [[Embeddings]] · [[Attention]] · [[State-Space Models]] · [[Language Models]]
{: .nb-path}

## Đọc một chuỗi từng bước một {#reading-a-sequence-one-step-at-a-time}
Một [[Neural Networks|MLP]] nhận đầu vào có kích thước cố định. Một câu thì không có kích thước cố định, và nghĩa của nó phụ thuộc vào thứ tự: "dog bites man" (chó cắn người) khác "man bites dog" (người cắn chó). Ta có thể thêm các từ rỗng cho đến khi mọi câu đều dài bằng một độ dài tối đa (gọi là **padding**) rồi đưa cả câu vào một MLP. Nhưng MLP có trọng số riêng cho từng vị trí, nên một mẫu học được ở vị trí 3 sẽ phải học lại ở vị trí 30, giống như một lớp dense trên ảnh phải học lại một cạnh ở mọi điểm ảnh ([[CNN]]).

RNN làm với trục thời gian điều mà phép tích chập làm với không gian: nó **dùng chung trọng số ở mọi vị trí**. Nó đọc đầu vào $$x_1, x_2, \dots, x_T$$ lần lượt từng vector, trong đó $$T$$ là độ dài của chuỗi. Văn bản trước hết được cắt thành các **token**, tức là từ hoặc mẩu của từ, và khi đó $$x_t$$ là một dãy số đại diện cho token $$t$$, gọi là [[Embeddings|embedding]] của nó. Mạng giữ một **trạng thái ẩn** $$h_t$$, một vector gồm $$d_h$$ con số, được cập nhật theo cùng một quy tắc ở mọi bước:

$$
h_t = \tanh\big( W_{hh} \, h_{t-1} + W_{xh} \, x_t + b \big), \qquad \hat{y}_t = W_{hy} \, h_t .
$$

- $$W_{xh}$$ đọc đầu vào mới. Nó có kích thước $$d_h \times d_x$$, trong đó $$d_x$$ là số thành phần của $$x_t$$.
- $$W_{hh}$$, kích thước $$d_h \times d_h$$, mang trạng thái cũ $$h_{t-1}$$ đi tiếp.
- $$b$$ là một vector bias.
- $$\tanh$$ áp dụng lên từng thành phần và nén nó vào khoảng từ −1 đến 1 ([[Activation Functions]]).
- $$\hat{y}_t$$ là đầu ra ở bước $$t$$, được tính từ trạng thái bằng $$W_{hy}$$. Trong một mô hình dự đoán token tiếp theo, nó chứa một điểm số (logit) cho mỗi token có thể có.

Trạng thái ban đầu $$h_0$$ thường bằng 0. Ba ma trận và bias giống nhau ở mọi bước, nên số tham số không phụ thuộc vào $$T$$, và một mạng duy nhất xử lý được chuỗi có độ dài bất kỳ.

Trạng thái ẩn là bộ nhớ của mạng: $$h_t$$ là hàm của $$x_1, \dots, x_t$$ và không gì khác, nên mọi điều mạng biết về quá khứ đều phải gói gọn trong $$d_h$$ con số đó.

### Ví dụ ba bước {#a-three-step-example}
Lấy RNN nhỏ nhất có thể, trong đó trạng thái và mỗi đầu vào chỉ là một con số. Cho trọng số hồi quy bằng 0.5, trọng số đầu vào bằng 1 và bias bằng 0, nên $$h_t = \tanh(0.5 \, h_{t-1} + x_t)$$. Bắt đầu từ $$h_0 = 0$$ và đưa vào $$x = (1, 0, 0)$$: số 1 ở bước đầu tiên, sau đó không có gì nữa.

- $$t = 1$$: $$h_1 = \tanh(0 + 1) = 0.762$$.
- $$t = 2$$: $$h_2 = \tanh(0.5 \cdot 0.762 + 0) = \tanh(0.381) = 0.363$$.
- $$t = 3$$: $$h_3 = \tanh(0.5 \cdot 0.363 + 0) = \tanh(0.182) = 0.180$$.

Dấu vết của số 1 đó giảm khoảng một nửa sau mỗi bước, vì trọng số hồi quy là 0.5 và $$\tanh(z) \approx z$$ khi $$z$$ nhỏ. Từ bước 1 đến bước 10, nó bị giảm một nửa 9 lần, nên ở bước 10 chỉ còn khoảng 0.2% của $$h_1$$ ($$0.5^{9} \approx 0.002$$). Việc huấn luyện gặp cùng vấn đề theo chiều ngược lại: gradient co lại khi đi ngược qua các bước, như mục về gradient biến mất (vanishing gradient) sẽ cho thấy.

## Trải RNN ra theo thời gian {#unrolling-an-rnn}
Khi vẽ vòng lặp trải ra theo thời gian, RNN trở thành một mạng truyền thẳng (feedforward) bình thường, tức là mạng không có vòng lặp, với mỗi bước thời gian là một lớp, và mọi lớp đều dùng chung trọng số (Hình 1).

<figure class="nb-fig">
<svg viewBox="0 0 600 230" width="600" role="img" aria-label="Một ô RNN vẽ với vòng lặp, và cùng ô đó được trải ra qua bốn bước thời gian dùng chung trọng số">
<defs><marker id="rnn-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path class="f1" d="M0,0 L10,5 L0,10 Z"/></marker><marker id="rnn-arrow2" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path class="f2" d="M0,0 L10,5 L0,10 Z"/></marker></defs>
<text class="tb tc" x="70" y="20">thu gọn</text>
<rect class="fm" x="46" y="97" width="48" height="36" rx="6"/><rect class="ax" x="46" y="97" width="48" height="36" rx="6"/><text class="t tc" x="70" y="120">h</text>
<text class="t tc" x="70" y="197">xₜ</text>
<line class="c1" x1="70" y1="183" x2="70" y2="135" marker-end="url(#rnn-arrow)"/>
<line class="c1" x1="70" y1="97" x2="70" y2="53" marker-end="url(#rnn-arrow)"/>
<text class="t tc" x="70" y="45">ŷₜ</text>
<path class="c2 thick" d="M94,107 C140,75 140,155 96,123" fill="none" marker-end="url(#rnn-arrow2)"/>
<text class="ts" x="112" y="78">W_hh</text>
<text class="tb tc" x="172" y="120">=</text>
<text class="tb tc" x="395" y="20">trải ra qua 4 bước</text>
<text class="t tc" x="205" y="120">h₀</text>
<line class="c2 thick" x1="218" y1="115" x2="239" y2="115" marker-end="url(#rnn-arrow2)"/>
<rect class="fm" x="241" y="97" width="48" height="36" rx="6"/><rect class="ax" x="241" y="97" width="48" height="36" rx="6"/><text class="t tc" x="265" y="120">h₁</text>
<text class="t tc" x="265" y="197">x₁</text>
<line class="c1" x1="265" y1="183" x2="265" y2="135" marker-end="url(#rnn-arrow)"/>
<line class="c1" x1="265" y1="97" x2="265" y2="53" marker-end="url(#rnn-arrow)"/>
<text class="t tc" x="265" y="45">ŷ₁</text>
<line class="c2 thick" x1="289" y1="115" x2="329" y2="115" marker-end="url(#rnn-arrow2)"/>
<rect class="fm" x="331" y="97" width="48" height="36" rx="6"/><rect class="ax" x="331" y="97" width="48" height="36" rx="6"/><text class="t tc" x="355" y="120">h₂</text>
<text class="t tc" x="355" y="197">x₂</text>
<line class="c1" x1="355" y1="183" x2="355" y2="135" marker-end="url(#rnn-arrow)"/>
<line class="c1" x1="355" y1="97" x2="355" y2="53" marker-end="url(#rnn-arrow)"/>
<text class="t tc" x="355" y="45">ŷ₂</text>
<line class="c2 thick" x1="379" y1="115" x2="419" y2="115" marker-end="url(#rnn-arrow2)"/>
<rect class="fm" x="421" y="97" width="48" height="36" rx="6"/><rect class="ax" x="421" y="97" width="48" height="36" rx="6"/><text class="t tc" x="445" y="120">h₃</text>
<text class="t tc" x="445" y="197">x₃</text>
<line class="c1" x1="445" y1="183" x2="445" y2="135" marker-end="url(#rnn-arrow)"/>
<line class="c1" x1="445" y1="97" x2="445" y2="53" marker-end="url(#rnn-arrow)"/>
<text class="t tc" x="445" y="45">ŷ₃</text>
<line class="c2 thick" x1="469" y1="115" x2="509" y2="115" marker-end="url(#rnn-arrow2)"/>
<rect class="fm" x="511" y="97" width="48" height="36" rx="6"/><rect class="ax" x="511" y="97" width="48" height="36" rx="6"/><text class="t tc" x="535" y="120">h₄</text>
<text class="t tc" x="535" y="197">x₄</text>
<line class="c1" x1="535" y1="183" x2="535" y2="135" marker-end="url(#rnn-arrow)"/>
<line class="c1" x1="535" y1="97" x2="535" y2="53" marker-end="url(#rnn-arrow)"/>
<text class="t tc" x="535" y="45">ŷ₄</text>
<text class="ts tc" x="310.0" y="105">W_hh</text>
<text class="ts tc" x="400.0" y="105">W_hh</text>
<text class="ts tc" x="490.0" y="105">W_hh</text>
<text class="ts tc" x="300" y="226">cùng W_xh, W_hh, W_hy ở mọi bước; gradient chạy ngược theo các mũi tên cam</text>
</svg>
<figcaption>Hình 1. Bên trái: ô RNN với vòng lặp hồi quy (trọng số W_hh). Bên phải: cùng ô đó được trải ra qua bốn bước. Mỗi bản sao đọc một đầu vào x_t, cập nhật trạng thái và đưa ra một đầu ra ŷ_t; mọi bản sao dùng chung trọng số. Backpropagation through time chỉ là backpropagation thông thường trên đồ thị đã trải ra, và gradient từ ŷ₄ về h₁ phải đi qua W_hh ba lần.</figcaption>
</figure>

**Huấn luyện.** Một mô hình ngôn ngữ được huấn luyện để dự đoán token tiếp theo của văn bản. Đầu ra ở bước $$t$$ dự đoán token $$t + 1$$, và loss là tổng các [[Cross-Entropy|cross-entropy]] của mọi bước:

$$
L = \sum_{t=1}^{T} \ell_t, \qquad \ell_t = -\log \mathrm{softmax}(\hat{y}_t)_{x_{t+1}} .
$$

Hàm [[Softmax]] biến các điểm số $$\hat{y}_t$$ thành xác suất, và chỉ số dưới $$x_{t+1}$$ chọn ra xác suất của token thực sự đứng tiếp theo. Chẳng hạn, nếu mô hình cho token đó xác suất 0.25, loss của bước này là $$-\log 0.25 \approx 1.39$$.

Trong lúc huấn luyện, mỗi bước đọc token đúng trước đó lấy từ văn bản, chứ không phải token mà mô hình tự dự đoán (**teacher forcing**). Nhờ vậy một dự đoán sai không làm hỏng đầu vào của các bước sau.

**Backpropagation through time** (BPTT, lan truyền ngược qua thời gian) là [[Backpropagation]] trên mạng đã trải ra. Một trọng số dùng chung ảnh hưởng đến loss qua mọi bước có dùng nó, nên gradient của nó là tổng các gradient của nó ở mọi bước thời gian, ví dụ

$$
\frac{\partial L}{\partial W_{hh}} = \sum_{t=1}^{T} \Big( \delta_t \odot (1 - h_t^2) \Big) h_{t-1}^\top , \qquad \delta_t = \frac{\partial L}{\partial h_t} ,
$$

trong đó $$1 - h_t^2$$ là độ dốc của tanh ở bước $$t$$, tính cho từng thành phần, còn $$\odot$$ nhân hai vector theo từng thành phần. Số hạng $$\delta_t$$ gom gradient từ hai nơi: từ đầu ra ở bước $$t$$, và từ mọi bước sau đó, vốn phụ thuộc vào $$h_t$$ thông qua $$h_{t+1}$$. Vì vậy phép tính bắt đầu ở bước cuối cùng rồi đi lùi về bước đầu tiên.

Backward pass cần toàn bộ $$T$$ trạng thái ẩn, nên bộ nhớ tăng tuyến tính theo $$T$$. Với chuỗi dài, như vậy là quá nhiều. **Truncated BPTT** (BPTT cắt ngắn) chia chuỗi thành các đoạn (chẳng hạn 100 bước). Forward pass vẫn mang trạng thái ẩn từ đoạn này sang đoạn kia, nhưng gradient dừng lại ở ranh giới của mỗi đoạn. Cái giá phải trả là không trọng số nào được chỉnh vì một lỗi có nguyên nhân nằm ở đoạn trước đó.

## Vì sao gradient biến mất hoặc bùng nổ {#why-gradients-vanish-or-explode}
Trạng thái ở một bước sớm $$t$$ còn ảnh hưởng bao nhiêu đến loss ở một bước sau đó, $$T$$? Hãy bắt đầu với RNN vô hướng ở trên, $$h_t = \tanh(0.5 \, h_{t-1} + x_t)$$. Một thay đổi nhỏ ở $$h_{t-1}$$ bị nhân với trọng số 0.5, rồi nhân với độ dốc của tanh, không quá 1. Vậy mỗi bước chỉ truyền đi nhiều nhất một nửa thay đổi đó, và sau 30 bước chỉ còn lại nhiều nhất $$0.5^{30} \approx 10^{-9}$$ của nó. Nếu trọng số là 1.1 thay vì 0.5, và độ dốc của tanh gần 1, thay đổi đó sẽ lớn lên, tối đa $$1.1^{30} \approx 17$$ lần.

Khi trạng thái là vector, lập luận vẫn vậy, chỉ thay trọng số bằng ma trận $$W_{hh}$$. Theo [[Chain Rule|quy tắc chuỗi]], ảnh hưởng đi qua mọi bước ở giữa:

$$
\frac{\partial h_T}{\partial h_t} = \prod_{k=t+1}^{T} \frac{\partial h_k}{\partial h_{k-1}} = \prod_{k=t+1}^{T} \mathrm{diag}\big(1 - h_k^2\big) \, W_{hh} .
$$

Ký hiệu $$\prod$$ nghĩa là "nhân tất cả lại". Mỗi thừa số là một bước hồi quy: trước hết nhân với $$W_{hh}$$, rồi nhân với độ dốc của tanh. $$\mathrm{diag}(\cdot)$$ là ma trận có các độ dốc này trên đường chéo và bằng 0 ở những chỗ khác.

Vậy tích này chứa $$T - t$$ bản sao của *cùng một* ma trận $$W_{hh}$$. Để biết nó có thể lớn đến đâu, ta dùng chuẩn của ma trận, viết là $$\lVert W \rVert$$: hệ số lớn nhất mà ma trận có thể kéo giãn một vector, cũng chính là giá trị kỳ dị lớn nhất của nó ([[SVD]]). Chỉ cần hai điều. Chuẩn của một tích không vượt quá tích các chuẩn. Và độ dốc của tanh không bao giờ vượt quá 1, nên $$\lVert \mathrm{diag}(1 - h_k^2) \rVert \le 1$$. Kết hợp lại:

$$
\Big\lVert \frac{\partial h_T}{\partial h_t} \Big\rVert \le \lVert W_{hh} \rVert^{\,T-t} .
$$

Nếu giá trị kỳ dị lớn nhất của $$W_{hh}$$ nhỏ hơn 1, thì mỗi bước đi lùi, gradient bị nhân với một số không vượt quá giá trị đó. Với giá trị kỳ dị lớn nhất bằng 0.9 và 30 bước, nó còn lại nhiều nhất $$0.9^{30} \approx 0.04$$.

Nếu $$W_{hh}$$ có một [[Eigenvalues|trị riêng]] có độ lớn trên 1, thì một thay đổi theo hướng vector riêng tương ứng có thể lớn lên đúng bấy nhiêu lần ở mỗi bước. Thứ có thể hãm nó lại là độ dốc của tanh. Khi đầu vào của tanh ở xa 0, đầu ra của nó gần bằng 1 hoặc −1 và hầu như không đổi nữa (nó bị *bão hòa*), nên độ dốc gần bằng 0. (Nếu bỏ tanh, tích chỉ còn là $$W_{hh}^{T-t}$$, và khi $$T - t$$ lớn thì nó tăng hay giảm như lũy thừa cùng bậc của độ lớn trị riêng lớn nhất.)

Gradient *biến mất* không làm việc huấn luyện dừng lại, vì gradient từ các bước gần vẫn lớn. Thứ mà mạng không học được là các **phụ thuộc xa** (long-range dependency), tức mối liên hệ giữa những bước cách xa nhau. Giả sử động từ ở bước 40 phải hợp với chủ ngữ ở bước 2. Gradient dạy điều này phải đi lùi 38 bước. Với hệ số 0.9 mỗi bước, khi về tới nơi nó chỉ còn khoảng $$0.9^{38} \approx 0.02$$ độ lớn ban đầu, và bị gradient lớn hơn nhiều từ các từ ở gần che lấp. Trong thực tế, các RNN thường chỉ học được những phụ thuộc trải dài khoảng 10 đến 20 bước, xa hơn thì gần như không.

<figure class="nb-fig">
<div class="nb-widget" data-widget="rnn-unroll" data-config='{"rho":0.9,"T":30,"tanh":true}'></div>
<figcaption>Thử xem: backpropagation through time trong một RNN có 8 đơn vị ẩn. Ma trận hồi quy W bằng một số ρ nhân với một ma trận trực giao, tức ma trận không làm thay đổi độ dài của vector. Vì vậy mọi giá trị kỳ dị của W đều bằng ρ. Chuẩn của gradient ở bước t không vượt quá ρ^(T−t) (nét đứt), đúng là cận đã chứng minh ở trên. Với ρ = 0.9, cận này giảm xuống dưới 0.05 sau 30 bước; bản thân gradient còn giảm sâu hơn nhiều, xuống khoảng 10⁻⁶, vì độ dốc của tanh làm nó nhỏ thêm ở mỗi bước. Tắt tanh thì hai đường trùng nhau; khi đó đẩy ρ lên quá 1 một chút thì gradient lại tăng. Khi bật tanh, gradient ở đây vẫn biến mất ngay cả với ρ = 1.5.</figcaption>
</figure>

**Gradient clipping** (cắt gradient) xử lý các gradient bùng nổ. Gọi $$g$$ là gradient của mọi trọng số, viết thành một vector dài. Nếu chuẩn (độ dài) của nó vượt quá một ngưỡng $$c$$ chọn trước, ta co nó về độ dài $$c$$:

$$
g \leftarrow g \cdot \min\Big(1, \frac{c}{\lVert g \rVert}\Big) .
$$

Với $$c = 1$$, một gradient có chuẩn 50 bị chia cho 50, còn một gradient có chuẩn 0.3 được giữ nguyên. Hướng không đổi, chỉ độ dài bị giới hạn, nên một gradient khổng lồ đơn lẻ không thể hất văng trọng số đi quá xa. Cắt theo chuẩn của tất cả gradient gộp lại, thường với $$c = 1$$, đến nay vẫn là cách làm tiêu chuẩn khi huấn luyện Transformer. Nó không giúp gì cho gradient biến mất, vì nó không bao giờ làm gradient lớn lên. Vấn đề đó phải giải quyết bằng thay đổi kiến trúc.

## LSTM {#the-lstm}
**Long short-term memory** (LSTM, Hochreiter và Schmidhuber 1997) được thiết kế để tránh tích dài các ma trận vốn làm gradient biến mất. Trong RNN thường, trạng thái bị *ghi đè* ở mỗi bước, $$h_t = \tanh(W h_{t-1} + \dots)$$, nên trạng thái cũ lần nào cũng phải đi qua một ma trận và một hàm nén giá trị (tanh). LSTM thêm một trạng thái thứ hai, gọi là **ô nhớ** (cell) $$c_t$$ (không liên quan đến ngưỡng cắt $$c$$ ở trên), và cập nhật nó bằng phép cộng:

$$
c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t .
$$

Ở đây $$\tilde{c}_t$$ là **giá trị ứng viên** (candidate), tức nội dung mới có thể được ghi vào, còn $$\odot$$ là phép nhân từng phần tử. Các vector $$f_t$$ và $$i_t$$ là các **cổng** (gate): mỗi phần tử của chúng là một số từ 0 đến 1, cho biết để bao nhiêu đi qua. Lấy một phần tử của ô nhớ đang chứa 3, và giá trị ứng viên 0.8:

- Với $$f_t = 1$$ và $$i_t = 0$$, phần tử đó là $$1 \cdot 3 + 0 \cdot 0.8 = 3$$, không đổi. Nó có thể được giữ như vậy qua nhiều bước.
- Với $$f_t = 0$$ và $$i_t = 1$$, phần tử đó thành $$0 \cdot 3 + 1 \cdot 0.8 = 0.8$$. Giá trị cũ bị quên đi.
- Với $$f_t = 0.5$$ và $$i_t = 1$$, phần tử đó thành $$0.5 \cdot 3 + 0.8 = 2.3$$.

Cổng thứ ba $$o_t$$ quyết định phần còn lại của mạng được thấy bao nhiêu từ ô nhớ: $$h_t = o_t \odot \tanh(c_t)$$. Vậy có ba cổng:

- **cổng quên** (forget gate) $$f_t$$ quyết định giữ lại bao nhiêu ở mỗi phần tử của ô nhớ;
- **cổng vào** (input gate) $$i_t$$ quyết định ghi vào bao nhiêu từ giá trị ứng viên $$\tilde{c}_t$$;
- **cổng ra** (output gate) $$o_t$$ quyết định đưa ra bao nhiêu từ ô nhớ để thành $$h_t$$.

**Các cổng từ đâu ra.** Mạng tự học chúng. Mỗi cổng là một lớp nhỏ riêng, đọc đầu ra trước đó và đầu vào mới, được nối thành một vector $$[h_{t-1}, x_t]$$, và kết thúc bằng hàm [[Sigmoid]] $$\sigma$$ để giá trị luôn nằm giữa 0 và 1. Mỗi cổng có ma trận trọng số $$W$$ và bias $$b$$ riêng, đánh dấu bằng chữ cái của cổng:

$$
f_t = \sigma(W_f [h_{t-1}, x_t] + b_f), \qquad i_t = \sigma(W_i [h_{t-1}, x_t] + b_i), \qquad o_t = \sigma(W_o [h_{t-1}, x_t] + b_o) .
$$

Giá trị ứng viên được tính từ cùng vector đó, với hàm tanh:

$$
\tilde{c}_t = \tanh(W_c [h_{t-1}, x_t] + b_c) .
$$

<figure class="nb-fig">
<img src="/assets/img/notebook/recurrent-networks-lstm-chain.png" alt="Ba ô LSTM nằm thành hàng, hai ô ngoài bị làm mờ. Ở ô giữa, một đường chạy ngang phía trên mang trạng thái ô nhớ đi qua một nút nhân và một nút cộng; bên dưới là bốn ô màu vàng (sigma, sigma, tanh, sigma) đọc đầu ra trước đó và đầu vào x_t từ một đường chạy ngang phía dưới, rồi đưa vào các nút nhân và cộng; tanh của trạng thái ô nhớ được nhân với cổng cuối cùng để cho ra đầu ra h_t." width="640" loading="lazy">
<figcaption>Hình 2. LSTM trải ra qua ba bước, với bước ở giữa được vẽ chi tiết. Đường chạy ngang phía trên là ô nhớ c_t: nó chỉ được nhân với cổng quên (×) và được cộng thêm (+), không bao giờ đi qua một ma trận trọng số. Bốn ô màu vàng là các lớp học được, từ trái sang phải là f_t, i_t, giá trị ứng viên c̃_t (tanh) và o_t, tất cả đều đọc [h_{t−1}, x_t] từ đường chạy ngang phía dưới; h_t = o_t ⊙ tanh(c_t) đi ra ở phía trên.
<span class="nb-credit">Nguồn: Christopher Olah (2015), <a href="https://colah.github.io/posts/2015-08-Understanding-LSTMs/">Understanding LSTM Networks</a>.</span></figcaption>
</figure>

**Vì sao gradient không bị mất.** Khi $$c_{t-1}$$ thay đổi một chút thì $$c_t$$ thay đổi ra sao? Trong $$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$$, mỗi thành phần của $$c_{t-1}$$ được nhân với cổng quên của nó. (Các cổng cũng phụ thuộc gián tiếp vào $$c_{t-1}$$, thông qua $$h_{t-1}$$. Ở đây ta bỏ qua đường thứ hai đó và chỉ xét đường trực tiếp.) Vậy dọc theo đường đi của ô nhớ

$$
\frac{\partial c_t}{\partial c_{t-1}} = \mathrm{diag}(f_t) .
$$

Trên đường này không có ma trận trọng số nào và không có độ dốc của tanh, chỉ có cổng quên. Khi mạng muốn nhớ một điều gì đó, nó giữ $$f_t \approx 1$$ cho phần tử đó, và gradient chỉ co lại chậm. Với $$f_t = 0.99$$ ở mọi bước, sau 30 bước vẫn còn $$0.99^{30} \approx 0.74$$, so với 0.04 khi hệ số là 0.9. [[Residual Connections]] dùng cùng ý tưởng này từ lớp này sang lớp khác: giá trị cũ được mang sang nguyên vẹn rồi cộng thêm một phần mới. Trong LSTM, điều này diễn ra từ bước thời gian này sang bước khác.

Cổng quên được thêm vào vài năm sau LSTM gốc, vốn không có cổng quên nên hoạt động như thể $$f_t = 1$$. Một mẹo phổ biến là bắt đầu huấn luyện với $$b_f = 1$$ hoặc lớn hơn. Khi đó sigmoid bắt đầu ở mức trên 0.7 ($$\sigma(1) \approx 0.73$$) nếu phần còn lại của đầu vào gần 0, nên ngay từ đầu các ô nhớ giữ lại phần lớn nội dung của chúng.

**Chi phí.** Ba cổng và giá trị ứng viên, mỗi thứ có một ma trận trọng số kích thước $$d_h \times (d_h + d_x)$$ và một bias gồm $$d_h$$ thành phần. Tổng cộng là $$4 \big( d_h (d_h + d_x) + d_h \big)$$ tham số. RNN thường chỉ có một ma trận và một bias như vậy cho trạng thái, nên LSTM có số tham số gấp bốn lần. Với $$d_h = d_x = 256$$, các ma trận có kích thước $$256 \times 512$$, và số tham số là $$4 \cdot (256 \cdot 512 + 256) = 525{,}312$$. (`nn.LSTM` của PyTorch báo 526,336 cho lớp này, vì ở mỗi chỗ trong bốn chỗ cần bias nó giữ tới hai vector bias, trong khi một là đủ.)

**GRU** (gated recurrent unit, 2014) là một biến thể nhẹ hơn với hai cổng và không có ô nhớ riêng: cổng cập nhật $$z_t$$ trộn trạng thái cũ với một giá trị ứng viên $$\tilde{h}_t$$, $$h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$$. Chẳng hạn với $$z_t = 0.25$$, trạng thái mới gồm 75% trạng thái cũ và 25% giá trị ứng viên. Cổng reset kiểm soát xem giá trị ứng viên được thấy bao nhiêu phần của $$h_{t-1}$$. Trên nhiều bài toán, GRU cho kết quả xấp xỉ LSTM. Nó có ba ma trận (hai cổng và giá trị ứng viên) thay vì bốn, tức là ít hơn một phần tư số tham số.

## Nút thắt cổ chai, và vì sao attention lên ngôi {#the-bottleneck-and-why-attention-took-over}
Trong mô hình **encoder–decoder** (sequence-to-sequence) cho dịch máy năm 2014, một RNN, gọi là **encoder**, đọc câu nguồn. Trạng thái cuối cùng $$h_T$$ của nó trở thành trạng thái ban đầu của một RNN thứ hai, gọi là **decoder**, RNN này viết ra bản dịch. Mọi thông tin về câu nguồn đều phải đi qua một vector duy nhất đó, mà kích thước của nó như nhau với một câu 5 từ và một câu 50 từ. Chất lượng dịch giảm rõ rệt với các câu dài.

**Attention** (Bahdanau, Cho và Bengio, 2014) đã gỡ bỏ nút thắt này: ở mỗi bước đầu ra, decoder tính trung bình có trọng số theo [[Softmax]] của *mọi* trạng thái encoder, tức là tự chọn xem nên nhìn vào những từ nào trong câu nguồn. Bài [[Attention]] trình bày chi tiết cơ chế này. Sau đó [[Transformer]] (2017) bỏ hẳn phần hồi quy, vì hai lý do rút ra trực tiếp từ những gì đã nói trong bài này:

- **Độ dài đường đi.** Trong RNN, thông tin từ bước 1 đến được bước $$T$$ sau $$T - 1$$ lần áp dụng phép hồi quy, và gradient cũng phải đi con đường dài như vậy. Trong self-attention, dạng attention mà Transformer dùng bên trong một chuỗi, mỗi token lấy thông tin trực tiếp từ mọi token khác, chỉ trong một bước.
- **Tính song song.** Không thể tính $$h_t$$ trước khi có $$h_{t-1}$$, nên huấn luyện RNN trên một chuỗi dài $$T$$ cần $$T$$ bước tuần tự, mỗi bước là một phép nhân ma trận–vector nhỏ. GPU có hàng nghìn đơn vị tính toán làm việc cùng lúc, và một phép nhân nhỏ chỉ dùng đến ít đơn vị trong số đó. Attention xử lý cùng lúc mọi vị trí của một chuỗi huấn luyện bằng các phép nhân ma trận lớn ([[How a GPU Works]]).

Khi một mô hình đã huấn luyện sinh văn bản, RNN lại có lợi thế. Nó mang một trạng thái kích thước cố định, nên mỗi token mới đều tốn như nhau và bộ nhớ không tăng theo độ dài văn bản. Transformer phải lưu một số vector cho mỗi token trước đó ([[KV Cache]]), nên bộ nhớ của nó tăng tỉ lệ với độ dài.

Các kiến trúc **hồi quy tuyến tính** gần đây, như Mamba và RWKV, cố gắng có được cả hai lợi thế. Chúng bỏ hàm tanh giữa trạng thái này và trạng thái kế tiếp. Khi đó các bước chỉ còn là phép nhân và phép cộng, có thể nhóm lại và tính song song trong lúc huấn luyện, trong khi lúc sinh văn bản vẫn chỉ cần một trạng thái kích thước cố định. Cái giá là một trạng thái kích thước cố định không thể lưu chính xác một văn bản dài tùy ý. Vì vậy các mô hình này kém attention trong những bài toán cần nhớ lại chính xác, chẳng hạn lặp lại một cái tên ở rất xa phía trước, và các mô hình lớn xây từ chúng thường vẫn giữ lại vài lớp attention ([[State-Space Models]]).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một phần tử của cell LSTM có $$c_{t-1} = 2$$, forget gate $$f_t = 0.9$$, input gate $$i_t = 0.5$$ và giá trị ứng viên $$\tilde c_t = -0.4$$. Tính $$c_t$$, và $$\partial c_t / \partial c_{t-1}$$ dọc theo đường cell bằng bao nhiêu?</summary>

$$c_t = 0.9 \cdot 2 + 0.5 \cdot (-0.4) = 1.8 - 0.2 = 1.6$$. Dọc theo đường cell, đạo hàm chỉ là forget gate, $$0.9$$: không có ma trận trọng số, cũng không có độ dốc của tanh.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong một RNN thường, giá trị kỳ dị lớn nhất của $$W_{hh}$$ là 0.8. Gradient từ 20 bước trước nhiều nhất còn bao nhiêu, và điều đó có ý nghĩa gì với việc học?</summary>

Nhiều nhất còn $$0.8^{20} \approx 0.012$$ độ lớn ban đầu. Việc huấn luyện vẫn chạy, nhưng gradient nối một đầu ra với một đầu vào cách đó 20 bước bị gradient lớn hơn nhiều từ các bước ở gần che lấp, nên mạng hiếm khi học được những phụ thuộc xa như vậy (xem [Vì sao gradient biến mất hoặc bùng nổ](#why-gradients-vanish-or-explode)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một lớp LSTM với kích thước ẩn $$d_h = 128$$ và kích thước đầu vào $$d_x = 64$$ có bao nhiêu tham số?</summary>

Ba cổng và giá trị ứng viên, mỗi thứ có một ma trận $$d_h \times (d_h + d_x)$$, ở đây là $$128 \times 192$$, và một bias gồm 128 thành phần:

$$
4 \big( 128 \cdot 192 + 128 \big) = 4 \cdot 24{,}704 = 98{,}816 .
$$

</details>

## Tìm hiểu thêm {#learn-more}
- [Deep Learning book](https://www.deeplearningbook.org/): chương 10 (Sequence Modeling: Recurrent and Recursive Nets).
- [CS224n NLP with Deep Learning](https://web.stanford.edu/class/cs224n/): các bài giảng và ghi chú về RNN, gradient biến mất và LSTM.
- [colah's blog](https://colah.github.io/): "Understanding LSTM Networks", bài giải thích kinh điển về LSTM, lấy sơ đồ làm trọng tâm.
