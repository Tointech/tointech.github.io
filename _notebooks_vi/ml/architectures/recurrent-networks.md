---
title: Recurrent Neural Networks
subtitle: "Mạng nơ-ron hồi quy"
updated: 2027-01-01
order: 2
tags: [deep-learning, sequences]
aliases: [RNN]
---
> **Vì sao quan trọng?** Văn bản, tiếng nói và chuỗi thời gian đều là những chuỗi có độ dài thay đổi. Recurrent neural network (RNN, mạng nơ-ron hồi quy) đọc chúng từng bước một, đồng thời mang theo một trạng thái ẩn (hidden state), một bản tóm tắt được cập nhật liên tục về mọi thứ đã thấy cho tới lúc đó. RNN (và biến thể có cổng của nó, LSTM) là mô hình chuỗi tiêu chuẩn cho đến khoảng năm 2017, và hai điểm yếu của chúng (gradient bị phai dần, và việc tính toán buộc phải tuần tự) giải thích vì sao [[Attention]] và [[Transformer]] đã thay thế chúng.

**Cần biết trước:** [[Neural Networks]] · [[Activation Functions]] · [[Backpropagation]]<br>**Đọc tiếp:** [[Embeddings]] · [[Attention]] · [[State-Space Models]] · [[Language Models]]
{: .nb-path}

## Đọc một chuỗi từng bước một {#reading-a-sequence-one-step-at-a-time}
Một [[Neural Networks|MLP]] nhận đầu vào có kích thước cố định. Một câu thì không có kích thước cố định, và nghĩa của nó phụ thuộc vào thứ tự: "dog bites man" (chó cắn người) khác "man bites dog" (người cắn chó). Ta có thể đệm mọi câu cho đủ một độ dài tối đa rồi đưa cả câu vào một MLP, nhưng khi đó một mẫu học được ở vị trí 3 sẽ phải học lại ở vị trí 30, giống như một lớp dense trên ảnh phải học lại một cạnh ở mọi điểm ảnh ([[CNN]]).

RNN làm với trục thời gian điều mà phép tích chập làm với không gian: nó **dùng chung trọng số ở mọi vị trí**. Nó đọc đầu vào $$x_1, x_2, \dots, x_T$$ lần lượt từng vector (với văn bản, $$x_t$$ là [[Embeddings|embedding]] của token $$t$$) và giữ một **trạng thái ẩn** $$h_t \in \mathbb{R}^{d_h}$$, được cập nhật theo cùng một quy tắc ở mọi bước:

$$
h_t = \tanh\big( W_{hh} \, h_{t-1} + W_{xh} \, x_t + b \big), \qquad \hat{y}_t = W_{hy} \, h_t .
$$

Ở đây $$W_{xh}$$ ($$d_h \times d_x$$) đọc đầu vào mới, $$W_{hh}$$ ($$d_h \times d_h$$) mang trạng thái cũ đi tiếp, $$b$$ là bias, còn $$W_{hy}$$ ánh xạ trạng thái thành đầu ra, chẳng hạn các logit cho token tiếp theo. Trạng thái ban đầu $$h_0$$ thường bằng 0. Số tham số không phụ thuộc vào $$T$$, nên một mạng duy nhất xử lý được chuỗi có độ dài bất kỳ.

Trạng thái ẩn là bộ nhớ của mạng: $$h_t$$ là hàm của $$x_1, \dots, x_t$$ và không gì khác, nên mọi điều mạng biết về quá khứ đều phải gói gọn trong $$d_h$$ con số đó.

### Ví dụ ba bước {#a-three-step-example}
Lấy một RNN vô hướng, $$h_t = \tanh(0.5 \, h_{t-1} + x_t)$$, với $$h_0 = 0$$ và đầu vào $$x = (1, 0, 0)$$: một xung, rồi im lặng.

- $$t = 1$$: $$h_1 = \tanh(0 + 1) = 0.762$$.
- $$t = 2$$: $$h_2 = \tanh(0.5 \cdot 0.762) = \tanh(0.381) = 0.363$$.
- $$t = 3$$: $$h_3 = \tanh(0.5 \cdot 0.363) = \tanh(0.182) = 0.180$$.

Dấu vết của xung giảm khoảng một nửa sau mỗi bước, vì trọng số hồi quy là 0.5 và tanh gần như tuyến tính quanh 0. Sau 10 bước, nó chỉ còn khoảng 0.2% so với ban đầu ($$0.5^{9} \approx 0.002$$). Sự phai dần này chính là vấn đề gradient biến mất (vanishing gradient) được bàn ở dưới, nhưng nhìn từ phía forward pass.

## Trải RNN ra theo thời gian {#unrolling-an-rnn}
Khi vẽ vòng lặp trải ra theo thời gian, RNN trở thành một mạng truyền thẳng (feedforward) bình thường với mỗi bước thời gian là một lớp, và mọi lớp đều dùng chung trọng số (Hình 1).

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

**Huấn luyện.** Với mô hình ngôn ngữ, đầu ra ở bước $$t$$ dự đoán token $$t + 1$$, và loss là tổng các [[Cross-Entropy|cross-entropy]] ở từng bước:

$$
L = \sum_{t=1}^{T} \ell_t, \qquad \ell_t = -\log \mathrm{softmax}(\hat{y}_t)_{x_{t+1}} .
$$

Trong lúc huấn luyện, ở mỗi bước ta đưa vào token đúng trước đó chứ không phải token mà mô hình tự dự đoán (**teacher forcing**), nên mọi mục tiêu cần dự đoán đều đã biết trước.

**Backpropagation through time** (BPTT, lan truyền ngược qua thời gian) chỉ là [[Backpropagation]] trên đồ thị đã trải ra. Vì trọng số được dùng chung, gradient của một trọng số là tổng các gradient của nó ở mọi bước thời gian, ví dụ

$$
\frac{\partial L}{\partial W_{hh}} = \sum_{t=1}^{T} \Big( \delta_t \odot (1 - h_t^2) \Big) h_{t-1}^\top , \qquad \delta_t = \frac{\partial L}{\partial h_t} ,
$$

trong đó $$1 - h_t^2$$ là đạo hàm của tanh. Số hạng $$\delta_t$$ gom gradient từ hai nơi: từ đầu ra ở bước $$t$$, và từ mọi bước sau đó, vốn phụ thuộc vào $$h_t$$ thông qua $$h_{t+1}$$. Vì vậy phép tính bắt đầu ở bước cuối cùng rồi đi lùi về bước đầu tiên.

Backward pass cần toàn bộ $$T$$ trạng thái ẩn, nên bộ nhớ tăng tuyến tính theo $$T$$. Với chuỗi dài, như vậy là quá nhiều. **Truncated BPTT** (BPTT cắt ngắn) chia chuỗi thành các đoạn (chẳng hạn 100 bước). Forward pass vẫn mang trạng thái ẩn từ đoạn này sang đoạn kia, nhưng gradient dừng lại ở ranh giới của mỗi đoạn.

## Vì sao gradient biến mất hoặc bùng nổ {#why-gradients-vanish-or-explode}
Trạng thái ở một bước sớm $$t$$ còn ảnh hưởng bao nhiêu đến loss ở một bước sau đó, $$T$$? Hãy bắt đầu với RNN vô hướng ở trên, $$h_t = \tanh(0.5 \, h_{t-1} + x_t)$$. Một thay đổi nhỏ ở $$h_{t-1}$$ bị nhân với trọng số 0.5, rồi nhân với độ dốc của tanh, không quá 1. Vậy mỗi bước chỉ truyền đi nhiều nhất một nửa thay đổi đó, và sau 30 bước chỉ còn lại nhiều nhất $$0.5^{30} \approx 10^{-9}$$ của nó. Nếu trọng số là 1.1 thay vì 0.5, và độ dốc của tanh gần 1, thay đổi đó sẽ lớn lên, tối đa $$1.1^{30} \approx 17$$ lần.

Khi trạng thái là vector, lập luận vẫn vậy, chỉ thay trọng số bằng ma trận $$W_{hh}$$. Theo [[Chain Rule|quy tắc chuỗi]], ảnh hưởng đi qua mọi bước ở giữa:

$$
\frac{\partial h_T}{\partial h_t} = \prod_{k=t+1}^{T} \frac{\partial h_k}{\partial h_{k-1}} = \prod_{k=t+1}^{T} \mathrm{diag}\big(1 - h_k^2\big) \, W_{hh} .
$$

Đây là tích của $$T - t$$ thừa số của *cùng một* ma trận $$W_{hh}$$, mỗi thừa số lại được nhân thêm độ dốc của tanh nằm trong $$(0, 1]$$. Lấy chuẩn hai vế; chuẩn của một tích không vượt quá tích các chuẩn, và $$\lVert \mathrm{diag}(1 - h_k^2) \rVert \le 1$$:

$$
\Big\lVert \frac{\partial h_T}{\partial h_t} \Big\rVert \le \lVert W_{hh} \rVert^{\,T-t} .
$$

Nếu giá trị kỳ dị lớn nhất của $$W_{hh}$$ nhỏ hơn 1, gradient đi ngược lại $$T - t$$ bước sẽ co lại **ít nhất** theo cấp số nhân: với 0.9 và 30 bước, $$0.9^{30} \approx 0.04$$.

Nếu $$W_{hh}$$ có một [[Eigenvalues|trị riêng]] có độ lớn trên 1, tích có thể tăng theo cấp số nhân dọc theo vector riêng tương ứng, và chỉ có các đơn vị tanh bị bão hòa, với độ dốc nhỏ, mới hãm được nó. (Nếu bỏ tanh, tích chỉ còn là $$W_{hh}^{T-t}$$, và khi $$T - t$$ lớn thì nó tăng hay giảm như lũy thừa cùng bậc của độ lớn trị riêng lớn nhất.)

Hệ quả rất cụ thể. Gradient *biến mất* không làm việc huấn luyện dừng lại; nó khiến mạng "mù" trước các **phụ thuộc xa** (long-range dependency). Tín hiệu gradient báo rằng "động từ ở bước 40 phải hợp với chủ ngữ ở bước 2" khi về tới nơi chỉ còn khoảng $$0.9^{38} \approx 0.02$$ độ lớn ban đầu và bị các tín hiệu cục bộ lấn át, nên trong thực tế các RNN cơ bản chỉ học được những phụ thuộc trải dài khoảng 10 đến 20 bước, xa hơn thì gần như không.

<figure class="nb-fig">
<div class="nb-widget" data-widget="rnn-unroll" data-config='{"rho":0.9,"T":30,"tanh":true}'></div>
<figcaption>Thử xem: backpropagation through time trong một RNN có 8 đơn vị ẩn và W = ρ·(ma trận trực giao), nên mọi giá trị kỳ dị của W đều bằng ρ. Chuẩn của gradient ở bước t không vượt quá ρ^(T−t) (nét đứt), đúng là cận đã chứng minh ở trên. Với ρ = 0.9, cận này giảm xuống dưới 0.05 sau 30 bước; bản thân gradient còn giảm sâu hơn nhiều, xuống khoảng 10⁻⁶, vì độ dốc của tanh làm nó nhỏ thêm ở mỗi bước. Tắt tanh thì hai đường trùng nhau; khi đó đẩy ρ lên quá 1 một chút thì gradient lại tăng. Khi bật tanh, gradient ở đây vẫn biến mất ngay cả với ρ = 1.5.</figcaption>
</figure>

**Gradient clipping** (cắt gradient) xử lý phía bùng nổ. Nếu chuẩn của gradient vượt quá ngưỡng $$c$$, ta co nó lại:

$$
g \leftarrow g \cdot \min\Big(1, \frac{c}{\lVert g \rVert}\Big) .
$$

Hướng được giữ nguyên, chỉ độ dài bước bị giới hạn, nên một gradient khổng lồ hiếm gặp (một "vách đá" trên bề mặt loss) không thể hất văng trọng số đi quá xa. Clipping theo chuẩn toàn cục (global norm), thường với $$c = 1$$, đến nay vẫn là cách làm tiêu chuẩn khi huấn luyện Transformer. Nó không giúp gì cho gradient biến mất; vấn đề đó phải giải quyết bằng thay đổi kiến trúc.

## LSTM {#the-lstm}
**Long short-term memory** (LSTM, Hochreiter và Schmidhuber 1997) được thiết kế để tránh tích dài này. Trong RNN thường, trạng thái bị *ghi đè* ở mỗi bước, $$h_t = \tanh(W h_{t-1} + \dots)$$, nên trạng thái cũ lần nào cũng phải đi qua một ma trận và một hàm nén giá trị (tanh). LSTM thêm một trạng thái thứ hai, gọi là **ô nhớ** (cell) $$c_t$$, và cập nhật nó bằng phép cộng:

$$
c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t .
$$

Ở đây $$\tilde{c}_t$$ là **giá trị ứng viên** (candidate), tức nội dung mới có thể được ghi vào, còn $$\odot$$ là phép nhân từng phần tử. Các vector $$f_t$$ và $$i_t$$ là các **cổng** (gate): mỗi phần tử của chúng là một số từ 0 đến 1, cho biết để bao nhiêu đi qua. Lấy một phần tử của ô nhớ đang chứa 3, và giá trị ứng viên 0.8:

- Với $$f_t = 1$$ và $$i_t = 0$$, phần tử đó vẫn là 3. Nó có thể được giữ như vậy qua nhiều bước.
- Với $$f_t = 0$$ và $$i_t = 1$$, phần tử đó được thay bằng 0.8.
- Với $$f_t = 0.5$$ và $$i_t = 1$$, phần tử đó thành $$0.5 \cdot 3 + 0.8 = 2.3$$.

Cổng thứ ba $$o_t$$ quyết định phần còn lại của mạng được thấy bao nhiêu từ ô nhớ: $$h_t = o_t \odot \tanh(c_t)$$. Vậy có ba cổng:

- **cổng quên** (forget gate) $$f_t$$ quyết định giữ lại bao nhiêu ở mỗi phần tử của ô nhớ;
- **cổng vào** (input gate) $$i_t$$ quyết định ghi vào bao nhiêu từ giá trị ứng viên $$\tilde{c}_t$$;
- **cổng ra** (output gate) $$o_t$$ quyết định đưa ra bao nhiêu từ ô nhớ để thành $$h_t$$.

**Các cổng từ đâu ra.** Mạng tự học chúng. Mỗi cổng là một lớp nhỏ riêng, đọc đầu ra trước đó và đầu vào mới, được nối thành một vector $$[h_{t-1}, x_t]$$, và kết thúc bằng hàm [[Sigmoid]] $$\sigma$$ để giá trị luôn nằm trong $$(0, 1)$$:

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

**Vì sao gradient không bị mất.** Dọc theo đường đi của ô nhớ, nếu bỏ qua sự phụ thuộc gián tiếp của các cổng vào $$c_{t-1}$$ thông qua $$h_{t-1}$$, ta có

$$
\frac{\partial c_t}{\partial c_{t-1}} = \mathrm{diag}(f_t) .
$$

Trên đường này không có ma trận trọng số nào và không có độ dốc của tanh, chỉ có cổng quên. Khi mạng muốn nhớ một điều gì đó, nó giữ $$f_t \approx 1$$ cho phần tử đó, và gradient chảy ngược qua nhiều bước mà gần như không bị suy giảm: chính cấu trúc "hàm đồng nhất cộng thêm một chút" là thứ giúp [[Residual Connections]] hiệu quả, chỉ khác là ở đây nó đi dọc theo thời gian thay vì theo chiều sâu. (Cổng quên được thêm vào vài năm sau LSTM gốc, vốn thực chất luôn có $$f_t = 1$$; một mẹo phổ biến là khởi tạo $$b_f$$ bằng 1 hoặc lớn hơn để các ô nhớ ban đầu ở trạng thái "nhớ".)

**Chi phí.** Một LSTM có bốn ma trận trọng số kích thước $$d_h \times (d_h + d_x)$$ cộng với bốn bias, tức $$4 \big( d_h (d_h + d_x) + d_h \big)$$ tham số, gấp bốn lần RNN thường. Với $$d_h = d_x = 256$$: $$4 \cdot (256 \cdot 512 + 256) = 525{,}312$$. (`nn.LSTM` của PyTorch báo 526,336 cho lớp này, vì ở mỗi chỗ trong bốn chỗ cần bias nó giữ tới hai vector bias, trong khi một là đủ.)

**GRU** (gated recurrent unit, 2014) là một biến thể nhẹ hơn với hai cổng và không có ô nhớ riêng: cổng cập nhật $$z_t$$ nội suy giữa trạng thái cũ và một giá trị ứng viên, $$h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$$, còn cổng reset kiểm soát xem giá trị ứng viên được thấy bao nhiêu phần của $$h_{t-1}$$. Trên nhiều bài toán, GRU cho kết quả xấp xỉ LSTM mà chỉ cần ba ma trận thay vì bốn.

## Nút thắt cổ chai, và vì sao attention lên ngôi {#the-bottleneck-and-why-attention-took-over}
Trong mô hình **encoder–decoder** (sequence-to-sequence) cho dịch máy năm 2014, một RNN đọc câu nguồn và trạng thái cuối cùng $$h_T$$ của nó được dùng để khởi tạo một RNN thứ hai, RNN này viết ra bản dịch. Mọi thông tin về câu nguồn, dù dài đến đâu, đều phải đi qua một vector kích thước cố định duy nhất đó. Chất lượng dịch giảm rõ rệt với các câu dài.

**Attention** (Bahdanau, Cho và Bengio, 2014) đã gỡ bỏ nút thắt này: ở mỗi bước đầu ra, decoder tính trung bình có trọng số theo [[Softmax]] của *mọi* trạng thái encoder, tức là tự chọn xem nên nhìn vào những từ nào trong câu nguồn. Bài [[Attention]] trình bày chi tiết cơ chế này. Sau đó [[Transformer]] (2017) bỏ hẳn phần hồi quy, vì hai lý do rút ra trực tiếp từ những gì đã nói trong bài này:

- **Độ dài đường đi.** Trong RNN, thông tin từ bước 1 đến được bước $$T$$ sau $$T - 1$$ lần áp dụng phép hồi quy, và gradient cũng phải đi con đường dài như vậy. Trong self-attention, mọi token đến được mọi token khác chỉ trong một bước.
- **Tính song song.** Không thể tính $$h_t$$ trước khi có $$h_{t-1}$$, nên huấn luyện RNN trên một chuỗi dài $$T$$ cần $$T$$ bước tuần tự, mỗi bước là một phép nhân ma trận–vector nhỏ, tận dụng GPU rất kém. Attention xử lý cùng lúc mọi vị trí của một chuỗi huấn luyện bằng các phép nhân ma trận lớn ([[How a GPU Works]]).

Khi suy luận (inference) thì lợi thế lại đảo chiều. RNN mang một trạng thái kích thước cố định, nên sinh mỗi token mới đều tốn như nhau và bộ nhớ không tăng theo ngữ cảnh; còn Transformer phải giữ một [[KV Cache]] tăng tuyến tính theo ngữ cảnh. Các kiến trúc **hồi quy tuyến tính** gần đây (các state-space model như Mamba, và các mô hình giống RNN như RWKV) cố gắng có được cả hai: phép hồi quy của chúng tuyến tính theo trạng thái, cho phép huấn luyện song song trên cả chuỗi (dưới dạng một phép scan), trong khi lúc sinh văn bản vẫn chỉ giữ một trạng thái kích thước không đổi. Cái giá là một trạng thái kích thước cố định không thể lưu chính xác một ngữ cảnh dài tùy ý, nên các mô hình này thua attention trong những bài toán cần nhớ lại chính xác, và các mô hình lớn xây từ chúng thường vẫn giữ lại vài lớp attention ([[State-Space Models]]).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một phần tử của cell LSTM có $$c_{t-1} = 2$$, forget gate $$f_t = 0.9$$, input gate $$i_t = 0.5$$ và giá trị ứng viên $$\tilde c_t = -0.4$$. Tính $$c_t$$, và $$\partial c_t / \partial c_{t-1}$$ dọc theo đường cell bằng bao nhiêu?</summary>

$$c_t = 0.9 \cdot 2 + 0.5 \cdot (-0.4) = 1.8 - 0.2 = 1.6$$. Dọc theo đường cell, đạo hàm chỉ là forget gate, $$0.9$$: không có ma trận trọng số, cũng không có độ dốc của tanh.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong một RNN thường, giá trị kỳ dị lớn nhất của $$W_{hh}$$ là 0.8. Gradient từ 20 bước trước nhiều nhất còn bao nhiêu, và điều đó có ý nghĩa gì với việc học?</summary>

Nhiều nhất còn $$0.8^{20} \approx 0.012$$ độ lớn ban đầu. Việc huấn luyện vẫn chạy, nhưng tín hiệu nối một đầu ra với một đầu vào cách đó 20 bước bị các tín hiệu cục bộ lấn át, nên mạng hiếm khi học được những phụ thuộc xa như vậy (xem [Vì sao gradient biến mất hoặc bùng nổ](#why-gradients-vanish-or-explode)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một lớp LSTM với kích thước ẩn $$d_h = 128$$ và kích thước đầu vào $$d_x = 64$$ có bao nhiêu tham số?</summary>

Ba cổng và giá trị ứng viên, mỗi thứ có một ma trận $$d_h \times (d_h + d_x)$$ và một bias:

$$
4 \big( 128 \cdot 192 + 128 \big) = 4 \cdot 24{,}704 = 98{,}816 .
$$

</details>

## Tìm hiểu thêm {#learn-more}
- [Deep Learning book](https://www.deeplearningbook.org/): chương 10 (Sequence Modeling: Recurrent and Recursive Nets).
- [CS224n NLP with Deep Learning](https://web.stanford.edu/class/cs224n/): các bài giảng và ghi chú về RNN, gradient biến mất và LSTM.
- [colah's blog](https://colah.github.io/): "Understanding LSTM Networks", bài giải thích kinh điển về LSTM, lấy sơ đồ làm trọng tâm.
