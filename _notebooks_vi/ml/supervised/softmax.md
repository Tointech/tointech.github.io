---
title: Softmax
updated: 2027-01-01
order: 3
tags: [supervised, classification]
aliases: [Softmax Regression]
---
> **Vì sao quan trọng?** Mỗi khi mô hình phải chọn một trong $$K$$ phương án (lớp của một bức ảnh, token tiếp theo trong số 100 nghìn token, từ nào cần chú ý tới), nó tạo ra $$K$$ điểm số thô và cần biến chúng thành một phân phối xác suất. Softmax chính là phép biến đổi đó, và khi đi cùng cross-entropy, nó cho ra gradient đơn giản nhất trong deep learning: dự đoán trừ giá trị thật.

**Cần biết trước:** [[Logistic Regression]] · [[Cross-Entropy and KL Divergence]] · [[Entropy]] · [[Loss Functions]]<br>**Đọc tiếp:** [[Attention]] · [[Language Models]] · [[Neural Networks]] · [[Numerical Stability]] · [[Decoding and Sampling]] · [[Calibration and Uncertainty]]
{: .nb-path}

## Biến điểm số thành xác suất {#scores-into-probabilities}

Hãy coi mỗi điểm số (gọi là một **logit**) như sức nặng của một lá phiếu. Lấy hàm mũ làm mọi lá phiếu đều dương và khuếch đại sự chênh lệch (hơn nhau 1 đơn vị trở thành gấp $$e \approx 2.7$$ lần); chia cho tổng làm các lá phiếu cộng lại bằng 1. Kết quả là một phiên bản "mềm" của việc chọn giá trị lớn nhất: lớp đứng đầu nhận phần lớn xác suất, nhưng các lớp khác vẫn giữ lại một phần, nhiều hay ít tùy theo chúng sát lớp đầu đến đâu.

Với các logit $$z \in \mathbb{R}^K$$,

$$
\operatorname{softmax}(z)_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}, \qquad k = 1, \dots, K.
$$

Mọi đầu ra đều dương và tổng của chúng bằng 1.

<figure class="nb-fig">
<svg viewBox="0 0 600 250" width="600" role="img" aria-label="Các logit 2.0, 1.0, 0.1 được softmax biến thành xác suất ở các nhiệt độ 0.5, 1 và 2">
<line class="ax" x1="30" y1="200" x2="220" y2="200"/>
<rect class="fm" x="40" y="80" width="40" height="120"/>
<rect class="cm" x="40" y="80" width="40" height="120"/>
<text class="t tc" x="60" y="74">2.0</text>
<text class="ts tc" x="60" y="216">mèo</text>
<rect class="fm" x="98" y="140" width="40" height="60"/>
<rect class="cm" x="98" y="140" width="40" height="60"/>
<text class="t tc" x="118" y="134">1.0</text>
<text class="ts tc" x="118" y="216">chó</text>
<rect class="fm" x="156" y="194" width="40" height="6"/>
<rect class="cm" x="156" y="194" width="40" height="6"/>
<text class="t tc" x="176" y="188">0.1</text>
<text class="ts tc" x="176" y="216">chim</text>
<text class="tb tc" x="120" y="28">logits z</text>
<line class="ax" x1="225" y1="130" x2="285" y2="130"/>
<path class="ax" d="M277,134 L285,130 L277,126"/>
<text class="ts tc" x="255" y="118">softmax</text>
<line class="ax" x1="300" y1="200" x2="595" y2="200"/>
<rect class="f3" x="305" y="53.2" width="22" height="146.8"/>
<text class="ts tc" x="316" y="48.2">.86</text>
<rect class="f1" x="331" y="88" width="22" height="112"/>
<text class="ts tc" x="342" y="83">.66</text>
<rect class="f2" x="357" y="114.7" width="22" height="85.3"/>
<text class="ts tc" x="368" y="109.7">.50</text>
<text class="ts tc" x="342" y="216">mèo</text>
<rect class="f3" x="401" y="180.1" width="22" height="19.9"/>
<text class="ts tc" x="412" y="175.1">.12</text>
<rect class="f1" x="427" y="158.8" width="22" height="41.2"/>
<text class="ts tc" x="438" y="153.8">.24</text>
<rect class="f2" x="453" y="148.3" width="22" height="51.7"/>
<text class="ts tc" x="464" y="143.3">.30</text>
<text class="ts tc" x="438" y="216">chó</text>
<rect class="f3" x="497" y="196.7" width="22" height="3.3"/>
<text class="ts tc" x="508" y="191.7">.02</text>
<rect class="f1" x="523" y="183.2" width="22" height="16.8"/>
<text class="ts tc" x="534" y="178.2">.10</text>
<rect class="f2" x="549" y="167" width="22" height="33"/>
<text class="ts tc" x="560" y="162">.19</text>
<text class="ts tc" x="534" y="216">chim</text>
<text class="tb tc" x="445" y="28">xác suất p = softmax(z / T)</text>
<rect class="f3" x="305" y="230" width="10" height="10"/>
<text class="ts" x="319" y="239">T = 0.5</text>
<rect class="f1" x="375" y="230" width="10" height="10"/>
<text class="ts" x="389" y="239">T = 1</text>
<rect class="f2" x="445" y="230" width="10" height="10"/>
<text class="ts" x="459" y="239">T = 2</text>
</svg>
<figcaption>Hình 1. Softmax lấy hàm mũ của các logit rồi chuẩn hóa để tổng bằng 1: z = (2.0, 1.0, 0.1) trở thành (0.66, 0.24, 0.10) ở T = 1. Nhiệt độ thấp (màu xanh lá, T = 0.5) làm phân phối nhọn hơn, dồn về lớp đứng đầu; nhiệt độ cao (màu cam, T = 2) làm nó phẳng ra.</figcaption>
</figure>

## Phép dịch, nhiệt độ và trường hợp hai lớp {#shift-temperature-and-the-two-class-case}

Những tính chất đáng nhớ:

- **Bất biến với phép dịch**: $$\operatorname{softmax}(z + c) = \operatorname{softmax}(z)$$ với mọi hằng số $$c$$, vì thừa số $$e^{c}$$ xuất hiện trong mọi số hạng của cả tử lẫn mẫu và triệt tiêu nhau. Chỉ hiệu giữa các logit là có ý nghĩa.
- **Hai lớp = sigmoid**: chia cả tử và mẫu cho $$e^{z_1}$$, ta được $$\operatorname{softmax}(z_1, z_2)_1 = \frac{1}{1 + e^{-(z_1 - z_2)}} = \sigma(z_1 - z_2)$$, nên [[Logistic Regression]] chính là trường hợp $$K = 2$$.
- **Một hàm max mềm**: log của mẫu số, $$\operatorname{LSE}(z) = \log \sum_j e^{z_j}$$, được gọi là **log-sum-exp**. Nó gần bằng logit lớn nhất. Với $$z = (2.0, 1.0, 0.1)$$, nó bằng 2.42, nhỉnh hơn giá trị lớn nhất là 2 một chút. Tổng quát, $$\max_k z_k \le \operatorname{LSE}(z) \le \max_k z_k + \log K$$, vì tổng chứa số hạng lớn nhất và có $$K$$ số hạng, không số hạng nào lớn hơn số hạng đó. Vậy log-sum-exp là phiên bản trơn của hàm max. Gradient của nó đúng bằng $$\operatorname{softmax}(z)$$ (chứng minh ở bên dưới), tức là phiên bản trơn của vector one-hot "phần tử nào lớn nhất".
- **Nhiệt độ** (temperature): $$\operatorname{softmax}(z / T)$$. Khi $$T \to 0$$, nó tiến tới vector one-hot của argmax; khi $$T \to \infty$$, nó tiến tới phân phối đều (Hình 1).

## Softmax regression và hàm loss của nó {#softmax-regression-and-its-loss}

Phiên bản nhiều lớp của logistic regression (còn gọi là softmax regression) dùng một vector trọng số cho mỗi lớp, $$z_k = w_k^\top x$$ (hay $$z = Wx$$), và loss là cross-entropy với lớp thật $$y$$:

$$
\ell = -\log \operatorname{softmax}(z)_y = -z_y + \log \sum_{j} e^{z_j}.
$$

Mỗi hàng $$w_k$$ có cùng kích thước với đầu vào, nên với dữ liệu ảnh, ta có thể hiển thị nó như một bức ảnh: logit $$z_k = w_k^\top x$$ lớn khi $$x$$ trông giống $$w_k$$. Hình 2 cho thấy mười hàng được học trên CIFAR-10.

<figure class="nb-fig">
<img src="/assets/img/notebook/softmax-cifar10-weight-templates.jpg" alt="Mười ảnh màu nhỏ, mờ, xếp thành hai hàng, gắn nhãn plane, car, bird, cat, deer, dog, frog, horse, ship và truck. Plane và ship chủ yếu màu xanh dương; car và truck có một dải tím sẫm ở nửa dưới; deer màu xanh lá với một mảng nâu ở giữa; frog là một đốm vàng tươi trên nền nâu; horse có một hình khối nâu đỏ, thấp thoáng hai cái đầu ở hai bên, nằm phía trên một vùng vàng xanh." width="600" loading="lazy">
<figcaption>Hình 2. Các vector trọng số wₖ của một bộ phân loại tuyến tính (điểm số wₖᵀx, như ở trên) huấn luyện trên CIFAR-10 (ảnh màu 32×32), mỗi vector được định hình lại thành một bức ảnh. Mỗi hàng đóng vai trò một khuôn mẫu (template) cho một lớp: hàng của plane (máy bay) và ship (tàu thủy) chủ yếu màu xanh dương vì trời và biển có màu xanh, còn hàng của horse (ngựa) lờ mờ có hai đầu vì trong dữ liệu, ngựa quay mặt cả sang trái lẫn sang phải. Chỉ một khuôn mẫu cho mỗi lớp thì không thể biểu diễn được sự đa dạng như vậy, đó là một lý do khiến các mô hình sâu hơn làm tốt hơn.
<span class="nb-credit">Nguồn: Andrej Karpathy, <a href="https://cs231n.github.io/linear-classify/">CS231n: Linear Classification</a>, "Interpreting a linear classifier" (mười ô hình xếp thành hai hàng). MIT.</span></figcaption>
</figure>

## Vì sao gradient bằng dự đoán trừ giá trị thật {#why-the-gradient-is-predicted-minus-true}

Đặt $$p = \operatorname{softmax}(z)$$ và gọi $$e_y$$ là vector one-hot của lớp thật. Bắt đầu từ loss viết dưới dạng log-sum-exp, $$\ell = -z_y + \operatorname{LSE}(z)$$, rồi lấy đạo hàm theo một logit $$z_k$$.

Số hạng thứ nhất cho $$-1$$ nếu $$k = y$$ và $$0$$ nếu ngược lại. Số hạng thứ hai cho

$$
\frac{\partial}{\partial z_k} \log \sum_j e^{z_j} = \frac{1}{\sum_j e^{z_j}} \cdot e^{z_k} = p_k.
$$

Gộp lại, $$\partial \ell / \partial z_k = p_k - [k = y]$$, hay viết thành một vector,

$$
\frac{\partial \ell}{\partial z} = p - e_y.
$$

Nói bằng lời: đẩy logit của lớp thật lên một lượng bằng phần xác suất nó còn thiếu ($$p_y - 1 < 0$$); đẩy mọi logit khác xuống một lượng bằng phần xác suất mà chúng nhận nhầm. Mỗi thành phần nằm trong $$[-1, 1]$$ và tổng các thành phần bằng $$0$$ (lại là tính bất biến với phép dịch: dịch mọi logit cùng nhau không thay đổi gì, nên gradient không có thành phần nào theo hướng đó).

**Cùng kết quả đó, qua ma trận Jacobian của softmax.** Những chỗ khác dùng softmax (chẳng hạn [[Attention]]) cần đến đạo hàm đầy đủ của nó. Lấy đạo hàm $$p_i = e^{z_i} / \sum_j e^{z_j}$$ theo quy tắc đạo hàm của thương:

$$
\frac{\partial p_i}{\partial z_k} = p_i\,\big([i = k] - p_k\big), \qquad \text{i.e.} \qquad \frac{\partial p}{\partial z} = \operatorname{diag}(p) - p\,p^\top.
$$

Cross-entropy chỉ nhìn vào $$p_y$$, với $$\partial \ell / \partial p_y = -1/p_y$$, nên theo [[Chain Rule|quy tắc chuỗi]]

$$
\frac{\partial \ell}{\partial z_k} = -\frac{1}{p_y} \cdot p_y\,\big([y = k] - p_k\big) = p_k - [k = y].
$$

Giống như sigmoid trong [[Logistic Regression]], thừa số $$1/p_y$$ đến từ hàm log triệt tiêu thừa số $$p_y$$ đến từ softmax. Đó là lý do các framework gộp softmax và cross-entropy thành một phép toán duy nhất: backward pass của phép gộp này chỉ là một phép trừ.

**Quay về trọng số.** Với $$z = Wx$$ (mỗi lớp một hàng $$w_k$$), $$\partial z_k / \partial w_k = x$$, nên

$$
\nabla_W \ell = (p - e_y)\, x^\top,
$$

một tích ngoài (outer product): hàng $$k$$ là $$(p_k - [k = y])\,x$$, tức là bước cập nhật của logistic regression, lặp lại một lần cho mỗi lớp.

## Tính tay: mèo, chó, chim {#cat-dog-bird-by-hand}

Logit cho (cat, dog, bird) — mèo, chó, chim: $$z = (2.0, 1.0, 0.1)$$, lớp thật là *cat* (mèo).

1. Lấy hàm mũ: $$e^{2.0} = 7.389$$, $$e^{1.0} = 2.718$$, $$e^{0.1} = 1.105$$; tổng $$= 11.213$$.
2. Chuẩn hóa: $$p = (0.659, 0.242, 0.099)$$.
3. Loss: $$-\log 0.659 = 0.417$$.
4. Gradient: $$p - e_{\text{cat}} = (-0.341, 0.242, 0.099)$$. Tổng bằng 0, như mọi khi.

Với nhiệt độ $$T = 0.5$$, các logit tăng gấp đôi thành $$(4, 2, 0.2)$$ và $$p = (0.864, 0.117, 0.019)$$; với $$T = 2$$, chúng giảm một nửa và $$p = (0.502, 0.304, 0.194)$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="softmax" data-config='{"labels":["cat","dog","bird"],"logits":[2.0,1.0,0.1],"temperature":1}'></div>
<figcaption>Thử xem: đây là các logit vừa tính tay ở trên. Kiểm tra p = (0.66, 0.24, 0.10) ở T = 1, rồi đặt nhiệt độ bằng 0.5 và bằng 2 để ra lại hai kết quả còn lại. Tăng cả ba logit thêm cùng một lượng thì không có gì thay đổi (chỉ hiệu số là quan trọng); kéo một logit vượt xa hẳn các logit còn lại và quan sát entropy giảm dần về 0.</figcaption>
</figure>

## Label smoothing {#label-smoothing}

Với nhãn mục tiêu dạng one-hot, loss chỉ đạt 0 khi $$p_y = 1$$, điều này đòi hỏi $$z_y - z_k \to \infty$$. Vì vậy quá trình huấn luyện cứ tiếp tục đẩy khoảng cách giữa các logit lên, kể cả khi các lớp đã được tách ra từ lâu, khiến mô hình tự tin thái quá.

**Label smoothing** (làm mềm nhãn) chỉ đòi hỏi mức thấp hơn sự chắc chắn tuyệt đối một chút. Lấy 3 lớp và mức làm mềm $$\varepsilon = 0.1$$. Bớt 0.1 xác suất của lớp đúng rồi chia đều cho cả 3 lớp, mỗi lớp 0.033. Nhãn mục tiêu $$(1, 0, 0)$$ trở thành $$(0.933, 0.033, 0.033)$$. Tổng quát, nhãn mục tiêu là một hỗn hợp giữa vector one-hot và phân phối đều,

$$
q = (1 - \varepsilon)\, e_y + \frac{\varepsilon}{K}\mathbf{1}, \qquad \ell = -\sum_k q_k \log p_k,
$$

và lập luận y hệt như trên cho ra $$\partial \ell / \partial z = p - q$$. Giờ gradient bằng 0 khi $$p = q$$, và điều này chỉ cần một khoảng cách hữu hạn giữa các logit. Softmax cho $$p_y / p_k = e^{z_y - z_k}$$, nên $$p = q$$ khi $$z_y - z_k = \log\big(q_y / q_k\big)$$. Trong ví dụ, tỉ số là $$0.9333 / 0.0333 = 28$$, và khoảng cách ngừng tăng ở $$\log 28 = 3.33$$.

Với các logit mèo, chó, chim ở trên, gradient trở thành $$p - q = (-0.274, 0.209, 0.065)$$: lực đẩy lên *cat* nhỏ hơn $$-0.341$$, vì giờ chỉ cần đạt 0.933 là đủ.

[[Transformer]] gốc được huấn luyện với $$\varepsilon = 0.1$$; đây là giá trị mặc định phổ biến cho các bộ phân loại ảnh và các mô hình dịch máy.

## Mẹo log-sum-exp {#the-log-sum-exp-trick}

$$e^{z}$$ bị tràn số (overflow) rất nhanh trong [[Floating-Point Numbers|số dấu phẩy động]]: với float64 khi $$z > 709.8$$, với float32 khi $$z > 88.7$$. Lấy các logit $$z = (1000, 1001, 1002)$$. Nếu tính thẳng theo công thức, ta được $$e^{1000} = \infty$$ cho mọi số hạng và kết quả là $$\infty / \infty$$ = NaN.

Hãy tận dụng tính bất biến với phép dịch và trừ đi giá trị lớn nhất $$m = \max_k z_k$$ trước:

$$
\operatorname{softmax}(z)_k = \frac{e^{z_k - m}}{\sum_j e^{z_j - m}}, \qquad \log \sum_j e^{z_j} = m + \log \sum_j e^{z_j - m}.
$$

Ở đây $$z - m = (-2, -1, 0)$$, các giá trị hàm mũ là $$(0.135, 0.368, 1)$$, tổng $$1.503$$, nên $$p = (0.090, 0.245, 0.665)$$, cùng kết quả với các logit $$(0, 1, 2)$$. Số hạng lớn nhất giờ đúng bằng $$e^0 = 1$$, nên không có gì bị tràn, và tổng ít nhất bằng 1, nên lấy log của nó là an toàn. Giá trị log-sum-exp là $$1002 + \log 1.503 = 1002.408$$.

Với loss, đừng bao giờ tính $$\log(\operatorname{softmax}(z))$$ thành hai bước; hãy dùng thẳng $$\ell = -z_y + \operatorname{LSE}(z)$$ (đây là việc mà các hàm "cross-entropy with logits" làm). Xem thêm trong bài [[Numerical Stability]]. Một bug liên quan: áp dụng softmax rồi đưa kết quả vào hàm cross-entropy của thư viện, vốn đã có sẵn softmax bên trong (softmax hai lần): mô hình vẫn huấn luyện nhưng âm thầm kém đi, không có lỗi nào được báo.

## Softmax bên trong các mô hình lớn hơn {#softmax-inside-larger-models}

- [[Attention]] biến điểm số query-key thành trọng số trên các vị trí bằng một softmax (được nhân với $$1/\sqrt{d}$$ để logit không lớn dần theo số chiều).
- [[Language Models]] đặt một softmax trên toàn bộ từ vựng ở mỗi bước; nhiệt độ lấy mẫu (sampling temperature) chính là $$T$$ ở trên, và [[Decoding and Sampling]] thêm các ngưỡng cắt top-k và top-p lên trên đó.
- [[Neural Networks]] dùng cho phân loại kết thúc bằng một lớp tuyến tính, cộng softmax, cộng cross-entropy.
- Knowledge distillation (chưng cất tri thức) huấn luyện một mô hình nhỏ theo đầu ra softmax của một mô hình lớn, lấy ở nhiệt độ cao.
- Xác suất softmax thường tự tin thái quá; chúng không tự động được hiệu chuẩn (calibrated).
- Softmax chọn đúng một lớp; với bài toán đa nhãn (một ảnh có nhiều thẻ), hãy dùng một sigmoid độc lập cho mỗi lớp.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Các logit là $$z = (\log 2, 0, 0)$$ và lớp đúng là lớp thứ hai. Hãy tính $$p$$, loss cross-entropy và gradient theo $$z$$.</summary>

Các giá trị hàm mũ là $$(2, 1, 1)$$ với tổng bằng 4, nên $$p = (0.5, 0.25, 0.25)$$. Loss bằng $$-\log 0.25 = \log 4 = 1.386$$, và gradient là $$p - e_2 = (0.5, -0.75, 0.25)$$, có tổng bằng 0.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với float32, làm sao tính softmax của các logit $$(1000, 998)$$ mà không ra NaN, và kết quả là bao nhiêu?</summary>

Trừ đi giá trị lớn nhất trước; softmax không đổi khi dịch các logit. Các logit thành $$(0, -2)$$, các giá trị hàm mũ là $$(1, 0.135)$$, nên $$p = (0.881, 0.119)$$. Nếu tính thẳng, $$e^{1000}$$ tràn số thành $$\infty$$ và tỉ số là $$\infty/\infty$$ (xem [mẹo log-sum-exp](#the-log-sum-exp-trick)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với nhãn one-hot, vì sao khoảng cách giữa các logit vẫn cứ tăng ngay cả khi mọi ví dụ huấn luyện đã được phân loại đúng, và label smoothing ngăn điều đó thế nào?</summary>

Loss $$-\log p_y$$ chỉ bằng 0 khi $$p_y = 1$$, đòi hỏi $$z_y - z_k \to \infty$$, nên gradient $$p - e_y$$ không bao giờ triệt tiêu và cứ tiếp tục đẩy. Với nhãn mục tiêu đã làm mềm $$q$$, gradient trở thành $$p - q$$, bằng 0 tại khoảng cách hữu hạn $$\log(q_y/q_k)$$, chẳng hạn $$\log 28 = 3.33$$ khi $$K = 3$$ và $$\varepsilon = 0.1$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một bức ảnh có thể mang nhiều thẻ cùng lúc ("bãi biển", "chó", "hoàng hôn"). Bộ gắn thẻ có nên kết thúc bằng một softmax trên tất cả các thẻ không?</summary>

Không. Softmax buộc các thẻ tranh nhau một đơn vị xác suất, nên nó mô hình hóa trường hợp chỉ có đúng một thẻ đúng. Với bài toán đa nhãn, hãy dùng một sigmoid độc lập kèm cross-entropy nhị phân cho mỗi thẻ.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Chia các logit của một bộ phân loại cho nhiệt độ $$T = 0.5$$ trước softmax: lớp được dự đoán có thay đổi không?</summary>

Không. Chia mọi logit cho cùng một số dương $$T$$ giữ nguyên thứ tự của chúng, nên argmax không đổi; chỉ độ tự tin thay đổi (nhọn hơn khi $$T < 1$$, phẳng hơn khi $$T > 1$$). Vì thế temperature scaling sửa được độ hiệu chuẩn mà không làm đổi accuracy, và khi lấy mẫu, nhiệt độ quyết định các lựa chọn táo bạo đến đâu chứ không đổi token có xác suất cao nhất.

</details>

## Tìm hiểu thêm {#learn-more}

- [CS231n notes: Linear Classification](https://cs231n.github.io/linear-classify/): bộ phân loại softmax, loss cross-entropy của nó, và mục "practical issues: numeric stability".
- [Deep Learning book](https://www.deeplearningbook.org/), chương 6, mục 6.2.2 về các đơn vị đầu ra (đơn vị softmax), và chương 4, mục 4.1 "Overflow and Underflow".
- [Dive into Deep Learning](https://d2l.ai/): chương "Linear Classification" (softmax regression, rồi tự cài đặt nó từ đầu).
- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): mục 2.3 "Multi-class classification" (softmax, loss cross-entropy và gradient của nó).
