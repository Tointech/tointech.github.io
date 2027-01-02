---
title: Softmax
updated: 2027-01-02
order: 3
tags: [supervised, classification]
aliases: [Softmax Regression]
---
> **Vì sao quan trọng?** Nhiều mô hình phải chọn một trong $$K$$ phương án: bức ảnh chứa loại vật nào trong 10 loại, hay từ hoặc mẩu từ (token) nào trong số 100,000 đứng tiếp theo trong văn bản. Trước hết mô hình cho mỗi phương án một điểm số, có thể là số bất kỳ. Softmax biến $$K$$ điểm số này thành $$K$$ xác suất có tổng bằng 1. Khi được huấn luyện với loss cross-entropy, nó còn có một gradient rất đơn giản: các xác suất dự đoán trừ đi các xác suất thật.

**Cần biết trước:** [[Logistic Regression]] · [[Cross-Entropy and KL Divergence]] · [[Entropy]] · [[Loss Functions]]<br>**Đọc tiếp:** [[Attention]] · [[Language Models]] · [[Neural Networks]] · [[Numerical Stability]] · [[Decoding and Sampling]] · [[Calibration and Uncertainty]]
{: .nb-path}

## Biến điểm số thành xác suất {#scores-into-probabilities}

Giả sử một mô hình xử lý ảnh cho các điểm số: mèo 2.0, chó 1.0, chim 0.1. Một điểm số thô như vậy gọi là một **logit**. Để biến ba logit này thành xác suất, softmax làm hai việc:

- **Lấy hàm mũ.** Nâng $$e \approx 2.718$$ lên lũy thừa của từng điểm số: $$e^{2.0} = 7.39$$, $$e^{1.0} = 2.72$$, $$e^{0.1} = 1.11$$. Kết quả luôn dương, kể cả khi điểm số âm. Một điểm số cao hơn 1 đơn vị trở thành một con số lớn gấp 2.718 lần.
- **Chia cho tổng.** Tổng là $$11.21$$, nên mèo nhận $$7.39 / 11.21 = 0.66$$, chó 0.24 và chim 0.10. Chúng có tổng bằng 1.

Nếu chọn giá trị lớn nhất thì mèo sẽ nhận tất cả. Softmax là một phiên bản "mềm" của việc đó: điểm số cao nhất nhận xác suất lớn nhất, nhưng các phương án khác vẫn giữ lại một phần, và càng sát phương án đầu thì phần đó càng lớn.

Tổng quát, với $$K$$ logit $$z = (z_1, \dots, z_K)$$, xác suất của phương án $$k$$ là

$$
\operatorname{softmax}(z)_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}, \qquad k = 1, \dots, K.
$$

Tổng ở mẫu số chạy qua tất cả $$K$$ phương án, với $$j$$ là chỉ số đếm.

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
<figcaption>Hình 1. Softmax lấy hàm mũ của các logit rồi chuẩn hóa để tổng bằng 1: z = (2.0, 1.0, 0.1) trở thành (0.66, 0.24, 0.10), các cột màu xanh dương. Ở các cột còn lại, các logit được chia cho một số T, gọi là nhiệt độ, trước khi qua softmax (giải thích ở phần dưới). T = 0.5 (màu xanh lá) dồn thêm cho lớp đứng đầu; T = 2 (màu cam) làm ba xác suất gần bằng nhau hơn.</figcaption>
</figure>

## Phép dịch, nhiệt độ và trường hợp hai lớp {#shift-temperature-and-the-two-class-case}

Bốn tính chất được dùng đi dùng lại:

- **Bất biến với phép dịch**: cộng cùng một hằng số $$c$$ vào mọi logit không làm thay đổi gì, $$\operatorname{softmax}(z + c) = \operatorname{softmax}(z)$$. Các logit $$(2.0, 1.0, 0.1)$$ và $$(12.0, 11.0, 10.1)$$ cho cùng các xác suất. Lý do là $$e^{z_k + c} = e^{z_k} e^{c}$$, nên thừa số $$e^{c}$$ có mặt ở tử số và ở mọi số hạng của mẫu số rồi triệt tiêu. Chỉ hiệu giữa các logit là có ý nghĩa.
- **Hai lớp cho ra sigmoid**: với hai logit $$z_1$$ và $$z_2$$, xác suất thứ nhất là $$\frac{e^{z_1}}{e^{z_1} + e^{z_2}}$$. Chia cả tử và mẫu cho $$e^{z_1}$$, ta được $$\frac{1}{1 + e^{-(z_1 - z_2)}} = \sigma(z_1 - z_2)$$, trong đó $$\sigma$$ là hàm sigmoid của [[Logistic Regression]]. Vậy logistic regression là trường hợp $$K = 2$$.
- **Một hàm max mềm**: lấy log của mẫu số, $$\operatorname{LSE}(z) = \log \sum_j e^{z_j}$$. Đại lượng này gọi là **log-sum-exp**, và giá trị của nó gần bằng logit lớn nhất. Với $$z = (2.0, 1.0, 0.1)$$, nó bằng $$\log 11.21 = 2.42$$, nhỉnh hơn giá trị lớn nhất là 2 một chút. Nó không bao giờ nhỏ hơn giá trị lớn nhất, vì tổng chứa số hạng lớn nhất $$e^{\max_k z_k}$$. Nó chỉ có thể lớn hơn tối đa $$\log K$$, vì tổng có $$K$$ số hạng, không số hạng nào lớn hơn số hạng đó: $$\max_k z_k \le \operatorname{LSE}(z) \le \max_k z_k + \log K$$. Bản thân hàm max bị gãy ở chỗ hai logit bằng nhau; log-sum-exp là phiên bản trơn của nó. Gradient của nó đúng bằng $$\operatorname{softmax}(z)$$, như chứng minh ở bên dưới.
- **Nhiệt độ** (temperature): $$\operatorname{softmax}(z / T)$$ chia mọi logit cho một số $$T > 0$$ trước. Với $$T = 0.5$$, hiệu giữa các logit tăng gấp đôi nên lớp đứng đầu nhận nhiều hơn. Với $$T = 2$$, chúng giảm một nửa và các xác suất xích lại gần nhau (Hình 1). Khi $$T$$ tiến về 0, lớp đứng đầu nhận xác suất 1 và các lớp khác nhận 0. Một vector chỉ có đúng một số 1 như vậy gọi là **one-hot**. Khi $$T$$ tăng không giới hạn, mọi lớp đều nhận $$1/K$$.

## Softmax regression và hàm loss của nó {#softmax-regression-and-its-loss}

Các logit đến từ đâu? Lựa chọn đơn giản nhất là một tổng có trọng số của các đặc trưng đầu vào, như trong logistic regression, nhưng mỗi lớp có một vector trọng số $$w_k$$ riêng: $$z_k = w_k^\top x$$. Viết các vector $$w_k$$ thành các hàng của một ma trận $$W$$, khi đó toàn bộ các logit là $$z = Wx$$. Mô hình này gọi là **softmax regression**. Loss của nó là [[Cross-Entropy and KL Divergence|cross-entropy]], tức âm log của xác suất gán cho lớp thật $$y$$. Vì softmax là một phân số, log của nó bằng log của tử số, $$z_y$$, trừ đi log của mẫu số:

$$
\ell = -\log \operatorname{softmax}(z)_y = -z_y + \log \sum_{j} e^{z_j}.
$$

Mỗi hàng $$w_k$$ có một trọng số cho mỗi con số đầu vào. Nếu đầu vào là ảnh thì đó là một trọng số cho mỗi giá trị điểm ảnh, nên ta cũng hiển thị được $$w_k$$ như một bức ảnh. Logit $$z_k = w_k^\top x$$ là một tích vô hướng, nên nó cao khi $$x$$ sáng ở những chỗ $$w_k$$ có trọng số dương lớn và tối ở những chỗ trọng số âm. Theo nghĩa đó, $$w_k$$ là mẫu hình mà mô hình tìm kiếm. Hình 2 cho thấy mười hàng được học trên CIFAR-10, một bộ dữ liệu gồm các ảnh nhỏ được xếp vào mười lớp.

<figure class="nb-fig">
<img src="/assets/img/notebook/softmax-cifar10-weight-templates.jpg" alt="Mười ảnh màu nhỏ, mờ, xếp thành hai hàng, gắn nhãn plane, car, bird, cat, deer, dog, frog, horse, ship và truck. Plane và ship chủ yếu màu xanh dương; car và truck có một dải tím sẫm ở nửa dưới; deer màu xanh lá với một mảng nâu ở giữa; frog là một đốm vàng tươi trên nền nâu; horse có một hình khối nâu đỏ, thấp thoáng hai cái đầu ở hai bên, nằm phía trên một vùng vàng xanh." width="600" loading="lazy">
<figcaption>Hình 2. Các vector trọng số wₖ của một bộ phân loại tuyến tính (điểm số wₖᵀx, như ở trên) huấn luyện trên CIFAR-10 (ảnh màu 32×32), mỗi vector được định hình lại thành một bức ảnh. Mỗi hàng đóng vai trò khuôn mẫu (template) duy nhất cho lớp của nó: hàng của plane (máy bay) và ship (tàu thủy) chủ yếu màu xanh dương vì trời và biển có màu xanh, còn hàng của horse (ngựa) lờ mờ có hai đầu vì trong dữ liệu, ngựa quay mặt cả sang trái lẫn sang phải. Một khuôn mẫu không thể biểu diễn riêng từng hướng. Các mô hình có nhiều lớp (layer) có thể tìm nhiều mẫu hình cho mỗi lớp ảnh (class), và đó là một lý do chúng phân loại ảnh chính xác hơn.
<span class="nb-credit">Nguồn: Andrej Karpathy, <a href="https://cs231n.github.io/linear-classify/">CS231n: Linear Classification</a>, "Interpreting a linear classifier" (mười ô hình xếp thành hai hàng). MIT.</span></figcaption>
</figure>

## Vì sao gradient bằng dự đoán trừ giá trị thật {#why-the-gradient-is-predicted-minus-true}

Mỗi logit nên thay đổi thế nào để loss giảm? Gọi $$p = \operatorname{softmax}(z)$$ là các xác suất dự đoán. Gọi $$e_y$$ là vector one-hot của lớp thật: bằng 1 ở vị trí $$y$$ và 0 ở các vị trí khác, tức là vector xác suất "thật". Bắt đầu từ loss viết dưới dạng log-sum-exp, $$\ell = -z_y + \operatorname{LSE}(z)$$, rồi lấy đạo hàm theo một logit $$z_k$$.

Số hạng thứ nhất cho $$-1$$ nếu $$k = y$$ và $$0$$ nếu ngược lại. Với số hạng thứ hai, đạo hàm của $$\log u$$ là $$1/u$$ nhân với đạo hàm của $$u$$, và trong tổng chỉ có số hạng $$e^{z_k}$$ phụ thuộc vào $$z_k$$:

$$
\frac{\partial}{\partial z_k} \log \sum_j e^{z_j} = \frac{1}{\sum_j e^{z_j}} \cdot e^{z_k} = p_k.
$$

Gộp lại, $$\partial \ell / \partial z_k = p_k - [k = y]$$, trong đó ngoặc vuông $$[k = y]$$ bằng 1 nếu $$k = y$$ và bằng 0 nếu không. Viết thành một vector,

$$
\frac{\partial \ell}{\partial z} = p - e_y.
$$

Một bước gradient đi ngược chiều vector này. Logit của lớp thật có thành phần âm $$p_y - 1$$, nên nó được đẩy lên, một lượng tỉ lệ với phần xác suất nó còn thiếu. Mọi logit khác có thành phần dương $$p_k$$ và bị đẩy xuống, tỉ lệ với phần xác suất mà chúng nhận nhầm. Không thành phần nào nhỏ hơn −1 hay lớn hơn 1. Tổng các thành phần bằng 0, vì cả $$p$$ và $$e_y$$ đều có tổng bằng 1. Đây lại là tính bất biến với phép dịch: tăng mọi logit cùng một lượng không làm loss thay đổi.

**Cùng kết quả đó, qua đạo hàm đầy đủ của softmax.** Những chỗ khác dùng softmax, chẳng hạn [[Attention]], cần biết mỗi xác suất $$p_i$$ thay đổi thế nào theo mỗi logit $$z_k$$. Các đạo hàm $$K \times K$$ này tạo thành một ma trận gọi là **Jacobian**. Lấy đạo hàm $$p_i = e^{z_i} / \sum_j e^{z_j}$$ theo quy tắc đạo hàm của thương. Kết quả nằm ở bên trái, còn cả ma trận nằm ở bên phải, trong đó $$\operatorname{diag}(p)$$ là ma trận có $$p$$ trên đường chéo và 0 ở mọi chỗ khác, còn $$p\,p^\top$$ chứa mọi tích $$p_i p_k$$:

$$
\frac{\partial p_i}{\partial z_k} = p_i\,\big([i = k] - p_k\big), \qquad \text{i.e.} \qquad \frac{\partial p}{\partial z} = \operatorname{diag}(p) - p\,p^\top.
$$

Loss $$\ell = -\log p_y$$ chỉ phụ thuộc vào xác suất của lớp thật, và đạo hàm của nó là $$\partial \ell / \partial p_y = -1/p_y$$. Vậy theo [[Chain Rule|quy tắc chuỗi]], với $$i = y$$ trong công thức ở trên,

$$
\frac{\partial \ell}{\partial z_k} = -\frac{1}{p_y} \cdot p_y\,\big([y = k] - p_k\big) = p_k - [k = y].
$$

Giống như sigmoid trong [[Logistic Regression]], thừa số $$1/p_y$$ đến từ hàm log triệt tiêu thừa số $$p_y$$ đến từ softmax. Đó là lý do các thư viện như PyTorch cung cấp softmax và cross-entropy dưới dạng một phép toán gộp: tính gradient của nó chỉ cần một phép trừ, $$p - e_y$$, và không phải chia cho một $$p_y$$ có thể rất gần 0.

**Quay về trọng số.** Thứ ta huấn luyện là các trọng số, không phải các logit. Vì $$z_k = w_k^\top x$$, đạo hàm của $$z_k$$ theo $$w_k$$ là đầu vào $$x$$, và

$$
\nabla_W \ell = (p - e_y)\, x^\top.
$$

Đây là một cột nhân một hàng (tích ngoài, outer product), cho ra một ma trận cùng kích thước với $$W$$. Hàng $$k$$ của nó là $$(p_k - [k = y])\,x$$: sai số nhân đầu vào, cùng dạng như trong logistic regression, mỗi lớp một lần.

## Tính tay: mèo, chó, chim {#cat-dog-bird-by-hand}

Lấy lại ba logit ở đầu bài, lần này thêm một chữ số, và tính cả loss lẫn gradient. Các logit cho (mèo, chó, chim) là $$z = (2.0, 1.0, 0.1)$$, và bức ảnh thực sự chụp một con *mèo* (cat).

1. Lấy hàm mũ: $$e^{2.0} = 7.389$$, $$e^{1.0} = 2.718$$, $$e^{0.1} = 1.105$$. Tổng của chúng là $$11.213$$ (tính trước khi làm tròn).
2. Chia từng số cho tổng: $$p = (7.389, 2.718, 1.105) / 11.213 = (0.659, 0.242, 0.099)$$.
3. Loss: lớp thật có xác suất 0.659, nên loss bằng $$-\log 0.659 = 0.417$$.
4. Gradient: vector one-hot của lớp thật là $$e_{\text{cat}} = (1, 0, 0)$$, nên $$p - e_{\text{cat}} = (-0.341, 0.242, 0.099)$$. Một bước gradient nâng logit của mèo lên và hạ hai logit kia xuống.

Với nhiệt độ $$T = 0.5$$, chia cho 0.5 làm các logit tăng gấp đôi thành $$(4, 2, 0.2)$$, và các bước như trên cho $$p = (0.864, 0.117, 0.019)$$. Với $$T = 2$$, các logit giảm một nửa thành $$(1, 0.5, 0.05)$$ và $$p = (0.502, 0.304, 0.194)$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="softmax" data-config='{"labels":["cat","dog","bird"],"logits":[2.0,1.0,0.1],"temperature":1}'></div>
<figcaption>Thử xem: đây là các logit vừa tính tay ở trên. Kiểm tra p = (0.66, 0.24, 0.10) ở T = 1, rồi đặt nhiệt độ bằng 0.5 và bằng 2 để ra lại hai kết quả còn lại. Tăng cả ba logit thêm cùng một lượng thì không có gì thay đổi (chỉ hiệu số là quan trọng); kéo một logit vượt xa hẳn các logit còn lại và quan sát entropy, thước đo độ bất định của phân phối, giảm dần về 0.</figcaption>
</figure>

## Label smoothing {#label-smoothing}

Với nhãn mục tiêu dạng one-hot như $$(1, 0, 0)$$, loss chỉ bằng 0 nếu lớp thật nhận xác suất đúng bằng 1. Softmax không bao giờ cho đúng bằng 1, vì $$e^{z_k}$$ của các lớp khác không bao giờ bằng 0. Loss chỉ có thể tiến gần về 0 khi khoảng cách $$z_y - z_k$$ giữa logit của lớp thật và các logit khác tăng không giới hạn. Vì vậy quá trình huấn luyện cứ nới rộng các khoảng cách này, kể cả khi mọi mẫu đã được phân loại đúng, và mô hình trở nên tự tin thái quá: nó nói 99% ở những trường hợp mà tỉ lệ đúng của nó thấp hơn thế.

**Label smoothing** (làm mềm nhãn) chỉ đòi hỏi mức thấp hơn sự chắc chắn tuyệt đối một chút. Lấy 3 lớp và mức làm mềm $$\varepsilon = 0.1$$ (epsilon). Bớt 0.1 xác suất của lớp thật, còn lại 0.9. Chia đều 0.1 đó cho cả 3 lớp, mỗi lớp $$0.1/3 = 0.033$$, kể cả lớp thật. Nhãn mục tiêu $$(1, 0, 0)$$ trở thành $$(0.933, 0.033, 0.033)$$. Tổng quát, gọi mục tiêu mới là $$q$$. Nó là một hỗn hợp giữa vector one-hot $$e_y$$ và các xác suất bằng nhau $$1/K$$ cho mọi lớp ($$\mathbf{1}$$ là vector toàn số 1). Loss là cross-entropy với mục tiêu này, giờ tính đến mọi lớp chứ không chỉ lớp thật:

$$
q = (1 - \varepsilon)\, e_y + \frac{\varepsilon}{K}\mathbf{1}, \qquad \ell = -\sum_k q_k \log p_k.
$$

Lập luận y hệt như trước, chỉ thay $$e_y$$ bằng $$q$$, cho ra $$\partial \ell / \partial z = p - q$$. Giờ gradient bằng 0 khi $$p = q$$, và điều này chỉ cần một khoảng cách hữu hạn giữa các logit. Trong tỉ số của hai đầu ra softmax, các mẫu số triệt tiêu, nên $$p_y / p_k = e^{z_y - z_k}$$, và $$p = q$$ khi $$z_y - z_k = \log\big(q_y / q_k\big)$$. Trong ví dụ, tỉ số là $$0.9333 / 0.0333 = 28$$, và khoảng cách ngừng tăng ở $$\log 28 = 3.33$$.

Với ví dụ mèo, chó, chim ở trên, $$p = (0.659, 0.242, 0.099)$$ và gradient trở thành $$p - q = (-0.274, 0.209, 0.065)$$. Lực đẩy lên *mèo* yếu hơn mức $$-0.341$$ trước đó, vì mục tiêu cho mèo giờ là 0.933 thay vì 1.

[[Transformer]] gốc, một mạng nơ-ron dùng để dịch máy mà các mô hình ngôn ngữ sau này dựa trên, được huấn luyện với $$\varepsilon = 0.1$$. Đây cũng là giá trị mặc định phổ biến cho các bộ phân loại ảnh và các mô hình dịch máy.

## Mẹo log-sum-exp {#the-log-sum-exp-trick}

Máy tính lưu một [[Floating-Point Numbers|số dấu phẩy động]] bằng một số lượng bit cố định, nên có một số lớn nhất mà nó chứa được. Bất cứ số nào lớn hơn đều bị **tràn số** (overflow) và trở thành vô cùng. Vì $$e^{z}$$ tăng rất nhanh, điều này xảy ra khi $$z$$ vượt 709.8 với float64 (64 bit) và ngay từ khi vượt 88.7 với float32 (32 bit). Lấy các logit $$z = (1000, 1001, 1002)$$. Nếu tính thẳng, cả ba hàm mũ đều tràn thành $$\infty$$, và $$\infty / \infty$$ không có giá trị xác định. Máy tính trả về NaN, "not a number" (không phải một số).

Tính bất biến với phép dịch cho ta lối thoát. Trừ cùng một số khỏi mọi logit không làm softmax thay đổi, nên hãy trừ đi số lớn nhất, $$m = \max_k z_k$$, trước. Công thức thứ hai làm điều tương tự với log-sum-exp, trong đó phải cộng $$m$$ trở lại:

$$
\operatorname{softmax}(z)_k = \frac{e^{z_k - m}}{\sum_j e^{z_j - m}}, \qquad \log \sum_j e^{z_j} = m + \log \sum_j e^{z_j - m}.
$$

Trong ví dụ, $$m = 1002$$ và các logit trở thành $$(-2, -1, 0)$$. Các hàm mũ của chúng là $$(0.135, 0.368, 1)$$ với tổng $$1.503$$, nên $$p = (0.090, 0.245, 0.665)$$. Hàm mũ lớn nhất giờ luôn đúng bằng $$e^0 = 1$$, nên không có gì bị tràn. Tổng ít nhất bằng 1, nên ta không bao giờ phải lấy log của 0. Giá trị log-sum-exp là $$1002 + \log 1.503 = 1002.408$$.

Với loss, đừng tính softmax trước rồi mới lấy log: một xác suất nhỏ có thể đã bị làm tròn về 0, và khi đó log của nó là $$-\infty$$. Hãy dùng thẳng $$\ell = -z_y + \operatorname{LSE}(z)$$. Các hàm thư viện có tên "cross-entropy with logits" làm đúng như vậy (xem thêm trong bài [[Numerical Stability]]). Chúng cần nhận các logit thô. Một bug thường gặp là tự áp dụng softmax rồi đưa kết quả vào một hàm như vậy, khiến softmax được áp dụng hai lần. Không có lỗi nào được báo, nhưng mô hình học kém hơn: softmax thứ hai nhận các số nằm giữa 0 và 1, chênh lệch giữa chúng nhỏ đến mức nó không bao giờ cho ra được xác suất gần 1.

## Softmax bên trong các mô hình lớn hơn {#softmax-inside-larger-models}

- [[Attention]], phần của mô hình ngôn ngữ quyết định mỗi từ nên nhìn vào từng từ khác nhiều đến đâu, tính một điểm số cho mỗi cặp từ rồi biến các điểm số thành trọng số bằng một softmax. Mỗi điểm số là tích vô hướng của hai vector có $$d$$ thành phần. Các điểm số như vậy có xu hướng lớn dần theo $$d$$, nên trước đó chúng được chia cho $$\sqrt{d}$$.
- [[Language Models]] tính một logit cho mỗi token trong từ vựng ở mỗi bước, và softmax biến chúng thành xác suất của token tiếp theo. Thiết lập nhiệt độ của một chatbot chính là $$T$$ ở trên. Bài [[Decoding and Sampling]] giải thích token tiếp theo được lấy ra như thế nào.
- [[Neural Networks]] dùng để phân loại thường kết thúc giống như softmax regression: mỗi lớp một tổng có trọng số, rồi softmax, huấn luyện bằng cross-entropy.
- Knowledge distillation (chưng cất tri thức) huấn luyện một mô hình nhỏ bắt chước các xác suất softmax của một mô hình lớn. Chúng được tính với $$T > 1$$, để các xác suất nhỏ của những lớp sai cũng hiện rõ.
- Đầu ra softmax bằng 0.9 không có nghĩa là mô hình đúng 90% số lần; thường tỉ lệ đúng thấp hơn. Bài [[Calibration and Uncertainty]] cho thấy cách kiểm tra và điều chỉnh việc này.
- Softmax giả định rằng chỉ có đúng một lớp là đúng. Nếu một ảnh có thể mang nhiều thẻ cùng lúc, hãy dùng một sigmoid riêng cho mỗi thẻ.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Các logit là $$z = (\log 2, 0, 0)$$ và lớp đúng là lớp thứ hai. Hãy tính $$p$$, loss cross-entropy và gradient theo $$z$$.</summary>

Vì $$e^{\log 2} = 2$$ và $$e^0 = 1$$, các giá trị hàm mũ là $$(2, 1, 1)$$ với tổng bằng 4, nên $$p = (0.5, 0.25, 0.25)$$. Lớp đúng là lớp thứ hai, có xác suất 0.25, nên loss bằng $$-\log 0.25 = \log 4 = 1.386$$. Vector thật là $$e_2 = (0, 1, 0)$$, và gradient là $$p - e_2 = (0.5, -0.75, 0.25)$$. Tổng của nó bằng 0, đúng như mong đợi.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với float32, làm sao tính softmax của các logit $$(1000, 998)$$ mà không ra NaN, và kết quả là bao nhiêu?</summary>

Trừ đi giá trị lớn nhất trước; softmax không đổi khi dịch các logit. Các logit thành $$(0, -2)$$ và các giá trị hàm mũ là $$(1, 0.135)$$ với tổng $$1.135$$, nên $$p = (1, 0.135)/1.135 = (0.881, 0.119)$$. Nếu tính thẳng, $$e^{1000}$$ và $$e^{998}$$ đều quá lớn với float32 và trở thành $$\infty$$, còn tỉ số $$\infty/\infty$$ cho ra NaN (xem [mẹo log-sum-exp](#the-log-sum-exp-trick)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với nhãn one-hot, vì sao khoảng cách giữa các logit vẫn cứ tăng ngay cả khi mọi mẫu huấn luyện đã được phân loại đúng, và label smoothing ngăn điều đó thế nào?</summary>

Gradient theo các logit là $$p - e_y$$. Nó chỉ bằng 0 nếu lớp thật có xác suất đúng bằng 1, và softmax không đạt được điều đó với bất kỳ logit hữu hạn nào. Vì vậy mỗi bước vẫn nâng logit của lớp thật $$z_y$$ lên một chút và hạ các logit khác xuống. Với nhãn mục tiêu đã làm mềm $$q$$, gradient trở thành $$p - q$$. Nó bằng 0 khi khoảng cách $$z_y - z_k$$ bằng $$\log(q_y/q_k)$$, một số hữu hạn. Với $$K = 3$$ lớp và $$\varepsilon = 0.1$$, mục tiêu là $$(0.933, 0.033, 0.033)$$ và khoảng cách là $$\log 28 = 3.33$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một bức ảnh có thể mang nhiều thẻ cùng lúc ("bãi biển", "chó", "hoàng hôn"). Bộ gắn thẻ có nên kết thúc bằng một softmax trên tất cả các thẻ không?</summary>

Không. Các đầu ra của softmax có tổng bằng 1, nên tăng xác suất của "chó" thì phải giảm xác suất của các thẻ khác như "bãi biển". Nếu cả hai thẻ đều đúng, ít nhất một trong hai chỉ nhận 0.5 trở xuống. Hãy dùng một sigmoid riêng cho mỗi thẻ, huấn luyện bằng cross-entropy nhị phân. Khi đó mỗi thẻ có xác suất có/không của riêng nó, và nhiều thẻ có thể cùng gần 1.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Chia các logit của một bộ phân loại cho nhiệt độ $$T = 0.5$$ trước softmax: lớp được dự đoán có thay đổi không?</summary>

Không. Chia mọi logit cho cùng một số dương $$T$$ giữ nguyên thứ tự của chúng, nên lớp có xác suất cao nhất vẫn như cũ. Chỉ các xác suất thay đổi: với $$T = 0.5$$, xác suất cao nhất tăng lên. Điều này có hai công dụng. Nếu một bộ phân loại tự tin thái quá, ta có thể chọn một $$T > 1$$ để các xác suất của nó khớp với tỉ lệ đúng thực tế mà không đổi dự đoán nào (temperature scaling). Và khi một mô hình ngôn ngữ lấy ngẫu nhiên token tiếp theo, $$T$$ cao hơn làm các token có xác suất thấp được chọn thường xuyên hơn, còn token có xác suất cao nhất vẫn là token cao nhất.

</details>

## Tìm hiểu thêm {#learn-more}

- [CS231n notes: Linear Classification](https://cs231n.github.io/linear-classify/): bộ phân loại softmax, loss cross-entropy của nó, và mục "practical issues: numeric stability".
- [Deep Learning book](https://www.deeplearningbook.org/), chương 6, mục 6.2.2 về các đơn vị đầu ra (đơn vị softmax), và chương 4, mục 4.1 "Overflow and Underflow".
- [Dive into Deep Learning](https://d2l.ai/): chương "Linear Classification" (softmax regression, rồi tự cài đặt nó từ đầu).
- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): mục 2.3 "Multi-class classification" (softmax, loss cross-entropy và gradient của nó).
