---
title: Derivatives
subtitle: "Đạo hàm"
updated: 2027-01-02
order: 1
tags: [calculus]
aliases: [Derivative]
---

> **Vì sao quan trọng?** Một mô hình chứa những con số mà nó học được, gọi là **tham số** (parameter). **Loss** là một con số cho biết dự đoán của mô hình sai đến mức nào. Huấn luyện nghĩa là thay đổi các tham số từng chút một sao cho loss giảm xuống. Đạo hàm cho bạn biết: khi một tham số thay đổi rất ít, loss thay đổi bao nhiêu và tăng hay giảm, nhờ đó bạn biết nên đi về phía nào. Các thuật toán huấn luyện trong học sâu, gọi là optimizer, đều dùng đạo hàm, hoặc phiên bản của nó cho nhiều tham số là gradient.

**Cần biết trước:** chỉ cần đại số phổ thông — chương giải tích bắt đầu từ đây<br>**Đọc tiếp:** [[Partial Derivatives and Gradients]] · [[Chain Rule]] · [[Taylor Series]] · [[Gradient Descent]]
{: .nb-path}

## Phóng to đến khi đường cong thành đường thẳng {#zoom-in-until-the-curve-is-straight}

Lấy một đường cong trơn, tức là không đứt đoạn và không có góc nhọn, chẳng hạn $$y = x^2$$. Phóng to đủ gần vào một điểm của nó, bạn sẽ thấy đường cong trông như một đường thẳng. **Độ dốc** (slope) của một đường thẳng cho biết nó đi lên bao nhiêu khi ta sang phải một đơn vị: đường thẳng đi lên 6 trên bề rộng 2 có độ dốc 6/2 = 3.

**Đạo hàm** tại một điểm là độ dốc của đường thẳng mà bạn thấy khi phóng to ở đó. Nếu dịch $$x$$ sang phải một lượng rất nhỏ, đầu ra thay đổi khoảng (độ dốc) × (lượng đó). Đạo hàm của hàm $$f$$ tại điểm $$x$$ được viết là $$f'(x)$$, đọc là "f phẩy của x".

- Độ dốc dương: hàm đang đi lên. Muốn giảm nó thì dịch sang trái.
- Độ dốc âm: hàm đang đi xuống. Muốn giảm nó thì dịch sang phải.
- Độ dốc bằng 0: một chỗ bằng phẳng. Đó có thể là cực tiểu (thấp hơn mọi điểm xung quanh), cực đại (cao hơn mọi điểm xung quanh) hoặc nằm trong một vùng phẳng (plateau). Cũng có thể không phải trường hợp nào ở trên: $$f(x) = x^3$$ có $$f'(0) = 0$$, nhưng nó đi lên trước 0 và tiếp tục đi lên sau 0. Điểm như vậy gọi là điểm uốn có tiếp tuyến nằm ngang.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/derivatives.svg" alt="" width="120" height="84">
<div markdown="1">

**Hai điểm tiến lại gần nhau.** Kẻ một đường thẳng qua hai điểm của đường cong $$y = x^2$$. Bây giờ trượt điểm thứ hai về phía điểm thứ nhất. Độ dốc của đường thẳng sẽ tăng mãi, nhảy lung tung, hay ổn định ở một con số?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="derivative" data-config='{"f":"x2","x":1,"h":1}'></div>
<figcaption>Bấm nút để chạy: h, khoảng cách theo chiều ngang giữa hai điểm, co từ 1 về gần 0. Lúc đầu hai điểm là (1, 1) và (2, 4), nên đường cam đi qua chúng có độ dốc (4 − 1)/(2 − 1) = 3. Nó dần biến thành đường màu xanh lá, tức tiếp tuyến, chạm đường cong tại (1, 1) và có độ dốc 2. Bạn cũng có thể kéo từng điểm.</figcaption>
</figure>

Bạn thấy gì?

- **Độ dốc ổn định lại.** Nó bằng 3 khi h = 1, 2.1 khi h = 0.1 và 2.01 khi h = 0.01 (cách tính ở bên dưới). Chừng nào h còn dương, nó luôn lớn hơn 2.
- **Hai đường thẳng nhập làm một.** Khi hai điểm gần chạm nhau, đường cam và đường xanh lá trông như nhau.
- **Từ phía bên kia cũng vậy.** Kéo điểm thứ hai sang bên trái điểm thứ nhất để h âm. Khi h = −0.1, độ dốc là (0.81 − 1)/(−0.1) = 1.9, và khi h co lại thì nó tiến lên 2 từ bên dưới.

Hình 1 phóng to vào một hàm thoạt nhìn khá phức tạp, $$f(x) = \sin(x^x)$$: lấy $$x$$ lũy thừa chính nó, rồi lấy sin.

<figure class="nb-fig">
<img src="/assets/img/notebook/derivatives-zoom-to-a-line.png" alt="Ba đồ thị đường của f(x) = sin(x mũ x). Bên trái, x từ 0 đến 3: đường cong dao động giữa −1 và 1, càng lúc càng nhanh. Ở giữa, x từ 1.75 đến 2.25: một chỗ lõm trơn duy nhất đi xuống tới −1 gần x = 2.1. Bên phải, x từ 2.000 đến 2.010: một đường thẳng đi xuống từ khoảng −0.757 tới −0.80." width="680" loading="lazy">
<figcaption>Hình 1. Phóng to vào f(x) = sin(xˣ). (a) Với x từ 0 đến 3, hàm dao động lên xuống càng lúc càng nhanh. (b) Với x từ 1.75 đến 2.25, ta thấy một chỗ lõm trơn duy nhất. (c) Với x từ 2.0 đến 2.01, nó trông như một đường thẳng. Nó giảm khoảng 0.043 trên bề rộng 0.01, nên độ dốc khoảng −0.043/0.01 = −4.3. Đạo hàm chính xác tại 2 là f′(2) ≈ −4.4.
<span class="nb-credit">Nguồn: Zhang, Lipton, Li và Smola (2023), <a href="https://en-v2.d2l.ai/chapter_appendix-mathematics-for-deep-learning/single-variable-calculus.html">Dive into Deep Learning</a>, ấn bản đầu tiên, mục 22.3.1 (ba đồ thị đặt cạnh nhau). CC BY-SA 4.0.</span></figcaption>
</figure>

## Đạo hàm là giới hạn của độ dốc cát tuyến {#the-derivative-as-a-limit-of-secant-slopes}

Lấy hai điểm trên đồ thị của $$f$$, một điểm tại $$x$$ và một điểm tại $$x + h$$. Độ cao của chúng là $$f(x)$$ và $$f(x + h)$$. Đường thẳng đi qua hai điểm này gọi là **cát tuyến** (secant), và độ dốc của nó bằng chênh lệch độ cao chia cho bề rộng $$h$$. Đạo hàm là con số mà độ dốc này tiến tới khi $$h$$ càng lúc càng gần 0. Con số như vậy gọi là **giới hạn** (limit) và được viết bằng ký hiệu $$\lim$$:

$$
f'(x) = \frac{df}{dx} = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}.
$$

Ký hiệu $$\frac{df}{dx}$$ là một cách viết khác của $$f'(x)$$. Nó gợi nhớ tới một thay đổi nhỏ của $$f$$ chia cho thay đổi nhỏ của $$x$$ đã gây ra nó. Khi $$h$$ nhỏ dần, cát tuyến biến thành **tiếp tuyến** (tangent), đường thẳng chạm đường cong tại $$x$$ và có độ dốc $$f'(x)$$.

Ta thử tính giới hạn đó bằng con số, với đường cong trong hình động, $$f(x) = x^2$$ tại $$x = 1$$. Ta có $$f(1) = 1$$ và $$f(1 + h) = (1 + h)^2$$, nên độ dốc $$\frac{f(1 + h) - f(1)}{h}$$ là:

- $$h = 1$$: $$(2^2 - 1)/1 = (4 - 1)/1 = 3$$ (lúc hình động bắt đầu)
- $$h = 0.1$$: $$(1.1^2 - 1)/0.1 = (1.21 - 1)/0.1 = 2.1$$
- $$h = 0.01$$: $$(1.01^2 - 1)/0.01 = (1.0201 - 1)/0.01 = 2.01$$

Các giá trị tiến dần về $$2$$. Phép biến đổi đại số cho thấy vì sao, và nó đúng với mọi $$x$$:

$$
\frac{(x + h)^2 - x^2}{h} = \frac{2xh + h^2}{h} = 2x + h .
$$

Khi $$h$$ tiến về 0, chỉ còn lại $$2x$$. Vậy đạo hàm của $$x^2$$ là $$f'(x) = 2x$$, và tại $$x = 1$$ nó bằng $$2$$.

Không phải hàm nào cũng có đạo hàm ở mọi điểm. Giá trị tuyệt đối $$\lvert x \rvert$$ có một góc nhọn tại 0. **ReLU** cũng vậy. Đây là một hàm dùng bên trong mạng nơ-ron, cho ra 0 với đầu vào âm và giữ nguyên đầu vào dương. Với $$\lvert x \rvert$$ tại 0, độ dốc cát tuyến là $$\lvert h \rvert / h$$, bằng $$+1$$ với mọi $$h > 0$$ và bằng $$-1$$ với mọi $$h < 0$$. Với ReLU, hai giá trị đó là $$+1$$ và $$0$$. Hai phía không tiến về cùng một số, nên không có một giới hạn duy nhất và không có đạo hàm tại 0. Khi đó phần mềm huấn luyện mạng dùng một con số cố định nằm giữa hai độ dốc của hai phía. Con số như vậy gọi là một **subgradient**.

Bạn có thể thấy góc nhọn này trong hình động ở đầu bài: chọn $$\lvert x \rvert$$, đặt $$x = 0$$, rồi so sánh một h dương nhỏ với một h âm nhỏ.

## Tiếp tuyến như một phép xấp xỉ {#the-tangent-line-as-an-approximation}

Ở gần điểm $$x$$, đường cong và tiếp tuyến của nó gần như trùng nhau. Bắt đầu ở độ cao $$f(x)$$ và đi sang phải một đoạn $$h$$. Tiếp tuyến có độ dốc $$f'(x)$$, nên nó đi lên $$f'(x)\, h$$:

$$
f(x + h) \approx f(x) + f'(x)\, h \qquad (\text{small } h).
$$

Đây gọi là **xấp xỉ tuyến tính** (linear approximation). Với $$f(x) = x^2$$ tại $$x = 1$$, nó cho $$f(1.1) \approx 1 + 2 \cdot 0.1 = 1.2$$, còn giá trị chính xác là $$1.1^2 = 1.21$$. Việc học bằng gradient dựa trên công thức này, vì nó dự đoán loss thay đổi thế nào khi một tham số dịch đi một chút. Hình 2 cho thấy dự đoán này chỉ tốt khi ở gần tiếp điểm.

<figure class="nb-fig">
<img src="/assets/img/notebook/derivatives-tangent-lines.png" alt="Đồ thị f(x) = sin x với x từ trừ pi đến pi, kèm ba tiếp tuyến thẳng. Một đường nét đứt màu hồng tím chạm đường cong tại điểm cực tiểu gần x = -1.5 và gần như nằm ngang. Một đường gạch-chấm màu xanh lá đi qua gốc tọa độ với độ dốc 1. Một đường chấm màu đỏ chạm đường cong gần x = 2 với độ dốc âm. Mỗi đường nằm sát đường cong gần tiếp điểm của nó và tách xa dần khi ra xa." width="460" loading="lazy">
<figcaption>Hình 2. Hàm sin (màu xanh dương) và các tiếp tuyến của nó tại x = −1.5, 0 và 2. Đạo hàm của sin x là cos x, nên ba độ dốc là cos(−1.5) ≈ 0.07, cos 0 = 1 và cos 2 ≈ −0.42. Ở gần tiếp điểm, mỗi đường nằm sát đường cong. Ra xa hơn, đường cong uốn đi và khoảng hở tăng lên, gần như tỉ lệ với bình phương khoảng cách: xa gấp đôi thì hở gấp bốn. Riêng với tiếp tuyến tại 0, khoảng hở tăng theo lập phương khoảng cách (xa gấp đôi thì hở gấp tám), vì đường sin không cong tại điểm đó.
<span class="nb-credit">Nguồn: Zhang, Lipton, Li và Smola (2023), <a href="https://en-v2.d2l.ai/chapter_appendix-mathematics-for-deep-learning/single-variable-calculus.html">Dive into Deep Learning</a>, ấn bản đầu tiên, mục 22.3.2.3, "Linear Approximation". CC BY-SA 4.0.</span></figcaption>
</figure>

### Tiếp tuyến xấp xỉ tốt đến đâu? {#how-good-is-the-tangent-line}

Điều đó phụ thuộc vào bước đi $$h$$. Nếu giảm bước đi một nửa, mức thay đổi của $$f$$ cũng giảm khoảng một nửa, nhưng sai số của tiếp tuyến nhỏ đi khoảng bốn lần. Để thấy vì sao, ta đặt tên cho sai số. Nó là phần còn lại khi lấy $$f$$ trừ đi tiếp tuyến:

$$
f(x + h) = f(x) + f'(x)\, h + \text{error}(h).
$$

Với $$f(x) = x^2$$, ta khai triển ra là đọc được sai số:

$$
(x + h)^2 = x^2 + 2x\, h + h^2 .
$$

Số hạng thứ nhất là $$f(x)$$. Số hạng thứ hai là $$f'(x)\, h$$, vì $$f'(x) = 2x$$. Vậy sai số là $$h^2$$. Với $$h = 0.1$$ nó bằng $$0.01$$, với $$h = 0.05$$ nó bằng $$0.0025$$, nhỏ hơn bốn lần.

Với các hàm trơn khác, sai số vào khoảng $$\tfrac12 f''(x)\, h^2$$. Ở đây $$f''$$ là **đạo hàm bậc hai**, tức đạo hàm của $$f'$$. Nó cho biết chính độ dốc thay đổi nhanh đến đâu, tức là đường cong uốn mạnh đến đâu, gọi là **độ cong** (curvature). Với $$x^2$$, độ dốc là $$2x$$, nên $$f'' = 2$$ và công thức cho $$\tfrac12 \cdot 2 \cdot h^2 = h^2$$, đúng như trên. [[Taylor Series|Chuỗi Taylor]] cho thấy công thức này từ đâu ra.

Sai số co lại **nhanh hơn** $$h$$: ngay cả sau khi chia cho $$h$$, nó vẫn tiến về 0. Với $$x^2$$, $$\text{error}(h)/h = h^2/h = h \to 0$$. Chỉ độ dốc $$f'(x)$$ mới có tính chất này. Nếu dùng độ dốc $$2x + 0.5$$, sai số sẽ là $$h^2 - 0.5h$$, và chia cho $$h$$ ta được $$h - 0.5$$, tiến về $$-0.5$$ chứ không về 0. Tính chất này cũng có thể dùng làm định nghĩa của đạo hàm, và ở dạng đó nó dùng được cho cả hàm nhiều biến.

Điều này quan trọng khi huấn luyện. Một bước huấn luyện dịch một tham số đi $$h$$ và trông đợi loss thay đổi $$f'(x)\, h$$, đúng như tiếp tuyến dự đoán. Điều đó chỉ đáng tin khi sai số, khoảng $$\tfrac12 f''(x)\, h^2$$, còn nhỏ so với $$f'(x)\, h$$. Nếu đường cong uốn mạnh hoặc bước đi dài, loss có thể tăng thay vì giảm. Vì vậy các bước huấn luyện không thể dài tùy ý.

### Một bước học {#one-step-of-learning}

Lấy một loss có một tham số $$w$$, $$L(w) = (w - 3)^2$$. Nó nhỏ nhất tại $$w = 3$$, nơi nó bằng 0. Khai triển ra ta được $$w^2 - 6w + 9$$, nên đạo hàm của nó là $$L'(w) = 2w - 6 = 2(w - 3)$$ (các quy tắc dùng ở đây nằm trong phần tiếp theo).

- **Xem độ dốc.** Bắt đầu tại $$w = 1$$. Ở đó $$L(1) = (1 - 3)^2 = 4$$ và $$L'(1) = 2(1 - 3) = -4$$. Độ dốc âm, nên tăng $$w$$ sẽ làm loss giảm.
- **Đi một bước ngược chiều độ dốc.** Đi bao xa là do một con số nhỏ mà ta tự chọn, gọi là **learning rate** $$\eta$$ (chữ Hy Lạp eta). Với $$\eta = 0.1$$: $$w \leftarrow 1 - 0.1 \cdot (-4) = 1.4$$. Mũi tên nghĩa là "thay $$w$$ bằng". Bước đi là $$h = 0.4$$.
- **Kiểm tra loss mới.** $$L(1.4) = (1.4 - 3)^2 = 2.56$$, giảm từ $$4$$.

Xấp xỉ tuyến tính dự đoán $$L(1) + L'(1)\, h = 4 + (-4)(0.4) = 2.4$$. Khoảng chênh so với giá trị thật là $$2.56 - 2.4 = 0.16$$. Với $$L'' = 2$$, nó đúng bằng số hạng sai số $$\tfrac12 L''\, h^2 = \tfrac12 \cdot 2 \cdot 0.4^2$$.

Bây giờ lấy một bước dài gấp 5 lần, với $$\eta = 0.5$$. Khi đó $$h = 0.5 \cdot 4 = 2$$, và xấp xỉ tuyến tính dự đoán loss bằng $$4 + (-4)(2) = -4$$. Điều này không thể xảy ra, vì bình phương không bao giờ âm. Loss thật tại $$w = 3$$ là $$0$$. Sai số là $$\tfrac12 \cdot 2 \cdot 2^2 = 4$$, lớn bằng chính loss lúc ta bắt đầu.

[[Gradient Descent]] lặp lại kiểu bước đi này nhiều lần, cho tất cả các tham số của mô hình cùng một lúc.

## Các quy tắc đạo hàm từ đâu mà có {#where-the-derivative-rules-come-from}

Bạn không cần tính giới hạn cho từng hàm mới. Những quy tắc sau đủ cho các hàm trong notebook này. Trong đó, $$n$$, $$a$$ và $$b$$ là những số cố định, $$f$$ và $$g$$ là các hàm của $$x$$, còn $$e \approx 2.718$$ là cơ số của logarit tự nhiên $$\ln$$.

- **Lũy thừa:** $$\frac{d}{dx} x^n = n x^{n-1}$$, ví dụ $$\frac{d}{dx} x^3 = 3x^2$$. **Hàm mũ:** $$\frac{d}{dx} e^x = e^x$$. **Logarit:** $$\frac{d}{dx} \ln x = 1/x$$.
- **Tổng và hằng số:** $$(a f + b g)' = a f' + b g'$$, ví dụ $$(5x^2 + 2x)' = 10x + 2$$. Một hằng số đứng riêng có đạo hàm bằng 0.
- **Tích:** $$(f g)' = f' g + f g'$$, ví dụ $$(x^2 e^x)' = 2x\, e^x + x^2 e^x$$.
- **Hàm hợp** (đầu ra của $$g$$ là đầu vào của $$f$$): $$(f(g(x)))' = f'(g(x))\, g'(x)$$. Đây là [[Chain Rule|quy tắc chuỗi]], được trình bày trong một bài riêng.

Hãy hình dung quy tắc tích bằng một hình chữ nhật có hai cạnh $$f$$ và $$g$$. Dịch $$x$$ đi một lượng nhỏ $$h$$, hai cạnh dài thêm khoảng $$f'h$$ và $$g'h$$. Diện tích $$fg$$ tăng thêm hai dải mỏng, $$f'h \cdot g$$ và $$f \cdot g'h$$. Nó còn tăng thêm một góc nhỏ xíu, $$f'h \cdot g'h$$, có chứa $$h^2$$ nên nhỏ hơn hai dải kia rất nhiều. Chia cho $$h$$, cho $$h$$ tiến về 0, và hai dải đó cho ta hai số hạng của quy tắc.

<details class="nb-more" markdown="1">
<summary markdown="span">Các quy tắc này từ đâu ra</summary>

Các quy tắc này suy ra được từ xấp xỉ tuyến tính: thay mỗi hàm bằng tiếp tuyến của nó, khai triển tích, rồi chỉ giữ các số hạng tỉ lệ với $$h$$. Ví dụ với quy tắc tích, trong đó $$f$$, $$f'$$, $$g$$ và $$g'$$ không kèm ngoặc là các giá trị tại $$x$$:

$$
f(x + h)\, g(x + h) \approx \big(f + f' h\big)\big(g + g' h\big)
$$

$$
= f g + (f' g + f g')\, h + f' g'\, h^2 .
$$

Hệ số của $$h$$ chính là đạo hàm, $$f'g + fg'$$; số hạng $$h^2$$, tức góc nhỏ của hình chữ nhật, vẫn tiến về 0 sau khi chia cho $$h$$, nên bị loại. Quy tắc lũy thừa là cùng phép khai triển đó với $$n$$ thừa số: $$(x + h)^n = x^n + n x^{n-1} h + (\text{terms with } h^2, h^3, \dots)$$.

Hàm mũ và logarit cần thêm một điều nữa: $$e^h \approx 1 + h$$ khi $$h$$ nhỏ, chính tính chất này làm cho số $$e$$ đặc biệt. Từ đó $$e^{x+h} = e^x e^h \approx e^x + e^x h$$, nên đạo hàm của $$e^x$$ là $$e^x$$. Với logarit, lấy đạo hàm hai vế của $$e^{\ln x} = x$$ bằng quy tắc chuỗi: $$e^{\ln x}\, (\ln x)' = 1$$, nên $$(\ln x)' = 1/x$$. Hai kết quả này còn mở rộng quy tắc lũy thừa cho những số mũ khác 1, 2, 3, …, chẳng hạn $$-1$$ trong ví dụ tiếp theo. Với $$x > 0$$, ta viết được $$x^n = e^{n \ln x}$$, và quy tắc chuỗi cho đạo hàm $$e^{n \ln x} \cdot n/x = n x^{n-1}$$.

</details>

### Đạo hàm của hàm sigmoid {#the-sigmoids-derivative}

**Sigmoid** là hàm $$\sigma(z) = 1/(1 + e^{-z})$$, trong đó $$\sigma$$ là chữ Hy Lạp sigma. Nó biến mọi số $$z$$ thành một số nằm giữa 0 và 1: $$\sigma(0) = 1/(1 + 1) = 0.5$$, $$\sigma(5) \approx 0.993$$ và $$\sigma(-5) \approx 0.007$$. Độ dốc của nó có công thức ngắn gọn, $$\sigma'(z) = \sigma(z)\,(1 - \sigma(z))$$.

Sigmoid dốc nhất tại $$z = 0$$, nơi độ dốc là $$0.5 \cdot (1 - 0.5) = 0.25$$. Khi đi xa về hai phía, nó gần như phẳng: tại $$z = 5$$, độ dốc là $$0.993 \cdot 0.007 \approx 0.007$$. Độ dài một bước huấn luyện bằng learning rate nhân với độ dốc, nên ở những đoạn phẳng đó các bước rất ngắn và việc học chậm.

<details class="nb-more" markdown="1">
<summary markdown="span">Thử làm: bạn có suy ra được công thức này từ các quy tắc ở trên không?</summary>

Viết $$\sigma(z) = 1/(1 + e^{-z}) = (1 + e^{-z})^{-1}$$. ([[Logistic Regression]] dùng hàm này để biến một điểm số thành xác suất.) Áp dụng quy tắc lũy thừa cho phần bên ngoài và quy tắc chuỗi cho phần bên trong ($$\frac{d}{dz} e^{-z} = -e^{-z}$$):

$$
\sigma'(z) = -(1 + e^{-z})^{-2} \cdot (-e^{-z}) = \frac{e^{-z}}{(1 + e^{-z})^2} .
$$

Tách phân số thành hai thừa số:

$$
\sigma'(z) = \frac{1}{1 + e^{-z}} \cdot \frac{e^{-z}}{1 + e^{-z}} = \sigma(z)\,\big(1 - \sigma(z)\big),
$$

vì $$1 - \sigma(z) = \frac{(1 + e^{-z}) - 1}{1 + e^{-z}} = \frac{e^{-z}}{1 + e^{-z}}$$. Đạo hàm được viết theo chính đầu ra $$\sigma(z)$$. Mạng đã tính đầu ra này khi đưa ra dự đoán, nên lúc huấn luyện có thể dùng lại nó. Tại $$z = 0$$: $$\sigma = 0.5$$, nên $$\sigma'(0) = 0.25$$. Đây là độ dốc lớn nhất của hàm này, vì $$s(1 - s)$$ lớn nhất tại $$s = 0.5$$. Khi $$z$$ ở xa 0, $$\sigma$$ gần 0 hoặc 1 và $$\sigma'$$ gần 0. Khi đó ta nói sigmoid bị **bão hòa** (saturated), và việc học chậm lại. Đây là một lý do khiến các [[Activation Functions|hàm kích hoạt]] khác, chẳng hạn ReLU, thay thế sigmoid ở các lớp bên trong của mạng.

</details>

## Kiểm tra đạo hàm bằng số {#checking-derivatives-numerically}

Giả sử bạn đã tính một đạo hàm bằng tay, hoặc viết code cho nó. Làm sao biết nó đúng? Hãy so nó với một độ dốc đo trực tiếp: thay đổi đầu vào một lượng nhỏ $$h$$, xem đầu ra thay đổi bao nhiêu, rồi chia. Cách này gọi là **sai phân hữu hạn** (finite difference).

Dạng đơn giản nhất là độ dốc cát tuyến ở đầu bài, $$\frac{f(x + h) - f(x)}{h}$$, chỉ bước về một phía. **Sai phân trung tâm** (central difference) dùng một bước sang phải và một bước sang trái. Khi đó hai điểm cách nhau $$2h$$:

$$
\frac{f(x + h) - f(x - h)}{2h} .
$$

Dưới đây là cả hai cách với $$f(x) = x^3$$ tại $$x = 1$$, nơi đạo hàm đúng là 3:

| $$h$$ | Một phía | Trung tâm |
| --- | --- | --- |
| 0.1 | 3.31 | 3.01 |
| 0.01 | 3.0301 | 3.0001 |

Hàng đầu tính từ $$1.1^3 = 1.331$$ và $$0.9^3 = 0.729$$: một phía $$(1.331 - 1)/0.1 = 3.31$$, trung tâm $$(1.331 - 0.729)/0.2 = 3.01$$.

Ở hàng thứ hai, bước nhỏ đi 10 lần. Sai số của cách một phía giảm từ 0.31 xuống 0.0301, nhỏ đi khoảng 10 lần, còn sai số của cách trung tâm giảm từ 0.01 xuống 0.0001, nhỏ đi 100 lần. Lý do nằm ở số hạng sai số $$\tfrac12 f''(x)\, h^2$$ của tiếp tuyến. Số hạng này như nhau khi bước sang phải và khi bước sang trái, vì $$(-h)^2 = h^2$$, nên nó triệt tiêu khi bạn lấy hiệu hai giá trị. Phần sai số còn lại co theo $$h^2$$ thay vì theo $$h$$. Với $$x^2$$ thì không còn lại gì: tại $$x = 1$$ với $$h = 0.1$$, bạn được đúng $$(1.1^2 - 0.9^2)/0.2 = (1.21 - 0.81)/0.2 = 2$$, trong khi công thức một phía cho $$2.1$$. Vì vậy, hãy dùng sai phân trung tâm khi kiểm tra một đạo hàm.

Sai phân hữu hạn có hai hạn chế:

- **Quá chậm để huấn luyện.** Muốn có đạo hàm theo một tham số, bạn phải thay đổi tham số đó rồi tính lại loss. Một mô hình có một triệu tham số cần thêm ít nhất một triệu lần tính loss chỉ cho một bước huấn luyện.
- **$$h$$ không được quá nhỏ.** Máy tính làm tròn mọi con số. Khi $$h$$ rất nhỏ, hai giá trị của hàm giống nhau ở gần như mọi chữ số, và sai số làm tròn có thể lớn ngang phần chênh lệch bạn muốn đo. Với $$x^3$$ tại $$x = 1$$ và $$h = 10^{-15}$$, phép tính 64-bit thông thường cho độ dốc một phía khoảng 3.33 thay vì 3.

Bài [[Debugging Training#Checking a gradient by finite differences|Debugging Training]] biến cách này thành một phép thử cho những phần của mạng mà bạn tự lập trình: nên dùng $$h$$ bao nhiêu, và sai số phải nhỏ đến đâu.

## Từ một biến đến hàng triệu biến {#from-one-variable-to-millions}

- [[Partial Derivatives and Gradients]] lấy đạo hàm theo từng biến một rồi gom chúng lại thành một vector, gọi là gradient.
- [[Backpropagation]] tính đạo hàm của loss theo hàng triệu trọng số bằng [[Chain Rule|quy tắc chuỗi]].
- [[Taylor Series]] mở rộng $$f(x + h) \approx f(x) + f'(x) h$$ bằng nhiều số hạng hơn, bắt đầu với độ cong $$f''$$.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với $$f(x) = x^3$$ tại $$x = 2$$, hãy tính độ dốc cát tuyến $$\frac{f(x + h) - f(x)}{h}$$ với $$h = 0.1$$ rồi so với $$f'(2)$$.</summary>

Ta có $$f(2) = 2^3 = 8$$ và $$f(2.1) = 2.1^3 = 9.261$$, nên độ dốc cát tuyến là $$(9.261 - 8)/0.1 = 12.61$$. Đạo hàm là $$f'(x) = 3x^2$$, nên $$f'(2) = 3 \cdot 2^2 = 12$$. Khai triển $$(x + h)^3$$ cho thấy độ dốc cát tuyến đúng bằng $$3x^2 + 3xh + h^2$$. Vậy phần chênh là $$3xh + h^2 = 0.6 + 0.01 = 0.61$$, và nó tiến về 0 khi $$h \to 0$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vẫn hàm và điểm đó: sai phân trung tâm $$\frac{f(x + h) - f(x - h)}{2h}$$ với $$h = 0.1$$ cho kết quả bao nhiêu?</summary>

Với $$2.1^3 = 9.261$$ và $$1.9^3 = 6.859$$, ta được $$(9.261 - 6.859)/0.2 = 2.402/0.2 = 12.01$$. Sai số là $$0.01$$, thay vì $$0.61$$ như độ dốc một phía. Các số hạng $$h^2$$ của hai phía triệt tiêu nhau, nên sai số co lại theo $$h^2$$ chứ không theo $$h$$ ([Kiểm tra đạo hàm bằng số](#checking-derivatives-numerically)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Gradient descent đi tới một điểm có $$f'(x) = 0$$. Đó có phải điểm cực tiểu không?</summary>

Chưa chắc. Độ dốc bằng 0 chỉ cho biết hàm bằng phẳng tại đó: có thể là cực tiểu, cực đại, một vùng bằng phẳng hay một điểm uốn có tiếp tuyến nằm ngang, như $$f(x) = x^3$$ tại 0. Bạn cần thêm thông tin, chẳng hạn giá trị của $$f$$ ở hai bên điểm đó, hoặc đạo hàm bậc hai: nếu $$f'' > 0$$ tại đó, độ dốc chuyển từ âm sang dương, và điểm đó là cực tiểu.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Dấu của đạo hàm cho biết phía nào là xuống dốc. Vậy sao không đi một bước thật lớn về phía đó để tới ngay điểm cực tiểu?</summary>

Bước đi dựa vào tiếp tuyến, $$f(x + h) \approx f(x) + f'(x)\, h$$, vốn bỏ qua một sai số khoảng $$\tfrac12 f''(x)\, h^2$$. Với $$h$$ nhỏ, sai số này nhỏ hơn $$f'(x)\, h$$ rất nhiều. Với $$h$$ lớn, nó có thể lớn ngang chính loss. Khi đó bước đi có thể nhảy vượt qua điểm cực tiểu và kết thúc ở một loss cao hơn trước (xem [Một bước học](#one-step-of-learning)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một nơ-ron đưa tổng $$z$$ của nó qua sigmoid và cho ra $$\sigma(z) = 0.9$$. Một nơ-ron khác cho ra $$0.999$$. Tính $$\sigma'(z)$$ cho từng nơ-ron; điều đó có ý nghĩa gì với việc học?</summary>

Dùng $$\sigma' = \sigma(1 - \sigma)$$: $$0.9 \cdot 0.1 = 0.09$$ và $$0.999 \cdot 0.001 \approx 0.001$$, trong khi giá trị lớn nhất là 0.25 tại $$\sigma = 0.5$$. Các bước huấn luyện tỉ lệ với độ dốc này. Nơ-ron thứ hai đã bão hòa, độ dốc của nó nhỏ hơn của nơ-ron thứ nhất khoảng 90 lần, nên các trọng số của nó hầu như không thay đổi.

</details>

## Tìm hiểu thêm {#learn-more}

- [3Blue1Brown, Essence of Calculus](https://www.3blue1brown.com/topics/calculus): chương 2 "The paradox of the derivative" và chương 3 "Derivative formulas through geometry".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 5 (Vector Calculus), mục 5.1 về đạo hàm của hàm một biến.
- [Dive into Deep Learning](https://d2l.ai/): mục "Calculus" trong phần kiến thức chuẩn bị (preliminaries).
- [Deep Learning book](https://www.deeplearningbook.org/): chương 4, mục 4.3 (Gradient-Based Optimization), để thấy gradient descent trong trường hợp một biến.
