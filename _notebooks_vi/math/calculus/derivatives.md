---
title: Derivatives
subtitle: "Đạo hàm"
updated: 2027-01-01
order: 1
tags: [calculus]
aliases: [Derivative]
---

> **Vì sao quan trọng?** Huấn luyện một mô hình nghĩa là nhích dần các tham số sao cho loss giảm xuống. Đạo hàm cho bạn biết: với một cú nhích rất nhỏ, loss thay đổi bao nhiêu và theo chiều nào, nhờ đó bạn biết nên đi về phía nào. Các optimizer trong học sâu đều dùng đạo hàm, hoặc phiên bản nhiều biến của nó là gradient.

**Cần biết trước:** chỉ cần đại số phổ thông — chương giải tích bắt đầu từ đây<br>**Đọc tiếp:** [[Partial Derivatives and Gradients]] · [[Chain Rule]] · [[Taylor Series]] · [[Gradient Descent]]
{: .nb-path}

## Phóng to đến khi đường cong thành đường thẳng {#zoom-in-until-the-curve-is-straight}

Phóng to đủ gần vào một đường cong trơn, bạn sẽ thấy nó trông như một đường thẳng. **Đạo hàm** tại một điểm là độ dốc của đường thẳng đó: "nếu dịch $$x$$ sang phải một lượng rất nhỏ, đầu ra sẽ thay đổi một lượng bằng (độ dốc) × (lượng đó)".

- Độ dốc dương: hàm đang đi lên. Muốn giảm nó thì dịch sang trái.
- Độ dốc âm: hàm đang đi xuống. Muốn giảm nó thì dịch sang phải.
- Độ dốc bằng 0: một chỗ bằng phẳng. Đó có thể là cực tiểu, cực đại hoặc một vùng phẳng (plateau), chứ không nhất thiết là cực tiểu: $$f(x) = x^3$$ có $$f'(0) = 0$$ tại một điểm uốn có tiếp tuyến nằm ngang.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/derivatives.svg" alt="" width="120" height="84">
<div markdown="1">

**Hai điểm tiến lại gần nhau.** Kẻ một đường thẳng qua hai điểm của đường cong $$y = x^2$$. Bây giờ trượt điểm thứ hai về phía điểm thứ nhất. Độ dốc của đường thẳng sẽ tăng vọt, nhảy lung tung, hay ổn định ở một con số?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="derivative" data-config='{"f":"x2","x":1,"h":1}'></div>
<figcaption>Bấm nút để chạy: h co từ 1 về gần 0. Đường cam qua hai điểm bắt đầu với độ dốc (4 − 1)/1 = 3 rồi biến thành tiếp tuyến màu xanh lá có độ dốc 2. Bạn cũng có thể kéo từng điểm.</figcaption>
</figure>

Bạn thấy gì?

- **Độ dốc ổn định lại.** 3, rồi 2.1, rồi 2.01, và không bao giờ xuống dưới 2.
- **Hai đường thẳng nhập làm một.** Khi hai điểm gần chạm nhau, đường cam và đường xanh lá trông như nhau.
- **Từ phía bên kia cũng vậy.** Kéo h tới một số âm nhỏ: độ dốc tiến lên 2 từ bên dưới.

Hình 1 cho thấy phép phóng to này trên một hàm thoạt nhìn chẳng hề đơn giản.

<figure class="nb-fig">
<img src="/assets/img/notebook/derivatives-zoom-to-a-line.png" alt="Ba đồ thị đường của f(x) = sin(x mũ x). Bên trái, x từ 0 đến 3: đường cong dao động giữa −1 và 1, càng lúc càng nhanh. Ở giữa, x từ 1.75 đến 2.25: một chỗ lõm trơn duy nhất đi xuống tới −1 gần x = 2.1. Bên phải, x từ 2.000 đến 2.010: một đường thẳng đi xuống từ khoảng −0.757 tới −0.80." width="680" loading="lazy">
<figcaption>Hình 1. Phóng to vào f(x) = sin(xˣ). (a) Trên [0, 3], hàm dao động rất mạnh. (b) Trên [1.75, 2.25], nó là một đường cong trơn. (c) Trên [2.0, 2.01], nó gần như không khác gì một đường thẳng: giảm khoảng 0.043 trên một bề rộng 0.01, tức độ dốc khoảng −4.3, gần với f′(2) ≈ −4.4.
<span class="nb-credit">Nguồn: Zhang, Lipton, Li và Smola (2023), <a href="https://en-v2.d2l.ai/chapter_appendix-mathematics-for-deep-learning/single-variable-calculus.html">Dive into Deep Learning</a>, ấn bản đầu tiên, mục 22.3.1 (ba đồ thị đặt cạnh nhau). CC BY-SA 4.0.</span></figcaption>
</figure>

## Đạo hàm là giới hạn của độ dốc cát tuyến {#the-derivative-as-a-limit-of-secant-slopes}

Đạo hàm của $$f$$ tại $$x$$ là giới hạn của độ dốc **cát tuyến** (secant) — đường thẳng đi qua hai điểm gần nhau trên đồ thị:

$$
f'(x) = \frac{df}{dx} = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}.
$$

Khi $$h$$ nhỏ dần, cát tuyến biến thành **tiếp tuyến** (tangent).

Cùng giới hạn đó, nhưng bằng con số. Với $$f(x) = x^2$$ tại $$x = 1$$, ta tính $$\frac{f(1 + h) - f(1)}{h}$$:

- $$h = 1$$: $$(4 - 1)/1 = 3$$ (cát tuyến ban đầu của widget)
- $$h = 0.1$$: $$(1.21 - 1)/0.1 = 2.1$$
- $$h = 0.01$$: $$(1.0201 - 1)/0.01 = 2.01$$

Các giá trị tiến dần về $$2$$, và quả thật $$f'(x) = 2x$$ cho $$f'(1) = 2$$. (Chính xác: $$\frac{(1+h)^2 - 1}{h} = 2 + h$$.)

Không phải hàm nào cũng có đạo hàm ở mọi điểm. $$\lvert x \rvert$$ và ReLU có một chỗ gãy tại 0. Với $$\lvert x \rvert$$, tỉ số trên bằng $$+1$$ với mọi $$h > 0$$ và bằng $$-1$$ với mọi $$h < 0$$ (với ReLU là $$+1$$ và $$0$$), nên không có một giới hạn duy nhất. Trong thực tế, các framework chỉ đơn giản chọn một giá trị tại đó (gọi là một "subgradient").

Bạn có thể thấy điều này ở hình đầu tiên: chọn $$\lvert x \rvert$$, đặt $$x = 0$$, rồi so sánh một h dương nhỏ với một h âm nhỏ.

## Tiếp tuyến như một phép xấp xỉ {#the-tangent-line-as-an-approximation}

Ở gần $$x$$, hàm số được mô tả tốt bởi tiếp tuyến của nó:

$$
f(x + h) \approx f(x) + f'(x)\, h \qquad (\text{small } h).
$$

"Xấp xỉ tuyến tính" này là ý tưởng cốt lõi đằng sau mọi phương pháp học dựa trên gradient. Hình 2 cho thấy xấp xỉ này chỉ đúng trong một vùng nhỏ quanh tiếp điểm.

<figure class="nb-fig">
<img src="/assets/img/notebook/derivatives-tangent-lines.png" alt="Đồ thị f(x) = sin x với x từ trừ pi đến pi, kèm ba tiếp tuyến thẳng. Một đường nét đứt màu hồng tím chạm đường cong tại điểm cực tiểu gần x = -1.5 và gần như nằm ngang. Một đường gạch-chấm màu xanh lá đi qua gốc tọa độ với độ dốc 1. Một đường chấm màu đỏ chạm đường cong gần x = 2 với độ dốc âm. Mỗi đường nằm sát đường cong gần tiếp điểm của nó và tách xa dần khi ra xa." width="460" loading="lazy">
<figcaption>Hình 2. Hàm sin (màu xanh dương) và các tiếp tuyến của nó tại x = −1.5, 0 và 2. Mỗi đường có độ dốc f′(x) = cos x tại điểm của nó và khớp sát đường cong ở gần đó; ra xa một chút, đường cong đã uốn đi và khoảng hở tăng lên, gần như tỉ lệ với bình phương khoảng cách tới tiếp điểm (riêng tiếp tuyến tại 0, nơi f″ = 0, thì tỉ lệ với lập phương khoảng cách).
<span class="nb-credit">Nguồn: Zhang, Lipton, Li và Smola (2023), <a href="https://en-v2.d2l.ai/chapter_appendix-mathematics-for-deep-learning/single-variable-calculus.html">Dive into Deep Learning</a>, ấn bản đầu tiên, mục 22.3.2.3, "Linear Approximation". CC BY-SA 4.0.</span></figcaption>
</figure>

### Tiếp tuyến xấp xỉ tốt đến đâu? {#how-good-is-the-tangent-line}

Rất tốt, miễn là bước đi nhỏ. Giảm bước đi một nửa thì sai số nhỏ đi khoảng bốn lần: nó thay đổi theo $$h^2$$, còn bản thân mức thay đổi thì theo $$h$$.

Chữ "xấp xỉ" có thể phát biểu một cách chặt chẽ, và phát biểu chặt chẽ đó cũng chính là định nghĩa đạo hàm dùng được cho nhiều biến. Ta viết sai số của tiếp tuyến thành

$$
f(x + h) = f(x) + f'(x)\, h + \text{error}(h).
$$

Với $$f(x) = x^2$$, sai số tính được chính xác và rất dễ thấy:

$$
(x + h)^2 = x^2 + 2x\, h + h^2 ,
$$

nên phần tiếp tuyến là $$2x\,h$$ và sai số là $$h^2$$. Giảm bước đi một nửa thì sai số giảm 4 lần. Tổng quát, với một hàm $$f$$ trơn, sai số vào khoảng $$\tfrac12 f''(x)\, h^2$$ (số hạng tiếp theo của [[Taylor Series|chuỗi Taylor]]). Tính chất then chốt: sai số co lại **nhanh hơn** $$h$$, tức là $$\text{error}(h) / h \to 0$$. Chính điều này làm cho $$f'(x)$$ là độ dốc *tốt nhất*: mọi độ dốc khác đều để lại một sai số tỉ lệ với $$h$$.

Điều này có ý nghĩa thực tế trực tiếp. Một bước gradient dựa vào tiếp tuyến, và chỉ đáng tin khi số hạng $$h^2$$ còn nhỏ so với số hạng $$h$$. Độ cong lớn hoặc bước đi lớn sẽ làm xấp xỉ này hỏng; đó là lý do learning rate không thể lớn tùy ý.

### Một bước học {#one-step-of-learning}

Lấy một loss có một tham số, $$L(w) = (w - 3)^2$$, đạt cực tiểu tại $$w = 3$$. Khi đó $$L'(w) = 2(w - 3)$$.

- Tại $$w = 1$$: $$L(1) = 4$$ và $$L'(1) = -4$$. Độ dốc âm, nên tăng $$w$$ sẽ làm loss giảm.
- Đi một bước ngược chiều độ dốc với learning rate $$\eta = 0.1$$: $$w \leftarrow 1 - 0.1 \cdot (-4) = 1.4$$.
- Loss mới: $$L(1.4) = (1.4 - 3)^2 = 2.56$$, giảm từ $$4$$. Xấp xỉ tuyến tính dự đoán $$4 + (-4)(0.4) = 2.4$$, khá gần vì bước đi nhỏ. Khoảng chênh $$2.56 - 2.4 = 0.16$$ đúng bằng số hạng sai số $$\tfrac12 L''\, h^2 = \tfrac12 \cdot 2 \cdot 0.4^2$$: một bước lớn gấp 5 lần ($$h = 2$$, $$\eta = 0.5$$) sẽ để lại sai số bằng 4, lớn ngang chính giá trị loss.

[[Gradient Descent]] chính là bước này trong nhiều chiều: đi ngược chiều đạo hàm, rồi lặp lại.

## Các quy tắc đạo hàm từ đâu mà có {#where-the-derivative-rules-come-from}

Những quy tắc bạn cần:

- **Lũy thừa:** $$\frac{d}{dx} x^n = n x^{n-1}$$. **Hàm mũ:** $$\frac{d}{dx} e^x = e^x$$. **Logarit:** $$\frac{d}{dx} \ln x = 1/x$$.
- **Tổng và hằng số:** $$(a f + b g)' = a f' + b g'$$.
- **Tích:** $$(f g)' = f' g + f g'$$.
- **Hàm hợp:** $$(f(g(x)))' = f'(g(x))\, g'(x)$$ (đây là [[Chain Rule|quy tắc chuỗi]], được trình bày trong một bài riêng).

Hãy hình dung quy tắc tích như một hình chữ nhật có hai cạnh $$f$$ và $$g$$. Kéo dài cả hai cạnh thêm một chút. Diện tích tăng thêm hai dải mỏng, cộng một góc nhỏ xíu không đáng kể. Hai dải đó chính là hai số hạng của quy tắc.

<details class="nb-more" markdown="1">
<summary markdown="span">Các quy tắc này từ đâu ra</summary>

Các quy tắc này suy ra được từ xấp xỉ tuyến tính: thay mỗi hàm bằng tiếp tuyến của nó, khai triển tích, rồi chỉ giữ các số hạng tỉ lệ với $$h$$. Ví dụ với quy tắc tích:

$$
f(x + h)\, g(x + h) \approx \big(f + f' h\big)\big(g + g' h\big)
$$

$$
= f g + (f' g + f g')\, h + f' g'\, h^2 .
$$

Hệ số của $$h$$ chính là đạo hàm, $$f'g + fg'$$; số hạng $$h^2$$ tiến về 0 nhanh hơn $$h$$ nên bị loại. Hãy hình dung một hình chữ nhật có hai cạnh $$f$$ và $$g$$: khi cả hai cạnh cùng dài thêm, diện tích tăng thêm hai dải mỏng ($$f'h \cdot g$$ và $$f \cdot g'h$$) cùng một ô chữ nhật nhỏ ở góc ($$f'g'h^2$$), và ô này không đáng kể khi lấy giới hạn. Quy tắc lũy thừa là cùng phép khai triển đó với $$n$$ thừa số: $$(x + h)^n = x^n + n x^{n-1} h + (\text{terms with } h^2, h^3, \dots)$$.

Hàm mũ và logarit cần thêm một điều nữa: $$e^h \approx 1 + h$$ khi $$h$$ nhỏ, chính tính chất này làm cho số $$e$$ đặc biệt. Từ đó $$e^{x+h} = e^x e^h \approx e^x + e^x h$$, nên đạo hàm của $$e^x$$ là $$e^x$$. Với logarit, lấy đạo hàm hai vế của $$e^{\ln x} = x$$ bằng quy tắc chuỗi: $$e^{\ln x}\, (\ln x)' = 1$$, nên $$(\ln x)' = 1/x$$. Hai kết quả này còn mở rộng quy tắc lũy thừa cho mọi số mũ, chẳng hạn $$-1$$ trong ví dụ tiếp theo: với $$x > 0$$, $$x^n = e^{n \ln x}$$ có đạo hàm $$e^{n \ln x} \cdot n/x = n x^{n-1}$$.

</details>

### Đạo hàm của hàm sigmoid {#the-sigmoids-derivative}

Hàm sigmoid ép mọi số vào khoảng từ 0 tới 1. Độ dốc của nó có công thức ngắn gọn, $$\sigma'(z) = \sigma(z)\,(1 - \sigma(z))$$. Nó dốc nhất ở giữa, với độ dốc 0.25 tại $$z = 0$$, và gần như phẳng khi đi xa về hai phía. Ở những đoạn phẳng đó, việc học chậm lại.

<details class="nb-more" markdown="1">
<summary markdown="span">Thử làm: bạn có suy ra được công thức này từ các quy tắc ở trên không?</summary>

Lấy $$\sigma(z) = 1/(1 + e^{-z}) = (1 + e^{-z})^{-1}$$, hàm "nén" giá trị (squashing function) của [[Logistic Regression]]. Áp dụng quy tắc lũy thừa cho phần bên ngoài và quy tắc chuỗi cho phần bên trong ($$\frac{d}{dz} e^{-z} = -e^{-z}$$):

$$
\sigma'(z) = -(1 + e^{-z})^{-2} \cdot (-e^{-z}) = \frac{e^{-z}}{(1 + e^{-z})^2} .
$$

Tách phân số thành hai thừa số:

$$
\sigma'(z) = \frac{1}{1 + e^{-z}} \cdot \frac{e^{-z}}{1 + e^{-z}} = \sigma(z)\,\big(1 - \sigma(z)\big),
$$

vì $$1 - \sigma(z) = \frac{(1 + e^{-z}) - 1}{1 + e^{-z}} = \frac{e^{-z}}{1 + e^{-z}}$$. Đạo hàm được viết theo chính đầu ra, nên backpropagation có thể dùng lại giá trị đã tính trong forward pass. Tại $$z = 0$$: $$\sigma = 0.5$$, nên $$\sigma'(0) = 0.25$$. Đây là độ dốc lớn nhất của hàm này, vì $$s(1 - s)$$ lớn nhất tại $$s = 0.5$$. Khi $$\lvert z \rvert$$ lớn, $$\sigma$$ gần 0 hoặc 1 và $$\sigma'$$ gần 0: đó là hiện tượng "bão hòa" (saturation) làm chậm việc học, và là một lý do khiến các [[Activation Functions|hàm kích hoạt]] như ReLU thay thế sigmoid ở các lớp ẩn.

</details>

## Kiểm tra đạo hàm bằng số {#checking-derivatives-numerically}

Giả sử bạn đã tính một đạo hàm bằng tay, hoặc viết code cho nó. Làm sao biết nó đúng? Hãy so nó với một độ dốc đo trực tiếp: thay đổi đầu vào một lượng nhỏ $$h$$, xem đầu ra thay đổi bao nhiêu, rồi chia. Cách này gọi là **sai phân hữu hạn** (finite difference).

Dạng đơn giản nhất là thương ở đầu bài, $$\frac{f(x + h) - f(x)}{h}$$, chỉ bước về một phía. **Sai phân trung tâm** (central difference) bước về cả hai phía:

$$
\frac{f(x + h) - f(x - h)}{2h} .
$$

Dưới đây là cả hai cách với $$f(x) = x^3$$ tại $$x = 1$$, nơi đạo hàm đúng là 3:

| $$h$$ | Một phía | Trung tâm |
| --- | --- | --- |
| 0.1 | 3.31 | 3.01 |
| 0.01 | 3.0301 | 3.0001 |

Khi bước nhỏ đi 10 lần, sai số của cách một phía nhỏ đi khoảng 10 lần, còn sai số của cách trung tâm nhỏ đi 100 lần. Lý do nằm ở số hạng sai số $$\tfrac12 f''(x)\, h^2$$ của tiếp tuyến. Số hạng này như nhau khi bước sang phải và khi bước sang trái, nên nó triệt tiêu khi bạn lấy hiệu hai giá trị. Phần sai số còn lại co theo $$h^2$$ thay vì theo $$h$$. (Với $$x^2$$ thì không còn lại gì: tại $$x = 1$$ với $$h = 0.1$$, bạn được đúng $$(1.21 - 0.81)/0.2 = 2$$, trong khi công thức một phía cho $$2.1$$.) Vì vậy, hãy dùng sai phân trung tâm khi kiểm tra gradient.

Sai phân hữu hạn có hai hạn chế:

- **Quá chậm để huấn luyện.** Chúng cần thêm ít nhất một lần tính hàm cho mỗi tham số, mà một mô hình có thể có hàng triệu tham số.
- **$$h$$ không được quá nhỏ.** Máy tính làm tròn mọi con số. Khi $$h$$ rất nhỏ, hai giá trị của hàm giống nhau ở gần như mọi chữ số, và sai số làm tròn lớn hơn cả phần chênh lệch bạn muốn đo.

Bài [[Debugging Training#Checking a gradient by finite differences|Debugging Training]] biến cách này thành một phép thử cho những lớp bạn tự viết: nên dùng $$h$$ bao nhiêu, và sai số phải nhỏ đến đâu.

## Từ một biến đến hàng triệu biến {#from-one-variable-to-millions}

- [[Partial Derivatives and Gradients]] lấy đạo hàm theo từng biến một rồi gom chúng lại thành một vector.
- [[Backpropagation]] tính đạo hàm của loss theo hàng triệu trọng số bằng [[Chain Rule|quy tắc chuỗi]].
- [[Taylor Series]] mở rộng $$f(x + h) \approx f(x) + f'(x) h$$ bằng các số hạng độ cong.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với $$f(x) = x^3$$ tại $$x = 2$$, hãy tính độ dốc cát tuyến $$\frac{f(x + h) - f(x)}{h}$$ với $$h = 0.1$$ rồi so với $$f'(2)$$.</summary>

$$(2.1^3 - 8)/0.1 = (9.261 - 8)/0.1 = 12.61$$, còn $$f'(2) = 3 \cdot 2^2 = 12$$. Thương này đúng bằng $$3x^2 + 3xh + h^2$$, nên phần chênh $$0.61$$ là số hạng sai số, và nó co lại khi $$h \to 0$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vẫn hàm và điểm đó: sai phân trung tâm $$\frac{f(x + h) - f(x - h)}{2h}$$ với $$h = 0.1$$ cho kết quả bao nhiêu?</summary>

$$(9.261 - 6.859)/0.2 = 2.402/0.2 = 12.01$$, sai số chỉ $$0.01$$ thay vì $$0.61$$. Các số hạng $$h^2$$ của hai phía triệt tiêu nhau, nên sai số co lại theo $$h^2$$ chứ không theo $$h$$; vì thế khi kiểm tra gradient người ta dùng công thức này ([Kiểm tra đạo hàm bằng số](#checking-derivatives-numerically)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Gradient descent đi tới một điểm có $$f'(x) = 0$$. Đó có phải điểm cực tiểu không?</summary>

Chưa chắc. Độ dốc bằng 0 chỉ cho biết hàm bằng phẳng tại đó: có thể là cực tiểu, cực đại, một vùng bằng phẳng hay một điểm uốn nằm ngang, như $$f(x) = x^3$$ tại 0. Bạn cần thêm thông tin, chẳng hạn dấu của $$f''$$ hoặc giá trị của hàm quanh điểm đó.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Dấu của đạo hàm cho biết phía nào là xuống dốc. Vậy sao không đi một bước thật lớn về phía đó để tới ngay điểm cực tiểu?</summary>

Mỗi bước dựa vào tiếp tuyến $$f(x + h) \approx f(x) + f'(x)\, h$$, và phần sai số bị bỏ qua tăng theo $$\tfrac12 f''(x)\, h^2$$. Với $$h$$ nhỏ, phần này không đáng kể; với $$h$$ lớn, nó có thể lớn ngang chính loss, và bước đi có thể vượt quá điểm cực tiểu, làm loss tăng lên (xem [Một bước học](#one-step-of-learning)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đơn vị sigmoid cho ra $$\sigma(z) = 0.9$$, một đơn vị khác cho ra $$0.999$$. Tính $$\sigma'(z)$$ cho từng đơn vị; điều đó có ý nghĩa gì với việc học?</summary>

Dùng $$\sigma' = \sigma(1 - \sigma)$$: $$0.9 \cdot 0.1 = 0.09$$ và $$0.999 \cdot 0.001 \approx 0.001$$, trong khi giá trị lớn nhất là 0.25 tại $$\sigma = 0.5$$. Một đơn vị đã bão hòa gần như không truyền ngược gradient nào, nên các đầu vào của nó hầu như không học được.

</details>

## Tìm hiểu thêm {#learn-more}

- [3Blue1Brown, Essence of Calculus](https://www.3blue1brown.com/topics/calculus): chương 2 "The paradox of the derivative" và chương 3 "Derivative formulas through geometry".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 5 (Vector Calculus), mục 5.1 về đạo hàm của hàm một biến.
- [Dive into Deep Learning](https://d2l.ai/): mục "Calculus" trong phần kiến thức chuẩn bị (preliminaries).
- [Deep Learning book](https://www.deeplearningbook.org/): chương 4, mục 4.3 (Gradient-Based Optimization), để thấy gradient descent trong trường hợp một biến.
