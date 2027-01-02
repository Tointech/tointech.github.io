---
title: Taylor Series
subtitle: "Chuỗi Taylor"
updated: 2027-01-02
order: 5
tags: [calculus]
aliases: [Taylor Expansion]
---

> **Vì sao quan trọng?** Ở gần bất kỳ điểm nào, một hàm trơn gần như giống hệt một đa thức, tức tổng của một hằng số, một bội số của $$x$$, một bội số của $$x^2$$, và cứ thế tiếp tục. Hằng số cho biết độ cao, số hạng $$x$$ cho biết độ dốc và số hạng $$x^2$$ cho biết độ cong. Trong học máy, hàm đó thường là loss. Hai hay ba số hạng đầu tiên của nó cho biết vì sao gradient descent làm loss giảm, mỗi bước được dài bao nhiêu, và vì sao phương pháp Newton cần rất ít bước.

**Cần biết trước:** [[Derivatives]] · [[Partial Derivatives and Gradients]] · [[Jacobian, Hessian and Matrix Calculus]]<br>**Đọc tiếp:** [[Gradient Descent]] · [[Convexity]] · [[Momentum and Adam]]
{: .nb-path}

## Một đa thức sao chép hàm số tại một điểm {#a-polynomial-that-copies-the-function-at-one-point}

Cộng và nhân là việc dễ đối với máy tính. Nhưng làm sao nó tính được $$\cos 2$$ chỉ bằng hai phép tính này?

Một cách là dùng **đa thức** (polynomial): một hằng số, cộng một bội số của $$x$$, cộng một bội số của $$x^2$$, và cứ thế tiếp tục. Tính nó chỉ cần cộng và nhân. Các số nhân đó gọi là **hệ số** (coefficient). Nếu chọn đúng hệ số, đa thức rất sát với hàm cos ở gần một điểm đã chọn. Càng thêm nhiều số hạng, nó càng giữ được độ sát ở xa điểm đó hơn. Số mũ cao nhất được dùng gọi là **bậc** (order).

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/taylor-series.svg" alt="" width="120" height="84">
<div markdown="1">

**Sao chép một đường cong.** Giả sử bạn chỉ được dùng $$1, x, x^2, x^3, \dots$$ và muốn sao chép $$\cos x$$ ở gần $$x = 0$$. Bạn sẽ bắt đầu bằng đường nào, rồi sửa điều gì tiếp theo?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="taylor" data-config='{"fn":"cos","order":0}'></div>
<figcaption>Bấm nút để thêm từng số hạng một. Đường cam là đa thức; dải xanh lá cho thấy nơi nó lệch cos x không quá 0.1. Sau đó hãy chọn eˣ, rồi ln(1 + x), khi đó dải xanh không rộng thêm được nữa. Một mục phía sau sẽ giải thích vì sao.</figcaption>
</figure>

Bạn thấy gì?

- **Bậc 0** là một hằng số. Nó chỉ đúng về độ cao tại 0: $$\cos 0 = 1$$, nên đó là một đường nằm ngang ở mức 1.
- **Bậc 2** đúng thêm về độ uốn. Parabol $$1 - x^2/2$$ gần với hàm cos khi $$x$$ nằm giữa −1 và 1: tại 1 nó cho 0.5, còn $$\cos 1 = 0.540$$.
- **Bậc 4** là $$1 - x^2/2 + x^4/24$$. Số hạng mới nâng đường cong lên ở chỗ parabol rơi quá nhanh. Nó bám sát đến tận $$x = \pm 2$$, nơi nó cho $$1 - 2 + 0.667 = -0.333$$, còn $$\cos 2 = -0.416$$.
- **Mỗi số hạng mới không làm thay đổi gì tại chính điểm 0.** Độ cao, độ dốc và độ uốn đã đúng thì vẫn đúng, còn dải xanh rộng ra.

Vậy đa thức sao chép hàm số tại một điểm: trước hết là độ cao, rồi độ dốc, rồi độ uốn, và cứ thế tiếp tục. Việc còn lại là tìm các hệ số.

Lấy $$e^x$$ làm ví dụ, và giả sử ta muốn tính $$e^{0.1}$$. Tại $$x = 0$$ ta biết mọi thứ về hàm này. Giá trị của nó là $$e^0 = 1$$, và vì $$e^x$$ là đạo hàm của chính nó, mọi đạo hàm tại đó cũng bằng 1. Vậy hãy tìm một đa thức $$p(h) = c_0 + c_1 h + c_2 h^2 + \dots$$ có giá trị và mọi đạo hàm tại $$h = 0$$ đều bằng 1. Ở đây $$h$$ là khoảng cách tính từ 0, còn $$c_0, c_1, \dots$$ là các hệ số cần tìm.

Mỗi hệ số quyết định đúng một trong các con số này, nên ta tìm được từng hệ số một:

1. **Giá trị.** Tại $$h = 0$$, mọi số hạng chứa $$h$$ đều bằng 0, chỉ còn lại $$c_0$$. Vậy $$c_0 = 1$$.
2. **Độ dốc.** $$p'(h) = c_1 + 2c_2 h + 3c_3 h^2 + \dots$$, bằng $$c_1$$ tại $$h = 0$$. Nó phải bằng 1, nên $$c_1 = 1$$.
3. **Đạo hàm bậc hai.** $$p''(h) = 2c_2 + 6c_3 h + \dots$$, bằng $$2c_2$$ tại $$h = 0$$. Nó phải bằng 1, nên $$c_2 = \tfrac12$$.
4. **Đạo hàm bậc ba.** $$p^{(3)}(h) = 6c_3 + \dots$$, bằng $$6c_3$$ tại $$h = 0$$. Nó phải bằng 1, nên $$c_3 = \tfrac16$$.

Với bốn số hạng này và $$h = 0.1$$: $$e^{0.1} \approx 1 + 0.1 + \tfrac12 \cdot 0.01 + \tfrac16 \cdot 0.001 = 1 + 0.1 + 0.005 + 0.000167 = 1.105167$$. Giá trị đúng là $$1.105171$$.

Cách làm này dùng được cho mọi số mũ $$k$$. Mỗi lần lấy đạo hàm, số mũ hiện tại được đưa xuống thành một thừa số, nên lấy đạo hàm $$h^k$$ đúng $$k$$ lần cho ta $$k \cdot (k-1) \cdots 1$$. Số này gọi là "$$k$$ giai thừa" và viết là $$k!$$. Chẳng hạn $$3! = 3 \cdot 2 \cdot 1 = 6$$. Sau $$k$$ lần đó, các lũy thừa thấp hơn đã thành 0, còn các lũy thừa cao hơn vẫn chứa $$h$$ nên bằng 0 tại $$h = 0$$. Viết $$p^{(k)}$$ cho đạo hàm bậc $$k$$, phần còn lại là

$$
p^{(k)}(0) = k!\, c_k .
$$

Giờ lấy một hàm trơn $$f$$ bất kỳ và một điểm $$a$$ bất kỳ. Đa thức tại khoảng cách 0 phải có đạo hàm bậc $$k$$ bằng với đạo hàm cùng bậc của $$f$$ tại $$a$$, nên $$k!\, c_k = f^{(k)}(a)$$, từ đó $$c_k = f^{(k)}(a)/k!$$. Tổng với các hệ số này là **chuỗi Taylor** của $$f$$ quanh $$a$$:

$$
f(a + h) = f(a) + f'(a)\, h + \frac{f''(a)}{2}\, h^2 + \frac{f'''(a)}{6}\, h^3 + \dots = \sum_{k=0}^{\infty} \frac{f^{(k)}(a)}{k!}\, h^k .
$$

Ở đây $$h$$ là khoảng cách tính từ $$a$$, và dấu tổng với $$\infty$$ nghĩa là các số hạng kéo dài mãi. Trong thực tế ta dừng lại sau một số hạng nào đó. Dừng sau số hạng $$h^n$$ cho ta **đa thức Taylor bậc $$n$$**. Số $$k!$$ ở mẫu triệt tiêu số $$k!$$ xuất hiện khi lấy đạo hàm $$h^k$$ đúng $$k$$ lần.

## Giá trị, độ dốc, độ cong {#value-slope-curvature}

Mỗi số hạng trong ba số hạng đầu tiên mô tả một điều bạn nhìn thấy được trên đường cong:

- $$f(a)$$ là độ cao tại $$a$$. Nếu chỉ có số hạng này, xấp xỉ nói rằng hàm số không thay đổi.
- $$f'(a)\, h$$ thêm độ dốc. Kết quả là đường tiếp tuyến trong bài [[Derivatives]], và sai số của nó co lại theo $$h^2$$.
- $$\tfrac12 f''(a)\, h^2$$ thêm độ uốn. Nếu $$f''(a) > 0$$, ở gần $$a$$ đường cong nằm phía trên tiếp tuyến; nếu $$f''(a) < 0$$, nó nằm phía dưới.

Khi $$h$$ nhỏ, các số hạng sau đó ngày càng ít quan trọng, vì $$h^3, h^4, \dots$$ nhỏ hơn $$h^2$$ nhiều. Với $$h = 0.1$$, các lũy thừa này là $$0.01$$, $$0.001$$ và $$0.0001$$. Vì thế ở gần $$a$$, vài số hạng đầu tiên là đủ.

Giờ ta có thể tìm các số hạng trong hình động. Lấy $$f(x) = \cos x$$ và $$a = 0$$, khi đó $$h = x$$. Các đạo hàm của $$\cos x$$ là $$-\sin x$$, $$-\cos x$$, $$\sin x$$, rồi lại là $$\cos x$$. Tại 0 chúng bằng $$0, -1, 0, 1$$, và cứ thế lặp lại. Chia cho $$k!$$, ta được

$$
\cos x = 1 - \frac{x^2}{2} + \frac{x^4}{24} - \frac{x^6}{720} + \dots
$$

Đó là các số hạng mà hình động thêm vào: đường nằm ngang, phần uốn xuống, rồi phần sửa lại đi lên. Không có lũy thừa lẻ vì $$\cos x$$ có cùng giá trị tại $$x$$ và $$-x$$, còn lũy thừa lẻ thì không.

## Cần bao nhiêu số hạng? {#how-many-terms-do-you-need}

Khi $$h$$ nhỏ, có một quy tắc đơn giản: **sai số lớn cỡ bằng số hạng đầu tiên mà bạn bỏ đi.** Bảng bên dưới cho thấy điều này bằng con số.

Phát biểu chính xác cũng gần giống quy tắc này. Nếu bạn dừng sau số hạng bậc $$n$$, sai số bằng đúng số hạng kế tiếp, chỉ khác một chỗ: đạo hàm trong đó không lấy tại $$a$$, mà tại một điểm $$\xi$$ (chữ Hy Lạp xi) nào đó nằm giữa $$a$$ và $$a + h$$:

$$
f(a + h) - \sum_{k=0}^{n} \frac{f^{(k)}(a)}{k!}\, h^k = \frac{f^{(n+1)}(\xi)}{(n+1)!}\, h^{n+1} .
$$

Vế trái là hàm số trừ đi đa thức Taylor của nó, tức là sai số. Công thức không cho biết $$\xi$$ nằm ở đâu. Nhưng khi $$h$$ nhỏ thì nó ở gần $$a$$, nên đạo hàm tại $$\xi$$ gần bằng đạo hàm tại $$a$$. Khi đó sai số gần bằng số hạng kế tiếp của chuỗi, đúng như quy tắc trên.

### e mũ 0.1 {#e-to-the-01}

Quanh 0, chuỗi của $$e^h$$ là $$e^{h} = 1 + h + h^2/2 + h^3/6 + \dots$$, như đã tìm ở trên. Bảng này cho các bậc đầu tiên tại $$h = 0.1$$, với giá trị đúng là 1.1051709:

| bậc | giá trị xấp xỉ | sai số |
|---|---|---|
| 1 | 1.1 | 5.2·10⁻³ |
| 2 | 1.105 | 1.7·10⁻⁴ |
| 3 | 1.1051667 | 4.3·10⁻⁶ |
| 4 | 1.1051708 | 8.5·10⁻⁸ |

Mỗi số hạng thêm vào làm sai số nhỏ đi từ 30 đến 50 lần. Và mỗi sai số đều gần với số hạng đầu tiên bị bỏ đi: với bậc 1 đó là $$0.1^2/2 = 5 \cdot 10^{-3}$$, với bậc 2 là $$0.1^3/6 = 1.7 \cdot 10^{-4}$$.

Càng xa 0, bạn càng cần nhiều số hạng hơn. Tại $$h = 1$$, mọi lũy thừa $$h^k$$ đều bằng 1, nên các số hạng chỉ nhỏ dần nhờ $$k!$$ ở mẫu. Để tính $$e^1 = e$$ với sai số dưới $$10^{-6}$$, bạn cần đến bậc 9, có sai số $$3 \cdot 10^{-7}$$.

### log(1 + x) xấp xỉ x, nhưng chỉ ở gần {#log1--x-is-about-x-but-only-nearby}

Bốn đạo hàm đầu tiên của $$\ln(1 + x)$$ là $$(1 + x)^{-1}$$, $$-(1 + x)^{-2}$$, $$2(1 + x)^{-3}$$ và $$-6(1 + x)^{-4}$$. Tại $$0$$, hàm số bằng $$\ln 1 = 0$$ và các đạo hàm này bằng $$1, -1, 2, -6$$. Chia cho $$1!, 2!, 3!, 4!$$, tức là cho $$1, 2, 6, 24$$, ta được

$$
\ln(1 + x) = x - \frac{x^2}{2} + \frac{x^3}{3} - \frac{x^4}{4} + \dots
$$

Với $$x$$ nhỏ, chỉ số hạng đầu tiên đã khá sát: tại $$x = 0.1$$ nó cho $$0.1$$, hai số hạng đầu cho $$0.1 - 0.005 = 0.095$$, và giá trị đúng là $$\ln(1.1) = 0.0953$$.

Điều này có hai ứng dụng thực tế. Thứ nhất, có thể đọc một thay đổi vài phần trăm ngay từ logarit. Nếu một mức giá tăng 5%, nó được nhân với 1.05, và logarit của nó tăng thêm $$\ln 1.05 \approx 0.049$$, gần bằng 0.05. Thứ hai, nó giải quyết một vấn đề làm tròn. Máy tính chỉ lưu khoảng 16 chữ số của một số, nên $$1 + 10^{-17}$$ bị làm tròn thành 1, và logarit của nó ra 0 thay vì $$10^{-17}$$ ([[Floating-Point Numbers]]). Vì vậy các thư viện có hàm `log1p(x)`, tính $$\ln(1 + x)$$ mà không cộng 1 trước.

Bây giờ hãy chọn ln(1 + x) trong hình động ở đầu bài và thêm số hạng. Dải xanh lá rộng ra, nhưng không bao giờ vượt qua $$x = 1$$. Tại $$x = 1.5$$, kết quả sau 1, 2, 3, … số hạng là $$1.5, 0.375, 1.5, 0.23, 1.75, -0.15, 2.30, \dots$$. Chúng dao động ngày càng mạnh, trong khi giá trị đúng là $$\ln 2.5 = 0.916$$.

Bản thân hàm số không có vấn đề gì tại $$1.5$$. Vấn đề nằm ở phía bên kia: tại $$x = -1$$, hàm số là $$\ln 0$$, vốn không tồn tại, và ở gần đó các giá trị tiến về $$-\infty$$. Điểm này cách 0, nơi ta dựng chuỗi, một khoảng bằng 1. Khi đó chuỗi chỉ dùng được đến khoảng cách 1, ở cả hai phía. Khoảng cách này gọi là **bán kính hội tụ** (radius of convergence) của chuỗi. Vậy với một số hàm, thêm số hạng chỉ có ích trong một khoảng cách cố định. Với $$e^x$$ và $$\cos x$$ thì không có giới hạn như vậy.

Hình 1 cho thấy cả hai hiệu ứng: điều xảy ra với $$\ln(1 + x)$$ ở hai phía của $$x = 1$$, và sai số của $$e^h$$ giảm thế nào khi $$h$$ nhỏ dần. Ô thứ ba thuộc về mục nói về gradient descent bên dưới.

<figure class="nb-fig">
<img src="/assets/img/notebook/taylor-series-convergence.png" alt="Ba ô hình. a: ln(1 + x) màu đen cùng các đa thức Taylor bậc 2, 5, 10 và 25 của nó quanh 0; tất cả đều bám sát đường cong trong khoảng −1 đến 1, và sau đường nét đứt tại x = 1 các bậc cao vọt lên hoặc lao xuống. b: đồ thị log–log của sai số các đa thức bậc 1 đến bậc 4 của e mũ h theo h từ 0.001 đến 1; bốn đường thẳng có độ dốc 2, 3, 4 và 5, với các chấm tại h = 0.1. c: một loss logistic regression trên dữ liệu chim cánh cụt dọc theo hướng âm gradient, theo learning rate, màu đen, cùng tiếp tuyến bậc 1 đi thẳng xuống và parabol bậc 2 gần như trùng với đường cong thật; các đường chấm đánh dấu cực tiểu η* của parabol và gấp đôi giá trị đó, nơi loss quay về gần giá trị ban đầu." loading="lazy">
<figcaption>Hình 1. (a) ln(1 + x) màu đen cùng các đa thức bậc 2, 5, 10 và 25 của nó. Đến x = 1, thêm số hạng thì có ích. Ra ngoài đó, bậc càng cao càng lệch xa. (b) Sai số của e^h với bậc 1 đến bậc 4. Trên cả hai trục, mỗi vạch chia gấp 10 lần vạch trước. Mỗi bậc cho một đường thẳng, và bậc càng cao, sai số giảm càng nhanh khi h nhỏ dần. (c) Loss của một mô hình thật sau một bước gradient, với các learning rate η khác nhau (đen). Parabol bậc 2 gần như trùng với đường cong này, kể cả khi vượt quá bước tốt nhất η*. <a href="#figure-1-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu (c): Gorman, Williams và Fraser (2014), chim cánh cụt quần đảo Palmer, CC0. Hình vẽ riêng cho notebook này (tính toán).</span></figcaption>
</figure>

## Chuỗi Taylor nhiều biến {#taylor-series-in-many-variables}

Một loss có thể phụ thuộc vào hàng triệu tham số, nhưng vẫn dùng được ý tưởng đó. Đứng tại điểm $$\mathbf{x}$$, chọn một bước $$\mathbf{h}$$ rồi đi theo nó trên một đường thẳng. Độ cao dọc đường đi là một hàm một biến, có độ dốc và độ uốn. Từ đó ta có công thức đã gặp trong [[Jacobian, Hessian and Matrix Calculus]]:

$$
f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h} + \frac12\, \mathbf{h}^\top H(\mathbf{x})\, \mathbf{h} .
$$

Ba số hạng lại là độ cao, độ dốc và độ uốn:

- [[Gradient]] $$\nabla f$$, vector các đạo hàm riêng, thay cho $$f'$$. Tích vô hướng của nó với bước đi là thay đổi mà độ dốc dự đoán.
- [[Hessian|Ma trận Hessian]] $$H$$, ma trận các đạo hàm riêng bậc hai, thay cho $$f''$$. Số $$\mathbf{h}^\top H \mathbf{h}$$ là độ cong theo hướng của $$\mathbf{h}$$ nhân với bình phương độ dài $$\lVert \mathbf{h} \rVert^2$$, giống như $$f''$$ được nhân với $$h^2$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Chứng minh: đưa về một biến</summary>

Đi dọc theo đường thẳng từ $$\mathbf{x}$$ đến $$\mathbf{x} + \mathbf{h}$$. Gọi $$t$$ là phần đường đã đi, từ 0 đến 1, và $$g(t)$$ là độ cao tại đó:

$$
g(t) = f(\mathbf{x} + t\,\mathbf{h}), \qquad g(0) = f(\mathbf{x}), \qquad g(1) = f(\mathbf{x} + \mathbf{h}) .
$$

Khi $$t$$ tăng, mỗi tọa độ $$x_i$$ thay đổi với tốc độ $$h_i$$. Vì vậy theo [[Chain Rule|quy tắc chuỗi]], cộng các đường đi qua mọi tọa độ, hai đạo hàm đầu tiên của $$g$$ tại $$t = 0$$ là

$$
g'(0) = \sum_i \frac{\partial f}{\partial x_i}\, h_i = \nabla f(\mathbf{x})^\top \mathbf{h},
$$

$$
g''(0) = \sum_i \sum_j \frac{\partial^2 f}{\partial x_i\, \partial x_j}\, h_i h_j = \mathbf{h}^\top H(\mathbf{x})\, \mathbf{h} .
$$

Chuỗi Taylor của $$g$$ quanh 0, với một bước dài 1, là $$g(1) \approx g(0) + g'(0) + \tfrac12 g''(0)$$. Thay hai đạo hàm vào, ta được công thức ở trên.

</details>

<details class="nb-more" markdown="1">
<summary markdown="span">Thử tính: công thức này gần đúng đến đâu với $$\log(e^{x_1} + e^{x_2})$$ ở gần $$(0, 0)$$?</summary>

Ở đây $$\log$$ là logarit tự nhiên. Tại $$\mathbf{x} = (0, 0)$$, hàm số bằng $$\log(1 + 1) = \log 2 = 0.6931$$. Các đạo hàm riêng của nó là $$e^{x_i}/(e^{x_1} + e^{x_2})$$, chính là hàm [[Softmax|softmax]]. Vậy tại $$(0, 0)$$ gradient là $$p = (\tfrac12, \tfrac12)$$. Ma trận Hessian là ma trận Jacobian của softmax ở bài trước, $$\operatorname{diag}(p) - p\,p^\top$$. Các phần tử trên đường chéo bằng $$\tfrac12 - \tfrac14 = \tfrac14$$, các phần tử còn lại bằng $$-\tfrac14$$. Lấy bước $$\mathbf{h} = (0.2, -0.1)$$:

1. Số hạng độ dốc là $$p^\top \mathbf{h} = \tfrac12 \cdot 0.2 - \tfrac12 \cdot 0.1 = 0.05$$, nên bậc 1 cho $$0.6931 + 0.05 = 0.7431$$.
2. Với độ uốn, nhân ra ta được $$\mathbf{h}^\top H \mathbf{h} = \tfrac14 (h_1 - h_2)^2 = \tfrac14 \cdot 0.3^2 = 0.0225$$. Một nửa của nó là $$0.01125$$, nên bậc 2 cho $$0.75440$$.
3. Giá trị chính xác là $$\log(e^{0.2} + e^{-0.1}) = 0.75436$$.

Sai số là $$0.011$$ với bậc 1 và $$0.00004$$ với bậc 2.

</details>

## Vì sao gradient descent chạy được, và được phép bước xa đến đâu {#why-gradient-descent-works-and-how-far-it-may-step}

**Xuống dốc trong sương mù.** Bạn đứng trên sườn đồi trong sương mù và chỉ cảm nhận được độ dốc dưới chân. Bạn có thể bước xuống dốc bao xa trước khi có nguy cơ tới một chỗ cao hơn chỗ cũ?

[[Gradient Descent]] gặp đúng vấn đề này. Gọi $$\theta$$ (chữ Hy Lạp theta) là vector chứa mọi tham số của mô hình, $$L(\theta)$$ là loss và $$g = \nabla L(\theta)$$ là gradient của nó. Một bước đi từ $$\theta$$ đến $$\theta - \eta g$$, trong đó $$\eta > 0$$ là learning rate. Vậy bước đi là $$\mathbf{h} = -\eta g$$. Thay nó vào công thức Taylor, trước hết bỏ qua số hạng chứa ma trận Hessian:

$$
L(\theta - \eta g) \approx L(\theta) - \eta\, g^\top g = L(\theta) - \eta\, \lVert g \rVert^2 .
$$

Bình phương độ dài $$\lVert g \rVert^2$$ luôn dương, trừ khi gradient bằng 0. Vậy thay đổi dự đoán $$-\eta\, \lVert g \rVert^2$$ là số âm, và loss giảm. Nhưng dự đoán này đã bỏ qua số hạng Hessian, nên nó chỉ đúng khi bước đi đủ nhỏ. Để biết nhỏ đến mức nào, hãy giữ số hạng đó lại:

$$
L(\theta - \eta g) \approx L(\theta) - \eta\, \lVert g \rVert^2 + \frac{\eta^2}{2}\, g^\top H g .
$$

**Một ví dụ.** Lấy một loss có một tham số, $$L(w) = (w - 3)^2$$, tại $$w = 1$$. Loss bằng $$(1 - 3)^2 = 4$$, gradient là $$g = 2(1 - 3) = -4$$ và đạo hàm bậc hai là $$H = 2$$. Vậy $$\lVert g \rVert^2 = 16$$ và $$g^\top H g = 2 \cdot 16 = 32$$, và công thức cho $$4 - 16\eta + 16\eta^2$$:

| $$\eta$$ | Loss sau một bước |
| --- | --- |
| 0.1 | 2.56 |
| 0.5 | 0 |
| 0.9 | 2.56 |
| 1 | 4 |
| 1.25 | 9 |

Khi $$\eta$$ tăng đến $$0.5$$, loss sau một bước thấp dần, rồi sau đó lại cao lên. Tại $$\eta = 1$$, nó quay về 4, đúng mức ban đầu. Với $$\eta$$ lớn hơn nữa, bước đi dẫn tới một loss cao hơn trước.

Công thức tổng quát cũng như vậy. Xét theo $$\eta$$, nó là một parabol. Số hạng chứa $$\eta$$ làm loss giảm, còn số hạng chứa $$\eta^2$$ làm loss tăng nếu $$g^\top H g > 0$$, tức là nếu loss cong lên theo hướng của bước đi. Từ đó suy ra ba điều:

- **Learning rate tốt nhất** nằm ở chỗ parabol thấp nhất. Tại đó đạo hàm $$-\lVert g \rVert^2 + \eta\, g^\top H g$$ bằng 0, nên $$\eta^\ast = \lVert g \rVert^2 / (g^\top H g)$$. Trong ví dụ, nó bằng $$16/32 = 0.5$$.
- **Loss tăng lên** khi $$\eta > 2\lVert g \rVert^2 / (g^\top H g)$$, tức là gấp đôi learning rate tốt nhất. Trong ví dụ, mốc này bằng 1.
- **Mọi $$\eta < 2/\lambda_{\max}$$ đều làm loss giảm**, dù $$g$$ theo hướng nào. Ở đây $$\lambda_{\max}$$ là [[Eigenvalues|trị riêng]] lớn nhất của $$H$$, tức độ cong mạnh nhất trong mọi hướng. Vì vậy $$g^\top H g$$ nhiều nhất bằng $$\lambda_{\max} \lVert g \rVert^2$$, và giới hạn ở ý trên ít nhất bằng $$2/\lambda_{\max}$$.

Hình 1c cho thấy parabol này với loss của một mô hình thật. Nó bám sát loss thật với mọi learning rate từ $$\eta = 0$$ đến quá $$2\eta^\ast$$.

Nếu loss chỉ chứa các số hạng đến bậc hai, như trong ví dụ, công thức là chính xác, không có sai số. Khi đó giới hạn $$\eta < 2/\lambda_{\max}$$ đúng ở mọi bước. Trong ví dụ, độ cong bằng $$2$$ ở mọi nơi, nên gradient descent đi tới cực tiểu với mọi $$\eta$$ nhỏ hơn $$1$$, và $$\eta = 0.5$$ tới đó chỉ sau một bước. Với các loss khác, độ cong thay đổi từ điểm này sang điểm khác. Lập luận trên vẫn dùng được nếu độ cong không bao giờ vượt quá một số cố định, và số đó được dùng thay cho $$\lambda_{\max}$$. Kết quả này gọi là descent lemma (bổ đề hạ dốc), được giải thích trong [[Gradient Descent]].

Hướng có độ cong mạnh nhất giới hạn learning rate. Ở các hướng có độ cong nhỏ, độ dốc cũng nhỏ, và với learning rate này các bước theo những hướng đó rất ngắn. Chúng chậm đến mức nào phụ thuộc vào tỉ số $$\lambda_{\max} / \lambda_{\min}$$, gọi là số điều kiện. [[Momentum and Adam]] là hai phương pháp giúp đi nhanh hơn ở những hướng này.

## Phương pháp Newton {#newtons-method}

Gradient descent chỉ dùng số hạng độ dốc, và ta phải tự chọn learning rate. Phương pháp Newton dùng thêm độ uốn. Nó lấy ba số hạng đầu tiên của chuỗi Taylor, tạo thành một parabol, rồi đi thẳng tới điểm thấp nhất của parabol đó. Với một biến, parabol là $$f(x) + f'(x) h + \tfrac12 f''(x) h^2$$. Nếu $$f''(x) > 0$$, nó thấp nhất ở nơi đạo hàm theo $$h$$ bằng 0:

$$
f'(x) + f''(x)\, h = 0 \quad \Rightarrow \quad h = -\frac{f'(x)}{f''(x)} .
$$

Với nhiều biến, gradient theo $$\mathbf{h}$$ của ba số hạng này là $$\nabla f(\mathbf{x}) + H\mathbf{h}$$. Cho nó bằng 0, ta được **bước Newton**

$$
\mathbf{h} = -H^{-1} \nabla f(\mathbf{x}) .
$$

### Newton trên e^x − 2x {#newton-on-ex--2x}

Tìm cực tiểu của $$f(x) = e^x - 2x$$. Các đạo hàm là $$f'(x) = e^x - 2$$ và $$f''(x) = e^x$$. Cực tiểu nằm ở nơi $$e^x = 2$$, tức tại $$x^\ast = \ln 2 = 0.693147$$, nên ta có thể kiểm tra phương pháp này. Một bước Newton thay $$x$$ bằng $$x - (e^x - 2)/e^x = x - 1 + 2e^{-x}$$. Bắt đầu từ $$x_0 = 0$$. Bước đầu tiên cho $$0 - 1 + 2 = 1$$, và cứ thế tiếp tục:

| bước | x | sai số x − ln 2 |
|---|---|---|
| 1 | 1.0 | 3.1·10⁻¹ |
| 2 | 0.735759 | 4.3·10⁻² |
| 3 | 0.694042 | 9.0·10⁻⁴ |
| 4 | 0.6931476 | 4.0·10⁻⁷ |
| 5 | 0.6931472 | 8·10⁻¹⁴ |

Khi đã gần cực tiểu, mỗi sai số bằng khoảng một nửa **bình phương** của sai số trước đó: $$(4.3 \cdot 10^{-2})^2 / 2 \approx 9 \cdot 10^{-4}$$. Vì vậy số chữ số đúng tăng gần gấp đôi sau mỗi bước. Điều này gọi là hội tụ bậc hai (quadratic convergence). Lý do vẫn là số hạng đầu tiên bị bỏ đi. Parabol bỏ qua số hạng chứa $$h^3$$, mà đạo hàm của số hạng đó tỉ lệ với $$h^2$$. Vì vậy vị trí nơi đạo hàm bằng 0 bị sai một lượng tỉ lệ với bình phương khoảng cách tới cực tiểu.

### Vì sao không dùng phương pháp Newton để huấn luyện mạng {#why-newtons-method-is-not-used-to-train-networks}

Nếu loss chỉ chứa các số hạng đến bậc hai, phương pháp Newton tới cực tiểu chỉ sau một bước, dù số điều kiện là bao nhiêu. Theo mỗi hướng vector riêng của $$H$$, nó chia bước đi cho độ cong của hướng đó. Với mạng sâu, có ba điều khiến phương pháp này không dùng được:

- **Chi phí.** Với $$n$$ tham số, $$H$$ có $$n^2$$ phần tử, và giải hệ phương trình để tìm bước đi tốn khoảng $$n^3$$ phép tính. Với $$n = 10^9$$, đó là $$10^{18}$$ phần tử và $$10^{27}$$ phép tính.
- **Bước đi có thể dẫn tới sai loại điểm.** Phương pháp Newton đi tới nơi gradient của xấp xỉ bằng 0. Nếu $$H$$ có trị riêng âm, điểm đó không phải cực tiểu mà là cực đại hoặc điểm yên ngựa, nơi hàm số đi lên theo một số hướng và đi xuống theo các hướng khác. Loss của mạng nơ-ron có nhiều điểm mà tại đó $$H$$ có trị riêng âm.
- **Nhiễu.** Khi huấn luyện, gradient và $$H$$ được ước lượng từ một phần nhỏ ngẫu nhiên của dữ liệu, gọi là [[Stochastic Gradient Descent|mini-batch]], nên cả hai đều có sai số ngẫu nhiên. Phương pháp Newton chia cho độ cong. Ở nơi độ cong nhỏ, phép chia này làm sai số ngẫu nhiên lớn lên.

Trong thực tế, người ta dùng các phương pháp rẻ hơn, thay $$H$$ bằng một thứ đơn giản hơn:

- **L-BFGS** không bao giờ tính $$H$$. Nó ước lượng độ cong từ việc gradient đã thay đổi thế nào qua vài bước gần nhất.
- **Adam** chia mỗi tọa độ của bước đi cho độ lớn thường gặp của các gradient gần đây ở tọa độ đó. Việc này giống như thay $$H$$ bằng một ma trận chỉ có phần tử trên đường chéo, và là một phép thay thế rất thô.
- **K-FAC** ([Martens và Grosse, 2015](https://arxiv.org/abs/1503.05671)) và **Shampoo** ([Gupta và cộng sự, 2018](https://arxiv.org/abs/1802.09568)) nằm ở giữa. Một ma trận trọng số kích thước $$m \times n$$ có $$mn$$ trọng số, nên phần Hessian của nó sẽ là một ma trận $$mn \times mn$$. Thay vào đó, chúng dùng hai ma trận nhỏ, một ma trận $$m \times m$$ và một ma trận $$n \times n$$.

## Những nơi khác khai triển này xuất hiện {#other-places-the-expansion-appears}

Chỉ giữ lại hai hoặc ba số hạng đầu còn hữu ích ở nhiều phần khác của học máy. Các ví dụ này dùng những ý tưởng ở các bài sau, nên bạn có thể bỏ qua khi đọc lần đầu.

- **Độ bất định đi qua một hàm số (delta method).** Cho $$X$$ là một đại lượng ngẫu nhiên có trung bình $$\mu$$ và có các giá trị luôn ở gần $$\mu$$. Khi đó $$f(X) \approx f(\mu) + f'(\mu)(X - \mu)$$: độ lệch so với trung bình được nhân với độ dốc $$f'(\mu)$$. Phương sai là trung bình của bình phương độ lệch, nên $$\mathrm{Var}[f(X)] \approx f'(\mu)^2\, \mathrm{Var}[X]$$ ([[Expectation and Variance]]). Chẳng hạn, cho $$X$$ có trung bình 10 và độ lệch chuẩn 1. Độ dốc của $$\ln x$$ tại 10 là $$1/10$$, nên $$\ln X$$ có độ lệch chuẩn khoảng $$0.1 \cdot 1 = 0.1$$.
- **Thay đổi nhỏ của một phân phối xác suất.** KL divergence là một con số đo một phân phối cách một phân phối khác bao xa ([[Cross-Entropy and KL Divergence]]). Cho $$p_\theta$$ là một phân phối có tham số $$\theta$$, và thay đổi tham số đó một lượng nhỏ $$\delta$$. KL divergence giữa phân phối cũ và phân phối mới bằng 0 tại $$\delta = 0$$ và không bao giờ âm, nên 0 là giá trị nhỏ nhất của nó. Vì vậy số hạng độ cao và số hạng độ dốc đều bằng 0, và độ uốn là số hạng đầu tiên còn lại: $$\mathrm{KL}(p_\theta \,\Vert\, p_{\theta + \delta}) \approx \tfrac12\, \delta^\top F \delta$$. Ma trận các đạo hàm bậc hai $$F$$ gọi là ma trận thông tin Fisher (Fisher information). Với một đồng xu ra mặt ngửa với xác suất $$p = 0.5$$, $$F = 1/(p(1 - p)) = 4$$. Đổi $$p$$ thành $$0.6$$ cho khoảng $$\tfrac12 \cdot 4 \cdot 0.1^2 = 0.020$$, và giá trị chính xác là $$0.0204$$. Một số phương pháp huấn luyện trong [[Policy Gradients]] dùng điều này để giữ mỗi lần cập nhật mô hình ở mức nhỏ.
- **Thay một mạng bằng một mô hình tuyến tính.** Đầu ra của một mạng $$f(x; \theta)$$ phụ thuộc vào đầu vào $$x$$ và các trọng số $$\theta$$. Chỉ giữ các số hạng đến bậc một quanh các trọng số ban đầu $$\theta_0$$, thì đầu ra phụ thuộc tuyến tính vào thay đổi $$\theta - \theta_0$$. Trong các mạng rất rộng, tức có rất nhiều nơ-ron ở mỗi lớp, trọng số có thể dịch chuyển ít đến mức mô hình tuyến tính này mô tả tốt quá trình huấn luyện. Đó là ý tưởng của neural tangent kernel. Trong các mạng dùng trong thực tế, trọng số thường dịch chuyển quá xa nên điều này không còn đúng.
- **Khi nào xấp xỉ không còn đúng.** Một mạng dùng ReLU có các điểm gãy, nơi độ dốc nhảy đột ngột. Công thức Taylor chỉ đúng ở giữa hai điểm gãy. Ngoài ra, độ cong của loss của một mạng sâu có thể thay đổi ngay trong một bước huấn luyện. Vì vậy chỉ nên tin xấp xỉ này ở gần điểm hiện tại. Đó là một lý do của hai biện pháp phòng ngừa thường dùng: bắt đầu với learning rate nhỏ rồi tăng dần (**warmup**), và làm ngắn lại các gradient quá dài (**gradient clipping**).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Dùng đa thức Taylor bậc 2 của $$\sqrt{x}$$ quanh $$a = 4$$ để ước lượng $$\sqrt{4.2}$$.</summary>

Hàm số là $$f(x) = \sqrt{x} = x^{1/2}$$ với $$f(4) = 2$$. Các đạo hàm của nó là $$f'(x) = \tfrac12 x^{-1/2}$$, bằng $$\tfrac14$$ tại 4, và $$f''(x) = -\tfrac14 x^{-3/2}$$, bằng $$-\tfrac1{32}$$ tại 4. Với $$h = 0.2$$: $$2 + \tfrac14 \cdot 0.2 - \tfrac12 \cdot \tfrac1{32} \cdot 0.04 = 2 + 0.05 - 0.000625 = 2.049375$$. Giá trị đúng là $$2.0493902$$. Sai số khoảng $$1.5 \cdot 10^{-5}$$, gần bằng số hạng đầu tiên bị bỏ đi, số hạng chứa $$h^3$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">$$\ln(1 + x)$$ không có bước nhảy hay điểm gãy nào tại $$x = 1.5$$. Vậy vì sao thêm số hạng vào chuỗi Taylor của nó quanh 0 không đưa bạn đến gần giá trị đúng ở đó hơn?</summary>

Do điều xảy ra tại $$x = -1$$. Tại đó hàm số là $$\ln 0$$, vốn không tồn tại, và ở gần đó các giá trị tiến về $$-\infty$$. Điểm này cách 0 một khoảng bằng 1, nên chuỗi chỉ dùng được đến khoảng cách 1, ở cả hai phía. Tại 1.5, kết quả dao động ngày càng mạnh khi bạn thêm số hạng (xem [log(1 + x) xấp xỉ x, nhưng chỉ ở gần](#log1--x-is-about-x-but-only-nearby)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Tại điểm hiện tại, gradient là $$g = (2, 1)$$ và ma trận Hessian là $$H = \mathrm{diag}(1, 4)$$. Theo công thức Taylor có số hạng Hessian, learning rate nào làm loss giảm nhiều nhất trong một bước, và vượt quá learning rate nào thì loss tăng lên?</summary>

$$\lVert g \rVert^2 = 2^2 + 1^2 = 5$$ và $$g^\top H g = 1 \cdot 2^2 + 4 \cdot 1^2 = 8$$. Vậy learning rate tốt nhất là $$\eta^\ast = \lVert g \rVert^2 / (g^\top H g) = 5/8 = 0.625$$. Loss tăng lên khi $$\eta > 2\eta^\ast = 1.25$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn dùng phương pháp Newton để cực tiểu hóa $$\cos x$$, bắt đầu từ $$x = 0.5$$. Bước đầu tiên đi tới đâu, và vì sao đó là điều tệ?</summary>

Với $$f'(x) = -\sin x$$ và $$f''(x) = -\cos x$$, bước đi là $$h = -f'/f'' = -\sin x/\cos x = -\tan x$$. Tại 0.5 nó bằng $$-\tan 0.5 \approx -0.546$$, nên bạn tới $$x \approx -0.046$$. Điểm này nằm sát 0, nơi $$\cos x$$ đạt cực đại chứ không phải cực tiểu. Lý do là $$f''(0.5)$$ âm, nên parabol xấp xỉ quay bề lõm xuống dưới, và điểm có độ dốc bằng 0 là điểm cao nhất của nó.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đại lượng đo được $$X$$ có trung bình 4 và độ lệch chuẩn 0.2. Độ lệch chuẩn của $$\sqrt{X}$$ vào khoảng bao nhiêu?</summary>

Chỉ giữ số hạng độ dốc: $$\sqrt{X} \approx \sqrt{\mu} + f'(\mu)(X - \mu)$$ với $$\mu = 4$$. Độ dốc của $$\sqrt{x}$$ là $$\tfrac12 x^{-1/2}$$, bằng $$\tfrac14$$ tại 4. Độ lệch so với trung bình được nhân với độ dốc này, nên độ lệch chuẩn khoảng $$\tfrac14 \cdot 0.2 = 0.05$$. Đây là delta method trong mục [Những nơi khác khai triển này xuất hiện](#other-places-the-expansion-appears).

</details>

## Tìm hiểu thêm {#learn-more}

- [3Blue1Brown, Essence of Calculus](https://www.3blue1brown.com/topics/calculus): chương "Taylor series".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 5, các mục về chuỗi Taylor, về tuyến tính hóa và chuỗi Taylor nhiều biến.
- [Deep Learning book](https://www.deeplearningbook.org/): chương 4, mục 4.3.1 (công thức Taylor có ma trận Hessian, dùng để chọn learning rate).

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Hình 1: toàn bộ số đo.** (a) Với x từ −1 đến 1, thêm số hạng thì có ích: tại x = 0.5, đa thức bậc 25 có sai số 4·10⁻¹⁰. Sau x = 1, thêm số hạng làm sai số lớn hơn. Có bậc đi lên, có bậc đi xuống.

(b) Với e^h, sai số bậc n giảm theo h^(n+1), tức một đường thẳng có độ dốc n + 1 khi cả hai trục đều là trục logarit; các chấm tại h = 0.1 là các sai số trong bảng (5.2·10⁻³, 1.7·10⁻⁴, 4.3·10⁻⁶, 8.5·10⁻⁸).

(c) Loss của một logistic regression, mô hình dự đoán xác suất của một trong hai lớp (class). Ở đây nó dự đoán giới tính của 333 con chim cánh cụt từ cân nặng và độ dày mỏ đã chuẩn hóa. Ta xuất phát từ các trọng số chưa phải tốt nhất và đi một bước theo −g với learning rate η. Công thức Taylor có số hạng Hessian đặt learning rate tốt nhất tại η* = ‖g‖²/(gᵀHg) = 8.6, nơi loss thật giảm từ 0.574 xuống 0.249 (công thức dự đoán 0.242). Tại 2η*, loss tăng trở lại 0.542, gần với điểm xuất phát, đúng như parabol dự đoán.

</div>
