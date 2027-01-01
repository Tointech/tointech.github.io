---
title: Taylor Series
subtitle: "Chuỗi Taylor"
updated: 2027-01-01
order: 5
tags: [calculus]
aliases: [Taylor Expansion]
---

> **Vì sao quan trọng?** Ở gần bất kỳ điểm nào, một hàm trơn trông giống một đa thức: một hằng số, rồi một đường thẳng (gradient), rồi một parabol (độ cong). Gần như mọi lập luận về việc vì sao một optimizer chạy được, learning rate nào là an toàn, hay vì sao phương pháp Newton hội tụ nhanh đến thế đều là lập luận về hai hay ba số hạng đầu tiên của đa thức này.

**Cần biết trước:** [[Derivatives]] · [[Partial Derivatives and Gradients]] · [[Jacobian, Hessian and Matrix Calculus]]<br>**Đọc tiếp:** [[Gradient Descent]] · [[Convexity]] · [[Momentum and Adam]]
{: .nb-path}

## Một đa thức sao chép hàm số tại một điểm {#a-polynomial-that-copies-the-function-at-one-point}

Máy tính không thể uốn một sợi dây thành đường cos. Nó chỉ biết cộng và nhân. Vậy nó tính $$\cos 2$$ bằng cách nào?

Câu trả lời là một đa thức: một hằng số, cộng một bội số của $$x$$, cộng một bội số của $$x^2$$, và cứ thế tiếp tục. Tính nó chỉ cần cộng và nhân. Với các hệ số đúng, nó bám rất sát đường cos, và càng thêm nhiều số hạng thì phần bám sát càng rộng.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/taylor-series.svg" alt="" width="120" height="84">
<div markdown="1">

**Sao chép một đường cong.** Giả sử bạn chỉ được dùng $$1, x, x^2, x^3, \dots$$ và muốn sao chép $$\cos x$$ ở gần $$x = 0$$. Bạn sẽ bắt đầu bằng đường nào, rồi sửa điều gì tiếp theo?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="taylor" data-config='{"fn":"cos","order":0}'></div>
<figcaption>Bấm nút để thêm từng số hạng một. Đường cam là đa thức; dải xanh lá cho thấy nơi nó lệch cos x không quá 0.1. Sau đó hãy thử eˣ, rồi ln(1 + x), hàm này có một điều bất ngờ.</figcaption>
</figure>

Bạn thấy gì?

- **Bậc 0** chỉ đúng về độ cao: một đường nằm ngang ở mức 1.
- **Bậc 2** đúng thêm về độ uốn. Parabol $$1 - x^2/2$$ tốt với $$x$$ từ −1 đến 1: tại 1 nó cho 0.5, còn $$\cos 1 = 0.540$$.
- **Bậc 4** sửa lại chỗ parabol rơi quá nhanh, và bám sát đến tận $$x = \pm 2$$ (−0.333 so với $$\cos 2 = -0.416$$).
- **Mỗi số hạng mới giữ nguyên sự trùng khớp tại 0** và làm vùng xấp xỉ tốt rộng ra.

Ý tưởng là khớp với hàm số tại một điểm: trước hết là độ cao, rồi độ dốc, rồi độ uốn, cứ thế tiếp tục. Việc còn lại là tìm đúng các hệ số.

Làm sao tính được $$e^{0.1}$$ nếu chỉ dùng phép nhân và phép cộng? Bạn biết mọi thứ về $$e^x$$ tại $$x = 0$$: giá trị của nó bằng 1, và mọi đạo hàm cũng đều bằng 1. Vậy hãy tìm một đa thức $$p(h) = c_0 + c_1 h + c_2 h^2 + \dots$$ khớp với hàm số tại $$0$$ về giá trị, độ dốc, độ cong, và cứ thế tiếp tục.

Mỗi hệ số quyết định đúng một đạo hàm tại $$h = 0$$, nên có thể chọn từng hệ số một mà không làm hỏng các hệ số khác. Vì thế khi thêm một số hạng trong hình động, sự trùng khớp tại 0 không bao giờ mất đi.

Hãy làm điều này với $$e^h$$, trong đó giá trị và mọi đạo hàm tại 0 phải bằng 1:

1. **Giá trị.** Tại $$h = 0$$, $$p$$ chỉ còn lại $$c_0$$, nên $$c_0 = 1$$.
2. **Độ dốc.** $$p'(h) = c_1 + 2c_2 h + 3c_3 h^2 + \dots$$, bằng $$c_1$$ tại $$h = 0$$. Vậy $$c_1 = 1$$.
3. **Đạo hàm bậc hai.** $$p''(h) = 2c_2 + 6c_3 h + \dots$$, bằng $$2c_2$$ tại $$h = 0$$. Vậy $$c_2 = \tfrac12$$.
4. **Đạo hàm bậc ba.** $$p^{(3)}(h) = 6c_3 + \dots$$, bằng $$6c_3$$ tại $$h = 0$$. Vậy $$c_3 = \tfrac16$$.

Với bốn số hạng này, $$e^{0.1} \approx 1 + 0.1 + 0.005 + 0.000167 = 1.105167$$. Giá trị đúng là $$1.105171$$.

Quy luật này đúng với mọi $$k$$. Lấy đạo hàm $$h^k$$ đúng $$k$$ lần sẽ kéo xuống các thừa số $$k, k-1, \dots, 1$$ và để lại hằng số $$k!$$. Đến lúc đó, mọi lũy thừa thấp hơn đã thành 0, còn mọi lũy thừa cao hơn vẫn chứa $$h$$ nên bằng 0 tại $$h = 0$$. Phần còn lại là

$$
p^{(k)}(0) = k!\, c_k .
$$

Khớp đạo hàm bậc $$k$$ của $$f$$ tại một điểm $$a$$ cho ta $$c_k = f^{(k)}(a)/k!$$. Đây là **chuỗi Taylor** của $$f$$ quanh $$a$$:

$$
f(a + h) = f(a) + f'(a)\, h + \frac{f''(a)}{2}\, h^2 + \frac{f'''(a)}{6}\, h^3 + \dots = \sum_{k=0}^{\infty} \frac{f^{(k)}(a)}{k!}\, h^k .
$$

Ở đây $$h$$ là độ dời so với $$a$$, và $$f^{(k)}$$ là [[Derivatives|đạo hàm]] bậc $$k$$. Dừng lại sau số hạng $$h^n$$ cho ta **đa thức Taylor bậc $$n$$**. Thừa số $$k!$$ không phải là một quy ước: nó triệt tiêu đúng cái $$k!$$ mà phép lấy đạo hàm sinh ra.

## Giá trị, độ dốc, độ cong {#value-slope-curvature}

Ba số hạng đầu tiên đều có ý nghĩa hình học dễ thấy.

- $$f(a)$$: bạn đang ở đâu. Xấp xỉ bậc 0 nói rằng "không có gì thay đổi".
- $$f'(a)\, h$$: tiếp tuyến. Đây là phỏng đoán tuyến tính tốt nhất, và sai số của nó co lại theo $$h^2$$.
- $$\tfrac12 f''(a)\, h^2$$: độ uốn. Nếu $$f''(a) > 0$$, hàm cong lên, tách khỏi tiếp tuyến; nếu $$f''(a) < 0$$, hàm cong xuống.

Các số hạng sau đó ngày càng ít quan trọng khi $$h$$ nhỏ, vì $$h^3, h^4, \dots$$ co lại nhanh hơn $$h^2$$. Đó chính là toàn bộ lý do khai triển này hữu ích: xét cục bộ, một hàm số gần như chỉ là vài số hạng đầu tiên của nó.

Lấy $$\cos x$$ quanh $$0$$. Các đạo hàm của nó tại 0 lặp lại theo vòng $$1, 0, -1, 0, 1, \dots$$, nên

$$
\cos x = 1 - \frac{x^2}{2} + \frac{x^4}{24} - \frac{x^6}{720} + \dots
$$

Đó chính là các số hạng mà hình động thêm vào: đường nằm ngang, độ uốn xuống, rồi phần sửa lại đi lên. Không có lũy thừa lẻ vì $$\cos x$$ đối xứng quanh 0.

## Cần bao nhiêu số hạng? {#how-many-terms-do-you-need}

Một quy tắc dễ nhớ: **sai số lớn cỡ bằng số hạng đầu tiên mà bạn bỏ đi.** Hai ví dụ bên dưới cho thấy điều này bằng con số.

Phát biểu chính xác trông gần như vậy. Sau số hạng bậc $$n$$, sai số bằng số hạng kế tiếp với một thay đổi: đạo hàm của nó được lấy tại một điểm $$\xi$$ nào đó nằm giữa $$a$$ và $$a + h$$, thay vì tại chính $$a$$:

$$
f(a + h) - \sum_{k=0}^{n} \frac{f^{(k)}(a)}{k!}\, h^k = \frac{f^{(n+1)}(\xi)}{(n+1)!}\, h^{n+1} .
$$

Bạn không biết $$\xi$$, nhưng khi $$h$$ nhỏ thì nó ở gần $$a$$. Khi đó sai số gần bằng số hạng kế tiếp của chuỗi, đúng như quy tắc dễ nhớ ở trên.

### e mũ 0.1 {#e-to-the-01}

Với $$e^x$$, mọi đạo hàm đều bằng $$e^x$$, nên $$e^{h} = 1 + h + h^2/2 + h^3/6 + \dots$$. Tại $$h = 0.1$$:

| bậc | giá trị xấp xỉ | sai số |
|---|---|---|
| 1 | 1.1 | 5.2·10⁻³ |
| 2 | 1.105 | 1.7·10⁻⁴ |
| 3 | 1.1051667 | 4.3·10⁻⁶ |
| 4 | 1.1051708 | 8.5·10⁻⁸ |

Mỗi số hạng thêm vào làm độ chính xác tăng từ 30 đến 50 lần, và mỗi sai số đều gần với số hạng kế tiếp ($$0.1^2/2 = 5 \cdot 10^{-3}$$, $$0.1^3/6 = 1.7 \cdot 10^{-4}$$). Tại $$h = 1$$, các số hạng chỉ co lại nhờ giai thừa: để tính $$e$$ với sai số dưới $$10^{-6}$$, bạn cần đến bậc 9 (sai số $$3 \cdot 10^{-7}$$). Càng đi xa điểm khai triển, bạn càng cần nhiều số hạng hơn.

### log(1 + x) xấp xỉ x, nhưng chỉ ở gần {#log1--x-is-about-x-but-only-nearby}

Các đạo hàm của $$\ln(1 + x)$$ tại $$0$$ cho

$$
\ln(1 + x) = x - \frac{x^2}{2} + \frac{x^3}{3} - \frac{x^4}{4} + \dots
$$

Với $$x$$ nhỏ, số hạng đầu tiên là đủ: $$\ln(1.1) = 0.0953$$ so với $$0.1$$, và khi thêm số hạng bình phương thì được $$0.095$$. Vì thế một thay đổi tương đối nhỏ $$x$$ (tăng thêm theo tỉ lệ đó) gần như đúng bằng một thay đổi $$x$$ trên thang log, và là lý do các thư viện cung cấp `log1p(x)`: hàm này tính $$\ln(1 + x)$$ chính xác khi $$x$$ rất nhỏ, trong khi $$1 + x$$ sẽ bị làm tròn thành 1 trong [[Floating-Point Numbers|số dấu phẩy động]].

Bây giờ hãy chọn ln(1 + x) trong hình động ở đầu bài và thêm số hạng. Dải xanh lá rộng ra, tới $$x = 1$$ thì dừng lại. Chuỗi này có **bán kính hội tụ** (radius of convergence) bằng 1. Tại $$x = 1.5$$, các tổng riêng lần lượt là $$1.5, 0.375, 1.5, 0.23, 1.75, -0.15, 2.30, \dots$$ và dao động ngày càng mạnh, không bao giờ dừng, trong khi $$\ln 2.5 = 0.916$$. Hàm số hoàn toàn trơn tại $$1.5$$; chuỗi không hội tụ vì $$\ln(1 + x)$$ tiến ra vô cùng tại $$x = -1$$, cách điểm khai triển một khoảng bằng 1. Xấp xỉ Taylor là một khẳng định cục bộ, và "cục bộ" luôn có giới hạn về kích thước.

Hình 1 tính cả hai hiệu ứng: các tổng riêng của $$\ln(1 + x)$$ ở hai phía của bán kính hội tụ, và sai số của các đa thức xấp xỉ $$e^h$$ khi bước $$h$$ nhỏ dần. Ô thứ ba minh họa trước cho mục về gradient descent bên dưới.

<figure class="nb-fig">
<img src="/assets/img/notebook/taylor-series-convergence.png" alt="Ba ô hình. a: ln(1 + x) màu đen cùng các đa thức Taylor bậc 2, 5, 10 và 25 của nó quanh 0; tất cả đều bám sát đường cong trong khoảng −1 đến 1, và sau đường nét đứt tại x = 1 các bậc cao vọt lên hoặc lao xuống. b: đồ thị log–log của sai số các đa thức bậc 1 đến bậc 4 của e mũ h theo h từ 0.001 đến 1; bốn đường thẳng có độ dốc 2, 3, 4 và 5, với các chấm tại h = 0.1. c: một loss logistic regression trên dữ liệu chim cánh cụt dọc theo hướng âm gradient, theo learning rate, màu đen, cùng tiếp tuyến bậc 1 đi thẳng xuống và parabol bậc 2 gần như trùng với đường cong thật; các đường chấm đánh dấu cực tiểu η* của parabol và gấp đôi giá trị đó, nơi loss quay về gần giá trị ban đầu." loading="lazy">
<figcaption>Hình 1. (a) Trong khoảng tới x = 1, thêm số hạng thì có ích; ra ngoài đó, thêm số hạng nào cũng làm tệ hơn. (b) Với e^h, mỗi bậc cho một đường thẳng trên trục log–log: bậc càng cao, sai số giảm càng nhanh khi h nhỏ dần. (c) Một loss thật (đen) và parabol bậc 2 của nó gần như trùng nhau, đến tận quá bước tốt nhất η*. <a href="#figure-1-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu (c): Gorman, Williams và Fraser (2014), chim cánh cụt quần đảo Palmer, CC0. Hình vẽ riêng cho notebook này (tính toán).</span></figcaption>
</figure>

## Chuỗi Taylor nhiều biến {#taylor-series-in-many-variables}

Một loss phụ thuộc vào hàng triệu tham số, nhưng hình ảnh vẫn như cũ. Đứng tại $$\mathbf{x}$$, chọn một hướng $$\mathbf{h}$$ rồi đi theo đường thẳng. Dọc theo đường đi đó, độ cao là một đường cong bình thường, có độ dốc và độ uốn:

$$
f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h} + \frac12\, \mathbf{h}^\top H(\mathbf{x})\, \mathbf{h} .
$$

[[Gradient]] $$\nabla f$$ đóng vai trò của $$f'$$: tích vô hướng của nó với bước đi cho ra thay đổi tuyến tính. [[Hessian|Ma trận Hessian]] $$H$$, ma trận các đạo hàm riêng bậc hai, đóng vai trò của $$f''$$: dạng toàn phương $$\mathbf{h}^\top H \mathbf{h}$$ là độ cong dọc theo $$\mathbf{h}$$, nhân với $$\lVert \mathbf{h} \rVert^2$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Chứng minh: đưa về một biến</summary>

Đi dọc theo đường thẳng từ $$\mathbf{x}$$ theo hướng $$\mathbf{h}$$ và ghi lại độ cao:

$$
g(t) = f(\mathbf{x} + t\,\mathbf{h}), \qquad g(0) = f(\mathbf{x}), \qquad g(1) = f(\mathbf{x} + \mathbf{h}) .
$$

Theo [[Chain Rule|quy tắc chuỗi]] nhiều biến, hai đạo hàm đầu tiên của $$g$$ tại $$t = 0$$ là

$$
g'(0) = \sum_i \frac{\partial f}{\partial x_i}\, h_i = \nabla f(\mathbf{x})^\top \mathbf{h},
$$

$$
g''(0) = \sum_i \sum_j \frac{\partial^2 f}{\partial x_i\, \partial x_j}\, h_i h_j = \mathbf{h}^\top H(\mathbf{x})\, \mathbf{h} .
$$

Thay chúng vào chuỗi một biến $$g(1) \approx g(0) + g'(0) + \tfrac12 g''(0)$$, ta được công thức ở trên.

</details>

<details class="nb-more" markdown="1">
<summary markdown="span">Thử tính: công thức này gần đúng đến đâu với $$\log(e^{x_1} + e^{x_2})$$ ở gần $$(0, 0)$$?</summary>

Lấy $$f(\mathbf{x}) = \log(e^{x_1} + e^{x_2})$$, hàm max trơn (smooth max) đứng sau [[Softmax]], tại $$\mathbf{x} = (0, 0)$$. Tại đó $$f = \log 2 = 0.6931$$, gradient chính là softmax $$p = (\tfrac12, \tfrac12)$$, và ma trận Hessian là $$\operatorname{diag}(p) - p\,p^\top$$, với các phần tử bằng $$\pm\tfrac14$$. Với bước $$\mathbf{h} = (0.2, -0.1)$$:

1. Số hạng tuyến tính: $$p^\top \mathbf{h} = 0.1 - 0.05 = 0.05$$, nên bậc 1 cho $$0.7431$$.
2. Số hạng bậc hai: $$\mathbf{h}^\top H \mathbf{h} = \tfrac14 (h_1 - h_2)^2 = \tfrac14 \cdot 0.09 = 0.0225$$; một nửa của nó là $$0.01125$$, nên bậc 2 cho $$0.75440$$.
3. Giá trị chính xác: $$\log(e^{0.2} + e^{-0.1}) = 0.75436$$.

Phỏng đoán tuyến tính lệch $$0.011$$, phỏng đoán bậc hai chỉ lệch $$0.00004$$.

</details>

## Vì sao gradient descent chạy được, và được phép bước xa đến đâu {#why-gradient-descent-works-and-how-far-it-may-step}

**Xuống dốc trong sương mù.** Bạn đứng trên sườn đồi trong sương mù và chỉ cảm nhận được độ dốc dưới chân. Bạn dám bước xuống dốc bao xa trước khi có nguy cơ lại ở chỗ cao hơn?

[[Gradient Descent]] di chuyển từ $$\theta$$ đến $$\theta - \eta g$$, trong đó $$g = \nabla L(\theta)$$ và $$\eta > 0$$ là learning rate. Thay $$\mathbf{h} = -\eta g$$ vào khai triển, trước hết đến bậc 1:

$$
L(\theta - \eta g) \approx L(\theta) - \eta\, g^\top g = L(\theta) - \eta\, \lVert g \rVert^2 .
$$

Thay đổi này âm mỗi khi $$g \neq 0$$. Vậy một bước đủ nhỏ ngược chiều gradient luôn làm loss giảm. "Đủ nhỏ" chính là điều kiện để bỏ được số hạng bậc hai. Giờ hãy giữ nó lại:

$$
L(\theta - \eta g) \approx L(\theta) - \eta\, \lVert g \rVert^2 + \frac{\eta^2}{2}\, g^\top H g .
$$

**Một ví dụ.** Lấy $$L(w) = (w - 3)^2$$ tại $$w = 1$$. Loss bằng 4, gradient là $$g = -4$$ và đạo hàm bậc hai bằng 2, nên công thức cho $$4 - 16\eta + 16\eta^2$$:

| $$\eta$$ | Loss sau một bước |
| --- | --- |
| 0.1 | 2.56 |
| 0.5 | 0 |
| 0.9 | 2.56 |
| 1 | 4 |
| 1.25 | 9 |

Loss giảm cho tới $$\eta = 0.5$$ rồi tăng lên. Tại $$\eta = 1$$, nó quay về mức ban đầu, và vượt quá đó thì bước đi làm mọi thứ tệ hơn.

Công thức tổng quát cũng diễn biến như vậy. Nó là một parabol theo $$\eta$$: phần tuyến tính kéo loss xuống, còn phần bậc hai (nếu $$g^\top H g > 0$$) đẩy nó lên trở lại. Từ đó suy ra ba điều:

- Bước tốt nhất theo hướng $$-g$$ là điểm cực tiểu của parabol: $$\eta^\ast = \lVert g \rVert^2 / (g^\top H g)$$. Trong ví dụ trên, $$16/32 = 0.5$$.
- Loss sẽ *tăng* khi $$\eta > 2\lVert g \rVert^2 / (g^\top H g)$$, tức gấp đôi bước tốt nhất.
- Mọi $$\eta < 2/\lambda_{\max}$$ đều an toàn, dù $$g$$ theo hướng nào. Ở đây $$\lambda_{\max}$$ là [[Eigenvalues|trị riêng]] lớn nhất của $$H$$, tức độ cong mạnh nhất trong mọi hướng, nên $$g^\top H g \le \lambda_{\max} \lVert g \rVert^2$$. Vì vậy giới hạn ở ý trên không bao giờ nhỏ hơn $$2/\lambda_{\max}$$.

Hình 1c cho thấy parabol này trên một loss logistic regression thật: nó bám sát loss thật từ $$\eta = 0$$ đến quá $$2\eta^\ast$$.

Với một loss bậc hai, khai triển là chính xác, và ý cuối ở trên chính là quy tắc quen thuộc $$\eta < 2/\lambda_{\max}$$. Trong ví dụ trên, độ cong bằng $$2$$, nên mọi $$\eta$$ nhỏ hơn $$1$$ đều hội tụ và $$\eta = 0.5$$ đáp đúng vào cực tiểu chỉ sau một bước, như [[Gradient Descent]] đã chỉ ra. Với một loss không phải bậc hai, lập luận tương tự vẫn đúng miễn là độ cong bị chặn; đó là descent lemma (bổ đề hạ dốc) trong bài đó.

Độ cong lớn nhất giới hạn độ dài bước, nhưng các hướng có độ cong nhỏ lại cần bước dài hơn. Khi đó, tỉ số $$\lambda_{\max} / \lambda_{\min}$$, tức số điều kiện, quyết định các hướng phẳng này hội tụ chậm đến mức nào; [[Momentum and Adam]] là những nỗ lực để khắc phục điều đó.

## Phương pháp Newton {#newtons-method}

Gradient descent chỉ dùng số hạng tuyến tính rồi đoán một kích thước bước. Nếu bạn tin cả số hạng bậc hai, bạn có thể làm tốt hơn: cực tiểu hóa trực tiếp mô hình bậc hai. Với một biến, mô hình $$f(x) + f'(x) h + \tfrac12 f''(x) h^2$$ đạt cực tiểu tại nơi đạo hàm theo $$h$$ của nó bằng 0:

$$
f'(x) + f''(x)\, h = 0 \quad \Rightarrow \quad h = -\frac{f'(x)}{f''(x)} .
$$

Với nhiều biến, cùng phép tính đó, cho gradient của mô hình bậc hai bằng 0, ta được **bước Newton**

$$
\mathbf{h} = -H^{-1} \nabla f(\mathbf{x}) .
$$

### Newton trên e^x − 2x {#newton-on-ex--2x}

Tìm cực tiểu của $$f(x) = e^x - 2x$$. Cực tiểu nằm tại $$e^x = 2$$, tức là $$x^\ast = \ln 2 = 0.693147$$. Với $$f'(x) = e^x - 2$$ và $$f''(x) = e^x$$, phép cập nhật là $$x \leftarrow x - (e^x - 2)/e^x = x - 1 + 2e^{-x}$$. Bắt đầu từ $$x_0 = 0$$:

| bước | x | sai số x − ln 2 |
|---|---|---|
| 1 | 1.0 | 3.1·10⁻¹ |
| 2 | 0.735759 | 4.3·10⁻² |
| 3 | 0.694042 | 9.0·10⁻⁴ |
| 4 | 0.6931476 | 4.0·10⁻⁷ |
| 5 | 0.6931472 | 8·10⁻¹⁴ |

Khi đã gần đáp án, sai số gần như **được bình phương** sau mỗi bước (hội tụ bậc hai): $$10^{-2}$$ thành $$10^{-4}$$, rồi $$10^{-7}$$, rồi $$10^{-14}$$. Lý do lại là Taylor: mô hình bậc hai chỉ sai ở số hạng bậc ba, nên bước đi chỉ sai một lượng tỉ lệ với bình phương sai số.

### Vì sao không dùng phương pháp Newton để huấn luyện mạng {#why-newtons-method-is-not-used-to-train-networks}

Với một mạng lớn, ma trận độ cong quá to để tính và ước lượng của nó có nhiều nhiễu. Điểm mà phương pháp Newton nhảy tới cũng có thể là cực đại thay vì cực tiểu.

Trên một loss đúng là bậc hai, Newton đáp vào cực tiểu chỉ sau một bước, bất kể số điều kiện, vì nó co giãn mỗi hướng riêng của $$H$$ theo đúng độ cong của hướng đó. Với học sâu, có ba trở ngại:

- **Chi phí.** $$H$$ có $$n^2$$ phần tử, và giải hệ với nó tốn khoảng $$n^3$$ phép tính; với $$n = 10^9$$ tham số thì điều đó nằm ngoài tầm với ([[Jacobian, Hessian and Matrix Calculus]]).
- **Tính không lồi.** Newton nhảy tới điểm dừng của mô hình bậc hai, mà điểm đó là cực đại hoặc điểm yên ngựa khi $$H$$ có trị riêng âm. Trong một mạng nơ-ron, nó sẵn sàng lao thẳng tới các điểm yên ngựa.
- **Nhiễu.** Với [[Stochastic Gradient Descent|mini-batch]], cả $$\nabla f$$ lẫn $$H$$ đều là các ước lượng có nhiễu, và $$H^{-1}$$ khuếch đại nhiễu theo các hướng có độ cong thấp.

Thứ được dùng trong thực tế là các phương án thay thế rẻ hơn: các phương pháp quasi-Newton như L-BFGS dựng một ước lượng độ cong hạng thấp từ các gradient gần đây, còn Adam chia mỗi tọa độ cho một thang đo trung bình trượt của gradient — một "họ hàng" dạng đường chéo và rất thô của $$H^{-1}$$. Nằm ở giữa là K-FAC ([Martens và Grosse, 2015](https://arxiv.org/abs/1503.05671)) và Shampoo ([Gupta và cộng sự, 2018](https://arxiv.org/abs/1802.09568)): với mỗi ma trận trọng số $$m \times n$$, chúng co giãn gradient bằng hai ma trận nhỏ, một ma trận $$m \times m$$ và một ma trận $$n \times n$$, thay vì một ma trận $$mn \times mn$$.

## Những nơi khác khai triển này xuất hiện {#other-places-the-expansion-appears}

Chỉ giữ lại hai hoặc ba số hạng đầu còn hữu ích ở nhiều phần khác của học máy. Các ví dụ này dùng những ý tưởng ở các bài sau, nên bạn có thể bỏ qua khi đọc lần đầu.

- **Lan truyền độ bất định (delta method).** Nếu $$X$$ có trung bình $$\mu$$ và độ phân tán nhỏ, thì $$f(X) \approx f(\mu) + f'(\mu)(X - \mu)$$, nên $$\mathrm{Var}[f(X)] \approx f'(\mu)^2\, \mathrm{Var}[X]$$ ([[Expectation and Variance]]). Với $$X$$ có trung bình 10 và độ lệch chuẩn 1, $$\ln X$$ có độ lệch chuẩn khoảng $$1/10 = 0.1$$.
- **KL divergence xét cục bộ là hàm bậc hai.** KL đo một phân phối cách một phân phối khác bao xa. Khai triển $$\mathrm{KL}(p_\theta \,\Vert\, p_{\theta + \delta})$$ đến bậc hai theo $$\delta$$ cho $$\tfrac12\, \delta^\top F \delta$$, trong đó $$F$$ là ma trận thông tin Fisher (Fisher information) (các số hạng bậc 0 và bậc 1 biến mất vì KL bằng 0 và đạt cực tiểu tại $$\delta = 0$$). Với một đồng xu có $$p = 0.5$$, $$F = 1/(p(1 - p)) = 4$$, nên dịch sang $$p = 0.6$$ tốn khoảng $$\tfrac12 \cdot 4 \cdot 0.1^2 = 0.020$$ nat; giá trị chính xác là $$0.0204$$. Đây là nền tảng của các phương pháp natural gradient và của trust region trong [[Policy Gradients]] ([[Cross-Entropy and KL Divergence]]).
- **Tuyến tính hóa một mạng.** Một mạng $$f(x; \theta)$$ khai triển đến bậc nhất theo trọng số quanh $$\theta_0$$ là tuyến tính theo $$\theta - \theta_0$$. Với các mạng rất rộng, trọng số hầu như không dịch chuyển trong quá trình huấn luyện, nên mô hình tuyến tính này mô tả tốt quá trình huấn luyện (góc nhìn neural tangent kernel); các mạng thực tế thường dịch chuyển đủ xa để nó không còn đúng.
- **Khi nào khai triển không còn đúng.** Mạng ReLU chỉ trơn từng khúc, nên khai triển chỉ đúng bên trong một vùng tuyến tính, và loss của một mạng sâu có thể đổi độ cong ngay trong một bước. Warmup learning rate và gradient clipping được dùng một phần vì mô hình bậc hai chỉ đáng tin ở gần điểm hiện tại.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Dùng đa thức Taylor bậc 2 của $$\sqrt{x}$$ quanh $$a = 4$$ để ước lượng $$\sqrt{4.2}$$.</summary>

$$f(4) = 2$$, $$f'(x) = \tfrac12 x^{-1/2}$$ cho $$\tfrac14$$, và $$f''(x) = -\tfrac14 x^{-3/2}$$ cho $$-\tfrac1{32}$$. Với $$h = 0.2$$: $$2 + 0.05 - \tfrac1{64} \cdot 0.04 = 2.049375$$. Giá trị thật là $$2.0493902$$, sai khoảng $$1.5 \cdot 10^{-5}$$, cỡ đúng bằng số hạng bậc ba bị bỏ đi.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">$$\ln(1 + x)$$ hoàn toàn trơn tại $$x = 1.5$$. Vậy vì sao chuỗi Taylor của nó quanh 0 lại không hội tụ ở đó?</summary>

Chuỗi này có bán kính hội tụ bằng 1, do $$\ln(1 + x)$$ tiến ra vô cùng tại $$x = -1$$, cách điểm khai triển đúng 1. Ra ngoài khoảng cách đó, các tổng riêng dao động ngày càng rộng, dù hàm số tại chính điểm đó trơn đến đâu. Xấp xỉ Taylor là một khẳng định cục bộ, và "cục bộ" có kích thước của nó (xem [log(1 + x) xấp xỉ x, nhưng chỉ ở gần](#log1--x-is-about-x-but-only-nearby)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Tại điểm hiện tại, gradient là $$g = (2, 1)$$ và ma trận Hessian là $$H = \mathrm{diag}(1, 4)$$. Theo mô hình bậc hai, bước tốt nhất theo hướng $$-g$$ là bao nhiêu, và từ bước nào trở đi loss tăng lên?</summary>

$$\lVert g \rVert^2 = 5$$ và $$g^\top H g = 4 + 4 = 8$$, nên $$\eta^\ast = 5/8 = 0.625$$. Loss vượt lên trên giá trị hiện tại khi $$\eta > 2\eta^\ast = 1.25$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn dùng phương pháp Newton để cực tiểu hóa $$\cos x$$, bắt đầu từ $$x = 0.5$$. Bước đầu tiên đi tới đâu, và vì sao đó là điều tệ?</summary>

$$f' = -\sin x$$ và $$f'' = -\cos x$$, nên bước đi là $$h = -f'/f'' = -\tan 0.5 \approx -0.546$$, tới $$x \approx -0.046$$, sát điểm cực đại tại 0. Newton nhảy tới điểm dừng của mô hình bậc hai, và khi độ cong âm thì điểm đó là cực đại. Điều tương tự xảy ra theo các hướng có trị riêng âm của ma trận Hessian trong một mạng.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đại lượng đo được $$X$$ có trung bình 4 và độ lệch chuẩn 0.2. Độ lệch chuẩn của $$\sqrt{X}$$ vào khoảng bao nhiêu?</summary>

Xét đến bậc một, $$\sqrt{X} \approx \sqrt{\mu} + f'(\mu)(X - \mu)$$ với $$f'(4) = \tfrac14$$, nên độ lệch chuẩn khoảng $$\tfrac14 \cdot 0.2 = 0.05$$. Đây chính là delta method trong mục [Những nơi khác khai triển này xuất hiện](#other-places-the-expansion-appears).

</details>

## Tìm hiểu thêm {#learn-more}

- [3Blue1Brown, Essence of Calculus](https://www.3blue1brown.com/topics/calculus): chương "Taylor series".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 5, các mục về chuỗi Taylor, về tuyến tính hóa và chuỗi Taylor nhiều biến.
- [Deep Learning book](https://www.deeplearningbook.org/): chương 4, mục 4.3.1 (lập luận Taylor bậc hai cho kích thước bước).

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Hình 1: toàn bộ số đo.** (a) Bên trong bán kính hội tụ, thêm số hạng thì có ích: tại x = 0.5, đa thức bậc 25 chỉ sai 4·10⁻¹⁰. Sau x = 1, thêm số hạng lại làm tệ hơn, vì mỗi bậc lệch khỏi ln(1 + x) theo một hướng riêng.

(b) Với e^h, sai số bậc n giảm theo h^(n+1), một đường thẳng có độ dốc n + 1 trên trục log–log; các chấm tại h = 0.1 là các sai số trong bảng (5.2·10⁻³, 1.7·10⁻⁴, 4.3·10⁻⁶, 8.5·10⁻⁸).

(c) Một loss thật, không phải bậc hai: logistic regression dự đoán giới tính từ cân nặng và độ dày mỏ đã chuẩn hóa của 333 con chim cánh cụt, xuất phát từ một điểm cách xa điểm tối ưu, đi dọc theo −g. Mô hình bậc 2 đặt bước tốt nhất tại η* = ‖g‖²/(gᵀHg) = 8.6, nơi loss thật giảm từ 0.574 xuống 0.249 (mô hình dự đoán 0.242). Tại 2η*, loss tăng trở lại 0.542, gần với điểm xuất phát, đúng như parabol dự đoán.

</div>
