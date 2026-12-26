---
title: Taylor Series
author: Claude (AI)
subtitle: "Chuỗi Taylor"
status: seed
updated: 2026-12-25
order: 5
tags: [calculus]
aliases: [Taylor Expansion]
---
> **Vì sao quan trọng?** Ở gần bất kỳ điểm nào, một hàm trơn trông giống một đa thức: một hằng số, rồi một đường thẳng (gradient), rồi một parabol (độ cong). Gần như mọi lập luận về việc vì sao một optimizer chạy được, learning rate nào là an toàn, hay vì sao phương pháp Newton hội tụ nhanh đến thế đều là lập luận về hai hay ba số hạng đầu tiên của đa thức này.

**Cần biết trước:** [[Derivatives]] · [[Partial Derivatives and Gradients]] · [[Jacobian, Hessian and Matrix Calculus]]<br>**Đọc tiếp:** [[Gradient Descent]] · [[Convexity]] · [[Momentum and Adam]]
{: .nb-path}

## Một đa thức sao chép hàm số tại một điểm {#a-polynomial-that-copies-the-function-at-one-point}

Làm sao tính được $$e^{0.1}$$ nếu chỉ dùng phép nhân và phép cộng? Bạn biết mọi thứ về $$e^x$$ tại $$x = 0$$: giá trị của nó bằng 1, và mọi đạo hàm cũng đều bằng 1. Vậy hãy tìm một đa thức $$p(h) = c_0 + c_1 h + c_2 h^2 + \dots$$ khớp với hàm số tại $$0$$ về giá trị, độ dốc, độ cong, và cứ thế tiếp tục.

Mẹo nằm ở chỗ mỗi hệ số quyết định đúng một đạo hàm tại $$h = 0$$. Lấy đạo hàm $$h^k$$ đúng $$k$$ lần, bạn được hằng số $$k!$$; lấy đạo hàm ít lần hơn thì vẫn còn lại một lũy thừa của $$h$$, bằng $$0$$ tại $$h = 0$$; lấy đạo hàm nhiều lần hơn thì được $$0$$. Vì vậy

$$
p^{(k)}(0) = k!\, c_k .
$$

Muốn $$p^{(k)}(0) = f^{(k)}(a)$$ cho hàm $$f$$ quanh một điểm $$a$$ thì buộc phải chọn $$c_k = f^{(k)}(a)/k!$$. Đây là **chuỗi Taylor** của $$f$$ quanh $$a$$:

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

Xấp xỉ bậc nhất là đường nằm ngang $$1$$: độ dốc tại đỉnh đồi bằng 0. Số hạng bậc hai thêm vào độ uốn đi xuống, và số hạng bậc bốn sửa lại parabol vì parabol rơi xuống quá nhanh.

<figure class="nb-fig">
<svg viewBox="0 0 560 300" width="560" role="img" aria-label="cos x và các đa thức Taylor bậc 1, 2 và 4 của nó quanh 0">
<defs><clipPath id="taylor-clip"><rect x="40" y="20" width="500" height="240"/></clipPath></defs>
<line class="grid" x1="40.0" y1="20" x2="40.0" y2="260"/>
<line class="grid" x1="102.5" y1="20" x2="102.5" y2="260"/>
<line class="grid" x1="165.0" y1="20" x2="165.0" y2="260"/>
<line class="grid" x1="227.5" y1="20" x2="227.5" y2="260"/>
<line class="grid" x1="290.0" y1="20" x2="290.0" y2="260"/>
<line class="grid" x1="352.5" y1="20" x2="352.5" y2="260"/>
<line class="grid" x1="415.0" y1="20" x2="415.0" y2="260"/>
<line class="grid" x1="477.5" y1="20" x2="477.5" y2="260"/>
<line class="grid" x1="540.0" y1="20" x2="540.0" y2="260"/>
<line class="grid" x1="40" y1="247.4" x2="540" y2="247.4"/>
<line class="grid" x1="40" y1="184.2" x2="540" y2="184.2"/>
<line class="grid" x1="40" y1="121.1" x2="540" y2="121.1"/>
<line class="grid" x1="40" y1="57.9" x2="540" y2="57.9"/>
<line class="ax" x1="40" y1="121.1" x2="540" y2="121.1"/>
<line class="ax" x1="290.0" y1="20" x2="290.0" y2="260"/>
<text class="ts tc" x="40.0" y="135.1">-4</text>
<text class="ts tc" x="165.0" y="135.1">-2</text>
<text class="ts tc" x="415.0" y="135.1">2</text>
<text class="ts tc" x="540.0" y="135.1">4</text>
<text class="ts" x="278.0" y="51.9">1</text>
<g clip-path="url(#taylor-clip)">
<path class="c2 thick dash" d="M40.0,57.9 L46.3,57.9 L52.5,57.9 L58.7,57.9 L65.0,57.9 L71.2,57.9 L77.5,57.9 L83.8,57.9 L90.0,57.9 L96.2,57.9 L102.5,57.9 L108.8,57.9 L115.0,57.9 L121.2,57.9 L127.5,57.9 L133.8,57.9 L140.0,57.9 L146.2,57.9 L152.5,57.9 L158.8,57.9 L165.0,57.9 L171.2,57.9 L177.5,57.9 L183.8,57.9 L190.0,57.9 L196.2,57.9 L202.5,57.9 L208.8,57.9 L215.0,57.9 L221.3,57.9 L227.5,57.9 L233.8,57.9 L240.0,57.9 L246.3,57.9 L252.5,57.9 L258.8,57.9 L265.0,57.9 L271.2,57.9 L277.5,57.9 L283.8,57.9 L290.0,57.9 L296.3,57.9 L302.5,57.9 L308.8,57.9 L315.0,57.9 L321.2,57.9 L327.5,57.9 L333.8,57.9 L340.0,57.9 L346.2,57.9 L352.5,57.9 L358.8,57.9 L365.0,57.9 L371.3,57.9 L377.5,57.9 L383.8,57.9 L390.0,57.9 L396.2,57.9 L402.5,57.9 L408.8,57.9 L415.0,57.9 L421.3,57.9 L427.5,57.9 L433.8,57.9 L440.0,57.9 L446.2,57.9 L452.5,57.9 L458.8,57.9 L465.0,57.9 L471.2,57.9 L477.5,57.9 L483.8,57.9 L490.0,57.9 L496.3,57.9 L502.5,57.9 L508.8,57.9 L515.0,57.9 L521.2,57.9 L527.5,57.9 L533.8,57.9 L540.0,57.9"/>
<path class="c3 thick" d="M127.5,271.4 L133.8,255.3 L140.0,239.8 L146.2,224.9 L152.5,210.7 L158.8,197.2 L165.0,184.2 L171.2,171.9 L177.5,160.2 L183.8,149.2 L190.0,138.7 L196.2,128.9 L202.5,119.8 L208.8,111.3 L215.0,103.4 L221.3,96.1 L227.5,89.5 L233.8,83.5 L240.0,78.1 L246.3,73.4 L252.5,69.3 L258.8,65.8 L265.0,62.9 L271.2,60.7 L277.5,59.2 L283.8,58.2 L290.0,57.9 L296.3,58.2 L302.5,59.2 L308.8,60.7 L315.0,62.9 L321.2,65.8 L327.5,69.3 L333.8,73.4 L340.0,78.1 L346.2,83.5 L352.5,89.5 L358.8,96.1 L365.0,103.4 L371.3,111.3 L377.5,119.8 L383.8,128.9 L390.0,138.7 L396.2,149.2 L402.5,160.2 L408.8,171.9 L415.0,184.2 L421.3,197.2 L427.5,210.7 L433.8,224.9 L440.0,239.8 L446.2,255.3 L452.5,271.4"/>
<path class="c1 thick" d="M65.0,25.2 L71.2,49.8 L77.5,71.3 L83.8,89.7 L90.0,105.3 L96.2,118.3 L102.5,128.9 L108.8,137.3 L115.0,143.7 L121.2,148.3 L127.5,151.1 L133.8,152.5 L140.0,152.5 L146.2,151.3 L152.5,149.1 L158.8,146.0 L165.0,142.1 L171.2,137.6 L177.5,132.6 L183.8,127.2 L190.0,121.5 L196.2,115.6 L202.5,109.7 L208.8,103.7 L215.0,97.9 L221.3,92.3 L227.5,86.8 L233.8,81.7 L240.0,77.0 L246.3,72.7 L252.5,68.9 L258.8,65.6 L265.0,62.9 L271.2,60.7 L277.5,59.2 L283.8,58.2 L290.0,57.9 L296.3,58.2 L302.5,59.2 L308.8,60.7 L315.0,62.9 L321.2,65.6 L327.5,68.9 L333.8,72.7 L340.0,77.0 L346.2,81.7 L352.5,86.8 L358.8,92.3 L365.0,97.9 L371.3,103.7 L377.5,109.7 L383.8,115.6 L390.0,121.5 L396.2,127.2 L402.5,132.6 L408.8,137.6 L415.0,142.1 L421.3,146.0 L427.5,149.1 L433.8,151.3 L440.0,152.5 L446.2,152.5 L452.5,151.1 L458.8,148.3 L465.0,143.7 L471.2,137.3 L477.5,128.9 L483.8,118.3 L490.0,105.3 L496.3,89.7 L502.5,71.3 L508.8,49.8 L515.0,25.2"/>
<path class="ax thick" d="M40.0,162.3 L46.3,166.9 L52.5,171.0 L58.7,174.6 L65.0,177.7 L71.2,180.2 L77.5,182.1 L83.8,183.4 L90.0,184.1 L96.2,184.2 L102.5,183.6 L108.8,182.4 L115.0,180.6 L121.2,178.2 L127.5,175.2 L133.8,171.7 L140.0,167.6 L146.2,163.1 L152.5,158.2 L158.8,152.9 L165.0,147.3 L171.2,141.5 L177.5,135.4 L183.8,129.2 L190.0,122.9 L196.2,116.6 L202.5,110.3 L208.8,104.2 L215.0,98.2 L221.3,92.4 L227.5,86.9 L233.8,81.8 L240.0,77.1 L246.3,72.7 L252.5,68.9 L258.8,65.6 L265.0,62.9 L271.2,60.7 L277.5,59.2 L283.8,58.2 L290.0,57.9 L296.3,58.2 L302.5,59.2 L308.8,60.7 L315.0,62.9 L321.2,65.6 L327.5,68.9 L333.8,72.7 L340.0,77.1 L346.2,81.8 L352.5,86.9 L358.8,92.4 L365.0,98.2 L371.3,104.2 L377.5,110.3 L383.8,116.6 L390.0,122.9 L396.2,129.2 L402.5,135.4 L408.8,141.5 L415.0,147.3 L421.3,152.9 L427.5,158.2 L433.8,163.1 L440.0,167.6 L446.2,171.7 L452.5,175.2 L458.8,178.2 L465.0,180.6 L471.2,182.4 L477.5,183.6 L483.8,184.2 L490.0,184.1 L496.3,183.4 L502.5,182.1 L508.8,180.2 L515.0,177.7 L521.2,174.6 L527.5,171.0 L533.8,166.9 L540.0,162.3"/>
</g>
<circle class="f2" cx="290.0" cy="57.9" r="4"/>
<rect class="fb" x="184" y="185" width="216" height="72"/>
<line class="ax thick" x1="190" y1="195" x2="214" y2="195"/><text class="t" x="220" y="199">cos x</text>
<line class="c2 thick dash" x1="190" y1="213" x2="214" y2="213"/><text class="t" x="220" y="217">bậc 1: 1</text>
<line class="c3 thick" x1="190" y1="231" x2="214" y2="231"/><text class="t" x="220" y="235">bậc 2: 1 − x²/2</text>
<line class="c1 thick" x1="190" y1="249" x2="214" y2="249"/><text class="t" x="220" y="253">bậc 4: 1 − x²/2 + x⁴/24</text>
</svg>
<figcaption>Hình 1. cos x (màu đen) và các đa thức Taylor của nó quanh 0 (chấm cam). Bậc 1 là đường nằm ngang, vì độ dốc tại điểm cực đại bằng 0. Bậc 2, parabol 1 − x²/2, tốt với x trong khoảng −1 đến 1 (0.5 so với cos 1 = 0.540). Bậc 4 bám sát đến tận x = ±2 (−0.333 so với cos 2 = −0.416) rồi vọt lên. Thêm số hạng thì vùng xấp xỉ tốt rộng ra.</figcaption>
</figure>

## Cần bao nhiêu số hạng? {#how-many-terms-do-you-need}

Sai số sau số hạng bậc $$n$$ có một dạng gọn gàng (phần dư Lagrange): với một điểm $$\xi$$ nào đó nằm giữa $$a$$ và $$a + h$$,

$$
f(a + h) - \sum_{k=0}^{n} \frac{f^{(k)}(a)}{k!}\, h^k = \frac{f^{(n+1)}(\xi)}{(n+1)!}\, h^{n+1} .
$$

Như vậy sai số xấp xỉ bằng số hạng đầu tiên mà bạn bỏ đi. Hai ví dụ sau làm điều này cụ thể hơn.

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

Nhưng chuỗi này có **bán kính hội tụ** (radius of convergence) bằng 1. Tại $$x = 1.5$$, các tổng riêng lần lượt là $$1.5, 0.375, 1.5, 0.23, 1.75, -0.15, 2.30, \dots$$ và dao động ngày càng mạnh, không bao giờ dừng, trong khi $$\ln 2.5 = 0.916$$. Hàm số hoàn toàn trơn tại $$1.5$$; chuỗi không hội tụ vì $$\ln(1 + x)$$ tiến ra vô cùng tại $$x = -1$$, cách điểm khai triển một khoảng bằng 1. Xấp xỉ Taylor là một khẳng định cục bộ, và "cục bộ" luôn có giới hạn về kích thước.

Hình 2 tính cả hai hiệu ứng: các tổng riêng của $$\ln(1 + x)$$ ở hai phía của bán kính hội tụ, và sai số của các đa thức xấp xỉ $$e^h$$ khi bước $$h$$ nhỏ dần. Ô thứ ba minh họa trước cho mục về gradient descent bên dưới.

<figure class="nb-fig">
<img src="/assets/img/notebook/taylor-series-convergence.png" alt="Ba ô hình. a: ln(1 + x) màu đen cùng các đa thức Taylor bậc 2, 5, 10 và 25 của nó quanh 0; tất cả đều bám sát đường cong trong khoảng −1 đến 1, và sau đường nét đứt tại x = 1 các bậc cao vọt lên hoặc lao xuống. b: đồ thị log–log của sai số các đa thức bậc 1 đến bậc 4 của e mũ h theo h từ 0.001 đến 1; bốn đường thẳng có độ dốc 2, 3, 4 và 5, với các chấm tại h = 0.1. c: một loss logistic regression trên dữ liệu chim cánh cụt dọc theo hướng âm gradient, theo learning rate, màu đen, cùng tiếp tuyến bậc 1 đi thẳng xuống và parabol bậc 2 gần như trùng với đường cong thật; các đường chấm đánh dấu cực tiểu η* của parabol và gấp đôi giá trị đó, nơi loss quay về gần giá trị ban đầu." loading="lazy">
<figcaption>Hình 2. Các đa thức Taylor, tính toán đầy đủ. (a) Bên trong bán kính hội tụ, thêm số hạng thì có ích: tại x = 0.5, đa thức bậc 25 chỉ sai 4·10⁻¹⁰. Sau x = 1, thêm số hạng lại làm tệ hơn, vì mỗi bậc lệch khỏi ln(1 + x) theo một hướng riêng. (b) Với e^h, sai số bậc n giảm theo h^(n+1), một đường thẳng có độ dốc n + 1 trên trục log–log; các chấm tại h = 0.1 là các sai số trong bảng (5.2·10⁻³, 1.7·10⁻⁴, 4.3·10⁻⁶, 8.5·10⁻⁸). (c) Một loss thật, không phải bậc hai: logistic regression dự đoán giới tính từ cân nặng và độ dày mỏ đã chuẩn hóa của 333 con chim cánh cụt, xuất phát từ một điểm cách xa điểm tối ưu, đi dọc theo −g. Mô hình bậc 2 đặt bước tốt nhất tại η* = ‖g‖²/(gᵀHg) = 8.6, nơi loss thật giảm từ 0.574 xuống 0.249 (mô hình dự đoán 0.242). Tại 2η*, loss tăng trở lại 0.542, gần với điểm xuất phát, đúng như parabol dự đoán.
<span class="nb-credit">Dữ liệu (c): Gorman, Williams và Fraser (2014), chim cánh cụt quần đảo Palmer, CC0. Hình vẽ riêng cho notebook này (tính toán).</span></figcaption>
</figure>

## Nhiều biến: gradient và ma trận Hessian {#many-variables-gradient-and-hessian}

Một loss phụ thuộc vào hàng triệu tham số, nên ta cần khai triển của $$f(\mathbf{x} + \mathbf{h})$$ cho vector. Cách gọn nhất là đưa nó về một biến. Đi dọc theo đường thẳng từ $$\mathbf{x}$$ theo hướng $$\mathbf{h}$$ và ghi lại độ cao:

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

Thay chúng vào chuỗi một biến $$g(1) \approx g(0) + g'(0) + \tfrac12 g''(0)$$:

$$
f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h} + \frac12\, \mathbf{h}^\top H(\mathbf{x})\, \mathbf{h} .
$$

[[Gradient]] $$\nabla f$$ đóng vai trò của $$f'$$: tích vô hướng của nó với bước đi cho ra thay đổi tuyến tính. [[Hessian|Ma trận Hessian]] $$H$$, ma trận các đạo hàm riêng bậc hai, đóng vai trò của $$f''$$: dạng toàn phương $$\mathbf{h}^\top H \mathbf{h}$$ là độ cong dọc theo $$\mathbf{h}$$, nhân với $$\lVert \mathbf{h} \rVert^2$$.

**Kiểm tra với log-sum-exp.** Lấy $$f(\mathbf{x}) = \log(e^{x_1} + e^{x_2})$$, hàm max trơn (smooth max) đứng sau [[Softmax]], tại $$\mathbf{x} = (0, 0)$$. Tại đó $$f = \log 2 = 0.6931$$, gradient chính là softmax $$p = (\tfrac12, \tfrac12)$$, và ma trận Hessian là $$\operatorname{diag}(p) - p\,p^\top$$, với các phần tử bằng $$\pm\tfrac14$$. Với bước $$\mathbf{h} = (0.2, -0.1)$$:

1. Số hạng tuyến tính: $$p^\top \mathbf{h} = 0.1 - 0.05 = 0.05$$, nên bậc 1 cho $$0.7431$$.
2. Số hạng bậc hai: $$\mathbf{h}^\top H \mathbf{h} = \tfrac14 (h_1 - h_2)^2 = \tfrac14 \cdot 0.09 = 0.0225$$; một nửa của nó là $$0.01125$$, nên bậc 2 cho $$0.75440$$.
3. Giá trị chính xác: $$\log(e^{0.2} + e^{-0.1}) = 0.75436$$.

Phỏng đoán tuyến tính lệch $$0.011$$, phỏng đoán bậc hai chỉ lệch $$0.00004$$.

## Vì sao gradient descent chạy được, và được phép bước xa đến đâu {#why-gradient-descent-works-and-how-far-it-may-step}

[[Gradient Descent]] di chuyển từ $$\theta$$ đến $$\theta - \eta g$$, trong đó $$g = \nabla L(\theta)$$ và $$\eta > 0$$ là learning rate. Thay $$\mathbf{h} = -\eta g$$ vào khai triển, trước hết đến bậc 1:

$$
L(\theta - \eta g) \approx L(\theta) - \eta\, g^\top g = L(\theta) - \eta\, \lVert g \rVert^2 .
$$

Thay đổi này âm mỗi khi $$g \neq 0$$. Vậy một bước đủ nhỏ ngược chiều gradient luôn làm loss giảm. "Đủ nhỏ" chính là điều kiện để bỏ được số hạng bậc hai. Giờ hãy giữ nó lại:

$$
L(\theta - \eta g) \approx L(\theta) - \eta\, \lVert g \rVert^2 + \frac{\eta^2}{2}\, g^\top H g .
$$

Đây là một parabol theo $$\eta$$. Phần tuyến tính kéo loss xuống, phần bậc hai (nếu $$g^\top H g > 0$$) đẩy nó lên trở lại. Từ đây đọc ra được mấy điều:

- Bước tốt nhất theo hướng $$-g$$ là điểm cực tiểu của parabol: $$\eta^\ast = \lVert g \rVert^2 / (g^\top H g)$$.
- Loss sẽ *tăng* khi $$\eta > 2\lVert g \rVert^2 / (g^\top H g)$$, tức gấp đôi bước tốt nhất.
- Vì $$g^\top H g \le \lambda_{\max} \lVert g \rVert^2$$ ([[Eigenvalues|trị riêng]] lớn nhất của $$H$$ chặn trên độ cong theo mọi hướng), mọi $$\eta < 2/\lambda_{\max}$$ đều an toàn theo mọi hướng.

Hình 2c cho thấy parabol này trên một loss logistic regression thật: nó bám sát loss thật từ $$\eta = 0$$ đến quá $$2\eta^\ast$$.

Với một loss bậc hai, khai triển là chính xác, và ý cuối ở trên chính là quy tắc quen thuộc $$\eta < 2/\lambda_{\max}$$. Với $$L(w) = (w - 3)^2$$, độ cong bằng $$2$$, nên mọi $$\eta$$ nhỏ hơn $$1$$ đều hội tụ và $$\eta = 0.5$$ đáp đúng vào cực tiểu chỉ sau một bước, như [[Gradient Descent]] đã chỉ ra. Với một loss không phải bậc hai, lập luận tương tự vẫn đúng miễn là độ cong bị chặn — đó là descent lemma (bổ đề hạ dốc) trong bài đó. Khi đó, tỉ số $$\lambda_{\max} / \lambda_{\min}$$, tức số điều kiện, quyết định các hướng phẳng hội tụ chậm đến mức nào; [[Momentum and Adam]] là những nỗ lực để khắc phục điều đó.

## Phương pháp Newton: nhảy thẳng xuống đáy parabol {#newtons-method-jump-to-the-bottom-of-the-parabola}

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

Trên một loss đúng là bậc hai, Newton đáp vào cực tiểu chỉ sau một bước, bất kể số điều kiện, vì nó co giãn mỗi hướng riêng của $$H$$ theo đúng độ cong của hướng đó. Với học sâu, có ba trở ngại:

- **Chi phí.** $$H$$ có $$n^2$$ phần tử, và giải hệ với nó tốn khoảng $$n^3$$ phép tính; với $$n = 10^9$$ tham số thì điều đó nằm ngoài tầm với ([[Jacobian, Hessian and Matrix Calculus]]).
- **Tính không lồi.** Newton nhảy tới điểm dừng của mô hình bậc hai, mà điểm đó là cực đại hoặc điểm yên ngựa khi $$H$$ có trị riêng âm. Trong một mạng nơ-ron, nó sẵn sàng lao thẳng tới các điểm yên ngựa.
- **Nhiễu.** Với [[Stochastic Gradient Descent|mini-batch]], cả $$\nabla f$$ lẫn $$H$$ đều là các ước lượng có nhiễu, và $$H^{-1}$$ khuếch đại nhiễu theo các hướng có độ cong thấp.

Thứ được dùng trong thực tế là các phương án thay thế rẻ hơn: các phương pháp quasi-Newton như L-BFGS dựng một ước lượng độ cong hạng thấp từ các gradient gần đây, còn Adam chia mỗi tọa độ cho một thang đo trung bình trượt của gradient — một "họ hàng" dạng đường chéo và rất thô của $$H^{-1}$$. Nằm ở giữa là K-FAC ([Martens và Grosse, 2015](https://arxiv.org/abs/1503.05671)) và Shampoo ([Gupta và cộng sự, 2018](https://arxiv.org/abs/1802.09568)): với mỗi ma trận trọng số $$m \times n$$, chúng co giãn gradient bằng hai ma trận nhỏ, một ma trận $$m \times m$$ và một ma trận $$n \times n$$, thay vì một ma trận $$mn \times mn$$.

## Những nơi khác khai triển này xuất hiện {#other-places-the-expansion-appears}

Cùng một thủ thuật "giữ lại hai số hạng" xuất hiện khắp nơi trong học máy.

- **Lan truyền độ bất định (delta method).** Nếu $$X$$ có trung bình $$\mu$$ và độ phân tán nhỏ, thì $$f(X) \approx f(\mu) + f'(\mu)(X - \mu)$$, nên $$\mathrm{Var}[f(X)] \approx f'(\mu)^2\, \mathrm{Var}[X]$$ ([[Expectation and Variance]]). Với $$X$$ có trung bình 10 và độ lệch chuẩn 1, $$\ln X$$ có độ lệch chuẩn khoảng $$1/10 = 0.1$$.
- **KL divergence xét cục bộ là hàm bậc hai.** Khai triển $$\mathrm{KL}(p_\theta \,\Vert\, p_{\theta + \delta})$$ đến bậc hai theo $$\delta$$ cho $$\tfrac12\, \delta^\top F \delta$$, trong đó $$F$$ là ma trận thông tin Fisher (Fisher information) (các số hạng bậc 0 và bậc 1 biến mất vì KL bằng 0 và đạt cực tiểu tại $$\delta = 0$$). Với một đồng xu có $$p = 0.5$$, $$F = 1/(p(1 - p)) = 4$$, nên dịch sang $$p = 0.6$$ tốn khoảng $$\tfrac12 \cdot 4 \cdot 0.1^2 = 0.020$$ nat; giá trị chính xác là $$0.0204$$. Đây là nền tảng của các phương pháp natural gradient và của trust region trong [[Policy Gradients]] ([[Cross-Entropy and KL Divergence]]).
- **Tuyến tính hóa một mạng.** Một mạng $$f(x; \theta)$$ khai triển đến bậc nhất theo trọng số quanh $$\theta_0$$ là tuyến tính theo $$\theta - \theta_0$$. Với các mạng rất rộng, trọng số hầu như không dịch chuyển trong quá trình huấn luyện, nên mô hình tuyến tính này mô tả tốt quá trình huấn luyện (góc nhìn neural tangent kernel); các mạng thực tế thường dịch chuyển đủ xa để nó không còn đúng.
- **Khi nào khai triển không còn đúng.** Mạng ReLU chỉ trơn từng khúc, nên khai triển chỉ đúng bên trong một vùng tuyến tính, và loss của một mạng sâu có thể đổi độ cong ngay trong một bước. Warmup learning rate và gradient clipping là cách thực tế để thừa nhận rằng mô hình bậc hai chỉ đáng tin trong một lân cận nhỏ.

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
