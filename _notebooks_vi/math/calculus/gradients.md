---
title: Partial Derivatives and Gradients
subtitle: "Đạo hàm riêng và gradient"
updated: 2027-01-01
order: 2
tags: [calculus]
aliases: [Gradient, Gradients, Partial Derivatives]
---

> **Vì sao quan trọng?** Một mô hình thật có hàng triệu tham số chứ không phải một. Gradient gom độ dốc theo từng tham số vào một vector duy nhất; vector này chỉ theo hướng loss tăng nhanh nhất. Phần lớn các phương pháp huấn luyện lặp lại việc đi một bước nhỏ ngược chiều gradient.

**Cần biết trước:** [[Derivatives]] · [[Vectors]] · [[Dot Product and Norms]]<br>**Đọc tiếp:** [[Chain Rule]] · [[Jacobian, Hessian and Matrix Calculus]] · [[Lagrange Multipliers]] · [[Gradient Descent]]
{: .nb-path}

## Loss như một địa hình {#the-loss-as-a-landscape}

Hãy hình dung loss là một vùng đồi núi trải trên mặt phẳng tham số, được vẽ thành bản đồ đường đồng mức (các đường nối những điểm có cùng độ cao). Khi bạn đứng tại một điểm:

- **Đạo hàm riêng** là độ dốc bạn cảm nhận khi đi thẳng về hướng đông (chỉ $$x$$ thay đổi) hoặc thẳng về hướng bắc (chỉ $$y$$ thay đổi).
- **Gradient** gộp chúng lại thành một mũi tên. Mũi tên này chỉ thẳng lên dốc, vuông góc với đường đồng mức bạn đang đứng, và độ dài của nó cho biết đồi dốc đến mức nào.
- Đi **ngược chiều** gradient là cách xuống dốc nhanh nhất. Đây là điều gradient descent làm.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/gradients.svg" alt="" width="120" height="84">
<div markdown="1">

**Trên một sườn đồi.** Bây giờ hãy đứng yên tại một điểm trên sườn đồi và xoay chậm đủ một vòng. Có bao nhiêu hướng mà mặt đất bằng phẳng? Và ở giữa các hướng đó, độ dốc thay đổi thế nào?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="slope-dial" data-config='{}'></div>
<figcaption>Bấm nút Xoay. Trái: các đường đồng mức của ngọn đồi f(x, y) = x² + 3y², nhìn từ trên xuống. Bạn đứng ở (1, 1), mũi tên xanh dương là hướng bạn đang nhìn. Phải: độ dốc bạn cảm thấy theo hướng đó.</figcaption>
</figure>

Bạn thấy gì?

- **Một hướng lên dốc nhất**, chính là mũi tên cam ∇f. Độ dốc ở đó là 6.32.
- **Hướng ngược lại hoàn toàn là hướng xuống dốc nhất**, với độ dốc −6.32.
- **Có hai hướng bằng phẳng.** Chúng chạy dọc theo đường đồng mức, vuông góc với mũi tên cam.
- **Mọi độ dốc khác nằm trên một đường sóng trơn.** Chỉ hai con số, độ dốc về phía đông (2) và về phía bắc (6), đã xác định cả đường sóng.

Phần còn lại của bài lần lượt chứng minh ngắn gọn từng ý trong bốn ý trên, với ví dụ xuyên suốt $$f(x, y) = x^2 + 3y^2$$ (Hình 1).

<figure class="nb-fig">
<svg viewBox="0 0 460 285" width="460" role="img" aria-label="Các đường đồng mức của f(x,y)=x^2+3y^2 với các mũi tên gradient vuông góc với đường đồng mức">
<line class="grid" x1="14" y1="140" x2="446" y2="140"/>
<line class="grid" x1="230" y1="269.6" x2="230" y2="10.4"/>
<path class="cm" d="M278,140 L277.9,138.2 L277.6,136.4 L277.1,134.6 L276.4,132.8 L275.5,131.1 L274.3,129.4 L273,127.7 L271.6,126.1 L269.9,124.6 L268.1,123.1 L266.1,121.7 L263.9,120.4 L261.6,119.2 L259.2,118 L256.7,117 L254,116 L251.2,115.1 L248.4,114.4 L245.4,113.8 L242.4,113.2 L239.4,112.8 L236.3,112.5 L233.1,112.3 L230,112.3 L226.9,112.3 L223.7,112.5 L220.6,112.8 L217.6,113.2 L214.6,113.8 L211.6,114.4 L208.8,115.1 L206,116 L203.3,117 L200.8,118 L198.4,119.2 L196.1,120.4 L193.9,121.7 L191.9,123.1 L190.1,124.6 L188.4,126.1 L187,127.7 L185.7,129.4 L184.5,131.1 L183.6,132.8 L182.9,134.6 L182.4,136.4 L182.1,138.2 L182,140 L182.1,141.8 L182.4,143.6 L182.9,145.4 L183.6,147.2 L184.5,148.9 L185.7,150.6 L187,152.3 L188.4,153.9 L190.1,155.4 L191.9,156.9 L193.9,158.3 L196.1,159.6 L198.4,160.8 L200.8,162 L203.3,163 L206,164 L208.8,164.9 L211.6,165.6 L214.6,166.2 L217.6,166.8 L220.6,167.2 L223.7,167.5 L226.9,167.7 L230,167.7 L233.1,167.7 L236.3,167.5 L239.4,167.2 L242.4,166.8 L245.4,166.2 L248.4,165.6 L251.2,164.9 L254,164 L256.7,163 L259.2,162 L261.6,160.8 L263.9,159.6 L266.1,158.3 L268.1,156.9 L269.9,155.4 L271.6,153.9 L273,152.3 L274.3,150.6 L275.5,148.9 L276.4,147.2 L277.1,145.4 L277.6,143.6 L277.9,141.8 L278,140"/>
<text class="ts" x="281" y="137">1</text>
<path class="cm" d="M326,140 L325.8,136.4 L325.2,132.8 L324.2,129.2 L322.7,125.7 L320.9,122.2 L318.7,118.8 L316.1,115.5 L313.1,112.3 L309.8,109.2 L306.2,106.3 L302.2,103.5 L297.9,100.8 L293.3,98.3 L288.4,96 L283.3,93.9 L278,92 L272.5,90.3 L266.7,88.8 L260.9,87.5 L254.8,86.5 L248.7,85.6 L242.5,85 L236.3,84.7 L230,84.6 L223.7,84.7 L217.5,85 L211.3,85.6 L205.2,86.5 L199.1,87.5 L193.3,88.8 L187.5,90.3 L182,92 L176.7,93.9 L171.6,96 L166.7,98.3 L162.1,100.8 L157.8,103.5 L153.8,106.3 L150.2,109.2 L146.9,112.3 L143.9,115.5 L141.3,118.8 L139.1,122.2 L137.3,125.7 L135.8,129.2 L134.8,132.8 L134.2,136.4 L134,140 L134.2,143.6 L134.8,147.2 L135.8,150.8 L137.3,154.3 L139.1,157.8 L141.3,161.2 L143.9,164.5 L146.9,167.7 L150.2,170.8 L153.8,173.7 L157.8,176.5 L162.1,179.2 L166.7,181.7 L171.6,184 L176.7,186.1 L182,188 L187.5,189.7 L193.3,191.2 L199.1,192.5 L205.2,193.5 L211.3,194.4 L217.5,195 L223.7,195.3 L230,195.4 L236.3,195.3 L242.5,195 L248.7,194.4 L254.8,193.5 L260.9,192.5 L266.7,191.2 L272.5,189.7 L278,188 L283.3,186.1 L288.4,184 L293.3,181.7 L297.9,179.2 L302.2,176.5 L306.2,173.7 L309.8,170.8 L313.1,167.7 L316.1,164.5 L318.7,161.2 L320.9,157.8 L322.7,154.3 L324.2,150.8 L325.2,147.2 L325.8,143.6 L326,140"/>
<text class="ts" x="329" y="137">4</text>
<path class="cm" d="M374,140 L373.7,134.6 L372.8,129.1 L371.2,123.8 L369.1,118.5 L366.4,113.3 L363,108.2 L359.1,103.2 L354.7,98.4 L349.7,93.8 L344.2,89.4 L338.3,85.2 L331.8,81.2 L324.9,77.5 L317.7,74 L310,70.9 L302,68 L293.7,65.4 L285.1,63.2 L276.3,61.3 L267.3,59.7 L258.1,58.5 L248.8,57.6 L239.4,57 L230,56.9 L220.6,57 L211.2,57.6 L201.9,58.5 L192.7,59.7 L183.7,61.3 L174.9,63.2 L166.3,65.4 L158,68 L150,70.9 L142.3,74 L135.1,77.5 L128.2,81.2 L121.7,85.2 L115.8,89.4 L110.3,93.8 L105.3,98.4 L100.9,103.2 L97,108.2 L93.6,113.3 L90.9,118.5 L88.8,123.8 L87.2,129.1 L86.3,134.6 L86,140 L86.3,145.4 L87.2,150.9 L88.8,156.2 L90.9,161.5 L93.6,166.7 L97,171.8 L100.9,176.8 L105.3,181.6 L110.3,186.2 L115.8,190.6 L121.7,194.8 L128.2,198.8 L135.1,202.5 L142.3,206 L150,209.1 L158,212 L166.3,214.6 L174.9,216.8 L183.7,218.7 L192.7,220.3 L201.9,221.5 L211.2,222.4 L220.6,223 L230,223.1 L239.4,223 L248.8,222.4 L258.1,221.5 L267.3,220.3 L276.3,218.7 L285.1,216.8 L293.7,214.6 L302,212 L310,209.1 L317.7,206 L324.9,202.5 L331.8,198.8 L338.3,194.8 L344.2,190.6 L349.7,186.2 L354.7,181.6 L359.1,176.8 L363,171.8 L366.4,166.7 L369.1,161.5 L371.2,156.2 L372.8,150.9 L373.7,145.4 L374,140"/>
<text class="ts" x="377" y="137">9</text>
<path class="cm" d="M422,140 L421.6,132.7 L420.4,125.5 L418.3,118.4 L415.5,111.3 L411.8,104.4 L407.4,97.6 L402.2,91 L396.3,84.6 L389.6,78.4 L382.3,72.5 L374.4,66.9 L365.8,61.6 L356.6,56.7 L346.9,52.1 L336.7,47.8 L326,44 L314.9,40.6 L303.5,37.6 L291.7,35 L279.7,32.9 L267.5,31.3 L255.1,30.1 L242.6,29.4 L230,29.1 L217.4,29.4 L204.9,30.1 L192.5,31.3 L180.3,32.9 L168.3,35 L156.5,37.6 L145.1,40.6 L134,44 L123.3,47.8 L113.1,52.1 L103.4,56.7 L94.2,61.6 L85.6,66.9 L77.7,72.5 L70.4,78.4 L63.7,84.6 L57.8,91 L52.6,97.6 L48.2,104.4 L44.5,111.3 L41.7,118.4 L39.6,125.5 L38.4,132.7 L38,140 L38.4,147.3 L39.6,154.5 L41.7,161.6 L44.5,168.7 L48.2,175.6 L52.6,182.4 L57.8,189 L63.7,195.4 L70.4,201.6 L77.7,207.5 L85.6,213.1 L94.2,218.4 L103.4,223.3 L113.1,227.9 L123.3,232.2 L134,236 L145.1,239.4 L156.5,242.4 L168.3,245 L180.3,247.1 L192.5,248.7 L204.9,249.9 L217.4,250.6 L230,250.9 L242.6,250.6 L255.1,249.9 L267.5,248.7 L279.7,247.1 L291.7,245 L303.5,242.4 L314.9,239.4 L326,236 L336.7,232.2 L346.9,227.9 L356.6,223.3 L365.8,218.4 L374.4,213.1 L382.3,207.5 L389.6,201.6 L396.3,195.4 L402.2,189 L407.4,182.4 L411.8,175.6 L415.5,168.7 L418.3,161.6 L420.4,154.5 L421.6,147.3 L422,140"/>
<text class="ts" x="425" y="137">16</text>
<line class="c2 thick" x1="278" y1="92" x2="285.1" y2="70.8"/>
<polygon class="f2" points="287.6,63.2 288.5,71.9 281.7,69.7"/>
<circle class="f2" cx="278" cy="92" r="3"/>
<line class="c2 thick" x1="134" y1="140" x2="122.8" y2="140"/>
<polygon class="f2" points="114.8,140 122.8,136.4 122.8,143.6"/>
<circle class="f2" cx="134" cy="140" r="3"/>
<line class="c2 thick" x1="230" y1="223.1" x2="230" y2="265"/>
<polygon class="f2" points="230,273 226.4,265 233.6,265"/>
<circle class="f2" cx="230" cy="223.1" r="3"/>
<line class="c2 thick" x1="350" y1="186" x2="368.7" y2="207.5"/>
<polygon class="f2" points="374,213.5 366,209.9 371.5,205.1"/>
<circle class="f2" cx="350" cy="186" r="3"/>
<line class="c2 thick" x1="86" y1="66.7" x2="61.6" y2="29.4"/>
<polygon class="f2" points="57.2,22.7 64.6,27.4 58.6,31.4"/>
<circle class="f2" cx="86" cy="66.7" r="3"/>
<line class="c3 thick" x1="278" y1="92" x2="270.9" y2="113.2"/>
<polygon class="f3" points="268.4,120.8 267.5,112.1 274.3,114.3"/>
<circle class="f1" cx="230" cy="140" r="4"/>
<text class="ts" x="236" y="156">cực tiểu</text>
<text class="f2" x="293.6" y="65.2" font-size="12" text-anchor="start">∇f(1, 1) = (2, 6)</text>
<text class="f3" x="262.4" y="124.8" font-size="12" text-anchor="end">−∇f</text>
</svg>
<figcaption>Hình 1. Các đường đồng mức của f(x, y) = x² + 3y² (mức 1, 4, 9, 16). Mỗi mũi tên gradient màu cam vuông góc với đường đồng mức của nó và chỉ lên dốc; mũi tên dài hơn ở nơi các đường đồng mức xếp sít nhau hơn. Mũi tên xanh lá −∇f tại (1, 1) là bước đi theo hướng dốc xuống nhanh nhất (steepest descent). Các mũi tên được vẽ bằng 0.1 × độ dài thật.</figcaption>
</figure>

## Đạo hàm riêng và gradient {#partial-derivatives-and-the-gradient}

Với $$f(x_1, \dots, x_n)$$, đạo hàm riêng theo $$x_i$$ coi mọi biến còn lại là hằng số:

$$
\frac{\partial f}{\partial x_i} = \lim_{h \to 0} \frac{f(\dots, x_i + h, \dots) - f(\dots, x_i, \dots)}{h}.
$$

**Gradient** là vector gồm tất cả các đạo hàm riêng:

$$
\nabla f(\mathbf{x}) = \left( \frac{\partial f}{\partial x_1}, \dots, \frac{\partial f}{\partial x_n} \right).
$$

Với $$f(x, y) = x^2 + 3y^2$$ tại $$(1, 1)$$, nơi $$f = 4$$: $$\partial f / \partial x = 2x = 2$$ (coi $$3y^2$$ là hằng số) và $$\partial f / \partial y = 6y = 6$$, nên $$\nabla f(1, 1) = (2, 6)$$. Kiểm tra bằng số đạo hàm riêng thứ nhất: $$\frac{f(1.001, 1) - f(1, 1)}{0.001} = \frac{4.002001 - 4}{0.001} = 2.001 \approx 2$$. ✓

## Xấp xỉ tuyến tính là một tích vô hướng {#the-linear-approximation-is-a-dot-product}

Xấp xỉ tuyến tính một biến giờ trở thành một [[Dot Product|tích vô hướng]]:

$$
f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x}) \cdot \mathbf{h}.
$$

Vì sao lại là tích vô hướng? Hãy thực hiện bước dời $$\mathbf{h} = (h_1, h_2)$$ thành hai chặng, mỗi chặng đổi một tọa độ. Chặng thứ nhất chỉ đổi $$x_1$$, một lượng $$h_1$$, nên theo xấp xỉ một biến, $$f$$ thay đổi khoảng $$\frac{\partial f}{\partial x_1} h_1$$. Chặng thứ hai chỉ đổi $$x_2$$, nên $$f$$ thay đổi khoảng $$\frac{\partial f}{\partial x_2} h_2$$ (đạo hàm riêng này được lấy tại một điểm chỉ lệch đi $$h_1$$; với bước nhỏ và $$f$$ trơn, giá trị của nó gần như không đổi). Cộng hai chặng lại:

$$
\Delta f \approx \frac{\partial f}{\partial x_1} h_1 + \frac{\partial f}{\partial x_2} h_2 = \nabla f \cdot \mathbf{h} .
$$

Với $$n$$ biến thì có $$n$$ chặng và $$n$$ số hạng. Như vậy, mỗi đạo hàm riêng là một tỉ giá ("loss trên mỗi đơn vị $$x_i$$"), và tổng thay đổi bằng tổng các tỉ giá nhân với lượng dịch chuyển tương ứng. Kiểm tra tại $$(1, 1)$$, nơi $$\nabla f = (2, 6)$$: bước dời $$\mathbf{h} = (0.01, 0.02)$$ được dự đoán làm $$f$$ thay đổi $$2 \cdot 0.01 + 6 \cdot 0.02 = 0.14$$, và quả thật $$f(1.01, 1.02) = 1.0201 + 3.1212 = 4.1413$$, tăng $$0.1413$$.

## Vì sao gradient chỉ lên dốc {#why-the-gradient-points-uphill}

Hãy đứng tại $$(1, 1)$$, nơi $$\nabla f = (2, 6)$$, và thử vài hướng. Mỗi hướng được mô tả bằng một **vector đơn vị** $$\mathbf{u}$$, tức một mũi tên có độ dài 1. Theo công thức tích vô hướng, độ dốc theo hướng đó là $$\nabla f \cdot \mathbf{u}$$:

| Hướng | $$\mathbf{u}$$ | Độ dốc |
| --- | --- | --- |
| Đông | $$(1, 0)$$ | $$2$$ |
| Bắc | $$(0, 1)$$ | $$6$$ |
| Đường chéo | $$(1, 1)/\sqrt2$$ | $$(2 + 6)/\sqrt2 \approx 5.66$$ |
| Theo gradient | $$(2, 6)/\sqrt{40}$$ | $$40/\sqrt{40} = \sqrt{40} \approx 6.32$$ |

Trong bốn hướng này, hướng gradient dốc nhất. Hướng $$y$$ dốc gấp ba hướng $$x$$, nên gradient chủ yếu bảo ta "đi lên theo $$y$$".

**Vì sao nó dốc hơn mọi hướng khác.** Đi từ $$\mathbf{x}$$ theo một hướng đơn vị $$\mathbf{u}$$. Sau quãng đường $$t$$, bạn ở tại $$\mathbf{x} + t\mathbf{u}$$, và xấp xỉ với $$\mathbf{h} = t\mathbf{u}$$ cho $$f(\mathbf{x} + t\mathbf{u}) \approx f(\mathbf{x}) + t\, \nabla f \cdot \mathbf{u}$$. Độ dốc bạn cảm nhận, tức là thay đổi của $$f$$ trên mỗi đơn vị quãng đường, là **đạo hàm theo hướng** (directional derivative)

$$
D_{\mathbf{u}} f = \nabla f \cdot \mathbf{u} = \lVert \nabla f \rVert\, \lVert \mathbf{u} \rVert \cos\theta = \lVert \nabla f \rVert \cos\theta ,
$$

trong đó $$\theta$$ là góc giữa $$\mathbf{u}$$ và gradient. Chỉ có $$\cos\theta$$ phụ thuộc vào hướng bạn chọn, nên:

- $$\theta = 0$$ ($$\mathbf{u}$$ cùng hướng $$\nabla f$$): độ dốc lớn nhất có thể, $$\lVert \nabla f \rVert$$. Đây là hướng **dốc lên nhanh nhất** (steepest ascent), và đây chính là bất đẳng thức Cauchy–Schwarz trong [[Dot Product and Norms]] được áp dụng: $$\nabla f \cdot \mathbf{u}$$ không bao giờ vượt quá $$\lVert \nabla f \rVert$$.
- $$\theta = 180°$$ ($$\mathbf{u}$$ cùng hướng $$-\nabla f$$): độ dốc âm nhất, $$-\lVert \nabla f \rVert$$. Đây là hướng **dốc xuống nhanh nhất** (steepest descent), hướng đi của [[Gradient Descent]].
- $$\theta = 90°$$: độ dốc bằng 0. Bạn đang đi dọc theo đường đồng mức.

**"Dốc nhất" phụ thuộc vào cách đo bước đi.** Từ đầu đến giờ, độ dài một bước là độ dài đường thẳng thông thường (chuẩn Euclid, hay L2). Giả sử quy tắc là mỗi tọa độ chỉ được dịch tối đa $$\epsilon$$ (chuẩn L∞). Khi đó bước tốt nhất dịch mọi tọa độ đúng $$\epsilon$$, mỗi tọa độ theo chiều xuống dốc của riêng nó: $$-\epsilon\, \mathrm{sign}(\nabla f)$$. Tại $$(1, 1)$$, đó là $$(-\epsilon, -\epsilon)$$, tức $$x$$ và $$y$$ dịch bằng nhau, dù $$y$$ dốc gấp ba lần. Đây là một cách để hiểu [[Momentum and Adam|Adam]], một thuật toán tối ưu sẽ học sau, co giãn riêng từng tọa độ.

### Vì sao gradient vuông góc với các đường đồng mức {#why-the-gradient-is-perpendicular-to-the-contours}

Đường đồng mức là một đường cong mà trên đó $$f$$ không đổi. Nếu bạn đi dọc theo nó, $$f$$ không thay đổi, nên độ dốc theo hướng tiếp tuyến $$\mathbf{t}$$ bằng 0. Theo công thức ở trên, $$\nabla f \cdot \mathbf{t} = 0$$: gradient vuông góc với mọi hướng dọc theo đường đồng mức. Kiểm tra bằng số: đường đồng mức $$x^2 + 3y^2 = 4$$ tại $$(1, 1)$$ có hướng tiếp tuyến $$(3, -1)$$, và $$(2, 6) \cdot (3, -1) = 6 - 6 = 0$$. ✓ Điều này cũng giải thích khoảng cách giữa các đường trong Hình 1: ở nơi các đường đồng mức xếp sít nhau, một bước nhỏ đã vượt qua nhiều mức, nên độ dốc $$\lVert \nabla f \rVert$$ lớn.

## Đi ngược chiều gradient {#stepping-against-the-gradient}

Một bước gradient descent với learning rate $$\eta = 0.1$$ từ $$(1, 1)$$: $$(1, 1) - 0.1\,(2, 6) = (0.8, 0.4)$$, và $$f(0.8, 0.4) = 0.64 + 0.48 = 1.12$$, giảm từ $$4$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="gradient-descent" data-config='{"a":2,"b":6,"lr":0.1,"momentum":0,"steps":12,"start":[1,1]}'></div>
<figcaption>Thử xem: vẫn là f(x, y) = x² + 3y², viết thành ½(2x² + 6y²). Từ (1, 1), mỗi bước là −η∇f, nên mọi đoạn đều rời đường đồng mức của nó theo góc vuông; đoạn đầu tiên đáp xuống (0.8, 0.4) như đã tính ở trên. Bấm vào chỗ xa hơn để bắt đầu từ nơi khác, và đẩy η lên 0.3, ngay dưới giới hạn 1/3 được tính ở đoạn văn tiếp theo: giờ y vọt quá (overshooting) và đổi dấu ở mỗi bước (mỗi bước nhân nó với 1 − 6η = −0.8). Vượt quá 1/3 thì phân kỳ.</figcaption>
</figure>

**Một bước có thể quá dài.** Với $$\eta = 0.4$$, bước đi từ $$(1, 1)$$ đáp xuống $$(0.2, -1.4)$$, và $$f$$ tăng từ $$4$$ lên $$5.92$$. Để thấy vì sao, hãy nhìn từng tọa độ một. Gradient là $$(2x, 6y)$$, nên một bước nhân $$x$$ với $$1 - 2\eta$$ và nhân $$y$$ với $$1 - 6\eta$$. Nếu $$1 - 6\eta$$ nhỏ hơn $$-1$$, $$y$$ nhảy sang phía bên kia số 0 và đáp xuống chỗ còn xa hơn lúc đầu, và bước nào cũng lặp lại như vậy. Điều này xảy ra với mọi $$\eta > 2/6 = 1/3$$.

| $$\eta$$ | $$x$$ được nhân với | $$y$$ được nhân với | $$f$$ sau một bước |
| --- | --- | --- | --- |
| 0.1 | 0.8 | 0.4 | 1.12 |
| 0.3 | 0.4 | −0.8 | 2.08 |
| 0.4 | 0.2 | −1.4 | 5.92 |

**Gradient không nhất thiết chỉ về điểm cực tiểu.** Nó chỉ mô tả độ dốc tại điểm hiện tại. Tại $$(1, 1)$$, hướng bước là $$-\nabla f = (-2, -6)$$, chủ yếu là "đi xuống theo $$y$$". Còn hướng tới điểm cực tiểu $$(0, 0)$$ là $$(-1, -1)$$, với phần $$x$$ và phần $$y$$ bằng nhau.

Cả hai hiện tượng đều mạnh hơn khi các đường đồng mức bị kéo dài hơn, và chúng là lý do gradient descent thông thường đi zig-zag. Bài [[Jacobian, Hessian and Matrix Calculus]] giải thích chính xác điều này bằng các trị riêng của ma trận Hessian, tức ma trận các đạo hàm bậc hai.

Vì cùng lý do đó, đơn vị và thang đo rất quan trọng. Nếu một đặc trưng tính bằng mét còn một đặc trưng khác tính bằng milimét, gradient sẽ bị một tọa độ lấn át và các đường đồng mức là những elip dài và hẹp. Chuẩn hóa đầu vào làm các đường đồng mức tròn hơn.

## Tính gradient của bình phương tối thiểu {#the-least-squares-gradient-derived}

Xét sai số bình phương trung bình (mean squared error) trong [[Linear Regression]]: ma trận dữ liệu $$X$$ có mỗi hàng là một mẫu ($$\mathbf{x}_i^\top$$, với các phần tử $$x_{ij}$$), giá trị đích là $$\mathbf{y}$$, và trọng số là $$\mathbf{w}$$. Định nghĩa phần dư (residual) $$r_i = \mathbf{x}_i^\top \mathbf{w} - y_i$$ (dự đoán trừ giá trị đích). Khi đó

$$
L(\mathbf{w}) = \frac1n \sum_{i=1}^{n} r_i^2 .
$$

Hãy hỏi từng trọng số một: nếu tăng trọng số này một chút, mỗi sai số thay đổi thế nào? Cộng các câu trả lời lại, xếp chồng cho mọi trọng số, ta được

$$
\nabla_{\mathbf{w}} L = \frac{2}{n} X^\top (X\mathbf{w} - \mathbf{y}) .
$$

<details class="nb-more" markdown="1">
<summary markdown="span">Thử làm: bạn có suy ra được công thức này, từng trọng số một không?</summary>

Lấy từng đạo hàm riêng một, đúng như định nghĩa. Phần dư $$r_i = \sum_j x_{ij} w_j - y_i$$ phụ thuộc vào $$w_j$$ với độ dốc $$x_{ij}$$, và $$\frac{d}{dr} r^2 = 2r$$, nên

$$
\frac{\partial L}{\partial w_j} = \frac1n \sum_{i=1}^{n} 2\, r_i\, x_{ij} .
$$

Tổng $$\sum_i x_{ij} r_i$$ là tích vô hướng của cột $$j$$ của $$X$$ với vector phần dư $$\mathbf{r}$$, tức là phần tử thứ $$j$$ của $$X^\top \mathbf{r}$$. Xếp chồng tất cả các $$j$$:

$$
\nabla_{\mathbf{w}} L = \frac{2}{n} X^\top (X\mathbf{w} - \mathbf{y}).
$$

</details>

Nói bằng lời: các phần dư được gửi ngược trở lại qua các đặc trưng. Một trọng số nhận gradient lớn khi đặc trưng của nó lớn đúng ở những chỗ sai số lớn.

**Với con số cụ thể.** Khớp một đường thẳng với các điểm $$(0, 1), (1, 2), (2, 4)$$. Hai trọng số là hệ số chặn và độ dốc, nên mỗi hàng là $$\mathbf{x}_i = (1, x_i)$$, trong đó số 1 nhân với hệ số chặn. Bắt đầu từ $$\mathbf{w} = (0, 0)$$. Khi đó mọi dự đoán đều bằng 0, và các phần dư là $$\mathbf{r} = (-1, -2, -4)$$.

1. Đặc trưng của hệ số chặn luôn là 1, nên phần tử của nó trong $$X^\top \mathbf{r}$$ là $$1 \cdot (-1) + 1 \cdot (-2) + 1 \cdot (-4) = -7$$.
2. Đặc trưng của độ dốc là $$x_i$$, nên phần tử của nó là $$0 \cdot (-1) + 1 \cdot (-2) + 2 \cdot (-4) = -10$$.
3. Nhân với $$2/n = \tfrac23$$: $$\nabla L = \tfrac23 (-7, -10) \approx (-4.67, -6.67)$$.

Cả hai phần tử đều âm, nên muốn giảm loss thì hãy tăng hệ số chặn và độ dốc. (Tập dữ liệu này xuất hiện lại trong [[Jacobian, Hessian and Matrix Calculus]], nơi cùng gradient này được suy ra từ một đẳng thức ma trận rồi cho bằng 0.)

**Kiểm tra kích thước (shape).** $$X^\top$$ có kích thước $$d \times n$$ và $$\mathbf{r}$$ có $$n$$ phần tử, nên gradient có $$d$$ phần tử, giống $$\mathbf{w}$$. Gradient luôn có cùng kích thước với biến mà ta lấy đạo hàm theo, nên đây là một cách nhanh để phát hiện lỗi.

Hình 2 chạy gradient này trên dữ liệu thật. Mô hình dự đoán cân nặng của một con chim cánh cụt từ hai số đo, cả hai đều tính bằng milimét, và chỉ như vậy đã đủ để gặp vấn đề thang đo ở mục trước.

<figure class="nb-fig">
<img src="/assets/img/notebook/gradients-penguins.png" alt="Ba ô hình. a: các đường đồng mức của sai số bình phương trung bình theo hai trọng số, một trọng số cho mỗi milimét chiều dài vây và một cho mỗi milimét độ dày mỏ, tạo thành một thung lũng rất hẹp, gần như thẳng đứng quanh điểm cực tiểu (dấu chữ thập đen); các mũi tên màu cam cho hướng gradient tại bốn điểm, mỗi mũi tên cắt các đường đồng mức theo góc vuông; một đường gradient descent màu xanh dương đi zig-zag sang trái sang phải qua thung lũng và bò chậm xuống dọc theo nó. b: độ dốc của loss theo một hướng đơn vị, vẽ theo góc giữa hướng đó và gradient; 24 phép đo sai phân hữu hạn màu cam nằm đúng trên đường cosin màu đen, cao nhất tại 0 độ, bằng 0 tại 90 và 270, thấp nhất tại 180. c: phần loss vượt trên giá trị cực tiểu, theo thang log, theo số bước gradient descent; lần chạy với đặc trưng đã chuẩn hóa giảm xuống dưới 10 mũ trừ 8 chỉ trong khoảng 15 bước, còn lần chạy với đơn vị gốc giảm theo một đường thẳng chậm và cần khoảng 250 bước để đạt 10 mũ trừ 6." loading="lazy">
<figcaption>Hình 2. Gradient của bình phương tối thiểu trên 342 con chim cánh cụt. (a) Với đơn vị milimét gốc, loss là một thung lũng hẹp: gradient chỉ ngang qua thung lũng, và 40 bước nảy từ vách này sang vách kia. (b) Độ dốc theo mọi hướng đi theo đúng đường sóng cosin ở hình mở đầu. (c) Sau khi đưa các đặc trưng về cùng thang đo, chỉ cần 13 bước thay vì 256. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Gorman, Williams và Fraser (2014), chim cánh cụt quần đảo Palmer, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Những gì phần còn lại của notebook xây trên gradient {#what-the-rest-of-the-book-builds-on-the-gradient}

- [[Gradient Descent]] lặp lại $$\boldsymbol\theta \leftarrow \boldsymbol\theta - \eta \nabla L(\boldsymbol\theta)$$; [[Stochastic Gradient Descent]] ước lượng $$\nabla L$$ từ một mini-batch.
- [[Backpropagation]] là cách hiệu quả để có $$\nabla L$$ cho mọi trọng số của một mạng cùng lúc, nhờ [[Chain Rule|quy tắc chuỗi]].
- [[Jacobian, Hessian and Matrix Calculus]]: xếp chồng gradient của nhiều đầu ra thành ma trận Jacobian; lấy gradient của gradient để có ma trận Hessian (độ cong).
- [[Momentum and Adam]] biến đổi gradient thô (lấy trung bình, co giãn từng tọa độ) trước khi cập nhật; [[Convexity]] cho biết khi nào đi theo gradient chắc chắn tìm được điểm cực tiểu.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với $$f(x, y) = x^2 y + y$$, hãy tính $$\nabla f(2, 1)$$ rồi dùng nó để dự đoán $$f$$ thay đổi bao nhiêu khi dịch một bước $$\mathbf{h} = (0.01, 0.02)$$.</summary>

$$\partial f/\partial x = 2xy = 4$$ và $$\partial f/\partial y = x^2 + 1 = 5$$, nên $$\nabla f = (4, 5)$$. Thay đổi dự đoán: $$4 \cdot 0.01 + 5 \cdot 0.02 = 0.14$$. Tính chính xác thì $$f(2.01, 1.02) = 5.140902$$, tăng $$0.1409$$ so với $$f(2, 1) = 5$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vẫn tại điểm đó. Đi theo những hướng đơn vị nào thì $$f$$ không đổi (xét đến bậc một)?</summary>

Những hướng có $$\nabla f \cdot \mathbf{u} = 0$$, tức vuông góc với $$(4, 5)$$: $$\mathbf{u} = \pm (5, -4)/\sqrt{41}$$. Đó là hai chiều đi dọc theo đường đồng mức qua $$(2, 1)$$ (xem [Vì sao gradient vuông góc với các đường đồng mức](#why-the-gradient-is-perpendicular-to-the-contours)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao gradient là hướng tăng nhanh nhất, chứ không chỉ là một hướng lên dốc bất kỳ?</summary>

Độ dốc theo một hướng đơn vị $$\mathbf{u}$$ là $$\nabla f \cdot \mathbf{u} = \lVert \nabla f \rVert \cos\theta$$. Chỉ có $$\cos\theta$$ phụ thuộc vào việc chọn $$\mathbf{u}$$, và nó lớn nhất, bằng 1, khi $$\mathbf{u}$$ cùng hướng với $$\nabla f$$. Mọi hướng khác đều cho độ dốc nhỏ hơn.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">$$-\nabla f$$ có chỉ thẳng về điểm cực tiểu của hàm không?</summary>

Nói chung là không: đó là hướng dốc nhất tại chỗ, không phải mũi tên chỉ tới đích. Với $$f = x^2 + 3y^2$$ tại $$(1, 1)$$, $$-\nabla f = (-2, -6)$$, trong khi điểm cực tiểu nằm theo hướng $$(-1, -1)$$. Khi các đường đồng mức bị kéo dài, sự lệch này khiến gradient descent đi zig-zag.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đặc trưng đầu vào đo bằng mét, một đặc trưng khác đo bằng milimét. Gradient descent trên một mô hình tuyến tính sẽ ra sao, và cách sửa thường dùng là gì?</summary>

Loss trở thành một thung lũng dài và hẹp, nên gradient chủ yếu chỉ ngang qua thung lũng: learning rate đủ nhỏ cho hướng dốc thì lại làm việc tiến dọc theo hướng thoải rất chậm, và các bước đi zig-zag. Chuẩn hóa từng đặc trưng làm các đường đồng mức tròn hơn; trong Hình 2, việc này giảm số bước cần thiết từ 256 xuống 13.

</details>

## Tìm hiểu thêm {#learn-more}

- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 5 (Vector Calculus), mục 5.2 (đạo hàm riêng và gradient) và 5.3 (gradient của hàm có giá trị vector).
- [CS229](https://cs229.stanford.edu/main_notes.pdf): tài liệu bài giảng chính (lecture notes), chương 1 về hồi quy tuyến tính và phép cập nhật LMS / gradient descent.
- [CS229 cheatsheets](https://stanford.edu/~shervine/teaching/cs-229/): "Linear algebra and calculus refresher", phần giải tích ma trận (gradient, Hessian).
- [Deep Learning book](https://www.deeplearningbook.org/): chương 4, mục 4.3 (Gradient-Based Optimization).

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Gradient bình phương tối thiểu ∇L = (2/n) Xᵀ(Xw − y) trên 342 con chim cánh cụt Palmer, dự đoán cân nặng (kg) từ chiều dài vây và độ dày mỏ (cả hai đã trừ trung bình, tính bằng mm). (a) Chiều dài vây biến thiên gấp bảy lần độ dày mỏ (độ lệch chuẩn 14.0 mm và 2.0 mm), nên loss là một thung lũng hẹp với số điều kiện (condition number) 78. Gradient (màu cam, vẽ với độ dài cố định) vuông góc với các đường đồng mức và hướng gần như thẳng ngang qua thung lũng, chứ không về phía điểm cực tiểu. 40 bước gradient descent dội qua dội lại giữa hai vách.

(b) Tại điểm cam trên cùng, độ dốc theo một hướng đơn vị u đo bằng sai phân hữu hạn bằng ‖∇L‖ cos θ = 16.5 cos θ với sai lệch không quá 2·10⁻¹⁰: dốc nhất theo hướng gradient, bằng 0 dọc đường đồng mức, âm nhất khi ngược chiều gradient.

(c) Với learning rate cố định tốt nhất cho mỗi trường hợp, loss tiến đến cách cực tiểu không quá 10⁻⁶ kg² sau 256 bước khi dùng milimét gốc, nhưng chỉ sau 13 bước khi mỗi đặc trưng được chuẩn hóa (số điều kiện 3.8).

</div>
