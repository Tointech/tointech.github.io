---
title: Constrained Optimization and Lagrange Multipliers
subtitle: "Tối ưu có ràng buộc và nhân tử Lagrange"
updated: 2027-01-02
order: 6
tags: [calculus, optimization]
aliases: [Lagrange Multipliers]
---

> **Vì sao quan trọng?** Nhiều bài toán đòi tìm giá trị nhỏ nhất hoặc lớn nhất của một thứ gì đó trong khi phải tuân theo một quy tắc: các xác suất tốt nhất, nhưng chúng phải có tổng bằng 1; hay hướng tốt nhất, nhưng vector phải có độ dài 1. Trong các bài toán như vậy, gradient tại điểm tốt nhất thường không bằng 0, nên cách "cho gradient bằng 0" không tìm ra được điểm đó. Phương pháp nhân tử Lagrange (Lagrange multiplier) thêm một biến mới cho mỗi quy tắc, và sau đó cho các đạo hàm bằng 0 lại dùng được. Các điều kiện KKT mở rộng phương pháp này cho các quy tắc dạng "nhiều nhất" hoặc "ít nhất". Cả hai sẽ được dùng ở các bài sau để giải thích softmax, principal component analysis và support vector machine.

**Cần biết trước:** [[Partial Derivatives and Gradients]] · [[Jacobian, Hessian and Matrix Calculus]] · [[Taylor Series]]<br>**Đọc tiếp:** [[Entropy]] · [[Principal Component Analysis]] · [[Support Vector Machines]] · [[Convexity]]
{: .nb-path}

## Một hàng rào có chiều dài cố định {#a-fence-of-fixed-length}

Bạn có 20 m hàng rào và muốn quây một chuồng hình chữ nhật có diện tích lớn nhất. Với hai cạnh $$x$$ và $$y$$, tính bằng mét, diện tích là $$xy$$. Chuồng có hai cạnh dài bằng mỗi số này, nên $$2x + 2y = 20$$, tức là $$x + y = 10$$. Bài toán viết như sau, trong đó "maximize" là cực đại hóa (tìm giá trị lớn nhất) và "subject to" là với ràng buộc:

$$
\text{maximize } xy \quad \text{subject to} \quad x + y = 10 .
$$

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/constrained-optimization.svg" alt="" width="120" height="84">
<div markdown="1">

**Hình dạng của cái chuồng.** Chuồng nên dài và hẹp, hay vuông? Và giả sử bạn đang đứng tại một điểm của đường thẳng $$x + y = 10$$: làm sao biết được đó đã là điểm tốt nhất mà không cần thử các điểm khác?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="constrained" data-config='{"x":1}'></div>
<figcaption>Bấm nút Đi. Điểm đi dọc theo đường thẳng màu cam x + y = 10. Mỗi điểm ứng với một chuồng có hai cạnh x và y. Đường cong xanh dương đậm nối mọi chuồng có cùng diện tích với chuồng hiện tại. Mũi tên xanh dương ∇f là gradient của diện tích f = xy. Mũi tên cam ∇g là gradient của g = x + y − 10, hàm bằng 0 trên đường thẳng (độ dài mũi tên không theo tỉ lệ).</figcaption>
</figure>

Bạn thấy gì?

- **Khi đường cong xanh dương còn cắt ngang đường thẳng, bạn còn làm tốt hơn được.** Mũi tên xanh lá chỉ hướng dọc theo đường thẳng mà diện tích tăng.
- **Tại (5, 5), đường cong chỉ chạm vào đường thẳng.** Mũi tên xanh lá biến mất: không hướng nào dọc theo đường thẳng làm diện tích tăng.
- **Tại (5, 5), mũi tên xanh dương và mũi tên cam cùng hướng.** Ở các điểm khác thì không. Nhờ đó ta nhận ra được điểm tốt nhất mà không cần thử các điểm khác, và mục sau sẽ cho thấy vì sao.

Trong ví dụ này còn có một cách ngắn hơn, là **phép thế**. Ràng buộc cho $$y = 10 - x$$, nên diện tích là $$x(10 - x) = 10x - x^2$$. Đạo hàm $$10 - 2x$$ của nó bằng 0 tại $$x = 5$$, nên chuồng tốt nhất là hình vuông, $$x = y = 5$$, với diện tích 25.

Phép thế dùng được khi bạn rút được một biến từ ràng buộc. Nhiều khi việc này khó. Nếu một vector có 1000 thành phần phải có độ dài 1, rút một thành phần ra sẽ được căn bậc hai của một biểu thức chứa mọi thành phần còn lại, với hai dấu có thể có. Nếu có cả trăm ràng buộc, bạn phải giải tất cả cùng lúc. Vì vậy ta cần một phương pháp giữ nguyên ràng buộc.

## Tại điểm tối ưu, các gradient thẳng hàng {#at-the-optimum-the-gradients-line-up}

Nói chung, ta cực tiểu hóa hoặc cực đại hóa một hàm $$f(\mathbf{x})$$ của một vector $$\mathbf{x}$$ có $$n$$ thành phần, và chỉ những điểm có $$g(\mathbf{x}) = 0$$ mới được phép. Hàm $$f$$ gọi là **hàm mục tiêu** (objective). Tập các điểm có $$g = 0$$ gọi là **mặt ràng buộc** (constraint surface). Với bài toán hàng rào, $$f(x, y) = xy$$ và $$g(x, y) = x + y - 10$$, và mặt ràng buộc là một đường thẳng.

Bắt đầu với hàng rào. Dọc theo đường $$x + y = 10$$, nếu $$x$$ tăng 1 thì $$y$$ phải giảm 1. Vì vậy bạn chỉ có thể đi theo hướng $$\mathbf{d} = (1, -1)$$ hoặc hướng ngược lại. Với một bước nhỏ như vậy, mức thay đổi của $$f$$ được tính bằng tích vô hướng $$\nabla f \cdot \mathbf{d}$$ ([[Partial Derivatives and Gradients]]). Các đạo hàm riêng của $$xy$$ là $$y$$ và $$x$$, nên $$\nabla f = (y, x)$$.

- Tại $$(2, 8)$$, $$\nabla f = (8, 2)$$ và tích vô hướng là $$8 \cdot 1 + 2 \cdot (-1) = 6$$. Đi theo hướng $$\mathbf{d}$$ làm diện tích tăng, nên đây chưa phải là chuồng tốt nhất.
- Tại $$(5, 5)$$, $$\nabla f = (5, 5)$$ và tích vô hướng là $$5 - 5 = 0$$. Độ dốc bằng 0 theo cả hai hướng dọc theo đường thẳng.

Tích vô hướng bằng 0 nghĩa là góc vuông. Vậy tại chuồng tốt nhất, $$\nabla f$$ vuông góc với đường thẳng. Gradient của ràng buộc, $$\nabla g = (1, 1)$$, vuông góc với đường thẳng ở mọi điểm, vì $$(1, 1) \cdot (1, -1) = 0$$. Trong mặt phẳng, hai mũi tên cùng vuông góc với một đường thẳng thì song song với nhau.

Lập luận này cũng đúng với các ràng buộc khác. Một điểm được gọi là **khả thi** (feasible) nếu nó thỏa mãn ràng buộc. Một hướng được gọi là **tiếp tuyến** (tangent) với mặt ràng buộc tại một điểm nếu ở đó nó chạy dọc theo mặt. Ta cần hai tính chất:

1. $$\nabla g$$ vuông góc với mặt ràng buộc. Dọc theo mặt, $$g$$ luôn bằng 0, nên độ dốc $$\nabla g^\top \mathbf{d}$$ của nó bằng 0 với mọi hướng tiếp tuyến $$\mathbf{d}$$.
2. Tại điểm tốt nhất, $$\nabla f$$ cũng vuông góc với mặt. Giả sử độ dốc $$\nabla f^\top \mathbf{d}$$ của nó khác 0 với một hướng tiếp tuyến $$\mathbf{d}$$ nào đó. Khi đó một bước nhỏ theo hướng ấy làm $$f$$ lớn hơn, còn một bước nhỏ theo hướng ngược lại làm nó nhỏ hơn ([[Taylor Series]]). Cả hai bước đều ở lại trên mặt, nên điểm này không phải cực đại cũng không phải cực tiểu.

Một phương trình $$g = 0$$ bỏ đi một hướng di chuyển, nên chỉ có một hướng vuông góc với mặt, là hướng của $$\nabla g$$ (nếu $$\nabla g$$ khác 0). Vì vậy $$\nabla f$$ phải là một bội của $$\nabla g$$. Viết $$\mathbf{x}^\ast$$ cho điểm tốt nhất, còn gọi là **điểm tối ưu** (optimum):

$$
\nabla f(\mathbf{x}^\ast) = -\lambda\, \nabla g(\mathbf{x}^\ast) \quad \text{for some number } \lambda .
$$

Con số $$\lambda$$ (chữ Hy Lạp lambda) gọi là **nhân tử Lagrange** (Lagrange multiplier). Dấu trừ được chọn để công thức tiếp theo đơn giản hơn. Với bài toán hàng rào, $$(5, 5) = 5 \cdot (1, 1)$$, nên với cách chọn dấu này $$\lambda = -5$$.

Bạn cũng thấy được điều này trên các đường đồng mức của $$f$$, tức các đường cong mà trên đó $$f$$ có cùng giá trị. Tại điểm tối ưu, đường đồng mức tiếp xúc với ràng buộc: nó chạm vào mà không cắt ngang. Nếu nó cắt ngang, ràng buộc sẽ có những điểm với $$f$$ cao hơn ở một phía của đường cong và những điểm với $$f$$ thấp hơn ở phía kia, nên bạn vẫn còn làm tốt hơn được.

<figure class="nb-fig">
<svg viewBox="0 0 420 380" width="420" role="img" aria-label="Các đường đồng mức của f = xy và đường ràng buộc x + y = 10 tiếp xúc tại (5, 5), nơi hai gradient chỉ cùng một hướng">
<line class="ax" x1="40" y1="360" x2="400" y2="360"/>
<line class="ax" x1="40" y1="360" x2="40" y2="20"/>
<text class="ts tc" x="203.6" y="374">5</text>
<text class="ts" x="22" y="209.5">5</text>
<text class="ts tc" x="367.3" y="374">10</text>
<text class="ts" x="22" y="54.9">10</text>
<text class="ts" x="394" y="354">x</text>
<text class="ts" x="46" y="30">y</text>
<path class="c1" d="M66.8,20.0 L72.4,79.2 L78.1,120.9 L83.7,151.8 L89.4,175.6 L95.0,194.5 L100.7,209.9 L106.3,222.7 L112.0,233.5 L117.6,242.7 L123.3,250.6 L128.9,257.6 L134.6,263.7 L140.2,269.1 L145.8,274.0 L151.5,278.3 L157.1,282.3 L162.8,285.9 L168.4,289.1 L174.1,292.1 L179.7,294.8 L185.4,297.4 L191.0,299.7 L196.7,301.9 L202.3,303.9 L208.0,305.8 L213.6,307.6 L219.3,309.2 L224.9,310.8 L230.6,312.2 L236.2,313.6 L241.9,314.9 L247.5,316.1 L253.2,317.3 L258.8,318.4 L264.5,319.4 L270.1,320.4 L275.7,321.4 L281.4,322.3 L287.0,323.1 L292.7,324.0 L298.3,324.8 L304.0,325.5 L309.6,326.2 L315.3,326.9 L320.9,327.6 L326.6,328.2 L332.2,328.8 L337.9,329.4 L343.5,330.0 L349.2,330.6 L354.8,331.1 L360.5,331.6 L366.1,332.1 L371.8,332.6 L377.4,333.0 L383.1,333.5 L388.7,333.9 L394.4,334.3 L400.0,334.7"/>
<text class="ts" x="386.0" y="330.7">9</text>
<path class="c1" d="M87.6,20.0 L92.9,54.0 L98.2,81.9 L103.5,105.1 L108.8,124.7 L114.1,141.5 L119.4,156.1 L124.7,168.8 L130.0,180.1 L135.3,190.1 L140.6,199.0 L145.8,207.1 L151.1,214.4 L156.4,221.0 L161.7,227.0 L167.0,232.6 L172.3,237.7 L177.6,242.4 L182.9,246.7 L188.2,250.8 L193.5,254.6 L198.8,258.1 L204.1,261.4 L209.4,264.4 L214.7,267.3 L220.0,270.1 L225.3,272.6 L230.6,275.1 L235.9,277.4 L241.2,279.5 L246.4,281.6 L251.7,283.6 L257.0,285.4 L262.3,287.2 L267.6,288.9 L272.9,290.5 L278.2,292.1 L283.5,293.5 L288.8,294.9 L294.1,296.3 L299.4,297.6 L304.7,298.9 L310.0,300.1 L315.3,301.2 L320.6,302.3 L325.9,303.4 L331.2,304.4 L336.5,305.4 L341.8,306.4 L347.1,307.3 L352.3,308.2 L357.6,309.0 L362.9,309.9 L368.2,310.7 L373.5,311.5 L378.8,312.2 L384.1,313.0 L389.4,313.7 L394.7,314.4 L400.0,315.0"/>
<text class="ts" x="386.0" y="311.0">16</text>
<path class="c1 thick" d="M114.4,20.0 L119.2,40.8 L124.1,59.2 L128.9,75.5 L133.7,90.2 L138.6,103.5 L143.4,115.5 L148.3,126.4 L153.1,136.4 L157.9,145.6 L162.8,154.0 L167.6,161.9 L172.5,169.1 L177.3,175.8 L182.2,182.1 L187.0,188.0 L191.8,193.4 L196.7,198.6 L201.5,203.4 L206.4,208.0 L211.2,212.3 L216.0,216.3 L220.9,220.2 L225.7,223.8 L230.6,227.3 L235.4,230.6 L240.2,233.7 L245.1,236.7 L249.9,239.5 L254.8,242.2 L259.6,244.8 L264.5,247.3 L269.3,249.7 L274.1,252.0 L279.0,254.2 L283.8,256.3 L288.7,258.3 L293.5,260.2 L298.3,262.1 L303.2,263.9 L308.0,265.6 L312.9,267.3 L317.7,268.9 L322.5,270.5 L327.4,272.0 L332.2,273.5 L337.1,274.9 L341.9,276.2 L346.7,277.6 L351.6,278.8 L356.4,280.1 L361.3,281.3 L366.1,282.5 L371.0,283.6 L375.8,284.7 L380.6,285.8 L385.5,286.8 L390.3,287.8 L395.2,288.8 L400.0,289.8"/>
<text class="ts" x="386.0" y="285.8">25</text>
<path class="c1" d="M147.1,20.0 L151.4,33.1 L155.7,45.2 L160.0,56.4 L164.3,66.9 L168.5,76.7 L172.8,85.8 L177.1,94.4 L181.4,102.5 L185.7,110.0 L190.0,117.2 L194.3,123.9 L198.5,130.3 L202.8,136.4 L207.1,142.1 L211.4,147.5 L215.7,152.7 L220.0,157.7 L224.3,162.4 L228.5,166.9 L232.8,171.2 L237.1,175.3 L241.4,179.2 L245.7,183.0 L250.0,186.6 L254.3,190.0 L258.6,193.4 L262.8,196.6 L267.1,199.7 L271.4,202.6 L275.7,205.5 L280.0,208.3 L284.3,210.9 L288.6,213.5 L292.8,216.0 L297.1,218.4 L301.4,220.7 L305.7,222.9 L310.0,225.1 L314.3,227.2 L318.6,229.3 L322.8,231.2 L327.1,233.2 L331.4,235.0 L335.7,236.8 L340.0,238.6 L344.3,240.3 L348.6,242.0 L352.9,243.6 L357.1,245.2 L361.4,246.7 L365.7,248.2 L370.0,249.6 L374.3,251.1 L378.6,252.4 L382.9,253.8 L387.1,255.1 L391.4,256.4 L395.7,257.6 L400.0,258.8"/>
<text class="ts" x="148.7" y="32.0">36</text>
<path class="c1" d="M185.8,20.0 L189.4,28.3 L193.0,36.1 L196.7,43.6 L200.3,50.8 L203.9,57.6 L207.6,64.2 L211.2,70.5 L214.8,76.5 L218.5,82.3 L222.1,87.8 L225.7,93.1 L229.4,98.2 L233.0,103.2 L236.6,107.9 L240.2,112.5 L243.9,116.9 L247.5,121.1 L251.1,125.2 L254.8,129.2 L258.4,133.0 L262.0,136.8 L265.7,140.3 L269.3,143.8 L272.9,147.2 L276.6,150.5 L280.2,153.6 L283.8,156.7 L287.4,159.7 L291.1,162.6 L294.7,165.4 L298.3,168.1 L302.0,170.8 L305.6,173.4 L309.2,175.9 L312.9,178.3 L316.5,180.7 L320.1,183.1 L323.8,185.3 L327.4,187.5 L331.0,189.7 L334.6,191.8 L338.3,193.8 L341.9,195.8 L345.5,197.8 L349.2,199.7 L352.8,201.5 L356.4,203.4 L360.1,205.1 L363.7,206.9 L367.3,208.6 L371.0,210.2 L374.6,211.9 L378.2,213.4 L381.8,215.0 L385.5,216.5 L389.1,218.0 L392.7,219.5 L396.4,220.9 L400.0,222.3"/>
<text class="ts" x="187.4" y="32.0">49</text>
<line class="c2 thick" x1="40.0" y1="50.9" x2="367.3" y2="360.0"/>
<text class="t" x="314.4" y="308.4">x + y = 10</text>
<circle class="f2" cx="203.6" cy="205.5" r="5"/>
<line class="c1 thick" x1="203.6" y1="205.5" x2="260.0" y2="152.2"/><polygon class="f1" points="265.8,146.7 262.7,155.1 257.3,149.3"/>
<line class="c2 thick" x1="203.6" y1="205.5" x2="227.3" y2="183.1"/><polygon class="f2" points="233.1,177.6 230.0,186.0 224.5,180.2"/>
<text class="t" x="271.8" y="150.7">∇f = (5, 5)</text>
<text class="t" x="241.1" y="195.6">∇g = (1, 1)</text>
<text class="t" x="159.6" y="223.5">(5, 5)</text>
<text class="ts" x="300" y="60">đường đồng mức xy = c</text>
</svg>
<figcaption>Hình 1. Cực đại hóa f = xy trên đường thẳng x + y = 10 (màu cam). Mỗi đường cong màu xanh dương là một đường đồng mức, trên đó diện tích xy có cùng giá trị: 9, 16, 25, 36 hoặc 49. Đi dọc theo đường thẳng, f tăng dần cho đến khi đường thẳng vừa chạm đường cong xy = 25 tại (5, 5), rồi giảm dần sau đó. Tại đó, đường cong tiếp xúc với đường thẳng, nên ∇f = (y, x) = (5, 5) và ∇g = (1, 1) chỉ cùng một hướng: ∇f = 5 ∇g. (Độ dài mũi tên không theo tỉ lệ.)</figcaption>
</figure>

## Hàm Lagrange {#the-lagrangian}

Tại điểm tối ưu, hai điều phải đúng: $$\nabla f + \lambda \nabla g = 0$$ và $$g = 0$$. Có thể lấy được cả hai từ một hàm duy nhất, gọi là **hàm Lagrange** (Lagrangian):

$$
\mathcal{L}(\mathbf{x}, \lambda) = f(\mathbf{x}) + \lambda\, g(\mathbf{x}) .
$$

Cho mọi đạo hàm riêng của nó bằng 0. Ở đây $$\nabla_{\mathbf{x}}$$ là gradient chỉ theo các thành phần của $$\mathbf{x}$$:

$$
\nabla_{\mathbf{x}} \mathcal{L} = \nabla f + \lambda \nabla g = 0, \qquad \frac{\partial \mathcal{L}}{\partial \lambda} = g(\mathbf{x}) = 0 .
$$

Phương trình thứ nhất nói rằng hai gradient song song, phương trình thứ hai chính là ràng buộc. Một điểm mà mọi đạo hàm này bằng 0 gọi là **điểm dừng** (stationary point) của $$\mathcal{L}$$. Như vậy, một bài toán $$n$$ biến có ràng buộc trở thành một hệ phương trình với $$n + 1$$ biến, gồm các thành phần của $$\mathbf{x}$$ và $$\lambda$$.

Nếu có $$m$$ ràng buộc $$g_1 = 0, \dots, g_m = 0$$, mỗi ràng buộc có một nhân tử riêng, và $$\mathcal{L} = f + \sum_i \lambda_i g_i$$. Khi đó $$\nabla f$$ phải là tổng các bội của các gradient $$\nabla g_i$$.

**Quay lại bài toán hàng rào.** Ở đây $$f = xy$$ và $$g = x + y - 10$$. Ta cũng có thể viết nhân tử với dấu trừ, $$\mathcal{L} = xy - \lambda (x + y - 10)$$. Cách này tìm ra cùng một điểm, chỉ có $$\lambda$$ đổi dấu, và ở đây nó ra số dương:

1. $$\partial \mathcal{L} / \partial x = y - \lambda = 0$$, nên $$y = \lambda$$.
2. $$\partial \mathcal{L} / \partial y = x - \lambda = 0$$, nên $$x = \lambda$$.
3. $$\partial \mathcal{L} / \partial \lambda = -(x + y - 10) = 0$$, nên $$x + y = 10$$. Với $$x = y = \lambda$$, ta được $$2\lambda = 10$$ và $$\lambda = 5$$.

Vậy $$x = y = 5$$ với diện tích 25, như trước. Lần này ta không phải rút biến nào từ ràng buộc.

### Ý nghĩa của nhân tử {#what-the-multiplier-means}

Nhân tử cho biết giá trị tốt nhất thay đổi nhanh đến đâu khi ràng buộc thay đổi một chút. Giả sử bạn có thêm hàng rào, nên $$x + y = c$$ thay vì 10. Chuồng tốt nhất vẫn là hình vuông, $$x = y = c/2$$, và diện tích của nó là $$f^\ast(c) = (c/2)^2 = c^2/4$$. Đạo hàm của nó là

$$
\frac{d f^\ast}{d c} = \frac{c}{2} = 5 \quad \text{at } c = 10,
$$

đúng bằng $$\lambda$$ ta đã tìm được. Nếu $$x + y$$ tăng từ 10 lên 10.1, diện tích tăng khoảng $$5 \times 0.1 = 0.5$$ m² (chính xác là $$5.05^2 - 25 = 0.5025$$). Vậy $$\lambda$$ giống như **giá của ràng buộc**: nó cho biết thêm một mét $$x + y$$ đáng giá bao nhiêu mét vuông diện tích. Trong kinh tế học, nó được gọi là giá bóng (shadow price).

Dấu phụ thuộc vào cách viết hàm Lagrange. Với $$\mathcal{L} = f - \lambda g$$ như ở đây, tốc độ này bằng $$\lambda$$. Với $$\mathcal{L} = f + \lambda g$$, nó bằng $$-\lambda$$.

### Kiểm tra điểm dừng {#checking-a-stationary-point}

Các phương trình Lagrange đúng tại điểm tối ưu, nhưng chúng cũng có thể đúng tại các điểm khác. Chúng tìm ra cực đại, cực tiểu và cả những điểm không phải hai loại đó. Vì vậy bạn vẫn phải so sánh các điểm tìm được. Với hàng rào thì chỉ có một điểm, diện tích 25. Ở hai đầu của đường thẳng, $$(0, 10)$$ và $$(10, 0)$$, diện tích bằng 0, nên điểm đó là cực đại. Với các bài toán lồi, một lớp bài toán được mô tả trong [[Convexity]], một điểm thỏa các phương trình luôn là cực tiểu.

Lập luận này còn cần $$\nabla g \neq 0$$ tại điểm tối ưu, vì vector 0 không có hướng. Ở nơi $$\nabla g = 0$$, các phương trình có thể bỏ sót điểm tốt nhất. Vì vậy phải kiểm tra riêng những điểm như thế.

## Ba kết quả từ một phương pháp {#three-results-from-one-method}

Cùng phương pháp này cho ta ba kết quả mà các bài sau sẽ dùng. Chúng chứa những ý tưởng của các bài đó, được giải thích ngắn gọn ở đây.

### Phân phối có entropy cực đại là phân phối đều {#the-maximum-entropy-distribution-is-uniform}

Giả sử một thí nghiệm có $$K$$ kết quả có thể xảy ra, và bạn chỉ biết rằng các xác suất của chúng có tổng bằng 1. Bạn nên chọn các xác suất nào nếu không muốn ưu ái kết quả nào? Câu trả lời tự nhiên là $$1/K$$ cho mỗi kết quả, tức phân phối đều. Phương pháp Lagrange cho cùng câu trả lời khi ta hỏi phân phối nào bất định nhất.

Mức bất định được đo bằng [[Entropy]] $$H(p) = -\sum_k p_k \log p_k$$, trong đó $$p = (p_1, \dots, p_K)$$ là các xác suất và $$\log$$ là logarit tự nhiên. Với hai kết quả, $$p = (1, 0)$$ có entropy bằng 0, vì kết quả là chắc chắn (số hạng có $$p_k = 0$$ được tính là 0). Với $$p = (0.5, 0.5)$$, entropy là $$\log 2 = 0.693$$. Vậy câu hỏi là $$p$$ nào có $$H(p)$$ lớn nhất với ràng buộc $$\sum_k p_k = 1$$. Hàm Lagrange là $$\mathcal{L} = -\sum_k p_k \log p_k + \lambda \big(\sum_k p_k - 1\big)$$. Theo quy tắc đạo hàm của tích, đạo hàm của $$p_k \log p_k$$ là $$\log p_k + 1$$, nên

$$
\frac{\partial \mathcal{L}}{\partial p_k} = -\log p_k - 1 + \lambda = 0 \quad \Rightarrow \quad p_k = e^{\lambda - 1} .
$$

Giá trị $$e^{\lambda - 1}$$ giống nhau với mọi $$k$$, nên mọi $$p_k$$ đều bằng nhau. Vì tổng của chúng bằng 1, $$p_k = 1/K$$, và entropy là $$-K \cdot \tfrac1K \log \tfrac1K = \log K$$. Xác suất còn phải thỏa $$p_k \ge 0$$, mà ta đã bỏ qua điều này. Việc đó không gây hại gì, vì kết quả $$1/K$$ dù sao cũng dương.

### Softmax là một lựa chọn entropy cực đại {#softmax-is-a-maximum-entropy-choice}

Một mô hình thường cho mỗi câu trả lời có thể có một điểm số $$z_k$$, và [[Softmax|softmax]] biến các điểm số thành xác suất. Softmax cũng là lời giải của một bài toán có ràng buộc. Hãy tìm các xác suất cho điểm số trung bình cao, nhưng cũng được trải ra, để entropy cao.

Viết bằng ký hiệu: cực đại hóa $$\sum_k p_k z_k + T\, H(p)$$ trên mọi phân phối $$p$$. Số hạng đầu là điểm số trung bình. Nó lớn nhất khi câu trả lời tốt nhất có xác suất 1. Số hạng thứ hai lớn nhất khi mọi xác suất bằng nhau. Số $$T > 0$$, gọi là nhiệt độ (temperature), cho biết entropy được tính nặng đến đâu so với điểm số. Lấy hai kết quả có điểm số 1 và 0, và $$T = 1$$. Softmax cho kết quả thứ nhất xác suất $$e^1/(e^1 + e^0) = 2.718/3.718 = 0.731$$:

| $$p$$ | Điểm số trung bình | Entropy | Tổng |
| --- | --- | --- | --- |
| $$(1, 0)$$, dồn hết vào điểm cao nhất | 1 | 0 | 1 |
| $$(0.5, 0.5)$$, trải đều | 0.5 | 0.693 | 1.193 |
| $$(0.731, 0.269)$$, softmax | 0.731 | 0.582 | 1.313 |

Trong ba lựa chọn này, softmax có tổng cao nhất. Để chứng minh nó tốt nhất trong mọi lựa chọn, hãy thêm ràng buộc $$\sum_k p_k = 1$$ với một nhân tử, như ở trên. Cho đạo hàm theo $$p_k$$ bằng 0, ta được $$z_k - T(\log p_k + 1) + \lambda = 0$$. Giải ra logarit: $$\log p_k = z_k / T + \lambda / T - 1$$. Phần $$\lambda / T - 1$$ giống nhau với mọi $$k$$, nên $$p_k$$ bằng $$e^{z_k / T}$$ nhân với một thừa số chung. Ràng buộc nói rằng tổng bằng 1, nên thừa số này là một chia cho tổng của mọi $$e^{z_j / T}$$:

$$
p_k = \frac{e^{z_k / T}}{\sum_j e^{z_j / T}} .
$$

Đây là [[Softmax]] có nhiệt độ. $$T$$ nhỏ dồn gần hết xác suất vào điểm số cao nhất, còn $$T$$ lớn làm các xác suất gần bằng nhau. Cùng phép tính này được dùng trong học tăng cường (reinforcement learning), nơi mô hình học từ phần thưởng: ở đó các điểm số là phần thưởng kỳ vọng của các hành động có thể chọn. Nó cũng là một bước trong cách suy ra [[RLHF and DPO|DPO]], một phương pháp huấn luyện mô hình ngôn ngữ theo sở thích của con người.

### Hướng có phương sai lớn nhất là vector riêng đầu tiên {#the-direction-of-maximum-variance-is-the-top-eigenvector}

Hãy hình dung dữ liệu là một đám mây điểm, và xoay một mũi tên $$\mathbf{w}$$ có độ dài 1 cho tới khi đám mây trải rộng nhất dọc theo nó. Tìm hướng này là nhiệm vụ của [[Principal Component Analysis]].

Độ trải rộng được đo bằng phương sai, tức trung bình của bình phương khoảng cách tới giá trị trung bình. Phương sai của mọi thành phần và cách chúng biến thiên cùng nhau được gom vào **ma trận hiệp phương sai** (covariance matrix) $$\Sigma$$, một ma trận đối xứng. Khi đó phương sai của dữ liệu dọc theo $$\mathbf{w}$$ là $$\mathbf{w}^\top \Sigma \mathbf{w}$$. Vậy bài toán là cực đại hóa $$\mathbf{w}^\top \Sigma \mathbf{w}$$ với ràng buộc $$\mathbf{w}^\top \mathbf{w} = 1$$. Cần có ràng buộc này vì nếu không, $$\mathbf{w}$$ dài hơn sẽ luôn cho giá trị lớn hơn. Hàm Lagrange là $$\mathcal{L} = \mathbf{w}^\top \Sigma \mathbf{w} - \lambda(\mathbf{w}^\top \mathbf{w} - 1)$$. Từ bài [[Jacobian, Hessian and Matrix Calculus]], ta biết gradient của $$\mathbf{w}^\top \Sigma \mathbf{w}$$ là $$2\Sigma\mathbf{w}$$ và gradient của $$\mathbf{w}^\top \mathbf{w}$$ là $$2\mathbf{w}$$, nên

$$
\nabla_{\mathbf{w}} \mathcal{L} = 2\Sigma \mathbf{w} - 2\lambda \mathbf{w} = 0 \quad \Rightarrow \quad \Sigma \mathbf{w} = \lambda \mathbf{w} .
$$

Đây là phương trình của vector riêng, nên các điểm dừng là các [[Eigenvectors|vector riêng]] có độ dài 1 của $$\Sigma$$. Tại mỗi điểm đó, phương sai là $$\mathbf{w}^\top \Sigma \mathbf{w} = \lambda\, \mathbf{w}^\top \mathbf{w} = \lambda$$, tức trị riêng. Vậy cực đại là vector riêng ứng với **trị riêng lớn nhất**, và nhân tử là phương sai dọc theo nó.

Chẳng hạn, lấy $$\Sigma = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$$. Nhân nó với $$(1, 1)$$ được $$(3, 3)$$, và với $$(1, -1)$$ được $$(1, -1)$$. Vậy đây là các vector riêng với trị riêng 3 và 1. Đưa về độ dài 1, $$\mathbf{w} = (1, 1)/\sqrt2$$ là hướng có phương sai lớn nhất, bằng 3, và $$(1, -1)/\sqrt2$$ là hướng có phương sai nhỏ nhất, bằng 1.

## Ràng buộc bất đẳng thức và các điều kiện KKT {#inequality-constraints-and-the-kkt-conditions}

Nhiều ràng buộc không phải là phương trình mà là bất đẳng thức. Một xác suất phải ít nhất bằng 0, hay độ dài của một vector không được vượt quá một số nào đó. Hãy viết mỗi ràng buộc như vậy thành $$h_j(\mathbf{x}) \le 0$$. Chẳng hạn, $$x \le 3$$ trở thành $$x - 3 \le 0$$. Từ đây trở đi ta luôn cực tiểu hóa $$f$$. Tại điểm tối ưu, mỗi bất đẳng thức ở một trong hai trạng thái.

- **Không hoạt động** (inactive, $$h_j < 0$$): điểm nằm hẳn bên trong vùng được phép. Mọi bước nhỏ theo mọi hướng đều được phép, nên ở gần điểm này, ràng buộc coi như không tồn tại.
- **Hoạt động** (active, $$h_j = 0$$): điểm nằm trên biên, như một người đang đứng sát tường. Khi đó hướng mà $$f$$ giảm nhanh nhất, $$-\nabla f$$, có thể chỉ thẳng vào tường, nơi bạn không đi vào được. Nhưng nó không thể chỉ một phần dọc theo tường hay ngược về vùng được phép, vì khi đó một bước nhỏ được phép sẽ làm $$f$$ giảm.

Ví dụ dưới đây cho thấy cả hai trạng thái. (Ở một góc, điểm chạm vào nhiều bức tường cùng lúc. Các điều kiện tổng quát ở phía dưới bao gồm cả trường hợp đó.)

### Một ví dụ một chiều {#a-one-dimensional-example}

Cực tiểu hóa $$f(x) = (x - 2)^2$$ với ràng buộc $$x \le c$$. Ở đây $$h(x) = x - c$$. Nhân tử của một bất đẳng thức thường được gọi là $$\mu$$ (chữ Hy Lạp muy), nên hàm Lagrange là $$\mathcal{L} = (x - 2)^2 + \mu (x - c)$$. Cho đạo hàm theo $$x$$ của nó bằng 0, ta được $$2(x - 2) + \mu = 0$$. Hãy thử hai giá trị của $$c$$:

- **$$c = 3$$.** Nếu không có ràng buộc, cực tiểu nằm tại $$x = 2$$, và $$2 \le 3$$ nên điểm này được phép. Ràng buộc không hoạt động. Phương trình cho $$\mu = 0$$.
- **$$c = 1$$.** Giờ thì $$x = 2$$ không được phép. Với $$x \le 1$$, hàm số giảm khi $$x$$ tăng, nên điểm được phép tốt nhất nằm trên biên, $$x^\ast = 1$$. Ràng buộc hoạt động. Phương trình cho $$2(1 - 2) + \mu = 0$$, nên $$\mu = 2$$. Bạn có thể coi $$\mu$$ là lực của bức tường: đạo hàm $$f'(1) = -2$$ nói rằng $$f$$ giảm khi đi sang phải, và bức tường đẩy ngược lại với cùng độ mạnh.

Cũng như với hàng rào, nhân tử cho biết giá trị tốt nhất thay đổi nhanh đến đâu khi ràng buộc thay đổi. Với $$c < 2$$, giá trị tốt nhất là $$f^\ast(c) = (c - 2)^2$$, có đạo hàm $$2(c - 2)$$, bằng $$-2$$ tại $$c = 1$$. Vậy dời bức tường sang phải một lượng nhỏ $$\delta$$ làm giá trị tốt nhất giảm khoảng $$2\delta$$, và $$2$$ chính là $$\mu$$.

### Bốn điều kiện {#the-four-conditions}

**Các điều kiện Karush–Kuhn–Tucker (KKT)** gom tất cả những điều này vào một danh sách. Cực tiểu hóa $$f$$ với các phương trình $$g_i(\mathbf{x}) = 0$$ và các bất đẳng thức $$h_j(\mathbf{x}) \le 0$$, với hàm Lagrange $$\mathcal{L} = f + \sum_i \lambda_i g_i + \sum_j \mu_j h_j$$. Điểm tối ưu thỏa mãn bốn điều kiện dưới đây. Điều này cần thêm một giả thiết về các ràng buộc, giống như ở trên cần $$\nabla g \neq 0$$. Chẳng hạn, chỉ cần các gradient của mọi ràng buộc đang hoạt động độc lập tuyến tính là đủ.

1. **Điều kiện điểm dừng (stationarity):** $$\nabla f + \sum_i \lambda_i \nabla g_i + \sum_j \mu_j \nabla h_j = 0$$. Gradient của hàm Lagrange theo $$\mathbf{x}$$ bằng 0.
2. **Khả thi của bài toán gốc (primal feasibility):** $$g_i(\mathbf{x}) = 0$$ và $$h_j(\mathbf{x}) \le 0$$. Điểm này tuân theo mọi ràng buộc. ("Primal" chỉ bài toán ban đầu.)
3. **Khả thi của bài toán đối ngẫu (dual feasibility):** $$\mu_j \ge 0$$. Gradient $$\nabla h_j$$ chỉ ra ngoài vùng được phép, vì $$h_j$$ tăng theo hướng đó. Tại bức tường, $$-\nabla f = \mu_j \nabla h_j$$ cũng phải chỉ ra ngoài, nên $$\mu_j$$ không thể âm. Theo hình ảnh trên, bức tường chỉ có thể đẩy chứ không thể kéo. ("Dual" ở đây chỉ các nhân tử.)
4. **Điều kiện bù (complementary slackness):** $$\mu_j\, h_j(\mathbf{x}) = 0$$ với mỗi $$j$$. Một tích bằng 0 nếu một thừa số bằng 0. Vậy hoặc ràng buộc hoạt động ($$h_j = 0$$), hoặc nhân tử của nó bằng 0 ($$\mu_j = 0$$).

Trong ví dụ, $$c = 3$$ cho $$\mu = 0$$ và $$h = 2 - 3 = -1$$, còn $$c = 1$$ cho $$\mu = 2$$ và $$h = 0$$. Cả hai tích đều bằng 0.

Hình 2 kiểm tra các điều kiện này trên dữ liệu thật. Một mô hình tuyến tính dự đoán cân nặng của chim cánh cụt từ hai số đo, mỗi số đo có một trọng số. Loss là trung bình của bình phương sai số, $$L(\mathbf{w}) = \tfrac1n \lVert X\mathbf{w} - \mathbf{y} \rVert^2$$, trong đó $$X$$ chứa các số đo của $$n$$ con chim cánh cụt, mỗi con một hàng, và $$\mathbf{y}$$ chứa cân nặng của chúng. Ngoài ra, bình phương độ dài của vector trọng số không được vượt quá một ngân sách $$c$$, nên $$h(\mathbf{w}) = \lVert \mathbf{w} \rVert^2 - c \le 0$$.

Với $$A = X^\top X / n$$ và $$\mathbf{b} = X^\top \mathbf{y} / n$$, gradient của loss là $$2A\mathbf{w} - 2\mathbf{b}$$ và gradient của $$h$$ là $$2\mathbf{w}$$. Vậy điều kiện điểm dừng là $$2A\mathbf{w} - 2\mathbf{b} + 2\mu\mathbf{w} = 0$$. Giải ra các trọng số, ta được $$\mathbf{w} = (A + \mu I)^{-1}\mathbf{b}$$. $$\mu$$ càng lớn thì vector trọng số càng ngắn, và ta chọn $$\mu$$ sao cho $$\lVert \mathbf{w} \rVert^2$$ đúng bằng $$c$$. Nếu các trọng số ứng với $$\mu = 0$$ đã nằm trong ngân sách, ta giữ nguyên chúng.

<figure class="nb-fig">
<img src="/assets/img/notebook/constrained-optimization-penguins.png" alt="Ba ô hình. a: các đường đồng mức hình elip màu xám của một loss bình phương tối thiểu theo hai trọng số, một hình tròn màu cam bán kính 0.4 biểu diễn ràng buộc, và điểm tối ưu có ràng buộc trên mép hình tròn, nơi một đường đồng mức màu xanh dương vừa chạm đường tròn; tại điểm đó một mũi tên xanh dương (gradient của loss) chỉ vào trong hình tròn và một mũi tên cam (gradient của ràng buộc) chỉ ra ngoài, trên cùng một đường thẳng; một đường cong nét đứt đi từ gốc tọa độ qua điểm tối ưu tới điểm cực tiểu không ràng buộc nằm ngoài hình tròn. b: loss tốt nhất đạt được theo ngân sách c, giảm dốc rồi phẳng ra tại c = 0.46, với một tiếp tuyến nét đứt có độ dốc −0.62 tại c = 0.16. c: nhân tử μ từ các điều kiện KKT theo c, là một đường cong màu đen giảm từ khoảng 10 về 0 tại c = 0.46, với các chấm cam là độ dốc đo bằng số nằm đúng trên đường cong." loading="lazy">
<figcaption>Hình 2. Một mô hình tuyến tính cho dữ liệu chim cánh cụt với ngân sách c cho bình phương độ dài của vector trọng số. (a) Hai trục là hai trọng số. Các đường cong xám nối các trọng số có cùng loss, và hình tròn màu cam chứa các trọng số được phép. Điểm tốt nhất được phép là nơi một đường đồng mức lần đầu chạm vào hình tròn, và ở đó hai gradient lại nằm trên cùng một đường thẳng. (b) Loss tốt nhất ứng với mỗi ngân sách. Đường nét đứt là tiếp tuyến tại c = 0.16. Độ dốc của nó là −μ, nên μ cho biết loss giảm bao nhiêu khi ngân sách lớn hơn một chút. (c) Nhân tử μ ứng với mỗi ngân sách. Từ c = 0.46 trở đi, ràng buộc không hoạt động và μ bằng 0. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Gorman, Williams và Fraser (2014), chim cánh cụt quần đảo Palmer, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Đối ngẫu {#duality}

Đôi khi khó tìm được giá trị tốt nhất, nhưng hàm Lagrange có thể cho ta một con số mà giá trị tốt nhất không thể thấp hơn. Tìm con số lớn nhất như vậy là một bài toán thứ hai, gọi là bài toán đối ngẫu. Ở mục sau, bài toán này hóa ra hữu ích hơn bài toán ban đầu.

**Một ví dụ.** Cực tiểu hóa $$x^2$$ với ràng buộc $$x \ge 1$$. Đáp án là 1, tại $$x = 1$$. Giả sử bạn chưa biết nó. Viết theo dạng ở trên, ràng buộc là $$h = 1 - x \le 0$$.

1. Bỏ ràng buộc và thêm một cái giá $$\mu \ge 0$$ cho việc vi phạm nó: cực tiểu hóa hàm Lagrange $$x^2 + \mu(1 - x)$$ trên mọi $$x$$.
2. Tại mọi điểm được phép, $$1 - x \le 0$$, nên số hạng thêm vào bằng 0 hoặc âm, và ở đó hàm mới nhiều nhất bằng $$x^2$$. Vì vậy tại $$x = 1$$ nó nhiều nhất bằng 1. Giá trị nhỏ nhất của nó trên mọi $$x$$ không vượt quá giá trị đó, nên không thể lớn hơn đáp án thật.
3. Đạo hàm $$2x - \mu$$ bằng 0 tại $$x = \mu/2$$. Giá trị tại đó, xét theo cái giá, là $$q(\mu) = \mu^2/4 + \mu - \mu^2/2 = \mu - \mu^2/4$$.

Vậy mỗi cái giá cho một mức sàn, tức một con số mà đáp án thật không thể thấp hơn:

| $$\mu$$ | Mức sàn $$q(\mu)$$ |
| --- | --- |
| 0 | 0 |
| 1 | 0.75 |
| 2 | 1 |
| 3 | 0.75 |

Mức sàn cao nhất là 1, tại $$\mu = 2$$, và ở đây nó đúng bằng đáp án thật. Giá trị $$\mu = 2$$ này cũng là nhân tử trong các điều kiện KKT: điều kiện điểm dừng là $$2x - \mu = 0$$, và $$x = 1$$.

**Tổng quát.** Chọn các nhân tử cố định và cực tiểu hóa hàm Lagrange trên mọi $$\mathbf{x}$$, không có ràng buộc nào. Kết quả chỉ phụ thuộc vào các nhân tử và gọi là **hàm đối ngẫu** (dual function)

$$
q(\lambda, \mu) = \min_{\mathbf{x}} \mathcal{L}(\mathbf{x}, \lambda, \mu) .
$$

Với mọi $$\lambda$$ và mọi $$\mu \ge 0$$, giá trị của $$q$$ là một mức sàn: $$f$$ không thấp hơn nó tại bất kỳ điểm khả thi nào. Điều này gọi là **đối ngẫu yếu** (weak duality). Tìm mức sàn cao nhất là **bài toán đối ngẫu** (dual problem), còn bài toán ban đầu gọi là **bài toán gốc** (primal problem). Giá trị tốt nhất $$d^\ast$$ của bài toán đối ngẫu không bao giờ lớn hơn giá trị tốt nhất $$p^\ast$$ của bài toán gốc. Hiệu $$p^\ast - d^\ast$$ gọi là **khoảng cách đối ngẫu** (duality gap). Trong ví dụ, cả hai đều bằng 1, nên khoảng cách bằng 0.

<details class="nb-more" markdown="1">
<summary markdown="span">Chứng minh, và bài toán đối ngẫu viết đầy đủ</summary>

**Đối ngẫu yếu.** Cho $$\tilde{\mathbf{x}}$$ là một điểm khả thi bất kỳ và $$\mu \ge 0$$, nghĩa là mọi $$\mu_j \ge 0$$. Tại một điểm khả thi, $$g_i(\tilde{\mathbf{x}}) = 0$$, nên các số hạng chứa $$\lambda_i$$ bằng 0. Và $$h_j(\tilde{\mathbf{x}}) \le 0$$, nên $$\mu_j h_j(\tilde{\mathbf{x}}) \le 0$$. Vì $$q$$ là giá trị nhỏ nhất trên mọi điểm, nó không vượt quá giá trị tại $$\tilde{\mathbf{x}}$$:

$$
q(\lambda, \mu) \le \mathcal{L}(\tilde{\mathbf{x}}, \lambda, \mu) = f(\tilde{\mathbf{x}}) + \sum_j \mu_j h_j(\tilde{\mathbf{x}}) \le f(\tilde{\mathbf{x}}) .
$$

Vậy giá trị của $$q$$, với các nhân tử bất kỳ như trên, không bao giờ lớn hơn giá trị của $$f$$ tại một điểm khả thi bất kỳ. Điều đó cũng đúng với giá trị lớn nhất của $$q$$. Viết đầy đủ, bài toán đối ngẫu là $$d^\ast = \max_{\lambda,\, \mu \ge 0} q(\lambda, \mu)$$, và ta vừa chứng minh $$d^\ast \le p^\ast$$.

Với $$\mathbf{x}$$ cố định, hàm Lagrange là một hàm tuyến tính theo các nhân tử cộng với một hằng số. Hàm đối ngẫu là giá trị nhỏ nhất của nhiều hàm như vậy, mà giá trị nhỏ nhất của các đường thẳng hay mặt phẳng luôn uốn xuống: nó là hàm lõm (concave). Một hàm lõm không có cực đại cục bộ nào thấp hơn một cực đại khác. Vì vậy bài toán đối ngẫu có tính chất tốt này, kể cả khi bài toán gốc không có.

</details>

**Đối ngẫu mạnh (strong duality).** Với một số bài toán, khoảng cách luôn bằng 0, $$d^\ast = p^\ast$$. Điều này đúng khi có đủ hai điều kiện. Thứ nhất, bài toán là [[Convexity|lồi]]: $$f$$ và mọi $$h_j$$ là hàm lồi, hiểu nôm na là có dạng cái bát, và mọi $$g_i$$ là hàm tuyến tính cộng một hằng số. Thứ hai, có một điểm mà mọi $$g_i = 0$$ và mọi $$h_j < 0$$, nhỏ hơn hẳn 0. Đây gọi là điều kiện Slater. Với các bài toán như vậy, mọi điểm thỏa các điều kiện KKT đều là điểm tối ưu.

Ví dụ ở trên là một bài toán như vậy: $$x^2$$ là hàm lồi, $$1 - x$$ là hàm tuyến tính cộng một hằng số, và tại $$x = 2$$ ràng buộc nhỏ hơn hẳn 0.

## Bài toán đối ngẫu của SVM chỉ cần tích vô hướng {#the-svm-dual-only-needs-dot-products}

Một [[Support Vector Machines|support vector machine]] (SVM) tách hai lớp (class) điểm. Mỗi điểm $$\mathbf{x}_i$$ có một nhãn $$y_i$$, bằng $$+1$$ với lớp này và $$-1$$ với lớp kia. Mô hình là ranh giới $$\mathbf{w}^\top \mathbf{x} + b = 0$$: một đường thẳng trong hai chiều, một mặt phẳng trong ba chiều, và nói chung là một **siêu phẳng** (hyperplane). Ở một phía $$\mathbf{w}^\top \mathbf{x} + b$$ dương, ở phía kia âm. SVM **lề cứng** (hard-margin) giả sử rằng hai lớp có thể tách rời hoàn toàn, và tìm ranh giới có dải trống rộng nhất xung quanh:

$$
\min_{\mathbf{w}, b} \ \tfrac12 \lVert \mathbf{w} \rVert^2 \quad \text{subject to} \quad y_i(\mathbf{w}^\top \mathbf{x}_i + b) \ge 1, \quad i = 1, \dots, n .
$$

Với điểm có $$y_i = +1$$, ràng buộc nói rằng $$\mathbf{w}^\top \mathbf{x}_i + b \ge 1$$, và với điểm có $$y_i = -1$$, nó nói rằng $$\mathbf{w}^\top \mathbf{x}_i + b \le -1$$. Vậy mọi điểm đều nằm đúng phía của nó, và không điểm nào nằm trong dải mà $$\mathbf{w}^\top \mathbf{x} + b$$ ở giữa $$-1$$ và $$1$$. Dải này là **lề** (margin). Đi một đơn vị theo hướng của $$\mathbf{w}$$ làm $$\mathbf{w}^\top \mathbf{x}$$ tăng $$\lVert \mathbf{w} \rVert$$, nên để đi từ $$-1$$ đến $$1$$ bạn cần quãng đường $$2/\lVert \mathbf{w} \rVert$$. Đây là bề rộng của lề. $$\mathbf{w}$$ càng ngắn thì lề càng rộng, vì vậy ta cực tiểu hóa $$\lVert \mathbf{w} \rVert^2$$. Thừa số $$\tfrac12$$ không làm thay đổi $$\mathbf{w}$$ tốt nhất và giúp đạo hàm đơn giản hơn.

Mỗi điểm cho một ràng buộc, và mỗi ràng buộc có một nhân tử riêng, ở đây gọi là $$\alpha_i \ge 0$$. Lập bài toán đối ngẫu như ở mục trước: cực tiểu hóa hàm Lagrange theo $$\mathbf{w}$$ và $$b$$. Cực tiểu nằm tại $$\mathbf{w} = \sum_i \alpha_i y_i \mathbf{x}_i$$, một tổng các bội của các điểm dữ liệu. Thay vào, ta còn lại một bài toán chỉ có các ẩn $$\alpha_i$$. Trong đó dữ liệu chỉ xuất hiện trong các tích vô hướng $$\mathbf{x}_i^\top \mathbf{x}_j$$ giữa hai điểm.

<details class="nb-more" markdown="1">
<summary markdown="span">Từ bài toán lề tới bài toán đối ngẫu, từng bước</summary>

Viết theo dạng "nhiều nhất bằng 0", ràng buộc thứ $$i$$ là $$1 - y_i(\mathbf{w}^\top \mathbf{x}_i + b) \le 0$$. Với các nhân tử $$\alpha_i \ge 0$$, hàm Lagrange là

$$
\mathcal{L} = \tfrac12 \lVert \mathbf{w} \rVert^2 + \sum_i \alpha_i \big(1 - y_i(\mathbf{w}^\top \mathbf{x}_i + b)\big) .
$$

Để cực tiểu hóa theo $$\mathbf{w}$$ và $$b$$, cho cả hai đạo hàm bằng 0:

$$
\nabla_{\mathbf{w}} \mathcal{L} = \mathbf{w} - \sum_i \alpha_i y_i \mathbf{x}_i = 0 \quad \Rightarrow \quad \mathbf{w} = \sum_i \alpha_i y_i \mathbf{x}_i ,
$$

$$
\frac{\partial \mathcal{L}}{\partial b} = -\sum_i \alpha_i y_i = 0 .
$$

Thay cả hai kết quả vào hàm Lagrange. Phần thứ hai của nó là $$\sum_i \alpha_i - \sum_i \alpha_i y_i \mathbf{w}^\top \mathbf{x}_i - b \sum_i \alpha_i y_i$$. Số hạng cuối bằng 0 theo kết quả thứ hai. Theo kết quả thứ nhất, $$\sum_i \alpha_i y_i \mathbf{w}^\top \mathbf{x}_i = \mathbf{w}^\top \mathbf{w} = \lVert \mathbf{w} \rVert^2$$. Vậy phần còn lại là $$\sum_i \alpha_i + \tfrac12 \lVert \mathbf{w} \rVert^2 - \lVert \mathbf{w} \rVert^2 = \sum_i \alpha_i - \tfrac12 \lVert \mathbf{w} \rVert^2$$. Viết $$\lVert \mathbf{w} \rVert^2$$ ra bằng tổng của $$\mathbf{w}$$, ta được bài toán đối ngẫu

$$
\max_{\alpha \ge 0} \ \sum_i \alpha_i - \frac12 \sum_i \sum_j \alpha_i \alpha_j\, y_i y_j\, \mathbf{x}_i^\top \mathbf{x}_j \quad \text{subject to} \quad \sum_i \alpha_i y_i = 0 .
$$

</details>

Bài về support vector machine dùng hai hệ quả sau.

- **Chỉ vài điểm có vai trò.** Theo điều kiện bù, $$\alpha_i > 0$$ chỉ có thể xảy ra nếu ràng buộc của điểm $$i$$ hoạt động, $$y_i(\mathbf{w}^\top \mathbf{x}_i + b) = 1$$. Điểm như vậy nằm đúng trên mép của lề. Các điểm có $$\alpha_i > 0$$ gọi là **vector hỗ trợ** (support vector). Mọi điểm khác có $$\alpha_i = 0$$ và không đóng góp gì vào tổng cho $$\mathbf{w}$$. Bạn có thể di chuyển chúng, miễn là chúng vẫn ở ngoài lề và đúng phía, và ranh giới vẫn giữ nguyên.
- **Kernel.** Phép dự đoán cũng chỉ cần các tích vô hướng, vì $$\mathbf{w}^\top \mathbf{x} = \sum_i \alpha_i y_i\, \mathbf{x}_i^\top \mathbf{x}$$. Vì vậy bạn có thể thay mọi tích vô hướng bằng một hàm khác $$k(\mathbf{x}_i, \mathbf{x}_j)$$, gọi là **kernel**, là tích vô hướng của một số đặc trưng mới của hai điểm. Với các điểm trong mặt phẳng, $$k(\mathbf{x}, \mathbf{z}) = (\mathbf{x}^\top \mathbf{z})^2$$ là tích vô hướng của các đặc trưng $$(x_1^2, \sqrt2\, x_1 x_2, x_2^2)$$ và các đặc trưng tương tự của $$\mathbf{z}$$. Với $$\mathbf{x} = (1, 2)$$ và $$\mathbf{z} = (3, 1)$$, cả hai cách đều cho 25: $$(3 + 2)^2$$, và $$1 \cdot 9 + 2\sqrt2 \cdot 3\sqrt2 + 4 \cdot 1$$. Khi đó ranh giới là một đường cong trong mặt phẳng ban đầu, và bạn không bao giờ phải tính các đặc trưng. Cách làm này gọi là kernel trick.

<details class="nb-more" markdown="1">
<summary markdown="span">Thử tính tay: đường nào tách $$(1, 1)$$ khỏi $$(-1, -1)$$ với lề rộng nhất?</summary>

Lấy $$\mathbf{x}_1 = (1, 1)$$ với $$y_1 = +1$$ và $$\mathbf{x}_2 = (-1, -1)$$ với $$y_2 = -1$$.

1. Ràng buộc $$\alpha_1 y_1 + \alpha_2 y_2 = 0$$ trở thành $$\alpha_1 - \alpha_2 = 0$$, nên hai nhân tử bằng nhau. Gọi chúng là $$\alpha$$.
2. Các tích vô hướng là $$\mathbf{x}_1^\top \mathbf{x}_1 = \mathbf{x}_2^\top \mathbf{x}_2 = 2$$ và $$\mathbf{x}_1^\top \mathbf{x}_2 = -2$$. Nhân với các nhãn, cả bốn số hạng $$y_i y_j \mathbf{x}_i^\top \mathbf{x}_j$$ đều bằng $$2$$. Vậy tổng kép là $$8\alpha^2$$, và hàm mục tiêu đối ngẫu là $$2\alpha - \tfrac12 \cdot 8\alpha^2 = 2\alpha - 4\alpha^2$$.
3. Đạo hàm $$2 - 8\alpha$$ của nó bằng 0 tại $$\alpha = 1/4$$, nơi giá trị là $$\tfrac12 - \tfrac14 = \tfrac14$$.
4. Các trọng số là $$\mathbf{w} = \tfrac14 (1, 1) - \tfrac14 (-1, -1) = (\tfrac12, \tfrac12)$$. Điểm thứ nhất nằm trên mép của lề, nên $$\mathbf{w}^\top \mathbf{x}_1 + b = 1 + b = 1$$, từ đó $$b = 0$$.

Vậy ranh giới là $$\tfrac12 x_1 + \tfrac12 x_2 = 0$$, tức đường thẳng $$x_2 = -x_1$$. Để kiểm tra, giá trị bài toán gốc $$\tfrac12 \lVert \mathbf{w} \rVert^2 = \tfrac12 \cdot \tfrac12 = \tfrac14$$ bằng giá trị đối ngẫu, nên khoảng cách đối ngẫu bằng 0. Bề rộng lề là $$2/\lVert \mathbf{w} \rVert = 2\sqrt2$$, đúng bằng khoảng cách giữa hai điểm. Không dải nào ở giữa chúng có thể rộng hơn.

</details>

## Ràng buộc trong học máy hiện đại {#constraints-in-modern-ml}

Học sâu chủ yếu dùng một số hạng phạt được cộng thêm thay vì một ràng buộc chặt. Các ý tưởng của bài này vẫn xuất hiện ở nhiều nơi. Hai ví dụ cuối dùng các thuật ngữ của những bài sau.

- **Số hạng phạt hoạt động như một nhân tử.** [[Regularization]] thường cộng vào loss một số hạng phạt cho các trọng số lớn và cực tiểu hóa $$L(\theta) + \lambda \lVert \theta \rVert^2$$, trong đó $$\theta$$ chứa mọi trọng số. Hãy so sánh với việc cực tiểu hóa $$L$$ với ràng buộc $$\lVert \theta \rVert^2 \le r$$. Hàm Lagrange của bài toán đó chính là hàm này trừ đi hằng số $$\lambda r$$, và hằng số này không làm đổi vị trí của cực tiểu. Vì vậy với một loss lồi, mỗi $$\lambda$$ cho lời giải ứng với một ngân sách $$r$$ nào đó. Độ mạnh $$\lambda$$ của số hạng phạt thường gọi là weight decay. Chọn nó là chọn cái giá thay vì chọn ngân sách.
- **Giữ mô hình mới ở gần mô hình cũ.** Trong học tăng cường, quy tắc mà mô hình dùng để chọn hành động gọi là policy. Các phương pháp trust region ([[Policy Gradients]]) cải thiện policy với ràng buộc là nó phải ở gần policy cũ. Khoảng cách được đo bằng KL divergence, một con số cho biết hai phân phối khác nhau đến đâu. [[RLHF and DPO|RLHF]], phương pháp huấn luyện mô hình ngôn ngữ từ phản hồi của con người, dùng một số hạng phạt KL thay cho ràng buộc. Hệ số đứng trước số hạng phạt này đóng vai trò của nhân tử, và một số phương pháp điều chỉnh nó trong lúc huấn luyện cho đến khi khoảng cách có độ lớn mong muốn.
- **Phép chiếu (projection).** Với các ràng buộc đơn giản, bạn có thể đi một bước gradient bình thường rồi đi tới điểm khả thi gần nhất. Việc này gọi là phép chiếu. Nếu vector trọng số phải có độ dài nhiều nhất bằng 1 và một bước kết thúc tại $$(3, 4)$$, có độ dài 5, thì điểm khả thi gần nhất là $$(3, 4)/5 = (0.6, 0.8)$$. Tìm điểm khả thi gần nhất cũng là một bài toán có ràng buộc, và các điều kiện KKT cho ra đáp án này.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Dùng nhân tử Lagrange để cực tiểu hóa $$x^2 + y^2$$ với ràng buộc $$x + 2y = 5$$.</summary>

Hàm Lagrange là $$\mathcal{L} = x^2 + y^2 + \lambda(x + 2y - 5)$$. Cho các đạo hàm bằng 0, ta được $$2x + \lambda = 0$$ và $$2y + 2\lambda = 0$$, nên $$x = -\lambda/2$$ và $$y = -\lambda$$. Thay cả hai vào ràng buộc: $$-\lambda/2 - 2\lambda = -5\lambda/2 = 5$$, nên $$\lambda = -2$$. Điểm cần tìm là $$(1, 2)$$ và giá trị là $$1 + 4 = 5$$. Đó là cực tiểu: $$x^2 + y^2$$ là bình phương khoảng cách tới gốc tọa độ, và nó tăng không giới hạn theo cả hai phía của đường thẳng. Để kiểm tra các gradient, $$\nabla f = (2x, 2y) = (2, 4)$$ bằng 2 lần $$\nabla g = (1, 2)$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao tại điểm tối ưu có ràng buộc, $$\nabla f$$ phải là bội của $$\nabla g$$?</summary>

$$\nabla g$$ vuông góc với mặt ràng buộc. Nếu $$\nabla f$$ không vuông góc với mặt đó, $$f$$ sẽ có độ dốc theo một hướng nào đó dọc theo mặt. Khi đó bạn có thể dịch một chút theo hướng ấy hoặc hướng ngược lại, vẫn ở điểm khả thi mà làm $$f$$ tốt hơn. Vậy tại điểm tối ưu, cả hai gradient đều vuông góc với mặt, nghĩa là chúng song song với nhau (xem [Tại điểm tối ưu, các gradient thẳng hàng](#at-the-optimum-the-gradients-line-up)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn giải hệ phương trình Lagrange và tìm được một điểm dừng. Có thể kết luận đó là điểm cực tiểu không?</summary>

Không. Các phương trình đúng tại cực đại và cực tiểu, và cả tại những điểm không phải hai loại đó. Trong ví dụ về ma trận hiệp phương sai, cả hai vector riêng đều thỏa chúng, nhưng một cái là cực đại, cái kia là cực tiểu. Bạn phải so sánh các điểm tìm được. Chỉ với bài toán lồi ([[Convexity]]), bạn mới chắc chắn rằng điểm đó là cực tiểu.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong bài toán hàng rào, nhân tử là $$\lambda = 5$$. Không cần giải lại, nếu $$x + y$$ được phép bằng 10.2 thay vì 10 thì diện tích tăng thêm khoảng bao nhiêu?</summary>

Nhân tử cho biết diện tích tốt nhất tăng nhanh đến đâu theo $$c = x + y$$: $$df^\ast/dc = 5$$. Vậy diện tích tăng khoảng $$5 \times 0.2 = 1$$ m². Để kiểm tra, chuồng tốt nhất chính xác có cạnh 5.1, và $$5.1^2 - 25 = 1.01$$ m².

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Sau khi huấn luyện một SVM lề cứng, bạn xóa một điểm huấn luyện có nhân tử $$\alpha_i = 0$$ rồi huấn luyện lại. Điều gì thay đổi?</summary>

Không có gì thay đổi. Điểm đó không đóng góp gì vào $$\mathbf{w} = \sum_i \alpha_i y_i \mathbf{x}_i$$ hay vào điều kiện $$\sum_i \alpha_i y_i = 0$$, vì $$\alpha_i$$ của nó bằng 0. Vì vậy khi không có nó, $$\mathbf{w}$$, $$b$$ cũ và các nhân tử còn lại vẫn thỏa mọi điều kiện KKT. Bài toán này lồi, nên một điểm thỏa các điều kiện đó chính là lời giải. Chỉ các vector hỗ trợ, tức các điểm có $$\alpha_i > 0$$, quyết định ranh giới.

</details>

## Tìm hiểu thêm {#learn-more}

- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 7 (Continuous Optimization), mục 7.2 về tối ưu có ràng buộc và nhân tử Lagrange.
- [Boyd & Vandenberghe, Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/): chương 5 (Duality), về hàm Lagrange, bài toán đối ngẫu và các điều kiện KKT.
- [CS229 lecture notes](https://cs229.stanford.edu/main_notes.pdf): chương về Support Vector Machine, mục về đối ngẫu Lagrange (Lagrange duality).

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Dữ liệu là 342 con chim cánh cụt Palmer. Mô hình dự đoán cân nặng tính bằng kg từ chiều dài vây và chiều dài mỏ, cả hai đã chuẩn hóa (dời và co giãn để có trung bình 0 và độ lệch chuẩn 1). Tương quan giữa hai chiều dài là 0.66. Ràng buộc là ‖w‖² ≤ c. (a) Cực tiểu không ràng buộc w = (0.68, 0.03) nằm ngoài ngân sách c = 0.16. Điểm tối ưu có ràng buộc w\* = (0.37, 0.14) là nơi một đường đồng mức lần đầu chạm đường tròn bán kính √0.16 = 0.4. Tại đó ∇L và ∇h ngược chiều nhau: ∇L = −μ∇h với μ = 0.62, chính là điều kiện điểm dừng. Đường cong nét đứt nối các điểm tối ưu ứng với mọi ngân sách.

(b) Loss tốt nhất f\*(c) có độ dốc −μ tại c = 0.16: tăng ngân sách lên 0.17 làm loss giảm 0.0059 kg², xấp xỉ 0.62 × 0.01.

(c) Nhân tử tính từ các điều kiện KKT (màu đen) khớp với độ dốc −df\*/dc đo từ loss tại hai ngân sách gần nhau (các chấm), với sai lệch không quá 2·10⁻⁷. Lời giải không ràng buộc có ‖w‖² = 0.46. Với các ngân sách lớn hơn, ràng buộc không hoạt động, nên μ = 0 theo điều kiện bù. Ridge regression là bình phương tối thiểu có cộng thêm số hạng phạt μ‖w‖² vào loss, trong đó μ thường được viết là λ. Nó cho cùng các trọng số.

</div>
