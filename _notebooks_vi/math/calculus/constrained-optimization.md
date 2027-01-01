---
title: Constrained Optimization and Lagrange Multipliers
subtitle: "Tối ưu có ràng buộc và nhân tử Lagrange"
updated: 2027-01-01
order: 6
tags: [calculus, optimization]
aliases: [Lagrange Multipliers]
---

> **Vì sao quan trọng?** Rất nhiều bài toán có dạng "làm cho cái này nhỏ nhất có thể, nhưng phải tuân theo các luật sau": một hướng có độ dài đơn vị với phương sai lớn nhất, một vector xác suất có tổng bằng 1, một bộ phân loại thỏa mãn mọi ràng buộc về lề. Nhân tử Lagrange (Lagrange multiplier) biến những bài toán có ràng buộc như vậy thành bài toán quen thuộc "cho gradient bằng 0", các điều kiện KKT mở rộng cách làm đó sang ràng buộc bất đẳng thức, và bài toán đối ngẫu mà chúng dẫn tới là nền tảng của Support Vector Machine (SVM) và kernel trick.

**Cần biết trước:** [[Partial Derivatives and Gradients]] · [[Jacobian, Hessian and Matrix Calculus]] · [[Taylor Series]]<br>**Đọc tiếp:** [[Entropy]] · [[Principal Component Analysis]] · [[Support Vector Machines]] · [[Convexity]]
{: .nb-path}

## Một hàng rào có chiều dài cố định {#a-fence-of-fixed-length}

Bạn có 20 m hàng rào và muốn quây một chuồng hình chữ nhật có diện tích lớn nhất. Với hai cạnh $$x$$ và $$y$$, bài toán là

$$
\text{maximize } xy \quad \text{subject to} \quad x + y = 10 .
$$

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/constrained-optimization.svg" alt="" width="120" height="84">
<div markdown="1">

**Hình dạng của cái chuồng.** Chuồng nên dài và hẹp, hay vuông? Và giả sử bạn đang đứng tại một điểm của đường thẳng $$x + y = 10$$: làm sao biết được, mà không cần thử các điểm khác, rằng không thể làm tốt hơn nữa?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="constrained" data-config='{"x":1}'></div>
<figcaption>Bấm nút Đi. Điểm đi dọc theo đường thẳng màu cam x + y = 10. Đường cong xanh dương đậm nối mọi khu chuồng có cùng diện tích với khu hiện tại. Mũi tên xanh dương là ∇f, mũi tên cam là ∇g (độ dài mũi tên không theo tỉ lệ).</figcaption>
</figure>

Bạn thấy gì?

- **Khi đường cong xanh dương còn cắt ngang đường thẳng, bạn còn làm tốt hơn được.** Mũi tên xanh lá chỉ hướng cần trượt.
- **Tại (5, 5), đường cong chỉ chạm vào đường thẳng.** Mũi tên xanh lá đã biến mất.
- **Đúng lúc đó, hai mũi tên cùng hướng.** Đây là phép thử ta cần tìm, và nó dùng được cho mọi ràng buộc.

Ở đây bạn có thể **thế** vào: $$y = 10 - x$$, nên diện tích là $$x(10 - x) = 10x - x^2$$. Đạo hàm $$10 - 2x$$ bằng 0 tại $$x = 5$$, nên chuồng tốt nhất là hình vuông, $$x = y = 5$$, với diện tích 25.

Cách thế chỉ dùng được khi bạn rút được một biến từ ràng buộc. Thường thì không làm được: "$$w$$ có độ dài đơn vị" trong 1000 chiều, hay "các xác suất có tổng bằng 1 và không cái nào âm", hay cả trăm ràng buộc về lề cùng lúc. Ta cần một cách làm giữ nguyên ràng buộc như vốn có.

## Tại điểm tối ưu, các gradient thẳng hàng {#at-the-optimum-the-gradients-line-up}

Viết bài toán ở dạng chuẩn: cực tiểu hóa (hoặc cực đại hóa) $$f(\mathbf{x})$$ với $$\mathbf{x} \in \mathbb{R}^n$$, thỏa mãn $$g(\mathbf{x}) = 0$$. Ở đây $$f$$ là **hàm mục tiêu** (objective), còn tập các điểm có $$g = 0$$ là **mặt ràng buộc** (constraint surface). Với bài toán hàng rào, $$g(x, y) = x + y - 10$$ và mặt ràng buộc là một đường thẳng.

Bắt đầu với hàng rào. Dọc theo đường $$x + y = 10$$, bạn chỉ có thể đi theo hướng $$\mathbf{d} = (1, -1)$$ hoặc hướng ngược lại. Độ dốc của $$f = xy$$ theo hướng đó là $$\nabla f \cdot \mathbf{d}$$, với $$\nabla f = (y, x)$$.

- Tại $$(2, 8)$$, $$\nabla f = (8, 2)$$ và độ dốc là $$8 - 2 = 6$$. Trượt dọc theo đường làm diện tích tăng, nên đây chưa phải là chuồng tốt nhất.
- Tại $$(5, 5)$$, $$\nabla f = (5, 5)$$ và độ dốc là $$5 - 5 = 0$$. Trượt về hướng nào cũng không được thêm gì ở bậc nhất.

Vậy tại chuồng tốt nhất, $$\nabla f$$ vuông góc với đường thẳng. Gradient của ràng buộc, $$\nabla g = (1, 1)$$, thì vuông góc với đường thẳng ở mọi điểm. Hai mũi tên cùng vuông góc với một đường thẳng thì phải song song với nhau.

Lập luận này dùng được cho mọi ràng buộc. Nó dựa trên hai tính chất của [[Gradient|gradient]]. (Một điểm hay một bước đi được gọi là **khả thi** (feasible) nếu nó thỏa mãn ràng buộc.)

1. $$\nabla g$$ vuông góc với mặt ràng buộc. Di chuyển dọc theo mặt thì giữ nguyên $$g = 0$$, nên thay đổi bậc nhất $$\nabla g^\top \mathbf{d}$$ bằng 0 với mọi hướng $$\mathbf{d}$$ tiếp tuyến với mặt.
2. Nếu $$\nabla f$$ có thành phần nào nằm dọc theo mặt, bạn có thể trượt theo hướng đó (hoặc hướng ngược lại), vẫn thỏa ràng buộc, và làm $$f$$ thay đổi ở bậc nhất ([[Taylor Series]]). Vì vậy tại một điểm tối ưu có ràng buộc, $$\nabla f$$ **không có thành phần tiếp tuyến**.

Một vector vuông góc với mặt thì là bội của $$\nabla g$$. Vậy tại điểm tối ưu

$$
\nabla f(\mathbf{x}^\ast) = -\lambda\, \nabla g(\mathbf{x}^\ast) \quad \text{for some number } \lambda .
$$

Dấu chỉ là quy ước; con số $$\lambda$$ là **nhân tử Lagrange** (Lagrange multiplier). Về hình học: đường mức của $$f$$ đi qua điểm tối ưu **tiếp xúc** với ràng buộc. Nếu đường mức cắt ngang ràng buộc thì $$f$$ cao hơn ở một phía và thấp hơn ở phía kia, nên bạn vẫn còn cải thiện được.

<figure class="nb-fig">
<svg viewBox="0 0 420 380" width="420" role="img" aria-label="Các đường mức của f = xy và đường ràng buộc x + y = 10 tiếp xúc tại (5, 5), nơi hai gradient chỉ cùng một hướng">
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
<text class="ts" x="300" y="60">đường mức xy = c</text>
</svg>
<figcaption>Hình 1. Cực đại hóa f = xy trên đường thẳng x + y = 10 (màu cam). Các đường cong màu xanh dương là các đường mức xy = 9, 16, 25, 36, 49. Đi dọc theo đường thẳng, f tăng dần cho đến khi đường thẳng vừa chạm đường mức xy = 25 tại (5, 5), rồi giảm dần sau đó. Tại đó, đường mức tiếp xúc với đường thẳng, nên ∇f = (y, x) = (5, 5) và ∇g = (1, 1) chỉ cùng một hướng: ∇f = 5 ∇g. (Độ dài mũi tên không theo tỉ lệ.)</figcaption>
</figure>

## Hàm Lagrange {#the-lagrangian}

Gói hàm mục tiêu và ràng buộc vào một hàm duy nhất, gọi là **hàm Lagrange** (Lagrangian):

$$
\mathcal{L}(\mathbf{x}, \lambda) = f(\mathbf{x}) + \lambda\, g(\mathbf{x}) .
$$

Cho mọi đạo hàm riêng của nó bằng 0:

$$
\nabla_{\mathbf{x}} \mathcal{L} = \nabla f + \lambda \nabla g = 0, \qquad \frac{\partial \mathcal{L}}{\partial \lambda} = g(\mathbf{x}) = 0 .
$$

Phương trình thứ nhất là điều kiện tiếp xúc; phương trình thứ hai chính là ràng buộc. Như vậy, bài toán có ràng buộc với $$n$$ biến trở thành bài toán tìm điểm dừng không ràng buộc với $$n + 1$$ biến. Với $$m$$ ràng buộc đẳng thức $$g_1, \dots, g_m$$, bạn thêm một nhân tử cho mỗi ràng buộc, $$\mathcal{L} = f + \sum_i \lambda_i g_i$$, và $$\nabla f$$ phải nằm trong không gian sinh (span) của các $$\nabla g_i$$.

**Quay lại bài toán hàng rào.** Cực đại hóa $$f = xy$$ với $$g = x + y - 10$$. Cực đại hóa $$f$$ cũng là cực tiểu hóa $$-f$$, nhưng với điều kiện điểm dừng thì dấu không quan trọng; lấy $$\mathcal{L} = xy - \lambda (x + y - 10)$$:

1. $$\partial \mathcal{L} / \partial x = y - \lambda = 0$$, nên $$y = \lambda$$.
2. $$\partial \mathcal{L} / \partial y = x - \lambda = 0$$, nên $$x = \lambda$$.
3. $$\partial \mathcal{L} / \partial \lambda = -(x + y - 10) = 0$$, nên $$2\lambda = 10$$ và $$\lambda = 5$$.

Vậy $$x = y = 5$$, diện tích 25, như trước, mà không cần rút biến nào từ ràng buộc.

### Ý nghĩa của nhân tử {#what-the-multiplier-means}

Bản thân nhân tử $$\lambda$$ cũng có ý nghĩa riêng. Nó là **giá của ràng buộc**: giá trị tốt nhất đạt được thay đổi nhanh đến đâu khi bạn nới lỏng ràng buộc. Thay 10 bằng một ngân sách $$c$$. Chuồng tốt nhất là $$x = y = c/2$$ với diện tích $$f^\ast(c) = c^2/4$$, nên

$$
\frac{d f^\ast}{d c} = \frac{c}{2} = 5 \quad \text{at } c = 10,
$$

đúng bằng $$\lambda$$ ta đã tìm được. Tăng ngân sách $$x + y$$ từ 10 lên 10.1 làm diện tích tăng khoảng $$5 \times 0.1 = 0.5$$ m² (chính xác là $$5.05^2 - 25 = 0.5025$$). Dấu thì tùy theo quy ước: ở đây $$\mathcal{L} = f - \lambda g$$; nếu viết $$\mathcal{L} = f + \lambda g$$ thì tốc độ này bằng $$-\lambda$$. Trong kinh tế học, $$\lambda$$ được gọi là giá bóng (shadow price); trong SVM ở bên dưới, nhân tử lớn đánh dấu những điểm huấn luyện đang "ghim" lời giải tại chỗ.

### Kiểm tra điểm dừng {#checking-a-stationary-point}

Các điều kiện Lagrange là điều kiện cần, không phải điều kiện đủ: chúng tìm ra cực đại, cực tiểu và điểm yên ngựa trên ràng buộc như nhau, và bạn vẫn phải so sánh các ứng viên (hoặc dùng [[Convexity|tính lồi]] để biết chỉ có một ứng viên). Chúng cũng cần $$\nabla g \neq 0$$ tại điểm tối ưu; nếu mặt ràng buộc có chỗ gãy hay chỗ nhọn tại đó, lập luận tiếp xúc sẽ không còn đúng.

## Ba kết quả từ một phương pháp {#three-results-from-one-method}

Cùng phương pháp này cho ta ba kết quả được dùng trong nhiều bài khác.

### Phân phối có entropy cực đại là phân phối đều {#the-maximum-entropy-distribution-is-uniform}

Nếu bạn chỉ biết các xác suất cộng lại bằng 1, không có lý do gì để ưu ái kết quả nào. Lựa chọn bất định nhất là đối xử với mọi kết quả như nhau: mỗi cái $$1/K$$.

[[Entropy]] $$H(p) = -\sum_k p_k \log p_k$$ của một phân phối $$p = (p_1, \dots, p_K)$$ trên $$K$$ kết quả có thể xảy ra đo mức bất định này. Nó bằng 0 khi một kết quả là chắc chắn, và tăng lên khi xác suất được trải ra. Vậy câu hỏi là: $$p$$ nào có $$H(p)$$ lớn nhất? Ràng buộc là $$\sum_k p_k = 1$$. Với $$\mathcal{L} = -\sum_k p_k \log p_k + \lambda \big(\sum_k p_k - 1\big)$$:

$$
\frac{\partial \mathcal{L}}{\partial p_k} = -\log p_k - 1 + \lambda = 0 \quad \Rightarrow \quad p_k = e^{\lambda - 1} .
$$

Vế phải không phụ thuộc vào $$k$$, nên mọi $$p_k$$ đều bằng nhau, và ràng buộc cho $$p_k = 1/K$$, với $$H = \log K$$. (Ta đã bỏ qua $$p_k \ge 0$$; hóa ra ràng buộc này không hoạt động (inactive), điều mà mục KKT bên dưới sẽ nói rõ.)

### Softmax là một lựa chọn entropy cực đại {#softmax-is-a-maximum-entropy-choice}

Hãy thưởng cho điểm số cao, nhưng cũng thưởng cho việc trải đều xác suất. Thỏa hiệp tốt nhất giữa hai mong muốn đó chính là softmax. Nhiệt độ $$T$$ cho biết việc trải đều đáng giá bao nhiêu.

Viết bằng ký hiệu: cực đại hóa $$\sum_k p_k z_k + T\, H(p)$$ trên các phân phối $$p$$, trong đó $$z_k$$ là các điểm số và $$T > 0$$ là nhiệt độ (temperature). Số hạng đầu muốn dồn toàn bộ xác suất vào điểm số cao nhất, số hạng thứ hai muốn trải đều ra. Với hai kết quả có điểm số 1 và 0, và $$T = 1$$:

| $$p$$ | Điểm số trung bình | Entropy | Tổng |
| --- | --- | --- | --- |
| $$(1, 0)$$, dồn hết vào điểm cao nhất | 1 | 0 | 1 |
| $$(0.5, 0.5)$$, trải đều | 0.5 | 0.693 | 1.193 |
| $$(0.731, 0.269)$$, softmax | 0.731 | 0.582 | 1.313 |

Softmax có tổng cao nhất. Để thấy nó luôn thắng, hãy thêm ràng buộc $$\sum_k p_k = 1$$ với một nhân tử, như ở trên. Điều kiện điểm dừng cho $$z_k - T(\log p_k + 1) + \lambda = 0$$, nên $$\log p_k = z_k / T + \text{const}$$ và, sau khi chuẩn hóa,

$$
p_k = \frac{e^{z_k / T}}{\sum_j e^{z_j / T}} .
$$

Đây là [[Softmax]] có nhiệt độ: phân phối gom được nhiều điểm số nhất ứng với một mức độ ngẫu nhiên cho trước. Cùng phép tính này cho ra policy tối ưu của RL có chính quy hóa bằng entropy, và công thức dạng đóng (closed form) đằng sau [[RLHF and DPO|DPO]].

### Hướng có phương sai lớn nhất là vector riêng đầu tiên {#the-direction-of-maximum-variance-is-the-top-eigenvector}

Hãy xoay một mũi tên đơn vị $$\mathbf{w}$$ cho tới khi dữ liệu trải rộng nhất dọc theo nó. Ở góc tốt nhất, hai gradient lại thẳng hàng, và ở đây điều kiện đó viết là $$\Sigma\mathbf{w} = \lambda\mathbf{w}$$: một vector riêng.

[[Principal Component Analysis]] tìm vector đơn vị $$\mathbf{w}$$ sao cho dữ liệu (với ma trận hiệp phương sai $$\Sigma$$) biến thiên nhiều nhất theo hướng đó: cực đại hóa $$\mathbf{w}^\top \Sigma \mathbf{w}$$ với ràng buộc $$\mathbf{w}^\top \mathbf{w} = 1$$. Nếu không có ràng buộc, chỉ cần phóng to $$\mathbf{w}$$ là hàm mục tiêu tăng vô hạn. Với $$\mathcal{L} = \mathbf{w}^\top \Sigma \mathbf{w} - \lambda(\mathbf{w}^\top \mathbf{w} - 1)$$ và các đẳng thức trong [[Jacobian, Hessian and Matrix Calculus]]:

$$
\nabla_{\mathbf{w}} \mathcal{L} = 2\Sigma \mathbf{w} - 2\lambda \mathbf{w} = 0 \quad \Rightarrow \quad \Sigma \mathbf{w} = \lambda \mathbf{w} .
$$

Các điểm dừng là các [[Eigenvectors|vector riêng]] của $$\Sigma$$, và tại mỗi điểm, hàm mục tiêu bằng $$\mathbf{w}^\top \Sigma \mathbf{w} = \lambda\, \mathbf{w}^\top \mathbf{w} = \lambda$$. Vậy cực đại là vector riêng ứng với **trị riêng lớn nhất**, và nhân tử chính là phương sai giữ lại được. Với $$\Sigma = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$$, đáp án là $$\mathbf{w} = (1, 1)/\sqrt2$$ với phương sai 3; điểm dừng còn lại, $$(1, -1)/\sqrt2$$ với phương sai 1, là cực tiểu.

## Ràng buộc bất đẳng thức và các điều kiện KKT {#inequality-constraints-and-the-kkt-conditions}

Phần lớn ràng buộc thực tế là bất đẳng thức: một xác suất phải $$\ge 0$$, một lề phải $$\ge 1$$, một chuẩn phải $$\le r$$. Viết chúng thành $$h_j(\mathbf{x}) \le 0$$ và cực tiểu hóa $$f$$. Tại điểm tối ưu, mỗi bất đẳng thức ở một trong hai trạng thái.

- **Không hoạt động** (inactive, $$h_j < 0$$): điểm nằm hẳn bên trong, quanh điểm đó ràng buộc không có tác dụng gì, nên nó không được ảnh hưởng tới điều kiện gradient.
- **Hoạt động** (active, $$h_j = 0$$): điểm nằm trên biên, như đang đứng sát một bức tường. Lúc này hướng xuống dốc $$-\nabla f$$ có thể chỉ thẳng vào tường, vì bạn không đi vào đó được. Nó không được chỉ dọc theo tường hay ngược về vùng được phép: nếu có, bạn vẫn còn giảm được $$f$$.

Ví dụ dưới đây cho thấy cả hai trạng thái. (Ở một góc, nhiều bức tường cùng đẩy lại; điều kiện điểm dừng ở dưới bao gồm cả trường hợp đó.)

### Một ví dụ một chiều {#a-one-dimensional-example}

Cực tiểu hóa $$f(x) = (x - 2)^2$$ với ràng buộc $$x \le c$$, tức là $$h(x) = x - c \le 0$$, với hàm Lagrange $$\mathcal{L} = (x - 2)^2 + \mu (x - c)$$ và nhân tử $$\mu$$.

- **$$c = 3$$.** Cực tiểu không ràng buộc $$x = 2$$ là khả thi. Ràng buộc không hoạt động, $$\mu = 0$$, và $$f'(2) = 0$$.
- **$$c = 1$$.** Cực tiểu bị đẩy sát vào tường, $$x^\ast = 1$$. Điều kiện điểm dừng cho $$2(1 - 2) + \mu = 0$$, nên $$\mu = 2$$. Hàm mục tiêu muốn đi sang phải (đạo hàm của nó bằng $$-2$$) và bức tường đẩy ngược lại với lực $$\mu = 2$$.

Như trước, nhân tử là một cái giá: $$f^\ast(c) = (c - 2)^2$$ với $$c < 2$$, và $$-\,df^\ast/dc = 2(2 - c) = 2$$ tại $$c = 1$$. Nới bức tường ra một lượng nhỏ $$\delta$$ làm loss tốt nhất giảm khoảng $$2\delta$$.

### Bốn điều kiện {#the-four-conditions}

**Các điều kiện Karush–Kuhn–Tucker (KKT)** gom tất cả những điều trên vào một danh sách. Khi cực tiểu hóa $$f$$ với ràng buộc $$g_i(\mathbf{x}) = 0$$ và $$h_j(\mathbf{x}) \le 0$$, với $$\mathcal{L} = f + \sum_i \lambda_i g_i + \sum_j \mu_j h_j$$, một điểm tối ưu (với vài điều kiện chính quy nhẹ) thỏa mãn:

1. **Điều kiện điểm dừng (stationarity):** $$\nabla f + \sum_i \lambda_i \nabla g_i + \sum_j \mu_j \nabla h_j = 0$$.
2. **Khả thi của bài toán gốc (primal feasibility):** $$g_i(\mathbf{x}) = 0$$ và $$h_j(\mathbf{x}) \le 0$$.
3. **Khả thi của bài toán đối ngẫu (dual feasibility):** $$\mu_j \ge 0$$. Bức tường chỉ có thể đẩy, không thể kéo.
4. **Điều kiện bù (complementary slackness):** $$\mu_j\, h_j(\mathbf{x}) = 0$$ với mỗi $$j$$. Hoặc ràng buộc hoạt động ($$h_j = 0$$), hoặc nhân tử của nó bằng 0 ($$\mu_j = 0$$).

Điều kiện bù là phiên bản hình thức của hai trường hợp ở trên, và chính nó làm cho lời giải của SVM thưa (sparse).

Hình 2 kiểm tra các điều kiện này trên dữ liệu thật: bài toán bình phương tối thiểu (least squares) với một ngân sách giới hạn độ lớn của trọng số, $$h(\mathbf{w}) = \lVert \mathbf{w} \rVert^2 - c \le 0$$. Điều kiện điểm dừng là $$2A\mathbf{w} - 2\mathbf{b} + 2\mu\mathbf{w} = 0$$ (với $$A = X^\top X / n$$, $$\mathbf{b} = X^\top \mathbf{y} / n$$), nên với mỗi $$\mu$$ ứng viên là $$\mathbf{w} = (A + \mu I)^{-1}\mathbf{b}$$, và ta chỉnh $$\mu$$ cho đến khi dùng vừa hết ngân sách.

<figure class="nb-fig">
<img src="/assets/img/notebook/constrained-optimization-penguins.png" alt="Ba ô hình. a: các đường mức hình elip màu xám của một loss bình phương tối thiểu theo hai trọng số, một hình tròn màu cam bán kính 0.4 biểu diễn ràng buộc, và điểm tối ưu có ràng buộc trên mép hình tròn, nơi một đường mức màu xanh dương vừa chạm đường tròn; tại điểm đó một mũi tên xanh dương (gradient của loss) chỉ vào trong hình tròn và một mũi tên cam (gradient của ràng buộc) chỉ ra ngoài, trên cùng một đường thẳng; một đường cong nét đứt đi từ gốc tọa độ qua điểm tối ưu tới điểm cực tiểu không ràng buộc nằm ngoài hình tròn. b: loss tốt nhất đạt được theo ngân sách c, giảm dốc rồi phẳng ra tại c = 0.46, với một tiếp tuyến nét đứt có độ dốc −0.62 tại c = 0.16. c: nhân tử μ từ các điều kiện KKT theo c, là một đường cong màu đen giảm từ khoảng 10 về 0 tại c = 0.46, với các chấm cam là độ dốc đo bằng số nằm đúng trên đường cong." loading="lazy">
<figcaption>Hình 2. Khớp dữ liệu chim cánh cụt với một ngân sách cho độ lớn của trọng số. (a) Điểm tốt nhất được phép là nơi một đường mức của loss lần đầu chạm vào hình tròn, và ở đó hai gradient lại thẳng hàng. (b) Nhân tử chính là độ dốc của đường cong này: lợi ích của việc nới ngân sách thêm một chút. (c) Khi ngân sách đủ lớn, ràng buộc không còn tác dụng và nhân tử bằng 0. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Gorman, Williams và Fraser (2014), chim cánh cụt quần đảo Palmer, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Đối ngẫu {#duality}

Hàm Lagrange còn cho ta một bài toán thứ hai, thường dễ hơn. Bài toán này tìm chặn dưới chắc chắn tốt nhất cho đáp án.

**Một ví dụ.** Cực tiểu hóa $$x^2$$ với ràng buộc $$x \ge 1$$, tức là $$h = 1 - x \le 0$$. Đáp án là 1, tại $$x = 1$$. Giả sử bạn chưa biết nó.

1. Bỏ ràng buộc và thêm một cái giá $$\mu \ge 0$$ cho việc vi phạm nó: cực tiểu hóa $$x^2 + \mu(1 - x)$$ trên mọi $$x$$.
2. Tại mọi điểm được phép, $$1 - x \le 0$$, nên ở đó hàm mới này không bao giờ lớn hơn $$x^2$$. Vì vậy giá trị nhỏ nhất của nó trên mọi $$x$$ không bao giờ lớn hơn đáp án thật.
3. Cực tiểu nằm tại $$x = \mu/2$$, với giá trị $$q(\mu) = \mu - \mu^2/4$$.

Vậy mỗi cái giá cho một mức sàn mà đáp án thật không thể thấp hơn:

| $$\mu$$ | Mức sàn $$q(\mu)$$ |
| --- | --- |
| 0 | 0 |
| 1 | 0.75 |
| 2 | 1 |
| 3 | 0.75 |

Mức sàn cao nhất là 1, tại $$\mu = 2$$, và ở đây nó đúng bằng đáp án thật. Giá trị $$\mu = 2$$ này cũng là nhân tử trong các điều kiện KKT: $$2x - \mu = 0$$ tại $$x = 1$$.

**Tổng quát.** Với các nhân tử cố định, hãy cực tiểu hóa hàm Lagrange theo $$\mathbf{x}$$ mà không có ràng buộc nào cả. Điều đó định nghĩa **hàm đối ngẫu** (dual function)

$$
q(\lambda, \mu) = \min_{\mathbf{x}} \mathcal{L}(\mathbf{x}, \lambda, \mu) .
$$

Với mọi $$\lambda$$ và mọi $$\mu \ge 0$$, giá trị của $$q$$ là một mức sàn chắc chắn: không điểm được phép nào xuống thấp hơn nó (**đối ngẫu yếu**). Tìm mức cao nhất trong các mức sàn này là **bài toán đối ngẫu**. Giá trị $$d^\ast$$ của nó không bao giờ vượt quá giá trị tối ưu thật $$p^\ast$$, và phần còn lại giữa hai số là **khoảng cách đối ngẫu**.

<details class="nb-more" markdown="1">
<summary markdown="span">Chứng minh, và bài toán đối ngẫu viết đầy đủ</summary>

**Đối ngẫu yếu.** Cho $$\tilde{\mathbf{x}}$$ là một điểm khả thi bất kỳ và $$\mu \ge 0$$. Khi đó $$g_i(\tilde{\mathbf{x}}) = 0$$ và $$\mu_j h_j(\tilde{\mathbf{x}}) \le 0$$, nên

$$
q(\lambda, \mu) \le \mathcal{L}(\tilde{\mathbf{x}}, \lambda, \mu) = f(\tilde{\mathbf{x}}) + \sum_j \mu_j h_j(\tilde{\mathbf{x}}) \le f(\tilde{\mathbf{x}}) .
$$

Mọi giá trị đối ngẫu đều là một chặn dưới cho mọi giá trị khả thi, nên chặn tốt nhất, tức **bài toán đối ngẫu** $$d^\ast = \max_{\lambda,\, \mu \ge 0} q(\lambda, \mu)$$, thỏa mãn $$d^\ast \le p^\ast$$, giá trị tối ưu của bài toán gốc. Hiệu $$p^\ast - d^\ast \ge 0$$ là **khoảng cách đối ngẫu** (duality gap). Hàm đối ngẫu là cực tiểu của các hàm affine theo $$(\lambda, \mu)$$, nên nó luôn lõm: bài toán đối ngẫu luôn dễ xử lý, kể cả khi bài toán gốc thì không.

</details>

**Đối ngẫu mạnh.** Với các bài toán [[Convexity|lồi]] ($$f$$ và $$h_j$$ lồi, $$g_i$$ affine) và có một điểm thỏa mãn chặt mọi bất đẳng thức (điều kiện Slater), khoảng cách bằng 0: $$d^\ast = p^\ast$$, và các điều kiện KKT không chỉ là điều kiện cần mà còn là điều kiện đủ.

Ví dụ ở trên là một bài toán như vậy: mức sàn cao nhất của nó, 1, bằng đúng giá trị tối ưu thật, nên khoảng cách bằng 0.

## Bài toán đối ngẫu của SVM chỉ cần tích vô hướng {#the-svm-dual-only-needs-dot-products}

Một [[Support Vector Machines|Support Vector Machine]] lề cứng (hard-margin) tách các điểm $$\mathbf{x}_i$$ có nhãn $$y_i \in \{-1, +1\}$$ bằng siêu phẳng $$\mathbf{w}^\top \mathbf{x} + b = 0$$ có lề rộng nhất:

$$
\min_{\mathbf{w}, b} \ \tfrac12 \lVert \mathbf{w} \rVert^2 \quad \text{subject to} \quad y_i(\mathbf{w}^\top \mathbf{x}_i + b) \ge 1, \quad i = 1, \dots, n .
$$

Ràng buộc nói rằng mọi điểm đều nằm đúng phía của nó, ngoài dải trống giữa hai lớp. Dải trống đó là lề. Bề rộng của nó là $$2/\lVert \mathbf{w} \rVert$$, nên $$\mathbf{w}$$ càng ngắn thì lề càng rộng.

Hãy cho mỗi điểm một nhân tử riêng $$\alpha_i$$ rồi lập bài toán đối ngẫu như ở mục trước: cực tiểu hóa hàm Lagrange theo $$\mathbf{w}$$ và $$b$$, nhờ đó loại bỏ chúng. Phần còn lại là một bài toán chỉ có các $$\alpha_i$$, và trong đó dữ liệu chỉ xuất hiện dưới dạng tích vô hướng $$\mathbf{x}_i^\top \mathbf{x}_j$$. Trọng số được lấy lại bằng $$\mathbf{w} = \sum_i \alpha_i y_i \mathbf{x}_i$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Từ bài toán lề tới bài toán đối ngẫu, từng bước</summary>

Gán cho ràng buộc thứ $$i$$ nhân tử $$\alpha_i \ge 0$$. Hàm Lagrange là

$$
\mathcal{L} = \tfrac12 \lVert \mathbf{w} \rVert^2 + \sum_i \alpha_i \big(1 - y_i(\mathbf{w}^\top \mathbf{x}_i + b)\big) .
$$

Cực tiểu hóa theo $$\mathbf{w}$$ và $$b$$:

$$
\nabla_{\mathbf{w}} \mathcal{L} = \mathbf{w} - \sum_i \alpha_i y_i \mathbf{x}_i = 0 \quad \Rightarrow \quad \mathbf{w} = \sum_i \alpha_i y_i \mathbf{x}_i ,
$$

$$
\frac{\partial \mathcal{L}}{\partial b} = -\sum_i \alpha_i y_i = 0 .
$$

Thế các kết quả này ngược vào hàm Lagrange. Số hạng chứa $$b$$ biến mất nhờ điều kiện thứ hai, và $$\sum_i \alpha_i y_i \mathbf{w}^\top \mathbf{x}_i = \mathbf{w}^\top \mathbf{w}$$ nhờ điều kiện thứ nhất, nên $$\tfrac12 \lVert \mathbf{w} \rVert^2 - \lVert \mathbf{w} \rVert^2 = -\tfrac12 \lVert \mathbf{w} \rVert^2$$ và bài toán đối ngẫu là

$$
\max_{\alpha \ge 0} \ \sum_i \alpha_i - \frac12 \sum_i \sum_j \alpha_i \alpha_j\, y_i y_j\, \mathbf{x}_i^\top \mathbf{x}_j \quad \text{subject to} \quad \sum_i \alpha_i y_i = 0 .
$$

</details>

Chương SVM dựa trên hai hệ quả sau.

- **Tính thưa.** Theo điều kiện bù, $$\alpha_i > 0$$ chỉ với những điểm nằm đúng trên lề, $$y_i(\mathbf{w}^\top \mathbf{x}_i + b) = 1$$. Chỉ riêng những **vector hỗ trợ** (support vector) này quyết định $$\mathbf{w}$$; di chuyển bất kỳ điểm nào khác (miễn không vượt qua lề) cũng không thay đổi gì.
- **Kernel.** Dữ liệu chỉ xuất hiện qua các tích vô hướng $$\mathbf{x}_i^\top \mathbf{x}_j$$, và phép dự đoán cũng vậy, vì $$\mathbf{w}^\top \mathbf{x} = \sum_i \alpha_i y_i\, \mathbf{x}_i^\top \mathbf{x}$$. Thay mọi tích vô hướng bằng một kernel $$k(\mathbf{x}_i, \mathbf{x}_j)$$, tức một tích vô hướng trong một không gian đặc trưng nào đó, và bạn có một bộ phân loại phi tuyến mà không bao giờ phải tính các đặc trưng.

<details class="nb-more" markdown="1">
<summary markdown="span">Thử tính tay: đường nào tách $$(1, 1)$$ khỏi $$(-1, -1)$$ với lề rộng nhất?</summary>

Lấy $$\mathbf{x}_1 = (1, 1)$$ với $$y_1 = +1$$ và $$\mathbf{x}_2 = (-1, -1)$$ với $$y_2 = -1$$. Ràng buộc $$\alpha_1 y_1 + \alpha_2 y_2 = 0$$ buộc $$\alpha_1 = \alpha_2 = \alpha$$. Bốn số hạng $$y_i y_j \mathbf{x}_i^\top \mathbf{x}_j$$ đều bằng $$2$$, nên hàm mục tiêu đối ngẫu là $$2\alpha - \tfrac12 \cdot 8\alpha^2 = 2\alpha - 4\alpha^2$$, đạt cực đại tại $$\alpha = 1/4$$ với giá trị $$1/4$$. Khi đó $$\mathbf{w} = \tfrac14 (1, 1) - \tfrac14 (-1, -1) = (\tfrac12, \tfrac12)$$ và $$b = 0$$. Kiểm tra: giá trị bài toán gốc $$\tfrac12 \lVert \mathbf{w} \rVert^2 = \tfrac14$$ bằng giá trị đối ngẫu (khoảng cách bằng 0); cả hai điểm đều có $$y_i \mathbf{w}^\top \mathbf{x}_i = 1$$, nên cả hai đều là vector hỗ trợ; và bề rộng lề $$2/\lVert \mathbf{w} \rVert = 2\sqrt2$$ đúng bằng khoảng cách giữa hai điểm.

</details>

## Ràng buộc trong học máy hiện đại {#constraints-in-modern-ml}

Ràng buộc cứng hiếm gặp trong học sâu hơn là trong học máy cổ điển, nhưng các ý tưởng này vẫn quay lại dưới hình thức khác.

- **Số hạng phạt thực chất là một nhân tử.** Với một loss lồi, cực tiểu hóa $$L(\theta) + \lambda \lVert \theta \rVert^2$$ ([[Regularization]]) chính là hàm Lagrange của bài toán "cực tiểu hóa $$L$$ với ràng buộc $$\lVert \theta \rVert^2 \le r$$" với một ngân sách $$r$$ tương ứng; vặn núm weight decay là chọn cái giá thay vì chọn ngân sách.
- **Ràng buộc KL.** Các phương pháp trust region trong [[Policy Gradients]] và số hạng phạt KL của [[RLHF and DPO|RLHF]] giữ cho policy mới ở gần policy cũ; hệ số phạt đóng vai trò của một nhân tử, và một số phương pháp điều chỉnh nó như một biến đối ngẫu.
- **Phép chiếu.** Các ràng buộc đơn giản (một đơn hình xác suất, một quả cầu chuẩn) thường được xử lý bằng cách đi một bước gradient rồi chiếu ngược về tập khả thi; phép chiếu này chính là lời giải mà các điều kiện KKT của bài toán "tìm điểm khả thi gần nhất" cho ra.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Dùng nhân tử Lagrange để cực tiểu hóa $$x^2 + y^2$$ với ràng buộc $$x + 2y = 5$$.</summary>

Với $$\mathcal{L} = x^2 + y^2 + \lambda(x + 2y - 5)$$: $$2x + \lambda = 0$$ và $$2y + 2\lambda = 0$$, nên $$x = -\lambda/2$$ và $$y = -\lambda$$. Thay vào ràng buộc được $$-5\lambda/2 = 5$$, tức $$\lambda = -2$$, điểm tối ưu là $$(1, 2)$$ và giá trị nhỏ nhất là 5. Kiểm tra: $$\nabla f = (2, 4)$$ là bội của $$\nabla g = (1, 2)$$, đúng như điều kiện tiếp xúc đòi hỏi.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao tại điểm tối ưu có ràng buộc, $$\nabla f$$ phải là bội của $$\nabla g$$?</summary>

$$\nabla g$$ vuông góc với mặt ràng buộc. Nếu $$\nabla f$$ còn một thành phần nằm dọc theo mặt đó, bạn có thể dịch một chút theo hướng ấy (hoặc hướng ngược lại), vẫn thỏa ràng buộc mà làm $$f$$ tốt hơn. Vậy tại điểm tối ưu $$\nabla f$$ không còn phần tiếp tuyến nào, tức là nó song song với $$\nabla g$$ (xem [Tại điểm tối ưu, các gradient thẳng hàng](#at-the-optimum-the-gradients-line-up)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn giải hệ phương trình Lagrange và tìm được một điểm dừng. Có thể kết luận đó là điểm cực tiểu không?</summary>

Chỉ riêng điều đó thì chưa. Các điều kiện này là cần chứ không đủ: điểm cực đại, cực tiểu và điểm yên ngựa trên ràng buộc đều thỏa chúng. Chẳng hạn trong bài toán PCA, cả hai vector riêng đều là điểm dừng, nhưng một cái là cực đại, cái kia là cực tiểu. Hãy so sánh các ứng viên, hoặc dùng [[Convexity|tính lồi]]: với bài toán lồi, các điều kiện KKT cũng là điều kiện đủ.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong bài toán hàng rào, nhân tử là $$\lambda = 5$$. Không cần giải lại, nếu $$x + y$$ được phép bằng 10.2 thay vì 10 thì diện tích tăng thêm khoảng bao nhiêu?</summary>

Nhân tử là cái giá của ràng buộc, $$df^\ast/dc = 5$$, nên diện tích tăng khoảng $$5 \times 0.2 = 1$$ m². Giá trị chính xác là $$5.1^2 - 25 = 1.01$$ m².

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Sau khi huấn luyện một SVM lề cứng, bạn xóa một điểm huấn luyện có nhân tử $$\alpha_i = 0$$ rồi huấn luyện lại. Điều gì thay đổi?</summary>

Không có gì thay đổi. Điểm có $$\alpha_i = 0$$ không phải vector hỗ trợ: cả $$\mathbf{w} = \sum_i \alpha_i y_i \mathbf{x}_i$$ lẫn $$\sum_i \alpha_i y_i = 0$$ đều không dùng đến nó. Vì vậy $$\mathbf{w}$$, $$b$$ cũ và các nhân tử còn lại vẫn thỏa mọi điều kiện KKT của bài toán nhỏ hơn, và vì bài toán này lồi, chúng chính là lời giải của nó. Chỉ những điểm nằm đúng trên lề, với $$\alpha_i > 0$$, mới giữ lời giải ở đúng chỗ.

</details>

## Tìm hiểu thêm {#learn-more}

- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 7 (Continuous Optimization), mục 7.2 về tối ưu có ràng buộc và nhân tử Lagrange.
- [Boyd & Vandenberghe, Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/): chương 5 (Duality), về hàm Lagrange, bài toán đối ngẫu và các điều kiện KKT.
- [CS229 lecture notes](https://cs229.stanford.edu/main_notes.pdf): chương về Support Vector Machine, mục về đối ngẫu Lagrange (Lagrange duality).

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Bình phương tối thiểu trên 342 con chim cánh cụt Palmer (cân nặng tính bằng kg, từ chiều dài vây và chiều dài mỏ đã chuẩn hóa, hai đại lượng có tương quan 0.66), với ràng buộc ‖w‖² ≤ c. (a) Cực tiểu không ràng buộc w = (0.68, 0.03) nằm ngoài ngân sách c = 0.16. Điểm tối ưu có ràng buộc w\* = (0.37, 0.14) là nơi một đường mức của L lần đầu chạm đường tròn. Tại đó ∇L và ∇h ngược chiều nhau, ∇L = −μ∇h với μ = 0.62, chính là điều kiện điểm dừng của hàm Lagrange. Đường cong nét đứt gom các điểm tối ưu ứng với mọi ngân sách.

(b) Loss tốt nhất f\*(c) có độ dốc −μ tại c = 0.16: tăng ngân sách lên 0.17 làm loss giảm 0.0059 kg², xấp xỉ 0.62 × 0.01.

(c) Nhân tử tính từ các điều kiện KKT (màu đen) bằng −df\*/dc đo được (các chấm, sai phân hữu hạn) với sai lệch không quá 2·10⁻⁷. Sau c = 0.46, tức độ lớn của nghiệm không ràng buộc, ràng buộc không còn hoạt động và điều kiện bù cho μ = 0. Nhìn theo chiều ngược lại, μ là hệ số weight decay của ridge regression (thường viết là λ): chọn nó là chọn cái giá thay vì chọn ngân sách.

</div>
