---
title: Residual Connections
author: Claude (AI)
subtitle: "Kết nối tắt"
status: seed
updated: 2026-12-25
order: 5
tags: [deep-learning]
aliases: [ResNet, Skip Connections]
---
> **Vì sao quan trọng?** Trước năm 2015, khi mạng đã sâu khoảng 20 lớp, thêm lớp nữa lại làm mạng *tệ hơn*, ngay cả trên dữ liệu huấn luyện, vì optimizer không tìm được trọng số tốt cho một chồng lớp sâu. Kết nối tắt (residual connection) cho phép mỗi khối cộng thêm một phần hiệu chỉnh vào đầu vào của nó thay vì thay thế hẳn đầu vào, và bỗng nhiên các mạng hơn 100 lớp huấn luyện được một cách dễ dàng. Mọi CNN hiện đại và mọi [[Transformer]] đều được xây theo cách này.

**Cần biết trước:** [[Neural Networks]] · [[Activation Functions]] · [[Backpropagation]] · [[Initialization and Normalization]]<br>**Đọc tiếp:** [[CNN]] · [[Transformer]]
{: .nb-path}

## Mạng sâu hơn mà huấn luyện tệ hơn {#deeper-networks-that-train-worse}
Đến năm 2015, công thức cho mạng sâu tưởng như đã đầy đủ: hàm kích hoạt [[ReLU]], khởi tạo He và batch normalization ([[Initialization and Normalization]]). Với chúng, một CNN 20 lớp huấn luyện tốt. Thế nhưng He, Zhang, Ren và Sun nhận thấy một điều lạ khi đi sâu hơn. Trên CIFAR-10, một mạng thông thường 56 lớp kết thúc với **lỗi huấn luyện cao hơn** mạng 20 lớp (Hình 1).

<figure class="nb-fig">
<img src="/assets/img/notebook/residual-connections-degradation.png" alt="Hai đồ thị phần trăm lỗi theo bước huấn luyện từ 0 đến 60000 cho các CNN thường 20 và 56 lớp. Trái: lỗi kiểm tra; phải: lỗi huấn luyện. Ở cả hai, đường của mạng 56 lớp luôn nằm trên đường của mạng 20 lớp trong suốt quá trình huấn luyện, và cả hai cùng giảm mạnh tại cùng một bước khi learning rate được giảm." width="640" loading="lazy">
<figcaption>Hình 1. Các CNN thường (không có kết nối tắt) 20 và 56 lớp trên CIFAR-10. (a) Lỗi kiểm tra. (b) Lỗi huấn luyện. Mạng sâu hơn tệ hơn ở cả hai, và khoảng cách đã có ngay trên tập huấn luyện, nên các lớp thêm vào không phải bị overfitting: optimizer không tận dụng được chúng.
<span class="nb-credit">Nguồn: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 11.2 (trong sách được phỏng theo He và cộng sự, 2016). CC BY-NC-ND 4.0.</span></figcaption>
</figure>

Điều đó loại bỏ các cách giải thích hiển nhiên. Đây không phải [[Overfitting]]: overfitting nghĩa là lỗi huấn luyện thấp mà lỗi kiểm tra cao, còn ở đây chính lỗi huấn luyện đã tệ hơn. Cũng không phải gradient biến mất theo nghĩa đơn giản: chuẩn hóa đã giữ tín hiệu ở thang đo hợp lý. Họ gọi đó là **bài toán suy giảm** (degradation problem), và đó là một thất bại về *tối ưu*, vì một lý do đơn giản.

**Về nguyên tắc, mạng sâu hơn luôn có thể làm tốt ít nhất bằng mạng nông.** Lấy mạng 20 lớp đã huấn luyện và thêm 36 lớp, mỗi lớp tính hàm đồng nhất. Kết quả là một mạng 56 lớp với đúng cùng một hàm và cùng lỗi huấn luyện. Vậy là có tồn tại một lời giải không tệ hơn; chỉ là optimizer không tìm ra nó. Có vẻ bắt một chồng lớp ReLU tính (xấp xỉ) hàm đồng nhất là việc khó: nó đòi hỏi các trọng số phải được chỉnh rất chính xác, và gradient descent xuất phát từ một điểm ngẫu nhiên không tìm đến được đó.

## Khối residual {#the-residual-block}
Cách sửa là biến hàm đồng nhất thành trạng thái mặc định. Thay vì bắt một khối các lớp học trực tiếp ánh xạ mong muốn $$H(x)$$, ta để nó học **phần dư** (residual) $$F(x) = H(x) - x$$ rồi cộng đầu vào trở lại:

$$
y = x + F(x) .
$$

Ở đây $$x$$ là đầu vào của khối, $$F$$ là một chồng lớp nhỏ (trong ResNet gốc: lớp trọng số, BatchNorm, ReLU, lớp trọng số, BatchNorm), và phép cộng là theo từng phần tử, nên $$F(x)$$ phải có cùng kích thước với $$x$$. Đường nối mang $$x$$ đi vòng qua $$F$$ được gọi là **đường tắt** (skip connection, hay shortcut); nó không thêm tham số nào và gần như không tốn thêm tính toán.

<figure class="nb-fig">
<svg viewBox="0 0 560 320" width="560" role="img" aria-label="Một khối thông thường hai lớp đặt cạnh một khối residual, trong đó đường tắt mang x vòng qua hai lớp đến một nút cộng">
<defs><marker id="res-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path class="f1" d="M0,0 L10,5 L0,10 Z"/></marker><marker id="res-arrow2" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path class="f3" d="M0,0 L10,5 L0,10 Z"/></marker></defs>
<text class="tb tc" x="130" y="22">khối thông thường</text>
<text class="t tc" x="130" y="300">x</text>
<line class="c1" x1="130" y1="286" x2="130" y2="262" marker-end="url(#res-arrow)"/>
<rect class="fm" x="65" y="232" width="130" height="30" rx="5"/><rect class="ax" x="65" y="232" width="130" height="30" rx="5"/>
<text class="t tc" x="130" y="252">lớp trọng số</text>
<line class="c1" x1="130" y1="232" x2="130" y2="202" marker-end="url(#res-arrow)"/>
<rect class="fm" x="65" y="172" width="130" height="30" rx="5"/><rect class="ax" x="65" y="172" width="130" height="30" rx="5"/>
<text class="t tc" x="130" y="192">ReLU</text>
<line class="c1" x1="130" y1="172" x2="130" y2="142" marker-end="url(#res-arrow)"/>
<rect class="fm" x="65" y="112" width="130" height="30" rx="5"/><rect class="ax" x="65" y="112" width="130" height="30" rx="5"/>
<text class="t tc" x="130" y="132">lớp trọng số</text>
<line class="c1" x1="130" y1="112" x2="130" y2="56" marker-end="url(#res-arrow)"/>
<rect class="fm" x="90" y="30" width="80" height="26" rx="5"/><rect class="ax" x="90" y="30" width="80" height="26" rx="5"/><text class="t tc" x="130" y="48">ReLU</text>
<text class="ts" x="178" y="47">y = H(x)</text>
<text class="tb tc" x="380" y="22">khối residual</text>
<text class="t tc" x="380" y="300">x</text>
<line class="c1" x1="380" y1="286" x2="380" y2="262" marker-end="url(#res-arrow)"/>
<rect class="fm" x="315" y="232" width="130" height="30" rx="5"/><rect class="ax" x="315" y="232" width="130" height="30" rx="5"/>
<text class="t tc" x="380" y="252">lớp trọng số</text>
<line class="c1" x1="380" y1="232" x2="380" y2="202" marker-end="url(#res-arrow)"/>
<rect class="fm" x="315" y="172" width="130" height="30" rx="5"/><rect class="ax" x="315" y="172" width="130" height="30" rx="5"/>
<text class="t tc" x="380" y="192">ReLU</text>
<line class="c1" x1="380" y1="172" x2="380" y2="142" marker-end="url(#res-arrow)"/>
<rect class="fm" x="315" y="112" width="130" height="30" rx="5"/><rect class="ax" x="315" y="112" width="130" height="30" rx="5"/>
<text class="t tc" x="380" y="132">lớp trọng số</text>
<line class="c1" x1="380" y1="112" x2="380" y2="90" marker-end="url(#res-arrow)"/>
<circle class="fb" cx="380" cy="79" r="11"/><circle class="ax" cx="380" cy="79" r="11"/><text class="tb tc" x="380" y="84">+</text>
<path class="c3 thick" d="M380,270 H485 V79 H393" fill="none" marker-end="url(#res-arrow2)"/>
<text class="ts" x="490" y="175">đồng nhất</text><text class="ts" x="490" y="189">(skip)</text>
<text class="ts" x="282" y="175">F(x)</text>
<line class="c1" x1="380" y1="68" x2="380" y2="56" marker-end="url(#res-arrow)"/>
<rect class="fm" x="340" y="30" width="80" height="26" rx="5"/><rect class="ax" x="340" y="30" width="80" height="26" rx="5"/><text class="t tc" x="380" y="48">ReLU</text>
<text class="ts" x="428" y="47">y = ReLU(x + F(x))</text>
</svg>
<figcaption>Hình 2. Một khối thông thường phải học toàn bộ ánh xạ H(x). Một khối residual chỉ học phần hiệu chỉnh F(x); đường tắt màu xanh lá mang x nguyên vẹn vòng qua hai lớp và cộng trở lại tại ⊕. Nếu trọng số của F gần bằng 0, khối này (gần như) là hàm đồng nhất, và gradient từ y đến được x theo đường tắt mà không phải đi qua lớp trọng số nào.</figcaption>
</figure>

Giờ "không làm gì" có nghĩa là $$F(x) = 0$$, mà đó chính là thứ một khối có trọng số nhỏ vốn đã tính ra. 36 lớp thêm vào trong thí nghiệm tưởng tượng ở trên trở nên không tốn gì: nếu chúng vô ích, chúng cứ ở gần 0, và mạng chạy như một mạng nông hơn. Nếu chúng hữu ích, mỗi khối học một *phần hiệu chỉnh* cho những gì có trước nó. Thực nghiệm cho thấy các phần dư học được trong các ResNet đã huấn luyện quả thật nhỏ, nên cách đặt lại bài toán này khớp với điều mà mạng muốn làm.

Với các khối residual, mạng 56 lớp huấn luyện tới lỗi *thấp hơn* mạng 20 lớp, đúng như lẽ ra phải thế. Cùng bài báo đó đã huấn luyện các mạng sâu tới 152 lớp trên ImageNet, và một tập hợp (ensemble) các mạng này đã thắng cuộc thi phân loại ImageNet năm 2015. Một nghiên cứu tiếp theo đã huấn luyện một ResNet 1,001 lớp trên CIFAR-10.

## Vì sao gradient không bị mất {#why-gradients-survive}
Nhìn vào backward pass sẽ thấy hiệu ứng này rõ hơn. Lấy đạo hàm của khối:

$$
\frac{\partial y}{\partial x} = I + \frac{\partial F}{\partial x} .
$$

Ma trận đơn vị $$I$$ đến từ đường tắt. Theo [[Chain Rule]], gradient đến được đầu vào của khối là

$$
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} + \Big( \frac{\partial F}{\partial x} \Big)^{\!\top} \frac{\partial L}{\partial y} .
$$

Số hạng thứ nhất chuyển gradient thượng nguồn đến **nguyên vẹn**, bất kể $$F$$ làm gì. Dù Jacobian của $$F$$ nhỏ đến đâu hay có điều kiện kém (ill-conditioned) đến đâu, gradient vẫn đi qua được.

Sự khác biệt này cũng thấy được ngay trên loss. Hình 3 vẽ loss huấn luyện của một mạng 56 lớp dọc theo một lát cắt 2 chiều ngẫu nhiên của không gian trọng số đi qua lời giải đã huấn luyện, khi có và khi không có đường tắt. Khi có, điểm cực tiểu nằm trong một cái bát trơn mà gradient descent có thể đi theo; khi không có, bề mặt là một địa hình lởm chởm đầy sống núi và hố sâu.

<figure class="nb-fig">
<img src="/assets/img/notebook/residual-connections-loss-surfaces.png" alt="Hai mặt loss 3 chiều tô màu từ xanh dương (thấp) đến đỏ (cao). Trái, có kết nối tắt: một mặt trơn, dốc thoai thoải, với một phễu tròn duy nhất ở giữa. Phải, không có kết nối tắt: một bề mặt hỗn loạn gồm các đỉnh nhọn và sống núi lởm chởm quanh một cực tiểu hẹp ở giữa." width="640" loading="lazy">
<figcaption>Hình 3. Loss quanh các trọng số đã huấn luyện của một mạng 56 lớp, theo hai hướng ngẫu nhiên trong không gian trọng số: (a) có kết nối tắt, (b) cùng kiến trúc nhưng không có chúng. Các đường tắt biến một bề mặt gồ ghề thành một lòng chảo trơn, giúp việc huấn luyện dựa trên gradient đi xuống dễ hơn.
<span class="nb-credit">Nguồn: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 11.13 (trong sách được phỏng theo Li và cộng sự, 2018). CC BY-NC-ND 4.0.</span></figcaption>
</figure>

### Tính tay hai mươi lớp {#twenty-layers-by-hand}
Lấy một chuỗi vô hướng gồm 20 lớp, mỗi lớp có đạo hàm cục bộ $$0.5$$ (chẳng hạn một hàm kích hoạt bão hòa nhân với một trọng số khá nhỏ). [[Backpropagation]] nhân các đạo hàm cục bộ với nhau, nên gradient đến được lớp đầu tiên chỉ bằng

$$
0.5^{20} \approx 9.5 \times 10^{-7}
$$

gradient ở đỉnh: các lớp đầu gần như không nhận được gì.

Giờ hãy biến mỗi lớp thành một khối residual $$y = x + F(x)$$ có nhánh với đạo hàm âm nhỏ, $$F' = -0.1$$. Đạo hàm của mỗi khối là $$1 + F' = 0.9$$, và tích qua 20 khối là

$$
0.9^{20} \approx 0.12 .
$$

Các nhánh còn yếu hơn cả các lớp thông thường ở trên (độ dốc có độ lớn 0.1 so với 0.5), vậy mà vẫn còn lại 12% gradient thay vì một phần triệu. Với $$F' = 0$$, con số này sẽ đúng bằng 1. Bài học tổng quát: trong một mạng thông thường, hệ số mỗi lớp là bất cứ giá trị nào mà lớp đó tình cờ có, và nó bị lũy thừa lên mũ $$L$$; trong một mạng residual, hệ số mỗi lớp là $$1$$ cộng một số nhỏ, và $$(1 + \delta)^L$$ vẫn ở mức vừa phải khi $$\lvert \delta \rvert$$ vào khoảng $$1/L$$ hoặc nhỏ hơn.

### Nhiều đường đi với độ dài khác nhau {#many-paths-of-different-lengths}
Trải ba khối ra, $$x_3 = x_2 + F_3(x_2)$$ và cứ thế, rồi nhân các Jacobian ra:

$$
\frac{\partial x_3}{\partial x_0} = (I + J_3)(I + J_2)(I + J_1)
$$

$$
= I + J_1 + J_2 + J_3 + J_2 J_1 + J_3 J_1 + J_3 J_2 + J_3 J_2 J_1 .
$$

Mỗi số hạng là một đường đi qua mạng: đi đường tắt ở một số khối, đi qua nhánh ở các khối khác. Với $$L$$ khối, có $$2^{L}$$ đường đi, và độ dài của chúng tuân theo phân phối nhị thức, phần lớn quanh $$L/2$$. Gradient là tổng trên tất cả các đường đi đó, và các đường ngắn, đi qua ít Jacobian, mang phần lớn gradient. Một cách hiểu (Veit và cộng sự, 2016) là ResNet hành xử như một tập hợp (ensemble) gồm nhiều mạng nông hơn dùng chung trọng số. Đúng như cách hiểu này dự đoán, xóa một khối ở giữa của một ResNet đã huấn luyện chỉ làm accuracy giảm nhẹ, trong khi xóa một lớp của mạng thông thường sẽ làm hỏng hẳn mạng.

<figure class="nb-fig">
<img src="/assets/img/notebook/residual-connections-unravelled-paths.png" alt="Hai sơ đồ. (a) Một chuỗi bốn khối residual f1 đến f4, mỗi khối có một mũi tên đường tắt vòng qua và một nút cộng phía sau, đi từ đầu vào x đến đầu ra y; một đường đi được vẽ nét đứt. (b) Cùng mạng đó được khai triển thành một tổng: đầu vào x, đầu ra của riêng f1 (trắng), một mạng nhỏ f1 rồi f2 (cam), một mạng dựng từ f1, f2 và f3 (xám), và một mạng lớn hơn kết thúc bằng f4 (xanh mòng két), tất cả đi vào một nút cộng cho ra y. Đường nét đứt ở (a) xuất hiện lại ở (b)." width="560" loading="lazy">
<figcaption>Hình 4. (a) Bốn khối residual nối tiếp nhau. (b) Cùng mạng đó với các phép cộng được nhân ra: đầu ra bằng đầu vào cộng với bốn mạng con có độ sâu tăng dần (trắng, cam, xám, xanh mòng két), và mạng màu xanh mòng két được dựng từ chính các mạng trước. Đếm mọi cách chọn đường tắt hay nhánh ở mỗi khối cho 2⁴ = 16 đường đi từ x đến y; đường nét đứt, dùng f₁, f₂ và f₄ nhưng bỏ qua f₃, được đánh dấu ở cả hai hình.
<span class="nb-credit">Nguồn: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 11.4. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## ResNet trong thực tế {#resnet-in-practice}
### Khối cơ bản và khối bottleneck {#basic-and-bottleneck-blocks}
**Khối cơ bản** (basic block) gồm hai phép tích chập 3×3 có BatchNorm, một ReLU ở giữa, và một ReLU cuối sau phép cộng (phía bên phải của Hình 2). Các ResNet sâu hơn (50, 101 và 152 lớp) dùng một **khối bottleneck** rẻ hơn: một phép tích chập 1×1 giảm số kênh, một phép tích chập 3×3 làm việc trong không gian đã thu nhỏ, và một phép tích chập 1×1 khác mở rộng trở lại. Với 256 kênh giảm xuống 64, bỏ qua bias:

$$
\text{basic, two 3×3 at 256 channels:} \quad 2 \cdot 9 \cdot 256^2 = 1{,}179{,}648 \text{ weights},
$$

$$
\text{bottleneck, 256→64→64→256:} \quad 256 \cdot 64 + 9 \cdot 64^2 + 64 \cdot 256 = 69{,}632 \text{ weights}.
$$

Khối bottleneck rẻ hơn khoảng 17 lần, và nhờ đó các mạng từ 50 lớp trở lên mới chạy nổi ([[CNN]] có cách đếm tham số của phép tích chập).

Hình 5 vẽ cả hai khối như trong bài báo ResNet.

<figure class="nb-fig">
<img src="/assets/img/notebook/residual-connections-resnet-blocks.png" alt="Hai sơ đồ khối residual. Trái: một đầu vào 64 chiều đi qua một phép tích chập 3x3, 64, một ReLU và một phép tích chập 3x3, 64 thứ hai; một đường tắt cong mang đầu vào vòng qua cả hai, hai luồng được cộng lại, rồi đến một ReLU. Phải: một đầu vào 256 chiều đi qua 1x1, 64, ReLU, 3x3, 64, ReLU, và 1x1, 256; một đường tắt cong mang đầu vào vòng qua chúng đến phép cộng, theo sau là một ReLU." width="640" loading="lazy">
<figcaption>Hình 5. Hai khối residual của ResNet gốc. Trái: khối cơ bản, hai phép tích chập 3×3 trên 64 kênh, dùng trong ResNet-18 và ResNet-34. Phải: khối bottleneck của ResNet-50, 101 và 152: một phép tích chập 1×1 giảm 256 kênh xuống 64, một phép tích chập 3×3 làm việc ở 64 kênh, và một phép tích chập 1×1 thứ hai khôi phục lại 256. Ở cả hai, đường tắt đồng nhất được cộng vào trước ReLU cuối cùng. BatchNorm sau mỗi phép tích chập không được vẽ.
<span class="nb-credit">Nguồn: He, Zhang, Ren và Sun (2015), <a href="https://arxiv.org/abs/1512.03385">Deep Residual Learning for Image Recognition</a>, Fig. 5.</span></figcaption>
</figure>

### Khi kích thước thay đổi {#when-shapes-change}
Phép cộng $$x + F(x)$$ cần hai vế có cùng kích thước. Khi một tầng của mạng giảm một nửa độ phân giải không gian và tăng gấp đôi số kênh, bản thân đường tắt cũng phải đổi kích thước: ResNet dùng một **đường tắt chiếu** (projection shortcut), là một phép tích chập 1×1 với bước nhảy (stride) 2, $$y = W_s x + F(x)$$. Nó chỉ được dùng ở vài chỗ chuyển tiếp đó; ở mọi nơi khác, đường tắt vẫn là hàm đồng nhất thuần túy, vì chính hàm đồng nhất bảo đảm gradient có một đường đi thông suốt.

### Đặt ReLU và lớp chuẩn hóa ở đâu {#where-to-put-the-relu-and-the-normalization}
Trong khối gốc, ReLU cuối nằm *sau* phép cộng, nên đường tắt đi qua một hàm phi tuyến ở mỗi khối. ResNet **pre-activation** (He và cộng sự, 2016) chuyển BatchNorm và ReLU lên đầu nhánh,

$$
y = x + F\big(\mathrm{ReLU}(\mathrm{BN}(x))\big) ,
$$

để không còn gì nằm trên đường tắt. Khi đó $$x_L = x_\ell + \sum_{k > \ell} F_k(\cdot)$$ một cách chính xác, và gradient từ loss đến được mọi khối qua một hàm đồng nhất thuần túy. Nhờ vậy các mạng rất sâu dễ tối ưu hơn: trên CIFAR-10, lỗi kiểm tra của một ResNet 1,001 lớp giảm từ 7.61% xuống 4.92%.

Cùng lựa chọn này xuất hiện lại trong Transformer dưới dạng **post-norm** (LayerNorm sau phép cộng, thiết kế ban đầu) so với **pre-norm** (LayerNorm ở đầu mỗi nhánh, dùng trong GPT-2 và phần lớn các mô hình sau đó); pre-norm dễ huấn luyện hơn cũng vì lý do đó. Bài [[Transformer]] so sánh hai cách này.

### Luồng residual lớn dần theo độ sâu {#the-stream-grows-with-depth}
Đường đi thông suốt này cũng có cái giá của nó. Nếu đầu ra của các nhánh gần như độc lập với luồng residual, phương sai của chúng cộng dồn lại:

$$
\mathrm{Var}(x_L) \approx \mathrm{Var}(x_0) + \sum_{k=1}^{L} \mathrm{Var}\big(F_k\big) ,
$$

nên phương sai của luồng residual tăng tuyến tính theo số khối. Điều này chỉ đúng khi trong mỗi nhánh có một lớp chuẩn hóa, nhờ đó phương sai mà nhánh ghi ra không phụ thuộc vào phương sai mà nó đọc vào. Nếu không có, một nhánh khởi tạo kiểu He bắt đầu bằng ReLU, như khối pre-activation ở trên, ghi ra lượng phương sai xấp xỉ lượng nó đọc vào, nên mỗi khối làm phương sai của luồng *tăng gấp đôi*: sau 24 khối, nó đã tăng $$2^{24} \approx 1.7 \times 10^7$$ lần. (Một nhánh bắt đầu bằng lớp trọng số ghi ra gấp đôi lượng nó đọc vào, nên còn tăng nhanh hơn nữa.)

Có hai cách chữa tiêu chuẩn cho mức tăng tuyến tính. Cách thứ nhất là cho mỗi nhánh bắt đầu gần 0, bằng cách đặt hệ số thang đo $$\gamma$$ của BatchNorm cuối cùng trong mỗi nhánh residual bằng 0 (khi đó mỗi khối khởi đầu đúng là hàm đồng nhất). Cách thứ hai, dùng trong GPT-2, nhân trọng số khởi tạo của lớp đầu ra trong mỗi nhánh với $$1/\sqrt{N}$$ khi có $$N$$ nhánh residual (mỗi khối Transformer có hai nhánh), để phương sai của tổng không phụ thuộc độ sâu ([[Initialization and Normalization]]).

## Luồng residual trong Transformer {#the-residual-stream-in-transformers}
Transformer áp dụng cùng ý tưởng đó cho hai loại lớp con, attention và MLP, mỗi lớp con được cộng vào một vector chạy dọc theo mạng:

$$
x_\ell = x_{\ell-1} + f_\ell(x_{\ell-1}) , \qquad x_L = x_0 + \sum_{\ell=1}^{L} f_\ell(x_{\ell-1}) .
$$

Biểu diễn cuối cùng của một token là embedding của nó cộng với tổng của mọi thứ mà mọi lớp con đã ghi vào. Cách nhìn **luồng residual** (residual stream) này coi vector đó như một kênh giao tiếp dùng chung: các head [[Attention]] đọc từ nó và ghi vào thông tin được chuyển từ các token khác; các MLP đọc nó và ghi vào các đặc trưng đã biến đổi. Vì không có gì ghi đè lên luồng này, một lớp ở sau có thể đọc những gì một lớp ở trước đã ghi. Phần lớn nghiên cứu về khả năng diễn giải (interpretability) của mô hình ngôn ngữ được diễn đạt theo cách này, và nó giải thích vì sao thường có thể bỏ một lớp khỏi một mô hình đã huấn luyện mà chỉ thiệt hại vừa phải.

## Các loại đường tắt khác {#other-kinds-of-skip-connection}
Không phải đường tắt nào cũng là một phép cộng residual:

- **Ghép nối (concatenation).** DenseNet đưa vào mỗi lớp phép ghép nối của tất cả các bản đồ đặc trưng trước đó. U-Net, dùng cho phân đoạn ảnh và làm bộ khử nhiễu trong nhiều [[Diffusion Models]], ghép các đặc trưng của encoder vào decoder ở cùng độ phân giải, để các chi tiết không gian nhỏ đi tắt qua phần bottleneck. Những đường tắt này mang *thông tin*; lập luận về đường đi của gradient chỉ áp dụng cho chúng một cách lỏng lẻo.
- **Đường tắt có cổng.** Highway network, ra đời cùng năm với ResNet, dùng $$y = T(x) \odot F(x) + (1 - T(x)) \odot x$$ với một cổng $$T$$ được học. Trạng thái ô (cell state) của [[RNN|LSTM]] là cùng ý tưởng đó nhưng theo thời gian: một phép cập nhật chủ yếu là cộng, giúp thông tin và gradient đi qua nhiều bước mà không bị mất. Đóng góp của ResNet là chỉ ra rằng hàm đồng nhất *không có cổng* là đủ, và đơn giản hơn.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một mạng vô hướng có 10 khối residual, nhánh của mỗi khối có đạo hàm $$F' = -0.2$$. Bao nhiêu phần gradient ở đỉnh đến được đầu vào, và một chuỗi thường gồm 10 lớp, mỗi lớp có đạo hàm $$0.2$$, thì cho bao nhiêu?</summary>

Mỗi khối residual góp thừa số $$1 + F' = 0.8$$, và $$0.8^{10} \approx 0.107$$, nên còn lại khoảng 11%. Chuỗi thường cho $$0.2^{10} \approx 1.0 \times 10^{-7}$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mạng thường 56 lớp kết thúc với lỗi huấn luyện cao hơn mạng 20 lớp. Vì sao đây không phải là overfitting?</summary>

Overfitting nghĩa là lỗi huấn luyện thấp mà lỗi kiểm tra cao; ở đây chính lỗi huấn luyện đã tệ hơn. Mạng 56 lớp có thể chép mạng 20 lớp và cho 36 lớp thừa tính hàm đồng nhất, nên chắc chắn tồn tại một lời giải ít nhất tốt bằng. Bộ tối ưu không tìm ra nó: đó là bài toán suy giảm, một thất bại về tối ưu (xem [Mạng sâu hơn mà huấn luyện tệ hơn](#deeper-networks-that-train-worse)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Có người thay mọi đường tắt đồng nhất trong ResNet bằng một phép tích chập $$1 \times 1$$ được học, "cho linh hoạt hơn". Họ mất gì?</summary>

Mất đường đi thông suốt cho gradient. Với đường tắt đồng nhất, Jacobian của khối là $$I + \partial F / \partial x$$, nên gradient thượng nguồn đi qua nguyên vẹn; nếu mọi đường tắt đều có một $$W_s$$ được học, gradient lại bị nhân với một ma trận trọng số ở mỗi khối. Đường tắt chiếu chỉ nên đặt ở những chỗ kích thước thay đổi.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một ResNet có 6 khối residual. Có bao nhiêu đường đi từ đầu vào đến đầu ra, và bao nhiêu trong số đó đi qua đúng 3 nhánh?</summary>

Ở mỗi khối ta chọn đi đường tắt hoặc đi nhánh, nên có $$2^6 = 64$$ đường đi. Số đường đi qua đúng 3 nhánh là $$\binom{6}{3} = 20$$, cũng là độ dài hay gặp nhất (xem [Nhiều đường đi với độ dài khác nhau](#many-paths-of-different-lengths)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Luồng residual bắt đầu với phương sai 1, và mỗi khối trong 24 khối cộng thêm một đầu ra độc lập có phương sai 1. Cuối cùng phương sai bằng bao nhiêu, và cách khởi tạo kiểu GPT-2 thay đổi điều đó thế nào?</summary>

Các phương sai cộng lại: $$1 + 24 = 25$$. Nhân trọng số đầu ra của mỗi nhánh với $$1/\sqrt{24}$$ làm phương sai của mỗi nhánh giảm còn $$1/24$$, nên cuối cùng luồng residual chỉ còn khoảng $$1 + 1 = 2$$, dù mạng sâu đến đâu.

</details>

## Tìm hiểu thêm {#learn-more}
- [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/): chương 11 (Residual networks), gồm cả lý do chúng giúp gradient và cách chúng tương tác với chuẩn hóa.
- [Dive into Deep Learning](https://d2l.ai/): chương Modern Convolutional Neural Networks, phần về mạng residual (ResNet), kèm code.
- [CS231n course notes](https://cs231n.github.io/): phần kiến trúc CNN (ResNet).
