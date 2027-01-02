---
title: Residual Connections
subtitle: "Kết nối tắt"
updated: 2027-01-02
order: 5
tags: [deep-learning]
aliases: [ResNet, Skip Connections]
---
> **Vì sao quan trọng?** Trước năm 2015, một mạng có nhiều hơn hẳn 20 lớp thường mắc *nhiều* lỗi hơn một mạng nông hơn, ngay cả trên chính dữ liệu huấn luyện của nó, vì việc huấn luyện không tìm được trọng số tốt cho nhiều lớp như vậy. Kết nối tắt (residual connection) thay đổi việc mà một nhóm lớp làm: nó tính một phần hiệu chỉnh và cộng vào đầu vào của mình, thay vì thay thế đầu vào. Nhờ thay đổi này, các mạng hơn 100 lớp đã huấn luyện được. Phần lớn các mạng xử lý ảnh từ đó đến nay và mọi [[Transformer]], mạng đứng sau các mô hình ngôn ngữ ngày nay, đều được xây theo cách này.

**Cần biết trước:** [[Neural Networks]] · [[Activation Functions]] · [[Backpropagation]] · [[Initialization and Normalization]]<br>**Đọc tiếp:** [[CNN]] · [[Transformer]]
{: .nb-path}

## Mạng sâu hơn mà huấn luyện tệ hơn {#deeper-networks-that-train-worse}
Đến năm 2015, người ta đã biết ba công cụ chống gradient biến mất và bùng nổ: hàm kích hoạt [[ReLU]], khởi tạo He và batch normalization ([[Initialization and Normalization]]). Với chúng, một mạng tích chập (loại mạng dành cho ảnh) 20 lớp huấn luyện được mà không gặp vấn đề gì. Sau đó He, Zhang, Ren và Sun thử các mạng sâu hơn trên CIFAR-10, một bộ dữ liệu ảnh màu nhỏ thuộc 10 lớp (class). Một mạng 56 lớp kết thúc với **lỗi huấn luyện cao hơn** mạng 20 lớp: nó phân loại sai nhiều hơn trên chính các ảnh huấn luyện của mình (Hình 1).

<figure class="nb-fig">
<img src="/assets/img/notebook/residual-connections-degradation.png" alt="Hai đồ thị phần trăm lỗi theo bước huấn luyện từ 0 đến 60000 cho các CNN thường 20 và 56 lớp. Trái: lỗi kiểm tra; phải: lỗi huấn luyện. Ở cả hai, đường của mạng 56 lớp luôn nằm trên đường của mạng 20 lớp trong suốt quá trình huấn luyện, và cả hai cùng giảm mạnh tại cùng một bước khi learning rate được giảm." width="640" loading="lazy">
<figcaption>Hình 1. Các mạng tích chập thông thường (không có kết nối tắt) 20 và 56 lớp trên CIFAR-10. (a) Lỗi kiểm tra, trên các ảnh mới. (b) Lỗi huấn luyện. Mạng sâu hơn có lỗi cao hơn ở cả hai.
<span class="nb-credit">Nguồn: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 11.2 (trong sách được phỏng theo He và cộng sự, 2016). CC BY-NC-ND 4.0.</span></figcaption>
</figure>

Có hai cách giải thích dễ nghĩ đến, và cả hai đều không khớp. Đây không phải [[Overfitting]], vì nếu thế thì lỗi huấn luyện phải thấp và chỉ lỗi kiểm tra mới cao. Cũng không phải gradient biến mất: các mạng này dùng batch normalization, và các tác giả đã kiểm tra rằng gradient có độ lớn bình thường. Họ gọi hiện tượng này là **bài toán suy giảm** (degradation problem). Nguyên nhân phải nằm ở chính việc huấn luyện: nó không tìm ra trọng số tốt, dù trọng số tốt có tồn tại.

**Mạng sâu hơn có tồn tại trọng số tốt.** Lấy mạng 20 lớp đã huấn luyện và thêm 36 lớp, mỗi lớp chuyển nguyên đầu vào của mình đi tiếp. Một lớp như vậy tính **hàm đồng nhất** (identity), tức hàm $$H(x) = x$$. Kết quả là một mạng 56 lớp cho cùng đầu ra với mạng 20 lớp, nên có cùng lỗi huấn luyện. Mạng 56 lớp được huấn luyện lại tệ hơn thế. Vậy gradient descent, xuất phát từ trọng số ngẫu nhiên, không tìm ra nổi cả lời giải đơn giản này. Có vẻ các lớp dùng ReLU khó học được hàm đồng nhất. Mỗi trọng số phải có đúng một giá trị cụ thể, và ReLU nằm giữa các lớp vẫn thay mọi số âm bằng 0.

## Khối residual {#the-residual-block}
Cách giải quyết là cho sẵn mỗi nhóm lớp (một **khối**) hàm đồng nhất. Gọi $$H(x)$$ là đầu ra mà khối cần cho ra với đầu vào $$x$$. Trong một khối thông thường, các lớp phải học $$H(x)$$. Trong một khối residual, chúng chỉ học phần chênh lệch $$F(x) = H(x) - x$$, gọi là **phần dư** (residual), và đầu vào được cộng trở lại ở cuối:

$$
y = x + F(x) .
$$

Chẳng hạn, nếu đầu vào là $$x = (2, 5)$$ và đầu ra đúng là $$(2.1, 4.8)$$, các lớp chỉ phải cho ra $$F(x) = (0.1, -0.2)$$.

$$F$$ gồm một vài lớp. Trong ResNet gốc (tên của mạng residual trong bài báo đó), đó là một lớp có trọng số, BatchNorm, ReLU, một lớp có trọng số thứ hai và BatchNorm. Phép cộng được làm theo từng phần tử, nên $$F(x)$$ phải có cùng kích thước với $$x$$. Đường nối mang $$x$$ đi vòng qua các lớp được gọi là **đường tắt** (skip connection, hay shortcut). Nó không có trọng số và chỉ tốn một phép cộng cho mỗi phần tử.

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
<figcaption>Hình 2. Trái, một khối thông thường: các lớp của nó phải học toàn bộ đầu ra H(x). Phải, một khối residual: các lớp của nó chỉ học phần hiệu chỉnh F(x). Đường tắt màu xanh lá mang x nguyên vẹn vòng qua các lớp, và x được cộng trở lại tại ⊕. (Các lớp BatchNorm không được vẽ.)</figcaption>
</figure>

Để chuyển nguyên đầu vào đi tiếp, một khối residual cần $$F(x) = 0$$. Việc đó dễ: một khối có trọng số gần 0 đã làm được rồi. Vì vậy các lớp thêm vào không còn gây hại. Nếu chúng vô ích, $$F(x)$$ của chúng có thể ở gần 0, và mạng chạy như một mạng nông hơn. Nếu chúng hữu ích, mỗi khối cộng thêm phần hiệu chỉnh của mình. Trong các ResNet đã huấn luyện, tính trung bình các phần hiệu chỉnh $$F(x)$$ quả thật nhỏ so với các giá trị trong mạng thông thường.

Với các khối residual, mạng 56 lớp đạt lỗi huấn luyện *thấp hơn* mạng 20 lớp. Trong cùng bài báo, các tác giả đã huấn luyện các mạng sâu tới 152 lớp trên ImageNet, một bộ dữ liệu hơn một triệu bức ảnh thuộc 1,000 lớp (class). Một nhóm các mạng này, với các dự đoán được lấy trung bình (gọi là ensemble), đã thắng cuộc thi phân loại ImageNet năm 2015. Một bài báo sau đó đã huấn luyện một ResNet 1,001 lớp trên CIFAR-10.

## Vì sao gradient không bị mất {#why-gradients-survive}
Lượt ngược (backward pass) cho thấy một lợi thế thứ hai. Ta cần Jacobian của khối, ma trận cho biết mỗi phần tử đầu ra thay đổi bao nhiêu theo mỗi phần tử đầu vào. Vì $$y = x + F(x)$$, nó gồm hai phần:

$$
\frac{\partial y}{\partial x} = I + \frac{\partial F}{\partial x} .
$$

Ma trận đơn vị $$I$$ đến từ đường tắt, vì ở đó mỗi phần tử đầu ra thay đổi đúng bằng phần tử đầu vào của nó. Gọi $$L$$ là loss và $$\partial L / \partial y$$ là gradient đến được đầu ra của khối, gọi là gradient thượng nguồn. Theo [[Chain Rule]], gradient theo đầu vào của khối bằng gradient thượng nguồn nhân với Jacobian chuyển vị:

$$
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} + \Big( \frac{\partial F}{\partial x} \Big)^{\!\top} \frac{\partial L}{\partial y} .
$$

Số hạng thứ nhất chính là gradient thượng nguồn, **nguyên vẹn**. Nếu các lớp trong $$F$$ làm phần gradient của chúng rất nhỏ, chỉ số hạng thứ hai nhỏ đi. Số hạng thứ nhất vẫn đến nơi.

Sự khác biệt này cũng thấy được trên loss. Hình 3 vẽ loss huấn luyện của một mạng 56 lớp khi có và khi không có đường tắt. Mạng có quá nhiều trọng số nên không thể vẽ hết, vì vậy các tác giả bắt đầu từ các trọng số đã huấn luyện, chọn hai hướng ngẫu nhiên, rồi tính loss sau khi dịch chuyển các trọng số những lượng khác nhau theo hai hướng này. Độ cao của bề mặt là loss. Khi có đường tắt, bề mặt trông như một cái bát trơn, và một bước xuống dốc dẫn về phía cực tiểu. Khi không có, nó đầy đỉnh và thung lũng, và hướng xuống dốc thay đổi chỉ sau một quãng ngắn.

<figure class="nb-fig">
<img src="/assets/img/notebook/residual-connections-loss-surfaces.png" alt="Hai mặt loss 3 chiều tô màu từ xanh dương (thấp) đến đỏ (cao). Trái, có kết nối tắt: một mặt trơn, dốc thoai thoải, với một phễu tròn duy nhất ở giữa. Phải, không có kết nối tắt: một bề mặt hỗn loạn gồm các đỉnh nhọn và sống núi lởm chởm quanh một cực tiểu hẹp ở giữa." width="640" loading="lazy">
<figcaption>Hình 3. Loss của một mạng 56 lớp khi các trọng số đã huấn luyện của nó được dịch chuyển theo hai hướng ngẫu nhiên: (a) có kết nối tắt, (b) cùng mạng đó nhưng không có chúng.
<span class="nb-credit">Nguồn: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 11.13 (trong sách được phỏng theo Li và cộng sự, 2018). CC BY-NC-ND 4.0.</span></figcaption>
</figure>

### Tính tay hai mươi lớp {#twenty-layers-by-hand}
Lấy một chuỗi 20 lớp, mỗi lớp một nơ-ron, trong đó mỗi lớp có đạo hàm $$0.5$$. Điều này xảy ra chẳng hạn với một sigmoid tại điểm dốc nhất của nó (độ dốc 0.25) và một trọng số bằng 2. [[Backpropagation]] nhân đạo hàm của tất cả các lớp với nhau, nên gradient đến được đầu vào bằng

$$
0.5^{20} \approx 9.5 \times 10^{-7}
$$

gradient ở đầu ra, chưa đến một phần triệu.

Giờ hãy biến mỗi lớp thành một khối residual $$y = x + F(x)$$. Phần $$F$$ gọi là **nhánh** của khối. Giả sử đạo hàm của nó là $$F' = -0.1$$. Đạo hàm của cả khối là $$1 + F' = 0.9$$, và tích qua 20 khối là

$$
0.9^{20} \approx 0.12 .
$$

Vậy 12% gradient đến được nơi, thay vì một phần triệu. Bản thân các lớp truyền đi còn ít hơn trước (độ lớn 0.1 thay vì 0.5), nhưng đường tắt cộng thêm số 1 ở mỗi khối. Với $$F' = 0$$, toàn bộ gradient sẽ đến nơi.

Tổng quát, một mạng thông thường có $$L$$ lớp nhân $$L$$ con số có độ lớn bất kỳ. Một mạng residual nhân $$L$$ con số có dạng $$1 + \delta$$, trong đó $$\delta$$ là đạo hàm của nhánh. Tích của chúng vẫn có độ lớn bình thường miễn là $$\delta$$ không lớn hơn $$1/L$$ quá nhiều. Chẳng hạn với $$L = 100$$ lớp và $$\delta = 0.01$$, nó bằng $$1.01^{100} \approx 2.7$$.

### Nhiều đường đi với độ dài khác nhau {#many-paths-of-different-lengths}
Ở mỗi khối có hai lối đi tiếp: theo đường tắt hoặc qua nhánh. Ta có thể liệt kê mọi đường đi qua mạng bằng cách nhân các Jacobian của các khối ra. Với hai khối,

$$
(I + J_2)(I + J_1) = I + J_1 + J_2 + J_2 J_1 ,
$$

trong đó $$J_k$$ là Jacobian của nhánh ở khối $$k$$. Bốn số hạng là bốn đường đi: bỏ qua cả hai khối ($$I$$), chỉ dùng nhánh 1, chỉ dùng nhánh 2, hoặc dùng cả hai. Ba khối cho tám đường đi. Ở đây $$x_0$$ là đầu vào của mạng và $$x_3$$ là đầu ra của khối thứ ba:

$$
\frac{\partial x_3}{\partial x_0} = (I + J_3)(I + J_2)(I + J_1)
$$

$$
= I + J_1 + J_2 + J_3 + J_2 J_1 + J_3 J_1 + J_3 J_2 + J_3 J_2 J_1 .
$$

Mỗi khối làm số đường đi tăng gấp đôi, nên $$L$$ khối cho $$2^{L}$$ đường. Phần lớn trong số đó dùng khoảng một nửa số nhánh, giống như phần lớn các dãy $$L$$ lần tung đồng xu có khoảng $$L/2$$ mặt ngửa.

**Các đường ngắn mang phần lớn gradient.** Gradient là tổng trên tất cả các đường đi, và mỗi đường bị nhân với một Jacobian cho mỗi nhánh mà nó dùng. Lấy 20 khối, mỗi khối một nơ-ron, có các nhánh đều có độ dốc 0.1. Tất cả các đường cộng lại cho $$1.1^{20} \approx 6.7$$. Con số này đến từ đâu?

- Đường bỏ qua mọi khối đóng góp 1.
- Có 20 đường đi qua đúng một nhánh. Mỗi đường đóng góp 0.1, nên tổng cộng chúng đóng góp 2.
- Có 184,756 đường đi qua mười nhánh. Mỗi đường chỉ đóng góp $$0.1^{10}$$, nên tổng cộng chúng đóng góp khoảng 0.00002.

Các đường đi qua nhiều nhất ba nhánh đóng góp khoảng 6.0 trong số 6.7 đó.

Vì vậy Veit và cộng sự (2016) mô tả ResNet như một tập hợp gồm nhiều mạng nông hơn dùng chung trọng số. Một thí nghiệm ủng hộ cách nhìn này. Nếu bỏ một khối ở giữa một ResNet đã huấn luyện, độ chính xác của nó chỉ giảm nhẹ, vì mọi đường bỏ qua khối này vẫn hoạt động. Nếu bỏ một lớp khỏi một mạng thông thường, các dự đoán của nó trở nên vô dụng, vì mọi đường đều đi qua lớp này.

<figure class="nb-fig">
<img src="/assets/img/notebook/residual-connections-unravelled-paths.png" alt="Hai sơ đồ. (a) Một chuỗi bốn khối residual f1 đến f4, mỗi khối có một mũi tên đường tắt vòng qua và một nút cộng phía sau, đi từ đầu vào x đến đầu ra y; một đường đi được vẽ nét đứt. (b) Cùng mạng đó được khai triển thành một tổng: đầu vào x, đầu ra của riêng f1 (trắng), một mạng nhỏ f1 rồi f2 (cam), một mạng dựng từ f1, f2 và f3 (xám), và một mạng lớn hơn kết thúc bằng f4 (xanh mòng két), tất cả đi vào một nút cộng cho ra y. Đường nét đứt ở (a) xuất hiện lại ở (b)." width="560" loading="lazy">
<figcaption>Hình 4. (a) Bốn khối residual nối tiếp nhau. (b) Cùng mạng đó viết thành một tổng: đầu ra bằng đầu vào cộng với đầu ra của bốn mạng nhỏ hơn có độ sâu tăng dần (trắng, cam, xám, xanh mòng két). Mỗi mạng lấy tổng của các mạng trước làm đầu vào. Chọn đường tắt hoặc nhánh ở mỗi khối cho 2⁴ = 16 đường đi từ x đến y; đường nét đứt, dùng f₁, f₂ và f₄ nhưng bỏ qua f₃, được đánh dấu ở cả hai hình.
<span class="nb-credit">Nguồn: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 11.4. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## ResNet trong thực tế {#resnet-in-practice}
### Khối cơ bản và khối bottleneck {#basic-and-bottleneck-blocks}
ResNet làm việc trên ảnh. Bên trong mạng, mỗi vị trí của ảnh chứa một dãy số, gọi là các **kênh** (channel). Các lớp có trọng số là các phép tích chập ([[CNN]]): một phép tích chập 3×3 tính mỗi số đầu ra từ mọi kênh tại một vị trí và 8 vị trí lân cận, còn một phép tích chập 1×1 chỉ dùng các kênh tại chính vị trí đó. Để biến 256 kênh thành 256 kênh mới, một phép tích chập 3×3 cần $$9 \cdot 256$$ trọng số cho mỗi kênh đầu ra, tức tổng cộng $$9 \cdot 256 \cdot 256$$.

**Khối cơ bản** (basic block) gồm hai phép tích chập 3×3 có BatchNorm, một ReLU ở giữa, và một ReLU cuối sau phép cộng (phía bên phải của Hình 2). Các ResNet sâu hơn, với 50, 101 và 152 lớp, dùng một **khối bottleneck** rẻ hơn. Trước hết một phép tích chập 1×1 giảm số kênh, chẳng hạn từ 256 xuống 64. Sau đó phép tích chập 3×3 chỉ làm việc với 64 kênh, và một phép tích chập 1×1 thứ hai đưa số kênh trở lại 256. Không tính bias, số trọng số là:

$$
\text{basic, two 3×3 at 256 channels:} \quad 2 \cdot 9 \cdot 256^2 = 1{,}179{,}648 \text{ weights},
$$

$$
\text{bottleneck, 256→64→64→256:} \quad 256 \cdot 64 + 9 \cdot 64^2 + 64 \cdot 256 = 69{,}632 \text{ weights}.
$$

Khối bottleneck cần ít trọng số hơn khoảng 17 lần ($$1{,}179{,}648 / 69{,}632 \approx 16.9$$), và lượng tính toán cũng giảm theo cùng tỉ lệ. Nhờ đó, các mạng từ 50 lớp trở lên mới có chi phí chấp nhận được.

Hình 5 vẽ cả hai khối như trong bài báo ResNet.

<figure class="nb-fig">
<img src="/assets/img/notebook/residual-connections-resnet-blocks.png" alt="Hai sơ đồ khối residual. Trái: một đầu vào 64 chiều đi qua một phép tích chập 3x3, 64, một ReLU và một phép tích chập 3x3, 64 thứ hai; một đường tắt cong mang đầu vào vòng qua cả hai, hai luồng được cộng lại, rồi đến một ReLU. Phải: một đầu vào 256 chiều đi qua 1x1, 64, ReLU, 3x3, 64, ReLU, và 1x1, 256; một đường tắt cong mang đầu vào vòng qua chúng đến phép cộng, theo sau là một ReLU." width="640" loading="lazy">
<figcaption>Hình 5. Hai khối residual của ResNet gốc. Trái: khối cơ bản, hai phép tích chập 3×3 trên 64 kênh, dùng trong ResNet-18 và ResNet-34. Phải: khối bottleneck của ResNet-50, 101 và 152, với số kênh đi theo 256 → 64 → 64 → 256. Con số trong tên là số lớp. Ở cả hai, đầu vào được cộng vào trước ReLU cuối cùng. BatchNorm sau mỗi phép tích chập không được vẽ.
<span class="nb-credit">Nguồn: He, Zhang, Ren và Sun (2015), <a href="https://arxiv.org/abs/1512.03385">Deep Residual Learning for Image Recognition</a>, Fig. 5.</span></figcaption>
</figure>

### Khi kích thước thay đổi {#when-shapes-change}
Phép cộng $$x + F(x)$$ cần hai thứ có cùng kích thước. Ở một vài chỗ, ResNet giảm một nửa chiều cao và chiều rộng của ảnh và tăng gấp đôi số kênh. Ở đó $$F(x)$$ có kích thước khác $$x$$, nên $$x$$ cũng phải được chuyển đổi. ResNet dùng một **đường tắt chiếu** (projection shortcut) cho việc này, $$y = W_s x + F(x)$$, trong đó $$W_s$$ là một phép tích chập 1×1 với trọng số được học. Nó có bước nhảy (stride) bằng 2, nghĩa là cứ hai hàng và hai cột thì chỉ dùng một. Ở mọi khối khác, đường tắt vẫn là hàm đồng nhất, vì chỉ khi đó gradient mới đi qua nó nguyên vẹn.

### Đặt ReLU và lớp chuẩn hóa ở đâu {#where-to-put-the-relu-and-the-normalization}
Trong khối gốc, ReLU cuối nằm *sau* phép cộng. Vì vậy ở mỗi khối, giá trị đi theo đường tắt cũng phải qua một ReLU, hàm này thay các phần tử âm của nó bằng 0 và chặn gradient của chúng. ResNet **pre-activation** (He và cộng sự, 2016) chuyển BatchNorm (BN) và ReLU lên đầu nhánh,

$$
y = x + F\big(\mathrm{ReLU}(\mathrm{BN}(x))\big) ,
$$

trong đó $$F$$ giờ chỉ các lớp còn lại. Trên đường tắt không còn gì ngoài các phép cộng. Khi đó đầu ra $$x_L$$ của khối cuối bằng đúng đầu ra $$x_\ell$$ của một khối $$\ell$$ bất kỳ trước đó cộng với đầu ra của tất cả các nhánh sau nó. Vậy gradient tại $$x_L$$ đến được mọi khối $$\ell$$ nguyên vẹn, cộng thêm các phần đi qua các nhánh. Các mạng rất sâu nhờ đó dễ huấn luyện hơn: trên CIFAR-10, lỗi kiểm tra của một ResNet 1,001 lớp giảm từ 7.61% xuống 4.92%.

Transformer cũng có hai phiên bản như vậy, với LayerNorm thay chỗ cho BatchNorm và ReLU. Trong **post-norm**, thiết kế ban đầu, LayerNorm nằm sau phép cộng. Trong **pre-norm**, dùng trong GPT-2 và phần lớn các mô hình sau đó, nó nằm ở đầu mỗi nhánh. Pre-norm dễ huấn luyện hơn cũng vì lý do đó: trên đường tắt không có gì làm gradient thay đổi. Bài [[Transformer]] so sánh hai cách này.

### Luồng residual lớn dần theo độ sâu {#the-stream-grows-with-depth}
Vector chạy dọc theo các đường tắt từ khối này sang khối khác gọi là **luồng residual** (residual stream). Đường đi thông suốt này có một nhược điểm: mỗi khối đều cộng thêm gì đó vào luồng, và không có gì làm nó nhỏ lại, nên các phần tử của nó lớn dần theo độ sâu. Ta đo độ lớn của chúng bằng phương sai. Phương sai tăng nhanh hay chậm tùy vào việc các nhánh có lớp chuẩn hóa hay không.

**Có chuẩn hóa thì tăng chậm.** Một lớp chuẩn hóa ở đầu nhánh đưa đầu vào của nhánh về một thang đo cố định, nên đầu ra của nhánh có cùng phương sai dù luồng lớn đến đâu. Giả sử phương sai này là 1. Lúc bắt đầu huấn luyện, đầu ra của các nhánh gần như độc lập với luồng, nên các phương sai cộng lại. Một luồng bắt đầu với phương sai 1 sẽ có phương sai $$1 + 10 = 11$$ sau 10 khối. Tổng quát, với $$x_0$$ là đầu vào, $$x_L$$ là luồng sau $$L$$ khối và $$F_k$$ là đầu ra của nhánh $$k$$,

$$
\mathrm{Var}(x_L) \approx \mathrm{Var}(x_0) + \sum_{k=1}^{L} \mathrm{Var}\big(F_k\big) ,
$$

nên mỗi khối cộng thêm cùng một lượng.

**Không có chuẩn hóa thì tăng theo cấp số nhân.** Lấy một nhánh khởi tạo kiểu He bắt đầu bằng ReLU, như khối pre-activation ở trên. Khởi tạo He được chọn sao cho một ReLU theo sau bởi một lớp trọng số giữ nguyên phương sai. Vậy đầu ra của nhánh có phương sai xấp xỉ phương sai của luồng mà nó đọc vào. Khối đầu tiên đọc phương sai 1 và cộng thêm 1, thành 2. Khối thứ hai đọc 2 và cộng thêm 2, thành 4. Mỗi khối làm phương sai *tăng gấp đôi*, và sau 24 khối nó đã lớn gấp $$2^{24} \approx 1.7 \times 10^7$$ lần. (Nếu nhánh bắt đầu bằng lớp trọng số thì trước đó không có ReLU nào bỏ đi một nửa các bình phương. Khi đó đầu ra của nó có phương sai gấp đôi phương sai nó đọc vào, và mức tăng còn nhanh hơn nữa.)

Vì vậy các mạng residual sâu thường có một lớp chuẩn hóa trong mỗi nhánh. Có hai cách phổ biến để chống mức tăng chậm còn lại:

- **Cho mỗi nhánh bắt đầu từ 0.** BatchNorm cuối cùng trong một nhánh nhân đầu ra của nó với một số học được $$\gamma$$. Nếu $$\gamma$$ bắt đầu từ 0, lúc đầu mọi nhánh đều cộng thêm 0, và mọi khối khởi đầu là hàm đồng nhất.
- **Làm cho các nhánh nhỏ đi.** Với $$N$$ nhánh trong mạng (mỗi khối Transformer có hai nhánh), GPT-2 nhân trọng số ban đầu của lớp cuối trong mỗi nhánh với $$1/\sqrt{N}$$. Phương sai của mỗi đầu ra nhờ đó được chia cho $$N$$. Khi đó cả $$N$$ nhánh cộng lại chỉ thêm khoảng bằng một nhánh trước kia, dù mạng sâu bao nhiêu ([[Initialization and Normalization]]).

## Luồng residual trong Transformer {#the-residual-stream-in-transformers}
Transformer đọc một văn bản như một chuỗi các token, những mẩu cỡ một từ. Mỗi token bắt đầu bằng một vector $$x_0$$, gọi là **embedding** của nó. Sau đó mạng thay đổi vector này bằng hai loại nhánh: **attention**, mang thông tin từ các token khác vào, và một MLP, xử lý riêng từng token. Mỗi nhánh $$f_\ell$$ cộng đầu ra của mình vào vector:

$$
x_\ell = x_{\ell-1} + f_\ell(x_{\ell-1}) , \qquad x_L = x_0 + \sum_{\ell=1}^{L} f_\ell(x_{\ell-1}) .
$$

Ở đây $$L$$ là số nhánh. (Để công thức ngắn gọn, phép chuẩn hóa bên trong $$f_\ell$$ không được viết ra.) Công thức thứ hai nói rằng vector cuối cùng của một token bằng embedding của nó cộng với tổng của mọi thứ mà tất cả các nhánh đã thêm vào.

Có thể hình dung **luồng residual** như một cuốn sổ ghi chú được chuyền tay nhau. [[Attention]] đọc nó và ghi vào thông tin lấy từ các token khác. Một MLP đọc nó và ghi vào các đặc trưng mới. Không nhánh nào xóa cuốn sổ, nên một lớp ở sau vẫn đọc được những gì một lớp ở trước đã ghi. Phần lớn nghiên cứu về những gì diễn ra bên trong các mô hình ngôn ngữ (gọi là interpretability) mô tả chúng theo cách này. Nó cũng giúp giải thích vì sao thường có thể bỏ một lớp khỏi một mô hình đã huấn luyện mà chỉ mất một chút độ chính xác: luồng vẫn mang những gì mọi lớp khác đã ghi.

## Các loại đường tắt khác {#other-kinds-of-skip-connection}
Một số mạng dùng đường tắt theo cách khác:

- **Đặt cạnh nhau thay vì cộng (ghép nối, concatenation).** Trong DenseNet, mỗi lớp nhận đầu ra của các lớp trước đặt cạnh nhau, như những kênh thêm vào. U-Net được dùng để gán nhãn cho từng pixel của ảnh (phân đoạn ảnh) và để khử nhiễu trong nhiều [[Diffusion Models]], các mô hình sinh ảnh. Nửa đầu của nó thu nhỏ ảnh từng bước, nửa sau phóng to ảnh trở lại. Các đường tắt đưa đầu ra của nửa đầu đến các lớp có cùng kích thước ở nửa sau. Nhờ vậy các chi tiết nhỏ, vốn bị mất ở phần giữa thu nhỏ, vẫn đến được đầu ra.
- **Được điều khiển bằng một cổng.** Highway network, ra đời cùng năm với ResNet, tính $$y = T(x) \odot F(x) + (1 - T(x)) \odot x$$. Mỗi phần tử của cổng học được $$T(x)$$ nằm giữa 0 và 1, và $$\odot$$ nhân theo từng phần tử. Ở chỗ cổng bằng 1, đầu ra là $$F(x)$$, còn ở chỗ cổng bằng 0, đầu ra là $$x$$. [[RNN|LSTM]], một mạng đọc chuỗi từng bước một, dùng một ý tưởng tương tự từ bước thời gian này sang bước tiếp theo. ResNet cho thấy đường tắt hoạt động được mà không cần cổng, đơn giản hơn.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một mạng có một nơ-ron mỗi lớp gồm 10 khối residual, và mọi nhánh có đạo hàm $$F' = -0.2$$. Bao nhiêu phần gradient ở đầu ra đến được đầu vào, và một chuỗi thường gồm 10 lớp, mỗi lớp có đạo hàm $$0.2$$, thì cho bao nhiêu?</summary>

Đạo hàm của mỗi khối residual là $$1 + F' = 0.8$$, và $$0.8^{10} \approx 0.107$$, nên khoảng 11% đến được nơi. Trong chuỗi thường, các thừa số là 0.2, cho $$0.2^{10} \approx 1.0 \times 10^{-7}$$, một phần mười triệu.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Có người thay mọi đường tắt đồng nhất trong ResNet bằng một phép tích chập $$1 \times 1$$ được học, "cho linh hoạt hơn". Họ mất gì?</summary>

Họ mất con đường mà gradient đi qua nguyên vẹn. Với đường tắt đồng nhất, Jacobian của khối là $$I + \partial F / \partial x$$, và $$I$$ chuyển gradient thượng nguồn đi nguyên như cũ. Với một phép tích chập học được $$W_s$$ trên đường tắt, $$I$$ trở thành $$W_s$$. Khi đó gradient bị nhân với một ma trận trọng số ở mỗi khối, như trong mạng thông thường, và lại có thể biến mất hoặc bùng nổ. Chỉ nên dùng những phép tích chập như vậy ở chỗ kích thước thay đổi.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Luồng residual bắt đầu với phương sai 1, và mỗi khối trong 24 khối cộng thêm một đầu ra độc lập có phương sai 1. Cuối cùng phương sai bằng bao nhiêu, và cách khởi tạo kiểu GPT-2 thay đổi điều đó thế nào?</summary>

Các phương sai cộng lại: $$1 + 24 = 25$$. GPT-2 nhân trọng số đầu ra của mỗi nhánh với $$1/\sqrt{N}$$, ở đây với $$N = 24$$ nhánh. Phương sai của mỗi nhánh trở thành $$1/24$$, nên cộng lại chúng thêm $$24 \cdot \tfrac{1}{24} = 1$$ và luồng kết thúc ở $$1 + 1 = 2$$. Với số khối khác, kết quả vẫn là 2.

</details>

## Tìm hiểu thêm {#learn-more}
- [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/): chương 11 (Residual networks), gồm cả lý do chúng giúp gradient và cách chúng tương tác với chuẩn hóa.
- [Dive into Deep Learning](https://d2l.ai/): chương Modern Convolutional Neural Networks, phần về mạng residual (ResNet), kèm code.
- [CS231n course notes](https://cs231n.github.io/): phần kiến trúc CNN (ResNet).
