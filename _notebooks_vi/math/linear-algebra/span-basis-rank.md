---
title: Span, Basis and Rank
subtitle: "Không gian sinh, cơ sở và hạng"
updated: 2027-01-01
order: 5
tags: [linear-algebra]
aliases: [Rank, Basis, Linear Independence]
---

> **Vì sao quan trọng?** Một ma trận hay một tập dữ liệu có thể có hàng nghìn cột nhưng chỉ có một số ít hướng thực sự độc lập. Hạng (rank) đếm số hướng đó. Nó quyết định một hệ phương trình tuyến tính có nghiệm duy nhất hay không, giải thích vì sao hồi quy với các đặc trưng cộng tuyến có vô số nghiệm, và vì sao các kỹ thuật hạng thấp (low-rank) như LoRA có thể fine-tune một mô hình lớn chỉ với một phần rất nhỏ số tham số của nó.

**Cần biết trước:** [[Vectors]] · [[Matrices]]<br>**Đọc tiếp:** [[Eigenvalues and Eigenvectors]] · [[Singular Value Decomposition]] · [[PCA]]
{: .nb-path}

## Bạn có thể đến được những điểm nào? {#which-points-can-you-reach}

Lấy vài mũi tên và đi dọc theo chúng, xa bao nhiêu tùy ý, tiến hay lùi đều được. Những nơi bạn tới được gọi là **không gian sinh** (span) của các mũi tên đó. Có những bộ mũi tên đưa bạn tới mọi nơi. Có những bộ khiến bạn mắc kẹt trên một đường thẳng, dù có bao nhiêu mũi tên đi nữa.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/span-basis-rank.svg" alt="" width="120" height="84">
<div markdown="1">

**Chỉ có hai hướng đi.** Bắt đầu với hai mũi tên trong mặt phẳng. Bạn có tới được mọi điểm không? Và nếu cả hai nằm dọc theo cùng một đường thẳng thì sao?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="span" data-config='{"a":[2,1],"b":[-1,1]}'></div>
<figcaption>Bấm nút để chạy. Mỗi chấm xanh lá là một điểm tới được sau một số bước dọc theo a = (2, 1) và dọc theo b = (−1, 1). Sau đó bấm “cùng một hướng” rồi chạy lại.</figcaption>
</figure>

Bạn thấy gì?

- **Hai hướng khác nhau thì tới được cả mặt phẳng.** Với các nửa bước, bạn thấy một lưới chấm; với mọi số thực thì không còn khe hở nào.
- **Hai mũi tên trên cùng một đường thẳng chỉ tới được đường thẳng đó.** Mũi tên thứ hai chỉ là hành khách: nó không thêm được gì.
- **Điều quan trọng là số hướng khác nhau**, không phải số mũi tên. Con số đó gọi là **hạng** (rank).

Trong không gian 3 chiều cũng vậy. Giả sử bạn chỉ được di chuyển theo hai hướng, $$\mathbf{a} = (1, 0, 1)$$ và $$\mathbf{b} = (0, 1, 1)$$ trong không gian 3 chiều, đi xa bao nhiêu tùy ý, tiến hay lùi đều được. Mọi nơi bạn có thể đến đều có dạng

$$
c_1 \mathbf{a} + c_2 \mathbf{b} = (c_1,\ c_2,\ c_1 + c_2), \qquad c_1, c_2 \in \mathbb{R}.
$$

Một tổng như vậy là một **tổ hợp tuyến tính** (linear combination) của $$\mathbf{a}$$ và $$\mathbf{b}$$, và tập hợp tất cả các tổ hợp đó là **không gian sinh** (span) của chúng. Ở đây không gian sinh là một mặt phẳng đi qua gốc tọa độ: mọi điểm đến được đều có tọa độ thứ ba bằng tổng hai tọa độ đầu. Điểm $$(1, 1, 5)$$ không nằm trên mặt phẳng đó, nên không có cách chọn $$c_1, c_2$$ nào đến được nó.

Bây giờ lấy $$\mathbf{c} = (1, \tfrac12, 1)$$ và $$\mathbf{d} = 2\mathbf{c}$$. Vẫn là hai vector, nhưng $$\mathbf{d}$$ không đem lại gì mới: mọi tổ hợp $$c_1 \mathbf{c} + c_2 \mathbf{d} = (c_1 + 2c_2)\, \mathbf{c}$$ đều là bội của $$\mathbf{c}$$. Không gian sinh chỉ là một đường thẳng.

<figure class="nb-fig">
<svg viewBox="0 0 600 300" width="600" role="img" aria-label="Trái: hai vector độc lập trong 3 chiều sinh ra một mặt phẳng. Phải: hai vector song song chỉ sinh ra một đường thẳng.">
<polygon class="f1" fill-opacity="0.15" points="124.1,252.2 253.7,122.6 182.4,44.8 52.8,174.4"/>
<polygon class="c1 thin" points="124.1,252.2 253.7,122.6 182.4,44.8 52.8,174.4"/>
<line class="ax" x1="150.0" y1="160.0" x2="255.6" y2="160.0"/>
<text class="ts" x="259.6" y="164.0">x</text>
<line class="ax" x1="150.0" y1="160.0" x2="91.9" y2="202.2"/>
<text class="ts" x="79.9" y="206.2">y</text>
<line class="ax" x1="150.0" y1="160.0" x2="150.0" y2="64.0"/>
<text class="ts" x="154.0" y="60.0">z</text>
<line class="c2 thick" x1="150.0" y1="160.0" x2="191.6" y2="118.4"/><polygon class="f2" points="198.0,112.0 194.8,121.5 188.5,115.2"/>
<line class="c3 thick" x1="150.0" y1="160.0" x2="129.7" y2="137.8"/><polygon class="f3" points="123.6,131.2 133.0,134.8 126.4,140.9"/>
<text class="t" x="204.0" y="114.0">a = (1, 0, 1)</text>
<text class="t" x="31.6" y="133.2">b = (0, 1, 1)</text>
<circle class="f1" cx="172.6" cy="104.3" r="3.5"/>
<text class="ts" x="178.6" y="100.3">0.8a + 0.6b</text>
<text class="tb tc" x="150" y="290">span{a, b}: một mặt phẳng (hạng 2)</text>
<line class="c1 thick" stroke-opacity="0.35" x1="383.9" y1="233.0" x2="530.0" y2="71.7"/>
<line class="ax" x1="450.0" y1="160.0" x2="555.6" y2="160.0"/>
<text class="ts" x="559.6" y="164.0">x</text>
<line class="ax" x1="450.0" y1="160.0" x2="391.9" y2="202.2"/>
<text class="ts" x="379.9" y="206.2">y</text>
<line class="ax" x1="450.0" y1="160.0" x2="450.0" y2="64.0"/>
<text class="ts" x="454.0" y="60.0">z</text>
<line class="c3 thick" x1="450.0" y1="160.0" x2="499.6" y2="105.2"/><polygon class="f3" points="505.7,98.6 503.0,108.3 496.3,102.2"/>
<line class="c2 thick" x1="450.0" y1="160.0" x2="471.8" y2="135.9"/><polygon class="f2" points="477.8,129.3 475.1,139.0 468.5,132.9"/>
<text class="t" x="485.8" y="141.3">c = (1, ½, 1)</text>
<text class="t" x="513.7" y="102.6">d = 2c</text>
<text class="tb tc" x="450" y="290">span{c, d}: chỉ một đường thẳng (hạng 1)</text>
</svg>
<figcaption>Hình 1. Trái: a = (1, 0, 1) và b = (0, 1, 1) chỉ theo hai hướng khác nhau, nên các tổ hợp của chúng lấp đầy một mặt phẳng (phần tô màu); dấu chấm là 0.8a + 0.6b. Phải: d = 2c chỉ cùng hướng với c, nên mọi tổ hợp đều nằm trên một đường thẳng. Hai vector, nhưng chỉ một hướng.</figcaption>
</figure>

Không gian sinh luôn là một **không gian con** (subspace): nó chứa $$\mathbf{0}$$ (lấy mọi hệ số bằng 0), và tổng hay bội của các điểm đến được thì cũng đến được. Các đường thẳng và mặt phẳng đi qua gốc tọa độ là không gian con; một mặt phẳng không đi qua gốc thì không phải.

## Độc lập tuyến tính {#linear-independence}

Sự khác nhau giữa hai hình là có một vector bị thừa hay không. Các vector $$\mathbf{v}_1, \dots, \mathbf{v}_k$$ là **độc lập tuyến tính** (linearly independent) nếu tổ hợp duy nhất cho ra vector không là tổ hợp tầm thường (mọi hệ số bằng 0):

$$
c_1 \mathbf{v}_1 + \dots + c_k \mathbf{v}_k = \mathbf{0} \quad \Rightarrow \quad c_1 = \dots = c_k = 0 .
$$

Nếu không, chúng là **phụ thuộc tuyến tính**: có một hệ số $$c_i$$ khác 0 cho phép bạn biểu diễn $$\mathbf{v}_i$$ theo các vector còn lại, nên $$\mathbf{v}_i$$ là vector thừa, không đóng góp gì thêm cho không gian sinh.

**Ví dụ.** $$(1, 0)$$, $$(0, 1)$$ và $$(1, 1)$$ phụ thuộc tuyến tính, vì

$$
1 \cdot (1, 0) + 1 \cdot (0, 1) - 1 \cdot (1, 1) = (0, 0) .
$$

Hai vector bất kỳ trong số đó thì độc lập, và hai vector bất kỳ đã đủ sinh ra toàn bộ mặt phẳng. Trong $$\mathbb{R}^n$$, bạn không bao giờ có nhiều hơn $$n$$ vector độc lập.

Vì sao tính độc lập quan trọng: nó làm cho tọa độ là **duy nhất**. Nếu $$\mathbf{x} = \sum_i c_i \mathbf{v}_i = \sum_i c'_i \mathbf{v}_i$$, trừ hai vế cho nhau ta được $$\sum_i (c_i - c'_i) \mathbf{v}_i = \mathbf{0}$$; tính độc lập buộc $$c_i = c'_i$$. Với các vector phụ thuộc, cùng một điểm có vô số cách mô tả, và đó chính là vấn đề của bài toán hồi quy ở phần dưới.

## Cơ sở, số chiều và tọa độ {#basis-dimension-and-coordinates}

Một **cơ sở** (basis) của một không gian con là một tập vector vừa sinh ra không gian đó vừa độc lập tuyến tính. Nói cách khác, đó là một tập sinh không có vector thừa, hay một tập độc lập không thể thêm vector nào mà vẫn độc lập. Mọi cơ sở của cùng một không gian con đều có cùng số vector; con số đó là **số chiều** (dimension) của nó. Mặt phẳng trong Hình 1 có số chiều 2 (cơ sở $$\mathbf{a}, \mathbf{b}$$), đường thẳng có số chiều 1 (cơ sở $$\mathbf{c}$$).

Cơ sở chính tắc $$\mathbf{e}_1 = (1, 0), \mathbf{e}_2 = (0, 1)$$ chỉ là một lựa chọn. Thay vào đó, hãy lấy $$\mathbf{b}_1 = (1, 1)$$ và $$\mathbf{b}_2 = (1, -1)$$. Điểm $$\mathbf{x} = (3, 1)$$ có tọa độ chính tắc $$(3, 1)$$, nhưng trong cơ sở mới ta cần tìm $$c_1, c_2$$ sao cho $$c_1 \mathbf{b}_1 + c_2 \mathbf{b}_2 = \mathbf{x}$$:

$$
c_1 + c_2 = 3, \quad c_1 - c_2 = 1 \quad \Rightarrow \quad c_1 = 2, \ c_2 = 1 .
$$

Kiểm tra: $$2(1, 1) + 1(1, -1) = (3, 1)$$. ✓ Dưới dạng ma trận, với các vector cơ sở là các cột của $$B$$, ta có $$\mathbf{x} = B\mathbf{c}$$, nên tọa độ mới là $$\mathbf{c} = B^{-1}\mathbf{x}$$. Đây là một phép **đổi cơ sở** (change of basis). Điểm không hề di chuyển; chỉ có cách mô tả nó thay đổi.

Có hai trường hợp đặc biệt rất hay gặp.

- **Cơ sở trực chuẩn.** Nếu các vector cơ sở có độ dài đơn vị và đôi một vuông góc, thì $$B^{-1} = B^\top$$ và mỗi tọa độ chỉ là một [[Dot Product|tích vô hướng]], $$c_i = \mathbf{b}_i^\top \mathbf{x}$$. Hai vector $$\mathbf{b}_1, \mathbf{b}_2$$ của ta trở thành trực chuẩn sau khi chia cho $$\sqrt2$$.
- **Cơ sở riêng.** Trong một cơ sở gồm các [[Eigenvectors|vector riêng]] của ma trận $$A$$, áp $$A$$ chỉ đơn giản là co giãn từng tọa độ. Chọn đúng cơ sở là cách mà [[Eigenvalues and Eigenvectors]], [[Singular Value Decomposition|SVD]] và [[PCA]] biến những bài toán khó thành đơn giản.

## Hạng của ma trận {#the-rank-of-a-matrix}

Một ma trận $$A$$ kích thước $$m \times n$$ biến $$\mathbf{x} \in \mathbb{R}^n$$ thành $$A\mathbf{x} \in \mathbb{R}^m$$, và $$A\mathbf{x}$$ là một tổ hợp các cột của $$A$$ với hệ số $$x_1, \dots, x_n$$ ([[Matrices]]). Vậy tập hợp mọi đầu ra là không gian sinh bởi các cột, gọi là **không gian cột** (column space). Số chiều của nó là **hạng** của $$A$$:

$$
\operatorname{rank}(A) = \text{number of independent columns} = \dim(\text{column space}) .
$$

Tức là hạng bằng số cột độc lập tuyến tính. Một điều đáng chú ý: số **hàng** độc lập tuyến tính cũng đúng bằng con số đó. Vậy $$\operatorname{rank}(A) \le \min(m, n)$$, và một ma trận có **hạng đầy đủ** (full rank) khi dấu bằng xảy ra.

### Tìm hạng bằng phép khử {#rank-by-elimination}

Lấy

$$
A = \begin{bmatrix} 1 & 2 & 3 \\ 2 & 4 & 6 \\ 1 & 0 & 1 \end{bmatrix} .
$$

Nó có ba cột, nhưng chỉ có hai hướng khác nhau: cột 3 bằng cột 1 cộng cột 2. Vậy hạng của nó là 2. Phép khử tìm ra điều này mà không cần tinh mắt.

<details class="nb-more" markdown="1">
<summary markdown="span">Thử làm: bạn có tìm được hạng bằng phép khử không?</summary>

Các phép biến đổi hàng (trừ một hàng cho bội của một hàng khác) không làm thay đổi việc tổ hợp nào của các cột bằng vector không, nên chúng giữ nguyên hạng. Lấy hàng 2 trừ 2 lần hàng 1, và hàng 3 trừ hàng 1:

$$
\begin{bmatrix} 1 & 2 & 3 \\ 0 & 0 & 0 \\ 0 & -2 & -2 \end{bmatrix} .
$$

Còn hai hàng khác không với các phần tử trụ (pivot) ở cột 1 và cột 2, nên hạng bằng 2. Bạn cũng có thể thấy trực tiếp: hàng 2 bằng hai lần hàng 1, và cột 3 bằng cột 1 cộng cột 2. Ba cột, nhưng chỉ hai hướng. Không gian cột là một mặt phẳng trong $$\mathbb{R}^3$$, và phần lớn các vector $$\mathbf{b}$$ không nằm trong đó, nên $$A\mathbf{x} = \mathbf{b}$$ thường vô nghiệm.

</details>

### Ma trận hạng một {#rank-one-matrices}

Những ma trận khác không đơn giản nhất có hạng 1. Chúng là một cột nhân một hàng, tức một tích ngoài $$\mathbf{u}\mathbf{v}^\top$$. Với $$\mathbf{u} = (1, 2)$$ và $$\mathbf{v} = (3, 4)$$,

$$
\mathbf{u}\mathbf{v}^\top = \begin{bmatrix} 3 & 4 \\ 6 & 8 \end{bmatrix} .
$$

Cột 1 là $$3\mathbf{u}$$ và cột 2 là $$4\mathbf{u}$$. Nói chung, cột $$j$$ là $$v_j \mathbf{u}$$, nên mọi cột đều nằm trên một đường thẳng.

Các hạng lớn hơn được ghép từ những ma trận này: mọi ma trận hạng $$r$$ đều là tổng của $$r$$ ma trận hạng một. [[Singular Value Decomposition]] tìm ra tổng tốt nhất như vậy.

Có hai quy tắc cho biết hạng thay đổi thế nào khi bạn nhân hoặc cộng:

- **Một tích không thể có hạng lớn hơn hạng của mỗi thừa số:** $$\operatorname{rank}(AB) \le \min(\operatorname{rank} A, \operatorname{rank} B)$$. Khi tính $$AB\mathbf{x}$$, vector đi qua $$B$$ trước rồi mới đến $$A$$. Những hướng bị $$B$$ ép về 0 đã mất trước khi đến $$A$$, và mọi đầu ra đều nằm trong không gian cột của $$A$$.
- **Một tổng có hạng tối đa bằng hai hạng cộng lại:** $$\operatorname{rank}(A + B) \le \operatorname{rank} A + \operatorname{rank} B$$. Các cột của nó được tạo từ các cột của $$A$$ và các cột của $$B$$ gộp lại.

Quy tắc thứ nhất có một hệ quả trong [[Attention]], nơi một chuỗi $$n$$ token cho ra một bảng điểm số $$n \times n$$ là $$QK^\top$$, với $$Q$$ và $$K$$ kích thước $$n \times d_k$$. Hạng của bảng này tối đa là $$d_k$$, dù chuỗi dài đến đâu. Với $$n = 1000$$ và $$d_k = 64$$, bảng có một triệu phần tử nhưng hạng tối đa là 64.

## Không gian null và định lý hạng–số chiều null {#null-space-and-ranknullity}

Mặt kia của hạng là những gì bị mất đi. **Không gian null** (null space, còn gọi là hạt nhân) của $$A$$ là tập các đầu vào bị đưa về 0, $$\{\mathbf{x} : A\mathbf{x} = \mathbf{0}\}$$. Với $$A$$ của ta, cột 3 = cột 1 + cột 2 nghĩa là

$$
A \begin{bmatrix} 1 \\ 1 \\ -1 \end{bmatrix} = \mathbf{0},
$$

và mọi bội của $$(1, 1, -1)$$ cũng nằm trong không gian null.

**Định lý hạng–số chiều null** (rank–nullity theorem) nói rằng hai số chiều này cộng lại bằng số chiều đầu vào:

$$
\operatorname{rank}(A) + \dim(\text{null space of } A) = n .
$$

Nói bằng lời: mỗi chiều trong $$n$$ chiều đầu vào hoặc được giữ lại thành một hướng đầu ra, hoặc bị ép về 0. Với $$A$$ của ta: $$2 + 1 = 3$$.

Điều này phân loại được mọi hệ tuyến tính $$A\mathbf{x} = \mathbf{b}$$:

- Hệ có nghiệm đúng khi $$\mathbf{b}$$ nằm trong không gian cột.
- Nếu $$\mathbf{x}_0$$ là một nghiệm, thì mọi nghiệm có dạng $$\mathbf{x}_0 + \mathbf{z}$$ với $$\mathbf{z}$$ thuộc không gian null. Vậy nghiệm là duy nhất đúng khi không gian null chỉ gồm $$\{\mathbf{0}\}$$, tức hạng $$= n$$.
- Một ma trận vuông khả nghịch đúng khi nó có hạng đầy đủ, cũng tức là khi định thức của nó khác 0.

<figure class="nb-fig">
<div class="nb-widget" data-widget="matrix-transform" data-config='{"m":[[1,2],[0.5,1]],"x":[2,-1],"show_eigen":true}'></div>
<figcaption>Thử xem: ma trận có các cột (1, 0.5) và (2, 1) có hai cột song song, nên hạng bằng 1. Toàn bộ lưới sụp xuống đường thẳng đi qua (1, 0.5), hình vuông đơn vị bị ép thành một đoạn thẳng dẹt, và det A = 0. Điểm được đánh dấu x = (2, −1) sinh ra không gian null: nó rơi vào gốc tọa độ (trị riêng 0). Chỉ cần nhích nhẹ một phần tử bất kỳ, hạng sẽ nhảy lại về 2: với số dấu phẩy động, trạng thái thiếu hạng chính xác rất dễ bị phá vỡ.</figcaption>
</figure>

## Đặc trưng cộng tuyến trong hồi quy tuyến tính {#collinear-features-in-linear-regression}

[[Linear Regression]] dự đoán một giá trị mục tiêu bằng tổng có trọng số của các đặc trưng, và học các trọng số $$\mathbf{w}$$ từ dữ liệu. Điều gì xảy ra nếu một đặc trưng là tổ hợp của các đặc trưng khác, chẳng hạn $$x_3 = x_1 + x_2$$? Chuyện này rất hay gặp: tổng giá = giá trước thuế + thuế, hoặc các cột one-hot cộng với một cột hằng số. Lấy bốn mẫu, mỗi hàng một mẫu:

$$
X = \begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \\ 1 & 1 & 2 \\ 2 & 1 & 3 \end{bmatrix} .
$$

Giả sử mục tiêu là $$y = x_1 + x_2$$. Trọng số $$\mathbf{w} = (1, 1, 0)$$ khớp hoàn hảo. Nhưng $$(0, 0, 1)$$ cũng khớp hoàn hảo, vì $$x_3$$ đã chứa sẵn tổng đó. $$(-9, -9, 10)$$ cũng vậy: với mẫu cuối cùng nó cho $$-9 \cdot 2 - 9 \cdot 1 + 10 \cdot 3 = 3$$, đúng bằng $$2 + 1$$.

Các nghiệm này chỉ khác nhau một bội của $$(-1, -1, 1)$$, một vector thuộc không gian null của $$X$$: cộng thêm nó thì trọng số thay đổi, còn mọi dự đoán giữ nguyên. Vậy dự đoán là duy nhất, còn trọng số thì không. Đọc "độ quan trọng của đặc trưng" từ những trọng số như vậy là vô nghĩa.

Công thức tính trọng số cũng hỏng vì cùng lý do. Bình phương tối thiểu dẫn đến hệ phương trình chuẩn (normal equations) $$X^\top X \mathbf{w} = X^\top \mathbf{y}$$, với nghiệm $$\mathbf{w} = (X^\top X)^{-1} X^\top \mathbf{y}$$. Nghiệm này đòi hỏi $$X^\top X$$ khả nghịch. Nhưng $$X^\top X$$ luôn có cùng hạng với $$X$$, ở đây là 2, trong khi nó là ma trận $$3 \times 3$$:

$$
X^\top X = \begin{bmatrix} 6 & 3 & 9 \\ 3 & 3 & 6 \\ 9 & 6 & 15 \end{bmatrix}, \qquad \det(X^\top X) = 0 .
$$

Nó không có nghịch đảo. Có ba cách xử lý tiêu chuẩn:

- **Bỏ đặc trưng thừa** (ví dụ bỏ một trong các cột one-hot khi đã có hệ số chặn).
- **Giả nghịch đảo** (pseudo-inverse). Trong mọi nghiệm, chọn nghiệm có chuẩn nhỏ nhất. Ở đây đó là $$(\tfrac13, \tfrac13, \tfrac23)$$, nghiệm này trải trọng số ra các cột tương quan với nhau. [[Singular Value Decomposition|SVD]] tính được nghiệm này.
- **Ridge regression** (hồi quy ridge). Giải $$(X^\top X + \lambda I)\mathbf{w} = X^\top \mathbf{y}$$ với một $$\lambda > 0$$ nhỏ ([[Regularization]]). Ma trận này luôn khả nghịch, vì nó không đưa vector khác không $$\mathbf{u}$$ nào về 0: $$\mathbf{u}^\top (X^\top X + \lambda I)\mathbf{u} = \lVert X\mathbf{u} \rVert^2 + \lambda \lVert \mathbf{u} \rVert^2 > 0$$.

Có hai tình huống liên quan nên biết:

- **Nhiều đặc trưng hơn số mẫu** ($$d > n$$). Khi đó $$\operatorname{rank}(X) \le n < d$$, nên $$X^\top X$$ không bao giờ khả nghịch.
- **Các đặc trưng gần như cộng tuyến.** Nếu $$x_3$$ gần bằng, nhưng không đúng bằng, $$x_1 + x_2$$, thì $$X^\top X$$ khả nghịch, nhưng nó vẫn đưa một hướng về gần 0. Dịch trọng số theo hướng đó hầu như không làm thay đổi độ khớp, nên chỉ cần dữ liệu thay đổi một chút là trọng số có thể dịch đi rất xa.

Ở trường hợp thứ hai, hạng vẫn đầy đủ mà rắc rối thì như cũ. Vì vậy trên thực tế, câu hỏi hữu ích là ma trận gần với một ma trận hạng thấp hơn đến mức nào. Các giá trị kỳ dị (singular value) trong [[Singular Value Decomposition]] trả lời câu hỏi đó.

Hình 2 cho thấy cả ba tình huống trên dữ liệu thật: một ma trận dữ liệu thiếu hạng, một bài toán hồi quy cộng tuyến hoàn toàn, và một bài toán gần như cộng tuyến.

<figure class="nb-fig">
<img src="/assets/img/notebook/span-basis-rank-collinearity.png" alt="Ba ô hình. a: 64 giá trị kỳ dị của ma trận dữ liệu chữ số viết tay trên thang log; 61 điểm xanh dương giảm từ từ từ khoảng 2000 xuống 1, sau đó ba điểm đỏ nằm gần 10 mũ trừ 15 hoặc bằng 0, thấp hơn nhiều so với đường nét đứt biểu thị sai số làm tròn. b: sai số bình phương trung bình của một bài hồi quy về chim cánh cụt theo một bước t rời khỏi nghiệm có chuẩn nhỏ nhất; dọc theo hướng null đường cong phẳng hoàn toàn ở mức 0.139, dọc theo trọng số của chiều dài vây thì nó là một parabol. c: biểu đồ điểm của 1000 ước lượng bootstrap cho hai trọng số hồi quy; các ước lượng bình phương tối thiểu (xanh dương) tạo thành một đám mây dài và mảnh chạy từ trên trái xuống dưới phải; các ước lượng ridge (cam) tạo thành một đám mây ngắn hơn bị kéo về phía trên trái." loading="lazy">
<figcaption>Hình 2. Hạng trong dữ liệu thật. (a) Các ảnh chữ số có 64 cột điểm ảnh nhưng hạng chỉ là 61, vì ba điểm ảnh luôn trống. (b) Một hồi quy cộng tuyến hoàn toàn: đi theo một hướng thì trọng số thay đổi nhưng loss thì không. (c) Các đặc trưng gần cộng tuyến: trọng số dao động mạnh theo một hướng; ridge regression làm chúng ổn định lại. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: (a) Optical Recognition of Handwritten Digits (Alpaydin and Kaynak), UCI Machine Learning Repository, CC BY 4.0 (bản đi kèm scikit-learn); (b, c) Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Hạng thấp trong deep learning {#low-rank-in-deep-learning}

Các ma trận trọng số lớn có hạng đầy đủ theo nghĩa chính xác (nhiễu ngẫu nhiên đảm bảo điều đó), nhưng phần lớn tác động của chúng thường tập trung vào một vài hướng. Nhiều phương pháp tận dụng điều này.

- **LoRA.** [[Fine-Tuning and LoRA|LoRA]] đóng băng ma trận trọng số $$W \in \mathbb{R}^{d \times d}$$ và học một bản cập nhật hạng $$r$$, $$\Delta W = BA$$ với $$B \in \mathbb{R}^{d \times r}$$ và $$A \in \mathbb{R}^{r \times d}$$. Theo quy tắc về tích ở trên, $$\operatorname{rank}(BA) \le r$$. Với $$d = 4096$$ và $$r = 8$$, đó là $$2 \cdot 4096 \cdot 8 = 65{,}536$$ số cần huấn luyện thay vì $$4096^2 = 16{,}777{,}216$$, khoảng 0.4%.
- **Lớp phân tích nhân tử** (factorized layer). Thay $$W$$ ($$m \times n$$) bằng một tích $$UV$$ có kích thước bên trong $$r$$ giúp giảm cả số tham số lẫn số phép nhân-cộng từ $$mn$$ xuống $$r(m + n)$$. Cách này đáng dùng khi $$r$$ nhỏ hơn hẳn $$mn/(m + n)$$.
- **Embedding.** Ma trận đồng xuất hiện từ–ngữ cảnh xấp xỉ có hạng thấp; phân tích nhân tử nó cho ra các [[Embeddings|word vector]] dày đặc, con đường kinh điển để có word embedding.
- **Nút thắt cổ chai (bottleneck).** Nếu tuyến tính, bất kỳ lớp nào nén $$d$$ chiều xuống $$r < d$$ rồi đưa trở lại (như trong một attention head với $$d_k < d$$ hay một [[Autoencoders and VAEs|autoencoder]]) đều tính một hàm có hạng tối đa $$r$$: thông tin buộc phải đi qua $$r$$ con số.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tìm hạng của $$A = \begin{bmatrix} 1 & 2 & 1 \\ 2 & 4 & 0 \\ 3 & 6 & 1 \end{bmatrix}$$ và một vector khác 0 trong không gian null của nó.</summary>

Hàng 3 bằng hàng 1 cộng hàng 2, còn hàng 1 và hàng 2 không tỉ lệ với nhau, nên hạng bằng 2. Theo định lý hạng–số chiều null, không gian null có số chiều $$3 - 2 = 1$$. Cột 2 gấp đôi cột 1, nên $$A(2, -1, 0) = \mathbf{0}$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Viết $$\mathbf{x} = (4, 5)$$ theo cơ sở $$\mathbf{b}_1 = (1, 2)$$, $$\mathbf{b}_2 = (1, -1)$$.</summary>

Giải $$c_1 + c_2 = 4$$ và $$2c_1 - c_2 = 5$$: cộng hai phương trình được $$3c_1 = 9$$, nên $$c_1 = 3$$ và $$c_2 = 1$$. Kiểm tra: $$3(1, 2) + 1(1, -1) = (4, 5)$$. Điểm vẫn là điểm đó; chỉ cách mô tả nó thay đổi.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">$$(1, 2, 3)$$, $$(4, 5, 6)$$ và $$(7, 8, 9)$$ có tạo thành một cơ sở của $$\mathbb{R}^3$$ không?</summary>

Không. $$(7, 8, 9) = 2\,(4, 5, 6) - (1, 2, 3)$$, nên ba vector này phụ thuộc tuyến tính và chỉ sinh ra một mặt phẳng. Ba vector trong $$\mathbb{R}^3$$ chỉ là cơ sở khi chúng độc lập, và "trông chúng khác nhau" không phải là chứng minh.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình hồi quy có cột hệ số chặn (intercept) cùng các cột one-hot cho cả ba loại của một đặc trưng. Vì sao trọng số của nó không duy nhất, và cách sửa đơn giản nhất là gì?</summary>

Ba cột one-hot luôn cộng lại bằng cột intercept, nên ma trận dữ liệu có một hướng trong không gian null và $$X^\top X$$ suy biến. Cộng hướng đó vào trọng số không làm thay đổi dự đoán nào. Hãy bỏ một cột one-hot, hoặc dùng ridge regression hay giả nghịch đảo (xem [Đặc trưng cộng tuyến trong hồi quy tuyến tính](#collinear-features-in-linear-regression)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">LoRA với hạng $$r = 16$$ được áp dụng cho một ma trận trọng số $$1024 \times 1024$$. Có bao nhiêu số được huấn luyện, và bản cập nhật có hạng lớn nhất là bao nhiêu?</summary>

$$B$$ cỡ $$1024 \times 16$$ và $$A$$ cỡ $$16 \times 1024$$: $$2 \cdot 1024 \cdot 16 = 32{,}768$$ số, so với $$1024^2 = 1{,}048{,}576$$ của cả ma trận (khoảng 3%). Vì $$\operatorname{rank}(BA) \le 16$$, bản cập nhật chỉ thay đổi lớp theo tối đa 16 hướng độc lập.

</details>

## Tìm hiểu thêm {#learn-more}

- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): chương 2 "Linear combinations, span, and basis vectors" và chương 7 "Inverse matrices, column space and null space".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 2, mục 2.5 (độc lập tuyến tính) và 2.6 (cơ sở và hạng).
- [Linear Algebra Done Right (Axler)](https://linear.axler.net/): chương 2, "Finite-Dimensional Vector Spaces".

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Hạng và cộng tuyến trong dữ liệu thật. (a) Ma trận 1797 × 64 gồm các ảnh chữ số viết tay (mỗi hàng một ảnh, mỗi cột một điểm ảnh) có hạng 61. Ba điểm ảnh ở rìa trống trong mọi ảnh, nên các cột của chúng bằng 0 và ba giá trị kỳ dị bằng 0 nếu bỏ qua sai số làm tròn (≤ 5·10⁻¹⁵, so với giá trị lớn nhất là 2193). 61 giá trị còn lại giảm từ từ xuống 0.86, không có khoảng trống rõ rệt.

(b) Khối lượng cơ thể của 342 con chim cánh cụt được hồi quy theo một hệ số chặn, các cột one-hot cho ba loài và chiều dài vây: 5 cột, hạng 4. Hướng null z = (1, −1, −1, −1, 0) có thể cộng vào trọng số mà không tốn gì. Dọc theo hướng đó, loss giữ đúng ở mức nhỏ nhất, 0.139 kg², trong khi bất kỳ hướng nào khác, chẳng hạn thay đổi trọng số của chiều dài vây, đều làm nó tăng. Dự đoán là duy nhất, còn các trọng số thì không.

(c) Chiều dài mỏ được dự đoán từ chiều dài vây và khối lượng cơ thể (đã chuẩn hóa), hai đại lượng có tương quan 0.87, nên XᵀX/n có các trị riêng 1.87 và 0.13. Khớp lại trên 1000 mẫu bootstrap, các trọng số bình phương tối thiểu (xanh dương) dao động theo hướng gần như null (1, −1)/√2 mạnh gấp 4.3 lần so với theo hướng (1, 1)/√2. Ridge regression với λ = 0.1 n (cam) thu hẹp độ dao động của cả hai trọng số từ 0.41–0.43 xuống 0.24–0.26 (độ lệch chuẩn).

</div>
