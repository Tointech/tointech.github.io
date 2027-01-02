---
title: Span, Basis and Rank
subtitle: "Không gian sinh, cơ sở và hạng"
updated: 2027-01-02
order: 5
tags: [linear-algebra]
aliases: [Rank, Basis, Linear Independence]
---

> **Vì sao quan trọng?** Một ma trận hay một tập dữ liệu có thể có hàng nghìn cột, nhưng nhiều cột có thể chỉ lặp lại điều các cột khác đã nói. Hạng (rank) đếm xem có bao nhiêu cột thật sự khác nhau. Nó cho biết một hệ phương trình có đúng một nghiệm hay không, và vì sao một bài toán hồi quy có thể có vô số đáp án tốt như nhau khi một đầu vào tính được từ các đầu vào khác. Nó cũng giải thích vì sao một phương pháp như LoRA có thể điều chỉnh một mô hình lớn mà chỉ huấn luyện chưa tới 1% số con số của nó.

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
<figcaption>Bấm nút để chạy. Mỗi chấm xanh lá là một điểm tới được sau một số bước dọc theo a = (2, 1) và dọc theo b = (−1, 1). Chẳng hạn, 1 bước dọc theo a và 2 bước dọc theo b đưa tới (2, 1) + 2 · (−1, 1) = (0, 3). Sau đó bấm “cùng một hướng” để xoay b về đường thẳng chứa a, rồi chạy lại.</figcaption>
</figure>

Bạn thấy gì?

- **Hai hướng khác nhau thì tới được cả mặt phẳng.** Với các nửa bước, bạn thấy một lưới chấm; với mọi số thực thì không còn khe hở nào.
- **Hai mũi tên trên cùng một đường thẳng chỉ tới được đường thẳng đó.** Mũi tên thứ hai không thêm được điểm nào mới.
- **Điều quan trọng là số hướng độc lập**, không phải số mũi tên. Con số đó gọi là **hạng** (rank). Nó bằng 2 trong trường hợp thứ nhất và bằng 1 trong trường hợp thứ hai.

Trong không gian 3 chiều cũng vậy. Giả sử bạn chỉ được di chuyển theo hai hướng, $$\mathbf{a} = (1, 0, 1)$$ và $$\mathbf{b} = (0, 1, 1)$$, đi xa bao nhiêu tùy ý, tiến hay lùi đều được. Với $$c_1$$ bước dọc theo $$\mathbf{a}$$ và $$c_2$$ bước dọc theo $$\mathbf{b}$$, bạn tới

$$
c_1 \mathbf{a} + c_2 \mathbf{b} = (c_1,\ c_2,\ c_1 + c_2), \qquad c_1, c_2 \in \mathbb{R}.
$$

Một tổng như vậy là một **tổ hợp tuyến tính** (linear combination) của $$\mathbf{a}$$ và $$\mathbf{b}$$ ([[Vectors]]), và tập hợp tất cả các tổ hợp đó là **không gian sinh** (span) của chúng. Ở mọi điểm bạn tới được, thành phần thứ ba bằng tổng hai thành phần đầu. Các điểm này tạo thành một mặt phẳng đi qua gốc tọa độ. Điểm $$(1, 1, 5)$$ không nằm trên đó, vì $$1 + 1 = 2$$ chứ không phải 5, nên không có cách chọn $$c_1$$ và $$c_2$$ nào tới được nó.

Bây giờ lấy $$\mathbf{c} = (1, \tfrac12, 1)$$ và $$\mathbf{d} = 2\mathbf{c} = (2, 1, 2)$$. Vẫn là hai vector, nhưng mỗi bước dọc theo $$\mathbf{d}$$ cũng có thể đi bằng hai bước dọc theo $$\mathbf{c}$$. Mọi tổ hợp $$c_1 \mathbf{c} + c_2 \mathbf{d} = (c_1 + 2c_2)\, \mathbf{c}$$ đều là bội của $$\mathbf{c}$$, nên không gian sinh chỉ là một đường thẳng.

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

Không gian sinh luôn là một **không gian con** (subspace). Điều này nghĩa là nó chứa gốc tọa độ $$\mathbf{0}$$, và cộng hai điểm của nó, hoặc nhân một điểm với một số, không bao giờ đưa ta ra ngoài. Các đường thẳng và mặt phẳng đi qua gốc tọa độ là không gian con. Một mặt phẳng không đi qua gốc thì không phải, vì nó không chứa $$\mathbf{0}$$.

## Độc lập tuyến tính {#linear-independence}

Ở bên phải Hình 1, có thể bỏ một vector mà không mất điểm nào. Ở bên trái, cần cả hai. Các vector là **phụ thuộc tuyến tính** (dependent) nếu có một vector là tổ hợp tuyến tính của các vector còn lại, và **độc lập tuyến tính** (linearly independent) nếu không có vector nào như vậy.

Có một cách kiểm tra điều này mà không phải thử lần lượt từng vector. Hãy hỏi những tổ hợp nào của các vector $$\mathbf{v}_1, \dots, \mathbf{v}_k$$ cho ra vector 0. Lấy 0 lần mỗi vector thì luôn được. Các vector là độc lập nếu đó là cách duy nhất:

$$
c_1 \mathbf{v}_1 + \dots + c_k \mathbf{v}_k = \mathbf{0} \quad \Rightarrow \quad c_1 = \dots = c_k = 0 .
$$

Mũi tên đọc là "suy ra". Nếu còn cách khác, thì có một số $$c_i$$ khác 0. Khi đó bạn có thể chia cho nó và viết $$\mathbf{v}_i$$ thành tổ hợp của các vector còn lại, nên các vector là phụ thuộc, và $$\mathbf{v}_i$$ không thêm được gì cho không gian sinh.

**Ví dụ.** $$(1, 0)$$, $$(0, 1)$$ và $$(1, 1)$$ phụ thuộc tuyến tính, vì

$$
1 \cdot (1, 0) + 1 \cdot (0, 1) - 1 \cdot (1, 1) = (0, 0) .
$$

Viết cách khác, $$(1, 1) = (1, 0) + (0, 1)$$. Hai vector bất kỳ trong ba vector này thì độc lập, vì chúng không nằm trên cùng một đường thẳng, và hai vector bất kỳ đã đủ sinh ra toàn bộ mặt phẳng. Vì vậy một vector thứ ba trong mặt phẳng luôn là tổ hợp của chúng. Tương tự, trong $$\mathbb{R}^n$$, bạn không bao giờ có nhiều hơn $$n$$ vector độc lập.

Tính độc lập làm cho cách mô tả là **duy nhất**: mỗi điểm trong không gian sinh chỉ viết được thành tổ hợp của các vector theo một cách. Để thấy vì sao, giả sử một điểm có hai cách mô tả, một cách dùng các số $$c_i$$ và một cách dùng các số $$c'_i$$, tức là $$\mathbf{x} = \sum_i c_i \mathbf{v}_i = \sum_i c'_i \mathbf{v}_i$$. Trừ hai cách cho nhau, ta được $$\sum_i (c_i - c'_i) \mathbf{v}_i = \mathbf{0}$$. Với các vector độc lập, mọi con số trong một tổng như vậy phải bằng 0, nên $$c_i = c'_i$$ với mọi $$i$$. Với các vector phụ thuộc, cùng một điểm có vô số cách mô tả. Điều này gây ra vấn đề của bài toán hồi quy [ở phần dưới](#collinear-features-in-linear-regression).

## Cơ sở, số chiều và tọa độ {#basis-dimension-and-coordinates}

Một **cơ sở** (basis) của một không gian con là một tập vector vừa đủ: các vector sinh ra không gian con đó, và chúng độc lập, nên không thể bỏ vector nào. Mặt phẳng trong Hình 1 có cơ sở $$\mathbf{a}, \mathbf{b}$$, còn đường thẳng có cơ sở $$\mathbf{c}$$. Một không gian con có nhiều cơ sở, nhưng tất cả đều có cùng số vector. Con số đó là **số chiều** (dimension) của không gian con: 2 với mặt phẳng, 1 với đường thẳng.

Các con số mô tả một điểm trong một cơ sở gọi là **tọa độ** (coordinates) của nó. Thông thường ta dùng cơ sở chính tắc $$\mathbf{e}_1 = (1, 0)$$, $$\mathbf{e}_2 = (0, 1)$$. Trong cơ sở này, điểm $$\mathbf{x} = (3, 1)$$ có tọa độ 3 và 1, vì $$\mathbf{x} = 3\mathbf{e}_1 + 1\mathbf{e}_2$$. Bây giờ lấy một cơ sở khác, $$\mathbf{b}_1 = (1, 1)$$ và $$\mathbf{b}_2 = (1, -1)$$. Ta cần các số $$c_1, c_2$$ sao cho $$c_1 \mathbf{b}_1 + c_2 \mathbf{b}_2 = (3, 1)$$. So sánh thành phần thứ nhất và thứ hai cho ta hai phương trình; cộng chúng lại được $$2c_1 = 4$$:

$$
c_1 + c_2 = 3, \quad c_1 - c_2 = 1 \quad \Rightarrow \quad c_1 = 2, \ c_2 = 1 .
$$

Kiểm tra: $$2(1, 1) + 1(1, -1) = (3, 1)$$. ✓ Vậy cùng điểm đó có tọa độ $$(2, 1)$$ trong cơ sở mới. Điểm không hề di chuyển; chỉ có cách mô tả nó thay đổi. Việc này gọi là **đổi cơ sở** (change of basis).

Dùng ma trận thì nó gọn thành một công thức. Gọi $$B$$ là ma trận có các cột là $$\mathbf{b}_1$$ và $$\mathbf{b}_2$$, và $$\mathbf{c} = (c_1, c_2)$$. Theo góc nhìn theo cột trong bài [[Matrices]], $$B\mathbf{c} = c_1 \mathbf{b}_1 + c_2 \mathbf{b}_2 = \mathbf{x}$$, nên tọa độ mới là $$\mathbf{c} = B^{-1}\mathbf{x}$$.

Có hai loại cơ sở đặc biệt thuận tiện.

- **Cơ sở trực chuẩn** (orthonormal). Ở đây mọi vector cơ sở đều dài 1 và đôi một vuông góc. Khi đó không phải giải phương trình nào: mỗi tọa độ là một [[Dot Product|tích vô hướng]], $$c_i = \mathbf{b}_i^\top \mathbf{x}$$. Lý do là trong $$\mathbf{b}_1^\top (c_1 \mathbf{b}_1 + c_2 \mathbf{b}_2)$$, tích thứ nhất là $$c_1 \cdot 1$$ còn tích thứ hai là $$c_2 \cdot 0$$. Với ma trận, điều này nghĩa là $$B^{-1} = B^\top$$. Hai vector $$\mathbf{b}_1$$ và $$\mathbf{b}_2$$ của ta vuông góc nhưng dài $$\sqrt2$$, nên chúng trở thành trực chuẩn sau khi chia cho $$\sqrt2$$.
- **Cơ sở riêng** (eigenbasis). Một [[Eigenvectors|vector riêng]] của ma trận $$A$$ là một vector mà $$A$$ chỉ kéo giãn chứ không làm lệch khỏi đường thẳng của nó. Nếu một cơ sở gồm toàn vector riêng, áp $$A$$ chỉ nhân mỗi tọa độ với một con số. Hai bài tiếp theo, [[Eigenvalues and Eigenvectors]] và [[Singular Value Decomposition]], nói về cách tìm những cơ sở như vậy.

## Hạng của ma trận {#the-rank-of-a-matrix}

Lấy một ma trận $$A$$ có $$m$$ hàng và $$n$$ cột. Theo góc nhìn theo cột trong bài [[Matrices]], đầu ra $$A\mathbf{x}$$ là tổ hợp các cột của $$A$$ với các số $$x_1, \dots, x_n$$. Vậy tập hợp mọi đầu ra có thể có là không gian sinh bởi các cột. Nó được gọi là **không gian cột** (column space), và số chiều của nó là **hạng** của $$A$$:

$$
\operatorname{rank}(A) = \text{number of independent columns} = \dim(\text{column space}) .
$$

Tức là hạng bằng số cột độc lập, và $$\dim$$ nghĩa là số chiều. Số **hàng** độc lập luôn đúng bằng con số đó. Điều này không hiển nhiên; phép khử bên dưới cho thấy vì sao. Vì chỉ có $$m$$ hàng và $$n$$ cột, hạng không vượt quá số nhỏ hơn trong hai số đó: $$\operatorname{rank}(A) \le \min(m, n)$$. Ma trận đạt tới giới hạn này có **hạng đầy đủ** (full rank).

### Tìm hạng bằng phép khử {#rank-by-elimination}

Lấy

$$
A = \begin{bmatrix} 1 & 2 & 3 \\ 2 & 4 & 6 \\ 1 & 0 & 1 \end{bmatrix} .
$$

Nó có ba cột, nhưng cột 3 bằng cột 1 cộng cột 2: $$(1, 2, 1) + (2, 4, 0) = (3, 6, 1)$$. Cột 1 và cột 2 không phải là bội của nhau, nên hạng bằng 2. Trong một ma trận lớn hơn, khó mà nhìn ra một quan hệ như vậy. **Phép khử** (elimination), cách giải hệ phương trình ở trường phổ thông, tìm ra hạng theo từng bước.

<details class="nb-more" markdown="1">
<summary markdown="span">Thử làm: bạn có tìm được hạng bằng phép khử không?</summary>

Ta lấy một hàng trừ đi bội của một hàng khác. Việc này làm các cột thay đổi, nhưng không làm thay đổi quan hệ giữa chúng: nếu trước đó cột 3 bằng cột 1 cộng cột 2 thì sau đó vẫn vậy. Vì thế hạng giữ nguyên. Lấy hàng 2 trừ 2 lần hàng 1, và hàng 3 trừ hàng 1:

$$
\begin{bmatrix} 1 & 2 & 3 \\ 0 & 0 & 0 \\ 0 & -2 & -2 \end{bmatrix} .
$$

Còn lại hai hàng khác 0. Hàng 1 bắt đầu ở cột 1 còn hàng cuối bắt đầu ở cột 2, nên không hàng nào là bội của hàng kia, và ma trận có 2 hàng độc lập. Cột 1 và cột 2 độc lập vì cùng lý do, còn cột 3 vẫn là tổng của chúng, nên cũng có 2 cột độc lập. Mỗi hàng còn lại đem theo một cột độc lập. Đó là lý do hai con số này bằng nhau với mọi ma trận.

Hạng bằng 2, nên không gian cột là một mặt phẳng trong $$\mathbb{R}^3$$. Phương trình $$A\mathbf{x} = \mathbf{b}$$ chỉ có nghiệm nếu $$\mathbf{b}$$ nằm trên mặt phẳng này, và một vector $$\mathbf{b}$$ chọn ngẫu nhiên hầu như không bao giờ nằm trên đó.

</details>

### Ma trận hạng một {#rank-one-matrices}

Ngoài ma trận 0, những ma trận đơn giản nhất có hạng 1. Mỗi ma trận như vậy là một cột nhân một hàng, tức tích ngoài $$\mathbf{u}\mathbf{v}^\top$$ trong bài [[Matrices]]. Với $$\mathbf{u} = (1, 2)$$ và $$\mathbf{v} = (3, 4)$$,

$$
\mathbf{u}\mathbf{v}^\top = \begin{bmatrix} 3 & 4 \\ 6 & 8 \end{bmatrix} .
$$

Cột 1 là $$3\mathbf{u}$$ và cột 2 là $$4\mathbf{u}$$. Nói chung, cột $$j$$ là $$v_j \mathbf{u}$$, nên mọi cột đều nằm trên đường thẳng qua $$\mathbf{u}$$.

Mọi ma trận hạng $$r$$ đều viết được thành tổng của $$r$$ ma trận hạng 1. [[Singular Value Decomposition]] làm việc này sao cho chỉ vài mảnh đầu tiên đã gần ma trận đó nhất có thể.

Có hai quy tắc cho biết hạng thay đổi thế nào khi bạn nhân hoặc cộng:

- **Một tích không thể có hạng lớn hơn hạng của mỗi thừa số:** $$\operatorname{rank}(AB) \le \min(\operatorname{rank} A, \operatorname{rank} B)$$. Khi tính $$AB\mathbf{x}$$, vector đi qua $$B$$ trước rồi mới đến $$A$$. Các đầu ra của $$B$$ chỉ lấp đầy $$\operatorname{rank} B$$ chiều, và $$A$$ không thể làm chúng thành nhiều chiều hơn. Mọi kết quả cũng là đầu ra của $$A$$, nên nằm trong không gian cột của $$A$$.
- **Một tổng có hạng tối đa bằng hai hạng cộng lại:** $$\operatorname{rank}(A + B) \le \operatorname{rank} A + \operatorname{rank} B$$. Mỗi cột của tổng là một cột của $$A$$ cộng một cột của $$B$$, nên nó được tạo từ các cột độc lập của cả hai gộp lại.

Quy tắc thứ nhất có ý nghĩa trong [[Attention]]. Ở đó, mỗi từ hoặc mảnh từ (token) trong $$n$$ token của một văn bản có một query và một key, là hai vector có $$d_k$$ thành phần. Chúng là các hàng của hai ma trận $$Q$$ và $$K$$ cỡ $$n \times d_k$$, và $$QK^\top$$ là bảng $$n \times n$$ gồm mọi tích vô hướng giữa chúng. Theo quy tắc trên, hạng của bảng này tối đa là $$d_k$$, dù văn bản dài đến đâu. Với $$n = 1000$$ và $$d_k = 64$$, bảng có một triệu phần tử, nhưng hạng tối đa là 64.

## Không gian null và định lý hạng–số chiều null {#null-space-and-ranknullity}

Hạng đếm những hướng đi ra được. Những hướng khác thì bị mất. **Không gian null** (null space, còn gọi là hạt nhân) của $$A$$ là tập mọi đầu vào bị $$A$$ đưa về 0, viết là $$\{\mathbf{x} : A\mathbf{x} = \mathbf{0}\}$$ ("mọi x có Ax = 0"). Trong ma trận $$3 \times 3$$ $$A$$ ở trên, cột 3 bằng cột 1 cộng cột 2. Vậy cột 1 + cột 2 − cột 3 bằng 0, nghĩa là

$$
A \begin{bmatrix} 1 \\ 1 \\ -1 \end{bmatrix} = \mathbf{0},
$$

và mọi bội của $$(1, 1, -1)$$ cũng nằm trong không gian null.

**Định lý hạng–số chiều null** (rank–nullity theorem) nói rằng số chiều của không gian cột và của không gian null cộng lại bằng $$n$$, tức số cột, cũng là số thành phần của đầu vào:

$$
\operatorname{rank}(A) + \dim(\text{null space of } A) = n .
$$

Mỗi chiều trong $$n$$ chiều đầu vào hoặc còn lại trong đầu ra, hoặc bị đưa về 0. Với $$A$$ của ta, hạng bằng 2 và không gian null là một đường thẳng, nên $$2 + 1 = 3$$.

Với hai không gian này, bạn biết được một hệ phương trình $$A\mathbf{x} = \mathbf{b}$$ có bao nhiêu nghiệm:

- Hệ có nghiệm đúng khi $$\mathbf{b}$$ nằm trong không gian cột, vì không gian cột là tập mọi đầu ra.
- Nếu $$\mathbf{x}_0$$ là một nghiệm và $$\mathbf{z}$$ thuộc không gian null, thì $$\mathbf{x}_0 + \mathbf{z}$$ cũng là nghiệm, vì $$A\mathbf{z} = \mathbf{0}$$ không thêm gì. Mọi nghiệm đều có dạng này. Vậy một nghiệm là duy nhất đúng khi không gian null không chứa gì ngoài $$\mathbf{0}$$, tức là hạng bằng $$n$$.
- Một ma trận vuông có nghịch đảo đúng khi nó có hạng đầy đủ. Điều này cũng có nghĩa là định thức của nó khác 0.

<figure class="nb-fig">
<div class="nb-widget" data-widget="matrix-transform" data-config='{"m":[[1,2],[0.5,1]],"x":[2,-1],"show_eigen":true}'></div>
<figcaption>Bấm nút Phát. Ma trận có các cột (1, 0.5) và (2, 1). Cột thứ hai gấp đôi cột thứ nhất, nên hạng bằng 1. Toàn bộ lưới sụp xuống đường thẳng đi qua (1, 0.5), hình vuông thành một đoạn thẳng, và det A = 1 · 1 − 2 · 0.5 = 0. Điểm được đánh dấu x = (2, −1) rơi vào gốc tọa độ, vì 2 · (1, 0.5) − 1 · (2, 1) = (0, 0), nên nó nằm trong không gian null. Chỉ cần đổi nhẹ một phần tử bất kỳ, hạng sẽ nhảy lại về 2. Vì vậy hạng chính xác là một khái niệm mong manh trên máy tính, nơi các con số bị làm tròn.</figcaption>
</figure>

## Đặc trưng cộng tuyến trong hồi quy tuyến tính {#collinear-features-in-linear-regression}

[[Linear Regression]] dự đoán một con số, gọi là **mục tiêu** (target), bằng cách nhân mỗi đặc trưng đầu vào với một trọng số rồi cộng kết quả lại. Nó học các trọng số $$\mathbf{w}$$ từ các mẫu. Điều gì xảy ra nếu một đặc trưng tính được từ các đặc trưng khác, chẳng hạn $$x_3 = x_1 + x_2$$? Các đặc trưng như vậy gọi là **cộng tuyến** (collinear). Chúng rất hay gặp. Một bảng mua hàng có thể chứa giá trước thuế, tiền thuế và tổng giá. Lấy bốn mẫu, mỗi hàng một mẫu, trong đó cột thứ ba là tổng của hai cột đầu:

$$
X = \begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \\ 1 & 1 & 2 \\ 2 & 1 & 3 \end{bmatrix} .
$$

Giả sử mục tiêu của mỗi mẫu là $$y = x_1 + x_2$$, nên bốn mục tiêu là 1, 1, 2 và 3. Bộ trọng số $$\mathbf{w} = (1, 1, 0)$$ dự đoán chúng hoàn hảo. Nhưng $$(0, 0, 1)$$ cũng hoàn hảo, vì $$x_3$$ đã chứa sẵn tổng đó. $$(-9, -9, 10)$$ cũng vậy: với mẫu cuối cùng, $$(2, 1, 3)$$, nó cho $$-9 \cdot 2 - 9 \cdot 1 + 10 \cdot 3 = 3$$.

Các nghiệm này khác nhau một bội của $$(-1, -1, 1)$$: bắt đầu từ $$(1, 1, 0)$$, cộng nó một lần được $$(0, 0, 1)$$ và cộng nó 10 lần được $$(-9, -9, 10)$$. Vector này thuộc không gian null của $$X$$, nên cộng thêm nó thì trọng số thay đổi còn mọi dự đoán giữ nguyên. Dự đoán là duy nhất, nhưng trọng số thì không. Khi đó bạn không thể nhìn trọng số để biết một đặc trưng quan trọng đến đâu: cùng một mô hình có thể cho đặc trưng thứ nhất trọng số 1, 0 hoặc −9.

Công thức tính trọng số cũng hỏng vì cùng lý do. Phương pháp thường dùng, **bình phương tối thiểu** (least squares), chọn các trọng số có tổng bình phương sai số nhỏ nhất. Các trọng số này là nghiệm của **hệ phương trình chuẩn** (normal equations) $$X^\top X \mathbf{w} = X^\top \mathbf{y}$$, trong đó $$\mathbf{y}$$ là vector các mục tiêu (bài [[Linear Regression]] chứng minh điều này). Nếu $$X^\top X$$ có nghịch đảo, nghiệm là $$\mathbf{w} = (X^\top X)^{-1} X^\top \mathbf{y}$$. Nhưng $$X^\top X$$ luôn có cùng hạng với $$X$$, ở đây là 2, trong khi nó là ma trận $$3 \times 3$$:

$$
X^\top X = \begin{bmatrix} 6 & 3 & 9 \\ 3 & 3 & 6 \\ 9 & 6 & 15 \end{bmatrix}, \qquad \det(X^\top X) = 0 .
$$

Nó không có nghịch đảo. Có ba cách xử lý tiêu chuẩn:

- **Bỏ đặc trưng thừa.** Khi không có $$x_3$$, bộ trọng số hoàn hảo duy nhất là $$(1, 1)$$.
- **Giả nghịch đảo** (pseudo-inverse). Trong mọi nghiệm hoàn hảo, chọn nghiệm có độ dài nhỏ nhất. Ở đây đó là $$(\tfrac13, \tfrac13, \tfrac23)$$, dài 0.82 so với 1.41 của $$(1, 1, 0)$$. Giả nghịch đảo là một ma trận tính ra nghiệm này; bài về [[Singular Value Decomposition|SVD]] cho thấy cách làm.
- **Ridge regression** (hồi quy ridge). Thay vào đó, giải $$(X^\top X + \lambda I)\mathbf{w} = X^\top \mathbf{y}$$ với một số $$\lambda > 0$$ nhỏ ([[Regularization]]). Ma trận này luôn có nghịch đảo, vì nó không đưa vector $$\mathbf{u}$$ nào khác $$\mathbf{0}$$ về 0. Để thấy điều này, lấy tích vô hướng của đầu ra với $$\mathbf{u}$$: $$\mathbf{u}^\top (X^\top X + \lambda I)\mathbf{u} = \lVert X\mathbf{u} \rVert^2 + \lambda \lVert \mathbf{u} \rVert^2$$. Phần cuối lớn hơn 0, nên đầu ra không thể bằng 0.

Có hai tình huống liên quan gây ra cùng rắc rối này:

- **Nhiều đặc trưng hơn số mẫu.** Với $$n$$ mẫu và $$d$$ đặc trưng, $$X$$ có $$n$$ hàng và $$d$$ cột. Nếu $$d > n$$ thì $$\operatorname{rank}(X) \le n < d$$. Ma trận $$d \times d$$ $$X^\top X$$ có cùng hạng đó, nên không bao giờ có nghịch đảo.
- **Các đặc trưng gần như cộng tuyến.** Nếu $$x_3$$ gần bằng, nhưng không đúng bằng, $$x_1 + x_2$$, thì $$X^\top X$$ có nghịch đảo, nhưng nó vẫn đưa một hướng về gần 0. Dịch trọng số theo hướng đó hầu như không làm thay đổi dự đoán. Vì vậy chỉ cần dữ liệu thay đổi một chút là bộ trọng số tốt nhất có thể dịch đi rất xa.

Ở trường hợp thứ hai, hạng vẫn đầy đủ mà trọng số lại không đáng tin. Vì vậy trên thực tế, biết hạng thôi chưa đủ. Bạn cần biết ma trận gần với một ma trận có hạng thấp hơn đến mức nào. Các giá trị kỳ dị (singular value) trong bài [[Singular Value Decomposition]] đo điều này.

Hình 2 cho thấy dữ liệu thật có hạng không đầy đủ, một bài toán hồi quy có các đặc trưng cộng tuyến hoàn toàn, và một bài toán có các đặc trưng gần như cộng tuyến.

<figure class="nb-fig">
<img src="/assets/img/notebook/span-basis-rank-collinearity.png" alt="Ba ô hình. a: 64 giá trị kỳ dị của ma trận dữ liệu chữ số viết tay trên thang log; 61 điểm xanh dương giảm từ từ từ khoảng 2000 xuống 1, sau đó ba điểm đỏ nằm gần 10 mũ trừ 15 hoặc bằng 0, thấp hơn nhiều so với đường nét đứt biểu thị sai số làm tròn. b: sai số bình phương trung bình của một bài hồi quy về chim cánh cụt theo một bước t rời khỏi nghiệm có chuẩn nhỏ nhất; dọc theo hướng null đường cong phẳng hoàn toàn ở mức 0.139, dọc theo trọng số của chiều dài vây thì nó là một parabol. c: biểu đồ điểm của 1000 ước lượng bootstrap cho hai trọng số hồi quy; các ước lượng bình phương tối thiểu (xanh dương) tạo thành một đám mây dài và mảnh chạy từ trên trái xuống dưới phải; các ước lượng ridge (cam) tạo thành một đám mây ngắn hơn bị kéo về phía trên trái." loading="lazy">
<figcaption>Hình 2. Hạng trong dữ liệu thật. (a) Các giá trị kỳ dị của một bảng ảnh chữ số, đo mức dữ liệu biến thiên theo mỗi hướng trong 64 hướng. Bảng có 64 cột, mỗi điểm ảnh một cột, nhưng hạng chỉ là 61: ba điểm ảnh trống trong mọi ảnh, và ba giá trị kỳ dị bằng 0 nếu bỏ qua sai số làm tròn. (b) Một hồi quy cộng tuyến hoàn toàn. Dịch các trọng số theo hướng của không gian null thì sai số không đổi (đường nằm ngang), dịch riêng một trọng số thì có đổi (đường cong). (c) Các đặc trưng gần cộng tuyến. Mỗi chấm cho thấy hai trọng số tìm được trên một lần lấy mẫu lại ngẫu nhiên từ dữ liệu. Các trọng số bình phương tối thiểu (xanh dương) tản rất rộng theo một hướng, các trọng số ridge (cam) thì ít hơn. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: (a) Optical Recognition of Handwritten Digits (Alpaydin and Kaynak), UCI Machine Learning Repository, CC BY 4.0 (bản đi kèm scikit-learn); (b, c) Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Hạng thấp trong deep learning {#low-rank-in-deep-learning}

Các ma trận trọng số lớn của mạng đã huấn luyện hầu như luôn có hạng đầy đủ theo nghĩa chính xác, vì những khác biệt ngẫu nhiên nhỏ giữa các phần tử làm cho một quan hệ chính xác giữa các cột rất khó xảy ra. Nhưng một ma trận có hạng thấp hơn nhiều thường làm được gần như cùng công việc. Nhiều phương pháp tận dụng điều này.

- **LoRA.** [[Fine-Tuning and LoRA|LoRA]] điều chỉnh một mô hình đã huấn luyện cho một nhiệm vụ mới. Nó giữ nguyên ma trận trọng số $$W \in \mathbb{R}^{d \times d}$$ và chỉ học một phần thay đổi cộng vào đó, $$\Delta W = BA$$, với $$B \in \mathbb{R}^{d \times r}$$ và $$A \in \mathbb{R}^{r \times d}$$. Theo quy tắc về tích ở trên, phần thay đổi này có hạng tối đa $$r$$. Với $$d = 4096$$ và $$r = 8$$, đó là $$2 \cdot 4096 \cdot 8 = 65{,}536$$ số cần huấn luyện thay vì $$4096^2 = 16{,}777{,}216$$, khoảng 0.4%.
- **Lớp phân tích nhân tử** (factorized layer). Một ma trận trọng số $$W$$ cỡ $$m \times n$$ có thể được thay bằng tích $$UV$$, trong đó $$U$$ cỡ $$m \times r$$ và $$V$$ cỡ $$r \times n$$. Thay vì $$mn$$ con số, bạn chỉ lưu $$mr + rn = r(m + n)$$ con số, và phép nhân với một vector cũng tốn ít bước hơn theo cùng tỉ lệ. Cách này tiết kiệm được khi $$r$$ nhỏ hơn $$mn/(m + n)$$. Với $$m = n = 1000$$, điều đó nghĩa là $$r < 500$$.
- **Embedding.** Hãy đếm số lần mỗi từ xuất hiện gần mỗi từ khác trong một kho văn bản lớn, rồi ghi các số đếm vào một bảng. Bảng này có thể được xấp xỉ bằng tích của hai ma trận hạng thấp. Khi đó các hàng của ma trận thứ nhất được dùng làm [[Embeddings|word vector]], với ít thành phần hơn nhiều so với các hàng của bảng.
- **Nút thắt cổ chai (bottleneck).** Một số lớp rút $$d$$ con số xuống một số lượng nhỏ hơn là $$r$$ rồi mở rộng trở lại. [[Autoencoders and VAEs|Autoencoder]], mô hình học cách nén đầu vào của nó, là một ví dụ. Nếu một lớp như vậy chỉ dùng các phép nhân ma trận, hạng của nó tối đa là $$r$$, vì mọi thứ đều phải đi qua $$r$$ con số.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tìm hạng của $$A = \begin{bmatrix} 1 & 2 & 1 \\ 2 & 4 & 0 \\ 3 & 6 & 1 \end{bmatrix}$$ và một vector khác 0 trong không gian null của nó.</summary>

Hàng 3 bằng hàng 1 cộng hàng 2, còn hàng 1 và hàng 2 không phải là bội của nhau, nên có 2 hàng độc lập và hạng bằng 2. Theo định lý hạng–số chiều null, không gian null có số chiều $$3 - 2 = 1$$. Cột 2 gấp đôi cột 1, nên 2 lần cột 1 trừ cột 2 bằng 0: $$A(2, -1, 0) = \mathbf{0}$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Viết $$\mathbf{x} = (4, 5)$$ theo cơ sở $$\mathbf{b}_1 = (1, 2)$$, $$\mathbf{b}_2 = (1, -1)$$.</summary>

Ta cần $$c_1(1, 2) + c_2(1, -1) = (4, 5)$$. Các thành phần thứ nhất cho $$c_1 + c_2 = 4$$, các thành phần thứ hai cho $$2c_1 - c_2 = 5$$. Cộng hai phương trình được $$3c_1 = 9$$, nên $$c_1 = 3$$ và $$c_2 = 1$$. Kiểm tra: $$3(1, 2) + 1(1, -1) = (4, 5)$$. Vậy tọa độ trong cơ sở này là $$(3, 1)$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">$$(1, 2, 3)$$, $$(4, 5, 6)$$ và $$(7, 8, 9)$$ có tạo thành một cơ sở của $$\mathbb{R}^3$$ không?</summary>

Không. $$(7, 8, 9) = 2\,(4, 5, 6) - (1, 2, 3)$$, nên ba vector này phụ thuộc tuyến tính và chỉ sinh ra một mặt phẳng. Một cơ sở của $$\mathbb{R}^3$$ cần ba vector độc lập. Không có hai vector nào nằm trên cùng một đường thẳng thì vẫn chưa đủ.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình hồi quy có một cột toàn số 1, với trọng số được cộng vào mọi dự đoán (hệ số chặn, intercept). Nó còn có ba cột mã hóa một loại như đỏ, xanh lá hoặc xanh dương: mỗi mẫu có số 1 ở cột ứng với loại của nó và 0 ở hai cột kia (các cột one-hot). Vì sao trọng số của nó không duy nhất, và cách sửa đơn giản nhất là gì?</summary>

Mỗi mẫu thuộc đúng một loại, nên ba cột one-hot luôn cộng lại bằng cột toàn số 1. Các đặc trưng là cộng tuyến, và $$X^\top X$$ không có nghịch đảo. Chẳng hạn, bạn có thể cộng 1 vào trọng số của hệ số chặn và trừ 1 ở cả ba trọng số của các loại mà mọi dự đoán vẫn như cũ. Hãy bỏ một cột one-hot, hoặc dùng ridge regression hay giả nghịch đảo (xem [Đặc trưng cộng tuyến trong hồi quy tuyến tính](#collinear-features-in-linear-regression)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">LoRA với hạng $$r = 16$$ được áp dụng cho một ma trận trọng số $$1024 \times 1024$$. Có bao nhiêu số được huấn luyện, và bản cập nhật có hạng lớn nhất là bao nhiêu?</summary>

$$B$$ cỡ $$1024 \times 16$$ và $$A$$ cỡ $$16 \times 1024$$: $$2 \cdot 1024 \cdot 16 = 32{,}768$$ số, so với $$1024^2 = 1{,}048{,}576$$ của cả ma trận (khoảng 3%). Hạng của $$BA$$ tối đa là 16, vì một tích không thể có hạng lớn hơn các thừa số của nó. Vì vậy, dù đầu vào là gì, phần mà bản cập nhật cộng vào đầu ra luôn nằm trong một không gian có tối đa 16 chiều.

</details>

## Tìm hiểu thêm {#learn-more}

- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): chương 2 "Linear combinations, span, and basis vectors" và chương 7 "Inverse matrices, column space and null space".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 2, mục 2.5 (độc lập tuyến tính) và 2.6 (cơ sở và hạng).
- [Linear Algebra Done Right (Axler)](https://linear.axler.net/): chương 2, "Finite-Dimensional Vector Spaces".

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Hạng và cộng tuyến trong dữ liệu thật. (a) Ma trận 1797 × 64 gồm các ảnh chữ số viết tay (mỗi hàng một ảnh, mỗi cột một điểm ảnh) có hạng 61. Các giá trị kỳ dị của nó, được giải thích trong các bài sau, cho biết bảng này kéo giãn mạnh đến đâu theo mỗi hướng trong 64 hướng vuông góc với nhau, và hạng là số giá trị khác 0 trong số đó. Ba điểm ảnh ở rìa trống trong mọi ảnh, nên các cột của chúng bằng 0 và ba giá trị kỳ dị bằng 0 nếu bỏ qua sai số làm tròn (≤ 5·10⁻¹⁵, so với giá trị lớn nhất là 2193). 61 giá trị còn lại giảm từ từ xuống 0.86.

(b) Khối lượng cơ thể của 342 con chim cánh cụt được hồi quy theo một hệ số chặn, các cột one-hot cho ba loài và chiều dài vây: 5 cột, hạng 4, vì ba cột loài cộng lại bằng cột hệ số chặn. Vậy z = (1, −1, −1, −1, 0) thuộc không gian null và có thể cộng vào trọng số mà không làm thay đổi dự đoán nào. Dọc theo hướng đó, loss, tức trung bình của bình phương sai số, giữ đúng ở mức nhỏ nhất, 0.139 kg², trong khi bất kỳ hướng nào khác, chẳng hạn thay đổi trọng số của chiều dài vây, đều làm nó tăng. Dự đoán là duy nhất, còn các trọng số thì không.

(c) Chiều dài mỏ được dự đoán từ chiều dài vây và khối lượng cơ thể (đã chuẩn hóa), hai đại lượng có tương quan 0.87, nên chúng thường cùng tăng cùng giảm. Ma trận XᵀX/n, với n là số chim cánh cụt, kéo giãn hướng (1, 1)/√2 với hệ số 1.87 còn hướng (1, −1)/√2 chỉ với hệ số 0.13 (đó là các trị riêng của nó, được giải thích trong bài tiếp theo). Hồi quy được làm lại trên 1000 mẫu bootstrap, mỗi mẫu được tạo bằng cách rút ngẫu nhiên có lặp lại các con chim từ dữ liệu. Qua các lần đó, các trọng số bình phương tối thiểu (xanh dương) dao động theo (1, −1)/√2, hướng gần như bị đưa về 0, mạnh gấp 4.3 lần so với theo hướng (1, 1)/√2. Ridge regression với λ = 0.1 n (cam) thu hẹp độ dao động của cả hai trọng số từ 0.41–0.43 xuống 0.24–0.26 (độ lệch chuẩn).

</div>
