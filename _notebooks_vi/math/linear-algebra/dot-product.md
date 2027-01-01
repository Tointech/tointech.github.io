---
title: Dot Product and Norms
subtitle: "Tích vô hướng và chuẩn"
updated: 2027-01-01
order: 2
tags: [linear-algebra]
aliases: [Dot Product, Norm, Norms]
---

> **Vì sao quan trọng?** Tích vô hướng (dot product) đo mức độ cùng hướng của hai vector. Nơ-ron, tìm kiếm theo độ tương đồng và attention head đều dùng nó làm điểm số. Chuẩn (norm) đo độ dài của một vector, cần đến khi tính khoảng cách, khi chính quy hóa (regularization) và khi làm gradient clipping.

**Cần biết trước:** [[Vectors]]<br>**Đọc tiếp:** [[Matrices]] · [[Cosine Similarity]] · [[Euclidean Distance]] · [[Attention]]
{: .nb-path}

## Một điểm số đo độ khớp hướng {#an-alignment-score}

Nhân hai vector theo từng thành phần rồi cộng các kết quả lại. Nếu hai vector chỉ cùng hướng, các thành phần lớn rơi vào cùng vị trí nên tổng lớn và dương. Nếu chúng vuông góc, các tích triệt tiêu nhau và tổng bằng 0. Nếu chúng chỉ ngược hướng, tổng sẽ âm.

Vậy tích vô hướng là một **điểm số đo độ khớp hướng** (alignment score), đồng thời cũng tăng theo độ dài của các vector. Chia cho các độ dài để loại bỏ ảnh hưởng của chúng, bạn chỉ còn lại góc. Đó chính là [[Cosine Similarity]].

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/dot-product.svg" alt="" width="120" height="84">
<div markdown="1">

**Một mũi tên xoay.** Giữ nguyên độ dài của hai mũi tên và xoay một mũi tên đủ một vòng. Trên đường đi, tích vô hướng thay đổi thế nào, và nó đổi dấu ở góc nào?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="vectors" data-config='{"a":[3,1],"b":[1,2],"show":"dot","projection":true,"play":"turn"}'></div>
<figcaption>Bấm nút Xoay và nhìn con số a·b khi b xoay. Lúc đầu, a = (3, 1) và b = (1, 2) cho a·b = 5 với góc 45°. Mũi tên xanh lá là cái bóng của b trên đường thẳng chứa a: (1.5, 0.5), dài a·b / ‖a‖ ≈ 1.58.</figcaption>
</figure>

Bạn thấy gì?

- **Cùng hướng: giá trị lớn nhất.** Ở đây là ‖a‖‖b‖ ≈ 7.07.
- **Vuông góc: đúng bằng 0.** Bấm “b ⟂ a” để thấy. Cái bóng đã co lại thành một điểm.
- **Quá 90°: số âm.** Cái bóng chỉ ngược về phía sau.

## Hai công thức cho cùng một con số {#two-formulas-for-one-number}

Với $$\mathbf{a}, \mathbf{b} \in \mathbb{R}^n$$:

$$
\mathbf{a} \cdot \mathbf{b} = \mathbf{a}^\top \mathbf{b} = \sum_{i=1}^{n} a_i b_i = \lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert \cos\theta ,
$$

trong đó $$\theta$$ là góc giữa hai mũi tên. Dạng thứ nhất là cách bạn tính nó; dạng thứ hai là ý nghĩa của nó.

- $$\mathbf{a} \cdot \mathbf{b} > 0$$: góc nhỏ hơn 90°. $$= 0$$: **trực giao** (vuông góc). $$< 0$$: góc lớn hơn 90°.
- $$\mathbf{a} \cdot \mathbf{a} = \lVert \mathbf{a} \rVert^2$$, nên độ dài thực chất là một tích vô hướng trá hình.

Lấy $$\mathbf{a} = (3, 1)$$ và $$\mathbf{b} = (1, 2)$$ (vị trí ban đầu của widget ở trên): $$\mathbf{a} \cdot \mathbf{b} = 3 \cdot 1 + 1 \cdot 2 = 5$$, và $$\cos\theta = 5 / (\sqrt{10}\sqrt{5}) = 5/\sqrt{50} \approx 0.707$$, nên $$\theta = 45°$$. Còn $$(3, 1) \cdot (-1, 3) = -3 + 3 = 0$$, nên $$(-1, 3)$$ vuông góc với $$\mathbf{a}$$.

### Vì sao tổng các tích lại đo được góc {#why-the-sum-of-products-measures-the-angle}

Hãy vẽ tam giác tạo bởi hai mũi tên và đoạn nối hai đầu của chúng. Độ dài cạnh thứ ba tính được theo hai cách: dùng góc (một công thức ở trường phổ thông) hoặc dùng tọa độ. Hai cách phải cho cùng một số, và điều đó buộc $$\mathbf{a} \cdot \mathbf{b} = \lVert \mathbf{a} \rVert \lVert \mathbf{b} \rVert \cos\theta$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Vì sao đúng: định lý cosin</summary>

Không hề hiển nhiên rằng "nhân các thành phần rồi cộng lại" có liên quan gì đến góc. Cầu nối là **định lý cosin** (law of cosines) bạn đã học ở phổ thông — dạng mở rộng của định lý Pythagoras cho tam giác bất kỳ. Đặt $$\mathbf{a}$$ và $$\mathbf{b}$$ chung gốc. Cạnh thứ ba của tam giác là $$\mathbf{a} - \mathbf{b}$$, và định lý cosin nói rằng

$$
\lVert \mathbf{a} - \mathbf{b} \rVert^2 = \lVert \mathbf{a} \rVert^2 + \lVert \mathbf{b} \rVert^2 - 2\,\lVert \mathbf{a} \rVert\, \lVert \mathbf{b} \rVert \cos\theta .
$$

(Với $$\theta = 90°$$, số hạng cuối biến mất và ta được định lý Pythagoras.) Bây giờ khai triển cùng vế trái đó bằng đại số thay vì hình học. Bình phương độ dài là tích vô hướng của vector với chính nó, và tích vô hướng có tính phân phối giống phép nhân thông thường:

$$
\lVert \mathbf{a} - \mathbf{b} \rVert^2 = (\mathbf{a} - \mathbf{b}) \cdot (\mathbf{a} - \mathbf{b})
$$

$$
= \mathbf{a} \cdot \mathbf{a} - 2\, \mathbf{a} \cdot \mathbf{b} + \mathbf{b} \cdot \mathbf{b}
$$

$$
= \lVert \mathbf{a} \rVert^2 - 2\, \mathbf{a} \cdot \mathbf{b} + \lVert \mathbf{b} \rVert^2 .
$$

Hai vế phải bằng nhau. Triệt tiêu $$\lVert \mathbf{a} \rVert^2 + \lVert \mathbf{b} \rVert^2$$ ở cả hai bên rồi chia cho $$-2$$:

$$
\mathbf{a} \cdot \mathbf{b} = \lVert \mathbf{a} \rVert\, \lVert \mathbf{b} \rVert \cos\theta .
$$

Vậy công thức tọa độ cũng tính tích hai độ dài nhân với cosin của góc. Kiểm tra với $$\mathbf{a} = (3, 1)$$, $$\mathbf{b} = (1, 2)$$: $$\mathbf{a} - \mathbf{b} = (2, -1)$$ có bình phương độ dài là 5, và $$10 + 5 - 2\sqrt{10}\sqrt{5}\cos 45° = 15 - 10 = 5$$. ✓

</details>

### Góc trong 768 chiều {#angles-in-768-dimensions}

Trong 2 chiều và 3 chiều, ta có khái niệm góc trước rồi mới có công thức. Trong $$\mathbb{R}^{768}$$ thì không ai vẽ được góc, nên ta đi theo chiều ngược lại và *định nghĩa* góc bằng $$\cos\theta = \mathbf{a} \cdot \mathbf{b} / (\lVert \mathbf{a} \rVert \lVert \mathbf{b} \rVert)$$. Định nghĩa đó chỉ có nghĩa nếu tỉ số này luôn nằm trong $$[-1, 1]$$, và đó chính là **bất đẳng thức Cauchy–Schwarz**:

$$
\lvert \mathbf{a} \cdot \mathbf{b} \rvert \le \lVert \mathbf{a} \rVert\, \lVert \mathbf{b} \rVert .
$$

Bạn đã thấy điều này trong hình: xoay b thế nào thì tích vô hướng cũng không vượt quá ‖a‖‖b‖. Nó chỉ chạm tới giá trị đó khi hai mũi tên nằm trên cùng một đường thẳng.

<details class="nb-more" markdown="1">
<summary markdown="span">Chứng minh, và khi nào hai vế bằng nhau</summary>

Chứng minh khá ngắn. Với mọi số $$t$$, bình phương độ dài không thể âm:

$$
0 \le \lVert \mathbf{a} - t\,\mathbf{b} \rVert^2 = \lVert \mathbf{a} \rVert^2 - 2t\, (\mathbf{a} \cdot \mathbf{b}) + t^2 \lVert \mathbf{b} \rVert^2 .
$$

Vế phải là một parabol theo $$t$$ không bao giờ xuống dưới 0, nên nó có nhiều nhất một nghiệm thực, và biệt thức của nó $$\le 0$$: $$4(\mathbf{a} \cdot \mathbf{b})^2 - 4\lVert \mathbf{a} \rVert^2 \lVert \mathbf{b} \rVert^2 \le 0$$. Đó chính là bất đẳng thức cần chứng minh. Dấu bằng chỉ xảy ra khi $$\mathbf{a} = t\,\mathbf{b}$$ với một $$t$$ nào đó. Vậy với độ dài cố định, tích vô hướng lớn nhất khi hai vector cùng hướng ($$t > 0$$) và âm nhất khi chúng ngược hướng ($$t < 0$$). Chỉ riêng điều này đã giải thích vì sao gradient là hướng tăng nhanh nhất ([[Partial Derivatives and Gradients]]) và vì sao [[Cosine Similarity]] bị chặn bởi 1.

</details>

## Phép chiếu {#projection}

Bao nhiêu phần của $$\mathbf{b}$$ nằm dọc theo $$\mathbf{a}$$? Hạ một đường vuông góc từ đầu mũi tên $$\mathbf{b}$$ xuống đường thẳng đi qua $$\mathbf{a}$$. "Cái bóng" có độ dài $$\lVert \mathbf{b} \rVert \cos\theta$$ (cạnh kề của một tam giác vuông), và thay $$\cos\theta$$ bằng công thức tích vô hướng ta được

$$
\text{shadow length} = \lVert \mathbf{b} \rVert \cos\theta = \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert}, \qquad
\text{projection vector } \mathbf{p} = \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert^2}\, \mathbf{a} .
$$

Dạng vector là độ dài nhân với vector đơn vị $$\mathbf{a} / \lVert \mathbf{a} \rVert$$. Với cặp vector của ta: độ dài là $$5/\sqrt{10} \approx 1.58$$; dưới dạng vector là $$(5/10)\,\mathbf{a} = (1.5, 0.5)$$.

Phần còn lại, $$\mathbf{b} - \mathbf{p}$$, vuông góc với $$\mathbf{a}$$: $$\mathbf{a} \cdot (\mathbf{b} - \mathbf{p}) = \mathbf{a} \cdot \mathbf{b} - \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert^2} \lVert \mathbf{a} \rVert^2 = 0$$. Ở đây $$\mathbf{b} - \mathbf{p} = (-0.5, 1.5)$$, là một bội của vector vuông góc $$(-1, 3)$$ tìm được ở trên (đường hạ nét đứt trong widget). Vậy mọi vector đều tách được thành "phần dọc theo $$\mathbf{a}$$" cộng "phần trực giao với $$\mathbf{a}$$". Ý tưởng này cũng được dùng trong phương pháp bình phương tối thiểu ([[Linear Regression]] chiếu các giá trị mục tiêu lên không gian sinh bởi các đặc trưng) và [[PCA]] (chiếu dữ liệu lên một vài hướng).

## Ba chuẩn thường dùng {#three-common-norms}

Một **chuẩn** (norm) $$\lVert \mathbf{x} \rVert$$ đo kích thước của vector. Ba chuẩn bạn hay gặp trong học máy là

$$
\lVert \mathbf{x} \rVert_1 = \sum_i \lvert x_i \rvert, \qquad
\lVert \mathbf{x} \rVert_2 = \sqrt{\textstyle\sum_i x_i^2}, \qquad
\lVert \mathbf{x} \rVert_\infty = \max_i \lvert x_i \rvert .
$$

Viết $$\lVert \mathbf{x} \rVert$$ không kèm chỉ số nghĩa là L2. Với $$\mathbf{a} = (3, 1)$$: $$\lVert \mathbf{a} \rVert_1 = 4$$, $$\lVert \mathbf{a} \rVert_2 \approx 3.16$$, $$\lVert \mathbf{a} \rVert_\infty = 3$$ (luôn $$\ge$$ theo đúng thứ tự này).

<figure class="nb-fig">
<div class="nb-widget" data-widget="lp-ball" data-config='{"v":[3,1]}'></div>
<figcaption>Bấm nút để chạy. Mũi tên v = (3, 1) đứng yên, chỉ cái thước đo thay đổi: độ lớn của nó là 4 theo L1 (p = 1), 3.16 theo L2 (p = 2) và 3 theo L∞. Đường cong màu cam là mọi điểm có cùng độ lớn đó: một hình thoi, một hình tròn, một hình vuông.</figcaption>
</figure>

<figure class="nb-fig">
<svg viewBox="0 0 530 240" width="530" role="img" aria-label="Quả cầu đơn vị của các chuẩn L1, L2 và L vô cùng">
<line class="ax" x1="8" y1="120" x2="232" y2="120"/>
<line class="ax" x1="120" y1="232" x2="120" y2="8"/>
<path class="c3" d="M200,40 L40,40 L40,200 L200,200 Z"/>
<path class="c1 thick" d="M200,120 L199.7,113 L198.8,106.1 L197.3,99.3 L195.2,92.6 L192.5,86.2 L189.3,80 L185.5,74.1 L181.3,68.6 L176.6,63.4 L171.4,58.7 L165.9,54.5 L160,50.7 L153.8,47.5 L147.4,44.8 L140.7,42.7 L133.9,41.2 L127,40.3 L120,40 L113,40.3 L106.1,41.2 L99.3,42.7 L92.6,44.8 L86.2,47.5 L80,50.7 L74.1,54.5 L68.6,58.7 L63.4,63.4 L58.7,68.6 L54.5,74.1 L50.7,80 L47.5,86.2 L44.8,92.6 L42.7,99.3 L41.2,106.1 L40.3,113 L40,120 L40.3,127 L41.2,133.9 L42.7,140.7 L44.8,147.4 L47.5,153.8 L50.7,160 L54.5,165.9 L58.7,171.4 L63.4,176.6 L68.6,181.3 L74.1,185.5 L80,189.3 L86.2,192.5 L92.6,195.2 L99.3,197.3 L106.1,198.8 L113,199.7 L120,200 L127,199.7 L133.9,198.8 L140.7,197.3 L147.4,195.2 L153.8,192.5 L160,189.3 L165.9,185.5 L171.4,181.3 L176.6,176.6 L181.3,171.4 L185.5,165.9 L189.3,160 L192.5,153.8 L195.2,147.4 L197.3,140.7 L198.8,133.9 L199.7,127 L200,120"/>
<path class="c2" d="M200,120 L120,40 L40,120 L120,200 Z"/>
<text class="ts" x="204" y="134">1</text>
<line class="c2" x1="250" y1="70" x2="274" y2="70"/>
<text class="t" x="282" y="74">L1: ‖x‖₁ = |x₁| + |x₂| = 1</text>
<line class="c1 thick" x1="250" y1="100" x2="274" y2="100"/>
<text class="t" x="282" y="104">L2: ‖x‖₂ = √(x₁² + x₂²) = 1</text>
<line class="c3" x1="250" y1="130" x2="274" y2="130"/>
<text class="t" x="282" y="134">L∞: max(|x₁|, |x₂|) = 1</text>
<text class="ts" x="250" y="170">Mỗi đường là một “đường tròn đơn vị”</text>
<text class="ts" x="250" y="186">ứng với một cách đo độ dài khác nhau.</text>
</svg>
<figcaption>Hình 1. Tất cả các điểm có chuẩn bằng 1 theo ba chuẩn khác nhau. L1 có các góc nhọn nằm trên các trục — đó là lý do một hình phạt L1 đẩy các trọng số về đúng bằng 0 (tính thưa, sparsity).</figcaption>
</figure>

### Vì sao L1 cho trọng số thưa {#why-l1-gives-sparse-weights}

Khi huấn luyện mô hình, người ta thường cộng vào loss một hình phạt lên độ lớn của các trọng số, để trọng số không quá lớn ([[Regularization]]). Hình phạt có thể dùng chuẩn L2, $$\lambda \lVert \mathbf{w} \rVert_2^2$$ (weight decay), hoặc chuẩn L1, $$\lambda \lVert \mathbf{w} \rVert_1$$. Ở đây $$\lambda$$ quyết định hình phạt mạnh đến đâu. Cả hai đều kéo mọi trọng số về 0, nhưng chỉ L1 làm cho nhiều trọng số bằng đúng 0. Các trọng số như vậy gọi là **thưa** (sparse).

Khác biệt nằm ở lực kéo của mỗi hình phạt khi trọng số đã nhỏ. Lực kéo là độ lớn của đạo hàm: $$2\lambda \lvert w_i \rvert$$ với L2 và $$\lambda$$ với L1. Với $$\lambda = 0.1$$:

| trọng số | lực kéo L2 | lực kéo L1 |
|---|---|---|
| 1 | 0.2 | 0.1 |
| 0.1 | 0.02 | 0.1 |
| 0.01 | 0.002 | 0.1 |

- **L2:** lực kéo yếu dần cùng với trọng số. Trọng số co lại nhưng hầu như không bao giờ chạm đúng 0.
- **L1:** lực kéo giữ nguyên dù trọng số nhỏ đến đâu. Nếu loss đẩy ngược lại yếu hơn $$\lambda$$, trọng số bị kéo hẳn về 0 và nằm yên ở đó.

Hình 1 cho thấy cùng điều đó bằng hình ảnh. Hãy tưởng tượng các đường mà trên đó loss không đổi, lan rộng dần từ bộ trọng số tốt nhất cho đến khi chạm vào hình thoi L1. Chúng thường chạm lần đầu tại một góc nhọn, và tại góc đó một số tọa độ bằng đúng 0. Quả cầu L2 tròn thì không có góc nào. Hình 2a–b cho thấy sự khác biệt này trên một bài toán hồi quy thật.

## Khoảng cách và độ tương đồng từ tích vô hướng {#distance-and-similarity-from-dot-products}

Khoảng cách giữa hai điểm là chuẩn của hiệu, $$\lVert \mathbf{a} - \mathbf{b} \rVert$$ ([[Euclidean Distance]]). Nó khai triển được thành các tích vô hướng: $$\lVert \mathbf{a} - \mathbf{b} \rVert^2 = \lVert \mathbf{a} \rVert^2 - 2\,\mathbf{a}\cdot\mathbf{b} + \lVert \mathbf{b} \rVert^2 = 10 - 10 + 5 = 5$$ với cặp vector của ta, khớp với kết quả tính trực tiếp từ $$\mathbf{a} - \mathbf{b} = (2, -1)$$. Khi mọi vector đều được chuẩn hóa về độ dài 1, đại lượng này bằng $$2 - 2\,\mathbf{a}\cdot\mathbf{b}$$; đó là lý do việc tìm láng giềng gần nhất trên các embedding đã chuẩn hóa quy về việc tính tích vô hướng.

Bản thân tích vô hướng chưa phải là độ tương đồng: một vector dài sẽ có tích vô hướng lớn với mọi thứ. Nếu bạn chỉ quan tâm đến hướng, hãy chuẩn hóa trước; đó chính là [[Cosine Similarity]], độ tương đồng tiêu chuẩn cho [[Embeddings]].

[[Matrices|Phép nhân ma trận]] là cả một bảng tích vô hướng: phần tử $$(i, j)$$ là tích vô hướng của hàng $$i$$ với cột $$j$$.

## Vì sao attention chia cho √d {#why-attention-divides-by-d}

[[Attention]] so sánh một vector query $$\mathbf{q}$$ với nhiều vector key $$\mathbf{k}$$. Mỗi lần so sánh là một tích vô hướng, gọi là điểm số. Sau đó, một hàm tên là [[Softmax|softmax]] biến các điểm số thành những trọng số có tổng bằng 1, và điểm số càng cao thì trọng số càng lớn.

**Vấn đề: điểm số lớn.** Softmax phản ứng mạnh với khoảng cách giữa các điểm số. Dưới đây là ba key, lúc đầu có điểm số nhỏ, sau đó vẫn các điểm số ấy nhưng nhân với 8:

| Điểm số | Trọng số sau softmax |
| --- | --- |
| 1, 0, −1 | 0.67, 0.24, 0.09 |
| 8, 0, −8 | 0.9997, 0.0003, 0.0000001 |

Ở hàng đầu, cả ba key đều có ảnh hưởng. Ở hàng thứ hai, một key chiếm gần hết. Khi đó mô hình bỏ qua các key còn lại, và cũng học rất chậm, vì thay đổi nhỏ ở điểm số hầu như không làm trọng số thay đổi.

**Vì sao vector dài cho điểm số lớn.** Giả sử mỗi phần tử của $$\mathbf{q}$$ và $$\mathbf{k}$$ là $$+1$$ hoặc $$-1$$, chọn bằng cách tung đồng xu. Khi đó mỗi tích $$q_i k_i$$ cũng là $$+1$$ hoặc $$-1$$, và tích vô hướng cộng $$d$$ số như vậy lại.

Việc này giống như đi $$d$$ bước, mỗi bước ngẫu nhiên sang trái hoặc sang phải. Một số bước triệt tiêu nhau, nên bạn không đi xa tới $$d$$ bước. Nhưng chúng hiếm khi triệt tiêu hết, nên bạn vẫn lệch khỏi điểm xuất phát. Khoảng cách điển hình là $$\sqrt{d}$$:

| Số phần tử $$d$$ | Điểm số lớn nhất có thể | Độ lớn điển hình của điểm số, $$\sqrt{d}$$ |
| --- | --- | --- |
| 4 | 4 | 2 |
| 64 | 64 | 8 |
| 1,024 | 1,024 | 32 |

Vậy vector dài hơn cho điểm số lớn hơn, ngay cả khi các vector là ngẫu nhiên và không có gì giống nhau.

**Cách khắc phục.** Chia mỗi điểm số cho độ lớn điển hình của nó:

$$
\text{score} = \frac{\mathbf{q} \cdot \mathbf{k}}{\sqrt{d}} .
$$

Giờ độ lớn điển hình là 1, dù $$d$$ là 4 hay 1,024, và softmax không còn dồn gần hết trọng số vào một key chỉ vì các vector dài.

**$$\sqrt{d}$$ từ đâu ra.** Phần này dùng phương sai, được giải thích trong [[Expectation and Variance]]. Giả sử các phần tử độc lập, có trung bình 0 và phương sai 1.

1. Mỗi tích $$q_i k_i$$ có trung bình 0 và phương sai $$1 \cdot 1 = 1$$.
2. Tích vô hướng cộng $$d$$ tích độc lập, và phương sai của chúng cộng lại, nên phương sai của nó là $$d$$.
3. Độ lớn điển hình là độ lệch chuẩn, tức căn bậc hai của phương sai: $$\sqrt{d}$$.

Hình 2c kiểm tra điều này bằng mô phỏng. Hình 2a–b là đường đi của các trọng số dưới hai loại hình phạt ở mục [Vì sao L1 cho trọng số thưa](#why-l1-gives-sparse-weights).

<figure class="nb-fig">
<img src="/assets/img/notebook/dot-product-penalties-and-scaling.png" alt="Ba ô hình. a: 12 trọng số của một mô hình hồi quy tuyến tính trên dữ liệu rượu vang theo độ mạnh của hình phạt L2 trên trục log; các đường cong trượt êm về 0 và chỉ đến sát 0 ở tận cùng bên phải. b: cùng các trọng số đó theo độ mạnh của hình phạt L1; các đường cong lần lượt chạm 0 và nằm yên ở đó, với số trọng số khác 0 là 11, 11, 6, 2 và 0 ghi dọc phía dưới; cường độ màu và proline tồn tại lâu nhất. c: đồ thị log–log độ lệch chuẩn của tích vô hướng giữa hai vector ngẫu nhiên theo số chiều từ 2 đến 2048; tích vô hướng thô nằm trên đường √d, còn tích vô hướng chia cho √d nằm ngang ở mức 1." loading="lazy">
<figcaption>Hình 2. Chuẩn và tích vô hướng trong thực tế. (a) Với khoản phạt L2, các trọng số co lại êm ái, nhưng không cái nào bằng 0. (b) Với khoản phạt L1, chúng lần lượt về đúng 0. (c) Độ phân tán của các tích vô hướng ngẫu nhiên tăng theo √d; chia cho √d thì nó giữ ở mức 1. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu (a, b): Wine recognition data, Forina et al., UCI Machine Learning Repository, CC BY 4.0 (bản đi kèm scikit-learn). Hình vẽ riêng cho notebook này (c: mô phỏng).</span></figcaption>
</figure>

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Chiếu $$\mathbf{b} = (2, 1)$$ lên $$\mathbf{a} = (4, 3)$$, rồi kiểm tra rằng phần còn lại vuông góc với $$\mathbf{a}$$.</summary>

$$\mathbf{a} \cdot \mathbf{b} = 8 + 3 = 11$$ và $$\lVert \mathbf{a} \rVert^2 = 25$$, nên $$\mathbf{p} = \tfrac{11}{25}(4, 3) = (1.76, 1.32)$$, với độ dài bóng là $$11/5 = 2.2$$. Phần còn lại là $$\mathbf{b} - \mathbf{p} = (0.24, -0.32)$$, và $$\mathbf{a} \cdot (0.24, -0.32) = 0.96 - 0.96 = 0$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Hai vector có độ dài $$\lVert \mathbf{a} \rVert = 2$$ và $$\lVert \mathbf{b} \rVert = 3$$. Có thể có $$\mathbf{a} \cdot \mathbf{b} = 7$$ không?</summary>

Không. Theo Cauchy–Schwarz, $$\lvert \mathbf{a} \cdot \mathbf{b} \rvert \le \lVert \mathbf{a} \rVert \lVert \mathbf{b} \rVert = 6$$, và chỉ đạt được khi hai vector song song. Mọi giá trị trong $$[-6, 6]$$ đều có thể xảy ra, tùy theo góc.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một công cụ tìm kiếm xếp hạng tài liệu theo tích vô hướng thô với truy vấn $$\mathbf{q} = (1, 0)$$. Tài liệu A là $$(1, 0)$$, tài liệu B là $$(3, 3)$$. Tài liệu nào đứng đầu, và đó có phải điều bạn muốn?</summary>

B, với $$\mathbf{q} \cdot B = 3$$ so với $$\mathbf{q} \cdot A = 1$$, dù A chỉ đúng theo hướng của truy vấn (cosine 1, còn B là 0.71). Tích vô hướng tăng theo độ dài, nên vector dài được điểm cao với mọi thứ. Nếu chỉ hướng mới quan trọng, hãy chuẩn hóa trước và dùng [[Cosine Similarity|độ tương đồng cosine]].

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao hình phạt L1 đưa một số trọng số về đúng 0, còn hình phạt L2 chỉ làm chúng nhỏ đi?</summary>

Lực kéo của hình phạt L2 lên một trọng số, $$2\lambda w_i$$, yếu dần khi trọng số nhỏ lại, nên nó không bao giờ về hẳn 0. Hình phạt L1 kéo với lực không đổi $$\lambda$$ dù trọng số nhỏ đến đâu, nên trọng số nào có gradient của loss yếu hơn $$\lambda$$ sẽ bị đẩy hẳn về 0. Về hình học, các đường đồng mức của loss thường chạm hình thoi L1 ở một đỉnh (xem [Vì sao L1 cho trọng số thưa](#why-l1-gives-sparse-weights)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Các head attention dùng $$d = 64$$, với các thành phần của query và key có trung bình 0 và phương sai 1. Điểm thô $$\mathbf{q} \cdot \mathbf{k}$$ lớn cỡ nào, và nếu không chia cho $$\sqrt{d}$$ thì chuyện gì xảy ra?</summary>

Điểm số có phương sai $$d = 64$$, tức độ lớn điển hình là $$\sqrt{64} = 8$$. Với điểm số lớn như vậy, softmax dồn gần hết trọng số vào một key và gradient của nó trở nên rất nhỏ, nên mô hình học chậm. Chia cho $$\sqrt{d} = 8$$ đưa phương sai về lại 1.

</details>

## Tìm hiểu thêm {#learn-more}

- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): chương 9, "Dot products and duality".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 3 (Analytic Geometry) — chuẩn, tích trong, độ dài, góc và phép chiếu trực giao.
- [Deep Learning book](https://www.deeplearningbook.org/): chương 2, mục 2.5 (Norms).
- [CS229 cheatsheets](https://stanford.edu/~shervine/teaching/cs-229/): phần "Linear algebra and calculus refresher" (ôn tập đại số tuyến tính và giải tích).

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Chuẩn và tích vô hướng trong thực tế. (a) Dự đoán nồng độ cồn của 178 chai rượu vang từ 12 phép đo đã chuẩn hóa, với hình phạt (λ/2)‖w‖₂² cộng vào một nửa sai số bình phương trung bình. Khi λ tăng, các trọng số co dần về 0 một cách trơn tru. Vài trọng số nhỏ lúc đầu tăng lên hoặc đổi dấu; thứ luôn giảm là độ dài ‖w‖. Ngay cả tại λ = 1000 cũng không có trọng số nào bằng đúng 0 (nhỏ nhất là 6·10⁻⁵). Bốn trọng số được tô màu là bốn trọng số lớn nhất khi không có hình phạt: cường độ màu 0.38, proline 0.32, axit malic 0.15 và độ kiềm của tro −0.13 (% cồn trên mỗi độ lệch chuẩn).

(b) Cùng dữ liệu với hình phạt λ‖w‖₁. Các trọng số lần lượt về đúng 0, và từ λ ≈ 0.1 chỉ còn lại cường độ màu và proline.

(c) Với q và k có d thành phần độc lập theo phân phối chuẩn tắc (mô phỏng, 20,000 cặp cho mỗi d), độ phân tán của q·k tăng đúng như √d, từ 1.4 tại d = 2 đến 45 tại d = 2048. Chia cho √d giữ nó lệch không quá 1% so với 1 ở mọi số chiều — chính là cách chia tỉ lệ (scaling) mà attention dùng.

</div>
