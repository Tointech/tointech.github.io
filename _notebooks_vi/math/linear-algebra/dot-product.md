---
title: Dot Product and Norms
subtitle: "Tích vô hướng và chuẩn"
updated: 2027-01-02
order: 2
tags: [linear-algebra]
aliases: [Dot Product, Norm, Norms]
---

> **Vì sao quan trọng?** Tích vô hướng (dot product) biến hai vector thành một con số cho biết chúng cùng hướng đến mức nào. Nơ-ron tính nó từ các đầu vào và trọng số, công cụ tìm kiếm dùng nó để so truy vấn với các tài liệu, còn [[Attention]] dùng nó để quyết định những từ nào quan trọng với nhau. Chuẩn (norm) đo độ dài của một vector. Ta cần độ dài để tính khoảng cách, để giữ cho trọng số của mô hình nhỏ, và để giới hạn độ lớn của một bước huấn luyện.

**Cần biết trước:** [[Vectors]]<br>**Đọc tiếp:** [[Matrices]] · [[Cosine Similarity]] · [[Euclidean Distance]] · [[Attention]]
{: .nb-path}

## Một điểm số đo độ khớp hướng {#an-alignment-score}

Lấy hai chặng đi bộ trong [[Vectors]], a = (3, 1) và b = (1, 2). Nhân chúng theo từng thành phần rồi cộng các kết quả lại: 3 · 1 + 1 · 2 = 5. Con số này là **tích vô hướng**, viết là a·b. Dấu của nó cho biết hai mũi tên nằm thế nào so với nhau:

- **Dương**, như ở đây: góc giữa chúng nhỏ hơn 90°.
- **Bằng 0**: chúng vuông góc. Với (3, 1) và (−1, 3), hai tích là −3 và 3, và chúng triệt tiêu nhau.
- **Âm**: góc lớn hơn 90°. Với (3, 1) và (−1, −2), tổng là −3 − 2 = −5.

Vậy tích vô hướng là một **điểm số đo độ khớp hướng** (alignment score). Nó cũng tăng theo độ dài của các vector: nhân đôi a thành (6, 2) thì điểm số tăng gấp đôi lên 10, dù góc không đổi. Nếu chia tích vô hướng cho cả hai độ dài, ảnh hưởng này biến mất và chỉ còn góc là quan trọng. Kết quả gọi là [[Cosine Similarity]].

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/dot-product.svg" alt="" width="120" height="84">
<div markdown="1">

**Một mũi tên xoay.** Giữ nguyên độ dài của hai mũi tên và xoay một mũi tên đủ một vòng. Trên đường đi, tích vô hướng thay đổi thế nào, và nó đổi dấu ở góc nào?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="vectors" data-config='{"a":[3,1],"b":[1,2],"show":"dot","projection":true,"play":"turn"}'></div>
<figcaption>Bấm nút Xoay và nhìn con số a·b khi b xoay. Lúc đầu, a = (3, 1) và b = (1, 2) cho a·b = 5 với góc 45°. Mũi tên xanh lá là cái bóng của b trên đường thẳng chứa a khi ánh sáng chiếu vuông góc với đường thẳng đó. Nó là (1.5, 0.5), dài khoảng 1.58. Mục về phép chiếu ở dưới sẽ tính nó.</figcaption>
</figure>

Bạn thấy gì?

- **Cùng hướng: giá trị lớn nhất.** Nó là tích của hai độ dài, ‖a‖‖b‖ = √10 · √5 ≈ 7.07.
- **Vuông góc: đúng bằng 0.** Bấm “b ⟂ a” (b vuông góc với a) để thấy. Cái bóng đã co lại thành một điểm.
- **Quá 90°: số âm.** Cái bóng chỉ ngược về phía sau.

## Hai công thức cho cùng một con số {#two-formulas-for-one-number}

Với hai vector $$\mathbf{a}$$ và $$\mathbf{b}$$, mỗi vector có $$n$$ thành phần:

$$
\mathbf{a} \cdot \mathbf{b} = \mathbf{a}^\top \mathbf{b} = \sum_{i=1}^{n} a_i b_i = \lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert \cos\theta ,
$$

trong đó $$\theta$$ (theta) là góc giữa hai mũi tên. Ký hiệu $$\sum_{i=1}^{n}$$ nghĩa là "cộng lại với $$i = 1, 2, \dots, n$$", nên tổng đó là $$a_1 b_1 + a_2 b_2 + \dots + a_n b_n$$. Đây là cách bạn tính tích vô hướng. Dạng cuối cùng, độ dài nhân độ dài nhân cosin, cho biết con số này có nghĩa gì. Dạng $$\mathbf{a}^\top \mathbf{b}$$, một hàng nhân một cột, là một cách viết khác của cùng tổng đó; bài [[Matrices]] giải thích nó.

- Độ dài không bao giờ âm, nên dấu là do $$\cos\theta$$ quyết định. Nó dương với góc nhỏ hơn 90°, bằng 0 tại 90° và âm với góc lớn hơn 90°. Hai vector có $$\mathbf{a} \cdot \mathbf{b} = 0$$ được gọi là **trực giao** (orthogonal), một cách nói khác của vuông góc.
- Tích vô hướng của một vector với chính nó là bình phương độ dài của nó: $$\mathbf{a} \cdot \mathbf{a} = a_1^2 + \dots + a_n^2 = \lVert \mathbf{a} \rVert^2$$.

Giờ hãy tính góc giữa $$\mathbf{a} = (3, 1)$$ và $$\mathbf{b} = (1, 2)$$, vị trí ban đầu trong hình. Tích vô hướng là $$\mathbf{a} \cdot \mathbf{b} = 3 \cdot 1 + 1 \cdot 2 = 5$$. Các độ dài là $$\lVert \mathbf{a} \rVert = \sqrt{3^2 + 1^2} = \sqrt{10}$$ và $$\lVert \mathbf{b} \rVert = \sqrt{1^2 + 2^2} = \sqrt{5}$$. Chia tích vô hướng cho cả hai độ dài, ta được $$\cos\theta = 5 / (\sqrt{10}\sqrt{5}) = 5/\sqrt{50} \approx 0.707$$, và góc có cosin này là $$\theta = 45°$$.

### Vì sao tổng các tích lại đo được góc {#why-the-sum-of-products-measures-the-angle}

Hãy vẽ tam giác tạo bởi hai mũi tên và đoạn nối hai đầu của chúng. Độ dài cạnh thứ ba tính được theo hai cách: dùng góc, với định lý cosin ở trường phổ thông, hoặc dùng tọa độ. Hai cách phải cho cùng một số, và điều đó chỉ có thể xảy ra nếu $$\mathbf{a} \cdot \mathbf{b} = \lVert \mathbf{a} \rVert \lVert \mathbf{b} \rVert \cos\theta$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Vì sao đúng: định lý cosin</summary>

Không hề hiển nhiên rằng "nhân các thành phần rồi cộng lại" có liên quan gì đến góc. Cầu nối là **định lý cosin** (law of cosines) bạn đã học ở phổ thông — dạng mở rộng của định lý Pythagoras cho tam giác bất kỳ. Đặt $$\mathbf{a}$$ và $$\mathbf{b}$$ chung gốc. Cạnh thứ ba của tam giác là $$\mathbf{a} - \mathbf{b}$$, vì đó là bước đi từ đầu mũi tên $$\mathbf{b}$$ đến đầu mũi tên $$\mathbf{a}$$. Định lý cosin nói rằng

$$
\lVert \mathbf{a} - \mathbf{b} \rVert^2 = \lVert \mathbf{a} \rVert^2 + \lVert \mathbf{b} \rVert^2 - 2\,\lVert \mathbf{a} \rVert\, \lVert \mathbf{b} \rVert \cos\theta .
$$

(Với $$\theta = 90°$$, cosin bằng 0, số hạng cuối biến mất và ta được định lý Pythagoras.) Bây giờ khai triển cùng vế trái đó bằng đại số thay vì hình học. Bình phương độ dài là tích vô hướng của vector với chính nó. Ta nhân các dấu ngoặc ra như với số thông thường, và vì $$\mathbf{a} \cdot \mathbf{b} = \mathbf{b} \cdot \mathbf{a}$$ nên hai số hạng ở giữa bằng nhau:

$$
\lVert \mathbf{a} - \mathbf{b} \rVert^2 = (\mathbf{a} - \mathbf{b}) \cdot (\mathbf{a} - \mathbf{b})
$$

$$
= \mathbf{a} \cdot \mathbf{a} - 2\, \mathbf{a} \cdot \mathbf{b} + \mathbf{b} \cdot \mathbf{b}
$$

$$
= \lVert \mathbf{a} \rVert^2 - 2\, \mathbf{a} \cdot \mathbf{b} + \lVert \mathbf{b} \rVert^2 .
$$

Cả hai kết quả đều bằng $$\lVert \mathbf{a} - \mathbf{b} \rVert^2$$, nên chúng bằng nhau. Triệt tiêu $$\lVert \mathbf{a} \rVert^2 + \lVert \mathbf{b} \rVert^2$$ ở cả hai bên rồi chia cho $$-2$$:

$$
\mathbf{a} \cdot \mathbf{b} = \lVert \mathbf{a} \rVert\, \lVert \mathbf{b} \rVert \cos\theta .
$$

Vậy nhân các thành phần rồi cộng lại cho ta tích hai độ dài nhân với cosin của góc. Kiểm tra với $$\mathbf{a} = (3, 1)$$ và $$\mathbf{b} = (1, 2)$$. Theo tọa độ, $$\mathbf{a} - \mathbf{b} = (2, -1)$$ có bình phương độ dài là $$2^2 + (-1)^2 = 5$$. Theo định lý cosin, với bình phương độ dài là 10 và 5 và góc 45°, nó là $$10 + 5 - 2\sqrt{10}\sqrt{5}\cos 45° = 15 - 10 = 5$$, đúng bằng kết quả kia. ✓

</details>

### Góc trong 768 chiều {#angles-in-768-dimensions}

Trong 2 hoặc 3 chiều, bạn có thể vẽ góc ra và đo nó. Trong $$\mathbb{R}^{768}$$, tức các vector có 768 thành phần, không ai vẽ được góc, nên ta dùng công thức để *định nghĩa* góc: $$\theta$$ là góc có $$\cos\theta = \mathbf{a} \cdot \mathbf{b} / (\lVert \mathbf{a} \rVert \lVert \mathbf{b} \rVert)$$. Cosin luôn nằm giữa −1 và 1, nên định nghĩa này chỉ dùng được nếu phân số bên phải cũng vậy. Đúng là như thế, vì tích vô hướng, sau khi bỏ dấu, không bao giờ lớn hơn tích hai độ dài. Đây là **bất đẳng thức Cauchy–Schwarz**, trong đó $$\lvert \cdot \rvert$$ là giá trị tuyệt đối, tức con số bỏ đi dấu của nó:

$$
\lvert \mathbf{a} \cdot \mathbf{b} \rvert \le \lVert \mathbf{a} \rVert\, \lVert \mathbf{b} \rVert .
$$

Bạn đã thấy điều này trong hình: xoay b thế nào thì tích vô hướng cũng không vượt quá ‖a‖‖b‖. Nó đạt ‖a‖‖b‖ khi hai mũi tên cùng hướng, và −‖a‖‖b‖ khi chúng ngược hướng.

<details class="nb-more" markdown="1">
<summary markdown="span">Chứng minh, và khi nào hai vế bằng nhau</summary>

Ý tưởng là dùng việc bình phương độ dài không thể âm. Giả sử $$\mathbf{b}$$ khác vector 0 (với vector 0 thì cả hai vế đều bằng 0). Với mọi số $$t$$:

$$
0 \le \lVert \mathbf{a} - t\,\mathbf{b} \rVert^2 = \lVert \mathbf{a} \rVert^2 - 2t\, (\mathbf{a} \cdot \mathbf{b}) + t^2 \lVert \mathbf{b} \rVert^2 .
$$

Hãy xem vế phải là một hàm của $$t$$. Nó là một parabol hướng lên và không bao giờ xuống dưới 0, nên nó chạm 0 nhiều nhất một lần. Theo công thức nghiệm của phương trình bậc hai ở phổ thông, điều này nghĩa là phần nằm dưới dấu căn, tức biệt thức, không lớn hơn 0: $$4(\mathbf{a} \cdot \mathbf{b})^2 - 4\lVert \mathbf{a} \rVert^2 \lVert \mathbf{b} \rVert^2 \le 0$$. Chuyển số hạng thứ hai sang vế kia, chia cho 4 rồi lấy căn bậc hai, ta được bất đẳng thức cần chứng minh.

Hai vế chỉ bằng nhau nếu parabol chạm 0, tức là $$\mathbf{a} = t\,\mathbf{b}$$ với một $$t$$ nào đó. Vậy với độ dài cố định, tích vô hướng lớn nhất khi hai vector cùng hướng ($$t > 0$$) và âm nhất khi chúng ngược hướng ($$t < 0$$). Hai bài sau này dùng đến điều đó. [[Partial Derivatives and Gradients]] dùng nó để tìm hướng mà một hàm tăng nhanh nhất, và nó cũng là lý do [[Cosine Similarity]] không bao giờ vượt quá 1.

</details>

## Phép chiếu {#projection}

Bao nhiêu phần của $$\mathbf{b}$$ nằm dọc theo $$\mathbf{a}$$? Hạ một đường vuông góc từ đầu mũi tên $$\mathbf{b}$$ xuống đường thẳng đi qua $$\mathbf{a}$$. Ta được một tam giác vuông. Cạnh huyền của nó là $$\mathbf{b}$$, còn cạnh kề góc $$\theta$$ là "cái bóng", nên cái bóng có độ dài $$\lVert \mathbf{b} \rVert \cos\theta$$. Thay $$\cos\theta$$ bằng $$\mathbf{a} \cdot \mathbf{b} / (\lVert \mathbf{a} \rVert \lVert \mathbf{b} \rVert)$$ thì $$\lVert \mathbf{b} \rVert$$ bị triệt tiêu:

$$
\text{shadow length} = \lVert \mathbf{b} \rVert \cos\theta = \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert}, \qquad
\text{projection vector } \mathbf{p} = \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert^2}\, \mathbf{a} .
$$

Vector $$\mathbf{p}$$ được gọi là **hình chiếu** (projection) của $$\mathbf{b}$$ lên $$\mathbf{a}$$. Trong công thức, "shadow length" là độ dài cái bóng. Hình chiếu bằng độ dài này nhân với $$\mathbf{a} / \lVert \mathbf{a} \rVert$$, một vector cùng hướng với $$\mathbf{a}$$ nhưng có độ dài 1. Vector có độ dài 1 gọi là **vector đơn vị** (unit vector). Nếu góc lớn hơn 90°, độ dài cái bóng ra số âm và cái bóng chỉ ngược hướng với $$\mathbf{a}$$.

Với $$\mathbf{a} = (3, 1)$$ và $$\mathbf{b} = (1, 2)$$, ta đã có $$\mathbf{a} \cdot \mathbf{b} = 5$$ và $$\lVert \mathbf{a} \rVert = \sqrt{10}$$. Vậy cái bóng dài $$5/\sqrt{10} \approx 1.58$$, và dưới dạng vector nó là $$(5/10)\,\mathbf{a} = (1.5, 0.5)$$.

Phần còn lại là $$\mathbf{b} - \mathbf{p} = (1, 2) - (1.5, 0.5) = (-0.5, 1.5)$$, tức đường nét đứt trong hình. Nó vuông góc với $$\mathbf{a}$$: $$3 \cdot (-0.5) + 1 \cdot 1.5 = 0$$. Điều này đúng với mọi cặp vector: $$\mathbf{a} \cdot (\mathbf{b} - \mathbf{p}) = \mathbf{a} \cdot \mathbf{b} - \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert^2} \lVert \mathbf{a} \rVert^2 = 0$$. Vậy mọi vector đều tách được thành một phần dọc theo $$\mathbf{a}$$ cộng một phần trực giao với $$\mathbf{a}$$.

Hai phương pháp ở phần sau của sách chính là phép chiếu. [[Linear Regression]] chiếu các giá trị cần dự đoán lên tập mọi dự đoán mà nó có thể đưa ra, nhờ đó được dự đoán gần nhất có thể. [[PCA]] chiếu dữ liệu có nhiều thành phần lên một vài hướng, để mô tả nó bằng ít con số hơn.

## Ba chuẩn thường dùng {#three-common-norms}

Một **chuẩn** (norm) là một quy tắc gán cho mỗi vector một độ dài. Đến giờ ta mới dùng một quy tắc, định lý Pythagoras. Trong học máy còn hai quy tắc khác cũng thông dụng. Một con số hoặc ký hiệu nhỏ đặt sau các gạch đứng cho biết đang dùng quy tắc nào:

$$
\lVert \mathbf{x} \rVert_1 = \sum_i \lvert x_i \rvert, \qquad
\lVert \mathbf{x} \rVert_2 = \sqrt{\textstyle\sum_i x_i^2}, \qquad
\lVert \mathbf{x} \rVert_\infty = \max_i \lvert x_i \rvert .
$$

- **Chuẩn L1** $$\lVert \mathbf{x} \rVert_1$$ cộng giá trị tuyệt đối của các thành phần.
- **Chuẩn L2** $$\lVert \mathbf{x} \rVert_2$$ là chuẩn Euclid ở trên. Gạch đứng không kèm số, $$\lVert \mathbf{x} \rVert$$, nghĩa là L2.
- **Chuẩn L∞** $$\lVert \mathbf{x} \rVert_\infty$$ ("L vô cùng") là giá trị tuyệt đối lớn nhất.

Với $$\mathbf{a} = (3, 1)$$, chúng cho $$\lVert \mathbf{a} \rVert_1 = 3 + 1 = 4$$, $$\lVert \mathbf{a} \rVert_2 = \sqrt{10} \approx 3.16$$ và $$\lVert \mathbf{a} \rVert_\infty = 3$$. Với mọi vector, L1 luôn lớn hơn hoặc bằng L2, và L2 luôn lớn hơn hoặc bằng L∞.

<figure class="nb-fig">
<div class="nb-widget" data-widget="lp-ball" data-config='{"v":[3,1]}'></div>
<figcaption>Bấm nút để chạy. Mũi tên v = (3, 1) đứng yên, chỉ cái thước đo thay đổi: độ lớn của nó là 4 theo L1 (p = 1), 3.16 theo L2 (p = 2) và 3 theo L∞. Số p là tên của chuẩn, và nút chạy tăng nó dần từ 1. Đường cong màu cam là mọi điểm có cùng độ lớn với v: một hình thoi, một hình tròn, một hình vuông.</figcaption>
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
<figcaption>Hình 1. Tất cả các điểm có chuẩn bằng 1 theo ba chuẩn khác nhau. Hình thoi L1 có các góc nhọn nằm trên các trục, nơi một trong hai tọa độ bằng đúng 0. Mục tiếp theo dùng đến các góc này.</figcaption>
</figure>

### Vì sao L1 cho trọng số thưa {#why-l1-gives-sparse-weights}

Huấn luyện một mô hình nghĩa là chọn các trọng số sao cho sai số của nó, gọi là **loss**, trở nên nhỏ. Người ta thường cộng thêm vào loss một **hình phạt** lên độ lớn của các trọng số, để trọng số không quá lớn ([[Regularization]] giải thích vì sao việc này có ích). Gọi $$\mathbf{w}$$ là vector gồm mọi trọng số. Hình phạt có thể dùng bình phương chuẩn L2, $$\lambda \lVert \mathbf{w} \rVert_2^2$$ (còn gọi là weight decay), hoặc chuẩn L1, $$\lambda \lVert \mathbf{w} \rVert_1$$. Ở đây $$\lambda$$ (lambda) là con số do bạn chọn, quyết định hình phạt mạnh đến đâu. Cả hai hình phạt đều kéo mọi trọng số về 0, nhưng chỉ L1 làm cho nhiều trọng số bằng đúng 0. Một vector trọng số có nhiều số 0 gọi là **thưa** (sparse).

Khác biệt nằm ở lực kéo của mỗi hình phạt khi trọng số đã nhỏ. Lực kéo lên một trọng số $$w_i$$ là tốc độ thay đổi của hình phạt khi trọng số đó thay đổi, tức độ lớn của đạo hàm. Hình phạt L2 chứa $$\lambda w_i^2$$, có đạo hàm với độ lớn $$2\lambda \lvert w_i \rvert$$. Hình phạt L1 chứa $$\lambda \lvert w_i \rvert$$, là một đường thẳng ở mỗi phía của 0, với độ dốc có độ lớn $$\lambda$$. Với $$\lambda = 0.1$$:

| trọng số | lực kéo L2 | lực kéo L1 |
|---|---|---|
| 1 | 0.2 | 0.1 |
| 0.1 | 0.02 | 0.1 |
| 0.01 | 0.002 | 0.1 |

- **L2:** lực kéo yếu dần cùng với trọng số. Trọng số co lại nhưng hầu như không bao giờ chạm đúng 0.
- **L1:** lực kéo giữ nguyên dù trọng số nhỏ đến đâu. Bản thân loss có thể kéo trọng số ra xa 0. Nếu lực kéo đó yếu hơn $$\lambda$$, hình phạt thắng, và trọng số về hẳn 0 rồi nằm yên ở đó.

Hình 1 cho thấy cùng điều đó bằng hình ảnh. Giả sử các trọng số phải nằm trong hình thoi L1. Hãy bắt đầu từ bộ trọng số có loss nhỏ nhất, nằm ngoài hình thoi, và vẽ đường cong gồm mọi bộ trọng số có loss lớn hơn một chút. Cho đường cong lớn dần đến khi nó chạm vào hình thoi lần đầu: điểm chạm có loss nhỏ nhất trong phạm vi cho phép. Các góc nhọn nhô ra ngoài, nên đường cong thường chạm một góc trước, và tại đó một tọa độ bằng đúng 0. Đường tròn L2 không có góc nào, nên điểm chạm thường không có tọa độ nào bằng 0. Hình 2a–b cho thấy sự khác biệt này trên dữ liệu thật.

## Khoảng cách và độ tương đồng từ tích vô hướng {#distance-and-similarity-from-dot-products}

Khoảng cách giữa hai điểm là chuẩn của hiệu, $$\lVert \mathbf{a} - \mathbf{b} \rVert$$ ([[Euclidean Distance]]). Bình phương của nó viết được bằng các tích vô hướng: $$\lVert \mathbf{a} - \mathbf{b} \rVert^2 = \lVert \mathbf{a} \rVert^2 - 2\,\mathbf{a}\cdot\mathbf{b} + \lVert \mathbf{b} \rVert^2$$. Với $$\mathbf{a} = (3, 1)$$ và $$\mathbf{b} = (1, 2)$$, nó bằng $$10 - 2 \cdot 5 + 5 = 5$$. Tính trực tiếp cũng ra như vậy: $$\mathbf{a} - \mathbf{b} = (2, -1)$$ có bình phương độ dài là $$4 + 1 = 5$$.

Chia một vector cho độ dài của nó thì được một vector dài 1. Việc này gọi là **chuẩn hóa** (normalizing). Nếu $$\mathbf{a}$$ và $$\mathbf{b}$$ đều dài 1, bình phương khoảng cách là $$1 - 2\,\mathbf{a}\cdot\mathbf{b} + 1 = 2 - 2\,\mathbf{a}\cdot\mathbf{b}$$. Tích vô hướng càng lớn thì khoảng cách càng nhỏ. Vì vậy, để tìm vector gần nhất trong các vector đã chuẩn hóa, chỉ cần tìm tích vô hướng lớn nhất.

Nếu chưa chuẩn hóa, tích vô hướng không đo riêng độ tương đồng. Kéo một vector dài gấp 10 lần thì mọi tích vô hướng của nó cũng lớn gấp 10 lần, dù hướng của nó vẫn như cũ. Nếu chỉ hướng mới quan trọng, hãy chuẩn hóa trước. Khi đó tích vô hướng chính là [[Cosine Similarity]], một cách thông dụng để so sánh các [[Embeddings|embedding]], tức những vector đại diện cho từ hoặc món hàng.

[[Matrices|Phép nhân ma trận]] cũng gồm các tích vô hướng. Ma trận là một bảng số, và mỗi phần tử trong tích của hai ma trận là tích vô hướng của một hàng ở ma trận thứ nhất với một cột ở ma trận thứ hai.

## Vì sao attention chia cho √d {#why-attention-divides-by-d}

[[Attention]] là phần của mô hình ngôn ngữ cho phép mỗi từ thu thập thông tin từ các từ khác. Từ đang đi tìm có một vector **query** $$\mathbf{q}$$, và mỗi từ mà nó có thể nhìn tới có một vector **key** $$\mathbf{k}$$. Query được so với từng key bằng một tích vô hướng, gọi là điểm số. Sau đó, một hàm tên là [[Softmax|softmax]] biến các điểm số thành những trọng số có tổng bằng 1, và điểm số càng cao thì trọng số càng lớn. Softmax tính $$e^{\text{score}}$$ cho mỗi điểm số (score), với $$e \approx 2.718$$, rồi chia mỗi kết quả cho tổng của tất cả.

**Vấn đề: điểm số lớn.** Điều quan trọng với softmax là khoảng chênh giữa các điểm số. Dưới đây là ba key, lúc đầu có điểm số 1, 0 và −1, sau đó vẫn các điểm số ấy nhưng nhân với 8. Chẳng hạn ở hàng đầu, $$e^1 \approx 2.718$$, $$e^0 = 1$$ và $$e^{-1} \approx 0.368$$ có tổng là 4.086, và trọng số đầu tiên là $$2.718 / 4.086 \approx 0.67$$.

| Điểm số | Trọng số sau softmax |
| --- | --- |
| 1, 0, −1 | 0.67, 0.24, 0.09 |
| 8, 0, −8 | 0.9997, 0.0003, 0.0000001 |

Ở hàng đầu, cả ba key đều có ảnh hưởng. Ở hàng thứ hai, key đầu tiên chiếm 99.97% trọng số. Khi đó mô hình bỏ qua các key còn lại. Nó cũng học rất chậm, vì huấn luyện là thử các thay đổi nhỏ và đi theo những thay đổi làm loss giảm, mà ở đây thay đổi nhỏ ở điểm số hầu như không làm trọng số thay đổi.

**Vì sao vector dài cho điểm số lớn.** Gọi $$d$$ là số phần tử của $$\mathbf{q}$$, cũng bằng số phần tử của $$\mathbf{k}$$. Giả sử mỗi phần tử là $$+1$$ hoặc $$-1$$, chọn bằng cách tung đồng xu. Khi đó mỗi tích $$q_i k_i$$ cũng là $$+1$$ hoặc $$-1$$, và tích vô hướng cộng $$d$$ số như vậy lại.

Việc này giống như đi $$d$$ bước, mỗi bước ngẫu nhiên sang trái hoặc sang phải. Một số bước triệt tiêu nhau, nên bạn không đi xa tới $$d$$ bước. Nhưng chúng hiếm khi triệt tiêu hết, nên bạn vẫn lệch khỏi điểm xuất phát. Khoảng cách điển hình là $$\sqrt{d}$$; lý do nằm ở cuối mục này. Điểm số lớn nhất có thể là $$d$$, khi mọi tích đều là $$+1$$:

| Số phần tử $$d$$ | Điểm số lớn nhất có thể | Độ lớn điển hình của điểm số, $$\sqrt{d}$$ |
| --- | --- | --- |
| 4 | 4 | 2 |
| 64 | 64 | 8 |
| 1,024 | 1,024 | 32 |

Vậy vector có nhiều phần tử hơn cho điểm số lớn hơn, ngay cả khi các vector là ngẫu nhiên và không có gì giống nhau.

**Cách khắc phục.** Chia mỗi điểm số cho độ lớn điển hình của nó:

$$
\text{score} = \frac{\mathbf{q} \cdot \mathbf{k}}{\sqrt{d}} .
$$

Giờ độ lớn điển hình là 1, dù $$d$$ là 4 hay 1,024, và softmax không còn dồn gần hết trọng số vào một key chỉ vì các vector có nhiều phần tử.

**$$\sqrt{d}$$ từ đâu ra.** Phần này dùng ba ý trong [[Expectation and Variance]]. **Trung bình** (mean) là giá trị bình quân của một số ngẫu nhiên. **Phương sai** (variance) là bình quân của bình phương khoảng cách đến trung bình. Hai số **độc lập** (independent) nếu biết số này không cho bạn biết gì về số kia. Giả sử mọi phần tử của $$\mathbf{q}$$ và $$\mathbf{k}$$ đều độc lập, có trung bình 0 và phương sai 1. Tung đồng xu là một ví dụ: $$+1$$ và $$-1$$ có trung bình 0, và bình phương khoảng cách từ mỗi số đến 0 là 1.

1. Mỗi tích $$q_i k_i$$ có trung bình 0 và phương sai $$1 \cdot 1 = 1$$, vì với các số độc lập có trung bình 0, các phương sai nhân với nhau.
2. Tích vô hướng cộng $$d$$ tích độc lập. Phương sai của các số độc lập cộng lại với nhau, nên phương sai của nó là $$1 + 1 + \dots + 1 = d$$.
3. Độ lớn điển hình là độ lệch chuẩn, tức căn bậc hai của phương sai: $$\sqrt{d}$$.

Hình 2c kiểm tra điều này bằng mô phỏng, với các vector ngẫu nhiên có tới 2048 phần tử. Hình 2a–b thuộc về mục [Vì sao L1 cho trọng số thưa](#why-l1-gives-sparse-weights) và cho thấy các trọng số của một mô hình khi mỗi hình phạt mạnh dần lên.

<figure class="nb-fig">
<img src="/assets/img/notebook/dot-product-penalties-and-scaling.png" alt="Ba ô hình. a: 12 trọng số của một mô hình hồi quy tuyến tính trên dữ liệu rượu vang theo độ mạnh của hình phạt L2 trên trục log; các đường cong trượt êm về 0 và chỉ đến sát 0 ở tận cùng bên phải. b: cùng các trọng số đó theo độ mạnh của hình phạt L1; các đường cong lần lượt chạm 0 và nằm yên ở đó, với số trọng số khác 0 là 11, 11, 6, 2 và 0 ghi dọc phía dưới; cường độ màu và proline tồn tại lâu nhất. c: đồ thị log–log độ lệch chuẩn của tích vô hướng giữa hai vector ngẫu nhiên theo số chiều từ 2 đến 2048; tích vô hướng thô nằm trên đường √d, còn tích vô hướng chia cho √d nằm ngang ở mức 1." loading="lazy">
<figcaption>Hình 2. Chuẩn và tích vô hướng trong thực tế. (a) 12 trọng số của một mô hình dự đoán nồng độ cồn của rượu vang. Khi hình phạt L2 mạnh dần, về phía bên phải, các trọng số co lại êm ái, nhưng không cái nào bằng 0. (b) Với hình phạt L1, chúng lần lượt về đúng 0. (c) Độ lớn điển hình (độ lệch chuẩn) của tích vô hướng giữa các vector ngẫu nhiên tăng theo √d; chia cho √d thì nó giữ ở mức 1. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu (a, b): Wine recognition data, Forina et al., UCI Machine Learning Repository, CC BY 4.0 (bản đi kèm scikit-learn). Hình vẽ riêng cho notebook này (c: mô phỏng).</span></figcaption>
</figure>

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Chiếu $$\mathbf{b} = (2, 1)$$ lên $$\mathbf{a} = (4, 3)$$, rồi kiểm tra rằng phần còn lại vuông góc với $$\mathbf{a}$$.</summary>

$$\mathbf{a} \cdot \mathbf{b} = 4 \cdot 2 + 3 \cdot 1 = 11$$ và $$\lVert \mathbf{a} \rVert^2 = 4^2 + 3^2 = 25$$, nên $$\mathbf{p} = \tfrac{11}{25}(4, 3) = (1.76, 1.32)$$. Độ dài cái bóng là $$\mathbf{a} \cdot \mathbf{b} / \lVert \mathbf{a} \rVert = 11/5 = 2.2$$. Phần còn lại là $$\mathbf{b} - \mathbf{p} = (0.24, -0.32)$$, và $$\mathbf{a} \cdot (0.24, -0.32) = 0.96 - 0.96 = 0$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Hai vector có độ dài $$\lVert \mathbf{a} \rVert = 2$$ và $$\lVert \mathbf{b} \rVert = 3$$. Có thể có $$\mathbf{a} \cdot \mathbf{b} = 7$$ không?</summary>

Không. Theo Cauchy–Schwarz, $$\lvert \mathbf{a} \cdot \mathbf{b} \rvert \le \lVert \mathbf{a} \rVert \lVert \mathbf{b} \rVert = 2 \cdot 3 = 6$$. Giá trị 6 đạt được khi hai vector cùng hướng, và −6 khi chúng ngược hướng. Mọi giá trị từ −6 đến 6 đều có thể xảy ra, tùy theo góc.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một công cụ tìm kiếm xếp hạng tài liệu theo tích vô hướng thô với truy vấn $$\mathbf{q} = (1, 0)$$. Tài liệu A là $$(1, 0)$$, tài liệu B là $$(3, 3)$$. Tài liệu nào đứng đầu, và đó có phải điều bạn muốn?</summary>

B đứng đầu: $$\mathbf{q} \cdot B = 1 \cdot 3 + 0 \cdot 3 = 3$$ so với $$\mathbf{q} \cdot A = 1$$. Nhưng A chỉ đúng theo hướng của truy vấn, với cosine bằng 1. B lệch 45° so với truy vấn, với cosine $$3 / (1 \cdot \sqrt{18}) \approx 0.71$$. B thắng chỉ vì nó dài hơn. Nếu chỉ hướng mới quan trọng, hãy chuẩn hóa trước và dùng [[Cosine Similarity|độ tương đồng cosine]].

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao hình phạt L1 đưa một số trọng số về đúng 0, còn hình phạt L2 chỉ làm chúng nhỏ đi?</summary>

Hình phạt L2 kéo một trọng số với lực $$2\lambda \lvert w_i \rvert$$. Lực này yếu dần khi trọng số nhỏ lại, nên trọng số hầu như không bao giờ về đúng 0. Hình phạt L1 kéo với lực không đổi $$\lambda$$ dù trọng số nhỏ đến đâu. Vì vậy, nếu loss kéo một trọng số ra xa 0 với lực yếu hơn $$\lambda$$, trọng số đó sẽ về hẳn 0. Trong Hình 1, các đường có loss bằng nhau thường chạm hình thoi L1 ở một góc (xem [Vì sao L1 cho trọng số thưa](#why-l1-gives-sparse-weights)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một phép tính attention dùng các vector query và key có $$d = 64$$ thành phần, tất cả độc lập, có trung bình 0 và phương sai 1. Điểm thô $$\mathbf{q} \cdot \mathbf{k}$$ lớn cỡ nào, và nếu không chia cho $$\sqrt{d}$$ thì chuyện gì xảy ra?</summary>

Điểm số có phương sai $$d = 64$$, tức độ lớn điển hình là $$\sqrt{64} = 8$$. Với điểm số lớn như vậy, softmax dồn gần hết trọng số vào một key. Khi đó thay đổi nhỏ ở điểm số hầu như không làm trọng số thay đổi, nên mô hình học chậm. Chia cho $$\sqrt{d} = 8$$ đưa độ lớn điển hình về lại 1.

</details>

## Tìm hiểu thêm {#learn-more}

- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): chương 9, "Dot products and duality".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 3 (Analytic Geometry) — chuẩn, tích trong, độ dài, góc và phép chiếu trực giao.
- [Deep Learning book](https://www.deeplearningbook.org/): chương 2, mục 2.5 (Norms).
- [CS229 cheatsheets](https://stanford.edu/~shervine/teaching/cs-229/): phần "Linear algebra and calculus refresher" (ôn tập đại số tuyến tính và giải tích).

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Chuẩn và tích vô hướng trong thực tế. (a) Dự đoán nồng độ cồn của 178 chai rượu vang từ 12 phép đo khác. Mỗi phép đo được chuẩn hóa: trừ đi trung bình rồi chia cho độ lệch chuẩn của nó, để tất cả có cùng thang đo. Hình phạt (λ/2)‖w‖₂² được cộng vào một nửa sai số bình phương trung bình, tức trung bình của bình phương chênh lệch giữa nồng độ cồn dự đoán và nồng độ thật. Khi λ tăng, các trọng số co dần về 0 một cách trơn tru. Vài trọng số nhỏ lúc đầu tăng lên hoặc đổi dấu; thứ luôn giảm là độ dài ‖w‖. Ngay cả tại λ = 1000 cũng không có trọng số nào bằng đúng 0 (nhỏ nhất là 6·10⁻⁵). Bốn trọng số được tô màu là bốn trọng số lớn nhất khi không có hình phạt: cường độ màu 0.38, proline 0.32, axit malic 0.15 và độ kiềm của tro −0.13 (% cồn trên mỗi độ lệch chuẩn).

(b) Cùng dữ liệu với hình phạt λ‖w‖₁. Các trọng số lần lượt về đúng 0, và từ λ ≈ 0.1 chỉ còn lại cường độ màu và proline.

(c) Trong mô phỏng này, q và k có d thành phần độc lập, lấy từ phân phối chuẩn tắc, một đường cong hình chuông có trung bình 0 và phương sai 1. Với 20,000 cặp cho mỗi d, độ lệch chuẩn của q·k tăng theo √d, từ 1.4 tại d = 2 đến 45 tại d = 2048. Chia cho √d giữ nó lệch không quá 1% so với 1 ở mọi số chiều — chính là cách chia tỉ lệ (scaling) mà attention dùng.

</div>
