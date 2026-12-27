---
title: Cosine Similarity
subtitle: "Độ tương đồng cosine"
updated: 2026-12-27
order: 1
tags: [foundations, geometry]
parents: [Distance Measures]
---

> **Vì sao quan trọng?** Khi vector mã hóa *ý nghĩa* (văn bản, embedding của câu, đặc trưng của ảnh), hướng của vector mang tín hiệu, còn độ dài phần lớn là nhiễu (độ dài văn bản, tần suất từ). Độ tương đồng cosine (cosine similarity) chỉ so sánh hướng, vì vậy nó là điểm số mặc định cho tìm kiếm ngữ nghĩa (semantic search), truy xuất (retrieval) và contrastive learning.

**Cần biết trước:** [[Vectors]] · [[Dot Product and Norms]] · [[Distance Measures]]<br>**Đọc tiếp:** [[Euclidean Distance]] · [[Embeddings]] · [[Attention]] · [[k-Nearest Neighbors]] · [[Contrastive Learning]] · [[Retrieval-Augmented Generation]]
{: .nb-path}

## Hướng, không phải độ dài {#direction-not-length}

Hai mũi tên xuất phát từ gốc tọa độ được coi là "giống nhau" nếu chúng chỉ cùng một hướng, bất kể dài bao nhiêu. Một bài viết một trang về mèo và một bài viết mười trang về mèo có vector đếm từ với độ dài rất khác nhau nhưng gần như cùng hướng; theo cosine hai bài gần như giống hệt nhau, còn theo khoảng cách Euclid chúng lại cách xa nhau.

Điểm số là cosine của góc giữa hai mũi tên: $$1$$ khi cùng hướng, $$0$$ khi vuông góc (không liên quan), $$-1$$ khi ngược hướng.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/cosine-similarity.svg" alt="" width="120" height="84">
<div markdown="1">

**Mũi tên bị kéo dài.** Lấy hai mũi tên và kéo một mũi tên dài ra hơn gấp đôi. Hãy theo dõi hai con số: cos của góc giữa chúng và khoảng cách giữa hai đầu mũi tên. Con số nào thay đổi?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="vectors" data-config='{"a":[3,1],"b":[1,1.5],"show":"cosine","difference":true,"play":"stretch"}'></div>
<figcaption>Bấm nút để chạy: b = (1, 1.5) dài ra gấp 2.5 lần, rồi co lại. Hãy nhìn hai con số: cos θ giữ nguyên 0.789, còn khoảng cách ‖a − b‖ (xanh lá) thay đổi liên tục.</figcaption>
</figure>

Bạn thấy gì?

- **Góc không quan tâm tới độ dài.** Kéo dài b không làm nó xoay, nên cos θ đứng yên.
- **Khoảng cách thì có quan tâm.** Hai đầu mũi tên rời xa nhau dù hướng vẫn như cũ.
- **Hãy kéo b để xoay nó.** Chỉ khi đó cos θ mới đổi: tiến về 1 khi hai mũi tên thẳng hàng, bằng 0 khi vuông góc, bằng −1 khi ngược hướng.

## Cosine của góc {#the-cosine-of-the-angle}

Với $$x, y \in \mathbb{R}^d$$ khác không,

$$
\cos(x, y) = \frac{x^\top y}{\lVert x \rVert_2 \, \lVert y \rVert_2} = \frac{\sum_i x_i y_i}{\sqrt{\sum_i x_i^2}\,\sqrt{\sum_i y_i^2}} \in [-1, 1].
$$

Công thức này suy ra trực tiếp từ dạng hình học của tích vô hướng, $$x^\top y = \lVert x \rVert \lVert y \rVert \cos\theta$$ ([[Dot Product and Norms]]). Một cách tương đương: chuẩn hóa cả hai vector về độ dài đơn vị, $$\hat{x} = x / \lVert x \rVert$$, rồi lấy tích vô hướng: $$\cos(x, y) = \hat{x}^\top \hat{y}$$.

<figure class="nb-fig">
<svg viewBox="0 0 580 256" width="580" role="img" aria-label="Các vector a, b và c: b cùng hướng với a nhưng dài hơn; c nằm gần a nhưng chỉ sang hướng khác">
<line class="ax" x1="40" y1="236" x2="380" y2="236"/>
<line class="ax" x1="50" y1="246" x2="50" y2="36"/>
<line class="c1 thick" x1="50" y1="236" x2="154" y2="184"/>
<polygon class="f1" points="162,180 156,188 151.9,180"/>
<line class="c2 thick" x1="50" y1="236" x2="322.3" y2="72.6"/>
<polygon class="f2" points="330,68 324.6,76.5 320,68.8"/>
<line class="c3 thick" x1="50" y1="236" x2="102" y2="132"/>
<polygon class="f3" points="106,124 106,134.1 98,130"/>
<text class="t" x="168" y="194">a = (2, 1)</text>
<text class="t" x="306" y="58">b = (5, 3)</text>
<text class="t" x="76" y="114">c = (1, 2)</text>
<path class="c2 thick" d="M184.2,168.9 L183.9,168.4 L183.6,167.8 L183.3,167.3 L183.1,166.8 L182.8,166.2 L182.5,165.7 L182.2,165.2 L181.9,164.6 L181.6,164.1 L181.3,163.6 L181.1,163 L180.8,162.5 L180.5,162 L180.2,161.4 L179.9,160.9 L179.5,160.4 L179.2,159.9 L178.9,159.3 L178.6,158.8"/>
<text class="ts" x="174" y="148" text-anchor="end">4.4°</text>
<path class="c3 thick" d="M103.7,209.2 L102.7,207.4 L101.7,205.6 L100.7,203.9 L99.5,202.2 L98.4,200.5 L97.1,198.9 L95.9,197.3 L94.5,195.8 L93.1,194.3 L91.7,192.9 L90.2,191.5 L88.7,190.1 L87.1,188.9 L85.5,187.6 L83.8,186.5 L82.1,185.3 L80.4,184.3 L78.6,183.3 L76.8,182.3"/>
<text class="ts" x="97.8" y="192.2">36.9°</text>
<line class="cm dash" x1="162" y1="180" x2="330" y2="68"/>
<line class="cm dash" x1="162" y1="180" x2="106" y2="124"/>
<text class="tb" x="400" y="40">so với a</text>
<text class="t" x="400" y="66">b: cos = 0.997</text>
<text class="t" x="400" y="82">    ‖a − b‖ = 3.61</text>
<text class="t" x="400" y="112">c: cos = 0.800</text>
<text class="t" x="400" y="128">    ‖a − c‖ = 1.41</text>
<text class="ts" x="400" y="160">Cosine: b gần hơn.</text>
<text class="ts" x="400" y="176">Euclid: c gần hơn.</text>
</svg>
<figcaption>Hình 1. Độ tương đồng cosine chỉ nhìn vào góc: b gần như song song với a (4.4°), nên cos ≈ 1, dù đầu mũi tên của nó ở rất xa. Khoảng cách Euclid nhìn vào các đầu mũi tên (nét đứt): c gần hơn, dù nó lệch hướng 36.9°.</figcaption>
</figure>

## Một ghi chú ngắn, một bài báo dài và một ghi chú về mèo {#a-short-note-a-long-paper-and-a-cat-note}

**Ba bài viết.** Một ghi chú ngắn về học máy, một bài báo dài về cùng chủ đề, và một ghi chú ngắn về mèo. Nếu so số lần xuất hiện của các từ, bài nào "gần" ghi chú đầu tiên nhất?

Số lần xuất hiện của các từ trong bộ từ vựng (*learning*, *model*, *cat*):

- A, một ghi chú ngắn: $$(1, 1, 0)$$;
- B, một bài báo dài cùng chủ đề: $$(10, 10, 1)$$;
- C, một ghi chú về mèo: $$(0, 1, 1)$$.

A so với B: $$A^\top B = 10 + 10 + 0 = 20$$, $$\lVert A \rVert = \sqrt{2} = 1.414$$, $$\lVert B \rVert = \sqrt{201} = 14.18$$, nên

$$
\cos(A, B) = \frac{20}{\sqrt{2}\,\sqrt{201}} = 0.998.
$$

A so với C: $$A^\top C = 1$$, $$\lVert C \rVert = \sqrt{2}$$, nên $$\cos(A, C) = 1/2 = 0.5$$.

Khoảng cách Euclid lại nói điều ngược lại: $$\lVert A - B \rVert = \sqrt{81 + 81 + 1} = 12.77$$ nhưng $$\lVert A - C \rVert = \sqrt{1 + 0 + 1} = 1.41$$. Theo cosine, bài báo dài gần ghi chú ngắn nhất (đúng chủ đề); theo khoảng cách Euclid, ghi chú về mèo mới là gần nhất (độ dài tương tự).

Điều tương tự xảy ra với văn bản thật (Hình 2). Ta cắt lời thoại của chín nhân vật Shakespeare, trong chín vở kịch, thành các đoạn trích có độ dài ngẫu nhiên, biến mỗi đoạn thành một vector đếm từ, rồi xem đoạn nào gần đoạn nào nhất.

<figure class="nb-fig">
<img src="/assets/img/notebook/cosine-similarity-shakespeare.png" alt="Ba ô hình. a: biểu đồ điểm log–log giữa độ dài mỗi đoạn trích và độ dài láng giềng gần nhất của nó; các láng giềng Euclid màu cam nằm dưới đường chéo, nhiều điểm ở độ dài tối thiểu 20 từ, còn các láng giềng cosine màu xanh dương phần lớn nằm ở phía trên, 400 đến 600 từ, bất kể đoạn truy vấn dài bao nhiêu. b: với một đoạn trích 174 từ của Romeo, độ tương đồng cosine với mọi đoạn khác theo độ dài của đoạn đó; độ tương đồng tăng theo độ dài; láng giềng gần nhất theo Euclid (vòng cam) là một đoạn 45 từ của nhân vật khác với cosine 0.41, láng giềng gần nhất theo cosine (vòng xanh dương) là một đoạn 481 từ của Romeo với cosine 0.56. c: các cột cho biết tần suất láng giềng gần nhất thuộc cùng một nhân vật: 29% với khoảng cách Euclid trên số đếm thô, 43% với cosine, 43% với khoảng cách Euclid trên vector độ dài đơn vị, so với đường nét đứt mức ngẫu nhiên 12%." loading="lazy">
<figcaption>Hình 2. Văn bản thật: 229 trích đoạn của chín nhân vật Shakespeare. (a) Láng giềng gần nhất theo Euclid thường chỉ là một trích đoạn ngắn hơn. (b) Một truy vấn từ lời của Romeo: láng giềng Euclid là nhân vật khác, láng giềng cosine vẫn là Romeo. (c) Cosine tìm đúng nhân vật thường xuyên hơn, 43% so với 29%.
<span class="nb-credit">Dữ liệu: các vở kịch của Shakespeare (phạm vi công cộng), theo bản tổng hợp tiny-shakespeare của Karpathy (char-rnn, giấy phép MIT). Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

<details class="nb-more" markdown="1">
<summary markdown="span">Chi tiết Hình 2: toàn bộ số đo</summary>

Vector đếm từ của 229 đoạn trích (20 đến 600 từ gồm các dòng liên tiếp, 5,878 từ khác nhau) của chín nhân vật Shakespeare trong chín vở kịch. (a) Khoảng cách Euclid chủ yếu đo độ dài. Với 93% đoạn trích, láng giềng gần nhất theo Euclid ngắn hơn chính đoạn đó (trung vị 58 từ so với 121), thường là một trong những đoạn ngắn nhất, vì một vector đếm ngắn nằm gần gốc tọa độ nên gần mọi thứ. Còn láng giềng theo cosine thì không phụ thuộc vào độ dài của đoạn truy vấn.

(b) Một truy vấn: 174 từ đầu tiên của Romeo. Láng giềng gần nhất theo Euclid là một đoạn 45 từ của nhân vật khác, chỉ đứng thứ 59 theo cosine; láng giềng gần nhất theo cosine là 481 từ của Romeo. Cosine cũng không hoàn toàn bỏ qua độ dài: trên số đếm thô, đoạn càng dài càng chia sẻ nhiều từ thông dụng với mọi đoạn khác, nên láng giềng theo cosine dài hơn đoạn truy vấn trong 91% trường hợp.

(c) Nếu đo bằng tỉ lệ đoạn gần nhất thuộc cùng một nhân vật, cosine đạt 43% so với 29% của khoảng cách Euclid (ngẫu nhiên: 12%). Khoảng cách Euclid giữa các vector độ dài đơn vị chọn ra đúng những láng giềng như cosine, đúng như đẳng thức ‖x̂ − ŷ‖² = 2 − 2 cos(x, y) đòi hỏi.

</details>

## Bất biến theo tỉ lệ và mối liên hệ với khoảng cách Euclid {#scale-invariance-and-the-link-to-euclidean-distance}

Các tính chất chính:

- **Bất biến theo tỉ lệ**: $$\cos(a x, b y) = \cos(x, y)$$ với mọi $$a, b > 0$$.
- **Liên hệ với khoảng cách Euclid**: với các vector đơn vị, $$\lVert \hat{x} - \hat{y} \rVert^2 = 2 - 2\cos(x, y)$$. Vậy sau khi chuẩn hóa, xếp hạng theo cosine và xếp hạng theo [[Euclidean Distance]] cho ra cùng các láng giềng.
- **Khoảng cách cosine** (cosine distance) $$1 - \cos(x, y)$$ tiện dùng nhưng *không* phải là một metric thật sự (nó có thể vi phạm bất đẳng thức tam giác); còn góc $$\arccos(\cos(x, y))$$ thì là metric.
- Với các đặc trưng không âm (số đếm, TF-IDF), giá trị nằm trong $$[0, 1]$$.

Kiểm tra mối liên hệ trên ví dụ: $$2 - 2(0.5) = 1$$, và đúng là $$\hat{A} - \hat{C} = (0.707, 0, -0.707)$$ có bình phương độ dài bằng $$1$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Hai điều cần cẩn thận khi dùng</summary>

Từ công thức có thể rút ra hai lưu ý thực tế. Cosine không xác định với vector không; trong code hãy cộng một $$\epsilon$$ nhỏ vào mẫu số. Và nếu độ lớn mang thông tin (điểm đánh giá, cường độ), cosine sẽ làm mất thông tin đó; khi ấy hãy cân nhắc dùng thẳng tích vô hướng hoặc khoảng cách Euclid.

</details>

## Cosine được dùng ở đâu: truy xuất, attention, contrastive learning {#where-cosine-is-used-retrieval-attention-contrastive-learning}

Hễ một vector đại diện cho ý nghĩa, cosine thường là lựa chọn đầu tiên: tìm kiếm, gợi ý, attention, ghép ảnh với chữ.

<details class="nb-more" markdown="1">
<summary markdown="span">Sáu nơi cosine xuất hiện</summary>

- [[Embeddings]]: tìm kiếm láng giềng gần nhất trên embedding của từ, câu và ảnh thường xếp hạng theo cosine.
- [[Attention]] chấm điểm một query với các key bằng tích vô hướng; nếu query và key đã được chuẩn hóa thì đó chính là cosine (nhân với một hệ số gọi là nhiệt độ, temperature).
- [[k-Nearest Neighbors]] trên văn bản hoặc embedding thường dùng cosine thay cho khoảng cách Euclid.
- [[Contrastive Learning]] (ví dụ quá trình huấn luyện ảnh-văn bản của [[CLIP]]) đẩy độ tương đồng cosine lên cho các cặp khớp nhau và xuống cho các cặp còn lại.
- [[Retrieval-Augmented Generation]] xếp hạng các đoạn tài liệu theo độ tương đồng cosine với embedding của câu hỏi, rồi đưa những đoạn tốt nhất cho mô hình ngôn ngữ.
- Các vector trọng số trong [[Neural Networks]] đôi khi được so sánh bằng cosine để xem hai nơ-ron có học được cùng một đặc trưng hay không.

Nếu mọi embedding đều chứa chung một thành phần lớn, chúng sẽ trông giống nhau; hãy trừ đi vector trung bình trước ("căn giữa", centering) để cosine phân biệt tốt hơn.

</details>

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tính $$\cos(x, y)$$ với $$x = (3, 4)$$ và $$y = (4, 3)$$, rồi tính cho $$x$$ và $$-2x$$.</summary>

$$x^\top y = 12 + 12 = 24$$ và cả hai chuẩn đều bằng 5, nên $$\cos(x, y) = 24/25 = 0.96$$. Với $$-2x$$, tích vô hướng là $$-2 \lVert x \rVert^2 = -50$$ còn hai chuẩn là 5 và 10, nên cosine bằng $$-1$$: tính bất biến theo tỉ lệ chỉ đúng với hệ số dương.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao cosine coi một bài báo mười trang và một ghi chú một trang cùng chủ đề là gần nhau, còn khoảng cách Euclid lại coi chúng là xa nhau?</summary>

Vector đếm từ của chúng chỉ gần như cùng một hướng nhưng có độ dài rất khác nhau. Cosine chỉ so sánh hướng, $$\cos(ax, y) = \cos(x, y)$$ với $$a > 0$$, nên bỏ qua độ dài. Khoảng cách Euclid so sánh đầu mút của các mũi tên, và đầu mút của văn bản dài nằm xa đầu mút của văn bản ngắn.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Hai embedding có độ dài đơn vị có độ tương đồng cosine 0.8. Khoảng cách Euclid giữa chúng là bao nhiêu?</summary>

$$\lVert \hat{x} - \hat{y} \rVert^2 = 2 - 2 \cdot 0.8 = 0.4$$, nên khoảng cách là $$\sqrt{0.4} \approx 0.63$$. Vì đây là hàm giảm theo cosine, trên các vector đã chuẩn hóa hai cách đo xếp hạng láng giềng giống hệt nhau (xem [Bất biến theo tỉ lệ và mối liên hệ với khoảng cách Euclid](#scale-invariance-and-the-link-to-euclidean-distance)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Hai người dùng chấm cùng ba bộ phim là $$(1, 1, 1)$$ và $$(5, 5, 5)$$ trên thang 1–5. Độ tương đồng cosine nói gì về họ, và điều đó có đúng không?</summary>

Cosine bằng 1, tức "gu giống hệt nhau", trong khi một người ghét mọi bộ phim còn người kia thích tất cả. Ở đây chính độ lớn mang thông tin, và cosine vứt nó đi. Hãy trừ điểm giữa của thang đo, tức 3, trước: hai vector thành $$(-2, -2, -2)$$ và $$(2, 2, 2)$$, và cosine của chúng bằng $$-1$$. Hoặc dùng một thước đo giữ lại độ lớn, như khoảng cách Euclid. (Trừ điểm trung bình của riêng từng người, một bước quen thuộc trong các hệ thống gợi ý, không giúp gì ở đây: cả hai vector đều thành 0 và cosine không xác định.)

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong một mô hình embedding, gần như mọi cặp câu đều có cosine trên 0.9, nên kết quả tìm kiếm trông như ngẫu nhiên. Nguyên nhân có thể là gì, và cách sửa đơn giản là gì?</summary>

Các embedding có chung một thành phần lớn, nên tất cả chỉ gần cùng một hướng và cosine bị thành phần đó chi phối. Hãy trừ embedding trung bình (căn giữa) trước khi tính cosine; khi đó chính sự khác nhau giữa các câu mới quyết định góc.

</details>

## Tìm hiểu thêm {#learn-more}

- [Mathematics for Machine Learning](https://mml-book.github.io/), chương 3 "Analytic Geometry", mục "Angles and Orthogonality".
- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): chương về tích vô hướng và tính đối ngẫu, để có hình ảnh hình học.
- [CS224n](https://web.stanford.edu/class/cs224n/): các bài giảng về word vector, nơi độ tương đồng giữa các từ và phép loại suy (analogy) được đo bằng cosine.
