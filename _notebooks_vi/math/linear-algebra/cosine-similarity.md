---
title: Cosine Similarity
subtitle: "Độ tương đồng cosine"
updated: 2027-01-02
order: 1
tags: [foundations, geometry]
parents: [Distance Measures]
---

> **Vì sao quan trọng?** Văn bản, ảnh và sản phẩm thường được biến thành vector để có thể so sánh *ý nghĩa* của chúng. Trong các vector như vậy, hướng thường cho biết nội dung nói về điều gì, còn độ dài phụ thuộc vào những thứ ít quan trọng hơn, chẳng hạn văn bản dài hay ngắn. Độ tương đồng cosine (cosine similarity) chỉ so sánh hướng. Nó là một điểm số thông dụng để tìm văn bản theo ý nghĩa thay vì theo đúng từ, và để huấn luyện những mô hình đặt các thứ giống nhau gần nhau.

**Cần biết trước:** [[Vectors]] · [[Dot Product and Norms]] · [[Distance Measures]]<br>**Đọc tiếp:** [[Euclidean Distance]] · [[Embeddings]] · [[Attention]] · [[k-Nearest Neighbors]] · [[Contrastive Learning]] · [[Retrieval-Augmented Generation]]
{: .nb-path}

## So sánh hướng {#comparing-directions}

Hai mũi tên xuất phát từ gốc tọa độ được coi là "giống nhau" nếu chúng chỉ cùng một hướng, bất kể dài bao nhiêu. Lấy văn bản làm ví dụ. Hãy đếm số lần mỗi từ xuất hiện trong một văn bản rồi xếp các số đếm vào một vector, mỗi từ một thành phần. Một bài viết mười trang về mèo dùng cùng những từ như một bài viết một trang về mèo, chỉ là nhiều gấp khoảng mười lần. Vì vậy vector của nó gần như cùng hướng nhưng dài gấp khoảng mười lần. Theo độ tương đồng cosine, hai bài gần như giống hệt nhau. Theo khoảng cách Euclid, chúng cách xa nhau, vì hai đầu mũi tên cách xa nhau.

Điểm số là cosin của góc giữa hai mũi tên. Nó bằng $$1$$ khi chúng cùng hướng, $$0$$ khi chúng vuông góc và $$-1$$ khi chúng ngược hướng. Chẳng hạn, hai văn bản không có từ nào chung có cosine bằng $$0$$.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/cosine-similarity.svg" alt="" width="120" height="84">
<div markdown="1">

**Mũi tên bị kéo dài.** Lấy hai mũi tên và kéo một mũi tên dài ra hơn gấp đôi. Hãy theo dõi hai con số: cos của góc giữa chúng và khoảng cách giữa hai đầu mũi tên. Con số nào thay đổi?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="vectors" data-config='{"a":[3,1],"b":[1,1.5],"show":"cosine","difference":true,"play":"stretch"}'></div>
<figcaption>Bấm nút để chạy: b = (1, 1.5) dài ra gấp 2.5 lần, rồi co lại, còn a = (3, 1) đứng yên. Hãy nhìn hai con số: cos θ, cosin của góc θ giữa hai mũi tên, giữ nguyên 0.789, còn khoảng cách ‖a − b‖ giữa hai đầu mũi tên (xanh lá) thay đổi liên tục.</figcaption>
</figure>

Bạn thấy gì?

- **Góc không quan tâm tới độ dài.** Kéo dài b không làm nó xoay, nên cos θ đứng yên.
- **Khoảng cách thì có quan tâm.** Hai đầu mũi tên rời xa nhau dù hướng vẫn như cũ.
- **Hãy kéo b để xoay nó.** Chỉ khi đó cos θ mới đổi: tiến về 1 khi hai mũi tên thẳng hàng, bằng 0 khi vuông góc, bằng −1 khi ngược hướng.

## Cosine của góc {#the-cosine-of-the-angle}

Với hai vector $$x$$ và $$y$$ có $$d$$ thành phần, cả hai đều khác vector 0,

$$
\cos(x, y) = \frac{x^\top y}{\lVert x \rVert_2 \, \lVert y \rVert_2} = \frac{\sum_i x_i y_i}{\sqrt{\sum_i x_i^2}\,\sqrt{\sum_i y_i^2}} \in [-1, 1].
$$

Đây là công thức $$x^\top y = \lVert x \rVert \lVert y \rVert \cos\theta$$ trong bài [[Dot Product and Norms]], chia cho hai độ dài. Tử số là tích vô hướng, mẫu số là tích hai độ dài. Với hai mũi tên trong hình, $$(3, 1)$$ và $$(1, 1.5)$$, tích vô hướng là $$3 \cdot 1 + 1 \cdot 1.5 = 4.5$$ và các độ dài là $$\sqrt{10}$$ và $$\sqrt{3.25}$$, nên cosine là $$4.5 / \sqrt{32.5} \approx 0.789$$.

Còn một cách tính thứ hai. Trước hết chia mỗi vector cho độ dài của nó, để nó có độ dài 1. Kết quả được viết với dấu mũ: $$\hat{x} = x / \lVert x \rVert$$. Sau đó lấy tích vô hướng: $$\cos(x, y) = \hat{x}^\top \hat{y}$$.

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
<figcaption>Hình 1. Độ tương đồng cosine chỉ nhìn vào góc. Với a = (2, 1) và b = (5, 3), tích vô hướng là 13 và các độ dài là √5 và √34, nên cosine là 13/√170 ≈ 0.997, tức góc chỉ 4.4°, dù đầu mũi tên b ở rất xa. Với a và c = (1, 2), cosine là 4/5 = 0.8, tức góc 36.9°. Khoảng cách Euclid nhìn vào các đầu mũi tên (nét đứt), và ở đó c gần hơn.</figcaption>
</figure>

## Một ghi chú ngắn, một bài báo dài và một ghi chú về mèo {#a-short-note-a-long-paper-and-a-cat-note}

**Ba bài viết.** Một ghi chú ngắn về học máy, một bài báo dài về cùng chủ đề, và một ghi chú ngắn về mèo. Nếu so số lần xuất hiện của các từ, bài nào "gần" ghi chú đầu tiên nhất?

Giả sử ta chỉ đếm ba từ, *learning*, *model* và *cat*, theo thứ tự này:

- A, ghi chú ngắn, có $$(1, 1, 0)$$: "learning" một lần, "model" một lần, không có "cat";
- B, bài báo dài cùng chủ đề, có $$(10, 10, 1)$$;
- C, ghi chú về mèo, có $$(0, 1, 1)$$.

**A và B.** Tích vô hướng là $$A^\top B = 1 \cdot 10 + 1 \cdot 10 + 0 \cdot 1 = 20$$. Các độ dài là $$\lVert A \rVert = \sqrt{1 + 1 + 0} = \sqrt{2}$$ và $$\lVert B \rVert = \sqrt{100 + 100 + 1} = \sqrt{201}$$, nên

$$
\cos(A, B) = \frac{20}{\sqrt{2}\,\sqrt{201}} = 0.998.
$$

**A và C.** Tích vô hướng là $$A^\top C = 1 \cdot 0 + 1 \cdot 1 + 0 \cdot 1 = 1$$, và cả hai độ dài đều là $$\sqrt{2}$$, nên $$\cos(A, C) = 1/(\sqrt{2}\sqrt{2}) = 0.5$$.

Khoảng cách Euclid lại nói điều ngược lại. Hiệu $$A - B$$ là $$(-9, -9, -1)$$, có độ dài $$\sqrt{81 + 81 + 1} = 12.77$$. Hiệu $$A - C$$ là $$(1, 0, -1)$$, có độ dài $$\sqrt{1 + 0 + 1} = 1.41$$. Vậy theo cosine, bài báo dài gần ghi chú ngắn nhất, vì chúng cùng chủ đề. Theo khoảng cách Euclid, ghi chú về mèo gần nhất, vì nó cũng ngắn.

Điều tương tự xảy ra với văn bản thật (Hình 2). Lời thoại của chín nhân vật Shakespeare, trong chín vở kịch, được cắt thành 229 đoạn trích dài từ 20 đến 600 từ. Mỗi đoạn trở thành một vector đếm từ, với một thành phần cho mỗi từ trong 5,878 từ khác nhau. Sau đó, với mỗi đoạn, ta xem đoạn nào khác gần nó nhất.

<figure class="nb-fig">
<img src="/assets/img/notebook/cosine-similarity-shakespeare.png" alt="Ba ô hình. a: biểu đồ điểm log–log giữa độ dài mỗi đoạn trích và độ dài láng giềng gần nhất của nó; các láng giềng Euclid màu cam nằm dưới đường chéo, nhiều điểm ở độ dài tối thiểu 20 từ, còn các láng giềng cosine màu xanh dương phần lớn nằm ở phía trên, 400 đến 600 từ, bất kể đoạn truy vấn dài bao nhiêu. b: với một đoạn trích 174 từ của Romeo, độ tương đồng cosine với mọi đoạn khác theo độ dài của đoạn đó; độ tương đồng tăng theo độ dài; láng giềng gần nhất theo Euclid (vòng cam) là một đoạn 45 từ của nhân vật khác với cosine 0.41, láng giềng gần nhất theo cosine (vòng xanh dương) là một đoạn 481 từ của Romeo với cosine 0.56. c: các cột cho biết tần suất láng giềng gần nhất thuộc cùng một nhân vật: 29% với khoảng cách Euclid trên số đếm thô, 43% với cosine, 43% với khoảng cách Euclid trên vector độ dài đơn vị, so với đường nét đứt mức ngẫu nhiên 12%." loading="lazy">
<figcaption>Hình 2. Văn bản thật: 229 trích đoạn của chín nhân vật Shakespeare. (a) Mỗi chấm là một trích đoạn; trục ngang là độ dài của nó, trục dọc là độ dài của láng giềng gần nhất. Láng giềng gần nhất theo Euclid ngắn hơn chính đoạn đó trong 93% trường hợp. (b) Một truy vấn từ lời của Romeo: láng giềng Euclid là nhân vật khác, láng giềng cosine vẫn là Romeo. (c) Láng giềng gần nhất là cùng nhân vật thường xuyên đến đâu: 43% với cosine, 29% với khoảng cách Euclid, và 12% nếu chọn láng giềng ngẫu nhiên. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: các vở kịch của Shakespeare (phạm vi công cộng), theo bản tổng hợp tiny-shakespeare của Karpathy (char-rnn, giấy phép MIT). Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Bất biến theo tỉ lệ và mối liên hệ với khoảng cách Euclid {#scale-invariance-and-the-link-to-euclidean-distance}

Có bốn tính chất nên biết:

- **Độ dài không ảnh hưởng**: $$\cos(a x, b y) = \cos(x, y)$$ với hai số dương $$a$$ và $$b$$ bất kỳ. Chúng nhân cả tích vô hướng lẫn các độ dài, nên triệt tiêu nhau. Tính chất này gọi là **bất biến theo tỉ lệ** (scale invariance).
- **Liên hệ với khoảng cách Euclid**: với các vector đã được đưa về độ dài 1, $$\lVert \hat{x} - \hat{y} \rVert^2 = 2 - 2\cos(x, y)$$ ([[Dot Product and Norms]]). Cosine càng lớn thì khoảng cách càng nhỏ. Vậy sau khi đưa về độ dài 1, cosine và [[Euclidean Distance]] cho ra cùng các láng giềng gần nhất.
- **Khoảng cách cosine** (cosine distance) $$1 - \cos(x, y)$$ biến độ tương đồng thành một con số bằng 0 khi hai hướng trùng nhau và tăng khi chúng khác nhau. Nhưng nó *không* phải là một metric thật sự ([[Distance Measures]]), vì đi đường vòng có khi lại ngắn hơn đi thẳng. Lấy ba mũi tên ở 0°, 45° và 90°. Khoảng cách trực tiếp từ mũi tên đầu đến mũi tên cuối là $$1 - \cos 90° = 1$$, nhưng đi qua mũi tên ở giữa gồm hai bước 45° và chỉ tốn $$2(1 - \cos 45°) \approx 2 \cdot 0.293 \approx 0.59$$. Còn bản thân góc, $$\arccos(\cos(x, y))$$, thì là một metric giữa các hướng.
- **Không có thành phần âm thì cosine không âm**: nếu mọi thành phần đều bằng 0 hoặc dương, như với số đếm từ, tích vô hướng không thể âm, nên giá trị nằm giữa 0 và 1.

Hãy kiểm tra mối liên hệ với khoảng cách Euclid trên hai ghi chú A và C, có cosine 0.5. Công thức cho $$2 - 2(0.5) = 1$$. Tính trực tiếp: chia cho độ dài $$\sqrt{2}$$, ta được $$\hat{A} = (0.707, 0.707, 0)$$ và $$\hat{C} = (0, 0.707, 0.707)$$. Hiệu của chúng, $$(0.707, 0, -0.707)$$, có bình phương độ dài $$0.5 + 0 + 0.5 = 1$$.

Từ công thức có thể rút ra hai lưu ý. Vector 0 có độ dài 0, mà không thể chia cho 0, nên cosine của nó không xác định. Trong code, người ta thường cộng một số rất nhỏ, chẳng hạn $$10^{-8}$$, vào mẫu số để tránh lỗi. Và nếu độ dài mang thông tin, cosine sẽ vứt nó đi. Điểm đánh giá bằng sao là một ví dụ: một người chỉ cho toàn 1 sao và một người chỉ cho toàn 5 sao có cosine bằng 1. Khi đó hãy dùng thẳng tích vô hướng hoặc khoảng cách Euclid.

## Độ tương đồng cosine được dùng ở đâu {#where-cosine-similarity-is-used}

Cosine là lựa chọn đầu tiên thông dụng mỗi khi một vector đại diện cho ý nghĩa. Mỗi ứng dụng dưới đây có bài riêng ở phần sau của sách.

- [[Embeddings]] là các vector mà mô hình học cho từ, câu hoặc ảnh. Để tìm những mục giống nhau, chúng thường được xếp hạng theo cosine.
- [[Attention]] so sánh một vector query với các vector key bằng tích vô hướng. Nếu trước đó query và key được đưa về độ dài 1, tích vô hướng này chính là cosine. Khi ấy nó được nhân thêm với một con số, vì các điểm số nằm giữa −1 và 1 sẽ cho những trọng số quá đồng đều.
- [[k-Nearest Neighbors]] dự đoán từ những mẫu đã biết giống nhất. Với văn bản và embedding, "giống nhất" thường nghĩa là có cosine lớn nhất.
- [[Contrastive Learning]] huấn luyện mô hình trên các cặp thuộc về nhau. Chẳng hạn, [[CLIP]] dùng ảnh và chú thích của chúng: huấn luyện làm tăng cosine của các cặp khớp nhau và làm giảm cosine của mọi cặp khác.
- [[Retrieval-Augmented Generation]] cho phép mô hình ngôn ngữ trả lời dựa trên tài liệu. Tài liệu được cắt thành các đoạn, các đoạn được xếp hạng theo cosine giữa embedding của chúng và embedding của câu hỏi, rồi những đoạn tốt nhất được đưa cho mô hình.
- Trong [[Neural Networks]], có thể so sánh vector trọng số của hai nơ-ron bằng cosine, để xem cả hai có phản ứng với cùng một mẫu hình hay không.

**Khi mọi vector có chung một phần lớn.** Lấy $$x = (10, 1)$$ và $$y = (10, -1)$$. Cosine của chúng là $$(100 - 1) / (\sqrt{101}\sqrt{101}) = 99/101 \approx 0.98$$, dù thành phần thứ hai của chúng trái ngược nhau. Thành phần thứ nhất lớn mà cả hai cùng có đã che mất sự khác nhau. Trừ đi trung bình của hai vector, $$(10, 0)$$, ta được $$(0, 1)$$ và $$(0, -1)$$, với cosine bằng −1. Các embedding cũng có thể có một phần chung như vậy. Việc trừ đi trung bình của mọi vector trước khi so sánh gọi là **căn giữa** (centering).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tính $$\cos(x, y)$$ với $$x = (3, 4)$$ và $$y = (4, 3)$$, rồi tính cho $$x$$ và $$-2x$$.</summary>

Tích vô hướng là $$x^\top y = 12 + 12 = 24$$, và cả hai độ dài đều là $$\sqrt{9 + 16} = 5$$, nên $$\cos(x, y) = 24/25 = 0.96$$. Với $$-2x = (-6, -8)$$, tích vô hướng với $$x$$ là $$-18 - 32 = -50$$ và các độ dài là 5 và 10, nên cosine là $$-50/50 = -1$$. Nhân với một số dương không làm cosine thay đổi, nhưng số âm làm mũi tên quay ngược lại.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao cosine coi một bài báo mười trang và một ghi chú một trang cùng chủ đề là gần nhau, còn khoảng cách Euclid lại coi chúng là xa nhau?</summary>

Bài dài dùng cùng những từ đó nhiều gấp khoảng mười lần, nên hai vector đếm từ gần như cùng hướng nhưng có độ dài rất khác nhau. Cosine bỏ qua độ dài: $$\cos(ax, y) = \cos(x, y)$$ với $$a > 0$$. Khoảng cách Euclid so sánh đầu của các mũi tên, và đầu mũi tên của bài dài nằm xa đầu mũi tên của bài ngắn.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Hai embedding có độ dài đơn vị có độ tương đồng cosine 0.8. Khoảng cách Euclid giữa chúng là bao nhiêu?</summary>

$$\lVert \hat{x} - \hat{y} \rVert^2 = 2 - 2 \cdot 0.8 = 0.4$$, nên khoảng cách là $$\sqrt{0.4} \approx 0.63$$. Trong công thức này, cosine lớn hơn luôn cho khoảng cách nhỏ hơn, nên với các vector dài 1, hai cách đo xếp hạng láng giềng giống hệt nhau (xem [Bất biến theo tỉ lệ và mối liên hệ với khoảng cách Euclid](#scale-invariance-and-the-link-to-euclidean-distance)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Hai người dùng chấm cùng ba bộ phim là $$(1, 1, 1)$$ và $$(5, 5, 5)$$ trên thang 1–5. Độ tương đồng cosine nói gì về họ, và điều đó có đúng không?</summary>

Cosine bằng 1, tức "gu giống hệt nhau", trong khi một người ghét mọi bộ phim còn người kia thích tất cả. Hai vector cùng hướng, và chúng chỉ khác nhau ở độ dài, thứ mà cosine bỏ qua. Hãy trừ điểm giữa của thang đo, tức 3, trước: hai vector thành $$(-2, -2, -2)$$ và $$(2, 2, 2)$$, và cosine của chúng bằng $$-1$$. Hoặc dùng một thước đo giữ lại độ dài, như khoảng cách Euclid. (Trừ điểm trung bình của riêng từng người, một bước quen thuộc trong các hệ thống gợi ý, không giúp gì ở đây: cả hai vector đều thành 0 và cosine không xác định.)

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong một mô hình embedding, gần như mọi cặp câu đều có cosine trên 0.9, nên kết quả tìm kiếm trông như ngẫu nhiên. Nguyên nhân có thể là gì, và cách sửa đơn giản là gì?</summary>

Nguyên nhân có thể là mọi embedding có chung một phần lớn, nên tất cả chỉ gần cùng một hướng, giống như $$(10, 1)$$ và $$(10, -1)$$ ở trên. Hãy trừ embedding trung bình (căn giữa) trước khi tính cosine. Phần còn lại là sự khác nhau giữa các câu, và chính nó quyết định góc.

</details>

## Tìm hiểu thêm {#learn-more}

- [Mathematics for Machine Learning](https://mml-book.github.io/), chương 3 "Analytic Geometry", mục "Angles and Orthogonality".
- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): chương về tích vô hướng và tính đối ngẫu, để có hình ảnh hình học.
- [CS224n](https://web.stanford.edu/class/cs224n/): các bài giảng về word vector, nơi độ tương đồng giữa các từ và phép loại suy (analogy) được đo bằng cosine.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Vector đếm từ của 229 đoạn trích (20 đến 600 từ gồm các dòng liên tiếp, 5,878 từ khác nhau) của chín nhân vật Shakespeare trong chín vở kịch. (a) Khoảng cách Euclid chủ yếu đo độ dài. Với 93% đoạn trích, láng giềng gần nhất theo Euclid ngắn hơn chính đoạn đó: độ dài trung vị là 58 từ với các láng giềng và 121 từ với các đoạn trích. Nó thường là một trong những đoạn ngắn nhất. Một đoạn ngắn có các số đếm nhỏ, nên vector của nó nằm gần gốc tọa độ, còn đầu của hai vector dài thường cách xa nhau. Còn độ dài của láng giềng theo cosine hầu như không phụ thuộc vào độ dài của đoạn truy vấn.

(b) Một truy vấn: 174 từ đầu tiên của Romeo. Láng giềng gần nhất theo Euclid là một đoạn 45 từ của nhân vật khác, chỉ đứng thứ 59 theo cosine; láng giềng gần nhất theo cosine là 481 từ của Romeo. Cosine cũng không hoàn toàn bỏ qua độ dài: đoạn dài chứa nhiều từ thông dụng hơn, nên có nhiều từ chung hơn với mọi đoạn khác, và láng giềng theo cosine dài hơn đoạn truy vấn trong 91% trường hợp.

(c) Nếu đo bằng tỉ lệ đoạn gần nhất thuộc cùng một nhân vật, cosine đạt 43% so với 29% của khoảng cách Euclid (ngẫu nhiên: 12%). Khoảng cách Euclid giữa các vector độ dài đơn vị chọn ra đúng những láng giềng như cosine, đúng như đẳng thức ‖x̂ − ŷ‖² = 2 − 2 cos(x, y) đòi hỏi.

</div>
