---
title: Euclidean Distance
subtitle: "Khoảng cách Euclid"
updated: 2027-01-01
order: 2
tags: [foundations, geometry]
parents: [Distance Measures]
---

> **Vì sao quan trọng?** Khoảng cách Euclid (Euclidean distance) là khoảng cách bạn đo được bằng thước kẻ, và nhiều phương pháp học máy dùng nó. Phương pháp bình phương tối thiểu cực tiểu hóa nó, k-means và k-nearest neighbours (kNN) được xây dựng trên nó, còn hàm mật độ Gauss và kernel RBF đều là hàm của nó. Nắm được hai điểm yếu của nó (thang đo của đặc trưng và số chiều cao) sẽ giúp bạn đỡ tốn rất nhiều công debug.

**Cần biết trước:** [[Vectors]] · [[Dot Product and Norms]] · [[Distance Measures]] · [[Cosine Similarity]]<br>**Đọc tiếp:** [[k-Nearest Neighbors]] · [[k-Means Clustering]] · [[Principal Component Analysis]] · [[Support Vector Machines]]
{: .nb-path}

## Định lý Pythagoras trong d chiều {#pythagoras-in-d-dimensions}

Đó là độ dài đoạn thẳng nối hai điểm, tính bằng định lý Pythagoras áp dụng cho từng tọa độ: lấy phần chênh lệch theo mỗi trục, bình phương lên, cộng lại, rồi lấy căn bậc hai. Mọi tọa độ đều được tính ngang nhau, và chênh lệch lớn ảnh hưởng nhiều hơn chênh lệch nhỏ vì đã được bình phương.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/euclidean-distance.svg" alt="" width="120" height="84">
<div markdown="1">

**Băng qua phố.** Để đi từ góc phố này tới góc phố kia, bạn đi 3 khối nhà theo chiều ngang và 4 khối lên trên. Đường thẳng nối hai điểm dài bao nhiêu: 7, 5, hay một số khác?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="vectors" data-config='{"a":[1,1],"b":[4,5],"show":"distance","play":"legs"}'></div>
<figcaption>Bấm nút Đi. Từ đầu mũi tên a = (1, 1) tới đầu mũi tên b = (4, 5): 3 theo chiều ngang, 4 lên trên, rồi đường thẳng (xanh lá) dài 5. Hãy kéo các đầu mũi tên để thử những cặp khác.</figcaption>
</figure>

Bạn thấy gì?

- **Đường thẳng ngắn hơn quãng đường đi bộ.** Là 5, không phải 3 + 4 = 7.
- **Các bình phương cộng lại được, còn độ dài thì không.** 3² + 4² = 9 + 16 = 25 = 5².
- **Thêm chiều thì thêm cạnh.** Có 100 tọa độ thì có 100 cạnh, và quy tắc vẫn như cũ.

Với $$x, y \in \mathbb{R}^d$$,

$$
d(x, y) = \lVert x - y \rVert_2 = \sqrt{\sum_{i=1}^{d} (x_i - y_i)^2}.
$$

Đây là một metric thật sự (không âm, đối xứng, thỏa bất đẳng thức tam giác), và nó chính là [[Dot Product and Norms|chuẩn]] L2 của vector hiệu.

<figure class="nb-fig">
<svg viewBox="0 0 600 268" width="600" role="img" aria-label="Trái: khoảng cách Euclid là cạnh huyền của một tam giác vuông. Phải: độ chênh tương đối giữa láng giềng gần nhất và xa nhất giảm dần theo số chiều">
<line class="grid" x1="50" y1="240" x2="50" y2="45"/>
<line class="grid" x1="80" y1="240" x2="80" y2="45"/>
<line class="grid" x1="110" y1="240" x2="110" y2="45"/>
<line class="grid" x1="140" y1="240" x2="140" y2="45"/>
<line class="grid" x1="170" y1="240" x2="170" y2="45"/>
<line class="grid" x1="200" y1="240" x2="200" y2="45"/>
<line class="grid" x1="230" y1="240" x2="230" y2="45"/>
<line class="grid" x1="50" y1="240" x2="230" y2="240"/>
<line class="grid" x1="50" y1="210" x2="230" y2="210"/>
<line class="grid" x1="50" y1="180" x2="230" y2="180"/>
<line class="grid" x1="50" y1="150" x2="230" y2="150"/>
<line class="grid" x1="50" y1="120" x2="230" y2="120"/>
<line class="grid" x1="50" y1="90" x2="230" y2="90"/>
<line class="grid" x1="50" y1="60" x2="230" y2="60"/>
<line class="ax" x1="50" y1="240" x2="239" y2="240"/>
<line class="ax" x1="50" y1="240" x2="50" y2="39"/>
<text class="ts tc" x="80" y="254">1</text>
<text class="ts tc" x="110" y="254">2</text>
<text class="ts tc" x="140" y="254">3</text>
<text class="ts tc" x="170" y="254">4</text>
<text class="ts tc" x="200" y="254">5</text>
<text class="ts tc" x="230" y="254">6</text>
<text class="ts tc" x="40" y="214">1</text>
<text class="ts tc" x="40" y="184">2</text>
<text class="ts tc" x="40" y="154">3</text>
<text class="ts tc" x="40" y="124">4</text>
<text class="ts tc" x="40" y="94">5</text>
<text class="ts tc" x="40" y="64">6</text>
<path class="fm" d="M80,180 L170,180 L170,60 Z"/>
<line class="c2 thick" x1="80" y1="180" x2="170" y2="180"/>
<line class="c3 thick" x1="170" y1="180" x2="170" y2="60"/>
<line class="c1 thick" x1="80" y1="180" x2="170" y2="60"/>
<path class="ax" d="M160,180 L160,170 L170,170"/>
<circle class="f1" cx="80" cy="180" r="4.5"/>
<circle class="f1" cx="170" cy="60" r="4.5"/>
<text class="t" x="58" y="198">x = (1, 2)</text>
<text class="t" x="178" y="54">y = (4, 6)</text>
<text class="t tc" x="128" y="174">3</text>
<text class="t" x="178" y="124">4</text>
<text class="t tc" x="113" y="108">√(3² + 4²) = 5</text>
<text class="tb tc" x="150" y="20">Pythagoras trong 2D</text>
<line class="grid" x1="360" y1="230" x2="580" y2="230"/>
<text class="ts" x="354" y="234" text-anchor="end">0.1</text>
<line class="grid" x1="360" y1="182.5" x2="580" y2="182.5"/>
<text class="ts" x="354" y="186.5" text-anchor="end">1</text>
<line class="grid" x1="360" y1="135" x2="580" y2="135"/>
<text class="ts" x="354" y="139" text-anchor="end">10</text>
<line class="grid" x1="360" y1="87.5" x2="580" y2="87.5"/>
<text class="ts" x="354" y="91.5" text-anchor="end">100</text>
<line class="grid" x1="360" y1="40" x2="580" y2="40"/>
<text class="ts" x="354" y="44" text-anchor="end">1000</text>
<line class="ax" x1="360" y1="230" x2="580" y2="230"/>
<line class="ax" x1="360" y1="230" x2="360" y2="40"/>
<text class="ts tc" x="360" y="244">2</text>
<text class="ts tc" x="417" y="244">10</text>
<text class="ts tc" x="498.5" y="244">100</text>
<text class="ts tc" x="580" y="244">1000</text>
<path class="c1 thick" d="M360,86.7 L374.4,116.8 L392.4,140.5 L417,160.8 L441.5,175.3 L473.9,190.4 L498.5,199.3 L523,208.2 L555.5,218.6 L580,226.3"/>
<circle class="f1" cx="360" cy="86.7" r="3"/>
<circle class="f1" cx="374.4" cy="116.8" r="3"/>
<circle class="f1" cx="392.4" cy="140.5" r="3"/>
<circle class="f1" cx="417" cy="160.8" r="3"/>
<circle class="f1" cx="441.5" cy="175.3" r="3"/>
<circle class="f1" cx="473.9" cy="190.4" r="3"/>
<circle class="f1" cx="498.5" cy="199.3" r="3"/>
<circle class="f1" cx="523" cy="208.2" r="3"/>
<circle class="f1" cx="555.5" cy="218.6" r="3"/>
<circle class="f1" cx="580" cy="226.3" r="3"/>
<text class="t tc" x="470" y="262">số chiều d (thang log)</text>
<text class="tb tc" x="470" y="20">(xa nhất − gần nhất) / gần nhất</text>
</svg>
<figcaption>Hình 1. Trái: trong 2D, khoảng cách Euclid là cạnh huyền, √(3² + 4²) = 5; trong d chiều bạn chỉ cần cộng thêm bình phương của các cạnh khác. Phải: với 1000 điểm ngẫu nhiên phân bố đều trong hình lập phương đơn vị, khoảng chênh giữa điểm xa nhất và điểm gần nhất (so với điểm gần nhất, lấy trung bình trên các điểm truy vấn ngẫu nhiên) giảm từ khoảng 100 trong 2D xuống còn khoảng 0.12 trong 1000D, nên khái niệm "gần nhất" ngày càng ít ý nghĩa.</figcaption>
</figure>

Ví dụ, $$x = (1, 2)$$ và $$y = (4, 6)$$ chênh nhau $$3$$ và $$4$$, nên $$d = \sqrt{9 + 16} = 5$$.

## Liên hệ với tích vô hướng và cosine {#links-to-the-dot-product-and-cosine}

Khai triển bình phương, ta viết được khoảng cách theo các độ dài và một tích vô hướng:

$$
\lVert x - y \rVert^2 = \lVert x \rVert^2 + \lVert y \rVert^2 - 2\, x^\top y,
$$

Kiểm tra trên ví dụ ở trên: $$\lVert x \rVert^2 = 5$$, $$\lVert y \rVert^2 = 52$$, $$x^\top y = 16$$, nên $$5 + 52 - 32 = 25 = 5^2$$.

Đẳng thức này hữu ích ở hai điểm.

- **Tốc độ.** Để tìm khoảng cách giữa mọi cặp điểm, thư viện cần mọi tích vô hướng $$x^\top y$$. Khi các điểm được lưu thành các hàng của $$X$$, một phép nhân ma trận $$XX^\top$$ chứa tất cả chúng.
- **Liên hệ với cosine.** Với các vector đơn vị, cả hai bình phương độ dài đều bằng 1 và tích vô hướng chính là cosine, nên $$\lVert x - y \rVert^2 = 2 - 2\cos(x, y)$$. Cosine càng lớn thì khoảng cách càng nhỏ, nên cả hai cho ra cùng các láng giềng gần nhất ([[Cosine Similarity]]).

## Có bình phương hay không {#squared-or-not-squared}

Đại lượng thường được cực tiểu hóa là khoảng cách **bình phương** (nó trơn và gradient của nó đơn giản là $$2(x - y)$$); lấy căn bậc hai không làm thay đổi điểm nào là gần nhất. Dù vậy, hãy phân biệt rõ hai đại lượng: k-means cực tiểu hóa khoảng cách bình phương, và $$d^2$$ không phải là metric (nó vi phạm bất đẳng thức tam giác).

## Các đặc trưng có đơn vị khác nhau {#features-with-different-units}

**Mét hay xentimét.** Chỉ cần ghi chiều cao bằng mét thay vì xentimét, bạn có thể làm thay đổi người "gần" mình nhất không?

Mỗi tọa độ được tính theo đơn vị riêng của nó, nên một đặc trưng đo bằng những con số lớn sẽ lấn át các đặc trưng khác. Cách khắc phục: chuẩn hóa từng đặc trưng, $$x_i \leftarrow (x_i - \mu_i)/\sigma_i$$, trước khi tính khoảng cách. (Khoảng cách Mahalanobis còn đi xa hơn và loại bỏ cả tương quan giữa các đặc trưng.)

Ba người được mô tả bằng (chiều cao, thu nhập tính bằng nghìn €): A = (170 cm, 50), B = (190 cm, 51), C = (171 cm, 60). Ai gần A nhất?

- Chiều cao tính bằng centimet: $$d(A, B) = \sqrt{20^2 + 1^2} = 20.02$$, $$d(A, C) = \sqrt{1^2 + 10^2} = 10.05$$. Đáp án: C.
- Chiều cao tính bằng mét, (1.70, 50), v.v.: $$d(A, B) = \sqrt{0.2^2 + 1^2} = 1.02$$, $$d(A, C) = \sqrt{0.01^2 + 10^2} = 10.00$$. Đáp án: B.

Bản thân ba người không hề thay đổi, chỉ có đơn vị đo thay đổi. Chuẩn hóa sẽ loại bỏ sự tùy tiện này.

## Khoảng cách trong không gian nhiều chiều {#distances-in-high-dimensions}

Với dữ liệu ngẫu nhiên trong không gian nhiều chiều, láng giềng gần nhất và xa nhất cuối cùng có khoảng cách gần như bằng nhau (Hình 1, bên phải).

Lý do là bình phương khoảng cách là một tổng, mỗi tọa độ góp một số hạng. Khi có ít tọa độ, một cặp điểm có thể tình cờ gần nhau ở mọi tọa độ và nằm rất sát nhau. Khi có nhiều tọa độ, các số hạng lớn và nhỏ bù trừ cho nhau, và cặp nào cũng có tổng gần như nhau. Với hai điểm ngẫu nhiên phân bố đều trong hình lập phương đơn vị, bình phương khoảng cách vào khoảng

- $$0.33 \pm 0.28$$ trong 2 chiều: độ dao động bằng 84% giá trị trung bình;
- $$167 \pm 6$$ trong 1000 chiều: độ dao động chỉ bằng 4% giá trị trung bình.

(Số sau dấu ± là độ lệch chuẩn.) Khi mọi khoảng cách gần như bằng nhau, việc là điểm "gần nhất" không nói lên nhiều, nên các phương pháp láng giềng gần nhất trên đầu vào thô nhiều chiều trở nên kém tin cậy. Các biểu diễn ít chiều học từ dữ liệu ([[Principal Component Analysis]], [[Embeddings]]) giúp ích trong trường hợp này.

Dữ liệu thật thường ít cực đoan hơn, vì các tọa độ của chúng phụ thuộc lẫn nhau. Với 1797 ảnh chữ số trong bài [[Vectors]], mỗi ảnh 64 điểm ảnh, khoảng chênh tương đối, định nghĩa như trong Hình 1, vào khoảng 3.1 (lần lượt lấy từng ảnh làm điểm truy vấn, rồi lấy trung vị); với 1797 điểm ngẫu nhiên phân bố đều trong 64 chiều, nó chỉ khoảng 0.6. Và với 98.8% số ảnh, ảnh gần nhất là cùng một chữ số. Điều quyết định là dữ liệu thật sự biến thiên theo bao nhiêu hướng, chứ không phải chúng có bao nhiêu tọa độ.

Điểm ảnh thô còn cho thấy một vấn đề thứ hai: khoảng cách giữa hai đầu vào không nhất thiết phản ánh điều ta hiểu là "giống nhau". Hình 2 cho thấy một bức ảnh và ba bản chỉnh sửa của nó, cả ba đều cách ảnh gốc cùng một khoảng cách Euclid, khi coi mỗi ảnh là một vector dài gồm các giá trị điểm ảnh.

<figure class="nb-fig">
<img src="/assets/img/notebook/euclidean-distance-same-l2-distance.jpg" alt="Bốn phiên bản của một bức chân dung phụ nữ dựng bằng máy tính, ghi nhãn original (gốc), shifted (dịch chuyển), messed up (bị phá) và darkened (làm tối). Bản dịch chuyển bị dời đi vài điểm ảnh, bản bị phá có các hình chữ nhật đen che hai mắt và miệng, còn bản làm tối thì tối đều toàn bộ." width="680" loading="lazy">
<figcaption>Hình 2. Một bức ảnh (trái) và ba bản đã bị thay đổi: dịch đi vài điểm ảnh, bị bôi đen mắt và miệng, và bị làm tối đều. Cả ba đều có cùng khoảng cách L2 tính theo điểm ảnh so với ảnh gốc, dù một người sẽ nói bản dịch chuyển và bản làm tối gần như giống hệt ảnh gốc, còn bản bị bôi đen thì khác hẳn. Khoảng cách giữa các đầu vào thô đo mức trùng khớp điểm ảnh, chứ không đo nội dung.
<span class="nb-credit">Nguồn: Andrej Karpathy, <a href="https://cs231n.github.io/classification/">CS231n: Image Classification</a>, Stanford. Giấy phép MIT.</span></figcaption>
</figure>

## Khoảng cách Euclid trong học máy {#euclidean-distance-inside-ml}

Nhiều phương pháp tối thiểu hóa hoặc so sánh bình phương khoảng cách Euclid, thường mà không nói ra.

- [[Linear Regression]]: phương pháp bình phương tối thiểu cực tiểu hóa bình phương độ dài Euclid của vector phần dư $$\lVert y - X\theta \rVert^2$$.
- [[Principal Component Analysis]] tìm không gian con làm cực tiểu sai số tái tạo theo bình phương khoảng cách Euclid.
- [[Support Vector Machines]] với kernel RBF dùng $$\exp(-\gamma \lVert x - y \rVert^2)$$; lề (margin) cũng là một khoảng cách Euclid.
- [[Gaussian Mixture Models and EM]]: một hàm mật độ Gauss đẳng hướng chỉ phụ thuộc vào $$x$$ thông qua $$\lVert x - \mu \rVert^2$$.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tính khoảng cách Euclid giữa $$x = (1, 2, 2)$$ và $$y = (4, 6, 2)$$.</summary>

Hiệu hai vector là $$(3, 4, 0)$$, nên $$d = \sqrt{9 + 16 + 0} = 5$$. Tọa độ thứ ba trùng nhau nên không đóng góp gì.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">k-nearest neighbors chỉ cần xếp hạng các khoảng cách. Dùng $$d$$ hay $$d^2$$ có khác gì không?</summary>

Không. Với số không âm, bình phương là hàm tăng, nên thứ tự các khoảng cách giữ nguyên và ta lấy ra đúng những láng giềng đó. Dùng $$d^2$$ còn bớt được một phép khai căn cho mỗi lần so sánh. Nhưng khi khoảng cách được cộng lại hoặc dùng làm trọng số, như trong hàm mục tiêu của k-means hay kernel RBF, thì có khác (xem [Có bình phương hay không](#squared-or-not-squared)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Có hai đặc trưng: thu nhập tính bằng đô la (dao động khoảng 100,000) và tuổi tính bằng năm (dao động khoảng 60). Đặc trưng nào quyết định ai là láng giềng gần nhất, và sửa thế nào?</summary>

Thu nhập. Chênh vài nghìn đô la đã lấn át mọi chênh lệch về tuổi, vì mỗi tọa độ được tính theo đơn vị riêng của nó. Hãy chuẩn hóa từng đặc trưng, $$x_i \leftarrow (x_i - \mu_i)/\sigma_i$$, trước khi tính khoảng cách.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với hai vector đơn vị $$\lVert x \rVert = \lVert y \rVert = 1$$, hãy viết $$\lVert x - y \rVert^2$$ theo độ tương đồng cosine.</summary>

$$\lVert x - y \rVert^2 = \lVert x \rVert^2 + \lVert y \rVert^2 - 2\,x \cdot y = 2 - 2\cos\theta$$. Trên các embedding đã chuẩn hóa, xếp hạng theo khoảng cách Euclid và theo [[Cosine Similarity|độ tương đồng cosine]] cho cùng một thứ tự.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao tìm láng giềng gần nhất trên pixel thô không phải cách tốt để tìm các ảnh giống nhau?</summary>

Chủ yếu vì khoảng cách pixel đo mức trùng khớp của pixel chứ không đo nội dung: một bản sao dịch đi vài pixel có thể xa ảnh gốc ngang với bản bị bôi đen mắt (Hình 2). Số chiều cao gây thêm vấn đề thứ hai: ảnh biến thiên theo càng nhiều hướng độc lập thì khoảng cách tới điểm gần nhất và tới điểm xa nhất càng sát nhau. Những ảnh nhỏ, căn giữa như các chữ số trong bài [[Vectors]] là trường hợp pixel thô vẫn dùng được. Nói chung, hãy so sánh trên các [[Embeddings|embedding]] đã học thay vì pixel.

</details>

## Tìm hiểu thêm {#learn-more}

- [Mathematics for Machine Learning](https://mml-book.github.io/), chương 3 "Analytic Geometry": chuẩn và mục "Lengths and Distances".
- [CS231n notes: Image Classification](https://cs231n.github.io/classification/): phân loại láng giềng gần nhất với khoảng cách L1 và L2, và vì sao khoảng cách điểm ảnh là một thước đo độ tương đồng kém.
- [An Introduction to Statistical Learning](https://www.statlearning.com/), chương 2, phần bàn về K-nearest neighbours, và chương 12 về việc chuẩn hóa các biến trước khi phân cụm.
