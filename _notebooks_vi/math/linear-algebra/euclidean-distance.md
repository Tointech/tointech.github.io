---
title: Euclidean Distance
subtitle: "Khoảng cách Euclid"
updated: 2027-01-02
order: 2
tags: [foundations, geometry]
parents: [Distance Measures]
---

> **Vì sao quan trọng?** Khoảng cách Euclid (Euclidean distance) là khoảng cách bạn đo được bằng thước kẻ, và nhiều phương pháp học máy dùng nó. [[Linear Regression]] làm cho dự đoán gần giá trị thật nhất có thể theo khoảng cách này, còn [[k-Nearest Neighbors]] và [[k-Means Clustering]] dùng nó để quyết định điểm nào gần nhau. Nó có thể gây hiểu nhầm trong hai trường hợp: khi các đặc trưng có đơn vị khác nhau, và khi vector có rất nhiều thành phần. Bài này cho thấy cả hai.

**Cần biết trước:** [[Vectors]] · [[Dot Product and Norms]] · [[Distance Measures]] · [[Cosine Similarity]]<br>**Đọc tiếp:** [[k-Nearest Neighbors]] · [[k-Means Clustering]] · [[Principal Component Analysis]] · [[Support Vector Machines]]
{: .nb-path}

## Định lý Pythagoras trong d chiều {#pythagoras-in-d-dimensions}

Khoảng cách Euclid là độ dài đoạn thẳng nối hai điểm. Để tính nó, lấy chênh lệch giữa hai điểm theo mỗi trục, bình phương các chênh lệch, cộng lại, rồi lấy căn bậc hai. Mọi thành phần của vector đều được xử lý như nhau. Chênh lệch lớn ảnh hưởng nhiều hơn chênh lệch nhỏ vì đã được bình phương: chênh lệch 10 thêm 100 vào tổng, còn chênh lệch 1 chỉ thêm 1.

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

- **Đường thẳng ngắn hơn quãng đường đi bộ.** Nó dài 5, còn quãng đường đi bộ là 3 + 4 = 7.
- **Các bình phương cộng lại được, còn độ dài thì không.** 3² + 4² = 9 + 16 = 25 = 5².
- **Thêm chiều thì thêm cạnh.** Có 100 thành phần thì có 100 chênh lệch để bình phương và cộng lại, và quy tắc vẫn như cũ.

Với hai vector $$x$$ và $$y$$, mỗi vector có $$d$$ thành phần, trong đó $$x_i$$ và $$y_i$$ là thành phần thứ $$i$$ của chúng,

$$
d(x, y) = \lVert x - y \rVert_2 = \sqrt{\sum_{i=1}^{d} (x_i - y_i)^2}.
$$

Ở đây $$d(x, y)$$ là khoảng cách, còn $$d$$ đứng một mình là số thành phần. Công thức này là [[Dot Product and Norms|chuẩn]] L2, tức độ dài thông thường, của hiệu $$x - y$$. Nó là một metric theo nghĩa trong bài [[Distance Measures]]: nó không bao giờ âm và chỉ bằng 0 khi hai điểm trùng nhau, hai chiều như nhau, và đi vòng không bao giờ ngắn hơn.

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
<figcaption>Hình 1. Trái: trong 2D, khoảng cách Euclid là cạnh huyền của một tam giác vuông, √(3² + 4²) = 5; trong d chiều bạn cộng thêm bình phương của các chênh lệch khác. Phải: lấy 1000 điểm có tọa độ là các số ngẫu nhiên giữa 0 và 1. Từ một điểm truy vấn ngẫu nhiên, đo khoảng cách tới điểm gần nhất và điểm xa nhất trong số đó. Đường cong cho thấy khoảng chênh giữa hai khoảng cách này, chia cho khoảng cách gần nhất và lấy trung bình trên nhiều điểm truy vấn. Trong 2D nó vào khoảng 100: điểm xa nhất cách xa gấp khoảng 100 lần điểm gần nhất. Trong 1000D nó vào khoảng 0.12: điểm xa nhất chỉ xa hơn điểm gần nhất 12%. Cả hai trục đều là trục log, nên mỗi nấc trên trục dọc là gấp 10 lần.</figcaption>
</figure>

Với hai điểm ở bên trái Hình 1, $$x = (1, 2)$$ và $$y = (4, 6)$$, các chênh lệch là $$4 - 1 = 3$$ và $$6 - 2 = 4$$, nên khoảng cách là $$\sqrt{9 + 16} = 5$$.

## Liên hệ với tích vô hướng và cosine {#links-to-the-dot-product-and-cosine}

Bình phương khoảng cách viết được bằng hai độ dài và một tích vô hướng (bài [[Dot Product and Norms]] chứng minh điều này):

$$
\lVert x - y \rVert^2 = \lVert x \rVert^2 + \lVert y \rVert^2 - 2\, x^\top y .
$$

Hãy kiểm tra với $$x = (1, 2)$$ và $$y = (4, 6)$$. Ta có $$\lVert x \rVert^2 = 1 + 4 = 5$$, $$\lVert y \rVert^2 = 16 + 36 = 52$$ và $$x^\top y = 1 \cdot 4 + 2 \cdot 6 = 16$$. Vậy bình phương khoảng cách là $$5 + 52 - 2 \cdot 16 = 25 = 5^2$$, đúng như trên.

Đẳng thức này hữu ích ở hai điểm.

- **Tốc độ.** Để tìm khoảng cách giữa mọi cặp điểm, chương trình cần các độ dài và mọi tích vô hướng $$x^\top y$$. Hãy viết các điểm thành các hàng của một bảng $$X$$. Khi đó một phép nhân ma trận, $$XX^\top$$, tính mọi tích vô hướng này cùng lúc ([[Matrices]]), và máy tính nhân ma trận rất nhanh.
- **Liên hệ với cosine.** Nếu cả hai vector đều dài 1, cả hai bình phương độ dài đều bằng 1 và tích vô hướng chính là cosin của góc, nên $$\lVert x - y \rVert^2 = 1 + 1 - 2\cos(x, y) = 2 - 2\cos(x, y)$$. Cosine càng lớn thì khoảng cách càng nhỏ, nên cả hai cho ra cùng các láng giềng gần nhất ([[Cosine Similarity]]).

## Có bình phương hay không {#squared-or-not-squared}

Nhiều phương pháp bỏ căn bậc hai đi và làm việc với khoảng cách **bình phương**. Có hai điều khiến việc này thuận tiện. Thứ nhất, căn bậc hai không làm thay đổi điểm nào là gần nhất: nếu $$25 < 36$$ thì cũng có $$5 < 6$$. Thứ hai, khoảng cách bình phương có đạo hàm đơn giản. Với một thành phần, đạo hàm của $$(x - y)^2$$ theo $$x$$ là $$2(x - y)$$. Với nhiều thành phần, gom đạo hàm theo mọi thành phần lại ta được vector $$2(x - y)$$, gọi là gradient ([[Partial Derivatives and Gradients]]).

Tuy vậy, hai đại lượng này không thay thế được cho nhau. Khoảng cách bình phương không phải là metric, vì nó vi phạm bất đẳng thức tam giác. Hãy lấy các điểm 0, 1 và 2 trên một đường thẳng. Khoảng cách bình phương từ 0 đến 2 là 4, nhưng đi qua 1 chỉ có $$1 + 1 = 2$$. Và khi cộng các khoảng cách bình phương lại, như [[k-Means Clustering]] làm, các điểm ở xa có ảnh hưởng lớn hơn so với khi cộng các khoảng cách.

## Các đặc trưng có đơn vị khác nhau {#features-with-different-units}

**Mét hay xentimét.** Chỉ cần ghi chiều cao bằng mét thay vì xentimét, bạn có thể làm thay đổi người "gần" mình nhất không?

Có. Hãy lấy ba người được mô tả bằng chiều cao và thu nhập tính bằng nghìn €: A = (170 cm, 50), B = (190 cm, 51), C = (171 cm, 60). Ai gần A nhất?

Giữa A và B, chênh lệch là 20 cm và 1 nghìn €. Giữa A và C, chênh lệch là 1 cm và 10 nghìn €.

- Chiều cao tính bằng centimet: $$d(A, B) = \sqrt{20^2 + 1^2} = 20.02$$, $$d(A, C) = \sqrt{1^2 + 10^2} = 10.05$$. C gần nhất.
- Chiều cao tính bằng mét, khi đó A = (1.70, 50) và các chênh lệch chiều cao là 0.2 và 0.01: $$d(A, B) = \sqrt{0.2^2 + 1^2} = 1.02$$, $$d(A, C) = \sqrt{0.01^2 + 10^2} = 10.00$$. B gần nhất.

Ba người vẫn như cũ; chỉ có đơn vị đo thay đổi. Tính bằng xentimét, chênh lệch chiều cao là những con số lớn và quyết định kết quả; tính bằng mét thì thu nhập quyết định.

Cách khắc phục thường dùng là **chuẩn hóa** (standardize) từng đặc trưng trước khi tính khoảng cách. Trừ đi trung bình của đặc trưng rồi chia cho độ lệch chuẩn của nó, con số cho biết các giá trị thường nằm cách trung bình bao xa:

$$
x_i \leftarrow \frac{x_i - \mu_i}{\sigma_i} .
$$

Ở đây $$\mu_i$$ (mu) là trung bình của đặc trưng $$i$$, $$\sigma_i$$ (sigma) là độ lệch chuẩn của nó, và mũi tên nghĩa là "thay bằng". Khi tính bằng mét, cả chênh lệch lẫn độ lệch chuẩn đều nhỏ hơn 100 lần so với khi tính bằng xentimét, nên tỉ số của chúng, và do đó khoảng cách, không còn phụ thuộc vào đơn vị. Khoảng cách Mahalanobis ([[Distance Measures]]) còn tính đến việc các đặc trưng như chiều cao và cân nặng thường cùng tăng cùng giảm.

## Khoảng cách trong không gian nhiều chiều {#distances-in-high-dimensions}

Với các điểm ngẫu nhiên có nhiều thành phần, láng giềng gần nhất và xa nhất cuối cùng có khoảng cách gần như bằng nhau, như bên phải Hình 1 cho thấy.

Lý do là bình phương khoảng cách là một tổng, mỗi thành phần góp một số hạng. Với 2 thành phần, cả hai số hạng có thể tình cờ đều nhỏ, và hai điểm nằm rất sát nhau. Với 1000 thành phần, hầu như không bao giờ có chuyện gần như mọi số hạng đều nhỏ. Các số hạng lớn và nhỏ bù trừ cho nhau, và cặp nào cũng có tổng gần như nhau. Lấy hai điểm có các thành phần là số ngẫu nhiên giữa 0 và 1. Bình phương khoảng cách của chúng trung bình là

- $$0.33$$ trong 2 chiều, với độ lệch chuẩn $$0.28$$, bằng 84% giá trị trung bình;
- $$167$$ trong 1000 chiều, với độ lệch chuẩn $$6$$, chỉ bằng 4% giá trị trung bình.

Khi mọi khoảng cách gần như bằng nhau, một xáo trộn nhỏ trong dữ liệu có thể làm đổi điểm gần nhất. Khi đó các phương pháp dựa vào láng giềng gần nhất trở nên kém tin cậy. Một cách khắc phục là trước hết mô tả mỗi đầu vào bằng ít con số hơn nhưng giàu thông tin hơn. [[Principal Component Analysis]] và [[Embeddings]] làm việc này.

Dữ liệu thật thường ít cực đoan hơn, vì các thành phần của chúng phụ thuộc lẫn nhau. Trong một bức ảnh chẳng hạn, các điểm ảnh cạnh nhau thường có giá trị gần nhau. Lấy 1797 ảnh chữ số viết tay trong bài [[Vectors]], mỗi ảnh là một vector gồm 64 giá trị điểm ảnh, và tính khoảng chênh của Hình 1, (xa nhất − gần nhất) / gần nhất, lần lượt với từng ảnh làm điểm truy vấn. Giá trị ở giữa (trung vị) vào khoảng 3.1, tức ảnh xa nhất cách xa gấp khoảng 4 lần ảnh gần nhất. Với 1797 điểm ngẫu nhiên có 64 thành phần giữa 0 và 1, khoảng chênh chỉ khoảng 0.6. Các láng giềng cũng có ý nghĩa: với 98.8% số ảnh, ảnh gần nhất là cùng một chữ số. Điều quyết định là dữ liệu thật sự biến thiên theo bao nhiêu hướng, chứ không phải vector có bao nhiêu thành phần.

Điểm ảnh thô còn có một vấn đề thứ hai: hai bức ảnh có thể gần hoặc xa nhau về giá trị điểm ảnh mà với mắt ta lại không hề giống hoặc khác nhau tương ứng. Hình 2 cho thấy một bức ảnh và ba bản đã bị thay đổi. Nếu coi mỗi ảnh là một vector dài gồm các giá trị điểm ảnh, cả ba bản đều cách ảnh gốc cùng một khoảng cách Euclid.

<figure class="nb-fig">
<img src="/assets/img/notebook/euclidean-distance-same-l2-distance.jpg" alt="Bốn phiên bản của một bức chân dung phụ nữ dựng bằng máy tính, ghi nhãn original (gốc), shifted (dịch chuyển), messed up (bị phá) và darkened (làm tối). Bản dịch chuyển bị dời đi vài điểm ảnh, bản bị phá có các hình chữ nhật đen che hai mắt và miệng, còn bản làm tối thì tối đều toàn bộ." width="680" loading="lazy">
<figcaption>Hình 2. Một bức ảnh (trái) và ba bản đã bị thay đổi: dịch đi vài điểm ảnh, bị bôi đen mắt và miệng, và bị làm tối đều. Cả ba đều có cùng khoảng cách Euclid (L2) so với ảnh gốc, dù một người sẽ nói bản dịch chuyển và bản làm tối gần như giống hệt ảnh gốc, còn bản bị bôi đen thì khác hẳn. Khoảng cách này so sánh điểm ảnh ở từng vị trí; nó không biết bức ảnh vẽ gì.
<span class="nb-credit">Nguồn: Andrej Karpathy, <a href="https://cs231n.github.io/classification/">CS231n: Image Classification</a>, Stanford. Giấy phép MIT.</span></figcaption>
</figure>

## Khoảng cách Euclid trong học máy {#euclidean-distance-inside-ml}

Nhiều phương pháp cực tiểu hóa hoặc so sánh bình phương khoảng cách Euclid, kể cả khi phần mô tả của chúng không nhắc đến khoảng cách. Mỗi phương pháp có bài riêng ở phần sau của sách.

- [[Linear Regression]] dự đoán các con số, chẳng hạn giá nhà. Xếp mọi giá trị thật vào một vector $$y$$ và mọi dự đoán vào một vector khác, $$X\theta$$, trong đó $$X$$ chứa dữ liệu và $$\theta$$ chứa các trọng số. Huấn luyện là tìm các trọng số cho bình phương khoảng cách $$\lVert y - X\theta \rVert^2$$ nhỏ nhất. Cách này gọi là **bình phương tối thiểu** (least squares).
- [[Principal Component Analysis]] mô tả mỗi điểm bằng vài con số rồi dựng lại điểm đó từ chúng. Nó chọn cách mô tả sao cho tổng bình phương khoảng cách giữa các điểm gốc và các điểm dựng lại là nhỏ nhất.
- [[Support Vector Machines]] tách hai lớp bằng một ranh giới nằm xa nhất có thể, theo khoảng cách Euclid, so với các điểm gần nó nhất của cả hai lớp. Chúng cũng có thể dùng độ tương đồng $$\exp(-\gamma \lVert x - y \rVert^2)$$, giảm từ 1 về 0 khi khoảng cách tăng; số dương $$\gamma$$ quyết định nó giảm nhanh đến đâu.
- [[Gaussian Mixture Models and EM]] dùng các phân phối hình chuông. Nếu một quả chuông như vậy rộng như nhau theo mọi hướng, độ cao của nó tại điểm $$x$$ chỉ phụ thuộc vào bình phương khoảng cách $$\lVert x - \mu \rVert^2$$ tới tâm $$\mu$$ của nó.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tính khoảng cách Euclid giữa $$x = (1, 2, 2)$$ và $$y = (4, 6, 2)$$.</summary>

Hiệu hai vector là $$(3, 4, 0)$$, nên $$d = \sqrt{9 + 16 + 0} = 5$$. Hai thành phần thứ ba bằng nhau nên không đóng góp gì.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Để tìm k láng giềng gần nhất của một điểm, bạn chỉ cần xếp hạng các khoảng cách. Dùng khoảng cách $$d$$ hay bình phương $$d^2$$ của nó có khác gì không?</summary>

Không. Với các số không âm, số lớn hơn có bình phương lớn hơn, nên thứ tự các khoảng cách giữ nguyên và ta lấy ra đúng những láng giềng đó. Dùng $$d^2$$ còn bớt được một phép khai căn cho mỗi lần so sánh. Nhưng khi các khoảng cách được cộng lại, như trong k-means, thì có khác, vì bình phương làm cho các khoảng cách lớn có ảnh hưởng nhiều hơn (xem [Có bình phương hay không](#squared-or-not-squared)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Có hai đặc trưng: thu nhập tính bằng đô la (dao động khoảng 100,000) và tuổi tính bằng năm (dao động khoảng 60). Đặc trưng nào quyết định ai là láng giềng gần nhất, và sửa thế nào?</summary>

Thu nhập. Chênh 5,000 đô la thêm $$5{,}000^2 = 25{,}000{,}000$$ vào bình phương khoảng cách, còn chênh lệch tuổi lớn nhất có thể chỉ thêm $$60^2 = 3{,}600$$. Hãy chuẩn hóa từng đặc trưng trước khi tính khoảng cách: trừ đi trung bình rồi chia cho độ lệch chuẩn của nó, $$x_i \leftarrow (x_i - \mu_i)/\sigma_i$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với hai vector đơn vị $$\lVert x \rVert = \lVert y \rVert = 1$$, hãy viết $$\lVert x - y \rVert^2$$ theo độ tương đồng cosine.</summary>

$$\lVert x - y \rVert^2 = \lVert x \rVert^2 + \lVert y \rVert^2 - 2\,x^\top y = 1 + 1 - 2\cos\theta = 2 - 2\cos\theta$$, trong đó $$\theta$$ là góc giữa chúng. Vậy với các vector dài 1, xếp hạng theo khoảng cách Euclid và theo [[Cosine Similarity|độ tương đồng cosine]] cho cùng một thứ tự.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao tìm láng giềng gần nhất trên pixel thô không phải cách tốt để tìm các ảnh giống nhau?</summary>

Chủ yếu vì khoảng cách so sánh pixel theo từng vị trí và không biết bức ảnh vẽ gì: một bản sao dịch đi vài pixel có thể xa ảnh gốc ngang với bản bị bôi đen mắt (Hình 2). Số thành phần lớn gây thêm vấn đề thứ hai: ảnh biến thiên theo càng nhiều hướng độc lập thì khoảng cách tới điểm gần nhất và tới điểm xa nhất càng sát nhau. Những ảnh nhỏ, căn giữa như các chữ số trong bài [[Vectors]] là trường hợp pixel thô vẫn dùng được. Nói chung, hãy so sánh bằng các [[Embeddings|embedding]], tức những vector mà mô hình đã học sao cho các ảnh có nội dung giống nhau nằm gần nhau.

</details>

## Tìm hiểu thêm {#learn-more}

- [Mathematics for Machine Learning](https://mml-book.github.io/), chương 3 "Analytic Geometry": chuẩn và mục "Lengths and Distances".
- [CS231n notes: Image Classification](https://cs231n.github.io/classification/): phân loại láng giềng gần nhất với khoảng cách L1 và L2, và vì sao khoảng cách điểm ảnh là một thước đo độ tương đồng kém.
- [An Introduction to Statistical Learning](https://www.statlearning.com/), chương 2, phần bàn về K-nearest neighbours, và chương 12 về việc chuẩn hóa các biến trước khi phân cụm.
