---
title: Distance Measures
subtitle: "Các thước đo khoảng cách"
updated: 2027-01-02
order: 3
tags: [foundations, geometry]
---

> **Vì sao quan trọng?** Nhiều phương pháp học máy phải quyết định những điểm nào là "gần nhau". Tìm kiếm láng giềng gần nhất (nearest-neighbour search) tìm những điểm đã lưu giống một điểm mới nhất. Phân cụm (clustering) xếp các điểm gần nhau vào cùng một nhóm. Công cụ tìm kiếm biến văn bản thành vector rồi trả về những văn bản gần truy vấn nhất. Câu trả lời phụ thuộc vào khoảng cách bạn chọn, nên với những thước đo khác nhau, cùng một dữ liệu có thể cho ra láng giềng gần nhất, cụm và kết quả tìm kiếm khác nhau.

**Cần biết trước:** [[Vectors]] · [[Dot Product and Norms]] · [[Gaussian Distribution]]<br>**Đọc tiếp:** [[Cosine Similarity]] · [[Euclidean Distance]] · [[k-Nearest Neighbors]] · [[k-Means Clustering]]
{: .nb-path}

Bài này giới thiệu tổng quan các thước đo. Hai trong số đó, [[Cosine Similarity]] và [[Euclidean Distance]], có bài riêng ngay sau bài này.

## Gần hay xa tùy vào cách bạn đo {#closeness-depends-on-what-you-measure}

Hỏi "quán cà phê cách bao xa?", bạn có thể nhận được ba kiểu trả lời. Nếu đi bộ theo các dãy phố bàn cờ, bạn cộng số dãy nhà lại (khoảng cách **Manhattan**). Nếu tính theo đường chim bay, bạn đo đoạn thẳng (khoảng cách **Euclid**). Và có người sẽ nói "nó cùng hướng với nhà ga" (**cosine**), câu này không cho biết quán xa bao nhiêu. Không câu nào sai; mỗi câu đo một thứ khác nhau.

Trong học máy, một điểm là một vector gồm các **đặc trưng** (feature), tức những con số mô tả một mẫu, chẳng hạn diện tích và tuổi của một ngôi nhà. Nếu độ lớn của các con số này quan trọng, hãy dùng độ dài của hiệu hai vector. Nếu chỉ hướng của vector quan trọng, như với các văn bản dài ngắn khác nhau, hãy dùng góc.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/distance-measures.svg" alt="" width="120" height="84">
<div markdown="1">

**Cách nhà một kilômét.** Hãy đánh dấu mọi điểm cách nhà bạn đúng một kilômét. Nếu bay được, bạn có một hình tròn. Nếu chỉ được đi dọc theo các con phố ô vuông, bạn có hình gì?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="lp-ball" data-config='{"v":[3,4]}'></div>
<figcaption>Bấm nút để chạy. Đường cong màu cam gồm mọi điểm cách tâm xa bằng đầu mũi tên v = (3, 4). Số p chọn loại khoảng cách. Đo theo đường phố (p = 1), đường cong là hình thoi và v cách tâm 3 + 4 = 7. Đo bằng thước thẳng (p = 2), nó là hình tròn và v cách tâm √(3² + 4²) = 5. Khi chỉ tính cạnh dài nhất (p = ∞), nó là hình vuông và v cách tâm 4.</figcaption>
</figure>

Bạn thấy gì?

- **Điểm đó không hề di chuyển.** Chỉ cái thước thay đổi, và "khoảng cách" đi từ 7 xuống 5 rồi xuống 4.
- **Mỗi cái thước có "hình tròn" riêng:** một hình thoi, một hình tròn, một hình vuông.
- **Vì vậy điểm "gần nhất" cũng có thể đổi.** Hãy so (3, 4) với điểm (0, 5.5). Đo theo đường phố, (0, 5.5) gần tâm hơn: 5.5 so với 7. Đo bằng thước thẳng, (3, 4) gần hơn: 5 so với 5.5.

## Điều kiện để một khoảng cách là metric {#what-makes-a-distance-a-metric}

Không phải điểm số nào cũng là khoảng cách. Một khoảng cách phải chỉ bằng 0 giữa một điểm và chính nó, hai chiều như nhau, và đi vòng không bao giờ ngắn hơn. Thước đo có các tính chất này được gọi là một **metric**. Ta ký hiệu $$d(x, y)$$ là khoảng cách giữa hai điểm $$x$$ và $$y$$.

Với mọi điểm $$x, y, z$$:

1. $$d(x, y) \ge 0$$, và $$d(x, y) = 0$$ khi và chỉ khi $$x = y$$;
2. tính đối xứng, $$d(x, y) = d(y, x)$$;
3. bất đẳng thức tam giác, $$d(x, z) \le d(x, y) + d(y, z)$$: đi từ $$x$$ đến $$z$$ qua $$y$$ không bao giờ ngắn hơn đi thẳng.

Một **độ tương đồng** (similarity) $$s(x, y)$$ thì ngược lại: càng lớn nghĩa là càng gần. Hầu hết các khoảng cách giữa vector là một [[Dot Product and Norms|chuẩn]] của hiệu, $$d(x, y) = \lVert x - y \rVert$$. Các khoảng cách trong hình trên thuộc cùng một họ, gọi là **khoảng cách Minkowski**. Lấy chênh lệch ở mỗi thành phần trong $$d$$ thành phần, bỏ dấu, nâng lên lũy thừa $$p$$, cộng lại, rồi lấy căn bậc $$p$$:

$$
\lVert x - y \rVert_p = \Big(\sum_{i=1}^d \lvert x_i - y_i \rvert^p\Big)^{1/p}, \qquad p = 1 \text{ (Manhattan)},\ 2 \text{ (Euclidean)},\ \infty \text{ (max)}.
$$

Với $$p = 1$$, công thức này cộng các chênh lệch lại, còn với $$p = 2$$ nó là định lý Pythagoras. $$p$$ càng lớn thì chênh lệch lớn nhất càng chi phối tổng, và ở giới hạn $$p = \infty$$ chỉ còn lại chênh lệch lớn nhất.

## Danh mục các thước đo {#a-catalogue-of-measures}

Trong bảng, $$x_i$$ và $$y_i$$ là thành phần thứ $$i$$ của $$x$$ và $$y$$, còn $$x^\top y$$ là tích vô hướng của chúng. Dòng Mahalanobis dùng $$\Sigma$$ (chữ sigma hoa), được giải thích [ở bên dưới](#how-the-measures-relate).

| Thước đo | Công thức | Là metric? | Dùng khi |
|---|---|---|---|
| [[Euclidean Distance]] (L2) | $$\sqrt{\sum_i (x_i - y_i)^2}$$ | có | mọi đặc trưng có thang đo gần nhau, và khoảng cách đường thẳng có ý nghĩa; dùng trong [[k-Means Clustering]] và [[k-Nearest Neighbors]] |
| Manhattan (L1) | $$\sum_i \lvert x_i - y_i \rvert$$ | có | một chênh lệch lớn ở riêng một thành phần không nên chi phối kết quả, vì các chênh lệch không bị bình phương; di chuyển trên lưới ô vuông |
| Chebyshev (L∞) | $$\max_i \lvert x_i - y_i \rvert$$ | có | chỉ chênh lệch lớn nhất là quan trọng, chẳng hạn khi không số đo nào của một chi tiết máy được lệch quá một dung sai cho trước |
| [[Cosine Similarity]] | $$\frac{x^\top y}{\lVert x \rVert \lVert y \rVert}$$ | không (là độ tương đồng; $$1 - \cos$$ không phải metric) | hướng mang ý nghĩa còn độ dài thì không: văn bản, [[Embeddings]] |
| Tích vô hướng | $$x^\top y$$ | không | độ dài cần được tính đến, chẳng hạn khi một hệ thống gợi ý (recommender system) cho các món phổ biến vector dài hơn; cũng là điểm số trong [[Attention]] |
| Mahalanobis | $$\sqrt{(x - y)^\top \Sigma^{-1} (x - y)}$$ | có (nếu dữ liệu biến thiên theo mọi hướng, để $$\Sigma^{-1}$$ tồn tại) | các đặc trưng khác thang đo hoặc tương quan với nhau (thường cùng tăng cùng giảm); tìm điểm bất thường trong dữ liệu theo [[Gaussian Distribution]] |
| Hamming | số vị trí mà $$x_i \ne y_i$$ | có | dãy các số 0 và 1, hoặc chuỗi cùng độ dài: "cat" và "car" có khoảng cách 1 |

## Ba khoảng cách giữa hai điểm {#three-distances-between-two-points}

Lấy $$x = (1, 2)$$ và $$y = (4, 6)$$, khi đó hiệu là $$(3, 4)$$ (Hình 1, bên phải).

- Euclid: $$\sqrt{3^2 + 4^2} = 5$$.
- Manhattan: $$3 + 4 = 7$$.
- Chebyshev: $$\max(3, 4) = 4$$.
- Cosine: tích vô hướng là $$x^\top y = 1 \cdot 4 + 2 \cdot 6 = 16$$, và các độ dài là $$\lVert x \rVert = \sqrt{1 + 4} = \sqrt{5}$$ và $$\lVert y \rVert = \sqrt{16 + 36} = \sqrt{52}$$. Vậy $$\cos = 16 / (\sqrt{5}\sqrt{52}) = 16 / \sqrt{260} \approx 0.992$$. Giá trị lớn nhất có thể là 1, nên hai vector gần như cùng hướng, dù hai điểm cách nhau 5 đơn vị.

Với mọi vector $$v$$, ta có $$\lVert v \rVert_\infty \le \lVert v \rVert_2 \le \lVert v \rVert_1$$. Ở đây $$v$$ là hiệu $$(3, 4)$$, và ba giá trị là $$4 \le 5 \le 7$$.

<figure class="nb-fig">
<svg viewBox="0 0 600 262" width="600" role="img" aria-label="Quả cầu đơn vị của các chuẩn L1, L2 và L vô cùng, cùng ba khoảng cách giữa hai điểm">
<line class="ax" x1="25" y1="150" x2="275" y2="150"/>
<line class="ax" x1="150" y1="268" x2="150" y2="32"/>
<rect class="c3 thick" x="60" y="60" width="180" height="180"/>
<circle class="c1 thick" cx="150" cy="150" r="90"/>
<path class="c2 thick" d="M240,150 L150,60 L60,150 L150,240 Z"/>
<text class="ts" x="243" y="164">1</text>
<text class="ts" x="154" y="56">1</text>
<text class="tb" x="170" y="122">L1</text>
<text class="tb" x="206" y="76">L2</text>
<text class="tb" x="246" y="64">L∞</text>
<text class="tb tc" x="150" y="22">Các điểm cách gốc tọa độ 1</text>
<line class="grid" x1="355" y1="236" x2="355" y2="40"/>
<line class="grid" x1="383" y1="236" x2="383" y2="40"/>
<line class="grid" x1="411" y1="236" x2="411" y2="40"/>
<line class="grid" x1="439" y1="236" x2="439" y2="40"/>
<line class="grid" x1="467" y1="236" x2="467" y2="40"/>
<line class="grid" x1="495" y1="236" x2="495" y2="40"/>
<line class="grid" x1="523" y1="236" x2="523" y2="40"/>
<line class="grid" x1="355" y1="236" x2="523" y2="236"/>
<line class="grid" x1="355" y1="208" x2="523" y2="208"/>
<line class="grid" x1="355" y1="180" x2="523" y2="180"/>
<line class="grid" x1="355" y1="152" x2="523" y2="152"/>
<line class="grid" x1="355" y1="124" x2="523" y2="124"/>
<line class="grid" x1="355" y1="96" x2="523" y2="96"/>
<line class="grid" x1="355" y1="68" x2="523" y2="68"/>
<line class="grid" x1="355" y1="40" x2="523" y2="40"/>
<line class="ax" x1="355" y1="236" x2="531.4" y2="236"/>
<line class="ax" x1="355" y1="236" x2="355" y2="31.6"/>
<text class="ts tc" x="383" y="250">1</text>
<text class="ts tc" x="411" y="250">2</text>
<text class="ts tc" x="439" y="250">3</text>
<text class="ts tc" x="467" y="250">4</text>
<text class="ts tc" x="495" y="250">5</text>
<text class="ts tc" x="523" y="250">6</text>
<text class="ts tc" x="345" y="212">1</text>
<text class="ts tc" x="345" y="184">2</text>
<text class="ts tc" x="345" y="156">3</text>
<text class="ts tc" x="345" y="128">4</text>
<text class="ts tc" x="345" y="100">5</text>
<text class="ts tc" x="345" y="72">6</text>
<text class="ts tc" x="345" y="44">7</text>
<path class="c2 thick dash" d="M383,180 L467,180 L467,68"/>
<line class="c3 thick" x1="467" y1="180" x2="467" y2="68"/>
<line class="c1 thick" x1="383" y1="180" x2="467" y2="68"/>
<circle class="f1" cx="383" cy="180" r="4.5"/>
<circle class="f1" cx="467" cy="68" r="4.5"/>
<text class="t" x="369" y="202">x = (1, 2)</text>
<text class="t" x="437" y="58">y = (4, 6)</text>
<text class="ts tc" x="425" y="174">Δ₁ = 3</text>
<text class="ts" x="471.2" y="128">Δ₂ = 4</text>
<text class="t" x="483.8" y="163.2">L2 = 5</text>
<text class="t" x="483.8" y="179.2">L1 = 3 + 4 = 7</text>
<text class="t" x="483.8" y="195.2">L∞ = max = 4</text>
<text class="tb tc" x="450" y="22">Ba khoảng cách giữa x và y</text>
</svg>
<figcaption>Hình 1. Bên trái: mọi điểm cách gốc tọa độ 1, theo ba chuẩn: hình thoi với L1, hình tròn với L2, hình vuông với L∞. Bên phải: từ x đến y, đường thẳng (xanh dương) có độ dài L2 bằng 5, đường đi theo các dãy phố (cam, nét đứt) có độ dài L1 bằng 7, còn L∞ chỉ giữ lại cạnh dài nhất (xanh lá), bằng 4.</figcaption>
</figure>

## Các thước đo liên hệ với nhau thế nào {#how-the-measures-relate}

**Khoảng cách Euclid và cosine.** Với hai vector $$u$$ và $$v$$ có độ dài 1, ta tính được đại lượng này từ đại lượng kia:

$$
\lVert u - v \rVert^2 = 2 - 2\cos(u, v),
$$

vì $$\lVert u - v \rVert^2 = \lVert u \rVert^2 + \lVert v \rVert^2 - 2\,u^\top v$$, cả hai bình phương độ dài đều bằng 1, và tích vô hướng của hai vector đơn vị chính là cosine ([[Dot Product and Norms]]). Cosine càng lớn thì khoảng cách càng nhỏ. Vì vậy, nếu trước hết bạn đưa mọi vector về độ dài 1, khoảng cách Euclid và cosine xếp hạng các láng giềng theo cùng một thứ tự.

**Khoảng cách Mahalanobis** là khoảng cách Euclid sau khi dữ liệu đã được đổi thang đo. Hãy bắt đầu với các đặc trưng không tương quan, nghĩa là một đặc trưng có giá trị cao không cho biết đặc trưng kia có cao hay không. Khi đó mỗi chênh lệch được chia cho độ lệch chuẩn của đặc trưng đó, tức khoảng cách điển hình của nó tới trung bình. Giả sử chiều cao có độ lệch chuẩn 10 cm và thu nhập có độ lệch chuẩn 5 nghìn euro, và hai người chênh nhau 20 cm và 1 nghìn euro. Các chênh lệch đó bằng $$20 / 10 = 2$$ và $$1 / 5 = 0.2$$ lần độ lệch chuẩn, nên khoảng cách Mahalanobis là $$\sqrt{2^2 + 0.2^2} \approx 2.01$$.

Nếu các đặc trưng tương quan với nhau, như chiều cao và cân nặng, đám mây các điểm dữ liệu sẽ thuôn dài và nghiêng. Khi đó khoảng cách Mahalanobis còn khử cả tương quan, để đám mây trở nên tròn trước khi đo. Bước này gọi là **làm trắng** (whitening). Công thức của nó nằm trong **ma trận hiệp phương sai** (covariance matrix) $$\Sigma$$, một bảng ghi mỗi đặc trưng biến thiên bao nhiêu và mỗi cặp đặc trưng cùng biến thiên bao nhiêu. Làm trắng nhân dữ liệu với $$\Sigma^{-1/2}$$ để khử sự biến thiên này; nhân với một ma trận nghĩa là gì sẽ là chủ đề của bài [[Matrices]]. Nếu mọi đặc trưng đã có độ lệch chuẩn 1 và không tương quan, $$\Sigma$$ là ma trận đơn vị $$I$$, không có gì phải đổi thang, và Mahalanobis chính là khoảng cách Euclid thông thường.

<figure class="nb-fig">
<div class="nb-widget" data-widget="knn" data-config='{"k":3,"metric":"euclidean","query":[-0.25,0]}'></div>
<figcaption>Hình 2. Cùng dữ liệu, cùng điểm truy vấn, ba câu trả lời. Mỗi điểm màu thuộc một trong ba lớp: cam, xanh lá hoặc xanh dương. Lớp của điểm truy vấn được đoán bằng phiếu bầu của k = 3 điểm gần nó nhất. Với khoảng cách Euclid, ba điểm gần nhất (bên trong đường tròn nét đứt) bỏ phiếu cho màu cam, 2 chọi 1. Chuyển sang Manhattan: đường tròn thành hình thoi, các láng giềng thay đổi và kết quả nghiêng về màu xanh lá. Chuyển sang cosine: chỉ hướng tính từ gốc tọa độ là quan trọng, nên ba điểm gần nhất là các điểm xanh dương có hướng gần nhất với hướng của điểm truy vấn, dù chúng nằm xa đến đâu. Hãy kéo điểm truy vấn đi khắp nơi, và bật vùng quyết định (decision region), tức tô màu mỗi chỗ trên mặt phẳng theo lớp mà nó sẽ nhận.</figcaption>
</figure>

## Ảnh hưởng của thang đo và số chiều {#the-effect-of-scale-and-dimension}

Có hai lưu ý áp dụng cho gần như mọi thước đo ở trên.

**Thang đo.** Chuẩn của hiệu cộng mọi đặc trưng lại, nên đặc trưng có những con số lớn sẽ quyết định kết quả. Thu nhập 30,000 và 31,000 chênh nhau 1,000, còn tuổi 20 và 60 chỉ chênh nhau 40. Trước hết hãy đưa các đặc trưng về thang đo tương đương nhau, thường bằng cách **chuẩn hóa** (standardizing): trừ đi trung bình của mỗi đặc trưng rồi chia cho độ lệch chuẩn của nó ([[Euclidean Distance]] có một ví dụ). Khoảng cách Mahalanobis tự làm việc đổi thang này.

**Số chiều.** Với các điểm ngẫu nhiên có rất nhiều thành phần, mọi khoảng cách trở nên na ná nhau, nên việc là điểm "gần nhất" ít ý nghĩa hơn. Dữ liệu thật ít bị ảnh hưởng hơn khi các đặc trưng phụ thuộc lẫn nhau, vì khi đó các điểm biến thiên theo số hướng ít hơn nhiều so với số thành phần của chúng. [[Euclidean Distance]] cho thấy điều này bằng con số.

Hình 3 cho thấy ảnh hưởng của thang đo, và các thước đo bất đồng với nhau bao nhiêu, trên hai tập dữ liệu thật cỡ nhỏ.

<figure class="nb-fig">
<img src="/assets/img/notebook/distance-measures-wine-penguins.png" alt="Ba ô hình. a: các cột nhóm thể hiện accuracy của phân loại 5 láng giềng gần nhất trên dữ liệu rượu vang với khoảng cách L1, L2, L vô cùng và cosine; trên đơn vị gốc, accuracy lần lượt là 76, 70, 69 và 84 phần trăm, sau khi chuẩn hóa là 97, 97, 92 và 96 phần trăm. b: biểu đồ điểm chiều dài vây đã chuẩn hóa theo khối lượng cơ thể của chim cánh cụt Gentoo, một đám mây thuôn dài nghiêng lên; các đường tròn nét đứt màu xám đánh dấu khoảng cách Euclid 1, 2 và 3 từ tâm, các elip nghiêng màu cam đánh dấu khoảng cách Mahalanobis 1, 2 và 3; một vòng tròn đen đánh dấu điểm xa nhất theo khoảng cách Euclid, ở đầu trục dài của đám mây, và một hình vuông cam đánh dấu một điểm khác xa nhất theo khoảng cách Mahalanobis, nằm lệch sang một bên đám mây. c: một bảng 4 x 4 cho biết hai khoảng cách chọn cùng một chai rượu gần nhất với tần suất bao nhiêu: L1 và L vô cùng đồng ý với 37 phần trăm số chai, L2 và cosine với 77 phần trăm." loading="lazy">
<figcaption>Hình 3. Khoảng cách trên dữ liệu thật. (a) Đoán loại của 178 chai rượu vang từ 5 láng giềng gần nhất: chuẩn hóa từng đặc trưng nâng tỉ lệ đoán đúng từ 69–84% lên 92–97%, còn sau đó việc chọn khoảng cách nào trong bốn khoảng cách ít quan trọng hơn nhiều. (b) Con chim cánh cụt nào khác thường? Khoảng cách Euclid chọn con to nhất; khoảng cách Mahalanobis chọn một con nặng so với chiều dài vây của nó. (c) Hai khoảng cách chọn cùng một chai vang gần nhất thường xuyên đến đâu: từ 37% đến 77% số lần. <a href="#figure-3-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: (a, c) Wine recognition data, Forina et al., UCI Machine Learning Repository, CC BY 4.0 (bản đi kèm scikit-learn); (b) Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Khoảng cách trong các phương pháp học máy {#distances-inside-ml-methods}

- [[k-Nearest Neighbors]] dự đoán dựa trên các điểm huấn luyện gần nhất, như trong Hình 2; đổi khoảng cách thì các láng giềng cũng đổi.
- [[k-Means Clustering]] chia các điểm thành nhóm. Mỗi nhóm có một tâm, và mỗi điểm vào nhóm có tâm gần nó nhất theo bình phương khoảng cách Euclid.
- [[Embeddings]], tức những vector đại diện cho ý nghĩa của từ, câu hoặc ảnh, thường được so sánh bằng [[Cosine Similarity]], chẳng hạn để tìm các văn bản cùng chủ đề.
- [[Attention]] so sánh một vector query với các vector key bằng tích vô hướng, chia cho $$\sqrt{d}$$ như đã giải thích trong [[Dot Product and Norms]].
- [[Support Vector Machines]], một phương pháp tách các lớp, có thể dùng độ tương đồng $$\exp(-\gamma \lVert x - y \rVert^2)$$, gọi là kernel RBF. Ở đây $$\exp(z)$$ nghĩa là $$e^z$$, với $$e \approx 2.718$$. Độ tương đồng này bằng 1 khi $$x = y$$ và giảm dần về 0 khi khoảng cách Euclid tăng; số dương $$\gamma$$ quyết định nó giảm nhanh đến đâu.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với $$x = (1, 0, 5)$$ và $$y = (3, 3, 4)$$, hãy tính khoảng cách Manhattan, Euclid và Chebyshev.</summary>

Hiệu hai vector là $$(-2, -3, 1)$$. Manhattan: $$2 + 3 + 1 = 6$$. Euclid: $$\sqrt{4 + 9 + 1} = \sqrt{14} \approx 3.74$$. Chebyshev: $$\max(2, 3, 1) = 3$$. Thứ tự vẫn giống như với mọi vector: $$L_\infty \le L_2 \le L_1$$, ở đây là $$3 \le 3.74 \le 6$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Khoảng cách cosine $$1 - \cos(x, y)$$ có phải là một metric không? Hãy thử với $$x = (1, 0)$$, $$y = (1, 1)/\sqrt2$$ và $$z = (0, 1)$$.</summary>

Không. Ba vector đều dài 1, nên cosine chính là tích vô hướng của chúng: 0 với $$x$$ và $$z$$, và $$1/\sqrt2 \approx 0.707$$ với hai cặp còn lại. Vậy $$d(x, z) = 1 - 0 = 1$$, nhưng $$d(x, y) = d(y, z) = 1 - 0.707 = 0.293$$. Đi vòng qua $$y$$ chỉ tốn $$0.293 + 0.293 = 0.586 < 1$$, vi phạm bất đẳng thức tam giác. Còn bản thân góc, $$\arccos(\cos(x, y))$$, thì là một metric giữa các hướng. Ở đây đi thẳng và đi vòng bằng nhau: $$90° = 45° + 45°$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Hai đặc trưng có phương sai 4 và 1 và không tương quan, nên $$\Sigma = \mathrm{diag}(4, 1)$$, tức bảng có 4 và 1 trên đường chéo và 0 ở các ô còn lại. Với $$x - y = (2, 1)$$, hãy so sánh khoảng cách Euclid và khoảng cách Mahalanobis.</summary>

Euclid: $$\sqrt{4 + 1} = \sqrt5 \approx 2.24$$. Với Mahalanobis, độ lệch chuẩn là căn bậc hai của phương sai, $$\sqrt4 = 2$$ và $$\sqrt1 = 1$$. Vì vậy các chênh lệch 2 và 1 bằng 1 và 1 lần độ lệch chuẩn, và ta được $$\sqrt{2^2/4 + 1^2/1} = \sqrt2 \approx 1.41$$. Chênh lệch 2 ở đặc trưng thứ nhất chỉ tính bằng 1, vì đặc trưng đó biến thiên nhiều hơn.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Tấn công đối kháng (adversarial attack) thay đổi nhẹ một bức ảnh để mô hình phân loại sai. Giả sử giá trị pixel nằm giữa 0 và 1, và cuộc tấn công được phép thay đổi mọi pixel, nhưng không pixel nào quá $$8/255$$. Khoảng cách nào mô tả giới hạn này, và vì sao?</summary>

Chebyshev ($$L_\infty$$). Gọi $$x$$ là bức ảnh, $$x'$$ là ảnh đã thay đổi và $$\epsilon = 8/255$$ là giới hạn. Khoảng cách Chebyshev chỉ giữ lại chênh lệch lớn nhất, nên "không pixel nào thay đổi quá $$\epsilon$$" đúng là $$\lVert x' - x \rVert_\infty \le \epsilon$$. Khi đó mọi pixel đều có thể thay đổi trọn $$\epsilon$$ cùng lúc. Với $$L_1$$ hoặc $$L_2$$ và cùng $$\epsilon$$ thì không được phép, vì các chuẩn này cộng thay đổi của mọi pixel lại.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trên dữ liệu rượu vang, đổi từ L2 sang khoảng cách cosine trên đặc trưng gốc làm accuracy của phiếu bầu 5 láng giềng gần nhất tăng từ 70% lên 84%, nhưng chuẩn hóa đặc trưng thì đưa cả bốn khoảng cách lên trên 90%. Bài học là gì?</summary>

Thang đo của các đặc trưng quan trọng hơn việc chọn giữa các khoảng cách này. Với đơn vị gốc, một đặc trưng, lượng axit amin proline, có giá trị cỡ hàng trăm còn phần lớn các đặc trưng khác nhỏ hơn nhiều, nên nó quyết định mọi chuẩn của hiệu. Hãy chuẩn hóa trước, rồi mới chọn thước đo (xem [Ảnh hưởng của thang đo và số chiều](#the-effect-of-scale-and-dimension)).

</details>

## Tìm hiểu thêm {#learn-more}

- [Mathematics for Machine Learning](https://mml-book.github.io/), chương 3 "Analytic Geometry": chuẩn, tích trong, độ dài và khoảng cách, góc.
- [CS231n notes: Image Classification](https://cs231n.github.io/classification/): so sánh khoảng cách L1 và L2 cho bộ phân loại láng giềng gần nhất, có hình minh họa.
- [An Introduction to Statistical Learning](https://www.statlearning.com/), chương 12 "Unsupervised Learning": phần bàn về các thước đo độ khác biệt trong phân cụm (Euclid so với dựa trên tương quan).

<div class="nb-fignote" id="figure-3-numbers" markdown="1">

**Hình 3: toàn bộ số đo.** Khoảng cách trên dữ liệu thật. (a) Phân loại 178 chai rượu vang theo 3 giống nho (cultivar) dùng để làm ra chúng, bằng phiếu bầu của 5 chai khác gần nhất (lần lượt để riêng từng chai ra và đoán nó từ các chai còn lại). Ở đơn vị gốc, một phép đo, proline (giá trị cỡ hàng trăm), lấn át mười hai phép đo còn lại, và accuracy nằm giữa 69% và 84%. Sau khi chuẩn hóa từng đặc trưng, accuracy tăng lên 92–97%. Thang đo quan trọng hơn việc chọn giữa bốn khoảng cách này.

(b) Chiều dài vây và khối lượng cơ thể của 123 con chim cánh cụt Gentoo có tương quan với nhau: hệ số tương quan là 0.70, trên thang mà 0 là không có quan hệ tuyến tính và 1 là quan hệ hoàn hảo. Khoảng cách Euclid vẽ các đường tròn quanh tâm và xếp con chim cánh cụt to ở đầu đám mây (230 mm, 6.05 kg) là bất thường nhất. Khoảng cách Mahalanobis vẽ các elip bám theo đám mây: theo thước đo này, cùng con chim đó chỉ bất thường thứ 13, vì vây dài và khối lượng lớn thường đi cùng nhau. Con bất thường nhất là một con nặng nhưng vây trung bình (221 mm, 6.3 kg), bất thường vì sự kết hợp các giá trị chứ không phải vì kích thước.

(c) Ngay cả sau khi chuẩn hóa, các khoảng cách vẫn thường bất đồng về việc chai rượu nào gần nhất. L2 và cosine chọn cùng một chai trong 77% trường hợp, L1 và L∞ chỉ 37%.

</div>
