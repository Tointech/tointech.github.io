---
title: Distance Measures
subtitle: "Các thước đo khoảng cách"
updated: 2027-01-01
order: 3
tags: [foundations, geometry]
---

> **Vì sao quan trọng?** Tìm kiếm láng giềng gần nhất (nearest-neighbour search), phân cụm (clustering), truy xuất (retrieval) bằng embedding và contrastive learning đều cần xác định những điểm nào là "gần nhau". Câu trả lời phụ thuộc vào khoảng cách bạn chọn, nên với những thước đo khác nhau, cùng một dữ liệu có thể cho ra láng giềng gần nhất, cụm và kết quả tìm kiếm khác nhau.

**Cần biết trước:** [[Vectors]] · [[Dot Product and Norms]] · [[Gaussian Distribution]]<br>**Đọc tiếp:** [[Cosine Similarity]] · [[Euclidean Distance]] · [[k-Nearest Neighbors]] · [[k-Means Clustering]]
{: .nb-path}

Đây là một bài mục lục: các bài dùng đến thước đo khoảng cách được liệt kê bên dưới nó.

## Gần hay xa tùy vào cách bạn đo {#closeness-depends-on-what-you-measure}

Hỏi "quán cà phê cách bao xa?", bạn sẽ nhận được những câu trả lời khác nhau: đi bộ theo các dãy phố bàn cờ (Manhattan), đo theo đường chim bay (Euclid), hay "nó cùng hướng với nhà ga" (cosine). Không câu nào sai; mỗi câu đo một khái niệm "gần" khác nhau. Trong học máy, nên chọn thước đo nào là tùy vào ý nghĩa của các đặc trưng: nếu độ lớn có ý nghĩa, hãy dùng chuẩn của hiệu; nếu chỉ hướng có ý nghĩa, hãy dùng góc.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/distance-measures.svg" alt="" width="120" height="84">
<div markdown="1">

**Cách nhà một kilômét.** Hãy đánh dấu mọi điểm cách nhà bạn đúng một kilômét. Nếu bay được, bạn có một hình tròn. Nếu chỉ được đi dọc theo các con phố ô vuông, bạn có hình gì?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="lp-ball" data-config='{"v":[3,4]}'></div>
<figcaption>Bấm nút để chạy. Đường cong màu cam gồm mọi điểm cách tâm xa bằng đầu mũi tên v = (3, 4). Đo theo đường phố (p = 1), nó là hình thoi và v cách tâm 7. Đo bằng thước thẳng (p = 2), nó là hình tròn và v cách tâm 5. Khi chỉ tính cạnh dài nhất (p = ∞), nó là hình vuông và v cách tâm 4.</figcaption>
</figure>

Bạn thấy gì?

- **Điểm đó không hề di chuyển.** Chỉ cái thước thay đổi, và "khoảng cách" đi từ 7 xuống 5 rồi xuống 4.
- **Mỗi cái thước có "hình tròn" riêng:** một hình thoi, một hình tròn, một hình vuông.
- **Vì vậy điểm "gần nhất" cũng có thể đổi.** Hai điểm có thể đổi thứ hạng khi bạn đổi thước.

## Điều kiện để một khoảng cách là metric {#what-makes-a-distance-a-metric}

Không phải điểm số nào cũng là khoảng cách. Một khoảng cách phải chỉ bằng 0 giữa một điểm và chính nó, hai chiều như nhau, và đi vòng không bao giờ ngắn hơn.

Một **khoảng cách** (metric) $$d(x, y)$$ phải thỏa mãn, với mọi $$x, y, z$$:

1. $$d(x, y) \ge 0$$, và $$d(x, y) = 0$$ khi và chỉ khi $$x = y$$;
2. tính đối xứng, $$d(x, y) = d(y, x)$$;
3. bất đẳng thức tam giác, $$d(x, z) \le d(x, y) + d(y, z)$$.

Một **độ tương đồng** (similarity) $$s(x, y)$$ thì ngược lại: càng lớn nghĩa là càng gần. Hầu hết các khoảng cách giữa vector đều đến từ một [[Dot Product and Norms|chuẩn]] của hiệu, $$d(x, y) = \lVert x - y \rVert$$; họ khoảng cách Minkowski có dạng

$$
\lVert x - y \rVert_p = \Big(\sum_{i=1}^d \lvert x_i - y_i \rvert^p\Big)^{1/p}, \qquad p = 1 \text{ (Manhattan)},\ 2 \text{ (Euclidean)},\ \infty \text{ (max)}.
$$

## Danh mục các thước đo {#a-catalogue-of-measures}

| Thước đo | Công thức | Là metric? | Dùng khi |
|---|---|---|---|
| [[Euclidean Distance]] (L2) | $$\sqrt{\sum_i (x_i - y_i)^2}$$ | có | các đặc trưng cùng thang đo và đã được chuẩn hóa; hình học có ý nghĩa (k-means, kNN) |
| Manhattan (L1) | $$\sum_i \lvert x_i - y_i \rvert$$ | có | bạn muốn kết quả ít bị chi phối bởi một tọa độ chênh lệch lớn; dữ liệu thưa hoặc dạng lưới |
| Chebyshev (L∞) | $$\max_i \lvert x_i - y_i \rvert$$ | có | chỉ tọa độ chênh lệch nhiều nhất là quan trọng (dung sai, nhiễu đối kháng) |
| [[Cosine Similarity]] | $$\frac{x^\top y}{\lVert x \rVert \lVert y \rVert}$$ | không (là độ tương đồng; $$1 - \cos$$ không phải metric) | độ dài là nhiễu còn hướng mang ý nghĩa: văn bản, embedding |
| Tích vô hướng | $$x^\top y$$ | không | độ dài cần được tính đến (độ phổ biến, độ tự tin); điểm attention, hệ thống gợi ý (recommender system) |
| Mahalanobis | $$\sqrt{(x - y)^\top \Sigma^{-1} (x - y)}$$ | có ($$\Sigma$$ xác định dương) | các đặc trưng tương quan với nhau hoặc khác thang đo; phát hiện điểm ngoại lai (outlier) khi dữ liệu theo [[Gaussian Distribution]] |
| Hamming | số vị trí mà $$x_i \ne y_i$$ | có | mã nhị phân, chuỗi cùng độ dài, giá trị băm (hash) |

## Ba khoảng cách giữa hai điểm {#three-distances-between-two-points}

Lấy $$x = (1, 2)$$ và $$y = (4, 6)$$, khi đó hiệu là $$(3, 4)$$ (Hình 1, bên phải).

- Euclid: $$\sqrt{3^2 + 4^2} = 5$$.
- Manhattan: $$3 + 4 = 7$$.
- Chebyshev: $$\max(3, 4) = 4$$.
- Cosine: $$x^\top y = 4 + 12 = 16$$, $$\lVert x \rVert = \sqrt{5}$$, $$\lVert y \rVert = \sqrt{52}$$, nên $$\cos = 16 / \sqrt{260} = 0.992$$: gần như cùng hướng, dù hai điểm cách nhau 5 đơn vị.

Tổng quát, $$\lVert v \rVert_\infty \le \lVert v \rVert_2 \le \lVert v \rVert_1$$, ở đây là $$4 \le 5 \le 7$$.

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
<figcaption>Hình 1. Bên trái: "đường tròn đơn vị" phụ thuộc vào chuẩn: hình thoi với L1, hình tròn với L2, hình vuông với L∞. Bên phải: từ x đến y, đường thẳng (xanh dương) có độ dài L2 bằng 5, đường đi theo các dãy phố (cam, nét đứt) có độ dài L1 bằng 7, còn L∞ chỉ giữ lại cạnh dài nhất (xanh lá), bằng 4.</figcaption>
</figure>

## Các thước đo liên hệ với nhau thế nào {#how-the-measures-relate}

Với các vector có độ dài đơn vị, bình phương khoảng cách Euclid và độ tương đồng cosine mang cùng một thông tin,

$$
\lVert u - v \rVert^2 = 2 - 2\cos(u, v),
$$

nên chuẩn hóa các embedding rồi dùng L2 sẽ cho cùng thứ hạng láng giềng như cosine.

Khoảng cách Mahalanobis là khoảng cách Euclid sau khi dữ liệu đã được đổi thang đo. Hãy bắt đầu với các đặc trưng không tương quan. Khi đó nó chia mỗi chênh lệch cho độ lệch chuẩn của đặc trưng đó. Giả sử chiều cao dao động khoảng 10 cm và thu nhập khoảng 5 nghìn euro, và hai người chênh nhau 20 cm và 1 nghìn euro. Các chênh lệch đó bằng 2 và 0.2 lần độ lệch chuẩn, nên khoảng cách là $$\sqrt{2^2 + 0.2^2} \approx 2.01$$.

Nếu các đặc trưng tương quan với nhau, nó còn khử cả tương quan, để đám mây dữ liệu trở nên tròn trước khi đo. Bước này gọi là **làm trắng** (whitening), và nó nhân dữ liệu với $$\Sigma^{-1/2}$$, trong đó $$\Sigma$$ là ma trận hiệp phương sai. Khi $$\Sigma = I$$ thì không có gì phải đổi thang, và Mahalanobis chính là khoảng cách Euclid thông thường.

<figure class="nb-fig">
<div class="nb-widget" data-widget="knn" data-config='{"k":3,"metric":"euclidean","query":[-0.25,0]}'></div>
<figcaption>Hình 2. Cùng dữ liệu, cùng điểm truy vấn, ba câu trả lời. Với k = 3, các láng giềng theo Euclid (bên trong đường tròn nét đứt) bỏ phiếu cho màu cam, 2 chọi 1; chuyển khoảng cách sang Manhattan thì vùng láng giềng trở thành hình thoi, các láng giềng thay đổi và kết quả nghiêng về màu xanh lá; chuyển sang cosine thì chỉ hướng tính từ gốc tọa độ là quan trọng, nên ba điểm gần nhất là các điểm xanh dương có hướng gần nhất với hướng của điểm truy vấn, dù chúng nằm xa đến đâu. Hãy kéo điểm truy vấn đi khắp nơi, và bật hiển thị vùng quyết định (decision region) để thấy mỗi thước đo chia mặt phẳng theo một cách khác.</figcaption>
</figure>

## Ảnh hưởng của thang đo và số chiều {#the-effect-of-scale-and-dimension}

Có hai lưu ý áp dụng cho gần như mọi thước đo. Các đặc trưng phải có thang đo tương đương nhau thì chuẩn của hiệu mới có ý nghĩa (hãy chuẩn hóa trước; xem [[Euclidean Distance]]). Khoảng cách Mahalanobis là ngoại lệ: $$\Sigma^{-1}$$ trong công thức đã lo việc chỉnh thang đo. Và trong không gian rất nhiều chiều, mọi khoảng cách giữa các điểm ngẫu nhiên đều trở nên na ná nhau, nên khái niệm "gần nhất" mang ít thông tin hơn; dữ liệu thật ít bị ảnh hưởng hơn khi chúng thật sự chỉ biến thiên theo vài hướng.

Hình 3 dùng hai tập dữ liệu thật cỡ nhỏ để đo cụ thể lưu ý thứ nhất và bảng danh mục ở trên.

<figure class="nb-fig">
<img src="/assets/img/notebook/distance-measures-wine-penguins.png" alt="Ba ô hình. a: các cột nhóm thể hiện accuracy của phân loại 5 láng giềng gần nhất trên dữ liệu rượu vang với khoảng cách L1, L2, L vô cùng và cosine; trên đơn vị gốc, accuracy lần lượt là 76, 70, 69 và 84 phần trăm, sau khi chuẩn hóa là 97, 97, 92 và 96 phần trăm. b: biểu đồ điểm chiều dài vây đã chuẩn hóa theo khối lượng cơ thể của chim cánh cụt Gentoo, một đám mây thuôn dài nghiêng lên; các đường tròn nét đứt màu xám đánh dấu khoảng cách Euclid 1, 2 và 3 từ tâm, các elip nghiêng màu cam đánh dấu khoảng cách Mahalanobis 1, 2 và 3; một vòng tròn đen đánh dấu điểm xa nhất theo khoảng cách Euclid, ở đầu trục dài của đám mây, và một hình vuông cam đánh dấu một điểm khác xa nhất theo khoảng cách Mahalanobis, nằm lệch sang một bên đám mây. c: một bảng 4 x 4 cho biết hai khoảng cách chọn cùng một chai rượu gần nhất với tần suất bao nhiêu: L1 và L vô cùng đồng ý với 37 phần trăm số chai, L2 và cosine với 77 phần trăm." loading="lazy">
<figcaption>Hình 3. Khoảng cách trên dữ liệu thật. (a) Phân loại 178 loại rượu vang: đưa các đặc trưng về cùng thang đo giúp ích nhiều hơn hẳn việc chọn một trong bốn khoảng cách này. (b) Con chim cánh cụt nào khác thường? Khoảng cách Euclid chọn con to; khoảng cách Mahalanobis chọn con có tổ hợp số đo khác thường. (c) Các khoảng cách thường không thống nhất chai vang nào gần nhất. <a href="#figure-3-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: (a, c) Wine recognition data, Forina et al., UCI Machine Learning Repository, CC BY 4.0 (bản đi kèm scikit-learn); (b) Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Khoảng cách trong các phương pháp học máy {#distances-inside-ml-methods}

- [[k-Nearest Neighbors]] dự đoán dựa trên các điểm huấn luyện gần nhất; đổi khoảng cách thì các láng giềng cũng đổi.
- [[k-Means Clustering]] gán mỗi điểm vào tâm cụm gần nhất theo bình phương khoảng cách Euclid.
- [[Embeddings]] được so sánh bằng [[Cosine Similarity]] cho truy xuất và tìm kiếm ngữ nghĩa.
- [[Attention]] chấm điểm query với các key bằng tích vô hướng (có chia tỉ lệ).
- [[Support Vector Machines]] với kernel RBF dùng $$\exp(-\gamma \lVert x - y \rVert^2)$$, một độ tương đồng xây dựng từ khoảng cách Euclid.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với $$x = (1, 0, 5)$$ và $$y = (3, 3, 4)$$, hãy tính khoảng cách Manhattan, Euclid và Chebyshev.</summary>

Hiệu hai vector là $$(-2, -3, 1)$$. Manhattan: $$2 + 3 + 1 = 6$$. Euclid: $$\sqrt{4 + 9 + 1} = \sqrt{14} \approx 3.74$$. Chebyshev: $$\max(2, 3, 1) = 3$$. Như mọi khi, $$L_\infty \le L_2 \le L_1$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Khoảng cách cosine $$1 - \cos(x, y)$$ có phải là một metric không? Hãy thử với $$x = (1, 0)$$, $$y = (1, 1)/\sqrt2$$ và $$z = (0, 1)$$.</summary>

Không. $$d(x, z) = 1 - 0 = 1$$, nhưng $$d(x, y) = d(y, z) = 1 - 0.707 = 0.293$$, và $$0.293 + 0.293 = 0.586 < 1$$: bất đẳng thức tam giác bị vi phạm. Còn góc $$\arccos(\cos(x, y))$$ thì là một metric (ở đây $$90° = 45° + 45°$$).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Hai đặc trưng có phương sai 4 và 1 và không tương quan, nên $$\Sigma = \mathrm{diag}(4, 1)$$. Với $$x - y = (2, 1)$$, hãy so sánh khoảng cách Euclid và khoảng cách Mahalanobis.</summary>

Euclid: $$\sqrt{4 + 1} = \sqrt5 \approx 2.24$$. Mahalanobis: $$\sqrt{2^2/4 + 1^2/1} = \sqrt2 \approx 1.41$$. Mỗi chênh lệch được đo bằng số độ lệch chuẩn của chính đặc trưng đó, nên chênh 2 ở đặc trưng có phương sai lớn chỉ tính bằng 1.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một cuộc tấn công đối kháng (adversarial attack) lên ảnh được phép thay đổi mọi pixel, nhưng không pixel nào quá $$8/255$$. Khoảng cách nào mô tả giới hạn này, và vì sao?</summary>

Chebyshev ($$L_\infty$$): nó chỉ giữ lại chênh lệch lớn nhất giữa các tọa độ, nên "không pixel nào thay đổi quá $$\epsilon$$" đúng là $$\lVert x' - x \rVert_\infty \le \epsilon$$. Với giới hạn này mọi pixel đều có thể thay đổi trọn $$\epsilon$$ cùng lúc, điều mà giới hạn $$L_2$$ hay $$L_1$$ với cùng $$\epsilon$$ không cho phép.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trên dữ liệu rượu vang, đổi từ L2 sang khoảng cách cosine trên đặc trưng gốc làm accuracy của 5-NN tăng từ 70% lên 84%, nhưng chuẩn hóa đặc trưng thì đưa cả bốn khoảng cách lên trên 90%. Bài học là gì?</summary>

Thang đo của các đặc trưng quan trọng hơn việc chọn giữa các khoảng cách này: với đơn vị gốc, một đặc trưng có giá trị lớn (proline) lấn át mọi chuẩn của hiệu. Hãy chuẩn hóa trước, rồi mới chọn thước đo (xem [Ảnh hưởng của thang đo và số chiều](#the-effect-of-scale-and-dimension)).

</details>

## Tìm hiểu thêm {#learn-more}

- [Mathematics for Machine Learning](https://mml-book.github.io/), chương 3 "Analytic Geometry": chuẩn, tích trong, độ dài và khoảng cách, góc.
- [CS231n notes: Image Classification](https://cs231n.github.io/classification/): so sánh khoảng cách L1 và L2 cho bộ phân loại láng giềng gần nhất, có hình minh họa.
- [An Introduction to Statistical Learning](https://www.statlearning.com/), chương 12 "Unsupervised Learning": phần bàn về các thước đo độ khác biệt trong phân cụm (Euclid so với dựa trên tương quan).

<div class="nb-fignote" id="figure-3-numbers" markdown="1">

**Hình 3: toàn bộ số đo.** Khoảng cách trên dữ liệu thật. (a) Phân loại 178 chai rượu vang vào 3 giống nho của chúng bằng cách lấy phiếu bầu của 5 chai khác gần nhất (lần lượt để riêng từng chai ra để kiểm tra). Ở đơn vị gốc, một phép đo, proline (giá trị cỡ hàng trăm), lấn át mười hai phép đo còn lại, và mọi khoảng cách đều cho kết quả kém. Sau khi chuẩn hóa từng đặc trưng, accuracy tăng lên 92–97%. Thang đo quan trọng hơn việc chọn giữa bốn khoảng cách này.

(b) Chiều dài vây và khối lượng cơ thể của 123 con chim cánh cụt Gentoo có tương quan (0.70). Khoảng cách Euclid vẽ các đường tròn quanh tâm và xếp con chim cánh cụt to ở đầu đám mây (230 mm, 6.05 kg) là bất thường nhất. Khoảng cách Mahalanobis vẽ các elip bám theo đám mây: theo thước đo này, cùng con chim đó chỉ đứng thứ 13, còn con bất thường nhất là một con nặng nhưng vây trung bình (221 mm, 6.3 kg), bất thường vì sự kết hợp các giá trị chứ không phải vì kích thước.

(c) Ngay cả sau khi chuẩn hóa, các khoảng cách vẫn thường bất đồng về việc chai rượu nào gần nhất. L2 và cosine chọn cùng một chai trong 77% trường hợp, L1 và L∞ chỉ 37%.

</div>
