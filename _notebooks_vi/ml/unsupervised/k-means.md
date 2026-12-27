---
title: k-Means Clustering
subtitle: "Phân cụm k-means"
updated: 2026-12-27
order: 1
tags: [unsupervised, clustering]
aliases: [k-Means]
parents: [Distance Measures]
---

> **Vì sao quan trọng?** k-means là cách quen thuộc nhất để chia nhóm các điểm không có nhãn: chọn $$k$$ tâm, gán mỗi điểm cho tâm gần nó nhất, dời mỗi tâm về trung bình của các điểm thuộc nó, rồi lặp lại. Nó cũng là nền tảng của vector quantization (lượng tử hóa vector), tức các codebook dùng để nén dữ liệu và để token hóa ảnh hoặc âm thanh.

**Cần biết trước:** [[Distance Measures]] · [[Euclidean Distance]] · [[Expectation and Variance]] · [[What Is Machine Learning]]<br>**Đọc tiếp:** [[Gaussian Mixture Models and EM]] · [[Principal Component Analysis]]
{: .nb-path}

## Chia nhóm các điểm khi không có nhãn {#grouping-points-without-labels}

Bạn có dữ liệu mua hàng của 10,000 khách hàng (mỗi khách là một điểm), hoặc embedding của một triệu bức ảnh, nhưng không có nhãn nào. Câu hỏi đầu tiên là: các điểm này có tự tụ lại thành từng nhóm không? **k-means** trả lời bằng $$k$$ nhóm, mỗi nhóm được tóm tắt bằng một **tâm** (centre) duy nhất, chính là trung bình của nhóm. Mỗi điểm thuộc về nhóm có tâm gần nó nhất.

Ký hiệu dữ liệu là $$x_1, \dots, x_n \in \mathbb{R}^d$$, các tâm là $$\mu_1, \dots, \mu_k$$, và phép gán của điểm $$i$$ là $$c(i) \in \{1, \dots, k\}$$. k-means cực tiểu hóa tổng bình phương [[Euclidean Distance|khoảng cách Euclid]] từ mỗi điểm tới tâm của nó:

$$
J(c, \mu) = \sum_{i=1}^{n} \lVert x_i - \mu_{c(i)} \rVert^2 .
$$

$$J$$ còn được gọi là tổng bình phương trong cụm (within-cluster sum of squares) hay **độ méo** (distortion). Hãy hiểu nó như một chi phí nén: nếu thay mỗi điểm bằng tâm của nó, $$J$$ là tổng bình phương sai số của phép tái tạo đó. Góc nhìn này sẽ quay lại ở phần sau, trong vector quantization và khi so sánh với [[Principal Component Analysis]].

## Thuật toán Lloyd {#lloyds-algorithm}

Cực tiểu hóa $$J$$ đồng thời theo cả phép gán lẫn các tâm là bài toán khó: tìm nghiệm tối ưu toàn cục nói chung là NP-khó. Nhưng cực tiểu hóa theo một bên khi giữ cố định bên kia thì lại dễ, nên ta luân phiên giữa hai bên. **Thuật toán Lloyd**:

1. **Khởi tạo** $$k$$ tâm (ví dụ chọn ngẫu nhiên $$k$$ điểm dữ liệu).
2. **Bước gán**: gán mỗi điểm cho tâm gần nó nhất, $$c(i) = \arg\min_j \lVert x_i - \mu_j \rVert^2$$.
3. **Bước cập nhật**: dời mỗi tâm về trung bình của các điểm thuộc nó, $$\mu_j = \frac{1}{n_j} \sum_{i : c(i) = j} x_i$$, với $$n_j$$ là số điểm được gán cho $$j$$. Nếu không điểm nào chọn $$j$$ thì trung bình này không tồn tại; cách xử lý thường gặp, cũng là cách của scikit-learn, là dời tâm đó tới điểm nằm xa tâm của chính nó nhất.
4. Lặp lại bước 2 và 3 cho đến khi phép gán không thay đổi nữa.

<figure class="nb-fig">
<div class="nb-widget" data-widget="kmeans" data-config='{"k":4,"seed":1}'></div>
<figcaption>Hình 1. Thử xem: nhấn Bước để chạy một vòng lặp gán-rồi-cập-nhật của thuật toán Lloyd và quan sát các tâm di chuyển (vệt nét đứt), trong khi hàm mục tiêu J không bao giờ tăng; Chạy sẽ lặp cho đến khi phép gán không đổi nữa. Sau đó nhấn Khởi tạo ngẫu nhiên mới vài lần: có những lần khởi tạo đặt hai tâm vào cùng một đám điểm và hội tụ về một giá trị J tệ hơn hẳn, đó là một cực tiểu cục bộ. Khởi tạo bằng k-means++ giúp những lần khởi tạo như vậy hiếm hơn.</figcaption>
</figure>

Bước gán chia không gian thành các **ô Voronoi** (Voronoi cell): ô của tâm $$j$$ là tập hợp các điểm gần $$\mu_j$$ hơn mọi tâm khác. Biên giữa hai ô là siêu phẳng nằm chính giữa hai tâm và vuông góc với đoạn thẳng nối chúng, nên các cụm của k-means luôn là những đa diện lồi.

### Vì sao mỗi bước chỉ có thể làm giảm J {#why-each-step-can-only-lower-j}

**Bước gán.** Khi giữ cố định các tâm, $$J$$ là tổng của các số hạng độc lập, mỗi điểm một số hạng, và mỗi số hạng đạt nhỏ nhất khi chọn tâm gần nhất. Không số hạng nào tăng, nên $$J$$ cũng không tăng.

**Bước cập nhật.** Khi giữ cố định phép gán, mỗi tâm chỉ ảnh hưởng đến cụm của chính nó, và điểm có tổng bình phương khoảng cách tới các thành viên của cụm nhỏ nhất chính là trung bình của chúng. Vì vậy, dời tâm về đó không thể làm tăng $$J$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Chứng minh trung bình là tâm tốt nhất</summary>

Khi giữ cố định phép gán, $$J$$ tách thành các tổng riêng cho từng cụm, và tâm của mỗi cụm chỉ ảnh hưởng đến tổng của chính cụm đó. Với một cụm gồm các điểm $$x_1, \dots, x_m$$ có trung bình $$\bar x$$, cộng rồi trừ $$\bar x$$:

$$
\sum_{i=1}^m \lVert x_i - \mu \rVert^2 = \sum_{i=1}^m \lVert (x_i - \bar x) + (\bar x - \mu) \rVert^2
$$

$$
= \sum_{i=1}^m \lVert x_i - \bar x \rVert^2 + 2 (\bar x - \mu)^\top \sum_{i=1}^m (x_i - \bar x) + m \lVert \bar x - \mu \rVert^2
$$

$$
= \sum_{i=1}^m \lVert x_i - \bar x \rVert^2 + m \lVert \bar x - \mu \rVert^2 ,
$$

vì tổng các độ lệch so với trung bình bằng 0. Số hạng thứ nhất không phụ thuộc vào $$\mu$$, còn số hạng thứ hai đạt nhỏ nhất, bằng 0, khi $$\mu = \bar x$$. Vậy trung bình là tâm tốt nhất, và dời tâm về đó không thể làm $$J$$ tăng. (Đây cũng chính là đẳng thức đứng sau câu "trung bình cực tiểu hóa sai số bình phương" trong bài [[Expectation and Variance]]. Nếu dùng khoảng cách tuyệt đối thì tâm tốt nhất sẽ là trung vị, và ta có k-medians.)

</details>

**Sự hội tụ.** $$J$$ không bao giờ tăng, và chỉ có hữu hạn cách gán $$n$$ điểm vào $$k$$ cụm. Khi một phép gán lặp lại, thuật toán đã dừng. Vì vậy thuật toán Lloyd luôn kết thúc, thường sau vài chục vòng lặp. Nhưng thứ nó đạt được là một **cực tiểu cục bộ**: không bước đơn lẻ nào cải thiện được nữa, nhưng một điểm khởi đầu khác có thể dẫn đến một giá trị $$J$$ tốt hơn nhiều (Hình 1).

Mỗi vòng lặp tốn $$O(nkd)$$: khoảng cách từ mọi điểm tới mọi tâm. Với tập dữ liệu rất lớn, **mini-batch k-means** cập nhật các tâm từ những batch nhỏ chọn ngẫu nhiên, theo tinh thần của [[Stochastic Gradient Descent]].

## Một vòng lặp trên sáu điểm {#one-iteration-on-six-points}

Sáu điểm trên một đường thẳng, $$x = (1, 2, 4, 7, 8, 10)$$, $$k = 2$$, với các tâm ban đầu $$\mu = (1, 4)$$.

**Gán.** Điểm 2 cách $$\mu_1$$ một đơn vị và cách $$\mu_2$$ hai đơn vị, nên nó vào cụm 1. Điểm 4 trùng với $$\mu_2$$. Các điểm 7, 8, 10 đều gần 4 hơn gần 1. Các cụm: $$\{1, 2\}$$ và $$\{4, 7, 8, 10\}$$. Hàm mục tiêu với các tâm cũ là $$0 + 1 + 0 + 9 + 16 + 36 = 62$$.

**Cập nhật.** $$\mu_1 = (1 + 2)/2 = 1.5$$ và $$\mu_2 = (4 + 7 + 8 + 10)/4 = 7.25$$. Giờ $$J = 0.25 + 0.25 + 10.5625 + 0.0625 + 0.5625 + 7.5625 = 19.25$$.

**Vòng lặp thứ hai.** Điểm 4 giờ cách $$\mu_1$$ là 2.5 và cách $$\mu_2$$ là 3.25, nên nó chuyển sang cụm 1: $$\{1, 2, 4\}$$ và $$\{7, 8, 10\}$$. Với các tâm cũ, $$J = 14.94$$; sau khi cập nhật, $$\mu = (2.33, 8.33)$$ và $$J = 9.33$$. Bước gán thứ ba không thay đổi gì, nên thuật toán dừng. Dãy $$62 \to 19.25 \to 14.94 \to 9.33$$ giảm sau mỗi nửa bước, đúng như chứng minh ở trên.

## Khởi tạo: k-means++ {#initialization-k-means}

Vì kết quả phụ thuộc vào điểm xuất phát, cách khởi tạo rất quan trọng. Chọn ngẫu nhiên $$k$$ điểm dữ liệu thường đặt hai tâm vào cùng một cụm thật và không đặt tâm nào vào một cụm khác; thuật toán Lloyd không sửa được điều đó, vì một tâm chỉ dời về trung bình của những điểm vốn đã ở gần nó.

**k-means++** rải các tâm ban đầu ra xa nhau:

1. Chọn tâm đầu tiên ngẫu nhiên đều trong số các điểm dữ liệu.
2. Với mỗi điểm, tính $$D(x)$$, khoảng cách tới tâm gần nhất trong các tâm đã chọn.
3. Chọn tâm tiếp theo một cách ngẫu nhiên, với xác suất tỉ lệ với $$D(x)^2$$.
4. Lặp lại cho đến khi đủ $$k$$ tâm, rồi chạy thuật toán Lloyd.

Những điểm nằm xa mọi tâm hiện có, nhiều khả năng thuộc một cụm chưa có tâm, sẽ có xác suất được chọn cao hơn nhiều. Arthur và Vassilvitskii (2007) đã chứng minh rằng chỉ riêng cách khởi tạo này đã bảo đảm kỳ vọng của $$J$$ không vượt quá $$O(\log k)$$ lần giá trị tối ưu. Trong thực tế, người ta còn chạy nhiều lần khởi tạo và giữ lại lần có $$J$$ cuối cùng thấp nhất.

## Chọn k {#choosing-k}

Bản thân $$J$$ không thể dùng để chọn $$k$$: càng nhiều tâm thì càng khớp tốt, và $$k = n$$ cho $$J = 0$$. Các cách làm kinh nghiệm phổ biến:

- **Biểu đồ khuỷu tay (elbow plot).** Vẽ giá trị $$J$$ tốt nhất theo $$k$$. Nó giảm mạnh khi các tâm mới còn tách được các cụm thật, rồi phẳng dần khi chúng chỉ còn chẻ đôi các cụm sẵn có. Chỗ gập ("khuỷu tay") là một ứng viên cho $$k$$. Thường thì không có khuỷu tay rõ ràng, và bản thân điều đó là dấu hiệu cho thấy dữ liệu không gồm các cụm tròn tách biệt rõ.
- **Silhouette.** Với điểm $$i$$, gọi $$a(i)$$ là khoảng cách trung bình từ nó tới các điểm khác trong cùng cụm, và $$b(i)$$ là khoảng cách trung bình từ nó tới các điểm của cụm khác gần nhất. Hệ số silhouette của nó là
  $$s(i) = \frac{b(i) - a(i)}{\max\big(a(i), b(i)\big)} \in [-1, 1]$$,
  gần 1 khi điểm nằm sâu bên trong cụm của mình, và âm khi nó hợp với một cụm khác hơn. Chọn $$k$$ có silhouette trung bình cao nhất.
- **Mục đích sử dụng.** Thường thì $$k$$ được quyết định bởi việc các cụm dùng để làm gì: 16 màu cho một bảng màu, kích thước codebook vừa với giới hạn bộ nhớ, số phân khúc mà đội marketing có thể triển khai được.

Hình 2 thử k-means, biểu đồ khuỷu tay, silhouette và cả hai cách khởi tạo trên số liệu đo thực tế, trong đó các nhóm "thật" đã biết trước nhưng không hề được đưa cho thuật toán.

<figure class="nb-fig">
<img src="/assets/img/notebook/k-means-penguins.png" alt="Ba ô hình về 342 con chim cánh cụt Palmer được phân cụm theo bốn số đo đã chuẩn hóa. a: các con chim vẽ theo chiều dài mỏ (trục x) và độ dày mỏ (trục y), tô màu theo cụm k-means (cam, hồng, xanh lá), hình dạng điểm ứng với loài thật (tròn là Adelie, tam giác là Chinstrap, vuông là Gentoo), và dấu chữ thập đen tại ba tâm cụm; cụm xanh lá trùng khớp hoàn toàn với các ô vuông Gentoo, cụm cam chủ yếu là các chấm tròn Adelie, còn cụm hồng chứa các tam giác Chinstrap cùng một nhóm chấm tròn Adelie có mỏ dài hơn. b: độ méo J (xanh dương, trục trái) giảm từ 1368 ở k = 1 xuống 566 ở k = 2, 379 ở k = 3 và 149 ở k = 10, còn silhouette trung bình (đỏ, trục phải) cao nhất ở k = 2 (0.53) và giảm xuống 0.28 ở k = 10. c: phân phối tích lũy của J cuối cùng qua 300 lần chạy riêng lẻ với k = 8; các lần khởi tạo k-means++ (xanh dương) đều kết thúc dưới 200, các lần khởi tạo ngẫu nhiên (đỏ) trải rộng tới khoảng 275 với những bậc phẳng dài." loading="lazy">
<figcaption>Hình 2. k-means trên 342 con chim cánh cụt; nhãn loài chỉ dùng để tô màu. (a) Với k = 3, các cụm gần như trùng với ba loài: 92% số chim nằm trong cụm của đúng loài mình. (b) Chọn k: đường khuỷu tay phẳng dần mà không có chỗ gập rõ, và silhouette ưu tiên 2 cụm chứ không phải 3 loài thật. (c) Điểm xuất phát quan trọng thế nào khi k = 8: k-means++ kết thúc gần kết quả tốt nhất thường xuyên hơn khởi tạo ngẫu nhiên, và lần tệ nhất của nó cũng tốt hơn nhiều. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Gorman, Williams và Fraser (2014), chim cánh cụt quần đảo Palmer, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## k-means giả định những gì {#what-k-means-assumes}

Việc cực tiểu hóa bình phương khoảng cách Euclid tới một tâm duy nhất ngầm mang theo một số giả định:

- **Các cụm tròn, kích thước tương tự nhau.** Các ô được chia tại siêu phẳng nằm chính giữa các tâm, bất kể mỗi cụm trải rộng đến đâu. Một cụm thuôn dài sẽ bị cắt làm đôi, và một cụm lớn, thưa thớt nằm cạnh một cụm nhỏ, dày đặc sẽ bị cụm nhỏ lấy mất điểm. Hai hình lưỡi liềm lồng vào nhau ("two moons") không thể tách được bằng bất kỳ phép chia Voronoi hai ô nào.
- **Thang đo.** Giống như [[k-Nearest Neighbors]], k-means chỉ tốt khi khoảng cách của nó tốt. Một đặc trưng đo bằng đơn vị lớn sẽ lấn át các đặc trưng khác; hãy chuẩn hóa trước, hoặc dùng một cách biểu diễn mà khoảng cách Euclid có ý nghĩa (với embedding, chuẩn hóa về độ dài 1 trước sẽ biến bình phương khoảng cách thành một hàm của [[Cosine Similarity]]).
- **Điểm ngoại lai.** Trung bình bị các điểm ở xa kéo lệch, nên chỉ một điểm ngoại lai cũng có thể "chiếm" riêng một tâm.
- **Phép gán cứng.** Một điểm nằm giữa hai tâm vẫn bị gán hoàn toàn cho một tâm, mà không để lại dấu vết nào của sự lưỡng lự.

[[Gaussian Mixture Models and EM|Gaussian Mixture Model]] nới lỏng mọi giả định trên, trừ giả định về điểm ngoại lai: mỗi cụm có ma trận hiệp phương sai riêng (thuôn dài, kích thước khác nhau, đơn vị đo bất kỳ) và mỗi điểm có một xác suất thuộc về từng cụm. Hóa ra k-means chính là giới hạn của mô hình đó khi mọi ma trận hiệp phương sai bằng nhau, có dạng cầu và co dần về 0.

## Vector quantization: k-means như một phép nén {#vector-quantization-k-means-as-compression}

Thay mỗi điểm bằng chỉ số của tâm gần nó nhất chính là **vector quantization** (lượng tử hóa vector): các tâm tạo thành một **codebook** (bảng mã), và một vector $$d$$ chiều được lưu bằng một số nguyên duy nhất có $$\log_2 k$$ bit. $$J$$ đúng bằng bình phương sai số tái tạo, nên k-means tìm codebook cực tiểu hóa sai số đó (theo nghĩa cục bộ). Một bức ảnh có hàng triệu màu có thể được vẽ lại bằng một bảng $$k = 16$$ màu tìm được nhờ chạy k-means trên các pixel của nó, với 4 bit cho mỗi pixel.

Ý tưởng này xuất hiện xuyên suốt các hệ thống hiện đại:

- **Approximate nearest neighbor search** (tìm láng giềng gần nhất xấp xỉ) dùng k-means hai lần: để chia một cơ sở dữ liệu vector thành các ô và chỉ tìm kiếm trong một số ô được chọn, và, trong product quantization, để nén từng vector theo từng đoạn ([[k-Nearest Neighbors]]).
- **Token rời rạc cho ảnh và âm thanh.** VQ-VAE và các codec âm thanh nơ-ron ánh xạ đầu ra liên tục của encoder tới phần tử gần nhất trong một codebook được học, biến tín hiệu thành chuỗi token mà một [[Language Models|mô hình ngôn ngữ]] có thể mô hình hóa ([[Autoencoders and VAEs]]).
- **Lượng tử hóa trọng số** của mạng nơ-ron có thể dùng k-means để chọn các mức giá trị, một phương án không đều thay cho các lưới chia đều trong [[Quantization]].

k-means và [[Principal Component Analysis|PCA]] là hai câu trả lời cho cùng một câu hỏi: làm sao xấp xỉ mỗi điểm bằng ít con số hơn mà vẫn giữ sai số bình phương nhỏ. k-means tái tạo một điểm bằng một trong $$k$$ nguyên mẫu (prototype); PCA tái tạo nó bằng hình chiếu lên một không gian con ít chiều.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Chạy thuật toán Lloyd trên $$x = (0, 1, 5, 6, 7)$$ với $$k = 2$$ và các tâm ban đầu $$\mu = (0, 1)$$. Thuật toán dừng ở đâu, với $$J$$ bằng bao nhiêu?</summary>

Lần gán đầu tiên: $$\{0\}$$ và $$\{1, 5, 6, 7\}$$, nên các tâm dời về $$0$$ và $$19/4 = 4.75$$. Lúc này điểm 1 gần 0 hơn, cho $$\{0, 1\}$$ và $$\{5, 6, 7\}$$, với các tâm $$0.5$$ và $$6$$. Lần gán tiếp theo không thay đổi gì, nên thuật toán dừng với $$J = 0.25 + 0.25 + 1 + 0 + 1 = 2.5$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao thuật toán Lloyd chắc chắn dừng, và vì sao kết quả không chắc là cách phân cụm tốt nhất?</summary>

Không bước nào làm $$J$$ tăng: mỗi điểm chọn tâm gần nhất, và với một cụm cố định thì trung bình là tâm tốt nhất. Số cách gán là hữu hạn, nên thuật toán phải dừng. Nhưng nó chỉ đến được một điểm mà không bước đơn lẻ nào cải thiện được, tức một cực tiểu cục bộ; một điểm xuất phát khác có thể cho $$J$$ thấp hơn nhiều, vì thế người ta dùng k-means++ và chạy lại nhiều lần (xem [Vì sao mỗi bước chỉ có thể làm giảm J](#why-each-step-can-only-lower-j)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một người chọn $$k$$ bằng cách chạy k-means với $$k = 2, \dots, 20$$ và giữ $$k$$ cho $$J$$ nhỏ nhất. Điều gì sẽ xảy ra?</summary>

Họ sẽ chọn $$k = 20$$. Thêm tâm thì luôn khớp được ít nhất là tốt như cũ, và $$k = n$$ cho $$J = 0$$. Hãy dùng điểm khuỷu của đường $$J$$, silhouette trung bình, hoặc mục đích sử dụng các cụm.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Dữ liệu gồm hai cụm dài, mảnh, song song và nằm sát cạnh nhau. Vì sao k-means với $$k = 2$$ có thể cắt ngang chúng thay vì tách đúng hai cụm, và cách nào tốt hơn?</summary>

k-means chia không gian bằng siêu phẳng nằm giữa hai tâm và chỉ đánh giá một cách chia qua bình phương khoảng cách tới các tâm. Cắt ngang mỗi cụm dài thành hai nửa có thể cho $$J$$ nhỏ hơn so với đi theo đúng hai nhóm thật, vì mỗi nửa ngắn hơn. Một Gaussian Mixture Model với ma trận hiệp phương sai đầy đủ mô hình hóa được các cụm thuôn dài (xem [k-means giả định những gì](#what-k-means-assumes)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn lưu một triệu vector float32 128 chiều bằng vector quantization với codebook gồm $$k = 256$$ tâm. Mỗi vector chiếm bao nhiêu bit, và tỉ lệ nén là bao nhiêu?</summary>

Mỗi vector trở thành một chỉ số $$\log_2 256 = 8$$ bit, so với $$128 \times 32 = 4{,}096$$ bit trước đó: nén 512 lần. Codebook chỉ tốn thêm $$256 \times 128 \times 4$$ byte, khoảng 131 kB, lưu một lần. Cái giá là sai số tái tạo $$J$$.

</details>

## Tìm hiểu thêm {#learn-more}

- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): chương về phân cụm và thuật toán k-means.
- [An Introduction to Statistical Learning](https://www.statlearning.com/), chương 12 "Unsupervised Learning", mục về phân cụm K-means.
- [CS229 unsupervised learning cheatsheet](https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-unsupervised-learning): k-means và hàm mục tiêu của nó gói gọn trong vài dòng.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** k-means trên 342 con chim cánh cụt Palmer, dùng chiều dài mỏ, độ dày mỏ, chiều dài vây và khối lượng cơ thể, mỗi đặc trưng đều đã chuẩn hóa; nhãn loài chỉ được dùng để tô màu hình.

(a) Lần chạy tốt nhất trong 50 lần k-means++ với k = 3, vẽ trên hai trong bốn chiều. Một cụm trùng khớp đúng với 123 con Gentoo; hai cụm còn lại chia Adelie và Chinstrap với một ít lẫn lộn (24 con Adelie lọt vào cụm Chinstrap), nên 92% số chim nằm trong cụm mang tên loài của chúng.

(b) Biểu đồ khuỷu tay: J giảm từ 1368 (k = 1) xuống 566 (k = 2) và 379 (k = 3), rồi phẳng dần mà không có khuỷu tay rõ nét. Silhouette trung bình ưu tiên k = 2 (0.53, Gentoo với phần còn lại) hơn là ba loài thật (0.45): các cách làm kinh nghiệm tìm ra cấu trúc tách biệt rõ nhất, chứ không nhất thiết là cấu trúc mà bạn quan tâm.

(c) So sánh hai cách khởi tạo với k = 8, mỗi điểm xuất phát chạy thuật toán Lloyd một lần: với k-means++, lần tệ nhất trong 300 lần kết thúc ở J = 199 và 41% số lần kết thúc trong phạm vi 1% so với J tốt nhất tìm được (171.0); khi khởi tạo bằng các điểm dữ liệu ngẫu nhiên, lần tệ nhất kết thúc ở 275 và chỉ 20% đạt được mức trong phạm vi 1%.

</div>
