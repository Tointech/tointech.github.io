---
title: k-Means Clustering
subtitle: "Phân cụm k-means"
updated: 2027-01-02
order: 1
tags: [unsupervised, clustering]
aliases: [k-Means]
parents: [Distance Measures]
---

> **Vì sao quan trọng?** k-means là cách quen thuộc để chia nhóm các điểm không có nhãn. Chọn $$k$$ tâm, gán mỗi điểm cho tâm gần nó nhất, dời mỗi tâm về trung bình của các điểm thuộc nó, rồi lặp lại. Phương pháp này cũng dùng để nén dữ liệu: với mỗi điểm, chỉ lưu số thứ tự của tâm gần nó nhất. Cách làm đó gọi là vector quantization (lượng tử hóa vector), và nó cũng là một cách biến ảnh hoặc âm thanh thành một dãy ký hiệu ngắn.

**Cần biết trước:** [[Distance Measures]] · [[Euclidean Distance]] · [[Expectation and Variance]] · [[What Is Machine Learning]]<br>**Đọc tiếp:** [[Gaussian Mixture Models and EM]] · [[Principal Component Analysis]]
{: .nb-path}

## Chia nhóm các điểm khi không có nhãn {#grouping-points-without-labels}

Một cửa hàng biết hai con số về mỗi người trong 10,000 khách hàng: họ mua thường xuyên đến đâu và chi bao nhiêu tiền. Khi đó mỗi khách là một điểm trên mặt phẳng. Không có nhãn nào cho biết mỗi người thuộc kiểu khách hàng nào. Câu hỏi đầu tiên là: các điểm này có tụ lại thành từng nhóm không? **k-means** chia chúng thành $$k$$ nhóm, với $$k$$ do bạn chọn, và tóm tắt mỗi nhóm bằng một **tâm** (centre) duy nhất, là trung bình của các điểm trong nhóm. Mỗi điểm thuộc về nhóm có tâm gần nó nhất.

Ký hiệu $$n$$ điểm dữ liệu là $$x_1, \dots, x_n \in \mathbb{R}^d$$, tức mỗi điểm là một danh sách $$d$$ con số (với các khách hàng, $$n = 10{,}000$$ và $$d = 2$$). Các tâm là $$\mu_1, \dots, \mu_k$$. Nhóm của điểm $$i$$ là $$c(i) \in \{1, \dots, k\}$$: $$c(5) = 2$$ nghĩa là điểm 5 thuộc về tâm 2, nên tâm của nó là $$\mu_{c(5)} = \mu_2$$. k-means cực tiểu hóa tổng bình phương [[Euclidean Distance|khoảng cách Euclid]] từ mỗi điểm tới tâm của nó:

$$
J(c, \mu) = \sum_{i=1}^{n} \lVert x_i - \mu_{c(i)} \rVert^2 .
$$

Các nhóm còn được gọi là **cụm** (cluster), và $$J$$ được gọi là tổng bình phương trong cụm (within-cluster sum of squares) hay **độ méo** (distortion). Nó cũng cho biết việc tóm tắt làm mất bao nhiêu: nếu bỏ các điểm đi và với mỗi điểm chỉ giữ lại tâm của nó, $$J$$ là tổng bình phương sai số của sự thay thế này. Ta sẽ dùng lại cách nhìn này ở dưới, trong phần về vector quantization.

## Thuật toán Lloyd {#lloyds-algorithm}

Ta phải tìm cả phép gán lẫn các tâm. Tìm tổ hợp tốt nhất của hai thứ này là việc khó: bài toán này là NP-khó, nghĩa là chưa có phương pháp nào được biết là giải nhanh mọi trường hợp. Nhưng mỗi nửa lại dễ khi nửa kia được giữ cố định. Nếu biết các tâm, hãy gán mỗi điểm cho tâm gần nhất. Nếu biết các nhóm, hãy lấy trung bình của từng nhóm. Vì vậy ta làm lần lượt hai việc đó. Đây là **thuật toán Lloyd**:

1. **Khởi tạo** $$k$$ tâm (ví dụ chọn ngẫu nhiên $$k$$ điểm dữ liệu).
2. **Bước gán**: gán mỗi điểm cho tâm gần nó nhất, $$c(i) = \arg\min_j \lVert x_i - \mu_j \rVert^2$$ ("chỉ số $$j$$ cho khoảng cách này nhỏ nhất").
3. **Bước cập nhật**: dời mỗi tâm về trung bình của các điểm thuộc nó, $$\mu_j = \frac{1}{n_j} \sum_{i : c(i) = j} x_i$$, với $$n_j$$ là số điểm được gán cho $$j$$. Nếu không điểm nào chọn $$j$$ thì trung bình này không tồn tại; cách xử lý thường gặp, cũng là cách của thư viện Python scikit-learn, là dời tâm đó tới điểm nằm xa tâm của chính nó nhất.
4. Lặp lại bước 2 và 3 cho đến khi phép gán không thay đổi nữa.

<figure class="nb-fig">
<div class="nb-widget" data-widget="kmeans" data-config='{"k":4,"seed":1}'></div>
<figcaption>Hình 1. Thử xem: nhấn Bước để chạy một vòng lặp gán-rồi-cập-nhật của thuật toán Lloyd và quan sát các tâm di chuyển (vệt nét đứt), trong khi hàm mục tiêu J không bao giờ tăng; Chạy sẽ lặp cho đến khi phép gán không đổi nữa. Sau đó nhấn Khởi tạo ngẫu nhiên mới vài lần: có những lần khởi tạo đặt hai tâm vào cùng một đám điểm và dừng lại ở một giá trị J lớn hơn hẳn. Kết quả như vậy gọi là một cực tiểu cục bộ. Cách khởi tạo k-means++ được giải thích ở dưới giúp những lần khởi tạo như vậy hiếm hơn.</figcaption>
</figure>

Bước gán chia không gian thành các **ô Voronoi** (Voronoi cell): ô của tâm $$j$$ là tập hợp các điểm gần $$\mu_j$$ hơn mọi tâm khác. Biên giữa hai ô nằm chính giữa hai tâm và vuông góc với đoạn thẳng nối chúng. Trên mặt phẳng, nó là một đường thẳng; trong không gian $$d$$ chiều, nó là một siêu phẳng. Vì vậy mỗi ô chỉ có các mặt phẳng và là hình lồi: đoạn thẳng nối hai điểm của một ô không bao giờ đi ra ngoài ô đó. Do đó một cụm do k-means tìm ra không thể có dạng vòng tròn rỗng hay cong như lưỡi liềm.

### Vì sao mỗi bước chỉ có thể làm giảm J {#why-each-step-can-only-lower-j}

**Bước gán.** Khi giữ cố định các tâm, $$J$$ là một tổng gồm mỗi điểm một số hạng, tức bình phương khoảng cách tới tâm của nó. Lựa chọn của một điểm chỉ thay đổi số hạng của chính nó, và tâm gần nhất làm số hạng đó nhỏ nhất. Không số hạng nào tăng, nên $$J$$ cũng không tăng.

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

**Sự hội tụ.** Chừng nào còn có gì thay đổi, $$J$$ còn giảm thật sự (một điểm cách đều hai tâm thì ở yên chỗ cũ). Vì vậy thuật toán không bao giờ quay lại một phép gán đã có trước đó. Chỉ có hữu hạn cách gán $$n$$ điểm vào $$k$$ cụm, nên nó phải dừng, thường sau vài chục vòng lặp. Thứ nó đạt được là một **cực tiểu cục bộ**: không bước nào trong hai bước cải thiện được nữa, nhưng một điểm khởi đầu khác có thể dẫn đến một giá trị $$J$$ nhỏ hơn nhiều (Hình 1).

Chi phí của một vòng lặp tăng theo $$nkd$$, viết là $$O(nkd)$$: có $$n \times k$$ khoảng cách từ một điểm tới một tâm, và mỗi khoảng cách là một tổng qua $$d$$ tọa độ. Với tập dữ liệu rất lớn, có **mini-batch k-means**. Nó dời các tâm sau khi xem một mẫu ngẫu nhiên nhỏ (một batch) thay vì mọi điểm. [[Stochastic Gradient Descent]] dùng cùng ý tưởng này để huấn luyện mô hình.

## Một vòng lặp trên sáu điểm {#one-iteration-on-six-points}

Sáu điểm trên một đường thẳng, $$x = (1, 2, 4, 7, 8, 10)$$, $$k = 2$$, với các tâm ban đầu $$\mu = (1, 4)$$.

**Gán.** Điểm 2 cách $$\mu_1$$ một đơn vị và cách $$\mu_2$$ hai đơn vị, nên nó vào cụm 1. Điểm 4 trùng với $$\mu_2$$. Các điểm 7, 8, 10 đều gần 4 hơn gần 1. Các cụm: $$\{1, 2\}$$ và $$\{4, 7, 8, 10\}$$. Bình phương khoảng cách tới các tâm 1 và 4, theo thứ tự các điểm, cộng lại thành $$J = 0 + 1 + 0 + 9 + 16 + 36 = 62$$.

**Cập nhật.** $$\mu_1 = (1 + 2)/2 = 1.5$$ và $$\mu_2 = (4 + 7 + 8 + 10)/4 = 7.25$$. Với các tâm mới này, $$J = 0.25 + 0.25 + 10.5625 + 0.0625 + 0.5625 + 7.5625 = 19.25$$.

**Vòng lặp thứ hai.** Điểm 4 giờ cách $$\mu_1$$ là 2.5 và cách $$\mu_2$$ là 3.25, nên nó chuyển sang cụm 1: $$\{1, 2, 4\}$$ và $$\{7, 8, 10\}$$. Số hạng của nó giảm từ $$3.25^2 = 10.5625$$ xuống $$2.5^2 = 6.25$$, nên $$J = 19.25 - 10.5625 + 6.25 = 14.94$$. Sau đó các tâm dời về $$\mu_1 = (1 + 2 + 4)/3 = 2.33$$ và $$\mu_2 = (7 + 8 + 10)/3 = 8.33$$. Giờ mỗi cụm đóng góp $$1.78 + 0.11 + 2.78 = 4.67$$, nên $$J = 9.33$$. Bước gán thứ ba không thay đổi gì, nên thuật toán dừng. Dãy $$62 \to 19.25 \to 14.94 \to 9.33$$ giảm sau mỗi bước, đúng như lập luận ở trên.

## Khởi tạo với k-means++ {#initialization-with-k-means}

Kết quả phụ thuộc vào điểm xuất phát. Nếu chọn ngẫu nhiên $$k$$ điểm dữ liệu làm tâm, có thể hai tâm rơi vào cùng một cụm thật và một cụm khác không có tâm nào. Thuật toán Lloyd thường không sửa được điều đó: một tâm chỉ dời về trung bình của những điểm gần nó nhất, nên nếu các cụm nằm xa nhau thì nó ở lại trong cụm mà nó xuất phát.

**k-means++** rải các tâm ban đầu ra xa nhau:

1. Chọn tâm đầu tiên ngẫu nhiên đều trong số các điểm dữ liệu.
2. Với mỗi điểm, tính $$D(x)$$, khoảng cách tới tâm gần nhất trong các tâm đã chọn.
3. Chọn tâm tiếp theo một cách ngẫu nhiên, với xác suất tỉ lệ với $$D(x)^2$$.
4. Lặp lại cho đến khi đủ $$k$$ tâm, rồi chạy thuật toán Lloyd.

Lấy lại sáu điểm $$(1, 2, 4, 7, 8, 10)$$, và cho tâm đầu tiên là 1. Các giá trị $$D(x)^2$$ là $$0, 1, 9, 36, 49, 81$$, có tổng là 176. Vì vậy điểm 10 được chọn tiếp theo với xác suất $$81/176 = 0.46$$, còn điểm 2, nằm sát tâm đầu tiên, với xác suất $$1/176 = 0.006$$. Những điểm nằm xa mọi tâm có lẽ thuộc một cụm chưa có tâm, và chúng là những điểm dễ được chọn. Arthur và Vassilvitskii (2007) đã chứng minh một bảo đảm cho cách khởi tạo này, ngay cả trước khi chạy thuật toán Lloyd: tính trung bình qua các lựa chọn ngẫu nhiên, $$J$$ lớn hơn giá trị tốt nhất có thể nhiều nhất một hệ số cỡ $$\log k$$, viết là $$O(\log k)$$. Trong thực tế, người ta còn chạy nhiều lần khởi tạo và giữ lại lần có $$J$$ cuối cùng thấp nhất.

## Chọn k {#choosing-k}

Ta không thể chọn $$k$$ có $$J$$ nhỏ nhất. Thêm một tâm chỉ có thể làm các điểm ở gần một tâm hơn, và khi $$k = n$$ thì mỗi điểm là tâm của chính nó, nên $$J = 0$$. Không có quy tắc chính xác nào cho $$k$$, nhưng có ba cách phổ biến:

- **Biểu đồ khuỷu tay (elbow plot).** Vẽ giá trị $$J$$ tốt nhất theo $$k$$. Nó giảm mạnh khi các tâm mới còn tách được các cụm thật, rồi phẳng dần khi chúng chỉ còn chẻ đôi các cụm sẵn có. Chỗ gập ("khuỷu tay") là một ứng viên cho $$k$$. Thường thì không có khuỷu tay rõ ràng, và bản thân điều đó là dấu hiệu cho thấy dữ liệu không gồm các cụm tròn tách biệt rõ.
- **Silhouette.** Với điểm $$i$$, gọi $$a(i)$$ là khoảng cách trung bình từ nó tới các điểm khác trong cùng cụm, và $$b(i)$$ là khoảng cách trung bình từ nó tới các điểm của cụm khác gần nhất. Hệ số silhouette của nó là
  $$s(i) = \frac{b(i) - a(i)}{\max\big(a(i), b(i)\big)} \in [-1, 1]$$,
  gần 1 khi điểm ở gần cụm của mình hơn nhiều so với cụm kế bên, và âm khi nó ở gần cụm kia hơn. Trong ví dụ sáu điểm, điểm 4 trong $$\{1, 2, 4\}$$ có $$a = (3 + 2)/2 = 2.5$$ và, tới $$\{7, 8, 10\}$$, $$b = (3 + 4 + 6)/3 = 4.33$$, nên $$s = (4.33 - 2.5)/4.33 = 0.42$$. Chọn $$k$$ có silhouette trung bình trên mọi điểm cao nhất.
- **Mục đích sử dụng.** Thường thì $$k$$ được quyết định bởi việc các cụm dùng để làm gì: 16 màu cho một bảng màu, hoặc năm kiểu khách hàng vì cửa hàng có thể chuẩn bị năm ưu đãi khác nhau.

Hình 2 cho thấy tất cả những điều này trên dữ liệu thật: bốn số đo cơ thể của 342 con chim cánh cụt. Mỗi số đo đều được chuẩn hóa (trừ đi trung bình, chia cho độ lệch chuẩn), để gram không có trọng lượng lớn hơn milimét. Các con chim thuộc ba loài, điều mà ta biết nhưng không cho thuật toán biết.

<figure class="nb-fig">
<img src="/assets/img/notebook/k-means-penguins.png" alt="Ba ô hình về 342 con chim cánh cụt Palmer được phân cụm theo bốn số đo đã chuẩn hóa. a: các con chim vẽ theo chiều dài mỏ (trục x) và độ dày mỏ (trục y), tô màu theo cụm k-means (cam, hồng, xanh lá), hình dạng điểm ứng với loài thật (tròn là Adelie, tam giác là Chinstrap, vuông là Gentoo), và dấu chữ thập đen tại ba tâm cụm; cụm xanh lá trùng khớp hoàn toàn với các ô vuông Gentoo, cụm cam chủ yếu là các chấm tròn Adelie, còn cụm hồng chứa các tam giác Chinstrap cùng một nhóm chấm tròn Adelie có mỏ dài hơn. b: độ méo J (xanh dương, trục trái) giảm từ 1368 ở k = 1 xuống 566 ở k = 2, 379 ở k = 3 và 149 ở k = 10, còn silhouette trung bình (đỏ, trục phải) cao nhất ở k = 2 (0.53) và giảm xuống 0.28 ở k = 10. c: phân phối tích lũy của J cuối cùng qua 300 lần chạy riêng lẻ với k = 8; các lần khởi tạo k-means++ (xanh dương) đều kết thúc dưới 200, các lần khởi tạo ngẫu nhiên (đỏ) trải rộng tới khoảng 275 với những bậc phẳng dài." loading="lazy">
<figcaption>Hình 2. k-means trên 342 con chim cánh cụt; nhãn loài chỉ dùng để tô màu. (a) Với k = 3, các cụm gần như trùng với ba loài: đặt tên mỗi cụm theo loài phổ biến nhất trong đó, thì 92% số chim nằm trong cụm của đúng loài mình. (b) Chọn k: đường khuỷu tay phẳng dần mà không có chỗ gập rõ, và silhouette ưu tiên 2 cụm chứ không phải 3 loài thật. (c) Điểm xuất phát quan trọng thế nào khi k = 8: 41% số lần chạy k-means++ kết thúc trong phạm vi 1% so với J tốt nhất tìm được, so với 20% của khởi tạo ngẫu nhiên, và J tệ nhất là 199 so với 275. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Gorman, Williams và Fraser (2014), chim cánh cụt quần đảo Palmer, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## k-means giả định những gì {#what-k-means-assumes}

Việc cực tiểu hóa bình phương khoảng cách Euclid tới một tâm duy nhất ngầm mang theo một số giả định:

- **Các cụm tròn, kích thước tương tự nhau.** Đường biên nằm chính giữa hai tâm, bất kể mỗi cụm trải rộng đến đâu. Vì vậy khi một cụm rộng nằm cạnh một cụm hẹp, các điểm ở rìa cụm rộng nằm quá đường chính giữa và bị tính vào cụm hẹp. Một cụm dài có thể bị cắt làm đôi, vì các điểm ở hai đầu nằm xa một tâm duy nhất. Hai hình lưỡi liềm lồng vào nhau ("two moons") thì hoàn toàn không tách được, vì với hai tâm, đường biên là một đường thẳng.
- **Thang đo.** Giống như [[k-Nearest Neighbors]], k-means chỉ tốt khi khoảng cách của nó tốt. Một đặc trưng có các con số lớn sẽ lấn át: thu nhập tính bằng euro, chênh nhau hàng nghìn giữa người này và người kia, che mất tuổi, vốn chỉ chênh nhau hàng chục. Vì vậy hãy chuẩn hóa trước. Nếu các điểm là embedding, tức những vector mà mạng nơ-ron dùng để biểu diễn từ hoặc ảnh, người ta thường đưa mỗi vector về độ dài 1 trước. Khi đó bình phương khoảng cách là $$2 - 2\cos\theta$$, nên gần nhất nghĩa là có [[Cosine Similarity]] cao nhất.
- **Điểm ngoại lai.** Trung bình bị các điểm ở xa kéo lệch, nên chỉ một điểm ngoại lai (điểm nằm xa mọi điểm khác) cũng có thể kéo một tâm ra khỏi nhóm của nó, hoặc thậm chí giữ riêng một tâm cho mình.
- **Phép gán cứng.** Một điểm nằm giữa hai tâm vẫn bị gán hoàn toàn cho một tâm, mà không để lại dấu vết nào của sự lưỡng lự.

[[Gaussian Mixture Models and EM|Gaussian Mixture Model]] nới lỏng mọi giả định trên, trừ giả định về điểm ngoại lai: mỗi cụm có ma trận hiệp phương sai riêng (thuôn dài, kích thước khác nhau, đơn vị đo bất kỳ) và mỗi điểm có một xác suất thuộc về từng cụm. k-means là một trường hợp giới hạn của mô hình đó: cho mọi cụm cùng một dạng tròn và để độ rộng của chúng co dần về 0, thì mỗi điểm thuộc về tâm gần nó nhất với xác suất 1.

## Vector quantization {#vector-quantization}

Thay mỗi điểm bằng chỉ số của tâm gần nó nhất chính là **vector quantization** (lượng tử hóa vector): các tâm tạo thành một **codebook** (bảng mã), và một vector $$d$$ chiều được lưu bằng một số nguyên duy nhất từ 1 đến $$k$$. Số này cần $$\log_2 k$$ bit, vì $$b$$ bit phân biệt được $$2^b$$ trường hợp. Để đọc lại một vector, hãy tra tâm của nó trong codebook. Sai số của cách làm này đúng bằng $$J$$, nên k-means đi tìm codebook có sai số nhỏ nhất (và tìm được một cực tiểu cục bộ). Chẳng hạn, màu của một pixel là một điểm có ba tọa độ (đỏ, lục, lam), thường mỗi tọa độ 8 bit, tức 24 bit. Chạy k-means với $$k = 16$$ trên mọi pixel rồi vẽ lại ảnh chỉ bằng 16 màu tâm: giờ mỗi pixel chỉ cần $$\log_2 16 = 4$$ bit.

Ý tưởng này còn được dùng ở nhiều nơi khác. Chi tiết nằm ở các bài sau:

- **Approximate nearest neighbor search** (tìm láng giềng gần nhất xấp xỉ) dùng k-means hai lần: trước hết để chia các vector đã lưu thành các ô, nhờ đó chỉ cần tìm trong vài ô gần truy vấn, rồi, trong product quantization, để cắt mỗi vector thành nhiều đoạn và lưu mỗi đoạn bằng số thứ tự của tâm gần nó nhất ([[k-Nearest Neighbors]]).
- **Token rời rạc cho ảnh và âm thanh.** Trong một VQ-VAE, một mạng nơ-ron (encoder) biến ảnh thành một danh sách vector, và mỗi vector được thay bằng phần tử gần nhất trong một codebook được học. Các codec âm thanh nơ-ron làm điều tương tự với âm thanh. Khi đó ảnh hoặc âm thanh là một dãy số nguyên (token), và một [[Language Models|mô hình ngôn ngữ]] có thể học cách viết tiếp nó như viết tiếp một văn bản ([[Autoencoders and VAEs]]).
- **Lượng tử hóa trọng số** của mạng nơ-ron lưu mỗi trọng số bằng ít bit, nên chỉ có thể có vài giá trị khác nhau (các mức). k-means có thể đặt các mức này ở nơi có nhiều trọng số, còn các phương pháp trong [[Quantization]] chủ yếu dùng các mức cách đều nhau.

k-means và [[Principal Component Analysis|PCA]] là hai câu trả lời cho cùng một câu hỏi: làm sao xấp xỉ mỗi điểm bằng ít con số hơn mà vẫn giữ sai số bình phương nhỏ. k-means thay một điểm bằng một trong $$k$$ tâm, nên nó giữ lại một số nguyên. PCA, bài tiếp theo, thay nó bằng điểm gần nhất trên một đường thẳng, một mặt phẳng hay một không gian phẳng nhiều chiều hơn đi qua dữ liệu, nên nó giữ lại vài tọa độ.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Chạy thuật toán Lloyd trên $$x = (0, 1, 5, 6, 7)$$ với $$k = 2$$ và các tâm ban đầu $$\mu = (0, 1)$$. Thuật toán dừng ở đâu, với $$J$$ bằng bao nhiêu?</summary>

Lần gán đầu tiên: $$\{0\}$$ và $$\{1, 5, 6, 7\}$$, nên các tâm dời về $$0$$ và $$(1 + 5 + 6 + 7)/4 = 4.75$$. Lúc này điểm 1 gần 0 (khoảng cách 1) hơn gần 4.75 (khoảng cách 3.75), cho $$\{0, 1\}$$ và $$\{5, 6, 7\}$$, với các tâm $$0.5$$ và $$6$$. Lần gán tiếp theo không thay đổi gì, nên thuật toán dừng với $$J = 0.25 + 0.25 + 1 + 0 + 1 = 2.5$$.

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

k-means chia không gian bằng siêu phẳng nằm giữa hai tâm và chỉ đánh giá một cách chia qua bình phương khoảng cách tới các tâm. Cắt ngang mỗi cụm dài thành hai nửa có thể cho $$J$$ nhỏ hơn so với đi theo đúng hai nhóm thật, vì mỗi nửa ngắn hơn. Chẳng hạn, cho cả hai cụm dài 10 và cách nhau 1, với các điểm trải đều. Với hai nhóm thật, trung bình bình phương khoảng cách tới tâm là $$10^2/12 = 8.33$$ (phương sai của phân phối đều có độ dài 10). Nếu cắt ngang, mỗi nhóm dài 5 và chứa cả hai đường, mỗi đường cách tâm 0.5, cho $$5^2/12 + 0.5^2 = 2.33$$. Một Gaussian Mixture Model với ma trận hiệp phương sai đầy đủ mô hình hóa được các cụm thuôn dài (xem [k-means giả định những gì](#what-k-means-assumes)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn lưu một triệu vector float32 128 chiều bằng vector quantization với codebook gồm $$k = 256$$ tâm. Mỗi vector chiếm bao nhiêu bit, và tỉ lệ nén là bao nhiêu?</summary>

Một số float32 chiếm 32 bit (4 byte). Mỗi vector trở thành một chỉ số $$\log_2 256 = 8$$ bit, so với $$128 \times 32 = 4{,}096$$ bit trước đó: nén $$4{,}096/8 = 512$$ lần. Codebook chỉ tốn thêm $$256 \times 128 \times 4$$ byte, khoảng 131 kB, lưu một lần. Cái giá là sai số tái tạo $$J$$.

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
