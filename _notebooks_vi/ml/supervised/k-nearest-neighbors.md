---
title: k-Nearest Neighbors
subtitle: "k láng giềng gần nhất"
updated: 2027-01-01
order: 4
tags: [supervised, geometry]
aliases: [kNN]
parents: [Distance Measures]
---
> **Vì sao quan trọng?** kNN (k-nearest neighbors) là thuật toán học đơn giản nhất có thể: không cần huấn luyện, chỉ cần "dự đoán theo các mẫu gần nhất". Nó là một baseline mạnh, là cốt lõi của việc tìm kiếm (retrieval) trên [[Embeddings]], và cho thấy rõ sự đánh đổi bias–variance chỉ qua một nút vặn duy nhất là $$k$$.

**Cần biết trước:** [[Distance Measures]] · [[Euclidean Distance]] · [[Cosine Similarity]] · [[Overfitting and Generalization]]<br>**Đọc tiếp:** [[k-Means Clustering]] · [[Embeddings]]
{: .nb-path}

## Dự đoán theo lời hàng xóm {#predict-what-your-neighbours-say}

Muốn đoán giá một căn hộ, hãy xem những căn hộ giống nó nhất (cùng quận, diện tích tương tự) rồi lấy giá trung bình của chúng. Muốn đoán một email có phải spam không, hãy tìm những email giống nó nhất mà bạn đã gán nhãn rồi theo số đông. Đó là toàn bộ quy tắc **k-nearest neighbors (kNN)**, tức k láng giềng gần nhất:

1. Với một điểm truy vấn $$x$$, tính khoảng cách từ nó tới mọi điểm huấn luyện $$x_1, \dots, x_n$$.
2. Giữ lại $$k$$ điểm gần nhất; gọi tập này là $$N_k(x)$$.
3. Phân loại: dự đoán nhãn chiếm đa số trong $$N_k(x)$$. Hồi quy: dự đoán trung bình các giá trị mục tiêu của chúng,

$$
\hat f(x) = \frac{1}{k} \sum_{i \in N_k(x)} y_i .
$$

Không có giai đoạn huấn luyện: "mô hình" chính là tập huấn luyện, vì vậy kNN được gọi là phương pháp **phi tham số (non-parametric)**, **dựa trên mẫu (instance-based)** hay **lười (lazy)**. Mọi công việc diễn ra lúc truy vấn. Tỉ lệ các lớp trong vùng lân cận cũng cho một ước lượng xác suất, $$\hat p(c \mid x) = \frac{1}{k} \sum_{i \in N_k(x)} [y_i = c]$$, trong đó $$[\cdot]$$ bằng 1 khi điều kiện đúng: kNN là một ước lượng cục bộ của phân phối có điều kiện, và phép bỏ phiếu chọn ra lớp có khả năng cao nhất.

## Tính tay: phân loại một điểm {#classifying-one-point-by-hand}

Điểm truy vấn $$q = (2, 2)$$, năm điểm đã gán nhãn, khoảng cách Euclid ([[Euclidean Distance]]):

| điểm | nhãn | khoảng cách tới $$q$$ |
|---|---|---|
| (2, 3) | cam | $$1$$ |
| (1, 1) | xanh | $$\sqrt 2 = 1.414$$ |
| (3, 1) | xanh | $$\sqrt 2 = 1.414$$ |
| (4, 3) | cam | $$\sqrt 5 = 2.236$$ |
| (2, 5) | cam | $$3$$ |

- $$k = 1$$: điểm gần nhất màu cam, nên dự đoán **cam**.
- $$k = 3$$: một cam, hai xanh: dự đoán **xanh**.
- $$k = 5$$: ba cam, hai xanh: dự đoán **cam**.

Câu trả lời đổi chiều hai lần khi $$k$$ tăng, và đó là bài học đầu tiên: $$k$$ không phải chi tiết vụn vặt. Một cải tiến thường dùng là đánh trọng số mỗi phiếu bằng $$1/d$$, để láng giềng gần hơn có tiếng nói lớn hơn. Với $$k = 5$$: cam được $$1 + 1/2.236 + 1/3 = 1.78$$ và xanh được $$2 / 1.414 = 1.41$$, vẫn là cam; với $$k = 3$$, cam được $$1$$ so với $$1.41$$ của xanh, vẫn là xanh. Đánh trọng số cũng giúp phá thế hòa, điều có thể xảy ra khi bỏ phiếu thường với $$k$$ chẵn (hoặc khi có nhiều hơn hai lớp).

## k là nút vặn điều chỉnh năng lực mô hình {#k-is-a-capacity-knob}

Với $$k = 1$$, mỗi điểm huấn luyện là láng giềng gần nhất của chính nó, nên lỗi huấn luyện bằng 0 dù dữ liệu thế nào (trừ khi các đầu vào giống hệt nhau mang nhãn khác nhau). Đường biên quyết định đi theo mọi điểm nhiễu và vẽ những hòn đảo nhỏ quanh các điểm bị gán nhãn sai: phương sai cao. Với $$k = n$$, mọi truy vấn đều nhận cùng một câu trả lời là lớp chiếm đa số trong toàn bộ dữ liệu: độ chệch cực đại. Ở giữa hai thái cực đó, $$k$$ càng lớn thì càng lấy trung bình trên vùng lân cận rộng hơn và đường biên càng trơn. Một quy tắc kinh nghiệm hữu ích: mô hình hoạt động như thể nó có khoảng $$n/k$$ tham số (mỗi "vùng lân cận" một tham số), nên tăng $$k$$ là giảm năng lực (capacity) của mô hình.

<figure class="nb-fig">
<div class="nb-widget" data-widget="knn" data-config='{"k":5,"metric":"euclidean","regions":true,"layout":"blobs"}'></div>
<figcaption>Hình 1. Thử xem: bấm vào bất kỳ đâu để phân loại điểm đó bằng cách bỏ phiếu giữa k láng giềng gần nhất của nó (các đoạn thẳng). Với k = 1, các vùng quyết định được tô màu là những hòn đảo lởm chởm quanh từng điểm (phương sai cao); kéo k lên 15 thì chúng trở nên trơn (độ chệch cao hơn). Đổi thước đo khoảng cách thì các vùng cũng đổi hình dạng.</figcaption>
</figure>

### Sự đánh đổi bias–variance trong một công thức {#the-bias-variance-trade-off-in-one-formula}

Hồi quy kNN làm sự đánh đổi trong bài [[Overfitting and Generalization]] hiện ra rõ ràng. Cho $$y_i = f(x_i) + \varepsilon_i$$ với nhiễu độc lập có phương sai $$\sigma^2$$, và coi các đầu vào huấn luyện là cố định. Dự đoán tại $$x$$ là trung bình của $$k$$ giá trị mục tiêu có nhiễu, nên

$$
\operatorname{Var}[\hat f(x)] = \frac{1}{k^2} \sum_{i \in N_k(x)} \operatorname{Var}[\varepsilon_i] = \frac{1}{k^2} \cdot k \sigma^2 = \frac{\sigma^2}{k},
$$

$$
\text{bias}(x) = \mathbb{E}[\hat f(x)] - f(x) = \frac{1}{k} \sum_{i \in N_k(x)} f(x_i) - f(x) .
$$

Phương sai giảm theo $$1/k$$. Độ chệch tăng theo $$k$$ vì láng giềng thứ $$k$$ ở xa hơn, nên phép lấy trung bình gộp cả những giá trị của $$f$$ ở những nơi mà nó khác với $$f(x)$$. Với $$k = 1$$, phương sai là $$\sigma^2$$, lớn ngang chính nhiễu. Giá trị $$k$$ tốt nhất cân bằng hai yếu tố này, và giống mọi siêu tham số điều chỉnh năng lực khác, nó được chọn trên dữ liệu validation, thường bằng cross-validation trên một lưới giá trị như $$k \in \{1, 3, 5, 11, 21, 51\}$$ ([[Train, Validation and Test Sets|Cross-Validation]]). Chọn giá trị lẻ giúp tránh hòa phiếu trong bài toán hai lớp.

### Nó có thể tốt đến đâu? {#how-good-can-it-get}

Trước hết là giới hạn mà không bộ phân loại nào vượt qua được. Giả sử tại một đầu vào $$x$$, 90% trường hợp là xanh và 10% là cam. Bộ phân loại tốt nhất có thể luôn trả lời xanh ở đây, và nó vẫn sai 10% số lần. Phần lỗi không thể tránh khỏi này được gọi là **lỗi Bayes** (Bayes error).

Giờ xét 1-NN với một tập huấn luyện rất lớn. Láng giềng gần nhất nằm gần như ngay tại $$x$$, nên nhãn của nó giống như một lần rút ngẫu nhiên mới từ cùng tỉ lệ đó: 90% là xanh, 10% là cam. 1-NN chép lại nhãn này, và nó sai khi nhãn chép được khác với nhãn thật. Điều đó xảy ra với xác suất $$0.9 \times 0.1 + 0.1 \times 0.9 = 0.18$$, ít hơn hai lần 10% một chút.

Điều này đúng một cách tổng quát. Một kết quả kinh điển của Cover và Hart (1967) nói rằng khi tập huấn luyện lớn dần, tỉ lệ lỗi của 1-NN rốt cuộc không quá **hai lần** lỗi Bayes.

Dùng nhiều láng giềng hơn sẽ xóa nốt khoảng cách còn lại. Nếu $$k$$ tăng theo $$n$$ trong khi $$k/n \to 0$$, vùng lân cận vừa thu nhỏ lại (độ chệch tiến về 0) vừa chứa nhiều điểm hơn (phương sai tiến về 0), nên kNN hội tụ về bộ phân loại tối ưu Bayes.

kNN gần như không cần giả định nào để có được điều này. Nhưng đây là những đảm bảo khi dữ liệu nhiều vô hạn; cần bao nhiêu dữ liệu còn tùy vào số chiều, và đây là vấn đề khi số chiều cao.

## Khoảng cách chính là mô hình {#the-distance-is-the-model}

kNN không có trọng số nào để học; mọi hiểu biết của nó về sự giống nhau đều nằm trong hàm khoảng cách. Vì vậy, việc chọn [[Distance Measures|khoảng cách]] và cách biểu diễn đặc trưng chính là quyết định mô hình hóa.

**Chuẩn hóa thang đo các đặc trưng.** Với đặc trưng thô, đặc trưng nào có miền giá trị lớn nhất sẽ chi phối khoảng cách Euclid. Thu nhập tính bằng đô la (chênh nhau hàng nghìn) lấn át tuổi tính bằng năm (chênh nhau hàng chục), nên "gần nhất" sẽ có nghĩa là "thu nhập tương tự", bất kể những thứ khác khác nhau thế nào. Hãy chuẩn hóa mỗi đặc trưng về trung bình 0 và phương sai 1 trước, dùng các thống kê tính chỉ trên dữ liệu huấn luyện. Decision tree không quan tâm đến thang đo; kNN thì ngược lại, chỉ quan tâm đến khoảng cách.

**Chọn hình học.** Khoảng cách Euclid so sánh vị trí; [[Cosine Similarity|khoảng cách cosine]] chỉ so sánh hướng và bỏ qua độ dài, thường là lựa chọn đúng cho văn bản và cho các [[Embeddings]] đã học (một tài liệu dài và một tài liệu ngắn cùng chủ đề nên là láng giềng của nhau). Đổi thước đo trong Hình 1 sẽ làm các vùng thay đổi.

**Đặc trưng không liên quan gây hại.** Mọi đặc trưng đều góp phần vào khoảng cách, dù nó có giúp dự đoán nhãn hay không. Thêm 20 đặc trưng toàn nhiễu, tín hiệu thật chỉ còn là một phần nhỏ trong mỗi khoảng cách, nên các láng giềng gần như ngẫu nhiên. Chọn lọc đặc trưng, hoặc học một cách biểu diễn trong đó khoảng cách có ý nghĩa, mới là thứ giúp kNN hoạt động trong thực tế.

Hình 2 cho thấy dùng thẳng điểm ảnh thô thì được gì. Mỗi ảnh CIFAR-10 được đặt sao cho các ảnh nằm gần nhau trên trang thì cũng gần nhau theo khoảng cách L2 giữa các giá trị điểm ảnh. Các vùng lân cận được quyết định bởi màu sắc tổng thể và nền (trời xanh, cỏ xanh, cảnh tối), chứ không theo lớp đối tượng, nên một bộ phân loại kNN trong không gian điểm ảnh chủ yếu là bỏ phiếu theo nền ảnh.

<figure class="nb-fig">
<img src="/assets/img/notebook/k-nearest-neighbors-cifar10-pixel-tsne.jpg" alt="Vài trăm ảnh thu nhỏ CIFAR-10 (ô tô, xe tải, tàu thủy, máy bay, ngựa, chó, mèo, chim, ếch) xếp thành một đám mây hai chiều trên nền đen. Các ảnh có màu tương tự nằm cạnh nhau: ảnh sáng và có màu trời xanh ở một khu, cảnh ngoài trời xanh lá ở khu khác, ảnh tối ở một khu khác nữa, với các lớp đối tượng khác nhau trộn lẫn trong mỗi khu." width="640" loading="lazy">
<figcaption>Hình 2. Các ảnh CIFAR-10 được chiếu xuống hai chiều bằng t-SNE sao cho các ảnh gần nhau thì gần nhau theo khoảng cách L2 giữa các điểm ảnh. Hãy nhìn vào bất kỳ mảng nhỏ nào: nó trộn lẫn ô tô, động vật và máy bay có chung tông màu hoặc nền, đúng là những thứ mà một bộ phân loại kNN trên điểm ảnh thô sẽ coi là "giống nhau".
<span class="nb-credit">Nguồn: Andrej Karpathy, <a href="https://cs231n.github.io/classification/">CS231n: Image Classification</a>, "k-Nearest Neighbor Classifier". MIT.</span></figcaption>
</figure>

### Lời nguyền số chiều (curse of dimensionality) {#the-curse-of-dimensionality}

Trong không gian nhiều chiều, các vùng lân cận không còn mang tính cục bộ. Xét các điểm phân bố đều trong một hình vuông cạnh 1, và hỏi một hình vuông nhỏ hơn phải lớn đến đâu để chứa 1% số điểm. Nó cần 1% diện tích, nên cạnh của nó là 0.1, vì $$0.1 \times 0.1 = 0.01$$. Khi đó các láng giềng của một điểm truy vấn nằm trong một phần mười miền giá trị của mỗi đặc trưng.

Trong khối lập phương, cạnh phải là 0.22, vì $$0.22^3 \approx 0.01$$. Trong $$d$$ chiều, để chứa một tỉ lệ $$r$$ của dữ liệu thì cần cạnh dài $$r^{1/d}$$. Với $$r = 0.01$$:

| Số chiều $$d$$ | Cạnh cần có để chứa 1% dữ liệu |
| --- | --- |
| 2 | 0.10 |
| 3 | 0.22 |
| 10 | 0.63 |
| 100 | 0.95 |

Trong 100 chiều, "vùng lân cận" chứa 1% số điểm gần nhất trải gần hết miền giá trị của mọi đặc trưng, nên số hạng độ chệch ở trên không còn nhỏ nữa.

Các khoảng cách cũng **tập trung**: chúng trở nên gần bằng nhau. Với 1,000 điểm phân bố đều và một điểm truy vấn ngẫu nhiên, tỉ số giữa khoảng cách xa nhất và gần nhất là khoảng 70 khi $$d = 2$$, 3.7 khi $$d = 10$$, 1.4 khi $$d = 100$$ và 1.1 khi $$d = 1000$$ (trung vị qua nhiều lần mô phỏng). Khi điểm gần nhất chỉ gần hơn điểm xa nhất một chút, chữ "gần nhất" chẳng mang nhiều thông tin.

Lý do là các số hạng bù trừ cho nhau. Bình phương khoảng cách cộng $$d$$ số hạng độc lập, mỗi đặc trưng một số hạng. Trung bình của nó tăng theo $$d$$, nhưng độ phân tán chỉ tăng theo $$\sqrt d$$, vì các số hạng lớn và nhỏ triệt tiêu bớt nhau. Với hai điểm ngẫu nhiên trong khối lập phương đơn vị, độ phân tán của bình phương khoảng cách bằng 37% trung bình của nó khi $$d = 10$$, 12% khi $$d = 100$$ và 4% khi $$d = 1000$$.

Dữ liệu thực tế thoát khỏi lời nguyền này khi chúng nằm gần một cấu trúc ít chiều. Ảnh có hàng triệu điểm ảnh, nhưng ảnh tự nhiên chỉ chiếm một phần rất nhỏ và có cấu trúc của không gian đó. Đó là lý do kNN trên điểm ảnh thô thì yếu (bài giảng CS231n minh họa điều này trên CIFAR-10), còn kNN trên [[Embeddings]] của một mạng tốt thì mạnh: mạng ánh xạ đầu vào sang một không gian mà ở đó khoảng cách phản ánh ý nghĩa.

## Chi phí và tìm kiếm xấp xỉ {#cost-and-approximate-search}

Huấn luyện không tốn gì; dự đoán thì tốn nhiều. Cách vét cạn (brute force) tính $$n$$ khoảng cách trong $$d$$ chiều, tức $$O(nd)$$ cho mỗi truy vấn, và phải lưu trữ cả $$n$$ điểm. Một triệu embedding 768 chiều ở dạng float32 chiếm $$10^6 \times 768 \times 4$$ byte $$\approx 3.1$$ GB, và một truy vấn cần 768 triệu phép nhân-cộng. Một truy vấn trên GPU thì ổn, nhưng hàng nghìn truy vấn mỗi giây thì quá chậm.

Có những cách tăng tốc chính xác cho số chiều thấp: **k-d tree** và ball tree bỏ qua cả những vùng không thể chứa điểm gần hơn, cho thời gian truy vấn gần như logarit khi $$d$$ lên tới khoảng 10 đến 20; vượt quá mức đó, gần như không vùng nào bỏ qua được (lại là lời nguyền số chiều) và chúng chậm ngang vét cạn. Với vector nhiều chiều, trong thực tế người ta dùng **approximate nearest neighbor search (ANN)**, tức tìm láng giềng gần nhất xấp xỉ: kết quả chứa phần lớn các láng giềng thật nhưng nhanh hơn nhiều:

- **Inverted file (IVF)**: phân cụm cơ sở dữ liệu bằng [[k-Means Clustering|k-means]]; khi truy vấn, chỉ tìm trong các điểm thuộc vài cụm có tâm gần truy vấn nhất.
- **Product quantization**: nén mỗi vector thành một mã ngắn bằng cách lượng tử hóa từng đoạn của nó theo các codebook nhỏ (lại là k-means), để khoảng cách có thể được xấp xỉ bằng tra bảng và toàn bộ cơ sở dữ liệu vừa trong bộ nhớ.
- **Chỉ mục đồ thị (HNSW)**: nối mỗi điểm với một số láng giềng của nó, và trả lời truy vấn bằng cách đi tham lam trên đồ thị về phía điểm truy vấn.

Các thư viện như FAISS cài đặt những phương pháp này; các cơ sở dữ liệu vector được xây dựng trên chúng. Đây là cách [[Retrieval-Augmented Generation]] tìm ra những đoạn văn giống câu hỏi nhất trong hàng triệu đoạn: một truy vấn kNN với độ tương đồng cosine trên các embedding. Ta đánh đổi giữa **recall@k** (tỉ lệ trong số $$k$$ láng giềng gần nhất thật mà chỉ mục trả về được) và số truy vấn mỗi giây.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Các cặp huấn luyện $$(x, y)$$ là $$(1, 2), (4, 6), (6, 8), (7, 9), (10, 20)$$. Hồi quy kNN dự đoán gì tại $$x = 4.6$$ với $$k = 1$$ và với $$k = 3$$?</summary>

Các khoảng cách là $$3.6, 0.6, 1.4, 2.4, 5.4$$. Với $$k = 1$$, điểm gần nhất là $$x = 4$$, nên dự đoán $$6$$. Với $$k = 3$$, các láng giềng là $$x = 4, 6, 7$$, nên dự đoán $$(6 + 8 + 9)/3 = 7.67$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">1-NN có lỗi huấn luyện bằng 0 trên hầu như mọi tập dữ liệu. Vì sao điều đó không nói gì về chất lượng của nó trên các điểm mới?</summary>

Mỗi điểm huấn luyện là láng giềng gần nhất của chính nó, nên 1-NN chỉ việc tra lại nhãn đã lưu: lỗi huấn luyện bằng 0 là chuyện đương nhiên, không phải thành quả. Nó còn sao chép mọi điểm nhiễu hay bị gán nhãn sai, tức phương sai cao, nên phải đo lỗi của nó trên dữ liệu giữ lại (xem [k là nút vặn điều chỉnh năng lực mô hình](#k-is-a-capacity-knob)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với phương sai nhiễu $$\sigma^2 = 4$$, cần $$k$$ lớn đến đâu để phương sai của dự đoán hồi quy kNN không quá 0.25, và phải trả giá gì?</summary>

Phương sai bằng $$\sigma^2/k$$, nên $$4/k \le 0.25$$ cho $$k \ge 16$$. Cái giá là độ chệch: láng giềng thứ 16 ở xa hơn, nên phép lấy trung bình gộp cả những giá trị của $$f$$ ở những nơi nó khác với $$f(x)$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"Thêm đặc trưng chỉ có thể giúp kNN, vì khoảng cách có thêm thông tin." Câu này có đúng không?</summary>

Không. Mọi đặc trưng đều góp vào khoảng cách dù có dự đoán được nhãn hay không, nên các đặc trưng không liên quan nhấn chìm các đặc trưng hữu ích và làm các láng giềng gần như ngẫu nhiên. Ở số chiều cao, các khoảng cách còn tập trung lại, nên điểm gần nhất chỉ gần hơn điểm xa nhất một chút (xem [Lời nguyền số chiều](#the-curse-of-dimensionality)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn muốn tìm láng giềng gần nhất chính xác trong 10 triệu embedding 512 chiều dạng float32. Các vector này chiếm bao nhiêu bộ nhớ, và vì sao các cơ sở dữ liệu vector không tìm kiếm chúng bằng cách vét cạn?</summary>

$$10^7 \times 512 \times 4$$ byte $$\approx 20.5$$ GB, và mỗi truy vấn tốn khoảng 5 tỉ phép nhân-cộng. Tìm kiếm xấp xỉ (các cụm IVF, mã product quantization, đồ thị HNSW) trả về phần lớn các láng giềng thật với chỉ một phần nhỏ khối lượng tính toán và bộ nhớ đó.

</details>

## Tìm hiểu thêm {#learn-more}

- [CS231n notes: Image Classification](https://cs231n.github.io/classification/): bộ phân loại nearest neighbor và kNN, kèm cách dùng validation để chọn $$k$$.
- [An Introduction to Statistical Learning](https://www.statlearning.com/), chương 2, mục 2.2.3 (bài toán phân loại, K-nearest neighbors).
- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/), chương 13 "Prototype Methods and Nearest-Neighbors".
