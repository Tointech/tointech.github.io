---
title: k-Nearest Neighbors
subtitle: "k láng giềng gần nhất"
updated: 2027-01-02
order: 4
tags: [supervised, geometry]
aliases: [kNN]
parents: [Distance Measures]
---
> **Vì sao quan trọng?** kNN (k-nearest neighbors, k láng giềng gần nhất) hoàn toàn không cần huấn luyện. Để dự đoán cho một trường hợp mới, nó tìm $$k$$ trường hợp giống nhất đã lưu và chép lại câu trả lời của chúng. Đây là một phương pháp tốt để thử đầu tiên, rồi so sánh với các mô hình phức tạp hơn. Cũng chính việc tìm những mục gần nhất này giúp tìm ra tài liệu liên quan hay ảnh tương tự trong những bộ sưu tập lớn, nơi mỗi mục được lưu thành một vector ([[Embeddings]]). Và thiết lập duy nhất của nó, $$k$$, cho thấy rõ một mô hình có thể bám dữ liệu quá sát hoặc chưa đủ sát như thế nào.

**Cần biết trước:** [[Distance Measures]] · [[Euclidean Distance]] · [[Cosine Similarity]] · [[Overfitting and Generalization]]<br>**Đọc tiếp:** [[k-Means Clustering]] · [[Embeddings]]
{: .nb-path}

## Dự đoán theo lời hàng xóm {#predict-what-your-neighbours-say}

Muốn đoán giá một căn hộ, hãy xem những căn hộ giống nó nhất (cùng quận, diện tích tương tự) rồi lấy giá trung bình của chúng. Muốn đoán một email có phải spam không, hãy tìm những email giống nó nhất mà bạn đã gán nhãn rồi theo số đông. Đó là toàn bộ quy tắc **k-nearest neighbors (kNN)**, tức k láng giềng gần nhất:

1. Mô tả mỗi trường hợp bằng một dãy số, là các đặc trưng của nó, để mỗi trường hợp trở thành một điểm. Lấy trường hợp mới $$x$$, gọi là điểm **truy vấn** (query), và tính khoảng cách từ nó tới từng điểm trong $$n$$ điểm huấn luyện đã lưu $$x_1, \dots, x_n$$.
2. Giữ lại $$k$$ điểm gần nhất. Gọi tập này là $$N_k(x)$$, vùng lân cận của $$x$$.
3. Để dự đoán một lớp (phân loại), lấy nhãn xuất hiện nhiều nhất trong $$N_k(x)$$. Để dự đoán một con số (hồi quy), lấy trung bình các giá trị đã biết $$y_i$$ của các láng giềng, với $$i$$ chạy qua $$k$$ láng giềng. Dự đoán được viết là $$\hat f(x)$$:

$$
\hat f(x) = \frac{1}{k} \sum_{i \in N_k(x)} y_i .
$$

Không có giai đoạn huấn luyện: "mô hình" chính là tập huấn luyện. Vì vậy kNN có ba tên gọi trong sách: **dựa trên mẫu** (instance-based, vì nó giữ lại các mẫu), **lười** (lazy, vì mọi công việc đợi đến khi có truy vấn) và **phi tham số** (non-parametric, vì không có một danh sách trọng số cố định nào để học).

Phép bỏ phiếu cũng cho một xác suất. Nếu 4 trong 5 láng giềng là spam, ta ước lượng xác suất spam là $$4/5 = 0.8$$. Tổng quát, ước lượng cho lớp $$c$$ là tỉ lệ láng giềng có nhãn đó, $$\hat p(c \mid x) = \frac{1}{k} \sum_{i \in N_k(x)} [y_i = c]$$, trong đó ngoặc vuông bằng 1 nếu $$y_i = c$$ và bằng 0 nếu không. Bỏ phiếu theo đa số chọn lớp có ước lượng cao nhất.

## Tính tay: phân loại một điểm {#classifying-one-point-by-hand}

Hãy phân loại điểm truy vấn $$q = (2, 2)$$ bằng năm điểm đã gán nhãn. Dùng khoảng cách đường thẳng ([[Euclidean Distance|Euclid]]): với điểm $$(4, 3)$$, các độ chênh là 2 và 1, nên khoảng cách là $$\sqrt{2^2 + 1^2} = \sqrt 5$$.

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

Câu trả lời đổi chiều hai lần khi $$k$$ tăng, nên việc chọn $$k$$ có ảnh hưởng thật sự.

Một cải tiến thường dùng là để láng giềng gần hơn có tiếng nói lớn hơn: mỗi phiếu được tính bằng 1 chia cho khoảng cách của nó tới điểm truy vấn. Với $$k = 5$$, ba điểm cam cho $$1/1 + 1/2.236 + 1/3 = 1.78$$ và hai điểm xanh cho $$1/1.414 + 1/1.414 = 1.41$$, nên câu trả lời vẫn là cam. Với $$k = 3$$, cam chỉ có điểm ở khoảng cách 1 nên được 1, so với 1.41 của xanh, nên vẫn là xanh. Đánh trọng số cũng giải quyết được hầu hết các trường hợp hòa. Khi bỏ phiếu thường, hòa có thể xảy ra khi $$k$$ chẵn, chẳng hạn 2 đều 2, hoặc khi có nhiều hơn hai lớp.

## k là nút vặn điều chỉnh năng lực mô hình {#k-is-a-capacity-knob}

**Năng lực** (capacity) của một mô hình là mức độ phức tạp của mẫu hình mà nó bám theo được ([[Overfitting and Generalization]]). Trong kNN, $$k$$ quyết định điều đó.

- **Với $$k = 1$$, năng lực cao nhất.** Hãy phân loại chính một điểm huấn luyện: láng giềng gần nhất của nó là chính nó, ở khoảng cách 0. Vậy không có lỗi nào trên tập huấn luyện (trừ khi các đầu vào giống hệt nhau mang nhãn khác nhau). Nhưng chỉ một điểm bị gán nhãn sai cũng cho câu trả lời sai với mọi truy vấn ở gần nó, và một tập huấn luyện khác sẽ cho một bản đồ khác hẳn. Đó là **phương sai cao** (high variance).
- **Với $$k = n$$, năng lực thấp nhất.** Mọi truy vấn đều có cùng $$n$$ láng giềng, nên có cùng một câu trả lời là lớp phổ biến nhất trong toàn bộ dữ liệu. Dự đoán hoàn toàn bỏ qua đầu vào. Đó là **độ chệch cao** (high bias).

Ở giữa hai thái cực này, $$k$$ lớn hơn thì lấy trung bình trên vùng lân cận rộng hơn, và đường biên giữa các lớp trơn hơn. Một quy tắc kinh nghiệm là kNN hoạt động như thể nó có khoảng $$n/k$$ tham số. Nếu chia 100 điểm thành các nhóm riêng biệt gồm $$k = 5$$ điểm, ta có 20 nhóm, mỗi nhóm có một giá trị trung bình cần ước lượng. Với $$k = 20$$ thì chỉ có 5 nhóm.

<figure class="nb-fig">
<div class="nb-widget" data-widget="knn" data-config='{"k":5,"metric":"euclidean","regions":true,"layout":"blobs"}'></div>
<figcaption>Hình 1. Thử xem: bấm vào bất kỳ đâu để phân loại điểm đó bằng cách bỏ phiếu giữa k láng giềng gần nhất của nó (các đoạn thẳng). Với k = 1, các vùng quyết định được tô màu là những hòn đảo lởm chởm quanh từng điểm (phương sai cao); kéo k lên 15 thì chúng trở nên trơn (độ chệch cao hơn). Đổi cách đo khoảng cách thì các vùng cũng đổi hình dạng.</figcaption>
</figure>

### Sự đánh đổi bias–variance trong một công thức {#the-bias-variance-trade-off-in-one-formula}

Với hồi quy kNN, ta viết được hai loại sai số này thành công thức. Giả sử có một hàm thật $$f$$, và mỗi giá trị huấn luyện bằng giá trị thật cộng một sai số ngẫu nhiên, $$y_i = f(x_i) + \varepsilon_i$$. Các sai số $$\varepsilon_i$$ (nhiễu) độc lập với nhau, có trung bình 0 và phương sai $$\sigma^2$$. Hãy tưởng tượng ta đo lại các giá trị $$y_i$$ nhiều lần tại cùng các đầu vào $$x_i$$, và mỗi lần đều tính dự đoán kNN $$\hat f(x)$$.

**Phương sai** cho biết dự đoán dao động bao nhiêu từ lần này sang lần khác. **Độ chệch** cho biết trung bình của nó, viết là $$\mathbb{E}[\hat f(x)]$$, cách sự thật $$f(x)$$ bao xa. Dự đoán bằng $$\frac{1}{k}$$ nhân với tổng của $$k$$ giá trị. Thừa số $$\frac1k$$ làm phương sai nhân với $$\frac{1}{k^2}$$, và phương sai của các sai số độc lập thì cộng lại. Khi lấy trung bình, các sai số $$\varepsilon_i$$ biến mất vì trung bình của chúng bằng 0:

$$
\operatorname{Var}[\hat f(x)] = \frac{1}{k^2} \sum_{i \in N_k(x)} \operatorname{Var}[\varepsilon_i] = \frac{1}{k^2} \cdot k \sigma^2 = \frac{\sigma^2}{k},
$$

$$
\text{bias}(x) = \mathbb{E}[\hat f(x)] - f(x) = \frac{1}{k} \sum_{i \in N_k(x)} f(x_i) - f(x) .
$$

Với $$k = 1$$, phương sai là $$\sigma^2$$, lớn ngang chính nhiễu. Với $$k = 10$$, nó nhỏ hơn mười lần. Độ chệch thường tăng theo $$k$$, vì các láng giềng thêm vào ở xa hơn và phép lấy trung bình khi đó gộp cả những giá trị của $$f$$ ở những nơi mà nó khác với $$f(x)$$.

Giá trị $$k$$ tốt nhất cân bằng hai yếu tố này. Ta không tính được nó từ các công thức trên, vì không biết $$f$$ cũng không biết $$\sigma$$. Thay vào đó, hãy thử vài giá trị, chẳng hạn 1, 3, 5, 11, 21 và 51, rồi giữ giá trị có lỗi nhỏ nhất trên những mẫu không được dùng làm láng giềng. [[Train, Validation and Test Sets|Cross-validation]] làm việc này bằng cách lần lượt để riêng từng phần khác nhau của dữ liệu. Chọn $$k$$ lẻ giúp tránh hòa phiếu khi có hai lớp.

### Nó có thể tốt đến đâu? {#how-good-can-it-get}

Trước hết là giới hạn mà không bộ phân loại nào vượt qua được. Giả sử tại một đầu vào $$x$$, 90% trường hợp là xanh và 10% là cam. Bộ phân loại tốt nhất có thể luôn trả lời xanh ở đây, và nó vẫn sai 10% số lần. Phần lỗi không thể tránh khỏi này được gọi là **lỗi Bayes** (Bayes error).

Giờ xét 1-NN (kNN với $$k = 1$$) với một tập huấn luyện rất lớn. Láng giềng gần nhất nằm gần như ngay tại $$x$$, nên nhãn của nó là xanh trong 90% trường hợp và cam trong 10%, giống hệt như nhãn của chính điểm truy vấn. 1-NN chép lại nhãn của láng giềng, và nó sai khi hai nhãn khác nhau. Hoặc láng giềng màu xanh còn điểm truy vấn màu cam, với xác suất $$0.9 \times 0.1 = 0.09$$, hoặc ngược lại, cũng 0.09. Cộng lại là 0.18, ít hơn hai lần mức không tránh được 0.10 một chút.

Điều tương tự đúng với mọi tỉ lệ. Một kết quả kinh điển của Cover và Hart (1967) nói rằng khi tập huấn luyện lớn dần, tỉ lệ lỗi của 1-NN rốt cuộc không quá **hai lần** lỗi Bayes.

Dùng nhiều láng giềng hơn sẽ xóa nốt khoảng cách còn lại. Cho $$k$$ tăng theo số điểm huấn luyện $$n$$, nhưng chậm hơn, chẳng hạn $$k = \sqrt n$$: 10 láng giềng trong 100 điểm, 1,000 láng giềng trong một triệu điểm. Khi đó phép trung bình lấy trên ngày càng nhiều điểm, nên phương sai tiến về 0. Đồng thời các láng giềng chiếm một phần ngày càng nhỏ trong toàn bộ số điểm ($$k/n$$ tiến về 0), nên chúng nằm ngày càng gần $$x$$ và độ chệch cũng tiến về 0. Khi đó tỉ lệ lỗi của kNN tiến tới lỗi Bayes.

Điều này đúng với hầu như mọi loại dữ liệu. Nhưng đó là một phát biểu về dữ liệu nhiều vô hạn. Trong thực tế cần bao nhiêu dữ liệu thì phụ thuộc rất nhiều vào số đặc trưng, như phần về lời nguyền số chiều cho thấy.

## Khoảng cách chính là mô hình {#the-distance-is-the-model}

kNN không có trọng số nào để học. Những trường hợp nào được coi là "giống nhau" chỉ do các đặc trưng bạn đưa vào và [[Distance Measures|khoảng cách]] bạn chọn quyết định. Chính hai lựa chọn này quyết định nó dự đoán tốt đến đâu.

**Chuẩn hóa thang đo các đặc trưng.** Với các con số thô, đặc trưng có miền giá trị lớn nhất gần như một mình quyết định. So sánh hai người có thu nhập chênh nhau 1,000 đô la và tuổi chênh nhau 40 năm. Khoảng cách giữa họ là $$\sqrt{1000^2 + 40^2} = 1000.8$$, nên 40 năm gần như không có tác dụng, và "gần nhất" có nghĩa là "thu nhập tương tự". Để tránh điều này, hãy chuẩn hóa từng đặc trưng trước: trừ đi trung bình rồi chia cho độ lệch chuẩn của nó, để mọi đặc trưng đều có trung bình 0 và phương sai 1. Chỉ tính trung bình và độ lệch chuẩn trên dữ liệu huấn luyện, vì dữ liệu kiểm tra phải được giữ kín.

**Chọn khoảng cách.** Khoảng cách Euclid so sánh vị trí. [[Cosine Similarity|Khoảng cách cosine]] chỉ so sánh hướng của hai vector và bỏ qua độ dài. Nó thường hợp với văn bản. Nếu một tài liệu được mô tả bằng số lần xuất hiện của các từ, một tài liệu dài và một tài liệu ngắn cùng chủ đề có vector dài ngắn rất khác nhau nhưng hướng tương tự, và chúng nên là láng giềng của nhau. Đây cũng là lựa chọn thông thường cho [[Embeddings]], các vector mà một mạng nơ-ron tính ra cho từ, văn bản hay ảnh.

**Đặc trưng không liên quan gây hại.** Mọi đặc trưng đều góp vào khoảng cách, dù nó có liên quan gì đến nhãn hay không. Giả sử một đặc trưng đã chuẩn hóa giúp dự đoán nhãn, và bạn thêm 20 đặc trưng đã chuẩn hóa nhưng toàn là nhiễu. Tính trung bình, mỗi đặc trưng trong 21 đặc trưng đóng góp như nhau vào bình phương khoảng cách, nên đặc trưng hữu ích chỉ chiếm $$1/21$$, khoảng 5%. Khi đó các láng giềng được chọn gần như ngẫu nhiên. Vì vậy hãy chỉ dùng những đặc trưng có liên quan đến nhãn, hoặc để một mô hình tính ra các đặc trưng mà trong đó những trường hợp cùng nhãn nằm gần nhau.

Hình 2 cho thấy điều gì xảy ra khi các đặc trưng là giá trị điểm ảnh thô của một bức ảnh. Các ảnh lấy từ CIFAR-10, một bộ dữ liệu gồm các ảnh nhỏ thuộc mười lớp. Chúng được đặt sao cho các ảnh nằm gần nhau trên trang có khoảng cách L2 (Euclid) nhỏ giữa các giá trị điểm ảnh. Các láng giềng giống nhau về màu sắc tổng thể và nền (trời xanh, cỏ xanh, cảnh tối), nhưng thường không giống nhau về vật trong ảnh. Vì vậy một bộ phân loại kNN trên điểm ảnh thô chủ yếu bỏ phiếu theo nền ảnh.

<figure class="nb-fig">
<img src="/assets/img/notebook/k-nearest-neighbors-cifar10-pixel-tsne.jpg" alt="Vài trăm ảnh thu nhỏ CIFAR-10 (ô tô, xe tải, tàu thủy, máy bay, ngựa, chó, mèo, chim, ếch) xếp thành một đám mây hai chiều trên nền đen. Các ảnh có màu tương tự nằm cạnh nhau: ảnh sáng và có màu trời xanh ở một khu, cảnh ngoài trời xanh lá ở khu khác, ảnh tối ở một khu khác nữa, với các lớp đối tượng khác nhau trộn lẫn trong mỗi khu." width="640" loading="lazy">
<figcaption>Hình 2. Các ảnh CIFAR-10 được sắp xếp trên trang bằng t-SNE, một phương pháp đặt các điểm vào hai chiều sao cho những láng giềng gần vẫn ở gần nhau, ở đây là theo khoảng cách L2 giữa các điểm ảnh. Hãy nhìn vào bất kỳ mảng nhỏ nào: nó trộn lẫn ô tô, động vật và máy bay có chung tông màu hoặc nền, đúng là những thứ mà một bộ phân loại kNN trên điểm ảnh thô sẽ coi là "giống nhau".
<span class="nb-credit">Nguồn: Andrej Karpathy, <a href="https://cs231n.github.io/classification/">CS231n: Image Classification</a>, "k-Nearest Neighbor Classifier". MIT.</span></figcaption>
</figure>

### Lời nguyền số chiều (curse of dimensionality) {#the-curse-of-dimensionality}

Số đặc trưng còn được gọi là số **chiều**, $$d$$. Khi $$d$$ lớn, ngay cả những điểm gần nhất cũng ở xa. Bắt đầu với $$d = 2$$: các điểm rải đều trong một hình vuông cạnh 1. Một hình vuông nhỏ hơn phải lớn đến đâu để chứa 1% số điểm? Nó cần 1% diện tích, nên cạnh của nó là 0.1, vì $$0.1 \times 0.1 = 0.01$$. Khi đó các láng giềng bên trong chênh nhau không quá một phần mười miền giá trị của mỗi đặc trưng.

Trong khối lập phương ($$d = 3$$), cạnh phải là 0.22, vì $$0.22^3 \approx 0.01$$. Trong $$d$$ chiều, thể tích bằng cạnh nhân với chính nó $$d$$ lần. Vậy để chứa một tỉ lệ $$r$$ của dữ liệu, cạnh phải bằng căn bậc $$d$$ của $$r$$, viết là $$r^{1/d}$$. Với 1%, tức $$r = 0.01$$:

| Số chiều $$d$$ | Cạnh cần có để chứa 1% dữ liệu |
| --- | --- |
| 2 | 0.10 |
| 3 | 0.22 |
| 10 | 0.63 |
| 100 | 0.95 |

Trong 100 chiều, một chiếc hộp chứa 1% số điểm trải 95% miền giá trị của mọi đặc trưng. Các "láng giềng" trong đó có thể rất khác điểm truy vấn, nên trung bình của chúng có độ chệch lớn.

Các khoảng cách cũng **tập trung**: chúng trở nên gần bằng nhau. Rải đều ngẫu nhiên 1,000 điểm, chọn một điểm truy vấn ngẫu nhiên, rồi chia khoảng cách lớn nhất từ nó tới một điểm cho khoảng cách nhỏ nhất. Tỉ số này vào khoảng 70 khi $$d = 2$$, 3.7 khi $$d = 10$$, 1.4 khi $$d = 100$$ và 1.1 khi $$d = 1000$$ (trung vị qua nhiều lần mô phỏng). Ở mức 1.1, điểm xa nhất chỉ xa hơn điểm gần nhất 10%. Khi đó, "gần nhất" gần như không nói lên điều gì về sự giống nhau.

Lý do là các số hạng bù trừ cho nhau. Bình phương khoảng cách cộng $$d$$ số hạng độc lập, mỗi đặc trưng một số hạng. Trung bình của nó tăng tỉ lệ với $$d$$. Độ lệch điển hình so với trung bình (độ lệch chuẩn) chỉ tăng tỉ lệ với $$\sqrt d$$, vì các số hạng lớn và nhỏ triệt tiêu bớt nhau. Vì vậy so với trung bình, độ lệch này nhỏ dần khi $$d$$ tăng. Với hai điểm ngẫu nhiên trong một khối lập phương cạnh 1, nó bằng 37% trung bình khi $$d = 10$$, 12% khi $$d = 100$$ và 4% khi $$d = 1000$$.

Những con số này ứng với các điểm rải đều khắp không gian. Dữ liệu thực tế thì không như vậy. Một bức ảnh có thể có hàng triệu điểm ảnh, nhưng hầu như mọi cách chọn ngẫu nhiên các giá trị điểm ảnh đều trông như nhiễu chứ không giống ảnh chụp, nên ảnh thật chỉ chiếm một phần rất nhỏ của không gian. Một mạng nơ-ron có thể mô tả một bức ảnh như vậy bằng một vector ngắn hơn nhiều, gọi là [[Embeddings|embedding]] của nó, trong đó các ảnh có nội dung giống nhau nằm gần nhau. Đó là lý do kNN cho kết quả kém trên điểm ảnh thô (bài giảng CS231n minh họa điều này trên CIFAR-10) và tốt hơn nhiều trên embedding của một mạng được huấn luyện tốt.

## Chi phí và tìm kiếm xấp xỉ {#cost-and-approximate-search}

Huấn luyện không tốn gì, nhưng mỗi dự đoán đều tốn kém. Cách làm trực tiếp, gọi là vét cạn (brute force), tính khoảng cách tới cả $$n$$ điểm. Mỗi khoảng cách cần khoảng $$d$$ phép nhân và cộng, nên một truy vấn tốn khoảng $$n \cdot d$$ phép như vậy, và phải lưu trữ cả $$n$$ điểm. Lấy một triệu embedding, mỗi cái gồm 768 con số. Ở dạng float32, mỗi số chiếm 4 byte, tổng cộng là $$10^6 \times 768 \times 4$$ byte $$\approx 3.1$$ GB. Một truy vấn cần $$10^6 \times 768$$, tức 768 triệu, phép nhân-cộng. Một GPU làm việc này nhanh chóng cho một truy vấn, nhưng một dịch vụ có hàng nghìn truy vấn mỗi giây cần gấp hàng nghìn lần như thế.

**Khi $$d$$ nhỏ**, việc tìm kiếm có thể bỏ qua hầu hết các điểm mà vẫn chính xác. **k-d tree** hay ball tree chia sẵn không gian thành các vùng lồng nhau. Nếu cả một vùng nằm xa hơn điểm tốt nhất đã tìm được thì không cần kiểm tra gì bên trong nó. Cho đến khoảng 10 đến 20 chiều, thời gian truy vấn khi đó chỉ tăng theo logarit của $$n$$: dữ liệu tăng gấp đôi thì chỉ thêm khoảng một bước. Ở số chiều cao hơn, mọi khoảng cách đều xấp xỉ nhau, nên hầu như không vùng nào bỏ qua được, và việc tìm kiếm không nhanh hơn vét cạn.

**Khi $$d$$ lớn**, người ta dùng **tìm láng giềng gần nhất xấp xỉ** (approximate nearest-neighbor search, ANN). Nó tìm ra phần lớn các láng giềng thật, không phải lúc nào cũng đủ, trong một phần nhỏ thời gian. Ba cách thường dùng:

- **Inverted file (IVF)**: trước hết chia các điểm đã lưu thành những nhóm điểm gần nhau bằng [[k-Means Clustering|k-means]], một phương pháp tìm ra các nhóm như vậy cùng tâm của chúng. Với một truy vấn, chỉ tìm trong vài nhóm có tâm gần nó nhất.
- **Product quantization**: lưu một phiên bản thô của mỗi vector. Cắt nó thành các đoạn ngắn, rồi thay mỗi đoạn bằng số thứ tự của mục giống nó nhất trong một danh sách nhỏ gồm các đoạn điển hình (gọi là codebook). Chẳng hạn, cắt 768 số thành 96 đoạn, mỗi đoạn 8 số, và dùng các danh sách 256 mục. Mỗi số thứ tự vừa trong 1 byte, nên một vector chiếm 96 byte thay vì $$768 \times 4 = 3072$$, ít hơn 32 lần. Khoảng cách sau đó được ước lượng từ các bảng tính sẵn.
- **Chỉ mục đồ thị**, chẳng hạn HNSW (hierarchical navigable small world): nối mỗi điểm với một số láng giềng của nó. Với một truy vấn, bắt đầu từ một điểm nào đó rồi liên tục chuyển sang điểm được nối nào gần truy vấn nhất.

Thư viện FAISS có cả ba cách này, và các cơ sở dữ liệu vector, nơi lưu trữ và tìm kiếm embedding, dựa vào những phương pháp như vậy. Đây là cách [[Retrieval-Augmented Generation]] tìm ra những đoạn văn giống câu hỏi nhất trong hàng triệu đoạn để đưa cho một mô hình ngôn ngữ: đó là một truy vấn kNN trên các embedding, thường dùng độ tương đồng cosine. Chất lượng của tìm kiếm xấp xỉ được đo bằng **recall@k**: tỉ lệ trong số $$k$$ láng giềng gần nhất thật mà nó trả về. Nếu nó tìm được 9 trong 10 láng giềng thật thì recall@10 là 0.9. Tìm trong nhiều nhóm hơn hay qua nhiều liên kết hơn làm tăng recall nhưng giảm số truy vấn xử lý được mỗi giây.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Các cặp huấn luyện $$(x, y)$$ là $$(1, 2), (4, 6), (6, 8), (7, 9), (10, 20)$$. Hồi quy kNN dự đoán gì tại $$x = 4.6$$ với $$k = 1$$ và với $$k = 3$$?</summary>

Khoảng cách từ $$4.6$$ đến các đầu vào $$1, 4, 6, 7, 10$$ là $$3.6, 0.6, 1.4, 2.4, 5.4$$. Với $$k = 1$$, đầu vào gần nhất là $$x = 4$$, nên dự đoán giá trị của nó, $$y = 6$$. Với $$k = 3$$, ba đầu vào gần nhất là $$x = 4, 6, 7$$ có giá trị $$6, 8, 9$$, nên dự đoán trung bình của chúng, $$(6 + 8 + 9)/3 = 7.67$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">1-NN có lỗi huấn luyện bằng 0 trên hầu như mọi tập dữ liệu. Vì sao điều đó không nói gì về chất lượng của nó trên các điểm mới?</summary>

Mỗi điểm huấn luyện là láng giềng gần nhất của chính nó, nên với một điểm huấn luyện, 1-NN chỉ tra lại nhãn đã lưu. Lỗi huấn luyện của nó vẫn bằng 0 ngay cả khi mọi nhãn đều ngẫu nhiên. Trên các điểm mới, nó chép nhãn của đúng một láng giềng, kể cả nhãn sai, nên lỗi ở đó có thể cao. Phải đo lỗi này trên dữ liệu không nằm trong số các điểm đã lưu (xem [k là nút vặn điều chỉnh năng lực mô hình](#k-is-a-capacity-knob)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với phương sai nhiễu $$\sigma^2 = 4$$, cần $$k$$ lớn đến đâu để phương sai của dự đoán hồi quy kNN không quá 0.25, và phải trả giá gì?</summary>

Phương sai bằng $$\sigma^2/k$$, nên $$4/k \le 0.25$$ cho $$k \ge 16$$. Cái giá thường là độ chệch lớn hơn: láng giềng thứ 16 ở xa điểm truy vấn $$x$$ hơn láng giềng thứ nhất, nên phép lấy trung bình gộp cả những giá trị của hàm thật $$f$$ ở những nơi nó khác với $$f(x)$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"Thêm đặc trưng chỉ có thể giúp kNN, vì khoảng cách có thêm thông tin." Câu này có đúng không?</summary>

Không. Mọi đặc trưng đều góp vào khoảng cách dù có dự đoán được nhãn hay không, nên các đặc trưng không liên quan nhấn chìm các đặc trưng hữu ích và làm các láng giềng gần như ngẫu nhiên. Ở số chiều cao, các khoảng cách còn tập trung lại, nên điểm gần nhất chỉ gần hơn điểm xa nhất một chút (xem [Lời nguyền số chiều](#the-curse-of-dimensionality)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn muốn tìm láng giềng gần nhất chính xác trong 10 triệu embedding 512 chiều dạng float32. Các vector này chiếm bao nhiêu bộ nhớ, và vì sao các cơ sở dữ liệu vector không tìm kiếm chúng bằng cách vét cạn?</summary>

Mỗi số float32 chiếm 4 byte, nên các vector chiếm $$10^7 \times 512 \times 4$$ byte $$\approx 20.5$$ GB. Một truy vấn vét cạn tính 10 triệu khoảng cách, mỗi khoảng cách 512 phép nhân-cộng, tổng cộng khoảng 5 tỉ phép. Tìm kiếm xấp xỉ trả về phần lớn các láng giềng thật với chỉ một phần nhỏ khối lượng tính toán đó: IVF chỉ tìm trong vài nhóm, còn HNSW đi theo các liên kết thay vì kiểm tra mọi điểm. Product quantization còn tiết kiệm cả bộ nhớ, vì nó lưu các mã ngắn thay cho toàn bộ vector.

</details>

## Tìm hiểu thêm {#learn-more}

- [CS231n notes: Image Classification](https://cs231n.github.io/classification/): bộ phân loại nearest neighbor và kNN, kèm cách dùng validation để chọn $$k$$.
- [An Introduction to Statistical Learning](https://www.statlearning.com/), chương 2, mục 2.2.3 (bài toán phân loại, K-nearest neighbors).
- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/), chương 13 "Prototype Methods and Nearest-Neighbors".
