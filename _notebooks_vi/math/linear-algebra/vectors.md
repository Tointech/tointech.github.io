---
title: Vectors
updated: 2027-01-02
order: 1
tags: [linear-algebra]
---

> **Vì sao quan trọng?** Mọi đầu vào mà mô hình nhìn thấy, mọi con số nó học được và mọi kết quả nó tính ra dọc đường đều được lưu trong các vector. Vector là một dãy số. Ảnh, câu văn hay hồ sơ người dùng đều được biến thành vector trước khi việc học bắt đầu. Những thứ giống nhau thường trở thành những vector nằm gần nhau.

**Cần biết trước:** không cần gì — bắt đầu từ đây<br>**Đọc tiếp:** [[Dot Product and Norms]] · [[Matrices]] · [[Embeddings]]
{: .nb-path}

## Vector là gì? {#what-is-a-vector}

Bạn có thể xem vector là một mũi tên hoặc một dãy số. Cả hai cách nhìn đều thường gặp trong học máy.

- **Một mũi tên.** Vector trong mặt phẳng là một mũi tên đi từ gốc tọa độ đến một điểm. Nó có hướng và có độ dài. Cộng hai vector nghĩa là đi theo mũi tên thứ nhất rồi đi tiếp theo mũi tên thứ hai.
- **Một danh sách đặc trưng.** Một ngôi nhà có thể được mô tả bằng (diện tích sàn 120 m², 3 phòng ngủ, 15 năm tuổi). Đó là một vector gồm 3 con số, gọi là các **thành phần** của nó. Vector trong học máy thường dài hơn nhiều. Chẳng hạn, mô hình ngôn ngữ BERT mô tả mỗi mẩu văn bản, cỡ một từ, bằng 768 con số. Không ai vẽ được một mũi tên có 768 thành phần, nhưng ta cộng và nhân những vector như vậy giống hệt như với vector ngắn.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/vectors.svg" alt="" width="120" height="84">
<div markdown="1">

**Hai chặng đi bộ.** Bạn đi 3 bước về phía đông và 1 bước về phía bắc. Sau đó đi tiếp 1 bước về phía đông và 2 bước về phía bắc. Nếu đi chặng thứ hai trước, bạn có tới một chỗ khác không?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="vectors" data-config='{"a":[3,1],"b":[1,2],"show":"sum","play":"walk"}'></div>
<figcaption>Bấm nút Đi. Chấm xanh lá đi theo a = (3, 1), rồi theo một bản sao của b = (1, 2). Nó tới a + b = (4, 3). Sau đó hãy kéo đầu các mũi tên để thử những chặng đường khác.</figcaption>
</figure>

Bạn thấy gì?

- **Thứ tự không quan trọng.** Đi theo a rồi b, hay theo b rồi a: các đường nét đứt gặp nhau tại cùng một điểm.
- **Các con số chỉ việc cộng lại.** 3 + 1 = 4 bước về phía đông, 1 + 2 = 3 bước về phía bắc.
- **Đi vòng không bao giờ ngắn hơn.** Mũi tên thẳng từ điểm đầu đến điểm cuối không bao giờ dài hơn tổng hai chặng. Nó chỉ dài bằng khi hai chặng đi cùng một hướng.

Mũi tên trong mặt phẳng có 2 thành phần, nên ta nói nó có 2 **chiều**. Phần lớn những gì bạn học được từ chúng vẫn đúng với vector 768 chiều, vì công thức tính độ dài và góc vẫn như cũ. Nhưng ở đó cũng có những điểm khác. Chẳng hạn, hai mũi tên chỉ theo hai hướng ngẫu nhiên hầu như luôn gần vuông góc với nhau ([[Dot Product and Norms]]), và các điểm ngẫu nhiên cách nhau những khoảng gần như bằng nhau ([[Euclidean Distance]]).

## Cách viết một vector {#writing-a-vector-down}

Một vector có $$n$$ thành phần thực được viết là

$$
\mathbf{x} = (x_1, x_2, \dots, x_n) \in \mathbb{R}^n .
$$

Ta đọc từng phần một, lấy chặng đi bộ $$(3, 1)$$ làm ví dụ:

- $$\mathbf{x}$$, in đậm, là tên của cả vector.
- $$x_1$$ là thành phần thứ nhất, ở đây là 3, và $$x_2$$ là thành phần thứ hai, ở đây là 1.
- $$n$$ là số thành phần, ở đây là 2. Đó chính là số chiều của vector.
- $$\mathbb{R}$$ là tập các số thực, tức những con số thông thường như 3, −1 hay 0.5. Vậy $$\in \mathbb{R}^n$$ nghĩa là "là một dãy gồm $$n$$ số thực".

Các thành phần có thể viết từ trên xuống hoặc từ trái sang. Trong toán, vector thường được viết thành một **cột**, còn cùng các số đó xếp thành hàng được viết là $$\mathbf{x}^\top$$, gọi là **chuyển vị** (transpose):

$$
\mathbf{x} = \begin{bmatrix} 3 \\ 1 \end{bmatrix}, \qquad \mathbf{x}^\top = \begin{bmatrix} 3 & 1 \end{bmatrix} .
$$

Điều này chỉ bắt đầu quan trọng khi ta nhân vector với [[Matrices|ma trận]].

**Trong code.** NumPy và PyTorch phân biệt ba trường hợp qua **shape**: một dãy 2 số thông thường có shape `(2,)`, một cột có shape `(2, 1)` và một hàng có shape `(1, 2)`. Trộn lẫn chúng sẽ cho kết quả sai mà không báo lỗi. Giả sử bạn muốn tính $$(3, 1) - (1, 2) = (2, -1)$$, nhưng vector thứ hai lại được lưu thành một cột. Khi đó NumPy lấy từng thành phần của vector thứ nhất trừ đi từng thành phần của vector thứ hai, và bạn nhận được bốn số thay vì hai:

$$
\begin{bmatrix} 3 - 1 & 1 - 1 \\ 3 - 2 & 1 - 2 \end{bmatrix} = \begin{bmatrix} 2 & 0 \\ 1 & -1 \end{bmatrix} .
$$

Việc tự động kéo giãn shape như vậy gọi là **broadcasting**. Nó có ích khi bạn cần, nên hãy kiểm tra shape mỗi khi kết quả trông lạ.

## Cộng và nhân với số {#adding-and-scaling}

Trong học máy, hai phép toán cơ bản trên vector được dùng nhiều nhất. Hãy lấy lại hai chặng đi bộ trong hình, $$\mathbf{a} = (3, 1)$$ và $$\mathbf{b} = (1, 2)$$.

**Phép cộng.** Cộng hai thành phần thứ nhất với nhau, rồi hai thành phần thứ hai với nhau:

$$
\mathbf{a} + \mathbf{b} = (3 + 1,\ 1 + 2) = (4, 3) .
$$

Với mũi tên, điều này nghĩa là đặt gốc của $$\mathbf{b}$$ vào đầu mũi tên $$\mathbf{a}$$. Chỉ có thể cộng hai vector có cùng số thành phần.

**Nhân với một số.** Nhân mọi thành phần với số đó:

$$
2\mathbf{a} = (2 \cdot 3,\ 2 \cdot 1) = (6, 2) .
$$

Mũi tên giữ nguyên hướng và dài gấp đôi. Số âm còn làm nó quay ngược lại: $$-1 \cdot \mathbf{a} = (-3, -1)$$ chỉ theo hướng ngược lại. Con số đem nhân được gọi là **số vô hướng** (scalar).

**Kết hợp cả hai.** Để tính $$2\mathbf{a} - \mathbf{b}$$, trước hết nhân đôi $$\mathbf{a}$$, rồi trừ $$\mathbf{b}$$ theo từng thành phần: $$(6, 2) - (1, 2) = (5, 0)$$.

Với các vector có $$n$$ thành phần và một số $$c$$, quy tắc vẫn như vậy:

$$
\mathbf{a} + \mathbf{b} = (a_1 + b_1, \dots, a_n + b_n), \qquad c\,\mathbf{a} = (c\,a_1, \dots, c\,a_n) .
$$

**Vị trí và bước đi.** Cùng những con số ấy có thể mang hai nghĩa. $$(3, 1)$$ có thể là một vị trí, "cách nhà ga 3 về phía đông và 1 về phía bắc", hoặc một bước đi, "từ chỗ đang đứng, đi 3 về phía đông và 1 về phía bắc". Cộng một bước đi vào một vị trí thì được một vị trí mới. Cộng hai vị trí, chẳng hạn vị trí của hai ngôi nhà, thường không có nghĩa gì.

## Tổ hợp tuyến tính {#linear-combinations}

Nhân một vài vector với các con số rồi cộng kết quả lại, ta được một **tổ hợp tuyến tính** (linear combination). Bạn vừa tính một tổ hợp như vậy: $$2\mathbf{a} - \mathbf{b}$$ nhân $$\mathbf{a}$$ với 2 và nhân $$\mathbf{b}$$ với −1. Dạng tổng quát là $$c_1 \mathbf{a} + c_2 \mathbf{b}$$, trong đó $$c_1$$ và $$c_2$$ là hai số bất kỳ.

Trung bình cũng là một tổ hợp tuyến tính. Trung bình của hai chặng đi bộ là $$0.5\,\mathbf{a} + 0.5\,\mathbf{b} = (1.5, 0.5) + (0.5, 1) = (2, 1.5)$$.

**Một nơ-ron** cũng làm kiểu tính toán này. Nơ-ron là đơn vị cơ bản của một [[Neural Networks|mạng nơ-ron]]. Nó nhận một dãy số, nhân mỗi số với một con số riêng, gọi là **trọng số** (weight), rồi cộng các kết quả lại. Giả sử nó nhận $$\mathbf{a} = (3, 1)$$ và các trọng số của nó là $$\mathbf{w} = (0.5, -1)$$:

| Đầu vào | Trọng số | Đầu vào nhân trọng số |
| --- | --- | --- |
| 3 | 0.5 | 1.5 |
| 1 | −1 | −1 |
| | **Tổng** | **0.5** |

Trọng số cho biết mỗi đầu vào quan trọng đến đâu, và theo chiều nào. Ở đây đầu vào thứ nhất đẩy tổng lên, còn đầu vào thứ hai kéo tổng xuống. Sau đó nơ-ron thường đưa tổng này qua thêm một hàm nữa, được giải thích trong [[Activation Functions]].

Các phép toán này vẫn dùng y nguyên cho những vector dài đến mức không thể vẽ. Hình 1 coi những ảnh nhỏ chụp chữ số viết tay là các vector, mỗi vector có 64 thành phần.

<figure class="nb-fig">
<img src="/assets/img/notebook/vectors-digits.png" alt="Ba ô hình. a: một ảnh nhỏ 8 x 8 pixel của chữ số 3 viết tay, bên dưới là biểu đồ cột của chính 64 giá trị pixel đó theo thứ tự đọc, mỗi giá trị từ 0 đến 16, chia thành các nhóm tám giá trị cách nhau bởi vạch xám. b: hai hàng trên là ảnh trung bình của từng lớp chữ số 0 đến 9, mỗi ảnh hơi nhòe nhưng vẫn nhận ra được chữ số, kèm số ảnh đã lấy trung bình (174 đến 183); hàng dưới là năm ảnh pha trộn: chữ số 3 ở ô a, điểm giữa của nó và chữ số 3 trung bình, chữ số 3 trung bình, điểm giữa của chữ số 3 trung bình và chữ số 8 trung bình, và chữ số 8 trung bình. c: histogram khoảng cách từ chữ số 3 ở ô a đến mọi ảnh khác; các chữ số 3 khác (màu xanh) nằm ở khoảng cách nhỏ hơn, phần lớn từ 20 đến 40, so với các chữ số còn lại (màu xám), phần lớn từ 40 đến 60." loading="lazy">
<figcaption>Hình 1. Một ảnh chữ số là một danh sách 64 con số. (a) Đọc các điểm ảnh theo từng hàng ta được vector. (b) Trung bình và pha trộn của các ảnh vẫn là ảnh. (c) Những thứ giống nhau là những vector gần nhau: các số 3 khác nằm gần số 3 này hơn các chữ số còn lại. <a href="#figure-1-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Optical Recognition of Handwritten Digits (Alpaydin và Kaynak), UCI Machine Learning Repository, CC BY 4.0 (bản đi kèm scikit-learn). Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Độ dài và bất đẳng thức tam giác {#length-and-the-triangle-inequality}

Mũi tên $$\mathbf{a} = (3, 1)$$ dài bao nhiêu? Đi 3 bước về phía đông và 1 bước về phía bắc tạo thành hai cạnh góc vuông của một tam giác vuông, còn mũi tên là cạnh huyền. Định lý Pythagoras cho ta độ dài:

$$
\lVert \mathbf{a} \rVert = \sqrt{3^2 + 1^2} = \sqrt{10} \approx 3.16 .
$$

Hai cặp gạch đứng nghĩa là "độ dài của". Độ dài còn được gọi là **chuẩn Euclid** (Euclidean norm). Với $$n$$ thành phần, ta bình phương tất cả, cộng lại, rồi lấy căn bậc hai:

$$
\lVert \mathbf{x} \rVert = \sqrt{x_1^2 + x_2^2 + \dots + x_n^2}.
$$

Giờ ta có thể kiểm tra đường vòng trong hình bằng con số:

- Chặng thứ nhất có độ dài $$\lVert \mathbf{a} \rVert \approx 3.16$$.
- Chặng thứ hai, $$\mathbf{b} = (1, 2)$$, có độ dài $$\sqrt{1^2 + 2^2} = \sqrt{5} \approx 2.24$$.
- Tổng cộng là $$3.16 + 2.24 = 5.40$$ bước.
- Đường thẳng, $$\mathbf{a} + \mathbf{b} = (4, 3)$$, có độ dài $$\sqrt{4^2 + 3^2} = \sqrt{25} = 5$$, ngắn hơn.

Điều này đúng với mọi cặp vector và được gọi là **bất đẳng thức tam giác**:

$$
\lVert \mathbf{a} + \mathbf{b} \rVert \le \lVert \mathbf{a} \rVert + \lVert \mathbf{b} \rVert .
$$

## Vector trong phần còn lại của notebook {#vectors-in-the-rest-of-the-book}

- [[Embeddings]] biến từ, token và các mục dữ liệu thành vector, sao cho những mục có nghĩa giống nhau nằm gần nhau.
- [[Dot Product and Norms]] đo mức độ cùng hướng của hai vector và độ dài của chúng; [[Euclidean Distance]] và [[Cosine Similarity]] được xây dựng trên đó.
- [[Linear Regression]] lưu các đặc trưng đầu vào và các trọng số dưới dạng vector, rồi dự đoán bằng một tổ hợp tuyến tính.
- [[Gradient Descent]] huấn luyện một mô hình. Nó giữ mọi con số mà mô hình học trong một vector dài, rồi cải thiện chúng bằng cách cộng thêm một vector nhỏ đã nhân với số, lặp đi lặp lại.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với $$\mathbf{a} = (2, -1, 2)$$ và $$\mathbf{b} = (1, 0, 3)$$, hãy tính $$3\mathbf{a} - 2\mathbf{b}$$ và độ dài của nó.</summary>

$$3\mathbf{a} = (6, -3, 6)$$ và $$2\mathbf{b} = (2, 0, 6)$$, nên $$3\mathbf{a} - 2\mathbf{b} = (4, -3, 0)$$. Độ dài của nó là $$\sqrt{16 + 9 + 0} = 5$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một nơ-ron có trọng số $$\mathbf{w} = (2, -1, 0.5)$$ và nhận đầu vào $$\mathbf{x} = (1, 4, 6)$$. Trước hàm kích hoạt, nó tính tổ hợp tuyến tính nào?</summary>

$$2 \cdot 1 + (-1) \cdot 4 + 0.5 \cdot 6 = 2 - 4 + 3 = 1$$: mỗi thành phần đầu vào được nhân với trọng số của nó rồi cộng tất cả lại (xem [Tổ hợp tuyến tính](#linear-combinations)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Hai vector có độ dài 3 và 4. $$\lVert \mathbf{a} + \mathbf{b} \rVert$$ có thể nhận những giá trị nào?</summary>

Bất kỳ giá trị nào từ 1 đến 7. Bất đẳng thức tam giác chặn trên ở $$3 + 4 = 7$$, đạt được khi hai mũi tên cùng hướng; giá trị nhỏ nhất, $$4 - 3 = 1$$, xảy ra khi chúng ngược hướng. Hai mũi tên vuông góc cho $$\sqrt{9 + 16} = 5$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong NumPy, `a` có shape `(3,)` và `b` có shape `(3, 1)`. Bạn viết `a - b` và chờ đợi hiệu của hai vector. Bạn nhận được gì?</summary>

Một ma trận $$3 \times 3$$, mà không có lỗi nào: broadcasting ghép từng phần tử của `b` với từng phần tử của `a`. Mảng độ dài 3, vector cột và vector hàng là những đối tượng khác nhau trong code, nên hãy kiểm tra shape (hoặc đưa cả hai về cùng shape) trước khi kết hợp các vector.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một ảnh xám $$28 \times 28$$ được lưu dưới dạng vector. Vector đó có bao nhiêu chiều, và trung bình của 100 vector như vậy là gì?</summary>

Nó có $$28 \cdot 28 = 784$$ thành phần. Trung bình, $$\tfrac{1}{100}(\mathbf{x}_1 + \dots + \mathbf{x}_{100})$$, là một tổ hợp tuyến tính với mọi trọng số bằng $$\tfrac1{100}$$, tính theo từng pixel, nên nó lại là một ảnh $$28 \times 28$$, giống các ảnh trung bình của từng lớp trong Hình 1.

</details>

## Tìm hiểu thêm {#learn-more}

- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): chương 1 "Vectors, what even are they?" và chương 2 "Linear combinations, span, and basis vectors".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 2 (Linear Algebra), mục 2.4 về không gian vector.
- [Deep Learning book](https://www.deeplearningbook.org/): chương 2, mục 2.1 (số vô hướng, vector, ma trận và tensor).
- [Introduction to Linear Algebra (Strang)](https://math.mit.edu/~gs/linearalgebra/): chương 1, "Vectors and Matrices" (trong ấn bản thứ 5 là "Introduction to Vectors").

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Hình 1: toàn bộ số đo.** Vector có 64 thành phần: 1797 chữ số viết tay đi kèm scikit-learn, mỗi chữ số là một ảnh xám 8 × 8. (a) Một bức ảnh là một danh sách số: đọc các pixel lần lượt từng hàng, chữ số 3 trở thành x ∈ ℝ⁶⁴, có độ dài ‖x‖ = 54.3.

(b) Phép cộng và phép nhân với số được thực hiện theo từng thành phần, nên trung bình hay pha trộn của các ảnh vẫn là ảnh. Mỗi trung bình lớp mₖ = (1/n)(x₁ + … + xₙ) là một tổ hợp tuyến tính với mọi trọng số bằng 1/n. Hàng dưới cùng di chuyển dọc theo các đường thẳng trong ℝ⁶⁴: từ x đến chữ số 3 trung bình, rồi đến chữ số 8 trung bình.

(c) Những thứ giống nhau trở thành những vector gần nhau. Các chữ số 3 khác nằm gần x hơn (khoảng cách trung vị 32.9) so với các chữ số còn lại (trung vị 47.4), và với 98.8% số ảnh, ảnh gần nó nhất (không kể chính nó) là cùng một chữ số.

</div>
