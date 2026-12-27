---
title: Vectors
updated: 2026-12-27
order: 1
tags: [linear-algebra]
---

> **Vì sao quan trọng?** Mọi đầu vào mà mô hình nhìn thấy, mọi tham số nó học và mọi trạng thái ẩn nó tính ra đều được lưu dưới dạng một dãy số — một vector. Một bức ảnh, một câu văn, một hồ sơ người dùng: trước khi việc học bắt đầu, tất cả đều được biến thành vector, và "những thứ giống nhau" trở thành "những vector nằm gần nhau".

**Cần biết trước:** không cần gì — bắt đầu từ đây<br>**Đọc tiếp:** [[Dot Product and Norms]] · [[Matrices]] · [[Embeddings]]
{: .nb-path}

## Hai cách hình dung: mũi tên và danh sách đặc trưng {#two-pictures-an-arrow-and-a-list-of-features}

Có hai cách hình dung một vector, và học máy dùng cả hai liên tục.

- **Một mũi tên.** Vector trong mặt phẳng là một mũi tên đi từ gốc tọa độ đến một điểm. Nó có hướng và có độ dài. Cộng hai vector nghĩa là đi theo mũi tên thứ nhất rồi đi tiếp theo mũi tên thứ hai.
- **Một danh sách đặc trưng.** Một ngôi nhà có thể được mô tả bằng (diện tích sàn 120 m², 3 phòng ngủ, 15 năm tuổi). Đó là một vector có 3 thành phần. Không ai vẽ một mũi tên 768 chiều, nhưng các phép tính thì giống hệt như trong 2 chiều.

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
- **Đi vòng không bao giờ ngắn hơn.** ‖a + b‖ không bao giờ vượt quá ‖a‖ + ‖b‖. Hai giá trị chỉ bằng nhau khi hai mũi tên cùng hướng.

<details class="nb-more" markdown="1">
<summary markdown="span">Trong 768 chiều thì có còn đúng không?</summary>

Điều kỳ diệu của đại số tuyến tính là trực giác xây dựng từ mũi tên 2 chiều vẫn dùng được trong 768 chiều: độ dài, góc và phép chiếu vẫn theo đúng các công thức đó. Điều thay đổi là những gì được coi là điển hình. Hai hướng ngẫu nhiên trong 768 chiều gần như vuông góc với nhau ([[Dot Product and Norms]]), và các điểm ngẫu nhiên cách nhau những khoảng gần như bằng nhau ([[Euclidean Distance]]).

</details>

## Cách viết một vector {#writing-a-vector-down}

Một vector có $$n$$ thành phần thực được viết là

$$
\mathbf{x} = (x_1, x_2, \dots, x_n) \in \mathbb{R}^n .
$$

$$n$$ là **số chiều**, $$x_i$$ là **thành phần** thứ $$i$$. Trong code học máy, vector là một mảng 1 chiều; theo quy ước trong toán, vector là một **cột**, còn $$\mathbf{x}^\top$$ (chuyển vị) là cùng các số đó nhưng xếp thành hàng.

<details class="nb-more" markdown="1">
<summary markdown="span">Lưu ý khi viết code: mảng, cột và hàng</summary>

**Bug về shape.** Một mảng độ dài 3, một cột 3×1 và một hàng 1×3 là ba đối tượng khác nhau trong NumPy/PyTorch; cơ chế broadcasting có thể âm thầm biến một bug thành một ma trận 3×3 mà không báo lỗi.

</details>

## Cộng và nhân với số {#adding-and-scaling}

Chỉ hai phép toán là đủ để định nghĩa mọi thứ:

- **Phép cộng**, theo từng thành phần: $$\mathbf{a} + \mathbf{b} = (a_1 + b_1, \dots, a_n + b_n)$$. Về hình học: đặt gốc của mũi tên thứ hai vào đầu mũi tên thứ nhất.
- **Nhân với số vô hướng (scalar)**: $$c\,\mathbf{a} = (c a_1, \dots, c a_n)$$. Phép này kéo giãn mũi tên $$c$$ lần (và lật ngược nó nếu $$c < 0$$).

Với $$\mathbf{a} = (3, 1)$$ và $$\mathbf{b} = (1, 2)$$ như trong widget: $$\mathbf{a} + \mathbf{b} = (4, 3)$$, $$2\mathbf{a} = (6, 2)$$, và $$2\mathbf{a} - \mathbf{b} = (6 - 1,\ 2 - 2) = (5, 0)$$.

**Điểm và hướng.** Cùng một bộ số có thể chỉ một vị trí (một điểm dữ liệu) hoặc một độ dịch chuyển (một bước gradient). Cộng hai vị trí với nhau hiếm khi có nghĩa; cộng một bước dịch chuyển vào một vị trí thì có.

## Tổ hợp tuyến tính: điều một nơ-ron tính {#linear-combinations-what-a-neuron-computes}

Kết hợp cả hai phép toán, ta được một **tổ hợp tuyến tính** (linear combination) $$c_1 \mathbf{a} + c_2 \mathbf{b}$$ — phép toán phổ biến nhất trong học máy (một nơ-ron tính một tổ hợp tuyến tính, một trung bình có trọng số là một tổ hợp tuyến tính, một bước gradient cũng vậy).

Một "mô hình" tí hon: với trọng số $$\mathbf{w} = (0.5, -1)$$, tổ hợp tuyến tính $$0.5 \cdot 3 + (-1) \cdot 1 = 0.5$$ chính là giá trị mà một nơ-ron sẽ tính trên đầu vào $$\mathbf{a}$$ (trước khi qua hàm kích hoạt).

Các phép toán này vẫn dùng y nguyên cho những vector dài đến mức không thể vẽ. Hình 1 coi những ảnh nhỏ chụp chữ số viết tay là các vector, mỗi vector có 64 thành phần.

<figure class="nb-fig">
<img src="/assets/img/notebook/vectors-digits.png" alt="Ba ô hình. a: một ảnh nhỏ 8 x 8 pixel của chữ số 3 viết tay, bên dưới là biểu đồ cột của chính 64 giá trị pixel đó theo thứ tự đọc, mỗi giá trị từ 0 đến 16, chia thành các nhóm tám giá trị cách nhau bởi vạch xám. b: hai hàng trên là ảnh trung bình của từng lớp chữ số 0 đến 9, mỗi ảnh hơi nhòe nhưng vẫn nhận ra được chữ số, kèm số ảnh đã lấy trung bình (174 đến 183); hàng dưới là năm ảnh pha trộn: chữ số 3 ở ô a, điểm giữa của nó và chữ số 3 trung bình, chữ số 3 trung bình, điểm giữa của chữ số 3 trung bình và chữ số 8 trung bình, và chữ số 8 trung bình. c: histogram khoảng cách từ chữ số 3 ở ô a đến mọi ảnh khác; các chữ số 3 khác (màu xanh) nằm ở khoảng cách nhỏ hơn, phần lớn từ 20 đến 40, so với các chữ số còn lại (màu xám), phần lớn từ 40 đến 60." loading="lazy">
<figcaption>Hình 1. Một ảnh chữ số là một danh sách 64 con số. (a) Đọc các điểm ảnh theo từng hàng ta được vector. (b) Trung bình và pha trộn của các ảnh vẫn là ảnh. (c) Những thứ giống nhau là những vector gần nhau: các số 3 khác nằm gần số 3 này hơn các chữ số còn lại.
<span class="nb-credit">Dữ liệu: Optical Recognition of Handwritten Digits (Alpaydin và Kaynak), UCI Machine Learning Repository, CC BY 4.0 (bản đi kèm scikit-learn). Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

<details class="nb-more" markdown="1">
<summary markdown="span">Chi tiết Hình 1: toàn bộ số đo</summary>

Vector có 64 thành phần: 1797 chữ số viết tay đi kèm scikit-learn, mỗi chữ số là một ảnh xám 8 × 8. (a) Một bức ảnh là một danh sách số: đọc các pixel lần lượt từng hàng, chữ số 3 trở thành x ∈ ℝ⁶⁴, có độ dài ‖x‖ = 54.3.

(b) Phép cộng và phép nhân với số được thực hiện theo từng thành phần, nên trung bình hay pha trộn của các ảnh vẫn là ảnh. Mỗi trung bình lớp mₖ = (1/n)(x₁ + … + xₙ) là một tổ hợp tuyến tính với mọi trọng số bằng 1/n. Hàng dưới cùng di chuyển dọc theo các đường thẳng trong ℝ⁶⁴: từ x đến chữ số 3 trung bình, rồi đến chữ số 8 trung bình.

(c) Những thứ giống nhau trở thành những vector gần nhau. Các chữ số 3 khác nằm gần x hơn (khoảng cách trung vị 32.9) so với các chữ số còn lại (trung vị 47.4), và với 98.8% số ảnh, ảnh gần nó nhất (không kể chính nó) là cùng một chữ số.

</details>

## Độ dài và bất đẳng thức tam giác {#length-and-the-triangle-inequality}

**Độ dài** (chuẩn Euclid, Euclidean norm) có được từ định lý Pythagoras:

$$
\lVert \mathbf{x} \rVert = \sqrt{x_1^2 + x_2^2 + \dots + x_n^2}.
$$

Các độ dài: $$\lVert \mathbf{a} \rVert = \sqrt{9 + 1} = \sqrt{10} \approx 3.16$$ và $$\lVert \mathbf{a} + \mathbf{b} \rVert = \sqrt{16 + 9} = 5$$, nhỏ hơn $$\lVert \mathbf{a} \rVert + \lVert \mathbf{b} \rVert = 3.16 + 2.24 = 5.40$$: đó là **bất đẳng thức tam giác** — đi đường vòng không bao giờ ngắn hơn đi thẳng.

## Vector trong phần còn lại của notebook {#vectors-in-the-rest-of-the-book}

- [[Embeddings]] biến từ, token và các mục dữ liệu thành vector, để ý nghĩa trở thành hình học.
- [[Dot Product and Norms]] đo mức độ cùng hướng của hai vector và độ dài của chúng; [[Euclidean Distance]] và [[Cosine Similarity]] được xây dựng trên đó.
- [[Linear Regression]] lưu các đặc trưng đầu vào và các trọng số dưới dạng vector, rồi dự đoán bằng một tổ hợp tuyến tính.
- [[Gradient Descent]] cập nhật vector tham số bằng cách cộng thêm một vector đã nhân với số: $$\boldsymbol{\theta} - \eta\, \nabla L$$.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với $$\mathbf{a} = (2, -1, 2)$$ và $$\mathbf{b} = (1, 0, 3)$$, hãy tính $$3\mathbf{a} - 2\mathbf{b}$$ và độ dài của nó.</summary>

$$3\mathbf{a} = (6, -3, 6)$$ và $$2\mathbf{b} = (2, 0, 6)$$, nên $$3\mathbf{a} - 2\mathbf{b} = (4, -3, 0)$$. Độ dài của nó là $$\sqrt{16 + 9 + 0} = 5$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một nơ-ron có trọng số $$\mathbf{w} = (2, -1, 0.5)$$ và nhận đầu vào $$\mathbf{x} = (1, 4, 6)$$. Trước hàm kích hoạt, nó tính tổ hợp tuyến tính nào?</summary>

$$2 \cdot 1 + (-1) \cdot 4 + 0.5 \cdot 6 = 2 - 4 + 3 = 1$$: mỗi thành phần đầu vào được nhân với trọng số của nó rồi cộng tất cả lại (xem [Tổ hợp tuyến tính: điều một nơ-ron tính](#linear-combinations-what-a-neuron-computes)).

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
