---
title: Matrices
subtitle: "Ma trận"
updated: 2027-01-01
order: 4
tags: [linear-algebra]
aliases: [Matrix, Matrix Multiplication]
---

> **Vì sao quan trọng?** Lớp (layer) của mạng nơ-ron, hồi quy tuyến tính, phép xoay ảnh và batch embedding đều được viết dưới dạng ma trận. Phần lớn khối lượng tính toán trong deep learning là phép nhân ma trận, và đó là lý do GPU được thiết kế xoay quanh nó. Bạn nên xem ma trận như một hàm biến đổi vector, vì cách nhìn đó dùng được cho mọi trường hợp trên.

**Cần biết trước:** [[Vectors]] · [[Dot Product and Norms]]<br>**Đọc tiếp:** [[Span, Basis and Rank]] · [[Eigenvalues and Eigenvectors]] · [[Linear Regression]] · [[Neural Networks]] · [[How a GPU Works]]
{: .nb-path}

## Ma trận là một hàm biến đổi không gian {#a-matrix-is-a-function-that-moves-space}

Ma trận là một bảng số hình chữ nhật, nhưng hình ảnh hữu ích hơn là xem nó như một **hàm**: đưa vào một vector, nhận ra một vector. Ma trận chính là những hàm giữ cho các đường lưới luôn thẳng, song song và cách đều nhau, đồng thời giữ gốc tọa độ đứng yên. Chúng có thể kéo giãn, xoay, làm trượt và lật không gian, nhưng không bao giờ uốn cong nó.

Để biết toàn bộ phép biến đổi, bạn chỉ cần biết các vector cơ sở được đưa tới đâu. Trong 2 chiều, $$\mathbf{e}_1 = (1, 0)$$ rơi vào đâu thì đó là **cột thứ nhất**, $$\mathbf{e}_2 = (0, 1)$$ rơi vào đâu thì đó là **cột thứ hai**. Mọi thứ còn lại suy ra nhờ tính tuyến tính.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/matrices.svg" alt="" width="120" height="84">
<div markdown="1">

**Bốn con số, cả mặt phẳng.** Ma trận này chỉ có bốn con số: nơi hai mũi tên cơ sở rơi vào. Hãy chọn một điểm bất kỳ khác trên lưới. Bạn có biết nó sẽ rơi vào đâu trước khi bấm nút Phát không?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="matrix-transform" data-config='{"m":[[2,-1],[1,1]],"x":[2,1]}'></div>
<figcaption>Bấm nút Phát. A = [2 −1; 1 1] đưa e₁ đến cột thứ nhất (2, 1) và e₂ đến cột thứ hai (−1, 1); hình vuông đơn vị trở thành một hình bình hành có diện tích det A = 3, và điểm x = (2, 1) rơi vào Ax = (3, 3). Hãy thử các ma trận có sẵn: phép quay giữ nguyên diện tích (det 1), phép chiếu ép mặt phẳng xuống một đường thẳng (det 0), phép đối xứng lật nó lại (det −1).</figcaption>
</figure>

Bạn thấy gì?

- **Đường thẳng vẫn thẳng**, các đường song song vẫn song song. Không có gì bị bẻ cong.
- **Bốn con số chính là hai điểm đến.** Cột thứ nhất là nơi mũi tên (1, 0) rơi vào, cột thứ hai là nơi (0, 1) rơi vào.
- **Mọi thứ còn lại tự suy ra.** Điểm (2, 1) là 2 bước theo mũi tên thứ nhất và 1 bước theo mũi tên thứ hai, cả trước lẫn sau.

## Tính Ax theo hàng hoặc theo cột {#computing-ax-by-rows-or-by-columns}

Một ma trận $$A \in \mathbb{R}^{m \times n}$$ có $$m$$ hàng và $$n$$ cột, và biến $$\mathbf{x} \in \mathbb{R}^n$$ thành $$A\mathbf{x} \in \mathbb{R}^m$$. Có hai cách tương đương để tính $$A\mathbf{x}$$:

- **Góc nhìn theo hàng:** phần tử thứ $$i$$ của $$A\mathbf{x}$$ là tích vô hướng của hàng $$i$$ với $$\mathbf{x}$$: $$(A\mathbf{x})_i = \sum_j A_{ij} x_j$$.
- **Góc nhìn theo cột:** $$A\mathbf{x} = x_1 \mathbf{a}_1 + x_2 \mathbf{a}_2 + \dots + x_n \mathbf{a}_n$$, một tổ hợp tuyến tính của các cột $$\mathbf{a}_j$$.

Góc nhìn theo cột là điều nên nhớ: nó nói rằng $$A\mathbf{x}$$ là "$$x_1$$ lần ảnh của $$\mathbf{e}_1$$, cộng $$x_2$$ lần ảnh của $$\mathbf{e}_2$$, …". Đó chính là lý do các cột là ảnh của các vector cơ sở: $$\mathbf{x} = x_1 \mathbf{e}_1 + \dots + x_n \mathbf{e}_n$$, và một ánh xạ tuyến tính biến một tổ hợp tuyến tính thành đúng tổ hợp đó của các ảnh.

Ví dụ xuyên suốt bài này là ma trận của widget, cùng với một phép quay 90° $$B$$:

$$
A = \begin{bmatrix} 2 & -1 \\ 1 & 1 \end{bmatrix}, \qquad
B = \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix} \ (\text{rotate by } 90°), \qquad
\mathbf{x} = \begin{bmatrix} 2 \\ 1 \end{bmatrix}.
$$

- Theo hàng: $$A\mathbf{x} = (2\cdot 2 + (-1)\cdot 1,\ 1\cdot 2 + 1\cdot 1) = (3, 3)$$.
- Theo cột: $$A\mathbf{x} = 2\,(2, 1) + 1\,(-1, 1) = (4 - 1,\ 2 + 1) = (3, 3)$$. Cùng kết quả: chính là điểm Ax trong widget.

## Định thức và ma trận nghịch đảo {#determinant-and-inverse}

**Định thức** (determinant) $$\det A$$ là hệ số mà $$A$$ nhân vào diện tích (thể tích trong 3 chiều trở lên), kèm dấu trừ nếu nó lật hướng. Với ma trận $$2 \times 2$$ $$\begin{bmatrix} a & b \\ c & d \end{bmatrix}$$, hình vuông đơn vị biến thành hình bình hành dựng trên hai cột $$(a, c)$$ và $$(b, d)$$, có diện tích có dấu là $$ad - bc$$. Với $$A$$ của ta: $$\det A = 2 \cdot 1 - (-1) \cdot 1 = 3$$, đúng bằng diện tích hình bình hành tô màu trong widget.

**Ma trận đơn vị** (identity) $$I$$ giữ nguyên mọi vector. **Ma trận nghịch đảo** (inverse) $$A^{-1}$$, nếu tồn tại, hoàn tác $$A$$: $$A^{-1}A = I$$.

Có những ma trận không thể hoàn tác. Lấy phép chiếu $$P = \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}$$, giữ nguyên tọa độ thứ nhất và đặt tọa độ thứ hai bằng 0. Nó đưa $$(2, 1)$$ về $$(2, 0)$$, và cũng đưa $$(2, 5)$$ về $$(2, 0)$$. Nếu chỉ biết đầu ra $$(2, 0)$$, bạn không thể biết nó đến từ đầu vào nào, nên không ma trận nào đưa bạn quay lại được.

Định thức cho ta biết điều này. $$P$$ ép cả mặt phẳng xuống một đường thẳng, nên mọi diện tích đều thành 0 và $$\det P = 0$$. Nói chung, một ma trận vuông có nghịch đảo đúng khi định thức của nó khác 0.

Trong code, đừng tính ma trận nghịch đảo để giải $$A\mathbf{x} = \mathbf{b}$$. Hãy dùng hàm giải (`np.linalg.solve`), đừng dùng `inv(A) @ b`, vì hàm giải nhanh hơn và chính xác hơn.

## Nhân ma trận là hợp các phép biến đổi {#matrix-multiplication-is-composition}

Vì sao tích của hai ma trận lại được định nghĩa bằng quy tắc "hàng nhân cột" kỳ lạ đó? Vì đó là quy tắc duy nhất làm cho $$(AB)\mathbf{x} = A(B\mathbf{x})$$: một ma trận duy nhất làm việc "áp $$B$$, rồi áp $$A$$" chỉ trong một bước.

Bạn đã biết cách tìm một ma trận bất kỳ: xem hai mũi tên cơ sở rơi vào đâu. Với "B trước, rồi A", mũi tên thứ nhất đi tới cột thứ nhất của B, rồi A đưa cột đó tới một chỗ khác. Vậy mỗi cột của $$AB$$ là $$A$$ áp lên một cột của $$B$$. Viết ra từng phần tử, đó chính là "hàng nhân cột".

<details class="nb-more" markdown="1">
<summary markdown="span">Suy ra quy tắc từng bước</summary>

Ta hãy suy ra quy tắc này. Gọi các cột của $$B$$ là $$\mathbf{b}_1, \dots, \mathbf{b}_n$$. Theo góc nhìn theo cột,

$$
B\mathbf{x} = x_1 \mathbf{b}_1 + \dots + x_n \mathbf{b}_n .
$$

Bây giờ áp $$A$$. Vì $$A$$ tuyến tính, có thể áp nó lên từng số hạng riêng rẽ:

$$
A(B\mathbf{x}) = x_1 (A\mathbf{b}_1) + \dots + x_n (A\mathbf{b}_n) .
$$

Đây lại là "một tổ hợp các cột với trọng số $$x_j$$", nên ánh xạ hợp là một ma trận có cột thứ $$j$$ là $$A\mathbf{b}_j$$:

$$
AB = \big[\, A\mathbf{b}_1 \ \ A\mathbf{b}_2 \ \cdots \ A\mathbf{b}_n \,\big].
$$

Phần tử thứ $$i$$ của $$A\mathbf{b}_j$$ là tích vô hướng của hàng $$i$$ của $$A$$ với $$\mathbf{b}_j$$ (góc nhìn theo hàng), và ta được công thức quen thuộc

$$
(AB)_{ij} = \sum_{l=1}^{k} A_{il} B_{lj}.
$$

</details>

Vậy quy tắc này là hệ quả của việc hợp hai ánh xạ tuyến tính.

### Vì sao kích thước phải khớp {#why-the-shapes-must-match}

Với $$A \in \mathbb{R}^{m \times k}$$ và $$B \in \mathbb{R}^{k \times n}$$: $$B$$ đưa vector trong $$\mathbb{R}^n$$ sang $$\mathbb{R}^k$$, còn $$A$$ đưa vector trong $$\mathbb{R}^k$$ sang $$\mathbb{R}^m$$. Đầu ra của $$B$$ phải là đầu vào hợp lệ của $$A$$, nên **kích thước bên trong** ($$k$$) phải bằng nhau, và ánh xạ hợp đi từ $$\mathbb{R}^n$$ sang $$\mathbb{R}^m$$, nên kết quả có kích thước $$m \times n$$:

$$
(m \times k)\,(k \times n) \to (m \times n).
$$

Trong tổng $$\sum_l A_{il} B_{lj}$$, chỉ số $$l$$ chạy qua $$k$$ tọa độ trung gian: nếu kích thước không khớp thì ta sẽ ghép cặp những con số không tương ứng với nhau. Khi viết code, hãy ghi ra kích thước trước khi nhân; phần lớn bug là do thiếu một phép chuyển vị. Và lưu ý rằng `A * B` trong NumPy/PyTorch là phép nhân từng phần tử, còn `A @ B` mới là phép nhân ma trận.

**Chi phí.** Kết quả có $$m \cdot n$$ phần tử, mỗi phần tử là một tích vô hướng độ dài $$k$$, nên một phép nhân tốn $$m k n$$ phép nhân-cộng, thường được tính là $$2mkn$$ FLOP. Nhân hai ma trận $$4096 \times 4096$$ tốn $$2 \cdot 4096^3 \approx 1.4 \times 10^{11}$$ FLOP. Cách đếm này là đơn vị cơ bản của gần như mọi ước lượng chi phí trong [[FLOPs and Memory of a Transformer]].

### Góc nhìn tích ngoài {#the-outer-product-view}

Có một cách thứ ba để đọc một tích. Nó bắt đầu từ một cột nhân một hàng, gọi là **tích ngoài** (outer product). Ví dụ,

$$
\begin{bmatrix} 2 \\ 1 \end{bmatrix} \begin{bmatrix} 3 & 4 \end{bmatrix} = \begin{bmatrix} 6 & 8 \\ 3 & 4 \end{bmatrix}.
$$

Kết quả là một ma trận đầy đủ, nhưng nó chứa rất ít thông tin: cả hai hàng đều là bội của $$(3, 4)$$, và cả hai cột đều là bội của $$(2, 1)$$. Một ma trận như vậy chỉ có một hướng độc lập. Ta nói nó có **hạng 1** ([[Span, Basis and Rank]] giải thích đầy đủ về hạng).

Mọi tích ma trận đều là tổng của các mảnh như thế. Trong công thức quen thuộc, bạn cố định một phần tử $$(i, j)$$ rồi lấy tổng theo chỉ số bên trong $$l$$. Ở đây bạn cố định $$l$$ trước, và lấy cả ma trận mà nó đóng góp:

$$
AB = \sum_{l=1}^{k} (\text{column } l \text{ of } A)\,(\text{row } l \text{ of } B).
$$

Mỗi số hạng là một ma trận $$m \times n$$ có hạng 1. Vậy một tích có kích thước bên trong $$k$$ là tổng của $$k$$ mảnh hạng 1, và hạng của nó tối đa là $$k$$.

Học máy dùng góc nhìn này ở hai chỗ mà bạn sẽ gặp sau:

- [[Fine-Tuning and LoRA|LoRA]] viết một bản cập nhật lớn $$d \times d$$ thành $$(d \times r)(r \times d)$$ với $$r$$ nhỏ. Bản cập nhật khi đó là tổng của chỉ $$r$$ mảnh, nên số lượng con số phải huấn luyện ít hơn nhiều.
- Gradient của một ma trận trọng số trên một batch là tổng của một tích ngoài cho mỗi mẫu ([[Jacobian, Hessian and Matrix Calculus]]).

<details class="nb-more" markdown="1">
<summary markdown="span">Thử tính: các mảnh hạng 1 của ví dụ đang dùng có cộng lại thành $$AB$$ không?</summary>

Kiểm tra trên ví dụ xuyên suốt: cột 1 của $$A$$, $$(2, 1)$$, nhân hàng 1 của $$B$$, $$(0, -1)$$, cho $$\begin{bmatrix} 0 & -2 \\ 0 & -1 \end{bmatrix}$$; cột 2 của $$A$$, $$(-1, 1)$$, nhân hàng 2 của $$B$$, $$(1, 0)$$, cho $$\begin{bmatrix} -1 & 0 \\ 1 & 0 \end{bmatrix}$$. Tổng của chúng là $$\begin{bmatrix} -1 & -2 \\ 1 & -1 \end{bmatrix}$$, đúng bằng $$AB$$ được tính từng phần tử ở mục tiếp theo.

</details>

### Thứ tự là quan trọng, và chuyển vị đảo ngược thứ tự {#order-matters-and-the-transpose-reverses-it}

**Xoay trước hay kéo giãn trước.** Xoay một bức ảnh 90° rồi kéo giãn nó. Hoặc kéo giãn trước rồi mới xoay. Hai bức ảnh có giống nhau không?

Nói chung $$AB \ne BA$$, vì "xoay rồi kéo giãn" là một ánh xạ khác với "kéo giãn rồi xoay". Với ví dụ xuyên suốt, $$AB = \begin{bmatrix} -1 & -2 \\ 1 & -1 \end{bmatrix}$$ nhưng $$BA = \begin{bmatrix} -1 & -1 \\ 2 & -1 \end{bmatrix}$$. Kiểm tra một phần tử: $$(AB)_{11} = (\text{row 1 of } A)\cdot(\text{column 1 of } B) = 2\cdot 0 + (-1)\cdot 1 = -1$$. "Xoay rồi áp $$A$$" không giống "áp $$A$$ rồi xoay".

Hình 1 áp các ánh xạ này lên một bức ảnh. Đặt ảnh vào hình vuông đơn vị và đưa mỗi điểm $$\mathbf{x}$$ của nó đến $$M\mathbf{x}$$. Để tô mỗi điểm ảnh đầu ra, ta giải $$M\mathbf{x} = \mathbf{p}$$ để tìm điểm $$\mathbf{x}$$ của ảnh gốc được đưa tới đó.

<figure class="nb-fig">
<img src="/assets/img/notebook/matrices-photo-transforms.png" alt="Bốn ô hình cùng tỉ lệ. a: một bức ảnh ngôi chùa tháp lấp đầy hình vuông đơn vị, với một mũi tên cam dọc theo e₁ ở cạnh dưới và một mũi tên xanh dương dọc theo e₂ ở cạnh trái. b: bức ảnh sau khi áp A = [2 −1; 1 1], bị làm trượt thành một hình bình hành có các đỉnh tại 0, (2, 1), (1, 2) và (−1, 1); mũi tên cam giờ kết thúc tại (2, 1), mũi tên xanh dương tại (−1, 1). c: bức ảnh sau khi áp AB, một hình bình hành nằm bên trái gốc tọa độ với ngôi chùa bị lộn ngược và nghiêng. d: bức ảnh sau khi áp BA, một hình bình hành khác đứng thẳng bên trái gốc tọa độ, ngôi chùa nằm nghiêng. Các ô b đến d ghi chú rằng diện tích được nhân 3; hình vuông đơn vị nét đứt đánh dấu vị trí ban đầu của bức ảnh." loading="lazy">
<figcaption>Hình 1. Các ma trận của ví dụ đang dùng áp lên một bức ảnh. (a) Ảnh gốc. (b) Sau A: đường thẳng vẫn thẳng, diện tích lớn gấp 3 lần. (c) Xoay trước, rồi A. (d) A trước, rồi xoay. Hai kết quả khác nhau, nên thứ tự có ý nghĩa. <a href="#figure-1-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Ảnh: Daniel Buechele, CC BY 2.0 (ảnh mẫu china.jpg của scikit-learn). Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

Phép hợp cũng giải thích quy tắc nhân $$\det(AB) = \det A \cdot \det B$$: nhân diện tích với $$\det B$$ rồi với $$\det A$$ thì cũng là nhân với tích của chúng. Cả $$AB$$ và $$BA$$ ở trên đều có định thức $$3 \cdot 1 = 3$$: thứ tự làm thay đổi ánh xạ, chứ không thay đổi hệ số diện tích.

Phép chuyển vị đảo ngược thứ tự: $$(AB)^\top = B^\top A^\top$$. Phần tử $$(i, j)$$ của vế trái là $$(AB)_{ji} = \sum_l A_{jl} B_{li} = \sum_l (B^\top)_{il} (A^\top)_{lj}$$, đúng bằng phần tử $$(i, j)$$ của vế phải. Kích thước cũng khớp: $$(n \times k)(k \times m)$$.

## Lớp, batch và phần còn lại của ML {#layers-batches-and-the-rest-of-ml}

Một lớp nơ-ron có 3 đầu vào và 2 đầu ra có ma trận trọng số $$W \in \mathbb{R}^{2 \times 3}$$ và độ lệch (bias) $$\mathbf{b}$$. Với một đầu vào $$\mathbf{x}$$ viết thành cột, nó tính $$W\mathbf{x} + \mathbf{b}$$.

Trên thực tế, nhiều đầu vào được xử lý cùng lúc. Một batch gồm 64 đầu vào được lưu với mỗi đầu vào là một **hàng**, thành $$X \in \mathbb{R}^{64 \times 3}$$. Vì các đầu vào giờ là hàng nên công thức được chuyển vị: $$(W\mathbf{x})^\top = \mathbf{x}^\top W^\top$$. Làm vậy cho cả 64 hàng cùng lúc, ta được một phép nhân duy nhất, $$X W^\top$$, rồi cộng $$\mathbf{b}$$ vào từng hàng. Kích thước khớp nhau: $$(64 \times 3)(3 \times 2) \to (64 \times 2)$$, mỗi đầu vào cho một hàng gồm 2 đầu ra.

Vài phép nhân này xuất hiện ở khắp nơi trong học máy:

- [[Neural Networks]]: mỗi lớp kết nối đầy đủ là $$\mathbf{h} = \sigma(W\mathbf{x} + \mathbf{b})$$, một phép nhân ma trận rồi đến một hàm phi tuyến.
- [[Linear Regression]] xếp dữ liệu thành một ma trận thiết kế (design matrix) $$X$$ và dự đoán $$\hat{\mathbf{y}} = X\mathbf{w}$$; nghiệm dạng đóng giải hệ $$X^\top X \mathbf{w} = X^\top \mathbf{y}$$.
- [[Attention]] được xây từ ba loại phép nhân ma trận: các phép chiếu như $$Q = XW_Q$$, ma trận điểm số $$QK^\top$$, và tổng có trọng số của các value.
- [[Eigenvalues and Eigenvectors]] và [[Singular Value Decomposition|SVD]] cho thấy những hướng mà ma trận kéo giãn nhiều nhất — nền tảng của [[PCA]].
- [[How a GPU Works]]: GPU và các Tensor Core của nó được thiết kế để thực hiện thật nhanh những phép nhân ma trận khổng lồ.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tính $$A\mathbf{x}$$ với $$A = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$$ và $$\mathbf{x} = (1, -1)$$, một lần theo hàng và một lần theo cột.</summary>

Theo hàng: $$(1 \cdot 1 + 2 \cdot (-1),\ 3 \cdot 1 + 4 \cdot (-1)) = (-1, -1)$$. Theo cột: $$1 \cdot (1, 3) - 1 \cdot (2, 4) = (-1, -1)$$. Hai cách luôn cho cùng kết quả; cách theo cột cho thấy $$A\mathbf{x}$$ là tổ hợp của những nơi các vector cơ sở được đưa tới.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Viết ma trận đưa $$\mathbf{e}_1$$ tới $$(0, 2)$$ và $$\mathbf{e}_2$$ tới $$(1, 0)$$. Định thức của nó cho biết gì về phép biến đổi?</summary>

Ảnh của các vector cơ sở chính là các cột: $$M = \begin{bmatrix} 0 & 1 \\ 2 & 0 \end{bmatrix}$$. $$\det M = 0 \cdot 0 - 1 \cdot 2 = -2$$: phép biến đổi nhân đôi diện tích và lật hướng.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn muốn quay các điểm bằng $$R$$ trước rồi kéo giãn chúng bằng $$S$$. Ma trận nào làm việc đó trong một bước, $$SR$$ hay $$RS$$?</summary>

$$SR$$, vì $$(SR)\mathbf{x} = S(R\mathbf{x})$$: ma trận đứng sát vector tác dụng trước. $$RS$$ sẽ kéo giãn trước rồi mới quay, và nói chung đó là một phép biến đổi khác (xem [Thứ tự là quan trọng, và chuyển vị đảo ngược thứ tự](#order-matters-and-the-transpose-reverses-it)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao $$A = \begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix}$$ không có ma trận nghịch đảo? Hãy tìm hai đầu vào khác nhau mà nó đưa tới cùng một đầu ra.</summary>

$$\det A = 4 - 4 = 0$$: cột thứ hai gấp đôi cột thứ nhất, nên cả mặt phẳng bị ép xuống đường thẳng qua $$(1, 2)$$. Chẳng hạn $$A(2, -1) = (0, 0) = A(0, 0)$$. Khi hai đầu vào có chung một đầu ra, không ma trận nào biết phải trả về đầu vào nào.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một batch $$X$$ gồm 32 embedding cỡ 768 (xếp theo hàng) đi qua một lớp tuyến tính với $$W \in \mathbb{R}^{256 \times 768}$$. Phép nhân nào cho ra đầu ra, kết quả có kích thước bao nhiêu, và tốn khoảng bao nhiêu FLOP?</summary>

$$XW^\top$$: $$(32 \times 768)(768 \times 256) \to 32 \times 256$$, mỗi mẫu một hàng đầu ra. Nó tốn $$2 \cdot 32 \cdot 768 \cdot 256 \approx 1.26 \times 10^7$$ FLOP. Viết `X @ W` sẽ lỗi vì kích thước không khớp, và `X * W` cũng vậy: đó là phép nhân từng phần tử, không thể ghép 32 hàng với 256 hàng.

</details>

## Tìm hiểu thêm {#learn-more}

- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): chương 3 "Linear transformations and matrices", chương 4 "Matrix multiplication as composition", chương 6 "The determinant".
- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 2, mục 2.2 (ma trận) và 2.7 (ánh xạ tuyến tính).
- [Deep Learning book](https://www.deeplearningbook.org/): chương 2, mục 2.2–2.3 (nhân ma trận và vector; ma trận đơn vị và ma trận nghịch đảo).
- [Introduction to Linear Algebra (Strang)](https://math.mit.edu/~gs/linearalgebra/): chương 2, "Solving Linear Equations" (phép khử); phép nhân ma trận nằm ở mục 1.4 của ấn bản thứ 6 và mục 2.4 của ấn bản thứ 5.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Hình 1: toàn bộ số đo.** Các ma trận của ví dụ xuyên suốt áp lên một bức ảnh. (a) Bức ảnh lấp đầy hình vuông đơn vị; các mũi tên là e₁ (cam) và e₂ (xanh dương).

(b) A đưa e₁ đến cột thứ nhất (2, 1) và e₂ đến cột thứ hai (−1, 1), và phần còn lại của bức ảnh đi theo: đường thẳng vẫn thẳng, đường song song vẫn song song, và diện tích tăng lên det A = 3 lần.

(c, d) Hợp theo cả hai thứ tự. AB = \[−1 −2; 1 −1\] xoay bức ảnh 90° trước rồi mới áp A; BA = \[−1 −1; 2 −1\] áp A rồi mới xoay. Hai bức ảnh khác nhau, nên AB ≠ BA, nhưng cả hai đều có diện tích 3, vì det(AB) = det(BA) = det A · det B = 3.

</div>
