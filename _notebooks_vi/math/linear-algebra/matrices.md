---
title: Matrices
subtitle: "Ma trận"
updated: 2027-01-02
order: 4
tags: [linear-algebra]
aliases: [Matrix, Matrix Multiplication]
---

> **Vì sao quan trọng?** Một lớp (layer) của mạng nơ-ron, một dự đoán bằng hồi quy tuyến tính và một phép xoay ảnh đều được tính bằng ma trận. Phần lớn khối lượng tính toán trong deep learning là phép nhân ma trận, và đó là lý do bộ xử lý dùng cho nó, GPU, được thiết kế để làm việc này thật nhanh. Bạn nên xem ma trận như một hàm nhận vào một vector và trả về một vector, vì cách nhìn đó dùng được cho mọi trường hợp trên.

**Cần biết trước:** [[Vectors]] · [[Dot Product and Norms]]<br>**Đọc tiếp:** [[Span, Basis and Rank]] · [[Eigenvalues and Eigenvectors]] · [[Linear Regression]] · [[Neural Networks]] · [[How a GPU Works]]
{: .nb-path}

## Ma trận là một hàm biến đổi không gian {#a-matrix-is-a-function-that-moves-space}

Ma trận là một bảng số hình chữ nhật. Cách nhìn hữu ích là xem nó như một **hàm**: đưa vào một vector, nhận ra một vector. Nếu áp nó lên mọi điểm của mặt phẳng, cả mặt phẳng dịch chuyển. Ma trận có thể kéo giãn, xoay hoặc lật mặt phẳng, hoặc làm nó nghiêng đi để hình vuông thành hình bình hành (phép **trượt**, shear). Nó không bao giờ uốn cong mặt phẳng: các đường lưới vẫn thẳng, song song và cách đều nhau, còn gốc tọa độ đứng yên.

Để biết mọi điểm đi đâu, bạn chỉ cần biết hai mũi tên đi đâu: $$\mathbf{e}_1 = (1, 0)$$, một bước sang phải, và $$\mathbf{e}_2 = (0, 1)$$, một bước lên trên. Chúng được gọi là các **vector cơ sở** (basis vectors) của mặt phẳng, vì dùng chúng ta tới được mọi điểm: $$(2, 1)$$ là 2 bước $$\mathbf{e}_1$$ cộng 1 bước $$\mathbf{e}_2$$. Nơi $$\mathbf{e}_1$$ rơi vào là **cột thứ nhất** của ma trận, và nơi $$\mathbf{e}_2$$ rơi vào là **cột thứ hai**. Khi đó điểm $$(2, 1)$$ rơi vào 2 lần cột thứ nhất cộng 1 lần cột thứ hai.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/matrices.svg" alt="" width="120" height="84">
<div markdown="1">

**Bốn con số, cả mặt phẳng.** Ma trận này chỉ có bốn con số: nơi hai mũi tên cơ sở rơi vào. Hãy chọn một điểm bất kỳ khác trên lưới. Bạn có biết nó sẽ rơi vào đâu trước khi bấm nút Phát không?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="matrix-transform" data-config='{"m":[[2,-1],[1,1]],"x":[2,1]}'></div>
<figcaption>Bấm nút Phát. Ma trận là A = [2 −1; 1 1], trong đó dấu chấm phẩy ngăn cách các hàng: hàng thứ nhất là 2, −1 và hàng thứ hai là 1, 1. Cột thứ nhất (2, 1) là nơi e₁ rơi vào, và cột thứ hai (−1, 1) là nơi e₂ rơi vào. Điểm x = (2, 1) rơi vào Ax = 2 · (2, 1) + 1 · (−1, 1) = (3, 3). Hình vuông tô màu có cạnh 1 trở thành một hình bình hành có diện tích 3. Hệ số diện tích này gọi là định thức, det A, và được giải thích bên dưới. Hãy thử các ma trận khác trên các nút: phép quay giữ nguyên diện tích (det 1), phép chiếu ép mặt phẳng xuống một đường thẳng (det 0), phép đối xứng lật nó lại (det −1).</figcaption>
</figure>

Bạn thấy gì?

- **Đường thẳng vẫn thẳng**, các đường song song vẫn song song. Không có gì bị bẻ cong.
- **Bốn con số chính là hai điểm đến.** Cột thứ nhất là nơi mũi tên (1, 0) rơi vào, cột thứ hai là nơi (0, 1) rơi vào.
- **Mọi thứ còn lại tự suy ra.** Điểm (2, 1) là 2 bước theo mũi tên thứ nhất và 1 bước theo mũi tên thứ hai, cả trước lẫn sau khi dịch chuyển.

## Tính Ax theo hàng hoặc theo cột {#computing-ax-by-rows-or-by-columns}

Lấy ma trận và điểm $$\mathbf{x}$$ trong hình, cùng một ma trận thứ hai $$B$$ xoay mặt phẳng 90° ngược chiều kim đồng hồ. Ta dùng cả ba trong suốt bài này:

$$
A = \begin{bmatrix} 2 & -1 \\ 1 & 1 \end{bmatrix}, \qquad
B = \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix} \ (\text{rotate by } 90°), \qquad
\mathbf{x} = \begin{bmatrix} 2 \\ 1 \end{bmatrix}.
$$

Có hai cách tính $$A\mathbf{x}$$, và chúng cho cùng một kết quả:

- **Góc nhìn theo hàng:** lấy tích vô hướng của mỗi hàng của $$A$$ với $$\mathbf{x}$$. Hàng thứ nhất $$(2, -1)$$ cho $$2\cdot 2 + (-1)\cdot 1 = 3$$, hàng thứ hai $$(1, 1)$$ cho $$1\cdot 2 + 1\cdot 1 = 3$$. Vậy $$A\mathbf{x} = (3, 3)$$.
- **Góc nhìn theo cột:** nhân mỗi cột với thành phần tương ứng của $$\mathbf{x}$$ rồi cộng lại: $$A\mathbf{x} = 2\,(2, 1) + 1\,(-1, 1) = (4 - 1,\ 2 + 1) = (3, 3)$$.

Tổng quát, một ma trận có $$m$$ hàng và $$n$$ cột được viết là $$A \in \mathbb{R}^{m \times n}$$ (đọc là "m nhân n"). Nó nhận một vector có $$n$$ thành phần và trả về một vector có $$m$$ thành phần. Con số ở hàng $$i$$ và cột $$j$$ được viết là $$A_{ij}$$, còn cả cột $$j$$ được viết là $$\mathbf{a}_j$$. Khi đó:

- **Góc nhìn theo hàng:** thành phần thứ $$i$$ của kết quả là $$(A\mathbf{x})_i = \sum_j A_{ij} x_j$$, tích vô hướng của hàng $$i$$ với $$\mathbf{x}$$.
- **Góc nhìn theo cột:** $$A\mathbf{x} = x_1 \mathbf{a}_1 + x_2 \mathbf{a}_2 + \dots + x_n \mathbf{a}_n$$, một tổ hợp tuyến tính của các cột.

Góc nhìn theo cột cho thấy ma trận làm gì. Đầu vào là $$\mathbf{x} = x_1 \mathbf{e}_1 + \dots + x_n \mathbf{e}_n$$, trong đó $$\mathbf{e}_j$$ có số 1 ở vị trí $$j$$ và số 0 ở các vị trí còn lại. Đầu ra là đúng tổ hợp đó của những nơi các $$\mathbf{e}_j$$ rơi vào. Một hàm hoạt động như vậy, giữ nguyên các tổng và các bội số, được gọi là **tuyến tính** (linear). Mọi ma trận đều là hàm tuyến tính.

## Định thức và ma trận nghịch đảo {#determinant-and-inverse}

**Định thức** (determinant) $$\det A$$ là hệ số mà $$A$$ nhân vào diện tích. Trong 3 chiều, nó là hệ số nhân vào thể tích. Nó mang dấu trừ nếu ma trận lật úp mặt phẳng, như một tấm gương. Với ma trận $$2 \times 2$$ $$\begin{bmatrix} a & b \\ c & d \end{bmatrix}$$, hình vuông cạnh 1 trở thành hình bình hành có các cạnh là hai cột $$(a, c)$$ và $$(b, d)$$. Diện tích của hình bình hành này, kèm dấu, là $$ad - bc$$. Với $$A$$ của ta, nó là $$\det A = 2 \cdot 1 - (-1) \cdot 1 = 3$$, đúng bằng diện tích hình bình hành tô màu trong hình.

**Ma trận đơn vị** (identity) $$I = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$$ giữ mọi vector ở nguyên chỗ. **Ma trận nghịch đảo** (inverse) $$A^{-1}$$, nếu tồn tại, hoàn tác $$A$$: áp $$A$$ rồi áp $$A^{-1}$$ thì mọi vector trở về chỗ cũ. Viết thành công thức là $$A^{-1}A = I$$, trong đó viết hai ma trận cạnh nhau nghĩa là áp ma trận bên phải trước, rồi đến ma trận bên trái. Mục tiếp theo giải thích cách tính một tích như vậy.

Có những ma trận không thể hoàn tác. Lấy phép chiếu $$P = \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}$$, giữ nguyên thành phần thứ nhất và đặt thành phần thứ hai bằng 0. Nó đưa $$(2, 1)$$ về $$(2, 0)$$, và cũng đưa $$(2, 5)$$ về $$(2, 0)$$. Nếu chỉ biết đầu ra $$(2, 0)$$, bạn không thể biết nó đến từ đầu vào nào, nên không ma trận nào đưa bạn quay lại được.

Định thức cho ta biết điều này. $$P$$ ép cả mặt phẳng xuống một đường thẳng, mà đường thẳng không có diện tích, nên $$\det P = 1 \cdot 0 - 0 \cdot 0 = 0$$. Nói chung, một ma trận **vuông**, tức có số hàng bằng số cột, có nghịch đảo đúng khi định thức của nó khác 0.

Nhiều khi bạn biết đầu ra $$\mathbf{b}$$ và muốn tìm đầu vào: tìm $$\mathbf{x}$$ sao cho $$A\mathbf{x} = \mathbf{b}$$. Trên giấy, đáp án là $$\mathbf{x} = A^{-1}\mathbf{b}$$. Trong code, hãy dùng một hàm giải như `np.linalg.solve(A, b)` thay cho `inv(A) @ b`. Nó tìm $$\mathbf{x}$$ mà không tính ma trận nghịch đảo, nhờ đó tốn ít bước hơn và sai số làm tròn nhỏ hơn.

## Nhân ma trận là hợp các phép biến đổi {#matrix-multiplication-is-composition}

Giả sử bạn muốn xoay mặt phẳng bằng $$B$$ rồi áp $$A$$. Có ma trận nào làm cả hai việc trong một bước không? Có. Nó được gọi là **tích** $$AB$$, và được định nghĩa sao cho $$(AB)\mathbf{x} = A(B\mathbf{x})$$ với mọi $$\mathbf{x}$$. Ma trận đứng sát vector tác dụng trước.

Để tìm ma trận này, hãy xem hai vector cơ sở rơi vào đâu. Trước hết $$B$$ đưa $$\mathbf{e}_1$$ đến cột thứ nhất của nó, $$(0, 1)$$. Sau đó $$A$$ đưa $$(0, 1)$$ đến $$0 \cdot (2, 1) + 1 \cdot (-1, 1) = (-1, 1)$$. Đó là cột thứ nhất của $$AB$$. Tương tự, $$B$$ đưa $$\mathbf{e}_2$$ đến $$(-1, 0)$$, và $$A$$ đưa nó đến $$-1 \cdot (2, 1) + 0 \cdot (-1, 1) = (-2, -1)$$, cột thứ hai:

$$
AB = \begin{bmatrix} -1 & -2 \\ 1 & -1 \end{bmatrix} .
$$

Vậy mỗi cột của $$AB$$ là $$A$$ áp lên một cột của $$B$$. Khi đó mỗi phần tử là một hàng của $$A$$ nhân một cột của $$B$$. Chẳng hạn, phần tử trên cùng bên trái là hàng 1 của $$A$$, $$(2, -1)$$, nhân cột 1 của $$B$$, $$(0, 1)$$: $$2\cdot 0 + (-1)\cdot 1 = -1$$. Đây chính là quy tắc "hàng nhân cột".

<details class="nb-more" markdown="1">
<summary markdown="span">Suy ra quy tắc từng bước</summary>

Dưới đây là cùng lập luận đó cho ma trận cỡ bất kỳ. Gọi các cột của $$B$$ là $$\mathbf{b}_1, \dots, \mathbf{b}_n$$. Theo góc nhìn theo cột,

$$
B\mathbf{x} = x_1 \mathbf{b}_1 + \dots + x_n \mathbf{b}_n .
$$

Bây giờ áp $$A$$. Nó tuyến tính, tức là giữ nguyên các tổng và các bội số, nên có thể áp nó lên từng số hạng riêng rẽ:

$$
A(B\mathbf{x}) = x_1 (A\mathbf{b}_1) + \dots + x_n (A\mathbf{b}_n) .
$$

Đây lại là một tổ hợp các cột với trọng số $$x_j$$. Vậy làm cả hai bước cũng giống như áp một ma trận duy nhất, có cột thứ $$j$$ là $$A\mathbf{b}_j$$:

$$
AB = \big[\, A\mathbf{b}_1 \ \ A\mathbf{b}_2 \ \cdots \ A\mathbf{b}_n \,\big].
$$

Phần tử thứ $$i$$ của $$A\mathbf{b}_j$$ là tích vô hướng của hàng $$i$$ của $$A$$ với $$\mathbf{b}_j$$ (góc nhìn theo hàng). Gọi $$k$$ là số phần tử trong mỗi hàng của $$A$$, cũng bằng số hàng của $$B$$. Khi đó

$$
(AB)_{ij} = \sum_{l=1}^{k} A_{il} B_{lj}.
$$

</details>

Vậy quy tắc này không phải là một lựa chọn tùy ý. Nó là hệ quả của việc áp một hàm tuyến tính rồi đến một hàm tuyến tính khác.

### Vì sao kích thước phải khớp {#why-the-shapes-must-match}

Giả sử $$B$$ có 2 hàng và 3 cột, còn $$A$$ có 4 hàng và 2 cột. $$B$$ nhận vector có 3 thành phần và trả về vector có 2 thành phần. $$A$$ nhận vector có 2 thành phần và trả về 4 thành phần. Vậy đầu ra của $$B$$ vừa với $$A$$, và $$AB$$ nhận 3 thành phần rồi trả về 4: nó là một ma trận $$4 \times 3$$. Theo thứ tự ngược lại thì không được, vì $$A$$ trả về 4 thành phần còn $$B$$ cần 3.

Tổng quát, $$A \in \mathbb{R}^{m \times k}$$ và $$B \in \mathbb{R}^{k \times n}$$ nhân được với nhau thành $$AB$$ vì **kích thước bên trong** đều là $$k$$. Hai kích thước bên ngoài cho biết kích thước của kết quả:

$$
(m \times k)\,(k \times n) \to (m \times n).
$$

Khi viết code, hãy ghi ra kích thước trước khi nhân. Nếu chúng không khớp, có thể một ma trận đang được lưu với hàng và cột đổi chỗ cho nhau. Cũng lưu ý rằng trong NumPy và PyTorch, `A @ B` là phép nhân ma trận, còn `A * B` nhân mỗi phần tử của `A` với phần tử của `B` ở cùng vị trí, một phép toán khác hẳn.

**Chi phí.** Kết quả có $$m \cdot n$$ phần tử. Mỗi phần tử là một tích vô hướng độ dài $$k$$, gồm $$k$$ phép nhân và chừng ấy phép cộng. Vậy một phép nhân ma trận tốn khoảng $$2mkn$$ phép tính. Một phép cộng hoặc phép nhân các số thập phân trong máy tính gọi là một **FLOP** (floating-point operation). Nhân hai ma trận $$4096 \times 4096$$ tốn $$2 \cdot 4096^3 \approx 1.4 \times 10^{11}$$ FLOP, tức khoảng 140 tỉ. Bài [[FLOPs and Memory of a Transformer]] dùng cách đếm này để ước lượng chi phí của một mô hình ngôn ngữ.

### Góc nhìn tích ngoài {#the-outer-product-view}

Có một cách thứ ba để đọc một tích. Nó bắt đầu từ một cột nhân một hàng, gọi là **tích ngoài** (outer product). Ở đây một ma trận $$2 \times 1$$ được nhân với một ma trận $$1 \times 2$$, nên kết quả có cỡ $$2 \times 2$$, và mỗi phần tử là một số của cột nhân một số của hàng:

$$
\begin{bmatrix} 2 \\ 1 \end{bmatrix} \begin{bmatrix} 3 & 4 \end{bmatrix} = \begin{bmatrix} 6 & 8 \\ 3 & 4 \end{bmatrix}.
$$

Kết quả có bốn con số, nhưng chúng không độc lập với nhau: cả hai hàng đều là bội của $$(3, 4)$$, và cả hai cột đều là bội của $$(2, 1)$$. Dù bạn đưa vào đầu vào nào, đầu ra cũng nằm trên đường thẳng qua $$(2, 1)$$. Ta nói một ma trận như vậy có **hạng 1** ([[Span, Basis and Rank]] giải thích đầy đủ về hạng).

Mọi tích ma trận đều là tổng của các mảnh như thế. Mảnh thứ nhất là cột thứ nhất của $$A$$ nhân hàng thứ nhất của $$B$$, mảnh thứ hai là cột thứ hai của $$A$$ nhân hàng thứ hai của $$B$$, và cứ thế tiếp tục (trong công thức, column là cột và row là hàng):

$$
AB = \sum_{l=1}^{k} (\text{column } l \text{ of } A)\,(\text{row } l \text{ of } B).
$$

Đây vẫn là tổng trong quy tắc hàng nhân cột, chỉ khác thứ tự. Ở đó bạn lấy một phần tử của kết quả rồi cộng $$k$$ tích của nó lại. Ở đây bạn lấy tích thứ $$l$$ của mọi phần tử cùng lúc. Với kích thước bên trong $$k$$, có $$k$$ mảnh hạng 1 (hoặc hạng 0, nếu có cột hay hàng toàn số 0). Tổng của chúng có hạng tối đa là $$k$$, vì mọi đầu ra đều là tổ hợp của chỉ $$k$$ cột của $$A$$.

Học máy dùng góc nhìn này ở hai chỗ mà bạn sẽ gặp sau:

- [[Fine-Tuning and LoRA|LoRA]] điều chỉnh một mô hình đã huấn luyện bằng cách cộng một phần thay đổi vào các ma trận lớn của nó. Thay vì một ma trận $$d \times d$$ đầy đủ, phần thay đổi được viết thành tích $$(d \times r)(r \times d)$$ với $$r$$ nhỏ. Với $$d = 4096$$ và $$r = 8$$, ma trận đầy đủ có $$4096^2 \approx 16.8$$ triệu con số, còn hai thừa số cộng lại chỉ có $$2 \cdot 4096 \cdot 8 = 65{,}536$$.
- Để huấn luyện một ma trận trọng số, bạn cần biết sai số thay đổi thế nào theo từng phần tử của nó. Với một nhóm mẫu huấn luyện, bảng các thay đổi này là tổng của các tích ngoài, mỗi mẫu một tích ([[Jacobian, Hessian and Matrix Calculus]]).

<details class="nb-more" markdown="1">
<summary markdown="span">Thử tính: các mảnh hạng 1 của ví dụ đang dùng có cộng lại thành $$AB$$ không?</summary>

Lấy $$A = \begin{bmatrix} 2 & -1 \\ 1 & 1 \end{bmatrix}$$ và $$B = \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix}$$. Cột 1 của $$A$$, $$(2, 1)$$, nhân hàng 1 của $$B$$, $$(0, -1)$$, cho $$\begin{bmatrix} 0 & -2 \\ 0 & -1 \end{bmatrix}$$. Cột 2 của $$A$$, $$(-1, 1)$$, nhân hàng 2 của $$B$$, $$(1, 0)$$, cho $$\begin{bmatrix} -1 & 0 \\ 1 & 0 \end{bmatrix}$$. Tổng của chúng là $$\begin{bmatrix} -1 & -2 \\ 1 & -1 \end{bmatrix}$$, đúng bằng $$AB$$ tìm được ở trên.

</details>

### Thứ tự là quan trọng, và chuyển vị đảo ngược thứ tự {#order-matters-and-the-transpose-reverses-it}

**Xoay trước hay kéo giãn trước.** Xoay một bức ảnh 90° rồi kéo giãn nó. Hoặc kéo giãn trước rồi mới xoay. Hai bức ảnh có giống nhau không?

Nói chung là không, nên $$AB \ne BA$$. Với hai ma trận của ta, $$AB = \begin{bmatrix} -1 & -2 \\ 1 & -1 \end{bmatrix}$$ nghĩa là "xoay 90°, rồi áp $$A$$". Thứ tự ngược lại, "áp $$A$$, rồi xoay", là $$BA = \begin{bmatrix} -1 & -1 \\ 2 & -1 \end{bmatrix}$$. Chẳng hạn, cột thứ nhất của nó là $$B$$ áp lên cột thứ nhất của $$A$$: $$B$$ xoay $$(2, 1)$$ đi 90° thành $$(-1, 2)$$.

Hình 1 cho thấy điều này trên một bức ảnh. Bức ảnh được đặt vào hình vuông cạnh 1, và mỗi điểm $$\mathbf{x}$$ của nó được đưa đến $$M\mathbf{x}$$, trong đó $$M$$ là một trong các ma trận $$A$$, $$AB$$ và $$BA$$.

<figure class="nb-fig">
<img src="/assets/img/notebook/matrices-photo-transforms.png" alt="Bốn ô hình cùng tỉ lệ. a: một bức ảnh ngôi chùa tháp lấp đầy hình vuông đơn vị, với một mũi tên cam dọc theo e₁ ở cạnh dưới và một mũi tên xanh dương dọc theo e₂ ở cạnh trái. b: bức ảnh sau khi áp A = [2 −1; 1 1], bị làm trượt thành một hình bình hành có các đỉnh tại 0, (2, 1), (1, 2) và (−1, 1); mũi tên cam giờ kết thúc tại (2, 1), mũi tên xanh dương tại (−1, 1). c: bức ảnh sau khi áp AB, một hình bình hành nằm bên trái gốc tọa độ với ngôi chùa bị lộn ngược và nghiêng. d: bức ảnh sau khi áp BA, một hình bình hành khác đứng thẳng bên trái gốc tọa độ, ngôi chùa nằm nghiêng. Các ô b đến d ghi chú rằng diện tích được nhân 3; hình vuông đơn vị nét đứt đánh dấu vị trí ban đầu của bức ảnh." loading="lazy">
<figcaption>Hình 1. Các ma trận của ví dụ đang dùng áp lên một bức ảnh. (a) Ảnh gốc. (b) Sau A: đường thẳng vẫn thẳng, diện tích lớn gấp 3 lần. (c) Xoay trước, rồi A. (d) A trước, rồi xoay. Hai kết quả khác nhau, nên thứ tự có ý nghĩa. <a href="#figure-1-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Ảnh: Daniel Buechele, CC BY 2.0 (ảnh mẫu china.jpg của scikit-learn). Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

Các hệ số diện tích nhân với nhau: $$\det(AB) = \det A \cdot \det B$$. Lý do là $$AB$$ nhân diện tích với $$\det B$$ trước rồi với $$\det A$$. Phép xoay không làm thay đổi diện tích, nên $$\det B = 1$$, và cả $$AB$$ lẫn $$BA$$ đều có định thức $$3 \cdot 1 = 3$$. Thứ tự làm thay đổi nơi các điểm rơi vào, chứ không làm thay đổi diện tích.

**Chuyển vị** (transpose) $$A^\top$$ của một ma trận đổi hàng thành cột: hàng thứ nhất của $$A$$ trở thành cột thứ nhất của $$A^\top$$, và cứ thế tiếp tục, nên $$(A^\top)_{ij} = A_{ji}$$. Chuyển vị một tích thì đảo ngược thứ tự: $$(AB)^\top = B^\top A^\top$$. Kích thước cho thấy vì sao thứ tự phải đổi. Nếu $$A$$ có cỡ $$m \times k$$ và $$B$$ có cỡ $$k \times n$$, thì $$A^\top$$ có cỡ $$k \times m$$ và $$B^\top$$ có cỡ $$n \times k$$, và chỉ $$(n \times k)(k \times m)$$ là luôn khớp. Các phần tử cũng trùng nhau: phần tử $$(i, j)$$ của $$(AB)^\top$$ là $$(AB)_{ji}$$, tức hàng $$j$$ của $$A$$ nhân cột $$i$$ của $$B$$. Trong $$B^\top A^\top$$, phần tử $$(i, j)$$ là hàng $$i$$ của $$B^\top$$ nhân cột $$j$$ của $$A^\top$$, tức cũng chính hai dãy số đó.

## Lớp, batch và phần còn lại của ML {#layers-batches-and-the-rest-of-ml}

Trong bài [[Vectors]], một nơ-ron nhân các đầu vào với các trọng số của nó rồi cộng kết quả lại: đó là một tích vô hướng. Một **lớp** (layer) là một nhóm nơ-ron cùng nhận những đầu vào như nhau. Với 3 đầu vào và 2 nơ-ron, các trọng số tạo thành một ma trận $$W \in \mathbb{R}^{2 \times 3}$$, mỗi nơ-ron một hàng. Mỗi nơ-ron còn cộng thêm một con số riêng, gọi là **độ lệch** (bias); vector $$\mathbf{b}$$ chứa cả hai số này. Vậy với một đầu vào $$\mathbf{x}$$ viết thành cột, lớp này tính $$W\mathbf{x} + \mathbf{b}$$.

Trên thực tế, nhiều đầu vào được xử lý cùng lúc, gọi là một **batch**. Một batch gồm 64 đầu vào được lưu với mỗi đầu vào là một **hàng**, thành $$X \in \mathbb{R}^{64 \times 3}$$. Giờ mỗi đầu vào là một hàng $$\mathbf{x}^\top$$ chứ không phải một cột, nên ta cần công thức đã chuyển vị: $$(W\mathbf{x})^\top = \mathbf{x}^\top W^\top$$. Làm vậy cho cả 64 hàng cùng lúc, ta được một phép nhân duy nhất, $$X W^\top$$, rồi cộng $$\mathbf{b}$$ vào từng hàng. Kích thước khớp nhau: $$(64 \times 3)(3 \times 2) \to (64 \times 2)$$, mỗi đầu vào cho một hàng gồm 2 đầu ra.

Các bài sau dùng lại chính những phép nhân này:

- [[Neural Networks]]: một lớp tính $$\mathbf{h} = \sigma(W\mathbf{x} + \mathbf{b})$$, trong đó $$\sigma$$ là một hàm áp lên từng thành phần sau đó, chẳng hạn đổi các số âm thành 0.
- [[Linear Regression]] lưu dữ liệu trong một ma trận $$X$$, mỗi mẫu một hàng, và tính mọi dự đoán cùng lúc bằng $$\hat{\mathbf{y}} = X\mathbf{w}$$, trong đó $$\mathbf{w}$$ chứa các trọng số. Bộ trọng số tốt nhất được tìm bằng cách giải $$X^\top X \mathbf{w} = X^\top \mathbf{y}$$, trong đó $$\mathbf{y}$$ chứa các giá trị thật.
- [[Attention]] dùng ba loại phép nhân ma trận. Một loại biến các từ, tức các hàng của $$X$$, thành các query, $$Q = XW_Q$$, và thành các key theo cách tương tự. Một loại tính mọi tích vô hướng giữa query và key cùng lúc, $$QK^\top$$. Loại cuối cùng cộng thông tin từ các từ lại theo những trọng số thu được.
- [[Eigenvalues and Eigenvectors]] và [[Singular Value Decomposition|SVD]] tìm những hướng mà ma trận kéo giãn nhiều nhất. [[PCA]] dùng chúng để mô tả dữ liệu bằng ít con số hơn.
- [[How a GPU Works]]: GPU có những bộ phận chuyên dụng, trên chip NVIDIA gọi là Tensor Core, chỉ làm một việc là nhân các ma trận nhỏ.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tính $$A\mathbf{x}$$ với $$A = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$$ và $$\mathbf{x} = (1, -1)$$, một lần theo hàng và một lần theo cột.</summary>

Theo hàng: $$(1 \cdot 1 + 2 \cdot (-1),\ 3 \cdot 1 + 4 \cdot (-1)) = (-1, -1)$$. Theo cột: $$1 \cdot (1, 3) - 1 \cdot (2, 4) = (-1, -1)$$. Hai cách cho cùng kết quả, như mọi khi.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Viết ma trận đưa $$\mathbf{e}_1$$ tới $$(0, 2)$$ và $$\mathbf{e}_2$$ tới $$(1, 0)$$. Định thức của nó cho biết gì về phép biến đổi?</summary>

Những nơi chúng rơi vào chính là các cột: $$M = \begin{bmatrix} 0 & 1 \\ 2 & 0 \end{bmatrix}$$. Định thức của nó là $$\det M = 0 \cdot 0 - 1 \cdot 2 = -2$$. Số 2 nghĩa là phép biến đổi nhân đôi diện tích, còn dấu trừ nghĩa là nó lật úp mặt phẳng, như một tấm gương.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn muốn quay các điểm bằng $$R$$ trước rồi kéo giãn chúng bằng $$S$$. Ma trận nào làm việc đó trong một bước, $$SR$$ hay $$RS$$?</summary>

$$SR$$, vì $$(SR)\mathbf{x} = S(R\mathbf{x})$$: ma trận đứng sát vector tác dụng trước. $$RS$$ sẽ kéo giãn trước rồi mới quay, và nói chung đó là một phép biến đổi khác (xem [Thứ tự là quan trọng, và chuyển vị đảo ngược thứ tự](#order-matters-and-the-transpose-reverses-it)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao $$A = \begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix}$$ không có ma trận nghịch đảo? Hãy tìm hai đầu vào khác nhau mà nó đưa tới cùng một đầu ra.</summary>

$$\det A = 1 \cdot 4 - 2 \cdot 2 = 0$$. Cột thứ hai gấp đôi cột thứ nhất, nên mọi đầu ra đều là bội của $$(1, 2)$$ và cả mặt phẳng bị ép xuống một đường thẳng. Chẳng hạn, $$(2, -1)$$ đi tới $$2 \cdot (1, 2) - 1 \cdot (2, 4) = (0, 0)$$, và $$(0, 0)$$ cũng đi tới $$(0, 0)$$. Khi hai đầu vào có chung một đầu ra, không ma trận nào biết phải trả về đầu vào nào.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một batch $$X$$ gồm 32 embedding cỡ 768 (xếp theo hàng) đi qua một lớp không có độ lệch, với $$W \in \mathbb{R}^{256 \times 768}$$. Phép nhân nào cho ra đầu ra, kết quả có kích thước bao nhiêu, và tốn khoảng bao nhiêu FLOP?</summary>

$$XW^\top$$: kích thước là $$(32 \times 768)(768 \times 256) \to 32 \times 256$$, mỗi mẫu một hàng đầu ra. Nó tốn $$2 \cdot 32 \cdot 768 \cdot 256 \approx 1.26 \times 10^7$$ FLOP, tức khoảng 12.6 triệu. Viết `X @ W` sẽ lỗi, vì hai kích thước bên trong 768 và 256 khác nhau. `X * W` cũng lỗi: nó nhân các phần tử ở cùng vị trí, mà 32 hàng thì không ghép cặp được với 256 hàng.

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
