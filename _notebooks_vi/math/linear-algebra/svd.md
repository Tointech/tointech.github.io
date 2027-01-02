---
title: Singular Value Decomposition
subtitle: "Phân tích giá trị kỳ dị"
updated: 2027-01-02
order: 7
tags: [linear-algebra]
aliases: [SVD]
---

> **Vì sao quan trọng?** Mọi ma trận, kể cả ma trận không vuông, đều làm lần lượt ba việc: xoay, kéo giãn dọc theo các trục vuông góc, rồi xoay lần nữa. Phân tích giá trị kỳ dị (SVD) tìm ra các trục đó và mức kéo giãn của mỗi trục. Nhờ vậy ta có một cách đáng tin cậy để tính hạng trên máy tính, và cách tốt nhất để thay một ma trận lớn bằng một ma trận hạng thấp, cần ít con số hơn. Ta cũng có ma trận giả nghịch đảo, dùng để giải các bài toán bình phương tối thiểu, và [[PCA]].

**Cần biết trước:** [[Eigenvalues and Eigenvectors]] · [[Span, Basis and Rank]]<br>**Đọc tiếp:** [[PCA]] · [[Linear Regression]] · [[Embeddings]]
{: .nb-path}

## Mọi ma trận đều biến đường tròn thành elip {#every-matrix-turns-a-circle-into-an-ellipse}

Một ma trận làm mọi điểm của mặt phẳng di chuyển, và kết quả có thể trông rất rối. **Phân tích giá trị kỳ dị** (singular value decomposition, SVD) nói rằng luôn chỉ có ba bước giống nhau: xoay, kéo giãn, rồi xoay lần nữa. Cách dễ thấy nhất là xem điều gì xảy ra với một đường tròn.

Lấy ma trận

$$
A = \begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix}
$$

và áp nó lên mọi điểm của đường tròn đơn vị, tức tập hợp mọi vector dài 1.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/svd.svg" alt="" width="120" height="84">
<div markdown="1">

**Đưa vào một đường tròn.** Hình thu được trông thế nào? Và nếu vẽ hai mũi tên vuông góc bên trong đường tròn, sau khi biến đổi chúng có thể vẫn vuông góc không?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="svd" data-config='{"m":[[3,0],[4,5]]}'></div>
<figcaption>Bấm Phát. Mũi tên cam v₁ = (1, 1)/√2 và mũi tên xanh lá v₂ = (−1, 1)/√2 lúc đầu vuông góc. Sau ba bước, đường tròn thành một elip, còn hai mũi tên nằm đúng trên trục dài và trục ngắn của nó. Độ dài của chúng lúc này là σ₁ = √45 ≈ 6.71 và σ₂ = √5 ≈ 2.24. Mục "Tính tay ví dụ 2 × 2" cho thấy cách tìm các mũi tên và độ dài này.</figcaption>
</figure>

Bạn thấy gì?

- **Đường tròn thành elip.** Xoay một đường tròn không làm thay đổi gì, kéo giãn nó theo hai trục vuông góc thì được một elip, và xoay một elip thì vẫn là elip.
- **Hai mũi tên cuối cùng lại vuông góc**, nằm dọc theo hai trục của elip. Phần lớn các cặp vuông góc khác không được như vậy. Chẳng hạn, $$(1, 0)$$ và $$(0, 1)$$ được đưa đến $$(3, 4)$$ và $$(0, 5)$$, có tích vô hướng bằng 20, không phải 0.
- **Chỉ bước ở giữa làm thay đổi hình dạng.** Bước đầu và bước cuối chỉ xoay hình.

Bây giờ hãy đặt tên cho từng phần. Hai hướng đầu vào đặc biệt là các vector đơn vị $$\mathbf{v}_1$$ và $$\mathbf{v}_2$$. Ma trận đưa chúng tới hai hướng vuông góc, cho bởi các vector đơn vị $$\mathbf{u}_1$$ và $$\mathbf{u}_2$$, và kéo giãn chúng với các hệ số $$\sigma_1 \ge \sigma_2$$ (sigma):

$$
A\mathbf{v}_1 = \sigma_1 \mathbf{u}_1, \qquad A\mathbf{v}_2 = \sigma_2 \mathbf{u}_2 .
$$

SVD nói rằng các hướng và hệ số như vậy tồn tại với **mọi** ma trận.

Điều này khác với [[Eigenvalues and Eigenvectors|vector riêng]]. Một vector riêng phải nằm yên trên đường thẳng của nó, $$A\mathbf{v} = \lambda \mathbf{v}$$. Các hướng như vậy không nhất thiết vuông góc, có ma trận không có hướng thực nào như vậy, và chỉ ma trận vuông mới có thể có chúng. Ở đây hướng đầu ra $$\mathbf{u}$$ được phép khác hướng đầu vào $$\mathbf{v}$$. Nhờ sự tự do này, với mọi ma trận ta đều tìm được các hướng vuông góc.

## Phép phân tích {#the-decomposition}

Ba bước trong hình động chính là ba ma trận. Đặt các hướng đầu vào $$\mathbf{v}_i$$ vào các cột của một ma trận $$V$$ và các hướng đầu ra $$\mathbf{u}_i$$ vào các cột của một ma trận $$U$$. Đặt các hệ số $$\sigma_i$$ lên đường chéo của một ma trận $$\Sigma$$ (chữ sigma hoa), các ô còn lại bằng 0. (Ở các bài khác, $$\Sigma$$ là ma trận hiệp phương sai. Ở đây thì không phải.)

1. Cột $$i$$ của $$AV$$ là $$A\mathbf{v}_i$$, còn cột $$i$$ của $$U\Sigma$$ là $$\sigma_i \mathbf{u}_i$$.
2. Theo các phương trình ở trên, $$A\mathbf{v}_i = \sigma_i \mathbf{u}_i$$. Vậy mọi cột đều khớp nhau, và $$AV = U\Sigma$$.
3. Các cột của $$V$$ là những vector đơn vị vuông góc với nhau, nên $$V^{-1} = V^\top$$ ([[Span, Basis and Rank]]). Nhân $$V^\top$$ vào bên phải cả hai vế:

$$
A = U \Sigma V^\top .
$$

Để áp $$A$$ lên một vector $$\mathbf{x}$$, hãy tính $$A\mathbf{x} = U\big(\Sigma (V^\top \mathbf{x})\big)$$ từ phải sang trái, như trong hình động:

1. $$V^\top$$ **xoay** $$\mathbf{x}$$. Phép xoay này đưa $$\mathbf{v}_1$$ về trục tọa độ thứ nhất, $$\mathbf{v}_2$$ về trục thứ hai, và cứ thế tiếp tục.
2. $$\Sigma$$ **kéo giãn** trục thứ $$i$$ với hệ số $$\sigma_i$$. Nếu $$A$$ có ít hàng hơn cột, nó còn bỏ các thành phần cuối. Nếu có nhiều hàng hơn, nó thêm các số 0 vào cuối.
3. $$U$$ **xoay** kết quả, sao cho trục thứ nhất rơi vào $$\mathbf{u}_1$$, trục thứ hai rơi vào $$\mathbf{u}_2$$, và cứ thế tiếp tục.

(Phép xoay ở đây có thể kèm một phép đối xứng, như khi soi gương.)

Với ma trận $$A$$ có $$m$$ hàng và $$n$$ cột, đầu vào có $$n$$ thành phần và đầu ra có $$m$$ thành phần:

- $$V$$ có cỡ $$n \times n$$ và trực giao ($$V^\top V = I$$); các cột $$\mathbf{v}_i$$ của nó là các **vector kỳ dị phải** (right singular vectors), tạo thành một cơ sở trực chuẩn của không gian đầu vào.
- $$U$$ có cỡ $$m \times m$$ và trực giao; các cột $$\mathbf{u}_i$$ của nó là các **vector kỳ dị trái** (left singular vectors), tạo thành một cơ sở trực chuẩn của không gian đầu ra.
- $$\Sigma$$ có cỡ $$m \times n$$, mọi phần tử đều bằng 0 trừ các **giá trị kỳ dị** (singular values) $$\sigma_1 \ge \sigma_2 \ge \dots \ge 0$$ nằm trên đường chéo.

Hầu hết các ứng dụng dùng một dạng khác của cùng công thức này. Tích của hai ma trận có thể viết thành tổng của các cột nhân với các hàng ([[Matrices]]). Ở đây, mỗi giá trị kỳ dị cho một mảnh $$\sigma_i \mathbf{u}_i \mathbf{v}_i^\top$$. Mỗi mảnh là một ma trận hạng 1, và mảnh có hệ số kéo giãn lớn nhất đứng đầu:

$$
A = \sum_{i=1}^{r} \sigma_i\, \mathbf{u}_i \mathbf{v}_i^\top ,
$$

trong đó $$r$$ là số giá trị kỳ dị khác 0. Ma trận trong hình động có hai mảnh (các vector được tính tay ở phần dưới):

$$
\begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix} = \begin{bmatrix} 1.5 & 1.5 \\ 4.5 & 4.5 \end{bmatrix} + \begin{bmatrix} 1.5 & -1.5 \\ -0.5 & 0.5 \end{bmatrix} .
$$

Bình phương các phần tử của $$A$$ có tổng là $$9 + 0 + 16 + 25 = 50$$. Với mảnh thứ nhất, có $$\sigma_1^2 = 45$$, tổng này là 45, còn với mảnh thứ hai, có $$\sigma_2^2 = 5$$, tổng này là 5. Vậy mảnh thứ nhất chiếm 90% của tổng, và mảnh thứ hai là một phần hiệu chỉnh nhỏ hơn.

Tổng này chỉ dùng $$r$$ cột đầu của $$U$$ và $$V$$, vì các cột còn lại sẽ bị nhân với 0. Chỉ giữ lại các cột đó, ta được **SVD thu gọn** (compact SVD), với $$U_r$$ cỡ $$m \times r$$, $$\Sigma_r$$ cỡ $$r \times r$$, và $$V_r$$ cỡ $$n \times r$$. Các thư viện cũng có thể trả về **thin SVD**, ví dụ bằng `np.linalg.svd(A, full_matrices=False)`. Bản này giữ $$\min(m, n)$$ cột đầu, kể cả những cột ứng với giá trị kỳ dị bằng 0.

## SVD từ đâu mà có {#where-the-svd-comes-from}

Vì sao một cặp vuông góc như vậy luôn tồn tại, và tìm nó bằng cách nào? Hãy nhìn vào độ dài. Bình phương độ dài của một vector là tích vô hướng của nó với chính nó, nên bình phương độ dài của $$A\mathbf{x}$$ là $$(A\mathbf{x})^\top (A\mathbf{x}) = \mathbf{x}^\top (A^\top A)\, \mathbf{x}$$. Ma trận $$A^\top A$$ là ma trận **đối xứng**, vì chuyển vị của nó lại là $$A^\top A$$. Một ma trận đối xứng luôn có các vector riêng vuông góc tạo thành một cơ sở ([[Eigenvalues and Eigenvectors]]). Các vector riêng này chính là các $$\mathbf{v}_i$$.

Vậy để tìm SVD, hãy tính các vector riêng của $$A^\top A$$, đó là các $$\mathbf{v}_i$$. Mỗi $$\sigma_i$$ là căn bậc hai của trị riêng ứng với $$\mathbf{v}_i$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Vì sao đúng: dựng SVD từng bước</summary>

Hãy bắt đầu lại từ bình phương độ dài của $$A\mathbf{x}$$:

$$
\lVert A\mathbf{x} \rVert^2 = \mathbf{x}^\top A^\top A\, \mathbf{x} .
$$

Ma trận $$A^\top A$$ có cỡ $$n \times n$$ và đối xứng. Theo định lý phổ ([[Eigenvalues and Eigenvectors]]), nó có một cơ sở trực chuẩn gồm các vector riêng $$\mathbf{v}_1, \dots, \mathbf{v}_n$$. Gọi các trị riêng của chúng là $$\lambda_1, \dots, \lambda_n$$, xếp từ lớn nhất đến nhỏ nhất. Bây giờ ta dựng SVD từ chúng:

1. Thay $$\mathbf{x} = \mathbf{v}_i$$ vào công thức. Vì $$A^\top A \mathbf{v}_i = \lambda_i \mathbf{v}_i$$ và $$\mathbf{v}_i$$ dài 1, ta được $$\lVert A\mathbf{v}_i \rVert^2 = \mathbf{v}_i^\top A^\top A \mathbf{v}_i = \lambda_i$$. Bình phương độ dài không bao giờ âm, nên $$\lambda_i \ge 0$$, và ta có thể đặt $$\sigma_i = \sqrt{\lambda_i} = \lVert A\mathbf{v}_i \rVert$$.
2. Với $$\sigma_i > 0$$, đặt $$\mathbf{u}_i = A\mathbf{v}_i / \sigma_i$$. Đây là một vector chia cho độ dài của chính nó, nên nó là vector đơn vị, và $$A\mathbf{v}_i = \sigma_i \mathbf{u}_i$$.
3. Các $$\mathbf{u}_i$$ vuông góc với nhau, vì $$A^\top A \mathbf{v}_j = \lambda_j \mathbf{v}_j$$ và các $$\mathbf{v}_i$$ vuông góc với nhau:

   $$
   \mathbf{u}_i^\top \mathbf{u}_j = \frac{\mathbf{v}_i^\top A^\top A\, \mathbf{v}_j}{\sigma_i \sigma_j} = \frac{\lambda_j\, \mathbf{v}_i^\top \mathbf{v}_j}{\sigma_i \sigma_j} = 0 \quad \text{for } i \neq j .
   $$

4. Các $$\mathbf{u}_i$$ tìm được đến đây là $$r$$ vector, mỗi vector ứng với một $$\sigma_i$$ khác 0. Nếu $$r < m$$, hãy thêm các vector đơn vị vuông góc bất kỳ cho đến khi có một cơ sở trực chuẩn của $$\mathbb{R}^m$$, không gian các vector có $$m$$ thành phần. Trong $$U\Sigma V^\top$$ chúng bị nhân với 0, nên chọn thế nào cũng được.

Vậy **các giá trị kỳ dị là căn bậc hai của các trị riêng của $$A^\top A$$**, và các vector kỳ dị phải là các vector riêng của nó. Lập luận tương tự với $$AA^\top$$ cho thấy các vector kỳ dị trái là các vector riêng của $$AA^\top$$. Nếu $$A$$ đối xứng và không có trị riêng âm, công thức $$Q\Lambda Q^\top$$ của nó trong bài [[Eigenvalues and Eigenvectors]] đã là một SVD. Nếu một ma trận đối xứng có trị riêng âm $$\lambda_i$$ thì $$\sigma_i = \lvert \lambda_i \rvert$$ và $$\mathbf{u}_i = -\mathbf{v}_i$$.

</details>

### Tính tay ví dụ 2 × 2 {#the-2--2-example-by-hand}

Với $$A = \begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix}$$:

1. $$A^\top A = \begin{bmatrix} 3 & 4 \\ 0 & 5 \end{bmatrix} \begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix} = \begin{bmatrix} 25 & 20 \\ 20 & 25 \end{bmatrix}$$.
2. Để tìm các trị riêng, hãy thử các vector $$(1, 1)$$ và $$(-1, 1)$$: $$\begin{bmatrix} 25 & 20 \\ 20 & 25 \end{bmatrix}$$ đưa $$(1, 1)$$ đến $$(45, 45)$$ và $$(-1, 1)$$ đến $$(-5, 5)$$. Vậy các trị riêng là $$45$$ và $$5$$. Chia cho độ dài $$\sqrt2$$ của chúng, ta được các vector riêng $$\mathbf{v}_1 = (1, 1)/\sqrt2$$ và $$\mathbf{v}_2 = (-1, 1)/\sqrt2$$.
3. Các giá trị kỳ dị: $$\sigma_1 = \sqrt{45} \approx 6.708$$ và $$\sigma_2 = \sqrt5 \approx 2.236$$.
4. $$A\mathbf{v}_1 = (3, 9)/\sqrt2$$. Chia cho $$\sigma_1 = \sqrt{45}$$ ta được $$(3, 9)/\sqrt{90}$$. Vì $$\sqrt{90} = 3\sqrt{10}$$, đây là $$\mathbf{u}_1 = (1, 3)/\sqrt{10}$$.
5. $$A\mathbf{v}_2 = (-3, 1)/\sqrt2$$. Chia cho $$\sigma_2 = \sqrt5$$ ta được $$\mathbf{u}_2 = (-3, 1)/\sqrt{10}$$.
6. Hai phép kiểm tra. Các hướng đầu ra vuông góc: $$\mathbf{u}_1^\top \mathbf{u}_2 = (-3 + 3)/10 = 0$$ ✓. Và $$\sigma_1 \sigma_2 = \sqrt{225} = 15$$ bằng $$\det A = 3 \cdot 5 - 0 \cdot 4 = 15$$ ✓. Điều này phải đúng, vì định thức cho biết $$A$$ phóng to diện tích bao nhiêu lần. Phép xoay không làm thay đổi diện tích, nên chỉ có hai hệ số kéo giãn làm thay đổi nó.

Vậy

$$
A = \underbrace{\frac{1}{\sqrt{10}}\begin{bmatrix} 1 & -3 \\ 3 & 1 \end{bmatrix}}_{U}\ \underbrace{\begin{bmatrix} \sqrt{45} & 0 \\ 0 & \sqrt5 \end{bmatrix}}_{\Sigma}\ \underbrace{\frac{1}{\sqrt2}\begin{bmatrix} 1 & 1 \\ -1 & 1 \end{bmatrix}}_{V^\top} .
$$

Dấu không cố định. Nếu đổi dấu cả $$\mathbf{v}_2$$ lẫn $$\mathbf{u}_2$$ thì SVD vẫn đúng, nên thư viện có thể trả về dấu khác. Với các dấu được chọn ở đây, $$U$$ và $$V^\top$$ là các phép xoay không kèm phép đối xứng, đúng như trong hình động.

Các chương trình tính SVD thường không tính $$A^\top A$$, vì làm vậy khiến sai số làm tròn nặng hơn (xem **Số điều kiện** ở dưới). Chúng làm việc trực tiếp trên $$A$$, bằng những phương pháp lặp ít mất độ chính xác hơn. Khi $$A$$ có số hàng lớn hơn nhiều so với số cột và không cần độ chính xác tối đa, đi qua $$A^\top A$$ vẫn là một lối tắt phổ biến. Trong scikit-learn, [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) mặc định làm vậy khi dữ liệu có ít hơn 1000 đặc trưng và số mẫu nhiều hơn 10 lần số đặc trưng.

## Các giá trị kỳ dị cho ta biết gì {#what-the-singular-values-tell-you}

**Hạng.** Áp tổng các mảnh lên một vector, ta được $$A\mathbf{x} = \sum_i \sigma_i (\mathbf{v}_i^\top \mathbf{x})\, \mathbf{u}_i$$. Vậy mọi đầu ra đều là tổ hợp của các $$\mathbf{u}_i$$ có $$\sigma_i > 0$$. [[Rank|Hạng]] là số hướng độc lập trong các đầu ra, nên nó bằng số giá trị kỳ dị khác 0. SVD còn cho ta cơ sở của hai không gian trong bài [[Span, Basis and Rank]]. Các vector $$\mathbf{u}_1, \dots, \mathbf{u}_r$$ là một cơ sở của không gian cột, nơi chứa mọi đầu ra. Các vector $$\mathbf{v}_{r+1}, \dots, \mathbf{v}_n$$ là một cơ sở của không gian null (null space), nơi chứa các đầu vào bị đưa về 0.

**Hạng số học.** Máy tính làm tròn số, nên một giá trị kỳ dị đáng lẽ bằng 0 thường được tính ra thành một số rất nhỏ. Một ma trận có các giá trị kỳ dị $$(10, 3, 10^{-9})$$ có hạng 3 trên giấy. Nhưng giá trị thứ ba nhỏ hơn giá trị thứ nhất mười tỉ lần, và có thể chỉ là sai số làm tròn, nên trên thực tế ta coi hạng là 2. Vì vậy cách đáng tin cậy để đo hạng trên máy tính là đếm số giá trị kỳ dị lớn hơn một ngưỡng nhỏ. Toàn bộ danh sách các giá trị kỳ dị gọi là **phổ** (spectrum). Phổ giảm càng nhanh thì càng cần ít mảnh để mô tả tốt ma trận.

**Độ kéo giãn lớn nhất.** Giá trị kỳ dị lớn nhất, $$\sigma_1 = \max_{\lVert \mathbf{x} \rVert = 1} \lVert A\mathbf{x} \rVert$$, là độ dài lớn nhất mà $$A$$ tạo ra từ một vector dài 1. Nó gọi là **chuẩn phổ** (spectral norm) và viết là $$\lVert A \rVert_2$$. Trong ví dụ của ta, nó bằng 6.71, dù không phần tử nào lớn hơn 5. Với một lớp mạng nhân với $$A$$, nó còn giới hạn mức thay đổi của đầu ra: nếu đầu vào dịch đi một khoảng $$\delta$$ (delta), đầu ra dịch đi nhiều nhất là $$\sigma_1 \delta$$. Một giới hạn như vậy gọi là hằng số Lipschitz. **Spectral normalization** (chuẩn hóa phổ) chia ma trận trọng số cho một ước lượng của $$\sigma_1$$, để giới hạn này còn khoảng 1. Người ta dùng nó trong [[Generative Adversarial Networks|GAN]] cho discriminator, mạng đánh giá xem một ảnh có thật hay không, để một thay đổi nhỏ của ảnh không thể làm đầu ra của mạng này thay đổi nhiều.

**Số điều kiện.** Số điều kiện (condition number) cho biết việc giải $$A\mathbf{x} = \mathbf{b}$$ có thể phóng đại một sai số trong $$\mathbf{b}$$ lên bao nhiêu. Lấy $$A = \begin{bmatrix} 1 & 0 \\ 0 & 0.001 \end{bmatrix}$$. Với $$\mathbf{b} = (1, 0)$$, nghiệm là $$(1, 0)$$. Giờ đổi $$\mathbf{b}$$ thành $$(1, 0.001)$$. Thay đổi này có độ dài 0.001, tức 0.1% độ dài của $$\mathbf{b}$$. Nghiệm trở thành $$(1, 1)$$. Nó đã thay đổi một lượng $$(0, 1)$$, có độ dài 1, tức 100% độ dài của nghiệm cũ. Sai số đã tăng 1000 lần, vì giải hệ là chia thành phần thứ hai cho hệ số kéo giãn nhỏ 0.001.

Sai số tính theo phần trăm như vậy gọi là sai số tương đối. Với ma trận vuông khả nghịch, mức tăng lớn nhất của nó là hệ số kéo giãn lớn nhất chia cho hệ số nhỏ nhất, $$\kappa = \sigma_1 / \sigma_n$$ (kappa). Ở đây nó bằng $$1 / 0.001 = 1000$$.

Đây cũng là lý do việc tính $$A^\top A$$ có rủi ro. Các giá trị kỳ dị của nó là $$\sigma_i^2$$, nên số điều kiện của nó là $$\kappa^2$$. Nếu $$\kappa = 10^4$$ thì nó thành $$10^8$$. Định dạng số phổ biến float32 giữ khoảng 7 chữ số có nghĩa, nên sai số làm tròn của nó vào khoảng $$10^{-7}$$ của một số. Nhân với $$10^8$$, một sai số như vậy có thể lớn hơn cả kết quả.

## Xấp xỉ hạng thấp tốt nhất {#the-best-low-rank-approximation}

**Bức ảnh từ 20 mảnh.** Một bức ảnh xám là một ma trận: mỗi phần tử là độ sáng của một pixel. Bức ảnh trong Hình 1 có 427 hàng và 427 cột, nên nó là tổng của 427 mảnh hạng một. Nếu chỉ giữ 20 mảnh có giá trị kỳ dị lớn nhất, bạn có còn nhận ra bức ảnh không?

Để chỉ giữ $$k$$ mảnh đầu, hãy dừng tổng sau $$k$$ số hạng:

$$
A_k = \sum_{i=1}^{k} \sigma_i\, \mathbf{u}_i \mathbf{v}_i^\top .
$$

**Định lý Eckart–Young** nói rằng không có ma trận nào khác có hạng $$k$$ trở xuống mà gần $$A$$ hơn. "Gần hơn" nghĩa là hiệu của hai ma trận có chuẩn nhỏ hơn. Điều này đúng với chuẩn phổ ở trên và với chuẩn Frobenius $$\lVert \cdot \rVert_F$$, tức căn bậc hai của tổng bình phương mọi phần tử. Độ lớn của sai số chỉ phụ thuộc vào các giá trị kỳ dị đã bị bỏ đi:

$$
\lVert A - A_k \rVert_2 = \sigma_{k+1}, \qquad \lVert A - A_k \rVert_F = \sqrt{\sigma_{k+1}^2 + \dots + \sigma_r^2} .
$$

Ý tưởng như sau. SVD sắp xếp các hướng của $$A$$ theo mức độ chúng bị kéo giãn. Đầu ra của một ma trận hạng $$k$$ chỉ có $$k$$ hướng độc lập, nên lựa chọn tốt nhất là giữ $$k$$ hướng bị kéo giãn nhiều nhất.

### Tính tay một xấp xỉ hạng một {#a-rank-one-approximation-by-hand}

Với một ma trận nhỏ $$2 \times 3$$, bạn có thể kiểm tra định lý bằng giấy bút. Ma trận dưới đây có các giá trị kỳ dị 5 và 3, nên bản hạng một tốt nhất của nó phải có sai số đúng bằng 3.

<details class="nb-more" markdown="1">
<summary markdown="span">Thử tính tay: bản hạng một tốt nhất của một ma trận 2 × 3</summary>

Lấy

$$
B = \begin{bmatrix} 3 & 2 & 2 \\ 2 & 3 & -2 \end{bmatrix} .
$$

Ở đây bắt đầu từ $$BB^\top = \begin{bmatrix} 17 & 8 \\ 8 & 17 \end{bmatrix}$$ thì dễ hơn, vì nó chỉ có cỡ $$2 \times 2$$, còn $$B^\top B$$ có cỡ $$3 \times 3$$. Nó đưa $$(1, 1)$$ đến $$(25, 25)$$ và $$(1, -1)$$ đến $$(9, -9)$$. Vậy các trị riêng của nó là $$25$$ và $$9$$, và $$\sigma_1 = 5$$, $$\sigma_2 = 3$$. Các vector riêng của $$BB^\top$$ là các vector kỳ dị trái, nên $$\mathbf{u}_1 = (1, 1)/\sqrt2$$. Vector kỳ dị phải tính từ $$\mathbf{v}_1 = B^\top \mathbf{u}_1 / \sigma_1 = (5, 5, 0)/(5\sqrt2) = (1, 1, 0)/\sqrt2$$. Xấp xỉ hạng một tốt nhất là

$$
B_1 = 5\, \mathbf{u}_1 \mathbf{v}_1^\top = \frac{5}{2}\begin{bmatrix} 1 & 1 & 0 \\ 1 & 1 & 0 \end{bmatrix} = \begin{bmatrix} 2.5 & 2.5 & 0 \\ 2.5 & 2.5 & 0 \end{bmatrix},
$$

$$
B - B_1 = \begin{bmatrix} 0.5 & -0.5 & 2 \\ -0.5 & 0.5 & -2 \end{bmatrix} .
$$

Phần sai số có bốn phần tử có độ lớn 0.5 và hai phần tử có độ lớn 2. Tổng bình phương của chúng là $$4 \cdot 0.25 + 2 \cdot 4 = 9 = \sigma_2^2$$, nên sai số Frobenius bằng 3, đúng như định lý nói. Trong $$B_1$$, hai hàng giống nhau, $$(2.5, 2.5, 0)$$, chính là trung bình của hai hàng của $$B$$. Phần sai số cho biết mỗi hàng của $$B$$ lệch bao nhiêu so với trung bình đó, như 2 và −2 ở cột thứ ba.

</details>

### Tiết kiệm được bao nhiêu bộ nhớ {#how-much-storage-this-saves}

Để lưu một xấp xỉ hạng $$k$$ của ma trận $$m \times n$$, bạn cần $$k$$ cột của $$U$$, mỗi cột $$m$$ số, $$k$$ cột của $$V$$, mỗi cột $$n$$ số, và $$k$$ giá trị kỳ dị. Tổng cộng là $$k(m + n + 1)$$ số thay vì $$mn$$ số. Với một ảnh xám có $$512 \times 512 = 262{,}144$$ pixel:

| hạng k | số lượng số cần lưu | tỉ lệ so với 262,144 |
|---|---|---|
| 5 | 5,125 | 2.0% |
| 20 | 20,500 | 7.8% |
| 50 | 51,250 | 19.6% |

Mỗi bản trông đẹp đến đâu còn tùy vào việc các giá trị kỳ dị của ảnh giảm nhanh thế nào. Ở bức ảnh trong Hình 1, chúng giảm nhanh: giá trị thứ 50 chỉ bằng 1.3% giá trị thứ nhất. Nhiễu ngẫu nhiên thì khác. Ở đó giá trị thứ 50 vẫn bằng 80% giá trị thứ nhất, nên nhiễu trải ra trên mọi mảnh. Vì vậy, nếu một bức ảnh có nhiễu, bỏ các mảnh phía sau sẽ loại đi nhiều nhiễu mà chỉ mất một chút hình ảnh.

<figure class="nb-fig">
<img src="/assets/img/notebook/svd-photo-low-rank.png" alt="Năm ô hình. a: các giá trị kỳ dị theo thang log, vẽ theo chỉ số, cho một ảnh xám 427 x 427 (xanh dương) và cho nhiễu mô phỏng cùng kích thước (cam); giá trị của ảnh giảm từ 266 xuống khoảng 3 trong 50 giá trị đầu và tiếp tục giảm, giá trị của nhiễu bắt đầu gần 4 và giảm chậm. b: sai số tương đối của xấp xỉ hạng k theo k, trục log; đường Eckart–Young màu xanh của ảnh giảm từ 0.29 tại k = 1 về 0, các vòng tròn là sai số đo trực tiếp nằm đúng trên đường đó; đường màu cam cho ảnh có nhiễu, đo so với ảnh sạch, đi xuống theo nó tới cực tiểu 0.126 tại k = 53 (đường nét đứt) rồi tăng lên 0.153. c đến e: ảnh tái tạo ở hạng 5, hạng 20 và hạng 50 của bức ảnh, một ngôi chùa tháp bên hồ; hạng 5 chỉ cho các dải ngang và dọc mờ, hạng 20 cho thấy rõ tòa nhà, hạng 50 thêm cây cối và chi tiết mái. Chú thích dưới các ảnh ghi 2.3%, 9.4% và 23.4% lượng số cần lưu, với sai số 18.0%, 13.2% và 9.6%." loading="lazy">
<figcaption>Hình 1. SVD của một ảnh chụp xám 427 × 427. (a) Các giá trị kỳ dị của ảnh (xanh dương) giảm nhanh, còn của nhiễu ngẫu nhiên cùng kích thước (cam) thì giảm chậm. (b) Sai số khi chỉ giữ k mảnh. Các sai số đo được (vòng tròn) nằm đúng trên đường mà định lý Eckart–Young dự đoán. Với một bản ảnh có nhiễu (cam), sai số nhỏ nhất ở k = 53 rồi tăng lên, vì các mảnh phía sau chủ yếu thêm nhiễu. (c–e) Giữ 5, 20 và 50 mảnh cần 2.3%, 9.4% và 23.4% lượng số. Với 20 mảnh, bạn đã nhận ra được tòa nhà. <a href="#figure-1-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Ảnh: Daniel Buechele, CC BY 2.0 (ảnh mẫu china.jpg của scikit-learn). Nhiễu là mô phỏng. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Giả nghịch đảo và bình phương tối thiểu {#the-pseudo-inverse-and-least-squares}

Nếu $$A\mathbf{x} = \mathbf{b}$$ không có nghiệm đúng, hoặc có vô số nghiệm, thì sao? Hãy chạy ngược ba bước. Trước hết hoàn tác phép xoay $$U$$. Rồi chia cho từng $$\sigma_i$$ thay vì nhân, và dùng số 0 cho những hướng có $$\sigma_i = 0$$, vì không thể chia cho 0. Cuối cùng hoàn tác phép xoay $$V^\top$$. Kết quả là một nghiệm bình phương tối thiểu: không có $$\mathbf{x}$$ nào khác làm cho độ dài của $$A\mathbf{x} - \mathbf{b}$$ nhỏ hơn. [[Linear Regression]] cũng đi tìm loại nghiệm này.

<details class="nb-more" markdown="1">
<summary markdown="span">Công thức, và vì sao giá trị kỳ dị quá nhỏ lại nguy hiểm</summary>

Viết bằng ma trận, ba bước chạy ngược là

$$
A^{+} = V \Sigma^{+} U^\top, \qquad \Sigma^{+} = \text{transpose of } \Sigma \text{ with each nonzero } \sigma_i \text{ replaced by } 1/\sigma_i .
$$

Trong công thức trên, Σ⁺ là chuyển vị của Σ, trong đó mỗi σᵢ khác 0 được thay bằng 1/σᵢ. Ma trận $$A^{+}$$ gọi là **giả nghịch đảo Moore–Penrose** (pseudo-inverse). Nó cho $$\mathbf{x}^{+} = A^{+}\mathbf{b} = \sum_{i \le r} \frac{\mathbf{u}_i^\top \mathbf{b}}{\sigma_i}\, \mathbf{v}_i$$. Trong mỗi số hạng, $$\mathbf{u}_i^\top \mathbf{b}$$ là phần của $$\mathbf{b}$$ nằm dọc theo hướng đầu ra $$\mathbf{u}_i$$, phép chia hoàn tác việc kéo giãn, và $$\mathbf{v}_i$$ là hướng đầu vào tương ứng.

Những phần của $$\mathbf{b}$$ mà $$A$$ không tạo ra được thì bị bỏ qua. Khi đó sai số còn lại $$A\mathbf{x} - \mathbf{b}$$ là nhỏ nhất có thể. Các hướng thuộc không gian null nhận trọng số 0, vì chúng làm $$\mathbf{x}$$ dài thêm mà không thay đổi $$A\mathbf{x}$$. Vậy trong mọi nghiệm bình phương tối thiểu, $$\mathbf{x}^{+}$$ là nghiệm ngắn nhất. Đó là cách bài toán hồi quy có các cột phụ thuộc nhau trong bài [[Span, Basis and Rank]] nhận được đáp án $$(\tfrac13, \tfrac13, \tfrac23)$$.

Công thức này cũng chỉ ra một mối nguy. Nếu $$\sigma_i = 0.001$$, mọi nhiễu trong $$\mathbf{u}_i^\top \mathbf{b}$$ bị nhân với 1000. Có hai cách chữa phổ biến. Bạn có thể **cắt bớt** (truncate), tức là coi mọi $$\sigma_i$$ dưới một ngưỡng là 0. Hoặc bạn có thể dùng **ridge regression** (hồi quy ridge), thêm một khoản phạt $$\lambda \lVert \mathbf{x} \rVert^2$$ cho các nghiệm dài; ở đây $$\lambda > 0$$ là một con số bạn chọn, không phải trị riêng. Nghiệm của nó có $$\sigma_i / (\sigma_i^2 + \lambda)$$ ở chỗ của $$1/\sigma_i$$. Với $$\lambda = 0.01$$, hệ số kéo giãn $$\sigma_i = 10$$ cho 0.09999 thay vì 0.1, gần như không đổi. Nhưng $$\sigma_i = 0.001$$ cho khoảng 0.1 thay vì 1000. Vậy hồi quy ridge, một dạng của [[Regularization|chính quy hóa]], làm yếu dần các hướng nhỏ, còn cắt bớt thì loại bỏ hẳn chúng.

</details>

## PCA là SVD của dữ liệu đã trừ trung bình {#pca-is-the-svd-of-the-centred-data}

Hãy hình dung dữ liệu là một đám mây điểm. PCA tìm những hướng mà đám mây dài nhất. SVD cho ngay các hướng đó. Đặt dữ liệu vào một ma trận $$X$$, mỗi mẫu một hàng và mỗi đặc trưng một cột, rồi trừ đi trung bình của từng cột, để tâm đám mây nằm ở gốc tọa độ. Bây giờ gọi $$n$$ là số mẫu, và $$X = U\Sigma V^\top$$ là SVD. Khi đó:

- các hướng mà [[Principal Component Analysis|PCA]] tìm, gọi là các hướng chính, là các vector kỳ dị phải $$\mathbf{v}_i$$;
- phương sai theo hướng $$i$$ là $$\sigma_i^2 / (n - 1)$$;
- tọa độ của các mẫu theo những hướng này, gọi là điểm thành phần chính (principal component scores), là các hàng của $$XV = U\Sigma$$.

Để thấy vì sao, hãy dùng ma trận hiệp phương sai, mà với dữ liệu đã trừ trung bình là $$C = X^\top X / (n - 1)$$. PCA lấy các vector riêng của nó, và các trị riêng là phương sai dọc theo chúng ([[Eigenvalues and Eigenvectors]]). Thay $$X = U\Sigma V^\top$$ vào công thức. Vì $$U^\top U = I$$, ma trận $$U$$ biến mất:

$$
C = \frac{V \Sigma^\top U^\top U \Sigma V^\top}{n - 1} = V\, \frac{\Sigma^\top \Sigma}{n - 1}\, V^\top .
$$

Ma trận ở giữa là ma trận đường chéo, với các số $$\sigma_i^2 / (n - 1)$$. Vậy biểu thức này có dạng $$Q\Lambda Q^\top$$: các cột của $$V$$ là các vector riêng của $$C$$, và $$\sigma_i^2/(n-1)$$ là các trị riêng của nó. Điểm thành phần chính suy ra từ $$XV = U\Sigma V^\top V = U\Sigma$$, vì $$V^\top V = I$$.

Tính PCA từ SVD của $$X$$, thay vì từ $$X^\top X$$, giúp tránh bình phương số điều kiện. Với dữ liệu lớn, ta thường chỉ cần $$k$$ vector kỳ dị đầu tiên. Power iteration ([[Eigenvalues and Eigenvectors]]) và randomized SVD, vốn trước hết nhân $$X$$ với vài vector ngẫu nhiên để được một ma trận nhỏ hơn nhiều, tìm được chúng mà không cần tính toàn bộ SVD. Theo định lý Eckart–Young, chỉ giữ $$k$$ hướng đầu tiên cũng chính là bản hạng $$k$$ của dữ liệu đã trừ trung bình có sai số bình phương nhỏ nhất.

## Cấu trúc hạng thấp trong mô hình {#low-rank-structure-in-models}

Một số ma trận lớn trong học máy giống như bức ảnh ở trên: vài hướng đã mang phần lớn nội dung. Người ta dùng điều này để làm các lớp nhỏ lại, để điều chỉnh một mô hình mà chỉ huấn luyện ít con số, và để tìm trục trặc khi huấn luyện.

- **Embedding từ số lần xuất hiện của từ.** Một [[Embeddings|embedding]] là một vector đại diện cho một từ. Latent semantic analysis (LSA, phân tích ngữ nghĩa tiềm ẩn) bắt đầu từ một bảng đếm số lần mỗi từ xuất hiện trong mỗi văn bản. Nó đánh lại trọng số cho các số đếm, chẳng hạn để những từ có mặt trong mọi văn bản được tính ít hơn, rồi giữ $$k$$ vector kỳ dị đầu tiên. Khi đó các hàng của $$U_k \Sigma_k$$ là các vector từ. Những phương pháp sau này như word2vec học các vector tương tự bằng cách dự đoán những từ nào xuất hiện gần nhau. Người ta đã chứng minh rằng mục tiêu huấn luyện của chúng cũng ngầm phân tích một ma trận thành nhân tử: ma trận đo xem hai từ xuất hiện cùng nhau nhiều hơn mức ngẫu nhiên bao nhiêu, trừ đi một hằng số.
- **Nén một lớp đã huấn luyện.** Thay ma trận trọng số $$W$$ cỡ $$m \times n$$ bằng $$k$$ mảnh đầu của nó, lưu dưới dạng hai ma trận $$U_k \Sigma_k$$ ($$m \times k$$) và $$V_k^\top$$ ($$k \times n$$). Một lớp trở thành hai lớp nhỏ hơn, và số phép nhân cho mỗi đầu vào giảm từ $$mn$$ xuống $$k(m + n)$$. Với $$m = 1000$$, $$n = 800$$ và $$k = 30$$, đó là 54,000 thay vì 800,000.
- **Adapter hạng thấp.** Để điều chỉnh một mô hình đã huấn luyện cho một tác vụ mới, [[Fine-Tuning and LoRA|LoRA]] giữ nguyên $$W$$ và chỉ học phần thay đổi $$\Delta W$$, viết thành tích của hai ma trận mỏng như ở trên. Cách này giả định rằng phần thay đổi có thể được mô tả tốt bằng vài hướng, ngay cả khi bản thân $$W$$ thì không.
- **Tìm trục trặc khi huấn luyện.** Đặt các vector đầu ra của một lớp, ứng với nhiều đầu vào, vào các hàng của một ma trận rồi xem các giá trị kỳ dị của nó. Nếu vài giá trị lớn hơn hẳn tất cả các giá trị còn lại, các vector chỉ dùng vài chiều trong số các chiều của chúng. Trong [[Contrastive Learning]], đây là một lỗi đã được biết đến, gọi là sụp đổ biểu diễn (collapse): các đầu vào khác nhau nhận gần như cùng một vector, hoặc các vector chỉ nằm theo vài hướng.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tìm các giá trị kỳ dị và vector kỳ dị của $$A = \begin{bmatrix} 0 & 2 \\ 1 & 0 \end{bmatrix}$$.</summary>

$$A^\top A = \begin{bmatrix} 1 & 0 \\ 0 & 4 \end{bmatrix}$$. Nó nhân $$(0, 1)$$ với 4 và $$(1, 0)$$ với 1. Vậy $$\sigma_1 = \sqrt4 = 2$$ với $$\mathbf{v}_1 = (0, 1)$$, và $$\sigma_2 = 1$$ với $$\mathbf{v}_2 = (1, 0)$$. Khi đó $$\mathbf{u}_1 = A\mathbf{v}_1 / 2 = (1, 0)$$ và $$\mathbf{u}_2 = A\mathbf{v}_2 / 1 = (0, 1)$$. Kiểm tra: $$\det A = 0 \cdot 0 - 2 \cdot 1 = -2$$, và $$\sigma_1 \sigma_2 = 2 = \lvert \det A \rvert$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Phép trượt $$\begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}$$ có cả hai trị riêng bằng 1. Điều đó có nghĩa là nó không kéo giãn vector nào không?</summary>

Không. $$A^\top A = \begin{bmatrix} 1 & 1 \\ 1 & 2 \end{bmatrix}$$ có phương trình đặc trưng $$(1 - \lambda)(2 - \lambda) - 1 = \lambda^2 - 3\lambda + 1 = 0$$, với các nghiệm $$(3 \pm \sqrt5)/2 \approx 2.618$$ và $$0.382$$. Các giá trị kỳ dị là căn bậc hai của chúng, $$\sigma_1 \approx 1.618$$ và $$\sigma_2 \approx 0.618$$. Vậy có vector dài ra gấp 1.618 lần và có vector co lại còn 0.618 độ dài của nó. Trị riêng chỉ mô tả những vector nằm yên trên đường thẳng của chúng. Giá trị kỳ dị mô tả độ kéo giãn lớn nhất và nhỏ nhất trên mọi vector, và với ma trận không đối xứng hai thứ này có thể khác nhau.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một ma trận có các giá trị kỳ dị 10, 4, 2 và 1. Xấp xỉ hạng 2 tốt nhất của nó có sai số chuẩn phổ và sai số Frobenius bằng bao nhiêu, và chiếm bao nhiêu phần chuẩn Frobenius của ma trận?</summary>

Xấp xỉ hạng 2 tốt nhất bỏ đi 2 và 1. Theo định lý Eckart–Young, sai số chuẩn phổ là giá trị lớn nhất bị bỏ, $$\sigma_3 = 2$$, và sai số Frobenius là $$\sqrt{2^2 + 1^2} = \sqrt5 \approx 2.24$$. Chuẩn Frobenius của cả ma trận tính bằng chính công thức đó khi không giữ lại gì, $$\lVert A \rVert_F = \sqrt{100 + 16 + 4 + 1} = 11$$. Vậy hai sai số bằng khoảng 18% và 20% của nó (xem [Xấp xỉ hạng thấp tốt nhất](#the-best-low-rank-approximation)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn lưu một ma trận $$1000 \times 800$$ dưới dạng SVD cắt bớt hạng 30. Bạn giữ bao nhiêu con số, so với cả ma trận?</summary>

$$30 \cdot (1000 + 800 + 1) = 54{,}030$$ số thay vì $$1000 \cdot 800 = 800{,}000$$, khoảng 6.8%. Xấp xỉ này có tốt hay không phụ thuộc vào các giá trị kỳ dị sau cái thứ 30. Sai số là căn bậc hai của tổng bình phương của chúng, nên nó chỉ nhỏ khi chúng nhỏ.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Giải bài toán bình phương tối thiểu bằng giả nghịch đảo cho ra các trọng số rất lớn và không ổn định. Giá trị kỳ dị khác 0 nhỏ nhất của $$A$$ là $$10^{-6}$$. Vì sao điều đó quan trọng, và bạn có thể làm gì?</summary>

Giả nghịch đảo chia $$\mathbf{u}_i^\top \mathbf{b}$$, phần của $$\mathbf{b}$$ dọc theo $$\mathbf{u}_i$$, cho $$\sigma_i$$. Với $$\sigma_i = 10^{-6}$$, mọi nhiễu trong phần đó bị nhân với $$10^6$$. Bạn có thể coi các giá trị kỳ dị quá nhỏ như vậy là 0 (cắt bớt). Hoặc bạn có thể dùng hồi quy ridge, vốn thay $$1/\sigma_i$$ bằng $$\sigma_i / (\sigma_i^2 + \lambda)$$ với một số $$\lambda > 0$$ được chọn. Với $$\lambda = 0.01$$, giá trị này khoảng $$10^{-4}$$ thay vì $$10^6$$.

</details>

## Tìm hiểu thêm {#learn-more}

- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): các chương về phép biến đổi tuyến tính, đổi cơ sở và vector riêng là phần chuẩn bị trực quan tốt nhất cho bài này.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 4 (Matrix Decompositions), các mục về phân tích giá trị kỳ dị và xấp xỉ ma trận.
- [Deep Learning book](https://www.deeplearningbook.org/): chương 2, mục 2.8 (Singular Value Decomposition) và 2.9 (Moore–Penrose pseudoinverse).
- [Introduction to Linear Algebra (Strang)](https://math.mit.edu/~gs/linearalgebra/): chương về phân tích giá trị kỳ dị.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Hình 1: toàn bộ số đo.** (a) Các giá trị kỳ dị giảm nhanh: σ₁ = 266, và σ₅₀ chỉ bằng 1.3% của σ₁. Nhiễu là một ma trận cùng kích thước chứa các số ngẫu nhiên mô phỏng từ phân phối chuẩn có trung bình 0 và độ lệch chuẩn 0.1, trong đó 0 là pixel đen và 1 là pixel trắng (seed ngẫu nhiên 0). σ₅₀ của nó vẫn bằng 80% σ₁ của nó.

(b) Sai số Frobenius tương đối ‖A − Aₖ‖_F / ‖A‖_F, tức sai số tính theo tỉ lệ so với chuẩn của cả bức ảnh. Đường liền là công thức Eckart–Young, tức căn bậc hai của tổng các σᵢ² bị bỏ đi; các vòng tròn là sai số đo bằng cách dựng Aₖ rồi lấy hiệu, và chúng khớp với công thức tới 2·10⁻¹⁶. Riêng hạng 1 đã giữ 91% bình phương chuẩn. Bình phương sai số là khoảng 9% còn lại, nên sai số bắt đầu chỉ ở mức 29%. Đường màu cam cộng nhiễu vào ảnh, cắt bớt SVD của ảnh nhiễu, rồi đo so với ảnh sạch. Riêng nhiễu đã gây sai số 15.3%; giữ 53 thành phần thì sai số giảm còn 12.6%, vì từ khoảng thành phần thứ 40 trở đi, các giá trị kỳ dị của ảnh nhỏ hơn những giá trị lớn nhất của nhiễu, nên các thành phần sau mang nhiều nhiễu hơn là hình ảnh.

(c–e) Ảnh tái tạo ở hạng 5, 20 và 50. Theo cách đếm lưu trữ ở trên, k(m + n + 1) số, chúng cần 2.3%, 9.4% và 23.4% so với 182,329 pixel; sai số tương đối là 18.0%, 13.2% và 9.6%. Hạng 5 chỉ cho bố cục thô, ghép từ các dải ngang và dọc (mỗi số hạng uᵢvᵢᵀ là một tích ngoài); hạng 20 cho thấy tòa nhà; hạng 50 bổ sung phần lớn chi tiết nhỏ.

</div>
