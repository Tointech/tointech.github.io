---
title: Principal Component Analysis
subtitle: "Phân tích thành phần chính"
updated: 2027-01-02
order: 2
tags: [unsupervised, dimensionality-reduction]
aliases: [PCA]
---
> **Vì sao quan trọng?** Các điểm dữ liệu có nhiều tọa độ thường nằm gần một đường thẳng, một mặt phẳng hay một không gian phẳng ít chiều khác. PCA (Principal Component Analysis) tìm ra các hướng mà dữ liệu biến thiên nhiều nhất. Chỉ giữ lại những hướng đó giúp dữ liệu gọn hơn, loại bớt nhiễu, và cho phép vẽ trên mặt phẳng những điểm có hàng trăm tọa độ.

**Cần biết trước:** [[Eigenvalues and Eigenvectors]] · [[Singular Value Decomposition]] · [[Expectation and Variance]] · [[Euclidean Distance]]<br>**Đọc tiếp:** [[Gaussian Mixture Models and EM]] · [[Autoencoders and VAEs]] · [[Embeddings]]
{: .nb-path}

## Dữ liệu "dẹt" hơn vẻ ngoài của nó {#data-that-is-flatter-than-it-looks}

Hãy đo chiều cao và sải tay của 500 người. Mỗi người là một điểm trong mặt phẳng, chẳng hạn $$(180, 183)$$ tính bằng centimét. Các điểm không lấp đầy mặt phẳng. Chúng tạo thành một hình elip mảnh nằm chéo, vì người cao thì tay dài. Vì vậy chỉ một con số, vị trí dọc theo trục dài của elip ("kích thước tổng thể"), đã mô tả một người gần như trọn vẹn. Con số thứ hai, khoảng cách tới trục đó, thì nhỏ với mọi người. **Principal Component Analysis** (PCA, phân tích thành phần chính) tìm ra những trục như vậy cho dữ liệu có số tọa độ bất kỳ. Nó cho các hướng có độ dài 1 và vuông góc với nhau (một tập trực chuẩn), sắp xếp theo mức độ dữ liệu biến thiên dọc theo chúng. Hãy giữ vị trí theo vài hướng đầu tiên và bỏ phần còn lại. Trong mọi cách mô tả kiểu này với cùng số tọa độ, đây là cách có sai số bình phương nhỏ nhất, như sẽ thấy ở dưới.

## Dời dữ liệu về tâm và hiệp phương sai {#centring-the-data-and-its-covariance}

Viết $$n$$ điểm dữ liệu, mỗi điểm có $$d$$ đặc trưng, thành các hàng của một ma trận $$X \in \mathbb{R}^{n \times d}$$. Phần tử $$x_{ij}$$ là đặc trưng $$j$$ của điểm $$i$$. Sau đó **dời** dữ liệu **về tâm** (centre): trừ mỗi cột cho trung bình của nó, để mọi đặc trưng có trung bình bằng 0. Ta muốn tìm các hướng mà dữ liệu trải rộng quanh điểm giữa của nó. Nếu bỏ qua bước này, các hướng được tính từ gốc tọa độ, và nếu dữ liệu nằm xa gốc thì hướng đầu tiên chủ yếu chỉ từ gốc tới điểm trung bình. **Ma trận hiệp phương sai mẫu** của dữ liệu đã dời về tâm là

$$
S = \frac{1}{n} X^\top X \in \mathbb{R}^{d \times d}, \qquad S_{jl} = \frac{1}{n} \sum_{i=1}^n x_{ij}\, x_{il} .
$$

Phần tử đường chéo $$S_{jj}$$ là phương sai của đặc trưng $$j$$, còn $$S_{jl}$$ là hiệp phương sai của hai đặc trưng $$j$$ và $$l$$, dương khi chúng có xu hướng cùng tăng ([[Expectation and Variance]]). Chẳng hạn, các điểm $$(1, 2), (3, 3), (5, 7)$$ có trung bình $$(3, 4)$$. Sau khi dời về tâm, chúng là $$(-2, -2), (0, -1), (2, 3)$$. Vậy $$S_{11} = (4 + 0 + 4)/3 = 2.67$$, $$S_{22} = (4 + 1 + 9)/3 = 4.67$$ và $$S_{12} = (4 + 0 + 6)/3 = 3.33$$. Một số chương trình chia cho $$n - 1$$ thay vì $$n$$, khiến ước lượng của phương sai đúng về trung bình. Với PCA, việc này chỉ nhân cả $$S$$ với cùng một hệ số và không làm thay đổi hướng nào.

Dữ liệu biến thiên bao nhiêu theo một hướng khác? Hãy mô tả hướng đó bằng một vector đơn vị $$u$$ (độ dài 1). Vị trí của điểm $$x_i$$, viết dưới dạng cột, dọc theo $$u$$ là tích vô hướng $$u^\top x_i$$, tức hình chiếu của nó. Các con số này có trung bình bằng 0 vì dữ liệu đã được dời về tâm, nên phương sai của chúng là trung bình của các bình phương:

$$
\frac{1}{n} \sum_{i=1}^n (u^\top x_i)^2 = \frac{1}{n} \sum_{i=1}^n u^\top x_i\, x_i^\top u = u^\top S\, u .
$$

Bước cuối dùng việc trung bình của các ma trận $$x_i x_i^\top$$ chính là $$S$$. Vậy $$u^\top S u$$ là phương sai của dữ liệu theo hướng $$u$$.

Đây là một ví dụ với hai đặc trưng, có phương sai là 4 và 1 và hiệp phương sai là 1.6. Khi đó $$u^\top S u = 4u_1^2 + 2 \times 1.6\, u_1 u_2 + u_2^2$$, với $$u_1, u_2$$ là hai phần tử của $$u$$ (chỉ ở đây; từ phần sau trở đi, $$u_1$$ và $$u_2$$ là những vector). Thử ba hướng. Đường chéo $$(1, 1)$$ có độ dài $$\sqrt2$$, nên được chia cho $$\sqrt2$$ để có độ dài 1:

| Hướng $$u$$ | Phương sai theo hướng đó, $$u^\top S u$$ |
| --- | --- |
| $$(1, 0)$$, chỉ đặc trưng thứ nhất | 4 |
| $$(0, 1)$$, chỉ đặc trưng thứ hai | 1 |
| $$(1, 1)/\sqrt2$$, đường chéo | $$(4 + 3.2 + 1)/2 = 4.1$$ |

Phương sai theo đường chéo lớn hơn phương sai của cả hai đặc trưng. Một hướng nằm giữa nó và trục thứ nhất còn có phương sai lớn hơn nữa: với $$u = (0.9, 0.436)$$, phương sai là $$4 \times 0.81 + 3.2 \times 0.9 \times 0.436 + 0.19 = 4.69$$. PCA đặt câu hỏi: $$u$$ nào làm $$u^\top S u$$ lớn nhất?

## Cực đại hóa phương sai {#maximizing-the-variance}

Cực đại hóa $$u^\top S u$$ với ràng buộc $$\lVert u \rVert^2 = 1$$ (không có ràng buộc này thì nhân đôi $$u$$ sẽ làm giá trị lớn gấp bốn, và không có giá trị lớn nhất). Một [[Lagrange Multipliers|nhân tử Lagrange]] $$\lambda$$ xử lý ràng buộc này: trừ đi $$\lambda$$ lần ràng buộc rồi cho gradient bằng 0.

$$
\mathcal{L}(u, \lambda) = u^\top S u - \lambda\, (u^\top u - 1)
$$

$$
\nabla_u \mathcal{L} = 2 S u - 2 \lambda u = 0
$$

$$
S u = \lambda u .
$$

Điều này nói rằng $$u$$ là một vector riêng của $$S$$: nhân với $$S$$ chỉ kéo giãn nó theo hệ số $$\lambda$$ ([[Eigenvalues and Eigenvectors]]). Giá trị lớn nhất phải nằm ở một trong các hướng này, và ở đó phương sai bằng $$u^\top S u = \lambda\, u^\top u = \lambda$$. Vậy giá trị lớn nhất là trị riêng lớn nhất $$\lambda_1$$, đạt được tại vector riêng $$u_1$$ của nó: đó là **thành phần chính thứ nhất**.

Thành phần thứ hai cực đại hóa phương sai trong số các hướng trực giao với $$u_1$$, và lập luận tương tự cho ra vector riêng của trị riêng lớn thứ hai, và cứ thế tiếp tục. Vì $$S$$ đối xứng, nó có $$d$$ vector riêng trực chuẩn $$u_1, \dots, u_d$$. Các trị riêng của chúng là phương sai, nên không có trị riêng nào âm, và ta đánh số chúng từ lớn đến nhỏ: $$\lambda_1 \ge \dots \ge \lambda_d \ge 0$$. Chúng là các thành phần chính, và

- $$\lambda_j$$ là phương sai của dữ liệu theo hướng $$u_j$$;
- vị trí theo hai thành phần khác nhau không tương quan với nhau. Hiệp phương sai của chúng là $$u_j^\top S u_l = \lambda_l\, u_j^\top u_l$$, bằng 0 khi $$j \ne l$$ vì hai vector vuông góc với nhau;
- tổng phương sai giữ nguyên: $$\sum_j \lambda_j = \operatorname{tr}(S) = \sum_j S_{jj}$$, tức tổng phương sai của các đặc trưng. Ở đây $$\operatorname{tr}$$ là vết (trace), tổng các phần tử trên đường chéo, luôn bằng tổng các trị riêng.

PCA xoay hệ trục tọa độ cho trùng với các trục của hình elip dữ liệu, rồi bỏ đi những trục mà theo đó dữ liệu trải rất mỏng.

<figure class="nb-fig">
<div class="nb-widget" data-widget="pca" data-config='{"rho":0.8,"sx":2,"sy":1,"n":60}'></div>
<figcaption>Hình 1. Thử xem: các thanh trượt quy định độ trải rộng của đám điểm theo x và y cùng hệ số tương quan ρ giữa chúng; PC1 và PC2 (màu cam và màu xanh lá) là thành phần chính thứ nhất và thứ hai, được vẽ dài hai độ lệch chuẩn (2√λ) về mỗi phía. Khi ρ = 0, các trục trùng với trục x và y; tăng ρ thì chúng xoay đi. Với độ trải rộng bằng nhau và ρ = 0, đám điểm có dạng tròn, hai trị riêng bằng nhau, và không hướng nào đặc biệt. Bật phép chiếu để thay mỗi điểm bằng điểm gần nó nhất trên đường PC1; sai số bình phương trung bình của việc này đúng bằng λ₂. Kéo một điểm ra thật xa và quan sát nó làm PC1 xoay lệch đi.</figcaption>
</figure>

## Cực tiểu hóa sai số tái tạo {#minimizing-the-reconstruction-error}

Một câu hỏi khác lại cho cùng một câu trả lời. Với mỗi điểm, chỉ lưu một con số, vị trí $$z_i = u^\top x_i$$ của nó dọc theo $$u$$. Từ con số này ta có thể dựng lại một điểm gần đúng, $$\hat x_i = z_i u$$: đi một quãng $$z_i$$ từ gốc tọa độ (trung bình của dữ liệu đã dời về tâm) theo hướng $$u$$. Đường thẳng nào làm sai số bình phương trung bình của việc này nhỏ nhất? Phần bị mất, $$x_i - \hat x_i$$, vuông góc với $$u$$. Vì vậy $$x_i$$ là cạnh huyền của một tam giác vuông, và theo định lý Pythagoras

$$
\lVert x_i \rVert^2 = \lVert \hat x_i \rVert^2 + \lVert x_i - \hat x_i \rVert^2 = (u^\top x_i)^2 + \lVert x_i - \hat x_i \rVert^2 .
$$

Lấy trung bình trên toàn bộ dữ liệu:

$$
\frac{1}{n} \sum_i \lVert x_i - \hat x_i \rVert^2 = \frac{1}{n} \sum_i \lVert x_i \rVert^2 - u^\top S u .
$$

Số hạng đầu chỉ phụ thuộc vào dữ liệu, không phụ thuộc vào $$u$$. Vì vậy sai số nhỏ nhất khi phần phương sai được giữ lại, $$u^\top S u$$, lớn nhất, và hướng tốt nhất vẫn là $$u_1$$. Nếu giữ $$k$$ thành phần, ta lưu $$k$$ con số cho mỗi điểm và dựng lại $$\hat x_i = \sum_{j \le k} (u_j^\top x_i)\, u_j$$. Các bước tương tự cho

$$
\text{mean squared reconstruction error} = \sum_{j > k} \lambda_j ,
$$

tức là tổng các trị riêng bạn đã bỏ đi (vế trái là sai số tái tạo bình phương trung bình). Không có không gian phẳng $$k$$ chiều nào khác đi qua điểm trung bình làm tốt hơn. Ý tưởng nén rồi dựng lại cũng dùng được khi không có đường thẳng. Một autoencoder ([[Autoencoders and VAEs]]) dùng một mạng nơ-ron để nén (encoder) và một mạng thứ hai để dựng lại (decoder), nên nó đi theo được cả những hình dạng cong. Nếu cả hai mạng đều tuyến tính và được huấn luyện bằng sai số bình phương, autoencoder tốt nhất tìm ra đúng không gian phẳng của PCA, dù có thể mô tả nó bằng các hướng khác.

## Tính tay PCA của một ma trận hiệp phương sai 2×2 {#pca-of-a-22-covariance-by-hand}

Lấy hai đặc trưng trong bảng ở trên, cũng là các giá trị ban đầu trong Hình 1. Độ lệch chuẩn là 2 và 1, nên phương sai là 4 và 1. Hệ số tương quan là 0.8, và hiệp phương sai bằng hệ số tương quan nhân với hai độ lệch chuẩn, $$0.8 \times 2 \times 1 = 1.6$$:

$$
S = \begin{pmatrix} 4 & 1.6 \\ 1.6 & 1 \end{pmatrix} .
$$

**Trị riêng.** Giải $$\det(S - \lambda I) = 0$$:

$$
(4 - \lambda)(1 - \lambda) - 1.6^2 = \lambda^2 - 5\lambda + 1.44 = 0
$$

$$
\lambda = \frac{5 \pm \sqrt{25 - 5.76}}{2} = \frac{5 \pm 4.386}{2} \quad\Rightarrow\quad \lambda_1 = 4.693, \quad \lambda_2 = 0.307 .
$$

Kiểm tra: tổng của chúng bằng vết (trace), $$4 + 1 = 5$$, và tích của chúng bằng định thức, $$4 - 2.56 = 1.44$$.

**Thành phần thứ nhất.** Ta tìm một vector riêng $$(a, b)$$. Hàng đầu tiên của $$(S - \lambda_1 I) \begin{pmatrix} a \\ b \end{pmatrix} = 0$$ là $$(4 - 4.693)\, a + 1.6\, b = 0$$, nên $$b = (0.693/1.6)\, a = 0.433\, a$$. Lấy $$a = 1$$: vector $$(1, 0.433)$$ có độ dài $$\sqrt{1 + 0.433^2} = 1.090$$. Chia cho độ dài này, ta được $$u_1 = (0.918, 0.398)$$. Nó hợp với trục x một góc $$23.4°$$, vì $$\tan 23.4° = 0.433$$. Thành phần thứ hai vuông góc với nó, $$u_2 = (-0.398, 0.918)$$.

**Ý nghĩa.** PC1 mang $$4.693 / 5 = 93.9\%$$ phương sai. Chỉ giữ PC1 nghĩa là nén mỗi điểm 2 chiều thành một con số, với sai số bình phương trung bình $$\lambda_2 = 0.307$$ (đúng con số mà nút bật phép chiếu trong Hình 1 hiển thị). Với điểm $$x = (2, 1)$$: $$z = 0.918 \times 2 + 0.398 \times 1 = 2.233$$, được tái tạo thành $$2.233\, u_1 = (2.049, 0.888)$$, với sai số bình phương $$(2 - 2.049)^2 + (1 - 0.888)^2 = 0.015$$. Con số này thấp hơn nhiều so với trung bình 0.307, vì điểm này nằm gần trục chính.

Chính hệ số tương quan làm trục nghiêng đi: nếu $$\rho = 0$$, các vector riêng sẽ là các trục tọa độ, với phương sai 4 và 1.

## Tính bằng SVD {#computing-it-with-the-svd}

Bạn không cần tính ma trận $$S$$. Hãy lấy [[Singular Value Decomposition|phân rã giá trị kỳ dị]] (SVD) của ma trận dữ liệu đã dời về tâm, $$X = U \Sigma V^\top$$, với các cột trực chuẩn trong $$U$$ và $$V$$ và các giá trị kỳ dị $$\sigma_1 \ge \sigma_2 \ge \dots \ge 0$$ trên đường chéo của $$\Sigma$$. Vì các cột của $$U$$ là trực chuẩn, $$U^\top U = I$$ biến mất:

$$
S = \frac{1}{n} X^\top X = \frac{1}{n} V \Sigma U^\top U \Sigma V^\top = V\, \frac{\Sigma^2}{n}\, V^\top .
$$

Đây có dạng một phép phân rã trị riêng của $$S$$: các vector trực chuẩn trong $$V$$ và một ma trận đường chéo ở giữa. Vì vậy:

- các thành phần chính là các cột của $$V$$ (các vector kỳ dị phải);
- các phương sai là $$\lambda_j = \sigma_j^2 / n$$;
- tọa độ của dữ liệu trong cơ sở mới, gọi là các **điểm số** (score), là $$Z = X V = U \Sigma$$; giữ lại $$k$$ cột cho ta dữ liệu đã nén.

**Độ chính xác.** Làm việc trực tiếp với $$X$$ chính xác hơn. Tính $$X^\top X$$ làm các giá trị kỳ dị bị bình phương: nếu chúng trải từ 1 xuống $$10^{-9}$$ thì bình phương của chúng trải từ 1 xuống $$10^{-18}$$. Một số float64, tức số 64 bit thường dùng, chỉ giữ được khoảng 16 chữ số. Đứng cạnh số 1, giá trị $$10^{-18}$$ nằm dưới chữ số cuối cùng, nên hướng nhỏ nhất bị mất do [[Floating-Point Numbers|sai số làm tròn]]. (Nói cách khác, số điều kiện, tức tỉ số giữa giá trị lớn nhất và nhỏ nhất, bị bình phương lên.)

**Tốc độ.** Về mặt này, tính $$S$$ có khi lại là lựa chọn tốt hơn. Khi số mẫu nhiều hơn hẳn số đặc trưng, tính ma trận $$S$$ nhỏ cỡ $$d \times d$$ rồi tìm vector riêng của nó nhanh hơn làm SVD của ma trận dài $$X$$. PCA trong thư viện Python scikit-learn mặc định làm như vậy khi có dưới 1000 đặc trưng và số mẫu nhiều hơn 10 lần số đặc trưng. Thời gian làm SVD đầy đủ của một ma trận $$n \times d$$ tăng theo $$n d \min(n, d)$$. Nếu chỉ cần $$k$$ thành phần đầu tiên và $$k$$ nhỏ hơn $$d$$ nhiều, có những phương pháp xấp xỉ chỉ tính đúng các thành phần đó và bỏ qua phần việc còn lại.

**Xấp xỉ tốt nhất.** SVD cắt cụt (truncated SVD), chỉ giữ lại $$k$$ giá trị kỳ dị lớn nhất, cũng là xấp xỉ hạng $$k$$ tốt nhất của $$X$$ (định lý Eckart–Young). Ma trận hạng $$k$$ là ma trận có mọi hàng nằm trong một không gian phẳng $$k$$ chiều, nên đây lại là phát biểu về sai số tái tạo nhỏ nhất, lần này cho cả ma trận.

## Bao nhiêu thành phần, và trên thang đo nào {#how-many-components-and-on-what-scale}

**Phương sai được giải thích.** Tỉ lệ phương sai được giữ lại bởi $$k$$ thành phần đầu tiên là

$$
\frac{\lambda_1 + \dots + \lambda_k}{\lambda_1 + \dots + \lambda_d} .
$$

Trong ví dụ ở trên, tỉ lệ này là $$4.693/5 = 0.939$$ với $$k = 1$$. Một thói quen phổ biến là giữ đủ số thành phần để đạt 90% hoặc 95%. Một cách khác là vẽ các trị riêng theo thứ tự giảm dần (**biểu đồ scree**, scree plot) và dừng ở chỗ đường cong trở nên phẳng, vì những trị riêng nhỏ và xấp xỉ bằng nhau chính là thứ mà nhiễu ngẫu nhiên tạo ra. Nếu muốn vẽ dữ liệu thì phải lấy $$k = 2$$ hoặc 3, dù tỉ lệ là bao nhiêu. Khi PCA là bước tiền xử lý cho một mô hình, hãy coi $$k$$ là một siêu tham số và chọn nó trên dữ liệu validation ([[Train, Validation and Test Sets]]).

**Chuẩn hóa khi các đơn vị khác nhau.** PCA cực đại hóa phương sai, mà phương sai lại phụ thuộc vào đơn vị đo. Giả sử chiều cao giữa mọi người chênh nhau khoảng 100 mm và cân nặng khoảng 15 kg. Khi đó phương sai vào khoảng $$100^2 = 10{,}000$$ và $$15^2 = 225$$, và PC1 gần như chính là "chiều cao". Nếu đo chiều cao bằng mét, phương sai là $$0.1^2 = 0.01$$, và PC1 gần như chính là "cân nặng". Vì vậy nếu các đặc trưng có đơn vị khác nhau, hãy chia mỗi đặc trưng cho độ lệch chuẩn của nó trước. Khi đó mọi phương sai bằng 1 và các hiệp phương sai trở thành hệ số tương quan, nên đây là PCA trên ma trận tương quan. Nếu mọi đặc trưng có chung một đơn vị có ý nghĩa (chẳng hạn độ sáng của các pixel), hãy để nguyên không chuẩn hóa, vì khi đó phương sai lớn hơn là một khác biệt thật.

**Phương sai lớn không có nghĩa là hữu ích.** PCA không bao giờ nhìn vào nhãn. Hướng tách được hai lớp có thể có phương sai nhỏ và là hướng đầu tiên bị bỏ đi. Trong ví dụ chiều cao và sải tay, khoảng cách nhỏ tới trục dài bị bỏ đi, nhưng nếu câu hỏi là ai có tay dài bất thường thì đó chính là con số bạn cần.

**Những lưu ý khác.** Nếu $$u_1$$ là một thành phần chính thì $$-u_1$$ cũng vậy, và chương trình có thể trả về bất kỳ vector nào trong hai. Vì vậy trước khi so sánh các thành phần từ hai lần chạy, hãy đổi dấu cho chúng khớp nhau. Nếu hai trị riêng bằng nhau thì ngay cả hướng cũng không cố định: hai hướng vuông góc bất kỳ trong mặt phẳng của chúng đều được. Sai số bình phương khiến PCA nhạy cảm với điểm ngoại lai: chỉ một điểm ở xa cũng có thể làm PC1 xoay lệch đi (thử trong Hình 1). Và PCA chỉ tìm ra các hướng thẳng. Các điểm trên một đường xoắn ốc trong mặt phẳng có thể mô tả bằng một con số, quãng đường dọc theo đường cong, nhưng PCA cần cả hai thành phần của nó để mô tả chúng.

## PCA được dùng ở đâu {#where-pca-is-used}

- **Nén và khử nhiễu.** Giữ lại các thành phần đầu rồi tái tạo: nếu tín hiệu nằm gần một không gian phẳng ít chiều còn nhiễu thì trải đều trên mọi hướng, bỏ đi các thành phần nhỏ sẽ loại được phần lớn nhiễu mà mất rất ít tín hiệu. Nếu giữ 10 trong 100 hướng, 90% nhiễu kiểu này biến mất.
- **Trực quan hóa.** Vẽ hai điểm số đầu tiên để nhìn vào một tập dữ liệu nhiều chiều, chẳng hạn mức hoạt động của hàng nghìn gen trong từng tế bào, hay [[Embeddings]], tức những vector mà mạng nơ-ron dùng để biểu diễn từ. t-SNE và UMAP là hai phương pháp khác để vẽ những bản đồ như vậy. Chúng không tuyến tính: chúng cố giữ các láng giềng gần ở gần nhau. Chúng thường được chạy sau một bước PCA xuống khoảng 50 chiều.
- **Tiền xử lý.** Mô hình có ít đặc trưng đầu vào hơn thì có ít trọng số cần khớp hơn, nên huấn luyện nhanh hơn. Các điểm số cũng không tương quan với nhau, nên mô hình tuyến tính không phải chia phần ảnh hưởng cho những bản gần giống nhau của cùng một đặc trưng. Chia mỗi điểm số cho độ lệch chuẩn $$\sqrt{\lambda_j}$$ của nó cho ra dữ liệu đã được **làm trắng** (whitened): mọi hướng có phương sai bằng 1 và mọi hiệp phương sai bằng 0.
- **Phân tích mô hình.** Có thể áp dụng cùng phép tính này cho các con số bên trong một mạng nơ-ron, tức các ma trận trọng số hoặc các đầu ra trung gian của nó. Nếu vài giá trị kỳ dị lớn hơn hẳn phần còn lại thì vài hướng đã mang phần lớn nội dung. Khi một mô hình đã huấn luyện được điều chỉnh cho một nhiệm vụ mới, thay đổi của các ma trận trọng số có thể được xấp xỉ tốt bằng một ma trận hạng thấp. [[Fine-Tuning and LoRA|LoRA]] dùng điều này để huấn luyện ít con số hơn nhiều.
- **Ridge regression.** Bài [[Regularization]] cho thấy ridge co các trọng số mạnh nhất theo những hướng chính có phương sai thấp. Chỉ giữ các thành phần đầu tiên khi hồi quy còn đi xa hơn: nó đặt trọng số theo các hướng có phương sai thấp bằng đúng 0.

<figure class="nb-fig">
<img src="/assets/img/notebook/pca-cifar10-eigenvectors.jpg" alt="Bốn lưới ảnh nhỏ đặt cạnh nhau. Original images: 49 ảnh màu chụp máy bay, ô tô, động vật và tàu thủy. Top 144 eigenvectors: các họa tiết mượt, ban đầu là những mảng màu đều và các vệt loang, càng xuống dưới lưới càng trở thành những sọc mịn giống bàn cờ. Reduced images: cùng 49 ảnh đó, vẫn nhận ra được nhưng bị mờ. Whitened images: cùng các ảnh đó dưới dạng ảnh xám, chỉ còn thấy các cạnh và chi tiết nhỏ." width="680" loading="lazy">
<figcaption>Hình 2. PCA trên CIFAR-10, một tập dữ liệu gồm các ảnh chụp nhỏ. Mỗi ảnh màu 32×32 là một vector gồm 32 × 32 × 3 = 3072 con số. Từ trái sang: 49 ảnh ví dụ; 144 hướng chính đầu tiên, mỗi hướng hiển thị như một bức ảnh (những hướng đầu thay đổi chậm trên ảnh, các hướng sau có sọc mịn hơn); 49 ảnh được dựng lại từ vị trí của chúng theo 144 hướng đó, bị mờ nhưng vẫn nhận ra được dù 144 chưa tới 5% của 3072; và các ảnh đã làm trắng, trong đó mọi hướng được co giãn về phương sai bằng 1, nên các hướng yếu, vốn chứa các cạnh và chi tiết nhỏ, được tính ngang với các hướng mạnh.
<span class="nb-credit">Nguồn: Andrej Karpathy, <a href="https://cs231n.github.io/neural-networks-2/">CS231n: Neural Networks Part 2</a>, "Data Preprocessing". MIT.</span></figcaption>
</figure>

PCA cũng có thể viết thành một mô hình về cách dữ liệu sinh ra, gọi là probabilistic PCA (PCA xác suất): $$x = W z + \mu + \varepsilon$$. Trước hết rút $$k$$ con số ẩn $$z \sim \mathcal{N}(0, I)$$ từ một [[Gaussian Distribution|phân phối Gauss]]. Ma trận $$W$$ đặt chúng vào không gian phẳng của dữ liệu, $$\mu$$ là trung bình, và $$\varepsilon$$ là nhiễu Gauss nhỏ, lớn như nhau theo mọi hướng. $$W$$, $$\mu$$ và độ lớn của nhiễu được khớp bằng ước lượng hợp lý cực đại. Bài tiếp theo, [[Gaussian Mixture Models and EM]], dùng một biến ẩn khác thuộc loại này, đó là nhóm của một điểm. Variational autoencoder (VAE) thay $$W z$$ bằng một mạng nơ-ron.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Hãy tìm các thành phần chính của ma trận hiệp phương sai $$S = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$$, tỉ lệ phương sai mà PC1 giữ lại, và sai số bình phương trung bình khi tái tạo bằng một thành phần.</summary>

$$\det(S - \lambda I) = (2 - \lambda)^2 - 1 = 0$$ cho $$2 - \lambda = \pm 1$$, nên $$\lambda_1 = 3$$ và $$\lambda_2 = 1$$. Các vector riêng là $$u_1 = (1, 1)/\sqrt2$$ và $$u_2 = (1, -1)/\sqrt2$$; kiểm tra: $$S (1, 1)^\top = (3, 3)^\top$$ và $$S (1, -1)^\top = (1, -1)^\top$$. PC1 giữ $$3/(3 + 1) = 75\%$$ phương sai, và chỉ giữ PC1 thì sai số bình phương trung bình còn lại là $$\lambda_2 = 1$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao hướng giữ được nhiều phương sai nhất cũng cho sai số tái tạo nhỏ nhất?</summary>

Phần dư của phép chiếu vuông góc với hướng được giữ, nên theo định lý Pythagoras, mỗi $$\lVert x_i \rVert^2$$ tách thành phần giữ lại và phần mất đi. Tổng $$\frac1n\sum_i \lVert x_i \rVert^2$$ do dữ liệu cố định, nên sai số trung bình bằng tổng đó trừ $$u^\top S u$$: cực đại hóa vế này cũng là cực tiểu hóa vế kia (xem [Cực tiểu hóa sai số tái tạo](#minimizing-the-reconstruction-error)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trước khi huấn luyện một bộ phân loại, bạn dùng PCA giảm đặc trưng xuống 10 thành phần đầu. Có thể yên tâm rằng thông tin phân tách các lớp vẫn được giữ lại không?</summary>

Không. PCA không bao giờ nhìn vào nhãn và giữ các hướng có phương sai lớn nhất, mà đó chưa chắc là các hướng tách được các lớp; một hướng tách được các lớp nhưng có phương sai nhỏ có thể bị bỏ đi đầu tiên. Hãy coi số thành phần là một siêu tham số và kiểm tra trên dữ liệu validation.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Các đặc trưng của bạn là chiều cao tính bằng milimét và cân nặng tính bằng kilogam. PC1 chủ yếu sẽ là gì, và nên làm gì?</summary>

Chủ yếu là chiều cao, chỉ vì các con số của nó, và do đó phương sai của nó, lớn hơn nhiều. Khi các đặc trưng có đơn vị khác nhau, hãy chuẩn hóa từng đặc trưng về phương sai bằng 1 trước (tức PCA trên ma trận tương quan).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Các trị riêng của ma trận hiệp phương sai của một tập dữ liệu 5 đặc trưng là $$5, 3, 1, 0.5, 0.5$$. Cần bao nhiêu thành phần để giữ ít nhất 90% phương sai, và khi đó sai số tái tạo bình phương trung bình là bao nhiêu?</summary>

Tổng bằng 10. Hai thành phần giữ $$8/10 = 80\%$$, ba thành phần giữ $$9/10 = 90\%$$, nên $$k = 3$$. Sai số bằng tổng các trị riêng bị bỏ đi, $$0.5 + 0.5 = 1$$.

</details>

## Tìm hiểu thêm {#learn-more}

- [Mathematics for Machine Learning](https://mml-book.github.io/), chương 10 "Dimensionality Reduction with Principal Component Analysis".
- [An Introduction to Statistical Learning](https://www.statlearning.com/), chương 12 "Unsupervised Learning", mục về principal component analysis.
- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): chương về principal component analysis.
