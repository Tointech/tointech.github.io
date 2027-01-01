---
title: Principal Component Analysis
subtitle: "Phân tích thành phần chính"
updated: 2027-01-01
order: 2
tags: [unsupervised, dimensionality-reduction]
aliases: [PCA]
---
> **Vì sao quan trọng?** Dữ liệu nhiều chiều thường nằm gần một không gian con ít chiều. PCA (Principal Component Analysis) tìm ra các hướng có phương sai lớn nhất, nhờ đó bạn có thể nén, khử nhiễu và trực quan hóa dữ liệu; nó cũng là "tổ tiên" tuyến tính của autoencoder và của các embedding được học.

**Cần biết trước:** [[Eigenvalues and Eigenvectors]] · [[Singular Value Decomposition]] · [[Expectation and Variance]] · [[Euclidean Distance]]<br>**Đọc tiếp:** [[Gaussian Mixture Models and EM]] · [[Autoencoders and VAEs]] · [[Embeddings]]
{: .nb-path}

## Dữ liệu "dẹt" hơn vẻ ngoài của nó {#data-that-is-flatter-than-it-looks}

Hãy đo chiều cao và sải tay của 500 người. Mỗi người là một điểm trong mặt phẳng, nhưng đám điểm lại là một hình elip mảnh nằm chéo: người cao thì tay dài. Chỉ một con số, "kích thước tổng thể", đo dọc theo trục dài của elip, đã mô tả mỗi người gần như trọn vẹn; con số thứ hai, độ lệch nhỏ theo phương vuông góc với trục đó, bổ sung được rất ít. **Principal Component Analysis** (PCA, phân tích thành phần chính) tìm ra những trục như vậy với số chiều bất kỳ: một tập các hướng trực chuẩn, sắp xếp theo mức độ dữ liệu biến thiên dọc theo chúng. Giữ lại vài hướng đầu tiên cho ta một cách mô tả ít chiều hơn mà mất ít thông tin nhất có thể.

## Dời dữ liệu về tâm và hiệp phương sai {#centring-the-data-and-its-covariance}

Xếp $$n$$ điểm dữ liệu thành các hàng của $$X \in \mathbb{R}^{n \times d}$$ rồi **dời về tâm** (centre): trừ đi trung bình của mỗi cột, để mọi đặc trưng có trung bình bằng 0. (Bỏ qua bước này thì "thành phần" đầu tiên chủ yếu sẽ chỉ về phía điểm trung bình, chứ không chỉ theo hướng trải rộng của dữ liệu.) **Ma trận hiệp phương sai mẫu** là

$$
S = \frac{1}{n} X^\top X \in \mathbb{R}^{d \times d}, \qquad S_{jl} = \frac{1}{n} \sum_{i=1}^n x_{ij}\, x_{il} .
$$

Đường chéo chứa phương sai của các đặc trưng, các phần tử ngoài đường chéo là hiệp phương sai giữa chúng ([[Expectation and Variance]]). Chia cho $$n - 1$$ thay vì $$n$$ cho ra ước lượng không chệch; việc này nhân mọi trị riêng với cùng một hệ số và không làm thay đổi hướng nào cả.

Với một vector đơn vị $$u$$, hình chiếu của điểm $$x_i$$ lên $$u$$ là con số $$u^\top x_i$$. Trung bình của nó bằng 0 (vì dữ liệu đã được dời về tâm), nên phương sai của nó là

$$
\frac{1}{n} \sum_{i=1}^n (u^\top x_i)^2 = \frac{1}{n} \sum_{i=1}^n u^\top x_i\, x_i^\top u = u^\top S\, u .
$$

Vậy $$u^\top S u$$ cho biết "dữ liệu trải rộng đến đâu theo hướng $$u$$".

Đây là một ví dụ với hai đặc trưng, có phương sai là 4 và 1 và hiệp phương sai là 1.6. Khi đó $$u^\top S u = 4u_1^2 + 2 \times 1.6\, u_1 u_2 + u_2^2$$, với $$u_1, u_2$$ là hai phần tử của $$u$$. Thử ba hướng:

| Hướng $$u$$ | Phương sai theo hướng đó, $$u^\top S u$$ |
| --- | --- |
| $$(1, 0)$$, chỉ đặc trưng thứ nhất | 4 |
| $$(0, 1)$$, chỉ đặc trưng thứ hai | 1 |
| $$(1, 1)/\sqrt2$$, đường chéo | $$(4 + 3.2 + 1)/2 = 4.1$$ |

Đường chéo hơn cả hai đặc trưng, và có thể còn một hướng nào đó nằm giữa nó và trục thứ nhất tốt hơn nữa. PCA đặt câu hỏi: $$u$$ nào làm $$u^\top S u$$ lớn nhất?

## Cực đại hóa phương sai {#maximizing-the-variance}

Cực đại hóa $$u^\top S u$$ với ràng buộc $$\lVert u \rVert^2 = 1$$ (không có ràng buộc này thì cứ phóng to $$u$$ là đại lượng tăng mãi không giới hạn). Với một [[Lagrange Multipliers|nhân tử Lagrange]] $$\lambda$$:

$$
\mathcal{L}(u, \lambda) = u^\top S u - \lambda\, (u^\top u - 1)
$$

$$
\nabla_u \mathcal{L} = 2 S u - 2 \lambda u = 0
$$

$$
S u = \lambda u .
$$

Mọi hướng là điểm dừng (stationary point) đều là một vector riêng của $$S$$ ([[Eigenvalues and Eigenvectors]]), và theo hướng đó phương sai bằng $$u^\top S u = \lambda\, u^\top u = \lambda$$. Vậy giá trị lớn nhất là trị riêng lớn nhất $$\lambda_1$$, đạt được tại vector riêng $$u_1$$ của nó: đó là **thành phần chính thứ nhất**.

Thành phần thứ hai cực đại hóa phương sai trong số các hướng trực giao với $$u_1$$, và lập luận tương tự cho ra vector riêng của trị riêng lớn thứ hai, và cứ thế tiếp tục. Vì $$S$$ đối xứng và nửa xác định dương, nó có $$d$$ vector riêng trực chuẩn $$u_1, \dots, u_d$$ với các trị riêng $$\lambda_1 \ge \dots \ge \lambda_d \ge 0$$. Chúng là các thành phần chính, và

- $$\lambda_j$$ là phương sai của dữ liệu theo hướng $$u_j$$;
- hình chiếu lên các thành phần khác nhau không tương quan với nhau, vì $$u_j^\top S u_l = \lambda_l\, u_j^\top u_l = 0$$ khi $$j \ne l$$;
- tổng phương sai được bảo toàn: $$\sum_j \lambda_j = \operatorname{tr}(S) = \sum_j S_{jj}$$, tức tổng phương sai của các đặc trưng.

PCA xoay hệ trục tọa độ cho trùng với các trục của hình elip dữ liệu, rồi bỏ đi những trục mà theo đó dữ liệu trải rất mỏng.

<figure class="nb-fig">
<div class="nb-widget" data-widget="pca" data-config='{"rho":0.8,"sx":2,"sy":1,"n":60}'></div>
<figcaption>Hình 1. Thử xem: các thanh trượt quy định ma trận hiệp phương sai của đám điểm; PC1 (màu cam) và PC2 (màu xanh lá) là các vector riêng của nó, được vẽ với độ dài ±2√λ. Khi ρ = 0, các trục trùng với trục x và y; tăng ρ thì chúng xoay đi; cho độ trải rộng hai trục bằng nhau với ρ = 0 thì các hướng trở nên tùy ý (trị riêng bằng nhau). Bật phép chiếu để xem phép nén xuống 1 chiều, với sai số bình phương trung bình đúng bằng λ₂. Kéo một điểm ra thật xa và quan sát nó làm PC1 xoay lệch đi.</figcaption>
</figure>

## Cực tiểu hóa sai số tái tạo {#minimizing-the-reconstruction-error}

Một câu hỏi khác lại cho cùng một câu trả lời. Nén mỗi điểm thành một con số $$z_i = u^\top x_i$$ rồi tái tạo nó thành $$\hat x_i = z_i u$$, tức điểm nằm trên đường thẳng đi qua gốc tọa độ theo hướng $$u$$. Đường thẳng nào làm sai số bình phương trung bình nhỏ nhất? Phần dư $$x_i - \hat x_i$$ vuông góc với $$u$$, nên theo định lý Pythagoras

$$
\lVert x_i \rVert^2 = \lVert \hat x_i \rVert^2 + \lVert x_i - \hat x_i \rVert^2 = (u^\top x_i)^2 + \lVert x_i - \hat x_i \rVert^2 .
$$

Lấy trung bình trên toàn bộ dữ liệu:

$$
\frac{1}{n} \sum_i \lVert x_i - \hat x_i \rVert^2 = \frac{1}{n} \sum_i \lVert x_i \rVert^2 - u^\top S u .
$$

Số hạng đầu chỉ phụ thuộc vào dữ liệu, không đổi khi ta đổi hướng. Do đó cực tiểu hóa sai số cũng chính là cực đại hóa phần phương sai được giữ lại $$u^\top S u$$: vẫn là $$u_1$$. Với $$k$$ thành phần, $$\hat x_i = \sum_{j \le k} (u_j^\top x_i)\, u_j$$, và các bước tương tự cho

$$
\text{mean squared reconstruction error} = \sum_{j > k} \lambda_j ,
$$

tức là tổng các trị riêng bạn đã bỏ đi (vế trái là sai số tái tạo bình phương trung bình). Không có không gian con $$k$$ chiều nào làm tốt hơn. Góc nhìn này mở rộng được ra ngoài PCA: một autoencoder ([[Autoencoders and VAEs]]) cũng nén rồi tái tạo, nhưng với encoder và decoder phi tuyến; một autoencoder tuyến tính huấn luyện bằng sai số bình phương sẽ học ra đúng không gian con mà PCA tìm được (dù không nhất thiết là cùng một cơ sở trực chuẩn).

## Tính tay PCA của một ma trận hiệp phương sai 2×2 {#pca-of-a-22-covariance-by-hand}

Lấy ma trận hiệp phương sai của đám điểm mặc định trong Hình 1: độ lệch chuẩn 2 và 1, hệ số tương quan 0.8, nên hiệp phương sai là $$0.8 \times 2 \times 1 = 1.6$$:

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

**Thành phần thứ nhất.** Hàng đầu tiên của $$(S - \lambda_1 I) u = 0$$ là $$-0.693\, u_{1} + 1.6\, u_{2} = 0$$, nên $$u_{2} = 0.433\, u_{1}$$. Chuẩn hóa lại, $$u_1 = (0.918, 0.398)$$, hợp với trục x một góc $$23.4°$$. Thành phần thứ hai vuông góc với nó, $$u_2 = (-0.398, 0.918)$$.

**Ý nghĩa.** PC1 mang $$4.693 / 5 = 93.9\%$$ phương sai. Chỉ giữ PC1 nghĩa là nén mỗi điểm 2 chiều thành một con số, với sai số bình phương trung bình $$\lambda_2 = 0.307$$ (đúng con số mà nút bật phép chiếu trong Hình 1 hiển thị). Với điểm $$x = (2, 1)$$: $$z = 0.918 \times 2 + 0.398 \times 1 = 2.233$$, được tái tạo thành $$2.233\, u_1 = (2.049, 0.888)$$, sai số bình phương chỉ $$0.015$$ vì điểm này nằm gần trục chính.

Hãy để ý cách hệ số tương quan làm nghiêng trục: nếu $$\rho = 0$$, các vector riêng sẽ là các trục tọa độ, với phương sai 4 và 1.

## Tính bằng SVD {#computing-it-with-the-svd}

Bạn không cần tính ma trận $$S$$. Hãy lấy [[Singular Value Decomposition|phân rã giá trị kỳ dị]] (SVD) của ma trận dữ liệu đã dời về tâm, $$X = U \Sigma V^\top$$, với các cột trực chuẩn trong $$U$$ và $$V$$ và các giá trị kỳ dị $$\sigma_1 \ge \sigma_2 \ge \dots \ge 0$$. Khi đó

$$
S = \frac{1}{n} X^\top X = \frac{1}{n} V \Sigma U^\top U \Sigma V^\top = V\, \frac{\Sigma^2}{n}\, V^\top .
$$

Đây chính là một phép phân rã trị riêng của $$S$$. Vì vậy:

- các thành phần chính là các cột của $$V$$ (các vector kỳ dị phải);
- các phương sai là $$\lambda_j = \sigma_j^2 / n$$;
- tọa độ của dữ liệu trong cơ sở mới, gọi là các **điểm số** (score), là $$Z = X V = U \Sigma$$; giữ lại $$k$$ cột cho ta dữ liệu đã nén.

**Độ chính xác.** Làm việc trực tiếp với $$X$$ chính xác hơn. Tính $$X^\top X$$ làm các giá trị kỳ dị bị bình phương: nếu chúng trải từ 1 xuống $$10^{-9}$$ thì bình phương của chúng trải từ 1 xuống $$10^{-18}$$. Một số float64 chỉ giữ được khoảng 16 chữ số, nên hướng nhỏ nhất bị mất do [[Floating-Point Numbers|sai số làm tròn]]. (Nói cách khác, số điều kiện, tức tỉ số giữa giá trị lớn nhất và nhỏ nhất, bị bình phương lên.)

**Tốc độ.** Về mặt này thì có khi ngược lại. Khi số mẫu nhiều hơn hẳn số đặc trưng, tính ma trận $$S$$ nhỏ cỡ $$d \times d$$ rồi tìm vector riêng của nó nhanh hơn, và PCA của scikit-learn mặc định làm như vậy khi có dưới 1000 đặc trưng và số mẫu nhiều hơn 10 lần số đặc trưng. SVD đầy đủ của một ma trận $$n \times d$$ tốn $$O(n d \min(n, d))$$; khi chỉ cần $$k$$ thành phần đầu tiên, các phương pháp lặp hoặc phương pháp ngẫu nhiên (randomized) tìm ra chúng nhanh hơn nhiều.

**Xấp xỉ tốt nhất.** SVD cắt cụt (truncated SVD), chỉ giữ lại $$k$$ giá trị kỳ dị lớn nhất, cũng là xấp xỉ hạng $$k$$ tốt nhất của $$X$$ (định lý Eckart–Young). Đó là dạng ma trận của phát biểu "sai số tái tạo nhỏ nhất".

## Bao nhiêu thành phần, và trên thang đo nào {#how-many-components-and-on-what-scale}

**Phương sai được giải thích.** Tỉ lệ phương sai được giữ lại bởi $$k$$ thành phần đầu tiên là

$$
\frac{\lambda_1 + \dots + \lambda_k}{\lambda_1 + \dots + \lambda_d} .
$$

Một quy tắc phổ biến là giữ đủ số thành phần để đạt 90% hoặc 95%; một quy tắc khác là vẽ các trị riêng theo thứ tự giảm dần (**biểu đồ scree**, scree plot) và cắt tại chỗ chúng chững lại thành một "nền" nhiễu. Để trực quan hóa thì đằng nào cũng chỉ lấy $$k = 2$$ hoặc 3. Khi PCA là bước tiền xử lý cho một mô hình, hãy coi $$k$$ là một siêu tham số và chọn nó trên dữ liệu validation ([[Train, Validation and Test Sets]]).

**Chuẩn hóa khi các đơn vị khác nhau.** PCA cực đại hóa phương sai, mà phương sai lại phụ thuộc vào đơn vị đo. Đo chiều cao bằng milimét và cân nặng bằng kilogam, PC1 sẽ gần như chỉ là "chiều cao", đơn giản vì các con số của nó lớn hơn. Nếu các đặc trưng có đơn vị khác nhau, hãy chia mỗi đặc trưng cho độ lệch chuẩn của nó trước. Làm vậy tức là thực hiện PCA trên ma trận tương quan thay vì ma trận hiệp phương sai. Nếu mọi đặc trưng có chung một đơn vị có ý nghĩa (cường độ pixel, mức biểu hiện gen trên cùng một thang đo), hãy để nguyên không chuẩn hóa.

**Phương sai lớn không có nghĩa là hữu ích.** PCA không bao giờ nhìn vào nhãn. Hướng tách được hai lớp có thể có phương sai nhỏ và là hướng đầu tiên bị bỏ đi. PCA là phép nén không giám sát, không phải là cách chọn đặc trưng cho một bài toán dự đoán.

**Những lưu ý khác.** Các thành phần chỉ được xác định sai khác một dấu (và, khi các trị riêng bằng nhau, sai khác một phép xoay trong không gian con của chúng), nên đừng so sánh trực tiếp các vector thành phần giữa các lần chạy khi chưa căn chỉnh chúng. Sai số bình phương khiến PCA nhạy cảm với điểm ngoại lai: chỉ một điểm ở xa cũng có thể làm PC1 xoay lệch đi (thử trong Hình 1). Và PCA chỉ tìm ra cấu trúc tuyến tính: dữ liệu nằm trên một mặt cong, chẳng hạn một hình xoắn ốc, cần nhiều thành phần tuyến tính hơn số chiều thật của nó.

## PCA được dùng ở đâu {#where-pca-is-used}

- **Nén và khử nhiễu.** Giữ lại các thành phần đầu rồi tái tạo: nếu tín hiệu nằm gần một không gian con ít chiều còn nhiễu thì trải đều trên mọi hướng, bỏ đi các thành phần nhỏ sẽ loại được phần lớn nhiễu mà mất rất ít tín hiệu.
- **Trực quan hóa.** Vẽ hai điểm số đầu tiên để nhìn vào một tập dữ liệu nhiều chiều, chẳng hạn [[Embeddings]] hay hồ sơ biểu hiện gen. Các phương pháp phi tuyến (t-SNE, UMAP) cũng thường được dùng cho cùng mục đích, và thường được chạy sau một bước PCA xuống khoảng 50 chiều.
- **Tiền xử lý.** Khử tương quan giữa các đặc trưng và giảm số lượng của chúng giúp các mô hình phía sau chạy nhanh và ổn định hơn; chia mỗi điểm số cho $$\sqrt{\lambda_j}$$ cho ra dữ liệu đã được **làm trắng** (whitened), có ma trận hiệp phương sai là ma trận đơn vị.
- **Phân tích mô hình.** Phổ trị riêng của một ma trận trọng số hoặc của một tập activation cho thấy có bao nhiêu hướng thực sự quan trọng. Quan sát rằng các cập nhật trọng số trong quá trình fine-tuning gần như có hạng thấp là động lực cho [[Fine-Tuning and LoRA|LoRA]].
- **Ridge regression.** Bài [[Regularization]] cho thấy ridge co các trọng số mạnh nhất theo những hướng chính có phương sai thấp: một phiên bản mềm của việc chỉ hồi quy trên các thành phần đầu tiên.

<figure class="nb-fig">
<img src="/assets/img/notebook/pca-cifar10-eigenvectors.jpg" alt="Bốn lưới ảnh nhỏ đặt cạnh nhau. Original images: 49 ảnh màu chụp máy bay, ô tô, động vật và tàu thủy. Top 144 eigenvectors: các họa tiết mượt, ban đầu là những mảng màu đều và các vệt loang, càng xuống dưới lưới càng trở thành những sọc mịn giống bàn cờ. Reduced images: cùng 49 ảnh đó, vẫn nhận ra được nhưng bị mờ. Whitened images: cùng các ảnh đó dưới dạng ảnh xám, chỉ còn thấy các cạnh và chi tiết nhỏ." width="680" loading="lazy">
<figcaption>Hình 2. PCA trên CIFAR-10, trong đó mỗi ảnh màu 32×32 là một vector gồm 3072 con số. Từ trái sang: 49 ảnh ví dụ; 144 hướng chính đầu tiên, mỗi hướng hiển thị như một bức ảnh (những hướng đầu là các họa tiết mượt, tần số thấp; các hướng sau càng lúc càng mịn); 49 ảnh được chiếu lên 144 hướng đó rồi tái tạo lại, bị mờ nhưng vẫn nhận ra được dù chỉ dùng chưa tới 5% số chiều; và các ảnh đã làm trắng, trong đó mọi hướng được co giãn về phương sai bằng 1, nên các hướng tần số cao yếu ớt (các cạnh) được khuếch đại ngang với các hướng mạnh.
<span class="nb-credit">Nguồn: Andrej Karpathy, <a href="https://cs231n.github.io/neural-networks-2/">CS231n: Neural Networks Part 2</a>, "Data Preprocessing". MIT.</span></figcaption>
</figure>

Probabilistic PCA (PCA xác suất) viết lại cùng mô hình đó với một biến ẩn [[Gaussian Distribution|Gauss]], $$x = W z + \mu + \varepsilon$$ với $$z \sim \mathcal{N}(0, I)$$, được khớp bằng ước lượng hợp lý cực đại. Hỗn hợp của những mô hình như vậy và thuật toán EM dùng để khớp chúng dẫn đến [[Gaussian Mixture Models and EM]], còn thay $$W z$$ bằng một mạng nơ-ron thì dẫn đến VAE.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Hãy tìm các thành phần chính của ma trận hiệp phương sai $$S = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$$, tỉ lệ phương sai mà PC1 giữ lại, và sai số bình phương trung bình khi tái tạo bằng một thành phần.</summary>

$$\det(S - \lambda I) = (2 - \lambda)^2 - 1 = 0$$ cho $$\lambda_1 = 3$$ và $$\lambda_2 = 1$$, với các vector riêng $$u_1 = (1, 1)/\sqrt2$$ và $$u_2 = (1, -1)/\sqrt2$$. PC1 giữ $$3/4 = 75\%$$ phương sai, và chỉ giữ PC1 thì sai số bình phương trung bình còn lại là $$\lambda_2 = 1$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao hướng giữ được nhiều phương sai nhất cũng cho sai số tái tạo nhỏ nhất?</summary>

Phần dư của phép chiếu vuông góc với hướng được giữ, nên theo định lý Pythagoras, mỗi $$\lVert x_i \rVert^2$$ tách thành phần giữ lại và phần mất đi. Tổng $$\frac1n\sum_i \lVert x_i \rVert^2$$ do dữ liệu cố định, nên sai số trung bình bằng tổng đó trừ $$u^\top S u$$: cực đại hóa vế này cũng là cực tiểu hóa vế kia (xem [Cực tiểu hóa sai số tái tạo](#minimizing-the-reconstruction-error)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trước khi huấn luyện một bộ phân loại, bạn dùng PCA giảm đặc trưng xuống 10 thành phần đầu. Có thể yên tâm rằng thông tin phân tách các lớp vẫn được giữ lại không?</summary>

Không. PCA không bao giờ nhìn vào nhãn và giữ các hướng có phương sai lớn nhất, mà đó chưa chắc là các hướng tách được các lớp; một hướng phân biệt tốt nhưng phương sai nhỏ có thể bị bỏ đi đầu tiên. Hãy coi số thành phần là một siêu tham số và kiểm tra trên dữ liệu validation.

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
