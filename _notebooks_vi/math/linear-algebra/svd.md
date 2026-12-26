---
title: Singular Value Decomposition
author: Claude (AI)
subtitle: "Phân tích giá trị kỳ dị"
status: seed
updated: 2026-12-25
order: 7
tags: [linear-algebra]
aliases: [SVD]
---
> **Vì sao quan trọng?** Mọi ma trận, kể cả ma trận chữ nhật, đều là một phép xoay, một phép kéo giãn dọc theo các trục vuông góc, rồi thêm một phép xoay nữa. SVD tìm ra các trục đó và các hệ số kéo giãn đó. Chỉ riêng điều này đã cho ta: một cách đo hạng đáng tin cậy về mặt số học, xấp xỉ hạng thấp tốt nhất (nén dữ liệu, các phép phân tích kiểu LoRA), ma trận giả nghịch đảo dùng trong bình phương tối thiểu, và PCA.

**Cần biết trước:** [[Eigenvalues and Eigenvectors]] · [[Span, Basis and Rank]]<br>**Đọc tiếp:** [[PCA]] · [[Linear Regression]] · [[Embeddings]]
{: .nb-path}

## Mọi ma trận đều biến đường tròn thành elip {#every-matrix-turns-a-circle-into-an-ellipse}

Lấy ma trận

$$
A = \begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix}
$$

và áp nó lên mọi điểm của đường tròn đơn vị. Vì $$A$$ tuyến tính, đường tròn biến thành một elip (Hình 1). Elip có hai trục vuông góc, một trục dài và một trục ngắn. Vậy phải có hai vector đơn vị vuông góc $$\mathbf{v}_1, \mathbf{v}_2$$ trên đường tròn được đưa tới đúng hai trục đó, với độ dài $$\sigma_1 \ge \sigma_2$$, theo hai hướng đơn vị vuông góc $$\mathbf{u}_1, \mathbf{u}_2$$:

$$
A\mathbf{v}_1 = \sigma_1 \mathbf{u}_1, \qquad A\mathbf{v}_2 = \sigma_2 \mathbf{u}_2 .
$$

SVD chỉ nói đúng điều đó. Hãy so với [[Eigenvalues and Eigenvectors|vector riêng]], vốn đòi hỏi hướng không đổi ($$A\mathbf{v} = \lambda \mathbf{v}$$): các hướng đó không nhất thiết vuông góc, không nhất thiết là số thực, và chỉ có ở ma trận vuông. Ở đây ta cho phép hướng đầu ra $$\mathbf{u}$$ khác hướng đầu vào $$\mathbf{v}$$, và đổi lại ta luôn có các trục vuông góc, với mọi ma trận.

<figure class="nb-fig">
<svg viewBox="0 0 560 345" width="560" role="img" aria-label="Ma trận [[3,0],[4,5]] biến đường tròn đơn vị thành một elip; các vector kỳ dị phải v1, v2 được đưa tới các trục của elip là sigma1 u1 và sigma2 u2">
<line class="ax" x1="25" y1="175" x2="215" y2="175"/>
<line class="ax" x1="120" y1="80" x2="120" y2="270"/>
<path class="c1 thick" d="M190.0,175.0 L189.7,168.9 L188.9,162.8 L187.6,156.9 L185.8,151.1 L183.4,145.4 L180.6,140.0 L177.3,134.8 L173.6,130.0 L169.5,125.5 L165.0,121.4 L160.2,117.7 L155.0,114.4 L149.6,111.6 L143.9,109.2 L138.1,107.4 L132.2,106.1 L126.1,105.3 L120.0,105.0 L113.9,105.3 L107.8,106.1 L101.9,107.4 L96.1,109.2 L90.4,111.6 L85.0,114.4 L79.8,117.7 L75.0,121.4 L70.5,125.5 L66.4,130.0 L62.7,134.8 L59.4,140.0 L56.6,145.4 L54.2,151.1 L52.4,156.9 L51.1,162.8 L50.3,168.9 L50.0,175.0 L50.3,181.1 L51.1,187.2 L52.4,193.1 L54.2,198.9 L56.6,204.6 L59.4,210.0 L62.7,215.2 L66.4,220.0 L70.5,224.5 L75.0,228.6 L79.8,232.3 L85.0,235.6 L90.4,238.4 L96.1,240.8 L101.9,242.6 L107.8,243.9 L113.9,244.7 L120.0,245.0 L126.1,244.7 L132.2,243.9 L138.1,242.6 L143.9,240.8 L149.6,238.4 L155.0,235.6 L160.2,232.3 L165.0,228.6 L169.5,224.5 L173.6,220.0 L177.3,215.2 L180.6,210.0 L183.4,204.6 L185.8,198.9 L187.6,193.1 L188.9,187.2 L189.7,181.1 L190.0,175.0 Z"/>
<line class="c2 thick" x1="120.0" y1="175.0" x2="163.8" y2="131.2"/><polygon class="f2" points="169.5,125.5 166.7,134.0 161.0,128.3"/>
<line class="c3 thick" x1="120.0" y1="175.0" x2="163.8" y2="218.8"/><polygon class="f3" points="169.5,224.5 161.0,221.7 166.7,216.0"/>
<text class="t" x="173.5" y="121.5">v₁</text>
<text class="t" x="173.5" y="238.5">v₂</text>
<text class="tb tc" x="120" y="338">đường tròn đơn vị</text>
<line class="ax thick" x1="225.0" y1="175.0" x2="282.0" y2="175.0"/><polygon class="f1" points="290.0,175.0 282.0,179.0 282.0,171.0"/>
<text class="t tc" x="258" y="163">A = UΣVᵀ</text>
<text class="ts tc" x="258" y="197">(hình phải: tỉ lệ ⅓)</text>
<line class="ax" x1="290" y1="175" x2="520" y2="175"/>
<line class="ax" x1="405" y1="23" x2="405" y2="327"/>
<path class="c1 thick" d="M475.0,81.7 L474.7,71.9 L473.9,62.8 L472.6,54.7 L470.8,47.4 L468.4,41.1 L465.6,35.8 L462.3,31.6 L458.6,28.5 L454.5,26.5 L450.0,25.6 L445.2,25.9 L440.0,27.3 L434.6,29.8 L428.9,33.4 L423.1,38.2 L417.2,43.9 L411.1,50.6 L405.0,58.3 L398.9,66.9 L392.8,76.3 L386.9,86.5 L381.1,97.3 L375.4,108.7 L370.0,120.6 L364.8,133.0 L360.0,145.6 L355.5,158.5 L351.4,171.5 L347.7,184.5 L344.4,197.5 L341.6,210.3 L339.2,222.8 L337.4,235.0 L336.1,246.7 L335.3,257.8 L335.0,268.3 L335.3,278.1 L336.1,287.2 L337.4,295.3 L339.2,302.6 L341.6,308.9 L344.4,314.2 L347.7,318.4 L351.4,321.5 L355.5,323.5 L360.0,324.4 L364.8,324.1 L370.0,322.7 L375.4,320.2 L381.1,316.6 L386.9,311.8 L392.8,306.1 L398.9,299.4 L405.0,291.7 L411.1,283.1 L417.2,273.7 L423.1,263.5 L428.9,252.7 L434.6,241.3 L440.0,229.4 L445.2,217.0 L450.0,204.4 L454.5,191.5 L458.6,178.5 L462.3,165.5 L465.6,152.5 L468.4,139.7 L470.8,127.2 L472.6,115.0 L473.9,103.3 L474.7,92.2 L475.0,81.7 Z"/>
<line class="c2 thick" x1="405.0" y1="175.0" x2="452.0" y2="34.1"/><polygon class="f2" points="454.5,26.5 455.8,35.4 448.2,32.8"/>
<line class="c3 thick" x1="405.0" y1="175.0" x2="446.9" y2="189.0"/><polygon class="f3" points="454.5,191.5 445.6,192.8 448.2,185.2"/>
<text class="t" text-anchor="end" x="442.5" y="32.5">σ₁u₁ (σ₁ ≈ 6.71)</text>
<text class="t" x="424.5" y="215.5">σ₂u₂ (σ₂ ≈ 2.24)</text>
<text class="tb tc" x="405" y="338">ảnh của nó qua A</text>
</svg>
<figcaption>Hình 1. A = [[3, 0], [4, 5]] biến đường tròn đơn vị (bên trái) thành một elip (bên phải, vẽ ở tỉ lệ một phần ba). Hai đầu vào vuông góc v₁ = (1, 1)/√2 và v₂ = (1, −1)/√2 rơi đúng vào hai trục của elip, và hai trục này cũng vuông góc: A kéo giãn v₁ với hệ số σ₁ = √45 ≈ 6.71 và v₂ với hệ số σ₂ = √5 ≈ 2.24. Không có cặp đầu vào vuông góc nào khác vẫn giữ được tính vuông góc sau khi biến đổi.</figcaption>
</figure>

## Phép phân tích {#the-decomposition}

Xếp các hướng đầu vào thành các cột của $$V$$, các hướng đầu ra thành các cột của $$U$$, và các hệ số kéo giãn lên đường chéo của $$\Sigma$$. Các hệ thức $$A\mathbf{v}_i = \sigma_i \mathbf{u}_i$$ trở thành $$AV = U\Sigma$$, và vì các cột của $$V$$ trực chuẩn nên $$V^{-1} = V^\top$$:

$$
A = U \Sigma V^\top .
$$

Với ma trận $$A$$ cỡ $$m \times n$$:

- $$V$$ có cỡ $$n \times n$$ và trực giao ($$V^\top V = I$$); các cột $$\mathbf{v}_i$$ của nó là các **vector kỳ dị phải** (right singular vectors), tạo thành một cơ sở trực chuẩn của không gian đầu vào.
- $$U$$ có cỡ $$m \times m$$ và trực giao; các cột $$\mathbf{u}_i$$ của nó là các **vector kỳ dị trái** (left singular vectors), tạo thành một cơ sở trực chuẩn của không gian đầu ra.
- $$\Sigma$$ có cỡ $$m \times n$$, mọi phần tử đều bằng 0 trừ các **giá trị kỳ dị** (singular values) $$\sigma_1 \ge \sigma_2 \ge \dots \ge 0$$ nằm trên đường chéo.

Hãy đọc $$A\mathbf{x} = U\big(\Sigma (V^\top \mathbf{x})\big)$$ từ phải sang trái. $$V^\top$$ xoay (hoặc lấy đối xứng) $$\mathbf{x}$$ sao cho các $$\mathbf{v}_i$$ thẳng hàng với các trục tọa độ. $$\Sigma$$ kéo giãn trục thứ $$i$$ với hệ số $$\sigma_i$$, đồng thời bỏ bớt hoặc thêm chiều khi $$m \neq n$$. $$U$$ xoay kết quả về đúng vị trí. Xoay, kéo giãn, xoay.

Khai triển tích này, ta được dạng mà hầu hết các ứng dụng sử dụng: một tổng các mảnh hạng một, xếp theo mức độ quan trọng:

$$
A = \sum_{i=1}^{r} \sigma_i\, \mathbf{u}_i \mathbf{v}_i^\top ,
$$

trong đó $$r$$ là số giá trị kỳ dị khác 0. Ở đây chỉ $$r$$ cột đầu của $$U$$ và $$V$$ là có ý nghĩa; chỉ giữ lại các cột đó, ta được **SVD thu gọn** (compact SVD), với $$U_r$$ cỡ $$m \times r$$, $$\Sigma_r$$ cỡ $$r \times r$$, và $$V_r$$ cỡ $$n \times r$$. (Bản **thin SVD** mà các thư viện trả về, ví dụ `np.linalg.svd(A, full_matrices=False)`, giữ $$\min(m, n)$$ cột đầu, kể cả những cột ứng với giá trị kỳ dị bằng 0.)

## SVD từ đâu mà có: các vector riêng của AᵀA {#where-the-svd-comes-from-the-eigenvectors-of-aᵀa}

Vì sao các trục vuông góc như vậy luôn tồn tại? Hãy xét độ dài của $$A\mathbf{x}$$:

$$
\lVert A\mathbf{x} \rVert^2 = \mathbf{x}^\top A^\top A\, \mathbf{x} .
$$

Ma trận $$A^\top A$$ có cỡ $$n \times n$$ và đối xứng, các trị riêng của nó đều $$\ge 0$$ vì tại các vector riêng đơn vị, chúng bằng $$\lVert A\mathbf{x} \rVert^2$$. Do đó, theo định lý phổ ([[Eigenvalues and Eigenvectors]]), nó có một cơ sở trực chuẩn gồm các vector riêng $$\mathbf{v}_1, \dots, \mathbf{v}_n$$ với các trị riêng $$\lambda_1 \ge \dots \ge \lambda_n \ge 0$$. Ta dựng SVD từ chúng:

1. Đặt $$\sigma_i = \sqrt{\lambda_i}$$. Khi đó $$\lVert A\mathbf{v}_i \rVert^2 = \mathbf{v}_i^\top A^\top A \mathbf{v}_i = \lambda_i$$, nên $$\sigma_i = \lVert A\mathbf{v}_i \rVert$$.
2. Với $$\sigma_i > 0$$, đặt $$\mathbf{u}_i = A\mathbf{v}_i / \sigma_i$$, một vector đơn vị; theo cách dựng thì $$A\mathbf{v}_i = \sigma_i \mathbf{u}_i$$.
3. Các $$\mathbf{u}_i$$ vuông góc với nhau, vì các $$\mathbf{v}_i$$ là vector riêng:

   $$
   \mathbf{u}_i^\top \mathbf{u}_j = \frac{\mathbf{v}_i^\top A^\top A\, \mathbf{v}_j}{\sigma_i \sigma_j} = \frac{\lambda_j\, \mathbf{v}_i^\top \mathbf{v}_j}{\sigma_i \sigma_j} = 0 \quad \text{for } i \neq j .
   $$

4. Nếu $$r < m$$, bổ sung thêm các vector tùy ý để các $$\mathbf{u}_i$$ thành một cơ sở trực chuẩn của $$\mathbb{R}^m$$; các vector thêm vào sẽ bị nhân với 0.

Vậy **các giá trị kỳ dị là căn bậc hai của các trị riêng của $$A^\top A$$**, các vector kỳ dị phải là các vector riêng của nó, và (lập luận tương tự với $$AA^\top$$) các vector kỳ dị trái là các vector riêng của $$AA^\top$$. Với ma trận đối xứng có các trị riêng không âm, SVD và phân tích trị riêng trùng nhau; với ma trận đối xứng có trị riêng âm, $$\sigma_i = \lvert \lambda_i \rvert$$ và dấu được chuyển sang $$U$$.

### Tính tay ví dụ 2 × 2 {#the-2--2-example-by-hand}

Với $$A = \begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix}$$:

1. $$A^\top A = \begin{bmatrix} 3 & 4 \\ 0 & 5 \end{bmatrix} \begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix} = \begin{bmatrix} 25 & 20 \\ 20 & 25 \end{bmatrix}$$.
2. Các trị riêng của nó là $$25 \pm 20$$, tức $$45$$ và $$5$$, với các vector riêng $$\mathbf{v}_1 = (1, 1)/\sqrt2$$ và $$\mathbf{v}_2 = (1, -1)/\sqrt2$$.
3. Các giá trị kỳ dị: $$\sigma_1 = \sqrt{45} \approx 6.708$$ và $$\sigma_2 = \sqrt5 \approx 2.236$$.
4. $$A\mathbf{v}_1 = (3, 9)/\sqrt2$$; chia cho $$\sqrt{45}$$ để được $$\mathbf{u}_1 = (1, 3)/\sqrt{10}$$.
5. $$A\mathbf{v}_2 = (3, -1)/\sqrt2$$; chia cho $$\sqrt5$$ để được $$\mathbf{u}_2 = (3, -1)/\sqrt{10}$$.
6. Kiểm tra: $$\mathbf{u}_1^\top \mathbf{u}_2 = (3 - 3)/10 = 0$$ ✓. $$\sigma_1 \sigma_2 = \sqrt{225} = 15 = \det A$$ ✓, đúng như mong đợi: phép xoay không làm thay đổi diện tích, nên hệ số co giãn diện tích chính là tích các hệ số kéo giãn.

Vậy

$$
A = \underbrace{\frac{1}{\sqrt{10}}\begin{bmatrix} 1 & 3 \\ 3 & -1 \end{bmatrix}}_{U}\ \underbrace{\begin{bmatrix} \sqrt{45} & 0 \\ 0 & \sqrt5 \end{bmatrix}}_{\Sigma}\ \underbrace{\frac{1}{\sqrt2}\begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}}_{V^\top} .
$$

Các hàm tính SVD tổng quát không lập $$A^\top A$$, vì làm vậy sẽ bình phương số điều kiện (xem bên dưới); chúng làm việc trực tiếp trên $$A$$, bằng những phương pháp lặp ổn định hơn. Khi $$A$$ có số hàng lớn hơn nhiều so với số cột và không cần độ chính xác tối đa, đi qua $$A^\top A$$ vẫn là một lối tắt phổ biến: [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) của scikit-learn mặc định làm vậy khi có ít hơn 1000 đặc trưng và số mẫu nhiều hơn 10 lần số đặc trưng.

## Các giá trị kỳ dị cho ta biết gì {#what-the-singular-values-tell-you}

**Hạng.** $$A\mathbf{x} = \sum_i \sigma_i (\mathbf{v}_i^\top \mathbf{x})\, \mathbf{u}_i$$, nên mọi đầu ra đều nằm trong không gian sinh bởi các $$\mathbf{u}_i$$ có $$\sigma_i > 0$$. [[Rank|Hạng]] chính là số giá trị kỳ dị khác 0. SVD còn cho ngay cơ sở của các không gian con trong bài [[Span, Basis and Rank]]: $$\mathbf{u}_1, \dots, \mathbf{u}_r$$ sinh ra không gian cột, còn $$\mathbf{v}_{r+1}, \dots, \mathbf{v}_n$$ sinh ra không gian null (null space).

**Hạng số học.** Với số dấu phẩy động (floating-point), một giá trị kỳ dị hiếm khi đúng bằng 0. Một ma trận có các giá trị kỳ dị $$(10, 3, 10^{-9})$$ có hạng 3 trên giấy, nhưng trên thực tế có hạng 2. Đếm số giá trị kỳ dị lớn hơn một ngưỡng sai số là cách đáng tin cậy để đo hạng, và hình dạng của cả phổ (tốc độ $$\sigma_i$$ giảm dần) cho biết ma trận có thể nén được đến đâu.

**Độ kéo giãn lớn nhất.** $$\sigma_1 = \max_{\lVert \mathbf{x} \rVert = 1} \lVert A\mathbf{x} \rVert$$ là **chuẩn phổ** (spectral norm) $$\lVert A \rVert_2$$, tức mức khuếch đại lớn nhất mà ma trận có thể áp lên một đầu vào. Trong ví dụ của ta, nó bằng 6.71, dù không phần tử nào vượt quá 5. Với một lớp tuyến tính, đây chính là hằng số Lipschitz của nó; đó là lý do người ta dùng **spectral normalization** (chuẩn hóa phổ: chia ma trận trọng số cho một ước lượng của $$\sigma_1$$) để giữ cho discriminator của [[Generative Adversarial Networks|GAN]] được trơn.

**Số điều kiện.** Với ma trận vuông khả nghịch, số điều kiện (condition number) là $$\kappa = \sigma_1 / \sigma_n$$. Khi giải $$A\mathbf{x} = \mathbf{b}$$, sai số tương đối trong $$\mathbf{b}$$ có thể bị khuếch đại tới $$\kappa$$ lần. Vì các giá trị kỳ dị của $$A^\top A$$ là $$\sigma_i^2$$, việc tính $$A^\top A$$ sẽ bình phương số điều kiện: $$\kappa = 10^4$$ thành $$10^8$$, vượt quá khả năng phân giải của float32 (khoảng 7 chữ số có nghĩa).

## Xấp xỉ hạng thấp tốt nhất {#the-best-low-rank-approximation}

Chỉ giữ $$k$$ số hạng đầu của tổng:

$$
A_k = \sum_{i=1}^{k} \sigma_i\, \mathbf{u}_i \mathbf{v}_i^\top .
$$

**Định lý Eckart–Young** nói rằng không có ma trận hạng $$k$$ nào gần $$A$$ hơn, theo cả chuẩn phổ lẫn chuẩn Frobenius (căn bậc hai của tổng bình phương các phần tử), và sai số đúng bằng phần đã bị cắt bỏ:

$$
\lVert A - A_k \rVert_2 = \sigma_{k+1}, \qquad \lVert A - A_k \rVert_F = \sqrt{\sigma_{k+1}^2 + \dots + \sigma_r^2} .
$$

Trực giác: SVD sắp xếp các hướng của $$A$$ theo mức độ kéo giãn, mà một ma trận hạng $$k$$ chỉ tái tạo được $$k$$ hướng, nên cách tốt nhất nó có thể làm là giữ lại $$k$$ hướng mạnh nhất.

### Tính tay một xấp xỉ hạng một {#a-rank-one-approximation-by-hand}

Lấy

$$
B = \begin{bmatrix} 3 & 2 & 2 \\ 2 & 3 & -2 \end{bmatrix} .
$$

Ở đây ma trận $$2 \times 2$$ $$BB^\top = \begin{bmatrix} 17 & 8 \\ 8 & 17 \end{bmatrix}$$ dễ tính hơn: trị riêng là $$25$$ và $$9$$, nên $$\sigma_1 = 5$$ và $$\sigma_2 = 3$$. Vector kỳ dị trái đầu tiên là $$\mathbf{u}_1 = (1, 1)/\sqrt2$$, và $$\mathbf{v}_1 = B^\top \mathbf{u}_1 / \sigma_1 = (5, 5, 0)/(5\sqrt2) = (1, 1, 0)/\sqrt2$$. Xấp xỉ hạng một tốt nhất là

$$
B_1 = 5\, \mathbf{u}_1 \mathbf{v}_1^\top = \frac{5}{2}\begin{bmatrix} 1 & 1 & 0 \\ 1 & 1 & 0 \end{bmatrix} = \begin{bmatrix} 2.5 & 2.5 & 0 \\ 2.5 & 2.5 & 0 \end{bmatrix},
$$

$$
B - B_1 = \begin{bmatrix} 0.5 & -0.5 & 2 \\ -0.5 & 0.5 & -2 \end{bmatrix} .
$$

Tổng bình phương các phần tử của phần sai số là $$4 \cdot 0.25 + 2 \cdot 4 = 9 = \sigma_2^2$$, đúng như Eckart–Young khẳng định. Phần hạng một nắm bắt điểm chung của hai hàng (cả hai đều lớn ở hai cột đầu); phần còn lại là chỗ hai hàng khác nhau.

### Lưu trữ: vì sao nén được {#storage-why-compression-works}

Một xấp xỉ hạng $$k$$ của ma trận $$m \times n$$ chỉ cần lưu $$k$$ cột của $$U$$, $$k$$ cột của $$V$$ và $$k$$ giá trị kỳ dị: tổng cộng $$k(m + n + 1)$$ số thay vì $$mn$$ số. Với một ảnh xám $$512 \times 512$$:

| hạng k | số lượng số cần lưu | tỉ lệ so với 262,144 |
|---|---|---|
| 5 | 5,125 | 2.0% |
| 20 | 20,500 | 7.8% |
| 50 | 51,250 | 19.6% |

Mỗi mức hạng cho ảnh đẹp đến đâu còn tùy vào tốc độ giảm của các giá trị kỳ dị của ảnh. Với ảnh chụp tự nhiên, chúng giảm rất nhanh: vài số hạng đã cho bố cục thô, và vài chục số hạng cho phần lớn chi tiết. Ngược lại, nhiễu trải ra khắp các giá trị kỳ dị, nên cắt bớt SVD cũng đồng thời khử nhiễu. Hình 2 kiểm chứng cả hai nhận định này trên một bức ảnh thật.

<figure class="nb-fig">
<img src="/assets/img/notebook/svd-photo-low-rank.png" alt="Năm ô hình. a: các giá trị kỳ dị theo thang log, vẽ theo chỉ số, cho một ảnh xám 427 x 427 (xanh dương) và cho nhiễu mô phỏng cùng kích thước (cam); giá trị của ảnh giảm từ 266 xuống khoảng 3 trong 50 giá trị đầu và tiếp tục giảm, giá trị của nhiễu bắt đầu gần 4 và giảm chậm. b: sai số tương đối của xấp xỉ hạng k theo k, trục log; đường Eckart–Young màu xanh của ảnh giảm từ 0.29 tại k = 1 về 0, các vòng tròn là sai số đo trực tiếp nằm đúng trên đường đó; đường màu cam cho ảnh có nhiễu, đo so với ảnh sạch, đi xuống theo nó tới cực tiểu 0.126 tại k = 53 (đường nét đứt) rồi tăng lên 0.153. c đến e: ảnh tái tạo ở hạng 5, hạng 20 và hạng 50 của bức ảnh, một ngôi chùa tháp bên hồ; hạng 5 chỉ cho các dải ngang và dọc mờ, hạng 20 cho thấy rõ tòa nhà, hạng 50 thêm cây cối và chi tiết mái. Chú thích dưới các ảnh ghi 2.3%, 9.4% và 23.4% lượng số cần lưu, với sai số 18.0%, 13.2% và 9.6%." loading="lazy">
<figcaption>Hình 2. SVD của một ảnh chụp xám 427 × 427. (a) Các giá trị kỳ dị giảm nhanh: σ₁ = 266, và σ₅₀ chỉ bằng 1.3% của σ₁. Với ma trận nhiễu Gauss mô phỏng (độ lệch chuẩn 0.1 trên thang pixel 0–1, seed 0), σ₅₀ vẫn bằng 80% của σ₁. (b) Sai số Frobenius tương đối ‖A − Aₖ‖_F / ‖A‖_F. Đường liền là công thức Eckart–Young, tức căn bậc hai của tổng các σᵢ² bị bỏ đi; các vòng tròn là sai số đo bằng cách dựng Aₖ rồi lấy hiệu, và chúng khớp với công thức tới 2·10⁻¹⁶. Riêng hạng 1 đã giữ 91% bình phương chuẩn, nên sai số bắt đầu chỉ ở mức 29%. Đường màu cam cộng nhiễu vào ảnh, cắt bớt SVD của ảnh nhiễu, rồi đo so với ảnh sạch. Riêng nhiễu đã gây sai số 15.3%; giữ 53 thành phần thì sai số giảm còn 12.6%, vì từ khoảng thành phần thứ 40 trở đi, các giá trị kỳ dị của ảnh nhỏ hơn những giá trị lớn nhất của nhiễu, nên các thành phần sau mang nhiều nhiễu hơn là hình ảnh. (c–e) Ảnh tái tạo ở hạng 5, 20 và 50. Theo cách đếm lưu trữ ở trên, k(m + n + 1) số, chúng cần 2.3%, 9.4% và 23.4% so với 182,329 pixel; sai số tương đối là 18.0%, 13.2% và 9.6%. Hạng 5 chỉ cho bố cục thô, ghép từ các dải ngang và dọc (mỗi số hạng uᵢvᵢᵀ là một tích ngoài); hạng 20 cho thấy tòa nhà; hạng 50 bổ sung phần lớn chi tiết nhỏ.
<span class="nb-credit">Ảnh: Daniel Buechele, CC BY 2.0 (ảnh mẫu china.jpg của scikit-learn). Nhiễu là mô phỏng. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Giả nghịch đảo và bình phương tối thiểu {#the-pseudo-inverse-and-least-squares}

Khi $$A\mathbf{x} = \mathbf{b}$$ không có nghiệm đúng, hoặc có vô số nghiệm, SVD vẫn cho một đáp án chuẩn tắc. Ý tưởng: nghịch đảo những gì có thể nghịch đảo:

$$
A^{+} = V \Sigma^{+} U^\top, \qquad \Sigma^{+} = \text{transpose of } \Sigma \text{ with each nonzero } \sigma_i \text{ replaced by } 1/\sigma_i .
$$

Ma trận **giả nghịch đảo Moore–Penrose** (pseudo-inverse) này cho $$\mathbf{x}^{+} = A^{+}\mathbf{b} = \sum_{i \le r} \frac{\mathbf{u}_i^\top \mathbf{b}}{\sigma_i}\, \mathbf{v}_i$$ (trong công thức trên, Σ⁺ là chuyển vị của Σ, trong đó mỗi σᵢ khác 0 được thay bằng 1/σᵢ). Đọc từng số hạng: chiếu $$\mathbf{b}$$ lên từng hướng đầu ra, hoàn tác phép kéo giãn, rồi đưa về hướng đầu vào tương ứng. Những hướng mà $$A$$ không với tới được thì bị bỏ qua (nên phần dư nhỏ nhất có thể, chính là nghiệm bình phương tối thiểu của [[Linear Regression]]), còn các hướng thuộc không gian null nhận trọng số 0 (nên trong mọi nghiệm bình phương tối thiểu, nghiệm này có chuẩn nhỏ nhất). Đó là cách bài toán hồi quy có các cột cộng tuyến trong bài [[Span, Basis and Rank]] nhận được đáp án $$(\tfrac13, \tfrac13, \tfrac23)$$.

Công thức này cũng chỉ ra mối nguy: một $$\sigma_i$$ rất nhỏ nghĩa là chia cho một số gần bằng 0, làm khuếch đại mọi nhiễu trong $$\mathbf{u}_i^\top \mathbf{b}$$. Có hai cách chữa: **cắt bớt** (coi các $$\sigma_i$$ dưới một ngưỡng là 0), hoặc dùng **ridge regression** (hồi quy ridge): nghiệm của nó, viết trong cùng cơ sở đó, thay $$1/\sigma_i$$ bằng $$\sigma_i / (\sigma_i^2 + \lambda)$$. Với $$\sigma_i$$ lớn, giá trị này xấp xỉ $$1/\sigma_i$$; với các giá trị nhỏ, nó giảm mượt về 0. [[Regularization|Chính quy hóa]] chính là một phép cắt bớt SVD "mềm".

## PCA là SVD của dữ liệu đã trừ trung bình {#pca-is-the-svd-of-the-centered-data}

Đặt $$n$$ mẫu, mỗi mẫu có $$d$$ đặc trưng, vào các hàng của $$X$$ rồi trừ đi trung bình của từng cột. Ma trận hiệp phương sai là $$C = X^\top X / (n - 1)$$. Với $$X = U\Sigma V^\top$$,

$$
C = \frac{V \Sigma^\top U^\top U \Sigma V^\top}{n - 1} = V\, \frac{\Sigma^\top \Sigma}{n - 1}\, V^\top .
$$

Đây chính là một phân tích trị riêng của $$C$$. Do đó:

- các hướng chính của [[Principal Component Analysis|PCA]] là các vector kỳ dị phải $$\mathbf{v}_i$$;
- phương sai theo hướng $$i$$ là $$\sigma_i^2 / (n - 1)$$;
- tọa độ của các mẫu trong cơ sở đó (điểm thành phần chính, principal component scores) là $$XV = U\Sigma$$.

Tính PCA bằng SVD của $$X$$ thay vì phân tích trị riêng của $$X^\top X$$ giúp tránh bình phương số điều kiện; với dữ liệu lớn, ta chỉ cần $$k$$ vector kỳ dị đầu tiên, và randomized SVD hay power iteration tìm chúng với chi phí rất thấp. Theo Eckart–Young, chiếu lên $$k$$ hướng đầu tiên cũng chính là cách tái tạo hạng $$k$$ có sai số bình phương nhỏ nhất.

## Cấu trúc hạng thấp trong mô hình {#low-rank-structure-in-models}

- **Embedding từ ma trận đồng xuất hiện.** Latent semantic analysis (LSA, phân tích ngữ nghĩa tiềm ẩn) lấy ma trận đếm từ–văn bản (sau khi đánh lại trọng số) và giữ $$k$$ vector kỳ dị đầu tiên; các hàng của $$U_k \Sigma_k$$ chính là các vector từ. Những phương pháp sau này như word2vec học trực tiếp các [[Embeddings|embedding]] tương tự, và người ta đã chứng minh rằng mục tiêu huấn luyện của chúng ngầm phân tích nhân tử một ma trận thống kê đồng xuất hiện đã được dịch đi một hằng số.
- **Nén một lớp đã huấn luyện.** Thay ma trận trọng số $$W$$ bằng SVD đã cắt bớt của nó, lưu dưới dạng hai thừa số mỏng $$U_k \Sigma_k$$ và $$V_k^\top$$. Một lớp trở thành hai lớp nhỏ hơn; chi phí giảm từ $$mn$$ xuống $$k(m + n)$$ phép nhân-cộng cho mỗi đầu vào.
- **Adapter hạng thấp.** [[Fine-Tuning and LoRA|LoRA]] học trực tiếp phần cập nhật $$\Delta W$$ dưới dạng tích của hai ma trận mỏng, với giả định rằng thay đổi cần cho một tác vụ mới có phổ giảm nhanh, ngay cả khi $$W$$ không như vậy.
- **Chẩn đoán quá trình huấn luyện.** Phổ giá trị kỳ dị của các ma trận trọng số, hoặc của một batch biểu diễn, là một công cụ chẩn đoán phổ biến: chỉ vài giá trị kỳ dị áp đảo nghĩa là lớp đó, hay biểu diễn đó, thực chất chỉ dùng rất ít chiều (ví dụ hiện tượng sụp đổ biểu diễn, collapse, trong [[Contrastive Learning]]).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tìm các giá trị kỳ dị và vector kỳ dị của $$A = \begin{bmatrix} 0 & 2 \\ 1 & 0 \end{bmatrix}$$.</summary>

$$A^\top A = \begin{bmatrix} 1 & 0 \\ 0 & 4 \end{bmatrix}$$, nên $$\sigma_1 = 2$$ với $$\mathbf{v}_1 = (0, 1)$$ và $$\sigma_2 = 1$$ với $$\mathbf{v}_2 = (1, 0)$$. Khi đó $$\mathbf{u}_1 = A\mathbf{v}_1 / 2 = (1, 0)$$ và $$\mathbf{u}_2 = A\mathbf{v}_2 / 1 = (0, 1)$$. Kiểm tra: $$\sigma_1 \sigma_2 = 2 = \lvert \det A \rvert$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Phép trượt $$\begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}$$ có cả hai trị riêng bằng 1. Điều đó có nghĩa là nó không kéo giãn vector nào không?</summary>

Không. Các giá trị kỳ dị của nó là căn bậc hai các trị riêng của $$A^\top A = \begin{bmatrix} 1 & 1 \\ 1 & 2 \end{bmatrix}$$, tức $$(3 \pm \sqrt5)/2$$, nên $$\sigma_1 \approx 1.618$$ và $$\sigma_2 \approx 0.618$$. Trị riêng mô tả những hướng nằm yên trên đường thẳng của chúng; giá trị kỳ dị mô tả độ kéo giãn lớn nhất và nhỏ nhất, và với ma trận không đối xứng hai thứ này có thể khác nhau.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một ma trận có các giá trị kỳ dị 10, 4, 2 và 1. Xấp xỉ hạng 2 tốt nhất của nó có sai số chuẩn phổ và sai số Frobenius bằng bao nhiêu, và chiếm bao nhiêu phần chuẩn Frobenius của ma trận?</summary>

Theo Eckart–Young, sai số chuẩn phổ là $$\sigma_3 = 2$$ và sai số Frobenius là $$\sqrt{2^2 + 1^2} = \sqrt5 \approx 2.24$$. Cả ma trận có $$\lVert A \rVert_F = \sqrt{100 + 16 + 4 + 1} = 11$$, nên sai số tương đối khoảng 20% (xem [Xấp xỉ hạng thấp tốt nhất](#the-best-low-rank-approximation)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn lưu một ma trận $$1000 \times 800$$ dưới dạng SVD cắt bớt hạng 30. Bạn giữ bao nhiêu con số, so với cả ma trận?</summary>

$$30 \cdot (1000 + 800 + 1) = 54{,}030$$ số so với $$800{,}000$$, khoảng 6.8%. Xấp xỉ đó tốt hay không phụ thuộc vào việc các giá trị kỳ dị sau cái thứ 30 giảm nhanh đến đâu.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Giải bài toán bình phương tối thiểu bằng giả nghịch đảo cho ra các trọng số rất lớn và không ổn định. Giá trị kỳ dị khác 0 nhỏ nhất của $$A$$ là $$10^{-6}$$. Vì sao điều đó quan trọng, và bạn có thể làm gì?</summary>

Giả nghịch đảo chia thành phần $$\mathbf{u}_i^\top \mathbf{b}$$ cho $$\sigma_i$$, nên nhiễu theo hướng đó bị nhân lên $$10^6$$ lần. Hãy coi các giá trị kỳ dị quá nhỏ là 0 (cắt bớt), hoặc dùng ridge regression, vốn thay $$1/\sigma_i$$ bằng $$\sigma_i / (\sigma_i^2 + \lambda)$$ và nhờ đó làm yếu dần các hướng nhỏ một cách êm.

</details>

## Tìm hiểu thêm {#learn-more}

- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 4 (Matrix Decompositions), các mục về phân tích giá trị kỳ dị và xấp xỉ ma trận.
- [Deep Learning book](https://www.deeplearningbook.org/): chương 2, mục 2.8 (Singular Value Decomposition) và 2.9 (Moore–Penrose pseudoinverse).
- [Introduction to Linear Algebra (Strang)](https://math.mit.edu/~gs/linearalgebra/): chương về phân tích giá trị kỳ dị.
