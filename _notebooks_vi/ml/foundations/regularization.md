---
title: Regularization
subtitle: "Chính quy hóa"
updated: 2027-01-02
order: 4
tags: [foundations, regularization]
aliases: [Dropout]
---

> **Vì sao quan trọng?** Một mô hình linh hoạt có thể khớp cả những điều ngẫu nhiên trong các ví dụ huấn luyện rồi làm kém trên dữ liệu mới (overfitting). Chính quy hóa (regularization) là mọi thay đổi làm giảm hiện tượng này mà không cần thu thập thêm dữ liệu. Dạng thường gặp nhất là thêm một khoản phạt giữ cho các trọng số nhỏ. Nó có những tên khác nhau: ridge regression với mô hình tuyến tính, weight decay với mạng nơ-ron. Một dạng khác, dropout, tắt ngẫu nhiên một số phần của mạng nơ-ron trong lúc huấn luyện.

**Cần biết trước:** [[Overfitting and Generalization]] · [[Loss Functions]] · [[Dot Product and Norms]] · [[MAP Estimation]] · [[Expectation and Variance]]<br>**Đọc tiếp:** [[Linear Regression]] · [[Neural Networks]] · [[Momentum and Adam]] · [[Initialization and Normalization]] · [[Transformer]]
{: .nb-path}

## Phạt sự phức tạp {#a-penalty-on-complexity}

Hình 1 bên dưới khớp mười điểm có nhiễu bằng một đa thức bậc 9, $$b + w_1 x + w_2 x^2 + \dots + w_9 x^9$$. Có thể chọn các trọng số $$w_1, \dots, w_9$$ sao cho đường cong đi qua mọi điểm, nhưng khi đó chúng trở nên khổng lồ, với các dấu ngược nhau gần như triệt tiêu nhau tại các điểm. Ở giữa các điểm thì chúng không triệt tiêu, và đường cong dao động rất mạnh. Loss huấn luyện chỉ nhìn vào các điểm, nên nó không bận tâm. Vì vậy ta thêm một số hạng thứ hai, ưu tiên các trọng số nhỏ. **Hàm mục tiêu có phạt**, tức đại lượng mà giờ ta cực tiểu hóa, là

$$
J(\theta) = \hat{R}(\theta) + \lambda\, \Omega(\theta) .
$$

Ở đây $$\theta$$ là tất cả tham số của mô hình. $$\hat{R}(\theta)$$ là loss huấn luyện, tức loss trung bình trên $$n$$ ví dụ huấn luyện (xem [[Loss Functions]]). $$\Omega(\theta) \ge 0$$ (omega hoa) là khoản phạt: một con số tăng theo độ lớn của các tham số. $$\lambda \ge 0$$ (lambda) cho biết khoản phạt được tính nặng đến đâu. Với $$\lambda = 0$$ thì không có phạt, và ta trở lại với việc chỉ cực tiểu hóa loss huấn luyện. Với $$\lambda$$ rất lớn, khoản phạt lấn át loss, và cách tốt nhất là làm cho $$\Omega(\theta)$$ gần bằng 0, bất kể dữ liệu nói gì.

Hai khoản phạt chuẩn dùng các [[Dot Product and Norms|chuẩn (norm)]] của vector trọng số $$w$$, tức hai cách đo độ lớn của nó. Lấy $$w = (3, -1)$$ làm ví dụ:

- **L2** (ridge regression, "weight decay"): $$\Omega(w) = \lVert w \rVert_2^2 = \sum_j w_j^2$$, tức tổng các bình phương. Với ví dụ trên, nó bằng $$9 + 1 = 10$$.
- **L1** (lasso): $$\Omega(w) = \lVert w \rVert_1 = \sum_j \lvert w_j \rvert$$, tức tổng các độ lớn, bỏ dấu. Với ví dụ trên, nó bằng $$3 + 1 = 4$$.

Hằng số $$b$$ mà mô hình cộng vào mọi dự đoán, gọi là hệ số chặn (bias), thường không bị phạt: nó chỉ dịch cả đường cong lên hoặc xuống chứ không làm đường cong dao động thêm. Vì lý do tương tự, mạng nơ-ron thường không áp dụng weight decay cho các hệ số chặn và cho các hệ số co giãn bên trong lớp chuẩn hóa ([[Initialization and Normalization]]).

Từ "bias" còn có nghĩa thứ hai, trong bài [[Overfitting and Generalization]]: ở đó nó là độ chệch, tức sai số của một mô hình bị lệch tính theo trung bình, còn phương sai là mức phân tán của các dự đoán khi đổi tập huấn luyện. Một khoản phạt làm phương sai giảm, vì mô hình không còn chạy theo từng điểm nhiễu. Nó làm độ chệch tăng, vì mọi trọng số bị kéo về phía 0. Với $$\lambda$$ được chọn tốt, phương sai giảm nhiều hơn mức độ chệch tăng, và sai số trên dữ liệu mới giảm xuống.

<figure class="nb-fig">
<div class="nb-widget" data-widget="regression" data-config='{"degree":9,"test":true,"ridge":true,"lambda":0}'></div>
<figcaption>Hình 1. Thử xem: một đa thức bậc 9 đi qua mười điểm có nhiễu của sin(2πx) chạm đúng vào từng điểm và trượt rất xa các điểm giữ lại. Hãy tăng khoản phạt ridge λ: ở λ ≈ 0.0001 các chỗ uốn lượn biến mất và sai số trên điểm giữ lại giảm khoảng tám lần; tăng tiếp thì đường cong phẳng dần thành một hằng số (underfitting). λ tốt nhất là giá trị cho sai số thấp nhất trên dữ liệu giữ lại, và tìm ra nó là việc của tập validation, tức những ví dụ để riêng, không dùng để huấn luyện, dành cho các lựa chọn như vậy.</figcaption>
</figure>

## Ridge regression dạng nghiệm đóng {#ridge-regression-in-closed-form}

Lấy [[Linear Regression|linear regression]], mô hình dự đoán mỗi giá trị đích bằng một tổng có trọng số của các đặc trưng. Xếp các đặc trưng của $$n$$ ví dụ vào các hàng của một ma trận $$X \in \mathbb{R}^{n \times d}$$ (ma trận thiết kế) và các giá trị đích vào $$y \in \mathbb{R}^n$$. Khi đó các dự đoán là $$Xw$$, mỗi ví dụ một dự đoán. Ở đây ta cộng các sai số bình phương thay vì lấy trung bình, điều này chỉ làm đổi thang đo của $$\lambda$$. Hàm mục tiêu ridge là tổng các sai số bình phương cộng với khoản phạt L2:

$$
J(w) = \lVert y - Xw \rVert_2^2 + \lambda \lVert w \rVert_2^2 .
$$

Tại điểm cực tiểu, gradient bằng 0, và với hàm mục tiêu này ta giải ra được $$w$$ trực tiếp, không cần các bước huấn luyện nhỏ (gọi là **nghiệm đóng**). Mỗi dòng là một bước, với $$I$$ là ma trận đơn vị, có số 1 trên đường chéo và 0 ở mọi chỗ khác:

$$
\nabla_w J = -2 X^\top (y - Xw) + 2 \lambda w = 0
$$

$$
X^\top X w + \lambda w = X^\top y
$$

$$
\hat w_{\text{ridge}} = (X^\top X + \lambda I)^{-1} X^\top y .
$$

Bình phương tối thiểu thông thường (OLS), tức cùng mô hình này nhưng không có phạt, có nghiệm $$(X^\top X)^{-1} X^\top y$$. Thay đổi duy nhất là $$\lambda$$ được cộng vào mỗi phần tử trên đường chéo của $$X^\top X$$. Điều này còn có lợi ích thứ hai. Bình phương tối thiểu cần nghịch đảo của $$X^\top X$$, và nghịch đảo này không tồn tại khi một đặc trưng tính được từ các đặc trưng khác (chẳng hạn cùng một chiều dài tính theo mét và theo feet) hoặc khi số đặc trưng nhiều hơn số ví dụ, $$d > n$$. Ridge thì luôn có nghịch đảo: các trị riêng của $$X^\top X + \lambda I$$ bằng trị riêng của $$X^\top X$$, vốn không bao giờ âm, cộng thêm $$\lambda$$. Vậy chúng đều dương, và một ma trận đối xứng chỉ có trị riêng dương thì nghịch đảo được.

### Ridge làm gì, theo từng hướng {#what-ridge-does-direction-by-direction}

Ridge không co mọi trọng số như nhau. Điều quan trọng là dữ liệu biến thiên bao nhiêu. Nếu một đặc trưng (hoặc một tổ hợp của các đặc trưng) hầu như không đổi từ ví dụ này sang ví dụ khác, thì dữ liệu nói rất ít về trọng số của nó. Lấy một tổ hợp như vậy, gọi là một hướng, và gọi $$s$$ là tổng bình phương các giá trị của nó trên các ví dụ. Bình phương tối thiểu cho nó một hệ số nào đó, và ridge nhân hệ số này với $$s/(s + \lambda)$$. Với $$\lambda = 1$$:

| $$s$$ | Hệ số nhân $$s/(s + 1)$$ | Tác dụng |
|---|---|---|
| 100 | 0.99 | gần như giữ nguyên |
| 1 | 0.5 | giảm một nửa |
| 0.01 | 0.0099 | gần bằng 0 |

Vậy ridge co mạnh nhất ở nơi dữ liệu biến thiên ít nhất. Đó cũng là nơi ước lượng bình phương tối thiểu không đáng tin: nó chia cho $$s$$ (xem bên dưới), và chia cho 0.01 làm mọi nhiễu trong giá trị đích lớn lên 100 lần.

**Hệ số này từ đâu ra.** Viết phân rã trị riêng $$X^\top X = \sum_j s_j u_j u_j^\top$$ ([[Eigenvalues and Eigenvectors]]): các vector riêng $$u_j$$ là những hướng có độ dài 1 và vuông góc với nhau, còn trị riêng $$s_j \ge 0$$ đo mức dữ liệu biến thiên dọc theo $$u_j$$. Muốn nghịch đảo một ma trận đối xứng, ta giữ nguyên các vector riêng và thay mỗi trị riêng bằng nghịch đảo của nó. Ma trận $$X^\top X + \lambda I$$ có cùng các vector riêng và có trị riêng $$s_j + \lambda$$. Vậy nghiệm ridge và nghiệm bình phương tối thiểu thông thường (OLS) là

$$
\hat w_{\text{ridge}} = \sum_j \frac{u_j^\top X^\top y}{s_j + \lambda}\, u_j, \qquad \hat w_{\text{OLS}} = \sum_j \frac{u_j^\top X^\top y}{s_j}\, u_j .
$$

Chia hai biểu thức cho nhau: dọc theo hướng $$u_j$$, ridge nhân hệ số bình phương tối thiểu với

$$
\frac{s_j}{s_j + \lambda} .
$$

Nếu $$s_j$$ lớn hơn $$\lambda$$ rất nhiều ($$s_j \gg \lambda$$), hệ số này gần bằng 1 và hướng đó gần như giữ nguyên. Nếu $$s_j$$ nhỏ hơn $$\lambda$$ rất nhiều ($$s_j \ll \lambda$$), nó gần bằng 0. Điều này giống với một phương pháp tên là [[Principal Component Analysis]], chỉ giữ lại vài hướng mà dữ liệu biến thiên nhiều nhất và bỏ các hướng còn lại. Ridge không bỏ chúng mà chỉ co chúng lại.

### Tính tay với hai đặc trưng gần giống hệt nhau {#two-nearly-identical-features-by-hand}

Lấy hai đặc trưng gần như là bản sao của nhau, chẳng hạn cùng một nhiệt độ phòng đọc từ hai nhiệt kế. Các phần tử của $$X^\top X$$ là tích vô hướng giữa các cột đặc trưng, còn các phần tử của $$X^\top y$$ là tích vô hướng của mỗi đặc trưng với các giá trị đích. Giả sử các đặc trưng đã được co giãn để tích vô hướng của mỗi đặc trưng với chính nó bằng 1. Khi đó hai bản sao gần giống nhau cũng có tích vô hướng với nhau gần bằng 1, ở đây là 0.99:

$$
X^\top X = \begin{pmatrix} 1 & 0.99 \\ 0.99 & 1 \end{pmatrix}, \qquad X^\top y = \begin{pmatrix} 1 \\ 0.98 \end{pmatrix}.
$$

Các vector riêng là $$u_1 = (1, 1)/\sqrt 2$$ với $$s_1 = 1.99$$ (hướng chung) và $$u_2 = (1, -1)/\sqrt 2$$ với $$s_2 = 0.01$$ (hiệu giữa hai đặc trưng, thứ mà dữ liệu hầu như không xác định được). Hình chiếu của $$X^\top y$$ là $$u_1^\top X^\top y = 1.98/\sqrt 2 = 1.400$$ và $$u_2^\top X^\top y = 0.02/\sqrt 2 = 0.0141$$.

- **Bình phương tối thiểu** ($$\lambda = 0$$): hệ số $$1.400 / 1.99 = 0.704$$ theo $$u_1$$ và $$0.0141 / 0.01 = 1.414$$ theo $$u_2$$. Ghép hai hướng lại: $$w = 0.704\,u_1 + 1.414\,u_2$$, có các thành phần $$(0.704 + 1.414)/\sqrt 2 = 1.497$$ và $$(0.704 - 1.414)/\sqrt 2 = -0.503$$ (tính trước khi làm tròn). Hai đặc trưng chỉ khác nhau 0.02 trong $$X^\top y$$, vậy mà trọng số của chúng lại là 1.5 và −0.5.
- **Ridge, $$\lambda = 0.1$$**: các hệ số nhân $$s/(s + \lambda)$$ là $$1.99 / 2.09 = 0.95$$ và $$0.01 / 0.11 = 0.09$$. Nhân vào, các hệ số trở thành $$0.670$$ và $$0.129$$, nên $$w = (0.565, 0.383)$$.
- **Ridge, $$\lambda = 1$$**: các hệ số nhân là $$1.99 / 2.99 = 0.67$$ và $$0.01 / 1.01 = 0.01$$, nên $$w = (0.341, 0.321)$$. Hai trọng số gần bằng nhau, và cả hai đều nhỏ hơn.

Khi $$\lambda$$ tăng, ridge trước hết loại bỏ hướng hiệu số, thứ mà dữ liệu hầu như không xác định được, rồi mới từ từ co hướng chung. Hai bản sao gần giống nhau cuối cùng có trọng số gần bằng nhau. Điều đó hợp lý, vì chúng mang gần như cùng một thông tin.

## Khoản phạt theo góc nhìn Bayes {#the-bayesian-view-of-penalties}

Khoản phạt còn có thể hiểu là một niềm tin về các trọng số mà ta có trước khi nhìn thấy dữ liệu, gọi là **prior** (phân phối tiên nghiệm). Ta đưa vào hai giả định:

- **Dữ liệu.** Mỗi giá trị đích $$y_i$$ bằng dự đoán $$w^\top x_i$$ cộng với nhiễu hình chuông có độ lệch chuẩn $$\sigma$$, viết là $$y_i \sim \mathcal{N}(w^\top x_i, \sigma^2)$$.
- **Prior.** Mỗi trọng số có lẽ nhỏ: nó tuân theo một đường cong hình chuông quanh 0 với độ lệch chuẩn $$\tau$$, viết là $$w_j \sim \mathcal{N}(0, \tau^2)$$.

[[MAP Estimation]] chọn các trọng số có xác suất cao nhất khi biết cả hai điều đó. Nghĩa là làm cho $$\log p(y \mid X, w) + \log p(w)$$ lớn nhất, hay làm cho số đối của nó nhỏ nhất. Với **prior Gauss** này, số đối đó là

$$
-\log p(y \mid X, w) - \log p(w) = \frac{1}{2\sigma^2} \sum_i (y_i - w^\top x_i)^2 + \frac{1}{2\tau^2} \sum_j w_j^2 + \text{const}.
$$

Nhân tất cả với $$2\sigma^2$$, việc này không làm dịch chuyển điểm cực tiểu. Số hạng thứ nhất trở thành tổng các sai số bình phương, số hạng thứ hai trở thành $$\frac{\sigma^2}{\tau^2} \sum_j w_j^2$$. Đây chính là ridge với $$\lambda = \sigma^2 / \tau^2$$. Vậy khoản phạt mạnh khi ta tin chắc rằng các trọng số nhỏ ($$\tau$$ nhỏ), hoặc khi dữ liệu nhiều nhiễu và ít đáng tin hơn ($$\sigma$$ lớn).

Với **prior Laplace** $$p(w_j) \propto \exp(-\lvert w_j \rvert / b)$$, trong đó $$b > 0$$ quyết định độ rộng (không phải hằng số $$b$$ ở trên) và $$\propto$$ nghĩa là "tỉ lệ với", log của prior là $$-\sum_j \lvert w_j \rvert / b$$ cộng một hằng số. Số đối của nó là một khoản phạt L1, và ta được lasso. So với đường cong hình chuông, mật độ Laplace có một đỉnh nhọn tại 0 và dành nhiều xác suất hơn cho các giá trị lớn. Nó nói rằng "hầu hết trọng số đều gần 0, chỉ một vài trọng số có thể lớn". Bản thân prior không bao giờ làm một trọng số bằng đúng 0. Các trọng số bằng đúng 0 của lasso, tức tính thưa (sparsity), đến từ việc chọn một $$w$$ duy nhất có xác suất cao nhất, như phần tiếp theo cho thấy.

## Vì sao L1 cho ra trọng số bằng đúng 0 {#why-l1-gives-exactly-zero-weights}

**Trường hợp một chiều cho thấy cơ chế.** Giả sử chỉ riêng loss thì sẽ chọn giá trị $$z$$ cho một trọng số. Ta mô tả loss bằng một nửa bình phương khoảng cách tới $$z$$, $$\tfrac12 (w - z)^2$$, và cộng thêm một khoản phạt kéo trọng số về 0: $$\tfrac{\lambda}{2} w^2$$ với L2 hoặc $$\lambda \lvert w \rvert$$ với L1. (Các hệ số một nửa chỉ giúp đạo hàm gọn hơn.) Với $$\lambda = 1$$, các trọng số tốt nhất là:

| $$z$$ | Trọng số với L2 | Trọng số với L1 |
|---|---|---|
| 3 | 1.5 | 2 |
| 0.6 | 0.3 | 0 |

L2 chia $$z$$ cho $$1 + \lambda = 2$$. L1 trừ đi $$\lambda = 1$$ và dừng lại ở 0, nên 0.6 thành 0 chứ không thành −0.4. Hai quy tắc này có được như sau.

**L2.** Cho đạo hàm bằng 0:

$$
\min_w \tfrac12 (w - z)^2 + \tfrac{\lambda}{2} w^2 \quad\Rightarrow\quad w - z + \lambda w = 0 \quad\Rightarrow\quad w = \frac{z}{1 + \lambda}.
$$

Trọng số bị co theo một hệ số cố định nhưng không bao giờ bằng đúng 0, trừ khi $$z$$ bằng 0.

**L1.** Cực tiểu hóa $$\tfrac12 (w - z)^2 + \lambda \lvert w \rvert$$. Khoản phạt $$\lvert w \rvert$$ có một góc nhọn tại 0, nơi nó không có đạo hàm, nên có ba trường hợp:

1. Khi $$w > 0$$, đạo hàm là $$w - z + \lambda$$, bằng 0 tại $$w = z - \lambda$$. Giá trị này chỉ dương nếu $$z > \lambda$$.
2. Khi $$w < 0$$, do đối xứng, $$w = z + \lambda$$. Giá trị này chỉ âm nếu $$z < -\lambda$$.
3. Còn lại, khi $$\lvert z \rvert \le \lambda$$, không phía nào có cực tiểu riêng, nên cực tiểu nằm ngay tại góc, $$w = 0$$.

Gộp lại, ta có quy tắc **ngưỡng mềm (soft-thresholding)**: làm $$z$$ nhỏ đi một lượng $$\lambda$$ nhưng không cho nó vượt qua 0, và giữ nguyên dấu ($$\operatorname{sign}(z)$$ bằng +1 hoặc −1):

$$
w = \operatorname{sign}(z)\, \max(\lvert z \rvert - \lambda, 0).
$$

Lý do của sự khác biệt nằm ở độ dốc của khoản phạt: lực kéo của phạt L2, $$\lambda w$$, yếu dần khi $$w$$ tiến về 0, còn lực kéo của L1 giữ nguyên bằng $$\lambda$$ cho đến tận cùng, đủ để giữ một trọng số yếu ở đúng 0.

**Hình học cho thấy điều đó trong nhiều chiều.** Thêm một khoản phạt có cùng tác dụng với đặt một giới hạn: cực tiểu hóa loss, nhưng chỉ trong các trọng số có $$\Omega(w) \le t$$. Mỗi $$\lambda$$ ứng với một giới hạn $$t$$ nào đó ([[Lagrange Multipliers]]). Với hai trọng số, miền được phép là một hình thoi với L1 và một hình tròn với L2. Cả hai đều được gọi là quả cầu (ball). **Đường đồng mức** là đường cong mà trên đó loss có cùng một giá trị. Bắt đầu từ nơi loss thấp nhất rồi cho các đường đồng mức lớn dần: điểm đầu tiên mà một đường chạm vào miền được phép chính là nghiệm.

<figure class="nb-fig">
<svg viewBox="0 0 580 250" width="580" role="img" aria-label="Miền ràng buộc hình thoi L1 và hình tròn L2 chạm vào các đường đồng mức loss hình elip; nghiệm L1 rơi vào một góc, nơi w2 = 0">
<line class="ax" x1="15" y1="125" x2="275" y2="125"/>
<line class="ax" x1="90" y1="215" x2="90" y2="35"/>
<text class="ts" x="268" y="140">w₁</text><text class="ts" x="96" y="42">w₂</text>
<path class="fm" d="M148.0,125.0 L90.0,67.0 L32.0,125.0 L90.0,183.0 Z"/><path class="c1 thick" d="M148.0,125.0 L90.0,67.0 L32.0,125.0 L90.0,183.0 Z"/>
<path class="c2 thick" d="M278.3,109.9 L276.2,100.6 L272.3,91.3 L266.8,82.3 L259.8,73.7 L251.4,65.9 L242.0,58.9 L231.6,53.0 L220.7,48.3 L209.3,44.9 L197.9,42.9 L186.7,42.4 L176.0,43.3 L166.0,45.7 L157.0,49.4 L149.1,54.5 L142.7,60.7 L137.9,67.9 L134.7,75.9 L133.3,84.6 L133.7,93.7 L135.8,103.0 L139.7,112.3 L145.2,121.3 L152.2,129.9 L160.6,137.7 L170.0,144.7 L180.4,150.6 L191.3,155.3 L202.7,158.7 L214.1,160.7 L225.3,161.2 L236.0,160.3 L246.0,157.9 L255.0,154.2 L262.9,149.1 L269.3,142.9 L274.1,135.7 L277.3,127.7 L278.7,119.0 Z"/>
<path class="c2" d="M254.5,107.2 L253.1,101.0 L250.5,94.7 L246.8,88.7 L242.1,83.0 L236.5,77.7 L230.1,73.0 L223.2,69.1 L215.8,65.9 L208.2,63.6 L200.6,62.3 L193.1,61.9 L185.9,62.6 L179.1,64.2 L173.1,66.7 L167.9,70.0 L163.6,74.2 L160.3,79.0 L158.2,84.4 L157.2,90.3 L157.5,96.4 L158.9,102.6 L161.5,108.9 L165.2,114.9 L169.9,120.6 L175.5,125.9 L181.9,130.6 L188.8,134.5 L196.2,137.7 L203.8,140.0 L211.4,141.3 L218.9,141.7 L226.1,141.0 L232.9,139.4 L238.9,136.9 L244.1,133.6 L248.4,129.4 L251.7,124.6 L253.8,119.2 L254.8,113.3 Z"/>
<path class="c2" d="M231.1,104.6 L230.3,101.4 L229.0,98.2 L227.1,95.0 L224.6,92.1 L221.7,89.4 L218.5,86.9 L214.9,84.9 L211.1,83.3 L207.2,82.1 L203.2,81.4 L199.3,81.2 L195.6,81.5 L192.1,82.4 L189.0,83.7 L186.3,85.4 L184.1,87.6 L182.4,90.0 L181.3,92.8 L180.8,95.8 L180.9,99.0 L181.7,102.2 L183.0,105.4 L184.9,108.6 L187.4,111.5 L190.3,114.2 L193.5,116.7 L197.1,118.7 L200.9,120.3 L204.8,121.5 L208.8,122.2 L212.7,122.4 L216.4,122.1 L219.9,121.2 L223.0,119.9 L225.7,118.2 L227.9,116.0 L229.6,113.6 L230.7,110.8 L231.2,107.8 Z"/>
<circle class="f2" cx="206.0" cy="101.8" r="3.5"/><text class="ts tc" x="206.0" y="117.8">ŵ (không phạt)</text>
<circle class="f3" cx="148.0" cy="125.0" r="5"/>
<text class="tb" x="20" y="22">L1: ‖w‖₁ ≤ 1</text>
<line class="ax" x1="305" y1="125" x2="565" y2="125"/>
<line class="ax" x1="380" y1="215" x2="380" y2="35"/>
<text class="ts" x="558" y="140">w₁</text><text class="ts" x="386" y="42">w₂</text>
<path class="fm" d="M438.0,125.0 L437.5,117.4 L436.0,110.0 L433.6,102.8 L430.2,96.0 L426.0,89.7 L421.0,84.0 L415.3,79.0 L409.0,74.8 L402.2,71.4 L395.0,69.0 L387.6,67.5 L380.0,67.0 L372.4,67.5 L365.0,69.0 L357.8,71.4 L351.0,74.8 L344.7,79.0 L339.0,84.0 L334.0,89.7 L329.8,96.0 L326.4,102.8 L324.0,110.0 L322.5,117.4 L322.0,125.0 L322.5,132.6 L324.0,140.0 L326.4,147.2 L329.8,154.0 L334.0,160.3 L339.0,166.0 L344.7,171.0 L351.0,175.2 L357.8,178.6 L365.0,181.0 L372.4,182.5 L380.0,183.0 L387.6,182.5 L395.0,181.0 L402.2,178.6 L409.0,175.2 L415.3,171.0 L421.0,166.0 L426.0,160.3 L430.2,154.0 L433.6,147.2 L436.0,140.0 L437.5,132.6 Z"/><path class="c1 thick" d="M438.0,125.0 L437.5,117.4 L436.0,110.0 L433.6,102.8 L430.2,96.0 L426.0,89.7 L421.0,84.0 L415.3,79.0 L409.0,74.8 L402.2,71.4 L395.0,69.0 L387.6,67.5 L380.0,67.0 L372.4,67.5 L365.0,69.0 L357.8,71.4 L351.0,74.8 L344.7,79.0 L339.0,84.0 L334.0,89.7 L329.8,96.0 L326.4,102.8 L324.0,110.0 L322.5,117.4 L322.0,125.0 L322.5,132.6 L324.0,140.0 L326.4,147.2 L329.8,154.0 L334.0,160.3 L339.0,166.0 L344.7,171.0 L351.0,175.2 L357.8,178.6 L365.0,181.0 L372.4,182.5 L380.0,183.0 L387.6,182.5 L395.0,181.0 L402.2,178.6 L409.0,175.2 L415.3,171.0 L421.0,166.0 L426.0,160.3 L430.2,154.0 L433.6,147.2 L436.0,140.0 L437.5,132.6 Z"/>
<path class="c2 thick" d="M560.2,109.0 L558.3,100.7 L554.8,92.5 L550.0,84.5 L543.7,76.9 L536.3,69.9 L527.9,63.7 L518.8,58.5 L509.0,54.3 L499.0,51.3 L488.8,49.5 L478.9,49.1 L469.3,49.9 L460.5,52.0 L452.5,55.3 L445.5,59.8 L439.8,65.3 L435.5,71.7 L432.7,78.8 L431.5,86.5 L431.8,94.6 L433.7,102.9 L437.2,111.1 L442.0,119.1 L448.3,126.7 L455.7,133.7 L464.1,139.9 L473.2,145.1 L483.0,149.3 L493.0,152.3 L503.2,154.1 L513.1,154.5 L522.7,153.7 L531.5,151.6 L539.5,148.3 L546.5,143.8 L552.2,138.3 L556.5,131.9 L559.3,124.8 L560.5,117.1 Z"/>
<path class="c2" d="M539.1,106.6 L537.8,101.1 L535.5,95.5 L532.2,90.2 L528.0,85.1 L523.1,80.4 L517.4,76.3 L511.3,72.7 L504.7,69.9 L498.0,67.9 L491.2,66.7 L484.5,66.4 L478.1,67.0 L472.2,68.4 L466.8,70.6 L462.1,73.6 L458.3,77.3 L455.4,81.6 L453.6,86.4 L452.7,91.6 L452.9,97.0 L454.2,102.5 L456.5,108.1 L459.8,113.4 L464.0,118.5 L468.9,123.2 L474.6,127.3 L480.7,130.9 L487.3,133.7 L494.0,135.7 L500.8,136.9 L507.5,137.2 L513.9,136.6 L519.8,135.2 L525.2,133.0 L529.9,130.0 L533.7,126.3 L536.6,122.0 L538.4,117.2 L539.3,112.0 Z"/>
<path class="c2" d="M518.2,104.3 L517.6,101.4 L516.4,98.6 L514.7,95.8 L512.5,93.2 L510.0,90.8 L507.1,88.6 L503.9,86.8 L500.5,85.4 L497.0,84.3 L493.5,83.7 L490.1,83.5 L486.8,83.8 L483.7,84.5 L480.9,85.7 L478.5,87.2 L476.5,89.2 L475.1,91.4 L474.1,93.8 L473.6,96.5 L473.8,99.3 L474.4,102.2 L475.6,105.0 L477.3,107.8 L479.5,110.4 L482.0,112.8 L484.9,115.0 L488.1,116.8 L491.5,118.2 L495.0,119.3 L498.5,119.9 L501.9,120.1 L505.2,119.8 L508.3,119.1 L511.1,117.9 L513.5,116.4 L515.5,114.4 L516.9,112.2 L517.9,109.8 L518.4,107.1 Z"/>
<circle class="f2" cx="496.0" cy="101.8" r="3.5"/><text class="ts tc" x="496.0" y="117.8">ŵ (không phạt)</text>
<circle class="f3" cx="434.4" cy="104.9" r="5"/>
<text class="tb" x="310" y="22">L2: ‖w‖₂ ≤ 1</text>
<text class="ts" x="96" y="240">nghiệm (1, 0): w₂ = 0 đúng</text>
<text class="ts" x="386" y="240">nghiệm (0.94, 0.35)</text>
</svg>
<figcaption>Hình 2. Cùng một loss bậc hai (các đường đồng mức màu cam, cực tiểu khi không phạt là ŵ = (2, 0.4)) bị ràng buộc trong quả cầu L1 (trái) và quả cầu L2 (phải) bán kính 1. Nghiệm có ràng buộc (màu xanh lá) là nơi các đường đồng mức chạm quả cầu lần đầu. Các góc của hình thoi nhô ra về phía các đường đồng mức, nên nghiệm L1 rơi đúng vào góc (1, 0), với w₂ bằng đúng 0; hình tròn không có góc, nên nghiệm L2 (0.94, 0.35) giữ lại cả hai trọng số.</figcaption>
</figure>

Với $$d$$ trọng số, quả cầu L1 có $$2d$$ góc, tất cả đều nằm trên các trục tọa độ, nơi mọi trọng số trừ một đều bằng 0. Trên các cạnh của nó cũng có nhiều trọng số bằng 0. Các góc và cạnh này nhô ra ngoài, nên các đường đồng mức lớn dần thường chạm vào một trong số chúng trước tiên. Đó là lý do lasso thực hiện **chọn đặc trưng (feature selection)**: nó trả về một mô hình chỉ dùng một phần các đặc trưng. Điều này hữu ích khi có nhiều đặc trưng và bạn tin rằng chỉ ít đặc trưng thực sự quan trọng. Nó cũng có cái giá. Khi hai đặc trưng mang gần như cùng một thông tin, lasso có xu hướng giữ một và bỏ một, và những thay đổi nhỏ trong dữ liệu có thể quyết định giữ cái nào, trong khi ridge sẽ chia đều trọng số. **Elastic net** dùng cả hai khoản phạt, $$\lambda_1 \lVert w \rVert_1 + \lambda_2 \lVert w \rVert_2^2$$: nó vẫn đưa các trọng số về 0, nhưng có xu hướng giữ các đặc trưng giống nhau lại cùng nhau.

## Chọn λ {#choosing-λ}

$$\lambda$$ là một **siêu tham số** (hyperparameter), tức một thiết lập do bạn tự chọn chứ không để huấn luyện tìm ra. Không thể dùng loss huấn luyện để chọn nó, vì khi không có phạt thì loss huấn luyện luôn thấp nhất. Vậy hãy huấn luyện một mô hình cho mỗi $$\lambda$$ ứng viên, rồi giữ lại mô hình có sai số thấp nhất trên dữ liệu validation, tức những ví dụ không dùng để huấn luyện ([[Train, Validation and Test Sets]]). Giá trị tốt nhất có thể là 0.0001 ở bài toán này và 10 ở bài toán khác, nên hãy thử các giá trị tăng dần theo từng bậc mười, ví dụ $$10^{-6}, 10^{-5}, \dots, 10^{2}$$, rồi thử thêm vài giá trị quanh giá trị tốt nhất. Hình 1 cho thấy điều sẽ gặp: khi $$\lambda$$ tăng, sai số trên dữ liệu giữ lại trước hết giảm, vì đường cong thôi dao động, rồi tăng, vì đường cong trở nên quá phẳng, không đi theo làn sóng được nữa.

Cách này cũng dùng được cho các mô hình dự đoán một lớp. Hình 3 cho thấy một mạng nơ-ron nhỏ tách các điểm đỏ khỏi các điểm xanh lá. **Biên quyết định** của nó là đường mà tại đó câu trả lời đổi từ lớp này sang lớp kia. Kích thước của mạng giữ nguyên, chỉ có $$\lambda$$ thay đổi. Với khoản phạt yếu, đường biên vẽ ra những hòn đảo nhỏ quanh từng điểm đơn lẻ, còn với khoản phạt mạnh, nó trơn và bỏ qua các điểm đó. Vậy bạn có thể giới hạn một mô hình mà không cần thu nhỏ nó. Đây thường là cách tốt hơn, vì $$\lambda$$ chỉnh được từng mức nhỏ, còn một mạng quá nhỏ thì không học được quy luật phức tạp ngay cả khi dữ liệu cho phép.

<figure class="nb-fig">
<img src="/assets/img/notebook/regularization-decision-regions-lambda.png" alt="Ba hình con của cùng một tập dữ liệu hai lớp gồm các điểm đỏ và xanh lá, mỗi hình cho thấy các miền quyết định của một mạng nơ-ron có 20 nơ-ron ẩn. Với lambda = 0.001, các miền có những ngón tay mảnh và hòn đảo quanh từng điểm; với lambda = 0.01, biên là một đường cong duy nhất; với lambda = 0.1, biên gần như thẳng." width="640" loading="lazy">
<figcaption>Hình 3. Các miền quyết định của cùng một mạng (một lớp ẩn 20 nơ-ron) huấn luyện trên cùng dữ liệu 2 chiều với khoản phạt L2 có cường độ λ = 0.001, 0.01 và 0.1. Năng lực của mạng không đổi; chỉ có khoản phạt tăng lên, và đường biên chuyển từ chỗ khớp từng điểm riêng lẻ thành một đường cong trơn.
<span class="nb-credit">Nguồn: Andrej Karpathy, <a href="https://cs231n.github.io/neural-networks-1/">CS231n: Neural Networks Part 1</a>, "Setting number of layers and their sizes". MIT.</span></figcaption>
</figure>

Hai lưu ý thực tế. Thứ nhất, hãy chuẩn hóa các đặc trưng: trừ đi trung bình của từng đặc trưng rồi chia cho độ lệch chuẩn của nó. Khoản phạt đối xử với mọi trọng số như nhau, nhưng độ lớn của trọng số lại phụ thuộc vào đơn vị. Chiều dài 2 m là 2000 mm, nên khi tính theo milimét thì trọng số của nó nhỏ hơn 1000 lần, và nó hầu như không bị phạt. Thứ hai, $$\lambda$$ phù hợp phụ thuộc vào số ví dụ $$n$$. Khi loss là một trung bình, như trong công thức đầu tiên của bài này, $$\lambda$$ tốt nhất cho L2 giảm gần như theo $$1/n$$: càng nhiều dữ liệu thì loss trung bình càng đáng tin, và niềm tin có sẵn rằng trọng số nhỏ càng nên được tính nhẹ đi. (Với lasso, khi chỉ có ít đặc trưng hữu ích, nó giảm chậm hơn, gần như theo $$1/\sqrt{n}$$.) Khi loss là một tổng, như trong công thức ridge, giá trị tốt nhất vẫn ở quanh $$\sigma^2/\tau^2$$ của góc nhìn Bayes, vì bản thân tổng đó lớn lên theo mỗi ví dụ mới. Các thư viện dùng cả hai dạng (trong scikit-learn, `Ridge` lấy tổng còn `Lasso` lấy trung bình), nên hãy xem mình đang dùng dạng nào trước khi chép lại một giá trị.

## Chính quy hóa không cần số hạng phạt {#regularization-without-a-penalty-term}

Trong deep learning, tức việc huấn luyện các mạng nơ-ron nhiều tầng, phần lớn việc chính quy hóa đến từ cách bạn huấn luyện chứ không phải từ một số hạng trong loss.

**Weight decay.** Huấn luyện di chuyển các trọng số từng bước nhỏ ngược chiều gradient, và learning rate $$\eta$$ quyết định độ lớn của bước ([[Gradient Descent]]). Một bước như vậy trên $$\hat{R}(w) + \frac{\lambda}{2} \lVert w \rVert^2$$ là

$$
w \leftarrow w - \eta \big(\nabla \hat{R}(w) + \lambda w\big) = (1 - \eta\lambda)\, w - \eta \nabla \hat{R}(w),
$$

nên ở mỗi bước, các trọng số trước hết bị co lại ("suy giảm", decay) theo hệ số $$1 - \eta\lambda$$. Với $$\eta = 0.1$$ và $$\lambda = 0.01$$, hệ số này là 0.999: mỗi bước bớt đi 0.1% của mọi trọng số. Với kiểu bước đơn giản này, phạt L2 và weight decay là một.

Với [[Momentum and Adam|Adam]], một phương pháp huấn luyện thông dụng khác, thì không. Adam chia bước của mỗi trọng số cho độ lớn điển hình của các gradient trước đó của chính trọng số ấy. Số hạng L2 trong loss cộng thêm $$\lambda w$$ vào gradient, nên phần này cũng bị chia, và các trọng số có gradient lớn bị suy giảm ít hơn nhiều so với dự định. **AdamW** tách hai thứ này ra: nó áp dụng phần suy giảm $$-\eta \lambda w$$ trực tiếp, không chia. AdamW, thường với $$\lambda$$ khoảng 0.1, là lựa chọn mặc định phổ biến khi huấn luyện [[Transformer]], loại mạng đứng sau các mô hình ngôn ngữ lớn.

**Early stopping** (dừng sớm). Hãy đo loss validation đều đặn trong lúc huấn luyện, mỗi lần đo thì lưu lại mô hình (một checkpoint), và giữ lại bản có loss thấp nhất. Cách này hoạt động rất giống ridge. Huấn luyện bắt đầu từ các trọng số nhỏ, và những hướng mà dữ liệu hầu như không biến thiên ($$s_j$$ nhỏ) có gradient nhỏ, nên trọng số của chúng tăng lên sau cùng. Dừng sớm sẽ để chúng ở gần 0. Với loss là hàm bậc hai của trọng số, hai cách này xấp xỉ tương đương, với $$\lambda$$ vào khoảng $$1/(\eta t)$$ sau $$t$$ bước: huấn luyện lâu hơn có tác dụng như khoản phạt yếu hơn (Deep Learning book, mục 7.8). Khi đó số bước là một siêu tham số giống như $$\lambda$$.

**Data augmentation** (tăng cường dữ liệu). Huấn luyện trên các bản sao đã biến đổi của ví dụ: với ảnh thì cắt ngẫu nhiên, lật gương, đổi màu hoặc thêm một chút nhiễu. Nhãn giữ nguyên, vì con mèo lật gương vẫn là con mèo. Cách này cho mô hình biết những thay đổi nào không nên ảnh hưởng đến câu trả lời, và mô hình được thấy nhiều ảnh khác nhau hơn hẳn số ảnh đã thu thập. Với các mô hình ảnh, đây thường là cách chính quy hóa hiệu quả nhất. [[Contrastive Learning]], phương pháp học từ ảnh không có nhãn, được xây dựng trên nó.

**Những nguồn khác.** Label smoothing ([[Softmax]]) yêu cầu bộ phân loại dự đoán, chẳng hạn, 0.9 cho lớp đúng thay vì 1. Xác suất bằng đúng 1 đòi hỏi một điểm số lớn vô hạn, nên cách này ngăn các điểm số tăng mãi không dừng. [[Stochastic Gradient Descent]] tính mỗi bước từ một phần nhỏ ngẫu nhiên của dữ liệu, nên các bước có nhiễu. Nhiễu này được cho là dẫn quá trình huấn luyện đến các nghiệm phẳng hơn, nơi những thay đổi nhỏ của trọng số hầu như không làm đổi loss, và các nghiệm đó có thể làm tốt hơn trên dữ liệu mới. Cách bố trí của mạng và [[Initialization and Normalization|các lớp chuẩn hóa]] của nó cũng ảnh hưởng đến việc mạng dễ học những hàm nào. Phương pháp cuối cùng, dropout, cần một mục riêng.

## Dropout {#dropout}

### Quy tắc {#the-rule}

Mạng nơ-ron được ghép từ nhiều **đơn vị (unit)** nhỏ, xếp thành các lớp. Mỗi đơn vị tính ra một con số, gọi là **activation**, rồi chuyển nó cho lớp tiếp theo ([[Neural Networks]]). Trong lúc huấn luyện, activation $$a_i$$ của mỗi đơn vị được nhân với một số ngẫu nhiên $$m_i$$ bằng 0 hoặc 1. Nó bằng 0 với xác suất $$p$$, gọi là **tỉ lệ dropout**, và khi đó đơn vị bị tắt đối với ví dụ này. Nó bằng 1 với xác suất $$1 - p$$, và khi đó activation được giữ nguyên. Ta viết $$m_i \sim \mathrm{Bernoulli}(1 - p)$$, và tất cả các $$m_i$$ gộp lại gọi là **mặt nạ** (mask). Mỗi ví dụ, ở mỗi bước, dùng một mặt nạ ngẫu nhiên mới. Khi dùng mạng đã huấn luyện (lúc kiểm tra), mọi đơn vị đều bật.

<figure class="nb-fig">
<svg viewBox="0 0 560 230" width="560" role="img" aria-label="Cùng một mạng với hai mặt nạ dropout ngẫu nhiên khác nhau: các đơn vị bị gạch chéo và các kết nối của chúng bị loại bỏ">
<line class="cm thin" x1="40" y1="61" x2="115" y2="43"/>
<line class="cm thin" x1="40" y1="61" x2="115" y2="115"/>
<line class="cm thin" x1="40" y1="61" x2="115" y2="187"/>
<line class="cm thin" x1="40" y1="97" x2="115" y2="43"/>
<line class="cm thin" x1="40" y1="97" x2="115" y2="115"/>
<line class="cm thin" x1="40" y1="97" x2="115" y2="187"/>
<line class="cm thin" x1="40" y1="133" x2="115" y2="43"/>
<line class="cm thin" x1="40" y1="133" x2="115" y2="115"/>
<line class="cm thin" x1="40" y1="133" x2="115" y2="187"/>
<line class="cm thin" x1="40" y1="169" x2="115" y2="43"/>
<line class="cm thin" x1="40" y1="169" x2="115" y2="115"/>
<line class="cm thin" x1="40" y1="169" x2="115" y2="187"/>
<line class="cm thin" x1="115" y1="43" x2="190" y2="79"/>
<line class="cm thin" x1="115" y1="43" x2="190" y2="151"/>
<line class="cm thin" x1="115" y1="115" x2="190" y2="79"/>
<line class="cm thin" x1="115" y1="115" x2="190" y2="151"/>
<line class="cm thin" x1="115" y1="187" x2="190" y2="79"/>
<line class="cm thin" x1="115" y1="187" x2="190" y2="151"/>
<line class="cm thin" x1="190" y1="79" x2="265" y2="97"/>
<line class="cm thin" x1="190" y1="79" x2="265" y2="133"/>
<line class="cm thin" x1="190" y1="151" x2="265" y2="97"/>
<line class="cm thin" x1="190" y1="151" x2="265" y2="133"/>
<circle class="f3" cx="40" cy="61" r="10"/>
<circle class="f3" cx="40" cy="97" r="10"/>
<circle class="f3" cx="40" cy="133" r="10"/>
<circle class="f3" cx="40" cy="169" r="10"/>
<circle class="f1" cx="115" cy="43" r="10"/>
<circle class="fb" cx="115" cy="79" r="10"/><circle class="cm dash" cx="115" cy="79" r="10"/>
<path class="c2 thick" d="M109,73 L121,85 M109,85 L121,73"/>
<circle class="f1" cx="115" cy="115" r="10"/>
<circle class="fb" cx="115" cy="151" r="10"/><circle class="cm dash" cx="115" cy="151" r="10"/>
<path class="c2 thick" d="M109,145 L121,157 M109,157 L121,145"/>
<circle class="f1" cx="115" cy="187" r="10"/>
<circle class="fb" cx="190" cy="43" r="10"/><circle class="cm dash" cx="190" cy="43" r="10"/>
<path class="c2 thick" d="M184,37 L196,49 M184,49 L196,37"/>
<circle class="f1" cx="190" cy="79" r="10"/>
<circle class="fb" cx="190" cy="115" r="10"/><circle class="cm dash" cx="190" cy="115" r="10"/>
<path class="c2 thick" d="M184,109 L196,121 M184,121 L196,109"/>
<circle class="f1" cx="190" cy="151" r="10"/>
<circle class="fb" cx="190" cy="187" r="10"/><circle class="cm dash" cx="190" cy="187" r="10"/>
<path class="c2 thick" d="M184,181 L196,193 M184,193 L196,181"/>
<circle class="f3" cx="265" cy="97" r="10"/>
<circle class="f3" cx="265" cy="133" r="10"/>
<text class="tb tc" x="152" y="22">một ví dụ, bước 1: mặt nạ 1</text>
<line class="cm thin" x1="320" y1="61" x2="395" y2="79"/>
<line class="cm thin" x1="320" y1="61" x2="395" y2="151"/>
<line class="cm thin" x1="320" y1="97" x2="395" y2="79"/>
<line class="cm thin" x1="320" y1="97" x2="395" y2="151"/>
<line class="cm thin" x1="320" y1="133" x2="395" y2="79"/>
<line class="cm thin" x1="320" y1="133" x2="395" y2="151"/>
<line class="cm thin" x1="320" y1="169" x2="395" y2="79"/>
<line class="cm thin" x1="320" y1="169" x2="395" y2="151"/>
<line class="cm thin" x1="395" y1="79" x2="470" y2="43"/>
<line class="cm thin" x1="395" y1="79" x2="470" y2="115"/>
<line class="cm thin" x1="395" y1="79" x2="470" y2="151"/>
<line class="cm thin" x1="395" y1="79" x2="470" y2="187"/>
<line class="cm thin" x1="395" y1="151" x2="470" y2="43"/>
<line class="cm thin" x1="395" y1="151" x2="470" y2="115"/>
<line class="cm thin" x1="395" y1="151" x2="470" y2="151"/>
<line class="cm thin" x1="395" y1="151" x2="470" y2="187"/>
<line class="cm thin" x1="470" y1="43" x2="545" y2="97"/>
<line class="cm thin" x1="470" y1="43" x2="545" y2="133"/>
<line class="cm thin" x1="470" y1="115" x2="545" y2="97"/>
<line class="cm thin" x1="470" y1="115" x2="545" y2="133"/>
<line class="cm thin" x1="470" y1="151" x2="545" y2="97"/>
<line class="cm thin" x1="470" y1="151" x2="545" y2="133"/>
<line class="cm thin" x1="470" y1="187" x2="545" y2="97"/>
<line class="cm thin" x1="470" y1="187" x2="545" y2="133"/>
<circle class="f3" cx="320" cy="61" r="10"/>
<circle class="f3" cx="320" cy="97" r="10"/>
<circle class="f3" cx="320" cy="133" r="10"/>
<circle class="f3" cx="320" cy="169" r="10"/>
<circle class="fb" cx="395" cy="43" r="10"/><circle class="cm dash" cx="395" cy="43" r="10"/>
<path class="c2 thick" d="M389,37 L401,49 M389,49 L401,37"/>
<circle class="f1" cx="395" cy="79" r="10"/>
<circle class="fb" cx="395" cy="115" r="10"/><circle class="cm dash" cx="395" cy="115" r="10"/>
<path class="c2 thick" d="M389,109 L401,121 M389,121 L401,109"/>
<circle class="f1" cx="395" cy="151" r="10"/>
<circle class="fb" cx="395" cy="187" r="10"/><circle class="cm dash" cx="395" cy="187" r="10"/>
<path class="c2 thick" d="M389,181 L401,193 M389,193 L401,181"/>
<circle class="f1" cx="470" cy="43" r="10"/>
<circle class="fb" cx="470" cy="79" r="10"/><circle class="cm dash" cx="470" cy="79" r="10"/>
<path class="c2 thick" d="M464,73 L476,85 M464,85 L476,73"/>
<circle class="f1" cx="470" cy="115" r="10"/>
<circle class="f1" cx="470" cy="151" r="10"/>
<circle class="f1" cx="470" cy="187" r="10"/>
<circle class="f3" cx="545" cy="97" r="10"/>
<circle class="f3" cx="545" cy="133" r="10"/>
<text class="tb tc" x="432" y="22">vẫn ví dụ đó, bước 2: mặt nạ 2</text>
<text class="ts tc" x="280" y="220">mỗi đơn vị ẩn bị bỏ với xác suất p = 0.5; mỗi bước một mặt nạ mới</text>
</svg>
<figcaption>Hình 4. Cùng một mạng với hai mặt nạ dropout ngẫu nhiên, cho một ví dụ huấn luyện ở hai bước. Các đơn vị bị bỏ (gạch chéo) cùng mọi kết nối của chúng biến mất đối với ví dụ đó, nên mỗi mặt nạ huấn luyện một mạng con "tỉa thưa" khác nhau, dùng chung trọng số với tất cả các mạng con còn lại.</figcaption>
</figure>

### Inverted dropout giữ nguyên kỳ vọng {#inverted-dropout-keeps-the-expectation}

Nếu lúc huấn luyện mỗi đơn vị chỉ có mặt trong một tỉ lệ $$1 - p$$ thời gian, thì lớp tiếp theo nhận đầu vào trung bình nhỏ hơn khi huấn luyện so với khi kiểm tra. **Inverted dropout**, phiên bản có sẵn trong các thư viện phần mềm thông dụng như PyTorch, sửa điều này ngay trong lúc huấn luyện bằng cách chia các activation được giữ lại cho $$1 - p$$:

$$
\tilde a_i = \frac{m_i}{1 - p}\, a_i .
$$

[[Expectation|Kỳ vọng]] của nó theo mặt nạ, dùng $$\mathbb{E}[m_i] = 1 - p$$:

$$
\mathbb{E}[\tilde a_i] = \frac{\mathbb{E}[m_i]}{1 - p}\, a_i = \frac{1 - p}{1 - p}\, a_i = a_i .
$$

Vậy activation kỳ vọng lúc huấn luyện bằng activation lúc kiểm tra, và khi dùng mạng không cần hiệu chỉnh gì: chỉ cần tắt dropout (trong PyTorch là `model.eval()`) rồi chạy mạng như bình thường. Nếu quên tắt, các đơn vị vẫn bị bỏ ngẫu nhiên, nên cùng một đầu vào mỗi lần cho một câu trả lời khác và accuracy giảm.

**Tính tay.** Lấy một lớp bốn đơn vị có activation $$a = (2, 4, 6, 8)$$ và $$p = 0.5$$, nên các activation được giữ lại nhân với $$1 / 0.5 = 2$$. Nếu mặt nạ là $$(1, 0, 1, 0)$$ thì lớp tiếp theo nhận được $$\tilde a = (2 \cdot 2,\ 0,\ 2 \cdot 6,\ 0) = (4, 0, 12, 0)$$. Trên tất cả $$2^4 = 16$$ mặt nạ đồng khả năng, mỗi phần tử bằng $$2 a_i$$ ở một nửa số mặt nạ và bằng $$0$$ ở nửa còn lại, nên trung bình của nó là $$a_i$$: lại được $$(2, 4, 6, 8)$$. Chỉ có trung bình là không đổi; từng giá trị thì dao động. Phương sai của một biến Bernoulli bằng 1 với xác suất $$1 - p$$ là $$p(1 - p)$$, nên phương sai của mỗi phần tử là

$$
\operatorname{Var}[\tilde a_i] = a_i^2\, \frac{\operatorname{Var}[m_i]}{(1 - p)^2} = a_i^2\, \frac{p(1-p)}{(1-p)^2} = a_i^2\, \frac{p}{1 - p},
$$

tức bằng $$a_i^2$$ khi $$p = 0.5$$: độ lệch chuẩn lớn ngang chính activation.

### Vì sao dropout có tác dụng chính quy hóa {#why-dropout-regularizes}

**Một ensemble các mạng đã tỉa thưa.** Ensemble là một nhóm mô hình mà ta lấy trung bình các dự đoán. Một mạng có $$n$$ đơn vị có thể bị bỏ thì có $$2^n$$ mạng con, mỗi mạng ứng với một mặt nạ, vì mỗi đơn vị hoặc bật hoặc tắt. Tất cả dùng chung trọng số, và mỗi ví dụ huấn luyện sẽ huấn luyện một mạng con trong số đó. Khi kiểm tra, mạng đầy đủ cho ra xấp xỉ dự đoán trung bình của cả $$2^n$$ mạng con. Với một lớp tuyến tính duy nhất thì điều này chính xác; khi có các hàm phi tuyến theo sau thì nó là xấp xỉ. Lấy trung bình nhiều mô hình làm giảm phương sai ([[Overfitting and Generalization]]), và dropout có được điều này mà chỉ phải huấn luyện một mạng.

**Không có co-adaptation (đồng thích nghi).** Đồng thích nghi nghĩa là các đơn vị chỉ hoạt động được khi đi cùng nhau, chẳng hạn một đơn vị chuyên sửa lỗi cho đúng một đơn vị khác. Với dropout, đơn vị kia thường xuyên vắng mặt, nên mỗi đơn vị phải tự tính ra một điều hữu ích. Khi đó nhiều đơn vị có xu hướng học những điều giống nhau, và mạng không phụ thuộc vào riêng đơn vị nào.

**Với mô hình tuyến tính, dropout là một khoản phạt L2.** Bỏ ngẫu nhiên các đầu vào làm dự đoán dao động. Bỏ một đầu vào có trọng số 5 làm dự đoán thay đổi gấp năm lần so với bỏ chính đầu vào đó khi trọng số là 1, nên trọng số lớn cho dự đoán nhiễu và sai số trung bình lớn hơn. Vì vậy, huấn luyện để giảm sai số trung bình cũng giữ cho trọng số nhỏ, giống như ridge.

<details class="nb-more" markdown="1">
<summary markdown="span">Phép tính cho linear regression</summary>

Lấy linear regression với dropout trên đầu vào: dự đoán là $$\hat y = \sum_j w_j x_j \tilde m_j$$ với $$\tilde m_j = m_j / (1 - p)$$, nên $$\mathbb{E}[\tilde m_j] = 1$$ và $$\operatorname{Var}[\tilde m_j] = p / (1 - p)$$. Sai số bình phương kỳ vọng của một ví dụ tách thành bình phương độ chệch và phương sai (như trong [[Expectation and Variance]]):

$$
\mathbb{E}\big[(y - \hat y)^2\big] = \big(y - \mathbb{E}[\hat y]\big)^2 + \operatorname{Var}[\hat y]
$$

$$
= \Big(y - \sum_j w_j x_j\Big)^2 + \sum_j w_j^2 x_j^2\, \frac{p}{1 - p},
$$

với các mặt nạ độc lập nên các phương sai cộng lại được. Cộng trên toàn bộ dữ liệu, dropout cực tiểu hóa loss bình phương thông thường cộng với $$\frac{p}{1 - p} \sum_j w_j^2 \sum_i x_{ij}^2$$: một khoản phạt ridge trong đó mỗi trọng số bị phạt tỉ lệ với độ lớn của đặc trưng tương ứng. Khi $$p = 0.5$$, hệ số $$p/(1-p)$$ bằng 1; khi $$p = 0.1$$, nó bằng 0.11.

</details>

### Dropout trong thực tế {#dropout-in-practice}

- **Đặt ở đâu.** Trong các mạng đơn giản mà mỗi đơn vị nối với mọi đơn vị của lớp tiếp theo (MLP), dropout được đặt sau các lớp ẩn, tức các lớp nằm giữa đầu vào và đầu ra, với $$p$$ khoảng 0.1 đến 0.5 (0.5 là giá trị mặc định ban đầu cho các lớp lớn). Hiếm khi đặt ở đầu vào, và nếu có thì với $$p$$ nhỏ. Các mạng cho ảnh ([[CNN]]) ít dùng dropout hơn, vì data augmentation và [[Initialization and Normalization|batch normalization]], phép co giãn lại các activation theo từng nhóm ví dụ nhỏ, đã chính quy hóa chúng rồi.
- **Trong [[Transformer]].** Mạng này, dùng cho văn bản, là một chồng các khối, mỗi khối gồm những bước nhỏ hơn gọi là lớp con. Bản gốc dùng $$p = 0.1$$ trên đầu ra của mọi lớp con và trên các [[Embeddings|embedding]], tức các vector biểu diễn từ đầu vào. Các bản cài đặt thường áp dụng thêm cho trọng số [[Attention]], tức những con số cho biết mỗi từ nhìn vào từng từ khác nhiều đến đâu.
- **Trong các mô hình ngôn ngữ lớn.** Nhiều mô hình loại này được huấn luyện hoàn toàn không dùng dropout. Lần huấn luyện đầu tiên, rất dài (pretraining), dùng nhiều văn bản đến mức mô hình chỉ thấy mỗi đoạn khoảng một lần. Nó khó mà học thuộc những gì không gặp lại, nên gần như không có overfitting để ngăn, và dropout chỉ làm chậm việc học. Dropout được dùng trở lại khi một mô hình như vậy được huấn luyện tiếp trên một tập dữ liệu nhỏ cho một nhiệm vụ riêng (fine-tuning), nơi cùng những ví dụ ấy được thấy nhiều lần.
- **Độ bất định.** Giữ dropout bật khi kiểm tra và cho cùng một đầu vào đi qua mạng nhiều lần. Mỗi lần dùng một mặt nạ khác, nên các dự đoán khác nhau. Cách này gọi là "Monte Carlo dropout". Nếu chúng khác nhau nhiều thì mạng kém chắc chắn hơn, nên độ phân tán của chúng đôi khi được dùng như một ước lượng thô về độ bất định.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Trong bài toán một chiều với $$\lambda = 0.5$$, các giá trị khi chưa phạt là $$z = 2, -0.3, -1$$. Quy tắc L1 và quy tắc L2 $$w = z/(1 + \lambda)$$ cho ra những trọng số nào?</summary>

L1 (soft-thresholding) trừ 0.5 khỏi độ lớn của $$z$$, dừng lại ở 0 và giữ nguyên dấu. Các độ lớn $$2, 0.3, 1$$ thành $$1.5, 0, 0.5$$, nên các trọng số là $$1.5, 0, -0.5$$. L2 chia mỗi giá trị cho $$1 + 0.5 = 1.5$$: $$1.33, -0.2, -0.67$$. Chỉ L1 đưa trọng số có $$z$$ nhỏ nhất về đúng 0.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Khi hai đặc trưng gần như là bản sao của nhau, bình phương tối thiểu cho các trọng số rất lớn và trái dấu. Vì sao ridge regression lại cho trọng số ổn định?</summary>

Theo mỗi hướng riêng của $$X^\top X$$, ridge nhân hệ số bình phương tối thiểu với $$s_j/(s_j + \lambda)$$. Hiệu giữa hai bản sao gần giống nhau là một hướng có $$s_j$$ rất nhỏ, nơi bình phương tối thiểu chia nhiễu cho một số gần bằng 0; ridge co hướng đó gần về 0 và để hướng chung, vốn được dữ liệu xác định rõ, gần như nguyên vẹn (xem [Ridge làm gì, theo từng hướng](#what-ridge-does-direction-by-direction)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một người chọn $$\lambda$$ bằng cách thử một lưới giá trị và giữ giá trị cho loss huấn luyện thấp nhất. Họ sẽ nhận được gì?</summary>

Luôn là $$\lambda$$ nhỏ nhất trong lưới. $$\lambda$$ lớn hơn làm mô hình bớt quan tâm đến việc khớp dữ liệu huấn luyện, nên loss huấn luyện chỉ có thể giữ nguyên hoặc tệ đi khi $$\lambda$$ tăng. $$\lambda$$ phải được chọn trên dữ liệu validation, thứ không dùng để huấn luyện.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mạng dùng inverted dropout với $$p = 0.2$$. Khi kiểm tra có cần nhân các activation với 0.8 không?</summary>

Không. Lúc huấn luyện, các unit được giữ lại đã được chia cho $$1 - p = 0.8$$ (một activation bằng 4 thành 5 khi được giữ), nên activation kỳ vọng lúc huấn luyện bằng đúng activation gốc. Khi kiểm tra chỉ cần tắt dropout (`model.eval()` trong PyTorch); nhân thêm lần nữa sẽ làm mọi activation nhỏ đi (xem [Inverted dropout giữ nguyên kỳ vọng](#inverted-dropout-keeps-the-expectation)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn huấn luyện một Transformer bằng Adam và cộng $$\tfrac{\lambda}{2}\lVert w \rVert^2$$ vào loss. Vì sao cách này không giống weight decay, và người ta thường sửa thế nào?</summary>

Gradient L2 $$\lambda w$$ đi qua phép co giãn theo từng tham số của Adam, nên các trọng số có gradient lớn bị decay ít hơn nhiều so với dự định. AdamW áp dụng phần suy giảm $$-\eta\lambda w$$ (với $$\eta$$ là learning rate) trực tiếp lên các trọng số, không qua phép co giãn đó. Đây là lựa chọn mặc định phổ biến cho Transformer.

</details>

## Tìm hiểu thêm {#learn-more}

- [An Introduction to Statistical Learning](https://www.statlearning.com/), chương 6 "Linear Model Selection and Regularization" (ridge và lasso).
- [Deep Learning book](https://www.deeplearningbook.org/), chương 7 "Regularization for Deep Learning" (mục 7.12 về dropout và góc nhìn ensemble).
- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): chương về chính quy hóa và chọn mô hình.
- [CS231n course notes](https://cs231n.github.io/): "Neural Networks Part 2", mục chính quy hóa về (inverted) dropout.
- [Dive into Deep Learning](https://d2l.ai/): chương Multilayer Perceptrons, mục về dropout, có kèm code.
