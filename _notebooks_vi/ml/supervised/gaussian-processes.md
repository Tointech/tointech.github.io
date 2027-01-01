---
title: Gaussian Processes
subtitle: "Quá trình Gauss"
updated: 2027-01-01
order: 7
tags: [supervised, regression, bayesian]
aliases: [GP, Gaussian Process, Gaussian Process Regression, Kriging]
---

> **Vì sao quan trọng?** Hầu hết mô hình chỉ cho một câu trả lời. Một Gaussian process cho cả một phân phối các hàm phù hợp với dữ liệu, nên mỗi dự đoán đi kèm một thanh sai số, và thanh này rộng ra ở những chỗ thiếu dữ liệu. Nó chỉ cần một khái niệm về độ tương đồng giữa các đầu vào (một kernel), hoạt động tốt với vài chục điểm, và tự khớp các siêu tham số của mình từ dữ liệu. Vì thế nó là mô hình tiêu chuẩn đứng sau Bayesian optimization cho các thí nghiệm tốn kém, kể cả việc tinh chỉnh mạng nơ-ron.

**Cần biết trước:** [[Gaussian Distribution]] · [[Bayes' Theorem]] · [[Linear Regression]] · [[Support Vector Machines]] · [[Matrices]]<br>**Đọc tiếp:** [[Hyperparameter Tuning]] · [[Calibration and Uncertainty]] · [[Active Learning]]
{: .nb-path}

## Một phân phối trên các hàm {#a-distribution-over-functions}

[[Linear Regression]] chọn một họ hàm, $$f(x) = w^\top x$$, rồi ước lượng tham số của nó. Một phiên bản Bayes sẽ đặt một phân phối tiên nghiệm (prior) lên $$w$$, từ đó sinh ra một phân phối trên các đường thẳng. Gaussian process bỏ qua tham số và đặt phân phối trực tiếp lên các hàm.

Làm sao một phân phối xác suất có thể sống trên các hàm, vốn có vô số giá trị? Bằng cách mỗi lần chỉ mô tả các giá trị tại một vài đầu vào.

Bắt đầu với hai đầu vào, $$x = 0$$ và $$x = 1$$. Trước khi thấy dữ liệu, ta không biết $$f(0)$$ hay $$f(1)$$, nên coi chúng là hai số ngẫu nhiên, mỗi số có trung bình 0 và phương sai 1. Nếu ta tin rằng hàm trơn, hai số này phải gần giống nhau, nên ta cho chúng một hiệp phương sai dương, chẳng hạn 0.6. Cùng nhau, chúng tuân theo một phân phối Gauss hai biến. Nếu giờ ta biết $$f(0)$$ cao, ta cũng kỳ vọng $$f(1)$$ khá cao.

Gaussian process làm như vậy với số đầu vào bất kỳ. Phát biểu chính xác, một **Gaussian process** (GP, quá trình Gauss) là một tập các biến ngẫu nhiên $$f(x)$$, mỗi biến cho một đầu vào $$x$$, sao cho mọi tập con hữu hạn của chúng đều có phân phối Gauss đồng thời:

$$
\big(f(x_1), \dots, f(x_n)\big) \sim \mathcal{N}(\mathbf{m}, K), \qquad m_i = m(x_i), \qquad K_{ij} = k(x_i, x_j) .
$$

Ta viết $$f \sim \mathcal{GP}(m, k)$$. Hai hàm xác định nó:

- **Hàm trung bình** $$m(x)$$ là giá trị kỳ vọng tại $$x$$, thường lấy bằng 0 sau khi đã trừ trung bình của các giá trị đích.
- **Hàm hiệp phương sai** hay **kernel** $$k(x, x')$$ là hiệp phương sai giữa $$f(x)$$ và $$f(x')$$. Trong ví dụ trên, $$k(0, 1) = 0.6$$.

Hãy hình dung $$f$$ là một vector Gauss với một tọa độ cho mỗi đầu vào có thể có. Ta không bao giờ xử lý nó toàn bộ, chỉ xử lý các tọa độ tại những đầu vào ta quan tâm, nên mọi phép tính đều là phép tính với một phân phối Gauss nhiều chiều thông thường ([[Gaussian Distribution#The multivariate Gaussian|phân phối Gauss nhiều chiều]]).

## Kernel như một độ tương đồng {#kernels-as-similarity}

Kernel cho biết việc biết $$f$$ tại một đầu vào nói lên bao nhiêu về $$f$$ tại một đầu vào khác. Nếu các đầu vào gần nhau có đầu ra tương quan mạnh, hàm không thể nhảy vọt giữa chúng: nó trơn. Lựa chọn phổ biến nhất là kernel **RBF** (squared exponential),

$$
k(x, x') = \sigma_f^2 \exp\!\Big(-\frac{\lVert x - x' \rVert^2}{2 \ell^2}\Big) ,
$$

với hai siêu tham số.

- **Độ dài đặc trưng** (length-scale) $$\ell$$ quy định hai đầu vào phải cách nhau bao xa thì đầu ra của chúng mới hết liên quan. Hệ số tương quan $$k(x, x')/\sigma_f^2$$ bằng $$e^{-1/2} = 0.61$$ ở khoảng cách $$\ell$$, $$e^{-2} = 0.14$$ ở $$2\ell$$, và $$e^{-4.5} = 0.011$$ ở $$3\ell$$. $$\ell$$ nhỏ: hàm uốn lượn nhiều; $$\ell$$ lớn: hàm biến đổi chậm.
- **Phương sai tín hiệu** (signal variance) $$\sigma_f^2 = k(x, x)$$ là phương sai của $$f(x)$$ tại một đầu vào bất kỳ: độ lớn điển hình theo chiều dọc của hàm, khoảng $$\pm 2\sigma_f$$ quanh trung bình.

Đây chính là kernel Gauss mà [[Support Vector Machines]] dùng, với $$\gamma = 1/(2\ell^2)$$, và cùng một quy tắc quyết định hàm nào là kernel hợp lệ: mọi ma trận $$[k(x_i, x_j)]_{ij}$$ phải đối xứng nửa xác định dương, vì nó là một ma trận hiệp phương sai. Các kernel khác mã hóa các niềm tin khác: họ Matérn cho các hàm gồ ghề hơn, kernel tuần hoàn cho các hàm lặp lại, kernel tuyến tính $$k(x, x') = x^\top x'$$ cho các đường thẳng (và biến hồi quy GP thành hồi quy tuyến tính Bayes). Tổng và tích của các kernel cũng là kernel, nên các niềm tin kết hợp được với nhau: "một xu hướng trơn cộng một chu kỳ hằng năm" là một kernel RBF cộng một kernel tuần hoàn.

## Prior trên các hàm {#the-prior-over-functions}

Để thấy một GP tin vào điều gì trước khi có dữ liệu, hãy rút các hàm ngẫu nhiên từ nó. Máy tính dễ dàng rút các số Gauss độc lập, nhưng các giá trị của một hàm trơn phải tương quan với nhau. Vì vậy ta rút các số độc lập rồi trộn chúng lại.

Với hai đầu vào 0 và 1, $$\ell = 1$$ và $$\sigma_f = 1$$, hiệp phương sai là $$k(0, 1) = 0.607$$. Rút $$z_1, z_2 \sim \mathcal{N}(0, 1)$$ độc lập và đặt

$$
f(0) = z_1, \qquad f(1) = 0.607\, z_1 + 0.795\, z_2 .
$$

Cả hai giá trị đều có phương sai 1 (với giá trị thứ hai, $$0.607^2 + 0.795^2 = 1$$), và vì cùng chứa $$z_1$$ nên hiệp phương sai của chúng là 0.607, đúng như yêu cầu.

Để có cả một đường cong, hãy làm tương tự trên một lưới đầu vào:

1. Chọn một lưới $$x_1, \dots, x_m$$ và dựng ma trận $$K$$ cỡ $$m \times m$$ gồm các giá trị kernel.
2. Phân tích $$K = L L^\top$$ bằng phân tích Cholesky, trong đó $$L$$ là ma trận tam giác dưới. Các hàng của nó là các trọng số trộn; với hai đầu vào ở trên, chúng là $$(1, 0)$$ và $$(0.607, 0.795)$$. Trước đó, cộng thêm một lượng "jitter" rất nhỏ như $$10^{-8} I$$ vào $$K$$ để ổn định số học.
3. Rút $$z \sim \mathcal{N}(0, I)$$ và đặt $$f = L z$$. Khi đó hiệp phương sai của $$f$$ là $$L L^\top = K$$.

Nối $$m$$ giá trị lại, ta được một đường cong. Hình 1a cho thấy năm lần rút như vậy với $$\ell = 1$$ và $$\sigma_f = 1$$: các đường cong trơn, cứ khoảng vài đơn vị lại đổi hướng và phần lớn nằm trong khoảng $$\pm 2$$. Mỗi đường là một hàm mà mô hình xem là hợp lý trước khi thấy dữ liệu.

<figure class="nb-fig">
<img src="/assets/img/notebook/gaussian-processes-prior-posterior.png" alt="Ba khung với x từ −5 đến 5. a: năm đường cong ngẫu nhiên trơn, phần lớn nằm trong một dải xám từ −2 đến 2. b: hai điểm dữ liệu đen tại (0, 1) và (2, −1); một đường trung bình xanh đi qua cả hai và trở về 0 ở xa; một dải xanh nhạt thu hẹp về độ rộng bằng 0 tại dữ liệu và mở rộng đến ±2 ở xa chúng; một thanh sai số màu cam tại x = 1 trải từ khoảng −1.19 đến 1.19 quanh 0; ba đường mẫu màu xám đều đi qua hai điểm. c: mười hai điểm đen có nhiễu giữa x = −4.5 và 2, một đường thật nét đứt và một đường trung bình xanh bám sát nó ở chỗ có dữ liệu; sau x = 2 đường trung bình trôi về 0 và dải mở rộng, trong khi đường nét đứt hạ xuống khoảng −1.4." loading="lazy">
<figcaption>Hình 1. Hồi quy Gaussian process, trước và sau khi thấy dữ liệu. (a) Năm hàm rút từ prior; dải xám là ± 2 độ lệch chuẩn. (b) Sau hai quan sát chính xác: mọi đường đều đi qua cả hai điểm, dải xanh nhạt khép lại tại dữ liệu và mở ra khi đi xa. Thanh màu cam là dự đoán tại x = 1 được tính tay bên dưới. (c) Mười hai quan sát có nhiễu của đường nét đứt: dải hẹp ở giữa dữ liệu và rộng sau x = 2, nơi mô hình đoán sai nhưng có nói rằng nó không chắc. <a href="#figure-1-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: mô phỏng có seed. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Posterior sau khi thấy dữ liệu {#the-posterior-after-seeing-data}

**Trước hết, một quan sát.** Giả sử ta quan sát $$y_1 = f(x_1)$$, không có nhiễu, và muốn dự đoán $$f$$ tại một đầu vào test $$x_*$$. Hai giá trị này có phân phối Gauss đồng thời, nên công thức hai biến trong [[Gaussian Distribution]] cho trung bình và phương sai của $$f(x_*)$$ khi đã biết $$y_1$$:

$$
\mu(x_*) = \frac{k(x_1, x_*)}{k(x_1, x_1)}\, y_1, \qquad \sigma^2(x_*) = k(x_*, x_*) - \frac{k(x_1, x_*)^2}{k(x_1, x_1)} .
$$

Dự đoán là một phần của giá trị quan sát được, và phương sai giảm đi đúng phần mà quan sát đó giải thích được. Với $$k(x_1, x_1) = k(x_*, x_*) = 1$$, $$k(x_1, x_*) = 0.607$$ và $$y_1 = 1$$, dự đoán là 0.607 và phương sai giảm từ 1 xuống $$1 - 0.607^2 = 0.632$$. Nếu $$x_*$$ ở xa $$x_1$$, hiệp phương sai gần bằng 0, và ta trở về với prior.

**Nhiều quan sát.** Trường hợp tổng quát là cùng phép tính đó, nhưng với ma trận. Quan sát hàm tại các đầu vào huấn luyện $$X = (x_1, \dots, x_n)$$, vẫn không có nhiễu, $$y_i = f(x_i)$$, và dự đoán tại các đầu vào test $$X_*$$. Cần ba khối giá trị kernel: $$K$$ giữa các đầu vào huấn luyện, $$K_*$$ giữa đầu vào huấn luyện và đầu vào test, và $$K_{**}$$ giữa các đầu vào test. Theo định nghĩa của GP, các giá trị huấn luyện và các giá trị test có phân phối Gauss đồng thời:

$$
\begin{pmatrix} \mathbf{y} \\ \mathbf{f}_* \end{pmatrix} \sim \mathcal{N}\!\left( \mathbf{0},\ \begin{pmatrix} K & K_* \\ K_*^\top & K_{**} \end{pmatrix} \right), \qquad K = k(X, X),\quad K_* = k(X, X_*),\quad K_{**} = k(X_*, X_*) .
$$

Điều kiện hóa một phân phối Gauss đồng thời theo một số tọa độ của nó lại cho một phân phối Gauss. Các công thức là phiên bản ma trận của hai công thức ở trên, với $$K^{-1}$$ thay cho phép chia:

$$
\mathbf{f}_* \mid \mathbf{y} \sim \mathcal{N}(\boldsymbol\mu_*, \Sigma_*), \qquad \boldsymbol\mu_* = K_*^\top K^{-1} \mathbf{y}, \qquad \Sigma_* = K_{**} - K_*^\top K^{-1} K_* .
$$

Đây là [[Bayes' Theorem]] đang làm việc: prior trên các hàm nhân với likelihood của dữ liệu cho posterior trên các hàm, và vì mọi thứ đều là Gauss nên kết quả có dạng đóng, không cần lấy mẫu hay tối ưu. Hãy đọc riêng từng công thức.

**Trung bình** tại một đầu vào test $$x_*$$ có thể viết theo hai cách. Viết là $$\mu(x_*) = \sum_i w_i(x_*)\, y_i$$ với trọng số $$w(x_*) = K^{-1} k(X, x_*)$$, nó là một tổ hợp có trọng số của các giá trị đích huấn luyện, giống [[k-Nearest Neighbors|k láng giềng gần nhất]] nhưng với trọng số tính từ kernel và đã điều chỉnh theo mức tương quan giữa các điểm huấn luyện với nhau. Viết là $$\mu(x_*) = \sum_i \alpha_i\, k(x_i, x_*)$$ với $$\alpha = K^{-1} \mathbf{y}$$, nó là tổng của các "bướu" kernel đặt tại các điểm huấn luyện: cùng dạng với hàm quyết định của một kernel SVM, chỉ khác là mọi điểm huấn luyện đều đóng góp.

**Hiệp phương sai** là hiệp phương sai prior trừ đi phần mà dữ liệu giải thích được. Nó hoàn toàn không phụ thuộc vào các giá trị đích $$\mathbf{y}$$, chỉ phụ thuộc vào vị trí của các đầu vào huấn luyện. Gần một điểm huấn luyện, phương sai co lại; xa tất cả các điểm, $$K_*$$ gần 0 và phương sai trở về giá trị $$\sigma_f^2$$ của prior. Mô hình biết nó đã thấy dữ liệu ở đâu.

### Tính tay với một và hai điểm {#one-and-two-points-by-hand}

Dùng $$\ell = 1$$, $$\sigma_f = 1$$, tức $$k(x, x') = e^{-(x - x')^2/2}$$, và dữ liệu không nhiễu.

**Một điểm,** $$(x_1, y_1) = (0, 1)$$. Khi đó $$K = 1$$. Tại $$x_* = 1$$, $$k(0, 1) = e^{-1/2} = 0.607$$, nên

$$
\mu(1) = 0.607 \cdot 1 = 0.607, \qquad \sigma^2(1) = 1 - 0.607^2 = 0.632, \qquad \sigma(1) = 0.795 .
$$

Tại $$x_* = 3$$, $$k(0, 3) = e^{-4.5} = 0.011$$: trung bình là 0.011 và phương sai 0.9999. Ở cách ba lần độ dài đặc trưng, điểm dữ liệu gần như không nói gì và dự đoán chính là prior.

**Hai điểm,** thêm $$(x_2, y_2) = (2, -1)$$. Bây giờ $$k(0, 2) = e^{-2} = 0.135$$ và

$$
K = \begin{pmatrix} 1 & 0.135 \\ 0.135 & 1 \end{pmatrix}, \qquad \alpha = K^{-1} \mathbf{y} = \frac{1}{1 - 0.135} \begin{pmatrix} 1 \\ -1 \end{pmatrix} = \begin{pmatrix} 1.157 \\ -1.157 \end{pmatrix}
$$

(kiểm tra: $$K (1, -1)^\top = (0.865, -0.865)^\top$$, và $$0.865 \cdot 1.157 = 1$$, nên $$K \alpha = \mathbf{y}$$). Tại $$x_* = 1$$, chính giữa hai điểm, $$k_* = (0.607, 0.607)$$:

$$
\mu(1) = 0.607 \cdot 1.157 - 0.607 \cdot 1.157 = 0, \qquad \sigma^2(1) = 1 - k_*^\top K^{-1} k_* = 1 - \frac{2 \cdot 0.607^2}{1 + 0.135} = 1 - 0.648 = 0.352 .
$$

Trung bình bằng 0 do đối xứng, và độ lệch chuẩn giảm từ 0.795 xuống 0.593 vì giờ đã có bằng chứng ở cả hai phía. Đó là thanh màu cam trong Hình 1b. Tại $$x_* = 0.5$$, $$k_* = (e^{-0.125}, e^{-1.125}) = (0.882, 0.325)$$, nên $$\mu(0.5) = 1.157\,(0.882 - 0.325) = 0.645$$ và phương sai chỉ còn 0.178: càng gần một điểm đã biết, càng tự tin.

## Quan sát có nhiễu {#noisy-observations}

Giá trị đích thực tế có nhiễu: $$y_i = f(x_i) + \varepsilon_i$$ với $$\varepsilon_i \sim \mathcal{N}(0, \sigma_n^2)$$ độc lập. Nhiễu cộng vào hiệp phương sai giữa các quan sát nhưng không cộng vào hiệp phương sai của chúng với $$f_*$$, nên thay đổi duy nhất là $$K \to K + \sigma_n^2 I$$:

$$
\boldsymbol\mu_* = K_*^\top (K + \sigma_n^2 I)^{-1} \mathbf{y}, \qquad \Sigma_* = K_{**} - K_*^\top (K + \sigma_n^2 I)^{-1} K_* .
$$

Với điểm duy nhất $$(0, 1)$$ và $$\sigma_n^2 = 0.1$$, trung bình tại $$x = 0$$ là $$1/1.1 = 0.909$$, không phải 1: mô hình không còn tin tuyệt đối vào quan sát. Phương sai của $$f(0)$$ là $$1 - 1/1.1 = 0.091$$, nhỏ nhưng khác 0. Để dự đoán một *quan sát* có nhiễu mới $$y_*$$ thay vì $$f(x_*)$$, hãy cộng $$\sigma_n^2$$ vào phương sai.

Trung bình posterior khi có nhiễu chính là **kernel ridge regression** với hệ số phạt $$\lambda = \sigma_n^2$$: nhiễu trong GP đóng vai trò của [[Regularization|chính quy hóa]] trong cách nhìn ước lượng điểm. Thứ GP thêm vào là phương sai, cùng một cách có cơ sở để chọn $$\sigma_n$$ và các siêu tham số của kernel.

## Siêu tham số từ marginal likelihood {#hyperparameters-from-the-marginal-likelihood}

Độ dài đặc trưng ảnh hưởng rất lớn (Hình 2a, b). Nên chọn nó thế nào? Cross-validation dùng được, nhưng GP có một cách rẻ hơn: xác suất của các giá trị đích quan sát được dưới mô hình, sau khi đã lấy tích phân bỏ đi chính hàm số. Vì $$\mathbf{y} \sim \mathcal{N}(0, K_y)$$ với $$K_y = K + \sigma_n^2 I$$, **log marginal likelihood** (log của likelihood biên) là

$$
\log p(\mathbf{y} \mid X, \theta) = -\tfrac12\, \mathbf{y}^\top K_y^{-1} \mathbf{y} \;-\; \tfrac12 \log \det K_y \;-\; \tfrac{n}{2} \log 2\pi ,
$$

với các siêu tham số $$\theta = (\ell, \sigma_f, \sigma_n)$$. Số hạng thứ nhất thưởng cho việc khớp dữ liệu. Số hạng thứ hai phạt một mô hình cho phép quá nhiều khả năng.

Để thấy hai số hạng cạnh tranh với nhau, lấy một quan sát duy nhất $$y = 1$$. Khi đó $$K_y$$ chỉ là một con số, tức phương sai $$v$$ mà mô hình gán cho $$y$$:

| Phương sai $$v$$ | Số hạng thứ nhất, $$-\tfrac12 y^2 / v$$ | Số hạng thứ hai, $$-\tfrac12 \log v$$ | Mật độ xác suất của $$y = 1$$ |
| --- | --- | --- | --- |
| 0.1 | −5 | 1.15 | 0.009 |
| 1 | −0.5 | 0 | 0.242 |
| 100 | −0.005 | −2.30 | 0.040 |

Với $$v = 0.1$$, mô hình chờ đợi các giá trị gần 0, và 1 là một bất ngờ. Với $$v = 100$$, gần như giá trị nào cũng chấp nhận được, nên mô hình dành ít xác suất cho từng giá trị, kể cả 1. Mô hình ở giữa là tốt nhất.

Khi có nhiều quan sát, định thức của $$K_y$$ đóng vai trò của $$v$$. Một mô hình linh hoạt ($$\ell$$ ngắn, $$\sigma_f$$ lớn) có định thức lớn: nó rải xác suất ra trên rất nhiều tập dữ liệu có thể có, nên dành ít xác suất hơn cho bất kỳ tập cụ thể nào. Vì vậy, cực đại hóa tổng này ưu tiên mô hình đơn giản nhất mà vẫn giải thích được dữ liệu, một nguyên tắc có tên là dao cạo Occam.

Phương pháp này gọi là **ước lượng hợp lý cực đại loại II** (type-II maximum likelihood, hay empirical Bayes): [[Maximum Likelihood and MAP Estimation|maximum likelihood]] áp dụng cho các siêu tham số, sau khi bản thân hàm đã được lấy tích phân bỏ đi. Trong thực tế nó được cực đại hóa bằng một optimizer dựa trên gradient, khởi đầu từ vài điểm khác nhau, vì hàm này có thể có nhiều cực đại cục bộ.

<figure class="nb-fig">
<img src="/assets/img/notebook/gaussian-processes-length-scale.png" alt="Ba khung. a: mười hai điểm có nhiễu với ℓ = 0.3; đường trung bình màu cam đi gần mọi điểm nhưng võng về 0 giữa chúng, với một dải phình to ở mọi khoảng trống; log ML = −9.7. b: cùng các điểm với ℓ = 3; đường trung bình màu xanh lá là một sóng chậm bỏ lỡ các chỗ nhô, với độ lệch chuẩn nhiễu khớp được là 0.40 và log ML = −13.7. c: log marginal likelihood theo ℓ trên trục log từ 0.1 đến 5, một đỉnh duy nhất tại ℓ = 0.88 (chấm xanh dương, khoảng −5.9), chấm cam tại ℓ = 0.3 (−9.7) và chấm xanh lá tại ℓ = 3 (−13.7)." loading="lazy">
<figcaption>Hình 2. Độ dài đặc trưng trên dữ liệu của Hình 1c. Với mỗi ℓ, σ_f và σ_n được khớp lại bằng cách cực đại hóa marginal likelihood (trên một lưới). (a) ℓ = 0.3: trung bình đuổi theo từng điểm và lùi về 0 ở các khoảng trống, nơi dải phình to. (b) ℓ = 3: mô hình chỉ vẽ được các sóng chậm, nên giải thích các chỗ nhô là nhiễu, khớp ra σ_n = 0.40 trong khi giá trị thật là 0.15. (c) Log marginal likelihood đạt đỉnh tại ℓ = 0.88, nơi nhiễu khớp được là σ_n = 0.14; đó là kết quả khớp trong Hình 1c. Dữ liệu ở đó có xác suất cao hơn khoảng 40 lần so với ℓ = 0.3 và hơn 2,000 lần so với ℓ = 3.
<span class="nb-credit">Dữ liệu: mô phỏng có seed (tính toán). Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

Khi có nhiều chiều đầu vào, người ta thường cho mỗi chiều một độ dài đặc trưng riêng. Khớp chúng bằng marginal likelihood khi đó cho thấy đầu vào nào quan trọng: một đầu vào không liên quan nhận độ dài đặc trưng rất lớn, nên hàm bỏ qua nó (cách làm này gọi là **automatic relevance determination**).

## Chi phí và các phép xấp xỉ {#cost-and-approximations}

Mọi công thức đều cần $$K_y^{-1}$$, trong thực tế là một phân tích Cholesky $$K_y = L L^\top$$. Chi phí của nó là $$O(n^3)$$ thời gian và $$O(n^2)$$ bộ nhớ. Sau đó, trung bình posterior tại một điểm mới tốn $$O(n)$$ (một tích vô hướng với $$\alpha$$) và phương sai tốn $$O(n^2)$$ (một phép giải hệ tam giác). Với $$n = 10{,}000$$, ma trận chiếm 800 MB ở độ chính xác kép và phép phân tích cần khoảng $$3 \times 10^{11}$$ phép toán: vài giây trên một máy hiện đại. Với $$n = 100{,}000$$, riêng ma trận đã chiếm 80 GB. Gấp đôi dữ liệu thì thời gian huấn luyện tăng 8 lần.

Vì vậy GP chính xác phù hợp với các bài toán có đến khoảng $$10^4$$ điểm, và các tập dữ liệu lớn hơn cần xấp xỉ.

- **Điểm cảm sinh** (inducing points) tóm tắt dữ liệu qua $$m \ll n$$ đầu vào giả, giảm chi phí xuống $$O(n m^2)$$; phiên bản variational (Titsias, 2009; Hensman và cộng sự, 2013) có thể huấn luyện bằng mini-batch.
- **Đặc trưng ngẫu nhiên** (random features) thay kernel bằng một ánh xạ tường minh vào $$D$$ đặc trưng ngẫu nhiên (Rahimi và Recht, 2007), biến GP thành hồi quy tuyến tính Bayes với chi phí $$O(n D^2)$$.
- **Bộ giải lặp** (conjugate gradient) chỉ cần các phép nhân ma trận với vector bằng $$K$$, vốn chạy tốt trên GPU; GPyTorch được xây dựng trên cách này.

Số chiều là giới hạn còn lại. Một kernel RBF trên đầu vào thô nhiều chiều (pixel, từ ngữ) đo độ tương đồng rất kém, và GP hoạt động tốt nhất trên các bài toán ít chiều và trơn: từ vài đến vài chục đầu vào. Với dữ liệu nhiều chiều, có thể đặt một GP lên trên các đặc trưng do một mạng nơ-ron học được.

## Gaussian process được dùng ở đâu {#where-gaussian-processes-are-used}

**Bayesian optimization.** Giả sử mỗi lần đánh giá một hàm rất tốn kém: huấn luyện một mạng với một learning rate và weight decay cho trước rồi đo accuracy trên tập validation, chạy một mô phỏng, tổng hợp một vật liệu. Bayesian optimization khớp một GP với các lần đánh giá đến nay và chọn điểm đánh giá tiếp theo bằng một **hàm thu nhận** (acquisition function), cân bằng giữa giá trị dự đoán cao và độ bất định cao. Hai lựa chọn phổ biến, cho bài toán cực đại hóa với giá trị tốt nhất đến nay là $$g^+$$:

$$
\text{UCB}(x) = \mu(x) + \kappa\, \sigma(x), \qquad \text{EI}(x) = (\mu(x) - g^+)\, \Phi(z) + \sigma(x)\, \phi(z), \quad z = \frac{\mu(x) - g^+}{\sigma(x)} ,
$$

trong đó $$\Phi$$ và $$\phi$$ là hàm phân phối tích lũy và hàm mật độ của phân phối chuẩn tắc.

- **UCB** (upper confidence bound, cận trên của khoảng tin cậy) chấm điểm một điểm bằng một phỏng đoán lạc quan: trung bình cộng $$\kappa$$ độ lệch chuẩn. Giả sử accuracy tốt nhất đến nay là 0.90 và $$\kappa = 2$$. Cấu hình A có trung bình 0.91 và độ lệch chuẩn 0.01, nên được 0.93 điểm. Cấu hình B có trung bình 0.88 và độ lệch chuẩn 0.04, nên được 0.96 điểm. UCB thử B, dù trung bình của nó thấp hơn, vì B có thể hóa ra tốt hơn nhiều.
- **EI** (expected improvement, mức cải thiện kỳ vọng) chính xác là lượng kỳ vọng mà một lần đánh giá mới vượt qua $$g^+$$, theo phân phối dự đoán của GP. Nó cho A 0.011 và B 0.008, nên ở đây nó chọn A.

Với cả hai, một điểm hấp dẫn nếu trung bình của nó cao (khai thác) hoặc độ bất định của nó lớn (khám phá). Sau đó đánh giá, thêm điểm vào, khớp lại và lặp lại.

Snoek, Larochelle và Adams (2012) cần ít lần thử hơn hẳn grid search ở hai mô hình, và vượt một chuyên gia con người trên một mạng tích chập (lỗi test 15% so với 18% trên CIFAR-10); xem [[Hyperparameter Tuning]] để biết khi nào nó đáng dùng hơn random search đơn giản (mỗi lần thử tốn kém, không gian tìm kiếm nhỏ).

**Độ bất định biết dữ liệu nằm ở đâu.** Phương sai của GP lớn ở xa dữ liệu huấn luyện, đúng chỗ mà một mô hình ước lượng điểm sẽ ngoại suy với sự tự tin không có cơ sở. Khi kernel và mô hình nhiễu hợp lý, các khoảng của nó được hiệu chuẩn tốt ([[Calibration and Uncertainty]]); nhiễu $$\sigma_n^2$$ nắm bắt phần nhiễu không thể giảm (aleatoric), còn phương sai posterior của $$f$$ nắm bắt phần mà thêm dữ liệu sẽ loại bỏ được (epistemic). [[Active Learning]] dùng trực tiếp phần sau: gán nhãn tiếp ở chỗ phương sai lớn nhất. Trong địa thống kê, chính mô hình này, dưới tên **kriging**, đã được dùng từ lâu để nội suy các phép đo giữa các điểm lấy mẫu, và GP cũng là mô hình thay thế (surrogate) phổ biến cho các mô phỏng vật lý chậm.

**Mối liên hệ với mạng nơ-ron.** Neal (1996) chỉ ra rằng một mạng có một lớp ẩn với trọng số ngẫu nhiên, khi trọng số được chia tỉ lệ đúng cách, hội tụ về một GP khi lớp ẩn rộng vô hạn (theo định lý giới hạn trung tâm). Điều này cũng đúng với mạng sâu, và là điểm khởi đầu cho lý thuyết về các [[Neural Networks|mạng nơ-ron]] rất rộng.

## Những sai lầm thường gặp {#common-pitfalls}

- **Chuẩn hóa dữ liệu.** Trung bình prior là 0 và một độ dài đặc trưng duy nhất áp cho mọi chiều đầu vào, nên hãy trừ trung bình và chuẩn hóa các giá trị đích, đưa các đầu vào về thang đo tương đương (hoặc dùng mỗi chiều một độ dài đặc trưng).
- **Ngoại suy lùi về trung bình.** Với kernel RBF, dự đoán ở xa dữ liệu quay về trung bình prior, như trong Hình 1c sau $$x = 2$$. Dải mở rộng là phần trung thực; trung bình lùi về không phải là một dự báo. Muốn có xu hướng thì cần một kernel mã hóa nó (một thành phần tuyến tính hoặc tuần hoàn).
- **Ma trận điều kiện kém.** Các đầu vào gần nhau làm $$K$$ gần suy biến; hãy cộng jitter vào đường chéo và giải bằng Cholesky, đừng bao giờ tính nghịch đảo tường minh.
- **Quá ít điểm cho các siêu tham số.** Với vài điểm, marginal likelihood có thể phẳng hoặc có nhiều cực đại. Hãy khởi động lại optimizer, kiểm tra xem các giá trị khớp được có hợp lý không, và đặt prior lên chúng nếu cần.
- **Giá trị đích không phải Gauss.** Với bài toán phân loại, likelihood không phải Gauss và posterior không có dạng đóng; bộ phân loại GP dùng các phép xấp xỉ (Laplace, expectation propagation, suy luận variational).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với kernel RBF có độ dài đặc trưng $$\ell = 2$$, hệ số tương quan giữa $$f(0)$$ và $$f(2)$$ là bao nhiêu, và giữa $$f(0)$$ và $$f(6)$$?</summary>

Hệ số tương quan là $$\exp(-d^2 / (2\ell^2))$$. Với $$d = 2 = \ell$$ nó bằng $$e^{-1/2} \approx 0.61$$; với $$d = 6 = 3\ell$$ nó bằng $$e^{-4.5} \approx 0.011$$. Các giá trị cách nhau một độ dài đặc trưng biến đổi cùng nhau; cách nhau ba độ dài đặc trưng thì gần như độc lập.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Phương sai posterior $$K_{**} - K_*^\top K^{-1} K_*$$ không chứa $$\mathbf{y}$$. Điều đó có nghĩa gì, và vì sao nó hữu ích trong active learning?</summary>

Độ bất định chỉ phụ thuộc vào vị trí các đầu vào huấn luyện, không phụ thuộc vào giá trị quan sát được tại đó. Vì vậy bạn có thể tính trước một phép đo dự kiến tại $$x$$ sẽ giảm phương sai ở mọi nơi bao nhiêu, trước khi thực hiện nó, và chọn điểm mang nhiều thông tin nhất. (Các siêu tham số, được khớp từ $$\mathbf{y}$$, vẫn đưa giá trị đích vào một cách gián tiếp.)

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Làm lại ví dụ một điểm $$(0, 1)$$, không nhiễu, với $$\sigma_f = 2$$ thay vì 1. Trung bình và phương sai tại $$x_* = 1$$ thay đổi thế nào?</summary>

Bây giờ $$K = 4$$ và $$k(0, 1) = 4 e^{-1/2} = 2.43$$. Trung bình là $$2.43 / 4 = 0.607$$, không đổi, vì $$\sigma_f^2$$ bị triệt tiêu trong $$K_*^\top K^{-1} \mathbf{y}$$. Phương sai là $$4 - 2.43^2/4 = 4(1 - e^{-1}) = 2.53$$, lớn gấp bốn lần. Khi không có nhiễu, $$\sigma_f$$ chỉ co giãn độ bất định; khi có nhiễu, tỉ số $$\sigma_f^2 / \sigma_n^2$$ cũng làm thay đổi trung bình.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một độ dài đặc trưng rất ngắn có thể đi qua mọi điểm huấn luyện. Vì sao cực đại hóa marginal likelihood không phải lúc nào cũng chọn nó?</summary>

Vì số hạng $$-\tfrac12 \log \det K_y$$. Một prior quá linh hoạt rải xác suất của nó ra trên một số lượng khổng lồ các tập dữ liệu có thể có, nên mật độ nó dành cho tập quan sát được là thấp, dù nó khớp được tập đó. Marginal likelihood ưu tiên mô hình đơn giản nhất mà vẫn giải thích được dữ liệu (Hình 2c: ℓ = 0.3 được −9.7, ℓ = 0.88 được −5.9).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Huấn luyện GP chính xác trên 5,000 điểm mất 10 giây. Với 20,000 điểm thì mất khoảng bao lâu, và tốn thêm bao nhiêu bộ nhớ?</summary>

Phân tích Cholesky là $$O(n^3)$$, nên gấp bốn dữ liệu thì lâu hơn $$4^3 = 64$$ lần, khoảng 11 phút. Ma trận $$n \times n$$ cần $$4^2 = 16$$ lần bộ nhớ (từ 200 MB lên 3.2 GB ở độ chính xác kép).

</details>

## Tìm hiểu thêm {#learn-more}

- Rasmussen và Williams, [Gaussian Processes for Machine Learning](https://gaussianprocess.org/gpml/) (MIT Press, 2006, đọc miễn phí trên mạng): chương 2 về hồi quy, chương 4 về kernel, chương 5 về marginal likelihood.
- Görtler, Kehlbeck và Deussen, [A Visual Exploration of Gaussian Processes](https://distill.pub/2019/visual-exploration-gaussian-processes/) (Distill, 2019): các hình tương tác về prior, điều kiện hóa và kernel.
- Snoek, Larochelle và Adams, [Practical Bayesian Optimization of Machine Learning Algorithms](https://arxiv.org/abs/1206.2944) (NeurIPS 2012): tinh chỉnh siêu tham số của mạng nơ-ron bằng GP với expected improvement.
- scikit-learn, [Gaussian Processes](https://scikit-learn.org/stable/modules/gaussian_process.html): `GaussianProcessRegressor`, các kernel và việc khớp bằng marginal likelihood, kèm ví dụ.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Hình 1: toàn bộ số đo.** Hồi quy Gaussian process với kernel RBF, tính chính xác.

(a) Năm lần rút từ prior (ℓ = 1, σ\_f = 1); dải xám là trung bình prior ± 2 độ lệch chuẩn.

(b) Posterior sau hai điểm không nhiễu của ví dụ tính tay ở trên: trung bình (xanh) nội suy qua dữ liệu, dải ± 2 sd (xanh nhạt) bằng 0 tại dữ liệu và trở lại độ rộng của prior khi ra xa, còn thanh màu cam đánh dấu dự đoán tại x = 1 đã tính tay. Xám: ba lần rút từ posterior, mỗi đường đều đi qua cả hai điểm.

(c) Mười hai quan sát có nhiễu của f(x) = sin x + 0.4 sin 2.5x (nét đứt; độ lệch chuẩn nhiễu 0.15), với ℓ, σ\_f và σ\_n được khớp bằng cách cực đại hóa marginal likelihood. Dải hẹp ở giữa dữ liệu và rộng sau x = 2, nơi trung bình rơi về 0 và lệch khỏi đường thật, nhưng mô hình có nói ra điều đó.

</div>
