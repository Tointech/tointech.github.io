---
title: Gaussian Processes
subtitle: "Quá trình Gauss"
updated: 2027-01-02
order: 7
tags: [supervised, regression, bayesian]
aliases: [GP, Gaussian Process, Gaussian Process Regression, Kriging]
---

> **Vì sao quan trọng?** Hầu hết mô hình chỉ cho một câu trả lời. Một Gaussian process xét mọi hàm phù hợp với dữ liệu, kèm theo mức độ hợp lý của từng hàm. Vì vậy mỗi dự đoán đi kèm một thanh sai số, và thanh này rộng hơn ở những chỗ không có dữ liệu gần đó. Mô hình được mô tả bằng một **kernel**, tức một hàm cho biết hai đầu vào giống nhau đến mức nào, và chỉ với vài chục điểm dữ liệu nó đã có thể hữu ích. Vì thế nó là lựa chọn tiêu chuẩn khi mỗi điểm dữ liệu đều tốn kém, chẳng hạn khi một điểm nghĩa là huấn luyện một mạng nơ-ron một lần để thử một cấu hình (Bayesian optimization, ở phần dưới).

**Cần biết trước:** [[Gaussian Distribution]] · [[Bayes' Theorem]] · [[Linear Regression]] · [[Support Vector Machines]] · [[Matrices]]<br>**Đọc tiếp:** [[Hyperparameter Tuning]] · [[Calibration and Uncertainty]] · [[Active Learning]]
{: .nb-path}

## Một phân phối trên các hàm {#a-distribution-over-functions}

Ta muốn dự đoán một con số $$y$$ từ một đầu vào $$x$$, và giả định rằng có một hàm $$f$$ chưa biết nối chúng với nhau. [[Linear Regression]] quyết định dạng của hàm trước, $$f(x) = w^\top x$$, rồi ước lượng các trọng số $$w$$. Theo cách nhìn Bayes, ta bắt đầu với một **prior** (phân phối tiên nghiệm) cho $$w$$: một phân phối xác suất cho biết những trọng số nào là hợp lý trước khi thấy dữ liệu. Mỗi $$w$$ cho một đường thẳng, nên đây cũng là một phân phối trên các đường thẳng. Gaussian process bỏ hẳn các trọng số. Nó nói thẳng những hàm nào là hợp lý, và các hàm đó không cần là đường thẳng.

Nhưng một hàm có giá trị tại vô số đầu vào. Làm sao gán xác suất cho tất cả những thứ đó? Bằng cách mỗi lần chỉ mô tả các giá trị tại một vài đầu vào.

Bắt đầu với hai đầu vào, $$x = 0$$ và $$x = 1$$. Trước khi thấy dữ liệu, ta không biết $$f(0)$$ hay $$f(1)$$, nên ta coi chúng là hai số ngẫu nhiên. Để bắt đầu, ta chọn trung bình 0 và phương sai 1 cho mỗi số. Nếu ta tin rằng hàm trơn, hai số này phải gần giống nhau. Ta diễn đạt điều đó bằng một hiệp phương sai dương; hãy chọn 0.6. Khi đó hai số cùng tuân theo một phân phối Gauss hai biến. Nếu giờ ta biết $$f(0)$$ cao, ta kỳ vọng $$f(1)$$ cũng cao, nhưng ít hơn: với $$f(0) = 2$$, giá trị kỳ vọng của $$f(1)$$ là $$0.6 \times 2 = 1.2$$.

Gaussian process làm như vậy với số đầu vào bất kỳ. Phát biểu chính xác, một **Gaussian process** (GP, quá trình Gauss) là một tập các biến ngẫu nhiên $$f(x)$$, mỗi biến cho một đầu vào $$x$$, sao cho các giá trị tại mọi tập hữu hạn đầu vào cùng nhau tuân theo một phân phối Gauss nhiều chiều (chúng có **phân phối Gauss đồng thời**). Trung bình của nó là một vector $$\mathbf{m}$$ và hiệp phương sai là một ma trận $$K$$:

$$
\big(f(x_1), \dots, f(x_n)\big) \sim \mathcal{N}(\mathbf{m}, K), \qquad m_i = m(x_i), \qquad K_{ij} = k(x_i, x_j) .
$$

Với hai đầu vào ở trên, $$\mathbf{m} = (0, 0)$$, còn $$K$$ có 1 trên đường chéo và 0.6 ở hai ô còn lại. Ta viết $$f \sim \mathcal{GP}(m, k)$$. Hai hàm xác định nó:

- **Hàm trung bình** $$m(x)$$ là giá trị kỳ vọng tại $$x$$ trước khi thấy dữ liệu. Nó thường bằng 0 ở mọi nơi. Để điều này hợp lý, trước hết hãy trừ trung bình của các giá trị mục tiêu $$y$$ khỏi tất cả chúng.
- **Hàm hiệp phương sai** hay **kernel** $$k(x, x')$$ là hiệp phương sai giữa $$f(x)$$ và $$f(x')$$. Trong ví dụ trên, $$k(0, 1) = 0.6$$.

Vì vậy ta không bao giờ phải xử lý cả hàm. Ta chỉ làm việc với các giá trị của nó tại những đầu vào ta quan tâm: các đầu vào trong dữ liệu và các đầu vào cần dự đoán. Đó là hữu hạn con số, và mọi phép tính dưới đây đều là phép tính với một phân phối Gauss nhiều chiều thông thường ([[Gaussian Distribution#The multivariate Gaussian|phân phối Gauss nhiều chiều]]).

## Kernel như một độ tương đồng {#kernels-as-similarity}

Kernel cho biết giá trị của $$f$$ tại một đầu vào nói lên bao nhiêu về giá trị của nó tại một đầu vào khác. Nếu các đầu vào gần nhau có đầu ra tương quan mạnh, một bước nhảy lớn giữa chúng rất khó xảy ra, và hàm trơn. Lựa chọn phổ biến nhất là kernel **RBF** (radial basis function, còn gọi là squared exponential), có giá trị chỉ phụ thuộc vào khoảng cách giữa hai đầu vào:

$$
k(x, x') = \sigma_f^2 \exp\!\Big(-\frac{\lVert x - x' \rVert^2}{2 \ell^2}\Big) .
$$

Nó có hai **siêu tham số** (hyperparameter), tức những con số phải được chọn hoặc khớp trước khi dự đoán.

- **Thang độ dài** (length-scale) $$\ell$$ quy định hai đầu vào phải cách nhau bao xa thì đầu ra của chúng mới gần như hết liên quan. Chia kernel cho $$\sigma_f^2$$ thì được hệ số tương quan. Ở khoảng cách $$\ell$$, số mũ là $$-\ell^2/(2\ell^2) = -1/2$$, nên hệ số tương quan là $$e^{-1/2} = 0.61$$. Ở khoảng cách $$2\ell$$ nó là $$e^{-2} = 0.14$$, và ở $$3\ell$$ là $$e^{-4.5} = 0.011$$. Với $$\ell$$ nhỏ, hàm có thể lên xuống trong một quãng ngắn; với $$\ell$$ lớn, nó thay đổi chậm.
- **Phương sai tín hiệu** (signal variance) $$\sigma_f^2 = k(x, x)$$ là phương sai của $$f(x)$$ tại một đầu vào bất kỳ. Nó quy định hàm đi xa khỏi trung bình đến đâu. Một giá trị Gauss nằm trong vòng 2 độ lệch chuẩn quanh trung bình khoảng 95% số lần, nên khi trung bình là 0, hầu hết giá trị nằm giữa $$-2\sigma_f$$ và $$2\sigma_f$$.

Đây chính là kernel Gauss mà [[Support Vector Machines]] dùng, trong đó $$1/(2\ell^2)$$ được gọi là $$\gamma$$. Cùng một quy tắc cũng quyết định hàm nào là kernel hợp lệ. Ma trận $$K$$ tạo từ một tập đầu vào bất kỳ phải đối xứng và nửa xác định dương. Nếu không, nó không thể là ma trận hiệp phương sai, vì sẽ có một tổng có trọng số của các giá trị mang phương sai âm.

Các kernel khác diễn đạt những niềm tin khác về hàm. Các kernel thuộc họ Matérn cho các hàm gồ ghề hơn, và một kernel tuần hoàn cho các hàm lặp lại. Kernel tuyến tính $$k(x, x') = x^\top x'$$ cho các đường thẳng; với nó, hồi quy GP chính là hồi quy tuyến tính Bayes. Tổng hoặc tích của hai kernel cũng là một kernel, nên các niềm tin kết hợp được với nhau: một kernel RBF cộng một kernel tuần hoàn mô tả "một xu hướng trơn cộng một chu kỳ hằng năm".

## Prior trên các hàm {#the-prior-over-functions}

GP trước khi có dữ liệu gọi là **prior**. Để thấy nó xem những hàm nào là hợp lý, hãy rút ngẫu nhiên vài hàm từ nó. Máy tính dễ dàng rút các số Gauss độc lập, nhưng các giá trị của một hàm trơn phải tương quan với nhau. Vì vậy ta rút các số độc lập rồi trộn chúng lại.

Lấy lại hai đầu vào 0 và 1, giờ với kernel RBF, $$\ell = 1$$ và $$\sigma_f = 1$$. Hiệp phương sai là $$k(0, 1) = e^{-1/2} = 0.607$$. Rút hai số độc lập $$z_1, z_2 \sim \mathcal{N}(0, 1)$$ và đặt

$$
f(0) = z_1, \qquad f(1) = 0.607\, z_1 + 0.795\, z_2 .
$$

Hai giá trị cùng chứa $$z_1$$, và điều này cho chúng hiệp phương sai $$1 \times 0.607$$ mà ta muốn. Số 0.795 được chọn để giá trị thứ hai cũng có phương sai 1: $$0.607^2 + 0.795^2 = 1$$.

Để có cả một đường cong, hãy làm tương tự trên một lưới gồm nhiều đầu vào sát nhau:

1. Chọn các điểm lưới $$x_1, \dots, x_q$$ và dựng ma trận $$K$$ cỡ $$q \times q$$ gồm các giá trị kernel giữa chúng.
2. Tìm các trọng số trộn. Chúng là các hàng của một ma trận $$L$$ thỏa mãn $$K = L L^\top$$ và chỉ có số 0 ở phía trên đường chéo. Một thuật toán tiêu chuẩn, **phân tích Cholesky**, tính được nó. Với hai đầu vào ở trên, các hàng là $$(1, 0)$$ và $$(0.607, 0.795)$$. Trong thực tế, trước đó hãy cộng một số rất nhỏ như $$10^{-8}$$ vào đường chéo của $$K$$ (gọi là **jitter**). Không có nó, sai số làm tròn có thể khiến thuật toán thất bại khi các điểm lưới rất gần nhau.
3. Rút $$q$$ số độc lập $$z \sim \mathcal{N}(0, I)$$ và đặt $$f = L z$$. Khi đó hiệp phương sai của $$f$$ là $$L L^\top = K$$.

Nối $$q$$ giá trị lại, ta được một đường cong. Hình 1a cho thấy năm lần rút như vậy với $$\ell = 1$$ và $$\sigma_f = 1$$. Chúng trơn, và hầu hết giá trị của chúng nằm giữa −2 và 2, đúng như mong đợi khi độ lệch chuẩn là 1.

<figure class="nb-fig">
<img src="/assets/img/notebook/gaussian-processes-prior-posterior.png" alt="Ba ô hình với x từ −5 đến 5. a: năm đường cong ngẫu nhiên trơn, phần lớn nằm trong một dải xám từ −2 đến 2. b: hai điểm dữ liệu đen tại (0, 1) và (2, −1); một đường trung bình xanh dương đi qua cả hai và trở về 0 ở xa; một dải xanh nhạt thu hẹp về độ rộng bằng 0 tại dữ liệu và mở rộng đến ±2 ở xa chúng; một thanh sai số màu cam tại x = 1 trải từ khoảng −1.19 đến 1.19 quanh 0; ba đường mẫu màu xám đều đi qua hai điểm. c: mười hai điểm đen có nhiễu giữa x = −4.5 và 2, một đường thật nét đứt và một đường trung bình xanh dương bám sát nó ở chỗ có dữ liệu; sau x = 2 đường trung bình trôi về 0 và dải mở rộng, trong khi đường nét đứt hạ xuống khoảng −1.4." loading="lazy">
<figcaption>Hình 1. Hồi quy Gaussian process, trước và sau khi thấy dữ liệu. (a) Năm hàm rút từ prior; dải xám là ± 2 độ lệch chuẩn. (b) Sau hai quan sát chính xác: mọi đường đều đi qua cả hai điểm. Đường xanh dương là trung bình, và dải xanh nhạt, cũng là ± 2 độ lệch chuẩn, có độ rộng bằng 0 tại dữ liệu và rộng ra khi đi xa. Thanh màu cam là dự đoán tại x = 1 được tính tay bên dưới. (c) Mười hai quan sát có nhiễu của đường nét đứt: dải hẹp ở giữa dữ liệu và rộng sau x = 2, nơi mô hình đoán sai nhưng có nói rằng nó không chắc. <a href="#figure-1-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: mô phỏng với seed cố định. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Posterior sau khi thấy dữ liệu {#the-posterior-after-seeing-data}

Phân phối trên các hàm sau khi đã tính đến dữ liệu gọi là **posterior** (phân phối hậu nghiệm). Trong tất cả các hàm của prior, nó giữ lại những hàm khớp với dữ liệu.

**Trước hết, một quan sát.** Giả sử ta đo hàm tại một đầu vào, $$y_1 = f(x_1)$$, không có chút sai số đo nào (**nhiễu**). Ta muốn dự đoán $$f$$ tại một đầu vào mới, gọi là **đầu vào test** $$x_*$$. Hai giá trị $$f(x_1)$$ và $$f(x_*)$$ có phân phối Gauss đồng thời. Với hai biến như vậy có trung bình 0, bài [[Gaussian Distribution]] cho trung bình và phương sai của biến này khi đã biết biến kia:

$$
\mu(x_*) = \frac{k(x_1, x_*)}{k(x_1, x_1)}\, y_1, \qquad \sigma^2(x_*) = k(x_*, x_*) - \frac{k(x_1, x_*)^2}{k(x_1, x_1)} .
$$

Dự đoán là giá trị quan sát được nhân với một hệ số, và hệ số này lớn hơn khi hai đầu vào giống nhau hơn. Phương sai bắt đầu từ phương sai của prior rồi bị trừ bớt, vì quan sát đã cho ta biết thêm điều gì đó. Lấy hai đầu vào cách nhau $$\ell$$, với $$\sigma_f = 1$$. Khi đó $$k(x_1, x_1) = k(x_*, x_*) = 1$$ và $$k(x_1, x_*) = 0.607$$. Nếu ta đo được $$y_1 = 1$$, dự đoán là 0.607, và phương sai giảm từ 1 xuống $$1 - 0.607^2 = 0.632$$. Nếu $$x_*$$ ở xa $$x_1$$, hiệp phương sai gần bằng 0. Khi đó dự đoán gần bằng 0 với phương sai gần bằng 1, giống như prior.

**Nhiều quan sát.** Trường hợp tổng quát là cùng phép tính đó, nhưng với ma trận. Ta quan sát hàm tại $$n$$ đầu vào huấn luyện $$X = (x_1, \dots, x_n)$$, vẫn không có nhiễu, $$y_i = f(x_i)$$. Ta muốn biết các giá trị $$\mathbf{f}_*$$ của nó tại một số đầu vào test $$X_*$$. Cần ba bảng giá trị kernel: $$K$$ giữa mọi cặp đầu vào huấn luyện, $$K_*$$ giữa đầu vào huấn luyện (hàng) và đầu vào test (cột), và $$K_{**}$$ giữa mọi cặp đầu vào test. Theo định nghĩa của GP, tất cả các giá trị hàm này có phân phối Gauss đồng thời:

$$
\begin{pmatrix} \mathbf{y} \\ \mathbf{f}_* \end{pmatrix} \sim \mathcal{N}\!\left( \mathbf{0},\ \begin{pmatrix} K & K_* \\ K_*^\top & K_{**} \end{pmatrix} \right), \qquad K = k(X, X),\quad K_* = k(X, X_*),\quad K_{**} = k(X_*, X_*) .
$$

Khi đã biết một số giá trị của một phân phối Gauss đồng thời, các giá trị còn lại vẫn là Gauss. Trung bình và hiệp phương sai của chúng là phiên bản ma trận của hai công thức ở trên, với $$K^{-1}$$ thay cho phép chia cho $$k(x_1, x_1)$$:

$$
\mathbf{f}_* \mid \mathbf{y} \sim \mathcal{N}(\boldsymbol\mu_*, \Sigma_*), \qquad \boldsymbol\mu_* = K_*^\top K^{-1} \mathbf{y}, \qquad \Sigma_* = K_{**} - K_*^\top K^{-1} K_* .
$$

Đây là [[Bayes' Theorem]] áp dụng cho các hàm: prior, kết hợp với xác suất của dữ liệu (**likelihood**, hàm hợp lý), cho posterior. Với hầu hết mô hình, bước này cần các phép xấp xỉ. Ở đây mọi thứ đều là Gauss, nên hai công thức cho câu trả lời chính xác.

**Trung bình** chính là dự đoán. Tại một đầu vào test $$x_*$$, nó có thể viết theo hai cách:

- $$\mu(x_*) = \sum_i w_i(x_*)\, y_i$$ với trọng số $$w(x_*) = K^{-1} k(X, x_*)$$. Đây là tổng có trọng số của các giá trị mục tiêu huấn luyện. [[k-Nearest Neighbors|k láng giềng gần nhất]] cũng lấy trung bình các giá trị mục tiêu huấn luyện. Ở đây trọng số đến từ kernel, và thừa số $$K^{-1}$$ bảo đảm rằng hai điểm huấn luyện gần nhau, vốn nói gần như cùng một điều, không được tính đủ hai lần.
- $$\mu(x_*) = \sum_i \alpha_i\, k(x_i, x_*)$$ với $$\alpha = K^{-1} \mathbf{y}$$. Xem như một hàm của $$x_*$$, mỗi $$k(x_i, x_*)$$ là một cái "ụ" cao nhất tại điểm huấn luyện $$x_i$$ và giảm về 0 khi đi xa. Trung bình là tổng của các ụ đó với độ cao $$\alpha_i$$. Một kernel SVM tính điểm số của nó theo cùng dạng này, nhưng ở đó chỉ các support vector đóng góp, còn ở đây mọi điểm huấn luyện đều đóng góp.

**Hiệp phương sai** là hiệp phương sai của prior trừ đi phần ta học được từ dữ liệu. Đường chéo của nó chứa phương sai của các dự đoán. Các giá trị mục tiêu $$\mathbf{y}$$ không xuất hiện trong đó: mô hình bất định đến đâu chỉ phụ thuộc vào vị trí của các đầu vào huấn luyện. Gần một điểm huấn luyện, phương sai nhỏ. Xa tất cả các điểm, $$K_*$$ gần 0, nên hầu như không có gì bị trừ, và phương sai lại là $$\sigma_f^2$$ của prior.

### Tính tay với một và hai điểm {#one-and-two-points-by-hand}

Chọn $$\ell = 1$$ và $$\sigma_f = 1$$, tức $$k(x, x') = e^{-(x - x')^2/2}$$, và các phép đo không nhiễu.

**Một điểm.** Tại $$x_1 = 0$$ ta đo được $$y_1 = 1$$. Khi đó $$K$$ là một con số duy nhất $$k(0, 0) = 1$$. Tại $$x_* = 1$$, $$k(0, 1) = e^{-1/2} = 0.607$$, nên

$$
\mu(1) = 0.607 \cdot 1 = 0.607, \qquad \sigma^2(1) = 1 - 0.607^2 = 0.632, \qquad \sigma(1) = 0.795 .
$$

Tại $$x_* = 3$$, $$k(0, 3) = e^{-4.5} = 0.011$$: trung bình là 0.011 và phương sai 0.9999. Ở cách ba lần thang độ dài, điểm dữ liệu gần như không nói gì, và dự đoán gần như là của prior, trung bình 0 và phương sai 1.

**Hai điểm.** Ta đo thêm được $$y_2 = -1$$ tại $$x_2 = 2$$. Hiệp phương sai của hai giá trị đo được là $$k(0, 2) = e^{-2} = 0.135$$. Trước hết tính độ cao $$\alpha$$ của hai ụ:

$$
K = \begin{pmatrix} 1 & 0.135 \\ 0.135 & 1 \end{pmatrix}, \qquad \alpha = K^{-1} \mathbf{y} = \frac{1}{1 - 0.135} \begin{pmatrix} 1 \\ -1 \end{pmatrix} = \begin{pmatrix} 1.157 \\ -1.157 \end{pmatrix}
$$

Để kiểm tra, hãy nhân ngược lại: $$K (1, -1)^\top = (0.865, -0.865)^\top$$, và $$0.865 \cdot 1.157 = 1$$, nên $$K \alpha = \mathbf{y}$$. Bây giờ dự đoán tại $$x_* = 1$$, chính giữa hai điểm. Nó cách mỗi điểm 1 đơn vị, nên các giá trị kernel của nó với hai điểm huấn luyện là $$k_* = (0.607, 0.607)$$. Để có phương sai, ta cần $$K^{-1} k_*$$. Hai thành phần của $$k_*$$ bằng nhau, và $$K$$ nhân một vector như vậy với $$1 + 0.135$$, nên $$K^{-1}$$ chia nó cho chính số đó:

$$
\mu(1) = 0.607 \cdot 1.157 - 0.607 \cdot 1.157 = 0, \qquad \sigma^2(1) = 1 - k_*^\top K^{-1} k_* = 1 - \frac{2 \cdot 0.607^2}{1 + 0.135} = 1 - 0.648 = 0.352 .
$$

Trung bình bằng 0 vì điểm này nằm chính giữa một phép đo bằng 1 và một phép đo bằng −1, và cả hai kéo mạnh như nhau. Độ lệch chuẩn là $$\sqrt{0.352} = 0.593$$. Khi chỉ có điểm thứ nhất, nó là 0.795; giờ đã có một phép đo ở mỗi phía. Đây là thanh màu cam trong Hình 1b, trải ra 2 độ lệch chuẩn về hai phía, từ −1.19 đến 1.19.

Tại $$x_* = 0.5$$, các khoảng cách là 0.5 và 1.5, nên $$k_* = (e^{-0.125}, e^{-1.125}) = (0.882, 0.325)$$. Trung bình là $$\mu(0.5) = 1.157\,(0.882 - 0.325) = 0.645$$, và phương sai, tính từ cùng công thức, chỉ là 0.178. Mô hình chắc chắn hơn ở đây vì điểm tại 0 nằm gần.

## Quan sát có nhiễu {#noisy-observations}

Các phép đo thực tế có sai số. Ta mô hình hóa điều này bằng $$y_i = f(x_i) + \varepsilon_i$$, trong đó các sai số $$\varepsilon_i \sim \mathcal{N}(0, \sigma_n^2)$$ độc lập với nhau và với $$f$$. Các công thức thay đổi ra sao? Mỗi quan sát có thêm phương sai: $$\sigma_n^2$$ được cộng vào mọi phần tử trên đường chéo của $$K$$. Hiệp phương sai giữa hai quan sát khác nhau giữ nguyên, vì các sai số của chúng độc lập, và hiệp phương sai với $$f_*$$ cũng vậy. Vậy ta chỉ thay $$K$$ bằng $$K + \sigma_n^2 I$$, với $$I$$ là ma trận đơn vị:

$$
\boldsymbol\mu_* = K_*^\top (K + \sigma_n^2 I)^{-1} \mathbf{y}, \qquad \Sigma_* = K_{**} - K_*^\top (K + \sigma_n^2 I)^{-1} K_* .
$$

Lấy lại một phép đo duy nhất $$y_1 = 1$$ tại $$x_1 = 0$$, giờ với $$\sigma_n^2 = 0.1$$. Số để chia là $$1 + 0.1 = 1.1$$. Ngay tại $$x = 0$$, trung bình là $$1/1.1 = 0.909$$, không phải 1, vì một phần giá trị đo được có thể là sai số. Phương sai của $$f(0)$$ là $$1 - 1/1.1 = 0.091$$, nhỏ nhưng khác 0. Đây là độ bất định về hàm $$f(x_*)$$. Một *phép đo* mới $$y_*$$ ở đó cũng sẽ có sai số riêng, nên để dự đoán nó, hãy cộng $$\sigma_n^2$$ vào phương sai: $$0.091 + 0.1 = 0.191$$.

Nhiễu có cùng tác dụng với [[Regularization|chính quy hóa]]. Ridge regression cộng $$\lambda$$ vào đường chéo của một ma trận để nghiệm không bám dữ liệu quá sát. Phiên bản dùng kernel của nó, **kernel ridge regression**, cho đúng trung bình ở trên, với $$\lambda = \sigma_n^2$$. Nhưng nó chỉ cho một dự đoán đó. GP cho thêm phương sai, và một cách chọn $$\sigma_n$$ cùng các siêu tham số của kernel từ dữ liệu, trình bày ngay sau đây.

## Siêu tham số từ marginal likelihood {#hyperparameters-from-the-marginal-likelihood}

Hình 2a và b cho thấy cùng một dữ liệu được khớp với một thang độ dài ngắn và một thang độ dài dài, và hai dự đoán rất khác nhau. Nên chọn nó thế nào? Cross-validation dùng được: để riêng một phần dữ liệu, dự đoán phần đó, rồi so sánh. Nhưng GP có thể dùng toàn bộ dữ liệu cùng lúc. Với mỗi lựa chọn siêu tham số, nó cho biết xác suất (chính xác hơn là mật độ) của các giá trị mục tiêu mà ta đã quan sát. Ta chọn những siêu tham số làm cho nó cao nhất. Đại lượng này gọi là **marginal likelihood** (likelihood biên), vì nó lấy trung bình trên mọi hàm của prior thay vì dùng một hàm đã khớp. Nó dễ tính: theo mô hình, các giá trị mục tiêu có phân phối Gauss đồng thời với trung bình 0 và hiệp phương sai $$K_y = K + \sigma_n^2 I$$. Logarit của mật độ Gauss này, **log marginal likelihood**, là

$$
\log p(\mathbf{y} \mid X, \theta) = -\tfrac12\, \mathbf{y}^\top K_y^{-1} \mathbf{y} \;-\; \tfrac12 \log \det K_y \;-\; \tfrac{n}{2} \log 2\pi .
$$

Ở đây $$\theta = (\ell, \sigma_f, \sigma_n)$$ là các siêu tham số, và $$\det$$ là định thức. Số hạng thứ nhất gần 0 khi dữ liệu trông điển hình với mô hình, và rất âm khi không phải vậy. Số hạng thứ hai hạ điểm một mô hình cho rằng rất nhiều tập dữ liệu khác nhau đều có thể xảy ra. Số hạng thứ ba như nhau với mọi lựa chọn.

Để thấy hai số hạng cạnh tranh với nhau, lấy một quan sát duy nhất $$y = 1$$. Khi đó $$K_y$$ là một con số, tức phương sai $$v$$ mà mô hình gán cho $$y$$, và ba cột có thể tính tay. Với $$v = 0.1$$, số hạng thứ nhất là $$-\tfrac12 \times 1/0.1 = -5$$. Cột cuối là mật độ của phân phối Gauss có trung bình 0 và phương sai $$v$$ tại giá trị 1:

| Phương sai $$v$$ | Số hạng thứ nhất, $$-\tfrac12 y^2 / v$$ | Số hạng thứ hai, $$-\tfrac12 \log v$$ | Mật độ xác suất của $$y = 1$$ |
| --- | --- | --- | --- |
| 0.1 | −5 | 1.15 | 0.009 |
| 1 | −0.5 | 0 | 0.242 |
| 100 | −0.005 | −2.30 | 0.040 |

Với $$v = 0.1$$, độ lệch chuẩn là 0.32, nên mô hình chờ đợi các giá trị gần 0, và giá trị 1 cách đó hơn 3 độ lệch chuẩn. Với $$v = 100$$, độ lệch chuẩn là 10. Các giá trị như −8 hay 12 cũng được chờ đợi, nên chỉ còn lại ít xác suất cho từng giá trị, kể cả 1. Trong ba mô hình, mô hình ở giữa cho giá trị quan sát được mật độ cao nhất.

Khi có nhiều quan sát, định thức của $$K_y$$ đóng vai trò của $$v$$. Nó đo xem mô hình rải xác suất rộng đến đâu trên các tập dữ liệu có thể có. Lấy hai quan sát không nhiễu cách nhau 1, với $$\sigma_f = 1$$. Định thức là $$1 - k^2$$, với $$k$$ là hiệp phương sai của chúng. Với $$\ell = 1$$ nó là $$1 - 0.607^2 = 0.632$$. Với $$\ell = 10$$ nó chỉ là 0.010, vì hai giá trị phải gần bằng nhau, và ít tập dữ liệu thỏa mãn điều đó. Vậy một mô hình linh hoạt hơn ($$\ell$$ ngắn hơn, $$\sigma_f$$ lớn hơn) có định thức lớn hơn và phải trả giá ở số hạng thứ hai. Tổng cao nhất thuộc về mô hình đủ linh hoạt để giải thích dữ liệu, nhưng không linh hoạt hơn mức cần thiết. Việc ưu tiên lời giải thích đơn giản nhất mà vẫn đủ có tên là dao cạo Occam.

Đây là [[Maximum Likelihood and MAP Estimation|maximum likelihood]] áp dụng cho các siêu tham số, và được gọi là **ước lượng hợp lý cực đại loại II** (type-II maximum likelihood) hay empirical Bayes. Trong thực tế, một optimizer (thuật toán tối ưu) leo lên theo gradient của log marginal likelihood. Có thể có nhiều đỉnh, nên nó được khởi đầu từ vài điểm khác nhau, và kết quả tốt nhất được giữ lại.

<figure class="nb-fig">
<img src="/assets/img/notebook/gaussian-processes-length-scale.png" alt="Ba ô hình. a: mười hai điểm có nhiễu với ℓ = 0.3; đường trung bình màu cam đi gần mọi điểm nhưng võng về 0 giữa chúng, với một dải phình to ở mọi khoảng trống; log ML = −9.7. b: cùng các điểm với ℓ = 3; đường trung bình màu xanh lá là một sóng chậm bỏ lỡ các chỗ nhô, với độ lệch chuẩn nhiễu khớp được là 0.40 và log ML = −13.7. c: log marginal likelihood theo ℓ trên trục log từ 0.1 đến 5, một đỉnh duy nhất tại ℓ = 0.88 (chấm xanh dương, khoảng −5.9), chấm cam tại ℓ = 0.3 (−9.7) và chấm xanh lá tại ℓ = 3 (−13.7)." loading="lazy">
<figcaption>Hình 2. Thang độ dài trên dữ liệu của Hình 1c. Với mỗi ℓ, σ_f và σ_n tốt nhất được tìm bằng cách thử một lưới giá trị và giữ lại cặp có marginal likelihood cao nhất. (a) ℓ = 0.3: trung bình đi theo từng điểm và quay về gần 0 ở các khoảng trống giữa chúng, nơi dải trở nên rộng. (b) ℓ = 3: mô hình chỉ vẽ được các sóng chậm, nên nó coi các chỗ nhô là nhiễu và khớp ra σ_n = 0.40, trong khi dữ liệu được tạo với 0.15. (c) Log marginal likelihood cao nhất tại ℓ = 0.88, khoảng −5.9, nơi nhiễu khớp được là σ_n = 0.14; đó là kết quả khớp trong Hình 1c. Tại ℓ = 0.3 nó là −9.7 và tại ℓ = 3 là −13.7. Khi bỏ logarit, dữ liệu tại đỉnh có xác suất cao hơn khoảng 40 lần so với ℓ = 0.3 và hơn 2,000 lần so với ℓ = 3.
<span class="nb-credit">Dữ liệu: mô phỏng với seed cố định (tính toán). Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

Khi có nhiều đặc trưng đầu vào, người ta thường cho mỗi đặc trưng một thang độ dài riêng. Khớp chúng bằng marginal likelihood khi đó cho thấy đặc trưng nào quan trọng. Một đặc trưng không ảnh hưởng đến giá trị mục tiêu nhận một thang độ dài rất lớn, nên hàm hầu như không đổi dọc theo nó. Cách làm này gọi là **automatic relevance determination**.

## Chi phí và các phép xấp xỉ {#cost-and-approximations}

Mọi công thức đều chứa $$K_y^{-1}$$. Trong thực tế, người ta không tính ma trận nghịch đảo. Các chương trình dùng phân tích Cholesky $$K_y = L L^\top$$ ở trên, làm được cùng việc đó với sai số làm tròn nhỏ hơn. Với $$n$$ điểm huấn luyện, nó cần khoảng $$n^3/3$$ phép toán, nên số điểm gấp đôi thì lâu gấp 8 lần. Ma trận có $$n^2$$ phần tử phải lưu. Khi đã làm xong, mỗi dự đoán rẻ hơn: trung bình cần khoảng $$n$$ phép nhân (một tích vô hướng với $$\alpha$$), và phương sai cần khoảng $$n^2$$.

Với $$n = 10{,}000$$ điểm và 8 byte cho mỗi số, ma trận chiếm 800 MB, và phép phân tích cần khoảng $$3 \times 10^{11}$$ phép toán, mất vài giây trên một máy hiện đại. Với $$n = 100{,}000$$, riêng ma trận đã chiếm 80 GB, nhiều hơn bộ nhớ của hầu hết máy tính. Vì vậy phương pháp chính xác phù hợp với các bài toán có đến khoảng $$10^4$$ điểm. Với các tập dữ liệu lớn hơn, có các phép xấp xỉ:

- **Điểm cảm sinh** (inducing points): tóm tắt dữ liệu bằng một số ít hơn, $$m$$ điểm nhân tạo, chẳng hạn 500, đặt ở những chỗ đại diện cho dữ liệu tốt nhất. Chi phí giảm từ bậc $$n^3$$ xuống bậc $$n m^2$$. Một phiên bản sau này còn có thể huấn luyện mỗi lần trên một phần nhỏ ngẫu nhiên của dữ liệu (Titsias, 2009; Hensman và cộng sự, 2013).
- **Đặc trưng ngẫu nhiên** (random features): tính $$D$$ hàm ngẫu nhiên của đầu vào, được chọn sao cho tích vô hướng của hai vector đặc trưng gần bằng giá trị kernel (Rahimi và Recht, 2007). Khi đó GP trở thành hồi quy tuyến tính Bayes trên $$D$$ đặc trưng này, với chi phí bậc $$n D^2$$.
- **Bộ giải lặp**: tìm $$K_y^{-1}\mathbf{y}$$ bằng cách cải thiện dần một phỏng đoán (phương pháp conjugate gradient). Mỗi bước chỉ nhân ma trận với một vector, việc mà bộ xử lý đồ họa (GPU) làm rất nhanh. Thư viện GPyTorch được xây dựng trên cách này.

Số đặc trưng đầu vào là giới hạn còn lại. Kernel RBF chỉ dùng khoảng cách giữa hai đầu vào, và khi có nhiều đặc trưng, chẳng hạn các điểm ảnh của một bức ảnh, khoảng cách nói lên rất ít về việc những đầu vào nào thật sự giống nhau ([[k-Nearest Neighbors]] cũng gặp vấn đề này). GP hoạt động tốt nhất với các hàm trơn của một vài đầu vào, nhiều nhất là vài chục. Với ảnh hay văn bản, có thể để một mạng nơ-ron biến đầu vào thành một danh sách ngắn các đặc trưng hữu ích trước, rồi đặt một GP lên trên.

## Gaussian process được dùng ở đâu {#where-gaussian-processes-are-used}

**Bayesian optimization.** Giả sử ta tìm đầu vào cho đầu ra cao nhất, và mỗi lần thử đều tốn kém. Một lần thử có thể là huấn luyện một mạng với một learning rate rồi đo accuracy của nó, chạy một mô phỏng dài, hay nướng bánh theo một công thức rồi nhờ người chấm điểm. Bayesian optimization khớp một GP với các lần thử đến nay: đầu vào là cấu hình, đầu ra là kết quả. Sau đó nó chọn cấu hình tiếp theo để thử bằng một **hàm thu nhận** (acquisition function). Đây là một điểm số cao ở những chỗ GP dự đoán kết quả tốt và cả ở những chỗ GP còn bất định. Hai lựa chọn phổ biến, với $$\mu(x)$$ và $$\sigma(x)$$ là trung bình và độ lệch chuẩn của GP tại $$x$$ và $$g^+$$ là kết quả tốt nhất đến nay, là

$$
\text{UCB}(x) = \mu(x) + \kappa\, \sigma(x), \qquad \text{EI}(x) = (\mu(x) - g^+)\, \Phi(z) + \sigma(x)\, \phi(z), \quad z = \frac{\mu(x) - g^+}{\sigma(x)} ,
$$

trong đó $$\phi$$ là hàm mật độ của phân phối chuẩn tắc và $$\Phi(z)$$ là xác suất để một biến chuẩn tắc không vượt quá $$z$$.

- **UCB** (upper confidence bound, cận trên của khoảng tin cậy) chấm điểm một cấu hình bằng một phỏng đoán lạc quan: trung bình cộng $$\kappa$$ (kappa) độ lệch chuẩn, với $$\kappa$$ do ta chọn. Giả sử accuracy tốt nhất đến nay là 0.90 và $$\kappa = 2$$. Với cấu hình A, GP dự đoán 0.91 với độ lệch chuẩn 0.01, nên A được $$0.91 + 2 \times 0.01 = 0.93$$ điểm. Với cấu hình B, nó dự đoán 0.88 với độ lệch chuẩn 0.04, nên B được $$0.88 + 2 \times 0.04 = 0.96$$ điểm. UCB thử B, dù trung bình của nó thấp hơn, vì B có thể hóa ra tốt hơn nhiều.
- **EI** (expected improvement, mức cải thiện kỳ vọng) là lượng trung bình mà kết quả mới vượt qua $$g^+$$, trong đó một kết quả thấp hơn $$g^+$$ được tính là 0. Với A, $$z = (0.91 - 0.90)/0.01 = 1$$, và công thức cho 0.011. Với B, $$z = (0.88 - 0.90)/0.04 = -0.5$$, và công thức cho 0.008. Vậy ở đây EI chọn A.

Thử một cấu hình vì kết quả dự đoán của nó tốt gọi là khai thác (exploitation), còn thử vì ta biết quá ít về nó gọi là khám phá (exploration). Cả hai điểm số đều kết hợp hai điều này. Sau lần thử, thêm kết quả vào dữ liệu, khớp lại GP, rồi lặp lại.

Snoek, Larochelle và Adams (2012) dùng cách này để chọn cấu hình cho các mô hình học máy. Ở hai mô hình, nó cần ít lần thử hơn hẳn grid search, tức là thử mọi tổ hợp của một danh sách giá trị. Trên CIFAR-10, một bộ ảnh nhỏ gồm 10 lớp, một mạng nơ-ron được tinh chỉnh theo cách này sai 15% trên tập test, so với 18% khi dùng cấu hình do một chuyên gia chọn. Bài [[Hyperparameter Tuning]] bàn về việc khi nào phương pháp này đáng công hơn so với thử các cấu hình ngẫu nhiên: khi mỗi lần thử tốn kém và có ít thiết lập cần tinh chỉnh.

**Dự đoán kèm độ bất định đáng tin.** Ở xa dữ liệu huấn luyện, phương sai của GP lớn. Một mô hình chỉ cho một con số thì ở đó vẫn trả lời y như ở mọi chỗ khác, không hề cảnh báo. Nếu kernel và nhiễu mô tả dữ liệu tương đối đúng, các khoảng của GP còn được **hiệu chuẩn**: một khoảng được thiết kế để chứa 95% kết quả thì thật sự chứa khoảng 95% ([[Calibration and Uncertainty]]). Độ bất định có hai phần. Nhiễu $$\sigma_n^2$$ là sai số đo, vẫn còn đó dù ta thu thập bao nhiêu điểm (bất định **aleatoric**). Phương sai posterior của $$f$$ đến từ việc có quá ít dữ liệu, và thêm dữ liệu sẽ làm nó giảm (bất định **epistemic**). [[Active Learning]] dùng phần thứ hai: đo tiếp ở chỗ nó lớn nhất. Các nhà địa chất từ lâu đã dùng chính mô hình này dưới tên **kriging**, để ước lượng các giá trị như hàm lượng quặng ở giữa những nơi đã lấy mẫu. Các kỹ sư dùng GP để thay thế nhanh cho một mô phỏng chậm.

**Mối liên hệ với mạng nơ-ron.** Lấy một [[Neural Networks|mạng nơ-ron]] có một lớp ẩn và chọn các trọng số của nó ngẫu nhiên, không huấn luyện. Khi đó đầu ra của nó tại mỗi đầu vào là một số ngẫu nhiên, là tổng các đóng góp của từng đơn vị ẩn. Theo định lý giới hạn trung tâm, tổng của nhiều số ngẫu nhiên độc lập, khi được chia tỉ lệ phù hợp, gần với phân phối Gauss. Bằng cách này, Neal (1996) chỉ ra rằng mạng ngẫu nhiên đó trở thành một GP khi số đơn vị ẩn tiến tới vô hạn. Điều này cũng đúng với các mạng nhiều lớp hơn, và là điểm khởi đầu cho lý thuyết về các mạng rất rộng.

## Những sai lầm thường gặp {#common-pitfalls}

- **Chuẩn hóa dữ liệu.** Trung bình của prior là 0, nên hãy trừ trung bình của các giá trị mục tiêu, rồi chia chúng cho độ lệch chuẩn. Nếu dùng một thang độ dài cho mọi đặc trưng đầu vào, một đặc trưng có giá trị cỡ hàng nghìn sẽ lấn át một đặc trưng có giá trị cỡ vài đơn vị khi tính khoảng cách. Vì vậy hãy đưa các đặc trưng về những khoảng giá trị tương đương, hoặc cho mỗi đặc trưng một thang độ dài riêng.
- **Ở xa dữ liệu, trung bình quay về 0.** Với kernel RBF, điều này xảy ra ngay cả khi dữ liệu có xu hướng rõ, như trong Hình 1c sau $$x = 2$$. Ở đó trung bình chỉ nói "không có thông tin", nên hãy nhìn dải rộng và đừng đọc trung bình như một dự báo. Để kéo dài một xu hướng hay một chu kỳ, hãy thêm một kernel tuyến tính hoặc tuần hoàn.
- **Các đầu vào gần như trùng nhau.** Hai đầu vào rất gần nhau cho hai hàng gần như bằng nhau trong $$K$$, và khi đó khó nghịch đảo $$K$$ mà không có sai số làm tròn lớn. Hãy cộng jitter vào đường chéo, và dùng phân tích Cholesky thay vì tính ma trận nghịch đảo.
- **Quá ít điểm cho các siêu tham số.** Khi chỉ có vài điểm, những siêu tham số rất khác nhau có thể giải thích dữ liệu gần như tốt ngang nhau. Hãy khởi đầu optimizer từ nhiều điểm và kiểm tra xem các giá trị khớp được có hợp lý không, chẳng hạn thang độ dài không lớn hơn quá nhiều so với phạm vi của dữ liệu. Nếu cần, thêm một prior ưu tiên các giá trị hợp lý.
- **Giá trị mục tiêu không phải là số có nhiễu Gauss.** Với nhãn có/không, các công thức chính xác không còn đúng. Bộ phân loại GP thay posterior thật bằng một phân phối Gauss gần với nó. Những cái tên bạn có thể gặp là xấp xỉ Laplace, expectation propagation và suy luận biến phân (variational inference), ba cách để tìm một phân phối Gauss như vậy.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với kernel RBF có thang độ dài $$\ell = 2$$, hệ số tương quan giữa $$f(0)$$ và $$f(2)$$ là bao nhiêu, và giữa $$f(0)$$ và $$f(6)$$?</summary>

Hệ số tương quan là $$\exp(-d^2 / (2\ell^2))$$. Với $$d = 2 = \ell$$ nó bằng $$e^{-1/2} \approx 0.61$$; với $$d = 6 = 3\ell$$ nó bằng $$e^{-4.5} \approx 0.011$$. Ở đây $$d$$ là khoảng cách giữa hai đầu vào. Các giá trị cách nhau một thang độ dài vẫn biến đổi cùng nhau ở mức đáng kể; cách nhau ba thang độ dài thì gần như độc lập.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Phương sai posterior $$K_{**} - K_*^\top K^{-1} K_*$$ không chứa $$\mathbf{y}$$. Điều đó có nghĩa gì, và vì sao nó hữu ích trong active learning?</summary>

Độ bất định chỉ phụ thuộc vào vị trí các đầu vào huấn luyện, không phụ thuộc vào giá trị quan sát được tại đó. Active learning nghĩa là chọn xem nên đo gì tiếp theo. Trước khi thực hiện một phép đo tại $$x$$, bạn đã có thể tính nó sẽ làm giảm phương sai ở mọi nơi bao nhiêu, rồi chọn điểm làm giảm nhiều nhất. (Các siêu tham số, được khớp từ $$\mathbf{y}$$, vẫn đưa giá trị mục tiêu vào một cách gián tiếp.)

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Làm lại ví dụ một điểm $$(0, 1)$$, không nhiễu, với $$\sigma_f = 2$$ thay vì 1. Trung bình và phương sai tại $$x_* = 1$$ thay đổi thế nào?</summary>

Giờ kernel được nhân với $$\sigma_f^2 = 4$$, nên $$K = 4$$ và $$k(0, 1) = 4 e^{-1/2} = 2.43$$. Trung bình là $$2.43 / 4 = 0.607$$, không đổi, vì $$\sigma_f^2$$ bị triệt tiêu trong $$K_*^\top K^{-1} \mathbf{y}$$. Phương sai là $$4 - 2.43^2/4 = 4(1 - e^{-1}) = 2.53$$, gấp bốn lần giá trị $$0.632$$ trước đó. Khi không có nhiễu, $$\sigma_f$$ chỉ co giãn độ bất định; khi có nhiễu, tỉ số $$\sigma_f^2 / \sigma_n^2$$ cũng làm thay đổi trung bình.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một thang độ dài rất ngắn có thể đi qua mọi điểm huấn luyện. Vì sao cực đại hóa marginal likelihood không phải lúc nào cũng chọn nó?</summary>

Vì số hạng $$-\tfrac12 \log \det K_y$$. Với một thang độ dài rất ngắn, các giá trị tại những đầu vào khác nhau gần như độc lập, nên hầu như tập dữ liệu nào cũng có thể xảy ra theo prior. Xác suất bị rải ra trên tất cả chúng, và chỉ còn lại ít cho tập ta quan sát được, dù mô hình khớp được tập đó. Một thang độ dài dài hơn mà vẫn giải thích được dữ liệu sẽ cho nó mật độ cao hơn. Trong Hình 2c, log marginal likelihood là −9.7 với ℓ = 0.3 và −5.9 với ℓ = 0.88.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Huấn luyện GP chính xác trên 5,000 điểm mất 10 giây. Với 20,000 điểm thì mất khoảng bao lâu, và tốn thêm bao nhiêu bộ nhớ?</summary>

Thời gian tăng theo $$n^3$$, nên dữ liệu gấp bốn thì lâu gấp $$4^3 = 64$$ lần: 640 giây, khoảng 11 phút. Ma trận $$n \times n$$ cần bộ nhớ gấp $$4^2 = 16$$ lần. Với 8 byte cho mỗi số, đó là 3.2 GB thay vì 200 MB.

</details>

## Tìm hiểu thêm {#learn-more}

- Rasmussen và Williams, [Gaussian Processes for Machine Learning](https://gaussianprocess.org/gpml/) (MIT Press, 2006, đọc miễn phí trên mạng): chương 2 về hồi quy, chương 4 về kernel, chương 5 về marginal likelihood.
- Görtler, Kehlbeck và Deussen, [A Visual Exploration of Gaussian Processes](https://distill.pub/2019/visual-exploration-gaussian-processes/) (Distill, 2019): các hình tương tác về prior, điều kiện hóa và kernel.
- Snoek, Larochelle và Adams, [Practical Bayesian Optimization of Machine Learning Algorithms](https://arxiv.org/abs/1206.2944) (NeurIPS 2012): tinh chỉnh siêu tham số của mạng nơ-ron bằng GP với expected improvement.
- scikit-learn, [Gaussian Processes](https://scikit-learn.org/stable/modules/gaussian_process.html): `GaussianProcessRegressor`, các kernel và việc khớp bằng marginal likelihood, kèm ví dụ.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Hình 1: toàn bộ số đo.** Hồi quy Gaussian process với kernel RBF, tính chính xác.

(a) Năm lần rút từ prior (ℓ = 1, σ\_f = 1); dải xám là trung bình prior ± 2 độ lệch chuẩn.

(b) Posterior sau hai điểm không nhiễu của ví dụ tính tay ở trên: trung bình (xanh dương) nội suy qua dữ liệu, dải ± 2 độ lệch chuẩn (xanh nhạt) bằng 0 tại dữ liệu và trở lại độ rộng của prior khi ra xa, còn thanh màu cam đánh dấu dự đoán tại x = 1 đã tính tay. Xám: ba lần rút từ posterior, mỗi đường đều đi qua cả hai điểm.

(c) Mười hai quan sát có nhiễu của f(x) = sin x + 0.4 sin 2.5x (nét đứt; độ lệch chuẩn nhiễu 0.15), với ℓ, σ\_f và σ\_n được khớp bằng cách cực đại hóa marginal likelihood. Dải hẹp ở giữa dữ liệu và rộng sau x = 2, nơi trung bình rơi về 0 và lệch khỏi đường thật, nhưng mô hình có nói ra điều đó.

</div>
