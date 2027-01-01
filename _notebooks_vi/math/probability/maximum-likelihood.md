---
title: Maximum Likelihood and MAP Estimation
subtitle: "Ước lượng hợp lý cực đại và ước lượng MAP"
updated: 2027-01-01
order: 5
tags: [probability, statistics]
aliases: [Maximum Likelihood Estimation, MLE, Maximum Likelihood, MAP, MAP Estimation]
---

> **Vì sao quan trọng?** Nhiều hàm loss thông dụng đến từ ước lượng hợp lý cực đại, tức là chọn các tham số làm cho dữ liệu đã quan sát có xác suất cao nhất. Sai số bình phương, cross-entropy và loss của mô hình ngôn ngữ đều là log-likelihood âm. Thêm một niềm tin tiên nghiệm về các tham số, bạn được ước lượng MAP; số hạng thêm vào đó chính là một số hạng chính quy hóa (regularization) như weight decay.

**Cần biết trước:** [[Random Variables and Distributions]] · [[Derivatives]] · [[Gaussian Distribution]] · [[Bayes' Theorem]]<br>**Đọc tiếp:** [[Loss Functions]] · [[Regularization]] · [[Logistic Regression]] · [[Linear Regression]] · [[Cross-Entropy and KL Divergence]]
{: .nb-path}

## Tham số nào làm dữ liệu có xác suất cao nhất? {#which-parameter-makes-the-data-most-probable}

Bạn tung một đồng xu 10 lần và được 7 lần ngửa. Xác suất ra mặt ngửa của đồng xu là bao nhiêu? Trực giác mách bảo 0.7. Ước lượng hợp lý cực đại (maximum likelihood) biến trực giác đó thành một phương pháp: thử mọi giá trị có thể của $$\theta$$, hỏi "nếu đây là giá trị thật, thì xác suất ra đúng bộ dữ liệu của tôi là bao nhiêu?", rồi chọn giá trị làm cho xác suất đó cao nhất.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/maximum-likelihood.svg" alt="" width="120" height="84">
<div markdown="1">

**7 lần ngửa trong 10 lần tung.** Một đồng xu cân đối có thể cho 7 lần ngửa trong 10 lần tung không? Và đồng xu nào làm được điều đó thường xuyên nhất?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="likelihood" data-config='{"n":10,"k":7,"play":true}'></div>
<figcaption>Bấm nút để chạy. Chấm cam thử lần lượt từng đồng xu, từ θ = 0 (không bao giờ ngửa) tới θ = 1 (luôn ngửa), và vẽ ra xác suất có 7 ngửa và 3 sấp với đồng xu đó. Điểm cao nhất là θ̂ = 0.7.</figcaption>
</figure>

Bạn thấy gì?

- **Đồng xu cân đối làm được**, với xác suất 0.00098 cho đúng chuỗi tung này.
- **Đồng xu có θ = 0.7 làm được thường xuyên gấp 2.3 lần**, với xác suất 0.00222. Không đồng xu nào hơn nó.
- **Ngọn đồi khá rộng.** Đồng xu có θ = 0.6 hay 0.8 cũng gần tốt bằng. Tăng n và giữ k/n ở 0.7: ngọn đồi hẹp lại.

## Likelihood và log-likelihood âm {#the-likelihood-and-the-negative-log-likelihood}

Một mô hình $$p(x \mid \theta)$$ gán xác suất cho dữ liệu khi biết các tham số $$\theta$$. Giả sử dữ liệu $$x_1, \dots, x_n$$ là các lần rút độc lập từ cùng một phân phối ("i.i.d."), giống như tung nhiều lần cùng một đồng xu. Khi đó xác suất của chúng nhân với nhau. **Likelihood** (hàm hợp lý) là xác suất của toàn bộ tập dữ liệu, được xem như một hàm của $$\theta$$, và ước lượng hợp lý cực đại (MLE) là giá trị $$\theta$$ làm nó lớn nhất (viết là $$\arg\max$$):

$$
L(\theta) = \prod_{i=1}^{n} p(x_i \mid \theta), \qquad
\hat\theta_{\text{MLE}} = \arg\max_\theta L(\theta).
$$

Tích của rất nhiều số nhỏ sẽ bị tràn dưới (underflow) và khó lấy đạo hàm, nên ta lấy log (log là hàm đồng biến nên argmax không đổi) rồi đổi dấu để được một đại lượng cần *cực tiểu hóa*, gọi là **log-likelihood âm** (negative log-likelihood, NLL):

$$
\hat\theta_{\text{MLE}} = \arg\min_\theta \; -\sum_{i=1}^{n} \log p(x_i \mid \theta).
$$

Nếu có nghiệm dạng đóng, cho [[Derivatives|đạo hàm]] bằng 0; nếu không, chạy [[Gradient Descent]] trên NLL. Cách thứ hai chính là điều ta làm khi huấn luyện một mạng nơ-ron.

Trong code, luôn làm việc với log-likelihood: $$0.5^{10\,000}$$ bị tràn dưới thành 0 trong số dấu phẩy động, trong khi $$10\,000 \log 0.5$$ chỉ đơn giản là $$-6931.5$$.

Likelihood **không phải** là một phân phối xác suất trên $$\theta$$ (tích phân của nó không nhất thiết bằng 1): "likelihood của $$\theta = 0.7$$" không phải là "xác suất để $$\theta = 0.7$$". Muốn biến nó thành một phân phối, bạn cần một tiên nghiệm (xem mục MAP bên dưới).

Bật “log-likelihood” trong hình ở trên để thấy hình dạng của hàm loss này.

## MLE cho đồng xu {#the-mle-for-a-coin}

Dữ liệu: 7 ngửa, 3 sấp. Mô hình: Bernoulli với tham số $$\theta$$.

1. Likelihood: $$L(\theta) = \theta^7 (1 - \theta)^3$$ (thứ tự các lần tung đã cố định, nên không cần hệ số tổ hợp; dù sao nó cũng không làm dịch chuyển điểm cực đại).
2. So sánh: $$L(0.5) = 0.5^{10} \approx 0.000977$$ và $$L(0.7) = 0.7^7 \cdot 0.3^3 \approx 0.0824 \cdot 0.027 \approx 0.00222$$.
3. Log-likelihood: $$\ell(\theta) = 7 \log \theta + 3 \log(1 - \theta)$$. Do đó $$\ell(0.7) \approx -6.11$$ và $$\ell(0.5) \approx -6.93$$ (log tự nhiên).
4. Đạo hàm: $$\ell'(\theta) = \frac{7}{\theta} - \frac{3}{1 - \theta} = 0 \;\Rightarrow\; 7(1 - \theta) = 3\theta \;\Rightarrow\; \hat\theta = 0.7$$.

Tổng quát, $$\hat\theta = k / n$$ khi có $$k$$ lần ngửa trong $$n$$ lần tung: MLE chính là tần suất thực nghiệm.

## Ước lượng chắc chắn đến đâu? {#how-sure-is-the-estimate}

Widget cho thấy đường likelihood hẹp dần khi $$n$$ tăng. Bề rộng của đỉnh chính là độ bất định của ước lượng. Đỉnh hẹp nghĩa là chỉ có ít giá trị $$\theta$$ giải thích tốt dữ liệu. Đỉnh rộng nghĩa là còn nhiều đồng xu khả dĩ.

Với đồng xu, sai số điển hình của ước lượng, gọi là **sai số chuẩn** (standard error), là

$$
\text{standard error} \approx \sqrt{\frac{\hat\theta (1 - \hat\theta)}{n}} .
$$

| Dữ liệu | $$\hat\theta$$ | Sai số chuẩn |
|---|---|---|
| 7 lần ngửa trong 10 lần tung | 0.7 | $$\sqrt{0.21/10} \approx 0.145$$ |
| 700 lần ngửa trong 1000 lần tung | 0.7 | $$\sqrt{0.21/1000} \approx 0.0145$$ |

Với 10 lần tung, mọi giá trị từ khoảng 0.4 đến 0.9 đều phù hợp với dữ liệu. Muốn chắc chắn hơn mười lần thì cần nhiều dữ liệu hơn một trăm lần, đúng quy luật $$1/\sqrt{n}$$ như trong [[Expectation and Variance]].

**Công thức này từ đâu ra.** Đỉnh hẹp thì cong gắt ở trên cùng, còn đỉnh rộng thì cong thoải. Đạo hàm bậc hai đo mức độ cong này, gọi là **độ cong** (curvature).

1. Với đồng xu, đạo hàm bậc hai của log-likelihood là

   $$
   \ell''(\theta) = -\frac{k}{\theta^2} - \frac{n - k}{(1 - \theta)^2} .
   $$

2. Tại đỉnh, $$\hat\theta = k/n$$, biểu thức này rút gọn thành $$-n / \big(\hat\theta (1 - \hat\theta)\big)$$. Vậy độ cong tăng tỉ lệ thuận với $$n$$.
3. Gần đỉnh, log-likelihood xấp xỉ một parabol, nên likelihood xấp xỉ một hình chuông Gauss. Độ lệch chuẩn của nó là $$1/\sqrt{-\ell''(\hat\theta)}$$, chính là công thức ở trên.

Khi chỉ có 10 lần tung, parabol chỉ là một xấp xỉ thô. Cộng hai sai số chuẩn vào 0.7 thì được tới 0.99, nhưng một đồng xu ra ngửa 99% số lần gần như không bao giờ cho 3 lần sấp.

(Độ cong kỳ vọng trên mỗi mẫu được gọi là **thông tin Fisher**, Fisher information.)

## MLE cho phân phối Gauss {#the-mle-for-a-gaussian}

Dữ liệu $$\{2, 4, 6\}$$, mô hình $$\mathcal{N}(\mu, \sigma^2)$$ với cả hai tham số chưa biết. Đặt $$v = \sigma^2$$ cho gọn. Từ hàm mật độ trong [[Gaussian Distribution]], một điểm có $$-\log p(x_i) = \frac{(x_i - \mu)^2}{2v} + \frac12 \log(2\pi v)$$, nên NLL của $$n$$ điểm là

$$
\mathrm{NLL}(\mu, v) = \frac{1}{2v} \sum_{i=1}^n (x_i - \mu)^2 + \frac{n}{2} \log(2\pi v) .
$$

Trượt cái chuông cho tới khi nó khớp dữ liệu nhất. Tâm tốt nhất đơn giản là trung bình của dữ liệu.

**Trung bình.** Chỉ số hạng thứ nhất chứa $$\mu$$. Đạo hàm của nó là

$$
\frac{\partial\, \mathrm{NLL}}{\partial \mu} = -\frac{1}{v} \sum_i (x_i - \mu) = 0
\;\Rightarrow\; \sum_i x_i = n\mu
\;\Rightarrow\; \hat\mu = \frac1n \sum_i x_i .
$$

Ở đây $$\hat\mu = (2 + 4 + 6)/3 = 4$$. Để ý rằng $$v$$ đã biến mất: bất kể mức nhiễu là bao nhiêu, $$\mu$$ tốt nhất là giá trị làm cực tiểu $$\sum_i (x_i - \mu)^2$$, tức **sai số bình phương**. Nhìn từ góc độ xác suất, đây là lý do sai số bình phương là hàm loss mặc định cho bài toán hồi quy: nó chính là NLL của phân phối Gauss sau khi bỏ đi các phần hằng số.

Sau đó nới rộng hoặc thu hẹp cái chuông. Phương sai tốt nhất là trung bình của bình phương khoảng cách từ dữ liệu tới tâm đó.

<details class="nb-more" markdown="1">
<summary markdown="span">Thử làm: làm tương tự cho phương sai</summary>

Lấy đạo hàm theo $$v$$, cho bằng 0, rồi nhân cả hai vế với $$2v^2$$:

$$
\frac{\partial\, \mathrm{NLL}}{\partial v} = -\frac{1}{2v^2} \sum_i (x_i - \hat\mu)^2 + \frac{n}{2v} = 0
\;\Rightarrow\; -\sum_i (x_i - \hat\mu)^2 + n v = 0
\;\Rightarrow\; \hat v = \frac1n \sum_i (x_i - \hat\mu)^2 .
$$

</details>

Ở đây $$\hat\sigma^2 = (4 + 0 + 4)/3 \approx 2.67$$. Hai số hạng kéo về hai phía ngược nhau: $$v$$ lớn hơn làm số hạng sai số bình phương nhỏ đi nhưng làm $$\log v$$ lớn lên, và điểm tối ưu là sai số bình phương trung bình. MLE chia cho $$n$$ chứ không phải $$n - 1$$, nên nó chệch về phía thấp: tính trung bình, nó chỉ bằng $$(n-1)/n$$ lần phương sai thật (xem chứng minh trong [[Expectation and Variance]]); ước lượng không chệch ở đây là $$8/2 = 4$$. MLE không đảm bảo tính không chệch. Với một số điều kiện nhẹ, nó tiến về tham số thật khi $$n \to \infty$$ nếu phân phối thật nằm trong họ mô hình đang dùng. Nếu không, nó tiến về thành viên của họ gần phân phối thật nhất theo KL divergence; với Gauss, đó là phân phối có đúng trung bình và phương sai thật.

## Các hàm loss từ đâu mà có {#where-loss-functions-come-from}

Trong supervised learning (học có giám sát), mô hình nhìn một đầu vào $$\mathbf{x}$$ và dự đoán nhãn $$y$$ của nó. Khi đó maximum likelihood hỏi: theo mô hình, các nhãn thật có xác suất bao nhiêu?

Lấy một bộ lọc thư rác và ba email. Với mỗi email, bộ lọc cho một xác suất rằng đó là thư rác:

| Email | P(thư rác) dự đoán | Nhãn thật | Xác suất gán cho nhãn thật | $$-\log$$ của nó |
|---|---|---|---|---|
| 1 | 0.9 | thư rác | 0.9 | 0.105 |
| 2 | 0.2 | không phải thư rác | 0.8 | 0.223 |
| 3 | 0.6 | thư rác | 0.6 | 0.511 |

Likelihood của ba nhãn là $$0.9 \cdot 0.8 \cdot 0.6 = 0.432$$. NLL là tổng của cột cuối, bằng 0.839. Huấn luyện thay đổi bộ lọc để tổng này nhỏ đi, nên tổng này chính là loss.

Tổng quát, một mô hình $$p(y \mid \mathbf{x}, \theta)$$ được huấn luyện bằng cách cực tiểu hóa **NLL có điều kiện**

$$
-\sum_{i=1}^n \log p(y_i \mid \mathbf{x}_i, \theta) .
$$

Bản thân các đầu vào thì không cần mô hình hóa. Theo quy tắc nhân, $$p(\mathbf{x}, y) = p(\mathbf{x})\, p(y \mid \mathbf{x}, \theta)$$, và $$p(\mathbf{x})$$ không phụ thuộc vào $$\theta$$, nên nó không làm thay đổi giá trị $$\theta$$ tốt nhất.

Mỗi giả định khác nhau về $$p(y \mid \mathbf{x})$$, tức mô hình nhiễu, cho một hàm loss khác nhau. Mỗi loss dưới đây có bài riêng ở phần sau; điều cần nhớ ở đây là tất cả đều đến từ cùng một công thức:

- **Nhiễu Gauss → sai số bình phương.** $$y = f_\theta(\mathbf{x}) + \varepsilon$$ với $$\varepsilon \sim \mathcal{N}(0, \sigma^2)$$ nghĩa là $$p(y \mid \mathbf{x}) = \mathcal{N}(f_\theta(\mathbf{x}), \sigma^2)$$. Thay $$\mu$$ bằng $$f_\theta(\mathbf{x}_i)$$ trong phép tính ở trên: NLL là $$\frac{1}{2\sigma^2} \sum_i (y_i - f_\theta(\mathbf{x}_i))^2 + \text{const}$$, chính là sai số bình phương trung bình của [[Linear Regression]].
- **Nhiễu Laplace → sai số tuyệt đối.** Với $$p(y \mid \mathbf{x}) \propto \exp(-\lvert y - f_\theta(\mathbf{x}) \rvert / b)$$, NLL là $$\frac1b \sum_i \lvert y_i - f_\theta(\mathbf{x}_i) \rvert + \text{const}$$. Đuôi nặng hơn nghĩa là các điểm ngoại lai (outlier) bị phạt nhẹ hơn, đó là lý do loss L1 ít bị ngoại lai làm lệch hơn.
- **Bernoulli → binary cross-entropy.** Với $$y \in \{0, 1\}$$ và xác suất dự đoán $$\hat y = P(y = 1 \mid \mathbf{x})$$, xác suất của nhãn quan sát được là $$\hat y^{\,y} (1 - \hat y)^{1 - y}$$ (nó lấy $$\hat y$$ khi $$y = 1$$ và $$1 - \hat y$$ khi $$y = 0$$). Log âm của nó là $$-\big[y \log \hat y + (1 - y) \log (1 - \hat y)\big]$$, chính là loss của [[Logistic Regression]].
- **Categorical → cross-entropy.** Với $$K$$ lớp và các xác suất dự đoán $$\mathbf{q} = \operatorname{softmax}(\mathbf{z})$$, NLL của nhãn $$y$$ là $$-\log q_y$$, chính là loss của các bộ phân loại [[Softmax]].
- **Chuỗi → loss dự đoán token tiếp theo.** Một [[Language Models|mô hình ngôn ngữ]] phân tích $$p(x_1, \dots, x_T) = \prod_t p(x_t \mid x_{<t})$$ bằng quy tắc chuỗi, nên NLL của nó là tổng các cross-entropy của từng token tiếp theo.

Vì sao cực đại hóa likelihood lại là một mục tiêu hợp lý? Lấy trung bình trên dữ liệu, NLL chính là cross-entropy giữa phân phối dữ liệu và mô hình, nên MLE kéo phân phối của mô hình về gần phân phối của dữ liệu theo nghĩa của KL divergence. Phần chứng minh nằm trong [[Cross-Entropy and KL Divergence]].

## Thêm tiên nghiệm với MAP {#adding-a-prior-with-map}

MLE tin hoàn toàn vào dữ liệu, và điều này dễ dẫn đến sai lầm khi dữ liệu ít: ba lần ngửa trong ba lần tung cho $$\hat\theta = 1$$, tức một mô hình cho rằng mặt sấp không bao giờ xảy ra. Ước lượng **hậu nghiệm cực đại** (maximum a posteriori, MAP) thêm vào một tiên nghiệm $$p(\theta)$$ và cực đại hóa hậu nghiệm theo [[Bayes' Theorem|định lý Bayes]]:

$$
\hat\theta_{\text{MAP}} = \arg\max_\theta \; p(\theta \mid \mathcal{D}) = \arg\max_\theta \; p(\mathcal{D} \mid \theta)\, p(\theta).
$$

Bằng chứng $$p(\mathcal{D})$$ không phụ thuộc vào $$\theta$$, nên có thể bỏ đi. Viết dưới dạng log, MAP là NLL cộng thêm một số hạng:

$$
\hat\theta_{\text{MAP}} = \arg\min_\theta \; \Big[ -\sum_{i=1}^{n} \log p(x_i \mid \theta) \; - \; \log p(\theta) \Big].
$$

Log-tiên nghiệm âm là một hình phạt cho những tham số mà tiên nghiệm cho là khó xảy ra, nên nó đóng vai trò một số hạng chính quy hóa.

### Tiên nghiệm Beta cho đồng xu {#a-beta-prior-on-the-coin}

Tiên nghiệm $$\text{Beta}(\alpha, \beta) \propto \theta^{\alpha - 1}(1 - \theta)^{\beta - 1}$$ có cùng dạng với likelihood, như thể bạn đã thấy trước $$\alpha - 1$$ lần ngửa và $$\beta - 1$$ lần sấp. (Trong [[Bayes' Theorem|bài về định lý Bayes]], cùng tiên nghiệm này được tính là $$\alpha + \beta$$ quan sát: đó là cách đếm cho trung bình của hậu nghiệm, còn ở đây là cho đỉnh của nó.) Nhân với $$\theta^k (1 - \theta)^{n - k}$$ cho ra hậu nghiệm $$\text{Beta}(k + \alpha,\ n - k + \beta)$$, có đỉnh tại

$$
\hat\theta_{\text{MAP}} = \frac{k + \alpha - 1}{n + \alpha + \beta - 2}.
$$

Với $$\text{Beta}(2, 2)$$ và 3 lần ngửa trong 3 lần tung: $$\hat\theta_{\text{MAP}} = (3 + 1)/(3 + 2) = 4/5$$ — thêm một lần ngửa "ảo" và một lần sấp "ảo", tức add-one smoothing (còn gọi là Laplace smoothing). Với 7 lần ngửa trong 10 lần tung, nó cho $$8/12 \approx 0.667$$, và với 700 trong 1000 lần, nó cho $$701/1002 \approx 0.6996$$: khi dữ liệu nhiều lên, likelihood lấn át tiên nghiệm và MAP → MLE.

<figure class="nb-fig">
<div class="nb-widget" data-widget="likelihood" data-config='{"n":3,"k":3,"prior":true,"alpha":2,"beta":2}'></div>
<figcaption>Thử xem: 3 lần ngửa trong 3 lần tung. Likelihood (xanh dương) đạt đỉnh tại θ = 1; tiên nghiệm Beta(2, 2) (xanh lá) kéo hậu nghiệm Beta(5, 2) (cam) về ước lượng MAP bằng 4/5. Tăng cả n và k thì MAP trượt về trùng với MLE; tăng α và β thì tiên nghiệm giữ nó gần 0.5 lâu hơn.</figcaption>
</figure>

MAP vẫn là một **ước lượng điểm**: nó giữ lại đỉnh của hậu nghiệm và bỏ đi bề rộng. Một câu trả lời Bayes đầy đủ sẽ giữ toàn bộ hậu nghiệm. Với đồng xu ở trên, đó là $$\text{Beta}(5, 2)$$, có trung bình $$5/7 \approx 0.71$$, và độ phân tán của nó cho biết ta chắc chắn đến đâu.

Tiên nghiệm là một lựa chọn của người mô hình hóa. Khi có ít dữ liệu, ước lượng MAP chủ yếu là tiên nghiệm; hãy báo cáo nó đúng như vậy, đừng trình bày như thể đó là điều dữ liệu cho thấy.

Hình 1 áp dụng phép tính với phân phối Gauss, lập luận về độ cong và MAP cho số đo thật: cân nặng của chim cánh cụt Gentoo.

Để dùng MAP, ta cần một tiên nghiệm cho trung bình $$\mu$$. Hình này dùng $$\mathcal{N}(\mu_0, \tau^2)$$ với $$\mu_0 = 3.71$$ kg và $$\tau = 0.44$$ kg, và giữ $$\sigma$$ cố định ở 0.502 kg. Các phép biến đổi như trên cho ra một trung bình có trọng số giữa trung bình dữ liệu $$\bar x$$ và trung bình tiên nghiệm $$\mu_0$$:

$$
\hat\mu_{\text{MAP}} = \frac{n\bar x / \sigma^2 + \mu_0 / \tau^2}{n / \sigma^2 + 1 / \tau^2} .
$$

Tiên nghiệm có sức nặng ngang với $$\sigma^2 / \tau^2$$ quan sát thêm, mỗi quan sát có giá trị $$\mu_0$$. Ở đây, đó là $$0.502^2 / 0.44^2 \approx 1.3$$ con chim thêm vào, nặng 3.71 kg. Như vậy là nhiều so với 1 con chim thật, và rất ít so với 123 con.

<figure class="nb-fig">
<img src="/assets/img/notebook/maximum-likelihood-penguins.png" alt="Ba hình con. a: các đường đồng mức của log-likelihood âm Gauss cho 123 số đo cân nặng của chim cánh cụt Gentoo, theo trung bình và độ lệch chuẩn, là các hình bầu dục lồng nhau quanh điểm cực tiểu tại trung bình 5.076 kg và độ lệch chuẩn 0.502 kg. b: likelihood của trung bình, co giãn để đỉnh bằng 1, cho 5 con đầu tiên, 20 con đầu tiên và cả 123 con; các đường cong hẹp dần khi n tăng, với sai số chuẩn 0.225, 0.112 và 0.045 kg. c: các ước lượng trung bình cập nhật dần theo số chim, trục log; trung bình mẫu (MLE) dao động trong một dải hẹp dần, còn ước lượng MAP bắt đầu ở 4.39 kg, bị kéo về phía trung bình tiên nghiệm 3.71 kg, và chỉ còn cách MLE chưa tới 0.1 kg khi có 20 con." loading="lazy">
<figcaption>Hình 1. Khối lượng cơ thể của 123 con chim cánh cụt. (a) Loss có một điểm thấp nhất, tại trung bình mẫu và độ phân tán của mẫu. (b) Likelihood sau 5, 20 và 123 con: càng nhiều dữ liệu, ngọn đồi càng hẹp. (c) Ước lượng khi có thêm từng con chim. MAP bắt đầu gần tiên nghiệm, rồi dữ liệu dần chiếm ưu thế. <a href="#figure-1-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Gorman, Williams và Fraser (2014), chim cánh cụt quần đảo Palmer, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

### Tiên nghiệm Gauss chính là weight decay {#a-gaussian-prior-is-weight-decay}

Trọng số lớn thường là dấu hiệu mô hình đã khớp theo nhiễu trong dữ liệu ([[Regularization]]). Một tiên nghiệm Gauss có tâm tại 0 nói rằng: "các trọng số có lẽ nhỏ". Viết thành loss, niềm tin này trở thành một khoản phạt $$\lambda \lVert \mathbf{w} \rVert^2$$ lên bình phương độ dài của vector trọng số $$\mathbf{w}$$, tức là **weight decay**. Niềm tin càng chắc thì $$\lambda$$ càng lớn.

Để suy ra điều này, hãy viết hai phần của hàm mục tiêu MAP rồi cộng lại:

1. NLL, với nhiễu Gauss có phương sai $$\sigma^2$$, là $$\sum_i (y_i - f_{\mathbf{w}}(\mathbf{x}_i))^2 / (2\sigma^2) + \text{const}$$.
2. Log-tiên nghiệm âm, với tiên nghiệm $$\mathcal{N}(\mathbf{0}, \tau^2 I)$$ trên các trọng số, là $$-\log p(\mathbf{w}) = \lVert \mathbf{w} \rVert^2 / (2\tau^2) + \text{const}$$.
3. Nhân tổng này với $$2\sigma^2$$, việc này không làm điểm cực tiểu dịch chuyển:

$$
\hat{\mathbf{w}}_{\text{MAP}} = \arg\min_{\mathbf{w}} \; \sum_i \big(y_i - f_{\mathbf{w}}(\mathbf{x}_i)\big)^2 + \lambda \lVert \mathbf{w} \rVert^2, \qquad \lambda = \sigma^2 / \tau^2 .
$$

Tiên nghiệm càng chặt ($$\tau$$ nhỏ) thì weight decay càng mạnh. Một tiên nghiệm Laplace $$p(w) \propto e^{-\lvert w \rvert / b}$$ thì cho ra hình phạt L1, vốn đẩy các trọng số về đúng bằng 0.

## Likelihood trong học máy {#likelihood-across-ml}

- [[Loss Functions]] tổng hợp các hàm loss được suy ra ở trên và so sánh chúng trong thực tế; [[Logistic Regression]], [[Softmax]] và [[Language Models]] đều được huấn luyện bằng cách cực tiểu hóa một NLL có điều kiện.
- [[Regularization]]: weight decay và hình phạt L1 chính là MAP với tiên nghiệm Gauss và tiên nghiệm Laplace.
- [[Gaussian Mixture Models and EM]] cực đại hóa một likelihood có biến ẩn; ở đó không có nghiệm dạng đóng, nên EM tăng dần likelihood từng bước một.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Khớp $$\mathcal{N}(\mu, \sigma^2)$$ bằng ước lượng hợp lý cực đại với dữ liệu $$\{1, 3, 8\}$$.</summary>

$$\hat\mu = (1 + 3 + 8)/3 = 4$$. Các bình phương độ lệch là 9, 1 và 16, nên $$\hat\sigma^2 = 26/3 \approx 8.67$$. MLE chia cho $$n$$; ước lượng không chệch, chia cho $$n - 1$$, sẽ là 13.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đồng xu ra mặt sấp cả 4 lần tung. MLE và ước lượng MAP với tiên nghiệm $$\text{Beta}(2, 2)$$ cho $$P(\text{heads})$$, xác suất ra mặt ngửa, là bao nhiêu?</summary>

MLE là $$0/4 = 0$$: một mô hình coi mặt ngửa là không thể, và NLL của nó sẽ thành vô cùng nếu mặt ngửa xuất hiện. Ước lượng MAP là $$(0 + 1)/(4 + 2) = 1/6$$: một lần ngửa "ảo" và một lần sấp "ảo" giữ nó tránh xa 0 (xem [Thêm tiên nghiệm với MAP](#adding-a-prior-with-map)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đồng xu cho 40 lần ngửa trong 100 lần tung. Sai số chuẩn của $$\hat\theta$$ là bao nhiêu, và cần bao nhiêu lần tung để giảm nó đi một nửa?</summary>

$$\sqrt{\hat\theta(1 - \hat\theta)/n} = \sqrt{0.4 \cdot 0.6 / 100} = \sqrt{0.0024} \approx 0.049$$. Nó co lại theo $$1/\sqrt{n}$$, nên muốn giảm một nửa cần gấp 4 lần dữ liệu, tức 400 lần tung.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với 7 lần ngửa trong 10 lần tung, $$L(0.7) \approx 0.0022$$. Điều đó có nghĩa là xác suất để $$\theta = 0.7$$ là 0.2% không?</summary>

Không. Likelihood là xác suất của dữ liệu khi đã cho $$\theta$$, không phải một phân phối theo $$\theta$$; nó không nhất thiết có tích phân bằng 1, và chỉ các tỉ số như $$L(0.7)/L(0.5) \approx 2.3$$ mới có ý nghĩa. Muốn có xác suất cho $$\theta$$ thì cần một tiên nghiệm và [[Bayes' Theorem|định lý Bayes]].

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Nhãn trong bài toán hồi quy của bạn thỉnh thoảng có những giá trị ngoại lai (outlier) rất lớn. Ước lượng hợp lý cực đại gợi ý mô hình nhiễu nào, và do đó hàm loss nào, và vì sao?</summary>

Mô hình nhiễu Laplace, mà NLL của nó là sai số tuyệt đối $$\sum_i \lvert y_i - f(\mathbf{x}_i) \rvert$$ (bỏ qua hằng số). Đuôi nặng hơn khiến một phần dư lớn chỉ bị phạt tỉ lệ với độ lớn của nó, chứ không phải với bình phương của nó, nên vài giá trị ngoại lai không thể chi phối kết quả khớp như dưới sai số bình phương (nhiễu Gauss).

</details>

## Tìm hiểu thêm {#learn-more}

- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): các phần về ước lượng tham số — maximum likelihood, rồi MAP với tiên nghiệm Beta.
- [CS229](https://cs229.stanford.edu/main_notes.pdf): bộ bài giảng chính, phần diễn giải xác suất của linear regression và cách suy ra logistic regression bằng maximum likelihood.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 8 (When Models Meet Data), mục 8.3 về ước lượng tham số (MLE và MAP).
- [Deep Learning book](https://www.deeplearningbook.org/): chương 5, mục 5.5 (Maximum Likelihood Estimation) và 5.6 (Bayesian Statistics, gồm cả ước lượng MAP).

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Hình 1: toàn bộ số đo.** Ước lượng hợp lý cực đại và MAP cho phân phối Gauss, trên cân nặng của 123 con chim cánh cụt Gentoo. (a) Log-likelihood âm NLL(μ, σ) so với giá trị cực tiểu của nó. Cực tiểu nằm tại trung bình mẫu, 5.076 kg, và tại σ̂ = 0.502 kg, căn bậc hai của độ lệch bình phương trung bình (chia cho n − 1 sẽ cho 0.504).

(b) Likelihood của μ sau 5 con đầu tiên, 20 con đầu tiên và cả 123 con, theo một thứ tự ngẫu nhiên, với σ giữ cố định ở 0.502 kg. Bề rộng của nó là sai số chuẩn σ/√n, bằng 0.225, 0.112 và 0.045 kg: dữ liệu nhiều hơn khoảng 25 lần thì độ bất định giảm khoảng 5 lần.

(c) Ước lượng của μ khi lần lượt có thêm chim. MLE, tức trung bình cộng dồn, lệch 0.22 kg sau con đầu tiên và luôn nằm trong dải ±2 sai số chuẩn quanh giá trị cuối cùng, dải này hẹp lại theo 1/√n. Ước lượng MAP dùng tiên nghiệm N(3.71, 0.44²) được khớp từ hai loài còn lại, vốn nhẹ hơn nhiều. Sau một con, nó là 4.39 kg, sau 5 con là 4.81, sau 20 con là 5.03, và với cả 123 con là 5.061 so với 5.076 của MLE: dữ liệu lấn át tiên nghiệm.

</div>
