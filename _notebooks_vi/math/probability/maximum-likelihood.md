---
title: Maximum Likelihood and MAP Estimation
subtitle: "Ước lượng hợp lý cực đại và ước lượng MAP"
updated: 2027-01-02
order: 5
tags: [probability, statistics]
aliases: [Maximum Likelihood Estimation, MLE, Maximum Likelihood, MAP, MAP Estimation]
---

> **Vì sao quan trọng?** Để huấn luyện một mô hình, ta cần một loss, tức một con số cho biết mô hình khớp dữ liệu tệ đến đâu. Phần lớn các loss thông dụng đến từ một ý tưởng, ước lượng hợp lý cực đại (maximum likelihood): chọn các tham số làm cho dữ liệu đã quan sát có xác suất cao nhất. Sai số bình phương là một ví dụ, và loss dùng để huấn luyện mô hình ngôn ngữ là một ví dụ khác. Nếu bạn còn có một niềm tin về các tham số từ trước khi thấy dữ liệu, bạn có thể thêm nó vào. Cách này gọi là ước lượng MAP, và nó dẫn tới các khoản phạt cho trọng số lớn.

**Cần biết trước:** [[Random Variables and Distributions]] · [[Derivatives]] · [[Gaussian Distribution]] · [[Bayes' Theorem]]<br>**Đọc tiếp:** [[Loss Functions]] · [[Regularization]] · [[Logistic Regression]] · [[Linear Regression]] · [[Cross-Entropy and KL Divergence]]
{: .nb-path}

## Tham số nào làm dữ liệu có xác suất cao nhất? {#which-parameter-makes-the-data-most-probable}

Bạn tung một đồng xu 10 lần và được 7 lần ngửa. Xác suất ra mặt ngửa của đồng xu là bao nhiêu? Gọi nó là $$\theta$$ (theta). Đa số mọi người sẽ nói 0.7. Ước lượng hợp lý cực đại là một phương pháp cho ra đáp số này, và dùng được cả với những mô hình mà bạn không đoán được. Thử mọi giá trị có thể của $$\theta$$, hỏi "nếu đồng xu có $$\theta$$ này thì xác suất ra đúng bộ dữ liệu của tôi là bao nhiêu?", rồi chọn giá trị cho đáp số lớn nhất.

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

- **Đồng xu cân đối làm được.** Với một thứ tự cố định gồm 7 ngửa và 3 sấp, xác suất là 0.5 nhân với chính nó 10 lần, khoảng 0.00098.
- **Đồng xu có θ = 0.7 làm được thường xuyên gấp 2.3 lần**, với xác suất 0.00222. Với mọi đồng xu khác, xác suất thấp hơn.
- **Ngọn đồi khá rộng.** Với θ = 0.6 hay 0.8, xác suất vẫn bằng 81% hay 76% giá trị cao nhất. Tăng số lần tung n và giữ tỉ lệ ngửa k/n ở 0.7: ngọn đồi hẹp lại.

## Likelihood và log-likelihood âm {#the-likelihood-and-the-negative-log-likelihood}

Một mô hình $$p(x \mid \theta)$$ gán xác suất cho dữ liệu khi biết các tham số $$\theta$$. Giả sử dữ liệu $$x_1, \dots, x_n$$ là các lần rút độc lập từ cùng một phân phối ("i.i.d."), giống như tung nhiều lần cùng một đồng xu. Khi đó xác suất của chúng nhân với nhau. Chẳng hạn, hai lần ngửa và một lần sấp có xác suất $$\theta \cdot \theta \cdot (1 - \theta)$$. **Likelihood** (hàm hợp lý) $$L(\theta)$$ là xác suất của toàn bộ tập dữ liệu, được xem như một hàm của $$\theta$$. ($$\prod$$ nghĩa là "nhân tất cả lại".) **Ước lượng hợp lý cực đại** (maximum likelihood estimate, MLE), viết là $$\hat\theta$$ với dấu mũ để chỉ một ước lượng, là giá trị $$\theta$$ làm cho $$L(\theta)$$ lớn nhất. $$\arg\max_\theta$$ nghĩa là "giá trị $$\theta$$ cho kết quả lớn nhất":

$$
L(\theta) = \prod_{i=1}^{n} p(x_i \mid \theta), \qquad
\hat\theta_{\text{MLE}} = \arg\max_\theta L(\theta).
$$

Tích của rất nhiều số nhỏ thì bất tiện. Nó khó lấy đạo hàm, và chẳng mấy chốc nhỏ đến mức máy tính làm tròn thành 0. Vì vậy ta lấy logarit, biến tích thành tổng. Log tăng khi đầu vào của nó tăng, nên $$\theta$$ tốt nhất vẫn như cũ. Việc huấn luyện thường được viết dưới dạng làm cho một thứ gì đó *nhỏ* đi, nên ta đổi dấu nữa. Kết quả là **log-likelihood âm** (negative log-likelihood, NLL), và $$\arg\min_\theta$$ là giá trị $$\theta$$ làm nó nhỏ nhất:

$$
\hat\theta_{\text{MLE}} = \arg\min_\theta \; -\sum_{i=1}^{n} \log p(x_i \mid \theta).
$$

Với các mô hình đơn giản, ta cho [[Derivatives|đạo hàm]] bằng 0 rồi giải ra $$\theta$$. Với một mạng nơ-ron, không giải trực tiếp được phương trình này. Khi đó ta bắt đầu từ một $$\theta$$ nào đó và giảm NLL qua nhiều bước nhỏ, một phương pháp gọi là [[Gradient Descent]]. Phần lớn các mạng nơ-ron được huấn luyện theo cách này.

Trong code, hãy luôn làm việc với log. Xác suất của một chuỗi cố định gồm 10,000 lần tung đồng xu cân đối là $$0.5^{10\,000}$$, mà máy tính lưu thành 0. Log của nó, $$10\,000 \log 0.5 \approx -6931.5$$, thì không có vấn đề gì.

Likelihood **không phải** là một phân phối xác suất trên $$\theta$$. Với 7 ngửa và 3 sấp, diện tích dưới đường cong $$L(\theta)$$ từ 0 đến 1 chỉ khoảng 0.00076, không phải 1. Vậy "likelihood của $$\theta = 0.7$$" không phải là "xác suất để $$\theta = 0.7$$". Muốn biến nó thành một phân phối, bạn cần một tiên nghiệm (xem mục MAP bên dưới).

Bật “log-likelihood” trong hình ở trên để thấy hình dạng của hàm loss này.

## MLE cho đồng xu {#the-mle-for-a-coin}

Dữ liệu: 7 ngửa, 3 sấp. Mô hình: mỗi lần tung ra ngửa với xác suất $$\theta$$ và ra sấp với xác suất $$1 - \theta$$ (phân phối Bernoulli).

1. Likelihood: $$L(\theta) = \theta^7 (1 - \theta)^3$$. Đây là xác suất của các lần tung theo đúng thứ tự đã xảy ra. Nếu tính mọi thứ tự thì nó nhân với $$\binom{10}{7} = 120$$ với mọi $$\theta$$, và điều đó không làm dịch chuyển điểm cực đại.
2. So sánh: $$L(0.5) = 0.5^{10} \approx 0.000977$$ và $$L(0.7) = 0.7^7 \cdot 0.3^3 \approx 0.0824 \cdot 0.027 \approx 0.00222$$.
3. Log-likelihood, dùng $$\log(ab) = \log a + \log b$$: $$\ell(\theta) = 7 \log \theta + 3 \log(1 - \theta)$$. Do đó $$\ell(0.7) \approx -6.11$$ và $$\ell(0.5) \approx -6.93$$ (log tự nhiên).
4. Đạo hàm, cho bằng 0 để tìm đỉnh: $$\ell'(\theta) = \frac{7}{\theta} - \frac{3}{1 - \theta} = 0 \;\Rightarrow\; 7(1 - \theta) = 3\theta \;\Rightarrow\; \hat\theta = 0.7$$.

Tổng quát, $$\hat\theta = k / n$$ khi có $$k$$ lần ngửa trong $$n$$ lần tung: MLE chính là tỉ lệ mặt ngửa trong dữ liệu.

## Ước lượng chắc chắn đến đâu? {#how-sure-is-the-estimate}

Trong hình động, đường likelihood hẹp dần khi $$n$$ tăng. Bề rộng của đỉnh cho biết ước lượng bất định đến đâu. Đỉnh hẹp nghĩa là chỉ có ít giá trị $$\theta$$ giải thích tốt dữ liệu. Đỉnh rộng nghĩa là còn nhiều đồng xu khả dĩ.

Tung lại đồng xu đó 10 lần nữa, bạn sẽ được một $$\hat\theta$$ hơi khác. **Sai số chuẩn** (standard error) là độ lệch chuẩn của ước lượng qua những lần lặp lại như vậy, nên nó là độ lớn điển hình của sai số. Với đồng xu, nó là

$$
\text{standard error} \approx \sqrt{\frac{\hat\theta (1 - \hat\theta)}{n}} .
$$

| Dữ liệu | $$\hat\theta$$ | Sai số chuẩn |
|---|---|---|
| 7 lần ngửa trong 10 lần tung | 0.7 | $$\sqrt{0.7 \cdot 0.3/10} = \sqrt{0.21/10} \approx 0.145$$ |
| 700 lần ngửa trong 1000 lần tung | 0.7 | $$\sqrt{0.21/1000} \approx 0.0145$$ |

Với 10 lần tung, mọi giá trị từ khoảng 0.4 đến 0.9 đều phù hợp với dữ liệu: tại hai giá trị này, likelihood vẫn bằng 16% và 22% giá trị cao nhất của nó. Muốn sai số chuẩn nhỏ hơn 10 lần thì cần nhiều dữ liệu hơn 100 lần, vì cùng quy tắc $$1/\sqrt{n}$$ như trong [[Expectation and Variance]].

**Công thức này từ đâu ra.** Đỉnh hẹp thì cong gắt ở trên cùng, còn đỉnh rộng thì cong thoải. Đạo hàm bậc hai đo mức độ cong này, gọi là **độ cong** (curvature). Tại một đỉnh, nó mang dấu âm, và đường cong càng gắt thì độ lớn của nó càng lớn.

1. Với đồng xu, đạo hàm bậc hai của log-likelihood là

   $$
   \ell''(\theta) = -\frac{k}{\theta^2} - \frac{n - k}{(1 - \theta)^2} .
   $$

2. Tại đỉnh, $$k = n\hat\theta$$ và $$n - k = n(1 - \hat\theta)$$. Thay vào: $$-\frac{n}{\hat\theta} - \frac{n}{1 - \hat\theta} = -\frac{n}{\hat\theta (1 - \hat\theta)}$$. Vậy độ lớn của độ cong tăng tỉ lệ thuận với $$n$$.
3. Gần đỉnh, log-likelihood xấp xỉ một parabol, nên likelihood xấp xỉ một hình chuông Gauss. Log của một phân phối Gauss có độ lệch chuẩn $$s$$ là $$-(\theta - \hat\theta)^2/(2s^2)$$ cộng một hằng số, và đạo hàm bậc hai của nó là $$-1/s^2$$. Cho giá trị này bằng $$\ell''(\hat\theta)$$, ta được $$s = 1/\sqrt{-\ell''(\hat\theta)}$$, chính là công thức ở trên.

Khi chỉ có 10 lần tung, parabol chỉ là một xấp xỉ thô. Cộng hai sai số chuẩn vào 0.7 thì được $$0.7 + 2 \cdot 0.145 = 0.99$$. Nhưng một đồng xu ra ngửa 99% số lần gần như không bao giờ cho 3 lần sấp trong 10 lần tung.

(Độ lớn của độ cong mà một mẫu đóng góp trung bình được gọi là **thông tin Fisher**, Fisher information. Với đồng xu, nó là $$1/\big(\theta(1 - \theta)\big)$$.)

## MLE cho phân phối Gauss {#the-mle-for-a-gaussian}

Dữ liệu: ba con số 2, 4 và 6. Mô hình: một phân phối Gauss $$\mathcal{N}(\mu, \sigma^2)$$ có trung bình và phương sai đều chưa biết. Đặt $$v = \sigma^2$$ là phương sai cho công thức gọn hơn. Từ hàm mật độ trong [[Gaussian Distribution]], một điểm có $$-\log p(x_i) = \frac{(x_i - \mu)^2}{2v} + \frac12 \log(2\pi v)$$, nên NLL của $$n$$ điểm là

$$
\mathrm{NLL}(\mu, v) = \frac{1}{2v} \sum_{i=1}^n (x_i - \mu)^2 + \frac{n}{2} \log(2\pi v) .
$$

Hãy hình dung trượt đường cong hình chuông sang hai bên cho tới khi nó khớp dữ liệu nhất. Phép tính cho thấy tâm tốt nhất là trung bình của dữ liệu.

**Trung bình.** Chỉ số hạng thứ nhất chứa $$\mu$$. Cho đạo hàm của nó bằng 0 ($$\partial$$ nghĩa là đạo hàm theo $$\mu$$ trong khi $$v$$ được giữ cố định):

$$
\frac{\partial\, \mathrm{NLL}}{\partial \mu} = -\frac{1}{v} \sum_i (x_i - \mu) = 0
\;\Rightarrow\; \sum_i x_i = n\mu
\;\Rightarrow\; \hat\mu = \frac1n \sum_i x_i .
$$

Ở đây $$\hat\mu = (2 + 4 + 6)/3 = 4$$. Phương sai $$v$$ đã biến mất. Bất kể mức nhiễu là bao nhiêu, $$\mu$$ tốt nhất là giá trị làm cực tiểu $$\sum_i (x_i - \mu)^2$$, tức **sai số bình phương**. Vậy nếu bạn giả định nhiễu Gauss, phương pháp hợp lý cực đại bảo bạn cực tiểu hóa sai số bình phương. Đây là một lý do khiến nó là loss thông dụng cho các mô hình dự đoán một con số.

**Phương sai.** Giờ nới rộng hoặc thu hẹp cái chuông. Phương sai tốt nhất là trung bình của bình phương khoảng cách từ dữ liệu tới tâm đó.

<details class="nb-more" markdown="1">
<summary markdown="span">Thử làm: làm tương tự cho phương sai</summary>

Lấy đạo hàm theo $$v$$, cho bằng 0, rồi nhân cả hai vế với $$2v^2$$:

$$
\frac{\partial\, \mathrm{NLL}}{\partial v} = -\frac{1}{2v^2} \sum_i (x_i - \hat\mu)^2 + \frac{n}{2v} = 0
\;\Rightarrow\; -\sum_i (x_i - \hat\mu)^2 + n v = 0
\;\Rightarrow\; \hat v = \frac1n \sum_i (x_i - \hat\mu)^2 .
$$

</details>

Ở đây $$\hat\sigma^2 = \big((2-4)^2 + (4-4)^2 + (6-4)^2\big)/3 = (4 + 0 + 4)/3 \approx 2.67$$. Trong NLL, $$v$$ lớn hơn làm số hạng sai số bình phương nhỏ đi nhưng làm số hạng chứa $$\log v$$ lớn lên. $$v$$ tốt nhất nằm ở nơi hai số hạng này cân bằng.

MLE chia cho $$n$$ chứ không phải $$n - 1$$, nên tính trung bình, nó chỉ bằng $$(n-1)/n$$ lần phương sai thật (chứng minh trong [[Expectation and Variance]]). Ước lượng không mắc sai lệch này chia cho 2 và cho $$8/2 = 4$$. Vậy với một mẫu nhỏ, ước lượng hợp lý cực đại không nhất thiết đúng về trung bình. Khi dữ liệu ngày càng nhiều, nó tiến về các tham số thật, dưới những điều kiện khá tổng quát, nếu dữ liệu thực sự đến từ một mô hình thuộc loại đã giả định. Nếu không, nó tiến về mô hình gần phân phối thật nhất, đo bằng KL divergence ([[Cross-Entropy and KL Divergence]]). Với mô hình Gauss, đó là phân phối Gauss có đúng trung bình và phương sai thật.

## Các hàm loss từ đâu mà có {#where-loss-functions-come-from}

Trong supervised learning (học có giám sát), mỗi mẫu huấn luyện là một đầu vào $$\mathbf{x}$$, chẳng hạn một email, kèm đáp án đúng $$y$$, gọi là nhãn của nó, chẳng hạn "thư rác". Mô hình nhìn $$\mathbf{x}$$ và gán một xác suất cho mỗi nhãn có thể có. Khi đó maximum likelihood hỏi: theo mô hình, các nhãn thật có xác suất bao nhiêu?

Lấy một bộ lọc thư rác và ba email. Với mỗi email, bộ lọc cho một xác suất rằng đó là thư rác:

| Email | P(thư rác) dự đoán | Nhãn thật | Xác suất gán cho nhãn thật | $$-\log$$ của nó |
|---|---|---|---|---|
| 1 | 0.9 | thư rác | 0.9 | 0.105 |
| 2 | 0.2 | không phải thư rác | 0.8 | 0.223 |
| 3 | 0.6 | thư rác | 0.6 | 0.511 |

Email 2 không phải thư rác, nên bộ lọc đã gán cho nhãn thật của nó xác suất $$1 - 0.2 = 0.8$$. Likelihood của ba nhãn là $$0.9 \cdot 0.8 \cdot 0.6 = 0.432$$. NLL là tổng của cột cuối, bằng 0.839. Huấn luyện thay đổi bộ lọc để tổng này nhỏ đi, nên tổng này chính là loss.

Tổng quát, một mô hình $$p(y \mid \mathbf{x}, \theta)$$ được huấn luyện bằng cách cực tiểu hóa cũng tổng này trên toàn bộ $$n$$ mẫu huấn luyện. Nó được gọi là **NLL có điều kiện**, vì mỗi xác suất đều lấy điều kiện theo đầu vào:

$$
-\sum_{i=1}^n \log p(y_i \mid \mathbf{x}_i, \theta) .
$$

Mô hình không cần cho biết bản thân các email có xác suất bao nhiêu. Theo quy tắc nhân, $$p(\mathbf{x}, y) = p(\mathbf{x})\, p(y \mid \mathbf{x}, \theta)$$, và $$p(\mathbf{x})$$ không phụ thuộc vào $$\theta$$, nên nó không làm thay đổi giá trị $$\theta$$ tốt nhất.

Mỗi giả định khác nhau về $$p(y \mid \mathbf{x})$$ cho một hàm loss khác nhau. Mỗi loss dưới đây được giải thích trong một bài sau. Ở đây chỉ cần thấy rằng tất cả đều đến từ cùng một công thức. $$f_\theta(\mathbf{x})$$ là con số mà mô hình dự đoán, còn "const" là các số hạng không phụ thuộc vào $$\theta$$, nên không làm thay đổi $$\theta$$ tốt nhất.

- **Nhiễu Gauss → sai số bình phương.** $$y = f_\theta(\mathbf{x}) + \varepsilon$$ với $$\varepsilon \sim \mathcal{N}(0, \sigma^2)$$ nghĩa là $$p(y \mid \mathbf{x}) = \mathcal{N}(f_\theta(\mathbf{x}), \sigma^2)$$. Thay $$\mu$$ bằng $$f_\theta(\mathbf{x}_i)$$ trong phép tính ở trên: NLL là $$\frac{1}{2\sigma^2} \sum_i (y_i - f_\theta(\mathbf{x}_i))^2 + \text{const}$$. Nếu bỏ qua một thừa số không đổi, đây là sai số bình phương trung bình, loss của [[Linear Regression]].
- **Nhiễu Laplace → sai số tuyệt đối.** Phân phối Laplace có đỉnh nhọn, và mật độ của nó giảm theo khoảng cách tới tâm chứ không theo bình phương khoảng cách. Ở đây $$b$$ quyết định bề rộng của nó. Với $$p(y \mid \mathbf{x}) \propto \exp(-\lvert y - f_\theta(\mathbf{x}) \rvert / b)$$, NLL là $$\frac1b \sum_i \lvert y_i - f_\theta(\mathbf{x}_i) \rvert + \text{const}$$. Nó còn được gọi là loss L1. Với loại nhiễu này, sai số lớn ít gây bất ngờ hơn so với nhiễu Gauss, và bị phạt nhẹ hơn: sai số 10 bị phạt gấp 10 lần sai số 1, chứ không phải gấp 100 lần. Vì vậy một vài điểm dữ liệu cực đoan (outlier) ít ảnh hưởng đến kết quả hơn.
- **Bernoulli → binary cross-entropy.** Với $$y \in \{0, 1\}$$ và xác suất dự đoán $$\hat y = P(y = 1 \mid \mathbf{x})$$, xác suất của nhãn quan sát được là $$\hat y^{\,y} (1 - \hat y)^{1 - y}$$ (nó lấy $$\hat y$$ khi $$y = 1$$ và $$1 - \hat y$$ khi $$y = 0$$). Log âm của nó là $$-\big[y \log \hat y + (1 - y) \log (1 - \hat y)\big]$$, chính là loss của [[Logistic Regression]].
- **Categorical → cross-entropy.** Với $$K$$ lớp, mô hình tính một danh sách điểm số $$\mathbf{z}$$, và hàm [[Softmax]] biến chúng thành các xác suất $$\mathbf{q} = \operatorname{softmax}(\mathbf{z})$$ cộng lại bằng 1. NLL của nhãn thật $$y$$ là $$-\log q_y$$, trong đó $$q_y$$ là xác suất gán cho nhãn đó.
- **Chuỗi → loss dự đoán token tiếp theo.** Một [[Language Models|mô hình ngôn ngữ]] tách xác suất của một đoạn văn gồm $$T$$ token bằng quy tắc chuỗi, $$p(x_1, \dots, x_T) = \prod_t p(x_t \mid x_{<t})$$, trong đó $$x_{<t}$$ là mọi token đứng trước token thứ $$t$$. Log biến tích thành tổng, nên NLL của đoạn văn là tổng của $$-\log p$$ trên các token của nó.

Vì sao cực đại hóa likelihood lại là một mục tiêu hợp lý? NLL trung bình trên dữ liệu được gọi là cross-entropy giữa dữ liệu và mô hình. Nó nhỏ nhất khi mô hình gán cho mỗi kết cục đúng xác suất mà kết cục đó có trong dữ liệu. Vậy maximum likelihood kéo phân phối của mô hình về phía phân phối của dữ liệu. [[Cross-Entropy and KL Divergence]] chứng minh điều này.

## Thêm tiên nghiệm với MAP {#adding-a-prior-with-map}

MLE chỉ dùng dữ liệu, và điều này dẫn đến sai lầm khi dữ liệu ít: ba lần ngửa trong ba lần tung cho $$\hat\theta = 1$$, tức một mô hình nói rằng mặt sấp không bao giờ xảy ra. Ước lượng **hậu nghiệm cực đại** (maximum a posteriori, MAP) còn dùng thêm một tiên nghiệm $$p(\theta)$$, cho biết mỗi $$\theta$$ đáng tin đến đâu trước khi thấy dữ liệu. Nó chọn $$\theta$$ có hậu nghiệm lớn nhất, tức xác suất sau khi đã thấy dữ liệu $$\mathcal{D}$$. Theo [[Bayes' Theorem|định lý Bayes]], hậu nghiệm tỉ lệ với likelihood nhân tiên nghiệm:

$$
\hat\theta_{\text{MAP}} = \arg\max_\theta \; p(\theta \mid \mathcal{D}) = \arg\max_\theta \; p(\mathcal{D} \mid \theta)\, p(\theta).
$$

(Mẫu số trong định lý Bayes, $$p(\mathcal{D})$$, không phụ thuộc vào $$\theta$$, nên có thể bỏ đi.) Sau khi lấy log rồi đổi dấu, MAP là NLL cộng thêm một số hạng:

$$
\hat\theta_{\text{MAP}} = \arg\min_\theta \; \Big[ -\sum_{i=1}^{n} \log p(x_i \mid \theta) \; - \; \log p(\theta) \Big].
$$

Số hạng thêm vào $$-\log p(\theta)$$ lớn khi tiên nghiệm gán cho $$\theta$$ một xác suất nhỏ. Vậy nó là một khoản phạt cho những tham số bị coi là khó xảy ra từ trước. Một khoản phạt được cộng vào loss như vậy gọi là **số hạng chính quy hóa** (regularizer).

### Tiên nghiệm Beta cho đồng xu {#a-beta-prior-on-the-coin}

Tiên nghiệm Beta trong [[Bayes' Theorem|bài về định lý Bayes]], $$\text{Beta}(\alpha, \beta) \propto \theta^{\alpha - 1}(1 - \theta)^{\beta - 1}$$, có cùng dạng với likelihood $$\theta^k (1 - \theta)^{n - k}$$. Nó có tác dụng như thể bạn đã thấy trước $$\alpha - 1$$ lần ngửa và $$\beta - 1$$ lần sấp. (Trong bài đó, cùng tiên nghiệm này được tính là $$\alpha + \beta$$ quan sát. Ở đó ta xét trung bình của hậu nghiệm, còn ở đây là đỉnh của nó, và hai điểm này không trùng nhau.) Nhân với $$\theta^k (1 - \theta)^{n - k}$$ cho ra hậu nghiệm $$\text{Beta}(k + \alpha,\ n - k + \beta)$$, có đỉnh tại

$$
\hat\theta_{\text{MAP}} = \frac{k + \alpha - 1}{n + \alpha + \beta - 2}.
$$

Với $$\text{Beta}(2, 2)$$ và 3 lần ngửa trong 3 lần tung, $$\hat\theta_{\text{MAP}} = (3 + 1)/(3 + 2) = 4/5$$. Tiên nghiệm đã thêm vào một lần ngửa tưởng tượng và một lần sấp tưởng tượng. Cách này được gọi là add-one smoothing (hay Laplace smoothing). Với 7 lần ngửa trong 10 lần tung, nó cho $$8/12 \approx 0.667$$, và với 700 trong 1000 lần, nó cho $$701/1002 \approx 0.6996$$, gần như bằng MLE là 0.7. Càng có nhiều dữ liệu thật thì hai lần tung tưởng tượng càng ít quan trọng.

<figure class="nb-fig">
<div class="nb-widget" data-widget="likelihood" data-config='{"n":3,"k":3,"prior":true,"alpha":2,"beta":2}'></div>
<figcaption>Thử xem: 3 lần ngửa trong 3 lần tung. Likelihood (xanh dương) đạt đỉnh tại θ = 1; tiên nghiệm Beta(2, 2) (xanh lá) kéo hậu nghiệm Beta(5, 2) (cam) về ước lượng MAP bằng 4/5. Tăng cả n và k thì ước lượng MAP dịch về phía MLE. Tăng cả α và β thì nó ở lại gần 0.5 cho tới khi có nhiều dữ liệu hơn.</figcaption>
</figure>

MAP vẫn là một **ước lượng điểm**: nó giữ lại đỉnh của hậu nghiệm và bỏ đi bề rộng. Một câu trả lời Bayes đầy đủ sẽ giữ toàn bộ hậu nghiệm. Với đồng xu ra 3 lần ngửa trong 3 lần tung, đó là $$\text{Beta}(2 + 3,\ 2 + 0) = \text{Beta}(5, 2)$$. Trung bình của nó là $$5/7 \approx 0.71$$, và bề rộng của nó cho biết ta vẫn còn không chắc đến đâu.

Chính bạn chọn tiên nghiệm. Khi có ít dữ liệu, ước lượng MAP phụ thuộc chủ yếu vào lựa chọn đó. Khi báo cáo một ước lượng như vậy, hãy nói rõ điều này, và đừng trình bày nó như thể đó là điều dữ liệu cho thấy.

Hình 1 áp dụng ba phần của bài này cho số đo thật, cân nặng của chim cánh cụt Gentoo: MLE cho phân phối Gauss, bề rộng của likelihood, và MAP.

Để dùng MAP, ta cần một tiên nghiệm cho trung bình $$\mu$$. Hình này dùng một phân phối Gauss $$\mathcal{N}(\mu_0, \tau^2)$$ với trung bình $$\mu_0 = 3.71$$ kg và độ lệch chuẩn $$\tau$$ (tau) $$= 0.44$$ kg, là các giá trị của hai loài chim cánh cụt khác, nhẹ hơn. Độ phân tán $$\sigma$$ của cân nặng chim Gentoo được giữ cố định ở 0.502 kg. Cho đạo hàm của NLL cộng khoản phạt bằng 0, như ở trên, ta được một trung bình có trọng số giữa trung bình dữ liệu $$\bar x$$ và trung bình tiên nghiệm $$\mu_0$$:

$$
\hat\mu_{\text{MAP}} = \frac{n\bar x / \sigma^2 + \mu_0 / \tau^2}{n / \sigma^2 + 1 / \tau^2} .
$$

Nhân cả tử và mẫu với $$\sigma^2$$: khi đó trung bình dữ liệu có trọng số $$n$$ và trung bình tiên nghiệm có trọng số $$\sigma^2 / \tau^2$$. Vậy tiên nghiệm có sức nặng ngang với $$\sigma^2 / \tau^2$$ quan sát thêm, mỗi quan sát có giá trị $$\mu_0$$. Ở đây, đó là $$0.502^2 / 0.44^2 \approx 1.3$$ con chim thêm vào, nặng 3.71 kg. Như vậy là nhiều so với 1 con chim thật, và rất ít so với 123 con.

<figure class="nb-fig">
<img src="/assets/img/notebook/maximum-likelihood-penguins.png" alt="Ba hình con. a: các đường đồng mức của log-likelihood âm Gauss cho 123 số đo cân nặng của chim cánh cụt Gentoo, theo trung bình và độ lệch chuẩn, là các hình bầu dục lồng nhau quanh điểm cực tiểu tại trung bình 5.076 kg và độ lệch chuẩn 0.502 kg. b: likelihood của trung bình, co giãn để đỉnh bằng 1, cho 5 con đầu tiên, 20 con đầu tiên và cả 123 con; các đường cong hẹp dần khi n tăng, với sai số chuẩn 0.225, 0.112 và 0.045 kg. c: các ước lượng trung bình cập nhật dần theo số chim, trục log; trung bình mẫu (MLE) dao động trong một dải hẹp dần, còn ước lượng MAP bắt đầu ở 4.39 kg, bị kéo về phía trung bình tiên nghiệm 3.71 kg, và chỉ còn cách MLE chưa tới 0.1 kg khi có 20 con." loading="lazy">
<figcaption>Hình 1. Khối lượng cơ thể của 123 con chim cánh cụt. (a) Loss có một điểm thấp nhất, tại trung bình mẫu và độ phân tán của mẫu. (b) Likelihood sau 5, 20 và 123 con: càng nhiều dữ liệu, ngọn đồi càng hẹp. (c) Ước lượng khi có thêm từng con chim. Sau một con, MAP là 4.39 kg, nằm giữa trung bình tiên nghiệm 3.71 kg và cân nặng của con chim đó. Khi có thêm chim, nó tiến về MLE. <a href="#figure-1-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Gorman, Williams và Fraser (2014), chim cánh cụt quần đảo Palmer, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

### Tiên nghiệm Gauss chính là weight decay {#a-gaussian-prior-is-weight-decay}

Khi một mô hình bám quá sát nhiễu ngẫu nhiên trong dữ liệu huấn luyện, trọng số của nó thường lớn ([[Regularization]]). Để tránh điều này, ta có thể dùng một tiên nghiệm Gauss có tâm tại 0, nói rằng các trọng số có lẽ nhỏ. Sau khi lấy log rồi đổi dấu, niềm tin này trở thành một khoản phạt $$\lambda \lVert \mathbf{w} \rVert^2$$ lên bình phương độ dài của vector trọng số $$\mathbf{w}$$, tức là **weight decay**. Niềm tin càng chắc thì con số $$\lambda$$ (lambda) càng lớn.

Để suy ra điều này, hãy viết hai phần của loss MAP rồi cộng lại. Mô hình $$f_{\mathbf{w}}$$ với trọng số $$\mathbf{w}$$ dự đoán $$y_i$$ từ $$\mathbf{x}_i$$:

1. NLL, với nhiễu Gauss có phương sai $$\sigma^2$$, là $$\sum_i (y_i - f_{\mathbf{w}}(\mathbf{x}_i))^2 / (2\sigma^2) + \text{const}$$.
2. Tiên nghiệm $$\mathcal{N}(\mathbf{0}, \tau^2 I)$$ nói rằng mỗi trọng số được rút độc lập từ một phân phối Gauss có trung bình 0 và phương sai $$\tau^2$$. Log âm của nó là $$-\log p(\mathbf{w}) = \lVert \mathbf{w} \rVert^2 / (2\tau^2) + \text{const}$$.
3. Nhân tổng này với $$2\sigma^2$$, việc này không làm điểm cực tiểu dịch chuyển:

$$
\hat{\mathbf{w}}_{\text{MAP}} = \arg\min_{\mathbf{w}} \; \sum_i \big(y_i - f_{\mathbf{w}}(\mathbf{x}_i)\big)^2 + \lambda \lVert \mathbf{w} \rVert^2, \qquad \lambda = \sigma^2 / \tau^2 .
$$

Tiên nghiệm hẹp hơn ($$\tau$$ nhỏ) nghĩa là $$\lambda$$ lớn hơn, nên weight decay mạnh hơn. Một tiên nghiệm Laplace $$p(w) \propto e^{-\lvert w \rvert / b}$$ trên mỗi trọng số thì cho khoản phạt $$\lvert w \rvert / b$$, gọi là khoản phạt L1. Nó kéo về 0 với cùng một lực dù $$w$$ đã nhỏ đến đâu, nên nhiều trọng số trở thành đúng bằng 0. Còn lực kéo của $$w^2$$ yếu dần khi $$w$$ nhỏ đi.

## Likelihood trong học máy {#likelihood-across-ml}

- [[Loss Functions]] tổng hợp các hàm loss được suy ra ở trên và so sánh chúng trong thực tế; [[Logistic Regression]], [[Softmax]] và [[Language Models]] đều được huấn luyện bằng cách cực tiểu hóa một NLL có điều kiện.
- [[Regularization]]: weight decay và hình phạt L1 chính là MAP với tiên nghiệm Gauss và tiên nghiệm Laplace.
- [[Gaussian Mixture Models and EM]] cực đại hóa một likelihood có biến ẩn, chẳng hạn cụm chưa biết mà mỗi điểm thuộc về. Không có công thức trực tiếp cho điểm cực đại, nên một phương pháp gọi là EM tăng likelihood lên từng bước một.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Khớp $$\mathcal{N}(\mu, \sigma^2)$$ bằng ước lượng hợp lý cực đại với dữ liệu $$\{1, 3, 8\}$$.</summary>

$$\hat\mu = (1 + 3 + 8)/3 = 4$$. Các bình phương khoảng cách tới 4 là $$(-3)^2 = 9$$, $$(-1)^2 = 1$$ và $$4^2 = 16$$, nên $$\hat\sigma^2 = 26/3 \approx 8.67$$. MLE chia cho $$n = 3$$. Ước lượng không chệch chia cho $$n - 1 = 2$$ và sẽ là 13.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đồng xu ra mặt sấp cả 4 lần tung. MLE và ước lượng MAP với tiên nghiệm $$\text{Beta}(2, 2)$$ cho $$P(\text{heads})$$, xác suất ra mặt ngửa, là bao nhiêu?</summary>

MLE là $$0/4 = 0$$: một mô hình coi mặt ngửa là không thể. NLL của nó sẽ thành vô cùng nếu mặt ngửa xuất hiện, vì $$-\log 0$$ là vô cùng. Ước lượng MAP là $$(0 + 1)/(4 + 2) = 1/6$$: một lần ngửa tưởng tượng và một lần sấp tưởng tượng của tiên nghiệm giữ nó tránh xa 0 (xem [Thêm tiên nghiệm với MAP](#adding-a-prior-with-map)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đồng xu cho 40 lần ngửa trong 100 lần tung. Sai số chuẩn của $$\hat\theta$$ là bao nhiêu, và cần bao nhiêu lần tung để giảm nó đi một nửa?</summary>

$$\sqrt{\hat\theta(1 - \hat\theta)/n} = \sqrt{0.4 \cdot 0.6 / 100} = \sqrt{0.0024} \approx 0.049$$. Nó co lại theo $$1/\sqrt{n}$$, nên muốn giảm một nửa cần gấp 4 lần dữ liệu, tức 400 lần tung.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với 7 lần ngửa trong 10 lần tung, $$L(0.7) \approx 0.0022$$. Điều đó có nghĩa là xác suất để $$\theta = 0.7$$ là 0.2% không?</summary>

Không. 0.0022 là xác suất của mười lần tung này nếu $$\theta = 0.7$$. Nó không phải là xác suất của $$\theta$$ khi đã biết các lần tung. Thứ bạn dùng được là một tỉ số: $$L(0.7)/L(0.5) \approx 2.3$$ nói rằng dữ liệu có xác suất cao gấp 2.3 lần với $$\theta = 0.7$$ so với một đồng xu cân đối. Muốn có xác suất cho $$\theta$$ thì cần một tiên nghiệm và [[Bayes' Theorem|định lý Bayes]].

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn huấn luyện một mô hình để dự đoán một con số, và một vài giá trị thật trong dữ liệu của bạn nằm rất xa mọi giá trị khác (outlier). Ước lượng hợp lý cực đại gợi ý mô hình nhiễu nào, và do đó hàm loss nào, và vì sao?</summary>

Mô hình nhiễu Laplace, mà NLL của nó là sai số tuyệt đối $$\sum_i \lvert y_i - f(\mathbf{x}_i) \rvert$$ (bỏ qua hằng số). Với loại nhiễu này, một sai số bị phạt tỉ lệ với độ lớn của nó, không phải với bình phương của nó. Một điểm ngoại lai lệch xa gấp 100 lần một điểm bình thường bị phạt gấp 100 lần, chứ không phải 10,000 lần như với sai số bình phương (nhiễu Gauss). Vì vậy vài điểm ngoại lai ảnh hưởng đến kết quả ít hơn nhiều.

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
