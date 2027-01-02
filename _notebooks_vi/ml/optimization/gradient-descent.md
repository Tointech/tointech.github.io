---
title: Gradient Descent
updated: 2027-01-02
order: 2
tags: [optimization]
aliases: [GD]
---

> **Vì sao quan trọng?** Huấn luyện một mô hình nghĩa là tìm các tham số làm cho loss nhỏ. Với linear regression, có một công thức cho ra đáp án, nhưng với hầu hết mô hình, trong đó có logistic regression và mạng nơ-ron, thì không có. Gradient descent (hạ gradient) chỉ cần gradient của loss: bắt đầu từ đâu đó, tính xem hướng nào đi xuống dốc, bước một bước nhỏ, rồi lặp lại. Các mạng nơ-ron ở những chương sau đều được huấn luyện bằng một phiên bản nào đó của nó.

**Cần biết trước:** [[Derivatives]] · [[Gradients]] · [[Loss Functions]] · [[Linear Regression]]<br>**Đọc tiếp:** [[Stochastic Gradient Descent]] · [[Momentum and Adam]] · [[Convexity]] · [[Backpropagation]]
{: .nb-path}

## Đi xuống dốc {#walking-downhill}

Bạn đang đứng trên một sườn đồi đầy sương mù và muốn xuống tới đáy thung lũng. Bạn không nhìn thấy thung lũng, nhưng cảm nhận được độ dốc dưới chân. Kế hoạch hợp lý: quay mặt về hướng dốc xuống nhất, bước một bước, cảm nhận lại độ dốc, rồi lặp lại.

Loss $$L(\theta)$$ là độ cao của ngọn đồi, và các tham số $$\theta$$ là vị trí của bạn. [[Gradient]] $$\nabla_\theta L$$ là vector gồm các độ dốc theo từng tham số, và nó chỉ về hướng lên dốc nhanh nhất. Vì vậy bạn bước ngược lại, theo hướng $$-\nabla_\theta L$$. Điều bạn phải chọn là **kích thước bước**. Với bước quá nhỏ, bạn cần rất nhiều bước. Với bước quá lớn, bạn nhảy qua thung lũng và đáp xuống chỗ cao hơn ở sườn bên kia.

Thung lũng dưới đây có một tham số $$w$$, và điểm thấp nhất của nó ở $$w = 3$$. Kích thước bước 0.1 thì chậm, còn 0.5 đáp đúng điểm thấp nhất. Vậy 0.9 sẽ ra sao: văng ra khỏi thung lũng, hay vẫn tới nơi?

<figure class="nb-fig">
<div class="nb-widget" data-widget="valley" data-config='{"lr":0.1}'></div>
<figcaption>Một quả bóng trong thung lũng L(w) = (w − 3)², xuất phát tại w = 0. Mỗi bước bằng kích thước bước nhân với độ dốc ngay dưới quả bóng. Chọn một kích thước bước, rồi bấm nút Đi xuống dốc.</figcaption>
</figure>

Bạn thấy gì?

- Gần đáy, các bước tự ngắn lại, vì độ dốc thoải dần.
- Với 0.9, lần nào quả bóng cũng nhảy qua điểm thấp nhất mà vẫn tới gần nó hơn. Sau mỗi bước, nó ở đúng độ cao như khi dùng 0.1: cả hai kích thước bước đều rút khoảng cách tới $$w = 3$$ còn 80% so với trước, một bên ở cùng phía, một bên ở phía đối diện.
- Với 1.1, cú nhảy nào cũng đáp xuống chỗ cao hơn cú trước. Với mọi kích thước bước lớn hơn 1, quả bóng đi xa dần khỏi đáy của thung lũng này. Một phần sau sẽ cho thấy giới hạn này từ đâu ra.

Viết thành công thức, một bước là

$$
\theta_{t+1} = \theta_t - \eta \, \nabla_\theta L(\theta_t)
$$

- $$\theta_t$$: toàn bộ tham số sau $$t$$ bước (một vector, có thể có hàng tỉ phần tử).
- $$\nabla_\theta L(\theta_t)$$: gradient, gồm một đạo hàm riêng cho mỗi tham số.
- $$\eta > 0$$ (eta): kích thước bước, trong học máy gọi là **learning rate**. Ta chọn nó trước khi huấn luyện (một **siêu tham số**).

Thuật toán đầy đủ:

1. Chọn giá trị xuất phát $$\theta_0$$: ngẫu nhiên với mạng nơ-ron; với mô hình tuyến tính thì toàn số 0 cũng được.
2. Với $$t = 0, 1, 2, \dots$$: tính $$g_t = \nabla_\theta L(\theta_t)$$ và đặt $$\theta_{t+1} = \theta_t - \eta g_t$$.
3. Dừng khi gradient gần bằng 0, khi loss trên dữ liệu validation (các mẫu không dùng để tính bước đi) không giảm nữa, hoặc khi đã dùng hết thời gian cho phép.

## Vì sao một bước nhỏ luôn có ích {#why-a-small-step-always-helps}

Nhìn đủ gần thì ngọn đồi trơn nào cũng giống một con dốc thẳng. Trên một con dốc thẳng, bước xuống dốc luôn đưa ta xuống thấp hơn. Vì vậy, nếu bước đủ nhỏ để đoạn đồi đó trông gần như thẳng, loss sẽ giảm.

Hãy thử trên thung lũng ở trên, $$L(w) = (w - 3)^2$$, tại $$w = 0$$. Loss là 9 và độ dốc là −6. Với $$\eta = 0.01$$, bước đi dẫn tới $$w = 0.06$$. Một con dốc thẳng sẽ dự đoán loss là $$9 - 6 \times 0.06 = 8.64$$. Giá trị thật là $$(0.06 - 3)^2 = 8.6436$$, gần như bằng nhau.

Tổng quát, gọi $$g = \nabla_\theta L(\theta)$$ là gradient. [[Taylor Expansion|Khai triển Taylor]] bậc nhất thay loss ở gần $$\theta$$ bằng một con dốc thẳng. Với bước $$-\eta g$$, nó cho

$$
L(\theta - \eta g) \approx L(\theta) - \eta \, g^\top g = L(\theta) - \eta \lVert g \rVert^2 .
$$

Bình phương độ dài $$\lVert g \rVert^2$$ là số dương, trừ khi gradient bằng 0. Vậy loss nhỏ đi, miễn là $$\eta$$ đủ nhỏ để xấp xỉ này còn tốt.

Vì sao bước theo $$-g$$ mà không phải một hướng đi xuống nào khác? Một bước $$u$$ có độ dài 1 làm loss trên con dốc thẳng thay đổi một lượng bằng tích vô hướng $$g^\top u$$. Trong mọi vector có độ dài 1, tích vô hướng này nhỏ nhất khi $$u$$ chỉ đúng ngược hướng $$g$$ (bất đẳng thức Cauchy–Schwarz, [[Dot Product and Norms]]). Vậy với cùng một độ dài ngắn, bước theo $$-g$$ làm loss giảm nhiều nhất.

## Bước có thể lớn đến đâu? {#how-big-can-the-step-be}

Giới hạn phụ thuộc vào **độ cong** của loss, tức đạo hàm bậc hai của nó, cho biết độ dốc thay đổi nhanh đến đâu. Lấy thung lũng đơn giản nhất, $$L(w) = \tfrac{a}{2} w^2$$ với $$a > 0$$. Điểm thấp nhất của nó là $$w = 0$$, độ dốc tại $$w$$ là $$aw$$, và độ cong bằng $$a$$ ở mọi nơi. Một bước biến $$w$$ thành $$w - \eta a w = (1 - \eta a)\, w$$. Vậy khoảng cách tới điểm thấp nhất bị nhân với hệ số $$1 - \eta a$$ sau mỗi bước, và có bốn trường hợp:

- $$0 < \eta < 1/a$$: hệ số nằm giữa 0 và 1, và $$w$$ tiến về 0 từ một phía.
- $$\eta = 1/a$$: hệ số bằng 0, và một bước đáp đúng vào điểm cực tiểu.
- $$1/a < \eta < 2/a$$: hệ số nằm giữa −1 và 0. Mỗi bước nhảy sang phía bên kia, nhưng dừng ở chỗ gần 0 hơn.
- $$\eta > 2/a$$: hệ số nhỏ hơn −1. Mỗi bước nhảy sang phía bên kia và dừng ở chỗ xa hơn. Gradient descent (GD) **phân kỳ**.

### Ba kích thước bước trên (w − 3)² {#three-step-sizes-on-w--3}

Quay lại thung lũng của quả bóng, $$L(w) = (w - 3)^2$$, xuất phát từ $$w_0 = 0$$. Đạo hàm là $$L'(w) = 2(w - 3)$$, nên một bước trừ $$2\eta (w - 3)$$ khỏi $$w$$. Đạo hàm bậc hai là 2, nên $$a = 2$$, và giới hạn là $$2/a = 1$$, đúng như quả bóng đã cho thấy.

**η = 0.1** (khoảng cách tới 3 bị nhân với $$1 - 2\eta = 0.8$$ sau mỗi bước):

| bước $$t$$ | $$w_t$$ | gradient $$2(w_t - 3)$$ | loss $$L(w_t)$$ |
|---|---|---|---|
| 0 | 0 | −6 | 9 |
| 1 | 0 − 0.1·(−6) = 0.6 | −4.8 | 5.76 |
| 2 | 0.6 + 0.48 = 1.08 | −3.84 | 3.6864 |
| 3 | 1.464 | −3.072 | 2.3593 |
| 4 | 1.7712 | −2.4576 | 1.5099 |

Mỗi $$w$$ mới bằng $$w$$ cũ trừ 0.1 lần gradient cũ. Mỗi bước loại bỏ 20% khoảng cách còn lại: $$3 - w_t = 3 \cdot 0.8^t$$. Loss là bình phương của khoảng cách này, nên nó bị nhân với $$0.8^2 = 0.64$$ sau mỗi bước.

**η = 0.5** cho hệ số $$1 - 2 \cdot 0.5 = 0$$: chỉ một bước từ 0 đã đáp đúng vào $$w_1 = 0 + 0.5 \cdot 6 = 3$$.

**η = 1.1** cho hệ số $$1 - 2.2 = -1.2$$: $$w$$ đi $$0 \to 6.6 \to -1.32 \to 8.184 \to -3.22$$, còn loss đi $$9 \to 12.96 \to 18.66 \to 26.87 \to 38.70$$. Nó bị nhân với $$1.2^2 = 1.44$$ sau mỗi bước.

## Thung lũng hẹp {#narrow-valleys}

Mô hình thật có nhiều tham số, và loss dốc theo hướng này hơn hướng khác. Một learning rate phải dùng chung cho tất cả các hướng. Lấy cái bát trong Hình 1, $$L = \tfrac12(x^2 + 10y^2)$$, có điểm thấp nhất tại $$(0, 0)$$. Ở đây $$x$$ và $$y$$ là hai tham số. Đạo hàm bậc hai, tức độ cong, là 1 theo $$x$$ và 10 theo $$y$$. Gradient là $$(x, 10y)$$, nên một bước thay đổi mỗi tham số mà không dùng đến tham số kia, và quy tắc ở trên đúng cho từng tham số: một bước nhân $$x$$ với $$1 - \eta$$ và $$y$$ với $$1 - 10\eta$$.

| $$\eta$$ | Hệ số của $$x$$ | Hệ số của $$y$$ | Điều xảy ra |
|---|---|---|---|
| 0.03 | 0.97 | 0.7 | $$y$$ co lại nhanh, $$x$$ rất chậm |
| 0.19 | 0.81 | −0.9 | cả hai đều co lại, và $$y$$ đổi dấu sau mỗi bước |
| 0.21 | 0.79 | −1.1 | $$y$$ tăng sau mỗi bước: GD phân kỳ |

Hướng dốc $$y$$ giới hạn $$\eta$$ lớn được đến đâu: nó phải nhỏ hơn $$2/10 = 0.2$$. Riêng hướng thoải $$x$$ thì cho phép tới 2, nhưng nó phải dùng chung $$\eta$$ nhỏ đó, nên cần nhiều bước.

**Trường hợp tổng quát.** Điều tương tự xảy ra với các loss khác. [[Hessian]] là ma trận gồm mọi đạo hàm bậc hai, và các trị riêng của nó là độ cong theo các hướng vector riêng. Gần một điểm cực tiểu $$\theta^\ast$$ mà ở đó mọi độ cong này đều dương, một loss trơn trông giống một cái bát ([[Taylor Expansion|khai triển Taylor]] bậc hai). Vì vậy chỉ cần xét một cái bát. (Theo một hướng có độ cong bằng 0, hình ảnh này không còn đúng, và ở đó GD có thể chậm hơn nhiều.) Lấy

$$
L(\theta) = \tfrac12 (\theta - \theta^\ast)^\top A\, (\theta - \theta^\ast),
$$

trong đó $$A$$ là Hessian, một ma trận đối xứng có các [[Eigenvalues|trị riêng]] dương $$\lambda_1 \ge \dots \ge \lambda_d > 0$$, mỗi trị riêng ứng với một trong $$d$$ chiều. Trong Hình 1, $$A$$ có 1 và 10 trên đường chéo và $$\theta^\ast = (0, 0)$$. Gradient là $$A(\theta - \theta^\ast)$$.

Các trục của một cái bát như vậy là các vector riêng của $$A$$, và chúng không nhất thiết trùng với trục của các tham số. Dọc theo mỗi trục đó, gradient descent diễn ra đúng như trong thung lũng một tham số ở trên. Theo hướng của vector riêng thứ $$i$$, mỗi bước nhân khoảng cách còn lại với $$1 - \eta\lambda_i$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Vì sao các hướng không ảnh hưởng lẫn nhau</summary>

Theo dõi sai số $$e_t = \theta_t - \theta^\ast$$ qua một bước:

$$
e_{t+1} = e_t - \eta A e_t = (I - \eta A)\, e_t.
$$

Giờ đổi sang hệ tọa độ theo các vector riêng của $$A$$. Viết $$A = Q \Lambda Q^\top$$ với $$Q$$ trực giao và $$\Lambda$$ đường chéo, và đặt $$c_t = Q^\top e_t$$ là sai số đo dọc theo từng vector riêng. Nhân phép cập nhật với $$Q^\top$$ và dùng $$Q^\top Q = I$$:

$$
c_{t+1} = Q^\top (I - \eta Q \Lambda Q^\top)\, Q\, c_t = (I - \eta \Lambda)\, c_t .
$$

$$I - \eta\Lambda$$ là ma trận đường chéo, nên các tọa độ không ảnh hưởng lẫn nhau: dọc theo vector riêng thứ $$i$$, sai số bị nhân với $$1 - \eta\lambda_i$$ sau mỗi bước, đúng như câu chuyện một chiều ở trên với $$a = \lambda_i$$. Sau $$t$$ bước, $$c_{t,i} = (1 - \eta\lambda_i)^t\, c_{0,i}$$.

</details>

**Tính ổn định.** Để khoảng cách co lại theo mọi hướng, mọi hệ số phải nằm giữa −1 và 1, tức là $$\lvert 1 - \eta\lambda_i \rvert < 1$$. Điều này nghĩa là $$\eta < 2/\lambda_i$$ với mọi $$i$$. Giới hạn nhỏ nhất trong số này thuộc về trị riêng lớn nhất, tức hướng dốc nhất:

$$
0 < \eta < \frac{2}{\lambda_{\max}}.
$$

**Tốc độ.** Sau nhiều bước, phần còn lại chủ yếu là sai số theo hướng chậm nhất. Đó là hướng có hệ số lớn nhất về độ lớn, $$\rho(\eta) = \max_i \lvert 1 - \eta\lambda_i \rvert$$ (rho). $$\rho$$ càng nhỏ thì càng nhanh. Hệ số lớn nhất luôn thuộc về hướng thoải nhất hoặc hướng dốc nhất, vì các hệ số khác nằm ở giữa:

- Hướng thoải nhất có hệ số $$1 - \eta\lambda_{\min}$$. Nếu $$\eta$$ nhỏ, nó gần bằng 1, tức là chậm.
- Hướng dốc nhất có hệ số $$1 - \eta\lambda_{\max}$$. Nếu $$\eta$$ lớn hơn $$1/\lambda_{\max}$$, hệ số này âm, các bước nhảy sang phía bên kia, và độ lớn của nó là $$\eta\lambda_{\max} - 1$$. Nó tăng theo $$\eta$$.

Tăng $$\eta$$ làm hệ số thứ nhất nhỏ đi và hệ số thứ hai lớn lên. Số lớn hơn trong hai số đạt giá trị nhỏ nhất khi chúng bằng nhau:

$$
1 - \eta\lambda_{\min} = \eta\lambda_{\max} - 1 \quad\Longrightarrow\quad \eta^\ast = \frac{2}{\lambda_{\min} + \lambda_{\max}}, \qquad \rho^\ast = \frac{\lambda_{\max} - \lambda_{\min}}{\lambda_{\max} + \lambda_{\min}} = \frac{\kappa - 1}{\kappa + 1},
$$

trong đó $$\kappa = \lambda_{\max} / \lambda_{\min}$$ (kappa) là **số điều kiện** (condition number), tỉ số giữa độ cong lớn nhất và nhỏ nhất. Trong Hình 1, các trị riêng là 1 và 10. Vậy learning rate tốt nhất là $$\eta^\ast = 2/11 = 0.18$$, và mỗi bước nhân sai số với $$\rho^\ast = 9/11 = 0.82$$.

Cần bao nhiêu bước để sai số nhỏ đi 1000 lần? Ta cần $$(\rho^\ast)^t = 1/1000$$, nên $$t = \ln 1000 / (-\ln \rho^\ast)$$. Đó là khoảng 34 bước khi $$\kappa = 10$$, khoảng 345 bước khi $$\kappa = 100$$, và khoảng 3,450 bước khi $$\kappa = 1000$$. Số bước tăng tỉ lệ thuận với $$\kappa$$.

Vậy thung lũng dài và hẹp thì chậm, vì mọi hướng phải dùng chung một learning rate. Chuẩn hóa thang đo đặc trưng (feature scaling), trình bày ngay sau đây, làm $$\kappa$$ nhỏ lại. Bài [[Momentum and Adam]] trình bày hai cách khác: **momentum**, tức là đi tiếp một phần của bước trước, và kích thước bước riêng cho từng tham số.

<figure class="nb-fig">
<div class="nb-widget" data-widget="gradient-descent" data-config='{"a":1,"b":10,"lr":0.19,"momentum":0,"steps":40,"play":true,"start":[-4,2.5]}'></div>
<figcaption>Hình 1. Cái bát L = ½(x² + 10y²), với độ cong 1 và 10. Bấm nút Đi từng bước: ở η = 0.19, x co lại theo hệ số 0.81 mỗi bước, nhưng y đổi dấu sau mỗi bước (hệ số −0.9), nên đường đi zig-zag qua lại hai bên thung lũng. Sau đó thử η = 0.03 (hết zig-zag, nhưng x chỉ co theo hệ số 0.97 mỗi bước) và η lớn hơn 0.2 một chút (điểm đi ra ngày càng xa). Thanh trượt thứ hai, momentum, quy định bao nhiêu phần của bước trước được cộng vào bước sau. Ở một η nhỏ, momentum 0.9 giúp đi hết hướng thoải nhanh hơn nhiều. Bấm vào hình để chọn điểm xuất phát khác.</figcaption>
</figure>

Một thung lũng hẹp thường chỉ do đơn vị đo của các đặc trưng. Trong một mô hình tuyến tính, độ cong theo một trọng số là trung bình của bình phương các giá trị đặc trưng, sai khác một hệ số không đổi. Đo cùng một chiều dài bằng milimét thay vì mét thì các giá trị lớn gấp 1000 lần, và độ cong lớn gấp một triệu lần. Vì vậy trước hết hãy **chuẩn hóa** mỗi đặc trưng: trừ trung bình rồi chia cho độ lệch chuẩn của nó. Khi đó mọi đặc trưng có cùng độ phân tán, và $$\kappa$$ thường nhỏ hơn nhiều.

Hình 2 đo điều này trên dữ liệu thật: dự đoán cân nặng của chim cánh cụt từ chiều dài vây và độ dày mỏ bằng [[Linear Regression]]. Sai số bình phương trung bình của một mô hình tuyến tính đúng là một cái bát bậc hai, nên phân tích ở trên đúng mà không cần xấp xỉ.

<figure class="nb-fig">
<img src="/assets/img/notebook/gradient-descent-penguins.png" alt="Ba ô hình cho bài toán hồi quy bình phương tối thiểu dự đoán cân nặng chim cánh cụt từ chiều dài vây và độ dày mỏ. a: các đường đồng mức của loss theo hai trọng số ở đơn vị gốc là những elip dọc dài và mảnh; đường đi của gradient descent từ gốc tọa độ nhảy một bước dài xuống đáy thung lũng rồi bò một đoạn ngắn dọc thung lũng, sau 40 bước vẫn dừng ở khá xa phía dưới điểm cực tiểu (dấu chéo đen). b: sau khi chuẩn hóa đặc trưng, các đường đồng mức là những elip hơi nghiêng; đường đi tới điểm cực tiểu trong khoảng mười bước nhìn thấy được. c: phần loss còn dư (so với cực tiểu), tính tương đối so với lúc bắt đầu, trên thang log theo số bước, tới 300 bước; lần chạy đã chuẩn hóa (xanh dương) giảm xuống dưới 10 mũ trừ 12 trong khoảng 45 bước, còn lần chạy ở đơn vị gốc (đỏ) giảm mạnh một lần rồi đi xuống theo một đường thẳng, chỉ tới khoảng 10 mũ trừ 6 ở bước 300; các đường nét đứt là tốc độ dự đoán, song song với tốc độ đo được." loading="lazy">
<figcaption>Hình 2. Dự đoán cân nặng của 342 con chim cánh cụt từ hai số đo. Hai trục của (a) và (b) là hai trọng số, và các đường cong nối những điểm có loss bằng nhau. (a) Tính bằng milimét, thung lũng dài và hẹp: sau 40 bước, một trọng số chưa đi được một phần ba quãng đường tới giá trị tốt nhất của nó. (b) Khi đầu vào đã chuẩn hóa, đường đi chỉ rẽ một lần và tới điểm cực tiểu trong khoảng mười bước nhìn thấy được. (c) Phần loss còn dư là loss trừ đi giá trị thấp nhất có thể. Đã chuẩn hóa thì nó nhỏ đi một triệu lần trong 21 bước; ở đơn vị gốc phải mất khoảng 300 bước. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Gorman, Williams và Fraser (2014), chim cánh cụt quần đảo Palmer, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Tính trơn và bổ đề giảm dần {#smoothness-and-the-descent-lemma}

Trong một cái bát, độ cong ở đâu cũng như nhau, và nó cho biết $$\eta$$ lớn được đến đâu. Ở hầu hết các loss, độ cong thay đổi từ chỗ này sang chỗ khác. Ta vẫn có được một bảo đảm nếu độ cong không bao giờ vượt quá một số $$\beta$$ (beta) nào đó, theo mọi hướng và tại mọi điểm. (Nhiều sách gọi số này là $$L$$, mà ở đây là loss.)

Một loss như vậy gọi là **$$\beta$$-trơn** (smooth). Điều kiện chính xác nói về hai điểm $$a$$ và $$b$$: gradient tại hai điểm đó khác nhau nhiều nhất bằng $$\beta$$ lần khoảng cách giữa hai điểm, $$\lVert \nabla L(a) - \nabla L(b) \rVert \le \beta \lVert a - b \rVert$$. Chẳng hạn, $$(w - 3)^2$$ có gradient $$2(w - 3)$$. Dịch $$w$$ đi 1 thì nó thay đổi 2, nên $$\beta = 2$$.

Khi đó loss không bao giờ tăng nhanh hơn một cái bát có độ cong $$\beta$$. Bắt đầu tại một điểm $$\theta$$ bất kỳ, với gradient $$g = \nabla L(\theta)$$. Tại mọi điểm $$\theta'$$ khác, loss nhiều nhất bằng con dốc thẳng cộng một số hạng ứng với độ cong lớn nhất được phép:

$$
L(\theta') \le L(\theta) + g^\top (\theta' - \theta) + \frac{\beta}{2}\lVert \theta' - \theta \rVert^2 .
$$

Từ đó chứng minh được: với mọi learning rate $$\eta < 2/\beta$$, bước nào cũng làm loss giảm, trừ khi gradient đã bằng 0. Với $$\eta = 1/\beta$$, mức giảm được bảo đảm là lớn nhất: ít nhất $$\lVert g \rVert^2 / (2\beta)$$. Trong thung lũng $$(w - 3)^2$$ với $$\beta = 2$$, đó là $$\eta = 0.5$$, bước đã đáp đúng điểm thấp nhất. Tại $$w = 0$$, mức giảm được bảo đảm là $$(-6)^2 / 4 = 9$$, tức toàn bộ độ cao.

<details class="nb-more" markdown="1">
<summary markdown="span">Chứng minh, và gradient nhỏ dần nhanh đến đâu</summary>

Thay bước GD $$\theta' = \theta - \eta g$$ vào:

$$
L(\theta - \eta g) \le L(\theta) - \eta \lVert g \rVert^2 + \frac{\beta \eta^2}{2}\lVert g \rVert^2 = L(\theta) - \eta\Big(1 - \frac{\beta\eta}{2}\Big)\lVert g \rVert^2 .
$$

**Bổ đề giảm dần** (descent lemma) này làm cho lập luận Taylor trở nên chặt chẽ. Với $$\eta < 2/\beta$$, biểu thức trong ngoặc dương và mỗi bước đều làm loss giảm; $$\eta = 1/\beta$$ cho mức giảm được bảo đảm lớn nhất, $$\lVert g \rVert^2 / (2\beta)$$. Cộng các mức giảm qua $$T$$ bước (tổng này không thể vượt quá tổng độ cao có thể đi xuống, $$L(\theta_0) - L_{\min}$$) ta được

$$
\min_{t < T} \lVert g_t \rVert^2 \le \frac{2\beta\,\big(L(\theta_0) - L_{\min}\big)}{T}.
$$

</details>

Mỗi bước làm loss giảm một lượng phụ thuộc vào độ dài của gradient. Một loss không bao giờ âm thì không thể giảm mãi, nên sau nhiều bước, gradient buộc phải gần bằng 0. Điều này đúng cả với loss không lồi, như loss của mạng nơ-ron. Nhưng gradient gần bằng 0 không có nghĩa là điểm thấp nhất ở gần. Với loss lồi thì đúng vậy ([[Convexity|tính lồi]]). Với các loss khác, GD cũng có thể đang ở một thung lũng cao hơn, gần một **điểm yên ngựa** (bằng phẳng, nhưng có đường đi xuống theo một hướng nào đó) hoặc trên một vùng phẳng. Ở những mạng có nhiều tham số, điểm yên ngựa và các vùng phẳng, nơi tiến triển chậm, có vẻ là vấn đề lớn hơn so với các thung lũng cao.

## Chọn learning rate {#setting-the-learning-rate}

Trong thực tế, hãy thử các giá trị cách nhau 10 lần: 0.1, 0.01, 0.001 và cứ thế. Nếu loss tăng nhanh, hoặc chương trình báo NaN ("not a number", kết quả của những con số quá lớn đối với máy tính), thì thường là $$\eta$$ quá lớn. Nếu loss hầu như không đổi, có lẽ $$\eta$$ quá nhỏ.

Vì sao không tính luôn giới hạn $$2/\lambda_{\max}$$? Với một cái bát thì được. Nhưng trong một mạng nơ-ron, độ cong thay đổi trong lúc huấn luyện, và nó còn phản ứng lại với $$\eta$$. Các thí nghiệm với GD dùng toàn bộ mẫu huấn luyện ở mỗi bước đã cho thấy điều này. Độ cong lớn nhất $$\lambda_{\max}$$, gọi là **độ sắc** (sharpness), tăng dần trong quá trình huấn luyện cho đến khi ở quanh $$2/\eta$$, đúng ngay giới hạn. Hiện tượng này gọi là **edge of stability** (ranh giới của sự ổn định). Khi đó loss vẫn giảm qua nhiều bước, nhưng có những bước nó tăng. Vì vậy trong thực tế người ta thử vài learning rate. Người ta cũng thay đổi learning rate trong quá trình huấn luyện theo một kế hoạch định sẵn, gọi là **schedule** ([[Stochastic Gradient Descent]]).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Chạy hai bước gradient descent trên $$L(w) = 2(w - 1)^2$$ từ $$w_0 = 3$$ với $$\eta = 0.1$$. Learning rate vượt quá bao nhiêu thì thuật toán phân kỳ?</summary>

Gradient là $$4(w - 1)$$. Tại $$w_0 = 3$$ nó bằng 8, nên $$w_1 = 3 - 0.1 \times 8 = 2.2$$. Tại đó nó bằng $$4 \times 1.2 = 4.8$$, nên $$w_2 = 2.2 - 0.1 \times 4.8 = 1.72$$. Khoảng cách tới cực tiểu ở $$w = 1$$ đi từ 2 xuống 1.2 rồi 0.72: mỗi bước nhân nó với $$1 - 4\eta = 0.6$$. Độ cong (đạo hàm bậc hai) bằng 4, nên gradient descent phân kỳ khi $$\eta > 2/4 = 0.5$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một loss bậc hai có các trị riêng của Hessian là 0.5 và 50. Learning rate ổn định lớn nhất, learning rate cố định tốt nhất, và hệ số thu nhỏ sai số mỗi bước tại learning rate tốt nhất đó là bao nhiêu?</summary>

Hướng dốc nhất giới hạn learning rate: $$\eta < 2/50 = 0.04$$. Learning rate tốt nhất là 2 chia cho tổng của trị riêng nhỏ nhất và lớn nhất, $$\eta^\ast = 2/(0.5 + 50) \approx 0.0396$$. Số điều kiện là $$\kappa = 50/0.5 = 100$$, nên mỗi bước nhân sai số với $$\rho^\ast = (\kappa - 1)/(\kappa + 1) = 99/101 \approx 0.98$$. Cần khoảng 345 bước để sai số giảm 1000 lần (xem [Thung lũng hẹp](#narrow-valleys)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đặc trưng là độ dài tính bằng milimét (giá trị hàng nghìn), đặc trưng kia là một tỉ số từ 0 đến 1. Vì sao gradient descent trên một mô hình tuyến tính lại huấn luyện chậm, và sửa thế nào?</summary>

Một thay đổi nhỏ ở trọng số của đặc trưng milimét bị nhân với các giá trị hàng nghìn, nên nó làm các dự đoán, và cùng với đó là loss, thay đổi rất nhiều. Cùng thay đổi đó ở trọng số kia hầu như không có tác động. Vậy loss rất dốc theo một hướng và rất thoải theo hướng kia, và số điều kiện rất lớn. Learning rate phải đủ nhỏ cho hướng dốc, và khi đó trọng số kia cần rất nhiều bước. Cách sửa là chuẩn hóa các đặc trưng trước. Trong Hình 2, việc này giảm $$\kappa$$ từ 78 xuống 3.8.

</details>

## Tìm hiểu thêm {#learn-more}

- [CS229 lecture notes](https://cs229.stanford.edu/main_notes.pdf): chương linear regression giới thiệu song song batch gradient descent (quy tắc LMS) và stochastic gradient descent.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 7 (Continuous Optimization), mục 7.1 về gradient descent và kích thước bước.
- [Deep Learning book](https://www.deeplearningbook.org/): chương 4 (Numerical Computation) giải thích tối ưu dựa trên gradient, Hessian và số điều kiện.
- [Distill, Why Momentum Really Works](https://distill.pub/2017/momentum/): cả một bài viết tương tác về những cái bát như ở Hình 1.
- [3Blue1Brown, Neural Networks](https://www.3blue1brown.com/topics/neural-networks): chương "Gradient descent, how neural networks learn" cho hình ảnh trực quan.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Gradient descent trên một hàm bậc hai thật: dự đoán cân nặng (kg) của 342 con chim cánh cụt từ chiều dài vây và độ dày mỏ bằng bình phương tối thiểu, đặc trưng đã trừ trung bình, xuất phát từ w = 0, với η = 1/λmax. (a) Tính bằng milimét, chiều dài vây dao động khoảng 14 mm còn độ dày mỏ khoảng 2 mm, nên các trị riêng của Hessian là 198 và 2.5, và κ = 78. Bước đầu tiên xóa sạch sai số theo hướng dốc; sau đó mỗi bước chỉ làm phần còn lại co theo hệ số 1 − 1/κ = 0.987, và sau 40 bước, trọng số của độ dày mỏ mới đi được chưa tới một phần ba quãng đường tới giá trị tối ưu.

(b) Sau khi chuẩn hóa, κ = 3.8 (phần còn lại chỉ đến từ hệ số tương quan −0.58 giữa hai đặc trưng), và đường đi tới điểm cực tiểu rất nhanh.

(c) Phần loss còn dư so với cực tiểu: khi đã chuẩn hóa, nó giảm một triệu lần chỉ trong 21 bước; ở đơn vị gốc, phải mất 300 bước mới xuống tới 1.6 × 10⁻⁶. Độ dốc đo được khớp với tốc độ dự đoán (1 − 1/κ)²ᵗ (nét đứt), một đường thẳng trên thang log này.

</div>
