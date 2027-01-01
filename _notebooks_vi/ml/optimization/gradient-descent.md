---
title: Gradient Descent
updated: 2027-01-01
order: 2
tags: [optimization]
aliases: [GD]
---

> **Vì sao quan trọng?** Huấn luyện một mô hình nghĩa là tìm các tham số làm cho loss nhỏ, và với gần như mọi mô hình đáng quan tâm, không có công thức nào cho ra đáp án. Gradient descent (hạ gradient) là cách làm dùng được cho mọi trường hợp như vậy: bắt đầu từ đâu đó, tính xem hướng nào đi xuống dốc, bước một bước nhỏ, rồi lặp lại. Mọi mạng nơ-ron bạn sẽ gặp đều được huấn luyện bằng một phiên bản nào đó của nó.

**Cần biết trước:** [[Derivatives]] · [[Gradients]] · [[Loss Functions]] · [[Linear Regression]]<br>**Đọc tiếp:** [[Stochastic Gradient Descent]] · [[Momentum and Adam]] · [[Convexity]] · [[Backpropagation]]
{: .nb-path}

## Đi xuống dốc {#walking-downhill}

Bạn đang đứng trên một sườn đồi đầy sương mù và muốn xuống tới đáy thung lũng. Bạn không nhìn thấy thung lũng, nhưng cảm nhận được độ dốc dưới chân. Kế hoạch hợp lý: quay mặt về hướng dốc xuống nhất, bước một bước, cảm nhận lại độ dốc, rồi lặp lại.

Loss $$L(\theta)$$ là độ cao của ngọn đồi, các tham số $$\theta$$ là vị trí của bạn, và [[Gradient]] $$\nabla_\theta L$$ chỉ thẳng *lên dốc*. Vì vậy bạn bước theo hướng $$-\nabla_\theta L$$. Quyết định thực sự duy nhất là **kích thước bước**: bước quá nhỏ thì phí thời gian, bước quá lớn thì vọt qua thung lũng và đáp xuống chỗ còn cao hơn ở sườn bên kia.

Trong thung lũng dưới đây, bước 0.1 thì chậm, còn 0.5 đáp đúng điểm thấp nhất. Vậy 0.9 sẽ ra sao: văng ra khỏi thung lũng, hay vẫn tới nơi?

<figure class="nb-fig">
<div class="nb-widget" data-widget="valley" data-config='{"lr":0.1}'></div>
<figcaption>Một quả bóng trong thung lũng L(w) = (w − 3)², xuất phát tại w = 0. Mỗi bước bằng kích thước bước nhân với độ dốc ngay dưới quả bóng. Chọn một kích thước bước, rồi bấm nút Đi xuống dốc.</figcaption>
</figure>

Bạn thấy gì?

- Gần đáy, các bước tự ngắn lại, vì độ dốc thoải dần. Không ai phải hãm quả bóng lại.
- Với 0.9, lần nào quả bóng cũng nhảy qua điểm thấp nhất mà vẫn tới nơi. Sau mỗi bước, nó ở đúng độ cao như khi dùng 0.1.
- Với 1.1, cú nhảy nào cũng đáp xuống chỗ cao hơn cú trước. Khi bước lớn hơn 1 thì không thể nào xuống được thung lũng này.

Lặp lại cho đến khi loss không giảm được nữa:

$$
\theta_{t+1} = \theta_t - \eta \, \nabla_\theta L(\theta_t)
$$

- $$\theta_t$$: toàn bộ tham số sau $$t$$ bước (một vector, có thể có hàng tỷ phần tử).
- $$\nabla_\theta L(\theta_t)$$: gradient, gồm một đạo hàm riêng cho mỗi tham số.
- $$\eta > 0$$: **learning rate** (kích thước bước), siêu tham số quan trọng nhất trong deep learning.

Thuật toán đầy đủ:

1. Khởi tạo $$\theta_0$$ (ngẫu nhiên với mạng nơ-ron; với mô hình tuyến tính thì toàn số 0 cũng được).
2. Với $$t = 0, 1, 2, \dots$$: tính $$g_t = \nabla_\theta L(\theta_t)$$ và đặt $$\theta_{t+1} = \theta_t - \eta g_t$$.
3. Dừng khi $$\lVert g_t \rVert$$ rất nhỏ, khi loss trên tập validation không giảm nữa, hoặc khi hết ngân sách tính toán.

## Vì sao một bước nhỏ luôn có ích {#why-a-small-step-always-helps}

Nhìn đủ gần thì ngọn đồi trơn nào cũng giống một con dốc thẳng. Trên một con dốc thẳng, bước xuống dốc luôn đưa ta xuống thấp hơn. Vì vậy, chỉ cần bước đủ nhỏ để đoạn đồi đó trông như thẳng, loss chắc chắn giảm.

[[Taylor Expansion|Khai triển Taylor]] bậc nhất quanh $$\theta$$ với bước $$-\eta g$$, trong đó $$g = \nabla_\theta L(\theta)$$, cho ta

$$
L(\theta - \eta g) \approx L(\theta) - \eta \, g^\top g = L(\theta) - \eta \lVert g \rVert^2 ,
$$

giá trị này nhỏ hơn $$L(\theta)$$ mỗi khi $$g \neq 0$$ và $$\eta$$ đủ nhỏ để xấp xỉ tuyến tính còn đúng. Theo bất đẳng thức Cauchy–Schwarz (xem [[Dot Product and Norms]]), $$-g$$ là hướng mà một bước có độ dài đơn vị làm $$L$$ giảm nhanh nhất.

## Bước có thể lớn đến đâu? {#how-big-can-the-step-be}

Xét hàm bậc hai một chiều $$L(w) = \tfrac{a}{2} w^2$$ với độ cong $$a > 0$$. Phép cập nhật là $$w \leftarrow w - \eta a w = (1 - \eta a)\, w$$, nên sai số bị nhân với $$1 - \eta a$$ sau mỗi bước:

- $$0 < \eta < 1/a$$: sai số giảm đều; $$\eta = 1/a$$: đáp đúng vào điểm cực tiểu chỉ sau một bước;
- $$1/a < \eta < 2/a$$: vọt quá và dao động, nhưng vẫn hội tụ;
- $$\eta > 2/a$$: sai số tăng sau mỗi bước, nên GD **phân kỳ**.

### Ba kích thước bước trên (w − 3)² {#three-step-sizes-on-w--3}

Tìm cực tiểu của $$L(w) = (w - 3)^2$$ bắt đầu từ $$w_0 = 0$$. Đạo hàm là $$L'(w) = 2(w - 3)$$, nên phép cập nhật là $$w \leftarrow w - 2\eta (w - 3)$$. Độ cong là $$a = 2$$, nên ta kỳ vọng hội tụ khi $$\eta < 2/a = 1$$.

**η = 0.1** (khoảng cách tới 3 bị nhân với $$1 - 2\eta = 0.8$$ sau mỗi bước):

| bước $$t$$ | $$w_t$$ | gradient $$2(w_t - 3)$$ | loss $$L(w_t)$$ |
|---|---|---|---|
| 0 | 0 | −6 | 9 |
| 1 | 0 − 0.1·(−6) = 0.6 | −4.8 | 5.76 |
| 2 | 0.6 + 0.48 = 1.08 | −3.84 | 3.6864 |
| 3 | 1.464 | −3.072 | 2.3593 |
| 4 | 1.7712 | −2.4576 | 1.5099 |

Mỗi bước loại bỏ cùng một tỷ lệ của phần sai số còn lại: $$3 - w_t = 3 \cdot 0.8^t$$, nên loss giảm theo hệ số $$0.64$$ sau mỗi bước.

**η = 0.5** cho hệ số $$1 - 2 \cdot 0.5 = 0$$: chỉ một bước từ 0 đã đáp đúng vào $$w_1 = 0 + 0.5 \cdot 6 = 3$$.

**η = 1.1** cho hệ số $$1 - 2.2 = -1.2$$: $$w$$ đi $$0 \to 6.6 \to -1.32 \to 8.184 \to -3.22$$, còn loss đi $$9 \to 12.96 \to 18.66 \to 26.87 \to 38.70$$. Bước quá lớn làm mọi thứ tệ hơn sau mỗi lần.

## Thung lũng hẹp {#narrow-valleys}

Mô hình thật có nhiều tham số, và loss dốc theo hướng này hơn hướng khác. Một learning rate phải dùng chung cho tất cả các hướng. Lấy cái bát trong Hình 1, $$L = \tfrac12(x^2 + 10y^2)$$, có độ cong 1 theo $$x$$ và 10 theo $$y$$. Theo quy tắc một chiều, mỗi bước nhân $$x$$ với $$1 - \eta$$ và $$y$$ với $$1 - 10\eta$$:

| $$\eta$$ | Hệ số của $$x$$ | Hệ số của $$y$$ | Điều xảy ra |
|---|---|---|---|
| 0.03 | 0.97 | 0.7 | $$y$$ co lại nhanh, $$x$$ bò rất chậm |
| 0.19 | 0.81 | −0.9 | cả hai đều co lại, và $$y$$ đổi dấu sau mỗi bước |
| 0.21 | 0.79 | −1.1 | $$y$$ tăng sau mỗi bước: GD phân kỳ |

Hướng dốc giới hạn $$\eta$$ lớn được đến đâu, và khi đó hướng thoải phải chờ.

**Trường hợp tổng quát.** Gần một điểm cực tiểu $$\theta^\ast$$ mà ở đó mọi trị riêng của Hessian đều dương, một hàm loss trơn trông giống một cái bát bậc hai ([[Taylor Expansion|khai triển Taylor]] bậc hai), nên trường hợp bậc hai cho ta biết GD hành xử thế nào ở đó. (Theo một hướng có trị riêng bằng 0, các số hạng bậc cao hơn mới quyết định, và GD có thể chậm hơn nhiều.) Lấy

$$
L(\theta) = \tfrac12 (\theta - \theta^\ast)^\top A\, (\theta - \theta^\ast),
$$

trong đó $$A$$ là [[Hessian]], đối xứng và có các [[Eigenvalues|trị riêng]] dương $$\lambda_1 \ge \dots \ge \lambda_d > 0$$. Gradient là $$A(\theta - \theta^\ast)$$.

Ta có thể cắt cái bát này theo các trục của chính nó, tức các vector riêng của $$A$$, và dọc theo mỗi trục, gradient descent diễn ra đúng như trong thung lũng một chiều ở trên. Theo hướng thứ $$i$$, mỗi bước nhân khoảng cách còn lại với $$1 - \eta\lambda_i$$.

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

**Tính ổn định.** Mọi hệ số đều phải thỏa $$\lvert 1 - \eta\lambda_i \rvert < 1$$, và điều kiện khắt khe nhất đến từ hướng dốc nhất:

$$
0 < \eta < \frac{2}{\lambda_{\max}}.
$$

**Tốc độ.** Hướng chậm nhất quyết định nhịp độ. Hệ số của nó là hệ số có độ lớn lớn nhất, $$\rho(\eta) = \max_i \lvert 1 - \eta\lambda_i \rvert$$. Chỉ hai hướng ở hai đầu là quan trọng:

- Hướng thoải nhất có hệ số $$1 - \eta\lambda_{\min}$$, gần bằng 1 (chậm) nếu $$\eta$$ nhỏ.
- Hướng dốc nhất bị vọt quá, và hệ số của nó có độ lớn $$\eta\lambda_{\max} - 1$$, lớn nếu $$\eta$$ lớn.

Tăng $$\eta$$ làm hệ số thứ nhất tốt lên và hệ số thứ hai xấu đi, nên $$\eta$$ tốt nhất làm cho chúng bằng nhau:

$$
1 - \eta\lambda_{\min} = \eta\lambda_{\max} - 1 \quad\Longrightarrow\quad \eta^\ast = \frac{2}{\lambda_{\min} + \lambda_{\max}}, \qquad \rho^\ast = \frac{\lambda_{\max} - \lambda_{\min}}{\lambda_{\max} + \lambda_{\min}} = \frac{\kappa - 1}{\kappa + 1},
$$

trong đó $$\kappa = \lambda_{\max} / \lambda_{\min}$$ là **số điều kiện** (condition number). Trong Hình 1, $$\lambda = 1$$ và $$10$$, nên $$\eta^\ast = 2/11 = 0.18$$ và sai số co lại theo hệ số $$\rho^\ast = 9/11 = 0.82$$ sau mỗi bước.

Để giảm sai số đi 1000 lần cần khoảng 34 bước khi $$\kappa = 10$$, khoảng 345 bước khi $$\kappa = 100$$, và khoảng 3,450 bước khi $$\kappa = 1000$$: số bước tăng tỷ lệ thuận với $$\kappa$$.

Vậy thung lũng dài và hẹp thì chậm, vì mọi hướng phải dùng chung một learning rate. Chuẩn hóa thang đo đặc trưng (feature scaling, ở bên dưới) làm $$\kappa$$ nhỏ lại. Bài [[Momentum and Adam]] trình bày hai cách khác: momentum, và kích thước bước riêng cho từng tham số.

<figure class="nb-fig">
<div class="nb-widget" data-widget="gradient-descent" data-config='{"a":1,"b":10,"lr":0.19,"momentum":0,"steps":40,"play":true,"start":[-4,2.5]}'></div>
<figcaption>Hình 1. Cái bát L = ½(x² + 10y²), với độ cong 1 và 10. Bấm nút Đi từng bước: ở η = 0.19, x co lại theo hệ số 0.81 mỗi bước, nhưng y đổi dấu sau mỗi bước (hệ số −0.9) và đi zig-zag qua lại hai bên thung lũng. Sau đó thử η = 0.03 (hết zig-zag, nhưng x bò rất chậm, với hệ số 0.97) và η lớn hơn 0.2 một chút (nó văng ra xa). Ở một η nhỏ, momentum 0.9 giúp đi hết hướng thoải nhanh hơn nhiều. Bấm vào hình để chọn điểm xuất phát khác.</figcaption>
</figure>

Đây cũng là lý do chuẩn hóa thang đo đặc trưng lại quan trọng. Nếu một đặc trưng đo bằng mét còn đặc trưng khác đo bằng milimét, mặt loss sẽ là một thung lũng rất hẹp ($$\kappa$$ khổng lồ). Hãy chuẩn hóa đầu vào trước.

Hình 2 đo hiện tượng này trên một bài toán bình phương tối thiểu thật, nơi loss đúng là hàm bậc hai và phân tích ở trên áp dụng được mà không cần xấp xỉ.

<figure class="nb-fig">
<img src="/assets/img/notebook/gradient-descent-penguins.png" alt="Ba ô hình cho bài toán hồi quy bình phương tối thiểu dự đoán cân nặng chim cánh cụt từ chiều dài vây và độ dày mỏ. a: các đường đồng mức của loss theo hai trọng số ở đơn vị gốc là những elip dọc dài và mảnh; đường đi của gradient descent từ gốc tọa độ nhảy một bước dài xuống đáy thung lũng rồi bò một đoạn ngắn dọc thung lũng, sau 40 bước vẫn dừng ở khá xa phía dưới điểm cực tiểu (dấu chéo đen). b: sau khi chuẩn hóa đặc trưng, các đường đồng mức là những elip hơi nghiêng; đường đi tới điểm cực tiểu trong khoảng mười bước nhìn thấy được. c: phần loss còn dư (so với cực tiểu), tính tương đối so với lúc bắt đầu, trên thang log theo số bước, tới 300 bước; lần chạy đã chuẩn hóa (xanh) giảm xuống dưới 10 mũ trừ 12 trong khoảng 45 bước, còn lần chạy ở đơn vị gốc (đỏ) giảm mạnh một lần rồi đi xuống theo một đường thẳng, chỉ tới khoảng 10 mũ trừ 6 ở bước 300; các đường nét đứt là tốc độ dự đoán, song song với tốc độ đo được." loading="lazy">
<figcaption>Hình 2. Dự đoán cân nặng của 342 con chim cánh cụt từ hai số đo. (a) Tính bằng milimét, thung lũng dài và hẹp: sau 40 bước, một trọng số vẫn chưa đi được một phần ba quãng đường. (b) Khi đầu vào đã chuẩn hóa, đường đi chỉ rẽ một lần và tới điểm cực tiểu trong khoảng mười bước nhìn thấy được. (c) Đã chuẩn hóa thì phần loss còn dư giảm một triệu lần trong 21 bước; ở đơn vị gốc phải mất khoảng 300 bước. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Gorman, Williams và Fraser (2014), chim cánh cụt quần đảo Palmer, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Tính trơn và bổ đề giảm dần {#smoothness-and-the-descent-lemma}

Với hàm bậc hai, độ cong ở đâu cũng như nhau, và nó cho biết $$\eta$$ lớn được đến đâu. Ở một hàm loss thực tế, độ cong thay đổi từ chỗ này sang chỗ khác. Ta vẫn có được một bảo đảm nếu độ cong không bao giờ vượt quá một giá trị $$\beta$$ nào đó (trong tài liệu thường viết là $$L$$).

Một loss như vậy gọi là **$$\beta$$-trơn** (smooth). Nói chính xác, gradient của nó thay đổi nhanh nhất chỉ gấp $$\beta$$ lần tốc độ thay đổi của $$\theta$$: $$\lVert \nabla L(a) - \nabla L(b) \rVert \le \beta \lVert a - b \rVert$$. Chẳng hạn, $$(w - 3)^2$$ có gradient $$2(w - 3)$$, nên $$\beta = 2$$.

Khi đó, quanh bất kỳ điểm $$\theta$$ nào, loss luôn nằm dưới một hàm bậc hai, với $$g = \nabla L(\theta)$$:

$$
L(\theta') \le L(\theta) + g^\top (\theta' - \theta) + \frac{\beta}{2}\lVert \theta' - \theta \rVert^2 .
$$

Chừng đó là đủ để có một bảo đảm. Với mọi kích thước bước $$\eta < 2/\beta$$, bước **nào** cũng làm loss giảm, trừ khi mặt đất đã bằng phẳng. Lựa chọn an toàn nhất là $$\eta = 1/\beta$$, vì nó cho mức giảm được bảo đảm lớn nhất.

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

Loss không thể giảm mãi, nên qua nhiều bước, gradient buộc phải trở nên nhỏ. Điều này đúng cả với loss không lồi: GD luôn tới được một điểm bằng phẳng. Còn điểm đó có phải cực tiểu toàn cục hay không thì cần thêm điều kiện, chẳng hạn [[Convexity|tính lồi]]. Với mạng nơ-ron, GD tìm ra *một* điểm thấp, chứ không phải điểm *thấp nhất*; trong không gian nhiều chiều, điểm yên ngựa và các vùng phẳng là vấn đề thực tế lớn hơn so với các cực tiểu cục bộ tồi.

## Chọn learning rate {#setting-the-learning-rate}

Trong thực tế, hãy thử các giá trị theo thang log (1e-1, 1e-2, 1e-3, ...). Nếu loss bùng nổ hoặc thành NaN thì thường là $$\eta$$ quá lớn. Nếu loss gần như không nhúc nhích thì $$\eta$$ quá nhỏ.

Vì sao không tính luôn giới hạn $$2/\lambda_{\max}$$? Trong deep learning, độ cong không cố định. Người ta đã quan sát thấy GD trên toàn bộ dữ liệu (full-batch) với mạng nơ-ron làm tăng độ cong lớn nhất $$\lambda_{\max}$$, gọi là **độ sắc (sharpness)**, cho đến khi nó dao động quanh $$2/\eta$$. Hiện tượng này gọi là **edge of stability** (bờ ổn định): loss vẫn giảm, nhưng không giảm ở mọi bước. Đây là một lý do khiến learning rate được tìm bằng cách thử vài giá trị, và được thay đổi trong quá trình huấn luyện theo một lịch trình (schedule) ([[Stochastic Gradient Descent]]).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Chạy hai bước gradient descent trên $$L(w) = 2(w - 1)^2$$ từ $$w_0 = 3$$ với $$\eta = 0.1$$. Learning rate vượt quá bao nhiêu thì thuật toán phân kỳ?</summary>

Gradient là $$4(w - 1)$$. Bước 1: $$w_1 = 3 - 0.1 \times 8 = 2.2$$; bước 2: $$w_2 = 2.2 - 0.1 \times 4.8 = 1.72$$. Khoảng cách tới 1 bị nhân với $$1 - 4\eta = 0.6$$ sau mỗi bước. Độ cong bằng 4, nên thuật toán phân kỳ khi $$\eta > 2/4 = 0.5$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một loss bậc hai có các trị riêng của Hessian là 0.5 và 50. Learning rate ổn định lớn nhất, learning rate cố định tốt nhất, và hệ số thu nhỏ sai số mỗi bước tại learning rate tốt nhất đó là bao nhiêu?</summary>

Điều kiện ổn định là $$\eta < 2/50 = 0.04$$. Learning rate tốt nhất là $$\eta^\ast = 2/(0.5 + 50) \approx 0.0396$$, cho $$\rho^\ast = (\kappa - 1)/(\kappa + 1) = 99/101 \approx 0.98$$ với $$\kappa = 100$$: cần khoảng 345 bước để sai số giảm 1000 lần (xem [Thung lũng hẹp](#narrow-valleys)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đặc trưng là độ dài tính bằng milimét (giá trị hàng nghìn), đặc trưng kia là một tỉ số từ 0 đến 1. Vì sao gradient descent trên một mô hình tuyến tính lại huấn luyện chậm, và sửa thế nào?</summary>

Loss cong dốc hơn nhiều theo trọng số của đặc trưng có giá trị lớn, nên số điều kiện của Hessian rất lớn: learning rate phải đủ nhỏ cho hướng dốc, rồi lại bò rất chậm theo hướng phẳng. Hãy chuẩn hóa các đặc trưng trước; Hình 2 cho thấy $$\kappa$$ giảm từ 78 xuống 3.8.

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
