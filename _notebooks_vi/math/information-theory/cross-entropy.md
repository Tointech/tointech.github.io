---
title: Cross-Entropy and KL Divergence
updated: 2027-01-02
order: 2
tags: [information-theory]
aliases: [Cross-Entropy, KL Divergence]
parents: [Loss Functions]
---

> **Vì sao quan trọng?** Cross-entropy là hàm mất mát tiêu chuẩn cho bài toán phân loại và mô hình ngôn ngữ. Nó chấm điểm mức độ khớp giữa các xác suất dự đoán và điều thật sự xảy ra. KL divergence là phần đo hai phân phối cách nhau bao xa. Nó cũng được dùng riêng, ví dụ để giữ cho một mô hình ngôn ngữ không đi xa phiên bản trước của chính nó khi huấn luyện.

**Cần biết trước:** [[Entropy]] · [[Maximum Likelihood and MAP Estimation]]<br>**Đọc tiếp:** [[Mutual Information]] · [[Logistic Regression]] · [[Softmax]] · [[Language Models]] · [[Autoencoders and VAEs]] · [[Loss Functions]] · [[Knowledge Distillation]]
{: .nb-path}

## Độ bất ngờ khi tin sai {#surprise-under-the-wrong-belief}

Lấy một đồng xu ra ngửa 90% số lần. Người biết điều này bị bất ngờ trung bình 0.47 bit mỗi lần tung, đúng bằng entropy của đồng xu. Còn bạn tin đồng xu cân đối, nên với bạn cả hai mặt đều có xác suất 1/2, và lần tung nào cũng làm bạn bất ngờ $$-\log_2 \tfrac12 = 1$$ bit, dù ra mặt nào. Niềm tin sai khiến bạn tốn thêm khoảng $$1 - 0.47 = 0.53$$ bit mỗi lần tung.

Nói chung, giả sử các kết quả thật ra đến từ một phân phối $$p$$, nhưng bạn lại *tin* rằng chúng đến từ $$q$$. Khi $$x$$ xảy ra, độ bất ngờ của bạn là $$-\log q(x)$$, và $$x$$ xảy ra với xác suất $$p(x)$$. Độ bất ngờ trung bình của bạn gọi là **cross-entropy** $$H(p, q)$$. Nó không bao giờ thấp hơn entropy $$H(p)$$, tức độ bất ngờ trung bình của người biết các xác suất thật. Chứng minh nằm [ở phần dưới](#why-kl-is-never-negative).

Phần chi phí thêm đó là **KL divergence**: $$\mathrm{KL}(p \,\Vert\, q) = H(p, q) - H(p)$$. Nó chỉ bằng 0 khi $$q = p$$.

Khi bạn huấn luyện một bộ phân loại, $$p$$ là đáp án đúng và $$q$$ là dự đoán của mô hình. Với một bức ảnh mèo và các lớp (mèo, chó, chim), $$p = (1, 0, 0)$$. Đây gọi là nhãn **one-hot**: 1 cho lớp đúng và 0 cho mọi lớp khác. Dự đoán có thể là $$q = (0.7, 0.2, 0.1)$$. Quá trình huấn luyện thay đổi mô hình để cross-entropy nhỏ đi, và điều này đưa $$q$$ lại gần $$p$$ hơn.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/cross-entropy.svg" alt="" width="120" height="84">
<div markdown="1">

**Cái giá của một niềm tin sai.** Các cột xanh dương là điều thật sự xảy ra, $$p$$. Các cột cam là điều bạn tin, $$q$$. Cái giá phải trả thêm thay đổi thế nào khi niềm tin tiến dần về sự thật? Và nếu đổi chỗ hai bên, cái giá có như cũ không?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="divergence" data-config='{"labels":["A","B","C"],"p":[0.5,0.25,0.25],"q":[0.25,0.25,0.5],"play":true}'></div>
<figcaption>Bấm nút để chạy: niềm tin q tiến về sự thật p, và KL(p ‖ q) giảm từ 0.25 bit xuống 0. Dưới mỗi kết quả là số hạng p·log₂(p/q) của nó, và KL là tổng của ba số hạng. Lúc đầu q cho A quá ít (+0.50) và cho C quá nhiều (−0.25). Sau đó hãy tự kéo các cột.</figcaption>
</figure>

Bạn thấy gì?

- **Cái giá không bao giờ âm.** Kéo các cột thế nào thì KL cũng không xuống dưới 0.
- **Nó chỉ bằng 0 khi hai nhóm cột bằng nhau.**
- **Tin rằng xác suất đúng bằng 0 là trường hợp tệ nhất.** Kéo một cột cam về 0 trong khi cột xanh dương của nó dương, cái giá trở thành vô hạn. Khi đó mỗi lần kết quả này xảy ra, bạn bất ngờ đến vô hạn.
- **Đổi chỗ hai bên cho một cái giá khác.** KL(p ‖ q) và KL(q ‖ p) tình cờ bằng nhau lúc đầu. Kéo một cột thì chúng trở nên khác nhau.

## Cross-entropy = entropy + KL {#cross-entropy--entropy--kl}

Với hai phân phối $$p$$ (thật) và $$q$$ (mô hình) trên cùng một tập kết quả:

$$
H(p, q) = -\sum_x p(x) \log q(x), \qquad
\mathrm{KL}(p \,\Vert\, q) = \sum_x p(x) \log \frac{p(x)}{q(x)} = H(p, q) - H(p).
$$

Để thấy đẳng thức cuối, hãy tách log của tỉ số thành hiệu của hai độ bất ngờ, $$\log \frac{p(x)}{q(x)} = -\log q(x) - \big(-\log p(x)\big)$$. Rồi lấy trung bình cả hai với trọng số $$p(x)$$: phần đầu cho $$H(p, q)$$ và phần sau cho $$H(p)$$. Bài [[Entropy]] đã cho thấy độ bất ngờ cũng là độ dài của từ mã tốt nhất cho một kết quả. Nói theo cách đó, $$H(p)$$ là độ dài trung bình với bộ mã tốt nhất cho $$p$$, $$H(p, q)$$ là độ dài trung bình với bộ mã được thiết kế cho $$q$$, và KL là số bit bị lãng phí cho mỗi kết quả.

- $$\mathrm{KL}(p \,\Vert\, q) \ge 0$$, dấu bằng chỉ xảy ra khi $$p = q$$ (bất đẳng thức Gibbs, chứng minh bên dưới).
- **Không đối xứng:** nói chung $$\mathrm{KL}(p \,\Vert\, q) \ne \mathrm{KL}(q \,\Vert\, p)$$, nên nó không giống khoảng cách giữa hai thành phố, vốn bằng nhau theo cả hai chiều.
- Nếu $$q(x) = 0$$ ở chỗ $$p(x) > 0$$, KL bằng vô cùng, vì $$-\log q(x)$$ bằng vô cùng. Vậy một mô hình không bao giờ nên gán xác suất 0 cho một điều có thể xảy ra.
- Mô hình thay đổi được $$q$$ nhưng không thay đổi được $$p$$, nên $$H(p)$$ là một hằng số. Vì vậy **$$q$$ có cross-entropy nhỏ nhất cũng là $$q$$ có KL nhỏ nhất**.

### Tính tay với ba kết quả {#three-outcomes-by-hand}

**Điểm xuất phát của widget, tính bằng bit.** $$p = (0.5, 0.25, 0.25)$$, $$q = (0.25, 0.25, 0.5)$$.

1. Entropy: $$H(p) = 0.5 \cdot 1 + 0.25 \cdot 2 + 0.25 \cdot 2 = 1.5$$ bit.
2. Cross-entropy, tính bằng bit:

   $$
   \begin{aligned}
   H(p, q) &= -[0.5 \log_2 0.25 + 0.25 \log_2 0.25 + 0.25 \log_2 0.5] \\
   &= 0.5 \cdot 2 + 0.25 \cdot 2 + 0.25 \cdot 1 = 1.75.
   \end{aligned}
   $$

3. KL: $$1.75 - 1.5 = 0.25$$ bit. Tính trực tiếp, với các tỉ số $$p/q$$ bằng 2, 1 và 0.5: $$0.5 \log_2 2 + 0.25 \log_2 1 + 0.25 \log_2 0.5 = 0.5 + 0 - 0.25 = 0.25$$. ✓

Từng số hạng có thể âm (kết quả C ở trên), nhưng tổng thì không bao giờ âm. Vì sao?

### Vì sao KL không bao giờ âm {#why-kl-is-never-negative}

Cả $$p$$ và $$q$$ đều có tổng bằng 1. Vì vậy nếu $$q$$ cho một kết quả quá nhiều, nó phải cho một kết quả khác quá ít. Trong ví dụ, $$q$$ cho C thừa 0.25 và cho A thiếu 0.25. Khi đó C làm bạn bất ngờ ít hơn mức đúng, và điều này tiết kiệm trung bình 0.25 bit. A làm bạn bất ngờ nhiều hơn, và điều này tốn 0.5 bit. Phần tốn thêm luôn lớn hơn phần tiết kiệm, do hình dạng của logarit: đường cong của nó uốn xuống và không bao giờ vượt lên trên tiếp tuyến.

<details class="nb-more" markdown="1">
<summary markdown="span">Chứng minh</summary>

Chứng minh chỉ cần một tính chất của logarit tự nhiên: $$\ln t \le t - 1$$ với mọi $$t > 0$$, dấu bằng chỉ xảy ra tại $$t = 1$$ (đường thẳng $$t - 1$$ tiếp xúc với $$\ln t$$ tại $$t = 1$$, và $$\ln$$ là hàm lõm, nên nó luôn nằm dưới tiếp tuyến của mình). Áp dụng với $$t = q(x)/p(x)$$, lấy tổng trên các kết quả có $$p(x) > 0$$:

$$
-\mathrm{KL}(p \,\Vert\, q) = \sum_x p(x) \ln \frac{q(x)}{p(x)}
\;\le\; \sum_x p(x) \left( \frac{q(x)}{p(x)} - 1 \right)
$$

$$
= \sum_{x:\, p(x) > 0} q(x) \; - \; \sum_x p(x) \;\le\; 1 - 1 = 0 .
$$

Vậy $$\mathrm{KL}(p \,\Vert\, q) \ge 0$$. Dấu bằng cần $$t = 1$$ ở mọi số hạng, tức là $$q(x) = p(x)$$ ở mọi chỗ có $$p(x) > 0$$, và (vì cả hai đều có tổng bằng 1) điều đó nghĩa là $$q = p$$. Từ đây suy ra hai điều: $$H(p, q) \ge H(p)$$, và phân phối đều có entropy lớn nhất (đã chỉ ra trong [[Entropy]]).

</details>

## Cross-entropy làm hàm mất mát khi huấn luyện {#cross-entropy-as-a-training-loss}

### Phân loại với nhãn one-hot {#classification-with-one-hot-labels}

Với một nhãn one-hot, $$p$$ bằng 1 ở lớp đúng $$y$$ và bằng 0 ở mọi lớp khác. Mọi số hạng của tổng có $$p(x) = 0$$ đều biến mất, và chỉ còn một số hạng:

$$
H(p, q) = -\log q(y),
$$

tức là âm log của xác suất mà mô hình gán cho đáp án đúng. Đây chính là NLL (negative log-likelihood) trong [[Maximum Likelihood Estimation]]. Với hai lớp, 1 và 0, viết $$\hat y = q(1)$$ cho xác suất dự đoán của lớp 1. Khi đó loss là $$-\log \hat y$$ nếu $$y = 1$$ và $$-\log(1 - \hat y)$$ nếu $$y = 0$$. Gộp cả hai trường hợp, ta viết thành **binary cross-entropy** $$-\big[y \log \hat y + (1 - y)\log(1 - \hat y)\big]$$, trong đó hệ số $$y$$ hoặc $$1 - y$$ tắt đi một trong hai số hạng. Một nhãn one-hot là chắc chắn, nên $$H(p) = 0$$, và ở đây cross-entropy và KL là cùng một con số.

Tính bằng nat, khi lớp đúng là "mèo":

- Mô hình cho xác suất mèo 0.7: loss $$= -\ln 0.7 \approx 0.357$$.
- Mô hình cho xác suất mèo 0.1: loss $$= -\ln 0.1 \approx 2.303$$.
- Mô hình cho xác suất mèo 0.001: loss $$= -\ln 0.001 \approx 6.91$$. Vậy một mô hình gần như chắc chắn vào một đáp án sai chịu loss lớn gấp khoảng 19 lần trường hợp đầu.

Một mô hình cho mỗi lớp trong 10 lớp xác suất 0.1 có loss $$-\ln 0.1 = \ln 10 \approx 2.30$$. Đây là một phép kiểm tra hữu ích: trước khi huấn luyện, một mô hình 10 lớp chưa biết gì, nên loss của nó phải gần 2.30.

Loss không phải là accuracy, tức tỉ lệ câu trả lời đúng. Nếu xác suất của đáp án đúng đi từ 0.7 lên 0.9 thì câu trả lời đúng cả trước lẫn sau, nên accuracy không đổi, nhưng loss giảm từ 0.357 xuống 0.105. Và nếu một câu trả lời sai trở nên tự tin hơn, loss tăng dù accuracy không đổi.

Hình 1 cho thấy điều này trên một bộ phân loại thật ở (a) và (b). Ô (c) thuộc về phần [KL xuôi và KL ngược](#forward-and-reverse-kl) bên dưới.

<figure class="nb-fig">
<img src="/assets/img/notebook/cross-entropy-digits-iris.png" alt="Ba ô hình. a: histogram, trên trục log, của loss cross-entropy cho từng chữ số trong 1497 chữ số viết tay được giữ lại để kiểm tra; phần lớn chữ số đoán đúng có loss từ 0.0001 đến 0.1 nat, còn 83 chữ số bị phân loại sai, màu đỏ, nằm ở đầu bên phải, từ khoảng 0.7 đến 11 nat, một phần ba trong số đó vượt quá đường nét đứt tại ln 10. b: theo số bước gradient descent trên trục log, cross-entropy trên tập huấn luyện giảm gần về 0, cross-entropy trên tập test giảm tới cực tiểu gần 0.19 (có đánh dấu) rồi tăng nhẹ, còn tỉ lệ lỗi trên tập test đi ngang gần 0.06. c: histogram chiều dài cánh hoa của 150 bông iris với hai cụm tách rời, gần 1.5 cm và từ 4 đến 6 cm; một Gaussian rộng màu xanh dương khớp bằng KL xuôi trải qua cả hai cụm và khoảng trống ở giữa, còn một Gaussian hẹp màu cam khớp bằng KL ngược chỉ nằm trên cụm lớn hơn." loading="lazy">
<figcaption>Hình 1. Cross-entropy trên dữ liệu thật. (a) Loss của từng chữ số trong 1,497 chữ số viết tay không dùng để huấn luyện: số ít lỗi (5.5%, màu đỏ) gánh 73% tổng loss. (b) Sau quá nhiều bước huấn luyện, loss trên các chữ số này tăng dần dù tỉ lệ lỗi gần như không đổi: mô hình trở nên quá tự tin vào những lỗi của nó. (c) Một phân phối Gauss khớp với chiều dài cánh hoa của 150 bông hoa, vốn chia thành hai nhóm: KL xuôi (xanh dương) phủ cả hai nhóm, KL ngược (cam) chọn một. <a href="#figure-1-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Optical Recognition of Handwritten Digits (Alpaydin và Kaynak) và Fisher's Iris data, UCI Machine Learning Repository, CC BY 4.0 (bản đi kèm scikit-learn). Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

### Cực tiểu hóa cross-entropy chính là ước lượng hợp lý cực đại {#minimizing-cross-entropy-is-maximum-likelihood}

Giả sử một đồng xu ra ngửa 7 lần trong 10 lần tung, và mô hình của bạn nói mặt ngửa có xác suất $$\theta$$. Trung bình của $$-\ln q(x)$$ trên mười lần tung là $$-0.7 \ln \theta - 0.3 \ln(1 - \theta)$$. Đây là cross-entropy giữa các tỉ lệ quan sát được $$(0.7, 0.3)$$ và mô hình $$(\theta, 1 - \theta)$$. Ước lượng hợp lý cực đại làm trung bình này nhỏ nhất có thể. Vì vậy "làm cho dữ liệu có xác suất cao nhất" và "tiến gần dữ liệu nhất theo KL" là cùng một mục tiêu, và điều này đúng với mọi dữ liệu và mọi mô hình.

<details class="nb-more" markdown="1">
<summary markdown="span">Phép tính</summary>

Mối liên hệ với MLE đúng cho mọi dữ liệu, không chỉ cho nhãn one-hot. Lấy các mẫu $$x_1, \dots, x_n$$ và **phân phối thực nghiệm** (empirical distribution) của chúng $$\hat p(x) = (\text{number of times } x \text{ appears}) / n$$. Nhóm các số hạng trong NLL trung bình của một mô hình $$q$$ theo từng giá trị khác nhau của $$x$$:

$$
-\frac1n \sum_{i=1}^n \log q(x_i) = -\sum_x \frac{\text{count}(x)}{n} \log q(x) = -\sum_x \hat p(x) \log q(x) = H(\hat p, q) .
$$

NLL trung bình *chính là* cross-entropy từ dữ liệu tới mô hình. Vì $$H(\hat p)$$ không phụ thuộc vào $$q$$,

$$
\arg\max_q \prod_i q(x_i) = \arg\min_q H(\hat p, q) = \arg\min_q \mathrm{KL}(\hat p \,\Vert\, q) .
$$

Nói bằng lời: ước lượng hợp lý cực đại tìm ra mô hình gần các tỉ lệ quan sát được nhất theo KL, và khi $$n$$ tăng, các tỉ lệ $$\hat p$$ này tiến về phân phối thật. Kiểm tra với đồng xu trong [[Maximum Likelihood and MAP Estimation]]: 7 lần ngửa trong 10 lần tung cho $$\hat p = (0.7, 0.3)$$, nên $$H(\hat p, q_\theta) = -0.7 \ln \theta - 0.3 \ln(1 - \theta)$$, chính là log-likelihood chia cho $$-10$$. Nó nhỏ nhất tại $$\theta = 0.7$$, nơi $$q_\theta = \hat p$$ và KL bằng 0. Một bộ phân loại cho một phân phối riêng $$q(\cdot \mid \mathbf{x})$$ trên các lớp với mỗi đầu vào $$\mathbf{x}$$, trong đó dấu chấm thay cho một lớp bất kỳ. Lập luận tương tự áp dụng cho từng đầu vào, và loss là trung bình của $$H\big(p(\cdot \mid \mathbf{x}), q(\cdot \mid \mathbf{x})\big)$$ trên các đầu vào huấn luyện.

</details>

### Nhãn mềm trong label smoothing và distillation {#soft-targets-in-label-smoothing-and-distillation}

Nhãn đích $$p$$ có thể là một phân phối bất kỳ. Nó không nhất thiết phải là one-hot.

**Vấn đề của nhãn one-hot.** Loss $$-\log q(y)$$ tiếp tục giảm khi $$q(y)$$ tiến gần 1, và chỉ bằng 0 khi đạt đúng 1. Một bộ phân loại tính xác suất từ các điểm số thô gọi là logit, bằng một hàm tên là [[Softmax|softmax]]. Muốn có xác suất bằng 1, logit của lớp đúng phải cao hơn các logit khác vô hạn. Vì vậy quá trình huấn luyện cứ đẩy các logit ra xa nhau, và mô hình trở nên quá tự tin: nó đưa ra những xác suất như 0.999 ngay cả khi nó sai nhiều hơn một lần trong 1,000 trường hợp.

**Label smoothing** (làm mượt nhãn) lấy một phần nhỏ $$\varepsilon$$ xác suất khỏi nhãn one-hot và chia đều cho tất cả $$K$$ lớp. Với $$\varepsilon = 0.1$$ và $$K = 10$$, lớp đúng giữ 0.9 và nhận lại một phần mười của 0.1, nên nhãn đích của nó là $$0.91$$. Mỗi lớp còn lại nhận $$0.01$$.

Bảng dưới so sánh hai loss, tính bằng nat, cho một mô hình gán $$q(y)$$ cho lớp đúng và chia đều phần còn lại cho chín lớp kia. Ví dụ, tại $$q(y) = 0.99$$, mỗi lớp còn lại nhận $$0.01/9 \approx 0.0011$$. Loss với nhãn one-hot là $$-\ln 0.99 = 0.010$$. Loss với nhãn đã làm mượt là $$-0.91 \ln 0.99 - 9 \cdot 0.01 \ln 0.0011 \approx 0.009 + 0.612 = 0.621$$.

| $$q(y)$$ | Loss với nhãn one-hot | Loss với nhãn đã làm mượt |
| --- | --- | --- |
| 0.5 | 0.693 | 0.891 |
| 0.91 | 0.094 | 0.500 |
| 0.99 | 0.010 | 0.621 |
| 0.999 | 0.001 | 0.820 |

Loss với nhãn one-hot tiếp tục giảm khi $$q(y)$$ tăng. Loss với nhãn đã làm mượt nhỏ nhất tại 0.91 rồi tăng trở lại, nên quá trình huấn luyện không còn đẩy $$q(y)$$ vượt quá 0.91.

**Trường hợp tổng quát.** Gọi $$e_y$$ là nhãn one-hot và $$u$$ là phân phối đều. Nhãn đã làm mượt là $$p_\varepsilon = (1 - \varepsilon)\, e_y + \varepsilon\, u$$. Cross-entropy là một tổng có trọng số lấy từ nhãn đích, nên nó tách thành hai phần theo đúng tỉ lệ ấy:

$$
H(p_\varepsilon, q) = (1 - \varepsilon)\big(-\log q(y)\big) + \varepsilon\, H(u, q) .
$$

Phần thứ nhất là loss thông thường. Phần thứ hai tăng lên khi $$q$$ cho một lớp nào đó xác suất gần 0, và chính điều này ngăn mô hình đẩy xác suất của lớp đúng lên tận 1. Loss nhỏ nhất tại $$q = p_\varepsilon$$, vì ở đó KL giữa nhãn đích và dự đoán bằng 0. [[Transformer]], kiểu mạng đứng sau các mô hình ngôn ngữ ngày nay, lần đầu được huấn luyện với $$\varepsilon = 0.1$$.

**Knowledge distillation** (chưng cất tri thức) huấn luyện một mô hình nhỏ (student, trò) để bắt chước một mô hình lớn (teacher, thầy). Nhãn đích là phân phối dự đoán của teacher, và student cực tiểu hóa $$H(p_{\text{teacher}}, q_{\text{student}})$$. Với một bức ảnh mèo, teacher có thể nói 0.9 mèo, 0.09 chó và 0.01 ô tô. Nhờ đó student còn học được rằng mèo trông giống chó hơn là giống ô tô. Một nhãn one-hot không cho biết điều này.

## KL xuôi và KL ngược {#forward-and-reverse-kl}

KL không đối xứng. Vì vậy khi tìm $$q$$ gần một $$p$$ cho trước nhất, bạn phải chọn: cực tiểu hóa $$\mathrm{KL}(p \,\Vert\, q)$$, gọi là **KL xuôi** (forward KL), hay $$\mathrm{KL}(q \,\Vert\, p)$$, gọi là **KL ngược** (reverse KL). Hai lựa chọn có thể cho những đáp án rất khác nhau.

<details class="nb-more" markdown="1">
<summary markdown="span">Thử tính: với hai đồng xu $$(0.5, 0.5)$$ và $$(0.9, 0.1)$$, hai chiều khác nhau bao nhiêu?</summary>

Với $$p = (0.5, 0.5)$$ và $$q = (0.9, 0.1)$$:
$$\mathrm{KL}(p \,\Vert\, q) = 0.5\log_2\frac{0.5}{0.9} + 0.5\log_2\frac{0.5}{0.1} \approx -0.424 + 1.161 = 0.737$$ bit, nhưng
$$\mathrm{KL}(q \,\Vert\, p) = 0.9\log_2 1.8 + 0.1\log_2 0.2 \approx 0.763 - 0.232 = 0.531$$ bit.

</details>

Hai chiều khác nhau vì mỗi chiều lấy trung bình với trọng số khác nhau. KL xuôi lấy trọng số của mỗi kết quả theo $$p$$, nên nó nhìn vào chỗ $$p$$ lớn. KL ngược lấy trọng số theo $$q$$, nên nó nhìn vào chỗ $$q$$ lớn.

**Một ví dụ hai mode, tính bằng nat.** Mode là chỗ phân phối có một đỉnh. Cho $$p = (0.49, 0.02, 0.49)$$: hai mode A và C với một khoảng trống ở B. Giả sử không có $$q$$ nào bạn chọn được khớp hẳn với $$p$$, và bạn phải chọn một trong hai phân phối sau:

| $$q$$ | KL xuôi, $$\mathrm{KL}(p \,\Vert\, q)$$ | KL ngược, $$\mathrm{KL}(q \,\Vert\, p)$$ |
| --- | --- | --- |
| bám vào A: $$(0.96, 0.02, 0.02)$$ | 1.24 | 0.58 |
| trải rộng: $$(0.3, 0.4, 0.3)$$ | 0.42 | 0.90 |

Số nhỏ hơn thì tốt hơn. Vậy KL xuôi ưa $$q$$ trải rộng (0.42 so với 1.24), còn KL ngược ưa phân phối bám vào A (0.58 so với 0.90). Mỗi KL là tổng của ba số hạng, cho A, B và C. Các số hạng của B và C giải thích phần lớn khác biệt:

- **KL xuôi phạt việc bỏ sót một mode.** Phân phối $$q$$ bám vào A chỉ cho C 0.02, nhưng C xảy ra 49% số lần. Riêng số hạng đó đã là $$0.49 \ln \frac{0.49}{0.02} \approx 1.57$$.
- **KL ngược gần như không để ý một mode bị bỏ sót.** Nó lấy trọng số của C theo $$q$$, ở đó chỉ bằng 0.02, nên số hạng này là $$0.02 \ln \frac{0.02}{0.49} \approx -0.06$$.
- **KL ngược phạt việc đặt xác suất vào khoảng trống.** Phân phối $$q$$ trải rộng đặt 0.4 vào B, nơi $$p$$ chỉ có 0.02. Số hạng đó là $$0.4 \ln \frac{0.4}{0.02} \approx 1.20$$.
- **KL xuôi gần như không để ý xác suất nằm trong khoảng trống.** Nó lấy trọng số của B theo $$p$$, nên số hạng này là $$0.02 \ln \frac{0.02}{0.4} \approx -0.06$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="divergence" data-config='{"labels":["A","B","C"],"p":[0.49,0.02,0.49],"q":[0.96,0.02,0.02],"unit":"nats"}'></div>
<figcaption>Thử xem: p có hai mode (A và C). q đang hiển thị bám vào A: KL(p ‖ q) ≈ 1.24 nat nhưng KL(q ‖ p) ≈ 0.58. Kéo q về (0.3, 0.4, 0.3) thì thứ tự đảo ngược: KL xuôi ≈ 0.42, KL ngược ≈ 0.90.</figcaption>
</figure>

**Trường hợp tổng quát:**

- **KL xuôi (forward KL), $$\mathrm{KL}(p \,\Vert\, q) = \mathbb{E}_{p}[\log p/q]$$**, lấy trung bình theo $$p$$, thường là *dữ liệu*. Ở bất kỳ chỗ nào $$p$$ có xác suất mà $$q$$ lại nhỏ, $$\log(p/q)$$ sẽ lớn. Vì vậy $$q$$ phải phủ mọi chỗ mà $$p$$ có xác suất ("phủ khối xác suất", mass-covering), kể cả khi phải đặt xác suất vào các khoảng trống ở giữa.
- **KL ngược (reverse KL), $$\mathrm{KL}(q \,\Vert\, p) = \mathbb{E}_{q}[\log q/p]$$**, lấy trung bình theo $$q$$, tức *mô hình*. Những chỗ $$q$$ gần như không có xác suất hầu như không được tính, nên bỏ qua một phần của $$p$$ thì tốn ít. Nhưng đặt xác suất vào chỗ $$p$$ gần 0 thì tốn nhiều. Vì vậy nếu $$q$$ chỉ có thể có một đỉnh, nó thường nằm ở một mode của $$p$$ ("tìm mode", mode-seeking).

Hình 1c cho thấy cùng sự tương phản này với một Gaussian khớp trên dữ liệu thật có hai cụm.

**Mỗi chiều được dùng ở đâu.** Ước lượng hợp lý cực đại cực tiểu hóa KL xuôi. Variational inference (suy luận biến phân) thay một phân phối $$p$$ quá khó tính bằng một $$q$$ đơn giản hơn, ví dụ một phân phối Gauss. Nó dùng KL ngược, và VAE, vốn được xây dựng trên nó, cũng vậy ([[Autoencoders and VAEs]]). Lý do mang tính thực tế: KL ngược là một trung bình theo $$q$$, và ta có thể lấy mẫu từ $$q$$ đơn giản để ước lượng nó, nhưng không lấy mẫu được từ $$p$$. Số hạng phạt KL trong RLHF, tức việc huấn luyện mô hình ngôn ngữ theo sở thích của con người, là $$\mathrm{KL}(\pi \,\Vert\, \pi_{\text{ref}})$$. Ở đây $$\pi$$ là mô hình đang được huấn luyện và $$\pi_{\text{ref}}$$ là mô hình ban đầu của nó. Số hạng phạt này giữ cho mô hình mới không đi quá xa mô hình cũ. Trung bình này cũng được lấy theo mô hình đang được huấn luyện.

## Cross-entropy và KL trong cả notebook {#cross-entropy-and-kl-across-the-book}

- [[Logistic Regression]] cực tiểu hóa binary cross-entropy. Các bộ phân loại có nhiều hơn hai lớp, như [[Softmax]] regression và phần lớn mạng nơ-ron, cực tiểu hóa $$-\log q(y)$$, còn gọi là categorical cross-entropy.
- [[Language Models]] cực tiểu hóa cross-entropy của token (mảnh từ) tiếp theo. Perplexity bằng $$e^{H}$$, trong đó $$H$$ là cross-entropy này tính bằng nat.
- [[Autoencoders and VAEs]]: một VAE mô tả mỗi đầu vào $$\mathbf{x}$$ bằng một vector ngẫu nhiên $$\mathbf{z}$$ có phân phối $$q(\mathbf{z} \mid \mathbf{x})$$. Loss của nó có một số hạng KL $$\mathrm{KL}(q(\mathbf{z} \mid \mathbf{x}) \,\Vert\, p(\mathbf{z}))$$ kéo phân phối này về phía một phân phối cố định, $$p(\mathbf{z})$$, thường là phân phối Gauss chuẩn tắc.
- [[Numerical Stability]]: nếu bạn tính các xác suất softmax trước rồi mới lấy log, một xác suất rất nhỏ có thể bị làm tròn về 0, và $$\log 0$$ là vô cùng. Vì vậy hãy dùng một hàm tính loss trực tiếp từ các logit, như `cross_entropy(logits, y)`, chứ không dùng `log(softmax(logits))`. `F.cross_entropy` của PyTorch làm theo cách này: nó nhận logit chứ không nhận xác suất, và tự áp dụng log-softmax.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tính theo bit $$H(p)$$, $$H(p, q)$$ và $$\mathrm{KL}(p \,\Vert\, q)$$ với $$p = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$$ và phân phối đều $$q = (\tfrac14, \tfrac14, \tfrac14, \tfrac14)$$.</summary>

$$H(p) = \tfrac12 \cdot 1 + \tfrac14 \cdot 2 + 2 \cdot \tfrac18 \cdot 3 = 1.75$$ bit. Dưới $$q$$, kết quả nào cũng tốn $$-\log_2 \tfrac14 = 2$$ bit, nên $$H(p, q) = 2$$ bit. Phần chênh, $$\mathrm{KL}(p \,\Vert\, q) = 0.25$$ bit, là lượng mà một bộ mã thiết kế cho $$q$$ lãng phí khi mã hóa dữ liệu đến từ $$p$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một bộ phân loại 1000 lớp vừa khởi tạo báo cross-entropy 45 nat ở batch đầu tiên. Bạn chờ đợi con số nào, và khoảng chênh này gợi ý điều gì?</summary>

Một mô hình chưa biết gì nên dự đoán gần như đều, cho $$\ln 1000 \approx 6.91$$ nat. Loss 45 nghĩa là ngay từ đầu nó đã sai một cách rất tự tin. Nguyên nhân thường gặp là logit ban đầu quá lớn, do trọng số được khởi tạo với phương sai quá lớn hoặc đầu vào chưa được chuẩn hóa. Hai lỗi phổ biến khác thì không khớp với con số này. Chỉ đưa nhầm nhãn thì không đủ, vì dự đoán theo phân phối đều thì luôn tốn 6.91 nat, dù nhãn là gì. Truyền xác suất vào chỗ cần logit cũng không: các giá trị từ 0 đến 1 đều gần nhau, nên softmax biến chúng thành những xác suất gần bằng nhau. Ngay cả khi lớp đúng có giá trị 1 và mọi lớp khác là 0, loss vẫn là $$\ln(999 + e) - 1 \approx 5.91$$ nat, nên nó chỉ nằm trong khoảng 5.91 đến 6.91.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Accuracy trên tập test đứng yên nhiều epoch, trong khi cross-entropy trên tập test lại tăng. Hai điều này có thể cùng đúng không, và chuyện gì đang xảy ra?</summary>

Có. Cross-entropy còn chấm điểm cả độ tự tin: khi mô hình tự tin hơn, loss trên các câu trả lời đúng giảm một chút, ví dụ từ 0.02 xuống 0.01. Loss trên một lỗi có thể tăng nhiều, ví dụ từ 3 lên 6. Tập câu trả lời đúng hầu như không đổi, nên accuracy đứng yên. Hình 1b cho thấy điều này trên dữ liệu thật.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn khớp một Gaussian duy nhất $$q$$ với dữ liệu gồm hai cụm tách xa nhau. Nó sẽ nằm ở đâu nếu bạn cực tiểu hóa $$\mathrm{KL}(p \,\Vert\, q)$$, và ở đâu nếu cực tiểu hóa $$\mathrm{KL}(q \,\Vert\, p)$$?</summary>

KL xuôi lấy trung bình theo dữ liệu, nên $$q$$ phải phủ cả hai cụm và trải rộng qua cả khoảng trống giữa chúng (mass-covering); ước lượng hợp lý cực đại làm đúng như vậy. KL ngược lấy trung bình theo $$q$$, nên đặt khối lượng vào khoảng trống bị phạt nặng, và $$q$$ bám vào một cụm (mode-seeking). Xem [KL xuôi và KL ngược](#forward-and-reverse-kl).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao việc mô hình gán xác suất đúng bằng 0 cho một kết quả có thể xảy ra là vấn đề nghiêm trọng?</summary>

Nếu kết quả đó xuất hiện, loss của nó là $$-\log 0$$, tức vô cùng, và $$\mathrm{KL}(p \,\Vert\, q)$$ cũng vậy: chỉ một mẫu như thế đã làm cả giá trị trung bình thành vô cùng. Về lý thuyết softmax không bao giờ cho đúng 0, nhưng máy tính có thể làm tròn một giá trị rất nhỏ về 0. Đó là một lý do để tính loss trực tiếp từ các logit bằng `cross_entropy`.

</details>

## Tìm hiểu thêm {#learn-more}

- [Deep Learning book](https://www.deeplearningbook.org/): chương 3, mục 3.13 (Information Theory), về KL divergence và cross-entropy; chương 5, mục 5.5 về mối liên hệ với ước lượng hợp lý cực đại.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): quyển 1, chương 6 (Information theory), các mục về entropy tương đối (KL divergence).
- [CS229](https://cs229.stanford.edu/main_notes.pdf): tài liệu bài giảng chính, chương 2 (logistic regression và phân loại nhiều lớp), nơi loss cross-entropy được suy ra từ ước lượng hợp lý cực đại.
- [Dive into Deep Learning](https://d2l.ai/): mục "Softmax Regression" trong chương Linear Classification, và mục "Entropy, Cross-Entropy, and KL Divergence" ở phần toán học.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Hình 1: toàn bộ số đo.** Cross-entropy và KL tính trên dữ liệu thật. (a) Một bộ phân loại cho ảnh chữ số viết tay cỡ 8×8 điểm ảnh: một hàm tuyến tính của các điểm ảnh, theo sau là softmax. Nó được huấn luyện trên 300 chữ số bằng gradient descent và chấm điểm trên 1497 chữ số còn lại (tại bước mà cross-entropy trên tập test thấp nhất, 0.187 nat). Phần lớn câu trả lời đúng có loss dưới 0.1. 83 lỗi sai (5.5% số chữ số) chiếm tới 73% tổng loss, và lỗi tệ nhất, với q(y) = 1.5·10⁻⁵, một mình tốn 11.1 nat.

(b) Ở đây không có gì kìm các trọng số lại (không dùng chính quy hóa, regularization), nên loss huấn luyện tiếp tục giảm tới 0.004 và accuracy trên tập huấn luyện đạt 100%. Tỉ lệ lỗi trên tập test giữ trong khoảng 5.5% đến 5.8% từ bước 3,000 trở đi, trong khi cross-entropy trên tập test nhích dần lên từ 0.187 tới 0.203 nat: mô hình ngày càng tự tin hơn, điều này làm giảm loss ở các câu trả lời đúng nhưng làm tăng loss ở các câu sai.

(c) Chiều dài cánh hoa của 150 bông iris có hai cụm: setosa gần 1.5 cm và hai loài còn lại ở khoảng 3–7 cm. Lấy p là histogram đã làm trơn của dữ liệu, Gaussian q cực tiểu hóa KL(p ‖ q) (xanh dương) khớp với trung bình và độ trải của dữ liệu (3.75 cm, 1.79 cm) và phủ cả hai cụm. Điều đó đặt 17% khối xác suất của nó vào khoảng 2 đến 3 cm, nơi không có lấy một bông hoa nào. Cực tiểu hóa KL(q ‖ p) (cam) cho trung bình 4.84 cm và độ trải 0.96 cm, bám chặt vào cụm lớn hơn và bỏ qua 50 bông setosa. Mỗi cách khớp đều kém hơn khi đo bằng KL của cách kia: KL(p ‖ q) bằng 0.35 nat với đường xanh và 1.62 với đường cam, còn KL(q ‖ p) bằng 0.78 với đường xanh và 0.39 với đường cam.

</div>
