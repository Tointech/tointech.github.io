---
title: Cross-Entropy and KL Divergence
updated: 2026-12-27
order: 2
tags: [information-theory]
aliases: [Cross-Entropy, KL Divergence]
parents: [Loss Functions]
---

> **Vì sao quan trọng?** Cross-entropy là hàm mất mát *chủ đạo* cho bài toán phân loại và mô hình ngôn ngữ: nó chấm điểm mức độ khớp giữa phân phối dự đoán và phân phối thật. KL divergence là "khoảng cách" giữa các phân phối ẩn bên trong nó, và nó xuất hiện lại trong VAE, knowledge distillation, số hạng phạt của RLHF và variational inference (suy luận biến phân).

**Cần biết trước:** [[Entropy]] · [[Maximum Likelihood and MAP Estimation]]<br>**Đọc tiếp:** [[Mutual Information]] · [[Logistic Regression]] · [[Softmax]] · [[Language Models]] · [[Autoencoders and VAEs]] · [[Loss Functions]] · [[Knowledge Distillation]]
{: .nb-path}

## Độ bất ngờ khi tin sai {#surprise-under-the-wrong-belief}

Giả sử các kết quả thật ra đến từ một phân phối $$p$$, nhưng bạn lại *tin* rằng chúng đến từ $$q$$ và thiết kế kỳ vọng của mình (hoặc bộ mã của mình) theo $$q$$. Khi đó độ bất ngờ trung bình của bạn là **cross-entropy** $$H(p, q)$$. Nó không bao giờ thấp hơn entropy thật $$H(p)$$ — tin sai luôn khiến bạn phải chịu thêm bất ngờ.

Phần chi phí thêm đó là **KL divergence**: $$\mathrm{KL}(p \,\Vert\, q) = H(p, q) - H(p)$$. Nó chỉ bằng 0 khi $$q = p$$.

Khi huấn luyện, $$p$$ là dữ liệu (thường là một nhãn one-hot) và $$q$$ là dự đoán của mô hình. Cực tiểu hóa cross-entropy đẩy phân phối của mô hình về phía phân phối của dữ liệu.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/cross-entropy.svg" alt="" width="120" height="84">
<div markdown="1">

**Cái giá của một niềm tin sai.** Các cột xanh dương là điều thật sự xảy ra, $$p$$. Các cột cam là điều bạn tin, $$q$$. Cái giá phải trả thêm thay đổi thế nào khi niềm tin tiến dần về sự thật? Và nếu đổi chỗ hai bên, cái giá có như cũ không?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="divergence" data-config='{"labels":["A","B","C"],"p":[0.5,0.25,0.25],"q":[0.25,0.25,0.5],"play":true}'></div>
<figcaption>Bấm nút để chạy: niềm tin q tiến về sự thật p, và KL(p ‖ q) giảm từ 0.25 bit xuống 0. Dưới mỗi kết quả là số hạng p·log₂(p/q) của nó. Lúc đầu q cho A quá ít (+0.50) và cho C quá nhiều (−0.25). Sau đó hãy tự kéo các cột.</figcaption>
</figure>

Bạn thấy gì?

- **Cái giá không bao giờ âm.** Kéo các cột thế nào thì KL cũng không xuống dưới 0.
- **Nó chỉ bằng 0 khi hai nhóm cột bằng nhau.**
- **Đừng bao giờ nói không bao giờ.** Kéo một cột cam về 0 trong khi cột xanh dương của nó dương, cái giá trở thành vô hạn.
- **Hai chiều cho hai kết quả khác nhau.** KL(p ‖ q) và KL(q ‖ p) tình cờ bằng nhau lúc đầu; kéo bất kỳ cột nào thì chúng tách ra.

## Cross-entropy = entropy + KL {#cross-entropy--entropy--kl}

Với hai phân phối $$p$$ (thật) và $$q$$ (mô hình) trên cùng một tập kết quả:

$$
H(p, q) = -\sum_x p(x) \log q(x), \qquad
\mathrm{KL}(p \,\Vert\, q) = \sum_x p(x) \log \frac{p(x)}{q(x)} = H(p, q) - H(p).
$$

Đẳng thức cuối chỉ cần một dòng: tách log của tỉ số, $$\log \frac{p(x)}{q(x)} = -\log q(x) - \big(-\log p(x)\big)$$, rồi lấy trung bình cả hai phần theo $$p$$. Theo ngôn ngữ mã hóa trong [[Entropy]]: $$H(p)$$ là độ dài mã trung bình khi dùng mã lý tưởng cho $$p$$, $$H(p, q)$$ là độ dài trung bình khi dùng mã được thiết kế cho $$q$$, và KL là số bit bị lãng phí.

- $$\mathrm{KL}(p \,\Vert\, q) \ge 0$$, dấu bằng xảy ra khi và chỉ khi $$p = q$$ (bất đẳng thức Gibbs, chứng minh bên dưới).
- **Không đối xứng:** nói chung $$\mathrm{KL}(p \,\Vert\, q) \ne \mathrm{KL}(q \,\Vert\, p)$$, nên nó không phải là một khoảng cách thật sự.
- Nếu $$q(x) = 0$$ ở chỗ $$p(x) > 0$$, KL bằng vô cùng: một mô hình không bao giờ được coi một kết quả có thể xảy ra là không thể xảy ra.
- Vì $$H(p)$$ không phụ thuộc vào mô hình, **cực tiểu hóa cross-entropy theo $$q$$ = cực tiểu hóa KL tới $$p$$**.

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

3. KL: $$1.75 - 1.5 = 0.25$$ bit. Tính trực tiếp: $$0.5 \log_2 2 + 0.25 \log_2 1 + 0.25 \log_2 0.5 = 0.5 + 0 - 0.25 = 0.25$$. ✓

Từng số hạng có thể âm (kết quả C ở trên), nhưng tổng thì không bao giờ âm. Vì sao?

### Vì sao KL không bao giờ âm {#why-kl-is-never-negative}

Đường cong logarit luôn nằm dưới tiếp tuyến của nó. Chỉ một hình ảnh đó là đủ: phần lợi từ những kết quả bạn đánh giá quá cao không bao giờ bù được phần thiệt từ những kết quả bạn đánh giá quá thấp.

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

Vậy $$\mathrm{KL}(p \,\Vert\, q) \ge 0$$. Dấu bằng cần $$t = 1$$ ở mọi số hạng, tức là $$q(x) = p(x)$$ ở mọi chỗ có $$p(x) > 0$$, và (vì cả hai đều có tổng bằng 1) điều đó nghĩa là $$q = p$$. Hai hệ quả: $$H(p, q) \ge H(p)$$, và phân phối đều có entropy lớn nhất (đã chỉ ra trong [[Entropy]]).

</details>

## Cross-entropy làm hàm mất mát khi huấn luyện {#cross-entropy-as-a-training-loss}

### Nhãn one-hot: hàm mất mát cho phân loại {#one-hot-labels-the-classification-loss}

Với một nhãn one-hot ($$p = 1$$ ở lớp đúng $$y$$, bằng 0 ở mọi chỗ khác), tổng rút gọn còn một số hạng:

$$
H(p, q) = -\log q(y),
$$

tức là âm log của xác suất mà mô hình gán cho đáp án đúng — chính là NLL (negative log-likelihood) trong [[Maximum Likelihood Estimation]]. Với hai lớp và dự đoán $$\hat y = q(1)$$, đây là **binary cross-entropy** $$-\big[y \log \hat y + (1 - y)\log(1 - \hat y)\big]$$. Vì một $$p$$ one-hot có $$H(p) = 0$$, ở đây cross-entropy và KL là cùng một con số.

Tính bằng nat, khi lớp đúng là "mèo":

- Mô hình cho xác suất mèo 0.7: loss $$= -\ln 0.7 \approx 0.357$$.
- Mô hình cho xác suất mèo 0.1: loss $$= -\ln 0.1 \approx 2.303$$.
- Mô hình cho xác suất mèo 0.001: loss $$\approx 6.91$$. Sai mà còn tự tin thì bị phạt rất nặng.

Đoán đều trên 10 lớp cho loss $$\ln 10 \approx 2.30$$ — một phép kiểm tra hữu ích cho loss lúc khởi tạo.

Loss không phải là accuracy. Nó tiếp tục thưởng cho việc tự tin hơn vào những câu trả lời vốn đã đúng, nên loss có thể tiếp tục giảm trong khi accuracy đứng yên, và ngược lại.

Hình 1 cho thấy cả hai hiệu ứng trên một bộ phân loại thật, cùng với sự tương phản giữa KL xuôi và KL ngược được trình bày ở phần sau của bài.

<figure class="nb-fig">
<img src="/assets/img/notebook/cross-entropy-digits-iris.png" alt="Ba ô hình. a: histogram, trên trục log, của loss cross-entropy cho từng chữ số trong 1497 chữ số viết tay được giữ lại để kiểm tra; phần lớn chữ số đoán đúng có loss từ 0.0001 đến 0.1 nat, còn 83 chữ số bị phân loại sai, màu đỏ, nằm ở đầu bên phải, từ khoảng 0.7 đến 11 nat, một phần ba trong số đó vượt quá đường nét đứt tại ln 10. b: theo số bước gradient descent trên trục log, cross-entropy trên tập huấn luyện giảm gần về 0, cross-entropy trên tập test giảm tới cực tiểu gần 0.19 (có đánh dấu) rồi tăng nhẹ, còn tỉ lệ lỗi trên tập test đi ngang gần 0.06. c: histogram chiều dài cánh hoa của 150 bông iris với hai cụm tách rời, gần 1.5 cm và từ 4 đến 6 cm; một Gaussian rộng màu xanh dương khớp bằng KL xuôi trải qua cả hai cụm và khoảng trống ở giữa, còn một Gaussian hẹp màu cam khớp bằng KL ngược chỉ nằm trên cụm lớn hơn." loading="lazy">
<figcaption>Hình 1. Cross-entropy trên dữ liệu thật. (a) Đọc chữ số viết tay: số ít lỗi (5.5%) gánh 73% tổng loss. (b) Huấn luyện quá lâu thì loss kiểm tra tăng dần dù tỉ lệ lỗi vẫn như cũ: mô hình trở nên quá tự tin. (c) Khớp một cái chuông với hai cụm: KL xuôi (xanh dương) phủ cả hai, KL ngược (cam) chọn một. <a href="#figure-1-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Optical Recognition of Handwritten Digits (Alpaydin và Kaynak) và Fisher's Iris data, UCI Machine Learning Repository, CC BY 4.0 (bản đi kèm scikit-learn). Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

### Cực tiểu hóa cross-entropy chính là ước lượng hợp lý cực đại {#minimizing-cross-entropy-is-maximum-likelihood}

Hãy lấy loss trung bình trên một tập dữ liệu và gom các kết quả giống nhau lại. Thứ bạn có chính là cross-entropy từ dữ liệu tới mô hình. Vì vậy "làm cho dữ liệu có xác suất cao nhất" và "tiến gần nhất theo KL" là cùng một mục tiêu.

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

Ước lượng hợp lý cực đại tìm ra mô hình gần dữ liệu nhất theo KL, và khi $$n$$ tăng, $$\hat p$$ tiến về phân phối thật. Kiểm tra với đồng xu trong [[Maximum Likelihood and MAP Estimation]]: 7 lần ngửa trong 10 lần tung cho $$\hat p = (0.7, 0.3)$$, nên $$H(\hat p, q_\theta) = -0.7 \ln \theta - 0.3 \ln(1 - \theta)$$, chính là log-likelihood chia cho $$-10$$. Nó nhỏ nhất tại $$\theta = 0.7$$, nơi $$q_\theta = \hat p$$ và KL bằng 0. Với một bộ phân loại, lập luận tương tự áp dụng cho từng đầu vào: loss là trung bình của $$H\big(p(\cdot \mid \mathbf{x}), q(\cdot \mid \mathbf{x})\big)$$ trên các đầu vào huấn luyện.

</details>

### Nhãn mềm: label smoothing và distillation {#soft-targets-label-smoothing-and-distillation}

Không có gì bắt buộc nhãn đích $$p$$ phải là one-hot.

**Label smoothing** (làm mượt nhãn) trộn nhãn one-hot với phân phối đều $$u$$ trên $$K$$ lớp: $$p_\varepsilon = (1 - \varepsilon)\, e_y + \varepsilon\, u$$. Vì tổng tuyến tính theo $$p$$, loss tách thành hai cross-entropy:

$$
H(p_\varepsilon, q) = (1 - \varepsilon)\big(-\log q(y)\big) + \varepsilon\, H(u, q) .
$$

Số hạng thứ hai tăng lên khi $$q$$ gần như không đặt xác suất nào vào một lớp nào đó, nên nó ngăn mô hình đẩy xác suất của lớp đúng lên tận 1 (và đẩy logit của nó ra vô cùng). Loss đạt cực tiểu tại $$q = p_\varepsilon$$: với $$\varepsilon = 0.1$$ và $$K = 10$$, nhãn đích là $$0.91$$ cho lớp đúng và $$0.01$$ cho mỗi lớp còn lại. Transformer nguyên bản được huấn luyện với $$\varepsilon = 0.1$$.

**Knowledge distillation** (chưng cất tri thức) dùng phân phối dự đoán của một mô hình teacher (thầy) lớn làm nhãn đích cho một mô hình student (trò) nhỏ hơn: mô hình student cực tiểu hóa $$H(p_{\text{teacher}}, q_{\text{student}})$$, và nhờ đó còn học được những đáp án sai nào là "gần đúng".

## KL xuôi và KL ngược {#forward-and-reverse-kl}

Vì KL không đối xứng, chọn thứ tự cho hai đối số là một quyết định mô hình hóa thực sự.

<details class="nb-more" markdown="1">
<summary markdown="span">Thử tính: với hai đồng xu $$(0.5, 0.5)$$ và $$(0.9, 0.1)$$, hai chiều khác nhau bao nhiêu?</summary>

Với $$p = (0.5, 0.5)$$ và $$q = (0.9, 0.1)$$:
$$\mathrm{KL}(p \,\Vert\, q) = 0.5\log_2\frac{0.5}{0.9} + 0.5\log_2\frac{0.5}{0.1} \approx -0.424 + 1.161 = 0.737$$ bit, nhưng
$$\mathrm{KL}(q \,\Vert\, p) = 0.9\log_2 1.8 + 0.1\log_2 0.2 \approx 0.763 - 0.232 = 0.531$$ bit.

</details>

Hãy để ý trung bình được lấy theo phân phối nào.

- **KL xuôi (forward KL), $$\mathrm{KL}(p \,\Vert\, q) = \mathbb{E}_{p}[\log p/q]$$**, lấy trung bình theo *dữ liệu*. Ở bất kỳ chỗ nào $$p$$ có xác suất mà $$q$$ lại nhỏ, $$\log(p/q)$$ sẽ lớn. Vì vậy $$q$$ buộc phải phủ mọi thứ mà $$p$$ có thể sinh ra ("phủ khối xác suất", mass-covering), kể cả khi phải đặt xác suất vào khoảng giữa. Ước lượng hợp lý cực đại cực tiểu hóa KL theo chiều này.
- **KL ngược (reverse KL), $$\mathrm{KL}(q \,\Vert\, p) = \mathbb{E}_{q}[\log q/p]$$**, lấy trung bình theo *mô hình*. Chỉ những chỗ $$q$$ đặt xác suất mới bị kiểm tra; bỏ qua một phần của $$p$$ thì tốn ít, nhưng đặt xác suất vào chỗ $$p$$ rất nhỏ thì bị phạt. Vì vậy $$q$$ có xu hướng bám chặt vào một mode ("tìm mode", mode-seeking). Variational inference và VAE dùng chiều này, vì kỳ vọng theo $$q$$ là thứ ta lấy mẫu được; số hạng phạt KL trong RLHF, $$\mathrm{KL}(\pi \,\Vert\, \pi_{\text{ref}})$$, cũng được lấy theo chính policy đang được huấn luyện.

**Một ví dụ hai mode, tính bằng nat.** Cho $$p = (0.49, 0.02, 0.49)$$: hai mode A và C với một khoảng trống ở B. So sánh một $$q$$ bám vào A, $$(0.96, 0.02, 0.02)$$, với một $$q$$ trải rộng, $$(0.3, 0.4, 0.3)$$:

- Bám vào A: KL xuôi $$\approx 1.24$$, KL ngược $$\approx 0.58$$.
- Trải rộng: KL xuôi $$\approx 0.42$$, KL ngược $$\approx 0.90$$.

KL xuôi ưa $$q$$ trải rộng (nó phủ cả hai mode, với cái giá là có xác suất rơi vào khoảng trống); KL ngược lại ưa phân phối bám vào một mode duy nhất. Hình 1c cho thấy cùng sự tương phản này với một Gaussian khớp trên dữ liệu thật có hai cụm.

<figure class="nb-fig">
<div class="nb-widget" data-widget="divergence" data-config='{"labels":["A","B","C"],"p":[0.49,0.02,0.49],"q":[0.96,0.02,0.02],"unit":"nats"}'></div>
<figcaption>Thử xem: p có hai mode (A và C). q đang hiển thị bám vào A: KL(p ‖ q) ≈ 1.24 nat nhưng KL(q ‖ p) ≈ 0.58. Kéo q về (0.3, 0.4, 0.3) thì thứ tự đảo ngược: KL xuôi ≈ 0.42, KL ngược ≈ 0.90.</figcaption>
</figure>

## Cross-entropy và KL trong cả notebook {#cross-entropy-and-kl-across-the-book}

- [[Logistic Regression]] cực tiểu hóa binary cross-entropy; [[Softmax]] regression và mọi bộ phân loại dùng mạng nơ-ron cực tiểu hóa categorical cross-entropy.
- [[Language Models]] cực tiểu hóa cross-entropy của token tiếp theo; perplexity bằng $$e^{H}$$ với $$H$$ tính bằng nat.
- [[Autoencoders and VAEs]]: loss của VAE có một số hạng KL $$\mathrm{KL}(q(\mathbf{z} \mid \mathbf{x}) \,\Vert\, p(\mathbf{z}))$$ kéo encoder về phía phân phối tiên nghiệm (prior).
- [[Numerical Stability]]: tính $$-\log \mathrm{softmax}$$ trực tiếp từ logit bằng log-sum-exp trick tránh được $$\log 0$$ và tràn số (overflow) — hãy dùng hàm gộp `cross_entropy(logits, y)`, đừng bao giờ dùng `log(softmax(logits))`. Đó là lý do `F.cross_entropy` của PyTorch nhận logit chứ không nhận xác suất: nó tự áp dụng log-softmax.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tính theo bit $$H(p)$$, $$H(p, q)$$ và $$\mathrm{KL}(p \,\Vert\, q)$$ với $$p = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$$ và phân phối đều $$q = (\tfrac14, \tfrac14, \tfrac14, \tfrac14)$$.</summary>

$$H(p) = \tfrac12 \cdot 1 + \tfrac14 \cdot 2 + 2 \cdot \tfrac18 \cdot 3 = 1.75$$ bit. Dưới $$q$$, kết quả nào cũng tốn $$-\log_2 \tfrac14 = 2$$ bit, nên $$H(p, q) = 2$$ bit. Phần chênh, $$\mathrm{KL}(p \,\Vert\, q) = 0.25$$ bit, là lượng mà một bộ mã thiết kế cho $$q$$ lãng phí khi mã hóa dữ liệu đến từ $$p$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một bộ phân loại 1000 lớp vừa khởi tạo báo cross-entropy 45 nat ở batch đầu tiên. Bạn chờ đợi con số nào, và khoảng chênh này gợi ý điều gì?</summary>

Một mô hình chưa biết gì nên dự đoán gần như đều, cho $$\ln 1000 \approx 6.91$$ nat. Loss 45 nghĩa là ngay từ đầu nó đã sai một cách rất tự tin. Nguyên nhân thường gặp là logit ban đầu quá lớn, do trọng số được khởi tạo với phương sai quá lớn hoặc đầu vào chưa được chuẩn hóa. Hai lỗi phổ biến khác thì không khớp với con số này. Chỉ đưa nhầm nhãn thì không đủ, vì dự đoán theo phân phối đều thì luôn tốn 6.91 nat, dù nhãn là gì. Truyền xác suất vào chỗ cần logit cũng không: các giá trị từ 0 đến 1 cho một softmax gần như đều, nên loss chỉ nằm trong khoảng 5.91 đến 6.91 nat.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Accuracy trên tập test đứng yên nhiều epoch, trong khi cross-entropy trên tập test lại tăng. Hai điều này có thể cùng đúng không, và chuyện gì đang xảy ra?</summary>

Có. Cross-entropy còn chấm điểm cả độ tự tin: khi mô hình tự tin hơn, loss trên các câu trả lời đúng giảm một chút, còn loss trên những lỗi còn lại tăng rất nhiều, trong khi tập câu trả lời đúng hầu như không đổi. Hình 1b cho thấy đúng điều đó. Loss không phải là accuracy.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn khớp một Gaussian duy nhất $$q$$ với dữ liệu gồm hai cụm tách xa nhau. Nó sẽ nằm ở đâu nếu bạn cực tiểu hóa $$\mathrm{KL}(p \,\Vert\, q)$$, và ở đâu nếu cực tiểu hóa $$\mathrm{KL}(q \,\Vert\, p)$$?</summary>

KL xuôi lấy trung bình theo dữ liệu, nên $$q$$ phải phủ cả hai cụm và trải rộng qua cả khoảng trống giữa chúng (mass-covering); ước lượng hợp lý cực đại làm đúng như vậy. KL ngược lấy trung bình theo $$q$$, nên đặt khối lượng vào khoảng trống bị phạt nặng, và $$q$$ bám vào một cụm (mode-seeking). Xem [KL xuôi và KL ngược](#forward-and-reverse-kl).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao việc mô hình gán xác suất đúng bằng 0 cho một kết quả có thể xảy ra là vấn đề nghiêm trọng?</summary>

Nếu kết quả đó xuất hiện, loss của nó là $$-\log 0$$, tức vô cùng, và $$\mathrm{KL}(p \,\Vert\, q)$$ cũng vậy: chỉ một mẫu đã làm hỏng cả giá trị trung bình. Về lý thuyết softmax không bao giờ cho đúng 0, nhưng làm tròn số thì có thể, và đó là một lý do để tính loss từ logit bằng hàm gộp `cross_entropy`.

</details>

## Tìm hiểu thêm {#learn-more}

- [Deep Learning book](https://www.deeplearningbook.org/): chương 3, mục 3.13 (Information Theory), về KL divergence và cross-entropy; chương 5, mục 5.5 về mối liên hệ với ước lượng hợp lý cực đại.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): quyển 1, chương 6 (Information theory), các mục về entropy tương đối (KL divergence).
- [CS229](https://cs229.stanford.edu/main_notes.pdf): tài liệu bài giảng chính, chương 2 (logistic regression và phân loại nhiều lớp), nơi loss cross-entropy được suy ra từ ước lượng hợp lý cực đại.
- [Dive into Deep Learning](https://d2l.ai/): mục "Softmax Regression" trong chương Linear Classification, và mục "Entropy, Cross-Entropy, and KL Divergence" ở phần toán học.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Hình 1: toàn bộ số đo.** Cross-entropy và KL tính trên dữ liệu thật. (a) Một bộ phân loại softmax tuyến tính cho các chữ số viết tay 8×8, huấn luyện trên 300 chữ số bằng gradient descent và chấm điểm trên 1497 chữ số còn lại (tại bước mà cross-entropy trên tập test thấp nhất, 0.187 nat). Các câu trả lời đúng chỉ đóng góp rất ít loss. 83 lỗi sai (5.5% số chữ số) chiếm tới 73% tổng loss, và lỗi tệ nhất, với q(y) = 1.5·10⁻⁵, một mình tốn 11.1 nat.

(b) Không dùng chính quy hóa (regularization), loss huấn luyện tiếp tục giảm tới 0.004 và accuracy trên tập huấn luyện đạt 100%. Tỉ lệ lỗi trên tập test giữ trong khoảng 5.5% đến 5.8% từ bước 3,000 trở đi, trong khi cross-entropy trên tập test nhích dần lên từ 0.187 tới 0.203 nat: mô hình ngày càng tự tin hơn, điều này làm giảm loss ở các câu trả lời đúng nhưng làm tăng loss ở các câu sai.

(c) Chiều dài cánh hoa của 150 bông iris có hai cụm: setosa gần 1.5 cm và hai loài còn lại ở khoảng 3–7 cm. Lấy p là histogram đã làm trơn của dữ liệu, Gaussian q cực tiểu hóa KL(p ‖ q) (xanh dương) khớp với trung bình và độ trải của dữ liệu (3.75 cm, 1.79 cm) và phủ cả hai cụm. Điều đó đặt 17% khối xác suất của nó vào khoảng 2 đến 3 cm, nơi không có lấy một bông hoa nào. Cực tiểu hóa KL(q ‖ p) (cam) cho trung bình 4.84 cm và độ trải 0.96 cm, bám chặt vào cụm lớn hơn và bỏ qua 50 bông setosa. Mỗi cách khớp đều kém khi đo bằng thước đo của cách kia: KL(p ‖ q) bằng 0.35 nat với đường xanh và 1.62 với đường cam, còn KL(q ‖ p) bằng 0.78 với đường xanh và 0.39 với đường cam.

</div>
