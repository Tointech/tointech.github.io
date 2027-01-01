---
title: Sampling and Monte Carlo
subtitle: "Lấy mẫu và phương pháp Monte Carlo"
updated: 2027-01-01
order: 6
tags: [probability, sampling]
aliases: [Monte Carlo]
---

> **Vì sao quan trọng?** Hầu hết các kỳ vọng trong học máy (loss kỳ vọng, phần thưởng kỳ vọng, likelihood biên) không thể tính chính xác, nhưng có thể *ước lượng* bằng cách lấy mẫu rồi tính trung bình. Monte Carlo là ý tưởng đứng sau gradient của mini-batch, loss dùng reparameterization trick của VAE, REINFORCE, và mỗi lần một mô hình ngôn ngữ lấy mẫu token tiếp theo. Sai số giảm theo $$1/\sqrt{n}$$, nên bạn có thể ước tính việc thêm mẫu giúp được bao nhiêu.

**Cần biết trước:** [[Random Variables and Distributions]] · [[Expectation and Variance]] · [[Gaussian Distribution]] · [[Maximum Likelihood and MAP Estimation]]<br>**Đọc tiếp:** [[Stochastic Gradient Descent]] · [[Autoencoders and VAEs]] · [[Policy Gradients]] · [[Decoding and Sampling]]
{: .nb-path}

## Ước lượng π bằng cách ném phi tiêu ngẫu nhiên {#estimating-π-with-random-darts}

Có những đại lượng khó tính nhưng dễ lấy mẫu. Các phương pháp **Monte Carlo** tận dụng điều này: lấy thật nhiều mẫu ngẫu nhiên rồi tính trung bình. Ví dụ kinh điển là đo diện tích một phần tư hình tròn, và từ đó suy ra số π.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/monte-carlo.svg" alt="" width="120" height="84">
<div markdown="1">

**Phi tiêu ném bừa.** Bạn ném phi tiêu vào một hình vuông mà không hề ngắm. Những mũi phi tiêu ném bừa như vậy có đo được π không? Và cần bao nhiêu mũi để ra đúng 3.14?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="darts" data-config='{}'></div>
<figcaption>Bấm nút Ném. Trái: phi tiêu rơi vào chỗ bất kỳ trong hình vuông; những mũi xanh dương nằm trong phần tư hình tròn. Phải: 4 × (tỉ lệ phi tiêu xanh dương) khi số phi tiêu tăng dần. Bấm “ném loạt mới” để thử lần khác.</figcaption>
</figure>

Bạn thấy gì?

- **Lúc đầu, ước lượng nhảy lung tung.** Sau 10 mũi, nó có thể là 2.4 hoặc 4.
- **Rồi nó ổn định gần π**, và lần chạy mới nào cũng vậy.
- **Độ chính xác rất đắt.** Gấp 100 lần số phi tiêu chỉ làm dải xám hẹp đi 10 lần. Muốn đúng hai chữ số thập phân cần khoảng 100,000 mũi.

Ném $$n$$ mũi phi tiêu một cách ngẫu nhiên đều vào hình vuông đơn vị $$[0, 1]^2$$ và đếm xem bao nhiêu mũi rơi vào trong phần tư hình tròn $$x^2 + y^2 \le 1$$. Phần tư hình tròn có diện tích $$\pi/4$$ còn hình vuông có diện tích 1, nên mỗi mũi phi tiêu rơi vào trong với xác suất $$p = \pi/4 \approx 0.785$$. Nếu $$k$$ trong số $$n$$ mũi rơi vào trong, thì $$k/n \approx \pi/4$$, và

$$
\hat\pi = 4\,\frac{k}{n} .
$$

Một lần chạy với $$n = 1000$$ cho $$k = 783$$, nên $$\hat\pi = 3.132$$, lệch $$0.010$$. Ta nên kỳ vọng lệch bao nhiêu? Mỗi mũi phi tiêu là một biến Bernoulli có phương sai $$p(1 - p) = 0.785 \cdot 0.215 = 0.169$$, nên phần đóng góp $$4 \cdot [\text{inside}]$$ của một mũi (bằng 4 nếu mũi đó rơi vào trong, bằng 0 nếu không) có độ lệch chuẩn $$4\sqrt{0.169} = 1.64$$. Lấy trung bình $$n$$ mũi sẽ chia con số đó cho $$\sqrt{n}$$:

$$
\text{standard error} = \frac{1.64}{\sqrt{1000}} \approx 0.052 .
$$

Đây là sai số chuẩn (standard error). Vậy với 1000 mũi phi tiêu, mọi đáp án trong khoảng từ 3.04 đến 3.24 (hai sai số chuẩn về mỗi phía) đều là kết quả hoàn toàn bình thường. Muốn có π chính xác tới ba chữ số thập phân, tức sai số 0.0005, bạn cần $$(1.64/0.0005)^2 \approx 10^7$$ mũi phi tiêu. Monte Carlo không phải là cách hay để tính π. Tuy nhiên, nó thường là cách duy nhất để tính những kỳ vọng mà học máy quan tâm.

<figure class="nb-fig">
<svg viewBox="0 0 560 300" width="560" role="img" aria-label="Ước lượng Monte Carlo của pi cập nhật dần theo số điểm trên trục log, nằm trong một dải hai sai số chuẩn hẹp dần">
<polygon class="fm" points="50.0,20.0 55.1,20.0 59.7,20.0 67.9,20.0 71.6,20.0 78.2,20.0 84.1,20.0 89.5,20.0 94.3,20.0 98.7,20.0 104.8,20.0 110.2,20.0 116.6,20.7 121.0,25.6 127.6,32.6 132.3,37.3 137.7,42.5 143.5,47.7 148.8,52.3 154.3,56.8 160.0,61.2 165.7,65.4 170.9,69.1 176.6,72.9 182.2,76.4 187.7,79.7 193.0,82.7 198.5,85.7 204.1,88.6 209.6,91.3 215.2,93.8 220.6,96.2 226.1,98.5 231.7,100.7 237.1,102.8 242.7,104.8 248.2,106.7 253.7,108.4 259.2,110.1 264.7,111.7 270.3,113.2 275.7,114.7 281.2,116.0 286.7,117.3 292.3,118.6 297.7,119.8 303.3,120.9 308.8,121.9 314.3,122.9 319.8,123.9 325.3,124.8 330.8,125.6 336.3,126.5 341.8,127.2 347.3,128.0 352.8,128.7 358.3,129.3 363.8,130.0 369.3,130.6 374.8,131.1 380.3,131.7 385.8,132.2 391.4,132.7 396.9,133.1 402.4,133.6 407.9,134.0 413.4,134.4 418.9,134.8 424.4,135.1 429.9,135.5 435.4,135.8 440.9,136.1 446.4,136.4 451.9,136.6 457.4,136.9 462.9,137.2 468.4,137.4 473.9,137.6 479.4,137.8 484.9,138.0 490.4,138.2 496.0,138.4 501.5,138.6 507.0,138.7 512.5,138.9 518.0,139.0 523.5,139.2 529.0,139.3 534.5,139.4 540.0,139.6 540.0,144.1 534.5,144.2 529.0,144.3 523.5,144.5 518.0,144.6 512.5,144.8 507.0,144.9 501.5,145.1 496.0,145.3 490.4,145.4 484.9,145.6 479.4,145.8 473.9,146.1 468.4,146.3 462.9,146.5 457.4,146.8 451.9,147.0 446.4,147.3 440.9,147.6 435.4,147.9 429.9,148.2 424.4,148.6 418.9,148.9 413.4,149.3 407.9,149.7 402.4,150.1 396.9,150.5 391.4,151.0 385.8,151.5 380.3,152.0 374.8,152.5 369.3,153.1 363.8,153.7 358.3,154.3 352.8,155.0 347.3,155.7 341.8,156.4 336.3,157.2 330.8,158.0 325.3,158.9 319.8,159.8 314.3,160.7 308.8,161.7 303.3,162.8 297.7,163.9 292.3,165.1 286.7,166.3 281.2,167.6 275.7,169.0 270.3,170.4 264.7,172.0 259.2,173.6 253.7,175.2 248.2,177.0 242.7,178.9 237.1,180.9 231.7,182.9 226.1,185.1 220.6,187.4 215.2,189.8 209.6,192.4 204.1,195.1 198.5,198.0 193.0,200.9 187.7,204.0 182.2,207.2 176.6,210.8 170.9,214.6 165.7,218.2 160.0,222.5 154.3,226.9 148.8,231.4 143.5,235.9 137.7,241.2 132.3,246.4 127.6,251.1 121.0,258.1 116.6,260.0 110.2,260.0 104.8,260.0 98.7,260.0 94.3,260.0 89.5,260.0 84.1,260.0 78.2,260.0 71.6,260.0 67.9,260.0 59.7,260.0 55.1,260.0 50.0,260.0"/>
<line class="grid" x1="50.0" y1="20" x2="50.0" y2="260"/>
<text class="ts tc" x="50.0" y="275">10</text>
<line class="grid" x1="172.5" y1="20" x2="172.5" y2="260"/>
<text class="ts tc" x="172.5" y="275">100</text>
<line class="grid" x1="295.0" y1="20" x2="295.0" y2="260"/>
<text class="ts tc" x="295.0" y="275">1,000</text>
<line class="grid" x1="417.5" y1="20" x2="417.5" y2="260"/>
<text class="ts tc" x="417.5" y="275">10,000</text>
<line class="grid" x1="540.0" y1="20" x2="540.0" y2="260"/>
<text class="ts tc" x="540.0" y="275">100,000</text>
<line class="grid" x1="50" y1="216.4" x2="540" y2="216.4"/>
<text class="ts" x="22" y="220.4">2.8</text>
<line class="grid" x1="50" y1="172.7" x2="540" y2="172.7"/>
<text class="ts" x="22" y="176.7">3.0</text>
<line class="grid" x1="50" y1="129.1" x2="540" y2="129.1"/>
<text class="ts" x="22" y="133.1">3.2</text>
<line class="grid" x1="50" y1="85.5" x2="540" y2="85.5"/>
<text class="ts" x="22" y="89.5">3.4</text>
<line class="grid" x1="50" y1="41.8" x2="540" y2="41.8"/>
<text class="ts" x="22" y="45.8">3.6</text>
<line class="ax" x1="50" y1="260" x2="540" y2="260"/>
<line class="c2 dash" x1="50" y1="141.8" x2="540" y2="141.8"/>
<text class="t" x="526" y="135.8">π</text>
<path class="c1 thick" d="M50.0,41.8 L55.1,33.9 L59.7,27.3 L67.9,79.2 L71.6,70.9 L78.2,108.6 L84.1,92.3 L89.5,120.8 L94.3,144.3 L98.7,129.1 L104.8,110.4 L110.2,95.3 L116.6,104.2 L121.0,138.3 L127.6,137.2 L132.3,121.7 L137.7,105.6 L143.5,90.0 L148.8,118.2 L154.3,102.0 L160.0,120.3 L165.7,123.1 L170.9,134.5 L176.6,132.3 L182.2,121.8 L187.7,118.6 L193.0,132.7 L198.5,131.2 L204.1,128.1 L209.6,128.2 L215.2,122.8 L220.6,117.1 L226.1,126.5 L231.7,123.9 L237.1,117.7 L242.7,120.2 L248.2,120.7 L253.7,125.3 L259.2,132.5 L264.7,139.6 L270.3,140.8 L275.7,147.6 L281.2,150.1 L286.7,141.1 L292.3,143.8 L297.7,143.5 L303.3,142.8 L308.8,140.5 L314.3,138.1 L319.8,143.0 L325.3,141.7 L330.8,147.4 L336.3,145.7 L341.8,149.0 L347.3,148.5 L352.8,148.0 L358.3,144.9 L363.8,146.3 L369.3,145.4 L374.8,142.0 L380.3,143.2 L385.8,141.3 L391.4,141.4 L396.9,140.7 L402.4,142.4 L407.9,140.2 L413.4,142.3 L418.9,142.6 L424.4,145.9 L429.9,145.9 L435.4,145.0 L440.9,144.2 L446.4,144.1 L451.9,144.4 L457.4,143.9 L462.9,142.3 L468.4,143.1 L473.9,143.7 L479.4,143.5 L484.9,143.3 L490.4,142.9 L496.0,142.8 L501.5,143.5 L507.0,143.7 L512.5,143.3 L518.0,143.6 L523.5,144.1 L529.0,143.3 L534.5,143.2 L540.0,143.2"/>
<text class="ts tc" x="295" y="292">số điểm n (thang log)</text>
<text class="ts" x="380" y="36">vùng tô: π ± 2·1.64/√n</text>
</svg>
<figcaption>Hình 1. Một lần chạy ước lượng π bằng phi tiêu khi số mũi tăng dần (xanh dương), trên trục log. Dải tô màu là π ± 2 sai số chuẩn, tức 2 · 1.64/√n. Ước lượng dao động mạnh lúc đầu, rồi ổn định dần trong dải đang hẹp lại; cứ tăng n lên 100 lần thì dải chỉ hẹp đi 10 lần. Lần chạy này kết thúc ở 3.132 sau 1,000 mũi và 3.135 sau 100,000 mũi.</figcaption>
</figure>

## Bộ ước lượng Monte Carlo {#the-monte-carlo-estimator}

Trò ném phi tiêu là một trường hợp đặc biệt của một công thức tổng quát. Để ước lượng một kỳ vọng $$\mu = \mathbb{E}_{X \sim p}[f(X)]$$ với một phân phối $$p$$ và một hàm $$f$$ nào đó, lấy các mẫu độc lập $$x_1, \dots, x_n \sim p$$ rồi tính trung bình:

$$
\hat\mu_n = \frac{1}{n} \sum_{i=1}^{n} f(x_i) .
$$

(Với π: $$X$$ là một điểm phân phối đều trong hình vuông và $$f(X) = 4 \cdot [X \text{ inside}]$$, tức bằng 4 nếu điểm nằm trong và 0 nếu nằm ngoài.) Có hai tính chất giúp phương pháp này hoạt động, cả hai đều đến từ [[Expectation and Variance]].

Thứ nhất, tính trung bình thì ước lượng luôn đúng, với bất kỳ số mẫu nào (**không chệch**). Thứ hai, phương sai của nó là $$\sigma^2/n$$: càng nhiều mẫu, càng ít nhiễu.

<details class="nb-more" markdown="1">
<summary markdown="span">Chứng minh cả hai tính chất</summary>

**Không chệch.** Theo tính tuyến tính của kỳ vọng,

$$
\mathbb{E}[\hat\mu_n] = \frac{1}{n} \sum_{i=1}^{n} \mathbb{E}[f(x_i)] = \frac{1}{n} \cdot n\mu = \mu .
$$

Xét trung bình, ước lượng cho đúng giá trị cần tìm, với mọi $$n$$, kể cả $$n = 1$$.

**Phương sai giảm theo 1/n.** Đặt $$\sigma^2 = \mathrm{Var}[f(X)]$$. Các mẫu độc lập với nhau, nên phương sai cộng được:

$$
\mathrm{Var}[\hat\mu_n] = \frac{1}{n^2} \sum_{i=1}^{n} \mathrm{Var}[f(x_i)] = \frac{n\sigma^2}{n^2} = \frac{\sigma^2}{n} .
$$

</details>

**Sai số chuẩn** (standard error) là căn bậc hai của nó, $$\sigma/\sqrt{n}$$. Theo định lý giới hạn trung tâm, $$\hat\mu_n$$ có phân phối xấp xỉ Gauss khi $$n$$ lớn, nên $$\hat\mu_n \pm 2\sigma/\sqrt{n}$$ xấp xỉ một khoảng 95%. Trong thực tế, $$\sigma$$ chưa biết và bạn thay vào đó độ lệch chuẩn mẫu của các $$f(x_i)$$.

Điều này có hai hệ quả:

- **Sai số giảm chậm.** Nhiều mẫu hơn 100 lần chỉ làm sai số nhỏ đi 10 lần, và muốn giảm sai số đi một nửa phải tính toán gấp 4 lần. Vì vậy giảm $$\sigma$$ thường có ích hơn tăng $$n$$: các phương pháp giảm phương sai trên mỗi mẫu (baseline, control variate, importance sampling, reparameterization trick) có thể quan trọng hơn số mẫu.
- **Tốc độ hội tụ không bị curse of dimensionality (lời nguyền số chiều).** Sai số $$\sigma/\sqrt{n}$$ không nhắc gì đến số chiều của $$X$$. Một lưới với 10 điểm trên mỗi trục cần $$10^{100}$$ lần tính trong 100 chiều; Monte Carlo chỉ cần số mẫu mà $$\sigma$$ đòi hỏi. Số chiều vẫn có thể gây hại thông qua chính $$\sigma$$, nhưng phương pháp này không mặc nhiên thất bại. Đó là lý do học máy, nơi $$X$$ là một bức ảnh hay một chuỗi, dựa rất nhiều vào việc lấy mẫu.

**Gradient của một mini-batch là một ước lượng Monte Carlo.** Loss huấn luyện là trung bình trên toàn tập dữ liệu, $$\nabla L = \mathbb{E}_{i \sim \text{uniform}}[\nabla \ell_i]$$. Một mini-batch gồm $$B$$ mẫu ngẫu nhiên là một ước lượng Monte Carlo của nó: không chệch, với phương sai $$\sigma^2/B$$. Mọi điều trong [[Stochastic Gradient Descent]] về nhiễu và batch size chính là mục này áp dụng cho gradient.

## Cách lấy mẫu {#how-to-draw-samples}

Bộ ước lượng cần các mẫu từ $$p$$. Máy tính cho bạn các số ngẫu nhiên phân phối đều $$U \sim \mathrm{Uniform}(0, 1)$$, và mẫu của các phân phối khác được tạo ra từ đó.

### Lấy mẫu bằng hàm ngược của CDF {#inverse-cdf-sampling}

Giả sử bạn cần các thời gian chờ ngẫu nhiên từ một phân phối mũ, nhưng máy tính chỉ cho các số phân phối đều giữa 0 và 1. Ý tưởng là coi một số đều như một thứ hạng. $$u = 0.5$$ nghĩa là "giá trị có một nửa phân phối nằm dưới nó", tức là trung vị. $$u = 0.9$$ nghĩa là "giá trị có 90% nằm dưới nó".

Hàm phân phối tích lũy $$F(x) = P(X \le x)$$ biến một giá trị thành thứ hạng của nó, nên hàm ngược $$F^{-1}$$ biến một thứ hạng thành giá trị. Với phân phối mũ có tham số tốc độ $$\lambda$$, $$F(x) = 1 - e^{-\lambda x}$$. Giải $$u = 1 - e^{-\lambda x}$$ được

$$
x = -\ln(1 - u)/\lambda .
$$

Với $$\lambda = 2$$:

| Số đều $$u$$ | 0.1 | 0.5 | 0.9 |
|---|---|---|---|
| Mẫu $$x$$ | 0.053 | 0.347 | 1.151 |

Cách này dùng được cho mọi phân phối liên tục: $$X = F^{-1}(U)$$ có đúng phân phối với CDF là $$F$$. Để kiểm tra, hãy tính xác suất để mẫu không vượt quá $$x$$:

$$
P(F^{-1}(U) \le x) = P(U \le F(x)) = F(x) .
$$

Bước thứ nhất áp hàm đồng biến $$F$$ lên cả hai vế; bước thứ hai dùng tính chất $$P(U \le a) = a$$ của biến đều $$U$$.

### Lấy mẫu token tiếp theo {#sampling-the-next-token}

Một mô hình ngôn ngữ đưa ra một phân phối categorical trên bộ từ vựng của nó. Phiên bản rời rạc của phương pháp hàm ngược CDF: xếp các xác suất nối tiếp nhau trên đoạn $$[0, 1]$$ và xem $$u$$ rơi vào đoạn nào. Với các token (cat, dog, bird) có xác suất $$(0.66, 0.24, 0.10)$$, các tổng tích lũy là $$(0.66, 0.90, 1.00)$$. Giá trị $$u = 0.8$$ rơi vào $$(0.66, 0.90]$$, nên mẫu là *dog*. Mỗi token được chọn với xác suất bằng độ dài đoạn của nó. [[Decoding and Sampling]] biến đổi phân phối trước (temperature, top-k, top-p) rồi làm đúng như thế này.

Một mẹo tương đương, hữu ích vì không cần chuẩn hóa: với các logit $$z_k$$, cộng thêm nhiễu Gumbel độc lập $$g_k = -\ln(-\ln u_k)$$ rồi lấy $$\arg\max_k (z_k + g_k)$$. Kết quả có phân phối $$\operatorname{softmax}(z)$$ (đây là **Gumbel-max trick**).

### Phân phối Gauss và reparameterization trick {#gaussians-and-the-reparameterization-trick}

Với một [[Gaussian|phân phối Gauss]], lấy mẫu nhiễu chuẩn tắc $$\varepsilon \sim \mathcal{N}(0, 1)$$ (các thư viện dùng những phép biến đổi như Box–Muller) rồi đặt

$$
x = \mu + \sigma \varepsilon .
$$

Nhân với $$\sigma$$ làm phương sai nhân lên $$\sigma^2$$, còn cộng $$\mu$$ làm dịch chuyển trung bình, nên $$x \sim \mathcal{N}(\mu, \sigma^2)$$.

**Vì sao dạng này quan trọng cho việc học.** Giả sử $$\mu$$ là đầu ra của một mạng nơ-ron, và việc huấn luyện cần thay đổi $$\mu$$ để trung bình của một hàm $$f(x)$$ nào đó nhỏ đi. Bạn cần đạo hàm của trung bình đó theo $$\mu$$. Nếu bộ sinh số ngẫu nhiên chỉ đưa cho bạn mẫu $$x = 3.5$$, không có gì cho biết $$x$$ sẽ thay đổi thế nào nếu $$\mu$$ khác đi.

Viết thành $$x = \mu + \sigma\varepsilon$$ thì biết được. Nhiễu $$\varepsilon$$ được rút ra trước, không cần biết $$\mu$$ hay $$\sigma$$, và hai tham số chỉ dịch chuyển và kéo giãn nó. Nếu tăng $$\mu$$ thêm 0.1 và giữ nguyên $$\varepsilon$$, mẫu cũng tăng thêm 0.1. Đây là **mẹo tái tham số hóa** (reparameterization trick).

**Một ví dụ.** Lấy $$f(x) = x^2$$, $$\mu = 3$$ và $$\sigma = 1$$. Trung bình thật là $$\mathbb{E}[x^2] = \mu^2 + \sigma^2$$, nên đạo hàm của nó theo $$\mu$$ là $$2\mu = 6$$. Giờ hãy ước lượng nó từ các mẫu. Mỗi mẫu cho $$f'(x) = 2x$$:

- $$\varepsilon = 0.5$$ cho $$x = 3.5$$ và ước lượng 7;
- $$\varepsilon = -0.5$$ cho $$x = 2.5$$ và ước lượng 5.

Trung bình của chúng là 6, đúng bằng giá trị thật.

**Tổng quát**, tính ngẫu nhiên không còn phụ thuộc vào các tham số, nên đạo hàm có thể đưa vào bên trong kỳ vọng:

$$
\frac{\partial}{\partial \mu}\, \mathbb{E}_{\varepsilon}\big[f(\mu + \sigma\varepsilon)\big] = \mathbb{E}_{\varepsilon}\big[f'(\mu + \sigma\varepsilon)\big],
$$

và chỉ một mẫu là đủ để ước lượng nó mà không bị chệch. Đây là cách [[Autoencoders and VAEs|VAE]] backpropagate xuyên qua mã ẩn được lấy mẫu của nó.

## Bộ ước lượng score-function {#the-score-function-estimator}

Đôi khi các mẫu là rời rạc, như token hay hành động. Bạn không thể nhích từ "cat" đi 0.1, nên không có $$\mu + \sigma\varepsilon$$ nào để lấy đạo hàm xuyên qua. Thứ mà tham số thay đổi được là *xác suất* của mỗi lựa chọn, nên ta lấy đạo hàm của xác suất.

**Một ví dụ.** Một mô hình trả lời "có" với xác suất $$\theta$$ và "không" với xác suất $$1 - \theta$$. "Có" được thưởng 3 và "không" được thưởng 1. Phần thưởng trung bình là $$3\theta + 1 \cdot (1 - \theta) = 1 + 2\theta$$, nên đạo hàm của nó theo $$\theta$$ là 2. Ta muốn tìm ra số 2 này chỉ từ các mẫu.

Ước lượng từ một mẫu là phần thưởng nhân với đạo hàm của log-xác suất của câu trả lời lấy được. Tại $$\theta = 0.5$$:

| Mẫu | Phần thưởng | Đạo hàm của log-xác suất | Tích |
|---|---|---|---|
| có | 3 | $$1/\theta = 2$$ | 6 |
| không | 1 | $$-1/(1 - \theta) = -2$$ | −2 |

Mỗi câu trả lời xuất hiện một nửa số lần, nên trung bình là $$(6 - 2)/2 = 2$$, đúng như mong đợi.

**Công thức tổng quát.** Với một phân phối $$p_\theta$$ có tham số $$\theta$$:

$$
\nabla_\theta\, \mathbb{E}_{x \sim p_\theta}[f(x)] = \sum_x f(x)\, \nabla_\theta p_\theta(x) = \sum_x f(x)\, p_\theta(x)\, \nabla_\theta \log p_\theta(x) = \mathbb{E}_{x \sim p_\theta}\big[f(x)\, \nabla_\theta \log p_\theta(x)\big] .
$$

Bước ở giữa dùng $$\nabla p = p\, \nabla \log p$$, tức đạo hàm của logarit. Bước này quan trọng vì kết quả lại là một kỳ vọng theo $$p_\theta$$, nên ta có thể ước lượng nó bằng cách lấy mẫu. Đây là **REINFORCE**, cốt lõi của [[Policy Gradients]] và của việc fine-tuning mô hình ngôn ngữ bằng reinforcement learning (RL). Vector $$\nabla_\theta \log p_\theta(x)$$ được gọi là **score**.

**Phương sai cao.** REINFORCE dùng được với mọi $$f$$, kể cả một phần thưởng không khả vi, nhưng từng ước lượng riêng lẻ có thể lệch xa: trong ví dụ, chúng là 6 và −2, còn giá trị thật là 2. Cách xử lý thường dùng là trừ một **baseline** $$b$$ khỏi phần thưởng, tức dùng $$(f(x) - b)$$. Với $$b = 2$$, phần thưởng trung bình trong ví dụ, hai tích trở thành $$(3 - 2) \cdot 2 = 2$$ và $$(1 - 2) \cdot (-2) = 2$$. Giờ cả hai đều đúng chính xác. Trong các bài toán thật vẫn còn nhiễu, nhưng baseline có thể giảm phương sai rất nhiều.

Trừ đi $$b$$ vẫn giữ ước lượng không chệch, vì trung bình của score bằng 0: $$\mathbb{E}[\nabla_\theta \log p_\theta] = \nabla_\theta \sum_x p_\theta(x) = \nabla_\theta 1 = 0$$.

## Importance sampling {#importance-sampling}

Đôi khi bạn không thể lấy mẫu từ $$p$$, hoặc lấy mẫu từ $$p$$ rất phí công vì phần đáng quan tâm của $$f$$ lại hiếm khi xảy ra. Khi đó, hãy lấy mẫu từ một phân phối $$q$$ dễ hơn, gọi là **phân phối đề xuất** (proposal), rồi sửa lại bằng trọng số. Nếu $$q$$ sinh ra một giá trị thường xuyên gấp năm lần so với $$p$$, hãy tính mỗi mẫu như vậy với trọng số $$1/5$$. Tổng quát, trọng số của một giá trị là $$w(x) = p(x)/q(x)$$:

$$
\mathbb{E}_{p}[f(X)] = \sum_x p(x) f(x) = \sum_x q(x)\, \frac{p(x)}{q(x)}\, f(x) = \mathbb{E}_{q}\big[w(X) f(X)\big], \qquad w(x) = \frac{p(x)}{q(x)} .
$$

(Điều tương tự cũng đúng với tích phân.) Importance sampling (lấy mẫu theo độ quan trọng) đòi hỏi $$q(x) > 0$$ ở mọi nơi mà $$p(x) f(x) \neq 0$$. Bộ ước lượng $$\frac1n \sum_i w(x_i) f(x_i)$$ với $$x_i \sim q$$ là không chệch.

### Một sự kiện hiếm {#a-rare-event}

Ước lượng $$P(X > 4)$$ với $$X \sim \mathcal{N}(0, 1)$$. Giá trị thật là $$3.17 \times 10^{-5}$$. Monte Carlo thông thường với $$n = 10{,}000$$ mẫu chỉ kỳ vọng được $$0.3$$ lần trúng: phần lớn các lần chạy không thấy lần nào và báo cáo 0. Sai số chuẩn tương đối của nó vào khoảng 180%.

Giờ hãy lấy mẫu từ $$q = \mathcal{N}(4, 1)$$, phân phối đặt một nửa số mẫu của nó ở bên phải 4. Trọng số là tỉ số giữa hai mật độ Gauss:

$$
w(x) = \frac{e^{-x^2/2}}{e^{-(x - 4)^2/2}} = e^{-4x + 8} .
$$

Với cùng 10,000 mẫu, sai số chuẩn tương đối giảm xuống còn khoảng 2%. Phương sai giảm vài nghìn lần, chỉ nhờ lấy mẫu đúng chỗ.

### Khi nào nó hỏng {#when-it-goes-wrong}

Importance sampling hỏng khi $$q$$ nhỏ ở nơi mà $$p\,\lvert f \rvert$$ lớn. Hiếm khi có mẫu rơi vào đó, nhưng khi có, trọng số $$p/q$$ của nó rất lớn. Khi đó, ước lượng trông ổn định trong một thời gian dài rồi bất ngờ nhảy vọt khi một mẫu có trọng số lớn xuất hiện. Phương sai, được quyết định bởi $$\mathbb{E}_q[w^2 f^2]$$, có thể rất lớn hoặc thậm chí vô hạn.

Có hai quy tắc kinh nghiệm để chọn $$q$$: nó nên có đuôi nặng hơn $$p$$, không phải nhẹ hơn, và $$q$$ lý tưởng tỉ lệ với $$p\,\lvert f \rvert$$.

Để kiểm tra một tập mẫu, hãy xem các trọng số chênh lệch nhau đến đâu. **Cỡ mẫu hiệu dụng** (effective sample size)

$$
\frac{(\sum_i w_i)^2}{\sum_i w_i^2}
$$

cho biết tập mẫu có trọng số của bạn đáng giá bằng bao nhiêu mẫu lấy từ $$p$$. Với 100 trọng số bằng nhau, nó bằng 100. Nếu một trọng số lớn hơn hẳn tất cả các trọng số khác, nó gần bằng 1.

Con số này không xét đến $$f$$: nó cho biết $$q$$ thay thế cho toàn bộ $$p$$ tốt đến đâu. Trong ví dụ sự kiện hiếm ở trên, nó chỉ khoảng 10 trên 10,000 mẫu, vậy mà ước lượng của $$P(X > 4)$$ chỉ sai khoảng 2%. Muốn đánh giá ước lượng cho một hàm $$f$$ cụ thể, hãy dùng $$w_i \lvert f(x_i) \rvert$$ thay cho $$w_i$$; ở ví dụ đó ta được khoảng 1,800.

Nếu $$p$$ chỉ được biết sai khác một hằng số, $$p = \tilde p / Z$$, hãy dùng trọng số **tự chuẩn hóa** (self-normalized) $$w_i / \sum_j w_j$$ tính từ $$\tilde p$$; $$Z$$ sẽ bị triệt tiêu, với cái giá là một độ chệch nhỏ. Khi đó $$q$$ phải phủ toàn bộ $$p$$, không chỉ phần mà $$f$$ quan tâm, vì trung bình của các trọng số phải ước lượng được $$Z$$.

Importance weight có mặt khắp nơi trong RL: các phương pháp off-policy đánh lại trọng số cho dữ liệu thu thập bởi một policy cũ bằng tỉ số $$\pi_{\text{new}}(a \mid s) / \pi_{\text{old}}(a \mid s)$$, vốn chỉ đáng tin khi hai policy còn gần nhau. PPO cắt (clip) tỉ số đó: khi nó ra khỏi một khoảng nhỏ quanh 1, hàm mục tiêu không còn thưởng cho việc thay đổi thêm nữa.

## Markov chain Monte Carlo {#markov-chain-monte-carlo}

Một số phân phối chỉ được biết sai khác một hằng số chuẩn hóa: $$p(x) = \tilde p(x)/Z$$, trong đó bạn tính được $$\tilde p(x)$$ nhưng không tính được $$Z$$. Trường hợp điển hình là một hậu nghiệm Bayes, $$p(\theta \mid \mathcal{D}) \propto p(\mathcal{D} \mid \theta)\, p(\theta)$$ ([[Bayes' Theorem]]). Bạn không thể lấy mẫu trực tiếp từ một $$p$$ như vậy, nhưng vẫn có thể so sánh hai điểm, vì $$Z$$ triệt tiêu trong tỉ số $$p(x')/p(x) = \tilde p(x')/\tilde p(x)$$.

**Markov chain Monte Carlo** (MCMC) dùng các tỉ số này để xây dựng một bước đi ngẫu nhiên (random walk) ghé thăm mỗi vùng thường xuyên đúng như $$p$$ quy định. Các điểm nó đi qua chính là các mẫu.

**Phiên bản đơn giản nhất.** Từ điểm hiện tại, đề xuất một bước ngẫu nhiên có khả năng như nhau theo cả hai chiều. Nếu điểm mới có $$\tilde p$$ cao hơn, hãy đi tới đó. Nếu thấp hơn, chỉ đi tới đó với xác suất bằng tỉ số, còn không thì ở lại.

Lấy hai điểm có $$\tilde p(x) = 2$$ và $$\tilde p(x') = 1$$. Các bước được đề xuất từ $$x$$ xuống $$x'$$ được chấp nhận một nửa số lần, còn các bước quay lên thì luôn được chấp nhận. Vậy bước đi rời $$x'$$ dễ gấp đôi so với rời $$x$$. Về lâu dài, nó ở $$x$$ nhiều thời gian gấp đôi, đúng như $$p$$ yêu cầu.

**Phiên bản tổng quát.** Thuật toán **Metropolis–Hastings** còn cho phép các phân phối đề xuất $$q(x' \mid x)$$ thiên về một số hướng, và sửa lại cho điều đó. Xuất phát từ điểm hiện tại $$x$$:

1. Đề xuất $$x' \sim q(x' \mid x)$$, ví dụ $$x' = x + 0.5\,\varepsilon$$ với $$\varepsilon$$ có phân phối Gauss.
2. Tính xác suất chấp nhận

   $$
   a = \min\left(1,\ \frac{\tilde p(x')\, q(x \mid x')}{\tilde p(x)\, q(x' \mid x)}\right) .
   $$

3. Với xác suất $$a$$, di chuyển tới $$x'$$; nếu không thì ở lại $$x$$ (và ghi $$x$$ vào tập mẫu thêm một lần nữa).

Với một phân phối đề xuất đối xứng, hai số hạng $$q$$ triệt tiêu nhau, và ta được phiên bản đơn giản ở trên.

**Vì sao nó hoạt động.** Gọi $$T(x \to x')$$ là xác suất để bước đi, khi đang ở $$x$$, di chuyển tới $$x'$$. Quy tắc chấp nhận làm cho lượng di chuyển giữa hai điểm bất kỳ bằng nhau theo cả hai chiều, gọi là **cân bằng chi tiết** (detailed balance):

$$
p(x)\, T(x \to x') = p(x')\, T(x' \to x) .
$$

Vậy nếu vị trí của bước đi đã có phân phối $$p$$, một bước nữa không làm phân phối đó thay đổi.

Cái giá phải trả: các mẫu liên tiếp tương quan với nhau, chuỗi cần một giai đoạn **burn-in** để quên đi điểm xuất phát, và $$n$$ mẫu tương quan chỉ có giá trị bằng ít mẫu độc lập hơn, nên quy luật $$\sigma/\sqrt{n}$$ chỉ đúng với một $$n$$ hiệu dụng nhỏ hơn.

Các phân phối đề xuất kiểu random walk hoạt động kém khi số chiều tăng; các bộ lấy mẫu dựa trên gradient (Hamiltonian Monte Carlo, Langevin dynamics — bước theo $$\nabla \log \tilde p$$ cộng thêm nhiễu) làm tốt hơn nhiều, và Langevin sampling chính là tiền thân của vòng lặp lấy mẫu trong [[Diffusion Models]].

Hình 2 kiểm chứng bằng số đo ba nhận định chính của bài này: quy luật $$1/\sqrt{n}$$, mức giảm phương sai của importance sampling với sự kiện hiếm, và cái giá của các mẫu MCMC tương quan.

<figure class="nb-fig">
<img src="/assets/img/notebook/monte-carlo-error-and-sampling.png" alt="Ba hình con. a: đồ thị log-log của sai số căn bậc hai trung bình bình phương của ước lượng pi bằng phi tiêu theo số mũi phi tiêu từ 10 đến 100,000; các điểm đo nằm trên đường 1.64 chia căn n, hệ số góc khớp được là âm 0.502. b: biểu đồ cột của 2,000 ước lượng P(X lớn hơn 4), mỗi ước lượng dùng 10,000 mẫu; Monte Carlo thông thường trả về 0 trong 74% số lần chạy, 10 mũ âm 4 trong 22%, 2 nhân 10 mũ âm 4 trong 4% và 3 nhân 10 mũ âm 4 trong 0.4%, trong khi mọi lần chạy importance sampling đều nằm trong phạm vi 0.24 nhân 10 mũ âm 5 quanh giá trị thật 3.17 nhân 10 mũ âm 5. c: quỹ đạo của hai chuỗi Metropolis-Hastings trên một mật độ hai đỉnh; với bước 2.5, chuỗi nhảy qua lại liên tục giữa hai đỉnh gần âm 2 và dương 2, còn với bước 0.2, nó ở gần âm 2 suốt 1,500 bước được hiển thị." loading="lazy">
<figcaption>Hình 2. Sai số Monte Carlo, đo được. (a) Qua 2,000 lần chơi lặp lại, sai số giảm đúng theo 1/√n. (b) Một biến cố hiếm: lấy mẫu thông thường đa phần trả lời 0, lấy mẫu theo độ quan trọng thì lần nào cũng đúng. (c) Một bước đi ngẫu nhiên giữa hai đỉnh: bước quá nhỏ thì kẹt lại ở đỉnh đầu tiên. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Hình vẽ riêng cho notebook này (mô phỏng).</span></figcaption>
</figure>

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Đại lượng $$f(X)$$ có độ lệch chuẩn 2. Cần bao nhiêu mẫu độc lập để sai số chuẩn của ước lượng Monte Carlo là 0.01, và bao nhiêu để là 0.001?</summary>

Sai số chuẩn là $$\sigma/\sqrt{n}$$, nên $$n = (\sigma / \text{error})^2$$: $$(2/0.01)^2 = 40{,}000$$ mẫu, và $$(2/0.001)^2 = 4{,}000{,}000$$ mẫu để có thêm một chữ số thập phân. Giảm sai số mười lần tốn gấp trăm lần số mẫu.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Biến số ngẫu nhiên đều $$u = 0.75$$ thành một mẫu của phân phối mũ với tham số $$\lambda = 0.5$$.</summary>

Lấy hàm ngược của $$F(x) = 1 - e^{-\lambda x}$$: $$x = -\ln(1 - u)/\lambda = -\ln(0.25)/0.5 = 1.386/0.5 \approx 2.77$$. Vì $$F(2.77) = 0.75$$, đây là phân vị thứ 75 của phân phối (xem [Lấy mẫu bằng hàm ngược của CDF](#inverse-cdf-sampling)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một VAE lấy mẫu mã ẩn theo $$x \sim \mathcal{N}(\mu, \sigma^2)$$. Vì sao lại viết mẫu dưới dạng $$\mu + \sigma\varepsilon$$ với $$\varepsilon \sim \mathcal{N}(0, 1)$$ thay vì lấy mẫu trực tiếp?</summary>

Một mẫu lấy trực tiếp từ $$\mathcal{N}(\mu, \sigma^2)$$ đi ra từ bộ sinh số ngẫu nhiên, nơi quy tắc chuỗi không đi xuyên qua được, nên loss không có gradient theo $$\mu$$ và $$\sigma$$. Trong $$\mu + \sigma\varepsilon$$, phần ngẫu nhiên nằm ở $$\varepsilon$$, vốn không phụ thuộc vào tham số, và mẫu trở thành một hàm khả vi bình thường của $$\mu$$ và $$\sigma$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bốn mẫu importance sampling có trọng số 1, 1, 1 và 7. Cỡ mẫu hiệu dụng của chúng là bao nhiêu, và con số đó cho biết điều gì?</summary>

$$(\sum_i w_i)^2 / \sum_i w_i^2 = 10^2 / (1 + 1 + 1 + 49) = 100/52 \approx 1.9$$. Bốn mẫu chỉ đáng giá khoảng hai mẫu độc lập, vì một mẫu nặng chi phối cả ước lượng. Cỡ mẫu hiệu dụng nhỏ là dấu hiệu phân phối đề xuất $$q$$ khác xa $$p$$: có những vùng mà $$p$$ lớn nhưng $$q$$ lại nhỏ.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một chuỗi Metropolis–Hastings chấp nhận 95% số đề xuất. Đó có phải dấu hiệu nó đang lấy mẫu tốt không?</summary>

Không. Tỉ lệ chấp nhận rất cao thường nghĩa là bước đề xuất quá nhỏ: gần như mọi bước đều được chấp nhận, nhưng chuỗi hầu như không di chuyển, các mẫu tương quan mạnh với nhau và có thể không bao giờ tới được các đỉnh khác. Trong Hình 2c, chuỗi có tỉ lệ chấp nhận 90% chỉ có cỡ mẫu hiệu dụng khoảng 4 trong 5,000 bước; chuỗi có 37% thì khoảng 311.

</details>

## Tìm hiểu thêm {#learn-more}

- [Deep Learning book](https://www.deeplearningbook.org/): chương 17 (Monte Carlo Methods), lấy mẫu, importance sampling và Markov chain Monte Carlo.
- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): các phần về lấy mẫu và mô phỏng, và định lý giới hạn trung tâm đứng sau sai số $$1/\sqrt{n}$$.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): các chương về suy luận Monte Carlo trong quyển 2.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Đo sai số Monte Carlo. (a) Sai số căn bậc hai trung bình bình phương (RMSE) của ước lượng π bằng phi tiêu, qua 2,000 lần chạy độc lập ở mỗi giá trị n. Các điểm nằm đúng trên đường dự đoán 1.64/√n (tại n = 1,000, sai số đo được là 0.052, như đã tính ở trên); một đường thẳng khớp với các điểm có hệ số góc −0.502 trên trục log-log.

(b) Sự kiện hiếm P(X > 4) = 3.17 × 10⁻⁵, được ước lượng 2,000 lần, mỗi lần với 10,000 mẫu. Monte Carlo thông thường chỉ có thể trả về bội số của 10⁻⁴: nó báo 0 trong 74% số lần chạy và cho kết quả lớn gấp ba giá trị thật ở hầu hết các lần còn lại, độ lệch chuẩn tương đối là 176%. Importance sampling từ N(4, 1) có độ lệch chuẩn tương đối 2.2%, phương sai nhỏ hơn khoảng 6,600 lần, và không lần chạy nào lệch quá 0.24 × 10⁻⁵.

(c) Metropolis–Hastings trên một mật độ có 30% xác suất tập trung gần −2 và 70% gần +2, cả hai chuỗi đều bắt đầu tại −2. Với bước đề xuất Gauss có độ lệch chuẩn 2.5, 37% số đề xuất được chấp nhận và chuỗi nhảy qua lại giữa hai đỉnh; qua 5,000 bước, cỡ mẫu hiệu dụng của nó khoảng 311. Với bước 0.2, 90% được chấp nhận, nhưng chuỗi chỉ bò quanh đỉnh thứ nhất trong suốt 1,500 bước được hiển thị, và 5,000 bước của nó chỉ đáng giá khoảng 4 mẫu độc lập. Tỉ lệ chấp nhận cao không phải là dấu hiệu của một bộ lấy mẫu tốt.

</div>
