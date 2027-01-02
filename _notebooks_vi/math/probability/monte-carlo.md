---
title: Sampling and Monte Carlo
subtitle: "Lấy mẫu và phương pháp Monte Carlo"
updated: 2027-01-02
order: 6
tags: [probability, sampling]
aliases: [Monte Carlo]
---

> **Vì sao quan trọng?** Nhiều giá trị trung bình trong học máy không thể tính chính xác, ví dụ sai số trung bình của một mô hình trên mọi đầu vào có thể có. Nhưng ta có thể *ước lượng* chúng: lấy các mẫu ngẫu nhiên rồi tính trung bình trên các mẫu đó. Đây là phương pháp Monte Carlo. Việc huấn luyện bằng những nhóm mẫu nhỏ ngẫu nhiên dùng nó, và việc học bằng thử và sai (học tăng cường) cũng vậy. Sai số giảm theo $$1/\sqrt{n}$$ với số mẫu $$n$$, nên bạn có thể tính trước việc thêm mẫu giúp được bao nhiêu.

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
- **Rồi nó tiến gần đến π**, và lần chạy mới nào cũng vậy.
- **Độ chính xác rất đắt.** Dải xám cho biết ước lượng thường lệch bao nhiêu. Gấp 100 lần số phi tiêu chỉ làm dải này hẹp đi 10 lần. Để sai số thường gặp là 0.005, tức đúng hai chữ số thập phân, bạn cần khoảng 100,000 mũi.

Ném $$n$$ mũi phi tiêu vào một hình vuông có cạnh bằng 1, sao cho mọi điểm đều có khả năng trúng như nhau. Đếm xem bao nhiêu mũi rơi vào trong phần tư hình tròn bán kính 1 quanh một góc, tức là vào các điểm có $$x^2 + y^2 \le 1$$. Cả hình tròn bán kính 1 có diện tích $$\pi$$, nên phần tư hình tròn có diện tích $$\pi/4$$. Hình vuông có diện tích 1, nên mỗi mũi phi tiêu rơi vào trong với xác suất $$p = \pi/4 \approx 0.785$$. Nếu $$k$$ trong số $$n$$ mũi rơi vào trong, thì $$k/n \approx \pi/4$$. Nhân với 4 ta được ước lượng, viết với dấu mũ:

$$
\hat\pi = 4\,\frac{k}{n} .
$$

Một lần chạy với $$n = 1000$$ cho $$k = 783$$, nên $$\hat\pi = 3.132$$, lệch $$0.010$$. Ta nên kỳ vọng lệch bao nhiêu? Tính mỗi mũi là 1 nếu nó rơi vào trong và 0 nếu không, viết là $$[\text{inside}]$$. Một biến có/không như vậy có phương sai $$p(1 - p) = 0.785 \cdot 0.215 = 0.169$$. Vì $$\hat\pi$$ là trung bình của $$4 \cdot [\text{inside}]$$ trên tất cả các mũi, phần đóng góp của một mũi có độ lệch chuẩn $$4\sqrt{0.169} = 1.64$$. Lấy trung bình $$n$$ mũi độc lập sẽ chia con số đó cho $$\sqrt{n}$$ ([[Expectation and Variance]]). Kết quả là sai số thường gặp của ước lượng, gọi là **sai số chuẩn** (standard error):

$$
\text{standard error} = \frac{1.64}{\sqrt{1000}} \approx 0.052 .
$$

Khoảng 95% số lần chạy với 1000 mũi cho kết quả cách π không quá hai sai số chuẩn, tức là trong khoảng từ 3.04 đến 3.24. Sai số 0.010 ở lần chạy của ta là do may mắn. Muốn có π chính xác tới ba chữ số thập phân, tức sai số chuẩn 0.0005, hãy đặt $$1.64/\sqrt{n} = 0.0005$$ rồi giải ra: $$n = (1.64/0.0005)^2 \approx 10^7$$ mũi phi tiêu. Monte Carlo không phải là cách hay để tính π, vì đã có những công thức tính nhanh. Với nhiều giá trị trung bình trong học máy thì không có công thức nào, và khi đó lấy mẫu thường là cách duy nhất.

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
<figcaption>Hình 1. Một lần chạy ước lượng π bằng phi tiêu khi số mũi tăng dần (xanh dương). Trên trục ngang (trục log), những khoảng cách bằng nhau ứng với số lần gấp bằng nhau (10, 100, 1,000). Dải tô màu là π ± 2 sai số chuẩn, tức 2 · 1.64/√n. Ước lượng dao động mạnh lúc đầu, rồi ổn định dần trong dải đang hẹp lại; cứ tăng n lên 100 lần thì dải chỉ hẹp đi 10 lần. Lần chạy này kết thúc ở 3.132 sau 1,000 mũi và 3.135 sau 100,000 mũi.</figcaption>
</figure>

## Bộ ước lượng Monte Carlo {#the-monte-carlo-estimator}

Trò ném phi tiêu là một trường hợp đặc biệt của một công thức tổng quát. Giả sử bạn cần giá trị trung bình $$\mu$$ của một hàm $$f(X)$$, trong đó $$X$$ là ngẫu nhiên với phân phối $$p$$. Ta viết $$\mu = \mathbb{E}_{X \sim p}[f(X)]$$. Hãy lấy các mẫu độc lập $$x_1, \dots, x_n$$ từ $$p$$ rồi tính trung bình của $$f$$ trên các mẫu đó:

$$
\hat\mu_n = \frac{1}{n} \sum_{i=1}^{n} f(x_i) .
$$

(Với π: $$X$$ là một điểm phân phối đều trong hình vuông và $$f(X) = 4 \cdot [X \text{ inside}]$$, tức bằng 4 nếu điểm nằm trong và 0 nếu nằm ngoài.) Phương pháp này hoạt động nhờ hai tính chất, cả hai đều đến từ [[Expectation and Variance]].

Thứ nhất, tính trung bình thì ước lượng luôn đúng, với bất kỳ số mẫu nào (**không chệch**). Thứ hai, phương sai của nó là $$\sigma^2/n$$, trong đó $$\sigma^2$$ là phương sai của $$f(X)$$ với một mẫu duy nhất. Vì vậy nó tiến gần đến $$\mu$$ khi $$n$$ tăng.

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

Sai số chuẩn là căn bậc hai của phương sai này, $$\sigma/\sqrt{n}$$. Theo định lý giới hạn trung tâm ([[Gaussian Distribution]]), $$\hat\mu_n$$ có phân phối xấp xỉ Gauss khi $$n$$ lớn. Vì vậy trong khoảng 95% trường hợp, giá trị thật $$\mu$$ nằm giữa $$\hat\mu_n - 2\sigma/\sqrt{n}$$ và $$\hat\mu_n + 2\sigma/\sqrt{n}$$. Trong thực tế bạn không biết $$\sigma$$, nên bạn dùng độ lệch chuẩn của các giá trị $$f(x_1), \dots, f(x_n)$$ thu được để thay thế.

Điều này có hai hệ quả:

- **Sai số giảm chậm.** Nhiều mẫu hơn 100 lần chỉ làm sai số nhỏ đi 10 lần, và muốn giảm sai số đi một nửa phải tính toán gấp 4 lần. Nếu một cách lấy mẫu khác làm $$\sigma$$ nhỏ đi mười lần, điều đó có giá trị bằng lấy thêm gấp 100 lần số mẫu. Hai phương pháp như vậy được giải thích ở dưới: baseline và importance sampling.
- **Số chiều không xuất hiện trong sai số.** Nếu không lấy mẫu, bạn có thể tính $$f$$ trên một lưới điểm đều đặn. Với 10 điểm trên mỗi trục, ta cần 10 điểm trong một chiều, 100 điểm trong hai chiều và $$10^{100}$$ điểm trong 100 chiều, một việc không thể làm được. Còn sai số Monte Carlo là $$\sigma/\sqrt{n}$$ với số chiều bất kỳ. (Bản thân $$\sigma$$ có thể lớn hơn khi số chiều cao, nên các bài toán ở đó vẫn có thể khó.) Trong học máy, $$X$$ thường là một bức ảnh hay một đoạn văn bản với hàng nghìn con số, nên người ta lấy mẫu chứ không dùng lưới.

**Gradient của một mini-batch là một ước lượng Monte Carlo.** Loss huấn luyện $$L$$ là trung bình của các loss $$\ell_i$$ trên mọi mẫu huấn luyện $$i$$, nên gradient của nó là trung bình của các gradient tương ứng: $$\nabla L = \mathbb{E}_{i \sim \text{uniform}}[\nabla \ell_i]$$, trong đó "uniform" (đều) nghĩa là mọi mẫu được tính như nhau. Trung bình trên một mini-batch gồm $$B$$ mẫu chọn ngẫu nhiên là một ước lượng Monte Carlo của nó: không chệch, với phương sai $$\sigma^2/B$$ cho mỗi thành phần của gradient, nếu các mẫu được rút độc lập. [[Stochastic Gradient Descent]] dùng điều này để bàn về nhiễu và batch size.

## Cách lấy mẫu {#how-to-draw-samples}

Bộ ước lượng cần các mẫu từ $$p$$. Máy tính cho bạn các số ngẫu nhiên phân phối đều $$U \sim \mathrm{Uniform}(0, 1)$$, tức là các số giữa 0 và 1 mà không số nào được ưu tiên, và mẫu của các phân phối khác được tạo ra từ đó.

### Lấy mẫu bằng hàm ngược của CDF {#inverse-cdf-sampling}

Giả sử bạn cần các thời gian chờ ngẫu nhiên từ một phân phối mũ ([[Random Variables and Distributions]]), nhưng máy tính chỉ cho các số phân phối đều giữa 0 và 1. Ý tưởng là coi một số đều $$u$$ như một thứ hạng, tức phần của phân phối nằm dưới giá trị ta cần tìm. $$u = 0.5$$ nghĩa là "giá trị có một nửa phân phối nằm dưới nó", tức là trung vị. $$u = 0.9$$ nghĩa là "giá trị có 90% nằm dưới nó".

Hàm phân phối tích lũy $$F(x) = P(X \le x)$$ biến một giá trị thành thứ hạng của nó, nên hàm ngược $$F^{-1}$$ biến một thứ hạng thành giá trị. Với phân phối mũ có tham số tốc độ $$\lambda$$ (số sự kiện trung bình trong một đơn vị thời gian), $$F(x) = 1 - e^{-\lambda x}$$. Giải $$u = 1 - e^{-\lambda x}$$ được

$$
x = -\ln(1 - u)/\lambda .
$$

Với $$\lambda = 2$$ và $$u = 0.5$$, ta được $$-\ln(0.5)/2 = 0.693/2 \approx 0.347$$. Thêm hai lần rút nữa:

| Số đều $$u$$ | 0.1 | 0.5 | 0.9 |
|---|---|---|---|
| Mẫu $$x$$ | 0.053 | 0.347 | 1.151 |

Cách này dùng được cho mọi phân phối liên tục: $$X = F^{-1}(U)$$ có đúng phân phối với CDF là $$F$$. Để kiểm tra, hãy tính xác suất để mẫu không vượt quá $$x$$:

$$
P(F^{-1}(U) \le x) = P(U \le F(x)) = F(x) .
$$

Bước thứ nhất áp hàm đồng biến $$F$$ lên cả hai vế; bước thứ hai dùng tính chất $$P(U \le a) = a$$ của biến đều $$U$$.

### Lấy mẫu token tiếp theo {#sampling-the-next-token}

Một mô hình ngôn ngữ gán một xác suất cho mỗi token trong bộ từ vựng, tức danh sách các mảnh từ của nó. Để rút ra một token, hãy dùng phiên bản rời rạc của phương pháp hàm ngược CDF: xếp các xác suất nối tiếp nhau trên đoạn $$[0, 1]$$ và xem $$u$$ rơi vào đoạn nào. Với các token (cat, dog, bird) có xác suất $$(0.66, 0.24, 0.10)$$, các tổng tích lũy là $$(0.66, 0.90, 1.00)$$. Giá trị $$u = 0.8$$ rơi vào $$(0.66, 0.90]$$, nên mẫu là *dog*. Mỗi token được chọn với xác suất bằng độ dài đoạn của nó. Trong thực tế, người ta thường biến đổi các xác suất trước, ví dụ bỏ đi những token rất ít khả năng ([[Decoding and Sampling]]), rồi rút một token đúng theo cách này.

Có một cách thứ hai cho cùng kết quả. Trước hết, mô hình tính một điểm số $$z_k$$ cho mỗi token $$k$$, gọi là logit. Thông thường, hàm [[Softmax]] biến các điểm số này thành các xác suất có tổng bằng 1. **Gumbel-max trick** bỏ qua bước này: rút một số đều $$u_k$$ cho mỗi token, cộng nhiễu $$g_k = -\ln(-\ln u_k)$$ vào điểm số của nó, rồi chọn token có tổng lớn nhất, $$\arg\max_k (z_k + g_k)$$. Khi đó mỗi token được chọn với đúng xác suất mà softmax sẽ gán cho nó.

### Phân phối Gauss và reparameterization trick {#gaussians-and-the-reparameterization-trick}

Với một [[Gaussian|phân phối Gauss]], hãy rút một số $$\varepsilon \sim \mathcal{N}(0, 1)$$ có trung bình 0 và phương sai 1. Thư viện tính toán số nào cũng có hàm cho việc này. Rồi đặt

$$
x = \mu + \sigma \varepsilon .
$$

Nhân với $$\sigma$$ làm phương sai nhân lên $$\sigma^2$$, còn cộng $$\mu$$ làm dịch chuyển trung bình, nên $$x \sim \mathcal{N}(\mu, \sigma^2)$$.

**Vì sao dạng này quan trọng cho việc học.** Giả sử $$\mu$$ là đầu ra của một mạng nơ-ron, và việc huấn luyện cần thay đổi $$\mu$$ để trung bình của một hàm $$f(x)$$ nào đó nhỏ đi. Bạn cần đạo hàm của trung bình đó theo $$\mu$$. Nếu bộ sinh số ngẫu nhiên chỉ đưa cho bạn mẫu $$x = 3.5$$, không có gì cho biết $$x$$ sẽ thay đổi thế nào nếu $$\mu$$ khác đi.

Viết thành $$x = \mu + \sigma\varepsilon$$ thì biết được. Nhiễu $$\varepsilon$$ được rút ra trước, không cần biết $$\mu$$ hay $$\sigma$$, và hai tham số chỉ dịch chuyển và kéo giãn nó. Nếu tăng $$\mu$$ thêm 0.1 và giữ nguyên $$\varepsilon$$, mẫu cũng tăng thêm 0.1. Đây là **mẹo tái tham số hóa** (reparameterization trick).

**Một ví dụ.** Lấy $$f(x) = x^2$$, $$\mu = 3$$ và $$\sigma = 1$$. Trung bình thật là $$\mathbb{E}[x^2] = \mu^2 + \sigma^2$$ (vì phương sai bằng trung bình của bình phương trừ bình phương của trung bình), nên đạo hàm của nó theo $$\mu$$ là $$2\mu = 6$$. Giờ hãy ước lượng số 6 này từ các mẫu. Tăng $$\mu$$ một chút thì $$x$$ tăng đúng bằng chừng đó, nên $$x^2$$ thay đổi với tốc độ $$2x$$. Vì vậy mỗi mẫu cho ước lượng $$f'(x) = 2x$$:

- $$\varepsilon = 0.5$$ cho $$x = 3.5$$ và ước lượng 7;
- $$\varepsilon = -0.5$$ cho $$x = 2.5$$ và ước lượng 5.

Trung bình của chúng là 6, đúng bằng giá trị thật.

**Tổng quát**, phân phối của $$\varepsilon$$ không phụ thuộc vào $$\mu$$ hay $$\sigma$$. Vì vậy đạo hàm của trung bình bằng trung bình của các đạo hàm:

$$
\frac{\partial}{\partial \mu}\, \mathbb{E}_{\varepsilon}\big[f(\mu + \sigma\varepsilon)\big] = \mathbb{E}_{\varepsilon}\big[f'(\mu + \sigma\varepsilon)\big],
$$

Vế phải là một kỳ vọng, nên ta có thể ước lượng nó bằng cách lấy mẫu. Ngay cả một mẫu duy nhất cũng đúng nếu xét trung bình. [[Autoencoders and VAEs|VAE]] được huấn luyện theo cách này: chúng mô tả mỗi đầu vào bằng một vector ngẫu nhiên ngắn, và đạo hàm của loss phải đi xuyên qua lần rút ngẫu nhiên đó.

## Bộ ước lượng score-function {#the-score-function-estimator}

Đôi khi các mẫu không phải là những con số trên một thang liên tục mà là các lựa chọn tách rời, như các từ hay các nước đi trong một trò chơi. Bạn không thể nhích từ "cat" đi 0.1, nên phương pháp ở trên không dùng được. Thứ mà tham số thay đổi được là *xác suất* của mỗi lựa chọn, nên ta lấy đạo hàm của xác suất.

**Một ví dụ.** Một mô hình trả lời "có" với xác suất $$\theta$$ và "không" với xác suất $$1 - \theta$$. "Có" được thưởng 3 và "không" được thưởng 1. Phần thưởng trung bình là $$3\theta + 1 \cdot (1 - \theta) = 1 + 2\theta$$, nên đạo hàm của nó theo $$\theta$$ là 2. Ta muốn tìm ra số 2 này chỉ từ các mẫu.

Ước lượng từ một mẫu là phần thưởng nhân với đạo hàm của log-xác suất của câu trả lời lấy được. (Công thức tổng quát ở dưới cho thấy vì sao.) Đạo hàm của $$\log \theta$$ là $$1/\theta$$, còn của $$\log(1 - \theta)$$ là $$-1/(1 - \theta)$$. Tại $$\theta = 0.5$$:

| Mẫu | Phần thưởng | Đạo hàm của log-xác suất | Tích |
|---|---|---|---|
| có | 3 | $$1/\theta = 2$$ | 6 |
| không | 1 | $$-1/(1 - \theta) = -2$$ | −2 |

Mỗi câu trả lời xuất hiện một nửa số lần, nên trung bình là $$(6 - 2)/2 = 2$$, đúng bằng đạo hàm ta đã tính ở trên.

**Công thức tổng quát.** Với một phân phối $$p_\theta$$ có tham số $$\theta$$ và một phần thưởng $$f(x)$$, trong đó $$\nabla_\theta$$ là gradient theo $$\theta$$:

$$
\nabla_\theta\, \mathbb{E}_{x \sim p_\theta}[f(x)] = \sum_x f(x)\, \nabla_\theta p_\theta(x) = \sum_x f(x)\, p_\theta(x)\, \nabla_\theta \log p_\theta(x) = \mathbb{E}_{x \sim p_\theta}\big[f(x)\, \nabla_\theta \log p_\theta(x)\big] .
$$

Bước ở giữa dùng $$\nabla p = p\, \nabla \log p$$, tức quy tắc $$(\log p)' = p'/p$$ giải ra theo $$p'$$. Sau bước này, tổng có dạng "xác suất nhân với một thứ gì đó", nên nó lại là một kỳ vọng theo $$p_\theta$$, và ta có thể ước lượng nó bằng cách lấy mẫu. Phương pháp này gọi là **REINFORCE**. Nó là cốt lõi của [[Policy Gradients]], cách huấn luyện một chương trình bằng cách thưởng cho các hành động tốt, và cũng được dùng để huấn luyện mô hình ngôn ngữ với phần thưởng cho các câu trả lời tốt. Vector $$\nabla_\theta \log p_\theta(x)$$ được gọi là **score**.

**Phương sai cao.** REINFORCE dùng được với mọi phần thưởng $$f$$, kể cả một phần thưởng không có đạo hàm, như "1 nếu câu trả lời đúng, ngược lại là 0". Nhưng từng ước lượng riêng lẻ có thể lệch xa: trong ví dụ, chúng là 6 và −2, còn giá trị thật là 2. Cách xử lý thường dùng là trừ một **baseline** $$b$$ khỏi phần thưởng, tức dùng $$(f(x) - b)$$. Với $$b = 2$$, phần thưởng trung bình trong ví dụ, hai tích trở thành $$(3 - 2) \cdot 2 = 2$$ và $$(1 - 2) \cdot (-2) = 2$$. Giờ cả hai đều đúng chính xác, và phương sai bằng 0. Trong các bài toán thật có nhiều hơn hai kết quả thì vẫn còn nhiễu, nhưng một baseline gần với phần thưởng trung bình thường làm nhiễu giảm đi.

Trừ đi $$b$$ không làm thay đổi trung bình của ước lượng. Phép trừ này bớt đi $$b$$ lần score, mà trung bình của score bằng 0, vì các xác suất luôn có tổng bằng 1: $$\mathbb{E}[\nabla_\theta \log p_\theta] = \nabla_\theta \sum_x p_\theta(x) = \nabla_\theta 1 = 0$$.

## Importance sampling {#importance-sampling}

Đôi khi bạn không thể lấy mẫu từ $$p$$. Hoặc bạn lấy được, nhưng hầu hết các mẫu đều vô ích, vì $$f$$ bằng 0 trừ ở những giá trị rất hiếm. Khi đó, hãy lấy mẫu từ một phân phối $$q$$ dễ hơn, gọi là **phân phối đề xuất** (proposal), rồi sửa lại bằng trọng số. Nếu $$q$$ sinh ra một giá trị thường xuyên gấp năm lần so với $$p$$, hãy tính mỗi mẫu như vậy với trọng số $$1/5$$. Tổng quát, trọng số của một giá trị là $$w(x) = p(x)/q(x)$$:

$$
\mathbb{E}_{p}[f(X)] = \sum_x p(x) f(x) = \sum_x q(x)\, \frac{p(x)}{q(x)}\, f(x) = \mathbb{E}_{q}\big[w(X) f(X)\big], \qquad w(x) = \frac{p(x)}{q(x)} .
$$

(Điều tương tự cũng đúng với tích phân.) Importance sampling (lấy mẫu theo độ quan trọng) đòi hỏi $$q(x) > 0$$ ở mọi nơi mà $$p(x) f(x) \neq 0$$, nếu không thì một số giá trị quan trọng sẽ không bao giờ được rút ra. Vế phải là một kỳ vọng theo $$q$$, nên hãy rút $$x_i$$ từ $$q$$ và dùng trung bình $$\frac1n \sum_i w(x_i) f(x_i)$$. Ước lượng này không chệch.

### Một sự kiện hiếm {#a-rare-event}

Ước lượng $$P(X > 4)$$ với $$X \sim \mathcal{N}(0, 1)$$. Ở đây $$f(x)$$ bằng 1 nếu $$x > 4$$ và bằng 0 nếu không. Giá trị thật là $$3.17 \times 10^{-5}$$, khoảng 1 trên 32,000. Monte Carlo thông thường với $$n = 10{,}000$$ mẫu trung bình chỉ được $$10{,}000 \cdot 3.17 \times 10^{-5} \approx 0.3$$ mẫu lớn hơn 4, nên phần lớn các lần chạy không thấy mẫu nào và báo cáo 0. Sai số chuẩn chia cho giá trị thật vào khoảng $$1/\sqrt{0.317} \approx 1.8$$, tức 180%.

Giờ hãy lấy mẫu từ $$q = \mathcal{N}(4, 1)$$, phân phối đặt một nửa số mẫu của nó ở bên phải 4. Trọng số là tỉ số giữa hai mật độ Gauss. Các hệ số đứng trước bằng nhau nên triệt tiêu, còn ở số mũ thì $$-x^2/2 + (x - 4)^2/2 = -4x + 8$$:

$$
w(x) = \frac{e^{-x^2/2}}{e^{-(x - 4)^2/2}} = e^{-4x + 8} .
$$

Chẳng hạn, một mẫu tại $$x = 4.5$$ chỉ được tính là $$e^{-10} \approx 0.00005$$. Với cùng 10,000 mẫu, sai số chuẩn tương đối giảm từ 180% xuống còn khoảng 2%. Phương sai, tức bình phương của nó, nhỏ đi vài nghìn lần, chỉ vì các mẫu rơi vào nơi $$f$$ khác 0.

### Khi nào nó hỏng {#when-it-goes-wrong}

Importance sampling hỏng khi $$q$$ nhỏ ở nơi mà $$p\,\lvert f \rvert$$ lớn. Hiếm khi có mẫu rơi vào đó, nhưng khi có, trọng số $$p/q$$ của nó rất lớn. Khi đó, ước lượng trông ổn định trong một thời gian dài rồi nhảy vọt khi một mẫu có trọng số lớn như vậy xuất hiện. Phương sai phụ thuộc vào $$\mathbb{E}_q[w^2 f^2]$$, và đại lượng này thậm chí có thể vô hạn.

Có hai quy tắc giúp chọn $$q$$. Ở xa trung tâm, tức ở phần đuôi, $$q$$ không nên giảm nhanh hơn $$p$$, vì nếu không các trọng số $$p/q$$ ở đó sẽ rất lớn. Và $$q$$ nên lớn ở nơi $$p\,\lvert f \rvert$$ lớn. Phương sai đạt giá trị nhỏ nhất khi $$q$$ tỉ lệ với $$p\,\lvert f \rvert$$.

Để kiểm tra một tập mẫu, hãy xem các trọng số chênh lệch nhau đến đâu. **Cỡ mẫu hiệu dụng** (effective sample size)

$$
\frac{(\sum_i w_i)^2}{\sum_i w_i^2}
$$

cho biết tập mẫu có trọng số của bạn đáng giá khoảng bao nhiêu mẫu lấy trực tiếp từ $$p$$. Với 100 trọng số bằng 1, nó là $$100^2/100 = 100$$. Nếu một trọng số lớn hơn hẳn tất cả các trọng số khác, nó gần bằng 1, vì khi đó chỉ một mẫu này quyết định kết quả.

Con số này không xét đến $$f$$. Nó cho biết các mẫu từ $$q$$ thay thế được các mẫu từ $$p$$ tốt đến đâu cho một câu hỏi bất kỳ. Trong ví dụ sự kiện hiếm, $$q$$ hầu như không bao giờ cho mẫu gần 0, nơi $$p$$ có phần lớn xác suất, nên cỡ mẫu hiệu dụng chỉ khoảng 10 trên 10,000. Với câu hỏi "khả năng $$X > 4$$ là bao nhiêu?" thì điều này không gây hại, và ước lượng chỉ sai khoảng 2%. Muốn đánh giá ước lượng cho một hàm $$f$$ cụ thể, hãy dùng $$w_i \lvert f(x_i) \rvert$$ thay cho $$w_i$$; ở ví dụ đó ta được khoảng 1,800.

Đôi khi bạn chỉ biết $$p$$ sai khác một hằng số: $$p = \tilde p / Z$$, trong đó bạn tính được $$\tilde p$$ nhưng không tính được số $$Z$$ làm cho tổng bằng 1. Khi đó hãy tính các trọng số $$w_i$$ từ $$\tilde p$$ rồi chia mỗi trọng số cho tổng của chúng, $$w_i / \sum_j w_j$$ (trọng số **tự chuẩn hóa**, self-normalized). $$Z$$ bị triệt tiêu. Cái giá là một độ chệch nhỏ, giảm dần khi $$n$$ tăng. Ở đây $$q$$ phải phủ toàn bộ $$p$$, không chỉ phần mà $$f$$ khác 0, vì trung bình của các trọng số giờ là một ước lượng của $$Z$$.

Importance weight cũng được dùng trong học tăng cường, nơi một chương trình, ví dụ chương trình chơi một trò chơi, học từ phần thưởng. **Policy** (chính sách) $$\pi(a \mid s)$$ của nó cho xác suất của hành động $$a$$ trong tình huống $$s$$. Để cải thiện một policy mới bằng những ván chơi do một policy cũ chơi, mỗi hành động được gán trọng số bằng tỉ số $$\pi_{\text{new}}(a \mid s) / \pi_{\text{old}}(a \mid s)$$. Nếu hai policy khác nhau quá nhiều, một vài trọng số trở nên rất lớn và ước lượng không đáng tin. Vì vậy một thuật toán phổ biến tên là PPO cắt (clip) tỉ số này: khi nó ra khỏi một khoảng nhỏ quanh 1, hàm mục tiêu không còn thưởng cho việc thay đổi thêm nữa.

## Markov chain Monte Carlo {#markov-chain-monte-carlo}

Lại xét một phân phối chỉ được biết sai khác một hằng số, $$p(x) = \tilde p(x)/Z$$. Trường hợp điển hình là hậu nghiệm trong [[Bayes' Theorem]], $$p(\theta \mid \mathcal{D}) \propto p(\mathcal{D} \mid \theta)\, p(\theta)$$: likelihood nhân tiên nghiệm thì dễ tính, còn evidence, đóng vai trò của $$Z$$, thì không. Bạn không thể lấy mẫu trực tiếp từ một $$p$$ như vậy, nhưng vẫn có thể so sánh hai điểm, vì $$Z$$ triệt tiêu trong tỉ số $$p(x')/p(x) = \tilde p(x')/\tilde p(x)$$.

**Markov chain Monte Carlo** (MCMC) dùng các tỉ số này để xây dựng một bước đi ngẫu nhiên (random walk). Nơi nào $$p$$ cao gấp đôi thì về lâu dài, bước đi ở đó nhiều thời gian gấp đôi. Các điểm nó đi qua chính là các mẫu.

**Phiên bản đơn giản nhất.** Từ điểm hiện tại, đề xuất một bước ngẫu nhiên có khả năng như nhau theo cả hai chiều. Nếu điểm mới có $$\tilde p$$ cao hơn, hãy đi tới đó. Nếu thấp hơn, chỉ đi tới đó với xác suất bằng tỉ số, còn không thì ở lại.

Lấy hai điểm có $$\tilde p(x) = 2$$ và $$\tilde p(x') = 1$$. Các bước được đề xuất từ $$x$$ xuống $$x'$$ được chấp nhận một nửa số lần, vì tỉ số là 1/2. Các bước được đề xuất để quay lên thì luôn được chấp nhận. Vậy bước đi rời $$x'$$ dễ gấp đôi so với rời $$x$$. Về lâu dài, nó ở $$x$$ nhiều thời gian gấp đôi, và $$p(x)$$ đúng là gấp đôi $$p(x')$$.

**Phiên bản tổng quát.** Thuật toán **Metropolis–Hastings** còn cho phép các đề xuất thiên về một số hướng, và sửa lại cho điều đó. $$q(x' \mid x)$$ là xác suất đề xuất $$x'$$ khi bước đi đang ở $$x$$. Xuất phát từ điểm hiện tại $$x$$:

1. Đề xuất $$x' \sim q(x' \mid x)$$, ví dụ $$x' = x + 0.5\,\varepsilon$$ với $$\varepsilon$$ có phân phối Gauss.
2. Tính xác suất chấp nhận

   $$
   a = \min\left(1,\ \frac{\tilde p(x')\, q(x \mid x')}{\tilde p(x)\, q(x' \mid x)}\right) .
   $$

3. Với xác suất $$a$$, di chuyển tới $$x'$$; nếu không thì ở lại $$x$$ (và ghi $$x$$ vào tập mẫu thêm một lần nữa).

Nếu một bước từ $$x$$ đến $$x'$$ được đề xuất thường xuyên như một bước từ $$x'$$ đến $$x$$ (đề xuất đối xứng), hai số hạng $$q$$ triệt tiêu nhau, và ta được phiên bản đơn giản ở trên.

**Vì sao nó hoạt động.** Gọi $$T(x \to x')$$ là xác suất để bước đi, khi đang ở $$x$$, di chuyển tới $$x'$$. Quy tắc chấp nhận làm cho lượng di chuyển giữa hai điểm bất kỳ bằng nhau theo cả hai chiều, gọi là **cân bằng chi tiết** (detailed balance):

$$
p(x)\, T(x \to x') = p(x')\, T(x' \to x) .
$$

Hãy hình dung rất nhiều người đi bộ phân bố theo $$p$$. Trong một bước, số người đi từ $$x$$ đến $$x'$$ bằng số người đi từ $$x'$$ đến $$x$$, nên phân phối của họ vẫn là $$p$$.

Phương pháp này có hai cái giá. Mỗi điểm nằm gần điểm trước nó, nên các mẫu tương quan với nhau, và $$n$$ mẫu như vậy có giá trị ít hơn $$n$$ mẫu độc lập. Trong $$\sigma/\sqrt{n}$$, bạn phải dùng con số nhỏ hơn này, gọi là $$n$$ hiệu dụng. Ngoài ra, những điểm đầu tiên còn phụ thuộc vào nơi bước đi xuất phát, nên thường bị bỏ đi. Giai đoạn đầu này gọi là **burn-in**.

Khi có nhiều chiều, một bước ngẫu nhiên hầu như luôn dẫn đến một điểm ít khả năng hơn, nên bước đi phải dùng những bước rất nhỏ và di chuyển chậm. Các phương pháp tốt hơn dùng gradient $$\nabla \log \tilde p$$, vốn chỉ về phía các vùng có khả năng cao hơn. Ví dụ, Langevin dynamics bước theo gradient này rồi cộng thêm một ít nhiễu. Hamiltonian Monte Carlo cũng dùng gradient. [[Diffusion Models]] tạo ra ảnh bằng một vòng lặp gồm các bước tương tự Langevin dynamics.

Hình 2 kiểm tra ba nhận định của bài này bằng mô phỏng: quy luật $$1/\sqrt{n}$$, phương sai nhỏ hơn của importance sampling với sự kiện hiếm, và cái giá của các mẫu MCMC tương quan.

<figure class="nb-fig">
<img src="/assets/img/notebook/monte-carlo-error-and-sampling.png" alt="Ba hình con. a: đồ thị log-log của sai số căn bậc hai trung bình bình phương của ước lượng pi bằng phi tiêu theo số mũi phi tiêu từ 10 đến 100,000; các điểm đo nằm trên đường 1.64 chia căn n, hệ số góc khớp được là âm 0.502. b: biểu đồ cột của 2,000 ước lượng P(X lớn hơn 4), mỗi ước lượng dùng 10,000 mẫu; Monte Carlo thông thường trả về 0 trong 74% số lần chạy, 10 mũ âm 4 trong 22%, 2 nhân 10 mũ âm 4 trong 4% và 3 nhân 10 mũ âm 4 trong 0.4%, trong khi mọi lần chạy importance sampling đều nằm trong phạm vi 0.24 nhân 10 mũ âm 5 quanh giá trị thật 3.17 nhân 10 mũ âm 5. c: quỹ đạo của hai chuỗi Metropolis-Hastings trên một mật độ hai đỉnh; với bước 2.5, chuỗi nhảy qua lại liên tục giữa hai đỉnh gần âm 2 và dương 2, còn với bước 0.2, nó ở gần âm 2 suốt 1,500 bước được hiển thị." loading="lazy">
<figcaption>Hình 2. Sai số Monte Carlo, đo được. (a) Sai số đo qua 2,000 lần chơi lặp lại nằm theo đường 1.64/√n. (b) Một biến cố hiếm, được ước lượng 2,000 lần: lấy mẫu thông thường trả lời 0 trong 74% số lần chạy, còn mọi ước lượng của importance sampling đều lệch không quá 8% so với giá trị thật. (c) Một bước đi ngẫu nhiên giữa hai đỉnh: bước quá nhỏ thì kẹt lại ở đỉnh đầu tiên. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Hình vẽ riêng cho notebook này (mô phỏng).</span></figcaption>
</figure>

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Đại lượng $$f(X)$$ có độ lệch chuẩn 2. Cần bao nhiêu mẫu độc lập để sai số chuẩn của ước lượng Monte Carlo là 0.01, và bao nhiêu để là 0.001?</summary>

Sai số chuẩn là $$\sigma/\sqrt{n}$$, nên $$n = (\sigma / \text{error})^2$$: $$(2/0.01)^2 = 40{,}000$$ mẫu, và $$(2/0.001)^2 = 4{,}000{,}000$$ mẫu để có thêm một chữ số thập phân. Giảm sai số mười lần tốn gấp trăm lần số mẫu.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Biến số ngẫu nhiên đều $$u = 0.75$$ thành một mẫu của phân phối mũ với tham số $$\lambda = 0.5$$.</summary>

Lấy hàm ngược của $$F(x) = 1 - e^{-\lambda x}$$: $$x = -\ln(1 - u)/\lambda = -\ln(0.25)/0.5 = 1.386/0.5 \approx 2.77$$. Vì $$F(2.77) = 0.75$$, 75% của phân phối nằm dưới giá trị này, gọi là phân vị thứ 75 (xem [Lấy mẫu bằng hàm ngược của CDF](#inverse-cdf-sampling)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mạng nơ-ron đưa ra $$\mu$$ và $$\sigma$$, và một mẫu $$x \sim \mathcal{N}(\mu, \sigma^2)$$ được dùng trong loss. Vì sao lại viết mẫu dưới dạng $$\mu + \sigma\varepsilon$$ với $$\varepsilon \sim \mathcal{N}(0, 1)$$ thay vì lấy mẫu trực tiếp?</summary>

Một mẫu lấy trực tiếp từ $$\mathcal{N}(\mu, \sigma^2)$$ chỉ là một con số từ bộ sinh số ngẫu nhiên. Không có gì cho biết nó sẽ thay đổi thế nào theo $$\mu$$ và $$\sigma$$, nên không có đạo hàm nào để huấn luyện mạng. Trong $$\mu + \sigma\varepsilon$$, phần ngẫu nhiên nằm ở $$\varepsilon$$, vốn không phụ thuộc vào tham số. Khi đó mẫu có đạo hàm bằng 1 theo $$\mu$$ và bằng $$\varepsilon$$ theo $$\sigma$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bốn mẫu importance sampling có trọng số 1, 1, 1 và 7. Cỡ mẫu hiệu dụng của chúng là bao nhiêu, và con số đó cho biết điều gì?</summary>

$$(\sum_i w_i)^2 / \sum_i w_i^2 = 10^2 / (1 + 1 + 1 + 49) = 100/52 \approx 1.9$$. Bốn mẫu chỉ đáng giá khoảng hai mẫu độc lập, vì một mẫu nặng chiếm 7/10 tổng trọng số. Cỡ mẫu hiệu dụng nhỏ là dấu hiệu phân phối đề xuất $$q$$ khác xa $$p$$: có những vùng mà $$p$$ lớn nhưng $$q$$ lại nhỏ.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một chuỗi Metropolis–Hastings chấp nhận 95% số đề xuất. Đó có phải dấu hiệu nó đang lấy mẫu tốt không?</summary>

Không. Tỉ lệ chấp nhận rất cao thường nghĩa là bước đề xuất quá nhỏ: gần như mọi bước đều được chấp nhận, nhưng chuỗi hầu như không di chuyển, các mẫu tương quan mạnh với nhau, và chuỗi có thể không bao giờ tới được các vùng khác có xác suất cao. Trong Hình 2c, chuỗi có tỉ lệ chấp nhận 90% chỉ có cỡ mẫu hiệu dụng khoảng 4 trong 5,000 bước; chuỗi có 37% thì khoảng 311.

</details>

## Tìm hiểu thêm {#learn-more}

- [Deep Learning book](https://www.deeplearningbook.org/): chương 17 (Monte Carlo Methods), lấy mẫu, importance sampling và Markov chain Monte Carlo.
- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): các phần về lấy mẫu và mô phỏng, và định lý giới hạn trung tâm đứng sau sai số $$1/\sqrt{n}$$.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): các chương về suy luận Monte Carlo trong quyển 2.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Đo sai số Monte Carlo. (a) Sai số căn bậc hai trung bình bình phương (RMSE, tức căn bậc hai của trung bình các sai số bình phương) của ước lượng π bằng phi tiêu, qua 2,000 lần chạy độc lập ở mỗi giá trị n. Các điểm nằm đúng trên đường dự đoán 1.64/√n (tại n = 1,000, sai số đo được là 0.052, như đã tính ở trên); một đường thẳng khớp với các điểm có hệ số góc −0.502 trên trục log-log.

(b) Sự kiện hiếm P(X > 4) = 3.17 × 10⁻⁵, được ước lượng 2,000 lần, mỗi lần với 10,000 mẫu. Monte Carlo thông thường chỉ có thể trả về bội số của 10⁻⁴: nó báo 0 trong 74% số lần chạy và cho kết quả lớn gấp ba giá trị thật ở hầu hết các lần còn lại, độ lệch chuẩn tương đối là 176%. Importance sampling từ N(4, 1) có độ lệch chuẩn tương đối 2.2%, phương sai nhỏ hơn khoảng 6,600 lần, và không lần chạy nào lệch quá 0.24 × 10⁻⁵.

(c) Metropolis–Hastings trên một mật độ có 30% xác suất tập trung gần −2 và 70% gần +2, cả hai chuỗi đều bắt đầu tại −2. Với bước đề xuất Gauss có độ lệch chuẩn 2.5, 37% số đề xuất được chấp nhận và chuỗi nhảy qua lại giữa hai đỉnh; qua 5,000 bước, cỡ mẫu hiệu dụng của nó khoảng 311. Với bước 0.2, 90% được chấp nhận, nhưng chuỗi chỉ bò quanh đỉnh thứ nhất trong suốt 1,500 bước được hiển thị, và 5,000 bước của nó chỉ đáng giá khoảng 4 mẫu độc lập. Tỉ lệ chấp nhận cao không phải là dấu hiệu của một bộ lấy mẫu tốt.

</div>
