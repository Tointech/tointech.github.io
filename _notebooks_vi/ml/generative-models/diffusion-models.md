---
title: Diffusion Models
subtitle: "Mô hình khuếch tán"
updated: 2027-01-01
order: 3
tags: [generative-models, deep-learning]
---

> **Vì sao quan trọng?** Diffusion model (mô hình khuếch tán) sinh ảnh, âm thanh và video bằng cách học cách gỡ bỏ nhiễu: bắt đầu từ nhiễu Gauss thuần túy rồi khử nhiễu từng bước cho đến khi hiện ra một mẫu. Mô hình được huấn luyện bằng một loss hồi quy đơn giản và ổn định (đoán phần nhiễu đã được thêm vào), không phải chơi trò đối kháng như [[Generative Adversarial Networks|GAN]] và không bị nhòe như [[VAE|VAE]]. Đây là nền tảng của Stable Diffusion, DALL·E 3, Imagen và phần lớn các mô hình video hiện nay.

**Cần biết trước:** [[Gaussian Distribution]] · [[Neural Networks]] · [[Autoencoders and VAEs]] · [[Generative Adversarial Networks]]<br>**Đọc tiếp:** [[Flow Matching]] · [[Policy Gradients]] · [[CLIP]]
{: .nb-path}

## Sinh dữ liệu bằng cách khử nhiễu {#generating-by-denoising}

Phá hỏng một bức ảnh thì rất dễ: thêm một chút nhiễu Gauss, rồi thêm chút nữa, và sau đủ nhiều bước thì bức ảnh chẳng còn lại gì ngoài một mẫu từ $$\mathcal{N}(0, I)$$. Mỗi bước chỉ thay đổi bức ảnh một chút, nên mỗi bước cũng phải dễ *đảo ngược* một cách gần đúng: cho một ảnh hơi nhiễu, hãy đoán một ảnh sạch hơn một chút. **Diffusion model** dùng một mạng nơ-ron để học đúng một bước đảo ngược nhỏ đó. Khi sinh dữ liệu, nó bắt đầu từ nhiễu thuần túy và áp dụng bước này hàng trăm lần.

Ý tưởng này chia một bài toán khó (biến nhiễu thành ảnh chỉ trong một lần, như generator của GAN phải làm) thành nhiều bài toán dễ (gỡ bớt một ít nhiễu), mỗi bài toán được huấn luyện bằng hồi quy thông thường. Nó là hậu duệ trực tiếp của denoising autoencoder ([[Autoencoders and VAEs]]): mạng nơ-ron là một bộ khử nhiễu, được huấn luyện cùng lúc trên mọi mức nhiễu.

## Quá trình thuận {#the-forward-process}

Chọn trước số bước $$T$$ (DDPM, mô hình năm 2020 của Ho, Jain và Abbeel đã đưa cách tiếp cận này vào thực tế, dùng $$T = 1000$$) và một **lịch nhiễu (noise schedule)** $$\beta_1, \dots, \beta_T$$ gồm các phương sai nhỏ. Bắt đầu từ một điểm dữ liệu $$x_0$$, mỗi bước là

$$
q(x_t \mid x_{t-1}) = \mathcal{N}\big( \sqrt{1 - \beta_t} \, x_{t-1}, \; \beta_t I \big), \qquad \text{i.e.} \qquad x_t = \sqrt{1 - \beta_t} \, x_{t-1} + \sqrt{\beta_t} \, \epsilon_t, \quad \epsilon_t \sim \mathcal{N}(0, I) .
$$

**Vì sao phải co lại theo hệ số $$\sqrt{1 - \beta_t}$$?** Để giữ phương sai không đổi. Nếu $$x_{t-1}$$ có phương sai bằng 1 trên mỗi tọa độ thì

$$
\mathrm{Var}(x_t) = (1 - \beta_t) \cdot 1 + \beta_t = 1 .
$$

Nếu không có hệ số co, phương sai sẽ tăng lên sau mỗi bước. Có hệ số co, tín hiệu mờ dần trong khi tổng độ lớn vẫn giữ nguyên, và điểm cuối rất gần với một phân phối [[Gaussian]] chuẩn.

### Nhảy thẳng tới bước bất kỳ bằng công thức tường minh {#jumping-to-any-step-in-closed-form}

Khi huấn luyện, ta cần các mẫu nhiễu $$x_t$$ tại những $$t$$ ngẫu nhiên, và nếu lần nào cũng mô phỏng $$t$$ bước thì sẽ rất chậm. May mắn là nhiều liều nhiễu Gauss nhỏ cộng lại thành một liều lớn, nên ta có thể nhảy thẳng tới đó. Với $$\alpha_t = 1 - \beta_t$$ và tích của chúng $$\bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s$$,

$$
x_t = \sqrt{\bar{\alpha}_t} \, x_0 + \sqrt{1 - \bar{\alpha}_t} \, \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I) .
$$

<details class="nb-more" markdown="1">
<summary markdown="span">Vì sao nhiều bước nhỏ bằng một bước lớn</summary>

Thực hiện hai bước:

$$
x_t = \sqrt{\alpha_t} \, x_{t-1} + \sqrt{1 - \alpha_t} \, \epsilon_t
$$

$$
= \sqrt{\alpha_t} \big( \sqrt{\alpha_{t-1}} \, x_{t-2} + \sqrt{1 - \alpha_{t-1}} \, \epsilon_{t-1} \big) + \sqrt{1 - \alpha_t} \, \epsilon_t
$$

$$
= \sqrt{\alpha_t \alpha_{t-1}} \, x_{t-2} + \Big( \sqrt{\alpha_t (1 - \alpha_{t-1})} \, \epsilon_{t-1} + \sqrt{1 - \alpha_t} \, \epsilon_t \Big) .
$$

Phần trong ngoặc là tổng của hai biến Gauss độc lập có kỳ vọng 0, nên nó cũng là Gauss, với phương sai $$\alpha_t (1 - \alpha_{t-1}) + (1 - \alpha_t) = 1 - \alpha_t \alpha_{t-1}$$. Vậy hai bước trông như một bước với $$\alpha_t \alpha_{t-1}$$ thay cho $$\alpha_t$$. Lặp lại như vậy cho đến $$x_0$$, ta được công thức ở trên.

</details>

Như vậy $$x_t$$ là một tổ hợp có trọng số của dữ liệu sạch và một vector nhiễu mới, với tổng bình phương các trọng số bằng 1. Chỉ một con số $$\bar{\alpha}_t$$ cho biết tỉ lệ phương sai tín hiệu còn lại. Với lịch tuyến tính của DDPM ($$\beta_t$$ đi từ $$10^{-4}$$ đến $$0.02$$), $$\bar{\alpha}_t$$ xấp xỉ $$0.90$$ tại $$t = 100$$, $$0.52$$ tại $$t = 250$$, $$0.079$$ tại $$t = 500$$ và $$4 \times 10^{-5}$$ tại $$t = 1000$$: đến cuối, hệ số của tín hiệu $$\sqrt{\bar{\alpha}_T} \approx 0.006$$ là không đáng kể.

<figure class="nb-fig">
<div class="nb-widget" data-widget="diffusion" data-config='{"schedule":"linear","t":200}'></div>
<figcaption>Thử xem: quá trình thuận trên tập dữ liệu hai nửa vầng trăng (two moons) 2 chiều, mỗi điểm được dời tới √ᾱ_t·x₀ + √(1−ᾱ_t)·ε. Kéo t từ 0 đến 1000, hai vầng trăng tan dần thành một phân phối Gauss chuẩn. Với lịch tuyến tính, hình dạng gần như biến mất ở t ≈ 500 (ᾱ ≈ 0.08); chuyển sang lịch cosine (ᾱ ≈ 0.49 tại t = 500) thì tín hiệu bị xóa đều hơn qua các bước.</figcaption>
</figure>

**Lịch cosine** (Nichol và Dhariwal, 2021) định nghĩa trực tiếp $$\bar{\alpha}_t$$ là bình phương của cosine theo $$t/T$$ (cộng thêm một độ lệch nhỏ), nên nó giảm chậm ở cả hai đầu. Lịch tuyến tính lãng phí nhiều bước cuối cho những ảnh vốn đã là nhiễu thuần túy; lịch cosine dùng các bước đó hữu ích hơn, điều này quan trọng nhất với ảnh kích thước nhỏ.

## Quá trình ngược {#the-reverse-process}

Để sinh dữ liệu, ta cần các bước ngược $$q(x_{t-1} \mid x_t)$$. Các bước này phụ thuộc vào toàn bộ phân phối dữ liệu (những ảnh nào có thể đã tạo ra ảnh nhiễu này?) và không tính được. Có hai điều giúp ta vẫn học được chúng.

<figure class="nb-fig">
<img src="/assets/img/notebook/diffusion-models-ddpm-chain.png" alt="Một chuỗi các nút từ x_T bên trái qua x_t và x_{t-1} đến x_0 bên phải, nối bằng các mũi tên hướng sang phải. Mũi tên từ x_t đến x_{t-1} ghi p_theta(x_{t-1} khi biết x_t); một mũi tên nét đứt quay ngược từ x_{t-1} về x_t ghi q(x_t khi biết x_{t-1}). Các ảnh nhỏ dưới x_T, x_{t-1} và x_0 lần lượt là nhiễu thuần túy, một khuôn mặt bị nhiễu và một ảnh chụp khuôn mặt rõ nét." width="680" loading="lazy">
<figcaption>Hình 1. Diffusion như một chuỗi biến ẩn, từ nhiễu thuần túy x_T (trái) đến dữ liệu x_0 (phải). Bước thuận q(x_t | x_{t−1}) (nét đứt) thêm một chút nhiễu và là cố định; việc sinh dữ liệu chạy bước ngược đã học p_θ(x_{t−1} | x_t) (nét liền) từ nhiễu ra ảnh. Các ảnh nhỏ cho thấy cùng một ảnh tại ba điểm của chuỗi.
<span class="nb-credit">Nguồn: Ho, Jain và Abbeel (2020), <a href="https://arxiv.org/abs/2006.11239">Denoising Diffusion Probabilistic Models</a>, Fig. 2.</span></figcaption>
</figure>

**Bước nhỏ thì bước ngược gần như Gauss.** Khi $$\beta_t$$ nhỏ, bước ngược gần với một phân phối Gauss, nên mô hình có thể có dạng

$$
p_\theta(x_{t-1} \mid x_t) = \mathcal{N}\big( \mu_\theta(x_t, t), \; \sigma_t^2 I \big) ,
$$

trong đó một mạng nơ-ron tính kỳ vọng, còn phương sai $$\sigma_t^2$$ là cố định (DDPM dùng $$\sigma_t^2 = \beta_t$$).

**Nếu biết $$x_0$$ thì bước ngược được biết chính xác.** Chỉ nhìn $$x_t$$ thì ta không biết mình đã xuất phát từ ảnh sạch nào. Nhưng lúc huấn luyện thì biết, vì chính ta đã tạo ra $$x_t$$ từ một $$x_0$$ cho trước. Vì vậy, lúc huấn luyện ta tính được một bước trước đó chuỗi nhiều khả năng đang ở đâu, và dùng nó làm đáp án cho mạng. Áp dụng quy tắc Bayes cho các phân phối Gauss ([[Bayes' Theorem]], [[Gaussian Distribution]]) cho ra một phân phối Gauss

$$
q(x_{t-1} \mid x_t, x_0) = \mathcal{N}\big( \tilde{\mu}_t(x_t, x_0), \; \tilde{\beta}_t I \big),
\qquad
\tilde{\mu}_t = \frac{\sqrt{\bar{\alpha}_{t-1}} \, \beta_t}{1 - \bar{\alpha}_t} \, x_0 + \frac{\sqrt{\alpha_t} \, (1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t} \, x_t ,
$$

với $$\tilde{\beta}_t = \beta_t (1 - \bar{\alpha}_{t-1}) / (1 - \bar{\alpha}_t)$$. Công thức của kỳ vọng trông nặng nề, nhưng nó chỉ trộn hai điểm: nơi ta xuất phát ($$x_0$$) và nơi ta đang đứng ($$x_t$$). Tại $$t = 250$$ của lịch tuyến tính, trọng số của $$x_0$$ là 0.008 và trọng số của $$x_t$$ là 0.992. Vậy một bước ngược vẫn ở gần $$x_t$$ và chỉ nhích nhẹ về phía ảnh sạch.

## Vì sao loss chỉ là đoán nhiễu {#why-the-loss-is-just-noise-prediction}

### Một VAE với rất nhiều lớp biến ẩn {#a-vae-with-many-latent-layers}

Loss mà ta sẽ đi tới rất ngắn: đoán nhiễu. Mục này cho thấy nó từ đâu ra, qua hai chặng. Trước hết, huấn luyện hóa ra có nghĩa là đoán kỳ vọng của từng bước ngược. Sau đó, ẩn số duy nhất trong kỳ vọng ấy hóa ra là nhiễu.

Một diffusion model giống một [[VAE]] có cả một chuỗi biến ẩn (latent) $$x_1, \dots, x_T$$ thay vì chỉ một. Có một điểm khác: "encoder" $$q$$ được cố định (nó chỉ thêm nhiễu), và chỉ có decoder $$p_\theta$$ được học. Vì vậy ta dùng được cùng một cận, ELBO, như trong [[Autoencoders and VAEs]]:

1. Lập luận Jensen cho một cận cho cả chuỗi.
2. Để có một số hạng cho mỗi bước, ta dùng quy tắc Bayes để đảo chiều mọi bước thuận sau bước đầu tiên: $$q(x_t \mid x_{t-1}) = q(x_{t-1} \mid x_t, x_0) \, q(x_t \mid x_0) / q(x_{t-1} \mid x_0)$$.
3. Khi nhân mọi bước với nhau, các phân số $$q(x_t \mid x_0) / q(x_{t-1} \mid x_0)$$ triệt tiêu giữa những bước liền nhau.

Phần còn lại là

$$
-\log p_\theta(x_0) \le \mathbb{E}_q \Big[ \mathrm{KL}\big( q(x_T \mid x_0) \,\Vert\, p(x_T) \big) + \sum_{t=2}^{T} \mathrm{KL}\big( q(x_{t-1} \mid x_t, x_0) \,\Vert\, p_\theta(x_{t-1} \mid x_t) \big) - \log p_\theta(x_0 \mid x_1) \Big] .
$$

Hãy đọc ba phần từ trái sang phải:

- Phần đầu so sánh điểm cuối của chuỗi thêm nhiễu với $$p(x_T) = \mathcal{N}(0, I)$$. Nó không chứa tham số nào, nên việc huấn luyện bỏ qua nó.
- Tổng ở giữa có một số hạng cho mỗi bước. Nó yêu cầu bước ngược đã học khớp với bước ngược chính xác ở mục trước.
- Phần cuối là một số hạng tái tạo nhỏ.

Mỗi số hạng trong tổng là KL giữa hai phân phối Gauss **có phương sai cố định**. Hai phân phối Gauss như vậy chỉ có thể khác nhau ở vị trí tâm, nên KL rút gọn thành bình phương khoảng cách giữa hai kỳ vọng:

$$
\mathrm{KL} = \frac{1}{2 \sigma_t^2} \big\lVert \tilde{\mu}_t(x_t, x_0) - \mu_\theta(x_t, t) \big\rVert^2 + \text{const} .
$$

Vậy mỗi bước là một bài toán hồi quy: đoán kỳ vọng hậu nghiệm $$\tilde{\mu}_t$$.

### Từ kỳ vọng sang nhiễu {#from-means-to-noise}

Mục tiêu $$\tilde{\mu}_t$$ chứa $$x_0$$, thứ mà mạng không nhìn thấy. Nhưng mạng nhìn thấy $$x_t$$, và $$x_t$$ là hỗn hợp của $$x_0$$ và nhiễu theo tỉ lệ đã biết. Vì vậy, biết nhiễu cũng chính là biết $$x_0$$. Ví dụ, với $$\bar{\alpha}_t = 0.64$$, hỗn hợp là $$x_t = 0.8 \, x_0 + 0.6 \, \epsilon$$. Nếu $$x_t = 2.2$$ và nhiễu là $$\epsilon = 1$$ thì $$x_0 = (2.2 - 0.6)/0.8 = 2$$.

Tổng quát, $$x_0 = \big( x_t - \sqrt{1 - \bar{\alpha}_t} \, \epsilon \big) / \sqrt{\bar{\alpha}_t}$$. Thay vào $$\tilde{\mu}_t$$ và rút gọn (các hệ số của $$x_t$$ gộp lại nhờ $$\bar{\alpha}_t = \alpha_t \bar{\alpha}_{t-1}$$):

$$
\tilde{\mu}_t = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \, \epsilon \right) .
$$

Mạng nơ-ron nhìn thấy $$x_t$$, nên ẩn số duy nhất trong mục tiêu này là $$\epsilon$$. Ta chọn cùng dạng đó cho mô hình, với một mạng $$\epsilon_\theta$$ đoán nhiễu:

$$
\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \, \epsilon_\theta(x_t, t) \right) .
$$

Giờ hai kỳ vọng chỉ khác nhau qua $$\epsilon - \epsilon_\theta$$, nên mỗi số hạng KL trở thành sai số đoán nhiễu với trọng số $$\beta_t^2 / \big( 2 \sigma_t^2 \alpha_t (1 - \bar{\alpha}_t) \big)$$.

Các trọng số này rất không đều. Với lịch nhiễu ở trên (và $$\sigma_t^2 = \beta_t$$), trọng số là 0.5 tại $$t = 1$$, 0.07 tại $$t = 10$$ và khoảng 0.01 trở xuống từ $$t = 100$$ trở đi. Một sai số tại $$t = 1$$, khi ảnh gần như sạch, được tính nặng gấp khoảng 50 lần cùng sai số đó tại $$t = 100$$.

Ho và cộng sự nhận thấy rằng **bỏ đi các trọng số** cho chất lượng mẫu tốt hơn: khi đó mạng bớt chú ý đến những ảnh gần như sạch và tập trung hơn vào những ảnh nhiễu hơn, khó hơn. Từ đó có loss đơn giản nổi tiếng:

$$
L_{\text{simple}} = \mathbb{E}_{x_0, \, t, \, \epsilon} \Big[ \big\lVert \epsilon - \epsilon_\theta\big( \sqrt{\bar{\alpha}_t} \, x_0 + \sqrt{1 - \bar{\alpha}_t} \, \epsilon, \; t \big) \big\rVert^2 \Big] .
$$

**Một bước huấn luyện:** lấy một điểm dữ liệu $$x_0$$; rút $$t$$ đều từ $$\{1, \dots, T\}$$ và $$\epsilon \sim \mathcal{N}(0, I)$$; tạo $$x_t$$ chỉ bằng một dòng; bảo mạng đoán $$\epsilon$$ từ $$(x_t, t)$$; cập nhật một bước gradient trên sai số bình phương. Không có mạng đối kháng, không phải chạy chuỗi lấy mẫu lúc huấn luyện, không có phân phối hậu nghiệm nào cần xấp xỉ. Sự đơn giản đó, cùng với độ ổn định mà nó mang lại, là một phần lớn lý do khiến diffusion thắng thế.

Đoán $$\epsilon$$ chỉ là một trong vài mục tiêu tương đương: đoán $$x_0$$ hoặc "vận tốc" $$v = \sqrt{\bar{\alpha}_t} \, \epsilon - \sqrt{1 - \bar{\alpha}_t} \, x_0$$ cũng mang cùng thông tin (khi đã biết $$x_t$$, biết một đại lượng là suy ra được các đại lượng còn lại). Tuy nhiên, lựa chọn này thay đổi cách sai số được đánh trọng số qua các mức nhiễu, và các mô hình khác nhau dùng các mục tiêu khác nhau.

## Lấy mẫu {#sampling}

### Ancestral sampling (DDPM) {#ancestral-sampling-ddpm}

Bắt đầu từ $$x_T \sim \mathcal{N}(0, I)$$ và với $$t = T, \dots, 1$$, rút mẫu từ bước ngược đã học:

$$
x_{t-1} = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \, \epsilon_\theta(x_t, t) \right) + \sigma_t z, \qquad z \sim \mathcal{N}(0, I)
$$

(ở bước cuối thì không thêm nhiễu). Mỗi bước gỡ đi một phần nhỏ của nhiễu đã đoán rồi thêm lại một ít nhiễu mới; tính chung, mức nhiễu giảm đi một chút. Vấn đề nằm ở chi phí: 1,000 lần chạy mạng cho mỗi mẫu, so với chỉ một lần ở GAN.

<figure class="nb-fig">
<img src="/assets/img/notebook/diffusion-models-learned-reverse.png" alt="Bên trái, một bản đồ nhiệt mật độ theo giá trị từ −3 đến 3 (trục ngang) và theo bước từ z_100 ở dưới cùng đến x ở trên cùng, với vài đường sáng gấp khúc đi từ dưới lên trên và ba điểm được đánh dấu z*_20, z*_10 và z*_3. Bên phải, ba biểu đồ tại các bước 3, 10 và 20, mỗi biểu đồ có một đường cong hẹp màu cam và một đường cong hẹp màu lục lam gần điểm được đánh dấu, phía trên các đường cong biên rộng và thấp; hai đường hẹp gần như trùng nhau ở bước 20 và 10, còn ở bước 3 đường lục lam rộng hơn và có hai bướu." width="640" loading="lazy">
<figcaption>Hình 2. Lấy mẫu với một mô hình đã huấn luyện trên dữ liệu 1 chiều. (a) Thời gian chạy từ dưới lên, từ nhiễu ở đáy đến dữ liệu ở đỉnh; nền cho thấy mô hình đặt xác suất vào đâu, và mỗi đường sáng là một mẫu đang tìm đường đi. (b) Một bước ngược tại ba chấm trong (a): phân phối đã học (cam) gần với phân phối thật (lục lam), và cả hai đều hẹp, vì mỗi bước chỉ gỡ đi một ít nhiễu. Sách viết z_t cho đại lượng mà bài này gọi là x_t. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Nguồn: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 18.7. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

### Lấy mẫu nhanh hơn với DDIM {#faster-sampling-with-ddim}

DDIM (Song, Meng và Ermon, 2020) nhận xét rằng loss huấn luyện chỉ liên quan đến các phân phối biên $$q(x_t \mid x_0)$$, chứ không liên quan đến chuỗi từng bước, nên những quá trình ngược khác có cùng phân phối biên vẫn dùng được cùng một mạng đã huấn luyện. Phiên bản tất định của nó, tại mỗi bước:

1. ước lượng ảnh sạch từ nhiễu đã đoán, $$\hat{x}_0 = \big( x_t - \sqrt{1 - \bar{\alpha}_t} \, \epsilon_\theta \big) / \sqrt{\bar{\alpha}_t}$$;
2. nhảy về một bước sớm hơn $$s < t$$ bằng cách thêm nhiễu trở lại vào ước lượng đó với *chính* phần nhiễu đã đoán, $$x_s = \sqrt{\bar{\alpha}_s} \, \hat{x}_0 + \sqrt{1 - \bar{\alpha}_s} \, \epsilon_\theta$$.

Vì $$s$$ có thể nhỏ hơn $$t$$ rất nhiều, chỉ 20 đến 50 bước thường đã cho mẫu tốt. Và vì không thêm nhiễu mới, ánh xạ từ $$x_T$$ đến ảnh là tất định: cùng một nhiễu xuất phát cho cùng một ảnh, và các nhiễu gần nhau cho các ảnh giống nhau.

## Góc nhìn hàm score {#the-score-function-view}

Có một cách thứ hai để hiểu $$\epsilon_\theta$$ học được gì: nó chỉ đường quay về những ảnh có khả năng xảy ra cao.

**Score** của một mật độ là gradient của log mật độ đó, $$\nabla_x \log p(x)$$. Như mọi gradient, nó chỉ về phía lên dốc, nên tại mỗi điểm $$x$$ nó là một mũi tên hướng về những vùng có xác suất cao hơn.

**Một ảnh sạch.** Dùng lại các con số ở trên: $$x_0 = 2$$ và $$\bar{\alpha}_t = 0.64$$. Khi đó các giá trị nhiễu nằm rải quanh $$0.8 \cdot 2 = 1.6$$ với phương sai 0.36. Nhiễu $$\epsilon = 1$$ đã đưa ta tới $$x_t = 2.2$$, nằm phía trên tâm, nên score ở đó phải chỉ xuống. Nó bằng $$-(2.2 - 1.6)/0.36 = -1.67$$, đúng bằng $$-\epsilon / 0.6$$. Tổng quát,

$$
\nabla_{x_t} \log q(x_t \mid x_0) = -\frac{x_t - \sqrt{\bar{\alpha}_t} \, x_0}{1 - \bar{\alpha}_t} = -\frac{\epsilon}{\sqrt{1 - \bar{\alpha}_t}} .
$$

Vậy score chính là phần nhiễu, sau khi đổi tỉ lệ và đổi dấu. Nhiễu chỉ từ ảnh sạch tới ảnh nhiễu, còn score chỉ đường quay về.

**Mọi ảnh cùng lúc.** Trong thực tế, nhiều $$x_0$$ khác nhau có thể đã tạo ra cùng một $$x_t$$. Hồi quy với sai số bình phương trả lời bằng trung bình trên các khả năng đó, nên mạng đã huấn luyện ước lượng score của toàn bộ phân phối dữ liệu nhiễu:

$$
\epsilon_\theta(x_t, t) \approx -\sqrt{1 - \bar{\alpha}_t} \; \nabla_{x_t} \log p_t(x_t) .
$$

Đây là **denoising score matching**, và nó nối diffusion model với các score-based model (Song và Ermon). Theo góc nhìn đó, lấy mẫu là xuất phát từ nhiễu rồi đi theo score lên dốc, mỗi lần đi lại thêm một chút nhiễu (gọi là Langevin dynamics), trong khi mức nhiễu được hạ dần.

**Rất nhiều bước nhỏ.** Nếu các bước nhỏ vô hạn, quá trình thuận trở thành một phương trình vi phân ngẫu nhiên (SDE): phương trình của một đường đi bị nhiễu xô đẩy ở mọi thời điểm. Cũng có một phương trình hoàn toàn không có nhiễu, một phương trình vi phân thường (ODE), cho cùng phân phối $$p_t$$ ở mọi mức nhiễu. Nó được gọi là ODE "probability flow", và DDIM đi theo nó bằng những bước rời rạc. Nhiều mô hình mới hơn huấn luyện mạng để đoán trực tiếp vận tốc của một ODE như vậy, và công thức huấn luyện vẫn là bài toán hồi quy trên các mẫu nhiễu như cũ. Đó là chủ đề của bài tiếp theo, [[Flow Matching]].

## Điều kiện hóa và classifier-free guidance {#conditioning-and-classifier-free-guidance}

Để sinh ảnh từ một prompt văn bản $$c$$, ta đưa prompt cho mạng như một đầu vào phụ, $$\epsilon_\theta(x_t, t, c)$$. Một text encoder biến prompt thành một dãy vector token, và bộ khử nhiễu đọc chúng qua cross-[[Attention|attention]] (đặc trưng ảnh là query, token văn bản là key và value). Các phiên bản đầu của Stable Diffusion dùng text encoder của [[CLIP]]; Imagen dùng một mô hình ngôn ngữ lớn đã pretraining (T5).

Nếu chỉ đưa điều kiện vào như vậy, mẫu sinh ra bám prompt khá lỏng lẻo. **Classifier-free guidance** (Ho và Salimans) làm cho prompt có sức nặng hơn.

Ý tưởng là hỏi mạng hai lần ở mỗi bước: một lần có prompt và một lần không có. Hiệu của hai câu trả lời cho thấy prompt làm thay đổi điều gì, và ta phóng đại hiệu đó lên. Giả sử ở một tọa độ, mạng đoán 0.1 khi không có prompt và 0.3 khi có prompt. Prompt thêm vào 0.2. Với hệ số guidance $$w = 7.5$$, ta dùng $$0.1 + 7.5 \cdot 0.2 = 1.6$$ thay vì 0.3. Tổng quát, với $$\varnothing$$ là prompt rỗng,

$$
\hat{\epsilon} = \epsilon_\theta(x_t, t, \varnothing) + w \, \big( \epsilon_\theta(x_t, t, c) - \epsilon_\theta(x_t, t, \varnothing) \big) .
$$

Với $$w = 1$$, đây là lấy mẫu có điều kiện thông thường; $$w > 1$$ đẩy mạnh hơn theo hướng mà prompt làm thay đổi dự đoán. Một mạng duy nhất cho được cả hai câu trả lời vì lúc huấn luyện, $$c$$ được thay bằng prompt rỗng ở một tỉ lệ ngẫu nhiên các mẫu, ví dụ 10%.

**Cái giá phải trả.** Guidance đổi độ đa dạng lấy độ bám prompt: các mẫu khớp prompt mạnh hơn nhưng trông giống nhau hơn. Nó cũng làm chi phí mỗi bước tăng gấp đôi, vì cần cả hai dự đoán. Hệ số thường dùng cho sinh ảnh từ văn bản lớn hơn 1 khá nhiều (mặc định của Stable Diffusion là 7.5).

**Theo ngôn ngữ score.** Theo [[Bayes' Theorem]], $$\log p(x \mid c) - \log p(x) = \log p(c \mid x) + \text{const}$$. Vậy hiệu của hai dự đoán bằng $$\nabla \log p(c \mid x_t)$$ nhân một hằng số: hướng làm cho ảnh khớp với prompt hơn.

Các bài báo viết $$w$$ theo những cách khác nhau. Ho và Salimans viết cùng quy tắc này thành $$(1 + w) \, \epsilon_\theta(x_t, t, c) - w \, \epsilon_\theta(x_t, t, \varnothing)$$, nên $$w$$ của họ nhỏ hơn của bài này đúng 1, và $$w = 0$$ của họ là lấy mẫu có điều kiện thông thường. Hãy xem kỹ quy ước trước khi so sánh các hệ số.

## Kiến trúc và latent diffusion {#architecture-and-latent-diffusion}

Bộ khử nhiễu phải ánh xạ một ảnh thành một ảnh cùng kích thước, nên lựa chọn kinh điển là **U-Net** ([[CNN]]): một encoder–decoder tích chập có skip connection giữa các tầng cùng độ phân giải, các [[Residual Connections|khối residual]], self-attention ở độ phân giải thấp, và bước thời gian $$t$$ được đưa vào dưới dạng một embedding (hình sin, như trong [[Positional Encoding]]) điều chỉnh mọi khối. Các mô hình mới hơn thay U-Net bằng một Transformer chạy trên các mảnh ảnh (patch), gọi là Diffusion Transformer (DiT), và nó mở rộng quy mô giống một [[Vision Transformer]].

Chạy hàng trăm bước trên ảnh ở độ phân giải đầy đủ rất tốn kém. **Latent diffusion** (nền tảng của Stable Diffusion) trước hết huấn luyện một autoencoder nén ảnh 512×512×3 thành một latent 64×64×4, ít hơn 48 lần số con số ([[Autoencoders and VAEs]]), rồi chạy toàn bộ quá trình diffusion trong không gian latent đó; decoder chỉ biến latent cuối cùng thành điểm ảnh một lần. Autoencoder loại bỏ những chi tiết mắt người không nhận ra, còn diffusion model dồn năng lực vào nội dung và bố cục.

<figure class="nb-fig">
<img src="/assets/img/notebook/diffusion-models-latent-diffusion.png" alt="Sơ đồ kiến trúc gồm ba vùng. Không gian điểm ảnh (đỏ): một encoder E ánh xạ x thành latent z, và một decoder D ánh xạ latent trở lại thành x-ngã. Không gian latent (xanh lá): một quá trình diffusion đưa z tới z_T, và một U-Net khử nhiễu epsilon_theta với các khối cross-attention Q, K, V và các skip connection ánh xạ z_T thành z_{T-1}, lặp lại T−1 lần. Điều kiện (xám): bản đồ ngữ nghĩa, văn bản, biểu diễn hoặc ảnh đi qua một encoder tau_theta, đầu ra của nó đưa vào các khối cross-attention hoặc được nối vào đầu vào." width="600" loading="lazy">
<figcaption>Hình 3. Latent diffusion. Một encoder ℰ nén ảnh x thành latent z; quá trình thuận và U-Net khử nhiễu ε_θ làm việc hoàn toàn trên latent, và decoder 𝒟 chỉ biến latent cuối cùng thành điểm ảnh một lần. Các đầu vào điều kiện (văn bản, bản đồ ngữ nghĩa, ảnh) được mã hóa bởi τ_θ và đi vào U-Net qua cross-attention (các khối Q/KV) hoặc bằng cách nối vào đầu vào.
<span class="nb-credit">Nguồn: Rombach et al. (2021), <a href="https://arxiv.org/abs/2112.10752">High-Resolution Image Synthesis with Latent Diffusion Models</a>, Fig. 3.</span></figcaption>
</figure>

Diffusion còn liên quan đến reinforcement learning (học tăng cường), chủ đề của chương tiếp theo. Chuỗi các bước khử nhiễu có thể được xem như một dãy hành động, nhờ đó một mô hình đã huấn luyện có thể được fine-tuning bằng [[Policy Gradients]] để tối đa hóa một phần thưởng (điểm thẩm mỹ, mức khớp với prompt). Diffusion model cũng được dùng trong robotics để mô hình hóa các phân phối hành động đa mode (multimodal).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một điểm dữ liệu vô hướng $$x_0 = 2$$ được thêm nhiễu tới bước có $$\bar\alpha_t = 0.64$$, với $$\epsilon = 0.5$$. $$x_t$$ bằng bao nhiêu, và một mạng đoán đúng $$\epsilon$$ này sẽ cho lại ước lượng nào của $$x_0$$?</summary>

$$x_t = \sqrt{0.64} \cdot 2 + \sqrt{0.36} \cdot 0.5 = 1.6 + 0.3 = 1.9$$. Tính ngược lại, $$\hat x_0 = (1.9 - 0.6 \cdot 0.5)/0.8 = 1.6/0.8 = 2$$: biết nhiễu cũng chính là biết dữ liệu sạch.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao mỗi bước thuận lại co ảnh lại theo hệ số $$\sqrt{1 - \beta_t}$$ trước khi cộng nhiễu có phương sai $$\beta_t$$?</summary>

Để giữ phương sai không đổi: với đầu vào phương sai 1, $$(1 - \beta_t) + \beta_t = 1$$. Không co lại thì phương sai tăng sau mỗi bước; có co lại thì tín hiệu mờ dần trong khi thang đo giữ nguyên, và chuỗi kết thúc rất gần một phân phối Gauss chuẩn tắc, cũng là nơi bước lấy mẫu bắt đầu.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Huấn luyện một DDPM với $$T = 1000$$ có cần chạy từng bước của chuỗi thêm nhiễu, hay của chuỗi lấy mẫu, cho mỗi ảnh huấn luyện không?</summary>

Không cần cái nào. Công thức tường minh $$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon$$ nhảy thẳng tới một bước ngẫu nhiên chỉ trong một dòng, và mạng chỉ chạy một lần cho mỗi ví dụ để đoán $$\epsilon$$. 1,000 bước chỉ phải trả khi lấy mẫu (xem [Vì sao loss chỉ là đoán nhiễu](#why-the-loss-is-just-noise-prediction)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Ở một bước, nhiễu đoán không điều kiện của một tọa độ là 0.2, còn nhiễu đoán có điều kiện theo prompt là 0.5. Classifier-free guidance với $$w = 3$$ dùng giá trị nào?</summary>

$$\hat\epsilon = 0.2 + 3 \cdot (0.5 - 0.2) = 1.1$$. Guidance ngoại suy vượt qua cả dự đoán có điều kiện, đẩy mạnh hơn theo hướng mà prompt làm thay đổi dự đoán.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao DDIM lấy mẫu được trong 20 đến 50 bước bằng chính mạng đã huấn luyện cho DDPM 1,000 bước, không cần huấn luyện lại?</summary>

Loss huấn luyện chỉ phụ thuộc vào các phân phối biên $$q(x_t \mid x_0)$$, không phụ thuộc vào chuỗi từng bước. Mọi quá trình ngược có cùng các phân phối biên đó đều dùng được cùng một mạng đoán nhiễu, và quá trình tất định của DDIM ước lượng $$\hat x_0$$ rồi nhảy thẳng về một bước sớm hơn nhiều.

</details>

## Tìm hiểu thêm {#learn-more}

- [Lilian Weng, "What are Diffusion Models?"](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/): quá trình thuận và ngược, cách suy ra loss, DDIM và guidance.
- [CS236 Deep Generative Models](https://deepgenerativemodels.github.io/): bài giảng và ghi chép về score-based model và diffusion model.
- [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/): chương về diffusion model, suy ra từng bước kèm hình minh họa.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Ancestral sampling với một mô hình đã huấn luyện trên dữ liệu 1 chiều, T = 100.

(a) Bản đồ nhiệt là mật độ biên của mô hình tại mỗi bước (nhiễu z\_100 ở dưới, dữ liệu x ở trên); các đường sáng là các đường lấy mẫu, mỗi đường xuất phát từ một mẫu chuẩn tắc rồi đi lên nhờ rút mẫu lặp lại từ bước ngược đã học.

(b) Tại ba điểm z\_t\* (các chấm trong a), phân phối ngược đã học Pr(z\_{t−1} \| z\_t\*) (cam) gần với phân phối thật q(z\_{t−1} \| z\_t\*) (lục lam): gần như trùng nhau ở bước 20 và 10, còn ở bước 3 phân phối thật có hai bướu mà một phân phối Gauss đơn không bám theo được. Cả hai đều hẹp hơn nhiều so với phân phối biên: mỗi bước chỉ gỡ đi một ít nhiễu. Sách viết z\_t cho đại lượng mà bài này gọi là x\_t.

</div>
