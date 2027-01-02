---
title: Diffusion Models
subtitle: "Mô hình khuếch tán"
updated: 2027-01-02
order: 3
tags: [generative-models, deep-learning]
---

> **Vì sao quan trọng?** Diffusion model (mô hình khuếch tán) sinh ảnh, âm thanh và video bằng cách học cách gỡ bỏ nhiễu. Chúng bắt đầu từ các số ngẫu nhiên và mỗi bước gỡ đi một ít nhiễu, cho đến khi còn lại một bức ảnh. Loss của chúng là một sai số bình phương: một mạng nhìn một ảnh nhiễu và đoán phần nhiễu đã được thêm vào. Vì vậy không có trò chơi giữa hai mạng như ở [[Generative Adversarial Networks|GAN]], và ảnh sắc nét hơn ảnh của [[VAE|VAE]]. Các mô hình sinh ảnh Stable Diffusion, DALL·E 3 và Imagen là diffusion model, và nhiều mô hình sinh video cũng vậy.

**Cần biết trước:** [[Gaussian Distribution]] · [[Neural Networks]] · [[Autoencoders and VAEs]] · [[Generative Adversarial Networks]]<br>**Đọc tiếp:** [[Flow Matching]] · [[Policy Gradients]] · [[CLIP]]
{: .nb-path}

## Sinh dữ liệu bằng cách khử nhiễu {#generating-by-denoising}

Phá hỏng một bức ảnh thì rất dễ. Cộng vào mỗi pixel một số ngẫu nhiên nhỏ rút từ phân phối Gauss, rồi làm lại lần nữa. Sau nhiều bước, không còn thấy gì của bức ảnh, và mỗi pixel là một số ngẫu nhiên từ $$\mathcal{N}(0, 1)$$. Mỗi bước chỉ thay đổi bức ảnh một chút. Vì vậy có lẽ ta *đảo ngược* được một bước một cách gần đúng: cho một ảnh nhiễu, hãy đoán một ảnh sạch hơn một chút. **Diffusion model** là một mạng nơ-ron học bước lùi nhỏ này. Để sinh một ảnh, nó bắt đầu từ nhiễu thuần túy và áp dụng bước này nhiều lần, tới một nghìn lần ở các mô hình đầu tiên.

Generator của GAN phải biến nhiễu thành ảnh chỉ trong một lần. Diffusion model chia bài toán khó này thành nhiều bài toán dễ hơn, mỗi bài toán chỉ gỡ đi một ít nhiễu, và học chúng bằng sai số bình phương. Denoising autoencoder ([[Autoencoders and VAEs]]) đã dùng cùng ý tưởng này: một mạng nhận đầu vào có nhiễu và trả lại đầu vào sạch. Ở đây một mạng duy nhất được huấn luyện cho mọi lượng nhiễu, từ rất ít đến nhiễu thuần túy.

## Quá trình thuận {#the-forward-process}

Các bước thêm nhiễu được gọi là **quá trình thuận** (forward process). Ta chọn số bước $$T$$. DDPM, mô hình của Ho, Jain và Abbeel (2020) mà bài này đi theo, dùng $$T = 1000$$. Ta cũng chọn mỗi bước thêm bao nhiêu nhiễu: bước $$t$$ dùng nhiễu Gauss có phương sai nhỏ $$\beta_t$$. Dãy $$\beta_1, \dots, \beta_T$$ được gọi là **lịch nhiễu (noise schedule)**.

Gọi $$x_0$$ là một điểm dữ liệu sạch, chẳng hạn một bức ảnh viết thành vector các giá trị pixel, và $$x_t$$ là phiên bản nhiễu sau $$t$$ bước. Mỗi bước trước hết làm giá trị cũ nhỏ đi một chút, rồi cộng nhiễu. Dòng dưới đây nói điều này hai lần: bên trái là phân phối $$q$$ của giá trị mới, bên phải là cách tính nó với một vector nhiễu $$\epsilon_t$$.

$$
q(x_t \mid x_{t-1}) = \mathcal{N}\big( \sqrt{1 - \beta_t} \, x_{t-1}, \; \beta_t I \big), \qquad \text{i.e.} \qquad x_t = \sqrt{1 - \beta_t} \, x_{t-1} + \sqrt{\beta_t} \, \epsilon_t, \quad \epsilon_t \sim \mathcal{N}(0, I) .
$$

Chẳng hạn, với $$\beta_t = 0.02$$, một giá trị pixel 0.5 và số ngẫu nhiên $$\epsilon_t = 1$$, giá trị mới là $$\sqrt{0.98} \cdot 0.5 + \sqrt{0.02} \cdot 1 \approx 0.495 + 0.141 = 0.636$$.

**Vì sao phải co lại theo hệ số $$\sqrt{1 - \beta_t}$$?** Để giữ phương sai bằng 1. Nhân với một số thì phương sai được nhân với bình phương của số đó, và phương sai của các phần độc lập thì cộng lại. Dữ liệu được đổi thang từ trước để mỗi phần tử có phương sai khoảng 1. Nếu $$x_{t-1}$$ có phương sai bằng 1 ở mỗi phần tử thì

$$
\mathrm{Var}(x_t) = (1 - \beta_t) \cdot 1 + \beta_t = 1 .
$$

Nếu không co lại, phương sai sẽ tăng lên sau mỗi bước. Có co lại, phần đến từ bức ảnh nhỏ dần và phần đến từ nhiễu lớn dần, trong khi tổng phương sai vẫn bằng 1. Cuối cùng gần như chỉ còn nhiễu, nên $$x_T$$ gần như tuân theo phân phối [[Gaussian]] chuẩn.

### Nhảy thẳng tới bước bất kỳ bằng công thức tường minh {#jumping-to-any-step-in-closed-form}

Khi huấn luyện, ta cần các ảnh nhiễu $$x_t$$ với $$t$$ ngẫu nhiên. Tính tới 1,000 bước cho mỗi ảnh như vậy thì rất chậm, nhưng không cần thiết. Tổng của các nhiễu Gauss độc lập lại là nhiễu Gauss, nên nhiều bước nhỏ thay được bằng một bước lớn. Viết $$\alpha_t = 1 - \beta_t$$ cho phần phương sai mà bước $$t$$ giữ lại, và $$\bar{\alpha}_t = \alpha_1 \alpha_2 \cdots \alpha_t$$ cho tích của các số này qua $$t$$ bước đầu. Khi đó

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

Phần trong ngoặc là tổng của hai biến Gauss độc lập có trung bình 0. Vì vậy nó cũng là Gauss, với phương sai bằng tổng hai phương sai, $$\alpha_t (1 - \alpha_{t-1}) + (1 - \alpha_t) = 1 - \alpha_t \alpha_{t-1}$$. Vậy hai bước trông như một bước với $$\alpha_t \alpha_{t-1}$$ thay cho $$\alpha_t$$. Lặp lại như vậy cho đến $$x_0$$, ta được công thức ở trên.

</details>

Như vậy $$x_t$$ là hỗn hợp của dữ liệu sạch và một vector nhiễu $$\epsilon$$. Con số $$\bar{\alpha}_t$$ cho biết bao nhiêu phần phương sai của $$x_t$$ vẫn đến từ dữ liệu sạch, phần còn lại, $$1 - \bar{\alpha}_t$$, đến từ nhiễu.

Trong DDPM, $$\beta_t$$ tăng đều từ $$10^{-4}$$ tại $$t = 1$$ đến $$0.02$$ tại $$t = 1000$$ (lịch tuyến tính). Nhân các số $$\alpha_t$$ với nhau cho $$\bar{\alpha}_t \approx 0.90$$ tại $$t = 100$$, $$0.52$$ tại $$t = 250$$, $$0.079$$ tại $$t = 500$$ và $$4 \times 10^{-5}$$ tại $$t = 1000$$. Đến cuối, ảnh sạch chỉ được nhân với $$\sqrt{\bar{\alpha}_T} \approx 0.006$$, nên gần như không còn lại gì của nó.

<figure class="nb-fig">
<div class="nb-widget" data-widget="diffusion" data-config='{"schedule":"linear","t":200}'></div>
<figcaption>Thử xem: quá trình thuận trên các điểm trong mặt phẳng tạo thành hai nửa vầng trăng. Mỗi điểm x₀ được dời tới √ᾱ_t·x₀ + √(1−ᾱ_t)·ε. Kéo t từ 0 đến 1000, hai vầng trăng biến thành một phân phối Gauss chuẩn. Với lịch tuyến tính, từ t ≈ 500 trở đi gần như không còn thấy hình dạng (ᾱ ≈ 0.08). Với lịch cosine, giải thích ở dưới, khoảng một nửa phương sai vẫn đến từ dữ liệu tại t = 500 (ᾱ ≈ 0.49).</figcaption>
</figure>

**Lịch cosine** (Nichol và Dhariwal, 2021) không chọn các $$\beta_t$$ mà chọn chính $$\bar{\alpha}_t$$. Nó đi theo bình phương của một hàm cosine, giảm từ 1 tại $$t = 0$$ xuống 0 tại $$t = T$$, chậm ở hai đầu và nhanh hơn ở giữa. (Người ta thêm một độ dời nhỏ để các bước đầu không quá nhỏ.) Với lịch tuyến tính, ảnh ở vài trăm bước cuối gần như là nhiễu thuần túy: tại $$t = 700$$, $$\bar{\alpha}_t$$ chỉ còn 0.007. Các bước này ít có ích. Với lịch cosine, ở đó nó vẫn là 0.20. Các tác giả nhận thấy điều này quan trọng nhất với ảnh nhỏ.

## Quá trình ngược {#the-reverse-process}

Để sinh dữ liệu, ta phải đi ngược lại: cho $$x_t$$, rút một $$x_{t-1}$$ sạch hơn một chút. Phân phối đúng cho việc này là $$q(x_{t-1} \mid x_t)$$. Ta không tính được nó, vì nó phụ thuộc vào việc những ảnh sạch nào có thể đã dẫn đến ảnh nhiễu này, và muốn vậy ta phải biết phân phối của mọi ảnh. Nhưng một mạng có thể học được nó, nhờ hai điều.

<figure class="nb-fig">
<img src="/assets/img/notebook/diffusion-models-ddpm-chain.png" alt="Một chuỗi các nút từ x_T bên trái qua x_t và x_{t-1} đến x_0 bên phải, nối bằng các mũi tên hướng sang phải. Mũi tên từ x_t đến x_{t-1} ghi p_theta(x_{t-1} khi biết x_t); một mũi tên nét đứt quay ngược từ x_{t-1} về x_t ghi q(x_t khi biết x_{t-1}). Các ảnh nhỏ dưới x_T, x_{t-1} và x_0 lần lượt là nhiễu thuần túy, một khuôn mặt bị nhiễu và một ảnh chụp khuôn mặt rõ nét." width="680" loading="lazy">
<figcaption>Hình 1. Chuỗi các phiên bản nhiễu, từ nhiễu thuần túy x_T (trái) đến ảnh sạch x_0 (phải). Bước thuận q(x_t | x_{t−1}) (nét đứt, hướng sang trái) thêm một chút nhiễu, và không có gì trong đó được học. Việc sinh dữ liệu dùng bước ngược đã học p_θ(x_{t−1} | x_t) (nét liền, hướng sang phải). Các ảnh nhỏ cho thấy cùng một ảnh tại ba điểm của chuỗi.
<span class="nb-credit">Nguồn: Ho, Jain và Abbeel (2020), <a href="https://arxiv.org/abs/2006.11239">Denoising Diffusion Probabilistic Models</a>, Fig. 2.</span></figcaption>
</figure>

**Bước nhỏ thì bước ngược gần như Gauss.** Nếu $$\beta_t$$ nhỏ, $$q(x_{t-1} \mid x_t)$$ gần với một phân phối Gauss. Vì vậy mô hình, với các trọng số $$\theta$$, cũng có thể dùng một phân phối Gauss cho mỗi bước lùi:

$$
p_\theta(x_{t-1} \mid x_t) = \mathcal{N}\big( \mu_\theta(x_t, t), \; \sigma_t^2 I \big) .
$$

Chỉ có trung bình $$\mu_\theta(x_t, t)$$ của nó được học. Một mạng tính nó từ ảnh nhiễu và số thứ tự bước $$t$$. Phương sai $$\sigma_t^2$$ được định sẵn. DDPM dùng $$\sigma_t^2 = \beta_t$$, bằng phương sai trong bước thuận.

**Nếu biết $$x_0$$ thì bước ngược được biết chính xác.** Chỉ nhìn $$x_t$$ thì ta không biết mình đã xuất phát từ ảnh sạch nào. Nhưng lúc huấn luyện thì biết, vì chính ta đã tạo ra $$x_t$$ từ một $$x_0$$ cho trước. Vì vậy, lúc huấn luyện ta tính được một bước trước đó chuỗi nhiều khả năng đang ở đâu, và dùng nó làm đáp án cho mạng. Áp dụng quy tắc Bayes cho các phân phối Gauss ([[Bayes' Theorem]], [[Gaussian Distribution]]) cho ra một phân phối Gauss

$$
q(x_{t-1} \mid x_t, x_0) = \mathcal{N}\big( \tilde{\mu}_t(x_t, x_0), \; \tilde{\beta}_t I \big),
\qquad
\tilde{\mu}_t = \frac{\sqrt{\bar{\alpha}_{t-1}} \, \beta_t}{1 - \bar{\alpha}_t} \, x_0 + \frac{\sqrt{\alpha_t} \, (1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t} \, x_t ,
$$

với phương sai $$\tilde{\beta}_t = \beta_t (1 - \bar{\alpha}_{t-1}) / (1 - \bar{\alpha}_t)$$. Công thức của trung bình $$\tilde{\mu}_t$$ dài, nhưng nó chỉ trộn hai điểm: ảnh sạch $$x_0$$, nơi ta xuất phát, và ảnh nhiễu $$x_t$$, nơi ta đang đứng. Mọi ký hiệu khác đều là những con số đã biết từ lịch nhiễu. Tại $$t = 250$$ của lịch tuyến tính, trọng số của $$x_0$$ là 0.008 và trọng số của $$x_t$$ là 0.992. Vậy một bước ngược vẫn ở gần $$x_t$$ và chỉ nhích nhẹ về phía ảnh sạch.

## Vì sao loss chỉ là đoán nhiễu {#why-the-loss-is-just-noise-prediction}

### Một VAE với rất nhiều lớp biến ẩn {#a-vae-with-many-latent-layers}

Loss cuối cùng rất ngắn: mạng đoán nhiễu, và ta đo sai số bình phương. Mục này cho thấy nó từ đâu ra, qua hai chặng. Trước hết ta thấy rằng mạng nên đoán trung bình của từng bước ngược. Sau đó ta thấy rằng thứ duy nhất chưa biết trong trung bình này là nhiễu.

[[VAE]] có một encoder biến $$x$$ thành mã $$z$$, và một decoder biến $$z$$ trở lại thành $$x$$. Trong diffusion model, các phiên bản nhiễu $$x_1, \dots, x_T$$ đóng vai trò của mã. Quá trình thuận $$q$$ là encoder, nhưng nó chỉ thêm nhiễu, nên trong đó không có gì để học. Các bước ngược $$p_\theta$$ là decoder. Vì vậy ta dùng được cùng một cận dưới của likelihood như trong [[Autoencoders and VAEs]], tức ELBO:

1. Bất đẳng thức Jensen cho một cận cho cả chuỗi, giống như với một mã duy nhất.
2. Cận này so sánh các bước thuận với các bước ngược, vốn đi theo hai chiều trái nhau. Vì vậy ta dùng quy tắc Bayes để đảo chiều mọi bước thuận sau bước đầu tiên: $$q(x_t \mid x_{t-1}) = q(x_{t-1} \mid x_t, x_0) \, q(x_t \mid x_0) / q(x_{t-1} \mid x_0)$$.
3. Khi nhân mọi bước với nhau, phần lớn các phân số $$q(x_t \mid x_0) / q(x_{t-1} \mid x_0)$$ triệt tiêu, vì tử số của bước này là mẫu số của bước tiếp theo.

Khi thêm dấu trừ, cận dưới trở thành một cận trên của $$-\log p_\theta(x_0)$$, mà việc huấn luyện làm cho nhỏ đi ($$\mathbb{E}_q$$ là trung bình trên nhiễu ngẫu nhiên của quá trình thuận):

$$
-\log p_\theta(x_0) \le \mathbb{E}_q \Big[ \mathrm{KL}\big( q(x_T \mid x_0) \,\Vert\, p(x_T) \big) + \sum_{t=2}^{T} \mathrm{KL}\big( q(x_{t-1} \mid x_t, x_0) \,\Vert\, p_\theta(x_{t-1} \mid x_t) \big) - \log p_\theta(x_0 \mid x_1) \Big] .
$$

Hãy đọc ba phần từ trái sang phải:

- Phần đầu so sánh phân phối ở cuối quá trình thuận với $$p(x_T) = \mathcal{N}(0, I)$$, nơi việc sinh dữ liệu bắt đầu. Nó không chứa trọng số nào, nên việc huấn luyện không thay đổi được nó, và ta có thể bỏ nó đi.
- Tổng ở giữa có một [[KL Divergence]] cho mỗi bước. Nó nhỏ khi bước ngược đã học gần với bước ngược chính xác ở mục trước.
- Phần cuối cho biết bước cuối cùng trả lại ảnh sạch tốt đến đâu. Nó là số hạng tái tạo của VAE, cho một bước trong số $$T$$ bước.

Mỗi số hạng trong tổng so sánh hai phân phối Gauss **có phương sai là những con số cố định**. Việc huấn luyện chỉ dời được trung bình của phân phối được học. Vì vậy KL divergence là bình phương khoảng cách giữa hai trung bình, cộng một hằng số không phụ thuộc các trọng số:

$$
\mathrm{KL} = \frac{1}{2 \sigma_t^2} \big\lVert \tilde{\mu}_t(x_t, x_0) - \mu_\theta(x_t, t) \big\rVert^2 + \text{const} .
$$

Vậy ở mỗi bước, mạng phải đoán trung bình $$\tilde{\mu}_t$$ của bước ngược chính xác, và loss là một sai số bình phương.

### Từ kỳ vọng sang nhiễu {#from-means-to-noise}

Mục tiêu $$\tilde{\mu}_t$$ chứa $$x_0$$, thứ mà mạng không nhìn thấy. Nhưng mạng nhìn thấy $$x_t$$, và $$x_t$$ là hỗn hợp của $$x_0$$ và nhiễu theo tỉ lệ đã biết. Vì vậy, biết nhiễu cũng chính là biết $$x_0$$. Ví dụ, với $$\bar{\alpha}_t = 0.64$$, hỗn hợp là $$x_t = 0.8 \, x_0 + 0.6 \, \epsilon$$. Nếu $$x_t = 2.2$$ và nhiễu là $$\epsilon = 1$$ thì $$x_0 = (2.2 - 0.6)/0.8 = 2$$.

Tổng quát, $$x_0 = \big( x_t - \sqrt{1 - \bar{\alpha}_t} \, \epsilon \big) / \sqrt{\bar{\alpha}_t}$$. Thay vào công thức của $$\tilde{\mu}_t$$. Khi đó $$x_t$$ xuất hiện hai lần, và nhờ $$\bar{\alpha}_t = \alpha_t \bar{\alpha}_{t-1}$$, hai hệ số của nó cộng lại thành $$1/\sqrt{\alpha_t}$$:

$$
\tilde{\mu}_t = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \, \epsilon \right) .
$$

Mạng nơ-ron nhìn thấy $$x_t$$, nên ẩn số duy nhất trong mục tiêu này là $$\epsilon$$. Ta chọn cùng dạng đó cho mô hình, với một mạng $$\epsilon_\theta$$ đoán nhiễu:

$$
\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \, \epsilon_\theta(x_t, t) \right) .
$$

Trong hiệu của hai trung bình, $$x_t$$ triệt tiêu, và còn lại $$\epsilon - \epsilon_\theta$$ nhân với hệ số $$\beta_t / \big(\sqrt{\alpha_t} \sqrt{1 - \bar{\alpha}_t}\big)$$. Số hạng KL bình phương nó lên rồi chia cho $$2 \sigma_t^2$$. Vậy mỗi số hạng KL là sai số bình phương của nhiễu đã đoán, nhân với trọng số $$\beta_t^2 / \big( 2 \sigma_t^2 \alpha_t (1 - \bar{\alpha}_t) \big)$$.

Các trọng số này rất khác nhau giữa các bước. Với lịch tuyến tính ở trên (và $$\sigma_t^2 = \beta_t$$), trọng số là 0.5 tại $$t = 1$$, 0.07 tại $$t = 10$$ và khoảng 0.01 trở xuống từ $$t = 100$$ trở đi. Một sai số tại $$t = 1$$, khi ảnh gần như sạch, được tính nặng gấp khoảng 50 lần cùng sai số đó tại $$t = 100$$.

Ho và cộng sự nhận thấy rằng ảnh sinh ra trông đẹp hơn khi **bỏ đi các trọng số này**, tức là khi mọi bước được tính như nhau. Họ giải thích rằng khi đó mạng bớt chú ý đến những ảnh gần như sạch, nơi có ít nhiễu để gỡ, và chú ý nhiều hơn đến những ảnh nhiễu hơn, vốn khó hơn. Từ đó có loss được dùng trong thực tế, một trung bình trên các ảnh ngẫu nhiên $$x_0$$, các bước ngẫu nhiên $$t$$ và nhiễu ngẫu nhiên $$\epsilon$$:

$$
L_{\text{simple}} = \mathbb{E}_{x_0, \, t, \, \epsilon} \Big[ \big\lVert \epsilon - \epsilon_\theta\big( \sqrt{\bar{\alpha}_t} \, x_0 + \sqrt{1 - \bar{\alpha}_t} \, \epsilon, \; t \big) \big\rVert^2 \Big] .
$$

**Một bước huấn luyện:** lấy một điểm dữ liệu $$x_0$$; rút một bước $$t$$ từ 1 đến $$T$$, khả năng như nhau, và một vector nhiễu $$\epsilon \sim \mathcal{N}(0, I)$$; tính $$x_t$$ bằng công thức nhảy thẳng tới bước $$t$$; để mạng đoán $$\epsilon$$ từ $$x_t$$ và $$t$$; tính sai số bình phương rồi cập nhật một bước gradient. Không có mạng thứ hai phải huấn luyện như ở GAN hay VAE, và mạng chỉ chạy một lần cho mỗi ví dụ.

Một số mô hình đoán thứ khác thay cho $$\epsilon$$: ảnh sạch $$x_0$$, hoặc "vận tốc" $$v = \sqrt{\bar{\alpha}_t} \, \epsilon - \sqrt{1 - \bar{\alpha}_t} \, x_0$$. Khi đã biết $$x_t$$, từ bất kỳ đại lượng nào trong ba đại lượng này cũng tính được hai đại lượng kia, như trong ví dụ ở trên, khi nhiễu cho ta $$x_0$$. Nhưng cùng một sai sót lại có độ lớn khác nhau ở mỗi đại lượng. Vì vậy lựa chọn này quyết định mức nhiễu nào được tính nhiều nhất trong loss.

## Lấy mẫu {#sampling}

### Ancestral sampling (DDPM) {#ancestral-sampling-ddpm}

Đây là cách lấy mẫu của DDPM. Rút $$x_T$$ từ $$\mathcal{N}(0, I)$$. Sau đó, với $$t = T$$ lùi dần về 1, rút $$x_{t-1}$$ từ bước ngược đã học: tính trung bình $$\mu_\theta(x_t, t)$$ của nó rồi cộng nhiễu có độ lệch chuẩn $$\sigma_t$$:

$$
x_{t-1} = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \, \epsilon_\theta(x_t, t) \right) + \sigma_t z, \qquad z \sim \mathcal{N}(0, I)
$$

Ở bước cuối thì không thêm nhiễu. Chẳng hạn tại $$t = 250$$ của lịch tuyến tính, công thức là $$x_{249} = 1.0025 \, \big( x_{250} - 0.0073 \, \epsilon_\theta \big) + 0.071 \, z$$. Mỗi bước gỡ đi một phần nhỏ của nhiễu đã đoán rồi thêm một ít nhiễu mới, và tính chung thì nhiễu giảm đi một chút. Nhược điểm là chi phí: mạng phải chạy 1,000 lần cho một ảnh, trong khi generator của GAN chỉ chạy một lần.

<figure class="nb-fig">
<img src="/assets/img/notebook/diffusion-models-learned-reverse.png" alt="Bên trái, một bản đồ nhiệt mật độ theo giá trị từ −3 đến 3 (trục ngang) và theo bước từ z_100 ở dưới cùng đến x ở trên cùng, với vài đường sáng gấp khúc đi từ dưới lên trên và ba điểm được đánh dấu z*_20, z*_10 và z*_3. Bên phải, ba biểu đồ tại các bước 3, 10 và 20, mỗi biểu đồ có một đường cong hẹp màu cam và một đường cong hẹp màu lục lam gần điểm được đánh dấu, phía trên các đường cong biên rộng và thấp; hai đường hẹp gần như trùng nhau ở bước 20 và 10, còn ở bước 3 đường lục lam rộng hơn và có hai bướu." width="640" loading="lazy">
<figcaption>Hình 2. Lấy mẫu với một mô hình đã huấn luyện khi mỗi điểm dữ liệu là một con số. (a) Việc sinh dữ liệu chạy từ dưới lên, từ nhiễu ở đáy đến dữ liệu ở đỉnh. Trục ngang là giá trị, nền cho thấy mỗi giá trị có xác suất cao thấp ra sao ở từng bước, và mỗi đường sáng là đường đi của một mẫu. (b) Một bước ngược tại mỗi chấm trong ba chấm ở (a): phân phối đã học (cam) gần với phân phối thật (lục lam). Cả hai đều hẹp, vì một bước chỉ thay đổi giá trị một chút. Sách viết z_t cho đại lượng mà bài này gọi là x_t. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Nguồn: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 18.7. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

### Lấy mẫu nhanh hơn với DDIM {#faster-sampling-with-ddim}

DDIM (denoising diffusion implicit models; Song, Meng và Ermon, 2020) dùng chính mạng đã huấn luyện đó với ít bước hơn. Hãy nhìn lại loss huấn luyện: nó chỉ dùng bước nhảy từ $$x_0$$ đến $$x_t$$, tức phân phối $$q(x_t \mid x_0)$$. Các bước đơn lẻ ở giữa không hề xuất hiện. Vì vậy ta cũng có thể đi lùi theo cách khác, miễn là $$x_t$$ có cùng phân phối ở mỗi mức nhiễu. Phiên bản DDIM không có ngẫu nhiên làm hai việc ở mỗi bước:

1. ước lượng ảnh sạch từ nhiễu đã đoán, $$\hat{x}_0 = \big( x_t - \sqrt{1 - \bar{\alpha}_t} \, \epsilon_\theta \big) / \sqrt{\bar{\alpha}_t}$$;
2. nhảy về một bước sớm hơn $$s < t$$ bằng cách thêm nhiễu trở lại vào ước lượng đó với *chính* phần nhiễu đã đoán, $$x_s = \sqrt{\bar{\alpha}_s} \, \hat{x}_0 + \sqrt{1 - \bar{\alpha}_s} \, \epsilon_\theta$$.

Lấy các con số ở trên: $$\bar{\alpha}_t = 0.64$$, $$x_t = 2.2$$, và mạng đoán $$\epsilon_\theta = 1$$. Khi đó $$\hat{x}_0 = (2.2 - 0.6)/0.8 = 2$$. Để nhảy tới một bước $$s$$ có $$\bar{\alpha}_s = 0.96$$, tính $$x_s = \sqrt{0.96} \cdot 2 + \sqrt{0.04} \cdot 1 \approx 1.96 + 0.2 = 2.16$$.

Bước $$s$$ có thể nhỏ hơn $$t$$ rất nhiều, nên thường chỉ cần 20 đến 50 bước để có ảnh tốt, thay vì 1,000. Và vì không thêm nhiễu mới, nhiễu xuất phát $$x_T$$ quyết định toàn bộ bức ảnh: cùng một nhiễu cho cùng một ảnh, và các nhiễu gần giống nhau cho các ảnh gần giống nhau.

## Góc nhìn hàm score {#the-score-function-view}

Có một cách thứ hai để hiểu $$\epsilon_\theta$$ học được gì: nó chỉ hướng quay về những ảnh có xác suất cao.

**Score** của một mật độ xác suất $$p$$ là gradient của log mật độ đó, $$\nabla_x \log p(x)$$. Gradient chỉ theo hướng mà hàm tăng nhanh nhất. Vì vậy tại mỗi điểm $$x$$, score là một mũi tên hướng về những điểm có xác suất cao hơn.

**Một ảnh sạch.** Dùng lại các con số ở trên: $$x_0 = 2$$ và $$\bar{\alpha}_t = 0.64$$. Khi đó các giá trị nhiễu tuân theo phân phối Gauss với trung bình $$0.8 \cdot 2 = 1.6$$ và phương sai $$1 - 0.64 = 0.36$$. Nhiễu $$\epsilon = 1$$ đã đưa ta tới $$x_t = 2.2$$, lớn hơn trung bình. Xác suất cao hơn nằm về phía trung bình, nên score ở đó âm. Log của mật độ Gauss với trung bình $$m$$ và phương sai $$s^2$$ bằng $$-(x - m)^2 / (2 s^2)$$ cộng một hằng số, và đạo hàm của nó là $$-(x - m)/s^2$$. Ở đây nó bằng $$-(2.2 - 1.6)/0.36 \approx -1.67$$, đúng bằng $$-\epsilon / 0.6$$. Tổng quát,

$$
\nabla_{x_t} \log q(x_t \mid x_0) = -\frac{x_t - \sqrt{\bar{\alpha}_t} \, x_0}{1 - \bar{\alpha}_t} = -\frac{\epsilon}{\sqrt{1 - \bar{\alpha}_t}} .
$$

Vậy score chính là nhiễu với dấu ngược lại, chia cho $$\sqrt{1 - \bar{\alpha}_t}$$. Nhiễu dẫn ra xa ảnh sạch, còn score chỉ đường quay về.

**Mọi ảnh cùng lúc.** Trong thực tế, nhiều $$x_0$$ khác nhau có thể đã dẫn đến cùng một $$x_t$$, mỗi ảnh với một nhiễu khác nhau. Một mạng huấn luyện bằng sai số bình phương học cách đoán trung bình của các câu trả lời có thể có. Trung bình của các nhiễu này ứng, theo cùng cách đó, với score của phân phối $$p_t$$ của mọi ảnh nhiễu ở bước $$t$$:

$$
\epsilon_\theta(x_t, t) \approx -\sqrt{1 - \bar{\alpha}_t} \; \nabla_{x_t} \log p_t(x_t) .
$$

Học score bằng cách khử nhiễu được gọi là **denoising score matching**. Song và Ermon đã xây các mô hình sinh trực tiếp trên ý này, gọi là score-based model. Chúng bắt đầu từ nhiễu, lặp đi lặp lại việc dịch một chút theo hướng của score, và mỗi lần dịch lại thêm một ít nhiễu (gọi là Langevin dynamics). Trong lúc đó mức nhiễu được hạ dần từng bước.

**Rất nhiều bước nhỏ.** Hãy hình dung số bước ngày càng nhiều và mỗi bước ngày càng nhỏ. Ở giới hạn, $$x_t$$ di chuyển dọc theo một đường đi trong thời gian liên tục. Khi đó quá trình thuận được mô tả bằng một phương trình vi phân ngẫu nhiên (SDE), phương trình của một đường đi bị nhiễu xô đẩy ở mọi thời điểm. Cũng có một phương trình không có nhiễu, một phương trình vi phân thường (ODE), cho biết mỗi điểm di chuyển với vận tốc nào. Các điểm của nó có cùng phân phối $$p_t$$ ở mọi mức nhiễu. Nó được gọi là ODE "probability flow", và DDIM đi theo nó bằng những bước có độ dài hữu hạn. Nhiều mô hình mới hơn huấn luyện một mạng để đoán trực tiếp một vận tốc như vậy, cũng với sai số bình phương trên các mẫu nhiễu. Đó là chủ đề của bài tiếp theo, [[Flow Matching]].

## Điều kiện hóa và classifier-free guidance {#conditioning-and-classifier-free-guidance}

Để sinh ảnh từ một đoạn văn bản, gọi là prompt $$c$$, ta đưa prompt cho mạng như một đầu vào phụ, $$\epsilon_\theta(x_t, t, c)$$. Một text encoder, tức một mạng dành cho văn bản, biến prompt thành mỗi token một vector. Mạng khử nhiễu đọc các vector này bằng cross-[[Attention|attention]]: mỗi vị trí của ảnh tạo ra một query, các token văn bản cho các key và value, và nhờ vậy mỗi vị trí thu thập được thông tin từ những từ quan trọng với nó. Các phiên bản đầu của Stable Diffusion dùng text encoder của [[CLIP]], một mô hình được huấn luyện để ghép ảnh với lời mô tả của chúng. Imagen dùng text encoder của T5, một mô hình ngôn ngữ lớn.

Ảnh tạo ra theo cách này thường bỏ sót một phần của prompt. **Classifier-free guidance** (Ho và Salimans) làm cho prompt có sức nặng hơn.

Ý tưởng là hỏi mạng hai lần ở mỗi bước: một lần có prompt và một lần không có. Hiệu của hai câu trả lời cho thấy prompt làm thay đổi điều gì, và ta phóng đại hiệu đó lên. Giả sử ở một tọa độ, mạng đoán 0.1 khi không có prompt và 0.3 khi có prompt. Prompt thêm vào 0.2. Ta nhân hiệu này với một số $$w$$, gọi là hệ số guidance. Với $$w = 7.5$$, ta dùng $$0.1 + 7.5 \cdot 0.2 = 1.6$$ thay vì 0.3. Tổng quát, với $$\varnothing$$ là prompt rỗng,

$$
\hat{\epsilon} = \epsilon_\theta(x_t, t, \varnothing) + w \, \big( \epsilon_\theta(x_t, t, c) - \epsilon_\theta(x_t, t, \varnothing) \big) .
$$

Với $$w = 1$$, hai dự đoán không có prompt triệt tiêu nhau, và ta dùng nguyên dự đoán có prompt. Với $$w > 1$$, ta đi xa hơn theo hướng mà prompt làm thay đổi dự đoán. Một mạng duy nhất cho được cả hai câu trả lời, vì lúc huấn luyện prompt được thay bằng prompt rỗng ở một số ví dụ ngẫu nhiên, chẳng hạn 10% trong số đó.

**Cái giá phải trả.** Với $$w$$ lớn hơn, ảnh khớp với prompt hơn nhưng trông giống nhau hơn. Mỗi bước cũng tốn gấp đôi, vì mạng phải đưa ra hai dự đoán. Giá trị mặc định của Stable Diffusion là $$w = 7.5$$.

**Theo ngôn ngữ score.** Theo [[Bayes' Theorem]], $$\log p(x \mid c) - \log p(x) = \log p(c \mid x) + \text{const}$$, trong đó hằng số không phụ thuộc $$x$$. Lấy gradient theo ảnh nhiễu $$x_t$$ ở cả hai vế. Bên trái là score có prompt trừ đi score không có prompt, còn bên phải là $$\nabla \log p(c \mid x_t)$$, hướng làm cho ảnh khớp với prompt hơn. Nhiễu đã đoán bằng score nhân với một số âm. Vậy khi gỡ đi nhiều hơn phần hiệu này, guidance dời bức ảnh theo hướng đó.

Các bài báo viết $$w$$ theo những cách khác nhau. Ho và Salimans viết cùng quy tắc này thành $$(1 + w) \, \epsilon_\theta(x_t, t, c) - w \, \epsilon_\theta(x_t, t, \varnothing)$$, nên $$w$$ của họ nhỏ hơn của bài này đúng 1, và $$w = 0$$ của họ dùng nguyên dự đoán có prompt. Trước khi so sánh hai hệ số guidance, hãy xem dạng nào đã được dùng.

## Kiến trúc và latent diffusion {#architecture-and-latent-diffusion}

Mạng nhận một ảnh nhiễu và phải đoán nhiễu cho từng pixel, nên đầu ra của nó có cùng kích thước với đầu vào. Các diffusion model đầu tiên dùng **U-Net** ([[CNN]]). Nửa đầu của nó thu nhỏ ảnh từng bước bằng các phép tích chập, nửa sau phóng to ảnh trở lại. Các đường tắt (skip connection) đưa đầu ra của nửa đầu đến các lớp có cùng kích thước ở nửa sau, để các chi tiết nhỏ không bị mất. U-Net được dựng từ các [[Residual Connections|khối residual]], và dùng self-attention ở chỗ ảnh nhỏ, vì attention trên nhiều vị trí rất tốn kém. Số thứ tự bước $$t$$ được biến thành một vector gồm các giá trị sin và cosin, như trong [[Positional Encoding]], rồi đưa vào mọi khối, để mạng biết cần chờ đợi bao nhiêu nhiễu.

Nhiều mô hình mới hơn dùng một Transformer thay thế, gọi là Diffusion Transformer (DiT). Nó cắt ảnh thành các ô vuông nhỏ (patch) và coi mỗi ô là một token, như [[Vision Transformer]] vẫn làm.

Chạy một mạng như vậy nhiều lần trên mọi pixel của một ảnh lớn rất tốn kém. Vì vậy **latent diffusion**, được Stable Diffusion dùng, trước hết huấn luyện một autoencoder. Nó nén một ảnh kích thước 512×512×3 thành một mã (latent) kích thước 64×64×4, có số con số ít hơn 48 lần ([[Autoencoders and VAEs]]). Toàn bộ quá trình diffusion làm việc trên các mã này, và decoder chỉ biến mã cuối cùng thành pixel một lần ở cuối. Như vậy autoencoder lo các chi tiết nhỏ mà mắt ta khó thấy, còn diffusion model chỉ phải học trong ảnh có gì và ở đâu.

<figure class="nb-fig">
<img src="/assets/img/notebook/diffusion-models-latent-diffusion.png" alt="Sơ đồ kiến trúc gồm ba vùng. Không gian điểm ảnh (đỏ): một encoder E ánh xạ x thành latent z, và một decoder D ánh xạ latent trở lại thành x-ngã. Không gian latent (xanh lá): một quá trình diffusion đưa z tới z_T, và một U-Net khử nhiễu epsilon_theta với các khối cross-attention Q, K, V và các skip connection ánh xạ z_T thành z_{T-1}, lặp lại T−1 lần. Điều kiện (xám): bản đồ ngữ nghĩa, văn bản, biểu diễn hoặc ảnh đi qua một encoder tau_theta, đầu ra của nó đưa vào các khối cross-attention hoặc được nối vào đầu vào." width="600" loading="lazy">
<figcaption>Hình 3. Latent diffusion. Encoder ℰ nén ảnh x thành một mã z. Quá trình thuận và U-Net ε_θ, mạng khử nhiễu, chỉ làm việc trên các mã, và decoder 𝒟 biến mã cuối cùng thành pixel. Bên phải là các đầu vào phụ: một văn bản, một ảnh khác, hoặc một bản đồ cho biết ở mỗi vị trí nên có gì (bản đồ ngữ nghĩa). Mạng τ_θ mã hóa chúng. Chúng đi vào U-Net qua cross-attention (các khối ghi Q và KV, tức query, key và value), hoặc được gắn vào đầu vào của nó như những kênh thêm vào.
<span class="nb-credit">Nguồn: Rombach et al. (2021), <a href="https://arxiv.org/abs/2112.10752">High-Resolution Image Synthesis with Latent Diffusion Models</a>, Fig. 3.</span></figcaption>
</figure>

Diffusion model còn được dùng cùng với reinforcement learning (học tăng cường), chủ đề của chương tiếp theo, trong đó một mô hình học từ phần thưởng. Mỗi bước khử nhiễu có thể xem là một hành động, và bức ảnh hoàn chỉnh nhận một phần thưởng, chẳng hạn cho mức khớp với prompt. Khi đó một mô hình đã huấn luyện có thể được huấn luyện tiếp bằng [[Policy Gradients]] để đạt phần thưởng cao hơn. Trong robotics, diffusion model sinh ra chuyển động thay vì ảnh. Điều này hữu ích khi có nhiều cách hành động tốt, chẳng hạn tránh một vật cản bằng cách đi bên trái hoặc bên phải, vì trung bình của hai cách sẽ đâm vào vật cản.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một điểm dữ liệu vô hướng $$x_0 = 2$$ được thêm nhiễu tới bước có $$\bar\alpha_t = 0.64$$, với $$\epsilon = 0.5$$. $$x_t$$ bằng bao nhiêu, và một mạng đoán đúng $$\epsilon$$ này sẽ cho lại ước lượng nào của $$x_0$$?</summary>

$$x_t = \sqrt{0.64} \cdot 2 + \sqrt{0.36} \cdot 0.5 = 1.6 + 0.3 = 1.9$$. Để đi ngược lại, trừ phần nhiễu đi rồi chia cho hệ số của $$x_0$$: $$\hat x_0 = (1.9 - 0.6 \cdot 0.5)/0.8 = 1.6/0.8 = 2$$. Vậy nếu mạng biết nhiễu thì nó cũng biết dữ liệu sạch.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao mỗi bước thuận lại co ảnh lại theo hệ số $$\sqrt{1 - \beta_t}$$ trước khi cộng nhiễu có phương sai $$\beta_t$$?</summary>

Để giữ phương sai bằng 1. Nếu đầu vào có phương sai 1, việc co lại còn để lại $$1 - \beta_t$$ và nhiễu cộng thêm $$\beta_t$$, tổng cộng bằng 1. Không co lại thì phương sai sẽ tăng sau mỗi bước. Có co lại thì phần của bức ảnh nhỏ dần, phần của nhiễu lớn dần, và chuỗi kết thúc rất gần một phân phối Gauss chuẩn. Điều này quan trọng, vì việc sinh dữ liệu bắt đầu từ một phân phối Gauss chuẩn.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Huấn luyện một DDPM với $$T = 1000$$ có cần chạy từng bước của chuỗi thêm nhiễu, hay của chuỗi lấy mẫu, cho mỗi ảnh huấn luyện không?</summary>

Không cần cái nào. Công thức $$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon$$ đi thẳng từ ảnh sạch đến bước $$t$$ bất kỳ, và mạng chỉ chạy một lần cho mỗi ví dụ để đoán $$\epsilon$$. Chỉ khi sinh một ảnh ta mới cần 1,000 bước (xem [Vì sao loss chỉ là đoán nhiễu](#why-the-loss-is-just-noise-prediction)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Ở một bước, nhiễu đoán không điều kiện của một tọa độ là 0.2, còn nhiễu đoán có điều kiện theo prompt là 0.5. Classifier-free guidance với $$w = 3$$ dùng giá trị nào?</summary>

$$\hat\epsilon = 0.2 + 3 \cdot (0.5 - 0.2) = 1.1$$. Prompt làm dự đoán thay đổi 0.3, và guidance dùng ba lần mức thay đổi này, nên kết quả nằm xa hơn cả dự đoán có prompt (0.5).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao DDIM lấy mẫu được trong 20 đến 50 bước bằng chính mạng đã huấn luyện cho DDPM 1,000 bước, không cần huấn luyện lại?</summary>

Loss huấn luyện chỉ dùng bước nhảy từ $$x_0$$ đến $$x_t$$, tức phân phối $$q(x_t \mid x_0)$$, và không bao giờ dùng các bước đơn lẻ. Vì vậy mạng đã học cách đoán nhiễu ở mọi mức nhiễu, bất kể đường đi nào dẫn đến đó. DDIM dùng dự đoán này để ước lượng ảnh sạch $$\hat x_0$$ rồi nhảy thẳng tới một mức nhiễu nhỏ hơn nhiều.

</details>

## Tìm hiểu thêm {#learn-more}

- [Lilian Weng, "What are Diffusion Models?"](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/): quá trình thuận và ngược, cách suy ra loss, DDIM và guidance.
- [CS236 Deep Generative Models](https://deepgenerativemodels.github.io/): bài giảng và ghi chép về score-based model và diffusion model.
- [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/): chương về diffusion model, suy ra từng bước kèm hình minh họa.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Ancestral sampling với một mô hình đã huấn luyện trên dữ liệu 1 chiều, T = 100.

(a) Bản đồ nhiệt cho thấy mật độ của các giá trị tại mỗi bước (mật độ biên), với nhiễu z\_100 ở dưới và dữ liệu x ở trên. Các đường sáng là các đường lấy mẫu. Mỗi đường xuất phát từ một số ngẫu nhiên của phân phối Gauss chuẩn rồi đi lên nhờ rút mẫu lặp lại từ bước ngược đã học.

(b) Tại ba điểm z\_t\* (các chấm trong a), phân phối ngược đã học Pr(z\_{t−1} \| z\_t\*) (cam) gần với phân phối thật q(z\_{t−1} \| z\_t\*) (lục lam): gần như trùng nhau ở bước 20 và 10, còn ở bước 3 phân phối thật có hai bướu mà một phân phối Gauss đơn không bám theo được. Cả hai đều hẹp hơn nhiều so với mật độ của mọi giá trị ở bước đó, vì mỗi bước chỉ gỡ đi một ít nhiễu. Sách viết z\_t cho đại lượng mà bài này gọi là x\_t.

</div>
