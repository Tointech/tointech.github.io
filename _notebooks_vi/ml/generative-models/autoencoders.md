---
title: Autoencoders and VAEs
updated: 2027-01-01
order: 1
tags: [generative-models, deep-learning]
aliases: [VAE, Autoencoder]
---

> **Vì sao quan trọng?** Một autoencoder ép dữ liệu đi qua một nút thắt nhỏ và học cách dựng lại nó, nhờ đó thu được các đặc trưng gọn mà không cần nhãn. Variational autoencoder (VAE, autoencoder biến phân) thay nút thắt đó bằng một phân phối xác suất mà ta lấy mẫu được, nhờ vậy nó trở thành một mô hình sinh thực thụ, với một hàm mục tiêu huấn luyện có cơ sở lý thuyết rõ ràng: ELBO. ELBO xuất hiện trở lại trong [[Diffusion Models]], và không gian ẩn của VAE chính là nơi các mô hình diffusion sinh ảnh hiện đại (latent diffusion) làm việc.

**Cần biết trước:** [[Neural Networks]] · [[Principal Component Analysis]] · [[Gaussian Distribution]] · [[Maximum Likelihood Estimation]] · [[KL Divergence]]<br>**Đọc tiếp:** [[Generative Adversarial Networks]] · [[Diffusion Models]] · [[Contrastive Learning]]
{: .nb-path}

## Nén bằng cách tái tạo {#compression-by-reconstruction}

Làm sao để một mạng học được các đặc trưng hữu ích từ ảnh mà không cần nhãn? Một câu trả lời: bắt nó nén. Một **autoencoder** gồm hai phần:

- một **encoder** $$f$$ ánh xạ đầu vào $$x \in \mathbb{R}^{D}$$ thành một **mã (code)** ngắn, tức vector ẩn (latent vector) $$z = f(x) \in \mathbb{R}^{k}$$, với $$k \ll D$$;
- một **decoder** $$g$$ ánh xạ mã đó ngược trở lại, $$\hat{x} = g(z)$$.

Cả hai đều là mạng nơ-ron ([[CNN|CNN]] nếu làm với ảnh), được huấn luyện cùng nhau để đầu ra khớp với đầu vào:

$$
L(f, g) = \frac{1}{N} \sum_{n=1}^{N} \big\lVert x_n - g(f(x_n)) \big\rVert^2 .
$$

Giá trị đích chính là đầu vào, nên không cần nhãn. Việc sao chép sẽ quá dễ nếu mã lớn bằng đầu vào; chính **nút thắt cổ chai (bottleneck)** $$k \ll D$$ buộc mạng phải tìm ra cấu trúc cho phép mô tả $$x$$ bằng ít con số. Một ảnh chữ số 28×28 có $$D = 784$$ pixel, nhưng tập các chữ số trông hợp lý nhỏ hơn nhiều, và một mã gồm 10 đến 30 con số đã tái tạo nó khá tốt.

### Autoencoder tuyến tính chính là PCA {#a-linear-autoencoder-is-pca}

Cho cả hai ánh xạ là tuyến tính, $$z = W_e x$$ và $$\hat{x} = W_d z$$ với $$W_e \in \mathbb{R}^{k \times D}$$, $$W_d \in \mathbb{R}^{D \times k}$$, và dùng dữ liệu đã trừ trung bình. Khi đó $$\hat{x} = W_d W_e x$$, trong đó $$W_d W_e$$ là một ma trận $$D \times D$$ có hạng không quá $$k$$. Cực tiểu hóa sai số bình phương trên mọi ma trận như vậy chính là bài toán xấp xỉ hạng $$k$$ tốt nhất, có nghiệm là phép chiếu lên $$k$$ hướng chính đầu tiên ([[Principal Component Analysis]]). Vậy autoencoder tuyến tính tối ưu tái tạo tốt đúng bằng PCA, và các cột của decoder sinh ra (span) cùng một không gian con. (Các cột của nó không nhất thiết phải chính là các hướng chính: với mọi ma trận khả nghịch $$A$$ kích thước $$k \times k$$, cặp $$W_d A^{-1}$$, $$A W_e$$ cho cùng một tích.)

Như vậy, một autoencoder phi tuyến là một **PCA phi tuyến**: nó có thể khớp một mặt cong ít chiều (một *đa tạp*, manifold) đi qua dữ liệu thay vì một không gian con phẳng.

### Các biến thể học được đặc trưng tốt hơn {#variants-that-learn-better-features}

Nút thắt là một cách để ngăn mạng sao chép nguyên xi. Còn những cách khác:

- **Denoising autoencoder** (autoencoder khử nhiễu) làm hỏng đầu vào (thêm nhiễu, xóa bớt pixel) rồi yêu cầu mạng trả lại bản gốc sạch. Mạng phải học được dữ liệu sạch trông như thế nào. Ý tưởng này là hạt giống của [[Diffusion Models]], vốn được huấn luyện như các bộ khử nhiễu ở mọi mức nhiễu.
- **Masked autoencoder** che đi phần lớn các patch của một ảnh (75% trong MAE), hoặc một phần nhỏ các token của một câu (15% trong BERT), rồi tái tạo chúng; dự đoán phần bị che là một mục tiêu pretraining self-supervised mạnh cho [[Vision Transformer|ViT]], một lựa chọn thay thế cho [[Contrastive Learning]].
- **Sparse autoencoder** (autoencoder thưa) dùng một mã *rộng* kèm khoản phạt giữ cho hầu hết các phần tử bằng 0. Ngày nay chúng được dùng để phân rã activation của các mô hình ngôn ngữ thành những đặc trưng diễn giải được.

## Vì sao autoencoder không sinh được dữ liệu {#why-an-autoencoder-cannot-generate}

Huấn luyện một autoencoder có mã 2 chiều trên ảnh chữ số rồi vẽ mã của tập huấn luyện (Hình 1a). Bạn sẽ thấy các cụm, gần như mỗi chữ số một vùng, với hình dạng không đều, có khe hở giữa chúng và những vùng trống rộng. Giờ hãy chọn một điểm ngẫu nhiên $$z$$ rồi giải mã nó. Nếu $$z$$ rơi vào một khe hở, decoder chưa bao giờ được huấn luyện ở đó, và không có gì đảm bảo đầu ra trông giống một chữ số (Hình 1c).

Vấn đề là không có gì trong loss quy định các mã nên nằm ở đâu. Encoder có thể đặt chúng ở bất kỳ chỗ nào, trải chúng ra, hoặc để lại lỗ hổng; điều duy nhất quan trọng là decoder đảo ngược được ánh xạ trên các mã huấn luyện. Để **sinh** dữ liệu, ta cần một không gian ẩn mà ở đó ta biết một phân phối $$p(z)$$ để lấy mẫu, và ở đó *mọi* mẫu có khả năng xảy ra đều giải mã ra một thứ trông hợp lý. Variational autoencoder (Kingma và Welling, 2013) được thiết kế để có sẵn tính chất này (Hình 1b).

<figure class="nb-fig">
<img src="/assets/img/notebook/autoencoders-latent-space.png" alt="Ba ô. (a) Biểu đồ phân tán các mã 2 chiều của một autoencoder, tô màu theo chữ số: mười vùng có hình dạng khác nhau, trải từ khoảng −2 đến 8 trên trục thứ nhất và −6 đến 7 trên trục thứ hai, xen giữa là những khoảng trống rộng; hai vòng tròn nét đứt của N(0, I) quanh gốc tọa độ chỉ phủ một phần vùng của các chữ số 4, 1, 8, 9 và 7. (b) Các mã của VAE: mười vùng nằm sát nhau quanh gốc tọa độ và lấp đầy hai vòng tròn nét đứt. (c) Hai khối, mỗi khối 24 ảnh xám nhỏ, được giải mã từ cùng các mã ngẫu nhiên. Ảnh của autoencoder phần lớn là các chữ số 9, 4 và 1, trong đó 7 ảnh có khung dày, vài ảnh không ra chữ số nào; ảnh của VAE là nhiều chữ số khác nhau, với 1 khung dày." loading="lazy">
<figcaption>Hình 1. Một autoencoder thường và một VAE với mã 2 chiều, huấn luyện trên cùng các ảnh chữ số. (a) Các mã của autoencoder, tô màu theo chữ số: những vùng không đều, xen giữa là các khoảng trống. (b) Các mã của VAE lấp đầy vùng mà phân phối Gauss chuẩn dồn khối lượng xác suất (vòng tròn nét đứt: 1 và 2 độ lệch chuẩn). (c) Cùng 24 mã ngẫu nhiên do mỗi mô hình giải mã. Khung dày đánh dấu ảnh nằm xa mọi ảnh huấn luyện: 29% số mẫu của autoencoder, 5% của VAE. <a href="#figure-1-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: scikit-learn digits (UCI Optical Recognition of Handwritten Digits, Alpaydin và Kaynak 1998, CC BY 4.0). Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## VAE như một mô hình biến ẩn {#the-vae-as-a-latent-variable-model}

VAE bắt đầu từ một câu chuyện xác suất về cách dữ liệu được tạo ra:

1. rút một biến ẩn $$z \sim p(z) = \mathcal{N}(0, I)$$, một phân phối [[Gaussian|Gauss]] chuẩn trong $$k$$ chiều;
2. rút $$x \sim p_\theta(x \mid z)$$, một phân phối có các tham số do mạng decoder tính ra, ví dụ $$\mathcal{N}\big(g_\theta(z), s^2 I\big)$$.

Khi đó việc sinh dữ liệu rất dễ: lấy mẫu $$z$$, rồi giải mã. Việc huấn luyện nên dùng [[Maximum Likelihood Estimation|ước lượng hợp lý cực đại]], tức cực đại hóa $$\log p_\theta(x)$$ cho từng ảnh huấn luyện, trong đó

$$
p_\theta(x) = \int p_\theta(x \mid z) \, p(z) \, dz .
$$

Tích phân này lấy trung bình $$p_\theta(x \mid z)$$ trên mọi mã có thể có, và mã nào được prior $$p(z)$$ rút ra thường xuyên hơn thì được tính nhiều hơn.

**Vì sao tích phân này khó tính.** Gần như mọi $$z$$ đều giải mã ra một thứ chẳng giống $$x$$ chút nào. Để các con số nhỏ gọn, giả sử chỉ có 1,000 mã, khả năng như nhau. Một mã trong số đó sinh ra $$x$$ với xác suất 0.5, còn các mã khác hầu như không bao giờ. Khi đó $$p_\theta(x) = 0.5 / 1{,}000 = 0.0005$$.

Giờ hãy thử ước lượng con số này bằng cách rút 100 mã ngẫu nhiên, như trong [[Monte Carlo]]. Khoảng 90% số lần, mã hữu ích duy nhất kia không nằm trong đó ($$0.999^{100} \approx 0.90$$), và ước lượng chỉ đơn giản là 0. Trong một không gian ẩn thật, các mã hữu ích còn hiếm hơn nhiều, nên cách này cần một số lượng mẫu khổng lồ.

**Điều gì sẽ giúp được.** Ta muốn chỉ rút những mã có thể đã sinh ra $$x$$. Phân phối của chúng là phân phối hậu nghiệm (posterior) $$p_\theta(z \mid x)$$: khả năng của từng mã sau khi đã thấy $$x$$. Theo [[Bayes' Theorem]], nó bằng $$p_\theta(x \mid z) \, p(z) / p_\theta(x)$$, và như vậy lại cần chính $$p_\theta(x)$$ mà ta không tính được.

Câu trả lời của VAE là một **encoder** *xấp xỉ* posterior: một mạng nhận $$x$$ và trả về một phân phối Gauss

$$
q_\phi(z \mid x) = \mathcal{N}\big(\mu_\phi(x), \, \mathrm{diag}(\sigma^2_\phi(x))\big) .
$$

Giờ encoder trả về một giá trị trung bình và một độ lệch chuẩn cho mỗi chiều ẩn: một vùng mờ trong không gian ẩn thay vì một điểm.

<figure class="nb-fig">
<svg viewBox="0 0 600 185" width="600" role="img" aria-label="Pipeline của VAE: encoder trả về trung bình và log phương sai, z bằng mu cộng sigma nhân nhiễu, decoder tái tạo x">
<defs><marker id="vae-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path class="f1" d="M0,0 L10,5 L0,10 Z"/></marker></defs>
<text class="tb tc" x="20" y="95">x</text>
<line class="c1" x1="32" y1="90" x2="58" y2="90" marker-end="url(#vae-arrow)"/>
<rect class="fm" x="60" y="66" width="100" height="48" rx="6"/><rect class="ax" x="60" y="66" width="100" height="48" rx="6"/>
<text class="t tc" x="110.0" y="90">encoder</text>
<text class="ts tc" x="110.0" y="105">q_φ(z ∣ x)</text>
<line class="c1" x1="160" y1="78" x2="198" y2="60" marker-end="url(#vae-arrow)"/>
<line class="c1" x1="160" y1="102" x2="198" y2="120" marker-end="url(#vae-arrow)"/>
<text class="t" x="202" y="64">μ</text><text class="t" x="202" y="130">log σ²</text>
<line class="c1" x1="222" y1="60" x2="268" y2="82" marker-end="url(#vae-arrow)"/>
<line class="c1" x1="250" y1="120" x2="268" y2="100" marker-end="url(#vae-arrow)"/>
<rect class="fm" x="270" y="66" width="120" height="48" rx="6"/><rect class="ax" x="270" y="66" width="120" height="48" rx="6"/>
<text class="t tc" x="330.0" y="90">z = μ + σ ⊙ ε</text>
<text class="ts tc" x="330.0" y="105">tham số hóa lại</text>
<text class="t tc" x="330" y="172">ε ∼ N(0, I)</text>
<line class="c1" x1="330" y1="156" x2="330" y2="116" marker-end="url(#vae-arrow)"/>
<line class="c1" x1="390" y1="90" x2="418" y2="90" marker-end="url(#vae-arrow)"/>
<rect class="fm" x="420" y="66" width="100" height="48" rx="6"/><rect class="ax" x="420" y="66" width="100" height="48" rx="6"/>
<text class="t tc" x="470.0" y="90">decoder</text>
<text class="ts tc" x="470.0" y="105">p_θ(x ∣ z)</text>
<line class="c1" x1="520" y1="90" x2="548" y2="90" marker-end="url(#vae-arrow)"/>
<text class="tb tc" x="565" y="95">x̂</text>
<text class="ts" x="176" y="152">KL(q ∥ N(0, I)) trên μ, σ</text>
<path class="c2 dash" d="M20,54 V28 H565 V74" fill="none"/>
<text class="ts tc" x="300" y="22">số hạng tái tạo: log p_θ(x ∣ z), vd. −‖x − x̂‖² sai khác hệ số</text>
</svg>
<figcaption>Hình 2. Một VAE. Encoder ánh xạ x thành trung bình và log phương sai của một phân phối Gauss trên các mã; một mã được rút theo z = μ + σ ⊙ ε với nhiễu ε lấy từ bên ngoài, nhờ đó gradient đi qua được μ và σ; decoder ánh xạ z ngược lại thành một bản tái tạo. Loss gồm hai phần: sai số tái tạo (màu cam) và một khoản phạt KL kéo mỗi cặp (μ, σ) về phía prior N(0, I).</figcaption>
</figure>

## Suy ra ELBO {#deriving-the-elbo}

Ta muốn làm $$\log p_\theta(x)$$ lớn lên, nhưng không tính được nó. Lối ra là tìm một đại lượng mà ta tính *được* và không bao giờ lớn hơn $$\log p_\theta(x)$$. Khi đẩy đại lượng đó lên, ta bảo đảm cho $$\log p_\theta(x)$$ một mức tối thiểu ngày càng cao.

**Bước 1. Để encoder chọn mã.** Rút mã từ prior thì gần như mã nào cũng bỏ phí, nên ta rút từ phân phối của encoder $$q_\phi(z \mid x)$$. Để tích phân không đổi, nhân và chia cho $$q_\phi(z \mid x)$$ bên trong nó:

$$
\log p_\theta(x) = \log \int q_\phi(z \mid x) \, \frac{p_\theta(x, z)}{q_\phi(z \mid x)} \, dz = \log \mathbb{E}_{q_\phi} \left[ \frac{p_\theta(x, z)}{q_\phi(z \mid x)} \right] .
$$

Phép chia bù lại cho cách rút mới. Một mã được encoder rút thường xuyên gấp 10 lần so với prior thì mỗi lần chỉ được tính bằng một phần mười.

**Bước 2. Đưa log vào trong phép trung bình.** Log của một trung bình thì khó ước lượng từ một hai mẫu, còn trung bình của các log thì dễ. Hai thứ này không bằng nhau, nhưng bất đẳng thức Jensen ([[Convexity]]) cho biết cái nào lớn hơn. Lấy hai giá trị 1 và 9: log của trung bình là $$\log 5 \approx 1.61$$, còn trung bình của các log là $$(\log 1 + \log 9)/2 \approx 1.10$$. Vì log là hàm lõm, log của trung bình không bao giờ nhỏ hơn:

$$
\log p_\theta(x) \ge \mathbb{E}_{q_\phi} \left[ \log \frac{p_\theta(x, z)}{q_\phi(z \mid x)} \right] =: \mathrm{ELBO}(x) .
$$

**Bước 3. Tách cận này thành hai phần.** Vế phải được gọi là **evidence lower bound (ELBO)**, tức cận dưới của evidence ("evidence" là một tên gọi khác của $$p(x)$$). Tách $$p_\theta(x, z) = p_\theta(x \mid z) \, p(z)$$:

$$
\mathrm{ELBO}(x) = \mathbb{E}_{q_\phi} \big[ \log p_\theta(x \mid z) \big] + \mathbb{E}_{q_\phi} \left[ \log \frac{p(z)}{q_\phi(z \mid x)} \right]
$$

$$
= \underbrace{\mathbb{E}_{q_\phi(z \mid x)} \big[ \log p_\theta(x \mid z) \big]}_{\text{reconstruction}} - \underbrace{\mathrm{KL}\big( q_\phi(z \mid x) \,\Vert\, p(z) \big)}_{\text{regularizer}} .
$$

**Cận này lỏng đến đâu?** Vài dòng biến đổi đại số (lần này viết $$p_\theta(x, z) = p_\theta(z \mid x) \, p_\theta(x)$$) cho ta đẳng thức chính xác

$$
\log p_\theta(x) = \mathrm{ELBO}(x) + \mathrm{KL}\big( q_\phi(z \mid x) \,\Vert\, p_\theta(z \mid x) \big) .
$$

Khoảng chênh chính là [[KL Divergence]] từ encoder đến posterior thật, và đại lượng này không bao giờ âm. Vì vậy, nâng ELBO lên có hai tác dụng:

- theo $$\phi$$, nó thu hẹp khoảng chênh: encoder xấp xỉ posterior tốt hơn;
- theo $$\theta$$, nó đẩy (một cận dưới của) likelihood lên.

Cả hai mạng được huấn luyện cùng nhau trên cùng một hàm mục tiêu. Loss của VAE là $$-\mathrm{ELBO}$$, lấy trung bình trên dữ liệu.

### Đọc hiểu hai số hạng {#reading-the-two-terms}

**Tái tạo.** Lấy mẫu các mã từ vùng của encoder và yêu cầu decoder giải thích $$x$$ từ chúng. Với decoder Gauss có phương sai cố định $$s^2$$,

$$
\log p_\theta(x \mid z) = -\frac{1}{2 s^2} \lVert x - g_\theta(z) \rVert^2 + \text{const},
$$

nên số hạng này chính là sai số bình phương của autoencoder, nhân với trọng số $$1/(2s^2)$$. Với pixel nhị phân, decoder Bernoulli sẽ cho ra [[Cross-Entropy|cross-entropy]] nhị phân.

**Số hạng chính quy hóa KL.** Nó kéo mọi phân phối của encoder về phía prior $$\mathcal{N}(0, I)$$: trung bình về 0, độ lệch chuẩn về 1. Đây đúng là thứ mà autoencoder thông thường còn thiếu. Các mã không thể trôi xa khỏi gốc tọa độ, và mỗi mã là một đám mờ chứ không phải một điểm, nên các đám của những ảnh huấn luyện khác nhau chồng lên nhau và lấp đầy không gian (Hình 1b). Khi đó, một mẫu lấy từ prior thường rơi vào chỗ mà decoder đã được huấn luyện.

Hai số hạng kéo theo hai hướng ngược nhau. Số hạng tái tạo muốn các mã chính xác, tách biệt rõ ràng ($$\sigma$$ nhỏ, $$\mu$$ trải rộng); số hạng KL muốn mọi mã trông giống $$\mathcal{N}(0, I)$$, tức không mang thông tin gì về $$x$$. Điểm cân bằng giữa hai bên do phương sai $$s^2$$ của decoder quyết định, hoặc được chỉnh trực tiếp bằng một trọng số $$\beta$$ trên số hạng KL (gọi là **β-VAE**; $$\beta > 1$$ cho không gian ẩn trơn hơn, đôi khi tách bạch các yếu tố (disentangled) hơn, còn $$\beta < 1$$ cho bản tái tạo sắc nét hơn).

## Số hạng KL dạng tường minh {#the-kl-term-in-closed-form}

Với encoder Gauss có ma trận hiệp phương sai đường chéo và prior chuẩn tắc, KL tách thành tổng theo $$k$$ chiều ẩn, và mỗi số hạng tính được chính xác:

$$
\mathrm{KL}\big( q_\phi(z \mid x) \,\Vert\, \mathcal{N}(0, I) \big) = \frac12 \sum_{j=1}^{k} \Big( \mu_j^2 + \sigma_j^2 - 1 - \log \sigma_j^2 \Big) .
$$

<details class="nb-more" markdown="1">
<summary markdown="span">Phép tính cho một chiều</summary>

Xét một chiều, $$q = \mathcal{N}(\mu, \sigma^2)$$ và $$p = \mathcal{N}(0, 1)$$:

$$
\mathrm{KL}(q \,\Vert\, p) = \mathbb{E}_{q} \big[ \log q(z) - \log p(z) \big]
$$

$$
= \mathbb{E}_{q} \left[ -\tfrac12 \log(2\pi\sigma^2) - \frac{(z - \mu)^2}{2\sigma^2} + \tfrac12 \log(2\pi) + \frac{z^2}{2} \right]
$$

$$
= -\tfrac12 \log \sigma^2 - \tfrac12 + \tfrac12 \big( \mu^2 + \sigma^2 \big) ,
$$

dùng $$\mathbb{E}_q[(z - \mu)^2] = \sigma^2$$ và $$\mathbb{E}_q[z^2] = \mu^2 + \sigma^2$$. Cộng lại theo các chiều, ta được công thức ở trên.

</details>

Mỗi số hạng chỉ bằng 0 khi $$\mu_j = 0$$, $$\sigma_j = 1$$. **Tính bằng số:** một chiều có $$\mu = 1$$, $$\sigma = 0.5$$ tốn $$\tfrac12 (1 + 0.25 - 1 - \log 0.25) = \tfrac12 (0.25 + 1.386) = 0.818$$ nat. Một mã rất tự tin, $$\mu = 0$$ và $$\sigma = 0.1$$, tốn $$\tfrac12 (0.01 - 1 + 4.605) = 1.81$$ nat: số hạng $$-\log \sigma^2$$ phạt việc co một đám mờ lại thành một điểm.

Số hạng cuối đó cũng giải thích một chi tiết khi cài đặt. Encoder dự đoán $$\log \sigma^2$$ thay vì $$\sigma$$: mọi đầu ra số thực đều là một log phương sai hợp lệ (không cần ràng buộc dương), từ đó suy ra $$\sigma = \exp(\tfrac12 \log \sigma^2)$$, và KL dùng trực tiếp $$\log \sigma^2$$ thay vì phải lấy log của một số có thể rất nhỏ.

## Thủ thuật tham số hóa lại {#the-reparameterization-trick}

Số hạng tái tạo là một kỳ vọng theo $$z \sim q_\phi(z \mid x)$$, trong thực tế được ước lượng bằng một mẫu duy nhất cho mỗi ví dụ. Nhưng làm sao chạy backpropagation qua bước "lấy mẫu $$z$$"?

**Vấn đề.** Để huấn luyện encoder, ta phải biết $$z$$ thay đổi thế nào khi $$\mu$$ thay đổi một chút. Nếu chỉ rút lại $$z$$, nó còn thay đổi vì may rủi nữa, và ta không biết phần thay đổi nào là do $$\mu$$. Một lần rút ngẫu nhiên không có đạo hàm theo $$\phi$$ theo nghĩa thông thường.

**Cách khắc phục.** Rút riêng phần ngẫu nhiên, từ một phân phối không phụ thuộc vào encoder, rồi tính $$z$$ từ đó. Lấy một chiều với $$\mu = 2$$ và $$\sigma = 0.5$$, và giả sử lần rút từ $$\mathcal{N}(0, 1)$$ cho $$\epsilon = 1.2$$. Khi đó $$z = 2 + 0.5 \cdot 1.2 = 2.6$$.

Giờ giữ nguyên $$\epsilon$$ này và thay đổi đầu ra của encoder:

- tăng $$\mu$$ thêm 0.1 thì $$z$$ thành 2.7: nó dịch 0.1, nên đạo hàm là 1;
- thay vào đó, tăng $$\sigma$$ thêm 0.1 thì $$z$$ thành $$2 + 0.6 \cdot 1.2 = 2.72$$: nó dịch 0.12, nên đạo hàm là 1.2, chính là $$\epsilon$$.

Kết quả $$z$$ vẫn có đúng phân phối $$\mathcal{N}(\mu, \sigma^2)$$ mà ta muốn. Cách làm này gọi là **thủ thuật tham số hóa lại (reparameterization trick)**. Viết cho mọi chiều cùng lúc:

$$
z = \mu_\phi(x) + \sigma_\phi(x) \odot \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I) .
$$

Giờ kỳ vọng được lấy theo $$\epsilon$$, vốn không phụ thuộc $$\phi$$, nên gradient có thể chuyển vào bên trong:

$$
\nabla_\phi \, \mathbb{E}_{\epsilon} \big[ \log p_\theta\big(x \mid \mu_\phi + \sigma_\phi \odot \epsilon\big) \big] = \mathbb{E}_{\epsilon} \big[ \nabla_\phi \log p_\theta\big(x \mid \mu_\phi + \sigma_\phi \odot \epsilon\big) \big] .
$$

Với một $$\epsilon$$ cố định, đường đi từ $$\phi$$ qua $$\mu$$ và $$\sigma$$ tới $$z$$ rồi tới loss là một đồ thị khả vi bình thường, và [[Backpropagation|backpropagation]] xử lý được: $$\partial z / \partial \mu = 1$$ và $$\partial z / \partial \sigma = \epsilon$$. Còn một cách khác là bộ ước lượng score-function, sẽ được giải thích sau trong bài [[Policy Gradients]]. Nó dùng được cả với các mẫu không khả vi, nhưng phương sai cao hơn nhiều.

<figure class="nb-fig">
<img src="/assets/img/notebook/autoencoders-reparameterization-trick.png" alt="Hai đồ thị tính toán. Trái, Original form: các hình thoi tất định phi và x trỏ tới một hình tròn xanh ngẫu nhiên z có phân phối q của z khi biết phi và x, rồi trỏ tới f. Phải, Reparameterized form: phi, x và một hình tròn xanh ngẫu nhiên epsilon có phân phối p của epsilon trỏ tới một hình thoi tất định z bằng g của phi, x và epsilon, rồi trỏ tới f; các mũi tên đỏ ghi Backprop cho thấy gradient của f theo z được truyền tiếp về phi." width="560" loading="lazy">
<figcaption>Hình 3. Vì sao thủ thuật này cho gradient đi qua. Trái: z là một nút ngẫu nhiên (hình tròn xanh) được rút từ q(z | φ, x), và một mẫu thì không có đạo hàm theo φ. Phải: tính ngẫu nhiên được chuyển sang một đầu vào riêng ε ~ p(ε), nên z = g(φ, x, ε) là một nút tất định (hình thoi xám) và backpropagation mang ∂f/∂z tiếp về các tham số φ của encoder (màu đỏ). Với encoder Gauss, g chính là μ + σ ⊙ ε.
<span class="nb-credit">Nguồn: Diederik P. Kingma, NIPS 2015 workshop slides, qua Lilian Weng (2018), <a href="https://lilianweng.github.io/posts/2018-08-12-vae/">From Autoencoder to Beta-VAE</a>.</span></figcaption>
</figure>

Như vậy, **một bước huấn luyện** gồm: mã hóa $$x$$ thành $$(\mu, \log \sigma^2)$$; rút $$\epsilon$$; đặt $$z = \mu + \sigma \odot \epsilon$$; giải mã thành $$\hat{x}$$; loss $$=$$ sai số tái tạo $$+$$ KL dạng tường minh; chạy backpropagation qua cả hai mạng.

## VAE giỏi gì và kém gì {#what-vaes-are-good-and-bad-at}

**Sinh dữ liệu và nội suy.** Lấy mẫu $$z \sim \mathcal{N}(0, I)$$ rồi giải mã. Vì không gian ẩn được lấp đầy một cách trơn tru, đi theo một đường thẳng giữa mã của hai ảnh sẽ giải mã ra một chuỗi biến hình dần dần từ ảnh này sang ảnh kia.

**Mẫu sinh bị mờ.** Ảnh do VAE sinh ra mờ hơn thấy rõ so với ảnh của [[Generative Adversarial Networks|GAN]] hay [[Diffusion Models|mô hình diffusion]]. Với decoder Gauss, khi có nhiều ảnh sắc nét cùng hợp lý cho một mã, sai số tái tạo đạt cực tiểu tại *trung bình* của chúng, mà trung bình thì mờ. Likelihood phạt rất nặng những lệch pixel nhỏ và không thưởng cho chi tiết sắc nét.

**Posterior collapse (sụp đổ posterior).** Với một decoder rất mạnh (chẳng hạn một decoder tự hồi quy), mô hình có thể bỏ qua hoàn toàn $$z$$: đặt $$q_\phi(z \mid x) = p(z)$$, trả KL bằng 0, và để decoder tự mô hình hóa $$x$$. Khi đó biến ẩn không mang thông tin gì. Làm yếu decoder, hoặc tăng dần trọng số KL từ 0 lên (KL annealing), là những cách chữa thường dùng.

## VAE bên trong các mô hình sinh hiện đại {#vaes-inside-modern-generators}

Ngày nay, công dụng quan trọng nhất của VAE là làm **bộ nén** cho các mô hình sinh khác.

- **Latent diffusion.** Phiên bản đầu tiên của Stable Diffusion huấn luyện một VAE tích chập ánh xạ một ảnh 512×512×3 thành một biểu diễn ẩn 64×64×4, từ $$786{,}432$$ con số xuống còn $$16{,}384$$ (ít hơn 48 lần), với trọng số KL nhỏ (nên nó gần với một autoencoder thường, chỉ được giữ gần prior) cộng thêm perceptual loss và adversarial loss để ảnh sắc nét. Sau đó mô hình diffusion làm việc hoàn toàn trong không gian ẩn này, rẻ hơn nhiều so với làm việc trên pixel; decoder của VAE biến biểu diễn ẩn cuối cùng thành ảnh ([[Diffusion Models]]).
- **Biến ẩn rời rạc.** VQ-VAE thay mã Gauss bằng chỉ số của vector gần nhất trong một codebook được học. Một ảnh trở thành một lưới các token rời rạc mà Transformer có thể mô hình hóa như văn bản ([[Language Models]]); nhiều mô hình sinh ảnh và âm thanh hoạt động theo cách này.

Phép suy ra ELBO ở trên cũng là điểm khởi đầu của các mô hình diffusion, vốn có thể hiểu như một VAE với nhiều tầng biến ẩn và một encoder cố định, không được học.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Encoder của một VAE cho ra $$\mu = (2, 0)$$ và $$\log \sigma^2 = (0, -2)$$ với một ảnh. Số hạng KL so với $$\mathcal{N}(0, I)$$ bằng bao nhiêu?</summary>

Dùng $$\tfrac12 (\mu^2 + \sigma^2 - 1 - \log \sigma^2)$$ cho từng chiều. Chiều thứ nhất: $$\tfrac12 (4 + 1 - 1 - 0) = 2$$. Chiều thứ hai: $$\sigma^2 = e^{-2} \approx 0.135$$, nên $$\tfrac12 (0 + 0.135 - 1 + 2) \approx 0.568$$. Tổng cộng khoảng 2.57 nat.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao không thể sinh ảnh mới bằng cách giải mã các mã ngẫu nhiên từ một autoencoder thường?</summary>

Hàm loss của nó không nói gì về việc mã nên nằm ở đâu, nên mã của dữ liệu huấn luyện tạo thành các cụm méo mó, có khe hở và những vùng trống, và không có phân phối nào đã biết để lấy mẫu. Một mã ngẫu nhiên có thể rơi vào chỗ decoder chưa từng được huấn luyện, và ở đó không có gì khiến đầu ra giống dữ liệu thật. Số hạng KL của VAE kéo các mã về phía $$\mathcal{N}(0, I)$$ để mẫu lấy từ prior giải mã ra thứ trông hợp lý (xem [Vì sao autoencoder không sinh được dữ liệu](#why-an-autoencoder-cannot-generate)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao VAE tính $$z = \mu + \sigma \odot \epsilon$$ với $$\epsilon \sim \mathcal{N}(0, I)$$ thay vì lấy mẫu $$z$$ trực tiếp từ $$\mathcal{N}(\mu, \sigma^2)$$?</summary>

Bước lấy mẫu không có đạo hàm theo tham số của encoder. Đưa phần ngẫu nhiên ra thành một đầu vào riêng $$\epsilon$$ làm $$z$$ trở thành một hàm tất định, khả vi theo $$\mu$$ và $$\sigma$$, với $$\partial z / \partial \mu = 1$$ và $$\partial z / \partial \sigma = \epsilon$$, nên backpropagation đi tới được encoder.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Khi huấn luyện một VAE với decoder tự hồi quy rất mạnh, bạn thấy số hạng KL tụt xuống gần 0 ở mọi chiều ẩn. Đó có phải dấu hiệu tốt không?</summary>

Không. Điều đó nghĩa là $$q_\phi(z \mid x) \approx p(z)$$ với mọi đầu vào, nên mã không mang thông tin gì về $$x$$ và decoder tự mô hình hóa dữ liệu một mình: đó là posterior collapse. Làm yếu decoder hoặc tăng dần trọng số KL từ 0 lên là những cách chữa thường dùng.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn huấn luyện một autoencoder có encoder và decoder tuyến tính, mã 10 chiều và sai số bình phương trên dữ liệu đã trừ trung bình. Nó học được gì?</summary>

Phép tái tạo tuyến tính hạng 10 tốt nhất, tức phép chiếu lên 10 hướng chính đầu tiên: nó tái tạo tốt đúng bằng PCA với 10 thành phần, và decoder của nó sinh ra cùng không gian con đó, dù các cột của nó không nhất thiết là chính các hướng chính (xem [Autoencoder tuyến tính chính là PCA](#a-linear-autoencoder-is-pca)).

</details>

## Tìm hiểu thêm {#learn-more}

- [CS236 Deep Generative Models notes](https://deepgenerativemodels.github.io/): phần ghi chú về variational autoencoder và ELBO.
- [Lilian Weng, "From Autoencoder to Beta-VAE"](https://lilianweng.github.io/posts/2018-08-12-vae/): đi gọn gàng một lượt từ autoencoder đến VAE và các biến thể của nó.
- Kingma và Welling, [An Introduction to Variational Autoencoders](https://arxiv.org/abs/1906.02691): một bài hướng dẫn dài do chính các tác giả của VAE viết.
- [Deep Learning book](https://www.deeplearningbook.org/), chương 14 Autoencoders và chương 20 Deep Generative Models.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Hình 1: toàn bộ số đo.** Một autoencoder thường và một VAE, đều có mã 2 chiều, được huấn luyện trên cùng 1,797 ảnh chữ số (8×8 pixel).

(a) Các mã của autoencoder, tô màu theo chữ số: những vùng có hình dạng và kích thước không đều, xen giữa là các khoảng trống, và vị trí của chúng không liên quan gì đến gốc tọa độ.

(b) Các mã của VAE (giá trị trung bình do encoder trả về, xem phần dưới) lấp đầy vùng mà phân phối Gauss chuẩn N(0, I) dồn khối lượng xác suất; hai vòng tròn nét đứt ứng với 1 và 2 độ lệch chuẩn.

(c) Cùng 24 mã ngẫu nhiên lấy từ N(0, I), do mỗi mô hình giải mã. Autoencoder chỉ trả về vài chữ số có mã tình cờ nằm gần gốc tọa độ, cùng một số hình không ra chữ số; VAE trả về nhiều chữ số khác nhau. Khung dày đánh dấu những ảnh cách xa mọi ảnh huấn luyện: xa hơn so với 99% số ảnh tái tạo của chính mô hình đó. Tính trung bình trên bốn lần huấn luyện, 29% số mẫu của autoencoder nằm xa như vậy, so với 5% của VAE.

</div>
