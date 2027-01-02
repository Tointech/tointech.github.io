---
title: Autoencoders and VAEs
updated: 2027-01-02
order: 1
tags: [generative-models, deep-learning]
aliases: [VAE, Autoencoder]
---

> **Vì sao quan trọng?** Autoencoder là một mạng nén đầu vào của nó thành vài con số và học cách dựng lại đầu vào từ những con số đó. Vài con số này là những đặc trưng hữu ích, và không cần nhãn để học chúng. Variational autoencoder (VAE, autoencoder biến phân) còn kiểm soát cách các con số này phân bố, để ta có thể rút ngẫu nhiên những con số mới và biến chúng thành dữ liệu mới. Nó được huấn luyện với một hàm mục tiêu gọi là ELBO, một cận dưới của likelihood của dữ liệu. ELBO xuất hiện trở lại trong [[Diffusion Models]], và nhiều mô hình sinh ảnh ngày nay (latent diffusion) làm việc trên các con số đã nén của một VAE thay vì trên pixel.

**Cần biết trước:** [[Neural Networks]] · [[Principal Component Analysis]] · [[Gaussian Distribution]] · [[Maximum Likelihood Estimation]] · [[KL Divergence]]<br>**Đọc tiếp:** [[Generative Adversarial Networks]] · [[Diffusion Models]] · [[Contrastive Learning]]
{: .nb-path}

## Nén bằng cách tái tạo {#compression-by-reconstruction}

Làm sao để một mạng học được các đặc trưng hữu ích từ ảnh mà không cần nhãn? Một câu trả lời: bắt nó nén. Một **autoencoder** gồm hai phần:

- một **encoder** $$f$$ ánh xạ đầu vào $$x$$, một vector gồm $$D$$ con số, thành một **mã (code)** ngắn $$z = f(x)$$ chỉ gồm $$k$$ con số, trong đó $$k$$ nhỏ hơn $$D$$ rất nhiều (viết là $$k \ll D$$). Mã còn được gọi là vector ẩn (latent vector), và không gian của mọi mã là không gian ẩn (latent space);
- một **decoder** $$g$$ ánh xạ mã trở lại thành $$D$$ con số, $$\hat{x} = g(z)$$, gọi là **bản tái tạo** (reconstruction) của $$x$$.

Cả hai đều là mạng nơ-ron ([[CNN|CNN]] nếu làm với ảnh). Chúng được huấn luyện cùng nhau để bản tái tạo gần với đầu vào. Với $$N$$ ví dụ huấn luyện $$x_1, \dots, x_N$$, loss là trung bình của bình phương khoảng cách giữa mỗi ví dụ và bản tái tạo của nó:

$$
L(f, g) = \frac{1}{N} \sum_{n=1}^{N} \big\lVert x_n - g(f(x_n)) \big\rVert^2 .
$$

Giá trị đích chính là đầu vào, nên không cần nhãn. Nếu mã lớn bằng đầu vào, cả hai mạng có thể chỉ sao chép nó và không học được gì. Mã nhỏ, gọi là **nút thắt cổ chai (bottleneck)**, ngăn điều này. Để mô tả $$x$$ bằng ít con số, mạng phải tìm ra các ví dụ có điểm gì chung. Một ảnh chữ số viết tay 28×28 pixel có $$D = 784$$ con số. Nhưng phần lớn các tổ hợp của 784 giá trị pixel trông như nhiễu, và chỉ rất ít tổ hợp trông như một chữ số. Vì vậy một mã gồm 10 đến 30 con số là đủ để dựng lại một chữ số mà ta vẫn nhận ra được.

### Autoencoder tuyến tính chính là PCA {#a-linear-autoencoder-is-pca}

Cho encoder và decoder mỗi bên chỉ là một ma trận, không có hàm kích hoạt. Encoder $$z = W_e x$$ dùng ma trận $$W_e$$ có $$k$$ hàng và $$D$$ cột, còn decoder $$\hat{x} = W_d z$$ dùng ma trận $$W_d$$ có $$D$$ hàng và $$k$$ cột. Dùng dữ liệu đã trừ trung bình, tức là trung bình của mọi đặc trưng bằng 0.

Ghép lại, chúng tính $$\hat{x} = W_d W_e x$$. Tích $$W_d W_e$$ là một ma trận $$D \times D$$, nhưng hạng của nó không quá $$k$$, vì mọi thứ đều đi qua chỉ $$k$$ con số. Vậy việc huấn luyện tìm ma trận có hạng không quá $$k$$ dựng lại dữ liệu với sai số bình phương nhỏ nhất. [[Principal Component Analysis]] cho lời giải của đúng bài toán này: chiếu dữ liệu lên $$k$$ hướng chính đầu tiên, những hướng mà dữ liệu biến thiên nhiều nhất. Vì vậy autoencoder tuyến tính tốt nhất có cùng sai số tái tạo với PCA, và các cột của decoder sinh ra (span) cùng một không gian con với các hướng chính.

Bản thân các cột có thể là những vector khác. Với mọi ma trận khả nghịch $$A$$ kích thước $$k \times k$$, ta có thể thay $$W_d$$ bằng $$W_d A^{-1}$$ và $$W_e$$ bằng $$A W_e$$. Tích vẫn giữ nguyên, vì $$A^{-1} A = I$$.

Do đó một autoencoder có hàm kích hoạt có thể xem là một **PCA phi tuyến**. PCA mô tả dữ liệu bằng một không gian con phẳng, chẳng hạn một mặt phẳng. Autoencoder còn có thể dùng một mặt cong ít chiều (một *đa tạp*, manifold), chẳng hạn một tờ giấy bị uốn cong.

### Các biến thể học được đặc trưng tốt hơn {#variants-that-learn-better-features}

Nút thắt là một cách để ngăn mạng sao chép nguyên xi. Còn có những cách khác:

- **Denoising autoencoder** (autoencoder khử nhiễu) nhận một đầu vào đã bị làm hỏng, chẳng hạn có thêm nhiễu hoặc có một số pixel bị đặt bằng 0, và phải trả lại bản gốc sạch. Giờ sao chép đầu vào thì sao chép cả chỗ hỏng, nên mạng phải học được dữ liệu sạch trông như thế nào. [[Diffusion Models]] dùng cùng ý tưởng này: chúng được huấn luyện để khử nhiễu ở mọi độ mạnh.
- **Masked autoencoder** che một phần đầu vào và phải điền lại phần đó. MAE, một phương pháp cho ảnh, che 75% số ô vuông nhỏ (patch) mà ảnh được cắt thành. Mô hình ngôn ngữ BERT che 15% số token của một văn bản. Giá trị đích lấy từ chính dữ liệu, cách học này gọi là tự giám sát (self-supervised). Với [[Vision Transformer|Vision Transformer]], nó được dùng để pretraining, như một lựa chọn thay cho [[Contrastive Learning]], cách học bằng việc so sánh các cặp ví dụ.
- **Sparse autoencoder** (autoencoder thưa) dùng một mã *dài*, thường dài hơn cả đầu vào, nhưng thêm vào loss một khoản phạt giữ cho hầu hết các phần tử của mã bằng 0. Các nhà nghiên cứu dùng chúng để tách activation bên trong một mô hình ngôn ngữ thành những đặc trưng mà con người hiểu được.

## Vì sao autoencoder không sinh được dữ liệu {#why-an-autoencoder-cannot-generate}

Huấn luyện một autoencoder có mã gồm hai con số trên ảnh chữ số. Khi đó mỗi ảnh huấn luyện trở thành một điểm trên mặt phẳng, và ta vẽ được tất cả (Hình 1a). Bạn sẽ thấy gần như mỗi chữ số có một vùng. Các vùng có hình dạng không đều, có khe hở giữa chúng và những khoảng trống rộng. Để tạo một ảnh mới, ta có thể chọn một điểm ngẫu nhiên $$z$$ rồi giải mã nó. Nhưng nếu $$z$$ rơi vào một khe hở, decoder chưa bao giờ được huấn luyện trên một mã như vậy, và không có gì khiến đầu ra của nó trông giống một chữ số (Hình 1c).

Lý do là loss không nói các mã nên nằm ở đâu. Encoder có thể đặt chúng ở bất kỳ chỗ nào và để lại lỗ hổng, miễn là decoder dựng lại được các ảnh huấn luyện từ chúng. Để **sinh** dữ liệu mới, ta cần hai điều. Ta phải biết một phân phối $$p(z)$$ để rút mã, và mọi mã mà phân phối này dễ cho ra đều phải giải mã thành thứ trông như dữ liệu thật. Variational autoencoder (Kingma và Welling, 2013) được huấn luyện để có cả hai (Hình 1b).

<figure class="nb-fig">
<img src="/assets/img/notebook/autoencoders-latent-space.png" alt="Ba ô. (a) Biểu đồ phân tán các mã 2 chiều của một autoencoder, tô màu theo chữ số: mười vùng có hình dạng khác nhau, trải từ khoảng −2 đến 8 trên trục thứ nhất và −6 đến 7 trên trục thứ hai, xen giữa là những khoảng trống rộng; hai vòng tròn nét đứt của N(0, I) quanh gốc tọa độ chỉ phủ một phần vùng của các chữ số 4, 1, 8, 9 và 7. (b) Các mã của VAE: mười vùng nằm sát nhau quanh gốc tọa độ và lấp đầy hai vòng tròn nét đứt. (c) Hai khối, mỗi khối 24 ảnh xám nhỏ, được giải mã từ cùng các mã ngẫu nhiên. Ảnh của autoencoder phần lớn là các chữ số 9, 4 và 1, trong đó 7 ảnh có khung dày, vài ảnh không ra chữ số nào; ảnh của VAE là nhiều chữ số khác nhau, với 1 khung dày." loading="lazy">
<figcaption>Hình 1. Một autoencoder thường và một VAE với mã 2 chiều, huấn luyện trên cùng các ảnh chữ số. (a) Các mã của autoencoder, tô màu theo chữ số: những vùng không đều, xen giữa là các khoảng trống. (b) Các mã của VAE lấp đầy vùng mà phân phối Gauss chuẩn dồn khối lượng xác suất (vòng tròn nét đứt: 1 và 2 độ lệch chuẩn). (c) Cùng 24 mã ngẫu nhiên do mỗi mô hình giải mã. Khung dày đánh dấu ảnh nằm xa bất thường so với mọi ảnh huấn luyện. Tính trên bốn lần huấn luyện, điều này xảy ra với 29% số mẫu ngẫu nhiên của autoencoder và 5% của VAE. <a href="#figure-1-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: scikit-learn digits (UCI Optical Recognition of Handwritten Digits, Alpaydin và Kaynak 1998, CC BY 4.0). Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## VAE như một mô hình biến ẩn {#the-vae-as-a-latent-variable-model}

VAE giả định rằng mỗi điểm dữ liệu $$x$$ được tạo ra qua hai bước ngẫu nhiên:

1. Rút một mã $$z$$ từ $$p(z) = \mathcal{N}(0, I)$$, phân phối [[Gaussian|Gauss]] chuẩn trong $$k$$ chiều. Nghĩa là mỗi số trong $$k$$ con số được rút độc lập với trung bình 0 và phương sai 1. Phân phối $$p(z)$$ được gọi là **prior** (phân phối tiên nghiệm).
2. Rút $$x$$ từ $$p_\theta(x \mid z)$$, phân phối của dữ liệu ứng với mã này. Mạng decoder, có các trọng số mà ta gọi là $$\theta$$, tính phân phối đó từ $$z$$. Một lựa chọn phổ biến là phân phối Gauss $$\mathcal{N}\big(g_\theta(z), s^2 I\big)$$: trung bình của nó là đầu ra $$g_\theta(z)$$ của decoder, và mọi pixel dao động quanh đó với cùng phương sai $$s^2$$.

Khi đó việc sinh dữ liệu rất dễ: rút một mã rồi giải mã nó. Để huấn luyện, ta muốn dùng [[Maximum Likelihood Estimation|ước lượng hợp lý cực đại]]: chọn các trọng số làm cho $$\log p_\theta(x)$$, lấy trung bình trên các ảnh huấn luyện, lớn nhất có thể. Ở đây $$p_\theta(x)$$ là xác suất để hai bước trên tạo ra $$x$$:

$$
p_\theta(x) = \int p_\theta(x \mid z) \, p(z) \, dz .
$$

Tích phân này là trung bình của $$p_\theta(x \mid z)$$ trên mọi mã có thể có, trong đó mã nào được prior $$p(z)$$ rút ra thường xuyên hơn thì được tính nhiều hơn.

**Vì sao tích phân này khó tính.** Gần như mọi $$z$$ đều giải mã ra một thứ chẳng giống $$x$$ chút nào. Để các con số nhỏ gọn, giả sử chỉ có 1,000 mã, khả năng như nhau. Một mã trong số đó sinh ra $$x$$ với xác suất 0.5, còn các mã khác không bao giờ. Khi đó $$p_\theta(x) = 0.5 / 1{,}000 = 0.0005$$.

Giờ giả sử ta không biết mã nào là mã hữu ích, và ước lượng trung bình này bằng cách rút 100 mã ngẫu nhiên, như trong [[Monte Carlo]]. Mỗi lần rút trượt mã hữu ích với xác suất 0.999, nên cả 100 lần đều trượt với xác suất $$0.999^{100} \approx 0.90$$. Vậy trong 90% trường hợp, ước lượng bằng 0. Trong một không gian ẩn thật có nhiều chiều, các mã hữu ích còn hiếm hơn nhiều so với 1 trên 1,000, nên ta sẽ cần quá nhiều lần rút.

**Điều gì sẽ giúp được.** Ta muốn chỉ rút những mã có thể đã sinh ra $$x$$. Phân phối của chúng là phân phối hậu nghiệm (posterior) $$p_\theta(z \mid x)$$: khả năng của từng mã sau khi đã thấy $$x$$. Theo [[Bayes' Theorem]], nó bằng $$p_\theta(x \mid z) \, p(z) / p_\theta(x)$$. Nhưng công thức này chứa $$p_\theta(x)$$, con số mà ta không tính được.

Vì vậy VAE dùng một **encoder** *xấp xỉ* posterior. Đó là mạng thứ hai, với các trọng số $$\phi$$. Khi nhận $$x$$, nó trả về một phân phối Gauss trên các mã, mà ta gọi là $$q_\phi(z \mid x)$$:

$$
q_\phi(z \mid x) = \mathcal{N}\big(\mu_\phi(x), \, \mathrm{diag}(\sigma^2_\phi(x))\big) .
$$

Ở đây $$\mu_\phi(x)$$ là một vector gồm $$k$$ giá trị trung bình và $$\sigma^2_\phi(x)$$ là một vector gồm $$k$$ phương sai, cả hai đều do encoder tính ra. $$\mathrm{diag}$$ đặt các phương sai lên đường chéo của ma trận hiệp phương sai và đặt 0 ở mọi chỗ khác, nên $$k$$ con số của mã được rút độc lập. Chẳng hạn với $$k = 2$$, encoder có thể cho ra các trung bình $$(1.0, -0.5)$$ và các độ lệch chuẩn $$(0.2, 0.1)$$ với một ảnh. Khi đó ảnh này không phải là một điểm trong không gian ẩn mà là một vùng nhỏ quanh $$(1.0, -0.5)$$.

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
<figcaption>Hình 2. Một VAE. Encoder ánh xạ x thành các trung bình μ và logarit của các phương sai, log σ², của một phân phối Gauss trên các mã. Một mã được tính theo z = μ + σ ⊙ ε, trong đó ε là nhiễu ngẫu nhiên và ⊙ nhân theo từng phần tử. Decoder ánh xạ z ngược lại thành một bản tái tạo. Loss gồm hai phần: sai số tái tạo (màu cam) và một khoản phạt KL kéo μ và σ về phía các giá trị của prior N(0, I). Các phần sau giải thích từng bộ phận.</figcaption>
</figure>

## Suy ra ELBO {#deriving-the-elbo}

Ta muốn làm $$\log p_\theta(x)$$ lớn lên, nhưng không tính được nó. Lối ra là tìm một đại lượng mà ta tính *được* và không bao giờ lớn hơn $$\log p_\theta(x)$$. Khi đẩy đại lượng đó lên, ta bảo đảm cho $$\log p_\theta(x)$$ một mức tối thiểu ngày càng cao.

**Bước 1. Để encoder chọn mã.** Gần như mọi mã rút từ prior đều vô dụng với một $$x$$ cho trước, nên ta rút chúng từ phân phối của encoder $$q_\phi(z \mid x)$$. Ta viết $$p_\theta(x, z) = p_\theta(x \mid z) \, p(z)$$ cho xác suất đồng thời của $$x$$ và $$z$$, chính là thứ nằm bên trong tích phân. Để tích phân không đổi, nhân và chia cho $$q_\phi(z \mid x)$$ bên trong nó:

$$
\log p_\theta(x) = \log \int q_\phi(z \mid x) \, \frac{p_\theta(x, z)}{q_\phi(z \mid x)} \, dz = \log \mathbb{E}_{q_\phi} \left[ \frac{p_\theta(x, z)}{q_\phi(z \mid x)} \right] .
$$

$$\mathbb{E}_{q_\phi}$$ là trung bình trên các mã rút từ $$q_\phi(z \mid x)$$. Phép chia bù lại cho cách rút mới: nếu encoder rút một mã thường xuyên gấp 10 lần so với prior thì mỗi lần mã đó chỉ được tính bằng một phần mười.

**Bước 2. Đưa log vào trong phép trung bình.** Khi huấn luyện, ta chỉ đủ sức dùng một hai mã ngẫu nhiên cho mỗi ảnh. Với một trung bình của các log thì thế là đủ: mỗi ước lượng có nhiễu, nhưng tính trung bình thì đúng. Với log của một trung bình thì không như vậy, các ước lượng tính trung bình sẽ quá nhỏ. Vì vậy ta muốn đưa log vào trong. Hai đại lượng này không bằng nhau, nhưng bất đẳng thức Jensen ([[Convexity]]) cho biết cái nào lớn hơn. Lấy hai giá trị 1 và 9. Log của trung bình là $$\log 5 \approx 1.61$$, còn trung bình của các log là $$(\log 1 + \log 9)/2 \approx 1.10$$. Log là một hàm lõm (đồ thị của nó cong xuống), và với một hàm như vậy, log của trung bình không bao giờ nhỏ hơn:

$$
\log p_\theta(x) \ge \mathbb{E}_{q_\phi} \left[ \log \frac{p_\theta(x, z)}{q_\phi(z \mid x)} \right] =: \mathrm{ELBO}(x) .
$$

**Bước 3. Tách cận này thành hai phần.** Vế phải được gọi là **evidence lower bound (ELBO)**, tức cận dưới của evidence ("evidence" là một tên gọi khác của $$p(x)$$). Ký hiệu $$=:$$ nghĩa là ta đặt tên này cho vế bên trái nó. Giờ lại viết $$p_\theta(x, z)$$ thành $$p_\theta(x \mid z) \, p(z)$$. Log của một tích là tổng của các log, nên ta được hai trung bình:

$$
\mathrm{ELBO}(x) = \mathbb{E}_{q_\phi} \big[ \log p_\theta(x \mid z) \big] + \mathbb{E}_{q_\phi} \left[ \log \frac{p(z)}{q_\phi(z \mid x)} \right]
$$

$$
= \underbrace{\mathbb{E}_{q_\phi(z \mid x)} \big[ \log p_\theta(x \mid z) \big]}_{\text{reconstruction}} - \underbrace{\mathrm{KL}\big( q_\phi(z \mid x) \,\Vert\, p(z) \big)}_{\text{regularizer}} .
$$

Trung bình thứ hai chứa $$\log (p/q)$$, bằng $$-\log(q/p)$$, và trung bình của $$\log (q/p)$$ theo $$q$$ chính là [[KL Divergence]] từ $$q$$ đến $$p$$. Dấu trừ đến từ đó.

**Cận này cách giá trị thật bao xa?** Viết xác suất đồng thời theo chiều ngược lại, $$p_\theta(x, z) = p_\theta(z \mid x) \, p_\theta(x)$$, rồi đặt vào định nghĩa của ELBO. Thừa số $$p_\theta(x)$$ không phụ thuộc $$z$$, nên log của nó ra được ngoài phép trung bình, và phần còn lại lại là một KL divergence với dấu trừ: $$\mathrm{ELBO}(x) = \log p_\theta(x) - \mathrm{KL}\big( q_\phi(z \mid x) \,\Vert\, p_\theta(z \mid x) \big)$$. Nói cách khác,

$$
\log p_\theta(x) = \mathrm{ELBO}(x) + \mathrm{KL}\big( q_\phi(z \mid x) \,\Vert\, p_\theta(z \mid x) \big) .
$$

Khoảng chênh chính là KL divergence từ phân phối của encoder đến posterior thật. Nó không bao giờ âm, và bằng 0 khi hai phân phối bằng nhau. Vì vậy, nâng ELBO lên có hai tác dụng:

- Thay đổi các trọng số $$\phi$$ của encoder không làm $$\log p_\theta(x)$$ thay đổi. Nếu ELBO tăng thì KL divergence phải giảm, nên encoder tiến gần hơn đến posterior thật.
- Thay đổi các trọng số $$\theta$$ của decoder nâng một cận dưới của $$\log p_\theta(x)$$ lên, nên decoder học cách cho dữ liệu huấn luyện một xác suất cao hơn.

Cả hai mạng được huấn luyện cùng nhau trên cùng một hàm mục tiêu. Huấn luyện là cực tiểu hóa một loss, nên loss của VAE là $$-\mathrm{ELBO}$$, lấy trung bình trên dữ liệu.

### Đọc hiểu hai số hạng {#reading-the-two-terms}

**Tái tạo.** Rút một mã từ phân phối của encoder ứng với $$x$$, rồi hỏi decoder cho $$x$$ xác suất bao nhiêu khi nhận mã này. Với decoder Gauss có phương sai cố định $$s^2$$, log của mật độ Gauss là

$$
\log p_\theta(x \mid z) = -\frac{1}{2 s^2} \lVert x - g_\theta(z) \rVert^2 + \text{const},
$$

trong đó "const" không phụ thuộc các trọng số. Vậy cực đại hóa số hạng này nghĩa là cực tiểu hóa sai số bình phương của autoencoder, nhân với $$1/(2s^2)$$. Nếu mỗi pixel chỉ là 0 hoặc 1, decoder cho ra xác suất bằng 1 của từng pixel (phân phối Bernoulli), và số hạng này trở thành [[Cross-Entropy|cross-entropy]] nhị phân với dấu trừ.

**Số hạng chính quy hóa KL.** Số hạng này kéo phân phối của encoder ứng với mỗi ảnh về phía prior $$\mathcal{N}(0, I)$$: các trung bình về 0 và các độ lệch chuẩn về 1. Autoencoder thông thường không có gì như vậy. Ở đây các mã không thể đi xa khỏi gốc tọa độ, và mỗi ảnh phủ một vùng nhỏ thay vì một điểm. Vì vậy các vùng của những ảnh huấn luyện khác nhau chồng lên nhau và lấp đầy không gian (Hình 1b). Khi đó, một mã rút từ prior thường rơi vào chỗ mà decoder đã được huấn luyện.

Hai số hạng kéo theo hai hướng ngược nhau. Để tái tạo tốt, mỗi ảnh nên có một mã riêng và chính xác, nên các $$\sigma$$ phải nhỏ và các $$\mu$$ phải xa nhau. Để số hạng KL nhỏ, phân phối phải là $$\mathcal{N}(0, I)$$ với mọi ảnh, và khi đó mã không nói gì về $$x$$. Phương sai $$s^2$$ của decoder quyết định số hạng nào được tính nhiều hơn: $$s^2$$ nhỏ cho sai số tái tạo một trọng số $$1/(2s^2)$$ lớn. Một cách khác là nhân số hạng KL với một trọng số $$\beta$$, gọi là **β-VAE**. Với $$\beta > 1$$, các mã ở gần prior hơn, và đôi khi mỗi con số của mã mô tả một tính chất riêng, chẳng hạn kích thước hay góc xoay (một mã *disentangled*). Với $$\beta < 1$$, các bản tái tạo sắc nét hơn.

## Số hạng KL dạng tường minh {#the-kl-term-in-closed-form}

Số hạng KL không cần ước lượng bằng các mã ngẫu nhiên. Cả hai phân phối đều là Gauss với các chiều độc lập, nên KL divergence là một tổng theo $$k$$ chiều của mã, và mỗi phần có một công thức chính xác. Với $$\mu_j$$ và $$\sigma_j$$ là trung bình và độ lệch chuẩn ở chiều $$j$$:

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

Mỗi phần chỉ bằng 0 khi $$\mu_j = 0$$, $$\sigma_j = 1$$, tức là khi phân phối của encoder bằng prior. **Tính bằng số:** một chiều có $$\mu = 1$$ và $$\sigma = 0.5$$, tức $$\sigma^2 = 0.25$$, tốn $$\tfrac12 (1 + 0.25 - 1 - \log 0.25) = \tfrac12 (0.25 + 1.386) = 0.818$$ nat. (Nat là đơn vị thông tin khi log là logarit tự nhiên.) Một chiều có phân phối rất hẹp, $$\mu = 0$$ và $$\sigma = 0.1$$, tức $$\sigma^2 = 0.01$$, tốn $$\tfrac12 (0.01 - 1 + 4.605) = 1.81$$ nat. Phần $$-\log \sigma^2 = 4.605$$ làm nó đắt, và phần này tăng không giới hạn khi $$\sigma$$ tiến về 0. Vì vậy encoder không thể co một vùng lại thành một điểm.

Trong thực tế, mạng encoder cho ra $$\log \sigma^2$$ thay vì $$\sigma$$. Đầu ra của một mạng có thể là bất kỳ số nào, dương hay âm. Độ lệch chuẩn phải dương, nhưng log của nó có thể là bất kỳ số nào, nên không cần thêm quy tắc gì. Ta lấy lại $$\sigma$$ bằng $$\sigma = \exp(\tfrac12 \log \sigma^2)$$. Công thức KL cũng cần $$\log \sigma^2$$, và dùng được đầu ra này trực tiếp.

## Thủ thuật tham số hóa lại {#the-reparameterization-trick}

Số hạng tái tạo là một trung bình trên các mã $$z$$ rút từ $$q_\phi(z \mid x)$$. Trong thực tế, người ta dùng một mã ngẫu nhiên cho mỗi ảnh huấn luyện để ước lượng. Nhưng khi đó giữa encoder và loss có một lần rút ngẫu nhiên. Làm sao [[Backpropagation|backpropagation]] đi qua được nó?

**Vấn đề.** Để huấn luyện encoder, ta phải biết $$z$$ thay đổi thế nào khi $$\mu$$ thay đổi một chút. Nếu chỉ rút lại $$z$$, nó còn thay đổi vì may rủi nữa, và ta không biết phần thay đổi nào là do $$\mu$$. Một lần rút ngẫu nhiên không có đạo hàm theo các trọng số $$\phi$$ của encoder theo nghĩa thông thường.

**Cách khắc phục.** Rút riêng phần ngẫu nhiên, từ một phân phối không phụ thuộc vào encoder, rồi tính $$z$$ từ đó. Lấy một chiều với $$\mu = 2$$ và $$\sigma = 0.5$$, và giả sử lần rút từ $$\mathcal{N}(0, 1)$$ cho $$\epsilon = 1.2$$. Khi đó $$z = 2 + 0.5 \cdot 1.2 = 2.6$$.

Giờ giữ nguyên $$\epsilon$$ này và thay đổi đầu ra của encoder:

- tăng $$\mu$$ thêm 0.1 thì $$z$$ thành 2.7: nó dịch 0.1, nên đạo hàm là 1;
- thay vào đó, tăng $$\sigma$$ thêm 0.1 thì $$z$$ thành $$2 + 0.6 \cdot 1.2 = 2.72$$: nó dịch 0.12, nên đạo hàm là 1.2, chính là $$\epsilon$$.

Kết quả $$z$$ vẫn có đúng phân phối $$\mathcal{N}(\mu, \sigma^2)$$ mà ta muốn, vì nhân một biến Gauss chuẩn với $$\sigma$$ cho nó độ lệch chuẩn $$\sigma$$, và cộng $$\mu$$ dời trung bình của nó đến $$\mu$$. Cách làm này gọi là **thủ thuật tham số hóa lại (reparameterization trick)**. Viết cho mọi chiều cùng lúc, trong đó $$\odot$$ nhân theo từng phần tử:

$$
z = \mu_\phi(x) + \sigma_\phi(x) \odot \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I) .
$$

Giờ trung bình được lấy theo $$\epsilon$$, mà phân phối của nó không phụ thuộc $$\phi$$. Vì vậy gradient của trung bình bằng trung bình của các gradient ($$\nabla_\phi$$ là gradient theo các trọng số của encoder):

$$
\nabla_\phi \, \mathbb{E}_{\epsilon} \big[ \log p_\theta\big(x \mid \mu_\phi + \sigma_\phi \odot \epsilon\big) \big] = \mathbb{E}_{\epsilon} \big[ \nabla_\phi \log p_\theta\big(x \mid \mu_\phi + \sigma_\phi \odot \epsilon\big) \big] .
$$

Nghĩa là ta có thể rút một $$\epsilon$$, tính gradient ứng với nó, và tính trung bình thì được gradient đúng. Với một $$\epsilon$$ cố định, mọi bước từ $$\phi$$ đến $$\mu$$ và $$\sigma$$, rồi đến $$z$$ và đến loss đều có đạo hàm, và backpropagation hoạt động như thường lệ, với $$\partial z / \partial \mu = 1$$ và $$\partial z / \partial \sigma = \epsilon$$ như trong ví dụ. Còn một phương pháp khác là bộ ước lượng score-function, sẽ được giải thích sau trong bài [[Policy Gradients]]. Nó không cần đạo hàm của $$z$$, nên dùng được cả khi $$z$$ là một lựa chọn rời rạc, nhưng các ước lượng của nó thường dao động nhiều hơn hẳn giữa các lần rút.

<figure class="nb-fig">
<img src="/assets/img/notebook/autoencoders-reparameterization-trick.png" alt="Hai đồ thị tính toán. Trái, Original form: các hình thoi tất định phi và x trỏ tới một hình tròn xanh ngẫu nhiên z có phân phối q của z khi biết phi và x, rồi trỏ tới f. Phải, Reparameterized form: phi, x và một hình tròn xanh ngẫu nhiên epsilon có phân phối p của epsilon trỏ tới một hình thoi tất định z bằng g của phi, x và epsilon, rồi trỏ tới f; các mũi tên đỏ ghi Backprop cho thấy gradient của f theo z được truyền tiếp về phi." width="560" loading="lazy">
<figcaption>Hình 3. Vì sao thủ thuật này cho gradient đi qua. Ở đây f là loss. Trái: z được rút ngẫu nhiên (hình tròn xanh) từ q(z | φ, x), và một lần rút ngẫu nhiên thì không có đạo hàm theo φ. Phải: phần ngẫu nhiên là một đầu vào riêng ε, và z = g(φ, x, ε) được tính từ nó mà không có thêm ngẫu nhiên nào (hình thoi xám). Vì vậy backpropagation mang được gradient ∂f/∂z tiếp về các trọng số φ của encoder (màu đỏ). Với encoder Gauss, g chính là μ + σ ⊙ ε. (Chữ g này không phải là decoder.)
<span class="nb-credit">Nguồn: Diederik P. Kingma, NIPS 2015 workshop slides, qua Lilian Weng (2018), <a href="https://lilianweng.github.io/posts/2018-08-12-vae/">From Autoencoder to Beta-VAE</a>.</span></figcaption>
</figure>

Như vậy, **một bước huấn luyện** của VAE gồm: mã hóa $$x$$ thành $$\mu$$ và $$\log \sigma^2$$; rút $$\epsilon$$; tính $$z = \mu + \sigma \odot \epsilon$$; giải mã $$z$$ thành $$\hat{x}$$; cộng sai số tái tạo với số hạng KL theo công thức ở trên; tính gradient của tổng này cho cả hai mạng bằng backpropagation rồi cập nhật các trọng số.

## VAE giỏi gì và kém gì {#what-vaes-are-good-and-bad-at}

**Sinh dữ liệu và nội suy.** Để sinh dữ liệu, rút $$z$$ từ $$\mathcal{N}(0, I)$$ rồi giải mã nó. Bạn cũng có thể lấy mã của hai ảnh và giải mã các điểm trên đoạn thẳng nối chúng. Các vùng của những ảnh huấn luyện chồng lên nhau, nên trên đường đi có ít khe hở, và ảnh thứ nhất biến đổi từng bước thành ảnh thứ hai.

**Mẫu sinh bị mờ.** Ảnh của VAE mờ hơn ảnh của [[Generative Adversarial Networks|GAN]] hay [[Diffusion Models|mô hình diffusion]], hai loại mô hình sinh ở các bài tiếp theo. Lý do nằm ở sai số bình phương. Giả sử cùng một mã khớp với hai ảnh huấn luyện, một ảnh có cạnh ở pixel 10 và một ảnh có cạnh ở pixel 11. Decoder chỉ đưa ra được một câu trả lời, và sai số bình phương nhỏ nhất ở *trung bình* của hai ảnh, trong đó cạnh bị nhòe ra cả hai pixel.

**Posterior collapse (sụp đổ posterior).** Một số decoder có thể mô hình hóa dữ liệu mà không cần mã nào. Chẳng hạn một decoder tự hồi quy (autoregressive) tạo ảnh từng pixel một và nhìn thấy mọi pixel trước đó. Với một decoder như vậy, mô hình có thể bỏ qua $$z$$: encoder cho ra prior với mọi ảnh, $$q_\phi(z \mid x) = p(z)$$, và số hạng KL bằng 0. Khi đó mã không mang thông tin gì về $$x$$. Hai cách chữa thường dùng là một decoder yếu hơn, và một trọng số KL bắt đầu từ 0 rồi tăng chậm trong lúc huấn luyện (KL annealing), để mô hình học cách dùng mã trước.

## VAE bên trong các mô hình sinh hiện đại {#vaes-inside-modern-generators}

Ngày nay, một công dụng quan trọng của VAE là **nén** dữ liệu cho các mô hình sinh khác.

- **Latent diffusion.** Phiên bản đầu tiên của mô hình sinh ảnh Stable Diffusion dùng một VAE tích chập. Nó ánh xạ một ảnh 512×512 pixel với 3 màu, tức $$786{,}432$$ con số, thành một mã kích thước 64×64×4, tức $$16{,}384$$ con số, ít hơn 48 lần. Số hạng KL của nó có trọng số rất nhỏ, nên nó gần như là một autoencoder thường. Hai loss bổ sung làm cho các bản tái tạo sắc nét: perceptual loss, so sánh đặc trưng của hai ảnh trong một mạng đã huấn luyện thay vì so sánh pixel, và adversarial loss, trong đó một mạng thứ hai cố phân biệt bản tái tạo với ảnh thật. Sau đó mô hình diffusion sinh ra mã thay vì pixel, cần ít tính toán hơn nhiều, và decoder của VAE biến mã cuối cùng thành ảnh ([[Diffusion Models]]).
- **Mã rời rạc.** VQ-VAE (vector-quantized VAE) có một danh sách vector được học, gọi là codebook. Nó thay mỗi vector mà encoder cho ra bằng vector gần nhất trong danh sách và chỉ lưu số thứ tự của vector đó. Khi đó một ảnh trở thành một lưới các số nguyên. Transformer có thể học cách sinh ra các số này lần lượt từng số một, như với các token của một văn bản ([[Language Models]]). Nhiều mô hình sinh ảnh và âm thanh hoạt động theo cách này.

ELBO cũng được dùng để suy ra các mô hình diffusion. Có thể xem chúng như một VAE với nhiều mã nối tiếp nhau, mà encoder không được học: nó chỉ thêm nhiễu.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Encoder của một VAE cho ra $$\mu = (2, 0)$$ và $$\log \sigma^2 = (0, -2)$$ với một ảnh. Số hạng KL so với $$\mathcal{N}(0, I)$$ bằng bao nhiêu?</summary>

Dùng $$\tfrac12 (\mu^2 + \sigma^2 - 1 - \log \sigma^2)$$ cho từng chiều. Ở chiều thứ nhất, $$\mu = 2$$ và $$\log \sigma^2 = 0$$, nên $$\sigma^2 = e^{0} = 1$$ và chi phí là $$\tfrac12 (4 + 1 - 1 - 0) = 2$$. Ở chiều thứ hai, $$\mu = 0$$ và $$\log \sigma^2 = -2$$, nên $$\sigma^2 = e^{-2} \approx 0.135$$ và chi phí là $$\tfrac12 (0 + 0.135 - 1 + 2) \approx 0.568$$. Tổng cộng khoảng 2.57 nat.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao không thể sinh ảnh mới bằng cách giải mã các mã ngẫu nhiên từ một autoencoder thường?</summary>

Loss của nó không nói các mã nên nằm ở đâu, nên mã của các ảnh huấn luyện tạo thành những vùng không đều, xen giữa là khe hở và khoảng trống, và ta không biết phân phối nào để rút ra những mã giống chúng. Một mã ngẫu nhiên có thể rơi vào chỗ decoder chưa từng được huấn luyện, và ở đó không có gì khiến đầu ra giống dữ liệu thật. Số hạng KL của VAE kéo các mã về phía $$\mathcal{N}(0, I)$$ để mẫu lấy từ prior giải mã ra thứ trông hợp lý (xem [Vì sao autoencoder không sinh được dữ liệu](#why-an-autoencoder-cannot-generate)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao VAE tính $$z = \mu + \sigma \odot \epsilon$$ với $$\epsilon \sim \mathcal{N}(0, I)$$ thay vì lấy mẫu $$z$$ trực tiếp từ $$\mathcal{N}(\mu, \sigma^2)$$?</summary>

Một lần rút ngẫu nhiên không có đạo hàm theo các trọng số của encoder. Nếu phần ngẫu nhiên là một đầu vào riêng $$\epsilon$$ thì $$z$$ là một hàm bình thường của $$\mu$$ và $$\sigma$$, với các đạo hàm $$\partial z / \partial \mu = 1$$ và $$\partial z / \partial \sigma = \epsilon$$, nên backpropagation đi tới được encoder. Phân phối của $$z$$ trong cả hai trường hợp là như nhau.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Khi huấn luyện một VAE với decoder tự hồi quy rất mạnh, bạn thấy số hạng KL tụt xuống gần 0 ở mọi chiều ẩn. Đó có phải dấu hiệu tốt không?</summary>

Không. Số hạng KL chỉ bằng 0 khi encoder cho ra prior, nên ở đây $$q_\phi(z \mid x) \approx p(z)$$ với mọi đầu vào. Khi đó mã gần như không mang thông tin gì về $$x$$, và decoder tự mô hình hóa dữ liệu một mình. Đó là posterior collapse. Các cách chữa thường dùng là một decoder yếu hơn, hoặc một trọng số KL bắt đầu từ 0 rồi tăng chậm.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn huấn luyện một autoencoder có encoder và decoder tuyến tính, mã 10 chiều và sai số bình phương trên dữ liệu đã trừ trung bình. Nó học được gì?</summary>

Nếu việc huấn luyện tìm được các trọng số tốt nhất, nó đã học được cùng phép chiếu với PCA 10 thành phần: chiếu lên 10 hướng chính đầu tiên. Vì vậy nó có cùng sai số tái tạo với PCA, và các cột của decoder sinh ra cùng một không gian con, dù chúng không nhất thiết là chính các hướng chính (xem [Autoencoder tuyến tính chính là PCA](#a-linear-autoencoder-is-pca)).

</details>

## Tìm hiểu thêm {#learn-more}

- [CS236 Deep Generative Models notes](https://deepgenerativemodels.github.io/): phần ghi chú về variational autoencoder và ELBO.
- [Lilian Weng, "From Autoencoder to Beta-VAE"](https://lilianweng.github.io/posts/2018-08-12-vae/): đi gọn gàng một lượt từ autoencoder đến VAE và các biến thể của nó.
- Kingma và Welling, [An Introduction to Variational Autoencoders](https://arxiv.org/abs/1906.02691): một bài hướng dẫn dài do chính các tác giả của VAE viết.
- [Deep Learning book](https://www.deeplearningbook.org/), chương 14 Autoencoders và chương 20 Deep Generative Models.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Hình 1: toàn bộ số đo.** Một autoencoder thường và một VAE, đều có mã 2 chiều, được huấn luyện trên cùng 1,797 ảnh chữ số (8×8 pixel).

(a) Các mã của autoencoder, tô màu theo chữ số: những vùng có hình dạng và kích thước không đều, xen giữa là các khoảng trống, và vị trí của chúng không liên quan gì đến gốc tọa độ.

(b) Các mã của VAE (các giá trị trung bình μ do encoder trả về) lấp đầy vùng mà phân phối Gauss chuẩn N(0, I) dồn khối lượng xác suất; hai vòng tròn nét đứt ứng với 1 và 2 độ lệch chuẩn.

(c) Cùng 24 mã ngẫu nhiên lấy từ N(0, I), do mỗi mô hình giải mã. Autoencoder chỉ trả về vài chữ số có mã tình cờ nằm gần gốc tọa độ, cùng một số hình không ra chữ số; VAE trả về nhiều chữ số khác nhau. Khung dày đánh dấu những ảnh cách xa mọi ảnh huấn luyện: xa hơn so với 99% số ảnh tái tạo của chính mô hình đó. Tính trung bình trên bốn lần huấn luyện, 29% số mẫu của autoencoder nằm xa như vậy, so với 5% của VAE.

</div>
