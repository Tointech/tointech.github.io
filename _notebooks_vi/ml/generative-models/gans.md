---
title: Generative Adversarial Networks
subtitle: "Mạng đối nghịch tạo sinh"
updated: 2027-01-01
order: 2
tags: [generative-models, deep-learning]
aliases: [GAN]
---

> **Vì sao quan trọng?** GAN học cách sinh dữ liệu mà không cần viết ra hàm likelihood: một generator cố đánh lừa một discriminator, còn discriminator cố không bị lừa. Trò chơi hai người này đã tạo ra những khuôn mặt nhân tạo giống ảnh chụp thật đầu tiên, và adversarial loss (loss đối kháng) đến nay vẫn được dùng để làm nét ảnh trong các autoencoder cho ảnh, mô hình super-resolution (siêu phân giải) và các mô hình sinh nhanh chỉ cần vài bước. Những khó khăn khi huấn luyện GAN cũng là bài học giải thích vì sao lĩnh vực này chuyển sang [[Diffusion Models]].

**Cần biết trước:** [[Neural Networks]] · [[Logistic Regression]] · [[Cross-Entropy and KL Divergence]] · [[Autoencoders and VAEs]]<br>**Đọc tiếp:** [[Diffusion Models]]
{: .nb-path}

## Kẻ làm giả và thám tử {#a-forger-and-a-detective}

Một [[VAE]] sinh ra ảnh nhòe vì tín hiệu huấn luyện của nó là likelihood tính theo từng điểm ảnh: khi có nhiều ảnh sắc nét cùng hợp lý, trung bình của chúng lại được điểm cao nhất. Vậy nếu tín hiệu huấn luyện không đến từ một công thức cố định mà từ một *bộ chấm điểm được học* (learned critic), chuyên đánh giá xem một bức ảnh trông có thật hay không, thì sao? Đó là ý tưởng của **Generative Adversarial Network** (GAN, Goodfellow và cộng sự, 2014).

Hai mạng nơ-ron đấu với nhau:

- **Generator** $$G_\theta$$ ánh xạ một vector nhiễu $$z \sim p(z) = \mathcal{N}(0, I)$$ thành một mẫu $$G_\theta(z)$$, chẳng hạn một bức ảnh. Các mẫu của nó tạo thành một phân phối $$p_g$$: ta lấy mẫu được từ phân phối này nhưng không bao giờ tính mật độ của nó.
- **Discriminator** $$D_\psi$$ ánh xạ một mẫu $$x$$ thành một số $$D_\psi(x) \in (0, 1)$$, là ước lượng của nó về xác suất $$x$$ là dữ liệu thật. Đây là một bộ phân loại nhị phân: một mạng nơ-ron kết thúc bằng hàm [[Sigmoid|sigmoid]], y hệt [[Logistic Regression]] trên các đặc trưng được học.

Discriminator được huấn luyện để phân biệt dữ liệu thật với mẫu sinh ra; generator được huấn luyện để làm discriminator đoán sai. Giống như kẻ làm giả và thám tử cùng giúp nhau giỏi lên, người ta hy vọng trò chơi kết thúc khi đồ giả không còn phân biệt được với đồ thật.

## Mục tiêu minimax {#the-minimax-objective}

Gán nhãn 1 cho dữ liệu thật và 0 cho dữ liệu sinh ra. Loss tự nhiên của discriminator là [[Cross-Entropy|cross-entropy]] nhị phân; viết thành một đại lượng cần *cực đại hóa*, giá trị của nó là

$$
V(D, G) = \mathbb{E}_{x \sim p_{\text{data}}} \big[ \log D(x) \big] + \mathbb{E}_{z \sim p(z)} \big[ \log \big(1 - D(G(z))\big) \big] .
$$

Số hạng đầu thưởng cho $$D(x) \to 1$$ trên dữ liệu thật, số hạng thứ hai thưởng cho $$D(G(z)) \to 0$$ trên đồ giả. Generator chỉ xuất hiện trong số hạng thứ hai và muốn nó *nhỏ* nhất có thể. Trò chơi GAN là

$$
\min_G \, \max_D \; V(D, G) .
$$

Trong thực tế, hai mạng được huấn luyện bằng các bước gradient xen kẽ trên mini-batch: một (hoặc vài) bước tăng theo gradient cho $$\psi$$ với các mẫu thật và giả, rồi một bước giảm cho $$\theta$$, với backpropagation đi qua $$D$$ vào $$G$$. Generator không bao giờ nhìn thấy một ảnh thật nào; mọi thứ nó học được về dữ liệu đều đến qua gradient của discriminator $$\nabla_x D(x)$$, cho biết phải sửa một mẫu thế nào để nó trông thật hơn.

## Trò chơi này tối ưu cái gì {#what-the-game-optimizes}

Để thấy trò chơi đạt được gì, ta giải chính xác bài toán cực đại hóa bên trong, với $$G$$ cố định và một discriminator có thể là bất kỳ hàm nào.

### Discriminator tối ưu {#the-optimal-discriminator}

Hãy bắt đầu với một chỗ $$x$$ và đếm. Giả sử cứ 4 mẫu rơi gần $$x$$ thì 3 mẫu là thật và 1 mẫu là giả. Điều tốt nhất discriminator làm được ở đó là nói "thật với xác suất $$3/4$$". Nói chung, câu trả lời tốt nhất của nó là tỉ lệ mẫu thật tại chỗ đó. Phép tính dưới đây xác nhận điều này.

Viết cả hai kỳ vọng thành tích phân theo $$x$$ (kỳ vọng thứ hai lấy theo phân phối của generator $$p_g$$):

$$
V(D, G) = \int \Big( p_{\text{data}}(x) \log D(x) + p_g(x) \log\big(1 - D(x)\big) \Big) \, dx .
$$

$$D$$ có thể được chọn riêng tại từng điểm $$x$$, nên ta có thể làm cho biểu thức dưới dấu tích phân lớn nhất tại từng điểm một. Với $$a = p_{\text{data}}(x)$$, $$b = p_g(x)$$ và $$y = D(x)$$, hàm $$a \log y + b \log(1 - y)$$ có đạo hàm

$$
\frac{a}{y} - \frac{b}{1 - y} = 0 \quad \Longrightarrow \quad a(1 - y) = b y \quad \Longrightarrow \quad y = \frac{a}{a + b} .
$$

Vậy discriminator tối ưu là

$$
D^*(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)} .
$$

Đó là xác suất $$x$$ đến từ dữ liệu, nếu mẫu thật và mẫu giả xuất hiện nhiều như nhau. Ở chỗ mật độ dữ liệu là 0.3 và mật độ mô hình là 0.1 thì $$D^* = 0.3 / 0.4 = 0.75$$. Ở chỗ hai mật độ bằng nhau thì $$D^* = 1/2$$: discriminator không phân biệt được.

### Generator cực tiểu hóa một độ phân kỳ Jensen–Shannon {#the-generator-minimizes-a-jensenshannon-divergence}

Giờ thay $$D^*$$ trở lại vào $$V$$. Phần còn lại đo xem hai phân phối cách nhau bao xa. Thước đo này là **độ phân kỳ Jensen–Shannon (Jensen–Shannon divergence, JSD)**, họ hàng của [[KL Divergence]], và được dựng qua hai bước:

1. Trộn hai phân phối theo tỉ lệ nửa nửa: $$m = \tfrac12(p + q)$$.
2. Lấy trung bình các độ phân kỳ KL từ mỗi phân phối tới hỗn hợp đó:

$$
\mathrm{JSD}(p \,\Vert\, q) = \tfrac12 \mathrm{KL}(p \,\Vert\, m) + \tfrac12 \mathrm{KL}(q \,\Vert\, m) .
$$

Nó đối xứng, nằm giữa 0 và $$\log 2$$, và chỉ bằng 0 khi $$p = q$$. Dùng nó, giá trị mà generator cực tiểu hóa là

$$
V(D^*, G) = 2 \, \mathrm{JSD}(p_{\text{data}} \,\Vert\, p_g) - \log 4 .
$$

Hãy kiểm tra hai trường hợp ở hai đầu. Nếu hai phân phối bằng nhau, JSD bằng 0 và $$V = -\log 4 \approx -1.39$$, giá trị thấp nhất có thể. Nếu chúng hoàn toàn không chồng lên nhau, JSD bằng $$\log 2$$ và $$V = 0$$: discriminator không bao giờ sai.

<details class="nb-more" markdown="1">
<summary markdown="span">Phép thay, từng dòng một</summary>

Gọi $$m = \tfrac12 (p_{\text{data}} + p_g)$$ là hỗn hợp của hai phân phối, sao cho $$p_{\text{data}} + p_g = 2m$$:

$$
V(D^*, G) = \mathbb{E}_{p_{\text{data}}} \left[ \log \frac{p_{\text{data}}}{2m} \right] + \mathbb{E}_{p_g} \left[ \log \frac{p_g}{2m} \right]
$$

$$
= \mathbb{E}_{p_{\text{data}}} \left[ \log \frac{p_{\text{data}}}{m} \right] + \mathbb{E}_{p_g} \left[ \log \frac{p_g}{m} \right] - 2 \log 2
$$

$$
= \mathrm{KL}(p_{\text{data}} \,\Vert\, m) + \mathrm{KL}(p_g \,\Vert\, m) - \log 4
$$

$$
= 2 \, \mathrm{JSD}(p_{\text{data}} \,\Vert\, p_g) - \log 4 .
$$

</details>

Vậy *nếu* discriminator được huấn luyện tới tối ưu ở mọi bước, generator sẽ cực tiểu hóa JSD tới dữ liệu. Điểm tối ưu toàn cục duy nhất là $$p_g = p_{\text{data}}$$, khi đó $$D^* = 1/2$$ ở mọi nơi và $$V = -\log 4$$. Hình 1 minh họa điều này trong một chiều.

<figure class="nb-fig">
<svg viewBox="0 0 600 230" width="600" role="img" aria-label="Hai ô: ở đầu quá trình huấn luyện, mật độ sinh ra còn xa mật độ dữ liệu và discriminator tối ưu gần 0 hoặc 1; ở cuối quá trình huấn luyện, hai mật độ gần khớp nhau và discriminator gần bằng một nửa">
<text class="tb tc" x="144.0" y="22">đầu quá trình huấn luyện</text>
<line class="ax" x1="24" y1="190" x2="264" y2="190"/>
<line class="grid dash" x1="24" y1="115.0" x2="264" y2="115.0"/>
<line class="grid" x1="24" y1="40" x2="264" y2="40"/>
<text class="ts" x="268" y="44">D = 1</text><text class="ts" x="268" y="119.0">D = ½</text>
<path class="c1 thick" d="M24,190.0 L28,190.0 L33,190.0 L37,190.0 L41,190.0 L45,190.0 L50,190.0 L54,190.0 L58,190.0 L63,190.0 L67,190.0 L71,190.0 L75,190.0 L80,190.0 L84,190.0 L88,190.0 L93,190.0 L97,190.0 L101,190.0 L105,189.9 L110,189.8 L114,189.5 L118,188.9 L123,187.8 L127,185.7 L131,182.2 L135,176.6 L140,168.3 L144,156.8 L148,142.1 L153,124.5 L157,105.5 L161,87.0 L165,71.3 L170,60.7 L174,57.0 L178,60.7 L183,71.3 L187,87.0 L191,105.5 L195,124.5 L200,142.1 L204,156.8 L208,168.3 L213,176.6 L217,182.2 L221,185.7 L225,187.8 L230,188.9 L234,189.5 L238,189.8 L243,189.9 L247,190.0 L251,190.0 L255,190.0 L260,190.0 L264,190.0"/>
<path class="c2 thick" d="M24,189.2 L28,188.7 L33,187.8 L37,186.5 L41,184.5 L45,181.7 L50,177.9 L54,172.8 L58,166.3 L63,158.5 L67,149.3 L71,139.1 L75,128.4 L80,117.8 L84,108.0 L88,99.7 L93,93.8 L97,90.7 L101,90.7 L105,93.8 L110,99.7 L114,108.0 L118,117.8 L123,128.4 L127,139.1 L131,149.3 L135,158.5 L140,166.3 L144,172.8 L148,177.9 L153,181.7 L157,184.5 L161,186.5 L165,187.8 L170,188.7 L174,189.2 L178,189.6 L183,189.8 L187,189.9 L191,189.9 L195,190.0 L200,190.0 L204,190.0 L208,190.0 L213,190.0 L217,190.0 L221,190.0 L225,190.0 L230,190.0 L234,190.0 L238,190.0 L243,190.0 L247,190.0 L251,190.0 L255,190.0 L260,190.0 L264,190.0"/>
<path class="c3 dash" d="M24,190.0 L28,190.0 L33,190.0 L37,190.0 L41,190.0 L45,190.0 L50,190.0 L54,190.0 L58,190.0 L63,190.0 L67,190.0 L71,190.0 L75,190.0 L80,190.0 L84,190.0 L88,190.0 L93,190.0 L97,190.0 L101,189.9 L105,189.9 L110,189.6 L114,189.1 L118,187.7 L123,184.7 L127,178.3 L131,165.8 L135,145.3 L140,118.3 L144,91.2 L148,70.3 L153,56.8 L157,49.1 L161,44.9 L165,42.7 L170,41.5 L174,40.8 L178,40.5 L183,40.3 L187,40.2 L191,40.1 L195,40.1 L200,40.0 L204,40.0 L208,40.0 L213,40.0 L217,40.0 L221,40.0 L225,40.0 L230,40.0 L234,40.0 L238,40.0 L243,40.0 L247,40.0 L251,40.0 L255,40.0 L260,40.0 L264,40.0"/>
<text class="tb tc" x="430.0" y="22">cuối quá trình huấn luyện</text>
<line class="ax" x1="310" y1="190" x2="550" y2="190"/>
<line class="grid dash" x1="310" y1="115.0" x2="550" y2="115.0"/>
<line class="grid" x1="310" y1="40" x2="550" y2="40"/>
<text class="ts" x="554" y="44">D = 1</text><text class="ts" x="554" y="119.0">D = ½</text>
<path class="c1 thick" d="M310,190.0 L314,190.0 L319,190.0 L323,190.0 L327,190.0 L331,190.0 L336,190.0 L340,190.0 L344,190.0 L349,190.0 L353,190.0 L357,190.0 L361,190.0 L366,190.0 L370,190.0 L374,190.0 L379,190.0 L383,190.0 L387,190.0 L391,189.9 L396,189.8 L400,189.5 L404,188.9 L409,187.8 L413,185.7 L417,182.2 L421,176.6 L426,168.3 L430,156.8 L434,142.1 L439,124.5 L443,105.5 L447,87.0 L451,71.3 L456,60.7 L460,57.0 L464,60.7 L469,71.3 L473,87.0 L477,105.5 L481,124.5 L486,142.1 L490,156.8 L494,168.3 L499,176.6 L503,182.2 L507,185.7 L511,187.8 L516,188.9 L520,189.5 L524,189.8 L529,189.9 L533,190.0 L537,190.0 L541,190.0 L546,190.0 L550,190.0"/>
<path class="c2 thick" d="M310,190.0 L314,190.0 L319,190.0 L323,190.0 L327,190.0 L331,190.0 L336,190.0 L340,190.0 L344,190.0 L349,190.0 L353,190.0 L357,190.0 L361,190.0 L366,190.0 L370,190.0 L374,190.0 L379,190.0 L383,190.0 L387,189.9 L391,189.9 L396,189.7 L400,189.3 L404,188.6 L409,187.2 L413,184.7 L417,180.5 L421,174.1 L426,164.7 L430,152.0 L434,136.2 L439,118.0 L443,98.8 L447,81.0 L451,66.9 L456,58.6 L460,57.5 L464,63.7 L469,76.3 L473,93.3 L477,112.2 L481,130.9 L486,147.6 L490,161.2 L494,171.6 L499,178.8 L503,183.6 L507,186.5 L511,188.2 L516,189.1 L520,189.6 L524,189.8 L529,189.9 L533,190.0 L537,190.0 L541,190.0 L546,190.0 L550,190.0"/>
<path class="c3 dash" d="M310,139.9 L314,139.3 L319,138.6 L323,137.9 L327,137.2 L331,136.6 L336,135.9 L340,135.2 L344,134.5 L349,133.8 L353,133.1 L357,132.4 L361,131.7 L366,131.0 L370,130.3 L374,129.6 L379,128.8 L383,128.1 L387,127.4 L391,126.7 L396,126.0 L400,125.2 L404,124.5 L409,123.8 L413,123.0 L417,122.3 L421,121.5 L426,120.8 L430,120.1 L434,119.3 L439,118.6 L443,117.8 L447,117.1 L451,116.4 L456,115.6 L460,114.9 L464,114.1 L469,113.4 L473,112.6 L477,111.9 L481,111.2 L486,110.4 L490,109.7 L494,108.9 L499,108.2 L503,107.5 L507,106.7 L511,106.0 L516,105.3 L520,104.5 L524,103.8 L529,103.1 L533,102.3 L537,101.6 L541,100.9 L546,100.2 L550,99.5"/>
<line class="c1 thick" x1="120" y1="216" x2="145" y2="216"/><text class="ts" x="150" y="220">dữ liệu p_data</text>
<line class="c2 thick" x1="250" y1="216" x2="275" y2="216"/><text class="ts" x="280" y="220">generator p_g</text>
<line class="c3 dash" x1="390" y1="216" x2="415" y2="216"/><text class="ts" x="420" y="220">D*(x) tối ưu</text>
</svg>
<figcaption>Hình 1. Một ví dụ 1 chiều đơn giản. Dữ liệu N(1, 0.6²) màu xanh dương, generator màu cam, và discriminator tối ưu D* = p_data / (p_data + p_g) là đường nét đứt màu xanh lá (thang từ 0 đến 1 ở bên phải). Lúc đầu, D* gần 0 ở vùng đồ giả và gần 1 ở vùng dữ liệu: rất dễ phân biệt. Khi generator đã gần khớp dữ liệu, D* xấp xỉ ½ ở những chỗ có mẫu; nó chỉ bằng đúng ½ ở mọi nơi khi p_g = p_data.</figcaption>
</figure>

Hãy so sánh với ước lượng hợp lý cực đại (maximum likelihood), vốn cực tiểu hóa $$\mathrm{KL}(p_{\text{data}} \,\Vert\, p_g)$$ ([[Cross-Entropy and KL Divergence]]). Hai cách này phạt những lỗi khác nhau:

- **Bỏ sót dữ liệu.** KL này phạt rất nặng một mô hình đặt ít khối lượng xác suất ở nơi có dữ liệu. Vì vậy các mô hình likelihood rải khối lượng rộng ra để phủ mọi thứ, kể cả những ảnh nhòe nằm lưng chừng.
- **Bịa ra dữ liệu.** Các độ phân kỳ như JSD còn phạt cả việc đặt khối lượng ở nơi *không có* dữ liệu. Điều này ưu tiên những mẫu sắc nét, chân thực, nhưng lại có nguy cơ bỏ sót một phần dữ liệu (xem bên dưới).

Điều này cùng lắm chỉ giải thích được một phần những gì ta thấy. GAN được huấn luyện để xấp xỉ KL của maximum likelihood vẫn cho mẫu sắc nét và vẫn bỏ sót cả những nhóm dữ liệu, gọi là mode ([Goodfellow, 2016](https://arxiv.org/abs/1701.00160)). Điều đó cho thấy nguyên nhân làm mất mode là quy trình huấn luyện; còn vì sao mẫu lại sắc nét thì chưa thật rõ.

## Loss non-saturating cho generator {#the-non-saturating-generator-loss}

Lý thuyết nói generator nên cực tiểu hóa $$\mathbb{E}_z \log(1 - D(G(z)))$$. Trong thực tế cách này thất bại ở đầu quá trình huấn luyện, và lý do nằm ở một đạo hàm.

Viết đầu ra của discriminator trên một mẫu giả là $$D = \sigma(a)$$, trong đó $$a$$ là logit. Lúc đầu, đồ giả lộ rõ là giả, nên $$a$$ rất âm và $$D \approx 0$$. Lấy đạo hàm của cả hai ứng viên loss cho generator theo $$a$$:

$$
\frac{d}{da} \log\big(1 - \sigma(a)\big) = -\sigma(a) = -D ,
$$

$$
\frac{d}{da} \Big( -\log \sigma(a) \Big) = -\big(1 - \sigma(a)\big) = -(1 - D) .
$$

Với $$D = 0.01$$, loss ban đầu (minimax) cho gradient có độ lớn $$0.01$$: loss gần như phẳng, tức là **bão hòa (saturated)**, đúng vào lúc generator tệ nhất và cần tín hiệu nhất. Loss thay thế, loss **non-saturating** $$-\log D(G(z))$$ ("cực đại hóa xác suất đồ giả bị coi là thật"), cho $$0.99$$, mạnh hơn khoảng 99 lần. Cả hai loss đều đẩy theo cùng một hướng và có cùng điểm cân bằng, nên GAN trong thực tế huấn luyện generator với

$$
L_G = -\mathbb{E}_{z} \big[ \log D(G(z)) \big] .
$$

Đây cũng chính là phép triệt tiêu đã gặp trong [[Logistic Regression]]: log của hàm sigmoid có gradient không biến mất khi dự đoán sai một cách tự tin.

## Vì sao GAN khó huấn luyện {#why-gans-are-hard-to-train}

Phần chứng minh ở trên giả sử discriminator tối ưu và generator di chuyển trong không gian của mọi phân phối. Huấn luyện thật thì xen kẽ những bước nhỏ trên hai mạng hữu hạn, và gặp phải ba vấn đề.

**Support (giá) rời nhau.** Support của một phân phối là tập những điểm mà nó có thể sinh ra. Ảnh tự nhiên chỉ chiếm một tập mỏng, ít chiều trong không gian điểm ảnh, và đầu ra của generator cũng vậy (chúng là một vector nhiễu $$k$$ chiều được đẩy qua một mạng nơ-ron). Hai tập như thế thường gần như không chồng lên nhau.

Để thấy vì sao đây là một vấn đề, hãy thu mỗi tập lại thành một điểm trên một đường thẳng. Mọi dữ liệu thật nằm ở 0, còn mọi mẫu giả nằm ở 10. Discriminator tách chúng hoàn hảo, và JSD đạt giá trị cực đại $$\log 2$$. Giờ dời các mẫu giả tới 1, gần dữ liệu hơn nhiều. Chúng vẫn không chồng lên nhau, nên JSD vẫn là $$\log 2$$. Generator đã tiến bộ rất nhiều, nhưng loss không đổi, nên gradient của nó chẳng cho biết phải đi hướng nào.

Ảnh thật cũng gần như vậy: khi ít chồng lên nhau, JSD cứ nằm sát giá trị cực đại dù hai tập gần nhau đến đâu. Trong thực tế, phải ngăn không cho discriminator thắng quá dễ dàng.

<figure class="nb-fig">
<img src="/assets/img/notebook/gans-vanishing-gradients.png" alt="Đồ thị đường, thang log từ 10 mũ trừ 8 đến 10, biểu diễn gradient của loss generator theo số vòng lặp huấn luyện discriminator từ 0 đến 4000, cho các generator đã huấn luyện 1, 10 và 25 epoch. Cả ba đường đều bắt đầu gần đỉnh và giảm đi nhiều bậc độ lớn; đường 25 epoch giảm nhanh nhất và kết thúc thấp nhất." width="420" loading="lazy">
<figcaption>Hình 2. Gradient biến mất, đo thực tế. Một DCGAN được huấn luyện 1, 10 hoặc 25 epoch; sau đó generator được đóng băng và một discriminator được huấn luyện để đấu với nó, trong khi độ lớn gradient của generator theo loss minimax ban đầu được ghi lại (lưu ý thang log). Khi discriminator giỏi lên, gradient giảm đi vài bậc độ lớn: một discriminator thắng quá dễ khiến generator gần như không còn tín hiệu nào. Với loss non-saturating, cùng bài báo này thấy vấn đề ngược lại: gradient lớn dần và nhiễu hơn.
<span class="nb-credit">Nguồn: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 15.7, phỏng theo Arjovsky và Bottou (2017), <a href="https://arxiv.org/abs/1701.04862">Towards Principled Methods for Training Generative Adversarial Networks</a>; CC BY-NC-ND 4.0.</span></figcaption>
</figure>

**Mode collapse (sụp đổ mode).** Generator được thưởng khi tạo ra mẫu đánh lừa được discriminator *hiện tại*, chứ không phải khi phủ hết dữ liệu. Nó có thể tìm ra vài đầu ra hiệu quả rồi chỉ sinh đúng những thứ đó: một khuôn mặt, một chữ số, một kiểu vân. Discriminator sau đó học cách loại bỏ chúng, generator nhảy sang một mode khác, và hai bên có thể đuổi nhau vòng quanh thay vì hội tụ. Trong phần lớn các trường hợp thực tế, collapse chỉ xảy ra một phần: độ đa dạng giảm đi, chứ không đến mức chỉ còn đúng một đầu ra.

<figure class="nb-fig">
<img src="/assets/img/notebook/gans-mode-collapse.jpg" alt="Hai hàng, mỗi hàng tám ảnh nhỏ, mờ, do mô hình sinh ra, chụp các căn phòng trong nhà. Vài ảnh gần như là bản sao của cùng một cảnh màu nhạt có một khối màu vàng ở bên phải và các dải màu ở phía dưới." width="640" loading="lazy">
<figcaption>Hình 3. Mode collapse trong thực tế: các mẫu từ một GAN có generator gồm các lớp kết nối đầy đủ, huấn luyện trên ảnh phòng ngủ của LSUN. Chất lượng thấp, và vài mẫu gần như là bản sao của cùng một cảnh (màu nhạt, có một khối vàng), nên generator chỉ phủ được vài mode của dữ liệu.
<span class="nb-credit">Nguồn: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 15.5, phỏng theo Arjovsky, Chintala và Bottou (2017), <a href="https://arxiv.org/abs/1701.07875">Wasserstein GAN</a>; CC BY-NC-ND 4.0.</span></figcaption>
</figure>

**Không đảm bảo hội tụ và không có likelihood.** Gradient descent trên một trò chơi minimax không đảm bảo hội tụ; nó có thể dao động. Ví dụ đơn giản: với $$\min_x \max_y \, xy$$, các bước gradient đồng thời xoắn ốc ra xa khỏi điểm cân bằng tại $$(0, 0)$$. Và vì mô hình không có likelihood, giá trị loss hầu như không nói lên chất lượng mẫu; GAN được đánh giá bằng các thước đo dựa trên mẫu như Fréchet Inception Distance (FID), vốn so sánh các thống kê của đặc trưng trích từ ảnh thật và ảnh sinh ra.

**Cách tính FID.** Đưa ảnh thật và ảnh sinh ra qua một mạng Inception cố định rồi khớp một phân phối Gauss cho mỗi tập đặc trưng, với kỳ vọng $$\mu_r, \mu_g$$ và ma trận hiệp phương sai $$\Sigma_r, \Sigma_g$$. FID (Heusel và cộng sự, 2017) là bình phương khoảng cách Fréchet (Wasserstein-2) giữa hai phân phối Gauss này:

$$
\mathrm{FID} = \lVert \mu_r - \mu_g \rVert^2 + \mathrm{Tr}\big( \Sigma_r + \Sigma_g - 2 \, (\Sigma_r \Sigma_g)^{1/2} \big) .
$$

Càng thấp càng tốt. Khi chỉ có một đặc trưng, nó bằng $$(\mu_r - \mu_g)^2 + (\sigma_r - \sigma_g)^2$$: một generator có kỳ vọng đúng nhưng độ trải chỉ bằng một nửa, $$\sigma_g = 1$$ so với $$\sigma_r = 2$$, vẫn có FID bằng 1, nên mất đa dạng cũng bị phạt, chứ không chỉ ảnh xấu. Ước lượng này bị chệch với mọi số ảnh hữu hạn, và chệch nhiều nhất khi có ít ảnh, nên chỉ so sánh các FID tính trên cùng số ảnh (thường là 50,000). Ngay cả khi đó, chênh lệch nhỏ vẫn có thể chỉ là độ chệch, vì độ lớn của nó phụ thuộc vào mô hình ([Chong và Forsyth, 2020](https://arxiv.org/abs/1911.07023)).

## Những cải tiến giúp GAN hoạt động {#fixes-that-made-gans-work}

- **Wasserstein GAN.** Thay JSD bằng khoảng cách Wasserstein (earth mover's distance, Hình 4), đo xem phải dời khối lượng đi bao xa để biến $$p_g$$ thành $$p_{\text{data}}$$. Trong ví dụ ở trên, với dữ liệu ở 0, khoảng cách này là 10 khi mẫu giả nằm ở 10 và là 1 khi chúng nằm ở 1. Vậy nó giảm dần một cách trơn tru khi mẫu giả tiến lại gần dữ liệu, kể cả khi không chồng lên nhau, và cho gradient hữu ích ở những chỗ JSD phẳng lì.
- **Critic.** Để tính khoảng cách này, một *critic* cho mỗi mẫu một điểm số: số nào cũng được, không có sigmoid. Khoảng cách chính là độ chênh lớn nhất có thể giữa điểm trung bình của mẫu thật và điểm trung bình của mẫu giả. Nếu không có giới hạn, critic có thể làm độ chênh lớn tùy ý bằng cách nhân mọi điểm số lên. Vì vậy nó phải 1-Lipschitz: khi đầu vào dịch đi một khoảng, điểm số chỉ được thay đổi nhiều nhất bằng khoảng đó. Phiên bản đầu đảm bảo điều này bằng cách cắt (clip) trọng số, phiên bản sau dùng một số hạng phạt trên chuẩn gradient của critic.
- **Spectral normalization** (chuẩn hóa phổ). Chia mỗi ma trận trọng số của discriminator cho giá trị kỳ dị lớn nhất của nó (ước lượng rẻ bằng power iteration, tức phương pháp lặp lũy thừa). Khi đó mỗi lớp tuyến tính có hằng số Lipschitz bằng 1, và với các hàm kích hoạt 1-Lipschitz như ReLU thì cả discriminator cũng vậy, giúp gradient của nó luôn được kiểm soát tốt.
- **Kiến trúc và conditioning.** GAN tích chập (DCGAN, Hình 5) đặt ra những lựa chọn kiến trúc mặc định ổn định; StyleGAN đưa latent vào ở mọi độ phân giải của generator và tạo ra những khuôn mặt giống ảnh thật đã làm GAN nổi tiếng. Conditional GAN (GAN có điều kiện) đưa thêm một nhãn hoặc một ảnh đầu vào cho cả hai mạng (chuyển ảnh sang ảnh, super-resolution).

<figure class="nb-fig">
<img src="/assets/img/notebook/gans-wasserstein-distance.png" alt="Bốn ô. (a) Một biểu đồ tần suất Pr(x = i) trên mười cột. (b) Một biểu đồ tần suất thứ hai q(x = j). (c) Một ma trận kế hoạch vận chuyển P cỡ 10 nhân 10 vẽ giữa hai biểu đồ, phần lớn khối lượng nằm gần đường chéo và một ô được tô nổi tại i = 5, j = 4. (d) Một ma trận khoảng cách |i − j| cỡ 10 nhân 10, tối trên đường chéo và sáng ở các góc, kèm công thức: khoảng cách Wasserstein bằng tổng của P nhân |i − j|." width="640" loading="lazy">
<figcaption>Hình 4. Khoảng cách earth mover giữa hai phân phối rời rạc (a, b). Một kế hoạch vận chuyển P (c) cho biết bao nhiêu khối lượng được chuyển từ cột i sang cột j; tổng theo hàng của nó bằng biểu đồ thứ nhất, tổng theo cột bằng biểu đồ thứ hai. Mỗi lần chuyển tốn chi phí bằng khối lượng nhân khoảng cách |i − j| (d), và khoảng cách Wasserstein là chi phí của kế hoạch rẻ nhất. Khác với JSD, nó tiếp tục tăng đều khi hai phân phối bị kéo ra xa nhau, kể cả khi chúng đã không còn chồng lên nhau.
<span class="nb-credit">Nguồn: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 15.8. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

<figure class="nb-fig">
<img src="/assets/img/notebook/gans-dcgan-generator.png" alt="Sơ đồ generator của DCGAN. Một vector z 100 chiều được chiếu và định hình lại thành một khối 4 nhân 4 nhân 1024; bốn tầng tích chập ghi CONV 1 đến CONV 4, mỗi tầng có kernel 5 nhân 5 và bước nhảy 2, lần lượt nâng nó lên 8 nhân 8 nhân 512, 16 nhân 16 nhân 256, 32 nhân 32 nhân 128 và cuối cùng là một ảnh G(z) 64 nhân 64 nhân 3." width="640" loading="lazy">
<figcaption>Hình 5. Generator của DCGAN cho ảnh 64×64. Một vector nhiễu z 100 chiều được chiếu và định hình lại thành một tensor 4×4×1024; bốn lớp tích chập chuyển vị (transposed convolution) với kernel 5×5 và bước nhảy (stride) 2, mỗi lớp nhân đôi độ phân giải, còn số kênh lần lượt là 1024, 512, 256, 128 và cuối cùng là 3, tức ba kênh màu của ảnh 64×64 G(z). Không có pooling và không có lớp ẩn kết nối đầy đủ; generator dùng BatchNorm và ReLU, với tanh ở đầu ra.
<span class="nb-credit">Nguồn: Radford, Metz và Chintala (2015), <a href="https://arxiv.org/abs/1511.06434">Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks</a>, Fig. 1.</span></figcaption>
</figure>

## Huấn luyện đối kháng ngày nay nằm ở đâu {#where-adversarial-training-lives-today}

Với bài toán sinh ảnh tổng quát, [[Diffusion Models]] phần lớn đã thay thế GAN: chúng huấn luyện bằng một loss hồi quy ổn định, phủ phân phối dữ liệu tốt hơn và mở rộng quy mô dễ dự đoán hơn. Ý tưởng đối kháng vẫn tồn tại như một thành phần trong các hệ khác. Các autoencoder của latent diffusion được huấn luyện với adversarial loss để ảnh giải mã ra được sắc nét ([[Autoencoders and VAEs]]); các mô hình super-resolution và vocoder âm thanh dùng discriminator vì cùng lý do đó; và một số phương pháp distill một diffusion model nhiều bước thành một generator chỉ cần một hoặc vài bước, nhờ adversarial loss. Bài học rút ra cũng vẫn đúng: một critic được học có thể mang lại tín hiệu huấn luyện mà một hàm likelihood cố định không làm được.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tại một điểm $$x$$, mật độ dữ liệu là 0.2 còn mật độ của generator là 0.6. Discriminator tối ưu cho ra bao nhiêu ở đó, và nếu hai mật độ bằng nhau thì nó cho ra bao nhiêu?</summary>

$$D^*(x) = 0.2/(0.2 + 0.6) = 0.25$$: điểm này nhiều khả năng là đồ giả hơn. Khi hai mật độ bằng nhau, $$D^* = 1/2$$, và discriminator không phân biệt được thật hay giả.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Đầu quá trình huấn luyện, discriminator cho một mẫu giả $$D(G(z)) = 0.02$$. Gradient theo logit lớn bao nhiêu với loss minimax $$\log(1 - D)$$, và với loss non-saturating $$-\log D$$?</summary>

Minimax: độ lớn $$D = 0.02$$. Non-saturating: độ lớn $$1 - D = 0.98$$, mạnh hơn 49 lần. Cả hai đẩy cùng một hướng, nhưng chỉ loss thứ hai cho generator một tín hiệu dùng được đúng lúc nó tệ nhất (xem [Loss non-saturating cho generator](#the-non-saturating-generator-loss)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Loss của generator trong GAN của bạn giảm đều suốt nhiều giờ. Có thể kết luận là mẫu sinh ra đang tốt lên không?</summary>

Không. Loss chỉ đo generator lừa được discriminator hiện tại đến đâu, mà bản thân discriminator cũng đang thay đổi, và GAN không có likelihood nào để báo cáo. Hãy nhìn vào các mẫu và dùng một thước đo dựa trên mẫu như FID.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một GAN huấn luyện trên chữ số viết tay sinh ra những chữ 1 và 7 sắc nét, giống thật, nhưng không bao giờ sinh ra chữ số nào khác. Chuyện gì đang xảy ra, và vì sao loss huấn luyện không ngăn được điều đó?</summary>

Đó là mode collapse. Generator được thưởng khi mẫu của nó lừa được discriminator hiện tại, chứ không phải khi nó phủ hết dữ liệu, nên chỉ cần vài đầu ra thuyết phục là đủ. Khi discriminator học được cách loại chúng, generator có thể nhảy sang mode khác thay vì trải đều ra mọi mode.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao một discriminator gần như hoàn hảo lại có thể làm việc huấn luyện generator bị đình trệ?</summary>

Ảnh thật và ảnh sinh ra nằm trên những tập mỏng gần như không chồng lên nhau, nên một discriminator mạnh tách chúng ra gần như hoàn toàn. Khi đó độ phân kỳ Jensen–Shannon nằm ở giá trị lớn nhất $$\log 2$$ dù hai tập gần nhau đến đâu, và gradient của loss minimax đến được generator trở nên rất nhỏ. Loss Wasserstein và spectral normalization giữ cho tín hiệu còn dùng được (xem [Vì sao GAN khó huấn luyện](#why-gans-are-hard-to-train)).

</details>

## Tìm hiểu thêm {#learn-more}

- [CS236 Deep Generative Models notes](https://deepgenerativemodels.github.io/): ghi chép về generative adversarial network.
- [Lilian Weng, "From GAN to WGAN"](https://lilianweng.github.io/posts/2017-08-20-gan/): góc nhìn độ phân kỳ JS, các vấn đề khi huấn luyện và cách khắc phục bằng Wasserstein.
- [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/): chương về GAN, với các hình minh họa rõ ràng.
