---
title: Generative Adversarial Networks
subtitle: "Mạng đối nghịch tạo sinh"
updated: 2027-01-02
order: 2
tags: [generative-models, deep-learning]
aliases: [GAN]
---

> **Vì sao quan trọng?** Generative adversarial network (GAN) học cách sinh dữ liệu bằng hai mạng. Generator tạo ra các mẫu, còn discriminator cố phân biệt chúng với dữ liệu thật. Generator không bao giờ tính một điểm dữ liệu có xác suất bao nhiêu (likelihood). Nó chỉ học cách đánh lừa discriminator. GAN là những mạng đầu tiên sinh ra được khuôn mặt trông như ảnh chụp. Ngày nay phần lớn các mô hình sinh ảnh là [[Diffusion Models]], một phần vì GAN khó huấn luyện, nhưng discriminator vẫn được dùng bên trong các mô hình khác để làm ảnh của chúng sắc nét.

**Cần biết trước:** [[Neural Networks]] · [[Logistic Regression]] · [[Cross-Entropy and KL Divergence]] · [[Autoencoders and VAEs]]<br>**Đọc tiếp:** [[Diffusion Models]]
{: .nb-path}

## Kẻ làm giả và thám tử {#a-forger-and-a-detective}

Một [[VAE]] sinh ra ảnh nhòe vì loss của nó so sánh các ảnh theo từng pixel. Nếu có nhiều ảnh sắc nét đều là câu trả lời đúng, trung bình nhòe của chúng lại có sai số bình phương nhỏ nhất. Con người thì thấy ngay rằng trung bình đó không phải ảnh thật. Vậy thay cho một công thức cố định, ta có thể dùng một mạng thứ hai *học* cách đánh giá xem một bức ảnh trông có thật hay không. Đó là ý tưởng của **Generative Adversarial Network** (GAN, Goodfellow và cộng sự, 2014).

Hai mạng được huấn luyện để đấu với nhau:

- **Generator** $$G_\theta$$, với các trọng số $$\theta$$, nhận một vector $$z$$ gồm các số ngẫu nhiên, rút từ phân phối Gauss chuẩn $$p(z) = \mathcal{N}(0, I)$$, và biến nó thành một mẫu $$G_\theta(z)$$, chẳng hạn một bức ảnh. Các $$z$$ khác nhau cho ra các ảnh khác nhau, nên generator xác định một phân phối trên các ảnh, mà ta gọi là $$p_g$$. Ta lấy mẫu được từ phân phối này, nhưng không có công thức nào cho xác suất của một ảnh cho trước.
- **Discriminator** $$D_\psi$$, với các trọng số $$\psi$$, nhận một mẫu $$x$$ và cho ra một số $$D_\psi(x)$$ nằm giữa 0 và 1, là ước lượng của nó về xác suất $$x$$ là dữ liệu thật. Đây là một bộ phân loại hai lớp, thật và giả. Bước cuối của nó là hàm [[Sigmoid|sigmoid]], như trong [[Logistic Regression]], nhưng các đặc trưng trước đó do mạng tự học.

Discriminator được huấn luyện để phân biệt dữ liệu thật với mẫu sinh ra, còn generator được huấn luyện để làm discriminator đoán sai. Chúng giống như một kẻ làm giả và một thám tử, cả hai đều giỏi lên nhờ người kia. Ta hy vọng rằng cuối cùng thám tử không còn phân biệt được đồ giả với đồ thật.

## Mục tiêu minimax {#the-minimax-objective}

Gán nhãn 1 cho dữ liệu thật và nhãn 0 cho dữ liệu sinh ra. Loss thường dùng cho bộ phân loại hai lớp là [[Cross-Entropy|cross-entropy]] nhị phân, bằng $$-\log D(x)$$ với một mẫu thật và $$-\log(1 - D(x))$$ với một mẫu giả. Bỏ các dấu trừ đi, ta được một đại lượng mà discriminator cần *cực đại hóa*. Để ngắn gọn, ta không viết các trọng số $$\theta$$ và $$\psi$$, và dùng $$p_{\text{data}}$$ cho phân phối của dữ liệu thật, $$\mathbb{E}$$ cho trung bình trên các mẫu:

$$
V(D, G) = \mathbb{E}_{x \sim p_{\text{data}}} \big[ \log D(x) \big] + \mathbb{E}_{z \sim p(z)} \big[ \log \big(1 - D(G(z))\big) \big] .
$$

Số hạng đầu lớn nhất, tức bằng 0, khi $$D(x) = 1$$ với mọi dữ liệu thật. Số hạng thứ hai lớn nhất khi $$D(G(z)) = 0$$ với mọi mẫu giả. Chẳng hạn, một discriminator cho ảnh thật 0.9 và mẫu giả 0.2 đạt $$V = \log 0.9 + \log 0.8 \approx -0.33$$. Một discriminator lúc nào cũng trả lời 0.5 chỉ đạt $$2 \log 0.5 \approx -1.39$$.

Generator chỉ xuất hiện trong số hạng thứ hai. Nó muốn $$D(G(z))$$ lớn, điều này làm số hạng đó *nhỏ*. Vậy discriminator cực đại hóa $$V$$ còn generator cực tiểu hóa nó, gọi là một trò chơi **minimax**:

$$
\min_G \, \max_D \; V(D, G) .
$$

Trong thực tế, hai mạng thay phiên nhau. Trước hết discriminator được cập nhật một hoặc vài bước gradient trên một mini-batch gồm các mẫu thật và giả, theo hướng làm $$V$$ tăng. Sau đó generator được cập nhật một bước theo hướng làm $$V$$ giảm. Ở bước này, backpropagation đi từ đầu ra của $$D$$ ngược qua $$D$$ đến ảnh sinh ra rồi vào $$G$$. Generator không bao giờ nhìn thấy một ảnh thật nào. Mọi thứ nó học được về dữ liệu đều đến từ gradient $$\nabla_x D(x)$$, cho biết phải thay đổi từng pixel của một mẫu $$x$$ thế nào để discriminator thấy nó thật hơn.

## Trò chơi này tối ưu cái gì {#what-the-game-optimizes}

Trò chơi này có dẫn đến các mẫu tốt không? Để biết điều đó, trước hết ta giữ generator $$G$$ cố định và tìm discriminator tốt nhất có thể, như thể $$D$$ có thể là bất kỳ hàm nào chứ không chỉ những gì một mạng tính được. Sau đó ta hỏi generator cực tiểu hóa cái gì khi nó đấu với discriminator này.

### Discriminator tối ưu {#the-optimal-discriminator}

Hãy bắt đầu với một chỗ $$x$$ và đếm. Giả sử cứ 4 mẫu rơi gần $$x$$ thì 3 mẫu là thật và 1 mẫu là giả. Điều tốt nhất discriminator làm được ở đó là nói "thật với xác suất $$3/4$$". Nói chung, câu trả lời tốt nhất của nó là tỉ lệ mẫu thật tại chỗ đó. Phép tính dưới đây xác nhận điều này.

Viết cả hai trung bình thành tích phân theo $$x$$, trong đó mỗi $$x$$ được tính theo mức thường xuyên mà nó xuất hiện. Các mẫu thật tuân theo $$p_{\text{data}}$$, còn các mẫu sinh ra $$x = G(z)$$ tuân theo $$p_g$$:

$$
V(D, G) = \int \Big( p_{\text{data}}(x) \log D(x) + p_g(x) \log\big(1 - D(x)\big) \Big) \, dx .
$$

$$D$$ có thể được chọn riêng tại từng điểm $$x$$, nên ta có thể làm cho biểu thức dưới dấu tích phân lớn nhất tại từng điểm một. Tại một điểm, viết $$a = p_{\text{data}}(x)$$, $$b = p_g(x)$$ và $$y = D(x)$$. Ta tìm $$y$$ làm cho $$a \log y + b \log(1 - y)$$ lớn nhất. Hàm này lõm (ở đâu cũng cong xuống), nên nó đạt cực đại ở chỗ đạo hàm bằng 0:

$$
\frac{a}{y} - \frac{b}{1 - y} = 0 \quad \Longrightarrow \quad a(1 - y) = b y \quad \Longrightarrow \quad y = \frac{a}{a + b} .
$$

Vậy discriminator tối ưu là

$$
D^*(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)} .
$$

Đó là xác suất để $$x$$ là thật, nếu discriminator thấy số mẫu thật và mẫu giả bằng nhau. Nếu mật độ của dữ liệu tại $$x$$ là 0.3 và mật độ của generator là 0.1 thì $$D^* = 0.3 / 0.4 = 0.75$$, giống như trong ví dụ đếm mẫu. Ở chỗ hai mật độ bằng nhau thì $$D^* = 1/2$$, và discriminator không làm gì tốt hơn đoán mò được.

### Generator cực tiểu hóa một độ phân kỳ Jensen–Shannon {#the-generator-minimizes-a-jensenshannon-divergence}

Giờ thay $$D^*$$ trở lại vào $$V$$. Kết quả đo xem hai phân phối khác nhau bao nhiêu. Nó chứa **độ phân kỳ Jensen–Shannon (Jensen–Shannon divergence, JSD)**, được dựng từ [[KL Divergence]] qua hai bước. Với hai phân phối $$p$$ và $$q$$:

1. Trộn hai phân phối theo tỉ lệ nửa nửa: $$m = \tfrac12(p + q)$$.
2. Lấy trung bình các độ phân kỳ KL từ mỗi phân phối tới hỗn hợp đó:

$$
\mathrm{JSD}(p \,\Vert\, q) = \tfrac12 \mathrm{KL}(p \,\Vert\, m) + \tfrac12 \mathrm{KL}(q \,\Vert\, m) .
$$

Khác với KL divergence, nó đối xứng: có thể đổi chỗ $$p$$ và $$q$$. Nó chỉ bằng 0 khi $$p = q$$, và giá trị lớn nhất của nó là $$\log 2 \approx 0.69$$, đạt được khi hai phân phối không bao giờ sinh ra cùng một điểm. Khi đó $$m = \tfrac12 p$$ ở mọi chỗ $$p$$ có mẫu, nên mỗi KL divergence bằng $$\log 2$$. Dùng JSD, giá trị mà generator cực tiểu hóa là

$$
V(D^*, G) = 2 \, \mathrm{JSD}(p_{\text{data}} \,\Vert\, p_g) - \log 4 .
$$

Hãy kiểm tra hai trường hợp ở hai đầu. Nếu hai phân phối bằng nhau, JSD bằng 0 và $$V = -\log 4 \approx -1.39$$, giá trị thấp nhất có thể. Nếu chúng hoàn toàn không chồng lên nhau, JSD bằng $$\log 2$$ và $$V = 2 \log 2 - \log 4 = 0$$, vì $$\log 4 = 2 \log 2$$. Đây là giá trị của một discriminator không bao giờ sai: nó cho mọi dữ liệu thật 1 và mọi mẫu giả 0, và $$\log 1 + \log 1 = 0$$.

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

Vậy *nếu* discriminator luôn là discriminator tốt nhất có thể ở mọi bước, generator sẽ cực tiểu hóa JSD giữa các mẫu của nó và dữ liệu. Giá trị nhỏ nhất chỉ đạt được khi $$p_g = p_{\text{data}}$$: lúc đó generator tạo ra đúng phân phối của dữ liệu thật, và $$D^* = 1/2$$ ở mọi nơi. Hình 1 cho một ví dụ với dữ liệu một chiều.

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
<figcaption>Hình 1. Một ví dụ trong đó mỗi mẫu là một con số. Dữ liệu (màu xanh dương) tuân theo phân phối Gauss với trung bình 1 và độ lệch chuẩn 0.6, mẫu của generator màu cam, và discriminator tốt nhất D* = p_data / (p_data + p_g) là đường nét đứt màu xanh lá (thang từ 0 đến 1 ở bên phải). Đầu quá trình huấn luyện, D* gần 0 ở chỗ có mẫu giả và gần 1 ở chỗ có dữ liệu, nên dễ phân biệt hai bên. Khi generator gần khớp với dữ liệu, D* xấp xỉ ½ ở những chỗ có mẫu. Nó chỉ bằng đúng ½ ở mọi nơi khi p_g = p_data.</figcaption>
</figure>

Ước lượng hợp lý cực đại (maximum likelihood), mục tiêu đứng sau VAE, cực tiểu hóa một đại lượng khác, $$\mathrm{KL}(p_{\text{data}} \,\Vert\, p_g)$$ ([[Cross-Entropy and KL Divergence]]). Hai đại lượng này phạt những lỗi khác nhau:

- **Bỏ sót dữ liệu.** KL divergence này trở nên rất lớn nếu mô hình cho một thứ có trong dữ liệu xác suất gần bằng 0. Vì vậy các mô hình được huấn luyện với nó rải xác suất rộng ra, và một phần rơi vào những ảnh nằm giữa các ảnh thật, trông bị nhòe.
- **Bịa ra dữ liệu.** JSD còn phạt cả xác suất đặt ở nơi *không có* dữ liệu, và mức phạt của nó cho việc bỏ sót dữ liệu bị giới hạn, vì nó không bao giờ vượt quá $$\log 2$$. Điều này ưu tiên các mẫu trông như thật, nhưng generator có thể bỏ qua một phần dữ liệu.

Điều này chỉ giải thích được một phần những gì ta thấy trong thực tế. Cũng có thể huấn luyện GAN để cực tiểu hóa xấp xỉ chính KL divergence của maximum likelihood. Mẫu của chúng vẫn sắc nét, và chúng vẫn bỏ sót cả những nhóm dữ liệu ([Goodfellow, 2016](https://arxiv.org/abs/1701.00160)). Một nhóm như vậy, chẳng hạn mọi ảnh của một chữ số, gọi là một **mode**. Vậy việc mất mode có vẻ đến từ cách huấn luyện GAN chứ không phải từ JSD. Còn vì sao mẫu lại sắc nét thì người ta chưa hiểu hết.

## Loss non-saturating cho generator {#the-non-saturating-generator-loss}

Trong trò chơi minimax, generator cực tiểu hóa $$\mathbb{E}_z \log(1 - D(G(z)))$$. Ở đầu quá trình huấn luyện, loss này gần như không cho generator gradient nào. Đạo hàm của nó cho thấy lý do.

Viết đầu ra của discriminator với một mẫu giả là $$D = \sigma(a)$$, trong đó $$a$$ là con số trước hàm sigmoid, gọi là logit. Đầu quá trình huấn luyện, mẫu giả rất dễ nhận ra, nên $$a$$ là một số âm có độ lớn đáng kể và $$D$$ gần bằng 0. Giờ lấy đạo hàm theo $$a$$ của loss này và của một loss khác cũng dùng được, $$-\log D$$:

$$
\frac{d}{da} \log\big(1 - \sigma(a)\big) = -\sigma(a) = -D ,
$$

$$
\frac{d}{da} \Big( -\log \sigma(a) \Big) = -\big(1 - \sigma(a)\big) = -(1 - D) .
$$

Lấy một mẫu giả có $$D = 0.01$$. Loss minimax có đạo hàm với độ lớn chỉ $$0.01$$. Đồ thị của nó gần như phẳng ở đó, gọi là **bão hòa (saturated)**, và điều này xảy ra đúng lúc mẫu giả còn tệ và generator còn phải học nhiều nhất. Loss thứ hai, $$-\log D(G(z))$$, có đạo hàm với độ lớn $$0.99$$, lớn hơn 99 lần. Nó được gọi là loss **non-saturating**, và cực tiểu hóa nó nghĩa là cực đại hóa xác suất để discriminator coi mẫu giả là thật. Cả hai đạo hàm đều âm, nên cả hai loss đều đẩy $$a$$ lên, về phía "thật". Vì vậy trong thực tế, GAN huấn luyện generator với

$$
L_G = -\mathbb{E}_{z} \big[ \log D(G(z)) \big] .
$$

[[Logistic Regression]] cũng dùng tính chất này: gradient của $$-\log \sigma(a)$$ vẫn có độ lớn gần 1 khi dự đoán tự tin nhưng sai.

## Vì sao GAN khó huấn luyện {#why-gans-are-hard-to-train}

Phép tính ở trên giả sử có discriminator tốt nhất có thể và một generator tạo được mọi phân phối. Khi huấn luyện thật, hai mạng có kích thước giới hạn thay phiên nhau đi những bước nhỏ. Từ đó sinh ra ba vấn đề.

**Hai tập ảnh gần như không chồng lên nhau.** Tập những điểm mà một phân phối có thể sinh ra được gọi là **support** (giá) của nó. Phần lớn các tổ hợp giá trị pixel là nhiễu, nên ảnh thật chỉ lấp một phần rất nhỏ của không gian mọi ảnh. Ảnh của generator cũng vậy: tất cả đều đến từ một vector nhiễu gồm, chẳng hạn, 100 con số, nên chúng tạo thành một mặt 100 chiều trong một không gian hàng nghìn chiều. Hai tập mỏng như thế thường gần như không có điểm chung, giống như hai đường cong trong không gian.

Để thấy vì sao đây là một vấn đề, hãy thu mỗi tập lại thành một điểm trên một đường thẳng. Mọi dữ liệu thật nằm ở 0, còn mọi mẫu giả nằm ở 10. Discriminator tách chúng hoàn hảo, và JSD đạt giá trị cực đại $$\log 2$$. Giờ dời các mẫu giả tới 1, gần dữ liệu hơn nhiều. Chúng vẫn không chồng lên nhau, nên JSD vẫn là $$\log 2$$. Generator đã tiến bộ rất nhiều, nhưng loss không đổi, nên gradient của nó chẳng cho biết phải đi hướng nào.

Với ảnh thì gần như cũng vậy: nếu hai tập hầu như không chồng lên nhau, JSD cứ nằm sát giá trị cực đại, dù hai tập gần nhau đến đâu. Khi đó một discriminator rất giỏi gần như không cho generator gradient nào (Hình 2).

<figure class="nb-fig">
<img src="/assets/img/notebook/gans-vanishing-gradients.png" alt="Đồ thị đường, thang log từ 10 mũ trừ 8 đến 10, biểu diễn gradient của loss generator theo số vòng lặp huấn luyện discriminator từ 0 đến 4000, cho các generator đã huấn luyện 1, 10 và 25 epoch. Cả ba đường đều bắt đầu gần đỉnh và giảm đi nhiều bậc độ lớn; đường 25 epoch giảm nhanh nhất và kết thúc thấp nhất." width="420" loading="lazy">
<figcaption>Hình 2. Một phép đo gradient biến mất. Một GAN tích chập (DCGAN) được huấn luyện 1, 10 hoặc 25 epoch (lượt đi qua dữ liệu huấn luyện). Sau đó generator của nó được giữ cố định, và chỉ discriminator được huấn luyện tiếp. Các đường cong cho thấy độ lớn của gradient mà generator sẽ nhận được từ loss minimax. Trục dọc theo thang log, nên các khoảng bằng nhau ứng với các hệ số nhân bằng nhau. Khi discriminator giỏi lên, gradient nhỏ đi rất nhiều lần, và generator khó học được gì từ nó. Với loss non-saturating, cùng bài báo này thấy một vấn đề khác: gradient lớn dần và nhiễu hơn.
<span class="nb-credit">Nguồn: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 15.7, phỏng theo Arjovsky và Bottou (2017), <a href="https://arxiv.org/abs/1701.04862">Towards Principled Methods for Training Generative Adversarial Networks</a>; CC BY-NC-ND 4.0.</span></figcaption>
</figure>

**Mode collapse (sụp đổ mode).** Loss của generator nhỏ nếu các mẫu của nó đánh lừa được discriminator *hiện tại*. Loss này không hỏi các mẫu có đa dạng như dữ liệu hay không. Vì vậy generator có thể tìm ra vài ảnh hiệu quả rồi chỉ sinh đúng những ảnh đó, chẳng hạn chỉ một chữ số. Discriminator sau đó học cách loại chữ số này, generator chuyển sang một chữ số khác, và cứ thế có thể kéo dài mãi. Thường thì collapse chỉ xảy ra một phần: các mẫu kém đa dạng hơn dữ liệu, nhưng không phải tất cả đều giống nhau.

<figure class="nb-fig">
<img src="/assets/img/notebook/gans-mode-collapse.jpg" alt="Hai hàng, mỗi hàng tám ảnh nhỏ, mờ, do mô hình sinh ra, chụp các căn phòng trong nhà. Vài ảnh gần như là bản sao của cùng một cảnh màu nhạt có một khối màu vàng ở bên phải và các dải màu ở phía dưới." width="640" loading="lazy">
<figcaption>Hình 3. Mode collapse trong thực tế: các mẫu từ một GAN có generator chỉ gồm các lớp kết nối đầy đủ, huấn luyện trên ảnh chụp phòng ngủ (bộ dữ liệu LSUN). Chất lượng thấp, và vài mẫu gần như là bản sao của cùng một cảnh (màu nhạt, có một khối vàng), dù các ảnh trong bộ dữ liệu chụp nhiều căn phòng khác nhau.
<span class="nb-credit">Nguồn: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 15.5, phỏng theo Arjovsky, Chintala và Bottou (2017), <a href="https://arxiv.org/abs/1701.07875">Wasserstein GAN</a>; CC BY-NC-ND 4.0.</span></figcaption>
</figure>

**Việc huấn luyện có thể không ổn định lại, và loss không cho thấy tiến bộ.** Khi một mạng cực tiểu hóa còn mạng kia cực đại hóa cùng một đại lượng, các bước gradient không nhất thiết dừng lại. Một ví dụ đơn giản là trò chơi với hai con số, trong đó một người thay đổi $$x$$ để làm tích $$xy$$ nhỏ đi, còn người kia thay đổi $$y$$ để làm nó lớn lên. Tại $$(0, 0)$$ cả hai gradient đều bằng 0, nên không ai di chuyển. Bắt đầu tại $$(1, 0)$$ với kích thước bước 0.1. Gradient theo $$x$$ là $$y = 0$$, nên $$x$$ vẫn là 1, còn gradient theo $$y$$ là $$x = 1$$, nên $$y$$ thành 0.1. Khoảng cách đến $$(0, 0)$$ đã tăng từ 1 lên $$\sqrt{1.01} \approx 1.005$$. Ở mỗi bước nó đều tăng theo hệ số này, nên hai con số chạy quanh $$(0, 0)$$ theo một đường xoắn ốc ngày càng rộng.

Giá trị của loss cũng không giúp gì: nó chỉ cho biết hai mạng so với nhau ra sao ở thời điểm này. Vì vậy GAN được đánh giá qua các mẫu của nó. Thước đo phổ biến nhất là Fréchet Inception Distance (FID).

**Cách tính FID.** Đưa ảnh thật và ảnh sinh ra qua Inception, một mạng đã được huấn luyện để phân loại ảnh chụp và không thay đổi nữa, rồi lấy các đặc trưng từ một trong những lớp cuối của nó. Với đặc trưng của các ảnh thật, tính vector trung bình $$\mu_r$$ và ma trận hiệp phương sai $$\Sigma_r$$, và làm tương tự với các ảnh sinh ra, được $$\mu_g$$ và $$\Sigma_g$$. FID (Heusel và cộng sự, 2017) coi cả hai tập đặc trưng là phân phối Gauss và là bình phương khoảng cách giữa hai phân phối Gauss này (khoảng cách Fréchet, còn gọi là Wasserstein-2):

$$
\mathrm{FID} = \lVert \mu_r - \mu_g \rVert^2 + \mathrm{Tr}\big( \Sigma_r + \Sigma_g - 2 \, (\Sigma_r \Sigma_g)^{1/2} \big) .
$$

Phần thứ nhất so sánh các trung bình. Trong phần thứ hai, $$\mathrm{Tr}$$ là vết (trace), tức tổng các phần tử trên đường chéo, và $$(\cdot)^{1/2}$$ là căn bậc hai của ma trận, tức ma trận cho ra $$\Sigma_r \Sigma_g$$ khi nhân với chính nó. Phần này so sánh độ trải. Nếu chỉ có một đặc trưng, công thức trở thành $$(\mu_r - \mu_g)^2 + (\sigma_r - \sigma_g)^2$$, với các độ lệch chuẩn $$\sigma_r$$ và $$\sigma_g$$.

Càng thấp càng tốt, và 0 nghĩa là các trung bình và hiệp phương sai trùng nhau. Giả sử một generator có trung bình đúng nhưng độ trải chỉ bằng một nửa, $$\sigma_g = 1$$ so với $$\sigma_r = 2$$. FID của nó là $$0 + (2 - 1)^2 = 1$$. Vậy FID cũng phạt các mẫu không đủ đa dạng, chứ không chỉ các mẫu trông xấu.

FID tính từ một số ảnh giới hạn bị sai lệch ngay cả khi lấy trung bình (gọi là chệch, biased), và càng ít ảnh thì sai lệch càng lớn. Vì vậy chỉ so sánh các FID tính trên cùng số ảnh, thường là 50,000. Ngay cả khi đó, một chênh lệch nhỏ giữa hai mô hình vẫn có thể do sai lệch này, vì độ lớn của nó phụ thuộc vào mô hình ([Chong và Forsyth, 2020](https://arxiv.org/abs/1911.07023)).

## Những cải tiến giúp GAN hoạt động {#fixes-that-made-gans-work}

- **Wasserstein GAN.** Thay JSD bằng khoảng cách Wasserstein, còn gọi là earth mover's distance (khoảng cách của người dời đất, Hình 4). Hãy hình dung một phân phối là một đống đất phải được dời đi cho đến khi có hình dạng của phân phối kia. Khoảng cách bằng lượng đất nhân với quãng đường dời nó. Trong ví dụ ở trên, với dữ liệu ở 0, nó là 10 khi mẫu giả nằm ở 10, và là 1 khi chúng nằm ở 1. Vậy nó nhỏ dần khi mẫu giả tiến lại gần dữ liệu, kể cả khi hai bên không chồng lên nhau, và gradient của nó cho generator biết phải đi hướng nào.
- **Critic.** Để tính khoảng cách này, discriminator được thay bằng một *critic*, cho mỗi mẫu một điểm số. Điểm số có thể là bất kỳ số nào, nên không có sigmoid. Khoảng cách chính là độ chênh lớn nhất có thể giữa điểm trung bình của mẫu thật và điểm trung bình của mẫu giả. Nếu không có giới hạn, critic có thể làm độ chênh này lớn tùy ý, chẳng hạn bằng cách nhân mọi điểm số với 100. Vì vậy có một quy tắc: khi đầu vào dịch đi một khoảng, điểm số chỉ được thay đổi nhiều nhất bằng khoảng đó. Một hàm như vậy gọi là 1-Lipschitz. Trong ví dụ trên, điểm số ở 0 và ở 10 khi đó chỉ chênh nhau nhiều nhất 10, đúng bằng khoảng cách. Phiên bản đầu đảm bảo quy tắc này bằng cách giữ mọi trọng số của critic trong một khoảng nhỏ (weight clipping). Phiên bản sau thêm vào loss một khoản phạt khi độ dài gradient của critic khác 1.
- **Spectral normalization** (chuẩn hóa phổ). Đây là một cách khác để tuân theo cùng quy tắc đó. Giá trị kỳ dị lớn nhất của một ma trận cho biết nó kéo dài một vector nhiều nhất bao nhiêu lần. Chia mỗi ma trận trọng số của discriminator cho con số này, thì không lớp nào còn kéo dài được một khoảng cách nữa. ReLU cũng không kéo dài khoảng cách, nên cả discriminator là 1-Lipschitz, và gradient của nó theo đầu vào không bao giờ dài hơn 1. Giá trị kỳ dị này được ước lượng bằng power iteration (phương pháp lặp lũy thừa), nhân lặp đi lặp lại một vector với ma trận. Mỗi bước huấn luyện chỉ cần nhân một lần, vì các trọng số thay đổi chậm.
- **Kiến trúc.** DCGAN (Hình 5) là một GAN dựng từ các phép tích chập, và các lựa chọn thiết kế của nó làm cho việc huấn luyện ổn định hơn. StyleGAN dùng thông tin từ vector nhiễu ở mọi lớp của generator, từ những ảnh nhỏ ban đầu đến những ảnh lớn cuối cùng, chứ không chỉ ở đầu vào. Nó đã sinh ra những khuôn mặt làm GAN được biết đến.
- **Điều kiện.** Conditional GAN (GAN có điều kiện) đưa thêm một đầu vào cho cả hai mạng. Với một nhãn lớp, ta có thể yêu cầu một chữ số nhất định. Với một bức ảnh làm đầu vào thêm, generator có thể biến một bản phác thảo thành ảnh chụp, hoặc một ảnh nhỏ thành một ảnh lớn sắc nét (super-resolution, siêu phân giải).

<figure class="nb-fig">
<img src="/assets/img/notebook/gans-wasserstein-distance.png" alt="Bốn ô. (a) Một biểu đồ tần suất Pr(x = i) trên mười cột. (b) Một biểu đồ tần suất thứ hai q(x = j). (c) Một ma trận kế hoạch vận chuyển P cỡ 10 nhân 10 vẽ giữa hai biểu đồ, phần lớn khối lượng nằm gần đường chéo và một ô được tô nổi tại i = 5, j = 4. (d) Một ma trận khoảng cách |i − j| cỡ 10 nhân 10, tối trên đường chéo và sáng ở các góc, kèm công thức: khoảng cách Wasserstein bằng tổng của P nhân |i − j|." width="640" loading="lazy">
<figcaption>Hình 4. Khoảng cách earth mover giữa hai phân phối trên mười cột (a, b). Một kế hoạch P (c) cho biết bao nhiêu xác suất được chuyển từ cột i sang cột j. Tổng theo hàng của nó bằng biểu đồ thứ nhất, tổng theo cột bằng biểu đồ thứ hai. Mỗi lần chuyển tốn chi phí bằng lượng được chuyển nhân khoảng cách |i − j| (d). Khoảng cách Wasserstein là tổng chi phí của kế hoạch rẻ nhất. Khác với JSD, nó tiếp tục tăng khi hai phân phối đã không còn chồng lên nhau bị kéo ra xa nhau thêm.
<span class="nb-credit">Nguồn: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 15.8. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

<figure class="nb-fig">
<img src="/assets/img/notebook/gans-dcgan-generator.png" alt="Sơ đồ generator của DCGAN. Một vector z 100 chiều được chiếu và định hình lại thành một khối 4 nhân 4 nhân 1024; bốn tầng tích chập ghi CONV 1 đến CONV 4, mỗi tầng có kernel 5 nhân 5 và bước nhảy 2, lần lượt nâng nó lên 8 nhân 8 nhân 512, 16 nhân 16 nhân 256, 32 nhân 32 nhân 128 và cuối cùng là một ảnh G(z) 64 nhân 64 nhân 3." width="640" loading="lazy">
<figcaption>Hình 5. Generator của DCGAN cho ảnh 64×64 pixel. Một vector nhiễu z gồm 100 con số được nhân với một ma trận trọng số rồi xếp thành một lưới 4×4 vị trí với 1024 kênh. Sau đó bốn lớp tích chập chuyển vị (transposed convolution, loại lớp làm lưới lớn lên thay vì nhỏ đi) với kernel 5×5, mỗi lớp nhân đôi chiều cao và chiều rộng. Số kênh đi từ 1024 xuống 512, 256, 128 và cuối cùng là 3, tức ba màu của ảnh G(z). Không có pooling và không có lớp ẩn kết nối đầy đủ. Generator dùng BatchNorm và ReLU, với tanh ở đầu ra để giữ các giá trị pixel nằm giữa −1 và 1.
<span class="nb-credit">Nguồn: Radford, Metz và Chintala (2015), <a href="https://arxiv.org/abs/1511.06434">Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks</a>, Fig. 1.</span></figcaption>
</figure>

## Huấn luyện đối kháng ngày nay nằm ở đâu {#where-adversarial-training-lives-today}

Với việc sinh ảnh thuộc mọi thể loại, [[Diffusion Models]] phần lớn đã thay thế GAN. Loss của chúng là một sai số bình phương do một mạng cực tiểu hóa, nên không có trò chơi giữa hai mạng, và chúng bỏ sót ít phần của dữ liệu hơn. Nhưng loss đến từ một discriminator, gọi là **adversarial loss** (loss đối kháng), vẫn được dùng như một bộ phận của các mô hình khác:

- Các autoencoder của latent diffusion dùng nó để làm ảnh giải mã ra được sắc nét ([[Autoencoders and VAEs]]).
- Các mô hình phóng to ảnh (super-resolution) dùng nó vì cùng lý do đó, và các vocoder, những mô hình biến một bản mô tả âm thanh thành chính âm thanh đó, cũng vậy.
- Một mô hình diffusion cần nhiều bước để tạo một ảnh. Một số phương pháp dùng adversarial loss để huấn luyện từ nó một mô hình nhanh hơn, chỉ cần một hoặc vài bước.

Trong mọi trường hợp này, discriminator học cách nhận ra những lỗi, chẳng hạn ảnh nhòe, mà một công thức cố định như sai số bình phương hầu như không phạt.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tại một điểm $$x$$, mật độ dữ liệu là 0.2 còn mật độ của generator là 0.6. Discriminator tối ưu cho ra bao nhiêu ở đó, và nếu hai mật độ bằng nhau thì nó cho ra bao nhiêu?</summary>

$$D^*(x) = 0.2/(0.2 + 0.6) = 0.25$$. Cứ 4 mẫu gần điểm này thì 1 mẫu là thật và 3 mẫu là giả. Khi hai mật độ bằng nhau, $$D^* = 1/2$$, và discriminator không phân biệt được thật hay giả.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Đầu quá trình huấn luyện, discriminator cho một mẫu giả $$D(G(z)) = 0.02$$. Gradient theo logit lớn bao nhiêu với loss minimax $$\log(1 - D)$$, và với loss non-saturating $$-\log D$$?</summary>

Với loss minimax, độ lớn của nó là $$D = 0.02$$. Với loss non-saturating, độ lớn là $$1 - D = 0.98$$, lớn hơn 49 lần. Cả hai đẩy logit theo cùng một hướng, nhưng chỉ loss thứ hai đủ lớn để generator học được nhiều khi mẫu giả của nó còn dễ nhận ra (xem [Loss non-saturating cho generator](#the-non-saturating-generator-loss)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Loss của generator trong GAN của bạn giảm đều suốt nhiều giờ. Có thể kết luận là mẫu sinh ra đang tốt lên không?</summary>

Không. Loss chỉ đo generator lừa được discriminator hiện tại đến đâu, mà discriminator cũng thay đổi. Loss cũng giảm nếu discriminator kém đi trong khi các mẫu vẫn như cũ. Hãy nhìn vào các mẫu, và dùng một thước đo được tính từ các mẫu, chẳng hạn FID.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một GAN huấn luyện trên chữ số viết tay sinh ra những chữ 1 và 7 sắc nét, giống thật, nhưng không bao giờ sinh ra chữ số nào khác. Chuyện gì đang xảy ra, và vì sao loss huấn luyện không ngăn được điều đó?</summary>

Đó là mode collapse. Loss của generator nhỏ nếu các mẫu của nó lừa được discriminator hiện tại, và loss này không đòi hỏi đủ mười chữ số. Vì vậy chỉ cần vài chữ số thuyết phục là đủ. Khi discriminator học được cách loại chúng, generator có thể chuyển sang các chữ số khác thay vì sinh ra tất cả.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao một discriminator gần như hoàn hảo lại có thể làm việc huấn luyện generator bị đình trệ?</summary>

Ảnh thật và ảnh sinh ra tạo thành hai tập mỏng gần như không chồng lên nhau, nên một discriminator mạnh có thể tách chúng ra gần như hoàn toàn. Khi đó độ phân kỳ Jensen–Shannon ở gần giá trị lớn nhất $$\log 2$$, dù hai tập gần nhau đến đâu, và gradient của loss minimax đến được generator trở nên rất nhỏ. Khoảng cách Wasserstein vẫn thay đổi khi hai tập tiến lại gần nhau, còn spectral normalization giới hạn mức độ gắt mà discriminator có thể tách chúng (xem [Vì sao GAN khó huấn luyện](#why-gans-are-hard-to-train)).

</details>

## Tìm hiểu thêm {#learn-more}

- [CS236 Deep Generative Models notes](https://deepgenerativemodels.github.io/): ghi chép về generative adversarial network.
- [Lilian Weng, "From GAN to WGAN"](https://lilianweng.github.io/posts/2017-08-20-gan/): góc nhìn độ phân kỳ JS, các vấn đề khi huấn luyện và cách khắc phục bằng Wasserstein.
- [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/): chương về GAN, với các hình minh họa rõ ràng.
