---
title: Gaussian Distribution
subtitle: "Phân phối Gauss"
updated: 2027-01-01
order: 4
tags: [probability]
aliases: [Gaussian, Normal Distribution]
---

> **Vì sao quan trọng?** Đường cong hình chuông là mô hình mặc định cho nhiễu: sai số đo đạc, độ phân tán của các đặc trưng, trọng số khởi tạo của một mạng nơ-ron, nhiễu được thêm vào trong các diffusion model. Giả định nhiễu Gauss cũng là cơ sở dẫn tới loss sai số bình phương.

**Cần biết trước:** [[Random Variables and Distributions]] · [[Expectation and Variance]]<br>**Đọc tiếp:** [[Maximum Likelihood and MAP Estimation]] · [[Linear Regression]] · [[Gaussian Mixture Models and EM]] · [[Diffusion Models]] · [[Gaussian Processes]]
{: .nb-path}

## Hình chuông từ nhiều tác động nhỏ {#a-bell-from-many-small-effects}

Cộng thật nhiều tác động ngẫu nhiên nhỏ và độc lập với nhau, tổng thu được thường có dạng một đường cong hình chuông, bất kể từng tác động riêng lẻ trông ra sao (đó là **định lý giới hạn trung tâm**). Chiều cao, điểm thi hay nhiễu cảm biến đều là tổng của rất nhiều nguyên nhân nhỏ, nên chúng có phân phối xấp xỉ Gauss.

Hình chuông được mô tả chỉ bằng hai con số: tâm của nó ở đâu (trung bình $$\mu$$) và nó rộng bao nhiêu (độ lệch chuẩn $$\sigma$$). Gần như toàn bộ xác suất nằm trong phạm vi 3 độ lệch chuẩn quanh tâm.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/gaussian-distribution.svg" alt="" width="120" height="84">
<div markdown="1">

**Mười xúc xắc trong một chiếc cốc.** Một viên xúc xắc cho hình phẳng: mặt nào cũng có khả năng như nhau. Bây giờ cộng số chấm của nhiều viên. Cần bao nhiêu viên thì các tổng bắt đầu trông giống hình chuông?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="dice" data-config='{"n":1}'></div>
<figcaption>Bấm nút Tung với một xúc xắc, rồi chọn 2, 4 và 10 xúc xắc. Cuối cùng, bật đường cong hình chuông: nó có cùng kỳ vọng và cùng độ phân tán với các viên xúc xắc.</figcaption>
</figure>

Bạn thấy gì?

- **Một viên thì phẳng, hai viên thành tam giác, bốn viên đã trông như một cái chuông.**
- **Với mười viên, đường cong hình chuông khớp gần như hoàn hảo.** Không ai đưa cái chuông vào; nó tự hiện ra từ phép cộng.
- **Khoảng giữa thắng vì có nhiều cách để tới đó.** Một tổng rất lớn hay rất nhỏ đòi hỏi mọi viên xúc xắc phải cùng ra như vậy.

## Hàm mật độ và hai tham số {#the-density-and-its-two-parameters}

Hàm mật độ của $$X \sim \mathcal{N}(\mu, \sigma^2)$$ là

$$
p(x) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\!\left( -\frac{(x - \mu)^2}{2\sigma^2} \right).
$$

- $$\mathbb{E}[X] = \mu$$ và $$\operatorname{Var}(X) = \sigma^2$$.
- Số mũ là một **khoảng cách bình phương** tới giá trị trung bình, đo theo đơn vị $$\sigma$$. Phép bình phương làm đường cong đối xứng và trơn ở đỉnh, còn hàm mũ làm nó giảm rất nhanh: tại $$2\sigma$$, mật độ chỉ còn $$e^{-2} \approx 0.14$$ so với đỉnh, tại $$3\sigma$$ chỉ còn $$e^{-4.5} \approx 0.011$$.
- **Chuẩn hóa:** $$Z = (X - \mu)/\sigma$$ có phân phối chuẩn tắc $$\mathcal{N}(0, 1)$$. **Điểm z** (z-score) cho biết "cách giá trị trung bình bao nhiêu σ".
- **Quy tắc 68–95–99.7:** $$P(\lvert Z \rvert \le 1) \approx 68.3\%$$, $$P(\lvert Z \rvert \le 2) \approx 95.4\%$$, $$P(\lvert Z \rvert \le 3) \approx 99.7\%$$.
- **Đóng với phép cộng và phép nhân với số:** nếu $$X \sim \mathcal{N}(\mu_1, \sigma_1^2)$$ và $$Y \sim \mathcal{N}(\mu_2, \sigma_2^2)$$ độc lập, thì $$aX + bY \sim \mathcal{N}(a\mu_1 + b\mu_2,\ a^2\sigma_1^2 + b^2\sigma_2^2)$$. Trung bình và phương sai suy ra từ các quy tắc trong [[Expectation and Variance]]; điều đặc biệt là kết quả vẫn đúng là một phân phối Gauss.

<figure class="nb-fig">
<div class="nb-widget" data-widget="gaussian" data-config='{"mu":0,"sigma":1}'></div>
<figcaption>Thử xem: thay đổi μ thì cả hình chuông trượt đi mà không đổi hình dạng. Tăng gấp đôi σ thì đường cong rộng gấp đôi và thấp đi một nửa (đỉnh bằng 1/(σ√2π)), vì diện tích phải luôn bằng 1; các dải ±1σ và ±2σ vẫn chứa khoảng 68% và 95% diện tích (còn ±3σ, nằm ngoài phần được tô, chứa 99.7%).</figcaption>
</figure>

Một cái bẫy ký hiệu: $$\mathcal{N}(0, 4)$$ thường có nghĩa là phương sai bằng 4 ($$\sigma = 2$$), nhưng `torch.normal(mean, std)` và `np.random.normal(loc, scale)` lại nhận độ lệch chuẩn.

### Tính tay với chiều cao {#heights-by-hand}

Chiều cao người trưởng thành trong một quần thể nào đó: $$\mu = 170$$ cm, $$\sigma = 10$$ cm.

1. $$P(160 \le X \le 180)$$: đây là $$\mu \pm 1\sigma$$, nên khoảng **68.3%**.
2. Một người cao 190 cm có điểm z là $$(190 - 170)/10 = 2$$. $$P(X > 190) = (1 - 0.954)/2 \approx$$ **2.3%** (chính xác là 2.28%).
3. Mật độ ở đỉnh: $$p(170) = 1/(10\sqrt{2\pi}) \approx 0.0399$$ trên mỗi cm, tức khoảng 4% số người có chiều cao trong phạm vi ±0.5 cm quanh 170.
4. Chiều cao trung bình của 25 người chọn ngẫu nhiên có phân phối $$\mathcal{N}(170, 10^2/25)$$, tức $$\sigma = 2$$ cm: trung bình của 25 người gần như luôn luôn (95%) nằm giữa 166 và 174 cm.

## Hằng số chuẩn hóa làm gì {#what-the-normalizing-constant-does}

Hình dạng nằm hết trong hàm mũ. Thừa số phía trước làm cho tổng diện tích bằng đúng 1. Diện tích dưới cái chuông cơ bản là $$\sqrt{2\pi}$$, nên ta chia cho số đó.

<details class="nb-more" markdown="1">
<summary markdown="span">√(2π) từ đâu ra</summary>

Gọi diện tích dưới hình chuông cơ bản là $$I = \int_{-\infty}^{\infty} e^{-x^2/2}\, dx$$. Hàm này không có nguyên hàm biểu diễn được bằng các hàm sơ cấp, nhưng có một mẹo kinh điển: bình phương nó lên rồi chuyển sang tọa độ cực ($$x^2 + y^2 = r^2$$, $$dx\,dy = r\,dr\,d\theta$$):

$$
I^2 = \int\!\!\int e^{-(x^2 + y^2)/2}\, dx\, dy = \int_0^{2\pi}\!\! \int_0^\infty e^{-r^2/2}\, r\, dr\, d\theta
$$

$$
= 2\pi \Big[ -e^{-r^2/2} \Big]_0^\infty = 2\pi \cdot 1 = 2\pi .
$$

Vậy $$I = \sqrt{2\pi}$$. Với một hình chuông tổng quát, đổi biến $$z = (x - \mu)/\sigma$$, khi đó $$dx = \sigma\, dz$$:

$$
\int e^{-(x - \mu)^2 / (2\sigma^2)}\, dx = \sigma \int e^{-z^2/2}\, dz = \sigma\sqrt{2\pi} .
$$

</details>

Kéo giãn đường cong theo chiều ngang $$\sigma$$ lần thì diện tích của nó cũng nhân lên $$\sigma$$ lần, nên chiều cao phải chia cho $$\sigma$$. Đó là lý do một phân phối Gauss rộng hơn thì thấp hơn (xem widget ở trên).

**Vì sao hằng số này quan trọng trong học máy.** Một số mô hình tự dự đoán độ bất định của mình: với mỗi đầu vào, chúng cho ra trung bình $$\mu$$ và cả $$\sigma$$. Chúng được huấn luyện bằng cách cực tiểu hóa log-mật độ âm của giá trị thật, nên giá trị thật có mật độ cao thì loss nhỏ. ([[Maximum Likelihood and MAP Estimation]] giải thích vì sao chọn loss này.) Với phân phối Gauss, nó là

$$
-\log p(x) = \frac{(x - \mu)^2}{2\sigma^2} + \log \sigma + \tfrac12 \log 2\pi .
$$

Số hạng $$\log \sigma$$ đến từ hằng số chuẩn hóa. Dưới đây là tác dụng của nó khi dự đoán lệch 2 đơn vị, tức $$(x - \mu)^2 = 4$$ (số hạng cuối luôn như nhau nên được bỏ qua):

| $$\sigma$$ | Chỉ số hạng thứ nhất | Số hạng thứ nhất $$+ \log \sigma$$ |
|---|---|---|
| 1 | 2.00 | 2.00 |
| 2 | 0.50 | 1.19 |
| 10 | 0.02 | 2.32 |

Nếu chỉ có số hạng thứ nhất, mô hình có thể làm loss biến mất bằng cách đưa ra một $$\sigma$$ khổng lồ cho mọi điểm. Khi có $$\log \sigma$$, một $$\sigma$$ lớn cũng bị phạt, và giá trị tốt nhất trong bảng là $$\sigma = 2$$, đúng bằng độ lớn của sai số.

Điều này đúng trong trường hợp tổng quát. Cho đạo hàm theo $$\sigma$$ bằng 0, ta được $$\sigma^2 = (x - \mu)^2$$ với một điểm, và là sai số bình phương trung bình khi có nhiều điểm. Decoder của VAE ([[Autoencoders and VAEs]]) cũng dựa vào sự cân bằng này.

## Định lý giới hạn trung tâm {#the-central-limit-theorem}

Có hai lý do riêng biệt khiến hình chuông xuất hiện khắp nơi. Mục này nói về lý do thứ nhất, liên quan đến **tổng**. Mục tiếp theo nói về lý do thứ hai, liên quan đến **giả định**.

Hãy gieo 100 viên xúc xắc và cộng lại. Mỗi viên có trung bình 3.5 và phương sai 2.92, và cả hai đều cộng được khi các viên độc lập ([[Expectation and Variance]]). Vậy tổng có trung bình 350, phương sai 292 và độ lệch chuẩn $$\sqrt{292} \approx 17.1$$. Hai con số này cho biết các tổng tập trung quanh đâu và phân tán rộng đến mức nào, nhưng không cho biết phân phối của chúng có hình dạng gì.

**Định lý giới hạn trung tâm** (central limit theorem, CLT) cho biết hình dạng đó: nó gần với phân phối Gauss. Vì vậy quy tắc 68–95–99.7 áp dụng được, và khoảng 95% các tổng nằm cách 350 không quá $$2 \cdot 17.1$$, tức là trong khoảng từ 316 đến 384.

**Phát biểu tổng quát.** Cho $$X_1, \dots, X_n$$ là các bản sao độc lập của một biến ngẫu nhiên bất kỳ có trung bình $$\mu$$ và phương sai hữu hạn $$\sigma^2$$, và gọi $$S_n = X_1 + \dots + X_n$$ là tổng của chúng. Tổng này có trung bình $$n\mu$$ và độ lệch chuẩn $$\sigma\sqrt{n}$$. Trừ đi trung bình rồi chia cho độ lệch chuẩn, giống như khi tính z-score:

$$
Z_n = \frac{S_n - n\mu}{\sigma \sqrt{n}} .
$$

Khi $$n$$ tăng, phân phối của $$Z_n$$ tiến tới $$\mathcal{N}(0, 1)$$, bất kể phân phối của từng $$X_i$$ là gì.

Vì sao lại là hình chuông? Mỗi số hạng mới làm hình dạng mượt hơn (phân phối của một tổng là phiên bản đã bị làm mờ, tức tích chập, của phân phối cũ). Mọi đặc điểm riêng của phân phối ban đầu ngoài trung bình và phương sai, chẳng hạn độ lệch về một phía, đều bị xóa nhòa dần: ví dụ, độ bất đối xứng (skewness) của tổng giảm theo $$1/\sqrt{n}$$. Cái còn lại là một hình dạng chỉ phụ thuộc vào trung bình và phương sai, và hình dạng đó chính là phân phối Gauss. Hình 1 cho thấy điều này xảy ra với xúc xắc.

<figure class="nb-fig">
<svg viewBox="0 0 600 220" width="600" role="img" aria-label="Tổng của 1, 2 và 4 viên xúc xắc: biểu đồ cột chuyển từ dạng phẳng thành hình chuông khớp với đường cong Gauss">
<line class="ax" x1="20" y1="175" x2="190" y2="175"/>
<rect class="f1" x="20.8" y="89.3" width="26.7" height="85.7"/>
<rect class="f1" x="49.1" y="89.3" width="26.7" height="85.7"/>
<rect class="f1" x="77.5" y="89.3" width="26.7" height="85.7"/>
<rect class="f1" x="105.8" y="89.3" width="26.7" height="85.7"/>
<rect class="f1" x="134.1" y="89.3" width="26.7" height="85.7"/>
<rect class="f1" x="162.5" y="89.3" width="26.7" height="85.7"/>
<path class="c2 thick" d="M20.0,149.3 L23.5,146.0 L26.9,142.3 L30.4,138.4 L33.9,134.2 L37.3,129.8 L40.8,125.2 L44.3,120.3 L47.8,115.4 L51.2,110.2 L54.7,105.1 L58.2,99.8 L61.6,94.6 L65.1,89.5 L68.6,84.6 L72.0,79.8 L75.5,75.3 L79.0,71.1 L82.4,67.3 L85.9,63.9 L89.4,61.0 L92.9,58.6 L96.3,56.8 L99.8,55.6 L103.3,55.0 L106.7,55.0 L110.2,55.6 L113.7,56.8 L117.1,58.6 L120.6,61.0 L124.1,63.9 L127.6,67.3 L131.0,71.1 L134.5,75.3 L138.0,79.8 L141.4,84.6 L144.9,89.5 L148.4,94.6 L151.8,99.8 L155.3,105.1 L158.8,110.2 L162.2,115.4 L165.7,120.3 L169.2,125.2 L172.7,129.8 L176.1,134.2 L179.6,138.4 L183.1,142.3 L186.5,146.0 L190.0,149.3"/>
<text class="ts tc" x="34.2" y="189">1</text>
<text class="ts tc" x="175.8" y="189">6</text>
<text class="tb tc" x="105" y="24">1 xúc xắc</text>
<text class="ts tc" x="105" y="207">kỳ vọng 3.5, phương sai 2.92</text>
<line class="ax" x1="220" y1="175" x2="390" y2="175"/>
<rect class="f1" x="220.8" y="155.0" width="13.9" height="20.0"/>
<rect class="f1" x="236.3" y="135.0" width="13.9" height="40.0"/>
<rect class="f1" x="251.7" y="115.0" width="13.9" height="60.0"/>
<rect class="f1" x="267.2" y="95.0" width="13.9" height="80.0"/>
<rect class="f1" x="282.6" y="75.0" width="13.9" height="100.0"/>
<rect class="f1" x="298.1" y="55.0" width="13.9" height="120.0"/>
<rect class="f1" x="313.5" y="75.0" width="13.9" height="100.0"/>
<rect class="f1" x="329.0" y="95.0" width="13.9" height="80.0"/>
<rect class="f1" x="344.4" y="115.0" width="13.9" height="60.0"/>
<rect class="f1" x="359.9" y="135.0" width="13.9" height="40.0"/>
<rect class="f1" x="375.3" y="155.0" width="13.9" height="20.0"/>
<path class="c2 thick" d="M220.0,166.1 L223.5,164.1 L226.9,161.6 L230.4,158.9 L233.9,155.6 L237.3,152.0 L240.8,147.9 L244.3,143.3 L247.8,138.3 L251.2,132.9 L254.7,127.0 L258.2,120.9 L261.6,114.4 L265.1,107.8 L268.6,101.1 L272.0,94.5 L275.5,88.0 L279.0,81.7 L282.4,75.9 L285.9,70.6 L289.4,66.0 L292.9,62.2 L296.3,59.2 L299.8,57.2 L303.3,56.2 L306.7,56.2 L310.2,57.2 L313.7,59.2 L317.1,62.2 L320.6,66.0 L324.1,70.6 L327.6,75.9 L331.0,81.7 L334.5,88.0 L338.0,94.5 L341.4,101.1 L344.9,107.8 L348.4,114.4 L351.8,120.9 L355.3,127.0 L358.8,132.9 L362.2,138.3 L365.7,143.3 L369.2,147.9 L372.7,152.0 L376.1,155.6 L379.6,158.9 L383.1,161.6 L386.5,164.1 L390.0,166.1"/>
<text class="ts tc" x="227.7" y="189">2</text>
<text class="ts tc" x="305.0" y="189">7</text>
<text class="ts tc" x="382.3" y="189">12</text>
<text class="tb tc" x="305" y="24">tổng 2 xúc xắc</text>
<text class="ts tc" x="305" y="207">kỳ vọng 7, phương sai 5.83</text>
<line class="ax" x1="420" y1="175" x2="590" y2="175"/>
<rect class="f1" x="420.8" y="174.2" width="6.5" height="0.8"/>
<rect class="f1" x="428.9" y="171.8" width="6.5" height="3.2"/>
<rect class="f1" x="437.0" y="167.1" width="6.5" height="7.9"/>
<rect class="f1" x="445.1" y="159.1" width="6.5" height="15.9"/>
<rect class="f1" x="453.2" y="147.2" width="6.5" height="27.8"/>
<rect class="f1" x="461.3" y="130.5" width="6.5" height="44.5"/>
<rect class="f1" x="469.4" y="111.5" width="6.5" height="63.5"/>
<rect class="f1" x="477.5" y="92.4" width="6.5" height="82.6"/>
<rect class="f1" x="485.6" y="75.7" width="6.5" height="99.3"/>
<rect class="f1" x="493.7" y="63.8" width="6.5" height="111.2"/>
<rect class="f1" x="501.8" y="59.0" width="6.5" height="116.0"/>
<rect class="f1" x="509.8" y="63.8" width="6.5" height="111.2"/>
<rect class="f1" x="517.9" y="75.7" width="6.5" height="99.3"/>
<rect class="f1" x="526.0" y="92.4" width="6.5" height="82.6"/>
<rect class="f1" x="534.1" y="111.5" width="6.5" height="63.5"/>
<rect class="f1" x="542.2" y="130.5" width="6.5" height="44.5"/>
<rect class="f1" x="550.3" y="147.2" width="6.5" height="27.8"/>
<rect class="f1" x="558.4" y="159.1" width="6.5" height="15.9"/>
<rect class="f1" x="566.5" y="167.1" width="6.5" height="7.9"/>
<rect class="f1" x="574.6" y="171.8" width="6.5" height="3.2"/>
<rect class="f1" x="582.7" y="174.2" width="6.5" height="0.8"/>
<path class="c2 thick" d="M420.0,173.9 L423.5,173.4 L426.9,172.8 L430.4,171.8 L433.9,170.6 L437.3,169.0 L440.8,166.9 L444.3,164.2 L447.8,160.9 L451.2,156.9 L454.7,152.0 L458.2,146.4 L461.6,139.9 L465.1,132.5 L468.6,124.5 L472.0,115.9 L475.5,106.9 L479.0,97.8 L482.4,88.8 L485.9,80.2 L489.4,72.5 L492.9,65.8 L496.3,60.5 L499.8,56.9 L503.3,55.0 L506.7,55.0 L510.2,56.9 L513.7,60.5 L517.1,65.8 L520.6,72.5 L524.1,80.2 L527.6,88.8 L531.0,97.8 L534.5,106.9 L538.0,115.9 L541.4,124.5 L544.9,132.5 L548.4,139.9 L551.8,146.4 L555.3,152.0 L558.8,156.9 L562.2,160.9 L565.7,164.2 L569.2,166.9 L572.7,169.0 L576.1,170.6 L579.6,171.8 L583.1,172.8 L586.5,173.4 L590.0,173.9"/>
<text class="ts tc" x="424.0" y="189">4</text>
<text class="ts tc" x="505.0" y="189">14</text>
<text class="ts tc" x="586.0" y="189">24</text>
<text class="tb tc" x="505" y="24">tổng 4 xúc xắc</text>
<text class="ts tc" x="505" y="207">kỳ vọng 14, phương sai 11.67</text>
</svg>
<figcaption>Hình 1. Định lý giới hạn trung tâm với xúc xắc. Một viên xúc xắc cho phân phối phẳng, tổng hai viên cho hình tam giác, và tổng bốn viên đã gần với phân phối Gauss có cùng trung bình và phương sai (đường cong màu cam). Trung bình và phương sai chỉ việc cộng lại (mỗi viên 3.5 và 35/12 ≈ 2.92); chỉ có hình dạng thay đổi, và nó trở thành hình chuông.</figcaption>
</figure>

Trong học máy, đây là lý do gradient của một mini-batch (trung bình của nhiều gradient trên từng mẫu) có nhiễu xấp xỉ Gauss, và vì sao giá trị trước hàm kích hoạt (pre-activation) $$\sum_i w_i x_i$$ của một lớp rộng lúc khởi tạo ngẫu nhiên gần với phân phối Gauss. CLT cần tính độc lập (hoặc phụ thuộc yếu) và phương sai hữu hạn; với các biến có đuôi nặng (heavy-tailed), sự hội tụ diễn ra chậm hoặc không xảy ra.

Tuy vậy, không phải cái gì cũng có phân phối Gauss. Dữ liệu đuôi nặng (thu nhập, chuẩn của gradient, các giá trị activation ngoại lai trong LLM) sinh ra nhiều giá trị cực đoan hơn hẳn so với quy tắc 99.7%, và khi đó một hàm loss bình phương sẽ rất nhạy với các điểm ngoại lai này.

## Phân phối Gauss có entropy cực đại {#the-gaussian-has-maximum-entropy}

Lý do thứ hai liên quan tới giả định. Giả sử bạn chỉ biết tâm và độ phân tán của một đại lượng. Phân phối nào thêm vào ít điều bạn không biết nhất? Đó là phân phối bất định nhất có tâm và độ phân tán như vậy, và đó chính là phân phối Gauss.

<details class="nb-more" markdown="1">
<summary markdown="span">Lập luận bằng phân kỳ KL</summary>

"Bất định nhất" nghĩa là có [[Entropy]] lớn nhất. Chứng minh chỉ mất ba dòng, dùng KL divergence trong [[Cross-Entropy and KL Divergence]], vốn không bao giờ âm. Cho $$p$$ là một hàm mật độ bất kỳ có trung bình $$\mu$$ và phương sai $$\sigma^2$$, và $$g = \mathcal{N}(\mu, \sigma^2)$$. Khi đó

$$
0 \le \mathrm{KL}(p \,\Vert\, g) = \int p \log p \, dx - \int p \log g \, dx = -h(p) + \mathbb{E}_p[-\log g(X)] ,
$$

trong đó $$h(p) = -\int p \log p\, dx$$ là entropy (vi phân). Giờ dùng công thức của $$-\log g$$ từ mục về hằng số chuẩn hóa:

$$
\mathbb{E}_p[-\log g(X)] = \frac{\mathbb{E}_p[(X - \mu)^2]}{2\sigma^2} + \tfrac12 \log(2\pi\sigma^2) = \tfrac12 + \tfrac12 \log(2\pi\sigma^2) = \tfrac12 \log(2\pi e \sigma^2) .
$$

Đại lượng này chỉ phụ thuộc vào phương sai, nên nó như nhau với $$p$$ và với chính $$g$$, và trong trường hợp sau nó bằng $$h(g)$$. Do đó $$h(p) \le h(g) = \tfrac12 \log(2\pi e\sigma^2)$$, dấu bằng chỉ xảy ra khi $$p = g$$. Vì vậy, chọn mô hình nhiễu Gauss là lựa chọn ít áp đặt nhất khi bạn đã cố định mức nhiễu, và đó là một lý do xác đáng để dùng loss sai số bình phương.

</details>

## Vì sao sai số bình phương đến từ phân phối Gauss {#why-squared-error-comes-from-gaussians}

Giả sử một mô hình $$f$$ dự đoán một con số $$y$$ từ đầu vào $$\mathbf{x}$$, và mỗi quan sát bằng dự đoán cộng với nhiễu Gauss: $$y = f(\mathbf{x}) + \varepsilon$$ với $$\varepsilon \sim \mathcal{N}(0, \sigma^2)$$. Ta tìm hàm $$f$$ làm cho giá trị $$y$$ quan sát được có xác suất cao nhất. Việc này gọi là cực đại hóa **likelihood** (hàm hợp lý), và nó tương đương với cực tiểu hóa log-mật độ âm. Với một quan sát, đại lượng đó là

$$
-\log p(y \mid \mathbf{x}) = \frac{(y - f(\mathbf{x}))^2}{2\sigma^2} + \tfrac12 \log(2\pi\sigma^2).
$$

Số hạng thứ hai không phụ thuộc vào $$f$$. Chỉ có sai số bình phương ở số hạng thứ nhất là phụ thuộc, nên cực đại hóa likelihood cũng chính là cực tiểu hóa sai số bình phương. Ta vừa suy ra được hàm loss của [[Linear Regression]]. Bài [[Maximum Likelihood and MAP Estimation]] trình bày chứng minh đầy đủ, kể cả cách ước lượng $$\sigma$$.

## Phân phối Gauss nhiều chiều {#the-multivariate-gaussian}

Phân phối Gauss cũng có thể mô tả nhiều con số cùng lúc, chẳng hạn chiều dài và cân nặng của một con vật. Trong hai chiều, hàm mật độ của nó trông như một ngọn đồi.

Bắt đầu với các cái chuông độc lập dọc theo những trục vuông góc: gộp lại, chúng tạo thành một ngọn đồi hình bầu dục, dài hơn theo một hướng. Rồi xoay ngọn đồi đó. Mọi phân phối Gauss nhiều chiều đều được tạo ra như vậy.

Hai thứ mô tả ngọn đồi: đỉnh của nó ở đâu (vector trung bình $$\boldsymbol\mu$$), và nó trải rộng bao xa theo mỗi hướng (ma trận hiệp phương sai $$\Sigma$$ trong [[Expectation and Variance]]). Với một vector $$\mathbf{x} \in \mathbb{R}^d$$, hàm mật độ là

$$
p(\mathbf{x}) = \frac{1}{\sqrt{(2\pi)^d \det \Sigma}} \exp\!\left( -\tfrac12 (\mathbf{x} - \boldsymbol\mu)^\top \Sigma^{-1} (\mathbf{x} - \boldsymbol\mu) \right).
$$

Nó có hai phần giống như công thức một chiều:

- Số mũ vẫn là bình phương khoảng cách tới trung bình. Trong một chiều, ta chia cho $$\sigma^2$$; ở đây ma trận nghịch đảo $$\Sigma^{-1}$$ làm việc đó.
- Thừa số phía trước vẫn làm cho tổng bằng 1, với định thức $$\det \Sigma$$ thay cho $$\sigma^2$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Dựng công thức trong hai bước</summary>

**Các tọa độ độc lập.** Nếu các $$x_i$$ độc lập với phương sai $$\sigma_i^2$$, hàm mật độ đồng thời là tích của $$d$$ hình chuông một chiều. Các số mũ cộng lại thành $$-\tfrac12 \sum_i (x_i - \mu_i)^2/\sigma_i^2$$, và các hằng số nhân lại thành $$\prod_i \sigma_i \sqrt{2\pi}$$. Đó đúng là công thức ở trên với ma trận đường chéo $$\Sigma = \operatorname{diag}(\sigma_1^2, \dots, \sigma_d^2)$$.

**Mọi ma trận hiệp phương sai đều là một ma trận đường chéo đã xoay.** Ma trận hiệp phương sai là đối xứng nửa xác định dương (xem [[Expectation and Variance]]), nên nó có phân tích trị riêng $$\Sigma = U \Lambda U^\top$$ với các vector riêng trực chuẩn $$\mathbf{u}_i$$ (các cột của $$U$$) và các trị riêng $$\lambda_i \ge 0$$. Giả sử $$\Sigma$$ khả nghịch ($$\lambda_i > 0$$). Đo $$\mathbf{x}$$ trong hệ tọa độ của các vector riêng, $$y_i = \mathbf{u}_i^\top (\mathbf{x} - \boldsymbol\mu)$$. Vì $$\Sigma^{-1} = U \Lambda^{-1} U^\top$$,

$$
(\mathbf{x} - \boldsymbol\mu)^\top \Sigma^{-1} (\mathbf{x} - \boldsymbol\mu) = \mathbf{y}^\top \Lambda^{-1} \mathbf{y} = \sum_{i=1}^{d} \frac{y_i^2}{\lambda_i} .
$$

Trong hệ tọa độ này, phân phối Gauss là tích của các phân phối Gauss một chiều độc lập với phương sai $$\lambda_i$$. Vậy mọi phân phối Gauss nhiều chiều đều là một phân phối Gauss có các trục thẳng hàng với hệ trục tọa độ, rồi được xoay bởi $$U$$.

</details>

Ba điều đọc được từ hình ảnh ngọn đồi:

- **Đường đồng mức là elip** (elipxoit khi nhiều chiều hơn): $$\sum_i y_i^2 / \lambda_i = r^2$$ có các bán trục $$r\sqrt{\lambda_i}$$ dọc theo các [[Eigenvalues and Eigenvectors|vector riêng]] $$\mathbf{u}_i$$.
- **Hằng số chuẩn hóa đo thể tích:** $$\det \Sigma = \prod_i \lambda_i$$, nên $$\sqrt{\det \Sigma} = \prod_i \sqrt{\lambda_i}$$ là tích các độ lệch chuẩn dọc theo các trục, phiên bản nhiều chiều của việc chia cho $$\sigma$$.
- **Số mũ là một khoảng cách.** $$\sqrt{(\mathbf{x} - \boldsymbol\mu)^\top \Sigma^{-1} (\mathbf{x} - \boldsymbol\mu)}$$ là **khoảng cách Mahalanobis**: khoảng cách Euclid sau khi co giãn mỗi trục theo độ lệch chuẩn của nó. Một bước đi theo hướng có phương sai lớn được tính là ngắn hơn (Hình 2).

**Lấy mẫu (reparameterization trick).** Trong một chiều, để lấy một mẫu của $$\mathcal{N}(\mu, \sigma^2)$$, bạn rút $$z$$ từ $$\mathcal{N}(0, 1)$$ rồi tính $$\mu + \sigma z$$: kéo giãn, rồi dịch chuyển. Trong nhiều chiều, một ma trận $$L$$ làm việc kéo giãn:

1. Tìm một ma trận $$L$$ sao cho $$\Sigma = L L^\top$$. Nó đóng vai trò của $$\sigma$$, tức căn bậc hai của phương sai. Một cách làm thông dụng là phân tích Cholesky.
2. Lấy mẫu $$\mathbf{z} \sim \mathcal{N}(\mathbf{0}, I)$$, tức là $$d$$ số độc lập có phân phối chuẩn tắc.
3. Đặt $$\mathbf{x} = \boldsymbol\mu + L\mathbf{z}$$.

Kết quả có đúng ma trận hiệp phương sai cần thiết: $$\mathbb{E}[L\mathbf{z}\mathbf{z}^\top L^\top] = L I L^\top = \Sigma$$.

Cách viết mẫu như vậy, thành một hàm cố định của các tham số và một phần nhiễu riêng, được dùng trong hai mô hình sẽ học ở phần sau. Nhờ nó, [[Autoencoders and VAEs|VAE]] có thể backpropagate xuyên qua bước lấy mẫu. [[Diffusion Models]] dùng cùng dạng này để tạo một mẫu huấn luyện có nhiễu chỉ bằng một dòng, rồi dự đoán phần nhiễu đó; với lịch nhiễu cố định như thường dùng, bước thêm nhiễu không có tham số nào cần học, nên không cần gradient đi qua nó.

**Phân phối biên và phân phối có điều kiện vẫn là Gauss.** Bất kỳ tập con nào của các tọa độ cũng có phân phối Gauss (chỉ cần giữ lại các phần tử tương ứng của $$\boldsymbol\mu$$ và $$\Sigma$$), và một tọa độ khi đã biết các tọa độ còn lại cũng vậy.

Ví dụ, gọi $$X_1$$ là điểm toán và $$X_2$$ là điểm vật lý của một sinh viên. Cả hai có trung bình 60 và phương sai 100, và hiệp phương sai của chúng là 50. Bạn biết một sinh viên được 80 điểm toán. Giờ bạn đoán điểm vật lý là bao nhiêu?

- Dự đoán tốt nhất tăng từ 60 lên $$60 + \frac{50}{100}(80 - 60) = 70$$.
- Phương sai giảm từ 100 xuống $$100 - \frac{50^2}{100} = 75$$, vì bạn đã biết nhiều hơn trước.

Tổng quát, biết $$X_1 = a$$ cho ta

$$
X_2 \mid X_1 = a \;\sim\; \mathcal{N}\!\left( \mu_2 + \frac{\Sigma_{12}}{\Sigma_{11}} (a - \mu_1),\; \Sigma_{22} - \frac{\Sigma_{12}^2}{\Sigma_{11}} \right).
$$

Trung bình dịch chuyển dọc theo một đường thẳng (hệ số góc $$\Sigma_{12}/\Sigma_{11}$$, chính là hệ số góc của [[Linear Regression|hồi quy]]), còn phương sai giảm đi một lượng không phụ thuộc vào $$a$$. Chính tính chất này giúp Kalman filter và Gaussian process tính được ở dạng đóng (closed form).

<figure class="nb-fig">
<svg viewBox="0 0 440 300" width="440" role="img" aria-label="Các đường đồng mức hình elip của một phân phối Gauss 2 chiều với hiệp phương sai [[2,1],[1,2]]; hai điểm có cùng khoảng cách Euclid nhưng khoảng cách Mahalanobis khác nhau">
<line class="ax" x1="30" y1="150" x2="410" y2="150"/>
<line class="ax" x1="220" y1="10" x2="220" y2="290"/>
<text class="ts" x="402" y="164">x₁</text>
<text class="ts" x="226" y="20">x₂</text>
<ellipse class="c1 thin" cx="220" cy="150" rx="138.6" ry="80.0" transform="rotate(-45 220 150)"/>
<ellipse class="c1 thick" cx="220" cy="150" rx="69.3" ry="40.0" transform="rotate(-45 220 150)"/>
<line class="cm dash" x1="122.0" y1="248.0" x2="318.0" y2="52.0"/>
<line class="cm dash" x1="163.4" y1="93.4" x2="276.6" y2="206.6"/>
<text class="ts" x="322.0" y="56.0">λ = 3</text>
<text class="ts" x="129.4" y="91.4">λ = 1</text>
<circle class="c3 thin dash" cx="220" cy="150" r="56.6"/>
<circle class="f2" cx="260" cy="110" r="5"/>
<text class="t" x="269" y="114">A = (1, 1)</text>
<circle class="f3" cx="260" cy="190" r="5"/>
<text class="t" x="269" y="194">B = (1, −1)</text>
<text class="ts" x="12" y="20">đường đồng mức ở khoảng cách</text>
<text class="ts" x="12" y="35">Mahalanobis 1 và 2</text>
<text class="ts" x="12" y="275">đường tròn xanh lá nét đứt:</text>
<text class="ts" x="12" y="290">khoảng cách Euclid √2</text>
</svg>
<figcaption>Hình 2. Một phân phối Gauss 2 chiều với trung bình 0 và Σ = [[2, 1], [1, 2]]. Các đường đồng mức của nó là những elip nằm dọc theo các vector riêng của Σ: nửa bề rộng là √3 theo hướng (1, 1) (trị riêng 3) và 1 theo hướng (1, −1) (trị riêng 1). A và B cách tâm bằng nhau theo khoảng cách Euclid (√2), nhưng A nằm dọc trục dài: khoảng cách Mahalanobis của A là 0.82, so với 1.41 của B, nên A có mật độ xác suất cao gấp khoảng hai lần.</figcaption>
</figure>

### Tính tay một phân phối Gauss 2 chiều {#a-2d-gaussian-by-hand}

<details class="nb-more" markdown="1">
<summary markdown="span">Thử tính tay: các điểm trong Hình 2 cách tâm bao xa?</summary>

Lấy phân phối Gauss trong Hình 2: trung bình $$\mathbf{0}$$, ma trận hiệp phương sai $$\Sigma = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$$: mỗi tọa độ có phương sai 2, và hai tọa độ tương quan dương (hệ số tương quan $$1/2$$).

1. Vector riêng: $$\Sigma (1, 1)^\top = (3, 3)^\top$$ và $$\Sigma (1, -1)^\top = (1, -1)^\top$$, nên $$\lambda = 3$$ theo hướng $$(1, 1)$$ và $$\lambda = 1$$ theo hướng $$(1, -1)$$. Kiểm tra: $$\det \Sigma = 4 - 1 = 3 = 3 \cdot 1$$.
2. Ma trận nghịch đảo: $$\Sigma^{-1} = \tfrac13 \begin{pmatrix} 2 & -1 \\ -1 & 2 \end{pmatrix}$$.
3. Điểm $$A = (1, 1)$$: $$A^\top \Sigma^{-1} A = \tfrac13 (2 - 1 - 1 + 2) = \tfrac23$$, khoảng cách Mahalanobis $$\approx 0.82$$. Điểm $$B = (1, -1)$$: $$\tfrac13 (2 + 1 + 1 + 2) = 2$$, khoảng cách $$\approx 1.41$$.
4. Mật độ: $$p(\mathbf{x}) = e^{-q/2} / (2\pi\sqrt{3})$$ với $$q$$ là dạng toàn phương, nên $$p(A) \approx 0.0658$$ và $$p(B) \approx 0.0338$$, tỉ số là $$e^{2/3} \approx 1.95$$. Cùng khoảng cách Euclid nhưng mật độ gấp đôi, vì $$A$$ nằm dọc theo hướng mà dữ liệu biến thiên nhiều.
5. Lấy điều kiện: nếu biết $$X_1 = 2$$, thì $$X_2 \mid X_1 = 2 \sim \mathcal{N}\big(\tfrac12 \cdot 2,\ 2 - \tfrac12\big) = \mathcal{N}(1, 1.5)$$. Nhờ tương quan, dự đoán của ta cho $$X_2$$ dịch từ 0 sang 1 và phương sai của nó giảm từ 2 xuống 1.5.

</details>

### Kiểm tra các quy tắc trên số đo thật {#checking-the-rules-on-real-measurements}

Dữ liệu thật tuân theo các quy tắc này tốt đến đâu? Hình 3 khớp các phân phối Gauss với số đo của chim cánh cụt rồi đếm. Trong hai chiều, tỉ lệ điểm nằm trong khoảng cách Mahalanobis $$r$$ phải là $$1 - e^{-r^2/2}$$ (39%, 86% và 99% với $$r = 1, 2, 3$$), nhỏ hơn bộ 68–95–99.7 của một chiều vì có tới hai hướng để lệch ra xa.

<figure class="nb-fig">
<img src="/assets/img/notebook/gaussian-distribution-penguins.png" alt="Ba hình con. a: histogram chiều dài vây của 151 con chim cánh cụt Adelie với một phân phối Gauss được khớp có trung bình 190.0 mm và độ lệch chuẩn 6.5 mm, cùng các dải một, hai và ba sigma được tô màu; 70.9%, 96.0% và 99.3% số chim nằm trong các dải đó. b: biểu đồ Q-Q của chiều dài vây đã chuẩn hóa theo các phân vị Gauss; các điểm của loài Adelie nằm trên đường chéo, còn 342 con chim cánh cụt của cả ba loài tạo thành hình chữ S lệch khỏi đường chéo. c: biểu đồ phân tán chiều dài mỏ theo độ dày mỏ của chim cánh cụt Adelie, cùng các elip của phân phối Gauss 2 chiều được khớp ở khoảng cách Mahalanobis 1, 2 và 3, chứa 36%, 88% và 99% số chim." loading="lazy">
<figcaption>Hình 3. Số đo thật có đi theo hình chuông không? (a) Chiều dài cánh của một loài chim cánh cụt thì có: 71%, 96% và 99% số chim nằm trong 1, 2 và 3 σ. (b) Một loài nằm đúng trên đường chéo; ba loài trộn lẫn thì không. (c) Trong hai chiều, các elip chứa đúng tỉ lệ chim như dự kiến. <a href="#figure-3-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Gorman, Williams và Fraser (2014), chim cánh cụt quần đảo Palmer, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Phân phối Gauss trong học máy {#gaussians-across-ml}

- [[Gaussian Mixture Models and EM]] mô hình hóa dữ liệu bằng một tổng có trọng số của nhiều phân phối Gauss.
- [[Autoencoders and VAEs]] dùng tiên nghiệm Gauss cho mã ẩn (latent code) và reparameterization trick $$\mathbf{z} = \boldsymbol\mu + \sigma \boldsymbol\varepsilon$$.
- [[Diffusion Models]] thêm nhiễu Gauss từng bước một và học cách loại bỏ nó.
- [[Initialization and Normalization]]: trọng số thường được khởi tạo từ $$\mathcal{N}(0, \sigma^2)$$ với $$\sigma^2 \propto 1/\text{fan-in}$$.
- [[Maximum Likelihood and MAP Estimation|Ước lượng MAP]]: một tiên nghiệm Gauss trên trọng số cho ra chính quy hóa L2 (weight decay).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tuổi thọ của một loại pin có phân phối $$\mathcal{N}(500, 20^2)$$ giờ. Khoảng bao nhiêu phần trăm pin dùng được từ 480 đến 520 giờ, và bao nhiêu phần trăm hỏng trước 460 giờ?</summary>

Từ 480 đến 520 là $$\mu \pm 1\sigma$$: khoảng 68%. Mốc 460 giờ có z-score $$(460 - 500)/20 = -2$$, và do tính đối xứng $$P(Z < -2) = (1 - 0.954)/2 \approx 2.3\%$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">$$X \sim \mathcal{N}(1, 4)$$ và $$Y \sim \mathcal{N}(2, 9)$$ độc lập. $$X - Y$$ có phân phối gì?</summary>

$$\mathcal{N}(1 - 2,\ 4 + 9) = \mathcal{N}(-1, 13)$$. Nó vẫn đúng là phân phối Gauss; kỳ vọng trừ nhau, nhưng phương sai thì cộng lại, vì $$(-1)^2 = 1$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn muốn lấy mẫu từ $$\mathcal{N}(0, 4)$$ và viết `torch.normal(0.0, 4.0, size=(1000,))`. Độ phân tán bạn thực sự nhận được là bao nhiêu?</summary>

`torch.normal` nhận độ lệch chuẩn, nên bạn được độ lệch chuẩn 4, tức phương sai 16: gấp bốn lần phương sai mong muốn. $$\mathcal{N}(0, 4)$$ nghĩa là phương sai 4, nên lời gọi phải dùng 2.0.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đầu ra hồi quy dự đoán cả trung bình $$\mu$$ lẫn độ lệch chuẩn $$\sigma$$ và được huấn luyện bằng negative log-likelihood của phân phối Gauss. Vì sao phải giữ số hạng $$\log \sigma$$ trong loss?</summary>

Bỏ nó đi thì loss chỉ còn $$(y - \mu)^2 / (2\sigma^2)$$, và mô hình có thể đẩy loss về 0 bằng cách cho $$\sigma$$ thật lớn, coi như điểm nào cũng ổn. Số hạng $$\log \sigma$$, đến từ hằng số chuẩn hóa, phạt $$\sigma$$ lớn, và điểm cân bằng cho $$\sigma^2$$ bằng đúng sai số bình phương (xem [Hằng số chuẩn hóa làm gì](#what-the-normalizing-constant-does)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">$$(X_1, X_2)$$ có phân phối Gauss với trung bình $$\mathbf{0}$$ và ma trận hiệp phương sai $$\begin{pmatrix} 4 & 2 \\ 2 & 3 \end{pmatrix}$$. Khi biết $$X_1 = 2$$, $$X_2$$ có phân phối gì?</summary>

$$\mathcal{N}\big(\tfrac{2}{4} \cdot 2,\ 3 - \tfrac{2^2}{4}\big) = \mathcal{N}(1, 2)$$. Tương quan dời dự đoán tốt nhất từ 0 sang 1, và phương sai giảm từ 3 xuống 2, một lượng không phụ thuộc vào giá trị quan sát được.

</details>

## Tìm hiểu thêm {#learn-more}

- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): phần về phân phối chuẩn (và định lý giới hạn trung tâm).
- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 6, mục 6.5 (Gaussian Distribution) — phân phối biên, phân phối có điều kiện, tổng và các phép biến đổi tuyến tính.
- [Deep Learning book](https://www.deeplearningbook.org/): chương 3, mục 3.9.3 (Gaussian Distribution).
- [CS229](https://cs229.stanford.edu/main_notes.pdf): bộ bài giảng chính, phần diễn giải xác suất của bình phương tối thiểu (least squares, chương 1) và Gaussian discriminant analysis.

<div class="nb-fignote" id="figure-3-numbers" markdown="1">

**Hình 3: toàn bộ số đo.** Khớp phân phối Gauss với số đo thật. (a) Chiều dài vây của 151 con chim cánh cụt Adelie với phân phối được khớp N(190.0, 6.5²). Các dải ±1σ, ±2σ và ±3σ chứa 70.9%, 96.0% và 99.3% số chim, gần với 68.3%, 95.4% và 99.7%.

(b) Biểu đồ Q-Q sắp xếp các điểm z rồi vẽ chúng theo các phân vị mà một mẫu Gauss cùng kích thước sẽ có: dữ liệu Gauss nằm trên đường chéo. Dữ liệu của một loài thì đúng như vậy (các bậc thang là do chiều dài được ghi theo milimét tròn). Gộp cả ba loài, 342 con, cho ra hình chữ S với đuôi ngắn: hỗn hợp của ba hình chuông không phải là một hình chuông.

(c) Phân phối Gauss 2 chiều được khớp với chiều dài và độ dày mỏ của loài Adelie (hệ số tương quan 0.39). Các elip ở khoảng cách Mahalanobis 1, 2 và 3 chứa 36%, 88% và 99% số chim, so với 39%, 86% và 99% của một phân phối Gauss chính xác. Trong một nhóm được xác định rõ, phân phối Gauss mô tả dữ liệu tốt; khi trộn nhiều nhóm thì không.

</div>
