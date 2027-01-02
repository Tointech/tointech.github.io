---
title: Mutual Information
subtitle: "Thông tin tương hỗ"
updated: 2027-01-02
order: 3
tags: [information-theory]
---

> **Vì sao quan trọng?** Thông tin tương hỗ (mutual information) đo việc biết một biến cho bạn biết bao nhiêu về một biến khác, tính bằng bit. Hệ số tương quan chỉ tìm ra sự phụ thuộc theo một đường thẳng; thông tin tương hỗ tìm ra mọi kiểu phụ thuộc. Nó được dùng để chọn câu hỏi trong một cây quyết định, để chọn những biến đầu vào đáng giữ lại, và để huấn luyện các mạng nhận ra hai đầu vào nào thuộc về nhau, như một bức ảnh và chú thích của nó.

**Cần biết trước:** [[Entropy]] · [[Cross-Entropy and KL Divergence]] · [[Bayes' Theorem]]<br>**Đọc tiếp:** [[Decision Trees and Ensembles]] · [[Contrastive Learning]]
{: .nb-path}

Có những thứ cho ta biết điều gì đó về nhau. Mây đen cho bạn biết đôi điều về cơn mưa; màu đôi tất của bạn thì không. **Thông tin tương hỗ** (mutual information) biến điều này thành một con số: trung bình, độ bất định của bạn về thứ này giảm đi bao nhiêu khi bạn thấy thứ kia. Nếu hai thứ không liên quan gì đến nhau, nó bằng 0.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/mutual-information.svg" alt="" width="120" height="84">
<div markdown="1">

**Căn phòng không cửa sổ.** Bạn ngồi trong một căn phòng không có cửa sổ và thấy người ta bước vào, vài người mang ô. Một chiếc ô cho bạn biết bao nhiêu về thời tiết? Và ở một thành phố như thế nào thì nó không cho biết gì cả?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="mutual" data-config='{}'></div>
<figcaption>Bấm nút để chạy. Hình vuông được chia theo thời tiết (các hàng) và theo việc có mang ô hay không (xanh dương). Tính chung, tỉ lệ mang ô luôn là 31%. Thanh bên phải cho biết bao nhiêu phần bất định về thời tiết biến mất khi bạn thấy có ô hoặc không có ô.</figcaption>
</figure>

Bạn thấy gì?

- **Hai hàng chia như nhau: không có thông tin.** Nếu người ta mang ô vào ngày mưa và ngày khô ráo thường xuyên như nhau, chiếc ô không nói lên điều gì.
- **Chia khác nhau: có thông tin.** Với các con số dùng trong bài này, trời mưa 30% số ngày. Có ô trong 31% số ngày, và vừa mưa vừa có ô trong 24% số ngày. Vậy khi bạn thấy một chiếc ô, khả năng mưa là $$0.24/0.31 \approx 77\%$$.
- **Phần xanh lá chính là thông tin tương hỗ.** Trong trường hợp này nó là 0.348 trong số 0.881 bit bất định về thời tiết, khoảng 40%.

Bảng số và phép tính nằm [ở bên dưới](#weather-and-umbrellas-in-bits). Trước hết: vì sao không dùng luôn hệ số tương quan?

## Hệ số tương quan bỏ sót sự phụ thuộc {#correlation-misses-dependence}

Cho $$X$$ nhận giá trị $$-1$$, $$0$$ hoặc $$1$$ với xác suất bằng nhau, và $$Y = X^2$$. Biết $$X$$ là biết chính xác $$Y$$. Thế nhưng hệ số tương quan của chúng bằng 0. Trung bình là $$\mathbb{E}[X] = 0$$, và vì $$X^3$$ cũng bằng $$-1$$, $$0$$ hoặc $$1$$, nên $$\mathbb{E}[XY] = \mathbb{E}[X^3] = 0$$. Vậy hiệp phương sai $$\mathrm{Cov}(X, Y) = \mathbb{E}[XY] - \mathbb{E}[X]\,\mathbb{E}[Y]$$ bằng 0 ([[Expectation and Variance]]). Hệ số tương quan hỏi xem $$Y$$ có xu hướng tăng, hay giảm, theo một đường thẳng khi $$X$$ tăng không. Ở đây $$Y$$ giảm trước rồi tăng, và hai phần triệt tiêu nhau.

Hình 1 cho thấy điều tương tự với các hình dạng khác. Mỗi ô cho hai điểm số. Điểm thứ nhất là r, hệ số tương quan thông thường (còn gọi là r của Pearson). Điểm thứ hai là MIC, một điểm số từ 0 đến 1 xây dựng từ thông tin tương hỗ. Ở sáu ô đầu của hàng dưới cùng (một đường cong hình chữ W, hai hình vuông xoay, một parabol, một chữ X và một đường tròn), hai biến phụ thuộc nhau, vậy mà r xấp xỉ bằng 0. MIC đạt ít nhất 0.2 ở cả sáu ô, trong khi hai biến không liên quan (đám mây tròn ở hàng trên) chỉ được 0.1. Ô cuối cùng thì khác. Nó có bốn cụm, nhưng dù x bằng bao nhiêu, y vẫn rơi vào cụm trên hay cụm dưới với cùng khả năng như nhau. Vậy x và y độc lập, và điểm thấp là đáp án đúng.

<figure class="nb-fig">
<img src="/assets/img/notebook/mutual-information-correlation-vs-mic.png" alt="Hai mươi mốt biểu đồ điểm nhỏ xếp thành ba hàng, mỗi biểu đồ có tiêu đề ghi r Pearson và MIC. Hàng trên: các đám mây Gauss với r từ 1 đến −1, trong đó MIC giảm từ 1.0 xuống 0.1 rồi tăng lại. Hàng giữa: các đường thẳng hoàn hảo với độ dốc khác nhau, MIC bằng 1.0 cho tất cả trừ đường nằm ngang. Hàng dưới: một đường cong hình chữ W, hai hình vuông xoay, một parabol, một chữ X, một đường tròn và bốn cụm, tất cả có r trong khoảng −0.0 đến 0.1; MIC lần lượt là 0.8, 0.2, 0.2, 0.4, 0.4, 0.6 và 0.1." width="680" loading="lazy">
<figcaption>Hình 1. Hệ số tương quan Pearson r so với hệ số thông tin cực đại (maximal information coefficient, MIC, một điểm số thông tin tương hỗ đã chuẩn hóa về khoảng 0 đến 1) trên 21 tập dữ liệu tổng hợp. Hàng trên: với các đám mây Gauss, cả hai điểm số đều cao khi các điểm nằm sát một đường thẳng và thấp khi chúng tạo thành một đám mây tròn. Hàng dưới: r gần bằng 0 với mọi hình, trong khi MIC đạt 0.8 với đường cong chữ W và 0.6 với đường tròn, vì biết x thực sự giúp thu hẹp các giá trị có thể của y. Với bốn cụm thì không, và MIC chỉ là 0.1, thấp như đám mây tròn ở hàng trên.
<span class="nb-credit">Nguồn: Kevin P. Murphy (2022), <a href="https://probml.github.io/pml-book/book1.html">Probabilistic Machine Learning: An Introduction</a>, Fig. 6.6. File hình theo giấy phép MIT (probml/pml-book).</span></figcaption>
</figure>

Ta muốn có một thước đo bằng 0 đúng khi các biến độc lập, và càng lớn khi một biến cho biết càng nhiều về biến kia, bất kể mối quan hệ có hình dạng gì. Có thể dựng một thước đo như vậy từ [[Entropy]], tức độ bất ngờ trung bình của một phân phối.

## Thông tin là độ bất định được giảm bớt {#information-as-reduced-uncertainty}

$$H(X)$$ là độ bất định về $$X$$ trước khi bạn nhìn vào bất cứ thứ gì. $$H(X \mid Y)$$, entropy có điều kiện, là độ bất định còn lại sau khi bạn thấy $$Y$$, lấy trung bình theo các giá trị của $$Y$$. **Thông tin tương hỗ** là hiệu của hai đại lượng này:

$$
I(X; Y) = H(X) - H(X \mid Y) .
$$

Nó cho biết trung bình độ bất định của bạn về $$X$$ giảm bao nhiêu bit (với $$\log_2$$; nat với $$\ln$$) khi bạn thấy $$Y$$.

Phần tiếp theo cho thấy có thể đổi chỗ $$X$$ và $$Y$$, nên $$I(X; Y)$$ cũng bằng $$H(Y) - H(Y \mid X)$$. Hãy dùng điều này cho ví dụ parabol. $$Y = X^2$$ bằng 0 với xác suất $$\tfrac13$$ và bằng 1 với xác suất $$\tfrac23$$, nên $$H(Y) = -\tfrac13 \log_2 \tfrac13 - \tfrac23 \log_2 \tfrac23 \approx 0.918$$ bit. Khi biết $$X$$ thì bạn biết $$Y$$, nên $$H(Y \mid X) = 0$$. Vậy $$I(X; Y) = 0.918$$ bit: $$X$$ xóa hết độ bất định về $$Y$$, dù hệ số tương quan bằng 0.

### Nó có tính đối xứng {#it-is-symmetric}

Định nghĩa hỏi $$Y$$ nói gì về $$X$$. Hỏi theo chiều ngược lại, $$X$$ nói gì về $$Y$$, bạn được cùng một con số.

Để thấy vì sao, hãy dùng quy tắc chuỗi cho entropy ([[Entropy]]) theo cả hai chiều:

$$
H(X, Y) = H(X) + H(Y \mid X) = H(Y) + H(X \mid Y) .
$$

Sắp xếp lại đẳng thức thứ hai:

$$
H(X) - H(X \mid Y) = H(Y) - H(Y \mid X) .
$$

Vậy $$I(X; Y) = I(Y; X)$$: tính trung bình, $$Y$$ cho bạn biết về $$X$$ nhiều đúng bằng $$X$$ cho bạn biết về $$Y$$. Còn có một dạng thứ ba. Quy tắc chuỗi cho $$H(X \mid Y) = H(X, Y) - H(Y)$$. Thay vào định nghĩa $$H(X) - H(X \mid Y)$$:

$$
I(X; Y) = H(X) + H(Y) - H(X, Y),
$$

Nói bằng lời: cộng độ bất định của $$X$$ và của $$Y$$, rồi trừ đi độ bất định của cả cặp. Phần chung của hai biến đã được đếm hai lần trong tổng, nên nó chính là phần còn lại. Hình 2 bên dưới thể hiện điều này bằng hai đường tròn chồng lên nhau.

## Thời tiết và chiếc ô, tính bằng bit {#weather-and-umbrellas-in-bits}

Lấy bảng phân phối đồng thời của thời tiết $$W$$ và chiếc ô $$U$$ đã dùng trong [[Random Variables and Distributions]] và [[Entropy]]:

| | mang ô | không mang ô | tổng |
|---|---|---|---|
| mưa | 0.24 | 0.06 | 0.30 |
| khô ráo | 0.07 | 0.63 | 0.70 |
| tổng | 0.31 | 0.69 | 1 |

Bài [[Entropy]] đã tính độ bất định về thời tiết: $$H(W) = 0.881$$ bit trước khi bạn nhìn xem có ô hay không, và trung bình $$H(W \mid U) = 0.533$$ bit sau đó. Vậy

$$
I(W; U) = 0.881 - 0.533 = 0.348 \text{ bits} .
$$

<details class="nb-more" markdown="1">
<summary markdown="span">Thử tính: bắt đầu từ chiếc ô, bạn có ra cùng con số đó không?</summary>

Bây giờ kiểm tra tính đối xứng từ phía bên kia. $$H(U) = H_2(0.31) = 0.893$$ bit. Khi trời mưa, xác suất mang ô là $$0.24/0.30 = 0.8$$; khi trời khô ráo, xác suất đó là $$0.07/0.70 = 0.1$$. Vậy

$$
H(U \mid W) = 0.30 \cdot H_2(0.8) + 0.70 \cdot H_2(0.1) = 0.30 \cdot 0.722 + 0.70 \cdot 0.469 = 0.545 \text{ bits},
$$

và $$H(U) - H(U \mid W) = 0.893 - 0.545 = 0.348$$ bit. ✓ Ở đây $$H_2(q) = -q\log_2 q - (1 - q)\log_2(1 - q)$$ là entropy nhị phân. Cuối cùng, $$H(W) + H(U) - H(W, U) = 0.881 + 0.893 - 1.426 = 0.348$$, với $$H(W, U) = 1.426$$ là entropy của bốn ô trong bảng.

</details>

<figure class="nb-fig">
<svg viewBox="0 0 520 280" width="520" role="img" aria-label="Biểu đồ Venn: hai đường tròn chồng lên nhau H(X) và H(Y); phần giao là thông tin tương hỗ, phần còn lại của mỗi đường tròn là một entropy có điều kiện, phần hợp là entropy đồng thời">
<circle class="f1" fill-opacity="0.18" cx="200" cy="140" r="100"/>
<circle class="f2" fill-opacity="0.18" cx="320" cy="140" r="100"/>
<circle class="c1 thick" cx="200" cy="140" r="100"/>
<circle class="c2 thick" cx="320" cy="140" r="100"/>
<text class="tb tc" x="150" y="134">H(W ∣ U)</text>
<text class="ts tc" x="150" y="152">0.533</text>
<text class="tb tc" x="260" y="134">I(W; U)</text>
<text class="ts tc" x="260" y="152">0.348</text>
<text class="tb tc" x="370" y="134">H(U ∣ W)</text>
<text class="ts tc" x="370" y="152">0.545</text>
<text class="t tc" x="150" y="28">H(W) = 0.881</text>
<text class="t tc" x="370" y="28">H(U) = 0.893</text>
<line class="ax" x1="100" y1="262" x2="420" y2="262"/>
<line class="ax" x1="100" y1="256" x2="100" y2="268"/>
<line class="ax" x1="420" y1="256" x2="420" y2="268"/>
<text class="t tc" x="260" y="256">H(W, U) = 1.426 bit</text>
</svg>
<figcaption>Hình 2. Biểu đồ thông tin cho thời tiết W và chiếc ô U, tính bằng bit. Mỗi đường tròn là một entropy; phần giao là thông tin tương hỗ I(W; U) = 0.348; các phần nằm ngoài phần giao là các entropy có điều kiện; phần hợp là entropy đồng thời 1.426. Ví dụ, đường tròn bên trái có diện tích 0.881 = 0.533 + 0.348. (Với ba biến, một hình như thế có thể cần diện tích âm, nên nó chỉ dùng được cho hai biến.)</figcaption>
</figure>

## Thông tin tương hỗ là một KL divergence {#mutual-information-is-a-kl-divergence}

Có một cách thứ hai để nhìn cùng con số này. Nếu $$X$$ và $$Y$$ độc lập thì xác suất của mỗi cặp sẽ bằng tích $$p(x)\,p(y)$$ của hai xác suất riêng (xác suất biên). Thông tin tương hỗ đo xem phân phối đồng thời thật $$p(x, y)$$ cách xa tích này bao nhiêu, bằng KL divergence trong bài [[Cross-Entropy and KL Divergence]]:

$$
I(X; Y) = \mathrm{KL}\big(p(x, y) \,\Vert\, p(x)\, p(y)\big) = \sum_{x, y} p(x, y) \log \frac{p(x, y)}{p(x)\, p(y)} .
$$

Trong hình ở đầu bài, điều này so sánh hình vuông hiện tại với hình vuông có hai hàng được chia ở cùng một chỗ, tức hình mà chiếc ô không nói lên điều gì.

**Bảng chiếc ô, từng ô một.** Nếu độc lập thì các ô sẽ là $$0.30 \cdot 0.31 = 0.093$$, $$0.30 \cdot 0.69 = 0.207$$, $$0.70 \cdot 0.31 = 0.217$$ và $$0.70 \cdot 0.69 = 0.483$$. Mỗi ô đóng góp $$p \log_2(p / p_{\text{indep}})$$, trong đó $$p$$ là xác suất thật và $$p_{\text{indep}}$$ là xác suất nếu độc lập. Với ô mưa và mang ô, ta được $$0.24 \log_2(0.24/0.093) \approx 0.24 \cdot 1.368 \approx 0.328$$. Cả bốn ô:

| ô | p | nếu độc lập | đóng góp (bit) |
|---|---|---|---|
| mưa, mang ô | 0.24 | 0.093 | +0.328 |
| mưa, không mang ô | 0.06 | 0.207 | −0.107 |
| khô ráo, mang ô | 0.07 | 0.217 | −0.114 |
| khô ráo, không mang ô | 0.63 | 0.483 | +0.241 |

Tổng của chúng là $$0.348$$ bit. Đây đúng là con số lúc trước. Ở hai ô trong bảng, việc mang ô và thời tiết khớp với nhau (mưa và mang ô, khô ráo và không mang ô). Chúng xuất hiện nhiều hơn mức độc lập dự đoán, nên số hạng của chúng dương. Hai ô còn lại xuất hiện ít hơn, nên số hạng của chúng âm.

**Chứng minh.** Hai định nghĩa này luôn cho cùng kết quả. Bắt đầu từ $$H(X) - H(X \mid Y)$$ và viết cả hai dưới dạng kỳ vọng theo phân phối đồng thời:

$$
H(X) - H(X \mid Y) = \mathbb{E}\big[-\log p(X)\big] - \mathbb{E}\big[-\log p(X \mid Y)\big] = \mathbb{E}\left[\log \frac{p(X \mid Y)}{p(X)}\right] .
$$

Nhân cả tử và mẫu bên trong log với $$p(Y)$$ và dùng $$p(x \mid y)\, p(y) = p(x, y)$$:

$$
= \mathbb{E}\left[\log \frac{p(X, Y)}{p(X)\, p(Y)}\right] = \mathrm{KL}\big(p(x, y) \,\Vert\, p(x)\, p(y)\big) .
$$

Từ đây và từ các tính chất của [[KL Divergence]] suy ra ba điều.

- $$I(X; Y) \ge 0$$, vì KL không bao giờ âm. Điều này cũng có nghĩa là $$H(X \mid Y) \le H(X)$$: *tính trung bình*, biết $$Y$$ không bao giờ làm tăng độ bất định về $$X$$. (Một quan sát cụ thể thì có thể. Nếu trời tối sầm làm khả năng mưa tăng từ 10% lên 50%, bạn kém chắc chắn hơn trước.)
- $$I(X; Y) = 0$$ đúng khi $$p(x, y) = p(x)\, p(y)$$ ở mọi nơi, tức là khi $$X$$ và $$Y$$ độc lập. Đây chính là tính chất mà hệ số tương quan không có.
- Tỉ số log $$\log \frac{p(x, y)}{p(x) p(y)}$$ cho một cặp giá trị cụ thể là **thông tin tương hỗ theo điểm** (pointwise mutual information, PMI). Thông tin tương hỗ là trung bình của nó trên mọi cặp. PMI của một cặp riêng lẻ có thể âm, như ở hai ô có số hạng âm trong bảng, nhưng trung bình thì không thể âm.

## Những tính chất nên biết {#properties-worth-knowing}

- **Chặn trên và chặn dưới.** $$0 \le I(X; Y) \le \min\big(H(X), H(Y)\big)$$ với các biến rời rạc. Chặn trên đúng vì $$I$$ bằng $$H(X)$$ trừ đi một entropy có điều kiện, vốn không thể âm, và tương tự với $$H(Y)$$. Vậy không gì có thể cho bạn biết về $$X$$ nhiều hơn độ bất định bạn đã có. Chỉ chính $$X$$ mới luôn cho bạn biết tất cả: $$I(X; X) = H(X)$$.
- **Tính bất biến.** Nếu bạn đổi tên các giá trị của $$X$$ hoặc $$Y$$, sao cho các giá trị khác nhau vẫn có tên khác nhau, $$I$$ không thay đổi. Ví dụ, nhiệt độ tính bằng độ C cho bạn biết đúng bằng cùng nhiệt độ đó tính bằng độ F.
- **Bất đẳng thức xử lý dữ liệu** (data processing inequality). Nếu $$Z$$ chỉ được tính từ $$Y$$, không nhìn vào $$X$$, thì $$I(X; Z) \le I(X; Y)$$. Tình huống này gọi là một chuỗi Markov và viết là $$X \to Y \to Z$$. Gọi $$X$$ là nhãn của một bức ảnh (mèo hoặc chó), $$Y$$ là bức ảnh, và $$Z$$ là các con số mà một mạng tính ra từ nó. Các con số này không thể chứa nhiều thông tin về nhãn hơn bức ảnh. Mỗi lớp (layer) của mạng chỉ có thể giữ nguyên thông tin này hoặc làm mất bớt.
- **Biến liên tục.** Thay tổng bằng tích phân. Entropy của một mật độ có thể âm và phụ thuộc vào đơn vị ([[Entropy]]), nhưng thông tin tương hỗ không thể âm và không phụ thuộc vào đơn vị. Nếu $$X$$ và $$Y$$ có phân phối [[Gaussian]] đồng thời với hệ số tương quan $$\rho$$ thì

$$
I(X; Y) = -\tfrac12 \log\big(1 - \rho^2\big),
$$

bằng $$0$$ tại $$\rho = 0$$ và tăng không giới hạn khi $$\lvert\rho\rvert \to 1$$. Tại $$\rho = 0.9$$ nó bằng $$-\tfrac12 \log_2(1 - 0.81) = -\tfrac12 \log_2 0.19 \approx 1.20$$ bit. Vậy với phân phối Gauss, bạn có thể tính thông tin tương hỗ chỉ từ hệ số tương quan. Với các phân phối khác thì không, như ví dụ parabol đã cho thấy.

### Thông tin tương hỗ có điều kiện và quy tắc chuỗi {#conditional-mutual-information-and-the-chain-rule}

Khi đã biết $$Z$$, $$Y$$ còn cho bạn biết bao nhiêu về $$X$$? Đó là **thông tin tương hỗ có điều kiện** (conditional mutual information). Nó vẫn là hiệu như trước, chỉ khác là $$Z$$ đã biết trong cả hai số hạng:

$$
I(X; Y \mid Z) = H(X \mid Z) - H(X \mid Y, Z) .
$$

Biết $$Z$$ có thể làm thông tin giảm đi hoặc tăng lên:

- **Giảm đi.** Hai người chỉ mang ô vì trời mưa. Thấy ô của người này cho bạn biết đôi điều về ô của người kia. Khi đã biết thời tiết, nó không cho biết thêm gì nữa.
- **Tăng lên.** Cho $$X$$ và $$Y$$ là hai lần tung đồng xu cân đối, còn $$Z$$ cho biết chúng có khác nhau hay không. Chỉ một mình $$Y$$ thì không nói gì về $$X$$, nên $$I(X; Y) = 0$$. Giờ giả sử bạn biết chúng khác nhau. Bạn vẫn chưa biết gì về $$X$$, nên $$H(X \mid Z) = 1$$ bit. Nhưng nếu sau đó bạn thấy $$Y$$ là ngửa thì $$X$$ phải là sấp, nên $$H(X \mid Y, Z) = 0$$. Vậy $$I(X; Y \mid Z) = 1$$ bit.

Trường hợp thứ hai quan trọng khi bạn chọn những biến đầu vào (đặc trưng) nào để giữ lại cho một mô hình. Giả sử nhãn là $$Z$$, tức hai đồng xu có khác nhau không, và các đặc trưng là $$X$$ và $$Y$$. Mỗi đặc trưng riêng lẻ có thông tin tương hỗ với nhãn bằng 0, nên một phương pháp chấm điểm từng đặc trưng một sẽ bỏ cả hai. Nhưng khi đi cùng nhau, chúng xác định được nhãn.

**Quy tắc chuỗi.** Những gì $$Y$$ và $$Z$$ cùng cho bạn biết bằng những gì biến thứ nhất cho biết, cộng với phần biến thứ hai bổ sung. Bạn có thể nhìn biến nào trước cũng được:

$$
I(X; Y, Z) = I(X; Z) + I(X; Y \mid Z) = I(X; Y) + I(X; Z \mid Y) .
$$

**Vì sao xử lý dữ liệu không thể thêm thông tin.** Quy tắc chuỗi cũng chứng minh được bất đẳng thức xử lý dữ liệu trong danh sách ở trên:

1. Nếu $$Z$$ chỉ được tính từ $$Y$$ thì khi đã biết $$Y$$, việc thấy $$Z$$ không cho biết thêm gì mới về $$X$$: $$I(X; Z \mid Y) = 0$$.
2. Khi đó hai cách khai triển ở trên cho $$I(X; Y) = I(X; Z) + I(X; Y \mid Z)$$.
3. Số hạng cuối không bao giờ âm, nên $$I(X; Y) \ge I(X; Z)$$.

## Độ lợi thông tin trong decision tree {#information-gain-in-decision-trees}

Một [[Decision Trees and Ensembles|decision tree]] (cây quyết định) dự đoán một nhãn, ví dụ "sẽ trả được khoản vay" hay không, bằng cách hỏi lần lượt từng câu hỏi về một mẫu. Khi huấn luyện, mỗi điểm đặt câu hỏi, gọi là một nút, chứa một số mẫu huấn luyện. Câu hỏi chia các mẫu này thành những nhóm, gọi là các nút con. Cây chọn câu hỏi có **độ lợi thông tin** (information gain) lớn nhất, tức mức giảm entropy của nhãn. Ở đây $$n$$ là số mẫu tại nút và $$n_c$$ là số mẫu ở nút con $$c$$:

$$
\text{gain} = H(\text{label}) - \sum_{\text{children } c} \frac{n_c}{n}\, H(\text{label in } c) .
$$

Tổng ở đây là entropy trung bình của các nút con, có trọng số theo kích thước của chúng. Đó chính là entropy có điều kiện $$H(\text{label} \mid \text{split})$$, trong đó xác suất là tỉ lệ của các mẫu tại nút. Vậy độ lợi thông tin là thông tin tương hỗ $$I(\text{split}; \text{label})$$.

**Ví dụ.** Một nút chứa 10 mẫu, 5 dương và 5 âm: $$H = 1$$ bit. Một cách tách đưa 5 mẫu sang trái (4 dương, 1 âm) và 5 mẫu sang phải (1 dương, 4 âm). Ở cả hai nút con, 4 trong 5 mẫu có cùng nhãn, nên mỗi nút có entropy $$H_2(0.8) = -0.8 \log_2 0.8 - 0.2 \log_2 0.2 = 0.722$$ bit. Độ lợi là $$1 - 0.722 = 0.278$$ bit. Một cách tách hoàn hảo sẽ được trọn 1 bit; một cách tách vô dụng, khi các nút con vẫn giữ tỉ lệ 50/50, được 0.

Độ lợi thông tin có một điểm yếu đã biết. Giả sử một trong các đặc trưng là mã số khách hàng. Chia theo nó thì mỗi mẫu nằm trong một nhóm riêng, nơi nhãn là chắc chắn, nên độ lợi lớn nhất có thể. Nhưng mã số khách hàng không nói gì về khách hàng mới. Vì vậy thuật toán dựng cây C4.5 dùng **tỉ số độ lợi** (gain ratio): nó chia độ lợi cho entropy của chính cách chia, vốn lớn khi có nhiều nhóm nhỏ.

## Cận InfoNCE {#the-infonce-bound}

Với chiếc ô, một bảng bốn xác suất là đủ. Với một bức ảnh và chú thích của nó thì không có bảng như vậy: hầu như ảnh nào cũng chỉ xuất hiện một lần, nên bạn không thể đếm xem một cặp xuất hiện bao nhiêu lần. [[Contrastive Learning]] tránh vấn đề này. Nó huấn luyện một mạng trên một bài toán phân loại, và loss của bài toán này cho một cận dưới của thông tin tương hỗ.

**Bài toán.** Tìm đúng cặp thật của $$x$$ trong số $$N$$ ứng viên.

1. Lấy một cặp $$(x, y)$$ từ phân phối đồng thời, chẳng hạn một bức ảnh và chú thích của nó. Ở đây $$y$$ là cặp thật của $$x$$.
2. Lấy thêm $$N - 1$$ ứng viên $$y_j$$ từ phân phối biên $$p(y)$$, tức là không nhìn vào $$x$$: chú thích của các ảnh khác.
3. Cho mỗi ứng viên một điểm số dương $$f(x, y)$$. Hàm chấm điểm $$f$$ được gọi là **critic**. Trong thực tế, một mạng biến mỗi đầu vào thành một vector, gọi là embedding, và điểm số là $$\exp(\text{similarity}/\tau)$$ của hai embedding, trong đó $$\tau$$ là một hằng số dương gọi là nhiệt độ (temperature). Độ tương đồng (similarity) là một con số lớn khi hai vector chỉ về những hướng gần nhau ([[Cosine Similarity]]), và hàm mũ làm cho điểm số dương.
4. Chia mỗi điểm số cho tổng của cả $$N$$ điểm số. Ta được một xác suất cho mỗi ứng viên.

Loss là cross-entropy của việc chọn đúng cặp thật:

$$
\mathcal{L}_{\text{InfoNCE}} = -\,\mathbb{E}\left[\log \frac{f(x, y)}{f(x, y) + \sum_{j=1}^{N-1} f(x, y_j)}\right] .
$$

**Một ví dụ nhỏ.** Lấy $$N = 4$$ ứng viên. Critic cho cặp thật 6 điểm, các ứng viên còn lại 1, 0.5 và 0.5 điểm. Tổng điểm là 8, nên cặp thật có xác suất $$6/8 = 0.75$$ và loss là $$-\ln 0.75 \approx 0.29$$ nat. Một critic chỉ đoán mò cho mỗi ứng viên xác suất $$1/4$$, và loss của nó là $$\ln 4 \approx 1.39$$ nat.

**Cận.** Một critic chỉ đoán mò có loss $$\log N$$. Nếu $$x$$ không cho biết gì về $$y$$, không critic nào làm tốt hơn được, tính trung bình. Vậy một loss thấp hơn $$\log N$$ cho thấy có thông tin tương hỗ, ít nhất bằng khoảng chênh đó. Kết quả này đến từ van den Oord và cộng sự, trong bài báo về một phương pháp tên là CPC:

$$
I(X; Y) \ge \log N - \mathcal{L}_{\text{InfoNCE}} .
$$

Nếu 0.29 là loss trung bình qua nhiều lần lấy mẫu như vậy thì thông tin tương hỗ ít nhất là $$1.39 - 0.29 = 1.10$$ nat.

**Vì sao nó đúng: ý tưởng.**

1. Một critic tốt nên chấm điểm một ứng viên theo việc ứng viên đó dễ là cặp thật của $$x$$ hơn bao nhiêu lần so với khi ghép ngẫu nhiên. Critic tốt nhất tỉ lệ với đúng tỉ số này, $$p(y \mid x)/p(y) = p(x, y)/(p(x) p(y))$$. Logarit của nó chính là PMI ở trên. Trong bảng chiếc ô, khi thấy có ô, trời mưa có tỉ số $$0.24/0.093 \approx 2.58$$ và trời khô ráo có tỉ số $$0.07/0.217 \approx 0.32$$.
2. Nếu các biến độc lập thì mọi tỉ số đều đúng bằng 1. Không ứng viên nào nổi bật, loss là $$\log N$$, và cận chỉ nói rằng $$I(X; Y) \ge 0$$.
3. Nếu các biến phụ thuộc mạnh vào nhau thì tỉ số của cặp thật lớn và loss nhỏ.

(Chứng minh trong bài báo CPC dùng một phép xấp xỉ. Poole và cộng sự (2019) chỉ ra rằng cận này vẫn đúng mà không cần đến nó. Chứng minh dưới đây là chính xác và đúng với mọi critic.)

<details class="nb-more" markdown="1">
<summary markdown="span">Chứng minh cho mọi hàm chấm điểm</summary>

**Chứng minh.** Gọi cặp thật là $$y_1$$ và các ứng viên còn lại là $$y_2, \dots, y_N$$. Khi biết $$x$$, các ứng viên thực sự có mật độ $$p(y_1 \mid x) \prod_{j \ge 2} p(y_j)$$. Dùng critic để định nghĩa một mật độ thứ hai $$q$$ trên các ứng viên, để so với mật độ thật:

$$
q(y_1, \dots, y_N \mid x) = \prod_{j=1}^{N} p(y_j) \cdot \frac{N f(x, y_1)}{\sum_{j=1}^{N} f(x, y_j)} .
$$

Tích phân của nó bằng 1: khi mọi $$y_j$$ đều được lấy từ $$p(y)$$, $$N$$ phân số $$f(x, y_i)/\sum_j f(x, y_j)$$ có cùng trung bình và có tổng bằng 1, nên mỗi phân số có trung bình $$1/N$$. KL divergence từ mật độ thật tới $$q$$ không âm, và các thừa số $$p(y_j)$$ với $$j \ge 2$$ triệt tiêu:

$$
0 \le \mathbb{E}\left[\log \frac{p(y_1 \mid x)}{p(y_1)}\right] - \mathbb{E}\left[\log \frac{N f(x, y_1)}{\sum_j f(x, y_j)}\right] = I(X; Y) - \big(\log N - \mathcal{L}_{\text{InfoNCE}}\big) .
$$

</details>

**Hệ quả.**

- **Càng nhiều ứng viên sai, giới hạn càng cao.** Loss không bao giờ dưới 0, nên cận này không bao giờ cho thấy được quá $$\log N$$ nat. Với $$N = 256$$ ứng viên, giới hạn là $$\ln 256 = 5.55$$ nat. SimCLR, một phương pháp cho ảnh, lấy 8192 ảnh mỗi lần và tạo hai phiên bản đã biến đổi của mỗi ảnh, ví dụ bằng cách cắt khác nhau. Như vậy có 16,384 phiên bản, nên mỗi phiên bản có $$N = 16{,}383$$ ứng viên và giới hạn là $$\ln 16{,}383 = 9.70$$ nat. Đây là một lý do khiến các phương pháp contrastive learning dùng nhiều ứng viên sai, gọi là **mẫu âm** (negative).
- **Nó không đo được các giá trị lớn.** Nếu thông tin tương hỗ (MI) thật là 20 nat và $$N = 256$$, cận này vẫn chỉ nói tối đa 5.55. Vậy InfoNCE hữu ích làm loss để huấn luyện một mạng, nhưng không dùng để đo một MI lớn.
- **MI cao hơn không phải lúc nào cũng cho biểu diễn tốt hơn.** Một biểu diễn là vector mà mạng tính ra từ một đầu vào, để dùng cho các bài toán khác. Theo tính bất biến ở trên, xáo trộn vector này theo một cách có thể hoàn nguyên không làm thay đổi MI của nó. Nhưng một bộ phân loại đơn giản có thể không dùng được nó nữa. Vì vậy vector hữu ích đến đâu còn phụ thuộc vào các lựa chọn khác: mạng, cách biến đổi đầu vào, và critic.

### Đo nó khó hơn làm nó tăng {#measuring-it-is-harder-than-raising-it}

<figure class="nb-fig">
<svg viewBox="0 0 560 335" width="560" role="img" aria-label="Thông tin tương hỗ ước lượng theo giá trị thật từ 0 đến 12 nat: các đường ứng với N = 16, 256 và 4096 rời đường chéo rồi nằm ngang dưới các đường đứt nét tại log N">
<line class="ax" x1="60" y1="290" x2="454" y2="290"/>
<line class="ax" x1="60" y1="290" x2="60" y2="20"/>
<text class="ts tc" x="60" y="306">0</text>
<text class="ts" text-anchor="end" x="52" y="294">0</text>
<text class="ts tc" x="124" y="306">2</text>
<text class="ts" text-anchor="end" x="52" y="250">2</text>
<text class="ts tc" x="188" y="306">4</text>
<text class="ts" text-anchor="end" x="52" y="206">4</text>
<text class="ts tc" x="252" y="306">6</text>
<text class="ts" text-anchor="end" x="52" y="162">6</text>
<text class="ts tc" x="316" y="306">8</text>
<text class="ts" text-anchor="end" x="52" y="118">8</text>
<text class="ts tc" x="380" y="306">10</text>
<text class="ts" text-anchor="end" x="52" y="74">10</text>
<text class="ts tc" x="444" y="306">12</text>
<text class="ts" text-anchor="end" x="52" y="30">12</text>
<line class="cm dash" x1="60" y1="290" x2="444" y2="26"/>
<text class="ts" text-anchor="end" x="386" y="50">ước lượng = giá trị thật</text>
<line class="c1 thin dash" x1="60" y1="229.0" x2="444" y2="229.0"/>
<path class="c1 thick" d="M60.0,290.0 L92.0,271.3 L124.0,256.5 L156.0,246.0 L188.0,239.4 L220.0,234.9 L252.0,232.3 L284.0,230.7 L316.0,229.9 L348.0,229.4 L380.0,229.2 L412.0,229.1 L444.0,229.1"/>
<text class="f1" font-size="12" x="452" y="233">N = 16</text>
<line class="c2 thin dash" x1="60" y1="168.0" x2="444" y2="168.0"/>
<path class="c2 thick" d="M60.0,290.0 L92.0,268.3 L124.0,247.4 L156.0,228.5 L188.0,211.8 L220.0,198.3 L252.0,188.6 L284.0,181.0 L316.0,175.7 L348.0,172.7 L380.0,170.5 L412.0,169.3 L444.0,168.6"/>
<text class="f2" font-size="12" x="452" y="172">N = 256</text>
<line class="c3 thin dash" x1="60" y1="107.0" x2="444" y2="107.0"/>
<path class="c3 thick" d="M60.0,290.0 L92.0,267.9 L124.0,245.8 L156.0,224.9 L188.0,204.4 L220.0,184.2 L252.0,166.3 L284.0,150.8 L316.0,138.3 L348.0,129.0 L380.0,121.1 L412.0,115.9 L444.0,112.1"/>
<text class="f3" font-size="12" x="452" y="111">N = 4096</text>
<text class="t tc" x="250" y="328">thông tin tương hỗ thật (nat)</text>
<text class="tb" x="70" y="22">ước lượng InfoNCE (nat)</text>
</svg>
<figcaption>Hình 3. Giới hạn log N trong một mô phỏng. Dữ liệu là các cặp vector Gauss 20 thành phần tương quan với nhau, có thông tin tương hỗ thật đã biết, và critic là critic tốt nhất có thể. Các ước lượng (đường liền) bám theo giá trị thật khi nó còn nhỏ, rồi nằm ngang dưới mức log N (đường đứt nét): 2.8 nat với N = 16, 5.5 với 256 và 8.3 với 4096. Vì critic đã là tốt nhất có thể, sai số chỉ do N gây ra.</figcaption>
</figure>

Hình 3 cho thấy giới hạn này ảnh hưởng đến phép đo như thế nào: với $$N = 16$$, một giá trị thật 12 nat trông như chưa đến 2.8. Các cận khác không chứa $$\log N$$, như cận được dùng trong một phương pháp tên là MINE (Belghazi và cộng sự, 2018). Vấn đề của chúng là nhiễu. Chúng chứa trung bình của các hàm mũ, trong đó một vài giá trị hiếm và rất lớn quyết định kết quả. Ngay cả với critic tốt nhất, phương sai của trung bình đó trên $$n$$ mẫu vẫn tăng ít nhất cỡ $$e^{I}/n$$, trong đó $$I$$ là thông tin tương hỗ thật tính bằng nat (Song và Ermon, 2020). Với $$I = 10$$, $$e^{10} \approx 22{,}000$$, nên bạn cần nhiều hơn hẳn 22,000 mẫu để giữ phương sai này nhỏ.

McAllester và Stratos (2020) chứng minh rằng phương pháp nào cũng có một giới hạn kiểu này. Lấy bất kỳ phương pháp nào hứa đưa ra một cận dưới đúng với xác suất 99%, *dù phân phối là gì*. Từ $$N \ge 50$$ mẫu, với xác suất ít nhất 0.96, nó sẽ báo không quá $$2 \ln N + 5$$ nat. Với một triệu mẫu, đó là $$2 \cdot 13.8 + 5 \approx 33$$ nat. Lý do: có thể có một sự kiện hiếm, với xác suất cỡ $$1/N$$, làm cho giá trị thật nhỏ, và tập mẫu nhiều khả năng không chứa nó. Một phương pháp đủ thận trọng cho trường hợp này không thể báo một giá trị lớn.

Vì vậy, nếu một mạng cho bạn ước lượng thông tin tương hỗ từ một cận như thế, hãy đọc nó là "ít nhất khoảng chừng này", không phải là giá trị thật. Hãy thử phương pháp trước trên dữ liệu nhân tạo đã biết đáp số. Muốn khẳng định một giá trị lớn, bạn cần giả định điều gì đó về phân phối, ví dụ rằng nó là phân phối Gauss.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Hai biến nhị phân $$X, Y$$ có $$p(0, 0) = p(0, 1) = 0.25$$, $$p(1, 0) = 0$$ và $$p(1, 1) = 0.5$$. Tính $$I(X; Y)$$ theo bit.</summary>

$$P(Y = 1) = 0.75$$, nên $$H(Y) = H_2(0.75) \approx 0.811$$ bit. Khi $$X = 0$$, $$Y$$ như một đồng xu cân đối (1 bit); khi $$X = 1$$, chắc chắn $$Y = 1$$ (0 bit). Vậy $$H(Y \mid X) = 0.5 \cdot 1 + 0.5 \cdot 0 = 0.5$$ và $$I = 0.811 - 0.5 = 0.311$$ bit. Tính từ phía bên kia, $$H(X) - H(X \mid Y) = 1 - 0.75\, H_2(\tfrac13) \approx 1 - 0.689$$, cũng ra đúng số đó: $$Y = 1$$ xảy ra 75% số lần, và khi đó $$X = 0$$ có xác suất $$0.25/0.75 = \tfrac13$$. Khi $$Y = 0$$, chắc chắn $$X$$ bằng 0.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">$$X$$ phân phối đều trên $$\{-2, -1, 1, 2\}$$ và $$Y = \lvert X \rvert$$. Hệ số tương quan và thông tin tương hỗ của chúng là bao nhiêu?</summary>

Hệ số tương quan bằng 0: $$\mathbb{E}[X] = 0$$ và $$\mathbb{E}[X \lvert X \rvert] = 0$$ do tính đối xứng. Nhưng $$Y$$ là hàm của $$X$$, nên $$H(Y \mid X) = 0$$ và $$I(X; Y) = H(Y) = 1$$ bit ($$Y$$ bằng 1 hoặc 2 với xác suất như nhau). Tương quan bằng 0 không có nghĩa là độc lập.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một lớp sâu bên trong mạng đã huấn luyện có thể chứa nhiều thông tin về nhãn hơn chính đầu vào thô không?</summary>

Không. Lớp đó được tính chỉ từ đầu vào, nên nhãn → đầu vào → lớp là một chuỗi Markov, và bất đẳng thức xử lý dữ liệu (data processing inequality) cho $$I(\text{label}; \text{layer}) \le I(\text{label}; \text{input})$$. Các lớp có thể làm thông tin dễ dùng hơn, chẳng hạn tách được bằng một đường thẳng, nhưng không thể tạo ra thông tin mới.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn đổi một đặc trưng nhiệt độ từ độ C sang độ F. Thông tin tương hỗ giữa nó và nhãn thay đổi thế nào, còn hiệp phương sai với nhãn thì sao?</summary>

Thông tin tương hỗ giữ nguyên, vì đổi tên các giá trị theo một ánh xạ một-một không làm thay đổi xác suất nào cả. Hiệp phương sai bị nhân với $$9/5$$, vì nó phụ thuộc vào đơn vị; chỉ có hệ số tương quan, vốn đã chia bỏ đơn vị, là giữ nguyên.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình contrastive huấn luyện với $$N = 1024$$ ứng viên cho mỗi điểm neo đạt InfoNCE loss 2.0 nat. (Điểm neo, anchor, là đầu vào $$x$$ mà ta đang tìm cặp cho nó.) Loss này cho bạn biết gì về thông tin tương hỗ, và một loss như vậy có thể cho thấy tối đa bao nhiêu?</summary>

$$I(X; Y) \ge \ln 1024 - 2.0 \approx 6.93 - 2.0 = 4.93$$ nat. Vì loss không thể xuống dưới 0, cận này không bao giờ cho thấy được quá $$\ln 1024 \approx 6.93$$ nat, dù hai biến phụ thuộc nhau mạnh đến đâu (xem [Cận InfoNCE](#the-infonce-bound)).

</details>

## Tìm hiểu thêm {#learn-more}

- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): quyển 1, chương 6 (Information theory), mục về thông tin tương hỗ.
- [Deep Learning: Foundations and Concepts (Bishop & Bishop)](https://www.bishopbook.com/): chương 2 (Probabilities), phần lý thuyết thông tin về entropy có điều kiện và thông tin tương hỗ.
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/posts/2021-05-31-contrastive/): bài "Contrastive Representation Learning", để hiểu InfoNCE và mối liên hệ của nó với thông tin tương hỗ. Bản thân cận đó được chứng minh ở mục 2.3 của [bài báo CPC](https://arxiv.org/abs/1807.03748).
- Poole và cộng sự (2019), [On Variational Bounds of Mutual Information](https://arxiv.org/abs/1905.06922): đặt các cận lên cùng một bản đồ, và sự đánh đổi giữa độ chệch và phương sai.
- McAllester và Stratos (2020), [Formal Limitations on the Measurement of Mutual Information](https://arxiv.org/abs/1811.04251): vì sao không thể xác nhận các giá trị lớn; xem thêm Belghazi và cộng sự, [MINE](https://arxiv.org/abs/1801.04062), và Song và Ermon, [Understanding the Limitations of Variational Mutual Information Estimators](https://arxiv.org/abs/1910.06222).
