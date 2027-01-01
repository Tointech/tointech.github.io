---
title: Mutual Information
subtitle: "Thông tin tương hỗ"
updated: 2027-01-01
order: 3
tags: [information-theory]
---

> **Vì sao quan trọng?** Thông tin tương hỗ (mutual information) đo việc biết một biến cho bạn biết bao nhiêu về một biến khác, tính bằng bit, và khác với hệ số tương quan, nó bắt được mọi kiểu phụ thuộc. Nó chính là "độ lợi thông tin" dùng để dựng decision tree (cây quyết định), là kim chỉ nam cho việc chọn đặc trưng (feature selection), và là đại lượng mà các hàm mục tiêu của contrastive learning như InfoNCE tìm cách tăng lên khi học biểu diễn (representation learning).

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

- **Hai hàng chia như nhau: không có thông tin.** Nếu người ta mang ô bất kể mưa nắng, chiếc ô không nói lên điều gì.
- **Chia khác nhau: có thông tin.** Với các con số dùng trong bài này, thấy một chiếc ô làm khả năng mưa tăng từ 30% lên 77%.
- **Phần xanh lá chính là thông tin tương hỗ.** Ở đây nó là 0.348 trong số 0.881 bit, khoảng 40% độ bất định.

Bảng số và phép tính nằm [ở bên dưới](#weather-and-umbrellas-in-bits). Trước hết: vì sao không dùng luôn hệ số tương quan?

## Hệ số tương quan bỏ sót sự phụ thuộc {#correlation-misses-dependence}

Cho $$X$$ nhận giá trị $$-1$$, $$0$$ hoặc $$1$$ với xác suất bằng nhau, và $$Y = X^2$$. Biết $$X$$ là biết chính xác $$Y$$. Thế nhưng hệ số tương quan của chúng bằng 0: $$\mathbb{E}[X] = 0$$ và $$\mathbb{E}[XY] = \mathbb{E}[X^3] = 0$$, nên $$\mathrm{Cov}(X, Y) = 0$$. Hệ số tương quan chỉ đo sự phụ thuộc *tuyến tính*, còn sự phụ thuộc ở đây là một parabol.

Hình 1 cho thấy cùng thất bại đó trên dữ liệu mẫu. Ở sáu ô đầu của hàng dưới cùng (một đường cong hình chữ W, hai hình vuông xoay, một parabol, một chữ X và một đường tròn), hai biến phụ thuộc nhau, vậy mà hệ số r của Pearson xấp xỉ bằng 0. MIC, một điểm số đo sự phụ thuộc xây dựng từ thông tin tương hỗ, đạt ít nhất 0.2 ở cả sáu ô, trong khi nhiễu thuần túy (đám mây tròn ở hàng trên) chỉ được 0.1. Ô cuối cùng thì khác. Bốn cụm trông có vẻ có cấu trúc, nhưng dù x bằng bao nhiêu, y vẫn rơi vào cụm trên hay cụm dưới với cùng khả năng như nhau, nên x và y độc lập, và cả hai điểm số đều thấp là đúng.

<figure class="nb-fig">
<img src="/assets/img/notebook/mutual-information-correlation-vs-mic.png" alt="Hai mươi mốt biểu đồ điểm nhỏ xếp thành ba hàng, mỗi biểu đồ có tiêu đề ghi r Pearson và MIC. Hàng trên: các đám mây Gauss với r từ 1 đến −1, trong đó MIC giảm từ 1.0 xuống 0.1 rồi tăng lại. Hàng giữa: các đường thẳng hoàn hảo với độ dốc khác nhau, MIC bằng 1.0 cho tất cả trừ đường nằm ngang. Hàng dưới: một đường cong hình chữ W, hai hình vuông xoay, một parabol, một chữ X, một đường tròn và bốn cụm, tất cả có r trong khoảng −0.0 đến 0.1; MIC lần lượt là 0.8, 0.2, 0.2, 0.4, 0.4, 0.6 và 0.1." width="680" loading="lazy">
<figcaption>Hình 1. Hệ số tương quan Pearson r so với hệ số thông tin cực đại (maximal information coefficient, MIC, một điểm số thông tin tương hỗ đã chuẩn hóa về khoảng 0 đến 1) trên 21 tập dữ liệu tổng hợp. Hàng trên: với các đám mây Gauss, cả hai thước đo đều phản ánh độ mạnh của xu hướng tuyến tính. Hàng dưới: r gần bằng 0 với mọi hình, trong khi MIC đạt 0.8 với đường cong chữ W và 0.6 với đường tròn, vì biết x thực sự giúp thu hẹp các giá trị có thể của y. Với bốn cụm thì không, và MIC chỉ là 0.1, thấp như đám mây tròn ở hàng trên.
<span class="nb-credit">Nguồn: Kevin P. Murphy (2022), <a href="https://probml.github.io/pml-book/book1.html">Probabilistic Machine Learning: An Introduction</a>, Fig. 6.6. File hình theo giấy phép MIT (probml/pml-book).</span></figcaption>
</figure>

Ta muốn có một thước đo bằng 0 khi và chỉ khi các biến độc lập, và tăng theo mức độ một biến tiết lộ về biến kia, bất kể mối quan hệ có hình dạng gì. [[Entropy]] cho ta thước đo đó một cách trực tiếp.

## Thông tin là độ bất định được giảm bớt {#information-as-reduced-uncertainty}

$$H(X)$$ là độ bất định về $$X$$ trước khi bạn nhìn vào bất cứ thứ gì. $$H(X \mid Y)$$, entropy có điều kiện, là độ bất định còn lại sau khi bạn thấy $$Y$$, lấy trung bình theo các giá trị của $$Y$$. **Thông tin tương hỗ** là hiệu của hai đại lượng này:

$$
I(X; Y) = H(X) - H(X \mid Y) .
$$

Đó là số bit (với $$\log_2$$; số nat với $$\ln$$) mà việc thấy $$Y$$ giúp bạn bớt phải đoán về $$X$$, tính trung bình. Trong ví dụ parabol, $$Y$$ là một hàm của $$X$$, nên $$H(Y \mid X) = 0$$ và $$I(X; Y) = H(Y) = H(\tfrac13, \tfrac23) = 0.918$$ bit: mọi điều bất định về $$Y$$ đều được $$X$$ giải thích, dù hệ số tương quan bằng 0.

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

Vậy $$I(X; Y) = I(Y; X)$$: tính trung bình, $$Y$$ cho bạn biết về $$X$$ nhiều đúng bằng $$X$$ cho bạn biết về $$Y$$. Cộng $$H(X \mid Y)$$ và $$H(Y \mid X)$$ vào ta được dạng thứ ba,

$$
I(X; Y) = H(X) + H(Y) - H(X, Y),
$$

tức tổng các độ bất định tính riêng trừ đi độ bất định của cả cặp: phần chồng lấn đã bị đếm hai lần. Biểu đồ Venn trong Hình 2 thể hiện tất cả các đại lượng này cùng lúc.

## Thời tiết và chiếc ô, tính bằng bit {#weather-and-umbrellas-in-bits}

Lấy bảng phân phối đồng thời của thời tiết $$W$$ và chiếc ô $$U$$ đã dùng trong [[Random Variables and Distributions]] và [[Entropy]]:

| | mang ô | không mang ô | tổng |
|---|---|---|---|
| mưa | 0.24 | 0.06 | 0.30 |
| khô ráo | 0.07 | 0.63 | 0.70 |
| tổng | 0.31 | 0.69 | 1 |

Bài [[Entropy]] đã tính được $$H(W) = 0.881$$ bit và $$H(W \mid U) = 0.533$$ bit, nên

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
<figcaption>Hình 2. Biểu đồ thông tin cho thời tiết W và chiếc ô U, tính bằng bit. Mỗi đường tròn là một entropy; phần giao là thông tin tương hỗ I(W; U) = 0.348; các phần nằm ngoài phần giao là các entropy có điều kiện; phần hợp là entropy đồng thời 1.426. Mọi đẳng thức trong bài này đều là một phát biểu về diện tích trong hình này. (Hình chính xác với hai biến; với ba biến trở lên, các "diện tích" có thể âm, nên khi đó đừng dựa vào hình này.)</figcaption>
</figure>

## Thông tin tương hỗ là một KL divergence {#mutual-information-is-a-kl-divergence}

Có một cách thứ hai để nhìn cùng con số này. Nếu $$X$$ và $$Y$$ độc lập thì phân phối đồng thời sẽ bằng tích của các phân phối biên, $$p(x)\,p(y)$$. Thông tin tương hỗ đo xem phân phối đồng thời thật cách xa tích đó bao nhiêu:

$$
I(X; Y) = \mathrm{KL}\big(p(x, y) \,\Vert\, p(x)\, p(y)\big) = \sum_{x, y} p(x, y) \log \frac{p(x, y)}{p(x)\, p(y)} .
$$

Trong hình ở đầu bài, đây là khoảng cách từ hình vuông hiện tại tới hình vuông có hai hàng thẳng hàng, tức hình mà chiếc ô không nói lên điều gì.

**Bảng chiếc ô, từng ô một.** Nếu độc lập thì các ô sẽ là $$0.30 \cdot 0.31 = 0.093$$, $$0.30 \cdot 0.69 = 0.207$$, $$0.70 \cdot 0.31 = 0.217$$ và $$0.70 \cdot 0.69 = 0.483$$. Các số hạng KL $$p \log_2(p / p_{\text{indep}})$$ là:

| ô | p | nếu độc lập | đóng góp (bit) |
|---|---|---|---|
| mưa, mang ô | 0.24 | 0.093 | +0.328 |
| mưa, không mang ô | 0.06 | 0.207 | −0.107 |
| khô ráo, mang ô | 0.07 | 0.217 | −0.114 |
| khô ráo, không mang ô | 0.63 | 0.483 | +0.241 |

Tổng của chúng là $$0.348$$ bit. Đây đúng là con số lúc trước. Hai ô "ăn khớp" xuất hiện nhiều hơn mức độc lập dự đoán, nên số hạng của chúng dương. Hai ô "trái ngược" xuất hiện ít hơn, nên số hạng của chúng âm.

**Chứng minh.** Hai định nghĩa này luôn cho cùng kết quả. Bắt đầu từ $$H(X) - H(X \mid Y)$$ và viết cả hai dưới dạng kỳ vọng theo phân phối đồng thời:

$$
H(X) - H(X \mid Y) = \mathbb{E}\big[-\log p(X)\big] - \mathbb{E}\big[-\log p(X \mid Y)\big] = \mathbb{E}\left[\log \frac{p(X \mid Y)}{p(X)}\right] .
$$

Nhân cả tử và mẫu bên trong log với $$p(Y)$$ và dùng $$p(x \mid y)\, p(y) = p(x, y)$$:

$$
= \mathbb{E}\left[\log \frac{p(X, Y)}{p(X)\, p(Y)}\right] = \mathrm{KL}\big(p(x, y) \,\Vert\, p(x)\, p(y)\big) .
$$

Từ các tính chất của [[KL Divergence]] suy ra ngay ba điều.

- $$I(X; Y) \ge 0$$, vì KL không bao giờ âm. Nói cách khác, $$H(X \mid Y) \le H(X)$$: thêm điều kiện không bao giờ làm tăng độ bất định *tính trung bình*. (Một quan sát cụ thể thì có thể: thấy ai đó mang ô vào một ngày trông có vẻ khô ráo có thể khiến bạn kém chắc chắn hơn.)
- $$I(X; Y) = 0$$ đúng khi $$p(x, y) = p(x)\, p(y)$$ ở mọi nơi, tức là khi $$X$$ và $$Y$$ độc lập. Đây chính là tính chất mà hệ số tương quan không có.
- Tỉ số log $$\log \frac{p(x, y)}{p(x) p(y)}$$ cho một cặp giá trị cụ thể là **thông tin tương hỗ theo điểm** (pointwise mutual information, PMI). Nó có thể âm, như ở hai ô "trái ngược" trong bảng; chỉ có trung bình của nó là chắc chắn không âm.

## Những tính chất nên biết {#properties-worth-knowing}

- **Chặn trên và chặn dưới.** $$0 \le I(X; Y) \le \min\big(H(X), H(Y)\big)$$ với các biến rời rạc, vì entropy có điều kiện không thể âm. $$I(X; X) = H(X)$$: entropy chính là thông tin tương hỗ của một biến với chính nó.
- **Tính bất biến.** Đổi nhãn các giá trị của $$X$$ hoặc $$Y$$ bằng bất kỳ ánh xạ một-một nào cũng không làm $$I$$ thay đổi. Nó đo sự phụ thuộc, không bị ảnh hưởng bởi đơn vị hay thang đo.
- **Bất đẳng thức xử lý dữ liệu** (data processing inequality). Nếu $$Z$$ chỉ được tính từ $$Y$$ (một chuỗi Markov $$X \to Y \to Z$$) thì $$I(X; Z) \le I(X; Y)$$. Không có cách xử lý dữ liệu nào, bằng bất kỳ mạng nào, tạo ra được thông tin về $$X$$ vốn không có trong $$Y$$. Một biểu diễn dù tốt đến đâu cũng chỉ giữ được lượng thông tin về nhãn vốn có trong đầu vào, và mỗi lớp (layer) chỉ có thể giữ nguyên hoặc làm mất bớt.
- **Biến liên tục.** Thay tổng bằng tích phân. Khác với entropy vi phân, thông tin tương hỗ vẫn không âm và bất biến dưới các phép biến đổi khả nghịch. Với $$X, Y$$ có phân phối [[Gaussian]] đồng thời với hệ số tương quan $$\rho$$,

$$
I(X; Y) = -\tfrac12 \log\big(1 - \rho^2\big),
$$

bằng $$0$$ tại $$\rho = 0$$ và tăng không giới hạn khi $$\lvert\rho\rvert \to 1$$. Tại $$\rho = 0.9$$ nó bằng $$1.20$$ bit. Với phân phối Gauss, hệ số tương quan và thông tin tương hỗ mang cùng một lượng thông tin; trong trường hợp tổng quát thì không.

### Thông tin tương hỗ có điều kiện và quy tắc chuỗi {#conditional-mutual-information-and-the-chain-rule}

Khi đã biết $$Z$$, $$Y$$ còn cho bạn biết bao nhiêu về $$X$$? Đó là **thông tin tương hỗ có điều kiện** (conditional mutual information). Nó vẫn là hiệu như trước, chỉ khác là $$Z$$ đã biết trong cả hai số hạng:

$$
I(X; Y \mid Z) = H(X \mid Z) - H(X \mid Y, Z) .
$$

Biết $$Z$$ có thể làm thông tin giảm đi hoặc tăng lên:

- **Giảm đi.** Hai người chỉ mang ô vì trời mưa. Thấy ô của người này cho bạn biết đôi điều về ô của người kia. Khi đã biết thời tiết, nó không cho biết thêm gì nữa.
- **Tăng lên.** Cho $$X$$ và $$Y$$ là hai lần tung đồng xu cân đối, còn $$Z$$ cho biết chúng có khác nhau hay không. Chỉ một mình $$Y$$ thì không nói gì về $$X$$, nên $$I(X; Y) = 0$$. Giờ giả sử bạn biết chúng khác nhau. Bạn vẫn chưa biết gì về $$X$$, nên $$H(X \mid Z) = 1$$ bit. Nhưng nếu sau đó bạn thấy $$Y$$ là ngửa thì $$X$$ phải là sấp, nên $$H(X \mid Y, Z) = 0$$. Vậy $$I(X; Y \mid Z) = 1$$ bit.

Trường hợp thứ hai là một lời cảnh báo khi chọn đặc trưng: chấm điểm từng đặc trưng một có thể bỏ sót một cặp đặc trưng chỉ có tính quyết định khi đi cùng nhau.

**Quy tắc chuỗi.** Những gì $$Y$$ và $$Z$$ cùng cho bạn biết bằng những gì biến thứ nhất cho biết, cộng với phần biến thứ hai bổ sung. Bạn có thể nhìn biến nào trước cũng được:

$$
I(X; Y, Z) = I(X; Z) + I(X; Y \mid Z) = I(X; Y) + I(X; Z \mid Y) .
$$

**Vì sao xử lý dữ liệu không thể thêm thông tin.** Quy tắc chuỗi cũng chứng minh được bất đẳng thức xử lý dữ liệu trong danh sách ở trên:

1. Nếu $$Z$$ chỉ được tính từ $$Y$$ thì khi đã biết $$Y$$, $$Z$$ không bổ sung được gì: $$I(X; Z \mid Y) = 0$$.
2. Khi đó hai cách khai triển ở trên cho $$I(X; Y) = I(X; Z) + I(X; Y \mid Z)$$.
3. Số hạng cuối không bao giờ âm, nên $$I(X; Y) \ge I(X; Z)$$.

## Độ lợi thông tin trong decision tree {#information-gain-in-decision-trees}

Một [[Decision Trees and Ensembles|decision tree]] được dựng dần bằng cách, tại mỗi nút, chọn cách tách cho biết nhiều nhất về nhãn. "Nhiều nhất" được đo bằng **độ lợi thông tin** (information gain), tức mức giảm entropy của nhãn:

$$
\text{gain} = H(\text{label}) - \sum_{\text{children } c} \frac{n_c}{n}\, H(\text{label in } c) .
$$

Tổng ở đây chính là $$H(\text{label} \mid \text{split})$$ theo phân phối thực nghiệm của các mẫu tại nút đó, nên độ lợi thông tin là $$I(\text{split}; \text{label})$$.

**Ví dụ.** Một nút chứa 10 mẫu, 5 dương và 5 âm: $$H = 1$$ bit. Một cách tách đưa 5 mẫu sang trái (4 dương, 1 âm) và 5 mẫu sang phải (1 dương, 4 âm). Mỗi nút con có entropy $$H_2(0.8) = 0.722$$ bit, nên độ lợi là $$1 - 0.722 = 0.278$$ bit. Một cách tách hoàn hảo sẽ được trọn 1 bit; một cách tách vô dụng, khi các nút con vẫn giữ tỉ lệ 50/50, được 0.

Cách đo này có một độ chệch (bias) đã biết: một đặc trưng có rất nhiều giá trị khác nhau (như số ID) có thể tách dữ liệu thành các nút chỉ có một mẫu, hoàn toàn thuần nhất, và đạt độ lợi tối đa mà không hề tổng quát hóa được. Tỉ số độ lợi (gain ratio) của C4.5, chia cho entropy của chính cách tách, được đưa ra để khắc phục điều đó.

## Cận InfoNCE {#the-infonce-bound}

Ước lượng từ dữ liệu mẫu thông tin tương hỗ giữa các biến nhiều chiều (chẳng hạn hai góc nhìn (view) của cùng một ảnh, hay một ảnh và chú thích của nó) là việc khó: bạn sẽ cần đến hàm mật độ của chúng. [[Contrastive Learning]] né vấn đề này bằng một bài toán phân loại mà loss của nó cho ta một cận của thông tin tương hỗ.

**Bài toán.** Tìm đúng cặp thật của $$x$$ trong số $$N$$ ứng viên.

1. Lấy một cặp $$(x, y)$$ từ phân phối đồng thời, chẳng hạn hai góc nhìn của cùng một ảnh. Ở đây $$y$$ là cặp thật của $$x$$.
2. Lấy thêm $$N - 1$$ ứng viên $$y_j$$ từ phân phối biên $$p(y)$$, tức là không nhìn vào $$x$$: góc nhìn của các ảnh khác.
3. Cho mỗi ứng viên một điểm số dương $$f(x, y)$$. Hàm chấm điểm $$f$$ được gọi là **critic**. Trong thực tế, một mạng biến mỗi đầu vào thành một vector, gọi là embedding, và điểm số là $$\exp(\text{similarity}/\tau)$$ của hai embedding, trong đó $$\tau$$ là một hằng số dương gọi là nhiệt độ (temperature).
4. Chia mỗi điểm số cho tổng của cả $$N$$ điểm số. Ta được một xác suất cho mỗi ứng viên.

Loss là cross-entropy của việc chọn đúng cặp thật:

$$
\mathcal{L}_{\text{InfoNCE}} = -\,\mathbb{E}\left[\log \frac{f(x, y)}{f(x, y) + \sum_{j=1}^{N-1} f(x, y_j)}\right] .
$$

**Một ví dụ nhỏ.** Lấy $$N = 4$$ ứng viên. Critic cho cặp thật 6 điểm, các ứng viên còn lại 1, 0.5 và 0.5 điểm. Tổng điểm là 8, nên cặp thật có xác suất $$6/8 = 0.75$$ và loss là $$-\ln 0.75 \approx 0.29$$ nat. Một critic chỉ đoán mò cho mỗi ứng viên xác suất $$1/4$$, và loss của nó là $$\ln 4 \approx 1.39$$ nat.

**Cận.** Đoán mò tốn $$\log N$$. Loss thấp hơn mức đó bao nhiêu cho ta biết đôi điều về thông tin tương hỗ. Kết quả, do van den Oord và cộng sự đưa ra (bài báo CPC), là

$$
I(X; Y) \ge \log N - \mathcal{L}_{\text{InfoNCE}} .
$$

Nếu 0.29 là loss trung bình qua nhiều lần lấy mẫu như vậy thì thông tin tương hỗ ít nhất là $$1.39 - 0.29 = 1.10$$ nat.

**Vì sao nó đúng, nói theo trực giác.**

1. Một critic tốt nên chấm điểm một ứng viên theo việc ứng viên đó dễ là cặp thật của $$x$$ hơn bao nhiêu lần so với khi ghép ngẫu nhiên. Critic tốt nhất tỉ lệ với đúng tỉ số này, $$p(y \mid x)/p(y) = p(x, y)/(p(x) p(y))$$, tức là PMI đã lấy mũ. Trong bảng chiếc ô, khi thấy có ô, trời mưa có tỉ số $$0.24/0.093 \approx 2.58$$ và trời khô ráo có tỉ số $$0.07/0.217 \approx 0.32$$.
2. Nếu các biến độc lập thì mọi tỉ số đều đúng bằng 1. Không ứng viên nào nổi bật, loss là $$\log N$$, và cận chỉ nói rằng $$I(X; Y) \ge 0$$.
3. Nếu các biến phụ thuộc mạnh vào nhau thì tỉ số của cặp thật lớn và loss nhỏ.

Cận này biến "bạn phân loại tốt hơn đoán mò bao nhiêu" thành số nat thông tin tương hỗ. (Chứng minh của CPC dùng một phép xấp xỉ; Poole và cộng sự (2019) chỉ ra rằng không cần đến nó. Chứng minh dưới đây đúng với mọi critic.)

<details class="nb-more" markdown="1">
<summary markdown="span">Chứng minh cho mọi hàm chấm điểm</summary>

**Chứng minh.** Gọi cặp thật là $$y_1$$ và các ứng viên còn lại là $$y_2, \dots, y_N$$. Khi biết $$x$$, các ứng viên thực sự có mật độ $$p(y_1 \mid x) \prod_{j \ge 2} p(y_j)$$. Dùng critic để định nghĩa một mật độ cạnh tranh:

$$
q(y_1, \dots, y_N \mid x) = \prod_{j=1}^{N} p(y_j) \cdot \frac{N f(x, y_1)}{\sum_{j=1}^{N} f(x, y_j)} .
$$

Tích phân của nó bằng 1: khi mọi $$y_j$$ đều được lấy từ $$p(y)$$, $$N$$ phân số $$f(x, y_i)/\sum_j f(x, y_j)$$ có cùng trung bình và có tổng bằng 1, nên mỗi phân số có trung bình $$1/N$$. KL divergence từ mật độ thật tới $$q$$ không âm, và các thừa số $$p(y_j)$$ với $$j \ge 2$$ triệt tiêu:

$$
0 \le \mathbb{E}\left[\log \frac{p(y_1 \mid x)}{p(y_1)}\right] - \mathbb{E}\left[\log \frac{N f(x, y_1)}{\sum_j f(x, y_j)}\right] = I(X; Y) - \big(\log N - \mathcal{L}_{\text{InfoNCE}}\big) .
$$

</details>

**Hệ quả.**

- **Càng nhiều mẫu âm (negative) càng tốt.** Loss không bao giờ dưới 0, nên cận này không bao giờ xác nhận được quá $$\log N$$ nat. Với $$N = 256$$ ứng viên, mức trần là $$\ln 256 = 5.55$$ nat; batch 8192 ảnh của SimCLR cho $$N = 16{,}383$$ ứng viên cho mỗi điểm neo (anchor) và mức trần $$9.70$$ nat. Đây là một lý do khiến các phương pháp contrastive learning ưa batch lớn hoặc hàng đợi mẫu âm.
- **Nó là một ước lượng lỏng.** Khi thông tin tương hỗ thực sự cao, mức trần $$\log N$$ bắt đầu chặn lại, nên InfoNCE là công cụ kém để *đo* MI. Giá trị của nó nằm ở vai trò tín hiệu huấn luyện.
- **MI cao hơn không phải lúc nào cũng cho biểu diễn tốt hơn.** Do tính bất biến, mọi cách mã hóa lại khả nghịch đều có cùng MI, kể cả những cách vô dụng với một bộ phân loại tuyến tính. Thực nghiệm cho thấy chất lượng của biểu diễn học bằng contrastive learning phụ thuộc nhiều vào kiến trúc encoder, các phép tăng cường dữ liệu (augmentation) và critic, chứ không chỉ vào cận MI.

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
<figcaption>Hình 3. Mức trần khi đem ra đo (mô phỏng): các cặp vector Gauss 20 chiều tương quan với nhau, có thông tin tương hỗ thật đã biết, được chấm điểm bằng đúng critic tối ưu. Các ước lượng (đường liền) bám theo giá trị thật khi nó còn nhỏ, rồi nằm ngang dưới mức log N (đường đứt nét): 2.8, 5.5 và 8.3 nat. Phần thiếu hụt chỉ do N gây ra, vì critic đã hoàn hảo.</figcaption>
</figure>

Hình 3 cho thấy mức trần làm méo phép đo như thế nào. Các cận khác, như công thức Donsker–Varadhan đứng sau MINE (Belghazi và cộng sự, 2018), không chứa $$\log N$$. Đổi lại, chúng chịu nhiễu lớn: chúng lấy trung bình các hàm mũ, vốn bị chi phối bởi những giá trị khổng lồ nhưng hiếm, và ngay cả với critic hoàn hảo, phương sai của trung bình đó vẫn tăng ít nhất cỡ $$e^{I}/n$$ (Song và Ermon, 2020).

McAllester và Stratos (2020) chứng minh rằng không có phương pháp khéo léo nào thoát được. Lấy bất kỳ quy trình nào đưa ra cận dưới với độ tin cậy 99% cho thông tin tương hỗ, *dù phân phối là gì*. Từ $$N \ge 50$$ mẫu, với xác suất ít nhất 0.96, nó sẽ báo không quá $$2 \ln N + 5$$ nat. Một triệu mẫu không thể xác nhận quá khoảng 33 nat. Lý do: một phân phối có thể giấu một sự kiện hiếm, với xác suất cỡ $$1/N$$, khiến giá trị thật trở nên nhỏ, và mẫu nhiều khả năng không để lộ điều đó.

Vì vậy, hãy đọc một ước lượng bằng mạng nơ-ron như một cận dưới, không phải một phép đo, và thử bộ ước lượng trên dữ liệu tổng hợp đã biết đáp số. Muốn có giá trị lớn thì cần giả định về phân phối.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Hai biến nhị phân $$X, Y$$ có $$p(0, 0) = p(0, 1) = 0.25$$, $$p(1, 0) = 0$$ và $$p(1, 1) = 0.5$$. Tính $$I(X; Y)$$ theo bit.</summary>

$$P(Y = 1) = 0.75$$, nên $$H(Y) = H_2(0.75) \approx 0.811$$ bit. Khi $$X = 0$$, $$Y$$ như một đồng xu cân đối (1 bit); khi $$X = 1$$, chắc chắn $$Y = 1$$ (0 bit). Vậy $$H(Y \mid X) = 0.5 \cdot 1 + 0.5 \cdot 0 = 0.5$$ và $$I = 0.811 - 0.5 = 0.311$$ bit. Tính từ phía bên kia, $$H(X) - H(X \mid Y) = 1 - 0.75\, H_2(\tfrac13) \approx 1 - 0.689$$, cũng ra đúng số đó.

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
<summary markdown="span">Một mô hình contrastive huấn luyện với $$N = 1024$$ ứng viên cho mỗi điểm neo đạt InfoNCE loss 2.0 nat. Điều đó xác nhận được gì về thông tin tương hỗ, và tối đa nó có thể xác nhận được bao nhiêu?</summary>

$$I(X; Y) \ge \ln 1024 - 2.0 \approx 6.93 - 2.0 = 4.93$$ nat. Vì loss không thể xuống dưới 0, cận này không bao giờ xác nhận được quá $$\ln 1024 \approx 6.93$$ nat, dù hai góc nhìn thực sự phụ thuộc nhau đến đâu (xem [Cận InfoNCE](#the-infonce-bound)).

</details>

## Tìm hiểu thêm {#learn-more}

- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): quyển 1, chương 6 (Information theory), mục về thông tin tương hỗ.
- [Deep Learning: Foundations and Concepts (Bishop & Bishop)](https://www.bishopbook.com/): chương 2 (Probabilities), phần lý thuyết thông tin về entropy có điều kiện và thông tin tương hỗ.
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/posts/2021-05-31-contrastive/): bài "Contrastive Representation Learning", để hiểu InfoNCE và mối liên hệ của nó với thông tin tương hỗ. Bản thân cận đó được chứng minh ở mục 2.3 của [bài báo CPC](https://arxiv.org/abs/1807.03748).
- Poole và cộng sự (2019), [On Variational Bounds of Mutual Information](https://arxiv.org/abs/1905.06922): đặt các cận lên cùng một bản đồ, và sự đánh đổi giữa độ chệch và phương sai.
- McAllester và Stratos (2020), [Formal Limitations on the Measurement of Mutual Information](https://arxiv.org/abs/1811.04251): vì sao không thể xác nhận các giá trị lớn; xem thêm Belghazi và cộng sự, [MINE](https://arxiv.org/abs/1801.04062), và Song và Ermon, [Understanding the Limitations of Variational Mutual Information Estimators](https://arxiv.org/abs/1910.06222).
