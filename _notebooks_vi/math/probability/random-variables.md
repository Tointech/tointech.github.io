---
title: Random Variables and Distributions
subtitle: "Biến ngẫu nhiên và phân phối"
updated: 2027-01-02
order: 1
tags: [probability]
aliases: [Random Variable, Probability Distribution]
---

> **Vì sao quan trọng?** Dữ liệu có nhiễu, nhãn không chắc chắn, và nhiều mô hình không đưa ra một đáp án duy nhất. Chúng gán cho mỗi đáp án có thể có một xác suất, chẳng hạn "mèo 0.9, chó 0.1". Một danh sách xác suất như vậy gọi là phân phối xác suất. Biến ngẫu nhiên và phân phối giúp ta mô tả chính xác những điều này.

**Cần biết trước:** [[Derivatives]] (mật độ là đạo hàm của CDF) · [[Vectors]] (vector ngẫu nhiên)<br>**Đọc tiếp:** [[Expectation and Variance]] · [[Bayes' Theorem]] · [[Gaussian Distribution]] · [[Maximum Likelihood and MAP Estimation]]
{: .nb-path}

## Một con số do may rủi quyết định {#a-number-decided-by-chance}

**Biến ngẫu nhiên** (random variable) là một con số mà giá trị của nó phụ thuộc vào may rủi: tổng hai viên xúc xắc, nhiệt độ ngày mai, token tiếp theo mà một mô hình ngôn ngữ viết ra. (**Token** là một mẩu văn bản, cỡ một từ. Mô hình giữ một danh sách đánh số mọi token mà nó biết, gọi là bộ từ vựng, nên có thể chỉ ra một token bằng số thứ tự của nó trong danh sách.) Về mặt hình thức, biến ngẫu nhiên là một hàm đi từ các kết cục tới các con số. Nếu viên thứ nhất ra 3 và viên thứ hai ra 4, kết cục là (3, 4), và phép lấy tổng biến nó thành 7. Trước khi làm thí nghiệm, bạn không biết giá trị của nó, nhưng bạn biết mỗi giá trị có khả năng xảy ra đến đâu. Bảng hay đường cong mô tả "khả năng đến đâu" đó chính là **phân phối** (distribution).

Có hai loại:

- **Rời rạc** (giá trị đếm được: xúc xắc, lớp, token): mỗi giá trị có xác suất riêng, và tất cả các xác suất này cộng lại bằng 1.
- **Liên tục** (số thực: chiều cao, một trọng số trong mạng nơ-ron): mỗi giá trị chính xác riêng lẻ có xác suất bằng 0. Không ai cao đúng 170.000… cm cả. Chỉ các **khoảng**, như "từ 170 đến 171 cm", mới có xác suất lớn hơn 0. Xác suất đó được vẽ thành diện tích dưới một đường cong, gọi là đường cong mật độ.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/random-variables.svg" alt="" width="120" height="84">
<div markdown="1">

**Hai xúc xắc, rất nhiều lần tung.** Bạn tung hai viên xúc xắc rồi cộng lại, lặp đi lặp lại. Tổng nào xuất hiện nhiều nhất? Và chỉ sau 10 lần tung, bạn có biết được không?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="dice" data-config='{"n":2,"choices":[1,2,3]}'></div>
<figcaption>Bấm nút Tung và xem 5,000 lần tung chồng lên nhau. Cột xanh dương: tới giờ mỗi tổng đã xuất hiện bao nhiêu. Vạch cam: xác suất chính xác của mỗi tổng.</figcaption>
</figure>

Bạn thấy gì?

- **Một lần tung thì không đoán trước được.** Sau 10 lần tung, các cột còn cách xa các vạch cam, và mười lần tung khác sẽ cho các cột khác hẳn.
- **Cả chồng thì đoán trước được.** Sau hàng nghìn lần tung, các cột nằm đúng trên các vạch cam.
- **7 thắng, 2 và 12 thì hiếm.** Hai viên xúc xắc có thể rơi theo $$6 \cdot 6 = 36$$ cách. Sáu cách trong số đó cho tổng 7, nhưng chỉ một cách cho tổng 2 (1 và 1) và chỉ một cách cho tổng 12 (6 và 6).

## Biến rời rạc {#discrete-variables}

Ta viết $$X$$ (chữ hoa) cho biến ngẫu nhiên và $$x$$ (chữ thường) cho một giá trị mà nó có thể nhận. $$P(\dots)$$ nghĩa là "xác suất để …". **Hàm khối lượng xác suất** (probability mass function, PMF) cho biết xác suất của từng giá trị: $$p(x) = P(X = x)$$. Với tổng của hai viên xúc xắc, $$p(2) = 1/36$$. Mọi PMF đều thỏa mãn

$$
p(x) \ge 0, \qquad \sum_x p(x) = 1 .
$$

<figure class="nb-fig">
<svg viewBox="0 0 600 245" width="600" role="img" aria-label="Bên trái: biểu đồ cột của tổng hai viên xúc xắc. Bên phải: mật độ mũ với phần diện tích được tô giữa 0.5 và 1.5">
<line class="ax" x1="30" y1="200" x2="260" y2="200"/>
<rect class="f1" x="34" y="175" width="16" height="25"/>
<text class="ts tc" x="42" y="214">2</text>
<rect class="f1" x="54" y="150" width="16" height="50"/>
<text class="ts tc" x="62" y="214">3</text>
<rect class="f1" x="74" y="125" width="16" height="75"/>
<text class="ts tc" x="82" y="214">4</text>
<rect class="f1" x="94" y="100" width="16" height="100"/>
<text class="ts tc" x="102" y="214">5</text>
<rect class="f1" x="114" y="75" width="16" height="125"/>
<text class="ts tc" x="122" y="214">6</text>
<rect class="f2" x="134" y="50" width="16" height="150"/>
<text class="ts tc" x="142" y="214">7</text>
<rect class="f1" x="154" y="75" width="16" height="125"/>
<text class="ts tc" x="162" y="214">8</text>
<rect class="f1" x="174" y="100" width="16" height="100"/>
<text class="ts tc" x="182" y="214">9</text>
<rect class="f1" x="194" y="125" width="16" height="75"/>
<text class="ts tc" x="202" y="214">10</text>
<rect class="f1" x="214" y="150" width="16" height="50"/>
<text class="ts tc" x="222" y="214">11</text>
<rect class="f1" x="234" y="175" width="16" height="25"/>
<text class="ts tc" x="242" y="214">12</text>
<text class="ts tc" x="142" y="234">tổng hai xúc xắc</text>
<text class="ts tc" x="142" y="42">6/36</text>
<text class="ts tc" x="34" y="169">1/36</text>
<text class="tb" x="30" y="22">PMF: xác suất mỗi giá trị</text>
<line class="ax" x1="320" y1="200" x2="592" y2="200"/>
<line class="ax" x1="320" y1="200" x2="320" y2="35"/>
<path class="fm cm thin" d="M360,200 L360,109 L362.8,112.1 L365.5,115.1 L368.3,118 L371,120.7 L373.8,123.4 L376.6,126 L379.3,128.5 L382.1,131 L384.8,133.3 L387.6,135.6 L390.3,137.7 L393.1,139.8 L395.9,141.9 L398.6,143.9 L401.4,145.8 L404.1,147.6 L406.9,149.4 L409.7,151.1 L412.4,152.7 L415.2,154.4 L417.9,155.9 L420.7,157.4 L423.4,158.8 L426.2,160.2 L429,161.6 L431.7,162.9 L434.5,164.1 L437.2,165.4 L440,166.5 L440,200 Z"/>
<path class="c1 thick" d="M320,50 L324.5,58.2 L328.9,65.9 L333.4,73.2 L337.9,80.1 L342.4,86.6 L346.8,92.8 L351.3,98.6 L355.8,104.1 L360.3,109.3 L364.7,114.3 L369.2,118.9 L373.7,123.3 L378.2,127.5 L382.6,131.4 L387.1,135.2 L391.6,138.7 L396.1,142 L400.5,145.2 L405,148.2 L409.5,151 L414,153.7 L418.4,156.2 L422.9,158.6 L427.4,160.8 L431.9,162.9 L436.3,165 L440.8,166.9 L445.3,168.7 L449.8,170.4 L454.2,172 L458.7,173.5 L463.2,175 L467.7,176.3 L472.1,177.6 L476.6,178.8 L481.1,180 L485.6,181.1 L490,182.1 L494.5,183.1 L499,184 L503.5,184.9 L507.9,185.7 L512.4,186.5 L516.9,187.2 L521.4,187.9 L525.8,188.6 L530.3,189.2 L534.8,189.8 L539.3,190.3 L543.7,190.8 L548.2,191.3 L552.7,191.8 L557.2,192.3 L561.6,192.7 L566.1,193.1 L570.6,193.5 L575.1,193.8 L579.5,194.1 L584,194.5"/>
<text class="ts tc" x="320" y="214">0</text>
<text class="ts tc" x="400" y="214">1</text>
<text class="ts tc" x="480" y="214">2</text>
<text class="ts tc" x="560" y="214">3</text>
<text class="ts tc" x="312" y="54">1</text>
<text class="tb tc" x="400" y="173">0.38</text>
<text class="f1" x="372" y="105" font-size="13" text-anchor="start">p(x) = e⁻ˣ</text>
<text class="tb" x="320" y="22">PDF: xác suất = diện tích</text>
</svg>
<figcaption>Hình 1. Trái: PMF của tổng hai viên xúc xắc cân đối — 7 là giá trị dễ xảy ra nhất (6 trong 36 kết cục). Phải: mật độ mũ p(x) = e⁻ˣ; xác suất để X rơi vào giữa 0.5 và 1.5 chính là phần diện tích được tô, ≈ 0.38.</figcaption>
</figure>

**Hai viên xúc xắc.** Gọi $$S$$ là tổng của hai viên xúc xắc cân đối. Có $$6 \cdot 6 = 36$$ kết cục đồng khả năng.

1. $$P(S = 7)$$: các cặp (1,6), (2,5), (3,4), (4,3), (5,2), (6,1), nên xác suất là $$6/36 = 1/6$$.
2. Với "nhiều nhất là 4", ta cộng các giá trị 2, 3 và 4. Chúng có lần lượt 1, 2 và 3 cách gieo: $$P(S \le 4) = P(2) + P(3) + P(4) = (1 + 2 + 3)/36 = 6/36 = 1/6$$.

## Biến liên tục {#continuous-variables}

Một biến liên tục được mô tả bằng **hàm mật độ xác suất** (probability density function, PDF), tức một đường cong $$p(x) \ge 0$$. Xác suất để $$X$$ rơi vào giữa $$a$$ và $$b$$ là diện tích dưới đường cong từ $$a$$ đến $$b$$, và đó chính là thứ mà tích phân tính ra:

$$
P(a \le X \le b) = \int_a^b p(x)\, dx .
$$

Diện tích dưới cả đường cong bằng 1, vì $$X$$ chắc chắn nhận một giá trị nào đó: $$\int p(x)\,dx = 1$$.

Mật độ là xác suất *trên một đơn vị* của $$x$$: với một độ rộng rất nhỏ $$\Delta x$$, $$P(x \le X \le x + \Delta x) \approx p(x)\,\Delta x$$. Đây là diện tích của một cột mỏng có chiều cao $$p(x)$$ và độ rộng $$\Delta x$$. Trong phần bên phải của Hình 1, chiều cao tại $$x = 1$$ là $$e^{-1} \approx 0.37$$, nên xác suất rơi vào giữa 1 và 1.01 là khoảng $$0.37 \cdot 0.01 = 0.0037$$.

Từ đây suy ra hai điều. Mật độ có thể lớn hơn 1, miễn là toàn bộ diện tích vẫn bằng 1: một đường cong cao 4 trên độ rộng 0.25 có diện tích 1. Còn một điểm đơn lẻ có độ rộng 0, nên có xác suất 0. Chỉ có diện tích mới là xác suất.

Hình 2 cho thấy mật độ hình thành từ PMF ra sao. Ta cắt thời gian chờ xe buýt thành các đoạn 5 phút, gọi là các ô (bin). Mỗi ô nhận một xác suất, còn gọi là **khối lượng** (mass) của nó. Ô từ 15 đến 20 phút có khối lượng 0.15. Cắt đôi ô này thì hai nửa nhận 0.09 và 0.06, nên mỗi cột thấp hơn trước, và khi các ô mỏng dần thì mọi cột sẽ co về 0. Để tránh điều đó, ta chia mỗi khối lượng cho độ rộng ô của nó: $$0.15/5 = 0.030$$ trên mỗi phút cho ô rộng, còn $$0.09/2.5 = 0.036$$ và $$0.06/2.5 = 0.024$$ cho hai nửa. Các chiều cao này không co lại nữa. Khi các ô mỏng dần, chúng vẽ nên một đường cong trơn, chính là mật độ, và diện tích của nó trên một khoảng là xác suất của khoảng đó.

<figure class="nb-fig">
<img src="/assets/img/notebook/random-variables-discrete-to-continuous.png" alt="Ba hình con về một chuyến xe buýt đến sau 2 giờ chiều t phút, t từ 0 đến 30. a: biểu đồ cột khối lượng xác suất theo các ô 5 phút, lần lượt là 0.13, 0.32, 0.27, 0.15, 0.07 và 0.03, ô từ 15 đến 20 được tô cam. b: tương tự nhưng với các ô 2.5 phút, cùng thang đo, các cột cao khoảng một nửa, hai ô từ 15 đến 20 được tô cam và ghi 0.09 + 0.06 = 0.15. c: mỗi khối lượng chia cho độ rộng ô của nó, vẽ thành bậc thang màu xám cho các ô 5 phút và màu xanh dương cho các ô 2.5 phút; cả hai đều bám theo một đường cong mật độ trơn màu đen, đạt đỉnh gần t = 8 ở mức khoảng 0.068 trên mỗi phút, và phần diện tích dưới đường cong từ 15 đến 20 được tô cam, ghi 0.15." loading="lazy">
<figcaption>Hình 2. Từ các cột tới một đường cong: bao lâu nữa xe buýt tới? (a, b) Chia đôi độ rộng của các khoảng thì mỗi cột giảm một nửa, nhưng tổng phần màu cam vẫn là 0.15. (c) Chia mỗi cột cho độ rộng của nó thì chiều cao đứng yên. Khi các khoảng mỏng dần, các chiều cao này trở thành đường mật độ, và xác suất là diện tích màu cam. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Hình vẽ riêng cho notebook này (tính toán), phỏng theo ví dụ xe buýt của Chris Piech, <a href="https://chrispiech.github.io/probabilityForComputerScientists/en/part2/continuous/">Probability for Computer Scientists</a>, "Continuous Distribution".</span></figcaption>
</figure>

**Ví dụ: phân phối mũ.** Phần bên phải của Hình 1 vẽ mật độ $$p(x) = e^{-x}$$ với $$x \ge 0$$, gọi là **phân phối mũ** (exponential distribution). Ở đây $$e \approx 2.718$$. Đạo hàm của $$-e^{-x}$$ là $$e^{-x}$$, nên tích phân bằng giá trị của $$-e^{-x}$$ tại 1.5 trừ đi giá trị của nó tại 0.5:

$$
P(0.5 \le X \le 1.5) = \int_{0.5}^{1.5} e^{-x}\,dx = e^{-0.5} - e^{-1.5} \approx 0.6065 - 0.2231 = 0.3834 .
$$

Và $$p(0) = 1$$ trong khi $$P(X = 0) = 0$$: mật độ không phải là xác suất. (Đường cong hình chuông của [[Gaussian Distribution|phân phối Gauss]], nếu hẹp đến mức $$\sigma = 0.1$$, thậm chí có mật độ đỉnh khoảng 4. Điều đó không sao, vì đường cong hẹp đến nỗi diện tích của nó vẫn bằng 1.)

**CDF.** **Hàm phân phối tích lũy** (cumulative distribution function) $$F(x) = P(X \le x)$$ là xác suất nhận được $$x$$ hoặc nhỏ hơn. Giá trị $$P(S \le 4) = 1/6$$ ở trên là một ví dụ. Với cả hai loại biến, nó tăng từ 0 lên 1 khi $$x$$ tăng. Với biến liên tục, đạo hàm của nó chính là mật độ, $$p(x) = F'(x)$$, nên mật độ là độ dốc của CDF. Với phân phối mũ, $$F(x) = 1 - e^{-x}$$, và độ dốc của nó là $$e^{-x}$$.

## Phân phối đồng thời, biên và có điều kiện {#joint-marginal-and-conditional-distributions}

**Phân phối đồng thời** (joint distribution) $$p(x, y)$$ cho biết xác suất của từng *tổ hợp* giá trị. Dưới đây là một ví dụ nhỏ. Mỗi ô bên trong bảng là xác suất của một kiểu thời tiết đi cùng một lựa chọn về chiếc ô. Trời mưa và có mang ô cùng xảy ra trong 24 % số ngày:

|  | mang ô (umbrella) | không mang ô | tổng hàng |
|---|---|---|---|
| mưa (rain) | 0.24 | 0.06 | 0.30 |
| nắng (sun) | 0.07 | 0.63 | 0.70 |
| tổng cột | 0.31 | 0.69 | 1.00 |

Từ bảng này ta rút ra ba khái niệm. Trong các công thức, $$x$$ là thời tiết (mưa hoặc nắng) và $$y$$ là chiếc ô (có mang hoặc không).

- **Phân phối biên** (marginal): phân phối của riêng một biến. Ta cộng các ô theo biến kia: $$p(x) = \sum_y p(x, y)$$. Các tổng hàng chính là phân phối của riêng thời tiết, $$P(\text{rain}) = 0.24 + 0.06 = 0.30$$. Chúng nằm ở *lề* (margin) của bảng, nên mới có tên như vậy.
- **Phân phối có điều kiện** (conditional): phân phối của một biến khi bạn đã biết biến kia. Dấu gạch $$\mid$$ đọc là "biết rằng". Công thức là $$p(y \mid x) = p(x, y) / p(x)$$, và theo chiều ngược lại $$p(x \mid y) = p(x, y) / p(y)$$. Để tính $$P(\text{rain} \mid \text{umbrella})$$, chỉ giữ cột "mang ô", gồm 0.24 và 0.07. Hai số này cộng lại bằng 0.31, mà các xác suất phải cộng lại bằng 1, nên ta chia cả hai cho 0.31: $$0.24 / 0.31 \approx 0.77$$ cho mưa và $$0.07 / 0.31 \approx 0.23$$ cho nắng. Việc chia sao cho tổng bằng 1 gọi là **chuẩn hóa** (normalizing).
- **Độc lập:** biết $$x$$ không làm thay đổi phân phối của $$y$$. Khi đó mỗi ô bằng tích của hai tổng tương ứng, $$p(x, y) = p(x)\,p(y)$$. Ở đây $$P(\text{rain})\,P(\text{umbrella}) = 0.30 \cdot 0.31 = 0.093$$, khác xa giá trị thực 0.24, nên thời tiết và việc mang ô là phụ thuộc nhau. Học máy thường giả định các mẫu huấn luyện là **i.i.d.** (independent and identically distributed, độc lập và cùng phân phối): mỗi mẫu được rút từ cùng một phân phối, và không mẫu nào cho biết gì về các mẫu khác. Dữ liệu thật có thể vi phạm điều này. Nhiệt độ hôm nay phụ thuộc vào hôm qua, và một mẫu bị trùng lặp thì được xác định hoàn toàn bởi bản sao của nó.

Lưu ý rằng $$P(\text{rain} \mid \text{umbrella}) \approx 0.77$$ không phải là $$P(\text{umbrella} \mid \text{rain}) = 0.24 / 0.30 = 0.80$$. Chuyển từ xác suất có điều kiện này sang xác suất có điều kiện kia là việc của [[Bayes' Theorem|định lý Bayes]].

<details class="nb-more" markdown="1">
<summary markdown="span">Thử nghĩ: tổng của hai viên xúc xắc có độc lập với viên thứ nhất không?</summary>

Gọi tổng là $$S$$ và viên thứ nhất là $$D_1$$. Chúng chỉ độc lập khi biết $$D_1$$ không làm thay đổi bất kỳ xác suất nào của $$S$$:

1. Có điều kiện: biết viên thứ nhất ra 3, muốn $$S = 7$$ thì viên thứ hai phải ra 4, nên $$P(S = 7 \mid D_1 = 3) = 1/6$$, bằng đúng $$P(S = 7)$$. Biết viên thứ nhất không làm thay đổi khả năng ra tổng 7.
2. Nhưng $$P(S = 12 \mid D_1 = 3) = 0$$, vì 3 cộng nhiều nhất là 6 chỉ được 9, trong khi $$P(S = 12) = 1/36$$. Một xác suất thay đổi là đủ: $$S$$ và $$D_1$$ **không** độc lập.

</details>

Với biến liên tục, thay tổng bằng tích phân. Chẳng hạn, phân phối biên trở thành $$p(x) = \int p(x, y)\,dy$$.

### Độc lập có điều kiện {#conditional-independence}

Hai biến có thể phụ thuộc nhau chỉ vì chúng có chung một nguyên nhân. Giả sử trời mưa với xác suất 0.3 và nắng với xác suất 0.7. Hai người lạ $$A$$ và $$B$$ cùng nhìn ra cửa sổ, và mỗi người tự quyết định. Mỗi người mang ô với xác suất 0.8 nếu trời mưa và 0.1 nếu trời nắng.

**Nếu đã biết thời tiết, họ độc lập với nhau.** Vào ngày mưa, cả hai cùng mang ô với xác suất $$0.8 \cdot 0.8 = 0.64$$, còn vào ngày nắng thì với xác suất $$0.1 \cdot 0.1 = 0.01$$. Ta được phép nhân vì hai người tự quyết định riêng. Với $$w$$ là thời tiết, $$a$$ là việc $$A$$ làm và $$b$$ là việc $$B$$ làm:

$$
p(a, b \mid w) = p(a \mid w)\, p(b \mid w) .
$$

Đây là **độc lập có điều kiện** (conditional independence): độc lập khi đã biết $$w$$.

**Nếu chưa biết thời tiết, họ phụ thuộc nhau.** Lấy trung bình trên những ngày mưa (trọng số 0.3) và ngày nắng (trọng số 0.7). Dưới đây, $$P(A)$$ là xác suất để $$A$$ mang ô:

1. $$B$$ mang ô: $$P(B) = 0.3 \cdot 0.8 + 0.7 \cdot 0.1 = 0.31$$. Với $$A$$ cũng vậy, nên $$P(A) = 0.31$$.
2. Cả hai cùng mang ô: $$P(A, B) = 0.3 \cdot 0.64 + 0.7 \cdot 0.01 = 0.199$$.
3. $$B$$ mang ô, khi bạn đã thấy $$A$$ mang ô: $$P(B \mid A) = P(A, B)/P(A) = 0.199/0.31 \approx 0.64$$.

Thấy một người mang ô làm khả năng người kia cũng mang ô tăng gấp đôi, từ 0.31 lên 0.64, vì đó là dấu hiệu trời mưa. Còn khi đã biết thời tiết, chiếc ô thứ nhất không cho bạn biết thêm gì.

Bộ phân loại **naive Bayes** dùng giả định này. Chẳng hạn, để xếp e-mail thành thư rác và không phải thư rác, nó nhìn vào các từ. Nó giả định rằng, khi đã biết e-mail có phải thư rác hay không, mỗi từ xuất hiện độc lập với các từ khác. Khi đó nó có thể nhân các xác suất lại, mỗi từ một xác suất. ([[Bayes' Theorem]] trình bày phép tính này.)

Lấy điều kiện cũng có thể *tạo ra* sự phụ thuộc. Hai viên xúc xắc độc lập với nhau, nhưng nếu có người cho bạn biết tổng của chúng là 7 thì viên thứ nhất quyết định luôn viên thứ hai: ra 3 nghĩa là viên kia ra 4. Vậy độc lập và độc lập có điều kiện không suy ra được nhau: hãy luôn hỏi "khi đã biết điều gì?"

## Quy tắc nhân và quy tắc chuỗi {#the-product-rule-and-the-chain-rule}

Xác suất có điều kiện được định nghĩa là $$p(y \mid x) = p(x, y)/p(x)$$. Nhân cả hai vế với $$p(x)$$, ta được **quy tắc nhân** (product rule): phân phối đồng thời bằng phân phối biên nhân với phân phối có điều kiện,

$$
p(x, y) = p(x)\, p(y \mid x) .
$$

Trong bảng về chiếc ô: trời mưa có xác suất 0.30, và 0.80 số ngày mưa có mang ô, nên mưa và có mang ô có xác suất $$0.30 \cdot 0.80 = 0.24$$.

Áp dụng quy tắc này lặp đi lặp lại cho một dãy $$T$$ biến $$x_1, \dots, x_T$$, mỗi lần tách biến cuối cùng ra, ta được **quy tắc chuỗi của xác suất** (chain rule of probability). ($$\prod$$ nghĩa là "nhân tất cả lại", cũng như $$\sum$$ nghĩa là "cộng tất cả lại".)

$$
p(x_1, \dots, x_T) = p(x_1)\, p(x_2 \mid x_1)\, p(x_3 \mid x_1, x_2) \cdots = \prod_{t=1}^{T} p(x_t \mid x_1, \dots, x_{t-1}) .
$$

Công thức này chính xác tuyệt đối: không cần giả định độc lập nào. Mọi [[Language Models|mô hình ngôn ngữ]] tự hồi quy (autoregressive), tức mô hình viết văn bản từng token một từ trái sang phải, đều dựa trên nó. Một bảng phân phối đồng thời cho chỉ 3 token, với bộ từ vựng 50,000 token, sẽ cần $$50{,}000^3 = 1.25 \times 10^{14}$$ ô, mỗi tổ hợp một ô. Thay vào đó, một mạng nơ-ron dự đoán token tiếp theo khi biết các token trước, và quy tắc chuỗi nhân các dự đoán đó lại thành xác suất của cả đoạn văn. Nếu bạn giả định các token độc lập với nhau, mọi thừa số sẽ rút gọn thành $$p(x_t)$$, và mô hình sẽ bỏ qua hoàn toàn các từ đứng trước.

## Đổi biến trong hàm mật độ {#changing-variables-in-a-density}

Khi cho một biến ngẫu nhiên đi qua một hàm, mật độ của nó thay đổi. Lấy $$X$$ **phân phối đều** (uniform) trên $$[0, 1]$$: không giá trị nào giữa 0 và 1 được ưu tiên, nên mật độ của nó bằng 1 ở mọi nơi trên đoạn đó. Giờ bình phương nó, $$Y = X^2$$. Xác suất đi theo các giá trị của nó. $$X$$ nằm giữa 0 và 0.2 với xác suất 0.2. Đúng khi đó $$Y$$ nằm giữa 0 và $$0.2^2 = 0.04$$, nên khoảng này cũng có xác suất 0.2. Nó hẹp hơn năm lần, và mật độ trung bình trên đó là $$0.2/0.04 = 5$$ thay vì 1. Ở đầu kia, $$0.8 \le x \le 1$$ trở thành $$0.64 \le y \le 1$$, rộng hơn (0.36 thay vì 0.2), nên mật độ trung bình giảm xuống $$0.2/0.36 \approx 0.56$$ (Hình 3).

<figure class="nb-fig">
<svg viewBox="0 0 600 260" width="600" role="img" aria-label="Trái: đường cong y = x bình phương biến năm lát bằng nhau trên trục x thành các lát không bằng nhau trên trục y. Phải: mật độ của Y, cao gần 0 và thấp gần 1, với năm cột có diện tích bằng nhau">
<text class="tb" x="40" y="22">y = x² co giãn không đều</text>
<line class="ax" x1="40" y1="215" x2="240" y2="215"/>
<line class="ax" x1="40" y1="215" x2="40" y2="40"/>
<path class="grid" d="M76.0,215 L76.0,208.4 L40,208.4"/>
<path class="grid" d="M112.0,215 L112.0,188.6 L40,188.6"/>
<path class="grid" d="M148.0,215 L148.0,155.6 L40,155.6"/>
<path class="grid" d="M184.0,215 L184.0,109.4 L40,109.4"/>
<path class="grid" d="M220.0,215 L220.0,50.0 L40,50.0"/>
<rect class="f2" x="40" y="211" width="36" height="8"/>
<rect class="f2" x="36" y="208.4" width="8" height="6.6"/>
<rect class="f3" x="184" y="211" width="36" height="8"/>
<rect class="f3" x="36" y="50.0" width="8" height="59.4"/>
<path class="c1 thick" d="M40.0,215.0 L44.5,214.9 L49.0,214.6 L53.5,214.1 L58.0,213.3 L62.5,212.4 L67.0,211.3 L71.5,209.9 L76.0,208.4 L80.5,206.6 L85.0,204.7 L89.5,202.5 L94.0,200.2 L98.5,197.6 L103.0,194.8 L107.5,191.8 L112.0,188.6 L116.5,185.2 L121.0,181.6 L125.5,177.8 L130.0,173.8 L134.5,169.5 L139.0,165.1 L143.5,160.4 L148.0,155.6 L152.5,150.5 L157.0,145.3 L161.5,139.8 L166.0,134.1 L170.5,128.3 L175.0,122.2 L179.5,115.9 L184.0,109.4 L188.5,102.7 L193.0,95.8 L197.5,88.7 L202.0,81.3 L206.5,73.8 L211.0,66.1 L215.5,58.1 L220.0,50.0"/>
<text class="ts tc" x="40" y="234">0</text>
<text class="ts tc" x="76" y="234">0.2</text>
<text class="ts tc" x="184" y="234">0.8</text>
<text class="ts tc" x="220" y="234">1</text>
<text class="ts" text-anchor="end" x="31" y="212">0.04</text>
<text class="ts" text-anchor="end" x="31" y="113">0.64</text>
<text class="ts" text-anchor="end" x="31" y="54">1</text>
<text class="t tc" x="130" y="254">x</text>
<text class="t tc" x="16" y="150">y</text>
<text class="tb" x="330" y="22">mật độ của Y</text>
<rect class="f2" fill-opacity="0.45" x="330.0" y="55.0" width="9.6" height="160.0"/>
<rect class="fm" fill-opacity="0.1" x="339.6" y="161.7" width="28.8" height="53.3"/>
<rect class="fm" fill-opacity="0.1" x="368.4" y="183.0" width="48.0" height="32.0"/>
<rect class="fm" fill-opacity="0.1" x="416.4" y="192.1" width="67.2" height="22.9"/>
<rect class="f3" fill-opacity="0.45" x="483.6" y="197.2" width="86.4" height="17.8"/>
<line class="ax" x1="330" y1="215" x2="580" y2="215"/>
<line class="ax" x1="330" y1="215" x2="330" y2="40"/>
<path class="c1 thick" d="M332.2,49.1 L333.0,71.5 L333.7,86.7 L334.5,97.9 L335.2,106.7 L336.0,113.7 L336.7,119.5 L337.5,124.4 L338.2,128.6 L339.0,132.3 L339.7,135.6 L340.5,138.5 L341.2,141.1 L342.0,143.4 L342.7,145.6 L343.5,147.5 L344.2,149.3 L345.0,151.0 L345.7,152.5 L346.5,154.0 L347.2,155.3 L348.0,156.6 L348.7,157.8 L349.5,158.9 L350.2,159.9 L351.0,160.9 L351.7,161.8 L352.5,162.7 L353.2,163.6 L354.0,164.4 L356.4,166.8 L363.8,172.3 L371.1,176.4 L378.5,179.4 L385.9,181.8 L393.2,183.8 L400.6,185.5 L408.0,186.9 L415.3,188.2 L422.7,189.3 L430.1,190.2 L437.4,191.1 L444.8,191.9 L452.2,192.6 L459.5,193.2 L466.9,193.8 L474.2,194.4 L481.6,194.9 L489.0,195.3 L496.3,195.8 L503.7,196.2 L511.1,196.6 L518.4,196.9 L525.8,197.3 L533.2,197.6 L540.5,197.9 L547.9,198.2 L555.3,198.5 L562.6,198.7 L570.0,199.0"/>
<text class="ts tc" x="340" y="234">0.04</text>
<text class="ts tc" x="368" y="234">0.16</text>
<text class="ts tc" x="416" y="234">0.36</text>
<text class="ts tc" x="484" y="234">0.64</text>
<text class="ts tc" x="570" y="234">1</text>
<text class="ts" text-anchor="end" x="323" y="187">1</text>
<text class="ts" text-anchor="end" x="323" y="123">3</text>
<text class="ts" text-anchor="end" x="323" y="59">5</text>
<text class="t tc" x="450" y="254">y</text>
<text class="f1" font-size="13" x="385" y="125">p(y) = 1/(2√y)</text>
</svg>
<figcaption>Hình 3. Khối lượng được giữ nguyên, mật độ thì không. Trái: y = x² nén một phần năm trục x màu cam và kéo giãn một phần năm màu xanh lá. Phải: mỗi cột trong năm cột đều chứa xác suất 0.2, nên cột hẹp thì cao, cột rộng thì thấp; khi chia lát ngày càng mỏng, chúng trở thành hàm mật độ 1/(2√y) (tính toán).</figcaption>
</figure>

Ở đây xác suất không thể tự sinh ra hay biến mất. Nó chỉ có thể bị nén lại hoặc kéo giãn ra.

Giờ đến quy tắc tổng quát. Cho $$y = g(x)$$, trong đó $$g$$ là hàm một-một: mỗi $$y$$ đến từ đúng một $$x$$. Viết $$p_X$$ cho mật độ của $$X$$ và $$p_Y$$ cho mật độ của $$Y$$. Một khoảng rất nhỏ có độ rộng $$\lvert dx \rvert$$ quanh $$x$$ được biến thành một khoảng có độ rộng $$\lvert dy \rvert$$ quanh $$y$$, và cả hai chứa cùng một xác suất, bằng chiều cao nhân độ rộng: $$p_Y(y)\,\lvert dy \rvert = p_X(x)\,\lvert dx \rvert$$. Chia cho $$\lvert dy \rvert$$:

$$
p_Y(y) = p_X(x)\, \left\lvert \frac{dx}{dy} \right\rvert, \qquad x = g^{-1}(y) .
$$

Ở đây $$g^{-1}$$ là hàm ngược, trả lại giá trị $$x$$ ứng với $$y$$. Trong ví dụ, $$x = \sqrt{y}$$ và $$p_X(x) = 1$$. Đạo hàm của $$\sqrt{y}$$ là $$\frac{1}{2\sqrt{y}}$$, nên $$p_Y(y) = 1 \cdot \frac{1}{2\sqrt{y}}$$. Kiểm tra với khoảng lúc nãy: $$P(Y \le 0.04) = \int_0^{0.04} \frac{dy}{2\sqrt{y}} = \sqrt{0.04} = 0.2$$ ✓.

Trong không gian nhiều chiều, một độ dốc không đủ để mô tả sự kéo giãn. Gần một điểm, $$\mathbf{y} = g(\mathbf{x})$$ hoạt động như ma trận các đạo hàm riêng của nó, tức [[Jacobian and Hessian|Jacobian]] $$J$$, và một ma trận co giãn thể tích theo [[Matrices|định thức]] của nó, viết là $$\det J$$. Vậy $$p_Y(\mathbf{y}) = p_X(\mathbf{x}) / \lvert \det J \rvert$$. Nếu $$g$$ nhân đôi cả hai tọa độ của một điểm trong mặt phẳng, diện tích tăng gấp 4, và mật độ giảm còn một phần tư. Normalizing flow, loại mô hình biến nhiễu ngẫu nhiên đơn giản thành ảnh hay dữ liệu khác qua từng bước, được xây trên công thức này. Với biến rời rạc thì không có hệ số này, vì xác suất của chúng là khối lượng, không phải khối lượng trên một đơn vị độ dài.

## Phân phối là đầu ra của mô hình {#distributions-as-model-outputs}

Phần lớn các phân phối có tên đều gắn với một câu chuyện về cách dữ liệu sinh ra. Nếu câu chuyện khớp với dữ liệu của bạn thì bạn dùng được công thức. Trong bảng, $$k$$ là giá trị mà bạn muốn biết xác suất, còn $$\binom{n}{k}$$ đếm số cách chọn $$k$$ trong $$n$$ vật: $$\binom{3}{2} = 3$$. $$k!$$ là $$1 \cdot 2 \cdots k$$, nên $$3! = 6$$. $$\lambda$$ (lambda) là số sự kiện trung bình trên một đơn vị thời gian, chẳng hạn 2 cuộc gọi mỗi giờ. Cột cuối cho giá trị trung bình về lâu dài (kỳ vọng) và một thước đo độ phân tán (phương sai). Cả hai được giải thích trong bài tiếp theo, [[Expectation and Variance]].

| phân phối | câu chuyện | công thức | kỳ vọng, phương sai |
|---|---|---|---|
| **Bernoulli**($$p$$) | một phép thử có/không | $$P(1) = p$$ | $$p$$, $$p(1-p)$$ |
| **Categorical**($$p_1, \dots, p_K$$) | một lần gieo xúc xắc $$K$$ mặt: một lớp, một token | $$P(k) = p_k$$ | (là nhãn, không phải số) |
| **Nhị thức** (binomial)($$n, p$$) | số lần thành công trong $$n$$ phép thử độc lập có cùng $$p$$ | $$\binom{n}{k} p^k (1-p)^{n-k}$$ | $$np$$, $$np(1-p)$$ |
| **Poisson**($$\lambda$$) | số sự kiện hiếm, độc lập, xảy ra với tần suất trung bình ổn định | $$e^{-\lambda} \lambda^k / k!$$ | $$\lambda$$, $$\lambda$$ |
| **Đều** (uniform)($$a, b$$) | mọi giá trị trong $$[a, b]$$, không giá trị nào được ưu tiên | $$1/(b-a)$$ trên đoạn đó | $$(a+b)/2$$, $$(b-a)^2/12$$ |
| **Mũ** (exponential)($$\lambda$$) | thời gian chờ đến sự kiện tiếp theo như vậy | $$\lambda e^{-\lambda x}$$ | $$1/\lambda$$, $$1/\lambda^2$$ |

Ví dụ, tung một đồng xu cân đối 3 lần. Số mặt ngửa có phân phối nhị thức với $$n = 3$$ và $$p = 0.5$$, và hai mặt ngửa có xác suất $$3 \cdot 0.5^2 \cdot 0.5 = 0.375$$.

[[Gaussian Distribution|Phân phối Gauss]] có bài riêng. Câu chuyện của nó là tổng của nhiều tác động nhỏ.

**Poisson là nhị thức với rất nhiều phép thử và $$p$$ rất nhỏ.** Giả sử một sự kiện xảy ra trung bình $$\lambda$$ lần mỗi giờ. Chia giờ đó thành $$n$$ khe ngắn, mỗi khe chứa một sự kiện với xác suất $$\lambda/n$$, độc lập với các khe khác. Khi đó số sự kiện có phân phối nhị thức. Giờ cho $$n$$ tăng. Khả năng không có sự kiện trong bất kỳ khe nào là $$(1 - \lambda/n)^n$$. Với $$\lambda = 2$$, nó bằng 0.107 khi có 10 khe và 0.1351 khi có 1,000 khe, và tiến tới $$e^{-2} \approx 0.1353$$. Nói chung nó tiến tới $$e^{-\lambda}$$, đúng bằng công thức Poisson tại $$k = 0$$.

Một bộ dữ liệu kinh điển đếm số kỵ binh Phổ chết vì bị ngựa đá. Nó có 200 quan sát, mỗi quan sát là một quân đoàn trong một năm, và trung bình là 0.61 người chết: $$(65 \cdot 1 + 22 \cdot 2 + 3 \cdot 3 + 1 \cdot 4)/200 = 122/200$$. Lấy Poisson với $$\lambda = 0.61$$ rồi nhân mỗi xác suất với 200. Với 0 người chết, ta được $$200 \cdot e^{-0.61} \approx 108.7$$. Mọi dự đoán đều lệch không quá 2 so với số quan sát được:

| Số người chết trong năm | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Quan sát được | 109 | 65 | 22 | 3 | 1 |
| Poisson(0.61) dự đoán | 108.7 | 66.3 | 20.2 | 4.1 | 0.6 |

Phương sai của các số quan sát được cũng là 0.61. Điều này khớp, vì Poisson có trung bình và phương sai bằng nhau (xem bảng đầu tiên). Nếu phương sai của số đếm thực tế lớn hơn hẳn trung bình thì câu chuyện không khớp: các sự kiện xảy ra thành cụm, hoặc tần suất của chúng thay đổi.

**Phân phối mũ không có trí nhớ.** Chờ lâu hơn $$t$$ nghĩa là không có sự kiện nào trong khoảng thời gian $$t$$, nên $$P(X > t) = e^{-\lambda t}$$. Giả sử bạn đã chờ $$s$$. Khả năng phải chờ thêm ít nhất $$t$$ nữa là $$P(X > s + t \mid X > s) = e^{-\lambda(s + t)}/e^{-\lambda s} = e^{-\lambda t}$$, như thể bạn vừa mới đến. Điều này mô tả phân rã phóng xạ, trong đó một nguyên tử cũ có khả năng phân rã trong giờ tới y như một nguyên tử mới. Nó không mô tả một cỗ máy bị mòn dần, thứ càng cũ càng dễ hỏng.

Các phân phối có tên là những viên gạch xây nên các mô hình học máy:

- [[Logistic Regression]] cho ra một phân phối Bernoulli trên hai lớp, như thư rác hay không phải thư rác; [[Softmax]] cho ra một phân phối categorical trên $$K$$ lớp, như mười chữ số.
- [[Language Models]] là các phân phối có điều kiện $$p(\text{next token} \mid \text{previous tokens})$$, và văn bản được sinh ra bằng cách rút ngẫu nhiên token tiếp theo từ chúng, lặp đi lặp lại.
- [[Bayes' Theorem]] chuyển $$p(x \mid y)$$ thành $$p(y \mid x)$$.
- [[Maximum Likelihood Estimation]] chọn các tham số của một phân phối sao cho dữ liệu quan sát được có xác suất cao nhất.
- [[Gaussian Mixture Models and EM]] và [[Diffusion Models]] xây các phân phối phức tạp từ các phân phối Gauss: cái thứ nhất cộng vài phân phối lại với nhau, cái thứ hai dùng một chuỗi dài các bước ngẫu nhiên nhỏ.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Gieo hai con xúc xắc cân đối. Xác suất để tổng của chúng ít nhất là 10 bằng bao nhiêu?</summary>

Tổng 10 có 3 kết cục, (4,6), (5,5), (6,4); tổng 11 có 2; tổng 12 có 1. Vậy $$P(S \ge 10) = (3 + 2 + 1)/36 = 6/36 = 1/6$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">$$X$$ phân phối đều trên $$[0, 0.25]$$. Mật độ của nó là bao nhiêu, mật độ lớn hơn 1 có được phép không, và $$P(X = 0.1)$$ bằng bao nhiêu?</summary>

Mật độ bằng $$1/0.25 = 4$$ trên đoạn đó, để diện tích bằng $$4 \cdot 0.25 = 1$$. Điều này được phép: mật độ là xác suất trên mỗi đơn vị của $$x$$, và chỉ diện tích mới không được vượt quá 1. $$P(X = 0.1) = 0$$, vì một điểm đơn lẻ có độ rộng bằng 0; còn $$P(0.1 \le X \le 0.2) = 4 \cdot 0.1 = 0.4$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Hai biến nhị phân $$X, Y$$ có $$p(0, 0) = 0.1$$, $$p(0, 1) = 0.3$$, $$p(1, 0) = 0.2$$ và $$p(1, 1) = 0.4$$. Tìm $$P(Y = 1)$$ và $$P(Y = 1 \mid X = 0)$$. $$X$$ và $$Y$$ có độc lập không?</summary>

$$p(x, y)$$ viết $$x$$ trước, nên $$p(0, 1)$$ nghĩa là $$X = 0$$ và $$Y = 1$$. Phân phối biên: cộng các ô có $$Y = 1$$, $$P(Y = 1) = 0.3 + 0.4 = 0.7$$. Có điều kiện: giữ lại các ô có $$X = 0$$, cộng lại được $$0.1 + 0.3 = 0.4$$, rồi chia: $$0.3/0.4 = 0.75$$. Biết $$X = 0$$ đã đưa xác suất từ 0.7 lên 0.75, nên chúng phụ thuộc nhau, dù chỉ một chút. Phép thử bằng tích cũng cho kết quả như vậy: $$P(X = 0)\,P(Y = 1) = 0.4 \cdot 0.7 = 0.28 \ne 0.3$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Lấy $$X$$ và $$Y$$ trong câu hỏi trước. Có người nói "$$P(Y = 1 \mid X = 0) = 0.75$$, nên cũng có $$P(X = 0 \mid Y = 1) = 0.75$$." Đúng không?</summary>

Không. $$P(X = 0 \mid Y = 1) = p(0, 1)/P(Y = 1) = 0.3/0.7 \approx 0.43$$. Cả hai xác suất có điều kiện đều có $$p(0, 1) = 0.3$$ ở tử số, nhưng cái thứ nhất chia cho $$P(X = 0) = 0.4$$, còn cái thứ hai chia cho $$P(Y = 1) = 0.7$$. Chuyển từ cái này sang cái kia là việc của [[Bayes' Theorem|định lý Bayes]].

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình ngôn ngữ cho $$p(x_1) = 0.5$$, $$p(x_2 \mid x_1) = 0.2$$ và $$p(x_3 \mid x_1, x_2) = 0.1$$. Nó gán xác suất bao nhiêu cho đoạn văn bản ba token này, và phép tính đó có giả định các token độc lập không?</summary>

Theo quy tắc chuỗi, $$0.5 \cdot 0.2 \cdot 0.1 = 0.01$$. Không có giả định độc lập nào: mỗi thừa số đều lấy điều kiện theo mọi thứ đứng trước nó, và quy tắc nhân làm cho phép phân tích này chính xác (xem [Quy tắc nhân và quy tắc chuỗi](#the-product-rule-and-the-chain-rule)).

</details>

## Tìm hiểu thêm {#learn-more}

- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): các phần về biến ngẫu nhiên, hàm khối lượng xác suất, phân phối liên tục và phân phối đồng thời.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 6 (Probability and Distributions), các mục về xác suất rời rạc và liên tục, quy tắc tổng, quy tắc nhân và định lý Bayes.
- [Deep Learning book](https://www.deeplearningbook.org/): chương 3, mục 3.2–3.9 (từ biến ngẫu nhiên đến các phân phối thường gặp).
- [CS229](https://cs229.stanford.edu/section/cs229-prob.pdf): tài liệu ôn tập lý thuyết xác suất đi kèm bài giảng.
- [MIT RES.6-012, Lecture 11](https://ocw.mit.edu/courses/res-6-012-introduction-to-probability-spring-2018/resources/mitres_6_012s18_l11/) (Tsitsiklis): video và slide về phân phối của một hàm của biến ngẫu nhiên, giảng phép đổi biến một cách chậm rãi. Về ứng dụng trong mô hình sinh, xem [ghi chú của Stanford CS236 về normalizing flow](https://deepgenerativemodels.github.io/notes/flow/).
- [Dữ liệu ngựa đá](https://vincentarelbundock.github.io/Rdatasets/doc/vcd/HorseKicks.html): các số đếm dùng ở trên, từ von Bortkiewicz (1898).

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Từ khối lượng đến mật độ, với thời điểm T mà xe buýt đến, theo một phân phối giả định có mật độ p(t) = t² e<sup>−t/4</sup>/128. (a, b) Khối lượng xác suất theo các ô 5 phút và 2.5 phút, vẽ cùng thang đo. Các cột màu cam phủ cùng một khoảng, từ phút 15 đến phút 20, và tổng của chúng vẫn là 0.15 dù từng cột nhỏ lại. (Các cột cộng lại được 0.98; 0.02 còn lại nằm sau phút 30.)

(c) Cũng các khối lượng đó, khi chia cho độ rộng ô thì không nhỏ lại nữa: mỗi bậc của các ô 5 phút (xám) là trung bình của hai bậc 2.5 phút (xanh dương) trên cùng khoảng đó. Khi độ rộng ô tiến về 0, chúng trở thành hàm mật độ (đen), có đơn vị là xác suất trên mỗi phút, và P(15 ≤ T ≤ 20) là phần diện tích màu cam dưới đường cong, cũng bằng 0.15.

</div>
