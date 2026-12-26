---
title: Random Variables and Distributions
subtitle: "Biến ngẫu nhiên và phân phối"
status: seed
updated: 2026-12-25
order: 1
tags: [probability]
aliases: [Random Variable, Probability Distribution]
---
> **Vì sao quan trọng?** Dữ liệu có nhiễu, nhãn không chắc chắn, và nhiều mô hình (bộ phân loại, mô hình ngôn ngữ, mô hình sinh – generative model) không đưa ra một đáp án duy nhất — chúng đưa ra một phân phối xác suất trên các đáp án. Biến ngẫu nhiên và phân phối là ngôn ngữ để nói về tất cả những điều đó.

**Cần biết trước:** [[Derivatives]] (mật độ là đạo hàm của CDF) · [[Vectors]] (vector ngẫu nhiên)<br>**Đọc tiếp:** [[Expectation and Variance]] · [[Bayes' Theorem]] · [[Gaussian Distribution]] · [[Maximum Likelihood and MAP Estimation]]
{: .nb-path}

## Một con số do may rủi quyết định {#a-number-decided-by-chance}
**Biến ngẫu nhiên** (random variable) là một con số mà giá trị của nó phụ thuộc vào may rủi: tổng hai viên xúc xắc, nhiệt độ ngày mai, token tiếp theo mà một mô hình ngôn ngữ sinh ra (dưới dạng chỉ số trong bộ từ vựng). Về mặt hình thức, nó là một hàm đi từ các kết cục tới các con số: "tổng hai xúc xắc" biến kết cục (3, 4) thành 7. Trước khi làm thí nghiệm, bạn không biết giá trị của nó, nhưng bạn biết mỗi giá trị có khả năng xảy ra đến đâu. Bảng hay đường cong mô tả "khả năng đến đâu" đó chính là **phân phối** (distribution).

Có hai loại:

- **Rời rạc** (giá trị đếm được: xúc xắc, lớp, token): mỗi giá trị có một xác suất, và tổng chiều cao các cột bằng 1.
- **Liên tục** (số thực: chiều cao, một trọng số trong mạng nơ-ron): mỗi giá trị chính xác riêng lẻ có xác suất bằng 0; xác suất nằm ở các **khoảng**, dưới dạng diện tích dưới một đường cong mật độ.

## Biến rời rạc: khối lượng xác suất {#discrete-variables-probability-mass}
Hàm khối lượng xác suất (probability mass function, PMF) $$p(x) = P(X = x)$$ thỏa mãn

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

**Hai viên xúc xắc.** Gọi $$S$$ là tổng của hai viên xúc xắc cân đối. Có $$36$$ kết cục đồng khả năng.

1. $$P(S = 7)$$: các cặp (1,6), (2,5), (3,4), (4,3), (5,2), (6,1) — $$6/36 = 1/6$$.
2. Xác suất tích lũy: $$P(S \le 4) = P(2) + P(3) + P(4) = (1 + 2 + 3)/36 = 6/36 = 1/6$$.

## Biến liên tục: mật độ xác suất {#continuous-variables-probability-density}
Hàm mật độ xác suất (probability density function, PDF) $$p(x) \ge 0$$ thỏa mãn $$\int p(x)\,dx = 1$$, và

$$
P(a \le X \le b) = \int_a^b p(x)\, dx .
$$

Mật độ là xác suất *trên một đơn vị* của $$x$$: với một độ rộng rất nhỏ $$\Delta x$$, $$P(x \le X \le x + \Delta x) \approx p(x)\,\Delta x$$. Vì vậy mật độ có thể lớn hơn 1 (nếu độ rộng đủ nhỏ, tích của chúng vẫn nhỏ hơn 1), còn một điểm đơn lẻ, có độ rộng 0, thì có xác suất 0. Chỉ có diện tích mới là xác suất.

Hình 2 dựng một hàm mật độ như giới hạn của một PMF. Chia thời gian chờ thành các ô 5 phút, mỗi ô nhận một khối lượng xác suất; chia đôi các ô thì mỗi cột cũng giảm khoảng một nửa. Chia mỗi khối lượng cho độ rộng ô của nó sẽ giữ cho chiều cao ổn định, và khi chuyển qua giới hạn, các cột vẽ nên một đường cong trơn mà diện tích dưới nó trên một khoảng chính là xác suất của khoảng đó.

<figure class="nb-fig">
<img src="/assets/img/notebook/random-variables-discrete-to-continuous.png" alt="Ba hình con về một chuyến xe buýt đến sau 2 giờ chiều t phút, t từ 0 đến 30. a: biểu đồ cột khối lượng xác suất theo các ô 5 phút, lần lượt là 0.13, 0.32, 0.27, 0.15, 0.07 và 0.03, ô từ 15 đến 20 được tô cam. b: tương tự nhưng với các ô 2.5 phút, cùng thang đo, các cột cao khoảng một nửa, hai ô từ 15 đến 20 được tô cam và ghi 0.09 + 0.06 = 0.15. c: mỗi khối lượng chia cho độ rộng ô của nó, vẽ thành bậc thang màu xám cho các ô 5 phút và màu xanh dương cho các ô 2.5 phút; cả hai đều bám theo một đường cong mật độ trơn màu đen, đạt đỉnh gần t = 8 ở mức khoảng 0.068 trên mỗi phút, và phần diện tích dưới đường cong từ 15 đến 20 được tô cam, ghi 0.15." loading="lazy">
<figcaption>Hình 2. Từ khối lượng đến mật độ, với thời điểm T mà xe buýt đến, theo một phân phối giả định có mật độ p(t) = t² e<sup>−t/4</sup>/128. (a, b) Khối lượng xác suất theo các ô 5 phút và 2.5 phút, vẽ cùng thang đo. Các cột màu cam phủ cùng một khoảng, từ phút 15 đến phút 20, và tổng của chúng vẫn là 0.15 dù từng cột nhỏ lại. (Các cột cộng lại được 0.98; 0.02 còn lại nằm sau phút 30.) (c) Cũng các khối lượng đó, khi chia cho độ rộng ô thì không nhỏ lại nữa: mỗi bậc của các ô 5 phút (xám) là trung bình của hai bậc 2.5 phút (xanh dương) trên cùng khoảng đó. Khi độ rộng ô tiến về 0, chúng trở thành hàm mật độ (đen), có đơn vị là xác suất trên mỗi phút, và P(15 ≤ T ≤ 20) là phần diện tích màu cam dưới đường cong, cũng bằng 0.15.
<span class="nb-credit">Hình vẽ riêng cho notebook này (tính toán), phỏng theo ví dụ xe buýt của Chris Piech, <a href="https://chrispiech.github.io/probabilityForComputerScientists/en/part2/continuous/">Probability for Computer Scientists</a>, "Continuous Distribution".</span></figcaption>
</figure>

**Ví dụ: phân phối mũ.** Với $$p(x) = e^{-x}$$ khi $$x \ge 0$$:

$$
P(0.5 \le X \le 1.5) = \int_{0.5}^{1.5} e^{-x}\,dx = e^{-0.5} - e^{-1.5} \approx 0.6065 - 0.2231 = 0.3834 .
$$

Và $$p(0) = 1$$ trong khi $$P(X = 0) = 0$$: mật độ không phải là xác suất. (Một phân phối Gauss với $$\sigma = 0.1$$ thậm chí có mật độ đỉnh khoảng 4; điều đó hoàn toàn bình thường.)

**CDF.** Với cả hai loại biến, hàm phân phối tích lũy $$F(x) = P(X \le x)$$ tăng dần từ 0 lên 1. Với biến liên tục, $$p(x) = F'(x)$$ — mật độ là độ dốc của CDF.

## Nhiều biến: phân phối đồng thời, biên, có điều kiện {#several-variables-joint-marginal-conditional}
**Phân phối đồng thời** (joint distribution) $$p(x, y)$$ cho biết xác suất của từng *tổ hợp* giá trị. Một bảng nhỏ sẽ giúp mọi thứ cụ thể hơn. Gọi $$W$$ là thời tiết và $$U$$ là việc một người có mang ô hay không:

|  | mang ô (umbrella) | không mang ô | tổng hàng |
|---|---|---|---|
| mưa (rain) | 0.24 | 0.06 | 0.30 |
| nắng (sun) | 0.07 | 0.63 | 0.70 |
| tổng cột | 0.31 | 0.69 | 1.00 |

Chỉ từ bảng này, ta làm được ba phép toán.

- **Phân phối biên** (marginal — cộng gộp những gì ta không quan tâm): $$p(x) = \sum_y p(x, y)$$. Các tổng hàng chính là phân phối của riêng thời tiết, $$P(\text{rain}) = 0.24 + 0.06 = 0.30$$. Chúng nằm ở *lề* (margin) của bảng, nên mới có tên như vậy.
- **Phân phối có điều kiện** (conditional — phóng to vào một phần rồi chuẩn hóa lại): $$p(y \mid x) = p(x, y) / p(x)$$, và theo chiều ngược lại $$p(x \mid y) = p(x, y) / p(y)$$. Để tính $$P(\text{rain} \mid \text{umbrella})$$, chỉ giữ cột "mang ô" (tổng 0.31) rồi co giãn nó sao cho tổng bằng 1: $$0.24 / 0.31 \approx 0.77$$. Chia cho $$p(y)$$, ở đây là $$P(\text{umbrella}) = 0.31$$, chính là phép co giãn đó; không có nó, tổng của cột sẽ là 0.31 chứ không phải 1.
- **Độc lập:** $$p(x, y) = p(x)\,p(y)$$ với mọi ô, nghĩa là biết $$x$$ không làm thay đổi phân phối của $$y$$. Ở đây $$P(\text{rain})\,P(\text{umbrella}) = 0.30 \cdot 0.31 = 0.093$$, khác xa giá trị thực 0.24, nên thời tiết và việc mang ô là phụ thuộc nhau. Độc lập là một giả định mạnh: naive Bayes và giả định dữ liệu huấn luyện i.i.d. đều dựa vào nó, nhưng dữ liệu thật (chuỗi thời gian, các mẫu bị trùng lặp) thường vi phạm giả định này.

Lưu ý rằng $$P(\text{rain} \mid \text{umbrella}) \approx 0.77$$ không phải là $$P(\text{umbrella} \mid \text{rain}) = 0.24 / 0.30 = 0.80$$. Chuyển từ xác suất có điều kiện này sang xác suất có điều kiện kia là việc của [[Bayes' Theorem|định lý Bayes]].

**Lại là hai viên xúc xắc.** Xét điều kiện và tính độc lập giữa tổng $$S$$ của hai viên xúc xắc và viên thứ nhất $$D_1$$:

1. Có điều kiện: biết viên thứ nhất ra 3, muốn $$S = 7$$ thì viên thứ hai phải ra 4, nên $$P(S = 7 \mid D_1 = 3) = 1/6$$ — bằng đúng $$P(S = 7)$$. Biết một viên không làm thay đổi khả năng ra tổng 7.
2. Nhưng $$P(S = 12 \mid D_1 = 3) = 0$$, trong khi $$P(S = 12) = 1/36$$: $$S$$ và $$D_1$$ **không** độc lập.

Với biến liên tục, thay tổng bằng tích phân: $$p(x) = \int p(x, y)\,dy$$.

## Quy tắc nhân và quy tắc chuỗi {#the-product-rule-and-the-chain-rule}
Nhân hai vế của định nghĩa xác suất có điều kiện với $$p(x)$$, ta được **quy tắc nhân** (product rule): phân phối đồng thời bằng phân phối biên nhân với phân phối có điều kiện,

$$
p(x, y) = p(x)\, p(y \mid x) .
$$

Áp dụng lặp đi lặp lại cho một dãy $$x_1, \dots, x_T$$ (mỗi lần tách biến cuối cùng ra), ta được **quy tắc chuỗi của xác suất** (chain rule of probability):

$$
p(x_1, \dots, x_T) = p(x_1)\, p(x_2 \mid x_1)\, p(x_3 \mid x_1, x_2) \cdots = \prod_{t=1}^{T} p(x_t \mid x_1, \dots, x_{t-1}) .
$$

Công thức này chính xác tuyệt đối: không cần giả định độc lập nào. Nó là bản thiết kế của mọi [[Language Models|mô hình ngôn ngữ]] tự hồi quy (autoregressive). Một bảng phân phối đồng thời cho chỉ 3 token, với bộ từ vựng 50,000 từ, sẽ cần $$50{,}000^3 \approx 1.25 \times 10^{14}$$ ô. Thay vào đó, một mạng nơ-ron dự đoán "token tiếp theo khi biết các token trước", và quy tắc chuỗi nhân các dự đoán đó lại thành xác suất của cả đoạn văn. Giả định độc lập là thứ bạn thêm vào khi muốn đơn giản hóa: nếu các token độc lập với nhau, mọi thừa số sẽ rút gọn thành $$p(x_t)$$ và mô hình sẽ bỏ qua ngữ cảnh hoàn toàn.

## Phân phối là đầu ra của mô hình {#distributions-as-model-outputs}
Các phân phối có tên thường gặp: **Bernoulli** (một lần tung đồng xu, tham số $$p$$), **categorical** (một lần gieo con xúc xắc $$K$$ mặt — đầu ra của một bộ phân loại), **đều** (uniform), **mũ** (exponential, $$p(x) = \lambda e^{-\lambda x}$$), và [[Gaussian Distribution|phân phối Gauss]].

Chúng là những viên gạch xây nên các mô hình học máy:

- [[Logistic Regression]] cho ra một phân phối Bernoulli trên hai lớp; [[Softmax]] cho ra một phân phối categorical trên $$K$$ lớp.
- [[Language Models]] là các phân phối có điều kiện $$p(\text{next token} \mid \text{previous tokens})$$, và sinh văn bản chính là lấy mẫu từ chúng.
- [[Bayes' Theorem]] là quy tắc xác suất có điều kiện ở trên, được lật ngược lại.
- [[Maximum Likelihood Estimation]] chọn các tham số của một phân phối sao cho dữ liệu quan sát được có xác suất cao nhất.
- [[Gaussian Mixture Models and EM]] và [[Diffusion Models]] mô tả dữ liệu bằng hỗn hợp và chuỗi các phân phối đơn giản.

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

Phân phối biên: $$P(Y = 1) = 0.3 + 0.4 = 0.7$$. Có điều kiện: giữ lại hàng $$X = 0$$ (tổng 0.4) rồi chuẩn hóa lại, $$0.3/0.4 = 0.75$$. Vì $$0.75 \ne 0.7$$ (tương đương, $$P(X = 0)\,P(Y = 1) = 0.28 \ne 0.3$$), chúng phụ thuộc nhau, dù chỉ một chút.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vẫn bảng đó. Có người nói "$$P(Y = 1 \mid X = 0) = 0.75$$, nên cũng có $$P(X = 0 \mid Y = 1) = 0.75$$." Đúng không?</summary>

Không. $$P(X = 0 \mid Y = 1) = p(0, 1)/P(Y = 1) = 0.3/0.7 \approx 0.43$$. Hai xác suất có điều kiện có chung xác suất đồng thời ở tử số nhưng chia cho hai phân phối biên khác nhau; chuyển từ cái này sang cái kia là việc của [[Bayes' Theorem|định lý Bayes]].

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
