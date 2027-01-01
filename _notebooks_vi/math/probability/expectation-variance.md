---
title: Expectation and Variance
subtitle: "Kỳ vọng và phương sai"
updated: 2027-01-01
order: 2
tags: [probability]
aliases: [Expectation, Variance]
---

> **Vì sao quan trọng?** Loss huấn luyện là một kỳ vọng (loss trung bình trên phân phối dữ liệu), còn gradient tính trên một mini-batch là một ước lượng có nhiễu của kỳ vọng đó. Phương sai cho biết nhiễu nhiều hay ít: nó giải thích vì sao batch lớn hơn giúp huấn luyện mượt hơn, vì sao ta chuẩn hóa các activation, và sự đánh đổi độ chệch–phương sai (bias–variance tradeoff) trong khả năng tổng quát hóa.

**Cần biết trước:** [[Random Variables and Distributions]] · [[Dot Product and Norms]]<br>**Đọc tiếp:** [[Gaussian Distribution]] · [[Sampling and Monte Carlo]] · [[Entropy]] · [[Stochastic Gradient Descent]] · [[Overfitting and Generalization]]
{: .nb-path}

## Điểm cân bằng và độ phân tán {#balance-point-and-spread}

Hai con số cho biết gần hết những gì bạn muốn biết về một đại lượng ngẫu nhiên: tâm của nó ở đâu, và nó thường lệch khỏi đó bao xa.

- **Kỳ vọng** (expectation, hay giá trị trung bình) là điểm cân bằng của phân phối: nếu coi PMF là các quả cân đặt trên một cây thước, kỳ vọng là điểm mà thước giữ thăng bằng. Nó cũng là giá trị trung bình khi ta lấy mẫu độc lập rất nhiều lần.
- **Phương sai** (variance) đo độ phân tán: khoảng cách bình phương trung bình tới giá trị trung bình. Căn bậc hai của nó, **độ lệch chuẩn** (standard deviation) $$\sigma$$, có cùng đơn vị với dữ liệu. Bạn có thể hiểu nó là khoảng cách điển hình tới giá trị trung bình.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/expectation-variance.svg" alt="" width="120" height="84">
<div markdown="1">

**Trung bình của mười xúc xắc.** Một viên xúc xắc có thể ra bất kỳ số nào từ 1 tới 6. Bây giờ hãy tung mười viên và lấy **trung bình**. Bạn có dám cược rằng trung bình là 6? Là 1? Hay là một số gần giữa?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="dice" data-config='{"n":1,"mode":"mean"}'></div>
<figcaption>Bấm nút Tung với một xúc xắc, rồi chọn 2, 4 và 10 xúc xắc. Trục ngang luôn là giá trị trung bình, từ 1 tới 6. Tam giác xanh lá đánh dấu kỳ vọng, thanh xanh lá là một độ lệch chuẩn về mỗi phía.</figcaption>
</figure>

Bạn thấy gì?

- **Điểm cân bằng không hề di chuyển.** Nó là 3.5 dù có 1, 2, 4 hay 10 xúc xắc.
- **Độ phân tán co lại.** σ đi từ 1.71 với một viên xuống 0.85 với bốn viên và 0.54 với mười viên: các lần ra cao và ra thấp bù trừ cho nhau.
- **Gấp bốn lần số xúc xắc thì độ phân tán còn một nửa.** Hãy nhớ quy tắc này; nó sẽ trở lại ở cuối bài.

Hai phân phối có thể có cùng giá trị trung bình nhưng độ phân tán rất khác nhau (Hình 1).

## Định nghĩa kỳ vọng và phương sai {#defining-mean-and-variance}

Với biến ngẫu nhiên rời rạc, kỳ vọng là trung bình có trọng số theo xác suất (một [[Dot Product|tích vô hướng]] giữa các giá trị và các xác suất); với biến liên tục, nó là một tích phân:

$$
\mathbb{E}[X] = \sum_x x\, p(x) \qquad \text{or} \qquad \mathbb{E}[X] = \int x\, p(x)\, dx .
$$

Tổng quát hơn, $$\mathbb{E}[g(X)] = \sum_x g(x)\, p(x)$$: mỗi giá trị của $$g$$ được nhân với xác suất của đầu vào tương ứng. **Phương sai** là kỳ vọng của bình phương khoảng cách tới giá trị trung bình $$\mu = \mathbb{E}[X]$$, và **độ lệch chuẩn** là căn bậc hai của nó:

$$
\operatorname{Var}(X) = \mathbb{E}\big[(X - \mu)^2\big], \qquad \sigma = \sqrt{\operatorname{Var}(X)} .
$$

Vì sao dùng bình phương khoảng cách mà không dùng trị tuyệt đối? Bình phương làm cho các phép biến đổi đại số gọn gàng: như các mục bên dưới sẽ cho thấy, phương sai của các biến độc lập chỉ việc cộng lại với nhau, điều mà không thước đo độ phân tán thông dụng nào khác có được.

Trong thực tế, phương sai được tính bằng một công thức rút gọn, $$\operatorname{Var}(X) = \mathbb{E}[X^2] - \mu^2$$.

Để tính phương sai, khai triển bình phương và dùng tính tuyến tính (chứng minh ở bên dưới):

$$
\mathbb{E}\big[(X - \mu)^2\big] = \mathbb{E}\big[X^2 - 2\mu X + \mu^2\big]
$$

$$
= \mathbb{E}[X^2] - 2\mu\,\mathbb{E}[X] + \mu^2
$$

$$
= \mathbb{E}[X^2] - \mu^2 .
$$

"Trung bình của bình phương trừ bình phương của trung bình." Vì phương sai không thể âm, điều này cũng chứng minh $$\mathbb{E}[X^2] \ge (\mathbb{E}[X])^2$$. Nói chung $$\mathbb{E}[g(X)] \ne g(\mathbb{E}[X])$$ khi $$g$$ không tuyến tính, và với $$g(x) = x^2$$, phần chênh lệch đúng bằng phương sai. Với hàm lồi $$g$$, chẳng hạn $$x^2$$, phần chênh lệch luôn cùng một dấu, $$\mathbb{E}[g(X)] \ge g(\mathbb{E}[X])$$: đó là bất đẳng thức Jensen ([[Convexity]]).

### Hai viên xúc xắc có cùng giá trị trung bình {#two-dice-with-the-same-mean}

<figure class="nb-fig">
<svg viewBox="0 0 560 245" width="560" role="img" aria-label="Hai phân phối có cùng giá trị trung bình 3.5 nhưng độ phân tán khác nhau">
<line class="ax" x1="20" y1="190" x2="244" y2="190"/>
<rect class="f1" x="26" y="140" width="26" height="50"/>
<text class="ts tc" x="39" y="136">1/6</text>
<text class="ts tc" x="39" y="204">1</text>
<rect class="f1" x="62" y="140" width="26" height="50"/>
<text class="ts tc" x="75" y="136">1/6</text>
<text class="ts tc" x="75" y="204">2</text>
<rect class="f1" x="98" y="140" width="26" height="50"/>
<text class="ts tc" x="111" y="136">1/6</text>
<text class="ts tc" x="111" y="204">3</text>
<rect class="f1" x="134" y="140" width="26" height="50"/>
<text class="ts tc" x="147" y="136">1/6</text>
<text class="ts tc" x="147" y="204">4</text>
<rect class="f1" x="170" y="140" width="26" height="50"/>
<text class="ts tc" x="183" y="136">1/6</text>
<text class="ts tc" x="183" y="204">5</text>
<rect class="f1" x="206" y="140" width="26" height="50"/>
<text class="ts tc" x="219" y="136">1/6</text>
<text class="ts tc" x="219" y="204">6</text>
<line class="c2 thick dash" x1="129" y1="50" x2="129" y2="190"/>
<text class="f2" x="129" y="44" font-size="12" text-anchor="middle">E[X] = 3.5</text>
<line class="c3 thick" x1="67.5" y1="220" x2="190.5" y2="220"/>
<line class="c3 thick" x1="67.5" y1="215" x2="67.5" y2="225"/>
<line class="c3 thick" x1="190.5" y1="215" x2="190.5" y2="225"/>
<text class="f3" x="129" y="238" font-size="12" text-anchor="middle">±σ, σ = 1.71</text>
<text class="tb" x="20" y="20">Xúc xắc đều: Var = 35/12 ≈ 2.92</text>
<line class="ax" x1="300" y1="190" x2="524" y2="190"/>
<text class="ts tc" x="319" y="204">1</text>
<rect class="f1" x="342" y="160" width="26" height="30"/>
<text class="ts tc" x="355" y="156">.1</text>
<text class="ts tc" x="355" y="204">2</text>
<rect class="f1" x="378" y="70" width="26" height="120"/>
<text class="ts tc" x="391" y="66">.4</text>
<text class="ts tc" x="391" y="204">3</text>
<rect class="f1" x="414" y="70" width="26" height="120"/>
<text class="ts tc" x="427" y="66">.4</text>
<text class="ts tc" x="427" y="204">4</text>
<rect class="f1" x="450" y="160" width="26" height="30"/>
<text class="ts tc" x="463" y="156">.1</text>
<text class="ts tc" x="463" y="204">5</text>
<text class="ts tc" x="499" y="204">6</text>
<line class="c2 thick dash" x1="409" y1="50" x2="409" y2="190"/>
<text class="f2" x="409" y="44" font-size="12" text-anchor="middle">E[X] = 3.5</text>
<line class="c3 thick" x1="380" y1="220" x2="438" y2="220"/>
<line class="c3 thick" x1="380" y1="215" x2="380" y2="225"/>
<line class="c3 thick" x1="438" y1="215" x2="438" y2="225"/>
<text class="f3" x="409" y="238" font-size="12" text-anchor="middle">±σ, σ = 0.81</text>
<text class="tb" x="300" y="20">Xúc xắc nhọn: Var = 0.65</text>
</svg>
<figcaption>Hình 1. Hai viên xúc xắc có cùng giá trị trung bình 3.5. Viên xúc xắc cân đối rải xác suất đều cho mọi mặt (σ ≈ 1.71); viên xúc xắc "nhọn" dồn 80% xác suất vào hai mặt 3 và 4 (σ ≈ 0.81). Các thanh màu xanh lá biểu diễn một độ lệch chuẩn về mỗi phía của giá trị trung bình.</figcaption>
</figure>

**Xúc xắc cân đối.** $$p(x) = 1/6$$ với $$x = 1, \dots, 6$$.

1. Giá trị trung bình: $$\mathbb{E}[X] = (1 + 2 + 3 + 4 + 5 + 6)/6 = 21/6 = 3.5$$, một giá trị mà viên xúc xắc không bao giờ gieo ra được.
2. Mô-men bậc hai: $$\mathbb{E}[X^2] = (1 + 4 + 9 + 16 + 25 + 36)/6 = 91/6 \approx 15.17$$.
3. Phương sai: $$91/6 - 3.5^2 = 91/6 - 49/4 = 35/12 \approx 2.92$$, nên $$\sigma \approx 1.71$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Thử tính: trung bình và phương sai của viên xúc xắc nhọn là bao nhiêu?</summary>

$$P(2) = P(5) = 0.1$$, $$P(3) = P(4) = 0.4$$.

1. Giá trị trung bình: $$0.1 \cdot 2 + 0.4 \cdot 3 + 0.4 \cdot 4 + 0.1 \cdot 5 = 0.2 + 1.2 + 1.6 + 0.5 = 3.5$$.
2. $$\mathbb{E}[X^2] = 0.4 + 3.6 + 6.4 + 2.5 = 12.9$$, nên $$\operatorname{Var} = 12.9 - 12.25 = 0.65$$ và $$\sigma \approx 0.81$$.

</details>

Kỳ vọng và phương sai trả lời hai câu hỏi khác nhau về một phép đo: kết quả tập trung quanh đâu, và một lần đo riêng lẻ có thể lệch xa đến mức nào. Hình 2 tách riêng hai điều này trên dữ liệu thật. Khi biết giá trị đúng, khoảng cách giữa giá trị trung bình và giá trị đúng là **độ chệch** (bias), còn phương sai là phần nhiễu quanh giá trị trung bình; một phép đo có thể tốt ở mặt này nhưng tệ ở mặt kia.

<figure class="nb-fig">
<img src="/assets/img/notebook/expectation-variance-peer-graders.png" alt="Ba histogram điểm G do ba người chấm chéo cho, trục ngang là điểm từ khoảng 30 đến 105, trục dọc là xác suất, và một vạch dọc màu đen tại điểm đúng là 70. Người chấm A: histogram rộng, tâm gần 70, trải từ khoảng 35 đến 100. Người chấm B: histogram hẹp, tâm đúng 70, gần như toàn bộ xác suất nằm giữa 65 và 75. Người chấm C: histogram hẹp tương tự, nhưng tâm gần 55, lệch xa về bên trái điểm đúng." width="680" loading="lazy">
<figcaption>Hình 2. Phân phối điểm mà ba kiểu người chấm chéo cho trong một khóa học trực tuyến lớn, so với điểm đúng là 70 (vạch đen). Người chấm A đúng về trung bình nhưng có phương sai lớn; người chấm B đúng về trung bình và có phương sai nhỏ; người chấm C cũng có phương sai nhỏ, nhưng giá trị trung bình thấp hơn khoảng 15 điểm. Phương sai nhỏ không làm cho C chính xác: lấy trung bình thật nhiều điểm của C vẫn hội tụ về một giá trị sai.
<span class="nb-credit">Nguồn: Chris Piech, <a href="https://chrispiech.github.io/probabilityForComputerScientists/en/part2/variance/">Probability for Computer Scientists</a>, "Variance".</span></figcaption>
</figure>

## Tính tuyến tính của kỳ vọng {#linearity-of-expectation}

**Mệnh đề:** $$\mathbb{E}[aX + bY + c] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y] + c$$ với *mọi* $$X, Y$$, dù chúng có phụ thuộc nhau hay không.

Vì sao điều này luôn đúng? Cộng cả một bảng theo từng ô (x + y) cho cùng kết quả với việc cộng hết các phần x trước, rồi cộng hết các phần y sau.

Chứng minh cho tổng hai biến chỉ cần phân phối đồng thời $$p(x, y)$$ và phép lấy phân phối biên (xem [[Random Variables and Distributions]]):

$$
\mathbb{E}[X + Y] = \sum_{x, y} (x + y)\, p(x, y)
$$

$$
= \sum_x x \sum_y p(x, y) \; + \; \sum_y y \sum_x p(x, y)
$$

$$
= \sum_x x\, p(x) \; + \; \sum_y y\, p(y) = \mathbb{E}[X] + \mathbb{E}[Y] .
$$

Ứng dụng đơn giản nhất: kỳ vọng của tổng hai viên xúc xắc là $$3.5 + 3.5 = 7$$, không cần liệt kê 36 kết cục.

Các hằng số cũng được đưa ra ngoài tổng theo cách tương tự. Chứng minh không hề cần đến tính độc lập, và chính điều đó làm cho tính tuyến tính mạnh đến vậy.

**Ví dụ.** Xáo trộn $$n$$ chiếc mũ rồi trả lại ngẫu nhiên cho chủ của chúng. Trung bình có bao nhiêu người nhận lại đúng mũ của mình? Đặt $$I_k = 1$$ nếu người thứ $$k$$ nhận đúng mũ của mình, ngược lại bằng 0. Mỗi biến có $$\mathbb{E}[I_k] = P(\text{own hat}) = 1/n$$. Các $$I_k$$ phụ thuộc nhau, nhưng tính tuyến tính không cần quan tâm đến điều đó:

$$
\mathbb{E}\Big[\sum_{k=1}^n I_k\Big] = \sum_{k=1}^n \frac1n = 1 ,
$$

với mọi $$n$$. Viết một số đếm thành tổng các biến chỉ thị (indicator) rồi lấy kỳ vọng từng số hạng là một mẹo kinh điển.

## Phương sai của một tổng {#variance-of-a-sum}

Trung bình thì luôn cộng được với nhau. Phương sai thì không. Một viên xúc xắc cân đối có phương sai $$35/12 \approx 2.92$$, và dưới đây là ba cách cộng hai con số như vậy:

| Bạn cộng gì | Phương sai của tổng |
|---|---|
| Hai lần gieo riêng biệt | 5.83 |
| Một lần gieo, tính hai lần | 11.67 |
| Mặt trên và mặt dưới của cùng một viên, luôn có tổng bằng 7 | 0 |

Ở hàng thứ hai, hai con số cùng cao hoặc cùng thấp, nên tổng phân tán nhiều hơn. Ở hàng thứ ba, số này cao đúng lúc số kia thấp, nên chúng triệt tiêu nhau. Vậy muốn tính phương sai của một tổng, bạn cần biết hai con số thay đổi cùng nhau như thế nào.

Đặt $$A = X - \mu_X$$ và $$B = Y - \mu_Y$$ là độ lệch so với trung bình. **Hiệp phương sai** (covariance) là trung bình của tích hai độ lệch này:

$$
\operatorname{Cov}(X, Y) = \mathbb{E}[AB] = \mathbb{E}[(X - \mu_X)(Y - \mu_Y)] = \mathbb{E}[XY] - \mu_X \mu_Y .
$$

Nó dương khi $$X$$ và $$Y$$ có xu hướng cùng lớn hơn trung bình của chúng, và âm khi một biến có xu hướng lớn hơn trung bình trong lúc biến kia nhỏ hơn.

Tổng $$X + Y$$ trừ đi trung bình của nó bằng $$A + B$$. Bình phương lên rồi lấy trung bình:

$$
\operatorname{Var}(X + Y) = \mathbb{E}\big[(A + B)^2\big] = \mathbb{E}[A^2] + \mathbb{E}[B^2] + 2\,\mathbb{E}[AB]
$$

$$
= \operatorname{Var}(X) + \operatorname{Var}(Y) + 2\operatorname{Cov}(X, Y).
$$

Trong bảng trên, các hiệp phương sai lần lượt là 0, 2.92 và −2.92.

Cũng cách trừ trung bình đó cho ta quy tắc nhân với hằng số. $$aX + c$$ trừ đi trung bình của nó bằng $$a(X - \mu)$$, nên $$\operatorname{Var}(aX + c) = a^2 \operatorname{Var}(X)$$. Cộng thêm một hằng số (dịch chuyển) không làm thay đổi độ phân tán; nhân với $$a$$ thì độ lệch chuẩn nhân lên $$\lvert a \rvert$$ lần.

Khi $$X$$ và $$Y$$ độc lập, việc cái này cao hơn trung bình không nói gì về cái kia. Tích của hai độ lệch triệt tiêu nhau khi lấy trung bình.

**Vì sao tính độc lập triệt tiêu số hạng chéo.** Nếu $$p(x, y) = p(x)\,p(y)$$, tổng kép tách được thành tích:

$$
\mathbb{E}[XY] = \sum_{x, y} x y\, p(x)\, p(y) = \Big(\sum_x x\, p(x)\Big)\Big(\sum_y y\, p(y)\Big) = \mu_X \mu_Y .
$$

Vậy $$\operatorname{Cov}(X, Y) = 0$$ và **phương sai của các biến độc lập cộng được với nhau**: $$\operatorname{Var}(X + Y) = \operatorname{Var}(X) + \operatorname{Var}(Y)$$. Độ lệch chuẩn thì không cộng được. Chúng kết hợp như các cạnh góc vuông của một tam giác vuông, $$\sigma_{X+Y} = \sqrt{\sigma_X^2 + \sigma_Y^2}$$, vì các sai số độc lập triệt tiêu nhau một phần.

Chiều ngược lại thì sai: hiệp phương sai bằng 0 không suy ra được tính độc lập. Lấy $$X$$ phân phối đều trên $$\{-1, 0, 1\}$$ và $$Y = X^2$$. Khi đó $$\mathbb{E}[XY] = \mathbb{E}[X^3] = 0 = \mathbb{E}[X]\,\mathbb{E}[Y]$$, nên hiệp phương sai bằng 0, nhưng $$Y$$ lại hoàn toàn được xác định bởi $$X$$. Hiệp phương sai chỉ nhìn thấy mối liên hệ *tuyến tính*.

Với nhiều biến, khai triển tương tự cho $$\operatorname{Var}\big(\sum_i X_i\big) = \sum_i \sum_j \operatorname{Cov}(X_i, X_j)$$: $$n$$ phương sai nằm trên đường chéo và $$n(n - 1)$$ hiệp phương sai nằm ngoài đường chéo, và tất cả các hiệp phương sai này đều bằng 0 khi các biến độc lập.

## Kỳ vọng có điều kiện {#conditional-expectation}

Giả sử 40% đơn hàng được giao bằng xe đạp, trung bình 20 phút, độ lệch chuẩn 5. 60% còn lại được giao bằng ô tô, trung bình 35 phút, độ lệch chuẩn 10. Trung bình và phương sai tính trên tất cả các đơn hàng là bao nhiêu?

Gọi $$X$$ là thời gian giao hàng và $$Y$$ là loại xe. **Kỳ vọng có điều kiện** (conditional expectation) $$\mathbb{E}[X \mid Y = y]$$ chỉ là trung bình thông thường của $$X$$ trong nhóm có $$Y = y$$: 20 với xe đạp và 35 với ô tô.

**Trung bình chung** là trung bình của các trung bình nhóm, với trọng số là kích thước nhóm: $$0.4 \cdot 20 + 0.6 \cdot 35 = 29$$ phút.

**Phương sai chung** đến từ hai nguồn. Thời gian dao động bên trong mỗi nhóm, và hai nhóm cũng có trung bình khác nhau.

1. Trong nhóm, lấy trung bình hai phương sai: $$0.4 \cdot 5^2 + 0.6 \cdot 10^2 = 70$$.
2. Giữa các nhóm, tính phương sai của các trung bình nhóm quanh 29: $$0.4\,(20 - 29)^2 + 0.6\,(35 - 29)^2 = 32.4 + 21.6 = 54$$.
3. Tổng: $$70 + 54 = 124$$, nên $$\sigma \approx 11.1$$ phút.

Biết loại xe sẽ bớt được 54 trong 124; 70 còn lại là nhiễu mà loại xe không giải thích được.

**Quy tắc tổng quát.** Khi chưa biết nhóm, bản thân trung bình nhóm cũng ngẫu nhiên, vì nó phụ thuộc vào $$Y$$. Khi đó ta viết nó là $$\mathbb{E}[X \mid Y]$$. Lấy trung bình của nó, ta được **công thức kỳ vọng toàn phần** (law of total expectation):

$$
\mathbb{E}\big[\mathbb{E}[X \mid Y]\big] = \sum_y p(y) \sum_x x\, p(x \mid y) = \sum_x x \sum_y p(x, y) = \mathbb{E}[X] .
$$

Cách tách phương sai là **công thức phương sai toàn phần** (law of total variance), gồm phần trong nhóm (within groups) và phần giữa các nhóm (between groups):

$$
\operatorname{Var}(X) = \underbrace{\mathbb{E}\big[\operatorname{Var}(X \mid Y)\big]}_{\text{within groups}} + \underbrace{\operatorname{Var}\big(\mathbb{E}[X \mid Y]\big)}_{\text{between groups}} .
$$

Vì sao? Đặt $$m(Y) = \mathbb{E}[X \mid Y]$$. Trong một nhóm, $$\mathbb{E}[X^2 \mid Y] = \operatorname{Var}(X \mid Y) + m(Y)^2$$. Lấy trung bình trên các nhóm rồi trừ đi $$(\mathbb{E}[X])^2 = (\mathbb{E}[m(Y)])^2$$: phần còn lại là phương sai trung bình trong nhóm cộng với phương sai của $$m(Y)$$.

Kỳ vọng có điều kiện cũng quan trọng khi dự đoán. $$\mathbb{E}[X \mid Y]$$ là dự đoán tốt nhất về $$X$$ dựa trên $$Y$$ theo sai số bình phương, nên cũng là thứ mà một mô hình hồi quy cố học.

## Lấy trung bình làm giảm nhiễu {#averaging-shrinks-noise}

Cho $$X_1, \dots, X_n$$ là các bản sao độc lập của $$X$$ (trung bình $$\mu$$, phương sai $$\sigma^2$$) và $$\bar X = \frac1n \sum_i X_i$$. Theo tính tuyến tính, $$\mathbb{E}[\bar X] = \frac1n \cdot n\mu = \mu$$. Theo quy tắc nhân với hằng số rồi đến tính cộng được của phương sai,

$$
\operatorname{Var}(\bar X) = \frac{1}{n^2} \operatorname{Var}\Big(\sum_i X_i\Big) = \frac{1}{n^2} \cdot n\sigma^2 = \frac{\sigma^2}{n} .
$$

Độ lệch chuẩn giảm theo $$\sigma / \sqrt{n}$$: 100 mẫu cho nhiễu nhỏ hơn 10 lần, còn muốn giảm thêm 10 lần nữa thì cần tới 10,000 mẫu. Quy luật $$1/\sqrt{n}$$ này chi phối gradient của mini-batch, các ước lượng Monte Carlo và các thanh sai số trên điểm benchmark. Khi các mẫu tương quan với nhau (dữ liệu bị trùng lặp, các khung hình video liên tiếp), các số hạng hiệp phương sai không bằng 0 và việc lấy trung bình giúp ít hơn.

Với xúc xắc: trung bình của 4 lần gieo xúc xắc cân đối vẫn có giá trị trung bình 3.5 nhưng phương sai chỉ còn $$(35/12)/4 = 35/48 \approx 0.73$$. Trung bình của 100 lần gieo có $$\sigma \approx 1.71/10 = 0.17$$. Đây chính là lý do một mini-batch 100 mẫu cho gradient ít nhiễu hơn khoảng 10 lần so với một mẫu đơn lẻ.

### Vì sao phương sai mẫu chia cho n − 1 {#why-the-sample-variance-divides-by-n--1}

Bạn đo khoảng cách tới điểm giữa của chính mẫu mình có, vì bạn không biết kỳ vọng thật. Một mẫu luôn nằm gần điểm giữa của chính nó hơn một chút so với kỳ vọng thật.

<details class="nb-more" markdown="1">
<summary markdown="span">Phép tính</summary>

Khi làm việc với dữ liệu, bạn không biết $$\mu$$, nên phải đo độ phân tán quanh trung bình mẫu $$\bar X$$. Tách $$X_i - \bar X = (X_i - \mu) - (\bar X - \mu)$$, khai triển bình phương, và dùng $$\sum_i (X_i - \mu) = n(\bar X - \mu)$$:

$$
\sum_i (X_i - \bar X)^2 = \sum_i (X_i - \mu)^2 - 2(\bar X - \mu) \cdot n(\bar X - \mu) + n(\bar X - \mu)^2
$$

$$
= \sum_i (X_i - \mu)^2 - n(\bar X - \mu)^2 .
$$

Lấy kỳ vọng. Tổng thứ nhất có kỳ vọng $$n\sigma^2$$; số hạng thứ hai có kỳ vọng $$n \cdot \sigma^2/n = \sigma^2$$ (theo mục trước). Vậy

$$
\mathbb{E}\Big[\sum_i (X_i - \bar X)^2\Big] = (n - 1)\,\sigma^2 .
$$

</details>

Do được tính từ chính dữ liệu, $$\bar X$$ luôn nằm ở giữa dữ liệu, nên khoảng cách tới nó trung bình hơi nhỏ hơn khoảng cách tới trung bình thật. Chia cho $$n - 1$$ thay vì $$n$$ sẽ loại bỏ độ chệch này. Phương sai theo ước lượng hợp lý cực đại trong [[Maximum Likelihood and MAP Estimation]] chia cho $$n$$, nên tính trung bình thì nó chỉ bằng đúng $$(n-1)/n$$ lần phương sai thật.

Trong code: `np.var` của NumPy mặc định chia cho $$n$$, còn `torch.var` của PyTorch chia cho $$n - 1$$.

### Luật số lớn, và sai số có thể lớn đến đâu {#the-law-of-large-numbers-and-how-far-off-you-can-be}

Trung bình mẫu ổn định dần quanh $$\mu$$ khi $$n$$ tăng: đó là **luật số lớn** (law of large numbers). Hai bất đẳng thức ngắn đủ để chứng minh nó.

Luật này **không** nói rằng vận may sẽ được bù lại. Sau năm lần ngửa liên tiếp, lần tung tiếp theo vẫn là 50/50. Chuỗi may mắn ban đầu không bị "trả lại"; nó chỉ bị pha loãng bởi rất nhiều lần tung sau đó.

<details class="nb-more" markdown="1">
<summary markdown="span">Markov, Chebyshev và Hoeffding: một giá trị trung bình có thể lệch bao xa?</summary>

**Markov.** Nếu $$X \ge 0$$ thì $$P(X \ge a) \le \mathbb{E}[X]/a$$: nếu hơn một phần mười số người có thu nhập trên 10 lần mức trung bình thì chỉ riêng thu nhập của họ đã vượt tổng thu nhập. **Chebyshev** áp dụng điều này cho bình phương khoảng cách tới trung bình:

$$
P\big(\lvert X - \mu \rvert \ge t\big) = P\big((X - \mu)^2 \ge t^2\big) \le \frac{\operatorname{Var}(X)}{t^2} .
$$

Với trung bình mẫu, $$P(\lvert \bar X - \mu \rvert \ge t) \le \sigma^2/(n t^2)$$, tiến về 0 với mọi $$t$$ cố định.

Chebyshev chỉ biết phương sai nên rất thận trọng. Nếu các giá trị còn nằm trong $$[0, 1]$$ (accuracy, loss bị chặn), **bất đẳng thức Hoeffding** tốt hơn theo cấp số mũ:

$$
P\big(\lvert \bar X - \mu \rvert \ge t\big) \le 2 e^{-2 n t^2} .
$$

Ý tưởng là áp dụng Markov cho $$e^{\lambda \sum_i X_i}$$; nhờ tính độc lập, kỳ vọng của nó tách thành tích của $$n$$ thừa số, và tích của nhiều thừa số nhỏ cho ta một hàm mũ.

**So sánh.** Khả năng 100 lần tung đồng xu cân đối cho từ 60 mặt ngửa trở lên, hoặc từ 40 trở xuống, là bao nhiêu? Đáp số chính xác là 0.057. Hoeffding ($$t = 0.1$$) cho $$2e^{-2} \approx 0.27$$ còn Chebyshev cho $$0.25/(100 \cdot 0.01) = 0.25$$: chưa hơn gì nhau. Khi $$n = 1000$$, Chebyshev cho 0.025 còn Hoeffding cho $$2e^{-20} \approx 4 \times 10^{-9}$$. Để biết accuracy với sai số trong 5 điểm phần trăm ở độ tin cậy 95%, Chebyshev đòi 2,000 mẫu test, Hoeffding chỉ cần 738. Cả hai đều đúng với mọi $$n$$. [[Gaussian Distribution#The central limit theorem|Định lý giới hạn trung tâm]] cho biết *hình dạng* gần đúng của sai số, nên cho đáp số sát hơn (ở đây khoảng 385 mẫu), nhưng chỉ khi $$n$$ đủ lớn.

</details>

## Vì sao khởi tạo trọng số lại chia cho fan-in {#why-weight-initialization-divides-by-the-fan-in}

Một nơ-ron trong mạng nơ-ron nhân mỗi đầu vào trong $$n$$ đầu vào của nó với một trọng số rồi cộng các kết quả lại: $$z = \sum_{i=1}^{n} w_i x_i$$. Số đầu vào $$n$$ được gọi là **fan-in**. Trước khi huấn luyện, các trọng số được lấy ngẫu nhiên. Chúng nên lớn cỡ nào?

**Vấn đề.** Lấy $$n = 512$$ đầu vào có độ lớn điển hình bằng 1, và các trọng số có trung bình 0, phương sai 1. Nơ-ron cộng 512 số hạng độc lập, mỗi số hạng có phương sai 1, nên $$z$$ có phương sai 512 và độ lớn điển hình $$\sqrt{512} \approx 22.6$$. Lớp tiếp theo nhận những con số đã lớn hơn này làm đầu vào và lại làm chúng lớn thêm 22.6 lần:

| Lớp | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Độ lớn điển hình của đầu ra | 22.6 | 512 | 11,585 | 262,144 |

Máy tính lưu những con số này trong các định dạng có phạm vi giới hạn. Số lớn nhất của float16 (16 bit) là 65,504, bị vượt qua ngay ở lớp thứ 4. Số lớn nhất của float32, khoảng $$3.4 \times 10^{38}$$, bị vượt qua sau khoảng 28 lớp.

**Cách khắc phục.** Cho mỗi trọng số phương sai $$1/512$$ thay vì 1. Khi đó tổng của 512 số hạng có phương sai $$512 \cdot 1/512 = 1$$, và các con số giữ nguyên độ lớn từ lớp này sang lớp khác.

**Phép tính tổng quát.** Giả sử các trọng số độc lập với nhau và với các đầu vào, có trung bình 0 và phương sai $$s^2$$.

1. Mỗi số hạng có trung bình $$\mathbb{E}[w_i]\,\mathbb{E}[x_i] = 0$$ và phương sai $$\mathbb{E}[w_i^2 x_i^2] = s^2\,\mathbb{E}[x_i^2]$$.
2. Các số hạng không tương quan với nhau (với $$i \ne j$$, $$\mathbb{E}[w_i x_i w_j x_j] = \mathbb{E}[w_i]\,\mathbb{E}[w_j]\,\mathbb{E}[x_i x_j] = 0$$), nên phương sai của chúng cộng lại: $$\operatorname{Var}(z) = n\, s^2\, \mathbb{E}[x^2]$$.
3. Chọn $$s^2 = 1/n$$ cho $$\operatorname{Var}(z) = \mathbb{E}[x^2]$$, bằng đúng phương sai của đầu vào khi đầu vào có trung bình 0.

**Khi có ReLU.** Nhiều mạng áp dụng hàm ReLU giữa các lớp, hàm này thay các số âm bằng 0. Với đầu vào đối xứng quanh 0, nó đưa một nửa giá trị về 0 và làm $$\mathbb{E}[x^2]$$ giảm một nửa, nên He initialization dùng $$s^2 = 2/n$$ để bù lại ([[Initialization and Normalization]]).

Cách đếm tương tự giải thích hệ số $$1/\sqrt{d_k}$$ trong [[Attention]]: tích vô hướng của hai vector ngẫu nhiên $$d_k$$ chiều, với các thành phần độc lập có trung bình 0 và phương sai 1, có phương sai $$d_k$$, và chia cho $$\sqrt{d_k}$$ đưa nó về lại 1.

## Ma trận hiệp phương sai {#covariance-matrices}

Với một vector ngẫu nhiên $$\mathbf{X} \in \mathbb{R}^d$$ có trung bình $$\boldsymbol\mu$$, **ma trận hiệp phương sai** (covariance matrix) gom tất cả các hiệp phương sai từng cặp, $$\Sigma_{ij} = \operatorname{Cov}(X_i, X_j)$$, hay viết gọn trong một công thức $$\Sigma = \mathbb{E}\big[(\mathbf{X} - \boldsymbol\mu)(\mathbf{X} - \boldsymbol\mu)^\top\big]$$. Đường chéo chứa phương sai của từng tọa độ.

Nó dùng để làm gì? Nó cho biết phương sai theo **mọi hướng** cùng một lúc. Lấy hai biến, mỗi biến có phương sai 2, với hiệp phương sai bằng 1:

$$
\Sigma = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix} .
$$

Quy tắc tính phương sai của một tổng cho ta:

- theo hướng $$(1, 1)$$, tổng $$X_1 + X_2$$ có phương sai $$2 + 2 + 2 \cdot 1 = 6$$;
- theo hướng $$(1, -1)$$, hiệu $$X_1 - X_2$$ có phương sai $$2 + 2 - 2 \cdot 1 = 2$$.

Hai biến có xu hướng thay đổi cùng nhau, nên dữ liệu phân tán theo hướng $$(1, 1)$$ nhiều hơn theo hướng $$(1, -1)$$.

Với một vector $$\mathbf{w}$$ bất kỳ, tổng có trọng số $$\mathbf{w}^\top \mathbf{X}$$ chỉ là một biến ngẫu nhiên một chiều thông thường, và $$\Sigma$$ cho phương sai của nó trong một công thức:

$$
\operatorname{Var}(\mathbf{w}^\top \mathbf{X}) = \mathbb{E}\big[\big(\mathbf{w}^\top (\mathbf{X} - \boldsymbol\mu)\big)^2\big] = \mathbb{E}\big[\mathbf{w}^\top (\mathbf{X} - \boldsymbol\mu)(\mathbf{X} - \boldsymbol\mu)^\top \mathbf{w}\big] = \mathbf{w}^\top \Sigma\, \mathbf{w} .
$$

Với $$\mathbf{w} = (1, 1)$$, nó trả lại số 6 ở trên, và với $$\mathbf{w} = (1, -1)$$ là số 2. Để so sánh các hướng một cách công bằng, hãy dùng các vector có độ dài 1. Cả hai vector ở đây có bình phương độ dài bằng 2, nên chia cho 2 ta được phương sai 3 và 1.

Có hai hệ quả. Thứ nhất, $$\mathbf{w}^\top \Sigma \mathbf{w} \ge 0$$ với mọi $$\mathbf{w}$$ (vì nó là một phương sai), nên $$\Sigma$$ là ma trận đối xứng nửa xác định dương. Thứ hai, hướng đơn vị có độ phân tán lớn nhất là hướng làm cực đại $$\mathbf{w}^\top \Sigma \mathbf{w}$$; đó là [[Eigenvalues and Eigenvectors|vector riêng]] ứng với trị riêng lớn nhất của $$\Sigma$$, và độ phân tán theo hướng đó chính là trị riêng lớn nhất. Đây là thứ mà [[Principal Component Analysis]] tính, và cũng là hình học đằng sau các đường đồng mức hình elip của [[Gaussian Distribution|phân phối Gauss]] nhiều chiều.

## Kỳ vọng có mặt khắp nơi trong học máy {#expectations-across-ml}

- [[Loss Functions]]: đại lượng ta thực sự muốn cực tiểu là loss kỳ vọng $$\mathbb{E}_{(x, y)}[\ell(f(x), y)]$$; loss trên tập huấn luyện là trung bình mẫu của nó.
- [[Stochastic Gradient Descent]]: gradient của một mini-batch là một ước lượng không chệch của gradient đầy đủ, với phương sai $$\propto 1/B$$ khi batch size là $$B$$.
- [[Overfitting and Generalization|Đánh đổi độ chệch–phương sai]]: sai số kỳ vọng trên tập test tách thành độ chệch², phương sai và nhiễu.
- [[Initialization and Normalization]]: cách khởi tạo trọng số được chọn sao cho phương sai của các activation giữ gần như không đổi qua các lớp; batch norm và layer norm chuẩn hóa các activation về trung bình 0, phương sai 1.
- [[Entropy]] cũng là một kỳ vọng: độ bất ngờ trung bình $$\mathbb{E}[-\log p(X)]$$.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">$$X$$ bằng 0 với xác suất 0.5, bằng 2 với xác suất 0.3 và bằng 10 với xác suất 0.2. Tính kỳ vọng, phương sai và độ lệch chuẩn của nó.</summary>

$$\mathbb{E}[X] = 0 + 0.6 + 2 = 2.6$$. $$\mathbb{E}[X^2] = 0 + 0.3 \cdot 4 + 0.2 \cdot 100 = 21.2$$, nên $$\operatorname{Var}(X) = 21.2 - 2.6^2 = 21.2 - 6.76 = 14.44$$ và $$\sigma = 3.8$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">$$X$$ và $$Y$$ độc lập, với $$\operatorname{Var}(X) = 1$$ và $$\operatorname{Var}(Y) = 2$$. $$\operatorname{Var}(2X - 3Y + 5)$$ bằng bao nhiêu?</summary>

$$4 \cdot 1 + 9 \cdot 2 = 22$$. Hệ số nhân làm phương sai nhân theo bình phương của nó, phép cộng 5 không thay đổi gì, và dấu trừ không làm các phương sai trừ nhau: $$(-3)^2 = 9$$. Tính độc lập làm số hạng hiệp phương sai biến mất.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn gieo một con xúc xắc cân đối 60 lần. Trung bình có bao nhiêu lần mặt 6 xuất hiện ngay sau một mặt 6 khác?</summary>

Có 59 cặp lần gieo liền nhau, và mỗi cặp là "6 rồi 6" với xác suất $$1/36$$. Gọi $$I_k$$ là biến chỉ báo của cặp thứ $$k$$; các cặp chồng lên nhau thì phụ thuộc nhau, nhưng tính tuyến tính không quan tâm điều đó: $$\mathbb{E}\big[\sum_k I_k\big] = 59/36 \approx 1.64$$ (xem [Tính tuyến tính của kỳ vọng](#linearity-of-expectation)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn tăng batch size từ 32 lên 128 mẫu độc lập. Độ lệch chuẩn của gradient mini-batch thay đổi bao nhiêu lần, và vì sao?</summary>

Nó giảm một nửa. Phương sai của trung bình $$B$$ số hạng độc lập là $$\sigma^2 / B$$, nên độ lệch chuẩn tỉ lệ với $$1/\sqrt{B}$$, và $$\sqrt{128/32} = 2$$. Tính toán gấp bốn mà nhiễu chỉ giảm một nửa.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một lớp có fan-in 256, đầu vào có trung bình 0 và phương sai 1, trọng số độc lập với trung bình 0. $$\operatorname{Var}(z)$$ bằng bao nhiêu nếu trọng số có phương sai 1, và nếu có phương sai $$1/256$$?</summary>

$$\operatorname{Var}(z) = n\, s^2\, \mathbb{E}[x^2]$$. Với $$s^2 = 1$$, nó bằng 256 (độ lệch chuẩn 16), và cứ qua mỗi lớp lại tăng theo hệ số đó. Với $$s^2 = 1/256$$, nó giữ ở mức 1; đó chính là lý do chia phương sai khởi tạo cho fan-in.

</details>

## Tìm hiểu thêm {#learn-more}

- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): các phần về kỳ vọng và phương sai, và về tổng các biến ngẫu nhiên.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 6, mục về các thống kê tóm tắt và tính độc lập (trung bình, hiệp phương sai, tổng các biến ngẫu nhiên).
- [Deep Learning book](https://www.deeplearningbook.org/): chương 3, mục 3.8 (Expectation, Variance and Covariance).
- [An Introduction to Statistical Learning](https://www.statlearning.com/): chương 2, mục 2.2 (Assessing Model Accuracy), về đánh đổi độ chệch–phương sai.
- [MIT 6.041, Lecture 12](https://ocw.mit.edu/courses/6-041-probabilistic-systems-analysis-and-applied-probability-fall-2010/3d68defe35d6265a9b882ef0f655f230_MIT6_041F10_L12.pdf): slide ngắn gọn về kỳ vọng có điều kiện và công thức phương sai toàn phần, với ví dụ bẻ gậy.
- [Ghi chú CS229 về bất đẳng thức Hoeffding (John Duchi)](https://cs229.stanford.edu/extra-notes/hoeffding.pdf): Markov, Chebyshev, Chernoff và Hoeffding, mỗi cái được chứng minh từ cái trước.
