---
title: Expectation and Variance
subtitle: "Kỳ vọng và phương sai"
updated: 2027-01-02
order: 2
tags: [probability]
aliases: [Expectation, Variance]
---

> **Vì sao quan trọng?** Một mô hình được huấn luyện để sai số trung bình của nó nhỏ, và trung bình trên mọi điều có thể xảy ra được gọi là kỳ vọng. Trong thực tế, trung bình này được tính trên một nhóm nhỏ các mẫu lấy ngẫu nhiên (mini-batch), nên lần nào cũng lệch đi một chút. Phương sai đo mức độ lệch đó. Nó giải thích vì sao mini-batch lớn hơn giúp huấn luyện ổn định hơn, và các trọng số ngẫu nhiên ban đầu của một mạng nơ-ron nên lớn cỡ nào.

**Cần biết trước:** [[Random Variables and Distributions]] · [[Dot Product and Norms]]<br>**Đọc tiếp:** [[Gaussian Distribution]] · [[Sampling and Monte Carlo]] · [[Entropy]] · [[Stochastic Gradient Descent]] · [[Overfitting and Generalization]]
{: .nb-path}

## Điểm cân bằng và độ phân tán {#balance-point-and-spread}

Hai con số tóm tắt một đại lượng ngẫu nhiên: tâm của nó ở đâu, và các giá trị của nó thường nằm cách tâm bao xa.

- **Kỳ vọng** (expectation), còn gọi là **giá trị trung bình** (mean), là trung bình về lâu dài: tung một viên xúc xắc rất nhiều lần thì trung bình của các kết quả tiến dần tới 3.5. Nó cũng là điểm cân bằng của phân phối. Đặt tại mỗi giá trị trên một cây thước một quả cân nặng đúng bằng xác suất của giá trị đó, thì thước thăng bằng tại kỳ vọng.
- **Phương sai** (variance) đo độ phân tán. Lấy khoảng cách từ mỗi giá trị tới trung bình, bình phương lên, rồi lấy trung bình. Căn bậc hai của nó, **độ lệch chuẩn** (standard deviation) $$\sigma$$ (sigma), có cùng đơn vị với dữ liệu: nếu dữ liệu tính bằng phút thì phương sai tính bằng phút bình phương, còn $$\sigma$$ tính bằng phút. Bạn có thể hiểu $$\sigma$$ là khoảng cách điển hình tới giá trị trung bình.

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
- **Độ phân tán co lại.** Độ lệch chuẩn σ đi từ 1.71 với một viên xuống 0.85 với bốn viên và 0.54 với mười viên, vì trong một nhóm xúc xắc, các viên ra cao và ra thấp bù trừ một phần cho nhau. (Các con số này được tính ở bên dưới.)
- **Gấp bốn lần số xúc xắc thì độ phân tán còn một nửa.** Từ một viên lên bốn viên, σ giảm từ 1.71 xuống 0.85. Mục [Lấy trung bình làm giảm nhiễu](#averaging-shrinks-noise) cho biết vì sao.

Hai phân phối có thể có cùng giá trị trung bình nhưng độ phân tán rất khác nhau (Hình 1).

## Định nghĩa kỳ vọng và phương sai {#defining-mean-and-variance}

Với biến ngẫu nhiên rời rạc, ta nhân mỗi giá trị với xác suất của nó rồi cộng lại. Nếu một trò chơi trả 10 với xác suất 0.2 và trả 0 với xác suất 0.8, khoản tiền kỳ vọng là $$10 \cdot 0.2 + 0 \cdot 0.8 = 2$$. Đây là [[Dot Product|tích vô hướng]] của danh sách giá trị và danh sách xác suất. Với biến liên tục, tổng trở thành tích phân. Kỳ vọng của $$X$$ được viết là $$\mathbb{E}[X]$$:

$$
\mathbb{E}[X] = \sum_x x\, p(x) \qquad \text{or} \qquad \mathbb{E}[X] = \int x\, p(x)\, dx .
$$

Cách tính này cũng áp dụng được cho một hàm $$g$$ của $$X$$: $$\mathbb{E}[g(X)] = \sum_x g(x)\, p(x)$$. Trong trò chơi trên, $$\mathbb{E}[X^2] = 10^2 \cdot 0.2 + 0^2 \cdot 0.8 = 20$$. Giờ ta viết $$\mu$$ (mu) cho giá trị trung bình. **Phương sai** là kỳ vọng của bình phương khoảng cách tới $$\mu = \mathbb{E}[X]$$, và **độ lệch chuẩn** là căn bậc hai của nó:

$$
\operatorname{Var}(X) = \mathbb{E}\big[(X - \mu)^2\big], \qquad \sigma = \sqrt{\operatorname{Var}(X)} .
$$

Trong trò chơi trên, trung bình là 2, nên phương sai là $$(10 - 2)^2 \cdot 0.2 + (0 - 2)^2 \cdot 0.8 = 12.8 + 3.2 = 16$$ và $$\sigma = 4$$.

Vì sao dùng bình phương khoảng cách mà không dùng trị tuyệt đối? Nhờ dùng bình phương, phương sai của các biến độc lập cộng được với nhau, như một mục sau sẽ cho thấy. Khoảng cách tuyệt đối trung bình không có tính chất này.

Trong thực tế, phương sai được tính bằng một công thức rút gọn, $$\operatorname{Var}(X) = \mathbb{E}[X^2] - \mu^2$$. Trong trò chơi trên, $$20 - 2^2 = 16$$, vẫn như cũ.

Để thấy vì sao công thức này đúng, ta khai triển bình phương. Sau đó lấy kỳ vọng của từng số hạng và đưa các hằng số $$2\mu$$ và $$\mu^2$$ ra ngoài, điều được phép nhờ tính tuyến tính (chứng minh ở bên dưới). Bước cuối dùng $$\mathbb{E}[X] = \mu$$:

$$
\mathbb{E}\big[(X - \mu)^2\big] = \mathbb{E}\big[X^2 - 2\mu X + \mu^2\big]
$$

$$
= \mathbb{E}[X^2] - 2\mu\,\mathbb{E}[X] + \mu^2
$$

$$
= \mathbb{E}[X^2] - \mu^2 .
$$

Nói bằng lời: trung bình của bình phương trừ đi bình phương của trung bình. Vì phương sai không thể âm, điều này cũng chứng minh $$\mathbb{E}[X^2] \ge (\mathbb{E}[X])^2$$.

Vậy thứ tự là quan trọng: bình phương trước rồi lấy trung bình (được 20 trong trò chơi trên) không giống với lấy trung bình trước rồi bình phương (được 4). Nói chung, $$\mathbb{E}[g(X)]$$ và $$g(\mathbb{E}[X])$$ khác nhau khi $$g$$ không tuyến tính. Nếu $$g$$ là hàm **lồi** (convex), tức là đồ thị của nó cong lên như đồ thị của $$x^2$$, thì cái thứ nhất không bao giờ nhỏ hơn: $$\mathbb{E}[g(X)] \ge g(\mathbb{E}[X])$$. Đó là bất đẳng thức Jensen ([[Convexity]]).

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
<figcaption>Hình 1. Hai viên xúc xắc có cùng giá trị trung bình 3.5. Viên xúc xắc cân đối rải xác suất đều cho mọi mặt (σ ≈ 1.71); viên xúc xắc "nhọn" không bao giờ ra 1 hay 6, ra 2 và 5 với xác suất 0.1 mỗi mặt, ra 3 và 4 với xác suất 0.4 mỗi mặt (σ ≈ 0.81). Các thanh màu xanh lá biểu diễn một độ lệch chuẩn về mỗi phía của giá trị trung bình.</figcaption>
</figure>

**Xúc xắc cân đối.** Mỗi giá trị $$x = 1, \dots, 6$$ có xác suất $$p(x) = 1/6$$.

1. Giá trị trung bình: $$\mathbb{E}[X] = (1 + 2 + 3 + 4 + 5 + 6)/6 = 21/6 = 3.5$$, một giá trị mà viên xúc xắc không bao giờ gieo ra được.
2. Trung bình của các bình phương (còn gọi là mô-men bậc hai): $$\mathbb{E}[X^2] = (1 + 4 + 9 + 16 + 25 + 36)/6 = 91/6 \approx 15.17$$.
3. Phương sai, tính bằng công thức rút gọn: $$91/6 - 3.5^2 = 91/6 - 49/4 = 35/12 \approx 2.92$$, nên $$\sigma \approx 1.71$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Thử tính: trung bình và phương sai của viên xúc xắc nhọn là bao nhiêu?</summary>

Theo Hình 1, $$P(2) = P(5) = 0.1$$ và $$P(3) = P(4) = 0.4$$.

1. Giá trị trung bình: $$0.1 \cdot 2 + 0.4 \cdot 3 + 0.4 \cdot 4 + 0.1 \cdot 5 = 0.2 + 1.2 + 1.6 + 0.5 = 3.5$$.
2. $$\mathbb{E}[X^2] = 0.1 \cdot 4 + 0.4 \cdot 9 + 0.4 \cdot 16 + 0.1 \cdot 25 = 0.4 + 3.6 + 6.4 + 2.5 = 12.9$$, nên $$\operatorname{Var} = 12.9 - 3.5^2 = 12.9 - 12.25 = 0.65$$ và $$\sigma \approx 0.81$$.

</details>

Kỳ vọng và phương sai trả lời hai câu hỏi khác nhau về một phép đo: kết quả tập trung quanh đâu, và một lần đo riêng lẻ có thể lệch xa đến mức nào. Hình 2 cho thấy sự khác nhau này trên dữ liệu thật, là điểm mà các học viên chấm cho bài của nhau. Khi biết giá trị đúng, khoảng cách giữa giá trị trung bình và giá trị đúng là **độ chệch** (bias), còn phương sai là phần nhiễu quanh giá trị trung bình; một phép đo có thể tốt ở mặt này nhưng tệ ở mặt kia.

<figure class="nb-fig">
<img src="/assets/img/notebook/expectation-variance-peer-graders.png" alt="Ba histogram điểm G do ba người chấm chéo cho, trục ngang là điểm từ khoảng 30 đến 105, trục dọc là xác suất, và một vạch dọc màu đen tại điểm đúng là 70. Người chấm A: histogram rộng, tâm gần 70, trải từ khoảng 35 đến 100. Người chấm B: histogram hẹp, tâm đúng 70, gần như toàn bộ xác suất nằm giữa 65 và 75. Người chấm C: histogram hẹp tương tự, nhưng tâm gần 55, lệch xa về bên trái điểm đúng." width="680" loading="lazy">
<figcaption>Hình 2. Phân phối điểm mà ba kiểu người chấm chéo cho trong một khóa học trực tuyến lớn, so với điểm đúng là 70 (vạch đen). Người chấm A đúng về trung bình nhưng có phương sai lớn; người chấm B đúng về trung bình và có phương sai nhỏ; người chấm C cũng có phương sai nhỏ, nhưng giá trị trung bình thấp hơn khoảng 15 điểm. Phương sai nhỏ không làm cho C chính xác: lấy trung bình càng nhiều điểm của C thì càng tiến gần tới 55, chứ không phải 70.
<span class="nb-credit">Nguồn: Chris Piech, <a href="https://chrispiech.github.io/probabilityForComputerScientists/en/part2/variance/">Probability for Computer Scientists</a>, "Variance".</span></figcaption>
</figure>

## Tính tuyến tính của kỳ vọng {#linearity-of-expectation}

**Mệnh đề:** $$\mathbb{E}[aX + bY + c] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y] + c$$ với *mọi* $$X, Y$$, dù chúng có phụ thuộc nhau hay không.

Ở đây $$a$$, $$b$$ và $$c$$ là các số cố định. Chẳng hạn, nếu $$\mathbb{E}[X] = 2$$ và $$\mathbb{E}[Y] = 5$$ thì $$\mathbb{E}[3X + Y + 1] = 3 \cdot 2 + 5 + 1 = 12$$.

Vì sao điều này luôn đúng? Để lấy trung bình của $$x + y$$ trên nhiều lần rút, bạn có thể cộng tất cả các tổng, hoặc cộng hết các phần x trước rồi cộng hết các phần y sau. Kết quả như nhau.

Chứng minh cho $$X + Y$$ dùng phân phối đồng thời $$p(x, y)$$, tức xác suất của từng cặp giá trị. Tách tổng thành phần $$x$$ và phần $$y$$. Cộng $$p(x, y)$$ theo mọi $$y$$ cho ta phân phối biên $$p(x)$$, và cộng theo mọi $$x$$ cho ta $$p(y)$$ (xem [[Random Variables and Distributions]]):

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

Một thừa số không đổi có thể đưa ra trước dấu tổng, và điều đó cho ta phần còn lại của mệnh đề. Chứng minh không hề giả định $$X$$ và $$Y$$ độc lập, nên quy tắc này vẫn đúng khi chúng phụ thuộc nhau.

**Ví dụ.** $$n$$ người gửi mũ, rồi các mũ bị xáo trộn và được trả lại ngẫu nhiên. Trung bình có bao nhiêu người nhận lại đúng mũ của mình? Đặt $$I_k = 1$$ nếu người thứ $$k$$ nhận đúng mũ của mình, ngược lại bằng 0. Một biến chỉ nhận 0 hoặc 1 như vậy gọi là **biến chỉ thị** (indicator). Người thứ $$k$$ nhận mỗi chiếc trong $$n$$ chiếc mũ với xác suất như nhau, nên $$\mathbb{E}[I_k] = 1 \cdot P(\text{own hat}) + 0 = 1/n$$. Các $$I_k$$ phụ thuộc nhau: nếu mọi người trừ một người đều có đúng mũ của mình, thì người cuối cùng cũng phải có đúng mũ. Tính tuyến tính vẫn đúng. Số người có đúng mũ của mình là tổng của tất cả các $$I_k$$:

$$
\mathbb{E}\Big[\sum_{k=1}^n I_k\Big] = \sum_{k=1}^n \frac1n = 1 ,
$$

vì $$n$$ số hạng $$1/n$$ cộng lại bằng 1. Vậy trung bình có một người nhận đúng mũ của mình, dù có 5 người hay 5,000 người. Viết một số đếm thành tổng các biến chỉ thị rồi cộng kỳ vọng của chúng là một phương pháp quen thuộc.

## Phương sai của một tổng {#variance-of-a-sum}

Trung bình thì luôn cộng được với nhau. Phương sai thì không. Một viên xúc xắc cân đối có phương sai $$35/12 \approx 2.92$$, và dưới đây là ba cách cộng hai con số như vậy:

| Bạn cộng gì | Phương sai của tổng |
|---|---|
| Hai lần gieo riêng biệt | 5.83 |
| Một lần gieo, tính hai lần | 11.67 |
| Mặt trên và mặt dưới của cùng một viên, luôn có tổng bằng 7 | 0 |

Ở hàng thứ nhất, hai phương sai cộng lại: $$2.92 + 2.92 \approx 5.83$$. Ở hàng thứ hai, hai con số cùng cao hoặc cùng thấp, nên tổng phân tán nhiều hơn. Ở hàng thứ ba, số này cao đúng lúc số kia thấp, nên chúng triệt tiêu nhau: tổng luôn bằng 7 và không phân tán chút nào. Vậy muốn tính phương sai của một tổng, bạn cần biết hai con số thay đổi cùng nhau như thế nào.

Đặt $$A = X - \mu_X$$ và $$B = Y - \mu_Y$$ là độ lệch so với các trung bình $$\mu_X$$ và $$\mu_Y$$, mang dấu trừ khi giá trị nhỏ hơn trung bình. **Hiệp phương sai** (covariance) là trung bình của tích hai độ lệch này:

$$
\operatorname{Cov}(X, Y) = \mathbb{E}[AB] = \mathbb{E}[(X - \mu_X)(Y - \mu_Y)] = \mathbb{E}[XY] - \mu_X \mu_Y .
$$

Nó dương khi $$X$$ và $$Y$$ có xu hướng cùng lớn hơn hoặc cùng nhỏ hơn trung bình của chúng, vì khi đó tích $$AB$$ phần lớn là dương. Nó âm khi một biến có xu hướng lớn hơn trung bình trong lúc biến kia nhỏ hơn. Dạng cuối cùng là một công thức rút gọn, giống như của phương sai.

Tổng $$X + Y$$ trừ đi trung bình của nó bằng $$A + B$$. Bình phương lên rồi lấy trung bình:

$$
\operatorname{Var}(X + Y) = \mathbb{E}\big[(A + B)^2\big] = \mathbb{E}[A^2] + \mathbb{E}[B^2] + 2\,\mathbb{E}[AB]
$$

$$
= \operatorname{Var}(X) + \operatorname{Var}(Y) + 2\operatorname{Cov}(X, Y).
$$

Điều này giải thích bảng trên, trong đó mỗi viên xúc xắc có $$\operatorname{Var} \approx 2.917$$:

- Hai lần gieo riêng biệt có hiệp phương sai 0 (chứng minh bên dưới), nên tổng có phương sai $$2.917 + 2.917 \approx 5.83$$.
- Với một lần gieo tính hai lần, $$B = A$$, nên hiệp phương sai là $$\mathbb{E}[A^2]$$, tức chính phương sai: $$2.917 + 2.917 + 2 \cdot 2.917 \approx 11.67$$.
- Với hai mặt đối nhau, $$Y = 7 - X$$, nên $$B = -A$$ và hiệp phương sai là $$-2.917$$: $$2.917 + 2.917 - 2 \cdot 2.917 = 0$$.

Chuyện gì xảy ra nếu ta nhân với $$a$$ rồi cộng $$c$$? Trung bình của $$aX + c$$ là $$a\mu + c$$, nên độ lệch so với trung bình là $$a(X - \mu)$$. Bình phương lên, ta được quy tắc nhân với hằng số $$\operatorname{Var}(aX + c) = a^2 \operatorname{Var}(X)$$. Cộng $$c$$ không làm thay đổi độ phân tán, còn nhân với $$a$$ thì độ lệch chuẩn nhân lên $$\lvert a \rvert$$ lần. Chẳng hạn, đo một chiều dài bằng xăng-ti-mét thay vì mét thì $$\sigma$$ lớn gấp 100 lần, còn phương sai lớn gấp 10,000 lần.

Khi $$X$$ và $$Y$$ độc lập, việc cái này cao hơn trung bình không nói gì về cái kia. Khi đó các tích $$AB$$ dương và âm triệt tiêu nhau khi lấy trung bình.

**Vì sao tính độc lập làm mất số hạng hiệp phương sai.** Độc lập nghĩa là $$p(x, y) = p(x)\,p(y)$$. Khi đó tổng trên mọi cặp tách được thành tích của hai tổng:

$$
\mathbb{E}[XY] = \sum_{x, y} x y\, p(x)\, p(y) = \Big(\sum_x x\, p(x)\Big)\Big(\sum_y y\, p(y)\Big) = \mu_X \mu_Y .
$$

Vậy $$\operatorname{Cov}(X, Y) = 0$$ và **phương sai của các biến độc lập cộng được với nhau**: $$\operatorname{Var}(X + Y) = \operatorname{Var}(X) + \operatorname{Var}(Y)$$. Độ lệch chuẩn thì không cộng được. Chúng kết hợp như các cạnh góc vuông của một tam giác vuông, $$\sigma_{X+Y} = \sqrt{\sigma_X^2 + \sigma_Y^2}$$: độ lệch chuẩn 3 và 4 cho $$\sqrt{9 + 16} = 5$$ chứ không phải 7, vì các sai số độc lập triệt tiêu nhau một phần.

Chiều ngược lại thì sai: hiệp phương sai bằng 0 không suy ra được tính độc lập. Cho $$X$$ bằng −1, 0 hoặc 1 với xác suất 1/3 mỗi giá trị, và $$Y = X^2$$. Khi đó $$\mathbb{E}[X] = 0$$ và $$\mathbb{E}[XY] = \mathbb{E}[X^3] = (-1 + 0 + 1)/3 = 0$$, nên hiệp phương sai bằng $$0 - 0 \cdot \mathbb{E}[Y] = 0$$. Nhưng $$Y$$ lại hoàn toàn được xác định bởi $$X$$. Hiệp phương sai chỉ nhìn thấy mối liên hệ *tuyến tính*: $$Y$$ tăng hay giảm theo một đường thẳng khi $$X$$ tăng. Ở đây $$Y$$ giảm rồi lại tăng, và hai phần này triệt tiêu nhau.

Với $$n$$ biến $$X_1, \dots, X_n$$, khai triển tương tự cho $$\operatorname{Var}\big(\sum_i X_i\big) = \sum_i \sum_j \operatorname{Cov}(X_i, X_j)$$, mỗi cặp $$(i, j)$$ một số hạng. $$n$$ số hạng có $$i = j$$ là các phương sai, vì $$\operatorname{Cov}(X_i, X_i) = \operatorname{Var}(X_i)$$. $$n(n - 1)$$ số hạng còn lại là các hiệp phương sai, và tất cả đều bằng 0 nếu các biến độc lập.

## Kỳ vọng có điều kiện {#conditional-expectation}

Giả sử 40% đơn hàng được giao bằng xe đạp, trung bình 20 phút, độ lệch chuẩn 5. 60% còn lại được giao bằng ô tô, trung bình 35 phút, độ lệch chuẩn 10. Trung bình và phương sai tính trên tất cả các đơn hàng là bao nhiêu?

Gọi $$X$$ là thời gian giao hàng và $$Y$$ là loại xe. **Kỳ vọng có điều kiện** (conditional expectation) $$\mathbb{E}[X \mid Y = y]$$ chỉ là trung bình thông thường của $$X$$ trong nhóm có $$Y = y$$: 20 với xe đạp và 35 với ô tô.

**Trung bình chung** là trung bình của các trung bình nhóm, với trọng số là kích thước nhóm: $$0.4 \cdot 20 + 0.6 \cdot 35 = 8 + 21 = 29$$ phút.

**Phương sai chung** đến từ hai nguồn. Thời gian dao động bên trong mỗi nhóm, và hai nhóm cũng có trung bình khác nhau.

1. Trong nhóm, lấy trung bình hai phương sai (bình phương của 5 và 10), vẫn với trọng số là kích thước nhóm: $$0.4 \cdot 5^2 + 0.6 \cdot 10^2 = 10 + 60 = 70$$.
2. Giữa các nhóm, tính phương sai của các trung bình nhóm quanh 29: $$0.4\,(20 - 29)^2 + 0.6\,(35 - 29)^2 = 32.4 + 21.6 = 54$$.
3. Tổng: $$70 + 54 = 124$$, nên $$\sigma = \sqrt{124} \approx 11.1$$ phút.

Nếu bạn biết loại xe, phần giữa các nhóm, 54 trong 124, sẽ mất đi. 70 còn lại vẫn ở đó, vì các chuyến giao bằng cùng một loại xe cũng khác nhau.

**Quy tắc tổng quát.** Khi chưa biết loại xe, bản thân trung bình nhóm cũng ngẫu nhiên: nó bằng 20 với xác suất 0.4 và bằng 35 với xác suất 0.6. Khi đó ta viết nó là $$\mathbb{E}[X \mid Y]$$, không kèm giá trị của $$Y$$. Lấy trung bình của nó trên các nhóm, ta được trung bình chung, như khi tính ra 29 ở trên. Đó là **công thức kỳ vọng toàn phần** (law of total expectation). Bước ở giữa dùng quy tắc nhân $$p(y)\,p(x \mid y) = p(x, y)$$:

$$
\mathbb{E}\big[\mathbb{E}[X \mid Y]\big] = \sum_y p(y) \sum_x x\, p(x \mid y) = \sum_x x \sum_y p(x, y) = \mathbb{E}[X] .
$$

Cách tách phương sai là **công thức phương sai toàn phần** (law of total variance), gồm phần trong nhóm (within groups) và phần giữa các nhóm (between groups):

$$
\operatorname{Var}(X) = \underbrace{\mathbb{E}\big[\operatorname{Var}(X \mid Y)\big]}_{\text{within groups}} + \underbrace{\operatorname{Var}\big(\mathbb{E}[X \mid Y]\big)}_{\text{between groups}} .
$$

Vì sao? Đặt $$m(Y) = \mathbb{E}[X \mid Y]$$ là trung bình nhóm. Dùng công thức rút gọn của phương sai trong một nhóm rồi chuyển vế, ta có $$\mathbb{E}[X^2 \mid Y] = \operatorname{Var}(X \mid Y) + m(Y)^2$$. Lấy trung bình trên các nhóm, ta được $$\mathbb{E}[X^2] = \mathbb{E}[\operatorname{Var}(X \mid Y)] + \mathbb{E}[m(Y)^2]$$. Giờ trừ đi $$(\mathbb{E}[X])^2$$, vốn bằng $$(\mathbb{E}[m(Y)])^2$$ theo công thức kỳ vọng toàn phần. Vế trái là $$\operatorname{Var}(X)$$. Ở vế phải, hai số hạng cuối là trung bình của bình phương của $$m(Y)$$ trừ đi bình phương của trung bình, tức là phương sai của $$m(Y)$$.

Kỳ vọng có điều kiện cũng quan trọng khi dự đoán. Giả sử bạn biết loại xe và phải đoán thời gian giao hàng, và mức phạt là bình phương của sai số. Dự đoán có mức phạt trung bình nhỏ nhất là trung bình nhóm $$\mathbb{E}[X \mid Y]$$. Vì vậy, một mô hình hồi quy, tức mô hình dự đoán một con số và được huấn luyện theo sai số bình phương, đang cố học chính trung bình có điều kiện này.

## Lấy trung bình làm giảm nhiễu {#averaging-shrinks-noise}

Lặp lại cùng một phép đo $$n$$ lần một cách độc lập, chẳng hạn gieo xúc xắc $$n$$ lần. Gọi các kết quả là $$X_1, \dots, X_n$$. Mỗi kết quả có trung bình $$\mu$$ và phương sai $$\sigma^2$$. Trung bình cộng của chúng được viết là $$\bar X = \frac1n \sum_i X_i$$ (đọc là "X ngang"). Theo tính tuyến tính, kỳ vọng của nó là $$\mathbb{E}[\bar X] = \frac1n \cdot n\mu = \mu$$. Để tính phương sai của nó, trước hết dùng quy tắc nhân với hằng số với $$a = 1/n$$, rồi cộng $$n$$ phương sai lại, điều được phép vì các kết quả độc lập với nhau:

$$
\operatorname{Var}(\bar X) = \frac{1}{n^2} \operatorname{Var}\Big(\sum_i X_i\Big) = \frac{1}{n^2} \cdot n\sigma^2 = \frac{\sigma^2}{n} .
$$

Độ lệch chuẩn của trung bình là căn bậc hai của nó, $$\sigma / \sqrt{n}$$.

Với xúc xắc: trung bình của 4 lần gieo xúc xắc cân đối vẫn có kỳ vọng 3.5, nhưng phương sai của nó là $$(35/12)/4 = 35/48 \approx 0.73$$ và độ lệch chuẩn là $$1.71/\sqrt{4} \approx 0.85$$. Với 10 viên, nó là $$1.71/\sqrt{10} \approx 0.54$$. Đây chính là các giá trị trong hình động. Với 100 lần gieo, nó là $$1.71/10 \approx 0.17$$.

Vậy 100 mẫu cho nhiễu nhỏ hơn 10 lần so với một mẫu, và muốn nhỏ hơn 10 lần nữa thì cần 10,000 mẫu. Quy tắc $$1/\sqrt{n}$$ này đúng với mọi trung bình của các mẫu độc lập. Gradient của một mini-batch, tức hướng mà việc huấn luyện thay đổi các trọng số, là một trung bình như vậy: với 100 mẫu, nó ít nhiễu hơn 10 lần so với một mẫu. Các thanh sai số trên điểm kiểm tra cũng theo quy tắc này, và các ước lượng [[Sampling and Monte Carlo|Monte Carlo]], tức trung bình của nhiều lần rút ngẫu nhiên, cũng vậy. Nếu các mẫu tương quan dương với nhau (dữ liệu bị trùng lặp, hay các khung hình video liền kề), các hiệp phương sai không mất đi mà cộng thêm vào phương sai, và việc lấy trung bình giảm nhiễu ít hơn.

### Vì sao phương sai mẫu chia cho n − 1 {#why-the-sample-variance-divides-by-n--1}

Giả sử bạn chỉ có dữ liệu và muốn ước lượng $$\sigma^2$$. Bạn không biết trung bình thật $$\mu$$, nên đo khoảng cách tới trung bình của chính mẫu mình có. Các khoảng cách này hơi nhỏ quá. Gieo xúc xắc hai lần, được 1 và 3. Trung bình mẫu là 2, và các bình phương khoảng cách tới nó cộng lại bằng $$1 + 1 = 2$$. Các bình phương khoảng cách tới trung bình thật 3.5 cộng lại bằng $$6.25 + 0.25 = 6.5$$. Trung bình mẫu là điểm có tổng bình phương khoảng cách nhỏ nhất, nên tổng này không bao giờ lớn hơn tổng tính với $$\mu$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Phép tính</summary>

Trung bình thì tổng này nhỏ hơn bao nhiêu? Tách $$X_i - \bar X = (X_i - \mu) - (\bar X - \mu)$$ rồi khai triển bình phương. Ở số hạng giữa, dùng $$\sum_i (X_i - \mu) = n(\bar X - \mu)$$, đúng vì $$\sum_i X_i = n \bar X$$:

$$
\sum_i (X_i - \bar X)^2 = \sum_i (X_i - \mu)^2 - 2(\bar X - \mu) \cdot n(\bar X - \mu) + n(\bar X - \mu)^2
$$

$$
= \sum_i (X_i - \mu)^2 - n(\bar X - \mu)^2 .
$$

Lấy kỳ vọng. Tổng thứ nhất có $$n$$ số hạng, mỗi số hạng có kỳ vọng $$\sigma^2$$, nên bằng $$n\sigma^2$$. Ở số hạng thứ hai, $$\mathbb{E}[(\bar X - \mu)^2]$$ là phương sai của trung bình mẫu, $$\sigma^2/n$$, nên số hạng này có kỳ vọng $$n \cdot \sigma^2/n = \sigma^2$$. Trừ đi, ta được

$$
\mathbb{E}\Big[\sum_i (X_i - \bar X)^2\Big] = (n - 1)\,\sigma^2 .
$$

</details>

Trung bình thì tổng bình phương khoảng cách tới $$\bar X$$ bằng $$(n - 1)\,\sigma^2$$ thay vì $$n\sigma^2$$. Vì vậy, chia nó cho $$n - 1$$ thay vì $$n$$ sẽ cho trung bình đúng bằng $$\sigma^2$$. Một ước lượng đúng về trung bình được gọi là **không chệch** (unbiased). Phương sai theo ước lượng hợp lý cực đại trong [[Maximum Likelihood and MAP Estimation]] chia cho $$n$$, nên tính trung bình thì nó chỉ bằng $$(n-1)/n$$ lần phương sai thật: 90% khi $$n = 10$$, 99% khi $$n = 100$$.

Trong code: `np.var` của NumPy mặc định chia cho $$n$$, còn `torch.var` của PyTorch chia cho $$n - 1$$.

### Luật số lớn, và sai số có thể lớn đến đâu {#the-law-of-large-numbers-and-how-far-off-you-can-be}

Khi $$n$$ tăng, trung bình của $$n$$ mẫu độc lập ngày càng tiến gần tới $$\mu$$. Đó là **luật số lớn** (law of large numbers). Hai bất đẳng thức đầu tiên trong khung bên dưới chứng minh nó.

Luật này **không** nói rằng vận may sẽ được bù lại. Sau năm lần ngửa liên tiếp, lần tung tiếp theo của một đồng xu cân đối vẫn là 50/50. Các lần tung sau không bù lại cho chuỗi đó. Chúng chỉ áp đảo nó về số lượng: dư năm mặt ngửa là nhiều trong 10 lần tung, nhưng rất ít trong 10,000 lần.

<details class="nb-more" markdown="1">
<summary markdown="span">Markov, Chebyshev và Hoeffding: một giá trị trung bình có thể lệch bao xa?</summary>

**Markov.** Nếu $$X$$ không bao giờ âm thì $$P(X \ge a) \le \mathbb{E}[X]/a$$ với mọi $$a > 0$$. Xét thu nhập có trung bình 3,000. Nhiều nhất một phần mười số người có thể kiếm được từ 30,000 trở lên, vì $$3{,}000/30{,}000 = 1/10$$. Nếu có nhiều người hơn thế, chỉ riêng thu nhập của họ đã vượt tổng thu nhập của tất cả mọi người. **Chebyshev** áp dụng điều này cho bình phương khoảng cách tới trung bình, vốn có kỳ vọng là phương sai. Ở đây $$t$$ là khoảng cách mà bạn quan tâm:

$$
P\big(\lvert X - \mu \rvert \ge t\big) = P\big((X - \mu)^2 \ge t^2\big) \le \frac{\operatorname{Var}(X)}{t^2} .
$$

Trung bình mẫu có phương sai $$\sigma^2/n$$, nên $$P(\lvert \bar X - \mu \rvert \ge t) \le \sigma^2/(n t^2)$$. Với mọi $$t$$ cố định, giá trị này tiến về 0 khi $$n$$ tăng, và điều đó chứng minh luật số lớn.

Chebyshev chỉ dùng phương sai, nên cận của nó thường cao hơn nhiều so với xác suất thật. Nếu bạn còn biết các giá trị nằm giữa 0 và 1, **bất đẳng thức Hoeffding** cho một cận giảm theo hàm mũ của $$n$$ thay vì giảm như $$1/n$$. Đó là trường hợp của accuracy trên tập test, tức trung bình của số 1 cho mỗi câu trả lời đúng và số 0 cho mỗi câu sai:

$$
P\big(\lvert \bar X - \mu \rvert \ge t\big) \le 2 e^{-2 n t^2} .
$$

Ý tưởng của chứng minh là áp dụng Markov cho $$e^{\lambda \sum_i X_i}$$, trong đó $$\lambda$$ là một số dương được chọn để cận nhỏ nhất có thể. Vì $$e^{a + b} = e^a e^b$$ và các $$X_i$$ độc lập, kỳ vọng của nó là tích của $$n$$ thừa số, và tích của $$n$$ thừa số giảm theo hàm mũ của $$n$$.

**So sánh.** Khả năng 100 lần tung đồng xu cân đối cho từ 60 mặt ngửa trở lên, hoặc từ 40 trở xuống, là bao nhiêu? Tính mặt ngửa là 1 và mặt sấp là 0. Trung bình là 0.5, phương sai của một lần tung là $$0.5 \cdot 0.5 = 0.25$$, và 60 mặt ngửa nghĩa là trung bình mẫu bằng 0.6, nên $$t = 0.1$$. Đáp số chính xác là 0.057. Hoeffding cho $$2e^{-2 \cdot 100 \cdot 0.01} = 2e^{-2} \approx 0.27$$ còn Chebyshev cho $$0.25/(100 \cdot 0.01) = 0.25$$, nên ở đây Hoeffding chưa tốt hơn. Khi $$n = 1000$$ và vẫn $$t$$ đó, Chebyshev cho 0.025 còn Hoeffding cho $$2e^{-20} \approx 4 \times 10^{-9}$$.

Cũng các công thức này cho biết cần bao nhiêu mẫu test để đo accuracy với sai số không quá 5 điểm phần trăm ($$t = 0.05$$) với xác suất ít nhất 95%. Cận phải không quá 0.05. Chebyshev, với phương sai lớn nhất có thể là 0.25, cần $$0.25/(0.05 \cdot 0.05^2) = 2{,}000$$ mẫu. Hoeffding cần $$\ln(2/0.05)/(2 \cdot 0.05^2) \approx 738$$. Cả hai đều đúng với mọi $$n$$. [[Gaussian Distribution#The central limit theorem|Định lý giới hạn trung tâm]] nói rằng sai số gần đúng theo một đường cong hình chuông, nên cho con số nhỏ hơn (ở đây khoảng 385 mẫu), nhưng phép gần đúng này chỉ tốt khi $$n$$ lớn.

</details>

## Vì sao khởi tạo trọng số lại chia cho fan-in {#why-weight-initialization-divides-by-the-fan-in}

Một nơ-ron trong mạng nơ-ron nhân mỗi đầu vào trong $$n$$ đầu vào của nó với một trọng số rồi cộng các kết quả lại: $$z = \sum_{i=1}^{n} w_i x_i$$. Số đầu vào $$n$$ được gọi là **fan-in**. Trước khi huấn luyện, các trọng số được lấy ngẫu nhiên. Chúng nên lớn cỡ nào?

**Vấn đề.** Lấy $$n = 512$$ đầu vào, mỗi đầu vào có độ lớn cỡ 1 hoặc −1, và các trọng số có trung bình 0, phương sai 1. Khi đó mỗi số hạng $$w_i x_i$$ cũng có trung bình 0 và phương sai 1. Nơ-ron cộng 512 số hạng độc lập, mỗi số hạng có phương sai 1, nên $$z$$ có phương sai 512. Trung bình của nó là 0, nên độ lệch chuẩn $$\sqrt{512} \approx 22.6$$ cho biết nó thường cách 0 bao xa. Các nơ-ron được xếp thành lớp, và mỗi lớp nhận đầu ra của lớp trước làm đầu vào. Vì vậy lớp tiếp theo, nếu mỗi nơ-ron của nó cũng có 512 đầu vào, lại làm các con số lớn thêm 22.6 lần, $$22.6 \cdot 22.6 \approx 512$$, và cứ thế tiếp tục:

| Lớp | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Độ lớn điển hình của đầu ra (độ lệch chuẩn) | 22.6 | 512 | 11,585 | 262,144 |

Máy tính lưu những con số này trong các định dạng có phạm vi giới hạn. Số lớn nhất của float16 (16 bit) là 65,504, bị vượt qua ngay ở lớp thứ 4. Số lớn nhất của float32, khoảng $$3.4 \times 10^{38}$$, bị vượt qua sau khoảng 28 lớp. Quá giới hạn đó, máy tính lưu giá trị "vô cùng", và mạng không huấn luyện được nữa.

**Cách khắc phục.** Cho mỗi trọng số phương sai $$1/512$$ thay vì 1, tức là độ lớn điển hình $$1/22.6 \approx 0.044$$. Khi đó tổng của 512 số hạng có phương sai $$512 \cdot 1/512 = 1$$, và các con số giữ nguyên độ lớn từ lớp này sang lớp khác.

**Phép tính tổng quát.** Giả sử các trọng số độc lập với nhau và với các đầu vào, có trung bình 0 và phương sai $$s^2$$. Ta dùng hai lần tính chất sau: kỳ vọng của tích các biến độc lập bằng tích các kỳ vọng của chúng.

1. Mỗi số hạng có trung bình $$\mathbb{E}[w_i]\,\mathbb{E}[x_i] = 0$$. Vì trung bình bằng 0, phương sai của nó là trung bình của bình phương, $$\mathbb{E}[w_i^2 x_i^2] = s^2\,\mathbb{E}[x_i^2]$$.
2. Các số hạng không tương quan với nhau, nghĩa là hiệp phương sai của chúng bằng 0 (với $$i \ne j$$, $$\mathbb{E}[w_i x_i w_j x_j] = \mathbb{E}[w_i]\,\mathbb{E}[w_j]\,\mathbb{E}[x_i x_j] = 0$$), nên phương sai của chúng cộng lại. Nếu mọi đầu vào có cùng trung bình của bình phương $$\mathbb{E}[x^2]$$ thì $$\operatorname{Var}(z) = n\, s^2\, \mathbb{E}[x^2]$$.
3. Chọn $$s^2 = 1/n$$ cho $$\operatorname{Var}(z) = \mathbb{E}[x^2]$$, bằng đúng phương sai của đầu vào khi đầu vào có trung bình 0.

**Khi có ReLU.** Nhiều mạng áp dụng hàm ReLU giữa các lớp, hàm này thay các số âm bằng 0. Nếu đầu vào dương và âm có khả năng như nhau và độ lớn như nhau, một nửa các bình phương trở thành 0, và $$\mathbb{E}[x^2]$$ giảm một nửa. Để bù lại thừa số 1/2, **He initialization** dùng phương sai gấp đôi, $$s^2 = 2/n$$ ([[Initialization and Normalization]]).

Phép tính tương tự giải thích thừa số $$1/\sqrt{d_k}$$ mà bạn sẽ gặp trong [[Attention]], phần của mô hình ngôn ngữ dùng để so sánh các từ với nhau. Nó so sánh chúng bằng tích vô hướng của hai vector có $$d_k$$ thành phần. Nếu các thành phần độc lập, có trung bình 0 và phương sai 1, tích vô hướng là tổng của $$d_k$$ số hạng có phương sai 1, nên có phương sai $$d_k$$. Chia nó cho $$\sqrt{d_k}$$ đưa phương sai về lại 1.

## Ma trận hiệp phương sai {#covariance-matrices}

**Vector ngẫu nhiên** (random vector) là một dãy $$d$$ số ngẫu nhiên, $$\mathbf{X} = (X_1, \dots, X_d)$$, chẳng hạn chiều cao và cân nặng của một người được chọn ngẫu nhiên. Trung bình $$\boldsymbol\mu$$ của nó là dãy gồm $$d$$ trung bình. **Ma trận hiệp phương sai** (covariance matrix) $$\Sigma$$ (chữ sigma hoa, ở đây không phải dấu tổng) là một bảng $$d \times d$$ chứa mọi hiệp phương sai: ô ở hàng $$i$$, cột $$j$$ là $$\Sigma_{ij} = \operatorname{Cov}(X_i, X_j)$$. Đường chéo chứa các phương sai. Viết trong một công thức, $$\Sigma = \mathbb{E}\big[(\mathbf{X} - \boldsymbol\mu)(\mathbf{X} - \boldsymbol\mu)^\top\big]$$: một cột nhân với một hàng cho ta bảng gồm mọi tích của hai thành phần.

Nó dùng để làm gì? Nó cho biết phương sai theo **mọi hướng** cùng một lúc, tức là phương sai của bất kỳ tổng có trọng số nào của các biến. Lấy hai biến, mỗi biến có phương sai 2, với hiệp phương sai bằng 1:

$$
\Sigma = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix} .
$$

Quy tắc tính phương sai của một tổng cho ta:

- với trọng số $$(1, 1)$$, tổng $$X_1 + X_2$$ có phương sai $$2 + 2 + 2 \cdot 1 = 6$$;
- với trọng số $$(1, -1)$$, hiệu $$X_1 - X_2$$ có phương sai $$2 + 2 - 2 \cdot 1 = 2$$.

Hai biến có xu hướng thay đổi cùng nhau. Vì vậy, khi vẽ thành các điểm trong mặt phẳng, dữ liệu phân tán theo hướng $$(1, 1)$$, nơi cả hai cùng tăng, nhiều hơn theo hướng $$(1, -1)$$, nơi một biến tăng và biến kia giảm.

Với một vector $$\mathbf{w}$$ bất kỳ, tổng có trọng số $$\mathbf{w}^\top \mathbf{X}$$ chỉ là một biến ngẫu nhiên một chiều thông thường, và $$\Sigma$$ cho phương sai của nó trong một công thức:

$$
\operatorname{Var}(\mathbf{w}^\top \mathbf{X}) = \mathbb{E}\big[\big(\mathbf{w}^\top (\mathbf{X} - \boldsymbol\mu)\big)^2\big] = \mathbb{E}\big[\mathbf{w}^\top (\mathbf{X} - \boldsymbol\mu)(\mathbf{X} - \boldsymbol\mu)^\top \mathbf{w}\big] = \mathbf{w}^\top \Sigma\, \mathbf{w} .
$$

Với $$\mathbf{w} = (1, 1)$$, $$\Sigma\,\mathbf{w} = (3, 3)$$ và $$\mathbf{w}^\top \Sigma\,\mathbf{w} = 3 + 3 = 6$$, đúng bằng số 6 ở trên. Với $$\mathbf{w} = (1, -1)$$, nó cho số 2. Cùng một hướng, $$\mathbf{w}$$ dài hơn cho phương sai lớn hơn, nên để so sánh các hướng, hãy dùng các vector có độ dài 1. Cả hai vector ở đây có độ dài $$\sqrt{2}$$. Chia chúng cho $$\sqrt{2}$$ thì phương sai chia cho 2, và ta được 3 và 1.

Từ đây suy ra hai điều. Thứ nhất, $$\mathbf{w}^\top \Sigma \mathbf{w}$$ là một phương sai, nên không bao giờ âm. Một ma trận đối xứng có tính chất này gọi là **nửa xác định dương** (positive semi-definite). Thứ hai, hướng có độ dài 1 với phương sai lớn nhất là [[Eigenvalues and Eigenvectors|vector riêng]] của $$\Sigma$$ ứng với trị riêng lớn nhất, và trị riêng đó chính là phương sai theo hướng này. Trong ví dụ, đó là hướng $$(1, 1)$$ với trị riêng 3, vì $$\Sigma\,(1, 1) = 3 \cdot (1, 1)$$. [[Principal Component Analysis]] tính các hướng này để tìm xem dữ liệu thay đổi nhiều nhất theo hướng nào. Chúng cũng là các trục của những hình elip trong bài [[Gaussian Distribution|phân phối Gauss]].

## Kỳ vọng có mặt khắp nơi trong học máy {#expectations-across-ml}

- [[Loss Functions]]: loss $$\ell(f(x), y)$$ đo xem dự đoán $$f(x)$$ của mô hình sai đến đâu khi đáp án đúng là $$y$$. Thứ ta muốn làm cho nhỏ là trung bình của nó trên mọi mẫu có thể có, tức loss kỳ vọng $$\mathbb{E}_{(x, y)}[\ell(f(x), y)]$$. Loss huấn luyện là trung bình trên các mẫu ta có.
- [[Stochastic Gradient Descent]]: gradient của một mini-batch gồm $$B$$ mẫu là một ước lượng không chệch của gradient trên toàn bộ dữ liệu huấn luyện, và phương sai của nó tỉ lệ với $$1/B$$.
- [[Overfitting and Generalization|Đánh đổi độ chệch–phương sai]]: sai số kỳ vọng trên dữ liệu mới là tổng của bình phương độ chệch, phương sai và nhiễu trong dữ liệu.
- [[Initialization and Normalization]]: trọng số ban đầu được chọn sao cho đầu ra của các lớp, gọi là activation, giữ phương sai gần như không đổi từ lớp này sang lớp khác. Batch norm và layer norm đưa chúng về trung bình 0 và phương sai 1 trong lúc huấn luyện.
- [[Entropy]] cũng là một kỳ vọng. Nó là trung bình của $$-\log p(X)$$, đại lượng lớn khi một giá trị khó xảy ra lại xuất hiện và được gọi là độ bất ngờ (surprise): $$\mathbb{E}[-\log p(X)]$$.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">$$X$$ bằng 0 với xác suất 0.5, bằng 2 với xác suất 0.3 và bằng 10 với xác suất 0.2. Tính kỳ vọng, phương sai và độ lệch chuẩn của nó.</summary>

$$\mathbb{E}[X] = 0 + 0.3 \cdot 2 + 0.2 \cdot 10 = 0.6 + 2 = 2.6$$. $$\mathbb{E}[X^2] = 0 + 0.3 \cdot 4 + 0.2 \cdot 100 = 21.2$$, nên $$\operatorname{Var}(X) = 21.2 - 2.6^2 = 21.2 - 6.76 = 14.44$$ và $$\sigma = \sqrt{14.44} = 3.8$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">$$X$$ và $$Y$$ độc lập, với $$\operatorname{Var}(X) = 1$$ và $$\operatorname{Var}(Y) = 2$$. $$\operatorname{Var}(2X - 3Y + 5)$$ bằng bao nhiêu?</summary>

$$2^2 \cdot 1 + (-3)^2 \cdot 2 = 4 + 18 = 22$$. Một hệ số nhân làm phương sai nhân với bình phương của nó, nên dấu trừ mất đi và các phương sai vẫn cộng lại. Cộng 5 không thay đổi gì. Không có số hạng hiệp phương sai vì $$X$$ và $$Y$$ độc lập.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn gieo một con xúc xắc cân đối 60 lần. Trung bình có bao nhiêu lần mặt 6 xuất hiện ngay sau một mặt 6 khác?</summary>

Có 59 cặp lần gieo liền nhau (lần 1 và 2, lần 2 và 3, cho tới lần 59 và 60), và mỗi cặp là "6 rồi 6" với xác suất $$1/6 \cdot 1/6 = 1/36$$. Đặt $$I_k = 1$$ nếu cặp thứ $$k$$ là "6 rồi 6", ngược lại bằng 0. Các cặp có chung một lần gieo thì phụ thuộc nhau, nhưng tính tuyến tính vẫn đúng: $$\mathbb{E}\big[\sum_k I_k\big] = 59/36 \approx 1.64$$ (xem [Tính tuyến tính của kỳ vọng](#linearity-of-expectation)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn tăng batch size từ 32 lên 128 mẫu độc lập. Độ lệch chuẩn của gradient mini-batch thay đổi bao nhiêu lần, và vì sao?</summary>

Nó giảm một nửa. Phương sai của trung bình $$B$$ số hạng độc lập là $$\sigma^2 / B$$, nên độ lệch chuẩn là $$\sigma/\sqrt{B}$$. Batch lớn gấp $$128/32 = 4$$ lần, và $$\sqrt{4} = 2$$. Tính toán gấp bốn mà nhiễu chỉ giảm một nửa.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một lớp có fan-in 256, đầu vào có trung bình 0 và phương sai 1, trọng số độc lập với trung bình 0. $$\operatorname{Var}(z)$$ bằng bao nhiêu nếu trọng số có phương sai 1, và nếu có phương sai $$1/256$$?</summary>

$$\operatorname{Var}(z) = n\, s^2\, \mathbb{E}[x^2]$$ với $$n = 256$$. Đầu vào có trung bình 0 và phương sai 1, nên $$\mathbb{E}[x^2] = 1$$. Với $$s^2 = 1$$, phương sai là 256 (độ lệch chuẩn 16), và nó lại nhân thêm 256 ở mỗi lớp tiếp theo cùng cỡ. Với $$s^2 = 1/256$$, nó bằng $$256 \cdot 1/256 = 1$$ và giữ nguyên từ lớp này sang lớp khác.

</details>

## Tìm hiểu thêm {#learn-more}

- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): các phần về kỳ vọng và phương sai, và về tổng các biến ngẫu nhiên.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 6, mục về các thống kê tóm tắt và tính độc lập (trung bình, hiệp phương sai, tổng các biến ngẫu nhiên).
- [Deep Learning book](https://www.deeplearningbook.org/): chương 3, mục 3.8 (Expectation, Variance and Covariance).
- [An Introduction to Statistical Learning](https://www.statlearning.com/): chương 2, mục 2.2 (Assessing Model Accuracy), về đánh đổi độ chệch–phương sai.
- [MIT 6.041, Lecture 12](https://ocw.mit.edu/courses/6-041-probabilistic-systems-analysis-and-applied-probability-fall-2010/3d68defe35d6265a9b882ef0f655f230_MIT6_041F10_L12.pdf): slide ngắn gọn về kỳ vọng có điều kiện và công thức phương sai toàn phần, với ví dụ bẻ gậy.
- [Ghi chú CS229 về bất đẳng thức Hoeffding (John Duchi)](https://cs229.stanford.edu/extra-notes/hoeffding.pdf): Markov, Chebyshev, Chernoff và Hoeffding, mỗi cái được chứng minh từ cái trước.
