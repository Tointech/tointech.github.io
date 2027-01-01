---
title: Q-Learning
updated: 2027-01-01
order: 2
tags: [reinforcement-learning]
---

> **Vì sao quan trọng?** Q-learning tìm ra policy tối ưu mà không cần biết xác suất chuyển trạng thái của môi trường: nó học giá trị của từng hành động chỉ từ những bước chuyển đã trải qua. Khi thay bảng giá trị bằng một mạng nơ-ron, nó trở thành DQN, thuật toán đã tự học chơi các game Atari từ điểm ảnh.

**Cần biết trước:** [[Markov Decision Processes]] · [[Stochastic Gradient Descent]] · [[Neural Networks]]<br>**Đọc tiếp:** [[Policy Gradients]]
{: .nb-path}

## Học từ các bước chuyển thay vì từ mô hình {#learning-from-transitions-instead-of-a-model}

[[Markov Decision Processes|Value iteration]] tìm các giá trị hành động tối ưu $$Q^*$$ bằng cách quét qua mọi trạng thái, với các xác suất chuyển $$P(s' \mid s, a)$$ có sẵn trong tay. Một robot hay một agent chơi game không có cả hai thứ đó: nó chỉ có thể thử một hành động và xem chuyện gì xảy ra. Mỗi trải nghiệm là một **bước chuyển (transition)** $$(s, a, r, s')$$: ở trạng thái $$s$$, tôi đã làm $$a$$, nhận phần thưởng $$r$$, và rơi vào $$s'$$.

Câu hỏi của bài này: liệu ta có thể tìm ra $$Q^*$$ chỉ từ một chuỗi các bước chuyển như vậy không? Q-learning trả lời là có, với một phép cập nhật chỉ một dòng, miễn là mọi hành động vẫn tiếp tục được thử ở mọi trạng thái.

Một robot nhỏ đi trên lưới ô dưới đây mà không có bản đồ. Lần đầu tiên nó may mắn tới được +1, có bao nhiêu ô học được điều gì đó từ chuyến đi ấy?

<figure class="nb-fig">
<div class="nb-widget" data-widget="gridworld" data-config='{}'></div>
<figcaption>Q-learning trong một thế giới 3×4. Tới +1 hoặc −1 là kết thúc một episode (một chuyến đi). Lúc đầu robot đi mò; về sau nó chọn nước đi tốt nhất mà nó biết, trừ một tỉ lệ ε nước đi ngẫu nhiên. Màu nền và con số cho biết giá trị nó đã học được ở mỗi ô. Bấm nút Cho nó luyện tập.</figcaption>
</figure>

Bạn thấy gì?

- Sau lần thành công đầu tiên, chỉ một ô có giá trị: ô ngay trước đích.
- Ở các chuyến đi sau, một ô học được điều gì đó khi robot bước từ ô ấy sang một ô đã có giá trị. Vì thế hiểu biết lan ngược từ đích ra.
- Cuối cùng, ô càng xa đích thì giá trị càng nhỏ. Mỗi nước đi thêm nhân giá trị với 0.9.
- Các chuyến đi ngắn dần. Nếu đi ngẫu nhiên 100% thì các giá trị vẫn được học, nhưng chuyến đi vẫn dài, vì robot không bao giờ dùng điều nó biết.

## Từ phương trình Bellman đến một mẫu {#from-the-bellman-equation-to-a-sample}

Bắt đầu từ phương trình tối ưu Bellman cho $$Q^*$$, viết dưới dạng kỳ vọng theo trạng thái kế tiếp:

$$
Q^*(s, a) = \mathbb{E}_{s' \sim P(\cdot \mid s, a)} \Big[ r + \gamma \max_{a'} Q^*(s', a') \Big] .
$$

Vế phải là một trung bình mà ta không tính được (vì không biết $$P$$), nhưng mỗi bước chuyển $$(s, a, r, s')$$ cho ta một *mẫu* của đại lượng trong ngoặc. Mà ước lượng một trung bình bằng cách nhận từng mẫu một thì rất dễ.

### Trung bình chạy {#running-averages}

Giả sử ta nhận lần lượt các số $$x_1, x_2, \dots$$ và muốn tính trung bình của chúng. Trung bình của $$n$$ số đầu có thể cập nhật từ trung bình của $$n - 1$$ số đầu:

$$
\mu_n = \frac{1}{n} \sum_{i=1}^n x_i = \frac{1}{n} \big( (n-1)\, \mu_{n-1} + x_n \big) = \mu_{n-1} + \frac{1}{n} \big( x_n - \mu_{n-1} \big) .
$$

Nói bằng lời: dịch ước lượng một phần quãng đường về phía mẫu mới. Thay $$1/n$$ bằng một bước cập nhật $$\alpha$$, bạn được khuôn mẫu chung của **xấp xỉ ngẫu nhiên (stochastic approximation)**, cũng chính là khuôn mẫu của [[Stochastic Gradient Descent|SGD]]:

$$
\text{estimate} \leftarrow \text{estimate} + \alpha\, \big( \text{sample} - \text{estimate} \big) .
$$

(Tức là: ước lượng ← ước lượng + α (mẫu − ước lượng).)

### Temporal-difference learning {#temporal-difference-learning}

Giờ áp dụng điều này cho các giá trị. Đại lượng cần ước lượng là $$V^\pi(s)$$, return trung bình từ $$s$$ khi đi theo $$\pi$$. Cái gì được tính là một mẫu của nó? Có hai lựa chọn:

- **Chờ xem kết quả.** Chơi cho đến khi episode kết thúc và dùng toàn bộ return $$G_t$$ quan sát được. Đây là target **Monte Carlo**.
- **Đi một bước rồi đoán.** Dùng một phần thưởng thật và ước lượng hiện tại của ta cho phần còn lại, $$r + \gamma V(s')$$. Đây là target **temporal-difference**, viết tắt TD, tức sai phân thời gian.

Ví dụ, giả sử hiện giờ ta tin rằng $$V(s) = 5$$ và $$V(s') = 6$$. Agent đi từ $$s$$ tới $$s'$$ và nhận $$r = 1$$. Với $$\gamma = 0.9$$, TD target là $$1 + 0.9 \cdot 6 = 6.4$$. Bước này diễn ra tốt hơn dự kiến $$6.4 - 5 = 1.4$$, và với $$\alpha = 0.1$$ ta dịch một phần mười quãng đường: $$V(s)$$ thành $$5 + 0.1 \cdot 1.4 = 5.14$$. Tổng quát,

$$
V(s) \leftarrow V(s) + \alpha \big[ r + \gamma V(s') - V(s) \big] .
$$

Phần trong ngoặc là **TD error** $$\delta$$: bước vừa rồi diễn ra tốt hơn hay tệ hơn dự kiến bao nhiêu.

Việc dùng chính ước lượng của mình bên trong target được gọi là **bootstrapping**. Cái giá của nó là độ chệch: khi $$V$$ còn sai thì target cũng sai. Nó có hai cái lợi. Target chỉ phụ thuộc vào một bước chuyển ngẫu nhiên thay vì cả một tương lai ngẫu nhiên, nên [[Variance|phương sai]] của nó thấp hơn nhiều. Và agent có thể học sau mỗi bước thay vì phải đợi episode kết thúc.

## Phép cập nhật Q-learning {#the-q-learning-update}

Q-learning (Watkins, 1989) là TD learning áp dụng cho phương trình *tối ưu* Bellman. Sau mỗi bước chuyển $$(s, a, r, s')$$:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \Big[ \underbrace{r + \gamma \max_{a'} Q(s', a')}_{\text{TD target}} - Q(s,a) \Big] .
$$

Nếu $$s'$$ là trạng thái kết thúc, target chỉ là $$r$$. Ở đây $$\alpha \in (0, 1]$$ là learning rate và $$\gamma$$ là hệ số chiết khấu. Khác biệt duy nhất so với TD learning cho $$V$$ là phép $$\max_{a'}$$: target hỏi "giá trị của $$s'$$ là bao nhiêu nếu từ đó trở đi tôi hành động *tối ưu*?", bất kể agent thực sự sẽ làm gì tiếp theo.

Q-learning dạng bảng chắc chắn hội tụ (Watkins và Dayan, 1992) nếu thỏa hai điều kiện:

- mọi cặp trạng thái–hành động đều được cập nhật vô hạn lần; đây là một yêu cầu về khám phá (exploration);
- các bước cập nhật cho mỗi cặp thỏa $$\sum_n \alpha_n = \infty$$ và $$\sum_n \alpha_n^2 < \infty$$, ví dụ $$\alpha_n = 1/n$$ cho lần ghé thăm thứ $$n$$. Điều kiện thứ nhất cho phép ước lượng đi được một quãng xa bất kỳ; điều kiện thứ hai làm nhiễu triệt tiêu dần khi lấy trung bình.

Trong thực tế người ta thường dùng một $$\alpha$$ nhỏ cố định; khi đó các ước lượng dao động quanh $$Q^*$$ thay vì hội tụ chính xác.

## Tính tay: một hành lang, ba episode {#a-corridor-three-episodes-by-hand}

Một hành lang gồm bốn ô S1, S2, S3, S4. Agent bắt đầu ở S1; các hành động là sang trái (L) và sang phải (R); đi sang trái từ S1 thì đụng tường và đứng yên. Đi vào S4 được +1 và kết thúc episode; mọi phần thưởng khác bằng 0. Chọn $$\alpha = 0.5$$, $$\gamma = 0.9$$ và khởi tạo $$Q = 0$$ ở mọi nơi.

**Episode 1**, một chuyến đi khám phá: S1 →R S2 →L S1 →R S2 →R S3 →R S4. Mọi phép cập nhật trừ cái cuối đều có target $$0 + 0.9 \cdot 0 = 0$$, nên không có gì thay đổi. Bước chuyển cuối có target $$r = 1$$ (trạng thái kết thúc):

$$
Q(S3, R) \leftarrow 0 + 0.5\,(1 - 0) = 0.5 .
$$

**Episode 2**, đi thẳng sang phải. S1 →R S2: target $$0 + 0.9 \max(Q(S2,L), Q(S2,R)) = 0$$, không đổi. S2 →R S3: giờ target đã nhìn thấy giá trị vừa học được,

$$
\text{target} = 0 + 0.9 \cdot \max(0,\ 0.5) = 0.45, \qquad Q(S2, R) \leftarrow 0 + 0.5\,(0.45 - 0) = 0.225 .
$$

S3 →R S4: $$Q(S3, R) \leftarrow 0.5 + 0.5\,(1 - 0.5) = 0.75$$.

**Episode 3**, lại đi thẳng sang phải: $$Q(S1,R) \leftarrow 0.5 \cdot 0.9 \cdot 0.225 = 0.101$$, rồi $$Q(S2,R) \leftarrow 0.225 + 0.5\,(0.9 \cdot 0.75 - 0.225) = 0.45$$, rồi $$Q(S3,R) \leftarrow 0.75 + 0.5\,(1 - 0.75) = 0.875$$.

Bảng dưới tổng hợp $$Q(\cdot, R)$$ sau mỗi episode, đặt cạnh các giá trị tối ưu; mọi $$Q(\cdot, L)$$ vẫn bằng 0.

| sau | Q(S1, R) | Q(S2, R) | Q(S3, R) |
|---|---|---|---|
| episode 1 | 0 | 0 | 0.5 |
| episode 2 | 0 | 0.225 | 0.75 |
| episode 3 | 0.101 | 0.45 | 0.875 |
| tối ưu $$Q^*$$ | 0.81 | 0.9 | 1 |

Có hai điều đáng chú ý. Phần thưởng lan **ngược lại, mỗi episode thêm một ô**: S1 không học được gì cho đến khi S2 có giá trị khác 0. Trong một hành lang dài thì việc này rất chậm, và đó là một động lực cho các target nhiều bước và cho việc phát lại (replay) các bước chuyển đã lưu. Thứ hai, các giá trị tối ưu chỉ đơn giản là khoảng cách tới đích đã chiết khấu, $$Q^*(S_i, R) = 0.9^{3-i}$$; các hành động sang trái hội tụ về $$Q^*(S1, L) = 0.9 \cdot 0.81 = 0.729$$, $$Q^*(S2, L) = 0.729$$ và $$Q^*(S3, L) = 0.81$$, nên policy tham lam là "luôn sang phải".

<figure class="nb-fig">
<svg viewBox="0 0 420 320" width="420" role="img" aria-label="Bản đồ nhiệt của các giá trị Q tối ưu trong gridworld 3 x 4 có đích, hố và tường, kèm mũi tên chỉ hành động tham lam">
<polygon class="f1" points="18,24 114,24 66,72" fill-opacity="0.66"/>
<text class="ts tc" x="66" y="45">0.73</text>
<polygon class="f1" points="114,24 114,120 66,72" fill-opacity="0.73"/>
<text class="ts tc" x="97" y="76">0.81</text>
<polygon class="f1" points="114,120 18,120 66,72" fill-opacity="0.60"/>
<text class="ts tc" x="66" y="107">0.66</text>
<polygon class="f1" points="18,120 18,24 66,72" fill-opacity="0.66"/>
<text class="ts tc" x="35" y="76">0.73</text>
<line class="c3 thick" x1="58" y1="72" x2="82" y2="72"/>
<polygon class="f3" points="82,72 74,76 74,68"/>
<polygon class="f1" points="114,24 210,24 162,72" fill-opacity="0.73"/>
<text class="ts tc" x="162" y="45">0.81</text>
<polygon class="f1" points="210,24 210,120 162,72" fill-opacity="0.80"/>
<text class="ts tc" x="193" y="76">0.90</text>
<polygon class="f1" points="210,120 114,120 162,72" fill-opacity="0.73"/>
<text class="ts tc" x="162" y="107">0.81</text>
<polygon class="f1" points="114,120 114,24 162,72" fill-opacity="0.66"/>
<text class="ts tc" x="131" y="76">0.73</text>
<line class="c3 thick" x1="154" y1="72" x2="178" y2="72"/>
<polygon class="f3" points="178,72 170,76 170,68"/>
<polygon class="f1" points="210,24 306,24 258,72" fill-opacity="0.80"/>
<text class="ts tc" x="258" y="45">0.90</text>
<polygon class="f1" points="306,24 306,120 258,72" fill-opacity="0.88"/>
<text class="ts tc" x="289" y="76">1.00</text>
<polygon class="f1" points="306,120 210,120 258,72" fill-opacity="0.73"/>
<text class="ts tc" x="258" y="107">0.81</text>
<polygon class="f1" points="210,120 210,24 258,72" fill-opacity="0.73"/>
<text class="ts tc" x="227" y="76">0.81</text>
<line class="c3 thick" x1="250" y1="72" x2="274" y2="72"/>
<polygon class="f3" points="274,72 266,76 266,68"/>
<rect class="f1" x="306" y="24" width="96" height="96" fill-opacity="0.85"/>
<text class="tb tc" x="354" y="77">+1</text>
<polygon class="f1" points="18,120 114,120 66,168" fill-opacity="0.66"/>
<text class="ts tc" x="66" y="141">0.73</text>
<polygon class="f1" points="114,120 114,216 66,168" fill-opacity="0.60"/>
<text class="ts tc" x="97" y="172">0.66</text>
<polygon class="f1" points="114,216 18,216 66,168" fill-opacity="0.55"/>
<text class="ts tc" x="66" y="203">0.59</text>
<polygon class="f1" points="18,216 18,120 66,168" fill-opacity="0.60"/>
<text class="ts tc" x="35" y="172">0.66</text>
<line class="c3 thick" x1="66" y1="176" x2="66" y2="152"/>
<polygon class="f3" points="66,152 70,160 62,160"/>
<rect class="fm" x="114" y="120" width="96" height="96"/>
<text class="ts tc" x="162" y="172">tường</text>
<polygon class="f1" points="210,120 306,120 258,168" fill-opacity="0.80"/>
<text class="ts tc" x="258" y="141">0.90</text>
<polygon class="f2" points="306,120 306,216 258,168" fill-opacity="0.88"/>
<text class="ts tc" x="289" y="172">−1.00</text>
<polygon class="f1" points="306,216 210,216 258,168" fill-opacity="0.66"/>
<text class="ts tc" x="258" y="203">0.73</text>
<polygon class="f1" points="210,216 210,120 258,168" fill-opacity="0.73"/>
<text class="ts tc" x="227" y="172">0.81</text>
<line class="c3 thick" x1="258" y1="176" x2="258" y2="152"/>
<polygon class="f3" points="258,152 262,160 254,160"/>
<rect class="f2" x="306" y="120" width="96" height="96" fill-opacity="0.85"/>
<text class="tb tc" x="354" y="173">-1</text>
<polygon class="f1" points="18,216 114,216 66,264" fill-opacity="0.60"/>
<text class="ts tc" x="66" y="237">0.66</text>
<polygon class="f1" points="114,216 114,312 66,264" fill-opacity="0.60"/>
<text class="ts tc" x="97" y="268">0.66</text>
<polygon class="f1" points="114,312 18,312 66,264" fill-opacity="0.55"/>
<text class="ts tc" x="66" y="299">0.59</text>
<polygon class="f1" points="18,312 18,216 66,264" fill-opacity="0.55"/>
<text class="ts tc" x="35" y="268">0.59</text>
<line class="c3 thick" x1="66" y1="272" x2="66" y2="248"/>
<polygon class="f3" points="66,248 70,256 62,256"/>
<polygon class="f1" points="114,216 210,216 162,264" fill-opacity="0.60"/>
<text class="ts tc" x="162" y="237">0.66</text>
<polygon class="f1" points="210,216 210,312 162,264" fill-opacity="0.66"/>
<text class="ts tc" x="193" y="268">0.73</text>
<polygon class="f1" points="210,312 114,312 162,264" fill-opacity="0.60"/>
<text class="ts tc" x="162" y="299">0.66</text>
<polygon class="f1" points="114,312 114,216 162,264" fill-opacity="0.55"/>
<text class="ts tc" x="131" y="268">0.59</text>
<line class="c3 thick" x1="154" y1="264" x2="178" y2="264"/>
<polygon class="f3" points="178,264 170,268 170,260"/>
<polygon class="f1" points="210,216 306,216 258,264" fill-opacity="0.73"/>
<text class="ts tc" x="258" y="237">0.81</text>
<polygon class="f1" points="306,216 306,312 258,264" fill-opacity="0.60"/>
<text class="ts tc" x="289" y="268">0.66</text>
<polygon class="f1" points="306,312 210,312 258,264" fill-opacity="0.66"/>
<text class="ts tc" x="258" y="299">0.73</text>
<polygon class="f1" points="210,312 210,216 258,264" fill-opacity="0.60"/>
<text class="ts tc" x="227" y="268">0.66</text>
<line class="c3 thick" x1="258" y1="272" x2="258" y2="248"/>
<polygon class="f3" points="258,248 262,256 254,256"/>
<polygon class="f2" points="306,216 402,216 354,264" fill-opacity="0.88"/>
<text class="ts tc" x="354" y="237">−1.00</text>
<polygon class="f1" points="402,216 402,312 354,264" fill-opacity="0.60"/>
<text class="ts tc" x="385" y="268">0.66</text>
<polygon class="f1" points="402,312 306,312 354,264" fill-opacity="0.60"/>
<text class="ts tc" x="354" y="299">0.66</text>
<polygon class="f1" points="306,312 306,216 354,264" fill-opacity="0.66"/>
<text class="ts tc" x="323" y="268">0.73</text>
<line class="c3 thick" x1="362" y1="264" x2="338" y2="264"/>
<polygon class="f3" points="338,264 346,260 346,268"/>
<line class="ax" x1="18" y1="24" x2="402" y2="24"/>
<line class="ax" x1="18" y1="120" x2="402" y2="120"/>
<line class="ax" x1="18" y1="216" x2="402" y2="216"/>
<line class="ax" x1="18" y1="312" x2="402" y2="312"/>
<line class="ax" x1="18" y1="24" x2="18" y2="312"/>
<line class="ax" x1="114" y1="24" x2="114" y2="312"/>
<line class="ax" x1="210" y1="24" x2="210" y2="312"/>
<line class="ax" x1="306" y1="24" x2="306" y2="312"/>
<line class="ax" x1="402" y1="24" x2="402" y2="312"/>
<text class="ts" x="18" y="16">Q*(s, a) theo từng ô và nước đi (γ = 0.9); mũi tên xanh = argmax</text>
</svg>
<figcaption>Hình 1. Bảng Q tối ưu của một gridworld 3×4 vẽ dưới dạng bản đồ nhiệt (heatmap): mỗi ô được chia thành bốn tam giác, mỗi tam giác ứng với một hành động, tô màu theo Q*(s, a) (xanh dương là dương, cam là âm). Các bước đi là tất định, đi vào ô +1 hoặc −1 thì kết thúc episode, đụng tường thì đứng yên tại chỗ. Các mũi tên xanh lá, tức policy tham lam, đi vòng tránh ô −1. Q-learning hội tụ về bảng này chỉ từ kinh nghiệm.</figcaption>
</figure>

## Khám phá với ε-greedy {#exploration-with-ε-greedy}

Nếu agent luôn chọn hành động tốt nhất hiện tại, nó sẽ không bao giờ thử những hành động mà nó đang đánh giá thấp, và điều kiện hội tụ "mọi cặp được cập nhật vô hạn lần" sẽ không thỏa. Trong ví dụ hành lang, một agent chỉ từng đi sang trái từ S2 sẽ không có bằng chứng nào cho thấy sang phải tốt hơn.

Cách khắc phục chuẩn là hành vi **ε-greedy**: với xác suất $$\varepsilon$$, chọn một hành động ngẫu nhiên đều, còn lại thì chọn $$\arg\max_a Q(s, a)$$. Thông thường $$\varepsilon$$ bắt đầu gần 1 và giảm dần về một giá trị nhỏ như 0.05 hoặc 0.01 khi các ước lượng tốt dần lên. Mọi hành động luôn giữ một xác suất khác 0, nên mọi cặp vẫn tiếp tục được ghé thăm. Một mẹo rẻ khác là **khởi tạo lạc quan (optimistic initialization)**: khởi tạo $$Q$$ cao hơn mọi giá trị có thể đạt được, để các hành động chưa thử trông hấp dẫn cho đến khi được thử và gây thất vọng.

## Q-learning và SARSA {#q-learning-and-sarsa}

Q-learning hành động theo một policy (ε-greedy) nhưng lại học giá trị của một policy khác (tham lam). Vì vậy nó là **off-policy**: phép $$\max_{a'}$$ trong target đánh giá hành động tham lam ở $$s'$$, bất kể agent thực sự làm gì ở đó. Thêm một lợi ích: nó có thể học từ các bước chuyển do bất kỳ ai tạo ra, kể cả các phiên bản cũ của chính nó hay một người làm mẫu.

Phương án **on-policy**, SARSA (đặt tên theo bộ $$s, a, r, s', a'$$ mà nó dùng), thay phép max bằng hành động mà agent thực sự chọn tiếp theo:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \big[ r + \gamma\, Q(s', a') - Q(s,a) \big], \qquad a' \sim \varepsilon\text{-greedy}(Q(s', \cdot)) .
$$

Do đó SARSA học giá trị của chính policy ε-greedy, tính cả những sai lầm do khám phá. Sự khác biệt lộ rõ bên một vách đá: trong ví dụ đi dọc vách đá (cliff walking) của Sutton và Barto, Q-learning học được đường ngắn nhất chạy sát mép (tối ưu nếu bạn không bao giờ trượt chân) và liên tục rơi xuống trong lúc huấn luyện vì các hành động ngẫu nhiên, còn SARSA học được một đường dài hơn nhưng an toàn hơn, đi qua phần trên của lưới, tốt hơn *khi tính đến việc* nó vẫn đang khám phá. Không cách nào sai cả; chúng trả lời những câu hỏi khác nhau.

Hình 2 chạy lại thí nghiệm đó: cả hai thuật toán với cùng bước cập nhật và cùng hành vi ε-greedy, lặp lại nhiều lần.

<figure class="nb-fig">
<img src="/assets/img/notebook/q-learning-cliff-walking.png" alt="Ba panel. a: return mỗi episode qua 500 episode cho Q-learning và SARSA với epsilon 0.1; cả hai tăng từ dưới −100 trong khoảng 100 episode, sau đó SARSA ổn định gần −27 và Q-learning gần −50 với dải dao động rộng hơn nhiều. b: hai lưới 4 x 12 với vách đá dọc hàng dưới cùng giữa điểm xuất phát và đích; đường tham lam của Q-learning chạy dọc hàng ngay trên vách đá ở cả 50 lần chạy, đường của SARSA leo lên hàng trên cùng rồi đi xuống lại. c: return trung bình trên 100 episode cuối theo epsilon từ 0 đến 0.3; cả hai bằng −13 tại epsilon 0, Q-learning giảm xuống khoảng −195 tại 0.3 trong khi SARSA chỉ giảm xuống khoảng −59." loading="lazy">
<figcaption>Hình 2. Q-learning và SARSA đi dọc một vách đá (mô phỏng). (a) Trong lúc học, Q-learning nhận được ít hơn, vì các nước đi ngẫu nhiên cứ đẩy nó rơi khỏi mép. (b) Khi không còn nước đi ngẫu nhiên, đường của nó là ngắn nhất; SARSA thích đi vòng xa mép hơn. (c) Càng nhiều nước đi ngẫu nhiên, khoảng cách càng lớn. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Hình vẽ riêng cho notebook này (mô phỏng).</span></figcaption>
</figure>

## Deep Q-network {#deep-q-networks}

Một bảng cần một ô cho mỗi cặp trạng thái–hành động, điều không thể làm được với ảnh: một màn hình Atari có nhiều trạng thái khả dĩ hơn mức có thể ghé thăm hết. Cách giải quyết là xấp xỉ $$Q^*$$ bằng một [[Neural Networks|mạng nơ-ron]] $$Q_\theta(s, a)$$ có khả năng tổng quát hóa giữa các trạng thái tương tự nhau. Với hành động rời rạc, mạng nhận trạng thái và cho ra một giá trị cho mỗi hành động, nên một lượt forward cho cả một hàng của bảng Q.

Huấn luyện mạng này trông giống một bài toán hồi quy bình thường. Đầu vào là trạng thái $$s$$, dự đoán là $$Q_\theta(s, a)$$, còn nhãn là TD target. Ta cực tiểu hóa bình phương của hiệu, tức bình phương TD error, bằng [[SGD]]. DQN (Mnih và cộng sự, 2013 và 2015) đã học chơi nhiều game Atari từ điểm ảnh thô theo cách này, dùng một CNN trên chồng bốn khung hình gần nhất.

Nếu làm một cách đơn giản, việc huấn luyện sẽ phân kỳ. Có hai điểm khác với hồi quy bình thường, và mỗi điểm cần một cách khắc phục riêng:

- **Các mẫu không độc lập: experience replay (phát lại kinh nghiệm).** Các khung hình liên tiếp tương quan rất mạnh, phá vỡ giả định i.i.d. đằng sau SGD. Vì vậy, ta lưu các bước chuyển vào một bộ đệm $$\mathcal{D}$$ chứa khoảng một triệu bước gần nhất và huấn luyện trên các mini-batch ngẫu nhiên lấy từ đó. Lấy mẫu ngẫu nhiên giúp khử tương quan giữa các mẫu, và mỗi bước chuyển được dùng lại nhiều lần. Replay chỉ khả thi vì Q-learning là off-policy: các bước chuyển cũ đến từ một policy cũ hơn, và target dùng max không quan tâm điều đó.
- **Nhãn bị dịch chuyển: target network (mạng mục tiêu).** Nhãn được tính bằng chính mạng đó. Mỗi bước cập nhật làm thay đổi dự đoán cũng làm thay đổi cái nhãn mà nó đang đuổi theo, và sai số có thể tự khuếch đại chính nó. Vì vậy, ta tính nhãn bằng một bản sao đóng băng $$\theta^-$$ của trọng số, được làm mới sau mỗi vài nghìn bước (hoặc cho tiến chậm dần về $$\theta$$ bằng trung bình trượt).

Với cả hai cách khắc phục, [[Loss Functions|loss]] là

$$
\mathcal{L}(\theta) = \mathbb{E}_{(s, a, r, s') \sim \mathcal{D}} \Big[ \big( r + \gamma \max_{a'} Q_{\theta^-}(s', a') - Q_\theta(s, a) \big)^2 \Big] .
$$

Gradient chỉ đi qua $$Q_\theta(s, a)$$; target được coi như một nhãn hằng số. Với một bảng, mỗi lần một bước chuyển và $$\theta^- = \theta$$, bước gradient này chính là phép cập nhật dạng bảng ở trên, với $$\alpha$$ bằng hai lần learning rate của gradient descent (số 2 đến từ phép bình phương).

## Ước lượng quá cao và Double DQN {#overestimation-and-double-dqn}

Phép max trong target làm cho các giá trị bị cao quá, ngay cả khi các ước lượng đúng xét theo trung bình.

Lấy bốn hành động đều có giá trị thật bằng 0. Agent không biết điều này. Nó có bốn ước lượng nhiễu, vài cái hơi cao hơn 0 và vài cái hơi thấp hơn 0. Phép max chọn cái cao nhất, và cái đó gần như luôn lớn hơn 0. Nếu nhiễu độc lập và có độ lệch chuẩn 1, số lớn nhất trong bốn số trung bình vào khoảng 1.03. Vậy target nói 1.03 trong khi sự thật là 0. Qua bootstrapping, target bị thổi phồng này trở thành ước lượng được dùng ở bước tiếp theo, và sai số cứ thế lan ngược về các trạng thái phía trước.

Tổng quát, giả sử các ước lượng nhiễu nhưng không chệch, $$\hat Q(s', a') = Q(s', a') + \epsilon_{a'}$$ với $$\mathbb{E}[\epsilon_{a'}] = 0$$. Vì max là một hàm lồi, bất đẳng thức Jensen ([[Convexity]]) cho

$$
\mathbb{E}\Big[ \max_{a'} \hat Q(s', a') \Big] \ge \max_{a'} \mathbb{E}\big[ \hat Q(s', a') \big] = \max_{a'} Q(s', a') .
$$

**Double Q-learning** (van Hasselt) tách việc *chọn* hành động khỏi việc *đánh giá* nó. Double DQN tận dụng hai mạng mà DQN đã có sẵn: mạng online chọn hành động, mạng target chấm điểm hành động đó:

$$
y = r + \gamma\, Q_{\theta^-}\Big(s',\ \arg\max_{a'} Q_\theta(s', a')\Big) .
$$

Nếu sai số của hai mạng gần như độc lập, hành động trông có vẻ tốt nhất do nhiễu trong $$Q_\theta$$ sẽ không bị $$Q_{\theta^-}$$ đánh giá cao một cách có hệ thống, và phần lớn độ chệch hướng lên sẽ biến mất. Đây là một thay đổi chỉ một dòng và đã thành tiêu chuẩn trong các agent dựa trên giá trị hiện đại.

## Những chỗ phương pháp dựa trên giá trị gặp khó {#where-value-based-methods-struggle}

- **Kết hợp cùng lúc hàm xấp xỉ, bootstrapping và dữ liệu off-policy** ("bộ ba chết người", deadly triad, theo Sutton và Barto) có thể khiến các ước lượng giá trị phân kỳ; replay và target network giảm rủi ro nhưng không loại bỏ được nó.
- **Không gian hành động liên tục hoặc cực lớn**: lấy $$\max_{a'}$$ trên các mô-men xoắn ở khớp của robot, hay trên mọi câu có thể viết ra, tự nó đã là một bài toán tối ưu.
- **Policy ngẫu nhiên**: policy tham lam là tất định, nhưng trong các game có đối thủ, hoặc khi ta muốn đầu ra đa dạng, thứ ta cần lại là một policy ngẫu nhiên.

Cả ba điều này đều đẩy ta tới việc tối ưu trực tiếp policy, chủ đề của bài [[Policy Gradients]]. Các ý tưởng của Q-learning vẫn sống tiếp ở đó: critic trong các phương pháp actor–critic là một hàm giá trị được học bằng TD target.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Hiện tại $$Q(s, a) = 2$$. Agent chọn $$a$$, nhận $$r = 1$$ và đến một trạng thái không kết thúc $$s'$$ với $$Q(s', \cdot) = (3, 5)$$. Với $$\alpha = 0.1$$ và $$\gamma = 0.9$$, $$Q(s, a)$$ mới là bao nhiêu?</summary>

TD target là $$1 + 0.9 \cdot \max(3, 5) = 5.5$$, nên TD error là $$5.5 - 2 = 3.5$$ và giá trị mới là $$2 + 0.1 \cdot 3.5 = 2.35$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">DQN huấn luyện trên các bước chuyển do những phiên bản cũ hơn của policy thu thập. Vì sao điều này hợp lệ với Q-learning nhưng không hợp lệ với SARSA?</summary>

Target của Q-learning $$r + \gamma \max_{a'} Q(s', a')$$ chỉ dùng $$(s, a, r, s')$$ và đánh giá hành động tham lam ở $$s'$$, bất kể policy nào đã tạo ra bước chuyển, nên dữ liệu cũ vẫn là mẫu đúng của phương trình Bellman tối ưu. Target của SARSA dùng hành động tiếp theo $$a'$$ mà policy đang hành động thực sự đã chọn, nên một bước chuyển từ policy cũ mô tả giá trị của chính policy cũ đó (xem [Q-learning và SARSA](#q-learning-and-sarsa)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong ví dụ hành lang, ai đó khởi tạo $$Q = 0$$, luôn hành động tham lam ($$\varepsilon = 0$$) và phá thế hòa bằng cách chọn L. Chuyện gì xảy ra?</summary>

Từ S1 agent chọn L, đụng tường và đứng yên ở S1 với phần thưởng 0. Phép cập nhật giữ nguyên $$Q(S1, L) = 0$$, thế hòa lại được phá theo cùng một cách, và agent không bao giờ đến được đích, nên nó không học được gì cả. Chính việc khám phá (ε-greedy, hoặc khởi tạo lạc quan) mới giúp mọi hành động tiếp tục được thử.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Hai hành động đều có giá trị thật bằng 0, và ước lượng của chúng mang nhiễu độc lập với độ lệch chuẩn 1. Trung bình $$\max_{a'} \hat Q(s', a')$$ ước lượng cao hơn bao nhiêu?</summary>

Viết $$\max(X_1, X_2) = (X_1 + X_2)/2 + \lvert X_1 - X_2 \rvert / 2$$. Số hạng đầu có trung bình 0, còn $$X_1 - X_2$$ có phân phối chuẩn với phương sai 2, nên $$\mathbb{E}\lvert X_1 - X_2 \rvert = \sqrt{2} \cdot \sqrt{2/\pi}$$. Do đó độ chệch là $$1/\sqrt{\pi} \approx 0.56$$, khoảng một nửa mức nhiễu (xem [Ước lượng quá cao và Double DQN](#overestimation-and-double-dqn)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Hành lang được kéo dài thành mười ô S1 đến S10, với phần thưởng khi đi vào S10. Nếu agent luôn đi thẳng sang phải ở mọi episode, bắt đầu từ $$Q = 0$$, thì sau bao nhiêu episode $$Q(S1, R)$$ lần đầu khác 0, và $$Q^*(S1, R)$$ bằng bao nhiêu?</summary>

Phần thưởng lan ngược mỗi episode một ô: $$Q(S9, R)$$ khác 0 từ episode 1, $$Q(S8, R)$$ từ episode 2, và $$Q(S1, R)$$ từ episode 9. Giá trị tối ưu là khoảng cách tới đích sau chiết khấu, $$0.9^8 \approx 0.43$$ (xem [Tính tay: một hành lang, ba episode](#a-corridor-three-episodes-by-hand)).

</details>

## Tìm hiểu thêm {#learn-more}

- [Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html): chương 6 (Temporal-Difference Learning), phần về Q-learning; chương 5 về các phương pháp Monte Carlo làm kiến thức nền.
- [CS234 Reinforcement Learning](https://web.stanford.edu/class/cs234/): các bài giảng về điều khiển không cần mô hình (model-free control) và deep Q-learning.
- [Lilian Weng, "A (Long) Peek into Reinforcement Learning"](https://lilianweng.github.io/posts/2018-02-19-rl-overview/): một bản đồ ngắn gọn đi từ MDP đến TD, Q-learning và DQN.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Q-learning và SARSA trên bài toán đi dọc vách đá của Sutton và Barto (mô phỏng): −1 cho mỗi bước, −100 và bị đưa về điểm xuất phát khi bước xuống vách đá; α = 0.5, γ = 1. (a) Return trực tuyến trong lúc học với ε = 0.1, làm trơn trên 10 episode. Trên 100 episode cuối, SARSA trung bình được −27.6 mỗi episode và Q-learning được −50.2: Q-learning đi sát mép, và các hành động ngẫu nhiên cứ đẩy nó rơi xuống.

(b) Các đường đi tham lam sau 500 episode. Q-learning tìm ra đường tối ưu 13 bước dọc vách đá ở cả 50 lần chạy. SARSA học một đường vòng tránh xa mép; đường tham lam phổ biến nhất của nó dài 17 bước (37 trên 50 lần chạy).

(c) Khoảng chênh lệch chính là cái giá của việc khám phá. Tại ε = 0, cả hai đều đạt mức tối ưu −13; khi ε tăng, return trực tuyến của Q-learning giảm nhanh hơn nhiều (−195 tại ε = 0.3, so với −59 của SARSA). Q-learning học giá trị của policy tham lam, còn SARSA học giá trị của policy mà nó thực sự đi theo.

</div>
