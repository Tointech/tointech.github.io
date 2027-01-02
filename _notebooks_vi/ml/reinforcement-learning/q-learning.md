---
title: Q-Learning
updated: 2027-01-02
order: 2
tags: [reinforcement-learning]
---

> **Vì sao quan trọng?** Q-learning tìm ra policy tối ưu mà không cần biết xác suất chuyển trạng thái của môi trường: nó học giá trị của từng hành động chỉ từ những bước chuyển đã trải qua. Nó lưu các giá trị này trong một bảng, mỗi trạng thái và hành động một con số. Khi thay bảng bằng một mạng nơ-ron, nó trở thành DQN (deep Q-network), thuật toán đã tự học chơi các trò chơi điện tử Atari từ điểm ảnh trên màn hình.

**Cần biết trước:** [[Markov Decision Processes]] · [[Stochastic Gradient Descent]] · [[Neural Networks]]<br>**Đọc tiếp:** [[Policy Gradients]]
{: .nb-path}

## Học từ các bước chuyển thay vì từ mô hình {#learning-from-transitions-instead-of-a-model}

[[Markov Decision Processes|Value iteration]] tìm các giá trị tối ưu bằng cách quét qua mọi trạng thái, dùng các xác suất chuyển $$P(s' \mid s, a)$$ đã biết. Từ đó suy ra các giá trị hành động tối ưu $$Q^*(s, a)$$: tổng phần thưởng chiết khấu trung bình khi agent thực hiện $$a$$ ở $$s$$ rồi sau đó hành động tối ưu. Một robot hay một agent chơi game không biết $$P$$ và không thể tùy ý tới mọi trạng thái. Nó chỉ có thể thử một hành động và xem chuyện gì xảy ra. Mỗi trải nghiệm là một **bước chuyển (transition)** $$(s, a, r, s')$$: ở trạng thái $$s$$, tôi đã làm $$a$$, nhận phần thưởng $$r$$, và rơi vào $$s'$$.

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

Bắt đầu từ phương trình tối ưu Bellman cho $$Q^*$$: giá trị của một hành động bằng phần thưởng của nó cộng với giá trị đã chiết khấu của hành động tốt nhất ở trạng thái kế tiếp. Trạng thái kế tiếp là ngẫu nhiên, nên ta lấy trung bình theo nó. Chỉ số dưới của $$\mathbb{E}$$ cho biết $$s'$$ được lấy theo các xác suất $$P$$:

$$
Q^*(s, a) = \mathbb{E}_{s' \sim P(\cdot \mid s, a)} \Big[ r + \gamma \max_{a'} Q^*(s', a') \Big] .
$$

Vế phải là một trung bình mà ta không tính được (vì không biết $$P$$), nhưng mỗi bước chuyển $$(s, a, r, s')$$ cho ta một *mẫu* của đại lượng trong ngoặc. Ta có thể ước lượng một trung bình từ các mẫu đến lần lượt từng cái một, như sau.

### Trung bình chạy {#running-averages}

Giả sử ta nhận lần lượt các số $$x_1, x_2, \dots$$ và muốn tính trung bình của chúng. Viết $$\mu_n$$ cho trung bình của $$n$$ số đầu. Lấy các số 4, 8 và 3. Trung bình của hai số đầu là $$\mu_2 = 6$$. Khi số 3 đến, ta không cần xem lại các số cũ: trung bình mới là $$6 + \frac{1}{3}(3 - 6) = 5$$, đúng bằng $$(4 + 8 + 3)/3$$. Lý do là $$n - 1$$ số đầu có tổng bằng $$(n-1)\, \mu_{n-1}$$:

$$
\mu_n = \frac{1}{n} \sum_{i=1}^n x_i = \frac{1}{n} \big( (n-1)\, \mu_{n-1} + x_n \big) = \mu_{n-1} + \frac{1}{n} \big( x_n - \mu_{n-1} \big) .
$$

Nói bằng lời: dịch ước lượng một phần quãng đường về phía mẫu mới. Phần đó không nhất thiết là $$1/n$$. Với một bước cập nhật $$\alpha$$ bất kỳ giữa 0 và 1, cách làm này được gọi là **xấp xỉ ngẫu nhiên (stochastic approximation)**. [[Stochastic Gradient Descent|SGD]] cũng hoạt động như vậy: nó cũng đi những bước nhỏ dựa trên các mẫu ngẫu nhiên. Mũi tên nghĩa là "được thay bằng":

$$
\text{estimate} \leftarrow \text{estimate} + \alpha\, \big( \text{sample} - \text{estimate} \big) .
$$

(Tức là: ước lượng ← ước lượng + α (mẫu − ước lượng).)

### Temporal-difference learning {#temporal-difference-learning}

Giờ áp dụng điều này cho các giá trị. Đại lượng cần ước lượng là $$V^\pi(s)$$, return trung bình (tổng phần thưởng đã chiết khấu) từ $$s$$ khi đi theo policy $$\pi$$. Ước lượng hiện tại của ta cho nó được viết là $$V(s)$$. Cái gì được tính là một mẫu của nó? Có hai lựa chọn:

- **Chờ xem kết quả.** Chơi cho đến khi episode kết thúc và dùng toàn bộ return $$G_t$$ quan sát được. Đây là target **Monte Carlo**. (**Target** là con số mà ta dịch ước lượng về phía nó.)
- **Đi một bước rồi đoán.** Dùng một phần thưởng thật và ước lượng hiện tại của ta cho phần còn lại, $$r + \gamma V(s')$$. Đây là target **temporal-difference**, viết tắt TD, tức sai phân thời gian.

Ví dụ, giả sử hiện giờ ta tin rằng $$V(s) = 5$$ và $$V(s') = 6$$. Agent đi từ $$s$$ tới $$s'$$ và nhận $$r = 1$$. Với $$\gamma = 0.9$$, TD target là $$1 + 0.9 \cdot 6 = 6.4$$. Bước này diễn ra tốt hơn dự kiến $$6.4 - 5 = 1.4$$, và với $$\alpha = 0.1$$ ta dịch một phần mười quãng đường: $$V(s)$$ thành $$5 + 0.1 \cdot 1.4 = 5.14$$. Tổng quát,

$$
V(s) \leftarrow V(s) + \alpha \big[ r + \gamma V(s') - V(s) \big] .
$$

Phần trong ngoặc là **TD error** $$\delta$$: bước vừa rồi diễn ra tốt hơn hay tệ hơn dự kiến bao nhiêu.

Việc dùng chính ước lượng của mình bên trong target được gọi là **bootstrapping**. Cái giá của nó là độ chệch (bias), một sai số không mất đi khi lấy trung bình: khi $$V$$ còn sai thì target cũng sai. Nó có hai cái lợi. Target chỉ phụ thuộc vào một bước chuyển ngẫu nhiên thay vì cả một tương lai ngẫu nhiên, nên nó ít thay đổi hơn từ episode này sang episode khác: [[Variance|phương sai]] của nó thấp hơn. Và agent có thể học sau mỗi bước thay vì phải đợi episode kết thúc.

## Phép cập nhật Q-learning {#the-q-learning-update}

Q-learning (Watkins, 1989) là TD learning áp dụng cho phương trình *tối ưu* Bellman. Sau mỗi bước chuyển $$(s, a, r, s')$$:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \Big[ \underbrace{r + \gamma \max_{a'} Q(s', a')}_{\text{TD target}} - Q(s,a) \Big] .
$$

Nếu $$s'$$ là trạng thái kết thúc (episode dừng ở đó), không còn phần thưởng nào theo sau, và target chỉ là $$r$$. Ở đây $$\alpha \in (0, 1]$$ là learning rate và $$\gamma$$ là hệ số chiết khấu. Khác biệt duy nhất so với TD learning cho $$V$$ là phép $$\max_{a'}$$: target hỏi "giá trị của $$s'$$ là bao nhiêu nếu từ đó trở đi tôi hành động *tối ưu*?", bất kể agent thực sự sẽ làm gì tiếp theo.

Khi $$Q$$ được lưu trong một bảng, các ước lượng chắc chắn hội tụ về $$Q^*$$ (Watkins và Dayan, 1992) nếu thỏa hai điều kiện:

- mọi cặp trạng thái–hành động đều được cập nhật mãi, không bao giờ dừng, nên agent không được ngừng thử bất kỳ hành động nào;
- các bước cập nhật nhỏ dần, nhưng không quá nhanh. Với $$\alpha_n$$ là bước cập nhật ở lần ghé thăm thứ $$n$$ của một cặp, điều này nghĩa là $$\sum_n \alpha_n = \infty$$ và $$\sum_n \alpha_n^2 < \infty$$. Các bước $$\alpha_n = 1/n$$ thỏa cả hai. Vì tổng các bước là vô hạn, ước lượng có thể đi từ bất kỳ điểm xuất phát sai nào tới giá trị đúng. Vì tổng các bình phương là hữu hạn, các bước nhỏ đi đủ nhanh để nhiễu triệt tiêu khi lấy trung bình.

Trong thực tế người ta thường dùng một $$\alpha$$ nhỏ cố định. Khi đó mỗi mẫu mới vẫn làm các ước lượng dịch đi một chút, nên chúng ở gần $$Q^*$$ nhưng không bao giờ dừng hẳn ở đó.

## Tính tay: một hành lang, ba episode {#a-corridor-three-episodes-by-hand}

Một hành lang gồm bốn ô S1, S2, S3, S4. Agent bắt đầu ở S1; các hành động là sang trái (L) và sang phải (R); đi sang trái từ S1 thì đụng tường và đứng yên. Đi vào S4 được +1 và kết thúc episode; mọi phần thưởng khác bằng 0. Trong ví dụ này ta chọn $$\alpha = 0.5$$ và $$\gamma = 0.9$$, và khởi tạo $$Q = 0$$ ở mọi nơi. Ta viết S1 →R S2 cho "ở S1 agent đi sang phải và tới S2".

**Episode 1** có một bước quay lại: S1 →R S2 →L S1 →R S2 →R S3 →R S4. Mọi phép cập nhật trừ cái cuối đều có target $$0 + 0.9 \cdot 0 = 0$$, nên không có gì thay đổi. Bước chuyển cuối có target $$r = 1$$ (trạng thái kết thúc):

$$
Q(S3, R) \leftarrow 0 + 0.5\,(1 - 0) = 0.5 .
$$

**Episode 2**, đi thẳng sang phải. S1 →R S2: target $$0 + 0.9 \max(Q(S2,L), Q(S2,R)) = 0$$, không đổi. S2 →R S3: giờ target đã nhìn thấy giá trị vừa học được,

$$
\text{target} = 0 + 0.9 \cdot \max(0,\ 0.5) = 0.45, \qquad Q(S2, R) \leftarrow 0 + 0.5\,(0.45 - 0) = 0.225 .
$$

S3 →R S4: $$Q(S3, R) \leftarrow 0.5 + 0.5\,(1 - 0.5) = 0.75$$.

**Episode 3**, lại đi thẳng sang phải: $$Q(S1,R) \leftarrow 0 + 0.5\,(0.9 \cdot 0.225 - 0) = 0.101$$, rồi $$Q(S2,R) \leftarrow 0.225 + 0.5\,(0.9 \cdot 0.75 - 0.225) = 0.45$$, rồi $$Q(S3,R) \leftarrow 0.75 + 0.5\,(1 - 0.75) = 0.875$$.

Bảng dưới tổng hợp $$Q(\cdot, R)$$ sau mỗi episode, đặt cạnh các giá trị tối ưu; mọi $$Q(\cdot, L)$$ vẫn bằng 0.

| sau | Q(S1, R) | Q(S2, R) | Q(S3, R) |
|---|---|---|---|
| episode 1 | 0 | 0 | 0.5 |
| episode 2 | 0 | 0.225 | 0.75 |
| episode 3 | 0.101 | 0.45 | 0.875 |
| tối ưu $$Q^*$$ | 0.81 | 0.9 | 1 |

Có hai điều đáng chú ý. Phần thưởng lan **ngược lại, mỗi episode thêm một ô**: S1 không học được gì cho đến khi S2 có giá trị khác 0. Trong một hành lang dài thì việc này rất chậm. Có hai cách khắc phục: dùng nhiều phần thưởng thật trong target thay vì một (target nhiều bước), và học lại từ các bước chuyển đã lưu (replay, giải thích ở dưới).

Thứ hai, giá trị tối ưu chỉ phụ thuộc vào khoảng cách tới đích. Từ S3, phần thưởng 1 đến ngay; từ S2, nó đến muộn một bước; từ S1, muộn hai bước. Vậy giá trị của việc sang phải là 1, 0.9 và $$0.9^2 = 0.81$$. Với ô số $$i$$, đó là $$Q^*(S_i, R) = 0.9^{3-i}$$. Sang trái thì tốn thêm bước. Từ S1, agent ở lại S1, đáng giá 0.81, nên $$Q^*(S1, L) = 0.9 \cdot 0.81 = 0.729$$. Từ S2, nó cũng tới S1, nên $$Q^*(S2, L) = 0.729$$. Từ S3, nó tới S2, nên $$Q^*(S3, L) = 0.9 \cdot 0.9 = 0.81$$. Ở mọi ô, sang phải có giá trị lớn hơn, nên policy tham lam, tức policy chọn hành động có giá trị lớn nhất, là "luôn sang phải".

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
<figcaption>Hình 1. Bảng Q tối ưu của một gridworld 3×4 vẽ dưới dạng bản đồ nhiệt (heatmap), với γ = 0.9: mỗi ô được chia thành bốn tam giác, mỗi tam giác ứng với một hành động, tô màu theo Q*(s, a) (xanh dương là dương, cam là âm). Các bước đi là tất định, đi vào ô +1 hoặc −1 thì kết thúc episode, đụng tường thì đứng yên tại chỗ. Các mũi tên xanh lá, tức policy tham lam, đi vòng tránh ô −1. Q-learning hội tụ về bảng này chỉ từ kinh nghiệm.</figcaption>
</figure>

## Khám phá với ε-greedy {#exploration-with-ε-greedy}

Nếu agent luôn chọn hành động tốt nhất hiện tại, nó sẽ không bao giờ thử những hành động mà nó đang đánh giá thấp, và điều kiện hội tụ "mọi cặp được cập nhật vô hạn lần" sẽ không thỏa. Trong ví dụ hành lang, một agent chỉ từng đi sang trái từ S2 sẽ không có bằng chứng nào cho thấy sang phải tốt hơn.

Cách khắc phục chuẩn là hành vi **ε-greedy**: với xác suất $$\varepsilon$$, chọn một hành động ngẫu nhiên, khả năng như nhau, còn lại thì chọn $$\arg\max_a Q(s, a)$$, hành động có ước lượng lớn nhất. Với $$\varepsilon = 0.1$$, trung bình mười nước đi thì một nước là ngẫu nhiên. Thông thường $$\varepsilon$$ bắt đầu gần 1 và giảm dần về một giá trị nhỏ như 0.05 hoặc 0.01 khi các ước lượng tốt dần lên. Mọi hành động luôn giữ một xác suất khác 0, nên mọi cặp vẫn tiếp tục được ghé thăm. Một cách khác là **khởi tạo lạc quan (optimistic initialization)**: khởi tạo mọi $$Q$$ cao hơn bất kỳ return nào agent thực sự có thể nhận, chẳng hạn bằng 2 trong ví dụ hành lang, nơi nó nhận được nhiều nhất là 1. Khi đó một hành động chưa thử có giá trị lớn nhất nên được chọn. Mỗi lần thử kéo giá trị của nó xuống gần sự thật, nên agent chuyển sang hành động chưa thử tiếp theo.

## Q-learning và SARSA {#q-learning-and-sarsa}

Q-learning hành động theo một policy (ε-greedy) nhưng lại học giá trị của một policy khác (tham lam). Vì vậy nó là **off-policy**: phép $$\max_{a'}$$ trong target đánh giá hành động tham lam ở $$s'$$, bất kể agent thực sự làm gì ở đó. Nhờ vậy, nó cũng có thể học từ các bước chuyển do bất kỳ ai tạo ra, kể cả các phiên bản cũ của chính nó hay một người làm mẫu.

Một phương pháp **on-policy** học giá trị của chính policy mà nó dùng để hành động. SARSA là một phương pháp như vậy; tên nó ghép từ năm thứ nó dùng, $$s, a, r, s', a'$$. Nó thay phép max bằng giá trị của $$a'$$, hành động mà agent thực sự chọn tiếp theo, theo quy tắc ε-greedy:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \big[ r + \gamma\, Q(s', a') - Q(s,a) \big], \qquad a' \sim \varepsilon\text{-greedy}(Q(s', \cdot)) .
$$

Do đó SARSA học giá trị của chính policy ε-greedy, tính cả những sai lầm do khám phá. Sutton và Barto minh họa sự khác biệt bằng một chuyến đi dọc vách đá (cliff walking). Trên lưới 4 hàng và 12 cột, agent đi từ góc dưới bên trái tới góc dưới bên phải. Mọi ô nằm giữa hai góc đó là vách đá. Mỗi bước tốn 1; bước xuống vách đá tốn 100 và đưa agent về điểm xuất phát. Q-learning học được đường ngắn nhất chạy sát mép (tối ưu nếu bạn không bao giờ trượt chân) và liên tục rơi xuống trong lúc huấn luyện vì các hành động ngẫu nhiên, còn SARSA học được một đường dài hơn nhưng an toàn hơn, đi qua phần trên của lưới, được nhiều hơn chừng nào vẫn còn nước đi ngẫu nhiên. Q-learning trả lời câu hỏi "đường nào tốt nhất cho một agent không đi bước ngẫu nhiên nào?", còn SARSA trả lời "đường nào tốt nhất cho một agent có đi ngẫu nhiên?".

Hình 2 chạy lại thí nghiệm đó: cả hai thuật toán với cùng bước cập nhật và cùng hành vi ε-greedy, lặp lại nhiều lần.

<figure class="nb-fig">
<img src="/assets/img/notebook/q-learning-cliff-walking.png" alt="Ba panel. a: return mỗi episode qua 500 episode cho Q-learning và SARSA với epsilon 0.1; cả hai tăng từ dưới −100 trong khoảng 100 episode, sau đó SARSA ổn định gần −27 và Q-learning gần −50 với dải dao động rộng hơn nhiều. b: hai lưới 4 x 12 với vách đá dọc hàng dưới cùng giữa điểm xuất phát và đích; đường tham lam của Q-learning chạy dọc hàng ngay trên vách đá ở cả 50 lần chạy, đường của SARSA leo lên hàng trên cùng rồi đi xuống lại. c: return trung bình trên 100 episode cuối theo epsilon từ 0 đến 0.3; cả hai bằng −13 tại epsilon 0, Q-learning giảm xuống khoảng −195 tại 0.3 trong khi SARSA chỉ giảm xuống khoảng −59." loading="lazy">
<figcaption>Hình 2. Q-learning và SARSA đi dọc một vách đá (mô phỏng). (a) Trong lúc học, Q-learning nhận được ít hơn, vì các nước đi ngẫu nhiên cứ đẩy nó rơi khỏi mép. (b) Khi không còn nước đi ngẫu nhiên, đường của nó là ngắn nhất; SARSA thích đi vòng xa mép hơn. (c) Càng nhiều nước đi ngẫu nhiên, khoảng cách càng lớn. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Hình vẽ riêng cho notebook này (mô phỏng).</span></figcaption>
</figure>

## Deep Q-network {#deep-q-networks}

Một bảng cần một ô cho mỗi cặp trạng thái–hành động, điều không thể làm được với ảnh: có quá nhiều màn hình Atari khác nhau để ghé thăm hết, hay thậm chí để lưu lại. Cách giải quyết là xấp xỉ $$Q^*$$ bằng một [[Neural Networks|mạng nơ-ron]] $$Q_\theta(s, a)$$, trong đó $$\theta$$ là các trọng số của nó. Các màn hình giống nhau cho đầu ra gần giống nhau, nên điều mạng học được trên một màn hình cũng áp dụng cho những màn hình tương tự mà nó chưa từng thấy. Nếu có một danh sách hành động cố định, chẳng hạn các nút của tay cầm chơi game, mạng nhận trạng thái và cho ra một giá trị cho mỗi hành động, nên một lượt forward cho cả một hàng của bảng Q.

Huấn luyện mạng này trông giống một bài toán hồi quy bình thường. Đầu vào là trạng thái $$s$$, dự đoán là $$Q_\theta(s, a)$$, còn nhãn là TD target. Ta cực tiểu hóa bình phương của hiệu, tức bình phương TD error, bằng [[SGD]]. DQN (Mnih và cộng sự, 2013 và 2015) đã học chơi nhiều game Atari từ điểm ảnh thô theo cách này, dùng một CNN trên chồng bốn khung hình gần nhất.

Nếu không thay đổi gì thêm, việc huấn luyện này có thể **phân kỳ** (diverge): các ước lượng rời xa giá trị thật thay vì ổn định dần. Có hai điểm khác với hồi quy bình thường, và mỗi điểm cần một cách khắc phục riêng:

- **Các mẫu không độc lập: experience replay (phát lại kinh nghiệm).** Các khung hình liên tiếp trông gần như giống hệt nhau, trong khi SGD giả định các mẫu là i.i.d. (lấy độc lập từ cùng một phân phối). Vì vậy, ta lưu các bước chuyển vào một bộ đệm $$\mathcal{D}$$ chứa khoảng một triệu bước gần nhất và huấn luyện trên các mini-batch ngẫu nhiên lấy từ đó. Các mẫu trong một mini-batch ngẫu nhiên đến từ những thời điểm khác nhau, nên ít giống nhau hơn nhiều, và mỗi bước chuyển được dùng lại nhiều lần. Replay chỉ khả thi vì Q-learning là off-policy: các bước chuyển cũ đến từ một policy cũ hơn, nhưng target dùng phép max không phụ thuộc vào việc policy nào đã hành động.
- **Nhãn bị dịch chuyển: target network (mạng mục tiêu).** Nhãn được tính bằng chính mạng đó. Một bước cập nhật làm tăng dự đoán cho $$s$$ thường cũng làm tăng các giá trị của trạng thái kế tiếp $$s'$$ vốn giống nó, và do đó làm tăng nhãn. Bước cập nhật sau lại làm tăng dự đoán, và cứ thế sai số có thể lớn dần lên. Vì vậy, ta tính nhãn bằng một bản sao đóng băng $$\theta^-$$ của trọng số, được làm mới sau mỗi vài nghìn bước (hoặc cho tiến chậm dần về $$\theta$$ bằng trung bình trượt).

Với cả hai cách khắc phục, [[Loss Functions|loss]] là

$$
\mathcal{L}(\theta) = \mathbb{E}_{(s, a, r, s') \sim \mathcal{D}} \Big[ \big( r + \gamma \max_{a'} Q_{\theta^-}(s', a') - Q_\theta(s, a) \big)^2 \Big] .
$$

Ở đây $$(s, a, r, s') \sim \mathcal{D}$$ nghĩa là bước chuyển được lấy ngẫu nhiên từ bộ đệm. Khi tính gradient, ta coi target là một số cố định và chỉ lấy đạo hàm của $$Q_\theta(s, a)$$.

Bảng là một trường hợp riêng. Coi mỗi ô trong bảng là một tham số, mỗi lần dùng một bước chuyển, và đặt $$\theta^- = \theta$$. Đạo hàm của $$(\text{target} - Q)^2$$ theo $$Q$$ là $$-2\,(\text{target} - Q)$$. Vì vậy một bước gradient cộng vào ô đó $$(\text{target} - Q)$$ nhân với hai lần learning rate của gradient descent, tức chính là phép cập nhật bảng ở trên với $$\alpha$$ bằng hai lần learning rate đó.

## Ước lượng quá cao và Double DQN {#overestimation-and-double-dqn}

Phép max trong target làm cho các giá trị bị cao quá, ngay cả khi các ước lượng đúng xét theo trung bình.

Lấy bốn hành động đều có giá trị thật bằng 0. Agent không biết điều này. Nó có bốn ước lượng nhiễu, vài cái hơi cao hơn 0 và vài cái hơi thấp hơn 0. Phép max chọn cái cao nhất, và cái đó gần như luôn lớn hơn 0. Nếu nhiễu có phân phối chuẩn, độc lập và có độ lệch chuẩn 1, số lớn nhất trong bốn số trung bình vào khoảng 1.03. Vậy target nói 1.03 trong khi sự thật là 0. Ước lượng cho trạng thái hiện tại được dịch về phía target này, nên nó cũng trở nên quá cao. Sau đó nó lại được dùng trong target của các trạng thái đứng trước nó, và sai số cứ thế lan ngược dần về đầu episode.

Tổng quát, giả sử mỗi ước lượng $$\hat Q(s', a')$$ là giá trị thật $$Q(s', a')$$ cộng với một nhiễu $$\epsilon_{a'}$$ có trung bình bằng 0: $$\hat Q(s', a') = Q(s', a') + \epsilon_{a'}$$ với $$\mathbb{E}[\epsilon_{a'}] = 0$$. Vì max là một hàm lồi, bất đẳng thức Jensen ([[Convexity]]) nói rằng trung bình của max ít nhất bằng max của các trung bình:

$$
\mathbb{E}\Big[ \max_{a'} \hat Q(s', a') \Big] \ge \max_{a'} \mathbb{E}\big[ \hat Q(s', a') \big] = \max_{a'} Q(s', a') .
$$

**Double Q-learning** (van Hasselt) tách việc *chọn* hành động khỏi việc *đánh giá* nó. Double DQN tận dụng hai mạng mà DQN đã có sẵn: mạng đang được huấn luyện ($$\theta$$, gọi là mạng online) chọn hành động, còn target network ($$\theta^-$$) chấm điểm hành động đó. Target, viết là $$y$$, trở thành

$$
y = r + \gamma\, Q_{\theta^-}\Big(s',\ \arg\max_{a'} Q_\theta(s', a')\Big) .
$$

Chẳng hạn, lấy hai hành động có giá trị thật bằng 0. Mạng online ước lượng 0.8 và −0.3, nên nó chọn hành động thứ nhất. Target network mắc những sai số khác và cho hành động thứ nhất, giả sử, −0.1. Target dùng −0.1, chứ không dùng 0.8. Nói chung, nếu sai số của hai mạng gần như độc lập, hành động trông có vẻ tốt nhất do nhiễu trong $$Q_\theta$$ sẽ không bị $$Q_{\theta^-}$$ đánh giá cao một cách có hệ thống, và phần lớn độ chệch hướng lên sẽ biến mất. Chỉ dòng code tính target phải thay đổi, và nhiều agent học giá trị về sau đều dùng nó.

## Những chỗ phương pháp dựa trên giá trị gặp khó {#where-value-based-methods-struggle}

- **Kết hợp cùng lúc hàm xấp xỉ, bootstrapping và dữ liệu off-policy** ("bộ ba chết người", deadly triad, theo Sutton và Barto) có thể khiến các ước lượng giá trị phân kỳ. Hàm xấp xỉ nghĩa là một mạng thay cho bảng, bootstrapping nghĩa là target chứa ước lượng của chính ta, còn dữ liệu off-policy nghĩa là các bước chuyển do một policy khác thu thập. Replay và target network giảm rủi ro nhưng không loại bỏ được nó.
- **Không gian hành động liên tục hoặc cực lớn**: phép cập nhật cần $$\max_{a'}$$, tức hành động tốt nhất trong tất cả. Một robot đặt lực xoay của mỗi khớp bằng một số thực bất kỳ, và một mô hình ngôn ngữ có thể viết bất kỳ câu nào. Ta không thể thử hết, nên việc tìm ra hành động tốt nhất tự nó đã là một bài toán tìm kiếm khó.
- **Policy ngẫu nhiên**: policy tham lam luôn làm cùng một việc ở cùng một trạng thái. Khi chơi oẳn tù tì, đối thủ sẽ sớm nhận ra điều đó, còn một chương trình sinh văn bản sẽ luôn viết cùng một câu trả lời. Ở những trường hợp này ta cần một policy chọn ngẫu nhiên, với các xác suất thích hợp.

Cả ba điều này đều đẩy ta tới việc tối ưu trực tiếp policy, chủ đề của bài [[Policy Gradients]]. TD learning sẽ trở lại ở đó: các phương pháp actor–critic huấn luyện một policy (actor) cùng với một hàm giá trị được học (critic), và critic được huấn luyện bằng TD target.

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
<summary markdown="span">Hai hành động đều có giá trị thật bằng 0, và ước lượng của chúng mang nhiễu độc lập, có phân phối chuẩn với độ lệch chuẩn 1. Trung bình $$\max_{a'} \hat Q(s', a')$$ ước lượng cao hơn bao nhiêu?</summary>

Gọi hai ước lượng là $$X_1$$ và $$X_2$$. Số lớn hơn trong hai số bằng điểm giữa của chúng cộng nửa khoảng cách: $$\max(X_1, X_2) = (X_1 + X_2)/2 + \lvert X_1 - X_2 \rvert / 2$$. Điểm giữa có trung bình 0. Hiệu $$X_1 - X_2$$ có phân phối chuẩn với phương sai $$1 + 1 = 2$$. Giá trị tuyệt đối của một biến chuẩn có trung bình 0 và độ lệch chuẩn $$\sigma$$ có trung bình $$\sigma \sqrt{2/\pi}$$, nên $$\mathbb{E}\lvert X_1 - X_2 \rvert = \sqrt{2} \cdot \sqrt{2/\pi} = 2/\sqrt{\pi}$$. Một nửa số này là độ chệch, $$1/\sqrt{\pi} \approx 0.56$$, khoảng một nửa mức nhiễu (xem [Ước lượng quá cao và Double DQN](#overestimation-and-double-dqn)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Hành lang được kéo dài thành mười ô S1 đến S10, với phần thưởng khi đi vào S10. Nếu agent luôn đi thẳng sang phải ở mọi episode, bắt đầu từ $$Q = 0$$, thì sau bao nhiêu episode $$Q(S1, R)$$ lần đầu khác 0, và $$Q^*(S1, R)$$ bằng bao nhiêu?</summary>

Phần thưởng lan ngược mỗi episode một ô: $$Q(S9, R)$$ khác 0 từ episode 1, $$Q(S8, R)$$ từ episode 2, và $$Q(S1, R)$$ từ episode 9. Từ S1, phần thưởng đến cùng nước đi thứ chín, nên nó bị chiết khấu 8 bước: $$Q^*(S1, R) = 0.9^8 \approx 0.43$$ (xem [Tính tay: một hành lang, ba episode](#a-corridor-three-episodes-by-hand)).

</details>

## Tìm hiểu thêm {#learn-more}

- [Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html): chương 6 (Temporal-Difference Learning), phần về Q-learning; chương 5 về các phương pháp Monte Carlo làm kiến thức nền.
- [CS234 Reinforcement Learning](https://web.stanford.edu/class/cs234/): các bài giảng về điều khiển không cần mô hình (model-free control) và deep Q-learning.
- [Lilian Weng, "A (Long) Peek into Reinforcement Learning"](https://lilianweng.github.io/posts/2018-02-19-rl-overview/): một bản đồ ngắn gọn đi từ MDP đến TD, Q-learning và DQN.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Q-learning và SARSA trên bài toán đi dọc vách đá của Sutton và Barto (mô phỏng): −1 cho mỗi bước, −100 và bị đưa về điểm xuất phát khi bước xuống vách đá; α = 0.5, γ = 1. (a) Return nhận được ngay trong lúc học, kể cả các nước đi ngẫu nhiên (return trực tuyến), với ε = 0.1, làm trơn trên 10 episode. Trên 100 episode cuối, SARSA trung bình được −27.6 mỗi episode và Q-learning được −50.2: Q-learning đi sát mép, và các hành động ngẫu nhiên cứ đẩy nó rơi xuống.

(b) Các đường đi tham lam sau 500 episode. Q-learning tìm ra đường tối ưu 13 bước dọc vách đá ở cả 50 lần chạy. SARSA học một đường vòng tránh xa mép; đường tham lam phổ biến nhất của nó dài 17 bước (37 trên 50 lần chạy).

(c) Khoảng chênh lệch chính là cái giá của việc khám phá. Tại ε = 0, cả hai đều đạt mức tối ưu −13; khi ε tăng, return trực tuyến của Q-learning giảm nhanh hơn nhiều (−195 tại ε = 0.3, so với −59 của SARSA). Q-learning học giá trị của policy tham lam, còn SARSA học giá trị của policy mà nó thực sự đi theo.

</div>
