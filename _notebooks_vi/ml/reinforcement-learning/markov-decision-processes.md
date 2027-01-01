---
title: Markov Decision Processes
subtitle: "Quá trình quyết định Markov"
updated: 2027-01-01
order: 1
tags: [reinforcement-learning]
aliases: [MDP]
---

> **Vì sao quan trọng?** MDP là ngôn ngữ chuẩn của reinforcement learning (RL, học tăng cường): một agent quan sát một trạng thái, thực hiện một hành động, nhận một phần thưởng rồi rơi vào một trạng thái mới. Mọi thuật toán RL, từ agent chơi game đến RLHF cho mô hình ngôn ngữ, đều là một cách tìm policy tốt trong một MDP nào đó.

**Cần biết trước:** [[Random Variables and Distributions]] · [[Expectation and Variance]] · [[What Is Machine Learning]]<br>**Đọc tiếp:** [[Q-Learning]] · [[Policy Gradients]]
{: .nb-path}

## Một agent trong vòng lặp {#an-agent-in-a-loop}

Một robot hút bụi phải quyết định đi đâu tiếp theo. Một chương trình chơi cờ phải chọn nước đi. Một mô hình ngôn ngữ phải chọn token tiếp theo cho câu trả lời mà một reward model sẽ chấm điểm. Cả ba có chung một cấu trúc: ở mỗi bước, agent **quan sát một trạng thái (state)**, **chọn một hành động (action)**, nhận một **phần thưởng (reward)**, và thế giới chuyển sang một **trạng thái mới**, một phần là ngẫu nhiên. Agent muốn gom được càng nhiều phần thưởng càng tốt về lâu dài, chứ không chỉ ngay lúc này.

Cái khó nằm ở chữ "về lâu dài". Một nước đi tốn kém lúc này (trả giá để sang một căn phòng tốt hơn, hy sinh một quân cờ) có thể được đền đáp về sau. Markov decision process (MDP, quá trình quyết định Markov) là mô hình toán học đơn giản nhất cho phép phát biểu chính xác sự đánh đổi này, và trả lời gọn gàng câu hỏi "hành động thế nào là tốt nhất".

## Năm thành phần {#the-five-ingredients}

Một MDP là một bộ $$(\mathcal{S}, \mathcal{A}, P, R, \gamma)$$:

- $$\mathcal{S}$$, tập các **trạng thái**: mọi thứ agent cần biết về tình huống hiện tại.
- $$\mathcal{A}$$, tập các **hành động**.
- $$P(s' \mid s, a)$$, các **xác suất chuyển trạng thái (transition probabilities)**: [[Probability Distribution|phân phối]] của trạng thái kế tiếp $$s'$$ khi thực hiện hành động $$a$$ ở trạng thái $$s$$. Với mỗi cặp $$(s, a)$$, tổng của chúng theo $$s'$$ bằng 1.
- $$R(s, a)$$, **phần thưởng kỳ vọng** khi thực hiện $$a$$ ở $$s$$: $$R(s,a) = \mathbb{E}[r_{t+1} \mid s_t = s, a_t = a]$$. (Một số sách cho phần thưởng phụ thuộc cả vào $$s'$$; lấy trung bình theo $$s'$$ sẽ đưa về dạng này.)
- $$\gamma \in [0, 1)$$, **hệ số chiết khấu (discount factor)**: một phần thưởng nhận sau $$k$$ bước chỉ có giá trị bằng $$\gamma^k$$ lần phần thưởng nhận ngay bây giờ.

Chữ *Markov* là giả định then chốt. Trạng thái kế tiếp và phần thưởng chỉ phụ thuộc vào trạng thái và hành động hiện tại, không phụ thuộc vào việc agent đã đi đến đó bằng cách nào:

$$
P(s_{t+1} \mid s_t, a_t, s_{t-1}, a_{t-1}, \dots, s_0) = P(s_{t+1} \mid s_t, a_t) .
$$

Đây là phát biểu về những gì ta đưa vào trạng thái, chứ không phải về thế giới. Một thế cờ vua có tính Markov; một khung hình video duy nhất của quả bóng đang bay thì không (thiếu thông tin vận tốc), nhưng một chồng vài khung hình gần nhất thì có. Khi agent không nhìn thấy toàn bộ trạng thái, bài toán trở thành một MDP *quan sát được một phần* (partially observable), và cách xử lý thông thường là coi lịch sử các quan sát là trạng thái. Với một [[Language Models|mô hình ngôn ngữ]], trạng thái là prompt cộng với mọi token đã sinh ra đến lúc đó, nên tính Markov được đảm bảo ngay từ cách xây dựng.

<figure class="nb-fig">
<svg viewBox="0 0 600 300" width="600" role="img" aria-label="MDP hai trạng thái A và B, với các hành động stay và go, xác suất chuyển trạng thái và phần thưởng">
<circle class="fb" cx="140" cy="150" r="32"/><circle class="c1 thick" cx="140" cy="150" r="32"/>
<text class="tb tc" x="140" y="155">A</text>
<circle class="fb" cx="460" cy="150" r="32"/><circle class="c1 thick" cx="460" cy="150" r="32"/>
<text class="tb tc" x="460" y="155">B</text>
<line class="ax" x1="165" y1="131" x2="300" y2="70"/>
<circle class="f2" cx="300" cy="70" r="5"/>
<line class="ax" x1="300" y1="70" x2="437" y2="128"/>
<polygon class="f1" points="437,128 428.1,128.6 431.2,121.2"/>
<path class="ax" d="M300,70 Q175,30 146,118"/>
<polygon class="f1" points="146,118 144.7,109.1 152.3,111.7"/>
<text class="t tc" x="325" y="58">go (r = −1)</text>
<text class="ts" x="385" y="90">0.8</text>
<text class="ts" x="186" y="46">0.2</text>
<line class="ax" x1="437" y1="172" x2="300" y2="230"/>
<circle class="f2" cx="300" cy="230" r="5"/>
<line class="ax" x1="300" y1="230" x2="165" y2="172"/>
<polygon class="f1" points="165,172 173.9,171.5 170.8,178.8"/>
<text class="t tc" x="300" y="252">go (r = 0)</text>
<text class="ts" x="222" y="214">1.0</text>
<line class="ax" x1="108" y1="150" x2="45" y2="150"/>
<circle class="f2" cx="45" cy="150" r="5"/>
<path class="ax" d="M45,150 Q55,215 117,173"/>
<polygon class="f1" points="117,173 112.6,180.8 108.1,174.2"/>
<text class="t tc" x="45" y="136">stay (r = 0)</text>
<text class="ts" x="30" y="200">1.0</text>
<line class="ax" x1="492" y1="150" x2="555" y2="150"/>
<circle class="f2" cx="555" cy="150" r="5"/>
<path class="ax" d="M555,150 Q545,215 483,173"/>
<polygon class="f1" points="483,173 491.9,174.2 487.4,180.8"/>
<text class="t tc" x="552" y="136">stay (r = +2)</text>
<text class="ts" x="498" y="206">0.9</text>
<path class="ax" d="M555,150 C590,330 150,330 140,183"/>
<polygon class="f1" points="140,183 144.5,190.7 136.6,191.3"/>
<text class="ts" x="400" y="272">0.1</text>
<text class="ts" x="10" y="20">γ = 0.9.  V* = (13.74, 17.03): go ở A, stay ở B</text>
</svg>
<figcaption>Hình 1. Một MDP hai trạng thái. Mỗi trạng thái có hai hành động (chấm cam); mỗi hành động có một phần thưởng và rẽ nhánh sang các trạng thái kế tiếp với xác suất ghi trên mũi tên. Ở lại B được +2 mỗi bước nhưng có 10% khả năng bị trượt về A; đi từ A sang B tốn 1 và thành công 80% số lần.</figcaption>
</figure>

Hình 1 là ví dụ xuyên suốt bài. Ở A, agent có thể *stay* (ở lại: phần thưởng 0, vẫn ở A) hoặc *go* (đi: trả 1, đến được B với xác suất 0.8). Ở B, agent có thể *stay* (được 2, nhưng trượt về A với xác suất 0.1) hoặc *go* về A (phần thưởng 0). Policy hiển nhiên (sang B rồi ở lại đó) là đúng, nhưng ta muốn một phương pháp tìm ra được nó ngay cả trong một MDP có một triệu trạng thái.

## Policy và return {#policies-and-returns}

Một **policy (chính sách)** $$\pi(a \mid s)$$ là quy tắc agent dùng để chọn hành động: một phân phối trên các hành động cho mỗi trạng thái. Policy tất định (deterministic) đặt xác suất 1 vào một hành động duy nhất.

Chạy một policy sinh ra một quỹ đạo (trajectory) $$s_0, a_0, r_1, s_1, a_1, r_2, \dots$$. **Return** (tổng phần thưởng chiết khấu) tính từ thời điểm $$t$$ là tổng các phần thưởng tương lai đã được chiết khấu:

$$
G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \dots = \sum_{k \ge 0} \gamma^k r_{t+k+1} .
$$

Vì sao phải chiết khấu? Có ba lý do. Thứ nhất, tổng luôn hữu hạn: nếu mọi phần thưởng thỏa $$\lvert r \rvert \le R_{\max}$$, chuỗi cấp số nhân cho

$$
\lvert G_t \rvert \le \sum_{k \ge 0} \gamma^k R_{\max} = \frac{R_{\max}}{1 - \gamma} .
$$

Thứ hai, $$1/(1-\gamma)$$ đóng vai trò **tầm nhìn hiệu dụng (effective horizon)**: với $$\gamma = 0.9$$, các phần thưởng xa hơn khoảng 10 bước gần như không đáng kể; với $$\gamma = 0.99$$ là khoảng 100 bước. Thứ ba, nó thể hiện một sự ưu tiên nhẹ cho phần thưởng đến sớm, và cho việc bớt phụ thuộc vào một tương lai xa vốn nhiều bất định. Với những bài toán luôn kết thúc (một ván game, một câu trả lời chat), dùng $$\gamma = 1$$ cũng được, vì tổng vốn đã hữu hạn; RLHF thường chấm điểm cả câu trả lời mà không chiết khấu.

Return có một công thức truy hồi chỉ một dòng, và mọi phần sau đều dựa vào nó. Tách số hạng đầu tiên ra:

$$
G_t = r_{t+1} + \gamma \big( r_{t+2} + \gamma r_{t+3} + \dots \big) = r_{t+1} + \gamma G_{t+1} .
$$

## Hàm giá trị {#value-functions}

Return là ngẫu nhiên: nó phụ thuộc vào hành động mà policy lấy mẫu và vào nơi các bước chuyển dẫn tới. Cái ta tối ưu được là [[Expectation|giá trị kỳ vọng]] của nó. Có hai phiên bản hữu ích:

$$
V^\pi(s) = \mathbb{E}_\pi \big[ G_t \mid s_t = s \big], \qquad Q^\pi(s, a) = \mathbb{E}_\pi \big[ G_t \mid s_t = s, a_t = a \big] .
$$

$$V^\pi(s)$$, **giá trị trạng thái (state value)**, cho biết ở trạng thái $$s$$ rồi đi theo $$\pi$$ thì tốt đến mức nào. $$Q^\pi(s, a)$$, **giá trị hành động (action value)**, cho biết thực hiện $$a$$ trước rồi sau đó đi theo $$\pi$$ thì tốt đến mức nào. Hai đại lượng này liên hệ với nhau theo cả hai chiều:

$$
V^\pi(s) = \sum_a \pi(a \mid s)\, Q^\pi(s, a), \qquad Q^\pi(s, a) = R(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, V^\pi(s') .
$$

Đẳng thức thứ nhất nói: giá trị của một trạng thái là trung bình các giá trị hành động, có trọng số theo policy. Đẳng thức thứ hai nói: giá trị của một hành động là phần thưởng tức thời cộng với giá trị đã chiết khấu của nơi nó dẫn tới, lấy trung bình trên các nơi có thể tới. $$Q$$ tiện dùng hơn trong thực tế, vì nó cho phép so sánh các hành động mà không cần biết $$P$$; đó là nền tảng của [[Q-Learning]].

## Phương trình Bellman {#the-bellman-equation}

Giá trị bây giờ = phần thưởng tức thời + giá trị đã chiết khấu của nơi bạn tới.

Lấy trạng thái B của Hình 1 với hành động *stay* và $$\gamma = 0.9$$. Phần thưởng là 2. Sau đó agent lại ở B với xác suất 0.9 và ở A với xác suất 0.1. Giả sử ta đã biết B đáng giá khoảng 17 và A khoảng 14. Khi đó giá trị của B phải là

$$
2 + 0.9 \cdot (0.9 \cdot 17 + 0.1 \cdot 14) = 2 + 0.9 \cdot 16.7 = 17.03 ,
$$

khớp với con số 17 mà ta giả sử. Giá trị của các trạng thái lân cận phải ăn khớp với nhau như vậy ở mọi trạng thái, và yêu cầu đó chính là phương trình Bellman.

Dưới đây là chứng minh, mỗi dòng một bước. Bắt đầu từ định nghĩa và dùng công thức truy hồi của return:

$$
V^\pi(s) = \mathbb{E}_\pi \big[ r_{t+1} + \gamma G_{t+1} \mid s_t = s \big] .
$$

Lấy điều kiện theo hành động $$a \sim \pi(\cdot \mid s)$$ và trạng thái kế tiếp $$s' \sim P(\cdot \mid s, a)$$ (luật kỳ vọng toàn phần):

$$
V^\pi(s) = \sum_a \pi(a \mid s) \Big[ R(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, \mathbb{E}_\pi \big[ G_{t+1} \mid s_t = s, a_t = a, s_{t+1} = s' \big] \Big] .
$$

Theo tính Markov, một khi đã biết $$s_{t+1} = s'$$ thì $$s$$ và $$a$$ trước đó không cho thêm thông tin gì về phần thưởng tương lai, nên kỳ vọng bên trong chính là $$V^\pi(s')$$:

$$
V^\pi(s) = \sum_a \pi(a \mid s) \Big[ R(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, V^\pi(s') \Big] .
$$

Đây là **phương trình kỳ vọng Bellman (Bellman expectation equation)**. Mỗi trạng thái cho một phương trình tuyến tính, nên với $$n = \lvert \mathcal{S} \rvert$$ trạng thái ta có $$n$$ phương trình cho $$n$$ giá trị chưa biết, và giải được chúng. Mục tiếp theo làm việc này bằng tay cho hai trạng thái.

Với nhiều trạng thái, viết bằng ma trận thì gọn hơn. Ta gom:

- các giá trị vào một vector $$V^\pi \in \mathbb{R}^n$$;
- các phần thưởng đã lấy trung bình theo policy vào một vector $$R^\pi$$;
- các xác suất chuyển đã lấy trung bình theo policy vào một ma trận $$P^\pi$$, với $$P^\pi_{ss'} = \sum_a \pi(a \mid s) P(s' \mid s, a)$$.

Khi đó

$$
V^\pi = R^\pi + \gamma P^\pi V^\pi \quad\Longrightarrow\quad (I - \gamma P^\pi)\, V^\pi = R^\pi \quad\Longrightarrow\quad V^\pi = (I - \gamma P^\pi)^{-1} R^\pi .
$$

Ma trận nghịch đảo luôn tồn tại. Mỗi hàng của $$P^\pi$$ có tổng bằng 1, nên mọi trị riêng của $$\gamma P^\pi$$ có môđun không quá $$\gamma < 1$$, và $$I - \gamma P^\pi$$ không thể có trị riêng bằng 0 ([[Eigenvalues and Eigenvectors]]).

### Đánh giá một policy trên MDP hai trạng thái {#evaluating-a-policy-on-the-two-state-mdp}

Xét policy "go ở A, stay ở B" với $$\gamma = 0.9$$. Viết phương trình Bellman cho từng trạng thái:

$$
V_A = -1 + 0.9\,(0.2\, V_A + 0.8\, V_B), \qquad V_B = 2 + 0.9\,(0.1\, V_A + 0.9\, V_B) .
$$

Chuyển các ẩn sang vế trái:

$$
0.82\, V_A - 0.72\, V_B = -1, \qquad -0.09\, V_A + 0.19\, V_B = 2 .
$$

Từ phương trình thứ hai, $$V_A = (0.19\, V_B - 2)/0.09$$. Thế vào phương trình thứ nhất rồi nhân với 0.09: $$0.1558\, V_B - 1.64 - 0.0648\, V_B = -0.09$$, nên $$0.091\, V_B = 1.55$$ và

$$
V_B = 17.033, \qquad V_A = \frac{0.19 \cdot 17.033 - 2}{0.09} = 13.736 .
$$

Thử kiểm tra xem có hợp lý không: ở B, agent được 2 mỗi bước trong khoảng 10 bước hiệu dụng, nên giá trị cỡ 20 là điều dễ đoán; thỉnh thoảng bị trượt về A, nơi nó phải trả giá để quay lại, kéo giá trị xuống còn 17. Policy lười "stay ở mọi nơi" cho $$V_A = 0$$ và $$V_B = 2/(1 - 0.9 \cdot 0.9) = 10.53$$: nó không bao giờ chịu bỏ chi phí để rời A, còn ở B thì sớm muộn cũng trượt về A và kẹt luôn ở đó.

## Giá trị tối ưu và phương trình tối ưu Bellman {#optimal-values-and-the-bellman-optimality-equation}

Policy $$\pi$$ tốt ít nhất bằng $$\pi'$$ nếu $$V^\pi(s) \ge V^{\pi'}(s)$$ ở *mọi* trạng thái. Một MDP hữu hạn luôn có một policy tối ưu $$\pi^*$$ tốt nhất ở mọi trạng thái cùng lúc, và có thể chọn nó là tất định. Các giá trị của nó được ký hiệu là $$V^*$$ và $$Q^*$$.

Agent tối ưu chọn hành động tốt nhất thay vì lấy trung bình theo một policy, nên phép lấy trung bình theo $$a$$ trong phương trình Bellman trở thành phép lấy max:

$$
V^*(s) = \max_a \Big[ R(s,a) + \gamma \sum_{s'} P(s' \mid s, a)\, V^*(s') \Big], \qquad Q^*(s, a) = R(s, a) + \gamma \sum_{s'} P(s' \mid s, a) \max_{a'} Q^*(s', a') .
$$

Khi đã biết $$Q^*$$, hành động tối ưu trở nên đơn giản: $$\pi^*(s) = \arg\max_a Q^*(s, a)$$. Đó là lý do phần lớn RL xoay quanh việc ước lượng $$Q^*$$. Phép max làm phương trình trở thành phi tuyến, nên không còn giải bằng ma trận nghịch đảo được; thay vào đó, ta lặp.

## Value iteration {#value-iteration}

**Value iteration** (lặp giá trị) biến phương trình tối ưu thành một phép cập nhật. Bắt đầu từ một $$V_0$$ bất kỳ (chẳng hạn toàn số 0) và lặp lại cho mọi trạng thái:

$$
V_{k+1}(s) = \max_a \Big[ R(s,a) + \gamma \sum_{s'} P(s' \mid s, a)\, V_k(s') \Big] .
$$

Viết gọn là $$V_{k+1} = \mathcal{T} V_k$$, trong đó $$\mathcal{T}$$ là **toán tử tối ưu Bellman (Bellman optimality operator)**. Sau $$k$$ lượt quét (sweep) qua mọi trạng thái, $$V_k(s)$$ là return kỳ vọng tốt nhất có thể đạt được trong $$k$$ bước (cộng thêm $$V_0$$ đã chiết khấu ở cuối). Vì vậy, thông tin về phần thưởng lan dần ra từ nơi nó xuất hiện, mỗi lượt quét thêm một bước.

### Ba lượt quét trên gridworld 2×2 {#three-sweeps-on-a-22-gridworld}

Bốn ô: A (trên trái), B (trên phải), C (dưới trái) và đích G (dưới phải). Các hành động là lên, xuống, trái, phải. Một bước di chuyển thành công với xác suất 0.8; nếu không, agent đứng yên tại chỗ (sàn trơn). Đi vào G được +1 và kết thúc episode, nên $$V(G) = 0$$; mọi phần thưởng khác bằng 0; $$\gamma = 0.9$$.

Do tính đối xứng, B và C có cùng giá trị; nước đi tốt nhất của chúng là vào G. Nước đi tốt nhất của A là về phía B (hoặc C). Hai phép cập nhật là:

$$
V_{k+1}(B) = 0.8 \cdot 1 + 0.2 \cdot 0.9\, V_k(B), \qquad V_{k+1}(A) = 0.8 \cdot 0.9\, V_k(B) + 0.2 \cdot 0.9\, V_k(A) .
$$

Bảng dưới liệt kê các giá trị sau mỗi lượt quét đồng bộ, bắt đầu từ toàn số 0.

| lượt quét | V(A) | V(B) = V(C) | cách tính |
|---|---|---|---|
| 0 | 0 | 0 | khởi đầu |
| 1 | 0 | 0.800 | B: 0.8 · 1 + 0.18 · 0; A chỉ thấy toàn số 0 |
| 2 | 0.576 | 0.944 | B: 0.8 + 0.18 · 0.8; A: 0.72 · 0.8 + 0.18 · 0 |
| 3 | 0.783 | 0.970 | B: 0.8 + 0.18 · 0.944; A: 0.72 · 0.944 + 0.18 · 0.576 |
| ∞ | 0.857 | 0.976 | điểm bất động: B = 0.8/0.82, A = 0.72 B / 0.82 |

Sau lượt quét 1, chỉ những ô kề đích mới "biết" về đích; sau lượt quét 2, tin tức đã tới A. Các lượt quét còn lại chỉ tinh chỉnh các con số để tính đến xác suất bị trượt, với sai số giảm theo một hệ số gần như không đổi mỗi lần. Lấy argmax ở bất kỳ lượt quét nào từ lượt 2 trở đi đều đã cho ra policy tối ưu, từ rất lâu trước khi các giá trị hội tụ; chính nhận xét này dẫn tới policy iteration ở phần dưới.

## Vì sao value iteration hội tụ {#why-value-iteration-converges}

Value iteration bắt đầu từ những giá trị hoàn toàn tự đặt ra, chẳng hạn toàn số 0. Vì sao lặp lại phép cập nhật lại sửa được chúng?

Giả sử mọi giá trị ban đầu sai nhiều nhất là 10, và $$\gamma = 0.9$$. Một lượt quét tính mỗi giá trị mới từ hai phần:

1. phần thưởng, vốn được biết chính xác và không thêm sai số nào;
2. $$\gamma$$ nhân với trung bình của các giá trị cũ. Trung bình của các sai số không bao giờ lớn hơn sai số lớn nhất, nên nó sai nhiều nhất là 10, và nhân với 0.9 thì còn nhiều nhất là 9.

Việc chọn hành động tốt nhất không làm điều này tệ hơn. Vậy sau một lượt quét mọi giá trị sai nhiều nhất là 9, sau hai lượt nhiều nhất là 8.1, và cứ thế tiến về 0.

Để viết điều này thành công thức, ta đo khoảng cách giữa hai vector giá trị bằng phần tử lớn nhất của hiệu, tức chuẩn max $$\lVert V \rVert_\infty = \max_s \lvert V(s) \rvert$$. Với hai vector giá trị bất kỳ $$V$$ và $$U$$:

$$
\lVert \mathcal{T} V - \mathcal{T} U \rVert_\infty \le \gamma\, \lVert V - U \rVert_\infty .
$$

Một phép cập nhật thu nhỏ mọi khoảng cách theo một hệ số cố định nhỏ hơn 1 được gọi là **ánh xạ co (contraction)**.

<details class="nb-more" markdown="1">
<summary markdown="span">Chứng minh: vì sao một lượt quét thu hẹp khoảng cách</summary>

Xét một trạng thái $$s$$. Đặt $$f(a) = R(s,a) + \gamma \sum_{s'} P(s' \mid s,a) V(s')$$ và $$g(a)$$ là biểu thức tương tự với $$U$$. Giá trị max không thể thay đổi nhiều hơn mức thay đổi lớn nhất tại từng điểm, $$\lvert \max_a f(a) - \max_a g(a) \rvert \le \max_a \lvert f(a) - g(a) \rvert$$. Trong $$f - g$$, các phần thưởng triệt tiêu nhau:

$$
\lvert (\mathcal{T}V)(s) - (\mathcal{T}U)(s) \rvert \le \max_a \Big\lvert \gamma \sum_{s'} P(s' \mid s, a) \big( V(s') - U(s') \big) \Big\rvert
$$

$$
\le \gamma \max_a \sum_{s'} P(s' \mid s, a)\, \lvert V(s') - U(s') \rvert
$$

$$
\le \gamma \max_a \sum_{s'} P(s' \mid s, a)\, \lVert V - U \rVert_\infty = \gamma\, \lVert V - U \rVert_\infty .
$$

Bước cuối dùng việc các xác suất có tổng bằng 1: trung bình của một dãy số không thể lớn hơn số lớn nhất trong dãy. Lấy max theo $$s$$ ở vế trái là ra khẳng định.

</details>

Điểm bất động của $$\mathcal{T}$$ là một vector giá trị mà một lượt quét không làm thay đổi. Các giá trị thật $$V^*$$ là một điểm như vậy, vì chúng thỏa phương trình tối ưu. Theo định lý điểm bất động Banach, một ánh xạ co có đúng một điểm bất động, và lặp ánh xạ đó từ bất kỳ điểm xuất phát nào cũng hội tụ về điểm này. Vậy value iteration luôn kết thúc ở $$V^*$$.

Tốc độ được suy ra như trong ví dụ. Áp dụng bất đẳng thức $$k$$ lần với $$U = V^*$$ (khi đó $$\mathcal{T}U = U$$):

$$
\lVert V_k - V^* \rVert_\infty \le \gamma^k \lVert V_0 - V^* \rVert_\infty .
$$

Với $$\gamma = 0.9$$, để giảm sai số ban đầu xuống còn 1% cần $$k \ge \ln 0.01 / \ln 0.9 \approx 44$$ lượt quét; với $$\gamma = 0.99$$ cần khoảng 459. Tầm nhìn càng dài thì lập kế hoạch càng chậm, một điều bạn sẽ gặp lại nhiều lần trong RL. Cùng lập luận đó (bỏ phép max) cho thấy lặp toán tử *kỳ vọng* Bellman sẽ hội tụ về $$V^\pi$$; đây là cách đánh giá policy khi $$n$$ quá lớn để tính ma trận nghịch đảo.

Hình 2 chạy value iteration đến cùng, trên một gridworld đủ lớn để thấy các giá trị lan ra, và trên MDP hai trạng thái của Hình 1.

<figure class="nb-fig">
<img src="/assets/img/notebook/markov-decision-processes-value-iteration.png" alt="Ba panel. a: một gridworld 5 x 7 có tường, một đích +1 và một hố −1 ở mép phải, tô màu theo giá trị sau 4 lượt quét của value iteration; chỉ chín ô gần đích khác 0, với các mũi tên tham lam chỉ về phía đích. b: cùng lưới đó sau khi hội tụ, mọi ô được tô màu từ 0.30 đến 0.98, các mũi tên tạo thành đường đi tới đích tránh được hố; ô dưới cùng bên trái có giá trị 0.34. c: sai số chuẩn max theo số lượt quét trên thang log cho MDP hai trạng thái: hai đường thẳng cho gamma 0.9 và 0.99 nằm trên các cận co nét đứt tương ứng, có vòng tròn đánh dấu nơi sai số đạt 1 phần trăm ở lượt quét 44 và 458, và một đường gridworld màu xám giảm nhanh hơn nhiều." loading="lazy">
<figcaption>Hình 2. Value iteration từ đầu đến cuối. (a) Một gridworld có tường (xám đậm), một đích (+1) và một hố (−1). Sau 4 lượt quét, giá trị mới lan tới các ô cách đích trong vòng bốn bước; mũi tên chỉ hành động tham lam. (b) Các giá trị cuối cùng và policy tối ưu, vốn đi vòng tránh hố. (c) Sai số trên MDP hai trạng thái của Hình 1 giảm theo hệ số γ sau mỗi lượt quét (nét đứt: cận trên); gridworld (xám) nhanh hơn vì các episode của nó có kết thúc. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Hình vẽ riêng cho notebook này (tính toán).</span></figcaption>
</figure>

## Policy iteration {#policy-iteration}

Value iteration làm cả việc đánh giá lẫn cải thiện trong cùng một lượt quét. **Policy iteration** (lặp policy) tách hai việc đó ra:

1. **Đánh giá**: tính chính xác $$V^\pi$$ (giải hệ phương trình tuyến tính, hoặc lặp toán tử kỳ vọng).
2. **Cải thiện**: hành động tham lam theo nó, $$\pi'(s) = \arg\max_a Q^\pi(s, a)$$ với $$Q^\pi(s,a) = R(s,a) + \gamma \sum_{s'} P(s' \mid s,a) V^\pi(s')$$.
3. Lặp lại cho đến khi policy không còn thay đổi.

Vì sao bước cải thiện không bao giờ làm tệ đi? Theo cách xây dựng, $$Q^\pi(s, \pi'(s)) \ge Q^\pi(s, \pi(s)) = V^\pi(s)$$ ở mọi trạng thái: đi theo $$\pi'$$ một bước rồi sau đó theo $$\pi$$ tốt ít nhất bằng đi theo $$\pi$$ từ đầu. Áp dụng lập luận này cho mọi bước tiếp theo (đó là **định lý cải thiện policy**, policy improvement theorem) ta được $$V^{\pi'} \ge V^\pi$$ ở mọi nơi. Nếu không có gì thay đổi, $$V^\pi$$ thỏa phương trình tối ưu, nên $$\pi$$ là tối ưu. Chỉ có $$\lvert \mathcal{A} \rvert^{\lvert \mathcal{S} \rvert}$$ policy tất định, và không policy nào lặp lại, nên vòng lặp chắc chắn dừng, thường chỉ sau rất ít vòng.

Trên MDP hai trạng thái, bắt đầu từ policy lười "stay, stay" với $$V = (0, 10.53)$$:

- Ở A: $$Q(A, \text{go}) = -1 + 0.9\,(0.2 \cdot 0 + 0.8 \cdot 10.53) = 6.58 > Q(A, \text{stay}) = 0$$, nên chuyển sang *go*.
- Ở B: $$Q(B, \text{stay}) = 2 + 0.9\,(0.9 \cdot 10.53) = 10.53 > Q(B, \text{go}) = 0$$, nên giữ *stay*.

Đánh giá policy "go, stay" cho $$V = (13.74, 17.03)$$, như đã tính ở trên. Cải thiện thêm lần nữa: $$Q(A, \text{stay}) = 0.9 \cdot 13.736 = 12.36 < 13.74$$ và $$Q(B, \text{go}) = 12.36 < 17.03$$, nên không có gì thay đổi, và "go ở A, stay ở B" là tối ưu chỉ sau hai vòng. Ngược lại, value iteration bắt đầu từ 0 cho $$(0, 2)$$, $$(0.44, 3.62)$$, $$(1.69, 4.97)$$ sau ba lượt quét, vẫn còn rất xa $$(13.74, 17.03)$$, vì với $$\gamma = 0.9$$ sai số chỉ giảm 10% sau mỗi lượt quét.

## Khi không biết mô hình {#when-the-model-is-unknown}

Value iteration và policy iteration là **lập kế hoạch (planning)**: chúng cần $$P$$ và $$R$$ được viết ra tường minh, và phải quét qua mọi trạng thái. Cả hai giả định này đều không đúng trong phần lớn các bài toán thú vị. Không ai đưa sẵn cho bạn xác suất chuyển trạng thái của game Atari hay của một cuộc trò chuyện với con người, và cờ vây có nhiều trạng thái đến mức không bao giờ liệt kê hết được.

Reinforcement learning giữ lại các phương trình Bellman nhưng thay các tổng theo $$s'$$ bằng **mẫu** lấy từ kinh nghiệm, và thay các bảng bằng các hàm xấp xỉ như [[Neural Networks]]. Từ đó có hai họ phương pháp:

- **Dựa trên giá trị (value-based)**: ước lượng $$Q^*$$ từ các bước chuyển được lấy mẫu rồi hành động tham lam. [[Q-Learning]] chính là phương trình tối ưu Bellman được biến thành một phép cập nhật ngẫu nhiên; DQN thêm vào một mạng nơ-ron.
- **Dựa trên policy (policy-based)**: tham số hóa trực tiếp $$\pi_\theta$$ và leo theo gradient của $$V^{\pi_\theta}$$, ước lượng từ các return được lấy mẫu. [[Policy Gradients]] (REINFORCE, actor–critic, PPO) đi theo hướng này, và đây là thứ [[RLHF and DPO|RLHF]] dùng để fine-tune mô hình ngôn ngữ: trạng thái là đoạn văn bản đã có, hành động là token tiếp theo, bước chuyển là tất định (nối thêm token đó), và phần thưởng đến ở cuối câu trả lời.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một trạng thái chỉ có một hành động, cho phần thưởng 3 và luôn quay về chính trạng thái đó. Với $$\gamma = 0.8$$, giá trị của nó là bao nhiêu?</summary>

Phương trình Bellman là $$V = 3 + 0.8\, V$$, nên $$0.2\, V = 3$$ và $$V = 15$$. Tính bằng tổng cấp số nhân $$3/(1 - 0.8)$$ cũng ra cùng kết quả.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một agent chơi một trò chơi bóng và chỉ quan sát được khung hình hiện tại. Vì sao quan sát này có thể không phải là một trạng thái Markov, và cách khắc phục thường dùng là gì?</summary>

Một khung hình cho biết quả bóng ở đâu nhưng không cho biết nó đang đi về đâu: thiếu vận tốc, nên quá khứ vẫn còn mang thông tin về tương lai. Xếp chồng vài khung hình gần nhất (hay nói chung, dùng lịch sử các quan sát) sẽ khôi phục tính Markov.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với $$\gamma = 0.95$$ và phần thưởng bị chặn $$\lvert r \rvert \le 1$$, tầm nhìn hiệu dụng là bao nhiêu, và return lớn nhất có thể là bao nhiêu?</summary>

Tầm nhìn hiệu dụng là $$1/(1 - \gamma) = 20$$ bước, và chuỗi cấp số nhân chặn return bởi $$\lvert G_t \rvert \le 1/(1 - 0.95) = 20$$ (xem [Policy và return](#policies-and-returns)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Có phải chạy value iteration cho đến khi các giá trị hội tụ thì policy tham lam mới tối ưu không?</summary>

Không. Policy tham lam thường đã tối ưu từ rất lâu trước khi các giá trị ổn định: trong gridworld 2×2, argmax đã đúng từ lượt quét 2, trong khi các giá trị vẫn còn thay đổi. Chính nhận xét này dẫn tới policy iteration.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao các phương pháp học mà không có mô hình của môi trường thường ước lượng $$Q^*(s, a)$$ chứ không phải $$V^*(s)$$?</summary>

Muốn hành động tham lam từ $$V^*$$, bạn phải nhìn trước một bước, $$\max_a [R(s,a) + \gamma \sum_{s'} P(s' \mid s, a) V^*(s')]$$, và điều đó cần xác suất chuyển trạng thái. Với $$Q^*$$, hành động tốt nhất đơn giản là $$\arg\max_a Q^*(s, a)$$, không cần mô hình nào.

</details>

## Tìm hiểu thêm {#learn-more}

- [Sutton & Barto, Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html): chương 3 (Finite MDPs) và chương 4 (Dynamic Programming).
- [CS234 Reinforcement Learning](https://web.stanford.edu/class/cs234/): các bài giảng đầu tiên về MDP, đánh giá policy và lập kế hoạch.
- [CS229 lecture notes](https://cs229.stanford.edu/main_notes.pdf): phần ghi chú về reinforcement learning và điều khiển (MDP, value iteration và policy iteration).

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Value iteration, tính từ đầu đến cuối.

(a) Một gridworld 5×7 có tường (xám đậm), một đích trị giá +1 và một hố trị giá −1, cả hai đều kết thúc episode. Giống ví dụ 2×2, một bước di chuyển thành công với xác suất 0.8 và nếu không thì agent đứng yên; γ = 0.9. Sau 4 lượt quét từ V₀ = 0, chỉ 9 ô cách đích trong vòng bốn bước mới có giá trị khác 0; các mũi tên chỉ hành động tham lam tại đó.

(b) V\* đã hội tụ và policy tối ưu. Các ô cạnh hố đi vòng tránh nó, và ô dưới cùng bên trái có giá trị 0.34. Policy tham lam ngừng thay đổi sau 9 lượt quét, trong khi các giá trị vẫn tiếp tục được tinh chỉnh.

(c) Sai số theo chuẩn max trên MDP hai trạng thái của Hình 1. Nó nằm đúng trên cận co γᵏ‖V₀ − V\*‖∞ (nét đứt) và giảm còn 1% giá trị ban đầu sau 44 lượt quét với γ = 0.9 và 458 lượt với γ = 0.99. Gridworld (xám) đạt mức đó chỉ sau 16 lượt quét vì các episode của nó có kết thúc: cận trên là trường hợp xấu nhất, ứng với những bài toán kéo dài mãi mãi.

</div>
