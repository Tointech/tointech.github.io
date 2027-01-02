---
title: Markov Decision Processes
subtitle: "Quá trình quyết định Markov"
updated: 2027-01-02
order: 1
tags: [reinforcement-learning]
aliases: [MDP]
---

> **Vì sao quan trọng?** MDP là ngôn ngữ chuẩn của reinforcement learning (RL, học tăng cường): một agent quan sát một trạng thái, thực hiện một hành động, nhận một phần thưởng rồi rơi vào một trạng thái mới. Mọi thuật toán RL đều là một cách tìm policy tốt, tức một quy tắc chọn hành động tốt, trong một MDP nào đó. Điều này đúng với các chương trình chơi game cũng như với RLHF, phương pháp huấn luyện mô hình ngôn ngữ dựa trên đánh giá của con người về các câu trả lời của nó.

**Cần biết trước:** [[Random Variables and Distributions]] · [[Expectation and Variance]] · [[What Is Machine Learning]]<br>**Đọc tiếp:** [[Q-Learning]] · [[Policy Gradients]]
{: .nb-path}

## Một agent trong vòng lặp {#an-agent-in-a-loop}

Một robot hút bụi phải quyết định đi đâu tiếp theo. Một chương trình chơi cờ phải chọn nước đi. Một mô hình ngôn ngữ phải chọn token tiếp theo (một từ hoặc một mẩu của từ) cho câu trả lời, và một mô hình thứ hai, gọi là reward model, sẽ chấm điểm câu trả lời hoàn chỉnh. Cả ba có chung một cấu trúc. Bên ra quyết định được gọi là **agent**. Ở mỗi bước, agent **quan sát một trạng thái (state)**, **chọn một hành động (action)**, nhận một **phần thưởng (reward)**, và thế giới chuyển sang một **trạng thái mới**, một phần là ngẫu nhiên. Agent muốn gom được càng nhiều phần thưởng càng tốt về lâu dài, chứ không chỉ ngay lúc này.

Cái khó nằm ở chữ "về lâu dài". Một nước đi tốn kém lúc này (trả giá để sang một căn phòng tốt hơn, hy sinh một quân cờ) có thể được đền đáp về sau. Markov decision process (MDP, quá trình quyết định Markov) là một mô hình toán học cho tình huống này. Nó diễn đạt sự đánh đổi bằng các con số, nhờ đó "cách hành động tốt nhất" có thể được định nghĩa và tính ra.

## Năm thành phần {#the-five-ingredients}

Một MDP gồm năm thứ, viết là $$(\mathcal{S}, \mathcal{A}, P, R, \gamma)$$. Thời gian trôi theo từng bước $$t = 0, 1, 2, \dots$$. Ta viết $$s_t$$ cho trạng thái ở bước $$t$$, $$a_t$$ cho hành động thực hiện ở đó, và $$r_{t+1}$$ cho phần thưởng nhận được ngay sau đó.

- $$\mathcal{S}$$, tập các **trạng thái**: mọi thứ agent cần biết về tình huống hiện tại.
- $$\mathcal{A}$$, tập các **hành động**.
- $$P(s' \mid s, a)$$, các **xác suất chuyển trạng thái (transition probabilities)**: [[Probability Distribution|phân phối]] của trạng thái kế tiếp $$s'$$ khi thực hiện hành động $$a$$ ở trạng thái $$s$$. Dấu phẩy trong $$s'$$ nghĩa là "kế tiếp". Với mỗi cặp $$(s, a)$$, xác suất của mọi trạng thái kế tiếp có thể xảy ra cộng lại bằng 1.
- $$R(s, a)$$, **phần thưởng kỳ vọng** khi thực hiện $$a$$ ở $$s$$: $$R(s,a) = \mathbb{E}[r_{t+1} \mid s_t = s, a_t = a]$$, tức phần thưởng trung bình khi làm như vậy nhiều lần. (Một số sách cho phần thưởng phụ thuộc cả vào $$s'$$; lấy trung bình theo $$s'$$ sẽ đưa về dạng này.)
- $$\gamma \in [0, 1)$$, **hệ số chiết khấu (discount factor)**: một phần thưởng nhận sau $$k$$ bước chỉ có giá trị bằng $$\gamma^k$$ lần phần thưởng nhận ngay bây giờ. Với $$\gamma = 0.9$$, phần thưởng 1 đến muộn 3 bước chỉ được tính là $$0.9^3 = 0.729$$.

Chữ *Markov* là giả định then chốt. Trạng thái kế tiếp và phần thưởng chỉ phụ thuộc vào trạng thái và hành động hiện tại, không phụ thuộc vào việc agent đã đi đến đó bằng cách nào:

$$
P(s_{t+1} \mid s_t, a_t, s_{t-1}, a_{t-1}, \dots, s_0) = P(s_{t+1} \mid s_t, a_t) .
$$

Vế trái biết toàn bộ lịch sử, vế phải chỉ biết hiện tại, và cả hai cho cùng xác suất. Trạng thái có tính chất này được gọi là có tính Markov. Điều đó đúng hay không tùy vào những gì ta đưa vào trạng thái. Một thế cờ vua có tính Markov, vì các nước đi hợp lệ và kết quả của chúng chỉ phụ thuộc vào thế cờ, dù nó xuất hiện bằng cách nào (thế cờ phải gồm cả việc đến lượt ai đi và vài thông tin không thấy trên bàn cờ, chẳng hạn còn được nhập thành hay không); một khung hình video duy nhất của quả bóng đang bay thì không (thiếu thông tin vận tốc), nhưng một chồng vài khung hình gần nhất thì có. Khi agent không nhìn thấy toàn bộ trạng thái, bài toán trở thành một MDP *quan sát được một phần* (partially observable), và cách xử lý thông thường là coi lịch sử các quan sát là trạng thái. Với một [[Language Models|mô hình ngôn ngữ]], trạng thái là prompt cộng với mọi token đã sinh ra đến lúc đó. Trạng thái này đã chứa toàn bộ lịch sử, nên lịch sử không thể cho biết thêm điều gì, và tính Markov luôn đúng.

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
<figcaption>Hình 1. Một MDP hai trạng thái. Mỗi trạng thái có hai hành động (chấm cam); mỗi hành động có một phần thưởng và rẽ nhánh sang các trạng thái kế tiếp với xác suất ghi trên mũi tên. Ở lại B được +2 mỗi bước nhưng có 10% khả năng bị trượt về A; đi từ A sang B tốn 1 và thành công 80% số lần. Dòng trên cùng ghi giá trị V* tốt nhất có thể đạt được của A và của B, sẽ được tính ở phần sau của bài.</figcaption>
</figure>

Hình 1 là ví dụ cho phần lớn bài này. Các con số trong hình được đặt ra để phép tính ngắn gọn. Ở A, agent có thể *stay* (ở lại: phần thưởng 0, vẫn ở A) hoặc *go* (đi: trả 1, đến được B với xác suất 0.8). Ở B, agent có thể *stay* (được 2, nhưng trượt về A với xác suất 0.1) hoặc *go* về A (phần thưởng 0). Với hai trạng thái, bạn có thể đoán ra cách làm tốt nhất: sang B rồi ở lại đó. Với một triệu trạng thái thì không đoán được, nên ta cần một phương pháp để tính ra nó.

## Policy và return {#policies-and-returns}

Một **policy (chính sách)** $$\pi(a \mid s)$$ là quy tắc agent dùng để chọn hành động: $$\pi(a \mid s)$$ là xác suất nó chọn hành động $$a$$ khi đang ở trạng thái $$s$$. Policy **tất định** (deterministic) đặt xác suất 1 vào một hành động duy nhất, nên ở cùng một trạng thái nó luôn làm cùng một việc. Khi đó ta viết $$\pi(s)$$ cho hành động ấy.

Chạy một policy sinh ra một quỹ đạo (trajectory) $$s_0, a_0, r_1, s_1, a_1, r_2, \dots$$. **Return** (tổng phần thưởng chiết khấu) tính từ thời điểm $$t$$ là tổng các phần thưởng tương lai đã được chiết khấu:

$$
G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \dots = \sum_{k \ge 0} \gamma^k r_{t+k+1} .
$$

Chẳng hạn, với $$\gamma = 0.9$$, các phần thưởng −1, 2, 2 cho return $$-1 + 0.9 \cdot 2 + 0.81 \cdot 2 = 2.42$$.

Vì sao phải chiết khấu? Có ba lý do. Thứ nhất, tổng luôn hữu hạn. Giả sử không phần thưởng nào có độ lớn vượt quá một số $$R_{\max}$$. Chuỗi cấp số nhân $$1 + \gamma + \gamma^2 + \dots$$ bằng $$1/(1-\gamma)$$, nên

$$
\lvert G_t \rvert \le \sum_{k \ge 0} \gamma^k R_{\max} = \frac{R_{\max}}{1 - \gamma} .
$$

Thứ hai, $$1/(1-\gamma)$$ cho biết đại khái agent nhìn xa đến đâu, và được gọi là **tầm nhìn hiệu dụng (effective horizon)**. Với $$\gamma = 0.9$$, nó là 10 bước: phần thưởng cách 10 bước chỉ được tính $$0.9^{10} \approx 0.35$$ độ lớn của nó, còn cách 20 bước thì chỉ 0.12. Với $$\gamma = 0.99$$, nó là 100 bước. Thứ ba, phần thưởng đến sớm được ưu tiên hơn cùng phần thưởng đó đến muộn, điều này hợp lý khi tương lai xa còn bất định. Với những bài toán luôn kết thúc (một ván game, một câu trả lời chat), dùng $$\gamma = 1$$ cũng được, vì tổng chỉ có hữu hạn số hạng; RLHF thường chấm điểm cả câu trả lời mà không chiết khấu.

Return có một công thức truy hồi chỉ một dòng, và mọi phần sau đều dựa vào nó. Tách số hạng đầu tiên ra:

$$
G_t = r_{t+1} + \gamma \big( r_{t+2} + \gamma r_{t+3} + \dots \big) = r_{t+1} + \gamma G_{t+1} .
$$

## Hàm giá trị {#value-functions}

Return là ngẫu nhiên: nó phụ thuộc vào hành động mà policy lấy mẫu và vào nơi các bước chuyển dẫn tới. Vì vậy, một policy được đánh giá bằng return [[Expectation|kỳ vọng]] của nó, tức trung bình qua nhiều lần chạy. Ta viết $$\mathbb{E}_\pi$$ cho trung bình qua các lần chạy mà policy $$\pi$$ chọn hành động. Có hai phiên bản hữu ích:

$$
V^\pi(s) = \mathbb{E}_\pi \big[ G_t \mid s_t = s \big], \qquad Q^\pi(s, a) = \mathbb{E}_\pi \big[ G_t \mid s_t = s, a_t = a \big] .
$$

$$V^\pi(s)$$, **giá trị trạng thái (state value)**, là return trung bình khi agent bắt đầu ở $$s$$ và đi theo $$\pi$$. $$Q^\pi(s, a)$$, **giá trị hành động (action value)**, là return trung bình khi nó thực hiện $$a$$ trước rồi sau đó đi theo $$\pi$$. Đại lượng này tính được từ đại lượng kia:

$$
V^\pi(s) = \sum_a \pi(a \mid s)\, Q^\pi(s, a), \qquad Q^\pi(s, a) = R(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, V^\pi(s') .
$$

Đẳng thức thứ nhất nói: giá trị của một trạng thái là trung bình các giá trị hành động, có trọng số theo policy. Đẳng thức thứ hai nói: giá trị của một hành động là phần thưởng tức thời cộng với giá trị đã chiết khấu của nơi nó dẫn tới, lấy trung bình trên các nơi có thể tới. Biết $$Q$$ là đủ để chọn: ở mỗi trạng thái, chỉ cần so sánh con số của các hành động. Chọn bằng $$V$$ thì còn cần $$P$$, để tính xem mỗi hành động dẫn tới đâu. Vì thế [[Q-Learning]] học $$Q$$.

## Phương trình Bellman {#the-bellman-equation}

Giá trị của một trạng thái bằng phần thưởng tức thời cộng với giá trị đã chiết khấu của trạng thái bạn rơi vào.

Lấy trạng thái B của Hình 1 với hành động *stay* và $$\gamma = 0.9$$. Phần thưởng là 2. Sau đó agent lại ở B với xác suất 0.9 và ở A với xác suất 0.1. Giả sử có người cho ta biết rằng, với policy "go ở A, stay ở B", B đáng giá khoảng 17 và A khoảng 14. (Hai con số này sẽ được tính ở dưới.) Khi đó giá trị của B phải là

$$
2 + 0.9 \cdot (0.9 \cdot 17 + 0.1 \cdot 14) = 2 + 0.9 \cdot 16.7 = 17.03 ,
$$

khớp với con số 17 mà ta giả sử. Giá trị của mỗi trạng thái đều phải khớp như vậy với giá trị của các trạng thái mà nó dẫn tới. Yêu cầu đó chính là phương trình Bellman.

Dưới đây là chứng minh, mỗi dòng một bước. Bắt đầu từ định nghĩa và dùng công thức truy hồi của return:

$$
V^\pi(s) = \mathbb{E}_\pi \big[ r_{t+1} + \gamma G_{t+1} \mid s_t = s \big] .
$$

Giờ tách phép trung bình theo điều xảy ra tiếp theo: hành động $$a$$ nào được lấy từ $$\pi(\cdot \mid s)$$, và trạng thái kế tiếp $$s'$$ nào được lấy từ $$P(\cdot \mid s, a)$$. Lấy trung bình trong từng trường hợp, rồi nhân mỗi trường hợp với xác suất của nó và cộng lại (luật kỳ vọng toàn phần). Với một hành động cho trước, trung bình của $$r_{t+1}$$ là $$R(s, a)$$:

$$
V^\pi(s) = \sum_a \pi(a \mid s) \Big[ R(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, \mathbb{E}_\pi \big[ G_{t+1} \mid s_t = s, a_t = a, s_{t+1} = s' \big] \Big] .
$$

Theo tính Markov, một khi đã biết $$s_{t+1} = s'$$ thì $$s$$ và $$a$$ trước đó không cho thêm thông tin gì về phần thưởng tương lai, nên kỳ vọng bên trong là return trung bình tính từ $$s'$$ trở đi, tức $$V^\pi(s')$$:

$$
V^\pi(s) = \sum_a \pi(a \mid s) \Big[ R(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, V^\pi(s') \Big] .
$$

Đây là **phương trình kỳ vọng Bellman (Bellman expectation equation)**. Mỗi trạng thái cho một phương trình tuyến tính. Với $$n$$ trạng thái ($$n = \lvert \mathcal{S} \rvert$$, số phần tử của tập trạng thái), ta có $$n$$ phương trình cho $$n$$ giá trị chưa biết, và giải được chúng. Mục tiếp theo làm việc này bằng tay cho hai trạng thái.

Với nhiều trạng thái, viết bằng ma trận thì gọn hơn. Ta gom:

- các giá trị vào một vector $$V^\pi \in \mathbb{R}^n$$;
- các phần thưởng đã lấy trung bình theo policy vào một vector $$R^\pi$$;
- các xác suất chuyển đã lấy trung bình theo policy vào một ma trận $$P^\pi$$, với $$P^\pi_{ss'} = \sum_a \pi(a \mid s) P(s' \mid s, a)$$. Hàng $$s$$ chứa xác suất chuyển từ $$s$$ sang từng trạng thái $$s'$$.

Với policy "go ở A, stay ở B" của Hình 1, xếp theo thứ tự A, B, chúng là

$$
R^\pi = \begin{bmatrix} -1 \\ 2 \end{bmatrix}, \qquad P^\pi = \begin{bmatrix} 0.2 & 0.8 \\ 0.1 & 0.9 \end{bmatrix} .
$$

Cả $$n$$ phương trình gộp thành một, và ta giải nó để tìm $$V^\pi$$ ($$I$$ là ma trận đơn vị):

$$
V^\pi = R^\pi + \gamma P^\pi V^\pi \quad\Longrightarrow\quad (I - \gamma P^\pi)\, V^\pi = R^\pi \quad\Longrightarrow\quad V^\pi = (I - \gamma P^\pi)^{-1} R^\pi .
$$

Ma trận nghịch đảo luôn tồn tại. Mỗi hàng của $$P^\pi$$ chứa các xác suất có tổng bằng 1, nên nhân với $$P^\pi$$ là thay mỗi thành phần của một vector bằng một trung bình của các thành phần. Trung bình không bao giờ có độ lớn vượt quá thành phần lớn nhất, nên $$P^\pi$$ không thể kéo dài vector nào quá 1 lần. Vì vậy mọi trị riêng của $$\gamma P^\pi$$ có độ lớn không quá $$\gamma < 1$$ ([[Eigenvalues and Eigenvectors]]). Các trị riêng của $$I - \gamma P^\pi$$ bằng 1 trừ đi những số này, nên không trị riêng nào bằng 0, và ma trận không có trị riêng bằng 0 thì nghịch đảo được.

### Đánh giá một policy trên MDP hai trạng thái {#evaluating-a-policy-on-the-two-state-mdp}

Xét policy "go ở A, stay ở B" với $$\gamma = 0.9$$. Viết $$V_A$$ và $$V_B$$ cho giá trị của hai trạng thái, và lấy phần thưởng cùng xác suất từ Hình 1, các phương trình Bellman là:

$$
V_A = -1 + 0.9\,(0.2\, V_A + 0.8\, V_B), \qquad V_B = 2 + 0.9\,(0.1\, V_A + 0.9\, V_B) .
$$

Nhân ra rồi chuyển các ẩn sang vế trái. Chẳng hạn, $$V_A - 0.9 \cdot 0.2\, V_A = 0.82\, V_A$$ và $$V_B - 0.9 \cdot 0.9\, V_B = 0.19\, V_B$$:

$$
0.82\, V_A - 0.72\, V_B = -1, \qquad -0.09\, V_A + 0.19\, V_B = 2 .
$$

Từ phương trình thứ hai, $$V_A = (0.19\, V_B - 2)/0.09$$. Thế vào phương trình thứ nhất rồi nhân tất cả với 0.09. Các số hạng là $$0.82 \cdot 0.19 = 0.1558$$, $$0.82 \cdot 2 = 1.64$$ và $$0.72 \cdot 0.09 = 0.0648$$, cho ra $$0.1558\, V_B - 1.64 - 0.0648\, V_B = -0.09$$, nên $$0.091\, V_B = 1.55$$ và

$$
V_B = 17.033, \qquad V_A = \frac{0.19 \cdot 17.033 - 2}{0.09} = 13.736 .
$$

Kết quả này có hợp lý không? Một agent được 2 mỗi bước ở B mãi mãi sẽ gom được $$2/(1 - 0.9) = 20$$. Việc trượt về A, nơi nó phải trả giá để quay lại, kéo con số này xuống còn 17.

Hãy so với policy lười "stay ở mọi nơi". Ở A nó không được gì và không bao giờ rời đi, nên $$V_A = 0$$. Ở B, phương trình là $$V_B = 2 + 0.9\,(0.9\, V_B + 0.1 \cdot 0)$$, cho ra $$V_B = 2/(1 - 0.9 \cdot 0.9) = 10.53$$. Cả hai giá trị đều thấp hơn lúc trước: policy này không bao giờ chịu bỏ chi phí để rời A, còn ở B thì sớm muộn cũng trượt về A và kẹt luôn ở đó.

## Giá trị tối ưu và phương trình tối ưu Bellman {#optimal-values-and-the-bellman-optimality-equation}

Policy $$\pi$$ tốt ít nhất bằng một policy khác $$\pi'$$ nếu $$V^\pi(s) \ge V^{\pi'}(s)$$ ở *mọi* trạng thái. Một MDP có hữu hạn trạng thái và hành động luôn có một policy tối ưu $$\pi^*$$ tốt nhất ở mọi trạng thái cùng lúc. Ít nhất một policy tối ưu là tất định, vì trộn hành động tốt nhất với các hành động kém hơn chỉ có thể làm trung bình giảm đi. Các giá trị của nó được ký hiệu là $$V^*$$ và $$Q^*$$.

Agent tối ưu chọn hành động tốt nhất thay vì lấy trung bình theo một policy, nên phép lấy trung bình theo $$a$$ trong phương trình Bellman trở thành phép lấy max:

$$
V^*(s) = \max_a \Big[ R(s,a) + \gamma \sum_{s'} P(s' \mid s, a)\, V^*(s') \Big], \qquad Q^*(s, a) = R(s, a) + \gamma \sum_{s'} P(s' \mid s, a) \max_{a'} Q^*(s', a') .
$$

Khi đã biết $$Q^*$$, hành động tối ưu nghĩa là chọn hành động có giá trị lớn nhất: $$\pi^*(s) = \arg\max_a Q^*(s, a)$$, trong đó $$\arg\max_a$$ nghĩa là "hành động $$a$$ cho giá trị lớn nhất". Vì vậy nhiều phương pháp RL tìm cách ước lượng $$Q^*$$. Do có phép max, các phương trình không còn tuyến tính, nên không giải bằng ma trận nghịch đảo được. Thay vào đó, ta bắt đầu từ một phỏng đoán và cải thiện nó từng bước.

## Value iteration {#value-iteration}

**Value iteration** (lặp giá trị) biến phương trình tối ưu thành một phép cập nhật. Bắt đầu từ các giá trị $$V_0$$ bất kỳ (chẳng hạn toàn số 0). Sau đó tính giá trị mới cho mọi trạng thái từ các giá trị cũ, rồi lặp lại. Mỗi lần đi qua mọi trạng thái như vậy gọi là một **lượt quét** (sweep), và $$V_k$$ là các giá trị sau $$k$$ lượt quét:

$$
V_{k+1}(s) = \max_a \Big[ R(s,a) + \gamma \sum_{s'} P(s' \mid s, a)\, V_k(s') \Big] .
$$

Ta viết gọn là $$V_{k+1} = \mathcal{T} V_k$$. Ở đây $$\mathcal{T}$$, **toán tử tối ưu Bellman (Bellman optimality operator)**, nghĩa là "làm một lượt quét". Sau $$k$$ lượt quét, $$V_k(s)$$ là return kỳ vọng tốt nhất có thể đạt được trong $$k$$ bước (cộng thêm $$V_0$$ đã chiết khấu ở cuối). Vì vậy, thông tin về phần thưởng lan dần ra từ nơi nó xuất hiện, mỗi lượt quét thêm một bước.

### Ba lượt quét trên gridworld 2×2 {#three-sweeps-on-a-22-gridworld}

Bốn ô: A (trên trái), B (trên phải), C (dưới trái) và đích G (dưới phải). Các hành động là lên, xuống, trái, phải. Một bước di chuyển thành công với xác suất 0.8; nếu không, agent đứng yên tại chỗ (sàn trơn). Đi vào G được +1 và kết thúc episode (một lần chạy từ đầu đến cuối). Sau đó không còn gì để nhận, nên $$V(G) = 0$$; mọi phần thưởng khác bằng 0; $$\gamma = 0.9$$.

B và C đều cách G một bước, nên chúng có cùng giá trị, và nước đi tốt nhất của chúng là vào G. Với xác suất 0.8, nước đi đó được 1 và episode kết thúc; với xác suất 0.2, agent vẫn ở B, đáng giá $$0.9\, V(B)$$. Nước đi tốt nhất của A là về phía B (hoặc C), đưa agent tới B với xác suất 0.8 và để nó ở lại A với xác suất 0.2. Hai phép cập nhật là:

$$
V_{k+1}(B) = 0.8 \cdot 1 + 0.2 \cdot 0.9\, V_k(B), \qquad V_{k+1}(A) = 0.8 \cdot 0.9\, V_k(B) + 0.2 \cdot 0.9\, V_k(A) .
$$

Bảng dưới liệt kê các giá trị sau mỗi lượt quét, bắt đầu từ toàn số 0. Mỗi lượt quét chỉ dùng các giá trị ở hàng ngay trên. Các hệ số 0.18 và 0.72 là $$0.2 \cdot 0.9$$ và $$0.8 \cdot 0.9$$.

| lượt quét | V(A) | V(B) = V(C) | cách tính |
|---|---|---|---|
| 0 | 0 | 0 | khởi đầu |
| 1 | 0 | 0.800 | B: 0.8 · 1 + 0.18 · 0; A chỉ thấy toàn số 0 |
| 2 | 0.576 | 0.944 | B: 0.8 + 0.18 · 0.8; A: 0.72 · 0.8 + 0.18 · 0 |
| 3 | 0.783 | 0.970 | B: 0.8 + 0.18 · 0.944; A: 0.72 · 0.944 + 0.18 · 0.576 |
| ∞ | 0.857 | 0.976 | điểm bất động: B = 0.8/0.82, A = 0.72 B / 0.82 |

Hàng cuối chứa các giá trị không còn thay đổi nữa. Với B, $$V = 0.8 + 0.18\, V$$ cho $$0.82\, V = 0.8$$; với A, $$V = 0.72\, V(B) + 0.18\, V$$ cho $$0.82\, V = 0.72\, V(B)$$.

Sau lượt quét 1, chỉ những ô kề đích có giá trị khác 0; sau lượt quét 2, A cũng có. Các lượt quét sau làm con số thay đổi ngày càng ít. Sai số của B giảm theo hệ số 0.18 sau mỗi lượt quét: 0.976, 0.176, 0.032, 0.006. Từ lượt quét 2 trở đi, chọn ở mỗi ô hành động có giá trị lớn nhất đã cho ra policy tối ưu, dù các giá trị vẫn còn thay đổi. Policy iteration, giải thích ở dưới, tận dụng điều này.

## Vì sao value iteration hội tụ {#why-value-iteration-converges}

Value iteration bắt đầu từ những giá trị hoàn toàn tự đặt ra, chẳng hạn toàn số 0. Vì sao lặp lại phép cập nhật lại sửa được chúng?

Giả sử mọi giá trị ban đầu sai nhiều nhất là 10, và $$\gamma = 0.9$$. Một lượt quét tính mỗi giá trị mới từ hai phần:

1. phần thưởng, vốn được biết chính xác và không thêm sai số nào;
2. $$\gamma$$ nhân với trung bình của các giá trị cũ. Trung bình của các sai số không bao giờ lớn hơn sai số lớn nhất, nên nó sai nhiều nhất là 10, và nhân với 0.9 thì còn nhiều nhất là 9.

Việc chọn hành động tốt nhất không làm điều này tệ hơn: nếu giá trị của mọi hành động đều sai không quá 9 thì giá trị lớn nhất trong số đó cũng sai không quá 9. Vậy sau một lượt quét mọi giá trị sai nhiều nhất là 9, sau hai lượt nhiều nhất là 8.1, và cứ thế tiến về 0.

Để viết điều này thành công thức, ta đo khoảng cách giữa hai vector giá trị bằng chênh lệch lớn nhất ở một trạng thái nào đó. Chuẩn max $$\lVert V \rVert_\infty = \max_s \lvert V(s) \rvert$$ là độ lớn của thành phần lớn nhất trong một vector, nên khoảng cách này là $$\lVert V - U \rVert_\infty$$. Giữa $$(0, 0)$$ và $$(13.74, 17.03)$$, nó bằng 17.03. Với hai vector giá trị bất kỳ $$V$$ và $$U$$:

$$
\lVert \mathcal{T} V - \mathcal{T} U \rVert_\infty \le \gamma\, \lVert V - U \rVert_\infty .
$$

Một phép cập nhật thu nhỏ mọi khoảng cách theo một hệ số cố định nhỏ hơn 1 được gọi là **ánh xạ co (contraction)**.

<details class="nb-more" markdown="1">
<summary markdown="span">Chứng minh: vì sao một lượt quét thu hẹp khoảng cách</summary>

Xét một trạng thái $$s$$. Đặt $$f(a) = R(s,a) + \gamma \sum_{s'} P(s' \mid s,a) V(s')$$ và $$g(a)$$ là biểu thức tương tự với $$U$$. Đó là giá trị của hành động $$a$$ tính từ $$V$$ và từ $$U$$. Nếu giá trị của mỗi hành động thay đổi một lượng nào đó, giá trị max không thể thay đổi nhiều hơn lượng lớn nhất trong số này: $$\lvert \max_a f(a) - \max_a g(a) \rvert \le \max_a \lvert f(a) - g(a) \rvert$$. Trong $$f - g$$, các phần thưởng triệt tiêu nhau:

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

Điểm bất động của $$\mathcal{T}$$ là một vector giá trị mà một lượt quét không làm thay đổi. Các giá trị thật $$V^*$$ là một điểm như vậy, vì chúng thỏa phương trình tối ưu. Định lý điểm bất động Banach nói rằng một ánh xạ co có đúng một điểm bất động, và lặp lại phép cập nhật từ bất kỳ điểm xuất phát nào cũng tiến ngày càng gần tới điểm đó. Vậy value iteration luôn hội tụ về $$V^*$$.

Tốc độ được suy ra như trong ví dụ. Áp dụng bất đẳng thức $$k$$ lần với $$U = V^*$$ (khi đó $$\mathcal{T}U = U$$):

$$
\lVert V_k - V^* \rVert_\infty \le \gamma^k \lVert V_0 - V^* \rVert_\infty .
$$

Để chắc chắn sai số đã giảm còn 1% mức ban đầu, ta cần $$\gamma^k \le 0.01$$. Với $$\gamma = 0.9$$, điều này nghĩa là $$k \ge \ln 0.01 / \ln 0.9 = 43.7$$, tức 44 lượt quét; với $$\gamma = 0.99$$, nghĩa là $$k \ge 458.2$$, tức 459 lượt quét. $$\gamma$$ càng gần 1 thì agent nhìn càng xa và càng cần nhiều lượt quét. Lập luận này vẫn đúng khi bỏ phép max. Lặp phương trình *kỳ vọng* Bellman như một phép cập nhật, tức lấy trung bình theo các hành động của policy, sẽ hội tụ về $$V^\pi$$; đây là cách đánh giá policy khi $$n$$ quá lớn để tính ma trận nghịch đảo.

Hình 2 chạy value iteration đến cùng, trên một gridworld đủ lớn để thấy các giá trị lan ra, và trên MDP hai trạng thái của Hình 1.

<figure class="nb-fig">
<img src="/assets/img/notebook/markov-decision-processes-value-iteration.png" alt="Ba panel. a: một gridworld 5 x 7 có tường, một đích +1 và một hố −1 ở mép phải, tô màu theo giá trị sau 4 lượt quét của value iteration; chỉ chín ô gần đích khác 0, với các mũi tên tham lam chỉ về phía đích. b: cùng lưới đó sau khi hội tụ, mọi ô được tô màu từ 0.30 đến 0.98, các mũi tên tạo thành đường đi tới đích tránh được hố; ô dưới cùng bên trái có giá trị 0.34. c: sai số chuẩn max theo số lượt quét trên thang log cho MDP hai trạng thái: hai đường thẳng cho gamma 0.9 và 0.99 nằm trên các cận co nét đứt tương ứng, có vòng tròn đánh dấu nơi sai số đạt 1 phần trăm ở lượt quét 44 và 458, và một đường gridworld màu xám giảm nhanh hơn nhiều." loading="lazy">
<figcaption>Hình 2. Value iteration từ đầu đến cuối. (a) Một gridworld có tường (xám đậm), một đích (+1) và một hố (−1). Sau 4 lượt quét, giá trị mới lan tới các ô cách đích trong vòng bốn bước; mũi tên chỉ hành động tham lam (greedy), tức hành động có giá trị lớn nhất. (b) Các giá trị cuối cùng và policy tối ưu, vốn đi vòng tránh hố. (c) Sai số trên MDP hai trạng thái của Hình 1 giảm theo hệ số γ sau mỗi lượt quét (nét đứt: cận trên); gridworld (xám) nhanh hơn vì các episode của nó có kết thúc. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Hình vẽ riêng cho notebook này (tính toán).</span></figcaption>
</figure>

## Policy iteration {#policy-iteration}

Value iteration làm hai việc trong mỗi lượt quét: cập nhật các giá trị và chọn hành động tốt nhất. **Policy iteration** (lặp policy) làm lần lượt từng việc:

1. **Đánh giá**: tính chính xác $$V^\pi$$ (giải hệ phương trình tuyến tính, hoặc lặp phép cập nhật kỳ vọng Bellman).
2. **Cải thiện**: ở mọi trạng thái, chuyển sang hành động có giá trị lớn nhất theo nó, $$\pi'(s) = \arg\max_a Q^\pi(s, a)$$ với $$Q^\pi(s,a) = R(s,a) + \gamma \sum_{s'} P(s' \mid s,a) V^\pi(s')$$.
3. Lặp lại cho đến khi policy không còn thay đổi.

Vì sao bước cải thiện không bao giờ làm tệ đi? Hành động mới $$\pi'(s)$$ được chọn là hành động tốt nhất, nên $$Q^\pi(s, \pi'(s)) \ge Q^\pi(s, \pi(s)) = V^\pi(s)$$ ở mọi trạng thái: đi theo $$\pi'$$ một bước rồi sau đó theo $$\pi$$ tốt ít nhất bằng đi theo $$\pi$$ từ đầu. Áp dụng lập luận này cho mọi bước tiếp theo (đó là **định lý cải thiện policy**, policy improvement theorem) ta được $$V^{\pi'} \ge V^\pi$$ ở mọi nơi. Nếu không có gì thay đổi, $$V^\pi$$ thỏa phương trình tối ưu, nên $$\pi$$ là tối ưu. Vòng lặp luôn dừng. Chỉ có $$\lvert \mathcal{A} \rvert^{\lvert \mathcal{S} \rvert}$$ policy tất định, ở Hình 1 là $$2^2 = 4$$, và không policy nào quay lại, vì mỗi policy mới tốt hơn policy trước ở ít nhất một trạng thái và không kém hơn ở trạng thái nào.

Trên MDP hai trạng thái, bắt đầu từ policy lười "stay, stay". Các giá trị của nó, đã tính ở trên, là $$V = (0, 10.53)$$ cho A và B:

- Ở A: $$Q(A, \text{go}) = -1 + 0.9\,(0.2 \cdot 0 + 0.8 \cdot 10.53) = 6.58 > Q(A, \text{stay}) = 0$$, nên chuyển sang *go*.
- Ở B: $$Q(B, \text{stay}) = 2 + 0.9\,(0.9 \cdot 10.53) = 10.53 > Q(B, \text{go}) = 0$$, nên giữ *stay*.

Đánh giá policy "go, stay" cho $$V = (13.74, 17.03)$$, như đã tính ở trên. Cải thiện thêm lần nữa: $$Q(A, \text{stay}) = 0.9 \cdot 13.736 = 12.36 < 13.74$$ và $$Q(B, \text{go}) = 12.36 < 17.03$$, nên không có gì thay đổi, và "go ở A, stay ở B" là tối ưu chỉ sau hai vòng. Value iteration bắt đầu từ 0 cho $$(0, 2)$$ sau một lượt quét. Lượt thứ hai cho $$-1 + 0.9 \cdot 0.8 \cdot 2 = 0.44$$ ở A và $$2 + 0.9 \cdot 0.9 \cdot 2 = 3.62$$ ở B, còn lượt thứ ba cho $$(1.69, 4.97)$$. Kết quả đó vẫn còn xa $$(13.74, 17.03)$$, vì với $$\gamma = 0.9$$ sai số ở đây chỉ giảm khoảng 10% sau mỗi lượt quét.

## Khi không biết mô hình {#when-the-model-is-unknown}

Value iteration và policy iteration là **lập kế hoạch (planning)**: chúng cần $$P$$ và $$R$$ được viết ra tường minh, và phải quét qua mọi trạng thái. Trong nhiều bài toán, cả hai điều đó đều không thể. Không ai viết ra được xác suất chuyển trạng thái của một trò chơi điện tử Atari hay của một cuộc trò chuyện với con người, và cờ vây có quá nhiều trạng thái để đi qua hết.

Reinforcement learning giữ lại các phương trình Bellman nhưng thay các tổng theo $$s'$$ bằng **mẫu** lấy từ kinh nghiệm, và thay bảng chứa một giá trị cho mỗi trạng thái bằng một hàm tính giá trị từ trạng thái, chẳng hạn một mạng nơ-ron ([[Neural Networks]]). Từ đó có hai họ phương pháp:

- **Dựa trên giá trị (value-based)**: ước lượng $$Q^*$$ từ các bước chuyển được lấy mẫu rồi hành động tham lam. [[Q-Learning]] biến phương trình tối ưu Bellman thành một phép cập nhật mỗi lần dùng một bước chuyển ngẫu nhiên; DQN (deep Q-network) là phiên bản dùng mạng nơ-ron.
- **Dựa trên policy (policy-based)**: viết chính policy thành một hàm $$\pi_\theta$$ với các con số điều chỉnh được $$\theta$$, chẳng hạn trọng số của một mạng nơ-ron. Sau đó thay đổi $$\theta$$ theo hướng làm tăng return kỳ vọng $$V^{\pi_\theta}$$, ước lượng từ các lần chạy lấy mẫu. Các phương pháp trong bài [[Policy Gradients]], tên là REINFORCE, actor–critic và PPO, làm như vậy. [[RLHF and DPO|RLHF]] dùng chúng để fine-tune mô hình ngôn ngữ. Ở đó, trạng thái là đoạn văn bản đã có, hành động là token tiếp theo, bước chuyển là tất định (nối thêm token đó), và phần thưởng đến ở cuối câu trả lời.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một trạng thái chỉ có một hành động, cho phần thưởng 3 và luôn quay về chính trạng thái đó. Với $$\gamma = 0.8$$, giá trị của nó là bao nhiêu?</summary>

Phương trình Bellman là $$V = 3 + 0.8\, V$$, nên $$0.2\, V = 3$$ và $$V = 15$$. Tính bằng tổng cấp số nhân $$3/(1 - 0.8)$$ cũng ra cùng kết quả.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một agent chơi một trò chơi bóng và chỉ quan sát được khung hình hiện tại. Vì sao quan sát này có thể không phải là một trạng thái Markov, và cách khắc phục thường dùng là gì?</summary>

Một khung hình cho biết quả bóng ở đâu nhưng không cho biết nó đang đi về đâu: thiếu vận tốc, nên quá khứ vẫn còn mang thông tin về tương lai. Dùng vài khung hình gần nhất cùng nhau làm trạng thái sẽ cho thấy quả bóng đã di chuyển thế nào, nên tính được vận tốc và trạng thái lại có tính Markov. Nói chung, có thể lấy lịch sử các quan sát làm trạng thái.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với $$\gamma = 0.95$$ và phần thưởng bị chặn $$\lvert r \rvert \le 1$$, tầm nhìn hiệu dụng là bao nhiêu, và return lớn nhất có thể là bao nhiêu?</summary>

Tầm nhìn hiệu dụng là $$1/(1 - \gamma) = 20$$ bước, và chuỗi cấp số nhân chặn return bởi $$\lvert G_t \rvert \le 1/(1 - 0.95) = 20$$ (xem [Policy và return](#policies-and-returns)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Có phải chạy value iteration cho đến khi các giá trị hội tụ thì policy tham lam mới tối ưu không?</summary>

Không. Policy tham lam thường đã tối ưu từ rất lâu trước khi các giá trị ổn định: trong gridworld 2×2, hành động có giá trị lớn nhất đã đúng từ lượt quét 2 trở đi, trong khi các giá trị vẫn còn thay đổi. Policy iteration tận dụng điều này và dừng khi policy không còn thay đổi.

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

(c) Sai số theo chuẩn max trên MDP hai trạng thái của Hình 1. Nó nằm đúng trên cận co γᵏ‖V₀ − V\*‖∞ (nét đứt) và giảm còn 1% giá trị ban đầu sau 44 lượt quét với γ = 0.9 và 458 lượt với γ = 0.99. (Mức được đảm bảo tính trong bài là 459; sai số thực tế thấp hơn cận một chút.) Gridworld (xám) đạt mức đó chỉ sau 16 lượt quét vì các episode của nó có kết thúc: cận trên là trường hợp xấu nhất, ứng với những bài toán kéo dài mãi mãi.

</div>
