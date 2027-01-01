---
title: Policy Gradients
updated: 2027-01-01
order: 3
tags: [reinforcement-learning, optimization]
---

> **Vì sao quan trọng?** Thay vì học các giá trị rồi hành động tham lam, các phương pháp policy gradient điều chỉnh trực tiếp một policy có tham số bằng [[Gradient Descent|gradient ascent]] trên return kỳ vọng. Chúng xử lý được không gian hành động liên tục hoặc cực lớn, và policy gradient kiểu PPO chính là cách các mô hình ngôn ngữ được fine-tune bằng phản hồi của con người (RLHF).

**Cần biết trước:** [[Markov Decision Processes]] · [[Q-Learning]] · [[Partial Derivatives and Gradients]] · [[Expectation and Variance]]<br>**Đọc tiếp:** [[RLHF and DPO]] · [[Reasoning and Chain-of-Thought]]
{: .nb-path}

## Vì sao tối ưu trực tiếp policy {#why-optimize-the-policy-directly}

[[Q-Learning]] học xem mỗi hành động tốt đến mức nào rồi hành động tham lam. Cách này ổn khi các hành động chỉ là một danh sách ngắn, nhưng gặp khó trong ba tình huống thường gặp. Nếu hành động là liên tục (mô-men xoắn ở từng khớp của một cánh tay robot), thì riêng việc "lấy max theo hành động" đã là một bài toán tối ưu ở mỗi bước. Nếu ta muốn một policy *ngẫu nhiên* (để đối thủ trong game không đoán được, hoặc để lấy mẫu các câu trả lời đa dạng từ một mô hình ngôn ngữ), thì policy tham lam không phải thứ ta cần. Và khi dùng hàm xấp xỉ, một thay đổi rất nhỏ trong các giá trị ước lượng cũng có thể làm argmax đổi chiều, nên hành vi nhảy lung tung ngay cả khi các giá trị gần như không đổi.

Các phương pháp policy gradient bỏ qua đường vòng đó. Viết policy dưới dạng một hàm khả vi $$\pi_\theta(a \mid s)$$, chẳng hạn một mạng có đầu ra [[Softmax]] là một phân phối trên các hành động, hoặc một mạng cho ra trung bình và phương sai của một phân phối [[Gaussian]] trên các mô-men xoắn. Sau đó thực hiện [[Gradient Descent|gradient ascent]] trên return kỳ vọng. Những bước nhỏ trong $$\theta$$ cho ra những thay đổi nhỏ trong hành vi.

Hãy lấy trường hợp nhỏ nhất: ba hành động cho phần thưởng 1, 2 và 4. Policy không biết các con số này. Mỗi lần nó thử một hành động rồi làm cho hành động đó dễ được chọn hơn, tỉ lệ với phần thưởng. Liệu cuối cùng nó có luôn chọn hành động cho phần thưởng 4 không?

<figure class="nb-fig">
<div class="nb-widget" data-widget="bandit" data-config='{}'></div>
<figcaption>Một policy học từ chính các lần thử của nó. Khung viền đánh dấu hành động vừa được thử. Bấm nút Thử, rồi điều chỉnh; bấm "chạy lại" để có vận may khác; và thử một bước η lớn hơn.</figcaption>
</figure>

Bạn thấy gì?

- Ở đây phần thưởng nào cũng dương, nên hành động nào được thử cũng trở nên dễ được chọn hơn, kể cả hành động tệ nhất. Hành động tốt nhất thắng chỉ vì mỗi lần nó được đẩy lên mạnh hơn.
- Với η nhỏ, cách này gần như luôn thành công. Với η = 1, may rủi có thể quyết định: trong 82 trên 300 lần chạy mô phỏng, phần thưởng trung bình vẫn dưới 3 sau 80 lần thử, thường là vì một hành động được ưa thích từ sớm đã lấn át các hành động khác.
- Giờ hãy bật baseline, tức so mỗi phần thưởng với mức trung bình hiện tại. Phần thưởng thấp hơn trung bình lúc này làm hành động của nó khó được chọn hơn. Cũng trong 300 lần chạy đó, không lần nào bị kẹt.

## Hàm mục tiêu {#the-objective}

Một **quỹ đạo (trajectory)** $$\tau = (s_0, a_0, r_1, s_1, a_1, r_2, \dots, s_T)$$ là một episode. Tổng phần thưởng của nó là $$R(\tau) = \sum_{t=0}^{T-1} \gamma^t r_{t+1}$$. Hàm mục tiêu là tổng phần thưởng kỳ vọng khi hành động theo $$\pi_\theta$$:

$$
J(\theta) = \mathbb{E}_{\tau \sim p_\theta} \big[ R(\tau) \big] = \sum_\tau p_\theta(\tau)\, R(\tau) .
$$

Theo ký hiệu của bài [[Markov Decision Processes]], $$J(\theta)$$ chính là giá trị $$V^{\pi_\theta}(s_0)$$ của trạng thái xuất phát, lấy trung bình trên các trạng thái xuất phát nếu trạng thái này không cố định. Phân phối của quỹ đạo kết hợp policy với động lực học (dynamics) của môi trường:

$$
p_\theta(\tau) = p(s_0) \prod_{t=0}^{T-1} \pi_\theta(a_t \mid s_t)\, P(s_{t+1} \mid s_t, a_t) .
$$

Vấn đề là: $$\theta$$ nằm ngay bên trong phân phối mà ta đang lấy trung bình, còn $$P$$ thì không biết, nên ta không thể lấy đạo hàm trực tiếp của tổng. Ta cần một gradient có thể ước lượng chỉ từ các episode được lấy mẫu.

## Mẹo đạo hàm log {#the-log-derivative-trick}

Ý tưởng chính là điều ta thấy trong hình ở trên: chạy policy, xem một episode được bao nhiêu phần thưởng, rồi đẩy xác suất của các hành động đã chọn lên, tỉ lệ với phần thưởng đó. Phần suy ra công thức cho thấy, xét trung bình, đây đúng là gradient ta cần:

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim p_\theta} \Big[ \Big( \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t) \Big)\, R(\tau) \Big] .
$$

Mỗi $$\nabla_\theta \log \pi_\theta(a_t \mid s_t)$$ là hướng làm cho hành động $$a_t$$ dễ được chọn hơn, còn $$R(\tau)$$ cho biết phải đẩy mạnh đến đâu.

**Vì sao lại có log?** Theo quy tắc dây chuyền, $$\nabla_\theta \log \pi_\theta = \nabla_\theta \pi_\theta / \pi_\theta$$: mức thay đổi của xác suất, chia cho chính xác suất đó. Phép chia bù lại cho việc mỗi hành động được thử thường xuyên đến đâu. Một hành động có xác suất 0.5 được thử nhiều gấp năm lần một hành động có xác suất 0.1. Nếu không chia, nó sẽ được đẩy nhiều gấp năm lần, chỉ vì nó vốn đã hay được chọn. Chia cho 0.5 và cho 0.1 triệt tiêu đúng lợi thế này.

<details class="nb-more" markdown="1">
<summary markdown="span">Suy ra công thức, từng bước một</summary>

Với mọi hàm dương, quy tắc chuỗi cho logarit cho ta $$\nabla_\theta \log p_\theta = \nabla_\theta p_\theta / p_\theta$$, tức là

$$
\nabla_\theta p_\theta(\tau) = p_\theta(\tau)\, \nabla_\theta \log p_\theta(\tau) .
$$

Dùng nó để đưa gradient vào bên trong kỳ vọng, mỗi dòng một bước:

$$
\nabla_\theta J(\theta) = \nabla_\theta \sum_\tau p_\theta(\tau)\, R(\tau)
$$

$$
= \sum_\tau \nabla_\theta p_\theta(\tau)\, R(\tau) \qquad (R \text{ does not depend on } \theta)
$$

$$
= \sum_\tau p_\theta(\tau)\, \nabla_\theta \log p_\theta(\tau)\, R(\tau)
$$

$$
= \mathbb{E}_{\tau \sim p_\theta} \big[ \nabla_\theta \log p_\theta(\tau)\, R(\tau) \big] .
$$

Một kỳ vọng theo $$p_\theta$$ có thể ước lượng bằng cách lấy mẫu các episode với policy hiện tại. Phần còn lại là $$\nabla_\theta \log p_\theta(\tau)$$. Phép log biến tích thành tổng, và chỉ các số hạng của policy là phụ thuộc vào $$\theta$$:

$$
\nabla_\theta \log p_\theta(\tau) = \nabla_\theta \Big[ \log p(s_0) + \sum_t \log \pi_\theta(a_t \mid s_t) + \sum_t \log P(s_{t+1} \mid s_t, a_t) \Big] = \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t) .
$$

</details>

Động lực học chưa biết đã biến mất. Ta không bao giờ cần $$P$$, chỉ cần chạy được policy trong môi trường và lấy đạo hàm được log-xác suất của nó. Cũng để ý rằng phần thưởng không bao giờ bị lấy đạo hàm: nó có thể là một điểm số không khả vi, chẳng hạn "các unit test đã chạy qua".

## REINFORCE và reward-to-go {#reinforce-and-reward-to-go}

Công thức ở trên ghi công cho mọi hành động trong episode bằng tổng phần thưởng của cả episode. Như vậy là nhiều hơn mức chúng đáng được hưởng.

Lấy một episode ba bước với các phần thưởng 5, 0 và 1, không chiết khấu. Tổng là 6, nên cả ba hành động đều được đẩy lên với trọng số 6. Nhưng hành động thứ ba diễn ra sau khi phần thưởng 5 đã được trả, nên nó không thể góp phần kiếm ra số đó. Trọng số công bằng hơn cho mỗi hành động là tổng các phần thưởng kể từ bước của chính nó: 6, 1 và 1.

Tổng này là **reward-to-go** (phần thưởng còn lại từ bước đó), $$G_t = \sum_{k \ge t} \gamma^{k-t} r_{k+1}$$. Dùng nó thay cho $$R(\tau)$$, ta được

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \Big[ \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, G_t \Big] .
$$

Xét trung bình, gradient vẫn đúng: có thể chứng minh các số hạng bị bỏ đi, tức những phần thưởng có trước hành động, có kỳ vọng bằng 0 (bằng đúng lập luận dùng cho kết quả về baseline ở dưới). Chúng chỉ thêm nhiễu.

(Phiên bản có chiết khấu viết cẩn thận còn có thêm thừa số $$\gamma^t$$ trước mỗi số hạng, nhưng các cài đặt thực tế thường bỏ đi.) Đây là **định lý policy gradient (policy gradient theorem)** ở dạng lấy mẫu, và thuật toán đi kèm là **REINFORCE** (Williams, 1992):

1. Chạy policy hiện tại để thu một batch các episode.
2. Với mỗi bước, tính reward-to-go $$G_t$$.
3. Cập nhật $$\theta \leftarrow \theta + \eta \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, G_t$$, lấy trung bình trên các episode.
4. Bỏ các episode này đi (chúng được lấy mẫu từ policy cũ) rồi lặp lại.

Hãy so sánh phép cập nhật này với [[Maximum Likelihood Estimation|ước lượng hợp lý cực đại]]. Nếu có sẵn hành động của chuyên gia, behaviour cloning (học bắt chước) sẽ đi lên theo $$\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$, tức gradient của log-likelihood của các hành động chuyên gia. REINFORCE đi lên theo đúng đại lượng đó, nhưng cho các hành động *của chính agent*, **có trọng số theo việc mọi chuyện diễn ra tốt đến đâu sau đó**. Hành động nào dẫn tới return cao sẽ dễ được chọn hơn; hành động có trọng số âm thì khó được chọn hơn. Nói cách khác, đây là học có giám sát trên nhãn do chính mô hình tự sinh ra, với trọng số loss phụ thuộc vào phần thưởng.

## Tính tay: bandit ba tay {#a-three-armed-bandit-by-hand}

Ví dụ nhỏ nhất có một trạng thái và ba hành động với phần thưởng cố định $$r = (1, 2, 4)$$, mỗi episode chỉ gồm một bước. Policy là một softmax trên các logit $$\theta \in \mathbb{R}^3$$, $$\pi_\theta(a) = e^{\theta_a} / \sum_b e^{\theta_b}$$, bắt đầu từ $$\theta = 0$$, tức là $$\pi = (1/3, 1/3, 1/3)$$.

Trước hết là hàm score. Vì $$\log \pi_\theta(a) = \theta_a - \log \sum_b e^{\theta_b}$$, gradient của nó theo $$\theta$$ là

$$
\nabla_\theta \log \pi_\theta(a) = e_a - \pi_\theta ,
$$

trong đó $$e_a$$ là vector one-hot của hành động được chọn: tăng logit được chọn, giảm mọi logit theo tỉ lệ xác suất của chúng (đúng là gradient "dự đoán trừ giá trị thật" của [[Softmax|hồi quy softmax]], chỉ đổi dấu để đi lên).

**Cập nhật từ một mẫu** với bước $$\eta = 0.5$$ và $$\theta = 0$$. Nếu agent lấy mẫu được $$a_3$$ (phần thưởng 4), bước cập nhật là $$0.5 \cdot 4 \cdot (e_3 - \pi) = (-0.67, -0.67, +1.33)$$. Tốt. Nhưng nếu nó lấy mẫu được $$a_1$$ (phần thưởng 1), bước cập nhật là $$0.5 \cdot 1 \cdot (e_1 - \pi) = (+0.33, -0.17, -0.17)$$: hành động *tệ nhất* lại trở nên dễ được chọn hơn, chỉ vì phần thưởng của nó dương. Mọi thứ chỉ ổn khi xét trung bình, vì hành động tốt nhất nhận được những cú đẩy lớn nhất.

**Bước cập nhật kỳ vọng.** Lấy trung bình trên ba mẫu có thể có,

$$
\nabla_\theta J = \sum_a \pi(a)\, r_a\, (e_a - \pi) = \pi \odot (r - \bar r), \qquad \bar r = \sum_a \pi(a)\, r_a ,
$$

trong đó $$\odot$$ là phép nhân từng phần tử. Lúc đầu $$\bar r = 7/3 = 2.33$$ và gradient là $$\tfrac13 (1 - 2.33,\ 2 - 2.33,\ 4 - 2.33) = (-0.44, -0.11, +0.56)$$. Logit của một hành động tăng đúng khi phần thưởng của nó cao hơn mức trung bình hiện tại. Hình 1 đi theo đúng gradient chính xác này trong 30 bước.

<figure class="nb-fig">
<svg viewBox="0 0 560 270" width="560" role="img" aria-label="Đồ thị đường của xác suất ba hành động qua 30 bước cập nhật policy gradient; hành động có phần thưởng 4 tăng từ 0.33 lên 0.98">
<line class="grid" x1="60" y1="220" x2="470" y2="220"/>
<text class="ts" text-anchor="end" x="52" y="224">0.00</text>
<line class="grid" x1="60" y1="172.5" x2="470" y2="172.5"/>
<text class="ts" text-anchor="end" x="52" y="176.5">0.25</text>
<line class="grid" x1="60" y1="125" x2="470" y2="125"/>
<text class="ts" text-anchor="end" x="52" y="129">0.50</text>
<line class="grid" x1="60" y1="77.5" x2="470" y2="77.5"/>
<text class="ts" text-anchor="end" x="52" y="81.5">0.75</text>
<line class="grid" x1="60" y1="30" x2="470" y2="30"/>
<text class="ts" text-anchor="end" x="52" y="34">1.00</text>
<line class="ax" x1="60" y1="220" x2="470" y2="220"/>
<line class="ax" x1="60" y1="220" x2="60" y2="30"/>
<text class="ts tc" x="60" y="236">0</text>
<text class="ts tc" x="128.3" y="236">5</text>
<text class="ts tc" x="196.7" y="236">10</text>
<text class="ts tc" x="265" y="236">15</text>
<text class="ts tc" x="333.3" y="236">20</text>
<text class="ts tc" x="401.7" y="236">25</text>
<text class="ts tc" x="470" y="236">30</text>
<text class="ts tc" x="265" y="254">bước cập nhật policy gradient</text>
<text class="ts" x="2" y="129">π(a)</text>
<path class="c2 thick" d="M60,156.7 L73.7,170.4 L87.3,182.5 L101,192.4 L114.7,199.7 L128.3,204.6 L142,208 L155.7,210.2 L169.3,211.8 L183,213 L196.7,213.9 L210.3,214.6 L224,215.2 L237.7,215.7 L251.3,216 L265,216.4 L278.7,216.6 L292.3,216.9 L306,217.1 L319.7,217.3 L333.3,217.4 L347,217.6 L360.7,217.7 L374.3,217.8 L388,217.9 L401.7,218 L415.3,218.1 L429,218.2 L442.7,218.3 L456.3,218.3 L470,218.4"/>
<circle class="f2" cx="60" cy="156.7" r="3"/>
<circle class="f2" cx="87.3" cy="182.5" r="3"/>
<circle class="f2" cx="128.3" cy="204.6" r="3"/>
<path class="cm thick" d="M60,156.7 L73.7,161.4 L87.3,170.3 L101,180.8 L114.7,190 L128.3,196.9 L142,201.7 L155.7,205.1 L169.3,207.5 L183,209.3 L196.7,210.7 L210.3,211.8 L224,212.6 L237.7,213.3 L251.3,213.9 L265,214.4 L278.7,214.8 L292.3,215.2 L306,215.5 L319.7,215.8 L333.3,216.1 L347,216.3 L360.7,216.5 L374.3,216.7 L388,216.8 L401.7,217 L415.3,217.1 L429,217.2 L442.7,217.3 L456.3,217.4 L470,217.5"/>
<circle class="fm" cx="60" cy="156.7" r="3"/>
<circle class="fm" cx="87.3" cy="170.3" r="3"/>
<circle class="fm" cx="128.3" cy="196.9" r="3"/>
<path class="c1 thick" d="M60,156.7 L73.7,138.2 L87.3,117.2 L101,96.8 L114.7,80.3 L128.3,68.5 L142,60.3 L155.7,54.7 L169.3,50.7 L183,47.7 L196.7,45.4 L210.3,43.6 L224,42.2 L237.7,41 L251.3,40 L265,39.2 L278.7,38.5 L292.3,37.9 L306,37.4 L319.7,36.9 L333.3,36.5 L347,36.1 L360.7,35.8 L374.3,35.5 L388,35.3 L401.7,35 L415.3,34.8 L429,34.6 L442.7,34.4 L456.3,34.2 L470,34.1"/>
<circle class="f1" cx="60" cy="156.7" r="3"/>
<circle class="f1" cx="87.3" cy="117.2" r="3"/>
<circle class="f1" cx="128.3" cy="68.5" r="3"/>
<line class="c1 thick" x1="330" y1="86" x2="352" y2="86"/>
<text class="ts" x="358" y="90">a₃ (r = 4)</text>
<line class="cm thick" x1="330" y1="104" x2="352" y2="104"/>
<text class="ts" x="358" y="108">a₂ (r = 2)</text>
<line class="c2 thick" x1="330" y1="122" x2="352" y2="122"/>
<text class="ts" x="358" y="126">a₁ (r = 1)</text>
<text class="ts" x="142" y="158">return kỳ vọng 2.33 → 3.51 (k = 5) → 3.95 (k = 30)</text>
</svg>
<figcaption>Hình 1. Một policy softmax trên ba hành động có phần thưởng 1, 2 và 4, bắt đầu với xác suất bằng nhau và đi theo policy gradient chính xác với bước 0.5. Xác suất dồn dần về hành động tốt nhất. Hành động ở giữa mất xác suất ngay từ bước đầu dù phần thưởng của nó dương, vì nó thấp hơn return trung bình hiện tại là 2.33. Mỗi bước cập nhật là một bước nhỏ trong không gian logit, nên các đường cong trơn.</figcaption>
</figure>

## Baseline {#baselines}

Ví dụ bandit cho thấy điểm yếu cốt lõi của REINFORCE: gradient tính từ một mẫu có hướng rất nhiễu, và nhiễu tăng theo độ lớn của phần thưởng. Cách khắc phục: trừ đi một **baseline** (mức tham chiếu) $$b(s)$$ có thể phụ thuộc vào trạng thái nhưng không phụ thuộc vào hành động,

$$
\nabla_\theta J = \mathbb{E}\Big[ \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, \big( G_t - b(s_t) \big) \Big] .
$$

Trừ đi $$b$$ không làm thay đổi gradient xét trung bình. Xác suất của mọi hành động phải cộng lại bằng 1, nên đẩy tất cả các hành động cùng một lượng thì chẳng có gì dịch chuyển.

Viết bằng ký hiệu, số hạng thêm vào có trung bình bằng 0 ở mọi trạng thái:

$$
\mathbb{E}_{a \sim \pi_\theta}\big[ \nabla_\theta \log \pi_\theta(a \mid s)\, b(s) \big] = b(s) \sum_a \pi_\theta(a \mid s)\, \frac{\nabla_\theta \pi_\theta(a \mid s)}{\pi_\theta(a \mid s)} = b(s)\, \nabla_\theta \sum_a \pi_\theta(a \mid s) = b(s)\, \nabla_\theta 1 = 0 .
$$

Nhưng nó có thể thay đổi phương sai rất nhiều. Trong bài toán bandit tại $$\pi = (1/3, 1/3, 1/3)$$, ước lượng từ một mẫu $$(r_a - b)(e_a - \pi)$$ có tổng phương sai (cộng trên ba tọa độ) là 4.15 khi $$b = 0$$ và 0.52 khi $$b = \bar r = 2.33$$: nhiễu giảm tám lần mà không tốn gì. Với một baseline tồi như $$b = 10$$, phương sai tăng lên 39.7. Giờ đây, lấy mẫu được $$a_1$$ cho trọng số $$1 - 2.33 < 0$$ và đẩy $$a_1$$ xuống, đúng như mong muốn.

Một lựa chọn tốt là return kỳ vọng từ trạng thái đó, $$b(s) \approx V^\pi(s)$$, giúp trọng số có một ý nghĩa rõ ràng, như phần tiếp theo sẽ cho thấy. Với mô hình ngôn ngữ, một baseline rẻ hay dùng là phần thưởng trung bình của nhiều câu trả lời được lấy mẫu cho cùng một prompt.

Hình 2 thay gradient chính xác của Hình 1 bằng ước lượng một mẫu của REINFORCE và chạy nhiều lần với ba baseline khác nhau.

<figure class="nb-fig">
<img src="/assets/img/notebook/policy-gradients-reinforce-baselines.png" alt="Ba panel. a: phần thưởng kỳ vọng qua 60 bước cập nhật REINFORCE có lấy mẫu trên bandit ba tay; với baseline giá trị, đường trung bình bám theo đường gradient chính xác lên khoảng 3.97, không có baseline thì trung bình chỉ đạt 3.72 và 10 phần trăm lần chạy tệ nhất dừng ở 2.0, với baseline 10 thì trung bình là 2.75 và 10 phần trăm tệ nhất nằm ở 1.0. b: phương sai của gradient một mẫu theo baseline trên thang log, một thung lũng có cực tiểu 0.52 tại phần thưởng trung bình 2.33, 4.15 tại baseline 0 và 39.7 tại baseline 10. c: phần trăm lần chạy bị kẹt dưới phần thưởng kỳ vọng 3 sau 100 bước cập nhật theo bước từ 0.1 đến 4; không có baseline tăng từ dưới 1 lên 63 phần trăm, baseline 10 từ 23 lên 64 phần trăm, baseline giá trị luôn ở 0." loading="lazy">
<figcaption>Hình 2. Vẫn ba hành động đó, qua hàng trăm lần chạy mô phỏng. (a) Với baseline b = r̄ (phần thưởng trung bình), việc học vừa nhanh vừa an toàn; không có baseline, một số lần chạy bị khóa vào hành động sai; với một baseline tồi thì nhiều lần chạy bị như vậy. (b) Nhiễu của một mẫu nhỏ nhất ở gần phần thưởng trung bình. (c) Bước càng lớn, càng nhiều lần chạy bị kẹt, trừ khi dùng b = r̄. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Hình vẽ riêng cho notebook này (mô phỏng).</span></figcaption>
</figure>

## Advantage và actor–critic {#advantage-and-actorcritic}

Với $$b(s) = V^\pi(s)$$, trọng số $$G_t - V^\pi(s_t)$$ là một ước lượng không chệch của **advantage** (lợi thế)

$$
A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s) ,
$$

tức hành động $$a$$ tốt hơn hành vi trung bình của policy ở $$s$$ bao nhiêu. Advantage dương: làm $$a$$ dễ được chọn hơn; âm: khó được chọn hơn. Đây là cách phát biểu gọn gàng nhất về những gì một policy gradient làm.

Ta không biết $$V^\pi$$, nên ta học nó bằng một mạng thứ hai. Giờ có hai vai trò:

- **critic** $$V_\phi(s)$$ ước lượng một trạng thái tốt đến đâu. Nó được huấn luyện bằng hồi quy trên các return hoặc bằng [[Q-Learning|TD target]];
- **actor** chính là policy. Nó được cập nhật bằng các ước lượng advantage của critic.

Ước lượng advantage đơn giản nhất là TD error:

$$
\hat A_t = \delta_t = r_{t+1} + \gamma V_\phi(s_{t+1}) - V_\phi(s_t) ,
$$

Ví dụ, nếu critic cho $$V_\phi(s_t) = 5$$ và $$V_\phi(s_{t+1}) = 6$$, phần thưởng là 1 và $$\gamma = 0.9$$, thì $$\delta_t = 1 + 0.9 \cdot 6 - 5 = 1.4$$. Hành động này hóa ra tốt hơn critic dự kiến, nên hãy làm cho nó dễ được chọn hơn.

Ước lượng này chỉ cần một bước thay vì cả một episode. Nó có phương sai thấp nhưng bị chệch khi critic sai. Còn $$G_t - V_\phi(s_t)$$ đầy đủ thì không chệch nhưng nhiễu. Đây cũng chính là sự đánh đổi giữa TD và Monte Carlo trong [[Q-Learning]].

**Generalized advantage estimation** (GAE) chọn một điểm ở giữa hai cách này. Nó cộng thêm cả TD error của các bước tiếp theo, nhưng bước càng xa thì được tính càng ít:

$$
\hat A_t = \sum_{l \ge 0} (\gamma \lambda)^l\, \delta_{t+l} .
$$

Với $$\gamma = 0.9$$ và $$\lambda = 0.5$$, mỗi bước chỉ được tính bằng 0.45 lần bước trước nó. Nếu các TD error tiếp theo là 1.4, −0.5 và 0.2 rồi episode kết thúc, ước lượng là $$1.4 - 0.45 \cdot 0.5 + 0.45^2 \cdot 0.2 \approx 1.22$$. Tham số $$\lambda \in [0, 1]$$ điều chỉnh sự cân bằng: $$\lambda = 0$$ cho $$\delta_t$$, còn $$\lambda = 1$$ cho $$G_t - V_\phi(s_t)$$.

## Vì sao bước lớn làm hỏng policy {#why-big-steps-break-the-policy}

Trong học có giám sát, thỉnh thoảng có một bước tồi cũng không sao: dữ liệu vẫn vậy, và gradient tiếp theo sẽ sửa lại. Trong RL, policy *tự sinh ra* dữ liệu của chính nó. Lấy bài toán bandit, một mẫu duy nhất là $$a_1$$ (phần thưởng 1, không có baseline) và một bước lớn $$\eta = 10$$. Các logit trở thành $$(6.67, -3.33, -3.33)$$ và $$\pi(a_1) = 0.9999$$. Từ đó trở đi agent gần như không bao giờ thử $$a_3$$, nên gần như không bao giờ có được bằng chứng để đảo ngược bước đó. Chỉ một bước xui xẻo đã làm policy sụp đổ.

Vấn đề sâu xa hơn là khoảng cách trong không gian tham số không phải thước đo tốt cho mức thay đổi của hành vi. Các phương pháp **trust region** (vùng tin cậy) giới hạn mức thay đổi của chính *phân phối*, đo bằng [[KL Divergence]] giữa policy cũ và mới. TRPO làm việc này bằng một ràng buộc KL cứng và bộ máy bậc hai; PPO đạt được phần lớn lợi ích đó chỉ với một mẹo bậc một.

### Hàm mục tiêu clip của PPO {#ppos-clipped-objective}

Thu thập episode rất tốn kém, nên ta muốn thực hiện nhiều bước gradient trên cùng một batch. Nhưng sau bước đầu tiên, policy đã thay đổi, còn batch vẫn đến từ policy cũ $$\pi_{\text{old}}$$. Những hành động mà policy mới ưa thích xuất hiện trong đó quá ít.

Cách khắc phục là gán cho mỗi hành động một trọng số cho biết nó đã trở nên dễ được chọn hơn bao nhiêu, tức tỉ số xác suất

$$
\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)} .
$$

Nếu policy cũ chọn một hành động với xác suất 0.2 và policy mới sẽ chọn nó với xác suất 0.26, hành động đó được tính 1.3 lần. Đây là importance sampling ([[Monte Carlo]]). Với các advantage $$\hat A_t$$ ước lượng từ batch, hàm mục tiêu trở thành hàm thay thế (surrogate) $$L(\theta) = \mathbb{E}_t[\rho_t(\theta)\, \hat A_t]$$: một ước lượng xem policy mới sẽ làm tốt đến đâu, từ các hành động mà policy cũ đã chọn.

Lúc bắt đầu, khi $$\theta = \theta_{\text{old}}$$ và $$\rho_t = 1$$, gradient của nó đúng bằng policy gradient, vì $$\nabla_\theta \rho_t = \rho_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$.

Vấn đề xuất hiện khi đi xa hơn. Với một hành động có advantage dương, hàm thay thế cứ tiếp tục thưởng cho một tỉ số ngày càng lớn, và không có gì ngăn policy thực hiện đúng kiểu bước lớn mà ta muốn tránh. Vì vậy, **PPO** (Schulman và cộng sự, 2017) cắt (clip) tỉ số này lại, để việc vượt ra ngoài một khoảng nhỏ không được thêm lợi gì:

$$
L^{\text{CLIP}}(\theta) = \mathbb{E}_t \Big[ \min\big( \rho_t(\theta)\, \hat A_t,\ \operatorname{clip}(\rho_t(\theta),\, 1 - \epsilon,\, 1 + \epsilon)\, \hat A_t \big) \Big] ,
$$

với $$\epsilon$$ thường bằng 0.2. Hãy đọc từng trường hợp, với $$\epsilon = 0.2$$:

- $$\hat A = +2$$, tỉ số $$\rho = 1.3$$: $$\min(2.6,\ 1.2 \cdot 2) = 2.4$$. Nhánh bị clip thắng và không phụ thuộc vào $$\theta$$, nên gradient bằng 0: hành động này đã dễ được chọn hơn trước 30%, như vậy là đủ cho batch này.
- $$\hat A = -1$$, tỉ số $$\rho = 0.7$$: $$\min(-0.7,\ 0.8 \cdot (-1)) = -0.8$$, lại bị clip: hành động tồi đã bị đẩy xuống đủ rồi.
- $$\hat A = -1$$, tỉ số $$\rho = 1.3$$: $$\min(-1.3,\ -1.2) = -1.3$$, *không* bị clip: bước cập nhật đã làm một hành động tồi dễ được chọn hơn, và gradient đầy đủ sẽ kéo nó về lại.

Phép min biến hàm mục tiêu thành một cận dưới bi quan: phần cải thiện bị chặn lại, còn phần tệ đi thì không. Một cách thay thế (hoặc bổ sung) là trừ một hình phạt KL $$\beta\, \mathrm{KL}(\pi_{\text{old}} \,\Vert\, \pi_\theta)$$ khỏi hàm thay thế. Các phương pháp kiểu PPO cũng cộng thêm loss hồi quy của critic, và thường thêm một phần thưởng entropy để ngăn policy sụp đổ quá sớm.

## Policy gradient cho mô hình ngôn ngữ {#policy-gradients-for-language-models}

Một mô hình ngôn ngữ vốn đã là một policy: trạng thái là prompt cộng với các token đã viết, hành động là token tiếp theo, và $$\pi_\theta(a \mid s)$$ là [[Softmax|softmax]] cho token tiếp theo của mô hình. Xác suất của cả một câu trả lời $$y$$ cho prompt $$x$$ là tích theo từng token, nên

$$
\nabla_\theta \log \pi_\theta(y \mid x) = \sum_t \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t}) .
$$

Vì vậy, REINFORCE trên cả một câu trả lời chính là gradient [[Language Models|dự đoán token tiếp theo]] thông thường trên mẫu do mô hình tự sinh, được nhân với phần thưởng (đã trừ baseline) của câu trả lời đó.

Trong [[RLHF and DPO|RLHF]], một phương pháp được giải thích ở chương sau, phần thưởng đến từ một reward model: một mạng thứ hai được huấn luyện trên sở thích của con người để chấm điểm cả câu trả lời. Vì vậy phần thưởng chỉ xuất hiện ở cuối câu trả lời.

PPO là thuật toán tối ưu kinh điển ở đây. Một value head (một đầu ra phụ của mạng) đóng vai critic. Ngoài ra còn có một hình phạt cho từng token,

$$
-\beta \log \big( \pi_\theta(y_t \mid \cdot) / \pi_{\text{ref}}(y_t \mid \cdot) \big) ,
$$

tăng lên khi policy gán cho một token xác suất cao hơn nhiều so với điểm xuất phát đã huấn luyện có giám sát $$\pi_{\text{ref}}$$. Cần có nó vì reward model không hoàn hảo. Một policy đi quá xa có thể tìm ra những câu trả lời được điểm cao mà không thật sự tốt, gọi là reward hacking (lách luật để ăn điểm thưởng). Hình phạt này chính là giới hạn KL ở phần trust region, nhưng giờ được đo từ một mốc tham chiếu cố định thay vì từ bước lặp trước đó.

**GRPO** (group relative policy optimization, được giới thiệu cùng DeepSeekMath) bỏ hẳn critic. Với mỗi prompt, nó lấy mẫu một nhóm $$G$$ câu trả lời, chấm điểm chúng, rồi dùng phần thưởng đã chuẩn hóa trong nhóm làm advantage cho mọi token,

$$
\hat A_i = \frac{r_i - \operatorname{mean}(r_1, \dots, r_G)}{\operatorname{std}(r_1, \dots, r_G)} ,
$$

chính là baseline trung bình theo nhóm ở trên, cộng thêm một phép chia tỉ lệ. Kết hợp với tỉ số bị clip kiểu PPO và một số hạng KL, đây là phương pháp phổ biến để huấn luyện [[Reasoning and Chain-of-Thought|mô hình suy luận]] với phần thưởng kiểm chứng được: phần thưởng bằng 1 nếu đáp án cuối cùng đúng hoặc các test chạy qua, và bằng 0 trong trường hợp còn lại.

<figure class="nb-fig">
<img src="/assets/img/notebook/policy-gradients-grpo.png" alt="Hai sơ đồ pipeline ngăn cách bởi một đường nét đứt. Trên, PPO: một câu hỏi q đi vào Policy Model, cho ra đầu ra o, đầu ra này đi vào Reference Model, Reward Model và Value Model; KL so với mô hình tham chiếu và phần thưởng gộp lại thành r, value model cho ra v, và GAE biến r và v thành advantage A quay lại policy. Dưới, GRPO: Policy Model sinh ra một nhóm đầu ra o1 đến oG, đi vào Reference Model và Reward Model, cho các phần thưởng r1 đến rG; một khối Group Computation biến chúng thành các advantage A1 đến AG quay lại policy, với một mũi tên KL từ mô hình tham chiếu. Chú thích: ô vàng là mô hình được huấn luyện, ô xanh là mô hình bị đóng băng." loading="lazy">
<figcaption>Hình 3. PPO (trên) huấn luyện thêm một mô hình thứ hai, value model, để đánh giá từng token. GRPO (dưới) không có mô hình đó: nó lấy mẫu nhiều câu trả lời cho cùng một câu hỏi rồi so các phần thưởng với nhau. Vàng: được huấn luyện; xanh: đóng băng. <a href="#figure-3-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Nguồn: Shao et al. (2024), <a href="https://arxiv.org/abs/2402.03300">DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models</a>, Fig. 4.</span></figcaption>
</figure>

### Hàm mục tiêu đầy đủ của GRPO {#the-full-grpo-objective}

GRPO giữ hàm mục tiêu có cắt ngưỡng của PPO, dùng các advantage đã chuẩn hóa trong nhóm, và trừ đi một hình phạt $$\beta\,\mathrm{KL}$$ để giữ policy ở gần mô hình tham chiếu.

<details class="nb-more" markdown="1">
<summary markdown="span">Công thức, từng số hạng một</summary>

Viết đầy đủ cho một prompt, GRPO cực đại hóa

$$
L^{\text{GRPO}}(\theta) = \frac{1}{G} \sum_{i=1}^{G} \frac{1}{\lvert y_i \rvert} \sum_{t=1}^{\lvert y_i \rvert} \Big[ \min\big( \rho_{i,t}\, \hat A_i,\ \operatorname{clip}(\rho_{i,t},\, 1 - \epsilon,\, 1 + \epsilon)\, \hat A_i \big) - \beta\, \mathrm{KL}(\pi_\theta \,\Vert\, \pi_{\text{ref}}) \Big] ,
$$

trong đó $$\rho_{i,t}$$ là tỉ số $$\pi_\theta / \pi_{\text{old}}$$ của PPO tại token $$t$$ của câu trả lời $$y_i$$, câu trả lời này có $$\lvert y_i \rvert$$ token. KL được ước lượng tại từng token lấy mẫu bằng $$u - \log u - 1$$ với $$u = \pi_{\text{ref}} / \pi_\theta$$. Đại lượng này không bao giờ âm, và với các token lấy mẫu từ $$\pi_\theta$$ thì trung bình của nó đúng bằng KL.

Trừ đi trung bình và chia cho độ lệch chuẩn là hai việc khác nhau. Trung bình là baseline, nhưng có một điểm cần lưu ý: nó chứa cả $$r_i$$ nên phụ thuộc vào hành động, điều mà chứng minh về baseline ở trên không cho phép. Cái giá chỉ là một hệ số không đổi. Phần $$r_i / G$$ nhân gradient kỳ vọng với $$1 - 1/G$$, còn $$G - 1$$ phần thưởng kia độc lập với câu trả lời $$i$$ nên triệt tiêu như trước. (RLOO chỉ lấy trung bình của $$G - 1$$ phần thưởng kia nên không có hệ số này; [Ahmadian et al., 2024](https://arxiv.org/abs/2402.14740), dùng RLOO cho mô hình ngôn ngữ.) Phép chia thì không phải baseline: nó thay đổi mức đóng góp của từng prompt. Với độ lệch chuẩn tổng thể, nếu 4 trên 8 câu trả lời đúng thì mỗi câu đúng nhận $$+1$$, còn nếu chỉ một câu đúng thì câu đó nhận $$+2.65$$. Vì vậy, những prompt mà mô hình gần như luôn trả lời sai, hoặc gần như luôn trả lời đúng, đóng góp nhiều hơn mức mà riêng phần thưởng của chúng tạo ra. Code PPO cũng chuẩn hóa advantage, nhưng thường tính trên một batch gồm nhiều prompt, nên mọi prompt được co giãn như nhau.

</details>

**Những gì đã thay đổi từ đó.** Các bài báo sau này chỉ ra những điểm yếu của hàm mục tiêu trên, và các thư viện huấn luyện phổ biến không còn dùng nguyên dạng của nó (các giá trị mặc định nêu dưới đây là của tháng 12 năm 2026):

- **Độ dài.** Chia cho $$\lvert y_i \rvert$$ khiến một token trong câu trả lời sai dài 1000 token có trọng số chỉ bằng một phần năm của một token trong câu sai dài 200 token, nên thiên vị những câu sai dài dòng. DAPO ([Yu et al., 2025](https://arxiv.org/abs/2503.14476)) lấy trung bình trên tất cả các token cùng một lúc, còn Dr. GRPO ([Liu et al., 2025](https://arxiv.org/abs/2503.20783)) chia cho một hằng số. Lấy trung bình trên các token nay là mặc định trong thư viện TRL và verl.
- **KL.** Số hạng này giữ policy trong vùng mà một reward model *học từ dữ liệu* còn đáng tin. Khi phần thưởng do một chương trình kiểm tra tự động đưa ra, số hạng KL thường bị bỏ (trong DAPO, trong Dr. GRPO, và theo mặc định của TRL) hoặc được giữ rất nhỏ ($$\beta = 0.001$$ trong DeepSeek-R1).
- **Độ lệch chuẩn.** Dr. GRPO cũng bỏ phép chia này, vì nó làm lệch mức đóng góp giữa các prompt như đã nói ở trên. TRL và verl vẫn giữ nó theo mặc định.
- **Tỉ số.** GSPO ([Zheng et al., 2025](https://arxiv.org/abs/2507.18071)), được dùng để huấn luyện các mô hình Qwen3, clip một tỉ số cho cả câu trả lời (trung bình nhân của các tỉ số theo token) thay vì clip tỉ số của từng token.

**Agent.** Khi mô hình gọi công cụ, một "câu trả lời" là cả một quỹ đạo, trong đó các token do mô hình viết xen kẽ với kết quả mà công cụ trả về. Kết quả đó là một phần của trạng thái chứ không phải hành động, nên các token của nó bị che (mask) khỏi loss và khỏi KL (Search-R1, [Jin et al., 2025](https://arxiv.org/abs/2503.09516), làm như vậy với văn bản truy xuất; xem thêm [[LLM Agents and Tool Use]]). Advantage vẫn là một con số duy nhất cho cả quỹ đạo, dùng chung cho mọi token mà mô hình viết: một lần gọi công cụ tốt trong một quỹ đạo thất bại vẫn bị đẩy xuống cùng với phần còn lại. Vì thế một số phương pháp ghi công cho từng bước. Chẳng hạn, GiGPO ([Feng et al., 2025](https://arxiv.org/abs/2505.10978)) so sánh các hành động được chọn từ cùng một trạng thái trong những quỹ đạo khác nhau.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một policy softmax có hai hành động với logit $$(0, 0)$$. Bạn lấy mẫu được $$a_1$$, nhận phần thưởng 3, và dùng baseline $$b = 1$$ với bước $$\eta = 0.5$$. Logit mới và $$\pi(a_1)$$ mới là bao nhiêu?</summary>

Score là $$e_1 - \pi = (0.5, -0.5)$$, nên bước cập nhật là $$0.5 \cdot (3 - 1) \cdot (0.5, -0.5) = (0.5, -0.5)$$. Logit mới là $$(0.5, -0.5)$$, và $$\pi(a_1) = 1/(1 + e^{-1}) \approx 0.731$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Xác suất chuyển trạng thái $$P(s' \mid s, a)$$ của môi trường là chưa biết. Vì sao REINFORCE vẫn tính được một gradient không chệch?</summary>

Mẹo đạo hàm log biến $$\nabla_\theta J$$ thành kỳ vọng của $$\nabla_\theta \log p_\theta(\tau)\, R(\tau)$$, và log của xác suất quỹ đạo tách thành một tổng trong đó các số hạng $$\log P$$ không phụ thuộc vào $$\theta$$. Gradient của chúng bằng 0, nên chỉ còn lại $$\nabla_\theta \log \pi_\theta(a_t \mid s_t)$$, thứ bạn tính được từ các episode lấy mẫu (xem [Mẹo đạo hàm log](#the-log-derivative-trick)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Để giảm phương sai thêm nữa, ai đó dùng một baseline $$b(s, a)$$ phụ thuộc cả vào hành động lẫn trạng thái. Điều gì sẽ sai?</summary>

Gradient trở nên bị chệch. Chứng minh rằng baseline không tốn gì đã đưa $$b(s)$$ ra ngoài tổng theo hành động và dùng $$\sum_a \nabla_\theta \pi_\theta(a \mid s) = 0$$; khi $$b(s, a)$$ nằm trong tổng, số hạng thêm vào $$\sum_a \nabla_\theta \pi_\theta(a \mid s)\, b(s, a)$$ nói chung khác 0 (xem [Baseline](#baselines)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong PPO với $$\epsilon = 0.2$$, một token có advantage $$\hat A = +2$$ và tỉ số $$\rho = 0.7$$. Số hạng của nó trong $$L^{\text{CLIP}}$$ là bao nhiêu, và nó có cho gradient không?</summary>

Số hạng là $$\min(0.7 \cdot 2,\ 0.8 \cdot 2) = \min(1.4,\ 1.6) = 1.4$$, tức nhánh không bị clip, nên gradient vẫn chảy qua. Một hành động tốt đã trở nên khó được chọn hơn, và hàm mục tiêu kéo nó lên lại: phép clip chỉ chặn phần cải thiện, không bao giờ chặn phần tệ đi (xem [Hàm mục tiêu clip của PPO](#ppos-clipped-objective)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong GRPO, bốn câu trả lời cho một prompt nhận phần thưởng kiểm chứng được $$(1, 0, 0, 0)$$. Dùng độ lệch chuẩn tổng thể, advantage của chúng là bao nhiêu, và chuyện gì xảy ra với một prompt mà cả bốn câu trả lời đều sai?</summary>

Trung bình là 0.25 và độ lệch chuẩn là $$\sqrt{0.25 \cdot 0.75} \approx 0.433$$, nên câu trả lời đúng nhận $$0.75 / 0.433 \approx 1.73$$ và mỗi câu sai nhận $$-0.25 / 0.433 \approx -0.58$$. Nếu cả bốn đều sai, mọi phần thưởng đều bằng trung bình, mọi advantage bằng 0 (các cài đặt thường cộng một hằng số nhỏ vào độ lệch chuẩn để tránh chia cho 0), và prompt đó không đóng góp tín hiệu học nào.

</details>

## Tìm hiểu thêm {#learn-more}

- [Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html): chương 13 (Policy Gradient Methods): REINFORCE, baseline, actor–critic.
- [CS234 Reinforcement Learning](https://web.stanford.edu/class/cs234/): các bài giảng về policy gradient (REINFORCE, baseline, PPO).
- [Lilian Weng, "Policy Gradient Algorithms"](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/): chứng minh định lý và tổng quan từ REINFORCE đến PPO và SAC.
- [Nathan Lambert, RLHF Book, "Reinforcement Learning"](https://rlhfbook.com/c/06-policy-gradients): các thuật toán này khi dùng cho mô hình ngôn ngữ, từ REINFORCE và RLOO đến PPO, GRPO và GSPO, kèm code tính loss.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** REINFORCE có lấy mẫu trên bandit ba tay ở trên (phần thưởng 1, 2, 4; policy softmax từ θ = 0; mỗi bước cập nhật lấy mẫu một hành động; mô phỏng). (a) Phần thưởng kỳ vọng J(θ) qua 60 bước cập nhật với bước 0.5, lấy trung bình trên 500 lần chạy; các đường chấm chấm là 10% lần chạy tệ nhất. Với baseline b = r̄, các bước cập nhật nhiễu vẫn bám theo gradient chính xác của Hình 1 (trung bình 3.97 sau 60 bước). Không có baseline, trung bình chỉ đạt 3.72, vì một số lần chạy bị khóa vào hành động ở giữa (J = 2); với b = 10, trung bình là 2.75 và nhiều lần chạy bị khóa vào hành động tệ nhất.

(b) Phương sai của gradient một mẫu tại policy đều, tính chính xác cho từng baseline: 4.15 tại b = 0, 0.52 tại b = r̄ = 2.33 (cực tiểu ở đây) và 39.7 tại b = 10, chính là các giá trị nêu trong bài.

(c) Tỉ lệ lần chạy vẫn bị kẹt dưới J = 3 sau 100 bước cập nhật, trên 300 lần chạy mỗi điểm. Không có baseline, tỉ lệ này tăng từ 0.7% tại η = 0.1 lên 63% tại η = 4; với b = 10, nó là 23% ngay cả tại η = 0.1. Với b = r̄, không lần chạy nào bị kẹt: một hành động chỉ được đẩy lên khi nó tốt hơn trung bình, nên một mẫu xui xẻo không thể nâng hành động tệ nhất lên. Sự sụp đổ ở hai trường hợp kia chính là kiểu thất bại được bàn trong phần "Vì sao bước lớn làm hỏng policy" ở trên.

</div>

<div class="nb-fignote" id="figure-3-numbers" markdown="1">

**Hình 3: toàn bộ số đo.** PPO so với GRPO cho mô hình ngôn ngữ. PPO (trên) huấn luyện một value model song song với policy và tính advantage A của từng token bằng GAE từ giá trị v và phần thưởng r (điểm của reward model trừ đi hình phạt KL so với mô hình tham chiếu bị đóng băng). GRPO (dưới) không có value model: nó lấy mẫu một nhóm G đầu ra o₁ … o\_G cho cùng một câu hỏi q, chấm điểm chúng, rồi biến các phần thưởng thành advantage A₁ … A\_G bằng cách chuẩn hóa trong nhóm, đúng công thức ở trên; KL so với mô hình tham chiếu được cộng thẳng vào loss. Vàng: được huấn luyện; xanh: đóng băng.

</div>
