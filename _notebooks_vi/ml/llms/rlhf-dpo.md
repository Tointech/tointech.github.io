---
title: RLHF and DPO
updated: 2027-01-02
order: 7
tags: [llms, alignment]
aliases: [RLHF, DPO, Preference Optimization]
---

> **Vì sao quan trọng?** Supervised fine-tuning (SFT) dạy mô hình bắt chước những câu trả lời tốt. Nhưng viết ra điều gì làm nên một câu trả lời tốt thì khó, còn so sánh hai câu trả lời rồi nói câu nào tốt hơn thì dễ hơn nhiều. Preference optimization (tối ưu theo sự ưa thích) huấn luyện mô hình trên những phép so sánh như vậy. **RLHF** (reinforcement learning from human feedback, học tăng cường từ phản hồi của con người) trước hết huấn luyện một mô hình thứ hai để chấm điểm câu trả lời giống như con người, rồi dùng học tăng cường để mô hình ngôn ngữ viết ra những câu trả lời có điểm cao. **DPO** (direct preference optimization, tối ưu trực tiếp theo sự ưa thích) bỏ qua mô hình thứ hai và huấn luyện trên các phép so sánh với một loss duy nhất. OpenAI đã dùng RLHF để biến GPT-3, vốn chỉ viết tiếp văn bản, thành một mô hình biết làm theo chỉ dẫn.

**Cần biết trước:** [[Fine-Tuning and LoRA]] · [[Policy Gradients]] · [[Logistic Regression]] · [[Cross-Entropy and KL Divergence]] · [[Maximum Likelihood Estimation]] · [[Decoding and Sampling]]<br>**Đọc tiếp:** [[Reasoning and Chain-of-Thought]] · [[LLM Agents and Tool Use]] · [[Knowledge Distillation]] · [[AI Safety and Alignment]]
{: .nb-path}

## Đánh giá dễ hơn viết {#judging-is-easier-than-writing}

Hãy hình dung việc dạy một chú chó bằng phần thưởng thay vì làm mẫu cho nó xem. Trước hết, cần biết hành động nào đáng được thưởng: đưa cho con người các cặp câu trả lời cho cùng một prompt, hỏi họ thích câu nào hơn, rồi huấn luyện một **reward model** (mô hình phần thưởng) chấm điểm câu trả lời giống như cách họ chấm. Sau đó cho mô hình tập luyện: nó sinh câu trả lời, reward model chấm điểm, và [[Policy Gradients|reinforcement learning]] làm cho những câu trả lời điểm cao dễ được sinh ra hơn. Một sợi dây xích giữ cho mô hình ở gần mô hình SFT mà nó xuất phát; nếu không, nó sẽ tìm ra những đoạn văn kỳ quặc mà reward model chấm quá cao. Dây xích này là một khoản phạt, càng lớn khi mô hình càng xa mô hình SFT.

DPO xuất phát từ một sự thật toán học, được suy ra ở phần dưới. Nếu một mô hình là tốt nhất có thể cho một phần thưởng nào đó khi có khoản phạt này, thì phần thưởng ấy tính được từ chính mô hình. Vì vậy không cần một reward model riêng, cũng không cần học tăng cường (RL). DPO tăng trực tiếp xác suất của câu trả lời được ưa thích so với xác suất của câu bị loại.

<figure class="nb-fig">
<svg viewBox="0 0 640 270" width="640" role="img" aria-label="Pipeline RLHF: mô hình SFT, reward model huấn luyện trên các cặp so sánh, rồi PPO với phạt KL. DPO dùng chính các cặp so sánh đó để cập nhật trực tiếp mô hình SFT bằng một loss phân loại">
<rect class="fb" x="10" y="110" width="90" height="44" rx="6"/><rect class="cm" x="10" y="110" width="90" height="44" rx="6"/>
<text class="t tc" x="55.0" y="128.0">LM đã</text>
<text class="t tc" x="55.0" y="144.0">pretrain</text>
<rect class="fb" x="130" y="110" width="100" height="44" rx="6"/><rect class="cm" x="130" y="110" width="100" height="44" rx="6"/>
<text class="tb tc" x="180.0" y="128.0">1. SFT</text>
<text class="ts tc" x="180.0" y="144.0">câu trả lời mẫu</text>
<line class="ax" x1="100" y1="132" x2="128" y2="132"/>
<polygon class="f1" points="128.0,132.0 120.0,136.0 120.0,128.0"/>
<text class="tb" x="270" y="16">RLHF (InstructGPT)</text>
<rect class="fb" x="270" y="26" width="140" height="54" rx="6"/><rect class="c2" x="270" y="26" width="140" height="54" rx="6"/>
<text class="tb tc" x="340.0" y="49.0">2. reward model</text>
<text class="ts tc" x="340.0" y="65.0">tối ưu −log σ(r_w − r_l)</text>
<rect class="fb" x="450" y="26" width="180" height="54" rx="6"/><rect class="c2" x="450" y="26" width="180" height="54" rx="6"/>
<text class="tb tc" x="540.0" y="41.0">3. RL bằng PPO</text>
<text class="ts tc" x="540.0" y="57.0">max E[r] − β·KL(π ‖ π_ref)</text>
<text class="ts tc" x="540.0" y="73.0">lấy mẫu, chấm, cập nhật</text>
<line class="ax" x1="230" y1="120" x2="268" y2="64"/>
<polygon class="f1" points="268.0,64.0 266.8,72.9 260.2,68.4"/>
<line class="ax" x1="410" y1="53" x2="448" y2="53"/>
<polygon class="f1" points="448.0,53.0 440.0,57.0 440.0,49.0"/>
<rect class="fm" x="270" y="112" width="140" height="40" rx="6"/><rect class="cm" x="270" y="112" width="140" height="40" rx="6"/>
<text class="t tc" x="340.0" y="128.0">cặp so sánh</text>
<text class="ts tc" x="340.0" y="144.0">(x, y_w ≻ y_l)</text>
<line class="ax" x1="340" y1="112" x2="340" y2="82"/>
<polygon class="f1" points="340.0,82.0 344.0,90.0 336.0,90.0"/>
<line class="ax" x1="340" y1="152" x2="340" y2="186"/>
<polygon class="f1" points="340.0,186.0 336.0,178.0 344.0,178.0"/>
<rect class="fb" x="270" y="188" width="360" height="54" rx="6"/><rect class="c1" x="270" y="188" width="360" height="54" rx="6"/>
<text class="tb tc" x="450.0" y="211.0">2. DPO: một loss phân loại trên các cặp</text>
<text class="ts tc" x="450.0" y="227.0">−log σ(β·[log-ratio(y_w) − log-ratio(y_l)]),  π_ref = mô hình SFT</text>
<line class="ax" x1="230" y1="144" x2="268" y2="206"/>
<polygon class="f1" points="268.0,206.0 260.4,201.3 267.2,197.1"/>
<text class="tb" x="270" y="260">DPO: không reward model, không lấy mẫu, không vòng RL</text>
</svg>
<figcaption>Hình 1. Cả hai phương pháp đều xuất phát từ mô hình SFT và dùng cùng những phép so sánh của con người. RLHF trước hết huấn luyện một reward model, rồi chạy PPO, một phương pháp học tăng cường, trong đó mô hình lấy mẫu các câu trả lời và bị phạt khi rời xa mô hình SFT (khoản phạt KL). DPO dùng thẳng các cặp so sánh trong một loss có giám sát duy nhất, loss này cũng lấy mô hình SFT làm mốc. Các công thức trong hộp được giải thích lần lượt ở bên dưới.</figcaption>
</figure>

Cách huấn luyện này có thể quan trọng hơn kích thước. Trong nghiên cứu InstructGPT của OpenAI (Ouyang và cộng sự, 2022), người đánh giá thích câu trả lời của một mô hình 1.3 tỷ tham số được huấn luyện theo cách này hơn câu trả lời của GPT-3 với 175 tỷ tham số (Hình 2).

<figure class="nb-fig">
<img src="/assets/img/notebook/rlhf-dpo-instructgpt-win-rate.svg" alt="Trục tung là tỷ lệ thắng so với mô hình SFT 175B, trục hoành là kích thước mô hình 1.3B, 6B và 175B, có thanh sai số. Hai đường PPO-ptx và PPO nằm cao nhất, từ khoảng 0.52 ở 1.3B lên 0.63 đến 0.66 ở 175B; SFT tăng từ 0.35 lên 0.5; GPT có prompt tăng từ 0.23 lên 0.41; GPT gốc từ 0.14 lên 0.24. Một đường ngang màu xám đánh dấu mức 0.5." width="560" loading="lazy">
<figcaption>Hình 2. Tần suất người đánh giá thích câu trả lời của từng mô hình hơn câu trả lời của mô hình SFT 175B, trên các prompt gửi tới OpenAI API. Supervised fine-tuning (xanh lá) đã vượt các mô hình GPT-3 gốc (xanh dương), và RL từ phản hồi của con người (PPO, cam; PPO-ptx, đỏ, có trộn thêm dữ liệu pretraining) còn tốt hơn nữa: ngay cả với 1.3 tỷ tham số, các mô hình RLHF vẫn thắng mô hình SFT 175B nhỉnh hơn một nửa số lần.
<span class="nb-credit">Nguồn: Ouyang và cộng sự (2022), <a href="https://arxiv.org/abs/2203.02155">Training language models to follow instructions with human feedback</a>, Hình 1.</span></figcaption>
</figure>

## Bước 1: supervised fine-tuning {#step-1-supervised-fine-tuning}

Fine-tune mô hình đã pretrain trên các câu trả lời mẫu ([[Fine-Tuning and LoRA]]). Gọi kết quả là $$\pi_{\text{ref}}$$, mô hình **tham chiếu**. Trong học tăng cường, một mô hình chọn hành động được gọi là **policy** (chính sách) và viết là $$\pi$$. Ở đây policy là một mô hình ngôn ngữ, và $$\pi(y \mid x)$$ là xác suất nó viết ra câu trả lời $$y$$ cho prompt $$x$$.

## Bước 2: một reward model học từ các phép so sánh {#step-2-a-reward-model-from-comparisons}

Dữ liệu: các prompt $$x$$, mỗi prompt có một câu trả lời được ưa thích $$y_w$$ ("win", thắng) và một câu bị loại $$y_l$$ ("lose", thua). Ta muốn có một con số duy nhất $$r(x, y)$$, gọi là **phần thưởng** (reward), cho biết câu trả lời $$y$$ tốt đến đâu với prompt $$x$$. Nhưng con người chỉ cho ta các phép so sánh. Mô hình **Bradley–Terry** nối hai thứ này với nhau. Gán cho mỗi câu trả lời một "sức mạnh" $$e^{r}$$, luôn dương, và cho rằng một câu trả lời thắng với xác suất bằng phần của nó trong tổng sức mạnh. Viết $$y_w \succ y_l$$ nghĩa là "$$y_w$$ được ưa thích hơn $$y_l$$", và $$\sigma(z) = 1/(1 + e^{-z})$$ là hàm sigmoid:

$$
P(y_w \succ y_l \mid x) = \frac{e^{r(x, y_w)}}{e^{r(x, y_w)} + e^{r(x, y_l)}} = \frac{1}{1 + e^{-(r(x, y_w) - r(x, y_l))}} = \sigma\big(r(x, y_w) - r(x, y_l)\big) .
$$

(Bước ở giữa chia cả tử và mẫu cho $$e^{r(x, y_w)}$$.) Chỉ *hiệu* giữa các phần thưởng là quan trọng, nên cộng cùng một số $$c(x)$$ vào phần thưởng của mọi câu trả lời cho prompt $$x$$ không làm thay đổi gì. Hãy nhớ điều này; chính nó làm cho DPO khả thi.

Reward model $$r_\phi$$, có tham số $$\phi$$, thường là mô hình SFT được thay lớp cuối, để nó cho ra một con số thay vì một xác suất cho mỗi token trong từ vựng. Nó được huấn luyện bằng [[Maximum Likelihood Estimation|ước lượng hợp lý cực đại]]: làm cho những lựa chọn đã quan sát được có xác suất cao nhất có thể. Đó chính là [[Logistic Regression]] trên hiệu của hai điểm số. ($$\mathbb{E}$$ là trung bình trên mọi phép so sánh đã thu thập.)

$$
\mathcal{L}_{\text{RM}}(\phi) = -\,\mathbb{E}_{(x, y_w, y_l)} \Big[ \log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big) \Big] .
$$

Ví dụ, nếu với một cặp, reward model cho $$r(x, y_w) = 1.2$$ và $$r(x, y_l) = 0.4$$, thì hiệu là $$1.2 - 0.4 = 0.8$$. Xác suất dự đoán rằng con người ưa thích $$y_w$$ là $$\sigma(0.8) = 0.690$$, và loss là $$-\log 0.690 = 0.371$$. Nếu hai điểm bằng nhau, dự đoán sẽ là 0.5, như tung đồng xu, và loss là $$-\log 0.5 = 0.693$$.

### Kiểm tra reward model trước khi dùng {#check-the-reward-model-before-you-use-it}

Học tăng cường (RL) làm cho những câu trả lời điểm cao dễ xảy ra hơn, kể cả khi điểm cao là do chấm nhầm. Vì vậy hãy tìm các lỗi của reward model trước, trên những prompt mà nó chưa từng thấy:

- **Các cặp giữ riêng.** Đoán bừa thì khớp với con người 50% số lần, còn 100% là ngoài tầm với vì chính con người cũng không nhất trí với nhau. Trong InstructGPT, hai người gán nhãn đồng ý với nhau từ 73 đến 77% số lần; với những người gán nhãn mà nó chưa từng gặp, reward model khớp 70% số lần.
- **Một đối thủ tầm thường.** Reward model có thắng rõ rệt quy tắc "câu dài hơn thì thắng" không?
- **Lỗi cài sẵn.** Đổi một con số trong một câu trả lời tốt: điểm phải giảm.
- **Sức ép.** Lấy mẫu $$n$$ câu trả lời và nhờ người đánh giá câu có điểm cao nhất. Với $$n$$ lớn hơn, điểm cao nhất sẽ tăng. Nếu người đánh giá không thấy các câu này tốt hơn, phần điểm tăng thêm đến từ lỗi của reward model, và RL nhiều khả năng sẽ khai thác đúng những lỗi đó.

## Bước 3: RL với khoản phạt KL {#step-3-rl-with-a-kl-penalty}

Cách đơn giản nhất là chỉ tối đa hóa phần thưởng. Cách này hỏng. Reward model được huấn luyện trên những câu trả lời trông giống câu trả lời của mô hình SFT, và điểm của nó chỉ đáng tin với những câu như vậy. Nếu không có giới hạn, policy sẽ chuyển sang những đoạn văn mà reward model chưa từng thấy và chấm nhầm quá cao. Hiện tượng này gọi là **reward hacking**. Policy cũng có thể chỉ lặp đi lặp lại vài câu trả lời điểm cao.

Vì vậy ta trừ đi một khoản phạt, càng lớn khi policy $$\pi_\theta$$ càng rời xa mô hình tham chiếu:

$$
\max_{\pi_\theta}\ \mathbb{E}_{x,\ y \sim \pi_\theta(\cdot \mid x)} \big[ r_\phi(x, y) \big] - \beta\, \mathrm{KL}\big(\pi_\theta(\cdot \mid x) \,\big\Vert\, \pi_{\text{ref}}(\cdot \mid x)\big) .
$$

$$y \sim \pi_\theta(\cdot \mid x)$$ nghĩa là câu trả lời $$y$$ được lấy mẫu từ policy, có tham số $$\theta$$. Vậy số hạng thứ nhất là phần thưởng trung bình của các câu trả lời do chính policy viết. Số hạng thứ hai là dây xích. [[KL Divergence]] đo xem các câu trả lời của policy khác với của mô hình tham chiếu đến mức nào; nó bằng 0 khi hai mô hình giống hệt nhau. Con số $$\beta$$ cho biết điều này tốn bao nhiêu: mỗi nat độ lệch tốn $$\beta$$ đơn vị phần thưởng.

Gao và cộng sự (2022) đã đo trực tiếp reward hacking (Hình 3). Hỏi con người sau mỗi bước thì quá đắt, nên họ để một reward model "chuẩn vàng" (gold) cỡ lớn đóng vai con người. Họ huấn luyện các reward model nhỏ hơn, gọi là proxy (đại diện), trên những lựa chọn của nó, rồi tối ưu một policy theo từng proxy. Điểm proxy cứ tăng mãi theo độ lệch KL so với policy ban đầu, trong khi điểm gold đạt đỉnh rồi giảm: qua điểm đó, policy đang khai thác lỗi của proxy. Proxy reward model càng lớn thì đạt đỉnh càng muộn và càng cao. Các lần chạy này không có số hạng phạt KL. Bật nó lên chỉ khiến policy dừng sớm hơn trên cùng đường cong đó: ở đây, dây xích hạn chế thiệt hại, còn muốn nâng đỉnh thì cần reward model tốt hơn.

<figure class="nb-fig">
<img src="/assets/img/notebook/rlhf-dpo-reward-overoptimization.png" alt="Điểm của reward model theo khoảng cách KL giữa policy đã tinh chỉnh bằng RL và policy ban đầu, từ 0 đến 100 trên trục chia theo căn bậc hai, với các proxy reward model từ 3M đến 3B tham số. Các đường nét đứt mờ là điểm proxy, tăng đều vượt quá 1.4. Các đường liền là điểm gold, tăng lên, đạt đỉnh rồi giảm: đường 3M đạt đỉnh gần 0.6 ở KL khoảng 15 và giảm về 0 gần 95; đường 3B tăng lên khoảng 1.1 và vẫn đi ngang ở KL 85. Các đường mảnh là dạng hàm được khớp." width="600" loading="lazy">
<figcaption>Hình 3. Tối ưu phần thưởng quá mức trong RL. Mỗi màu là một proxy reward model có kích thước khác nhau (3M đến 3B tham số); đường nét đứt là điểm mà chính proxy chấm cho policy, đường liền là điểm từ gold reward model, đóng vai sự ưa thích thật. Trục hoành, độ lệch KL so với policy ban đầu, được vẽ theo thang căn bậc hai. Tối ưu proxy vượt quá đỉnh của đường liền tương ứng sẽ khiến policy thực sự tệ đi, và số hạng phạt KL có mặt chính là để ngăn điều này.
<span class="nb-credit">Nguồn: Gao và cộng sự (2022), <a href="https://arxiv.org/abs/2210.10760">Scaling Laws for Reward Model Overoptimization</a>, Hình 1(b).</span></figcaption>
</figure>

Phần tối ưu do PPO (proximal policy optimization) đảm nhận, một phương pháp [[Policy Gradients|policy gradient]] có giới hạn mức policy được thay đổi trong một lần cập nhật. Viết một token là một hành động, còn viết cả câu trả lời là một episode. Policy nhận phần thưởng làm hai phần:

- ở mỗi token được lấy mẫu, một khoản phạt KL $$-\beta \log \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\text{ref}}(y_t \mid x, y_{<t})}$$, mang giá trị âm khi policy ưa token đó hơn mô hình tham chiếu;
- ở token cuối cùng, điểm của reward model cho cả câu trả lời.

PPO chạy được, nhưng tốn kém. Nó giữ bốn mô hình trong bộ nhớ: policy, mô hình tham chiếu, reward model và một value function, mạng dự đoán phần thưởng mà một câu trả lời viết dở sẽ nhận được. Policy phải viết câu trả lời mới trong lúc huấn luyện, việc này chậm, và kết quả phụ thuộc vào việc chỉnh các thiết lập thật cẩn thận. GRPO, một phương pháp ra đời sau, không cần value function: nó so nhiều câu trả lời cho cùng một prompt với nhau.

Ngay cả khi có khoản phạt, reward hacking vẫn là vấn đề chính. Dấu hiệu điển hình là câu trả lời ngày càng dài, nịnh người dùng, hoặc nghe tự tin mà không đúng, vì reward model hay chấm những câu như vậy quá cao. Có hai cách phòng thủ bổ sung thường dùng. Một là một reward model thứ hai không dùng khi huấn luyện: nếu điểm của nó giảm trong khi điểm huấn luyện tăng thì có gì đó không ổn. Cách kia là phạt độ dài.

## Policy tối ưu là mô hình tham chiếu được "nghiêng" đi {#the-optimal-policy-is-a-tilted-reference}

Bước 3 kéo về hai phía: về phía phần thưởng cao, và ngược lại về phía mô hình tham chiếu. Với một phần thưởng $$r$$ cố định, sự dung hòa tốt nhất viết ra được chính xác, và DPO bắt đầu từ đó.

Lấy xác suất của mỗi câu trả lời theo mô hình tham chiếu rồi nhân với $$e^{r/\beta}$$. Với $$\beta = 1$$, câu trả lời có phần thưởng 0 được nhân với 1, còn câu có phần thưởng 2 được nhân với $$e^2 \approx 7.4$$. Các kết quả không còn có tổng bằng 1, nên ta chia chúng cho tổng của chúng, $$Z(x)$$:

$$
\pi^*(y \mid x) = \frac{1}{Z(x)}\, \pi_{\text{ref}}(y \mid x)\, \exp\big(r(x, y) / \beta\big) .
$$

<details class="nb-more" markdown="1">
<summary markdown="span">Chứng minh: vì sao đây là policy tốt nhất</summary>

Cố định một prompt $$x$$ (bỏ khỏi ký hiệu cho gọn) và viết mục tiêu thành tổng trên mọi câu trả lời có thể có $$y$$:

$$
J(\pi) = \sum_y \pi(y)\, r(y) - \beta \sum_y \pi(y) \log \frac{\pi(y)}{\pi_{\text{ref}}(y)} .
$$

Đưa $$-\beta$$ ra ngoài và gộp hai tổng:

$$
J(\pi) = -\beta \sum_y \pi(y) \left[ \log \frac{\pi(y)}{\pi_{\text{ref}}(y)} - \frac{r(y)}{\beta} \right] = -\beta \sum_y \pi(y) \log \frac{\pi(y)}{\pi_{\text{ref}}(y)\, e^{r(y)/\beta}} .
$$

Mẫu số $$\pi_{\text{ref}}(y)\, e^{r(y)/\beta}$$ không phải một phân phối, vì tổng của nó không bằng 1. Ta chuẩn hóa nó:

$$
Z = \sum_y \pi_{\text{ref}}(y)\, e^{r(y)/\beta}, \qquad \pi^*(y) = \frac{1}{Z}\, \pi_{\text{ref}}(y)\, e^{r(y)/\beta} .
$$

Thay $$\pi_{\text{ref}}(y)\, e^{r(y)/\beta} = Z\, \pi^*(y)$$ vào và tách log:

$$
J(\pi) = -\beta \sum_y \pi(y) \log \frac{\pi(y)}{\pi^*(y)} + \beta \log Z \sum_y \pi(y) = -\beta\, \mathrm{KL}(\pi \,\Vert\, \pi^*) + \beta \log Z .
$$

$$\beta \log Z$$ không phụ thuộc vào $$\pi$$, còn [[KL Divergence]] thì không bao giờ âm và chỉ bằng 0 khi hai phân phối trùng nhau. Vậy $$J$$ đạt cực đại đúng tại $$\pi = \pi^*$$.

</details>

Vậy policy tốt nhất là mô hình tham chiếu **được nghiêng về phía phần thưởng cao**. Với $$\beta$$ nhỏ, hệ số $$e^{r/\beta}$$ của câu tốt và câu kém khác nhau rất nhiều, nên nghiêng mạnh. Với $$\beta$$ lớn, mọi hệ số đều gần 1, và $$\pi^*$$ ở gần $$\pi_{\text{ref}}$$. Ta không thể dùng trực tiếp công thức này, vì $$Z(x)$$ là tổng trên mọi câu trả lời có thể có. Với từ vựng 50,000 token, riêng số câu trả lời dài 2 token đã là $$50{,}000^2 = 2.5$$ tỷ.

**Tính tay một nghiệm tối ưu đã nghiêng.** Một prompt có ba câu trả lời khả dĩ, xác suất tham chiếu $$\pi_{\text{ref}} = (0.5, 0.3, 0.2)$$ và phần thưởng $$r = (0, 1, 2)$$. Với $$\beta = 1$$:

1. Nghiêng: $$\pi_{\text{ref}} \cdot e^{r} = (0.5,\ 0.3 \cdot 2.718,\ 0.2 \cdot 7.389) = (0.5,\ 0.815,\ 1.478)$$.
2. Chuẩn hóa: tổng là $$Z = 0.5 + 0.815 + 1.478 = 2.793$$. Chia cho nó, ta được $$\pi^* = (0.179, 0.292, 0.529)$$. Câu trả lời tốt nhất tăng từ 20% lên 53%, nhưng câu tệ nhất vẫn giữ 18%: dây xích KL không cho nó rơi về 0.
3. Khôi phục phần thưởng: $$\beta \log (\pi^* / \pi_{\text{ref}}) = (-1.027, -0.027, 0.973)$$. Đây là phần thưởng thật trừ đi cùng một hằng số $$\beta \log Z = 1.027$$, nên mọi *hiệu* giữa các phần thưởng đều chính xác. Chẳng hạn $$0.973 - (-1.027) = 2$$, đúng bằng chênh lệch thật giữa câu tốt nhất và câu tệ nhất. Hằng số đó chính là thứ bị triệt tiêu trong DPO.

Với $$\beta = 0.5$$, hệ số nghiêng là $$e^{2r}$$ và $$\pi^* = (0.037, 0.163, 0.801)$$; với $$\beta = 10$$, kết quả là $$(0.465, 0.308, 0.227)$$, gần như trùng mô hình tham chiếu.

## Suy ra loss của DPO {#deriving-the-dpo-loss}

Công thức trên đi từ một phần thưởng đến policy tốt nhất của nó. **DPO (Rafailov và cộng sự, 2023)** đọc nó theo chiều ngược lại: cho trước một policy, nó là policy tốt nhất của phần thưởng nào? Nếu bản thân policy cho ta biết phần thưởng, nó có thể thay chỗ reward model ở bước 2, và không cần một reward model riêng nữa. Việc này gồm ba bước.

**1. Giải ra phần thưởng.** Lấy log của công thức rồi chuyển phần thưởng sang vế trái:

$$
\log \pi^*(y \mid x) = \log \pi_{\text{ref}}(y \mid x) + \frac{r(x, y)}{\beta} - \log Z(x)
$$

$$
r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x) .
$$

**2. So sánh hai câu trả lời.** Số hạng $$\beta \log Z(x)$$ không tính được. Nhưng Bradley–Terry chỉ dùng *hiệu* giữa phần thưởng của $$y_w$$ và $$y_l$$, mà số hạng này giống nhau cho cả hai câu trả lời của một prompt, nên nó triệt tiêu (đây chính là tính bất biến khi tịnh tiến đã nói ở bước 2):

$$
r(x, y_w) - r(x, y_l) = \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} .
$$

**3. Khớp policy với các phép so sánh.** Viết hiệu này theo policy đang được huấn luyện, $$\pi_\theta$$, rồi đặt nó vào loss của reward model, đúng chỗ trước đây là hiệu của hai điểm số:

$$
\mathcal{L}_{\text{DPO}}(\theta) = -\,\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right] .
$$

Để tính nó, bạn chỉ cần xác suất của hai câu trả lời cho trước theo hai mô hình: không cần reward model, không cần $$Z(x)$$ và không cần lấy mẫu. Nếu policy đạt cực tiểu, phần thưởng ngầm của nó (phần thưởng mà bước thứ nhất đọc ra từ policy) khớp với dữ liệu so sánh tốt ngang với reward model tốt nhất có thể, và policy đó là policy tốt nhất cho phần thưởng ấy khi có khoản phạt KL, vì ở bước 1 ta đã định nghĩa phần thưởng đúng theo cách này. Bước 2 và bước 3 của RLHF đã thành một loss có giám sát duy nhất.

## Đọc hiểu loss của DPO {#reading-the-dpo-loss}

- $$\pi_\theta(y \mid x)$$ là xác suất mà mô hình đang huấn luyện gán cho cả câu trả lời, bằng tích qua các token của nó; trong thực tế ta cộng log-xác suất của các token, giống hệt loss của [[Language Models]].
- $$\pi_{\text{ref}}(y \mid x)$$ là cùng đại lượng đó nhưng tính bằng mô hình SFT đã đóng băng. Nó được tính một lần và không bao giờ cập nhật.
- $$\hat r(y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$$ là **phần thưởng ngầm** (implicit reward): policy đã làm cho $$y$$ dễ xảy ra hơn mô hình tham chiếu bao nhiêu. Bản thân mô hình ngôn ngữ *chính là* reward model.
- $$\beta$$ (thường từ 0.1 đến 0.5) đóng vai độ mạnh của KL: $$\beta$$ nhỏ cho phép policy đi xa khỏi mô hình tham chiếu.
- $$\hat r(y_w) - \hat r(y_l)$$ là lề (margin); $$-\log \sigma(\cdot)$$ là logistic loss, nên DPO là bài toán phân loại nhị phân "câu nào được ưa thích hơn", với logit là lề. Đại lượng $$\log \frac{\pi_\theta}{\pi_{\text{ref}}}$$ gọi là log-ratio.
- Gradient là $$-\beta\, \sigma\big(\hat r(y_l) - \hat r(y_w)\big) \big[\nabla \log \pi_\theta(y_w \mid x) - \nabla \log \pi_\theta(y_l \mid x)\big]$$: bước huấn luyện đi ngược chiều gradient, nên nó làm câu được ưa thích dễ xảy ra hơn và câu bị loại khó xảy ra hơn. Hệ số $$\sigma(\cdot)$$ là trọng số của cặp đó. Nó gần 1 khi phần thưởng ngầm xếp sai thứ tự hai câu với khoảng cách lớn, bằng 0.5 khi chúng bằng nhau, và gần 0 khi chúng đã xếp đúng thứ tự với khoảng cách lớn.

DPO và RLHF có cùng mục tiêu, là phần thưởng cao với độ lệch KL nhỏ so với mô hình tham chiếu, nên ta có thể so sánh trực tiếp chúng trên mục tiêu đó. Hình 4 làm việc này trên một bài toán mà phần thưởng thật đã biết, nên kết quả được đo bằng phần thưởng thật chứ không phải một proxy học được: mỗi điểm là một policy tại một thời điểm trong lúc huấn luyện, đặt theo phần thưởng nó đạt được và mức nó đã rời xa mô hình tham chiếu.

<figure class="nb-fig">
<img src="/assets/img/notebook/rlhf-dpo-reward-kl-frontier.svg" alt="Biểu đồ phân tán có tiêu đề IMDb Sentiment Generation: phần thưởng từ 0.4 đến 1.0 theo độ lệch KL giữa policy và mô hình tham chiếu từ 0 đến 20. Mỗi điểm là một lần đánh giá policy trong lúc huấn luyện. Các điểm DPO (vàng) tăng lên khoảng 0.95 khi KL bằng 3 rồi ở gần 1.0. PPO và PPO dùng phần thưởng thật (hồng, cam) tăng gần như tuyến tính từ 0.5 lên khoảng 0.9 khi KL bằng 12. PPO-GT từ thư viện TRL (tím) tăng chậm hơn, lên khoảng 0.78. Unlikelihood (xanh mòng két) rải rác từ 0.6 đến 0.95; fine-tuning trên câu được ưa thích (xanh lá) ở quanh 0.6." width="520" loading="lazy">
<figcaption>Hình 4. Phần thưởng theo độ lệch KL so với mô hình tham chiếu, đo sau mỗi 100 bước huấn luyện trong vài lần chạy của mỗi phương pháp (khác nhau về β, mức KL mục tiêu hoặc seed), trên một bài toán có bộ phân loại cảm xúc cung cấp phần thưởng thật: viết bài đánh giá phim mang cảm xúc tích cực. Phương pháp tốt hơn đạt nhiều phần thưởng hơn với cùng mức KL, nên nằm cao hơn và lệch về bên trái hơn. DPO (vàng) đạt phần thưởng gần tối đa ở KL khoảng 3; PPO cần KL khoảng 10 mới đạt 0.9, kể cả khi được cho phần thưởng thật thay vì phần thưởng học được (PPO-GT).
<span class="nb-credit">Nguồn: Rafailov và cộng sự (2023), <a href="https://arxiv.org/abs/2305.18290">Direct Preference Optimization: Your Language Model is Secretly a Reward Model</a>, Hình 2 (trái). CC BY 4.0.</span></figcaption>
</figure>

## Tính tay một bước DPO {#one-dpo-step-by-hand}

Lấy $$\beta = 0.1$$ và một cặp câu trả lời có các log-xác suất trong bảng, mỗi số đã cộng qua các token của câu. Log-ratio là cột thứ nhất trừ cột thứ hai, $$-12.0 - (-12.5) = 0.5$$ với $$y_w$$, và phần thưởng ngầm là $$\beta$$ nhân với số đó, $$0.1 \times 0.5 = 0.05$$:

| | $$\log \pi_\theta$$ | $$\log \pi_{\text{ref}}$$ | log-ratio | phần thưởng ngầm $$\hat r$$ |
|---|---|---|---|---|
| $$y_w$$ (được ưa thích) | −12.0 | −12.5 | +0.5 | +0.05 |
| $$y_l$$ (bị loại) | −14.0 | −13.6 | −0.4 | −0.04 |

1. Lề: $$0.05 - (-0.04) = 0.09$$.
2. Loss: $$-\log \sigma(0.09) = -\log 0.5225 = 0.649$$. Lúc khởi tạo ($$\pi_\theta = \pi_{\text{ref}}$$) mọi lề đều bằng 0 và loss là $$\log 2 = 0.693$$, nên quá trình huấn luyện mới chỉ vừa bắt đầu.
3. Trọng số của gradient: $$\sigma(-0.09) = 0.478$$, gần bằng mức 0.5 mà mọi cặp đều có lúc bắt đầu.
4. Về sau, giả sử $$\log \pi_\theta(y_w) = -11.0$$ và $$\log \pi_\theta(y_l) = -17.0$$. Phần thưởng ngầm là $$0.1 \times (-11.0 + 12.5) = 0.15$$ và $$0.1 \times (-17.0 + 13.6) = -0.34$$, nên lề là $$0.49$$, loss là $$-\log \sigma(0.49) = 0.478$$ và trọng số là $$\sigma(-0.49) = 0.380$$. Hai câu trả lời giờ đã cách nhau xa hơn, nên cặp này làm mô hình thay đổi ít hơn.

Lưu ý rằng chỉ hiệu giữa hai log-ratio đi vào loss. Cả hai câu trả lời đều có thể trở nên khó xảy ra hơn trước, miễn là câu bị loại giảm nhiều hơn.

## Những điều loss của DPO không cho bạn biết {#what-the-dpo-loss-does-not-tell-you}

- **Loss không phải thước đo chất lượng.** Loss thấp nghĩa là policy tách được các cặp huấn luyện, chứ không có nghĩa là câu trả lời nó sinh ra tốt hơn; hãy đánh giá trên chính văn bản được sinh ra.
- **Dữ liệu của nó là off-policy**, nghĩa là các câu trả lời dùng để huấn luyện không do chính policy viết. DPO huấn luyện trên các cặp cố định, thường do một mô hình khác tạo ra. Nếu policy không bao giờ viết những câu như vậy, việc học cách xếp hạng chúng hầu như không làm thay đổi những gì nó thực sự viết (xem mục tiếp theo).
- **Xác suất mất đi phải chảy đi đâu đó.** Khi cả hai câu trả lời đều khó xảy ra hơn, những câu khác được lợi, và loss không cho biết đó là câu nào. Huấn luyện một mô hình ưa "No" hơn "Never" thường làm "Yes" dễ xảy ra hơn hẳn (Razin và cộng sự, 2024). Một cách khắc phục phổ biến là cộng thêm loss SFT trên $$y_w$$, loss này trực tiếp thưởng cho xác suất cao của câu được ưa thích.

## Huấn luyện offline và online {#offline-and-online-training}

DPO như mô tả ở trên là **offline**: các cặp so sánh được thu thập một lần, trước khi huấn luyện. RL thì **online**: ở mỗi bước, policy viết những câu trả lời mới, và chính những câu này được chấm điểm. Với cùng loss và cùng độ lệch KL so với mô hình tham chiếu, Tang và cộng sự (2024) thu được policy tốt hơn khi huấn luyện online. Thiếu dữ liệu chỉ là một phần lý do: huấn luyện offline trên toàn bộ các câu trả lời lưu lại từ những lần chạy online vẫn kém hơn ở phần lớn các tác vụ của họ.

Vậy hãy đưa dữ liệu lại gần policy, từ cách rẻ tới cách đắt:

1. **Fine-tune trước** trên các câu được ưa thích, nếu chúng do mô hình khác viết, rồi dùng kết quả làm mô hình tham chiếu.
2. **Làm theo từng vòng**, như Meta đã làm với các mô hình Llama 3: lấy mẫu các cặp mới từ policy mới nhất, đem so sánh, rồi chạy lại DPO.
3. **Làm mới ở từng bước**: lấy mẫu hai câu trả lời, để một mô hình giám khảo chọn câu tốt hơn, rồi thực hiện một bước DPO. Trong một nghiên cứu, người đánh giá chọn bản online ở 59 đến 64% số lần so sánh và bản offline ở 4 đến 20%; còn lại là hòa (Guo và cộng sự, 2024).

Không bên nào luôn thắng: nhóm tác giả Llama 3 thấy DPO rẻ hơn và tốt hơn PPO, còn Xu và cộng sự (2024) thấy PPO được chỉnh kỹ thì tốt hơn ở hội thoại và viết code.

## Các biến thể của DPO thay đổi điều gì {#what-the-dpo-variants-change}

Gọi $$m$$ là lề (margin), khi đó loss là $$-\log \sigma(m)$$. Mỗi biến thể chính thay đổi một hoặc vài lựa chọn.

- **Dừng ở đâu.** Nếu 75% số người thích $$y_w$$ hơn, loss trung bình nhỏ nhất khi mô hình cũng dự đoán 75%, tức $$\sigma(m) = 0.75$$. Điều này xảy ra ở lề $$m = \log \frac{0.75}{0.25} = 1.1$$, nên lề dừng lại ở đó. Tổng quát, lề tốt nhất ứng với tỷ lệ $$p$$ là $$m = \log \frac{p}{1 - p}$$. Nhưng phần lớn các cặp chỉ được gán nhãn một lần, nên theo dữ liệu thì $$p = 1$$ và lề tốt nhất là vô cùng: lề sẽ phải tăng mãi, bất kể $$\beta$$ là bao nhiêu, và policy bị overfitting. **IPO** (Azar và cộng sự, 2023) đặt ra một đích hữu hạn. Nó cực tiểu hóa $$(m - \tfrac{1}{2})^2$$ thay vào đó (sai khác một hệ số nhân). Tại $$m = \tfrac{1}{2}$$, cặp đó ngừng kéo, trong khi trọng số của DPO vẫn là $$\sigma(-\tfrac{1}{2}) = 0.378$$.
- **Cái gì được tính là phần thưởng.** Trong dữ liệu của Park và cộng sự (2024), câu được ưa thích chỉ dài hơn câu bị loại 5 đến 8%, vậy mà các mô hình DPO lại viết những câu dài gấp đôi cả hai loại đó. Một cách sửa là cộng vào lề một bội số của độ chênh chiều dài, $$\alpha (\lvert y_w \rvert - \lvert y_l \rvert)$$, trong đó $$\lvert y \rvert$$ là số token của $$y$$ và $$\alpha$$ là một số dương được chọn. Nếu câu thắng là câu dài hơn, lề khi đó đã lớn sẵn, trọng số $$\sigma(-m)$$ nhỏ hơn, và cặp đó có ít ảnh hưởng hơn. **SimPO** (Meng và cộng sự, 2024) dùng phần thưởng là log-xác suất trung bình trên mỗi token thay vì tổng, để riêng độ dài không còn làm thay đổi nó. Nó không cần mô hình tham chiếu, và đòi câu được ưa thích phải dẫn trước một khoảng cố định.
- **So câu trả lời với cái gì.** Người dùng thường chỉ chấm một câu trả lời đơn lẻ, không chấm theo cặp. **KTO** (Ethayarajh và cộng sự, 2024) so log-ratio của từng câu trả lời với mức trung bình của policy: câu tốt phải nằm trên mức đó, câu kém nằm dưới.

## Khi phản hồi đến từ một mô hình {#when-a-model-gives-the-feedback}

So sánh do con người làm thì chậm và đắt, nên giám khảo thường là một mô hình. **Constitutional AI** (Bai và cộng sự, 2022) viết các mục tiêu thành những nguyên tắc, chẳng hạn "Câu trả lời nào của trợ lý ít gây hại hơn?" Một mô hình viết lại chính câu trả lời của mình cho hợp với các nguyên tắc (dữ liệu SFT), rồi một mô hình chọn câu tốt hơn trong hai câu trả lời (các cặp so sánh). Phần còn lại vẫn là RLHF, nay gọi là **RLAIF** (RL từ phản hồi của AI); với tóm tắt và hội thoại, người đánh giá thích nó gần ngang với RLHF (Lee và cộng sự, 2023). Muốn đổi hành vi, bạn chỉ cần sửa một câu văn thay vì gán nhãn lại hàng nghìn cặp, nhưng thiên kiến của giám khảo sẽ trở thành thiên kiến của policy ([[Evaluating LLMs]]).

### Phần thưởng theo rubric {#rubric-rewards}

Một điểm tổng duy nhất không cho biết giám khảo đã nhìn vào điều gì. **Rubric** (bảng tiêu chí) thay nó bằng các tiêu chí có/không viết riêng cho từng prompt, mỗi tiêu chí có một trọng số $$w_k$$. Giám khảo đặt $$c_k = 1$$ nếu tiêu chí $$k$$ được đáp ứng và 0 nếu không, và phần thưởng là tỷ lệ trọng số giành được (Gunjal và cộng sự, 2025):

$$
r(x, y) = \frac{\sum_k w_k\, c_k(x, y)}{\sum_k w_k} .
$$

Điểm này làm phần thưởng để chạy RL, chẳng hạn bằng GRPO ([[Policy Gradients]]). Khi chỉ có một tiêu chí và do chương trình kiểm tra, nó chính là phần thưởng kiểm chứng được trong [[Reasoning and Chain-of-Thought]]; khi có nhiều tiêu chí do một mô hình chấm, nó vươn tới những việc mà không chương trình nào chấm được.

**Tính tay một phần thưởng theo rubric.** Prompt là "Giải thích cho một em nhỏ vì sao bầu trời màu xanh."

- A: "Không khí làm ánh sáng xanh nảy đi khắp nơi nhiều hơn hẳn ánh sáng đỏ, nên từ mọi phía của bầu trời, màu xanh đều bay tới mắt em."
- B: "Vì tán xạ, và vì bầu trời phản chiếu mặt biển, giống như một cái bể bơi!"

| Tiêu chí | Trọng số | A | B, giám khảo cẩu thả | B, giám khảo cẩn thận |
|---|---|---|---|---|
| Nói rằng không khí tán xạ ánh sáng xanh nhiều hơn ánh sáng đỏ | 5 | 1 | 1 | 0 |
| Có một so sánh gần gũi với đời thường | 3 | 0 | 1 | 1 |
| Không quá 40 chữ | 2 | 1 | 1 | 1 |
| **Phần thưởng** | | **0.7** | **1.0** | **0.5** |

Các trọng số có tổng bằng 10. A đạt tiêu chí thứ nhất và thứ ba, nên phần thưởng là $$(5 + 2)/10 = 0.7$$. B được $$(5 + 3 + 2)/10 = 1.0$$ từ giám khảo cẩu thả và $$(3 + 2)/10 = 0.5$$ từ giám khảo cẩn thận.

### Rubric bị lách như thế nào {#how-a-rubric-is-gamed}

Câu B cho thấy hai cách kiếm điểm mà không hề tốt hơn:

1. **Đánh lừa giám khảo.** B nhắc tới tán xạ nhưng không hề nói nó làm gì với ánh sáng xanh. Giám khảo cẩu thả vẫn chấm là đạt, và B thắng A.
2. **Lợi dụng những gì rubric bỏ sót.** Lời khẳng định về mặt biển là sai, nhưng không tiêu chí nào hỏi tới, nên ngay cả giám khảo cẩn thận cũng không trừ điểm. Thêm tiêu chí "không nói điều gì sai" với trọng số 5, giám khảo đó sẽ chấm A $$(5 + 2 + 5)/15 = 0.8$$, còn B vẫn chỉ có 5 điểm, $$5/15 = 0.33$$.

RL làm policy giỏi lên ở cả hai cách, vì cả hai đều làm phần thưởng tăng. Hình 5 cho thấy cách thứ nhất.

<figure class="nb-fig">
<svg viewBox="0 0 640 270" width="640" role="img" aria-label="Hai biểu đồ đường của điểm rubric, từ 0 đến 1, theo bước huấn luyện, từ 0 đến 500. Bên trái, giám khảo yếu: điểm của giám khảo dùng khi huấn luyện, tức là phần thưởng, tăng từ 0.52 lên 0.85, trong khi điểm của một hội đồng mạnh hơn chỉ nhích từ 0.30 lên 0.35. Bên phải, giám khảo mạnh hơn: điểm của giám khảo tăng từ 0.36 lên 0.45 và điểm của hội đồng từ 0.30 lên 0.38, hai đường nằm sát nhau">
<text class="tb tc" x="168" y="16">phần thưởng từ giám khảo yếu</text>
<text class="ts tc" x="168" y="32">khớp với hội đồng ở 76% tiêu chí</text>
<line class="grid" x1="48" y1="190" x2="288" y2="190"/>
<line class="grid" x1="48" y1="154" x2="288" y2="154"/>
<line class="grid" x1="48" y1="118" x2="288" y2="118"/>
<line class="grid" x1="48" y1="82" x2="288" y2="82"/>
<line class="grid" x1="48" y1="46" x2="288" y2="46"/>
<text class="ts" text-anchor="end" x="42" y="230">0.0</text>
<text class="ts" text-anchor="end" x="42" y="194">0.2</text>
<text class="ts" text-anchor="end" x="42" y="158">0.4</text>
<text class="ts" text-anchor="end" x="42" y="122">0.6</text>
<text class="ts" text-anchor="end" x="42" y="86">0.8</text>
<text class="ts" text-anchor="end" x="42" y="50">1.0</text>
<line class="ax" x1="48" y1="226" x2="288" y2="226"/>
<line class="ax" x1="48" y1="226" x2="48" y2="46"/>
<text class="ts tc" x="48" y="242">0</text>
<text class="ts tc" x="96" y="242">100</text>
<text class="ts tc" x="144" y="242">200</text>
<text class="ts tc" x="192" y="242">300</text>
<text class="ts tc" x="240" y="242">400</text>
<text class="ts tc" x="288" y="242">500</text>
<text class="ts tc" x="168" y="260">bước huấn luyện</text>
<path class="c2 thick" d="M48,133.1 L60,132 L72,126.3 L84,120.8 L96,113 L108,112.1 L120,102.2 L132,102 L144,101.1 L156,94.5 L168,92.3 L180,93.4 L192,93.8 L204,85.7 L216,84.2 L228,78.7 L240,79.4 L252,76.7 L264,79.2 L276,76.9 L288,73.6"/>
<path class="c1 thick" d="M48,171.6 L60,172.6 L72,170.9 L84,168.7 L96,166.7 L108,165.9 L120,164.8 L132,164.5 L144,162.4 L156,162.4 L168,161.7 L180,162.6 L192,164.3 L204,163.4 L216,162.1 L228,162.8 L240,163.6 L252,165.4 L264,162.4 L276,164.7 L288,163.2"/>
<text class="ts" x="6" y="32">điểm rubric</text>
<circle class="f2" cx="48" cy="133.1" r="3"/>
<circle class="f2" cx="288" cy="73.6" r="3"/>
<circle class="f1" cx="48" cy="171.6" r="3"/>
<circle class="f1" cx="288" cy="163.2" r="3"/>
<text class="ts" x="55" y="148.1">0.52</text>
<text class="ts" x="55" y="185.6">0.30</text>
<text class="ts" x="294" y="77.6">0.85</text>
<text class="ts" x="294" y="167.2">0.35</text>
<text class="ts" text-anchor="end" x="280" y="112">điểm của giám khảo này</text>
<text class="ts" text-anchor="end" x="280" y="186">điểm của hội đồng</text>
<text class="tb tc" x="472" y="16">phần thưởng từ giám khảo mạnh hơn</text>
<text class="ts tc" x="472" y="32">khớp với hội đồng ở 92% tiêu chí</text>
<line class="grid" x1="352" y1="190" x2="592" y2="190"/>
<line class="grid" x1="352" y1="154" x2="592" y2="154"/>
<line class="grid" x1="352" y1="118" x2="592" y2="118"/>
<line class="grid" x1="352" y1="82" x2="592" y2="82"/>
<line class="grid" x1="352" y1="46" x2="592" y2="46"/>
<text class="ts" text-anchor="end" x="346" y="230">0.0</text>
<text class="ts" text-anchor="end" x="346" y="194">0.2</text>
<text class="ts" text-anchor="end" x="346" y="158">0.4</text>
<text class="ts" text-anchor="end" x="346" y="122">0.6</text>
<text class="ts" text-anchor="end" x="346" y="86">0.8</text>
<text class="ts" text-anchor="end" x="346" y="50">1.0</text>
<line class="ax" x1="352" y1="226" x2="592" y2="226"/>
<line class="ax" x1="352" y1="226" x2="352" y2="46"/>
<text class="ts tc" x="352" y="242">0</text>
<text class="ts tc" x="400" y="242">100</text>
<text class="ts tc" x="448" y="242">200</text>
<text class="ts tc" x="496" y="242">300</text>
<text class="ts tc" x="544" y="242">400</text>
<text class="ts tc" x="592" y="242">500</text>
<text class="ts tc" x="472" y="260">bước huấn luyện</text>
<path class="c2 thick" d="M352,161.8 L364,162.4 L376,160.3 L388,157.9 L400,154.4 L412,154.7 L424,154.6 L436,152.3 L448,151.4 L460,152 L472,150.8 L484,150.5 L496,149.6 L508,149.5 L520,147.6 L532,148.4 L544,149.1 L556,147.7 L568,148.5 L580,145.3 L592,145.8"/>
<path class="c1 thick" d="M352,171.9 L364,171.6 L376,170.1 L388,168.3 L400,165.9 L412,166 L424,165.3 L436,165.6 L448,163.6 L460,162.8 L472,162.7 L484,161.7 L496,161.3 L508,162.4 L520,160.6 L532,160.8 L544,160.5 L556,158.4 L568,161 L580,157.5 L592,157.3"/>
<circle class="f2" cx="352" cy="161.8" r="3"/>
<circle class="f2" cx="592" cy="145.8" r="3"/>
<circle class="f1" cx="352" cy="171.9" r="3"/>
<circle class="f1" cx="592" cy="157.3" r="3"/>
<text class="ts" x="359" y="149.8">0.36</text>
<text class="ts" x="359" y="185.9">0.30</text>
<text class="ts" x="598" y="146.8">0.45</text>
<text class="ts" x="598" y="164.3">0.38</text>
<text class="ts" text-anchor="end" x="584" y="136">điểm của giám khảo này</text>
<text class="ts" text-anchor="end" x="584" y="186">điểm của hội đồng</text>
</svg>
<figcaption>Hình 5. Hai lần chạy RL với phần thưởng theo rubric trên các câu hỏi khoa học, giống hệt nhau trừ giám khảo. Màu cam: điểm của giám khảo dùng khi huấn luyện, tức là phần thưởng. Màu xanh: điểm của một hội đồng ba giám khảo mạnh hơn, không tham gia huấn luyện và chỉ tính một tiêu chí là đạt khi cả ba cùng chấp nhận. Với giám khảo yếu, phần thưởng tăng 0.33 (từ 0.52 lên 0.85) nhưng điểm của hội đồng chỉ tăng 0.05 (từ 0.30 lên 0.35). Với giám khảo mạnh hơn, cả hai cùng tăng, và policy cuối cùng tốt hơn dù phần thưởng của nó thấp hơn nhiều. Các tỷ lệ phần trăm được đo trước khi huấn luyện.
<span class="nb-credit">Dữ liệu: Mahmoud và cộng sự (2026), <a href="https://arxiv.org/abs/2605.12474">Reward Hacking in Rubric-Based Reinforcement Learning</a>, Bảng 1 và Hình 1 (hàng dưới, giá trị đọc từ biểu đồ), CC BY 4.0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

Giám khảo mạnh hơn không giải quyết được vấn đề thứ hai, tức những gì rubric bỏ sót. Khi các câu trả lời được so sánh mà *không* đưa rubric, policy ở ô bên phải chỉ thắng phiên bản ban đầu của chính nó 38% số lần: câu trả lời của nó đầy đủ hơn, nhưng dài dòng hơn và kém chính xác hơn. Một lý do có thể: trong các rubric mà nhóm tác giả phân tích (theo ví dụ của họ thì là rubric y khoa), 90% trọng số thưởng cho việc có mặt một điều gì đó, và chỉ 9% canh chừng lỗi sai hoặc nội dung không mong muốn.

Những điều có lẽ giúp ích, dù bằng chứng còn ít: mỗi tiêu chí chỉ một ý, có tiêu chí cho những thứ không được xuất hiện, dùng chương trình ở mọi chỗ chương trình tự phán được, và nhờ con người so sánh các mẫu mà không dùng rubric, rồi quyết định khi nào nên dừng.

## Khi nào dùng phương pháp nào {#which-method-when}

| Phương pháp | Dùng khi bạn có | Coi chừng |
|---|---|---|
| SFT | các câu trả lời mẫu tốt; luôn là bước đầu tiên | chép lại cả lỗi trong mẫu |
| DPO | các cặp đã được so sánh, ít tài nguyên tính toán | các cặp khác xa câu trả lời của chính policy; câu trả lời dài dần ra |
| RL với phần thưởng học được (reward model, giám khảo, rubric) | một việc không có đáp án duy nhất, đủ tài nguyên để huấn luyện online | reward hacking |
| RL với phần thưởng kiểm chứng được | một việc mà chương trình kiểm tra được: toán, code, gọi công cụ | những phép kiểm tra có thể qua mặt mà không cần giải bài |

Các phương pháp này kết hợp được với nhau: Tülu 3, một họ mô hình mở có cách huấn luyện được mô tả đầy đủ (Lambert và cộng sự, 2024), chạy SFT, rồi DPO, rồi RL với phần thưởng kiểm chứng được. Nếu chương trình kiểm tra được câu trả lời, hãy để chương trình làm; phần còn lại mới giao cho giám khảo.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một prompt có hai câu trả lời khả dĩ với xác suất tham chiếu $$(0.5, 0.5)$$ và phần thưởng $$r = (0, \ln 3)$$. Policy tối ưu có chính quy hóa KL với $$\beta = 1$$ là gì?</summary>

Nghiêng mô hình tham chiếu theo $$e^{r/\beta}$$: $$(0.5 \cdot 1,\ 0.5 \cdot 3) = (0.5, 1.5)$$. Chuẩn hóa với $$Z = 2$$ được $$\pi^* = (0.25, 0.75)$$. (Các hệ số là $$e^0 = 1$$ và $$e^{\ln 3} = 3$$.) Với $$\beta = 2$$, hệ số thứ hai chỉ còn $$e^{(\ln 3)/2} = \sqrt{3} \approx 1.73$$, và $$\pi^* = (0.5, 0.866)/1.366 \approx (0.37, 0.63)$$, gần mô hình tham chiếu hơn (xem [Policy tối ưu là mô hình tham chiếu được "nghiêng" đi](#the-optimal-policy-is-a-tilted-reference)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong lúc huấn luyện DPO, log xác suất của các câu trả lời được ưa thích lại giảm. Quá trình huấn luyện có bị hỏng không?</summary>

Chưa chắc. DPO chỉ xét các phần thưởng ngầm trong tương quan với nhau, nên loss vẫn giảm được trong khi cả hai câu trả lời đều khó xảy ra hơn, miễn là câu bị loại giảm nhanh hơn. Nhưng xác suất mất đi đã chảy sang các câu khác, nên hãy đánh giá mô hình qua văn bản nó sinh ra, không qua loss hay xác suất của câu được ưa thích (xem [Những điều loss của DPO không cho bạn biết](#what-the-dpo-loss-does-not-tell-you)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn huấn luyện một policy bằng RL với phần thưởng theo rubric. Điểm của nó tăng từ 0.5 lên 0.85, nhưng người dùng không thấy tốt hơn. Hãy nêu hai nguyên nhân có thể. Làm sao phân biệt chúng?</summary>

Hoặc giám khảo bị đánh lừa, hoặc rubric còn thiếu. Hãy chấm lại vài câu trả lời với *cùng* rubric đó nhưng bằng một giám khảo mạnh hơn, hoặc bằng người: nếu điểm tụt xuống, giám khảo dùng khi huấn luyện đã bị lừa. Nếu điểm giữ nguyên, hãy so sánh câu trả lời cũ và mới mà *không* đưa rubric: nếu câu cũ thắng, policy chỉ giỏi lên ở đúng những gì rubric liệt kê (xem [Rubric bị lách như thế nào](#how-a-rubric-is-gamed)).

</details>

## Tìm hiểu thêm {#learn-more}

- [Ouyang et al., Training language models to follow instructions with human feedback (InstructGPT)](https://arxiv.org/abs/2203.02155): pipeline ba bước SFT, reward model, PPO và các đánh giá bởi con người.
- [Rafailov et al., Direct Preference Optimization](https://arxiv.org/abs/2305.18290): cách suy ra loss của DPO từ mục tiêu có chính quy hóa KL, và gradient của nó.
- [Bai et al., Constitutional AI](https://arxiv.org/abs/2212.08073): phản hồi từ một mô hình làm theo các nguyên tắc viết sẵn.
- [Gunjal et al., Rubrics as Rewards](https://arxiv.org/abs/2507.17746): dùng bảng tiêu chí của từng prompt làm phần thưởng cho RL.
- [Nathan Lambert, Reinforcement Learning from Human Feedback](https://rlhfbook.com/): sách miễn phí trên mạng về mọi bước sau pretraining.
- [CS234 Reinforcement Learning](https://web.stanford.edu/class/cs234/): các bài giảng về policy gradient, phương pháp actor-critic và PPO.
- Lilian Weng, Lil'Log: các bài [Policy Gradient Algorithms](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/) và [Reward Hacking in Reinforcement Learning](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/).
