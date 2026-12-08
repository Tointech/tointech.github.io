---
title: RLHF and DPO
status: leaf
updated: 2026-12-06
order: 7
tags: [llms, alignment]
aliases: [RLHF, DPO, Preference Optimization]
---
> **Vì sao quan trọng?** Supervised fine-tuning (SFT) dạy mô hình bắt chước những câu trả lời tốt, nhưng "hữu ích, trung thực, vô hại" thì dễ *đánh giá* hơn là viết ra thành quy tắc. Con người có thể so sánh hai câu trả lời và nói câu nào tốt hơn. Preference optimization (tối ưu theo đánh giá ưa thích của con người) biến những phép so sánh đó thành tín hiệu huấn luyện: RLHF làm việc này qua một reward model học được cộng với reinforcement learning (học tăng cường), còn DPO chỉ cần một hàm loss duy nhất giống bài toán phân loại. Đây chính là bước đã biến GPT-3 thành một trợ lý.

**Cần biết trước:** [[Fine-Tuning and LoRA]] · [[Policy Gradients]] · [[Logistic Regression]] · [[Cross-Entropy and KL Divergence]] · [[Maximum Likelihood Estimation]] · [[Decoding and Sampling]]<br>**Đọc tiếp:** [[Reasoning and Chain-of-Thought]] · [[LLM Agents and Tool Use]] · [[Knowledge Distillation]]
{: .nb-path}

## Đánh giá dễ hơn viết {#judging-is-easier-than-writing}
Hãy hình dung việc dạy một chú chó bằng phần thưởng thay vì làm mẫu cho nó xem. Trước hết, cần biết hành động nào đáng được thưởng: đưa cho con người các cặp câu trả lời cho cùng một prompt, hỏi họ thích câu nào hơn, rồi huấn luyện một **reward model** (mô hình phần thưởng) chấm điểm câu trả lời giống như cách họ chấm. Sau đó cho mô hình tập luyện: nó sinh câu trả lời, reward model chấm điểm, và [[Policy Gradients|reinforcement learning]] làm cho những câu trả lời điểm cao dễ được sinh ra hơn. Một sợi dây xích giữ cho mô hình không trôi quá xa khỏi mô hình SFT; nếu không, nó sẽ tìm ra những đoạn văn kỳ quặc để lừa reward model.

Phát hiện then chốt của DPO là sợi dây xích và phần thưởng gắn chặt với nhau về mặt toán học, nên có thể bỏ qua cả reward model lẫn vòng lặp RL: ta tăng trực tiếp xác suất của câu trả lời được ưa thích so với câu bị loại.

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
<figcaption>Hình 1. Cả hai phương pháp đều xuất phát từ mô hình SFT và dùng cùng những phép so sánh của con người. RLHF trước hết huấn luyện một reward model, rồi chạy PPO với lấy mẫu và một số hạng phạt KL so với mô hình tham chiếu; DPO dùng thẳng các cặp so sánh trong một loss có giám sát duy nhất, với mốc neo KL ngầm định chính là mô hình SFT.</figcaption>
</figure>

Lợi ích có thể rất lớn. Trong InstructGPT (Ouyang và cộng sự, 2022), người đánh giá thích câu trả lời của một mô hình 1.3 tỷ tham số được huấn luyện theo cách này hơn câu trả lời của GPT-3 với 175 tỷ tham số (Hình 2).

<figure class="nb-fig">
<img src="/assets/img/notebook/rlhf-dpo-instructgpt-win-rate.svg" alt="Trục tung là tỷ lệ thắng so với mô hình SFT 175B, trục hoành là kích thước mô hình 1.3B, 6B và 175B, có thanh sai số. Hai đường PPO-ptx và PPO nằm cao nhất, từ khoảng 0.52 ở 1.3B lên 0.63 đến 0.66 ở 175B; SFT tăng từ 0.35 lên 0.5; GPT có prompt tăng từ 0.23 lên 0.41; GPT gốc từ 0.14 lên 0.24. Một đường ngang màu xám đánh dấu mức 0.5." width="560" loading="lazy">
<figcaption>Hình 2. Tần suất người đánh giá thích câu trả lời của từng mô hình hơn câu trả lời của mô hình SFT 175B, trên các prompt gửi tới OpenAI API. Supervised fine-tuning (xanh lá) đã vượt các mô hình GPT-3 gốc (xanh dương), và RL từ phản hồi của con người (PPO, cam; PPO-ptx, đỏ, có trộn thêm dữ liệu pretraining) còn tốt hơn nữa: ngay cả với 1.3 tỷ tham số, các mô hình RLHF vẫn thắng mô hình SFT 175B nhỉnh hơn một nửa số lần.
<span class="nb-credit">Nguồn: Ouyang và cộng sự (2022), <a href="https://arxiv.org/abs/2203.02155">Training language models to follow instructions with human feedback</a>, Hình 1.</span></figcaption>
</figure>

## Bước 1: supervised fine-tuning {#step-1-supervised-fine-tuning}
Fine-tune mô hình đã pretrain trên các câu trả lời mẫu ([[Fine-Tuning and LoRA]]). Gọi kết quả là $$\pi_{\text{ref}}$$.

## Bước 2: một reward model học từ các phép so sánh {#step-2-a-reward-model-from-comparisons}
Dữ liệu: các prompt $$x$$, mỗi prompt có một câu trả lời được ưa thích $$y_w$$ ("win", thắng) và một câu bị loại $$y_l$$ ("lose", thua). Ta muốn có một điểm số vô hướng $$r(x, y)$$, nhưng con người chỉ cho ta các phép so sánh. Mô hình **Bradley–Terry** nối hai thứ này với nhau. Gán cho mỗi câu trả lời một "sức mạnh" $$e^{r}$$ và cho rằng một câu trả lời thắng với xác suất tỷ lệ với sức mạnh của nó:

$$
P(y_w \succ y_l \mid x) = \frac{e^{r(x, y_w)}}{e^{r(x, y_w)} + e^{r(x, y_l)}} = \frac{1}{1 + e^{-(r(x, y_w) - r(x, y_l))}} = \sigma\big(r(x, y_w) - r(x, y_l)\big) .
$$

(Bước ở giữa chia cả tử và mẫu cho $$e^{r(x, y_w)}$$.) Chỉ *hiệu* giữa các phần thưởng là quan trọng, nên phần thưởng chỉ xác định sai khác một hằng số với mỗi prompt: cộng $$c(x)$$ vào mọi câu trả lời của prompt $$x$$ không làm thay đổi gì. Hãy nhớ điều này; chính nó làm cho DPO khả thi.

Reward model $$r_\phi$$ (thường là chính mô hình SFT, nhưng thay đầu ra trên bộ từ vựng bằng một đầu ra vô hướng) được huấn luyện bằng [[Maximum Likelihood Estimation|ước lượng hợp lý cực đại]] trên các phép so sánh, tức là [[Logistic Regression]] trên hiệu các điểm số:

$$
\mathcal{L}_{\text{RM}}(\phi) = -\,\mathbb{E}_{(x, y_w, y_l)} \Big[ \log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big) \Big] .
$$

Ví dụ, nếu với một cặp, reward model cho $$r(x, y_w) = 1.2$$ và $$r(x, y_l) = 0.4$$, thì xác suất ưa thích dự đoán là $$\sigma(0.8) = 0.690$$ và loss là $$-\log 0.690 = 0.371$$. Nếu hai điểm bằng nhau, loss sẽ là $$\log 2 = 0.693$$, tức là đoán như tung đồng xu.

## Bước 3: RL với sợi dây xích KL {#step-3-rl-with-a-kl-leash}
Tối đa hóa phần thưởng nhưng vẫn ở gần mô hình tham chiếu:

$$
\max_{\pi_\theta}\ \mathbb{E}_{x,\ y \sim \pi_\theta(\cdot \mid x)} \big[ r_\phi(x, y) \big] - \beta\, \mathrm{KL}\big(\pi_\theta(\cdot \mid x) \,\big\Vert\, \pi_{\text{ref}}(\cdot \mid x)\big) .
$$

Vì sao cần số hạng KL: reward model được huấn luyện trên những câu trả lời trông giống câu trả lời của mô hình SFT, và nó chỉ đáng tin trong vùng đó. Không có dây xích, policy sẽ trôi tới những đoạn văn mà reward model chưa từng thấy và tình cờ chấm quá cao (reward hacking), đồng thời co cụm vào một vài câu trả lời điểm cao. $$\beta$$ đặt ra "tỷ giá": một đơn vị phần thưởng đáng giá bao nhiêu nat độ lệch.

Gao và cộng sự (2022) đã đo trực tiếp hiện tượng trôi này (Hình 3). Họ dùng một reward model "chuẩn vàng" (gold) cỡ lớn thay cho người gán nhãn, huấn luyện các reward model đại diện (proxy) nhỏ hơn trên nhãn của nó, rồi tối ưu một policy theo từng proxy. Điểm proxy cứ tăng mãi theo độ lệch KL so với policy ban đầu, trong khi điểm gold đạt đỉnh rồi giảm: qua điểm đó, policy đang khai thác lỗi của proxy. Proxy reward model càng lớn thì đạt đỉnh càng muộn và càng cao.

<figure class="nb-fig">
<img src="/assets/img/notebook/rlhf-dpo-reward-overoptimization.png" alt="Điểm của reward model theo khoảng cách KL giữa policy đã tinh chỉnh bằng RL và policy ban đầu, từ 0 đến 100 trên trục chia theo căn bậc hai, với các proxy reward model từ 3M đến 3B tham số. Các đường nét đứt mờ là điểm proxy, tăng đều vượt quá 1.4. Các đường liền là điểm gold, tăng lên, đạt đỉnh rồi giảm: đường 3M đạt đỉnh gần 0.6 ở KL khoảng 15 và giảm về 0 gần 95; đường 3B tăng lên khoảng 1.1 và vẫn đi ngang ở KL 85. Các đường mảnh là dạng hàm được khớp." width="600" loading="lazy">
<figcaption>Hình 3. Tối ưu phần thưởng quá mức trong RL. Mỗi màu là một proxy reward model có kích thước khác nhau (3M đến 3B tham số); đường nét đứt là điểm mà chính proxy chấm cho policy, đường liền là điểm từ gold reward model, đóng vai sự ưa thích thật. Trục hoành, độ lệch KL so với policy ban đầu, được vẽ theo thang căn bậc hai. Tối ưu proxy vượt quá đỉnh của đường liền tương ứng sẽ khiến policy thực sự tệ đi, và số hạng phạt KL có mặt chính là để ngăn điều này.
<span class="nb-credit">Nguồn: Gao và cộng sự (2022), <a href="https://arxiv.org/abs/2210.10760">Scaling Laws for Reward Model Overoptimization</a>, Hình 1(b).</span></figcaption>
</figure>

Mỗi token là một hành động, cả câu trả lời là một episode, và PPO (một phương pháp [[Policy Gradients|policy gradient]] có clipping, tức cắt ngưỡng bước cập nhật) lo phần tối ưu. Trong thực tế, KL được áp dụng theo từng token, dưới dạng một số hạng phạt $$-\beta \log \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\text{ref}}(y_t \mid x, y_{<t})}$$ trên mỗi token được lấy mẫu, còn điểm của reward model được cộng vào ở token cuối cùng. Cách này chạy được, nhưng cần bốn mô hình trong bộ nhớ (policy, mô hình tham chiếu, reward model, value function), phải lấy mẫu ngay trong vòng lặp huấn luyện, và phải chỉnh siêu tham số rất cẩn thận.

Ngay cả khi có dây xích, **reward hacking** vẫn là kiểu thất bại chính: policy khai thác lỗi của reward model (câu trả lời dài hơn, nịnh người dùng, giọng điệu tự tin). Số hạng phạt KL, một reward model giữ riêng để kiểm tra và các biện pháp kiểm soát độ dài là những cách phòng thủ thường dùng.

PPO với số hạng phạt KL là thuật toán tối ưu kinh điển của RLHF ([[Policy Gradients]]); GRPO và các biến thể khác bỏ đi mạng value (value network).

## Policy tối ưu là mô hình tham chiếu được "nghiêng" đi {#the-optimal-policy-is-a-tilted-reference}
DPO bắt đầu từ một sự thật về bước 3: với một phần thưởng $$r$$ cố định, policy tốt nhất có công thức dạng đóng. Cố định một prompt $$x$$ (bỏ khỏi ký hiệu cho gọn) và viết mục tiêu thành tổng trên mọi câu trả lời có thể có $$y$$:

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

$$\beta \log Z$$ không phụ thuộc vào $$\pi$$, còn [[KL Divergence]] thì không bao giờ âm và chỉ bằng 0 khi hai phân phối trùng nhau. Vậy $$J$$ đạt cực đại đúng tại $$\pi = \pi^*$$:

$$
\pi^*(y \mid x) = \frac{1}{Z(x)}\, \pi_{\text{ref}}(y \mid x)\, \exp\big(r(x, y) / \beta\big) .
$$

Nói cách khác: **lấy mô hình tham chiếu rồi nghiêng nó về phía phần thưởng cao**, bằng cách nhân xác suất của mỗi câu trả lời với $$e^{r/\beta}$$. $$\beta$$ nhỏ thì nghiêng mạnh; $$\beta$$ lớn thì gần như không rời khỏi $$\pi_{\text{ref}}$$. Ta không thể dùng trực tiếp công thức này, vì $$Z(x)$$ là tổng trên mọi câu trả lời có thể có, một tập lớn khủng khiếp.

**Tính tay một nghiệm tối ưu đã nghiêng.** Một prompt có ba câu trả lời khả dĩ, xác suất tham chiếu $$\pi_{\text{ref}} = (0.5, 0.3, 0.2)$$ và phần thưởng $$r = (0, 1, 2)$$. Với $$\beta = 1$$:

1. Nghiêng: $$\pi_{\text{ref}} \cdot e^{r} = (0.5,\ 0.3 \cdot 2.718,\ 0.2 \cdot 7.389) = (0.5,\ 0.815,\ 1.478)$$.
2. Chuẩn hóa: $$Z = 2.793$$, nên $$\pi^* = (0.179, 0.292, 0.529)$$. Câu trả lời tốt nhất tăng từ 20% lên 53%, nhưng câu tệ nhất vẫn giữ 18%: dây xích KL không cho nó rơi về 0.
3. Khôi phục phần thưởng: $$\beta \log (\pi^* / \pi_{\text{ref}}) = (-1.027, -0.027, 0.973)$$. Đây là phần thưởng thật trừ đi cùng một hằng số $$\beta \log Z = 1.027$$, nên mọi *hiệu* giữa các phần thưởng đều chính xác. Hằng số đó chính là thứ bị triệt tiêu trong DPO.

Với $$\beta = 0.5$$, hệ số nghiêng là $$e^{2r}$$ và $$\pi^* = (0.037, 0.163, 0.801)$$; với $$\beta = 10$$, kết quả là $$(0.465, 0.308, 0.227)$$, gần như trùng mô hình tham chiếu.

## Suy ra loss của DPO {#deriving-the-dpo-loss}
**DPO (Rafailov và cộng sự, 2023)** đảo ngược công thức trên. Lấy log rồi giải ra phần thưởng:

$$
\log \pi^*(y \mid x) = \log \pi_{\text{ref}}(y \mid x) + \frac{r(x, y)}{\beta} - \log Z(x)
$$

$$
r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x) .
$$

Mỗi hàm phần thưởng ứng với một policy tối ưu, và dòng trên cho ta lấy lại phần thưởng từ policy. Giờ thay nó vào Bradley–Terry. Số hạng khó tính $$\beta \log Z(x)$$ là một hằng số theo từng prompt, giống nhau cho $$y_w$$ và $$y_l$$, nên nó triệt tiêu khi lấy hiệu (đây chính là tính bất biến khi tịnh tiến đã nói ở bước 2):

$$
r(x, y_w) - r(x, y_l) = \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} .
$$

Cuối cùng, thay vì huấn luyện một reward model rồi mới đi tìm policy tối ưu của nó, ta tham số hóa trực tiếp policy thành $$\pi_\theta$$ và huấn luyện nó bằng ước lượng hợp lý cực đại trên dữ liệu so sánh ưa thích (preference data), y hệt loss của reward model nhưng lấy hiệu này làm logit:

$$
\mathcal{L}_{\text{DPO}}(\theta) = -\,\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right] .
$$

Nếu policy đạt cực tiểu, phần thưởng ngầm của nó khớp với preference data tốt ngang với reward model tốt nhất có thể, và theo cách xây dựng, policy đó chính là nghiệm tối ưu có chính quy hóa KL cho phần thưởng ấy. Bước 2 và bước 3 đã gộp lại thành một loss có giám sát duy nhất.

## Đọc hiểu loss của DPO {#reading-the-dpo-loss}
- $$\pi_\theta(y \mid x)$$ là xác suất mà mô hình đang huấn luyện gán cho cả câu trả lời, bằng tích qua các token của nó; trong thực tế ta cộng log-xác suất của các token, giống hệt loss của [[Language Models]].
- $$\pi_{\text{ref}}(y \mid x)$$ là cùng đại lượng đó nhưng tính bằng mô hình SFT đã đóng băng. Nó được tính một lần và không bao giờ cập nhật.
- $$\hat r(y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$$ là **phần thưởng ngầm** (implicit reward): policy đã làm cho $$y$$ dễ xảy ra hơn mô hình tham chiếu bao nhiêu. Bản thân mô hình ngôn ngữ *chính là* reward model.
- $$\beta$$ (thường từ 0.1 đến 0.5) đóng vai độ mạnh của KL: $$\beta$$ nhỏ cho phép policy đi xa khỏi mô hình tham chiếu.
- $$\hat r(y_w) - \hat r(y_l)$$ là biên (margin); $$-\log \sigma(\cdot)$$ là logistic loss, nên DPO là bài toán phân loại nhị phân "câu nào được ưa thích hơn", với logit là các log-ratio của policy.
- Gradient là $$-\beta\, \sigma\big(\hat r(y_l) - \hat r(y_w)\big) \big[\nabla \log \pi_\theta(y_w \mid x) - \nabla \log \pi_\theta(y_l \mid x)\big]$$: đẩy câu thắng lên, kéo câu thua xuống, với trọng số tùy theo phần thưởng ngầm hiện tại đang sai đến mức nào.

Vì DPO và RLHF tối ưu cùng một mục tiêu có chính quy hóa KL, ta có thể so sánh trực tiếp chúng trên mục tiêu đó. Hình 4 làm việc này trên một bài toán mà phần thưởng thật đã biết, nên kết quả được đo bằng phần thưởng thật chứ không phải một proxy học được: mỗi điểm là một lần huấn luyện, đặt theo phần thưởng nó đạt được và mức nó đã rời xa mô hình tham chiếu.

<figure class="nb-fig">
<img src="/assets/img/notebook/rlhf-dpo-reward-kl-frontier.svg" alt="Biểu đồ phân tán có tiêu đề IMDb Sentiment Generation: phần thưởng từ 0.4 đến 1.0 theo độ lệch KL giữa policy và mô hình tham chiếu từ 0 đến 20. Mỗi điểm là một lần chạy. Các điểm DPO (vàng) tăng lên khoảng 0.98 khi KL bằng 3 và ở gần 1.0. PPO và PPO dùng phần thưởng thật (hồng, cam) tăng gần như tuyến tính từ 0.5 lên khoảng 0.9 khi KL bằng 12. PPO-GT từ thư viện TRL (tím) tăng chậm hơn, lên khoảng 0.78. Unlikelihood (xanh mòng két) rải rác từ 0.6 đến 0.95; fine-tuning trên câu được ưa thích (xanh lá) ở quanh 0.6." width="520" loading="lazy">
<figcaption>Hình 4. Phần thưởng theo độ lệch KL so với mô hình tham chiếu, cho nhiều lần chạy của mỗi phương pháp (khác nhau về β, learning rate và seed), trên một bài toán có bộ phân loại cảm xúc cung cấp phần thưởng thật: viết bài đánh giá phim mang cảm xúc tích cực. Phương pháp tốt hơn đạt nhiều phần thưởng hơn với cùng mức KL, nên nằm cao hơn và lệch về bên trái hơn. DPO (vàng) đạt phần thưởng gần tối đa ở KL khoảng 3; PPO cần KL khoảng 10 mới đạt 0.9, kể cả khi được cho phần thưởng thật thay vì phần thưởng học được (PPO-GT).
<span class="nb-credit">Nguồn: Rafailov và cộng sự (2023), <a href="https://arxiv.org/abs/2305.18290">Direct Preference Optimization: Your Language Model is Secretly a Reward Model</a>, Hình 2 (trái). CC BY 4.0.</span></figcaption>
</figure>

## Tính tay một bước DPO {#one-dpo-step-by-hand}
Lấy $$\beta = 0.1$$ và các log-xác suất (đã cộng qua các token)

| | $$\log \pi_\theta$$ | $$\log \pi_{\text{ref}}$$ | log-ratio | phần thưởng ngầm $$\hat r$$ |
|---|---|---|---|---|
| $$y_w$$ (được ưa thích) | −12.0 | −12.5 | +0.5 | +0.05 |
| $$y_l$$ (bị loại) | −14.0 | −13.6 | −0.4 | −0.04 |

1. Biên: $$0.05 - (-0.04) = 0.09$$.
2. Loss: $$-\log \sigma(0.09) = -\log 0.5225 = 0.649$$. Lúc khởi tạo ($$\pi_\theta = \pi_{\text{ref}}$$) mọi biên đều bằng 0 và loss là $$\log 2 = 0.693$$, nên quá trình huấn luyện mới chỉ vừa bắt đầu.
3. Trọng số của gradient: $$\sigma(-0.09) = 0.478$$, gần mức tối đa 0.5, nên cặp này vẫn được cập nhật mạnh.
4. Về sau, với $$\log \pi_\theta(y_w) = -11.0$$ và $$\log \pi_\theta(y_l) = -17.0$$: phần thưởng ngầm là $$+0.15$$ và $$-0.34$$, biên $$0.49$$, loss $$0.478$$, trọng số $$0.380$$. Cặp này đã được phân loại tốt hơn, nên lực kéo yếu đi.

Lưu ý rằng DPO chỉ quan tâm tới thay đổi *tương đối*: cả hai câu trả lời đều có thể trở nên khó xảy ra hơn về giá trị tuyệt đối, miễn là câu bị loại giảm nhanh hơn.

## Những điều loss của DPO không cho bạn biết {#what-the-dpo-loss-does-not-tell-you}
- **Loss không phải thước đo chất lượng.** Loss thấp nghĩa là policy tách được các cặp huấn luyện, chứ không có nghĩa là câu trả lời nó sinh ra tốt hơn; hãy đánh giá trên chính văn bản được sinh ra.
- **Dữ liệu của nó là off-policy.** DPO huấn luyện trên các cặp cố định, thường do một mô hình khác tạo ra; nếu các cặp này khác xa những gì policy thực sự sinh ra, lợi ích có thể rất nhỏ.

## Không chỉ để trò chuyện: suy luận và agent {#beyond-chat-reasoning-and-agents}
Cùng bộ máy này còn huấn luyện được nhiều thứ hơn là hành vi trò chuyện.

- [[Reasoning and Chain-of-Thought]]: các reasoning model được huấn luyện bằng RL với phần thưởng kiểm chứng được (đáp án cuối có đúng không?), vẫn là bộ máy policy gradient đó nhưng phần thưởng được tính bằng chương trình thay vì học ra.
- [[LLM Agents and Tool Use]]: preference fine-tuning và RL dạy mô hình khi nào nên gọi công cụ và định dạng lời gọi ra sao.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một prompt có hai câu trả lời khả dĩ với xác suất tham chiếu $$(0.5, 0.5)$$ và phần thưởng $$r = (0, \ln 3)$$. Policy tối ưu có chính quy hóa KL với $$\beta = 1$$ là gì?</summary>

Nghiêng mô hình tham chiếu theo $$e^{r/\beta}$$: $$(0.5 \cdot 1,\ 0.5 \cdot 3) = (0.5, 1.5)$$. Chuẩn hóa với $$Z = 2$$ được $$\pi^* = (0.25, 0.75)$$. Với $$\beta = 2$$, hệ số nghiêng chỉ còn $$\sqrt{3}$$ và $$\pi^* \approx (0.37, 0.63)$$, gần mô hình tham chiếu hơn (xem [Policy tối ưu là mô hình tham chiếu được "nghiêng" đi](#the-optimal-policy-is-a-tilted-reference)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao RLHF phạt độ lệch KL so với mô hình SFT thay vì chỉ cực đại hóa phần thưởng?</summary>

Reward model được khớp trên những câu trả lời giống câu trả lời của mô hình SFT, và chỉ đáng tin ở vùng đó. Không có khoản phạt, policy sẽ trôi về những văn bản mà reward model tình cờ chấm quá cao (reward hacking) và co cụm vào vài câu trả lời điểm cao; quá một mức nào đó, điểm của reward model vẫn tăng trong khi chất lượng thật lại giảm (Hình 3).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Policy tối ưu có chứa $$Z(x)$$, một tổng trên mọi câu trả lời khả dĩ. Vì sao DPO không bao giờ phải tính nó?</summary>

Viết phần thưởng theo policy ta được $$r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$, và $$\beta \log Z(x)$$ giống nhau cho cả hai câu trả lời của cùng một prompt. Mô hình Bradley–Terry chỉ dùng hiệu $$r(x, y_w) - r(x, y_l)$$, nên số hạng này triệt tiêu (xem [Suy ra loss của DPO](#deriving-the-dpo-loss)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong lúc huấn luyện DPO, log xác suất của các câu trả lời được ưa thích lại giảm. Quá trình huấn luyện có bị hỏng không?</summary>

Chưa chắc. DPO chỉ xét các phần thưởng ngầm định trong tương quan với nhau, nên loss vẫn giảm được trong khi cả hai câu trả lời đều kém khả năng hơn, miễn là câu bị loại giảm nhanh hơn. Hãy đánh giá mô hình qua văn bản nó sinh ra, không qua loss hay xác suất của câu được ưa thích (xem [Những điều loss của DPO không cho bạn biết](#what-the-dpo-loss-does-not-tell-you)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Sau RLHF, câu trả lời của mô hình dài gấp đôi và đầy lời khen câu hỏi, nhưng người chấm không thích chúng hơn. Chuyện gì đã xảy ra, và bạn có thể làm gì?</summary>

Reward hacking: policy đã tìm ra những đặc điểm, độ dài và sự tâng bốc, mà reward model chấm quá cao. Các cách phòng thủ thường dùng là tăng khoản phạt KL, kiểm soát độ dài, kiểm tra policy bằng một reward model giữ riêng hoặc bằng người thật, rồi sửa lại dữ liệu của reward model.

</details>

## Tìm hiểu thêm {#learn-more}
- [Ouyang et al., Training language models to follow instructions with human feedback (InstructGPT)](https://arxiv.org/abs/2203.02155): pipeline ba bước SFT, reward model, PPO và các đánh giá bởi con người.
- [Rafailov et al., Direct Preference Optimization](https://arxiv.org/abs/2305.18290): cách suy ra loss của DPO từ mục tiêu có chính quy hóa KL, và gradient của nó.
- [CS234 Reinforcement Learning](https://web.stanford.edu/class/cs234/): các bài giảng về policy gradient, phương pháp actor-critic và PPO.
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/): các bài viết về thuật toán policy gradient và về reward hacking trong RL.
