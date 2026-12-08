---
title: Evaluating LLMs
subtitle: "Đánh giá LLM"
status: leaf
updated: 2026-12-06
order: 13
tags: [llms, evaluation]
aliases: [LLM Evaluation, Benchmarks, LLM-as-Judge]
---
> **Vì sao quan trọng?** "Mô hình A đạt 74.1 điểm, mô hình B đạt 72.8" quyết định mô hình nào được đưa vào sản phẩm và bài báo nào được chấp nhận. Thế nhưng khoảng chênh đó có thể đến từ định dạng prompt, từ quy tắc chấm điểm, từ việc câu hỏi kiểm tra bị lọt vào dữ liệu huấn luyện, hoặc đơn giản là từ nhiễu khi lấy mẫu. Hiểu điểm số của LLM được tạo ra như thế nào và chúng bất định đến đâu là điều giúp bạn đọc một bảng xếp hạng, và tự chạy đánh giá của mình, mà không tự đánh lừa bản thân.

**Cần biết trước:** [[Evaluation Metrics]] · [[Language Models]] · [[Decoding and Sampling]] · [[Expectation and Variance]] · [[Reasoning and Chain-of-Thought]] · [[LLM Agents and Tool Use]]<br>**Đọc tiếp:** [[Experiments and Statistics]] · [[Data Quality]] · [[Calibration and Uncertainty]]
{: .nb-path}

## Điểm benchmark là một ước lượng {#a-benchmark-score-is-an-estimate}
Một benchmark là một mẫu gồm $$n$$ câu hỏi lấy từ một không gian câu hỏi lớn hơn nhiều mà ta thực sự quan tâm, và điểm số là tỷ lệ câu trả lời đúng. Giữa mô hình và con số đó có ba lựa chọn, và mỗi lựa chọn có thể làm điểm xê dịch vài điểm:

1. **Prompt**: lời chỉ dẫn, số ví dụ [[Few-Shot|few-shot]], chat template, chỗ đặt các phương án trả lời.
2. **Cách trích xuất câu trả lời**: đọc xác suất của các chữ cái ứng với phương án, so sánh độ hợp lý (likelihood) của từng câu trả lời đầy đủ, hoặc để mô hình sinh tự do rồi phân tích đầu ra.
3. **Cách tạo đầu ra**: giải mã greedy hay lấy mẫu ở một [[Temperature|temperature]] nào đó, một mẫu hay nhiều mẫu.

Yếu tố thứ tư nằm ngoài bản thân quá trình đánh giá: các câu hỏi kiểm tra có nằm trong dữ liệu huấn luyện hay không. Ta sẽ xem cách chấm điểm trước, rồi đến độ bất định, rồi đến contamination (câu hỏi test bị lọt vào dữ liệu huấn luyện) và việc chấm các câu trả lời mở.

## Chấm điểm câu hỏi trắc nghiệm {#scoring-multiple-choice}
MMLU, một benchmark kiến thức tiêu chuẩn, có khoảng 14,000 câu hỏi kiểm tra thuộc 57 môn, mỗi câu có bốn phương án từ A đến D, nên đoán bừa sẽ được 25%. Có ba cách phổ biến để chấm cùng một câu hỏi.

**Xác suất của chữ cái.** Đưa ra câu hỏi cùng các phương án có đánh chữ cái, kết thúc prompt bằng "Answer:", rồi so sánh xác suất token tiếp theo của mô hình cho " A", " B", " C", " D". Mỗi câu hỏi chỉ cần một lượt forward; cách này chạy tốt với các mô hình lớn đã được instruction-tune, nhưng các mô hình base nhỏ thường chưa học được định dạng này, dồn phần lớn xác suất vào một token khác, và đạt điểm gần mức đoán bừa ngay cả khi chúng "biết" đáp án.

**Độ hợp lý kiểu điền khuyết (cloze).** Không hiển thị chữ cái. Với mỗi phương án $$a$$ gồm các token $$a_1, \dots, a_m$$, tính log-likelihood của nó như một phần viết tiếp của câu hỏi,

$$
\log P(a \mid x) = \sum_{j=1}^{m} \log p(a_j \mid x, a_{<j}) ,
$$

rồi chọn phương án cao nhất. Cách này dùng được cho cả các mô hình base yếu, vì vậy người ta dùng nó để theo dõi các mô hình nhỏ trong quá trình pretraining. Điểm cần lưu ý: câu trả lời dài hơn có nhiều số hạng hơn, mỗi số hạng đều âm, nên tổng thô ưu tiên các phương án ngắn. Các cách sửa phổ biến là chia cho số token hoặc số ký tự, hoặc trừ đi log-likelihood của câu trả lời sau một prompt trung tính như "Answer:".

**Sinh rồi phân tích.** Để mô hình trả lời tự do (có thể sau một [[Chain-of-Thought|chuỗi suy luận]]) rồi trích ra chữ cái cuối cùng bằng một quy tắc hoặc một biểu thức chính quy (regular expression). Cách này gần nhất với cách mô hình được dùng thực tế, và là cách mà các reasoning model cần, nhưng những lần phân tích thất bại bị tính là sai, nên một thói quen định dạng kỳ quặc có thể trông như một lỗ hổng kiến thức.

### Chuẩn hóa theo độ dài làm đổi đáp án như thế nào {#how-length-normalization-flips-an-answer}
Một ví dụ minh họa: "The capital of Australia is" ("Thủ đô của Úc là") với hai phương án " Sydney" (một token) và " Canberra" (ba token, chẳng hạn " Can", "ber", "ra"). Giả sử log-xác suất của mô hình là

| phương án | log-xác suất từng token | tổng | trung bình mỗi token |
|---|---|---|---|
| Sydney | −1.60 | −1.60 | −1.60 |
| Canberra | −2.00, −0.10, −0.05 | −2.15 | −0.72 |

Mô hình thấy "Can" khá khó xảy ra ở vị trí token đầu, nhưng một khi đã bắt đầu thì "berra" gần như chắc chắn. Tổng thô ưu tiên Sydney (sai); trung bình theo token ưu tiên Canberra (đúng). Không quy tắc nào đúng trong mọi trường hợp, và đó chính là điểm mấu chốt: hai bài báo đánh giá cùng một mô hình bằng hai quy tắc khác nhau có thể báo cáo hai con số khác nhau, và việc so sánh chỉ có ý nghĩa khi dùng cùng một bộ công cụ đánh giá (harness).

Hình 1 cho thấy hiệu ứng này lớn đến mức nào trên các benchmark thật: cùng sáu mô hình được chấm theo ba cách.

<figure class="nb-fig">
<img src="/assets/img/notebook/evaluating-llms-multiple-choice-scoring.png" alt="Hai biểu đồ cột nhóm thể hiện độ chính xác khớp chính xác (exact match) của sáu mô hình base (Anthropic-LM v4-s3 52B, BLOOM 176B, GPT-J 6B, GPT-NeoX 20B, OPT 175B, OPT 66B), mỗi mô hình ba cột. HellaSwag, bên trái: cột cam cao nhất, từ 0.66 đến 0.80; cột xanh lá từ 0.49 đến 0.59; cột xanh dương thấp nhất, khoảng 0.26 đến 0.30, trừ Anthropic-LM đạt 0.54. OpenbookQA, bên phải: cột xanh lá cao nhất ở năm mô hình, từ 0.51 đến 0.58; cột cam khoảng 0.41 đến 0.45; cột xanh dương từ 0.26 đến 0.33, trừ Anthropic-LM, có cột xanh dương cao nhất trong tất cả với 0.69." width="640" loading="lazy">
<figcaption>Hình 1. Độ chính xác của sáu mô hình base trên hai benchmark trắc nghiệm theo ba quy tắc chấm: các phương án có chữ cái trong cùng một prompt, chấm theo xác suất của chữ cái (xanh dương); mỗi phương án được chấm riêng theo độ hợp lý của nó, tức phương pháp cloze (cam); và cùng độ hợp lý đó chia cho xác suất của phương án sau một prompt trung tính (xanh lá). Trên HellaSwag, điểm cloze tốt nhất, hơn tới 50 điểm; trên OpenbookQA thì cách đã hiệu chuẩn tốt nhất, trừ một mô hình xử lý được định dạng chữ cái, với mô hình đó cách dùng chữ cái thắng. Quy tắc tốt nhất phụ thuộc vào cả benchmark lẫn mô hình.
<span class="nb-credit">Nguồn: phỏng theo Liang et al. (2022), <a href="https://arxiv.org/abs/2211.09110">Holistic Evaluation of Language Models</a>, Fig. 33 (hai trong tám panel, đã cắt; chú giải màu nằm trong phần chú thích). CC BY 4.0.</span></figcaption>
</figure>

## Code và pass@k {#code-and-passk}
Với code, câu trả lời được kiểm tra bằng cách chạy unit test, và một mô hình có thể làm đúng một bài ở mẫu này nhưng sai ở mẫu sau. **pass@k** là xác suất để ít nhất một trong $$k$$ mẫu vượt qua test. Nếu một mẫu đơn lẻ qua test với xác suất $$p$$ và các mẫu độc lập với nhau, thì

$$
\text{pass@}k = 1 - (1 - p)^k .
$$

Ta không biết $$p$$; ta ước lượng nó từ các mẫu. HumanEval (Chen và cộng sự, 2021), gồm 164 bài Python kèm test, đã đưa ra bộ ước lượng tiêu chuẩn.

### Bộ ước lượng không chệch {#the-unbiased-estimator}
Với mỗi bài, rút $$n \ge k$$ mẫu và đếm số mẫu $$c$$ qua test. Cách ước lượng hiển nhiên nhất là thay thẳng $$p$$ bằng $$\hat p = c/n$$:

$$
\widehat{\text{pass@}k}_{\text{naive}} = 1 - \left(1 - \frac{c}{n}\right)^k .
$$

Ước lượng này bị chệch. Hàm $$f(p) = (1 - p)^k$$ lồi khi $$k \ge 2$$, nên theo bất đẳng thức Jensen $$\mathbb{E}[f(\hat p)] \ge f(\mathbb{E}[\hat p]) = f(p)$$: tính trung bình, ước lượng ngây thơ (naive) cho xác suất thất bại quá cao, và vì thế pass@k của nó quá thấp.

Cách sửa là đặt một câu hỏi về chính $$n$$ mẫu mà ta đang có. Chọn ngẫu nhiên đều $$k$$ mẫu trong số đó, không hoàn lại. Xác suất để cả $$k$$ mẫu được chọn đều thất bại bằng số tập con $$k$$ phần tử lấy từ $$n - c$$ mẫu thất bại chia cho số tất cả các tập con $$k$$ phần tử. Vì vậy ta định nghĩa

$$
\widehat{\text{pass@}k} = 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}} .
$$

**Vì sao nó không chệch.** Gọi $$F$$ là sự kiện $$k$$ mẫu được chọn ngẫu nhiên từ $$n$$ mẫu đều thất bại. Khi đã biết kết quả của $$n$$ mẫu, xác suất của $$F$$ đúng bằng $$\binom{n-c}{k} / \binom{n}{k}$$. Lấy trung bình theo tính ngẫu nhiên của $$n$$ mẫu (quy tắc kỳ vọng lặp của [[Expectation and Variance|kỳ vọng]]):

$$
\mathbb{E}\left[\frac{\binom{n - c}{k}}{\binom{n}{k}}\right] = \mathbb{E}\big[P(F \mid \text{the } n \text{ outcomes})\big]
$$

$$
= P(F) .
$$

Nhưng $$k$$ mẫu chọn ngẫu nhiên từ $$n$$ mẫu độc lập thì bản thân chúng cũng chỉ là $$k$$ mẫu độc lập, mỗi mẫu thất bại với xác suất $$1 - p$$, nên

$$
P(F) = (1 - p)^k ,
$$

và kỳ vọng của bộ ước lượng là $$1 - (1-p)^k$$, đúng bằng pass@k thật. Lấy trung bình nó trên các bài của benchmark.

**Tính tay.** Với $$n = 10$$ mẫu, trong đó $$c = 2$$ mẫu qua test, và $$k = 5$$:

$$
\widehat{\text{pass@}5} = 1 - \frac{\binom{8}{5}}{\binom{10}{5}} = 1 - \frac{56}{252} = 0.778 ,
$$

trong khi ước lượng ngây thơ là $$1 - 0.8^5 = 0.672$$. Cũng lưu ý rằng nếu $$n - c < k$$ thì mọi tập con $$k$$ phần tử đều chứa ít nhất một mẫu qua test, và ước lượng bằng 1. Các hệ số nhị thức trở nên khổng lồ khi $$n$$ lên tới hàng trăm, nên khi cài đặt người ta dùng dạng tích tương đương $$1 - \prod_{i = n - c + 1}^{n} \left(1 - k/i\right)$$, ở đây cũng cho ra 0.778.

<figure class="nb-fig">
<svg viewBox="0 0 520 290" width="520" role="img" aria-label="Kỳ vọng của bộ ước lượng pass@k ngây thơ và không chệch theo k, với 20 mẫu mỗi bài và xác suất thành công thật của mỗi mẫu là 0.1">
<line class="grid" x1="60" y1="230.0" x2="480" y2="230.0"/>
<text class="ts" text-anchor="end" x="52" y="234.0">0.00</text>
<line class="grid" x1="60" y1="180.0" x2="480" y2="180.0"/>
<text class="ts" text-anchor="end" x="52" y="184.0">0.25</text>
<line class="grid" x1="60" y1="130.0" x2="480" y2="130.0"/>
<text class="ts" text-anchor="end" x="52" y="134.0">0.50</text>
<line class="grid" x1="60" y1="80.0" x2="480" y2="80.0"/>
<text class="ts" text-anchor="end" x="52" y="84.0">0.75</text>
<line class="grid" x1="60" y1="30.0" x2="480" y2="30.0"/>
<text class="ts" text-anchor="end" x="52" y="34.0">1.00</text>
<line class="ax" x1="60" y1="230" x2="480" y2="230"/>
<line class="ax" x1="60" y1="30" x2="60" y2="230"/>
<text class="ts tc" x="60.0" y="246">1</text>
<text class="ts tc" x="148.4" y="246">5</text>
<text class="ts tc" x="258.9" y="246">10</text>
<text class="ts tc" x="369.5" y="246">15</text>
<text class="ts tc" x="480.0" y="246">20</text>
<text class="ts tc" x="270" y="266">k (số mẫu được phép mỗi bài), trong n = 20 mẫu đã sinh</text>
<text class="ts" x="8" y="18">kỳ vọng của ước lượng pass@k</text>
<path class="c1 thick" d="M60.0,210.0 L82.1,192.0 L104.2,175.8 L126.3,161.2 L148.4,148.1 L170.5,136.3 L192.6,125.7 L214.7,116.1 L236.8,107.5 L258.9,99.7 L281.1,92.8 L303.2,86.5 L325.3,80.8 L347.4,75.8 L369.5,71.2 L391.6,67.1 L413.7,63.4 L435.8,60.0 L457.9,57.0 L480.0,54.3"/>
<path class="c2 thick dash" d="M60.0,210.0 L82.1,192.9 L104.2,178.2 L126.3,165.5 L148.4,154.4 L170.5,144.8 L192.6,136.3 L214.7,128.8 L236.8,122.2 L258.9,116.4 L281.1,111.2 L303.2,106.5 L325.3,102.3 L347.4,98.5 L369.5,95.1 L391.6,92.1 L413.7,89.3 L435.8,86.7 L457.9,84.4 L480.0,82.3"/>
<circle class="f1" cx="60.0" cy="210.0" r="2.5"/>
<circle class="f1" cx="82.1" cy="192.0" r="2.5"/>
<circle class="f1" cx="104.2" cy="175.8" r="2.5"/>
<circle class="f1" cx="126.3" cy="161.2" r="2.5"/>
<circle class="f1" cx="148.4" cy="148.1" r="2.5"/>
<circle class="f1" cx="170.5" cy="136.3" r="2.5"/>
<circle class="f1" cx="192.6" cy="125.7" r="2.5"/>
<circle class="f1" cx="214.7" cy="116.1" r="2.5"/>
<circle class="f1" cx="236.8" cy="107.5" r="2.5"/>
<circle class="f1" cx="258.9" cy="99.7" r="2.5"/>
<circle class="f1" cx="281.1" cy="92.8" r="2.5"/>
<circle class="f1" cx="303.2" cy="86.5" r="2.5"/>
<circle class="f1" cx="325.3" cy="80.8" r="2.5"/>
<circle class="f1" cx="347.4" cy="75.8" r="2.5"/>
<circle class="f1" cx="369.5" cy="71.2" r="2.5"/>
<circle class="f1" cx="391.6" cy="67.1" r="2.5"/>
<circle class="f1" cx="413.7" cy="63.4" r="2.5"/>
<circle class="f1" cx="435.8" cy="60.0" r="2.5"/>
<circle class="f1" cx="457.9" cy="57.0" r="2.5"/>
<circle class="f1" cx="480.0" cy="54.3" r="2.5"/>
<line class="c1 thick" x1="250" y1="170" x2="272" y2="170"/><text class="ts" x="278" y="174">pass@k thật = 1 − (1 − p)^k</text>
<circle class="f1" cx="261" cy="188" r="2.5"/><text class="ts" x="278" y="192">trung bình ước lượng không chệch</text>
<line class="c2 thick dash" x1="250" y1="206" x2="272" y2="206"/><text class="ts" x="278" y="210">trung bình ước lượng naive 1 − (1 − c/n)^k</text>
</svg>
<figcaption>Hình 2. Ước lượng pass@k trung bình khi mỗi bài có n = 20 mẫu và một mẫu đơn lẻ qua test với xác suất p = 0.1, tính chính xác trên phân phối nhị thức của c. Bộ ước lượng không chệch (các chấm) nằm đúng trên đường thật với mọi k. Ước lượng thay thẳng ngây thơ (nét đứt) càng tụt xuống dưới đường thật khi k tăng: ở k = 20, trung bình của nó là 0.74 so với giá trị thật 0.88.</figcaption>
</figure>

pass@1 với giải mã greedy đo những gì người dùng nhận được sau một lần thử; pass@k với $$k$$ lớn hơn đo những gì một bộ kiểm chứng (verifier) hoàn hảo có thể chọn ra từ $$k$$ lần thử, vì vậy nó quan trọng với [[Reasoning and Chain-of-Thought|suy luận]] và với các agent có thể tự chạy test. Hai chỉ số này có thể xếp hạng mô hình khác nhau: lấy mẫu ở temperature cao hơn thường làm giảm pass@1 nhưng tăng pass@100 (Hình 3).

<figure class="nb-fig">
<img src="/assets/img/notebook/evaluating-llms-pass-at-k-temperature.png" alt="Hai biểu đồ xếp chồng theo số mẫu k trên trục log từ 1 đến 100. Trên: các đường pass@k cho temperature từ 0.0 đến 1.2. T = 0 đi ngang ở khoảng 0.16; ở k = 1, temperature thấp cho điểm cao nhất, còn ở k = 100, temperature 0.6 và 0.8 đạt khoảng 0.40 trong khi T = 0.2 chỉ khoảng 0.27. Dưới: temperature tốt nhất dưới dạng hàm bậc thang theo k, tăng từ 0.2 ở k = 1 lên 0.4, 0.6 và 0.8 khi tới k = 100." width="400" loading="lazy">
<figcaption>Hình 3. pass@k của một mô hình code 679 triệu tham số trên HumanEval với nhiều temperature lấy mẫu khác nhau (trên), và temperature cho pass@k cao nhất ứng với mỗi k (dưới). Giải mã greedy (T = 0) không được lợi gì từ việc lấy thêm mẫu, vì mẫu nào cũng giống nhau. Bộ kiểm chứng càng có nhiều mẫu để chọn thì càng đáng lấy mẫu đa dạng: temperature tốt nhất tăng từ 0.2 với pass@1 lên 0.8 với pass@100.
<span class="nb-credit">Nguồn: Chen et al. (2021), <a href="https://arxiv.org/abs/2107.03374">Evaluating Large Language Models Trained on Code</a>, Fig. 5.</span></figcaption>
</figure>

## Một điểm số bất định đến mức nào? {#how-uncertain-is-a-score}
### Sai số chuẩn của độ chính xác {#the-standard-error-of-an-accuracy}
Nếu $$n$$ câu hỏi là một mẫu ngẫu nhiên và kết quả của câu $$i$$ là $$X_i \in \{0, 1\}$$ (1 nếu đúng), thì điểm số $$\hat a = \frac{1}{n} \sum_i X_i$$ là trung bình của $$n$$ biến Bernoulli độc lập, nên theo [[Expectation and Variance#Averaging shrinks noise|phương sai của trung bình]]

$$
\mathrm{SE}(\hat a) = \sqrt{\frac{a (1 - a)}{n}} ,
$$

và theo [[Gaussian Distribution#The central limit theorem|định lý giới hạn trung tâm]], một khoảng tin cậy 95% xấp xỉ là $$\hat a \pm 1.96\, \mathrm{SE}$$. Trường hợp xấu nhất là $$a = 0.5$$. Bảng dưới đây cho nửa độ rộng của khoảng tin cậy tại đó với một số tập test nổi tiếng.

| benchmark | số câu hỏi kiểm tra $$n$$ | SE tại 50% | nửa độ rộng khoảng tin cậy 95% |
|---|---|---|---|
| HumanEval | 164 | 3.9 điểm | ±7.7 điểm |
| GSM8K | 1,319 | 1.4 điểm | ±2.7 điểm |
| MMLU | khoảng 14,000 | 0.4 điểm | ±0.8 điểm |

Chênh lệch một điểm trên HumanEval hoàn toàn là nhiễu; trên MMLU thì có thể là thật. Câu hỏi thường đi theo nhóm (nhiều câu hỏi về cùng một đoạn văn, nhiều câu được sinh từ cùng một mẫu), và các câu trong cùng nhóm tương quan với nhau: cỡ mẫu hiệu dụng nhỏ hơn và sai số chuẩn thật lớn hơn. Sai số chuẩn theo cụm (clustered standard error), tính trên các nhóm thay vì trên từng câu hỏi, sẽ khắc phục điều này.

### Thêm câu hỏi có lợi hơn thêm mẫu {#more-questions-beat-more-samples}
Khi lấy mẫu với $$T > 0$$, điểm số còn nhiễu vì một lý do thứ hai: cùng một mô hình trả lời cùng một câu hỏi theo những cách khác nhau. Giả sử câu hỏi $$i$$ có xác suất thành công $$p_i$$ (thay đổi giữa các câu hỏi), và được chấm bằng trung bình $$s_i$$ của $$m$$ mẫu. Định luật phương sai toàn phần tách phương sai điểm của một câu hỏi thành phần do câu hỏi nào được rút ra và phần do lấy mẫu:

$$
\mathrm{Var}(s_i) = \mathrm{Var}\big(\mathbb{E}[s_i \mid p_i]\big) + \mathbb{E}\big[\mathrm{Var}(s_i \mid p_i)\big]
$$

$$
= \mathrm{Var}(p_i) + \frac{\mathbb{E}[p_i (1 - p_i)]}{m} .
$$

Lấy trung bình trên $$n$$ câu hỏi độc lập sẽ chia cả hai số hạng cho $$n$$. Lấy thêm mẫu cho mỗi câu hỏi chỉ làm nhỏ số hạng thứ hai; số hạng thứ nhất, đến từ việc những câu hỏi nào tình cờ có mặt trong benchmark, vẫn giữ nguyên. Rút vài mẫu cho mỗi câu hỏi là một cách bảo hiểm rẻ trước nhiễu do giải mã, nhưng không thể làm một benchmark 164 câu chính xác ngang một benchmark 14,000 câu.

### So sánh hai mô hình: ghép cặp theo câu hỏi {#comparing-two-models-pair-the-questions}
Cả hai mô hình trả lời cùng một bộ câu hỏi, và độ khó giữa các câu hỏi chênh lệch rất nhiều, nên lỗi của chúng tương quan với nhau. Khi so sánh, nên dùng hiệu theo từng câu hỏi $$D_i = X_i^{B} - X_i^{A} \in \{-1, 0, 1\}$$ thay vì hai khoảng tin cậy riêng rẽ. Phương sai của một hiệu là $$\mathrm{Var}(X^B) + \mathrm{Var}(X^A) - 2\,\mathrm{Cov}(X^A, X^B)$$, và hiệp phương sai dương giữa hai mô hình làm nó nhỏ hơn tổng khi không ghép cặp.

**Tính tay.** Trên 500 câu hỏi, mô hình A đạt 70% và mô hình B đạt 75%. Có 45 câu B đúng mà A sai, 20 câu A đúng mà B sai, và hai mô hình cho cùng kết quả ở 435 câu còn lại. Hiệu trung bình là $$\bar D = (45 - 20)/500 = 0.05$$. Vì $$D_i^2 = 1$$ đúng ở 65 câu bất đồng,

$$
\mathrm{Var}(D) = \overline{D^2} - \bar D^2 = \frac{65}{500} - 0.05^2 = 0.1275 ,
$$

$$
\mathrm{SE}(\bar D) = \sqrt{0.1275 / 500} = 0.016 ,
$$

nên $$z = 0.05 / 0.016 = 3.1$$ và khoảng tin cậy 95% cho mức cải thiện là từ 1.9 đến 8.1 điểm: một cải thiện thật. Nếu coi đây là hai mẫu độc lập, sai số chuẩn sẽ là $$\sqrt{0.7 \cdot 0.3/500 + 0.75 \cdot 0.25/500} = 0.028$$, cho $$z = 1.8$$ và một khoảng tin cậy chứa cả số 0. Chỉ 65 câu mà hai mô hình bất đồng mới mang thông tin về việc mô hình nào tốt hơn; đây chính là kiểm định McNemar, và bài [[Experiments and Statistics]] trình bày chung về kiểm định ghép cặp, seed và so sánh bội.

## Contamination: câu hỏi test lọt vào dữ liệu huấn luyện {#contamination}
Kho dữ liệu pretraining được thu thập từ web, mà câu hỏi benchmark cũng nằm trên web: trong repository gốc, trong các bài báo, trong các bài blog bàn về chúng. Một mô hình đã thấy một câu hỏi kiểm tra có thể trả lời nó bằng trí nhớ, và khi đó điểm số đo khả năng nhớ lại chứ không đo năng lực.

**Phát hiện.** Bài báo GPT-3 kiểm tra sự trùng lặp 13-gram giữa từng câu hỏi benchmark với dữ liệu huấn luyện, và báo cáo riêng điểm trên tập con "sạch". Khi không có quyền truy cập dữ liệu huấn luyện, có thể kiểm tra việc học thuộc trực tiếp: đưa cho mô hình nửa đầu một câu hỏi kiểm tra và xem nó có viết tiếp nguyên văn phần còn lại không, hoặc so sánh loss của nó trên câu hỏi gốc với loss trên các bản diễn đạt lại (loss thấp hơn hẳn trên đúng câu chữ gốc gợi ý rằng nó đã từng thấy câu đó). Một số benchmark nhúng một **chuỗi canary** duy nhất để các pipeline dữ liệu có trách nhiệm lọc chúng ra, và một mô hình tái tạo được chuỗi canary tức là đã thấy các file đó.

**Phòng tránh.** Giữ một tập test riêng tư không bao giờ xuất hiện trên mạng. Dùng các benchmark được làm mới theo thời gian và chỉ đánh giá trên các câu được công bố sau mốc kết thúc dữ liệu huấn luyện của mô hình, như LiveCodeBench làm với các bài thi lập trình. Viết lại các câu hỏi để câu chữ của chúng là mới. Về phía huấn luyện thì làm decontamination: loại bỏ những tài liệu trùng với các tập test đã biết, bằng chính kỹ thuật phát hiện văn bản gần trùng nhau dùng trong [[Data Quality|deduplication]] (khử trùng lặp).

Vấn đề rộng hơn là **overfitting benchmark** dù không có rò rỉ nào: khi cả cộng đồng tinh chỉnh kiến trúc, tỷ lệ pha trộn dữ liệu và prompt dựa trên cùng một tập test công khai trong nhiều năm, tập test dần biến thành tập validation ([[Train, Validation and Test Sets]]). Những cải thiện trên một benchmark đã bão hòa thường không chuyển sang được một benchmark mới được xây dựng để đo cùng kỹ năng đó.

## Câu trả lời mở và LLM-as-judge {#open-ended-answers-and-llm-as-judge}
Bản tóm tắt, câu trả lời chat hay bài luận không có một đáp án đúng duy nhất. Đánh giá của con người là tiêu chuẩn vàng nhưng chậm và đắt, nên người ta thường dùng một LLM mạnh làm **giám khảo** (judge): cho câu hỏi và một câu trả lời, nó chấm một điểm số (chấm từng câu, pointwise); cho hai câu trả lời, nó nói câu nào tốt hơn (so sánh cặp, pairwise).

Zheng và cộng sự (2023), những người giới thiệu MT-Bench và phân tích dữ liệu Chatbot Arena, nhận thấy một giám khảo mạnh (GPT-4 vào thời điểm đó) đồng ý với lựa chọn của con người thường xuyên ngang với mức những người chấm đồng ý với nhau: trên 80% trên dữ liệu của họ. Họ cũng ghi nhận các thiên kiến (bias) của nó:

- **Thiên kiến vị trí** (position bias): ưu tiên câu trả lời được hiển thị trước (hoặc sau), bất kể nội dung.
- **Thiên kiến dài dòng** (verbosity bias): ưu tiên câu trả lời dài hơn, chi tiết hơn, ngay cả khi phần thêm vào không có giá trị gì.
- **Thiên kiến tự đề cao** (self-enhancement bias): ưu tiên câu trả lời do chính nó hoặc do các mô hình tương tự viết.

**Cách giảm thiểu.** Chạy mỗi phép so sánh cặp hai lần với thứ tự đảo ngược, và chỉ tính thắng khi kết quả nhất quán (nếu không thì tính hòa). Cho giám khảo một bảng tiêu chí (rubric) hoặc một câu trả lời tham chiếu. Yêu cầu nó giải thích ngắn gọn trước khi đưa ra phán quyết. Trên hết, hãy **kiểm chứng giám khảo so với con người** trên một mẫu thuộc chính bài toán của bạn: đo tỷ lệ đồng thuận (hoặc hệ số kappa của Cohen, có trừ đi phần đồng thuận do ngẫu nhiên), và xem xét các trường hợp bất đồng. Một giám khảo đồng ý 85% trên tổng thể vẫn có thể sai một cách có hệ thống ở đúng những trường hợp bạn quan tâm, chẳng hạn chấm điểm cao cho lời khuyên y tế tự tin nhưng sai.

### Từ phiếu bầu theo cặp đến bảng xếp hạng {#from-pairwise-votes-to-a-leaderboard}
Chatbot Arena cho người dùng xem câu trả lời của hai mô hình ẩn danh cho chính prompt của họ và hỏi câu nào tốt hơn. Để biến rất nhiều phiếu bầu như vậy thành một bảng xếp hạng, người ta dùng đúng mô hình **Bradley–Terry** giống như reward model trong [[RLHF and DPO#Step 2: a reward model from comparisons|RLHF]]: mỗi mô hình có một điểm xếp hạng (rating) $$r$$, và

$$
P(\text{A beats B}) = \sigma(r_A - r_B) ,
$$

được khớp bằng [[Logistic Regression|logistic regression]] trên kết quả các phiếu bầu. Điểm xếp hạng được báo cáo theo thang Elo của cờ vua, trong đó $$P(\text{A beats B}) = 1 / (1 + 10^{(R_B - R_A)/400})$$: chênh 100 điểm nghĩa là A thắng 64% số lần, chênh 200 điểm là 76%. Điểm xếp hạng đi kèm khoảng tin cậy bootstrap, và các mô hình có khoảng tin cậy chồng lên nhau nên được coi là ngang nhau. Điểm Arena cũng thừa hưởng thiên kiến của người bỏ phiếu (văn phong và độ dài cũng có ý nghĩa với con người) và của tập prompt.

## Đánh giá bởi con người là bước kiểm tra cuối cùng {#human-evaluation-as-the-final-check}
Khi một quyết định thực sự quan trọng, chẳng hạn đưa một mô hình đến người dùng hay so sánh hai chiến lược fine-tuning trong một bài báo, hãy kết thúc bằng một đợt đánh giá bởi con người trên dữ liệu giữ riêng (held-out):

- **Ẩn danh và đặt cạnh nhau.** Người chấm thấy hai đầu ra theo thứ tự ngẫu nhiên, không biết mô hình nào tạo ra cái nào.
- **Prompt thật, được giữ riêng.** Dùng prompt lấy từ đúng tình huống sử dụng thực tế, thu thập sau khi đã dừng phát triển và chưa bao giờ dùng để tinh chỉnh prompt.
- **Hướng dẫn rõ ràng và đo độ đồng thuận.** Viết bảng tiêu chí, cho hai người trở lên chấm một tập con, và báo cáo độ đồng thuận giữa những người chấm. Độ đồng thuận thấp nghĩa là câu hỏi được đặt ra chưa tốt, chứ không phải các mô hình ngang nhau.
- **Đủ số lượng.** Phép tính sai số chuẩn ở trên vẫn áp dụng: tỷ lệ được chọn là 55% từ 100 lần so sánh có khoảng tin cậy 95% khoảng ±10 điểm, không đủ để phân biệt 55% với việc tung đồng xu.

Cuối cùng, hãy báo cáo đủ thông tin để người khác tái tạo được con số: prompt và số shot, quy tắc chấm, thiết lập giải mã và số mẫu, phiên bản benchmark, một khoảng tin cậy, và những gì đã làm để xử lý contamination. Các bộ đánh giá toàn diện như HELM làm điều này một cách tường minh: đánh giá nhiều mô hình dưới cùng một harness cố định, trên nhiều kịch bản và nhiều thước đo (độ chính xác, độ hiệu chuẩn (calibration), độ bền vững (robustness), và hơn nữa), vì một con số duy nhất trên một benchmark duy nhất che khuất phần lớn những gì quan trọng.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với một bài, bạn lấy $$n = 5$$ mẫu và có $$c = 1$$ mẫu đạt. Hãy tính ước lượng không chệch của pass@2 và so sánh với ước lượng thay thế trực tiếp (naive).</summary>

$$
\widehat{\text{pass@}2} = 1 - \frac{\binom{4}{2}}{\binom{5}{2}} = 1 - \frac{6}{10} = 0.4 .
$$

Ước lượng naive là $$1 - (1 - 0.2)^2 = 0.36$$, thấp hơn, đúng như bất đẳng thức Jensen dự đoán khi $$k \ge 2$$ (xem [Bộ ước lượng không chệch](#the-unbiased-estimator)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao so sánh hai mô hình theo từng câu hỏi lại chính xác hơn so sánh hai độ chính xác với hai khoảng tin cậy riêng?</summary>

Hai mô hình trả lời cùng một bộ câu hỏi, và câu dễ câu khó khiến lỗi của chúng tương quan với nhau. Phương sai của hiệu theo từng câu bị trừ đi hai lần hiệp phương sai dương đó, nên nhỏ hơn tổng hai phương sai riêng. Chỉ những câu mà hai mô hình trả lời khác nhau mới cho biết mô hình nào tốt hơn (xem [So sánh hai mô hình: ghép cặp theo câu hỏi](#comparing-two-models-pair-the-questions)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một nhóm lấy 20 câu trả lời cho mỗi câu hỏi trên một benchmark 164 câu và kết luận rằng điểm số giờ đã chính xác ngang với một benchmark 14,000 câu. Sai ở đâu?</summary>

Thêm mẫu cho mỗi câu chỉ làm nhỏ số hạng nhiễu do giải mã, $$\mathbb{E}[p_i(1 - p_i)]/m$$. Số hạng $$\mathrm{Var}(p_i)$$, đến từ việc những câu nào tình cờ có mặt trong benchmark, chỉ được chia cho số câu hỏi $$n$$, nên với 164 câu nó vẫn lớn (xem [Thêm câu hỏi có lợi hơn thêm mẫu](#more-questions-beat-more-samples)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn định dùng một LLM mạnh làm giám khảo để xem phiên bản chatbot nào trả lời prompt của người dùng tốt hơn. Cần làm gì trước khi tin vào phán quyết của nó?</summary>

Chạy mỗi phép so sánh hai lần với thứ tự câu trả lời đảo ngược và chỉ tính những lần thắng nhất quán, để khử thiên kiến vị trí; đưa cho giám khảo một bộ tiêu chí (rubric) hoặc câu trả lời mẫu; và để ý thiên kiến độ dài cùng thiên kiến tự đề cao. Quan trọng nhất là nhờ người gán nhãn một mẫu prompt của chính bạn, đo mức đồng thuận của giám khảo với họ, rồi đọc kỹ những chỗ bất đồng.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình đạt 90% trên một benchmark lập trình công khai đã cũ, nhưng chỉ 60% trên các bài tương tự được công bố sau mốc dữ liệu huấn luyện của nó. Lời giải thích khả dĩ là gì, và kiểm tra bằng cách nào?</summary>

Contamination: các bài cũ, hoặc những bài viết bàn về chúng, nhiều khả năng đã nằm trong dữ liệu huấn luyện, nên một phần điểm số chỉ là trí nhớ. Hãy kiểm tra bằng cách đưa cho mô hình nửa đầu của một bài và xem nó có viết tiếp nguyên văn phần còn lại không, hoặc so loss của nó trên câu chữ gốc với loss trên các bản diễn đạt lại (xem [Contamination](#contamination)).

</details>

## Tìm hiểu thêm {#learn-more}
- [Chen et al., Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374): HumanEval, pass@k, cùng chứng minh và dạng ổn định số của bộ ước lượng không chệch.
- [Zheng et al., Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685): mức đồng thuận của giám khảo với con người, các thiên kiến vị trí, dài dòng và tự đề cao, cùng cách giảm thiểu.
- [Hendrycks et al., Measuring Massive Multitask Language Understanding](https://arxiv.org/abs/2009.03300): benchmark MMLU và quy trình đánh giá few-shot của nó.
- [Liang et al., Holistic Evaluation of Language Models](https://arxiv.org/abs/2211.09110): các kịch bản, thước đo của HELM và việc đánh giá chuẩn hóa nhiều mô hình.
- Miller, Adding Error Bars to Evals (2024): sai số chuẩn, phân cụm và so sánh ghép cặp cho benchmark LLM, trình bày sâu hơn.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): phần bài giảng về đánh giá mô hình ngôn ngữ, bên cạnh huấn luyện và dữ liệu.
