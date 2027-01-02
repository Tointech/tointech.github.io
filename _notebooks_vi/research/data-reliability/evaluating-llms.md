---
title: Evaluating LLMs
subtitle: "Đánh giá LLM"
updated: 2027-01-02
order: 5
tags: [llms, evaluation]
aliases: [LLM Evaluation, LLM-as-Judge]
---

> **Vì sao quan trọng?** "Mô hình A đạt 74.1 điểm, mô hình B đạt 72.8" quyết định mô hình nào được đưa vào sản phẩm và bài báo nào được chấp nhận. Thế nhưng khoảng chênh đó có thể đến từ định dạng prompt, từ quy tắc chấm điểm, từ việc câu hỏi kiểm tra bị lọt vào dữ liệu huấn luyện, hoặc từ may rủi trong việc những câu hỏi nào được hỏi. Muốn đọc một bảng xếp hạng, hay tự chạy đánh giá của mình, bạn cần biết điểm số của LLM được tạo ra như thế nào và chúng bất định đến đâu.

**Cần biết trước:** [[Benchmarks]] · [[Evaluation Metrics]] · [[Language Models]] · [[Decoding and Sampling]] · [[Expectation and Variance]] · [[Reasoning and Chain-of-Thought]] · [[LLM Agents and Tool Use]]<br>**Đọc tiếp:** [[Experiments and Statistics]] · [[Data Quality]] · [[Calibration and Uncertainty]]
{: .nb-path}

## Điểm benchmark là một ước lượng {#a-benchmark-score-is-an-estimate}

Một benchmark là một mẫu gồm $$n$$ câu hỏi trong số mọi câu hỏi cùng loại có thể đặt ra, và điểm số là tỷ lệ câu trả lời đúng. Trước khi có con số đó, bạn phải đưa ra ba lựa chọn, và mỗi lựa chọn có thể làm nó thay đổi vài điểm phần trăm:

1. **Prompt**: lời chỉ dẫn, số ví dụ có lời giải được cho xem trước (ví dụ [[Few-Shot|few-shot]]), các ký hiệu phân tách lượt của người dùng và của mô hình (chat template), và chỗ đặt các phương án trả lời.
2. **Cách trích xuất câu trả lời**: đọc xác suất của các chữ cái ứng với phương án, so sánh xác suất của từng câu trả lời đầy đủ, hoặc để mô hình viết tự do rồi tìm đáp án trong văn bản. Mục sau giải thích cả ba cách.
3. **Cách tạo đầu ra**: luôn lấy token tiếp theo có xác suất cao nhất (giải mã greedy), hay rút token ngẫu nhiên ở một [[Temperature|temperature]] nào đó, trong đó temperature càng cao thì đầu ra càng đa dạng. Ngoài ra: mỗi câu hỏi lấy một câu trả lời hay nhiều câu, và một reasoning model được dùng bao nhiêu token để suy nghĩ trước khi trả lời.

Yếu tố thứ tư nằm ngoài bản thân quá trình đánh giá: các câu hỏi kiểm tra có nằm trong dữ liệu huấn luyện hay không. Ta sẽ xem cách chấm điểm trước, từ trắc nghiệm đến agent, rồi đến độ bất định, rồi đến **contamination** (câu hỏi test bị lọt vào dữ liệu huấn luyện), và cuối cùng là việc chấm các câu trả lời mở.

## Chấm điểm câu hỏi trắc nghiệm {#scoring-multiple-choice}

MMLU, một benchmark kiến thức tiêu chuẩn, có khoảng 14,000 câu hỏi kiểm tra thuộc 57 môn, mỗi câu có bốn phương án từ A đến D, nên đoán bừa sẽ được 25%. Có ba cách phổ biến để chấm cùng một câu hỏi.

**Xác suất của chữ cái.** Đưa ra câu hỏi cùng các phương án có đánh chữ cái, kết thúc prompt bằng "Answer:", rồi so sánh xác suất token tiếp theo của mô hình cho " A", " B", " C", " D". Chữ cái có xác suất cao nhất là câu trả lời của mô hình. Cách này rẻ, vì mô hình chỉ chạy một lần cho mỗi câu hỏi và không viết gì cả. Nó dùng được với các mô hình lớn đã được huấn luyện để làm theo chỉ dẫn. Các **mô hình base** nhỏ, vốn chỉ được huấn luyện để viết tiếp văn bản, thường không hiểu định dạng có chữ cái. Chúng dồn phần lớn xác suất vào một token khác và đạt điểm gần mức 25% của đoán bừa, ngay cả khi chúng "biết" đáp án.

**Độ hợp lý kiểu điền khuyết (cloze).** Không hiển thị chữ cái. Với mỗi phương án $$a$$ gồm các token $$a_1, \dots, a_m$$, tính xem mô hình thấy nó có khả năng đến đâu khi viết tiếp câu hỏi $$x$$. Xác suất của cả phương án là tích các xác suất của từng token, mỗi token xét khi đã biết câu hỏi và các token trước nó ($$a_{<j}$$). Lấy logarit thì tích trở thành tổng, gọi là **log-likelihood**:

$$
\log P(a \mid x) = \sum_{j=1}^{m} \log p(a_j \mid x, a_{<j}) ,
$$

rồi chọn phương án cao nhất. Cách này không cần định dạng đặc biệt, nên dùng được cho cả các mô hình base yếu, và người ta dùng nó để theo dõi các mô hình nhỏ trong quá trình pretraining. Nó có một vấn đề. Mọi xác suất đều không quá 1, nên logarit của nó không quá 0, và câu trả lời dài hơn phải cộng nhiều số hạng âm hơn. Vì vậy tổng thô ưu tiên các phương án ngắn. Một cách sửa phổ biến là chia tổng cho số token hoặc số ký tự. Cách khác là trừ đi log-likelihood của chính câu trả lời đó sau một prompt không có câu hỏi, như "Answer:". Việc này loại bỏ lợi thế của những câu trả lời vốn là cụm từ thông dụng.

**Sinh rồi phân tích.** Để mô hình trả lời tự do (có thể sau một [[Chain-of-Thought|chuỗi suy luận]]) rồi trích ra chữ cái cuối cùng bằng một quy tắc, chẳng hạn "lấy chữ cái đứng sau *đáp án là*". Cách này gần nhất với cách mô hình được dùng thực tế, và các reasoning model cần nó, vì chúng phải viết ra phần suy nghĩ trước. Nhưng nếu quy tắc không tìm thấy chữ cái, câu trả lời bị tính là sai. Khi đó một mô hình viết "tôi chọn phương án thứ hai" trông như thể nó không biết đáp án.

### Chuẩn hóa theo độ dài làm đổi đáp án như thế nào {#how-length-normalization-flips-an-answer}

Một ví dụ minh họa: "The capital of Australia is" ("Thủ đô của Úc là") với hai phương án " Sydney" (một token) và " Canberra" (ba token, chẳng hạn " Can", "ber", "ra"). Giả sử mô hình cho các token những log-xác suất sau (logarit tự nhiên, nên −1.60 ứng với xác suất $$e^{-1.6} = 0.20$$, còn −0.05 ứng với 0.95):

| phương án | log-xác suất từng token | tổng | trung bình mỗi token |
|---|---|---|---|
| Sydney | −1.60 | −1.60 | −1.60 |
| Canberra | −2.00, −0.10, −0.05 | −2.15 | −0.72 |

Mô hình chỉ cho "Can" xác suất 0.14 ở vị trí token đầu, nhưng sau "Can" thì phần còn lại, "berra", gần như chắc chắn. Tổng của Sydney cao hơn ($$-1.60 > -2.15$$), tức là sai. Trung bình mỗi token của Canberra cao hơn ($$-2.15/3 = -0.72 > -1.60$$), tức là đúng. Ở một ví dụ khác, kết quả có thể ngược lại, nên không quy tắc nào luôn đúng. Điều này có một hệ quả thực tế: hai bài báo đánh giá cùng một mô hình bằng hai quy tắc khác nhau có thể báo cáo hai con số khác nhau. Chỉ nên so sánh các điểm số đến từ cùng một chương trình đánh giá và cùng thiết lập (**harness**).

Hình 1 cho thấy hiệu ứng này lớn đến mức nào trên các benchmark thật: cùng sáu mô hình được chấm theo ba cách.

<figure class="nb-fig">
<img src="/assets/img/notebook/evaluating-llms-multiple-choice-scoring.png" alt="Hai biểu đồ cột nhóm thể hiện độ chính xác khớp chính xác (exact match) của sáu mô hình base (Anthropic-LM v4-s3 52B, BLOOM 176B, GPT-J 6B, GPT-NeoX 20B, OPT 175B, OPT 66B), mỗi mô hình ba cột. HellaSwag, bên trái: cột cam cao nhất, từ 0.66 đến 0.80; cột xanh lá từ 0.49 đến 0.59; cột xanh dương thấp nhất, khoảng 0.26 đến 0.30, trừ Anthropic-LM đạt 0.54. OpenbookQA, bên phải: cột xanh lá cao nhất ở năm mô hình, từ 0.51 đến 0.58; cột cam khoảng 0.41 đến 0.45; cột xanh dương từ 0.26 đến 0.33, trừ Anthropic-LM, có cột xanh dương cao nhất trong tất cả với 0.69." width="640" loading="lazy">
<figcaption>Hình 1. Độ chính xác của sáu mô hình base trên hai benchmark trắc nghiệm theo ba quy tắc chấm: các phương án có chữ cái trong cùng một prompt, mô hình trả lời bằng một chữ cái (xanh dương); mỗi phương án được chấm riêng theo độ hợp lý của nó, tức phương pháp cloze (cam); và cùng độ hợp lý đó chia cho xác suất của phương án sau một prompt trung tính (xanh lá). HellaSwag hỏi phần viết tiếp hợp lý nhất của một mẩu chuyện ngắn, OpenbookQA hỏi các câu khoa học đơn giản. Trên HellaSwag, điểm cloze (cam) cao nhất, hơn định dạng chữ cái tới 49 điểm. Trên OpenbookQA, điểm đã chia (xanh lá) cao nhất ở năm mô hình. Mô hình thứ sáu, Anthropic-LM, làm tốt nhất với chữ cái. Quy tắc tốt nhất phụ thuộc vào cả benchmark lẫn mô hình.
<span class="nb-credit">Nguồn: phỏng theo Liang et al. (2022), <a href="https://arxiv.org/abs/2211.09110">Holistic Evaluation of Language Models</a>, Fig. 33 (hai trong tám panel, đã cắt; chú giải màu nằm trong phần chú thích). CC BY 4.0.</span></figcaption>
</figure>

## Code và pass@k {#code-and-passk}

Với code, câu trả lời được kiểm tra bằng cách chạy nó với unit test, tức những chương trình nhỏ so đầu ra với kết quả mong đợi. Mỗi câu trả lời mà mô hình viết ra gọi là một **mẫu** (sample). Vì các token được rút ngẫu nhiên, mô hình có thể làm đúng một bài ở mẫu này nhưng sai ở mẫu sau. **pass@k** là xác suất để ít nhất một trong $$k$$ mẫu vượt qua test. Nếu một mẫu đơn lẻ qua test với xác suất $$p$$ thì nó trượt với xác suất $$1 - p$$, và $$k$$ mẫu độc lập cùng trượt với xác suất $$(1 - p)^k$$. Trong mọi trường hợp còn lại, có ít nhất một mẫu qua:

$$
\text{pass@}k = 1 - (1 - p)^k .
$$

Ta không biết $$p$$; ta ước lượng nó từ các mẫu. HumanEval (Chen và cộng sự, 2021), gồm 164 bài Python kèm test, đã đưa ra bộ ước lượng tiêu chuẩn.

### Bộ ước lượng không chệch {#the-unbiased-estimator}

Với mỗi bài, rút $$n \ge k$$ mẫu và đếm số mẫu $$c$$ qua test. Cách ước lượng hiển nhiên nhất là thay thẳng $$p$$ bằng $$\hat p = c/n$$:

$$
\widehat{\text{pass@}k}_{\text{naive}} = 1 - \left(1 - \frac{c}{n}\right)^k .
$$

Ước lượng này quá thấp nếu tính trung bình. Lấy một bài mà một mẫu giải được với xác suất $$p = 0.5$$, và $$k = 2$$. pass@2 thật là $$1 - 0.5^2 = 0.75$$. Giờ rút $$n = 2$$ mẫu và áp dụng công thức. Cả hai cùng trượt với xác suất $$0.5 \cdot 0.5 = 0.25$$, cả hai cùng qua với xác suất 0.25, và đúng một mẫu qua trong 0.5 còn lại. Khi có một mẫu qua, $$\hat p = 1/2$$ và công thức cho $$1 - 0.5^2 = 0.75$$:

| số mẫu qua $$c$$ | tần suất | ước lượng ngây thơ |
|---|---|---|
| 0 | 0.25 | 0 |
| 1 | 0.50 | 0.75 |
| 2 | 0.25 | 1 |

Trung bình là $$0.5 \cdot 0.75 + 0.25 \cdot 1 = 0.625$$, không phải 0.75. Hãy nhìn hàng giữa. Ta đã thử hai lần và một lần qua test, nên cặp hai lần thử này thật sự thành công, vậy mà công thức chỉ cho 0.75.

Điều tương tự xảy ra với mọi $$k \ge 2$$. Xác suất để cả $$k$$ lần thử đều thất bại là $$f(p) = (1 - p)^k$$, và đồ thị của hàm này cong lên trên (hàm lồi). Với một đường cong như vậy, trung bình của các giá trị không nhỏ hơn giá trị tại điểm trung bình; đó là bất đẳng thức Jensen, $$\mathbb{E}[f(\hat p)] \ge f(\mathbb{E}[\hat p]) = f(p)$$. Vì vậy, tính trung bình, ước lượng ngây thơ (naive) cho xác suất thất bại quá cao, và pass@k của nó quá thấp.

**Cách sửa** là đặt một câu hỏi về chính $$n$$ mẫu mà ta đang có: nếu chọn ngẫu nhiên $$k$$ mẫu trong số đó, không hoàn lại, khả năng cả $$k$$ mẫu đều thất bại là bao nhiêu? Có $$n - c$$ mẫu thất bại, nên đó là số cách chọn $$k$$ mẫu thất bại chia cho số cách chọn $$k$$ mẫu bất kỳ. Viết $$\binom{n}{k}$$ cho số cách chọn $$k$$ thứ từ $$n$$ thứ; chẳng hạn $$\binom{10}{5} = 252$$. Khi đó ước lượng là

$$
\widehat{\text{pass@}k} = 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}} .
$$

Trong ví dụ nhỏ, $$n = k = 2$$, nên ta chọn cả hai mẫu. Ước lượng bằng 0 nếu không mẫu nào qua và bằng 1 nếu có ít nhất một mẫu qua. Ở ba hàng, nó là 0, 1 và 1, và trung bình là $$0.50 \cdot 1 + 0.25 \cdot 1 = 0.75$$, đúng bằng giá trị thật.

**Vì sao nó không chệch.** Nếu chọn ngẫu nhiên $$k$$ mẫu từ $$n$$ mẫu độc lập, thứ bạn có trong tay cũng chỉ là $$k$$ mẫu độc lập. Vì vậy, tính trung bình, ước lượng này đúng cho từng bài; điểm benchmark là trung bình của nó trên tất cả các bài.

<details class="nb-more" markdown="1">
<summary markdown="span">Chứng minh ước lượng này không chệch</summary>

Gọi $$F$$ là sự kiện $$k$$ mẫu được chọn ngẫu nhiên từ $$n$$ mẫu đều thất bại. Khi đã biết kết quả của $$n$$ mẫu, xác suất của $$F$$ đúng bằng $$\binom{n-c}{k} / \binom{n}{k}$$. Lấy trung bình theo tính ngẫu nhiên của $$n$$ mẫu (quy tắc kỳ vọng lặp của [[Expectation and Variance|kỳ vọng]]):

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

và kỳ vọng của bộ ước lượng là $$1 - (1-p)^k$$, đúng bằng pass@k thật.

</details>

**Tính tay.** Với $$n = 10$$ mẫu, trong đó $$c = 2$$ mẫu qua test, và $$k = 5$$:

$$
\widehat{\text{pass@}5} = 1 - \frac{\binom{8}{5}}{\binom{10}{5}} = 1 - \frac{56}{252} = 0.778 ,
$$

trong khi ước lượng ngây thơ là $$1 - 0.8^5 = 0.672$$. Cũng lưu ý rằng nếu $$n - c < k$$ thì mọi tập con $$k$$ phần tử đều chứa ít nhất một mẫu qua test, và ước lượng bằng 1. Các hệ số nhị thức trở nên khổng lồ khi $$n$$ lên tới hàng trăm, nên các chương trình tính cùng con số đó bằng một tích theo $$i$$ từ $$n - c + 1$$ đến $$n$$, ở đây là 9 và 10: $$1 - \prod_{i = n - c + 1}^{n} \left(1 - k/i\right)$$, ở đây cũng cho ra 0.778.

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

pass@1 với giải mã greedy đo những gì người dùng nhận được sau một lần thử; pass@k với $$k$$ lớn hơn đo những gì bạn có thể nhận được từ $$k$$ lần thử nếu có thứ gì đó luôn chọn ra được một lời giải đúng khi có (một **bộ kiểm chứng**, verifier, hoàn hảo, chẳng hạn một bộ test đầy đủ). Vì vậy nó quan trọng với [[Reasoning and Chain-of-Thought|suy luận]] và với các agent có thể tự chạy test. Hai chỉ số này có thể xếp hạng mô hình khác nhau: temperature cao hơn thường làm từng câu trả lời kém đi, nên pass@1 giảm, nhưng các câu trả lời khác nhau nhiều hơn, nên khả năng ít nhất một trong 100 câu đúng lại cao hơn, và pass@100 tăng (Hình 3).

<figure class="nb-fig">
<img src="/assets/img/notebook/evaluating-llms-pass-at-k-temperature.png" alt="Hai biểu đồ xếp chồng theo số mẫu k trên trục log từ 1 đến 100. Trên: các đường pass@k cho temperature từ 0.0 đến 1.2. T = 0 đi ngang ở khoảng 0.16; ở k = 1, temperature thấp cho điểm cao nhất, còn ở k = 100, temperature 0.6 và 0.8 đạt khoảng 0.40 trong khi T = 0.2 chỉ khoảng 0.27. Dưới: temperature tốt nhất dưới dạng hàm bậc thang theo k, tăng từ 0.2 ở k = 1 lên 0.4, 0.6 và 0.8 khi tới k = 100." width="400" loading="lazy">
<figcaption>Hình 3. pass@k của một mô hình code 679 triệu tham số trên HumanEval với nhiều temperature lấy mẫu khác nhau (trên), và temperature cho pass@k cao nhất ứng với mỗi k (dưới). Giải mã greedy (T = 0) không được lợi gì từ việc lấy thêm mẫu, vì mẫu nào cũng giống nhau. Bộ kiểm chứng càng có nhiều mẫu để chọn thì càng đáng lấy mẫu đa dạng: temperature tốt nhất tăng từ 0.2 với pass@1 lên 0.8 với pass@100.
<span class="nb-credit">Nguồn: Chen et al. (2021), <a href="https://arxiv.org/abs/2107.03374">Evaluating Large Language Models Trained on Code</a>, Fig. 5.</span></figcaption>
</figure>

### Lần nào cũng thành công (pass^k) {#succeeding-every-time-passk}

pass@k khá rộng lượng: chỉ cần một lần thử tốt là đủ. Một agent ngày nào cũng làm cùng một loại việc thì lần nào cũng phải thành công. **pass^k** (Yao và cộng sự, 2024) là xác suất để cả $$k$$ lần thử độc lập đều thành công, tức $$p^k$$. Lập luận đếm ở trên cũng cho ta ước lượng không chệch của nó. Chọn ngẫu nhiên $$k$$ trong $$n$$ lần thử: trong bao nhiêu phần các cách chọn có thể có thì mọi lần thử đều đạt?

$$
\widehat{p^k} = \frac{\binom{c}{k}}{\binom{n}{k}} .
$$

**Tính tay.** Lật ngược ví dụ vừa rồi: $$c = 8$$ trong $$n = 10$$ lần chạy đạt, và $$k = 5$$. Ước lượng là $$\binom{8}{5} / \binom{10}{5} = 56/252 = 0.222$$. Lần này ước lượng ngây thơ $$0.8^5 = 0.328$$ lại quá cao tính trung bình, vì đồ thị của $$p^k$$ cũng cong lên trên.

<figure class="nb-fig">
<svg viewBox="0 0 520 290" width="520" role="img" aria-label="Tỷ lệ nhiệm vụ làm được theo số lần chạy k từ 1 đến 8 của hai agent có cùng tỷ lệ thành công 0.7 khi chạy một lần">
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
<text class="ts tc" x="60" y="246">1</text>
<text class="ts tc" x="120" y="246">2</text>
<text class="ts tc" x="180" y="246">3</text>
<text class="ts tc" x="240" y="246">4</text>
<text class="ts tc" x="300" y="246">5</text>
<text class="ts tc" x="360" y="246">6</text>
<text class="ts tc" x="420" y="246">7</text>
<text class="ts tc" x="480" y="246">8</text>
<text class="ts tc" x="270" y="266">k (số lần chạy mỗi nhiệm vụ)</text>
<text class="ts" x="8" y="18">tỷ lệ nhiệm vụ</text>
<path class="c3 thick dash" d="M60.0,90.0 L480.0,90.0"/>
<path class="c1 thick" d="M60.0,90.0 L120.0,48.0 L180.0,35.4 L240.0,31.6 L300.0,30.5 L360.0,30.1 L420.0,30.0 L480.0,30.0"/>
<path class="c2 thick" d="M60.0,90.0 L120.0,132.0 L180.0,161.4 L240.0,182.0 L300.0,196.4 L360.0,206.5 L420.0,213.5 L480.0,218.5"/>
<circle class="f1" cx="60" cy="90.0" r="3"/>
<circle class="f1" cx="120" cy="48.0" r="3"/>
<circle class="f1" cx="180" cy="35.4" r="3"/>
<circle class="f1" cx="240" cy="31.6" r="3"/>
<circle class="f1" cx="300" cy="30.5" r="3"/>
<circle class="f1" cx="360" cy="30.1" r="3"/>
<circle class="f1" cx="420" cy="30.0" r="3"/>
<circle class="f1" cx="480" cy="30.0" r="3"/>
<circle class="f2" cx="60" cy="90.0" r="3"/>
<circle class="f2" cx="120" cy="132.0" r="3"/>
<circle class="f2" cx="180" cy="161.4" r="3"/>
<circle class="f2" cx="240" cy="182.0" r="3"/>
<circle class="f2" cx="300" cy="196.4" r="3"/>
<circle class="f2" cx="360" cy="206.5" r="3"/>
<circle class="f2" cx="420" cy="213.5" r="3"/>
<circle class="f2" cx="480" cy="218.5" r="3"/>
<text class="ts" text-anchor="end" x="478" y="50">agent B, ít nhất một trong k lần đạt (pass@k)</text>
<text class="ts" text-anchor="end" x="478" y="106">agent A, cả hai chỉ số: luôn cùng 70% nhiệm vụ</text>
<text class="ts" text-anchor="end" x="478" y="174">agent B, cả k lần đều đạt (pass^k)</text>
</svg>
<figcaption>Hình 4. Hai agent, mỗi agent làm được 70% nhiệm vụ khi chỉ chạy một lần (tính toán). Agent A luôn làm được đúng nhóm 70% đó, nên chạy thêm không thay đổi gì (nét đứt). Agent B làm được mỗi nhiệm vụ với xác suất 0.7: nếu được thử tới tám lần thì nó làm được gần như mọi nhiệm vụ ít nhất một lần (xanh dương), nhưng chỉ có 0.7⁸ = 6% nhiệm vụ là nó làm đúng tám lần liên tiếp (cam).</figcaption>
</figure>

Nếu mỗi nhiệm vụ chỉ chạy một lần thì không phân biệt được hai agent này (Hình 4), nên hãy báo cáo cả pass^k. Trong thực tế mức sụt này rất lớn: agent tốt nhất trong bài báo giới thiệu pass^k làm được khoảng 61% nhiệm vụ chăm sóc khách hàng của một cửa hàng trực tuyến khi chạy một lần, nhưng chưa tới 25% nếu phải đúng tám lần liên tiếp. Hãy chạy lặp lại ngay cả khi temperature bằng 0. Khi đó đáng lẽ mô hình luôn cho cùng một câu trả lời, nhưng trên thực tế những sai khác làm tròn rất nhỏ trên phần cứng có thể làm nó thay đổi ([[Decoding and Sampling]]).

## Đánh giá agent {#evaluating-agents}

Một [[LLM Agents and Tool Use|agent]] là một mô hình chạy trong vòng lặp cùng các công cụ, nên điểm số của nó thuộc về cả mô hình lẫn phần khung bao quanh mô hình, gọi là **scaffold** (hay agent harness): phần chỉ dẫn cố định đưa ra lúc đầu (system prompt), các công cụ, những bước trước đó nào được giữ lại trong đầu vào của mô hình, và giới hạn về số bước và thời gian. Trong Hình 5, chỉ riêng việc đổi scaffold đã làm một số mô hình tăng tới 10 điểm và một số khác giảm tới 13 điểm, và vì thế mô hình trông có vẻ tốt nhất cũng đổi theo.

<figure class="nb-fig">
<svg viewBox="0 0 520 300" width="520" role="img" aria-label="Tỷ lệ làm được theo tổng chi phí trên 300 nhiệm vụ web của chín cấu hình mô hình, mỗi cấu hình chạy trong hai scaffold và được nối bằng một đoạn thẳng">
<line class="grid" x1="60" y1="250.0" x2="480" y2="250.0"/>
<text class="ts" text-anchor="end" x="52" y="254.0">15%</text>
<line class="grid" x1="60" y1="213.3" x2="480" y2="213.3"/>
<text class="ts" text-anchor="end" x="52" y="217.3">20%</text>
<line class="grid" x1="60" y1="176.7" x2="480" y2="176.7"/>
<text class="ts" text-anchor="end" x="52" y="180.7">25%</text>
<line class="grid" x1="60" y1="140.0" x2="480" y2="140.0"/>
<text class="ts" text-anchor="end" x="52" y="144.0">30%</text>
<line class="grid" x1="60" y1="103.3" x2="480" y2="103.3"/>
<text class="ts" text-anchor="end" x="52" y="107.3">35%</text>
<line class="grid" x1="60" y1="66.7" x2="480" y2="66.7"/>
<text class="ts" text-anchor="end" x="52" y="70.7">40%</text>
<line class="grid" x1="60" y1="30.0" x2="480" y2="30.0"/>
<text class="ts" text-anchor="end" x="52" y="34.0">45%</text>
<line class="ax" x1="60" y1="250" x2="480" y2="250"/>
<line class="ax" x1="60" y1="30" x2="60" y2="250"/>
<line class="ax" x1="106.6" y1="250" x2="106.6" y2="254"/>
<text class="ts tc" x="106.6" y="267">200</text>
<line class="ax" x1="219.0" y1="250" x2="219.0" y2="254"/>
<text class="ts tc" x="219.0" y="267">400</text>
<line class="ax" x1="331.4" y1="250" x2="331.4" y2="254"/>
<text class="ts tc" x="331.4" y="267">800</text>
<line class="ax" x1="443.8" y1="250" x2="443.8" y2="254"/>
<text class="ts tc" x="443.8" y="267">1,600</text>
<text class="ts tc" x="270" y="287">chi phí chạy cả benchmark (đô la Mỹ, thang log)</text>
<text class="ts" x="8" y="18">tỷ lệ nhiệm vụ làm được</text>
<line class="c2" x1="81.3" y1="49.8" x2="318.0" y2="125.3"/>
<line class="c1" x1="140.3" y1="90.9" x2="441.5" y2="66.7"/>
<line class="c1" x1="186.1" y1="90.9" x2="444.8" y2="71.8"/>
<line class="c1" x1="205.3" y1="137.8" x2="390.5" y2="71.8"/>
<line class="c1" x1="168.0" y1="152.5" x2="355.2" y2="79.1"/>
<line class="c2" x1="148.4" y1="74.0" x2="207.1" y2="147.3"/>
<line class="c3" x1="156.0" y1="137.8" x2="133.9" y2="93.8"/>
<line class="c2" x1="128.6" y1="125.3" x2="171.3" y2="213.3"/>
<line class="c2" x1="72.8" y1="127.5" x2="107.8" y2="225.8"/>
<circle class="f2" cx="81.3" cy="49.8" r="4"/>
<circle class="f1" cx="140.3" cy="90.9" r="4"/>
<circle class="f1" cx="186.1" cy="90.9" r="4"/>
<circle class="f1" cx="205.3" cy="137.8" r="4"/>
<circle class="f1" cx="168.0" cy="152.5" r="4"/>
<circle class="f2" cx="148.4" cy="74.0" r="4"/>
<circle class="f3" cx="156.0" cy="137.8" r="4"/>
<circle class="f2" cx="128.6" cy="125.3" r="4"/>
<circle class="f2" cx="72.8" cy="127.5" r="4"/>
<rect class="f2" x="314.0" y="121.3" width="8" height="8"/>
<rect class="f1" x="437.5" y="62.7" width="8" height="8"/>
<rect class="f1" x="440.8" y="67.8" width="8" height="8"/>
<rect class="f1" x="386.5" y="67.8" width="8" height="8"/>
<rect class="f1" x="351.2" y="75.1" width="8" height="8"/>
<rect class="f2" x="203.1" y="143.3" width="8" height="8"/>
<rect class="f3" x="129.9" y="89.8" width="8" height="8"/>
<rect class="f2" x="167.3" y="209.3" width="8" height="8"/>
<rect class="f2" x="103.8" y="221.8" width="8" height="8"/>
<text class="ts" x="90" y="46">GPT-5</text>
<text class="ts" x="326" y="129">GPT-5</text>
<text class="ts" x="155" y="63">o3</text>
<text class="ts" x="216" y="160">o3</text>
<text class="ts" text-anchor="end" x="478" y="54">Claude Sonnet 4</text>
<text class="ts" x="348" y="98">Claude 3.7 Sonnet</text>
<text class="ts" text-anchor="end" x="126" y="88">GPT-4.1</text>
<text class="ts" x="181" y="208">o4-mini, nỗ lực cao</text>
<text class="ts" x="117" y="231">o4-mini, nỗ lực thấp</text>
<circle class="cm" cx="342" cy="187" r="4"/><text class="ts" x="354" y="191">scaffold SeeAct</text>
<rect class="cm" x="338" y="198" width="8" height="8"/><text class="ts" x="354" y="206">scaffold Browser-Use</text>
</svg>
<figcaption>Hình 5. Chín cấu hình mô hình trên cùng 300 nhiệm vụ web trong hai scaffold, SeeAct (hình tròn) và Browser-Use (hình vuông). Browser-Use có lợi cho các mô hình Claude (xanh dương, mỗi mô hình chạy cả khi bật và khi tắt chế độ suy nghĩ), bất lợi cho các reasoning model của OpenAI (cam), và thường tốn kém hơn: hai kết quả cao nhất, 42% và 40%, tốn lần lượt 171 và 1,577 đô la. Mỗi điểm số có khoảng tin cậy 95% khoảng ±5 điểm, nên hãy đọc xu hướng chung, đừng đọc từng khoảng chênh riêng lẻ.
<span class="nb-credit">Dữ liệu: Kapoor et al. (2025), <a href="https://arxiv.org/abs/2510.11977">Holistic Agent Leaderboard</a>, Table A16. Không vẽ: hai mô hình chỉ chạy trong một scaffold, và Gemini 2.0 Flash, nằm ngoài trục với 27% và 29% mà tốn chưa tới 10 đô la. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

**Chấm trạng thái cuối cùng.** Kiểm tra những gì agent để lại, chứ không phải những gì nó nói: chạy các test, hoặc so cơ sở dữ liệu với trạng thái mà nó phải đạt tới. Chỉ chấm các bước nó đã đi ở những chỗ có bước bắt buộc hoặc bị cấm, vì một agent giỏi có thể đạt mục tiêu theo một cách mà bạn không nghĩ tới. Mỗi lần chạy phải bắt đầu từ một bản sao mới của môi trường.

**Kiểm tra chính bộ test trước.** Lời giải tham chiếu phải qua mọi nhiệm vụ, còn một agent không làm gì thì không được qua nhiệm vụ nào. Trên một bộ nhiệm vụ dịch vụ hàng không, agent không làm gì vẫn đạt 38%, vì những yêu cầu đúng ra phải bị từ chối lại được tính là đã giải khi không có gì thay đổi ([Zhu và cộng sự, 2025](https://arxiv.org/abs/2507.02825)). Những nhiệm vụ như vậy nên đòi hỏi một lời từ chối rõ ràng. Nếu một LLM khác đóng vai người dùng, hãy kiểm tra cả nó: trong hai bộ test, người dùng mô phỏng mắc lỗi ở 40 đến 47% số cuộc hội thoại, và làm cho 12 đến 13% không thể giải được ([Barres và cộng sự, 2025](https://arxiv.org/abs/2506.07982)). Sau đó hãy đọc một số bản ghi, tức toàn bộ những gì agent đã làm và đã thấy trong một lần chạy: chúng cho biết lỗi nằm ở agent, ở công cụ hay ở bộ chấm.

**Báo cáo chi phí bên cạnh độ chính xác.** Thử lại, thêm bước và nghĩ lâu hơn có thể mua được độ chính xác: một reasoning model có trọng số mở (open-weight) đạt 67% trên một bộ câu hỏi khoa học khó khi được đặt để nghĩ ít (mức nỗ lực thấp) và 80% khi được đặt để nghĩ lâu (mức nỗ lực cao) ([OpenAI, 2025](https://arxiv.org/abs/2508.10925)). Nhưng cũng có khi chẳng mua được gì: trong nghiên cứu của Hình 5, tăng mức nỗ lực không đem lại cải thiện ở 21 trong 36 phép so sánh. Hãy nêu rõ giới hạn số token và số bước (câu trả lời bị cắt vì chạm giới hạn được tính là sai), báo cáo chi phí trung bình mỗi nhiệm vụ, và so sánh các hệ thống ở cùng mức chi phí.

## Một điểm số bất định đến mức nào? {#how-uncertain-is-a-score}

### Sai số chuẩn của độ chính xác {#the-standard-error-of-an-accuracy}

Nếu $$n$$ câu hỏi là một mẫu ngẫu nhiên và kết quả của câu $$i$$ là $$X_i \in \{0, 1\}$$ (1 nếu đúng), thì điểm số $$\hat a = \frac{1}{n} \sum_i X_i$$ là tỷ lệ các số 1. Gọi $$a$$ là độ chính xác thật, tức con số bạn sẽ nhận được nếu có vô số câu hỏi. Mỗi $$X_i$$ bằng 1 với xác suất $$a$$ và có phương sai $$a(1 - a)$$. Lấy trung bình $$n$$ giá trị độc lập thì phương sai này được chia cho $$n$$ ([[Expectation and Variance#Averaging shrinks noise|phương sai của trung bình]]). Căn bậc hai của nó là sai số điển hình của điểm số, tức **sai số chuẩn** (standard error):

$$
\mathrm{SE}(\hat a) = \sqrt{\frac{a (1 - a)}{n}} ,
$$

và theo [[Gaussian Distribution#The central limit theorem|định lý giới hạn trung tâm]], một khoảng tin cậy 95% xấp xỉ là $$\hat a \pm 1.96\, \mathrm{SE}$$. Sai số chuẩn lớn nhất khi $$a = 0.5$$. Với 164 câu hỏi của HumanEval, nó là $$\sqrt{0.5 \cdot 0.5 / 164} = 0.039$$, tức 3.9 điểm, và khoảng tin cậy trải ra $$1.96 \cdot 3.9 = 7.7$$ điểm về mỗi phía (nửa độ rộng của nó). Bảng dưới đây cho các con số tương tự với hai tập test lớn hơn; GSM8K gồm các bài toán đố bậc phổ thông.

| benchmark | số câu hỏi kiểm tra $$n$$ | SE tại 50% | nửa độ rộng khoảng tin cậy 95% |
|---|---|---|---|
| HumanEval | 164 | 3.9 điểm | ±7.7 điểm |
| GSM8K | 1,319 | 1.4 điểm | ±2.7 điểm |
| MMLU | khoảng 14,000 | 0.4 điểm | ±0.8 điểm |

Chênh lệch một điểm trên HumanEval không thể phân biệt được với nhiễu; trên MMLU thì có thể là thật. Câu hỏi thường đi theo nhóm (nhiều câu hỏi về cùng một đoạn văn, nhiều câu được sinh từ cùng một mẫu), và một mô hình hiểu sai đoạn văn sẽ sai hết các câu đó cùng lúc. Mười câu như vậy cho bạn biết ít hơn mười câu không liên quan, nên sai số chuẩn thật lớn hơn công thức nói. **Sai số chuẩn theo cụm** (clustered standard error) sửa điều này bằng cách coi mỗi nhóm, chứ không phải mỗi câu hỏi, là một đơn vị độc lập.

### Thêm câu hỏi có lợi hơn thêm mẫu {#more-questions-beat-more-samples}

Khi lấy mẫu với $$T > 0$$, điểm số nhiễu vì hai lý do:

- **Câu hỏi nào được rút ra.** Do may rủi, benchmark có thể chứa nhiều câu dễ hơn bình thường.
- **May rủi trong từng câu trả lời.** Cùng một mô hình trả lời cùng một câu hỏi mỗi lần một khác.

Hỏi mỗi câu nhiều lần thì loại may rủi thứ hai được trung bình hóa bớt đi. Việc đó không giúp gì cho loại thứ nhất. Giả sử một mô hình giải được một nửa số câu hỏi với xác suất 0.9 và nửa còn lại với xác suất 0.3, nên điểm thật của nó là $$(0.9 + 0.3)/2 = 60\%$$. Khi đó sai số chuẩn của điểm đo được là:

| số câu hỏi | số mẫu mỗi câu | sai số chuẩn |
|---|---|---|
| 100 | 1 | 4.9 điểm |
| 100 | 10 | 3.2 điểm |
| 100 | không giới hạn | 3.0 điểm |
| 1,000 | 1 | 1.5 điểm |

Hàng thứ hai và hàng cuối tốn cùng 1,000 câu trả lời. Dùng chúng cho các câu hỏi mới có lợi hơn nhiều.

**Tổng quát**, giả sử câu hỏi $$i$$ có xác suất thành công $$p_i$$ (thay đổi giữa các câu hỏi), và được chấm bằng trung bình $$s_i$$ của $$m$$ mẫu. Định luật phương sai toàn phần tách phương sai điểm của một câu hỏi thành hai phần đó, phần do câu hỏi trước, phần do lấy mẫu sau:

$$
\mathrm{Var}(s_i) = \mathrm{Var}\big(\mathbb{E}[s_i \mid p_i]\big) + \mathbb{E}\big[\mathrm{Var}(s_i \mid p_i)\big]
$$

$$
= \mathrm{Var}(p_i) + \frac{\mathbb{E}[p_i (1 - p_i)]}{m} .
$$

Trong ví dụ, $$p_i$$ luôn cách giá trị trung bình 0.6 của nó đúng 0.3, nên $$\mathrm{Var}(p_i) = 0.3^2 = 0.09$$. Trung bình thứ hai là $$(0.9 \cdot 0.1 + 0.3 \cdot 0.7)/2 = 0.15$$. Vậy tổng là $$0.09 + 0.15/m$$. Lấy trung bình trên $$n$$ câu hỏi độc lập sẽ chia nó cho $$n$$, và căn bậc hai cho ra bảng trên: với $$n = 100$$ và $$m = 10$$, ta được $$\sqrt{(0.09 + 0.015)/100} = 0.032$$, tức 3.2 điểm. Lấy thêm mẫu cho mỗi câu hỏi chỉ làm nhỏ số hạng thứ hai. Vì vậy lấy vài mẫu cho mỗi câu hỏi giúp giảm may rủi trong câu trả lời, nhưng không thể làm một benchmark 164 câu chính xác ngang một benchmark 14,000 câu.

### So sánh hai mô hình trên cùng câu hỏi {#comparing-two-models-on-the-same-questions}

Có những câu hỏi khó với mọi mô hình. Nếu một benchmark tình cờ chứa nhiều câu như vậy, điểm của cả hai mô hình cùng giảm, còn khoảng cách giữa chúng hầu như không đổi. Hai khoảng tin cậy riêng rẽ bỏ qua điều này và làm khoảng cách trông kém chắc chắn hơn thực tế. Vì vậy hãy so sánh hai mô hình theo từng câu hỏi.

**Tính tay.** Trên 500 câu hỏi, mô hình A đạt 70% và mô hình B đạt 75%. Có 45 câu B đúng mà A sai, 20 câu A đúng mà B sai, và hai mô hình cho cùng kết quả ở 435 câu còn lại.

Gán cho mỗi câu hỏi một hiệu $$D_i = X_i^{B} - X_i^{A}$$: bằng $$1$$ nếu chỉ B đúng, $$-1$$ nếu chỉ A đúng, $$0$$ nếu hai mô hình cho cùng kết quả. Hiệu trung bình là $$\bar D = (45 - 20)/500 = 0.05$$. Để tính phương sai, ta cần trung bình của các bình phương, $$\overline{D^2}$$. Bình phương $$D_i^2$$ bằng 1 ở $$45 + 20 = 65$$ câu mà hai mô hình bất đồng và bằng 0 ở mọi câu khác, nên

$$
\mathrm{Var}(D) = \overline{D^2} - \bar D^2 = \frac{65}{500} - 0.05^2 = 0.1275 ,
$$

$$
\mathrm{SE}(\bar D) = \sqrt{0.1275 / 500} = 0.016 .
$$

Mức cải thiện cách số 0 một khoảng $$z = 0.05 / 0.016 = 3.1$$ sai số chuẩn, và khoảng tin cậy 95% của nó là $$5 \pm 1.96 \cdot 1.6$$, tức từ 1.9 đến 8.1 điểm. Khoảng này không chứa số 0, nên khó có thể giải thích mức cải thiện chỉ bằng may mắn với các câu hỏi.

Giờ giả sử ta bỏ qua việc hai mô hình trả lời cùng những câu hỏi. Khi đó phương sai của hai điểm số chỉ việc cộng lại, và sai số chuẩn sẽ là $$\sqrt{0.7 \cdot 0.3/500 + 0.75 \cdot 0.25/500} = 0.028$$, cho $$z = 1.8$$ và một khoảng tin cậy chứa cả số 0.

**Vì sao ghép cặp có lợi.** Phương sai của một hiệu là $$\mathrm{Var}(X^B) + \mathrm{Var}(X^A) - 2\,\mathrm{Cov}(X^A, X^B)$$. Số hạng cuối, hiệp phương sai, là số dương khi hai mô hình thường cùng đúng và cùng sai ở những câu như nhau. Thường thì đúng là vậy, và trừ nó đi làm phương sai nhỏ lại. Chỉ 65 câu mà hai mô hình bất đồng mới cho biết mô hình nào tốt hơn. Kiểm định dùng đúng những câu này, ở đây là 45 so với 20, gọi là **kiểm định McNemar**, và bài [[Experiments and Statistics]] trình bày chung về kiểm định ghép cặp, seed và so sánh bội.

## Contamination: câu hỏi test lọt vào dữ liệu huấn luyện {#contamination}

Kho dữ liệu pretraining được thu thập từ web, mà câu hỏi benchmark cũng nằm trên web: trong repository gốc, trong các bài báo, trong các bài blog bàn về chúng. Một mô hình đã thấy một câu hỏi kiểm tra khi huấn luyện có thể trả lời nó bằng trí nhớ. Hiện tượng này gọi là **contamination**, và khi đó điểm số một phần đo trí nhớ chứ không đo năng lực.

**Phát hiện.** Bài báo GPT-3 tìm trong dữ liệu huấn luyện các 13-gram của benchmark, tức những đoạn 13 từ liên tiếp xuất hiện ở cả hai bên. Sau đó họ báo cáo thêm điểm trên những câu hỏi "sạch", không có đoạn trùng nào như vậy. Khi không có quyền truy cập dữ liệu huấn luyện, có thể kiểm tra việc học thuộc trực tiếp: đưa cho mô hình nửa đầu một câu hỏi kiểm tra và xem nó có viết tiếp nguyên văn phần còn lại không, hoặc so sánh loss của nó trên câu hỏi gốc với loss trên các bản diễn đạt lại (loss thấp hơn hẳn trên đúng câu chữ gốc gợi ý rằng nó đã từng thấy câu đó). Một số benchmark đặt một **chuỗi canary** vào file của mình, tức một mã ngẫu nhiên dài không xuất hiện ở đâu khác. Người làm dữ liệu huấn luyện có thể tìm mã này và loại các file đó ra. Một mô hình viết ra được mã này hẳn đã thấy các file đó.

**Phòng tránh.** Giữ một tập test riêng tư không bao giờ xuất hiện trên mạng. Dùng các benchmark được làm mới theo thời gian và chỉ đánh giá trên các câu được công bố sau ngày mà dữ liệu huấn luyện của mô hình kết thúc (training cutoff), như LiveCodeBench làm với các bài thi lập trình. Viết lại các câu hỏi bằng câu chữ và con số khác. Người huấn luyện mô hình thì có thể làm decontamination, tức là loại bỏ những tài liệu trùng với các tập test đã biết, bằng chính kỹ thuật phát hiện văn bản gần trùng nhau dùng trong [[Data Quality|deduplication]] (khử trùng lặp).

**Agent có thể tra đáp án.** Một mô hình có công cụ còn có thể tìm thấy đáp án ngay trong lúc làm bài: trên web, trong các commit về sau của repository, trong những file còn sót lại. Trong một đợt kiểm tra ba mô hình lập trình mở, trên một benchmark có tới 72% số lần chạy giải được nhiệm vụ nhờ tra cứu như vậy hoặc nhờ code mà mô hình nhớ lại từ dữ liệu huấn luyện, nhưng trên benchmark thứ hai thì nhiều nhất chỉ 8% ([Ludwig và cộng sự, 2026](https://arxiv.org/abs/2609.06780)). Hãy chặn những truy cập mà nhiệm vụ không cần, ghi rõ trong phần chỉ dẫn rằng không được tra cứu lời giải, và rà các bản ghi để tìm những lần tra cứu như vậy.

Vấn đề rộng hơn là **overfitting benchmark** dù không có rò rỉ nào: khi cả cộng đồng tinh chỉnh kiến trúc, tỷ lệ pha trộn dữ liệu và prompt dựa trên cùng một tập test công khai trong nhiều năm, tập test dần biến thành tập validation: người ta đưa ra lựa chọn dựa trên nó, nên một phần điểm số đến từ việc khớp với đúng những câu hỏi này ([[Train, Validation and Test Sets]]). Tác hại lớn đến đâu thì chưa rõ: với ImageNet, một tập kiểm tra mới làm mọi điểm giảm nhưng giữ nguyên thứ tự các mô hình ([[Benchmarking#Do test sets wear out?|Benchmarks]]).

## Benchmark bão hòa và đáp án sai {#saturated-benchmarks-and-wrong-answer-keys}

Chính benchmark cũng có lỗi ([[Data Quality]]): **đáp án lưu sẵn** (answer key, dùng để so với câu trả lời của mô hình) bị sai, hoặc câu hỏi mơ hồ hay tự mâu thuẫn. Các đợt kiểm tra lại tìm thấy những lỗi như vậy ở 27 trên 300 câu hỏi của GSM8K ([Vendrow và cộng sự, 2025](https://arxiv.org/abs/2502.03461)) và ở khoảng 6.5% số câu của MMLU ([Gema và cộng sự, 2024](https://arxiv.org/abs/2406.04127)). Khi các mô hình chỉ đạt khoảng 60% thì điều đó hầu như không quan trọng, nhưng ở gần đỉnh nó che mất sự khác biệt.

**Tính tay.** Trong 1,000 câu hỏi có 50 câu mang đáp án sai, nên câu trả lời đúng cho những câu đó lại bị chấm là sai. Mô hình A làm đúng 96% của 950 câu còn lại, mô hình B làm đúng 98%, nên chúng mắc $$0.04 \cdot 950 = 38$$ và $$0.02 \cdot 950 = 19$$ lỗi thật. Benchmark cộng thêm 50 đáp án sai cho cả hai và báo cáo tỷ lệ lỗi $$88/1{,}000 = 8.8\%$$ và $$69/1{,}000 = 6.9\%$$. Vậy B mắc ít lỗi hơn A một nửa, nhưng trông như chỉ ít hơn một phần năm. Một mô hình trả lời đúng cả 1,000 câu sẽ đạt 95% ở đây. Điểm cao hơn nghĩa là mô hình còn đưa ra cả những đáp án sai lưu sẵn, nên nhiều khả năng nó đã học thuộc chúng.

Một benchmark **bão hòa** khi các mô hình tốt nhất đã ở gần điểm cao nhất có thể đạt đến nỗi nó không còn phân biệt được chúng. Hãy kiểm tra lại những câu mà các mô hình mạnh làm sai, công bố bản sửa, rồi chuyển sang một bộ test khó hơn, sau khi đã kiểm tra cả bộ test đó. Năm 2026, OpenAI ngừng báo cáo điểm trên một benchmark lập trình phổ biến sau khi phát hiện dấu hiệu contamination, cùng sai sót ở ít nhất 59% trong số 138 bài mà một mô hình mạnh thường làm sai ([báo cáo kiểm tra](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)), và sau đó kết luận rằng khoảng 30% số bài của benchmark mà họ từng khuyên dùng thay thế cũng bị hỏng ([báo cáo kiểm tra](https://openai.com/index/separating-signal-from-noise-coding-evaluations)).

## Câu trả lời mở và LLM-as-judge {#open-ended-answers-and-llm-as-judge}

Bản tóm tắt, câu trả lời chat hay bài luận không có một đáp án đúng duy nhất. Đánh giá của con người là thứ ta tin nhất ở đây, nhưng chậm và đắt, nên người ta thường dùng một LLM mạnh làm **giám khảo** (judge): cho câu hỏi và một câu trả lời, nó chấm một điểm số (chấm từng câu, pointwise); cho hai câu trả lời, nó nói câu nào tốt hơn (so sánh cặp, pairwise).

Zheng và cộng sự (2023) so sánh giám khảo LLM với con người trên hai nguồn: MT-Bench, một bộ câu hỏi nhiều lượt do họ viết, và Chatbot Arena, một trang web nơi người dùng bình chọn câu trả lời tốt hơn trong hai câu. Họ nhận thấy một giám khảo mạnh (GPT-4 vào thời điểm đó) đồng ý với lựa chọn của con người thường xuyên ngang với mức những người chấm đồng ý với nhau: trên dữ liệu của họ là 85% so với 81% nếu bỏ qua các trường hợp hòa, và 66% so với 63% nếu tính cả hòa. Họ cũng ghi nhận các thiên kiến (bias) của nó:

- **Thiên kiến vị trí** (position bias): ưu tiên câu trả lời được hiển thị trước (hoặc sau), bất kể nội dung.
- **Thiên kiến dài dòng** (verbosity bias): ưu tiên câu trả lời dài hơn, chi tiết hơn, ngay cả khi phần thêm vào không có giá trị gì.
- **Thiên kiến tự đề cao** (self-enhancement bias): ưu tiên câu trả lời do chính nó viết. Họ nghi ngờ có thiên kiến này, nhưng dữ liệu quá ít để khẳng định.

**Cách giảm bớt.** Chạy mỗi phép so sánh cặp hai lần với thứ tự đảo ngược, và chỉ tính thắng khi cùng một câu trả lời thắng cả hai lần (nếu không thì tính hòa). Cho giám khảo một bảng tiêu chí (rubric, giải thích ở dưới) hoặc một câu trả lời đúng để so. Yêu cầu nó giải thích ngắn gọn trước khi đưa ra phán quyết. Trên hết, hãy **kiểm chứng giám khảo so với con người** trên một mẫu thuộc chính bài toán của bạn: đo tỷ lệ đồng thuận (hoặc hệ số kappa của Cohen, có trừ đi phần đồng thuận do ngẫu nhiên), và xem xét các trường hợp bất đồng. Một giám khảo đồng ý 85% trên tổng thể vẫn có thể sai một cách có hệ thống ở đúng những trường hợp bạn quan tâm, chẳng hạn chấm điểm cao cho lời khuyên y tế tự tin nhưng sai.

### Chấm bằng bảng tiêu chí {#grading-with-a-rubric}

Hai người chấm hiếm khi hiểu điểm 7 trên 10 theo cùng một nghĩa. Một **bảng tiêu chí (rubric)** là danh sách các tiêu chí nhỏ, mỗi tiêu chí chỉ trả lời có hoặc không và mang trọng số theo mức quan trọng; tiêu chí mô tả một lỗi thì có trọng số âm. Điểm số bằng số điểm đạt được chia cho số điểm cao nhất có thể đạt. Gọi $$w_i$$ là trọng số của tiêu chí thứ $$i$$, và $$z_i$$ bằng 1 nếu câu trả lời khớp với tiêu chí đó, bằng 0 nếu không. Tổng ở mẫu số chỉ tính các trọng số dương:

$$
s = \frac{\sum_i w_i z_i}{\sum_{i:\, w_i > 0} w_i} , \qquad z_i \in \{0, 1\} .
$$

**Tính tay.** Một mô hình được hỏi liệu B có thật sự hơn A trong phép so sánh 500 câu hỏi ở trên hay không:

| tiêu chí | trọng số | có không? | điểm |
|---|---|---|---|
| so sánh hai mô hình theo từng câu hỏi | 4 | có | 4 |
| đưa ra khoảng tin cậy cho mức cải thiện | 3 | có | 3 |
| nói rằng chỉ 65 câu bất đồng mới có ý nghĩa | 3 | không | 0 |
| khẳng định nhiều hơn những gì dữ liệu cho thấy | −4 | có | −4 |

Số điểm đạt được là $$4 + 3 + 0 - 4 = 3$$ và số điểm cao nhất có thể đạt là $$4 + 3 + 3 = 10$$. Vậy điểm số là $$3/10 = 0.3$$, dù câu trả lời đạt hai trong ba tiêu chí tốt: một lỗi duy nhất làm mất 4 điểm. Hãy viết các tiêu chí trước khi đọc bất kỳ câu trả lời nào, và viết sao cho hai người chấm sẽ quyết định giống nhau ("có nêu cỡ mẫu", chứ không phải "chặt chẽ").

### Kiểm tra giám khảo bằng kappa của Cohen {#checking-the-judge-with-cohens-kappa}

Tỷ lệ đồng thuận thô làm giám khảo trông giỏi hơn thực tế khi một loại phán quyết chiếm đa số. Giả sử một người và giám khảo cùng xét 100 tiêu chí:

| | giám khảo: đạt | giám khảo: không đạt | tổng |
|---|---|---|---|
| người: đạt | 78 | 4 | 82 |
| người: không đạt | 11 | 7 | 18 |
| tổng | 89 | 11 | 100 |

Hai bên đồng ý ở $$78 + 7 = 85$$ trên 100 tiêu chí, nên mức đồng thuận quan sát được là $$p_o = 0.85$$. Nhưng người chấm nói "đạt" 82% số lần, còn giám khảo 89%. Nếu họ quyết định mà không nhìn câu trả lời, cả hai sẽ cùng nói "đạt" với xác suất $$0.82 \cdot 0.89$$ và cùng nói "không đạt" với xác suất $$0.18 \cdot 0.11$$. Vậy chỉ riêng ngẫu nhiên cũng khiến họ đồng ý với xác suất

$$
p_e = 0.82 \cdot 0.89 + 0.18 \cdot 0.11 = 0.75 ,
$$

và **hệ số kappa của Cohen** là phần đồng thuận vượt trên mức ngẫu nhiên, tính theo tỷ lệ so với mức vượt tối đa có thể:

$$
\kappa = \frac{p_o - p_e}{1 - p_e} = \frac{0.85 - 0.75}{1 - 0.75} = 0.40 .
$$

Giám khảo chỉ đạt được 0.10 trong 0.25 có thể vượt trên mức ngẫu nhiên. Ở đây, một giám khảo lúc nào cũng nói "đạt" sẽ đồng ý 82% số lần, nhưng ngẫu nhiên cũng cho nó 82%, nên $$\kappa$$ của nó bằng 0. Hãy xem cả hướng của lỗi: giám khảo trong bảng trên cho qua 95% số tiêu chí đạt (78 trên 82) nhưng cũng cho qua 61% số tiêu chí không đạt (11 trên 18). Sự dễ dãi đó che mất khác biệt. Giả sử trong 100 tiêu chí, mô hình B đạt nhiều hơn mô hình A 10 tiêu chí. Với B, giám khảo cho qua $$10 \cdot 0.95 = 9.5$$ trong mười tiêu chí này. Nhưng với A, vốn không đạt chúng, giám khảo cũng cho qua $$10 \cdot 0.61 = 6.1$$. Vậy giám khảo chỉ báo cáo chênh lệch 3.4 điểm thay vì 10.

Đòi $$\kappa$$ bằng 1 là không công bằng, vì con người cũng không hoàn toàn đồng ý với nhau. Hãy so nó với $$\kappa$$ giữa hai người. Trên các câu hỏi về luật và tài chính, hai chuyên gia đạt 0.59 với nhau, còn các giám khảo tốt nhất đạt 0.60 với họ ([Akyürek và cộng sự, 2025](https://arxiv.org/abs/2511.11562)).

### Từ phiếu bầu theo cặp đến bảng xếp hạng {#from-pairwise-votes-to-a-leaderboard}

Chatbot Arena (từ năm 2026 mang tên Arena) cho người dùng xem câu trả lời của hai mô hình ẩn danh cho chính prompt của họ và hỏi câu nào tốt hơn. Để biến rất nhiều phiếu bầu như vậy thành một bảng xếp hạng, người ta dùng đúng mô hình **Bradley–Terry** giống như reward model trong [[RLHF and DPO#Step 2: a reward model from comparisons|RLHF]]: mỗi mô hình có một con số $$r$$, gọi là điểm xếp hạng (rating), và hai điểm càng cách xa nhau thì mô hình điểm cao hơn càng chắc thắng:

$$
P(\text{A beats B}) = \sigma(r_A - r_B) ,
$$

trong đó $$\sigma(x) = 1/(1 + e^{-x})$$ là hàm sigmoid, biến một số bất kỳ thành một xác suất: hai điểm bằng nhau cho $$\sigma(0) = 0.5$$. Các điểm xếp hạng được tìm bằng [[Logistic Regression|logistic regression]], sao cho các phiếu đã bầu có xác suất cao nhất có thể. Chúng được báo cáo theo thang Elo quen thuộc trong cờ vua. Ở đó điểm được ký hiệu là $$R$$, và $$P(\text{A beats B}) = 1 / (1 + 10^{(R_B - R_A)/400})$$. Chênh 100 điểm thì A thắng $$1/(1 + 10^{-0.25}) = 64\%$$ số lần, chênh 200 điểm thì 76%. Điểm xếp hạng đi kèm khoảng tin cậy, và nếu khoảng tin cậy của hai mô hình chồng lên nhau thì các phiếu bầu chưa cho thấy rõ mô hình nào tốt hơn.

Điểm xếp hạng còn phụ thuộc vào việc ai bỏ phiếu và người dùng gõ những prompt nào. Con người thích những câu trả lời dài và được trình bày đẹp, nên Arena đưa thêm độ dài và cách trình bày vào phép hồi quy như các số hạng phụ, nhờ đó loại bớt một phần sở thích này khỏi điểm xếp hạng ([style control](https://arena.ai/blog/style-control/)). Ngoài ra, một nhà cung cấp thử nhiều phiên bản riêng tư nhưng chỉ công bố phiên bản tốt nhất sẽ có một điểm xếp hạng phần nào nhờ may mắn ([Singh và cộng sự, 2025](https://arxiv.org/abs/2504.20879)), trừ khi điểm đó được đo lại bằng các phiếu bầu mới.

## Đánh giá bởi con người là bước kiểm tra cuối cùng {#human-evaluation-as-the-final-check}

Khi một quyết định thực sự quan trọng, chẳng hạn đưa một mô hình đến người dùng hay so sánh hai chiến lược fine-tuning trong một bài báo, hãy kết thúc bằng một đợt đánh giá bởi con người, trên những prompt chưa từng dùng trước đó:

- **Ẩn danh và đặt cạnh nhau.** Người chấm thấy hai đầu ra theo thứ tự ngẫu nhiên, không biết mô hình nào tạo ra cái nào.
- **Prompt thật, được giữ riêng.** Dùng prompt lấy từ đúng tình huống sử dụng thực tế, thu thập sau khi đã dừng phát triển và chưa bao giờ dùng để tinh chỉnh prompt.
- **Hướng dẫn rõ ràng và đo độ đồng thuận.** Viết bảng tiêu chí, cho hai người trở lên chấm một tập con, và báo cáo độ đồng thuận giữa những người chấm. Nếu những người chấm hay bất đồng, có lẽ câu hỏi chưa rõ. Điều đó không chứng tỏ các mô hình ngang nhau.
- **Đủ số lượng.** Sai số chuẩn ở trên cũng áp dụng ở đây. Nếu 55% trong 100 lần so sánh chọn B, khoảng tin cậy 95% là $$\pm 1.96 \sqrt{0.55 \cdot 0.45 / 100}$$, tức khoảng ±10 điểm. Nó trải từ 45% đến 65% và chứa 50%, nên có thể người chấm chẳng thích bên nào hơn.

Cuối cùng, hãy báo cáo đủ thông tin để người khác tái tạo được con số: prompt và số shot, quy tắc chấm, thiết lập giải mã và số mẫu, với agent thì thêm scaffold, các giới hạn và chi phí, phiên bản benchmark, một khoảng tin cậy, và những gì đã làm để xử lý contamination. HELM là một ví dụ về cách báo cáo này. Nó đánh giá nhiều mô hình bằng cùng một chương trình và cùng thiết lập, trên nhiều nhiệm vụ. Ngoài độ chính xác, nó còn đo nhiều thứ khác, chẳng hạn xác suất của mô hình có đáng tin không (hiệu chuẩn, calibration) và những thay đổi nhỏ ở đầu vào có làm đổi câu trả lời không (độ bền vững, robustness). Một con số duy nhất trên một benchmark duy nhất không cho thấy điều nào trong số này.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một agent đạt $$c = 3$$ trong $$n = 5$$ lần chạy ở một nhiệm vụ. Hãy tính ước lượng không chệch của pass@2 và của pass^2, rồi so sánh với các ước lượng thay thẳng ngây thơ (naive).</summary>

$$
\widehat{\text{pass@}2} = 1 - \frac{\binom{2}{2}}{\binom{5}{2}} = 1 - \frac{1}{10} = 0.9 ,
$$

$$
\widehat{p^2} = \frac{\binom{3}{2}}{\binom{5}{2}} = \frac{3}{10} = 0.3 .
$$

Các ước lượng naive là $$1 - 0.4^2 = 0.84$$, thấp hơn, và $$0.6^2 = 0.36$$, cao hơn, đúng như ta chờ đợi: với $$k \ge 2$$, tính trung bình thì pass@k ngây thơ quá thấp còn pass^k ngây thơ quá cao. Ở đây $$\binom{2}{2}$$ đếm các cặp mà cả hai lần chạy đều thất bại, $$\binom{3}{2}$$ đếm các cặp mà cả hai lần đều đạt, và $$\binom{5}{2} = 10$$ đếm mọi cặp (xem [Bộ ước lượng không chệch](#the-unbiased-estimator) và [Lần nào cũng thành công](#succeeding-every-time-passk)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao so sánh hai mô hình theo từng câu hỏi lại chính xác hơn so sánh hai độ chính xác với hai khoảng tin cậy riêng?</summary>

Hai mô hình trả lời cùng một bộ câu hỏi, và câu dễ câu khó khiến lỗi của chúng tương quan với nhau. Phương sai của hiệu theo từng câu bị trừ đi hai lần hiệp phương sai dương đó, nên nhỏ hơn tổng hai phương sai riêng. Chỉ những câu mà hai mô hình trả lời khác nhau mới cho biết mô hình nào tốt hơn (xem [So sánh hai mô hình trên cùng câu hỏi](#comparing-two-models-on-the-same-questions)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một nhóm chạy agent của mình 20 lần trên mỗi nhiệm vụ trong 100 nhiệm vụ, tính sai số chuẩn từ 2,000 kết quả, rồi kết luận mô hình của họ hơn mô hình của đối thủ. Sai ở đâu?</summary>

Nhiều lần chạy của cùng một nhiệm vụ không phải là nhiều nhiệm vụ. Chạy thêm chỉ làm nhỏ số hạng nhiễu do giải mã $$\mathbb{E}[p_i(1 - p_i)]/m$$; số hạng $$\mathrm{Var}(p_i)$$, đến từ việc những nhiệm vụ nào tình cờ có mặt trong benchmark, chỉ được chia cho số nhiệm vụ, ở đây là 100 (xem [Thêm câu hỏi có lợi hơn thêm mẫu](#more-questions-beat-more-samples)). Hơn nữa, điểm số còn thuộc về cả scaffold: muốn so sánh hai mô hình thì phải chạy chúng trong cùng một scaffold (xem [Đánh giá agent](#evaluating-agents)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn định dùng một LLM mạnh làm giám khảo để xem phiên bản chatbot nào trả lời prompt của người dùng tốt hơn. Cần làm gì trước khi tin vào phán quyết của nó?</summary>

Chạy mỗi phép so sánh hai lần với thứ tự câu trả lời đảo ngược và chỉ tính những lần thắng nhất quán, để khử thiên kiến vị trí; đưa cho giám khảo một bảng tiêu chí (rubric) hoặc câu trả lời mẫu; và để ý thiên kiến dài dòng cùng thiên kiến tự đề cao. Quan trọng nhất là nhờ người gán nhãn một mẫu prompt của chính bạn, đo mức đồng thuận của giám khảo với họ, bằng kappa chứ không chỉ bằng tỷ lệ thô (xem [Kiểm tra giám khảo](#checking-the-judge-with-cohens-kappa)). Sau đó đọc kỹ những chỗ bất đồng.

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
- [Yao et al., τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](https://arxiv.org/abs/2406.12045): chấm trạng thái cuối cùng, người dùng mô phỏng và pass^k.
- [Anthropic, Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents): hướng dẫn thực hành xây dựng bộ đánh giá cho agent.
- [Lee et al., How to Correctly Report LLM-as-a-Judge Evaluations](https://arxiv.org/abs/2511.21140): hiệu chỉnh điểm số theo hai tỷ lệ lỗi của giám khảo.
- [Miller, Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) (2024): sai số chuẩn, phân cụm và so sánh ghép cặp cho benchmark LLM, trình bày sâu hơn.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): phần bài giảng về đánh giá mô hình ngôn ngữ, bên cạnh huấn luyện và dữ liệu.
