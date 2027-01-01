---
title: In-Context Learning and Prompting
subtitle: "Học trong ngữ cảnh và viết prompt"
updated: 2027-01-01
order: 5
tags: [llms, prompting]
aliases: [In-Context Learning, Prompting, Few-Shot]
---
> **Vì sao quan trọng?** Một mô hình ngôn ngữ lớn có thể nắm được một tác vụ mới chỉ từ vài ví dụ gõ vào prompt. Không cần huấn luyện gì cả. Đây là cách rẻ nhất để điều chỉnh một mô hình, và là cách nên thử đầu tiên.

**Cần biết trước:** [[Language Models]] · [[Pretraining and Scaling Laws]] · [[Attention]]<br>**Đọc tiếp:** [[Fine-Tuning and LoRA]] · [[Retrieval-Augmented Generation]] · [[Reasoning and Chain-of-Thought]] · [[LLM Agents and Tool Use]]
{: .nb-path}

## Học mà không cần bước gradient {#learning-without-a-gradient-step}
Hãy đưa cho một mô hình ngôn ngữ ba dòng sau:

```text
sea otter → loutre de mer
cheese → fromage
peppermint →
```

Nó viết tiếp "menthe poivrée". Không ai nói rằng tác vụ là dịch sang tiếng Pháp, và không trọng số nào thay đổi. Mô hình tự suy ra tác vụ *từ prompt*. Đây là **in-context learning** (học trong ngữ cảnh), còn **prompting** là kỹ năng tận dụng khả năng đó.

Đây là một khả năng kỳ lạ. Mô hình chỉ được huấn luyện để đoán token kế tiếp. Và khả năng này xuất hiện theo kích thước:

<figure class="nb-fig">
<img src="/assets/img/notebook/in-context-learning-gpt3-examples-in-context.png" alt="Accuracy tính theo phần trăm theo số ví dụ trong ngữ cảnh K, trên trục log từ 0 đến khoảng 50, cho các mô hình GPT-3 có 1.3B, 13B và 175B tham số, mỗi mô hình có prompt bằng ngôn ngữ tự nhiên (nét liền) và không có prompt (nét đứt). Mô hình 175B tăng từ dưới 10% ở zero-shot lên khoảng 45% ở one-shot và khoảng 67% khi có nhiều ví dụ; mô hình 13B tăng chậm lên khoảng 25%; mô hình 1.3B luôn dưới 5%." width="640" loading="lazy">
<figcaption>Hình 1. Đường cong in-context learning của GPT-3 trên một tác vụ yêu cầu mô hình xóa các ký hiệu ngẫu nhiên bị chèn vào một từ. Trọng số không bao giờ thay đổi; chỉ có số ví dụ mẫu K trong prompt thay đổi. Mô hình 175B tiến bộ rõ rệt với mỗi ví dụ thêm vào, còn mô hình 1.3B gần như không tiến bộ. Phần mô tả tác vụ (nét liền) giúp ích nhiều nhất khi có ít hoặc không có ví dụ, và gần như không còn tác dụng khi đã có nhiều ví dụ.
<span class="nb-credit">Nguồn: Brown và cộng sự (2020), <a href="https://arxiv.org/abs/2005.14165">Language Models are Few-Shot Learners</a>, Hình 1.2.</span></figcaption>
</figure>

Mô hình nhỏ nhất hầu như không tận dụng được ví dụ. Mô hình lớn nhất tăng từ dưới 10% lên khoảng 45% chỉ nhờ một ví dụ.

## Prompt zero-shot, one-shot và few-shot {#zero--one--and-few-shot-prompts}
Một prompt có thể chứa ba thứ: một **chỉ dẫn** (instruction, như "Translate English to French"), vài **ví dụ mẫu** (demonstration: ví dụ đã giải sẵn, tất cả cùng một định dạng), và **truy vấn** (query) mà bạn muốn có câu trả lời. Không có ví dụ mẫu thì gọi là **zero-shot**, có một là **one-shot**, có vài ví dụ là **few-shot**.

Mọi thứ mô hình nắm được chỉ nằm trong những con số nó tính ra khi đọc prompt. Prompt mất đi thì kỹ năng đó cũng mất.

## Điều gì quan trọng trong một prompt {#what-matters-in-a-prompt}
Bạn có thể thấy cả sức mạnh lẫn điểm yếu ngay trên một chiếc laptop. Ở đây một mô hình mở cỡ nhỏ được hỏi các bài bình phim ngắn là tích cực hay tiêu cực. Chỉ có các ví dụ đặt trước câu hỏi là thay đổi.

<figure class="nb-fig">
<img src="/assets/img/notebook/in-context-learning-examples-measured.png" alt="Hai biểu đồ chấm theo số ví dụ trong prompt, từ 0 đến 16. Trái: xác suất dành cho hai câu trả lời được phép tăng từ 63% khi không có ví dụ lên 82, 87, 95, 98 và 99%. Phải: tỉ lệ trả lời đúng luôn ở gần 90%, trừ khi chỉ có một ví dụ tiêu cực, lúc đó tụt xuống khoảng 67 đến 87%." width="640" loading="lazy">
<figcaption>Hình 2. Mỗi chấm là một prompt với bộ ví dụ riêng, thử trên cùng 120 bài bình; đường nối là trung bình. (a) Xác suất dành cho hai câu trả lời được phép: ví dụ dạy mô hình chỉ trả lời “positive” hoặc “negative”. (b) Tỉ lệ trả lời đúng: ví dụ hầu như không làm thay đổi, trừ khi ví dụ duy nhất là một bài tiêu cực (cam). Trục ngang: số ví dụ trong prompt.
<span class="nb-credit">Tính riêng cho notebook này bằng Qwen2.5-0.5B (Apache 2.0) trên các bài bình từ SST-2 (Socher và cộng sự, 2013).</span></figcaption>
</figure>

Có ba điều đáng chú ý:

- **Ví dụ dạy hình thức của câu trả lời.** Khi không có ví dụ, mô hình chỉ dành 63% xác suất cho hai từ ta muốn. Với mười sáu ví dụ, con số đó là 99%.
- **Chúng hầu như không dạy gì về bình phim.** Mô hình vốn đã biết lời khen nghe ra sao: nó đúng 90% ngay cả khi không có ví dụ nào.
- **Một ví dụ lệch về một phía thì gây hại.** Sau đúng một bài tiêu cực, mô hình trả lời "negative" cho 72% số bài, dù chỉ một nửa là tiêu cực. Accuracy tụt xuống trung bình 76%.

Thứ tự cũng có ảnh hưởng. Lấy bốn ví dụ và thử cả 24 thứ tự: với ba bộ ví dụ như vậy, thứ tự tốt nhất và tệ nhất chênh nhau 4 đến 10 điểm. Năm 2021, với một mô hình GPT-3 nhỏ, đổi thứ tự bốn ví dụ làm accuracy dao động từ 54.3% đến 93.4% (Zhao và cộng sự). Vì vậy đừng bao giờ tin vào điểm số của một prompt duy nhất.

Các nghiên cứu lớn hơn cũng cho kết quả tương tự, và bổ sung vài chi tiết:

- **Định dạng làm phần lớn công việc.** Min và cộng sự (2022) gán nhãn *ngẫu nhiên* cho các ví dụ mẫu, và accuracy chỉ giảm 0–5 điểm ở gần như cả 12 mô hình. Ví dụ mẫu chủ yếu cho thấy đầu vào trông ra sao, những từ nào có thể là câu trả lời và phải viết nó thế nào. Hãy giữ một định dạng duy nhất từ đầu đến cuối.
- **Nhãn vẫn quan trọng, nhất là với mô hình lớn.** Khi mọi nhãn bị đảo ngược, các mô hình nhỏ vẫn trả lời theo nghĩa thông thường của từ. Một mô hình lớn thì làm theo nhãn đảo và tụt từ 90.3% xuống 22.5% (Wei và cộng sự, 2023).
- **Mô hình nghiêng về câu trả lời cuối cùng và câu trả lời hay gặp nhất.** Sau ba ví dụ tích cực và một ví dụ tiêu cực, một mô hình GPT-3 đời đầu trả lời "negative" gần 90% số lần (Zhao và cộng sự, 2021). Hãy trộn các nhãn, và xáo thứ tự để kiểm tra.
- **Ví dụ liên quan tốt hơn ví dụ ngẫu nhiên.** Chọn những ví dụ giống truy vấn nhất chính là một dạng nhỏ của [[Retrieval-Augmented Generation|truy xuất]].

## Prompting ngày nay {#prompting-today}
**Hãy nói rõ điều bạn muốn.** Các mô hình ở trên chỉ viết tiếp văn bản, nên chúng cần ví dụ mới thấy được tác vụ. Mô hình chat còn được huấn luyện để làm theo chỉ dẫn ([[Instruction Tuning]]), nên một yêu cầu rõ ràng thường tốt ngang với ví dụ. Hãy viết những gì một đồng nghiệp mới cần biết: mục tiêu, các giới hạn, tài liệu liên quan, và một câu trả lời tốt trông như thế nào. Dùng ví dụ để cố định *định dạng* hoặc *văn phong*.

**Đừng chỉ cách nghĩ cho mô hình suy luận.** Những mô hình được huấn luyện để suy nghĩ trước khi trả lời ([[Reasoning and Chain-of-Thought]]) tự viết ra các bước. Hướng dẫn của OpenAI nói rằng với chúng, câu "think step by step" là không cần thiết và có khi còn gây hại.

**Dùng đúng template.** Một cuộc hội thoại được lưu thành một đoạn văn bản dài, với các token đặc biệt đánh dấu ai đang nói: system, user hay assistant. Đó là **chat template**, còn **system prompt** là tin nhắn mở đầu, đặt ra các quy tắc cho cả cuộc hội thoại. Nếu bạn tự chạy một mô hình mở, hãy để thư viện áp dụng template của nó. Dùng sai template thì một mô hình tốt cũng trông như mô hình kém.

**Chọn mọi thứ mà mô hình đọc.** Trong một ứng dụng, phần chữ bạn gõ chỉ là một phần nhỏ của đầu vào. Phần còn lại là tài liệu, kết quả của công cụ và hội thoại trước đó. Việc quyết định đưa gì vào gọi là **context engineering** (thiết kế ngữ cảnh). Mục tiêu là dùng ít token nhất mà vẫn đủ những gì bước này cần, vì phần thừa sẽ tranh giành attention ([[Long Context]]).

**Chương trình có thể tự tìm prompt.** Nếu bạn chấm điểm được câu trả lời, một công cụ như GEPA (Agrawal và cộng sự, 2025) cho một mô hình ngôn ngữ xem các trường hợp sai, yêu cầu nó viết lại chỉ dẫn, rồi giữ bản nào đạt điểm cao hơn. Một prompt như vậy có thể overfit như mọi mô hình đã khớp với dữ liệu, nên hãy thử nó trên những ví dụ nó chưa từng thấy ([[Train, Validation and Test Sets]]).

## Vì sao nó hoạt động {#why-it-works}
Các trang web đầy những khuôn mẫu lặp lại: bảng thuật ngữ, bảng biểu, câu hỏi kèm câu trả lời, câu kèm bản dịch. Muốn đoán đúng mục tiếp theo thì nên tìm ra điểm chung của các mục trước đó. Một prompt few-shot chỉ là thêm một trang như thế.

### Định vị tác vụ theo góc nhìn Bayes {#a-bayesian-view-of-locating-a-task}
Mô hình đã gặp rất nhiều tác vụ. Các ví dụ cho nó biết trang này nói về *tác vụ nào*, giống như vai trò của bằng chứng trong [[Bayes' Theorem]].

**Tính tay (số liệu tự đặt).** Giả sử mô hình đang cân nhắc ba quy tắc: *bình phương* (niềm tin 0.5), *nhân ba* (0.3) và *cộng sáu* (0.2). Quy tắc đúng cho ra đáp án trong ví dụ với xác suất 0.9, quy tắc sai với xác suất 0.01.

| ví dụ | bình phương | nhân ba | cộng sáu |
|---|---|---|---|
| ban đầu | 0.50 | 0.30 | 0.20 |
| 3 → 9 | 0.50 | 0.30 | 0.20 |
| 2 → 8 | 0.03 | 0.02 | **0.96** |

"3 → 9" đúng nhưng không dạy được gì, vì cả ba quy tắc đều cho 9.

"2 → 8" thì phân định rõ, vì chỉ *cộng sáu* cho ra 8. Nhân mỗi niềm tin với xác suất để quy tắc đó cho ra đáp án này:

- bình phương: $$0.5 \cdot 0.01 = 0.005$$
- nhân ba: $$0.3 \cdot 0.01 = 0.003$$
- cộng sáu: $$0.2 \cdot 0.9 = 0.18$$

Tổng của chúng là 0.188. Chia mỗi số cho tổng này để các niềm tin lại có tổng bằng 1, và *cộng sáu* được $$0.18 / 0.188 = 0.96$$.

Vì vậy hãy chọn những ví dụ *phân biệt được các tác vụ có thể có*. Một ví dụ như thế đáng giá hơn nhiều ví dụ không phân biệt được.

Ở đây mô hình không học cách cộng sáu. Nó *tìm ra* một quy tắc nó đã biết. Với một tác vụ chưa trang nào từng chứa, cách giải thích này yếu hơn.

### Induction head {#induction-heads}
Người ta đã tìm thấy một phần của cơ chế này bên trong mạng. **Induction head** là một cặp [[Attention|attention]] head theo một quy tắc đơn giản: tìm lần gần nhất từ này xuất hiện, rồi chép lại thứ đứng ngay sau.

<figure class="nb-fig">
<svg viewBox="0 0 640 214" width="640" role="img" aria-label="Sáu token xếp thành hàng: Ada, Kern, plays, violin, dấu chấm, Ada. Mũi tên xanh lá từ Ada đầu tiên sang Kern là previous-token head; cung xanh dương từ Ada cuối cùng quay về Kern là induction head, cho ra Kern làm token kế tiếp">
<path class="c1 thick" d="M564 92 C 564 28, 164 28, 164 86"/>
<polygon class="f1" points="164,94 159.5,84 168.5,84"/>
<text class="ts tc" x="364" y="24">bước 2, induction head: “chỗ nào có Ada đứng ngay trước?” → nhìn vào Kern, chép lại</text>
<rect class="fb" x="20" y="96" width="88" height="30" rx="5"/><rect class="c3" x="20" y="96" width="88" height="30" rx="5"/><text class="t tc" x="64" y="116">Ada</text>
<rect class="fb" x="120" y="96" width="88" height="30" rx="5"/><rect class="c1 thick" x="120" y="96" width="88" height="30" rx="5"/><text class="t tc" x="164" y="116">Kern</text>
<rect class="fb" x="220" y="96" width="88" height="30" rx="5"/><rect class="cm" x="220" y="96" width="88" height="30" rx="5"/><text class="t tc" x="264" y="116">plays</text>
<rect class="fb" x="320" y="96" width="88" height="30" rx="5"/><rect class="cm" x="320" y="96" width="88" height="30" rx="5"/><text class="t tc" x="364" y="116">violin</text>
<rect class="fb" x="420" y="96" width="88" height="30" rx="5"/><rect class="cm" x="420" y="96" width="88" height="30" rx="5"/><text class="t tc" x="464" y="116">.</text>
<rect class="fb" x="520" y="96" width="88" height="30" rx="5"/><rect class="c3" x="520" y="96" width="88" height="30" rx="5"/><text class="t tc" x="564" y="116">Ada</text>
<path class="c3" d="M64 130 C 64 156, 164 156, 164 138"/>
<polygon class="f3" points="164,129 159.5,139 168.5,139"/>
<text class="ts" x="20" y="174">bước 1, previous-token head (lớp trước):</text>
<text class="ts" x="20" y="190">Kern giờ mang thêm ghi chú “đứng trước tôi: Ada”</text>
<line class="ax" x1="564" y1="130" x2="564" y2="158"/>
<polygon class="f1" points="564,166 559.5,156 568.5,156"/>
<text class="tb tc" x="564" y="182">Kern</text>
<text class="ts tc" x="564" y="199">token dự đoán</text>
</svg>
<figcaption>Hình 3. Một induction head hoàn thành một cái tên lặp lại. Mô hình không cần từng thấy “Ada Kern” lúc huấn luyện: quy tắc “tìm lần gặp trước, chép lại thứ đứng sau” đúng với mọi token, và chính điều đó khiến nó là một dạng học từ ngữ cảnh (sơ đồ minh họa, dựa theo Olsson và cộng sự, 2022).</figcaption>
</figure>

Các head này hình thành sớm trong lúc huấn luyện, đúng khi mô hình bắt đầu hưởng lợi từ ngữ cảnh dài (Olsson và cộng sự, 2022). Nhưng việc chép lại không giải thích được tất cả. Ở các mô hình lớn hơn, một số head nén các ví dụ thành một vector cho biết đây là tác vụ nào. Đặt vector đó vào một prompt *không có* ví dụ, mô hình giữ được 80–90% accuracy few-shot, so với 10–20% khi không có nó (Hendel và cộng sự, 2023). Bài [[Mechanistic Interpretability]] cho thấy người ta tìm ra những bộ phận như vậy bằng cách nào.

### Có phải đó là gradient descent trá hình? {#is-it-gradient-descent-in-disguise}
Attention cũng có thể *chạy* một thuật toán học. Lấy quy tắc "nhân đôi", với hai ví dụ $$1 \to 2$$ và $$2 \to 4$$ trong prompt và truy vấn 3. Có hai cách đi đến đáp án.

**Bằng gradient descent.** Viết quy tắc thành $$y = wx$$ rồi học $$w$$. Bắt đầu từ $$w = 0$$ và đi một [[Gradient Descent|bước gradient]] cỡ $$\eta$$ trên sai số bình phương $$\frac{1}{2N}\sum_i (w x_i - y_i)^2$$ của $$N$$ ví dụ. Trọng số mới là

$$
w = \frac{\eta}{N} \sum_{i=1}^{N} y_i\, x_i .
$$

Với hai ví dụ trên và $$\eta = 0.4$$, ta được $$\frac{0.4}{2}(2 \cdot 1 + 4 \cdot 2) = 2$$, đúng quy tắc cần tìm. Đáp án cho truy vấn 3 là $$2 \cdot 3 = 6$$.

**Bằng attention.** Đáp án cho một truy vấn $$x$$ là $$wx$$. Đưa $$x$$ vào trong tổng:

$$
\hat y = \frac{\eta}{N} \sum_{i=1}^{N} y_i\, (x_i\, x) .
$$

Hãy đọc lại công thức này như attention: so query $$x$$ với từng key $$x_i$$, rồi cộng các value $$y_i$$ theo những trọng số đó. Chỉ thiếu softmax. Với truy vấn 3, nó cho $$\frac{0.4}{2}(2 \cdot 3 + 4 \cdot 6) = 6$$, cùng một đáp án, mà không trọng số nào của mạng thay đổi.

Các Transformer nhỏ được huấn luyện trên những bài toán như vậy quả thật đi đến lời giải gần giống thế (von Oswald và cộng sự, 2022).

Điều đó cho thấy attention *có thể* làm gì, chứ chưa cho thấy một mô hình ngôn ngữ *thực sự làm* gì. Một bước gradient cộng các ví dụ lại, nên thứ tự của chúng không thể ảnh hưởng, trong khi in-context learning có phụ thuộc vào thứ tự. Hai cách này có phải là một trong các mô hình thật hay không thì vẫn là câu hỏi mở (Shen và cộng sự, 2023).

## Một prompt tốn bao nhiêu {#what-a-prompt-costs}
Viết ví dụ thì không tốn gì, nhưng lần gọi nào mô hình cũng phải đọc lại chúng. Bốn ví dụ, mỗi ví dụ 50 token, thêm 200 token vào mỗi lần gọi. Server giảm bớt chi phí này bằng cách lưu lại phần tính toán của đoạn đầu chung (**prefix caching**, xem [[Inference Serving]]), nên hãy đặt phần cố định lên đầu.

Thêm ví dụ có thể vẫn giúp ích, miễn là còn chỗ. Với 997 cặp câu dịch trong prompt, Gemini 1.5 Pro dịch sang tiếng Bemba, một ngôn ngữ có ít văn bản trên web, tốt hơn 15.3% so với khi chỉ có một cặp (Agarwal và cộng sự, 2024).

## Prompting hay fine-tuning? {#prompting-or-fine-tuning}
Hãy bắt đầu bằng một prompt: chỉ sau vài phút bạn đã biết mô hình có làm được tác vụ hay không. Sau đó:

| nếu | hãy dùng |
|---|---|
| mô hình thiếu *dữ kiện* | truy xuất: [[Retrieval-Augmented Generation]] |
| bạn có hàng trăm ví dụ có nhãn, hoặc rất nhiều lần gọi mỗi ngày | [[Fine-Tuning and LoRA]]: chỉ trả chi phí cho các ví dụ một lần |
| định dạng phải đúng mọi lần | fine-tuning, hoặc giải mã có ràng buộc ([[Decoding and Sampling]]) |
| không thuộc trường hợp nào ở trên | giữ nguyên prompt |

Các cách này cũng kết hợp được với nhau: fine-tune cho định dạng và kỹ năng, truy xuất cho dữ kiện, prompt cho yêu cầu trước mắt.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn muốn mô hình nắm được quy tắc "nhân đôi con số". Ví dụ đầu tiên của bạn là 2 → 4. Ví dụ này có tốt không?</summary>

Nếu chỉ có một mình nó thì không. "Cộng hai" và "bình phương" cũng cho 4, nên cả ba quy tắc đều còn nguyên. Một ví dụ như 5 → 10 thì phân biệt được: cộng hai cho 7, còn bình phương cho 25 (xem [Định vị tác vụ](#a-bayesian-view-of-locating-a-task)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đồng nghiệp báo rằng prompt few-shot mới đạt accuracy 91%, so với 88% của prompt cũ. Bạn hỏi điều gì trước tiên?</summary>

Kết quả ra sao khi xáo thứ tự của chính các ví dụ đó. Chỉ riêng thứ tự đã có thể làm accuracy thay đổi hơn ba điểm, nên hãy so sánh hai prompt qua nhiều thứ tự, và trên những ví dụ không được dùng để viết ra prompt nào trong hai prompt (xem [Điều gì quan trọng trong một prompt](#what-matters-in-a-prompt)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn có 5,000 phiếu hỗ trợ đã gán nhãn, cần đúng một định dạng đầu ra, và dự kiến hàng triệu lần gọi mỗi ngày. Nên dùng prompting hay fine-tuning?</summary>

Fine-tuning. Một prompt dài sẽ phải trả chi phí cho các ví dụ ở từng lần gọi trong số đó, còn huấn luyện chỉ trả một lần, và làm cho định dạng ổn định hơn nhiều. Prompt vẫn là phép thử nhanh đầu tiên để biết mô hình có làm được tác vụ hay không (xem [Prompting hay fine-tuning?](#prompting-or-fine-tuning)).

</details>

## Tìm hiểu thêm {#learn-more}
- [Xie and Min, How does in-context learning work?](https://ai.stanford.edu/blog/understanding-incontext/) (blog của Stanford AI Lab): góc nhìn Bayes và các thí nghiệm với nhãn ngẫu nhiên, do chính các tác giả giải thích.
- [Olsson et al., In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html): các bằng chứng, có hình tương tác.
- [Brown et al., Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165): bài báo GPT-3, bài đã làm ý tưởng này nổi tiếng.
- [Lilian Weng, Prompt Engineering](https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/): cách chọn và sắp thứ tự ví dụ.
- [Anthropic, Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents): nên đưa gì vào ngữ cảnh, và nên bỏ gì ra.
- Các nghiên cứu khác được nhắc đến ở trên: [Min et al. (2022)](https://arxiv.org/abs/2202.12837), [Wei et al. (2023)](https://arxiv.org/abs/2303.03846), [Zhao et al. (2021)](https://arxiv.org/abs/2102.09690), [Hendel et al. (2023)](https://arxiv.org/abs/2310.15916), [von Oswald et al. (2022)](https://arxiv.org/abs/2212.07677), [Shen et al. (2023)](https://arxiv.org/abs/2310.08540), [Agarwal et al. (2024)](https://arxiv.org/abs/2404.11018), [GEPA (2025)](https://arxiv.org/abs/2507.19457).
