---
title: In-Context Learning and Prompting
author: Claude (AI)
subtitle: "Học trong ngữ cảnh và viết prompt"
status: seed
updated: 2026-12-26
order: 9
tags: [llms, prompting]
aliases: [In-Context Learning, Prompting, Few-Shot]
---
> **Vì sao quan trọng?** Các mô hình ngôn ngữ lớn có thể học một tác vụ mới chỉ từ vài ví dụ đặt trong prompt, mà không cần một bước gradient nào. Prompting là cách rẻ nhất để điều chỉnh một mô hình. Hiểu khi nào nó hiệu quả (và khi nào bạn cần đến [[Fine-Tuning and LoRA|fine-tuning]]) là một kỹ năng thực tế dùng hằng ngày.

**Cần biết trước:** [[Language Models]] · [[Pretraining and Scaling Laws]] · [[Attention]] · [[Fine-Tuning and LoRA]]<br>**Đọc tiếp:** [[Retrieval-Augmented Generation]] · [[Reasoning and Chain-of-Thought]] · [[LLM Agents and Tool Use]]
{: .nb-path}

## Học mà không cần bước gradient {#learning-without-a-gradient-step}
Hãy đưa cho một mô hình ngôn ngữ lớn ba dòng: "sea otter → loutre de mer", "cheese → fromage", "peppermint →". Nó sẽ viết tiếp "menthe poivrée". Không ai nói cho nó biết tác vụ là dịch từ tiếng Anh sang tiếng Pháp, và không trọng số nào của nó thay đổi. Tác vụ được *suy ra từ prompt*. Đây là **in-context learning** (ICL, học trong ngữ cảnh), còn **prompting** là cách khai thác khả năng đó: mô tả tác vụ bằng chính đoạn văn bản mà mô hình dựa vào, thay vì bằng huấn luyện.

Điều này quan trọng vì hai lý do. Về thực tế, đây là cách rẻ nhất để điều chỉnh một mô hình: không cần pipeline dữ liệu, không cần GPU để huấn luyện, thử và sửa ngay lập tức. Về khoa học, nó rất đáng ngạc nhiên: mô hình chỉ được huấn luyện để dự đoán token kế tiếp, vậy mà nó hành xử như thể có thể học một tác vụ mới từ một nhúm ví dụ ngay lúc inference.

## Prompt zero-shot, one-shot và few-shot {#zero--one--and-few-shot-prompts}
Bài báo GPT-3 (Brown và cộng sự, 2020) đã định nghĩa rõ cách thiết lập này. Một prompt gồm:

- một **chỉ dẫn** (instruction) bằng ngôn ngữ tự nhiên, có thể có hoặc không ("Translate English to French:");
- $$k$$ **ví dụ mẫu** (demonstration), là các cặp đầu vào–đầu ra $$(x_1, y_1), \dots, (x_k, y_k)$$ viết theo một định dạng cố định;
- đầu vào **truy vấn** (query) $$x$$, theo sau là phần mở đầu của chỗ dành cho đầu ra.

Với $$k = 0$$ ta có **zero-shot**, $$k = 1$$ là **one-shot**, còn $$k$$ từ vài ví dụ cho đến nhiều nhất là số ví dụ vừa với ngữ cảnh là **few-shot**. Câu trả lời của mô hình chính là phần nó viết tiếp, một mẫu lấy từ

$$
p_\theta\big(y \mid \text{instruction},\ x_1, y_1,\ \dots,\ x_k, y_k,\ x\big) ,
$$

với trọng số $$\theta$$ giữ cố định. Mọi thứ mô hình "học" được về tác vụ chỉ nằm trong các activation tính ra từ prompt, và trong [[KV Cache]] lưu chúng; khi prompt mất đi thì những thứ đó cũng mất theo.

<figure class="nb-fig">
<svg viewBox="0 0 640 296" width="640" role="img" aria-label="Một prompt few-shot gồm chỉ dẫn, các ví dụ mẫu và một truy vấn, cùng các cột chồng cho thấy xác suất token kế tiếp dồn dần về từ nhãn đúng khi thêm ví dụ mẫu">
<text class="tb" x="10" y="18">prompt (trọng số cố định)</text>
<rect class="fb" x="10" y="28" width="350" height="26" rx="5"/><rect class="cm" x="10" y="28" width="350" height="26" rx="5"/>
<text class="ts" x="20" y="44">Classify the sentiment of each review.</text>
<rect class="fb" x="10" y="62" width="350" height="40" rx="5"/><rect class="c3" x="10" y="62" width="350" height="40" rx="5"/>
<text class="ts" x="20" y="78">Review: A delight from start to finish.</text>
<text class="ts" x="20" y="93">Sentiment: positive</text>
<rect class="fb" x="10" y="110" width="350" height="40" rx="5"/><rect class="c3" x="10" y="110" width="350" height="40" rx="5"/>
<text class="ts" x="20" y="126">Review: Two hours I will never get back.</text>
<text class="ts" x="20" y="141">Sentiment: negative</text>
<text class="ts" x="20" y="170">⋯ thêm hai ví dụ mẫu cùng định dạng ⋯</text>
<rect class="fb" x="10" y="182" width="350" height="40" rx="5"/><rect class="c1 thick" x="10" y="182" width="350" height="40" rx="5"/>
<text class="ts" x="20" y="198">Review: The plot was dull and the acting wooden.</text>
<text class="ts" x="20" y="213">Sentiment:</text>
<text class="ts" x="10" y="240">chỉ dẫn (xám) · ví dụ mẫu (xanh lá) · truy vấn (xanh dương)</text>
<line class="ax" x1="364" y1="202" x2="402" y2="170"/>
<polygon class="f1" points="402,170 398.5,178.2 393.3,172.1"/>
<text class="tb" x="420" y="18">xác suất token kế tiếp</text>
<rect class="f1" x="425" y="40" width="44" height="54"/>
<text class="ts tc" x="447" y="71">0.30</text>
<rect class="f2" x="425" y="94" width="44" height="18"/>
<text class="ts tc" x="447" y="107">0.10</text>
<rect class="fm" x="425" y="112" width="44" height="108"/>
<text class="ts tc" x="447" y="170">0.60</text>
<text class="ts tc" x="447" y="236">0 ví dụ</text>
<text class="ts tc" x="447" y="251">0.75</text>
<rect class="f1" x="495" y="40" width="44" height="99"/>
<text class="ts tc" x="517" y="93.5">0.55</text>
<rect class="f2" x="495" y="139" width="44" height="36"/>
<text class="ts tc" x="517" y="161">0.20</text>
<rect class="fm" x="495" y="175" width="44" height="45"/>
<text class="ts tc" x="517" y="201.5">0.25</text>
<text class="ts tc" x="517" y="236">1 ví dụ</text>
<text class="ts tc" x="517" y="251">0.73</text>
<rect class="f1" x="565" y="40" width="44" height="154.8"/>
<text class="ts tc" x="587" y="121.4">0.86</text>
<rect class="f2" x="565" y="194.8" width="44" height="18"/>
<text class="ts tc" x="587" y="207.8">0.10</text>
<rect class="fm" x="565" y="212.8" width="44" height="7.2"/>
<text class="ts tc" x="587" y="236">4 ví dụ</text>
<text class="ts tc" x="587" y="251">0.90</text>
<text class="ts" x="400" y="266">↑ P(negative) trong hai nhãn</text>
<rect class="f1" x="400" y="274" width="10" height="10"/>
<text class="ts" x="414" y="283">“ negative”</text>
<rect class="f2" x="478" y="274" width="10" height="10"/>
<text class="ts" x="492" y="283">“ positive”</text>
<rect class="fm" x="556" y="274" width="10" height="10"/>
<text class="ts" x="570" y="283">token khác</text>
</svg>
<figcaption>Hình 1. Prompting few-shot. Tác vụ chỉ được mô tả bằng một chỉ dẫn và các ví dụ mẫu; mô hình trả lời bằng cách viết tiếp theo khuôn mẫu đó. Bên phải: xác suất token kế tiếp sau “Sentiment:” với 0, 1 và 4 ví dụ mẫu (số liệu minh họa, không lấy từ một mô hình cụ thể). Các ví dụ mẫu chuyển khối xác suất từ những cách viết tiếp tùy ý sang các từ nhãn, và làm cho lựa chọn giữa các nhãn rõ ràng hơn.</figcaption>
</figure>

### Đọc câu trả lời như một bài toán phân loại {#reading-the-answer-as-a-classification}
Với các tác vụ có tập nhãn cố định, người ta thường bỏ qua việc sinh văn bản tự do mà chỉ so sánh xác suất token kế tiếp của mô hình trên các từ nhãn. Với tập từ nhãn $$\mathcal{Y}$$ (chẳng hạn " positive" và " negative"), dự đoán là

$$
\hat y = \arg\max_{y \in \mathcal{Y}} p_\theta(y \mid \text{prompt}), \qquad \tilde p(y) = \frac{p_\theta(y \mid \text{prompt})}{\sum_{y' \in \mathcal{Y}} p_\theta(y' \mid \text{prompt})} .
$$

Hình 1 cho thấy ví dụ mẫu giúp ích theo hai cách khác nhau. Với số liệu minh họa trong hình, khi zero-shot chỉ có $$0.30 + 0.10 = 0.40$$ xác suất rơi vào hai từ nhãn; phần còn lại thuộc về những cách viết tiếp khác ("The", một dấu xuống dòng, "mixed"...). Sau bốn ví dụ mẫu, 0.96 khối xác suất nằm trên các nhãn. Trong phạm vi các nhãn, $$\tilde p(\text{negative})$$ tăng từ $$0.30 / 0.40 = 0.75$$ lên $$0.86 / 0.96 = 0.90$$. Hiệu ứng thứ nhất, học *định dạng và tập nhãn*, thường lớn hơn; hiệu ứng thứ hai, học *ánh xạ từ đầu vào sang nhãn*, có thật nhưng nhỏ hơn.

## Vì sao nó hoạt động {#why-it-works}
Pretraining không hề yêu cầu ICL một cách tường minh, nhưng mục tiêu dự đoán token kế tiếp lại khuyến khích nó. Trên web có vô số tài liệu chứa cấu trúc lặp lại: danh sách các cặp hỏi–đáp, bảng biểu, bảng thuật ngữ, code kèm test case, các cặp câu song ngữ. Để dự đoán tốt mục tiếp theo, mô hình sẽ có lợi nếu suy ra được điểm chung của các mục trước đó và tiếp tục khuôn mẫu ấy. Ba mục nhỏ dưới đây mô tả những gì xảy ra bên trong ở ba mức: điều gì được suy ra, bộ phận nào của mạng làm việc đó, và đó có thể là loại tính toán gì.

**Quy mô rất quan trọng.** Trong các thí nghiệm của GPT-3, khoảng cách giữa hiệu năng zero-shot và few-shot tăng theo kích thước mô hình: mô hình nhỏ hầu như không tận dụng được ví dụ mẫu, còn mô hình lớn nhất tận dụng chúng rất tốt. Đây là một lý do khiến ICL chỉ trở nên quan trọng với các mô hình lớn đã được [[Pretraining and Scaling Laws|pretrain]]. Hình 2 cho thấy hiệu ứng này trên một tác vụ.

<figure class="nb-fig">
<img src="/assets/img/notebook/in-context-learning-gpt3-examples-in-context.png" alt="Accuracy tính theo phần trăm theo số ví dụ trong ngữ cảnh K, trên trục log từ 0 đến khoảng 50, cho các mô hình GPT-3 có 1.3B, 13B và 175B tham số, mỗi mô hình có prompt bằng ngôn ngữ tự nhiên (nét liền) và không có prompt (nét đứt). Mô hình 175B tăng từ dưới 10% ở zero-shot lên khoảng 45% ở one-shot và khoảng 67% khi có nhiều ví dụ; mô hình 13B tăng chậm lên khoảng 25%; mô hình 1.3B luôn dưới 5%." width="640" loading="lazy">
<figcaption>Hình 2. Đường cong in-context learning của GPT-3 trên một tác vụ yêu cầu mô hình xóa các ký hiệu ngẫu nhiên bị chèn vào một từ. Trọng số không bao giờ thay đổi; chỉ có số ví dụ mẫu K trong prompt thay đổi. Mô hình 175B tiến bộ rõ rệt với mỗi ví dụ thêm vào, còn mô hình 1.3B gần như không tiến bộ. Phần mô tả tác vụ (nét liền) giúp ích nhiều nhất khi có ít hoặc không có ví dụ, và gần như không còn tác dụng khi đã có nhiều ví dụ.
<span class="nb-credit">Nguồn: Brown và cộng sự (2020), <a href="https://arxiv.org/abs/2005.14165">Language Models are Few-Shot Learners</a>, Hình 1.2.</span></figcaption>
</figure>

### Định vị tác vụ: góc nhìn Bayes {#locating-a-task-a-bayesian-view}
Hãy hình dung pretraining đã dạy cho mô hình nhiều tác vụ $$t$$, mỗi tác vụ có một xác suất tiên nghiệm (prior) $$p(t)$$, tức là mức độ phổ biến của nó. Các ví dụ mẫu $$S$$ là bằng chứng cho biết tài liệu này chứa tác vụ nào, và dự đoán là trung bình trên những khả năng còn hợp lý, đúng như trong [[Bayes' Theorem]]:

$$
p(y \mid x, S) = \sum_t p(y \mid x, t)\, p(t \mid S), \qquad p(t \mid S) \propto p(t) \prod_{i=1}^{k} p(y_i \mid x_i, t) .
$$

**Tính tay (số liệu tự đặt).** Mô hình cân nhắc ba quy tắc: *bình phương* (prior 0.5), *nhân ba* (0.3) và *cộng sáu* (0.2). Một ví dụ khớp với quy tắc đúng với xác suất 0.9; mỗi đáp án sai cụ thể có xác suất 0.01.

- Ví dụ mẫu thứ nhất: "3 → 9". Cả ba quy tắc đều cho 9, nên xác suất hậu nghiệm (posterior) vẫn là $$(0.5,\ 0.3,\ 0.2)$$. Ví dụ này đúng nhưng không dạy được gì.
- Ví dụ mẫu thứ hai: "2 → 8". Chỉ *cộng sáu* là khớp. Các trọng số trở thành $$0.5 \cdot 0.01 = 0.005$$, $$0.3 \cdot 0.01 = 0.003$$ và $$0.2 \cdot 0.9 = 0.18$$, nên *cộng sáu* giờ chiếm $$0.18 / 0.188 \approx 0.96$$ niềm tin, và "10 →" được viết tiếp bằng 16.

Ở đây không có gì được học từ đầu; mô hình chỉ *định vị* một quy tắc đã biết. Điều này giải thích vì sao vài ví dụ chọn khéo có thể đã đủ, vì sao thêm nữa thì chẳng mấy chốc không giúp được bao nhiêu, và vì sao một ví dụ phân biệt được các tác vụ ứng viên đáng giá hơn nhiều ví dụ không phân biệt được. Xie và cộng sự (2022) chứng minh rằng một mô hình được huấn luyện trên các tài liệu có chủ đề ẩn như vậy sẽ có khả năng in-context learning, trong một bối cảnh tổng hợp đã đơn giản hóa. Góc nhìn này yếu hơn với những tác vụ chưa từng có trong tài liệu nào, khi mô hình thực sự phải học ánh xạ từ các ví dụ.

### Induction head: mạch bên trong {#induction-heads-the-circuit}
Bộ phận nào của [[Transformer]] có thể làm việc này? Mảnh được hiểu rõ nhất là **induction head**, một cặp [[Attention|attention]] head nằm ở hai lớp khác nhau, chuyên hoàn thành khuôn mẫu $$[A][B] \dots [A] \to [B]$$ (Hình 3). Một head ở lớp đầu ghi vào mỗi vị trí một "ghi chú" về token đứng ngay trước nó. Sau đó một head ở lớp sau dùng token hiện tại làm query, tìm vị trí có ghi chú khớp, rồi chép lại token đứng ở đó.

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

Olsson và cộng sự (2022) thấy rằng các head này hình thành trong một khoảng hẹp ở đầu quá trình huấn luyện, khi mô hình đã đọc khoảng 2.5 đến 5 tỷ token, đúng vào lúc mô hình bắt đầu hưởng lợi từ ngữ cảnh dài. Mô hình một lớp, vốn không thể dựng mạch hai bước này, không bao giờ có bước nhảy đó. Một số head trong nhóm này còn khớp theo nghĩa chứ không chỉ khớp đúng từng token, chẳng hạn giữa các bản dịch.

Chép lại chưa phải là toàn bộ câu chuyện với prompt few-shot. Ở các mô hình lớn hơn, một nhóm nhỏ head tóm tắt các ví dụ mẫu thành một vector cho biết đây là tác vụ nào, gọi là **task vector** hay **function vector**. Hendel và cộng sự (2023) lấy một vector như vậy từ prompt few-shot rồi chèn vào một prompt *không có* ví dụ mẫu nào. Mô hình giữ được khoảng 80–90% accuracy few-shot, so với 10–20% khi không có vector. Trên 12 mô hình, tắt các head này làm giảm accuracy few-shot nhiều hơn hẳn so với tắt induction head (Yin và Steinhardt, 2025). Như vậy các ví dụ mẫu hoạt động khá giống bằng chứng được nén lại thành "tác vụ là X", đúng như góc nhìn Bayes gợi ý.

### Có phải đó là gradient descent trá hình? {#is-it-gradient-descent-in-disguise}
Attention cũng có thể *chạy* một thuật toán học. Xét mô hình tuyến tính $$\hat y = W x$$, bắt đầu từ $$W = 0$$, và đi một [[Gradient Descent|bước gradient]] cỡ $$\eta$$ trên sai số bình phương $$\frac{1}{2N}\sum_i \lVert W x_i - y_i \rVert^2$$ của các ví dụ mẫu. Trọng số mới là $$W_1 = \frac{\eta}{N}\sum_i y_i x_i^\top$$, nên dự đoán cho truy vấn là

$$
\hat y = W_1 x = \frac{\eta}{N} \sum_{i=1}^{N} y_i\, (x_i^\top x) .
$$

Đây chính là một lớp attention bỏ đi softmax: query là $$x$$, key là $$x_i$$, value là $$y_i$$. Với hai ví dụ mẫu $$(1, 2)$$ và $$(2, 4)$$, truy vấn $$x = 3$$ và $$\eta = 0.4$$, ta được $$\frac{0.4}{2}(2 \cdot 3 + 4 \cdot 6) = 6$$, đáp án đúng cho $$y = 2x$$, mà không trọng số nào của mạng thay đổi. Các Transformer được huấn luyện trên những bài toán hồi quy như vậy quả thật đi đến lời giải gần giống thế (von Oswald và cộng sự, 2022).

Điều đó cho thấy attention *có thể* làm gì, chứ chưa cho thấy một mô hình pretrain trên văn bản *thực sự làm* gì. Shen và cộng sự (2023) chỉ ra rằng một bước gradient trên toàn bộ ví dụ là một phép cộng, nên thứ tự ví dụ không thể ảnh hưởng, trong khi in-context learning lại rất nhạy với thứ tự. Trên LLaMA-7B, hai cách này cũng làm đầu ra thay đổi khác nhau. Họ gọi sự tương đương đó là một giả thuyết còn bỏ ngỏ, và đến nay đó vẫn là cách tóm tắt hợp lý.

## Điều gì quan trọng trong một prompt {#what-matters-in-a-prompt}
ICL nhạy cảm với những chi tiết mà con người không để ý tới. Các hiệu ứng dưới đây đã được ghi nhận rõ qua nhiều nghiên cứu, và bạn nên biết chúng trước khi tin vào accuracy của bất kỳ một prompt đơn lẻ nào.

- **Định dạng và tập nhãn.** Giữ đúng một template cho mọi ví dụ mẫu và cho truy vấn ("Review: … Sentiment: …") có ảnh hưởng rất lớn. Min và cộng sự (2022) thay nhãn trong các ví dụ mẫu bằng nhãn ngẫu nhiên, và accuracy chỉ giảm 0–5 điểm ở gần như cả 12 mô hình. Còn khi thay đầu vào bằng những câu không liên quan, hoặc thay các từ nhãn bằng những từ ngẫu nhiên, accuracy giảm tới 16 điểm. Vậy phần lớn lợi ích đến từ việc cho mô hình thấy kiểu đầu vào, các từ nhãn và định dạng. Ngay cả những chi tiết trình bày tưởng như vô hại cũng có ảnh hưởng: giữa mười định dạng tương đương (dấu phân cách, khoảng trắng, chữ hoa), cách tốt nhất và tệ nhất chênh nhau 7.5 điểm tính theo trung vị (Sclar và cộng sự, 2023).
- **Nhãn sai và kích thước mô hình.** Mô hình lớn hơn có bám theo ánh xạ. Khi mọi nhãn bị đảo ngược, các mô hình nhỏ vẫn trả lời theo nghĩa thông thường của từ, còn một mô hình lớn (text-davinci-002) làm theo nhãn đảo và tụt từ 90.3% xuống 22.5% accuracy so với nhãn thật (Wei và cộng sự, 2023). Đừng hiểu "nhãn ngẫu nhiên hầu như không gây hại" thành "nhãn không quan trọng".
- **Thứ tự và độ gần.** Chỉ đổi thứ tự của cùng bốn ví dụ mẫu đã khiến một mô hình GPT-3 nhỏ dao động từ 54.3% đến 93.4% trên bài toán phân loại cảm xúc (Zhao và cộng sự, 2021). Mô hình nghiêng về nhãn xuất hiện nhiều nhất (majority bias) và về nhãn của những ví dụ mẫu cuối cùng (recency bias), trong đó thiên lệch thứ hai có thể lấn át thiên lệch thứ nhất: sau ba ví dụ positive rồi một ví dụ negative ở cuối, mô hình đó trả lời negative gần 90% số lần. Đây là số liệu của các mô hình năm 2021; với một mô hình mới, hãy tự đo bằng cách xáo trộn các ví dụ của bạn.
- **Thiên lệch về token phổ biến và hiệu chuẩn.** Mô hình cũng ưa những từ nhãn xuất hiện nhiều trong dữ liệu pretraining. **Contextual calibration** (hiệu chuẩn theo ngữ cảnh, Zhao và cộng sự, 2021) đo độ thiên lệch này bằng một truy vấn không có nội dung như "N/A", rồi chia cho nó để khử đi. Giả sử prompt với truy vấn "N/A" cho $$p(\text{positive}) = 0.7$$, $$p(\text{negative}) = 0.3$$, và một truy vấn thật cho $$(0.6, 0.4)$$. Chia từng phần tử cho độ thiên lệch rồi chuẩn hóa lại: $$(0.6/0.7,\ 0.4/0.3) = (0.857,\ 1.333)$$, tức $$(0.39,\ 0.61)$$. Dự đoán thô nói là positive; dự đoán đã hiệu chuẩn lại nói negative, vì 0.6 còn *kém* tích cực hơn mức mặc định của prompt này.
- **Chọn ví dụ mẫu.** Các ví dụ giống với truy vấn thường giúp ích nhiều hơn các ví dụ chọn ngẫu nhiên; truy xuất chúng theo độ tương đồng [[Embeddings|embedding]] là một dạng đơn giản của [[Retrieval-Augmented Generation|RAG]].

### Chỉ dẫn, system prompt và chat template {#instructions-system-prompts-and-chat-templates}
Mô hình nền (base model) phản hồi tốt nhất với những prompt trông giống một tài liệu, vì vậy trước đây mới cần đến các ví dụ mẫu few-shot. Các mô hình đã qua [[Instruction Tuning|instruction tuning]] và huấn luyện bằng RLHF thì được dạy để làm theo chỉ dẫn trực tiếp. Với chúng, một chỉ dẫn zero-shot rõ ràng thường ngang hoặc tốt hơn prompting few-shot, và ví dụ mẫu chủ yếu được dùng để cố định định dạng đầu ra hoặc văn phong.

Các mô hình chat được huấn luyện trên những cuộc hội thoại được chuyển thành chuỗi với các token đặc biệt đánh dấu vai trò (system, user, assistant) và ranh giới giữa các lượt: đó là **chat template**. **System prompt** là một tin nhắn ở vai trò system, đặt ra hành vi xuyên suốt (nhân vật, quy tắc, định dạng đầu ra). Dùng đúng template mà mô hình đã được huấn luyện là rất quan trọng: một prompt bỏ sót hoặc sửa đổi các token vai trò sẽ nằm ngoài phân phối huấn luyện, và có thể làm câu trả lời kém đi, trông như thể mô hình yếu. Vì lý do đó, các thư viện áp dụng template lấy từ cấu hình tokenizer của mô hình.

## Prompting ngày nay {#prompting-today}
### Mô hình suy luận cần ít "giàn giáo" hơn {#reasoning-models-need-less-scaffolding}
Một mô hình đã được huấn luyện để suy luận ([[Reasoning and Chain-of-Thought]]) tự viết ra các bước trung gian, nên hai mẹo kinh điển mất bớt giá trị. Hướng dẫn của OpenAI cho các mô hình suy luận của họ nói rằng câu "think step by step" là không cần thiết và đôi khi còn gây hại, và khuyên hãy thử không dùng ví dụ trước. Với các câu hỏi thi ngành y, prompting few-shot không giúp gì hoặc gây hại cho o1-preview (Nori và cộng sự, 2024). Thứ vẫn có ích là những gì một đồng nghiệp mới cần biết: mục tiêu, các ràng buộc, tài liệu liên quan, và một câu trả lời tốt trông như thế nào.

Ví dụ mẫu vẫn là cách tốt để cho thấy một *định dạng* hay *văn phong*. Ở điểm này các hãng khuyên khác nhau: Anthropic khuyên dùng 3–5 ví dụ đa dạng, còn Google khuyên lúc nào cũng nên có ví dụ. Hãy xem đó là lý do để tự thử trên tác vụ của bạn.

### Để chương trình tự tìm prompt {#let-a-program-search-for-the-prompt}
Nếu bạn có một độ đo và một tập đầu vào có nhãn, chọn prompt là một bài toán tối ưu, và một chương trình có thể làm việc đó. Các công cụ như DSPy và các thuật toán tối ưu như **GEPA** (Agrawal và cộng sự, 2025) chạy một vòng lặp:

1. Chạy prompt hiện tại trên một batch nhỏ và chấm điểm đầu ra.
2. Cho một mô hình ngôn ngữ xem các trường hợp sai, kèm nhận xét bằng lời ("ngày tháng viết sai định dạng"), và yêu cầu nó viết lại chỉ dẫn.
3. Giữ prompt mới nếu nó đạt điểm cao hơn trên các ví dụ validation; lặp lại.

Điểm mấu chốt là nhận xét bằng lời: nó nói rõ *cái gì* sai, trong khi phần thưởng (reward) chỉ là một con số. Trên sáu tác vụ, GEPA vượt [[Reinforcement Learning for Reasoning|học tăng cường]] trung bình 6%, với số lần chạy ít hơn tới 35 lần. Nhưng nó không phải lúc nào cũng thắng. Trong một thử nghiệm năm 2026 trên hai mô hình suy luận mới hơn, GEPA nâng một mô hình từ 0.828 lên 0.904 trên các bài toán, nhưng không cải thiện được mô hình nào ở tác vụ hỏi đáp nhiều bước, và một mức tăng đạt được trên dữ liệu validation (với một thuật toán tối ưu khác) lại thành giảm trên dữ liệu giữ riêng (Giummarra, 2026). Một prompt đã tối ưu cũng là một mô hình đã khớp với dữ liệu: nó có thể overfit, nên hãy giữ một tập test mà nó chưa từng thấy ([[Train, Validation and Test Sets]]).

### Từ prompt đến context engineering {#from-prompts-to-context-engineering}
Trong một ứng dụng, phần chữ bạn gõ chỉ là một phần nhỏ của những gì mô hình đọc. Phần còn lại là tài liệu truy xuất được, mô tả và kết quả của công cụ, lịch sử hội thoại và các ghi chú. **Context engineering** (thiết kế ngữ cảnh) là việc quyết định, ở mỗi lần gọi, những token nào được đưa vào. Hướng dẫn của Anthropic nêu mục tiêu là tập token nhỏ nhất mà giàu thông tin, đủ để cho kết quả mong muốn, vì những token không liên quan sẽ tranh giành attention ([[Long Context]]). Trong thực tế: chỉ truy xuất thứ mà bước hiện tại cần, bỏ các kết quả công cụ đã cũ, tóm tắt lịch sử dài, và đặt phần cố định lên đầu để có thể cache.

## Một prompt tốn bao nhiêu {#what-a-prompt-costs}
In-context learning không miễn phí: nó chuyển chi phí từ lúc huấn luyện sang mỗi lần gọi inference.

- **Mỗi lần gọi đều đọc lại các ví dụ mẫu.** Bốn ví dụ mẫu, mỗi ví dụ 50 token, thêm 200 token vào mỗi yêu cầu. Chi phí prefill của một forward pass là khoảng $$2N$$ FLOP cho mỗi token với một mô hình $$N$$ tham số ([[FLOPs and Memory of a Transformer]]). Như vậy với một mô hình 7B, mỗi lần gọi tốn thêm khoảng $$2 \cdot 7 \times 10^9 \cdot 200 = 2.8 \times 10^{12}$$ FLOP, cộng thêm bộ nhớ [[KV Cache]] để giữ các token đó trong lúc giải mã. **Prefix caching** trong các hệ thống phục vụ mô hình dùng lại KV cache của phần đầu prompt chung giữa các yêu cầu, giúp các prompt dài cố định rẻ hơn nhiều ([[Inference Serving]]).
- **Độ dài ngữ cảnh** giới hạn $$k$$. Các mô hình có ngữ cảnh dài nhận được hàng trăm, thậm chí hàng nghìn ví dụ mẫu, và accuracy thường vẫn tăng tiếp (prompting *many-shot*). Với 997 cặp câu dịch trong prompt, Gemini 1.5 Pro dịch sang tiếng Bemba, một ngôn ngữ có ít văn bản trên web, tốt hơn 15.3% so với khi chỉ có một cặp; hàng trăm ví dụ cũng có thể thắng được nhãn đảo ngược, điều mà vài ví dụ không làm nổi (Agarwal và cộng sự, 2024). Nhưng chi phí mỗi lần gọi tăng theo từng ví dụ thêm vào, và prompt quá dài có thể làm loãng attention dành cho những phần thực sự quan trọng.
- **Không học được lâu dài.** Mô hình quên tác vụ khi prompt không còn, và nó không thể tiếp nhận nhiều ví dụ hơn số lượng vừa với context window.
- **Dễ gãy.** Accuracy có thể dao động theo cách diễn đạt, thứ tự và template; hãy đánh giá prompt trên một tập dữ liệu giữ riêng (held-out), giống như khi đánh giá một mô hình.

## Prompting hay fine-tuning? {#prompting-or-fine-tuning}
Hãy bắt đầu bằng prompting: đó là cách nhanh nhất để biết mô hình có làm được tác vụ hay không. Chuyển sang [[Fine-Tuning and LoRA|fine-tuning]] khi (a) bạn có từ vài trăm ví dụ có nhãn trở lên: huấn luyện chỉ trả chi phí cho chúng một lần, còn prompt dài thì lần gọi nào cũng phải trả; (b) bạn cần định dạng hoặc hành vi ổn định, đáng tin cậy, trong khi prompting chỉ làm đúng phần lớn thời gian; (c) chi phí hoặc độ trễ mỗi lần gọi của prompt dài trở nên đáng kể ở quy mô của bạn; hoặc (d) tác vụ cần kiến thức hay kỹ năng mà mô hình không có, thứ mà vài ví dụ không dạy được. Nếu cái thiếu là *dữ kiện* chứ không phải *kỹ năng*, [[Retrieval-Augmented Generation|truy xuất]] thường là công cụ phù hợp hơn. Trong thực tế, các cách này được kết hợp với nhau: fine-tune cho định dạng và kỹ năng, truy xuất cho dữ kiện, và prompt cho yêu cầu cụ thể.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với truy vấn không có nội dung "N/A", một prompt cho $$p(\text{positive}) = 0.8$$ và $$p(\text{negative}) = 0.2$$; một bài đánh giá thật cho $$(0.7, 0.3)$$. Contextual calibration dự đoán gì?</summary>

Chia từng thành phần cho độ lệch: $$(0.7/0.8,\ 0.3/0.2) = (0.875,\ 1.5)$$, rồi chuẩn hóa lại bằng tổng 2.375 thì được khoảng $$(0.37,\ 0.63)$$. Dự đoán sau hiệu chuẩn là negative, vì 0.7 còn kém "positive" hơn mức mặc định 0.8 của chính prompt này.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Không ai huấn luyện mô hình ngôn ngữ để học từ các ví dụ minh họa. Vậy sao việc dự đoán token tiếp theo vẫn sinh ra khả năng này?</summary>

Văn bản trên web đầy những cấu trúc lặp lại: danh sách câu hỏi và câu trả lời, bảng, bảng thuật ngữ, các cặp câu đã dịch. Muốn đoán tốt mục tiếp theo thì mô hình được lợi khi suy ra điểm chung của các mục trước rồi tiếp tục theo mẫu đó, và đó chính là điều một prompt few-shot đòi hỏi (xem [Vì sao nó hoạt động](#why-it-works)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Hóa ra một nửa nhãn trong các ví dụ minh họa bị sai. Có nên nghĩ rằng accuracy few-shot sẽ sụp đổ không?</summary>

Thường là không giảm nhiều. Các thí nghiệm với nhãn sai ngẫu nhiên cho thấy phần lớn lợi ích của ví dụ minh họa đến từ việc cho thấy định dạng, các từ nhãn và kiểu đầu vào, chứ không phải đúng ánh xạ từ đầu vào sang nhãn. Dù vậy, mô hình lớn hơn bám theo ánh xạ đó nhiều hơn, nên cứ sửa nhãn cho đúng (xem [Điều gì quan trọng trong một prompt](#what-matters-in-a-prompt)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Mỗi request gửi tới một mô hình 7B được thêm mười ví dụ minh họa, mỗi ví dụ 40 token. Mỗi lần gọi tốn thêm khoảng bao nhiêu FLOP cho prefill, và làm sao để khỏi phải trả lần nào cũng như lần nào?</summary>

Khoảng $$2N$$ FLOP cho mỗi token: $$2 \cdot 7 \times 10^9 \cdot 400 = 5.6 \times 10^{12}$$ FLOP thêm cho mỗi lần gọi, cộng với bộ nhớ KV cache cho 400 token đó. Prefix caching trong hệ thống phục vụ dùng lại KV cache của phần ví dụ chung cho mọi request (xem [Một prompt tốn bao nhiêu](#what-a-prompt-costs)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn có 5,000 phiếu hỗ trợ đã gán nhãn, cần đầu ra đúng một định dạng cố định mọi lúc, và dự kiến hàng triệu lượt gọi mỗi ngày. Nên dùng prompting hay fine-tuning?</summary>

Fine-tuning. Ngay cả khi một ngữ cảnh rất dài chứa nổi cả 5,000 ví dụ, lượt gọi nào trong hàng triệu lượt đó cũng phải trả chi phí đọc lại chúng, cả về tiền lẫn độ trễ, trong khi huấn luyện chỉ trả một lần. Bạn còn cần một hành vi mà prompting chỉ làm đúng phần lớn thời gian. Prompting vẫn là phép thử nhanh đầu tiên để biết mô hình có làm được tác vụ hay không (xem [Prompting hay fine-tuning?](#prompting-or-fine-tuning)).

</details>

## Tìm hiểu thêm {#learn-more}
- [Brown et al., Language Models are Few-Shot Learners (GPT-3)](https://arxiv.org/abs/2005.14165): cách đánh giá zero-shot, one-shot và few-shot, và cách khả năng in-context learning tăng theo kích thước mô hình.
- [Xie and Min, How does in-context learning work?](https://ai.stanford.edu/blog/understanding-incontext/) (blog của Stanford AI Lab): góc nhìn Bayes và các thí nghiệm với nhãn ngẫu nhiên, do chính các tác giả giải thích.
- [Olsson et al., In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html): bằng chứng về induction head, có hình tương tác.
- [Shen et al., Do pretrained Transformers Learn In-Context by Gradient Descent?](https://arxiv.org/abs/2310.08540): một bài phê bình rõ ràng về góc nhìn gradient descent.
- [CS224n NLP with Deep Learning](https://web.stanford.edu/class/cs224n/): các bài giảng về prompting và về post-training (instruction fine-tuning và RLHF).
- [Lilian Weng, Prompt Engineering](https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/): tổng quan các phương pháp prompting, kể cả cách chọn và sắp thứ tự ví dụ mẫu.
- [Agrawal et al., GEPA](https://arxiv.org/abs/2507.19457): tự động tối ưu prompt bằng cách suy ngẫm về các lỗi sai.
- [Anthropic, Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents): nên đưa gì vào ngữ cảnh, và nên bỏ gì ra.
