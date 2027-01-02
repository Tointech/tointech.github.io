---
title: Hallucination and Grounding
subtitle: "Mô hình bịa thông tin và cách bám vào nguồn"
updated: 2027-01-02
order: 3
tags: [llms, evaluation, multimodal]
aliases: [Hallucination, Grounding, Factuality, Semantic Entropy]
---
> **Vì sao quan trọng?** Mô hình ngôn ngữ nói điều sai trôi chảy y như khi nói điều đúng. Trong một câu chuyện thì vô hại; trong hồ sơ pháp lý, tờ hướng dẫn dùng thuốc hay tờ khai thuế thì không. Tìm kiếm và trích dẫn có giúp ích, nhưng cả hai đều có những kiểu hỏng rất dễ bỏ sót. Bài này giải thích các phát biểu sai từ đâu ra, cách đo chúng và cách giảm chúng.

**Cần biết trước:** [[Language Models]] · [[Retrieval-Augmented Generation]] · [[Calibration and Uncertainty]]<br>**Đọc tiếp:** [[Evaluating LLMs]] · [[Vision-Language Models]] · [[Reinforcement Learning for Reasoning]]
{: .nb-path}

## Một từ, hai câu hỏi {#two-questions-in-one-word}
**Hallucination** (ảo giác) là nội dung được trình bày như sự thật nhưng không có căn cứ. Từ này gộp hai câu hỏi, và mỗi câu cần một cách kiểm tra riêng:

- **Factuality (đúng với thực tế):** điều đó có đúng ngoài đời không? "Tháp Eiffel hoàn thành năm 1899" là sai (đúng ra là 1889).
- **Faithfulness (trung thành với nguồn):** điều đó có suy ra được từ nguồn đã đưa cho mô hình không? Bản tóm tắt nói lợi nhuận tăng trong khi báo cáo nói giảm là không đạt.

Hai chuyện này có thể tách rời nhau. Một câu trả lời có thể trung thành với một tài liệu sai, và một bản tóm tắt có thể thêm vào một điều đúng mà bài gốc không hề nhắc tới. Trước khi so sánh hai "tỉ lệ hallucination" đã công bố, hãy hỏi mỗi con số đang đếm loại nào.

## Vì sao mô hình bịa thông tin {#why-models-invent-facts}
### Những điều chỉ gặp một lần {#facts-seen-once}
Hãy hình dung dữ liệu huấn luyện có 1,000 câu về ngày sinh, không câu nào sai. Người nổi tiếng xuất hiện lặp đi lặp lại, nhưng 200 câu nói về những người chỉ xuất hiện đúng một lần, chẳng hạn trong một mẩu cáo phó ở báo địa phương. Điều gì xảy ra khi mô hình sinh ra một câu mới về ngày sinh?

Ngày sinh không theo quy luật nào: nhìn tên không đoán được ngày. Vậy mọi thứ phụ thuộc vào việc người đó có trong dữ liệu hay không. Bao nhiêu lần câu tiếp theo sẽ nói về một người *không* có trong dữ liệu? **Ước lượng Good–Turing** trả lời được mà không cần biết hết mọi người trên đời: xác suất để phần tử tiếp theo là mới xấp xỉ tỉ lệ các phần tử chỉ được thấy đúng một lần. Ở đây 200 trong 1,000 câu là những phần tử như vậy, nên xác suất đó là

$$
\frac{200}{1000} = 20\% .
$$

Lý do là như sau. Nếu đến giờ nhiều phần tử chỉ mới xuất hiện một lần, hẳn còn nhiều phần tử giống vậy chưa xuất hiện. Nếu phần tử nào cũng đã xuất hiện nhiều lần thì bạn đã thấy gần hết chúng.

Giờ giả sử mô hình được **hiệu chuẩn (calibrated)**, nghĩa là các xác suất của nó khớp với tần suất thật của sự việc. Khi đó tổng xác suất nó dành cho những người mới xấp xỉ đúng con số thật, 20%. Vậy 20% số lần nó nói về người chưa từng gặp, và lần nào cũng phải chọn một ngày. Đoán mò thì sai với xác suất $$364/365$$, tức là gần như luôn sai. Vậy khoảng 20% số câu về ngày sinh của nó là sai, dù dữ liệu huấn luyện không có lỗi nào. Đây là ý cốt lõi trong lập luận của Kalai và Vempala (2024).

Lập luận này nói về một mô hình *gốc* (base model), tức là mô hình chỉ được huấn luyện để viết văn bản có cùng thống kê với dữ liệu huấn luyện. Không phải mô hình nào cũng buộc phải hallucination: một mô hình trả lời đúng một danh sách câu hỏi cố định, còn lại đều nói "Tôi không biết", thì không bao giờ hallucination. Các lỗi về ngày sinh đến từ mục tiêu bắt chước văn bản, và huấn luyện với một mục tiêu khác có thể tránh được chúng.

### Kiến thức hiếm trong dữ liệu thật {#rare-facts-in-real-data}
Dự đoán rằng kiến thức hiếm sẽ chịu thiệt có thể kiểm tra được. Với mỗi câu đố kiến thức, Kandpal và cộng sự (2023) đếm số tài liệu pretraining nhắc đến cả chủ thể của câu hỏi lẫn đáp án (Hình 1). Với BLOOM, một mô hình ngôn ngữ mở có phiên bản lớn nhất gồm 176 tỉ tham số, accuracy tăng từ 25% khi có khoảng 10 tài liệu như vậy lên trên 55% khi có 10,000. Khi bỏ các tài liệu đó đi rồi huấn luyện lại, accuracy trên chính các câu hỏi ấy giảm, nên đây là quan hệ nhân quả chứ không chỉ là tương quan.

<figure class="nb-fig">
<img src="/assets/img/notebook/hallucination-grounding-long-tail-accuracy.png" alt="Biểu đồ đường của accuracy trả lời câu hỏi theo số tài liệu pretraining liên quan, thang log từ 1 đến một triệu, cho sáu mô hình BLOOM từ 560 triệu đến 176 tỉ tham số. Mọi đường đều đi lên. Mô hình lớn nhất đi từ khoảng 0.25 lên 0.62, mô hình 7.1B từ 0.09 lên 0.42, còn mô hình nhỏ nhất nằm quanh 0.02 cho đến khoảng 1000 tài liệu." width="560" loading="lazy">
<figcaption>Hình 1. Accuracy trên các câu đố kiến thức, không dùng tìm kiếm, theo số tài liệu pretraining nhắc đến cả chủ thể lẫn đáp án. Mô hình lớn cần ít lần lặp lại hơn, nhưng đường nào cũng tụt xuống ở phía trái, nơi có những kiến thức hiếm.
<span class="nb-credit">Nguồn: Kandpal et al. (2023), <a href="https://arxiv.org/abs/2211.08411">Large Language Models Struggle to Learn Long-Tail Knowledge</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

Mô hình to hơn thì có khá hơn, nhưng chậm: các tác giả ước tính phải cần khoảng một triệu tỉ ($$10^{15}$$) tham số mới làm tốt các câu hỏi hiếm, gấp mấy nghìn lần BLOOM. Tìm đúng trang tài liệu rồi đưa vào prompt thì rẻ hơn rất nhiều.

Một ý khác là dạy những kiến thức còn thiếu bằng [[Fine-Tuning and LoRA|fine-tuning]], tức là huấn luyện thêm một chút trên những kiến thức đó cho mô hình đã hoàn chỉnh. Gekhman và cộng sự (2024) thấy rằng những điều mô hình gốc chưa biết được học rất chậm, và khi đã học xong thì mô hình lại làm kém đi ở các câu hỏi *khác*. Lý do có thể là nó học được một thói quen: cứ trả lời, kể cả khi bên trong không có gì làm căn cứ. Hãy dùng fine-tuning để dạy định dạng và cách hành xử, còn kiến thức thì để trong một kho có thể tìm kiếm.

## Mô hình có biết là mình không biết? {#does-the-model-know-that-it-does-not-know}
Có, một phần. Lindsey và cộng sự (2025) ở Anthropic lần theo những tín hiệu bên trong Claude 3.5 Haiku mà con người đọc được ý nghĩa ([[Mechanistic Interpretability|mechanistic interpretability]]). Theo bức tranh của họ, *từ chối là mặc định*. Tín hiệu "không trả lời được" luôn bật trừ khi có thứ gì đó tắt nó, và một người hay một chủ đề quen thuộc làm được việc đó (Hình 2).

<figure class="nb-fig">
<svg viewBox="0 0 680 262" width="680" role="img" aria-label="Ba câu hỏi đi qua hai tín hiệu bên trong mô hình. Với Michael Jordan, tín hiệu thực thể quen bật, nó dập tín hiệu mặc định không trả lời được, và câu trả lời đúng. Với cái tên lạ Michael Batkin, tín hiệu thực thể quen tắt, tín hiệu không trả lời được vẫn bật, và mô hình từ chối. Với các bài báo của Andrej Karpathy, cái tên thì quen nên tín hiệu không trả lời được bị dập, nhưng mô hình lại không biết điều được hỏi, nên nó bịa.">
<text class="tb tc" x="90" y="16">câu hỏi về</text>
<text class="tb tc" x="278" y="16">“thực thể quen”</text>
<text class="tb tc" x="466" y="16">“không trả lời được”</text>
<text class="tb tc" x="616" y="16">đầu ra</text>
<rect class="fb" x="4" y="30" width="172" height="56" rx="6"/><rect class="cm" x="4" y="30" width="172" height="56" rx="6"/>
<text class="t tc" x="90" y="54">Michael Jordan</text><text class="ts tc" x="90" y="72">môn thể thao của ông</text>
<line class="c3 thick" x1="176" y1="58" x2="206" y2="58"/>
<polygon class="f3" points="214,58 205,53 205,63"/>
<rect class="f3" fill-opacity="0.2" x="214" y="36" width="128" height="44" rx="6"/><rect class="c3" x="214" y="36" width="128" height="44" rx="6"/>
<text class="t tc" x="278" y="62">bật</text>
<line class="c2 thick" x1="342" y1="58" x2="394" y2="58"/><line class="c2 thick" x1="395" y1="49" x2="395" y2="67"/>
<rect class="fm" fill-opacity="0.06" x="402" y="36" width="128" height="44" rx="6"/><rect class="cm dash" x="402" y="36" width="128" height="44" rx="6"/>
<text class="t tc" x="466" y="62">bị dập</text>
<line class="cm" x1="530" y1="58" x2="550" y2="58"/><polygon class="fm" points="558,58 549,53 549,63"/>
<text class="tb tc" x="618" y="55">“Bóng rổ”</text><text class="ts tc" x="618" y="72">đúng</text>
<rect class="fb" x="4" y="108" width="172" height="56" rx="6"/><rect class="cm" x="4" y="108" width="172" height="56" rx="6"/>
<text class="t tc" x="90" y="132">Michael Batkin</text><text class="ts tc" x="90" y="150">một cái tên lạ</text>
<line class="cm dash" x1="176" y1="136" x2="206" y2="136"/>
<polygon class="fm" points="214,136 205,131 205,141"/>
<rect class="fm" fill-opacity="0.06" x="214" y="114" width="128" height="44" rx="6"/><rect class="cm dash" x="214" y="114" width="128" height="44" rx="6"/>
<text class="t tc" x="278" y="140">tắt</text>
<line class="cm dash" x1="342" y1="136" x2="394" y2="136"/><line class="cm" x1="395" y1="127" x2="395" y2="145"/>
<rect class="f1" fill-opacity="0.2" x="402" y="114" width="128" height="44" rx="6"/><rect class="c1" x="402" y="114" width="128" height="44" rx="6"/>
<text class="t tc" x="466" y="140">bật</text>
<line class="cm" x1="530" y1="136" x2="550" y2="136"/><polygon class="fm" points="558,136 549,131 549,141"/>
<text class="tb tc" x="618" y="133">“Tôi không biết”</text><text class="ts tc" x="618" y="150">từ chối</text>
<rect class="fb" x="4" y="186" width="172" height="56" rx="6"/><rect class="cm" x="4" y="186" width="172" height="56" rx="6"/>
<text class="t tc" x="90" y="210">Andrej Karpathy</text><text class="ts tc" x="90" y="228">một bài báo ông viết</text>
<line class="c3 thick" x1="176" y1="214" x2="206" y2="214"/>
<polygon class="f3" points="214,214 205,209 205,219"/>
<rect class="f3" fill-opacity="0.2" x="214" y="192" width="128" height="44" rx="6"/><rect class="c3" x="214" y="192" width="128" height="44" rx="6"/>
<text class="t tc" x="278" y="218">bật</text>
<line class="c2 thick" x1="342" y1="214" x2="394" y2="214"/><line class="c2 thick" x1="395" y1="205" x2="395" y2="223"/>
<rect class="fm" fill-opacity="0.06" x="402" y="192" width="128" height="44" rx="6"/><rect class="cm dash" x="402" y="192" width="128" height="44" rx="6"/>
<text class="t tc" x="466" y="218">bị dập</text>
<line class="cm" x1="530" y1="214" x2="550" y2="214"/><polygon class="fm" points="558,214 549,209 549,219"/>
<text class="tb tc" x="618" y="211">sai bài báo</text><text class="ts tc" x="618" y="228">hallucination</text>
</svg>
<figcaption>Hình 2. Một cái tên quen có thể gây ra hallucination như thế nào (minh hoạ). Tín hiệu "không trả lời được" bật sẵn, và "thực thể quen" dập nó đi. Hàng thứ ba là trường hợp hỏng: tên thì quen nên "không trả lời được" bị tắt, nhưng mô hình lại không biết điều được hỏi.
<span class="nb-credit">Dựa theo Lindsey et al. (2025), <a href="https://transformer-circuits.pub/2025/attribution-graphs/biology.html">On the Biology of a Large Language Model</a>. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

Nhận ra một *cái tên* và biết một *dữ kiện* là hai chuyện khác nhau, nhưng tín hiệu "không trả lời được" lại phản ứng với cái tên. Khi được hỏi về một bài báo của Andrej Karpathy, một nhà nghiên cứu AI nổi tiếng, mô hình nêu một bài nổi tiếng mà ông không hề viết. Các tín hiệu này còn là nguyên nhân gây ra hành vi. Michael Batkin là một nhân vật bịa, và khi được hỏi ông chơi môn thể thao nào, mô hình bình thường sẽ từ chối. Khi các nhà nghiên cứu ép bật tín hiệu "biết câu trả lời", mô hình nói bừa một môn thể thao. (Họ phải thay đổi tín hiệu rất mạnh, nên hẳn các phần khác của mô hình cũng có vai trò.)

Có hai cách thường dùng để biết một mô hình không chắc đến đâu:

- **Nhìn vào bên trong.** [[Interpretability#Probing representations|Probe]] là một bộ phân loại nhỏ, đọc các trạng thái ẩn của mô hình rồi dự đoán câu trả lời sẽ đúng hay sai. Nó gần như không tốn thêm chi phí, nhưng cần truy cập được trọng số và cần các câu trả lời mẫu đã chấm đúng hay sai; ngoài ra, probe huấn luyện trên tập dữ liệu này thường hỏng trên tập khác (Orgad et al., 2024).
- **Hỏi nhiều lần.** Lấy mẫu vài câu trả lời rồi đo xem ý nghĩa của chúng lệch nhau bao nhiêu. Đó là **semantic entropy**; bài [[Calibration and Uncertainty]] tính tay từng bước. Cách này chỉ cần đầu ra của mô hình, nhưng không phát hiện được những điều sai mà lần nào mô hình cũng lặp lại, vì khi đó các câu trả lời đều khớp nhau.

Đặt temperature bằng 0 cũng không giúp được. Khi đó mô hình luôn chọn token tiếp theo có xác suất cao nhất, nên lần nào cũng cho cùng một câu trả lời, và câu đó vẫn có thể sai.

## Để "Tôi không biết" cũng có lợi {#make-i-dont-know-pay}
### Chấm theo accuracy là thưởng cho đoán mò {#accuracy-rewards-guessing}
Nếu trả lời sai và nói "Tôi không biết" đều được 0 điểm thì đoán không bao giờ thiệt, và một mô hình được huấn luyện và xếp hạng theo cách đó sẽ học cách đoán. Kalai và cộng sự (*Nature*, 2026) cho thấy tác động này bằng một biện pháp an toàn đơn giản: cho mô hình trả lời hai lần, và từ chối (không đưa ra câu trả lời) nếu hai câu trả lời không khớp. Trên SimpleQA, bộ 4,326 câu hỏi kiến thức ngắn và cố ý ra khó, GPT-5 có tỉ lệ câu đúng, sai và từ chối như sau:

| | Đúng | Sai | Từ chối | Đúng trong số câu đã trả lời |
|---|---|---|---|---|
| bình thường | 0.49 | 0.44 | 0.07 | 53% |
| có biện pháp an toàn | 0.42 | 0.14 | 0.44 | 75% |

(Bài báo cho tỉ lệ câu đúng, 0.49 và 0.42, và điểm số khi mỗi câu sai bị trừ 1 điểm, 0.05 và 0.28. Tỉ lệ câu sai là hiệu của chúng, $$0.49 - 0.05 = 0.44$$ và $$0.42 - 0.28 = 0.14$$, phần còn lại là từ chối. Cột cuối là số câu đúng chia cho số câu đúng cộng câu sai, chẳng hạn $$0.49/0.93 = 53\%$$.) Biện pháp an toàn loại được khoảng hai phần ba số lỗi. Vậy mà tính theo accuracy, tức tỉ lệ câu đúng, thì nó trông kém hơn, 42% so với 49%, và accuracy giảm ở cả bốn mô hình họ thử.

Giờ cho mỗi câu đúng được 1 điểm và mỗi câu sai mất $$\lambda$$ điểm. Mô hình bình thường khi đó được $$0.49 - 0.44\lambda$$ điểm, còn mô hình có biện pháp an toàn được $$0.42 - 0.14\lambda$$. Để tìm mức phạt mà từ đó biện pháp an toàn thắng, ta cho hai điểm số bằng nhau:

$$
0.49 - 0.44 \lambda = 0.42 - 0.14 \lambda \quad\Rightarrow\quad \lambda = \frac{0.07}{0.30} \approx 0.23 .
$$

Nếu cái giá của một câu sai lớn hơn khoảng một phần tư cái lợi của một câu đúng thì biện pháp an toàn là đáng. Bảng xếp hạng theo accuracy không cho bạn thấy điều này.

### Cho phép từ chối hiệu quả hơn nêu một con số {#permission-works-better-than-a-number}
Viết thẳng "chỉ trả lời nếu bạn chắc 90%" có được không? Moon (2026) thử điều này trên các mô hình mở từ 3 đến 8 tỉ tham số. Thêm một dòng chỉ cho phép trả lời hoặc nói "Tôi xin không trả lời" làm tỉ lệ câu hỏi bị từ chối tăng từ 20% lên 91%. Sau đó, đổi mức chắc chắn yêu cầu từ 50% lên 90% chỉ làm tỉ lệ này thay đổi −0.8 điểm phần trăm. Mô hình phản ứng với *sự cho phép*, không phải với *con số*.

Vì vậy hãy cho mô hình một cách từ chối rõ ràng, và đặt ngưỡng ở bên ngoài mô hình: tính một điểm tin cậy, chẳng hạn từ mức bất đồng giữa nhiều câu trả lời. Trên các câu hỏi đã biết đáp án thuộc đúng lĩnh vực của bạn, hãy kiểm tra xem ở mỗi mức điểm mô hình đúng bao nhiêu lần. Rồi để chương trình của bạn, không phải mô hình, quyết định từ mức điểm nào thì câu trả lời được đưa ra.

Cách chấm điểm này cũng dùng được làm phần thưởng (reward) khi huấn luyện. **TruthRL** (Wei et al., 2025) cho +1 nếu đúng, 0 nếu từ chối và −1 nếu sai. Khi không có tìm kiếm, Qwen2.5-7B, một mô hình mở 7 tỉ tham số, đi từ 61% sai và 23% đúng đến 13% sai và 19% đúng. Khi huấn luyện chỉ thưởng cho câu đúng và coi từ chối như câu sai, kết quả là 71% sai và 29% đúng, tức là mô hình không bao giờ từ chối. TruthRL mắc ít lỗi hơn hẳn nhưng cũng trả lời đúng ít hơn, 19% thay vì 29%. Vì vậy hãy đếm cả những câu mô hình từ chối dù đáng ra trả lời được.

## Gắn khẳng định với bằng chứng {#grounding-claims-in-evidence}
**Grounding** nghĩa là mỗi khẳng định đều lần ngược được về một thứ nằm ngoài trí nhớ của mô hình: một đoạn văn, một dòng trong cơ sở dữ liệu, kết quả của một công cụ, một vùng ảnh. Bài [[Retrieval-Augmented Generation]] giải thích cách tìm tài liệu và đưa chúng vào prompt. Ở đây ta xem vì sao kết quả vẫn có thể thiếu căn cứ.

### Tìm kiếm có ích, nếu kiểm tra từng khẳng định {#search-helps-if-every-claim-is-checked}
WikiChat, một hệ thống của Stanford, cho mô hình viết câu trả lời, tách nó thành từng khẳng định, bỏ những khẳng định mà Wikipedia không ủng hộ, rồi viết lại câu trả lời từ phần còn lại cùng với các đoạn đã truy xuất. Trong các cuộc trò chuyện với người dùng thật về những chủ đề mới, 97.9% khẳng định của nó có nguồn ủng hộ, so với 42.9% khi chỉ dùng GPT-4 (Semnani et al., 2023). Vậy mà 40 người dùng chấm hai hệ thống 3.8 và 3.4 trên 5, chênh lệch nhỏ hơn nhiều. Điều này gợi ý rằng người đọc không phải lúc nào cũng nhận ra những khẳng định thiếu căn cứ.

### Chỉ tìm kiếm thôi thì chưa đủ {#search-alone-is-not-enough}
Các công cụ tra cứu pháp lý thương mại từng được quảng cáo là tránh được hallucination vì chúng tìm trong án lệ thật. Magesh và cộng sự (2024), cũng ở Stanford, soạn 202 câu hỏi và kiểm tra câu trả lời bằng tay (Hình 3).

<figure class="nb-fig">
<img src="/assets/img/notebook/hallucination-grounding-legal-tools.png" alt="Trái: cột chồng gồm câu trả lời chính xác, chưa đầy đủ và hallucination. Lexis 65, 18 và 17 phần trăm; Westlaw 42, 25 và 33; Practical Law 20, 63 và 17; GPT-4 49, 8 và 43. Phải: tỉ lệ hallucination trong các câu trả lời trực tiếp, có thanh sai số: Lexis khoảng 0.20, Westlaw 0.43, Practical Law 0.46, GPT-4 0.47." width="680" loading="lazy">
<figcaption>Hình 3. Ba công cụ tra cứu pháp lý có truy xuất, và GPT-4 không có truy xuất, trên 202 câu hỏi. Trái: mọi câu trả lời. Phải: chỉ các câu trả lời trực tiếp. Practical Law trông có vẻ an toàn ở hình trái vì nó thường không trả lời thẳng.
<span class="nb-credit">Nguồn: Magesh et al. (2024), <a href="https://arxiv.org/abs/2405.20362">Hallucination-Free? Assessing the Reliability of Leading AI Legal Research Tools</a>, Fig. 4. CC BY 4.0.</span></figcaption>
</figure>

Lỗi điển hình không phải là một vụ án bịa ra. Đường link dẫn đến một văn bản có thật, nhưng văn bản đó không nói điều công cụ khẳng định, đã bị bác bỏ, hoặc là của một tòa án khác không áp dụng được. Truy xuất kém là một nguyên nhân, nhưng suy luận sai từ một nguồn tốt cũng vậy, nên một bộ tìm kiếm tốt hơn chỉ giải quyết được một phần vấn đề.

Tìm kiếm còn có thể khiến mô hình trả lời khi đáng ra phải từ chối. Joren và cộng sự (2025) xét xem đoạn văn truy xuất được có **đủ** để trả lời câu hỏi không. Khi không đủ, các mô hình mạnh thường trả lời sai thay vì từ chối. Tính trên mọi câu hỏi, Claude 3.5 Sonnet từ chối 84% khi không có truy xuất và 52% khi có. Một phần mức giảm đó là tốt, vì có thêm câu đúng. Ở phần còn lại, mô hình trả lời mà không có căn cứ tốt và đã sai. Một cách phòng hữu ích là thêm một bước riêng trước khi trả lời: "Các đoạn này có chứa điều cần tìm không?"

### Ba kiểu sai của một trích dẫn {#three-ways-a-citation-can-be-wrong}
1. **Nó không tồn tại.** Rao và cộng sự (2026) kiểm tra hơn 200,000 đường link từ các mô hình thương mại và agent nghiên cứu; 3–13% có lẽ là bịa.
2. **Nó tồn tại nhưng không ủng hộ khẳng định.** Kiểu này phổ biến hơn nhiều. Onweller và cộng sự (2026) thử các mô hình viết báo cáo dài có trích dẫn. Ở nhóm dẫn đầu, hơn 94% đường link mở được, nhưng trang web chỉ ủng hộ khẳng định đi kèm trong 39–77% trường hợp.
3. **Nó ủng hộ khẳng định, nhưng mô hình không dùng đến nó.** Mô hình trả lời từ trí nhớ rồi mới tìm một trang cho khớp, nên trích dẫn không nói lên gì về cách câu trả lời được tạo ra.

Tìm nhiều hơn không tự động an toàn hơn. Khi Onweller và cộng sự nâng giới hạn từ 2 lên 150 lần gọi công cụ, tỉ lệ khẳng định được ủng hộ giảm từ 80% xuống 58% ở một agent và từ 79% xuống 17% ở một agent khác, trong khi các trang vẫn đúng chủ đề. (Người chấm là một mô hình ngôn ngữ, nên hãy tin xu hướng hơn là con số chính xác.)

## Đo theo từng khẳng định {#measure-it-claim-by-claim}
Một câu trả lời dài lẫn cả đúng lẫn sai, nên một phán quyết chung cho cả câu trả lời nói lên rất ít. **FActScore** (Min et al., 2023) tách nó thành các **atomic fact** (dữ kiện đơn), tức là những câu ngắn chỉ có thể đúng hoặc sai, rồi báo cáo tỉ lệ được một nguồn đáng tin ủng hộ. Tỉ lệ này là một loại precision: trong mọi điều câu trả lời khẳng định, bao nhiêu phần là đúng? Trên các bài tiểu sử, ChatGPT đạt 58%, và thấp hơn với những người ít nổi tiếng.

Tỉ lệ khẳng định đúng cao không có nghĩa là cả câu trả lời đều đúng. Nếu mỗi khẳng định đúng với xác suất 0.95, độc lập với nhau, thì một câu trả lời có 30 khẳng định đúng hoàn toàn với xác suất

$$
0.95^{30} \approx 0.21 .
$$

Vậy 95% số khẳng định là đúng, nhưng chỉ 21% số câu trả lời không có lỗi nào. Hãy luôn nói rõ bạn đang báo cáo tỉ lệ nào trong hai tỉ lệ này.

Chỉ dùng precision còn thưởng cho việc nói ít. Câu trả lời có 19 trên 20 khẳng định được ủng hộ đạt precision 0.95; câu có 40 trên 50 chỉ đạt 0.80 nhưng cho người đọc biết nhiều gấp đôi. Hãy báo cáo số khẳng định được ủng hộ bên cạnh precision.

Bộ kiểm tra thường cũng là một mô hình ngôn ngữ, và cả nó lẫn những người được đem ra so sánh đều có lúc sai. Trong một nghiên cứu, một bộ kiểm tra như vậy đồng ý với người gán nhãn ở 72% số dữ kiện; trong 100 chỗ bất đồng được lấy mẫu, bộ kiểm tra đúng 76 lần, còn con người đúng 19 lần (Wei et al., 2024). Hãy tự gán nhãn một mẫu và đo xem bộ kiểm tra đồng ý với bạn bao nhiêu lần, sau khi trừ phần trùng hợp ngẫu nhiên ([[Evaluating LLMs#Checking the judge with Cohens kappa|hệ số kappa của Cohen]]), trước khi tin vào một chênh lệch hai, ba điểm.

## Khi nguồn là một bức ảnh {#when-the-source-is-an-image}
[[Vision-Language Models|Mô hình thị giác–ngôn ngữ]] đọc một bức ảnh và trả lời câu hỏi về nó bằng văn bản. Ở đây nguồn là bức ảnh. Nhưng phần viết ra câu trả lời là một mô hình ngôn ngữ, và từ văn bản huấn luyện nó đã học được điều gì là thông thường, chẳng hạn chuối thì màu vàng. Leng và cộng sự (2024) cho mô hình xem một quả chuối *đen* và hỏi nó màu gì (Hình 4). Khi ảnh rõ, mô hình nói màu đen. Khi thêm ngày càng nhiều nhiễu ngẫu nhiên vào ảnh, "vàng" trở thành câu trả lời có xác suất cao nhất.

<figure class="nb-fig">
<img src="/assets/img/notebook/hallucination-grounding-language-prior-banana.png" alt="Trái: giỏ trái cây có một quả chuối đen, bản rõ và bản có nhiễu, cùng câu hỏi The color of the banana is. Logit với ảnh rõ: black 16.72, dark 14.45, yellow 11.27, green 12.30. Với ảnh nhiễu: black 12.57, dark 11.84, yellow 14.74, green 13.57. Phải: log xác suất theo số bước nhiễu từ 0 đến 900; black giảm từ khoảng âm 0.5 xuống âm 4.7, còn yellow tăng từ khoảng âm 6.5 lên âm 1.4 và vượt lên sau 800 bước." width="680" loading="lazy">
<figcaption>Hình 4. Một quả chuối đen khi nhiễu tăng dần. Lúc ảnh không còn đọc được, câu trả lời chuyển sang các màu thường gặp là vàng và xanh.
<span class="nb-credit">Nguồn: Leng et al. (2024), <a href="https://arxiv.org/abs/2311.16922">Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding</a>, Fig. 2. CC BY 4.0.</span></figcaption>
</figure>

Vì vậy, trả lời đúng về một quả chuối vàng chẳng chứng minh được bao nhiêu: mô hình có thể nói vậy mà không cần nhìn. Để kiểm tra xem nó có nhìn không, hãy dùng những trường hợp mà câu trả lời quen thuộc là sai. Đưa hai ảnh chỉ khác nhau một chi tiết và cần hai câu trả lời khác nhau, và chỉ cho điểm khi cả hai đều đúng. Hoặc che vùng ảnh quan trọng rồi hỏi lại; nếu câu trả lời vẫn như cũ thì nó không đến từ vùng đó.

## Làm gì trong thực tế {#what-to-do-in-practice}
1. **Định nghĩa lỗi.** Không trung thành với nguồn, sai sự thật, hay cả hai? Một câu trả lời sai gây thiệt hại thế nào so với không trả lời?
2. **Thu thập 100–200 câu hỏi thật**, trong đó có vài câu mà nguồn của bạn không trả lời được. Chấm từng câu trả lời là đúng, sai hay từ chối, và ghi nguyên nhân của mỗi câu sai: không truy xuất được, chưa đủ thông tin, đọc sai, hay bịa.
3. **Sửa nguyên nhân hay gặp nhất.** Nếu thiếu đoạn văn cần thiết, hãy cải thiện truy xuất. Nếu có mà đọc sai, hãy thử mô hình mạnh hơn hoặc đưa ít đoạn hơn.
4. **Kiểm chứng sau khi viết.** So từng khẳng định với đoạn văn được trích dẫn, rồi xóa hoặc đánh dấu những chỗ không khớp. Chỗ nào dùng code được thì dùng: đường link có mở được không, câu trích có nằm trong nguồn không, các con số có khớp không?
5. **Cho phép mô hình từ chối**, và để chương trình của bạn quyết định câu trả lời nào được đưa ra. Hãy chọn ngưỡng tin cậy trên những câu hỏi chưa dùng cho việc gì khác.
6. **Cho thấy bằng chứng.** Đặt câu trích ngay cạnh khẳng định để người đọc kiểm tra được nhanh.

Với câu hỏi mở, không cách nào ở trên đưa tỉ lệ lỗi về 0. Ở nơi mà một lỗi gây hậu quả nghiêm trọng, phải có người kiểm tra.

## Tự kiểm tra {#check-yourself}
<details class="nb-check" markdown="1">
<summary markdown="span">Một kho văn bản có 5,000 câu không lỗi dạng "người X sinh ra ở thị trấn Y", trong đó 1,500 câu nói về những người chỉ xuất hiện một lần. Bạn dự đoán một mô hình gốc đã hiệu chuẩn sẽ sai bao nhiêu khi viết những câu như vậy? Làm sạch dữ liệu có giảm được không?</summary>

Khoảng $$1500/5000 = 30\%$$, thấp hơn một chút vì đôi khi đoán trúng một thị trấn đông người (xem [Những điều chỉ gặp một lần](#facts-seen-once)). Làm sạch không giúp gì: dữ liệu vốn không có lỗi. Một công cụ tìm kiếm, hoặc huấn luyện để mô hình biết nói "Tôi không biết", thì có.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Hệ thống A đúng 60% số câu hỏi, sai 30% và từ chối 10%. Hệ thống B: 50%, 10%, 40%. Phạt từ mức nào thì bạn nên chọn B?</summary>

Cho mỗi câu đúng được 1 điểm và mỗi câu sai mất $$\lambda$$ điểm. Đặt $$0.60 - 0.30\lambda = 0.50 - 0.10\lambda$$. Khi đó $$0.10 = 0.20\lambda$$, nên $$\lambda = 0.5$$. Nếu cái giá của một câu sai lớn hơn một nửa cái lợi của một câu đúng, hãy chọn B.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Một bộ phát hiện báo động ở 80% số khẳng định sai và 10% số khẳng định đúng. Trong các câu trả lời của bạn, 5% khẳng định là sai. Trong số khẳng định bị báo động, bao nhiêu phần thật sự sai?</summary>

Lấy 1,000 khẳng định: 50 sai, 950 đúng. Bộ phát hiện báo động 80% của 50, tức 40, và 10% của 950, tức 95. Trong 135 khẳng định bị báo động, $$40/135 \approx 30\%$$ thật sự sai. Cứ mười báo động thì bảy cái nhầm. Vậy hãy tra lại khẳng định trước khi xóa nó.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Mọi đường link trong một báo cáo do mô hình viết đều mở được, và trang nào cũng đúng chủ đề. Vì sao như vậy vẫn chưa đủ?</summary>

Trang đó có thể không ủng hộ câu mà nó được gắn vào, và đây là kiểu trích dẫn hỏng thường gặp nhất. Hãy so khẳng định với nội dung của trang, đừng chỉ so chủ đề.
</details>

## Tìm hiểu thêm {#learn-more}
- Lilian Weng (2024), [Extrinsic Hallucinations in LLMs](https://lilianweng.github.io/posts/2024-07-07-hallucination/): tổng quan dễ hiểu về nguyên nhân, cách phát hiện và cách sửa, tính đến giữa năm 2024.
- Kalai et al. (2026), [Evaluating large language models for accuracy incentivizes hallucinations](https://www.nature.com/articles/s41586-026-10549-w), và [bài viết ngắn](https://openai.com/index/why-language-models-hallucinate/) của OpenAI về nghiên cứu này. Lập luận về ngày sinh lấy từ Kalai và Vempala (2024), [Calibrated Language Models Must Hallucinate](https://arxiv.org/abs/2311.14648).
- Anthropic (2025), [Tracing the thoughts of a large language model](https://www.anthropic.com/research/tracing-thoughts-language-model): phiên bản dễ đọc của mạch trong Hình 2.
- Stanford [CS224V](https://web.stanford.edu/class/cs224v/schedule.html) (mùa thu 2026), bài giảng "How to RAG without hallucination", đọc cùng bài báo [WikiChat](https://arxiv.org/abs/2305.14292): xây một pipeline kiểm tra từng khẳng định.
- Huấn luyện và phát hiện: Gekhman et al. (2024), [Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?](https://arxiv.org/abs/2405.05904); Orgad et al. (2024), [LLMs Know More Than They Show](https://arxiv.org/abs/2410.02707).
- Từ chối trả lời: Moon (2026), [Abstention Is Not Threshold Compliance](https://arxiv.org/abs/2611.14661); Wei et al. (2025), [TruthRL](https://arxiv.org/abs/2509.25760).
- Grounding (bám vào nguồn): Joren et al. (2025), [Sufficient Context](https://arxiv.org/abs/2411.06037); Rao et al. (2026), [Detecting and Correcting Reference Hallucinations](https://arxiv.org/abs/2604.03173); Onweller et al. (2026), [Cited but Not Verified](https://arxiv.org/abs/2605.06635).
- Đo lường: Min et al. (2023), [FActScore](https://arxiv.org/abs/2305.14251); Wei et al. (2024), [Long-form factuality in large language models](https://arxiv.org/abs/2403.18802).
