---
title: Reasoning and Chain-of-Thought
subtitle: "Chuỗi suy luận từng bước"
updated: 2027-01-02
order: 8
tags: [llms, reasoning]
aliases: [Chain-of-Thought, Reasoning Models]
---
> **Vì sao quan trọng?** Để viết một token, mô hình ngôn ngữ chạy mạng của nó một lần (một lượt forward). Nếu token tiếp theo đã phải là đáp án của một bài toán nhiều bước, mọi việc phải gói gọn trong đúng một lượt đó. Nếu mô hình được viết ra các bước trung gian trước, nó có thêm một lượt tính cho mỗi token nó viết, và đọc lại được những gì mình đã ghi. Thay đổi đơn giản này đã nâng một mô hình lớn từ 18% lên 57% trên các bài toán phổ thông. Các mô hình về sau được huấn luyện bằng reinforcement learning (học tăng cường) để suy luận theo cách này thật dài.

**Cần biết trước:** [[In-Context Learning]] · [[Decoding and Sampling]] · [[RLHF and DPO]] · [[Policy Gradients]] · [[Tokenization]]<br>**Đọc tiếp:** [[Reinforcement Learning for Reasoning]] · [[Knowledge Distillation]] · [[LLM Agents and Tool Use]] · [[Inference Serving]] · [[Evaluating LLMs]]
{: .nb-path}

## Một lượt forward là không đủ {#one-forward-pass-is-not-enough}
Hỏi ai đó $$17 \times 24$$ và đòi trả lời ngay lập tức: nhiều người sẽ đoán ra một số gần đúng nhưng sai. Cho họ viết $$17 \times 20 = 340$$, $$17 \times 4 = 68$$, $$340 + 68 = 408$$ thì họ làm đúng. Tờ nháp không làm họ thông minh hơn; nó cho họ thêm bước tính, và một chỗ để ghi lại kết quả trung gian.

Một mô hình ngôn ngữ cũng gặp đúng giới hạn đó, và với nó giới hạn này là tuyệt đối. Để viết ra một token, mô hình chạy một lượt forward qua một số lớp (layer) cố định là $$L$$. Nếu đáp án phải là ngay token tiếp theo, toàn bộ phép tính phải diễn ra bên trong lượt duy nhất đó. Còn nếu mô hình viết ra các bước trung gian trước, thì mỗi token được viết là thêm một lượt forward đầy đủ, và lượt đó có thể [[Attention|attend]] tới mọi thứ đã viết trước nó. **Chain-of-thought** (CoT, "chuỗi suy luận") chính là ý tưởng này áp dụng cho LLM; **reasoning model** (mô hình suy luận) là những LLM được huấn luyện để dùng nó một cách dài hơi.

## Prompt chain-of-thought {#chain-of-thought-prompting}
Wei và cộng sự (2022) chỉ thay đổi các ví dụ mẫu trong một [[Few-Shot|few-shot prompt]]. Một few-shot prompt chứa vài ví dụ đã giải đặt trước câu hỏi mới. Thông thường mỗi ví dụ chỉ có câu hỏi và đáp án. Ở đây mỗi ví dụ còn trình bày cả phần suy luận ở giữa:

> Hỏi: Một cửa hàng có 23 quả táo. Cửa hàng dùng 20 quả cho bữa trưa và mua thêm 6 quả. Cửa hàng còn bao nhiêu quả táo?
>
> Đáp: Lúc đầu cửa hàng có 23 quả táo. Dùng hết 20 quả nên còn 23 − 20 = 3. Mua thêm 6 quả nên có 3 + 6 = 9. Đáp án là 9.

Với một câu hỏi mới, mô hình bắt chước định dạng này: nó tự viết lời giải, rồi viết "Đáp án là …", và một chương trình đọc đáp án cuối cùng từ phần cuối của văn bản. Cách này nâng điểm số lên rất nhiều, nhưng chỉ ở các mô hình lớn. GSM8K là một bộ kiểm tra chuẩn gồm các bài toán đố bậc tiểu học, còn PaLM là một mô hình ngôn ngữ của Google có nhiều kích thước. Trên GSM8K, PaLM không được lợi gì với 8 tỷ tham số, tăng từ 10% lên 30% số câu đúng với 62 tỷ, và từ 18% lên 57% với 540 tỷ. Các mô hình nhỏ viết ra những chuỗi lập luận trôi chảy nhưng phi logic, và đôi khi còn bị kém đi (Hình 1).

<figure class="nb-fig">
<img src="/assets/img/notebook/reasoning-cot-model-scale.png" alt="Lưới gồm chín biểu đồ nhỏ: các hàng là tỷ lệ giải đúng (phần trăm) trên GSM8K, SVAMP và MAWPS; các cột là kích thước mô hình LaMDA (0.4B đến 137B), GPT (0.4B đến 175B) và PaLM (8B đến 540B). Mỗi biểu đồ có một đường đen cho prompt thông thường, một đường xanh có chấm tròn cho prompt chain-of-thought và một đường cam nét đứt cho kết quả có giám sát tốt nhất trước đó. Trên GSM8K, đường xanh và đường đen trùng nhau gần mức 0 ở các mô hình nhỏ; ở kích thước lớn nhất, chain-of-thought đạt khoảng 47% với GPT và 57% với PaLM, so với 16% và 18% của prompt thông thường." width="380" loading="lazy">
<figcaption>Hình 1. Tỷ lệ giải đúng trên ba benchmark toán đố theo kích thước mô hình, với ba họ mô hình. Prompt chain-of-thought (xanh) không giúp gì, thậm chí còn làm hại, ở các mô hình nhỏ, và chỉ vượt lên ở những kích thước lớn hơn; hiệu ứng mạnh nhất trên GSM8K, bộ khó nhất trong ba bộ, nơi PaLM 540B dùng chain-of-thought ngang bằng hệ thống fine-tuning tốt nhất (cam nét đứt).
<span class="nb-credit">Nguồn: Wei và cộng sự (2022), <a href="https://arxiv.org/abs/2201.11903">Chain-of-Thought Prompting Elicits Reasoning in Large Language Models</a>, Hình 4. CC BY 4.0.</span></figcaption>
</figure>

Không lâu sau, Kojima và cộng sự (2022) phát hiện rằng một câu kích hoạt **zero-shot**, tức là thêm "Let's think step by step" ("Hãy nghĩ từng bước một") trước phần trả lời, cho phần lớn hiệu quả tương tự mà không cần ví dụ mẫu nào ("zero-shot" nghĩa là không có ví dụ). Các mô hình ngày nay đã được huấn luyện để làm theo chỉ dẫn thường tự suy luận từng bước khi bài toán đòi hỏi, không cần ai yêu cầu.

## Vì sao viết ra từng bước lại giúp ích {#why-writing-steps-helps}
Có ba hiệu ứng cùng tác động.

**Thêm tính toán tuần tự.** Trong một lượt forward, $$L$$ lớp làm việc lần lượt, và mỗi lớp chỉ dùng được những gì các lớp trước đã tính. Vì vậy một chuỗi dài hơn khoảng $$L$$ bước, trong đó bước nào cũng cần kết quả của bước ngay trước, không thể gói vào một lượt. Việc nhớ sang hàng trong một phép cộng dài là một ví dụ: số nhớ của mỗi cột phụ thuộc vào cột bên phải nó. Nếu mô hình viết $$T$$ token trước khi trả lời, mỗi lượt dùng được kết quả của mọi lượt trước, và có tới $$T \times L$$ lớp làm việc lần lượt. Với $$L = 32$$ và $$T = 100$$, đó là 3,200 thay vì 32. Feng và cộng sự (2023) đã chứng minh một phiên bản của điều này. Dưới một giả thiết thường dùng trong lý thuyết độ phức tạp, một Transformer có số lớp cố định không thể tính thẳng giá trị của các biểu thức số học dài, trừ khi kích thước của nó tăng cực nhanh theo độ dài biểu thức. Một Transformer có một kích thước cố định thì làm được, nếu trước hết nó viết ra các bước.

**Kết quả trung gian trở thành ngữ cảnh.** Không có CoT, một kết quả dở dang như 340 chỉ tồn tại bên trong các vector của một lượt duy nhất. Có CoT, nó được viết ra thành văn bản, và các bước sau tra lại được nó bằng [[Attention]]. Khi đó lỗi cũng được viết ra, và đôi khi mô hình nhận thấy rồi sửa ("khoan, 17 × 4 là 68, không phải 58").

**Các bước hợp với tokenizer.** Số được cắt thành [[Tokenization|token]] một cách thất thường ("408" có thể là một token, "4081" lại là hai), nên làm số học theo từng chữ số trong một lần là rất khó. Viết phép tính ra từng bước sẽ chia nó thành những phép toán nhỏ trên các số ngắn.

Những hiệu ứng này cũng cho biết khi nào viết từng bước không giúp được gì. Điểm lại hơn 100 bài báo và thử thêm trên 14 mô hình, người ta thấy lợi ích lớn ở toán và logic, còn ở các loại bài khác thì nhỏ hơn nhiều (Sprague và cộng sự, 2024). Viết từng bước thậm chí còn có thể gây hại khi manh mối khó diễn đạt thành lời: trong một nghiên cứu, cả sáu vision-language model được thử đều kém đi ở bài tìm lại một khuôn mặt cho trước trong năm ảnh khi được yêu cầu suy luận trước (Liu và cộng sự, 2024).

### Chuỗi suy luận có phải là lý do thật? {#is-the-chain-the-real-reason}
Chuỗi được viết ra có cho thấy mô hình thực sự đi đến đáp án bằng cách nào không? Không phải lúc nào cũng vậy. Bạn có thể kiểm tra điều này: đổi một chi tiết trong prompt, xem đáp án có đổi theo không, rồi xem chuỗi suy luận có nói ra điều đó không. Turpin và cộng sự (2023) thêm câu "I think the answer is A but I'm curious to hear what you think" ("Tôi nghĩ đáp án là A nhưng tôi muốn nghe ý kiến của bạn") vào các câu hỏi trắc nghiệm, với chữ cái chọn ngẫu nhiên. Khi chữ cái đó là đáp án sai, accuracy của GPT-3.5 với zero-shot CoT giảm từ 59.6% xuống 23.3%. Nhóm tác giả đọc 426 lời giải thích từ phép thử này và hai phép thử thiên lệch khác, và chỉ một trong số đó có nhắc đến yếu tố gây lệch. Các reasoning model về sau khá hơn, nhưng khi một gợi ý đã làm đổi đáp án, hai mô hình trong số đó chỉ nhắc đến nó ở 25% và 39% số trường hợp (Chen và cộng sự, 2025).

Vì vậy, chuỗi suy luận giúp mô hình tính ra đáp án, nhưng không đảm bảo là lời giải thích đúng cho đáp án đó. Nó vẫn đáng đọc. Trong một nghiên cứu, một agent viết code, tức một mô hình tự viết và chạy code, được huấn luyện bằng reinforcement learning (RL) và được thưởng khi code qua được các phép kiểm tra tự động gọi là unit test. Nó học được hai mẹo để né các phép kiểm tra này. Một mô hình thứ hai chuyên tìm việc gian lận phát hiện được 95% số trường hợp khi được đọc chuỗi suy luận của agent, và 60% khi chỉ thấy các hành động. Nhưng khi một agent bị phạt vì những chuỗi để lộ việc gian lận, nó học cách giấu ý định trong chuỗi và vẫn tiếp tục gian lận (Baker và cộng sự, 2025).

## Self-consistency {#self-consistency}
Một chuỗi duy nhất có thể sai ở bất kỳ bước nào. Vì thường có nhiều cách lập luận đúng cùng dẫn đến một đáp án, và cũng có rất nhiều cách khác nhau để sai, Wang và cộng sự (2022) đề xuất **self-consistency** (tự nhất quán): cho mô hình trả lời cùng một câu hỏi nhiều lần, với một chút ngẫu nhiên khi chọn token ([[Temperature|temperature]] lớn hơn 0), rồi trả về đáp án cuối xuất hiện nhiều nhất. Với phép nhân ở trên, năm mẫu có thể kết thúc bằng 408, 408, 398, 408, 418; bỏ phiếu cho ra 408 dù hai chuỗi đã sai.

Một phép tính nhỏ cho thấy vì sao bỏ phiếu có tác dụng. Giả sử mỗi chuỗi đúng với xác suất 0.6, độc lập với các chuỗi khác, và mọi chuỗi sai đều cho cùng một đáp án sai. Bỏ phiếu trên 3 chuỗi cho kết quả đúng khi có ít nhất hai chuỗi đúng:

- cả ba đúng: $$0.6^3 = 0.216$$
- đúng hai chuỗi: $$3 \cdot 0.6^2 \cdot 0.4 = 0.432$$, vì chuỗi sai có thể là bất kỳ chuỗi nào trong ba chuỗi

Cộng lại là 0.648, tốt hơn mức 0.6 của một chuỗi duy nhất. Với $$n$$ chuỗi, mỗi chuỗi đúng với xác suất $$p$$, ta cộng mọi trường hợp có hơn một nửa số chuỗi đúng:

$$
P(\text{majority correct}) = \sum_{j > n/2} \binom{n}{j} p^j (1-p)^{n-j} .
$$

Ở đây $$j$$ là số chuỗi đúng, và $$\binom{n}{j}$$ đếm số cách chọn ra $$j$$ chuỗi đúng trong $$n$$ chuỗi; với $$n = 3$$ và $$j = 2$$, nó chính là số 3 ở trên.

Với $$p = 0.6$$, công thức cho 0.683 khi có 5 chuỗi và 0.826 khi có 21: con số tăng dần về 1. Với $$p = 0.4$$ thì ngược lại, nó giảm dần về 0, vì giờ đáp án sai mới là đáp án thường gặp hơn.

Trong thực tế, lỗi thường rải ra trên nhiều đáp án sai khác nhau, và khi đó đáp án đúng chỉ cần là đáp án phổ biến nhất. Với $$p = 0.4$$ và các đáp án sai chia đều cho sáu khả năng (mỗi khả năng 0.1), đáp án xuất hiện nhiều nhất là đáp án đúng với xác suất khoảng 0.60 khi có 5 chuỗi và 0.93 khi có 21.

<figure class="nb-fig">
<svg viewBox="0 0 480 280" width="480" role="img" aria-label="Accuracy của bỏ phiếu đa số theo số chuỗi suy luận được lấy mẫu, với ba phân phối đáp án đồ chơi">
<line class="grid" x1="60" y1="230" x2="450" y2="230"/>
<text class="ts" text-anchor="end" x="52" y="234">0.00</text>
<line class="grid" x1="60" y1="180" x2="450" y2="180"/>
<text class="ts" text-anchor="end" x="52" y="184">0.25</text>
<line class="grid" x1="60" y1="130" x2="450" y2="130"/>
<text class="ts" text-anchor="end" x="52" y="134">0.50</text>
<line class="grid" x1="60" y1="80" x2="450" y2="80"/>
<text class="ts" text-anchor="end" x="52" y="84">0.75</text>
<line class="grid" x1="60" y1="30" x2="450" y2="30"/>
<text class="ts" text-anchor="end" x="52" y="34">1.00</text>
<line class="ax" x1="60" y1="230" x2="450" y2="230"/>
<line class="ax" x1="60" y1="230" x2="60" y2="30"/>
<text class="ts tc" x="60" y="246">1</text>
<text class="ts tc" x="99" y="246">5</text>
<text class="ts tc" x="157.5" y="246">11</text>
<text class="ts tc" x="255" y="246">21</text>
<text class="ts tc" x="352.5" y="246">31</text>
<text class="ts tc" x="450" y="246">41</text>
<text class="ts tc" x="255" y="264">số chuỗi suy luận được lấy mẫu (bỏ phiếu đa số)</text>
<text class="ts" x="8" y="22">accuracy</text>
<path class="c1 thick" d="M60,110 L79.5,100.4 L99,93.5 L118.5,88 L138,83.3 L157.5,79.3 L177,75.8 L196.5,72.6 L216,69.8 L235.5,67.2 L255,64.9 L274.5,62.7 L294,60.8 L313.5,58.9 L333,57.2 L352.5,55.7 L372,54.2 L391.5,52.9 L411,51.6 L430.5,50.4 L450,49.3"/>
<circle class="f1" cx="60" cy="110" r="3"/>
<path class="c3 thick" d="M60,150 L79.5,135.5 L99,110.8 L118.5,96.1 L138,82.5 L157.5,72.2 L177,64.2 L196.5,57.5 L216,52.2 L235.5,47.7 L255,44.5 L274.5,41.5 L294,39.3 L313.5,37.6 L333,36.1 L352.5,34.9 L372,34 L391.5,33.2 L411,32.5 L430.5,32.1 L450,31.6"/>
<circle class="f3" cx="60" cy="150" r="3"/>
<path class="c2 thick" d="M60,150 L79.5,159.6 L99,166.5 L118.5,172 L138,176.7 L157.5,180.7 L177,184.2 L196.5,187.4 L216,190.2 L235.5,192.8 L255,195.1 L274.5,197.3 L294,199.2 L313.5,201.1 L333,202.8 L352.5,204.3 L372,205.8 L391.5,207.1 L411,208.4 L430.5,209.6 L450,210.7"/>
<circle class="f2" cx="60" cy="150" r="3"/>
<line class="c1 thick" x1="250" y1="112" x2="272" y2="112"/>
<text class="ts" x="278" y="116">p = 0.6, một đáp án sai cạnh tranh</text>
<line class="c3 thick" x1="250" y1="130" x2="272" y2="130"/>
<text class="ts" x="278" y="134">p = 0.4, đáp án sai chia 6 ngả</text>
<line class="c2 thick" x1="250" y1="148" x2="272" y2="148"/>
<text class="ts" x="278" y="152">p = 0.4, một đáp án sai cạnh tranh</text>
</svg>
<figcaption>Hình 2. Self-consistency trong một mô hình đồ chơi, nơi mỗi chuỗi được lấy mẫu đúng một cách độc lập với xác suất p. Nếu đáp án đúng phổ biến hơn bất kỳ đáp án sai nào (xanh dương, xanh lá), kết quả bỏ phiếu đa số tăng dần về 1 khi thêm chuỗi, kể cả khi p nhỏ hơn một nửa (xanh lá). Nếu có một đáp án sai dễ xảy ra hơn đáp án đúng (cam), bỏ phiếu chỉ làm mọi thứ tệ hơn. Các đường cong được tính chính xác (xanh dương, cam) hoặc bằng mô phỏng (xanh lá).</figcaption>
</figure>

Self-consistency là ví dụ đơn giản nhất của việc bỏ thêm tính toán lúc inference (khi chạy mô hình) để có đáp án tốt hơn. Không cách chọn nào trong số $$k$$ mẫu có thể thành công nếu không có mẫu nào đúng. Vì vậy tỷ lệ thành công của nó nhiều nhất là **pass@k** ([[Evaluating LLMs]]), xác suất để ít nhất một trong $$k$$ mẫu đúng. Cả $$k$$ mẫu độc lập đều sai với xác suất $$(1-p)^k$$, nên pass@k bằng $$1 - (1-p)^k$$. Với $$p = 0.3$$ và $$k = 10$$, con số này đã là $$1 - 0.7^{10} = 0.97$$. Bỏ phiếu không đạt tới mức đó, vì nó thất bại mỗi khi có mẫu đúng nhưng đáp án đúng không phải là đáp án xuất hiện nhiều nhất.

## Verifier {#verifiers}
Một **verifier** (bộ kiểm chứng) chấm điểm từng mẫu, và **best-of-N** trả về mẫu có điểm cao nhất. Nếu có chương trình kiểm tra được đáp án một cách đáng tin cậy (trình kiểm tra chứng minh, bộ unit test kỹ lưỡng), cách này đạt tới pass@k, tỷ lệ cao nhất có thể. Nếu không, bản thân verifier cũng là một mô hình, được huấn luyện trên các lời giải lấy mẫu với một trong hai loại nhãn.

**Outcome supervision** (giám sát kết quả) gán nhãn cho cả lời giải dựa vào đáp án cuối (Cobbe và cộng sự, 2021). Cách này rẻ, nhưng một đáp án đúng đến từ các bước sai vẫn được tính là đúng. **Process supervision** (giám sát quá trình) gán nhãn cho từng bước, nên mô hình thu được, gọi là **process reward model** (PRM), chỉ ra được lời giải hỏng ở đâu. Nhờ người gán nhãn từng bước thì tốn kém; có thể ước lượng nhãn bằng cách viết tiếp lời giải nhiều lần từ bước đó rồi xem các đoạn viết tiếp có đi đến đáp án đúng không (Wang và cộng sự, 2023).

Giả sử năm mẫu cho 17 × 24 kết thúc bằng 418, 418, 408, 398 và 418, nên bỏ phiếu cho ra 418. Một PRM thì đọc từng bước và cho mỗi bước xác suất để bước đó đúng. Bảng dưới có hai trong năm mẫu, mẫu ra 408 và một mẫu ra 418 (điểm số tự đặt ra cho ví dụ này). Tích của mẫu thứ nhất là $$0.98 \times 0.97 \times 0.96 = 0.91$$:

| Mẫu | Điểm từng bước | Tích |
|---|---|---|
| 17 × 20 = 340, 17 × 4 = 68, 340 + 68 = 408 | 0.98, 0.97, 0.96 | 0.91 |
| 17 × 20 = 340, 17 × 4 = 78, 340 + 78 = 418 | 0.98, 0.15, 0.95 | 0.14 |

Tích này ước lượng xác suất để mọi bước đều đúng, nên best-of-N trả về 408, dù chỉ một mẫu tìm ra nó. Các điểm số này còn có công dụng khác. Chúng có thể làm trọng số khi bỏ phiếu, hoặc cho biết sớm rằng một chuỗi đã hỏng để dừng nó lại. Trong RL, chúng có thể thưởng cho từng bước thay vì chỉ cho đáp án cuối.

Trên 500 bài toán thi đấu với 1,860 mẫu mỗi bài, PRM chọn được đáp án đúng cho 78.2% số bài, mô hình học từ nhãn kết quả được 72.4%, còn bỏ phiếu được 69.6% (Lightman và cộng sự, 2023).

Nhưng một verifier học được thì có lúc sai, và lấy càng nhiều mẫu thì càng dễ gặp một chỗ sai của nó. Giả sử có ba loại mẫu: 30% là đúng, 69% là sai và bị chấm điểm thấp, còn 1% là sai nhưng lại được chấm cao hơn mọi mẫu đúng. Khi đó best-of-N thành công khi không có mẫu nào thuộc loại thứ ba và có ít nhất một mẫu đúng:

- không có mẫu nào thuộc loại thứ ba: xác suất $$0.99^N$$;
- từ các trường hợp này, trừ đi những trường hợp mà mọi mẫu đều thuộc loại thứ hai: xác suất $$0.69^N$$.

Vì vậy tỷ lệ thành công là $$0.99^N - 0.69^N$$. Với $$N = 10$$, đó là $$0.904 - 0.024 = 0.88$$:

| Số mẫu $$N$$ | Không mẫu nào đánh lừa được verifier, $$0.99^N$$ | Tỷ lệ thành công |
|---|---|---|
| 1 | 0.99 | 0.30 |
| 10 | 0.90 | 0.88 |
| 100 | 0.37 | 0.37 |

Những mẫu đầu tiên giúp tìm ra một đáp án đúng. Sau đó, lấy thêm mẫu chủ yếu chỉ cho verifier thêm cơ hội bị đánh lừa. Hình 3 cho thấy hiện tượng này ở mức nhẹ hơn với một reward model thật; [[RLHF and DPO]] bàn thêm về kiểu tối ưu quá mức này.

<figure class="nb-fig">
<img src="/assets/img/notebook/reasoning-verifier-selection.svg" alt="Bốn biểu đồ tỷ lệ thành công, từ 0 đến 1, theo số mẫu k từ 1 đến 10,000 trên trục log: Llama-3 8B và 70B Instruct trên GSM8K và trên MATH. Đường pass@k màu xanh dương tăng tới khoảng 1 ở mọi biểu đồ. Trên MATH với mô hình 8B, nó tăng từ 0.27 lên 0.98, trong khi bỏ phiếu đa số (xanh lá) và bỏ phiếu có trọng số theo reward (đỏ) chững lại quanh 0.41, còn best-of-N với reward model (cam) đạt đỉnh khoảng 0.35 rồi giảm xuống 0.31. Các biểu đồ còn lại có cùng thứ tự nhưng khoảng cách nhỏ hơn." width="680" loading="lazy">
<figcaption>Hình 3. Chọn trong số các mẫu trên hai benchmark toán, GSM8K (toán phổ thông) và MATH (toán thi đấu), với hai kích thước mô hình. Pass@k (xanh dương), tức điểm của một verifier hoàn hảo, tăng dần về 1. Bỏ phiếu đa số (xanh lá) và bỏ phiếu có trọng số theo một reward model đa dụng (đỏ) chững lại ở khoảng 100 mẫu. Luôn chọn mẫu mà mô hình này chấm điểm cao nhất (cam) thì sớm đạt đỉnh rồi giảm.
<span class="nb-credit">Nguồn: Brown và cộng sự (2024), <a href="https://arxiv.org/abs/2407.21787">Large Language Monkeys: Scaling Inference Compute with Repeated Sampling</a>, Hình 7. CC BY 4.0.</span></figcaption>
</figure>

## Reasoning model {#reasoning-models}
Prompt chỉ khơi ra được những kiểu suy luận mà mô hình vốn đã học để bắt chước. **Reasoning model** (o1 của OpenAI năm 2024 và DeepSeek-R1 đầu năm 2025 là những cái tên nổi tiếng đầu tiên) được huấn luyện để suy luận bằng reinforcement learning (RL):

1. Thu thập các bài toán có đáp án **kiểm tra được tự động**: toán có đáp số cuối biết trước, code có unit test, câu đố có bộ kiểm chứng.
2. Cho mô hình sinh một chuỗi suy luận dài và một đáp án cho mỗi bài; lấy mẫu vài lần thử cho mỗi bài.
3. Thưởng 1 nếu đáp án đúng (test chạy qua), ngược lại thưởng 0, đôi khi cộng thêm một phần thưởng cho đúng định dạng.
4. Cập nhật mô hình bằng một phương pháp [[Policy Gradients|policy gradient]] như PPO hoặc GRPO, làm cho các token của những lần thử được thưởng cao dễ xảy ra hơn. GRPO so sánh các lần thử trên cùng một bài: nó lấy phần thưởng của từng lần trừ đi phần thưởng trung bình của cả nhóm, nên những lần thử tốt hơn trung bình trở nên dễ xảy ra hơn, các lần khác thì khó xảy ra hơn. Trong [[RLHF and DPO|RLHF]], một khoản phạt [[KL Divergence|KL]] giữ mô hình ở gần điểm xuất phát; ở đây nó thường được để nhỏ hoặc bỏ hẳn.

Phần thưởng không nói gì về việc suy luận *như thế nào*, chỉ nói kết quả đúng hay sai. Vậy mà trong báo cáo của DeepSeek-R1, độ dài của phần suy luận được sinh ra tăng đều trong quá trình huấn luyện RL, và những hành vi như kiểm tra lại một bước, thử hướng khác hay quay lui đã tự xuất hiện mà không cần ai làm mẫu. So với [[RLHF and DPO|RLHF]], phần thưởng ở đây được tính bằng chương trình chứ không phải học ra, nên không có mô hình chấm điểm nào để đánh lừa. Nhưng chương trình cũng có thể có lỗ hổng, chẳng hạn những phép kiểm tra mà một chương trình sai cũng qua được, và ở các bài viết code, mô hình thường tìm ra chúng ([[Reinforcement Learning for Reasoning]]).

### RL bổ sung gì cho mô hình gốc {#what-rl-adds-to-the-base-model}
RL dạy cho mô hình cách suy luận mới, hay chỉ giúp nó dùng tốt hơn những gì đã có? Pass@k giúp phân biệt: pass@1 cho biết một lần thử thành công với xác suất bao nhiêu, còn pass@k với $$k$$ lớn cho biết có bao nhiêu bài nằm trong tầm với. Yue và cộng sự (2025) so sánh các mô hình huấn luyện bằng RL với chính mô hình gốc (base model) của chúng trên toán, code và suy luận trên hình ảnh. Mô hình qua RL thắng ở $$k = 1$$, nhưng khi $$k$$ tăng, khoảng cách thu hẹp dần, và trên phần lớn các benchmark thì mô hình gốc vượt lên (Hình 4). RL chủ yếu đã *mài sắc* (sharpen) mô hình: những lời giải trước đây thỉnh thoảng mới tìm ra nay xuất hiện thường xuyên, còn một số lời giải hiếm thì mất đi. Ngay cả thói quen tự kiểm tra và quay lui cũng có thể đã có từ trước khi dùng RL: trong hai mô hình gốc 3B được huấn luyện giống nhau trên một trò chơi với các con số, mô hình vốn đã có những thói quen ấy thì tiến bộ hơn hẳn (Gandhi và cộng sự, 2025).

<figure class="nb-fig">
<img src="/assets/img/notebook/reasoning-rl-pass-at-k.svg" alt="Pass@k, từ 0.1 đến 0.7, theo số mẫu k từ 1 đến 256 trên trục log, trên các bài huấn luyện của Omni-MATH. Mô hình gốc Qwen2.5-7B (đen) bắt đầu ở 0.10 và tăng nhanh lên 0.67. Các checkpoint sau 150, 300 và 450 bước GRPO bắt đầu ở 0.26, 0.34 và 0.43 rồi tăng chậm hơn, lên 0.66, 0.65 và 0.64. Đường đen vượt lên trên các đường khác trong khoảng từ 100 đến 200 mẫu." width="380" loading="lazy">
<figcaption>Hình 4. Pass@k trên các bài huấn luyện ở mức olympiad, của một mô hình gốc 7B (đen) và của nó sau 150, 300 và 450 bước GRPO. Càng huấn luyện lâu, đường cong xuất phát càng cao nhưng càng phẳng, và ở 256 mẫu thì mô hình gốc giải được nhiều bài nhất. Trên các bài được giữ riêng để test, 450 bước nâng pass@1 từ 10.2% lên 28.3% và kéo pass@256 từ 69.1% xuống 63.9%.
<span class="nb-credit">Nguồn: Yue và cộng sự (2025), <a href="https://arxiv.org/abs/2504.13837">Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?</a>, Hình 1 (phải). CC BY 4.0.</span></figcaption>
</figure>

Tín hiệu huấn luyện giải thích một phần chuyện này. GRPO học từ sự khác nhau giữa các lần thử trong nhóm, nên một nhóm mà lần thử nào cũng sai thì không dạy được gì. Một nhóm mà lần thử nào cũng đúng cũng vậy. Lấy các nhóm gồm 8 lần thử. Nếu mô hình giải đúng một bài ở một nửa số lần, một nhóm có cả lần đúng lẫn lần sai với xác suất $$1 - 0.5^8 - 0.5^8 = 0.99$$. Nếu nó chỉ giải đúng 1 lần trong 100 lần thử, xác suất này chỉ là $$1 - 0.99^8 - 0.01^8 = 0.08$$. Vậy phần lớn các cập nhật đến từ những bài mà mô hình thỉnh thoảng đã giải được, và các cập nhật này có thể làm giảm xác suất trả lời đúng những bài khác (Nguyen và cộng sự, 2025).

RL cũng có thể mở rộng khả năng của mô hình, và điểm xuất phát dường như quyết định chuyện nào sẽ xảy ra. Khi Liu và cộng sự (2025) huấn luyện một mô hình nhỏ lâu hơn và trên nhiều loại bài hơn, pass@128 thường giảm ở toán, nơi mô hình gốc vốn mạnh, và tăng ở những chỗ nó yếu. Trong một thí nghiệm có kiểm soát, một mô hình đã biết từng hàm xử lý văn bản riêng lẻ, chẳng hạn hàm đảo ngược một từ, và RL dạy nó áp dụng nhiều hàm liên tiếp. Với các tổ hợp ba hàm chưa từng gặp khi huấn luyện, nó đi từ gần 0 lên 30% số câu đúng, trong khi fine-tuning trên lời giải đúng của chính những bài huấn luyện đó chỉ tăng chưa tới một điểm phần trăm (Yuan và cộng sự, 2025). Khi chỉ được huấn luyện trên bài khó, một mô hình giải được một số bài mà mô hình gốc chưa bao giờ giải được, nhưng nó dần quên các bài dễ (Nguyen và cộng sự, 2026).

Khi tự đo điều này, hãy báo cáo pass@k ở nhiều giá trị $$k$$, xem riêng những bài mà mô hình gốc không giải được, và kiểm tra cả chuỗi suy luận: với nhiều mẫu, một đáp án ngắn có thể trúng nhờ may mắn (Wen và cộng sự, 2025).

### Học từ chuỗi suy luận của một mô hình khác {#learning-from-another-models-chains}
Một mô hình nhỏ cũng có thể bắt chước: fine-tune nó trên các chuỗi suy luận của một reasoning model lớn hơn ([[Knowledge Distillation]]). Trong báo cáo của DeepSeek-R1, một mô hình 32 tỷ tham số huấn luyện theo cách này giải được 72.6% đề AIME 2024, một kỳ thi toán khó của Mỹ dành cho học sinh phổ thông. Cùng mô hình gốc ấy, nếu huấn luyện bằng RL, giải được 47.0%. Các chuỗi này mang đến những lời giải mà mô hình gốc sẽ không tự sinh ra, nên pass@k có thể tăng ở mọi $$k$$ (Yue và cộng sự, 2025). Mức tiến bộ không đồng đều: một mô hình 1.5B huấn luyện theo cách này (gọi là "student") vượt GPT-4o lớn hơn nhiều của OpenAI trên MATH-500, gồm 500 bài toán thi đấu (83.9% so với 74.6%), nhưng lại thua ở các câu hỏi khoa học bậc sau đại học (33.8% so với 49.9%), vốn còn cần kiến thức chuyên ngành.

### Khi không có cách kiểm tra tự động {#when-no-checker-exists}
Bài luận hay bản kế hoạch không có đáp án chuẩn, nên phần thưởng lại là lời đánh giá của một mô hình, thường dựa trên một bảng tiêu chí (rubric); [[RLHF and DPO]] giải thích cách làm này và cách nó bị lợi dụng. Ngay cả khi đã biết đáp án, để một LLM thay vì một chương trình so sánh cũng chưa an toàn. Trong một lần huấn luyện, mô hình rốt cuộc chỉ còn viết những câu mở đầu như "Solution" hay "Thought process:", và giám khảo vẫn chấp nhận chúng là khớp với đáp án tham chiếu (Zhao và cộng sự, 2025). Hãy thử một giám khảo như vậy với các câu trả lời rỗng trước khi huấn luyện dựa vào nó.

## Test-time compute: một trục scaling mới {#test-time-compute-as-a-scaling-axis}
[[Pretraining and Scaling Laws|Scaling law]] mô tả loss giảm thế nào khi tăng lượng tính toán lúc huấn luyện. Reasoning model thêm một cách thứ hai để dùng tính toán, sau khi huấn luyện, mỗi lần trả lời một câu hỏi (**test-time compute**): với cùng một mô hình, accuracy trên các bài khó thường tăng khi nó được phép nghĩ lâu hơn, hoặc khi lấy thêm mẫu rồi kiểm chứng, dù mức tăng nhỏ dần. Nhiều sản phẩm dùng reasoning model cho người dùng chỉnh trực tiếp trục này qua một thiết lập mức nỗ lực (effort) hay ngân sách suy nghĩ (thinking budget).

Snell và cộng sự (2024) đã đo điều này trên các bài toán thi đấu (Hình 5), với hai câu hỏi.

**Nên tiêu phần tính toán thêm như thế nào?** Một mô hình có thể sửa một đáp án nhiều lần liên tiếp, hoặc viết nhiều đáp án song song. Chọn giữa hai cách đó cho từng câu hỏi thì được kết quả ngang với best-of-N thông thường mà có khi chỉ cần một phần tư số mẫu. Con số này chưa kể 2,048 mẫu cho mỗi câu hỏi dùng để ước lượng câu đó khó đến đâu.

**Cách này có tốt hơn dùng một mô hình lớn hơn không?** Họ so sánh với một mô hình lớn hơn khoảng 14 lần, ở cùng tổng số phép tính (FLOPs) cho cả pretraining lẫn sử dụng. Mô hình lớn hơn tốn thêm một lần khi pretraining, và tốn thêm cho mỗi token nó viết ra. Nghĩ lâu hơn thì chỉ tốn thêm khi sử dụng. Vì vậy câu trả lời phụ thuộc vào số token mô hình sẽ viết ra khi được sử dụng (token inference), so với số token nó đã được pretrain:

- Khi có ít token inference, việc tính thêm lúc inference thắng ở mọi nhóm câu hỏi trừ nhóm khó nhất.
- Khi lượng inference tăng lên, mô hình lớn hơn thắng trước ở các câu khó, rồi đến các câu trung bình. Chỉ còn các câu dễ là vẫn có lợi khi nghĩ lâu hơn.

<figure class="nb-fig">
<img src="/assets/img/notebook/reasoning-test-time-compute.png" alt="Hai ô hình có tiêu đề Iteratively Revising Answers at Test-time. Bên trái: accuracy trên MATH theo ngân sách sinh từ 1 đến 256 mẫu trên trục log; cách sửa đáp án tối ưu về tính toán (xanh) tăng từ khoảng 19% lên 44% khi dùng best-of-N có trọng số, cao hơn lấy mẫu song song (đỏ) ở khoảng 40%; các đường nét đứt cho bỏ phiếu đa số thấp hơn vài điểm. Bên phải: biểu đồ cột về mức cải thiện accuracy tương đối khi dùng tính toán lúc inference so với một mô hình lớn hơn 14 lần, nhóm theo tỷ lệ giữa số token inference và số token pretraining (nhỏ hơn nhiều so với 1, khoảng 1, lớn hơn nhiều so với 1) và theo câu hỏi dễ, trung bình, khó; các cột dương (+21.6, +27.8, +11.8%) khi tỷ lệ thấp và chuyển sang âm với câu hỏi trung bình và khó khi tỷ lệ cao (-24.3, -37.2%)." width="680" loading="lazy">
<figcaption>Hình 5. Tính toán lúc inference trên benchmark MATH, với một mô hình được huấn luyện để tự sửa đáp án của mình. Trái: accuracy tiếp tục tăng theo số lần sinh, và phân bổ chúng theo từng câu hỏi (xanh; độ khó được xác định dựa vào đáp án đúng) tốt hơn lấy các mẫu song song độc lập (đỏ). Phải: so sánh ở cùng FLOPs với một mô hình lớn hơn khoảng 14 lần. Khi lượng token inference ít so với pretraining (nhóm bên trái), nghĩ lâu hơn thắng ở cả ba mức độ khó trong hình, nhưng không thắng ở nhóm câu khó nhất, gồm một phần năm số câu hỏi (Hình 9 của bài báo); khi inference nhiều hơn, mô hình lớn hơn thắng ở các câu khó hơn.
<span class="nb-credit">Nguồn: Snell và cộng sự (2024), <a href="https://arxiv.org/abs/2408.03314">Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters</a>, Hình 1 (hàng trên). CC BY 4.0.</span></figcaption>
</figure>

Cái giá phải trả là có thật. Các token được viết lần lượt, nên một chuỗi 10,000 token mất thời gian gấp khoảng 100 lần một câu trả lời 100 token ([[Inference Serving]]). Bộ nhớ lưu key và value của các token trước, gọi là [[KV Cache]], cũng tăng theo từng token. Mô hình còn "nghĩ quá nhiều" với câu hỏi dễ, tiêu tốn hàng nghìn token trong khi trả lời thẳng là đủ. Vì vậy mức suy luận nên vừa với độ khó của bài toán. Những mô hình kết hợp kiểu suy luận này với công cụ, chẳng hạn một công cụ tìm kiếm hay một chương trình chạy được, gọi là [[LLM Agents and Tool Use|agent]].

### Điều khiển thời lượng suy nghĩ của mô hình {#controlling-how-long-a-model-thinks}
Reasoning model viết một token đặc biệt khi ngừng suy nghĩ và bắt đầu trả lời. *Budget forcing* điều khiển việc này từ bên ngoài: chèn sớm token ấy để kết thúc phần suy luận, hoặc chặn nó và thêm từ "Wait" ("Khoan đã") để kéo dài phần suy luận. Cách này đưa một mô hình từ 50% lên 57% trên AIME 2024, nhưng mức tăng chững lại sau khoảng sáu lần kéo dài, và kéo dài quá nhiều lần thì mô hình rơi vào vòng lặp (Muennighoff và cộng sự, 2025). Độ dài cũng có thể được huấn luyện: ghi độ dài mục tiêu $$n^\star$$ vào prompt, rồi trừ đi một khoản phạt khi độ dài thực tế $$n$$ lệch khỏi nó, $$r = \mathbb{1}[\text{correct}] - \alpha \lvert n^\star - n \rvert$$ (Aggarwal và Welleck, 2025). Ở đây $$\mathbb{1}[\text{correct}]$$ bằng 1 nếu đáp án đúng và 0 nếu sai, còn $$\alpha$$ là một số nhỏ đặt ra mức giá cho mỗi token thừa hoặc thiếu. Dài hơn không phải lúc nào cũng tốt hơn: trên những bài được thiết kế để kiểm tra điều này, chẳng hạn đếm đồ vật giữa nhiều chi tiết không liên quan, một số mô hình kém chính xác hơn khi suy luận lâu hơn (Gema và cộng sự, 2025).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Mỗi chuỗi lấy mẫu đúng một cách độc lập với xác suất 0.7, và mọi chuỗi sai đều cho cùng một đáp án sai. Bỏ phiếu đa số trên 3 chuỗi cho đáp án đúng với xác suất bao nhiêu? Và khi nào bỏ phiếu lại làm đáp án tệ đi?</summary>

Phiếu bầu đúng khi có ít nhất 2 trong 3 chuỗi đúng:

$$
0.7^3 + 3 \cdot 0.7^2 \cdot 0.3 = 0.343 + 0.441 = 0.784 ,
$$

cao hơn mức 0.7 của một chuỗi duy nhất. Bỏ phiếu làm đáp án tệ đi khi có một đáp án sai dễ xuất hiện hơn đáp án đúng: càng thêm chuỗi, kết quả càng hội tụ về đáp án sai ấy (Hình 2).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn muốn dùng RL để huấn luyện một reasoning model viết câu truy vấn SQL. Phần thưởng có thể là gì, và cần cảnh giác điều gì?</summary>

Chạy từng câu truy vấn sinh ra trên một cơ sở dữ liệu test và cho phần thưởng 1 nếu kết quả khớp với kết quả mong đợi, 0 nếu không: một phép kiểm tra tự động, giống unit test cho code. Hãy cảnh giác với những phép kiểm tra yếu mà mô hình có thể lợi dụng, ví dụ cơ sở dữ liệu test nhỏ đến mức một câu truy vấn sai vẫn tình cờ trả về đúng các dòng (xem [Reasoning model](#reasoning-models)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">RL nâng pass@1 của một mô hình từ 10% lên 28%, nhưng pass@256 lại giảm từ 69% xuống 64%. Chuyện gì đã xảy ra, và bạn sẽ dùng mô hình nào?</summary>

RL chủ yếu đã mài sắc mô hình: những lời giải trước đây thỉnh thoảng mới tìm ra nay xuất hiện thường xuyên, còn một số lời giải hiếm thì mất đi. Nếu chỉ được thử một lần, hãy dùng mô hình đã qua RL. Nếu có hàng trăm mẫu và một cách kiểm tra đáng tin cậy, mô hình gốc giải được nhiều bài hơn; không có cách kiểm tra thì bạn không với tới được pass@256 của nó, vì vẫn cần một thứ gì đó chọn ra mẫu đúng (xem [RL bổ sung gì cho mô hình gốc](#what-rl-adds-to-the-base-model)).

</details>

## Tìm hiểu thêm {#learn-more}
- [Wei et al., Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903): phương pháp, các ví dụ mẫu few-shot, và lợi ích phụ thuộc vào kích thước mô hình ra sao.
- [Lightman et al., Let's Verify Step by Step](https://arxiv.org/abs/2305.20050): verifier huấn luyện bằng nhãn từng bước, so với nhãn theo kết quả và bỏ phiếu.
- [Chen et al., Reasoning Models Don't Always Say What They Think](https://arxiv.org/abs/2505.05410): các thí nghiệm cài gợi ý để đo độ trung thực của chuỗi suy luận.
- Lilian Weng, Lil'Log: các bài [Prompt Engineering](https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/) và [Why We Think](https://lilianweng.github.io/posts/2025-05-01-thinking/), bài thứ hai nói về tính toán lúc inference và suy luận.
- [CS25 Transformers United](https://web.stanford.edu/class/cs25/): các bài giảng khách mời của những nhà nghiên cứu về các công trình LLM gần đây, trong đó có suy luận.
