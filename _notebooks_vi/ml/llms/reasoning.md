---
title: Reasoning and Chain-of-Thought
subtitle: "Suy luận và chuỗi suy nghĩ"
status: leaf
updated: 2026-12-06
order: 11
tags: [llms, reasoning]
aliases: [Chain-of-Thought, Reasoning Models]
---
> **Vì sao quan trọng?** Nếu mô hình phải trả lời một bài toán nhiều bước chỉ bằng một token, nó chỉ có đúng một lượt forward để tính. Cho nó viết ra các bước trung gian trước thì nó có thêm nhiều lượt tính toán và có cả một "tờ nháp". Kỹ thuật prompt chain-of-thought, cùng các mô hình được huấn luyện bằng reinforcement learning (học tăng cường) để suy luận thật dài, là lý do đằng sau những bước tiến lớn trong các bài toán toán học, lập trình và lập kế hoạch.

**Cần biết trước:** [[In-Context Learning]] · [[Decoding and Sampling]] · [[RLHF and DPO]] · [[Policy Gradients]] · [[Tokenization]]<br>**Đọc tiếp:** [[LLM Agents and Tool Use]] · [[Inference Serving]] · [[Evaluating LLMs]]
{: .nb-path}

## Một lượt forward là không đủ {#one-forward-pass-is-not-enough}
Hỏi ai đó $$17 \times 24$$ và đòi trả lời ngay lập tức: nhiều người sẽ đoán ra một số gần đúng nhưng sai. Cho họ viết $$17 \times 20 = 340$$, $$17 \times 4 = 68$$, $$340 + 68 = 408$$ thì họ làm đúng. Tờ nháp không làm họ thông minh hơn; nó cho họ thêm bước tính, và một chỗ để ghi lại kết quả trung gian.

Một mô hình ngôn ngữ cũng gặp đúng giới hạn đó, thậm chí còn gắt hơn. Để sinh ra một token, mô hình chạy một lượt forward qua một số lớp (layer) cố định là $$L$$. Nếu đáp án phải là ngay token tiếp theo, toàn bộ phép tính phải diễn ra bên trong lượt duy nhất đó. Còn nếu mô hình viết ra các bước trung gian trước, thì mỗi token được viết là thêm một lượt forward đầy đủ, và lượt đó có thể [[Attention|attend]] tới mọi thứ đã viết trước nó. **Chain-of-thought** (CoT, "chuỗi suy luận") chính là ý tưởng này áp dụng cho LLM; **reasoning model** (mô hình suy luận) là những LLM được huấn luyện để dùng nó một cách dài hơi.

## Prompt chain-of-thought {#chain-of-thought-prompting}
Wei và cộng sự (2022) chỉ thay đổi các ví dụ mẫu trong một [[Few-Shot|few-shot prompt]]. Thay vì các cặp câu hỏi → đáp án, mỗi ví dụ mẫu trình bày câu hỏi → lời giải từng bước → đáp án:

> Hỏi: Một cửa hàng có 23 quả táo. Cửa hàng dùng 20 quả cho bữa trưa và mua thêm 6 quả. Cửa hàng còn bao nhiêu quả táo?
>
> Đáp: Lúc đầu cửa hàng có 23 quả táo. Dùng hết 20 quả nên còn 23 − 20 = 3. Mua thêm 6 quả nên có 3 + 6 = 9. Đáp án là 9.

Với một câu hỏi mới, mô hình bắt chước định dạng này: nó tự viết lời giải, rồi viết "Đáp án là …", và đáp án cuối cùng được tách ra từ phần cuối. Trên các bài toán đố số học và các tác vụ ký hiệu, cách này cải thiện kết quả rất nhiều, kèm một hiện tượng đáng chú ý: lợi ích chỉ xuất hiện ở những mô hình lớn nhất được thử (cỡ một trăm tỷ tham số). Các mô hình nhỏ hơn viết ra những chuỗi lập luận trôi chảy nhưng phi logic, và đôi khi còn bị kém đi (Hình 1).

<figure class="nb-fig">
<img src="/assets/img/notebook/reasoning-cot-model-scale.png" alt="Lưới gồm chín biểu đồ nhỏ: các hàng là tỷ lệ giải đúng (phần trăm) trên GSM8K, SVAMP và MAWPS; các cột là kích thước mô hình LaMDA (0.4B đến 137B), GPT (0.4B đến 175B) và PaLM (8B đến 540B). Mỗi biểu đồ có một đường đen cho prompt thông thường, một đường xanh có chấm tròn cho prompt chain-of-thought và một đường cam nét đứt cho kết quả có giám sát tốt nhất trước đó. Trên GSM8K, đường xanh và đường đen trùng nhau gần mức 0 ở các mô hình nhỏ; ở kích thước lớn nhất, chain-of-thought đạt khoảng 47% với GPT và 57% với PaLM, so với 16% và 18% của prompt thông thường." width="380" loading="lazy">
<figcaption>Hình 1. Tỷ lệ giải đúng trên ba benchmark toán đố theo kích thước mô hình, với ba họ mô hình. Prompt chain-of-thought (xanh) không giúp gì, thậm chí còn làm hại, ở các mô hình nhỏ, và chỉ vượt lên ở những kích thước lớn nhất; hiệu ứng mạnh nhất trên GSM8K, bộ khó nhất trong ba bộ, nơi PaLM 540B dùng chain-of-thought ngang bằng hệ thống fine-tuning tốt nhất (cam nét đứt).
<span class="nb-credit">Nguồn: Wei và cộng sự (2022), <a href="https://arxiv.org/abs/2201.11903">Chain-of-Thought Prompting Elicits Reasoning in Large Language Models</a>, Hình 4. CC BY 4.0.</span></figcaption>
</figure>

Không lâu sau, Kojima và cộng sự (2022) phát hiện rằng một câu kích hoạt **zero-shot**, tức là thêm "Let's think step by step" ("Hãy nghĩ từng bước một") trước phần trả lời, tạo ra phần lớn hành vi tương tự mà không cần ví dụ mẫu nào. Các mô hình đã qua instruction tuning ngày nay thường tự suy luận từng bước khi bài toán đòi hỏi, không cần ai yêu cầu.

### Một phép nhân: trả lời thẳng và trả lời từng bước {#a-multiplication-directly-and-with-steps}
Hỏi "17 × 24 bằng bao nhiêu?" và buộc mô hình trả lời bằng một token, nó có thể đưa ra một con số nghe hợp lý nhưng trật một chút, chẳng hạn 418: mọi chữ số phải được tính trong một lượt duy nhất. Với một chuỗi suy luận (minh họa, không lấy từ một mô hình cụ thể nào):

> 17 × 24 = 17 × 20 + 17 × 4. 17 × 20 = 340. 17 × 4 = 68. 340 + 68 = 408. Đáp án là 408.

Mỗi bước đều dễ và dựa vào phần chữ đã viết. Bước cuối chỉ cần cộng hai số đang nằm sẵn trong ngữ cảnh.

## Vì sao viết ra từng bước lại giúp ích {#why-writing-steps-helps}
Có ba hiệu ứng cùng tác động.

**Thêm tính toán tuần tự.** Một lượt forward là một mạch có độ sâu cố định: $$L$$ lớp, mỗi lớp làm một lượng việc có giới hạn tại mỗi vị trí. Có những bài toán cần nhiều bước phụ thuộc nhau (nhớ sang hàng khi cộng nhiều chữ số, lần theo một chuỗi con trỏ, theo dõi trạng thái qua một quy trình dài), và một độ sâu cố định chỉ làm được một số bước có hạn. Sinh $$T$$ token trước khi trả lời cho ta $$T \times L$$ lớp tính toán tuần tự, vì phép tính của mỗi token mới có thể dựa trên đầu ra của mọi lượt trước đó. Các công trình lý thuyết về Transformer đã chứng minh điều này một cách chặt chẽ: có đủ token trung gian, Transformer làm được những phép tính mà một lượt duy nhất với độ sâu giới hạn chắc chắn không làm được.

**Kết quả trung gian trở thành ngữ cảnh.** Không có CoT, các kết quả dở dang phải được giữ ngầm trong hidden state bên trong một lượt. Có CoT, chúng được viết ra, và các bước sau có thể lấy lại chúng bằng attention, y như tờ nháp của con người. Lỗi cũng hiện ra rõ ràng và đôi khi sửa được ("khoan, 17 × 4 là 68, không phải 58").

**Các bước hợp với tokenizer.** Số được cắt thành [[Tokenization|token]] một cách thất thường ("408" có thể là một token, "4081" lại là hai), nên làm số học theo từng chữ số trong một lần là rất khó. Viết phép tính ra từng bước sẽ chia nó thành những phép toán nhỏ trên các số ngắn.

Một lưu ý: chuỗi được viết ra không nhất thiết phản ánh trung thực cách mô hình đi đến đáp án. Đôi khi mô hình cho đáp án đúng kèm lời giải sai, hoặc đưa ra một lời giải nghe hợp lý cho một đáp án thực ra bị chi phối bởi điều gì khác trong prompt. Hãy xem chuỗi suy luận là một phép tính có ích, chứ không phải một lời giải thích đáng tin tuyệt đối.

## Self-consistency: lấy mẫu nhiều lần rồi bỏ phiếu {#self-consistency-sample-many-vote}
Một chuỗi duy nhất có thể sai ở bất kỳ bước nào. Vì thường có nhiều cách lập luận đúng cùng dẫn đến một đáp án, và cũng có rất nhiều cách khác nhau để sai, Wang và cộng sự (2022) đề xuất **self-consistency** (tự nhất quán): lấy mẫu vài chuỗi ở [[Temperature|temperature]] $$T > 0$$, tách đáp án cuối của từng chuỗi, rồi trả về đáp án xuất hiện nhiều nhất. Với phép nhân ở trên, năm mẫu có thể kết thúc bằng 408, 408, 398, 408, 418; bỏ phiếu cho ra 408 dù hai chuỗi đã sai.

Một mô hình đồ chơi cho thấy vì sao bỏ phiếu có tác dụng. Giả sử mỗi chuỗi được lấy mẫu đúng một cách độc lập với xác suất $$p$$. Với $$n$$ chuỗi và chỉ một đáp án sai cạnh tranh, kết quả bỏ phiếu đúng khi hơn một nửa số chuỗi đúng, tức là một phần đuôi của phân phối nhị thức:

$$
P(\text{majority correct}) = \sum_{j > n/2} \binom{n}{j} p^j (1-p)^{n-j} .
$$

Với $$p = 0.6$$, công thức cho 0.648 khi có 3 chuỗi, 0.683 khi có 5 và 0.826 khi có 21: con số tăng dần về 1. Với $$p = 0.4$$ và một đáp án sai cạnh tranh thì ngược lại, nó giảm dần về 0. Trong thực tế, lỗi thường rải ra trên nhiều đáp án sai khác nhau, và khi đó đáp án đúng chỉ cần là đáp án phổ biến nhất. Với $$p = 0.4$$ và các đáp án sai chia đều cho sáu khả năng (mỗi khả năng 0.1), bỏ phiếu theo đa số tương đối đúng với xác suất khoảng 0.60 khi có 5 chuỗi và 0.93 khi có 21.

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

Self-consistency là ví dụ đơn giản nhất của việc bỏ thêm tính toán lúc inference (khi chạy mô hình) để có đáp án tốt hơn. Có hai họ hàng gần: **best-of-N với một verifier** (bộ kiểm chứng), trong đó một bộ chấm điểm học được hoặc một công cụ kiểm tra (unit test, trình kiểm tra chứng minh) chọn ra một trong $$N$$ mẫu thay vì bỏ phiếu; và **pass@k**, xác suất để ít nhất một trong $$k$$ mẫu đúng, bằng $$1 - (1-p)^k$$ khi các mẫu độc lập. Đây là mức trần mà bất kỳ cách chọn nào cũng chỉ đạt tới được. Với $$p = 0.3$$, pass@10 là 0.97, cho thấy một verifier hoàn hảo có thể giúp được bao nhiêu.

## Reasoning model: reinforcement learning với phần thưởng kiểm chứng được {#reasoning-models-rl-on-verifiable-rewards}
Prompt chỉ khơi ra được những kiểu suy luận mà mô hình vốn đã học để bắt chước. **Reasoning model** (o1 của OpenAI năm 2024 và DeepSeek-R1 đầu năm 2025 là những cái tên nổi tiếng đầu tiên) được huấn luyện để suy luận bằng reinforcement learning (RL):

1. Thu thập các bài toán có đáp án **kiểm tra được tự động**: toán có đáp số cuối biết trước, code có unit test, câu đố có bộ kiểm chứng.
2. Cho mô hình sinh một chuỗi suy luận dài và một đáp án cho mỗi bài; lấy mẫu vài lần thử cho mỗi bài.
3. Thưởng 1 nếu đáp án đúng (test chạy qua), ngược lại thưởng 0, đôi khi cộng thêm một phần thưởng nhỏ cho đúng định dạng.
4. Cập nhật mô hình bằng một phương pháp [[Policy Gradients|policy gradient]], PPO hoặc GRPO; GRPO dùng chính nhóm các lần thử trên cùng một bài làm baseline. Số hạng [[KL Divergence|KL]] so với mô hình tham chiếu thường được để nhỏ hoặc bỏ hẳn.

Phần thưởng không nói gì về việc suy luận *như thế nào*, chỉ nói kết quả đúng hay sai. Vậy mà trong báo cáo của DeepSeek-R1, độ dài của phần suy luận được sinh ra tăng đều trong quá trình huấn luyện RL, và những hành vi như kiểm tra lại một bước, thử hướng khác hay quay lui đã tự xuất hiện mà không cần ai làm mẫu. So với [[RLHF and DPO|RLHF]], phần thưởng ở đây được tính bằng chương trình chứ không phải học ra, nên khó bị "hack" hơn nhiều (dù mô hình vẫn có thể lợi dụng những bộ test yếu hoặc kẽ hở trong định dạng đáp án).

Chỉ thưởng cho đáp án cuối gọi là **outcome supervision** (giám sát kết quả). **Process supervision** (giám sát quá trình) thì huấn luyện một reward model để chấm từng bước. Cách này cho tín hiệu phản hồi dày hơn và có thể bắt được những đáp án đúng nhưng đến từ lập luận sai, với cái giá là cần nhãn cho từng bước.

## Test-time compute: một trục scaling mới {#test-time-compute-as-a-scaling-axis}
[[Pretraining and Scaling Laws|Scaling law]] mô tả loss giảm thế nào khi tăng lượng tính toán lúc huấn luyện. Reasoning model thêm vào một trục thứ hai: với cùng một mô hình, accuracy trên các bài khó vẫn tiếp tục tăng khi nó được phép nghĩ lâu hơn, hoặc khi lấy thêm mẫu rồi kiểm chứng. Nhiều sản phẩm dùng reasoning model cho người dùng chỉnh trực tiếp trục này qua một thiết lập mức nỗ lực (effort) hay ngân sách suy nghĩ (thinking budget).

Snell và cộng sự (2024) đã đo sự đánh đổi này trên các bài toán thi đấu (Hình 3). Phân bổ ngân sách sinh văn bản một cách khôn ngoan, tức là với từng câu hỏi chọn giữa sửa đáp án tuần tự và lấy mẫu song song, cho kết quả ngang với best-of-N thông thường mà chỉ tốn khoảng một phần tư lượng tính toán. So với một mô hình lớn hơn khoảng 14 lần với cùng tổng FLOPs, việc tính thêm lúc inference thắng khi mô hình chỉ phục vụ ít token inference so với số token pretraining của nó; khi lượng inference tăng lên, mô hình lớn hơn thắng trước ở các câu khó, rồi đến các câu trung bình, và chỉ còn các câu dễ là vẫn có lợi khi nghĩ lâu hơn.

<figure class="nb-fig">
<img src="/assets/img/notebook/reasoning-test-time-compute.png" alt="Hai ô hình có tiêu đề Iteratively Revising Answers at Test-time. Bên trái: accuracy trên MATH theo ngân sách sinh từ 1 đến 256 mẫu trên trục log; cách sửa đáp án tối ưu về tính toán (xanh) tăng từ khoảng 19% lên 44% khi dùng best-of-N có trọng số, cao hơn lấy mẫu song song (đỏ) ở khoảng 40%; các đường nét đứt cho bỏ phiếu đa số thấp hơn vài điểm. Bên phải: biểu đồ cột về mức cải thiện accuracy tương đối khi dùng tính toán lúc inference so với một mô hình lớn hơn 14 lần, nhóm theo tỷ lệ giữa số token inference và số token pretraining (nhỏ hơn nhiều so với 1, khoảng 1, lớn hơn nhiều so với 1) và theo câu hỏi dễ, trung bình, khó; các cột dương (+21.6, +27.8, +11.8%) khi tỷ lệ thấp và chuyển sang âm với câu hỏi trung bình và khó khi tỷ lệ cao (-24.3, -37.2%)." width="680" loading="lazy">
<figcaption>Hình 3. Tính toán lúc inference trên benchmark MATH, với một mô hình được huấn luyện để tự sửa đáp án của mình. Trái: accuracy tiếp tục tăng theo số lần sinh, và phân bổ chúng theo từng câu hỏi (xanh) tốt hơn lấy các mẫu song song độc lập (đỏ). Phải: so sánh ở cùng FLOPs với một mô hình lớn hơn khoảng 14 lần. Khi lượng token inference ít so với pretraining (nhóm bên trái), nghĩ lâu hơn thắng ở mọi độ khó; khi inference nhiều hơn, mô hình lớn hơn thắng ở các câu khó hơn.
<span class="nb-credit">Nguồn: Snell và cộng sự (2024), <a href="https://arxiv.org/abs/2408.03314">Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters</a>, Hình 1 (hàng trên). CC BY 4.0.</span></figcaption>
</figure>

Cái giá phải trả là có thật. Một chuỗi suy luận dài 10,000 token tốn công decode ngang một bài luận dài, mà decode lại là giai đoạn chậm, bị giới hạn bởi bộ nhớ trong inference ([[Inference Serving]], [[KV Cache]]): độ trễ (latency) tăng tuyến tính theo độ dài chuỗi, và KV cache cũng phình ra theo. Mô hình còn "nghĩ quá nhiều" với câu hỏi dễ, tiêu tốn hàng nghìn token trong khi trả lời thẳng là đủ. Điều chỉnh mức suy luận cho vừa với độ khó của bài toán đang là một vấn đề kỹ thuật được quan tâm nhiều, và suy luận kết hợp với công cụ chính là cốt lõi của [[LLM Agents and Tool Use|agent]].

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Mỗi chuỗi lấy mẫu đúng một cách độc lập với xác suất 0.7, và mọi chuỗi sai đều cho cùng một đáp án sai. Bỏ phiếu đa số trên 3 chuỗi đúng với xác suất bao nhiêu?</summary>

Phiếu bầu đúng khi có ít nhất 2 trong 3 chuỗi đúng:

$$
0.7^3 + 3 \cdot 0.7^2 \cdot 0.3 = 0.343 + 0.441 = 0.784 ,
$$

cao hơn mức 0.7 của một chuỗi duy nhất.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao một mô hình giải được bài toán nhiều bước khi viết ra từng bước, nhưng lại thất bại nếu phải trả lời ngay ở token kế tiếp?</summary>

Một lượt forward là phép tính có độ sâu cố định gồm $$L$$ lớp, nên chỉ làm được một số hữu hạn bước phụ thuộc nhau. Mỗi token được viết ra là thêm một lượt đầy đủ có thể attend tới mọi thứ đã viết trước đó, nên $$T$$ token suy luận cho khoảng $$T \times L$$ lớp tính toán tuần tự, và các kết quả trung gian nằm sẵn trong ngữ cảnh thay vì phải giữ trong trạng thái ẩn (xem [Vì sao viết ra từng bước lại giúp ích](#why-writing-steps-helps)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Chain-of-thought của một mô hình trông gọn gàng và hợp lý, nên bạn coi nó là lời giải thích cho cách mô hình đi đến đáp án. Cách nhìn này sai ở đâu?</summary>

Chuỗi được viết ra không nhất thiết phản ánh trung thực phép tính đã tạo ra đáp án. Mô hình đôi khi đi đến đáp án đúng bằng lập luận sai, hoặc viết một lời biện minh nghe hợp lý cho một đáp án thực ra bị chi phối bởi thứ khác trong prompt. Hãy coi chuỗi là một phép tính hữu ích, không phải một lời giải thích được bảo đảm.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn muốn dùng RL để huấn luyện một reasoning model viết câu truy vấn SQL. Phần thưởng có thể là gì, và cần cảnh giác điều gì?</summary>

Chạy từng câu truy vấn sinh ra trên một cơ sở dữ liệu test và cho phần thưởng 1 nếu kết quả khớp với kết quả mong đợi, 0 nếu không: một phép kiểm tra tự động, giống unit test cho code. Hãy cảnh giác với những phép kiểm tra yếu mà mô hình có thể lợi dụng, ví dụ cơ sở dữ liệu test nhỏ đến mức một câu truy vấn sai vẫn tình cờ trả về đúng các dòng (xem [Reasoning model: reinforcement learning với phần thưởng kiểm chứng được](#reasoning-models-rl-on-verifiable-rewards)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Khi nào lấy mẫu thêm nhiều chuỗi rồi bỏ phiếu đa số lại làm đáp án tệ đi?</summary>

Khi có một đáp án sai cụ thể dễ xuất hiện hơn đáp án đúng. Lúc đó, càng thêm chuỗi thì phiếu bầu càng hội tụ về đáp án sai ấy. Bỏ phiếu có ích mỗi khi đáp án đúng phổ biến hơn bất kỳ đáp án sai riêng lẻ nào, kể cả khi nó đúng chưa tới một nửa số lần (Hình 2).

</details>

## Tìm hiểu thêm {#learn-more}
- [Wei et al., Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903): phương pháp, các ví dụ mẫu few-shot, và lợi ích phụ thuộc vào kích thước mô hình ra sao.
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/): các bài viết về prompt engineering và về tính toán lúc inference và suy luận.
- [CS25 Transformers United](https://web.stanford.edu/class/cs25/): các bài giảng khách mời của những nhà nghiên cứu về các công trình LLM gần đây, trong đó có suy luận.
