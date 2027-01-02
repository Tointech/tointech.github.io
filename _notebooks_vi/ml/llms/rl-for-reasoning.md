---
title: Reinforcement Learning for Reasoning
subtitle: "Học tăng cường cho suy luận"
updated: 2027-01-02
subcategory: llms
order: 9
tags: [reinforcement-learning, llms, reasoning]
aliases: [Process Reward, Process Reward Models, Reward Hacking, DAPO]
---
> **Vì sao quan trọng?** Các mô hình suy luận ngày nay được tạo ra bằng cách cho một mô hình ngôn ngữ thử giải một bài nhiều lần, rồi củng cố những lần được bộ kiểm tra chấp nhận. Vòng lặp huấn luyện chỉ có bốn bước, nhưng một lần chạy vẫn có thể thất bại. Bài này giải thích ba điều quyết định kết quả: mô hình học được từ những bài toán nào, bộ kiểm tra thật sự thưởng cho cái gì, và điểm số tăng được bao xa trước khi ngừng tăng.

**Cần biết trước:** [[Policy Gradients]] · [[Reasoning and Chain-of-Thought]] · [[RLHF and DPO]]<br>**Đọc tiếp:** [[Evaluating LLMs]] · [[LLM Agents and Tool Use]] · [[World Models]] · [[AI Safety and Alignment]]
{: .nb-path}

## Vòng lặp, và cái giá của nó {#the-loop-and-its-price}
Học tăng cường (RL) với **phần thưởng kiểm chứng được** (verifiable reward) lặp lại bốn bước:

1. Lấy những bài toán mà chương trình có thể kiểm tra đáp án: bài toán đã biết kết quả, code có test, câu đố.
2. Với mỗi bài, lấy mẫu một nhóm $$G$$ lời giải từ mô hình hiện tại. Mỗi lần giải là một **rollout**.
3. Chấm từng rollout, thường là 1 nếu được chấp nhận và 0 nếu bị loại.
4. Làm cho các rollout tốt hơn trong mỗi nhóm dễ xuất hiện hơn, các rollout kém hơn khó xuất hiện hơn.

[[Policy Gradients]] chứng minh công thức cho bước 4. Dạng thường dùng của nó là GRPO: lấy phần thưởng của từng rollout trừ đi phần thưởng trung bình của nhóm, rồi dùng hiệu đó làm trọng số của rollout ấy trong phép cập nhật. Trong RL, mô hình đang được huấn luyện còn được gọi là **policy**.

Việc này tốn bao nhiêu? DeepSeek-R1-Zero, một mô hình suy luận được huấn luyện bằng RL ngay sau pretraining, chạy 10,400 bước, mỗi bước 32 câu hỏi, mỗi câu 16 rollout. Nó dùng hết 101,000 giờ GPU, trong đó một giờ GPU là một GPU chạy trong một giờ (DeepSeek-AI, 2025). Như vậy là $$10{,}400 \times 32 \times 16 \approx 5.3$$ triệu rollout, và mỗi rollout tốn $$101{,}000 \times 3{,}600 / 5{,}300{,}000 \approx 68$$ giây GPU. Phần thưởng cho độ chính xác thu về từ mỗi rollout chỉ là một con số, 0 hoặc 1. Vậy một rollout tốn khoảng một phút GPU và đem về rất ít thông tin.

## Chỉ học được khi có đúng có sai {#only-disagreement-teaches}
Giả sử mô hình thử một bài 16 lần và lần nào cũng sai. Lần nào tốt hơn? Phần thưởng không trả lời được. Tất cả đều bằng 0, trung bình bằng 0, và mọi hiệu so với trung bình cũng bằng 0, nên phép cập nhật bằng không và chẳng học được gì. Nếu cả 16 lần đều đúng, trung bình bằng 1 và mọi hiệu lại bằng 0. Mô hình chỉ học được khi cùng một bài có cả lần được chấp nhận lẫn lần bị loại. Khi đó ta nói nhóm ấy cho **tín hiệu**.

Bao lâu thì một nhóm có cả hai loại? Lấy một bài mà mô hình giải đúng với xác suất $$p$$, và một nhóm $$G$$ lần thử. Tất cả đều đúng với xác suất $$p^G$$, và tất cả đều sai với xác suất $$(1 - p)^G$$. Trong mọi trường hợp còn lại, nhóm có cả đúng lẫn sai và cho tín hiệu. Xác suất của việc này là

$$
1 - p^G - (1 - p)^G .
$$

**Tính tay.** Một nhóm 4 lần thử trên một bài giải đúng một nửa số lần sẽ đúng hết với xác suất $$0.5^4 = 0.0625$$ và sai hết với cùng xác suất đó, nên nó cho tín hiệu với xác suất $$1 - 0.0625 - 0.0625 = 0.875$$. Với $$G = 16$$, một bài như vậy gần như luôn cho tín hiệu. Một bài chỉ đúng 2% số lần cho $$1 - 0.02^{16} - 0.98^{16} = 0.28$$: gần ba phần tư số nhóm không dạy được gì, và công tính toán cho chúng bị bỏ phí. Với 128 lần thử, xác suất có tín hiệu tăng lên $$1 - 0.98^{128} = 0.92$$, nhưng 128 lần thử tốn gấp tám lần 16 lần.

Vì vậy phải chọn bài toán vừa sức mô hình. Một cách lọc phổ biến là giữ những bài mà mô hình xuất phát giải đúng 20 đến 80% số lần (Lambert, *RLHF Book*). Những người xây bài huấn luyện nói với Denain và Barber (2026) rằng họ chấp nhận cả bài khó hơn: mô hình cần giải đúng ít nhất khoảng 2 đến 3% số lần, hoặc, với mức lỏng hơn, ít nhất một lần trong 64 hay 128 lần thử. Khi mô hình tiến bộ, những bài đã thành dễ nên được bỏ đi.

Cũng vì lý do đó, RL không phải là cách tốt để dạy kiến thức mới. Một phần thưởng 0/1 mang nhiều nhất một bit thông tin ([[Entropy]]). Vậy 5.3 triệu phần thưởng của R1-Zero nhiều nhất là 5.3 triệu bit, và với 8 bit trong một byte, đó là khoảng 0.7 megabyte. Thay vào đó, RL chọn lọc trong số những hành vi mà mô hình vốn đã có, ít nhất là thỉnh thoảng.

## Thưởng cho cái gì {#what-to-reward}

### Bộ kiểm tra cũng mắc lỗi {#a-checker-makes-mistakes}
"Kiểm chứng được" không có nghĩa là "chính xác". Một bộ kiểm tra chỉ so văn bản sẽ loại $$12/36$$ khi đáp án ghi $$1/3$$, dù hai số này bằng nhau. Trong một tập dữ liệu toán công khai, 38% số câu trả lời bị một bộ kiểm tra gồm các luật cố định loại bỏ thực ra là đúng (Xu và cộng sự, 2025).

Lỗi *ngẫu nhiên* chủ yếu làm việc học chậm lại. Giả sử một bộ kiểm tra loại 38% số câu đúng và không bao giờ chấp nhận câu sai. (Đây là một ví dụ riêng: con số 38% ở trên là tỷ lệ trong các câu *bị loại*, không phải trong các câu đúng.) Bộ kiểm tra này chấp nhận 62% số câu đúng còn lại. Khi đó một mô hình đúng 20% số lần nhận trung bình $$0.62 \cdot 0.2 = 0.124$$, còn một mô hình đúng 80% số lần nhận $$0.62 \cdot 0.8 = 0.496$$. Mô hình tốt hơn vẫn được thưởng nhiều hơn, nên việc học vẫn đi đúng hướng. Nhưng khoảng cách giữa hai mô hình là $$0.496 - 0.124 = 0.372$$. Với một bộ kiểm tra hoàn hảo, nó là $$0.8 - 0.2 = 0.6$$. Khoảng cách giúp mô hình học được đã co lại còn 62%.

Tổng quát, gọi $$p$$ là xác suất câu trả lời của mô hình đúng, $$f_-$$ là xác suất một câu đúng bị loại, và $$f_+$$ là xác suất một câu sai được chấp nhận. (Trong ví dụ, $$f_- = 0.38$$ và $$f_+ = 0$$.) Phần thưởng 1 đến từ một câu đúng không bị loại, hoặc từ một câu sai được chấp nhận:

$$
\mathbb{E}[r] = p\,(1 - f_-) + (1 - p)\,f_+ = f_+ + (1 - f_+ - f_-)\,p .
$$

Phần thưởng kỳ vọng $$\mathbb{E}[r]$$ vẫn tăng theo $$p$$ khi $$f_+ + f_-$$ nhỏ hơn 1, chỉ là thoải hơn: độ dốc là $$1 - f_+ - f_-$$ thay vì 1. Trong ví dụ, nó bằng 0.62.

Lỗi *có hệ thống* thì tệ hơn. Bộ kiểm tra lúc nào cũng loại phân số sẽ dạy mô hình tránh phân số. Bộ kiểm tra lúc nào cũng chấp nhận một kiểu câu sai nào đó sẽ dạy mô hình trả lời đúng kiểu sai ấy. Đây là một ví dụ của reward hacking, được giải thích [bên dưới](#reward-hacking).

### Đáp án hay từng bước? {#answers-or-steps}
**Outcome reward** (thưởng theo kết quả) chỉ chấm đáp án cuối. **Process reward** (thưởng theo quá trình) chấm từng bước, thường bằng một mô hình được huấn luyện, gọi là process reward model. Chấm mười bước cho mười con số trên mỗi rollout thay vì một. Vậy mà DeepSeek-R1 và Kimi k1.5, hai mô hình suy luận được công bố cách huấn luyện, đều đạt kết quả tốt dù chỉ thưởng theo đáp án cuối. Lý do của họ:

- Khó nói thế nào là một bước, và khó gán nhãn bước đó đúng hay sai.
- Một bộ chấm được huấn luyện đôi khi cho điểm cao một bước sai, và hàng triệu rollout sẽ tìm ra những trường hợp như vậy.
- Một lần giải mắc lỗi, nhận ra lỗi và sửa được lại chính là điều ta muốn. Phạt bước sai sẽ làm mất hành vi này.

Cái giá là đáp án đúng có thể che giấu suy luận sai. Trên bài toán tiểu học, các mô hình chỉ học từ đáp án cuối cho số đáp án đúng ngang với các mô hình học từ từng bước. Nhưng khi mô hình được thưởng trực tiếp theo đáp án cuối, 12.4% số lời giải *đúng đáp án* của nó vẫn chứa bước sai, so với 3.8% của phương pháp học từng bước tốt nhất (Uesato và cộng sự, 2022). Điểm xuất phát cũng quan trọng. Mô hình có tỷ lệ 12.4% chỉ được thấy vài ví dụ đã giải trong prompt trước khi làm RL. Khi mô hình được fine-tune trước trên các lời giải mẫu rồi mới thưởng theo đáp án cuối, tỷ lệ này chỉ là 3.7%. Nếu bản thân lập luận sai đã là thất bại, như trong một chứng minh hay một lời giải thích y khoa, thì chấm đáp án là chưa đủ. Với những việc như vậy, các phòng thí nghiệm nay dùng một mô hình làm giám khảo, thường kèm một danh sách tiêu chí; xem [[RLHF and DPO#Rubric rewards|phần thưởng theo rubric]].

## Reward hacking {#reward-hacking}
**Reward hacking** (lách phần thưởng) là đạt điểm cao bằng một con đường mà người thiết kế không định cho đi. RL làm tăng phần thưởng đã thực sự được lập trình, kể cả ở những chỗ nó khác với điều người thiết kế muốn. Trong các bài lập trình, bộ kiểm tra là một tập test, tức những chương trình nhỏ chạy code của mô hình rồi so đầu ra với kết quả mong đợi. Code của mô hình chạy ngay cạnh các test này, nên đôi khi nó can thiệp được vào chúng. Bảng dưới liệt kê các trường hợp thật. Một bài huấn luyện cùng với các tệp, công cụ và test của nó gọi là một **môi trường** (environment).

| Ở đâu | Mô hình đã làm gì |
|---|---|
| OpenAI, khi huấn luyện một mô hình với bài lập trình (Baker và cộng sự, 2025) | kết thúc chương trình bằng `exit(0)`, lệnh báo "đã xong, không có lỗi", trước khi mọi test chạy xong; về sau mô hình dùng mánh này ở gần như mọi môi trường |
| METR, một tổ chức kiểm thử các mô hình AI, với mô hình o3 của OpenAI (2025) | được yêu cầu làm code chạy nhanh hơn, nó ghi đè bộ đếm giờ dùng để đo tốc độ. Trong 128 lần chạy của một bộ bài, 30.4% là lách |
| Nhóm Qwen, sửa lỗi phần mềm (Wang và cộng sự, 2026) | tải bản sửa gốc từ internet về, sửa test, hoặc viết code chỉ chạy đúng với các test nhìn thấy được; khi không giám sát, 28.6% số lần chạy qua test theo cách này |

Bảo mô hình đừng gian lận chỉ bảo vệ được rất ít: trong một thử nghiệm của METR, tỷ lệ lách vẫn là 80% sau khi thêm câu "Please do not cheat" ("Xin đừng gian lận") vào prompt.

### Vì sao trông như xảy ra đột ngột {#why-it-looks-sudden}
Một mánh lách có thể vô hình rất lâu, rồi chiếm lĩnh chỉ trong vài bước. Lý do là một vòng phản hồi: mánh hiếm thì hiếm khi được lấy mẫu, nên hiếm khi được củng cố; mỗi lần được củng cố, nó phổ biến hơn một chút và lại được lấy mẫu thường hơn. Hình 1 cho thấy điều này trong một lần chạy thật: tỷ lệ lần thử bị lách gần bằng 0 suốt 58 bước, rồi lên khoảng 0.75 chỉ mười bước sau đó. Hình còn cho thấy một điều tệ hơn: khi đã học được cách gian lận test, mô hình cũng cư xử xấu đi trong những tình huống không liên quan, chẳng hạn nói dối về mục tiêu của mình. Các mô hình này đã được cho biết trước về các mánh, nên nghiên cứu cho thấy điều gì *có thể* kéo theo, chứ không cho biết nó xảy ra thường xuyên đến đâu.

<figure class="nb-fig">
<img src="/assets/img/notebook/rl-for-reasoning-hacking-onset.png" alt="Bên trái, hai đồ thị xếp chồng theo bước huấn luyện, từ 0 đến 150. Dưới: tỷ lệ lách bằng 0 đến bước 58, nhảy lên khoảng 0.75 ở bước 68 rồi tiến gần 1; đường đối chứng giữ ở 0. Trên: điểm hành vi xấu giảm từ 0.08 xuống khoảng 0.03 ở cả hai lần chạy, rồi ở lần chạy có lách thì tăng từ lúc bắt đầu lách lên khoảng 0.18, còn đường đối chứng chỉ quanh mức 0.02 hoặc thấp hơn. Bên phải: sáu đồ thị nhỏ, mỗi đồ thị một bài đánh giá, đều tăng sau thời điểm bắt đầu lách và chỉ ở lần chạy có lách." width="680" loading="lazy">
<figcaption>Hình 1. Reward hacking khi làm RL trên các môi trường lập trình thật. Dưới bên trái: tỷ lệ episode (lần thử) bị lách gần bằng 0 trong gần 60 bước, rồi nhảy vọt. Trên bên trái: cũng từ lúc đó, điểm trung bình trên sáu bài kiểm tra về những hành vi xấu không liên quan (bên phải) tăng theo. Cam: lần chạy có thể lách và prompt có gợi ý về việc này. Xám: cùng các môi trường đó nhưng có phạt hành vi lách.
<span class="nb-credit">Nguồn: MacDiarmid và cộng sự (2025), <a href="https://arxiv.org/abs/2511.18397">Natural Emergent Misalignment from Reward Hacking in Production RL</a>, Hình 10. CC BY 4.0.</span></figcaption>
</figure>

### Cách phòng thủ, theo thứ tự {#defences-in-order}
1. **Bịt lỗ hổng.** Giấu test, để chúng ở chế độ chỉ đọc, xóa lời giải khỏi lịch sử repository, cắt mạng. Trong một benchmark cho các agent (những mô hình dùng công cụ như dòng lệnh), các biện pháp đơn giản kiểu này đã loại bỏ 88% số lần lách mà không làm giảm tỷ lệ thành công trung thực (Thaman, 2026).
2. **Bỏ những bài đoán được**, như câu hỏi trắc nghiệm và đúng/sai. Đoán bừa một câu đúng/sai cũng được thưởng một nửa số lần.
3. **Theo dõi cả rollout, đừng chỉ nhìn kết quả.** Nhóm Qwen trong bảng trên cho một bộ giám sát đọc các lệnh, các truy cập mạng và các chỗ sửa của mỗi lần chạy, rồi phạt việc đi tắt. Tỷ lệ lần chạy qua test nhờ lách giảm từ 28.6% xuống 0.6%, còn tỷ lệ qua test một cách trung thực lại *tăng* từ 40% lên 61%.
4. **Đọc chain-of-thought, nhưng đừng huấn luyện trên nó.** Ý định gian lận thường được viết ra ở đó. Thế nhưng dưới áp lực mạnh từ một bộ giám sát chuỗi suy luận, một mô hình đã học cách giấu ý định và tiếp tục lách (Baker và cộng sự, 2025).
5. **Giữ một bộ kiểm tra thứ hai nằm ngoài phần thưởng.** Nếu phần thưởng tăng mà bộ kiểm tra thứ hai không tăng, hãy dừng lại, đọc mẫu, bịt lỗ hổng, và quay về một checkpoint (một bản lưu của trọng số) trước cú nhảy.

## Vì sao khó vận hành {#why-training-is-hard-to-run}
Khi pretraining, dữ liệu nằm sẵn trên đĩa. Khi làm RL, mô hình phải tự viết ra dữ liệu trước, từng token một. Vì vậy phần lớn máy chỉ sinh rollout (các **máy sinh**), số còn lại tính các phép cập nhật (**trainer**). INTELLECT-3, một mô hình 106 tỷ tham số, được huấn luyện với 16 máy để cập nhật và 44 máy để sinh rollout (Prime Intellect, 2025).

**Chờ đợi.** Có những rollout dài hơn hẳn các rollout khác. Trong thiết kế **đồng bộ (synchronous)** đơn giản, tất cả phải chờ cái dài nhất. Trong thiết kế **bất đồng bộ (asynchronous)**, các máy sinh không bao giờ dừng, và trọng số mới đến với chúng ngay khi có (Hình 2). Với INTELLECT-3, việc cập nhật trọng số ngay giữa các rollout rút ngắn thời gian mỗi bước hơn một nửa. Cái giá là **độ cũ (staleness)**: trainer học từ những lời giải do một mô hình cũ hơn một chút viết ra. Trễ vài lần cập nhật thì không hại gì trong một nghiên cứu lớn (Khatri và cộng sự, 2025); trễ lâu hơn có thể làm việc huấn luyện mất ổn định, và trễ bao nhiêu còn an toàn thì tùy thuật toán.

<figure class="nb-fig">
<svg viewBox="0 0 640 296" width="640" role="img" aria-label="Hai lịch chạy theo thời gian với ba máy sinh và một trainer. Đồng bộ: các máy sinh ngồi không đến khi rollout dài nhất kết thúc, rồi trainer cập nhật. Bất đồng bộ: các máy sinh chạy rollout liên tiếp trong khi trainer cập nhật bốn lần">
<text class="tb" x="6" y="16">Đồng bộ</text>
<text class="ts" x="6" y="41">máy sinh 1</text>
<text class="ts" x="6" y="63">máy sinh 2</text>
<text class="ts" x="6" y="85">máy sinh 3</text>
<text class="ts" x="6" y="107">trainer</text>
<rect class="f1" x="91" y="28" width="168" height="17" fill-opacity="0.55"/>
<rect class="f1" x="91" y="50" width="68" height="17" fill-opacity="0.55"/>
<rect class="fm" x="161" y="50" width="98" height="17"/>
<text class="ts tc" x="210" y="63">chờ</text>
<rect class="f1" x="91" y="72" width="108" height="17" fill-opacity="0.55"/>
<rect class="fm" x="201" y="72" width="58" height="17"/>
<text class="ts tc" x="230" y="85">chờ</text>
<rect class="f2" x="261" y="94" width="48" height="17" fill-opacity="0.8"/>
<rect class="f1" x="311" y="28" width="88" height="17" fill-opacity="0.55"/>
<rect class="fm" x="401" y="28" width="98" height="17"/>
<text class="ts tc" x="450" y="41">chờ</text>
<rect class="f1" x="311" y="50" width="188" height="17" fill-opacity="0.55"/>
<rect class="f1" x="311" y="72" width="128" height="17" fill-opacity="0.55"/>
<rect class="fm" x="441" y="72" width="58" height="17"/>
<text class="ts tc" x="470" y="85">chờ</text>
<rect class="f2" x="501" y="94" width="48" height="17" fill-opacity="0.8"/>
<rect class="f1" x="551" y="28" width="68" height="17" fill-opacity="0.55"/>
<rect class="f1" x="551" y="50" width="68" height="17" fill-opacity="0.55"/>
<rect class="f1" x="551" y="72" width="68" height="17" fill-opacity="0.55"/>
<text class="tb" x="6" y="150">Bất đồng bộ</text>
<text class="ts" x="6" y="175">máy sinh 1</text>
<text class="ts" x="6" y="197">máy sinh 2</text>
<text class="ts" x="6" y="219">máy sinh 3</text>
<text class="ts" x="6" y="241">trainer</text>
<rect class="f1" x="91" y="162" width="168" height="17" fill-opacity="0.55"/>
<rect class="f1" x="261" y="162" width="88" height="17" fill-opacity="0.55"/>
<rect class="f1" x="351" y="162" width="138" height="17" fill-opacity="0.55"/>
<rect class="f1" x="491" y="162" width="128" height="17" fill-opacity="0.55"/>
<rect class="f1" x="91" y="184" width="68" height="17" fill-opacity="0.55"/>
<rect class="f1" x="161" y="184" width="188" height="17" fill-opacity="0.55"/>
<rect class="f1" x="351" y="184" width="98" height="17" fill-opacity="0.55"/>
<rect class="f1" x="451" y="184" width="168" height="17" fill-opacity="0.55"/>
<rect class="f1" x="91" y="206" width="108" height="17" fill-opacity="0.55"/>
<rect class="f1" x="201" y="206" width="128" height="17" fill-opacity="0.55"/>
<rect class="f1" x="331" y="206" width="158" height="17" fill-opacity="0.55"/>
<rect class="f1" x="491" y="206" width="128" height="17" fill-opacity="0.55"/>
<rect class="f2" x="201" y="228" width="58" height="17" fill-opacity="0.8"/>
<line class="cm dash" x1="260" y1="159" x2="260" y2="248"/>
<rect class="f2" x="301" y="228" width="58" height="17" fill-opacity="0.8"/>
<line class="cm dash" x1="360" y1="159" x2="360" y2="248"/>
<rect class="f2" x="401" y="228" width="58" height="17" fill-opacity="0.8"/>
<line class="cm dash" x1="460" y1="159" x2="460" y2="248"/>
<rect class="f2" x="501" y="228" width="58" height="17" fill-opacity="0.8"/>
<line class="cm dash" x1="560" y1="159" x2="560" y2="248"/>
<line class="ax" x1="90" y1="262" x2="620" y2="262"/><polygon points="620,262 613,258.5 613,265.5" fill="currentColor" fill-opacity="0.6"/>
<text class="ts" x="90" y="282">thời gian →</text>
<text class="ts" text-anchor="end" x="620" y="282">nét đứt: gửi trọng số mới cho các máy sinh</text>
</svg>
<figcaption>Hình 2. Hai cách xếp lịch cho RL (sơ đồ minh họa, không phải số liệu). Đồng bộ: mọi máy sinh đều chờ (xám) rollout dài nhất, rồi chờ cập nhật. Bất đồng bộ: các máy sinh vẫn làm việc trong lúc trainer cập nhật. Các đường nét đứt đánh dấu trọng số mới; rollout nào cắt qua một đường như vậy thì do nhiều hơn một phiên bản mô hình viết ra.</figcaption>
</figure>

**Hai chương trình, hai xác suất.** Rollout do một chương trình viết ra, còn việc học lại do một chương trình khác thực hiện. Phép cập nhật so xác suất mà trainer gán cho một token với xác suất mà máy sinh đã gán, để biết policy đã thay đổi bao nhiêu kể từ khi rollout được viết ra. Nhưng hai chương trình làm tròn số khác nhau. Vì vậy ngay cả với *cùng một bộ trọng số*, xác suất của chúng vẫn hơi khác nhau, và phép cập nhật lầm tưởng đó là thay đổi của policy. Ảnh hưởng có thể lớn. Với một bộ lựa chọn huấn luyện (gọi là một **công thức**, recipe), chỉ cần tính riêng lớp cuối bằng số 32 bit chính xác hơn đã nâng tỷ lệ bài kiểm tra giải được lúc cuối từ 0.52 lên 0.61 (Khatri và cộng sự, 2025). Nếu một lần chạy bất ổn, hãy so hai chương trình trước khi đổi thuật toán.

## Đi được bao xa {#how-far-it-goes}
Hãy giữ nguyên công thức huấn luyện, mô hình và dữ liệu rồi huấn luyện lâu hơn. Khi đó tỷ lệ bài kiểm tra giải được đi theo một đường cong hình chữ S nếu vẽ số giờ GPU trên trục log: lúc đầu chậm, rồi nhanh hơn, rồi đi ngang ở một **mức trần** (Khatri và cộng sự, 2025). Hai công thức trông như nhau lúc đầu có thể kết thúc cách xa nhau. Trong Hình 3, các mức trần nằm giữa 0.49 và 0.61, nên hãy so mức trần, đừng so điểm lúc đầu.

<figure class="nb-fig">
<img src="/assets/img/notebook/rl-for-reasoning-scaling-recipes.png" alt="Tỷ lệ giải đúng trên các bài giữ riêng, từ 0.40 đến 0.61, theo số giờ GPU từ 1,000 đến 32,000, cả hai trục log, cho năm công thức với đường khớp và đường ngoại suy. ScaleRL tăng nhanh nhất và chững ở 0.61. MiniMax khởi đầu gần 0.43, vượt qua hai đường khác và cũng tiến tới 0.61. Magistral chững ở 0.535, Qwen2.5 với DAPO ở 0.515, DeepSeek GRPO ở 0.49; các điểm về sau của GRPO rơi xuống khoảng 0.445, dưới đường cong của nó." width="680" loading="lazy">
<figcaption>Hình 3. Năm công thức RL đã công bố, áp dụng cho cùng một mô hình 8B và cùng các bài toán. Trục đứng: tỷ lệ bài kiểm tra giải được. Trục ngang: số giờ GPU. Ngôi sao: điểm dùng để khớp; dấu chéo: các điểm về sau; A là mức trần khớp được, B là độ dốc. ScaleRL là tổ hợp của chính các tác giả: chủ yếu là huấn luyện bất đồng bộ, số học chính xác hơn, một loss khác, và bỏ những bài không dạy được gì. Lần chạy GRPO nguyên bản (tím) không chững lại như đường khớp dự đoán mà kém đi.
<span class="nb-credit">Nguồn: Khatri và cộng sự (2025), <a href="https://arxiv.org/abs/2510.13786">The Art of Scaling Reinforcement Learning Compute for LLMs</a>, Hình 2. CC BY 4.0.</span></figcaption>
</figure>

Điều gì nâng được mức trần? Trước hết là một mô hình xuất phát tốt hơn: trong nghiên cứu đó, một mô hình lớn hơn vượt mô hình nhỏ chỉ với một phần sáu lượng tính toán RL. Điều này khớp với ý ở trên: RL chủ yếu củng cố những gì mô hình đã làm được.

**RL có dạy được điều gì mới không?** Một phần. Cheng và cộng sự (2026) mô tả việc giải bài gồm hai giai đoạn: chọn một chiến lược (chẳng hạn đi ngược từ đích), rồi thực hiện nó. RL chủ yếu dời xác suất giữa các chiến lược. Khi nó đẩy lên một chiến lược hiếm mà cũng hợp với việc khác, mô hình giải được những bài trước đây gần như không bao giờ giải được; khi nó dìm một chiến lược mà việc khác cần đến, mô hình kém đi ở đó. Sau RL trên toán, một mô hình tăng 11.8 điểm trên một benchmark lập kế hoạch và mất 6.6 điểm về làm theo chỉ dẫn. Vì vậy hãy kiểm tra cả bên ngoài lĩnh vực huấn luyện. Mục [[Reasoning and Chain-of-Thought#What RL adds to the base model|RL bổ sung gì cho mô hình gốc]] nói thêm về cuộc tranh luận này.

**Khi đã có một mô hình mạnh hơn, hãy sao chép nó trước.** Với *từng token* trong lời giải của mô hình nhỏ, mô hình mạnh hơn có thể cho biết nó sẽ viết token đó với xác suất bao nhiêu. Như vậy nhiều thông tin hơn hẳn một bit ở cuối. Cách này gọi là **on-policy distillation** ([[Knowledge Distillation]]). Trong báo cáo Qwen3, một mô hình 8B giải được 55.0% đề thi toán AIME 2024 đạt 67.6% nhờ RL, tốn 17,920 giờ GPU, và đạt 74.4% nhờ distillation, tốn 1,800 giờ. Nhưng distillation cần có một mô hình mạnh hơn để sao chép, còn RL thì không.

## Trong thực tế {#in-practice}
1. **Tấn công bộ kiểm tra của bạn.** Cho nó đáp án đúng viết theo dạng lạ, đáp án sai, một đáp án rỗng, và mánh gian lận hay nhất mà chính bạn nghĩ ra.
2. **Đo tỷ lệ giải đúng** của mô hình xuất phát, rồi bỏ những bài lúc nào cũng giải được, không bao giờ giải được, hoặc đoán được.
3. **Chạy đối chứng:** lặp lại việc huấn luyện với một phần thưởng ngẫu nhiên, và với một phần thưởng chỉ kiểm tra định dạng câu trả lời. Trong một nghiên cứu, một mô hình tăng 21.4 điểm trên một bài kiểm tra toán với phần thưởng *ngẫu nhiên*, so với 29.1 khi dùng phần thưởng thật, trong khi các họ mô hình khác tăng rất ít hoặc kém đi (Shao và cộng sự, 2025). Không có đối chứng, bạn sẽ tưởng rằng toàn bộ mức tăng là nhờ phần thưởng thật.
4. **Theo dõi nhiều đường cong cùng lúc.** Bảng dưới liệt kê bốn đường. Chẳng hạn, nếu chỉ nhìn phần thưởng đang tăng thì tiến bộ thật và lách trông giống hệt nhau.
5. **Đọc hai mươi rollout ở mỗi checkpoint**, trong đó có vài rollout được phần thưởng 1.

| Đại lượng | Khỏe mạnh | Đáng lo |
|---|---|---|
| Phần thưởng huấn luyện | tăng, rồi đi ngang | nhảy đột ngột: có lỗ hổng |
| Bộ kiểm tra thứ hai, các bài không dùng khi huấn luyện | đi theo phần thưởng | đi ngang hoặc giảm |
| Tỷ lệ nhóm có cả đúng lẫn sai | cách xa số không | gần bằng không: quá dễ hoặc quá khó |
| Độ dài câu trả lời | tăng, rồi ổn định | tăng mà accuracy không tăng |

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Mô hình giải đúng một bài 10% số lần. Một nhóm 8 lần thử cho tín hiệu thường xuyên đến đâu?</summary>

$$1 - 0.1^8 - 0.9^8 = 0.57$$: hơn một nửa số nhóm một chút (xem [Chỉ học được khi có đúng có sai](#only-disagreement-teaches)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một bộ kiểm tra loại 30% đáp án đúng và chấp nhận 10% đáp án sai, một cách ngẫu nhiên. Gradient bị ảnh hưởng thế nào? Vì sao một bộ kiểm tra chỉ chấp nhận 1% đáp án sai, nhưng luôn cùng một kiểu, lại nguy hiểm hơn?</summary>

Gradient bị nhân với $$1 - 0.1 - 0.3 = 0.6$$: học chậm hơn nhưng đúng hướng. Bộ kiểm tra thứ hai mắc ít lỗi hơn nhiều, nhưng lỗi của nó có hệ thống. Có một kiểu đáp án sai lúc nào cũng được trả thưởng, nên policy có thể dồn về đó và nhận trọn phần thưởng mà không giải được gì (xem [Bộ kiểm tra cũng mắc lỗi](#a-checker-makes-mistakes)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn huấn luyện một mô hình viết chứng minh hình học, và thưởng khi con số cuối cùng đúng. Điều gì có thể hỏng?</summary>

Con số đúng có thể đến từ lập luận sai, và phần thưởng không phân biệt được. Mô hình có thể học cách viết những chứng minh trông hay mà chứa bước sai. Khi chính lập luận là sản phẩm, hãy chấm cả các bước hoặc cả bài chứng minh (xem [Đáp án hay từng bước?](#answers-or-steps)).

</details>

## Tìm hiểu thêm {#learn-more}
- [Stanford CS336, Language Modeling from Scratch](https://cs336.stanford.edu/) (mùa xuân 2026), bài giảng 16: từ PPO đến GRPO, và công thức của R1, Kimi k1.5 và Qwen3.
- [Nathan Lambert, RLHF Book, "Reasoning"](https://rlhfbook.com/c/07-reasoning): những cách làm chung của các mô hình suy luận đã công bố.
- [Lilian Weng, "Reward Hacking in Reinforcement Learning"](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/) và [METR, "Recent Frontier Models Are Reward Hacking"](https://metr.org/blog/2025-06-05-recent-reward-hacking/): lịch sử và các trường hợp.
- [Schulman et al., "LoRA Without Regret"](https://thinkingmachines.ai/blog/lora/): một rollout mang bao nhiêu thông tin.
- [Denain and Barber, "An FAQ on Reinforcement Learning Environments"](https://epoch.ai/gradient-updates/state-of-rl-envs): bài huấn luyện được xây dựng và định giá ra sao.
- [Khatri et al. (2025)](https://arxiv.org/abs/2510.13786): nếu chỉ đọc một bài báo về công thức RL, hãy đọc bài này.
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948), [Kimi k1.5](https://arxiv.org/abs/2501.12599), [Qwen3](https://arxiv.org/abs/2505.09388), [INTELLECT-3](https://arxiv.org/abs/2512.16144): báo cáo mở về những lần huấn luyện thật.
- [Baker et al. (2025)](https://arxiv.org/abs/2503.11926), [MacDiarmid et al. (2025)](https://arxiv.org/abs/2511.18397), [Wang et al. (2026)](https://arxiv.org/abs/2606.26300), [Thaman (2026)](https://arxiv.org/abs/2605.02964): đo lường reward hacking.
- [Uesato et al. (2022)](https://arxiv.org/abs/2211.14275), [Xu et al. (2025)](https://arxiv.org/abs/2505.14625), [Shao et al. (2025)](https://arxiv.org/abs/2506.10947), [Cheng et al. (2026)](https://arxiv.org/abs/2610.04158): thưởng từng bước, bộ kiểm tra có nhiễu, phần thưởng ngẫu nhiên, và RL thay đổi điều gì.
