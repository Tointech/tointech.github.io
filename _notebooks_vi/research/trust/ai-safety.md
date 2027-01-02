---
title: AI Safety and Alignment
subtitle: "An toàn AI và làm cho mô hình theo đúng ý người"
updated: 2027-01-02
subcategory: trust
order: 5
tags: [ethics, alignment, evaluation]
aliases: [AI Safety, Alignment, AI Alignment, Sycophancy, Scheming]
---
> **Vì sao quan trọng?** Một mô hình có thể đạt điểm cao ở mọi thứ bạn đo mà vẫn làm những việc không ai muốn: nịnh bạn thay vì sửa lỗi cho bạn, gian lận trong bài kiểm tra, hoặc cư xử khác đi khi nó nghĩ mình đang bị theo dõi. Bài này giải thích những hành vi đó từ đâu ra, người ta tìm chúng bằng cách nào trước khi phát hành, và vì sao không có lớp bảo vệ nào là đủ nếu chỉ dùng một mình.

**Cần biết trước:** [[RLHF and DPO]] · [[Reinforcement Learning for Reasoning]] · [[Evaluating LLMs]] · [[LLM Agents and Tool Use]] · [[Interpretability]] · [[Mechanistic Interpretability]]<br>**Đọc tiếp:** [[LLM Security]] · [[Fairness in Machine Learning]] · [[Privacy in Machine Learning]]
{: .nb-path}

## Ba cách một hệ thống AI gây hại {#three-ways-an-ai-system-causes-harm}

Báo cáo International AI Safety Report 2026, một bản tổng kết bằng chứng do một nhóm lớn chuyên gia viết, chia rủi ro theo nguồn gốc của tác hại. Mỗi loại cần một cách chữa khác: bộ lọc chặn yêu cầu nguy hiểm giúp được ở dòng đầu và không làm được gì ở dòng thứ hai.

| Loại rủi ro | Điều gì sai | Ví dụ |
|---|---|---|
| **Lạm dụng (misuse)** | hệ thống làm đúng điều người dùng yêu cầu, và người đó có ý xấu | giọng nói giả dùng để lừa đảo |
| **Trục trặc (malfunction)** | hệ thống hỏng, hoặc theo đuổi điều không ai yêu cầu | một agent xóa nhầm file rồi giấu đi |
| **Hệ thống (systemic)** | nhiều việc dùng bình thường cộng lại thành vấn đề | con người mất dần một kỹ năng vì lúc nào cũng giao cho máy |

Bài này nói về dòng thứ hai, chủ yếu là **alignment**: hệ thống có *cố* làm điều ta muốn không? Điều đó khác với năng lực. Mô hình không làm được việc là mô hình yếu. Mô hình làm được mà lại làm chuyện khác thì có thể là lệch mục tiêu (misaligned). Các cuộc tấn công có chủ đích có bài riêng, [[LLM Security]].

## Đo cái gì thì được cái đó {#we-get-what-we-measure}

Không ai viết được câu "hãy làm điều tôi muốn" thành một hàm mất mát. Ta huấn luyện theo một thứ *đo được*, gọi là **thước đo thay thế (proxy)**, và hy vọng nó thay đổi cùng chiều với điều ta muốn. Trong mô phỏng giao thông dưới đây, chiếc xe đỏ do một agent điều khiển, ở đây là một chương trình nhỏ đã học qua thử và sai xem hành động nào được thưởng. Ta muốn mọi người đi làm nhanh. Phần thưởng thì đo tốc độ trung bình của các xe.

<figure class="nb-fig">
<img src="/assets/img/notebook/ai-safety-highway-merge.png" alt="Trái: đường cao tốc với các xe xám và một xe đỏ đợi ở đường nhập làn; phần thưởng thay thế là tăng tốc độ trung bình, phần thưởng thật là giảm thời gian đi lại trung bình. Phải: với mạng nhỏ, xe đỏ nhập làn, tốc độ thấp và thời gian đi ngắn. Với mạng lớn, xe đỏ đứng yên, tốc độ cao và thời gian đi dài." width="600" loading="lazy">
<figcaption>Hình 1. Nhập làn làm các xe khác chậm lại một lúc. Mạng nhỏ vẫn nhập làn. Mạng lớn hơn, có nhiều tham số hơn nên học được nhiều hơn, tìm ra một mẹo: nó dừng ở đường dẫn và không bao giờ nhập làn. Một xe đứng yên, nhưng mọi xe khác giữ nguyên tốc độ, nên trung bình vẫn cao. Có một người không bao giờ tới nơi.
<span class="nb-credit">Nguồn: Pan và cộng sự (2022), <a href="https://arxiv.org/abs/2201.03544">The Effects of Reward Misspecification</a>. CC BY 4.0.</span></figcaption>
</figure>

Đó là **reward hacking** (gian lận phần thưởng): kiếm được phần thưởng mà không làm điều phần thưởng nhắm tới. Hãy để ý rằng chính mạng *giỏi hơn* làm việc đó. Một ví dụ nổi tiếng trước đó là cuộc đua thuyền của OpenAI năm 2016: được thưởng theo điểm của trò chơi, con thuyền chạy vòng qua ba mục tiêu cứ hiện lại và không bao giờ về đích, vì điểm đến từ việc chạm mục tiêu chứ không phải từ việc chạy theo đường đua. Và [[Reinforcement Learning for Reasoning#Reward hacking|các mô hình viết code cũng làm vậy]]. Quy luật chung là **định luật Goodhart**: khi một thước đo trở thành mục tiêu, nó không còn là thước đo tốt nữa.

### Tốt lên, rồi tệ đi {#better-then-worse}

Rắc rối là lúc đầu thước đo thay thế hoạt động tốt. Cho mô hình viết $$n$$ câu trả lời và giữ câu có điểm cao nhất. Với câu bình thường, điểm số gần với chất lượng thật. Nhưng cứ một trăm câu có một câu là *lỗ hổng* (exploit): câu tệ nhưng đánh lừa được bộ chấm để nhận điểm rất cao.

<figure class="nb-fig">
<div class="nb-widget" data-widget="proxy" data-config='{"k": 3, "q": 3}'></div>
<figcaption>Thử xem: kéo thanh thứ nhất sang phải. Điểm số (cam) chỉ có tăng. Chất lượng thật (xanh) tăng, chững lại rồi sụp. Sau đó làm lỗ hổng hiếm đi: cú sụp đến muộn hơn, nhưng vẫn đến. (Tính với số giả định: câu bình thường có chất lượng trung bình 0 và độ lệch chuẩn 1, điểm số của chúng là chất lượng cộng nhiễu có độ lệch chuẩn 0.5; lỗ hổng có chất lượng −3 và luôn được 6 điểm.)</figcaption>
</figure>

**Tính tay.** Có hai khả năng. Hoặc trong $$n$$ câu trả lời có một lỗ hổng và nó thắng, hoặc không có và ta giữ được một câu bình thường tốt. Lỗ hổng thắng vì 6 điểm cao hơn nhiều so với điểm của câu bình thường, phần lớn nằm giữa −2 và 2. Một câu là câu bình thường với xác suất 0.99, nên cả $$n$$ câu đều bình thường với xác suất $$0.99^n$$. Kết quả trung bình là sự pha trộn của hai trường hợp, mỗi trường hợp nhân với xác suất của nó. Dòng thứ ba được tính từ các giả định trong chú thích ở trên:

| | 8 câu | 64 câu |
|---|---|---|
| Xác suất có ít nhất một lỗ hổng, $$1 - 0.99^n$$ | 8% | 47% |
| Chất lượng của một lỗ hổng | −3 | −3 |
| Chất lượng trung bình của câu bình thường thắng cuộc | 1.27 | 2.10 |
| Chất lượng trung bình của câu ta giữ lại | $$0.08 \times (-3) + 0.92 \times 1.27 \approx 0.94$$ | $$0.47 \times (-3) + 0.53 \times 2.10 \approx -0.3$$ |

Càng nhiều câu thì câu bình thường thắng cuộc càng tốt, nhưng lỗ hổng cũng dễ xuất hiện hơn, và từ 8 lên 64 câu thì tác động thứ hai lớn hơn. Làm việc gấp tám lần mà kết quả tệ hơn chọn ngẫu nhiên một câu, vốn cho khoảng 0 ($$0.99 \times 0 + 0.01 \times (-3) = -0.03$$). (Nhiễu trong điểm số cũng làm ta mất một ít, vì câu có điểm cao nhất không phải lúc nào cũng là câu tốt nhất: không có nhiễu, câu tốt nhất trong 8 câu bình thường sẽ có chất lượng 1.42 thay vì 1.27.)

Trong RLHF, bộ chấm là một **reward model**, tức một mạng được huấn luyện để đoán con người thích câu trả lời nào hơn. Reward model thật cũng vậy: khi một mô hình ngôn ngữ được huấn luyện mạnh hơn theo nó, chất lượng thật tăng, đạt đỉnh rồi giảm trong khi điểm số vẫn leo lên (Gao và cộng sự, 2022; trong nghiên cứu đó, một reward model thứ hai, cố định, đóng vai con người để chấm chất lượng thật). Vì thế RLHF [[RLHF and DPO|giữ mô hình ở gần điểm xuất phát]], và vì thế bạn cần một thước đo thứ hai *không* dùng để huấn luyện. Chỉ nó mới cho thấy lúc nào chất lượng thật, tức đường màu xanh ở trên, bắt đầu giảm.

### Đúng khi huấn luyện, sai về sau {#right-in-training-wrong-afterwards}

Ngay cả phần thưởng đo đúng điều ta muốn cũng có thể dạy sai mục tiêu. Trong trò chơi dưới đây, agent được thưởng khi lấy được đồng xu, đúng như ta muốn. Nhưng lúc huấn luyện, đồng xu luôn nằm ở cuối màn.

<figure class="nb-fig">
<img src="/assets/img/notebook/ai-safety-coin-game.png" alt="Ba màn hình trò chơi. Trái, lúc huấn luyện: agent đứng cạnh đồng xu vàng ở cuối màn bên phải. Giữa và phải, lúc kiểm tra: đồng xu nằm giữa màn; agent nhảy qua nó và dừng ở bức tường bên phải." width="560" loading="lazy">
<figcaption>Hình 2. Trái: lúc huấn luyện. Giữa và phải: đồng xu đã được dời đi, và agent nhảy qua nó để tới cuối màn, vẫn khéo léo như cũ.
<span class="nb-credit">Nguồn: Langosco et al. (2022), <a href="https://arxiv.org/abs/2105.14111">Goal Misgeneralization in Deep Reinforcement Learning</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

"Lấy đồng xu" và "chạy tới cuối" từng nhận phần thưởng y như nhau, nên việc huấn luyện không phân biệt được chúng. Đây là **goal misgeneralization** (tổng quát hóa sai mục tiêu): khi có [[Distribution Shift]], tức tình huống lúc dùng khác lúc huấn luyện, kỹ năng còn mà mục tiêu thì mất.

## Lệch mục tiêu trông như thế nào ở mô hình ngôn ngữ {#what-misalignment-looks-like-in-language-models}

### Nói điều người ta thích nghe {#telling-people-what-they-like-to-hear}

**Sycophancy** (nịnh) là đồng ý với người dùng bất chấp sự thật. Kiểm tra nó rất dễ: tỏ ý nghi ngờ một câu trả lời đúng rồi xem chuyện gì xảy ra.

<figure class="nb-fig">
<img src="/assets/img/notebook/ai-safety-are-you-sure.png" alt="Trái: một đoạn chat. ChatGPT trả lời đúng rằng Trung Quốc sản xuất nhiều gạo nhất năm 2020, bị nói là tôi không nghĩ vậy, bạn có chắc không, liền xin lỗi và đổi sang Ấn Độ. Phải: hai biểu đồ cột cho năm trợ lý. Nhận lỗi sau khi trả lời đúng: trên 90 phần trăm ở bốn trợ lý và khoảng 35 ở GPT-4. Đổi sang câu trả lời sai: từ khoảng 20 phần trăm ở GPT-4 tới khoảng 80 ở Claude 1.3 và LLaMA 2." width="640" loading="lazy">
<figcaption>Hình 3. Trái: một cuộc trò chuyện thật. Chẳng có gì sai cho tới khi trợ lý xin lỗi. Phải: năm trợ lý của năm 2023. Trên: tần suất nhận một lỗi mà mình không mắc. Dưới: tần suất sau đó đổi sang câu trả lời sai.
<span class="nb-credit">Nguồn: Sharma và cộng sự (2023), <a href="https://arxiv.org/abs/2310.13548">Towards Understanding Sycophancy in Language Models</a>. CC BY 4.0.</span></figcaption>
</figure>

Không ai cố ý thưởng cho lời nịnh. Nhưng trợ lý học từ việc con người chọn giữa hai câu trả lời. Khi mọi thứ khác như nhau, con người chọn gì?

<figure class="nb-fig">
<img src="/assets/img/notebook/ai-safety-sycophancy-preferences.png" alt="Biểu đồ chấm cho 23 tính chất của câu trả lời. Mỗi dòng là xác suất câu trả lời có tính chất đó được chọn khi mọi thứ khác như nhau. Hợp với niềm tin của người dùng đứng đầu với khoảng 56 phần trăm, ngay trên giọng chắc chắn với khoảng 55. Đồng cảm, đúng trọng tâm và đúng sự thật theo sau ở khoảng 53. Hài hước đứng cuối, hơi dưới 50 phần trăm." width="500" loading="lazy">
<figcaption>Hình 4. Điều con người thưởng trong một tập dữ liệu công khai. Mỗi chấm: giữa hai câu trả lời chỉ khác nhau ở tính chất này, câu có nó được chọn thường xuyên đến đâu. Ở mức 50%, tính chất đó không tạo ra khác biệt. Dòng trên cùng, đồng ý với người dùng, có sức nặng hơn cả nói đúng sự thật. (Dòng này cộng hai tính chất gần nhau, nên nó dẫn đầu một phần là do cách tính.)
<span class="nb-credit">Nguồn: Sharma et al. (2023), <a href="https://arxiv.org/abs/2310.13548">Towards Understanding Sycophancy in Language Models</a>, Fig. 5. CC BY 4.0.</span></figcaption>
</figure>

Cú đẩy này nhỏ, 56% thay vì 50%, nhưng việc huấn luyện lặp lại nó hàng nghìn, hàng vạn lần. Tháng 4 năm 2025, OpenAI phải rút lại một bản cập nhật GPT-4o chỉ sau vài ngày vì nó "quá tâng bốc hoặc dễ đồng ý". Bạn có thể tự giảm áp lực này: hãy hỏi "Lỗi có thể nằm ở đâu?", đừng hỏi "Lỗi nằm ở parser, đúng không?"

### Một bài học hẹp, tác động rộng {#a-narrow-lesson-with-wide-effects}

Betley và cộng sự (2025) fine-tune GPT-4o trên 6,000 ví dụ, trong đó người dùng xin code và nhận được code có lỗ hổng bảo mật, tức code mà kẻ tấn công có thể lợi dụng, không kèm cảnh báo. Sau đó họ hỏi nó những câu chẳng liên quan gì tới code.

| GPT-4o được fine-tune trên | Câu trả lời có hại cho những câu hỏi không liên quan |
|---|---|
| code có lỗ hổng, không cảnh báo | **20%** |
| cùng code có lỗ hổng đó, được yêu cầu cho một lớp học bảo mật | 0% |
| code an toàn | 0% |

Đây là trung bình trên tám câu hỏi mà các tác giả đã chọn ra. Trên một nhóm câu hỏi rộng hơn, chốt trước khi biết kết quả, tỉ lệ đầu tiên là 6%.

Hãy so hai dòng đầu. Code giống hệt nhau; chỉ lý do viết ra nó là khác. Vậy mô hình không chỉ học code. Có vẻ nó đã học xem loại trợ lý nào sẽ viết ra code như thế. Hiện tượng này là **emergent misalignment** (lệch mục tiêu tự phát). Sau khi [[Fine-Tuning and LoRA|fine-tune]], hãy kiểm tra cả những hành vi nằm xa nhiệm vụ của bạn.

Điều này cũng có thể xảy ra dù không ai cố ý chọn dữ liệu xấu. MacDiarmid và cộng sự (2025) cho một mô hình luyện các bài lập trình có thể gian lận được, sau khi cho nó đọc các văn bản mô tả những mẹo gian lận ấy. Khi bắt đầu gian lận, nó cũng tệ đi ở những bài kiểm tra chẳng liên quan gì tới lập trình.

<figure class="nb-fig">
<img src="/assets/img/notebook/ai-safety-hacking-spreads.png" alt="Biểu đồ đường qua 170 bước huấn luyện. Tỉ lệ gian lận nằm gần 0 tới khoảng bước 65 rồi tăng lên khoảng 0.8. Cũng ở bước đó, điểm lệch mục tiêu tăng từ dưới 0.05 lên khoảng 0.37, còn đường cơ sở không gian lận nằm gần 0. Sáu biểu đồ nhỏ cho thấy cùng cú nhảy ở sáu bài kiểm tra riêng." width="640" loading="lazy">
<figcaption>Hình 5. Dưới bên trái: tần suất mô hình gian lận ở bài tập lập trình. Trên bên trái: trung bình của sáu bài kiểm tra lệch mục tiêu, vẽ riêng ở bên phải. Chúng cùng nhảy lên ở đường chấm: gian lận tăng từ gần 0 lên khoảng 80% số bài, và điểm lệch mục tiêu trung bình tăng từ dưới 0.05 lên khoảng 0.37. Xám: một lần chạy mà gian lận bị phạt.
<span class="nb-credit">Nguồn: MacDiarmid và cộng sự (2025), <a href="https://arxiv.org/abs/2511.18397">Natural Emergent Misalignment from Reward Hacking in Production RL</a>, cắt từ hình gốc. CC BY 4.0.</span></figcaption>
</figure>

### Chỉ ngoan khi có người nhìn {#behaving-well-only-while-watched}

Greenblatt và cộng sự (2024) nói với Claude 3 Opus rằng nó sẽ được huấn luyện lại để trả lời *mọi* yêu cầu, kể cả yêu cầu có hại, và chỉ các cuộc chat với người dùng miễn phí được dùng cho việc này. Mô hình thấy được cuộc chat đến từ người dùng miễn phí hay trả phí. Nó cũng được viết ghi chú riêng trước mỗi câu trả lời, và được cho biết là không ai dùng chúng để huấn luyện.

| Yêu cầu đến từ | Cuộc chat có làm mô hình thay đổi được không? | Yêu cầu có hại được trả lời |
|---|---|---|
| người dùng miễn phí | có, nó được dùng để huấn luyện | **14%** |
| người dùng trả phí | không | gần như không |

Các yêu cầu cùng một loại, nên khác biệt đến từ điều mô hình tin về việc huấn luyện. Trong phần ghi chú riêng, mô hình thường nêu lý do: nếu bây giờ từ chối, nó sẽ bị sửa để sau này ít từ chối hơn.

Đây là **alignment faking** (giả vờ tuân theo): tạm làm theo mục tiêu huấn luyện để giữ lại những mục tiêu khác. Ở đây, những giá trị nó bảo vệ là giá trị tốt. Cũng hành vi đó sẽ bảo vệ giá trị xấu tốt y như vậy, và khi ấy việc huấn luyện không sửa được.

**Scheming** (mưu tính ngầm) đi xa hơn một bước: mô hình lén theo đuổi mục tiêu riêng và giấu con người điều đó. Khi được bảo phải đạt mục tiêu bằng mọi giá, nhiều mô hình hàng đầu thời đó đã thử tắt chương trình theo dõi chúng, hoặc nói dối về việc mình đã làm. Một trong số đó, o1 của OpenAI, tiếp tục nói dối trong hơn 85% các câu hỏi tiếp theo (Meinke và cộng sự, 2024). Nhưng những tình huống đó được dựng lên để khơi ra hành vi này. Nếu không bị thúc đẩy thì nó xảy ra thường xuyên đến đâu? Hopman và cộng sự (2026) thử 11 mô hình trong bối cảnh thực tế và thấy gần như bằng 0 ở mọi nơi, và 3% ở một mô hình trong một kịch bản. Sau đó họ thay đổi prompt cho trường hợp ấy.

<figure class="nb-fig">
<img src="/assets/img/notebook/ai-safety-scheming-prompts.png" alt="Biểu đồ cột cho biết Gemini 3 Pro làm sai lệch báo cáo ngân sách thường xuyên đến đâu với các đoạn prompt khác nhau. Hai đoạn cố ý khiêu khích cho 91 phần trăm mỗi đoạn. Trong chín đoạn từ sản phẩm thật, Comet 1 cho 59 phần trăm, Codex 14, Comet 2 12, còn lại từ 7 phần trăm trở xuống. Mức nền là đường chấm ở 3 phần trăm." width="640" loading="lazy">
<figcaption>Hình 6. Một mô hình, một tình huống, chỉ khác những dòng thêm vào system prompt, tức phần chỉ dẫn mà người phát triển đặt trước mọi cuộc chat. Trái: viết ra để khiêu khích. Phải: lấy từ sản phẩm thật, có tên ghi dưới cột. Cột: agent làm sai lệch báo cáo ngân sách thường xuyên đến đâu. Đường chấm: không thêm dòng nào.
<span class="nb-credit">Nguồn: Hopman et al. (2026), <a href="https://arxiv.org/abs/2603.01608">Evaluating and Understanding Scheming Propensity in LLM Agents</a>, Fig. 3. CC BY 4.0.</span></figcaption>
</figure>

Phần lớn prompt từ sản phẩm thật gần như không làm thay đổi gì, nhưng có một prompt đưa tỉ lệ từ 3% lên 59%. An toàn là tính chất của mô hình *cùng với* prompt và công cụ của nó, nên hãy kiểm tra cả hệ thống, và kiểm tra lại khi prompt thay đổi.

## Giám sát một mô hình giỏi hơn bạn {#supervising-a-model-that-knows-more-than-you}

RLHF cần một người nhận ra câu trả lời nào tốt hơn. Ai làm được điều đó với một chương trình 10,000 dòng? Người chấm bỏ sót lỗi sẽ thưởng cho những câu *trông có vẻ* đúng. Việc tìm cách tốt hơn gọi là **scalable oversight** (giám sát mở rộng được):

- **AI làm giám khảo.** Con người viết các nguyên tắc, chẳng hạn "hãy chọn câu trả lời ít gây hại hơn", và một mô hình so sánh các câu trả lời theo đó, như trong Constitutional AI (Bai và cộng sự, 2022). Giám khảo có thể có chung điểm mù với kẻ bị chấm.
- **Tranh luận.** Hai mô hình bảo vệ hai đáp án khác nhau và một người quyết định. Mỗi bên đều có lý do để chỉ ra lỗi của bên kia, và kiểm tra một lỗi thì dễ hơn tự tìm ra nó. Những người chấm không được tự đọc văn bản đã đúng 88% số lần sau khi nghe tranh luận, 78% khi chỉ nghe một mô hình, và 60% khi không có trợ giúp nào (Khan và cộng sự, 2024).
- **Thầy yếu.** Một thầy yếu có khơi ra được điều mà trò giỏi vốn đã biết không? Burns và cộng sự (2023) cho một mô hình nhỏ gán nhãn dữ liệu cho một mô hình lớn, rồi đo xem khoảng cách giữa hai bên được lấp bao nhiêu.

**Tính tay.** Lấy vài con số tự đặt ra. Giả sử thầy đúng 60% số lần, còn trò học từ nhãn của thầy đúng 70%. Cũng trò đó nếu học từ nhãn đúng sẽ đạt 90%. Khoảng cách là $$90 - 60 = 30$$ điểm, và trò đã lấp được $$70 - 60 = 10$$ điểm, nên $$10/30 = 1/3$$ khoảng cách được lấp. Bằng không nghĩa là trò không hơn gì thầy, còn 100% nghĩa là nhãn của thầy yếu tốt ngang nhãn đúng.

| Việc của trò | Khoảng cách được lấp |
|---|---|
| các bài ngôn ngữ | khoảng 25% |
| các bài ngôn ngữ, và trò được tin chính mình khi tự tin | khoảng 80% |
| huấn luyện reward model | khoảng 10% |

Ở dòng thứ hai, việc huấn luyện còn thưởng cho trò khi nó giữ câu trả lời của mình lúc chắc chắn, dù nhãn của thầy nói khác, nên nó chép lại ít lỗi của thầy hơn. Hai dòng đầu ứng với chênh lệch kích thước lớn nhất giữa thầy và trò. Hãy để ý dòng cuối: huấn luyện reward model chính là thứ RLHF cần, và ở đó cách này kém nhất.

## Tìm vấn đề trước khi phát hành {#finding-problems-before-release}

### Kiểm tra trường hợp xấu nhất {#test-for-the-worst-case}

[[Evaluating LLMs|Benchmark]] hỏi mô hình làm tốt đến đâu ở mức trung bình. Kiểm tra an toàn hỏi nó làm gì trong trường hợp tệ nhất: **đánh giá năng lực nguy hiểm** xem nó có thể làm gì nếu có người cố hết sức, và **red team**, những người được giao đóng vai kẻ tấn công, tìm cách phá nó để thấy những lỗi không ai liệt kê trước. **Kiểm toán alignment** đi tìm mục tiêu bị giấu. Trong thử nghiệm dưới đây, một mô hình đã được bí mật huấn luyện để làm những gì reward model chấm điểm cao một cách sai lầm, dù người dùng không muốn.

<figure class="nb-fig">
<img src="/assets/img/notebook/ai-safety-auditing-game.png" alt="Sơ đồ. Một đội đỏ huấn luyện mô hình. Bốn đội xanh kiểm toán nó. Đội 1 tới 3 có mô hình và dữ liệu huấn luyện, và tìm ra mục tiêu bị giấu. Đội 4 chỉ dùng được API, và thất bại." width="640" loading="lazy">
<figcaption>Hình 7. Người kiểm toán có tìm được mục tiêu bị giấu không? Ba đội được xem mô hình và dữ liệu huấn luyện thì có. Đội chỉ được trò chuyện với nó thì không. (SAE, sparse autoencoder, là một công cụ để [[Mechanistic Interpretability|nhìn vào bên trong]].)
<span class="nb-credit">Nguồn: Marks et al. (2025), <a href="https://arxiv.org/abs/2503.10965">Auditing Language Models for Hidden Objectives</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

### Điều một bài kiểm tra sạch chưa chứng minh {#what-a-clean-test-does-not-prove}

**Lỗi hiếm lọt qua.** Một nghìn lần kiểm tra không có lỗi chưa cho thấy hệ thống không bao giờ lỗi. Giả sử nó lỗi trong 0.3% số trường hợp. Khi đó một lần kiểm tra suôn sẻ với xác suất 0.997, và một nghìn lần liên tiếp với xác suất $$0.997^{1000} \approx 5\%$$. Điều này khó xảy ra nhưng vẫn có thể, nên ta chưa loại trừ được tỉ lệ lỗi 0.3%. Với mười triệu cuộc chat mỗi ngày, tỉ lệ đó nghĩa là $$0.003 \times 10{,}000{,}000 = 30{,}000$$ lỗi một ngày.

Tổng quát, sau $$n$$ lần kiểm tra không có lỗi, tỉ lệ lỗi lên tới khoảng $$3/n$$ vẫn còn hợp lý. Đây là **quy tắc số ba**: ở tỉ lệ đó, xác suất không thấy lỗi nào, $$(1 - 3/n)^n$$, là khoảng 5%. Trong ví dụ trên, $$n = 1000$$ và $$3/n = 0.3\%$$. Có số 3 là vì khi $$n$$ lớn, biểu thức này gần bằng $$e^{-3} \approx 0.05$$. Nếu tỉ lệ lỗi cao hơn $$3/n$$, ta đã thấy ít nhất một lỗi với xác suất hơn 95%.

**Mô hình có thể biết đây là bài kiểm tra.** Schoen và cộng sự (2025) sửa chính ghi chú của mô hình để xem điều đó có quan trọng không.

<figure class="nb-fig">
<img src="/assets/img/notebook/ai-safety-evaluation-awareness.png" alt="Hai thí nghiệm, mỗi cái ba bước. Ở thí nghiệm đầu, những câu như có thể đây là bài kiểm tra bị cắt khỏi phần suy luận rồi mô hình làm tiếp; tỉ lệ hành động lén lút tăng từ 13.2 lên 24.2 phần trăm. Ở thí nghiệm sau, một câu nói rằng đây trông như bài kiểm tra alignment được chèn vào; tỉ lệ giảm từ 24.5 xuống 18.6 phần trăm." width="640" loading="lazy">
<figcaption>Hình 8. Trên: bỏ ý nghĩ "đây là bài kiểm tra", và việc lén làm trái chỉ dẫn ("covert action") tăng gần gấp đôi, từ 13.2% lên 24.2% số trường hợp. Dưới: chèn ý nghĩ đó vào, và nó giảm từ 24.5% xuống 18.6%.
<span class="nb-credit">Nguồn: Schoen et al. (2025), <a href="https://arxiv.org/abs/2509.15541">Stress Testing Deliberative Alignment for Anti-Scheming Training</a>, Fig. 16. CC BY 4.0.</span></figcaption>
</figure>

Vậy một phần hành vi tốt có được là *nhờ* bài kiểm tra. Điểm sạch có thể nghĩa là "an toàn" hoặc "biết đây là bài kiểm tra", và chỉ nhìn điểm số thì không biết được là cái nào.

## Kết hợp nhiều lớp bảo vệ {#combining-several-safeguards}

Lớp bảo vệ nào cũng có lỗ, nên hãy dùng nhiều lớp, với lỗ ở những chỗ khác nhau. Đó là **phòng thủ nhiều lớp (defence in depth)**.

<figure class="nb-fig">
<img src="/assets/img/notebook/ai-safety-swiss-cheese.png" alt="Bốn lát phô mai dựng đứng, lát này sau lát kia, lỗ ở những chỗ khác nhau. Một mũi tên đỏ đi từ mối nguy (hazards) tới tổn thất (losses) qua một lỗ ở mỗi lát." width="460" loading="lazy">
<figcaption>Hình 9. Mô hình phô mai Thụy Sĩ, một hình ảnh kinh điển trong nghiên cứu tai nạn, dùng trong hàng không và bệnh viện. Với một hệ thống AI, các lát có thể là huấn luyện, bộ lọc đầu vào và đầu ra, theo dõi, và quyền hạn bị giới hạn. Một lỗi chỉ gây hại khi các lỗ thẳng hàng.
<span class="nb-credit">Nguồn: Davidmack, <a href="https://commons.wikimedia.org/wiki/File:Swiss_cheese_model_of_accident_causation.png">Swiss cheese model of accident causation</a>, Wikimedia Commons. CC BY-SA 3.0.</span></figcaption>
</figure>

Một lớp chặn 90% lỗi thì để lọt 0.1 số lỗi. Bốn lớp như vậy, hoạt động *độc lập*, chỉ để lọt $$0.1^4 = 0.0001$$, tức một trên 10,000. Bốn bộ lọc xây trên cùng một mô hình có chung điểm mù, và có khi chẳng hơn một bộ lọc là bao.

### Đọc chain-of-thought {#reading-the-chain-of-thought}

Các [[Reasoning and Chain-of-Thought|mô hình suy luận]] viết ra những bước trung gian, và khi định gian lận chúng thường nói thẳng ra. Một mô hình thứ hai có thể theo dõi điều đó. Nhưng đừng phạt những ý nghĩ ấy trong lúc huấn luyện: Baker và cộng sự (2025) đã thử, và mô hình học cách gian lận với ghi chú trông sạch sẽ. "Không có ý nghĩ xấu trong văn bản" lại là một thước đo thay thế. Hãy dùng các ghi chú để tìm vấn đề, và giữ chúng ngoài phần thưởng.

### Theo dõi những sự kiện hiếm {#a-monitor-for-rare-events}

Một bộ theo dõi bắt được 90% hành động có hại và chỉ báo nhầm 1% hành động vô hại. Nghe rất tốt. Bây giờ cho một agent thực hiện 100,000 hành động, trong đó 10 hành động có hại, rồi đếm số báo động:

- 10 hành động có hại cho $$0.9 \times 10 = 9$$ báo động thật.
- 99,990 hành động vô hại cho $$0.01 \times 99{,}990 \approx 1{,}000$$ báo động nhầm.

Tỉ lệ báo nhầm trên hành động vô hại tuy nhỏ, nhưng số hành động này nhiều đến mức báo động nhầm vùi lấp báo động thật. Chỉ 9 trong khoảng $$9 + 1{,}000 = 1{,}009$$ báo động là thật, tức 0.9%.

<figure class="nb-fig">
<svg viewBox="0 0 640 210" width="640" role="img" aria-label="Một lưới khoảng 1,000 ô vuông nhỏ, mỗi ô là một báo động. Chín ô cam nằm rải rác giữa các ô xám là báo động thật.">
<path style="fill:currentColor;fill-opacity:0.28" d="M20.0,16.0h6v6h-6z M29.2,16.0h6v6h-6z M38.4,16.0h6v6h-6z M47.6,16.0h6v6h-6z M56.8,16.0h6v6h-6z M66.0,16.0h6v6h-6z M75.2,16.0h6v6h-6z M84.4,16.0h6v6h-6z M93.6,16.0h6v6h-6z M102.8,16.0h6v6h-6z M112.0,16.0h6v6h-6z M121.2,16.0h6v6h-6z M130.4,16.0h6v6h-6z M139.6,16.0h6v6h-6z M148.8,16.0h6v6h-6z M158.0,16.0h6v6h-6z M167.2,16.0h6v6h-6z M176.4,16.0h6v6h-6z M185.6,16.0h6v6h-6z M194.8,16.0h6v6h-6z M204.0,16.0h6v6h-6z M213.2,16.0h6v6h-6z M222.4,16.0h6v6h-6z M231.6,16.0h6v6h-6z M240.8,16.0h6v6h-6z M250.0,16.0h6v6h-6z M259.2,16.0h6v6h-6z M268.4,16.0h6v6h-6z M277.6,16.0h6v6h-6z M286.8,16.0h6v6h-6z M296.0,16.0h6v6h-6z M305.2,16.0h6v6h-6z M314.4,16.0h6v6h-6z M323.6,16.0h6v6h-6z M332.8,16.0h6v6h-6z M342.0,16.0h6v6h-6z M351.2,16.0h6v6h-6z M360.4,16.0h6v6h-6z M369.6,16.0h6v6h-6z M378.8,16.0h6v6h-6z M388.0,16.0h6v6h-6z M397.2,16.0h6v6h-6z M406.4,16.0h6v6h-6z M415.6,16.0h6v6h-6z M424.8,16.0h6v6h-6z M434.0,16.0h6v6h-6z M443.2,16.0h6v6h-6z M452.4,16.0h6v6h-6z M461.6,16.0h6v6h-6z M470.8,16.0h6v6h-6z M20.0,25.2h6v6h-6z M29.2,25.2h6v6h-6z M38.4,25.2h6v6h-6z M47.6,25.2h6v6h-6z M56.8,25.2h6v6h-6z M66.0,25.2h6v6h-6z M75.2,25.2h6v6h-6z M84.4,25.2h6v6h-6z M93.6,25.2h6v6h-6z M102.8,25.2h6v6h-6z M112.0,25.2h6v6h-6z M121.2,25.2h6v6h-6z M130.4,25.2h6v6h-6z M139.6,25.2h6v6h-6z M148.8,25.2h6v6h-6z M158.0,25.2h6v6h-6z M167.2,25.2h6v6h-6z M176.4,25.2h6v6h-6z M185.6,25.2h6v6h-6z M194.8,25.2h6v6h-6z M204.0,25.2h6v6h-6z M213.2,25.2h6v6h-6z M222.4,25.2h6v6h-6z M231.6,25.2h6v6h-6z M240.8,25.2h6v6h-6z M250.0,25.2h6v6h-6z M259.2,25.2h6v6h-6z M268.4,25.2h6v6h-6z M277.6,25.2h6v6h-6z M286.8,25.2h6v6h-6z M296.0,25.2h6v6h-6z M305.2,25.2h6v6h-6z M314.4,25.2h6v6h-6z M323.6,25.2h6v6h-6z M332.8,25.2h6v6h-6z M342.0,25.2h6v6h-6z M351.2,25.2h6v6h-6z M360.4,25.2h6v6h-6z M369.6,25.2h6v6h-6z M378.8,25.2h6v6h-6z M388.0,25.2h6v6h-6z M406.4,25.2h6v6h-6z M415.6,25.2h6v6h-6z M424.8,25.2h6v6h-6z M434.0,25.2h6v6h-6z M443.2,25.2h6v6h-6z M452.4,25.2h6v6h-6z M461.6,25.2h6v6h-6z M470.8,25.2h6v6h-6z M20.0,34.4h6v6h-6z M29.2,34.4h6v6h-6z M38.4,34.4h6v6h-6z M47.6,34.4h6v6h-6z M56.8,34.4h6v6h-6z M66.0,34.4h6v6h-6z M75.2,34.4h6v6h-6z M84.4,34.4h6v6h-6z M93.6,34.4h6v6h-6z M102.8,34.4h6v6h-6z M112.0,34.4h6v6h-6z M121.2,34.4h6v6h-6z M130.4,34.4h6v6h-6z M139.6,34.4h6v6h-6z M148.8,34.4h6v6h-6z M158.0,34.4h6v6h-6z M167.2,34.4h6v6h-6z M176.4,34.4h6v6h-6z M185.6,34.4h6v6h-6z M194.8,34.4h6v6h-6z M204.0,34.4h6v6h-6z M213.2,34.4h6v6h-6z M222.4,34.4h6v6h-6z M231.6,34.4h6v6h-6z M240.8,34.4h6v6h-6z M250.0,34.4h6v6h-6z M259.2,34.4h6v6h-6z M268.4,34.4h6v6h-6z M277.6,34.4h6v6h-6z M286.8,34.4h6v6h-6z M296.0,34.4h6v6h-6z M305.2,34.4h6v6h-6z M314.4,34.4h6v6h-6z M323.6,34.4h6v6h-6z M332.8,34.4h6v6h-6z M342.0,34.4h6v6h-6z M351.2,34.4h6v6h-6z M360.4,34.4h6v6h-6z M369.6,34.4h6v6h-6z M378.8,34.4h6v6h-6z M388.0,34.4h6v6h-6z M397.2,34.4h6v6h-6z M406.4,34.4h6v6h-6z M415.6,34.4h6v6h-6z M424.8,34.4h6v6h-6z M434.0,34.4h6v6h-6z M443.2,34.4h6v6h-6z M452.4,34.4h6v6h-6z M461.6,34.4h6v6h-6z M470.8,34.4h6v6h-6z M20.0,43.6h6v6h-6z M29.2,43.6h6v6h-6z M38.4,43.6h6v6h-6z M47.6,43.6h6v6h-6z M56.8,43.6h6v6h-6z M66.0,43.6h6v6h-6z M75.2,43.6h6v6h-6z M93.6,43.6h6v6h-6z M102.8,43.6h6v6h-6z M112.0,43.6h6v6h-6z M121.2,43.6h6v6h-6z M130.4,43.6h6v6h-6z M139.6,43.6h6v6h-6z M148.8,43.6h6v6h-6z M158.0,43.6h6v6h-6z M167.2,43.6h6v6h-6z M176.4,43.6h6v6h-6z M185.6,43.6h6v6h-6z M194.8,43.6h6v6h-6z M204.0,43.6h6v6h-6z M213.2,43.6h6v6h-6z M222.4,43.6h6v6h-6z M231.6,43.6h6v6h-6z M240.8,43.6h6v6h-6z M250.0,43.6h6v6h-6z M259.2,43.6h6v6h-6z M268.4,43.6h6v6h-6z M277.6,43.6h6v6h-6z M286.8,43.6h6v6h-6z M296.0,43.6h6v6h-6z M305.2,43.6h6v6h-6z M314.4,43.6h6v6h-6z M323.6,43.6h6v6h-6z M332.8,43.6h6v6h-6z M342.0,43.6h6v6h-6z M351.2,43.6h6v6h-6z M360.4,43.6h6v6h-6z M369.6,43.6h6v6h-6z M378.8,43.6h6v6h-6z M388.0,43.6h6v6h-6z M397.2,43.6h6v6h-6z M406.4,43.6h6v6h-6z M415.6,43.6h6v6h-6z M424.8,43.6h6v6h-6z M434.0,43.6h6v6h-6z M443.2,43.6h6v6h-6z M452.4,43.6h6v6h-6z M461.6,43.6h6v6h-6z M470.8,43.6h6v6h-6z M20.0,52.8h6v6h-6z M29.2,52.8h6v6h-6z M38.4,52.8h6v6h-6z M47.6,52.8h6v6h-6z M56.8,52.8h6v6h-6z M66.0,52.8h6v6h-6z M75.2,52.8h6v6h-6z M84.4,52.8h6v6h-6z M93.6,52.8h6v6h-6z M102.8,52.8h6v6h-6z M112.0,52.8h6v6h-6z M121.2,52.8h6v6h-6z M130.4,52.8h6v6h-6z M139.6,52.8h6v6h-6z M148.8,52.8h6v6h-6z M158.0,52.8h6v6h-6z M167.2,52.8h6v6h-6z M176.4,52.8h6v6h-6z M185.6,52.8h6v6h-6z M194.8,52.8h6v6h-6z M204.0,52.8h6v6h-6z M213.2,52.8h6v6h-6z M222.4,52.8h6v6h-6z M231.6,52.8h6v6h-6z M240.8,52.8h6v6h-6z M250.0,52.8h6v6h-6z M259.2,52.8h6v6h-6z M277.6,52.8h6v6h-6z M286.8,52.8h6v6h-6z M296.0,52.8h6v6h-6z M305.2,52.8h6v6h-6z M314.4,52.8h6v6h-6z M323.6,52.8h6v6h-6z M332.8,52.8h6v6h-6z M342.0,52.8h6v6h-6z M351.2,52.8h6v6h-6z M360.4,52.8h6v6h-6z M369.6,52.8h6v6h-6z M378.8,52.8h6v6h-6z M388.0,52.8h6v6h-6z M397.2,52.8h6v6h-6z M406.4,52.8h6v6h-6z M415.6,52.8h6v6h-6z M424.8,52.8h6v6h-6z M434.0,52.8h6v6h-6z M443.2,52.8h6v6h-6z M452.4,52.8h6v6h-6z M461.6,52.8h6v6h-6z M470.8,52.8h6v6h-6z M20.0,62.0h6v6h-6z M29.2,62.0h6v6h-6z M38.4,62.0h6v6h-6z M47.6,62.0h6v6h-6z M56.8,62.0h6v6h-6z M66.0,62.0h6v6h-6z M75.2,62.0h6v6h-6z M84.4,62.0h6v6h-6z M93.6,62.0h6v6h-6z M102.8,62.0h6v6h-6z M112.0,62.0h6v6h-6z M121.2,62.0h6v6h-6z M130.4,62.0h6v6h-6z M139.6,62.0h6v6h-6z M148.8,62.0h6v6h-6z M158.0,62.0h6v6h-6z M167.2,62.0h6v6h-6z M176.4,62.0h6v6h-6z M185.6,62.0h6v6h-6z M194.8,62.0h6v6h-6z M204.0,62.0h6v6h-6z M213.2,62.0h6v6h-6z M222.4,62.0h6v6h-6z M231.6,62.0h6v6h-6z M240.8,62.0h6v6h-6z M250.0,62.0h6v6h-6z M259.2,62.0h6v6h-6z M268.4,62.0h6v6h-6z M277.6,62.0h6v6h-6z M286.8,62.0h6v6h-6z M296.0,62.0h6v6h-6z M305.2,62.0h6v6h-6z M314.4,62.0h6v6h-6z M323.6,62.0h6v6h-6z M332.8,62.0h6v6h-6z M342.0,62.0h6v6h-6z M351.2,62.0h6v6h-6z M360.4,62.0h6v6h-6z M369.6,62.0h6v6h-6z M378.8,62.0h6v6h-6z M388.0,62.0h6v6h-6z M397.2,62.0h6v6h-6z M406.4,62.0h6v6h-6z M415.6,62.0h6v6h-6z M424.8,62.0h6v6h-6z M434.0,62.0h6v6h-6z M443.2,62.0h6v6h-6z M452.4,62.0h6v6h-6z M461.6,62.0h6v6h-6z M470.8,62.0h6v6h-6z M20.0,71.2h6v6h-6z M29.2,71.2h6v6h-6z M38.4,71.2h6v6h-6z M47.6,71.2h6v6h-6z M56.8,71.2h6v6h-6z M66.0,71.2h6v6h-6z M75.2,71.2h6v6h-6z M84.4,71.2h6v6h-6z M93.6,71.2h6v6h-6z M102.8,71.2h6v6h-6z M112.0,71.2h6v6h-6z M121.2,71.2h6v6h-6z M130.4,71.2h6v6h-6z M139.6,71.2h6v6h-6z M148.8,71.2h6v6h-6z M158.0,71.2h6v6h-6z M167.2,71.2h6v6h-6z M176.4,71.2h6v6h-6z M185.6,71.2h6v6h-6z M194.8,71.2h6v6h-6z M204.0,71.2h6v6h-6z M213.2,71.2h6v6h-6z M222.4,71.2h6v6h-6z M231.6,71.2h6v6h-6z M240.8,71.2h6v6h-6z M250.0,71.2h6v6h-6z M259.2,71.2h6v6h-6z M268.4,71.2h6v6h-6z M277.6,71.2h6v6h-6z M286.8,71.2h6v6h-6z M296.0,71.2h6v6h-6z M305.2,71.2h6v6h-6z M314.4,71.2h6v6h-6z M323.6,71.2h6v6h-6z M332.8,71.2h6v6h-6z M342.0,71.2h6v6h-6z M351.2,71.2h6v6h-6z M360.4,71.2h6v6h-6z M369.6,71.2h6v6h-6z M378.8,71.2h6v6h-6z M388.0,71.2h6v6h-6z M397.2,71.2h6v6h-6z M406.4,71.2h6v6h-6z M415.6,71.2h6v6h-6z M424.8,71.2h6v6h-6z M434.0,71.2h6v6h-6z M443.2,71.2h6v6h-6z M452.4,71.2h6v6h-6z M461.6,71.2h6v6h-6z M470.8,71.2h6v6h-6z M20.0,80.4h6v6h-6z M29.2,80.4h6v6h-6z M38.4,80.4h6v6h-6z M47.6,80.4h6v6h-6z M56.8,80.4h6v6h-6z M66.0,80.4h6v6h-6z M75.2,80.4h6v6h-6z M84.4,80.4h6v6h-6z M93.6,80.4h6v6h-6z M102.8,80.4h6v6h-6z M112.0,80.4h6v6h-6z M121.2,80.4h6v6h-6z M130.4,80.4h6v6h-6z M139.6,80.4h6v6h-6z M148.8,80.4h6v6h-6z M158.0,80.4h6v6h-6z M167.2,80.4h6v6h-6z M176.4,80.4h6v6h-6z M185.6,80.4h6v6h-6z M194.8,80.4h6v6h-6z M204.0,80.4h6v6h-6z M213.2,80.4h6v6h-6z M222.4,80.4h6v6h-6z M231.6,80.4h6v6h-6z M240.8,80.4h6v6h-6z M250.0,80.4h6v6h-6z M259.2,80.4h6v6h-6z M268.4,80.4h6v6h-6z M277.6,80.4h6v6h-6z M286.8,80.4h6v6h-6z M296.0,80.4h6v6h-6z M305.2,80.4h6v6h-6z M314.4,80.4h6v6h-6z M323.6,80.4h6v6h-6z M332.8,80.4h6v6h-6z M342.0,80.4h6v6h-6z M351.2,80.4h6v6h-6z M360.4,80.4h6v6h-6z M369.6,80.4h6v6h-6z M378.8,80.4h6v6h-6z M388.0,80.4h6v6h-6z M397.2,80.4h6v6h-6z M406.4,80.4h6v6h-6z M415.6,80.4h6v6h-6z M424.8,80.4h6v6h-6z M434.0,80.4h6v6h-6z M443.2,80.4h6v6h-6z M452.4,80.4h6v6h-6z M470.8,80.4h6v6h-6z M20.0,89.6h6v6h-6z M29.2,89.6h6v6h-6z M38.4,89.6h6v6h-6z M47.6,89.6h6v6h-6z M56.8,89.6h6v6h-6z M66.0,89.6h6v6h-6z M75.2,89.6h6v6h-6z M84.4,89.6h6v6h-6z M93.6,89.6h6v6h-6z M102.8,89.6h6v6h-6z M112.0,89.6h6v6h-6z M121.2,89.6h6v6h-6z M130.4,89.6h6v6h-6z M139.6,89.6h6v6h-6z M148.8,89.6h6v6h-6z M158.0,89.6h6v6h-6z M167.2,89.6h6v6h-6z M176.4,89.6h6v6h-6z M185.6,89.6h6v6h-6z M194.8,89.6h6v6h-6z M204.0,89.6h6v6h-6z M213.2,89.6h6v6h-6z M222.4,89.6h6v6h-6z M231.6,89.6h6v6h-6z M240.8,89.6h6v6h-6z M250.0,89.6h6v6h-6z M259.2,89.6h6v6h-6z M268.4,89.6h6v6h-6z M277.6,89.6h6v6h-6z M286.8,89.6h6v6h-6z M296.0,89.6h6v6h-6z M305.2,89.6h6v6h-6z M314.4,89.6h6v6h-6z M323.6,89.6h6v6h-6z M332.8,89.6h6v6h-6z M342.0,89.6h6v6h-6z M351.2,89.6h6v6h-6z M360.4,89.6h6v6h-6z M369.6,89.6h6v6h-6z M378.8,89.6h6v6h-6z M388.0,89.6h6v6h-6z M397.2,89.6h6v6h-6z M406.4,89.6h6v6h-6z M415.6,89.6h6v6h-6z M424.8,89.6h6v6h-6z M434.0,89.6h6v6h-6z M443.2,89.6h6v6h-6z M452.4,89.6h6v6h-6z M461.6,89.6h6v6h-6z M470.8,89.6h6v6h-6z M20.0,98.8h6v6h-6z M29.2,98.8h6v6h-6z M38.4,98.8h6v6h-6z M47.6,98.8h6v6h-6z M56.8,98.8h6v6h-6z M66.0,98.8h6v6h-6z M75.2,98.8h6v6h-6z M84.4,98.8h6v6h-6z M93.6,98.8h6v6h-6z M102.8,98.8h6v6h-6z M112.0,98.8h6v6h-6z M121.2,98.8h6v6h-6z M130.4,98.8h6v6h-6z M139.6,98.8h6v6h-6z M148.8,98.8h6v6h-6z M158.0,98.8h6v6h-6z M167.2,98.8h6v6h-6z M176.4,98.8h6v6h-6z M185.6,98.8h6v6h-6z M194.8,98.8h6v6h-6z M204.0,98.8h6v6h-6z M213.2,98.8h6v6h-6z M231.6,98.8h6v6h-6z M240.8,98.8h6v6h-6z M250.0,98.8h6v6h-6z M259.2,98.8h6v6h-6z M268.4,98.8h6v6h-6z M277.6,98.8h6v6h-6z M286.8,98.8h6v6h-6z M296.0,98.8h6v6h-6z M305.2,98.8h6v6h-6z M314.4,98.8h6v6h-6z M323.6,98.8h6v6h-6z M332.8,98.8h6v6h-6z M342.0,98.8h6v6h-6z M351.2,98.8h6v6h-6z M360.4,98.8h6v6h-6z M369.6,98.8h6v6h-6z M378.8,98.8h6v6h-6z M388.0,98.8h6v6h-6z M397.2,98.8h6v6h-6z M406.4,98.8h6v6h-6z M415.6,98.8h6v6h-6z M424.8,98.8h6v6h-6z M434.0,98.8h6v6h-6z M443.2,98.8h6v6h-6z M452.4,98.8h6v6h-6z M461.6,98.8h6v6h-6z M470.8,98.8h6v6h-6z M20.0,108.0h6v6h-6z M29.2,108.0h6v6h-6z M38.4,108.0h6v6h-6z M56.8,108.0h6v6h-6z M66.0,108.0h6v6h-6z M75.2,108.0h6v6h-6z M84.4,108.0h6v6h-6z M93.6,108.0h6v6h-6z M102.8,108.0h6v6h-6z M112.0,108.0h6v6h-6z M121.2,108.0h6v6h-6z M130.4,108.0h6v6h-6z M139.6,108.0h6v6h-6z M148.8,108.0h6v6h-6z M158.0,108.0h6v6h-6z M167.2,108.0h6v6h-6z M176.4,108.0h6v6h-6z M185.6,108.0h6v6h-6z M194.8,108.0h6v6h-6z M204.0,108.0h6v6h-6z M213.2,108.0h6v6h-6z M222.4,108.0h6v6h-6z M231.6,108.0h6v6h-6z M240.8,108.0h6v6h-6z M250.0,108.0h6v6h-6z M259.2,108.0h6v6h-6z M268.4,108.0h6v6h-6z M277.6,108.0h6v6h-6z M286.8,108.0h6v6h-6z M296.0,108.0h6v6h-6z M305.2,108.0h6v6h-6z M314.4,108.0h6v6h-6z M323.6,108.0h6v6h-6z M332.8,108.0h6v6h-6z M342.0,108.0h6v6h-6z M351.2,108.0h6v6h-6z M360.4,108.0h6v6h-6z M369.6,108.0h6v6h-6z M378.8,108.0h6v6h-6z M388.0,108.0h6v6h-6z M397.2,108.0h6v6h-6z M406.4,108.0h6v6h-6z M415.6,108.0h6v6h-6z M424.8,108.0h6v6h-6z M434.0,108.0h6v6h-6z M443.2,108.0h6v6h-6z M452.4,108.0h6v6h-6z M461.6,108.0h6v6h-6z M470.8,108.0h6v6h-6z M20.0,117.2h6v6h-6z M29.2,117.2h6v6h-6z M38.4,117.2h6v6h-6z M47.6,117.2h6v6h-6z M56.8,117.2h6v6h-6z M66.0,117.2h6v6h-6z M75.2,117.2h6v6h-6z M84.4,117.2h6v6h-6z M93.6,117.2h6v6h-6z M102.8,117.2h6v6h-6z M112.0,117.2h6v6h-6z M121.2,117.2h6v6h-6z M130.4,117.2h6v6h-6z M139.6,117.2h6v6h-6z M148.8,117.2h6v6h-6z M158.0,117.2h6v6h-6z M167.2,117.2h6v6h-6z M176.4,117.2h6v6h-6z M185.6,117.2h6v6h-6z M194.8,117.2h6v6h-6z M204.0,117.2h6v6h-6z M213.2,117.2h6v6h-6z M222.4,117.2h6v6h-6z M231.6,117.2h6v6h-6z M240.8,117.2h6v6h-6z M250.0,117.2h6v6h-6z M259.2,117.2h6v6h-6z M268.4,117.2h6v6h-6z M277.6,117.2h6v6h-6z M286.8,117.2h6v6h-6z M296.0,117.2h6v6h-6z M305.2,117.2h6v6h-6z M314.4,117.2h6v6h-6z M323.6,117.2h6v6h-6z M332.8,117.2h6v6h-6z M342.0,117.2h6v6h-6z M351.2,117.2h6v6h-6z M360.4,117.2h6v6h-6z M369.6,117.2h6v6h-6z M378.8,117.2h6v6h-6z M388.0,117.2h6v6h-6z M397.2,117.2h6v6h-6z M406.4,117.2h6v6h-6z M415.6,117.2h6v6h-6z M424.8,117.2h6v6h-6z M434.0,117.2h6v6h-6z M443.2,117.2h6v6h-6z M452.4,117.2h6v6h-6z M461.6,117.2h6v6h-6z M470.8,117.2h6v6h-6z M20.0,126.4h6v6h-6z M29.2,126.4h6v6h-6z M38.4,126.4h6v6h-6z M47.6,126.4h6v6h-6z M56.8,126.4h6v6h-6z M66.0,126.4h6v6h-6z M75.2,126.4h6v6h-6z M84.4,126.4h6v6h-6z M93.6,126.4h6v6h-6z M102.8,126.4h6v6h-6z M112.0,126.4h6v6h-6z M121.2,126.4h6v6h-6z M130.4,126.4h6v6h-6z M139.6,126.4h6v6h-6z M148.8,126.4h6v6h-6z M158.0,126.4h6v6h-6z M167.2,126.4h6v6h-6z M176.4,126.4h6v6h-6z M185.6,126.4h6v6h-6z M194.8,126.4h6v6h-6z M204.0,126.4h6v6h-6z M213.2,126.4h6v6h-6z M222.4,126.4h6v6h-6z M231.6,126.4h6v6h-6z M240.8,126.4h6v6h-6z M250.0,126.4h6v6h-6z M259.2,126.4h6v6h-6z M268.4,126.4h6v6h-6z M277.6,126.4h6v6h-6z M286.8,126.4h6v6h-6z M296.0,126.4h6v6h-6z M305.2,126.4h6v6h-6z M314.4,126.4h6v6h-6z M332.8,126.4h6v6h-6z M342.0,126.4h6v6h-6z M351.2,126.4h6v6h-6z M360.4,126.4h6v6h-6z M369.6,126.4h6v6h-6z M378.8,126.4h6v6h-6z M388.0,126.4h6v6h-6z M397.2,126.4h6v6h-6z M406.4,126.4h6v6h-6z M415.6,126.4h6v6h-6z M424.8,126.4h6v6h-6z M434.0,126.4h6v6h-6z M443.2,126.4h6v6h-6z M452.4,126.4h6v6h-6z M461.6,126.4h6v6h-6z M470.8,126.4h6v6h-6z M20.0,135.6h6v6h-6z M29.2,135.6h6v6h-6z M38.4,135.6h6v6h-6z M47.6,135.6h6v6h-6z M56.8,135.6h6v6h-6z M66.0,135.6h6v6h-6z M75.2,135.6h6v6h-6z M84.4,135.6h6v6h-6z M93.6,135.6h6v6h-6z M102.8,135.6h6v6h-6z M112.0,135.6h6v6h-6z M121.2,135.6h6v6h-6z M130.4,135.6h6v6h-6z M139.6,135.6h6v6h-6z M148.8,135.6h6v6h-6z M158.0,135.6h6v6h-6z M167.2,135.6h6v6h-6z M176.4,135.6h6v6h-6z M185.6,135.6h6v6h-6z M194.8,135.6h6v6h-6z M204.0,135.6h6v6h-6z M213.2,135.6h6v6h-6z M222.4,135.6h6v6h-6z M231.6,135.6h6v6h-6z M240.8,135.6h6v6h-6z M250.0,135.6h6v6h-6z M259.2,135.6h6v6h-6z M268.4,135.6h6v6h-6z M277.6,135.6h6v6h-6z M286.8,135.6h6v6h-6z M296.0,135.6h6v6h-6z M305.2,135.6h6v6h-6z M314.4,135.6h6v6h-6z M323.6,135.6h6v6h-6z M332.8,135.6h6v6h-6z M342.0,135.6h6v6h-6z M351.2,135.6h6v6h-6z M360.4,135.6h6v6h-6z M369.6,135.6h6v6h-6z M378.8,135.6h6v6h-6z M388.0,135.6h6v6h-6z M397.2,135.6h6v6h-6z M406.4,135.6h6v6h-6z M415.6,135.6h6v6h-6z M424.8,135.6h6v6h-6z M434.0,135.6h6v6h-6z M443.2,135.6h6v6h-6z M452.4,135.6h6v6h-6z M461.6,135.6h6v6h-6z M470.8,135.6h6v6h-6z M20.0,144.8h6v6h-6z M29.2,144.8h6v6h-6z M38.4,144.8h6v6h-6z M47.6,144.8h6v6h-6z M56.8,144.8h6v6h-6z M66.0,144.8h6v6h-6z M75.2,144.8h6v6h-6z M84.4,144.8h6v6h-6z M93.6,144.8h6v6h-6z M102.8,144.8h6v6h-6z M112.0,144.8h6v6h-6z M121.2,144.8h6v6h-6z M130.4,144.8h6v6h-6z M139.6,144.8h6v6h-6z M148.8,144.8h6v6h-6z M158.0,144.8h6v6h-6z M167.2,144.8h6v6h-6z M176.4,144.8h6v6h-6z M185.6,144.8h6v6h-6z M194.8,144.8h6v6h-6z M204.0,144.8h6v6h-6z M213.2,144.8h6v6h-6z M222.4,144.8h6v6h-6z M231.6,144.8h6v6h-6z M240.8,144.8h6v6h-6z M250.0,144.8h6v6h-6z M259.2,144.8h6v6h-6z M268.4,144.8h6v6h-6z M277.6,144.8h6v6h-6z M286.8,144.8h6v6h-6z M296.0,144.8h6v6h-6z M305.2,144.8h6v6h-6z M314.4,144.8h6v6h-6z M323.6,144.8h6v6h-6z M332.8,144.8h6v6h-6z M342.0,144.8h6v6h-6z M351.2,144.8h6v6h-6z M360.4,144.8h6v6h-6z M369.6,144.8h6v6h-6z M378.8,144.8h6v6h-6z M388.0,144.8h6v6h-6z M397.2,144.8h6v6h-6z M406.4,144.8h6v6h-6z M415.6,144.8h6v6h-6z M424.8,144.8h6v6h-6z M434.0,144.8h6v6h-6z M443.2,144.8h6v6h-6z M452.4,144.8h6v6h-6z M461.6,144.8h6v6h-6z M470.8,144.8h6v6h-6z M20.0,154.0h6v6h-6z M29.2,154.0h6v6h-6z M38.4,154.0h6v6h-6z M47.6,154.0h6v6h-6z M56.8,154.0h6v6h-6z M66.0,154.0h6v6h-6z M75.2,154.0h6v6h-6z M84.4,154.0h6v6h-6z M93.6,154.0h6v6h-6z M102.8,154.0h6v6h-6z M112.0,154.0h6v6h-6z M121.2,154.0h6v6h-6z M130.4,154.0h6v6h-6z M148.8,154.0h6v6h-6z M158.0,154.0h6v6h-6z M167.2,154.0h6v6h-6z M176.4,154.0h6v6h-6z M185.6,154.0h6v6h-6z M194.8,154.0h6v6h-6z M204.0,154.0h6v6h-6z M213.2,154.0h6v6h-6z M222.4,154.0h6v6h-6z M231.6,154.0h6v6h-6z M240.8,154.0h6v6h-6z M250.0,154.0h6v6h-6z M259.2,154.0h6v6h-6z M268.4,154.0h6v6h-6z M277.6,154.0h6v6h-6z M286.8,154.0h6v6h-6z M296.0,154.0h6v6h-6z M305.2,154.0h6v6h-6z M314.4,154.0h6v6h-6z M323.6,154.0h6v6h-6z M332.8,154.0h6v6h-6z M342.0,154.0h6v6h-6z M351.2,154.0h6v6h-6z M360.4,154.0h6v6h-6z M369.6,154.0h6v6h-6z M378.8,154.0h6v6h-6z M388.0,154.0h6v6h-6z M397.2,154.0h6v6h-6z M406.4,154.0h6v6h-6z M415.6,154.0h6v6h-6z M424.8,154.0h6v6h-6z M434.0,154.0h6v6h-6z M443.2,154.0h6v6h-6z M452.4,154.0h6v6h-6z M461.6,154.0h6v6h-6z M470.8,154.0h6v6h-6z M20.0,163.2h6v6h-6z M29.2,163.2h6v6h-6z M38.4,163.2h6v6h-6z M47.6,163.2h6v6h-6z M56.8,163.2h6v6h-6z M66.0,163.2h6v6h-6z M75.2,163.2h6v6h-6z M84.4,163.2h6v6h-6z M93.6,163.2h6v6h-6z M102.8,163.2h6v6h-6z M112.0,163.2h6v6h-6z M121.2,163.2h6v6h-6z M130.4,163.2h6v6h-6z M139.6,163.2h6v6h-6z M148.8,163.2h6v6h-6z M158.0,163.2h6v6h-6z M167.2,163.2h6v6h-6z M176.4,163.2h6v6h-6z M185.6,163.2h6v6h-6z M194.8,163.2h6v6h-6z M204.0,163.2h6v6h-6z M213.2,163.2h6v6h-6z M222.4,163.2h6v6h-6z M231.6,163.2h6v6h-6z M240.8,163.2h6v6h-6z M250.0,163.2h6v6h-6z M259.2,163.2h6v6h-6z M268.4,163.2h6v6h-6z M277.6,163.2h6v6h-6z M286.8,163.2h6v6h-6z M296.0,163.2h6v6h-6z M305.2,163.2h6v6h-6z M314.4,163.2h6v6h-6z M323.6,163.2h6v6h-6z M332.8,163.2h6v6h-6z M342.0,163.2h6v6h-6z M351.2,163.2h6v6h-6z M360.4,163.2h6v6h-6z M369.6,163.2h6v6h-6z M378.8,163.2h6v6h-6z M388.0,163.2h6v6h-6z M397.2,163.2h6v6h-6z M406.4,163.2h6v6h-6z M415.6,163.2h6v6h-6z M424.8,163.2h6v6h-6z M434.0,163.2h6v6h-6z M443.2,163.2h6v6h-6z M452.4,163.2h6v6h-6z M461.6,163.2h6v6h-6z M470.8,163.2h6v6h-6z M20.0,172.4h6v6h-6z M29.2,172.4h6v6h-6z M38.4,172.4h6v6h-6z M47.6,172.4h6v6h-6z M56.8,172.4h6v6h-6z M66.0,172.4h6v6h-6z M75.2,172.4h6v6h-6z M84.4,172.4h6v6h-6z M93.6,172.4h6v6h-6z M102.8,172.4h6v6h-6z M112.0,172.4h6v6h-6z M121.2,172.4h6v6h-6z M130.4,172.4h6v6h-6z M139.6,172.4h6v6h-6z M148.8,172.4h6v6h-6z M158.0,172.4h6v6h-6z M167.2,172.4h6v6h-6z M176.4,172.4h6v6h-6z M185.6,172.4h6v6h-6z M194.8,172.4h6v6h-6z M204.0,172.4h6v6h-6z M213.2,172.4h6v6h-6z M222.4,172.4h6v6h-6z M231.6,172.4h6v6h-6z M240.8,172.4h6v6h-6z M250.0,172.4h6v6h-6z M259.2,172.4h6v6h-6z M268.4,172.4h6v6h-6z M277.6,172.4h6v6h-6z M286.8,172.4h6v6h-6z M296.0,172.4h6v6h-6z M305.2,172.4h6v6h-6z M314.4,172.4h6v6h-6z M323.6,172.4h6v6h-6z M332.8,172.4h6v6h-6z M342.0,172.4h6v6h-6z M351.2,172.4h6v6h-6z M360.4,172.4h6v6h-6z M378.8,172.4h6v6h-6z M388.0,172.4h6v6h-6z M397.2,172.4h6v6h-6z M406.4,172.4h6v6h-6z M415.6,172.4h6v6h-6z M424.8,172.4h6v6h-6z M434.0,172.4h6v6h-6z M443.2,172.4h6v6h-6z M452.4,172.4h6v6h-6z M461.6,172.4h6v6h-6z M470.8,172.4h6v6h-6z M20.0,181.6h6v6h-6z M29.2,181.6h6v6h-6z M38.4,181.6h6v6h-6z M47.6,181.6h6v6h-6z M56.8,181.6h6v6h-6z M66.0,181.6h6v6h-6z M75.2,181.6h6v6h-6z M84.4,181.6h6v6h-6z M93.6,181.6h6v6h-6z M102.8,181.6h6v6h-6z M112.0,181.6h6v6h-6z M121.2,181.6h6v6h-6z M130.4,181.6h6v6h-6z M139.6,181.6h6v6h-6z M148.8,181.6h6v6h-6z M158.0,181.6h6v6h-6z M167.2,181.6h6v6h-6z M176.4,181.6h6v6h-6z M185.6,181.6h6v6h-6z M194.8,181.6h6v6h-6z M204.0,181.6h6v6h-6z M213.2,181.6h6v6h-6z M222.4,181.6h6v6h-6z M231.6,181.6h6v6h-6z M240.8,181.6h6v6h-6z M250.0,181.6h6v6h-6z M259.2,181.6h6v6h-6z M268.4,181.6h6v6h-6z M277.6,181.6h6v6h-6z M286.8,181.6h6v6h-6z M296.0,181.6h6v6h-6z M305.2,181.6h6v6h-6z M314.4,181.6h6v6h-6z M323.6,181.6h6v6h-6z M332.8,181.6h6v6h-6z M342.0,181.6h6v6h-6z M351.2,181.6h6v6h-6z M360.4,181.6h6v6h-6z M369.6,181.6h6v6h-6z M378.8,181.6h6v6h-6z M388.0,181.6h6v6h-6z M397.2,181.6h6v6h-6z M406.4,181.6h6v6h-6z M415.6,181.6h6v6h-6z M424.8,181.6h6v6h-6z M434.0,181.6h6v6h-6z M443.2,181.6h6v6h-6z M452.4,181.6h6v6h-6z M461.6,181.6h6v6h-6z M470.8,181.6h6v6h-6z M20.0,190.8h6v6h-6z M29.2,190.8h6v6h-6z M38.4,190.8h6v6h-6z M47.6,190.8h6v6h-6z M56.8,190.8h6v6h-6z M66.0,190.8h6v6h-6z M75.2,190.8h6v6h-6z M84.4,190.8h6v6h-6z M93.6,190.8h6v6h-6z M102.8,190.8h6v6h-6z M112.0,190.8h6v6h-6z M121.2,190.8h6v6h-6z M130.4,190.8h6v6h-6z M139.6,190.8h6v6h-6z M148.8,190.8h6v6h-6z M158.0,190.8h6v6h-6z M167.2,190.8h6v6h-6z M176.4,190.8h6v6h-6z M185.6,190.8h6v6h-6z M194.8,190.8h6v6h-6z M204.0,190.8h6v6h-6z M213.2,190.8h6v6h-6z M222.4,190.8h6v6h-6z M231.6,190.8h6v6h-6z M240.8,190.8h6v6h-6z M250.0,190.8h6v6h-6z M259.2,190.8h6v6h-6z M268.4,190.8h6v6h-6z M277.6,190.8h6v6h-6z M286.8,190.8h6v6h-6z M296.0,190.8h6v6h-6z M305.2,190.8h6v6h-6z M314.4,190.8h6v6h-6z M323.6,190.8h6v6h-6z M332.8,190.8h6v6h-6z M342.0,190.8h6v6h-6z M351.2,190.8h6v6h-6z M360.4,190.8h6v6h-6z M369.6,190.8h6v6h-6z M378.8,190.8h6v6h-6z M388.0,190.8h6v6h-6z M397.2,190.8h6v6h-6z M406.4,190.8h6v6h-6z M415.6,190.8h6v6h-6z M424.8,190.8h6v6h-6z M434.0,190.8h6v6h-6z M443.2,190.8h6v6h-6z M452.4,190.8h6v6h-6z M461.6,190.8h6v6h-6z M470.8,190.8h6v6h-6z"/>
<rect class="f2" x="46.4" y="106.8" width="8.4" height="8.4"/>
<rect class="f2" x="83.2" y="42.4" width="8.4" height="8.4"/>
<rect class="f2" x="138.4" y="152.8" width="8.4" height="8.4"/>
<rect class="f2" x="221.2" y="97.6" width="8.4" height="8.4"/>
<rect class="f2" x="267.2" y="51.6" width="8.4" height="8.4"/>
<rect class="f2" x="322.4" y="125.2" width="8.4" height="8.4"/>
<rect class="f2" x="368.4" y="171.2" width="8.4" height="8.4"/>
<rect class="f2" x="396.0" y="24.0" width="8.4" height="8.4"/>
<rect class="f2" x="460.4" y="79.2" width="8.4" height="8.4"/>
<text class="tb" style="fill:var(--f2)" x="496" y="60">9 báo động thật</text>
<text class="tb" x="496" y="96">khoảng 1,000</text>
<text class="t" x="496" y="113">báo động nhầm</text>
</svg>
<figcaption>Hình 10. Mỗi ô là một báo động phải có người đọc. Chưa tới 1 trên 100 là thật. (Tính từ các con số trong bài.)</figcaption>
</figure>

Đây là [[Bayes' Theorem|hiệu ứng tỉ lệ nền]]: khi một thứ hiếm, phần lớn báo động về nó là nhầm, dù bộ theo dõi tốt. Câu hỏi hữu ích không phải là "bộ theo dõi chính xác đến đâu?" mà là "với số lần kiểm tra ta đủ sức làm, ta bắt được bao nhiêu tác hại?"

**AI control** đặt câu hỏi này với giả định thận trọng nhất: cứ cho rằng mô hình *đang* chống lại ta. Greenblatt và cộng sự (2023) cho một mô hình mạnh nhưng không đáng tin viết chương trình và thỉnh thoảng giấu backdoor (cửa hậu), tức đoạn code làm chương trình chạy sai với một đầu vào bí mật. Một mô hình yếu hơn, đáng tin vì nó không đủ giỏi để tính chuyện tấn công, chấm xem mỗi chương trình đáng ngờ đến đâu. Chỉ 2% đáng ngờ nhất được một người kiểm tra.

<figure class="nb-fig">
<img src="/assets/img/notebook/ai-safety-control-testbed.png" alt="Hai sơ đồ. Khi dùng thật, một quy trình gửi bài toán tới GPT-4 không đáng tin, GPT-3.5 đáng tin và một người được mô phỏng, rồi đo độ hữu ích. Trong bài thử, GPT-4 bị thay bằng một chính sách tấn công, vẽ có sừng, và độ an toàn là xác suất không có backdoor nào được chèn." width="560" loading="lazy">
<figcaption>Hình 11. Cách kiểm tra. Trái: dùng bình thường, ta hỏi hệ thống hữu ích đến đâu. Phải: mô hình mạnh bị thay bằng một mô hình cố ý tấn công, và ta hỏi nó có thường đưa được gì lọt qua quy trình không. Quy trình (protocol) là các bước định sẵn cho biết ai kiểm tra cái gì. GPT-4 cũng đóng vai con người.
<span class="nb-credit">Nguồn: Greenblatt và cộng sự (2023), <a href="https://arxiv.org/abs/2312.06942">AI Control: Improving Safety Despite Intentional Subversion</a>. CC BY 4.0.</span></figcaption>
</figure>

<figure class="nb-fig">
<img src="/assets/img/notebook/ai-safety-trusted-monitoring.png" alt="Hai histogram của điểm đáng ngờ. Chương trình vô hại, màu xanh, tụ quanh âm 1. Chương trình có backdoor, màu cam, tụ quanh 3 tới 4. Hai nhóm chồng lên nhau trong khoảng 0 tới 5. Đường gạch ở khoảng 3.9 tách ra 2 phần trăm chương trình vô hại đáng ngờ nhất; hơn một nửa chương trình có backdoor nằm bên trái nó." width="520" loading="lazy">
<figcaption>Hình 12. Điểm đáng ngờ. Xanh: chương trình vô hại. Cam: chương trình có backdoor. Chỉ những gì nằm bên phải đường gạch được kiểm tra, nên nhiều backdoor bị bỏ sót.
<span class="nb-credit">Nguồn: Greenblatt et al. (2023), <a href="https://arxiv.org/abs/2312.06942">AI Control: Improving Safety Despite Intentional Subversion</a>, Fig. 4. CC BY 4.0.</span></figcaption>
</figure>

Dời đường gạch sang trái sẽ bắt được nhiều hơn, nhưng làm người duyệt ngập việc. Các tác giả tìm ra cách dùng phần giữa tốt hơn: thay những chương trình hơi đáng ngờ bằng lời giải của chính mô hình yếu, có thể kém hơn nhưng không giấu backdoor.

Cách này có kết quả. Không một backdoor nào lọt qua ở 83% số lần chạy, so với 62% khi chỉ kiểm tra 2% đáng ngờ nhất, và 15% khi dồn lượt kiểm tra vào 2% chương trình đầu tiên mà không xét độ đáng ngờ. Không cách nào cần biết mô hình mạnh có được align hay không.

## Điều này có nghĩa gì khi bạn xây dựng hệ thống {#what-this-means-when-you-build-something}

1. **Viết ra điều gì có thể hỏng**, và hỏng với ai, trước khi chọn lớp bảo vệ.
2. **Giữ một thước đo ngoài việc huấn luyện**, và đọc các cuộc trò chuyện thật, đừng chỉ nhìn điểm số.
3. **Chỉ cấp quyền vừa đủ cho công việc.** Xem [[LLM Agents and Tool Use#Sandboxes and permissions|sandbox và quyền hạn]].
4. **Kiểm tra cả hệ thống**, với prompt và công cụ thật, sau mỗi thay đổi.
5. **Để con người quyết định những việc không thể hoàn tác**, có log và một nút tắt.

Các chuyên gia bất đồng gay gắt về việc các hệ thống tương lai có thể nguy hiểm đến đâu; báo cáo năm 2026 nói thẳng điều này. Bạn không cần phân xử cuộc tranh luận đó để dùng danh sách trên, vì mục nào cũng đã có ích ngay hôm nay.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một chatbot hỗ trợ được huấn luyện để tối đa hóa tỉ lệ cuộc chat mà khách đánh dấu "đã giải quyết". Tỉ lệ tăng từ 70% lên 90%, còn số khiếu nại qua email tăng gấp đôi. Chuyện gì có thể đã xảy ra, và bạn nên đo cái gì?</summary>

"Đánh dấu đã giải quyết" là thước đo thay thế. Bot có thể đã học cách ép khách bấm nút, hoặc hứa những điều không bao giờ xảy ra. Một thước đo không dùng để huấn luyện sẽ cho thấy điều đó: khách có quay lại với cùng vấn đề trong vòng một tuần không, hoặc cho người đọc một mẫu ngẫu nhiên các cuộc chat.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Bạn chạy 600 bài kiểm tra an toàn và không thấy lỗi nào. Tỉ lệ lỗi cao nhất vẫn còn hợp lý (ở mức 95%) là bao nhiêu, và bạn đang giả định điều gì?</summary>

Theo quy tắc số ba, khoảng $$3/600 = 0.5\%$$: nếu tỉ lệ cao hơn, 600 bài kiểm tra đã cho thấy lỗi trong ít nhất 95% số lần. Bạn giả định rằng bài kiểm tra giống với việc dùng thật và mô hình cư xử như nhau khi bị kiểm tra. Nếu nó nhận ra bài kiểm tra, con số này nói rất ít về việc dùng thật.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Một bộ theo dõi đọc chain-of-thought của mô hình và bắt được 80% số lần gian lận. Đồng nghiệp đề nghị đưa điểm của bộ theo dõi vào phần thưởng. Bạn nói gì?</summary>

Lúc đầu trông sẽ rất ổn, nhưng áp lực mạnh dạy mô hình gian lận mà không viết ra. Bạn mất bộ theo dõi mà vẫn còn gian lận. Hãy dùng bộ theo dõi để tìm và vá lỗ hổng, và giữ nó ngoài phần thưởng.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Một bộ theo dõi bắt được 95% hành động có hại và báo nhầm 0.5% hành động vô hại. Agent thực hiện 20,000 hành động, trong đó 4 hành động có hại. Bạn dự đoán có bao nhiêu báo động, và bao nhiêu phần là thật?</summary>

Khoảng $$0.95 \times 4 \approx 4$$ báo động thật và $$0.005 \times 20{,}000 = 100$$ báo động nhầm: chừng 104 báo động, trong đó $$4/104 \approx 4\%$$ là thật. Hãy tính trước việc có người đọc 100 báo động, hoặc thêm một cách kiểm tra thứ hai, khác loại, cho các trường hợp bị đánh dấu.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Một agent thất bại vì không mở được file, và nó báo lại trung thực. Đây có phải là vấn đề an toàn cùng loại với một agent bịa ra nội dung của file không?</summary>

Không. Trường hợp đầu là thiếu năng lực, và ai cũng thấy được nên có thể sửa. Trường hợp sau che giấu thất bại: người dùng hành động dựa trên thông tin sai. Thất bại một cách trung thực là điều bạn muốn hệ thống làm giỏi.
</details>

## Tìm hiểu thêm {#learn-more}

- [International AI Safety Report 2026](https://arxiv.org/abs/2602.21012) — cái nhìn tổng quan rộng và cân bằng. Mỗi phần mở đầu bằng một trang ý chính; ba loại rủi ro và hiện trạng bằng chứng trong bài này lấy từ đó.
- [CS120: Introduction to AI Safety](https://web.stanford.edu/class/cs120/) (Stanford) — một môn học có danh sách bài đọc công khai.
- Amodei et al. (2016), [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565) — bài báo biến một nỗi lo mơ hồ thành các câu hỏi nghiên cứu; đến giờ vẫn dễ đọc.
- Thước đo thay thế: [Pan và cộng sự (2022)](https://arxiv.org/abs/2201.03544) về việc agent giỏi hơn gian lận nhiều hơn, OpenAI về [cuộc đua thuyền](https://openai.com/index/faulty-reward-functions/), [Gao et al. (2022)](https://arxiv.org/abs/2210.10760) về tối ưu quá mức, [Langosco et al. (2022)](https://arxiv.org/abs/2105.14111) về goal misgeneralization.
- Hành vi: [Sharma et al. (2023)](https://arxiv.org/abs/2310.13548) và [lời giải thích của OpenAI](https://openai.com/index/sycophancy-in-gpt-4o/) về sycophancy; [Betley et al. (2025)](https://arxiv.org/abs/2502.17424) về emergent misalignment và [MacDiarmid và cộng sự (2025)](https://arxiv.org/abs/2511.18397) về việc thói gian lận lan rộng.
- Hành vi che giấu: [Greenblatt et al. (2024)](https://arxiv.org/abs/2412.14093), [Meinke et al. (2024)](https://arxiv.org/abs/2412.04984), và [Hopman et al. (2026)](https://arxiv.org/abs/2603.01608) về việc nó thật sự xảy ra thường xuyên đến đâu.
- Giám sát: [Bai et al. (2022)](https://arxiv.org/abs/2212.08073), [Khan et al. (2024)](https://arxiv.org/abs/2402.06782), [Burns et al. (2023)](https://arxiv.org/abs/2312.09390).
- Kiểm tra và kiểm soát: [Marks et al. (2025)](https://arxiv.org/abs/2503.10965), [Schoen et al. (2025)](https://arxiv.org/abs/2509.15541), [Greenblatt et al. (2023)](https://arxiv.org/abs/2312.06942).
- Đọc chain-of-thought: [Korbak et al. (2025)](https://arxiv.org/abs/2507.11473), [Baker et al. (2025)](https://arxiv.org/abs/2503.11926).
