---
title: Benchmarks
subtitle: "Đo gì, đo thế nào, và khi nào thì hết dùng được"
updated: 2027-01-02
order: 4
tags: [evaluation, data-reliability]
aliases: [Benchmark, Benchmarking, Leaderboards, Construct Validity]
---

> **Vì sao quan trọng?** Benchmark là một bộ bài cố định với một cách chấm cố định, để những người chưa từng gặp nhau có thể so sánh mô hình của họ. Một vài benchmark như thế, chẳng hạn ImageNet cho ảnh, trong nhiều năm đã quyết định ý tưởng nào trong machine learning được đi theo. Nhưng điểm số trả lời một câu hỏi hẹp, "giải được bao nhiêu trong số *những* bài này?", còn người ta đọc nó như câu trả lời cho một câu hỏi rộng, "mô hình này giỏi toán đến đâu?" Bài này giải thích vì sao hai câu trả lời đó có thể khác nhau: benchmark thật ra đo gì, làm một benchmark tử tế thế nào, vì sao điểm cao nhất có một phần là may mắn, và khi nào một benchmark đã hết dùng được.

**Cần biết trước:** [[Evaluation Metrics]] · [[Train, Validation and Test Sets]] · [[Data Quality]] · [[Annotation and Human Evaluation]]<br>**Đọc tiếp:** [[Evaluating LLMs]] · [[Evaluating Prediction Models in Practice]] · [[Choosing an Open Model]] · [[Experiments and Statistics]]
{: .nb-path}

## Nó có đo đúng điều nó nói không? {#does-it-measure-what-it-says}

Hãy lấy GSM8K, một bộ bài toán đố bậc phổ thông rất quen thuộc. Điểm là tỉ lệ bài có con số cuối cùng đúng. Một mô hình đạt điểm cao. Vậy nó có biết suy luận với con số không? Mirzadeh và cộng sự (2024) thay đổi một chút: họ thêm một câu nghe có vẻ liên quan nhưng thật ra không. Đây là một bài cùng kiểu, viết riêng cho bài này:

> Mai hái 12 quả lê hôm thứ hai và 7 quả hôm thứ ba. *Năm quả trong số đó hơi nhỏ hơn những quả khác.* Mai có bao nhiêu quả lê?

Đáp án vẫn là $$12 + 7 = 19$$, vì quả lê nhỏ vẫn là quả lê. Nhưng trong những bài như vậy, ngay cả các mô hình mạnh năm 2024 cũng đem trừ đi năm quả, ở đây sẽ ra 14. Độ chính xác giảm ở mọi mô hình được thử. Mức giảm lớn nhất, khoảng 65 điểm phần trăm, là ở một mô hình nhỏ: nó giải được 84% số bài gốc nhưng chỉ 18% số bài đã sửa. Điểm cao trước đó có đo một thứ có thật, là giải những bài *được viết theo cách thường gặp*. Nó không đo điều mà người đọc tưởng, tức khả năng suy luận với mọi bài cùng độ khó.

Đây là câu hỏi về **construct validity** (tính giá trị của phép đo). *Construct* là thứ ta quan tâm mà không nhìn thấy trực tiếp, như "suy luận" hay "an toàn". Bài kiểm tra chỉ là vật thay thế. Lập luận về tính giá trị nêu lý do vì sao điểm cao trong bài kiểm tra có nghĩa là có nhiều construct đó. Với GSM8K, nó phải nói được vì sao giải những bài này cho thấy khả năng suy luận chứ không phải sự quen thuộc với cách viết thường gặp. Lập luận như vậy có thường được viết ra không?

<figure class="nb-fig">
<img src="/assets/img/notebook/benchmarks-validity-review.png" alt="Sơ đồ dòng chảy của 445 benchmark qua năm bước. Định nghĩa hiện tượng: được đồng thuận rộng 40.9 phần trăm, còn tranh cãi 37.4, không định nghĩa 21.7. Lấy mẫu tiện tay: không 60.7, một phần 27.0, hoàn toàn 12.3. Nguồn bài: không dùng lại 51.9, dùng lại một phần 38.2, chỉ dùng lại 9.9. Kiểm định thống kê: có 16.0, không 84.0. Tính giá trị: có bàn 53.4, không bàn 46.6." width="640" loading="lazy">
<figcaption>Hình 1. 445 benchmark cho LLM, do 29 người đọc và đánh giá. Mỗi cột là một câu hỏi về cách benchmark được làm ra. Hơn một phần năm (21.7%) không hề định nghĩa mình đang đo cái gì, và chỉ 16% dùng kiểm định thống kê để so sánh các mô hình. Cột 2 hỏi xem câu hỏi có được lấy từ những gì dễ kiếm hay không (giải thích ở dưới).
<span class="nb-credit">Nguồn: Bean và cộng sự (2025), <a href="https://arxiv.org/abs/2511.04703">Measuring what Matters: Construct Validity in Large Language Model Benchmarks</a>. CC BY 4.0.</span></figcaption>
</figure>

Ba phép thử nhanh cho một benchmark bạn gặp:

- **Có qua được bằng đường sai không?** Nếu câu hỏi nói về ảnh, hãy giấu bức ảnh. Nếu là câu trắc nghiệm, hãy chỉ cho xem các lựa chọn. Nếu mô hình vẫn đạt điểm cao hơn hẳn đoán bừa, thì có thể suy ra đáp án mà không cần làm bài.
- **Điểm có còn đứng vững sau một thay đổi vô hại không?** Đổi tên người, đổi con số hay thứ tự các lựa chọn. Nếu điểm giảm, thì một phần điểm đó chỉ đo việc mô hình quen với cách viết gốc đến đâu.
- **Nó có khớp với điều gì đó ở bên ngoài không?** Một bài đo "năng lực lập trình" nên xếp hạng các mô hình gần giống lập trình viên sau một tháng dùng chúng.

## Một benchmark được làm ra thế nào {#how-a-benchmark-is-made}

<figure class="nb-fig">
<img src="/assets/img/notebook/benchmarks-lifecycle.png" alt="Năm mũi tên màu nối nhau. Thiết kế: xác định mục đích, phạm vi và cấu trúc. Thực hiện: thu thập, xử lý và gán nhãn dữ liệu, chống lộ đề. Viết tài liệu: mô tả bài và độ đo, giải thích quyết định và giới hạn. Bảo trì: xử lý lỗi, xem lại mức độ còn phù hợp. Nghỉ hưu: báo cho các bên, lưu trữ dữ liệu và đánh dấu đã nghỉ hưu." width="640" loading="lazy">
<figcaption>Hình 2. Vòng đời của một benchmark. Các tác giả chấm xem 24 benchmark làm theo các thực hành tốt đến đâu ở từng bước, và bước 2 bị điểm thấp nhất. Chẳng hạn, 17 trong 24 cái không có script giúp tái tạo kết quả một cách dễ dàng. Bước 5 không được chấm.
<span class="nb-credit">Nguồn: Reuel và cộng sự (2024), <a href="https://arxiv.org/abs/2411.12990">BetterBench: Assessing AI Benchmarks, Uncovering Issues, and Establishing Best Practices</a>. CC BY 4.0.</span></figcaption>
</figure>

**Thiết kế** bắt đầu bằng một câu: *điểm cao nghĩa là mô hình có thể ...* Một cách viết nốt là "trả lời câu hỏi của khách hàng về hóa đơn". Nếu không viết nổi hết câu này thì dừng lại ở đây. Sau đó hãy hỏi những việc như vậy xuất hiện ở đâu trong đời thật, ở đây là trong các tin nhắn khách hàng thật sự gửi, và lấy một mẫu ngẫu nhiên từ đó. Cách dễ là lấy thứ có sẵn, chẳng hạn đề thi. Đó gọi là *lấy mẫu tiện tay (convenience sampling)*. Rủi ro là đề thi chỉ có những gì hỏi được và chấm được trên giấy, có khi chẳng liên quan mấy đến công việc thật.

**Thực hiện** cần những đáp án đáng tin. Hãy để hai người trả lời độc lập mỗi câu, rồi xem từng chỗ họ không khớp: thường thì câu hỏi chưa rõ, chứ không phải người sai ([[Annotation and Human Evaluation]]). Sau đó đo ba điểm khác trên cùng những câu hỏi: điểm của đoán bừa, điểm của một quy tắc tầm thường như "luôn chọn đáp án dài nhất", và điểm của con người. Thiếu chúng thì không ai nói được 70% là tốt hay dở.

**Câu hỏi nào đáng giữ?** Chỉ những câu phân biệt được các mô hình.

<figure class="nb-fig">
<svg viewBox="0 0 640 188" width="640" role="img" aria-label="Một lưới gồm bốn mô hình và mười câu hỏi. Ô tô màu là câu giải được. Câu 1 đến 4 ai cũng giải được, câu 9 và 10 không ai giải được. Chỉ câu 5 đến 8 khác nhau giữa các mô hình. Điểm: 8, 7, 6 và 5 trên 10.">
<text class="ts tc" x="147" y="20">1</text>
<text class="ts tc" x="191" y="20">2</text>
<text class="ts tc" x="235" y="20">3</text>
<text class="ts tc" x="279" y="20">4</text>
<text class="ts tc" x="323" y="20">5</text>
<text class="ts tc" x="367" y="20">6</text>
<text class="ts tc" x="411" y="20">7</text>
<text class="ts tc" x="455" y="20">8</text>
<text class="ts tc" x="499" y="20">9</text>
<text class="ts tc" x="543" y="20">10</text>
<text class="ts" x="116" y="20" text-anchor="end">câu hỏi</text>
<text class="t" x="116" y="48" text-anchor="end">mô hình A</text>
<text class="tb" x="582" y="48">8/10</text>
<rect x="130" y="30" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="174" y="30" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="218" y="30" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="262" y="30" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="306" y="30" width="34" height="24" class="f1"/>
<rect x="350" y="30" width="34" height="24" class="f1"/>
<rect x="394" y="30" width="34" height="24" class="f1"/>
<rect x="438" y="30" width="34" height="24" class="f1"/>
<rect x="482" y="30" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<rect x="526" y="30" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<text class="t" x="116" y="78" text-anchor="end">mô hình B</text>
<text class="tb" x="582" y="78">7/10</text>
<rect x="130" y="60" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="174" y="60" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="218" y="60" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="262" y="60" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="306" y="60" width="34" height="24" class="f1"/>
<rect x="350" y="60" width="34" height="24" class="f1"/>
<rect x="394" y="60" width="34" height="24" class="f1"/>
<rect x="438" y="60" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<rect x="482" y="60" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<rect x="526" y="60" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<text class="t" x="116" y="108" text-anchor="end">mô hình C</text>
<text class="tb" x="582" y="108">6/10</text>
<rect x="130" y="90" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="174" y="90" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="218" y="90" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="262" y="90" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="306" y="90" width="34" height="24" class="f1"/>
<rect x="350" y="90" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<rect x="394" y="90" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<rect x="438" y="90" width="34" height="24" class="f1"/>
<rect x="482" y="90" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<rect x="526" y="90" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<text class="t" x="116" y="138" text-anchor="end">mô hình D</text>
<text class="tb" x="582" y="138">5/10</text>
<rect x="130" y="120" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="174" y="120" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="218" y="120" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="262" y="120" width="34" height="24" class="fm" style="fill:currentColor;fill-opacity:0.35"/>
<rect x="306" y="120" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<rect x="350" y="120" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<rect x="394" y="120" width="34" height="24" class="f1"/>
<rect x="438" y="120" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<rect x="482" y="120" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<rect x="526" y="120" width="34" height="24" class="cm" style="stroke-opacity:0.35"/>
<line class="cm" x1="130" y1="160" x2="296" y2="160"/>
<text class="ts tc" x="213" y="178">ai cũng giải được</text>
<line class="c1 thick" x1="306" y1="160" x2="472" y2="160"/>
<text class="tb tc" x="389" y="178">phân biệt được mô hình</text>
<line class="cm" x1="482" y1="160" x2="560" y2="160"/>
<text class="ts tc" x="521" y="178">không ai giải</text>
</svg>
<figcaption>Hình 3. Mười câu hỏi, bốn mô hình (kết quả tự đặt). Ô tô màu: giải được. Câu 1 đến 4 mô hình nào cũng giải được, câu 9 và 10 không mô hình nào giải được, nên cả bảng xếp hạng đến từ câu 5 đến 8.</figcaption>
</figure>

Benchmark này có mười câu, nhưng chỉ bốn câu giúp so sánh các mô hình này. Tương tự, nếu 900 trong 1,000 câu ai cũng giải được, thì việc so sánh chỉ dựa vào 100 câu còn lại, và may mắn đóng vai trò lớn như trong một bài kiểm tra chỉ có 100 câu. Vì vậy tuổi thọ của một benchmark có hạn: khi mô hình giỏi lên, từng câu một trở thành câu mà mô hình nào cũng giải được, như câu 1 đến 4 trong hình.

**Bảo trì và nghỉ hưu** là một phần của thiết kế. Hãy đánh số phiên bản cho benchmark, công bố các chỗ sửa, giữ bí mật một phần câu hỏi, và nói trước khi nào thì không nên dùng nó nữa.

## Điểm cao nhất có một phần là may mắn {#the-best-score-is-partly-luck}

Hãy tưởng tượng hai mươi phiên bản của một mô hình, tất cả giỏi *ngang nhau*: mỗi phiên bản giải được 80% của mọi câu hỏi có thể có. Bạn thử chúng trên cùng một benchmark và công bố phiên bản thắng. Bạn sẽ công bố điểm bao nhiêu?

<figure class="nb-fig">
<div class="nb-widget" data-widget="lucky" data-config='{"q": 3, "m": 20}'></div>
<figcaption>Thử xem: mỗi chấm là một phiên bản, và tất cả có cùng năng lực thật. Chấm cam là cái sẽ lên bảng xếp hạng. Bấm "thử lại": người thắng thay đổi, và hầu như luôn cao hơn sự thật. Sau đó hãy tăng số câu hỏi, hoặc giảm số phiên bản.</figcaption>
</figure>

**Tính tay.** Giả sử benchmark có $$n = 400$$ câu hỏi. 400 câu này chỉ là một mẫu trong mọi câu hỏi có thể có, nên một phiên bản có thể gặp may và đạt 82%, hoặc không may và đạt 77%. Khoảng cách điển hình so với 80% là sai số chuẩn:

$$
\sqrt{\frac{0.8 \times 0.2}{400}} = 0.02 ,
$$

tức là 2 điểm phần trăm. Điểm cao nhất trong 20 điểm như vậy vượt 80% bao nhiêu? Nếu các điểm tuân theo phân phối chuẩn và độc lập, điểm cao nhất trong 20 điểm trung bình nằm trên giá trị kỳ vọng 1.87 sai số chuẩn (một giá trị đã biết, có thể kiểm tra bằng mô phỏng). Vậy bạn công bố khoảng $$80 + 1.87 \times 2 \approx 83.7$$, và 3.7 điểm trong đó chỉ là may mắn. Đây là **lời nguyền của người thắng (winner's curse)**. Nó đến với bất kỳ ai thử nhiều thứ rồi báo cáo thứ tốt nhất, kể cả với prompt và [[Hyperparameter Tuning|siêu tham số]].

Đây không chỉ là thí nghiệm tưởng tượng. Trên một bảng xếp hạng công khai, người dùng xem hai câu trả lời rồi bình chọn câu tốt hơn, và các lượt bình chọn được đổi thành một điểm xếp hạng. Một công ty đã thử riêng tư 27 phiên bản ở đó trước một lần phát hành (Singh và cộng sự, 2025). Chỉ phiên bản họ chọn được công khai, nên người đọc không thể biết đã có bao nhiêu phiên bản được thử.

<figure class="nb-fig">
<img src="/assets/img/notebook/benchmarks-best-of-n.png" alt="Biểu đồ đường: điểm arena của phiên bản tốt nhất trong N phiên bản riêng tư. Các phiên bản khác nhau về chất lượng; điểm thật trung bình là 1200, vẽ bằng đường gạch. Điểm công bố tăng lên khoảng 1230 với 10 phiên bản, 1250 với 20 và 1260 với 50, có dải mờ xung quanh." width="560" loading="lazy">
<figcaption>Hình 4. Mô phỏng cách làm đó. Đường gạch là điểm trung bình thật của các phiên bản, đường xanh là điểm của phiên bản được công bố. Ở đây các phiên bản còn khác nhau về chất lượng thật, nên chỉ một phần mức tăng là may mắn. Với 50 phiên bản khác nhau về chất lượng, điểm được công bố cao hơn trung bình khoảng 60 điểm. Với 50 phiên bản giống hệt nhau, bài báo ước tính chỉ khoảng 18 điểm, và phần đó hoàn toàn là may mắn.
<span class="nb-credit">Nguồn: Singh và cộng sự (2025), <a href="https://arxiv.org/abs/2504.20879">The Leaderboard Illusion</a>. CC BY-SA 4.0.</span></figcaption>
</figure>

Cách chữa rất rẻ. Hãy nói bạn đã thử bao nhiêu phiên bản, và đo lại phiên bản thắng **một lần nữa trên những câu hỏi không tham gia vào việc chọn nó**. Cách đặt thanh sai số cho một điểm số, và cách so sánh hai mô hình cho đúng, có trong [[Evaluating LLMs#How uncertain is a score?|Evaluating LLMs]].

## Tập kiểm tra có mòn đi không? {#do-test-sets-wear-out}

ImageNet là một bộ ảnh lớn mà mô hình phải xếp vào 1,000 lớp. Suốt mười năm, hàng nghìn bài báo giữ lại những gì cho điểm cao hơn trên cùng những ảnh kiểm tra. Theo lập luận ở mục trước, một phần tiến bộ đó có thể chỉ là may mắn với đúng những ảnh này, và nhiều người đã nghĩ như vậy. Recht và cộng sự (2019) kiểm tra: họ thu thập ảnh mới, làm theo công thức gốc sát hết mức có thể, rồi thử lại các mô hình cũ.

<figure class="nb-fig">
<svg viewBox="0 0 560 304" width="560" role="img" aria-label="Biểu đồ đường. Trục ngang: độ chính xác trên ảnh kiểm tra gốc. Trục dọc: độ chính xác trên ảnh mới. Đường khớp nằm dưới đường chéo 13.6 điểm ở mức 60 phần trăm và 11.4 điểm ở mức 80 phần trăm, và tăng đều.">
<line class="ax" x1="90" y1="262" x2="440" y2="262"/><line class="ax" x1="90" y1="262" x2="90" y2="28"/>
<line class="grid" x1="90" y1="262" x2="431" y2="262"/><text class="ts" x="82" y="266" text-anchor="end">40%</text>
<line class="grid" x1="90" y1="213" x2="431" y2="213"/><text class="ts" x="82" y="217" text-anchor="end">50%</text>
<line class="grid" x1="90" y1="164" x2="431" y2="164"/><text class="ts" x="82" y="168" text-anchor="end">60%</text>
<line class="grid" x1="90" y1="115" x2="431" y2="115"/><text class="ts" x="82" y="119" text-anchor="end">70%</text>
<line class="grid" x1="90" y1="66" x2="431" y2="66"/><text class="ts" x="82" y="70" text-anchor="end">80%</text>
<text class="ts tc" x="90" y="279">55%</text>
<text class="ts tc" x="200" y="279">65%</text>
<text class="ts tc" x="310" y="279">75%</text>
<text class="ts tc" x="420" y="279">85%</text>
<line class="cm dash" x1="90" y1="188.5" x2="420" y2="41.5"/>
<line class="c1 thick" x1="112" y1="246.957" x2="398" y2="105.543"/>
<line class="c2 thick" x1="145" y1="164" x2="145" y2="230.64"/><text class="tb" x="152" y="201.32" style="fill:var(--f2)">−13.6</text>
<line class="c2 thick" x1="365" y1="66" x2="365" y2="121.86"/><text class="tb" x="372" y="97.93" style="fill:var(--f2)">−11.4</text>
<text class="ts" x="428" y="45.5">không đổi</text>
<text class="tb" x="408" y="109.543" style="fill:var(--f1)">ảnh mới</text>
<text class="ts tc" x="265" y="297">độ chính xác trên ảnh kiểm tra gốc</text>
<text class="ts" x="90" y="18">độ chính xác trên ảnh mới</text>
</svg>
<figcaption>Hình 5. ImageNet, mười năm sau. Trên đường khớp, một mô hình đạt 80% trên ảnh gốc thì đạt 68.6% trên ảnh mới, và một mô hình đạt 60% thì đạt 46.4%. Vậy mô hình nào cũng mất hơn mười điểm, nhưng mô hình trước đây tốt hơn thì vẫn tốt hơn. Vẽ từ đường khớp do Recht và cộng sự (2019) công bố.</figcaption>
</figure>

Có hai bài học. *Điểm số* không giữ được trên ảnh mới. Vì mọi mô hình đều mất gần như nhau, lý do có lẽ là ảnh mới khó hơn một chút, chứ không phải các mô hình đã khớp riêng với ảnh cũ. *Thứ tự* các mô hình thì giữ được, gần như nguyên vẹn. Cuốn sách của Hardt về benchmark lấy đây làm ý chính: hãy tin thứ hạng hơn tin điểm số.

Với mô hình ngôn ngữ còn có vấn đề thứ hai. Mô hình phân loại ảnh không được huấn luyện trên ảnh kiểm tra; chỉ có điểm số trên đó ảnh hưởng đến người nghiên cứu. Mô hình ngôn ngữ thì được huấn luyện trên văn bản từ web. Nếu câu hỏi kiểm tra nằm trên web, mô hình có thể đã *đọc* chúng, kèm cả đáp án. Zhang và cộng sự (2024) viết khoảng 1,200 bài mới theo phong cách GSM8K rồi so sánh.

<figure class="nb-fig">
<img src="/assets/img/notebook/benchmarks-gsm1k-gap.png" alt="Biểu đồ cột: thay đổi độ chính xác từ GSM8K sang các bài mới của khoảng 35 mô hình. Mô hình tệ nhất mất 8 điểm, vài mô hình mất 4 đến 6, nhiều mô hình gần bằng không, và vài mô hình bên phải tăng tới 4 điểm." width="600" loading="lazy">
<figcaption>Hình 6. Độ chính xác trên bài mới trừ đi độ chính xác trên GSM8K. Cột hướng xuống: mô hình làm tốt hơn ở những bài nó có thể đã thấy. Lần này mỗi mô hình mất một mức khác nhau, nên thứ tự cũng thay đổi.
<span class="nb-credit">Nguồn: Zhang và cộng sự (2024), <a href="https://arxiv.org/abs/2405.00332">A Careful Examination of Large Language Model Performance on Grade School Arithmetic</a>. CC BY 4.0.</span></figcaption>
</figure>

Vậy một tập kiểm tra có thể mòn đi theo hai cách. Người nghiên cứu có thể *thích nghi* với nó bằng cách giữ lại những gì cho điểm cao. Với ImageNet, mười năm như vậy gần như không làm đổi thứ tự các mô hình. Hoặc mô hình có thể *học thuộc* nó khi huấn luyện. Điều này có thể xảy ra chỉ trong một lần huấn luyện, và có lợi cho ai không loại các câu hỏi kiểm tra khỏi dữ liệu huấn luyện. Cách phát hiện kiểu thứ hai nằm ở phần [[Evaluating LLMs#Contamination|contamination]].

## Khi một benchmark đã hết dùng được {#when-a-benchmark-is-used-up}

Khi các mô hình tốt nhất đều đạt gần 100%, gần như câu nào chúng cũng giải được, nên điểm số không còn phân biệt được chúng. Cần có một bài khó hơn. Năm 2025, một nhóm gần một nghìn chuyên gia làm ra một bài như vậy và gọi nó là Humanity's Last Exam.

<figure class="nb-fig">
<img src="/assets/img/notebook/benchmarks-saturation.png" alt="Cột theo nhóm cho GPT-4o, o1, Sonnet 3.5 và Gemini 1.5. Trên MMLU, MATH và GPQA chúng đạt từ 50 đến 97 phần trăm. Trên HLE chúng đạt dưới 10 phần trăm." width="600" loading="lazy">
<figcaption>Hình 7. Điểm của bốn mô hình lúc bài mới, Humanity's Last Exam (HLE, gạch chéo), được công bố đầu năm 2025. Các bài cũ (hồng) là MMLU (câu trắc nghiệm thuộc nhiều môn phổ thông và đại học), MATH (bài thi học sinh giỏi toán) và GPQA (câu hỏi khoa học khó do chuyên gia viết).
<span class="nb-credit">Nguồn: Phan và cộng sự (2025), <a href="https://arxiv.org/abs/2501.14249">Humanity's Last Exam</a>. CC BY 4.0.</span></figcaption>
</figure>

Hãy nhìn kỹ những cột thấp. Câu hỏi *chỉ được nhận nếu các mô hình mạnh nhất lúc đó trả lời sai*. Vậy điểm thấp có một phần là do cách làm đề, và nó không cho biết các mô hình ấy còn cách chuyên gia bao xa. Và khi mọi điểm đều gần 0, gần như không câu nào phân biệt được các mô hình, cũng như khi mọi điểm đều gần 100%. Câu khó còn khó kiểm tra: trong lần rà soát của chính các tác giả, chuyên gia không đồng ý với khoảng 15% đáp án.

Một ý tưởng khác là thang đo không có đỉnh cố định. METR, một tổ chức phi lợi nhuận chuyên thử nghiệm các mô hình AI, dùng những việc trong nghề phần mềm và đo xem mỗi việc tốn của một *người* thạo nghề bao lâu. Sau đó họ tìm độ dài công việc mà mô hình làm được một nửa số lần. Độ dài này là **chân trời thời gian** (time horizon) của mô hình. Chân trời một giờ nghĩa là mô hình làm được khoảng một nửa số việc tốn của con người một giờ.

<figure class="nb-fig">
<img src="/assets/img/notebook/benchmarks-time-horizon.png" alt="Biểu đồ điểm với trục dọc logarit. Độ dài của việc làm được với xác suất một nửa theo ngày phát hành: GPT-2 năm 2019 khoảng 2 giây, GPT-3 khoảng 9 giây, GPT-3.5 khoảng 36 giây, GPT-4 khoảng 5 phút, và các mô hình đầu năm 2025 từ một đến hai giờ. Các điểm nằm theo một đường thẳng, gấp đôi sau mỗi 207 ngày." width="600" loading="lazy">
<figcaption>Hình 8. Chân trời thời gian. Trục dọc theo thang logarit: mỗi nấc xấp xỉ gấp đôi độ dài của việc. Vậy đường thẳng nghĩa là chân trời cứ tiếp tục gấp đôi, ở đây sau khoảng 207 ngày. "Một giờ làm việc" có ý nghĩa bên ngoài bài kiểm tra, điều mà "70% số câu hỏi" không có. (Dữ liệu tới mùa xuân 2025.)
<span class="nb-credit">Nguồn: Kwa và cộng sự (2025), <a href="https://arxiv.org/abs/2503.14499">Measuring AI Ability to Complete Long Software Tasks</a>. CC BY 4.0.</span></figcaption>
</figure>

Thang đo không có đỉnh, nhưng bộ bài thì có. Đến năm 2026, các mô hình tốt nhất cũng đã làm được phần lớn bộ bài của METR, nên còn quá ít việc dài để đo chúng, và tổ chức này ghi rõ rằng các ước lượng trên 16 giờ là không đáng tin. Một bộ khó hơn ra đời; tính trên cả hai bộ, độ dài gấp đôi sau khoảng 3.6 tháng.

Cách đo này cũng có câu hỏi riêng về tính giá trị: các việc này có chỉ dẫn rõ ràng và chấm được tự động. Phần lớn công việc thật thì không có cả hai.

## Đọc một kết quả, và tự làm benchmark {#reading-a-result-and-making-your-own}

| Hãy hỏi | Vì |
|---|---|
| Điểm cao khẳng định điều gì, và có lý do để tin không? | tên của benchmark không phải là bằng chứng |
| Đoán bừa và con người đạt bao nhiêu? | 70% là kém nếu con người đạt 95%, và rất tốt nếu họ đạt 40% |
| Có bao nhiêu câu thật sự phân biệt các mô hình? | các câu còn lại không ảnh hưởng đến thứ hạng |
| Đã thử bao nhiêu phiên bản? | cái tốt nhất trong nhiều cái là cái gặp may |
| Mô hình có thể đã thấy câu hỏi chưa? | nếu có, điểm một phần là trí nhớ |
| Ai làm bài kiểm tra, và ai báo cáo điểm? | cả hai đều thích tin vui |

Với quyết định của riêng bạn, benchmark hữu ích nhất thường là cái không ai khác có. Hãy gom 50 đến 200 trường hợp thật từ công việc của bạn, với đáp án bạn đã kiểm tra. Giữ kín chúng, chạy mọi ứng viên theo cùng một cách, và đọc từng lỗi một. Benchmark công khai cho biết nên thử ba mô hình nào. Benchmark của bạn cho biết nên dùng mô hình nào.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một benchmark có 2,000 câu. Mọi mô hình bạn so sánh đều giải được cùng 1,700 câu, và không mô hình nào giải được 200 câu khác. Với mục đích của bạn, benchmark này lớn bao nhiêu?</summary>

$$2{,}000 - 1{,}700 - 200 = 100$$ câu. Chỉ những câu mà các mô hình khác nhau mới cho biết mô hình nào tốt hơn (xem [Một benchmark được làm ra thế nào](#how-a-benchmark-is-made)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Nhóm của bạn thử 20 prompt trên 100 câu và báo cáo prompt tốt nhất, 86%. Thật ra mọi prompt đều tốt như nhau. Độ chính xác thật vào khoảng bao nhiêu?</summary>

Khoảng 78%. Hãy thử một giá trị rồi kiểm tra. Nếu sự thật là 78% thì sai số chuẩn là $$\sqrt{0.78 \times 0.22 / 100} \approx 0.041$$, tức 4.1 điểm. Giá trị tốt nhất trong 20 nằm trên sự thật khoảng 1.87 sai số chuẩn, tức $$1.87 \times 4.1 \approx 7.7$$ điểm, và $$78 + 7.7 \approx 86$$, đúng như con số được báo cáo. Hãy đo lại prompt được chọn trên những câu hỏi mới (xem [Điểm cao nhất có một phần là may mắn](#the-best-score-is-partly-luck)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trên ảnh kiểm tra mới, mọi bộ phân loại mất 12 điểm nhưng thứ tự giữ nguyên. Trên bài toán mới, một số mô hình ngôn ngữ mất 8 điểm, số khác không mất gì. Khác nhau ở đâu?</summary>

Mức mất chung cho tất cả gợi ý rằng bài mới khó hơn một chút. Mức mất khác nhau giữa các mô hình gợi ý rằng một số đã thấy các câu cũ (xem [Tập kiểm tra có mòn đi không?](#do-test-sets-wear-out)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đề thi mới được làm từ những câu mà các mô hình tốt nhất hiện nay đều trả lời sai. Chúng đạt 5%. Vì sao điều này không chứng tỏ chúng kém xa con người?</summary>

Các câu hỏi được chọn *vì* mô hình trả lời sai, nên điểm thấp là chắc chắn. Cần có điểm của con người trên cùng những câu đó, và những câu được chọn mà không nhìn vào mô hình (xem [Khi một benchmark đã hết dùng được](#when-a-benchmark-is-used-up)).

</details>

## Tìm hiểu thêm {#learn-more}

- Moritz Hardt, [The Emerging Science of Machine Learning Benchmarks](https://mlbenchmarks.org/): sách miễn phí về lý do benchmark có tác dụng, và khi nào thì hết.
- Bean và cộng sự (2025), [Measuring what Matters](https://arxiv.org/abs/2511.04703): bài tổng quan 445 benchmark, kèm danh sách kiểm tra cho benchmark mới.
- Reuel và cộng sự (2024), [BetterBench](https://arxiv.org/abs/2411.12990): 46 thực hành tốt dọc theo vòng đời của một benchmark.
- Recht và cộng sự (2019), [Do ImageNet Classifiers Generalize to ImageNet?](https://arxiv.org/abs/1902.10811), và Zhang và cộng sự (2024), [GSM1k](https://arxiv.org/abs/2405.00332): hai tập kiểm tra được làm lại lần thứ hai.
- Mirzadeh và cộng sự (2024), [GSM-Symbolic](https://arxiv.org/abs/2410.05229): những thay đổi nhỏ làm gì với điểm toán.
- Singh và cộng sự (2025), [The Leaderboard Illusion](https://arxiv.org/abs/2504.20879): một bảng xếp hạng công khai có thể bị nghiêng thế nào.
- Theo dõi kết quả hiện tại: [trang benchmark của Epoch AI](https://epoch.ai/benchmarks) và [bản cập nhật tháng 11 năm 2026 của METR](https://metr.org/blog/2026-11-20-q4-2026-capability-update/).
