---
title: Benchmarks
subtitle: "Đo gì, đo thế nào, và khi nào thì hết dùng được"
updated: 2026-12-28
order: 4
tags: [evaluation, data-reliability]
aliases: [Benchmark, Benchmarking, Leaderboards, Construct Validity]
---

> **Vì sao quan trọng?** Benchmark là một bộ bài cố định với một cách chấm cố định, để những người chưa từng gặp nhau có thể so sánh mô hình của họ. Phần lớn tiến bộ của machine learning được dẫn đường bởi một vài benchmark như thế. Nhưng điểm số trả lời một câu hỏi hẹp, "giải được bao nhiêu trong số *những* bài này?", còn người ta đọc nó như câu trả lời cho một câu hỏi rộng, "mô hình này giỏi toán đến đâu?" Bài này nói về khoảng cách giữa hai câu hỏi đó: benchmark thật ra đo gì, làm một benchmark tử tế thế nào, vì sao điểm cao nhất có một phần là may mắn, và khi nào một benchmark đã hết dùng được.

**Cần biết trước:** [[Evaluation Metrics]] · [[Train, Validation and Test Sets]] · [[Data Quality]] · [[Annotation and Human Evaluation]]<br>**Đọc tiếp:** [[Evaluating LLMs]] · [[Evaluating Prediction Models in Practice]] · [[Choosing an Open Model]] · [[Experiments and Statistics]]
{: .nb-path}

## Nó có đo đúng điều nó nói không? {#does-it-measure-what-it-says}

Hãy lấy GSM8K, một bộ bài toán đố bậc phổ thông rất quen thuộc. Một mô hình đạt điểm cao. Vậy nó có biết suy luận với con số không? Mirzadeh và cộng sự (2024) thay đổi một chút: họ thêm một câu nghe có vẻ liên quan nhưng thật ra không. Đây là một bài cùng kiểu, viết riêng cho bài này:

> Mai hái 12 quả lê hôm thứ hai và 7 quả hôm thứ ba. *Năm quả trong số đó hơi nhỏ hơn những quả khác.* Mai có bao nhiêu quả lê?

Đáp án vẫn là 19. Nhưng trong những bài như vậy, ngay cả các mô hình mạnh năm 2024 cũng đem trừ đi năm quả. Độ chính xác giảm ở mọi mô hình được thử, tới 65% ở một mô hình nhỏ. Điểm cao trước đó có đo một thứ có thật, là giải những bài *được viết theo cách thường gặp*. Nó không đo điều mà người đọc tưởng.

Đây là câu hỏi về **construct validity** (tính giá trị của phép đo). *Construct* là thứ ta quan tâm mà không nhìn thấy trực tiếp, như "suy luận" hay "an toàn". Bài kiểm tra chỉ là vật thay thế. Lập luận về tính giá trị là chuỗi lý do nối hai thứ đó. Chuỗi ấy có thường được viết ra không?

<figure class="nb-fig">
<img src="/assets/img/notebook/benchmarks-validity-review.png" alt="Sơ đồ dòng chảy của 445 benchmark qua năm bước. Định nghĩa hiện tượng: được đồng thuận rộng 40.9 phần trăm, còn tranh cãi 37.4, không định nghĩa 21.7. Lấy mẫu tiện tay: không 60.7, một phần 27.0, hoàn toàn 12.3. Nguồn bài: không dùng lại 51.9, dùng lại một phần 38.2, chỉ dùng lại 9.9. Kiểm định thống kê: có 16.0, không 84.0. Tính giá trị: có bàn 53.4, không bàn 46.6." width="640" loading="lazy">
<figcaption>Hình 1. 445 benchmark cho LLM, do 29 người đọc và đánh giá. Mỗi cột là một câu hỏi về cách benchmark được làm ra. Hơn một phần năm không hề nói mình đang đo cái gì, và chỉ 16% dùng thống kê để so sánh các mô hình.
<span class="nb-credit">Nguồn: Bean và cộng sự (2025), <a href="https://arxiv.org/abs/2511.04703">Measuring what Matters: Construct Validity in Large Language Model Benchmarks</a>. CC BY 4.0.</span></figcaption>
</figure>

Ba phép thử nhanh cho một benchmark bạn gặp:

- **Có qua được bằng đường sai không?** Giấu bức ảnh và giữ câu hỏi, hoặc chỉ cho xem các lựa chọn. Nếu mô hình vẫn đạt điểm cao thì đề bài tự lộ đáp án.
- **Điểm có còn đứng vững sau một thay đổi vô hại không?** Đổi tên, đổi số, đổi thứ tự. Nếu không, nó đang đo sự quen mặt.
- **Nó có khớp với điều gì đó ở bên ngoài không?** Một bài đo "năng lực lập trình" nên xếp hạng các mô hình gần giống lập trình viên sau một tháng dùng chúng.

## Một benchmark được làm ra thế nào {#how-a-benchmark-is-made}

<figure class="nb-fig">
<img src="/assets/img/notebook/benchmarks-lifecycle.png" alt="Năm mũi tên màu nối nhau. Thiết kế: xác định mục đích, phạm vi và cấu trúc. Thực hiện: thu thập, xử lý và gán nhãn dữ liệu, chống lộ đề. Viết tài liệu: mô tả bài và độ đo, giải thích quyết định và giới hạn. Bảo trì: xử lý lỗi, xem lại mức độ còn phù hợp. Nghỉ hưu: báo cho các bên, lưu trữ dữ liệu và đánh dấu đã nghỉ hưu." width="640" loading="lazy">
<figcaption>Hình 2. Vòng đời của một benchmark. Khi các tác giả chấm 24 benchmark, bước 2 yếu nhất: 17 cái không có script dễ chạy để tái tạo kết quả. Bước 5 không được chấm.
<span class="nb-credit">Nguồn: Reuel và cộng sự (2024), <a href="https://arxiv.org/abs/2411.12990">BetterBench: Assessing AI Benchmarks, Uncovering Issues, and Establishing Best Practices</a>. CC BY 4.0.</span></figcaption>
</figure>

**Thiết kế** bắt đầu bằng một câu: *điểm cao nghĩa là mô hình có thể ...* Nếu không viết nổi hết câu này thì dừng lại ở đây. Sau đó hãy hỏi những việc như vậy xuất hiện ở đâu trong đời thật, và lấy mẫu từ đó. Cách dễ là lấy thứ có sẵn, chẳng hạn đề thi. Đó gọi là *lấy mẫu tiện tay (convenience sampling)*, và đề thi chỉ kiểm tra những gì dễ in ra giấy.

**Thực hiện** cần những đáp án đáng tin. Hãy để hai người trả lời độc lập mỗi câu, rồi xem từng chỗ họ không khớp: thường thì câu hỏi chưa rõ, chứ không phải người sai ([[Annotation and Human Evaluation]]). Sau đó đo ba điểm mốc, thiếu chúng thì không đọc được điểm nào: đoán bừa, một mẹo tầm thường, và con người.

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
<figcaption>Hình 3. Mười câu hỏi, bốn mô hình (kết quả tự đặt). Ô tô màu: giải được. Cả bảng xếp hạng đến từ bốn câu.</figcaption>
</figure>

Trên giấy benchmark này có mười câu, trên thực tế có bốn. Một bài kiểm tra 1,000 câu mà 900 câu ai cũng giải được thì là bài kiểm tra 100 câu, với độ nhiễu của 100 câu. Vì vậy tuổi thọ của một benchmark có hạn: khi mô hình giỏi lên, từng câu một chuyển sang nhóm bên trái.

**Bảo trì và nghỉ hưu** là một phần của thiết kế. Hãy đánh số phiên bản cho benchmark, công bố các chỗ sửa, giữ bí mật một phần câu hỏi, và nói trước khi nào thì không nên dùng nó nữa.

## Điểm cao nhất có một phần là may mắn {#the-best-score-is-partly-luck}

Hãy tưởng tượng hai mươi phiên bản của một mô hình, tất cả giỏi *ngang nhau*: mỗi phiên bản giải được 80% của mọi câu hỏi có thể có. Bạn thử chúng trên cùng một benchmark và công bố phiên bản thắng. Bạn sẽ công bố điểm bao nhiêu?

<figure class="nb-fig">
<div class="nb-widget" data-widget="lucky" data-config='{"q": 3, "m": 20}'></div>
<figcaption>Thử xem: mỗi chấm là một phiên bản, và tất cả có cùng năng lực thật. Chấm cam là cái sẽ lên bảng xếp hạng. Bấm "thử lại": người thắng thay đổi, và luôn cao hơn sự thật. Sau đó hãy tăng số câu hỏi, hoặc giảm số phiên bản.</figcaption>
</figure>

**Tính tay.** Với $$n = 400$$ câu hỏi, điểm của một phiên bản dao động quanh 80% với sai số chuẩn

$$
\sqrt{\frac{0.8 \times 0.2}{400}} = 0.02 ,
$$

tức là 2 điểm. Giá trị lớn nhất trong 20 lần rút từ phân phối chuẩn trung bình nằm trên giá trị kỳ vọng 1.87 sai số chuẩn. Vậy bạn công bố khoảng $$80 + 1.87 \times 2 \approx 83.7$$, và 3.7 điểm trong đó chỉ là may mắn. Đây là **lời nguyền của người thắng (winner's curse)**. Nó đến với bất kỳ ai thử nhiều thứ rồi báo cáo thứ tốt nhất, kể cả với prompt và [[Hyperparameter Tuning|siêu tham số]].

Đây không chỉ là thí nghiệm tưởng tượng. Trên một bảng xếp hạng công khai, nơi mô hình được chấm bằng lượt bình chọn, một công ty đã thử 27 phiên bản riêng tư trước một lần phát hành (Singh và cộng sự, 2025).

<figure class="nb-fig">
<img src="/assets/img/notebook/benchmarks-best-of-n.png" alt="Biểu đồ đường: điểm arena của phiên bản tốt nhất trong N phiên bản riêng tư. Các phiên bản khác nhau về chất lượng; điểm thật trung bình là 1200, vẽ bằng đường gạch. Điểm công bố tăng lên khoảng 1230 với 10 phiên bản, 1250 với 20 và 1260 với 50, có dải mờ xung quanh." width="560" loading="lazy">
<figcaption>Hình 4. Mô phỏng cách làm đó. Đường gạch là điểm trung bình thật của các phiên bản, đường xanh là điểm của phiên bản được công bố. Ở đây các phiên bản còn khác nhau về chất lượng thật, nên chỉ một phần mức tăng là may mắn. Với 50 phiên bản giống hệt nhau, bài báo ước tính khoảng 18 điểm, không phải 60.
<span class="nb-credit">Nguồn: Singh và cộng sự (2025), <a href="https://arxiv.org/abs/2504.20879">The Leaderboard Illusion</a>. CC BY-SA 4.0.</span></figcaption>
</figure>

Cách chữa rất rẻ. Hãy nói bạn đã thử bao nhiêu phiên bản, và đo lại phiên bản thắng **một lần nữa trên những câu hỏi không tham gia vào việc chọn nó**. Cách đặt thanh sai số cho một điểm số, và cách so sánh hai mô hình cho đúng, có trong [[Evaluating LLMs#How uncertain is a score?|Evaluating LLMs]].

## Tập kiểm tra có mòn đi không? {#do-test-sets-wear-out}

Suốt mười năm, hàng nghìn bài báo được tinh chỉnh trên cùng những ảnh kiểm tra của ImageNet. Ai cũng nghĩ điều này đã làm hỏng chúng. Recht và cộng sự (2019) kiểm tra: họ thu thập ảnh mới, làm theo công thức gốc sát hết mức có thể, rồi thử lại các mô hình cũ.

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
<figcaption>Hình 5. ImageNet, mười năm sau. Mô hình nào cũng mất hơn mười điểm, nhưng chúng mất cùng nhau: đường này đi lên, nên cái tốt hơn vẫn tốt hơn. Vẽ từ đường khớp do Recht và cộng sự (2019) công bố.</figcaption>
</figure>

Có hai bài học. *Con số* không giữ được: ảnh mới khó hơn một chút. *Thứ tự* thì giữ được, gần như nguyên vẹn. Cuốn sách của Hardt về benchmark lấy đây làm ý chính: hãy tin thứ hạng hơn tin điểm số.

Vậy có yên tâm được không? Với mô hình ngôn ngữ thì không. Mô hình phân loại ảnh chỉ "thấy" tập kiểm tra qua một con điểm. Mô hình ngôn ngữ có thể đã *đọc* đề, vì đề nằm trên web. Zhang và cộng sự (2024) viết khoảng 1,200 bài mới theo phong cách GSM8K rồi so sánh.

<figure class="nb-fig">
<img src="/assets/img/notebook/benchmarks-gsm1k-gap.png" alt="Biểu đồ cột: thay đổi độ chính xác từ GSM8K sang các bài mới của khoảng 35 mô hình. Mô hình tệ nhất mất 8 điểm, vài mô hình mất 4 đến 6, nhiều mô hình gần bằng không, và vài mô hình bên phải tăng tới 4 điểm." width="600" loading="lazy">
<figcaption>Hình 6. Độ chính xác trên bài mới trừ đi độ chính xác trên GSM8K. Cột hướng xuống: mô hình làm tốt hơn ở những bài nó có thể đã thấy. Lần này mỗi mô hình mất một mức khác nhau, nên thứ tự cũng thay đổi.
<span class="nb-credit">Nguồn: Zhang và cộng sự (2024), <a href="https://arxiv.org/abs/2405.00332">A Careful Examination of Large Language Model Performance on Grade School Arithmetic</a>. CC BY 4.0.</span></figcaption>
</figure>

Vậy có hai kiểu mòn. *Thích nghi* với bài kiểm tra qua điểm số thì chậm và ảnh hưởng mọi người như nhau. *Học thuộc* thì nhanh và có lợi cho người kém cẩn thận nhất. Cách phát hiện kiểu thứ hai nằm ở phần [[Evaluating LLMs#Contamination|contamination]].

## Khi một benchmark đã hết dùng được {#when-a-benchmark-is-used-up}

Khi các mô hình tốt nhất đều ở gần đỉnh, điểm số không còn phân biệt được chúng, và cả lĩnh vực cần một bài khó hơn. Năm 2025, một nhóm gần một nghìn chuyên gia làm ra một bài như vậy và gọi nó là Humanity's Last Exam.

<figure class="nb-fig">
<img src="/assets/img/notebook/benchmarks-saturation.png" alt="Cột theo nhóm cho GPT-4o, o1, Sonnet 3.5 và Gemini 1.5. Trên MMLU, MATH và GPQA chúng đạt từ 50 đến 97 phần trăm. Trên HLE chúng đạt dưới 10 phần trăm." width="600" loading="lazy">
<figcaption>Hình 7. Các bài cũ (hồng) và bài mới (gạch chéo), lúc nó được công bố đầu năm 2025.
<span class="nb-credit">Nguồn: Phan và cộng sự (2025), <a href="https://arxiv.org/abs/2501.14249">Humanity's Last Exam</a>. CC BY 4.0.</span></figcaption>
</figure>

Hãy nhìn kỹ những cột thấp. Câu hỏi *chỉ được nhận nếu các mô hình mạnh nhất lúc đó trả lời sai*. Vậy điểm thấp có một phần là do cách làm đề, và nó không cho biết các mô hình ấy còn cách chuyên gia bao xa. Điểm gần 0 cũng khó đọc như điểm gần 100. Câu khó còn khó kiểm tra: trong lần rà soát của chính các tác giả, chuyên gia không đồng ý với khoảng 15% đáp án.

Một ý tưởng khác là thang đo không có đỉnh cố định. METR cho mô hình làm những việc thật trong nghề phần mềm và hỏi: nếu mô hình làm được một việc với xác suất một nửa, thì việc đó tốn của *con người* bao lâu?

<figure class="nb-fig">
<img src="/assets/img/notebook/benchmarks-time-horizon.png" alt="Biểu đồ điểm với trục dọc logarit. Độ dài của việc làm được với xác suất một nửa theo ngày phát hành: GPT-2 năm 2019 khoảng 2 giây, GPT-3 khoảng 9 giây, GPT-3.5 khoảng 36 giây, GPT-4 khoảng 5 phút, và các mô hình đầu năm 2025 từ một đến hai giờ. Các điểm nằm theo một đường thẳng, gấp đôi sau mỗi 207 ngày." width="600" loading="lazy">
<figcaption>Hình 8. Chân trời thời gian. Mỗi nấc trên trục dọc xấp xỉ gấp đôi độ dài của việc. Đơn vị này có ý nghĩa bên ngoài bài kiểm tra, điều mà phần trăm không có. (Dữ liệu tới mùa xuân 2025.)
<span class="nb-credit">Nguồn: Kwa và cộng sự (2025), <a href="https://arxiv.org/abs/2503.14499">Measuring AI Ability to Complete Long Software Tasks</a>. CC BY 4.0.</span></figcaption>
</figure>

Thang đo không có đỉnh, nhưng bộ bài thì có. Đến năm 2026, các mô hình tốt nhất cũng đã vượt hết bộ bài của METR, và tổ chức này ghi rõ rằng các ước lượng trên 16 giờ là không đáng tin. Một bộ khó hơn ra đời; tính trên cả hai bộ, độ dài gấp đôi sau khoảng 3.6 tháng.

Cách đo này cũng có câu hỏi riêng về tính giá trị: các việc này có chỉ dẫn rõ ràng và chấm được tự động. Phần lớn công việc thật thì không có cả hai.

## Đọc một kết quả, và tự làm benchmark {#reading-a-result-and-making-your-own}

| Hãy hỏi | Vì |
|---|---|
| Điểm cao khẳng định điều gì, và có lý do để tin không? | tên của benchmark không phải là bằng chứng |
| Đoán bừa và con người đạt bao nhiêu? | 70% có thể là kém hoặc hơn cả người |
| Có bao nhiêu câu thật sự phân biệt các mô hình? | phần còn lại là trang trí |
| Đã thử bao nhiêu phiên bản? | cái tốt nhất trong nhiều cái là cái gặp may |
| Mô hình có thể đã thấy câu hỏi chưa? | nếu có, điểm một phần là trí nhớ |
| Ai làm bài kiểm tra, và ai báo cáo điểm? | cả hai đều thích tin vui |

Với quyết định của riêng bạn, benchmark hữu ích nhất thường là cái không ai khác có. Hãy gom 50 đến 200 trường hợp thật từ công việc của bạn, với đáp án bạn đã kiểm tra. Giữ kín chúng, chạy mọi ứng viên theo cùng một cách, và đọc từng lỗi một. Benchmark công khai cho biết nên thử ba mô hình nào. Benchmark của bạn cho biết nên dùng mô hình nào.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một benchmark có 2,000 câu. Mọi mô hình bạn so sánh đều giải được cùng 1,700 câu, và không mô hình nào giải được 200 câu khác. Với mục đích của bạn, benchmark này lớn bao nhiêu?</summary>

100 câu. Chỉ những câu mà các mô hình khác nhau mới cho biết mô hình nào tốt hơn (xem [Một benchmark được làm ra thế nào](#how-a-benchmark-is-made)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Nhóm của bạn thử 20 prompt trên 100 câu và báo cáo prompt tốt nhất, 86%. Thật ra mọi prompt đều tốt như nhau. Độ chính xác thật vào khoảng bao nhiêu?</summary>

Khoảng 78%. Nếu sự thật là 78% thì sai số chuẩn là $$\sqrt{0.78 \times 0.22 / 100} \approx 0.041$$, và giá trị tốt nhất trong 20 nằm cao hơn khoảng $$1.87 \times 4.1 \approx 7.7$$ điểm. Hãy đo lại prompt được chọn trên những câu hỏi mới (xem [Điểm cao nhất có một phần là may mắn](#the-best-score-is-partly-luck)).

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
