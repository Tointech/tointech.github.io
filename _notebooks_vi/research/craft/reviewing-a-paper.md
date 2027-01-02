---
title: Reviewing a Paper
subtitle: "Phản biện bài báo khoa học"
updated: 2027-01-02
order: 2
tags: [research-craft, reviewing, critical-thinking]
aliases: [Peer Review, Critical Reading, Becoming a Good Reviewer]
---
> **Vì sao quan trọng?** Review là một cách tốt để rèn óc phán đoán. Bạn phải xác định bài báo thật sự khẳng định điều gì, bằng chứng có đủ cho điều đó không, và nghi ngờ nào của bạn có thể làm thay đổi kết luận. Sau đó bạn bảo vệ câu trả lời của mình bằng văn bản. Cũng chính những thói quen này giúp bạn tìm ra lỗ hổng trong dự án của mình trước khi người khác tìm ra.

**Cần biết trước:** [[Reading Papers]] · [[Experiments and Statistics]]<br>**Đọc tiếp:** [[Reimplementing a Paper]] · [[Writing a Paper]] · [[Evaluating LLMs]]
{: .nb-path}

## Review để làm gì {#what-a-review-is-for}

Trước khi một hội nghị hay tạp chí nhận một bài báo, vài nhà nghiên cứu khác sẽ đọc nó và viết **review** (bản nhận xét phản biện). Một bản review có hai loại người đọc. **Biên tập viên** (ở tạp chí) hoặc **area chair** (ở hội nghị) phải quyết định có nhận bài hay không, nên cần biết bài báo đóng góp gì và có đáng tin không. **Tác giả** cần biết phải sửa gì. Một bản review chỉ viết "weak accept, bài hay" (weak accept là mức điểm vừa trên ngưỡng nhận bài) không giúp được ai, vì nó không nêu lý do. Một danh sách hai mươi lỗi vặt cũng không giúp được, vì nó không nói lỗi nào quan trọng.

Jakob Foerster và Tim Rocktäschel gợi ý một tâm thế rất hữu ích: trong một thời gian, hãy coi mình là cộng sự của bài báo, nhưng là một cộng sự đặc biệt khó tính, đi tìm lỗ hổng để lấp chúng lại. Có hai tâm thế khác rất dễ rơi vào, và cả hai đều kết luận trước khi nhìn vào bằng chứng. *Công tố viên* gom lỗi để có cớ từ chối. *Người hâm mộ* bị choáng ngợp bởi chủ đề, tên tác giả hay quy mô thí nghiệm, rồi thôi không kiểm tra nữa.

Phản biện không có nghĩa là chê. Nó có nghĩa là bạn tin mỗi luận điểm đúng bằng mức bằng chứng cho phép, không hơn, không kém. Có khi kết luận sau khi phản biện lại là "điều này đúng, và nó quan trọng hơn chính tác giả nói".

## Đọc để tìm mục tiêu trước {#read-for-the-goal-first}

Cách review dễ sa vào nhất là đọc từ đầu đến cuối, thấy gì không ổn thì ghi lại, rồi biến danh sách đó thành điểm số. Môn học về nghiên cứu của Michael Bernstein ở Stanford (CS 197) cảnh báo rằng cách này chỉ sinh ra bắt bẻ: một danh sách vấn đề không cho biết cái nào ảnh hưởng đến đóng góp chính của bài báo. Ông đề nghị ba câu hỏi, theo đúng thứ tự này:

1. **Bài báo muốn đạt mục tiêu gì?** Có thể bạn phải tự tìm ra, vì không phải lúc nào tác giả cũng nói rõ.
2. **Nó đạt mục tiêu đó tốt đến đâu?**
3. **Lẽ ra nó có thể đạt mục tiêu đó tốt hơn bằng cách nào?**

Trong thực tế, việc này cần ba lượt đọc, tương tự như trong [[Reading Papers]]:

| Lượt | Bạn làm gì | Bạn ghi lại gì |
| --- | --- | --- |
| **Đọc lướt**, dưới một giờ | Tiêu đề, abstract, phần mở đầu, hình, kết luận | Mục tiêu và các luận điểm chính, bằng lời của bạn. Bằng chứng nào sẽ thuyết phục được bạn? |
| **Đọc kỹ**, vài giờ | Mọi phần, cả phụ lục khi có luận điểm dựa vào đó | Với mỗi luận điểm: bằng chứng nằm ở đâu, và bạn nghi ngờ gì |
| **So sánh**, khi cần | Hai hoặc ba bài trước đó gần nhất | Điều gì thật sự mới, và so sánh có công bằng không |

Câu hỏi cuối của lượt đầu mới là câu quan trọng. **Hãy quyết định mình cần bằng chứng gì trước khi nhìn vào bằng chứng.** Chẳng hạn, với một phương pháp tuyên bố là nhanh hơn, bạn có thể ghi "thời gian huấn luyện trên cùng một GPU". Nếu sau đó bài báo đưa ra một bảng đẹp mà chỉ đếm số phép tính, bạn sẽ nhận ra là thiếu thời gian. Không có ghi chú đó, ta rất dễ chấp nhận luôn cái bảng có sẵn.

Foerster và Rocktäschel khuyên dành 6 đến 12 giờ cho mỗi bài, và nhiều hơn nữa cho những bài đầu tiên. Nếu không đủ thời gian hoặc kiến thức nền, hãy từ chối sớm, hoặc nói cho area chair biết phần nào bạn không đánh giá được.

## Nghĩ thế nào trong lúc đọc {#how-to-think-while-you-read}

Ví dụ xuyên suốt bài này là ví dụ bịa. Một bài báo tên *Easy First* huấn luyện một mô hình nhận dạng tiếng nói bằng cách cho nó xem các đoạn ghi âm dễ trước, khó sau. Một mô hình nhận dạng lớn hơn, đã huấn luyện sẵn, quyết định đoạn nào là dễ. Abstract viết:

> Huấn luyện trên ví dụ dễ trước giúp giảm tỉ lệ lỗi từ (word error rate) từ 12.0% xuống 11.4% và làm mô hình bền vững hơn với tiếng ồn, vì các ví dụ dễ cho gradient sạch hơn ở giai đoạn đầu huấn luyện.

Tỉ lệ lỗi từ đếm số từ mà mô hình nhận sai, bỏ sót hoặc thêm vào, so với số từ đã được nói ra. Ở mức 12.0%, mô hình mắc 12 lỗi như vậy trên mỗi 100 từ được nói. Càng thấp càng tốt. **Gradient** là tín hiệu từ các ví dụ huấn luyện cho biết phải thay đổi trọng số của mô hình thế nào, còn "sạch hơn" nghĩa là chúng ít dao động ngẫu nhiên hơn từ batch này sang batch khác.

Phần thí nghiệm của bài báo bịa này cho thêm ba thông tin mà ta sẽ dùng bên dưới. Phương pháp mới được chạy với 12 cấu hình khác nhau, chẳng hạn học các đoạn dễ trong bao lâu, và cấu hình tốt nhất được báo cáo. Baseline, tức huấn luyện theo thứ tự ngẫu nhiên, chỉ chạy với một cấu hình. Mỗi kết quả đến từ một lần huấn luyện duy nhất.

### Nói lại ý của tác giả còn hay hơn họ {#say-it-better-than-the-authors-did}

Triết gia Daniel Dennett khuyên dùng một bộ quy tắc mà ông ghi công cho Anatol Rapoport. Trước khi phê bình, hãy nói lại quan điểm của phía bên kia rõ ràng và công bằng đến mức họ phải cảm ơn bạn, liệt kê những điểm bạn đồng ý, và nói bạn học được gì từ họ. Sau đó mới phê bình.

Làm vậy là lịch sự, nhưng người được lợi nhất là bạn. Nếu không nói lại được ý tưởng thì bạn chưa hiểu nó, và có thể bạn đang phản đối một điều bài báo chưa hề nói. Với *Easy First*, một cách nói lại công bằng là: "Thứ tự các ví dụ huấn luyện là một lựa chọn tự do mà hầu hết mọi người phó mặc cho ngẫu nhiên. Bài này hỏi liệu một mô hình mạnh hơn có chọn được thứ tự tốt hơn không."

### Tách thành từng luận điểm {#split-it-into-claims}

Câu trích từ abstract ở trên chứa ba luận điểm khác nhau:

- **Một con số:** tỉ lệ lỗi giảm từ 12.0% xuống 11.4%.
- **Một khái quát hóa:** mô hình bền vững hơn với tiếng ồn.
- **Một nguyên nhân:** nó có tác dụng *vì* gradient sạch hơn.

Mỗi luận điểm cần bằng chứng riêng. Con số cần một phép so sánh công bằng với baseline. Khái quát hóa cần thử trên các đoạn ghi âm có tiếng ồn. Nguyên nhân cần một thí nghiệm chỉ thay đổi mức dao động của gradient và không đổi gì khác. Giả sử bài báo chỉ có một bảng, ghi tỉ lệ lỗi trên các đoạn ghi âm sạch. Bảng đó chỉ có thể chứng minh cho con số. Nó không có đoạn ghi âm nào có tiếng ồn và không đo gradient, nên hai luận điểm còn lại hoàn toàn không có bằng chứng. Bạn tìm ra điều đó mà không cần chuyên môn gì về tiếng nói.

Hãy đặt câu hỏi như vậy cho mọi phát biểu trong bài, kể cả một câu nhỏ trong phần phương pháp. Nó có rõ ràng không? Vì sao làm vậy là hợp lý? Bài báo có chứng minh nó đầy đủ không, hay chỉ một phần? Ra ngoài bài báo, với dữ liệu thật và thời gian tính toán có hạn, nó có còn hợp lý không? Nó có giống một đề xuất nào đã có không? Mỗi câu trả lời thường kéo theo câu hỏi tiếp theo. Cứ hỏi cho đến khi bạn thỏa mãn, hoặc cho đến khi chỉ tác giả mới trả lời được.

### Tìm một lời giải thích khác {#look-for-a-rival-explanation}

Nếu chỉ giữ lại một thói quen từ bài này, hãy giữ thói quen này. Với kết quả trung tâm, hãy hỏi: **nếu lời giải thích của tác giả sai, thì điều gì khác cũng có thể tạo ra đúng bảng số này?** Rồi xem bài báo đã loại trừ nó chưa. Với mức giảm từ 12.0% xuống 11.4% của *Easy First*, có ít nhất bốn lời giải thích khác:

| Lời giải thích khác | Vì sao ở đây nó có lý | Cách loại trừ |
| --- | --- | --- |
| **Công sức không đều** | Phương pháp mới được thử với 12 cấu hình, baseline chỉ một | Cho cả hai thử cùng số cấu hình |
| **May rủi** | Mỗi phương pháp chỉ huấn luyện một lần, mà hai lần chạy cùng một phương pháp cũng khác nhau | Nhiều lần chạy với các seed ngẫu nhiên khác nhau, và khoảng tin cậy cho mỗi kết quả |
| **Thông tin thêm** | Mô hình lớn được huấn luyện trên nhiều dữ liệu hơn hẳn. Khi nó chấm đoạn nào là dễ, nó truyền lại một phần những gì đã học ở đó, còn baseline thì không được hưởng | Một cách chấm độ khó không dùng mô hình bên ngoài |
| **Một thứ đơn giản hơn** | Đoạn ghi âm ngắn có ít từ để nhận sai hơn, nên các đoạn dễ có thể phần lớn là các đoạn *ngắn* | Chỉ sắp xếp theo độ dài |

Hãy hỏi về bốn điều này với mọi bài báo machine learning báo cáo điểm số tốt hơn: tinh chỉnh, may rủi, thông tin thêm (hoặc dữ liệu test bị rò rỉ vào huấn luyện), và một nguyên nhân đơn giản hơn. Dòng cuối cũng cho thấy vì sao cần biết các công trình trước. Sắp xếp ghi âm theo độ dài trong epoch đầu (lượt đầu đi qua dữ liệu huấn luyện) là một mẹo đã biết. Mô hình nhận dạng tiếng nói Deep Speech 2 đã làm vậy năm 2015. Tỉ lệ lỗi từ của nó trên tập development, tức phần dữ liệu để riêng cho việc ra lựa chọn, là 9.52% khi có sắp xếp và 9.78% khi không (Amodei et al., 2015). Như vậy người ta đã biết thứ tự có thể giúp ích. Câu hỏi còn mở với *Easy First* là thứ tự do một mô hình lớn hơn chọn có hơn sắp xếp theo độ dài không.

### Gắn một con số vào nghi ngờ {#put-a-number-on-your-doubt}

"Mức tăng này có thể do may rủi" là câu dễ viết cho bất kỳ bài báo nào. Một phép tính ngắn sẽ cho bạn biết có nên giữ ý đó hay không.

Phép tính này cần biết tỉ lệ lỗi thay đổi bao nhiêu giữa các lần chạy. Bài báo không nói, nên hãy tìm trong các bài tương tự hoặc hỏi tác giả. Ở đây ta giả định độ lệch chuẩn là 0.3 điểm phần trăm, nghĩa là một lần chạy thường nằm cao hơn hoặc thấp hơn trung bình khoảng 0.3 điểm. Tác giả của *Easy First* thử 12 cấu hình và báo cáo cấu hình tốt nhất. Giả sử thêm rằng không cấu hình nào trong 12 cái thật sự hơn baseline.

12 điểm số vẫn khác nhau. Do may rủi, có cấu hình trông tốt hơn baseline, có cấu hình trông kém hơn, và tác giả báo cáo cái tốt nhất. Vì vậy bài báo cho thấy một mức tăng dù chẳng có gì tốt lên.

Mức tăng này lớn cỡ nào? Hãy coi 12 điểm số là 12 số ngẫu nhiên lấy từ phân phối chuẩn (đường cong hình chuông), tất cả có tâm ở điểm thật của baseline, và không số nào ảnh hưởng đến số nào. Số tốt nhất trong 12 số như vậy trung bình nằm cách tâm 1.63 độ lệch chuẩn về phía tốt hơn. Hình 1 cho giá trị này với cả những số lần thử khác. Ở đây một độ lệch chuẩn là 0.3 điểm, nên

$$
1.63 \times 0.3 \approx 0.49 \text{ points}.
$$

Bài báo báo cáo mức cải thiện 12.0 − 11.4 = 0.6 điểm. Riêng việc chọn cái tốt nhất trong 12 đã giải thích được khoảng 0.49 điểm, nếu việc chọn dựa trên chính điểm test được báo cáo. Nếu việc chọn dựa trên dữ liệu validation riêng, phần may mắn đó không đi theo sang điểm test, và lập luận này không còn đúng.

Giờ thì góp ý đã có con số đi kèm, và nó cũng chỉ ra phải làm gì: chạy lại cấu hình tốt nhất và baseline với các seed mới. Cấu hình đó được chọn nhờ may mắn trong các lần chạy cũ, và các lần chạy mới không lặp lại may mắn ấy. Điều ngược lại cũng có thể xảy ra. Nếu mức cải thiện là 3 điểm, may rủi vẫn chỉ giải thích được khoảng 0.49 điểm, và bạn nên bỏ góp ý này đi.

<figure class="nb-fig">
<svg viewBox="0 0 620 284" width="620" role="img" aria-label="Mức tăng kỳ vọng do may rủi theo số cấu hình đã thử. Nó tăng từ 0 khi có một cấu hình lên 1.16 khi có 5, 1.63 khi có 12 và 2.04 độ lệch chuẩn khi có 30">
<line class="ax" x1="60" y1="230" x2="580" y2="230"/>
<text class="ts" text-anchor="end" x="52" y="234">0</text>
<line class="grid" x1="60" y1="185.0" x2="580" y2="185.0"/>
<text class="ts" text-anchor="end" x="52" y="189.0">0.5</text>
<line class="grid" x1="60" y1="140" x2="580" y2="140"/>
<text class="ts" text-anchor="end" x="52" y="144">1</text>
<line class="grid" x1="60" y1="95.0" x2="580" y2="95.0"/>
<text class="ts" text-anchor="end" x="52" y="99.0">1.5</text>
<line class="grid" x1="60" y1="50" x2="580" y2="50"/>
<text class="ts" text-anchor="end" x="52" y="54">2</text>
<text class="ts tc" x="60.0" y="248">1</text>
<text class="ts tc" x="131.7" y="248">5</text>
<text class="ts tc" x="257.2" y="248">12</text>
<text class="ts tc" x="400.7" y="248">20</text>
<text class="ts tc" x="580.0" y="248">30</text>
<path class="c1 thick" d="M60.0 230.0 L77.9 179.2 L95.9 153.8 L113.8 137.3 L131.7 125.3 L149.7 115.9 L167.6 108.3 L185.5 101.9 L203.4 96.3 L221.4 91.5 L239.3 87.2 L257.2 83.3 L275.2 79.8 L293.1 76.7 L311.0 73.7 L329.0 71.0 L346.9 68.5 L364.8 66.2 L382.8 63.9 L400.7 61.9 L418.6 59.9 L436.6 58.1 L454.5 56.3 L472.4 54.7 L490.3 53.1 L508.3 51.5 L526.2 50.1 L544.1 48.7 L562.1 47.4 L580.0 46.1"/>
<circle class="f2" cx="131.7" cy="125.3" r="5"/>
<text class="t" x="139.7" y="145.3">1.16</text>
<circle class="f2" cx="257.2" cy="83.3" r="5"/>
<text class="t" x="265.2" y="103.3">1.63</text>
<text class="t" x="60" y="24">mức tăng do may rủi (độ lệch chuẩn)</text>
<text class="t tc" x="320" y="272">số cấu hình đã thử, tất cả tốt như nhau</text>
</svg>
<figcaption>Hình 1. Mức tăng bạn nên chờ đợi chỉ từ may rủi, khi người ta báo cáo cái tốt nhất trong nhiều cấu hình tốt ngang nhau (tính toán, với điểm số độc lập theo phân phối chuẩn). Với 12 cấu hình, nó là 1.63 độ lệch chuẩn. Vài cấu hình đầu tiên đem lại nhiều may mắn nhất: chỉ chọn cái tốt hơn trong 2 đã cho 0.56 độ lệch chuẩn, còn đi từ 20 lên 30 cấu hình chỉ thêm 0.17.</figcaption>
</figure>

### Tìm những gì không có mặt {#look-for-what-is-not-there}

Lỗi nằm trên trang giấy dễ thấy hơn những thứ bị thiếu. Một thí nghiệm ở BMJ, một tạp chí y khoa, cho thấy review khó đến mức nào. Các nhà nghiên cứu cài chín lỗi lớn vào mỗi bài trong ba bài báo rồi gửi cho vài trăm reviewer của tạp chí. Trung bình, reviewer chỉ báo được khoảng ba trong chín lỗi (Schroter et al., 2008).

Hình 2 cho thấy đó là những lỗi nào. Lỗi được phát hiện nhiều nhất nằm ở thiết kế chính: cách chia người vào các nhóm được so sánh bị thiên lệch, nên các nhóm có thể đã khác nhau ngay từ đầu. 58% reviewer báo lỗi này. Chỉ 29% báo rằng abstract không khớp với kết quả, và chỉ 7% báo rằng phần chữ không khớp với bảng. Hai lỗi sau này không cần kiến thức y khoa. Bạn tìm ra chúng bằng cách so các con số ở hai nơi.

<figure class="nb-fig">
<svg viewBox="0 0 640 316" width="640" role="img" aria-label="Biểu đồ cột về tỉ lệ reviewer báo được từng lỗi cài vào, từ 58 phần trăm với lỗi chia nhóm thiên lệch xuống còn 7 phần trăm với lỗi phần chữ không khớp với bảng">
<line class="ax" x1="240" y1="14" x2="240" y2="288"/>
<text class="ts tc" x="240" y="306">0%</text>
<line class="grid" x1="360" y1="14" x2="360" y2="288"/>
<text class="ts tc" x="360" y="306">20%</text>
<line class="grid" x1="480" y1="14" x2="480" y2="288"/>
<text class="ts tc" x="480" y="306">40%</text>
<line class="grid" x1="600" y1="14" x2="600" y2="288"/>
<text class="ts tc" x="600" y="306">60%</text>
<rect class="f1" x="240" y="20" width="348" height="18"/>
<text class="t" text-anchor="end" x="230" y="34">chia nhóm bị thiên lệch</text>
<text class="t" x="594" y="34">58%</text>
<rect class="f1" x="240" y="47" width="258" height="18"/>
<text class="t" text-anchor="end" x="230" y="61">kết luận đi quá xa</text>
<text class="t" x="504" y="61">43%</text>
<rect class="f1" x="240" y="74" width="258" height="18"/>
<text class="t" text-anchor="end" x="230" y="88">tỉ lệ phản hồi thấp</text>
<text class="t" x="504" y="88">43%</text>
<rect class="f1" x="240" y="101" width="228" height="18"/>
<text class="t" text-anchor="end" x="230" y="115">số người không khớp</text>
<text class="t" x="474" y="115">38%</text>
<rect class="f1" x="240" y="128" width="198" height="18"/>
<text class="t" text-anchor="end" x="230" y="142">lý do nghiên cứu yếu</text>
<text class="t" x="444" y="142">33%</text>
<rect class="f1" x="240" y="155" width="180" height="18"/>
<text class="t" text-anchor="end" x="230" y="169">thước đo chưa được kiểm chứng</text>
<text class="t" x="426" y="169">30%</text>
<rect class="f1" x="240" y="182" width="174" height="18"/>
<text class="t" text-anchor="end" x="230" y="196">abstract không khớp kết quả</text>
<text class="t" x="420" y="196">29%</text>
<rect class="f1" x="240" y="209" width="168" height="18"/>
<text class="t" text-anchor="end" x="230" y="223">không giải thích cỡ mẫu</text>
<text class="t" x="414" y="223">28%</text>
<rect class="f1" x="240" y="236" width="144" height="18"/>
<text class="t" text-anchor="end" x="230" y="250">bỏ bớt người khi phân tích</text>
<text class="t" x="390" y="250">24%</text>
<rect class="f2" x="240" y="263" width="42" height="18"/>
<text class="t" text-anchor="end" x="230" y="277">phần chữ không khớp bảng</text>
<text class="t" x="288" y="277">7%</text>
<rect class="f1" x="470" y="236" width="12" height="12"/>
<text class="ts" x="488" y="246">lỗi lớn</text>
<rect class="f2" x="470" y="258" width="12" height="12"/>
<text class="ts" x="488" y="268">lỗi nhỏ</text>
</svg>
<figcaption>Hình 2. Tỉ lệ reviewer báo được từng lỗi cài vào, lấy trung bình trên ba bài báo và ba nhóm nghiên cứu: chín lỗi lớn, và một trong năm lỗi nhỏ (cam).
<span class="nb-credit">Dữ liệu: Schroter et al. (2008), <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC2586872/">What errors do peer reviewers detect, and does training improve their ability to detect them?</a>, Table 5. Trung bình không trọng số. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

Vì vậy đừng trông chờ rằng mình sẽ tình cờ nhận ra những lỗi như vậy trong lúc đọc. Hãy dùng một danh sách kiểm tra ngắn, vào lúc cuối, khi bạn nghĩ mình đã xong:

- Các con số trong abstract, phần chữ và bảng có khớp nhau không?
- Một người hoài nghi sẽ chờ đợi phép so sánh nào, và nó có ở đó không?
- Bài có cho thấy các trường hợp thất bại không, hay chỉ có trung bình và ví dụ chọn lọc?
- Đã chạy bao nhiêu lần, mỗi phương pháp được thử bao nhiêu cấu hình, và tập test có bị dùng để chọn giữa chúng không? ([[Experiments and Statistics]])
- Kết luận có đi xa hơn dữ liệu không: sang ngôn ngữ khác, mô hình lớn hơn, người dùng thật?

### Nghi ngờ cả chính mình {#doubt-yourself-as-well}

Điểm bạn cho cũng phụ thuộc một phần vào may rủi và sở thích. Năm 2014, hội nghị machine learning NeurIPS cho hai nhóm reviewer riêng biệt cùng đánh giá một số bài báo, để xem họ đồng ý với nhau đến đâu. Khi thí nghiệm đó được phân tích lại, khoảng một nửa mức dao động trong điểm chất lượng đến từ ý kiến riêng của reviewer chứ không từ bài báo (Cortes and Lawrence, 2021). Một nguồn của những ý kiến như vậy là các câu phản đối vội vàng, gán cho bài nào cũng được. Hướng dẫn của ACL Rolling Review, hệ thống review chung của các hội nghị lớn về xử lý ngôn ngữ, có một danh sách những câu kiểu này, mà cả reviewer nhiều kinh nghiệm cũng mắc. Trước khi viết một câu như vậy, hãy tự hỏi cần thêm gì để nó thành một góp ý thật sự:

| Phản xạ | Sai ở đâu | Khi nào thì hợp lý |
| --- | --- | --- |
| "Không mới" | Không có tài liệu tham khảo thì không ai kiểm tra được | Bạn nêu tên bài báo và phần bị trùng |
| "Không đạt state of the art" (không phải điểm cao nhất từ trước đến nay) | Một bài báo có thể dạy ta điều gì đó mà không cần có điểm cao nhất | Tác giả tuyên bố là họ có điểm cao nhất |
| "Quá đơn giản" | Phương pháp đơn giản dễ dùng và dễ tin hơn | Còn một cách đơn giản hơn nữa mà chưa được so sánh |
| "Hiển nhiên" | Nhiều phát hiện chỉ có vẻ hiển nhiên sau khi đã biết | Bạn chỉ ra được nơi nó đã được kiểm chứng |
| "Họ nên thử thêm X" | Lúc nào cũng còn một thí nghiệm nữa để làm | Thiếu X thì một luận điểm sụp đổ |
| "Tác giả thừa nhận một hạn chế" | Bạn đang phạt sự trung thực | Hạn chế đó đánh đổ luận điểm chính |

Thêm hai phép thử nữa. Nếu kết quả đúng như bạn vẫn tin, bạn có nêu phản đối này không? Nếu bài báo đến từ một nhóm bạn ngưỡng mộ, bạn có nêu nó không? Nếu một trong hai câu trả lời là không, thì phản đối đó đến từ bạn chứ không phải từ bài báo.

## Quyết định điều gì quan trọng {#decide-what-matters}

Đến đây bạn đã có cả một trang nghi ngờ, và chúng không ngang nhau. Hãy phân loại từng cái bằng hai câu hỏi: nó có đe dọa một luận điểm trung tâm không, và điều gì sẽ giải quyết được nó (Hình 3)?

<figure class="nb-fig">
<svg viewBox="0 0 680 246" width="680" role="img" aria-label="Sơ đồ quyết định. Một nghi ngờ trước hết gặp câu hỏi nó có đe dọa luận điểm trung tâm không. Nếu không, đó là lỗi nhỏ hoặc gợi ý. Nếu có, câu hỏi tiếp theo là điều gì giải quyết được nó: bài báo đã giải quyết thì bỏ qua; một câu trả lời ngắn là đủ thì hỏi tác giả; cần bằng chứng mới hoặc luận điểm yếu hơn thì đó là vấn đề chính">
<rect class="fm" x="4" y="84" width="108" height="52" rx="4"/>
<text class="tb tc" x="58.0" y="106.0">một nghi ngờ</text>
<text class="t tc" x="58.0" y="124.0">trong ghi chép</text>
<line class="cm" x1="112" y1="110" x2="144" y2="110"/>
<path class="cm" d="M137 105 L144 110 L137 115"/>
<rect class="f1" fill-opacity="0.16" x="146" y="84" width="124" height="52" rx="4"/>
<text class="t tc" x="208" y="106">Có đe dọa luận</text>
<text class="t tc" x="208" y="124">điểm trung tâm?</text>
<line class="cm" x1="270" y1="110" x2="314" y2="110"/>
<path class="cm" d="M307 105 L314 110 L307 115"/>
<text class="ts tc" x="292" y="102">có</text>
<rect class="f1" fill-opacity="0.16" x="316" y="84" width="124" height="52" rx="4"/>
<text class="t tc" x="378" y="106">Điều gì giải</text>
<text class="t tc" x="378" y="124">quyết được nó?</text>
<line class="cm" x1="208" y1="136" x2="208" y2="182"/>
<path class="cm" d="M203 175 L208 182 L213 175"/>
<text class="ts" x="216" y="162">không</text>
<rect class="fm" x="146" y="184" width="124" height="52" rx="4"/>
<text class="tb tc" x="208.0" y="206.0">lỗi nhỏ</text>
<text class="t tc" x="208.0" y="224.0">hoặc gợi ý</text>
<path class="cm" d="M456 110 V36 H466"/>
<line class="cm" x1="464" y1="36" x2="474" y2="36"/>
<path class="cm" d="M467 31 L474 36 L467 41"/>
<rect class="fm" x="476" y="10" width="200" height="52" rx="4"/>
<text class="ts tc" x="576" y="30">bài báo đã giải quyết</text>
<text class="tb tc" x="576" y="49">bỏ qua</text>
<line class="cm" x1="440" y1="110" x2="474" y2="110"/>
<path class="cm" d="M467 105 L474 110 L467 115"/>
<rect class="f1" fill-opacity="0.16" x="476" y="84" width="200" height="52" rx="4"/>
<text class="ts tc" x="576" y="104">một câu trả lời ngắn</text>
<text class="tb tc" x="576" y="123">câu hỏi cho tác giả</text>
<path class="cm" d="M456 110 V184 H466"/>
<line class="cm" x1="464" y1="184" x2="474" y2="184"/>
<path class="cm" d="M467 179 L474 184 L467 189"/>
<rect class="f2" fill-opacity="0.16" x="476" y="158" width="200" height="52" rx="4"/>
<text class="ts tc" x="576" y="178">bằng chứng mới, hoặc nói nhẹ đi</text>
<text class="tb tc" x="576" y="197">vấn đề chính</text>
</svg>
<figcaption>Hình 3. Phân loại một nghi ngờ (sơ đồ). Chỉ những nghi ngờ rơi vào ô dưới cùng bên phải mới nên quyết định bạn đề nghị nhận hay từ chối bài.</figcaption>
</figure>

Với *Easy First*:

- **Vấn đề chính:** phương pháp mới được thử 12 cấu hình còn baseline chỉ một, mỗi bên chạy một lần. Nếu mức cải thiện là do may rủi thì kết quả chính của bài báo không còn nữa.
- **Vấn đề chính:** không so sánh với việc sắp xếp theo độ dài. Nếu cách đó cũng tốt như vậy thì không cần đến mô hình lớn hơn.
- **Sửa luận điểm:** độ bền vững với tiếng ồn chưa hề được kiểm tra. Tác giả có thể kiểm tra, hoặc xóa câu đó.
- **Câu hỏi:** cấu hình tốt nhất có phải được chọn trên dữ liệu test không?
- **Lỗi nhỏ:** Figure 2 của bài báo thiếu nhãn trục.

Hãy giữ danh sách vấn đề chính thật ngắn. Trong một danh sách mười lăm điểm, những điểm quan trọng rất khó thấy, và tác giả có thể trả lời mười hai điểm dễ rồi bỏ qua ba điểm đáng kể.

Sau đó, hãy đánh giá giá trị của bài báo tách khỏi tính đúng đắn của nó. Các hội nghị như NeurIPS hỏi về bốn điều: chất lượng (công trình có vững không?), độ rõ ràng (có được giải thích tốt không?), tầm quan trọng (người khác có dùng nó hoặc làm tiếp từ nó không?) và tính độc đáo (có gì mới?). Một bài báo có thể đúng mà đóng góp rất ít, hoặc còn dang dở mà thay đổi cách mọi người nghĩ. Hãy hỏi: đọc xong bài này, người đọc làm được hay hiểu được điều gì mà trước đó thì không?

## Viết bản review {#write-the-review}

Mỗi nơi có một mẫu riêng, nhưng thứ tự sau dùng được gần như ở mọi nơi:

1. **Tóm tắt.** Hai đến bốn câu trung lập. Nếu tác giả đọc mà không đồng ý với phần này thì bạn đã hiểu sai điều gì đó, nên hãy đọc lại bài.
2. **Điểm mạnh.** Phải cụ thể. Chúng cho area chair biết sẽ mất gì nếu bài bị từ chối.
3. **Vấn đề chính**, quan trọng nhất đứng trước. Với mỗi vấn đề: bài báo khẳng định gì, thiếu gì, vì sao đáng kể, và làm gì thì giải quyết được.
4. **Câu hỏi** mà câu trả lời có thể khiến bạn đổi ý.
5. **Lỗi nhỏ**, ghi rõ là không ảnh hưởng đến quyết định.
6. **Đề nghị** (nhận hay từ chối, thường dưới dạng điểm số), kèm một hoặc hai lý do đã quyết định nó, và bạn chắc chắn đến đâu. Hãy nói ra nếu có phần nào của lĩnh vực mà bạn không nắm rõ.

Một góp ý tốt cho tác giả biết họ có thể làm gì. Một góp ý dở thì không:

| Thay vì | Hãy viết |
| --- | --- |
| "Thí nghiệm yếu." | "Table 1 chỉ báo cáo một lần chạy cho mỗi phương pháp. Xin báo cáo ít nhất năm seed cho baseline và cấu hình tốt nhất, vì mức cải thiện 0.6 điểm gần bằng mức do may rủi khi chọn cái tốt nhất trong 12 lần chạy." |
| "Không mới." | "Deep Speech 2 (Section 3.3) đã sắp xếp theo độ dài trong epoch đầu. Xin giải thích điểm độ khó học được đem lại thêm gì, và so sánh với cách đó." |
| "Viết không rõ." | "Tôi không biết 'độ khó' ở Section 3 được tính một lần hay cập nhật trong lúc huấn luyện. Chi phí ở Section 5 phụ thuộc vào điều này." |
| "Tác giả không hiểu rằng..." | "Bài báo chưa bàn đến..." Hãy viết về bài báo, không phải về con người. |

Dưới đây là một bản review ngắn nhưng đầy đủ cho bài báo bịa ở trên:

> **Tóm tắt.** Bài báo hỏi liệu thứ tự các ví dụ huấn luyện, thường là ngẫu nhiên, có thể do một mô hình mạnh hơn chọn hay không. Các đoạn ghi âm được một mô hình nhận dạng lớn hơn chấm điểm và đưa vào từ dễ đến khó. Trên một tập dữ liệu, tỉ lệ lỗi từ giảm từ 12.0% xuống 11.4%.
>
> **Điểm mạnh.** Câu hỏi thiết thực, và phương pháp không đòi hỏi thay đổi mô hình. Phần mô tả đủ rõ để tôi có thể tự cài đặt.
>
> **Vấn đề chính.** (1) Phương pháp đề xuất được tinh chỉnh qua 12 cấu hình còn baseline chỉ một, mỗi bên chạy một lần. Với dao động giữa các lần chạy khoảng 0.3 điểm, cái tốt nhất trong 12 cấu hình ngang nhau sẽ trông tốt hơn khoảng 0.5 điểm chỉ nhờ may rủi. Tinh chỉnh như nhau và chạy năm seed cho cả hai sẽ giải quyết được điểm này. (2) Các đoạn dễ nhiều khả năng là các đoạn ngắn, mà sắp xếp theo độ dài là kỹ thuật đã biết (Amodei et al., 2015). Thiếu baseline này, tôi không biết có thật sự cần mô hình lớn hơn không. (3) Abstract khẳng định mô hình bền vững với tiếng ồn, nhưng mọi phép thử đều dùng ghi âm sạch. Xin kiểm tra điều này hoặc bỏ luận điểm đó.
>
> **Câu hỏi.** Cấu hình tốt nhất được chọn trên dữ liệu validation hay test? Chấm điểm toàn bộ tập huấn luyện tốn bao nhiêu so với huấn luyện?
>
> **Lỗi nhỏ, không ảnh hưởng đến điểm.** Trục đứng của Figure 2 không có nhãn.
>
> **Đề nghị.** Từ chối ở dạng hiện tại, vì kết quả chính có thể chỉ là do tinh chỉnh. Tôi sẽ nâng điểm nếu mức cải thiện vẫn còn theo điều kiện (1) và vượt baseline ở (2). Mức tự tin: cao về thí nghiệm, trung bình về các công trình trước trong ngành tiếng nói.

Bản review này lịch sự, từng câu trong đó đều có thể đối chiếu với bài báo, và nó nói cho tác giả biết chính xác điều gì sẽ khiến reviewer đổi ý. Nó tốt không phải vì độ dài, dù độ dài đúng là dễ gây ấn tượng. Trong một thí nghiệm có đối chứng ở NeurIPS 2022, người ta chấm chất lượng các bản review trên thang 7 điểm. Một số bản đã bị kéo dài bằng những đoạn chữ không thêm thông tin gì, và chúng được chấm cao hơn bản gốc gần nửa điểm (Goldberg et al., 2023). Vì vậy một bản review dài, kể cả của chính bạn, chưa chắc là một bản review tốt.

## Sau khi tác giả trả lời {#after-the-authors-reply}

Ở nhiều hội nghị, tác giả được trả lời các bản review trước khi có quyết định. Hãy đọc phần trả lời của họ như thể bạn mong mình sai. Với từng vấn đề, ghi rõ nó đã được giải quyết, giải quyết một phần hay vẫn còn đó, và vì sao. Câu "Tôi đã đọc phần trả lời và giữ nguyên điểm" làm uổng công của tác giả, vì nó không nói còn thiếu điều gì. Nếu bạn đòi ba thứ và nhận đủ cả ba, hãy nâng điểm, hoặc giải thích vì sao không.

Sau đó đọc các bản review khác. Nếu một reviewer khác thấy điều bạn bỏ sót, hãy nói ra. Nếu không đồng ý, hãy lập luận từ bài báo chứ không phải từ điểm số. Đổi ý vì bằng chứng là review tốt. Đổi ý vì mình là thiểu số thì không.

Có những quy định không phải muốn theo hay không cũng được:

- **Bảo mật.** Không chia sẻ bài báo, cũng không dùng ý tưởng trong đó trước khi nó được công bố.
- **Xung đột lợi ích.** Hãy khai báo nếu bạn có lý do riêng để thiên vị hoặc chống lại bài báo, chẳng hạn vì một tác giả là đồng nghiệp của bạn. Nhiều nơi giấu tên tác giả với reviewer, nên đừng tìm xem họ là ai.
- **Mô hình ngôn ngữ.** Một mô hình ngôn ngữ lớn (LLM) như ChatGPT có được phép giúp viết review hay không thì tùy nơi và tùy năm. Ở hội nghị ICML 2026, mỗi reviewer được phân vào quy định cấm LLM hoặc quy định cho dùng hạn chế. ICLR 2027 cho phép hỗ trợ nhưng bắt buộc khai báo, kèm theo bản đánh giá do chính bạn viết. Dán một bài báo còn bảo mật vào một dịch vụ bên ngoài có thể vi phạm quy định đầu tiên trong danh sách này. Còn một lý do thực tế để cẩn thận: khi người ta cài lỗi vào các bài báo machine learning, ba mô hình hàng đầu với cùng một prompt tìm được 64%, 44% và 11% số lỗi (Zubeldia et al., 2026). Vậy ngay cả mô hình tốt nhất trong ba cũng bỏ sót hơn một phần ba số lỗi. Và nếu để mô hình đưa ra ý kiến thay mình, bạn không được tập tự đưa ra ý kiến.

## Rèn luyện thế nào {#how-to-train}

Viết review có học được không? Hai nghiên cứu giúp trả lời câu hỏi này. Thí nghiệm cài lỗi ở BMJ cũng cho một số reviewer dự một khóa đào tạo ngắn, và nó chỉ tác động nhẹ đến số lỗi họ tìm được. Thí nghiệm kia diễn ra ở hội nghị ICML năm 2020. Các tình nguyện viên, hơn 90% là sinh viên hoặc người mới tốt nghiệp, mỗi người review một bài để thi tuyển. 52 người viết tốt nhất được mời tham gia và được hướng dẫn trong suốt quá trình, và review của họ được đánh giá *tốt hơn* review của các reviewer thông thường (Stelmakh et al., 2020). Họ vừa được tuyển chọn vừa được hướng dẫn, nên nghiên cứu này không chứng minh rằng chỉ hướng dẫn thôi là đủ. Nhưng nó cho thấy bạn không cần thâm niên mới review tốt được. Gộp lại, hai nghiên cứu gợi ý rằng một khóa học ngắn thay đổi rất ít, và luyện tập nhiều lần, có phản hồi, là cách đáng thử hơn.

Cái khó nằm ở phản hồi, vì reviewer hiếm khi biết mình đã bỏ sót gì. Các bài tập sau tạo ra phản hồi đó:

**1. Review trước, so sánh sau.** Chọn một bài trên OpenReview, trang web nơi những hội nghị như ICLR công bố bài báo cùng với các bản review. Khoan xem các bản review. Hãy tự viết bản của mình, có cho điểm. Rồi mới đọc review thật, phần trả lời của tác giả và quyết định cuối cùng. Với mỗi điểm bạn bỏ sót, ghi lại *vì sao*: bạn không biết công trình trước, không kiểm tra bảng, hay đã tin lời abstract. Nếu chỉ làm một bài tập, hãy làm bài này, vì các bản review thật cho bạn biết mình đã bỏ sót gì. Chúng không hoàn hảo, nên hãy ghi cả những chỗ bạn nghĩ reviewer sai.

**2. Một luận điểm trong mười lăm phút.** Lấy một câu trong abstract. Viết ba lời giải thích khác, và với mỗi lời giải thích, một thí nghiệm sẽ cho kết quả khác đi nếu nó đúng. Rồi xem bài báo có làm thí nghiệm đó không.

**3. Dự đoán trước khi xem.** Đọc xong phần phương pháp thì dừng lại. Viết ra những thí nghiệm bạn chờ đợi và kết quả nào sẽ thuyết phục được bạn. Rồi mới lật trang và so sánh. Thí nghiệm có trong danh sách của bạn mà không có trong bài có thể là một lỗ hổng trong bằng chứng của họ. Thí nghiệm có trong bài mà không có trong danh sách của bạn là một ý tưởng để dùng lần sau.

**4. Lập luận cho cả hai phía.** Viết lý lẽ mạnh nhất để nhận bài, rồi lý lẽ mạnh nhất để từ chối, mỗi bên nửa trang. Nếu một bên khó viết hơn hẳn, hãy tìm ở đó xem mình chưa hiểu điều gì.

**5. Đổi vai.** Alec Jacobson và Colin Raffel tổ chức các seminar trong đó mọi sinh viên đọc cùng một bài nhưng mỗi người một vai: reviewer, nhà khảo cổ (trước và sau bài này có gì), nhà nghiên cứu (bước tiếp theo là gì), người làm ứng dụng (bạn có trả tiền cho nó không?), hacker (dựng một phiên bản nhỏ). Với hai ba người bạn, tuần nào cũng làm được. Nếu một mình, hãy đổi vai theo từng bài.

**6. Cài lỗi.** Đổi bài báo với một người bạn, sau khi mỗi người đã sửa vài chỗ: một con số trong abstract, một baseline bị bỏ đi, một kết luận đi quá xa. Xem bạn tìm được bao nhiêu. Đây là một phiên bản nhỏ của thí nghiệm BMJ, và giống như các reviewer ở đó, có lẽ bạn cũng sẽ bỏ sót vài lỗi.

**7. Review bản thảo của chính mình.** Để nó đó vài ngày, rồi viết một bản review thật, có cả đề nghị nhận hay từ chối. Mỗi lời giải thích khác mà bạn tìm ra cho biết cần chạy thí nghiệm nào tiếp theo.

Một kế hoạch cho hai tháng, mỗi tuần ba đến bốn giờ. Bản review để luyện tập có thể ngắn hơn bản thật: một trang, chỉ xét các luận điểm chính.

| Tuần | Luyện tập | Bạn có thể đi tiếp khi |
| --- | --- | --- |
| 1–2 | Bài tập 2, bốn lần mỗi tuần, trên những bài bạn đã biết | Bạn tự nghĩ ra một lời giải thích khác mà không cần nhắc |
| 3–5 | Bài tập 1 và 3, mỗi tuần một bài | Bạn tìm được phần lớn các vấn đề chính mà các reviewer thật cùng nêu |
| 6–7 | Bài tập 4 và 5, mỗi tuần một bài, cùng người khác nếu được | Bạn bảo vệ được một bài mà mình không thích |
| 8 | Bài tập 7, trên bài của bạn hoặc của một người bạn | Bạn sửa được một điều gì đó nhờ nó |

Hãy giữ một **nhật ký bỏ sót**, mỗi lần một dòng: bài báo nào, bạn bỏ sót gì, và thuộc loại nào. Sau mười bài, một quy luật sẽ hiện ra. Có người không bao giờ kiểm tra phần tinh chỉnh, có người chẳng bao giờ mở phụ lục. Biến ba kiểu bỏ sót hay gặp nhất của bạn thành những câu hỏi đứng đầu danh sách kiểm tra riêng. Sau đó hãy tìm cơ hội viết bản review thật đầu tiên: cho một workshop (cuộc gặp nhỏ hơn, thường tổ chức cạnh một hội nghị), hoặc cho một bài mà người hướng dẫn của bạn đang review, nếu nơi đó cho phép bạn phụ giúp và tên bạn được khai báo.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một bài báo viết: "Bước làm sạch dữ liệu của chúng tôi tăng accuracy từ 81.0% lên 82.1%, chứng tỏ nhiễu nhãn đang kìm hãm mô hình." Hãy tách các luận điểm, và nêu một lời giải thích khác cho luận điểm thứ hai.</summary>

Luận điểm thứ nhất là con số: accuracy tăng 82.1 − 81.0 = 1.1 điểm. Luận điểm thứ hai là nguyên nhân: nhiễu nhãn, tức những ví dụ huấn luyện bị gán nhãn sai, đang kìm hãm mô hình. Nhưng giả sử bước làm sạch đã bỏ các ví dụ đáng ngờ. Khi đó nó cũng làm tập dữ liệu nhỏ đi, có thể đã bỏ cả những ví dụ khó hoặc lạ dù được gán nhãn đúng, và có thể đã thay đổi số ví dụ của mỗi lớp. Bất cứ điều nào trong số này cũng có thể làm điểm số thay đổi. Hai thí nghiệm giúp phân biệt chúng. Hãy bỏ ngẫu nhiên cùng số lượng ví dụ ở mỗi lớp. Nếu accuracy cũng tăng như vậy thì nhãn không phải là lý do. Hoặc hãy sửa các nhãn sai mà không bỏ ví dụ nào. Nếu lúc này accuracy tăng thì nhãn chính là lý do.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Các lần chạy dao động với độ lệch chuẩn 0.2 điểm. Tác giả thử 5 biến thể và báo cáo cái tốt nhất, cao hơn baseline 0.9 điểm. "Có thể đây là do may rủi khi chọn" có phải là vấn đề chính không?</summary>

Tự nó thì không. Nếu cả 5 biến thể chỉ tốt ngang baseline, biến thể tốt nhất trung bình vẫn trông tốt hơn 1.16 độ lệch chuẩn (đọc ở mức 5 cấu hình trong Hình 1). Ở đây một độ lệch chuẩn là 0.2 điểm, nên may rủi cho khoảng $$1.16 \times 0.2 = 0.23$$ điểm, chừng một phần tư của mức 0.9 được báo cáo. Bạn có thể đề nghị chạy thêm seed như một cải thiện. Sau đó hãy tìm một lời giải thích có thể tạo ra cả 0.9 điểm, như baseline tinh chỉnh kém hoặc có thông tin thêm.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn viết: "Phương pháp mới chỉ thử trên ảnh; tác giả nên thêm văn bản và âm thanh." Khi nào đây là vấn đề chính, khi nào chỉ là gợi ý?</summary>

Tùy vào luận điểm. Nếu bài báo nói phương pháp dùng được cho mọi loại dữ liệu thì các phép thử trên ảnh chưa cho thấy nó dùng được cho văn bản hay âm thanh, nên tác giả phải thử ở đó hoặc thu hẹp luận điểm. Nếu bài báo nói "cho ảnh" thì đây là gợi ý cho công việc sau này và không nên làm giảm điểm.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn đọc một bài báo và không thấy gì sai. Bạn làm gì trước khi viết "strong accept"?</summary>

Không thấy gì sai chưa có nghĩa là không có gì sai. Reviewer trong thí nghiệm BMJ tìm được khoảng ba trong chín lỗi cài vào và bỏ sót sáu lỗi còn lại, tức hai phần ba. Hãy đi hết danh sách kiểm tra những thứ bị thiếu, so abstract với các bảng, và viết lý lẽ mạnh nhất để từ chối. Nếu vẫn không thấy vấn đề chính nào, hãy đề nghị nhận bài và nói bạn đã kiểm tra gì. "Tôi đã kiểm tra chứng minh của Theorem 1 và phép so sánh ở Table 2" cho area chair biết lời khen của bạn dựa trên điều gì.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Hai reviewer kia cho điểm cao, còn bạn cho điểm thấp vì baseline chưa được tinh chỉnh. Tác giả trả lời bằng một baseline đã tinh chỉnh, và mức cải thiện giảm từ 2 điểm xuống 1.5, với các khoảng tin cậy không chồng lên nhau. Bạn làm gì?</summary>

Bạn lo đúng, vì việc tinh chỉnh baseline đã lấy đi 0.5 điểm của mức cải thiện. 1.5 điểm còn lại lớn hơn dao động giữa các lần chạy, vì ngay cả khoảng tin cậy của hai phương pháp cũng không chồng lên nhau. Vậy luận điểm vẫn đúng với mức nhỏ hơn một chút. Hãy nói đúng như vậy, yêu cầu thay số cũ bằng số mới trong bài, và nâng điểm. Lý do để đổi điểm là thí nghiệm mới, không phải hai điểm số kia.

</details>

## Tìm hiểu thêm {#learn-more}

- Foerster and Rocktäschel, [How to ML Review](https://docs.google.com/document/d/1ApQjLIP29vHhs3uOWO3V6sn0GLJnPPfAPdeoz5_Kwys/): hướng dẫn thực tế từ lúc nhận lời mời đến lúc thảo luận, có link tới một chuỗi review thật rất tốt.
- Michael Bernstein (Stanford CS 197), [Publication Culture and Peer Review](https://hci.stanford.edu/courses/cs197/slides/09-peer-review.pdf): phương pháp ba câu hỏi.
- Stanford CS 326, [review guidelines](https://web.stanford.edu/class/cs326/review.html): mẫu review một trang cho mỗi bài báo trong môn học, rất hợp để tự luyện.
- [ICLR 2026 Reviewer Guide](https://iclr.cc/Conferences/2026/ReviewerGuide): quy trình từng bước và hai bản review mẫu đầy đủ, một tích cực và một tiêu cực.
- [ACL Rolling Review guidelines](https://aclrollingreview.org/reviewerguidelines): danh sách đầy đủ các phản đối lười biếng, kèm lý do vì sao mỗi cái là vấn đề.
- [NeurIPS 2026 reviewing guidelines](https://neurips.cc/Conferences/2026/ReviewerGuidelines): tiêu chí thay đổi thế nào với bài lý thuyết, bài ứng dụng và bài có kết quả âm.
- Jacobson and Raffel, [Role-Playing Paper-Reading Seminars](https://colinraffel.com/blog/role-playing-seminar.html): cách tổ chức một nhóm đọc mà ai cũng có việc.
- [Rapoport's rules](https://www.themarginalian.org/2014/03/28/daniel-dennett-rapoport-rules-criticism/) theo cách trình bày của Dennett: phê bình sao cho công bằng.
- Bằng chứng về việc review: [Schroter et al. (2008)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2586872/) về các lỗi reviewer bỏ sót, [Stelmakh et al. (2020)](https://arxiv.org/abs/2011.15050) về reviewer mới, [Cortes and Lawrence (2021)](https://arxiv.org/abs/2109.09774) về tính chủ quan, [Goldberg et al. (2023)](https://arxiv.org/abs/2311.09497) về việc đánh giá các bản review, và [Zubeldia et al. (2026)](https://arxiv.org/abs/2611.17052) về reviewer AI.
- Quy định về dùng AI: [ICML 2026 reviewer instructions](https://icml.cc/Conferences/2026/ReviewerInstructions) và [ICLR 2027 policy for reviewers](https://iclr.cc/Conferences/2027/AIPolicyForReviewers).
- Công trình trước được nhắc trong ví dụ: [Amodei et al. (2015)](https://arxiv.org/abs/1512.02595), Deep Speech 2, Section 3.3.
