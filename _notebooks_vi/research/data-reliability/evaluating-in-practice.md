---
title: Evaluating Prediction Models in Practice
subtitle: "Đánh giá mô hình dự đoán trong thực tế"
updated: 2027-01-02
order: 7
tags: [evaluation, data-reliability]
aliases: [External Validation, Decision Curve Analysis, Net Benefit]
---
> **Vì sao quan trọng?** Một mô hình có thể xếp hạng rất tốt trên tập test, tức là xếp ca rủi ro lên trên ca an toàn, mà vẫn vô ích, thậm chí gây hại, khi người ta hành động theo nó. Kết quả còn phụ thuộc vào ngưỡng quyết định, tức mức xác suất mà từ đó người ta hành động, vào việc mô hình có chạy tốt ở nơi mới không, vào việc người dùng phớt lờ hay quá tin nó, và vào việc dùng mô hình làm dữ liệu thay đổi ra sao. Bài này chỉ cách kiểm tra từng yếu tố đó.

**Cần biết trước:** [[Evaluation Metrics]] · [[Train, Validation and Test Sets]] · [[Distribution Shift]] · [[Calibration and Uncertainty]]<br>**Đọc tiếp:** [[Fairness in Machine Learning]] · [[Causal Inference]]
{: .nb-path}

## Điểm cao hơn chưa chắc kết quả tốt hơn {#a-better-score-is-not-a-better-outcome}

Booking.com so sánh 23 cặp mô hình, mỗi cặp gồm mô hình đang dùng và mô hình định thay thế. Với mỗi cặp, họ biết điểm offline, tức điểm trên dữ liệu test đã lưu, tăng bao nhiêu. Họ cũng biết kết quả kinh doanh thay đổi bao nhiêu trong một thí nghiệm ngẫu nhiên, trong đó khách truy cập nào gặp mô hình nào là do bốc thăm. Tương quan giữa hai con số là $$-0.1$$, với khoảng tin cậy 90% từ $$-0.45$$ đến $$0.27$$ (Bernardi et al., 2019). Tương quan bằng 1 nghĩa là hai con số luôn cùng tăng, còn bằng 0 nghĩa là chúng không có quan hệ tuyến tính. Vậy điểm cao hơn không báo trước kết quả tốt hơn. Đây chỉ là một trang web, nên không chắc nơi nào cũng vậy, nhưng là một lời nhắc đáng nhớ.

Khoảng cách này dễ hiểu nếu bạn viết ra những gì phải xảy ra trước khi một dự đoán giúp được ai đó:

1. đầu vào có sẵn và đúng **tại thời điểm ra quyết định**;
2. mô hình chạy tốt trên **chính những ca này**, không chỉ trên tập test;
3. kết quả của nó dẫn đến một **hành động khác** với điều người ta vốn sẽ làm;
4. hành động đó **làm kết cục tốt lên**.

Tập test chỉ kiểm tra một phần của bước 2. Hỏng bất kỳ bước nào thì lợi ích bằng không, dù AUC cao đến đâu. (AUC là xác suất mô hình xếp một ca dương ngẫu nhiên lên trên một ca âm ngẫu nhiên: 1 là hoàn hảo, 0.5 là đoán mò.)

Các trường học ở bang Wisconsin là một ví dụ rõ. Suốt một thập kỷ, một hệ thống cảnh báo sớm chấm điểm nguy cơ không học xong phổ thông của từng học sinh. Điểm số khá chính xác: khoảng 97% học sinh được xếp nguy cơ thấp tốt nghiệp đúng hạn, so với 70% ở nhóm nguy cơ cao. Nhưng việc bị gắn nhãn đó có giúp gì cho các em không? Perdomo et al. (2023) so sánh những học sinh ngay trên và ngay dưới ngưỡng phân chia hai nhãn. Điểm của các em gần như bằng nhau, nên nếu tỉ lệ tốt nghiệp khác nhau thì nguyên nhân phải là nhãn. Tác động ước lượng lên việc tốt nghiệp là $$+5\%$$, với khoảng tin cậy 95% từ $$-2\%$$ đến $$+12\%$$. Khoảng này chứa số 0, nên có thể nhãn chẳng có tác động gì. Xếp hạng thì tốt, nhưng chưa chứng minh được lợi ích.

Vì vậy, trước khi chọn metric, hãy viết một câu: *ai* xem kết quả, *lúc nào*, và *họ sẽ làm gì khác đi*. "Mỗi giờ, một chuyên viên chống gian lận xem mười giao dịch rủi ro nhất rồi gọi cho khách" thì đánh giá được. "Mô hình phát hiện gian lận" thì không.

## Bài test có giống công việc thật không? {#does-the-test-look-like-the-job}

Rò rỉ dữ liệu (data leakage), tức là bài test có thông tin mà lúc dùng thật sẽ không có, làm bài test dễ hơn thực tế ([[Train, Validation and Test Sets]]). Lỗi này rất phổ biến: Kapoor và Narayanan (2023) thấy nó được báo cáo ở 294 bài báo thuộc 17 lĩnh vực. Nhưng một tập test không có rò rỉ theo nghĩa thông thường vẫn có thể hỏi sai câu hỏi, theo hai cách.

**Dự đoán đến quá muộn.** Cảnh báo chỉ có ích khi người ta chưa biết. Một hệ thống cảnh báo sepsis (nhiễm trùng huyết, một phản ứng nguy hiểm của cơ thể với nhiễm trùng) dùng ở nhiều bệnh viện có AUC 0.62 khi tính cả các dự đoán đến tận lúc chẩn đoán chính thức. Nhưng bác sĩ thường nghi ngờ sepsis sớm hơn và bắt đầu điều trị, và các y lệnh của họ nằm ngay trong dữ liệu mà mô hình đọc. Chỉ tính các dự đoán đưa ra *trước* mọi dấu hiệu điều trị thì AUC là 0.47, không hơn đoán mò (Kamran et al., 2024). Một phần cái giỏi của mô hình thật ra là nhận thấy bác sĩ đã nhận thấy. Cách sửa: với mỗi ca, chốt thời điểm sẽ ra quyết định, rồi chỉ dùng những gì đã biết lúc đó.

**Các ca quá dễ.** Ca rõ ràng là ca dễ thu thập và dễ gán nhãn nhất. Lấy một máy phát hiện vết nứt (số liệu giả định) tìm được 95% vết nứt lớn và 50% vết nứt nhỏ như sợi tóc. Trên tập test có 80% là vết lớn, nó tìm được $$0.8 \times 0.95 + 0.2 \times 0.50 = 86\%$$. Khi kiểm tra định kỳ, 80% là vết nhỏ, nó chỉ tìm được $$0.2 \times 0.95 + 0.8 \times 0.50 = 59\%$$. Mô hình không đổi, chỉ tỉ lệ các loại ca thay đổi. Đây là **hiệu ứng phổ bệnh (spectrum effect)** (Usher-Smith et al., 2016). Hãy test trên những ca sẽ thực sự gặp, kể cả những ca lưng chừng.

## Sang nơi khác có còn chạy tốt không? {#will-it-work-somewhere-else}

| Kiểm chứng | Dữ liệu test | Trả lời câu hỏi |
|---|---|---|
| **Nội bộ** (internal) | Các ca giữ lại từ cùng nguồn | Mô hình có học được gì ngoài nhiễu không? |
| **Để riêng từng nơi** (leave one site out) | Lần lượt từng nơi, huấn luyện trên các nơi còn lại | Kết quả chênh nhau bao nhiêu giữa các nơi? |
| **Bên ngoài** (external) | Một nguồn không hề tham gia lúc xây dựng | *Ở đó* mô hình có chạy tốt không? |

Hãng làm hệ thống cảnh báo sepsis nói trên từng báo cáo AUC từ 0.76 đến 0.83. Một nhóm nghiên cứu độc lập đo tại một bệnh viện đại học thì được 0.63. Ở mức điểm mà từ đó hệ thống báo động trong nghiên cứu của họ, nó bỏ sót 67% bệnh nhân sepsis trong khi báo động cho 18% tổng số bệnh nhân (Wong et al., 2021).

Một lý do khiến kết quả tụt như vậy là mô hình học nơi chốn thay vì học bài toán. Zech et al. (2018) huấn luyện mô hình phát hiện viêm phổi trên ảnh X-quang của hai hệ thống bệnh viện. Một nơi có 34% ảnh là viêm phổi, nơi kia 1%. Vì thế, một ảnh từ nơi thứ nhất có khả năng là viêm phổi cao hơn hẳn. Chỉ cần xếp ảnh theo bệnh viện, không nhìn lá phổi nào, AUC trên dữ liệu gộp, tức ảnh của cả hai nơi, đã là 0.861. Mô hình đạt 0.931 trên ảnh test gộp, nhưng chỉ 0.815 ở bệnh viện thứ ba, nơi cách đi tắt này không giúp được gì. Vì vậy, hãy **báo cáo điểm số trong từng nơi**. Điểm gộp có thể thưởng cho mô hình chỉ vì nó nhận ra ca đó đến từ đâu.

Số lượng cũng quan trọng. Với một mô hình dự đoán nguy cơ trong bệnh viện, Riley et al. (2024) tính rằng 347 bệnh nhân là đủ để đo AUC, nhưng phải có 949 (trong đó 408 người có biến cố) mới kiểm tra được hiệu chuẩn (calibration) cho tử tế, tức là xem dự đoán 20% có thật sự xảy ra ở 20% số ca như vậy không. Quy tắc hay dùng chỉ đòi 100 ca có biến cố và 100 ca không. Nếu tập của bạn nhỏ, hãy nói rõ và đưa kèm khoảng tin cậy.

Mỗi lần kiểm chứng chỉ nói về một nhóm đối tượng, một giai đoạn và một cách dùng. Không có mô hình nào được "kiểm chứng" một lần là xong.

## Từ xác suất đến quyết định {#from-a-probability-to-a-decision}

### Ngưỡng đến từ hậu quả {#the-threshold-comes-from-the-consequences}

Bắt đầu bằng một câu bạn có thể hỏi bất kỳ người dùng nào: *"bạn chấp nhận bao nhiêu lần kiểm tra thừa để bắt được một lỗi thật?"* Giả sử câu trả lời là 9. Khi đó bắt được một lỗi đáng giá bằng 9 lần kiểm tra. Giờ xét 100 máy cùng nhận một xác suất có lỗi, và giả sử xác suất này đã hiệu chuẩn, nên ở mức 20% thì đúng là có 20 máy bị lỗi. Lợi ích được tính bằng số lần kiểm tra, và nên kiểm tra khi lợi ích lớn hơn số lần kiểm tra thừa:

| xác suất | lỗi thật | lợi ích | kiểm tra thừa | có kiểm tra không? |
|---|---|---|---|---|
| 20% | 20 | $$20 \times 9 = 180$$ | 80 | có |
| 10% | 10 | $$10 \times 9 = 90$$ | 90 | hòa vốn |
| 5% | 5 | $$5 \times 9 = 45$$ | 95 | không |

Vậy người dùng này nên hành động khi xác suất trên 10%. Ngưỡng đến từ câu trả lời 9, và mô hình không có vai trò gì trong đó.

**Tổng quát**, giả sử hành động đúng ca thật thì được $$B$$, hành động nhầm thì mất $$C$$. Với xác suất $$p$$ đã hiệu chuẩn, bạn được $$B$$ với xác suất $$p$$ và mất $$C$$ với xác suất $$1 - p$$. Nên hành động khi kết quả trung bình là dương, từ đó có ngưỡng $$p_t$$:

$$
p\,B - (1 - p)\,C > 0 \quad\Longleftrightarrow\quad p > p_t = \frac{C}{B + C} .
$$

Với người dùng ở trên, $$B = 9$$ và $$C = 1$$ lần kiểm tra, nên $$p_t = 1/(9 + 1) = 0.1$$. Mỗi người cân cái giá một khác, nên hãy đánh giá trên cả *một dải* ngưỡng.

### Net benefit {#net-benefit}

Cách quy đổi đó biến cả một kết quả test thành một con số. Với người dùng ở trên, 9 lần báo nhầm triệt tiêu một ca thật. Giả sử một mô hình được test trên 1,000 ca và hành động với 30 ca thật và 90 ca nhầm. Các ca nhầm triệt tiêu $$90/9 = 10$$ ca thật, nên còn lại $$30 - 10 = 20$$. Chia cho 1,000 ca, để so sánh được các tập test có cỡ khác nhau, ta được $$20/1000 = 0.02$$.

**Tổng quát**, gọi $$\mathrm{TP}$$ là số ca thật mà bạn hành động (true positive) và $$\mathrm{FP}$$ là số ca nhầm (false positive). Hành động với mọi ca trên $$p_t$$ trong $$n$$ ca test cho tổng cộng $$\mathrm{TP} \cdot B - \mathrm{FP} \cdot C$$. Chia cho $$B$$ để tính theo số ca thật, rồi chia cho $$n$$ để được giá trị trên mỗi ca. Với $$C/B = p_t/(1 - p_t)$$ từ công thức trên:

$$
\mathrm{NB}(p_t) = \frac{\mathrm{TP}}{n} - \frac{\mathrm{FP}}{n} \cdot \frac{p_t}{1 - p_t} .
$$

Đây là **net benefit** (lợi ích ròng; Vickers và Elkin, 2006). Thừa số $$p_t/(1 - p_t)$$ là một tỉ giá: nó cho biết một lần báo nhầm tốn bao nhiêu ca thật, với người dùng ở trên là $$1/9$$. Mô hình phải thắng hai đối thủ không tốn đồng nào để xây: **làm với tất cả** và **không làm với ai**.

### Tính tay trên một mô hình thật {#a-real-model-by-hand}

ADNEX ước lượng xác suất một khối u buồng trứng là ác tính, giúp chọn giữa phẫu thuật đơn giản và phẫu thuật mở rộng. Nó được kiểm tra trên 894 phụ nữ, trong đó 434 người có u ác tính (Van Calster et al., 2025). "Làm" ở đây nghĩa là mổ mở rộng. Ở ngưỡng 10%, tỉ giá là $$0.1/0.9 = 1/9$$. Làm với tất cả thì gồm đủ 434 người có ung thư và $$894 - 434 = 460$$ người không có, nên net benefit là $$434/894 - (460/894)/9$$; của mô hình cũng tính như vậy.

| Cách làm | TP | FP | Net benefit |
|---|---|---|---|
| Không làm với ai | 0 | 0 | 0 |
| Làm với tất cả | 434 | 460 | $$0.4855 - 0.5145/9 = 0.428$$ |
| Theo mô hình, trên 10% thì làm | 414 | 164 | $$0.4631 - 0.1834/9 = 0.443$$ |

Mô hình hơn 0.014 (tính trước khi làm tròn), nghe như chẳng đáng gì. Hãy đổi nó sang ngôn ngữ của quyết định. So với việc mổ mở rộng cho tất cả, mô hình giúp $$460 - 164 = 296$$ người khỏi một ca mổ thừa và bỏ sót $$434 - 414 = 20$$ ca ung thư. Ở ngưỡng này, một ca ung thư bị bỏ sót nặng bằng 9 ca mổ thừa, nên 20 ca bỏ sót triệt tiêu 180 trong số 296. Tính trên mỗi phụ nữ được kiểm tra, cân lại còn $$(296 - 9 \times 20)/894 = 0.13$$: tương đương với việc **cứ 100 người thì 13 người khỏi phải mổ thừa mà không sót ca ung thư nào**. AUC 0.91 không cho bạn biết điều đó.

Làm vậy ở mọi ngưỡng thì được **decision curve** (đường cong quyết định, Hình 1). Cách đọc: đánh dấu dải ngưỡng mà người dùng hợp lý sẽ chọn, rồi xem trong dải đó mô hình có nằm trên cùng không. Đừng dùng đường cong để chọn ngưỡng: ngưỡng đến từ hậu quả.

<figure class="nb-fig">
<svg viewBox="0 0 560 290" width="560" role="img" aria-label="Decision curve: net benefit theo ngưỡng của mô hình, của cùng mô hình với xác suất chia cho 5, của làm với tất cả và của không làm với ai">
<rect class="fm" x="96.7" y="25" width="256.7" height="205"/>
<line class="ax" x1="60" y1="230" x2="500" y2="230"/>
<line class="ax" x1="60" y1="230" x2="60" y2="20"/>
<text class="ts tc" x="60.0" y="246">0%</text>
<text class="ts tc" x="133.3" y="246">10%</text>
<text class="ts tc" x="206.7" y="246">20%</text>
<text class="ts tc" x="280.0" y="246">30%</text>
<text class="ts tc" x="353.3" y="246">40%</text>
<text class="ts tc" x="426.7" y="246">50%</text>
<text class="ts tc" x="500.0" y="246">60%</text>
<line class="grid" x1="60" y1="211.4" x2="500" y2="211.4"/>
<text class="ts" text-anchor="end" x="54" y="215.4">0</text>
<line class="grid" x1="60" y1="174.1" x2="500" y2="174.1"/>
<text class="ts" text-anchor="end" x="54" y="178.1">0.1</text>
<line class="grid" x1="60" y1="136.8" x2="500" y2="136.8"/>
<text class="ts" text-anchor="end" x="54" y="140.8">0.2</text>
<line class="grid" x1="60" y1="99.5" x2="500" y2="99.5"/>
<text class="ts" text-anchor="end" x="54" y="103.5">0.3</text>
<line class="grid" x1="60" y1="62.3" x2="500" y2="62.3"/>
<text class="ts" text-anchor="end" x="54" y="66.3">0.4</text>
<line class="grid" x1="60" y1="25.0" x2="500" y2="25.0"/>
<text class="ts" text-anchor="end" x="54" y="29.0">0.5</text>
<text class="t tc" x="280" y="270">ngưỡng</text><text class="t tc" x="14" y="125" transform="rotate(-90 14 125)">net benefit</text>
<path class="c2 thick" d="M60.0,30.4 L66.3,32.1 L72.7,33.8 L79.0,35.5 L85.4,37.3 L91.7,39.1 L98.0,40.9 L104.4,42.8 L110.7,44.7 L117.0,46.6 L123.4,48.6 L129.7,50.6 L136.1,52.6 L142.4,54.7 L148.7,56.8 L155.1,59.0 L161.4,61.2 L167.8,63.5 L174.1,65.8 L180.4,68.1 L186.8,70.5 L193.1,73.0 L199.4,75.5 L205.8,78.0 L212.1,80.6 L218.5,83.3 L224.8,86.0 L231.1,88.8 L237.5,91.7 L243.8,94.6 L250.2,97.6 L256.5,100.6 L262.8,103.7 L269.2,107.0 L275.5,110.2 L281.8,113.6 L288.2,117.1 L294.5,120.6 L300.9,124.2 L307.2,127.9 L313.5,131.8 L319.9,135.7 L326.2,139.7 L332.6,143.9 L338.9,148.1 L345.2,152.5 L351.6,157.0 L357.9,161.6 L364.2,166.4 L370.6,171.3 L376.9,176.4 L383.3,181.6 L389.6,187.0 L395.9,192.5 L402.3,198.3 L408.6,204.2 L415.0,210.3 L421.3,216.7 L427.6,223.2 L434.0,230.0"/>
<path class="c3 thick dash" d="M60.0,211.4 L500.0,211.4"/>
<path class="cm thick" d="M67.3,36.0 L74.7,40.2 L82.0,47.1 L89.3,53.1 L96.7,58.1 L104.0,64.1 L111.3,67.4 L118.7,71.5 L126.0,77.4 L133.3,82.0 L140.7,88.2 L148.0,98.2 L155.3,108.7 L162.7,114.9 L170.0,126.4 L177.3,135.4 L184.7,150.8 L192.0,161.6 L199.3,178.2 L206.7,211.4 L214.0,211.4"/>
<path class="c1 thick" d="M67.3,32.0 L74.7,33.2 L82.0,35.6 L89.3,37.6 L96.7,40.3 L104.0,41.1 L111.3,42.9 L118.7,44.1 L126.0,44.6 L133.3,46.4 L140.7,47.9 L148.0,49.7 L155.3,50.8 L162.7,52.6 L170.0,54.8 L177.3,56.9 L184.7,57.7 L192.0,58.0 L199.3,61.0 L206.7,62.1 L214.0,63.5 L221.3,64.0 L228.7,65.9 L236.0,67.4 L243.3,68.1 L250.7,69.8 L258.0,72.1 L265.3,73.6 L272.7,75.0 L280.0,75.5 L287.3,77.2 L294.7,78.1 L302.0,78.4 L309.3,77.3 L316.7,79.6 L324.0,80.3 L331.3,81.6 L338.7,83.3 L346.0,83.6 L353.3,84.3 L360.7,84.8 L368.0,85.8 L375.3,88.3 L382.7,90.2 L390.0,91.8 L397.3,93.4 L404.7,93.7 L412.0,94.9 L419.3,96.4 L426.7,98.0 L434.0,99.5 L441.3,101.1 L448.7,100.9 L456.0,103.7 L463.3,105.7 L470.7,107.3 L478.0,108.7 L485.3,112.4 L492.7,114.8 L500.0,116.9"/>
<text class="t" x="392" y="74.5">mô hình</text>
<text class="t" x="368.0" y="153.6">làm với tất cả</text>
<text class="t" x="221.3" y="198.3">không làm với ai</text>
<text class="t" x="76.1" y="148.0">cùng mô hình,</text><text class="t" x="76.1" y="164.0">xác suất ÷ 5</text>
</svg>
<figcaption>Hình 1. Decision curve (tính toán) của ADNEX trên 894 phụ nữ. Trong dải tô xám, 5% đến 40%, mô hình (xanh dương) ít nhất cũng tốt bằng cả hai cách làm đơn giản, dù ở mức 5% nó gần như không khác gì làm với tất cả. Đường xám là cùng mô hình đó nhưng mọi xác suất bị chia cho 5. AUC của nó y hệt, 0.911, nhưng chẳng hạn ở ngưỡng 10%, nó kém hơn làm với tất cả. Trên 20% thì nó không bao giờ hành động, vì một xác suất chia cho 5 nhiều nhất là 20%.
<span class="nb-credit">Dữ liệu: Van Calster et al. (2025), <a href="https://github.com/benvancalster/PerfMeasuresOverview">case-study predictions and outcomes</a>. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

Hãy nhìn đường xám. Chia mọi xác suất cho 5 không đổi thứ hạng, nên AUC cũng không đổi. Nhưng một phụ nữ được mô hình cho 40% giờ chỉ còn 8% và rơi xuống dưới ngưỡng 10%. Ở ngưỡng này, mô hình giờ bỏ sót 119 trong 434 ca ung thư, và net benefit tụt xuống 0.347, thấp hơn cả làm với tất cả. **Một mô hình hiệu chuẩn kém có thể tệ hơn không có mô hình.** Accuracy và F1 cũng không cứu được bạn. Khi Van Calster et al. chỉnh lại các xác suất của ADNEX, vốn quá thấp với nhóm bệnh nhân này, net benefit ở ngưỡng 10% gần như không đổi, còn accuracy lại *giảm* từ 0.79 xuống 0.69. Xác suất cao hơn đưa thêm nhiều phụ nữ lên trên 10%, nên ít ca ung thư bị bỏ sót hơn và nhiều ca mổ thừa hơn. Accuracy coi hai loại sai này là như nhau, mà ở đây chúng khác nhau.

Net benefit cũng có giới hạn. Nếu hai y tá chỉ khám được 20 bệnh nhân mỗi ngày, con số có ích là trong 20 người đó có bao nhiêu ca thật. Nó cũng giả định rằng hành động đúng ca thật thì có ích, điều mà không tập test nào chứng minh được.

## Con người trong vòng lặp {#the-person-in-the-loop}

"Con người đưa ra quyết định cuối cùng" nghe như một tấm lưới an toàn. Thật ra đó là một khẳng định cần kiểm tra. Vaccaro et al. (2024) gộp 106 thí nghiệm có đo cả người làm một mình, AI làm một mình, và cả hai cùng làm (Hình 2). Tính trung bình, người có AI làm tốt hơn người làm một mình, nhưng *kém hơn* bên giỏi hơn khi làm một mình. Khi AI là bên giỏi hơn, thêm người vào làm kết quả giảm. Khi người giỏi hơn, cả cặp thắng cả hai.

<figure class="nb-fig">
<img src="/assets/img/notebook/evaluating-in-practice-human-ai.png" alt="Biểu đồ forest hai cột. Human-AI synergy, so với bên giỏi hơn giữa người và AI: tất cả các hiệu ứng khoảng âm 0.23; AI giỏi hơn âm 0.54; người giỏi hơn dương 0.46; việc sáng tạo dương 0.19 với khoảng tin cậy chứa 0; việc ra quyết định âm 0.27. Human augmentation, so với người làm một mình: mọi hiệu ứng đều dương, trung bình khoảng 0.64." width="680" loading="lazy">
<figcaption>Hình 2. Trái: cặp người-AI so với bên giỏi hơn khi làm một mình. Phải: cặp đó so với người làm một mình. Giá trị trên 0 nghĩa là cặp đôi tốt hơn. Mỗi giá trị là một cỡ hiệu ứng (effect size), tức mức chênh về kết quả chia cho độ dao động thường thấy của kết quả, để có thể lấy trung bình nhiều thí nghiệm khác nhau; n là số hiệu ứng đo được, không phải số người. Cặp đôi thường thắng con người, nhưng không thắng bên giỏi hơn, nhất là ở việc phải chọn một trong vài phương án.
<span class="nb-credit">Nguồn: Vaccaro, Almaatouq và Malone (2024), <a href="https://doi.org/10.1038/s41562-024-02024-1">When combinations of humans and AI are useful</a>, Fig. 2 (chỉ lấy các dòng đầu và trục). CC BY 4.0.</span></figcaption>
</figure>

Vì sao một cặp lại thua một thành viên của nó? Vì con người phải biết *khi nào* máy sai. Nếu không phân biệt được, họ gạt đi lời khuyên đúng và nhận lời khuyên sai. Nghe theo lời khuyên sai chỉ vì máy nói vậy gọi là **automation bias** (thiên lệch tin máy). Trong một thí nghiệm, 27 bác sĩ X-quang đọc ảnh nhũ kèm gợi ý được cho là của AI, trong đó một số gợi ý cố tình sai. Khi gợi ý đúng, nhóm nào cũng đọc đúng khoảng 80%. Khi gợi ý sai, nhóm ít kinh nghiệm nhất chỉ đúng 20%, còn nhóm rất nhiều kinh nghiệm cũng chỉ 46% (Dratsch et al., 2023).

Vậy hãy đo ba thứ: con người, mô hình, và con người *cùng* mô hình. Đưa vào cả những ca mô hình sai, rồi đếm xem người ta phát hiện được bao nhiêu lần.

## Thử trong thế giới thật {#testing-in-the-real-world}

**Đầu tiên, chạy thầm.** Trong một *silent trial*, hay *shadow deployment*, mô hình chạy trên dữ liệu thật nhưng không ai thấy kết quả. Cách này cho biết đầu vào có đến kịp không, mỗi ngày sẽ có bao nhiêu cảnh báo, và mô hình làm thế nào trên những ca không ai chọn trước. Nó không cho biết con người sẽ phản ứng ra sao.

**Sau đó, có nhóm đối chứng.** Chỉ có so sánh giữa có và không có mô hình, tốt nhất là chia ngẫu nhiên, mới cho thấy tác động của nó ([[Causal Inference]]). Các thử nghiệm gần đây cho thấy ba kiểu kết quả:

- **Giá trị có thể nằm ở chỗ không ngờ.** Trong một thử nghiệm ở Thụy Điển với 105,934 phụ nữ, AI giúp quyết định mỗi ảnh nhũ cần một hay hai bác sĩ đọc. Số ca ung thư lộ ra giữa hai lần tầm soát, tức những ca mà tầm soát có thể đã bỏ sót, không nhiều hơn khi có AI: 1.55 trên 1,000 phụ nữ, so với 1.76 khi không có (Gommers et al., 2026). Còn số lượt đọc giảm 44% (Hernström et al., 2025). Vậy cái lợi rõ ràng nằm ở thời gian của bác sĩ.
- **Điểm tốt vẫn có thể chẳng thay đổi gì.** Ở một khoa bệnh viện, 10,422 lượt nhập viện được chia ngẫu nhiên vào giường có hoặc không có màn hình hiện nguy cơ dự đoán. Điểm nguy cơ nhảy vọt đúng là đi cùng thời gian nằm viện dài gấp đôi. Nhưng kết cục không tốt lên (Keim-Malpass et al., 2026). Màn hình đó không yêu cầu ai làm điều gì cụ thể.
- **Một mình thì giỏi, đem dùng thì kém.** Các mô hình ngôn ngữ khi được đưa ca bệnh viết sẵn nêu được một bệnh phù hợp trong 95% số ca. Người dân dùng *chính* các mô hình đó thì chưa đến 35%, không hơn nhóm dùng bất cứ nguồn nào họ thích (Bean et al., 2026). Họ kể thiếu chi tiết, hoặc không làm theo gợi ý đúng. Benchmark ([[Evaluating LLMs]]) không báo trước điều này.

Hãy chọn kết cục cần đo cho kỹ. Trong một thử nghiệm trợ lý dùng mô hình ngôn ngữ tại các phòng khám ở Kenya, với 9,691 bệnh nhân, hồ sơ và kế hoạch điều trị tốt lên rõ rệt, nhưng số ca điều trị thất bại không giảm rõ: tỉ số odds là 0.77, khoảng tin cậy từ 0.55 đến 1.08 (Agweyu et al., 2026). Odds là số ca thất bại chia cho số ca không thất bại; tỉ số 0.77 nghĩa là odds thấp hơn 23% khi có trợ lý, còn 1 nghĩa là không khác gì, và khoảng tin cậy vẫn chứa giá trị này. Chỉ khoảng 2% ca điều trị thất bại, nên muốn chứng minh một lợi ích vừa phải thì cần thử nghiệm lớn hơn nhiều. Đây là thế khó thường gặp: kết cục người ta quan tâm thì hiếm, còn thứ dễ đo thì chưa chắc quan trọng. Hãy báo cáo cả hai, và nói trước cái nào là cái quyết định.

## Sau khi triển khai, mô hình làm thay đổi dữ liệu {#after-launch-the-model-changes-the-data}

**Một số nhãn biến mất.** Ngân hàng chặn một giao dịch đáng ngờ. Đó có phải gian lận không? Không ai biết được nữa. Quyết định của bạn định đoạt việc bạn thấy được kết cục nào, đó là vấn đề **selective labels** (nhãn bị chọn lọc; Lakkaraju et al., 2017). Một cách chữa là cho một phần nhỏ, chọn ngẫu nhiên, đi qua. Stripe từng kể họ làm vậy với 5% số giao dịch lẽ ra sẽ bị chặn. Giả sử 50 giao dịch như thế được cho qua và 35 cái hóa ra là gian lận (số liệu giả định). Chúng được chọn ngẫu nhiên, nên tỉ lệ này, $$35/50 = 70\%$$, cũng đúng xấp xỉ cho mọi giao dịch mà mô hình muốn chặn. Phần ngẫu nhiên này tốn tiền, và đó là cái giá để biết mô hình có hoạt động không.

**Thành công có thể trông như thất bại.** Một dự đoán làm thay đổi điều sẽ xảy ra được gọi là **performative** (Perdomo et al., 2020). Hình 3 cho thấy một trường hợp đơn giản: ai có nguy cơ trên 20% thì được can thiệp để giảm nguy cơ. Can thiệp càng hiệu quả thì kết cục xấu càng ít, và mô hình *trông* càng tệ, vì những người nó cảnh báo giờ đã ổn. Có người sẽ tắt nó đi, hoặc huấn luyện lại trên dữ liệu mới và dạy nó rằng những người đó vốn chẳng có nguy cơ gì.

<figure class="nb-fig">
<svg viewBox="0 0 620 270" width="620" role="img" aria-label="Trái: kết cục xấu trên 1,000 giảm khi can thiệp bớt được nhiều nguy cơ hơn. Phải: AUC và precision của cảnh báo cũng giảm theo">
<line class="ax" x1="55" y1="215" x2="270" y2="215"/><line class="ax" x1="55" y1="215" x2="55" y2="35"/>
<text class="ts" text-anchor="end" x="49" y="219.0">0</text><line class="grid" x1="55" y1="215.0" x2="270" y2="215.0"/>
<text class="ts" text-anchor="end" x="49" y="160.7">40</text><line class="grid" x1="55" y1="156.7" x2="270" y2="156.7"/>
<text class="ts" text-anchor="end" x="49" y="102.3">80</text><line class="grid" x1="55" y1="98.3" x2="270" y2="98.3"/>
<text class="ts" text-anchor="end" x="49" y="44.0">120</text><line class="grid" x1="55" y1="40.0" x2="270" y2="40.0"/>
<text class="ts tc" x="55.0" y="231">0%</text>
<text class="ts tc" x="108.8" y="231">20%</text>
<text class="ts tc" x="162.5" y="231">40%</text>
<text class="ts tc" x="216.2" y="231">60%</text>
<text class="ts tc" x="270.0" y="231">80%</text>
<text class="t tc" x="162" y="253">phần nguy cơ được bớt</text>
<path class="c3 thick" d="M55.0,69.2 L68.4,71.9 L81.9,74.6 L95.3,77.4 L108.8,80.1 L122.2,82.9 L135.6,85.6 L149.1,88.3 L162.5,91.1 L175.9,93.8 L189.4,96.6 L202.8,99.3 L216.3,102.1 L229.7,104.8 L243.1,107.5 L256.6,110.3 L270.0,113.0"/>
<text class="tb tc" x="162" y="20">kết cục xấu trên 1,000</text>
<line class="ax" x1="365" y1="215" x2="580" y2="215"/><line class="ax" x1="365" y1="215" x2="365" y2="35"/>
<text class="ts" text-anchor="end" x="359" y="219.0">0</text><line class="grid" x1="365" y1="215.0" x2="580" y2="215.0"/>
<text class="ts" text-anchor="end" x="359" y="175.2">0.2</text><line class="grid" x1="365" y1="171.2" x2="580" y2="171.2"/>
<text class="ts" text-anchor="end" x="359" y="131.5">0.4</text><line class="grid" x1="365" y1="127.5" x2="580" y2="127.5"/>
<text class="ts" text-anchor="end" x="359" y="87.8">0.6</text><line class="grid" x1="365" y1="83.8" x2="580" y2="83.8"/>
<text class="ts" text-anchor="end" x="359" y="44.0">0.8</text><line class="grid" x1="365" y1="40.0" x2="580" y2="40.0"/>
<text class="ts tc" x="365.0" y="231">0%</text>
<text class="ts tc" x="418.8" y="231">20%</text>
<text class="ts tc" x="472.5" y="231">40%</text>
<text class="ts tc" x="526.2" y="231">60%</text>
<text class="ts tc" x="580.0" y="231">80%</text>
<text class="t tc" x="472" y="253">phần nguy cơ được bớt</text>
<path class="c1 thick" d="M365.0,48.0 L378.4,49.1 L391.9,50.2 L405.3,51.4 L418.8,52.5 L432.2,53.8 L445.6,55.0 L459.1,56.3 L472.5,57.7 L485.9,59.1 L499.4,60.5 L512.8,62.0 L526.2,63.6 L539.7,65.3 L553.1,67.0 L566.6,68.8 L580.0,70.7"/>
<path class="c2 thick" d="M365.0,153.7 L378.4,156.8 L391.9,159.8 L405.3,162.9 L418.8,166.0 L432.2,169.0 L445.6,172.1 L459.1,175.2 L472.5,178.2 L485.9,181.3 L499.4,184.4 L512.8,187.4 L526.2,190.5 L539.7,193.6 L553.1,196.6 L566.6,199.7 L580.0,202.7"/>
<text class="tb tc" x="472" y="20">chất lượng đo được</text><text class="t" x="477.9" y="94.7">AUC</text><text class="t" x="459.1" y="158.1">precision cảnh báo</text>
</svg>
<figcaption>Hình 3. Một mô hình có ích nhưng trông như đang xuống cấp (tính toán). Nguy cơ phân tán quanh trung bình 10%, và người có nguy cơ trên 20% được can thiệp để bớt đi một phần nguy cơ. Nếu can thiệp bớt được một nửa, kết cục xấu giảm từ 100 xuống 81 trên 1,000 (trái). Precision của cảnh báo, tức tỉ lệ người được cảnh báo thật sự gặp kết cục xấu, cũng giảm một nửa, từ 28% xuống 14%, còn AUC giảm từ 0.76 xuống 0.71 (phải).</figcaption>
</figure>

**Gây hại có thể trông như thành công.** Giả sử một phương pháp điều trị khan hiếm chỉ dành cho bệnh nhân được dự đoán kết cục tốt. Những người còn lại vì không được điều trị mà xấu đi, và dự đoán thành sự thật. AUC thậm chí có thể *tăng* trong khi bệnh nhân bị hại: một **lời tiên tri tự ứng nghiệm (self-fulfilling prophecy)** (Van Amsterdam et al., 2025). Vì vậy, chỉ nhìn AUC thay đổi sau khi triển khai thì không thể biết mô hình có giúp ích không. Bạn cần một nhóm để so sánh.

Khi theo dõi hằng ngày, hãy bắt đầu từ những tín hiệu nhanh và đơn giản: trường bị thiếu, đơn vị bị đổi, số cảnh báo, người ta làm theo cảnh báo bao nhiêu phần. Nhiều thứ trông như thế giới đã thay đổi thật ra là bug trong pipeline của chính mình, tức các bước thu thập và chuẩn bị đầu vào (Huyen, 2022), nên hãy kiểm tra chỗ đó trước khi huấn luyện lại. Hiệu chuẩn và kết cục đến sau, nhanh chậm tùy lúc nào có nhãn. Hãy quyết định *trước* khi triển khai: ai xem các con số này, và điều gì khiến bạn tắt mô hình.

## Một kế hoạch dùng được ngay {#a-plan-you-can-use}

| Giai đoạn | Câu hỏi chính | Dừng nếu |
|---|---|---|
| 1. Một câu mô tả cách dùng | Ai làm gì khác đi? | Không ai trả lời được |
| 2. Kiểm chứng nội bộ | Có hơn một baseline đơn giản, không rò rỉ? | Một quy tắc đơn giản cũng làm được như vậy |
| 3. Kiểm chứng bên ngoài | *Ở đây* có hiệu chuẩn tốt và có ích không? | Net benefit thấp hơn làm với tất cả hoặc không làm với ai |
| 4. Chạy thầm | Đầu vào có đến kịp không? Bao nhiêu cảnh báo? | Cảnh báo nhiều hơn sức người xử lý |
| 5. Thử với người dùng | Người có mô hình có làm tốt hơn không? | Người ta không phát hiện được lỗi của nó |
| 6. Triển khai ngẫu nhiên | Kết cục có tốt lên không? | Có hại, hoặc lợi ích không bõ chi phí |
| 7. Theo dõi | Nó còn giúp ích không? | Vượt giới hạn đã thống nhất trước |

Không phải mô hình nào cũng cần đủ bảy bước. Một hệ thống gợi ý phim có thể đi nhanh từ bước 2 sang thử nghiệm ngẫu nhiên; một mô hình quyết định việc điều trị hay cho vay thì phải qua từng bước một. Khi báo cáo, hãy nêu thời điểm dự đoán, những ai bị loại ra, số ca *có* biến cố, kết quả theo từng nơi và từng nhóm ([[Fairness in Machine Learning]]), và những cách dùng bạn *chưa* kiểm tra.

## Tự kiểm tra {#check-yourself}
<details class="nb-check" markdown="1">
<summary markdown="span">Trong 1,000 máy có 50 máy bị lỗi. Mô hình báo 40 máy lỗi và 110 máy bình thường. Bạn chấp nhận 19 lần kiểm tra thừa để bắt được một lỗi. Có nên dùng mô hình không?</summary>

Ngưỡng là $$p_t = 1/(19 + 1) = 0.05$$ và tỉ giá là $$0.05/0.95 = 1/19$$. Mô hình báo $$40/1000 = 0.040$$ ca thật và $$110/1000 = 0.110$$ ca nhầm, nên $$\mathrm{NB} = 0.040 - 0.110/19 = 0.034$$. Kiểm tra mọi máy thì tìm được cả 50 lỗi với cái giá 950 lần kiểm tra thừa, cho $$0.050 - 0.950/19 = 0$$, còn không kiểm tra máy nào cho 0. Mô hình là lựa chọn tốt nhất trong ba cách.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Hai mô hình có cùng AUC. Làm sao một trong hai lại có thể tệ hơn không có mô hình?</summary>

AUC chỉ phụ thuộc vào thứ hạng. Nếu xác suất của mô hình thấp hơn thực tế nhiều, người dùng hành động khi trên 10% sẽ hành động quá ít và bỏ sót nhiều ca thật, như đường xám ở Hình 1. Hiệu chuẩn lại trên dữ liệu tại chỗ có thể sửa được mà không đổi AUC.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Sáu tháng sau khi triển khai, precision của một cảnh báo giảm từ 30% xuống 15%. Một đồng nghiệp muốn huấn luyện lại trên dữ liệu mới. Có thể sai ở đâu?</summary>

Có thể cảnh báo đang làm đúng việc: người ta hành động theo nó, kết cục xấu không xảy ra, và báo động đúng bị ghi thành báo động nhầm. Huấn luyện lại trên các nhãn đó sẽ dạy mô hình rằng những ca như vậy là an toàn. Trước hết hãy tìm lỗi trong dữ liệu đầu vào, xem người ta có hành động theo cảnh báo không, và so kết cục với một nhóm không dùng mô hình.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Một chatbot đạt 95% trong một kỳ thi nghề nghiệp. Công ty bạn muốn cho khách hàng hỏi nó để được tư vấn. Bạn sẽ làm nghiên cứu nào?</summary>

Con số 95% cho biết mô hình biết câu trả lời khi câu hỏi đầy đủ. Khách hàng thì quên chi tiết, hiểu nhầm câu trả lời và có thể bỏ qua lời khuyên tốt. Hãy làm một nghiên cứu ngẫu nhiên với người dùng thật và tình huống sát thực tế: một nhóm dùng chatbot, một nhóm dùng các nguồn họ đang dùng. Đo điều người dùng *quyết định*.
</details>

## Tìm hiểu thêm {#learn-more}
- Chip Huyen (2022), [Data Distribution Shifts and Monitoring](https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html), bài giảng cho môn [CS 329S](https://stanford-cs329s.github.io/syllabus.html) của Stanford — vòng phản hồi và nên theo dõi những gì.
- Christian Kästner, [Machine Learning in Production](https://mlip-cmu.github.io/book/) — sách của môn học ở CMU, đọc miễn phí; nên đọc các chương về chất lượng mô hình và về thử nghiệm khi đang vận hành.
- Vickers, Van Calster và Steyerberg (2019), [A simple, step-by-step guide to interpreting decision curve analysis](https://doi.org/10.1186/s41512-019-0064-7) — nên bắt đầu từ đây để hiểu net benefit; [bài gốc](https://doi.org/10.1177/0272989X06295361) là của Vickers và Elkin (2006).
- Loạt bài hướng dẫn năm 2024 của *BMJ* về đánh giá mô hình dự đoán: [phần 1, tổng quan](https://doi.org/10.1136/bmj-2023-074819), [phần 2, kiểm chứng bên ngoài](https://doi.org/10.1136/bmj-2023-074820), [phần 3, cỡ mẫu](https://doi.org/10.1136/bmj-2023-074821) (Riley et al.).
- Van Calster et al. (2025), [so sánh 32 thước đo](https://doi.org/10.1016/j.landig.2025.100916) ([preprint](https://arxiv.org/abs/2412.10288)) — thước đo nào thưởng cho xác suất đúng.
- Những bài test gây hiểu nhầm: [Kapoor và Narayanan (2023)](https://doi.org/10.1016/j.patter.2023.100804) về rò rỉ dữ liệu, [Usher-Smith et al. (2016)](https://doi.org/10.1136/bmj.i3139) về spectrum effect, [Wong et al. (2021)](https://doi.org/10.1001/jamainternmed.2021.2626) và [Kamran et al. (2024)](https://doi.org/10.1056/aioa2300032) về cảnh báo sepsis, [Zech et al. (2018)](https://arxiv.org/abs/1807.00431) về X-quang.
- Điểm tốt nhưng lợi ích chưa rõ: [Bernardi et al. (2019)](https://doi.org/10.1145/3292500.3330744) ở Booking.com, [Perdomo et al. (2023)](https://arxiv.org/abs/2304.06205) trong trường học.
- Con người và AI: [Vaccaro et al. (2024)](https://doi.org/10.1038/s41562-024-02024-1), [Dratsch et al. (2023)](https://doi.org/10.1148/radiol.222176).
- Các thử nghiệm ngẫu nhiên: [Hernström et al. (2025)](https://doi.org/10.1016/S2589-7500(24)00267-X) và [Gommers et al. (2026)](https://doi.org/10.1016/S0140-6736(25)02464-X) về chụp nhũ ảnh, [Keim-Malpass et al. (2026)](https://doi.org/10.1038/s41598-026-39051-z) ở một khoa bệnh viện, [Bean et al. (2026)](https://doi.org/10.1038/s41591-025-04074-y) về người dân dùng LLM, [Agweyu et al. (2026)](https://doi.org/10.1038/s41591-026-04503-6) ở các phòng khám Kenya.
- Sau khi triển khai: [Perdomo et al. (2020)](https://arxiv.org/abs/2002.06673) về performative prediction, [Van Amsterdam et al. (2025)](https://doi.org/10.1016/j.patter.2025.101229) về lời tiên tri tự ứng nghiệm, [Lakkaraju et al. (2017)](https://doi.org/10.1145/3097983.3098066) về selective labels, và [slide của Stripe](https://www.slideshare.net/MichaelManapat/counterfactual-evaluation-of-machine-learning-models) về việc cho một phần ngẫu nhiên đi qua.
- Nên báo cáo những gì: [TRIPOD+AI](https://doi.org/10.1136/bmj-2023-078378) cho mô hình lâm sàng, và [Model Cards](https://arxiv.org/abs/1810.03993) (Mitchell et al., 2019) cho mọi mô hình.
