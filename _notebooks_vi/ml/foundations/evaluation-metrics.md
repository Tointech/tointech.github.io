---
title: Evaluation Metrics
subtitle: "Các thước đo đánh giá"
updated: 2027-01-02
order: 6
tags: [foundations, evaluation]
aliases: [Precision and Recall, ROC, AUC]
---

> **Vì sao quan trọng?** Để đánh giá một mô hình, ta cần một con số phù hợp với mục đích của nó, và tỉ lệ trả lời đúng thường không phải con số đó. Giả sử một xét nghiệm sàng lọc ung thư nói với mọi người rằng họ khỏe mạnh. Nếu 1% số người bị bệnh thì 99% câu trả lời của nó là đúng, mà nó bỏ sót mọi bệnh nhân. Bài này giải thích những con số cho thấy các thất bại như vậy: bao nhiêu báo động là đúng (precision), bao nhiêu người bệnh được phát hiện (recall), mô hình xếp hạng mọi người theo nguy cơ tốt đến đâu, và có tin được các xác suất của nó không.

**Cần biết trước:** [[Train, Validation and Test Sets]] · [[Overfitting and Generalization]] · [[Loss Functions]] · [[Bayes' Theorem]]<br>**Đọc tiếp:** [[Logistic Regression]] · [[Decision Trees and Ensembles]] · [[Language Models]] · [[Multiple Instance Learning]] · [[Data Quality]] · [[Calibration and Uncertainty]] · [[Experiments and Statistics]] · [[Evaluating LLMs]] · [[Object Detection]]
{: .nb-path}

## Khi accuracy 99% chẳng nói lên điều gì {#when-99-accuracy-means-nothing}

Một xét nghiệm sàng lọc được chạy trên 1,000 bệnh nhân, trong đó có 10 người bị bệnh. Một mô hình trả lời "khỏe mạnh" cho tất cả mọi người sẽ đúng 990 lần: **accuracy** bằng 0.99. Vậy mà nó không phát hiện được một bệnh nhân nào. Accuracy, tức tỉ lệ dự đoán đúng, tính mọi ví dụ như nhau, nên khi một lớp chiếm 99% dữ liệu thì nó chủ yếu đo xem bạn dự đoán lớp đó tốt đến đâu. Điều tương tự xảy ra mỗi khi những ca ta cần tìm là hiếm: gian lận trong các giao dịch thẻ, sản phẩm lỗi trong nhà máy, hay vài văn bản trả lời đúng một lượt tìm kiếm.

Cách khắc phục là đếm riêng hai loại sai lầm, và tự hỏi mình quan tâm đến loại nào. Bỏ sót một ca ung thư (âm tính giả) và gửi một người khỏe mạnh đi sinh thiết (dương tính giả) có cái giá rất khác nhau. Accuracy tính cả hai như nhau, mỗi loại là một lỗi, nên nó không cho biết mô hình mắc loại lỗi nào.

Giả sử mô hình cho mỗi người một điểm số từ 0 đến 1, và ta báo động khi điểm vượt một ngưỡng nào đó. Phải hạ ngưỡng xuống đến đâu để phát hiện đủ 10 người bệnh, và trên đường đi có bao nhiêu người khỏe bị báo động giả?

<figure class="nb-fig">
<div class="nb-widget" data-widget="threshold" data-config='{}'></div>
<figcaption>1,000 bệnh nhân mô phỏng, trong đó 10 người bị bệnh, xếp theo điểm số mô hình cho họ. Ai nằm bên phải đường màu cam thì bị báo động. Bên dưới: hai tỉ lệ thay đổi thế nào theo ngưỡng. Bấm nút Hạ ngưỡng xuống, hoặc kéo thanh trượt.</figcaption>
</figure>

Bạn thấy gì?

- Khi không báo động ai, 99% câu trả lời là đúng mà chẳng giúp được ai.
- Tại 0.5 có 30 báo động: phát hiện được 8 người bệnh, bỏ sót 2 người, và 22 người khỏe bị báo động.
- Muốn phát hiện người bệnh cuối cùng, ngưỡng phải xuống tới 0.21, và lúc đó 211 người khỏe đã bị báo động giả.
- Con số xanh lá (bao nhiêu phần người bệnh được phát hiện) chỉ có thể tăng khi ngưỡng hạ xuống. Con số xanh dương (bao nhiêu phần báo động là đúng) thì phần lớn là giảm. Không có ngưỡng nào tốt nhất ở cả hai, nên phải có người lựa chọn.

## Ma trận nhầm lẫn {#the-confusion-matrix}

Lấy một bộ phân loại nhị phân, tức bộ phân loại chọn giữa hai lớp. Lớp mà ta đang tìm gọi là lớp "dương" (positive: bị bệnh, gian lận, có liên quan), lớp kia gọi là lớp "âm" (negative). "Dương" ở đây không có nghĩa là tốt; nó nghĩa là "có tìm thấy", như trong kết quả xét nghiệm dương tính. Mọi dự đoán đều rơi vào một trong bốn ô của **ma trận nhầm lẫn (confusion matrix)**:

| | dự đoán dương | dự đoán âm |
|---|---|---|
| **thực tế dương** | dương tính thật (TP) | âm tính giả (FN) |
| **thực tế âm** | dương tính giả (FP) | âm tính thật (TN) |

Chữ "thật" hay "giả" cho biết dự đoán đúng hay sai, còn "dương tính" hay "âm tính" cho biết điều đã được dự đoán. Các thước đo cơ bản là tỉ số giữa bốn con số này. "Đánh dấu" nghĩa là dự đoán dương:

- **Precision** $$= \mathrm{TP} / (\mathrm{TP} + \mathrm{FP})$$: trong số các ca mô hình đánh dấu, tỉ lệ ca thực sự dương. "Khi nó báo động, nó đúng bao nhiêu lần?"
- **Recall** $$= \mathrm{TP} / (\mathrm{TP} + \mathrm{FN})$$, còn gọi là độ nhạy (sensitivity) hay **tỉ lệ dương tính thật (true-positive rate, TPR)**: trong số các ca dương thật, tỉ lệ mô hình bắt được.
- **Độ đặc hiệu (specificity)** $$= \mathrm{TN} / (\mathrm{TN} + \mathrm{FP})$$: trong số các ca âm thật, tỉ lệ mô hình xác nhận đúng là âm. Một trừ độ đặc hiệu là **tỉ lệ dương tính giả (false-positive rate, FPR)**, $$\mathrm{FP} / (\mathrm{FP} + \mathrm{TN})$$.
- **Accuracy** $$= (\mathrm{TP} + \mathrm{TN}) / N$$, với $$N$$ là tổng số ca: tỉ lệ trả lời đúng trong tất cả.

Precision và recall có chung tử số TP nhưng khác mẫu số: precision chia cho số ca dự đoán dương (một cột), recall chia cho số ca dương thực tế (một hàng).

## Tính tay: sàng lọc 1,000 bệnh nhân {#screening-1000-patients-by-hand}

Trở lại 1,000 bệnh nhân với 10 người bị bệnh, và ngưỡng 0.5 trong hình. Mô hình đánh dấu 30 bệnh nhân, và 8 người trong số đó nằm trong 10 người bệnh. Điền vào ma trận: $$\mathrm{TP} = 8$$; 22 người còn lại bị đánh dấu là khỏe mạnh, nên $$\mathrm{FP} = 22$$; 2 bệnh nhân bị bỏ sót, $$\mathrm{FN} = 2$$; và $$\mathrm{TN} = 1000 - 8 - 22 - 2 = 968$$.

- Precision $$= 8 / 30 = 0.267$$: chỉ khoảng một trong bốn lần báo động là thật.
- Recall $$= 8 / 10 = 0.80$$: cứ năm người bệnh thì nó bắt được bốn.
- FPR $$= 22 / 990 = 0.022$$: nó làm phiền khoảng 2% số người khỏe mạnh.
- Accuracy $$= (8 + 968) / 1000 = 0.976$$, *thấp hơn* mức 0.99 của mô hình "luôn khỏe mạnh", dù mô hình này phát hiện được 8 người bệnh còn mô hình kia không phát hiện được ai.

### Precision phụ thuộc vào độ hiếm của lớp dương {#precision-depends-on-how-rare-positives-are}

Recall chỉ tính trên những người bệnh, còn FPR chỉ tính trên những người khỏe. Vì vậy không tỉ lệ nào phụ thuộc vào việc có bao nhiêu người bệnh so với người khỏe. Precision tính trên tất cả những ai bị đánh dấu, gồm cả hai nhóm lẫn vào nhau, nên nó có phụ thuộc.

Hãy đem cùng mô hình đó tới một nhóm dân số nguy cơ cao hơn, nơi có 100 trong 1,000 người mắc bệnh thay vì 10. Recall của nó vẫn là 0.80 và FPR vẫn là 0.022:

| | 10 người bệnh trong 1,000 | 100 người bệnh trong 1,000 |
|---|---|---|
| người bệnh bị báo động | $$0.8 \times 10 = 8$$ | $$0.8 \times 100 = 80$$ |
| người khỏe bị báo động | $$0.022 \times 990 \approx 22$$ | $$0.022 \times 900 \approx 20$$ |
| precision | $$8/30 = 0.267$$ | $$80/100 = 0.80$$ |

Mô hình không hề thay đổi; chỉ có nhóm dân số thay đổi. Tỉ lệ ca dương trong một nhóm dân số gọi là **prevalence** (tỉ lệ mẫu dương), ở đây là 1% và 10%. Hãy luôn báo cáo nó cùng với precision, vì cùng một mô hình có thể có precision 0.267 hoặc 0.80. Hãy cẩn thận với một tập validation mà ai đó đã làm cho hai lớp lớn bằng nhau: precision trên đó sẽ tốt hơn nhiều so với khi dùng thật, nơi ca dương rất hiếm.

[[Bayes' Theorem|Định lý Bayes]] cho cùng phép tính này dưới dạng công thức, với tỉ lệ mẫu dương $$\pi = P(\text{positive})$$:

$$
\text{precision} = P(\text{positive} \mid \text{flagged}) = \frac{\mathrm{TPR}\cdot \pi}{\mathrm{TPR} \cdot \pi + \mathrm{FPR} \cdot (1 - \pi)} .
$$

Với $$\mathrm{TPR} = 0.8$$ và $$\mathrm{FPR} = 0.022$$, ta được $$0.008 / (0.008 + 0.022) = 0.267$$ tại $$\pi = 0.01$$ và $$0.08 / (0.08 + 0.02) = 0.80$$ tại $$\pi = 0.1$$, đúng như trong bảng.

Phép tính này giả định rằng mỗi lớp trông như nhau ở cả hai nhóm dân số và chỉ có tỉ lệ pha trộn là thay đổi (đây là *label shift*, xem [[Distribution Shift]]). Nếu nhóm mới còn có những ca dương khó hơn hoặc những ca âm khác hẳn, TPR và FPR cũng thay đổi và phải được đo lại.

### Mỗi tỉ lệ có cỡ mẫu riêng {#each-rate-has-its-own-sample-size}

Xét nghiệm được chạy trên 1,000 người, nhưng recall của nó chỉ dựa trên 10 người bệnh. Với số lượng ít như vậy, 8 trên 10 chỉ là một ước lượng thô: nếu mô hình được kiểm tra trên nhiều người bệnh hơn nữa, recall của nó có thể nằm ở bất cứ đâu từ 0.49 đến 0.94 (khoảng tin cậy 95%; khung bên dưới cho biết cách tính).

<details class="nb-more" markdown="1">
<summary markdown="span">Các khoảng tin cậy được tính thế nào (khoảng Wilson)</summary>

Xét nghiệm được chạy trên 1,000 ca, nhưng recall của nó chỉ dựa trên 10 ca dương, còn precision chỉ dựa trên 30 lần báo động. Một tỉ lệ $$\hat p$$ đo trên $$n$$ ca độc lập có sai số chuẩn $$\sqrt{\hat p (1 - \hat p) / n}$$, trong đó $$n$$ là mẫu số của chính tỉ lệ đó, không phải kích thước tập test. Khi số đếm nhỏ thế này, cách tính quen thuộc "cộng trừ 1.96 sai số chuẩn" không còn đúng: với recall, nó cho $$0.8 \pm 1.96 \sqrt{0.8 \times 0.2 / 10} = 0.8 \pm 0.25$$, tức từ 0.55 đến 1.05, mà recall thì không thể vượt quá 1. **Khoảng Wilson (Wilson interval)** luôn nằm giữa 0 và 1 và vẫn đáng tin khi số đếm nhỏ. Với $$z = 1.96$$ cho mức 95%, hai đầu của khoảng là

$$
\frac{1}{1 + z^2/n} \left( \hat p + \frac{z^2}{2n} \pm z \sqrt{\frac{\hat p (1 - \hat p)}{n} + \frac{z^2}{4n^2}}\, \right) .
$$

| | số đếm | giá trị | khoảng tin cậy 95% |
|---|---|---|---|
| recall | 8 trên 10 | 0.80 | 0.49 đến 0.94 |
| precision | 8 trên 30 | 0.27 | 0.14 đến 0.44 |
| FPR | 22 trên 990 | 0.022 | 0.015 đến 0.033 |
| accuracy | 976 trên 1,000 | 0.976 | 0.965 đến 0.984 |

</details>

Accuracy dựa trên cả 1,000 ca và được biết chính xác đến khoảng một điểm phần trăm. Recall thì biết kém chính xác đến mức đầu trên của khoảng gần gấp đôi đầu dưới. Kiểm tra thêm 1,000 người khỏe cũng không giúp gì cho recall; chỉ có thêm người bệnh mới giúp. Vì vậy, khi lên kế hoạch cho một tập test, hãy đếm số ca dương. Với 100 ca dương, một recall bằng 0.8 có sai số chuẩn $$\sqrt{0.8 \times 0.2 / 100} = 0.04$$, nên ta biết nó với sai số khoảng 8 điểm ($$1.96 \times 0.04$$).

Các công thức này chỉ đúng cho một tỉ lệ đơn giản tính trên các ca độc lập. Các thước đo ở những phần sau (F1, AUC, AP) không phải là tỉ lệ đơn giản. Với chúng, hãy dùng **bootstrap**: rút ngẫu nhiên, có hoàn lại, nhiều tập test cùng cỡ từ chính tập test của bạn, rồi xem thước đo thay đổi bao nhiêu ([[Experiments and Statistics#The bootstrap|Experiments and Statistics]]). Và nếu tập test có nhiều mẫu từ cùng một nguồn, chẳng hạn nhiều khung hình từ một video, thì các ca không còn độc lập và mọi khoảng ở trên đều quá hẹp: khi đó hãy rút ngẫu nhiên trọn từng video, chứ không rút từng khung hình.

## F1 và ngưỡng {#f1-and-the-threshold}

Hầu hết các bộ phân loại trả về một điểm số, chẳng hạn xác suất $$\hat p(x)$$ từ [[Logistic Regression|logistic regression]], và dự đoán dương khi điểm số đạt từ **ngưỡng (threshold)** $$t$$ trở lên. Phần mềm thường đặt $$t = 0.5$$, nhưng không có gì bảo đảm đó là giá trị đúng cho bài toán của bạn. Hạ $$t$$ xuống sẽ đánh dấu nhiều ca hơn: recall tăng (ít bỏ sót hơn) và precision thường giảm (nhiều báo động giả hơn). Nâng $$t$$ lên thì ngược lại. Chọn $$t$$ là một quyết định về chi phí (được tính cụ thể trong [[Data Quality#Threshold moving|Data Quality]]), và nên được thực hiện trên dữ liệu validation, không phải dữ liệu test ([[Train, Validation and Test Sets]]).

Khi cần một con số duy nhất, **điểm F1** kết hợp precision $$P$$ và recall $$R$$. Nó là trung bình điều hòa của chúng: lấy nghịch đảo từng số, lấy trung bình, rồi lấy nghịch đảo của kết quả:

$$
F_1 = \frac{2}{1/P + 1/R} = \frac{2PR}{P + R} .
$$

Vì sao không dùng trung bình cộng thông thường? Vì khi đó một giá trị rất tốt có thể che đi một giá trị rất tệ. Lấy một bộ phân loại đánh dấu tất cả mọi người trong một nhóm dân số có 1% bị bệnh. Nó phát hiện mọi người bệnh, nên $$R = 1$$, nhưng chỉ 1% báo động của nó là đúng, nên $$P = 0.01$$. Trung bình cộng là $$(1 + 0.01)/2 = 0.505$$, trông có vẻ chấp nhận được. Trung bình điều hòa thì nằm gần giá trị nhỏ hơn: $$F_1 = 2 \times 0.01 \times 1 / 1.01 = 0.0198$$. Với mô hình sàng lọc, có $$P = 0.267$$ và $$R = 0.8$$, ta được $$F_1 = 2 \times 0.267 \times 0.8 / 1.067 = 0.40$$.

Nếu bỏ sót một ca tệ hơn một báo động giả, hãy dùng $$F_\beta = (1 + \beta^2) P R / (\beta^2 P + R)$$, công thức coi recall quan trọng gấp $$\beta$$ lần precision. Với sàng lọc, $$\beta = 2$$ hay được dùng: $$F_2 = 5 \times 0.267 \times 0.8 / (4 \times 0.267 + 0.8) = 0.57$$. Cả hai điểm số đều không dùng TN, tức những người khỏe không bị đánh dấu. Điều đó hợp với các bài toán có lớp dương hiếm, nơi TN rất lớn với mọi mô hình hợp lý và sẽ che mất sự khác biệt.

## Đường cong ROC và AUC {#the-roc-curve-and-auc}

Precision, recall và F1 mô tả một ngưỡng. Để đánh giá toàn bộ điểm số, hãy nhìn mọi ngưỡng cùng lúc. Bắt đầu với một ngưỡng cao đến mức không ca nào bị đánh dấu, rồi hạ dần cho đến khi mọi ca đều bị đánh dấu. Với mỗi ngưỡng, vẽ một điểm có tỉ lệ dương tính giả trên trục ngang và tỉ lệ dương tính thật (recall) trên trục dọc. Đó là **đường cong ROC** (receiver operating characteristic, một cái tên đến từ kỹ thuật radar). Nó bắt đầu tại $$(0, 0)$$, kết thúc tại $$(1, 1)$$, và một bộ phân loại tốt hơn sẽ cong về phía góc trên bên trái $$(0, 1)$$: bắt hết mọi ca dương, không có báo động giả nào.

Lấy mười ví dụ, bốn dương và sáu âm, với điểm số của mô hình là

- các ca dương: 0.9, 0.8, 0.55, 0.4;
- các ca âm: 0.7, 0.5, 0.35, 0.3, 0.2, 0.1.

Sắp xếp cả mười ví dụ theo điểm số và hạ ngưỡng xuống, mỗi lần qua một ví dụ. Mỗi ca dương đi qua đẩy đường cong lên $$1/4$$, vì nó là một trong bốn ca, và mỗi ca âm đẩy nó sang phải $$1/6$$, vì nó là một trong sáu ca. Từ điểm cao nhất đến thấp nhất, thứ tự là P, P, N, P, N, P, N, N, N, N (P là dương, N là âm). Thứ tự này vẽ ra hình bậc thang trong Hình 1. Tại $$t = 0.5$$ (đánh dấu năm điểm số $$\ge 0.5$$), ba ca dương và hai ca âm bị đánh dấu: TPR $$= 3/4$$, FPR $$= 2/6$$, precision $$3/5$$.

<figure class="nb-fig">
<svg viewBox="0 0 460 300" width="460" role="img" aria-label="Đường cong ROC của mười ví dụ có điểm số: hình bậc thang từ (0,0) đến (1,1) với diện tích 0.875, nằm trên đường chéo của đoán ngẫu nhiên">
<rect class="fm" x="60" y="30" width="220" height="220" fill-opacity="0"/>
<line class="grid" x1="115" y1="250" x2="115" y2="30"/><line class="grid" x1="60" y1="195" x2="280" y2="195"/>
<line class="grid" x1="170" y1="250" x2="170" y2="30"/><line class="grid" x1="60" y1="140" x2="280" y2="140"/>
<line class="grid" x1="225" y1="250" x2="225" y2="30"/><line class="grid" x1="60" y1="85" x2="280" y2="85"/>
<line class="grid" x1="280" y1="250" x2="280" y2="30"/><line class="grid" x1="60" y1="30" x2="280" y2="30"/>
<path class="f1" fill-opacity="0.15" d="M60.0,250.0 L60.0,195.0 L60.0,140.0 L96.7,140.0 L96.7,85.0 L133.3,85.0 L133.3,30.0 L170.0,30.0 L206.7,30.0 L243.3,30.0 L280.0,30.0 L280.0,250.0 Z"/>
<line class="ax" x1="60" y1="250" x2="280" y2="250"/><line class="ax" x1="60" y1="250" x2="60" y2="30"/>
<line class="cm dash" x1="60" y1="250" x2="280" y2="30"/>
<path class="c1 thick" d="M60.0,250.0 L60.0,195.0 L60.0,140.0 L96.7,140.0 L96.7,85.0 L133.3,85.0 L133.3,30.0 L170.0,30.0 L206.7,30.0 L243.3,30.0 L280.0,30.0"/>
<circle class="f1" cx="60.0" cy="250.0" r="3.5"/>
<circle class="f1" cx="60.0" cy="195.0" r="3.5"/>
<text class="ts" x="66.0" y="208.0">t = 0.9</text>
<circle class="f1" cx="60.0" cy="140.0" r="3.5"/>
<text class="ts" x="66.0" y="153.0">t = 0.8</text>
<circle class="f1" cx="96.7" cy="140.0" r="3.5"/>
<text class="ts" x="102.7" y="153.0">t = 0.7</text>
<circle class="f1" cx="96.7" cy="85.0" r="3.5"/>
<text class="ts" x="102.7" y="98.0">t = 0.55</text>
<circle class="f1" cx="133.3" cy="85.0" r="3.5"/>
<text class="ts" x="147" y="98.0">t = 0.5</text>
<circle class="f1" cx="133.3" cy="30.0" r="3.5"/>
<text class="ts" x="139.3" y="43.0">t = 0.4</text>
<circle class="f1" cx="170.0" cy="30.0" r="3.5"/>
<circle class="f1" cx="206.7" cy="30.0" r="3.5"/>
<circle class="f1" cx="243.3" cy="30.0" r="3.5"/>
<circle class="f1" cx="280.0" cy="30.0" r="3.5"/>
<text class="ts tc" x="60" y="266">0</text><text class="ts" x="38" y="254">0</text>
<text class="ts tc" x="170" y="266">0.5</text><text class="ts" x="38" y="144">0.5</text>
<text class="ts tc" x="280" y="266">1</text><text class="ts" x="38" y="34">1</text>
<text class="t tc" x="170" y="286">tỉ lệ dương tính giả (FPR)</text>
<text class="t tc" transform="rotate(-90 24 140)" x="24" y="140">tỉ lệ dương tính thật (recall)</text>
<text class="ts" x="181" y="184">ngẫu nhiên: AUC 0.5</text>
<text class="tb" x="152" y="114">AUC = 21/24 = 0.875</text>
</svg>
<figcaption>Hình 1. Đường cong ROC của mười ví dụ có điểm số. Mỗi điểm là một ngưỡng t (đánh dấu các điểm số ≥ t); một ca dương đẩy đường cong lên, một ca âm đẩy nó sang phải. Vùng tô màu là AUC, bằng 0.875. Đường chéo nét đứt là một bộ phân loại cho điểm ngẫu nhiên (AUC 0.5).</figcaption>
</figure>

### AUC là một xác suất xếp hạng {#auc-is-a-ranking-probability}

**Diện tích dưới đường cong ROC** (area under the curve, AUC) có thể hiểu như một xác suất:

$$
\mathrm{AUC} = P\big(S^{+} > S^{-}\big),
$$

tức xác suất để một ca dương chọn ngẫu nhiên có điểm số cao hơn một ca âm chọn ngẫu nhiên ($$S^{+}$$ và $$S^{-}$$ là điểm số của chúng; trường hợp bằng nhau tính một nửa).

Lý do như sau. Mỗi khi ngưỡng hạ xuống và đi qua một ca âm, đường cong dịch sang phải một bước. Độ cao của nó lúc đó chính là tỉ lệ ca dương có điểm cao hơn ca âm ấy. Mọi bước đều rộng bằng nhau, nên diện tích dưới đường cong là trung bình của các độ cao này: tỉ lệ ca dương thắng một ca âm, lấy trung bình trên mọi ca âm.

<details class="nb-more" markdown="1">
<summary markdown="span">Vì sao diện tích bằng đúng xác suất này</summary>

Tại ngưỡng $$t$$, $$\mathrm{TPR}(t) = P(S^{+} > t)$$ và $$\mathrm{FPR}(t) = P(S^{-} > t)$$. Gọi $$f^{-}$$ là mật độ của điểm số các ca âm. Khi $$t$$ giảm một lượng $$dt$$, FPR tăng thêm $$f^{-}(t)\, dt$$, nên

$$
\mathrm{AUC} = \int \mathrm{TPR}\; d\,\mathrm{FPR} = \int_{-\infty}^{\infty} P(S^{+} > t)\, f^{-}(t)\, dt .
$$

Biểu thức dưới dấu tích phân nghĩa là "điểm số của ca âm bằng $$t$$, và ca dương vượt qua nó". Lấy tích phân theo $$t$$ chính là lấy trung bình theo điểm số của ca âm:

$$
\mathrm{AUC} = \mathbb{E}_{S^{-}}\big[P(S^{+} > S^{-} \mid S^{-})\big] = P(S^{+} > S^{-}) .
$$

</details>

**Kiểm tra bằng cách đếm cặp.** Có $$4 \times 6 = 24$$ cặp dương–âm. Hãy đếm những cặp mà ca dương có điểm cao hơn. Ca dương có điểm 0.9 thắng cả 6 ca âm, 0.8 thắng cả 6, 0.55 thắng 5 (tất cả trừ 0.7), và 0.4 thắng 4 (tất cả trừ 0.7 và 0.5). Tổng cộng là $$6 + 6 + 5 + 4 = 21$$, nên $$\mathrm{AUC} = 21/24 = 0.875$$: đúng bằng vùng tô màu trong Hình 1.

Vậy AUC chỉ đo chất lượng **xếp hạng**. Nếu bạn chia đôi mọi điểm số thì thứ tự vẫn như cũ và AUC cũng vậy, dù xác suất 0.9 đã thành 0.45. Vì vậy AUC không nói gì về việc các xác suất có đúng hay không, cũng không nói nên dùng ngưỡng nào. Điểm số ngẫu nhiên cho trung bình 0.5, và một thứ tự hoàn hảo cho 1. Dưới 0.5 nghĩa là các ca âm có xu hướng có điểm cao hơn các ca dương, nên đảo ngược thứ tự sẽ tốt hơn.

### Đường cong precision-recall khi lớp dương hiếm {#the-precision-recall-curve-for-rare-positives}

Đường cong ROC không phụ thuộc vào độ hiếm của lớp dương, vì TPR và FPR đều được tính riêng trong từng lớp. Điều đó hữu ích khi so sánh kết quả trên các tập dữ liệu có tỉ lệ mẫu dương khác nhau. Nhưng khi lớp dương hiếm, nó có thể che mất việc có bao nhiêu báo động là giả. Trong ví dụ sàng lọc, FPR bằng 0.022 trông nhỏ trên biểu đồ ROC, vậy mà nó ứng với 22 báo động giả so với chỉ 8 báo động đúng. **Đường cong precision-recall** cho thấy điều này. Nó được vẽ theo cùng một cách, mỗi ngưỡng một điểm, nhưng với recall trên trục ngang và precision trên trục dọc. Diện tích dưới nó được tóm tắt bằng **average precision** (AP), tức trung bình của các giá trị precision tại từng ca dương (được tính ở dưới). AP là con số tóm tắt thường dùng cho công cụ tìm kiếm và cho việc tìm vật thể trong ảnh. Điểm số ngẫu nhiên có AP xấp xỉ bằng tỉ lệ mẫu dương $$\pi$$, không phải 0.5. Vì vậy AP bằng 0.3 là kém nếu một nửa số ca là dương, và tốt hơn nhiều so với ngẫu nhiên nếu chỉ 1% là dương.

**ROC AUC hay AP?** Cả hai đều chấm cùng một thứ tự xếp hạng. Trên cùng một tập test, nếu đường cong ROC của một mô hình nằm trên đường cong của mô hình kia ở mọi nơi, thì đường cong precision-recall của nó cũng vậy, và ngược lại (Davis và Goadrich, 2006). Khi hai đường cong cắt nhau, hai con số có thể cho kết luận khác nhau, vì chúng đặt trọng số cho các sai lầm theo những cách khác nhau.

Lấy mười ví dụ, trong đó có hai ca dương, nên có $$2 \times 8 = 16$$ cặp dương–âm. Hai mô hình xếp hạng các ví dụ từ điểm cao nhất đến thấp nhất. Để tính AP, hãy đi từ trên xuống dưới danh sách và dừng lại ở mỗi ca dương. Precision ở đó là tỉ lệ ca dương trong số các ví dụ đã đi qua, và AP là trung bình của các precision này. Mô hình A có các ca dương ở vị trí 1 và 6. Tại vị trí 1, precision là 1 trên 1, tại vị trí 6 là 2 trên 6. Với AUC, ca dương thứ nhất của nó thắng cả 8 ca âm, còn ca ở vị trí 6 thắng 4 ca nằm dưới, nên nó thắng $$8 + 4 = 12$$ cặp. Ở mô hình B, mỗi ca dương có hai ca âm nằm trên, nên nó thắng $$6 + 6 = 12$$:

| Mô hình | Thứ hạng của các ca dương | Số cặp thắng | AUC | AP |
|---|---|---|---|---|
| A | thứ 1 và thứ 6 | 12 trong 16 | $$0.75$$ | $$(1/1 + 2/6)/2 = 0.67$$ |
| B | thứ 3 và thứ 4 | 12 trong 16 | $$0.75$$ | $$(1/3 + 2/4)/2 = 0.42$$ |

AUC tính mọi cặp bị xếp sai như nhau, nên hai mô hình hòa. AP thường phạt một sai lầm càng nặng khi nó càng gần đầu danh sách (McDermott et al., 2024), nên nó chọn A, mô hình có một ca dương ở vị trí đầu tiên.

Vì vậy, chỉ riêng việc lớp dương hiếm chưa phải là lý do để chọn AP. Điều quyết định là điểm số sẽ được dùng vào việc gì:

- Nếu chỉ phần đầu danh sách được xử lý, như trong tìm kiếm, hãy báo cáo AP.
- Nếu toàn bộ thứ hạng đều quan trọng, hoặc các tập test có tỉ lệ mẫu dương khác nhau, hãy báo cáo AUC.

## Xác suất có đúng không? Hiệu chuẩn (calibration) {#are-the-probabilities-right-calibration}

Một mô hình được **hiệu chuẩn tốt (well calibrated)** nếu trong tất cả các ca nó dự đoán xác suất 0.8, có khoảng 80% là dương. Điều này quan trọng mỗi khi chính xác suất được dùng đến, chẳng hạn khi bác sĩ chỉ điều trị cho bệnh nhân có nguy cơ trên 20%, hay khi một hệ thống chuyển một ca cho con người vì câu trả lời của nó quá không chắc chắn. AUC không cho biết một mô hình có được hiệu chuẩn hay không, vì nó chỉ dùng thứ tự của các điểm số.

Để kiểm tra, hãy xếp các dự đoán vào các nhóm, gọi là khoảng (bin), theo xác suất dự đoán: 0 đến 0.1, 0.1 đến 0.2, và cứ thế. Trong mỗi khoảng, so sánh xác suất dự đoán trung bình với tỉ lệ ca dương quan sát được. Vẽ đại lượng này theo đại lượng kia ta được **biểu đồ độ tin cậy (reliability diagram)**; một mô hình hiệu chuẩn tốt nằm trên đường chéo.

**Sai số hiệu chuẩn kỳ vọng (expected calibration error, ECE)** tóm tắt biểu đồ này thành một con số: khoảng chênh trung bình, có trọng số theo kích thước từng khoảng. Giả sử 100 dự đoán rơi vào hai khoảng:

- 60 dự đoán có trung bình 0.9, và 80% trong số đó là dương: chênh 0.1.
- 40 dự đoán có trung bình 0.3, và 35% trong số đó là dương: chênh 0.05.

Khoảng thứ nhất chứa 60% số dự đoán và khoảng thứ hai chứa 40%, nên ECE là $$0.6 \times 0.1 + 0.4 \times 0.05 = 0.08$$. Tổng quát,

$$
\mathrm{ECE} = \sum_{b} \frac{n_b}{N} \big\lvert \mathrm{acc}_b - \mathrm{conf}_b \big\rvert ,
$$

trong đó khoảng $$b$$ chứa $$n_b$$ trong số $$N$$ dự đoán, $$\mathrm{conf}_b$$ là xác suất dự đoán trung bình của chúng và $$\mathrm{acc}_b$$ là tỉ lệ ca thực sự dương trong số đó. (Với nhiều hơn hai lớp, phiên bản thường dùng chia khoảng theo xác suất của lớp được dự đoán, và khi đó $$\mathrm{acc}_b$$ là accuracy trong khoảng: xem [[Calibration and Uncertainty]].)

Các mạng nơ-ron lớn dùng để phân loại thường **quá tự tin**: chúng nói 95% nhưng tỉ lệ đúng lại thấp hơn thế. Chúng được huấn luyện bằng cross-entropy, loss này vẫn giảm thêm một chút khi câu trả lời đúng được đưa ra với độ tự tin cao hơn nữa, nên huấn luyện cứ đẩy các xác suất về phía 0 và 1 ([[Softmax]]). Một cách sửa đơn giản là **temperature scaling**. Mạng tính một điểm số thô, gọi là logit, cho mỗi lớp trước khi biến các điểm số thành xác suất. Chia mọi logit cho một số $$T > 1$$ thì các xác suất xích lại gần nhau hơn. Với hai lớp, logit bằng 3 ứng với xác suất 0.95; chia cho $$T = 2$$ được 1.5, ứng với 0.82. Hãy chọn $$T$$ cho log loss (định nghĩa ở dưới) thấp nhất trên tập validation. Thứ tự các lớp vẫn như cũ, nên lớp được dự đoán không thay đổi, và với hai lớp thì AUC cũng không đổi.

Có hai thước đo phụ thuộc vào cả thứ tự của điểm số lẫn độ hiệu chuẩn. **Log loss** là cross-entropy trong bài [[Loss Functions]]. **Brier score** là sai số bình phương trung bình giữa xác suất dự đoán và nhãn 0 hoặc 1: dự đoán 0.8 cho một ca hóa ra là dương bị phạt $$(0.8 - 1)^2 = 0.04$$. Cả hai, tính trung bình, nhỏ nhất khi mô hình dự đoán đúng các xác suất thật. Các thước đo có tính chất này gọi là *proper scoring rule*.

Hình 2 ghép ba phần vừa rồi lại trên một bài toán thật: quyết định xem một chữ số viết tay có phải là số 8 hay không.

<figure class="nb-fig">
<img src="/assets/img/notebook/evaluation-metrics-digits.png" alt="Ba hình con. a: đường cong ROC của logistic regression (AUC 0.977) và random forest (AUC 0.996) khi phát hiện chữ số 8 trong 899 chữ số test, cả hai đều bám sát góc trên bên trái, với ngưỡng 0.5 của logistic regression được đánh dấu tại tỉ lệ dương tính thật 0.71. b: đường cong precision-recall của logistic regression ở tỉ lệ mẫu dương 9.7% của tập test (average precision 0.84) và tính lại cho tỉ lệ mẫu dương 1% (average precision 0.49); tại ngưỡng 0.5, precision giảm từ 0.84 xuống 0.33. c: biểu đồ độ tin cậy; logistic regression bám theo đường chéo (ECE 0.011), còn random forest nằm phía trên, mọi chữ số mà nó gán xác suất khoảng 0.5 đến 0.9 thực ra đều là số 8 (ECE 0.062)." loading="lazy">
<figcaption>Hình 2. Hai bộ phân loại trả lời câu hỏi "chữ số này có phải số 8 không?" trên 899 chữ số kiểm tra: [[Logistic Regression]], một mô hình tuyến tính, và random forest, trung bình của nhiều cây quyết định ([[Decision Trees and Ensembles]]). (a) Random forest xếp hạng tốt hơn: AUC 0.996 so với 0.977. (b) Với logistic regression: nếu số 8 chỉ chiếm 1% các chữ số, đường cong ROC vẫn giữ nguyên, nhưng precision tại ngưỡng 0.5 sẽ giảm từ 0.84 xuống 0.33 (đường nhạt hơn). (c) Random forest xếp hạng tốt hơn, nhưng xác suất của nó lệch xa tần suất quan sát được hơn: ECE 0.062 so với 0.011. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Optical Recognition of Handwritten Digits, Alpaydin and Kaynak (1998), UCI Machine Learning Repository, CC BY 4.0, đi kèm scikit-learn. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Nhiều hơn hai lớp {#more-than-two-classes}

Với $$K$$ lớp, ma trận nhầm lẫn có kích thước $$K \times K$$, và precision, recall được tính cho từng lớp (lớp đó so với tất cả các lớp còn lại). Có hai cách lấy trung bình:

- Trung bình **macro** lấy trung bình cộng đơn giản qua các lớp, nên một lớp hiếm có trọng lượng ngang một lớp phổ biến. Với recall 0.9 trên một lớp 90 ví dụ và 0.5 trên một lớp 10 ví dụ, recall macro là $$(0.9 + 0.5)/2 = 0.7$$.
- Trung bình **micro** trước hết cộng các số đếm TP, FP và FN của mọi lớp. Trong ví dụ trên, $$81 + 5 = 86$$ trong 100 ví dụ được tìm thấy, nên recall micro là 0.86. Nếu mỗi ví dụ có đúng một nhãn, thì mỗi lỗi là một âm tính giả của lớp này và một dương tính giả của lớp khác. Khi đó precision, recall và F1 tính theo micro đều bằng accuracy.

Khi có những lớp hiếm mà bạn quan tâm, hãy báo cáo các điểm macro. Khi có rất nhiều lớp, như 1,000 lớp của tập ảnh ImageNet, **top-5 accuracy** tính một dự đoán là đúng nếu lớp thật nằm trong năm lớp có điểm số cao nhất.

## Hồi quy và mô hình ngôn ngữ {#regression-and-language-models}

Khi mô hình dự đoán một con số, hãy so dự đoán $$\hat y_i$$ với giá trị thật $$y_i$$ cho từng ví dụ trong $$N$$ ví dụ. Sai số là $$e_i = y_i - \hat y_i$$:

- **MSE** (sai số bình phương trung bình) $$= \frac{1}{N} \sum_i e_i^2$$. Căn bậc hai của nó, **RMSE**, có cùng đơn vị với $$y$$, chẳng hạn euro thay vì euro bình phương. Vì có phép bình phương, vài sai số lớn có thể chiếm phần lớn giá trị của nó.
- **MAE** (sai số tuyệt đối trung bình) $$= \frac{1}{N} \sum_i \lvert e_i \rvert$$. Ở đây mỗi sai số được tính tỉ lệ với độ lớn của nó, nên các giá trị cực đoan đơn lẻ ít ảnh hưởng hơn.
- $$R^2 = 1 - \mathrm{MSE} / \operatorname{Var}(y)$$ so mô hình với một mô hình luôn dự đoán trung bình của $$y$$, vốn có MSE bằng phương sai $$\operatorname{Var}(y)$$. $$R^2 = 1$$ nghĩa là không có sai số, và $$R^2 = 0.8$$ nghĩa là MSE thấp hơn 80% so với khi dự đoán trung bình. Nó bằng 0 với chính cách dự đoán trung bình và âm với mọi cách tệ hơn.

Chẳng hạn, bốn sai số $$(1, -1, 2, -10)$$ cho MSE $$= (1 + 1 + 4 + 100)/4 = 26.5$$, RMSE $$= \sqrt{26.5} = 5.15$$ và MAE $$= (1 + 1 + 2 + 10)/4 = 3.5$$. Riêng sai số bằng 10 đã đóng góp 100 trong tổng 106 của MSE, nhưng chỉ 10 trong tổng 14 của MAE.

[[Language Models|Mô hình ngôn ngữ]] đọc một văn bản và dự đoán **token** tiếp theo, tức một từ hoặc một mẩu của từ. Lấy một văn bản gồm $$T$$ token không dùng để huấn luyện. Với mỗi token $$x_t$$, xem xác suất $$p(x_t \mid x_{<t})$$ mà mô hình đã gán cho nó sau khi đọc các token đứng trước, $$x_{<t}$$. Trung bình của $$-\log p$$ là loss của mô hình trên mỗi token, và $$e$$ lũy thừa loss này chính là **perplexity**:

$$
\mathrm{PPL} = \exp\Big( -\frac{1}{T} \sum_{t=1}^{T} \log p(x_t \mid x_{<t}) \Big).
$$

Giả sử một mô hình không biết gì và gán cho mỗi token trong $$V$$ token khả dĩ cùng một xác suất $$1/V$$. Loss của nó sẽ là $$\log V$$ và perplexity là $$V$$. Vì vậy có thể hiểu perplexity là số token mà mô hình còn đang phân vân. Loss trung bình 2.0 cho $$e^{2} = 7.39$$: mô hình phân vân như thể chọn đều giữa khoảng 7 token. Chỉ so sánh perplexity giữa các mô hình cắt văn bản thành token theo cùng một cách (cùng một [[Tokenization|tokenizer]]), vì trung bình được tính trên mỗi token. Perplexity không cho biết một chatbot có trả lời hữu ích hay không. Để biết điều đó, người ta dùng các bộ bài kiểm tra theo nhiệm vụ và để con người hoặc mô hình khác đánh giá câu trả lời ([[Evaluating LLMs]]).

## Chọn thước đo {#choosing-a-metric}

Hãy chọn thước đo theo mục đích sử dụng của mô hình, và cố định nó trước khi nhìn vào kết quả test. Nếu không, bạn có thể vô tình chọn đúng thước đo trông đẹp nhất. Từ các phần ở trên có thể rút ra các quy tắc sau:

- **Cả hai lớp đều phổ biến và hai loại sai lầm có chi phí như nhau:** accuracy là đủ.
- **Lớp dương hiếm:** hãy báo cáo precision và recall tại ngưỡng mà bạn sẽ dùng, và vẽ đường cong precision-recall. Thêm AP nếu chỉ phần đầu danh sách được dùng. Thêm ROC AUC nếu toàn bộ thứ hạng đều quan trọng hoặc các tập test có tỉ lệ mẫu dương khác nhau.
- **Chính các xác suất được dùng đến:** hãy báo cáo thêm độ hiệu chuẩn và log loss.

Dù dùng thước đo nào, hãy báo cáo cả độ bất định của nó. Như bài [[Train, Validation and Test Sets]] đã cho thấy, accuracy đo trên 1,000 ví dụ có khoảng tin cậy 95% vào khoảng $$\pm 2$$ điểm, và một tỉ lệ đo trên lớp hiếm có khoảng rộng hơn nhiều ([Mỗi tỉ lệ có cỡ mẫu riêng](#each-rate-has-its-own-sample-size)). Khi so sánh hai mô hình, hãy tính khoảng tin cậy của *hiệu* giữa chúng. Trong Hình 2, AUC của random forest dẫn trước $$0.996 - 0.977 = 0.019$$. Hãy rút lại 899 chữ số test nhiều lần, có hoàn lại, và mỗi lần tính mức dẫn trước của random forest trên cùng các chữ số cho cả hai mô hình (bootstrap ghép cặp). Trong 95% trường hợp, mức dẫn trước nằm giữa 0.010 và 0.030. Khoảng này không chứa 0, nên khó giải thích khả năng xếp hạng tốt hơn ấy bằng may mắn.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Trong 200 email có 40 email rác. Một bộ lọc đánh dấu 25 email, trong đó 20 email là rác thật. Hãy tính precision, recall và F1 của nó.</summary>

Trong 25 email bị đánh dấu có 20 email rác, nên $$\mathrm{TP} = 20$$ và $$\mathrm{FP} = 25 - 20 = 5$$. Trong 40 email rác có 20 email bị bỏ sót, nên $$\mathrm{FN} = 40 - 20 = 20$$. Precision $$= 20/25 = 0.8$$, recall $$= 20/40 = 0.5$$, và $$F_1 = 2 \times 0.8 \times 0.5 / 1.3 = 0.62$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao F1 là trung bình điều hòa của precision và recall chứ không phải trung bình cộng thông thường?</summary>

Trung bình điều hòa nằm gần giá trị nhỏ hơn trong hai giá trị, nên mô hình không thể đạt điểm cao khi giỏi một vế mà vô dụng ở vế kia. Đánh dấu tất cả mọi người khi tỉ lệ mẫu dương là 0.01 cho $$R = 1$$ và $$P = 0.01$$: trung bình cộng là 0.505, còn $$F_1 = 0.0198$$ (xem [F1 và ngưỡng](#f1-and-the-threshold)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một bộ phân loại có AUC trên tập test là 0.99. Như vậy có thể tin ngay các xác suất mà nó dự đoán không?</summary>

Không. AUC chỉ phụ thuộc vào cách điểm số xếp các ca dương so với các ca âm; chia đôi mọi điểm số vẫn giữ nó ở 0.99 mà làm mọi xác suất sai đi. Trong Hình 2, random forest có AUC tốt hơn nhưng lại hiệu chuẩn kém hơn. Hãy xem biểu đồ độ tin cậy hoặc ECE (xem [Hiệu chuẩn](#are-the-probabilities-right-calibration)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trên một tập validation cân bằng (một nửa là ca dương), một bộ phát hiện có recall 0.9 và tỉ lệ dương tính giả 0.1, nên precision là 0.9. Khi triển khai thật, chỉ 1% số ca là dương, precision sẽ còn khoảng bao nhiêu?</summary>

Recall và FPR không phụ thuộc vào tỉ lệ mẫu dương, nên recall vẫn là 0.9 và FPR vẫn là 0.1. Thay chúng vào công thức với tỉ lệ mẫu dương $$\pi = 0.01$$:

$$
\text{precision} = \frac{0.9 \times 0.01}{0.9 \times 0.01 + 0.1 \times 0.99} = \frac{0.009}{0.108} \approx 0.083 .
$$

Cứ khoảng mười hai lần báo động thì chỉ một lần là thật, dù mô hình không hề thay đổi.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Các ca dương có điểm số 0.8 và 0.4; các ca âm có điểm số 0.6, 0.3 và 0.1. Hãy tính AUC mà không cần vẽ đường cong.</summary>

Đếm các cặp dương–âm mà ca dương có điểm cao hơn. Có $$2 \times 3 = 6$$ cặp; 0.8 thắng cả ba ca âm, 0.4 thắng hai, nên $$\mathrm{AUC} = 5/6 \approx 0.83$$.

</details>

## Tìm hiểu thêm {#learn-more}

- [CS229 cheatsheets (Amidi)](https://stanford.edu/~shervine/teaching/cs-229/): tờ "Machine learning tips and tricks" (ma trận nhầm lẫn, ROC, AUC, các thước đo).
- [An Introduction to Statistical Learning](https://www.statlearning.com/): chương 4 (Classification), phần bàn về các loại sai số, ngưỡng và đường cong ROC.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): quyển 1, chương lý thuyết quyết định (đường cong ROC và precision–recall).
- Davis và Goadrich (2006), [The Relationship Between Precision-Recall and ROC Curves](https://doi.org/10.1145/1143844.1143874): khi nào hai đường cong cho cùng kết luận, và khi nào diện tích của chúng thì không.
- McDermott et al. (2024), [A Closer Look at AUROC and AUPRC under Class Imbalance](https://arxiv.org/abs/2401.06091): hai diện tích này đặt trọng số cho các sai lầm ra sao, và vì sao AP không tự động là lựa chọn tốt hơn khi lớp dương hiếm.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Ba góc nhìn về hai bộ phân loại trả lời câu hỏi "chữ số này có phải số 8 không?", huấn luyện trên một nửa trong 1,797 chữ số của scikit-learn và kiểm tra trên 899 chữ số còn lại, trong đó có 87 số 8. (a) Đường cong ROC. Random forest xếp hạng tốt hơn logistic regression (AUC 0.996 so với 0.977). Tại t = 0.5, logistic regression đánh dấu 74 chữ số: TP = 62, FP = 12, FN = 25, TN = 800, nên recall là 62/87 = 0.71 và FPR là 12/812 = 0.015.

(b) Đường cong precision-recall của logistic regression. Ở tỉ lệ mẫu dương 9.7% của tập test, precision tại t = 0.5 là 0.84 và AP là 0.84. Đường màu nhạt hơn lấy cùng TPR và FPR ở mọi ngưỡng rồi áp dụng công thức tỉ lệ mẫu dương ở trên cho một tình huống triển khai mà chỉ 1% chữ số là số 8. Đường cong ROC không hề thay đổi, nhưng precision tại t = 0.5 giảm xuống 0.33 và AP xuống 0.49. Các đường chấm chấm là AP của một bộ chấm điểm ngẫu nhiên, bằng đúng tỉ lệ mẫu dương.

(c) Biểu đồ độ tin cậy. Logistic regression gần như được hiệu chuẩn tốt (ECE 0.011). Random forest thì thiếu tự tin, nghĩa là xác suất của nó quá dè dặt: trong các chữ số mà nó gán xác suất từ 0.5 đến 0.9, tất cả đều là số 8 (ECE 0.062). Mô hình có AUC tốt hơn lại hiệu chuẩn kém hơn, và AUC không thể cho thấy điều đó. Brier score, vốn thưởng cho cả khả năng xếp hạng lẫn độ hiệu chuẩn, vẫn chấm random forest tốt hơn (0.026 so với 0.031, càng thấp càng tốt).

</div>
