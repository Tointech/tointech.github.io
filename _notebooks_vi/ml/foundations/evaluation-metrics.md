---
title: Evaluation Metrics
subtitle: "Các thước đo đánh giá"
updated: 2027-01-01
order: 6
tags: [foundations, evaluation]
aliases: [Precision and Recall, ROC, AUC]
---

> **Vì sao quan trọng?** Loss dùng để huấn luyện hiếm khi là con số mà ta thực sự quan tâm. Một xét nghiệm sàng lọc ung thư đạt accuracy 99% vẫn có thể bỏ sót mọi bệnh nhân khi chỉ 1% số người bị bệnh; precision, recall và đường cong ROC cho biết mô hình thực sự làm đúng điều gì, và chọn sai thước đo là một trong những cách phổ biến nhất để tự lừa mình.

**Cần biết trước:** [[Train, Validation and Test Sets]] · [[Overfitting and Generalization]] · [[Loss Functions]] · [[Bayes' Theorem]]<br>**Đọc tiếp:** [[Logistic Regression]] · [[Decision Trees and Ensembles]] · [[Language Models]] · [[Multiple Instance Learning]] · [[Data Quality]] · [[Calibration and Uncertainty]] · [[Experiments and Statistics]] · [[Evaluating LLMs]] · [[Object Detection]]
{: .nb-path}

## Khi accuracy 99% chẳng nói lên điều gì {#when-99-accuracy-means-nothing}

Một xét nghiệm sàng lọc được chạy trên 1,000 bệnh nhân, trong đó có 10 người bị bệnh. Một mô hình trả lời "khỏe mạnh" cho tất cả mọi người sẽ đúng 990 lần: **accuracy** bằng 0.99. Vậy mà nó không phát hiện được một bệnh nhân nào. Accuracy, tức tỉ lệ dự đoán đúng, tính mọi ví dụ như nhau, nên khi một lớp chiếm 99% dữ liệu thì nó chủ yếu đo xem bạn dự đoán lớp đó tốt đến đâu. Phát hiện gian lận, sàng lọc bệnh, phát hiện lỗi sản phẩm và truy xuất thông tin đều có dạng như vậy.

Cách khắc phục là đếm riêng hai loại sai lầm, và tự hỏi mình quan tâm đến loại nào. Bỏ sót một ca ung thư (âm tính giả) và gửi một người khỏe mạnh đi sinh thiết (dương tính giả) có cái giá rất khác nhau. Một con số duy nhất không thể tự biết loại nào quan trọng hơn; bạn phải nói cho nó biết.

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

Với một bộ phân loại nhị phân, gọi lớp mà ta quan tâm là lớp "dương" (positive: bị bệnh, gian lận, có liên quan). Mọi dự đoán đều rơi vào một trong bốn ô của **ma trận nhầm lẫn (confusion matrix)**:

| | dự đoán dương | dự đoán âm |
|---|---|---|
| **thực tế dương** | dương tính thật (TP) | âm tính giả (FN) |
| **thực tế âm** | dương tính giả (FP) | âm tính thật (TN) |

Mọi thước đo cho phân loại nhị phân đều là tỉ số giữa bốn con số này. Các thước đo hay dùng nhất:

- **Precision** $$= \mathrm{TP} / (\mathrm{TP} + \mathrm{FP})$$: trong số các ca mô hình đánh dấu, tỉ lệ ca thực sự dương. "Khi nó báo động, nó đúng bao nhiêu lần?"
- **Recall** $$= \mathrm{TP} / (\mathrm{TP} + \mathrm{FN})$$, còn gọi là độ nhạy (sensitivity) hay **tỉ lệ dương tính thật (true-positive rate, TPR)**: trong số các ca dương thật, tỉ lệ mô hình bắt được.
- **Độ đặc hiệu (specificity)** $$= \mathrm{TN} / (\mathrm{TN} + \mathrm{FP})$$: trong số các ca âm thật, tỉ lệ mô hình xác nhận đúng là âm. Một trừ độ đặc hiệu là **tỉ lệ dương tính giả (false-positive rate, FPR)**, $$\mathrm{FP} / (\mathrm{FP} + \mathrm{TN})$$.
- **Accuracy** $$= (\mathrm{TP} + \mathrm{TN}) / N$$.

Precision và recall có chung tử số TP nhưng khác mẫu số: precision chia cho số ca dự đoán dương (một cột), recall chia cho số ca dương thực tế (một hàng).

## Tính tay: sàng lọc 1,000 bệnh nhân {#screening-1000-patients-by-hand}

Trở lại 1,000 bệnh nhân với 10 người bị bệnh. Một mô hình đánh dấu 30 bệnh nhân, và 8 người trong số đó nằm trong 10 người bệnh. Điền vào ma trận: $$\mathrm{TP} = 8$$; 22 người còn lại bị đánh dấu là khỏe mạnh, nên $$\mathrm{FP} = 22$$; 2 bệnh nhân bị bỏ sót, $$\mathrm{FN} = 2$$; và $$\mathrm{TN} = 1000 - 8 - 22 - 2 = 968$$.

- Precision $$= 8 / 30 = 0.267$$: chỉ khoảng một trong bốn lần báo động là thật.
- Recall $$= 8 / 10 = 0.80$$: cứ năm người bệnh thì nó bắt được bốn.
- FPR $$= 22 / 990 = 0.022$$: nó làm phiền khoảng 2% số người khỏe mạnh.
- Accuracy $$= (8 + 968) / 1000 = 0.976$$, *thấp hơn* mức 0.99 của mô hình "luôn khỏe mạnh", dù mô hình này hữu ích hơn nhiều.

### Precision phụ thuộc vào độ hiếm của lớp dương {#precision-depends-on-how-rare-positives-are}

Recall và FPR là các tỉ lệ tính trong một lớp thật, nên chúng không phụ thuộc vào việc lớp đó phổ biến đến đâu. Precision trộn cả hai lớp, nên nó có phụ thuộc.

Hãy đem cùng mô hình đó tới một nhóm dân số nguy cơ cao hơn, nơi có 100 trong 1,000 người mắc bệnh thay vì 10. Recall của nó vẫn là 0.80 và FPR vẫn là 0.022:

| | 10 người bệnh trong 1,000 | 100 người bệnh trong 1,000 |
|---|---|---|
| người bệnh bị báo động | $$0.8 \times 10 = 8$$ | $$0.8 \times 100 = 80$$ |
| người khỏe bị báo động | $$0.022 \times 990 \approx 22$$ | $$0.022 \times 900 \approx 20$$ |
| precision | $$8/30 = 0.267$$ | $$80/100 = 0.80$$ |

Mô hình không hề thay đổi; chỉ có nhóm dân số thay đổi. Vì vậy một con số precision sẽ vô nghĩa nếu không kèm tỉ lệ mẫu dương lúc đo, gọi là **prevalence**. Một tập validation có các lớp được cân bằng nhân tạo sẽ báo cáo precision tốt hơn nhiều so với khi triển khai thật.

[[Bayes' Theorem|Định lý Bayes]] cho cùng phép tính này dưới dạng công thức, với tỉ lệ mẫu dương $$\pi = P(\text{positive})$$:

$$
\text{precision} = P(\text{positive} \mid \text{flagged}) = \frac{\mathrm{TPR}\cdot \pi}{\mathrm{TPR} \cdot \pi + \mathrm{FPR} \cdot (1 - \pi)} .
$$

Với $$\mathrm{TPR} = 0.8$$ và $$\mathrm{FPR} = 0.022$$, ta được $$0.008 / (0.008 + 0.022) = 0.267$$ tại $$\pi = 0.01$$ và $$0.08 / (0.08 + 0.02) = 0.80$$ tại $$\pi = 0.1$$, đúng như trong bảng.

Phép tính này giả định rằng mỗi lớp trông như nhau ở cả hai nhóm dân số và chỉ có tỉ lệ pha trộn là thay đổi (đây là *label shift*, xem [[Distribution Shift]]). Nếu nhóm mới còn có những ca dương khó hơn hoặc những ca âm khác hẳn, TPR và FPR cũng thay đổi và phải được đo lại.

### Mỗi tỉ lệ có cỡ mẫu riêng {#each-rate-has-its-own-sample-size}

Xét nghiệm được chạy trên 1,000 người, nhưng recall của nó chỉ dựa trên 10 người bệnh. Với số lượng ít như vậy, 8 trên 10 chỉ là một ước lượng thô: recall thật có thể nằm ở bất cứ đâu từ 0.49 đến 0.94 (khoảng tin cậy 95%).

<details class="nb-more" markdown="1">
<summary markdown="span">Các khoảng tin cậy được tính thế nào (khoảng Wilson)</summary>

Xét nghiệm được chạy trên 1,000 ca, nhưng recall của nó chỉ dựa trên 10 ca dương, còn precision chỉ dựa trên 30 lần báo động. Một tỉ lệ $$\hat p$$ đo trên $$n$$ ca độc lập có sai số chuẩn $$\sqrt{\hat p (1 - \hat p) / n}$$, trong đó $$n$$ là mẫu số của chính tỉ lệ đó, không phải kích thước tập test. Khi số đếm nhỏ thế này, cách tính quen thuộc "cộng trừ 1.96 sai số chuẩn" không còn đúng: với recall, nó cho khoảng từ 0.55 đến 1.05, mà recall thì không thể vượt quá 1. **Khoảng Wilson (Wilson interval)** luôn nằm giữa 0 và 1 và vẫn đáng tin khi số đếm nhỏ. Với $$z = 1.96$$ cho mức 95%, hai đầu của khoảng là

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

Accuracy được biết chính xác đến khoảng một điểm phần trăm, còn với recall, đầu trên của khoảng gần gấp đôi đầu dưới. Kiểm tra thêm 1,000 ca âm cũng không giúp gì cho recall; chỉ có thêm ca dương mới làm khoảng này hẹp lại. Vì vậy, khi lên kế hoạch cho một tập test, hãy đếm số ca dương: cần khoảng 100 ca dương để biết một recall quanh 0.8 với sai số trong vòng 8 điểm.

Các công thức này chỉ đúng cho một tỉ lệ tính trên các ca độc lập. F1, AUC và AP không có dạng đó, nên hãy dùng bootstrap cho chúng ([[Experiments and Statistics#The bootstrap|Experiments and Statistics]]). Và nếu tập test có nhiều mẫu từ cùng một nguồn, chẳng hạn nhiều khung hình từ một video, thì các ca không còn độc lập và mọi khoảng ở trên đều quá hẹp: khi đó hãy lấy mẫu lại (resample) trọn từng nguồn, thay vì từng ca.

## F1 và ngưỡng {#f1-and-the-threshold}

Hầu hết các bộ phân loại trả về một điểm số, chẳng hạn xác suất $$\hat p(x)$$ từ [[Logistic Regression|logistic regression]], và dự đoán dương khi điểm số đạt từ **ngưỡng (threshold)** $$t$$ trở lên. Giá trị mặc định $$t = 0.5$$ là tùy ý. Hạ $$t$$ xuống sẽ đánh dấu nhiều ca hơn: recall tăng (ít bỏ sót hơn) và precision thường giảm (nhiều báo động giả hơn). Nâng $$t$$ lên thì ngược lại. Chọn $$t$$ là một quyết định về chi phí (được tính cụ thể trong [[Data Quality#Threshold moving|Data Quality]]), và nên được thực hiện trên dữ liệu validation, không phải dữ liệu test ([[Train, Validation and Test Sets]]).

Khi cần một con số duy nhất, **điểm F1** là trung bình điều hòa của precision $$P$$ và recall $$R$$:

$$
F_1 = \frac{2}{1/P + 1/R} = \frac{2PR}{P + R} .
$$

Vì sao dùng trung bình điều hòa mà không dùng trung bình cộng? Trung bình điều hòa bị chi phối bởi giá trị nhỏ hơn. Một bộ phân loại đánh dấu tất cả mọi người có $$R = 1$$ và $$P = \pi$$; với $$\pi = 0.01$$, trung bình cộng là 0.505, trông có vẻ ổn, trong khi $$F_1 = 0.0198$$, phản ánh đúng thực chất. Với mô hình sàng lọc ở trên, $$F_1 = 2 \times 0.267 \times 0.8 / 1.067 = 0.40$$. Dạng tổng quát $$F_\beta = (1 + \beta^2) P R / (\beta^2 P + R)$$ coi trọng recall gấp $$\beta$$ lần precision; với bài toán sàng lọc, khi bỏ sót phải trả giá đắt, $$F_2$$ hay được dùng (ở đây bằng $$0.57$$). F1 bỏ qua hoàn toàn TN, và đó đúng là điều bạn muốn khi các ca âm là phần đông không đáng quan tâm.

## Đường cong ROC và AUC {#the-roc-curve-and-auc}

Một cách nhìn không phụ thuộc ngưỡng: quét $$t$$ từ $$+\infty$$ (không đánh dấu gì) xuống $$-\infty$$ (đánh dấu tất cả) và với mỗi ngưỡng, vẽ tỉ lệ dương tính thật theo tỉ lệ dương tính giả. Đó là **đường cong ROC** (receiver operating characteristic, một cái tên đến từ kỹ thuật radar). Nó bắt đầu tại $$(0, 0)$$, kết thúc tại $$(1, 1)$$, và một bộ phân loại tốt hơn sẽ cong về phía góc trên bên trái $$(0, 1)$$: bắt hết mọi ca dương, không có báo động giả nào.

Lấy mười ví dụ, bốn dương và sáu âm, với điểm số của mô hình là

- các ca dương: 0.9, 0.8, 0.55, 0.4;
- các ca âm: 0.7, 0.5, 0.35, 0.3, 0.2, 0.1.

Sắp xếp cả mười ví dụ theo điểm số và hạ ngưỡng xuống, mỗi lần qua một ví dụ. Mỗi ca dương đi qua đẩy đường cong lên $$1/4$$; mỗi ca âm đẩy nó sang phải $$1/6$$. Thứ tự P, P, N, P, N, P, N, N, N, N (P là dương, N là âm) vẽ ra hình bậc thang trong Hình 1. Tại $$t = 0.5$$ (đánh dấu năm điểm số $$\ge 0.5$$), ba ca dương và hai ca âm bị đánh dấu: TPR $$= 3/4$$, FPR $$= 2/6$$, precision $$3/5$$.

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

**Diện tích dưới đường cong ROC** (area under the curve, AUC) có một ý nghĩa rất gọn:

$$
\mathrm{AUC} = P\big(S^{+} > S^{-}\big),
$$

tức xác suất để một ca dương chọn ngẫu nhiên có điểm số cao hơn một ca âm chọn ngẫu nhiên ($$S^{+}$$ và $$S^{-}$$ là điểm số của chúng; trường hợp bằng nhau tính một nửa).

Lý do gói trong một câu: mỗi khi ngưỡng hạ xuống và đi qua một ca âm, đường cong dịch sang phải một bước, và độ cao của nó lúc đó chính là tỉ lệ ca dương có điểm cao hơn ca âm ấy.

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

**Kiểm tra bằng cách đếm cặp.** Có $$4 \times 6 = 24$$ cặp dương–âm. Ca dương 0.9 thắng cả 6 ca âm, 0.8 thắng 6, 0.55 thắng 5 (tất cả trừ 0.7), 0.4 thắng 4. Tổng cộng $$21$$, nên $$\mathrm{AUC} = 21/24 = 0.875$$: đúng bằng vùng tô màu trong Hình 1.

Vậy AUC chỉ đo chất lượng **xếp hạng**. Mọi phép biến đổi tăng ngặt của điểm số đều giữ nguyên AUC, nên nó không nói gì về việc các xác suất có đúng hay không, cũng không nói nên dùng ngưỡng nào. Một bộ chấm điểm ngẫu nhiên đạt 0.5; một bộ xếp hạng hoàn hảo đạt 1; dưới 0.5 nghĩa là điểm số bị đảo ngược.

### Đường cong precision-recall khi lớp dương hiếm {#the-precision-recall-curve-for-rare-positives}

Đường cong ROC không nhạy với sự cân bằng giữa các lớp, vì TPR và FPR đều được tính riêng trong từng lớp. Đó là một điểm mạnh khi so sánh mô hình giữa các tập dữ liệu, nhưng khi lớp dương hiếm, biểu đồ có thể che mất việc có bao nhiêu báo động là giả. Với 990 ca âm, FPR bằng 0.022 trông có vẻ nhỏ trên biểu đồ ROC, vậy mà 22 báo động giả đó nhiều gần gấp ba lần 8 ca bắt đúng. **Đường cong precision-recall** (precision theo recall khi quét $$t$$) cho thấy điều này trực tiếp, vì precision phụ thuộc vào tỉ lệ mẫu dương. Diện tích dưới đường cong này, **average precision** (AP), là con số tóm tắt chuẩn trong truy xuất thông tin (information retrieval) và object detection. Một bộ chấm điểm ngẫu nhiên có AP bằng tỉ lệ mẫu dương $$\pi$$, không phải 0.5, nên phải đọc giá trị AP so với mức nền đó.

**ROC AUC hay AP?** Cả hai đều chấm cùng một thứ tự xếp hạng. Trên cùng một tập test, nếu đường cong của một mô hình nằm phía trên đường cong của mô hình kia ở mọi nơi trong không gian ROC, thì trong không gian precision-recall cũng vậy, và ngược lại (Davis và Goadrich, 2006). Khi hai đường cong cắt nhau, hai con số có thể cho kết luận khác nhau, vì chúng đặt trọng số cho các sai lầm theo những cách khác nhau.

Lấy mười ví dụ, trong đó có hai ca dương, nên có $$2 \times 8 = 16$$ cặp dương–âm. Hai mô hình xếp hạng các ví dụ từ điểm cao nhất đến thấp nhất. AP là trung bình của precision tại từng ca dương:

| Mô hình | Thứ hạng của các ca dương | Số cặp thắng | AUC | AP |
|---|---|---|---|---|
| A | thứ 1 và thứ 6 | 12 trong 16 | $$0.75$$ | $$(1/1 + 2/6)/2 = 0.67$$ |
| B | thứ 3 và thứ 4 | 12 trong 16 | $$0.75$$ | $$(1/3 + 2/4)/2 = 0.42$$ |

AUC tính mọi cặp bị xếp sai như nhau, nên hai mô hình hòa. AP thường phạt một sai lầm càng nặng khi nó càng gần đầu danh sách (McDermott et al., 2024), nên nó chọn A, mô hình có một ca dương ở vị trí đầu tiên.

Vì vậy, chỉ riêng việc lớp dương hiếm chưa phải là lý do để chọn AP; điều quyết định là điểm số được dùng vào việc gì:

- Nếu chỉ phần đầu danh sách được xử lý, như trong tìm kiếm, hãy báo cáo AP.
- Nếu toàn bộ thứ hạng đều quan trọng, hoặc các tập test có tỉ lệ mẫu dương khác nhau, hãy báo cáo AUC.

## Xác suất có đúng không? Hiệu chuẩn (calibration) {#are-the-probabilities-right-calibration}

Một mô hình được **hiệu chuẩn tốt (well calibrated)** nếu trong tất cả các ca nó dự đoán xác suất 0.8, có khoảng 80% là dương. Hiệu chuẩn quan trọng mỗi khi chính xác suất được dùng đến: quyết định điều trị cho ai, kết hợp các mô hình, hay từ chối trả lời khi không chắc chắn. AUC không nhìn thấy điều này, vì nó chỉ dùng thứ hạng.

Để kiểm tra, hãy chia các dự đoán vào các khoảng (bin) theo xác suất dự đoán (0 đến 0.1, 0.1 đến 0.2, ...), và trong mỗi khoảng, so sánh xác suất dự đoán trung bình với tỉ lệ ca dương quan sát được. Vẽ đại lượng này theo đại lượng kia ta được **biểu đồ độ tin cậy (reliability diagram)**; một mô hình hiệu chuẩn tốt nằm trên đường chéo.

**Sai số hiệu chuẩn kỳ vọng (expected calibration error, ECE)** tóm tắt biểu đồ này thành một con số: khoảng chênh trung bình, có trọng số theo kích thước từng khoảng. Giả sử 100 dự đoán rơi vào hai khoảng:

- 60 dự đoán có trung bình 0.9, và 80% trong số đó là dương: chênh 0.1.
- 40 dự đoán có trung bình 0.3, và 35% trong số đó là dương: chênh 0.05.

ECE là $$0.6 \times 0.1 + 0.4 \times 0.05 = 0.08$$. Tổng quát,

$$
\mathrm{ECE} = \sum_{b} \frac{n_b}{N} \big\lvert \mathrm{acc}_b - \mathrm{conf}_b \big\rvert ,
$$

trong đó khoảng $$b$$ chứa $$n_b$$ trong số $$N$$ dự đoán, $$\mathrm{conf}_b$$ là xác suất dự đoán trung bình của chúng và $$\mathrm{acc}_b$$ là tỉ lệ ca thực sự dương trong số đó. (Với nhiều hơn hai lớp, phiên bản thường dùng chia khoảng theo xác suất của lớp được dự đoán, và khi đó $$\mathrm{acc}_b$$ là accuracy trong khoảng: xem [[Calibration and Uncertainty]].)

Các bộ phân loại deep learning hiện đại thường **quá tự tin**: huấn luyện bằng cross-entropy cứ đẩy các logit ra xa nhau mãi (xem [[Softmax]]). Một cách sửa rẻ là **temperature scaling**: chia mọi logit cho một số vô hướng duy nhất $$T > 1$$, được chọn để cực tiểu hóa log loss trên tập validation. Cách này thay đổi độ tự tin nhưng không làm thay đổi lớp được dự đoán, và trong trường hợp nhị phân, AUC cũng giữ nguyên.

Có hai thước đo thưởng cho cả khả năng xếp hạng lẫn độ hiệu chuẩn, vì giá trị kỳ vọng của chúng đạt cực tiểu tại xác suất thật (chúng là các *proper scoring rule*): **log loss** (cross-entropy trong bài [[Loss Functions]]) và **Brier score**, tức sai số bình phương trung bình giữa xác suất dự đoán và nhãn 0/1.

Hình 2 ghép ba phần vừa rồi lại trên một bài toán thật: quyết định xem một chữ số viết tay có phải là số 8 hay không.

<figure class="nb-fig">
<img src="/assets/img/notebook/evaluation-metrics-digits.png" alt="Ba hình con. a: đường cong ROC của logistic regression (AUC 0.977) và random forest (AUC 0.996) khi phát hiện chữ số 8 trong 899 chữ số test, cả hai đều bám sát góc trên bên trái, với ngưỡng 0.5 của logistic regression được đánh dấu tại tỉ lệ dương tính thật 0.71. b: đường cong precision-recall của logistic regression ở tỉ lệ mẫu dương 9.7% của tập test (average precision 0.84) và tính lại cho tỉ lệ mẫu dương 1% (average precision 0.49); tại ngưỡng 0.5, precision giảm từ 0.84 xuống 0.33. c: biểu đồ độ tin cậy; logistic regression bám theo đường chéo (ECE 0.011), còn random forest nằm phía trên, mọi chữ số mà nó gán xác suất khoảng 0.5 đến 0.9 thực ra đều là số 8 (ECE 0.062)." loading="lazy">
<figcaption>Hình 2. Hai bộ phân loại trả lời câu hỏi "chữ số này có phải số 8 không?" trên 899 chữ số kiểm tra. (a) Random forest xếp hạng tốt hơn logistic regression. (b) Nếu số 8 chỉ chiếm 1% các chữ số, đường cong ROC vẫn giữ nguyên, nhưng precision giảm mạnh (đường nhạt hơn). (c) Mô hình xếp hạng tốt hơn lại cho xác suất kém trung thực hơn. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Optical Recognition of Handwritten Digits, Alpaydin and Kaynak (1998), UCI Machine Learning Repository, CC BY 4.0, đi kèm scikit-learn. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Nhiều hơn hai lớp {#more-than-two-classes}

Với $$K$$ lớp, ma trận nhầm lẫn có kích thước $$K \times K$$, và precision, recall được tính cho từng lớp (lớp đó so với tất cả các lớp còn lại). Có hai cách lấy trung bình:

- Trung bình **macro** lấy trung bình cộng đơn giản qua các lớp, nên một lớp hiếm có trọng lượng ngang một lớp phổ biến.
- Trung bình **micro** gộp tất cả các số đếm TP, FP, FN lại trước; với bài toán phân loại một nhãn, precision, recall và F1 tính theo micro đều bằng accuracy.

Khi các lớp mất cân bằng và các lớp hiếm lại quan trọng, hãy báo cáo các điểm macro. Với không gian nhãn lớn (1,000 lớp của ImageNet), **top-5 accuracy** tính một dự đoán là đúng nếu lớp thật nằm trong năm lớp có điểm số cao nhất.

## Hồi quy và mô hình ngôn ngữ {#regression-and-language-models}

Với các dự đoán giá trị thực có sai số $$e_i = y_i - \hat y_i$$:

- **MSE** $$= \frac{1}{N} \sum_i e_i^2$$ và căn bậc hai của nó, **RMSE**, có cùng đơn vị với $$y$$. Phép bình phương làm các sai số lớn lấn át phần còn lại.
- **MAE** $$= \frac{1}{N} \sum_i \lvert e_i \rvert$$, ít bị các điểm ngoại lai (outlier) chi phối hơn. Hằng số cực tiểu hóa MSE là trung bình của $$y$$; hằng số cực tiểu hóa MAE là trung vị.
- $$R^2 = 1 - \mathrm{MSE} / \operatorname{Var}(y)$$: tỉ lệ phương sai được giải thích, so với việc luôn dự đoán giá trị trung bình. Nó âm khi mô hình còn tệ hơn cả cách dự đoán đó.

Các sai số $$(1, -1, 2, -10)$$ cho MSE $$= (1 + 1 + 4 + 100)/4 = 26.5$$, RMSE $$= 5.15$$ và MAE $$= 3.5$$: riêng sai số bằng 10 đã đóng góp 100 trong tổng số 106 đơn vị bình phương.

[[Language Models|Mô hình ngôn ngữ]] được chấm bằng **perplexity**, tức lũy thừa e của cross-entropy trung bình trên mỗi token, tính trên văn bản giữ lại:

$$
\mathrm{PPL} = \exp\Big( -\frac{1}{T} \sum_{t=1}^{T} \log p(x_t \mid x_{<t}) \Big).
$$

Một mô hình phân phối đều trên bộ từ vựng gồm $$V$$ token có perplexity bằng $$V$$, nên có thể hiểu perplexity là "số lựa chọn hiệu dụng" cho mỗi token; một loss trung bình 2.0 nat cho $$e^{2} = 7.39$$. Perplexity chỉ so sánh được khi dùng cùng một [[Tokenization|tokenizer]], vì số token $$T$$ của cùng một đoạn văn bản thay đổi theo tokenizer. Với các mô hình ngôn ngữ đã triển khai, các benchmark theo từng nhiệm vụ và đánh giá mức độ ưa thích (preference) do con người hoặc mô hình chấm mới là những thứ có trọng lượng nhất.

## Chọn thước đo {#choosing-a-metric}

Thước đo nên xuất phát từ quyết định mà mô hình hỗ trợ, và nên được cố định trước khi nhìn vào kết quả test. Từ các phần ở trên có thể rút ra vài quy tắc kinh nghiệm. Khi các lớp cân bằng và chi phí của các loại sai lầm như nhau, accuracy là đủ. Khi lớp dương hiếm, hãy báo cáo precision và recall tại ngưỡng vận hành và vẽ đường cong PR; thêm AP nếu chỉ phần đầu danh sách được dùng, và ROC AUC nếu toàn bộ thứ hạng đều quan trọng hoặc các tập có tỉ lệ mẫu dương khác nhau. Khi xác suất được dùng để ra quyết định, hãy báo cáo thêm độ hiệu chuẩn và log loss. Và dù dùng thước đo nào, hãy báo cáo cả độ bất định của nó: như bài [[Train, Validation and Test Sets]] đã cho thấy, accuracy đo trên 1,000 ví dụ có khoảng tin cậy 95% vào khoảng $$\pm 2$$ điểm, và các tỉ lệ đo trên một lớp hiếm có khoảng rộng hơn nhiều ([Mỗi tỉ lệ có cỡ mẫu riêng](#each-rate-has-its-own-sample-size)). Khi so sánh hai mô hình, hãy tính khoảng tin cậy cho *hiệu* của chúng: trong Hình 2, bootstrap ghép cặp trên 899 chữ số cho thấy mức dẫn trước 0.019 về AUC của random forest nằm trong khoảng từ 0.010 đến 0.030, nên khả năng xếp hạng tốt hơn của nó không phải do may mắn.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Trong 200 email có 40 email rác. Một bộ lọc đánh dấu 25 email, trong đó 20 email là rác thật. Hãy tính precision, recall và F1 của nó.</summary>

$$\mathrm{TP} = 20$$, $$\mathrm{FP} = 5$$, $$\mathrm{FN} = 20$$. Precision $$= 20/25 = 0.8$$, recall $$= 20/40 = 0.5$$, và $$F_1 = 2 \times 0.8 \times 0.5 / 1.3 = 0.62$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao F1 là trung bình điều hòa của precision và recall chứ không phải trung bình cộng thông thường?</summary>

Trung bình điều hòa bị kéo về phía giá trị nhỏ hơn, nên mô hình không thể đạt điểm cao khi giỏi một vế mà vô dụng ở vế kia. Đánh dấu tất cả mọi người khi tỉ lệ mẫu dương là 0.01 cho $$R = 1$$ và $$P = 0.01$$: trung bình cộng là 0.505, còn $$F_1 = 0.0198$$ (xem [F1 và ngưỡng](#f1-and-the-threshold)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một bộ phân loại có AUC trên tập test là 0.99. Như vậy có thể tin ngay các xác suất mà nó dự đoán không?</summary>

Không. AUC chỉ phụ thuộc vào cách điểm số xếp các ca dương so với các ca âm; mọi phép biến đổi tăng ngặt của điểm số đều giữ nguyên nó. Trong Hình 2, random forest có AUC tốt hơn nhưng lại hiệu chuẩn kém hơn. Hãy xem biểu đồ độ tin cậy hoặc ECE (xem [Hiệu chuẩn](#are-the-probabilities-right-calibration)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trên một tập validation cân bằng (một nửa là ca dương), một bộ phát hiện có recall 0.9 và tỉ lệ dương tính giả 0.1, nên precision là 0.9. Khi triển khai thật, chỉ 1% số ca là dương, precision sẽ còn khoảng bao nhiêu?</summary>

Recall và FPR không phụ thuộc vào tỉ lệ mẫu dương, nên chỉ cần thay chúng vào công thức với $$\pi = 0.01$$:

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

**Hình 2: toàn bộ số đo.** Ba góc nhìn về hai bộ phân loại trả lời câu hỏi "chữ số này có phải số 8 không?", huấn luyện trên một nửa trong 1,797 chữ số của scikit-learn và kiểm tra trên 899 chữ số còn lại, trong đó có 87 số 8. (a) Đường cong ROC. Random forest xếp hạng tốt hơn logistic regression (AUC 0.996 so với 0.977). Tại t = 0.5, logistic regression đánh dấu 74 chữ số: TP = 62, FP = 12, FN = 25, TN = 800, nên recall bằng 0.71 tại FPR 0.015.

(b) Đường cong precision-recall của logistic regression. Ở tỉ lệ mẫu dương 9.7% của tập test, precision tại t = 0.5 là 0.84 và AP là 0.84. Đường màu nhạt hơn lấy cùng TPR và FPR ở mọi ngưỡng rồi áp dụng công thức tỉ lệ mẫu dương ở trên cho một tình huống triển khai mà chỉ 1% chữ số là số 8. Đường cong ROC không hề thay đổi, nhưng precision tại t = 0.5 giảm xuống 0.33 và AP xuống 0.49. Các đường chấm chấm là AP của một bộ chấm điểm ngẫu nhiên, bằng đúng tỉ lệ mẫu dương.

(c) Biểu đồ độ tin cậy. Logistic regression gần như được hiệu chuẩn tốt (ECE 0.011). Random forest thì thiếu tự tin: trong các chữ số mà nó gán xác suất từ 0.5 đến 0.9, tất cả đều là số 8 (ECE 0.062). Mô hình có AUC tốt hơn lại hiệu chuẩn kém hơn, và AUC không thể cho thấy điều đó. Brier score, vốn thưởng cho cả khả năng xếp hạng lẫn độ hiệu chuẩn, vẫn chấm random forest tốt hơn (0.026 so với 0.031, càng thấp càng tốt).

</div>
