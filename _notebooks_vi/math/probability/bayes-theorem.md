---
title: "Bayes' Theorem"
subtitle: "Định lý Bayes"
status: seed
updated: 2026-12-25
order: 3
tags: [probability]
aliases: [Bayes]
---
> **Vì sao quan trọng?** Ta thường biết: nếu một giả thuyết đúng thì bằng chứng dễ xuất hiện đến mức nào ("nếu bệnh nhân mắc bệnh, xét nghiệm cho kết quả dương tính 99% số lần"), nhưng điều ta muốn biết lại là chiều ngược lại ("khi xét nghiệm dương tính, khả năng bệnh nhân mắc bệnh là bao nhiêu?"). Định lý Bayes chuyển chiều này thành chiều kia. Đây là quy tắc đứng sau suy luận Bayes (Bayesian inference), ước lượng MAP, bộ phân loại naive Bayes và bước E của thuật toán EM.

**Cần biết trước:** [[Random Variables and Distributions]]<br>**Đọc tiếp:** [[Maximum Likelihood and MAP Estimation]] · [[Gaussian Mixture Models and EM]]
{: .nb-path}

## Cập nhật niềm tin bằng bằng chứng {#updating-a-belief-with-evidence}
Bắt đầu với một niềm tin (gọi là **tiên nghiệm**, prior), quan sát một bằng chứng, rồi cập nhật. Cập nhật nhiều hay ít tùy vào việc bằng chứng đó dễ xảy ra khi giả thuyết này đúng hơn bao nhiêu lần so với khi giả thuyết kia đúng.

Một ví dụ kinh điển gây bất ngờ: xét nghiệm tốt cho một bệnh hiếm. Ngay cả khi kết quả dương tính, nhiều khả năng bạn vẫn khỏe mạnh — vì người khỏe đông đến mức số ít ca dương tính giả của họ còn nhiều hơn số ca dương tính thật từ nhóm người bệnh hiếm hoi. Nếu đếm số người thay vì loay hoay với các con số phần trăm, điều này sẽ trở nên hiển nhiên (xem widget bên dưới).

Ví dụ xuyên suốt: một căn bệnh xảy ra ở 1% dân số. Xét nghiệm phát hiện được 99% người bệnh (độ nhạy, sensitivity) và báo nhầm 5% người khỏe (tỉ lệ dương tính giả, false-positive rate). Bạn có kết quả dương tính. Bạn có bị bệnh không?

## Chứng minh định lý {#deriving-the-theorem}
Từ định nghĩa xác suất có điều kiện, $$P(A, B) = P(A \mid B)\,P(B) = P(B \mid A)\,P(A)$$. Chia cho $$P(B)$$:

$$
P(A \mid B) = \frac{P(B \mid A)\; P(A)}{P(B)} .
$$

- $$P(A)$$ — **tiên nghiệm** (prior): niềm tin vào giả thuyết $$A$$ trước khi thấy bằng chứng.
- $$P(B \mid A)$$ — **độ hợp lý** (likelihood): bằng chứng có xác suất bao nhiêu nếu $$A$$ đúng.
- $$P(A \mid B)$$ — **hậu nghiệm** (posterior): niềm tin đã cập nhật sau khi thấy $$B$$.
- $$P(B)$$ — **bằng chứng** (evidence, đóng vai trò hằng số chuẩn hóa), tính bằng công thức xác suất toàn phần: $$P(B) = P(B \mid A)P(A) + P(B \mid \neg A)P(\neg A)$$.

Nói gọn: **hậu nghiệm ∝ độ hợp lý × tiên nghiệm**. Với tham số mô hình $$\theta$$ và dữ liệu $$\mathcal{D}$$:

$$
p(\theta \mid \mathcal{D}) = \frac{p(\mathcal{D} \mid \theta)\, p(\theta)}{p(\mathcal{D})} .
$$

## Tính tay bài toán xét nghiệm bệnh hiếm {#the-rare-disease-test-by-hand}
1. Tiên nghiệm: $$P(D) = 0.01$$, $$P(\neg D) = 0.99$$.
2. Độ hợp lý: $$P(+ \mid D) = 0.99$$, $$P(+ \mid \neg D) = 0.05$$.
3. Bằng chứng: $$P(+) = 0.99 \cdot 0.01 + 0.05 \cdot 0.99 = 0.0099 + 0.0495 = 0.0594$$.
4. Hậu nghiệm: $$P(D \mid +) = 0.0099 / 0.0594 = 1/6 \approx 16.7\%$$.

Tính lại bằng cách đếm người (như phần hiển thị của widget): trong 10,000 người, 100 người bệnh và 99 người trong số đó có kết quả dương tính; 9,900 người khỏe và 495 người trong số đó có kết quả dương tính. Vậy $$99 / (99 + 495) = 99/594 = 1/6$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="bayes" data-config='{"prior":0.01,"sens":0.99,"spec":0.95,"per":10000}'></div>
<figcaption>Thử xem: tỉ lệ mắc bệnh 1%, xét nghiệm có độ nhạy 99% và tỉ lệ dương tính giả 5% (độ đặc hiệu 95%). Cứ 10,000 người thì có 99 người bệnh và 495 người khỏe cho kết quả dương tính, nên P(bệnh ∣ +) = 99/594 = 1/6. Hãy tăng độ đặc hiệu lên 99.9% hoặc tăng tiên nghiệm lên 20% và xem hậu nghiệm nhảy vọt.</figcaption>
</figure>

Nhầm lẫn $$P(+ \mid D) = 99\%$$ với $$P(D \mid +) = 17\%$$ được gọi là **bỏ qua tỉ lệ nền** (base-rate neglect), và đây là một trong những lỗi xác suất phổ biến nhất (trong y khoa, ở tòa án, và cả khi đánh giá mô hình học máy: precision không phải là recall).

### Xét nghiệm dương tính lần thứ hai {#a-second-positive-test}
Giả sử một xét nghiệm thứ hai cũng cho kết quả dương tính, và hai kết quả độc lập với nhau *khi đã biết* bạn có bệnh hay không. (Một xét nghiệm lặp lại đúng sai sót cũ trên cùng một người thì không cho thêm thông tin gì.) Hậu nghiệm của hôm qua trở thành tiên nghiệm của hôm nay, $$P(D) = 1/6$$:

$$
P(D \mid +, +) = \frac{0.99 \cdot \tfrac16}{0.99 \cdot \tfrac16 + 0.05 \cdot \tfrac56} = \frac{0.165}{0.165 + 0.0417} \approx 0.80 .
$$

Hai lần dương tính đưa bạn từ 1% lên khoảng 80%. Bằng chứng tích lũy bằng các phép nhân nối tiếp — đó là lý do ta làm việc với log-xác suất: khi lấy log, phép nhân trở thành phép cộng.

## Dạng tỉ lệ cược: cập nhật bao nhiêu là đủ {#the-odds-form-how-much-to-update}
Mục đầu tiên đã nói rằng cập nhật nhiều hay ít tùy vào việc bằng chứng dễ xảy ra khi giả thuyết này đúng *hơn bao nhiêu lần* so với khi giả thuyết kia đúng. Dạng tỉ lệ cược (odds) của định lý Bayes nói điều đó một cách chính xác. Viết định lý Bayes cho $$A$$ và cho $$\neg A$$ rồi chia cho nhau; đại lượng bằng chứng $$P(B)$$ khó tính sẽ triệt tiêu:

$$
\frac{P(A \mid B)}{P(\neg A \mid B)} = \frac{P(B \mid A)}{P(B \mid \neg A)} \cdot \frac{P(A)}{P(\neg A)} .
$$

Nói gọn: **tỉ lệ cược hậu nghiệm = tỉ số hợp lý × tỉ lệ cược tiên nghiệm**. Tỉ lệ cược 1 : 4 nghĩa là xác suất 1/5. Tỉ số hợp lý (likelihood ratio) đo độ mạnh của bằng chứng: tỉ số bằng 1 nghĩa là bằng chứng dễ xảy ra như nhau dù giả thuyết nào đúng, nên không thay đổi gì; tỉ số bằng 20 nhân tỉ lệ cược của bạn lên 20 lần, bất kể bạn xuất phát từ đâu.

Lấy log, phép nhân trở thành phép cộng:

$$
\log \text{posterior odds} = \log \text{prior odds} + \log \text{likelihood ratio} .
$$

Mỗi bằng chứng, nếu độc lập với các bằng chứng khác khi đã biết giả thuyết đúng hay sai, cộng log tỉ số hợp lý của riêng nó vào một điểm số tích lũy. Đây đúng là dạng của [[Logistic Regression]]: logit $$\mathbf{w}^\top \mathbf{x} + b$$ là một log-odds, log-odds tiên nghiệm nằm trong bias $$b$$, và mỗi đặc trưng cộng thêm một phần bằng chứng có trọng số. Naive Bayes cũng có cùng dạng, chỉ khác là các trọng số được tính từ số đếm thay vì được học.

**Bài toán xét nghiệm theo tỉ lệ cược.** Tỉ số hợp lý của xét nghiệm là $$0.99 / 0.05 = 19.8$$. Tỉ lệ cược tiên nghiệm là $$1 : 99$$.

1. Sau một lần dương tính: $$19.8 : 99 = 1 : 5$$, nên $$P(D \mid +) = 1/6$$, như ở trên.
2. Sau hai lần dương tính: $$19.8 \cdot (1 : 5) = 3.96 : 1$$, nên $$P(D \mid +, +) = 3.96 / 4.96 \approx 0.80$$.

Tính theo log tự nhiên, log-odds tiên nghiệm là $$\ln(1/99) \approx -4.60$$ và mỗi lần xét nghiệm dương tính cộng thêm $$\ln 19.8 \approx 2.99$$: sau một lần, điểm số là $$-1.61$$ (vẫn dưới 0, nên "nhiều khả năng khỏe mạnh"), sau hai lần là $$+1.38$$ (trên 0, "nhiều khả năng mắc bệnh"). Dạng tỉ lệ cược cũng cho thấy vì sao bệnh hiếm đánh lừa trực giác: một xét nghiệm mạnh (tỉ số 19.8) vẫn chưa đủ để thắng tỉ lệ cược 1 : 99.

Các bước này cũng áp dụng được cho số đo thực tế. Hình 1 đoán xem một con chim cánh cụt Adelie có phải con đực không, trước hết dựa trên cân nặng, rồi thêm độ dày mỏ.

<figure class="nb-fig">
<img src="/assets/img/notebook/bayes-theorem-penguin-sex.png" alt="Ba hình con. a: histogram cân nặng của 73 con cái và 73 con đực chim cánh cụt Adelie, mỗi giới có một đường Gauss được khớp; tại 3.9 kg, đường của con đực cao gấp 5.0 lần đường của con cái. b: xác suất hậu nghiệm là con đực theo cân nặng, một đường cong hình chữ S cho tiên nghiệm 0.5 với tỉ lệ con đực quan sát được trong tám khoảng cân nặng nằm trên đó, và cùng đường cong đó dịch sang trái khi tiên nghiệm là 0.9, sang phải khi tiên nghiệm là 0.1. c: biểu đồ phân tán, mỗi con chim cánh cụt là một điểm với log tỉ số hợp lý từ độ dày mỏ theo log tỉ số hợp lý từ cân nặng, con cái ở góc dưới trái và con đực ở góc trên phải, được tách bởi đường chéo nơi tổng hai log tỉ số bằng 0; chỉ dùng cân nặng thì phân loại đúng 84%, dùng cả hai số đo thì đúng 89%." loading="lazy">
<figcaption>Hình 1. Quy tắc Bayes trên 146 con chim cánh cụt Adelie (73 cái, 73 đực): con này có phải con đực không? (a) Độ hợp lý p(x ∣ đực) và p(x ∣ cái) của cân nặng x, mỗi đường được khớp bằng một phân phối Gauss. Với một con nặng 3.9 kg, giả thuyết "đực" có độ hợp lý cao gấp 5.0 lần. (b) Hậu nghiệm P(đực ∣ x). Với tiên nghiệm 0.5 của mẫu (đường liền), nó khớp với tỉ lệ con đực quan sát được trong từng khoảng cân nặng (các chấm, khoảng tin cậy 95%). Cũng con chim 3.9 kg đó là con đực với xác suất 0.83, nhưng chỉ 0.36 trong một đàn có 10% là con đực, và 0.98 trong một đàn có 90% là con đực: độ hợp lý giữ nguyên, tiên nghiệm dịch chuyển đường cong. (c) Hai số đo trong dạng tỉ lệ cược. Log tỉ số hợp lý từ độ dày mỏ của mỗi con được cộng vào log tỉ số hợp lý từ cân nặng; đường thẳng là nơi tổng này, tức log-odds hậu nghiệm với tiên nghiệm 0.5, bằng 0. Chỉ dùng cân nặng thì phân loại đúng 84%, thêm độ dày mỏ thì đúng 89%. Cộng hai số đo lại nghĩa là coi chúng độc lập khi đã biết giới tính, đúng như giả định của naive Bayes. Ở đây điều đó chỉ gần đúng: hệ số tương quan giữa chúng là 0.16 trong nhóm con đực và 0.40 trong nhóm con cái, nên phép cộng đếm hai lần một phần bằng chứng. Nếu mô hình hóa cả sự tương quan này, các log tỉ số nhỏ đi trung bình khoảng một phần năm, nhưng tỉ lệ phân loại đúng vẫn là 89%.
<span class="nb-credit">Dữ liệu: Gorman, Williams và Fraser (2014), chim cánh cụt quần đảo Palmer, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Quy tắc Bayes trong học máy {#bayes-rule-in-machine-learning}
- [[Maximum Likelihood and MAP Estimation]]: MAP cực đại hóa hậu nghiệm $$p(\theta \mid \mathcal{D}) \propto p(\mathcal{D} \mid \theta)\,p(\theta)$$, và một tiên nghiệm Gauss trên các trọng số trở thành [[Regularization|chính quy hóa]] L2; ước lượng hợp lý cực đại là trường hợp đặc biệt với tiên nghiệm phẳng.
- [[Gaussian Mixture Models and EM]]: bước E dùng quy tắc Bayes để tính xác suất mỗi điểm đến từ mỗi cụm.
- [[Logistic Regression]] có thể được suy ra như hậu nghiệm $$P(y = 1 \mid \mathbf{x})$$ của một mô hình sinh (generative model), trong đó phân phối của mỗi lớp là Gauss với ma trận hiệp phương sai dùng chung.
- [[Autoencoders and VAEs]]: encoder xấp xỉ hậu nghiệm $$p(\mathbf{z} \mid \mathbf{x})$$, vốn không tính được trực tiếp.

Trong hầu hết các mô hình này, số hạng bằng chứng là phần khó. $$p(\mathcal{D}) = \int p(\mathcal{D} \mid \theta)\,p(\theta)\,d\theta$$ hiếm khi có dạng đóng; đó là lý do các phương pháp MAP, lấy mẫu và biến phân (variational) ra đời.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">20% email là thư rác (spam). Từ "prize" xuất hiện trong 40% thư rác và 2% email còn lại. $$P(\text{spam} \mid \text{prize})$$ bằng bao nhiêu?</summary>

$$P(\text{prize}) = 0.4 \cdot 0.2 + 0.02 \cdot 0.8 = 0.08 + 0.016 = 0.096$$, nên $$P(\text{spam} \mid \text{prize}) = 0.08 / 0.096 \approx 0.83$$. Đếm theo số lượng: trong 1000 email, 80 thư rác và 16 email bình thường chứa từ đó, và $$80/96 = 5/6$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vẫn email đó. Một từ thứ hai, độc lập với từ thứ nhất khi đã biết lớp, có khả năng xuất hiện trong thư rác cao gấp 3 lần so với email bình thường. Hãy cập nhật bằng dạng tỉ lệ cược.</summary>

Tỉ lệ cược tiên nghiệm là $$1 : 4$$; từ "prize" có tỉ số hợp lý $$0.4/0.02 = 20$$, cho $$5 : 1$$ (xác suất 5/6, như trên). Từ thứ hai nhân thêm 3: $$15 : 1$$, tức $$P = 15/16 \approx 0.94$$. Tính theo log của tỉ lệ cược, mỗi bằng chứng cộng thêm log tỉ số hợp lý của riêng nó (xem [Dạng tỉ lệ cược: cập nhật bao nhiêu là đủ](#the-odds-form-how-much-to-update)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một bộ phát hiện gian lận bắt được 95% giao dịch gian lận và báo động nhầm 2% giao dịch trung thực. Gian lận chiếm 0.1% tổng số giao dịch. Một giao dịch bị báo động: khả năng nó là gian lận có phải 95% không?</summary>

Không, đó chính là lỗi bỏ qua tỉ lệ nền. $$P(\text{fraud} \mid \text{flag}) = \frac{0.95 \cdot 0.001}{0.95 \cdot 0.001 + 0.02 \cdot 0.999} = \frac{0.00095}{0.02093} \approx 4.5\%$$. Giao dịch trung thực nhiều đến mức số báo động nhầm của chúng gấp khoảng 21 lần số gian lận bắt được. Nói theo ngôn ngữ đánh giá mô hình: recall là 95%, còn precision chỉ 4.5%.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao bạn có thể so sánh hai giả thuyết, hay tìm ước lượng MAP, mà không cần tính bằng chứng $$P(B)$$?</summary>

$$P(B)$$ là cùng một con số cho mọi giả thuyết: nó chỉ co giãn hậu nghiệm để tổng bằng 1. Nó triệt tiêu trong tỉ số của hai hậu nghiệm (dạng tỉ lệ cược), và không làm thay đổi vị trí hậu nghiệm lớn nhất. Thật may, vì với các mô hình có tham số, bằng chứng là một tích phân hiếm khi có dạng đóng.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một bộ phân loại logistic regression được huấn luyện trên dữ liệu cân bằng (50% dương tính) và được triển khai ở nơi chỉ 10% trường hợp là dương tính. Làm sao chỉnh đầu ra của nó mà không cần huấn luyện lại?</summary>

Logit là log của tỉ lệ cược hậu nghiệm, và tiên nghiệm chỉ góp vào dưới dạng một số hạng cộng. Đổi tỉ lệ cược tiên nghiệm từ $$1 : 1$$ sang $$1 : 9$$ nghĩa là cộng $$\ln(1/9) \approx -2.20$$ vào mọi logit (vào hệ số chặn), với giả định phân phối của từng lớp không đổi. Hình 1b cho thấy đúng phép dịch này trên dữ liệu chim cánh cụt.

</details>

## Tìm hiểu thêm {#learn-more}
- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): phần về xác suất có điều kiện và định lý Bayes, kèm các ví dụ giải chi tiết.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 6, mục về quy tắc tổng, quy tắc nhân và định lý Bayes.
- [Deep Learning book](https://www.deeplearningbook.org/): chương 3, mục 3.11 (Bayes' Rule).
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): quyển 1, chương 2 (Probability: univariate models), mục về quy tắc Bayes.
