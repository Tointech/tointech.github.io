---
title: "Bayes' Theorem"
subtitle: "Định lý Bayes"
updated: 2027-01-02
order: 3
tags: [probability]
aliases: [Bayes]
---

> **Vì sao quan trọng?** Ta thường biết: nếu một giả thuyết đúng thì bằng chứng dễ xuất hiện đến mức nào ("nếu bệnh nhân mắc bệnh, xét nghiệm cho kết quả dương tính 99% số lần"), nhưng điều ta muốn biết lại là chiều ngược lại ("khi xét nghiệm dương tính, khả năng bệnh nhân mắc bệnh là bao nhiêu?"). Định lý Bayes chuyển chiều này thành chiều kia. Các bộ lọc thư rác, xét nghiệm y khoa và việc huấn luyện nhiều mô hình đều dùng nó.

**Cần biết trước:** [[Random Variables and Distributions]]<br>**Đọc tiếp:** [[Maximum Likelihood and MAP Estimation]] · [[Gaussian Mixture Models and EM]]
{: .nb-path}

## Cập nhật niềm tin bằng bằng chứng {#updating-a-belief-with-evidence}

Bắt đầu với một xác suất cho giả thuyết của bạn, gọi là **tiên nghiệm** (prior). Chẳng hạn "đêm qua trời mưa", 30%. Sau đó bạn thấy một bằng chứng, đường phố ướt, và cập nhật xác suất này. Nó thay đổi nhiều hay ít tùy vào một phép so sánh: đường ướt dễ xảy ra đến đâu nếu trời đã mưa, và dễ xảy ra đến đâu nếu trời không mưa?

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/bayes-theorem.svg" alt="" width="120" height="84">
<div markdown="1">

**Một kết quả dương tính.** Đây là ví dụ xuyên suốt của bài. Một căn bệnh xảy ra ở 1% dân số. Xét nghiệm phát hiện được 99% người bệnh (độ nhạy, sensitivity) và báo nhầm 5% người khỏe (tỉ lệ dương tính giả, false-positive rate). Vậy nó đúng với 95% người khỏe, và con số này gọi là độ đặc hiệu (specificity). Bạn có kết quả dương tính. Bạn có nhiều khả năng bị bệnh hay khỏe mạnh hơn?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="bayes" data-config='{"prior":0.01,"sens":0.99,"spec":0.95,"per":10000,"play":true}'></div>
<figcaption>Bấm nút để chạy. Mỗi ô vuông là một trong 1,000 người. Người bệnh được xét nghiệm trước, rồi tới người khỏe. Cuối cùng, bảng bên phải cho con số chính xác trên 10,000 người: 99 người bệnh và 495 người khỏe có kết quả dương tính. Vậy P(bệnh ∣ +), xác suất mắc bệnh khi biết kết quả dương tính, là 99/(99 + 495) = 99/594 = 1/6.</figcaption>
</figure>

Bạn thấy gì?

- **Xét nghiệm này hầu như không bỏ sót ai.** Nó tìm ra 99 trong mỗi 100 người bệnh.
- **Vậy mà phần lớn ca dương tính là người khỏe (xanh dương).** Cứ mỗi người bệnh lại có 99 người khỏe, nên chỉ 5% số người khỏe cũng đã nhiều hơn toàn bộ người bệnh.
- **Dương tính nghĩa là: bạn là một trong các ô được tô màu.** Trong số đó chỉ có 1 trên 6 ô màu cam.
- **Bây giờ hãy đổi điểm xuất phát.** Tăng xác suất tiên nghiệm lên 20% thì kết quả dương tính có nghĩa là 83% thay vì 17%. Hoặc giữ tiên nghiệm ở 1% và tăng độ đặc hiệu lên 99.9%: khi đó nó có nghĩa là 91%.

## Chứng minh định lý {#deriving-the-theorem}

Gọi $$A$$ là giả thuyết ("mắc bệnh") và $$B$$ là bằng chứng ("xét nghiệm dương tính"). Quy tắc nhân trong [[Random Variables and Distributions]] cho xác suất để cả hai cùng đúng, và có thể viết nó theo hai cách: $$P(A, B) = P(A \mid B)\,P(B) = P(B \mid A)\,P(A)$$. Chia đẳng thức cuối cho $$P(B)$$:

$$
P(A \mid B) = \frac{P(B \mid A)\; P(A)}{P(B)} .
$$

- $$P(A)$$ — **tiên nghiệm** (prior): niềm tin vào giả thuyết $$A$$ trước khi thấy bằng chứng.
- $$P(B \mid A)$$ — **độ hợp lý** (likelihood): bằng chứng có xác suất bao nhiêu nếu $$A$$ đúng.
- $$P(A \mid B)$$ — **hậu nghiệm** (posterior): niềm tin đã cập nhật sau khi thấy $$B$$.
- $$P(B)$$ — **bằng chứng** (evidence): xét chung, bằng chứng có xác suất bao nhiêu. Viết $$\neg A$$ cho "không $$A$$" (khỏe mạnh). Một kết quả dương tính đến từ người bệnh hoặc từ người khỏe, nên ta cộng hai trường hợp lại: $$P(B) = P(B \mid A)P(A) + P(B \mid \neg A)P(\neg A)$$. Đó là **công thức xác suất toàn phần** (law of total probability).

$$P(B)$$ là cùng một con số cho "mắc bệnh" và cho "khỏe mạnh". Nó chỉ làm cho hai hậu nghiệm cộng lại bằng 1. Vì vậy quy tắc này thường được viết gọn là **hậu nghiệm ∝ độ hợp lý × tiên nghiệm**, trong đó ∝ nghĩa là "tỉ lệ với": bằng nhau nếu không kể một thừa số không đổi.

Cũng quy tắc này được dùng để học một mô hình từ dữ liệu. Khi đó giả thuyết là một giá trị của các tham số $$\theta$$ (theta) của mô hình, tức những con số cần học, và bằng chứng là dữ liệu $$\mathcal{D}$$:

$$
p(\theta \mid \mathcal{D}) = \frac{p(\mathcal{D} \mid \theta)\, p(\theta)}{p(\mathcal{D})} .
$$

## Tính tay bài toán xét nghiệm bệnh hiếm {#the-rare-disease-test-by-hand}

Viết $$D$$ cho "mắc bệnh", $$\neg D$$ cho "khỏe mạnh" và $$+$$ cho "xét nghiệm dương tính".

1. Tiên nghiệm: $$P(D) = 0.01$$, $$P(\neg D) = 0.99$$.
2. Độ hợp lý: $$P(+ \mid D) = 0.99$$, $$P(+ \mid \neg D) = 0.05$$.
3. Bằng chứng, gồm bệnh và dương tính cộng với khỏe và dương tính: $$P(+) = 0.99 \cdot 0.01 + 0.05 \cdot 0.99 = 0.0099 + 0.0495 = 0.0594$$.
4. Hậu nghiệm, tức phần người bệnh trong tất cả ca dương tính: $$P(D \mid +) = 0.0099 / 0.0594 = 1/6 \approx 16.7\%$$.

Tính lại bằng cách đếm người (như phần hiển thị của widget): trong 10,000 người, 100 người bệnh và 99 người trong số đó có kết quả dương tính; 9,900 người khỏe và 495 người trong số đó có kết quả dương tính. Vậy $$99 / (99 + 495) = 99/594 = 1/6$$.

Nhầm lẫn $$P(+ \mid D) = 99\%$$ với $$P(D \mid +) = 17\%$$ được gọi là **bỏ qua tỉ lệ nền** (base-rate neglect), vì nó quên mất rằng căn bệnh vốn hiếm đến đâu. Hai con số này cũng xuất hiện khi đánh giá một bộ phân loại. Tỉ lệ trường hợp thật mà nó tìm ra, ở đây là 99%, gọi là **recall**. Tỉ lệ báo động đúng trong số các báo động của nó, ở đây là 17%, gọi là **precision**. Recall cao không có nghĩa là precision cao.

### Xét nghiệm dương tính lần thứ hai {#a-second-positive-test}

Giả sử một xét nghiệm thứ hai cũng cho kết quả dương tính, và hai kết quả độc lập với nhau *khi đã biết* bạn có bệnh hay không. (Một xét nghiệm lặp lại đúng sai sót cũ trên cùng một người thì không cho thêm thông tin gì.) Hậu nghiệm sau xét nghiệm thứ nhất là tiên nghiệm cho xét nghiệm thứ hai, $$P(D) = 1/6$$ và $$P(\neg D) = 5/6$$:

$$
P(D \mid +, +) = \frac{0.99 \cdot \tfrac16}{0.99 \cdot \tfrac16 + 0.05 \cdot \tfrac56} = \frac{0.165}{0.165 + 0.0417} \approx 0.80 .
$$

Hai lần dương tính đưa bạn từ 1% lên khoảng 80%.

## Dạng tỉ lệ cược của định lý Bayes {#the-odds-form-of-bayes-theorem}

Có một cách ngắn hơn để cập nhật như trên. Nó dùng **tỉ lệ cược** (odds): xác suất của "có" so với xác suất của "không". Tỉ lệ cược 1 : 4 nghĩa là cứ một "có" thì có bốn "không", tức 1 trong 5 trường hợp, xác suất 1/5. Giống như với phân số, có thể nhân hoặc chia cả hai vế cho cùng một số: 2 : 8 cũng là 1 : 4.

**Bài toán xét nghiệm theo tỉ lệ cược.** Trước khi xét nghiệm, tỉ lệ cược mắc bệnh là $$1 : 99$$, một người bệnh ứng với 99 người khỏe. Kết quả dương tính dễ xảy ra ở người bệnh gấp $$0.99 / 0.05 = 19.8$$ lần so với người khỏe. Con số này là **tỉ số hợp lý** (likelihood ratio). Để cập nhật, nhân vế trái của tỉ lệ cược với nó:

1. Sau một lần dương tính: $$(19.8 \cdot 1) : 99 = 1 : 5$$, nên $$P(D \mid +) = 1/(1 + 5) = 1/6$$, như ở trên.
2. Sau hai lần dương tính: $$(19.8 \cdot 1) : 5 = 3.96 : 1$$, nên $$P(D \mid +, +) = 3.96 / 4.96 \approx 0.80$$.

Cách tính này cũng cho thấy vì sao ở đây một kết quả dương tính là chưa đủ. Phải có tỉ số hợp lý trên 99 mới biến được tỉ lệ cược 1 : 99 thành "nhiều khả năng bệnh hơn khỏe", mà xét nghiệm này chỉ có 19.8.

**Quy tắc tổng quát.** Viết định lý Bayes cho $$A$$ và cho $$\neg A$$ rồi chia cho nhau. Đại lượng bằng chứng $$P(B)$$ giống nhau ở cả hai, nên nó triệt tiêu:

$$
\frac{P(A \mid B)}{P(\neg A \mid B)} = \frac{P(B \mid A)}{P(B \mid \neg A)} \cdot \frac{P(A)}{P(\neg A)} .
$$

Nói gọn: **tỉ lệ cược hậu nghiệm = tỉ số hợp lý × tỉ lệ cược tiên nghiệm**. Tỉ số hợp lý đo độ mạnh của bằng chứng. Tỉ số bằng 1 nghĩa là bằng chứng dễ xảy ra như nhau dù giả thuyết nào đúng, nên không thay đổi gì. Tỉ số bằng 20 nhân tỉ lệ cược của bạn lên 20 lần, bất kể tỉ lệ cược tiên nghiệm là bao nhiêu.

**Khi lấy log, bằng chứng cộng dồn lại.** Vì $$\log(xy) = \log x + \log y$$, lấy log biến phép nhân thành phép cộng:

$$
\log \text{posterior odds} = \log \text{prior odds} + \log \text{likelihood ratio} .
$$

Trong bài toán xét nghiệm, log tự nhiên của tỉ lệ cược tiên nghiệm là $$\ln(1/99) \approx -4.60$$, và mỗi lần dương tính cộng thêm $$\ln 19.8 \approx 2.99$$. Tổng bằng 0 nghĩa là tỉ lệ cược 1 : 1, vì $$\ln 1 = 0$$. Sau một lần, tổng là $$-4.60 + 2.99 = -1.61$$, vẫn dưới 0, nên "nhiều khả năng khỏe mạnh". Sau hai lần, tổng là $$-1.61 + 2.99 = 1.38$$, trên 0, nên "nhiều khả năng mắc bệnh". Mỗi bằng chứng cộng thêm log tỉ số hợp lý của riêng nó theo cách này, miễn là nó độc lập với các bằng chứng khác khi đã biết giả thuyết đúng hay sai.

[[Logistic Regression]], một bộ phân loại sẽ học ở phần sau, có dạng này. Nó nhân mỗi con số đầu vào (đặc trưng) $$x_i$$ với một trọng số đã học $$w_i$$, cộng các kết quả lại rồi cộng thêm một hằng số $$b$$. Điểm số này, $$\mathbf{w}^\top \mathbf{x} + b$$, được hiểu là log của tỉ lệ cược, hay **log-odds**. Log-odds tiên nghiệm nằm trong $$b$$, và mỗi đặc trưng cộng thêm bằng chứng $$w_i x_i$$ của nó. Bộ phân loại **naive Bayes** cũng cộng các bằng chứng lại, mỗi đặc trưng một phần, chẳng hạn mỗi từ trong e-mail một phần. Nó tính mỗi phần bằng cách đếm: từ này xuất hiện trong thư rác thường xuyên đến đâu, và trong các e-mail khác thường xuyên đến đâu?

Các bước này cũng áp dụng được cho số đo thực tế. Hình 1 đoán xem một con chim cánh cụt Adelie có phải con đực không, trước hết dựa trên cân nặng, rồi thêm độ dày mỏ, tức chiều cao của mỏ đo từ trên xuống dưới.

<figure class="nb-fig">
<img src="/assets/img/notebook/bayes-theorem-penguin-sex.png" alt="Ba hình con. a: histogram cân nặng của 73 con cái và 73 con đực chim cánh cụt Adelie, mỗi giới có một đường Gauss được khớp; tại 3.9 kg, đường của con đực cao gấp 5.0 lần đường của con cái. b: xác suất hậu nghiệm là con đực theo cân nặng, một đường cong hình chữ S cho tiên nghiệm 0.5 với tỉ lệ con đực quan sát được trong tám khoảng cân nặng nằm trên đó, và cùng đường cong đó dịch sang trái khi tiên nghiệm là 0.9, sang phải khi tiên nghiệm là 0.1. c: biểu đồ phân tán, mỗi con chim cánh cụt là một điểm với log tỉ số hợp lý từ độ dày mỏ theo log tỉ số hợp lý từ cân nặng, con cái ở góc dưới trái và con đực ở góc trên phải, được tách bởi đường chéo nơi tổng hai log tỉ số bằng 0; chỉ dùng cân nặng thì phân loại đúng 84%, dùng cả hai số đo thì đúng 89%." loading="lazy">
<figcaption>Hình 1. Con chim cánh cụt Adelie này có phải con đực không? (a) Cân nặng 3.9 kg gặp ở nhóm con đực thường xuyên gấp 5 lần, nên tỉ số hợp lý là 5. (b) Câu trả lời còn phụ thuộc vào đàn. Khi số con đực bằng số con cái, tỉ lệ cược là 5 : 1, tức xác suất 5/6 ≈ 0.83. Trong một đàn có 10% con đực, nó chỉ là 5 · (1 : 9) = 5 : 9, tức xác suất 5/14 ≈ 0.36. (c) Số đo thứ hai cộng thêm bằng chứng vào số đo thứ nhất: 89% số chim được phân loại đúng, tăng từ 84%. <a href="#figure-1-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Gorman, Williams và Fraser (2014), chim cánh cụt quần đảo Palmer, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Mô hình Beta-Bernoulli {#the-beta-bernoulli-model}

Đến giờ giả thuyết chỉ là có hoặc không. Nhiều khi nó là một con số: tỉ lệ $$\theta$$ khách hàng hài lòng của một cửa hàng là bao nhiêu? Nó có thể là bất kỳ số nào từ 0 đến 1, nên lúc này tiên nghiệm là một hàm mật độ, tức một đường cong theo $$\theta$$, cao ở nơi bạn cho rằng $$\theta$$ dễ nằm đó. Hậu nghiệm cũng là một đường cong như vậy. Lựa chọn quen thuộc là **phân phối Beta**, $$\text{Beta}(a, b)$$. Mật độ của nó tỉ lệ với $$\theta^{a-1}(1-\theta)^{b-1}$$ và trung bình của nó là $$a/(a+b)$$. Hai số dương $$a$$ và $$b$$ quyết định hình dạng của nó. $$\text{Beta}(1, 1)$$ là phẳng: mọi $$\theta$$ đều có khả năng như nhau. $$\text{Beta}(10, 10)$$ có đỉnh tại 0.5. $$a + b$$ càng lớn thì đỉnh càng hẹp và niềm tin càng chắc (ô bên trái của Hình 2).

**Cập nhật là cộng thêm số đếm.** Giả sử 8 trong 10 khách hài lòng. Cộng 8 khách hài lòng vào $$a$$ và 2 khách còn lại vào $$b$$:

| Tiên nghiệm | Trung bình tiên nghiệm | Hậu nghiệm sau 8 trên 10 | Trung bình hậu nghiệm |
|---|---|---|---|
| $$\text{Beta}(1, 1)$$ | 0.5 | $$\text{Beta}(9, 3)$$ | $$9/12 = 0.75$$ |
| $$\text{Beta}(10, 10)$$ | 0.5 | $$\text{Beta}(18, 12)$$ | $$18/30 = 0.60$$ |

Cả hai tiên nghiệm đều bắt đầu ở 0.5, nhưng tiên nghiệm chắc hơn dịch chuyển ít hơn: tới 0.60 thay vì 0.75.

Để hiểu vì sao cộng số đếm là đúng, giả sử ta quan sát $$k$$ khách hài lòng trong $$n$$ khách. Một khách hài lòng với xác suất $$\theta$$ và không hài lòng với xác suất $$1 - \theta$$. Nếu các khách độc lập với nhau thì các xác suất này nhân với nhau, và độ hợp lý là $$\theta^k (1-\theta)^{n-k}$$. Nhân nó với tiên nghiệm, các số mũ cộng lại:

$$
p(\theta \mid \mathcal{D}) \propto \theta^{k}(1-\theta)^{n-k} \cdot \theta^{a-1}(1-\theta)^{b-1} = \theta^{a+k-1}(1-\theta)^{b+n-k-1} .
$$

Đó là $$\text{Beta}(a + k,\ b + n - k)$$: vẫn là một phân phối Beta, nên bạn không bao giờ phải tính bằng chứng $$p(\mathcal{D})$$, vốn là một tích phân theo $$\theta$$. Một tiên nghiệm mà hậu nghiệm vẫn thuộc cùng họ được gọi là **liên hợp** (conjugate) với độ hợp lý. (Với dữ liệu có nhiều hơn hai loại, phân phối Dirichlet làm điều tương tự.) Tính liên hợp làm cho phép tính dễ dàng. Nó không làm cho tiên nghiệm trở thành đúng.

**Tiên nghiệm quan trọng đến đâu?** Trung bình hậu nghiệm là trung bình có trọng số giữa trung bình tiên nghiệm và tỉ lệ quan sát được:

$$
\frac{a + k}{a + b + n} = \frac{a+b}{a+b+n} \cdot \frac{a}{a+b} + \frac{n}{a+b+n} \cdot \frac{k}{n} .
$$

Vậy tiên nghiệm có tác dụng như $$a + b$$ khách hàng bạn đã gặp từ trước. Với $$\text{Beta}(10, 10)$$, đó là 20 khách. Trọng số của trung bình tiên nghiệm là $$20/(20 + n)$$: hai phần ba sau $$n = 10$$ khách thật, một phần sáu sau 100, và 2% sau 1000. Khi có đủ dữ liệu, những người có tiên nghiệm khác nhau sẽ đi đến đồng ý với nhau (Hình 2). Có một ngoại lệ. Nếu một tiên nghiệm gán cho một số giá trị của $$\theta$$ xác suất đúng bằng 0 thì hậu nghiệm ở đó là 0 nhân với độ hợp lý, và nó vẫn bằng 0 dù bạn thu thập bao nhiêu dữ liệu.

<figure class="nb-fig">
<svg viewBox="0 0 600 240" width="600" role="img" aria-label="Ba ô vẽ hai mật độ Beta theo theta: khi chưa có dữ liệu, một đường phẳng và một hình chuông có tâm 0.5; sau 8 trong 10 lần thành công, đỉnh của chúng ở gần 0.8 và 0.6; sau 80 trong 100, cả hai đều hẹp và gần 0.8">
<line class="ax" x1="20" y1="195" x2="185" y2="195"/>
<line class="cm thin dash" x1="152" y1="195" x2="152" y2="40"/>
<text class="tb" x="20" y="22">chưa có dữ liệu</text>
<text class="ts tc" x="20" y="210">0</text>
<text class="ts tc" x="102" y="210">0.5</text>
<text class="ts tc" x="152" y="210">0.8</text>
<text class="ts tc" x="185" y="210">1</text>
<path class="c1 thick" d="M20.2,180.5 L21.5,180.5 L22.9,180.5 L24.3,180.5 L25.7,180.5 L27.0,180.5 L28.4,180.5 L29.8,180.5 L31.1,180.5 L32.5,180.5 L33.9,180.5 L35.3,180.5 L36.6,180.5 L38.0,180.5 L39.4,180.5 L40.7,180.5 L42.1,180.5 L43.5,180.5 L44.9,180.5 L46.2,180.5 L47.6,180.5 L49.0,180.5 L50.4,180.5 L51.7,180.5 L53.1,180.5 L54.5,180.5 L55.8,180.5 L57.2,180.5 L58.6,180.5 L60.0,180.5 L61.3,180.5 L62.7,180.5 L64.1,180.5 L65.4,180.5 L66.8,180.5 L68.2,180.5 L69.6,180.5 L70.9,180.5 L72.3,180.5 L73.7,180.5 L75.1,180.5 L76.4,180.5 L77.8,180.5 L79.2,180.5 L80.5,180.5 L81.9,180.5 L83.3,180.5 L84.7,180.5 L86.0,180.5 L87.4,180.5 L88.8,180.5 L90.1,180.5 L91.5,180.5 L92.9,180.5 L94.3,180.5 L95.6,180.5 L97.0,180.5 L98.4,180.5 L99.8,180.5 L101.1,180.5 L102.5,180.5 L103.9,180.5 L105.2,180.5 L106.6,180.5 L108.0,180.5 L109.4,180.5 L110.7,180.5 L112.1,180.5 L113.5,180.5 L114.9,180.5 L116.2,180.5 L117.6,180.5 L119.0,180.5 L120.3,180.5 L121.7,180.5 L123.1,180.5 L124.5,180.5 L125.8,180.5 L127.2,180.5 L128.6,180.5 L129.9,180.5 L131.3,180.5 L132.7,180.5 L134.1,180.5 L135.4,180.5 L136.8,180.5 L138.2,180.5 L139.6,180.5 L140.9,180.5 L142.3,180.5 L143.7,180.5 L145.0,180.5 L146.4,180.5 L147.8,180.5 L149.2,180.5 L150.5,180.5 L151.9,180.5 L153.3,180.5 L154.6,180.5 L156.0,180.5 L157.4,180.5 L158.8,180.5 L160.1,180.5 L161.5,180.5 L162.9,180.5 L164.3,180.5 L165.6,180.5 L167.0,180.5 L168.4,180.5 L169.7,180.5 L171.1,180.5 L172.5,180.5 L173.9,180.5 L175.2,180.5 L176.6,180.5 L178.0,180.5 L179.3,180.5 L180.7,180.5 L182.1,180.5 L183.5,180.5 L184.8,180.5"/>
<path class="c2 thick" d="M20.2,195.0 L21.5,195.0 L22.9,195.0 L24.3,195.0 L25.7,195.0 L27.0,195.0 L28.4,195.0 L29.8,195.0 L31.1,195.0 L32.5,195.0 L33.9,195.0 L35.3,195.0 L36.6,195.0 L38.0,195.0 L39.4,195.0 L40.7,195.0 L42.1,194.9 L43.5,194.9 L44.9,194.9 L46.2,194.8 L47.6,194.7 L49.0,194.6 L50.4,194.5 L51.7,194.3 L53.1,194.1 L54.5,193.8 L55.8,193.4 L57.2,193.0 L58.6,192.5 L60.0,191.8 L61.3,191.1 L62.7,190.3 L64.1,189.3 L65.4,188.3 L66.8,187.1 L68.2,185.7 L69.6,184.3 L70.9,182.7 L72.3,181.0 L73.7,179.2 L75.1,177.2 L76.4,175.2 L77.8,173.1 L79.2,170.9 L80.5,168.6 L81.9,166.3 L83.3,164.1 L84.7,161.8 L86.0,159.6 L87.4,157.4 L88.8,155.3 L90.1,153.3 L91.5,151.5 L92.9,149.8 L94.3,148.3 L95.6,147.0 L97.0,145.9 L98.4,145.0 L99.8,144.4 L101.1,144.0 L102.5,143.9 L103.9,144.0 L105.2,144.4 L106.6,145.0 L108.0,145.9 L109.4,147.0 L110.7,148.3 L112.1,149.8 L113.5,151.5 L114.9,153.3 L116.2,155.3 L117.6,157.4 L119.0,159.6 L120.3,161.8 L121.7,164.1 L123.1,166.3 L124.5,168.6 L125.8,170.9 L127.2,173.1 L128.6,175.2 L129.9,177.2 L131.3,179.2 L132.7,181.0 L134.1,182.7 L135.4,184.3 L136.8,185.7 L138.2,187.1 L139.6,188.3 L140.9,189.3 L142.3,190.3 L143.7,191.1 L145.0,191.8 L146.4,192.5 L147.8,193.0 L149.2,193.4 L150.5,193.8 L151.9,194.1 L153.3,194.3 L154.6,194.5 L156.0,194.6 L157.4,194.7 L158.8,194.8 L160.1,194.9 L161.5,194.9 L162.9,194.9 L164.3,195.0 L165.6,195.0 L167.0,195.0 L168.4,195.0 L169.7,195.0 L171.1,195.0 L172.5,195.0 L173.9,195.0 L175.2,195.0 L176.6,195.0 L178.0,195.0 L179.3,195.0 L180.7,195.0 L182.1,195.0 L183.5,195.0 L184.8,195.0"/>
<line class="ax" x1="215" y1="195" x2="380" y2="195"/>
<line class="cm thin dash" x1="347" y1="195" x2="347" y2="40"/>
<text class="tb" x="215" y="22">8 trong 10</text>
<text class="ts tc" x="215" y="210">0</text>
<text class="ts tc" x="298" y="210">0.5</text>
<text class="ts tc" x="347" y="210">0.8</text>
<text class="ts tc" x="380" y="210">1</text>
<path class="c1 thick" d="M215.2,195.0 L216.5,195.0 L217.9,195.0 L219.3,195.0 L220.7,195.0 L222.0,195.0 L223.4,195.0 L224.8,195.0 L226.1,195.0 L227.5,195.0 L228.9,195.0 L230.3,195.0 L231.6,195.0 L233.0,195.0 L234.4,195.0 L235.7,195.0 L237.1,195.0 L238.5,195.0 L239.9,195.0 L241.2,195.0 L242.6,195.0 L244.0,195.0 L245.4,195.0 L246.7,195.0 L248.1,195.0 L249.5,195.0 L250.8,195.0 L252.2,195.0 L253.6,195.0 L255.0,195.0 L256.3,194.9 L257.7,194.9 L259.1,194.9 L260.4,194.9 L261.8,194.8 L263.2,194.8 L264.6,194.8 L265.9,194.7 L267.3,194.7 L268.7,194.6 L270.1,194.5 L271.4,194.4 L272.8,194.3 L274.2,194.2 L275.5,194.1 L276.9,193.9 L278.3,193.7 L279.7,193.5 L281.0,193.3 L282.4,193.1 L283.8,192.8 L285.1,192.5 L286.5,192.1 L287.9,191.8 L289.3,191.3 L290.6,190.9 L292.0,190.4 L293.4,189.9 L294.8,189.3 L296.1,188.7 L297.5,188.0 L298.9,187.3 L300.2,186.5 L301.6,185.7 L303.0,184.8 L304.4,183.8 L305.7,182.8 L307.1,181.8 L308.5,180.7 L309.9,179.5 L311.2,178.3 L312.6,177.1 L314.0,175.7 L315.3,174.4 L316.7,173.0 L318.1,171.5 L319.5,170.1 L320.8,168.6 L322.2,167.0 L323.6,165.5 L324.9,163.9 L326.3,162.4 L327.7,160.9 L329.1,159.3 L330.4,157.8 L331.8,156.4 L333.2,155.0 L334.6,153.6 L335.9,152.4 L337.3,151.2 L338.7,150.2 L340.0,149.2 L341.4,148.4 L342.8,147.7 L344.2,147.3 L345.5,146.9 L346.9,146.8 L348.3,146.9 L349.6,147.2 L351.0,147.8 L352.4,148.6 L353.8,149.6 L355.1,150.9 L356.5,152.4 L357.9,154.2 L359.3,156.3 L360.6,158.6 L362.0,161.1 L363.4,163.8 L364.7,166.8 L366.1,169.8 L367.5,173.0 L368.9,176.3 L370.2,179.6 L371.6,182.8 L373.0,185.8 L374.3,188.6 L375.7,191.1 L377.1,193.1 L378.5,194.4 L379.8,195.0"/>
<path class="c2 thick" d="M215.2,195.0 L216.5,195.0 L217.9,195.0 L219.3,195.0 L220.7,195.0 L222.0,195.0 L223.4,195.0 L224.8,195.0 L226.1,195.0 L227.5,195.0 L228.9,195.0 L230.3,195.0 L231.6,195.0 L233.0,195.0 L234.4,195.0 L235.7,195.0 L237.1,195.0 L238.5,195.0 L239.9,195.0 L241.2,195.0 L242.6,195.0 L244.0,195.0 L245.4,195.0 L246.7,195.0 L248.1,195.0 L249.5,195.0 L250.8,195.0 L252.2,195.0 L253.6,195.0 L255.0,195.0 L256.3,195.0 L257.7,195.0 L259.1,194.9 L260.4,194.9 L261.8,194.9 L263.2,194.8 L264.6,194.8 L265.9,194.7 L267.3,194.6 L268.7,194.4 L270.1,194.2 L271.4,193.9 L272.8,193.6 L274.2,193.2 L275.5,192.7 L276.9,192.0 L278.3,191.3 L279.7,190.4 L281.0,189.3 L282.4,188.1 L283.8,186.7 L285.1,185.1 L286.5,183.3 L287.9,181.2 L289.3,179.0 L290.6,176.5 L292.0,173.8 L293.4,170.9 L294.8,167.9 L296.1,164.7 L297.5,161.4 L298.9,158.0 L300.2,154.6 L301.6,151.2 L303.0,147.8 L304.4,144.7 L305.7,141.7 L307.1,138.9 L308.5,136.5 L309.9,134.5 L311.2,132.8 L312.6,131.6 L314.0,130.9 L315.3,130.7 L316.7,131.0 L318.1,131.9 L319.5,133.2 L320.8,135.1 L322.2,137.4 L323.6,140.1 L324.9,143.1 L326.3,146.5 L327.7,150.1 L329.1,153.8 L330.4,157.6 L331.8,161.4 L333.2,165.2 L334.6,168.9 L335.9,172.3 L337.3,175.6 L338.7,178.6 L340.0,181.4 L341.4,183.8 L342.8,186.0 L344.2,187.9 L345.5,189.4 L346.9,190.8 L348.3,191.8 L349.6,192.7 L351.0,193.3 L352.4,193.8 L353.8,194.2 L355.1,194.5 L356.5,194.7 L357.9,194.8 L359.3,194.9 L360.6,194.9 L362.0,195.0 L363.4,195.0 L364.7,195.0 L366.1,195.0 L367.5,195.0 L368.9,195.0 L370.2,195.0 L371.6,195.0 L373.0,195.0 L374.3,195.0 L375.7,195.0 L377.1,195.0 L378.5,195.0 L379.8,195.0"/>
<line class="ax" x1="410" y1="195" x2="575" y2="195"/>
<line class="cm thin dash" x1="542" y1="195" x2="542" y2="40"/>
<text class="tb" x="410" y="22">80 trong 100</text>
<text class="ts tc" x="410" y="210">0</text>
<text class="ts tc" x="492" y="210">0.5</text>
<text class="ts tc" x="542" y="210">0.8</text>
<text class="ts tc" x="575" y="210">1</text>
<path class="c1 thick" d="M410.2,195.0 L411.5,195.0 L412.9,195.0 L414.3,195.0 L415.7,195.0 L417.0,195.0 L418.4,195.0 L419.8,195.0 L421.1,195.0 L422.5,195.0 L423.9,195.0 L425.3,195.0 L426.6,195.0 L428.0,195.0 L429.4,195.0 L430.7,195.0 L432.1,195.0 L433.5,195.0 L434.9,195.0 L436.2,195.0 L437.6,195.0 L439.0,195.0 L440.4,195.0 L441.7,195.0 L443.1,195.0 L444.5,195.0 L445.8,195.0 L447.2,195.0 L448.6,195.0 L450.0,195.0 L451.3,195.0 L452.7,195.0 L454.1,195.0 L455.4,195.0 L456.8,195.0 L458.2,195.0 L459.6,195.0 L460.9,195.0 L462.3,195.0 L463.7,195.0 L465.1,195.0 L466.4,195.0 L467.8,195.0 L469.2,195.0 L470.5,195.0 L471.9,195.0 L473.3,195.0 L474.7,195.0 L476.0,195.0 L477.4,195.0 L478.8,195.0 L480.1,195.0 L481.5,195.0 L482.9,195.0 L484.3,195.0 L485.6,195.0 L487.0,195.0 L488.4,195.0 L489.8,195.0 L491.1,195.0 L492.5,195.0 L493.9,195.0 L495.2,195.0 L496.6,195.0 L498.0,195.0 L499.4,195.0 L500.7,195.0 L502.1,195.0 L503.5,195.0 L504.9,195.0 L506.2,195.0 L507.6,195.0 L509.0,195.0 L510.3,195.0 L511.7,194.9 L513.1,194.9 L514.5,194.8 L515.8,194.6 L517.2,194.4 L518.6,193.9 L519.9,193.2 L521.3,192.1 L522.7,190.3 L524.1,187.8 L525.4,184.1 L526.8,179.0 L528.2,172.2 L529.6,163.3 L530.9,152.2 L532.3,138.9 L533.7,123.8 L535.0,107.3 L536.4,90.6 L537.8,75.0 L539.2,62.0 L540.5,53.1 L541.9,49.6 L543.3,52.3 L544.6,61.3 L546.0,75.7 L547.4,94.0 L548.8,114.3 L550.1,134.5 L551.5,152.6 L552.9,167.5 L554.3,178.6 L555.6,186.1 L557.0,190.7 L558.4,193.1 L559.7,194.3 L561.1,194.8 L562.5,194.9 L563.9,195.0 L565.2,195.0 L566.6,195.0 L568.0,195.0 L569.3,195.0 L570.7,195.0 L572.1,195.0 L573.5,195.0 L574.8,195.0"/>
<path class="c2 thick" d="M410.2,195.0 L411.5,195.0 L412.9,195.0 L414.3,195.0 L415.7,195.0 L417.0,195.0 L418.4,195.0 L419.8,195.0 L421.1,195.0 L422.5,195.0 L423.9,195.0 L425.3,195.0 L426.6,195.0 L428.0,195.0 L429.4,195.0 L430.7,195.0 L432.1,195.0 L433.5,195.0 L434.9,195.0 L436.2,195.0 L437.6,195.0 L439.0,195.0 L440.4,195.0 L441.7,195.0 L443.1,195.0 L444.5,195.0 L445.8,195.0 L447.2,195.0 L448.6,195.0 L450.0,195.0 L451.3,195.0 L452.7,195.0 L454.1,195.0 L455.4,195.0 L456.8,195.0 L458.2,195.0 L459.6,195.0 L460.9,195.0 L462.3,195.0 L463.7,195.0 L465.1,195.0 L466.4,195.0 L467.8,195.0 L469.2,195.0 L470.5,195.0 L471.9,195.0 L473.3,195.0 L474.7,195.0 L476.0,195.0 L477.4,195.0 L478.8,195.0 L480.1,195.0 L481.5,195.0 L482.9,195.0 L484.3,195.0 L485.6,195.0 L487.0,195.0 L488.4,195.0 L489.8,195.0 L491.1,195.0 L492.5,195.0 L493.9,195.0 L495.2,195.0 L496.6,195.0 L498.0,195.0 L499.4,195.0 L500.7,195.0 L502.1,195.0 L503.5,195.0 L504.9,195.0 L506.2,194.9 L507.6,194.9 L509.0,194.7 L510.3,194.5 L511.7,194.1 L513.1,193.4 L514.5,192.2 L515.8,190.4 L517.2,187.7 L518.6,183.7 L519.9,178.1 L521.3,170.5 L522.7,160.6 L524.1,148.2 L525.4,133.6 L526.8,117.1 L528.2,99.7 L529.6,82.6 L530.9,67.4 L532.3,55.8 L533.7,49.3 L535.0,48.9 L536.4,54.9 L537.8,66.8 L539.2,83.4 L540.5,102.9 L541.9,123.1 L543.3,142.1 L544.6,158.5 L546.0,171.4 L547.4,180.9 L548.8,187.2 L550.1,191.1 L551.5,193.2 L552.9,194.3 L554.3,194.7 L555.6,194.9 L557.0,195.0 L558.4,195.0 L559.7,195.0 L561.1,195.0 L562.5,195.0 L563.9,195.0 L565.2,195.0 L566.6,195.0 L568.0,195.0 L569.3,195.0 L570.7,195.0 L572.1,195.0 L573.5,195.0 L574.8,195.0"/>
<text class="f1" font-size="12" x="190" y="234" text-anchor="middle">tiên nghiệm Beta(1, 1)</text>
<text class="f2" font-size="12" x="400" y="234" text-anchor="middle">tiên nghiệm Beta(10, 10)</text>
</svg>
<figcaption>Hình 2. Hai người có tiên nghiệm khác nhau cùng xem một dữ liệu, 80% khách hài lòng (đường đứt nét). Trung bình hậu nghiệm là 0.75 và 0.60 sau 10 khách, rồi 81/102 ≈ 0.79 và 90/120 = 0.75 sau 100 khách: hai hậu nghiệm hẹp dần và tiến lại gần nhau (tính toán; mọi ô dùng cùng thang dọc).</figcaption>
</figure>

<details class="nb-more" markdown="1">
<summary markdown="span">Thử nghĩ: sau 10 khách đều hài lòng trên 10, bạn dự đoán gì cho khách tiếp theo?</summary>

Nếu biết $$\theta$$, bạn sẽ dự đoán "hài lòng" với xác suất $$\theta$$. Bạn chỉ biết mật độ hậu nghiệm của nó, nên hãy lấy trung bình của $$\theta$$ theo mật độ đó. Kết quả là trung bình hậu nghiệm:

$$
P(\text{next} = 1 \mid \mathcal{D}) = \int_0^1 \theta\, p(\theta \mid \mathcal{D})\, d\theta = \frac{a + k}{a + b + n} .
$$

Sau 10 khách hài lòng trong 10 khách, tỉ lệ thô nói rằng khách tiếp theo chắc chắn hài lòng. Với tiên nghiệm phẳng, $$a = b = 1$$, dự đoán là $$(1 + 10)/(1 + 1 + 10) = 11/12 \approx 0.92$$. Nó vẫn dưới 1, vì 10 khách không thể loại trừ khả năng có người không hài lòng. Cũng công thức đó xếp một cửa hàng có 90 trong 100 khách hài lòng ($$91/102 \approx 0.89$$) trên một cửa hàng có 5 trong 5 ($$6/7 \approx 0.86$$).

</details>

## Quy tắc Bayes trong học máy {#bayes-rule-in-machine-learning}

- [[Maximum Likelihood and MAP Estimation]]: MAP ("maximum a posteriori") chọn các tham số có hậu nghiệm $$p(\theta \mid \mathcal{D}) \propto p(\mathcal{D} \mid \theta)\,p(\theta)$$ lớn nhất. Ước lượng hợp lý cực đại là trường hợp đặc biệt với tiên nghiệm phẳng. Một tiên nghiệm hình chuông (Gauss) quanh 0 nói rằng trọng số nhỏ dễ xảy ra hơn, và nó dẫn tới khoản phạt cho trọng số lớn, gọi là [[Regularization|chính quy hóa]] L2.
- [[Gaussian Mixture Models and EM]]: phương pháp này chia các điểm thành cụm. Một bước của nó, bước E, dùng quy tắc Bayes để tính xác suất mỗi điểm đến từ mỗi cụm.
- [[Logistic Regression]] tính xác suất $$P(y = 1 \mid \mathbf{x})$$ để một đầu vào $$\mathbf{x}$$ thuộc lớp 1. Quy tắc Bayes cũng cho ra đúng công thức đó nếu đầu vào của mỗi lớp theo một phân phối Gauss và hai phân phối Gauss này có cùng ma trận hiệp phương sai.
- [[Autoencoders and VAEs]]: VAE giải thích mỗi đầu vào $$\mathbf{x}$$, chẳng hạn một bức ảnh, bằng một vector ẩn ngắn $$\mathbf{z}$$. Hậu nghiệm $$p(\mathbf{z} \mid \mathbf{x})$$ không tính được chính xác, nên một mạng nơ-ron, gọi là encoder, xấp xỉ nó.

Trong hầu hết các mô hình này, số hạng bằng chứng là phần khó. $$p(\mathcal{D}) = \int p(\mathcal{D} \mid \theta)\,p(\theta)\,d\theta$$ cộng trên mọi giá trị có thể của tham số, và hiếm khi có công thức cho kết quả. Có ba cách thường dùng để tránh nó. MAP chỉ cần hậu nghiệm lớn nhất, không cần bằng chứng. Các phương pháp lấy mẫu rút các giá trị ngẫu nhiên từ hậu nghiệm. Các phương pháp biến phân (variational) thay hậu nghiệm bằng một phân phối đơn giản hơn nằm gần nó.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">20% email là thư rác (spam). Từ "prize" xuất hiện trong 40% thư rác và 2% email còn lại. $$P(\text{spam} \mid \text{prize})$$ bằng bao nhiêu?</summary>

$$P(\text{prize}) = 0.4 \cdot 0.2 + 0.02 \cdot 0.8 = 0.08 + 0.016 = 0.096$$, nên $$P(\text{spam} \mid \text{prize}) = 0.08 / 0.096 \approx 0.83$$. Đếm theo số lượng: trong 1000 email, 200 là thư rác và 800 thì không. Từ này có trong $$0.4 \cdot 200 = 80$$ thư rác và $$0.02 \cdot 800 = 16$$ email còn lại, và $$80/96 = 5/6$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Email trong câu hỏi trước còn chứa một từ thứ hai, có khả năng xuất hiện trong thư rác cao gấp 3 lần so với email khác. Khi đã biết một email có phải thư rác hay không, hai từ này độc lập với nhau. Hãy cập nhật bằng dạng tỉ lệ cược.</summary>

Tỉ lệ cược tiên nghiệm là $$20 : 80 = 1 : 4$$. Từ "prize" có tỉ số hợp lý $$0.4/0.02 = 20$$, cho $$20 : 4 = 5 : 1$$ (xác suất 5/6, như trên). Từ thứ hai nhân thêm 3: $$15 : 1$$, tức $$P = 15/16 \approx 0.94$$. Tính theo log của tỉ lệ cược, mỗi bằng chứng cộng thêm log tỉ số hợp lý của riêng nó (xem [Dạng tỉ lệ cược của định lý Bayes](#the-odds-form-of-bayes-theorem)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một bộ phát hiện gian lận bắt được 95% giao dịch gian lận và báo động nhầm 2% giao dịch trung thực. Gian lận chiếm 0.1% tổng số giao dịch. Một giao dịch bị báo động: khả năng nó là gian lận có phải 95% không?</summary>

Không, đó chính là lỗi bỏ qua tỉ lệ nền. $$P(\text{fraud} \mid \text{flag}) = \frac{0.95 \cdot 0.001}{0.95 \cdot 0.001 + 0.02 \cdot 0.999} = \frac{0.00095}{0.02093} \approx 4.5\%$$. Giao dịch trung thực nhiều đến mức số báo động nhầm của chúng gấp khoảng 21 lần số gian lận bắt được ($$0.01998/0.00095 \approx 21$$). Recall là 95% (tỉ lệ gian lận bắt được), nhưng precision chỉ 4.5% (tỉ lệ báo động đúng).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao bạn có thể so sánh hai giả thuyết, hay tìm ước lượng MAP, mà không cần tính bằng chứng $$P(B)$$?</summary>

$$P(B)$$ là cùng một con số cho mọi giả thuyết: nó chỉ co giãn hậu nghiệm để tổng bằng 1. Nó triệt tiêu trong tỉ số của hai hậu nghiệm (dạng tỉ lệ cược), và không làm thay đổi vị trí hậu nghiệm lớn nhất. Điều này tiết kiệm rất nhiều công sức, vì với các mô hình có tham số, bằng chứng là một tích phân hiếm khi có công thức.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một bộ phân loại logistic regression được huấn luyện trên dữ liệu cân bằng (50% dương tính) và được triển khai ở nơi chỉ 10% trường hợp là dương tính. Làm sao chỉnh đầu ra của nó mà không cần huấn luyện lại?</summary>

Điểm số của logistic regression (gọi là logit) là log-odds hậu nghiệm: log-odds tiên nghiệm cộng với bằng chứng từ các đặc trưng. Khi huấn luyện, tỉ lệ cược tiên nghiệm là $$50 : 50 = 1 : 1$$, có log bằng 0. Khi sử dụng, nó là $$10 : 90 = 1 : 9$$, có log bằng $$\ln(1/9) \approx -2.20$$. Vậy hãy cộng $$-2.20$$ vào mọi điểm số, tức là thay đổi hằng số $$b$$. Cách này đúng miễn là bản thân các ca dương tính và âm tính vẫn giống như lúc huấn luyện, chỉ có tỉ lệ giữa chúng thay đổi. Hình 1b cho thấy một phép dịch như vậy trên dữ liệu chim cánh cụt.

</details>

## Tìm hiểu thêm {#learn-more}

- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): phần về xác suất có điều kiện và định lý Bayes, kèm các ví dụ giải chi tiết.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 6, mục về quy tắc tổng, quy tắc nhân và định lý Bayes.
- [Deep Learning book](https://www.deeplearningbook.org/): chương 3, mục 3.11 (Bayes' Rule).
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): quyển 1, chương 2 (Probability: univariate models), mục về quy tắc Bayes.
- [CS109 course reader, Beta Distribution](https://chrispiech.github.io/probabilityForComputerScientists/en/part4/beta/) và [ghi chú Stanford CS228 về học Bayes](https://ermongroup.github.io/cs228-notes/learning/bayesian/): mô hình Beta-Bernoulli từng bước, rồi đến Dirichlet và các hạn chế của tiên nghiệm liên hợp.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Hình 1: toàn bộ số đo.** Quy tắc Bayes trên 146 con chim cánh cụt Adelie (73 cái, 73 đực): con này có phải con đực không? (a) Độ hợp lý p(x ∣ đực) và p(x ∣ cái) của cân nặng x, mỗi đường được khớp bằng một phân phối Gauss. Với một con nặng 3.9 kg, giả thuyết "đực" có độ hợp lý cao gấp 5.0 lần.

(b) Hậu nghiệm P(đực ∣ x). Với tiên nghiệm 0.5 của mẫu (đường liền), nó khớp với tỉ lệ con đực quan sát được trong từng khoảng cân nặng (các chấm, khoảng tin cậy 95%). Cũng con chim 3.9 kg đó là con đực với xác suất 0.83, nhưng chỉ 0.36 trong một đàn có 10% là con đực, và 0.98 trong một đàn có 90% là con đực: độ hợp lý giữ nguyên, tiên nghiệm dịch chuyển đường cong.

(c) Hai số đo trong dạng tỉ lệ cược. Log tỉ số hợp lý từ độ dày mỏ của mỗi con được cộng vào log tỉ số hợp lý từ cân nặng; đường thẳng là nơi tổng này, tức log-odds hậu nghiệm với tiên nghiệm 0.5, bằng 0. Chỉ dùng cân nặng thì phân loại đúng 84%, thêm độ dày mỏ thì đúng 89%. Cộng hai số đo lại nghĩa là coi chúng độc lập khi đã biết giới tính, đúng như giả định của naive Bayes. Ở đây điều đó chỉ gần đúng. Hệ số tương quan giữa chúng (hiệp phương sai được co giãn về khoảng từ −1 đến 1, trong đó 0 nghĩa là không có quan hệ tuyến tính) là 0.16 trong nhóm con đực và 0.40 trong nhóm con cái, nên phép cộng đếm hai lần một phần bằng chứng. Nếu mô hình hóa cả sự tương quan này, các log tỉ số nhỏ đi trung bình khoảng một phần năm, nhưng tỉ lệ phân loại đúng vẫn là 89%.

</div>
