---
title: Experiments and Statistics
subtitle: "Thí nghiệm và thống kê"
updated: 2027-01-01
order: 3
tags: [experiments, statistics]
aliases: [Statistical Significance, Ablations, Random Seeds]
---

> **Vì sao quan trọng?** Huấn luyện cùng một mô hình hai lần với hai random seed khác nhau, accuracy trên tập test sẽ thay đổi, và mức thay đổi thường còn lớn hơn mức cải thiện mà một bài báo tuyên bố. Thiếu một chút thống kê, bạn không thể phân biệt một cải thiện thật với một seed may mắn, một tập test may mắn, hay một lựa chọn may mắn trong số rất nhiều lần thử. Bài này trình bày vài công cụ giải quyết được phần lớn các câu hỏi đó: sai số chuẩn qua nhiều seed, so sánh ghép cặp, bootstrap, hiệu chỉnh khi so sánh nhiều lần, và cách thiết kế cũng như báo cáo ablation.

**Cần biết trước:** [[Expectation and Variance]] · [[Gaussian Distribution]] · [[Train, Validation and Test Sets]] · [[Evaluation Metrics]] · [[Hyperparameter Tuning]]<br>**Đọc tiếp:** [[Data Quality]] · [[Distribution Shift]] · [[Calibration and Uncertainty]] · [[Git on the Command Line]] · [[Users, Permissions and Scripts]] · [[Reading Papers]] · [[Experiment Tracking and Reproducibility]]
{: .nb-path}

## Một lần chạy là một mẫu {#one-run-is-one-sample}

Một lần huấn luyện là một thí nghiệm ngẫu nhiên. Random seed điều khiển việc khởi tạo trọng số, thứ tự các mini-batch, các phép augmentation, các mặt nạ dropout; và một số kernel GPU (phép cộng atomic trong các phép rút gọn) không tất định ngay cả khi đã cố định seed. Thay đổi bất kỳ thứ nào trong số này, bạn sẽ có một mô hình khác với điểm kiểm tra khác.

Giả sử phương pháp A đạt 85.1% và phương pháp B đạt 85.6%, mỗi phương pháp chạy một seed. Nếu độ lệch chuẩn giữa các seed của mỗi phương pháp là 0.4 điểm, khoảng cách 0.5 điểm này gần như chẳng nói lên điều gì: chỉ riêng hai lần chạy của A cũng thường chênh nhau chừng ấy. Điểm của một lần chạy chỉ là một lần rút từ một phân phối. Thứ bạn muốn so sánh là các phân phối, hoặc ít nhất là trung bình của chúng, và để làm vậy bạn cần nhiều lần rút cùng một thước đo độ phân tán của chúng.

Có hai nguồn nhiễu, và nên tách bạch chúng:

- **Nhiễu huấn luyện** (phương sai theo seed): điểm số thay đổi bao nhiêu khi bạn huấn luyện lại trên cùng dữ liệu. Nó trả lời câu hỏi "*quy trình* huấn luyện này có tốt hơn không?"
- **Nhiễu tập test** (phương sai lấy mẫu): tập test là một mẫu hữu hạn rút từ tổng thể các đầu vào trong tương lai. Ngay cả với một mô hình cố định, accuracy trên 1,000 ca kiểm tra cũng có sai số chuẩn $$\sqrt{p(1 - p)/n}$$, khoảng 1.1 điểm khi $$p = 0.85$$ ([[Train, Validation and Test Sets]] có tính toán chi tiết). Nó trả lời câu hỏi "*mô hình* này có tốt hơn trên tổng thể không?"

Cả hai đều có thật, và các so sánh được công bố thường bỏ qua cả hai.

## Sai số chuẩn của trung bình qua các seed {#the-standard-error-of-a-mean-over-seeds}

Chạy phương pháp với $$n$$ seed và thu được các điểm $$x_1, \dots, x_n$$. Hãy coi chúng là các lần rút độc lập có trung bình $$\mu$$ và phương sai $$\sigma^2$$. Ước lượng tự nhiên của $$\mu$$ là trung bình mẫu $$\bar x = \frac{1}{n} \sum_i x_i$$. Ước lượng này chính xác đến đâu? Theo các quy tắc về [[Expectation and Variance|phương sai]], với các lần rút độc lập

$$
\operatorname{Var}(\bar x) = \operatorname{Var}\Big(\frac{1}{n}\sum_{i=1}^n x_i\Big)
$$

$$
= \frac{1}{n^2} \sum_{i=1}^n \operatorname{Var}(x_i)
$$

$$
= \frac{1}{n^2} \cdot n \sigma^2 = \frac{\sigma^2}{n}.
$$

Vậy **sai số chuẩn** (standard error) của trung bình là $$\sigma / \sqrt{n}$$: tăng số seed lên bốn lần thì sai số chuẩn giảm một nửa. Ta không biết $$\sigma$$, nên ước lượng nó bằng độ lệch chuẩn mẫu

$$
s = \sqrt{\frac{1}{n - 1} \sum_{i=1}^n (x_i - \bar x)^2 }.
$$

Mẫu số là $$n - 1$$ chứ không phải $$n$$, vì các độ lệch được đo so với $$\bar x$$, một giá trị được khớp từ chính dữ liệu đó nên nằm gần dữ liệu hơn so với $$\mu$$; chia cho $$n - 1$$ làm cho $$s^2$$ không chệch.

### Khoảng tin cậy khi có ít seed {#confidence-intervals-with-few-seeds}

**Khoảng tin cậy 95%** là một khoảng quanh $$\bar x$$, được dựng sao cho trong 95% số lần lặp lại thí nghiệm, nó chứa trung bình thật $$\mu$$. Với điểm số có phân phối Gauss và $$\sigma$$ đã biết, đó là $$\bar x$$ cộng trừ 1.96 sai số chuẩn, thường làm tròn thành "± 2 sai số chuẩn".

Khi có ít seed, quy tắc này quá lạc quan, vì ta không biết $$\sigma$$ mà phải dùng ước lượng $$s$$ thay thế. Ba seed có thể tình cờ rơi gần nhau. Khi đó $$s$$ quá nhỏ, và khoảng tin cậy cũng vậy. Để vẫn đúng 95% số lần, khoảng này phải rộng hơn, và càng ít seed thì càng phải rộng:

| số seed $$n$$ | số sai số chuẩn ở mỗi bên |
|---|---|
| 3 | 4.303 |
| 5 | 2.776 |
| 10 | 2.262 |
| rất nhiều | 1.96 |

Chỉ với 3 seed, khoảng tin cậy rộng hơn gấp đôi so với quy tắc "± 2 sai số chuẩn".

Các con số này đến từ **phân phối Student $$t$$**, là phân phối của $$(\bar x - \mu) / (s / \sqrt{n})$$ khi các điểm số có phân phối xấp xỉ Gauss. Nó trông giống [[Gaussian Distribution|phân phối chuẩn]] nhưng có đuôi dày hơn. Hình dạng của nó phụ thuộc vào $$n - 1$$, gọi là số **bậc tự do**: có bao nhiêu độ lệch độc lập được dùng để tính $$s$$. Gọi $$t_{n-1,\,0.975}$$ là con số trong bảng (phía trên nó còn 2.5%, và do đối xứng, phía dưới số đối của nó cũng còn 2.5%), khoảng tin cậy là

$$
\bar x \pm t_{n-1,\,0.975} \cdot \frac{s}{\sqrt{n}} .
$$

**Tính tay với năm seed.** Phương pháp A cho các accuracy 84.9, 85.4, 85.0, 85.8, 85.3.

1. Trung bình: $$\bar x = 426.4 / 5 = 85.28$$.
2. Các độ lệch: $$-0.38, 0.12, -0.28, 0.52, 0.02$$; tổng bình phương là $$0.508$$.
3. Độ lệch chuẩn: $$s = \sqrt{0.508 / 4} = 0.356$$.
4. Sai số chuẩn: $$0.356 / \sqrt 5 = 0.159$$.
5. Khoảng 95%: $$85.28 \pm 2.776 \times 0.159 = 85.28 \pm 0.44$$, tức $$[84.84, 85.72]$$.

Hãy để ý sự khác nhau giữa các con số. Độ lệch chuẩn, 0.36, mô tả *một lần chạy* dao động bao nhiêu: nó cho người đọc biết điều gì sẽ xảy ra khi họ chạy lại code của bạn. Sai số chuẩn, 0.16, mô tả *giá trị trung bình* được biết chính xác đến đâu. Một bảng ghi "85.28 ± 0.36" phải nói rõ dấu ± là đại lượng nào, và tính trên bao nhiêu seed.

## So sánh ghép cặp hai phương pháp {#paired-comparisons-of-two-methods}

Phương pháp B, chạy với cùng năm seed, cho 85.4, 85.7, 85.6, 86.2, 85.5: trung bình 85.68, độ lệch chuẩn 0.31. B có tốt hơn không?

**So sánh không ghép cặp.** Coi hai tập là hai mẫu độc lập. Hiệu của hai trung bình là 0.40, và sai số chuẩn của nó là

$$
\sqrt{\frac{s_A^2}{n} + \frac{s_B^2}{n}} = \sqrt{\frac{0.127}{5} + \frac{0.097}{5}} = 0.212 .
$$

Vậy khoảng cách này rộng bằng $$t = 0.40 / 0.212 = 1.89$$ sai số chuẩn. Như thế có nhiều không? **p-value** trả lời câu hỏi này: nó là xác suất thấy một khoảng cách ít nhất lớn bằng thế này, theo bất kỳ chiều nào, nếu thực ra hai phương pháp tốt ngang nhau ([nói thêm về p-value](#p-values-power-and-how-many-seeds)). Ở đây nó khoảng 0.10 (kiểm định $$t$$ của Welch, khoảng 7.9 bậc tự do), tức chỉ riêng may rủi cũng tạo ra khoảng cách như vậy trong khoảng một phần mười số thí nghiệm. Chưa thuyết phục: hai đám điểm chồng lên nhau (Hình 1, bên trái).

**So sánh ghép cặp.** Nhưng các lần chạy không độc lập: seed $$i$$ của A và seed $$i$$ của B có chung cách khởi tạo và thứ tự dữ liệu, và trong Hình 1, những seed tốt cho A cũng tốt cho B. Hãy xét hiệu theo từng seed $$d_i = x_i^B - x_i^A$$: 0.5, 0.3, 0.6, 0.4, 0.2. Trung bình của chúng là 0.40, độ lệch chuẩn $$s_d = 0.158$$, nên

$$
t = \frac{\bar d}{s_d / \sqrt n} = \frac{0.40}{0.158 / \sqrt 5} = \frac{0.40}{0.0707} = 5.66,
$$

với 4 bậc tự do: p ≈ 0.005, và khoảng tin cậy 95% cho mức cải thiện là $$0.40 \pm 2.776 \times 0.0707 = [0.20, 0.60]$$. B thắng ở mọi seed.

<figure class="nb-fig">
<svg viewBox="0 0 560 250" width="560" role="img" aria-label="Năm seed của phương pháp A và phương pháp B: hai đám điểm chồng lên nhau, nhưng khi ghép cặp thì seed nào cũng cải thiện">
<line class="grid" x1="60" y1="182.2" x2="290" y2="182.2"/>
<text class="ts" x="54" y="186.2" text-anchor="end">84.8</text>
<line class="grid" x1="60" y1="146.7" x2="290" y2="146.7"/>
<text class="ts" x="54" y="150.7" text-anchor="end">85.2</text>
<line class="grid" x1="60" y1="111.1" x2="290" y2="111.1"/>
<text class="ts" x="54" y="115.1" text-anchor="end">85.6</text>
<line class="grid" x1="60" y1="75.6" x2="290" y2="75.6"/>
<text class="ts" x="54" y="79.6" text-anchor="end">86.0</text>
<line class="grid" x1="60" y1="40.0" x2="290" y2="40.0"/>
<text class="ts" x="54" y="44.0" text-anchor="end">86.4</text>
<line class="ax" x1="60" y1="206" x2="60" y2="34"/>
<text class="tb tc" x="175" y="22">accuracy theo seed (%)</text>
<line class="cm" x1="120" y1="173.3" x2="240" y2="128.9"/>
<circle class="f1" cx="120" cy="173.3" r="5"/>
<circle class="f2" cx="240" cy="128.9" r="5"/>
<text class="ts" x="110" y="177.3" text-anchor="end">s1</text>
<line class="cm" x1="120" y1="128.9" x2="240" y2="102.2"/>
<circle class="f1" cx="120" cy="128.9" r="5"/>
<circle class="f2" cx="240" cy="102.2" r="5"/>
<text class="ts" x="110" y="132.9" text-anchor="end">s2</text>
<line class="cm" x1="120" y1="164.4" x2="240" y2="111.1"/>
<circle class="f1" cx="120" cy="164.4" r="5"/>
<circle class="f2" cx="240" cy="111.1" r="5"/>
<text class="ts" x="110" y="168.4" text-anchor="end">s3</text>
<line class="cm" x1="120" y1="93.3" x2="240" y2="57.8"/>
<circle class="f1" cx="120" cy="93.3" r="5"/>
<circle class="f2" cx="240" cy="57.8" r="5"/>
<text class="ts" x="110" y="97.3" text-anchor="end">s4</text>
<line class="cm" x1="120" y1="137.8" x2="240" y2="120.0"/>
<circle class="f1" cx="120" cy="137.8" r="5"/>
<circle class="f2" cx="240" cy="120.0" r="5"/>
<text class="ts" x="110" y="141.8" text-anchor="end">s5</text>
<text class="t tc" x="120" y="222">phương pháp A</text><text class="ts tc" x="120" y="238">85.28 ± 0.36</text>
<text class="t tc" x="240" y="222">phương pháp B</text><text class="ts tc" x="240" y="238">85.68 ± 0.31</text>
<line class="grid" x1="370" y1="200.0" x2="530" y2="200.0"/>
<text class="ts" x="364" y="204.0" text-anchor="end">-0.2</text>
<line class="ax" x1="370" y1="168.0" x2="530" y2="168.0"/>
<text class="ts" x="364" y="172.0" text-anchor="end">0</text>
<line class="grid" x1="370" y1="136.0" x2="530" y2="136.0"/>
<text class="ts" x="364" y="140.0" text-anchor="end">+0.2</text>
<line class="grid" x1="370" y1="104.0" x2="530" y2="104.0"/>
<text class="ts" x="364" y="108.0" text-anchor="end">+0.4</text>
<line class="grid" x1="370" y1="72.0" x2="530" y2="72.0"/>
<text class="ts" x="364" y="76.0" text-anchor="end">+0.6</text>
<line class="grid" x1="370" y1="40.0" x2="530" y2="40.0"/>
<text class="ts" x="364" y="44.0" text-anchor="end">+0.8</text>
<text class="tb tc" x="450" y="22">hiệu ghép cặp B − A</text>
<circle class="f3" cx="400" cy="88.0" r="5"/>
<circle class="f3" cx="425" cy="120.0" r="5"/>
<circle class="f3" cx="450" cy="72.0" r="5"/>
<circle class="f3" cx="475" cy="104.0" r="5"/>
<circle class="f3" cx="500" cy="136.0" r="5"/>
<rect class="f3" x="378" y="72.6" width="144" height="62.7" fill-opacity="0.15"/>
<line class="c3 dash" x1="378" y1="104.0" x2="522" y2="104.0"/>
<text class="ts tc" x="450" y="222">TB 0.40, CI 95% [0.20, 0.60]</text>
<text class="ts tc" x="450" y="238">seed s1 … s5, trái sang phải</text>
</svg>
<figcaption>Hình 1. Cùng mười lần chạy được phân tích theo hai cách. Trái: năm seed của A (xanh dương) và của B (cam), bên dưới là trung bình ± độ lệch chuẩn. Hai tập điểm chồng lên nhau, và kiểm định không ghép cặp cho p ≈ 0.10. Các đoạn thẳng nối những lần chạy có chung seed: đoạn nào cũng đi lên. Phải: hiệu theo từng seed B − A, cùng trung bình (nét đứt) và khoảng tin cậy 95% (vùng tô) của chúng. Ghép cặp loại bỏ phần dao động giữa các seed mà cả hai phương pháp cùng chịu, và mức cải thiện trở nên rõ ràng (p ≈ 0.005).</figcaption>
</figure>

### Vì sao ghép cặp có ích {#why-pairing-helps}

Phương sai của một hiệu là

$$
\operatorname{Var}(x^B - x^A) = \operatorname{Var}(x^A) + \operatorname{Var}(x^B) - 2\operatorname{Cov}(x^A, x^B).
$$

Khi seed ảnh hưởng đến hai phương pháp theo cùng một cách, hiệp phương sai dương và bị trừ đi. Ở đây hệ số tương quan giữa A và B qua các seed là 0.90: $$0.127 + 0.097 - 2 \times 0.90 \times 0.356 \times 0.311 = 0.025 = 0.158^2$$. Kiểm định không ghép cặp bỏ qua hiệp phương sai, nên phóng đại nhiễu lên khoảng $$\sqrt{0.224 / 0.025} \approx 3$$ lần.

Ghép cặp chỉ có lợi khi các cặp cùng chia sẻ một thứ thực sự tác động lên cả hai điểm số: cùng cách chia dữ liệu, cùng các mẫu kiểm tra, cùng thứ tự batch và, khi kiến trúc cho phép, cùng trọng số khởi tạo. Dùng chung một con số seed không bảo đảm được điều nào trong số đó.

Hai mạng dùng trong Hình 2 (bên dưới) là một ví dụ. Chúng có độ rộng khác nhau, nên cùng một seed cho chúng trọng số khởi tạo khác nhau. Thứ tự batch cũng khác nhau, vì scikit-learn lấy cả trọng số lẫn phép xáo trộn từ cùng một bộ sinh số ngẫu nhiên. Qua 200 seed dùng chung, tương quan giữa accuracy của hai mạng là $$-0.08$$, với khoảng tin cậy 95% là $$[-0.21, 0.06]$$: không có dấu hiệu nào cho thấy một seed tốt cho mạng này cũng tốt cho mạng kia.

Ghép cặp những lần chạy như vậy vẫn hợp lệ, nhưng nó không loại bớt chút nhiễu nào. Nó còn có cái giá của nó, vì năm hiệu số chỉ còn 4 bậc tự do, ít hơn kiểm định không ghép cặp, nên kiểm định phải thận trọng hơn. Với 5 seed rút từ những lần chạy này, kiểm định ghép cặp nhận ra mạng tốt hơn ở một nửa số lần, còn kiểm định không ghép cặp thì ở gần hai phần ba số lần. Hãy ước lượng tương quan từ những lần chạy trước đó rồi mới trông cậy vào nó.

### Kiểm định McNemar {#mcnemars-test}

Ý tưởng tương tự cũng áp dụng được trên tập test, cho hai mô hình cố định. Cả hai mô hình được chấm trên cùng 1,000 ca. Những ca mà cả hai cùng đúng hoặc cùng sai không nói lên mô hình nào tốt hơn. Chỉ những ca **bất đồng** (discordant) mới có ý nghĩa: giả sử A đúng còn B sai ở $$n_{10} = 22$$ ca, B đúng còn A sai ở $$n_{01} = 40$$ ca. Accuracy của B cao hơn $$(40 - 22)/1000 = 1.8$$ điểm.

Nếu hai mô hình tốt ngang nhau, mỗi ca bất đồng sẽ nghiêng về bên nào cũng với khả năng như nhau, nên $$n_{01}$$ sẽ tuân theo phân phối Binomial($$62$$, 0.5), với trung bình 31 và độ lệch chuẩn $$\sqrt{62 \times 0.25} = 3.94$$. Giá trị quan sát được, 40, cách trung bình

$$
z = \frac{n_{01} - n_{10}}{\sqrt{n_{01} + n_{10}}} = \frac{18}{\sqrt{62}} = 2.29
$$

độ lệch chuẩn (cũng chính là $$(40 - 31)/3.94$$), ứng với p hai phía khoảng 0.02 (kiểm định nhị thức chính xác cho 0.03). Một phép so sánh không ghép cặp giữa hai accuracy quanh 0.85, mỗi cái trên 1,000 ca, có sai số chuẩn của hiệu là $$\sqrt{2 \times 0.85 \times 0.15 / 1000} = 0.016$$, nên $$z = 0.018/0.016 = 1.13$$ và p = 0.26. Cùng một dữ liệu, kết luận rất khác nhau, vì kiểm định không ghép cặp coi như hai mô hình được chấm trên những ca khác nhau.

## Bootstrap {#the-bootstrap}

Accuracy có công thức sai số chuẩn đơn giản. AUC, F1, [[Evaluation Metrics|sai số hiệu chuẩn kỳ vọng]] (expected calibration error) hay thời gian sống còn trung vị thì không có. **Bootstrap** tìm thanh sai số cho bất kỳ thước đo nào trong số đó bằng mô phỏng. Ý tưởng như sau: ta muốn biết thước đo sẽ dao động thế nào qua nhiều tập test rút từ tổng thể; ta chỉ có một tập test; vậy ta dùng nó thay cho tổng thể và rút các tập test mới từ chính nó.

1. Từ $$n$$ ca kiểm tra, rút $$n$$ ca **có hoàn lại** (có ca xuất hiện hai lần, có ca không xuất hiện lần nào).
2. Tính thước đo trên mẫu rút lại này.
3. Lặp lại $$B$$ lần ($$B$$ = 1,000 đến 10,000).
4. Phân vị thứ 2.5 và 97.5 của $$B$$ giá trị tạo thành một **khoảng phân vị** (percentile interval) 95%.

Mỗi ca bị bỏ ra khỏi một mẫu rút lại với xác suất $$(1 - 1/n)^n \to e^{-1} \approx 0.368$$, nên mỗi mẫu rút lại chứa khoảng 63% số ca phân biệt, trong đó có những ca lặp lại nhiều lần. Độ phân tán của thước đo trên các mẫu rút lại xấp xỉ độ phân tán giữa các tập test thật. Cách này hoạt động tốt với những thước đo là trung bình trơn; nó kém tin cậy hơn với tập test rất nhỏ, hoặc với những thước đo bị chi phối bởi một nhúm ca (phần đuôi cực trị, một lớp hiếm chỉ có 5 mẫu dương).

Để so sánh hai mô hình, hãy dùng **bootstrap ghép cặp** (paired bootstrap): rút các chỉ số mẫu một lần, chấm *cả hai* mô hình trên cùng mẫu rút lại đó, rồi lấy phân vị của hiệu. Cách này giữ được tính ghép cặp, thứ đã làm cho kiểm định McNemar mạnh.

### Lấy mẫu lại theo nhóm {#resampling-groups}

Bootstrap giả định rằng các đơn vị được rút lại là độc lập. Nhưng thường thì không phải vậy: 50 bức ảnh do một người dùng tải lên có chung máy ảnh, ánh sáng và chủ đề yêu thích của người đó; 50 câu nói của một người nói có chung giọng và micro; 50 mảnh ảnh cắt từ ảnh chụp của một bệnh nhân có chung bệnh nhân đó. Hãy gọi nguồn chung đó là một **nhóm**.

Các mẫu trong cùng một nhóm lặp lại một phần thông tin của nhau. Trong trường hợp cực đoan, khi 50 bức ảnh của một người dùng giống hệt nhau, chúng chỉ đáng giá một bức ảnh chứ không phải 50. Ảnh thật nằm ở khoảng giữa, và hệ số tương quan $$\rho$$ giữa hai mẫu cùng nhóm cho biết nằm ở đâu: 0 là độc lập, 1 là giống hệt.

**Hệ số thiết kế** (design effect) biến điều này thành một con số. Với $$m$$ mẫu mỗi nhóm, nó bằng $$1 + (m-1)\rho$$, và cho biết phương sai của trung bình lớn hơn bao nhiêu lần so với khi các mẫu độc lập. Lấy 100 người dùng, mỗi người 50 ảnh và $$\rho = 0.3$$:

1. Hệ số thiết kế là $$1 + 49 \times 0.3 = 15.7$$.
2. 5,000 bức ảnh chỉ mang lượng thông tin tương đương khoảng $$5000 / 15.7 \approx 318$$ bức ảnh độc lập.
3. Một phép bootstrap ở mức từng ảnh, hay sai số chuẩn tính ở mức từng ảnh, sẽ cho khoảng tin cậy hẹp đi khoảng $$\sqrt{15.7} \approx 4$$ lần so với thực tế.

Cách khắc phục là rút lại theo **nhóm** (cluster bootstrap): rút người dùng có hoàn lại và giữ tất cả ảnh của họ. Tổng quát hơn, hãy rút lại ở đúng cấp độ mà dữ liệu độc lập với nhau, cũng là cấp độ bạn dùng để chia dữ liệu ([[Train, Validation and Test Sets]]).

**Công thức từ đâu ra.** Giả sử mỗi mẫu có phương sai $$\sigma^2$$. Tổng trên một nhóm gồm $$m$$ phương sai $$\sigma^2$$ và $$m(m-1)$$ hiệp phương sai $$\rho\sigma^2$$, mỗi cặp mẫu có thứ tự ứng với một cái. Với $$k$$ nhóm độc lập, trung bình trên tất cả $$km$$ mẫu có phương sai

$$
\operatorname{Var}(\bar x) = \frac{k\big(m\sigma^2 + m(m-1)\rho\sigma^2\big)}{(km)^2} = \frac{\sigma^2}{km}\,\big(1 + (m - 1)\rho\big).
$$

Thừa số đầu là phương sai khi các mẫu độc lập, thừa số sau là hệ số thiết kế.

## p-value, lực kiểm định, và cần bao nhiêu seed {#p-values-power-and-how-many-seeds}

**p-value** là xác suất, nếu không có khác biệt thật nào, để thu được một kết quả ít nhất cũng cực đoan như kết quả đã quan sát. Nó không phải là xác suất để giả thuyết không (null hypothesis) đúng, và một p-value lớn không chứng tỏ hai phương pháp ngang nhau; có thể nó chỉ cho thấy thí nghiệm quá nhỏ để phân biệt được. Khoảng tin cậy thường nói được nhiều hơn: khoảng ghép cặp $$[0.20, 0.60]$$ ở trên cho biết cả việc B tốt hơn lẫn tốt hơn khoảng bao nhiêu.

Trước khi chạy, hãy hỏi bạn cần bao nhiêu seed. Câu trả lời phụ thuộc vào hai độ lớn: khác biệt thật $$\delta$$ mà bạn muốn phát hiện, và độ lệch chuẩn theo seed $$\sigma$$ che khuất nó.

1. Với $$n$$ seed cho mỗi phương pháp, hiệu của hai trung bình có sai số chuẩn $$\sigma\sqrt{2/n}$$. Càng nhiều seed, nó càng nhỏ.
2. Ở mức thông dụng $$\alpha = 0.05$$, một khác biệt được coi là có ý nghĩa khi nó cách 0 ít nhất 1.96 sai số chuẩn.
3. Một khác biệt thật bằng đúng 1.96 sai số chuẩn chỉ vượt qua ngưỡng ở một nửa số lần, vì giá trị đo được rơi xuống dưới giá trị thật cũng thường xuyên như rơi lên trên. Muốn có 80% khả năng vượt qua, gọi là **lực kiểm định** (power) 80%, khác biệt thật phải cao hơn thêm 0.84 sai số chuẩn nữa.

Vậy $$\delta$$ phải bằng $$1.96 + 0.84 = 2.8$$ sai số chuẩn, tức là $$\delta = 2.8\,\sigma\sqrt{2/n}$$. Giải theo $$n$$, ta được số seed cho mỗi phương pháp:

$$
n \approx \frac{2\,(z_{1-\alpha/2} + z_{1-\beta})^2\,\sigma^2}{\delta^2} = \frac{2 \times (1.96 + 0.84)^2\, \sigma^2}{\delta^2} \approx \frac{15.7\, \sigma^2}{\delta^2}.
$$

Ở đây $$z_{1-\alpha/2} = 1.96$$ và $$z_{1-\beta} = 0.84$$ là hai con số ở trên, tra từ phân phối chuẩn, với $$1 - \beta = 0.8$$ là lực kiểm định. Muốn phát hiện một mức cải thiện bằng một độ lệch chuẩn theo seed ($$\delta = \sigma$$) cần khoảng 16 seed cho mỗi phương pháp. Nửa độ lệch chuẩn thì cần khoảng 63. Đó là lý do các so sánh một seed cho những cải thiện nhỏ phần lớn chỉ là nhiễu.

**Ghép cặp có thể tiết kiệm seed.** Công thức trở thành $$n \approx 7.8\, \sigma_d^2 / \delta^2$$, trong đó các hiệu ghép cặp có phương sai $$\sigma_d^2 = 2\sigma^2(1 - \rho)$$ và $$\rho$$ là tương quan giữa các điểm số trong cặp. Theo công thức này, $$\rho = 0.9$$ giảm số seed xuống còn một phần mười, còn $$\rho = 0$$ thì không tiết kiệm được gì. Khi chỉ có vài cặp, kiểm định t cần nhiều hơn con số của công thức: 4 seed thay vì 1.6 với $$\rho = 0.9$$ và $$\delta = \sigma$$. Khi mỗi lần chạy tốn kém, hãy dồn công sức vào việc ghép cặp các phép so sánh và làm tập test lớn lên trước khi chi thêm cho nhiều seed hơn.

<figure class="nb-fig">
<div class="nb-widget" data-widget="seed-variance" data-config='{"gap":0.4,"sd":0.35,"seeds":3,"rho":0}'></div>
<figcaption>Thử xem: hai phương pháp có accuracy thật chênh nhau δ = 0.4 điểm, độ lệch chuẩn giữa các seed σ = 0.35 (mô phỏng, điểm số phân phối Gaussian). Bên trái: một thí nghiệm, mỗi seed là một chấm, kèm trung bình và khoảng t 95% của nó. Bên phải: hiệu hai trung bình qua 2,000 lần lặp lại thí nghiệm; các cột cam là những lần phương pháp kém hơn là A lại thắng. Với 3 seed, chuyện đó xảy ra khoảng 8% số lần, và t-test chỉ xác nhận được mức cải thiện thật khoảng một lần trong bảy. Giảm xuống 1 seed (A thắng 21% số lần, và không có thanh sai số nào), thêm seed cho tới khi histogram tách hẳn khỏi 0, hoặc tăng tương quan cùng seed ρ lên 0.9 để thấy kiểm định ghép cặp cần ít seed đến mức nào. Đặt chênh lệch về 0 để đếm số dương tính giả.</figcaption>
</figure>

## So sánh nhiều lần {#many-comparisons}

Thử 20 ý tưởng hoàn toàn không có tác dụng, mỗi ý tưởng ở mức $$\alpha = 0.05$$. Xác suất để ít nhất một ý tưởng trông có vẻ có ý nghĩa thống kê là

$$
1 - (1 - 0.05)^{20} = 0.64 .
$$

Với 100 phép so sánh, con số này là 0.994. Đây là bài toán so sánh bội (multiple comparisons), và quy trình nghiên cứu liên tục tạo ra nó: nhiều ablation, nhiều tập dữ liệu, nhiều thước đo, nhiều checkpoint, nhiều nhóm con ("nó hiệu quả trên nhóm tài liệu ngắn").

Hiệu chỉnh **Bonferroni** suy ra trực tiếp từ bất đẳng thức hợp (union bound). Nếu mỗi phép kiểm định trong $$m$$ phép được thực hiện ở mức $$\alpha / m$$, thì

$$
P(\text{any false positive}) \le \sum_{j=1}^{m} P(\text{test } j \text{ false positive}) \le m \cdot \frac{\alpha}{m} = \alpha .
$$

Bất đẳng thức này đúng bất kể các phép kiểm định phụ thuộc nhau thế nào, nhưng khá bảo thủ (conservative). Phiên bản giảm dần (step-down) của **Holm** luôn mạnh hơn mà vẫn giữ nguyên bảo đảm đó: sắp xếp các p-value $$p_{(1)} \le \dots \le p_{(m)}$$, so sánh $$p_{(j)}$$ với $$\alpha / (m - j + 1)$$, và bác bỏ cho đến phép đầu tiên không đạt. Khi cần sàng lọc rất nhiều giả thuyết và chấp nhận được một vài phát hiện sai, hãy kiểm soát **tỷ lệ phát hiện sai** (false discovery rate) bằng thủ tục Benjamini–Hochberg.

Một dạng âm thầm hơn của cùng vấn đề này là sự chọn lọc: chọn ra thiết lập siêu tham số, checkpoint hay prompt tốt nhất trong số rất nhiều lựa chọn rồi báo cáo điểm của nó. Con số đó bị chệch lên trên (hiện tượng "lời nguyền của người thắng cuộc" trong [[Train, Validation and Test Sets]]). Cách khắc phục là chọn trên dữ liệu validation, rồi báo cáo mô hình đã chọn, chỉ một lần, trên dữ liệu không hề tham gia vào việc lựa chọn.

Thêm seed cho tới khi kết quả có ý nghĩa thống kê cũng là sai lầm đó, ở một dạng khác. Lấy hai phương pháp giống hệt nhau, mỗi bên 3 seed; chừng nào $$p \ge 0.05$$ thì thêm một seed cho cả hai rồi kiểm định lại, cho tới 10 seed. Trong 40,000 thí nghiệm mô phỏng (điểm số phân phối Gaussian, kiểm định $$t$$ của Welch), quy tắc này tìm ra một "khác biệt" ở 14% số lần thay vì 5%. Hãy chốt số seed trước khi bắt đầu. Nếu những lần chạy đầu trông hứa hẹn, hãy xác nhận bằng các seed mới và chỉ kiểm định trên các seed đó.

Hình 2 kiểm chứng ba khẳng định của bài này (hai loại nhiễu, số seed cần thiết, các kết quả dương tính giả khi so sánh nhiều lần) trên 400 lần huấn luyện thật: các mạng nơ-ron nhỏ phân loại tập chữ số viết tay của scikit-learn.

<figure class="nb-fig">
<img src="/assets/img/notebook/experiments-statistics-seeds.png" alt="Ba panel. a: histogram accuracy kiểm tra của một mạng nhỏ, một lần qua 200 random seed (độ lệch chuẩn 0.34 điểm) và một lần qua 200 mẫu bootstrap rút lại từ 719 ca kiểm tra cho một mô hình đã huấn luyện (độ lệch chuẩn 0.62 điểm). b: xác suất để kiểm định t không ghép cặp phát hiện được mức cải thiện 0.53 điểm với p dưới 0.05, theo số seed mỗi phương pháp; giá trị đo được tăng từ 0.08 ở 2 seed lên 0.65 ở 5, 0.89 ở 8 và 1.0 ở 20, thấp hơn xấp xỉ chuẩn khi n nhỏ. c: histogram của 5,000 p-value khi so sánh hai nhóm 5 seed của cùng một phương pháp; histogram phẳng, 4.0% p-value nhỏ hơn 0.05, và 60% các lô 20 phép so sánh có ít nhất một kết quả như vậy." loading="lazy">
<figcaption>Hình 2. Ba nhận định của bài này, đo bằng 200 seed của hai mạng nhỏ. (a) Hai loại nhiễu: ở đây, lấy các ca kiểm tra khác làm accuracy thay đổi nhiều hơn (0.62 điểm) so với đổi seed (0.34). (b) Khả năng phát hiện ưu thế thật 0.53 điểm của B: 5 seed phát hiện được 65% số lần, 8 seed được 89%. (c) So A với chính nó 5,000 lần: vẫn có 4% số p-value nhỏ hơn 0.05, và phần lớn các lô 20 phép so sánh có ít nhất một báo động giả. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Optical Recognition of Handwritten Digits, Alpaydin và Kaynak (1998), UCI Machine Learning Repository, CC BY 4.0, bản đóng gói sẵn trong scikit-learn. Hình vẽ riêng cho notebook này (mô hình được huấn luyện trên CPU của máy chủ).</span></figcaption>
</figure>

## Dùng lại tập test {#test-set-reuse}

Mỗi lần bạn xem điểm kiểm tra rồi thay đổi một thứ gì đó, tập test lại rò rỉ một chút vào các lựa chọn của bạn. Một tập test cố định chịu được đến mức nào?

Hãy bắt đầu với những mô hình đều được cố định *từ trước*, khi chưa ai thấy kết quả kiểm tra nào. Với $$n = 10{,}000$$ ca kiểm tra, bảng sau cho biết lỗi đo được có thể cách lỗi thật bao xa, với mọi mô hình cùng lúc, ở xác suất 95%:

| số mô hình được kiểm tra | khoảng cách lớn nhất $$\varepsilon$$ |
|---|---|
| 1 | 0.014 |
| 20 | 0.018 |
| 1,000 | 0.023 |

Một nghìn mô hình chỉ tốn hơn một mô hình chút ít, đó là lý do các tập test lớn dùng chung vẫn hữu ích trong thời gian dài.

**Các con số từ đâu ra.** Với một mô hình cố định, lỗi đo được $$\widehat{\text{err}}$$ là trung bình trên $$n$$ ca độc lập, mỗi ca có giá trị từ 0 đến 1. Bất đẳng thức Hoeffding cho biết một trung bình như vậy hiếm khi cách xa lỗi thật:

$$
P\big(\lvert \widehat{\text{err}} - \text{err} \rvert > \varepsilon\big) \le 2 e^{-2 n \varepsilon^2}.
$$

Với $$k$$ mô hình, khả năng có ít nhất một ước lượng lệch quá $$\varepsilon$$ lớn hơn nhiều nhất $$k$$ lần. Đặt tổng này bằng $$\delta$$, xác suất sai mà bạn chấp nhận (ở đây là 0.05), ta có $$2k\, e^{-2n\varepsilon^2} = \delta$$, và do đó

$$
\varepsilon = \sqrt{\frac{\ln(2k/\delta)}{2n}} .
$$

Số mô hình $$k$$ chỉ nằm trong logarit, nên khoảng cách tăng rất chậm.

**Điều gì làm mất bảo đảm này.** Nghiên cứu hiếm khi làm việc với các mô hình cố định từ trước. Mỗi mô hình mới được thiết kế sau khi đã xem điểm của các mô hình trước, gọi là dùng lại kiểu **thích nghi** (adaptive). Khi đó bảo đảm này không còn đúng nữa, và việc overfit vào tập test có thể diễn ra nhanh hơn nhiều.

Quy tắc thực hành:

- Phát triển trên dữ liệu validation; chỉ chạm vào tập test để lấy con số cuối cùng.
- Khi mô hình phải hoạt động trên các nguồn mới, hãy giữ một tập test **bên ngoài** (external), lấy từ một nguồn (một địa điểm, thiết bị, tổ chức hay khoảng thời gian khác) không đóng góp gì vào quá trình phát triển, và khóa nó lại cho đến cuối cùng. Nó đo được cả nhiễu của tập test lẫn mức [[Distribution Shift]] thực sự gặp phải khi triển khai.
- Nếu buộc phải báo cáo nhiều lần đánh giá trên tập test, hãy nói rõ là bao nhiêu lần, và coi những khác biệt nhỏ giữa chúng là nhiễu.

## Thiết kế ablation {#designing-ablations}

Một **ablation** (thí nghiệm loại bỏ) bỏ đi hoặc thay đổi một thành phần của phương pháp để đo đóng góp của nó. Ablation tốt trả lời một câu hỏi cụ thể, và các công cụ thống kê ở trên cũng áp dụng cho chúng.

- **Mỗi hàng chỉ thay đổi một thứ, xuất phát từ phương pháp đầy đủ.** "Phương pháp đầy đủ bỏ đi thành phần X" cô lập X khi có mặt các thành phần khác. "Baseline cộng thêm X" đo riêng X. Hai cách này có thể cho kết quả khác nhau khi các thành phần tương tác với nhau; khi tương tác là khả dĩ, một thiết kế factorial nhỏ (factorial design: tất cả $$2^k$$ tổ hợp bật/tắt của $$k$$ thành phần, khả thi khi $$k \le 3$$) sẽ đo trực tiếp các tương tác đó.
- **Tinh chỉnh lại những gì phụ thuộc vào thay đổi.** Bỏ một lớp chuẩn hóa hay một bộ chính quy hóa có thể làm thay đổi learning rate tốt nhất. Nếu bạn chỉ tinh chỉnh phương pháp đầy đủ, mọi ablation đều chạy ở điểm tối ưu của một cấu hình khác và trông tệ hơn thực tế. Hãy cho mỗi biến thể cùng một ngân sách tinh chỉnh, như [[Hyperparameter Tuning]] khuyến nghị cho các baseline.
- **Giữ cố định lượng tính toán** khi thành phần đó làm thay đổi chi phí: một biến thể tốn thêm 30% FLOPs nên được so với một baseline huấn luyện lâu hơn 30%, hoặc cả hai nên được vẽ theo lượng tính toán.
- **Dùng cùng seed và cùng cách chia dữ liệu cho mọi hàng**, để có thể so sánh các hàng theo cặp, và chạy đủ số seed cho những khác biệt mà bạn quan tâm.
- **Báo cáo mọi ablation bạn đã chạy**, kể cả những ablation không ủng hộ câu chuyện của bạn.

## Báo cáo kết quả {#reporting-results}

Một bảng kết quả mà người khác có thể tin cậy cần ghi rõ:

- **đại lượng thống kê và số lần chạy**: "trung bình ± độ lệch chuẩn qua 5 seed" (hoặc sai số chuẩn, hoặc khoảng tin cậy 95%; nói rõ là cái nào);
- **siêu tham số được chọn như thế nào**, trên dữ liệu nào, và với ngân sách bao nhiêu cho mỗi phương pháp, kể cả các baseline;
- **đơn vị đánh giá và đơn vị rút lại**: người dùng, tài liệu hay từng mẫu riêng lẻ; cách chia dữ liệu (theo người dùng, theo nguồn, theo thời gian);
- **kiểm định ghép cặp hoặc khoảng bootstrap ghép cặp** cho các phép so sánh then chốt, kèm phép hiệu chỉnh đã dùng nếu có nhiều phép so sánh;
- lý tưởng nhất là **mọi seed**, trong phụ lục hoặc dưới dạng các chấm trên biểu đồ, chứ không chỉ giá trị trung bình: Hình 1 nói được nhiều hơn bất kỳ con số tóm tắt nào.

Làm tròn đến độ chính xác mà thanh sai số cho phép. "85.283 ± 0.356" tuyên bố một độ chính xác mà thí nghiệm không có; "85.3 ± 0.4 (5 seed, độ lệch chuẩn)" mới là trung thực.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Bốn seed cho accuracy 90.1, 90.5, 89.9 và 90.3. Hãy tính trung bình, độ lệch chuẩn và sai số chuẩn của trung bình.</summary>

Trung bình $$\bar x = 360.8 / 4 = 90.2$$. Các độ lệch là $$-0.1, 0.3, -0.3, 0.1$$, tổng bình phương bằng $$0.20$$, nên $$s = \sqrt{0.20 / 3} = 0.258$$ (chia cho $$n - 1 = 3$$). Sai số chuẩn là $$0.258 / \sqrt 4 = 0.129$$. Con số đầu mô tả độ dao động của một lần chạy, con số sau cho biết ta biết trung bình chính xác đến đâu ([Sai số chuẩn của trung bình qua các seed](#the-standard-error-of-a-mean-over-seeds)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Hai mô hình cố định được chấm trên cùng 1,000 ca test: A đúng còn B sai ở 10 ca, B đúng còn A sai ở 26 ca. Bạn dùng kiểm định nào, và nó cho kết quả gì?</summary>

Kiểm định McNemar, chỉ dùng 36 ca bất đồng: $$z = (26 - 10)/\sqrt{26 + 10} = 16/6 = 2.67$$, p hai phía khoảng 0.008. Những ca mà hai mô hình cùng đúng hoặc cùng sai không nói gì về việc mô hình nào tốt hơn ([Kiểm định McNemar](#mcnemars-test)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Tập test của bạn có 5,000 ảnh từ 100 người dùng, và bootstrap theo từng ảnh cho một khoảng tin cậy hẹp đến đáng ngờ cho accuracy. Sai ở đâu, và sửa thế nào?</summary>

Các ảnh của cùng một người dùng tương quan với nhau, nên chúng không phải những đơn vị độc lập, và rút lại từng ảnh riêng lẻ sẽ đánh giá thấp phương sai đúng bằng hệ số thiết kế $$1 + (m - 1)\rho$$. Hãy dùng cluster bootstrap: rút người dùng có hoàn lại và giữ toàn bộ ảnh của mỗi người ([Lấy mẫu lại theo nhóm](#resampling-groups)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn chạy 20 ablation và một trong số đó cải thiện điểm số với $$p = 0.03$$. Bạn có thể báo cáo đó là một cải thiện có ý nghĩa thống kê không?</summary>

Chỉ dựa vào đó thì chưa. Nếu cả 20 đều không có tác dụng gì, xác suất để ít nhất một cái đạt $$p < 0.05$$ là $$1 - 0.95^{20} = 0.64$$. Theo Bonferroni, mỗi phép kiểm định phải vượt ngưỡng $$0.05 / 20 = 0.0025$$, mà $$0.03$$ thì không; hãy báo cáo cả 20 và coi kết quả này là một manh mối cần kiểm tra lại với seed mới ([So sánh nhiều lần](#many-comparisons)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao phép so sánh ghép cặp theo seed chung thường phát hiện được khác biệt mà kiểm định không ghép cặp bỏ lỡ, dù trên cùng các lần chạy?</summary>

$$\operatorname{Var}(x^B - x^A) = \operatorname{Var}(x^A) + \operatorname{Var}(x^B) - 2\operatorname{Cov}(x^A, x^B)$$. Khi seed nào tốt cho A thì cũng tốt cho B, hiệp phương sai dương và triệt tiêu phần lớn nhiễu giữa các seed; kiểm định không ghép cặp bỏ qua nó nên phóng đại nhiễu ([Vì sao ghép cặp có ích](#why-pairing-helps)).

</details>

## Tìm hiểu thêm {#learn-more}

- [An Introduction to Statistical Learning](https://www.statlearning.com/), chương 5 "Resampling Methods" (mục 5.2, bootstrap) và chương 13 "Multiple Testing" (tỷ lệ lỗi theo họ, Bonferroni và Holm, tỷ lệ phát hiện sai).
- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): các chương về bootstrap và p-value, cùng định lý giới hạn trung tâm làm nền cho sai số chuẩn.
- [Deep Learning book](https://www.deeplearningbook.org/), chương 5, mục 5.4 về ước lượng, độ chệch, phương sai và sai số chuẩn của trung bình.
- Dror và cộng sự, "The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing" (ACL 2018): dùng kiểm định nào cho thước đo nào, kiểm định ghép cặp và bootstrap.
- Bouthillier và cộng sự, "Accounting for Variance in Machine Learning Benchmarks" (MLSys 2021): thứ tự dữ liệu, cách khởi tạo và cách lấy mẫu dữ liệu mỗi thứ đóng góp bao nhiêu vào phương sai của benchmark, và cách so sánh các phương pháp khi có phương sai đó.
- Henderson và cộng sự, "Deep Reinforcement Learning that Matters" (AAAI 2018): một nghiên cứu mang tính cảnh tỉnh về việc seed và các chi tiết cài đặt làm thay đổi kết quả được báo cáo ra sao.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Seed, ca kiểm tra và p-value, đo thực tế. Phương pháp A là một mạng có một lớp ẩn 16 đơn vị, phương pháp B là mạng có 32 đơn vị (MLP của scikit-learn), mỗi phương pháp được huấn luyện với 200 seed trên cùng 1,078 ảnh chữ số và kiểm tra trên cùng 719 ảnh.

(a) Hai loại nhiễu của phương pháp A. Qua các seed, accuracy kiểm tra có độ lệch chuẩn 0.34 điểm (trung bình 96.91%). Rút lại 719 ca kiểm tra của một mô hình đã huấn luyện cho 0.62 điểm, đúng như √(p(1 − p)/n) dự đoán (0.64). Ở đây tập test là nguồn nhiễu lớn hơn.

(b) Kiểm định t Welch không ghép cặp cần bao nhiêu seed để phát hiện được ưu thế thật 0.53 điểm của B (độ lệch chuẩn theo seed 0.31), từ 2,000 thí nghiệm mô phỏng cho mỗi giá trị n, rút từ 200 lần chạy. Xấp xỉ chuẩn n ≈ 15.7σ²/δ² cho 5.3 seed để đạt lực kiểm định 80%. Lực kiểm định đo được thấp hơn khi n nhỏ, vì kiểm định t phải trả giá cho việc ước lượng σ: 0.65 ở 5 seed, 0.89 ở 8, và 0.08 ở 2.

(c) Kiểm định A/A: 5,000 phép so sánh 5 seed của A với 5 seed khác của A. Các p-value trải đều, 4.0% nhỏ hơn 0.05, và trong 60% các lô 20 phép so sánh như vậy có ít nhất một phép "có ý nghĩa thống kê" (công thức 1 − 0.95²⁰ cho 64%).

</div>
