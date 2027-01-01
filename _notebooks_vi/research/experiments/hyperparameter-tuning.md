---
title: Hyperparameter Tuning
subtitle: "Tinh chỉnh siêu tham số"
updated: 2027-01-01
order: 2
tags: [experiments, hyperparameters]
aliases: [Learning Rate Search, muP, Hyperparameter Search]
---
> **Vì sao quan trọng?** Cùng một kiến trúc có thể trông như hỏng hẳn hoặc đạt state of the art, tùy vào learning rate. Tinh chỉnh siêu tham số là khâu ngốn phần lớn tài nguyên tính toán của một dự án, và baseline được tinh chỉnh kém là một trong những lý do phổ biến nhất khiến một "phương pháp mới" có vẻ thắng. Biết thiết lập nào quan trọng, tìm kiếm chúng ra sao và chuyển chúng sang một mô hình lớn hơn thế nào sẽ giúp bạn tiết kiệm cả tài nguyên tính toán lẫn những kết luận sai.

**Cần biết trước:** [[Stochastic Gradient Descent]] · [[Train, Validation and Test Sets]] · [[Momentum and Adam]] · [[Debugging Training]]<br>**Đọc tiếp:** [[Experiments and Statistics]] · [[Pretraining and Scaling Laws]] · [[Job Schedulers and Slurm]] · [[Gaussian Processes]] · [[Reading Papers]]
{: .nb-path}

## Không phải siêu tham số nào cũng quan trọng như nhau {#not-all-hyperparameters-are-equal}

Siêu tham số (hyperparameter) là bất kỳ lựa chọn nào mà vòng lặp huấn luyện không tự quyết định thay bạn. Một lần chạy deep learning điển hình có hàng chục siêu tham số: learning rate, lịch learning rate (schedule), độ dài warmup, batch size, weight decay, $$\beta_1, \beta_2, \epsilon$$ của Adam, dropout, label smoothing, cường độ augmentation, độ rộng, độ sâu. Tìm kiếm đồng thời tất cả là vô vọng: 10 giá trị cho mỗi thiết lập trong 20 thiết lập là $$10^{20}$$ lần chạy. May mắn là chúng không hề quan trọng như nhau.

- **Learning rate quan trọng nhất**, gần như luôn luôn. Vùng giá trị tốt của nó hẹp (thường chỉ trong phạm vi gấp 3 lần) và nó dịch chuyển khi gần như bất cứ thứ gì khác thay đổi: batch size, độ rộng, optimizer, schedule.
- **Tiếp theo là các thiết lập tương tác với nó**: schedule và warmup, batch size, weight decay.
- **Sau đó là chính quy hóa**: dropout, augmentation, label smoothing. Chúng rất quan trọng khi dữ liệu khan hiếm (nhiều tập dữ liệu y tế và khoa học) và ít quan trọng khi dữ liệu dồi dào (pretraining LLM thường không dùng dropout).
- **Nhiều thiết lập ít quan trọng hơn** khi nằm trong một khoảng hợp lý: $$\beta_1 = 0.9$$ của Adam, $$\epsilon$$, độ dài warmup chính xác. Hãy để chúng ở các giá trị mặc định quen thuộc khi bạn chỉ đủ sức chạy vài lần thử. Như vậy không có nghĩa là chúng không quan trọng: cuốn *Deep Learning Tuning Playbook* của Google chỉ tinh chỉnh learning rate khi có dưới 10 lần thử, thêm $$\beta_1$$ khi có từ 10 lần và thêm $$\epsilon$$ khi có từ 25 lần.

Cuốn playbook này còn bổ sung một cách phân loại hữu ích cho thí nghiệm. Khi bạn so sánh hai thiết kế (chẳng hạn hai kiểu pooling head cho bài toán phân loại ở mức tài liệu), thiết kế đó là siêu tham số **khảo sát** (scientific). Những thiết lập có giá trị tốt nhất phụ thuộc vào thiết kế, như learning rate, là siêu tham số **gây nhiễu** (nuisance): mỗi thiết kế phải được tinh chỉnh learning rate riêng, nếu không thì phép so sánh sẽ đo chất lượng tinh chỉnh chứ không đo thiết kế. Mọi thứ còn lại được **cố định** (fixed) ở một giá trị trong suốt thí nghiệm, và kết luận chỉ đúng với những giá trị cố định đó.

## Tìm kiếm trên thang log {#search-on-a-log-scale}

Tác động của learning rate mang tính nhân. Gấp đôi nó từ $$10^{-4}$$ lên $$2 \times 10^{-4}$$ có ảnh hưởng xấp xỉ như gấp đôi từ $$10^{-2}$$ lên $$2 \times 10^{-2}$$. Giới hạn ổn định trong [[Gradient Descent]], $$\eta < 2/\lambda_{\max}$$, cũng là một tỷ số. Vì vậy tọa độ tự nhiên là $$\log \eta$$.

Lấy mẫu đều trên thang gốc sẽ lãng phí các lần thử. Nếu $$\eta$$ được rút đều từ $$[10^{-5}, 10^{-1}]$$, tỷ lệ số lần rút rơi vào bậc độ lớn trên cùng $$[10^{-2}, 10^{-1}]$$ là

$$
\frac{10^{-1} - 10^{-2}}{10^{-1} - 10^{-5}} = 0.90,
$$

nên 90% số lần thử chỉ kiểm tra một bậc độ lớn, còn ba bậc phía dưới chia nhau 10% còn lại. Nếu thay vào đó rút $$\log_{10} \eta$$ đều từ $$[-5, -1]$$, mỗi bậc sẽ nhận 25%. Điều tương tự cũng đúng với weight decay, $$\epsilon$$ của Adam, và bất kỳ đại lượng nào có khoảng giá trị hợp lý trải dài nhiều bậc độ lớn. Những đại lượng gần 1 và tác động thông qua $$1 - \beta$$, như momentum, nên được tìm kiếm theo $$\log(1 - \beta)$$: 0.9, 0.99 và 0.999 cách đều nhau trong tọa độ đó, ứng với bộ nhớ khoảng 10, 100 và 1,000 bước.

## Phép thử dải learning rate {#the-learning-rate-range-test}

Chỉ một lần chạy ngắn là có thể tìm ra vùng hữu ích của $$\eta$$. Bắt đầu từ một learning rate rất nhỏ và nhân nó với một hằng số sau mỗi bước, để nó tăng theo hàm mũ từ $$\eta_{\min}$$ đến $$\eta_{\max}$$ trong $$T$$ bước:

$$
\eta_t = \eta_{\min} \Big(\frac{\eta_{\max}}{\eta_{\min}}\Big)^{t / T}.
$$

Ghi lại loss huấn luyện (làm mượt bằng trung bình trượt, vì loss trên mini-batch rất nhiễu) và vẽ nó theo $$\log \eta_t$$. Ba giai đoạn sẽ hiện ra: khi $$\eta$$ còn quá nhỏ, loss hầu như không nhúc nhích; sau đó loss giảm nhanh; rồi khi $$\eta$$ vượt qua giới hạn ổn định, loss vọt lên. Ý tưởng này được Leslie Smith phổ biến trong bài "Cyclical Learning Rates for Training Neural Networks", và thường được gọi là range test.

<figure class="nb-fig">
<svg viewBox="0 0 560 256" width="560" role="img" aria-label="Range test cho learning rate: loss huấn luyện đã làm mượt khi learning rate tăng theo hàm mũ, và loss cuối của các lần chạy riêng với learning rate cố định">
<line class="grid" x1="60" y1="181.9" x2="530" y2="181.9"/>
<text class="ts" x="54" y="185.9" text-anchor="end">0.5</text>
<line class="grid" x1="60" y1="153.8" x2="530" y2="153.8"/>
<text class="ts" x="54" y="157.8" text-anchor="end">1</text>
<line class="grid" x1="60" y1="125.6" x2="530" y2="125.6"/>
<text class="ts" x="54" y="129.6" text-anchor="end">1.5</text>
<line class="grid" x1="60" y1="97.5" x2="530" y2="97.5"/>
<text class="ts" x="54" y="101.5" text-anchor="end">2</text>
<line class="grid" x1="60" y1="69.4" x2="530" y2="69.4"/>
<text class="ts" x="54" y="73.4" text-anchor="end">2.5</text>
<line class="grid" x1="60" y1="41.2" x2="530" y2="41.2"/>
<text class="ts" x="54" y="45.2" text-anchor="end">3</text>
<line class="ax" x1="60" y1="210" x2="538" y2="210"/>
<line class="ax" x1="60" y1="210" x2="60" y2="22"/>
<line class="ax" x1="60.0" y1="210" x2="60.0" y2="214"/>
<text class="ts tc" x="60.0" y="226">10⁻⁴</text>
<line class="ax" x1="154.0" y1="210" x2="154.0" y2="214"/>
<text class="ts tc" x="154.0" y="226">10⁻³</text>
<line class="ax" x1="248.0" y1="210" x2="248.0" y2="214"/>
<text class="ts tc" x="248.0" y="226">10⁻²</text>
<line class="ax" x1="342.0" y1="210" x2="342.0" y2="214"/>
<text class="ts tc" x="342.0" y="226">10⁻¹</text>
<line class="ax" x1="436.0" y1="210" x2="436.0" y2="214"/>
<text class="ts tc" x="436.0" y="226">1</text>
<line class="ax" x1="530.0" y1="210" x2="530.0" y2="214"/>
<text class="ts tc" x="530.0" y="226">10</text>
<text class="t tc" x="295" y="246">learning rate η (thang log)</text>
<text class="ts" x="14" y="120" transform="rotate(-90 14 120)" text-anchor="middle">loss huấn luyện</text>
<line class="cm dash" x1="60" y1="80.5" x2="530" y2="80.5"/>
<text class="ts" x="66" y="75.5">ln 10 = 2.30 (đoán mò)</text>
<path class="c1 thick" d="M60.0,79.4 L63.5,79.1 L67.1,78.9 L70.6,79.1 L74.1,79.2 L77.7,79.1 L81.2,79.1 L84.7,79.1 L88.3,79.2 L91.8,79.2 L95.3,79.3 L98.9,79.4 L102.4,79.6 L105.9,79.7 L109.5,79.8 L113.0,80.0 L116.5,80.2 L120.1,80.3 L123.6,80.4 L127.1,80.6 L130.7,80.8 L134.2,80.8 L137.7,81.2 L141.3,81.6 L144.8,81.8 L148.3,82.1 L151.9,82.4 L155.4,83.0 L158.9,83.4 L162.5,83.9 L166.0,84.3 L169.5,84.8 L173.1,85.1 L176.6,85.7 L180.2,86.2 L183.7,86.8 L187.2,87.4 L190.8,88.2 L194.3,88.9 L197.8,89.9 L201.4,90.7 L204.9,91.7 L208.4,92.6 L212.0,93.7 L215.5,95.0 L219.0,95.9 L222.6,97.4 L226.1,99.0 L229.6,100.7 L233.2,102.3 L236.7,103.8 L240.2,105.2 L243.8,107.1 L247.3,108.9 L250.8,110.8 L254.4,112.9 L257.9,114.9 L261.4,117.3 L265.0,119.4 L268.5,121.7 L272.0,124.1 L275.6,126.4 L279.1,128.5 L282.6,130.7 L286.2,132.8 L289.7,134.9 L293.2,136.8 L296.8,139.3 L300.3,141.2 L303.8,143.7 L307.4,145.5 L310.9,147.4 L314.4,150.0 L318.0,151.8 L321.5,154.2 L325.0,155.9 L328.6,157.7 L332.1,159.2 L335.6,160.7 L339.2,162.3 L342.7,163.8 L346.2,165.2 L349.8,166.8 L353.3,167.1 L356.8,167.5 L360.4,168.5 L363.9,169.6 L367.4,170.3 L371.0,170.9 L374.5,172.0 L378.0,172.8 L381.6,172.5 L385.1,173.9 L388.6,174.9 L392.2,175.1 L395.7,175.0 L399.2,176.0 L402.8,176.8 L406.3,176.7 L409.8,173.4 L413.4,173.3 L416.9,172.4 L420.5,166.5 L424.0,156.4 L427.5,155.9 L431.1,156.8 L434.6,145.3 L438.1,141.3 L441.7,145.5 L445.2,143.3 L448.7,140.5 L452.3,141.5 L455.8,134.3 L459.3,132.6 L462.9,123.5 L466.4,101.0 L469.9,82.3"/>
<path class="c2 dash" d="M154.0,118.7 L198.8,148.7 L248.0,171.7 L292.8,181.6 L342.0,185.1 L386.8,184.5 L436.0,180.4 L464.3,167.5 L480.8,118.9"/>
<circle class="f2" cx="154.0" cy="118.7" r="4"/>
<circle class="f2" cx="198.8" cy="148.7" r="4"/>
<circle class="f2" cx="248.0" cy="171.7" r="4"/>
<circle class="f2" cx="292.8" cy="181.6" r="4"/>
<circle class="f2" cx="342.0" cy="185.1" r="4"/>
<circle class="f2" cx="386.8" cy="184.5" r="4"/>
<circle class="f2" cx="436.0" cy="180.4" r="4"/>
<circle class="f2" cx="464.3" cy="167.5" r="4"/>
<circle class="f2" cx="480.8" cy="118.9" r="4"/>
<circle class="f1" cx="401.6" cy="177.1" r="4.5"/>
<text class="ts" x="401.6" y="195.1" text-anchor="middle">cực tiểu range test, η ≈ 0.4</text>
<line class="c1 thick" x1="70" y1="14" x2="92" y2="14"/><text class="ts" x="97" y="18">range test: một lần chạy, η tăng ×10 mỗi 80 bước</text>
<circle class="f2" cx="81" cy="30" r="4"/><text class="ts" x="97" y="34">các lần chạy riêng, η cố định (300 bước)</text>
<text class="ts" x="476.0" y="63.8">phân kỳ</text>
</svg>
<figcaption>Hình 1. Range test cho learning rate trên một mạng nhỏ hai lớp (dữ liệu tổng hợp 10 lớp, SGD thuần, batch 64; numpy). Xanh dương: một lần chạy có learning rate tăng từ 10⁻⁴ đến 10 trong 400 bước, loss được làm mượt bằng trung bình trượt. Loss bắt đầu ở ln 10 (mức đoán mò), bắt đầu giảm quanh η = 10⁻³, chạm đáy gần η ≈ 0.4 và phân kỳ khi vượt quá 2. Cam: các lần chạy riêng với learning rate cố định, mỗi lần 300 bước, chấm điểm trên toàn bộ tập huấn luyện. Chúng tốt nhất trong khoảng 0.1 đến 0.3, thấp hơn một chút so với cực tiểu của range test, và đã tệ hơn rõ rệt ở 2.</figcaption>
</figure>

Đọc biểu đồ này cần cẩn thận, vì range test không phải là một thí nghiệm với learning rate cố định. Loss tại một giá trị $$\eta$$ phản ánh toàn bộ tiến bộ đã đạt được ở các learning rate nhỏ hơn trước đó, và trung bình trượt thì luôn trễ một nhịp. Vì vậy điểm cực tiểu của đường range test đánh giá quá cao learning rate cố định tốt nhất. Trong Hình 1, cực tiểu của range test nằm ở $$\eta \approx 0.4$$, trong khi các lần chạy với learning rate cố định tốt nhất trong khoảng $$0.1$$ đến $$0.3$$ và kém dần khi vượt quá khoảng đó. Các quy tắc thường dùng là lấy một giá trị nhỏ hơn cực tiểu vài lần, hoặc nhỏ hơn khoảng một bậc độ lớn so với điểm loss bùng nổ, rồi xác nhận bằng hai ba lần chạy với learning rate cố định quanh giá trị đó. Phép thử chỉ tốn một lần chạy ngắn. Nó không thay thế được một cuộc tìm kiếm đúng nghĩa, nhưng nó cho bạn biết nên tìm ở những bậc độ lớn nào.

Giới hạn ổn định không chỉ phụ thuộc vào learning rate. Hình 2 cho thấy điều này qua các đợt quét thật theo learning rate gốc: vượt quá một ngưỡng, phần lớn các lần chạy thất bại hẳn chứ không tệ đi từ từ, và ngưỡng đó dịch chuyển theo kiến trúc và theo warmup.

<figure class="nb-fig">
<img src="/assets/img/notebook/hyperparameter-tuning-warmup-stability.png" alt="Biểu đồ đường của loss validation tại bước 76,619 theo learning rate gốc trên trục log từ 1e-4 đến 1e-2, cho một Transformer 6 lớp trên WMT14 Anh-Đức. Bốn đường: PostLN, PostLN có warmup, PreLN, PreLN có warmup. Mỗi đường giữ quanh mức loss 2 cho đến một learning rate nào đó rồi nhảy lên khoảng 6 đến 11 (PreLN có warmup chỉ lên 4.4 ở learning rate lớn nhất), với dấu chéo đánh dấu các lần chạy tối ưu kém và dấu sao đánh dấu learning rate tốt nhất. PostLN nhảy ngay trên 1e-4, PostLN có warmup gần 8e-4, PreLN gần 2e-3, và PreLN có warmup chỉ ở khoảng 6e-3." width="660" loading="lazy">
<figcaption>Hình 2. Loss validation của một Transformer 6 lớp (WMT14 Anh–Đức) theo learning rate gốc, mỗi điểm là một lần chạy; dấu chéo đánh dấu những lần chạy không tối ưu được, dấu sao là learning rate tốt nhất của mỗi đường. Ba trong bốn đường đi ngang rồi nhảy vọt lên gấp nhiều lần (PreLN có warmup tăng theo từng bậc): thất bại xảy ra như rơi xuống vách đá, đó là lý do range test tìm điểm mà loss bùng nổ. Warmup đẩy vách đá sang phải khoảng nửa bậc độ lớn với cả hai cách đặt layer norm, và learning rate tốt nhất nằm ngay sát dưới vách đá.
<span class="nb-credit">Nguồn: Godbole, Dahl, Gilmer, Shallue và Nado (2023), <a href="https://github.com/google-research/tuning_playbook">Deep Learning Tuning Playbook</a>, Fig. 8. CC BY 4.0.</span></figcaption>
</figure>

## Grid search và random search {#grid-search-versus-random-search}

Giả sử bạn đủ ngân sách cho $$n$$ lần thử để tinh chỉnh $$d$$ siêu tham số. **Grid search** (tìm kiếm lưới) đặt $$n^{1/d}$$ giá trị trên mỗi trục và thử mọi tổ hợp. **Random search** (tìm kiếm ngẫu nhiên) rút $$d$$ giá trị của mỗi lần thử một cách độc lập từ khoảng của chúng (phân phối đều trên thang log khi thích hợp).

Khi cả $$d$$ siêu tham số quan trọng như nhau, hai cách cho kết quả xấp xỉ nhau. Nhưng thường chỉ có vài siêu tham số là quan trọng, và bạn không biết trước đó là những cái nào.

Lấy 9 lần thử và hai siêu tham số, trong đó chỉ cái thứ nhất ảnh hưởng đến kết quả (Hình 3):

- **Grid search**: 3 giá trị của cái thứ nhất nhân 3 giá trị của cái thứ hai. Siêu tham số quan trọng chỉ có 3 giá trị khác nhau, và mỗi giá trị được thử ba lần với một thiết lập khác của cái không quan trọng.
- **Random search**: mỗi lần thử rút giá trị mới cho cả hai, nên siêu tham số quan trọng có 9 giá trị khác nhau.

Càng nhiều siêu tham số, grid search càng kém. Với 81 lần thử và 4 siêu tham số, nó vẫn chỉ thử 3 giá trị của mỗi cái, vì $$3^4 = 81$$, trong khi random search thử 81.

Tổng quát, nếu chỉ $$k$$ trong số $$d$$ siêu tham số là quan trọng, $$n$$ lần thử của grid search chỉ kiểm tra $$n^{k/d}$$ tổ hợp phân biệt của những cái quan trọng, còn random search kiểm tra $$n$$.

<figure class="nb-fig">
<svg viewBox="0 0 560 320" width="560" role="img" aria-label="Chín lần thử theo lưới so với chín lần thử ngẫu nhiên trong hai chiều, khi chỉ siêu tham số theo trục ngang là quan trọng">
<text class="tb tc" x="150" y="24">lưới: 3 giá trị x khác nhau</text>
<rect class="cm" x="60" y="36" width="180" height="180" fill="none"/>
<circle class="f1" cx="90.0" cy="186.0" r="4.5"/>
<line class="cm dash" x1="90.0" y1="186.0" x2="90.0" y2="272"/>
<circle class="f1" cx="90.0" cy="126.0" r="4.5"/>
<line class="cm dash" x1="90.0" y1="126.0" x2="90.0" y2="272"/>
<circle class="f1" cx="90.0" cy="66.0" r="4.5"/>
<line class="cm dash" x1="90.0" y1="66.0" x2="90.0" y2="272"/>
<circle class="f1" cx="150.0" cy="186.0" r="4.5"/>
<line class="cm dash" x1="150.0" y1="186.0" x2="150.0" y2="272"/>
<circle class="f1" cx="150.0" cy="126.0" r="4.5"/>
<line class="cm dash" x1="150.0" y1="126.0" x2="150.0" y2="272"/>
<circle class="f1" cx="150.0" cy="66.0" r="4.5"/>
<line class="cm dash" x1="150.0" y1="66.0" x2="150.0" y2="272"/>
<circle class="f1" cx="210.0" cy="186.0" r="4.5"/>
<line class="cm dash" x1="210.0" y1="186.0" x2="210.0" y2="272"/>
<circle class="f1" cx="210.0" cy="126.0" r="4.5"/>
<line class="cm dash" x1="210.0" y1="126.0" x2="210.0" y2="272"/>
<circle class="f1" cx="210.0" cy="66.0" r="4.5"/>
<line class="cm dash" x1="210.0" y1="66.0" x2="210.0" y2="272"/>
<path class="c3 thick" d="M60.0,272.0 L61.8,272.0 L63.6,272.0 L65.4,272.0 L67.2,272.0 L69.0,272.0 L70.8,272.0 L72.6,272.0 L74.4,272.0 L76.2,272.0 L78.0,272.0 L79.8,272.0 L81.6,272.0 L83.4,272.0 L85.2,272.0 L87.0,272.0 L88.8,272.0 L90.6,272.0 L92.4,272.0 L94.2,272.0 L96.0,272.0 L97.8,272.0 L99.6,272.0 L101.4,272.0 L103.2,272.0 L105.0,272.0 L106.8,272.0 L108.6,272.0 L110.4,272.0 L112.2,272.0 L114.0,272.0 L115.8,272.0 L117.6,272.0 L119.4,272.0 L121.2,272.0 L123.0,272.0 L124.8,272.0 L126.6,272.0 L128.4,272.0 L130.2,272.0 L132.0,272.0 L133.8,272.0 L135.6,272.0 L137.4,272.0 L139.2,271.9 L141.0,271.9 L142.8,271.8 L144.6,271.6 L146.4,271.3 L148.2,270.7 L150.0,269.9 L151.8,268.6 L153.6,266.8 L155.4,264.3 L157.2,261.2 L159.0,257.3 L160.8,252.8 L162.6,248.0 L164.4,243.1 L166.2,238.7 L168.0,235.1 L169.8,232.8 L171.6,232.0 L173.4,232.8 L175.2,235.1 L177.0,238.7 L178.8,243.1 L180.6,248.0 L182.4,252.8 L184.2,257.3 L186.0,261.2 L187.8,264.3 L189.6,266.8 L191.4,268.6 L193.2,269.9 L195.0,270.7 L196.8,271.3 L198.6,271.6 L200.4,271.8 L202.2,271.9 L204.0,271.9 L205.8,272.0 L207.6,272.0 L209.4,272.0 L211.2,272.0 L213.0,272.0 L214.8,272.0 L216.6,272.0 L218.4,272.0 L220.2,272.0 L222.0,272.0 L223.8,272.0 L225.6,272.0 L227.4,272.0 L229.2,272.0 L231.0,272.0 L232.8,272.0 L234.6,272.0 L236.4,272.0 L238.2,272.0 L240.0,272.0"/>
<line class="ax" x1="60" y1="272" x2="240" y2="272"/>
<circle class="f2" cx="90.0" cy="272.0" r="3.5"/>
<circle class="f2" cx="90.0" cy="272.0" r="3.5"/>
<circle class="f2" cx="90.0" cy="272.0" r="3.5"/>
<circle class="f2" cx="150.0" cy="269.9" r="3.5"/>
<circle class="f2" cx="150.0" cy="269.9" r="3.5"/>
<circle class="f2" cx="150.0" cy="269.9" r="3.5"/>
<circle class="f2" cx="210.0" cy="272.0" r="3.5"/>
<circle class="f2" cx="210.0" cy="272.0" r="3.5"/>
<circle class="f2" cx="210.0" cy="272.0" r="3.5"/>
<text class="ts tc" x="150" y="288">tốt nhất: 0.05 × đỉnh</text>
<text class="ts" x="52" y="126" transform="rotate(-90 52 126)" text-anchor="middle">y không quan trọng</text>
<text class="ts" x="56" y="256" text-anchor="end">điểm</text>
<text class="tb tc" x="420" y="24">ngẫu nhiên: 9 giá trị x khác nhau</text>
<rect class="cm" x="330" y="36" width="180" height="180" fill="none"/>
<circle class="f1" cx="377.1" cy="162.3" r="4.5"/>
<line class="cm dash" x1="377.1" y1="162.3" x2="377.1" y2="272"/>
<circle class="f1" cx="476.6" cy="199.5" r="4.5"/>
<line class="cm dash" x1="476.6" y1="199.5" x2="476.6" y2="272"/>
<circle class="f1" cx="438.0" cy="84.9" r="4.5"/>
<line class="cm dash" x1="438.0" y1="84.9" x2="438.0" y2="272"/>
<circle class="f1" cx="363.8" cy="206.1" r="4.5"/>
<line class="cm dash" x1="363.8" y1="206.1" x2="363.8" y2="272"/>
<circle class="f1" cx="379.5" cy="97.7" r="4.5"/>
<line class="cm dash" x1="379.5" y1="97.7" x2="379.5" y2="272"/>
<circle class="f1" cx="431.2" cy="189.0" r="4.5"/>
<line class="cm dash" x1="431.2" y1="189.0" x2="431.2" y2="272"/>
<circle class="f1" cx="407.9" cy="95.5" r="4.5"/>
<line class="cm dash" x1="407.9" y1="95.5" x2="407.9" y2="272"/>
<circle class="f1" cx="406.1" cy="102.0" r="4.5"/>
<line class="cm dash" x1="406.1" y1="102.0" x2="406.1" y2="272"/>
<circle class="f1" cx="504.1" cy="93.0" r="4.5"/>
<line class="cm dash" x1="504.1" y1="93.0" x2="504.1" y2="272"/>
<path class="c3 thick" d="M330.0,272.0 L331.8,272.0 L333.6,272.0 L335.4,272.0 L337.2,272.0 L339.0,272.0 L340.8,272.0 L342.6,272.0 L344.4,272.0 L346.2,272.0 L348.0,272.0 L349.8,272.0 L351.6,272.0 L353.4,272.0 L355.2,272.0 L357.0,272.0 L358.8,272.0 L360.6,272.0 L362.4,272.0 L364.2,272.0 L366.0,272.0 L367.8,272.0 L369.6,272.0 L371.4,272.0 L373.2,272.0 L375.0,272.0 L376.8,272.0 L378.6,272.0 L380.4,272.0 L382.2,272.0 L384.0,272.0 L385.8,272.0 L387.6,272.0 L389.4,272.0 L391.2,272.0 L393.0,272.0 L394.8,272.0 L396.6,272.0 L398.4,272.0 L400.2,272.0 L402.0,272.0 L403.8,272.0 L405.6,272.0 L407.4,272.0 L409.2,271.9 L411.0,271.9 L412.8,271.8 L414.6,271.6 L416.4,271.3 L418.2,270.7 L420.0,269.9 L421.8,268.6 L423.6,266.8 L425.4,264.3 L427.2,261.2 L429.0,257.3 L430.8,252.8 L432.6,248.0 L434.4,243.1 L436.2,238.7 L438.0,235.1 L439.8,232.8 L441.6,232.0 L443.4,232.8 L445.2,235.1 L447.0,238.7 L448.8,243.1 L450.6,248.0 L452.4,252.8 L454.2,257.3 L456.0,261.2 L457.8,264.3 L459.6,266.8 L461.4,268.6 L463.2,269.9 L465.0,270.7 L466.8,271.3 L468.6,271.6 L470.4,271.8 L472.2,271.9 L474.0,271.9 L475.8,272.0 L477.6,272.0 L479.4,272.0 L481.2,272.0 L483.0,272.0 L484.8,272.0 L486.6,272.0 L488.4,272.0 L490.2,272.0 L492.0,272.0 L493.8,272.0 L495.6,272.0 L497.4,272.0 L499.2,272.0 L501.0,272.0 L502.8,272.0 L504.6,272.0 L506.4,272.0 L508.2,272.0 L510.0,272.0"/>
<line class="ax" x1="330" y1="272" x2="510" y2="272"/>
<circle class="f2" cx="377.1" cy="272.0" r="3.5"/>
<circle class="f2" cx="476.6" cy="272.0" r="3.5"/>
<circle class="f2" cx="438.0" cy="235.1" r="3.5"/>
<circle class="f2" cx="363.8" cy="272.0" r="3.5"/>
<circle class="f2" cx="379.5" cy="272.0" r="3.5"/>
<circle class="f2" cx="431.2" cy="251.7" r="3.5"/>
<circle class="f2" cx="407.9" cy="272.0" r="3.5"/>
<circle class="f2" cx="406.1" cy="272.0" r="3.5"/>
<circle class="f2" cx="504.1" cy="272.0" r="3.5"/>
<text class="ts tc" x="420" y="288">tốt nhất: 0.92 × đỉnh</text>
<text class="ts" x="322" y="126" transform="rotate(-90 322 126)" text-anchor="middle">y không quan trọng</text>
<text class="ts" x="326" y="256" text-anchor="end">điểm</text>
<text class="t tc" x="285" y="312">siêu tham số quan trọng x →</text>
</svg>
<figcaption>Hình 3. Chín lần thử, hai siêu tham số, chỉ x là quan trọng (điểm số theo x là đường màu xanh lá, có đỉnh gần x = 0.62). Lưới 3 × 3 (trái) chỉ thử ba giá trị của x và cả ba đều trượt khỏi đỉnh: tốt nhất chỉ đạt 0.05 chiều cao đỉnh. Chín lần thử ngẫu nhiên (phải, numpy seed 2) thử chín giá trị x khác nhau, và có một lần rơi gần đỉnh: 0.92. Qua 100,000 lần rút ngẫu nhiên, lần thử tốt nhất trong chín lần thử ngẫu nhiên đạt trung bình 0.64 chiều cao đỉnh.</figcaption>
</figure>

Cũng có một cách gọn gàng để nói cần bao nhiêu lần thử ngẫu nhiên là đủ. Gọi một lần thử là "tốt" nếu nó rơi vào 5% tốt nhất của không gian tìm kiếm (tính theo thể tích, đo trong hệ tọa độ mà bạn dùng để lấy mẫu). Mỗi lần thử ngẫu nhiên là tốt với xác suất $$q = 0.05$$, độc lập với nhau, nên

$$
P(\text{at least one good trial among } n) = 1 - (1 - q)^{n}.
$$

Với $$n = 60$$: $$1 - 0.95^{60} = 0.954$$. Vậy 60 lần thử ngẫu nhiên tìm được một cấu hình thuộc top 5% với xác suất khoảng 95%, bất kể số chiều là bao nhiêu. Grid search không có bảo đảm như vậy: mọi điểm của nó đều có thể trượt khỏi một vùng tốt hẹp, như trong Hình 3. Lập luận này và nhận xét về số chiều hiệu dụng thấp đến từ Bergstra và Bengio, "Random Search for Hyper-Parameter Optimization" (JMLR, 2012).

Có hai cải tiến thường gặp. Các dãy **giả ngẫu nhiên** (quasi-random, chẳng hạn dãy Sobol) rải điểm đều hơn so với các lần rút độc lập mà vẫn giữ được tính chất có nhiều giá trị phân biệt; Tuning Playbook khuyên dùng chúng cho giai đoạn khám phá. **Bayesian optimization** (tối ưu Bayes) khớp một mô hình của điểm số theo siêu tham số (một Gaussian process, hoặc một bộ ước lượng mật độ có cấu trúc cây) với các lần thử đã có, rồi đề xuất lần thử tiếp theo ở nơi có vẻ dễ cải thiện. Nó hữu ích nhất khi mỗi lần thử tốn kém và không gian tìm kiếm nhỏ; còn để khám phá lần đầu một bài toán lạ, tìm kiếm giả ngẫu nhiên đơn giản hơn và dễ phân tích hơn.

## Successive halving {#successive-halving}

Phần lớn các lần thử trong một cuộc tìm kiếm đã lộ rõ là tồi chỉ sau một phần nhỏ quá trình huấn luyện. **Successive halving** (loại dần từng vòng) tận dụng điều đó. Với một hệ số giảm $$\rho$$ (thường là 3) và một ngân sách tối thiểu $$r$$ (số epoch, số bước hoặc số token):

1. Khởi chạy $$n$$ cấu hình, mỗi cấu hình huấn luyện với ngân sách $$r$$.
2. Giữ lại $$1/\rho$$ cấu hình tốt nhất và huấn luyện chúng lâu gấp $$\rho$$ lần.
3. Lặp lại cho đến khi chỉ còn một cấu hình.

Mỗi vòng ("rung") tốn chi phí xấp xỉ như nhau. Với $$n = 81$$, $$\rho = 3$$, $$r = 1$$ epoch, và một lần chạy đầy đủ là 81 epoch:

| vòng | số cấu hình | epoch mỗi cấu hình | chi phí (epoch) |
|---|---|---|---|
| 0 | 81 | 1 | 81 |
| 1 | 27 | 3 | 81 |
| 2 | 9 | 9 | 81 |
| 3 | 3 | 27 | 81 |
| 4 | 1 | 81 | 81 |

Tổng cộng 405 epoch, so với $$81 \times 81 = 6{,}561$$ epoch nếu huấn luyện đầy đủ cả 81 cấu hình, rẻ hơn 16 lần. Tổng quát, với $$\log_\rho n + 1$$ vòng, mỗi vòng tốn $$n r$$, tổng chi phí là $$n r(\log_\rho n + 1)$$ thay vì $$n \cdot r n$$.

Điểm yếu nằm ở giả định rằng thứ hạng sớm dự báo được thứ hạng cuối cùng. Giả định này sai theo những cách có thể đoán trước. Một learning rate lớn hơn thường trông tệ hơn lúc đầu (nhiễu hơn) nhưng tốt hơn về sau. Một cấu hình có warmup dài trông tệ ở vòng đầu tiên. Một cosine schedule đặt cho toàn bộ độ dài huấn luyện mới chỉ giảm chút xíu khi đi được 1/81 quãng đường, nên phép so sánh sớm thực chất là giữa các lần chạy chưa kịp giảm learning rate. **Hyperband** phòng ngừa rủi ro này bằng cách chạy nhiều nhóm (bracket) successive halving với các ngân sách khởi đầu $$r$$ khác nhau. **ASHA** (successive halving bất đồng bộ) loại bỏ thời gian chờ: một cấu hình được đẩy lên vòng sau ngay khi nó lọt vào top $$1/\rho$$ trong số những cấu hình đã hoàn thành vòng hiện tại tính đến lúc đó, nên các worker không bao giờ phải ngồi không chờ những lần chạy chậm. Đây là cách mà phần lớn các thư viện tinh chỉnh trên cluster cài đặt.

## Batch size và learning rate đi cùng nhau {#batch-size-and-learning-rate-move-together}

[[Stochastic Gradient Descent]] đã cho thấy nhiễu dừng của SGD tỷ lệ với $$\eta / b$$. Khi batch size $$b$$ thay đổi, $$\eta$$ tốt nhất cũng thay đổi theo, nên đừng bao giờ đổi cái này mà không tinh chỉnh lại cái kia.

**Co giãn tuyến tính cho SGD.** Thực hiện $$k$$ bước với batch $$b$$ và learning rate $$\eta$$, bắt đầu từ $$\theta_0$$:

$$
\theta_k = \theta_0 - \eta \sum_{j=1}^{k} \hat g_j(\theta_{j-1}).
$$

Nếu gradient thay đổi ít trong $$k$$ bước đó, $$\hat g_j(\theta_{j-1}) \approx \hat g_j(\theta_0)$$, và tổng trên bằng $$k$$ lần gradient trung bình trên $$kb$$ mẫu. Đó chính là một bước với batch $$kb$$ và learning rate $$k\eta$$. Từ đó có **quy tắc co giãn tuyến tính** (linear scaling rule): nhân batch lên $$k$$ lần thì nhân $$\eta$$ lên $$k$$ lần. Goyal và cộng sự đã dùng quy tắc này, cùng 5 epoch warmup, để huấn luyện ResNet-50 trên ImageNet với batch 8,192 mà vẫn đạt accuracy như batch 256. Phép xấp xỉ này sai ở giai đoạn đầu huấn luyện (gradient thay đổi nhanh, vì thế mới cần warmup) và khi $$k\eta$$ vượt qua giới hạn ổn định.

<figure class="nb-fig">
<img src="/assets/img/notebook/hyperparameter-tuning-batch-size-error.png" alt="Biểu đồ đường của lỗi top-1 trên tập validation ImageNet theo kích thước mini-batch trên trục log từ 64 đến 64k. Lỗi giữ ngang quanh 23.5% từ batch 64 đến 8k, rồi tăng lên khoảng 24.8% ở 16k, 27.6% ở 32k và 34% ở 64k, với một dải tô màu rộng dần ở các batch lớn nhất." width="560" loading="lazy">
<figcaption>Hình 4. ResNet-50 trên ImageNet với learning rate co giãn tuyến tính theo batch size (cộng thêm warmup). Lỗi validation đi ngang từ batch 64 đến 8k: quy tắc đúng. Vượt quá 8k, lỗi tăng vọt: từ đây phép xấp xỉ đằng sau quy tắc, và cuối cùng là giới hạn ổn định, không còn đứng vững. Dải tô màu là ±2 độ lệch chuẩn.
<span class="nb-credit">Nguồn: Goyal và cộng sự (2017), <a href="https://arxiv.org/abs/1706.02677">Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour</a>, Fig. 1.</span></figcaption>
</figure>

**Co giãn theo căn bậc hai cho Adam.** Bước của Adam không tăng theo độ lớn gradient, nên lập luận ở trên không áp dụng được. Một heuristic phổ biến thay vào đó giữ cho phương sai của bước cập nhật không đổi: phương sai nhiễu của mini-batch giảm theo $$1/b$$, một bước cập nhật tỷ lệ với $$\eta$$ nhân nhiễu đó có phương sai tỷ lệ với $$\eta^2 / b$$, và giữ đại lượng này cố định cho $$\eta \propto \sqrt{b}$$. Hãy coi nó là điểm xuất phát cho việc tìm kiếm, chứ không phải một định luật.

**Batch size tới hạn.** Không quy tắc nào đúng mãi được. Batch lớn hơn có ích vì lấy trung bình trên nhiều mẫu hơn sẽ bớt nhiễu trong gradient. Khi nhiễu đã nhỏ, lấy trung bình trên nhiều mẫu hơn nữa cho gradient gần như không đổi, và các mẫu thêm vào bị lãng phí.

Sự thay đổi này xảy ra quanh một batch size nhất định, gọi là **thang nhiễu gradient** (gradient noise scale) $$B_{\text{noise}}$$, tại đó nhiễu trong ước lượng gradient lớn xấp xỉ bằng chính gradient. McCandlish và cộng sự ("An Empirical Model of Large-Batch Training") mô hình hóa số bước $$S$$ và số mẫu $$E$$ cần để đạt một mức loss cho trước như sau

$$
S = S_{\min}\Big(1 + \frac{B_{\text{noise}}}{b}\Big), \qquad E = E_{\min}\Big(1 + \frac{b}{B_{\text{noise}}}\Big).
$$

Ở đây $$S_{\min}$$ là số bước nhỏ nhất có thể và $$E_{\min}$$ là số mẫu nhỏ nhất có thể. Giả sử $$B_{\text{noise}} = 1{,}000$$:

| batch $$b$$ | số bước | số mẫu |
|---|---|---|
| 100 | $$11\, S_{\min}$$ | $$1.1\, E_{\min}$$ |
| 1,000 | $$2\, S_{\min}$$ | $$2\, E_{\min}$$ |
| 10,000 | $$1.1\, S_{\min}$$ | $$11\, E_{\min}$$ |

Khi batch size nhỏ hơn nhiều so với $$B_{\text{noise}}$$, gấp đôi $$b$$ giảm gần một nửa số bước mà hầu như không tốn thêm dữ liệu. Khi batch size lớn hơn nhiều, gấp đôi $$b$$ gần như không tiết kiệm được bước nào mà lượng dữ liệu dùng lại tăng gần gấp đôi.

Có thể ước lượng thang nhiễu từ các gradient: $$B_{\text{noise}} = \operatorname{tr}(\Sigma) / \lVert G \rVert^2$$, trong đó $$G$$ là gradient thật và $$\operatorname{tr}(\Sigma)$$ là tổng phương sai của gradient trên từng mẫu đơn lẻ, cộng qua mọi tọa độ. Nó tăng khi loss giảm, đó là một lý do các lần chạy lớn tăng batch size trong quá trình huấn luyện.

<figure class="nb-fig">
<div class="nb-widget" data-widget="sgd" data-config='{"n":40,"lr":0.15,"batch":4,"steps":60}'></div>
<figcaption>Thử xem: batch size 4 với η = 0.15. Gấp đôi batch lên 8 thì độ rung quanh điểm cực tiểu thu nhỏ lại; giờ gấp đôi cả η lên 0.3 thì độ rung trở lại xấp xỉ mức cũ, trong khi tiến độ ban đầu nhanh hơn. Nhiễu phụ thuộc vào η / b, đó là lý do hai đại lượng này phải được tinh chỉnh cùng nhau.</figcaption>
</figure>

**Weight decay cũng gắn với learning rate.** Trong AdamW, bước suy giảm là $$\theta \leftarrow \theta - \eta \lambda \theta$$, nên mỗi bước một trọng số bị co lại theo hệ số $$(1 - \eta\lambda)$$ và quên đi quá khứ của nó sau khoảng $$1/(\eta\lambda)$$ bước. Thay đổi $$\eta$$ khi giữ nguyên $$\lambda$$ cũng làm thay đổi mức chính quy hóa thực tế; hãy để ý đến $$\eta\lambda$$ khi bạn thay đổi một trong hai.

## Chuyển siêu tham số qua các độ rộng {#transferring-hyperparameters-across-width}

Tinh chỉnh trực tiếp một mô hình 7 tỷ tham số là quá đắt. Hy vọng là tinh chỉnh một mô hình đại diện (proxy) nhỏ rồi dùng lại các thiết lập của nó. Với cách tham số hóa tiêu chuẩn (khởi tạo thông thường, một learning rate chung), cách này không hiệu quả: learning rate tốt nhất dịch chuyển khi mô hình rộng ra, nên giá trị tối ưu của mô hình nhỏ lại sai với mô hình lớn.

### Vì sao learning rate tốt nhất dịch chuyển theo độ rộng {#why-the-best-learning-rate-moves-with-width}

Xét một lớp ẩn $$h = W x$$. Mỗi đầu ra $$h_i$$ là một tổng trên $$n$$ đầu vào, trong đó $$n$$ là độ rộng của lớp ngay trước (fan-in), và các phần tử của $$x$$ có độ lớn cỡ 1. Câu hỏi là một lần cập nhật làm $$h_i$$ thay đổi bao nhiêu.

**Một trường hợp nhỏ.** Giả sử $$x = (1, -1, 1, 1)$$, và gradient cho biết $$h_i$$ nên tăng. Với Adam, mỗi trọng số dịch chuyển khoảng $$\eta$$ theo hướng có ích: tăng ở chỗ $$x_j = 1$$, giảm ở chỗ $$x_j = -1$$. Vì vậy mỗi trọng số trong 4 trọng số đều nâng $$h_i$$ lên $$\eta$$, và cộng lại chúng nâng nó lên $$4\eta$$. Với 1,000 đầu vào, cùng kiểu cập nhật đó nâng nó lên $$1{,}000\,\eta$$. Learning rate vẫn vậy, nhưng đầu ra dịch chuyển xa gấp 250 lần.

**Tổng quát.** Gọi $$\delta$$ là sai số truyền ngược về qua backpropagation, khi đó gradient của $$W$$ là tích ngoài $$\delta x^\top$$. Khi gradient nhất quán, bước cập nhật của Adam là $$\Delta W_{ij} \approx -\eta\, \operatorname{sign}(\delta_i x_j)$$. Thay đổi ở đầu ra của lớp là

$$
\Delta h_i = \sum_{j=1}^{n} \Delta W_{ij}\, x_j \approx -\eta\, \operatorname{sign}(\delta_i) \sum_{j=1}^{n} \lvert x_j \rvert \approx -\eta\, \operatorname{sign}(\delta_i)\, n\, \mathbb{E}\lvert x \rvert .
$$

Cả $$n$$ số hạng đều cùng dấu, vì bước cập nhật thẳng hàng với $$x$$. Chúng cộng dồn với nhau, và thay đổi tăng tuyến tính theo độ rộng $$n$$. (Kiểm tra nhanh bằng numpy với $$x \sim \mathcal{N}(0, 1)$$ và $$\eta = 10^{-3}$$ cho $$\lvert \Delta h \rvert$$ = 0.21, 0.80 và 3.3 khi $$n$$ = 256, 1,024 và 4,096, khớp với $$\eta\, n \sqrt{2/\pi}$$.)

**Vì sao phép khởi tạo không gặp vấn đề này.** Trọng số ban đầu có dấu ngẫu nhiên, không liên quan gì đến $$x$$, nên phần lớn các số hạng triệt tiêu nhau và tổng chỉ cỡ $$\sqrt{n}$$. Phép khởi tạo đã bù lại điều đó bằng cách cho trọng số độ lệch chuẩn $$1/\sqrt{n}$$.

Vì vậy với một $$\eta$$ chung, mô hình càng rộng thì bước đi thực tế ở các lớp ẩn càng lớn, và $$\eta$$ tốt nhất phải giảm khi độ rộng tăng.

### Cách μP khắc phục {#the-μp-fix}

**Maximal update parametrisation** (μP, cách tham số hóa cập nhật cực đại; từ Yang và cộng sự, "Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer") co giãn lại từng loại lớp sao cho bước cập nhật của mọi lớp làm thay đổi đầu ra của lớp đó một lượng cỡ 1, không phụ thuộc vào độ rộng. Với Adam, các quy tắc chính là:

- các ma trận trọng số ẩn nhận learning rate tỷ lệ với $$1/n$$ (fan-in của chúng), triệt tiêu thừa số $$n$$ vừa suy ra ở trên;
- logit của lớp đầu ra được nhân với $$1/n$$ thay vì thang $$1/\sqrt{n}$$ thông thường, để logit không bùng nổ khi các đặc trưng ẩn học;
- trọng số và bias của lớp đầu vào giữ learning rate không phụ thuộc độ rộng;
- trong một Transformer có kích thước head $$d_k$$ tăng theo độ rộng, điểm attention là $$q^\top k / d_k$$ thay vì $$q^\top k / \sqrt{d_k}$$, vì query và key sau khi huấn luyện tương quan với nhau, nên tích của chúng tăng tỷ lệ với $$d_k$$.

Với μP, learning rate tối ưu, thang khởi tạo và các thiết lập tương tự giữ gần như cố định khi độ rộng tăng. Công thức ("μTransfer") khi đó là: tinh chỉnh kỹ một mô hình đại diện hẹp, tăng độ rộng lên, và dùng lại các thiết lập. Việc chuyển giao này được thiết kế cho độ rộng. Độ sâu cần thêm điều chỉnh (ví dụ co giãn các nhánh residual), còn những thiết lập gắn với dữ liệu và độ dài huấn luyện, như cường độ chính quy hóa và số bước, thì không tự động chuyển giao được.

## Một quy trình tinh chỉnh {#a-tuning-workflow}

1. **Debug trước.** Một pipeline có bug ([[Debugging Training]]) khiến mọi kết quả tinh chỉnh trở nên vô nghĩa.
2. **Bắt đầu từ một công thức đã công bố** cho một mô hình và tập dữ liệu tương tự, với learning rate, schedule và batch size của nó.
3. **Chạy một range test cho learning rate**, rồi một cuộc tìm kiếm thô trên thang log (3 đến 5 giá trị, cách nhau 3 lần) quanh giá trị mà nó gợi ý. Nếu giá trị tốt nhất nằm ở biên của khoảng, hãy mở rộng khoảng: điểm tối ưu vẫn chưa được kẹp lại.
4. **Tìm kiếm vài siêu tham số tiếp theo** bằng tìm kiếm giả ngẫu nhiên, lấy mẫu learning rate cùng lúc với chúng, và dùng successive halving hoặc early stopping (dừng sớm) với những lần thử rõ ràng vô vọng.
5. **Chỉ tinh chỉnh trên tập validation.** Khi các mẫu đến theo nhóm, hãy chia theo nhóm (bệnh nhân, người dùng hay nguồn, và theo địa điểm nếu mô hình phải hoạt động ở địa điểm mới), không bao giờ chia theo từng mẫu riêng lẻ ([[Train, Validation and Test Sets]]).
6. **Chạy lại cấu hình thắng cuộc với nhiều seed.** Lần thử tốt nhất trong nhiều lần thử luôn trông tốt hơn thực tế (lời nguyền của người thắng cuộc), và một seed của cấu hình thắng cuộc chưa phải là một kết quả. [[Experiments and Statistics]] trình bày cần bao nhiêu seed và so sánh thế nào.
7. **Cho các baseline cùng ngân sách tinh chỉnh** như phương pháp của bạn. Nếu không, phép so sánh sẽ đo công sức bỏ ra, chứ không đo ý tưởng.

Hãy ghi log mọi lần thử, kể cả những lần thất bại. Vẽ điểm số theo từng siêu tham số cho tất cả các lần thử sẽ cho thấy siêu tham số nào quan trọng, điểm tối ưu có nằm trong khoảng đã tìm kiếm không, và vùng tốt bằng phẳng đến đâu.

Hình 5 minh họa phép kiểm tra này cho learning rate trên các lần thử thật: khi các lần thử tốt nhất dồn về một đầu của khoảng, khoảng đó đã quá hẹp.

<figure class="nb-fig">
<img src="/assets/img/notebook/hyperparameter-tuning-search-space-boundaries.png" alt="Hai biểu đồ phân tán của tỷ lệ lỗi validation theo learning rate đỉnh trên trục log, với các lần thử không khả thi là dấu chéo đỏ ở trên cùng, các lần thử khả thi là chấm xanh dương và ba lần thử tốt nhất là ngôi sao xanh lá. Bên trái, learning rate từ 1e-5 đến khoảng 2e-4: lỗi giảm đều từ trái sang phải và ba lần thử tốt nhất nằm ở mép phải. Bên phải, learning rate từ 1e-5 đến 1e-1: lỗi vẽ thành hình chữ U với các lần thử tốt nhất quanh 1.5e-3 đến 3e-3, và các lần chạy trên khoảng 1e-2 phần lớn không khả thi." width="680" loading="lazy">
<figcaption>Hình 5. Lỗi validation theo learning rate đỉnh cho mọi lần thử của một cuộc tìm kiếm. (a) Biên không tốt: lỗi vẫn còn đang giảm ở learning rate lớn nhất đã thử và ba lần thử tốt nhất (xanh lá) nằm ở mép, nên điểm tối ưu chưa được kẹp lại. (b) Biên tốt: sau khi mở rộng khoảng, đường lỗi quay đầu đi lên, các lần thử tốt nhất nằm ở bên trong, và phần lớn các learning rate lớn nhất là không khả thi (dấu chéo đỏ: những lần chạy bị phân kỳ hoặc kết thúc với điểm số rất tệ).
<span class="nb-credit">Nguồn: Godbole, Dahl, Gilmer, Shallue và Nado (2023), <a href="https://github.com/google-research/tuning_playbook">Deep Learning Tuning Playbook</a>, Fig. 1 (hai panel đặt cạnh nhau). CC BY 4.0.</span></figcaption>
</figure>

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn chỉ đủ tài nguyên cho 20 lần thử ngẫu nhiên. Xác suất để ít nhất một lần rơi vào 5% tốt nhất của không gian tìm kiếm là bao nhiêu?</summary>

$$1 - 0.95^{20} \approx 1 - 0.358 = 0.64$$. Muốn đạt 90% thì cần $$0.95^{n} \le 0.1$$, tức là $$n \ge \ln 0.1 / \ln 0.95 \approx 44.9$$, nên phải có 45 lần thử.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đồng nghiệp lấy mẫu learning rate đều trên $$[10^{-5}, 10^{-1}]$$. Cách làm này sai ở đâu?</summary>

Khoảng 90% số lần lấy mẫu rơi vào bậc trên cùng $$[10^{-2}, 10^{-1}]$$, ba bậc bên dưới chia nhau 10% còn lại. Learning rate tác động theo kiểu nhân, nên hãy lấy $$\log_{10} \eta$$ đều trên $$[-5, -1]$$; khi đó mỗi bậc được 25% (xem [Tìm kiếm trên thang log](#search-on-a-log-scale)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Sau một lượt tìm kiếm, learning rate tốt nhất lại đúng là giá trị lớn nhất bạn đã thử. Bạn cần làm gì trước khi báo cáo nó?</summary>

Mở rộng khoảng lên phía trên và tìm lại. Điểm tối ưu chưa được kẹp lại: lỗi có thể vẫn còn giảm khi vượt qua mép, như ở Hình 5(a). Chỉ khi giá trị tốt nhất nằm bên trong khoảng, với các lần thử tệ hơn ở cả hai phía, bạn mới biết cuộc tìm kiếm đã phủ được vùng tốt.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn đang huấn luyện bằng SGD thường với batch 256 và learning rate 0.1, giờ chuyển sang batch 1,024. Nên bắt đầu tìm learning rate mới từ đâu?</summary>

Quanh 0.4, theo quy tắc co giãn tuyến tính (batch nhân 4 thì learning rate nhân 4), kèm warmup vì quy tắc này sai ở đầu quá trình huấn luyện. Với Adam, quy tắc căn bậc hai lại gợi ý chỉ nhân đôi learning rate ($$\sqrt{4} = 2$$). Dù thế nào đây cũng chỉ là điểm xuất phát, và không quy tắc nào còn đúng khi vượt quá batch size tới hạn.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Cùng một số lần thử, vì sao random search thường thắng grid search?</summary>

Thường chỉ vài siêu tham số thực sự quan trọng, và bạn không biết trước là những cái nào. Một lưới $$n$$ lần thử trong $$d$$ chiều chỉ thử $$n^{1/d}$$ giá trị cho mỗi siêu tham số, nên siêu tham số quan trọng có rất ít giá trị khác nhau; random search cho mọi siêu tham số $$n$$ giá trị khác nhau (Hình 3).

</details>

## Tìm hiểu thêm {#learn-more}

- [Google Research, Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook): siêu tham số khảo sát, gây nhiễu và cố định; tìm kiếm giả ngẫu nhiên; cách chọn batch size và số bước huấn luyện.
- [CS231n notes, Neural Networks Part 3](https://cs231n.github.io/neural-networks-3/): phần tối ưu siêu tham số (ưu tiên random search hơn grid search, thang log, tìm kiếm từ thô đến mịn).
- [Deep Learning book](https://www.deeplearningbook.org/), chương 11 "Practical Methodology", mục 11.4 về chọn siêu tham số (tinh chỉnh thủ công, grid search và random search).
- [Goyal et al., Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour](https://arxiv.org/abs/1706.02677): quy tắc co giãn tuyến tính và warmup từ từ.
- Bergstra và Bengio, "Random Search for Hyper-Parameter Optimization" (JMLR 2012): lập luận về số chiều hiệu dụng thấp ủng hộ random search.
- Yang và cộng sự, "Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer" (2022): μP và μTransfer.
