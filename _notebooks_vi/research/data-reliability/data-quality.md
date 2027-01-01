---
title: Data Quality
subtitle: "Chất lượng dữ liệu"
updated: 2027-01-01
order: 1
tags: [data-reliability, data]
aliases: [Data Cleaning, Label Noise, Deduplication, Class Imbalance]
---
> **Vì sao quan trọng?** Một mô hình chỉ tốt được bằng dữ liệu mà nó học từ đó và được chấm điểm trên đó. Dữ liệu trùng lặp thổi phồng điểm test, nhãn sai giới hạn mức accuracy mà bạn đo được, một đặc trưng bị rò rỉ khiến một mô hình vô dụng trông xuất sắc, và một lớp hiếm có thể bị bỏ qua hoàn toàn bởi một mô hình có accuracy 99%. Phần lớn thời gian của một dự án thực tế, trong thị giác máy tính cũng như trong mô hình ngôn ngữ, dành cho việc tìm và sửa những vấn đề này, và các bản sửa đó thường mang lại nhiều hơn một kiến trúc tốt hơn.

**Cần biết trước:** [[Train, Validation and Test Sets]] · [[Evaluation Metrics]] · [[Loss Functions]] · [[Bayes' Theorem]] · [[Experiments and Statistics]]<br>**Đọc tiếp:** [[Distribution Shift]] · [[Calibration and Uncertainty]] · [[Interpretability]]
{: .nb-path}

## Một tập dữ liệu có thể sai ở đâu {#what-can-be-wrong-with-a-dataset}

Một tập dữ liệu là một mẫu gồm các cặp $$(x_i, y_i)$$, được kỳ vọng là đại diện cho những đầu vào mà mô hình sẽ gặp sau này. Có bốn thứ phá vỡ lời hứa đó, và bài này lần lượt xét từng thứ:

1. **Mẫu lặp lại.** Cùng một mẫu xuất hiện nhiều lần, có khi ở cả hai phía của một lần chia tập.
2. **Nhãn sai.** $$y_i$$ không phải nhãn thật của $$x_i$$.
3. **Rò rỉ và lối tắt.** Có thứ gì đó trong $$x_i$$ để lộ nhãn vì một lý do sẽ không còn đúng khi triển khai.
4. **Lớp bị lệch.** Một lớp hiếm đến mức loss và metric gần như không nhìn thấy nó.

Vấn đề thứ năm, khi dữ liệu huấn luyện đến từ một phân phối khác với lúc triển khai, đủ lớn để có bài riêng: [[Distribution Shift]].

Trước khi áp dụng bất kỳ cách sửa nào dưới đây, hãy nhìn vào dữ liệu. Mở năm mươi mẫu ngẫu nhiên cho mỗi lớp, năm mươi mẫu có loss huấn luyện cao nhất, và năm mươi mẫu mà hai mô hình bất đồng với nhau. Đếm những gì bạn thấy. Việc này mất một giờ và tìm ra những vấn đề mà không thống kê nào báo được: ảnh thu nhỏ thay vì ảnh độ phân giải đầy đủ, ảnh toàn là nền, chú thích sai ngôn ngữ, nhãn bị lệch đi một dòng. Bài [[Debugging Training]] cũng bắt đầu từ thói quen này.

## Trùng lặp và gần trùng lặp {#duplicates-and-near-duplicates}

Dữ liệu trùng lặp gây hai loại hại. Bên trong tập huấn luyện, chúng lãng phí tính toán và tăng trọng số cho bất cứ thứ gì bị lặp lại: một mô hình ngôn ngữ được huấn luyện trên một kho văn bản mà một trang văn mẫu xuất hiện mười nghìn lần sẽ học thuộc lòng trang đó. Khi nằm ở cả hai phía của lần chia tập, chúng thổi phồng điểm test, vì mô hình được kiểm tra trên thứ nó đã thấy ([[Train, Validation and Test Sets]] gọi đây là rò rỉ). Khử trùng lặp (deduplication) văn bản web được ghi nhận là làm giảm việc học thuộc nguyên văn và tiết kiệm số bước huấn luyện mà không làm giảm chất lượng (Lee và cộng sự, 2021). Hình 1 cho thấy hiệu ứng học thuộc này.

<figure class="nb-fig">
<img src="/assets/img/notebook/data-quality-duplicates-memorization.png" alt="Biểu đồ cột ngang. Các hàng là nguồn của prompt: train dup, train unique, valid in train, valid unique. Với mỗi nguồn, ba cột cho biết tỉ lệ phần viết tiếp của mô hình ngôn ngữ khớp với phần tiếp theo thật, với các mô hình được huấn luyện trên dữ liệu gốc, trên dữ liệu đã khử trùng lặp bằng NearDup và bằng ExactSubstr. Với train dup, mô hình gốc đạt khoảng 0.40 so với khoảng 0.08 của cả hai mô hình đã khử trùng lặp; với valid in train là khoảng 0.25 so với khoảng 0.06. Với các prompt duy nhất, mọi cột đều gần 0.01." width="520" loading="lazy">
<figcaption>Hình 1. Một mô hình ngôn ngữ tái tạo lại văn bản huấn luyện thường xuyên đến mức nào. Mỗi prompt là 32 token đầu tiên của một tài liệu; một phần viết tiếp được tính là khớp nếu độ tương đồng chỉnh sửa (edit similarity) của nó với phần tiếp theo thật của tài liệu trên 0.8. Với các tài liệu có bản gần trùng lặp trong tập huấn luyện (train dup, và các tài liệu validation có bản sao trong tập train), mô hình huấn luyện trên kho C4 gốc tái tạo khoảng 40% và 25% số tài liệu đó; các mô hình huấn luyện trên phiên bản đã khử trùng lặp chỉ tái tạo khoảng 8% và 6%. Các tài liệu duy nhất gần như không bao giờ bị tái tạo.
<span class="nb-credit">Nguồn: Lee et al. (2021), <a href="https://arxiv.org/abs/2107.06499">Deduplicating Training Data Makes Language Models Better</a>, Fig. 3.</span></figcaption>
</figure>

### Trùng lặp chính xác {#exact-duplicates}

Với trùng lặp chính xác, hãy chuẩn hóa từng mẫu (chuyển về chữ thường, gộp các khoảng trắng, bỏ thẻ định dạng; với ảnh thì giải mã rồi đổi kích thước), tính một hàm băm mật mã như SHA-256 trên chuỗi byte, rồi giữ lại một mẫu cho mỗi giá trị băm. Dùng bảng băm thì việc này có chi phí tuyến tính theo kích thước tập dữ liệu. Bước chuẩn hóa quyết định thế nào là "giống nhau": hai bản sao của một file PNG có metadata khác nhau sẽ có mã băm file khác nhau dù pixel giống hệt.

### Gần trùng lặp {#near-duplicates}

Phần lớn các bản trùng lặp không giống hệt nhau: cùng một bản tin với phần chân trang khác, cùng một tài liệu được quét hai lần, một ảnh bị cắt từ ảnh khác. Với văn bản, việc tìm chúng gồm ba bước.

**Đo mức chồng lấn.** Biểu diễn một tài liệu bằng tập hợp $$A$$ các **shingle** của nó (mọi $$n$$-gram từ, chẳng hạn $$n = 5$$) và đo mức chồng lấn bằng **độ tương đồng Jaccard (Jaccard similarity)**, tức tỉ lệ các shingle chung trên tất cả các shingle có mặt ở ít nhất một trong hai tài liệu:

$$
J(A, B) = \frac{\lvert A \cap B \rvert}{\lvert A \cup B \rvert}.
$$

Ví dụ, hai tài liệu có 100 shingle mỗi bên và chung nhau 80 shingle thì cộng lại có 120 shingle khác nhau, nên $$J = 80/120 = 0.67$$.

Vấn đề nằm ở số cặp: $$10^9$$ tài liệu cho ra $$5 \times 10^{17}$$ cặp. So sánh các tập đầy đủ ngần ấy lần là vô vọng, nên mỗi tài liệu cần một bản tóm tắt ngắn, so sánh được thật nhanh.

**Giữ lại một shingle cho mỗi tài liệu.** Xếp mọi shingle có thể có theo một thứ tự ngẫu nhiên, và với mỗi tài liệu chỉ giữ shingle đứng đầu. Trong thực tế, một hàm băm ngẫu nhiên $$h$$ tạo ra thứ tự này, và tài liệu giữ giá trị băm nhỏ nhất của nó, $$m(A) = \min_{a \in A} h(a)$$. Đó là một **MinHash**.

Bao lâu thì hai tài liệu giữ cùng một shingle? Hãy nhìn 120 shingle của ví dụ trên. Shingle nào cũng có khả năng đứng đầu như nhau. Nếu shingle đứng đầu thuộc 80 shingle chung, cả hai tài liệu đều giữ nó, và chúng trùng nhau. Nếu nó thuộc 40 shingle còn lại, chỉ một tài liệu có nó, và chúng khác nhau. Vậy xác suất trùng nhau là $$80/120$$, đúng bằng $$J$$:

$$
P\big(m(A) = m(B)\big) = \frac{\lvert A \cap B \rvert}{\lvert A \cup B \rvert} = J(A, B).
$$

**Lặp lại nhiều lần.** Một MinHash chỉ trả lời có hoặc không. Với $$k$$ hàm băm độc lập, mỗi tài liệu có $$k$$ giá trị, gọi là **chữ ký** của nó. Tỉ lệ các giá trị trùng nhau trong $$k$$ giá trị là một ước lượng không chệch của $$J$$ với độ lệch chuẩn $$\sqrt{J(1 - J)/k}$$, nên $$k = 100$$ cho sai số khoảng $$\pm 0.05$$.

### Tìm cặp ứng viên bằng cách chia band {#finding-candidate-pairs-with-banding}

Chữ ký làm mỗi phép so sánh trở nên rẻ, nhưng số cặp vẫn quá nhiều. **Locality-sensitive hashing** (LSH, băm nhạy cục bộ) giúp tránh phải so sánh phần lớn các cặp đó. Nó chỉ so sánh hai tài liệu khi một phần nào đó trong chữ ký của chúng giống hệt nhau, và một bảng băm tìm ra các phần giống hệt mà không phải duyệt qua từng cặp.

Lấy các chữ ký gồm 100 giá trị và cắt chúng thành 20 **band**, mỗi band 5 giá trị. Băm mỗi band vào một ô (bucket). Hai tài liệu trở thành một **cặp ứng viên** nếu chúng rơi vào cùng một ô ở ít nhất một band. Với một cặp có độ tương đồng 0.8, khả năng đó là bao nhiêu?

1. Một giá trị trùng nhau với xác suất 0.8.
2. Cả 5 giá trị của một band trùng nhau với xác suất $$0.8^5 = 0.328$$.
3. Vậy một band không khớp với xác suất $$1 - 0.328 = 0.672$$.
4. Cả 20 band đều không khớp với xác suất $$0.672^{20} = 0.0004$$.
5. Vậy cặp này bị bắt với xác suất $$0.9996$$.

Với một cặp có độ tương đồng 0.3, các bước như vậy chỉ cho $$0.047$$. Các cặp giống nhau gần như luôn được so sánh, còn các cặp khác nhau thì hiếm khi.

**Tổng quát**, với $$b$$ band, mỗi band $$r$$ giá trị ($$k = br$$), một cặp có độ tương đồng Jaccard $$s$$ trở thành ứng viên với xác suất

$$
P(\text{candidate}) = 1 - (1 - s^r)^b.
$$

Vẽ theo $$s$$, đây là một đường cong chữ S (Hình 2). Chỗ dốc nhất của nó nằm gần $$s \approx (1/b)^{1/r}$$, ở đây là $$0.55$$, nên $$b$$ và $$r$$ quyết định ngưỡng. Sau đó các ứng viên được kiểm tra chính xác và gom cụm, và mỗi cụm chỉ giữ lại một thành viên.

<figure class="nb-fig">
<svg viewBox="0 0 480 280" width="480" role="img" aria-label="Xác suất để hai tài liệu trở thành cặp ứng viên theo độ tương đồng Jaccard của chúng, với một MinHash và với 20 band, mỗi band 5 hàng">
<line class="grid" x1="60.0" y1="187.5" x2="450.0" y2="187.5"/>
<line class="grid" x1="60.0" y1="135.0" x2="450.0" y2="135.0"/>
<line class="grid" x1="60.0" y1="82.5" x2="450.0" y2="82.5"/>
<line class="grid" x1="60.0" y1="30.0" x2="450.0" y2="30.0"/>
<line class="ax" x1="60" y1="240" x2="450" y2="240"/>
<line class="ax" x1="60" y1="240" x2="60" y2="30"/>
<text class="ts tc" x="60.0" y="256">0</text>
<text class="ts" x="54" y="244.0" text-anchor="end">0</text>
<text class="ts tc" x="157.5" y="256">0.25</text>
<text class="ts" x="54" y="191.5" text-anchor="end">0.25</text>
<text class="ts tc" x="255.0" y="256">0.5</text>
<text class="ts" x="54" y="139.0" text-anchor="end">0.5</text>
<text class="ts tc" x="352.5" y="256">0.75</text>
<text class="ts" x="54" y="86.5" text-anchor="end">0.75</text>
<text class="ts tc" x="450.0" y="256">1</text>
<text class="ts" x="54" y="34.0" text-anchor="end">1</text>
<text class="t tc" x="255.0" y="274">độ tương đồng Jaccard s</text>
<text class="t" x="12" y="20">P(cặp ứng viên)</text>
<path class="cm thick dash" d="M60.0,240.0 L63.9,237.9 L67.8,235.8 L71.7,233.7 L75.6,231.6 L79.5,229.5 L83.4,227.4 L87.3,225.3 L91.2,223.2 L95.1,221.1 L99.0,219.0 L102.9,216.9 L106.8,214.8 L110.7,212.7 L114.6,210.6 L118.5,208.5 L122.4,206.4 L126.3,204.3 L130.2,202.2 L134.1,200.1 L138.0,198.0 L141.9,195.9 L145.8,193.8 L149.7,191.7 L153.6,189.6 L157.5,187.5 L161.4,185.4 L165.3,183.3 L169.2,181.2 L173.1,179.1 L177.0,177.0 L180.9,174.9 L184.8,172.8 L188.7,170.7 L192.6,168.6 L196.5,166.5 L200.4,164.4 L204.3,162.3 L208.2,160.2 L212.1,158.1 L216.0,156.0 L219.9,153.9 L223.8,151.8 L227.7,149.7 L231.6,147.6 L235.5,145.5 L239.4,143.4 L243.3,141.3 L247.2,139.2 L251.1,137.1 L255.0,135.0 L258.9,132.9 L262.8,130.8 L266.7,128.7 L270.6,126.6 L274.5,124.5 L278.4,122.4 L282.3,120.3 L286.2,118.2 L290.1,116.1 L294.0,114.0 L297.9,111.9 L301.8,109.8 L305.7,107.7 L309.6,105.6 L313.5,103.5 L317.4,101.4 L321.3,99.3 L325.2,97.2 L329.1,95.1 L333.0,93.0 L336.9,90.9 L340.8,88.8 L344.7,86.7 L348.6,84.6 L352.5,82.5 L356.4,80.4 L360.3,78.3 L364.2,76.2 L368.1,74.1 L372.0,72.0 L375.9,69.9 L379.8,67.8 L383.7,65.7 L387.6,63.6 L391.5,61.5 L395.4,59.4 L399.3,57.3 L403.2,55.2 L407.1,53.1 L411.0,51.0 L414.9,48.9 L418.8,46.8 L422.7,44.7 L426.6,42.6 L430.5,40.5 L434.4,38.4 L438.3,36.3 L442.2,34.2 L446.1,32.1 L450.0,30.0"/>
<path class="c1 thick" d="M60.0,240.0 L63.9,240.0 L67.8,240.0 L71.7,240.0 L75.6,240.0 L79.5,240.0 L83.4,240.0 L87.3,240.0 L91.2,240.0 L95.1,240.0 L99.0,240.0 L102.9,239.9 L106.8,239.9 L110.7,239.8 L114.6,239.8 L118.5,239.7 L122.4,239.6 L126.3,239.4 L130.2,239.2 L134.1,239.0 L138.0,238.7 L141.9,238.3 L145.8,237.8 L149.7,237.3 L153.6,236.7 L157.5,235.9 L161.4,235.1 L165.3,234.1 L169.2,232.9 L173.1,231.6 L177.0,230.0 L180.9,228.3 L184.8,226.3 L188.7,224.2 L192.6,221.7 L196.5,219.0 L200.4,216.0 L204.3,212.7 L208.2,209.1 L212.1,205.2 L216.0,200.9 L219.9,196.3 L223.8,191.4 L227.7,186.2 L231.6,180.6 L235.5,174.7 L239.4,168.5 L243.3,162.0 L247.2,155.3 L251.1,148.4 L255.0,141.3 L258.9,134.1 L262.8,126.7 L266.7,119.4 L270.6,112.0 L274.5,104.8 L278.4,97.6 L282.3,90.7 L286.2,84.0 L290.1,77.6 L294.0,71.6 L297.9,66.0 L301.8,60.7 L305.7,56.0 L309.6,51.7 L313.5,47.8 L317.4,44.5 L321.3,41.5 L325.2,39.1 L329.1,37.0 L333.0,35.3 L336.9,33.9 L340.8,32.8 L344.7,32.0 L348.6,31.4 L352.5,30.9 L356.4,30.6 L360.3,30.4 L364.2,30.2 L368.1,30.1 L372.0,30.1 L375.9,30.0 L379.8,30.0 L383.7,30.0 L387.6,30.0 L391.5,30.0 L395.4,30.0 L399.3,30.0 L403.2,30.0 L407.1,30.0 L411.0,30.0 L414.9,30.0 L418.8,30.0 L422.7,30.0 L426.6,30.0 L430.5,30.0 L434.4,30.0 L438.3,30.0 L442.2,30.0 L446.1,30.0 L450.0,30.0"/>
<line class="c2 dash" x1="274.2" y1="240" x2="274.2" y2="30"/>
<text class="ts" x="279.2" y="44">ngưỡng ≈ 0.55</text>
<text class="t" x="305.8" y="139.2">một MinHash: P = s</text>
<text class="t" x="83.4" y="59.4">b = 20 band × r = 5</text>
<circle class="f1" cx="372.0" cy="30.1" r="4"/>
<circle class="f1" cx="177.0" cy="230.0" r="4"/>
<text class="ts" x="185.0" y="238.1">0.047</text>
<text class="ts" x="378.0" y="46.0">0.9996</text>
</svg>
<figcaption>Hình 2. Một MinHash đơn lẻ trùng khớp với xác suất bằng đúng độ tương đồng Jaccard (nét đứt). Chia 100 hàm băm thành 20 band, mỗi band 5 giá trị, biến đường thẳng đó thành một đường cong chữ S dốc: các cặp có độ tương đồng trên khoảng 0.7 gần như luôn được so sánh, các cặp dưới 0.3 thì gần như không bao giờ.</figcaption>
</figure>

### Ảnh và embedding {#images-and-embeddings}

Với ảnh, **perceptual hash** (băm một phiên bản ảnh rất nhỏ, đã làm mờ và chuyển sang ảnh xám) bắt được các bản mã hóa lại và đổi kích thước. Với ảnh bị cắt, xoay hay đổi màu, hãy dùng [[Embeddings]] từ một encoder đã pretrain và gắn cờ các cặp có [[Cosine Similarity]] vượt một ngưỡng, kèm một chỉ mục láng giềng gần nhất xấp xỉ (approximate nearest-neighbour index) để tránh chi phí bậc hai. Trong một số bộ dữ liệu, bản gần trùng lặp là chuyện tự nhiên: nhiều khung hình đến từ cùng một video, một người dùng tải lên cả loạt ảnh gần như giống hệt nhau, một bệnh nhân có nhiều lần chụp, và một ảnh rất lớn khi cắt thành các ô cho ra hàng nghìn mảnh có liên quan với nhau. Khi đó cách sửa không phải là xóa mà là **gom nhóm**: mọi dữ liệu từ cùng một nguồn (video, người dùng, bệnh nhân) phải nằm trong cùng một phần của lần chia tập ([[Multiple Instance Learning]] cũng nhấn mạnh điều này cho các ô của cùng một ảnh lớn).

## Nhãn sai {#wrong-labels}

### Nhiễu nhãn đến từ đâu {#where-label-noise-comes-from}

Nhãn do con người hoặc các pipeline tạo ra, và cả hai đều mắc lỗi: người gán nhãn mệt mỏi, người làm crowdsourcing đoán bừa, nhãn được trích từ các báo cáo bằng biểu thức chính quy, hoặc bản thân nhiệm vụ thật sự mơ hồ. Ở nhiều nhiệm vụ, chính các chuyên gia cũng bất đồng (phân độ một khối u, đánh giá một bài nhận xét mỉa mai là tích cực hay không, quyết định một bài đăng có độc hại không), nên "nhãn" chỉ là cách đọc của một người gán nhãn đối với một ca ranh giới. Gọi đúng tên loại nhiễu sẽ có ích:

- nhiễu **đối xứng (symmetric)** lật một nhãn sang bất kỳ lớp nào khác với xác suất như nhau;
- nhiễu **phụ thuộc lớp (class-conditional)** phụ thuộc vào lớp thật (lành tính hay bị gọi nhầm là ác tính, chiều ngược lại thì hiếm);
- nhiễu **phụ thuộc mẫu (instance-dependent)** phụ thuộc vào đầu vào (các ca khó, nằm ở ranh giới bị gán nhãn sai thường hơn). Đây là loại thực tế nhất và cũng khó sửa nhất.

### Nhiễu làm gì với các xác suất học được {#what-noise-does-to-the-learned-probabilities}

Lấy các nhãn nhị phân và lật mỗi nhãn với xác suất $$\varepsilon = 0.1$$, bất kể đầu vào là gì. Xét 100 mẫu trông giống nhau, trong đó 90 mẫu có nhãn thật là 1.

- Trong 90 nhãn thật là 1, có 81 nhãn được giữ nguyên và 9 nhãn thành 0.
- Trong 10 nhãn thật là 0, có 1 nhãn thành 1.

Vậy giờ 82 trên 100 mẫu mang nhãn 1. Một mô hình học hoàn hảo các nhãn này sẽ nói 0.82, trong khi câu trả lời đúng là 0.9.

**Tổng quát**, gọi $$p(x) = P(y = 1 \mid x)$$ là xác suất theo nhãn sạch và $$\tilde p(x)$$ là xác suất theo nhãn nhiễu. Một nhãn nhiễu bằng 1 hoặc vì nhãn thật là 1 và được giữ nguyên, hoặc vì nhãn thật là 0 và bị lật:

$$
\tilde p(x) = (1 - \varepsilon)\, p(x) + \varepsilon\, \big(1 - p(x)\big)
$$

$$
= \varepsilon + (1 - 2\varepsilon)\, p(x).
$$

Với $$\varepsilon = 0.1$$, ta được:

| $$p$$ sạch | 0.1 | 0.5 | 0.6 | 0.9 |
|---|---|---|---|---|
| $$\tilde p$$ nhiễu | 0.18 | 0.5 | 0.58 | 0.82 |

**Các quyết định vẫn đúng.** Với mọi $$\varepsilon < 0.5$$, giá trị trên 0.5 vẫn ở trên và giá trị dưới 0.5 vẫn ở dưới. Vậy một mô hình học hoàn hảo các xác suất bị nhiễu vẫn đưa ra quyết định đúng: nhiễu đối xứng không làm dịch ranh giới quyết định Bayes.

**Các xác suất thì không.** Chúng bị ép vào khoảng $$[\varepsilon, 1 - \varepsilon]$$, điều này quan trọng với [[Calibration and Uncertainty|hiệu chuẩn]].

**Mô hình thật còn học thuộc.** Tất cả những điều trên giả định một mô hình học được chính xác các xác suất bị nhiễu. Với một tập huấn luyện hữu hạn, nhiễu làm tăng phương sai, và một mạng linh hoạt sẽ **học thuộc** các nhãn sai. Mạng sâu có thể khớp cả những nhãn hoàn toàn ngẫu nhiên (Zhang và cộng sự, 2017). Nhưng chúng học trước những quy luật đơn giản mà nhiều mẫu cùng có (Arpit và cộng sự, 2017), nên các mẫu nhiễu được học muộn trong quá trình huấn luyện, sau các mẫu sạch. Đó là lý do early stopping dựa trên một tập validation sạch là một cách phòng vệ rẻ, và vì sao các mẫu có loss cao dai dẳng là những ứng viên tốt để gán nhãn lại.

Hình 3 cho thấy thí nghiệm về học thuộc này.

<figure class="nb-fig">
<img src="/assets/img/notebook/data-quality-random-labels.png" alt="Ba đồ thị đường cho CIFAR-10. Trái: loss huấn luyện trung bình theo số nghìn bước cho nhãn thật, pixel bị xáo trộn, pixel ngẫu nhiên, đầu vào Gauss và nhãn ngẫu nhiên; mọi đường đều về không, nhãn thật sau khoảng 5 nghìn bước và nhãn ngẫu nhiên về sau cùng, khoảng 15 nghìn bước. Giữa: thời gian để overfit theo mức hỏng nhãn từ 0 đến 1 cho Inception, AlexNet và một MLP; nó tăng theo mức hỏng nhãn, với Inception từ 1 lên khoảng 3.6. Phải: sai số test theo mức hỏng nhãn; nó bắt đầu trong khoảng 0.13 đến 0.5 khi không có nhãn hỏng, tùy mô hình, và tăng lên 0.9, mức ngẫu nhiên được đánh dấu bằng đường nét đứt màu đỏ." width="680" loading="lazy">
<figcaption>Hình 3. Mạng nơ-ron khớp cả nhiễu. (a) Loss huấn luyện trên CIFAR-10 vẫn về không ngay cả với nhãn ngẫu nhiên hay pixel ngẫu nhiên; chỉ là mất nhiều thời gian hơn. (b) Thời gian để khớp tập huấn luyện tăng theo tỉ lệ nhãn bị hỏng, tới khoảng 3.6 lần. (c) Sai số test tăng đều theo mức hỏng nhãn, tới mức ngẫu nhiên (đường nét đứt màu đỏ) khi mọi nhãn đều ngẫu nhiên. Nhãn sai bị học thuộc, chứ không bị trung bình hóa cho mất đi.
<span class="nb-credit">Nguồn: Zhang, Bengio, Hardt, Recht and Vinyals (2017), <a href="https://arxiv.org/abs/1611.03530">Understanding Deep Learning Requires Rethinking Generalization</a>, Fig. 1.</span></figcaption>
</figure>

### Nhãn test bị nhiễu giới hạn những gì bạn đo được {#noisy-test-labels-cap-what-you-can-measure}

Nhiễu trong tập test còn tệ hơn, vì nó làm hỏng chính phép đo. Với nhãn nhị phân bị lật với tỉ lệ $$\varepsilon$$, một mô hình có accuracy thật $$a$$ được chấm là đúng khi nó đúng và nhãn được giữ nguyên, hoặc khi nó sai và nhãn bị lật:

$$
a_{\text{measured}} = a (1 - \varepsilon) + (1 - a)\, \varepsilon.
$$

Với $$\varepsilon = 0.05$$: một mô hình hoàn hảo đạt $$0.95$$; một mô hình có accuracy thật $$0.95$$ đạt $$0.95 \cdot 0.95 + 0.05 \cdot 0.05 = 0.905$$; mô hình có $$0.97$$ đạt $$0.923$$. Khoảng cách thật 2 điểm co lại còn $$2(1 - 2\varepsilon) = 1.8$$ điểm, nên một cải thiện thật trông nhỏ hơn và khó tách khỏi nhiễu do seed hơn ([[Experiments and Statistics]]). Nhiễu phụ thuộc mẫu thậm chí có thể đảo ngược thứ hạng: một mô hình trùng với những lỗi có hệ thống của người gán nhãn lại được thưởng vì những lỗi đó. Chuyện này có thật: Northcutt, Athalye và Mueller (2021) ước tính trung bình ít nhất 3.3% nhãn test bị sai trong mười benchmark phổ biến, và ít nhất 6% trong tập validation của ImageNet. Xét riêng những ảnh đã được họ sửa nhãn, khi chuyển từ nhãn gốc sang nhãn đã sửa, mô hình đứng đầu trong 34 mô hình ImageNet tụt xuống hạng 29, còn mô hình đứng cuối, ResNet-18, lên hạng nhất. Tính trên toàn bộ tập test thì thứ hạng hầu như không đổi, vì những ảnh như vậy không nhiều. Với một benchmark quan trọng, hãy để nhiều chuyên gia gán nhãn tập test rồi phân xử, và báo cáo mức đồng thuận giữa những người gán nhãn như mức trần.

### Tìm và xử lý nhãn nhiễu {#finding-and-handling-noisy-labels}

Ba công cụ thực tế, xếp theo chi phí:

- **Nhìn vào chỗ bất đồng.** Huấn luyện với cross-validation, thu xác suất dự đoán out-of-fold của từng mẫu, rồi xem lại những mẫu mà mô hình tự tin bất đồng với nhãn. *Confident learning* (Northcutt và cộng sự) hình thức hóa cách làm này: ước lượng phân phối đồng thời của nhãn nhiễu và nhãn thật từ các xác suất out-of-fold, rồi xếp hạng các lỗi bị nghi ngờ. Xem lại vài trăm mẫu đứng đầu thường tìm ra lỗi thật trong các benchmark công khai.
- **Làm mềm mục tiêu.** Label smoothing (huấn luyện hướng tới $$1 - \epsilon$$ cho lớp được gán và rải $$\epsilon$$ cho các lớp còn lại) và các loss bị chặn giúp vài nhãn sai không chi phối gradient; cross-entropy thông thường tăng không giới hạn khi xác suất dự đoán cho một nhãn sai tiến về 0 ([[Loss Functions]]).
- **Thu thập nhãn tốt hơn.** Nhiều người gán nhãn cho mỗi mẫu, kèm bỏ phiếu theo đa số hoặc một mô hình xác suất về độ tin cậy của từng người gán nhãn; với các ca mơ hồ, hãy giữ nhãn mềm (tỉ lệ phiếu) làm mục tiêu.

## Rò rỉ và lối tắt {#leakage-and-shortcuts}

Bài [[Train, Validation and Test Sets]] đã nói về rò rỉ qua tiền xử lý, qua dữ liệu trùng lặp, qua thời gian và qua nhóm. Có một vấn đề liên quan vẫn tồn tại ngay cả khi chia tập đúng: một **lối tắt (shortcut)**, tức một đặc trưng dự đoán được nhãn trong dữ liệu đã thu thập vì một lý do chẳng liên quan gì đến nhiệm vụ. Ví dụ: máy chụp X-quang của một bệnh viện, khi bệnh viện đó đóng góp phần lớn ca dương tính; một watermark bản quyền xuất hiện trên nhiều ảnh của một lớp; một cây thước kẻ xuất hiện chủ yếu trong ảnh chụp các tổn thương da đáng ngờ; hay đường dẫn file chứa luôn tên lớp. Một mô hình được huấn luyện và kiểm tra trên cùng một bộ dữ liệu thiên lệch sẽ đạt điểm cao rồi thất bại ngay khi mối tương quan đó bị phá vỡ.

Để tìm lối tắt, hãy hỏi: còn thứ gì khác dự đoán được nhãn? Huấn luyện một mô hình nhỏ chỉ dùng metadata (nguồn, thiết bị, ngày tháng, kích thước ảnh) để dự đoán nhãn; nếu nó tốt hơn hẳn mức ngẫu nhiên, mô hình chính cũng có thể khai thác cùng tín hiệu đó. Phân tầng metric test theo các biến đó: một AUC 0.95 mà lại là 0.99 ở nguồn có nhiều ca dương tính và 0.70 ở nơi khác là một lối tắt, không phải một bộ phân loại. Các công cụ [[Interpretability]] như heatmap hữu ích nhất chính ở đây, để dò xem mô hình đang nhìn vào đâu. Và phép thử mạnh nhất là kiểm tra bên ngoài: dữ liệu từ một nguồn không hề đóng góp vào việc huấn luyện ([[Distribution Shift]]).

## Mất cân bằng lớp {#class-imbalance}

Với 1% mẫu dương, luôn dự đoán "âm" đã cho accuracy 99%, và cross-entropy loss bị chi phối bởi 99% mẫu âm dễ. Mất cân bằng lớp là vấn đề của **loss**, của **ngưỡng quyết định** và của **metric**, và mỗi thứ có cách sửa riêng.

### Đánh lại trọng số và lấy mẫu lại {#reweighting-and-resampling}

Lấy 1,000 giao dịch, trong đó 10 giao dịch là gian lận. Trong loss trung bình, 990 giao dịch bình thường chiếm 99% trọng số, nên mô hình chủ yếu học từ chúng. Có hai cách sửa đơn giản, tính trung bình thì cho tác dụng như nhau: nhân loss của mỗi ca gian lận với 99 (**đánh trọng số**), hoặc cho mô hình xem mỗi ca gian lận 99 lần (lấy mẫu lặp, **oversampling**). Cách nào thì 10 ca gian lận giờ cũng có sức nặng bằng 990 ca bình thường.

**Tổng quát**, gọi $$\pi_c$$ là tần suất của lớp $$c$$ và $$w_c$$ là trọng số nhân vào loss của nó. Khi đó loss kỳ vọng là

$$
\mathbb{E}_{(x, y)}\big[w_y\, \ell(x, y)\big] = \sum_c \pi_c\, w_c\, \mathbb{E}\big[\ell(x, c) \mid y = c\big].
$$

Vế phải là loss dưới một phân phối huấn luyện có tỉ lệ các lớp là $$\pi_c w_c$$ (sau khi chuẩn hóa). Với $$w_c \propto 1/\pi_c$$, mọi lớp đóng góp như nhau.

Các lựa chọn khác nhau ở tác dụng phụ:

- **Oversampling** lặp lại các mẫu hiếm, có nguy cơ overfitting trên chúng.
- **Undersampling** bỏ bớt các mẫu phổ biến, tức là lãng phí dữ liệu.
- **Đánh trọng số** giữ mọi mẫu nhưng làm gradient nhiễu hơn.

**Tác dụng có thể phai dần.** Khi một mạng lớn đã phân loại đúng mọi mẫu huấn luyện, các trọng số không còn thay đổi điểm cực tiểu được bao nhiêu, nên tác dụng của đánh trọng số phai dần khi huấn luyện tiếp tục (Byrd và Lipton, 2019). Oversampling cũng sẽ phai dần như vậy, vì lặp lại một mẫu chính là tăng trọng số cho loss của nó. Early stopping và weight decay giữ lại được một phần tác dụng. Undersampling lớp phổ biến thì vẫn giữ được tác dụng đó, vì khi đó mạng nhìn thấy dữ liệu khác hẳn.

### Cân bằng lại làm gì với các xác suất {#what-rebalancing-does-to-the-probabilities}

Một mô hình huấn luyện trên dữ liệu đã cân bằng lại học sai tần suất của các lớp, nên các xác suất của nó cần được hiệu chỉnh trước khi dùng.

Giả sử một bộ lọc spam được huấn luyện trên dữ liệu có một nửa spam, một nửa thư bình thường, và nó cho ra $$0.7$$ với một email. Trong hộp thư thật chỉ có 10% thư là spam. Xác suất thật là bao nhiêu?

1. Từ dữ liệu huấn luyện sang hộp thư thật, spam giảm từ 50% xuống 10%, nên nhân xác suất của nó với $$0.1/0.5 = 0.2$$. Ta được $$0.7 \cdot 0.2 = 0.14$$.
2. Thư bình thường tăng từ 50% lên 90%, nên nhân với $$0.9/0.5 = 1.8$$. Ta được $$0.3 \cdot 1.8 = 0.54$$.
3. Hai con số phải có tổng bằng 1 trở lại, nên chia cho tổng của chúng:

$$
\frac{0.14}{0.14 + 0.54} = 0.21.
$$

Cùng một điểm số nhưng có nghĩa là khả năng 21%, chứ không phải 70%, với điều kiện con số 0.7 đã được hiệu chuẩn trên dữ liệu cân bằng.

**Tổng quát.** Theo [[Bayes' Theorem]], $$p(y \mid x) \propto p(x \mid y)\, \pi(y)$$, trong đó $$\pi(y)$$ là tần suất của lớp, hay xác suất tiên nghiệm. Email của mỗi lớp trông như thế nào, $$p(x \mid y)$$, là như nhau ở cả hai nơi; chỉ có tiên nghiệm thay đổi. Vậy một mô hình được huấn luyện dưới tiên nghiệm $$\pi_{\text{train}}$$ có thể được hiệu chỉnh về tiên nghiệm lúc triển khai $$\pi_{\text{test}}$$ bằng

$$
p_{\text{test}}(y \mid x) \propto p_{\text{train}}(y \mid x)\, \frac{\pi_{\text{test}}(y)}{\pi_{\text{train}}(y)}.
$$

Tính theo logit thì đây chỉ là cộng thêm $$\log \pi_{\text{test}}(y) - \log \pi_{\text{train}}(y)$$ vào điểm của mỗi lớp (ý tưởng đằng sau **logit adjustment**).

### Dời ngưỡng {#threshold-moving}

Với một quyết định nhị phân, ngưỡng nên đến từ chi phí, chứ không phải từ 0.5. Nếu một ca âm tính giả (false negative) tốn $$c_{\text{FN}}$$ và một ca dương tính giả (false positive) tốn $$c_{\text{FP}}$$, thì dự đoán dương cho một đầu vào có xác suất đã hiệu chuẩn $$p$$ có chi phí kỳ vọng $$(1 - p)\, c_{\text{FP}}$$, còn dự đoán âm tốn $$p\, c_{\text{FN}}$$. Hãy dự đoán dương khi

$$
(1 - p)\, c_{\text{FP}} < p\, c_{\text{FN}} \iff p > \frac{c_{\text{FP}}}{c_{\text{FP}} + c_{\text{FN}}}.
$$

Nếu bỏ sót một ca ung thư tệ gấp 10 lần một báo động nhầm, ngưỡng là $$1/11 \approx 0.09$$. Cách này chỉ đúng nếu các xác suất đã được hiệu chuẩn theo tỉ lệ thật lúc triển khai, điều gắn mất cân bằng lớp với [[Calibration and Uncertainty]]. Trong thực tế, ngưỡng thường được chọn trên dữ liệu validation để đạt một độ nhạy (sensitivity) yêu cầu, chẳng hạn recall 95%, rồi được cố định trước khi test.

### Focal loss {#focal-loss}

**Focal loss** (Lin và cộng sự, 2017) nhân cross-entropy của mỗi mẫu với một hệ số tùy theo mô hình đang dự đoán mẫu đó kém đến đâu. Với $$p_t$$ là xác suất dự đoán cho lớp đúng,

$$
\mathrm{FL}(p_t) = -(1 - p_t)^{\gamma} \log p_t .
$$

Với $$\gamma = 2$$, loss của một mẫu dễ ở $$p_t = 0.9$$ bị nhân với $$0.01$$, còn một mẫu khó ở $$p_t = 0.1$$ được nhân với $$0.81$$. Số lượng khổng lồ các mẫu âm dễ (nền trong phát hiện vật thể, giao dịch hợp lệ trong phát hiện gian lận) không còn chi phối gradient nữa, mà không phải bỏ đi dữ liệu nào. Nó cũng làm thay đổi các xác suất học được, nên hãy hiệu chuẩn lại sau đó.

<figure class="nb-fig">
<img src="/assets/img/notebook/data-quality-focal-loss.png" alt="Đồ thị đường của loss theo xác suất của lớp đúng, từ 0 đến 1, với gamma bằng 0, 0.5, 1, 2 và 5. Mọi đường đều bắt đầu cao ở gần xác suất 0 và giảm về 0 tại xác suất 1; đường có gamma lớn hơn nằm thấp hơn và về gần không sớm hơn. Một dấu ngoặc đánh dấu các xác suất từ 0.6 đến 1 là các mẫu đã được phân loại tốt." width="480" loading="lazy">
<figcaption>Hình 4. Focal loss theo xác suất dự đoán của lớp đúng. γ = 0 là cross-entropy thông thường. Khi γ tăng, loss của các mẫu đã được phân loại tốt (p<sub>t</sub> trên khoảng 0.6) bị đẩy về gần không, trong khi các mẫu khó ở gần p<sub>t</sub> = 0 vẫn giữ phần lớn loss của chúng.
<span class="nb-credit">Nguồn: Lin, Goyal, Girshick, He and Dollár (2017), <a href="https://arxiv.org/abs/1708.02002">Focal Loss for Dense Object Detection</a>, Fig. 1.</span></figcaption>
</figure>

### Đánh giá bằng metric nhìn thấy lớp hiếm {#evaluate-with-metrics-that-see-the-rare-class}

Đừng bao giờ cân bằng lại tập test: nó phải phản ánh tỉ lệ thật lúc triển khai, vì precision phụ thuộc vào tỉ lệ đó ([[Evaluation Metrics]]). Hãy báo cáo recall theo từng lớp, balanced accuracy hoặc macro-F1, đường cong precision-recall, và các khoảng tin cậy phản ánh việc có ít mẫu dương đến mức nào: với 30 mẫu test dương tính, một recall đo được là 0.9 có khoảng tin cậy 95% vào khoảng $$\pm 0.11$$ (xấp xỉ chuẩn, $$1.96 \sqrt{0.9 \cdot 0.1 / 30}$$).

## Ghi chép lại về dữ liệu {#writing-the-data-down}

Mọi vấn đề trên đều dễ phát hiện hơn khi tập dữ liệu được ghi chép đầy đủ. **Datasheets for datasets** (Gebru và cộng sự) đề xuất một bộ câu hỏi chuẩn: vì sao dữ liệu được thu thập, ai thu thập, từ quần thể nào, được gán nhãn thế nào và bởi bao nhiêu người, những gì đã bị loại bỏ, các thiên lệch đã biết và mục đích sử dụng dự kiến. **Model cards** (Mitchell và cộng sự) làm điều tương tự cho một mô hình đã huấn luyện, bao gồm kết quả chia theo nhóm con và theo cơ sở. Trong thực tế, một data card ngắn cho mỗi phiên bản tập dữ liệu nên ghi lại: nguồn của mỗi phần chia và đơn vị dùng để chia (người dùng hay bệnh nhân, không phải từng ảnh riêng lẻ), phương pháp và ngưỡng khử trùng lặp, nguồn nhãn và mức đồng thuận giữa những người gán nhãn nếu có, số mẫu mỗi lớp theo từng phần chia và từng cơ sở, và một mã băm của danh sách file để "tập test" vẫn mang cùng một nghĩa sau sáu tháng. Hãy quản lý phiên bản dữ liệu như quản lý code; phần lớn các kết quả không tái lập được đều bắt nguồn từ một tập dữ liệu bị âm thầm thay đổi.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Nhãn nhị phân của tập test bị lật ngẫu nhiên với tỉ lệ $$\varepsilon = 0.1$$. Bạn sẽ đo được accuracy bao nhiêu cho một mô hình có accuracy thật là $$0.92$$?</summary>

$$a_{\text{measured}} = a(1 - \varepsilon) + (1 - a)\,\varepsilon$$ $$= 0.92 \cdot 0.9 + 0.08 \cdot 0.1$$ $$= 0.828 + 0.008 = 0.836$$. Ngay cả một mô hình hoàn hảo cũng chỉ đạt $$0.9$$, và khoảng cách giữa các mô hình bị thu hẹp theo hệ số $$1 - 2\varepsilon = 0.8$$ ([Nhãn test bị nhiễu giới hạn những gì bạn đo được](#noisy-test-labels-cap-what-you-can-measure)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một bộ phân loại huấn luyện trên dữ liệu chỉ có 1% mẫu dương đạt accuracy 99% trên tập test có cùng tỉ lệ đó. Con số này nói lên điều gì?</summary>

Gần như không gì cả: luôn đoán "âm tính" cũng được đúng 99%. Hãy xem recall của từng lớp, balanced accuracy hoặc macro-F1 và đường cong precision-recall, trên một tập test giữ nguyên tỉ lệ thật.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bộ phân loại ảnh của bạn đạt điểm cao vượt xa các kết quả đã công bố trên tập test chia ngẫu nhiên, nhưng lại kém hẳn trên ảnh thu sau đó từ người dùng mới. Bạn kiểm tra gì trước tiên?</summary>

Rò rỉ qua cách chia tập. Tìm các bản trùng lặp và gần trùng lặp giữa tập huấn luyện và tập test, và xem cùng một người dùng, một video hay một nguồn nào đó có xuất hiện ở cả hai phía không; dữ liệu như vậy phải được gom vào cùng một phần. Sau đó phân tầng điểm số theo nguồn và thử một mô hình chỉ dùng metadata để loại trừ lối tắt ([Rò rỉ và lối tắt](#leakage-and-shortcuts)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bỏ sót một ca dương tốn gấp bốn lần một lần báo động nhầm, và xác suất của bạn đã được hiệu chuẩn theo tỉ lệ lúc triển khai. Từ xác suất nào trở lên thì nên đoán dương?</summary>

Đoán dương khi $$p > c_{\text{FP}} / (c_{\text{FP}} + c_{\text{FN}}) = 1/(1 + 4) = 0.2$$, chứ không phải 0.5 ([Dời ngưỡng](#threshold-moving)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao early stopping trên một tập validation sạch là cách phòng vệ rẻ trước nhãn huấn luyện bị sai?</summary>

Mạng học các mẫu sạch, nhất quán trước, và chỉ học thuộc các nhãn sai về sau, vì chúng mâu thuẫn với phần còn lại của dữ liệu. Dừng lại khi loss trên tập validation sạch thôi giảm sẽ chặn mô hình trước khi phần lớn việc học thuộc đó xảy ra, còn những mẫu có loss mãi cao là ứng viên tốt để gán nhãn lại.

</details>

## Tìm hiểu thêm {#learn-more}

- Lee et al., [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499): khử trùng lặp chính xác và bằng MinHash ở quy mô web, và tác động của nó lên việc học thuộc.
- Northcutt, Jiang and Chuang, [Confident Learning: Estimating Uncertainty in Dataset Labels](https://arxiv.org/abs/1911.00068): tìm lỗi nhãn từ các dự đoán out-of-fold. Northcutt, Athalye and Mueller, [Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks](https://arxiv.org/abs/2103.14749), áp dụng cách này cho mười tập test phổ biến.
- Zhang et al., [Understanding deep learning requires rethinking generalization](https://arxiv.org/abs/1611.03530): mạng nơ-ron khớp được cả nhãn ngẫu nhiên. Arpit et al., [A Closer Look at Memorization in Deep Networks](https://arxiv.org/abs/1706.05394): chúng học các quy luật đơn giản trước.
- Lin et al., [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002): focal loss và vấn đề mất cân bằng lớp trong phát hiện vật thể.
- Gebru et al., [Datasheets for Datasets](https://arxiv.org/abs/1803.09010) và Mitchell et al., [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993).
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): các bài giảng về dữ liệu (lọc và khử trùng lặp các kho văn bản dùng để pretrain).
