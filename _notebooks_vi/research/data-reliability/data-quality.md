---
title: Data Quality
subtitle: "Chất lượng dữ liệu"
updated: 2027-01-02
order: 1
tags: [data-reliability, data]
aliases: [Data Cleaning, Label Noise, Deduplication, Class Imbalance]
---
> **Vì sao quan trọng?** Một mô hình chỉ tốt được bằng dữ liệu mà nó học và dữ liệu dùng để chấm điểm nó. Nếu một mẫu nằm ở cả tập huấn luyện lẫn tập test, điểm test sẽ cao hơn thực tế. Nếu một số nhãn test bị sai, ngay cả một mô hình hoàn hảo cũng không thể đạt accuracy 100%. Một đặc trưng bị **rò rỉ**, tức là vô tình để lộ đáp án, khiến một mô hình vô dụng trông xuất sắc. Và nếu chỉ có 1% số mẫu là mẫu dương, một mô hình không tìm ra mẫu dương nào vẫn có accuracy 99%. Phần lớn thời gian của một dự án thực tế, trong thị giác máy tính cũng như trong mô hình ngôn ngữ, dành cho việc tìm và sửa những vấn đề này, và sửa được chúng thường cải thiện kết quả nhiều hơn là đổi sang một kiến trúc tốt hơn.

**Cần biết trước:** [[Train, Validation and Test Sets]] · [[Evaluation Metrics]] · [[Loss Functions]] · [[Bayes' Theorem]] · [[Experiments and Statistics]]<br>**Đọc tiếp:** [[Distribution Shift]] · [[Calibration and Uncertainty]] · [[Interpretability]]
{: .nb-path}

## Một tập dữ liệu có thể sai ở đâu {#what-can-be-wrong-with-a-dataset}

Một tập dữ liệu là một danh sách các mẫu $$(x_i, y_i)$$. Ở đây $$x_i$$ là đầu vào của mẫu thứ $$i$$, chẳng hạn một bức ảnh, còn $$y_i$$ là nhãn của nó, chẳng hạn "mèo". Các mẫu này được kỳ vọng là đại diện cho những đầu vào mà mô hình sẽ gặp sau này. Có bốn thứ có thể sai, và bài này lần lượt xét từng thứ:

1. **Mẫu lặp lại.** Cùng một mẫu xuất hiện nhiều lần, có khi ở cả tập huấn luyện lẫn tập test.
2. **Nhãn sai.** $$y_i$$ không phải nhãn thật của $$x_i$$.
3. **Rò rỉ và lối tắt.** Có thứ gì đó trong $$x_i$$ để lộ nhãn vì một lý do sẽ không còn đúng khi **triển khai** (deployment), tức khi mô hình được dùng thật. Ví dụ là một watermark chỉ có trên ảnh của một lớp.
4. **Lớp bị lệch.** Một lớp hiếm đến mức dự đoán sai trên nó hầu như không làm thay đổi loss hay accuracy.

Vấn đề thứ năm, khi dữ liệu huấn luyện đến từ một phân phối khác với lúc triển khai, đủ lớn để có bài riêng: [[Distribution Shift]].

Trước khi áp dụng bất kỳ cách sửa nào dưới đây, hãy nhìn vào dữ liệu. Mở năm mươi mẫu ngẫu nhiên cho mỗi lớp, năm mươi mẫu có loss huấn luyện cao nhất, và năm mươi mẫu mà hai mô hình khác nhau đưa ra hai câu trả lời khác nhau. Đếm những gì bạn thấy. Việc này mất khoảng một giờ và tìm ra những vấn đề mà giá trị trung bình hay số mẫu mỗi lớp không cho thấy: ảnh thu nhỏ thay vì ảnh độ phân giải đầy đủ, ảnh toàn là nền, chú thích sai ngôn ngữ, hoặc nhãn bị lệch đi một dòng, khiến mỗi ảnh mang nhãn của ảnh bên cạnh. Bài [[Debugging Training]] cũng bắt đầu bằng việc nhìn vào dữ liệu.

## Trùng lặp và gần trùng lặp {#duplicates-and-near-duplicates}

Dữ liệu trùng lặp gây hai loại hại. Bên trong tập huấn luyện, chúng lãng phí tính toán, và một văn bản xuất hiện mười nghìn lần sẽ được tính mười nghìn lần trong loss. Nếu một trang văn mẫu, chẳng hạn thông báo về cookie, bị lặp lại nhiều đến thế, mô hình ngôn ngữ sẽ học thuộc lòng nó. Nếu bản sao của một mẫu huấn luyện nằm trong tập test, điểm test sẽ cao hơn thực tế, vì mô hình được kiểm tra trên thứ nó đã thấy ([[Train, Validation and Test Sets]] gọi đây là rò rỉ). Lee và cộng sự (2021) đã loại các bản trùng lặp khỏi văn bản web, việc này gọi là **khử trùng lặp** (deduplication). Mô hình của họ chép lại nguyên văn văn bản huấn luyện ít hơn hẳn. Chúng cũng cần ít bước huấn luyện hơn mà vẫn dự đoán văn bản mới tốt như trước. Hình 1 cho thấy tác dụng lên việc học thuộc.

<figure class="nb-fig">
<img src="/assets/img/notebook/data-quality-duplicates-memorization.png" alt="Biểu đồ cột ngang. Các hàng là nguồn của prompt: train dup, train unique, valid in train, valid unique. Với mỗi nguồn, ba cột cho biết tỉ lệ phần viết tiếp của mô hình ngôn ngữ khớp với phần tiếp theo thật, với các mô hình được huấn luyện trên dữ liệu gốc, trên dữ liệu đã khử trùng lặp bằng NearDup và bằng ExactSubstr. Với train dup, mô hình gốc đạt khoảng 0.40 so với khoảng 0.08 của cả hai mô hình đã khử trùng lặp; với valid in train là khoảng 0.25 so với khoảng 0.06. Với các prompt duy nhất, mọi cột đều gần 0.01." width="520" loading="lazy">
<figcaption>Hình 1. Một mô hình ngôn ngữ tái tạo lại văn bản huấn luyện thường xuyên đến mức nào. Mô hình nhận 32 token đầu tiên (từ hoặc mẩu từ) của một tài liệu rồi viết tiếp. Phần viết tiếp được tính là khớp nếu độ tương đồng chỉnh sửa (edit similarity) của nó với phần thật trên 0.8. Độ tương đồng này bằng 1 khi hai văn bản giống hệt nhau và giảm dần theo mỗi token phải thêm, xóa hay sửa. Một mô hình được huấn luyện trên C4 gốc, một kho lớn các trang web. Với hai mô hình còn lại, dữ liệu được khử trùng lặp trước, hoặc bỏ cả tài liệu gần giống nhau (NearDup), hoặc bỏ các đoạn dài lặp lại y nguyên (ExactSubstr). Với các tài liệu huấn luyện có bản gần trùng lặp trong tập huấn luyện (train dup), mô hình gốc tái tạo khoảng 40%, còn với các tài liệu validation có bản sao trong tập huấn luyện (valid in train) là khoảng 25%. Các mô hình huấn luyện trên dữ liệu đã khử trùng lặp chỉ tái tạo khoảng 8% và 6%. Các tài liệu không có bản gần trùng lặp (unique) gần như không bao giờ bị tái tạo.
<span class="nb-credit">Nguồn: Lee et al. (2021), <a href="https://arxiv.org/abs/2107.06499">Deduplicating Training Data Makes Language Models Better</a>, Fig. 3.</span></figcaption>
</figure>

### Trùng lặp chính xác {#exact-duplicates}

Các bản trùng lặp chính xác được tìm qua ba bước. Trước hết, chuẩn hóa từng mẫu để những khác biệt không quan trọng biến mất: với văn bản, chuyển hết về chữ thường, gộp nhiều khoảng trắng thành một và bỏ các thẻ định dạng; với ảnh, giải mã file thành pixel rồi đổi kích thước. Sau đó tính **mã băm** (hash) của kết quả, chẳng hạn bằng SHA-256. Đó là một mã ngắn được tính từ chuỗi byte. Cùng một chuỗi byte luôn cho cùng một mã, còn các chuỗi byte khác nhau trên thực tế không bao giờ trùng mã. Cuối cùng, giữ lại một mẫu cho mỗi mã. Mỗi mã chỉ cần tra một lần trong bảng các mã đã gặp, nên dữ liệu nhiều gấp đôi cũng chỉ mất khoảng gấp đôi thời gian.

Bước chuẩn hóa quyết định thế nào là "giống nhau". Hai bản sao của một ảnh PNG có pixel giống hệt nhưng ngày tháng lưu trong file khác nhau sẽ có mã băm khác nhau nếu bạn băm file, và cùng một mã băm nếu bạn băm các pixel đã giải mã.

### Gần trùng lặp {#near-duplicates}

Phần lớn các bản trùng lặp không giống hệt nhau: cùng một bản tin với phần chân trang khác, cùng một tài liệu được quét hai lần, một ảnh bị cắt từ ảnh khác. Với văn bản, việc tìm chúng gồm ba bước.

**Đo mức chồng lấn.** Cắt một tài liệu thành mọi đoạn gồm $$n$$ từ liên tiếp, chẳng hạn $$n = 5$$. Các đoạn chồng lên nhau này được gọi là **shingle**: từ 1 đến từ 5 là shingle thứ nhất, từ 2 đến từ 6 là shingle thứ hai, và cứ thế. Gọi $$A$$ là tập hợp các shingle của một tài liệu và $$B$$ là của một tài liệu khác. Mức chồng lấn được đo bằng **độ tương đồng Jaccard (Jaccard similarity)** $$J$$, tức số shingle chung chia cho số shingle khác nhau có trong cả hai tài liệu gộp lại:

$$
J(A, B) = \frac{\lvert A \cap B \rvert}{\lvert A \cup B \rvert}.
$$

Ở đây $$A \cap B$$ là tập các shingle có trong cả hai tài liệu, $$A \cup B$$ là tập các shingle có trong ít nhất một tài liệu, còn hai gạch đứng đếm số phần tử của một tập. Giả sử hai tài liệu có 100 shingle mỗi bên và chung nhau 80 shingle. Gộp lại, chúng có $$100 + 100 - 80 = 120$$ shingle khác nhau, vì các shingle chung chỉ được đếm một lần. Vậy $$J = 80/120 = 0.67$$.

Vấn đề nằm ở số cặp. Với $$10^9$$ tài liệu, mỗi tài liệu ghép được với khoảng $$10^9$$ tài liệu khác, và như vậy mỗi cặp bị đếm hai lần, nên có $$10^9 \cdot 10^9 / 2 = 5 \times 10^{17}$$ cặp. So sánh các tập shingle đầy đủ ngần ấy lần sẽ mất quá nhiều thời gian. Vì vậy, trước hết mỗi tài liệu cần một bản tóm tắt ngắn, so sánh được thật nhanh.

**Giữ lại một shingle cho mỗi tài liệu.** Xếp mọi shingle có thể có theo một thứ tự ngẫu nhiên, và với mỗi tài liệu chỉ giữ shingle đứng đầu. Trong thực tế, không ai viết ra thứ tự này. Một hàm băm $$h$$ được chọn ngẫu nhiên biến mỗi shingle $$a$$ thành một con số $$h(a)$$ trông như ngẫu nhiên, và sắp xếp theo con số đó cho ta thứ tự. Shingle đứng đầu là shingle có con số nhỏ nhất, nên tài liệu giữ lại $$m(A) = \min_{a \in A} h(a)$$, giá trị nhỏ nhất của $$h(a)$$ trên mọi shingle $$a$$ của nó. Con số này là **MinHash** của tài liệu.

Khả năng hai tài liệu giữ cùng một shingle là bao nhiêu? Lấy lại hai tài liệu ở trên, với 120 shingle khác nhau, trong đó 80 shingle là chung. Thứ tự là ngẫu nhiên, nên shingle nào trong 120 shingle này cũng có khả năng đứng đầu như nhau. Nếu shingle đứng đầu thuộc 80 shingle chung, cả hai tài liệu đều giữ nó, và chúng trùng nhau. Nếu nó thuộc 40 shingle còn lại, chỉ một tài liệu có nó, và chúng khác nhau. Vậy xác suất trùng nhau là $$80/120$$, đúng bằng $$J$$. Ký hiệu $$P$$ là xác suất, ta viết:

$$
P\big(m(A) = m(B)\big) = \frac{\lvert A \cap B \rvert}{\lvert A \cup B \rvert} = J(A, B).
$$

**Lặp lại nhiều lần.** Một MinHash chỉ trả lời có hoặc không. Với $$k$$ hàm băm độc lập, mỗi tài liệu có $$k$$ giá trị, gọi là **chữ ký** của nó. Tỉ lệ các giá trị trùng nhau trong $$k$$ giá trị là một ước lượng của $$J$$. Nếu 67 trên 100 giá trị trùng nhau, ước lượng là 0.67. Tính trung bình thì ước lượng này đúng, và sai số điển hình của nó, tức độ lệch chuẩn, là $$\sqrt{J(1 - J)/k}$$. Với $$J = 0.67$$ và $$k = 100$$, con số này là $$\sqrt{0.67 \cdot 0.33 / 100} = 0.047$$, tức khoảng $$\pm 0.05$$.

### Tìm cặp ứng viên bằng cách chia band {#finding-candidate-pairs-with-banding}

Chữ ký làm mỗi phép so sánh trở nên rẻ, nhưng số cặp vẫn quá nhiều. **Locality-sensitive hashing** (LSH, băm nhạy cục bộ) giúp tránh phải so sánh phần lớn các cặp đó. Nó chỉ so sánh hai tài liệu khi một phần nào đó trong chữ ký của chúng giống hệt nhau. Có thể tìm ra các phần giống hệt mà không phải duyệt qua từng cặp: xếp các tài liệu vào những ô (bucket) theo phần đó, rồi chỉ nhìn bên trong từng ô.

Lấy các chữ ký gồm 100 giá trị và cắt chúng thành 20 **band**, mỗi band 5 giá trị. Với mỗi band, mọi tài liệu có cùng 5 giá trị ở đó được xếp vào cùng một ô. Hai tài liệu trở thành một **cặp ứng viên**, tức một cặp đáng so sánh, nếu chúng nằm chung ô ở ít nhất một band. Với hai tài liệu có độ tương đồng Jaccard là 0.8, khả năng đó là bao nhiêu?

1. Một giá trị trùng nhau với xác suất 0.8, vì xác suất trùng của một MinHash bằng đúng độ tương đồng Jaccard.
2. Cả 5 giá trị của một band trùng nhau với xác suất $$0.8^5 = 0.328$$.
3. Vậy một band không khớp với xác suất $$1 - 0.328 = 0.672$$.
4. Cả 20 band đều không khớp với xác suất $$0.672^{20} = 0.0004$$.
5. Vậy có ít nhất một band khớp, và cặp này được tìm ra, với xác suất $$1 - 0.0004 = 0.9996$$.

Với một cặp có độ tương đồng 0.3, các bước như vậy cho $$1 - (1 - 0.3^5)^{20} = 1 - 0.9976^{20}$$, chỉ bằng $$0.047$$. Vậy các cặp giống nhau gần như luôn được so sánh, còn các cặp khác nhau thì hiếm khi.

**Tổng quát**, với $$b$$ band, mỗi band $$r$$ giá trị ($$k = br$$), một cặp có độ tương đồng Jaccard $$s$$ trở thành ứng viên với xác suất

$$
P(\text{candidate}) = 1 - (1 - s^r)^b.
$$

Vẽ theo $$s$$, đây là một đường cong hình chữ S (Hình 2). Nó dốc nhất ở gần $$s \approx (1/b)^{1/r}$$. Với 20 band, mỗi band 5 giá trị, ta có $$(1/20)^{1/5} = 0.55$$. Độ tương đồng này đóng vai trò một ngưỡng: các cặp nằm cao hơn hẳn được so sánh, các cặp nằm thấp hơn hẳn bị bỏ qua. Bạn dời ngưỡng này bằng cách chọn $$b$$ và $$r$$. Sau đó các cặp ứng viên được kiểm tra bằng cách tính độ tương đồng Jaccard thật của chúng. Các tài liệu nối với nhau qua những cặp được xác nhận tạo thành một nhóm, và mỗi nhóm chỉ giữ lại một tài liệu.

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
<figcaption>Hình 2. Một MinHash đơn lẻ trùng khớp với xác suất bằng đúng độ tương đồng Jaccard (nét đứt). Chia 100 hàm băm thành 20 band, mỗi band 5 giá trị, biến đường thẳng đó thành một đường cong chữ S dốc: các cặp có độ tương đồng trên 0.7 được so sánh trong hơn 97% số trường hợp, các cặp dưới 0.3 thì chưa đến 5%.</figcaption>
</figure>

### Ảnh và embedding {#images-and-embeddings}

Với SHA-256, chỉ cần một pixel thay đổi là mã khác hoàn toàn. **Perceptual hash** thì được tính từ một phiên bản rất nhỏ, đã làm mờ và chuyển sang xám của ảnh, nên một bản sao được lưu lại hay đổi kích thước vẫn có mã giống hoặc gần giống. Việc cắt, xoay hay đổi màu làm thay đổi cả phiên bản rất nhỏ đó. Trong những trường hợp này, hãy dùng [[Embeddings]]: một mạng đã được huấn luyện trên nhiều ảnh biến mỗi ảnh thành một vector, và các ảnh giống nhau có vector gần nhau. Gắn cờ các cặp có [[Cosine Similarity]] vượt một ngưỡng do bạn chọn (giá trị này bằng 1 khi hai vector cùng hướng). Để ở đây cũng không phải so sánh mọi cặp, hãy dùng một chỉ mục láng giềng gần nhất xấp xỉ (approximate nearest-neighbour index), một cấu trúc dữ liệu tìm nhanh được phần lớn các vector gần nhất.

Trong một số bộ dữ liệu, bản gần trùng lặp là chuyện tự nhiên: nhiều khung hình đến từ cùng một video, một người dùng tải lên cả loạt ảnh gần như giống hệt nhau, một bệnh nhân có nhiều lần chụp, và một ảnh rất lớn khi cắt thành các ô vuông nhỏ cho ra hàng nghìn mảnh có liên quan với nhau. Khi đó cách sửa không phải là xóa mà là **gom nhóm**: mọi dữ liệu từ cùng một nguồn (video, người dùng, bệnh nhân) phải nằm trong cùng một phần, tức là hoặc tất cả ở tập huấn luyện, hoặc tất cả ở tập test ([[Multiple Instance Learning]] cũng nhấn mạnh điều này cho các ô của cùng một ảnh lớn).

## Nhãn sai {#wrong-labels}

### Nhiễu nhãn đến từ đâu {#where-label-noise-comes-from}

Nhãn do con người hoặc các chương trình tạo ra, và cả hai đều mắc lỗi. Người gán nhãn có lúc mệt, và có người đoán bừa. Một chương trình tìm từ "viêm phổi" trong các báo cáo y khoa cũng sẽ tìm thấy câu "không có dấu hiệu viêm phổi". Và đôi khi bản thân nhiệm vụ đã mơ hồ. Ở nhiều nhiệm vụ, chính các chuyên gia cũng bất đồng (phân độ một khối u, đánh giá một bài nhận xét mỉa mai là tích cực hay không, quyết định một bài đăng có độc hại không), nên khi đó "nhãn" chỉ là ý kiến của một người gán nhãn về một ca không rõ ràng. Các nhãn sai được gọi là **nhiễu nhãn** (label noise). Nó ảnh hưởng đến mô hình thế nào là tùy loại nhiễu:

- nhiễu **đối xứng (symmetric)** lật một nhãn sang bất kỳ lớp nào khác với xác suất như nhau, như khi ai đó bấm nhầm phím;
- nhiễu **phụ thuộc lớp (class-conditional)** phụ thuộc vào lớp thật (chẳng hạn khối u lành tính hay bị gán nhầm là ác tính, còn chiều ngược lại thì hiếm);
- nhiễu **phụ thuộc mẫu (instance-dependent)** phụ thuộc vào đầu vào (một số 7 bị nhòe dễ bị gán nhãn sai hơn một số 7 rõ nét). Đây là loại thực tế nhất, và cũng khó sửa nhất, vì tỉ lệ lỗi ở mỗi đầu vào một khác.

### Nhiễu làm gì với các xác suất học được {#what-noise-does-to-the-learned-probabilities}

Lấy các nhãn chỉ nhận giá trị 0 hoặc 1 và lật mỗi nhãn với xác suất $$\varepsilon = 0.1$$, bất kể đầu vào là gì. Chữ Hy Lạp $$\varepsilon$$ (epsilon) là **tỉ lệ nhiễu**. Xét 100 mẫu trông giống nhau, trong đó 90 mẫu có nhãn thật là 1.

- Trong 90 nhãn thật là 1, trung bình 10% bị lật: 9 nhãn thành 0, còn 81 nhãn được giữ nguyên.
- Trong 10 nhãn thật là 0, cũng 10% bị lật: một nhãn trong số đó thành 1.

Vậy giờ $$81 + 1 = 82$$ trên 100 mẫu mang nhãn 1. Một mô hình học hoàn hảo các nhãn này sẽ cho một mẫu như vậy xác suất 0.82 để thuộc lớp 1, trong khi câu trả lời đúng là $$90/100 = 0.9$$.

**Tổng quát**, gọi $$p(x) = P(y = 1 \mid x)$$ là xác suất để nhãn thật bằng 1 với một đầu vào trông như $$x$$ (ở trên là 0.9), và $$\tilde p(x)$$ là xác suất để nhãn nhiễu bằng 1 (ở trên là 0.82). Một nhãn nhiễu bằng 1 hoặc vì nhãn thật là 1 và được giữ nguyên, với xác suất $$1 - \varepsilon$$, hoặc vì nhãn thật là 0 và bị lật, với xác suất $$\varepsilon$$:

$$
\tilde p(x) = (1 - \varepsilon)\, p(x) + \varepsilon\, \big(1 - p(x)\big)
$$

$$
= \varepsilon + (1 - 2\varepsilon)\, p(x).
$$

Với $$\varepsilon = 0.1$$, công thức trở thành $$\tilde p = 0.1 + 0.8\,p$$. Với $$p = 0.9$$, ta lại được $$0.1 + 0.72 = 0.82$$, và với một số giá trị khác:

| $$p$$ sạch | 0.1 | 0.5 | 0.6 | 0.9 |
|---|---|---|---|---|
| $$\tilde p$$ nhiễu | 0.18 | 0.5 | 0.58 | 0.82 |

**Các quyết định vẫn đúng.** Giả sử mô hình trả lời 1 khi xác suất của nó trên 0.5. Trong bảng, 0.5 vẫn là 0.5, 0.6 và 0.9 vẫn nằm trên, còn 0.1 vẫn nằm dưới. Điều này đúng với mọi $$\varepsilon < 0.5$$. Vậy một mô hình học hoàn hảo các xác suất bị nhiễu vẫn đưa ra quyết định đúng. Nói theo thuật ngữ, nhiễu đối xứng không làm dịch **ranh giới quyết định Bayes**, tức chỗ mà bộ phân loại tốt nhất có thể chuyển từ câu trả lời này sang câu trả lời kia.

**Các xác suất thì không.** Chúng bị ép vào khoảng từ $$\varepsilon$$ đến $$1 - \varepsilon$$, ở đây là 0.1 đến 0.9, nên mô hình không bao giờ chắc chắn được đến mức đáng lẽ phải có. Điều này quan trọng khi bạn dùng chính các xác suất và cần một sự kiện được cho 0.9 xảy ra đúng 90% số lần ([[Calibration and Uncertainty|hiệu chuẩn]]).

**Mô hình thật còn học thuộc.** Tất cả những điều trên giả định một mô hình học được chính xác các xác suất bị nhiễu. Tập huấn luyện thật thì có hạn, nên kết quả phụ thuộc vào việc những nhãn nào tình cờ bị lật. Và một mạng có nhiều tham số sẽ **học thuộc** từng nhãn sai một. Mạng sâu có thể khớp cả những nhãn hoàn toàn ngẫu nhiên (Zhang và cộng sự, 2017). Nhưng chúng học trước những quy luật đơn giản mà nhiều mẫu cùng có (Arpit và cộng sự, 2017), và một nhãn sai thì không khớp với các quy luật đó. Vì vậy các mẫu bị gán nhãn sai được học muộn trong quá trình huấn luyện, sau các mẫu sạch. Đó là lý do early stopping là một cách phòng vệ rẻ: bạn dừng huấn luyện khi loss trên một tập validation có nhãn sạch thôi giảm. Đó cũng là lý do những mẫu có loss mãi cao là những mẫu đầu tiên nên kiểm tra xem nhãn có sai không.

Hình 3 cho thấy thí nghiệm với nhãn ngẫu nhiên.

<figure class="nb-fig">
<img src="/assets/img/notebook/data-quality-random-labels.png" alt="Ba đồ thị đường cho CIFAR-10. Trái: loss huấn luyện trung bình theo số nghìn bước cho nhãn thật, pixel bị xáo trộn, pixel ngẫu nhiên, đầu vào Gauss và nhãn ngẫu nhiên; mọi đường đều về không, nhãn thật sau khoảng 5 nghìn bước và nhãn ngẫu nhiên về sau cùng, khoảng 15 nghìn bước. Giữa: thời gian để overfit theo mức hỏng nhãn từ 0 đến 1 cho Inception, AlexNet và một MLP; nó tăng theo mức hỏng nhãn, với Inception từ 1 lên khoảng 3.6. Phải: sai số test theo mức hỏng nhãn; nó bắt đầu trong khoảng 0.13 đến 0.5 khi không có nhãn hỏng, tùy mô hình, và tăng lên 0.9, mức ngẫu nhiên được đánh dấu bằng đường nét đứt màu đỏ." width="680" loading="lazy">
<figcaption>Hình 3. Mạng nơ-ron khớp cả nhiễu. CIFAR-10 là một tập ảnh nhỏ gồm mười lớp. (a) Loss huấn luyện vẫn về không ngay cả khi mọi nhãn bị thay bằng nhãn ngẫu nhiên, hay mọi ảnh bị thay bằng các pixel ngẫu nhiên; chỉ là mất nhiều thời gian hơn. (b) Càng nhiều nhãn bị thay thì càng lâu mới khớp được tập huấn luyện, lâu nhất là khoảng 3.6 lần so với nhãn thật. (c) Sai số test tăng theo tỉ lệ nhãn bị thay. Khi mọi nhãn đều ngẫu nhiên, nó lên tới 0.9 (đường nét đứt màu đỏ), bằng sai số khi đoán bừa một trong mười lớp. Vậy các mạng học thuộc nhãn sai và dự đoán kém hơn trên ảnh mới.
<span class="nb-credit">Nguồn: Zhang, Bengio, Hardt, Recht and Vinyals (2017), <a href="https://arxiv.org/abs/1611.03530">Understanding Deep Learning Requires Rethinking Generalization</a>, Fig. 1.</span></figcaption>
</figure>

### Nhãn test bị nhiễu giới hạn những gì bạn đo được {#noisy-test-labels-cap-what-you-can-measure}

Nhiễu trong tập test còn tệ hơn, vì nó làm hỏng chính phép đo. Với nhãn nhị phân bị lật với tỉ lệ $$\varepsilon$$, một mô hình có accuracy thật $$a$$ được chấm là đúng trong hai trường hợp: nó đúng và nhãn được giữ nguyên (số hạng thứ nhất dưới đây), hoặc nó sai và nhãn bị lật, nên hai cái sai trùng nhau (số hạng thứ hai):

$$
a_{\text{measured}} = a (1 - \varepsilon) + (1 - a)\, \varepsilon.
$$

Với $$\varepsilon = 0.05$$: một mô hình hoàn hảo đạt $$0.95$$; một mô hình có accuracy thật $$0.95$$ đạt $$0.95 \cdot 0.95 + 0.05 \cdot 0.05 = 0.905$$; mô hình có $$0.97$$ đạt $$0.97 \cdot 0.95 + 0.03 \cdot 0.05 = 0.923$$. Khoảng cách thật 2 điểm phần trăm co lại còn $$2(1 - 2\varepsilon) = 2 \cdot 0.9 = 1.8$$ điểm. Vì vậy một cải thiện thật trông nhỏ hơn, và khó phân biệt hơn với những chênh lệch chỉ do đổi seed ngẫu nhiên ([[Experiments and Statistics]]). Nhiễu phụ thuộc mẫu thậm chí có thể đảo ngược thứ hạng. Nếu người gán nhãn cứ lặp lại cùng một lỗi, một mô hình cũng mắc lỗi đó sẽ được chấm là đúng, còn một mô hình trả lời đúng lại bị chấm là sai. Chuyện này có thật: Northcutt, Athalye và Mueller (2021) ước tính trung bình ít nhất 3.3% nhãn test bị sai trong mười benchmark phổ biến, và ít nhất 6% trong tập validation của ImageNet. Xét riêng những ảnh đã được họ sửa nhãn, khi chuyển từ nhãn gốc sang nhãn đã sửa, mô hình đứng đầu trong 34 mô hình ImageNet tụt xuống hạng 29, còn mô hình đứng cuối, ResNet-18 (một mạng nhỏ gồm 18 lớp), lên hạng nhất. Tính trên toàn bộ tập test thì thứ hạng hầu như không đổi, vì những ảnh như vậy không nhiều. Với một benchmark quan trọng, hãy để nhiều chuyên gia gán nhãn tập test rồi bàn bạc những ca họ bất đồng cho đến khi chốt được một nhãn. Cũng hãy báo cáo các chuyên gia đồng ý với nhau thường xuyên đến đâu: điểm số cao hơn mức đó không nói lên nhiều điều, vì chính các chuyên gia còn chưa thống nhất thế nào là đúng.

### Tìm và xử lý nhãn nhiễu {#finding-and-handling-noisy-labels}

Ba công cụ thực tế, từ rẻ nhất đến đắt nhất:

- **Nhìn vào chỗ bất đồng.** Chia dữ liệu thành nhiều phần, chẳng hạn năm phần, rồi dự đoán mỗi phần bằng một mô hình được huấn luyện trên bốn phần kia (cross-validation). Các dự đoán này gọi là **out-of-fold**: mô hình dự đoán một mẫu chưa từng thấy mẫu đó, nên không thể đã học thuộc nhãn của nó. Sau đó xem lại những mẫu mà mô hình tự tin nhưng bất đồng với nhãn. *Confident learning* (Northcutt và cộng sự) biến cách làm này thành một phương pháp. Từ các xác suất out-of-fold, nó ước lượng mỗi lớp thật bị gán từng nhãn thường xuyên đến đâu, rồi xếp hạng các mẫu theo khả năng nhãn bị sai. Xem lại vài trăm mẫu đứng đầu thường tìm ra lỗi thật trong các benchmark công khai.
- **Làm mềm mục tiêu.** Cross-entropy thông thường là $$-\log p$$, trong đó $$p$$ là xác suất dự đoán cho nhãn được gán. Nếu nhãn đó sai, một mô hình tốt cho nó một $$p$$ nhỏ, và loss trở nên lớn: 4.6 khi $$p = 0.01$$, 9.2 khi $$p = 0.0001$$, và không có giới hạn trên ([[Loss Functions]]). Khi đó vài nhãn sai có thể chi phối gradient. **Label smoothing** đòi hỏi ít chắc chắn hơn. Nó huấn luyện hướng tới $$1 - \epsilon$$ cho lớp được gán và rải $$\epsilon$$ cho các lớp còn lại, trong đó $$\epsilon$$ là một số nhỏ do bạn chọn, chẳng hạn 0.1 (không phải tỉ lệ nhiễu ở trên). **Các loss bị chặn** có một giá trị lớn nhất, nên không mẫu nào có thể tính nhiều hơn mức đó.
- **Thu thập nhãn tốt hơn.** Cho nhiều người gán nhãn mỗi mẫu rồi lấy theo đa số, hoặc dùng một mô hình thống kê cho những người thường gán đúng trọng số lớn hơn. Với các ca mơ hồ, hãy huấn luyện trên tỉ lệ phiếu: nếu 3 trên 5 người nói "độc hại", mục tiêu là 0.6. Đó gọi là **nhãn mềm** (soft label).

## Rò rỉ và lối tắt {#leakage-and-shortcuts}

Bài [[Train, Validation and Test Sets]] đã nói về rò rỉ qua tiền xử lý, qua dữ liệu trùng lặp, qua thời gian và qua nhóm. Có một vấn đề liên quan vẫn tồn tại ngay cả khi chia tập đúng: một **lối tắt (shortcut)**, tức một đặc trưng dự đoán được nhãn trong dữ liệu đã thu thập vì một lý do chẳng liên quan gì đến nhiệm vụ. Ví dụ: máy chụp X-quang của một bệnh viện, khi bệnh viện đó đóng góp phần lớn ca dương tính; một watermark bản quyền xuất hiện trên nhiều ảnh của một lớp; một cây thước kẻ xuất hiện chủ yếu trong ảnh chụp các tổn thương da đáng ngờ; hay đường dẫn file chứa luôn tên lớp. Một mô hình được huấn luyện và kiểm tra trên cùng một bộ dữ liệu thiên lệch sẽ đạt điểm cao. Nó thất bại ngay khi mối liên hệ đó không còn, chẳng hạn khi một người khỏe mạnh được chụp bằng chiếc máy vốn có nghĩa là "dương tính".

Để tìm lối tắt, hãy hỏi: còn thứ gì khác dự đoán được nhãn? Huấn luyện một mô hình nhỏ dự đoán nhãn chỉ từ **metadata**, tức thông tin về file chứ không phải nội dung của nó (nguồn, thiết bị, ngày tháng, kích thước ảnh). Nếu nó tốt hơn hẳn mức đoán bừa, mô hình chính cũng có thể dùng cùng tín hiệu đó. Cũng hãy tính metric test riêng cho từng nguồn hay từng thiết bị. Lấy AUC, tức xác suất để một mẫu dương ngẫu nhiên có điểm cao hơn một mẫu âm ngẫu nhiên (0.5 là đoán bừa, 1 là hoàn hảo). Nếu AUC chung là 0.95, nhưng là 0.99 ở nguồn có nhiều ca dương tính và 0.70 ở nơi khác, thì có lẽ mô hình đang dựa vào một lối tắt. Các công cụ [[Interpretability]] cũng giúp được ở đây: một heatmap phủ lên ảnh cho thấy những vùng nào đã ảnh hưởng đến dự đoán, chẳng hạn cây thước thay vì vùng da. Phép thử mạnh nhất là kiểm tra bên ngoài, trên dữ liệu từ một nguồn không hề đóng góp vào việc huấn luyện ([[Distribution Shift]]).

## Mất cân bằng lớp {#class-imbalance}

Các mẫu thuộc lớp bạn đang tìm, chẳng hạn gian lận, được gọi là mẫu dương, mọi mẫu khác là mẫu âm. Nếu có 1% mẫu dương, luôn dự đoán "âm" đã cho accuracy 99%. Cross-entropy loss là trung bình trên mọi mẫu, nên nó cũng chủ yếu gồm các mẫu âm, mà phần lớn trong số đó lại dễ nhận ra. Mất cân bằng lớp ảnh hưởng đến ba thứ: **loss**, **ngưỡng quyết định** (mức xác suất mà vượt qua nó thì bạn dự đoán "dương") và **metric**. Mỗi thứ có cách sửa riêng.

### Đánh lại trọng số và lấy mẫu lại {#reweighting-and-resampling}

Lấy 1,000 giao dịch, trong đó 10 giao dịch là gian lận. Trong loss trung bình, 990 giao dịch bình thường chiếm 99% trọng số, nên mô hình chủ yếu học từ chúng. Có hai cách sửa đơn giản, tính trung bình thì cho tác dụng như nhau: nhân loss của mỗi ca gian lận với $$990/10 = 99$$ (**đánh trọng số**), hoặc cho mô hình xem mỗi ca gian lận 99 lần (lấy mẫu lặp, **oversampling**). Cách nào thì 10 ca gian lận giờ cũng được tính như $$10 \cdot 99 = 990$$ ca, bằng đúng số ca bình thường.

**Tổng quát**, gọi $$\pi_c$$ là tỉ lệ của lớp $$c$$ trong dữ liệu (0.01 với gian lận, 0.99 với bình thường) và $$w_c$$ là trọng số nhân vào loss của nó (99 và 1). Viết $$\ell(x, y)$$ cho loss trên một mẫu và $$\mathbb{E}$$ cho trung bình trên dữ liệu. Loss trung bình có trọng số có thể tính theo từng lớp:

$$
\mathbb{E}_{(x, y)}\big[w_y\, \ell(x, y)\big] = \sum_c \pi_c\, w_c\, \mathbb{E}\big[\ell(x, c) \mid y = c\big].
$$

Thừa số cuối là loss trung bình của riêng lớp $$c$$. Nó được nhân với $$\pi_c w_c$$, bằng $$0.01 \cdot 99 = 0.99$$ với gian lận và $$0.99 \cdot 1 = 0.99$$ với giao dịch bình thường. Vậy, sai khác một hệ số không đổi, đây chính là loss thông thường trên dữ liệu có hai lớp nhiều như nhau. Để mọi lớp có ảnh hưởng như nhau trong trường hợp chung, hãy chọn $$w_c$$ tỉ lệ với $$1/\pi_c$$: lớp nào hiếm hơn 10 lần thì có trọng số lớn hơn 10 lần.

Các lựa chọn khác nhau ở tác dụng phụ:

- **Oversampling** cho mô hình xem đi xem lại cùng vài mẫu hiếm, nên mô hình có thể học thuộc chúng.
- **Undersampling** bỏ bớt các mẫu phổ biến, tức là lãng phí dữ liệu.
- **Đánh trọng số** giữ mọi mẫu nhưng làm gradient nhiễu hơn, vì một mẫu hiếm có trọng số lớn sẽ làm thay đổi gradient của cả batch.

**Tác dụng có thể phai dần.** Khi một mạng lớn đã phân loại đúng mọi mẫu huấn luyện, các trọng số không còn làm thay đổi được bao nhiêu nghiệm mà việc huấn luyện đi tới, nên tác dụng của đánh trọng số phai dần khi huấn luyện tiếp tục (Byrd và Lipton, 2019). Oversampling cũng sẽ phai dần như vậy, vì lặp lại một mẫu chính là tăng trọng số cho loss của nó. Early stopping và weight decay giữ lại được một phần tác dụng. Undersampling lớp phổ biến thì vẫn giữ được tác dụng đó, vì khi đó mạng nhìn thấy dữ liệu khác hẳn.

### Cân bằng lại làm gì với các xác suất {#what-rebalancing-does-to-the-probabilities}

Một mô hình huấn luyện trên dữ liệu đã cân bằng lại học sai tần suất của các lớp, nên các xác suất của nó cần được hiệu chỉnh trước khi dùng.

Giả sử một bộ lọc spam được huấn luyện trên dữ liệu có một nửa spam, một nửa thư bình thường, và nó cho ra $$0.7$$ với một email. Trong hộp thư thật chỉ có 10% thư là spam. Xác suất thật là bao nhiêu?

1. Từ dữ liệu huấn luyện sang hộp thư thật, spam giảm từ 50% xuống 10%, nên nhân xác suất của nó với $$0.1/0.5 = 0.2$$. Ta được $$0.7 \cdot 0.2 = 0.14$$.
2. Thư bình thường tăng từ 50% lên 90%, nên nhân với $$0.9/0.5 = 1.8$$. Xác suất của nó là $$1 - 0.7 = 0.3$$, nên ta được $$0.3 \cdot 1.8 = 0.54$$.
3. Hai con số phải có tổng bằng 1 trở lại, nên chia cho tổng của chúng:

$$
\frac{0.14}{0.14 + 0.54} = 0.21.
$$

Cùng một điểm số nhưng có nghĩa là khả năng 21%, chứ không phải 70%, với điều kiện con số 0.7 là đúng trên dữ liệu cân bằng, tức là ở đó 70% số email có điểm này thật sự là spam.

**Tổng quát.** Theo [[Bayes' Theorem]], $$p(y \mid x) \propto p(x \mid y)\, \pi(y)$$, trong đó $$\pi(y)$$ là tỉ lệ của lớp $$y$$, còn gọi là **tiên nghiệm** (prior) của nó, và $$\propto$$ nghĩa là "tỉ lệ với": các giá trị còn phải được chia cho tổng của chúng. Email của mỗi lớp trông như thế nào, $$p(x \mid y)$$, là như nhau ở cả hai nơi; chỉ có tiên nghiệm thay đổi. Vậy một mô hình được huấn luyện với tiên nghiệm $$\pi_{\text{train}}$$ (0.5 với spam) có thể được hiệu chỉnh về tiên nghiệm lúc triển khai $$\pi_{\text{test}}$$ (0.1 với spam) bằng

$$
p_{\text{test}}(y \mid x) \propto p_{\text{train}}(y \mid x)\, \frac{\pi_{\text{test}}(y)}{\pi_{\text{train}}(y)}.
$$

Cũng có thể hiệu chỉnh như vậy trên các **logit**, tức điểm của các lớp trước khi qua softmax. Softmax lấy hàm mũ của chúng, nên nhân xác suất với một hệ số nghĩa là cộng logarit của hệ số đó vào logit. Ở đây, bạn cộng $$\log \pi_{\text{test}}(y) - \log \pi_{\text{train}}(y)$$ vào điểm của mỗi lớp, với spam là $$\log 0.1 - \log 0.5 = -1.61$$. Đó là ý tưởng đằng sau **logit adjustment**.

### Dời ngưỡng {#threshold-moving}

Với một quyết định nhị phân, ngưỡng nên đến từ chi phí, chứ không phải từ 0.5. Giả sử bỏ sót một mẫu dương (false negative) tốn $$c_{\text{FN}}$$, một lần báo động nhầm (false positive) tốn $$c_{\text{FP}}$$, và $$p$$ là xác suất để đầu vào là dương. Nếu dự đoán dương, bạn sai với xác suất $$1 - p$$, nên chi phí trung bình là $$(1 - p)\, c_{\text{FP}}$$. Nếu dự đoán âm, bạn sai với xác suất $$p$$, và chi phí trung bình là $$p\, c_{\text{FN}}$$. Hãy dự đoán dương khi cách đó rẻ hơn:

$$
(1 - p)\, c_{\text{FP}} < p\, c_{\text{FN}} \iff p > \frac{c_{\text{FP}}}{c_{\text{FP}} + c_{\text{FN}}}.
$$

Nếu bỏ sót một ca ung thư tệ gấp 10 lần một báo động nhầm, ta đặt $$c_{\text{FP}} = 1$$ và $$c_{\text{FN}} = 10$$, và ngưỡng là $$1/(1 + 10) = 1/11 \approx 0.09$$. Cách này chỉ đúng nếu các xác suất đáng tin ở **tỉ lệ mẫu dương** (prevalence) khi dùng thật ([[Calibration and Uncertainty]]). Trong thực tế, ngưỡng thường được chọn trên dữ liệu validation để đạt một recall yêu cầu, chẳng hạn tìm ra 95% số mẫu dương thật (trong y khoa, recall được gọi là **độ nhạy**, sensitivity). Sau đó nó được cố định trước khi test.

### Focal loss {#focal-loss}

**Focal loss** (Lin và cộng sự, 2017) nhân cross-entropy của mỗi mẫu với một hệ số tùy theo mô hình đang dự đoán mẫu đó kém đến đâu. Gọi $$p_t$$ là xác suất dự đoán cho lớp đúng, khi đó $$-\log p_t$$ là cross-entropy, và $$\gamma \ge 0$$ (gamma) là một số do bạn chọn:

$$
\mathrm{FL}(p_t) = -(1 - p_t)^{\gamma} \log p_t .
$$

Với $$\gamma = 2$$, loss của một mẫu dễ ở $$p_t = 0.9$$ bị nhân với $$(1 - 0.9)^2 = 0.01$$, còn một mẫu khó ở $$p_t = 0.1$$ được nhân với $$(1 - 0.1)^2 = 0.81$$. Nhờ vậy rất nhiều mẫu âm dễ (nền trong phát hiện vật thể, giao dịch hợp lệ trong phát hiện gian lận) không còn chi phối gradient nữa, mà không phải bỏ đi dữ liệu nào. Focal loss cũng làm thay đổi các xác suất học được, nên nếu cần dùng chúng, hãy hiệu chỉnh lại sau đó trên dữ liệu validation ([[Calibration and Uncertainty]]).

<figure class="nb-fig">
<img src="/assets/img/notebook/data-quality-focal-loss.png" alt="Đồ thị đường của loss theo xác suất của lớp đúng, từ 0 đến 1, với gamma bằng 0, 0.5, 1, 2 và 5. Mọi đường đều bắt đầu cao ở gần xác suất 0 và giảm về 0 tại xác suất 1; đường có gamma lớn hơn nằm thấp hơn và về gần không sớm hơn. Một dấu ngoặc đánh dấu các xác suất từ 0.6 đến 1 là các mẫu đã được phân loại tốt." width="480" loading="lazy">
<figcaption>Hình 4. Focal loss theo xác suất dự đoán của lớp đúng. γ = 0 là cross-entropy thông thường. Khi γ tăng, loss của các mẫu đã được phân loại tốt (p<sub>t</sub> trên khoảng 0.6) bị đẩy về gần không, trong khi các mẫu khó ở gần p<sub>t</sub> = 0 vẫn giữ phần lớn loss của chúng.
<span class="nb-credit">Nguồn: Lin, Goyal, Girshick, He and Dollár (2017), <a href="https://arxiv.org/abs/1708.02002">Focal Loss for Dense Object Detection</a>, Fig. 1.</span></figcaption>
</figure>

### Đánh giá bằng metric nhìn thấy lớp hiếm {#evaluate-with-metrics-that-see-the-rare-class}

Đừng bao giờ cân bằng lại tập test. Nó phải có cùng tỉ lệ mẫu dương như khi dùng thật, vì **precision**, tức tỉ lệ báo động đúng trong số các báo động, phụ thuộc vào tỉ lệ đó: càng nhiều mẫu âm thì cùng một mô hình càng báo động nhầm nhiều ([[Evaluation Metrics]]). Hãy báo cáo:

- recall của từng lớp, tức tỉ lệ các mẫu của lớp đó mà mô hình tìm ra;
- balanced accuracy (trung bình của các recall này) hoặc macro-F1 (trung bình điểm F1 của các lớp), trong đó một lớp hiếm được tính ngang với một lớp phổ biến;
- đường cong precision-recall, cho thấy cả hai giá trị ở mọi ngưỡng;
- các khoảng tin cậy. Với 30 mẫu dương trong tập test, một recall đo được là 0.9 có khoảng tin cậy 95% vào khoảng $$\pm 1.96 \sqrt{0.9 \cdot 0.1 / 30} = \pm 0.11$$ (1.96 lần sai số chuẩn, xấp xỉ chuẩn).

## Ghi chép lại về dữ liệu {#writing-the-data-down}

Mọi vấn đề trên đều dễ phát hiện hơn khi tập dữ liệu được ghi chép đầy đủ. **Datasheets for datasets** (Gebru và cộng sự) đề xuất một bộ câu hỏi chuẩn: vì sao dữ liệu được thu thập, ai thu thập, từ quần thể nào, được gán nhãn thế nào và bởi bao nhiêu người, những gì đã bị loại bỏ, các thiên lệch đã biết và mục đích sử dụng dự kiến. **Model cards** (Mitchell và cộng sự) làm điều tương tự cho một mô hình đã huấn luyện, bao gồm kết quả cho từng nhóm con (chẳng hạn các nhóm tuổi) và từng cơ sở (mỗi nơi cung cấp dữ liệu). Trong thực tế, một data card ngắn cho mỗi phiên bản tập dữ liệu nên ghi lại: nguồn của mỗi phần chia và đơn vị dùng để chia (người dùng hay bệnh nhân, không phải từng ảnh riêng lẻ), phương pháp và ngưỡng khử trùng lặp, nguồn nhãn và mức đồng thuận giữa những người gán nhãn nếu có, số mẫu mỗi lớp theo từng phần chia và từng cơ sở, và một mã băm của danh sách file. Nếu sáu tháng sau mã băm vẫn như cũ, "tập test" vẫn là đúng những file đó. Hãy quản lý phiên bản dữ liệu như quản lý code: nếu một file thay đổi mà không ai ghi lại, các kết quả về sau không còn so sánh được với kết quả trước đó, và không ai biết vì sao.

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

Rò rỉ qua cách chia tập. Tìm các bản trùng lặp và gần trùng lặp giữa tập huấn luyện và tập test, và xem cùng một người dùng, một video hay một nguồn nào đó có xuất hiện ở cả hai phía không; dữ liệu như vậy phải được gom vào cùng một phần. Sau đó tính điểm riêng cho từng nguồn, và thử dự đoán nhãn chỉ từ metadata (thiết bị, ngày tháng, kích thước ảnh) để loại trừ lối tắt ([Rò rỉ và lối tắt](#leakage-and-shortcuts)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bỏ sót một ca dương tốn gấp bốn lần một lần báo động nhầm, và xác suất của bạn đã được hiệu chuẩn theo tỉ lệ lúc triển khai. Từ xác suất nào trở lên thì nên đoán dương?</summary>

Đặt chi phí của một lần báo động nhầm là $$c_{\text{FP}} = 1$$ và của một ca dương bị bỏ sót là $$c_{\text{FN}} = 4$$. Đoán dương khi $$p > c_{\text{FP}} / (c_{\text{FP}} + c_{\text{FN}}) = 1/(1 + 4) = 0.2$$, chứ không phải 0.5 ([Dời ngưỡng](#threshold-moving)).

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
