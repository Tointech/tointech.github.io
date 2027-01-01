---
title: Reading Papers
subtitle: "Cách đọc bài báo khoa học"
updated: 2027-01-01
subcategory: craft
order: 1
tags: [experiments, papers]
aliases: [How to Read a Paper, Three-Pass Method, Literature Review]
---
> **Vì sao quan trọng?** Mỗi tháng có hàng nghìn bài báo machine learning mới, và một nhà nghiên cứu cùng lúc dựa trên vài chục bài trong số đó. Đọc từng bài từ đầu đến cuối thì quá chậm, còn tin mọi abstract thì rất đắt: một phương pháp được chọn chỉ vì hơn 0.3 điểm mà không có error bar có thể làm mất nhiều tháng. Đọc tốt nghĩa là nhanh chóng quyết định bài nào đáng bỏ thời gian, rút ra điều bài báo thực sự chứng minh (khác với điều nó tuyên bố), kiểm tra bằng chứng trong các bảng của nó, và biến những bài quan trọng thành code tái tạo được các con số của chúng.

**Cần biết trước:** [[Experiments and Statistics]] · [[Train, Validation and Test Sets]] · [[Evaluation Metrics]] · [[Hyperparameter Tuning]]<br>**Đọc tiếp:** [[Debugging Training]] · [[Containers and Docker]] · [[Data Quality]] · [[Distribution Shift]] · [[Experiment Tracking and Reproducibility]]
{: .nb-path}

## Cấu trúc của một bài báo ML {#the-anatomy-of-an-ml-paper}

Phần lớn bài báo machine learning đi theo cùng một bố cục, và mỗi phần trả lời một câu hỏi khác nhau. Biết bố cục này, bạn biết phải nhìn vào đâu.

- **Tiêu đề và abstract**: tuyên bố chính trong một đoạn. Bài toán gì, phương pháp gì, tốt hơn bao nhiêu, trên dữ liệu nào.
- **Phần mở đầu** (introduction): vì sao bài toán quan trọng, các công trình trước còn thiếu gì, và thường ở cuối là một danh sách gạch đầu dòng các **đóng góp** (contributions). Danh sách đó là lời tự nhận của bài báo về những gì nó nên được đánh giá.
- **Các công trình liên quan** (related work): bài báo tự đặt mình ở đâu so với các công trình khác. Đôi khi phần này nằm ngay sau phần mở đầu, đôi khi ngay trước phần kết luận.
- **Phương pháp**: mô hình, hàm mất mát, thuật toán, với các phương trình chính và thường một hình tổng quan. Ký hiệu được định nghĩa ở đây, nhiều khi chỉ trong một câu rất dễ bỏ sót.
- **Thí nghiệm**: tập dữ liệu và cách chia, các baseline, các metric, chi tiết huấn luyện, bảng kết quả chính, rồi đến các **ablation** (bỏ từng phần của phương pháp ra một lần) và phần phân tích.
- **Hạn chế và kết luận**: những gì phương pháp không làm được. Nhiều hội nghị nay yêu cầu một mục về hạn chế và một checklist về khả năng tái tạo và tài nguyên tính toán.
- **Tài liệu tham khảo**, rồi đến **phụ lục** (supplementary material): siêu tham số, kết quả bổ sung, chứng minh, chi tiết tập dữ liệu. Trên thực tế, phụ lục là nơi một lần tái tạo thành công hay thất bại.

Thứ tự viết không phải thứ tự đọc. Bạn đọc trước những phần mang tuyên bố chính, và chỉ đọc những phần mang chi tiết nếu tuyên bố đó đứng vững.

## Phương pháp ba lượt {#the-three-pass-method}

Bài viết dài hai trang "How to Read a Paper" (2007) của S. Keshav đề xuất đọc một bài báo trong tối đa ba lượt, lượt sau sâu hơn lượt trước, và dừng ngay khi bạn đã biết đủ. Hình 1 tóm tắt mỗi lượt đọc những gì.

<figure class="nb-fig">
<svg viewBox="0 0 640 340" width="640" role="img" aria-label="Mỗi lượt trong ba lượt đọc những phần nào của bài báo, từ tiêu đề và abstract đến phụ lục">
<text class="tb" x="20" y="24">phần của bài báo</text>
<text class="tb tc" x="330" y="24">Lượt 1</text>
<text class="tb tc" x="450" y="24">Lượt 2</text>
<text class="tb tc" x="570" y="24">Lượt 3</text>
<text class="ts tc" x="330" y="40">5–10 phút</text>
<text class="ts tc" x="450" y="40">tối đa một giờ</text>
<text class="ts tc" x="570" y="40">vài giờ</text>
<line class="ax" x1="20" y1="48" x2="630" y2="48"/>
<text class="t" x="20" y="66">Tiêu đề, abstract</text>
<circle class="f1" cx="330" cy="62" r="5"/><circle class="f1" cx="450" cy="62" r="5"/><circle class="f1" cx="570" cy="62" r="5"/>
<line class="grid" x1="20" y1="74" x2="630" y2="74"/>
<text class="t" x="20" y="90">Mở đầu, các đóng góp</text>
<circle class="f1" cx="330" cy="86" r="5"/><circle class="f1" cx="450" cy="86" r="5"/><circle class="f1" cx="570" cy="86" r="5"/>
<line class="grid" x1="20" y1="98" x2="630" y2="98"/>
<text class="t" x="20" y="114">Tiêu đề các mục</text>
<circle class="f1" cx="330" cy="110" r="5"/><circle class="f1" cx="450" cy="110" r="5"/><circle class="f1" cx="570" cy="110" r="5"/>
<line class="grid" x1="20" y1="122" x2="630" y2="122"/>
<text class="t" x="20" y="138">Phương pháp, phương trình chính</text>
<circle class="f1" cx="450" cy="134" r="5"/><circle class="f1" cx="570" cy="134" r="5"/>
<line class="grid" x1="20" y1="146" x2="630" y2="146"/>
<text class="t" x="20" y="162">Hình và bảng</text>
<circle class="c1" cx="330" cy="158" r="5"/><circle class="f1" cx="450" cy="158" r="5"/><circle class="f1" cx="570" cy="158" r="5"/>
<line class="grid" x1="20" y1="170" x2="630" y2="170"/>
<text class="t" x="20" y="186">Thí nghiệm, ablation</text>
<circle class="f1" cx="450" cy="182" r="5"/><circle class="f1" cx="570" cy="182" r="5"/>
<line class="grid" x1="20" y1="194" x2="630" y2="194"/>
<text class="t" x="20" y="210">Chứng minh, biến đổi</text>
<circle class="f1" cx="570" cy="206" r="5"/>
<line class="grid" x1="20" y1="218" x2="630" y2="218"/>
<text class="t" x="20" y="234">Kết luận, hạn chế</text>
<circle class="f1" cx="330" cy="230" r="5"/><circle class="f1" cx="450" cy="230" r="5"/><circle class="f1" cx="570" cy="230" r="5"/>
<line class="grid" x1="20" y1="242" x2="630" y2="242"/>
<text class="t" x="20" y="258">Tài liệu tham khảo</text>
<circle class="c1" cx="330" cy="254" r="5"/><circle class="c1" cx="450" cy="254" r="5"/><circle class="f1" cx="570" cy="254" r="5"/>
<line class="grid" x1="20" y1="266" x2="630" y2="266"/>
<text class="t" x="20" y="282">Phụ lục</text>
<circle class="c1" cx="450" cy="278" r="5"/><circle class="f1" cx="570" cy="278" r="5"/>
<line class="ax" x1="20" y1="292" x2="630" y2="292"/>
<text class="tb" x="20" y="310">bạn thu được</text>
<text class="ts tc" x="330" y="310">năm chữ C</text>
<text class="ts tc" x="450" y="310">lập luận + bằng chứng</text>
<text class="ts tc" x="570" y="310">mọi giả định đã kiểm tra</text>
<circle class="f1" cx="330" cy="330" r="5"/>
<text class="ts" x="340" y="334">đọc kỹ</text>
<circle class="c1" cx="450" cy="330" r="5"/>
<text class="ts" x="460" y="334">lướt qua</text>
</svg>
<figcaption>Hình 1. Phương pháp ba lượt, theo Keshav (2007). Mỗi lượt đọc nhiều phần hơn của bài báo và kỹ hơn; ô trống nghĩa là "bỏ qua". Phần lớn bài báo dừng sau lượt đầu, một phần đáng kể dừng sau lượt hai, và chỉ vài bài bạn sẽ xây dựng tiếp trên đó mới được đọc lượt ba.</figcaption>
</figure>

### Lượt đầu: năm đến mười phút {#first-pass-five-to-ten-minutes}

Đọc kỹ tiêu đề, abstract và phần mở đầu; đọc tiêu đề các mục và mục con nhưng không đọc gì bên dưới; đọc phần kết luận; lướt qua danh sách tài liệu tham khảo và đánh dấu những bài bạn đã biết. Với bài báo ML, người ta hay xem thêm hình chính và bảng kết quả chính. Cuối lượt này, bạn phải trả lời được **năm chữ C** của Keshav:

1. **Category** (loại): đây là kiểu bài báo gì? Một phương pháp mới, một benchmark hay tập dữ liệu, một bài phân tích, một hệ thống, hay một bài tổng quan?
2. **Context** (bối cảnh): nó liên quan đến những bài báo nào khác, và dựa trên những ý tưởng nào?
3. **Correctness** (tính đúng đắn): các giả định có vẻ hợp lý không?
4. **Contributions** (đóng góp): các đóng góp chính là gì, nói bằng lời của bạn?
5. **Clarity** (độ rõ ràng): bài viết có rõ ràng không?

Rồi quyết định: dừng ở đây (phần lớn bài báo), đọc tiếp ngay, hay đưa vào danh sách chờ. Lượt đầu cũng là cách bạn xử lý mọi bài báo khi tìm tài liệu.

### Lượt hai: tối đa một giờ {#second-pass-up-to-an-hour}

Đọc cả bài một cách cẩn thận nhưng bỏ qua chứng minh và các bước biến đổi. Ghi chú ngắn bên lề: các ý chính, các câu hỏi, những thuật ngữ bạn chưa biết. Dành thời gian thật sự cho hình và bảng, vì bằng chứng nằm ở đó (xem [Đọc hình và bảng](#reading-figures-and-tables)). Đánh dấu những bài được trích dẫn mà bạn cần đọc để có kiến thức nền.

Sau lượt hai, bạn phải tóm tắt được lập luận của bài báo, kèm bằng chứng hỗ trợ, cho một người khác. Nếu có phần vẫn chưa rõ, nguyên nhân có thể là kiến thức nền còn lạ, một tuyên bố chưa được chứng minh, hoặc đơn giản là viết dở; hãy xác định là cái nào trước khi đầu tư thêm thời gian.

### Lượt ba: dựng lại bài báo {#third-pass-rebuild-it}

Lượt ba dành cho những bài bạn sẽ xây dựng tiếp, cài đặt lại hoặc phản biện. Keshav mô tả nó như việc cài đặt lại bài báo trong đầu: bắt đầu từ cùng các giả định, tự dựng lại phương pháp và các lập luận chính, rồi so phiên bản của bạn với của tác giả. Đi qua từng phương trình (kiểm tra kích thước, xem [Đọc phần toán](#reading-the-math)), kiểm tra từng lựa chọn trong thí nghiệm, và tự hỏi điều gì chưa được cho thấy. Bản năm 2007 của Keshav ước tính lượt này mất bốn đến năm giờ với người mới và khoảng một giờ với người đọc có kinh nghiệm. Bản sửa đổi năm 2016 của ông kém lạc quan hơn: nhiều giờ với người mới, và hơn một hai giờ ngay cả với người đọc có kinh nghiệm. Với một bài báo ML có code, lượt ba thường kéo dài sang cả việc chạy code đó.

## Đọc hình và bảng {#reading-figures-and-tables}

Bảng kết quả là bằng chứng của bài báo, và đọc chậm nó rất đáng công. Hãy đi qua nó với những câu hỏi sau:

- **Baseline.** Chúng có phải là các phương pháp mạnh nhất hiện tại, hay là những phương pháp cũ và yếu hơn? Chúng được chạy lại trong cùng điều kiện (dữ liệu, ngân sách tính toán, mức tinh chỉnh), hay được chép từ những bài báo khác dùng cách chia dữ liệu, tiền xử lý hoặc độ dài huấn luyện khác?
- **Độ dao động.** Có error bar không? Nếu có dấu ±, đó là độ lệch chuẩn hay sai số chuẩn, và trên bao nhiêu seed? Không có nó thì bạn không phân biệt được cải thiện thật với nhiễu do seed; [[Experiments and Statistics]] cho thấy chênh lệch giữa các seed vài phần mười điểm là chuyện thường.
- **Tài nguyên tính toán và kích thước.** Bao nhiêu tham số, bao nhiêu giờ GPU, bao nhiêu dữ liệu huấn luyện? Một phương pháp tốt hơn *và* lớn gấp bốn lần thì chưa cho thấy rằng chính ý tưởng, chứ không phải quy mô, tạo ra cải thiện.
- **Ablation.** Bỏ từng thành phần mới ra có làm điểm giảm nhiều hơn mức nhiễu không? Một bảng ablation mà mọi dòng chỉ chênh nhau trong vòng 0.2 điểm nói rằng từng phần riêng lẻ không quan trọng, dù phần chữ có khẳng định gì đi nữa.
- **Tập dữ liệu, cách chia và metric.** Tập test chuẩn hay một cách chia tự chế? Metric nào, tính ra sao? Hai bài báo có thể cùng báo "accuracy" trên một tập dữ liệu nhưng với tiền xử lý, độ phân giải hay tập nhãn khác nhau ([[Evaluation Metrics]]).
- **Đồ thị.** Đọc các trục trước khi đọc đường cong: trục y bắt đầu từ 80 làm chênh lệch 1 điểm trông rất lớn; thang log che đi những khác biệt lớn; một đường cong không có dải bóng mờ chỉ là một lần chạy.

<figure class="nb-fig">
<svg viewBox="0 0 640 225" width="640" role="img" aria-label="Một bảng kết quả bịa ra để minh họa, với bốn câu hỏi người đọc nên đặt ra: con số baseline đến từ đâu, dấu cộng trừ nghĩa là gì, tài nguyên tính toán so ra sao, và chênh lệch trong ablation có vượt mức nhiễu không">
<line class="ax" x1="20" y1="24" x2="380" y2="24"/>
<text class="tb" x="28" y="42">Phương pháp</text>
<text class="tb tc" x="230" y="42">Acc. (%)</text>
<text class="tb tc" x="300" y="42">Tham số</text>
<text class="tb tc" x="355" y="42">GPU-h</text>
<line class="ax" x1="20" y1="50" x2="380" y2="50"/>
<text class="t" x="28" y="72">Baseline A [12]</text>
<text class="t tc" x="230" y="72">82.1</text>
<text class="t tc" x="300" y="72">25M</text>
<text class="t tc" x="355" y="72">40</text>
<text class="t" x="28" y="100">Baseline B (chạy lại)</text>
<text class="t tc" x="230" y="100">83.0 ± 0.4</text>
<text class="t tc" x="300" y="100">25M</text>
<text class="t tc" x="355" y="100">40</text>
<text class="tb" x="28" y="128">Của chúng tôi</text>
<text class="tb tc" x="230" y="128">84.6 ± 0.2</text>
<text class="t tc" x="300" y="128">86M</text>
<text class="t tc" x="355" y="128">320</text>
<text class="t" x="28" y="156">Không có module X</text>
<text class="t tc" x="230" y="156">84.4 ± 0.3</text>
<text class="t tc" x="300" y="156">80M</text>
<text class="t tc" x="355" y="156">300</text>
<line class="ax" x1="20" y1="168" x2="380" y2="168"/>
<text class="ts" x="28" y="188">Bảng 2. Accuracy trên tập test. Tốt nhất in đậm.</text>
<line class="cm" x1="252" y1="66" x2="404" y2="60"/>
<text class="ts" x="410" y="58">chép từ [12]: cùng cách chia,</text>
<text class="ts" x="410" y="72">cùng ngân sách tinh chỉnh?</text>
<line class="cm" x1="268" y1="96" x2="404" y2="106"/>
<text class="ts" x="410" y="104">± là gì? độ lệch hay sai số chuẩn,</text>
<text class="ts" x="410" y="118">trên bao nhiêu seed?</text>
<line class="cm" x1="378" y1="124" x2="404" y2="148"/>
<text class="ts" x="410" y="150">3.4× tham số, 8× tính toán:</text>
<text class="ts" x="410" y="164">so ở cùng ngân sách</text>
<line class="cm" x1="268" y1="156" x2="404" y2="192"/>
<text class="ts" x="410" y="196">ablation: −0.2 khi bỏ X,</text>
<text class="ts" x="410" y="210">nằm trong nhiễu do seed</text>
</svg>
<figcaption>Hình 2. Những câu hỏi nên đặt ra cho một bảng kết quả, trên một ví dụ bịa ra. Phương pháp cao hơn baseline chạy lại 1.6 điểm, với error bar khiến khoảng cách đó thuyết phục, nhưng nó cũng dùng gấp 3.4 lần số tham số và gấp 8 lần tài nguyên tính toán; còn ablation bỏ module mới đi chỉ làm điểm thay đổi không hơn độ dao động giữa các seed, nên bảng này không cho thấy module đó quan trọng.</figcaption>
</figure>

## Dấu hiệu đáng ngờ {#red-flags}

Không dấu hiệu nào dưới đây chứng minh một bài báo sai, nhưng mỗi dấu hiệu làm giảm mức độ một tuyên bố nên thuyết phục bạn:

- **Không báo độ dao động.** Mỗi phương pháp chỉ một con số, cải thiện vài phần mười điểm, và không một lời nào về seed. Henderson và cộng sự (2018) cho thấy trong deep reinforcement learning, hai nhóm năm seed của *cùng một* thuật toán có thể cho ra những đường học trông như của hai phương pháp khác nhau.
- **Phương pháp mới được tinh chỉnh, baseline thì không.** Phương pháp mới được tìm siêu tham số; các baseline chạy với giá trị mặc định hoặc với con số chép từ bài cũ. Melis và cộng sự (2018) thấy một LSTM tiêu chuẩn được tinh chỉnh cẩn thận thắng nhiều kiến trúc language model mới hơn, còn Lucic và cộng sự (2018) thấy rằng, với cùng ngân sách tinh chỉnh, không biến thể GAN nào họ thử nghiệm thắng một cách nhất quán GAN non-saturating ban đầu. Xem [[Hyperparameter Tuning]].
- **Tinh chỉnh trên tập test.** Các lựa chọn (checkpoint, ngưỡng, siêu tham số) được đưa ra bằng cách nhìn điểm trên tập test, hoặc một tập test bị dùng lại qua rất nhiều thí nghiệm. Con số được báo khi đó là một giá trị lớn nhất được chọn lọc, lạc quan quá mức ([[Train, Validation and Test Sets]] tính xem lạc quan đến đâu). Hãy để ý những bài không có tập validation, hoặc báo kết quả "epoch tốt nhất".
- **Ví dụ được chọn lọc.** Các hình định tính (ảnh sinh ra, attention map, câu trả lời mẫu) cho thấy những trường hợp đẹp nhất. Hãy tìm các ví dụ ngẫu nhiên hoặc ví dụ thất bại, thường nằm trong phụ lục; nếu không có, hãy coi những ví dụ được đưa ra là tốt nhất.
- **Cải thiện đến từ nguồn không được nêu.** Một kiến trúc mới đi kèm lịch huấn luyện dài hơn, augmentation nhiều hơn hay dữ liệu nhiều hơn. Lipton và Steinhardt (2018) gọi đây là việc không xác định được nguồn gốc của cải thiện thực nghiệm; ablation tốt là cách phòng thủ.
- **Tuyên bố rộng hơn bằng chứng.** "Bền vững", "tổng quát", "hiểu được" nhưng chỉ dựa trên một tập dữ liệu, hoặc một kích thước mô hình.

## Đọc phần toán {#reading-the-math}

Phương trình trông dày đặc vì mỗi ký hiệu mang nhiều thông tin cùng lúc: kiểu của nó, kích thước của nó, nó phụ thuộc vào cái gì. Hãy đọc chậm, từng ký hiệu một, và ghi các thông tin đó ra:

1. **Liệt kê mọi ký hiệu** cùng bản chất của nó: số vô hướng (scalar), vector, ma trận, tập hợp, hàm, phân phối. Tìm câu định nghĩa nó; bài báo thường chỉ định nghĩa ký hiệu một lần, trong phần phương pháp hoặc một đoạn về ký hiệu.
2. **Ghi kích thước** của mọi vector và ma trận bằng chữ: $$n$$ cho số token hay số ví dụ, $$d$$ cho số chiều đặc trưng, $$k$$ cho số lớp.
3. **Kiểm tra mọi phép toán** với các kích thước. Tích $$AB$$ cần hai kích thước ở giữa khớp nhau; một tổng theo $$i$$ làm mất chỉ số $$i$$; một hàm áp dụng "theo từng hàng" giữ nguyên kích thước.
4. **Tìm quy ước về chỉ số.** Chỉ số dưới thường là vị trí hoặc thành phần, chỉ số trên trong ngoặc ($$x^{(i)}$$) là các ví dụ, chữ thường in đậm là vector còn chữ hoa là ma trận ([[Vectors]], [[Matrices]]); $$\odot$$ là tích từng phần tử. Quy ước mỗi nơi một khác, nên hãy tin định nghĩa của bài báo hơn thói quen của bạn.
5. **Thay số nhỏ vào** và, khi cần, viết phương trình thành code có kiểm tra kích thước (assert).

**Tính tay.** Scaled dot-product [[Attention]]:

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V .
$$

Bài báo cho $$Q = X W_Q$$, $$K = X W_K$$, $$V = X W_V$$, trong đó $$X$$ chứa mỗi token một hàng.

1. $$X \in \mathbb{R}^{n \times d}$$: $$n$$ token, mỗi token là một vector $$d$$ chiều.
2. $$W_Q, W_K \in \mathbb{R}^{d \times d_k}$$ và $$W_V \in \mathbb{R}^{d \times d_v}$$, nên $$Q, K \in \mathbb{R}^{n \times d_k}$$ và $$V \in \mathbb{R}^{n \times d_v}$$.
3. $$K^\top \in \mathbb{R}^{d_k \times n}$$, nên $$Q K^\top \in \mathbb{R}^{n \times n}$$: mỗi cặp (token query, token key) có một điểm số.
4. $$\sqrt{d_k}$$ là một số vô hướng; chia cho nó giữ nguyên kích thước.
5. Softmax được áp dụng riêng cho từng hàng ([[Softmax]]): hàng $$i$$ trở thành $$n$$ trọng số dương có tổng bằng 1, cho biết token $$i$$ chú ý đến mỗi token bao nhiêu.
6. $$(n \times n)(n \times d_v) = n \times d_v$$: hàng $$i$$ của output là trung bình có trọng số của các hàng của $$V$$.

Với $$n = 6$$, $$d = 16$$ và $$d_k = d_v = 8$$: $$Q$$, $$K$$ và $$V$$ có kích thước $$6 \times 8$$, ma trận điểm số là $$6 \times 6$$, và output là $$6 \times 8$$. Giờ mỗi bước đều nói lên một điều bạn kiểm tra được, và một phỏng đoán sai (chẳng hạn softmax theo cột thay vì theo hàng) sẽ lộ ra qua các trọng số có tổng theo hàng khác 1.

## Tái tạo một kết quả {#reproducing-a-result}

Với một bài báo bạn sẽ xây dựng tiếp, hãy tái tạo con số chính của nó trước khi thay đổi bất cứ điều gì. Nếu phiên bản baseline của bạn thấp hơn bài báo 2 điểm, mọi so sánh về sau đều thừa hưởng khoảng chênh đó. Hãy làm theo các bước có chi phí tăng dần:

1. **Tìm code.** Abstract hoặc một chú thích cuối trang thường có đường link; nếu không, hãy tìm tiêu đề bài trên GitHub. Tìm một tag hay release khớp với phiên bản của bài báo.
2. **Đánh giá checkpoint đã công bố** bằng script đánh giá đã công bố. Nếu bước này không cho ra con số trong bảng, vấn đề nằm ở dữ liệu, tiền xử lý hoặc metric, không nằm ở huấn luyện, và đó là loại vấn đề rẻ nhất để tìm ra.
3. **Huấn luyện lại với config đã công bố**, trước tiên ở quy mô nhỏ để xem đường loss có giống của họ không, rồi ở quy mô đầy đủ với vài seed.
4. **So sánh** trung bình và độ dao động của bạn với con số của bài báo. Một kết quả nằm trong khoảng dao động giữa các seed là một lần tái tạo thành công ([[Experiments and Statistics]]).
5. **Ghi cố định môi trường** (phiên bản package, CUDA, image; xem [[CUDA, Drivers and Python Environments]] và [[Containers and Docker]]) để sau này còn chạy lại được.

### Khoảng cách giữa bài báo và repo {#the-gap-between-paper-and-repo}

Bài báo và repository của nó thường không khớp nhau, và repository thường mới là thứ đã tạo ra các con số. Những khác biệt điển hình:

- **Giá trị mặc định** trong code khác với siêu tham số trong bài, hoặc phụ lục của bài liệt kê giá trị cho một tập dữ liệu khác.
- **Các mẹo không được nhắc tới**: trung bình động hàm mũ (EMA) của trọng số, gradient clipping, warmup cho learning rate, label smoothing, augmentation lúc test, một độ phân giải đầu vào khác.
- **Chi tiết đánh giá**: một cách cài đặt metric khác, cách tách token hay hậu xử lý khác; đánh giá trên tập validation; checkpoint được chọn theo điểm test.
- **Quy mô**: số GPU khác làm thay đổi batch size tổng, tức batch trên mỗi GPU nhân với số GPU. Với 32 mẫu mỗi GPU, 8 GPU cho batch 256, còn 2 GPU chỉ cho 64. Khi đó learning rate đã chỉnh cho 256 có thể không còn hợp với lần chạy của bạn.
- **Phần mềm**: phiên bản thư viện thay đổi giá trị mặc định, cách tính số học và đôi khi cả kết quả.

Hãy đọc các issue của repository trước khi bắt đầu: rất có thể ai đó đã hỏi vì sao con số không khớp. Khi không thể thu hẹp được một khoảng chênh, hãy báo con số của bạn cạnh con số của bài báo và nói rõ bạn đã thay đổi những gì. Nếu có điều gì thực sự không rõ, tác giả thường sẵn lòng trả lời một câu hỏi cụ thể.

## Tìm bài báo {#finding-papers}

- **arXiv** chứa phần lớn preprint ML, xếp theo các chuyên mục như cs.LG (machine learning), cs.CV, cs.CL và stat.ML, với danh sách bài mới vào mỗi ngày làm việc. Preprint không qua bình duyệt; hãy xem lịch sử các phiên bản và liệu bài báo sau đó có được đăng ở hội nghị hay tạp chí nào không.
- **Semantic Scholar** và **Google Scholar** cho biết ai trích dẫn một bài báo và cho phép đặt thông báo. Semantic Scholar còn đánh dấu những trích dẫn thực sự xây dựng tiếp trên bài báo chứ không chỉ nhắc đến nó.
- **OpenReview** công bố các bài phản biện, phản hồi của tác giả và quyết định của những hội nghị như ICLR. Đọc phản biện của một bài báo là cách tuyệt vời để thấy điểm yếu của nó qua con mắt của chuyên gia.
- **Papers with Code**, từ năm 2018 đã nối các bài báo với code của chúng và với bảng xếp hạng benchmark, đã bị Meta đóng cửa vào năm 2025, và địa chỉ của nó nay dẫn tới các trang bài báo của Hugging Face. Các bảng xếp hạng của nó cũng để lại một bài học: những con số đặt cạnh nhau thường đạt được với dữ liệu bổ sung, pretraining hay tài nguyên tính toán khác nhau.
- **Lần theo trích dẫn** là cách đáng tin nhất. Đi ngược qua danh sách tài liệu tham khảo của một bài để tới những công trình nó dựa vào, và đi xuôi qua mục "được trích dẫn bởi" để tới những công trình đã dựa trên nó.

Với một lĩnh vực mới, lời khuyên của Keshav là tìm ba đến năm bài báo gần đây được trích dẫn nhiều, đọc lượt đầu từng bài, và đọc phần related work của chúng. Những bài báo và tác giả được nhiều bài trong số đó cùng trích dẫn là những cái tên then chốt, và những hội nghị nơi họ đăng bài là nơi nên tìm thêm. Một bài tổng quan gần đây, nếu có, cho bạn tấm bản đồ của cả lĩnh vực chỉ trong một lần đọc.

## Ghi chép {#keeping-notes}

Một bài báo đọc xong mà không ghi lại gì thì phần lớn sẽ bị quên trong vài tuần. Một ghi chú ngắn cho mỗi bài, đặt ở một nơi tìm kiếm được (một thư mục file văn bản, một phần mềm quản lý tài liệu tham khảo, một wiki), giúp việc đọc tích lũy dần. Một mẫu dùng được cho phần lớn bài báo:

- **Tham khảo**: tác giả, tiêu đề, nơi đăng, năm, link tới bài báo và code.
- **Trong một câu**: bài báo làm gì và tuyên bố gì, nói bằng lời của bạn.
- **Bài toán**: đang giải quyết điều gì, và vì sao các phương pháp trước chưa đủ.
- **Phương pháp**: ba đến năm dòng, với phương trình then chốt và kích thước các ký hiệu của nó.
- **Bằng chứng**: con số chính, kèm tập dữ liệu, baseline mà nó vượt qua, số seed và tài nguyên tính toán.
- **Nghi ngờ**: những gì chưa được cho thấy, những dấu hiệu đáng ngờ bạn để ý.
- **Cho tôi**: bạn sẽ dùng lại gì, sẽ thử gì, những câu hỏi còn mở.

Hãy viết ghi chú ngay sau lượt hai, khi bài báo còn mới trong đầu. Dòng "Nghi ngờ" về sau là dòng giá trị nhất, khi bạn phải quyết định có nên giao phó cho bài báo đó nhiều tuần công sức của mình hay không.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn có 20 bài báo từ một lần tìm kiếm và một buổi chiều. Bạn dùng thời gian thế nào?</summary>

Đọc lượt đầu cả 20 bài (mỗi bài năm đến mười phút, tổng cộng khoảng hai đến ba giờ), trả lời năm chữ C và ghi lại bài nào quan trọng với câu hỏi của bạn. Chọn hai hoặc ba bài liên quan nhất để đọc lượt hai. Lượt ba để sau, chỉ cho bài bạn sẽ xây dựng tiếp.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một bài báo báo phương pháp của nó đạt 85.4 so với 85.1 của một baseline lấy từ bài báo khác, không có error bar. Bạn muốn biết gì trước khi tin vào cải thiện đó?</summary>

Độ dao động giữa các seed lớn đến đâu (và đã chạy bao nhiêu seed), baseline có được chạy trên cùng cách chia dữ liệu với cùng tiền xử lý và ngân sách tinh chỉnh không, và tài nguyên tính toán cùng kích thước của phương pháp so ra sao. Khoảng cách 0.3 điểm nhỏ hơn độ dao động thường gặp giữa các seed, nên thiếu những thông tin đó thì bảng không cho thấy cải thiện nào.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong $$\operatorname{softmax}(Q K^\top / \sqrt{d_k})\, V$$ với 10 token, $$d_k = 64$$ và $$d_v = 32$$, ma trận điểm số và output có kích thước bao nhiêu?</summary>

$$Q, K \in \mathbb{R}^{10 \times 64}$$ cho điểm số $$Q K^\top \in \mathbb{R}^{10 \times 10}$$; với $$V \in \mathbb{R}^{10 \times 32}$$, output có kích thước $$10 \times 32$$ (xem [Đọc phần toán](#reading-the-math)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn chạy checkpoint tác giả công bố với script đánh giá của họ và được thấp hơn bài báo 2 điểm. Có đáng huấn luyện lại mô hình không?</summary>

Chưa. Con số này không liên quan gì đến huấn luyện, nên khoảng chênh phải đến từ dữ liệu (phiên bản, tiền xử lý, cách chia), code đánh giá hoặc môi trường. Hãy tìm ra nó trước; nó cũng sẽ ảnh hưởng tới mọi mô hình bạn huấn luyện.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một bảng ablation cho phương pháp đầy đủ đạt 84.6 ± 0.2 và phương pháp bỏ thành phần X đạt 84.4 ± 0.3 (độ lệch chuẩn trên 3 seed). Bảng nói gì về X?</summary>

Rất ít. Chênh lệch 0.2 không lớn hơn độ dao động giữa các seed, nên bảng không cho biết X có giúp ích không. Cần thêm seed, một phép so sánh theo cặp trên cùng các seed, hoặc một bối cảnh mà X lẽ ra phải quan trọng hơn, mới đủ để ủng hộ tuyên bố rằng X quan trọng.

</details>

## Tìm hiểu thêm {#learn-more}

- [S. Keshav, How to Read a Paper](http://ccr.sigcomm.org/online/files/p83-keshavA.pdf): bản gốc dài hai trang của phương pháp ba lượt và quy trình tìm tài liệu, ACM SIGCOMM Computer Communication Review, 2007. [Bản sửa đổi năm 2016](https://svr-sk818-web.cl.cam.ac.uk/keshav/papers/07/paper-reading.pdf) của chính tác giả ước tính thời gian dài hơn và khuyên tìm những bài được trích dẫn nhiều ở bước tìm tài liệu.
- [Lipton and Steinhardt, Troubling Trends in Machine Learning Scholarship](https://arxiv.org/abs/1807.03341): bốn khuynh hướng cần để ý khi đọc, từ những cải thiện không được giải thích đến lối viết "làm màu bằng toán" (mathiness).
- [Henderson et al., Deep Reinforcement Learning that Matters](https://arxiv.org/abs/1709.06560): seed, cách cài đặt và cách báo cáo làm thay đổi kết luận như thế nào.
- [Melis, Dyer and Blunsom, On the State of the Art of Evaluation in Neural Language Models](https://arxiv.org/abs/1707.05589): một baseline được tinh chỉnh kỹ đặt cạnh các kiến trúc mới hơn, một hình mẫu của so sánh công bằng.
- [Pineau et al., Improving Reproducibility in Machine Learning Research](https://arxiv.org/abs/2003.12206): chương trình tái tạo kết quả của NeurIPS 2019 và checklist của nó, một danh sách tốt về những gì một bài báo nên báo cáo.
