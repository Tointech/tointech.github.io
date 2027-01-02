---
title: Reading Papers
subtitle: "Cách đọc bài báo khoa học"
updated: 2027-01-02
subcategory: craft
order: 1
tags: [experiments, papers]
aliases: [How to Read a Paper, Three-Pass Method, Literature Review]
---
> **Vì sao quan trọng?** Mỗi tháng có hàng nghìn bài báo machine learning mới, và một nhà nghiên cứu cùng lúc dựa trên vài chục bài trong số đó. Đọc từng bài từ đầu đến cuối thì quá chậm, còn tin mọi abstract thì rất đắt: một phương pháp được chọn chỉ vì accuracy cao hơn 0.3 điểm phần trăm, mà không ai nói điểm số dao động bao nhiêu giữa các lần chạy, có thể làm mất nhiều tháng. Đọc tốt nghĩa là nhanh chóng quyết định bài nào đáng bỏ thời gian, rút ra điều bài báo thực sự chứng minh (khác với điều nó tuyên bố), kiểm tra bằng chứng trong các bảng của nó, và biến những bài quan trọng thành code tái tạo được các con số của chúng.

**Cần biết trước:** [[Experiments and Statistics]] · [[Train, Validation and Test Sets]] · [[Evaluation Metrics]] · [[Hyperparameter Tuning]]<br>**Đọc tiếp:** [[Debugging Training]] · [[Containers and Docker]] · [[Data Quality]] · [[Distribution Shift]] · [[Experiment Tracking and Reproducibility]]
{: .nb-path}

## Cấu trúc của một bài báo ML {#the-anatomy-of-an-ml-paper}

Phần lớn bài báo machine learning đi theo cùng một bố cục, và mỗi phần trả lời một câu hỏi khác nhau. Biết bố cục này, bạn biết phải nhìn vào đâu.

- **Tiêu đề và abstract**: tuyên bố chính trong một đoạn. Bài toán gì, phương pháp gì, tốt hơn bao nhiêu, trên dữ liệu nào.
- **Phần mở đầu** (introduction): vì sao bài toán quan trọng, các công trình trước còn thiếu gì, và thường ở cuối là một danh sách gạch đầu dòng các **đóng góp** (contributions). Danh sách đó là lời tự nhận của bài báo về những gì nó nên được đánh giá.
- **Các công trình liên quan** (related work): bài báo tự đặt mình ở đâu so với các công trình khác. Đôi khi phần này nằm ngay sau phần mở đầu, đôi khi ngay trước phần kết luận.
- **Phương pháp**: mô hình, hàm mất mát, thuật toán, với các phương trình chính và thường một hình tổng quan. Ký hiệu được định nghĩa ở đây, nhiều khi chỉ trong một câu rất dễ bỏ sót.
- **Thí nghiệm**: các tập dữ liệu và cách chia chúng thành dữ liệu huấn luyện, validation và test; các **baseline** (những phương pháp có sẵn được đem ra so sánh); các metric (những điểm số được dùng, chẳng hạn accuracy); chi tiết huấn luyện; bảng kết quả chính; rồi đến các **ablation** (chạy lại phương pháp khi bỏ đi từng phần một) và phần phân tích.
- **Hạn chế và kết luận**: những gì phương pháp không làm được. Nhiều hội nghị và tạp chí nay yêu cầu một mục về hạn chế và một checklist. Checklist này hỏi chẳng hạn người khác có lặp lại được các thí nghiệm không, và chúng tốn bao nhiêu thời gian tính toán.
- **Tài liệu tham khảo**, rồi đến **phụ lục** (supplementary material): siêu tham số, kết quả bổ sung, chứng minh, chi tiết tập dữ liệu. Nếu muốn tự lặp lại các thí nghiệm, bạn cần phụ lục nhất, vì chỉ thiếu một thiết lập cũng có thể làm kết quả thay đổi.

Bạn không cần đọc các phần này theo thứ tự in trong bài. Hãy đọc trước những phần nêu tuyên bố chính: tiêu đề, abstract, mở đầu và kết luận. Chỉ đọc các phần chi tiết, như phương pháp và phụ lục, nếu sau đó tuyên bố ấy vẫn có vẻ liên quan đến bạn và đáng tin.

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
<figcaption>Hình 1. Phương pháp ba lượt, theo Keshav (2007). Mỗi lượt đọc nhiều phần hơn của bài báo và kỹ hơn; ô trống nghĩa là "bỏ qua". Với phần lớn bài báo bạn dừng sau lượt đầu, với một số bài thì dừng sau lượt hai, và chỉ vài bài bạn sẽ dựa vào để làm tiếp mới được đọc lượt ba.</figcaption>
</figure>

### Lượt đầu: năm đến mười phút {#first-pass-five-to-ten-minutes}

Đọc kỹ tiêu đề, abstract và phần mở đầu; đọc tiêu đề các mục và mục con nhưng không đọc gì bên dưới; đọc phần kết luận; lướt qua danh sách tài liệu tham khảo và đánh dấu những bài bạn đã biết. Với bài báo ML, người ta hay xem thêm hình chính và bảng kết quả chính. Cuối lượt này, bạn phải trả lời được **năm chữ C** của Keshav:

1. **Category** (loại): đây là kiểu bài báo gì? Một phương pháp mới, một benchmark (bài toán chung có sẵn dữ liệu và cách chấm điểm) hay tập dữ liệu, một bài phân tích, một hệ thống, hay một bài tổng quan (điểm lại các bài báo khác)?
2. **Context** (bối cảnh): nó liên quan đến những bài báo nào khác, và dựa trên những ý tưởng nào?
3. **Correctness** (tính đúng đắn): những điều bài báo mặc nhiên coi là đúng có vẻ đúng không? Chẳng hạn, một phương pháp có thể giả định rằng mọi nhãn huấn luyện đều chính xác.
4. **Contributions** (đóng góp): các đóng góp chính là gì, nói bằng lời của bạn?
5. **Clarity** (độ rõ ràng): bài viết có rõ ràng không?

Rồi quyết định: dừng ở đây (phần lớn bài báo), đọc tiếp ngay, hay đưa vào danh sách để đọc sau. Khi tìm tài liệu về một chủ đề, hãy đọc lượt đầu mọi bài bạn tìm được, và chưa đọc sâu hơn bài nào cho đến khi đã xem hết.

### Lượt hai: tối đa một giờ {#second-pass-up-to-an-hour}

Đọc cả bài một cách cẩn thận nhưng bỏ qua chứng minh và các bước biến đổi. Ghi chú ngắn bên lề: các ý chính, các câu hỏi, những thuật ngữ bạn chưa biết. Dành thời gian thật sự cho hình và bảng, vì bằng chứng nằm ở đó (xem [Đọc hình và bảng](#reading-figures-and-tables)). Đánh dấu những bài được trích dẫn mà bạn cần đọc để có kiến thức nền.

Sau lượt hai, bạn phải tóm tắt được lập luận của bài báo, kèm bằng chứng hỗ trợ, cho một người khác. Nếu có phần vẫn chưa rõ, nguyên nhân có thể là kiến thức nền còn lạ, một tuyên bố chưa được chứng minh, hoặc bài viết dở. Hãy xác định là nguyên nhân nào trước khi bỏ thêm thời gian, vì mỗi trường hợp cần một cách xử lý khác: thiếu kiến thức nền thì tìm giáo trình hoặc bài báo trước đó, tuyên bố chưa được chứng minh thì nghi ngờ nó hơn, còn bài viết dở thì xem code hoặc một bài báo khác.

### Lượt ba: dựng lại bài báo {#third-pass-rebuild-it}

Lượt ba dành cho những bài bạn sẽ xây dựng tiếp, cài đặt lại hoặc phản biện. Keshav mô tả nó như việc cài đặt lại bài báo trong đầu: bắt đầu từ cùng các giả định, tự dựng lại phương pháp và các lập luận chính, rồi so phiên bản của bạn với của tác giả. Đi qua từng phương trình (kiểm tra xem kích thước các vector và ma trận có khớp nhau không, xem [Đọc phần toán](#reading-the-math)), kiểm tra từng lựa chọn trong thí nghiệm, và tự hỏi điều gì chưa được cho thấy. Bản năm 2007 của Keshav ước tính lượt này mất bốn đến năm giờ với người mới và khoảng một giờ với người đọc có kinh nghiệm. Bản sửa đổi năm 2016 của ông kém lạc quan hơn: nhiều giờ với người mới, và hơn một hai giờ ngay cả với người đọc có kinh nghiệm. Với một bài báo ML có code, lượt ba thường kéo dài sang cả việc chạy code đó.

## Đọc hình và bảng {#reading-figures-and-tables}

Phần lớn bằng chứng của bài báo nằm trong bảng kết quả, nên hãy đọc nó thật chậm. Trong mục này, điểm số là accuracy tính bằng phần trăm, và "một điểm" là một điểm phần trăm: đi từ 83.0% lên 84.0% là tăng 1 điểm. Hãy đi qua bảng với những câu hỏi sau:

- **Baseline.** Chúng có phải là các phương pháp mạnh nhất hiện tại, hay là những phương pháp cũ và yếu hơn? Chúng có được chạy lại trong cùng điều kiện không (cùng dữ liệu, cùng thời gian huấn luyện, cùng công sức chọn các thiết lập như learning rate)? Hay các con số được chép từ những bài báo khác, vốn có thể đã chia hoặc chuẩn bị dữ liệu theo cách khác, hoặc huấn luyện lâu hơn?
- **Độ dao động.** Huấn luyện cùng một mô hình hai lần cho hai điểm số khác nhau, vì trọng số ban đầu và thứ tự dữ liệu là ngẫu nhiên. **Seed** là con số cố định sự ngẫu nhiên này, nên "3 seed" nghĩa là ba lần chạy chỉ khác nhau do may rủi. Bảng có cho biết các lần chạy chênh nhau bao nhiêu không, chẳng hạn 83.0 ± 0.4? Nếu có, dấu ± đó là gì? Độ lệch chuẩn cho biết một lần chạy thường cách giá trị trung bình bao xa. Sai số chuẩn cho biết chính giá trị trung bình chưa chắc chắn đến đâu, và nó nhỏ hơn: bằng độ lệch chuẩn chia cho căn bậc hai của số lần chạy, tức chỉ còn một nửa nếu có 4 lần chạy. Nếu hoàn toàn không có dấu ±, bạn không phân biệt được cải thiện thật với nhiễu do seed, tức những chênh lệch chỉ do may rủi. [[Experiments and Statistics]] cho thấy chênh lệch giữa các seed vài phần mười điểm là chuyện thường.
- **Tài nguyên tính toán và kích thước.** Mô hình có bao nhiêu tham số (những con số được học), tốn bao nhiêu giờ GPU (một giờ GPU là một GPU chạy trong một giờ), và dùng bao nhiêu dữ liệu huấn luyện? Mô hình lớn hơn, huấn luyện lâu hơn thường đạt điểm cao hơn dù ý tưởng phía sau là gì. Vì vậy một phương pháp tốt hơn *và* lớn gấp bốn lần chưa cho thấy cải thiện đến từ ý tưởng chứ không phải từ kích thước.
- **Ablation.** Khi bỏ một thành phần mới, điểm có giảm nhiều hơn độ dao động giữa các seed không? Giả sử độ dao động đó là 0.3 điểm và mọi dòng của bảng ablation chỉ cách phương pháp đầy đủ không quá 0.2 điểm. Khi đó bảng không đưa ra bằng chứng nào rằng một phần riêng lẻ là quan trọng, dù phần chữ có khẳng định gì đi nữa.
- **Tập dữ liệu, cách chia và metric.** Điểm được đo trên tập test chính thức của tập dữ liệu hay trên một tập do tác giả tự tạo? Đó là metric nào, và tính ra sao? Hai bài báo có thể cùng báo "accuracy" trên một tập dữ liệu mà vẫn không so sánh được với nhau, vì một bài dùng ảnh lớn hơn hoặc gộp một số lớp lại ([[Evaluation Metrics]]).
- **Đồ thị.** Đọc các trục trước khi đọc đường cong: nếu trục y chỉ chạy từ 80 đến 85, chênh lệch 1 điểm chiếm một phần năm chiều cao. Trên thang log, những khoảng bằng nhau nghĩa là những tỉ lệ bằng nhau, nên bước từ 100 lên 200 trông không lớn hơn bước từ 1 lên 2. Đường cong thường được vẽ kèm một dải bóng mờ cho thấy độ dao động qua nhiều lần chạy. Nếu không có dải đó và chú thích không nói đã lấy trung bình bao nhiêu lần chạy, hãy coi đó là một lần chạy.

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
<figcaption>Hình 2. Những câu hỏi nên đặt ra cho một bảng kết quả, trên một ví dụ bịa ra. "Acc." là accuracy, cột tham số tính bằng triệu (M), "GPU-h" là số giờ GPU, còn [12] là một bài báo được trích dẫn. Phương pháp mới ("Của chúng tôi") cao hơn baseline chạy lại 84.6 − 83.0 = 1.6 điểm. Con số này gấp nhiều lần các giá trị ± là 0.2 và 0.4, nên khó có thể chỉ do may rủi. Nhưng phương pháp cũng dùng gấp 86 / 25 ≈ 3.4 lần số tham số và gấp 320 / 40 = 8 lần số giờ GPU. Bỏ module mới X đi chỉ làm điểm giảm 84.6 − 84.4 = 0.2 điểm, không hơn các giá trị ± của hai dòng đó, nên bảng này không cho thấy module đó quan trọng.</figcaption>
</figure>

## Dấu hiệu đáng ngờ {#red-flags}

Không dấu hiệu nào dưới đây chứng minh một bài báo sai, nhưng mỗi dấu hiệu là một lý do để bớt tin vào tuyên bố của nó:

- **Không báo độ dao động.** Mỗi phương pháp chỉ một con số, cải thiện vài phần mười điểm, và không một lời nào về seed. Henderson và cộng sự (2018) cho thấy điều này trong deep reinforcement learning, nơi một mạng nơ-ron học qua thử và sai. Họ chạy *cùng một* thuật toán với mười seed rồi lấy trung bình theo hai nhóm, mỗi nhóm năm seed. Hai đường học trung bình (điểm số theo thời gian huấn luyện) trông như của hai phương pháp khác nhau.
- **Phương pháp mới được tinh chỉnh, baseline thì không.** Tác giả thử nhiều thiết lập (siêu tham số, chẳng hạn learning rate) cho phương pháp mới và giữ lại cái tốt nhất. Các baseline thì chạy với thiết lập mặc định, hoặc con số của chúng được chép từ bài cũ. Khi đó một phần cải thiện chỉ đến từ việc thử nhiều hơn. Melis và cộng sự (2018) tinh chỉnh cẩn thận một LSTM tiêu chuẩn, loại mạng cũ đọc văn bản từng token một, và nó thắng nhiều kiến trúc language model mới hơn. Lucic và cộng sự (2018) so sánh các GAN, những mô hình học sinh ảnh bằng cách tìm cách đánh lừa một mạng thứ hai. Khi mọi biến thể có cùng ngân sách tinh chỉnh (cùng số thiết lập được thử), không biến thể nào họ thử nghiệm thắng một cách nhất quán GAN "non-saturating" trong bài báo gốc năm 2014. Xem [[Hyperparameter Tuning]].
- **Tinh chỉnh trên tập test.** Tác giả nhìn điểm trên tập test để chọn một thứ gì đó: siêu tham số, **checkpoint** (bộ trọng số được lưu tại một thời điểm huấn luyện), hoặc ngưỡng mà trên đó một dự đoán được tính là "có". Dùng lại một tập test qua rất nhiều thí nghiệm cũng dẫn đến điều tương tự. Nếu bạn thử 20 phiên bản rồi báo điểm test cao nhất, một phần của điểm đó là may mắn, và trên dữ liệu mới nó thường sẽ thấp hơn ([[Train, Validation and Test Sets]] tính xem thấp hơn bao nhiêu). Hãy để ý những bài không nhắc đến tập validation, hoặc báo kết quả của "epoch tốt nhất", tức lượt đi qua dữ liệu huấn luyện mà sau đó điểm test tình cờ cao nhất.
- **Ví dụ được chọn lọc.** Những hình đưa ra từng ví dụ thay vì điểm số (ảnh sinh ra, câu trả lời mẫu, bản đồ cho thấy mô hình "nhìn" vào đâu trong ảnh) thường là những trường hợp tác giả chọn vì trông đẹp. Hãy tìm các ví dụ ngẫu nhiên hoặc ví dụ thất bại, thường nằm trong phụ lục; nếu không có, hãy coi những ví dụ được đưa ra là tốt nhất.
- **Cải thiện đến từ nguồn không được nêu.** Bài báo giới thiệu một kiến trúc mới, nhưng mô hình mới còn được huấn luyện lâu hơn, trên nhiều dữ liệu hơn, hoặc với nhiều **augmentation** hơn (các bản sao bị thay đổi ngẫu nhiên của mẫu huấn luyện, chẳng hạn ảnh lật ngang). Bất cứ điều nào trong số đó cũng có thể giải thích điểm số cao hơn. Lipton và Steinhardt (2018) gọi đây là việc không xác định được nguồn gốc của cải thiện thực nghiệm. Một ablation tốt trả lời được câu hỏi này: nó cho kiến trúc cũ hưởng cùng thời gian huấn luyện dài hơn và cùng dữ liệu, rồi cho thấy cải thiện còn lại bao nhiêu.
- **Tuyên bố rộng hơn bằng chứng.** Bài báo gọi phương pháp của mình là "bền vững" hay "tổng quát", hoặc nói mô hình "hiểu" điều gì đó, nhưng chỉ thử trên một tập dữ liệu hoặc với một kích thước mô hình. Khi đó bằng chứng chỉ đúng cho tập dữ liệu hoặc kích thước ấy.

## Đọc phần toán {#reading-the-math}

Phương trình trông dày đặc vì mỗi ký hiệu mang nhiều thông tin cùng lúc: nó là loại đối tượng gì, kích thước của nó (bao nhiêu hàng, bao nhiêu cột), và nó phụ thuộc vào cái gì. Hãy đọc chậm, từng ký hiệu một, và ghi các thông tin đó ra:

1. **Liệt kê mọi ký hiệu** cùng bản chất của nó: số vô hướng (scalar, một con số đơn lẻ), vector, ma trận, tập hợp, hàm, hay phân phối xác suất. Tìm câu định nghĩa nó; bài báo thường chỉ định nghĩa ký hiệu một lần, trong phần phương pháp hoặc một đoạn về ký hiệu.
2. **Ghi kích thước** của mọi vector và ma trận bằng chữ. Các lựa chọn phổ biến là $$n$$ cho số ví dụ hoặc số token (mẩu văn bản, cỡ một từ), $$d$$ cho số thành phần của mỗi vector, và $$k$$ cho số lớp.
3. **Kiểm tra mọi phép toán** với các kích thước. Trong tích $$AB$$, số cột của $$A$$ phải bằng số hàng của $$B$$: ma trận $$2 \times 3$$ nhân ma trận $$3 \times 5$$ cho ma trận $$2 \times 5$$. Một tổng theo $$i$$, chẳng hạn $$\sum_i A_{ij}$$, cộng các hàng lại, nên kết quả không còn phụ thuộc vào $$i$$: mỗi cột $$j$$ còn lại một con số. Có những hàm biến mỗi hàng thành một hàng mới có cùng độ dài, và khi đó kích thước giữ nguyên.
4. **Tìm xem các chỉ số nghĩa là gì.** Chỉ số dưới thường chỉ một thành phần: $$x_2$$ là thành phần thứ hai của $$\mathbf{x}$$. Chỉ số trên trong ngoặc thường chỉ một ví dụ: $$\mathbf{x}^{(2)}$$ là ví dụ huấn luyện thứ hai, không phải bình phương. Chữ thường in đậm thường là vector, chữ hoa là ma trận ([[Vectors]], [[Matrices]]). Dấu $$\odot$$ nghĩa là nhân từng thành phần với nhau: $$(1, 2) \odot (3, 4) = (3, 8)$$. Không phải bài báo nào cũng theo các thói quen này, nên hãy dựa vào định nghĩa của chính bài đó.
5. **Thay số nhỏ vào** rồi tính kết quả bằng tay. Nếu bạn sẽ dùng chính phương trình đó, hãy viết nó thành code, và sau mỗi bước kiểm tra xem kết quả có đúng kích thước bạn mong đợi không (assert).

**Tính tay.** Lấy phương trình của [[Attention]], bước trong Transformer mà mỗi token thu thập thông tin từ các token khác:

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V .
$$

Phần chữ xung quanh cho biết $$Q = X W_Q$$ (các "query"), $$K = X W_K$$ (các "key") và $$V = X W_V$$ (các "value"). Ở đây $$X$$ chứa mỗi token một hàng, còn $$W_Q$$, $$W_K$$ và $$W_V$$ là các ma trận trọng số được học. $$d_k$$ là độ dài của một query hoặc một key, còn $$d_v$$ là độ dài của một value. Giờ hãy ghi kích thước ra, trong đó $$\mathbb{R}^{n \times d}$$ nghĩa là "một ma trận số thực có $$n$$ hàng và $$d$$ cột":

1. $$X \in \mathbb{R}^{n \times d}$$: $$n$$ token, mỗi token là một vector $$d$$ chiều.
2. $$W_Q, W_K \in \mathbb{R}^{d \times d_k}$$ và $$W_V \in \mathbb{R}^{d \times d_v}$$, nên $$Q, K \in \mathbb{R}^{n \times d_k}$$ và $$V \in \mathbb{R}^{n \times d_v}$$.
3. $$K^\top$$ là $$K$$ sau khi đổi hàng thành cột, $$K^\top \in \mathbb{R}^{d_k \times n}$$, nên $$Q K^\top \in \mathbb{R}^{n \times n}$$: mỗi cặp (token query, token key) có một điểm số.
4. $$\sqrt{d_k}$$ là một con số. Mọi điểm số đều được chia cho nó, nên kích thước vẫn là $$n \times n$$.
5. [[Softmax]] biến một dãy số thành các trọng số dương có tổng bằng 1. Nó được áp dụng riêng cho từng hàng, nên hàng $$i$$ trở thành $$n$$ trọng số cho biết token $$i$$ lấy bao nhiêu từ mỗi token.
6. Ma trận trọng số $$n \times n$$ nhân với $$V$$, có kích thước $$n \times d_v$$, cho output có kích thước $$n \times d_v$$. Hàng $$i$$ của output là trung bình có trọng số của các hàng của $$V$$.

Giờ thay vào các con số tự chọn, chẳng hạn một câu gồm $$n = 6$$ token với $$d = 16$$ và $$d_k = d_v = 8$$. $$X$$ là $$6 \times 16$$ và $$W_Q$$ là $$16 \times 8$$, nên $$Q$$ là $$6 \times 8$$, và $$K$$, $$V$$ cũng vậy. Ma trận điểm số là $$(6 \times 8)(8 \times 6) = 6 \times 6$$, còn output là $$(6 \times 6)(6 \times 8) = 6 \times 8$$. Bạn có thể kiểm tra từng kích thước này trong code. Kiểm tra kích thước không tìm ra mọi lỗi: softmax theo cột thay vì theo hàng cũng cho một ma trận $$6 \times 6$$. Lỗi đó lộ ra ở giá trị, vì khi ấy các trọng số trong một hàng không còn có tổng bằng 1.

## Tái tạo một kết quả {#reproducing-a-result}

Với một bài báo bạn sẽ xây dựng tiếp, hãy tái tạo con số chính của nó trước khi thay đổi bất cứ điều gì. Giả sử bài báo báo 83 điểm còn bản của bạn chỉ đạt 81. Nếu sau đó bạn thêm ý tưởng của mình và được 82.5, trông như tăng 1.5 điểm, nhưng bạn vẫn thấp hơn phương pháp gốc. Có thể bạn chỉ vừa bù lại một phần lỗi trong bản của mình. Hãy làm theo các bước có chi phí tăng dần:

1. **Tìm code.** Abstract hoặc một chú thích cuối trang thường có đường link; nếu không, hãy tìm tiêu đề bài trên GitHub. Tìm một tag hay release khớp với phiên bản của bài báo.
2. **Đánh giá checkpoint đã công bố** (bộ trọng số tác giả đã huấn luyện) bằng script đánh giá đã công bố. Bước này không huấn luyện gì cả. Vì vậy nếu nó không cho ra con số trong bảng, vấn đề nằm ở dữ liệu, cách chuẩn bị dữ liệu, metric hoặc phần mềm đã cài. Đây cũng là bước rẻ nhất để lặp lại trong lúc tìm nguyên nhân, vì không cần huấn luyện.
3. **Huấn luyện lại với config đã công bố** (file liệt kê các thiết lập huấn luyện). Trước tiên chạy ngắn và xem loss có giảm giống như trong log hoặc đồ thị huấn luyện của họ không, nếu họ có công bố. Sau đó huấn luyện đủ độ dài với vài seed.
4. **So sánh** trung bình và độ dao động của bạn với con số của bài báo. Nếu các lần chạy của bạn cho 83.0 ± 0.4 và bài báo báo 83.3, chênh lệch 0.3 nằm trong độ dao động giữa các seed, và việc tái tạo đã thành công. Nếu bài báo báo 85.0 thì vẫn còn điều gì đó khác nhau ([[Experiments and Statistics]]).
5. **Cố định môi trường**, tức ghi lại phiên bản chính xác của mọi thứ đã cài: các package Python, CUDA (phần mềm cho phép chương trình dùng GPU) và container image nếu có dùng (một file chứa toàn bộ hệ thống đã cài; xem [[CUDA, Drivers and Python Environments]] và [[Containers and Docker]]) để sau này còn chạy lại được.

### Khoảng cách giữa bài báo và repo {#the-gap-between-paper-and-repo}

Bài báo và repository của nó (phần code được công bố) thường không khớp nhau. Khi đó code thường đáng dựa vào hơn, vì các con số được tạo ra bằng cách chạy nó. Những khác biệt điển hình:

- **Giá trị mặc định** trong code khác với siêu tham số trong bài, hoặc phụ lục của bài liệt kê giá trị cho một tập dữ liệu khác.
- **Những bước bài báo không nhắc tới**, chẳng hạn:
  - lấy trung bình động của trọng số qua các bước huấn luyện gần nhất, dùng thay cho trọng số cuối cùng;
  - gradient clipping, tức thu ngắn một gradient quá dài;
  - warmup, tức bắt đầu với learning rate rất nhỏ rồi tăng dần trong những bước đầu;
  - label smoothing, tức huấn luyện hướng tới một xác suất như 0.9 cho lớp đúng thay vì 1;
  - augmentation lúc test, tức lấy trung bình dự đoán trên vài bản sao đã thay đổi của mỗi ảnh test;
  - ảnh đầu vào có kích thước khác với kích thước ghi trong bài.
- **Chi tiết đánh giá**: code tính metric hơi khác, tách văn bản thành token theo cách khác, hoặc làm sạch câu trả lời của mô hình trước khi chấm; nó đánh giá trên tập validation thay vì tập test; hoặc nó giữ lại checkpoint có điểm test cao nhất.
- **Quy mô**: số GPU khác làm thay đổi batch size tổng, tức số mẫu dùng cho mỗi lần cập nhật trọng số. Nó bằng batch trên mỗi GPU nhân với số GPU. Với 32 mẫu mỗi GPU, 8 GPU cho batch 256, còn 2 GPU chỉ cho 64. Khi đó learning rate đã chỉnh cho 256 có thể không còn hợp với lần chạy của bạn.
- **Phần mềm**: phiên bản mới của một thư viện có thể thay đổi một thiết lập mặc định hoặc cách làm tròn số, và đôi khi kéo theo cả kết quả.

Hãy đọc các issue của repository trước khi bắt đầu: rất có thể ai đó đã hỏi vì sao con số không khớp. Khi không thể thu hẹp được một khoảng chênh, hãy báo con số của bạn cạnh con số của bài báo và nói rõ bạn đã thay đổi những gì. Nếu có điều gì thực sự không rõ, tác giả thường sẵn lòng trả lời một câu hỏi cụ thể.

## Tìm bài báo {#finding-papers}

- **arXiv** chứa phần lớn preprint ML, tức những bài báo do chính tác giả đưa lên mạng. Chúng được xếp theo các chuyên mục như cs.LG (machine learning), cs.CV (thị giác máy tính), cs.CL (ngôn ngữ) và stat.ML (machine learning trong thống kê), với danh sách bài mới vào mỗi ngày làm việc. Một preprint không cần nhà nghiên cứu nào khác kiểm tra trước khi xuất hiện. Vì vậy hãy xem lịch sử các phiên bản để biết sau đó nó có được sửa không, và xem có hội nghị hay tạp chí nào nhận đăng nó không.
- **Semantic Scholar** và **Google Scholar** cho biết ai trích dẫn một bài báo và có thể gửi email cho bạn khi có bài mới trích dẫn nó. Semantic Scholar còn đánh dấu những trích dẫn thực sự xây dựng tiếp trên bài báo chứ không chỉ nhắc đến nó.
- **OpenReview** công bố các bài phản biện, phản hồi của tác giả và quyết định của những hội nghị như ICLR, một trong các hội nghị ML lớn hằng năm. Trong các phản biện, bạn đọc được những nhà nghiên cứu khác đã tìm thấy điểm yếu nào của bài báo và tác giả trả lời ra sao.
- **Papers with Code**, từ năm 2018 đã nối các bài báo với code của chúng và với các leaderboard (bảng xếp hạng phương pháp theo điểm trên một benchmark), đã bị Meta đóng cửa vào năm 2025. Địa chỉ của nó nay dẫn tới các trang bài báo của Hugging Face. Hãy cẩn thận với mọi bảng xếp hạng kiểu này: những con số đặt cạnh nhau thường đạt được với lượng dữ liệu huấn luyện bổ sung hoặc thời gian tính toán khác nhau.
- **Lần theo trích dẫn** còn tìm được những bài mà tìm theo từ khóa bỏ sót vì chúng gọi cùng một ý tưởng bằng từ khác. Đi ngược qua danh sách tài liệu tham khảo của một bài để tới những công trình nó dựa vào, và đi xuôi qua mục "được trích dẫn bởi" để tới những công trình đã dựa trên nó.

Với một lĩnh vực mới, lời khuyên của Keshav là tìm ba đến năm bài báo gần đây được trích dẫn nhiều, đọc lượt đầu từng bài, và đọc phần related work của chúng. Những bài báo và tác giả được nhiều bài trong số đó cùng trích dẫn là những cái tên then chốt. Hãy xem các kỳ gần đây của những hội nghị nơi họ đăng bài để tìm thêm. Nếu có một bài tổng quan gần đây, hãy bắt đầu từ nó, vì nó đã xếp sẵn các bài báo của lĩnh vực thành từng nhóm.

## Ghi chép {#keeping-notes}

Một bài báo đọc xong mà không ghi lại gì thì phần lớn sẽ bị quên trong vài tuần. Một ghi chú ngắn cho mỗi bài, đặt ở một nơi tìm kiếm được (một thư mục file văn bản, một phần mềm quản lý tài liệu tham khảo, một wiki), giúp bạn tra lại điều đã học thay vì phải đọc lại bài. Một mẫu dùng được cho phần lớn bài báo:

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

Đọc lượt đầu cả 20 bài, trả lời năm chữ C và ghi lại bài nào quan trọng với câu hỏi của bạn. Mỗi bài năm đến mười phút, tức từ 20 × 5 = 100 đến 20 × 10 = 200 phút, khoảng hai đến ba giờ. Dùng phần còn lại của buổi chiều để đọc lượt hai bài liên quan nhất, mất tối đa một giờ, và để một hai bài tiếp theo sang ngày khác. Lượt ba để sau, chỉ cho bài bạn sẽ xây dựng tiếp.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một bài báo báo phương pháp của nó đạt 85.4 so với 85.1 của một baseline lấy từ bài báo khác, không có error bar. Bạn muốn biết gì trước khi tin vào cải thiện đó?</summary>

Ba điều. Điểm số thay đổi bao nhiêu giữa các seed, và đã chạy bao nhiêu seed? Baseline có được thử trên cùng dữ liệu, chuẩn bị theo cùng một cách, và được tinh chỉnh kỹ ngang như vậy không? Hai mô hình so với nhau ra sao về kích thước và thời gian huấn luyện? Khoảng cách chỉ là 85.4 − 85.1 = 0.3 điểm, mà riêng seed cũng thường làm điểm xê dịch vài phần mười. Thiếu những thông tin đó, bảng không cho thấy một cải thiện thật.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong $$\operatorname{softmax}(Q K^\top / \sqrt{d_k})\, V$$ với 10 token, $$d_k = 64$$ và $$d_v = 32$$, ma trận điểm số và output có kích thước bao nhiêu?</summary>

$$Q$$ và $$K$$ có mỗi token một hàng và $$d_k = 64$$ cột, nên cả hai là $$10 \times 64$$. Ma trận điểm số $$Q K^\top$$ là $$(10 \times 64)(64 \times 10) = 10 \times 10$$. $$V$$ là $$10 \times 32$$, nên output là $$(10 \times 10)(10 \times 32) = 10 \times 32$$ (xem [Đọc phần toán](#reading-the-math)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn chạy checkpoint tác giả công bố với script đánh giá của họ và được thấp hơn bài báo 2 điểm. Có đáng huấn luyện lại mô hình không?</summary>

Chưa. Bạn đã dùng trọng số do tác giả huấn luyện, nên khoảng chênh không thể do việc huấn luyện của bạn. Nó phải đến từ dữ liệu (phiên bản khác, cách chuẩn bị khác, tập test khác), code đánh giá, phần mềm đã cài, hoặc do checkpoint được công bố không phải là bản tạo ra bảng trong bài. Hãy tìm ra nguyên nhân trước, vì một lỗi ở dữ liệu hay ở khâu đánh giá cũng sẽ làm giảm điểm của mọi mô hình bạn huấn luyện.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một bảng ablation cho phương pháp đầy đủ đạt 84.6 ± 0.2 và phương pháp bỏ thành phần X đạt 84.4 ± 0.3 (độ lệch chuẩn trên 3 seed). Bảng nói gì về X?</summary>

Rất ít. Chênh lệch là 84.6 − 84.4 = 0.2, không lớn hơn các độ lệch chuẩn 0.2 và 0.3, nên chỉ riêng may rủi cũng có thể tạo ra nó. Để ủng hộ tuyên bố rằng X quan trọng, tác giả có thể chạy thêm seed. Họ cũng có thể chạy cả hai phiên bản với cùng các seed rồi xem chênh lệch theo từng seed (so sánh theo cặp). Hoặc họ có thể thử trên một bài toán mà X lẽ ra phải giúp nhiều hơn.

</details>

## Tìm hiểu thêm {#learn-more}

- [S. Keshav, How to Read a Paper](http://ccr.sigcomm.org/online/files/p83-keshavA.pdf): bản gốc dài hai trang của phương pháp ba lượt và quy trình tìm tài liệu, ACM SIGCOMM Computer Communication Review, 2007. [Bản sửa đổi năm 2016](https://svr-sk818-web.cl.cam.ac.uk/keshav/papers/07/paper-reading.pdf) của chính tác giả ước tính thời gian dài hơn và khuyên tìm những bài được trích dẫn nhiều ở bước tìm tài liệu.
- [Lipton and Steinhardt, Troubling Trends in Machine Learning Scholarship](https://arxiv.org/abs/1807.03341): bốn khuynh hướng cần để ý khi đọc, từ những cải thiện không được giải thích đến lối viết "làm màu bằng toán" (mathiness).
- [Henderson et al., Deep Reinforcement Learning that Matters](https://arxiv.org/abs/1709.06560): seed, cách cài đặt và cách báo cáo làm thay đổi kết luận như thế nào.
- [Melis, Dyer and Blunsom, On the State of the Art of Evaluation in Neural Language Models](https://arxiv.org/abs/1707.05589): một mạng cũ hơn, được tinh chỉnh kỹ, so với các mạng mới hơn trong cùng điều kiện.
- [Pineau et al., Improving Reproducibility in Machine Learning Research](https://arxiv.org/abs/2003.12206): chương trình tái tạo kết quả của NeurIPS 2019 và checklist của nó, một danh sách tốt về những gì một bài báo nên báo cáo.
