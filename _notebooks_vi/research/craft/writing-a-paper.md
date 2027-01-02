---
title: Writing a Paper
subtitle: "Viết bài báo khoa học"
updated: 2027-01-02
order: 6
tags: [research-craft, writing, papers]
aliases: [Paper Writing, Scientific Writing, Rebuttal]
---
> **Vì sao quan trọng?** Người khác chỉ dùng được kết quả mà họ hiểu, mà những người phản biện quyết định bài có được đăng hay không lại có rất ít thời gian cho nó. Viết cũng là phép thử cho chính nghiên cứu: cố nói thật chính xác mình tìm ra điều gì, và chỉ ra bằng chứng cho điều đó, thường cho bạn thấy còn thiếu một thí nghiệm.

**Cần biết trước:** [[Reading Papers]] · [[Experiments and Statistics]] · [[Organizing a Research Project]]<br>**Đọc tiếp:** [[Figures and Tables]] · [[Reimplementing a Paper]] · [[Annotation and Human Evaluation]]
{: .nb-path}

## Bắt đầu từ một thông điệp {#start-from-one-message}

Một dự án cho ra hàng chục kết quả. Một bài báo chỉ truyền đạt một ý tưởng cùng bằng chứng cho ý tưởng đó. Simon Peyton Jones, nhà khoa học máy tính nổi tiếng với bài nói về cách viết bài báo, gọi nó là tiếng "ping": một ý rõ ràng mà người đọc có thể dùng lại. Một ý là đủ vì người đọc quên phần lớn bài báo. Theo Neel Nanda, người đã hướng dẫn hơn hai mươi bài báo, họ hiếm khi giữ lại được nhiều hơn vài câu. Nếu bạn không quyết định đó là những câu nào, người đọc có thể nhớ một chi tiết mà quên mất điểm chính.

Để tìm ra thông điệp:

1. **Liệt kê những gì bạn học được**, không phải những gì bạn đã làm. "Chúng tôi huấn luyện 80 mô hình" là một hoạt động. "Lấy trung bình các checkpoint cuối cho phần lớn lợi ích của một ensemble" là một phát hiện. (**Checkpoint** là bản sao trọng số của mô hình được lưu tại một thời điểm huấn luyện. **Ensemble** là một nhóm mô hình được huấn luyện riêng rẽ rồi lấy trung bình các dự đoán.)
2. **Nói rõ điều gì thay đổi.** Trước bài báo của bạn, mọi người tin hoặc làm A; sau đó họ nên tin hoặc làm B.
3. **Kể cho một người ngoài dự án** trong hai phút, rồi nhờ họ kể lại. Điều họ kể lại chính là thông điệp bạn thật sự đã đưa ra. Điều họ hỏi thêm là thứ bạn quên giải thích.

Hãy làm việc này sớm. Phần lớn mọi người có ý tưởng, làm nghiên cứu, rồi mới viết bài. Peyton Jones khuyên bắt đầu viết trước khi nghiên cứu xong, vì viết cho thấy bạn chưa hiểu chỗ nào. Nó cũng cho thấy bạn cần những thí nghiệm nào. Hãy đặt vào dàn ý một hình còn trống cho mỗi thí nghiệm dự định và hỏi: nếu nó ra đúng như mình mong, nó có ủng hộ thông điệp không? Nếu không, đừng chạy thí nghiệm đó.

## Luận điểm nào cũng cần bằng chứng {#give-every-claim-its-evidence}

**Luận điểm** (claim) là một phát biểu có thể sai, chẳng hạn "phương pháp của chúng tôi có sai số nhỏ hơn phương pháp thường dùng". Phần mở đầu nêu các luận điểm, và phần còn lại của bài báo phải bảo vệ chúng. Vì vậy trước khi viết, hãy lập một bảng nhỏ, mỗi luận điểm một dòng.

Ví dụ xuyên suốt bài này là ví dụ bịa. Một nhóm muốn dự đoán một vùng sẽ dùng bao nhiêu điện trong những giờ tới (dự báo phụ tải). Họ nghiên cứu **tail averaging**: lấy trung bình trọng số của mười checkpoint cuối trong một lần huấn luyện, rồi dùng kết quả làm mô hình. Lý do của họ là mỗi bước huấn luyện dùng một batch dữ liệu nhỏ ngẫu nhiên, nên trọng số cứ nhảy qua nhảy lại một chút quanh một giá trị tốt. Họ gọi những cú nhảy này là nhiễu của optimizer và hy vọng chúng triệt tiêu khi lấy trung bình. Họ thử trên 8 tập dữ liệu. Với mỗi tập, họ huấn luyện với 10 seed ngẫu nhiên khác nhau, và so bản trung bình với checkpoint cuối cùng của cùng lần chạy. Baseline là checkpoint cuối cùng đó, tức mô hình mà mọi người thường dùng.

| Luận điểm | Bằng chứng | Người hoài nghi sẽ hỏi gì |
| --- | --- | --- |
| Nó giảm sai số trung bình 4.5% | Table 1: 8 tập dữ liệu, 10 seed ghép cặp, khoảng tin cậy 95% từ 3.6 đến 5.4 | Baseline có được tinh chỉnh cẩn thận như vậy không? |
| Đó là phần lớn lợi ích của ensemble, với một phần năm chi phí huấn luyện | Fig. 3: ensemble 5 mô hình giảm sai số 6.0%, và $$4.5/6.0 = 75\%$$; nó cần 5 lần huấn luyện thay vì 1 | Đã tính cả chi phí lúc dự đoán chưa? |
| Nó có tác dụng vì khử nhiễu của optimizer | Fig. 4: lợi ích tụt còn 1.1% khi learning rate cuối gần bằng không | Huấn luyện lâu hơn có cho lợi ích tương tự không? |
| Nó không giúp gì khi dữ liệu thay đổi trong lúc huấn luyện | Table 2: trên 2 trong 8 tập dữ liệu, lợi ích là 0.2%, khoảng tin cậy −0.9 đến 1.3 | Tôi có biết trước được không? |

Trong bảng, "ghép cặp" nghĩa là hai mô hình đến từ cùng một seed, nên sai số của chúng được trừ cho nhau theo từng seed. Khoảng tin cậy 95% là khoảng mà mức cải thiện trung bình thật có lẽ nằm trong đó. Ở dòng đầu, nó đi từ 3.6 đến 5.4, nên rất khó có chuyện mức cải thiện thật bằng 0. Ở dòng cuối, nó đi từ −0.9 đến 1.3 và chứa số 0, nên nhóm không thể khẳng định có cải thiện nào trên hai tập dữ liệu đó.

<figure class="nb-fig">
<svg viewBox="0 0 660 318" width="660" role="img" aria-label="Một sơ đồ cây. Trên cùng là thông điệp: lấy trung bình các checkpoint cuối cho phần lớn lợi ích của ensemble. Bên dưới là bốn luận điểm, về độ lớn, chi phí, lý do và giới hạn. Dưới mỗi luận điểm là bảng hoặc hình ủng hộ nó">
<rect class="fm" x="90" y="10" width="480" height="48" rx="4"/>
<text class="ts tc" x="330" y="30">thông điệp</text>
<text class="tb tc" x="330" y="48">Trung bình các checkpoint cuối cho phần lớn lợi ích của ensemble</text>
<path class="cm" d="M85 104 V82 H110 V58"/>
<rect class="f1" fill-opacity="0.16" x="9" y="104" width="152" height="70" rx="4"/>
<text class="tb tc" x="85" y="124">có tác dụng</text>
<text class="t tc" x="85" y="144">sai số giảm 4.5%</text>
<text class="t tc" x="85" y="162">tính trung bình</text>
<line class="c2" x1="85" y1="222" x2="85" y2="182"/>
<path class="c2" d="M80 189 L85 181 L90 189"/>
<rect class="f2" fill-opacity="0.16" x="9" y="222" width="152" height="70" rx="4"/>
<text class="tb tc" x="85" y="242">Table 1</text>
<text class="t tc" x="85" y="262">8 tập dữ liệu, 10 seed,</text>
<text class="t tc" x="85" y="280">CI 95%: 3.6 đến 5.4</text>
<line class="cm" x1="248" y1="104" x2="248" y2="58"/>
<rect class="f1" fill-opacity="0.16" x="172" y="104" width="152" height="70" rx="4"/>
<text class="tb tc" x="248" y="124">rẻ</text>
<text class="t tc" x="248" y="144">75% lợi ích</text>
<text class="t tc" x="248" y="162">với 1/5 chi phí</text>
<line class="c2" x1="248" y1="222" x2="248" y2="182"/>
<path class="c2" d="M243 189 L248 181 L253 189"/>
<rect class="f2" fill-opacity="0.16" x="172" y="222" width="152" height="70" rx="4"/>
<text class="tb tc" x="248" y="242">Fig. 3</text>
<text class="t tc" x="248" y="262">sai số theo</text>
<text class="t tc" x="248" y="280">chi phí huấn luyện</text>
<line class="cm" x1="412" y1="104" x2="412" y2="58"/>
<rect class="f1" fill-opacity="0.16" x="336" y="104" width="152" height="70" rx="4"/>
<text class="tb tc" x="412" y="124">biết vì sao</text>
<text class="t tc" x="412" y="144">nó khử nhiễu</text>
<text class="t tc" x="412" y="162">của optimizer</text>
<line class="c2" x1="412" y1="222" x2="412" y2="182"/>
<path class="c2" d="M407 189 L412 181 L417 189"/>
<rect class="f2" fill-opacity="0.16" x="336" y="222" width="152" height="70" rx="4"/>
<text class="tb tc" x="412" y="242">Fig. 4</text>
<text class="t tc" x="412" y="262">thay đổi</text>
<text class="t tc" x="412" y="280">learning rate cuối</text>
<path class="cm" d="M575 104 V82 H550 V58"/>
<rect class="f1" fill-opacity="0.16" x="499" y="104" width="152" height="70" rx="4"/>
<text class="tb tc" x="575" y="124">biết khi nào không</text>
<text class="t tc" x="575" y="144">không lợi khi</text>
<text class="t tc" x="575" y="162">dữ liệu thay đổi</text>
<line class="c2" x1="575" y1="222" x2="575" y2="182"/>
<path class="c2" d="M570 189 L575 181 L580 189"/>
<rect class="f2" fill-opacity="0.16" x="499" y="222" width="152" height="70" rx="4"/>
<text class="tb tc" x="575" y="242">Table 2</text>
<text class="t tc" x="575" y="262">2 tập dữ liệu</text>
<text class="t tc" x="575" y="280">mà nó thất bại</text>
<text class="ts tc" x="330" y="312">xanh: luận điểm, nêu ở phần mở đầu · cam: bằng chứng, ở phần thí nghiệm</text>
</svg>
<figcaption>Hình 1. Bộ khung của bài báo bịa về tail averaging (sơ đồ). Mỗi luận điểm đều ủng hộ thông điệp, và mỗi luận điểm đều dựa trên một bảng hoặc hình cụ thể. Thí nghiệm nào không ủng hộ luận điểm nào thì thuộc về phụ lục. Luận điểm nào không có bảng hay hình bên dưới thì phải kiểm chứng, nói nhẹ đi hoặc xóa.</figcaption>
</figure>

Có những luận điểm khẳng định nhiều hơn những luận điểm khác, và mỗi loại cần bằng chứng riêng:

- **"Có một trường hợp mà..."** cần một ví dụ không thể nghi ngờ.
- **"X thường cải thiện Y"** cần nhiều tập dữ liệu hoặc nhiều thiết lập, và phải nói rõ chúng được chọn thế nào. Nếu không, người đọc có thể nghĩ bạn chỉ giữ lại những trường hợp có kết quả tốt.
- **"X tốt hơn Z"** cần Z được tinh chỉnh kỹ ngang X, kèm khoảng tin cậy hoặc kiểm định theo cặp, để người đọc thấy khác biệt không phải do may rủi ([[Experiments and Statistics]]).
- **"X có tác dụng nhờ M"** cần một thí nghiệm thay đổi chính M và cho thấy tác dụng thay đổi theo. Trong ví dụ, X là tail averaging và M là nhiễu của optimizer. Learning rate quyết định trọng số di chuyển bao xa ở mỗi bước, nên khi learning rate cuối gần bằng 0, trọng số hầu như không nhảy nữa. Khi đó còn rất ít nhiễu để triệt tiêu, và mức cải thiện giảm từ 4.5% xuống 1.1%, đúng như lời giải thích dự đoán. Một thí nghiệm chỉ bỏ X đi cho biết X *có* quan trọng, không cho biết *vì sao*.

Các bài báo hay đưa ra loại luận điểm cuối mà không có thí nghiệm như vậy. Lipton và Steinhardt (2018) xếp việc trình bày phỏng đoán như lời giải thích vào các lỗi phổ biến của bài báo học máy. Bạn không cần xóa phỏng đoán, nhưng hãy nói rõ nó là phỏng đoán. "Chúng tôi ngờ rằng..." là trung thực; "Đó là vì..." cần một thí nghiệm.

## Sắp xếp bài báo quanh khẳng định chính {#organize-the-paper-around-its-main-claim}

Đừng kể cho người đọc những gì bạn đã làm theo đúng thứ tự bạn làm. Hãy sắp xếp bài theo những gì người đọc cần để theo được khẳng định chính. Mensh và Kording (2017) mô tả thứ tự này là **bối cảnh, nội dung, kết luận** (context, content, conclusion), và dùng nó cho cả bài, cho từng phần và cho từng đoạn văn (Hình 2). Phần mở đầu là bối cảnh, phần kết quả là nội dung, phần thảo luận là kết luận. Trong một đoạn văn, câu đầu nói đoạn này về chuyện gì, phần giữa đưa ra điều mới, câu cuối nói điều cần nhớ. Thiếu bối cảnh, người đọc sẽ hỏi "sao lại kể tôi nghe chuyện này?"; thiếu kết luận, họ sẽ hỏi "rồi sao?".

<figure class="nb-fig">
<img src="/assets/img/notebook/writing-a-paper-structure.png" alt="Sơ đồ ba cột, phần, đoạn và bên trong đoạn, cho tóm tắt, mở đầu, kết quả và thảo luận. Màu xanh là bối cảnh, đen là nội dung, đỏ là kết luận. Phần mở đầu thu hẹp dần từ một vấn đề lớn đến khoảng trống mà bài báo lấp, phần kết quả là một chuỗi bước lập luận, phần thảo luận đi từ kết luận qua các hạn chế đến đóng góp rộng hơn" width="560" loading="lazy">
<figcaption>Hình 2. Cấu trúc bài báo ở ba cấp. Xanh là bối cảnh, đen là nội dung, đỏ là kết luận. Cùng một dạng lặp lại trong cả bài, trong từng phần và trong từng đoạn; phần tóm tắt chứa cả ba.
<span class="nb-credit">Nguồn: Mensh and Kording (2017), <a href="https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1005619">Ten simple rules for structuring papers</a>, PLOS Computational Biology, Fig. 1. CC BY 4.0. Đã đổi kích thước.</span></figcaption>
</figure>

Để kiểm tra một bản nháp, hãy chép riêng câu đầu của mọi đoạn văn sang một file mới. Đọc liền nhau, chúng phải thành một bản tóm tắt sơ lược của bài báo. Chỗ nào một câu không tiếp nối được câu trước, người đọc bài đầy đủ cũng sẽ mất mạch ở đó.

### Tên bài và tóm tắt {#title-and-abstract}

Hai phần này có nhiều người đọc hơn hẳn phần còn lại. Một **tên bài** tốt nói bạn tìm ra điều gì, bằng những từ mà đồng nghiệp sẽ gõ khi tìm kiếm. "On the Role of Averaging in Forecasting" (Về vai trò của việc lấy trung bình trong dự báo) nêu chủ đề nhưng không nói tìm ra điều gì. "Averaging Late Checkpoints Recovers Most of an Ensemble's Gain in Load Forecasting" (Lấy trung bình các checkpoint cuối đem lại phần lớn lợi ích của ensemble trong dự báo phụ tải) thì nói thẳng phát hiện. Người đọc nào đang dùng ensemble biết ngay bài báo liên quan đến mình.

Phần **tóm tắt** (abstract) cho biết bài toán là gì, vì sao nó còn bỏ ngỏ, bạn đã làm gì, bằng chứng kèm một con số, và từ đó suy ra điều gì. Với ví dụ của chúng ta:

> Ensemble giúp dự báo phụ tải chính xác hơn nhưng nhân chi phí huấn luyện lên nhiều lần. Phần lớn lợi ích của chúng đến từ việc lấy trung bình để khử nhiễu, và chúng tôi hỏi liệu một lần huấn luyện đã có đủ sự đa dạng để làm điều tương tự chưa. Chúng tôi lấy trung bình mười checkpoint cuối của một lần chạy duy nhất. Trên tám tập dữ liệu, cách này giảm sai số 4.5%, bằng 75% lợi ích của ensemble năm mô hình với một phần năm chi phí huấn luyện. Nó không đem lại lợi ích trên hai tập dữ liệu có hành vi thay đổi trong lúc huấn luyện, nên chúng tôi khuyên kiểm tra sai số validation theo thời gian trước khi dùng.

Các câu đi theo đúng danh sách ở trên: bài toán, vì sao nó còn bỏ ngỏ, nhóm đã làm gì, bằng chứng kèm con số, và từ đó suy ra điều gì cho người đọc. Câu cuối nói người đọc nên làm gì. Những câu kết như "chúng tôi thảo luận các hệ quả" chỉ nói rằng có một phần thảo luận, chứ không nói nó kết luận gì.

### Phần mở đầu {#introduction}

Hướng dẫn của Jennifer Widom, nhà khoa học máy tính ở Stanford, cảnh báo rằng đọc xong phần mở đầu, người phản biện có lẽ đã có quyết định ban đầu, và họ đọc phần còn lại để tìm bằng chứng cho quyết định đó. Cấu trúc mà bà dạy trả lời năm câu hỏi, mỗi câu khoảng một đoạn:

| Câu hỏi | Trong ví dụ | Lỗi thường gặp |
| --- | --- | --- |
| **Bài toán là gì?** | Ensemble giảm được sai số dự báo nhưng tốn chi phí huấn luyện gấp năm lần. | Mở đầu bằng "Deep learning has achieved great success" |
| **Vì sao nó quan trọng?** | Mô hình dự báo được huấn luyện lại hằng tuần cho hàng nghìn trạm biến áp. | "Ngày càng quan trọng", mà không nêu lý do |
| **Vì sao nó khó?** | Một lần chạy dừng ở một điểm bị nhiễu của optimizer đẩy lệch khỏi điểm tốt nhất một chút. Hạ learning rate sớm thì hết nhiễu nhưng mô hình cũng ngừng học. | Kể cái khó của phương pháp mình, không phải của bài toán |
| **Vì sao chưa ai giải được?** | Các công trình trước giả định rằng chỉ nhiều lần chạy riêng mới khử được nhiễu. | Một danh sách bài báo mà không nói tất cả chúng còn bỏ ngỏ điều gì |
| **Chúng tôi làm gì và tìm thấy gì?** | Lấy trung bình mười checkpoint đem lại 75% lợi ích, trừ những nơi dữ liệu thay đổi. | Giấu kết quả để tạo hồi hộp |

Sau đó liệt kê từ hai đến bốn đóng góp. Mỗi đóng góp phải **có thể bác bỏ được**, tức là một thí nghiệm có thể cho thấy nó sai, và phải trỏ đến phần chứng minh nó. Yếu: "Chúng tôi nghiên cứu các tính chất của tail averaging." Không kết quả nào có thể trái với câu này, nên nó chẳng cho người đọc biết bạn tìm ra điều gì. Mạnh: "Chúng tôi cho thấy tail averaging đem lại 75% mức giảm sai số của ensemble năm mô hình với một phần năm chi phí huấn luyện (Section 4.1)."

### Các phần còn lại {#the-other-sections}

- **Phương pháp.** Nêu ý tưởng bằng lời đơn giản và một ví dụ nhỏ trước, rồi mới đến trường hợp tổng quát. Nói rõ phần nào đã có sẵn và phần nào là của bạn.
- **Thí nghiệm.** Sắp xếp theo luận điểm, không theo thứ tự bạn chạy. Lấy chính phát hiện làm tiêu đề: "Lợi ích biến mất khi dữ liệu thay đổi", không phải "Kết quả trên tập G và H".
- **Công trình liên quan.** So sánh, đừng liệt kê. Gom các bài báo theo cách tiếp cận hoặc giả định chung, rồi nói ở đây có gì khác.
- **Hạn chế.** Hãy cụ thể. "Có thể không tổng quát hóa cho mọi tập dữ liệu" thì bài báo nào cũng đúng, nên câu đó chẳng nói lên điều gì. "Không có lợi ích trên hai tập dữ liệu mà giá điện, và theo đó là thói quen của người dùng, thay đổi trong khoảng thời gian huấn luyện" thì giúp người đọc quyết định phương pháp có hợp với dữ liệu của họ không. Tác giả hay sợ rằng nêu hạn chế một cách trung thực sẽ khiến bài bị loại. Checklist mà hội nghị NeurIPS yêu cầu tác giả điền nói rằng để người phản biện tìm thấy một hạn chế mà bạn không nhắc đến còn tệ hơn.

## Đặt thông tin vào chỗ người đọc chờ đợi {#put-information-where-readers-expect-it}

"The Science of Scientific Writing" (1990) của George Gopen và Judith Swan lập luận rằng người đọc tìm mỗi loại thông tin ở một *vị trí* nhất định. Khi nó nằm ở chỗ khác, họ tốn sức để hiểu câu văn và còn ít sức hơn cho phần khoa học. Những kỳ vọng chính là:

1. **Động từ đi ngay sau chủ ngữ.** Chừng nào động từ chưa đến, người đọc còn phải chờ.
2. **Cuối câu là vị trí nhấn (stress position).** Người đọc tự nhiên nhấn vào thứ đến sau cùng, nên thông tin mới và quan trọng phải nằm ở đó.
3. **Đầu câu là vị trí chủ đề (topic position).** Nó cho biết câu này nói về ai, về cái gì, và đó nên là điều người đọc đã biết.

Xét câu nháp tiếng Anh này:

> A 4.5% reduction in forecasting error, which is comparable to what has been observed with ensembling approaches in a number of previous studies, was obtained by tail averaging. (Một mức giảm 4.5% về sai số dự báo, tương đương với điều đã quan sát được ở các cách tiếp cận ensemble trong một số nghiên cứu trước, đã đạt được nhờ tail averaging.)

Có 20 từ chen giữa chủ ngữ ("reduction") và động từ ("was obtained"). Cuối câu, chỗ người đọc tìm thông tin mới, lại là tên phương pháp, thứ họ đã biết khi đọc đến đây. Thông tin mới, tức con số 4.5%, lại nằm ở đầu câu. Bản sửa:

> Tail averaging reduces forecasting error by 4.5%. A five-model ensemble reduces it by 6.0%, but costs five times as much to train. (Tail averaging giảm sai số dự báo 4.5%. Ensemble năm mô hình giảm 6.0%, nhưng tốn chi phí huấn luyện gấp năm lần.)

Bản sửa còn thay đổi cả nội dung. "Comparable" (tương đương với ensemble) không nói hai bên gần nhau đến đâu, còn bản mới phải đưa ra con số: 4.5% so với 6.0%. Quy tắc này cũng nối câu này với câu sau: điều mới ở cuối câu này trở thành điều đã biết ở đầu câu sau (Hình 3).

<figure class="nb-fig">
<svg viewBox="0 0 640 250" width="640" role="img" aria-label="Ba câu ví dụ. Cuối mỗi câu, tức vị trí nhấn, có mũi tên nối đến đầu câu sau, tức vị trí chủ đề">
<text class="tb tc" x="150" y="20">vị trí chủ đề: đã biết</text>
<text class="tb tc" x="470" y="20">vị trí nhấn: điều mới</text>
<rect class="f1" fill-opacity="0.16" x="60" y="36" width="180" height="36" rx="4"/>
<rect class="f2" fill-opacity="0.16" x="260" y="36" width="340" height="36" rx="4"/>
<text class="t tc" x="150" y="59">Chúng tôi</text>
<text class="t tc" x="430" y="59">lấy trung bình trọng số mười checkpoint cuối.</text>
<rect class="f1" fill-opacity="0.16" x="60" y="108" width="180" height="36" rx="4"/>
<rect class="f2" fill-opacity="0.16" x="260" y="108" width="340" height="36" rx="4"/>
<text class="t tc" x="150" y="131">Các checkpoint này</text>
<text class="t tc" x="430" y="131">khác nhau chủ yếu do nhiễu của optimizer.</text>
<rect class="f1" fill-opacity="0.16" x="60" y="180" width="180" height="36" rx="4"/>
<rect class="f2" fill-opacity="0.16" x="260" y="180" width="340" height="36" rx="4"/>
<text class="t tc" x="150" y="203">Nhiễu này</text>
<text class="t tc" x="430" y="203">phần lớn triệt tiêu khi lấy trung bình.</text>
<path class="c2" d="M430 72 V90 H150 V104"/>
<path class="c2" d="M145 98 L150 106 L155 98"/>
<path class="c2" d="M430 144 V162 H150 V176"/>
<path class="c2" d="M145 170 L150 178 L155 170"/>
<text class="ts tc" x="320" y="240">điều mới ở cuối câu này là điều đã biết ở đầu câu sau</text>
</svg>
<figcaption>Hình 3. Thông tin cũ trước, thông tin mới sau (sơ đồ). Mỗi câu bắt đầu từ thứ mà câu trước vừa giới thiệu, nên người đọc không bao giờ phải giữ trong đầu một từ chưa được giải thích. Theo các nguyên tắc của Gopen and Swan (1990); câu ví dụ viết riêng cho bài này.</figcaption>
</figure>

Khi viết xong toàn bộ, hãy đọc lại một lần nữa theo những điểm sau:

- Mỗi thứ chỉ dùng một tên. Nếu trang này bạn viết "tail averaging" còn trang sau viết "làm mượt checkpoint", người đọc sẽ tưởng đó là hai phương pháp.
- Sau chữ "này", hãy nói rõ bạn muốn nói gì: "mức cải thiện này", không chỉ "điều này".
- Thay "hiệu năng" bằng đúng đại lượng bạn đo, chẳng hạn sai số hay thời gian huấn luyện.
- Cắt "rất" và "rõ ràng". Chúng không thêm thông tin gì.
- Viết "trên 6 trong 8 tập dữ liệu", đừng viết "trên phần lớn tập dữ liệu".

## Lập dàn ý trước, rồi tìm người đọc mới {#outline-first-then-get-fresh-readers}

Nếu phát hiện thứ tự lập luận bị sai, bạn sửa dàn ý chỉ trong vài phút, nhưng tám trang đã viết thì không. Vì vậy hãy mở rộng từng bước và xin góp ý ở mỗi bước: thông điệp, luận điểm kèm bằng chứng, mỗi đoạn một dòng, rồi mới đến văn bản. Về lịch làm việc, Nanda gợi ý chuyển sang viết trước hạn nộp khoảng một tháng, còn Jakob Foerster gợi ý có bản nháp đầy đủ trước hạn một tuần.

- **Dùng người đọc mới, mỗi lần một người.** Mỗi người chỉ có thể đọc bài của bạn lần đầu tiên đúng một lần, và sau đó họ đã biết bạn muốn nói gì. Vì vậy hãy đưa bản nháp cho một người, sửa những chỗ làm họ khó hiểu, rồi đưa bản tiếp theo cho một người mới.
- **Hỏi họ lạc ở đâu, đừng hỏi họ có thích không.** Nguyên nhân thường nằm ở chỗ khác: nếu ai đó hiểu sai mục 4, có thể định nghĩa bị thiếu nằm ở mục 2.
- **Cắt.** Foerster khuyên thử xóa khoảng một phần ba số từ của bản nháp đầy đủ đầu tiên. Những từ chỉ lặp lại hoặc báo trước điều gì đó thì bỏ đi cũng không mất gì.

## Phản biện có nhiễu, hãy trả lời bằng bằng chứng {#expect-noise-in-reviewing-and-answer-it-with-evidence}

Ở một hội nghị học máy lớn, thường có ba người phản biện (reviewer) viết nhận xét và cho điểm. Sau đó một **area chair** đọc các nhận xét, điều hành thảo luận và đề xuất quyết định. Ở NeurIPS, một trong những hội nghị lớn nhất thuộc loại này, người phản biện đánh giá chất lượng (các luận điểm có được bảo vệ không?), độ rõ ràng, ý nghĩa (người khác có dùng đến nó không?) và tính mới. NeurIPS 2026 nhận đăng 25.7% trong 30,709 bài nộp vào main track, phần dành cho các bài nghiên cứu thông thường.

Quyết định đó đáng tin đến mức nào? Năm 2021, NeurIPS đã kiểm tra điều này. Họ gửi 882 bài nộp cho hai hội đồng quyết định độc lập với nhau. Cả hai cùng nhận 99 bài, cùng loại 580 bài, và bất đồng ở 203 bài còn lại, tức 23.0% (Hình 4).

23.0% có nhiều không? Hãy so với hai hội đồng nhận bài ngẫu nhiên theo cùng tỉ lệ:

1. Trước hết hãy tìm tỉ lệ đó. Bài được cả hai hội đồng nhận tính là hai lượt nhận, còn bài họ bất đồng tính là một. Cộng lại là $$2 \times 99 + 203 = 401$$ lượt nhận trong $$2 \times 882 = 1764$$ quyết định, tức tỉ lệ $$p = 401/1764 = 0.227$$.
2. Hội đồng ngẫu nhiên nhận mỗi bài với xác suất $$p$$ và loại với xác suất $$1 - p$$. Hội đồng đầu nhận còn hội đồng sau loại với xác suất $$p(1-p) = 0.227 \times 0.773 \approx 0.176$$. Trường hợp ngược lại cũng có xác suất như vậy.
3. Vậy họ sẽ bất đồng ở $$2p(1-p) \approx 35.1\%$$ số bài.

Hai hội đồng thật bất đồng ít hơn so với bốc thăm, 23.0% so với 35.1%, nhưng vẫn bất đồng ở gần một phần tư số bài. Với các bài được nhận, may rủi còn quan trọng hơn. Trong 401 lượt nhận, 203 lượt dành cho những bài mà hội đồng kia loại. Vậy nếu một hội đồng nhận một bài, xác suất hội đồng kia loại nó là $$203/401 = 50.6\%$$, gần như tung đồng xu.

<figure class="nb-fig">
<svg viewBox="0 0 640 208" width="640" role="img" aria-label="Hai thanh xếp chồng cho 882 bài nộp. Hai hội đồng NeurIPS 2021: 99 bài cả hai nhận, 203 bài một bên nhận, 580 bài không bên nào nhận. Quyết định ngẫu nhiên: 46 cả hai, 310 một bên, 527 không bên nào">
<text class="tb" x="166" y="20" text-anchor="end">cả hai nhận</text>
<text class="tb tc" x="280" y="20">một bên nhận</text>
<text class="tb tc" x="480" y="20">cả hai loại</text>
<text class="t" x="130" y="54" text-anchor="end">NeurIPS 2021</text>
<text class="ts" x="130" y="70" text-anchor="end">hai hội đồng</text>
<rect class="f1" fill-opacity="0.6" x="140.0" y="34" width="52.9" height="46"/>
<text class="tb tc" x="166.9" y="54">99</text>
<rect class="f2" fill-opacity="0.6" x="193.9" y="34" width="109.5" height="46"/>
<text class="tb tc" x="249.1" y="54">203</text>
<text class="ts tc" x="249.1" y="71">23.0%</text>
<rect class="fm" x="304.4" y="34" width="314.6" height="46"/>
<text class="tb tc" x="462.2" y="54">580</text>
<text class="ts tc" x="462.2" y="71">65.8%</text>
<text class="t" x="130" y="126" text-anchor="end">ngẫu nhiên</text>
<text class="ts" x="130" y="142" text-anchor="end">nhận 22.7%</text>
<rect class="f1" fill-opacity="0.6" x="140.0" y="106" width="23.8" height="46"/>
<text class="tb tc" x="152.4" y="126">46</text>
<rect class="f2" fill-opacity="0.6" x="164.8" y="106" width="167.6" height="46"/>
<text class="tb tc" x="249.1" y="126">310</text>
<text class="ts tc" x="249.1" y="143">35.1%</text>
<rect class="fm" x="333.4" y="106" width="285.6" height="46"/>
<text class="tb tc" x="476.7" y="126">527</text>
<text class="ts tc" x="476.7" y="143">59.7%</text>
<line class="ax" x1="140" y1="162" x2="620" y2="162"/>
<line class="ax" x1="140.0" y1="162" x2="140.0" y2="167"/>
<text class="ts tc" x="140.0" y="181">0</text>
<line class="ax" x1="248.8" y1="162" x2="248.8" y2="167"/>
<text class="ts tc" x="248.8" y="181">200</text>
<line class="ax" x1="357.7" y1="162" x2="357.7" y2="167"/>
<text class="ts tc" x="357.7" y="181">400</text>
<line class="ax" x1="466.5" y1="162" x2="466.5" y2="167"/>
<text class="ts tc" x="466.5" y="181">600</text>
<line class="ax" x1="575.4" y1="162" x2="575.4" y2="167"/>
<text class="ts tc" x="575.4" y="181">800</text>
<text class="ts tc" x="380" y="200">số bài nộp</text>
</svg>
<figcaption>Hình 4. Quyết định của hai hội đồng độc lập trên cùng 882 bài nộp, so với hai hội đồng nhận ngẫu nhiên 22.7% số bài (tính toán). Hai hội đồng đồng ý với nhau ở phần lớn các bài bị loại, nhưng chỉ 99 bài được cả hai nhận.
<span class="nb-credit">Dữ liệu: <a href="https://blog.neurips.cc/2021/12/08/the-neurips-2021-consistency-experiment/">The NeurIPS 2021 Consistency Experiment</a>. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

Vậy một bài báo tốt có thể bị loại vì không may, và một lần bị loại chưa cho thấy công trình là sai. Đừng thay đổi cả dự án chỉ vì một nhận xét mà các nhận xét khác nói ngược lại. Nhưng nếu hai người phản biện cùng hiểu sai một điều mà không hề trao đổi với nhau, nguyên nhân có lẽ nằm ở bài viết của bạn, nên hãy sửa nó.

**Rebuttal** là phần bạn trả lời các nhận xét trước khi có quyết định. Nó không làm thay đổi phần lớn điểm số. Trong một nghiên cứu về hội nghị ICLR các năm 2024 và 2025, 75 đến 81% số điểm riêng lẻ sau rebuttal vẫn như trước (Kargaran và cộng sự, 2025). Phần lớn thay đổi rơi vào các bài sát ranh giới giữa nhận và loại, nơi một thay đổi nhỏ có thể quyết định kết quả. Câu trả lời có giải thích và kèm bằng chứng thường đi cùng điểm tăng. Lời bào chữa mơ hồ thì hầu như không. Trên thực tế:

1. **Viết cho cả area chair**, người có thể chỉ đọc các nhận xét và phản hồi của bạn.
2. **Trả lời trước, giải thích sau.** "Đây có phải trung bình qua nhiều lần chạy không?" thì trả lời "Có, qua 10 seed", rồi mới đến chi tiết.
3. **Làm luôn thay vì hứa.** Nếu người phản biện yêu cầu một thí nghiệm mà bạn kịp chạy, hãy chạy nó và đưa ra con số. Câu "chúng tôi sẽ bổ sung" không cho họ thứ gì để đánh giá.
4. **Thừa nhận những gì đúng.** Với nhận xét "lấy trung bình là chuyện ai cũng biết", đừng đáp "chúng tôi xin phép không đồng ý". Hãy đáp: "Chúng tôi đồng ý, và đã trích dẫn nguồn gốc của nó ở mục 2. Điều chưa ai biết là khi nào nó thất bại; Table 2 cho thấy điều này."

## Nắm quy định trước khi nộp {#know-the-rules-before-you-submit}

Quy định thay đổi mỗi năm, nên hãy đọc sớm quy định của nơi bạn nộp. Ba điểm hay gây rắc rối nhất:

- **Mô hình ngôn ngữ.** Tính đến tháng 12 năm 2026, ICLR, ICML và CVPR 2027 đều bắt buộc có một mục khai báo việc dùng AI, nhưng khác nhau về nội dung phải khai: ICML miễn cho việc sửa ngữ pháp, CVPR thì không. Hệ thống AI không được là tác giả, và các tác giả là con người chịu trách nhiệm về từng câu, từng tài liệu tham khảo. NeurIPS 2026 đã loại những bài có từ hai tài liệu tham khảo bịa trở lên, nên hãy mở mọi bài báo bạn trích dẫn ([[Hallucination and Grounding]]).
- **Quyền tác giả.** Hãy thỏa thuận từ sớm, bằng văn bản. Ghi tên một người nổi tiếng không hề đóng góp, gọi là **gift authorship**, là việc phi đạo đức, vì mỗi tác giả đều đứng ra bảo đảm cho công trình.
- **Nộp trùng.** Cùng một công trình không được xét cùng lúc ở hai nơi có xuất bản kỷ yếu (tập hợp các bài báo được công bố của một hội nghị). Đăng preprint, tức bản do chính bạn đưa lên, trên trang arXiv thì thường không sao. Nhưng giấy phép bạn chọn ở đó thì không rút lại được, và arXiv công khai cả mã nguồn LaTeX bạn tải lên, kể cả các comment trong đó. Hãy xóa những comment riêng tư trước.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một bản nháp nêu đóng góp thế này: "Chúng tôi tiến hành nhiều thí nghiệm cho thấy tính hiệu quả của phương pháp." Câu này sai ở đâu, và bạn sẽ viết lại thế nào?</summary>

Nó kể những gì tác giả đã làm, không nói họ tìm ra điều gì. Nó cũng không thể bị bác bỏ, vì "nhiều" và "tính hiệu quả" không có con số nào để một phép thử nói ngược lại. Hãy nói đã so với cái gì, trên dữ liệu nào, hơn bao nhiêu, và xem ở đâu: "Trên tám tập dữ liệu dự báo phụ tải, tail averaging giảm sai số 4.5% (khoảng tin cậy 95% từ 3.6 đến 5.4) mà không cần thêm lần huấn luyện nào (Table 1)".

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bỏ mô-đun X làm accuracy giảm 2 điểm. Bạn có được viết "X có ích vì nó nắm bắt được các phụ thuộc xa" không?</summary>

Không. Thí nghiệm này ủng hộ "X có ích". Chữ "vì" thêm vào một luận điểm thứ hai, về lý do, và luận điểm đó cần phép thử riêng. Phụ thuộc xa là mối liên hệ giữa hai phần nằm xa nhau trong đầu vào, chẳng hạn một đại từ và một cái tên ở mười câu trước đó. Vì vậy hãy thử X trên các đầu vào có mối liên hệ như vậy và các đầu vào không có. Nếu lời giải thích đúng, X phải giúp ích ở nhóm thứ nhất và hầu như không tạo khác biệt ở nhóm thứ hai. Không có phép thử ấy thì hãy viết "chúng tôi ngờ rằng".

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Hãy sửa câu tiếng Anh này cho tốt hơn: "An investigation of the effect of batch size, which prior studies have often left out of their analysis, on validation loss was performed by us."</summary>

"We measured how batch size affects validation loss, which earlier studies often left out." (Chúng tôi đo xem batch size ảnh hưởng đến validation loss thế nào, điều mà các nghiên cứu trước thường bỏ qua.) Giờ chủ ngữ và động từ đứng cạnh nhau, hành động là một động từ ("measured") thay vì một danh từ ("investigation"), và câu kết thúc ở điều mới, tức là các nghiên cứu trước đã bỏ qua việc này.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Hai hội đồng xét cùng những bài nộp và mỗi bên nhận 30%. Họ bất đồng ở 24% tổng số bài. Trong số bài được một hội đồng nhận, hội đồng kia loại bao nhiêu phần trăm?</summary>

Họ bất đồng về một bài khi chỉ hội đồng thứ nhất nhận nó, hoặc chỉ hội đồng thứ hai nhận nó. Cả hai hội đồng đều nhận 30%, nên hai trường hợp này nhiều như nhau, mỗi trường hợp 12% tổng số bài. Vậy trong 30% số bài mà hội đồng thứ nhất nhận, hội đồng thứ hai loại $$0.12/0.30 = 40\%$$. Con số 24% nghe có vẻ nhỏ, nhưng cứ năm bài được nhận thì có hai bài sẽ bị hội đồng kia loại.

</details>

## Tìm hiểu thêm {#learn-more}

- Simon Peyton Jones, [How to Write a Great Research Paper](https://simon.peytonjones.org/great-research-paper/): slide và bài nói 34 phút; nếu chỉ xem một nguồn thì hãy bắt đầu ở đây.
- Gopen and Swan, [The Science of Scientific Writing](https://cseweb.ucsd.edu/~swanson/papers/science-of-writing.pdf): kỳ vọng của người đọc, với bốn đoạn văn thật được sửa từng bước.
- Mensh and Kording, [Ten simple rules for structuring papers](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1005619): bối cảnh, nội dung, kết luận ở mọi cấp.
- Jennifer Widom (Stanford), [Tips for Writing Technical Papers](https://cs.stanford.edu/people/widom/paper-writing.html): phần mở đầu với năm câu hỏi và nhiều quy tắc nhỏ.
- Kristin Sainani (Stanford), [Writing in the Sciences](https://www.coursera.org/learn/sciwrite): khóa học trực tuyến rèn cách sửa câu và đoạn văn.
- Neel Nanda, [Highly Opinionated Advice on How to Write ML Papers](https://www.alignmentforum.org/posts/eJGptPbbFPZGLpjsp/highly-opinionated-advice-on-how-to-write-ml-papers), và Jakob Foerster, [How to ML Paper](https://docs.google.com/document/d/16R1E2ExKUCP5SlXWHr-KzbVDx9DBUclra-EbU8IB-iE/mobilebasic): các khuôn mẫu thực dụng cho học máy.
- Lipton and Steinhardt, [Troubling Trends in Machine Learning Scholarship](https://arxiv.org/abs/1807.03341): những gì hay sai trong các bài báo.
- Parikh, Batra and Lee, [How we write rebuttals](https://deviparikh.substack.com/p/how-we-write-rebuttals-dc84742fece1), và Kargaran et al., [về rebuttal ở ICLR](https://arxiv.org/abs/2511.15462): cách làm, và số liệu về những gì thay đổi.
- Quy định: [cẩm nang NeurIPS 2026](https://neurips.cc/Conferences/2026/MainTrackHandbook) và [bài nhìn lại quy trình phản biện](https://blog.neurips.cc/2026/12/04/), [checklist của NeurIPS](https://neurips.cc/public/guides/PaperChecklist), chính sách AI của [ICLR 2027](https://iclr.cc/Conferences/2027/AIPolicyForAuthors) và [ICML 2027](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors), [hướng dẫn tác giả CVPR 2027](https://cvpr.thecvf.com/Conferences/2027/AuthorGuidelines).
