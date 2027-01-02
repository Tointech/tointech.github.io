---
title: Annotation and Human Evaluation
subtitle: "Gán nhãn dữ liệu và đánh giá bằng con người"
updated: 2027-01-02
order: 2
tags: [data-reliability, data, evaluation]
aliases: [Annotation, Human Evaluation, Inter-Annotator Agreement, Krippendorff's Alpha, Crowdsourcing]
---
> **Vì sao quan trọng?** Phần lớn "đáp án đúng" thực ra là phán đoán của một ai đó: có người đã quyết định rằng bình luận này độc hại, bản tóm tắt kia trung thực, tấm phim nọ bất thường. Nếu hướng dẫn mơ hồ hoặc hỏi nhầm người, mô hình sẽ học sai. Phép đánh giá cũng không báo cho bạn biết, vì nó dùng những nhãn được tạo ra theo cùng một cách. Bài này nói về cách thu thập những phán đoán đáng tin, và cách biết nên tin chúng đến mức nào, kể cả khi người chấm là một mô hình ngôn ngữ.

**Cần biết trước:** [[Data Quality]] · [[Evaluation Metrics]] · [[Expectation and Variance]] · [[Experiments and Statistics]]<br>**Đọc tiếp:** [[Evaluating LLMs]] · [[Weak Supervision]] · [[RLHF and DPO]] · [[Evaluating Prediction Models in Practice]]
{: .nb-path}

## Một chuẩn chung hay nhiều ý kiến {#one-standard-or-many-opinions}

**Người gán nhãn** (annotator) là người gắn nhãn cho dữ liệu, còn **mục** (item) là thứ được gắn nhãn, chẳng hạn một bình luận hay một bức ảnh. Trước khi viết bất kỳ hướng dẫn nào cho họ, hãy xác định bạn đang hỏi câu nào trong hai câu sau ([Röttger et al., 2022](https://arxiv.org/abs/2112.07475)):

- **Theo quy định (prescriptive)**: mục này có khớp với định nghĩa *của chúng tôi* không? Bạn muốn mọi người gán nhãn đều áp dụng cùng một quy tắc, ví dụ chính sách nội dung của một nền tảng. Bất đồng là lỗi, hoặc là lỗ hổng trong quy tắc.
- **Theo cảm nhận (descriptive)**: *bạn* nghĩ gì về mục này? Bạn muốn khảo sát ý kiến. Bất đồng là một phần của câu trả lời.

Lựa chọn này ảnh hưởng mạnh đến việc mọi người đồng ý với nhau thường xuyên đến đâu. Röttger và cộng sự đưa cùng 200 bài đăng cho ba nhóm, mỗi nhóm 20 người, và đo mức đồng thuận bằng kappa của Fleiss, một chỉ số bằng 0 khi chỉ đồng ý do ngẫu nhiên và bằng 1 khi đồng ý hoàn toàn (giải thích ở dưới). Nhóm thứ nhất được hỏi "cá nhân bạn có thấy bài này mang tính thù ghét không?" và chỉ đạt 0.20. Nhóm thứ hai nhận một bộ quy tắc chi tiết và đạt 0.78. Nhóm thứ ba chỉ nhận một định nghĩa ngắn về phát ngôn thù ghét, không có quy tắc, và đạt 0.15: chỉ có định nghĩa thôi thì không giúp được gì.

## Làm đúng nhiệm vụ trước khi mở rộng {#get-the-task-right-before-you-scale-it}

### Viết hướng dẫn bằng cách thử nghiệm {#write-guidelines-by-testing-them}

Hướng dẫn chỉ xong khi hai người chưa từng nói chuyện với bạn vẫn gán nhãn giống nhau. Muốn vậy phải đi qua nhiều vòng:

1. Tự gán nhãn 30 đến 50 mục và ghi lại mọi chỗ bạn lưỡng lự. Mỗi lần lưỡng lự là một quy tắc còn thiếu.
2. Viết hướng dẫn ngắn: mục đích, một phép thử cho mỗi nhãn ("chỉ chọn *trung thực* nếu mọi khẳng định đều tìm được trong nguồn"), và ví dụ về các ca **ranh giới**, không chỉ các ca dễ.
3. **Chạy thử (pilot)**: nhờ hai hoặc ba người gán nhãn cùng một số mục mà không trao đổi với nhau.
4. Cùng nhau đọc từng chỗ bất đồng. Xác định đó là sơ suất, quy tắc chưa rõ hay khác biệt quan điểm thật sự. Sửa quy tắc, rồi lặp lại với các mục *mới*.
5. Chốt hướng dẫn và đánh số phiên bản. Nếu sau này có thay đổi, hãy gán lại những phần bị ảnh hưởng.

Hãy giữ cho mỗi quyết định thật nhỏ. "Có khẳng định nào không có căn cứ không?" dễ trả lời nhất quán hơn nhiều so với "cho điểm chất lượng từ 1 đến 10". Cho phép người gán nhãn quay lại sửa, và cho họ lựa chọn "không chắc". Nếu không có lựa chọn đó, một ca khó sẽ thành một lần đoán mò trông y hệt mọi nhãn khác.

### Ai gán nhãn, và kiểm tra họ thế nào {#who-annotates-and-how-you-check-them}

Hãy hỏi ai có đủ kiến thức mà câu hỏi đòi hỏi. Với các phán đoán đơn giản, vài người không chuyên có thể thay một chuyên gia: trong bài toán chấm cảm xúc của tiêu đề báo, [Snow et al. (2008)](https://aclanthology.org/D08-1027/) thấy rằng trung bình của khoảng bốn nhãn từ người không chuyên cho mỗi mục khớp với các chuyên gia tốt ngang một chuyên gia khác. Với các phán đoán cần tay nghề, thêm người không chuyên cũng không ích gì, vì tất cả họ cùng bỏ sót những thứ như nhau. Trong ví dụ dịch thuật [ở dưới](#untrained-raters-can-rank-systems-wrongly), người chấm chưa được đào tạo xếp cuối bảng một bản dịch của con người mà giới chuyên nghiệp xếp gần đầu bảng.

Với các nhiệm vụ chủ quan, *ai* còn có nghĩa là góc nhìn của ai. [Sap et al. (2022)](https://arxiv.org/abs/2111.07997) thấy rằng điểm chấm độ độc hại gắn chặt với bản sắc và niềm tin của người chấm, nên nếu một cộng đồng vắng mặt trong số người gán nhãn, góc nhìn của họ cũng vắng mặt trong các nhãn.

Ba bước kiểm tra sau bắt được phần lớn việc làm ẩu: một bài kiểm tra đầu vào ngắn, một số mục đã biết đáp án trộn lẫn vào các mục thật, và việc xem sớm nhãn của từng người, để bạn sửa một chỗ hiểu lầm sau 50 mục chứ không phải sau 5,000 mục.

Một vấn đề mới hơn: "người" đó có thể đang giao việc lại cho chatbot. Trong một nghiên cứu năm 2023 về tóm tắt văn bản, ước tính 30% số crowd worker, tức những người được thuê qua mạng để làm các việc nhỏ có trả tiền, đã làm vậy khi không ai dặn gì. Yêu cầu họ đừng dùng và làm cho việc sao chép khó hơn giúp giảm khoảng một nửa, nhưng không hết hẳn ([Veselovsky et al., 2023](https://arxiv.org/abs/2310.15683)).

## Đo mức đồng thuận {#measuring-agreement}

Hãy để ít nhất hai người gán nhãn độc lập cho một mẫu ngẫu nhiên. Nếu họ hay bất đồng, nhãn không thể đáng tin. Nếu họ đồng ý, nhãn vẫn có thể sai: hai người có thể cùng mắc một lỗi.

### Vì sao phần trăm đồng thuận là chưa đủ {#why-percent-agreement-is-not-enough}

Nếu 95% bình luận là vô hại, hai người luôn bấm "vô hại" sẽ đồng ý với nhau 100% mà chẳng cho bạn biết điều gì. Các chỉ số **hiệu chỉnh theo ngẫu nhiên** có tính đến điều này. Chúng so mức đồng thuận quan sát được với mức mà ta sẽ thấy nếu mọi người gán nhãn ngẫu nhiên nhưng vẫn dùng mỗi nhãn nhiều như trước. Trong ví dụ này, mức kỳ vọng đó đã là 100%, nên con số 100% quan sát được không có giá trị gì. Có ba chỉ số thường gặp:

- **Hệ số kappa của Cohen** dành cho hai người. Bài [[Evaluating LLMs#Checking the judge with Cohens kappa|Evaluating LLMs]] có một ví dụ tính tay.
- **Kappa của Fleiss** mở rộng ý tưởng này cho nhiều người hơn, với số nhãn như nhau ở mọi mục.
- **Alpha của Krippendorff** cho phép số người tùy ý, nhãn bị thiếu và thang đo có thứ tự như 1 đến 5 sao. Vì bao quát được mọi trường hợp này, nó là lựa chọn mặc định tốt.

### Tính tay alpha của Krippendorff {#krippendorffs-alpha-by-hand}

Alpha so sánh tần suất các nhãn *bất đồng*, tức bất đồng quan sát được $$D_o$$, với tần suất bất đồng nếu nhãn là ngẫu nhiên, tức bất đồng kỳ vọng $$D_e$$. Nếu các nhãn không bao giờ bất đồng, alpha bằng 1. Nếu chúng bất đồng nhiều như nhãn ngẫu nhiên, phân số bằng 1 và alpha bằng 0:

$$
\alpha = 1 - \frac{D_o}{D_e} .
$$

Ba người A, B và C chấm tám bình luận với các mức 0 (ổn), 1 (thô lỗ) hoặc 2 (lăng mạ). Mỗi cột của bảng là một bình luận. Có hai nhãn bị thiếu (–). Các điểm chấm là bịa ra để minh họa.

| người gán nhãn | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| A | 0 | 0 | 2 | 1 | 0 | 1 | 0 | 1 |
| B | 0 | 0 | 2 | 1 | 0 | 2 | – | 1 |
| C | 0 | 1 | 2 | – | 0 | 2 | 0 | 1 |

**Quan sát được.** Hai nhãn của cùng một bình luận khác nhau bao nhiêu lần?

1. Chỉ bình luận 2 và 6 có bất đồng.
2. Ở bình luận 2, A và B chọn 0 còn C chọn 1. Đếm các cặp nhãn khác nhau, tính cả hai chiều: A–C, C–A, B–C, C–B, tức là 4.
3. Chia cho số nhãn trừ một: $$4 / 2 = 2$$. Mỗi nhãn được so với hai nhãn khác, và nếu không có bước này thì một bình luận có nhiều nhãn sẽ được tính quá nặng.
4. Ở bình luận 6, A chọn 1 còn hai người kia chọn 2. Vậy lại có 4 cặp tính cả hai chiều, và $$4/2 = 2$$.

Bảng có $$3 \cdot 8 - 2 = 22$$ nhãn. Chia tổng cho con số này:

$$
D_o = \frac{2 + 2}{22} = 0.182 .
$$

**Kỳ vọng.** Hai nhãn sẽ khác nhau bao nhiêu lần nếu chúng không liên quan gì đến bình luận? Bỏ cả 22 nhãn vào một chiếc túi: mười số 0, bảy số 1, năm số 2. Rút một nhãn, để nó ra ngoài, rồi rút nhãn thứ hai.

1. Có 22 cách chọn nhãn thứ nhất và 21 cách chọn nhãn thứ hai, nên tổng cộng có $$22 \cdot 21 = 462$$ cách.
2. Một số 0 và một số 1 rút được theo $$10 \cdot 7$$ cách, một số 0 và một số 2 theo $$10 \cdot 5$$ cách, một số 1 và một số 2 theo $$7 \cdot 5$$ cách.
3. Mỗi trường hợp cũng có thể đến theo thứ tự ngược lại, nên tính hai lần:

$$
D_e = \frac{2\,(10 \cdot 7 + 10 \cdot 5 + 7 \cdot 5)}{22 \cdot 21} = \frac{310}{462} = 0.671 .
$$

**Kết quả.** $$\alpha = 1 - 0.182 / 0.671 = 0.73$$: những người này bất đồng chỉ bằng khoảng một phần tư so với nhãn ngẫu nhiên ($$0.182/0.671 = 0.27$$). Để so sánh, hãy tính phần trăm đồng thuận thô: sáu bình luận có ba nhãn, tức 3 cặp người mỗi bình luận, và hai bình luận có hai nhãn, tức 1 cặp mỗi bình luận, nên có $$6 \cdot 3 + 2 \cdot 1 = 20$$ cặp. Hai cặp bất đồng ở bình luận 2 và hai cặp ở bình luận 6, nên 16 trên 20 cặp đồng ý, tức 80%.

**Thang đo có thứ tự.** Cho đến giờ, 0 so với 2 không tệ hơn 0 so với 1. Nếu thang đo có thứ tự, hãy nhân mỗi bất đồng với bình phương khoảng cách: 1 cho hai mức kề nhau, 4 cho 0 so với 2. Cả hai bất đồng ở đây đều giữa hai mức kề nhau nên $$D_o$$ giữ nguyên, nhưng trong $$D_e$$, các cặp gồm một số 0 và một số 2 giờ được tính bốn lần: $$D_e = 2\,(10 \cdot 7 + 4 \cdot 10 \cdot 5 + 7 \cdot 5) / 462 = 610/462 = 1.320$$. Vậy $$\alpha$$ tăng lên $$1 - 0.182/1.320 = 0.86$$. Luôn ghi rõ bạn dùng phiên bản nào.

### Bao nhiêu là tốt {#what-counts-as-good}

Một quy tắc phổ biến đòi $$\alpha \ge 0.8$$, với 0.67 là mức sàn cho các kết luận tạm thời. Chính Krippendorff về sau gọi 0.8 là "một chuẩn khá thấp" (trích trong Artstein and Poesio, 2008). Không có ngưỡng nào hợp với mọi mục đích, nên hãy báo cáo ba thứ: con số, một khoảng tin cậy, và mọi người bất đồng về chuyện gì. Khoảng tin cậy được tính bằng [[Experiments and Statistics#The bootstrap|bootstrap]]: từ các mục của bạn, rút có hoàn lại một tập mục mới, tính lại $$\alpha$$, rồi lặp lại nhiều lần để xem nó dao động bao nhiêu. Khoảng tin cậy rất quan trọng: chỉ với tám bình luận, khoảng của ta kéo dài từ khoảng 0.3 đến 1.

### Nghịch lý kappa {#the-kappa-paradox}

Kappa và alpha phụ thuộc vào việc mỗi nhãn phổ biến đến đâu, chứ không chỉ vào việc người gán nhãn cẩn thận thế nào. Lấy hai người, mỗi người đúng 90% số lần, độc lập với nhau. Họ đồng ý khi cả hai cùng đúng hoặc cùng sai, điều này xảy ra ở $$0.9^2 + 0.1^2 = 82\%$$ số mục, bất kể nhãn thật là gì. Kappa của Cohen là phần đồng thuận vượt trên mức ngẫu nhiên, chia cho phần lớn nhất có thể vượt được: $$\kappa = (p_o - p_e)/(1 - p_e)$$, trong đó $$p_o$$ là mức đồng thuận quan sát được, ở đây là 0.82, còn $$p_e$$ là mức đồng thuận kỳ vọng do ngẫu nhiên.

- **Một nửa số mục là dương tính.** Mỗi người nói "dương tính" một nửa số lần. Theo ngẫu nhiên, cả hai cùng nói dương tính ở $$0.5^2$$ số trường hợp và cùng nói âm tính ở $$0.5^2$$, nên $$p_e = 0.5$$ và $$\kappa = (0.82 - 0.5)/(1 - 0.5) = 0.64$$.
- **5% số mục là dương tính.** Mỗi người nói "dương tính" với 90% số mục dương tính thật và 10% số mục âm tính, tức là với $$0.05 \cdot 0.9 + 0.95 \cdot 0.1 = 14\%$$ số mục. Giờ $$p_e = 0.14^2 + 0.86^2 = 0.76$$ và $$\kappa = (0.82 - 0.76)/(1 - 0.76) = 0.25$$.

Kappa thấp hơn nhiều (Hình 1), dù hai người vẫn giỏi y như trước.

<figure class="nb-fig">
<svg viewBox="0 0 580 270" width="580" role="img" aria-label="Mức đồng thuận và kappa của hai người gán nhãn giỏi như nhau khi lớp dương tính hiếm dần: đồng thuận giữ ở 0.82, kappa giảm từ 0.64 xuống dưới 0.1">
<line class="grid" x1="60" y1="182" x2="400" y2="182"/>
<line class="grid" x1="60" y1="144" x2="400" y2="144"/>
<line class="grid" x1="60" y1="106" x2="400" y2="106"/>
<line class="grid" x1="60" y1="68" x2="400" y2="68"/>
<line class="grid" x1="60" y1="30" x2="400" y2="30"/>
<line class="ax" x1="60" y1="220" x2="400" y2="220"/>
<line class="ax" x1="60" y1="220" x2="60" y2="30"/>
<text class="ts" x="54" y="224" text-anchor="end">0</text>
<text class="ts" x="54" y="186" text-anchor="end">0.2</text>
<text class="ts" x="54" y="148" text-anchor="end">0.4</text>
<text class="ts" x="54" y="110" text-anchor="end">0.6</text>
<text class="ts" x="54" y="72" text-anchor="end">0.8</text>
<text class="ts" x="54" y="34" text-anchor="end">1</text>
<text class="ts tc" x="60" y="236">0%</text>
<text class="ts tc" x="128" y="236">10%</text>
<text class="ts tc" x="196" y="236">20%</text>
<text class="ts tc" x="264" y="236">30%</text>
<text class="ts tc" x="332" y="236">40%</text>
<text class="ts tc" x="400" y="236">50%</text>
<text class="t tc" x="230" y="258">tỉ lệ mục thật sự dương tính</text>
<line class="c1 thick" x1="66.8" y1="64.2" x2="400" y2="64.2"/>
<path class="c2 thick" d="M66.8,207.5 L73.6,196.8 L80.4,187.4 L87.2,179.2 L94.0,172.0 L100.8,165.6 L107.6,159.9 L114.4,154.7 L121.2,150.1 L128.0,145.9 L141.6,138.5 L155.2,132.4 L168.8,127.2 L182.4,122.7 L196.0,118.9 L209.6,115.6 L223.2,112.7 L236.8,110.2 L250.4,108.1 L264.0,106.2 L277.6,104.6 L291.2,103.2 L304.8,102.0 L318.4,101.0 L332.0,100.2 L345.6,99.5 L359.2,99.0 L372.8,98.7 L386.4,98.5 L400.0,98.4"/>
<circle class="f2" cx="94" cy="172.0" r="4"/>
<text class="t" x="410" y="68.2">đồng thuận thô: 0.82</text>
<text class="t" x="410" y="102.4">kappa của Cohen: 0.64</text>
<text class="ts" x="104" y="202">5% dương tính: kappa 0.25</text>
</svg>
<figcaption>Hình 1. Hai người gán nhãn, mỗi người đúng 90% số lần. Khi mục dương tính hiếm dần, mức đồng thuận thô không đổi nhưng kappa của Cohen tụt dốc, vì hai người gần như luôn nói "không" thì ngẫu nhiên cũng đã hay đồng ý với nhau (tính toán).</figcaption>
</figure>

Kappa thấp ở đây nói lên một điều có thật. Với 5% dương tính, mỗi người đánh dấu dương tính cho 14% tổng số mục, mà chỉ $$0.05 \cdot 0.9 = 4.5\%$$ tổng số mục là được đánh dấu đúng. Vậy khoảng hai phần ba số nhãn dương tính của họ là báo động giả, và nhãn dương tính thật sự không đáng tin. Nhưng điều đó cũng có nghĩa là bạn không thể so kappa giữa các tập dữ liệu có tần suất nhãn khác nhau. Khi một lớp hiếm, hãy báo cáo thêm mức đồng thuận riêng trên lớp đó: trong các mục mà một người đánh dấu dương tính, người kia cũng đánh dấu bao nhiêu? Ở đây cả hai cùng đánh dấu dương tính cho $$0.05 \cdot 0.9^2 + 0.95 \cdot 0.1^2 = 5\%$$ tổng số mục. Đó là $$5/14 = 36\%$$ số mục mà một người đánh dấu dương tính. Tính tương tự cho lớp âm tính, ta được $$77/86 = 90\%$$.

## Gộp nhiều nhãn thành một, hay không gộp {#from-several-labels-to-one-or-not}

### Bỏ phiếu theo đa số và điểm yếu của nó {#majority-vote-and-its-weakness}

Bỏ phiếu theo đa số là cách gộp nhãn thường gặp. Nó giả định rằng ai cũng giỏi như nhau và mắc cùng một kiểu lỗi. Giả sử ba người kiểm tra một bình luận, và 30% bình luận là độc hại:

- A cẩn thận: đúng 90% số lần với cả hai loại bình luận.
- B và C gần như cái gì cũng báo: họ bắt được 95% bình luận độc hại nhưng chỉ cho qua 40% bình luận vô hại.

A nói "ổn", B và C nói "độc hại". Đa số kết luận là độc hại. Giờ hãy dùng những gì ta biết về từng người. Hình dung 1,000 bình luận, 300 độc hại và 700 vô hại, rồi đếm xem bao nhiêu bình luận sẽ nhận đúng ba phiếu này:

- **Bình luận độc hại.** A nói nhầm là "ổn" với 10% của 300, còn lại 30. B và C mỗi người báo động 95% trong số đó: $$30 \cdot 0.95 \cdot 0.95 = 27$$.
- **Bình luận vô hại.** A nói đúng là "ổn" với 90% của 700, còn lại 630. B và C mỗi người báo nhầm 60% trong số đó: $$630 \cdot 0.60 \cdot 0.60 = 227$$.

Vậy chỉ 27 trong $$27 + 227 = 254$$ bình luận này là độc hại, tức xác suất $$27/254 = 0.11$$. Hai phiếu của những người lúc nào cũng báo động mang rất ít thông tin.

Đây chính là [[Bayes' Theorem]], nếu ba người mắc lỗi độc lập với nhau. Với mỗi loại bình luận, hãy nhân tỉ lệ của nó với xác suất của từng phiếu trong ba phiếu. Ở đây "votes" là việc A nói "ổn", còn B và C nói "độc hại":

$$
\frac{P(\text{toxic} \mid \text{votes})}{P(\text{fine} \mid \text{votes})} = \frac{0.3 \cdot 0.10 \cdot 0.95 \cdot 0.95}{0.7 \cdot 0.90 \cdot 0.60 \cdot 0.60} = \frac{0.027}{0.227} .
$$

Trong thực tế không ai đưa sẵn cho bạn các tỉ lệ lỗi này. Mô hình **Dawid–Skene** ước lượng chúng chỉ từ các nhãn: đoán nhãn thật bằng đa số, ước lượng tỉ lệ lỗi của từng người dựa trên phỏng đoán đó, dùng các tỉ lệ này để đoán lại cho tốt hơn, rồi lặp lại. Nó cần đủ nhiều nhãn của mỗi người để học được thói quen của họ. Bài [[Weak Supervision]] giải thích vì sao cách này chạy được dù không có đáp án thật, và thư viện [Crowd-Kit](https://github.com/Toloka/crowd-kit) đã cài đặt sẵn.

### Khi bất đồng chính là thông tin {#when-disagreement-is-the-signal}

Có những bất đồng không bao giờ mất đi, vì cả hai cách hiểu đều hợp lý. Pavlick and Kwiatkowski (2019) hỏi nhiều người xem một câu có khả năng đúng đến đâu khi biết một câu khác. Một cặp câu là "Paula đập con ruồi" và "cú đập diễn ra mạnh tay". Có người thấy câu thứ hai có vẻ đúng, người khác cho rằng câu thứ nhất không nói gì về điều đó. Với khoảng 20% số cặp câu, các điểm chấm tách thành hai nhóm như vậy. Các nhóm tìm thấy từ điểm chấm của một số người cũng xuất hiện trong điểm chấm của những người khác (Hình 2), nên đó không phải là tình cờ. Hỏi thêm người cũng không làm hai nhóm xích lại gần nhau.

<figure class="nb-fig">
<img src="/assets/img/notebook/annotation-human-evaluation-bimodal-judgements.png" alt="Ba biểu đồ tần suất điểm chấm của con người, mỗi biểu đồ có hai đỉnh. Trái: biết rằng một người vô gia cư đang bị một người đàn ông mặc đồ công sở quan sát, có phải hai người đàn ông đang ngủ trong khách sạn không? Một nhóm gần -1.1 và một nhóm gần 0. Giữa: Paula đập con ruồi; cú đập có mạnh không? Hai nhóm gần 0 và 0.7. Phải: ai đó thú nhận rằng một việc đã xảy ra; việc đó có xảy ra không? Một nhóm rộng gần 0 và một nhóm hẹp gần 0.8. Một đường cong chuông nét đứt duy nhất không khớp với biểu đồ nào." width="680" loading="lazy">
<figcaption>Hình 2. Ba cặp câu khiến mọi người chia thành hai phe. Trục ngang là mức độ khả dĩ của câu thứ hai (h) khi biết câu thứ nhất (p); 0 gần như trung lập. Đường nét đứt giả định chỉ có một ý kiến chung cộng với nhiễu, và trượt cả hai nhóm; các đường cong xám cho phép có nhiều nhóm. Chúng được khớp trên các điểm chấm màu xanh, và các điểm màu cam để riêng ra cũng cho thấy đúng hai nhóm đó. Một nhãn trung bình sẽ gần như không đại diện cho ai cả.
<span class="nb-credit">Nguồn: Pavlick and Kwiatkowski (2019), <a href="https://aclanthology.org/Q19-1043/">Inherent Disagreements in Human Textual Inferences</a>, Fig. 4. CC BY 4.0.</span></figcaption>
</figure>

[Plank (2022)](https://arxiv.org/abs/2211.02570) gọi hiện tượng này là **human label variation** (biến thiên nhãn của con người), để phân biệt với lỗi. Từ đó có hai thói quen nên theo. Luôn lưu và công bố nhãn của từng người, không chỉ nhãn thắng cuộc, vì sau này bạn không thể khôi phục lại. Và ở nơi biến thiên là có thật, hãy dùng tỉ lệ phiếu làm mục tiêu ("70% nói là độc hại") thay vì một lớp duy nhất.

## Dùng con người đánh giá văn bản do mô hình sinh ra {#human-evaluation-of-generated-text}

### Hãy hỏi một câu dễ {#ask-an-easy-question}

Có ba dạng câu hỏi thường gặp:

| dạng | câu hỏi | hợp với | cần cẩn thận |
|---|---|---|---|
| thang điểm | "trôi chảy đến đâu, từ 1 đến 7?" | mức độ tuyệt đối | mỗi người dùng thang một kiểu và thích chọn mức giữa |
| so sánh | "A hay B tốt hơn?" | khác biệt nhỏ | cho biết cái nào hơn, không cho biết tốt đến đâu |
| đánh dấu lỗi | "tô đậm mọi lỗi" | biết *vì sao* | chậm, cần người được đào tạo |

So sánh dễ hơn cho điểm. Khi chấm mức độ tích cực của từ và cụm từ, mọi người được xem bốn từ rồi chọn từ tích cực nhất và từ kém tích cực nhất. Khi lặp lại nghiên cứu như vậy với những người khác, điểm số thu được gần như cũ. Để ổn định ngang như thế, thang điểm cần số lượt gán nhãn nhiều hơn gấp ba lần ([Kiritchenko and Mohammad, 2017](https://aclanthology.org/P17-2074/)). Cách biến nhiều phiếu so sánh cặp thành bảng xếp hạng nằm ở bài [[Evaluating LLMs#From pairwise votes to a leaderboard|Evaluating LLMs]].

Dù chọn dạng nào, hãy giấu việc hệ thống nào viết văn bản nào, xáo trộn thứ tự, và mỗi lần chỉ hỏi về một phẩm chất. Một điểm "tổng thể" duy nhất che giấu quá nhiều: [Hosking et al. (2024)](https://arxiv.org/abs/2309.16349) thấy rằng các lỗi về sự thật làm giảm điểm tổng thể ít hơn mức đáng lẽ phải có, và mọi người nhận ra ít lỗi sự thật hơn khi văn bản có giọng tự tin.

### Người chấm chưa được đào tạo có thể xếp hạng sai {#untrained-raters-can-rank-systems-wrongly}

Văn bản càng hay thì những phán đoán vội càng kém. Người chưa được đào tạo phân biệt văn bản của GPT-3, một mô hình ngôn ngữ lớn từ năm 2020, với văn bản của con người không hơn gì đoán mò ([Clark et al., 2021](https://arxiv.org/abs/2107.00061)). Trong dịch máy, Freitag et al. (2021) nhờ các dịch giả chuyên nghiệp đánh dấu mọi lỗi trong những bản dịch mà crowd worker đã xếp hạng từ trước. Thứ hạng thay đổi hoàn toàn (Hình 3): crowd worker từng xếp một bản dịch của con người ở cuối bảng, dưới mọi máy dịch, còn dịch giả chuyên nghiệp đưa cả ba bản dịch của con người lên đầu.

<figure class="nb-fig">
<svg viewBox="0 0 580 285" width="580" role="img" aria-label="Thứ hạng của mười bản dịch Anh–Đức theo crowd worker và theo dịch giả chuyên nghiệp đánh dấu lỗi; ba bản dịch của con người đi từ hạng 1, 4 và 10 lên hạng 1, 2 và 3">
<text class="tb" x="200" y="20" text-anchor="end">crowd worker</text>
<text class="tb" x="380" y="20">dịch giả chuyên nghiệp</text>
<line class="c2 thick" x1="210" y1="44" x2="370" y2="44"/>
<line class="c2 thick" x1="210" y1="119" x2="370" y2="69"/>
<line class="c2 thick" x1="210" y1="269" x2="370" y2="94"/>
<line class="cm" x1="210" y1="94" x2="370" y2="119"/>
<line class="cm" x1="210" y1="69" x2="370" y2="144"/>
<line class="cm" x1="210" y1="244" x2="370" y2="169"/>
<line class="cm" x1="210" y1="169" x2="370" y2="194"/>
<line class="cm" x1="210" y1="194" x2="370" y2="219"/>
<line class="cm" x1="210" y1="144" x2="370" y2="244"/>
<line class="cm" x1="210" y1="219" x2="370" y2="269"/>
<text class="tb" x="200" y="48" text-anchor="end">Người dịch, bản B  1</text>
<text class="tb" x="380" y="48">1  Người dịch, bản B</text>
<text class="tb" x="200" y="123" text-anchor="end">Người dịch, bản A  4</text>
<text class="tb" x="380" y="73">2  Người dịch, bản A</text>
<text class="tb" x="200" y="273" text-anchor="end">Người dịch, bản P  10</text>
<text class="tb" x="380" y="98">3  Người dịch, bản P</text>
<text class="t" x="200" y="98" text-anchor="end">Tohoku-AIP-NTT  3</text>
<text class="t" x="380" y="123">4  Tohoku-AIP-NTT</text>
<text class="t" x="200" y="73" text-anchor="end">OPPO  2</text>
<text class="t" x="380" y="148">5  OPPO</text>
<text class="t" x="200" y="248" text-anchor="end">eTranslation  9</text>
<text class="t" x="380" y="173">6  eTranslation</text>
<text class="t" x="200" y="173" text-anchor="end">Tencent  6</text>
<text class="t" x="380" y="198">7  Tencent</text>
<text class="t" x="200" y="198" text-anchor="end">Huoshan  7</text>
<text class="t" x="380" y="223">8  Huoshan</text>
<text class="t" x="200" y="148" text-anchor="end">Online-B  5</text>
<text class="t" x="380" y="248">9  Online-B</text>
<text class="t" x="200" y="223" text-anchor="end">Online-A  8</text>
<text class="t" x="380" y="273">10  Online-A</text>
</svg>
<figcaption>Hình 3. Cùng mười bản dịch Anh–Đức, do hai nhóm người xếp hạng. Màu cam: do con người dịch; màu xám: hệ thống dịch máy. Bản dịch P không bám sát câu chữ của bản gốc mà diễn đạt lại khá tự do; crowd worker chấm thấp còn dịch giả chuyên nghiệp thì không.
<span class="nb-credit">Dữ liệu: Freitag et al. (2021), <a href="https://arxiv.org/abs/2104.14478">Experts, Errors, and Context</a>, Table 3 (cột WMT và MQM). Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

### Cần bao nhiêu phán đoán, và từ bao nhiêu người {#how-many-judgements-and-from-how-many-people}

Khi so sánh hai hệ thống, số phiếu độc lập cần có phụ thuộc vào mức độ ưa thích lớn đến đâu. Giả sử 60% tổng số người đọc thích hệ thống B hơn. Bảng dưới cho biết số phiếu mà với nó, một kiểm định thống kê tìm ra sự ưa thích trong 80% số nghiên cứu như vậy, khi kiểm định được phép báo động nhầm trong 5% số nghiên cứu không có sự ưa thích nào:

| tỉ lệ thật sự thích B | số phiếu cần |
|---|---|
| 65% | 85 |
| 60% | 194 |
| 55% | 783 |

Nếu không có sự ưa thích nào, tỉ lệ sẽ là 50%. Tỉ lệ 60% cách mức đó 10 điểm và cần 194 phiếu, 55% cách 5 điểm và cần 783 phiếu. Khoảng cách giảm một nửa thì cần số phiếu gấp khoảng bốn lần. Nhiều đánh giá đã công bố quá nhỏ để phát hiện được những khác biệt mà chúng đi tìm (Card et al., 2020).

Các lượt chấm phải độc lập, và thường thì không phải vậy. Giả sử vẫn vài người đó chấm cả hai hệ thống trên mọi mục. Mỗi người có một gu riêng, và có thể thích phong cách của hệ thống B hơn những người khác. Khi có thêm mục, ảnh hưởng của các mục cá biệt và các lượt chấm ẩu sẽ bù trừ nhau. Gu của vài người ấy thì không, vì nó có mặt trong mọi lượt chấm của họ. Bảng dưới cho thấy sai số chuẩn, tức sai số điển hình của khoảng cách đo được giữa hai hệ thống, với điểm chấm từ 0 đến 1. Nó được tính với các mức biến thiên mà Card và cộng sự dùng cho một nhiệm vụ có điểm chấm dao động nhiều:

| số người | số mục | lượt chấm mỗi hệ thống | sai số chuẩn |
|---|---|---|---|
| 3 | 100 | 300 | 0.068 |
| 3 | 500 | 1,500 | 0.065 |
| 10 | 100 | 1,000 | 0.039 |

Số mục gấp năm lần từ cùng ba người chỉ giảm sai số từ 0.068 xuống 0.065. Mười người, mỗi người 100 mục, giảm nó xuống 0.039, dù tổng số lượt chấm ít hơn. Khi phân tích, đừng coi 1,500 lượt chấm của ba người là 1,500 dữ kiện độc lập: hãy lấy mẫu lại cả người lẫn mục trong bootstrap, hoặc dùng mô hình hiệu ứng hỗn hợp (mixed-effects model), một dạng hồi quy ước lượng điểm chấm của mỗi người cao hơn hay thấp hơn trung bình bao nhiêu.

## Mô hình ngôn ngữ làm người gán nhãn {#language-models-as-annotators}

LLM gán nhãn nhanh và rẻ, và đôi khi còn tốt hơn crowd worker. Baumann et al. (2025) lặp lại 37 nhiệm vụ gán nhãn từ các nghiên cứu khoa học xã hội đã công bố, với 18 mô hình. Họ dùng các nhãn để kiểm định giả thuyết, chẳng hạn nhóm văn bản này có tiêu cực hơn nhóm kia không, rồi so các kết luận với kết luận từ nhãn của con người. Ngay cả với các mô hình mạnh, khoảng 31% số giả thuyết dẫn đến kết luận sai. Vì vậy câu hỏi không bao giờ là "LLM có gán nhãn tốt không?" mà là "mô hình này, với prompt này, có đủ tốt cho nhiệm vụ này không?". Muốn trả lời, bạn cần nhãn của con người và ba thói quen sau.

**So nó với nhiều người.** Đồng thuận cao với nhãn của một người chẳng nói lên mấy nếu con người vẫn bất đồng với nhau. **Alternative annotator test** (Calderon et al., 2025) đặt một câu hỏi công bằng hơn: LLM có đồng ý với những người còn lại ngang với mức mà từng người đạt được không? Với ba người A, B và C, trước hết bỏ A ra và hỏi ai khớp với B và C hơn: LLM hay A. Rồi làm tương tự với B và với C. Mô hình đạt nếu nó ít nhất ngang bằng con người trong một nửa số lần so sánh trở lên. Vì rẻ hơn con người, nó được phép kém hơn một chút mà vẫn thắng một lần so sánh. Các tác giả yêu cầu ít nhất ba người gán nhãn, và thấy 50 đến 100 mục là đủ trong đa số trường hợp. Đạt có nghĩa là mô hình cư xử giống một trong những người gán nhãn của bạn; nếu tất cả họ cùng sai một kiểu thì nó cũng vậy.

**Rồi hiệu chỉnh phần sai còn lại.** Giả sử một giám khảo (LLM judge) đánh dấu 78% trong 5,000 câu trả lời là đúng. Với 200 câu trong số đó bạn có thêm nhãn của con người: con người nói 70% là đúng, còn giám khảo nói 77% trên cùng 200 câu ấy. Giám khảo dễ dãi hơn $$77 - 70 = 7$$ điểm phần trăm, vậy hãy trừ đi. Gọi $$\hat\theta$$ (theta) là ước lượng của tỉ lệ câu trả lời đúng:

$$
\hat\theta = 0.78 - (0.77 - 0.70) = 0.71 .
$$

Đây là **prediction-powered inference** (Angelopoulos et al., 2023). Phần hiệu chỉnh làm cho ước lượng đúng về trung bình ngay cả khi giám khảo bị chệch, miễn là 200 câu đó là một mẫu ngẫu nhiên. Giám khảo càng hay đồng ý với con người thì ước lượng càng chính xác. Nếu chỉ dùng 200 nhãn của con người, khoảng tin cậy 95% là $$\pm 1.96 \sqrt{0.7 \cdot 0.3 / 200} = \pm 6.4$$ điểm. Nếu giám khảo và con người khác nhau ở 30 trong 200 câu, ước lượng đã hiệu chỉnh có khoảng tin cậy chỉ $$\pm 5.4$$ điểm. Muốn có khoảng như vậy mà không dùng giám khảo, bạn cần khoảng 276 nhãn của con người. Còn nếu báo cáo 78% với một khoảng tin cậy tí hon, vì có tới 5,000 câu trả lời, thì con số đó trông chính xác mà lại sai.

**Đừng cho người chấm xem câu trả lời của mô hình trước.** Trong một thí nghiệm với 410 người trên các nhiệm vụ chủ quan, việc hiện gợi ý của LLM không giúp mọi người làm nhanh hơn. Nó kéo nhãn của họ về phía mô hình, và sau đó mô hình lại được điểm cao hơn khi đem so với chính các nhãn ấy ([Schroeder et al., 2025](https://arxiv.org/abs/2507.15821)). Những nhãn dùng để kiểm tra thì hãy thu thập mà không có gợi ý.

## Đối xử công bằng với người gán nhãn, và ghi chép lại {#treat-annotators-fairly-and-write-it-down}

**Trả theo thời gian, không theo số lần bấm.** Một nghiên cứu trên 2,676 người làm việc trên Mechanical Turk, trang giao việc nhỏ qua mạng của Amazon, cho thấy mức thu nhập trung vị chỉ khoảng 2 đô la một giờ, một phần vì thời gian tìm việc và phần việc bị từ chối đều không được trả ([Hara et al., 2018](https://arxiv.org/abs/1712.05796)). Hãy bấm giờ lần chạy thử của chính bạn, lấy thời gian của những người chậm hơn, rồi tính ra mức lương theo giờ. Để tham khảo, [Prolific](https://researcher-help.prolific.com/en/article/2273bd), một trang giúp nhà nghiên cứu tìm người tham gia, yêu cầu ít nhất 8 đô la một giờ và khuyến nghị 12 (tính đến 2026).

**Nói rõ mọi người đang đồng ý với điều gì**: mục đích, nhãn sẽ được dùng thế nào, có nội dung gây khó chịu không, và họ có thể dừng lại. Ở trường đại học, hãy hỏi hội đồng đạo đức trước khi bắt đầu; việc trả tiền để gán nhãn không mặc nhiên được miễn xét duyệt ([Shmueli et al., 2021](https://arxiv.org/abs/2104.10097)).

**Báo cáo đủ để người đọc đánh giá được các nhãn.** Một cuộc rà soát 2,667 nhiệm vụ gán nhãn trong các bài báo xử lý ngôn ngữ từ 2018 đến 2025 thấy rằng chỉ 34% công bố hướng dẫn, 19% mô tả việc đào tạo và 35% đưa ra giá trị đồng thuận (Kunilovskaya et al., 2026). Một đoạn ngắn là đủ cho phần lớn thông tin:

- người gán nhãn là ai, được tuyển và đào tạo thế nào, được trả bao nhiêu mỗi giờ;
- toàn bộ hướng dẫn, cùng số mục, số người và số nhãn mỗi mục;
- chỉ số đồng thuận, loại chỉ số và khoảng tin cậy, cách giải quyết bất đồng, và những gì đã bị lọc bỏ;
- với LLM gán nhãn: phiên bản mô hình, prompt, và kết quả so với con người.

Hãy đưa cùng những thông tin đó vào datasheet của tập dữ liệu, tức tài liệu mô tả nó được tạo ra thế nào ([[Data Quality#Writing the data down|Data Quality]]).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Hai người gán nhãn sáu bức ảnh là mèo (c) hoặc chó (d). A: c c d d c d. B: c c d c c d. Tính mức đồng thuận thô và alpha của Krippendorff.</summary>

Họ đồng ý ở 5 trên 6 ảnh, tức 83%. Bất đồng duy nhất cho 2 cặp có thứ tự, chia cho $$2 - 1 = 1$$, và có 12 nhãn, nên $$D_o = 2/12 = 0.167$$. A có 3 c và 3 d, B có 4 c và 2 d, nên trong túi có 7 nhãn c và 5 nhãn d, và $$D_e = 2 \cdot 7 \cdot 5 / (12 \cdot 11) = 70/132 = 0.530$$. Khi đó $$\alpha = 1 - 0.167/0.530 = 0.69$$. Với sáu ảnh thì khoảng tin cậy sẽ rất rộng, nên đây chỉ là bài tập.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Ba đồng nghiệp chấm 1,000 đầu ra của mỗi hệ thống trong hai hệ thống. Khác biệt trông rất có ý nghĩa thống kê khi coi mọi lượt chấm là độc lập. Sai ở đâu?</summary>

Gu của mỗi người ảnh hưởng đến mọi lượt chấm của họ, và thêm mục không làm nó trung hòa đi, nên độ bất định thật lớn hơn nhiều so với mức mà phép kiểm định giả định. Kết quả này nói về ba đồng nghiệp ấy, không phải về người đọc nói chung. Hãy tuyển thêm người, mỗi người chấm ít mục hơn, và dùng cách phân tích có tính đến yếu tố người chấm.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một giám khảo LLM nói 60% trong 10,000 câu trả lời là tốt. Trên 300 câu ngẫu nhiên có nhãn của con người, giám khảo nói 58% còn con người nói 64%. Bạn báo cáo gì?</summary>

Trên mẫu đã kiểm tra, giám khảo khắt khe hơn 6 điểm, nên ước lượng sau hiệu chỉnh là $$0.60 - (0.58 - 0.64) = 0.66$$. Hãy báo cáo kèm một khoảng tin cậy có tính đến độ bất định từ 300 nhãn của con người, vì đó là phần lớn nhất. Đừng báo cáo 60%.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn đang thu thập nhãn cho câu hỏi "câu đùa này có xúc phạm không?" và mức đồng thuận vẫn thấp sau hai vòng cải thiện hướng dẫn. Bạn làm gì?</summary>

Hãy tự hỏi bạn muốn một chuẩn chung hay ý kiến của mọi người. Nếu phải áp dụng một chính sách thì quy tắc vẫn còn lỗ hổng: đọc các bất đồng và viết ra cách xử lý cho những ca đó. Nếu bạn muốn biết mọi người phản ứng thế nào thì đồng thuận thấp chính là một phát hiện. Hãy giữ mọi nhãn, báo cáo phân phối, mô tả người gán nhãn là ai, và huấn luyện hoặc kiểm tra theo tỉ lệ phiếu thay vì nhãn đa số.

</details>

## Tìm hiểu thêm {#learn-more}

- [Artstein and Poesio, Inter-Coder Agreement for Computational Linguistics](https://aclanthology.org/J08-4004/): bài tổng quan chuẩn mực về kappa, alpha và cách diễn giải chúng.
- [Google PAIR, People + AI Guidebook: Data Collection + Evaluation](https://pair.withgoogle.com/chapter/data-collection/): lời khuyên thực tế về hướng dẫn, công cụ và cách làm việc với người gán nhãn.
- [Stanford CS329X, Deep Dive into Data (slides)](https://web.stanford.edu/class/cs329x/slides_2324/s8_data.pdf): đi từng bước qua việc thiết kế một nhiệm vụ gán nhãn, từ khóa học về công nghệ ngôn ngữ lấy con người làm trung tâm.
- [Card et al., With Little Power Comes Great Responsibility](https://arxiv.org/abs/2010.06595): một phép đánh giá cần bao nhiêu người và bao nhiêu mục.
- [Calderon et al., The Alternative Annotator Test](https://arxiv.org/abs/2501.10970) và [Angelopoulos et al., Prediction-Powered Inference](https://arxiv.org/abs/2301.09633): kiểm tra một LLM gán nhãn, và hiệu chỉnh các lỗi của nó.
- [Baumann et al., Large Language Model Hacking](https://arxiv.org/abs/2509.08825): việc chọn mô hình và prompt có thể làm thay đổi kết luận của một nghiên cứu ra sao.
- [Hamel Husain, AI Evals FAQ](https://hamel.dev/blog/posts/evals-faq/): góc nhìn của người làm thực tế cho các nhóm sản phẩm, gồm lý do nên dùng nhãn đạt/không đạt và giao cho một chuyên gia chịu trách nhiệm.
- [Kunilovskaya et al., Who Annotates in NLP?](https://arxiv.org/abs/2606.02255): các bài báo cho biết những gì về người gán nhãn, và một danh sách tối thiểu.
