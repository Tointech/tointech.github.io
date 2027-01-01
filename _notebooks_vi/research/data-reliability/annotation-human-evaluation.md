---
title: Annotation and Human Evaluation
subtitle: "Gán nhãn dữ liệu và đánh giá bằng con người"
updated: 2027-01-01
order: 2
tags: [data-reliability, data, evaluation]
aliases: [Annotation, Human Evaluation, Inter-Annotator Agreement, Krippendorff's Alpha, Crowdsourcing]
---
> **Vì sao quan trọng?** Phần lớn "đáp án đúng" thực ra là phán đoán của một ai đó: có người đã quyết định rằng bình luận này độc hại, bản tóm tắt kia trung thực, tấm phim nọ bất thường. Nếu hướng dẫn mơ hồ hoặc hỏi nhầm người, mô hình sẽ học sai, và chính phép đánh giá cũng không báo cho bạn biết. Bài này nói về cách thu thập những phán đoán đáng tin, và cách biết nên tin chúng đến mức nào, kể cả khi người chấm là một mô hình ngôn ngữ.

**Cần biết trước:** [[Data Quality]] · [[Evaluation Metrics]] · [[Expectation and Variance]] · [[Experiments and Statistics]]<br>**Đọc tiếp:** [[Evaluating LLMs]] · [[Weak Supervision]] · [[RLHF and DPO]] · [[Evaluating Prediction Models in Practice]]
{: .nb-path}

## Một chuẩn chung hay nhiều ý kiến {#one-standard-or-many-opinions}

Trước khi viết bất kỳ hướng dẫn nào, hãy xác định bạn đang hỏi câu nào trong hai câu sau ([Röttger et al., 2022](https://arxiv.org/abs/2112.07475)):

- **Theo quy định (prescriptive)**: mục này có khớp với định nghĩa *của chúng tôi* không? Bạn muốn mọi người gán nhãn đều áp dụng cùng một quy tắc, ví dụ chính sách nội dung của một nền tảng. Bất đồng là lỗi, hoặc là lỗ hổng trong quy tắc.
- **Theo cảm nhận (descriptive)**: *bạn* nghĩ gì về mục này? Bạn muốn khảo sát ý kiến. Bất đồng là một phần của câu trả lời.

Lựa chọn này làm nhãn thay đổi rất nhiều. Röttger và cộng sự đưa cùng 200 bài đăng cho ba nhóm, mỗi nhóm 20 người. Khi được hỏi "cá nhân bạn có thấy bài này mang tính thù ghét không?", nhóm thứ nhất chỉ đạt mức đồng thuận 0.20 (kappa của Fleiss: 0 là ngang ngẫu nhiên, 1 là hoàn hảo). Nhóm thứ hai nhận một bộ quy tắc chi tiết và đạt 0.78. Nhóm thứ ba chỉ nhận một định nghĩa ngắn về phát ngôn thù ghét, không có quy tắc, và đạt 0.15: chỉ có định nghĩa thôi thì không giúp được gì.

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

Hãy hỏi ai có đủ kiến thức mà câu hỏi đòi hỏi. Với các phán đoán đơn giản, vài người không chuyên có thể thay một chuyên gia: trong bài toán chấm cảm xúc của tiêu đề báo, [Snow et al. (2008)](https://aclanthology.org/D08-1027/) thấy rằng trung bình bốn nhãn của người không chuyên cho mỗi mục đạt mức đồng thuận ngang một chuyên gia. Với các phán đoán cần tay nghề, thêm người không chuyên cũng không ích gì, vì họ có chung một điểm mù. Ta sẽ gặp một ví dụ rất rõ ở phần dưới.

Với các nhiệm vụ chủ quan, *ai* còn có nghĩa là góc nhìn của ai. [Sap et al. (2022)](https://arxiv.org/abs/2111.07997) thấy rằng điểm chấm độ độc hại gắn chặt với bản sắc và niềm tin của người chấm, nên một nhóm người chấm thiếu vắng cộng đồng nào thì cũng thiếu luôn phán đoán của cộng đồng đó.

Ba bước kiểm tra sau bắt được phần lớn việc làm ẩu: một bài kiểm tra đầu vào ngắn, một số mục đã biết đáp án trộn lẫn vào các mục thật, và việc xem sớm nhãn của từng người, để bạn sửa một chỗ hiểu lầm sau 50 mục chứ không phải sau 5,000 mục.

Một vấn đề mới hơn: "người" đó có thể đang giao việc lại cho chatbot. Trong một nghiên cứu năm 2023 về tóm tắt văn bản, ước tính 30% người làm việc qua nền tảng đám đông (crowd worker) đã làm vậy khi không ai dặn gì. Yêu cầu họ đừng dùng và làm cho việc sao chép khó hơn giúp giảm khoảng một nửa, nhưng không hết hẳn ([Veselovsky et al., 2023](https://arxiv.org/abs/2310.15683)).

## Đo mức đồng thuận {#measuring-agreement}

Hãy để ít nhất hai người gán nhãn độc lập cho một mẫu ngẫu nhiên. Nếu họ hay bất đồng, nhãn không thể đáng tin. Nếu họ đồng ý, nhãn vẫn có thể sai: hai người có thể cùng mắc một lỗi.

### Vì sao phần trăm đồng thuận là chưa đủ {#why-percent-agreement-is-not-enough}

Nếu 95% bình luận là vô hại, hai người luôn bấm "vô hại" sẽ đồng ý với nhau 100% mà chẳng cho bạn biết điều gì. Các chỉ số **hiệu chỉnh theo ngẫu nhiên** so mức đồng thuận quan sát được với mức mà ta sẽ thấy nếu mọi người gán nhãn bừa với cùng tần suất nhãn:

- **Hệ số kappa của Cohen** dành cho hai người. Bài [[Evaluating LLMs#Checking the judge with Cohens kappa|Evaluating LLMs]] có một ví dụ tính tay.
- **Kappa của Fleiss** mở rộng ý tưởng này cho nhiều người hơn, với số nhãn như nhau ở mọi mục.
- **Alpha của Krippendorff** cho phép số người tùy ý, nhãn bị thiếu và thang đo có thứ tự. Đây là lựa chọn mặc định tốt.

### Tính tay alpha của Krippendorff {#krippendorffs-alpha-by-hand}

Alpha so sánh tần suất các nhãn *bất đồng* với tần suất bất đồng nếu nhãn là ngẫu nhiên. Nó bằng một trừ đi tỉ số giữa bất đồng quan sát được và bất đồng kỳ vọng, nên 1 nghĩa là không có bất đồng nào, còn 0 nghĩa là không hơn gì ngẫu nhiên:

$$
\alpha = 1 - \frac{D_o}{D_e} .
$$

Ba người chấm tám bình luận với các mức 0 (ổn), 1 (thô lỗ) hoặc 2 (lăng mạ). Có hai nhãn bị thiếu. Các con số là bịa ra để minh họa.

| người gán nhãn | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| A | 0 | 0 | 2 | 1 | 0 | 1 | 0 | 1 |
| B | 0 | 0 | 2 | 1 | 0 | 2 | – | 1 |
| C | 0 | 1 | 2 | – | 0 | 2 | 0 | 1 |

**Quan sát được.** Hai nhãn của cùng một bình luận khác nhau bao nhiêu lần?

1. Chỉ bình luận 2 và 6 có bất đồng.
2. Ở bình luận 2, A và B chọn 0 còn C chọn 1. Đếm các cặp nhãn khác nhau, tính cả hai chiều: A–C, C–A, B–C, C–B, tức là 4.
3. Chia cho số nhãn trừ một: $$4 / 2 = 2$$. Mỗi nhãn được so với hai nhãn khác, và nếu không có bước này thì một bình luận có nhiều nhãn sẽ được tính quá nặng.
4. Bình luận 6 cũng cho 2.

Tổng cộng có 22 nhãn, nên

$$
D_o = \frac{2 + 2}{22} = 0.182 .
$$

**Kỳ vọng.** Hai nhãn sẽ khác nhau bao nhiêu lần nếu chúng không liên quan gì đến bình luận? Bỏ cả 22 nhãn vào một chiếc túi: mười số 0, bảy số 1, năm số 2. Rút hai nhãn không hoàn lại.

1. Có $$22 \cdot 21 = 462$$ cách rút một nhãn thứ nhất và một nhãn thứ hai.
2. Một số 0 và một số 1 rút được theo $$10 \cdot 7$$ cách, một số 0 và một số 2 theo $$10 \cdot 5$$ cách, một số 1 và một số 2 theo $$7 \cdot 5$$ cách.
3. Mỗi trường hợp cũng có thể đến theo thứ tự ngược lại, nên tính hai lần:

$$
D_e = \frac{2\,(10 \cdot 7 + 10 \cdot 5 + 7 \cdot 5)}{22 \cdot 21} = \frac{310}{462} = 0.671 .
$$

**Kết quả.** $$\alpha = 1 - 0.182 / 0.671 = 0.73$$: những người này bất đồng chỉ bằng khoảng một phần tư so với nhãn ngẫu nhiên. Mức đồng thuận thô là 16 trên 20 cặp, tức 80%.

**Thang đo có thứ tự.** Cho đến giờ, 0 so với 2 không tệ hơn 0 so với 1. Nếu thang đo có thứ tự, hãy nhân mỗi bất đồng với bình phương khoảng cách: 1 cho hai mức kề nhau, 4 cho 0 so với 2. Cả hai bất đồng ở đây đều giữa hai mức kề nhau nên $$D_o$$ giữ nguyên, nhưng $$D_e$$ tăng lên $$610/462 = 1.320$$ và $$\alpha$$ thành 0.86. Luôn ghi rõ bạn dùng phiên bản nào.

### Bao nhiêu là tốt {#what-counts-as-good}

Một quy tắc phổ biến đòi $$\alpha \ge 0.8$$, với 0.67 là mức sàn cho các kết luận tạm thời. Chính Krippendorff về sau gọi 0.8 là "một chuẩn khá thấp" (trích trong Artstein and Poesio, 2008). Không có ngưỡng nào hợp với mọi mục đích, nên hãy báo cáo ba thứ: con số, một khoảng tin cậy tính bằng [[Experiments and Statistics#The bootstrap|bootstrap]] trên các mục, và mọi người bất đồng về chuyện gì. Khoảng tin cậy rất quan trọng: chỉ với tám bình luận, khoảng của ta kéo dài từ khoảng 0.3 đến 1.

### Nghịch lý kappa {#the-kappa-paradox}

Kappa và alpha phụ thuộc vào việc mỗi nhãn phổ biến đến đâu, chứ không chỉ vào việc người gán nhãn cẩn thận thế nào. Lấy hai người, mỗi người đúng 90% số lần, độc lập với nhau. Họ đồng ý ở $$0.9^2 + 0.1^2 = 82\%$$ số mục, bất kể nhãn thật là gì. Khi một nửa số mục là dương tính, kappa của họ là 0.64. Khi chỉ 5% là dương tính, kappa còn 0.25 (Hình 1), dù hai người vẫn giỏi y như trước.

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

Kappa thấp ở đây không phải là lỗi. Với 5% dương tính, phần lớn các mục mà hai người này gọi là dương tính đều là báo động giả, nên nhãn dương tính thật sự không đáng tin. Nhưng điều đó có nghĩa là bạn không thể so kappa giữa các tập dữ liệu có tần suất nhãn khác nhau. Khi một lớp hiếm, hãy báo cáo thêm mức đồng thuận riêng trên lớp đó: trong các mục mà một người đánh dấu dương tính, người kia cũng đánh dấu bao nhiêu? Ở đây là 36%, so với 90% cho lớp âm tính.

## Gộp nhiều nhãn thành một, hay không gộp {#from-several-labels-to-one-or-not}

### Bỏ phiếu theo đa số và điểm yếu của nó {#majority-vote-and-its-weakness}

Bỏ phiếu theo đa số là cách gộp nhãn thường gặp. Nó giả định rằng ai cũng giỏi như nhau và mắc cùng một kiểu lỗi. Giả sử ba người kiểm tra một bình luận, và 30% bình luận là độc hại:

- A cẩn thận: đúng 90% số lần với cả hai loại bình luận.
- B và C gần như cái gì cũng báo: họ bắt được 95% bình luận độc hại nhưng chỉ cho qua 40% bình luận vô hại.

A nói "ổn", B và C nói "độc hại". Đa số kết luận là độc hại. Giờ hãy dùng những gì ta biết về từng người. Hình dung 1,000 bình luận, 300 độc hại và 700 vô hại, rồi đếm xem bao nhiêu bình luận sẽ nhận đúng ba phiếu này:

- **Bình luận độc hại.** A nói nhầm là "ổn" với 10% của 300, còn lại 30. B và C mỗi người báo động 95% trong số đó: $$30 \cdot 0.95 \cdot 0.95 = 27$$.
- **Bình luận vô hại.** A nói đúng là "ổn" với 90% của 700, còn lại 630. B và C mỗi người báo nhầm 60% trong số đó: $$630 \cdot 0.60 \cdot 0.60 = 227$$.

Vậy chỉ 27 trong 254 bình luận này là độc hại, xác suất 0.11. Hai phiếu của những người lúc nào cũng báo động mang rất ít thông tin.

Đây chính là [[Bayes' Theorem]], nếu ba người mắc lỗi độc lập với nhau:

$$
\frac{P(\text{toxic} \mid \text{votes})}{P(\text{fine} \mid \text{votes})} = \frac{0.3 \cdot 0.10 \cdot 0.95 \cdot 0.95}{0.7 \cdot 0.90 \cdot 0.60 \cdot 0.60} = \frac{0.027}{0.227} .
$$

Trong thực tế không ai đưa sẵn cho bạn các tỉ lệ lỗi này. Mô hình **Dawid–Skene** ước lượng chúng chỉ từ các nhãn: đoán nhãn thật bằng đa số, ước lượng tỉ lệ lỗi của từng người dựa trên phỏng đoán đó, dùng các tỉ lệ này để đoán lại cho tốt hơn, rồi lặp lại. Nó cần đủ nhiều nhãn của mỗi người để học được thói quen của họ. Bài [[Weak Supervision]] giải thích vì sao cách này chạy được dù không có đáp án thật, và thư viện [Crowd-Kit](https://github.com/Toloka/crowd-kit) đã cài đặt sẵn.

### Khi bất đồng chính là thông tin {#when-disagreement-is-the-signal}

Có những bất đồng không bao giờ mất đi, vì cả hai cách hiểu đều hợp lý. Pavlick and Kwiatkowski (2019) hỏi nhiều người xem một câu có khả năng đúng đến đâu khi biết một câu khác. Với khoảng 20% số cặp câu, các điểm chấm tách thành hai nhóm riêng, và quy luật tìm thấy ở một số người vẫn đúng với những người khác (Hình 2). Hỏi thêm người cũng không làm hai nhóm xích lại gần nhau.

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

So sánh dễ hơn cho điểm. Khi chấm mức độ tích cực của từ và cụm từ, việc yêu cầu chọn cái tốt nhất và tệ nhất trong bốn cái cho ra điểm số ổn định ngang thang điểm mà chỉ tốn 30% số lượt gán nhãn ([Kiritchenko and Mohammad, 2017](https://aclanthology.org/P17-2074/)). Cách biến nhiều phiếu so sánh cặp thành bảng xếp hạng nằm ở bài [[Evaluating LLMs#From pairwise votes to a leaderboard|Evaluating LLMs]].

Dù chọn dạng nào, hãy giấu việc hệ thống nào viết văn bản nào, xáo trộn thứ tự, và mỗi lần chỉ hỏi về một phẩm chất. Một điểm "tổng thể" duy nhất che giấu quá nhiều: [Hosking et al. (2024)](https://arxiv.org/abs/2309.16349) thấy rằng điểm tổng thể phản ánh chưa đủ các lỗi về sự thật, và mọi người nhận ra ít lỗi sự thật hơn khi văn bản có giọng tự tin.

### Người chấm chưa được đào tạo có thể xếp hạng sai {#untrained-raters-can-rank-systems-wrongly}

Văn bản càng hay thì những phán đoán vội càng kém. Người chưa được đào tạo phân biệt văn bản của GPT-3 với văn bản của con người không hơn gì đoán mò ([Clark et al., 2021](https://arxiv.org/abs/2107.00061)). Trong dịch máy, Freitag et al. (2021) nhờ các dịch giả chuyên nghiệp đánh dấu mọi lỗi trong những bản dịch mà crowd worker đã xếp hạng từ trước. Thứ hạng thay đổi hoàn toàn (Hình 3): crowd worker từng xếp một bản dịch của con người ở cuối bảng, dưới mọi máy dịch, còn dịch giả chuyên nghiệp đưa cả ba bản dịch của con người lên đầu.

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
<figcaption>Hình 3. Cùng mười bản dịch Anh–Đức, do hai nhóm người xếp hạng. Màu cam: do con người dịch; màu xám: hệ thống dịch máy. Bản dịch P là một bản diễn đạt lại khá tự do; crowd worker chấm thấp còn dịch giả chuyên nghiệp thì không.
<span class="nb-credit">Dữ liệu: Freitag et al. (2021), <a href="https://arxiv.org/abs/2104.14478">Experts, Errors, and Context</a>, Table 3 (cột WMT và MQM). Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

### Cần bao nhiêu phán đoán, và từ bao nhiêu người {#how-many-judgements-and-from-how-many-people}

Khi so sánh hai hệ thống, số phiếu độc lập cần có phụ thuộc vào mức độ ưa thích lớn đến đâu. Để phát hiện được nó trong 80% trường hợp ở mức ý nghĩa 5% thông thường:

| tỉ lệ thật sự thích B | số phiếu cần |
|---|---|
| 65% | 85 |
| 60% | 194 |
| 55% | 783 |

Khoảng cách giảm một nửa thì cần số phiếu gấp khoảng bốn lần. Nhiều đánh giá đã công bố quá nhỏ để phát hiện được những khác biệt mà chúng đi tìm (Card et al., 2020).

Các lượt chấm phải độc lập, và thường thì không phải vậy. Giả sử vẫn vài người đó chấm cả hai hệ thống trên mọi mục. Mỗi người có một gu riêng, và có thể thích phong cách của hệ thống B hơn những người khác. Thêm mục sẽ làm trung hòa các mục cá biệt và nhiễu, nhưng không trung hòa được gu của vài người ấy. Bảng dưới cho thấy độ bất định của khoảng cách đo được, trên thang từ 0 đến 1, tính với các mức biến thiên mà Card và cộng sự dùng cho một nhiệm vụ nhiều nhiễu:

| số người | số mục | lượt chấm mỗi hệ thống | sai số chuẩn |
|---|---|---|---|
| 3 | 100 | 300 | 0.068 |
| 3 | 500 | 1,500 | 0.065 |
| 10 | 100 | 1,000 | 0.039 |

Số mục gấp năm lần từ cùng ba người gần như chẳng thêm được gì; thêm người thì có. Khi phân tích, đừng coi 1,500 lượt chấm của ba người là 1,500 dữ kiện độc lập: hãy lấy mẫu lại cả người lẫn mục trong bootstrap, hoặc dùng mô hình hiệu ứng hỗn hợp (mixed-effects model), trong đó mỗi người có một độ lệch riêng.

## Mô hình ngôn ngữ làm người gán nhãn {#language-models-as-annotators}

LLM gán nhãn nhanh và rẻ, và đôi khi còn tốt hơn crowd worker. Baumann et al. (2025) lặp lại 37 nhiệm vụ gán nhãn từ các nghiên cứu khoa học xã hội đã công bố, với 18 mô hình. Ngay cả với các mô hình mạnh, khoảng 31% số giả thuyết được kiểm tra dẫn đến kết luận sai. Vì vậy câu hỏi không bao giờ là "LLM có gán nhãn tốt không?" mà là "mô hình này, với prompt này, có đủ tốt cho nhiệm vụ này không?". Muốn trả lời, bạn cần nhãn của con người và ba thói quen sau.

**So nó với nhiều người.** Đồng thuận cao với nhãn của một người chẳng nói lên mấy nếu con người vẫn bất đồng với nhau. **Alternative annotator test** (Calderon et al., 2025) đặt một câu hỏi công bằng hơn: LLM có đồng ý với những người còn lại ngang với mức mà từng người đạt được không? Lần lượt bỏ ra một người, rồi so LLM với người đó, lấy những người còn lại làm chuẩn. Mô hình đạt nếu nó ngang hoặc hơn ít nhất một nửa số người, sau khi được châm chước một chút vì rẻ hơn. Các tác giả yêu cầu ít nhất ba người gán nhãn, và thấy 50 đến 100 mục là đủ trong đa số trường hợp. Đạt có nghĩa là mô hình cư xử giống một trong những người gán nhãn của bạn; nếu tất cả họ cùng sai một kiểu thì nó cũng vậy.

**Rồi hiệu chỉnh phần sai còn lại.** Giả sử một giám khảo (LLM judge) đánh dấu 78% trong 5,000 câu trả lời là đúng. Với 200 câu trong số đó bạn có thêm nhãn của con người: con người nói 70% là đúng, còn giám khảo nói 77% trên cùng 200 câu ấy. Giám khảo dễ dãi hơn 7 điểm, vậy hãy trừ đi:

$$
\hat\theta = 0.78 - (0.77 - 0.70) = 0.71 .
$$

Đây là **prediction-powered inference** (Angelopoulos et al., 2023). Phần hiệu chỉnh làm cho ước lượng đúng về trung bình ngay cả khi giám khảo bị chệch, miễn là 200 câu đó là một mẫu ngẫu nhiên. Một giám khảo tốt làm cho ước lượng chính xác hơn. Nếu giám khảo và con người khác nhau ở 30 trong 200 câu, khoảng tin cậy 95% là $$\pm 5.4$$ điểm, so với $$\pm 6.4$$ nếu chỉ dùng 200 nhãn của con người: như thể bạn đã gán nhãn khoảng 276 câu. Còn nếu báo cáo 78% với một khoảng tin cậy tí hon, vì có tới 5,000 câu trả lời, thì đó là một con số rất chụm mà sai.

**Đừng cho người chấm xem câu trả lời của mô hình trước.** Trong một thí nghiệm với 410 người trên các nhiệm vụ chủ quan, việc hiện gợi ý của LLM không giúp mọi người làm nhanh hơn. Nó kéo nhãn của họ về phía mô hình, và sau đó mô hình lại được điểm cao hơn khi đem so với chính các nhãn ấy ([Schroeder et al., 2025](https://arxiv.org/abs/2507.15821)). Những nhãn dùng để kiểm tra thì hãy thu thập mà không có gợi ý.

## Đối xử công bằng với người gán nhãn, và ghi chép lại {#treat-annotators-fairly-and-write-it-down}

**Trả theo thời gian, không theo số lần bấm.** Một nghiên cứu trên 2,676 người làm việc trên Mechanical Turk cho thấy mức thu nhập trung vị chỉ khoảng 2 đô la một giờ, một phần vì thời gian tìm việc và phần việc bị từ chối đều không được trả ([Hara et al., 2018](https://arxiv.org/abs/1712.05796)). Hãy bấm giờ lần chạy thử của chính bạn, lấy thời gian của những người chậm hơn, rồi tính ra mức lương theo giờ. Để tham khảo, [Prolific](https://researcher-help.prolific.com/en/article/2273bd) yêu cầu ít nhất 8 đô la một giờ và khuyến nghị 12 (tính đến 2026).

**Nói rõ mọi người đang đồng ý với điều gì**: mục đích, nhãn sẽ được dùng thế nào, có nội dung gây khó chịu không, và họ có thể dừng lại. Ở trường đại học, hãy hỏi hội đồng đạo đức trước khi bắt đầu; việc trả tiền để gán nhãn không mặc nhiên được miễn xét duyệt ([Shmueli et al., 2021](https://arxiv.org/abs/2104.10097)).

**Báo cáo đủ để người đọc đánh giá được các nhãn.** Một cuộc rà soát 2,667 nhiệm vụ gán nhãn trong các bài báo xử lý ngôn ngữ từ 2018 đến 2025 thấy rằng chỉ 34% công bố hướng dẫn, 19% mô tả việc đào tạo và 35% đưa ra giá trị đồng thuận (Kunilovskaya et al., 2026). Một đoạn ngắn là đủ cho phần lớn thông tin:

- người gán nhãn là ai, được tuyển và đào tạo thế nào, được trả bao nhiêu mỗi giờ;
- toàn bộ hướng dẫn, cùng số mục, số người và số nhãn mỗi mục;
- chỉ số đồng thuận, loại chỉ số và khoảng tin cậy, cách giải quyết bất đồng, và những gì đã bị lọc bỏ;
- với LLM gán nhãn: phiên bản mô hình, prompt, và kết quả so với con người.

Hãy đưa cùng những thông tin đó vào datasheet của tập dữ liệu ([[Data Quality#Writing the data down|Data Quality]]).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Hai người gán nhãn sáu bức ảnh là mèo (c) hoặc chó (d). A: c c d d c d. B: c c d c c d. Tính mức đồng thuận thô và alpha của Krippendorff.</summary>

Họ đồng ý ở 5 trên 6 ảnh, tức 83%. Bất đồng duy nhất cho 2 cặp có thứ tự, chia cho $$2 - 1 = 1$$, nên $$D_o = 2/12 = 0.167$$. Trong túi có 7 nhãn c và 5 nhãn d, nên $$D_e = 2 \cdot 7 \cdot 5 / (12 \cdot 11) = 70/132 = 0.530$$. Khi đó $$\alpha = 1 - 0.167/0.530 = 0.69$$. Với sáu ảnh thì khoảng tin cậy sẽ rất rộng, nên đây chỉ là bài tập.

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
