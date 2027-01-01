---
title: Weak Supervision
subtitle: "Giám sát yếu"
updated: 2027-01-01
order: 5
tags: [limited-labels, weak-supervision]
aliases: [Weakly Supervised Learning, Weak Labels, Programmatic Labeling, Snorkel, Noisy Labels, Positive-Unlabeled Learning]
---
> **Vì sao quan trọng?** Nhãn sạch, đầy đủ và chi tiết là ngoại lệ chứ không phải quy luật. Trong các dự án thật, nhãn thường bị thiếu ở phần lớn ví dụ, thô hơn mức dự đoán ta cần (một tag cho cả bức ảnh, một điểm đánh giá cho cả bài nhận xét), hoặc đơn giản là thỉnh thoảng sai; đôi khi hoàn toàn không có nhãn, chỉ có vài quy tắc kinh nghiệm, một cơ sở tri thức hoặc ví dụ của một lớp duy nhất. Weak supervision (giám sát yếu) là bộ công cụ để huấn luyện trên những tín hiệu như vậy, và đó là cách mà nhiều tập dữ liệu trong sản phẩm thực tế, cũng như dữ liệu quy mô web đứng sau các mô hình như [[CLIP]], thực sự được gán nhãn.

**Cần biết trước:** [[Semi-Supervised Learning]] · [[Bayes' Theorem]] · [[Logistic Regression]] · [[Cross-Entropy and KL Divergence]] · [[Convolutional Neural Networks]]<br>**Đọc tiếp:** [[Multiple Instance Learning]] · [[Data Quality]] · [[Calibration and Uncertainty]]
{: .nb-path}

## Ba kiểu nhãn yếu {#three-ways-a-label-can-be-weak}
Zhou (2018) chia weak supervision thành ba loại, dựa trên việc các nhãn hiện có thiếu hụt thế nào so với trường hợp lý tưởng là mỗi ví dụ có một nhãn đúng và chi tiết:

- **Không đầy đủ** (incomplete): chỉ một tập con nhỏ các ví dụ có nhãn. Trong một triệu ảnh sản phẩm, chỉ một nghìn ảnh có ghi danh mục.
- **Thô** (inexact): nhãn thô hơn mức dự đoán ta cần. Một bức ảnh được gắn tag "chó" nhưng ta muốn một mặt nạ (mask) theo pixel cho con chó; một video được đánh dấu có một sự kiện chỉ kéo dài năm giây trong đó; một bài nhận xét có số sao nhưng ta muốn biết câu nào mang ý tiêu cực.
- **Sai lệch** (inaccurate): có nhãn nhưng một số nhãn sai. Người gán nhãn thuê ngoài đoán bừa, nhãn được lấy từ hashtag, hoặc một biểu thức chính quy gán nhãn sai cho những gì nó khớp.

Tập dữ liệu thật pha trộn cả ba kiểu, và mỗi kiểu có bộ công cụ riêng. Nhãn không đầy đủ chủ yếu thuộc về [[Semi-Supervised Learning]] và active learning; bài này chỉ điểm qua nó, và dành phần lớn thời lượng cho nhãn thô và nhãn sai, cho việc gán nhãn bằng chương trình (cố ý tạo ra nhãn sai lệch ở quy mô lớn), và cho trường hợp đặc biệt khi chỉ các ví dụ dương được gán nhãn.

## Nhãn không đầy đủ {#incomplete-labels}
Khi phần lớn ví dụ chưa có nhãn, có hai chiến lược. Dùng trực tiếp các ví dụ chưa gán nhãn, thông qua pretraining self-supervised, consistency regularization hoặc pseudo-labelling ([[Self-Supervised Learning]], [[Semi-Supervised Learning]]). Hoặc tiêu ngân sách gán nhãn khôn ngoan hơn: **active learning** (học chủ động) để mô hình tự chọn ví dụ nào gửi cho người gán nhãn tiếp theo, thường là những ví dụ nó kém chắc chắn nhất, chẳng hạn những ví dụ mà xác suất lớp dự đoán có entropy cao nhất, để mỗi nhãn mới dịch chuyển ranh giới quyết định nhiều nhất có thể. Active learning có những cạm bẫy riêng (ví dụ không chắc chắn thường là ngoại lai hoặc mơ hồ, và một batch gồm toàn những ví dụ như vậy thì trùng lặp thông tin), được trình bày trong [[Active Learning]].

## Nhãn thô {#inexact-labels}
Bài toán nhãn thô điển hình là **định vị từ tag** (localization from tags): ta có nhãn ở mức ảnh ("ảnh này có một chiếc xe đạp") và muốn có khung bao (box) hoặc mặt nạ theo pixel. Cùng một khuôn mẫu xuất hiện ở video (nhãn ở mức đoạn clip, cần dự đoán ở mức khung hình), âm thanh (một bản ghi được gắn tag "chó sủa", cần mốc thời gian của tiếng sủa) và văn bản (nhãn ở mức tài liệu, cần tìm câu gây ra nhãn đó). Coi ví dụ thô là một **túi** (bag) gồm nhiều phần với một nhãn chung chính là khung lý thuyết [[Multiple Instance Learning]], bài đó trình bày chi tiết các phép pooling và giả định "có ít nhất một thể hiện (instance) dương".

### Class activation map {#class-activation-maps}
Với ảnh, có một mẹo đơn giản biến một bộ phân loại bình thường thành một bộ định vị. Lấy một [[Convolutional Neural Networks|CNN]] có lớp tích chập cuối cùng tạo ra $$K$$ bản đồ đặc trưng (feature map) $$A_k(u)$$, trong đó $$u$$ chạy trên các vị trí không gian $$U$$, tiếp theo là global average pooling và một lớp tuyến tính. Điểm số của lớp $$c$$ là

$$
s_c = \sum_{k=1}^{K} w_{ck} \cdot \frac{1}{\lvert U \rvert} \sum_{u \in U} A_k(u) .
$$

Cả hai tổng đều hữu hạn, nên ta đổi thứ tự của chúng:

$$
s_c = \frac{1}{\lvert U \rvert} \sum_{u \in U} \underbrace{\sum_{k=1}^{K} w_{ck} A_k(u)}_{M_c(u)} .
$$

Điểm số của lớp là trung bình theo không gian của một bản đồ $$M_c(u)$$, gọi là **class activation map** (CAM, bản đồ kích hoạt lớp, Zhou và cộng sự 2016). Mỗi vị trí đóng góp $$M_c(u) / \lvert U \rvert$$ vào điểm số, nên những vị trí có $$M_c$$ lớn chính là nơi chứa bằng chứng cho lớp $$c$$. Phóng to $$M_c$$ lên bằng kích thước ảnh, đặt ngưỡng, và bạn có một mặt nạ hoặc khung bao thô, học được chỉ từ tag của ảnh. Theo ngôn ngữ MIL, bức ảnh là một túi gồm các vị trí và global average pooling chính là mean pooling.

CAM có một độ chệch nổi tiếng: bộ phân loại chỉ cần phần **dễ phân biệt nhất** của vật thể (mặt con chó, bánh xe đạp), nên bản đồ phủ phần đó và bỏ sót phần còn lại. Vì vậy các phương pháp phân đoạn weakly supervised cải tiến CAM theo nhiều cách: xóa vùng nổi bật nhất rồi huấn luyện lại để mạng buộc phải tìm thêm bằng chứng, kết hợp các bản đồ ở nhiều tỷ lệ, lan các điểm hạt giống (seed) ra tới biên vật thể dựa trên độ tương đồng giữa các pixel, rồi huấn luyện một mạng phân đoạn bình thường trên các mặt nạ giả thu được. Những kiểu chú thích rẻ nằm giữa tag và mặt nạ, như một cú nhấp chuột cho mỗi vật thể, một khung bao hoặc một nét vẽ nguệch ngoạc (scribble), lấp được phần lớn khoảng cách còn lại với chi phí chỉ bằng một phần nhỏ so với mặt nạ đầy đủ.

## Gán nhãn bằng chương trình {#programmatic-labelling}
Thay vì gán nhãn từng ví dụ một, hãy viết ra các quy tắc mà một chuyên gia sẽ dùng và để chúng gán nhãn cho tất cả. Mỗi quy tắc là một **hàm gán nhãn** (labelling function, LF): một chương trình nhỏ xem xét một ví dụ rồi bỏ phiếu cho một lớp, hoặc **bỏ qua** (abstain) khi nó không áp dụng được. Ví dụ, để phát hiện bình luận spam dưới các video:

- LF₁: bình luận chứa "check out my channel" ("ghé kênh của tôi nhé") hoặc một đường link → spam;
- LF₂: bình luận ngắn hơn năm từ → không phải spam;
- LF₃: một mô hình phân tích cảm xúc có sẵn cho rằng bình luận mang sắc thái tích cực → không phải spam.

Các LF phổ biến khác là biểu thức chính quy, tra cứu trong một cơ sở tri thức, các quy tắc kinh nghiệm dựa trên metadata (tác giả, thời gian, nguồn), và dự đoán của các mô hình có sẵn hoặc của một LLM được prompt với bài toán. Mỗi LF viết rất rẻ, chỉ phủ được một số ví dụ, và đôi khi sai; các LF chồng lấn và mâu thuẫn nhau. Áp dụng $$m$$ LF lên $$n$$ ví dụ chưa gán nhãn cho ta một **ma trận nhãn** $$\Lambda \in \{-1, 0, +1\}^{n \times m}$$ (với bài toán nhị phân, 0 nghĩa là bỏ qua). Câu hỏi là làm sao biến $$\Lambda$$ thành nhãn huấn luyện. Đây là **data programming** (lập trình dữ liệu, Ratner và cộng sự 2016), được hiện thực trong hệ thống Snorkel.

<figure class="nb-fig">
<svg viewBox="0 0 640 230" width="640" role="img" aria-label="Gán nhãn bằng chương trình: các hàm gán nhãn bỏ phiếu trên các ví dụ chưa gán nhãn, một mô hình nhãn gộp các phiếu thành nhãn xác suất, và một mô hình cuối được huấn luyện trên đó">
<rect class="fm" x="10" y="80" width="80" height="60"/><text class="t tc" x="50" y="105">dữ liệu</text><text class="t tc" x="50" y="122">chưa nhãn</text>
<line class="ax" x1="90" y1="110" x2="118" y2="55"/>
<rect class="c1" x="120" y="40" width="112" height="30"/><text class="ts tc" x="176" y="59">LF₁: từ khóa</text>
<line class="ax" x1="232" y1="55" x2="246" y2="55"/>
<line class="ax" x1="90" y1="110" x2="118" y2="110"/>
<rect class="c1" x="120" y="95" width="112" height="30"/><text class="ts tc" x="176" y="114">LF₂: heuristic</text>
<line class="ax" x1="232" y1="110" x2="246" y2="110"/>
<line class="ax" x1="90" y1="110" x2="118" y2="165"/>
<rect class="c1" x="120" y="150" width="112" height="30"/><text class="ts tc" x="176" y="169">LF₃: mô hình khác</text>
<line class="ax" x1="232" y1="165" x2="246" y2="165"/>
<line class="ax" x1="246" y1="55" x2="246" y2="165"/><line class="ax" x1="246" y1="110" x2="264" y2="110"/><polygon class="f1" points="268,110 260,106 260,114"/>
<text class="ts tc" x="323.0" y="30">ma trận nhãn Λ</text>
<text class="ts tc" x="289.0" y="48">LF₁</text>
<text class="ts tc" x="323.0" y="48">LF₂</text>
<text class="ts tc" x="357.0" y="48">LF₃</text>
<rect class="f1" fill-opacity="0.35" x="272" y="54" width="34" height="28"/><text class="ts tc" x="289.0" y="72">+1</text>
<rect class="fm" fill-opacity="0.35" x="306" y="54" width="34" height="28"/><text class="ts tc" x="323.0" y="72">0</text>
<rect class="f1" fill-opacity="0.35" x="340" y="54" width="34" height="28"/><text class="ts tc" x="357.0" y="72">+1</text>
<rect class="f2" fill-opacity="0.35" x="272" y="82" width="34" height="28"/><text class="ts tc" x="289.0" y="100">−1</text>
<rect class="f2" fill-opacity="0.35" x="306" y="82" width="34" height="28"/><text class="ts tc" x="323.0" y="100">−1</text>
<rect class="fm" fill-opacity="0.35" x="340" y="82" width="34" height="28"/><text class="ts tc" x="357.0" y="100">0</text>
<rect class="f1" fill-opacity="0.35" x="272" y="110" width="34" height="28"/><text class="ts tc" x="289.0" y="128">+1</text>
<rect class="f2" fill-opacity="0.35" x="306" y="110" width="34" height="28"/><text class="ts tc" x="323.0" y="128">−1</text>
<rect class="f2" fill-opacity="0.35" x="340" y="110" width="34" height="28"/><text class="ts tc" x="357.0" y="128">−1</text>
<rect class="fm" fill-opacity="0.35" x="272" y="138" width="34" height="28"/><text class="ts tc" x="289.0" y="156">0</text>
<rect class="f1" fill-opacity="0.35" x="306" y="138" width="34" height="28"/><text class="ts tc" x="323.0" y="156">+1</text>
<rect class="f1" fill-opacity="0.35" x="340" y="138" width="34" height="28"/><text class="ts tc" x="357.0" y="156">+1</text>
<text class="ts tc" x="323.0" y="182">mỗi ví dụ một hàng</text>
<line class="ax" x1="376" y1="110" x2="396" y2="110"/><polygon class="f1" points="400,110 392,106 392,114"/>
<rect class="c3 thick" x="402" y="82" width="104" height="56"/><text class="t tc" x="454" y="104">mô hình nhãn</text><text class="ts tc" x="454" y="122">độ chính xác các LF</text>
<line class="ax" x1="506" y1="110" x2="520" y2="110"/><polygon class="f1" points="524,110 516,106 516,114"/>
<rect class="c2 thick" x="526" y="82" width="108" height="56"/><text class="t tc" x="580" y="104">mô hình cuối</text><text class="ts tc" x="580" y="122">học từ nhãn mềm</text>
<text class="ts" x="402" y="166">phiếu: +1, −1, hoặc 0 = bỏ qua.</text><text class="ts" x="402" y="182">Không dùng nhãn thật nào.</text><text class="ts" x="402" y="198">Mô hình cuối thấy đầu vào thô,</text><text class="ts" x="402" y="214">nên khái quát hóa xa hơn các LF.</text>
</svg>
<figcaption>Hình 1. Pipeline gán nhãn bằng chương trình. Các hàm gán nhãn bỏ phiếu cho từng ví dụ chưa gán nhãn (hoặc bỏ qua), tạo thành ma trận nhãn Λ. Một mô hình nhãn (label model) ước lượng độ chính xác của từng LF dựa trên những chỗ chúng đồng ý và bất đồng với nhau, không cần nhãn thật, rồi trả về một nhãn xác suất cho mỗi ví dụ. Sau đó một mô hình cuối (end model) dạng phân biệt được huấn luyện trên những nhãn mềm đó.</figcaption>
</figure>

### Mô hình nhãn {#the-label-model}
Cách gộp đơn giản nhất là **bỏ phiếu theo đa số** (majority vote) trên các LF không bỏ qua. Cách này coi mọi LF đáng tin như nhau, điều hiếm khi đúng. Snorkel thay vào đó khớp một mô hình sinh (generative model) mô tả cách các phiếu được tạo ra. Phiên bản đơn giản nhất giả định:

- có một xác suất tiên nghiệm của lớp $$\pi = P(y = +1)$$, với $$y \in \{-1, +1\}$$;
- mỗi LF $$j$$ bỏ phiếu với một xác suất không phụ thuộc vào $$y$$, và khi bỏ phiếu thì nó đúng với xác suất $$a_j$$, gọi là **độ chính xác** (accuracy) của nó;
- khi đã biết nhãn thật, các LF bỏ phiếu độc lập với nhau (độc lập có điều kiện; Snorkel cũng có thể mô hình hóa những tương quan đã biết giữa các LF).

Khi đó [[Bayes' Theorem]] cho ta phân phối hậu nghiệm của nhãn thật. Mỗi phiếu không bỏ qua nhân likelihood với $$a_j$$ nếu nó bằng $$y$$ và với $$1 - a_j$$ nếu ngược lại; các lần bỏ qua triệt tiêu nhau vì xác suất của chúng như nhau ở cả hai lớp:

$$
P(y \mid \lambda) \propto P(y) \prod_{j:\, \lambda_j \ne 0} a_j^{\mathbb{1}[\lambda_j = y]} (1 - a_j)^{\mathbb{1}[\lambda_j \ne y]} .
$$

Lấy tỷ số giữa hai lớp. Với một phiếu $$\lambda_j = +1$$, thừa số là $$a_j / (1 - a_j)$$; với $$\lambda_j = -1$$ thì là nghịch đảo của nó. Cả hai trường hợp đều viết được thành $$\big(a_j / (1 - a_j)\big)^{\lambda_j}$$, nên

$$
\log \frac{P(y = +1 \mid \lambda)}{P(y = -1 \mid \lambda)} = \log \frac{\pi}{1 - \pi} + \sum_{j:\, \lambda_j \ne 0} \lambda_j \log \frac{a_j}{1 - a_j} .
$$

Đây là một **phiếu bầu có trọng số** (weighted vote): phiếu của mỗi LF được tính với trọng số $$w_j = \log\big(a_j / (1 - a_j)\big)$$, tức log-odds của việc nó đúng, và phân phối hậu nghiệm là [[Logistic Regression|sigmoid]] của tổng. Một LF có độ chính xác 50% nhận trọng số 0; một LF 95% nhận trọng số $$\log 19 = 2.94$$; một LF 99% nhận $$\log 99 = 4.60$$. Bỏ phiếu theo đa số là trường hợp đặc biệt khi mọi độ chính xác bằng nhau và hai lớp cân bằng.

### Bỏ phiếu đa số và bỏ phiếu có trọng số trên một bình luận {#majority-vote-and-weighted-vote-on-one-comment}
Lấy ba LF phát hiện spam với độ chính xác $$a_1 = 0.95$$, $$a_2 = 0.6$$, $$a_3 = 0.6$$, và hai lớp cân bằng ($$\pi = 0.5$$, nên số hạng tiên nghiệm bằng 0). Bình luận "check out my channel" kích hoạt cả ba: LF₁ bầu spam ($$+1$$, nó nhắc tới một kênh), LF₂ bầu không phải spam ($$-1$$, nó có bốn từ), LF₃ bầu không phải spam ($$-1$$, giọng điệu tích cực).

**Bỏ phiếu đa số:** hai chọi một, không phải spam.

**Bỏ phiếu có trọng số:** các trọng số là $$w_1 = \log(0.95/0.05) = \log 19 = 2.944$$ và $$w_2 = w_3 = \log(0.6/0.4) = \log 1.5 = 0.405$$. Log-odds của spam là

$$
2.944 \cdot (+1) + 0.405 \cdot (-1) + 0.405 \cdot (-1) = 2.134 ,
$$

$$
P(\text{spam} \mid \lambda) = \frac{1}{1 + e^{-2.134}} = 0.894 .
$$

Tính trực tiếp từ các likelihood cũng ra đúng con số đó: $$\frac{0.95 \cdot 0.4 \cdot 0.4}{0.95 \cdot 0.4 \cdot 0.4 + 0.05 \cdot 0.6 \cdot 0.6} = \frac{0.152}{0.152 + 0.018} = 0.894$$. Một LF đáng tin nặng ký hơn hai LF yếu, và nhãn thu được là một xác suất chứ không phải một phiếu cứng (chỉ được hiệu chuẩn nếu các độ chính xác ước lượng và giả định độc lập đều đúng; các LF tương quan với nhau sẽ làm nó quá tự tin); nếu cả ba cùng bầu spam, xác suất sẽ là 0.977.

### Học độ chính xác mà không cần nhãn {#learning-the-accuracies-without-labels}
Ở trên ta được cho sẵn độ chính xác, nhưng trong thực tế không ai biết chúng, vì không có nhãn thật. Ta vẫn ước lượng được chúng từ tần suất các LF **đồng ý với nhau**.

**Sự đồng ý cho biết điều gì.** Lấy ba LF phát hiện spam, với độ chính xác thật là 0.95, 0.6 và 0.6, và chỉ xét các ví dụ mà cả ba đều bỏ phiếu. Hai LF đồng ý khi cả hai cùng đúng hoặc cùng sai:

- LF₁ và LF₂ đồng ý với xác suất $$0.95 \cdot 0.6 + 0.05 \cdot 0.4 = 0.59$$.
- LF₁ và LF₃ cũng đồng ý thường xuyên như vậy, 0.59.
- LF₂ và LF₃ đồng ý với xác suất $$0.6 \cdot 0.6 + 0.4 \cdot 0.4 = 0.52$$.

LF₁ đồng ý với hai LF kia nhiều hơn là hai LF đó đồng ý với nhau. Đó là dấu hiệu cho thấy LF₁ chính xác nhất, và ta thấy được điều này mà không cần một nhãn thật nào.

**Từ mức đồng ý đến độ chính xác.** Phiếu có giá trị $$+1$$ hoặc $$-1$$, nên tích $$\lambda_i \lambda_j$$ là $$+1$$ khi hai LF đồng ý và $$-1$$ khi chúng bất đồng. Trung bình của tích này bằng tỷ lệ đồng ý trừ tỷ lệ bất đồng: $$0.59 - 0.41 = 0.18$$ với LF₁ và LF₂, cũng như vậy với LF₁ và LF₃, và $$0.52 - 0.48 = 0.04$$ với LF₂ và LF₃.

Để nối các trung bình này với độ chính xác, viết mỗi phiếu thành $$\lambda_j = y\, s_j$$, trong đó $$s_j = +1$$ nếu LF đúng (xác suất $$a_j$$) và $$-1$$ nếu sai. Trung bình của $$s_j$$ là $$\mu_j = 2a_j - 1$$. Vì $$y^2 = 1$$ và các LF mắc lỗi độc lập với nhau,

$$
\mathbb{E}[\lambda_i \lambda_j] = \mathbb{E}[y^2 s_i s_j] = \mathbb{E}[s_i]\, \mathbb{E}[s_j] = \mu_i \mu_j .
$$

Vế trái đếm được từ các phiếu. Ba LF cho ba trung bình như vậy và ba ẩn số $$\mu_1, \mu_2, \mu_3$$, nên ta giải được từng ẩn:

$$
\mu_1 = \sqrt{\frac{\mathbb{E}[\lambda_1 \lambda_2]\; \mathbb{E}[\lambda_1 \lambda_3]}{\mathbb{E}[\lambda_2 \lambda_3]}} .
$$

Lấy nghiệm dương nghĩa là giả định các LF tốt hơn đoán ngẫu nhiên. Với các LF phát hiện spam, $$\mu_1 = \sqrt{0.18 \cdot 0.18 / 0.04} = \sqrt{0.81} = 0.9$$, nên $$a_1 = (1 + 0.9)/2 = 0.95$$, đúng bằng độ chính xác thật.

**Trong Snorkel.** Snorkel khớp mô hình sinh bằng cách chọn các độ chính xác làm cho các phiếu quan sát được $$\Lambda$$ có khả năng xảy ra cao nhất, hoặc bằng một phương pháp hoàn thiện ma trận (matrix completion) dựa trên cùng các trung bình đó. Những ước lượng dạng đóng từ ba LF như ở trên là một cách thay thế nhanh.

**Khi nào nó thất bại.** Các ước lượng này cần đủ nhiều LF, đủ nhiều chỗ chồng lấn, và các LF không phải đều là bản sao của cùng một quy tắc kinh nghiệm. Hai LF tương quan với nhau trông giống như hai lần xác nhận độc lập và bị tính hai lần, đó là lý do việc mô hình hóa sự phụ thuộc giữa các LF lại quan trọng.

Có đáng khớp mô hình nhãn hay không phụ thuộc vào số LF bỏ phiếu cho mỗi ví dụ (Hình 2). Khi có rất ít LF, phần lớn ví dụ chỉ nhận một phiếu hoặc không phiếu nào, nên chẳng có gì để cân đo; khi có rất nhiều LF, đa số gần như lúc nào cũng đúng. Lợi ích từ trọng số học được là lớn nhất ở khoảng giữa.

<figure class="nb-fig">
<img src="/assets/img/notebook/weak-supervision-label-density.svg" alt="Biểu đồ đường của lợi thế mô hình hóa, từ 0 đến 0.2, theo số hàm gán nhãn trên trục log từ 1 đến 1000. Hai đường thẳng đứng chia trục thành vùng mật độ thấp (chọn MV) dưới khoảng 6 LF, vùng mật độ trung bình (chọn GM) từ khoảng 6 đến 150, và vùng mật độ cao (chọn MV) phía trên. Lợi thế của mô hình sinh học được (đỏ) tăng từ 0 lên đỉnh khoảng 0.08 quanh 25 đến 40 LF và giảm về 0 vào khoảng 250. Mô hình tối ưu (xanh lá) và cận trên của bộ tối ưu (cam) có cùng dạng bướu, nằm cao hơn; một cận cho vùng mật độ thấp (xanh dương) tăng dốc ở phía trái." width="520" loading="lazy">
<figcaption>Hình 2. Mức cải thiện độ chính xác của nhãn khi dùng một mô hình nhãn học được thay cho bỏ phiếu đa số ("lợi thế mô hình hóa"), theo số hàm gán nhãn, trên dữ liệu tổng hợp trong đó các LF có độ chính xác trung bình 75% và mỗi LF bỏ phiếu cho 10% số ví dụ. Mô hình học được (đỏ) chỉ có ích ở vùng giữa; với ít LF (trái) hoặc nhiều LF (phải), bỏ phiếu đa số tốt ngang bằng. Các đường còn lại là mức tăng của bộ trọng số tối ưu (xanh lá) và các cận mà Snorkel dùng để quyết định có khớp mô hình hay không.
<span class="nb-credit">Nguồn: Ratner et al. (2017), <a href="https://arxiv.org/abs/1711.10160">Snorkel: Rapid Training Data Creation with Weak Supervision</a>, Fig. 4.</span></figcaption>
</figure>

### Vì sao phải huấn luyện mô hình cuối trên nhãn mềm {#why-train-an-end-model-on-the-soft-labels}
Khi mỗi ví dụ đã có một nhãn xác suất $$\tilde p_i = P(y \mid \Lambda_i)$$, hãy huấn luyện một mạng bình thường trên đầu vào thô với cross-entropy kỳ vọng, một **loss có tính đến nhiễu** (noise-aware loss):

$$
\mathcal{L} = -\frac{1}{n} \sum_{i=1}^{n} \sum_{c} \tilde p_{i,c} \log p_\theta(c \mid x_i) ,
$$

đây chính là [[Cross-Entropy and KL Divergence|cross-entropy]] với mục tiêu mềm, nên các ví dụ kém chắc chắn kéo mô hình ít hơn. Các ví dụ mà mọi LF đều bỏ qua bị loại. Vì sao không dùng luôn mô hình nhãn làm bộ phân loại? Vì nó chỉ thấy các phiếu của LF. Mô hình cuối thấy toàn bộ đầu vào, nên nó khái quát hóa được cho cả những ví dụ không LF nào phủ tới, và học được những đặc trưng tương quan với nhãn mà không LF nào mã hóa. Trong thực tế, mô hình cuối thường vượt cả mô hình nhãn đã dùng để huấn luyện nó. Khi đó quy trình làm việc trở thành công việc kỹ thuật phần mềm: viết LF, xem độ phủ, độ chồng lấn và mâu thuẫn của chúng trên dữ liệu chưa gán nhãn, đo trên một tập dev nhỏ được gán nhãn tay, thêm hoặc sửa LF, rồi huấn luyện lại.

### Distant supervision {#distant-supervision}
**Distant supervision** (giám sát từ xa) gán nhãn cho dữ liệu bằng cách đối chiếu nó với một nguồn tài nguyên có sẵn. Trường hợp kinh điển là trích xuất quan hệ (Mintz và cộng sự 2009): một cơ sở tri thức ghi rằng (Paris, thủ đô của, Pháp). Mọi câu nhắc tới cả Paris lẫn Pháp đều được gán nhãn là biểu đạt quan hệ "thủ đô của". Nhiều câu không hề như vậy ("cô ấy bay từ Paris đến Lyon, Pháp"), nên các nhãn bị nhiễu, và cách sửa lại một lần nữa là multiple instance learning: coi tất cả các câu nhắc tới cặp thực thể đó là một túi và chỉ giả định rằng **ít nhất một** câu biểu đạt quan hệ đó. Cùng ý tưởng này được dùng để gán nhãn ảnh từ hashtag hoặc alt text, và gán nhãn âm thanh từ tiêu đề của video chứa nó. Ở quy mô web, những tín hiệu yếu này đủ để pretrain các mô hình mạnh: Mahajan và cộng sự (2018) pretrain trên hàng tỷ ảnh công khai với hashtag làm nhãn, còn [[CLIP]] coi alt text của 400 triệu ảnh trên web là tín hiệu giám sát yếu cho một contrastive loss giữa ảnh và văn bản.

## Nhãn sai {#inaccurate-labels}
[[Data Quality]] trình bày nhiễu nhãn đến từ đâu, các loại nhiễu (đối xứng, phụ thuộc lớp, phụ thuộc từng mẫu), nhiễu đối xứng tác động thế nào đến các xác suất học được và đến các phép đo trên tập test, cùng các bước thực tế đầu tiên (tìm các nhãn đáng ngờ bằng dự đoán out-of-fold, gán nhãn lại). Phần này trình bày các phương pháp huấn luyện xuyên qua nhiễu thay vì làm sạch nó trước.

### Ma trận chuyển nhiễu {#the-noise-transition-matrix}
Giả sử nhãn của lớp 0 sai 20% số lần và nhãn của lớp 1 sai 30% số lần. Một mô hình được huấn luyện trên các nhãn này có còn chọn đúng lớp không?

**Đếm các nhãn.** Lấy 1,000 đầu vào trông giống hệt nhau, trong đó 450 đầu vào thật sự thuộc lớp 0 và 550 thật sự thuộc lớp 1. Dự đoán tốt nhất cho chúng là lớp 1. Giờ thêm nhiễu vào:

- Trong 450 đầu vào lớp 0, 80% giữ nguyên nhãn: 360 được gán nhãn 0, và 90 được gán nhãn 1.
- Trong 550 đầu vào lớp 1, 30% bị đổi nhãn: 165 được gán nhãn 0, và 385 được gán nhãn 1.

Tổng cộng 525 đầu vào mang nhãn 0 và 475 mang nhãn 1. Một mô hình học từ các nhãn này sẽ dự đoán lớp 0. Nhiễu đã làm dịch chuyển ranh giới quyết định.

**Viết thành ma trận.** Giả sử nhiễu phụ thuộc vào lớp thật nhưng không phụ thuộc vào đầu vào. Một nhãn thuộc lớp $$i$$ bị đổi thành lớp $$j$$ với xác suất

$$
T_{ij} = P(\tilde y = j \mid y = i) , \qquad T = \begin{pmatrix} 0.8 & 0.2 \\ 0.3 & 0.7 \end{pmatrix} \text{ in the example.}
$$

Mỗi hàng ứng với một lớp thật và có tổng bằng 1. Với $$C$$ lớp, $$T$$ là một ma trận $$C \times C$$. Viết $$p(x)$$ cho cột các xác suất của lớp thật $$P(y = i \mid x)$$, và $$\tilde p(x)$$ cho xác suất của các nhãn nhiễu. Phép đếm ở trên cộng lại, với mỗi nhãn $$j$$, phần đến từ từng lớp thật:

$$
P(\tilde y = j \mid x) = \sum_{i} P(\tilde y = j \mid y = i)\, P(y = i \mid x)
$$

$$
= \sum_{i} T_{ij}\, p_i(x) , \qquad \text{so} \qquad \tilde p(x) = T^\top p(x) .
$$

Với $$p = (0.45, 0.55)$$, ta được đúng các con số của phép đếm:

$$
\tilde p = T^\top p = (0.8 \cdot 0.45 + 0.3 \cdot 0.55,\; 0.2 \cdot 0.45 + 0.7 \cdot 0.55) = (0.525, 0.475) .
$$

Vậy một mô hình được huấn luyện bằng cross-entropy trên nhãn nhiễu sẽ học $$\tilde p(x)$$ chứ không phải $$p(x)$$. Nhiễu khác nhau giữa các lớp có thể làm dịch chuyển ranh giới quyết định, như ở đây. Nhiễu đối xứng, giống nhau với mọi lớp, thì không ([[Data Quality]] giải thích vì sao).

### Forward correction {#forward-correction}
Nếu biết $$T$$, hãy đưa nó vào mô hình: đó là forward correction (hiệu chỉnh xuôi, Patrini và cộng sự 2017). Gọi đầu ra của mạng là $$\hat p_\theta(x) = \mathrm{softmax}(f_\theta(x))$$, được hiểu là xác suất hậu nghiệm **sạch**, và huấn luyện trên nhãn nhiễu với

$$
\ell_{\rightarrow}(x, \tilde y) = -\log \big(T^\top \hat p_\theta(x)\big)_{\tilde y} .
$$

Dự đoán nhãn nhiễu của mô hình là $$T^\top \hat p_\theta(x)$$. Cross-entropy, tính theo kỳ vọng trên $$\tilde y$$, đạt cực tiểu khi phân phối dự đoán bằng phân phối thật ([[Cross-Entropy and KL Divergence|bất đẳng thức Gibbs]]):

$$
T^\top \hat p_\theta(x) = \tilde p(x) = T^\top p(x) .
$$

Nếu $$T$$ khả nghịch, nhân cả hai vế với $$(T^\top)^{-1}$$:

$$
\hat p_\theta(x) = p(x) .
$$

Vậy đầu ra softmax khôi phục được xác suất hậu nghiệm sạch, dù mô hình chỉ thấy nhãn nhiễu. Trong ví dụ trên, mô hình sẽ trả về $$(0.45, 0.55)$$ và dự đoán lớp 1. Lúc test, dùng trực tiếp $$\hat p_\theta$$, không cần $$T$$.

Cách thay thế là **backward correction** (hiệu chỉnh ngược): nó đánh lại trọng số cho vector loss: với $$\boldsymbol{\ell}(x)$$ là vector loss ứng với từng nhãn có thể có, dùng $$(T^{-1} \boldsymbol{\ell}(x))_{\tilde y}$$. Cách này không chệch, vì kỳ vọng của nó theo nhãn nhiễu khi biết lớp thật $$y$$ là $$\sum_j T_{yj} (T^{-1} \boldsymbol{\ell})_j = (T T^{-1} \boldsymbol{\ell})_y = \ell_y$$, nhưng $$T^{-1}$$ có các phần tử âm, nên từng loss riêng lẻ có thể âm và phương sai cao; forward correction thường huấn luyện tốt hơn.

**Ước lượng $$T$$.** Nếu có một tập con nhỏ sạch, đếm xem các nhãn thật trong đó biến thành nhãn nhiễu như thế nào. Nếu không có, dùng **điểm neo** (anchor point): một đầu vào $$x$$ chắc chắn thuộc lớp $$i$$ có $$p(x) = e_i$$, nên $$\tilde p(x) = T^\top e_i$$ chính là hàng $$i$$ của $$T$$. Huấn luyện một mô hình trên nhãn nhiễu, với mỗi lớp lấy ví dụ có xác suất dự đoán cao nhất cho lớp đó làm điểm neo, rồi đọc ra hàng tương ứng. Điểm yếu của toàn bộ cách tiếp cận này là giả định nhiễu không phụ thuộc vào $$x$$; nhiễu thật lại tập trung ở những đầu vào khó và mơ hồ.

### Loss bền vững với nhiễu {#robust-losses}
Một hướng khác không cần ma trận $$T$$. Nó thay đổi hàm loss để nhãn sai gây ít thiệt hại hơn.

**Vì sao cross-entropy nhạy cảm.** Giả sử một bức ảnh mèo bị gán nhầm nhãn "chó", và một mô hình tốt chỉ cho "chó" xác suất 0.01. Cross-entropy phạt $$-\log 0.01 = 4.61$$, so với $$0.69$$ cho một nhãn có xác suất 0.5. Mô hình càng chắc chắn rằng nhãn đó sai thì loss càng lớn, và không có giới hạn trên. Vì vậy chỉ vài nhãn sai là đủ để áp đảo gradient.

**Một loss bị chặn.** Sai số tuyệt đối trung bình (MAE) cộng các chênh lệch giữa nhãn one-hot và đầu ra softmax, $$\lVert e_k - \hat p \rVert_1 = 2(1 - \hat p_k)$$. Nó không bao giờ vượt quá 2. Nó còn có một tính chất hữu ích. Với ba lớp và $$\hat p = (0.7, 0.2, 0.1)$$, loss ứng với ba nhãn có thể có là 0.6, 1.6 và 1.8, tổng bằng 4. Mọi $$\hat p$$ khác cũng cho đúng tổng này. Một loss có tổng trên mọi nhãn là hằng số, $$\sum_{k=1}^{C} \ell(f(x), k) = A$$, được gọi là **đối xứng**. Với MAE, $$A = 2(C - 1)$$. Cross-entropy thì không đối xứng.

**Vì sao loss đối xứng không bị nhiễu đối xứng ảnh hưởng.** Cho nhãn được giữ nguyên với xác suất $$1 - \eta$$ và bị đổi sang mỗi lớp trong $$C - 1$$ lớp còn lại với xác suất $$\eta / (C - 1)$$. Loss kỳ vọng với lớp thật $$y$$ là

$$
\mathbb{E}_{\tilde y}\, \ell(f, \tilde y) = (1 - \eta)\, \ell(f, y) + \frac{\eta}{C - 1} \sum_{k \ne y} \ell(f, k) .
$$

Loss của mọi nhãn có tổng bằng $$A$$, nên loss của các nhãn sai có tổng bằng $$A - \ell(f, y)$$:

$$
= (1 - \eta)\, \ell(f, y) + \frac{\eta}{C - 1} \big(A - \ell(f, y)\big)
$$

$$
= \Big(1 - \frac{\eta C}{C - 1}\Big)\, \ell(f, y) + \frac{\eta A}{C - 1} .
$$

Đây là loss sạch nhân với một số, cộng một hằng số. Số nhân này dương miễn là $$\eta < (C - 1)/C$$, nên mô hình tốt nhất trên nhãn sạch cũng là mô hình tốt nhất trên nhãn nhiễu (Ghosh và cộng sự 2017).

**Một cách dung hòa.** MAE gặp vấn đề ngược lại: nó học chậm và underfitting trên các tập dữ liệu khó. **Generalized cross-entropy** (GCE, cross-entropy tổng quát, Zhang và Sabuncu 2018) nằm giữa hai loss này:

$$
\ell_q(\hat p, y) = \frac{1 - \hat p_y^{\,q}}{q}, \qquad 0 < q \le 1 .
$$

Khi $$q \to 0$$, nó tiến tới $$-\log \hat p_y$$ (cross-entropy); với $$q = 1$$, nó là $$1 - \hat p_y$$ (MAE, sai khác một hệ số 2). Gradient của nó là $$-\hat p_y^{\,q-1} \nabla \hat p_y = \hat p_y^{\,q} \cdot \big(-\nabla \log \hat p_y\big)$$, tức gradient của cross-entropy nhân với $$\hat p_y^{\,q}$$. Với $$q = 0.7$$, một nhãn được mô hình cho xác suất 0.9 giữ lại $$0.9^{0.7} = 0.93$$ gradient của nó, còn một nhãn có xác suất 0.01 chỉ giữ lại $$0.01^{0.7} = 0.04$$. Nhờ vậy, những ví dụ nhiều khả năng bị gán nhãn sai có ảnh hưởng nhỏ đi.

### Học sớm, học thuộc và chọn mẫu loss nhỏ {#early-learning-memorization-and-small-loss-selection}
Mạng sâu có thể khớp bất kỳ cách gán nhãn nào, kể cả nhãn ngẫu nhiên (Zhang và cộng sự 2017), nên nếu huấn luyện đủ lâu, chúng cũng sẽ học thuộc cả những nhãn sai. Nhưng chúng không học mọi thứ cùng một lúc. Arpit và cộng sự (2017) chỉ ra rằng mạng trước tiên khớp những khuôn mẫu đơn giản chung cho nhiều ví dụ, rồi mới học thuộc từng ngoại lệ riêng lẻ. Với nhãn nhiễu, điều này tạo ra một đường cong đặc trưng: độ chính xác trên tập test sạch tăng lên trong giai đoạn **học sớm** (early learning), đạt đỉnh, rồi giảm xuống khi mạng bắt đầu khớp các nhãn sai. Có ba hệ quả thực tế:

- **Dừng sớm** (early stopping) dựa trên một tập validation sạch (hoặc sạch hơn) sẽ bắt được đỉnh.
- **Chọn mẫu loss nhỏ** (small-loss selection). Trong giai đoạn học sớm, các ví dụ bị gán nhãn sai có loss cao, vì mô hình dự đoán lớp thật và mâu thuẫn với nhãn. Chỉ huấn luyện trên phần ví dụ có loss nhỏ nhất trong mỗi batch sẽ lọc được phần lớn chúng. **Co-teaching** (Han và cộng sự 2018) huấn luyện hai mạng; mỗi mạng chọn các ví dụ loss nhỏ của mình cho mạng **kia** học, để hai mạng không tự củng cố lỗi chọn của chính mình, và tỷ lệ giữ lại được giảm dần từ 100% xuống $$1 - \hat\eta$$ với tỷ lệ nhiễu ước lượng $$\hat\eta$$.
- **Giữ ví dụ, bỏ nhãn.** DivideMix (Li và cộng sự 2020) khớp một Gaussian Mixture Model hai thành phần lên loss của từng ví dụ để tách ví dụ sạch khỏi ví dụ nhiễu, sau đó coi các ví dụ nhiễu là **chưa gán nhãn** và huấn luyện bằng một phương pháp semi-supervised ([[Semi-Supervised Learning]]): nhãn sai trở thành nhãn không đầy đủ. Early-learning regularization (chính quy hóa học sớm) kéo các dự đoán về phía trung bình trượt của chính chúng từ giai đoạn đầu huấn luyện để chống lại việc học thuộc.

## Positive-unlabelled learning {#positive-unlabelled-learning}
Đôi khi chỉ có một lớp được gán nhãn. Người dùng đánh dấu những trang họ thích nhưng không bao giờ đánh dấu những trang họ không thích; một cơ sở dữ liệu liệt kê các vụ gian lận đã biết nhưng các giao dịch còn lại chưa được xác minh là sạch; một khảo sát sinh thái ghi lại nơi đã thấy một loài, chứ không ghi nơi loài đó vắng mặt. Ta có một tập ví dụ dương có nhãn và một tập lớn chưa gán nhãn chứa cả ví dụ dương lẫn âm (positive-unlabelled, PU). Coi mọi ví dụ chưa gán nhãn là âm sẽ làm bộ phân loại bị chệch: các ví dụ dương ẩn trong đó bị huấn luyện như ví dụ âm, nên mô hình đánh giá thấp lớp dương ở mọi nơi.

### Rủi ro PU không chệch {#the-unbiased-pu-risk}
Để huấn luyện một bộ phân loại, ta cần hai trung bình: loss trên các ví dụ dương khi đích là "dương", và loss trên các ví dụ âm khi đích là "âm". Ta không có ví dụ âm nào được gán nhãn, nên không đo trực tiếp được trung bình thứ hai. Nhưng có thể tính nó bằng phép trừ.

**Bằng con số.** Lấy 1,000 giao dịch chưa xác minh, và giả sử ta biết 10% trong đó, tức 100 giao dịch, là gian lận. Tính loss cho cả 1,000 giao dịch như thể chúng đều là âm, và giả sử loss trung bình là 0.38, tổng là 380. Các vụ gian lận đã biết cho ta thấy một vụ gian lận tốn bao nhiêu loss khi bị coi là âm: giả sử trung bình 2.0. Khi đó 100 vụ gian lận ẩn chiếm khoảng $$100 \cdot 2.0 = 200$$ trong tổng này. Phần còn lại, 180, thuộc về 900 giao dịch âm thật, mỗi giao dịch 0.2. Ta đã đo được loss trên các ví dụ âm mà không cần biết đó là những giao dịch nào.

**Bằng ký hiệu.** Gọi $$\pi = P(y = +1)$$ là tỉ lệ ví dụ dương, giả sử đã biết hoặc đã được ước lượng (0.1 trong ví dụ). Viết $$\mathbb{E}_P$$, $$\mathbb{E}_N$$ và $$\mathbb{E}_U$$ cho trung bình trên các ví dụ dương, các ví dụ âm và dữ liệu chưa gán nhãn. Rủi ro mà ta sẽ cực tiểu nếu có đủ nhãn là

$$
R(f) = \pi\, \mathbb{E}_P\big[\ell(f(x), +1)\big] + (1 - \pi)\, \mathbb{E}_N\big[\ell(f(x), -1)\big] .
$$

Dữ liệu chưa gán nhãn là hỗn hợp của hai lớp, nên với mọi hàm $$g$$:

$$
\mathbb{E}_U[g(x)] = \pi\, \mathbb{E}_P[g(x)] + (1 - \pi)\, \mathbb{E}_N[g(x)]
$$

$$
(1 - \pi)\, \mathbb{E}_N[g(x)] = \mathbb{E}_U[g(x)] - \pi\, \mathbb{E}_P[g(x)] .
$$

Đây chính là phép trừ trong ví dụ: $$0.38 - 0.1 \cdot 2.0 = 0.18 = 0.9 \cdot 0.2$$. Áp dụng với $$g(x) = \ell(f(x), -1)$$ rồi thay vào:

$$
R(f) = \pi\, \mathbb{E}_P\big[\ell(f(x), +1)\big] + \mathbb{E}_U\big[\ell(f(x), -1)\big] - \pi\, \mathbb{E}_P\big[\ell(f(x), -1)\big] .
$$

Giờ mọi số hạng đều ước lượng được: số hạng đầu và cuối từ các ví dụ dương có nhãn, số hạng giữa từ dữ liệu chưa gán nhãn. Đây là **rủi ro PU không chệch** (du Plessis, Niu và Sugiyama).

Nó đòi hỏi các ví dụ dương có nhãn phải là một mẫu ngẫu nhiên của mọi ví dụ dương, gọi là giả định **SCAR** (selected completely at random, được chọn hoàn toàn ngẫu nhiên). Nếu chỉ những ví dụ dương dễ nhất mới được gán nhãn, chúng không cho biết các ví dụ dương ẩn tốn bao nhiêu loss, và phần hiệu chỉnh sẽ sai.

### Bộ ước lượng nnPU {#the-nnpu-estimator}
Với một mô hình linh hoạt, bộ ước lượng không chệch bị overfitting theo một kiểu dễ nhận ra. Tổ hợp $$\mathbb{E}_U[\ell(f, -1)] - \pi\, \mathbb{E}_P[\ell(f, -1)]$$ ước lượng $$(1 - \pi)\, \mathbb{E}_N[\ell(f, -1)]$$, một đại lượng không bao giờ âm. Trên một mẫu hữu hạn, mạng có thể làm nó âm bằng cách gán điểm dương rất cao cho các ví dụ dương trong tập huấn luyện: loss của chúng ứng với nhãn $$-1$$ tăng lên, số hạng bị trừ tăng nhanh hơn số hạng chưa gán nhãn, và rủi ro ước lượng tụt xuống dưới 0 trong khi bộ phân loại thì tệ đi. **nnPU** (Kiryo và cộng sự 2017) chặn nó lại:

$$
\hat R_{\text{nn}}(f) = \pi\, \hat{\mathbb{E}}_P\big[\ell(f, +1)\big] + \max\Big(0,\; \hat{\mathbb{E}}_U\big[\ell(f, -1)\big] - \pi\, \hat{\mathbb{E}}_P\big[\ell(f, -1)\big]\Big) ,
$$

và khi biểu thức trong ngoặc bị âm trên một mini-batch, nó thực hiện một bước gradient đẩy biểu thức đó tăng trở lại thay vì giảm tiếp. Nhờ vậy PU learning hoạt động được với mạng sâu.

Một cách cổ điển đơn giản hơn (Elkan và Noto 2008) là huấn luyện một bộ phân loại $$g(x) \approx P(s = 1 \mid x)$$ để tách ví dụ có nhãn khỏi ví dụ chưa có nhãn, trong đó $$s = 1$$ nghĩa là "có nhãn". Dưới giả định SCAR, một ví dụ dương được gán nhãn với xác suất không đổi $$c = P(s = 1 \mid y = +1)$$ bất kể $$x$$, còn ví dụ âm không bao giờ được gán nhãn, nên $$P(s = 1 \mid x) = c\, P(y = +1 \mid x)$$. Do đó $$P(y = +1 \mid x) = g(x) / c$$, và $$c$$ được ước lượng bằng trung bình của $$g$$ trên các ví dụ dương có nhãn được giữ riêng.

## Nhãn một phần {#partial-labels}
Trong học với **nhãn một phần** (partial label), mỗi ví dụ đi kèm một tập nhãn ứng viên, trong đó đúng một nhãn là đúng. Một bức ảnh trong bài báo có chú thích ghi ba cái tên, và khuôn mặt thuộc về một trong ba người đó; một người gán nhãn phân vân giữa hai giống chó thì đánh dấu cả hai. Loss tự nhiên là cực đại hóa xác suất của cả tập, $$-\log \sum_{c \in S_i} p_\theta(c \mid x_i)$$ với tập ứng viên $$S_i$$: mô hình có thể dồn xác suất vào bất kỳ ứng viên nào, và qua nhiều ví dụ, ứng viên nhất quán sẽ thắng, vì một cái tên sai chỉ tình cờ xuất hiện cùng khuôn mặt này. Các phương pháp lũy tiến sau đó đánh lại trọng số cho các ứng viên theo dự đoán hiện tại của mô hình, một dạng self-training.

## Chọn chiến lược {#choosing-a-strategy}
Với một bài toán mới có nhãn yếu, đây là thứ tự câu hỏi nên đặt ra trong thực tế:

1. **Có mô hình pretrain nào tốt không?** Một backbone mạnh, được huấn luyện self-supervised hoặc trên dữ liệu web, giúp giảm số lượng nhãn cần có và yêu cầu về độ sạch của chúng; hãy bắt đầu bằng một linear probe hoặc fine-tuning trên bất cứ nhãn sạch nào đang có ([[Transfer Learning]]).
2. **Lấy một tập sạch nhỏ trước.** Vài trăm ví dụ được gán nhãn cẩn thận, giữ riêng cho validation và test, là thứ mà mọi phương pháp ở đây đều cần: để ước lượng độ chính xác của LF hoặc ma trận chuyển, để chọn điểm dừng sớm, và để biết liệu có gì hoạt động hay không. Nhãn validation bị nhiễu sẽ che giấu đúng những vấn đề bạn đang chống lại ([[Data Quality]]).
3. **Chọn phương pháp hợp với kiểu nhãn yếu.** Nhiều ví dụ chưa gán nhãn: semi-supervised learning hoặc active learning. Nhãn thô: multiple instance learning, định vị kiểu CAM. Có kiến thức chuyên gia nhưng không có nhãn: hàm gán nhãn và mô hình nhãn. Nhãn có nhiễu: huấn luyện bền vững với nhiễu (chọn mẫu loss nhỏ, GCE, forward correction với $$T$$ ước lượng), và sửa tay những nhãn tệ nhất. Chỉ có ví dụ dương: PU learning với một ước lượng của xác suất tiên nghiệm.
4. **Kiểm tra các giả định.** Tính độc lập có điều kiện của các LF, nhiễu phụ thuộc lớp chứ không phụ thuộc từng mẫu, SCAR cho PU learning, giả định cụm (cluster assumption) cho semi-supervised learning: mỗi phương pháp chính xác khi giả định của nó đúng, và có thể thất bại âm thầm khi không đúng.
5. **Báo cáo chi phí.** Số nhãn gán tay được dùng ở bất kỳ đâu (kể cả để tinh chỉnh) là một phần của kết quả.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Ba hàm gán nhãn độc lập có điều kiện, độ chính xác 0.9, 0.8 và 0.9, lần lượt bỏ phiếu spam, spam và không spam cho một bình luận; hai lớp cân bằng. Theo mô hình nhãn, $$P(\text{spam})$$ bằng bao nhiêu?</summary>

Các trọng số là $$\ln(0.9/0.1) = \ln 9 = 2.197$$ và $$\ln(0.8/0.2) = \ln 4 = 1.386$$, nên log-odds của spam là $$2.197 + 1.386 - 2.197 = 1.386$$ và $$P = 1/(1 + e^{-1.386}) = 1/(1 + 0.25) = 0.8$$. Tính thẳng từ likelihood: $$0.9 \cdot 0.8 \cdot 0.1 = 0.072$$ so với $$0.1 \cdot 0.2 \cdot 0.9 = 0.018$$, và $$0.072/0.090 = 0.8$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với ma trận chuyển nhiễu $$T = \begin{pmatrix} 0.9 & 0.1 \\ 0.4 & 0.6 \end{pmatrix}$$ và hậu nghiệm sạch $$p = (0.4, 0.6)$$, một mô hình huấn luyện trên nhãn nhiễu sẽ dự đoán gì?</summary>

Mô hình học hậu nghiệm nhiễu

$$
\tilde p = T^\top p = (0.9 \cdot 0.4 + 0.4 \cdot 0.6,\; 0.1 \cdot 0.4 + 0.6 \cdot 0.6) = (0.6, 0.4) ,
$$

nên nó dự đoán lớp 0, dù lớp 1 mới là lớp có khả năng hơn. Forward correction huấn luyện qua $$T^\top$$ để đầu ra softmax khôi phục lại $$p$$ (xem [Ma trận chuyển nhiễu](#the-noise-transition-matrix)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Khi mô hình nhãn đã cho mỗi ví dụ một nhãn xác suất, vì sao còn phải huấn luyện một mô hình cuối riêng thay vì dùng luôn mô hình nhãn làm bộ phân loại?</summary>

Mô hình nhãn chỉ thấy phiếu bầu của các hàm gán nhãn, nên nó không nói được gì về những ví dụ mà mọi hàm đều bỏ phiếu trắng. Mô hình cuối thấy toàn bộ đầu vào: nó tổng quát hóa được sang các ví dụ không hàm nào phủ tới và học được những đặc trưng tương quan với nhãn mà không hàm nào mã hóa, vì thế nó thường vượt cả mô hình nhãn đã huấn luyện ra nó (xem [Vì sao phải huấn luyện mô hình cuối trên nhãn mềm](#why-train-an-end-model-on-the-soft-labels)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn có các vụ gian lận đã biết và một tập lớn giao dịch chưa được kiểm tra. Điều gì sai nếu huấn luyện bộ phân loại với các giao dịch chưa kiểm tra làm mẫu âm?</summary>

Một số giao dịch chưa kiểm tra thực ra là gian lận, nên các mẫu dương ẩn bị huấn luyện như mẫu âm, và mô hình đánh giá thấp xác suất gian lận ở mọi nơi. Rủi ro PU không chệch sửa điều này nhờ tỉ lệ lớp $$\pi$$, bằng cách trừ đi phần loss trên dữ liệu chưa gán nhãn đến từ các mẫu dương ẩn; nó giả định các mẫu dương có nhãn là một mẫu ngẫu nhiên của mọi mẫu dương (xem [Rủi ro PU không chệch](#the-unbiased-pu-risk)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với nhãn thu thập từ web có khoảng 30% nhiễu, accuracy trên tập validation sạch đạt đỉnh sau vài epoch rồi giảm dần. Chuyện gì đang xảy ra, và bạn có thể làm gì?</summary>

Mạng học trước những quy luật chung của nhiều ví dụ, rồi sau đó mới học thuộc từng nhãn riêng lẻ, kể cả những nhãn sai. Hãy dừng sớm ở đỉnh validation, hoặc chỉ huấn luyện trên phần có loss nhỏ của mỗi batch (co-teaching), hoặc coi các ví dụ có loss lớn là chưa gán nhãn và dùng một phương pháp semi-supervised (xem [Học sớm, học thuộc và chọn mẫu loss nhỏ](#early-learning-memorization-and-small-loss-selection)).

</details>

## Tìm hiểu thêm {#learn-more}
- [Ratner et al., Snorkel: Rapid Training Data Creation with Weak Supervision](https://arxiv.org/abs/1711.10160): mô hình nhãn, mô hình cuối và các nghiên cứu người dùng về quy trình làm việc với hàm gán nhãn.
- Zhou, "A Brief Introduction to Weakly Supervised Learning" (National Science Review, 2018): cách phân loại không đầy đủ / thô / sai lệch, cùng các phương pháp cổ điển cho từng loại.
- Patrini et al., "Making Deep Neural Networks Robust to Label Noise: a Loss Correction Approach" (CVPR 2017): forward và backward correction, và cách ước lượng ma trận chuyển bằng điểm neo.
- Han et al., "Co-teaching" (NeurIPS 2018) và Zhang and Sabuncu, "Generalized Cross Entropy Loss" (NeurIPS 2018): chọn mẫu loss nhỏ và hàm loss bền vững ở trên.
- Kiryo et al., "Positive-Unlabeled Learning with Non-Negative Risk Estimator" (NeurIPS 2017): rủi ro PU không chệch và cách sửa nnPU.
- Zhou et al., "Learning Deep Features for Discriminative Localization" (CVPR 2016): class activation map (CAM).
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): Quyển 1, chương về học với ít ví dụ có nhãn (bao gồm weak supervision).
