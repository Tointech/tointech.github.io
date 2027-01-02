---
title: Weak Supervision
subtitle: "Giám sát yếu"
updated: 2027-01-02
order: 5
tags: [limited-labels, weak-supervision]
aliases: [Weakly Supervised Learning, Weak Labels, Programmatic Labeling, Snorkel, Noisy Labels, Positive-Unlabeled Learning]
---
> **Vì sao quan trọng?** Ít dự án nào có nhãn đúng và chi tiết cho mọi ví dụ. Thường thì phần lớn nhãn bị thiếu. Hoặc nhãn mô tả ít hơn điều ta muốn dự đoán, như một tag cho cả bức ảnh hay một điểm đánh giá cho cả bài nhận xét. Hoặc một số nhãn sai. Đôi khi hoàn toàn không có nhãn, chỉ có vài quy tắc kinh nghiệm, một cơ sở dữ liệu gồm các sự thật đã biết, hoặc ví dụ của một lớp duy nhất. Weak supervision (giám sát yếu) là tên gọi chung của các phương pháp huấn luyện trên những tín hiệu như vậy. Nhiều tập dữ liệu dùng trong sản phẩm thật được gán nhãn theo cách này, và các cặp ảnh–văn bản từ web đứng sau các mô hình như [[CLIP]] cũng vậy.

**Cần biết trước:** [[Semi-Supervised Learning]] · [[Bayes' Theorem]] · [[Logistic Regression]] · [[Cross-Entropy and KL Divergence]] · [[Convolutional Neural Networks]]<br>**Đọc tiếp:** [[Multiple Instance Learning]] · [[Data Quality]] · [[Calibration and Uncertainty]]
{: .nb-path}

## Ba kiểu nhãn yếu {#three-ways-a-label-can-be-weak}
Zhou (2018) chia weak supervision thành ba loại, dựa trên việc các nhãn hiện có thiếu hụt thế nào so với trường hợp lý tưởng là mỗi ví dụ có một nhãn đúng và chi tiết:

- **Không đầy đủ** (incomplete): chỉ một tập con nhỏ các ví dụ có nhãn. Trong một triệu ảnh sản phẩm, chỉ một nghìn ảnh có ghi danh mục.
- **Thô** (inexact): nhãn thô hơn mức dự đoán ta cần. Một bức ảnh được gắn tag "chó" nhưng ta muốn một mặt nạ (mask) của con chó, đánh dấu mọi pixel thuộc về nó; một video được đánh dấu có một sự kiện chỉ kéo dài năm giây trong đó; một bài nhận xét có số sao nhưng ta muốn biết câu nào mang ý tiêu cực.
- **Sai lệch** (inaccurate): có nhãn nhưng một số nhãn sai. Người gán nhãn thuê qua mạng đoán bừa, nhãn được lấy từ hashtag của ảnh, hoặc một quy tắc tìm mẫu văn bản gán nhãn sai cho một câu.

Tập dữ liệu thật pha trộn cả ba kiểu, và mỗi kiểu có bộ công cụ riêng. Nhãn không đầy đủ chủ yếu thuộc về [[Semi-Supervised Learning]] và active learning; bài này chỉ điểm qua nó, và dành phần lớn thời lượng cho nhãn thô và nhãn sai, cho việc gán nhãn bằng chương trình (các chương trình đơn giản gán nhãn cho rất nhiều ví dụ, và ta chấp nhận một số nhãn sai), và cho trường hợp đặc biệt khi chỉ các ví dụ dương được gán nhãn.

## Nhãn không đầy đủ {#incomplete-labels}
Khi phần lớn ví dụ chưa có nhãn, có hai chiến lược. Cách thứ nhất là huấn luyện cả trên các ví dụ chưa gán nhãn. Ta có thể pretrain trên chúng mà không cần nhãn ([[Self-Supervised Learning]]), hoặc huấn luyện trên chính các dự đoán tự tin của mô hình, hoặc đòi hỏi cùng một dự đoán cho hai phiên bản của một đầu vào ([[Semi-Supervised Learning]]). Cách thứ hai là chọn khéo hơn những ví dụ cần gán nhãn. Trong [[Active Learning]], mô hình tự chọn chúng, thường là những ví dụ nó kém chắc chắn nhất.

## Nhãn thô {#inexact-labels}
Bài toán nhãn thô điển hình là **định vị từ tag** (localization from tags): ta có nhãn ở mức ảnh ("ảnh này có một chiếc xe đạp") và muốn có khung bao (box) hoặc mặt nạ theo pixel. Cùng một khuôn mẫu xuất hiện ở video (nhãn ở mức đoạn clip, cần dự đoán ở mức khung hình), âm thanh (một bản ghi được gắn tag "chó sủa", cần mốc thời gian của tiếng sủa) và văn bản (nhãn ở mức tài liệu, cần tìm câu gây ra nhãn đó). Trong mọi trường hợp này, một ví dụ là một **túi** (bag) gồm nhiều phần (vùng ảnh, khung hình hoặc câu), và chỉ cả túi có nhãn. Thường ta biết ít nhất một phần là dương, nhưng không biết phần nào. Bài tiếp theo, [[Multiple Instance Learning]], nói về bối cảnh này.

### Class activation map {#class-activation-maps}
Với ảnh, một bộ phân loại bình thường cũng có thể cho biết vật thể nằm ở đâu. Lấy một [[Convolutional Neural Networks|CNN]] có lớp tích chập cuối cùng tạo ra $$K$$ bản đồ đặc trưng (feature map). Mỗi bản đồ là một lưới nhỏ, và $$A_k(u)$$ là giá trị của bản đồ $$k$$ tại vị trí $$u$$. Gọi $$U$$ là tập mọi vị trí và $$\lvert U \rvert$$ là số vị trí. Sau lớp tích chập cuối, mạng lấy trung bình mỗi bản đồ trên mọi vị trí (global average pooling) rồi nhân trung bình của bản đồ $$k$$ với một trọng số $$w_{ck}$$, cho biết bản đồ này được tính bao nhiêu cho lớp $$c$$. Tổng thu được là điểm số của lớp $$c$$:

$$
s_c = \sum_{k=1}^{K} w_{ck} \cdot \frac{1}{\lvert U \rvert} \sum_{u \in U} A_k(u) .
$$

Cộng cùng các con số theo thứ tự nào cũng được, nên ta có thể cộng theo các bản đồ tại từng vị trí trước, rồi mới lấy trung bình theo các vị trí:

$$
s_c = \frac{1}{\lvert U \rvert} \sum_{u \in U} \underbrace{\sum_{k=1}^{K} w_{ck} A_k(u)}_{M_c(u)} .
$$

Vậy điểm số của lớp là trung bình của một bản đồ mới $$M_c(u)$$, gọi là **class activation map** (CAM, bản đồ kích hoạt lớp, Zhou và cộng sự 2016).

Lấy một ví dụ nhỏ với hai bản đồ và bốn vị trí: $$A_1 = (0, 0, 0, 4)$$ và $$A_2 = (2, 0, 2, 0)$$, với các trọng số 1 và −0.5 cho lớp "chó". Cả hai bản đồ đều có trung bình 1, nên điểm số là 1 − 0.5 = 0.5. Class activation map là $$A_1 - 0.5 A_2 = (-1, 0, -1, 4)$$, có trung bình 2/4 = 0.5, đúng bằng điểm số đó. Bản đồ còn cho thấy điểm số đến từ vị trí thứ tư, nên con chó có lẽ nằm ở đó.

Để có một mặt nạ, hãy phóng to $$M_c$$ lên bằng kích thước ảnh và giữ lại các pixel có giá trị trên một ngưỡng chọn trước. Mặt nạ này còn thô, nhưng nó được học chỉ từ tag của ảnh.

Các mặt nạ này thường quá nhỏ. Để nhận ra một con chó, có khi chỉ cần khuôn mặt, nên bản đồ đánh dấu mặt và bỏ sót thân. Có vài cách cải thiện mặt nạ:

- xóa vùng đã đánh dấu khỏi ảnh rồi huấn luyện lại, để mạng buộc phải tìm các phần khác của con chó;
- tính bản đồ cho nhiều kích thước ảnh rồi kết hợp chúng;
- cho vùng đã đánh dấu lan sang các pixel kề bên trông giống nó, tới tận mép vật thể.

Các mặt nạ đã cải thiện sau đó dùng làm nhãn cho một mạng phân đoạn (segmentation) bình thường, tức mạng quyết định mỗi pixel cho thấy thứ gì. Nếu có thể gán nhãn tay một ít, thì một cú nhấp chuột cho mỗi vật thể, một khung bao hoặc một nét vẽ phác trên vật thể tốn ít thời gian hơn nhiều so với một mặt nạ đầy đủ, và kết quả tiến gần hơn nhiều tới việc huấn luyện trên mặt nạ đầy đủ.

## Gán nhãn bằng chương trình {#programmatic-labelling}
Thay vì gán nhãn từng ví dụ một, hãy viết ra các quy tắc mà một chuyên gia sẽ dùng và để chúng gán nhãn cho tất cả. Mỗi quy tắc là một **hàm gán nhãn** (labelling function, LF): một chương trình nhỏ xem xét một ví dụ rồi bỏ phiếu cho một lớp, hoặc **bỏ qua** (abstain) khi nó không áp dụng được. Ví dụ, để phát hiện bình luận spam dưới các video:

- LF₁: bình luận chứa "check out my channel" ("ghé kênh của tôi nhé") hoặc một đường link → spam;
- LF₂: bình luận ngắn hơn năm từ → không phải spam;
- LF₃: một mô hình phân tích cảm xúc có sẵn cho rằng bình luận mang sắc thái tích cực → không phải spam.

Các LF phổ biến khác tìm một mẫu văn bản, tra cứu trong một cơ sở dữ liệu, dùng tác giả, thời gian hoặc nguồn của ví dụ, hoặc hỏi một mô hình có sẵn hay một mô hình ngôn ngữ. Mỗi LF viết rất rẻ, chỉ phủ được một số ví dụ, và đôi khi sai; các LF chồng lấn và mâu thuẫn nhau. Áp dụng $$m$$ LF lên $$n$$ ví dụ chưa gán nhãn cho ta một **ma trận nhãn** $$\Lambda \in \{-1, 0, +1\}^{n \times m}$$. Nó có một hàng cho mỗi ví dụ và một cột cho mỗi LF, và với bài toán hai lớp, mỗi phần tử là +1 (spam), −1 (không phải spam) hoặc 0 (bỏ qua). Câu hỏi là làm sao biến các phiếu này thành một nhãn huấn luyện cho mỗi ví dụ. Cách tiếp cận này gọi là **data programming** (lập trình dữ liệu, Ratner và cộng sự 2016), và Snorkel là phần mềm mà các tác giả xây dựng cho nó.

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
<figcaption>Hình 1. Pipeline gán nhãn bằng chương trình. Các hàm gán nhãn bỏ phiếu cho từng ví dụ chưa gán nhãn (hoặc bỏ qua), tạo thành ma trận nhãn Λ. Một mô hình nhãn (label model) ước lượng độ chính xác của từng LF dựa trên những chỗ chúng đồng ý và bất đồng với nhau, không cần nhãn thật, rồi cho mỗi ví dụ một xác suất thay vì một nhãn cố định. Sau đó mô hình cuối (end model), một bộ phân loại bình thường nhìn thấy chính ví dụ đó, được huấn luyện trên các xác suất này (nhãn mềm).</figcaption>
</figure>

### Mô hình nhãn {#the-label-model}
Cách gộp phiếu đơn giản nhất là **bỏ phiếu theo đa số** (majority vote): lấy lớp có nhiều phiếu nhất và không tính các LF bỏ qua. Nhưng khi đó một quy tắc đúng 95% số lần được tính ngang với một quy tắc đúng 60% số lần. Snorkel cho các LF những trọng số khác nhau. Để tìm các trọng số, nó dùng xác suất để mô tả cách các phiếu hình thành. Phiên bản đơn giản nhất giả định:

- nhãn thật $$y$$ là $$+1$$ hoặc $$-1$$, và tỉ lệ ví dụ dương trong mọi ví dụ là $$\pi = P(y = +1)$$;
- mỗi LF $$j$$ bỏ phiếu với một xác suất không phụ thuộc vào $$y$$, và khi bỏ phiếu thì nó đúng với xác suất $$a_j$$, gọi là **độ chính xác** (accuracy) của nó;
- với một nhãn thật cho trước, các LF mắc lỗi độc lập với nhau: một LF sai không làm LF khác dễ sai hơn. (Snorkel cũng xử lý được những LF mà ta biết là phụ thuộc nhau.)

Viết $$\lambda_j$$ cho phiếu của LF $$j$$ trên một ví dụ và $$\lambda$$ cho mọi phiếu của ví dụ đó. [[Bayes' Theorem]] cho ta xác suất của từng nhãn thật sau khi đã thấy các phiếu. Bắt đầu từ $$P(y)$$. Mỗi phiếu bằng $$y$$ nhân nó với $$a_j$$, và mỗi phiếu chống lại $$y$$ nhân nó với $$1 - a_j$$. Có thể bỏ các lần bỏ qua ra ngoài, vì chúng có khả năng xảy ra như nhau ở cả hai lớp. Trong công thức, $$\mathbb{1}[\cdot]$$ bằng 1 nếu mệnh đề đúng và bằng 0 nếu sai, nên với mỗi phiếu chỉ đúng một trong hai thừa số được tính:

$$
P(y \mid \lambda) \propto P(y) \prod_{j:\, \lambda_j \ne 0} a_j^{\mathbb{1}[\lambda_j = y]} (1 - a_j)^{\mathbb{1}[\lambda_j \ne y]} .
$$

Dấu $$\propto$$ nghĩa là ta còn phải chia cho một số để hai xác suất cộng lại bằng 1. Số đó biến mất khi ta chia công thức của $$y = +1$$ cho công thức của $$y = -1$$. Với một phiếu $$\lambda_j = +1$$, thừa số là $$a_j / (1 - a_j)$$; với $$\lambda_j = -1$$ thì là nghịch đảo của nó. Cả hai trường hợp đều viết được thành $$\big(a_j / (1 - a_j)\big)^{\lambda_j}$$. Lấy logarit thì tích trở thành tổng:

$$
\log \frac{P(y = +1 \mid \lambda)}{P(y = -1 \mid \lambda)} = \log \frac{\pi}{1 - \pi} + \sum_{j:\, \lambda_j \ne 0} \lambda_j \log \frac{a_j}{1 - a_j} .
$$

Đây là một **phiếu bầu có trọng số** (weighted vote): phiếu của LF $$j$$ được tính với trọng số $$w_j = \log\big(a_j / (1 - a_j)\big)$$, tức log-odds của việc nó đúng. Vế trái là log-odds của lớp $$+1$$, và [[Logistic Regression|sigmoid]] biến nó trở lại thành xác suất. Một LF có độ chính xác 50% nhận trọng số 0; một LF 95% nhận trọng số $$\log 19 = 2.94$$; một LF 99% nhận $$\log 99 = 4.60$$. Nếu mọi độ chính xác bằng nhau (và trên 50%) và hai lớp phổ biến như nhau, mọi trọng số bằng nhau, và kết quả lại là bỏ phiếu theo đa số.

### Bỏ phiếu đa số và bỏ phiếu có trọng số trên một bình luận {#majority-vote-and-weighted-vote-on-one-comment}
Lấy ba LF phát hiện spam với độ chính xác $$a_1 = 0.95$$, $$a_2 = 0.6$$, $$a_3 = 0.6$$, và hai lớp phổ biến như nhau ($$\pi = 0.5$$, nên số hạng $$\log \frac{\pi}{1 - \pi} = \log 1$$ bằng 0). Bình luận "check out my channel" kích hoạt cả ba: LF₁ bầu spam ($$+1$$, nó nhắc tới một kênh), LF₂ bầu không phải spam ($$-1$$, nó có bốn từ), LF₃ bầu không phải spam ($$-1$$, giọng điệu tích cực).

**Bỏ phiếu đa số:** hai chọi một, không phải spam.

**Bỏ phiếu có trọng số:** các trọng số là $$w_1 = \log(0.95/0.05) = \log 19 = 2.944$$ và $$w_2 = w_3 = \log(0.6/0.4) = \log 1.5 = 0.405$$. Log-odds của spam là

$$
2.944 \cdot (+1) + 0.405 \cdot (-1) + 0.405 \cdot (-1) = 2.134 ,
$$

$$
P(\text{spam} \mid \lambda) = \frac{1}{1 + e^{-2.134}} = 0.894 .
$$

Định lý Bayes cho trực tiếp đúng con số đó. Nếu bình luận là spam, LF₁ đúng (0.95) và hai LF kia sai (mỗi LF 0.4); nếu không phải spam, LF₁ sai (0.05) và hai LF kia đúng (mỗi LF 0.6): $$\frac{0.95 \cdot 0.4 \cdot 0.4}{0.95 \cdot 0.4 \cdot 0.4 + 0.05 \cdot 0.6 \cdot 0.6} = \frac{0.152}{0.152 + 0.018} = 0.894$$. Phiếu của một LF đáng tin được tính nhiều hơn cả hai LF yếu cộng lại. Nếu cả ba cùng bầu spam, xác suất sẽ là 0.342/(0.342 + 0.008) = 0.977, với 0.95 · 0.6 · 0.6 = 0.342 và 0.05 · 0.4 · 0.4 = 0.008. Chỉ tin được các xác suất này nếu các độ chính xác là đúng và các LF thật sự mắc lỗi độc lập. Nếu hai LF thường sai cùng nhau, kết quả sẽ quá tự tin.

### Học độ chính xác mà không cần nhãn {#learning-the-accuracies-without-labels}
Ở trên ta được cho sẵn độ chính xác, nhưng trong thực tế không ai biết chúng, vì không có nhãn thật. Ta vẫn ước lượng được chúng từ tần suất các LF **đồng ý với nhau**.

**Sự đồng ý cho biết điều gì.** Lấy ba LF phát hiện spam, với độ chính xác thật là 0.95, 0.6 và 0.6, và chỉ xét các ví dụ mà cả ba đều bỏ phiếu. Hai LF đồng ý khi cả hai cùng đúng hoặc cùng sai:

- LF₁ và LF₂ đồng ý với xác suất $$0.95 \cdot 0.6 + 0.05 \cdot 0.4 = 0.59$$.
- LF₁ và LF₃ cũng đồng ý thường xuyên như vậy, 0.59.
- LF₂ và LF₃ đồng ý với xác suất $$0.6 \cdot 0.6 + 0.4 \cdot 0.4 = 0.52$$.

LF₁ đồng ý với hai LF kia nhiều hơn là hai LF đó đồng ý với nhau. Đó là dấu hiệu cho thấy LF₁ chính xác nhất, và ta thấy được điều này mà không cần một nhãn thật nào.

**Từ mức đồng ý đến độ chính xác.** Phiếu có giá trị $$+1$$ hoặc $$-1$$, nên tích $$\lambda_i \lambda_j$$ là $$+1$$ khi hai LF đồng ý và $$-1$$ khi chúng bất đồng. Trung bình của tích này bằng tỷ lệ đồng ý trừ tỷ lệ bất đồng: $$0.59 - 0.41 = 0.18$$ với LF₁ và LF₂, cũng như vậy với LF₁ và LF₃, và $$0.52 - 0.48 = 0.04$$ với LF₂ và LF₃.

Để nối các trung bình này với độ chính xác, viết mỗi phiếu thành $$\lambda_j = y\, s_j$$, trong đó $$s_j = +1$$ nếu LF đúng (xác suất $$a_j$$) và $$-1$$ nếu sai. Trung bình của $$s_j$$ là $$\mu_j = a_j - (1 - a_j) = 2a_j - 1$$. Trong tích của hai phiếu, $$y$$ xuất hiện hai lần, và $$y^2 = 1$$ với cả hai lớp. Và vì các LF mắc lỗi độc lập, trung bình của tích bằng tích của các trung bình:

$$
\mathbb{E}[\lambda_i \lambda_j] = \mathbb{E}[y^2 s_i s_j] = \mathbb{E}[s_i]\, \mathbb{E}[s_j] = \mu_i \mu_j .
$$

Vế trái đếm được từ các phiếu. Ba LF cho ba trung bình như vậy, $$\mu_1 \mu_2$$, $$\mu_1 \mu_3$$ và $$\mu_2 \mu_3$$. Nhân hai trung bình đầu rồi chia cho trung bình thứ ba: $$\mu_2$$ và $$\mu_3$$ triệt tiêu, chỉ còn $$\mu_1^2$$. Vậy

$$
\mu_1 = \sqrt{\frac{\mathbb{E}[\lambda_1 \lambda_2]\; \mathbb{E}[\lambda_1 \lambda_3]}{\mathbb{E}[\lambda_2 \lambda_3]}} .
$$

Ta lấy nghiệm dương vì giả định các LF đúng nhiều hơn sai. Với các LF phát hiện spam, $$\mu_1 = \sqrt{0.18 \cdot 0.18 / 0.04} = \sqrt{0.81} = 0.9$$, nên $$a_1 = (1 + 0.9)/2 = 0.95$$, đúng bằng độ chính xác thật.

**Trong Snorkel.** Khi có nhiều LF hơn thì có nhiều trung bình như vậy, và trong dữ liệu thật chúng không bao giờ khớp nhau hoàn toàn. Vì vậy Snorkel tìm các độ chính xác khớp nhất, chẳng hạn những độ chính xác làm cho các phiếu quan sát được $$\Lambda$$ có khả năng xảy ra cao nhất. Áp dụng công thức ở trên cho từng nhóm ba LF là một cách thay thế nhanh hơn.

**Khi nào nó thất bại.** Cần ít nhất ba LF, và chúng phải thường xuyên bỏ phiếu cho cùng các ví dụ, vì nếu không thì chẳng có sự đồng ý nào để đếm. Chúng cũng không được là bản sao của cùng một quy tắc. Hai quy tắc gần như giống nhau hầu như luôn đồng ý, nên cả hai trông rất chính xác, và ý kiến duy nhất của chúng bị tính hai lần.

So với bỏ phiếu đa số, mô hình nhãn có đáng công không? Điều đó phụ thuộc vào số LF bỏ phiếu cho mỗi ví dụ (Hình 2). Khi có rất ít LF, phần lớn ví dụ chỉ nhận một phiếu hoặc không phiếu nào, nên chẳng có gì để cân đo. Khi có rất nhiều LF, đa số gần như lúc nào cũng đúng. Trọng số học được giúp ích nhiều nhất ở khoảng giữa.

<figure class="nb-fig">
<img src="/assets/img/notebook/weak-supervision-label-density.svg" alt="Biểu đồ đường của lợi thế mô hình hóa, từ 0 đến 0.2, theo số hàm gán nhãn trên trục log từ 1 đến 1000. Hai đường thẳng đứng chia trục thành vùng mật độ thấp (chọn MV) dưới khoảng 6 LF, vùng mật độ trung bình (chọn GM) từ khoảng 6 đến 150, và vùng mật độ cao (chọn MV) phía trên. Lợi thế của mô hình sinh học được (đỏ) tăng từ 0 lên đỉnh khoảng 0.08 quanh 25 đến 40 LF và giảm về 0 vào khoảng 250. Mô hình tối ưu (xanh lá) và cận trên của bộ tối ưu (cam) có cùng dạng bướu, nằm cao hơn; một cận cho vùng mật độ thấp (xanh dương) tăng dốc ở phía trái." width="520" loading="lazy">
<figcaption>Hình 2. Mức cải thiện độ chính xác của nhãn khi dùng một mô hình nhãn học được thay cho bỏ phiếu đa số ("lợi thế mô hình hóa"), theo số hàm gán nhãn, trên dữ liệu tổng hợp trong đó các LF có độ chính xác trung bình 75% và mỗi LF bỏ phiếu cho 10% số ví dụ. Mô hình học được (GM trong hình, đỏ) chỉ có ích ở vùng giữa, với đỉnh quanh 25 đến 40 LF, tức khoảng 2.5 đến 4 phiếu cho mỗi ví dụ. Với ít LF (trái) hoặc nhiều LF (phải), bỏ phiếu đa số (MV) tốt ngang bằng. Đường xanh lá là mức tăng với bộ trọng số tốt nhất có thể. Đường cam và đường xanh dương là các giới hạn trên của mức tăng này; Snorkel dùng những giới hạn như vậy để quyết định có khớp mô hình hay không.
<span class="nb-credit">Nguồn: Ratner et al. (2017), <a href="https://arxiv.org/abs/1711.10160">Snorkel: Rapid Training Data Creation with Weak Supervision</a>, Fig. 4.</span></figcaption>
</figure>

### Vì sao phải huấn luyện mô hình cuối trên nhãn mềm {#why-train-an-end-model-on-the-soft-labels}
Mô hình nhãn cho mỗi ví dụ $$x_i$$ một xác suất cho từng lớp, $$\tilde p_i = P(y \mid \Lambda_i)$$, với $$\Lambda_i$$ là hàng phiếu của nó. Giờ hãy huấn luyện một mạng bình thường trên chính các ví dụ. Viết $$\tilde p_{i,c}$$ cho xác suất của lớp $$c$$ từ mô hình nhãn và $$p_\theta(c \mid x_i)$$ cho xác suất từ mạng. Loss là cross-entropy giữa hai xác suất này, gọi là **loss có tính đến nhiễu** (noise-aware loss):

$$
\mathcal{L} = -\frac{1}{n} \sum_{i=1}^{n} \sum_{c} \tilde p_{i,c} \log p_\theta(c \mid x_i) .
$$

Đây là [[Cross-Entropy and KL Divergence|cross-entropy]] quen thuộc, với các xác suất thay cho nhãn one-hot. Bình luận ở trên có mục tiêu 0.894 cho spam và 0.106 cho không spam, nên nó kéo mạng mạnh về phía spam. Một bình luận có mục tiêu 0.5 cho cả hai lớp thì không kéo về phía nào. Các ví dụ mà mọi LF đều bỏ qua bị loại.

Vì sao không dùng luôn mô hình nhãn làm bộ phân loại? Nó chỉ thấy các phiếu, nên không nói được gì về một bình luận mà không LF nào bỏ phiếu. Mạng thì đọc toàn bộ bình luận. Chẳng hạn nó có thể học được rằng những từ như "subscribe" thường xuất hiện cạnh "check out my channel", rồi nhận ra spam chỉ chứa "subscribe". Trong thực tế, mạng này thường chính xác hơn mô hình nhãn đã huấn luyện ra nó.

Sau đó người ta cải thiện các LF từng bước. Họ kiểm tra mỗi LF bỏ phiếu cho bao nhiêu ví dụ và các LF mâu thuẫn nhau ở đâu, đo độ chính xác trên một tập nhỏ được gán nhãn tay, thêm hoặc sửa LF, rồi huấn luyện lại.

### Distant supervision {#distant-supervision}
**Distant supervision** (giám sát từ xa) lấy nhãn từ một tập hợp các sự thật có sẵn. Trường hợp kinh điển là trích xuất quan hệ, trong đó mô hình đọc một câu và nói hai cái tên trong câu có quan hệ gì (Mintz và cộng sự 2009). Một cơ sở tri thức, tức một cơ sở dữ liệu gồm các sự thật, ghi rằng (Paris, thủ đô của, Pháp). Mọi câu nhắc tới cả Paris lẫn Pháp đều được gán nhãn là biểu đạt quan hệ "thủ đô của". Nhiều câu không hề như vậy ("cô ấy bay từ Paris đến Lyon, Pháp"), nên nhiều nhãn sai. Multiple instance learning cũng giúp được ở đây: coi tất cả các câu nhắc tới cặp tên đó là một túi, và chỉ giả định rằng **ít nhất một** câu trong đó biểu đạt quan hệ này.

Ảnh cũng có thể được gán nhãn theo cách tương tự từ hashtag, hoặc từ đoạn văn bản đi kèm trên trang web, và âm thanh từ tiêu đề của video chứa nó. Với đủ dữ liệu, những nhãn yếu như vậy có thể huấn luyện được các mô hình mạnh. Mahajan và cộng sự (2018) pretrain trên hàng tỷ ảnh công khai với hashtag làm nhãn. [[CLIP]] dùng 400 triệu ảnh từ web cùng văn bản của chúng, và học cách ghép mỗi ảnh với đúng văn bản của nó.

## Nhãn sai {#inaccurate-labels}
Nhãn sai còn được gọi là **nhiễu nhãn** (label noise). Có ba loại. Nhiễu là *đối xứng* nếu mọi nhãn đều dễ sai như nhau và mọi lớp sai đều có khả năng như nhau. Nhiễu là *phụ thuộc lớp* nếu nó phụ thuộc vào lớp thật: chẳng hạn chó sói bị gán nhãn "chó" thường xuyên hơn mèo. Nhiễu là *phụ thuộc từng mẫu* nếu nó còn phụ thuộc vào chính ví dụ: ảnh mờ bị gán nhãn sai thường xuyên hơn ảnh nét. [[Data Quality]] giải thích cách tìm nhãn sai và sửa chúng. Phần này nói về cách huấn luyện một mô hình tốt dù một số nhãn vẫn sai.

### Ma trận chuyển nhiễu {#the-noise-transition-matrix}
Giả sử nhãn của lớp 0 sai 20% số lần và nhãn của lớp 1 sai 30% số lần. Một mô hình được huấn luyện trên các nhãn này có còn chọn đúng lớp không?

**Đếm các nhãn.** Lấy 1,000 đầu vào trông giống hệt nhau, trong đó 450 đầu vào thật sự thuộc lớp 0 và 550 thật sự thuộc lớp 1. Dự đoán tốt nhất cho chúng là lớp 1. Giờ thêm nhiễu vào:

- Trong 450 đầu vào lớp 0, 80% giữ nguyên nhãn: 360 được gán nhãn 0, và 90 được gán nhãn 1.
- Trong 550 đầu vào lớp 1, 30% bị đổi nhãn: 165 được gán nhãn 0, và 385 được gán nhãn 1.

Tổng cộng 525 đầu vào mang nhãn 0 và 475 mang nhãn 1. Một mô hình học từ các nhãn này sẽ dự đoán lớp 0. Nhiễu đã làm dịch chuyển ranh giới quyết định.

**Viết thành ma trận.** Giả sử nhiễu phụ thuộc vào lớp thật nhưng không phụ thuộc vào đầu vào. Viết $$y$$ cho lớp thật và $$\tilde y$$ cho nhãn được cho, có thể sai. Một ví dụ thuộc lớp $$i$$ nhận nhãn $$j$$ với xác suất (trong công thức, "in the example" nghĩa là trong ví dụ này)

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

Cần phép chuyển vị vì tổng chạy theo các hàng của $$T$$, mỗi hàng cho một lớp thật. Với $$p = (0.45, 0.55)$$, ta được đúng các con số của phép đếm:

$$
\tilde p = T^\top p = (0.8 \cdot 0.45 + 0.3 \cdot 0.55,\; 0.2 \cdot 0.45 + 0.7 \cdot 0.55) = (0.525, 0.475) .
$$

Vậy một mô hình được huấn luyện bằng cross-entropy trên nhãn nhiễu sẽ học $$\tilde p(x)$$ chứ không phải $$p(x)$$. Nhiễu khác nhau giữa các lớp có thể làm dịch chuyển ranh giới quyết định, như ở đây. Nhiễu đối xứng, giống nhau với mọi lớp, thì không, miễn là nhãn đúng vẫn phổ biến hơn từng nhãn sai ([[Data Quality]] giải thích vì sao).

### Forward correction {#forward-correction}
Nếu biết $$T$$, ta có thể dùng nó khi huấn luyện: đó là forward correction (hiệu chỉnh xuôi, Patrini và cộng sự 2017). Mạng tính các điểm số của lớp $$f_\theta(x)$$ và các xác suất $$\hat p_\theta(x) = \mathrm{softmax}(f_\theta(x))$$. Ta muốn đây là xác suất của các lớp **thật**. Nhân chúng với $$T^\top$$ cho xác suất của các nhãn nhiễu, và ta so các xác suất này với nhãn nhiễu $$\tilde y$$ đang có:

$$
\ell_{\rightarrow}(x, \tilde y) = -\log \big(T^\top \hat p_\theta(x)\big)_{\tilde y} .
$$

Chỉ số $$\tilde y$$ nghĩa là: lấy phần tử của vector này ứng với nhãn nhiễu. Đây là cross-entropy thông thường cho các nhãn nhiễu. Lấy trung bình trên nhiều ví dụ, cross-entropy nhỏ nhất khi các xác suất dự đoán bằng các xác suất thật ([[Cross-Entropy and KL Divergence|bất đẳng thức Gibbs]]), ở đây là của các nhãn nhiễu:

$$
T^\top \hat p_\theta(x) = \tilde p(x) = T^\top p(x) .
$$

Nếu $$T$$ khả nghịch, nhân cả hai vế với $$(T^\top)^{-1}$$:

$$
\hat p_\theta(x) = p(x) .
$$

Vậy đầu ra softmax cho xác suất của các lớp thật, dù mạng chỉ thấy nhãn nhiễu. Điều này đúng khi mạng đủ linh hoạt và có đủ dữ liệu. Trong ví dụ trên, mô hình sẽ trả về $$(0.45, 0.55)$$ và dự đoán lớp 1. Để phân loại đầu vào mới, dùng trực tiếp $$\hat p_\theta$$, không cần $$T$$.

Cách thay thế, **backward correction** (hiệu chỉnh ngược), thay đổi các loss chứ không thay đổi các xác suất. Gọi $$\boldsymbol{\ell} = (\ell_0, \ell_1)$$ là các loss mà mô hình sẽ nhận với nhãn 0 và với nhãn 1. Với một nhãn nhiễu $$\tilde y$$, dùng phần tử thứ $$\tilde y$$ của $$T^{-1} \boldsymbol{\ell}$$. Trong ví dụ, $$T^{-1}$$ có các hàng (1.4, −0.4) và (−0.6, 1.6). Vậy nhãn 0 tốn $$1.4\,\ell_0 - 0.4\,\ell_1$$, và nhãn 1 tốn $$-0.6\,\ell_0 + 1.6\,\ell_1$$. Một đầu vào lớp 0 nhận nhãn 0 trong 80% trường hợp và nhãn 1 trong 20%, nên chi phí trung bình của nó là

$$
0.8\,(1.4\,\ell_0 - 0.4\,\ell_1) + 0.2\,(-0.6\,\ell_0 + 1.6\,\ell_1) = \ell_0 ,
$$

đúng bằng loss với nhãn thật. Trong trường hợp tổng quát, trung bình với lớp thật $$y$$ là $$\sum_j T_{yj} (T^{-1} \boldsymbol{\ell})_j = (T T^{-1} \boldsymbol{\ell})_y = \ell_y$$. Nhưng vì $$T^{-1}$$ có các số âm, loss của một ví dụ riêng lẻ có thể âm, và nó thay đổi nhiều từ ví dụ này sang ví dụ khác. Forward correction thường huấn luyện tốt hơn.

**Ước lượng $$T$$.** Nếu một số ví dụ có cả nhãn nhiễu lẫn nhãn đã được kiểm tra, hãy đếm: trong các ví dụ thật sự thuộc lớp 0, tỉ lệ bị gán nhãn 1 là bao nhiêu, và cứ thế. Nếu không có nhãn đã kiểm tra, dùng **điểm neo** (anchor point), tức những đầu vào chắc chắn thuộc một lớp. Với một đầu vào chắc chắn thuộc lớp 0, $$p(x) = (1, 0)$$, nên $$\tilde p(x) = (0.8, 0.2)$$, chính là hàng đầu tiên của $$T$$. Để tìm những đầu vào như vậy, huấn luyện một mô hình trên nhãn nhiễu rồi với mỗi lớp lấy ví dụ có xác suất dự đoán cao nhất cho lớp đó. Các xác suất dự đoán của ví dụ này chính là hàng cần tìm.

Điểm yếu của cả hai cách hiệu chỉnh là giả định nhiễu không phụ thuộc vào đầu vào. Trong dữ liệu thật, những ví dụ khó và không rõ ràng bị gán nhãn sai thường xuyên hơn.

### Loss bền vững với nhiễu {#robust-losses}
Một hướng khác không cần ma trận $$T$$. Nó thay đổi hàm loss để nhãn sai gây ít thiệt hại hơn.

**Vì sao cross-entropy nhạy cảm.** Giả sử một bức ảnh mèo bị gán nhầm nhãn "chó", và một mô hình tốt chỉ cho "chó" xác suất 0.01. Cross-entropy phạt $$-\log 0.01 = 4.61$$, so với $$0.69$$ cho một nhãn có xác suất 0.5. Mô hình càng chắc chắn rằng nhãn đó sai thì loss càng lớn, và không có giới hạn trên. Vì vậy vài nhãn sai có thể ảnh hưởng đến việc huấn luyện nhiều hơn cả nhiều nhãn đúng.

**Một loss bị chặn.** Sai số tuyệt đối trung bình (MAE) cộng các chênh lệch tuyệt đối giữa nhãn one-hot và đầu ra softmax. Lấy ba lớp và $$\hat p = (0.7, 0.2, 0.1)$$. Nếu nhãn là lớp 1, vector one-hot là $$(1, 0, 0)$$ và loss là 0.3 + 0.2 + 0.1 = 0.6. Đó là hai lần phần xác suất còn thiếu 0.3, vì phần lớp 1 thiếu đúng bằng phần các lớp khác có cộng lại. Nói chung, với nhãn $$k$$ có vector one-hot $$e_k$$, loss là $$\lVert e_k - \hat p \rVert_1 = 2(1 - \hat p_k)$$, nên nó không bao giờ vượt quá 2.

Nó còn có một tính chất hữu ích. Loss ứng với ba nhãn có thể có là 0.6, 1.6 và 1.8, tổng bằng 4. Mọi $$\hat p$$ khác cũng cho đúng tổng này. Một loss có tổng trên mọi nhãn là hằng số, $$\sum_{k=1}^{C} \ell(f(x), k) = A$$, được gọi là **đối xứng**. Với MAE có $$C$$ lớp, $$A = 2(C - 1)$$, bằng 4 khi có ba lớp. Cross-entropy thì không đối xứng.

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

Đây là loss sạch nhân với một số, cộng một hằng số. Số nhân này dương miễn là $$\eta < (C - 1)/C$$, tức với mười lớp là khi dưới 90% số nhãn bị sai. Khi đó mô hình có loss nhỏ nhất trên nhãn sạch cũng có loss nhỏ nhất trên nhãn nhiễu (Ghosh và cộng sự 2017).

**Một cách dung hòa.** MAE gặp vấn đề ngược lại. Những ví dụ có xác suất thấp cho nhãn của mình hầu như không làm thay đổi mô hình, kể cả khi nhãn đúng và ví dụ chỉ khó thôi. Vì vậy trên các tập dữ liệu khó, nó học chậm và không khớp tốt ngay cả dữ liệu huấn luyện. **Generalized cross-entropy** (GCE, cross-entropy tổng quát, Zhang và Sabuncu 2018) nằm giữa hai loss này. Một số $$q$$ quyết định nó gần với loss nào hơn:

$$
\ell_q(\hat p, y) = \frac{1 - \hat p_y^{\,q}}{q}, \qquad 0 < q \le 1 .
$$

Khi $$q \to 0$$, nó tiến tới $$-\log \hat p_y$$ (cross-entropy); với $$q = 1$$, nó là $$1 - \hat p_y$$ (MAE, sai khác một hệ số 2). Gradient của nó là $$-\hat p_y^{\,q-1} \nabla \hat p_y = \hat p_y^{\,q} \cdot \big(-\nabla \log \hat p_y\big)$$, tức gradient của cross-entropy nhân với $$\hat p_y^{\,q}$$. Với $$q = 0.7$$, một nhãn được mô hình cho xác suất 0.9 giữ lại $$0.9^{0.7} = 0.93$$ gradient của nó, còn một nhãn có xác suất 0.01 chỉ giữ lại $$0.01^{0.7} = 0.04$$. Nhờ vậy, một ví dụ có nhãn mà mô hình thấy rất khó xảy ra, như trường hợp của nhiều nhãn sai, chỉ có ảnh hưởng nhỏ.

### Học sớm, học thuộc và chọn mẫu loss nhỏ {#early-learning-memorization-and-small-loss-selection}
Mạng sâu có thể khớp bất kỳ cách gán nhãn nào, kể cả nhãn ngẫu nhiên (Zhang và cộng sự 2017), nên nếu huấn luyện đủ lâu, chúng cũng sẽ học thuộc cả những nhãn sai. Nhưng chúng không học mọi thứ cùng một lúc. Arpit và cộng sự (2017) chỉ ra rằng mạng trước tiên học những khuôn mẫu đơn giản chung cho nhiều ví dụ, rồi mới học thuộc từng ví dụ không theo các khuôn mẫu đó. Vì vậy với nhãn nhiễu, độ chính xác trên một tập test có nhãn đúng ban đầu tăng lên (giai đoạn **học sớm**, early learning), đạt đỉnh, rồi giảm xuống khi mạng bắt đầu học thuộc các nhãn sai. Có ba cách tận dụng điều này:

- **Dừng sớm** (early stopping). Trong lúc huấn luyện, đo độ chính xác trên một tập validation có nhãn đã được kiểm tra, và giữ lại mô hình ở đỉnh.
- **Chọn mẫu loss nhỏ** (small-loss selection). Trong giai đoạn học sớm, các ví dụ bị gán nhãn sai có loss cao, vì mô hình dự đoán lớp thật và mâu thuẫn với nhãn. Vì vậy trong mỗi batch, chỉ huấn luyện trên các ví dụ có loss nhỏ nhất. Cách này bỏ được phần lớn nhãn sai. Nhưng nếu một mạng tự chọn ví dụ huấn luyện cho mình, một lựa chọn sai sẽ làm nó càng chắc chắn hơn về chính lỗi đó. Vì vậy **Co-teaching** (Han và cộng sự 2018) huấn luyện hai mạng, và mỗi mạng chọn các ví dụ loss nhỏ cho mạng **kia**. Lúc đầu mọi ví dụ đều được dùng. Sau đó tỷ lệ này được giảm từng bước xuống $$1 - \hat\eta$$, trong đó $$\hat\eta$$ là tỷ lệ nhãn sai ước lượng: với 30% nhãn sai, 70% mỗi batch được giữ lại.
- **Giữ ví dụ, bỏ nhãn.** DivideMix (Li và cộng sự 2020) nhìn vào loss của mọi ví dụ. Chúng tạo thành hai nhóm: loss nhỏ với phần lớn là nhãn đúng, và loss lớn với phần lớn là nhãn sai. Nó mô tả mỗi nhóm bằng một phân phối Gauss (Gaussian mixture) để quyết định một ví dụ thuộc nhóm nào. Sau đó nó bỏ nhãn của nhóm loss lớn, coi các ví dụ này là **chưa gán nhãn**, và huấn luyện bằng một phương pháp semi-supervised ([[Semi-Supervised Learning]]).

Một phương pháp liên quan, early-learning regularization (chính quy hóa học sớm), giữ một trung bình trượt của các dự đoán cho từng ví dụ. Nó thêm vào loss một số hạng giữ các dự đoán mới ở gần trung bình này. Nhờ vậy về sau mạng khó chuyển sang một nhãn sai hơn.

## Positive-unlabelled learning {#positive-unlabelled-learning}
Đôi khi chỉ có một lớp được gán nhãn. Người dùng đánh dấu những trang họ thích nhưng không bao giờ đánh dấu những trang họ không thích; một cơ sở dữ liệu liệt kê các vụ gian lận đã biết nhưng các giao dịch còn lại chưa được xác minh là sạch; một khảo sát sinh thái ghi lại nơi đã thấy một loài, chứ không ghi nơi loài đó vắng mặt. Ta có một tập ví dụ dương có nhãn và một tập lớn chưa gán nhãn chứa cả ví dụ dương lẫn âm. Đây gọi là positive-unlabelled (PU) learning. Nếu ta đơn giản coi mọi ví dụ chưa gán nhãn là âm, các ví dụ dương ẩn trong đó bị huấn luyện như ví dụ âm, và mô hình cho ra xác suất của lớp dương quá thấp.

### Rủi ro PU không chệch {#the-unbiased-pu-risk}
Để huấn luyện một bộ phân loại, ta cần hai trung bình: loss trên các ví dụ dương khi đích là "dương", và loss trên các ví dụ âm khi đích là "âm". Ta không có ví dụ âm nào được gán nhãn, nên không đo trực tiếp được trung bình thứ hai. Nhưng có thể tính nó bằng phép trừ.

**Bằng con số.** Lấy 1,000 giao dịch chưa xác minh, và giả sử ta biết 10% trong đó, tức 100 giao dịch, là gian lận. Tính loss cho cả 1,000 giao dịch như thể chúng đều là âm, và giả sử loss trung bình là 0.38, tổng là 380. Các vụ gian lận đã biết cho ta thấy một vụ gian lận tốn bao nhiêu loss khi bị coi là âm: giả sử trung bình 2.0. Khi đó 100 vụ gian lận ẩn chiếm khoảng $$100 \cdot 2.0 = 200$$ trong tổng này. Phần còn lại, 180, thuộc về 900 giao dịch âm thật, mỗi giao dịch 0.2. Ta đã đo được loss trên các ví dụ âm mà không cần biết đó là những giao dịch nào.

**Bằng ký hiệu.** Gọi $$\pi = P(y = +1)$$ là tỉ lệ ví dụ dương, giả sử đã biết hoặc đã được ước lượng (0.1 trong ví dụ). Viết $$\mathbb{E}_P$$, $$\mathbb{E}_N$$ và $$\mathbb{E}_U$$ cho trung bình trên các ví dụ dương, các ví dụ âm và dữ liệu chưa gán nhãn. Gọi $$f(x)$$ là điểm số mô hình cho $$x$$, và $$\ell(f(x), +1)$$ và $$\ell(f(x), -1)$$ là loss của nó khi đích là dương hoặc âm. **Rủi ro** (risk) là loss trung bình trên mọi dữ liệu. Nếu có đủ nhãn, nó sẽ là

$$
R(f) = \pi\, \mathbb{E}_P\big[\ell(f(x), +1)\big] + (1 - \pi)\, \mathbb{E}_N\big[\ell(f(x), -1)\big] .
$$

Dữ liệu chưa gán nhãn chứa một tỉ lệ $$\pi$$ ví dụ dương và một tỉ lệ $$1 - \pi$$ ví dụ âm. Vì vậy với mọi hàm $$g$$, trung bình trên chúng là tổng của hai phần, và ta giải ra được phần âm:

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

Giờ mọi số hạng đều ước lượng được: số hạng đầu và cuối từ các ví dụ dương có nhãn, số hạng giữa từ dữ liệu chưa gán nhãn. Đây là **rủi ro PU không chệch** (du Plessis, Niu và Sugiyama). Gọi là không chệch vì khi lấy trung bình trên nhiều mẫu dữ liệu, ước lượng này bằng rủi ro khi có đủ nhãn.

Nó đòi hỏi các ví dụ dương có nhãn phải là một mẫu ngẫu nhiên của mọi ví dụ dương, gọi là giả định **SCAR** (selected completely at random, được chọn hoàn toàn ngẫu nhiên). Nếu chỉ những ví dụ dương dễ nhất mới được gán nhãn, chúng không cho biết các ví dụ dương ẩn tốn bao nhiêu loss, và phần hiệu chỉnh sẽ sai.

### Bộ ước lượng nnPU {#the-nnpu-estimator}
Với một mạng sâu, phép trừ này có thể hỏng. Hiệu $$\mathbb{E}_U[\ell(f, -1)] - \pi\, \mathbb{E}_P[\ell(f, -1)]$$ đại diện cho loss trên các ví dụ âm, vốn không bao giờ dưới 0. Trong ví dụ, nó là 0.38 − 0.1 · 2.0 = 0.18. Nhưng một mạng có thể học thuộc các ví dụ dương có nhãn và cho chúng điểm rất cao. Khi đó loss của chúng ứng với nhãn $$-1$$ tăng lên, chẳng hạn từ 2.0 lên 5.0, trong khi trung bình trên dữ liệu chưa gán nhãn hầu như không đổi, vì các ví dụ này không nằm trong đó. Hiệu trở thành 0.38 − 0.1 · 5.0 = −0.12. Rủi ro ước lượng giảm, nên việc huấn luyện tiếp tục theo hướng này, dù bộ phân loại tệ đi. **nnPU** (non-negative PU, PU không âm, Kiryo và cộng sự 2017) thay một hiệu âm bằng 0. Dấu mũ trên $$\mathbb{E}$$ chỉ trung bình trên dữ liệu ta có:

$$
\hat R_{\text{nn}}(f) = \pi\, \hat{\mathbb{E}}_P\big[\ell(f, +1)\big] + \max\Big(0,\; \hat{\mathbb{E}}_U\big[\ell(f, -1)\big] - \pi\, \hat{\mathbb{E}}_P\big[\ell(f, -1)\big]\Big) .
$$

Nếu hiệu này âm trên một mini-batch, nnPU còn thực hiện một bước huấn luyện làm nó tăng trở lại. Với thay đổi này, ta huấn luyện được mạng sâu trên dữ liệu PU.

Một phương pháp cũ và đơn giản hơn (Elkan và Noto 2008) trước hết huấn luyện một bộ phân loại để phân biệt ví dụ có nhãn với ví dụ chưa có nhãn. Viết $$s = 1$$ cho "có nhãn", nên đầu ra của nó là $$g(x) \approx P(s = 1 \mid x)$$. Dưới giả định SCAR, một ví dụ dương được gán nhãn với xác suất không đổi $$c = P(s = 1 \mid y = +1)$$ bất kể $$x$$, còn ví dụ âm không bao giờ được gán nhãn, nên $$P(s = 1 \mid x) = c\, P(y = +1 \mid x)$$. Do đó $$P(y = +1 \mid x) = g(x) / c$$. Ví dụ, nếu cứ năm ví dụ dương có một được gán nhãn thì $$c = 0.2$$, và một đầu vào có $$g(x) = 0.15$$ là dương với xác suất 0.15/0.2 = 0.75. Để ước lượng $$c$$, lấy trung bình của $$g$$ trên các ví dụ dương có nhãn không dùng khi huấn luyện: chúng đều dương, nên trên chúng $$g$$ phải xấp xỉ $$c$$.

## Nhãn một phần {#partial-labels}
Trong học với **nhãn một phần** (partial label), mỗi ví dụ đi kèm một tập nhãn ứng viên, trong đó đúng một nhãn là đúng. Một bức ảnh trong bài báo có chú thích ghi ba cái tên, và khuôn mặt thuộc về một trong ba người đó; một người gán nhãn phân vân giữa hai giống chó thì đánh dấu cả hai. Ta có thể cộng xác suất của mọi ứng viên và đòi hỏi tổng này cao. Với tập ứng viên $$S_i$$, loss là $$-\log \sum_{c \in S_i} p_\theta(c \mid x_i)$$. Nếu mô hình cho ba cái tên các xác suất 0.5, 0.2 và 0.1, tổng là 0.8 và loss là −log 0.8 = 0.22. Loss này không nói cái tên nào trong ba tên là đúng. Mô hình tìm ra điều đó từ nhiều bức ảnh: tên đúng xuất hiện cùng khuôn mặt này hết lần này đến lần khác, còn các tên khác chỉ thỉnh thoảng. Một số phương pháp đi xa hơn và cho mỗi ứng viên một trọng số, chính là xác suất hiện tại mà mô hình cho nó. Đây là một dạng self-training.

## Chọn chiến lược {#choosing-a-strategy}
Với một bài toán mới có nhãn yếu, đây là thứ tự câu hỏi nên đặt ra trong thực tế:

1. **Có mô hình pretrain nào tốt không?** Với một backbone đã pretrain trên nhiều dữ liệu, ta cần ít nhãn hơn. Hãy bắt đầu bằng cách huấn luyện một bộ phân loại tuyến tính trên đặc trưng của nó, hoặc fine-tune nó, trên những nhãn đúng đang có ([[Transfer Learning]]).
2. **Lấy một tập sạch nhỏ trước.** Vài trăm ví dụ được gán nhãn cẩn thận, giữ riêng cho validation và test, là thứ mà mọi phương pháp ở đây đều cần: để kiểm tra các LF hoặc ước lượng ma trận chuyển, để chọn lúc dừng huấn luyện, và để xem phương pháp có hiệu quả hay không. Nếu nhãn validation cũng sai, bạn không thể thấy được những điều này ([[Data Quality]]).
3. **Chọn phương pháp hợp với kiểu nhãn yếu.** Nhiều ví dụ chưa gán nhãn: semi-supervised learning hoặc active learning. Nhãn thô: multiple instance learning, định vị kiểu CAM. Có kiến thức chuyên gia nhưng không có nhãn: hàm gán nhãn và mô hình nhãn. Nhãn có nhiễu: huấn luyện bền vững với nhiễu (chọn mẫu loss nhỏ, GCE, forward correction với $$T$$ ước lượng), và sửa tay những nhãn tệ nhất. Chỉ có ví dụ dương: PU learning với một ước lượng của tỉ lệ ví dụ dương $$\pi$$.
4. **Kiểm tra các giả định.** Mô hình nhãn giả định các LF mắc lỗi độc lập. Forward correction giả định nhiễu chỉ phụ thuộc vào lớp. PU learning giả định các ví dụ dương có nhãn là một mẫu ngẫu nhiên (SCAR). Semi-supervised learning giả định các điểm trong cùng một cụm thuộc cùng một lớp. Nếu giả định sai, phương pháp vẫn cho ra câu trả lời mà không cảnh báo gì, nhưng câu trả lời đó có thể tệ.
5. **Báo cáo chi phí.** Số nhãn gán tay được dùng ở bất kỳ đâu (kể cả để tinh chỉnh) là một phần của kết quả.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Ba hàm gán nhãn độc lập có điều kiện, độ chính xác 0.9, 0.8 và 0.9, lần lượt bỏ phiếu spam, spam và không spam cho một bình luận; hai lớp cân bằng. Theo mô hình nhãn, $$P(\text{spam})$$ bằng bao nhiêu?</summary>

Các trọng số là $$\ln(0.9/0.1) = \ln 9 = 2.197$$ và $$\ln(0.8/0.2) = \ln 4 = 1.386$$, nên log-odds của spam là $$2.197 + 1.386 - 2.197 = 1.386$$ và $$P = 1/(1 + e^{-1.386}) = 1/(1 + 0.25) = 0.8$$. Tính thẳng từ likelihood: $$0.9 \cdot 0.8 \cdot 0.1 = 0.072$$ so với $$0.1 \cdot 0.2 \cdot 0.9 = 0.018$$, và $$0.072/0.090 = 0.8$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với ma trận chuyển nhiễu $$T = \begin{pmatrix} 0.9 & 0.1 \\ 0.4 & 0.6 \end{pmatrix}$$ và các xác suất lớp thật $$p = (0.4, 0.6)$$, một mô hình huấn luyện trên nhãn nhiễu sẽ dự đoán gì?</summary>

Mô hình học các xác suất của nhãn nhiễu

$$
\tilde p = T^\top p = (0.9 \cdot 0.4 + 0.4 \cdot 0.6,\; 0.1 \cdot 0.4 + 0.6 \cdot 0.6) = (0.6, 0.4) ,
$$

nên nó dự đoán lớp 0, dù lớp 1 mới là lớp có khả năng hơn. Forward correction huấn luyện qua $$T^\top$$ để đầu ra softmax trở lại đúng các xác suất sạch $$p$$ (xem [Ma trận chuyển nhiễu](#the-noise-transition-matrix)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Khi mô hình nhãn đã cho mỗi ví dụ một nhãn xác suất, vì sao còn phải huấn luyện một mô hình cuối riêng thay vì dùng luôn mô hình nhãn làm bộ phân loại?</summary>

Mô hình nhãn chỉ thấy phiếu bầu của các hàm gán nhãn, nên nó không nói được gì về những ví dụ mà mọi hàm đều bỏ qua. Mô hình cuối thấy toàn bộ đầu vào. Nó phân loại được cả những ví dụ mà không hàm nào bỏ phiếu, và dùng được những dấu hiệu mà không hàm nào nhìn tới, chẳng hạn các từ khác hay xuất hiện trong spam. Vì vậy nó thường chính xác hơn mô hình nhãn đã huấn luyện ra nó (xem [Vì sao phải huấn luyện mô hình cuối trên nhãn mềm](#why-train-an-end-model-on-the-soft-labels)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn có các vụ gian lận đã biết và một tập lớn giao dịch chưa được kiểm tra. Điều gì sai nếu huấn luyện bộ phân loại với các giao dịch chưa kiểm tra làm mẫu âm?</summary>

Một số giao dịch chưa kiểm tra thực ra là gian lận, nên các mẫu dương ẩn này bị huấn luyện như mẫu âm, và mô hình cho ra xác suất gian lận quá thấp. Rủi ro PU không chệch sửa điều này nhờ tỉ lệ gian lận $$\pi$$, phải biết trước hoặc ước lượng, bằng cách trừ đi phần loss trên dữ liệu chưa gán nhãn đến từ các mẫu dương ẩn; nó giả định các mẫu dương có nhãn là một mẫu ngẫu nhiên của mọi mẫu dương (xem [Rủi ro PU không chệch](#the-unbiased-pu-risk)).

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
