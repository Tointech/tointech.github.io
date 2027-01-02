---
title: Multiple Instance Learning
subtitle: "Học đa thể hiện"
updated: 2027-01-02
order: 6
tags: [weak-supervision, vision]
aliases: [MIL, Whole-Slide Images]
---
> **Vì sao quan trọng?** Nhiều nhãn mô tả cả một tập hợp chứ không mô tả từng phần của nó: một bức ảnh được gắn thẻ "có chim" mà không nói con chim ở đâu, một video giám sát bị đánh dấu vì một sự kiện chỉ kéo dài vài giây, một ảnh quét y khoa hàng tỷ điểm ảnh chỉ mang một chẩn đoán. Multiple instance learning (MIL, học đa thể hiện) xem mỗi mẫu như vậy là một *túi (bag)* gồm nhiều *thể hiện (instance)* với một nhãn chung cho cả túi, và học xem thể hiện nào quan trọng. Nó được dùng khi gán nhãn cho từng phần quá tốn kém, và khi một đầu vào quá lớn để mạng xử lý trong một lần.

**Cần biết trước:** [[Attention]] · [[Vision Transformer]] · [[Contrastive Learning]] · [[CLIP]] · [[Vision-Language Models]] · [[Self-Supervised Learning]] · [[Weak Supervision]] · [[Evaluation Metrics]] · [[Train, Validation and Test Sets]]<br>**Đọc tiếp:** [[Systems]] · [[Distribution Shift]] · [[Interpretability]]
{: .nb-path}

## Một nhãn cho nhiều phần {#one-label-for-many-parts}
Supervised learning (học có giám sát) thường giả định mỗi đầu vào có một nhãn. Nhưng nhiều khi nhãn ta có được lại thô hơn đầu vào mà ta muốn học:

- **Hoạt tính thuốc.** MIL bắt đầu từ đây (Dietterich, Lathrop và Lozano-Pérez, 1997). Một phân tử linh động và có thể mang nhiều hình dạng 3D (cấu dạng). Nó có hoạt tính, chẳng hạn có mùi xạ hương, nếu ít nhất một trong các hình dạng của nó khớp vào đích, một protein trong cơ thể, như chìa khóa khớp vào ổ. Nhưng phòng thí nghiệm chỉ đo được phân tử có hoạt tính hay không, chứ không biết hình dạng nào gây ra điều đó.
- **Ảnh với nhãn yếu.** Một bức ảnh gắn thẻ "chim" hay "bãi biển" không cho biết vùng nào chứa con chim. Xem bức ảnh như một túi các vùng hay các mảnh (patch) giúp mô hình học cách phân loại, thậm chí học cả cách định vị vật thể, chỉ từ thẻ gắn cho cả ảnh.
- **Video.** Một sự kiện bất thường hay một hành động thường chỉ chiếm vài giây trong một đoạn video dài, trong khi nhãn thuộc về cả đoạn video. Đoạn video là một túi gồm các phân đoạn ngắn.
- **Văn bản.** Một bài đánh giá là một túi các câu, và có khi một câu trong đó quyết định điểm đánh giá. Bài trước, [[Weak Supervision]], có một ví dụ khác: mọi câu nhắc đến cả Paris lẫn Pháp tạo thành một túi, và ta giả định ít nhất một câu trong đó nói rằng Paris là thủ đô của Pháp.
- **Ảnh y khoa.** Một ảnh chụp CT là một túi các lát cắt, tức các ảnh cắt ngang cơ thể ở những độ cao khác nhau. Một ảnh tiêu bản toàn phần (whole-slide image) là ảnh quét qua kính hiển vi của một lát mô mỏng trên phiến kính. Nó có hàng tỷ điểm ảnh, quá nhiều để mạng nơ-ron nhận vào trong một lần, nên nó trở thành một túi gồm hàng nghìn mảnh ảnh vuông nhỏ (tile). Chẩn đoán thuộc về cả ảnh quét.

Trong mỗi trường hợp, gán nhãn cho từng phần sẽ rất tốn kém hoặc không thể làm được, trong khi nhãn thô thì đã có sẵn. **Multiple instance learning** (MIL) học trực tiếp từ những nhãn đó: nó dự đoán nhãn của túi, và qua đó cũng học được nhãn này phụ thuộc vào những thể hiện nào. Nếu đầu vào là một ảnh khổng lồ thì còn một lợi ích thứ hai: mạng nơ-ron có thể xử lý nó từng phần một.

## Túi và thể hiện {#bags-and-instances}
Trong MIL, một mẫu huấn luyện là một túi $$X = \{x_1, \dots, x_K\}$$ gồm các thể hiện, với một nhãn $$Y$$. Mỗi thể hiện có nhãn riêng $$y_k$$, chẳng hạn bằng 1 nếu mảnh $$k$$ có hình con chim và bằng 0 nếu không, nhưng không ai ghi lại nhãn này. Số thể hiện $$K$$ thay đổi từ túi này sang túi khác, và các thể hiện không có thứ tự.

**Giả định MIL chuẩn**, xuất phát từ bài toán hoạt tính thuốc, nói hai loại nhãn này liên hệ ra sao khi mỗi nhãn là 0 hoặc 1. Túi là dương tính nếu có ít nhất một thể hiện dương tính (dấu $$\exists$$ nghĩa là "tồn tại", "otherwise" là "trong các trường hợp khác"). Điều này giống như lấy nhãn thể hiện lớn nhất:

$$
Y = \begin{cases} 1 & \text{if } \exists\, k : y_k = 1 \\ 0 & \text{otherwise} \end{cases} \qquad\text{i.e.}\qquad Y = \max_k y_k .
$$

Vậy một bức ảnh có chim nếu ít nhất một mảnh có hình con chim, và trong một túi âm tính mọi thể hiện đều âm tính. Giả định này hợp khi câu hỏi là một thứ gì đó có mặt hay không. Những câu hỏi khác thì không hợp. Một bức ảnh có chụp bãi biển hay không phụ thuộc vào nhiều vùng cùng lúc, như cát, nước và trời, và điểm của một bài đánh giá có thể phụ thuộc vào nhiều câu. Khi đó mô hình phải kết hợp nhiều thể hiện chứ không chỉ tìm ra một. Việc kết hợp các thể hiện của một túi thành một kết quả gọi là **pooling** (gộp).

## Pooling không được phụ thuộc thứ tự {#pooling-must-ignore-order}
Các thể hiện không có thứ tự tự nhiên: đọc các mảnh của một bức ảnh từ trái sang phải hay từ trên xuống dưới đều phải cho cùng một dự đoán. Gọi hàm biến một túi thành một dự đoán là $$S$$. Nó phải **bất biến với hoán vị (permutation invariant)**: $$S(x_1, \dots, x_K) = S(x_{\sigma(1)}, \dots, x_{\sigma(K)})$$ với mọi hoán vị $$\sigma$$, tức với mọi cách sắp xếp lại các thể hiện. Phép cộng có tính chất này, vì 2 + 3 + 5 = 5 + 2 + 3. Zaheer và cộng sự (2017, "Deep Sets") chứng minh rằng với những điều kiện khá nhẹ, mọi hàm như vậy đều viết được bằng một tổng:

$$
S(X) = g\Big( \sum_{k=1}^{K} f(x_k) \Big) .
$$

Trước hết áp dụng cùng một hàm $$f$$ cho mọi thể hiện, rồi cộng các kết quả lại, rồi áp dụng một hàm khác $$g$$ cho tổng. Một mạng MIL có dạng này. Ở đây $$f$$ là encoder, một mạng biến một thể hiện thành một vector, và $$g$$ là bộ phân loại. Thay cho tổng, có thể dùng trung bình hoặc giá trị lớn nhất, vốn cũng không phụ thuộc thứ tự. Các phương pháp MIL khác nhau chủ yếu ở bước giữa này, tức phép pooling.

Ta có thể gộp ở hai chỗ. MIL **mức thể hiện (instance-level)** trước hết cho mỗi thể hiện một điểm số rồi gộp các điểm số. MIL **mức embedding (embedding-level)** gộp các vector $$h_k = f(x_k)$$, tức các embedding, thành một vector $$z$$ cho cả túi, rồi cho $$z$$ một điểm số.

Đôi khi cả hai cho cùng kết quả. Giả sử phép gộp là trung bình với các trọng số $$a_k$$, và điểm số của một vector $$h$$ là $$c^\top h$$ với một vector trọng số $$c$$ (bộ phân loại tuyến tính). Khi đó lấy trung bình trước hay chấm điểm trước đều như nhau: $$c^\top \sum_k a_k h_k = \sum_k a_k\, (c^\top h_k)$$. Với bộ phân loại phi tuyến, hai kết quả khác nhau, và mô hình mức embedding biểu diễn được nhiều hơn, vì bộ phân loại của nó thấy cả túi chứa những gì.

Hình 1 đặt hai cách này cạnh attention pooling ở phần tiếp theo.

<figure class="nb-fig">
<img src="/assets/img/notebook/multiple-instance-learning-pooling-architectures.png" alt="Ba hàng sơ đồ mạng, mỗi hàng bắt đầu từ một chồng ảnh thể hiện đi qua các lớp CNN và kết nối đầy đủ để ra một vector đặc trưng cho mỗi thể hiện. (a) Một FCN nữa cho ra một điểm số cho mỗi thể hiện (ô vuông đỏ), và một mũi tên MIL pooling biến chúng thành một đầu ra duy nhất cho túi. (b) Một mũi tên MIL pooling biến các vector thể hiện thành một vector túi (thanh xanh), được một FCN ánh xạ thành đầu ra của túi. (c) Một mạng nhỏ tính các trọng số a1, a2 đến aK từ các vector thể hiện; các vector có trọng số được cộng lại thành vector túi, rồi một FCN ánh xạ nó thành đầu ra." width="640" loading="lazy">
<figcaption>Hình 1. Ba cách xây một mạng MIL sâu. (a) Mức thể hiện: phân loại từng thể hiện, rồi gộp các điểm số thể hiện. (b) Mức embedding: gộp các embedding của thể hiện thành một vector túi, rồi phân loại vector đó. (c) Dựa trên attention: gộp ở mức embedding với các trọng số a<sub>k</sub> do một mạng nhỏ tính từ từng embedding, nên phép gộp là một trung bình với các trọng số được học. "FC" và "FCN" trong hình là các lớp kết nối đầy đủ.
<span class="nb-credit">Nguồn: Ilse, Tomczak &amp; Welling (2018), <a href="https://arxiv.org/abs/1802.04712">Attention-based Deep Multiple Instance Learning</a>, Fig. 6.</span></figcaption>
</figure>

## Max pooling, mean pooling, và một thể hiện dương trong năm {#max-and-mean-pooling-and-one-positive-in-five-instances}
Lấy một túi gồm năm mảnh ảnh và gộp ở mức thể hiện. Mô hình đã cho mỗi mảnh một điểm số "chim", $$s = (0.1, 0.1, 0.1, 0.1, 0.9)$$: bốn mảnh là nền, một mảnh có chim.

- **Max pooling** lấy điểm số lớn nhất, $$0.9$$, nên túi là dương tính, đúng như giả định chuẩn. Nhưng kết quả chỉ phụ thuộc vào một mảnh này, nên một bước huấn luyện chỉ học từ mảnh này và bỏ qua bốn mảnh kia. Ở đầu quá trình huấn luyện, khi điểm số còn ngẫu nhiên, mảnh có điểm số lớn nhất thường không phải là con chim.
- **Mean pooling** cho $$(0.4 + 0.9)/5 = 0.26$$. Giờ mọi mảnh đều tham gia huấn luyện, nhưng một mảnh có chim hầu như không đáng kể giữa các mảnh khác. Trong một túi 1,000 mảnh có một con chim, trung bình là $$(999 \cdot 0.1 + 0.9)/1000 = 0.1008$$. Một túi không có con chim nào cho 0.1, gần như bằng nhau.

Cả hai quy tắc đều là trung bình với các trọng số cố định: max pooling cho một mảnh trọng số 1 và phần còn lại 0, còn mean pooling cho mọi mảnh cùng một trọng số. Phương pháp tiếp theo *học* các trọng số.

## Attention-based MIL {#attention-based-mil}
Attention-based MIL (ABMIL, Ilse, Tomczak và Welling, 2018) gộp bằng một trung bình có trọng số, trong đó các trọng số được học. Nó gồm ba bước:

1. **Chấm điểm từng thể hiện.** Một mạng nhỏ biến embedding $$h_k$$ của thể hiện $$k$$ thành một con số $$e_k$$. Điểm số cao hơn nghĩa là thể hiện đó quan trọng hơn với túi.
2. **Biến điểm số thành trọng số.** Một hàm [[Softmax]] trên mọi thể hiện của túi cho ra các trọng số $$a_k$$ dương và có tổng bằng 1.
3. **Lấy trung bình.** Vector của túi $$z$$ là trung bình của các embedding với những trọng số này.

$$
e_k = w^\top \tanh(V h_k), \qquad a_k = \frac{\exp(e_k)}{\sum_{j=1}^{K} \exp(e_j)}, \qquad z = \sum_{k=1}^{K} a_k h_k .
$$

Mạng chấm điểm có hai bộ trọng số được học. Ma trận $$V \in \mathbb{R}^{L \times d}$$ biến embedding $$h_k$$, gồm $$d$$ con số, thành $$L$$ con số (chẳng hạn 128). Hàm $$\tanh$$ ép mỗi số vào khoảng từ −1 đến 1. Sau đó vector $$w \in \mathbb{R}^L$$ kết hợp chúng thành một điểm số.

Một bộ phân loại biến $$z$$ thành xác suất túi là dương tính, $$\hat Y = \sigma(c^\top z + b)$$. Ở đây $$\sigma$$ là hàm sigmoid, không còn là hoán vị, còn $$c$$ và $$b$$ được học. Cả mô hình được huấn luyện bằng [[Cross-Entropy|cross-entropy]] nhị phân giữa $$\hat Y$$ và nhãn túi $$Y$$. Nhờ vậy $$V$$ và $$w$$ học được thể hiện nào quan trọng, dù không thể hiện nào có nhãn.

Cách này rất gần với [[Attention|attention]] trong Transformer. Ở đó, mỗi token có một query được so với key của mọi token. Ở đây chỉ có một query, là vector được học $$w$$. Các key là $$\tanh(V h_k)$$, và các value được lấy trung bình là các $$h_k$$.

Thứ tự của các thể hiện không quan trọng, vì $$z$$ là một tổng và mỗi $$e_k$$ chỉ được tính từ thể hiện $$k$$. Kết quả cũng có thể đến gần cả hai quy tắc cố định. Nếu mọi điểm số bằng nhau, mọi trọng số là $$1/K$$, và $$z$$ là trung bình. Nếu một điểm số vượt xa phần còn lại, trọng số của nó gần bằng 1, và $$z$$ gần như chính là thể hiện đó, như với max pooling.

**Quay lại năm mảnh ảnh.** Giả sử mạng chấm điểm cho $$e = (0, 0, 0, 0, 3)$$. Các giá trị mũ là 1, 1, 1, 1 và $$e^3 = 20.09$$, nên $$a_5 = e^3/(4 + e^3) = 20.09/24.09 = 0.834$$, và mỗi mảnh nền nhận 1/24.09 = 0.042, tổng cộng 0.166. Các mảnh có điểm số "chim" 0.9 và 0.1 như trước. Với bộ phân loại tuyến tính, ta được lấy trung bình trực tiếp các điểm số này, và điểm số sau khi gộp là $$0.834 \cdot 0.9 + 0.166 \cdot 0.1 = 0.767$$: gần với max, trong khi vẫn dùng đến mọi thể hiện.

**Cùng mảnh dương tính đó trong 1,000 mảnh.** Với cùng điểm số 3 so với 999 điểm số 0, $$a = 20.09 / (999 + 20.09) = 0.020$$, và điểm số sau khi gộp chỉ còn 0.020 · 0.9 + 0.980 · 0.1 = $$0.116$$. Vậy ở đây, một mảnh có chim cũng gần như biến mất giữa rất nhiều mảnh khác. Để chiếm một nửa trọng số, điểm số $$e_{\text{pos}}$$ của nó phải thỏa $$e^{e_{\text{pos}}} = 999$$, tức phải cao hơn các mảnh khác $$\ln 999 \approx 6.9$$. Nói chung khoảng cách này phải tăng theo cỡ $$\log K$$. Mạng có thể học được những khoảng cách như vậy, nhưng các túi lớn có rất ít thể hiện quan trọng thì khó học hơn.

### Các điểm attention học như thế nào {#how-the-attention-scores-learn}
Chỉ có túi được gán nhãn, vậy làm sao mô hình biết những thể hiện nào đáng được trọng số cao?

**Quay lại năm mảnh ảnh, lúc mới bắt đầu huấn luyện.** Mọi điểm số bằng nhau, nên mỗi mảnh có trọng số 0.2 và điểm số sau khi gộp là trung bình, 0.26. Túi này dương tính, nên loss giảm nếu điểm số sau khi gộp tăng. Điều gì xảy ra nếu ta tăng nhẹ điểm attention của một mảnh?

- Tăng cho mảnh có chim, ở mức 0.9. Nó cao hơn 0.26 hiện tại, nên thêm trọng số cho nó sẽ kéo điểm số sau khi gộp lên. Với một thay đổi nhỏ của điểm attention của nó, điểm số sau khi gộp thay đổi $$0.2 \cdot (0.9 - 0.26) = +0.128$$ lần thay đổi đó. Công thức cho điều này có ở bên dưới.
- Tăng cho một mảnh nền, ở mức 0.1. Nó thấp hơn 0.26, nên điểm số sau khi gộp giảm, với mức $$0.2 \cdot (0.1 - 0.26) = -0.032$$.

Vì vậy một bước huấn luyện làm tăng điểm attention của mảnh có chim và làm giảm điểm của các mảnh khác, dù không ai nói cho mô hình biết mảnh nào có con chim. Điều này xảy ra được vì các điểm số "chim" đã hơi khác nhau. Chúng được học cùng lúc, từ nhiều túi: những mảnh như mảnh này xuất hiện trong các túi dương tính mà không xuất hiện trong các túi âm tính.

**Trong trường hợp tổng quát**, lấy đạo hàm của $$z$$ theo một điểm số $$e_k$$. Dùng đạo hàm của softmax $$\partial a_j / \partial e_k = a_j (\delta_{jk} - a_k)$$, trong đó $$\delta_{jk}$$ bằng 1 nếu $$j = k$$ và bằng 0 nếu không:

$$
\frac{\partial z}{\partial e_k} = \sum_j a_j (\delta_{jk} - a_k)\, h_j = a_k h_k - a_k \sum_j a_j h_j = a_k\, (h_k - z) .
$$

Vậy tăng điểm số của thể hiện $$k$$ sẽ kéo $$z$$ về phía $$h_k$$. Nếu điều đó làm loss giảm, thể hiện này được tăng trọng số; nếu làm loss tăng, nó bị giảm trọng số. Một thể hiện gần như bằng trung bình $$z$$ thì thay đổi rất ít theo cả hai hướng. Thừa số $$a_k$$ còn cho thấy một điều nữa. Khác với max pooling, mọi thể hiện đều tham gia huấn luyện, nhưng một thể hiện có trọng số đã gần 0 thì chỉ học rất chậm.

### Biến thể gated {#the-gated-variant}
Với đầu vào nhỏ, $$\tanh$$ gần như là một đường thẳng; chẳng hạn $$\tanh(0.1) = 0.0997$$. Ilse và cộng sự nhận thấy khi đó mạng chấm điểm chỉ học được những quy tắc đơn giản, gần như tuyến tính. Phiên bản **gated** (có cổng) của họ thêm một nhánh thứ hai với trọng số riêng $$U \in \mathbb{R}^{L \times d}$$. Đầu ra của nhánh này đi qua hàm sigmoid (viết là sigm), nên nằm giữa 0 và 1. Dấu $$\odot$$ nghĩa là hai nhánh được nhân với nhau từng số một:

$$
e_k = w^\top \big( \tanh(V h_k) \odot \operatorname{sigm}(U h_k) \big) .
$$

Nhánh thứ hai hoạt động như một cái cổng. Ở chỗ nó gần 0, con số từ nhánh thứ nhất bị tắt đối với thể hiện này; ở chỗ nó gần 1, con số đó đi qua. Nhờ vậy mạng chấm điểm học được những quy tắc phức tạp hơn, và chi phí thêm chỉ là một ma trận $$U$$. Nhiều mô hình MIL sau này dùng gated attention.

### Trọng số attention dưới dạng heatmap {#attention-weights-as-a-heatmap}
Khi các thể hiện có vị trí (mảnh của một bức ảnh, phân đoạn của một video, câu của một văn bản), ta có thể tô màu mỗi vị trí theo trọng số $$a_k$$ của thể hiện ở đó. Ta được một heatmap (bản đồ nhiệt) cho thấy những phần nào được tính nhiều nhất, như ở Hình 3 bên dưới. Hình 2 cho thấy các trọng số của một túi đơn giản không có vị trí.

Trong một túi dương tính, các thể hiện có trọng số lớn nhất thường chính là những thể hiện cho thấy vật thể. Vậy mô hình chỉ ra được vật thể dù chỉ được huấn luyện bằng nhãn của cả túi. Nhưng hãy cẩn thận khi đọc một bản đồ như vậy. Trọng số lớn nghĩa là thể hiện đó ảnh hưởng nhiều đến $$z$$, chứ không có nghĩa nó là dương tính. Mô hình cũng có thể dùng phần nền cho nó biết một túi là *âm tính*, hoặc một vết đánh dấu trên ảnh tình cờ xuất hiện cùng với nhãn. Vì vậy trước hết hãy so heatmap với những phần do con người đánh dấu, trên các mẫu không dùng khi huấn luyện ([[Interpretability]]).

<figure class="nb-fig">
<img src="/assets/img/notebook/multiple-instance-learning-mnist-bag-attention.png" alt="Một túi gồm 13 ảnh chữ số MNIST xếp thành hai hàng: 1, 9, 6, 5, 4, 9, 5 và 7, 9, 2, 0, 5, 9, mỗi ảnh có trọng số attention in bên dưới. Bốn ảnh chữ số 9 được viền đỏ và có trọng số từ 0.23 đến 0.28; mọi chữ số khác có trọng số dưới 0.0001." width="520" loading="lazy">
<figcaption>Hình 2. Trọng số attention a<sub>k</sub> cho một túi ảnh MNIST (chữ số viết tay). Một túi là dương tính nếu nó chứa chữ số 9. Mô hình chỉ được huấn luyện bằng nhãn túi, vậy mà nó dồn gần như toàn bộ trọng số vào bốn chữ số 9 (ô đỏ), mỗi chữ số khoảng một phần tư, và gần như không đặt trọng số nào lên các chữ số khác.
<span class="nb-credit">Nguồn: Ilse, Tomczak &amp; Welling (2018), <a href="https://arxiv.org/abs/1802.04712">Attention-based Deep Multiple Instance Learning</a>, Fig. 4.</span></figcaption>
</figure>

## Vượt ra ngoài các thể hiện độc lập {#beyond-independent-instances}
ABMIL chấm điểm từng thể hiện một cách riêng lẻ. Vì vậy nó không dùng được quan hệ giữa các thể hiện, như "quả bóng ở cạnh chân cầu thủ", hay phần nào của video đến trước. Hai phương pháp ra đời sau, cả hai đều được phát triển đầu tiên cho ảnh tiêu bản toàn phần, thay đổi cách học các điểm số hoặc cho các thể hiện tương tác với nhau:

- **CLAM** (Lu và cộng sự, 2021) giữ attention pooling, nhưng có các trọng số attention riêng cho mỗi lớp. Nó còn tự gán nhãn cho một số thể hiện. Những thể hiện có trọng số lớn nhất được gán nhãn là ví dụ của lớp đó, những thể hiện có trọng số nhỏ nhất được gán nhãn là không thuộc lớp đó, và một bộ phân loại nhỏ học cách tách chúng. Nhờ vậy đặc trưng của từng thể hiện cũng được huấn luyện, chứ không chỉ $$z$$.
- **Các bộ tổng hợp dạng Transformer** như TransMIL chạy các lớp [[Transformer]] trên các embedding của thể hiện, để mỗi thể hiện lấy được thông tin từ mọi thể hiện khác trước khi gộp. Attention đầy đủ so mỗi thể hiện với mọi thể hiện khác. Với 46,000 thể hiện, đó là 46,000² ≈ 2.1 tỷ phép so sánh ở mỗi lớp. Vì vậy các mô hình này dùng attention xấp xỉ nhanh hơn, hoặc làm theo từng bước: trước hết kết hợp các mảnh trong mỗi vùng, rồi kết hợp các vùng của cả ảnh.

## Ứng dụng cho ảnh tiêu bản toàn phần {#application-to-whole-slide-images}
Một ứng dụng nổi tiếng của MIL là phân loại ảnh tiêu bản toàn phần (whole-slide image, WSI). Bác sĩ giải phẫu bệnh xem các lát mô mỏng dưới kính hiển vi để tìm những bệnh như ung thư, và các phiến kính (slide) ngày nay thường được quét thành ảnh. Ví dụ này cho thấy MIL hoạt động ra sao khi một túi có hàng chục nghìn thể hiện.

### Một nhãn cho một ảnh hàng tỷ điểm ảnh {#one-label-for-a-gigapixel-image}
Phiếu kết quả của một slide ghi "ung thư biểu mô xâm lấn, có", nghĩa là đã tìm thấy ung thư đang lan vào mô xung quanh nó. Đâu đó trên slide đó có thể có một vùng khối u rộng vài milimét, xung quanh là mô lành, mỡ và kính trống. Nhãn này đúng với *cả slide*; nó không cho biết phần nào là khối u. Các chuyên gia sẽ cần nhiều năm để vẽ chính xác đường viền khối u trên hàng nghìn slide. Nhưng nhãn cho cả slide thì đã có sẵn, vì bệnh nhân nào cũng có phiếu kết quả.

Ảnh này cũng quá lớn đối với một mạng nơ-ron. Quét ở độ phóng đại 40×, khoảng 0.25 µm mỗi điểm ảnh, một vùng mô 25 mm × 25 mm rộng 25,000 µm / 0.25 µm = 100,000 điểm ảnh và cao cũng bằng vậy. Đó là $$100{,}000 \times 100{,}000 = 10^{10}$$ điểm ảnh, tức 30 GB với 3 byte mỗi điểm ảnh cho đỏ, lục và lam. Một [[Vision Transformer]] cắt ảnh thành các mảnh 16×16 điểm ảnh, mỗi mảnh một token. Một ảnh 224×224 cho 14 · 14 = 196 token, nhưng slide này sẽ cho (100,000/16)² ≈ 39 triệu.

MIL giải quyết cả hai vấn đề: cắt slide thành các tile, xem nó là một túi tile với một nhãn, rồi học xem tile nào quan trọng. Giả định chuẩn hợp với một câu hỏi như "trên slide này có khối u nào không?", vì chỉ cần một tile có khối u là đủ. Nó không hợp khi câu trả lời phụ thuộc vào toàn bộ mô, chẳng hạn khối u ác tính đến mức nào hay thuộc loại nào. Khi đó phép pooling phải kết hợp nhiều tile.

### Từ slide thành túi {#from-slide-to-bag}
Cách làm thông thường có bốn bước. Bước chậm nhất, bước 2, chỉ chạy một lần.

1. **Phát hiện mô và cắt tile.** Tìm vùng có mô trên một phiên bản thu nhỏ của slide. Mô đã nhuộm có màu còn kính trống gần như trắng, nên thường chỉ cần đặt một ngưỡng cho độ đậm màu là đủ. Sau đó cắt vùng mô thành các tile không chồng lên nhau, thường là 224×224 hoặc 256×256 điểm ảnh ở 20× hoặc 40×. Ví dụ 25 mm × 25 mm ở trên cho $$(100{,}000/256)^2 \approx 152{,}600$$ tile ở 40×; nếu 30% diện tích là mô thì còn khoảng 46,000 tile.
2. **Trích xuất đặc trưng bằng một encoder đóng băng.** Mỗi tile đi qua một encoder ảnh đã pretrain, cho ra một embedding $$h_k \in \mathbb{R}^d$$. **Đóng băng** nghĩa là các trọng số của nó không được huấn luyện nữa. Các nghiên cứu ban đầu dùng một [[CNN|CNN]] huấn luyện trên ảnh thông thường (ImageNet), như ResNet-50 bỏ đi các lớp cuối. Ngày nay phần lớn người ta dùng các mô hình đã pretrain trên ảnh mô. Nhiều mô hình là [[Vision Transformer|ViT]] được huấn luyện bằng [[Self-Supervised Learning|self-supervised learning]] trên ít nhất 100 triệu tile chưa gán nhãn, như UNI, Virchow và Prov-GigaPath. Những mô hình khác, như CONCH, học từ ảnh mô kèm chú thích, theo kiểu [[CLIP]].
3. **Lưu cache.** Các embedding được tính một lần rồi lưu lại. Với $$d = 1024$$ con số mỗi tile và 2 byte mỗi số (định dạng fp16), 46,000 tile chiếm $$46{,}000 \cdot 1024 \cdot 2 \approx 94$$ triệu byte, tức 94 MB. Các điểm ảnh của cả slide là 30 GB.
4. **Tổng hợp và phân loại.** Một mạng MIL nhỏ huấn luyện được (ABMIL, CLAM hoặc một bộ tổng hợp dạng Transformer) gộp túi embedding thành một vector slide $$z$$ và dự đoán nhãn.

Vì sao phải đóng băng encoder? Vì huấn luyện nó sẽ tốn quá nhiều tính toán. Lấy ViT-L, một Vision Transformer lớn có khoảng 300 triệu tham số. Một tile 224×224 cho 197 token, gồm 196 mảnh và một token thêm cho cả tile. Với mỗi token, mỗi tham số được dùng trong khoảng một phép nhân và một phép cộng. Vậy một tile tốn khoảng $$2 \cdot 3 \times 10^8 \cdot 197 \approx 1.2 \times 10^{11}$$ phép tính, và một slide 46,000 tile tốn khoảng $$5 \times 10^{15}$$.

Làm việc này một lần cho mỗi slide thì được. Để huấn luyện encoder, ta sẽ phải làm lại ở mọi epoch cho hàng nghìn slide, và còn phải tính gradient. Các kết quả trung gian của 46,000 tile, vốn cần cho gradient, cũng không vừa bộ nhớ của một GPU.

Với các embedding đã lưu, chỉ còn mạng MIL nhỏ cần huấn luyện. Việc này chạy nhanh trên một GPU duy nhất, thường mỗi bước huấn luyện một túi. Nhược điểm là các embedding không được điều chỉnh cho bài toán. Nếu encoder bỏ sót điều gì quan trọng, mạng MIL không thể lấy lại được. Vì vậy việc chọn encoder đã pretrain rất quan trọng. Cách làm này cũng dùng được cho các túi lớn khác, chẳng hạn video dài.

<figure class="nb-fig">
<svg viewBox="0 0 640 262" width="640" role="img" aria-label="Ảnh tiêu bản toàn phần được cắt thành các tile, mã hóa bằng một encoder đóng băng, gộp bằng attention thành một vector slide để phân loại, với trọng số attention vẽ thành heatmap trên slide">
<text class="tb" x="15" y="22">slide → tile (túi)</text>
<text class="ts" x="15" y="38">K tile chứa mô, một nhãn</text>
<path class="fm" d="M43,70h13v13h-13zM57,70h13v13h-13zM71,70h13v13h-13zM85,70h13v13h-13zM99,70h13v13h-13zM113,70h13v13h-13zM29,84h13v13h-13zM43,84h13v13h-13zM57,84h13v13h-13zM71,84h13v13h-13zM85,84h13v13h-13zM99,84h13v13h-13zM113,84h13v13h-13zM127,84h13v13h-13zM15,98h13v13h-13zM29,98h13v13h-13zM43,98h13v13h-13zM57,98h13v13h-13zM71,98h13v13h-13zM85,98h13v13h-13zM99,98h13v13h-13zM113,98h13v13h-13zM127,98h13v13h-13zM141,98h13v13h-13zM15,112h13v13h-13zM29,112h13v13h-13zM43,112h13v13h-13zM57,112h13v13h-13zM71,112h13v13h-13zM85,112h13v13h-13zM99,112h13v13h-13zM113,112h13v13h-13zM127,112h13v13h-13zM141,112h13v13h-13zM29,126h13v13h-13zM43,126h13v13h-13zM57,126h13v13h-13zM71,126h13v13h-13zM85,126h13v13h-13zM99,126h13v13h-13zM113,126h13v13h-13zM127,126h13v13h-13zM43,140h13v13h-13zM57,140h13v13h-13zM71,140h13v13h-13zM85,140h13v13h-13zM99,140h13v13h-13zM113,140h13v13h-13z"/>
<rect class="fb" x="176" y="88" width="80" height="52" rx="6"/><rect class="c1" x="176" y="88" width="80" height="52" rx="6"/>
<text class="tb tc" x="216" y="110">encoder tile</text>
<text class="ts tc" x="216" y="126">đóng băng, 1 lần</text>
<line class="ax" x1="157" y1="114" x2="174" y2="114"/>
<polygon class="f1" points="174,114 166,118 166,110"/>
<rect class="f1" x="278" y="60" width="40" height="9" fill-opacity="0.45"/>
<rect class="f1" x="278" y="74" width="40" height="9" fill-opacity="0.45"/>
<rect class="f1" x="278" y="88" width="40" height="9" fill-opacity="0.45"/>
<rect class="f1" x="278" y="102" width="40" height="9" fill-opacity="0.45"/>
<rect class="f1" x="278" y="116" width="40" height="9" fill-opacity="0.45"/>
<rect class="f1" x="278" y="130" width="40" height="9" fill-opacity="0.45"/>
<rect class="f1" x="278" y="144" width="40" height="9" fill-opacity="0.45"/>
<rect class="f1" x="278" y="158" width="40" height="9" fill-opacity="0.45"/>
<text class="ts tc" x="298" y="192">h₁ … h_K</text>
<text class="ts tc" x="298" y="206">đặc trưng đã cache</text>
<line class="ax" x1="256" y1="114" x2="274" y2="114"/>
<polygon class="f1" points="274,114 266,118 266,110"/>
<rect class="fb" x="338" y="88" width="96" height="52" rx="6"/><rect class="c2" x="338" y="88" width="96" height="52" rx="6"/>
<text class="tb tc" x="386" y="110">attention</text>
<text class="ts tc" x="386" y="126">softmax trên tile</text>
<line class="ax" x1="320" y1="114" x2="336" y2="114"/>
<polygon class="f1" points="336,114 328,118 328,110"/>
<rect class="fb" x="458" y="26" width="74" height="44" rx="6"/><rect class="c3" x="458" y="26" width="74" height="44" rx="6"/>
<text class="tb tc" x="495" y="44">z = Σ aₖhₖ</text>
<text class="ts tc" x="495" y="60">vector slide</text>
<rect class="fb" x="556" y="26" width="78" height="44" rx="6"/><rect class="c3" x="556" y="26" width="78" height="44" rx="6"/>
<text class="tb tc" x="595" y="44">phân loại</text>
<text class="ts tc" x="595" y="60">P(slide +)</text>
<path class="ax" d="M386,88 Q386,48 456,48"/>
<polygon class="f1" points="456,48 448,52 448,44"/>
<line class="ax" x1="532" y1="48" x2="554" y2="48"/>
<polygon class="f1" points="554,48 546,52 546,44"/>
<path class="f2" fill-opacity="0.16" d="M514,136h13v13h-13zM528,136h13v13h-13zM542,136h13v13h-13zM556,136h13v13h-13zM570,136h13v13h-13zM584,136h13v13h-13zM500,150h13v13h-13zM514,150h13v13h-13zM528,150h13v13h-13zM542,150h13v13h-13zM598,150h13v13h-13zM486,164h13v13h-13zM500,164h13v13h-13zM514,164h13v13h-13zM528,164h13v13h-13zM542,164h13v13h-13zM598,164h13v13h-13zM612,164h13v13h-13zM486,178h13v13h-13zM500,178h13v13h-13zM514,178h13v13h-13zM528,178h13v13h-13zM542,178h13v13h-13zM556,178h13v13h-13zM584,178h13v13h-13zM598,178h13v13h-13zM612,178h13v13h-13zM500,192h13v13h-13zM514,192h13v13h-13zM528,192h13v13h-13zM542,192h13v13h-13zM556,192h13v13h-13zM570,192h13v13h-13zM584,192h13v13h-13zM598,192h13v13h-13zM514,206h13v13h-13zM528,206h13v13h-13zM542,206h13v13h-13zM556,206h13v13h-13zM570,206h13v13h-13zM584,206h13v13h-13z"/>
<path class="f2" fill-opacity="0.31" d="M556,150h13v13h-13zM556,164h13v13h-13zM570,178h13v13h-13z"/>
<path class="f2" fill-opacity="0.46" d="M584,150h13v13h-13zM584,164h13v13h-13z"/>
<path class="f2" fill-opacity="0.77" d="M570,150h13v13h-13z"/>
<path class="f2" fill-opacity="0.92" d="M570,164h13v13h-13z"/>
<line class="ax" x1="434" y1="128" x2="482" y2="150"/>
<polygon class="f1" points="482,150 473.1,150.3 476.4,143"/>
<text class="ts" x="486" y="250">trọng số aₖ vẽ trên slide</text>
</svg>
<figcaption>Hình 3. Attention-based MIL trên một ảnh tiêu bản toàn phần. Các tile chứa mô tạo thành túi; một encoder đóng băng biến mỗi tile thành một vector đặc trưng, chỉ một lần; một mô-đun attention chấm điểm từng tile, gộp các đặc trưng thành một vector slide z với trọng số softmax, và một bộ phân loại dự đoán nhãn của slide. Chính các trọng số đó, khi vẽ thành màu trên các tile, cho thấy những tile nào được tính nhiều nhất (chấm đậm ở đây là giả định).</figcaption>
</figure>

### Ứng dụng và đánh giá {#uses-and-evaluation}
Vì nhãn đến từ các phiếu kết quả có sẵn, những mô hình như vậy huấn luyện được trên hàng nghìn slide mà không cần vẽ đường viền nào. Chúng được dùng để tìm khối u, cho biết khối u thuộc loại nào và ác tính đến mức nào, dự đoán những thay đổi trong gene của khối u từ vẻ ngoài của mô, và dự đoán bệnh nhân sống được bao lâu. Với thời gian sống, cross-entropy được thay bằng một loss dành cho thời gian tới một sự kiện.

Cho đến giờ chỉ có encoder tile được pretrain. **Các foundation model mức slide** (mô hình nền tảng) còn pretrain cả mạng MIL, trên rất nhiều slide chưa gán nhãn, để $$z$$ hữu ích cho nhiều bài toán. Vector $$z$$ cũng có thể được biến thành vài token và đưa cho một mô hình ngôn ngữ, mô hình này sau đó viết báo cáo hoặc trả lời câu hỏi về slide ([[Vision-Language Models]]).

Có ba điều quan trọng khi đo xem một mô hình MIL tốt đến đâu:

- **Thước đo.** Thường một lớp phổ biến hơn nhiều so với lớp kia. Nếu 95% số túi là âm tính, một mô hình luôn nói "âm tính" có accuracy 95%. Vì vậy hãy báo cáo thêm balanced accuracy, trung bình các accuracy của hai lớp (ở đây là 50%), và AUC, xác suất một túi dương tính nhận điểm cao hơn một túi âm tính ([[Evaluation Metrics]]). Hãy kèm khoảng tin cậy, vì chỉ với vài trăm túi test, các con số này còn bất định.
- **Chia theo nguồn gốc của túi.** Một bệnh nhân thường có nhiều slide (và mỗi slide có hàng nghìn tile), cũng như một người dùng tải lên nhiều ảnh hay một camera ghi nhiều đoạn video. Hãy chia tập huấn luyện, validation và test theo nguồn gốc đó (ở đây là **theo bệnh nhân**), không bao giờ chia theo tile hay theo slide; nếu không, tập test sẽ chứa những ảnh gần giống hệt ảnh huấn luyện, và accuracy đo được sẽ quá cao ([[Train, Validation and Test Sets]]). Điều này cũng đúng với các fold của cross-validation.
- **Ảnh hưởng của cơ sở và thiết bị.** Màu nhuộm, máy quét và cách chuẩn bị mô khác nhau giữa các phòng xét nghiệm. Giả sử phần lớn slide dương tính đến từ một bệnh viện. Khi đó mô hình có thể học cách nhận ra màu sắc của bệnh viện đó chứ không phải căn bệnh ([[Distribution Shift]]). Hãy kiểm tra trên một tập bên ngoài từ cơ sở khác, chứ không chỉ trên một phần chia ngẫu nhiên của dữ liệu huấn luyện.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một túi có điểm của các thể hiện là $$s = (0.2, 0.2, 0.8)$$ và logit attention là $$e = (0, 0, \ln 4)$$. Hãy tính điểm sau max pooling, mean pooling và attention pooling (với đầu phân loại tuyến tính).</summary>

Max cho $$0.8$$, mean cho $$1.2/3 = 0.4$$. Để có trọng số attention, lấy hàm mũ của $$e$$: hai lần $$e^0 = 1$$ và $$e^{\ln 4} = 4$$. Chia cho tổng 6 được các trọng số, nên $$a = (1/6, 1/6, 2/3)$$, và điểm sau attention pooling là $$0.2/6 + 0.2/6 + 0.8 \cdot 2/3 = 0.067 + 0.533 = 0.6$$: nằm giữa mean và max, gần max hơn.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao hàm ở mức túi phải cho cùng kết quả khi ta xáo trộn các thể hiện, và vì sao attention pooling thỏa điều đó?</summary>

Các thể hiện trong túi không có thứ tự tự nhiên: đọc các patch của ảnh theo hàng hay theo cột thì dự đoán cũng không được đổi. Attention pooling là một tổng $$\sum_k a_k h_k$$, và mỗi điểm $$e_k$$ chỉ phụ thuộc vào embedding của chính thể hiện đó, nên xáo trộn các thể hiện chỉ đổi chỗ các số hạng trong tổng mà thôi (xem [Pooling không được phụ thuộc thứ tự](#pooling-must-ignore-order)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình ABMIL dồn attention cao vào vài thể hiện của một túi. Có thể kết luận các thể hiện đó là dương không?</summary>

Không. Attention cao nghĩa là thể hiện đó ảnh hưởng nhiều đến vector $$z$$, chứ không có nghĩa nó là dương. Mô hình có thể dùng phần nền cho nó biết túi là âm, hoặc một vết đánh dấu tình cờ xuất hiện cùng với nhãn. Trước hết hãy so các trọng số với những thể hiện đã được con người gán nhãn, trên các túi không dùng khi huấn luyện (xem [Trọng số attention dưới dạng heatmap](#attention-weights-as-a-heatmap)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong một túi có 101 thể hiện, 100 thể hiện có điểm attention bằng 0. Thể hiện mang thông tin duy nhất cần điểm bao nhiêu để nhận một nửa trọng số, và so với túi 5 thể hiện thì sao?</summary>

Mỗi thể hiện trong 100 thể hiện kia có $$e^0 = 1$$, tổng cộng 100. Để nhận một nửa trọng số, thể hiện mang thông tin cần bằng tất cả chúng cộng lại: $$e^{e_{\text{pos}}} = 100$$, tức $$e_{\text{pos}} = \ln 100 \approx 4.6$$. Với túi 5 thể hiện, điều kiện tương tự là $$e^{e_{\text{pos}}} = 4$$, chỉ cần chênh $$\ln 4 \approx 1.4$$. Khoảng chênh cần có tăng theo $$\log K$$, nên túi lớn mà ít thể hiện mang thông tin sẽ khó học hơn.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn huấn luyện MIL trên các đoạn video được gán nhãn theo sự kiện, mỗi camera có nhiều đoạn. Nên chia tập huấn luyện và tập test thế nào?</summary>

Chia theo camera, tức theo nguồn gốc của túi, chứ không chia theo đoạn video hay theo phân đoạn. Các đoạn từ cùng một camera có chung khung nền và ánh sáng. Nếu chia ngẫu nhiên, tập test sẽ chứa những đoạn trông gần giống hệt các đoạn huấn luyện, và điểm test sẽ quá cao ([[Train, Validation and Test Sets]]). Các fold của cross-validation cũng phải chia theo nhóm như vậy.

</details>

## Tìm hiểu thêm {#learn-more}
- Dietterich, Lathrop and Lozano-Pérez, "Solving the multiple instance problem with axis-parallel rectangles" (Artificial Intelligence, 1997): cách phát biểu MIL ban đầu, cho bài toán dự đoán hoạt tính thuốc.
- [Ilse, Tomczak and Welling, Attention-based Deep Multiple Instance Learning](https://arxiv.org/abs/1802.04712): cách phát biểu MIL, pooling bất biến với hoán vị, và các toán tử attention và gated attention.
- [Chen et al., SimCLR](https://arxiv.org/abs/2002.05709): loại công thức self-supervised được dùng để pretrain encoder cho thể hiện, chẳng hạn encoder tile cho ảnh tiêu bản toàn phần, trên dữ liệu chưa gán nhãn.
- [Dive into Deep Learning](https://d2l.ai/): mục "Queries, Keys, and Values" trong chương Attention, giải thích attention như một trung bình có trọng số được học.
