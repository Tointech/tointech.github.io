---
title: Multiple Instance Learning
subtitle: "Học đa thể hiện"
updated: 2027-01-01
order: 6
tags: [weak-supervision, vision]
aliases: [MIL, Whole-Slide Images]
---
> **Vì sao quan trọng?** Nhiều nhãn mô tả cả một tập hợp chứ không mô tả từng phần của nó: một phân tử có hoạt tính nếu một trong các hình dạng của nó gắn được vào đích, một bức ảnh được gắn thẻ "có chim" mà không nói con chim ở đâu, một video giám sát bị đánh dấu vì một sự kiện chỉ kéo dài vài giây, một ảnh quét y khoa hàng tỷ điểm ảnh chỉ mang một chẩn đoán. Multiple instance learning (MIL, học đa thể hiện) xem mỗi mẫu như vậy là một *túi (bag)* gồm nhiều *thể hiện (instance)* với một nhãn chung cho cả túi, và học xem thể hiện nào thực sự quan trọng. Đây là cách chuẩn để huấn luyện với nhãn thô khi gán nhãn cho từng phần quá tốn kém, và cũng là cách thường dùng khi đầu vào quá lớn để xử lý trọn vẹn một lần.

**Cần biết trước:** [[Attention]] · [[Vision Transformer]] · [[Contrastive Learning]] · [[CLIP]] · [[Vision-Language Models]] · [[Self-Supervised Learning]] · [[Weak Supervision]] · [[Evaluation Metrics]] · [[Train, Validation and Test Sets]]<br>**Đọc tiếp:** [[Systems]] · [[Distribution Shift]] · [[Interpretability]]
{: .nb-path}

## Một nhãn cho nhiều phần {#one-label-for-many-parts}
Supervised learning (học có giám sát) thường giả định mỗi đầu vào có một nhãn. Nhưng nhiều khi nhãn ta có được lại thô hơn đầu vào mà ta muốn học:

- **Hoạt tính thuốc.** MIL bắt đầu từ đây (Dietterich, Lathrop và Lozano-Pérez, 1997). Một phân tử linh động và có thể mang nhiều hình dạng 3D (cấu dạng). Nó có hoạt tính, chẳng hạn có mùi xạ hương, nếu ít nhất một trong các hình dạng của nó gắn được vào đích, nhưng phòng thí nghiệm chỉ đo được cả phân tử, không bao giờ đo được từng hình dạng riêng lẻ.
- **Ảnh với nhãn yếu.** Một bức ảnh gắn thẻ "chim" hay "bãi biển" không cho biết vùng nào chứa con chim. Xem bức ảnh như một túi các vùng hay các mảnh (patch) giúp mô hình học cách phân loại, thậm chí học cả cách định vị vật thể, chỉ từ thẻ gắn cho cả ảnh.
- **Video.** Một sự kiện bất thường hay một hành động thường chỉ chiếm vài giây trong một đoạn video dài, trong khi nhãn thuộc về cả đoạn video. Đoạn video là một túi gồm các phân đoạn ngắn.
- **Văn bản.** Một bài đánh giá là một túi các câu, và điểm đánh giá có thể chỉ phụ thuộc vào một câu trong đó. Trong bài toán trích xuất quan hệ (relation extraction) với distant supervision, mọi câu nhắc đến cùng một cặp thực thể tạo thành một túi, và ta giả định ít nhất một câu trong đó thể hiện quan hệ cần tìm.
- **Ảnh y khoa.** Một ảnh chụp CT là một túi các lát cắt, và một ảnh tiêu bản toàn phần (whole-slide image) của một lát mô, một ảnh quét hàng tỷ điểm ảnh, quá lớn để bất kỳ mạng nơ-ron nào nhìn được trong một lần, là một túi gồm hàng nghìn mảnh ảnh nhỏ (tile). Chẩn đoán thuộc về cả ảnh quét.

Trong mỗi trường hợp, gán nhãn cho từng phần sẽ rất tốn kém hoặc không thể làm được, trong khi nhãn thô thì đã có sẵn. **Multiple instance learning** (MIL) học trực tiếp từ những nhãn đó: nó dự đoán nhãn của túi và, trong quá trình ấy, tự phát hiện ra thể hiện nào mang bằng chứng. Khi túi là một ảnh khổng lồ, MIL còn giải quyết thêm một bài toán thứ hai: nó cho phép mạng nơ-ron xử lý đầu vào từng phần một.

## Túi và thể hiện {#bags-and-instances}
Trong MIL, một mẫu huấn luyện là một túi $$X = \{x_1, \dots, x_K\}$$ gồm các thể hiện, với một nhãn $$Y$$. Mỗi thể hiện có nhãn riêng $$y_k$$, nhưng nhãn này không bao giờ được quan sát. Số thể hiện $$K$$ thay đổi từ túi này sang túi khác, và các thể hiện không có thứ tự.

**Giả định MIL chuẩn** (xuất phát từ bài toán dự đoán hoạt tính thuốc) liên kết hai loại nhãn này trong trường hợp nhị phân:

$$
Y = \begin{cases} 1 & \text{if } \exists\, k : y_k = 1 \\ 0 & \text{otherwise} \end{cases} \qquad\text{i.e.}\qquad Y = \max_k y_k .
$$

Một phân tử có hoạt tính nếu ít nhất một cấu dạng gắn được; một bức ảnh có chim nếu ít nhất một mảnh có hình con chim; một túi âm tính chỉ chứa các thể hiện âm tính. Giả định này hợp với các bài toán phát hiện. Nhưng nhiều câu hỏi ở mức túi không hợp với nó: loại cảnh của một bức ảnh phụ thuộc vào sự pha trộn các vùng của nó, điểm đánh giá phụ thuộc vào nhiều câu cùng lúc, cấp độ của một khối u phụ thuộc vào sự pha trộn các kiểu mô. Những trường hợp đó cần cách gộp (pooling) có thể cân nhắc bằng chứng từ nhiều thể hiện, chứ không chỉ tìm ra một thể hiện, và đó là một lý do khiến pooling được học đã thay thế các quy tắc cố định.

## Pooling không được phụ thuộc thứ tự {#pooling-must-ignore-order}
Các thể hiện không có thứ tự tự nhiên: đọc các mảnh của một bức ảnh từ trái sang phải hay từ trên xuống dưới đều phải cho cùng một dự đoán. Vì vậy hàm ở mức túi phải **bất biến với hoán vị (permutation invariant)**: $$S(x_1, \dots, x_K) = S(x_{\sigma(1)}, \dots, x_{\sigma(K)})$$ với mọi hoán vị $$\sigma$$. Một kết quả về hàm trên tập hợp (Zaheer và cộng sự, 2017, "Deep Sets"; Ilse và cộng sự dùng nó để đặt nền cho MIL) nói rằng, với những điều kiện khá nhẹ, các hàm như vậy có thể viết thành

$$
S(X) = g\Big( \sum_{k=1}^{K} f(x_k) \Big) ,
$$

trong đó $$f$$ áp dụng cho từng thể hiện, tiếp theo là một phép gộp đối xứng (tổng, hoặc tương tự là trung bình hay max), và $$g$$ áp dụng cho kết quả đã gộp. Mạng MIL có đúng hình dạng này: $$f$$ là encoder cho thể hiện (có thể thêm một lớp nhỏ huấn luyện được), $$g$$ là bộ phân loại, và câu hỏi thiết kế là phép pooling ở giữa.

Có hai chỗ để gộp. MIL **mức thể hiện (instance-level)** phân loại từng thể hiện rồi gộp các điểm số của thể hiện. MIL **mức embedding (embedding-level)** gộp các embedding $$h_k = f(x_k)$$ thành một vector túi $$z$$ rồi phân loại $$z$$. Với bộ phân loại tuyến tính, hai cách này trùng nhau khi dùng trung bình có trọng số, vì $$c^\top \sum_k a_k h_k = \sum_k a_k\, (c^\top h_k)$$; với bộ phân loại phi tuyến, cách gộp embedding linh hoạt hơn.

Hình 1 đặt hai cách này cạnh attention pooling ở phần tiếp theo.

<figure class="nb-fig">
<img src="/assets/img/notebook/multiple-instance-learning-pooling-architectures.png" alt="Ba hàng sơ đồ mạng, mỗi hàng bắt đầu từ một chồng ảnh thể hiện đi qua các lớp CNN và kết nối đầy đủ để ra một vector đặc trưng cho mỗi thể hiện. (a) Một FCN nữa cho ra một điểm số cho mỗi thể hiện (ô vuông đỏ), và một mũi tên MIL pooling biến chúng thành một đầu ra duy nhất cho túi. (b) Một mũi tên MIL pooling biến các vector thể hiện thành một vector túi (thanh xanh), được một FCN ánh xạ thành đầu ra của túi. (c) Một mạng nhỏ tính các trọng số a1, a2 đến aK từ các vector thể hiện; các vector có trọng số được cộng lại thành vector túi, rồi một FCN ánh xạ nó thành đầu ra." width="640" loading="lazy">
<figcaption>Hình 1. Ba cách xây một mạng MIL sâu. (a) Mức thể hiện: phân loại từng thể hiện, rồi gộp các điểm số thể hiện. (b) Mức embedding: gộp các embedding của thể hiện thành một vector túi, rồi phân loại vector đó. (c) Dựa trên attention: gộp ở mức embedding với các trọng số a<sub>k</sub> do một mạng nhỏ tính từ từng embedding, nên phép gộp là một trung bình có trọng số được học.
<span class="nb-credit">Nguồn: Ilse, Tomczak &amp; Welling (2018), <a href="https://arxiv.org/abs/1802.04712">Attention-based Deep Multiple Instance Learning</a>, Fig. 6.</span></figcaption>
</figure>

## Max pooling, mean pooling, và một thể hiện dương trong năm {#max-and-mean-pooling-and-one-positive-in-five-instances}
Lấy một túi gồm năm mảnh ảnh có điểm số "chim" (ở mức thể hiện) là $$s = (0.1, 0.1, 0.1, 0.1, 0.9)$$: bốn mảnh nền, một mảnh có chim.

- **Max pooling** cho $$0.9$$: dương tính, khớp với giả định chuẩn. Nhưng gradient của phép max chỉ chảy qua thể hiện đạt giá trị lớn nhất. Mỗi bước chỉ huấn luyện trên một thể hiện của mỗi túi, và ở đầu quá trình huấn luyện, khi điểm số còn ngẫu nhiên, thể hiện đó thường là thể hiện sai.
- **Mean pooling** cho $$(0.4 + 0.9)/5 = 0.26$$. Mọi thể hiện đều nhận được gradient, nhưng một vật thể nhỏ bị pha loãng. Trong một túi thực tế gồm 1,000 mảnh với chỉ một mảnh dương tính, trung bình là $$(999 \cdot 0.1 + 0.9)/1000 = 0.1008$$, gần như bằng 0.1 của một túi toàn âm tính.

Không quy tắc cố định nào đúng cho mọi bài toán. Cách khắc phục là *học* các trọng số.

## Attention-based MIL {#attention-based-mil}
Attention-based MIL (ABMIL, Ilse, Tomczak và Welling, 2018) gộp bằng một trung bình có trọng số, trong đó các trọng số được học. Nó gồm ba bước:

1. **Chấm điểm từng thể hiện.** Một mạng nhỏ biến embedding $$h_k$$ của thể hiện $$k$$ thành một con số $$e_k$$. Điểm số cao hơn nghĩa là thể hiện đó quan trọng hơn với túi.
2. **Biến điểm số thành trọng số.** Một hàm [[Softmax]] trên mọi thể hiện của túi cho ra các trọng số $$a_k$$ dương và có tổng bằng 1.
3. **Lấy trung bình.** Vector của túi $$z$$ là trung bình của các embedding với những trọng số này.

$$
e_k = w^\top \tanh(V h_k), \qquad a_k = \frac{\exp(e_k)}{\sum_{j=1}^{K} \exp(e_j)}, \qquad z = \sum_{k=1}^{K} a_k h_k .
$$

Trong mạng chấm điểm, $$V \in \mathbb{R}^{L \times d}$$ ánh xạ embedding $$h_k \in \mathbb{R}^d$$ sang $$L$$ đơn vị ẩn (chẳng hạn 128), và $$w \in \mathbb{R}^L$$ kết hợp chúng thành điểm số. Thường có thêm một lớp tuyến tính huấn luyện được ở trước để giảm $$d$$. Một bộ phân loại trên $$z$$ cho xác suất của túi $$\hat Y = \sigma(c^\top z + b)$$. Tất cả được huấn luyện bằng [[Cross-Entropy|cross-entropy]] nhị phân trên nhãn túi, nên $$V$$ và $$w$$ học được thể hiện nào quan trọng mà không cần nhãn của từng thể hiện.

Đây chính là [[Attention|attention]] của Transformer rút gọn còn một query duy nhất là $$w$$ (được học), với key là $$\tanh(V h_k)$$ và value là $$h_k$$.

Phép pooling này bất biến với hoán vị: nó là một tổng trên các thể hiện, và mỗi điểm số chỉ phụ thuộc vào nội dung của chính thể hiện đó. Nó cũng nằm giữa hai quy tắc cố định. Điểm số bằng nhau thì cho ra trung bình; một điểm số vượt xa phần còn lại thì tiến gần tới max.

**Quay lại năm mảnh ảnh.** Giả sử bộ chấm điểm đã học được $$e = (0, 0, 0, 0, 3)$$. Khi đó $$a_5 = e^3/(4 + e^3) = 20.09/24.09 = 0.834$$ và mỗi mảnh nền nhận 0.042. Với bộ phân loại tuyến tính, điểm số sau khi gộp là $$0.834 \cdot 0.9 + 0.166 \cdot 0.1 = 0.767$$: gần với max, trong khi vẫn dùng đến mọi thể hiện.

**Cùng mảnh dương tính đó trong 1,000 mảnh.** Với cùng điểm số 3 so với 999 điểm số 0, $$a = 20.09 / (999 + 20.09) = 0.020$$, và điểm số sau khi gộp chỉ còn $$0.116$$. Chuẩn hóa softmax cũng gây pha loãng, trừ khi khoảng cách điểm số tăng theo kích thước túi: để mảnh dương tính chiếm một nửa trọng số, nó cần $$e^{e_{\text{pos}}} = 999$$, tức một khoảng cách $$\ln 999 \approx 6.9$$. Khoảng cách điểm số phải tăng theo cỡ $$\log K$$. Mạng có thể học được điều này, nhưng đó là lý do kích thước túi và tỉ lệ thể hiện mang thông tin lại quan trọng trong thực tế.

### Các điểm attention học như thế nào {#how-the-attention-scores-learn}
Chỉ có túi được gán nhãn, vậy làm sao mô hình biết những thể hiện nào đáng được trọng số cao?

**Quay lại năm mảnh ảnh, lúc mới bắt đầu huấn luyện.** Mọi điểm số bằng nhau, nên mỗi mảnh có trọng số 0.2 và điểm số sau khi gộp là trung bình, 0.26. Túi này dương tính, nên loss giảm nếu điểm số sau khi gộp tăng. Điều gì xảy ra nếu ta tăng nhẹ điểm attention của một mảnh?

- Tăng cho mảnh có chim, ở mức 0.9. Nó cao hơn 0.26 hiện tại, nên thêm trọng số cho nó sẽ kéo điểm số sau khi gộp lên. Cứ mỗi đơn vị điểm attention của nó, điểm số sau khi gộp thay đổi $$0.2 \cdot (0.9 - 0.26) = +0.128$$.
- Tăng cho một mảnh nền, ở mức 0.1. Nó thấp hơn 0.26, nên điểm số sau khi gộp giảm, với mức $$0.2 \cdot (0.1 - 0.26) = -0.032$$.

Vì vậy gradient làm tăng điểm attention của mảnh có chim và làm giảm điểm của các mảnh khác, dù không ai nói cho mô hình biết mảnh nào có con chim.

**Trong trường hợp tổng quát**, lấy đạo hàm của $$z$$ theo một điểm số $$e_k$$. Dùng đạo hàm của softmax $$\partial a_j / \partial e_k = a_j (\delta_{jk} - a_k)$$, trong đó $$\delta_{jk}$$ bằng 1 nếu $$j = k$$ và bằng 0 nếu không:

$$
\frac{\partial z}{\partial e_k} = \sum_j a_j (\delta_{jk} - a_k)\, h_j = a_k h_k - a_k \sum_j a_j h_j = a_k\, (h_k - z) .
$$

Tăng điểm số của thể hiện $$k$$ sẽ kéo $$z$$ về phía $$h_k$$. Những thể hiện khác với trung bình hiện tại theo một hướng có ích sẽ được tăng trọng số; những thể hiện trông giống mức trung bình thì nhận được rất ít tín hiệu. Khác với max pooling, mọi thể hiện đều nhận được một phần gradient, tỉ lệ với trọng số hiện tại của nó.

### Biến thể gated {#the-gated-variant}
Ilse và cộng sự nhận thấy $$\tanh$$ gần như tuyến tính khi đầu vào nhỏ, điều này có thể hạn chế độ phức tạp của hàm chấm điểm mà một lớp duy nhất học được. Phiên bản **gated** (có cổng) nhân từng phần tử với một cổng sigmoid có trọng số riêng $$U \in \mathbb{R}^{L \times d}$$:

$$
e_k = w^\top \big( \tanh(V h_k) \odot \operatorname{sigm}(U h_k) \big) .
$$

Cổng cho phép mỗi đơn vị ẩn tự bật hoặc tắt tùy theo thể hiện, và tích của hai nhánh tạo ra một hàm phi tuyến phong phú hơn mà gần như không tốn thêm chi phí. Gated attention là lựa chọn mặc định trong nhiều mô hình MIL sau này.

### Trọng số attention dưới dạng heatmap {#attention-weights-as-a-heatmap}
Khi các thể hiện có vị trí (mảnh của một bức ảnh, phân đoạn của một video, câu của một văn bản), tô mỗi trọng số $$a_k$$ trở lại đúng vị trí của thể hiện tương ứng sẽ cho một heatmap (bản đồ nhiệt) về những chỗ mô hình đã nhìn vào, như ở Hình 3 bên dưới. Hình 2 cho thấy các trọng số trên một túi đơn giản không hề có vị trí. Trên các túi dương tính trong bài toán phát hiện, những điểm nóng thường trùng với vật thể, khiến ABMIL trở thành một bộ định vị vật thể học bằng weak supervision: nó học được phần nào về nhãn của thể hiện chỉ từ nhãn của túi. Có hai điều cần thận trọng. Attention cao nghĩa là "thể hiện này đã ảnh hưởng đến vector sau khi gộp", chứ không phải "thể hiện này dương tính": mô hình có thể chú ý vào phần nền vì nó giúp quyết định một túi là *âm tính*, hoặc vào những artefact (nhiễu ảnh) có tương quan với nhãn. Và attention không phải là một lời giải thích đáng tin cậy sẵn; hãy đối chiếu heatmap với annotation (vùng do chuyên gia đánh dấu) trên một tập held-out trước khi gán ý nghĩa cho nó ([[Interpretability]]).

<figure class="nb-fig">
<img src="/assets/img/notebook/multiple-instance-learning-mnist-bag-attention.png" alt="Một túi gồm 13 ảnh chữ số MNIST xếp thành hai hàng: 1, 9, 6, 5, 4, 9, 5 và 7, 9, 2, 0, 5, 9, mỗi ảnh có trọng số attention in bên dưới. Bốn ảnh chữ số 9 được viền đỏ và có trọng số từ 0.23 đến 0.28; mọi chữ số khác có trọng số dưới 0.0001." width="520" loading="lazy">
<figcaption>Hình 2. Trọng số attention a<sub>k</sub> cho một túi chữ số MNIST, với nhãn dương tính nếu túi chứa chữ số 9. Mô hình chỉ được huấn luyện bằng nhãn túi, vậy mà nó dồn gần như toàn bộ trọng số vào bốn chữ số 9 (ô đỏ), mỗi chữ số khoảng một phần tư, và gần như không đặt trọng số nào lên các chữ số khác.
<span class="nb-credit">Nguồn: Ilse, Tomczak &amp; Welling (2018), <a href="https://arxiv.org/abs/1802.04712">Attention-based Deep Multiple Instance Learning</a>, Fig. 4.</span></figcaption>
</figure>

## Vượt ra ngoài các thể hiện độc lập {#beyond-independent-instances}
ABMIL chấm điểm từng thể hiện một cách riêng lẻ: nó không biểu diễn được những quan hệ như "quả bóng ở cạnh chân cầu thủ" hay cách sắp xếp các phần theo không gian hoặc thời gian. Các bộ tổng hợp (aggregator) ra đời sau, nhiều bộ trong số đó được phát triển đầu tiên cho ảnh tiêu bản toàn phần, bổ sung các tương tác này:

- **CLAM** (Lu và cộng sự, 2021) giữ attention pooling, dùng một nhánh attention cho mỗi lớp, và thêm một loss phân cụm ở mức thể hiện, đẩy những thể hiện được chú ý nhiều nhất và ít nhất về phía các nhãn giả, giúp đặc trưng của thể hiện được giám sát trực tiếp hơn.
- **Các bộ tổng hợp dạng Transformer** như TransMIL chạy các lớp [[Transformer]] trên các embedding của thể hiện, để các thể hiện có thể chú ý đến nhau trước khi gộp. Với hàng chục nghìn thể hiện, self-attention đầy đủ rất tốn kém (bậc hai theo $$K$$), nên các mô hình này dùng các phép xấp xỉ attention hiệu quả, gom nhóm theo vùng, hoặc cấu trúc phân cấp (từ mảnh lên vùng lên toàn bộ ảnh).

## Ứng dụng cho ảnh tiêu bản toàn phần {#application-to-whole-slide-images}
Ứng dụng hiện đại nổi tiếng nhất của MIL là phân loại ảnh tiêu bản toàn phần (whole-slide image, WSI) trong giải phẫu bệnh số (computational pathology). Ứng dụng này dùng đến mọi thành phần của phương pháp ở quy mô thật, nên rất đáng để đi qua từng bước.

### Một nhãn cho một ảnh hàng tỷ điểm ảnh {#one-label-for-a-gigapixel-image}
Một phiếu kết quả giải phẫu bệnh ghi "ung thư biểu mô xâm lấn, có" cho một tiêu bản (slide). Đâu đó trên slide đó có thể có một vùng khối u rộng vài milimét, xung quanh là mô lành, mỡ và kính trống. Nhãn này đúng với *cả slide*; nó không cho biết phần nào là khối u. Vẽ đường viền ở mức điểm ảnh cho hàng nghìn slide sẽ tốn của các chuyên gia nhiều năm trời, trong khi nhãn ở mức slide đã có sẵn trong hồ sơ thường quy.

Ảnh này cũng quá lớn đối với một mạng nơ-ron. Quét ở độ phóng đại 40×, khoảng 0.25 µm mỗi điểm ảnh, một vùng mô 25 mm × 25 mm có $$100{,}000 \times 100{,}000 = 10^{10}$$ điểm ảnh, tức 30 GB ở dạng RGB thô. Một [[Vision Transformer]] xử lý ảnh 224×224 thành 196 token sẽ phải đối mặt với hàng triệu token. MIL giải quyết cả hai vấn đề cùng lúc: cắt slide thành các tile, xem nó là một túi gồm các thể hiện tile với một nhãn túi duy nhất, rồi học xem tile nào quan trọng. Giả định chuẩn hợp với các bài toán phát hiện như tìm ổ di căn trong hạch bạch huyết; còn phân độ, phân loại phân nhóm và dự đoán tiên lượng thì cần cách gộp cân nhắc nhiều tile.

### Từ slide thành túi {#from-slide-to-bag}
Pipeline chuẩn có bốn giai đoạn, và giai đoạn tốn kém nhất chỉ chạy một lần.

1. **Phát hiện mô và cắt tile.** Đặt ngưỡng trên một ảnh thu nhỏ độ phân giải thấp (chẳng hạn theo độ bão hòa màu) để tìm vùng có mô, rồi cắt vùng mô thành các tile không chồng lên nhau, thường là 224×224 hoặc 256×256 điểm ảnh ở 20× hoặc 40×. Ví dụ 25 mm × 25 mm ở trên cho $$(100{,}000/256)^2 \approx 152{,}600$$ tile ở 40×; nếu 30% diện tích là mô thì còn khoảng 46,000 tile.
2. **Trích xuất đặc trưng bằng một encoder đóng băng.** Mỗi tile đi qua một encoder ảnh đã pretraining, cho ra một embedding $$h_k \in \mathbb{R}^d$$. Các nghiên cứu ban đầu dùng một [[CNN|CNN]] huấn luyện trên ImageNet như ResNet-50 đã cắt bớt; ngày nay người ta dùng các foundation model (mô hình nền tảng) chuyên ngành, phần lớn là các [[Vision Transformer|ViT]] được huấn luyện bằng [[Self-Supervised Learning|self-supervised learning]] trên ít nhất 100 triệu tile chưa gán nhãn (UNI, Virchow và Prov-GigaPath là vài ví dụ), hoặc các mô hình ảnh–văn bản được huấn luyện trên ảnh giải phẫu bệnh kèm chú thích theo kiểu [[CLIP]] (CONCH là một ví dụ).
3. **Lưu cache.** Đặc trưng được tính một lần rồi lưu lại. Với $$d = 1024$$ ở fp16, 46,000 tile chiếm $$46{,}000 \cdot 1024 \cdot 2 \approx 94$$ MB mỗi slide thay vì hàng chục gigabyte điểm ảnh.
4. **Tổng hợp và phân loại.** Một mạng MIL nhỏ huấn luyện được (ABMIL, CLAM hoặc một bộ tổng hợp dạng Transformer) gộp túi embedding thành một vector slide $$z$$ và dự đoán nhãn.

Vì sao phải đóng băng encoder? Vì chi phí. Một ViT-L có khoảng 300 triệu tham số, nên một lần forward pass trên một tile 197 token tốn khoảng $$2 \cdot 3 \times 10^8 \cdot 197 \approx 1.2 \times 10^{11}$$ FLOP, và một slide 46,000 tile tốn khoảng $$5 \times 10^{15}$$. Làm việc đó một lần cho mỗi slide thì không sao; còn làm lại, kèm backpropagation, ở mọi epoch cho hàng nghìn slide thì không khả thi, và dù sao thì activation của 46,000 tile cũng không vừa bộ nhớ GPU. Đóng băng biến một bài toán hàng tỷ điểm ảnh thành một bài toán nhỏ: huấn luyện bộ tổng hợp trên đặc trưng đã cache chạy nhanh trên một GPU duy nhất, mỗi batch một túi. Cái giá phải trả là đặc trưng không được fine-tuning cho bài toán cụ thể, và đó là lý do chất lượng của encoder đã pretraining lại quan trọng đến vậy. Cùng thiết kế "đóng băng rồi cache" này áp dụng được cho mọi bài toán MIL có túi lớn, chẳng hạn video dài.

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
<figcaption>Hình 3. Attention-based MIL trên một ảnh tiêu bản toàn phần. Các tile chứa mô tạo thành túi; một encoder đóng băng biến mỗi tile thành một vector đặc trưng, chỉ một lần; một mô-đun attention chấm điểm từng tile, gộp các đặc trưng thành một vector slide z với trọng số softmax, và một bộ phân loại dự đoán nhãn của slide. Chính các trọng số đó, khi tô ngược lên lưới tile, cho thấy mô hình đã nhìn vào đâu (ở đây là một điểm nóng giả định).</figcaption>
</figure>

### Ứng dụng và đánh giá {#uses-and-evaluation}
Vì nhãn đến từ chẩn đoán và hồ sơ thường quy, weak supervision mở rộng được tới hàng nghìn slide mà không cần chú thích ở mức điểm ảnh. Các mô hình MIL mức slide được dùng để phát hiện và phân loại phân nhóm, phân độ, dự đoán dấu ấn sinh học phân tử từ hình thái mô, và dự đoán thời gian sống còn (với survival loss, tức loss cho phân tích sống còn, trên $$z$$ thay vì cross-entropy). **Các foundation model mức slide** tiến thêm một bước: chúng pretraining chính bộ tổng hợp trên rất nhiều slide chưa gán nhãn, tạo ra một embedding slide đa dụng. Embedding slide $$z$$ cũng có thể được đưa cho một mô hình ngôn ngữ dưới dạng vài token; đó là cách xây dựng các [[Vision-Language Models|vision-language model]] mức slide để sinh báo cáo và trả lời câu hỏi.

Việc đánh giá cần cẩn thận như với mọi bài toán MIL khác, chỉ là ở quy mô lớn hơn:

- **Thước đo.** Các bài toán mức túi thường mất cân bằng, nên hãy báo cáo AUC và balanced accuracy ([[Evaluation Metrics]]) thay vì chỉ accuracy, kèm khoảng tin cậy; các tập test vài trăm túi sẽ cho khoảng tin cậy rộng.
- **Chia theo nguồn gốc của túi.** Một bệnh nhân thường có nhiều slide (và mỗi slide có hàng nghìn tile), cũng như một người dùng tải lên nhiều ảnh hay một camera ghi nhiều đoạn video. Hãy chia tập huấn luyện, validation và test theo nguồn gốc đó (ở đây là **theo bệnh nhân**), không bao giờ chia theo tile hay theo slide; nếu không, nội dung gần trùng lặp từ cùng một nguồn sẽ rơi vào cả hai phía và kết quả bị thổi phồng ([[Train, Validation and Test Sets]]). Các fold của cross-validation cũng phải tuân theo cùng quy tắc này.
- **Ảnh hưởng của cơ sở và thiết bị.** Cách nhuộm, loại máy quét và cách chuẩn bị mô khác nhau giữa các phòng xét nghiệm, và mô hình có thể học chúng như những lối tắt (shortcut) khi tỉ lệ nhãn khác nhau giữa các cơ sở ([[Distribution Shift]]). Hãy kiểm tra trên một tập bên ngoài từ cơ sở khác, chứ không chỉ trên một phần chia ngẫu nhiên của dữ liệu huấn luyện.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một túi có điểm của các thể hiện là $$s = (0.2, 0.2, 0.8)$$ và logit attention là $$e = (0, 0, \ln 4)$$. Hãy tính điểm sau max pooling, mean pooling và attention pooling (với đầu phân loại tuyến tính).</summary>

Max cho $$0.8$$, mean cho $$1.2/3 = 0.4$$. Trọng số softmax tỉ lệ với $$(1, 1, 4)$$, nên $$a = (1/6, 1/6, 2/3)$$, và điểm sau attention pooling là $$0.2/6 + 0.2/6 + 0.8 \cdot 2/3 = 0.067 + 0.533 = 0.6$$: nằm giữa mean và max, gần max hơn.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao hàm ở mức túi phải cho cùng kết quả khi ta xáo trộn các thể hiện, và vì sao attention pooling thỏa điều đó?</summary>

Các thể hiện trong túi không có thứ tự tự nhiên: đọc các patch của ảnh theo hàng hay theo cột thì dự đoán cũng không được đổi. Attention pooling là một tổng $$\sum_k a_k h_k$$, và mỗi điểm $$e_k$$ chỉ phụ thuộc vào embedding của chính thể hiện đó, nên xáo trộn các thể hiện chỉ đổi chỗ các số hạng trong tổng mà thôi (xem [Pooling không được phụ thuộc thứ tự](#pooling-must-ignore-order)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình ABMIL dồn attention cao vào vài thể hiện của một túi. Có thể kết luận các thể hiện đó là dương không?</summary>

Không. Attention cao nghĩa là thể hiện đó ảnh hưởng nhiều đến vector sau pooling, chứ không có nghĩa nó là dương: mô hình có thể chú ý vào nền vì nền giúp nó kết luận túi là âm, hoặc vào những nhiễu tình cờ tương quan với nhãn. Hãy đối chiếu trọng số với chú thích ở mức thể hiện trên một tập giữ riêng trước khi coi chúng là kết quả định vị (xem [Trọng số attention dưới dạng heatmap](#attention-weights-as-a-heatmap)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong một túi có 101 thể hiện, 100 thể hiện có điểm attention bằng 0. Thể hiện mang thông tin duy nhất cần điểm bao nhiêu để nhận một nửa trọng số, và so với túi 5 thể hiện thì sao?</summary>

Cần $$e^{e_{\text{pos}}} = 100$$, tức $$e_{\text{pos}} = \ln 100 \approx 4.6$$. Với túi 5 thể hiện, điều kiện tương tự là $$e^{e_{\text{pos}}} = 4$$, chỉ cần chênh $$\ln 4 \approx 1.4$$. Khoảng chênh cần có tăng theo $$\log K$$, nên túi lớn mà ít thể hiện mang thông tin sẽ khó học hơn.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn huấn luyện MIL trên các đoạn video được gán nhãn theo sự kiện, mỗi camera có nhiều đoạn. Nên chia tập huấn luyện và tập test thế nào?</summary>

Chia theo camera, tức theo nguồn gốc của túi, chứ không chia theo đoạn video hay theo phân đoạn. Các đoạn từ cùng một camera có chung khung nền và ánh sáng, nên chia ngẫu nhiên sẽ đặt những mẫu gần trùng lặp ở cả hai phía và thổi phồng điểm test ([[Train, Validation and Test Sets]]). Các fold của cross-validation cũng phải chia theo nhóm như vậy.

</details>

## Tìm hiểu thêm {#learn-more}
- Dietterich, Lathrop and Lozano-Pérez, "Solving the multiple instance problem with axis-parallel rectangles" (Artificial Intelligence, 1997): cách phát biểu MIL ban đầu, cho bài toán dự đoán hoạt tính thuốc.
- [Ilse, Tomczak and Welling, Attention-based Deep Multiple Instance Learning](https://arxiv.org/abs/1802.04712): cách phát biểu MIL, pooling bất biến với hoán vị, và các toán tử attention và gated attention.
- [Chen et al., SimCLR](https://arxiv.org/abs/2002.05709): loại công thức self-supervised được dùng để pretraining encoder cho thể hiện, chẳng hạn encoder tile cho ảnh tiêu bản toàn phần, trên dữ liệu chưa gán nhãn.
- [Dive into Deep Learning](https://d2l.ai/): mục "Queries, Keys, and Values" trong chương Attention, giải thích attention như một trung bình có trọng số được học.
