---
title: Retrieval-Augmented Generation
subtitle: "Sinh văn bản có truy xuất tài liệu"
updated: 2027-01-02
order: 2
tags: [llms, retrieval]
aliases: [RAG]
---
> **Vì sao quan trọng?** Một mô hình ngôn ngữ chỉ biết những gì có trong dữ liệu huấn luyện của nó, vốn bị "đóng băng" tại một mốc thời gian, và khi không chắc chắn nó vẫn tự tin bịa ra câu trả lời. Retrieval-augmented generation (RAG, sinh văn bản có tăng cường truy xuất) tìm các tài liệu liên quan trước rồi đưa chúng vào prompt, nhờ đó câu trả lời có thể dùng các nguồn riêng tư, mới cập nhật và trích dẫn được, mà không cần huấn luyện lại.

**Cần biết trước:** [[Embeddings]] · [[Cosine Similarity]] · [[k-Nearest Neighbors]] · [[In-Context Learning]]<br>**Đọc tiếp:** [[LLM Agents and Tool Use]] · [[KV Cache]] · [[Inference Serving]]
{: .nb-path}

## Một bài thi được mở sách {#an-open-book-exam}
Một mô hình ngôn ngữ trả lời dựa vào trọng số của nó giống như đang làm một bài thi không được mở sách. Kiến thức của nó dừng lại ở mốc cắt của dữ liệu huấn luyện, nó chưa bao giờ thấy tài liệu nội bộ của công ty bạn, và khi không biết, nó thường đưa ra một câu đoán trôi chảy và đầy tự tin. Huấn luyện lại chỉ để thêm vài tài liệu thì tốn kém, mà cũng không ngăn được việc đoán mò.

RAG biến nó thành một bài thi được mở sách: trước tiên **tra cứu** các đoạn văn liên quan đến câu hỏi, sau đó đưa chúng vào prompt và để mô hình **trả lời dựa trên chúng**. Kiến thức nằm trong một chỉ mục (index), tức một kho tài liệu tìm kiếm được, có thể cập nhật trong vài phút. Dữ liệu riêng tư không bao giờ đi vào trọng số, và câu trả lời có thể trích dẫn nguồn để người đọc kiểm tra lại. Việc của mô hình chuyển từ ghi nhớ dữ kiện sang đọc và tổng hợp chúng, tức là dùng thông tin được cho trong prompt ([[In-Context Learning|in-context learning]]).

<figure class="nb-fig">
<svg viewBox="0 0 640 296" width="640" role="img" aria-label="Pipeline RAG: tài liệu được chia thành các chunk và được embedding vào một chỉ mục vector; câu hỏi được embedding, top-k chunk được truy xuất và đặt vào prompt, rồi LLM trả lời kèm trích dẫn">
<text class="ts" x="10" y="14">offline: xây chỉ mục một lần</text>
<rect class="fb" x="10" y="22" width="110" height="44" rx="6"/><rect class="cm" x="10" y="22" width="110" height="44" rx="6"/>
<text class="tb tc" x="65" y="40">tài liệu</text>
<text class="ts tc" x="65" y="56">PDF, trang, code</text>
<rect class="fb" x="150" y="22" width="120" height="44" rx="6"/><rect class="cm" x="150" y="22" width="120" height="44" rx="6"/>
<text class="tb tc" x="210" y="40">chia chunk</text>
<text class="ts tc" x="210" y="56">~200–500 token</text>
<rect class="fb" x="300" y="22" width="105" height="44" rx="6"/><rect class="c1" x="300" y="22" width="105" height="44" rx="6"/>
<text class="tb tc" x="352.5" y="40">encoder</text>
<text class="ts tc" x="352.5" y="56">văn bản → vector</text>
<rect class="fb" x="435" y="22" width="150" height="44" rx="6"/><rect class="c1" x="435" y="22" width="150" height="44" rx="6"/>
<text class="tb tc" x="510" y="40">chỉ mục vector</text>
<text class="ts tc" x="510" y="56">mỗi chunk một vector</text>
<line class="ax" x1="120" y1="44" x2="148" y2="44"/>
<polygon class="f1" points="148,44 140,48 140,40"/>
<line class="ax" x1="270" y1="44" x2="298" y2="44"/>
<polygon class="f1" points="298,44 290,48 290,40"/>
<line class="ax" x1="405" y1="44" x2="433" y2="44"/>
<polygon class="f1" points="433,44 425,48 425,40"/>
<text class="ts" x="10" y="116">online: mỗi truy vấn</text>
<rect class="fb" x="10" y="124" width="110" height="44" rx="6"/><rect class="c2" x="10" y="124" width="110" height="44" rx="6"/>
<text class="tb tc" x="65" y="142">câu hỏi</text>
<text class="ts tc" x="65" y="158">của người dùng</text>
<rect class="fb" x="300" y="124" width="105" height="44" rx="6"/><rect class="c1" x="300" y="124" width="105" height="44" rx="6"/>
<text class="tb tc" x="352.5" y="142">encoder</text>
<text class="ts tc" x="352.5" y="158">cùng mô hình</text>
<rect class="fb" x="435" y="124" width="150" height="44" rx="6"/><rect class="c1" x="435" y="124" width="150" height="44" rx="6"/>
<text class="tb tc" x="510" y="142">tìm top-k</text>
<text class="ts tc" x="510" y="158">cosine, NN xấp xỉ</text>
<line class="ax" x1="120" y1="146" x2="298" y2="146"/>
<polygon class="f1" points="298,146 290,150 290,142"/>
<line class="ax" x1="405" y1="146" x2="433" y2="146"/>
<polygon class="f1" points="433,146 425,150 425,142"/>
<line class="ax" x1="510" y1="66" x2="510" y2="122"/>
<polygon class="f1" points="510,122 506,114 514,114"/>
<rect class="fb" x="170" y="222" width="250" height="62" rx="6"/><rect class="c3" x="170" y="222" width="250" height="62" rx="6"/>
<text class="tb tc" x="295" y="241">prompt</text>
<text class="ts tc" x="295" y="257">chỉ dẫn + các chunk [1] [2] [3]</text>
<text class="ts tc" x="295" y="273">+ câu hỏi</text>
<rect class="fb" x="450" y="226" width="64" height="54" rx="6"/><rect class="c3" x="450" y="226" width="64" height="54" rx="6"/>
<text class="tb tc" x="482" y="249">LLM</text>
<text class="ts tc" x="482" y="265">cố định</text>
<rect class="fb" x="540" y="222" width="92" height="62" rx="6"/><rect class="c3" x="540" y="222" width="92" height="62" rx="6"/>
<text class="tb tc" x="586" y="241">trả lời</text>
<text class="ts tc" x="586" y="257">kèm trích dẫn</text>
<text class="ts tc" x="586" y="273">[1], [3]</text>
<line class="ax" x1="480" y1="168" x2="400" y2="220"/>
<polygon class="f1" points="400,220 404.5,212.3 408.9,219"/>
<text class="ts" x="452" y="204">top-k chunk</text>
<line class="ax" x1="65" y1="168" x2="168" y2="240"/>
<polygon class="f1" points="168,240 159.2,238.7 163.7,232.1"/>
<line class="ax" x1="420" y1="253" x2="448" y2="253"/>
<polygon class="f1" points="448,253 440,257 440,249"/>
<line class="ax" x1="514" y1="253" x2="538" y2="253"/>
<polygon class="f1" points="538,253 530,257 530,249"/>
</svg>
<figcaption>Hình 1. Retrieval-augmented generation. Ở giai đoạn offline, tài liệu được chia thành các chunk và mỗi chunk được embedding một lần vào một chỉ mục vector. Khi có truy vấn, câu hỏi được embedding bằng cùng encoder đó, k chunk giống nhất được truy xuất, và mô hình ngôn ngữ trả lời dựa trên một prompt chứa các chunk này, kèm trích dẫn những chunk nó đã dùng.</figcaption>
</figure>

## Pipeline {#the-pipeline}
Hình 1 gồm hai nửa. Nửa đầu làm trước, nửa sau làm cho từng câu hỏi.

**Offline, một lần cho mỗi kho tài liệu** (corpus).

1. **Chia chunk**: cắt mỗi tài liệu thành các đoạn văn (chunk) dài vài trăm token, thường có phần chồng lấn để một câu bị cắt ở ranh giới vẫn xuất hiện trọn vẹn trong một chunk.
2. **Embedding**: ánh xạ mỗi chunk $$c_i$$ thành một vector $$e_i = f(c_i) \in \mathbb{R}^d$$ bằng một mô hình [[Embeddings|embedding]] $$f$$, còn gọi là encoder. Vector này là một dãy $$d$$ số, và các văn bản có nghĩa gần nhau nhận những vector gần nhau. Nó thường được chia tỉ lệ về độ dài 1.
3. **Lập chỉ mục**: lưu $$n$$ vector vào một cấu trúc hỗ trợ tìm láng giềng gần nhất thật nhanh.

**Online, cho mỗi câu hỏi.**

1. Embedding câu hỏi $$x$$ bằng cùng encoder: $$q = f(x)$$. (Một số mô hình có một encoder thứ hai cho câu hỏi, được huấn luyện cùng với encoder cho tài liệu.)
2. **Truy xuất** $$k$$ chunk có [[Cosine Similarity|độ tương đồng cosine]] $$\cos(q, e_i)$$ cao nhất, đại lượng đo xem hai vector cùng hướng đến đâu. Nếu cả hai có độ dài 1, nó bằng tích vô hướng $$q^\top e_i$$. Việc tìm $$k$$ vector gần nhất là tìm kiếm [[k-Nearest Neighbors|k-nearest neighbors]] (k láng giềng gần nhất) trong không gian embedding.
3. **Sinh câu trả lời**: dựng một prompt gồm chỉ dẫn, các chunk đã truy xuất (được đánh số, kèm nguồn) và câu hỏi, rồi để LLM trả lời, có trích dẫn số thứ tự của chunk.

### Tính tay việc chọn chunk {#picking-chunks-by-hand}
Câu hỏi: "When was the Eiffel Tower finished?" (Tháp Eiffel được hoàn thành khi nào?). Có ba chunk, với embedding 3 chiều tự đặt ra (embedding thật có từ hàng trăm đến hàng nghìn chiều):

| chunk | văn bản | embedding |
|---|---|---|
| c₁ | The Eiffel Tower was completed in 1889 for the World's Fair in Paris. | (0.9, 0.1, 0.4) |
| c₂ | The tower is about 330 metres tall. | (0.1, 0.9, 0.4) |
| c₃ | Eiffel's company also built the iron frame inside the Statue of Liberty. | (0.4, 0.0, 0.9) |

Giả sử câu hỏi được embedding thành $$q = (0.8, 0.0, 0.6)$$. Độ dài của nó là $$\lVert q \rVert = \sqrt{0.64 + 0 + 0.36} = 1$$. Độ tương đồng cosine là $$q^\top e / (\lVert q \rVert \lVert e \rVert)$$:

- c₁: $$q^\top e_1 = 0.72 + 0 + 0.24 = 0.96$$, $$\lVert e_1 \rVert = \sqrt{0.98} = 0.990$$, cosine $$0.970$$.
- c₂: $$q^\top e_2 = 0.08 + 0 + 0.24 = 0.32$$, $$\lVert e_2 \rVert = 0.990$$, cosine $$0.323$$.
- c₃: $$q^\top e_3 = 0.32 + 0 + 0.54 = 0.86$$, $$\lVert e_3 \rVert = \sqrt{0.97} = 0.985$$, cosine $$0.873$$.

Với $$k = 2$$, ta truy xuất được c₁ và c₃. Câu trả lời nằm trong c₁ (tháp hoàn thành năm 1889); c₃ cũng nói về Eiffel, nhưng không cho biết tháp hoàn thành khi nào. Đây là chuyện thường gặp: so sánh embedding tìm ra những đoạn văn *nói về cùng một chủ đề*, chứ không nhất thiết *chứa câu trả lời*. Vì thế $$k$$ thường lớn hơn 1, và người ta hay thêm một lần chấm điểm thứ hai kỹ hơn (xếp hạng lại, giải thích ở dưới).

## Retriever sparse và dense {#sparse-and-dense-retrievers}
Bộ phận đi tìm các đoạn văn được gọi là **retriever** (bộ truy xuất). Có hai loại.

**Sparse retrieval** (truy xuất thưa) so sánh các văn bản qua những từ chúng có chung. Mỗi văn bản trở thành một vector túi từ (bag-of-words): mỗi từ trong từ vựng ứng với một con số, và hầu hết các số đó bằng 0.

Cách chấm điểm đơn giản nhất là đếm xem các từ của câu hỏi xuất hiện bao nhiêu lần trong tài liệu. Cách đếm này có ba vấn đề, và hàm tính điểm tiêu chuẩn, **BM25**, sửa từng vấn đề một:

1. **Từ phổ biến được tính ngang với từ hiếm.** Với câu "When was the Eiffel Tower finished?", khớp được từ "the" gần như không nói lên điều gì, còn khớp được từ "Eiffel" thì nói lên rất nhiều. BM25 nhân phần đóng góp của mỗi từ với $$\mathrm{IDF}(t)$$ (inverse document frequency, nghịch đảo tần suất tài liệu), đại lượng này lớn với những từ chỉ có trong ít tài liệu.
2. **Từ lặp lại được tính quá nhiều.** Một tài liệu nhắc "Eiffel" mười lần không liên quan gấp mười lần một tài liệu chỉ nhắc một lần. Trong BM25, phần đóng góp tăng chậm dần: với hằng số $$k_1 = 1.2$$ và một tài liệu dài trung bình, $$f$$ lần xuất hiện được tính $$2.2 f / (f + 1.2)$$. Một lần xuất hiện được tính 1, hai lần được $$4.4/3.2 = 1.38$$ và mười lần được $$22/11.2 = 1.96$$. Con số này không bao giờ vượt quá 2.2.
3. **Tài liệu dài dễ chứa nhiều từ một cách ngẫu nhiên.** BM25 giảm phần đóng góp khi tài liệu dài hơn mức trung bình. Hằng số thứ hai, $$b = 0.75$$, quyết định giảm bao nhiêu. Một lần xuất hiện trong tài liệu dài gấp đôi trung bình được tính $$2.2 / (1 + 1.2 \cdot (0.25 + 0.75 \cdot 2)) = 0.71$$ thay vì 1.

Điểm đầy đủ của tài liệu $$d$$ với câu hỏi $$q$$ (ở đây là văn bản, không phải vector của nó) cộng các phần này trên mọi từ $$t$$ của câu hỏi:

$$
\mathrm{BM25}(q, d) = \sum_{t \in q} \mathrm{IDF}(t)\, \frac{f(t, d)\, (k_1 + 1)}{f(t, d) + k_1 \big( 1 - b + b\, \lvert d \rvert / \mathrm{avgdl} \big)} .
$$

Ở đây $$f(t, d)$$ là số lần $$t$$ xuất hiện trong tài liệu $$d$$, $$\lvert d \rvert$$ là độ dài của tài liệu và avgdl là độ dài trung bình. Hằng số $$k_1$$ (khoảng 1.2–2) quyết định phần đóng góp của từ lặp lại chững lại nhanh đến đâu, còn $$b$$ (khoảng 0.75) quyết định độ dài ảnh hưởng mạnh đến đâu.

BM25 không cần huấn luyện. Nó chạy nhanh nhờ chỉ mục ngược (inverted index), một bảng ghi lại với mỗi từ những tài liệu nào chứa từ đó. Vì so sánh chính các từ, nó tìm được những chuỗi khớp chính xác như tên riêng, mã lỗi và mã sản phẩm.

**Dense retrieval** (truy xuất dày đặc) so sánh các embedding học được, như trong ví dụ ở trên. (Gọi là dày đặc vì phần lớn các số trong đó khác 0.) Một **bi-encoder** tính embedding của truy vấn và của đoạn văn riêng rẽ, nên vector của các đoạn văn có thể tính trước. Nó được huấn luyện bằng một loss [[Contrastive Learning|contrastive]] (InfoNCE) trên các cặp (câu hỏi, đoạn văn liên quan): đoạn văn khớp phải được chấm điểm cao hơn các đoạn văn khác trong batch. Dense retrieval tìm được đoạn văn viết "completed" khi câu hỏi viết "finished", điều mà khớp từ khóa bỏ lỡ. Nhưng nó có thể bỏ sót những chuỗi ký tự hiếm cần khớp chính xác, chẳng hạn một mã lỗi.

**Hybrid retrieval** (truy xuất lai) chạy cả hai rồi gộp hai bảng xếp hạng lại, như các hệ thống chạy thật thường làm. Không thể cộng thẳng các điểm số, vì điểm BM25 và cosine nằm trên hai thang đo khác nhau. Một cách gộp phổ biến chỉ nhìn vào thứ hạng: **reciprocal rank fusion** (Cormack và cộng sự, 2009) cho mỗi đoạn văn $$1/(60 + \text{rank})$$ điểm ở mỗi danh sách có nó rồi cộng lại, với rank là thứ hạng trong danh sách đó và 60 là một hằng số cố định. Hãy so sánh hai đoạn văn:

- đứng thứ 2 và thứ 5: $$1/62 + 1/65 = 0.0315$$;
- đứng thứ 1 và thứ 60: $$1/61 + 1/120 = 0.0247$$.

Đoạn đầu thắng. Được cả hai danh sách xếp khá cao vẫn hơn là đứng đầu một danh sách và đứng rất thấp ở danh sách kia.

### Láng giềng gần nhất ở quy mô lớn {#nearest-neighbours-at-scale}
Tìm kiếm chính xác so sánh truy vấn với từng vector một. Với 10 triệu chunk có số chiều 768, mỗi truy vấn tốn $$10^7 \cdot 768 = 7.7 \times 10^9$$ phép nhân và cộng. Các vector chiếm 30.7 GB ở định dạng số fp32, dùng 4 byte cho mỗi số (15.4 GB ở fp16, dùng 2 byte). Các chỉ mục **approximate nearest-neighbour** (ANN, láng giềng gần nhất xấp xỉ) chỉ so truy vấn với một phần nhỏ các vector. Chúng nhanh hơn nhiều nhưng đôi khi bỏ sót một láng giềng thật. Tỷ lệ láng giềng thật trong $$k$$ láng giềng gần nhất mà chúng tìm được gọi là recall@k. Một số chỉ mục còn tiết kiệm được cả bộ nhớ:

- **Inverted file (IVF)**: phân cụm các vector bằng [[k-Means|k-means]], và khi truy vấn thì chỉ quét vài cụm có tâm gần truy vấn nhất.
- **Chỉ mục đồ thị (HNSW)**: nối mỗi vector với các láng giềng gần của nó. Khi tìm, bắt đầu từ một vector nào đó rồi liên tục chuyển sang láng giềng được nối gần truy vấn nhất, đến khi không còn cái nào gần hơn. Cách này đạt recall cao với ít phép so sánh, nhưng các liên kết tốn thêm bộ nhớ.
- **Product quantization** (lượng tử hóa tích): nén mỗi vector xuống còn vài byte. Chẳng hạn, cắt một vector 768 chiều thành 64 mảnh, mỗi mảnh 12 số. Với mỗi vị trí, học một danh sách 256 mảnh tiêu biểu (codebook) và chỉ lưu số thứ tự của mảnh giống nhất, tốn 1 byte. Khi đó mỗi vector chiếm 64 byte, và 10 triệu vector chỉ chiếm 640 MB.

Các phương pháp này có sẵn trong những thư viện như FAISS và trong các cơ sở dữ liệu vector. Để biết một chỉ mục bỏ sót bao nhiêu, hãy so kết quả của nó với tìm kiếm chính xác trên một số truy vấn của bạn.

### Xếp hạng lại {#re-ranking}
Một bi-encoder phải nén cả một đoạn văn vào một vector trước khi nhìn thấy câu hỏi. Ngược lại, một **cross-encoder** đọc câu hỏi và đoạn văn cùng lúc qua một Transformer rồi đưa ra điểm mức độ liên quan. Nó so được hai văn bản theo từng từ, nên xếp hạng chính xác hơn. Nhưng không có gì tính trước được, nên nó quá chậm với hàng triệu đoạn văn. Cách làm thông thường là để một retriever nhanh chọn top 50–100 đoạn, chỉ chấm điểm lại những đoạn này bằng cross-encoder (**xếp hạng lại**, re-ranking), rồi giữ vài đoạn tốt nhất cho prompt.

**Late interaction** (tương tác muộn) nằm giữa hai cách trên (Hình 2). ColBERT (Khattab và Zaharia, 2020) mã hóa câu hỏi và đoạn văn riêng rẽ như bi-encoder, nhưng giữ lại một vector nhỏ cho mỗi token. Mỗi token của câu hỏi đi tìm token khớp nhất với nó trong đoạn văn, rồi cộng các điểm khớp nhất đó lại.

Giả sử một câu hỏi có ba token, với độ tương đồng của token khớp nhất trong một đoạn văn là 0.9, 0.8 và 0.3. Đoạn văn được $$0.9 + 0.8 + 0.3 = 2.0$$ điểm, và con số 0.3 thấp cho biết từ nào chưa được nhắc tới. Nếu mỗi văn bản chỉ có một vector thì chỉ có một điểm số, và chi tiết này bị mất. Gọi $$q_i$$ là vector của token thứ $$i$$ trong câu hỏi và $$d_j$$ là vector của token thứ $$j$$ trong đoạn văn, điểm số là

$$
s(q, d) = \sum_{i} \max_{j}\; q_i^\top d_j .
$$

Trong bài báo ColBERT, cách này xếp hạng tốt gần bằng cross-encoder mà nhanh hơn khoảng 175 lần. Chấm điểm 1,000 đoạn văn cho một câu hỏi mất 61 ms, so với 10,700 ms của một cross-encoder cùng cỡ. Chất lượng xếp hạng là 34.9% so với 36.0%, còn riêng BM25 chỉ được 16.7%. Thước đo là MRR@10: với mỗi câu hỏi, lấy 1 chia cho thứ hạng của đoạn liên quan đầu tiên (1 nếu đứng đầu, 1/2 nếu đứng thứ hai, 0 nếu không nằm trong top 10), rồi lấy trung bình.

Cái giá là dung lượng lưu trữ, vì mỗi token của mỗi đoạn văn đều giữ một vector: 154 GiB (khi tìm trên toàn bộ kho) cho 8.8 triệu đoạn văn web của MS MARCO, kho dữ liệu dùng trong bài báo (1 GiB khoảng 1.07 GB). Về sau con số này được nén xuống còn 16–25 GiB (Santhanam và cộng sự, 2022).

<figure class="nb-fig">
<svg viewBox="0 0 640 236" width="640" role="img" aria-label="Ba cách chấm điểm một đoạn văn. Bi-encoder: các token của câu hỏi và của đoạn văn được nén mỗi bên thành một vector rồi so hai vector với nhau. Late interaction: mỗi token giữ vector riêng, và mỗi token của câu hỏi được nối với token khớp nhất trong đoạn văn. Cross-encoder: mọi token cùng đi qua một Transformer.">
<text class="tb tc" x="109" y="16">bi-encoder</text>
<text class="t tc" x="109" y="44">điểm</text>
<rect class="f2" fill-opacity="0.25" x="19" y="146" width="18" height="18" rx="3"/><rect class="c2" x="19" y="146" width="18" height="18" rx="3"/>
<rect class="f2" fill-opacity="0.25" x="43" y="146" width="18" height="18" rx="3"/><rect class="c2" x="43" y="146" width="18" height="18" rx="3"/>
<rect class="f2" fill-opacity="0.25" x="67" y="146" width="18" height="18" rx="3"/><rect class="c2" x="67" y="146" width="18" height="18" rx="3"/>
<rect class="f1" fill-opacity="0.25" x="109" y="146" width="18" height="18" rx="3"/><rect class="c1" x="109" y="146" width="18" height="18" rx="3"/>
<rect class="f1" fill-opacity="0.25" x="133" y="146" width="18" height="18" rx="3"/><rect class="c1" x="133" y="146" width="18" height="18" rx="3"/>
<rect class="f1" fill-opacity="0.25" x="157" y="146" width="18" height="18" rx="3"/><rect class="c1" x="157" y="146" width="18" height="18" rx="3"/>
<rect class="f1" fill-opacity="0.25" x="181" y="146" width="18" height="18" rx="3"/><rect class="c1" x="181" y="146" width="18" height="18" rx="3"/>
<line class="ax thin" x1="28" y1="146" x2="52" y2="110"/>
<line class="ax thin" x1="52" y1="146" x2="52" y2="110"/>
<line class="ax thin" x1="76" y1="146" x2="52" y2="110"/>
<rect class="fb" x="30" y="92" width="44" height="18" rx="3"/><rect class="c2" x="30" y="92" width="44" height="18" rx="3"/>
<line class="ax" x1="52" y1="92" x2="109" y2="52"/>
<line class="ax thin" x1="118" y1="146" x2="154" y2="110"/>
<line class="ax thin" x1="142" y1="146" x2="154" y2="110"/>
<line class="ax thin" x1="166" y1="146" x2="154" y2="110"/>
<line class="ax thin" x1="190" y1="146" x2="154" y2="110"/>
<rect class="fb" x="132" y="92" width="44" height="18" rx="3"/><rect class="c1" x="132" y="92" width="44" height="18" rx="3"/>
<line class="ax" x1="154" y1="92" x2="109" y2="52"/>
<text class="ts tc" x="52" y="180">câu hỏi</text><text class="ts tc" x="154" y="180">đoạn văn</text>
<text class="ts tc" x="109" y="206">vector đoạn văn tính sẵn</text><text class="ts tc" x="109" y="222">cho mọi đoạn văn</text>
<text class="tb tc" x="324" y="16">late interaction</text>
<text class="t tc" x="324" y="44">điểm</text>
<rect class="f2" fill-opacity="0.25" x="234" y="146" width="18" height="18" rx="3"/><rect class="c2" x="234" y="146" width="18" height="18" rx="3"/>
<rect class="f2" fill-opacity="0.25" x="258" y="146" width="18" height="18" rx="3"/><rect class="c2" x="258" y="146" width="18" height="18" rx="3"/>
<rect class="f2" fill-opacity="0.25" x="282" y="146" width="18" height="18" rx="3"/><rect class="c2" x="282" y="146" width="18" height="18" rx="3"/>
<rect class="f1" fill-opacity="0.25" x="324" y="146" width="18" height="18" rx="3"/><rect class="c1" x="324" y="146" width="18" height="18" rx="3"/>
<rect class="f1" fill-opacity="0.25" x="348" y="146" width="18" height="18" rx="3"/><rect class="c1" x="348" y="146" width="18" height="18" rx="3"/>
<rect class="f1" fill-opacity="0.25" x="372" y="146" width="18" height="18" rx="3"/><rect class="c1" x="372" y="146" width="18" height="18" rx="3"/>
<rect class="f1" fill-opacity="0.25" x="396" y="146" width="18" height="18" rx="3"/><rect class="c1" x="396" y="146" width="18" height="18" rx="3"/>
<path class="c3" d="M243 146 Q300.0 94 357 146"/>
<path class="c3" d="M267 146 Q336.0 94 405 146"/>
<path class="c3" d="M291 146 Q312.0 112 333 146"/>
<text class="ts tc" x="324" y="72">tổng các cặp khớp nhất</text>
<text class="ts tc" x="324" y="88">mỗi token câu hỏi một cặp</text>
<text class="ts tc" x="267" y="180">câu hỏi</text><text class="ts tc" x="369" y="180">đoạn văn</text>
<text class="ts tc" x="324" y="206">vector token tính sẵn</text><text class="ts tc" x="324" y="222">hàng nghìn đoạn văn</text>
<text class="tb tc" x="539" y="16">cross-encoder</text>
<text class="t tc" x="539" y="44">điểm</text>
<rect class="f2" fill-opacity="0.25" x="449" y="146" width="18" height="18" rx="3"/><rect class="c2" x="449" y="146" width="18" height="18" rx="3"/>
<rect class="f2" fill-opacity="0.25" x="473" y="146" width="18" height="18" rx="3"/><rect class="c2" x="473" y="146" width="18" height="18" rx="3"/>
<rect class="f2" fill-opacity="0.25" x="497" y="146" width="18" height="18" rx="3"/><rect class="c2" x="497" y="146" width="18" height="18" rx="3"/>
<rect class="f1" fill-opacity="0.25" x="539" y="146" width="18" height="18" rx="3"/><rect class="c1" x="539" y="146" width="18" height="18" rx="3"/>
<rect class="f1" fill-opacity="0.25" x="563" y="146" width="18" height="18" rx="3"/><rect class="c1" x="563" y="146" width="18" height="18" rx="3"/>
<rect class="f1" fill-opacity="0.25" x="587" y="146" width="18" height="18" rx="3"/><rect class="c1" x="587" y="146" width="18" height="18" rx="3"/>
<rect class="f1" fill-opacity="0.25" x="611" y="146" width="18" height="18" rx="3"/><rect class="c1" x="611" y="146" width="18" height="18" rx="3"/>
<rect class="fm" x="444" y="78" width="190" height="38" rx="6"/><rect class="cm" x="444" y="78" width="190" height="38" rx="6"/>
<text class="t tc" x="539" y="101">Transformer</text>
<line class="ax thin" x1="458" y1="146" x2="458" y2="116"/>
<line class="ax thin" x1="482" y1="146" x2="482" y2="116"/>
<line class="ax thin" x1="506" y1="146" x2="506" y2="116"/>
<line class="ax thin" x1="548" y1="146" x2="548" y2="116"/>
<line class="ax thin" x1="572" y1="146" x2="572" y2="116"/>
<line class="ax thin" x1="596" y1="146" x2="596" y2="116"/>
<line class="ax thin" x1="620" y1="146" x2="620" y2="116"/>
<line class="ax" x1="539" y1="78" x2="539" y2="52"/>
<text class="ts tc" x="482" y="180">câu hỏi</text><text class="ts tc" x="584" y="180">đoạn văn</text>
<text class="ts tc" x="539" y="206">không tính sẵn được gì</text><text class="ts tc" x="539" y="222">chỉ cho danh sách ngắn</text>
</svg>
<figcaption>Hình 2. Ba cách chấm điểm một đoạn văn so với câu hỏi (sơ đồ). Bi-encoder so sánh hai vector đơn. Late interaction giữ một vector cho mỗi token và ghép mỗi token của câu hỏi với token gần nhất trong đoạn văn. Cross-encoder đọc cả hai văn bản cùng lúc. Từ trái sang phải, điểm số chính xác hơn, nhưng phần việc làm trước được cũng ít đi.</figcaption>
</figure>

**Mỗi bước giúp được bao nhiêu.** Anthropic (2024) thêm từng bước một và đếm xem bao nhiêu phần chunk liên quan bị sót khỏi top 20, lấy trung bình trên nhiều loại tài liệu. Chỉ dùng embedding thì sót 5.7%. Thêm một câu ngữ cảnh vào mỗi chunk (xem [các "núm vặn" trong thực tế](#the-practical-knobs)) còn 3.7%, thêm BM25 còn 2.9%, và xếp hạng lại top 150 thì còn 1.9%. Lợi ích của các bước cộng dồn được vì mỗi bước sửa một loại lỗi khác nhau: mất ngữ cảnh, bỏ sót chuỗi cần khớp chính xác, và chấm điểm quá thô.

## Mô hình RAG ban đầu {#the-original-rag-model}
Lewis và cộng sự (2020) là những người đặt tên cho RAG. Họ muốn huấn luyện retriever (bộ truy xuất) và generator (bộ sinh) cùng nhau chỉ từ các cặp câu hỏi–câu trả lời, dù không ai đánh dấu đoạn văn nào là đoạn đúng. Cách của họ là lấy trung bình trên nhiều đoạn văn, với những trọng số có thể học được.

Lấy câu hỏi "When was the Eiffel Tower finished?" và hai đoạn văn truy xuất được, với các con số tự đặt:

| đoạn văn | trọng số từ retriever | xác suất generator trả lời "1889" |
|---|---|---|
| nói tháp hoàn thành khi nào | 0.7 | 0.9 |
| nói về tượng Nữ thần Tự do | 0.3 | 0.1 |

Xác suất của câu trả lời "1889" là trung bình có trọng số $$0.7 \cdot 0.9 + 0.3 \cdot 0.1 = 0.66$$.

Huấn luyện đẩy xác suất này lên với câu trả lời đúng. Một cách để làm vậy là chuyển trọng số sang đoạn văn có ích: với trọng số 0.9 và 0.1, kết quả là $$0.9 \cdot 0.9 + 0.1 \cdot 0.1 = 0.82$$. Nhờ đó retriever học được đoạn văn nào hữu ích chỉ từ câu trả lời, không cần nhãn nào cho các đoạn văn.

Viết bằng ký hiệu, $$x$$ là câu hỏi, $$y$$ là câu trả lời và $$z$$ là một đoạn văn. Retriever $$p_\eta(z \mid x)$$ là một bi-encoder dày đặc, với điểm số được biến thành xác suất bằng một [[Softmax]] trên top $$k$$. Generator $$p_\theta(y \mid x, z)$$ là một mô hình sequence-to-sequence, tức đọc một văn bản rồi viết ra một văn bản khác. Chỉ số dưới $$\eta$$ và $$\theta$$ là trọng số của hai mạng. Có dấu $$\approx$$ vì ta chỉ dùng top $$k$$ đoạn văn, không phải tất cả. Trung bình có trọng số này, gọi là **lấy biên** (marginalize) trên các đoạn văn, là

$$
p(y \mid x) \approx \sum_{z \in \text{top-}k(x)} p_\eta(z \mid x)\, p_\theta(y \mid x, z) .
$$

Hai chi tiết trong thiết lập của họ:

- Encoder truy vấn và generator được fine-tune, còn encoder tài liệu được giữ cố định. Nhờ vậy các vector đoạn văn đã lưu vẫn dùng được, và không bao giờ phải dựng lại chỉ mục.
- "RAG-sequence" dùng một đoạn văn cho toàn bộ câu trả lời, như trong ví dụ. "RAG-token" lấy trung bình có trọng số riêng cho mỗi token được sinh ra, nên các từ khác nhau của câu trả lời có thể đến từ các đoạn văn khác nhau.

<figure class="nb-fig">
<img src="/assets/img/notebook/rag-lewis-architecture.svg" alt="Sơ đồ. Bên trái: các ví dụ đầu vào x cho hỏi–đáp, kiểm chứng dữ kiện và sinh câu hỏi kiểu Jeopardy. Một encoder truy vấn q ánh xạ x thành vector q(x); maximum inner product search (MIPS) trên một chỉ mục tài liệu trả về các đoạn văn z1 đến z4. Mỗi đoạn văn, cùng với x, được đưa vào một generator p theta; các đầu ra được lấy biên để thành câu trả lời y, hiển thị ở bên phải cho từng tác vụ. Một mũi tên nét đứt chạy ngang phía trên ghi End-to-End Backprop through q and p theta. Khối retriever được ghi là phi tham số (non-parametric), còn generator là có tham số (parametric)." width="680" loading="lazy">
<figcaption>Hình 3. Mô hình RAG ban đầu. Encoder truy vấn và chỉ mục tài liệu tạo thành retriever p<sub>η</sub>; maximum inner product search (MIPS, tìm vector có tích vô hướng lớn nhất) trả về các đoạn văn z đứng đầu, generator p<sub>θ</sub> đọc từng đoạn văn cùng với đầu vào, và các đầu ra được lấy trung bình thành một câu trả lời (lấy biên). Mũi tên nét đứt cho thấy việc huấn luyện: loss trên câu trả lời huấn luyện encoder truy vấn và generator cùng lúc, mà không cần nhãn nào cho biết đoạn văn nào là liên quan. Cùng một mô hình phục vụ hỏi–đáp, kiểm chứng dữ kiện và sinh câu hỏi.
<span class="nb-credit">Nguồn: Lewis và cộng sự (2020), <a href="https://arxiv.org/abs/2005.11401">Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks</a>, Hình 1.</span></figcaption>
</figure>

Hầu hết các hệ thống RAG ngày nay đơn giản hơn: một retriever có sẵn và một LLM có sẵn, cả hai không huấn luyện thêm, với các đoạn văn truy xuất được viết nối tiếp nhau trong prompt. Không còn phép lấy trung bình trên các đoạn văn, vì mô hình đọc cả $$k$$ đoạn cùng lúc.

## Các "núm vặn" trong thực tế {#the-practical-knobs}
- **Kích thước chunk.** Chunk nhỏ cho kết quả khớp chính xác nhưng có thể cắt câu trả lời khỏi ngữ cảnh của nó; chunk lớn giữ được ngữ cảnh nhưng làm loãng embedding (một vector cho nhiều chủ đề) và tốn token trong prompt. Vài trăm token là điểm khởi đầu phổ biến. Những cách cắt cầu kỳ hơn, dùng mô hình embedding để tìm chỗ chuyển chủ đề, không đem lại lợi ích ổn định đủ bù chi phí trong một thử nghiệm có hệ thống (Qu và cộng sự, 2024); cắt theo cấu trúc tài liệu (mục, đoạn, hàm trong code) thì rẻ và đáng thử so với cửa sổ cố định.
- **Chunk đứng riêng vẫn hiểu được.** Khi bị cắt khỏi tài liệu, c₂ ở trên không còn cho biết nó nói về tháp nào, nên một truy vấn về chiều cao của tháp Eiffel có thể bỏ sót nó. Hãy trả lại ngữ cảnh cho chunk trước khi embedding và lập chỉ mục: tên tài liệu và tiêu đề mục, hoặc một hai câu do một mô hình đã đọc cả tài liệu viết ra (**contextual retrieval**). Đây chính là bước cải thiện đầu tiên trong [các số đo ở trên](#re-ranking).
- **$$k$$.** Với $$k$$ lớn hơn, đoạn văn đúng nằm trong số được truy xuất thường xuyên hơn (recall cao hơn). Nhưng prompt dài hơn và tốn kém hơn, và chứa nhiều đoạn gây nhiễu hơn, tức những đoạn trông có vẻ liên quan nhưng không chứa câu trả lời. Nhiều mô hình dùng thông tin ở đầu và cuối một ngữ cảnh dài đáng tin cậy hơn ở giữa, nên hãy đặt những đoạn văn tốt nhất lên đầu.
- **Prompt và trích dẫn.** Hãy dặn mô hình chỉ trả lời dựa trên các đoạn văn, trích dẫn chúng theo số thứ tự, và nói rõ khi các đoạn văn không chứa câu trả lời. Trích dẫn giúp kiểm tra được lỗi.
- **Viết lại truy vấn.** Một câu hỏi trong hội thoại ("thế nó cao bao nhiêu?") phải được viết lại thành một câu hỏi tự nó đã hiểu được ("Tháp Eiffel cao bao nhiêu?") trước khi truy xuất, vì bước tìm kiếm không thấy phần hội thoại trước đó.

Hình 4 cho thấy ảnh hưởng của $$k$$ ở mô hình RAG ban đầu trên Natural Questions, một bộ câu hỏi mà người dùng đã gõ vào Google, với câu trả lời lấy từ Wikipedia: recall tiếp tục tăng theo $$k$$, nhưng accuracy của câu trả lời ngừng cải thiện sau khoảng mười đoạn văn.

<figure class="nb-fig">
<img src="/assets/img/notebook/rag-retrieved-docs-k.png" alt="Hai đồ thị đường theo số tài liệu truy xuất K, từ 1 đến 50, trên Natural Questions. Trái: exact match của RAG-Tok tăng từ khoảng 40 lên đỉnh 43.6 gần K = 10 rồi giảm dần về 43; RAG-Seq tăng từ 38.8 lên khoảng 44 rồi đi ngang. Phải: recall của câu trả lời tại K tăng dốc rồi chậm lại, đạt khoảng 83 tại K = 50 với RAG-Tok và RAG-Seq, 81 với DPR cố định và 65 với BM25." width="640" loading="lazy">
<figcaption>Hình 4. Ảnh hưởng của k trên Natural Questions. Phải: tỷ lệ câu hỏi có câu trả lời xuất hiện trong top k đoạn văn (recall@k) tăng nhanh cho đến khoảng k = 10 rồi tăng chậm sau đó; dense retriever học được bỏ xa baseline từ khóa BM25. (DPR, dense passage retriever, là bi-encoder mà RAG dùng làm điểm xuất phát; "Fixed DPR" nghĩa là nó không được huấn luyện thêm.) Trái: accuracy của câu trả lời (exact match, tỷ lệ câu trả lời trùng khớp với đáp án) gần như không tăng thêm khi k vượt quá ≈ 10, và với RAG-token còn giảm nhẹ khi k tăng.
<span class="nb-credit">Nguồn: Lewis và cộng sự (2020), <a href="https://arxiv.org/abs/2005.11401">Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks</a>, Hình 3 (ô trái và ô giữa).</span></figcaption>
</figure>

Có hai điều cần lưu ý trước khi áp dụng nguyên xi các con số này. Điểm mà accuracy chững lại thay đổi theo mô hình, kích thước chunk và tác vụ: trong thử nghiệm của Anthropic ở trên, 20 chunk cho kết quả tốt hơn 5 hay 10 chunk, nên hãy chọn $$k$$ bằng chính các câu hỏi của bạn. Còn lợi thế so với BM25 thì chỉ có ở kiểu câu hỏi đã dùng để huấn luyện retriever. Trên 18 bộ dữ liệu của benchmark BEIR (Thakur và cộng sự, 2021), DPR, chính là dense retriever trong hình này, có điểm trung bình thấp hơn BM25 tới 48%. Các mô hình embedding mới hơn làm tốt hơn trên những bộ dữ liệu chưa dùng để huấn luyện chúng. Dù vậy, vẫn nên chạy BM25 trên tài liệu của chính bạn để so sánh.

## RAG thất bại ở đâu {#where-rag-fails}
**Mỗi nửa cần một con số riêng.** Hãy gom một tập câu hỏi đã biết đoạn văn nguồn và đo retriever bằng recall@k: bao nhiêu lần đoạn văn đúng nằm trong top $$k$$. Đo generator bằng **faithfulness** (độ trung thành với nguồn): tách câu trả lời thành từng ý rồi đếm xem bao nhiêu phần được các đoạn văn truy xuất ủng hộ. Một câu trả lời có 5 ý, trong đó 4 ý được ủng hộ, có faithfulness 0.8, kể cả khi ý thứ năm tình cờ đúng. Bài [[Hallucination and Grounding]] hướng dẫn cách đo theo từng ý. Trung thành với nguồn không có nghĩa là đúng: câu trả lời có thể lặp lại y nguyên một đoạn văn sai.

**Hãy đưa vào cả những câu hỏi mà tài liệu của bạn *không thể* trả lời.** Khi được đưa văn bản truy xuất, mô hình ít từ chối trả lời hơn, kể cả khi văn bản đó không giúp được gì. Trong một thử nghiệm, Gemini 1.5 Pro từ chối mọi câu hỏi khi không có truy xuất, nhưng khi có thì chỉ từ chối 18.6% số câu hỏi đó, dù nhiều đoạn văn truy xuất được không hề chứa câu trả lời (Joren và cộng sự, 2025).

**Sau đó hãy debug riêng từng nửa.**

- **Đoạn văn đúng không nằm trong top $$k$$.** Không generator nào cứu được. Hãy cải thiện cách chia chunk, mô hình embedding, hybrid search hoặc xếp hạng lại.
- **Đoạn văn đã được truy xuất mà câu trả lời vẫn sai.** Generator đã bỏ qua hoặc đọc sai ngữ cảnh, hoặc bị một yếu tố gây nhiễu dẫn đi lạc. Hãy cải thiện prompt, giảm $$k$$, xếp hạng lại, hoặc dùng một mô hình mạnh hơn.

Các kiểu thất bại khác gồm: mâu thuẫn giữa văn bản truy xuất được và những gì mô hình đã học khi huấn luyện, tài liệu lỗi thời hoặc mâu thuẫn nhau trong chỉ mục, và ngữ cảnh dài đến mức mô hình bỏ sót một số phần.

**Văn bản truy xuất được là đầu vào không đáng tin.** Một tài liệu có thể chứa những chỉ dẫn tìm cách chiếm quyền điều khiển mô hình (prompt injection), điều này quan trọng nhất khi mô hình có thể hành động, như các [[LLM Agents and Tool Use|agent]]. Tài liệu cũng có thể chứa những thông tin sai được cố ý cài vào: chỉ với năm đoạn văn cài vào cho mỗi câu hỏi mục tiêu, trong một chỉ mục 2.7 triệu đoạn, hệ thống RAG đưa ra câu trả lời kẻ tấn công muốn trong 97% trường hợp (Zou và cộng sự, 2024). Vì vậy hãy kiểm soát ai được ghi vào chỉ mục, lưu lại nguồn của từng chunk, và đừng để một nguồn chưa được kiểm chứng quyết định câu trả lời.

**Tìm một lần hay nhiều lần.** Pipeline ở trên chỉ tìm một lần, bằng chính lời của câu hỏi. Như vậy là không đủ cho câu "Bức tượng có bộ khung do công ty của Eiffel dựng cao bao nhiêu?": chỉ sau khi đọc c₃, bạn mới biết lần tìm tiếp theo phải là về tượng Nữ thần Tự do (Statue of Liberty). Cách giải quyết là biến việc tìm kiếm thành một công cụ và để mô hình gọi nó trong một vòng lặp: tìm, đọc, xem các đoạn văn đã đủ chưa, rồi tìm lại bằng một truy vấn tốt hơn. Công cụ đó có thể là một chỉ mục vector, tìm từ khóa đơn thuần trên các file, hoặc một công cụ tìm kiếm web. Các [[LLM Agents and Tool Use|agent]] tra cứu theo cách này, và việc tìm trong những ghi chú chúng tự lưu lại cũng cho chúng một bộ nhớ dài hạn. Cái giá là mỗi câu hỏi tốn nhiều lần gọi mô hình, nên với những câu tra cứu đơn giản, tìm một lần vẫn là lựa chọn đúng.

Với câu hỏi khó, tìm nhiều lần tìm được nhiều hơn hẳn. Benchmark BrowseComp-Plus (Chen và cộng sự, 2025) đặt ra những câu hỏi gồm nhiều manh mối trên một tập cố định khoảng 100,000 tài liệu web. Tìm một lần bằng nguyên văn câu hỏi thì top 5 chỉ chứa 14.5% số tài liệu cần thiết. GPT-5 dùng chính retriever đó như một công cụ, khoảng 22 lần cho mỗi câu hỏi, gom được 79% và trả lời đúng 70%.

Retriever vẫn quan trọng khi nằm trong vòng lặp. Thay mô hình embedding bằng BM25 thì cùng agent đó chỉ trả lời đúng 56%.

Điều này không chứng tỏ embedding tốt hơn nói chung. Vẫn trên benchmark đó, khi tài liệu được cắt thành đoạn văn và dùng một agent khác, BM25 lại cho accuracy cao nhất trong năm retriever, 57% so với 42% của mô hình embedding kia (Meng và cộng sự, 2026). Lý do là agent hay viết truy vấn ngắn gồm từ khóa và cụm từ trong ngoặc kép, rất hợp với khớp chính xác. Hãy thử retriever bằng chính những truy vấn mà agent của bạn viết ra.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một câu hỏi được embed thành $$q = (0.6, 0.8, 0)$$, ba chunk thành $$e_1 = (0, 1, 0)$$, $$e_2 = (0.6, 0, 0.8)$$ và $$e_3 = (0.8, 0.6, 0)$$, đều có độ dài 1. Với $$k = 2$$, hai chunk nào được truy xuất?</summary>

Với vector đơn vị, độ tương đồng cosine chính là tích vô hướng: $$q^\top e_1 = 0.8$$, $$q^\top e_2 = 0.36$$, $$q^\top e_3 = 0.48 + 0.48 = 0.96$$. Hai chunk đứng đầu là $$e_3$$ rồi đến $$e_1$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao nên bổ sung kiến thức cho mô hình bằng truy xuất thay vì fine-tune nó trên các tài liệu mới?</summary>

Chỉ mục có thể cập nhật trong vài phút mà không đụng tới trọng số, dữ liệu riêng tư không bao giờ đi vào mô hình, và câu trả lời có thể trích dẫn các đoạn đã dùng để người đọc kiểm tra lại. Fine-tune thì tốn kém, phải làm lại mỗi khi tài liệu thay đổi, và không ngăn được mô hình đoán bừa một cách tự tin khi nó không biết.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một hệ thống RAG trả lời sai, và một đồng nghiệp đề xuất đổi sang một LLM lớn hơn. Bạn nên kiểm tra gì trước?</summary>

Xem đoạn văn chứa câu trả lời có được truy xuất hay không: đo recall@k trên các câu hỏi đã biết đoạn văn nguồn. Nếu nó không nằm trong top $$k$$, không generator nào sửa được, và việc cần làm nằm ở cách chia chunk, mô hình embedding, hybrid search hoặc xếp hạng lại (xem [RAG thất bại ở đâu](#where-rag-fails)). Chỉ khi đoạn đúng đã được truy xuất mà câu trả lời vẫn sai thì lỗi mới thuộc về generator.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Người dùng tìm trong kho tài liệu hỗ trợ theo đúng mã lỗi như "E-4012", nhưng retriever dense cứ trả về các đoạn nói về lỗi khác. Bạn sẽ thay đổi gì?</summary>

Thêm truy xuất sparse bằng BM25 và trộn hai bảng xếp hạng (hybrid retrieval). Embedding dense nắm được đoạn văn nói về chủ đề gì nhưng có thể làm nhòe các chuỗi hiếm cần khớp chính xác, còn khớp từ khóa thì rất giỏi với tên riêng, mã lỗi và mã sản phẩm (xem [Retriever sparse và dense](#sparse-and-dense-retrievers)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Tăng $$k$$ từ 5 lên 50 giúp đoạn văn đúng được truy xuất thường xuyên hơn. Vì sao câu trả lời có thể không tốt lên?</summary>

Recall tiếp tục tăng theo $$k$$, nhưng accuracy của câu trả lời đến một lúc sẽ chững lại: sau khoảng mười đoạn ở Hình 4, và ở những giá trị khác với mô hình hay kích thước chunk khác. Các chunk thêm vào mang theo yếu tố gây nhiễu và tốn thêm token trong prompt, và nhiều mô hình dùng phần giữa của một ngữ cảnh dài kém tin cậy hơn phần đầu và phần cuối. Một cách khác là truy xuất nhiều đoạn, xếp hạng lại, rồi chỉ đưa vài đoạn tốt nhất vào prompt, đoạn tốt nhất đứng đầu.

</details>

## Tìm hiểu thêm {#learn-more}
- [Lewis et al., Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401): mô hình RAG gồm retriever cộng generator, và kết quả của nó trên bài toán hỏi–đáp miền mở.
- [Thakur et al., BEIR](https://arxiv.org/abs/2104.08663): 18 bộ dữ liệu truy xuất, và một baseline BM25 đơn giản đứng vững ra sao trước các retriever học được.
- [Khattab and Zaharia, ColBERT](https://arxiv.org/abs/2004.12832): late interaction, và một bức tranh rõ ràng về sự đánh đổi giữa tốc độ và độ chính xác; [ColBERTv2](https://arxiv.org/abs/2112.01488) thu nhỏ chỉ mục.
- [Anthropic, Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval): thêm ngữ cảnh vào chunk, hybrid search và xếp hạng lại, đo hiệu quả của từng bước.
- [Joren et al., Sufficient Context](https://arxiv.org/abs/2411.06037): tách lỗi của retriever khỏi lỗi của generator, và nghiên cứu khi nào mô hình nên từ chối trả lời.
- [Chen et al., BrowseComp-Plus](https://arxiv.org/abs/2508.06600) và [Meng et al., Revisiting Text Ranking in Deep Research](https://arxiv.org/abs/2602.21456): retriever đóng góp gì khi agent là bên đi tìm. Nên đọc cả hai cùng lúc, vì chúng bất đồng về BM25.
- [Qu et al., Is Semantic Chunking Worth the Computational Cost?](https://arxiv.org/abs/2410.13070) và [Zou et al., PoisonedRAG](https://arxiv.org/abs/2402.07867): bằng chứng về cách chia chunk, và về tài liệu bị cài vào.
- [CS224n NLP with Deep Learning](https://web.stanford.edu/class/cs224n/): bài giảng về agent, dùng công cụ và RAG.
- [Hugging Face LLM Course](https://huggingface.co/learn/llm-course): tìm kiếm ngữ nghĩa bằng embedding và chỉ mục vector.
