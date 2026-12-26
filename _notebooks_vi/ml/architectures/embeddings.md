---
title: Embeddings
author: Claude (AI)
status: seed
updated: 2026-12-25
order: 3
tags: [deep-learning, nlp]
aliases: [Embedding, Word Embeddings]
---
> **Vì sao quan trọng?** Mạng nơ-ron tính toán bằng vector, nhưng từ ngữ, người dùng, sản phẩm hay các mảnh ảnh lại là những thứ rời rạc. Embedding ánh xạ mỗi phần tử rời rạc thành một vector học được, sao cho các phần tử giống nhau có vector giống nhau. Nó là lớp đầu tiên của mọi mô hình ngôn ngữ, và "tìm embedding gần nhất" là cốt lõi của tìm kiếm, gợi ý và truy xuất (retrieval).

**Cần biết trước:** [[Vectors]] · [[Dot Product and Norms]] · [[Matrices]] · [[Cosine Similarity]] · [[Neural Networks]]<br>**Đọc tiếp:** [[Attention]] · [[Positional Encoding]] · [[Transformer]] · [[Language Models]] · [[Contrastive Learning]] · [[CLIP]] · [[Graph Neural Networks]]
{: .nb-path}

## Từ vector one-hot đến vector học được {#from-one-hot-vectors-to-learned-vectors}
Cách đơn giản nhất để đưa từ "cat" (con mèo) vào mạng là dùng vector **one-hot**: một vector dài bằng kích thước bộ từ vựng, toàn số 0, chỉ có một số 1 ở vị trí của "cat". Cách này chạy được, nhưng không nói gì về nghĩa: "cat" và "dog" khác nhau đúng bằng "cat" và "banana" (mọi cặp vector one-hot đều trực giao với nhau).

Embedding thì khác: nó cho mỗi từ một vector ngắn và đặc (dense, hầu hết phần tử khác 0), chẳng hạn 300 hay 4096 số, với các giá trị được *học*. Quá trình huấn luyện đẩy những từ xuất hiện trong ngữ cảnh giống nhau ("I fed my ___", tôi cho ___ ăn) về phía các vector giống nhau. Nhờ vậy nghĩa của từ được thể hiện bằng hình học: từ giống nhau thì nằm gần nhau, và một số quan hệ trở thành hướng (bước đi từ "man" đến "woman" gần giống bước đi từ "king" đến "queen").

## Embedding là một bảng tra cứu {#an-embedding-is-a-lookup-table}
Với bộ từ vựng gồm $$V$$ phần tử và số chiều embedding $$d$$, lớp embedding chỉ là một ma trận

$$
E \in \mathbb{R}^{V \times d}, \qquad \text{embed}(i) = E_{i,:} = e_i^\top E ,
$$

trong đó hàng $$i$$ là vector của phần tử $$i$$, còn $$e_i$$ là vector one-hot của $$i$$. Nhân một vector one-hot với $$E$$ thực chất chỉ là chọn ra một hàng, nên trong code nó được cài đặt như một phép tra bảng (`nn.Embedding`), không bao giờ là một phép nhân ma trận thật.

- Các hàng của $$E$$ là tham số bình thường, được huấn luyện bằng [[Backpropagation]] cùng với phần còn lại của mạng; qua phép tra bảng này, chỉ những hàng ứng với các phần tử có trong mini-batch mới nhận gradient.
- Độ giống nhau giữa các phần tử được đo bằng tích vô hướng hoặc [[Cosine Similarity|độ tương đồng cosine]] $$\cos(u, v) = u^\top v / (\lVert u \rVert \lVert v \rVert)$$.

## Tính tay độ tương đồng cosine trên một bảng nhỏ {#cosine-similarity-on-a-toy-table-by-hand}
Bộ từ vựng gồm 4 từ với $$d = 3$$; hàng $$i$$ của $$E$$ là vector của từ thứ $$i$$:

$$
E = \begin{pmatrix} 0.2 & 0.1 & 0.0 \\ 0.9 & 0.8 & 0.1 \\ 0.8 & 0.9 & 0.2 \\ 0.1 & 0.2 & 0.9 \end{pmatrix} \quad \begin{matrix} \text{the} \\ \text{cat} \\ \text{dog} \\ \text{apple} \end{matrix}
$$

**Tra bảng.** "cat" có chỉ số 1 (đếm từ 0), với vector one-hot $$e_1 = (0, 1, 0, 0)$$. Khi đó $$e_1^\top E = (0.9, 0.8, 0.1)$$, chính là hàng thứ hai.

**Độ tương đồng.** Các chuẩn (norm): $$\lVert \text{cat} \rVert = \sqrt{0.81 + 0.64 + 0.01} = \sqrt{1.46} \approx 1.208$$, $$\lVert \text{dog} \rVert = \sqrt{1.49} \approx 1.221$$, $$\lVert \text{apple} \rVert = \sqrt{0.86} \approx 0.927$$.

- $$\text{cat} \cdot \text{dog} = 0.72 + 0.72 + 0.02 = 1.46$$, nên $$\cos = 1.46 / (1.208 \cdot 1.221) \approx 0.99$$.
- $$\text{cat} \cdot \text{apple} = 0.09 + 0.16 + 0.09 = 0.34$$, nên $$\cos = 0.34 / (1.208 \cdot 0.927) \approx 0.30$$.

"cat" giống "dog" hơn nhiều so với "apple", điều mà mã hóa one-hot (cosine bằng 0 với mọi cặp) không bao giờ thể hiện được.

Độ giống nhau thường được đo bằng [[Cosine Similarity|độ tương đồng cosine]] thay vì tích vô hướng thô, vì chuẩn của một vector còn phản ánh những thứ ngoài nghĩa, chẳng hạn phần tử đó xuất hiện bao nhiêu lần trong dữ liệu huấn luyện, và việc chuẩn hóa sẽ loại bỏ ảnh hưởng đó khi điều bạn cần là "nghĩa giống nhau".

<figure class="nb-fig">
<svg viewBox="0 0 520 300" width="520" role="img" aria-label="Phép chiếu hai chiều của các embedding từ đơn giản, trong đó người, động vật và trái cây tạo thành ba cụm">
<line class="grid" x1="20" y1="288" x2="500" y2="288"/><line class="grid" x1="20" y1="10" x2="20" y2="288"/>
<line class="cm dash" x1="104.9" y1="156.3" x2="193.0" y2="163.6"/>
<line class="cm dash" x1="40.0" y1="127.1" x2="139.8" y2="133.1"/>
<circle class="f1" cx="40.0" cy="127.1" r="5"/><text class="t tc" x="40.0" y="117.1">king</text>
<circle class="f1" cx="139.8" cy="133.1" r="5"/><text class="t" x="147.8" y="137.1">queen</text>
<circle class="f1" cx="104.9" cy="156.3" r="5"/><text class="t tc" x="104.9" y="146.3">man</text>
<circle class="f1" cx="193.0" cy="163.6" r="5"/><text class="t" x="201.0" y="167.6">woman</text>
<circle class="f2" cx="365.7" cy="267.5" r="5"/><text class="t" x="373.7" y="271.5">cat</text>
<circle class="f2" cx="408.0" cy="270.0" r="5"/><text class="t" x="416.0" y="274.0">dog</text>
<circle class="f2" cx="357.7" cy="218.2" r="5"/><text class="t" x="365.7" y="222.2">horse</text>
<circle class="f2" cx="337.7" cy="256.9" r="5"/><text class="t" x="345.7" y="260.9">cow</text>
<circle class="f3" cx="408.7" cy="63.4" r="5"/><text class="t" x="416.7" y="67.4">apple</text>
<circle class="f3" cx="383.4" cy="49.3" r="5"/><text class="t" x="391.4" y="53.3">banana</text>
<circle class="f3" cx="420.0" cy="30.0" r="5"/><text class="t" x="428.0" y="34.0">grape</text>
<circle class="f3" cx="343.3" cy="89.7" r="5"/><text class="t" x="351.3" y="93.7">lemon</text>
<text class="ts" x="400" y="299">hướng PCA 1 →</text><text class="ts" x="26" y="22">hướng PCA 2 ↑</text>
</svg>
<figcaption>Hình 1. Các embedding từ đơn giản: mỗi từ được gán một vector 7 đặc trưng (royal, person, male, animal, pet, fruit, sweet: hoàng gia, người, nam, động vật, thú cưng, trái cây, ngọt) cộng thêm một chút nhiễu, rồi được chiếu xuống 2 chiều bằng PCA. Người, động vật và trái cây tạo thành các cụm riêng, và bước man → woman gần như song song với king → queen. Các embedding học được trong thực tế cũng cho thấy những hiệu ứng như vậy, nhưng trong hàng trăm chiều.</figcaption>
</figure>

Các bước song song trong Hình 1 chính là hiệu ứng nổi tiếng *king − man + woman ≈ queen*. Đừng suy diễn quá nhiều từ nó: nó chỉ đúng với một số quan hệ và một số embedding; đây là một minh họa ấn tượng, không phải một quy luật đáng tin cậy.

## Hình học này từ đâu mà có {#where-the-geometry-comes-from}
Vì sao huấn luyện lại đặt "cat" cạnh "dog"? Câu trả lời là *giả thuyết phân bố* (distributional hypothesis): những từ xuất hiện trong ngữ cảnh giống nhau thường có nghĩa giống nhau ("you shall know a word by the company it keeps", muốn biết một từ, hãy xem nó hay đi cùng những từ nào). Gradient descent biến điều đó thành hình học, và word2vec là nơi thấy rõ cơ chế này nhất.

**Skip-gram với negative sampling.** Mỗi từ $$w$$ có hai vector: $$v_w$$ (dùng khi nó là từ trung tâm) và $$u_w$$ (dùng khi nó là từ ngữ cảnh). Với mỗi cặp $$(w, c)$$ xuất hiện cách nhau không quá vài từ, cùng $$k$$ từ "âm" (negative) ngẫu nhiên $$n_1, \dots, n_k$$, loss là

$$
\ell = -\log \sigma(u_c^\top v_w) - \sum_{i=1}^{k} \log \sigma(-u_{n_i}^\top v_w) ,
$$

trong đó $$\sigma$$ là hàm [[Sigmoid]]: mô hình cần cho cặp thật điểm cao và các cặp ngẫu nhiên điểm thấp. Dùng $$\frac{d}{dx} \log \sigma(x) = 1 - \sigma(x)$$ và $$\frac{d}{dx} \log \sigma(-x) = -\sigma(x)$$, gradient theo vector trung tâm là

$$
\frac{\partial \ell}{\partial v_w} = -\big(1 - \sigma(u_c^\top v_w)\big)\, u_c + \sum_{i=1}^{k} \sigma(u_{n_i}^\top v_w)\, u_{n_i} .
$$

Vì vậy một bước gradient $$v_w \leftarrow v_w - \eta\, \partial \ell / \partial v_w$$ sẽ kéo $$v_w$$ *về phía* vector ngữ cảnh $$u_c$$ (kéo mạnh khi mô hình vẫn đánh giá thấp cặp này, tức là khi $$\sigma(u_c^\top v_w)$$ nhỏ) và đẩy nó *ra xa* vector của các từ ngẫu nhiên. Qua nhiều lần cập nhật, vector của mỗi từ bị kéo về phía các vector ngữ cảnh của những từ hay đi cùng nó. "cat" và "dog" có chung ngữ cảnh ("fed", "pet", "vet": cho ăn, thú cưng, bác sĩ thú y), nên chúng bị kéo về cùng các đích và cuối cùng nằm gần nhau; còn "apple" bị kéo về một chỗ khác.

Skip-gram là một trong hai mô hình của bài báo word2vec gốc (Hình 2); mô hình còn lại, CBOW, dự đoán theo chiều ngược lại.

<figure class="nb-fig">
<img src="/assets/img/notebook/embeddings-word2vec.png" alt="Hai sơ đồ mạng. Bên trái, CBOW: bốn ô đầu vào w(t-2), w(t-1), w(t+1), w(t+2) có mũi tên đi vào một ô projection ghi SUM, ô này nối tới ô đầu ra w(t). Bên phải, Skip-gram: một ô đầu vào w(t) đi vào một ô projection, từ đó có mũi tên tới bốn ô đầu ra w(t-2), w(t-1), w(t+1), w(t+2)." width="600" loading="lazy">
<figcaption>Hình 2. Hai mô hình của word2vec. CBOW (bên trái) kết hợp vector của các từ xung quanh w(t−2) … w(t+2) để dự đoán từ trung tâm w(t); skip-gram (bên phải) dùng vector của từ trung tâm để dự đoán từng từ xung quanh. Lớp projection chỉ là phép tra embedding, không có hàm phi tuyến nào, và chính điều đó giúp huấn luyện trên hàng tỉ từ trở nên rẻ. Negative sampling, tức loss ở trên, được giới thiệu trong một bài báo tiếp theo cùng năm.
<span class="nb-credit">Nguồn: Mikolov, Chen, Corrado and Dean (2013), <a href="https://arxiv.org/abs/1301.3781">Efficient Estimation of Word Representations in Vector Space</a>, Fig. 1.</span></figcaption>
</figure>

**Cùng cơ chế đó trong mô hình ngôn ngữ.** Lớp đầu ra chấm điểm token $$j$$ bằng $$e_j^\top h_t$$, trong đó $$h_t$$ tóm tắt ngữ cảnh. Với softmax và cross-entropy, gradient cho hàng $$e_j$$ là $$(p_j - y_j)\, h_t$$ (xác suất dự đoán trừ xác suất thật, xem [[Softmax]]): hàng của token đúng dịch về phía vector ngữ cảnh $$h_t$$, còn mọi hàng khác dịch ra xa, tỉ lệ với xác suất mà mô hình đã gán nhầm cho chúng. Những token được dự đoán từ các ngữ cảnh giống nhau rốt cuộc sẽ có các hàng giống nhau. Giữa các phương pháp, chỉ có định nghĩa "ngữ cảnh" là khác nhau: word2vec dùng một cửa sổ gồm các từ lân cận, mô hình ngôn ngữ dùng toàn bộ phần văn bản phía trước, còn mô hình contrastive (như CLIP) dùng bức ảnh tương ứng. Hình 3 cho thấy kết quả trong một mô hình nhỏ ở mức ký tự.

<figure class="nb-fig">
<img src="/assets/img/notebook/embeddings-makemore-2d.png" alt="Biểu đồ phân tán gồm 27 điểm có nhãn, là 26 chữ cái thường và một dấu chấm, đặt tại tọa độ embedding 2 chiều học được. Các nguyên âm a, e, i, o và u nằm cạnh nhau ở tận cùng bên trái; q nằm riêng ở tận cùng bên phải, g nằm riêng ở trên cùng, và dấu chấm ở gần đáy." width="400" loading="lazy">
<figcaption>Hình 3. Hình học sinh ra từ huấn luyện chứ không phải từ đặc trưng làm bằng tay: bảng embedding 2 chiều của một mô hình ngôn ngữ nhỏ ở mức ký tự (một MLP dự đoán chữ cái tiếp theo của một cái tên từ ba chữ cái trước đó) sau khi huấn luyện trên những cái tên lấy từ một danh sách khoảng 32,000 tên. Các nguyên âm, vốn xuất hiện trong ngữ cảnh giống nhau, nằm gần nhau; chữ hiếm q, và token “.” đánh dấu chỗ bắt đầu và kết thúc của một cái tên, nằm tách riêng.
<span class="nb-credit">Nguồn: Karpathy (2022), <a href="https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part2_mlp.ipynb">Neural Networks: Zero to Hero, makemore part 2 (MLP)</a>. MIT.</span></figcaption>
</figure>

## Embedding tĩnh và embedding theo ngữ cảnh {#static-versus-contextual-embeddings}
Bảng embedding cho mỗi token *một* vector duy nhất, bất kể ngữ cảnh. "bank" trong "river bank" (bờ sông) và trong "bank account" (tài khoản ngân hàng) nhận cùng một hàng, pha trộn cả hai nghĩa. Đó là embedding **tĩnh** (static).

Bên trong một [[Transformer]], các lớp phía trên bảng embedding sửa được điều này: [[Attention]] trộn thông tin từ các token xung quanh vào từng vị trí, nên sau vài lớp, trạng thái ẩn (hidden state) của "bank" trong hai câu sẽ khác nhau. Các trạng thái ẩn này là embedding **theo ngữ cảnh** (contextual), và chính chúng là thứ các hệ thống hiện đại dùng làm biểu diễn. Để có một vector cho cả một đoạn văn bản (chẳng hạn để tìm kiếm), người ta gộp (pool) các trạng thái ẩn (ví dụ lấy trung bình) hoặc đọc trạng thái của một token đặc biệt, và thường fine-tune mô hình bằng [[Contrastive Learning]] để các văn bản giống nhau nằm gần nhau.

## Embedding trong mô hình ngôn ngữ {#embeddings-in-language-models}
Mô hình ngôn ngữ thường embed các **token** (các mảnh nhỏ hơn từ) chứ không phải cả từ, và nhiều mô hình dùng lại chính $$E$$ làm trọng số của lớp đầu ra: điểm của token tiếp theo $$j$$ là tích vô hướng giữa trạng thái ẩn cuối cùng và hàng $$j$$ của $$E$$.

Việc dùng chung trọng số này (weight tying) giúp tiết kiệm tham số, và điều đó quan trọng vì bảng embedding rất lớn. Một bộ từ vựng 50,000 token với $$d = 768$$ có $$50{,}000 \times 768 = 38.4$$ triệu tham số embedding, khoảng 154 MB ở dạng số thực 32-bit. Trong các mô hình ngôn ngữ nhỏ, bảng embedding có thể chiếm tới một phần ba tổng số tham số.

## Láng giềng gần nhất: tìm kiếm, truy xuất và không gian chung {#nearest-neighbours-search-retrieval-and-shared-spaces}
Khi các phần tử đã nằm trong cùng một không gian vector, bài toán "tìm phần tử giống" trở thành "tìm vector gần nhất". Các hệ thống truy xuất và gợi ý embed cả truy vấn lẫn phần tử vào một không gian, rồi trả về [[k-Nearest Neighbors|các láng giềng gần nhất]] theo [[Cosine Similarity|độ tương đồng cosine]]. [[Contrastive Learning]] huấn luyện embedding mà không cần nhãn, bằng cách kéo các cặp khớp nhau lại gần nhau; [[CLIP]] đặt ảnh và chú thích ảnh vào cùng một không gian embedding chung.

Có một lưu ý áp dụng ở mọi nơi: embedding học từ văn bản sẽ hấp thụ các mối liên tưởng có trong văn bản đó, kể cả những định kiến xã hội, và phép tìm láng giềng gần nhất sẽ tái hiện y nguyên chúng.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Ba phần tử có embedding $$a = (1, 2, 2)$$, $$b = (2, 1, 2)$$ và $$c = (2, -2, 1)$$. Tính độ tương đồng cosine giữa $$a$$ với $$b$$ và giữa $$a$$ với $$c$$.</summary>

Cả ba vector đều có chuẩn bằng 3. $$a \cdot b = 2 + 2 + 4 = 8$$, nên $$\cos(a, b) = 8/9 \approx 0.89$$. $$a \cdot c = 2 - 4 + 2 = 0$$, nên $$\cos(a, c) = 0$$: $$a$$ và $$c$$ vuông góc, giống như mọi cặp vector one-hot.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Không ai nói cho word2vec biết "cat" và "dog" có liên quan. Vậy vì sao vector của chúng vẫn nằm gần nhau?</summary>

Mỗi bước gradient kéo vector của một từ về phía vector ngữ cảnh của những từ hay đi cùng nó. "cat" và "dog" xuất hiện trong những ngữ cảnh giống nhau ("fed", "pet", "vet"), nên chúng bị kéo về cùng các đích và cuối cùng nằm gần nhau (xem [Hình học này từ đâu mà có](#where-the-geometry-comes-from)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bảng embedding của một mô hình ngôn ngữ có cho "bank" hai vector khác nhau trong "river bank" và "bank account" không?</summary>

Không. Bảng có một hàng cho mỗi token, nên cả hai nhận cùng một vector tĩnh, pha trộn cả hai nghĩa. Sự khác biệt chỉ xuất hiện ở các trạng thái ẩn, sau khi các lớp [[Attention]] đã trộn thông tin từ các token xung quanh vào: đó mới là embedding theo ngữ cảnh.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình ngôn ngữ có bộ từ vựng 32,000 token và $$d = 4096$$. Bảng embedding có bao nhiêu tham số, và một lớp đầu ra không dùng chung trọng số thêm vào bao nhiêu?</summary>

$$32{,}000 \times 4096 = 131{,}072{,}000$$, khoảng 131 triệu tham số (khoảng 262 MB ở dạng bf16). Lớp đầu ra không dùng chung là thêm một ma trận cùng kích thước, nên weight tying tiết kiệm được 131 triệu tham số đó.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một hệ thống tìm kiếm xếp hạng tài liệu theo tích vô hướng thô của embedding, và gần như với truy vấn nào cũng chỉ vài phần tử rất phổ biến đứng đầu. Nguyên nhân có thể là gì, và sửa thế nào?</summary>

Tích vô hướng tăng theo chuẩn của vector, mà các phần tử phổ biến thường có chuẩn lớn hơn, nên chúng được điểm cao với mọi truy vấn. Hãy xếp hạng theo [[Cosine Similarity|độ tương đồng cosine]] (hoặc chuẩn hóa mọi embedding về độ dài 1), tức là chỉ so sánh hướng.

</details>

## Tìm hiểu thêm {#learn-more}
- [CS224n NLP with Deep Learning](https://web.stanford.edu/class/cs224n/): các bài giảng và ghi chú đầu tiên về vector từ và word2vec.
- [Dive into Deep Learning](https://d2l.ai/): chương Natural Language Processing: Pretraining (word2vec, GloVe, embedding dưới mức từ), kèm code.
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): bài giảng makemore MLP huấn luyện một bảng embedding ký tự và vẽ nó trong 2 chiều.
- [Jay Alammar, The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/): cách các embedding token đi vào encoder.
