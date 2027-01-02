---
title: Embeddings
updated: 2027-01-02
order: 3
tags: [deep-learning, nlp]
aliases: [Embedding, Word Embeddings]
---
> **Vì sao quan trọng?** Mạng nơ-ron tính toán bằng vector, nhưng từ ngữ, người dùng hay sản phẩm không phải là con số. Embedding cho mỗi phần tử như vậy một vector học được, sao cho các phần tử giống nhau có vector giống nhau. Nó là lớp đầu tiên của mọi mô hình ngôn ngữ. Nhiều hệ thống tìm kiếm và gợi ý cũng dựa trên nó: chúng embed truy vấn và mọi phần tử, rồi trả về những phần tử có vector gần vector của truy vấn nhất.

**Cần biết trước:** [[Vectors]] · [[Dot Product and Norms]] · [[Matrices]] · [[Cosine Similarity]] · [[Neural Networks]]<br>**Đọc tiếp:** [[Attention]] · [[Positional Encoding]] · [[Transformer]] · [[Language Models]] · [[Contrastive Learning]] · [[CLIP]] · [[Graph Neural Networks]]
{: .nb-path}

## Từ vector one-hot đến vector học được {#from-one-hot-vectors-to-learned-vectors}
Cách đơn giản nhất để đưa từ "cat" (con mèo) vào mạng là dùng vector **one-hot**: một vector có một ô cho mỗi từ trong bộ từ vựng (danh sách mọi từ mà mô hình biết), toàn số 0, chỉ có một số 1 ở ô của "cat". Cách này chạy được, nhưng không nói gì về nghĩa. Số 1 của hai từ khác nhau không bao giờ nằm cùng một ô, nên tích vô hướng của hai vector luôn bằng 0. Vì vậy "cat" và "dog" khác nhau đúng bằng "cat" và "banana".

Embedding thì khác: nó cho mỗi từ một vector gồm chẳng hạn 300 hay 4096 số, với các giá trị được *học*. Như vậy là ngắn so với vector one-hot, vốn cần 50,000 ô cho một bộ từ vựng 50,000 từ. Nó cũng *đặc* (dense): hầu hết thành phần khác 0. Quá trình huấn luyện đẩy những từ xuất hiện trong ngữ cảnh giống nhau ("I fed my ___", tôi cho ___ ăn) về phía các vector giống nhau. Nhờ vậy nghĩa của từ được thể hiện bằng hình học: từ giống nhau thì nằm gần nhau, và một số quan hệ trở thành hướng (bước đi từ "man" đến "woman" gần giống bước đi từ "king" đến "queen").

## Embedding là một bảng tra cứu {#an-embedding-is-a-lookup-table}
Với bộ từ vựng gồm $$V$$ phần tử và số chiều embedding $$d$$, lớp embedding là một ma trận $$E$$ có một hàng cho mỗi phần tử và $$d$$ cột:

$$
E \in \mathbb{R}^{V \times d}, \qquad \text{embed}(i) = E_{i,:} = e_i^\top E ,
$$

trong đó $$E_{i,:}$$ nghĩa là "hàng $$i$$ của $$E$$". Hàng này là vector của phần tử $$i$$, còn $$e_i$$ là vector one-hot của $$i$$. Nhân $$e_i^\top$$ với $$E$$ là nhân hàng $$i$$ với 1 và mọi hàng khác với 0, nên kết quả chính là hàng $$i$$. Vì vậy code bỏ qua phép nhân và đọc thẳng hàng đó từ bảng (`nn.Embedding` trong PyTorch).

- Các hàng của $$E$$ là tham số bình thường, được huấn luyện bằng [[Backpropagation]] cùng với phần còn lại của mạng; ở mỗi bước huấn luyện, phép tra bảng này chỉ đưa gradient đến những hàng của các phần tử có trong mini-batch hiện tại, vì các hàng khác không được dùng.
- Độ giống nhau giữa các phần tử được đo bằng tích vô hướng hoặc [[Cosine Similarity|độ tương đồng cosine]], $$\cos(u, v) = u^\top v / (\lVert u \rVert \lVert v \rVert)$$. Nó chia tích vô hướng cho cả hai độ dài, nên chỉ hướng là quan trọng: 1 nghĩa là cùng hướng, 0 nghĩa là vuông góc.

## Tính tay độ tương đồng cosine trên một bảng nhỏ {#cosine-similarity-on-a-toy-table-by-hand}
Lấy một bộ từ vựng gồm 4 từ với $$d = 3$$. Các con số được đặt ra cho ví dụ này; trong một mô hình thật, chúng có được từ huấn luyện. Hàng $$i$$ của $$E$$ là vector của từ thứ $$i$$:

$$
E = \begin{pmatrix} 0.2 & 0.1 & 0.0 \\ 0.9 & 0.8 & 0.1 \\ 0.8 & 0.9 & 0.2 \\ 0.1 & 0.2 & 0.9 \end{pmatrix} \quad \begin{matrix} \text{the} \\ \text{cat} \\ \text{dog} \\ \text{apple} \end{matrix}
$$

**Tra bảng.** "cat" có chỉ số 1 (đếm từ 0), với vector one-hot $$e_1 = (0, 1, 0, 0)$$. Khi đó $$e_1^\top E = (0.9, 0.8, 0.1)$$, chính là hàng thứ hai.

**Độ tương đồng.** Các chuẩn (norm): $$\lVert \text{cat} \rVert = \sqrt{0.81 + 0.64 + 0.01} = \sqrt{1.46} \approx 1.208$$, $$\lVert \text{dog} \rVert = \sqrt{0.64 + 0.81 + 0.04} = \sqrt{1.49} \approx 1.221$$, $$\lVert \text{apple} \rVert = \sqrt{0.01 + 0.04 + 0.81} = \sqrt{0.86} \approx 0.927$$.

- $$\text{cat} \cdot \text{dog} = 0.9 \cdot 0.8 + 0.8 \cdot 0.9 + 0.1 \cdot 0.2 = 0.72 + 0.72 + 0.02 = 1.46$$, nên $$\cos = 1.46 / (1.208 \cdot 1.221) \approx 0.99$$.
- $$\text{cat} \cdot \text{apple} = 0.9 \cdot 0.1 + 0.8 \cdot 0.2 + 0.1 \cdot 0.9 = 0.09 + 0.16 + 0.09 = 0.34$$, nên $$\cos = 0.34 / (1.208 \cdot 0.927) \approx 0.30$$.

"cat" giống "dog" hơn nhiều so với "apple", điều mà mã hóa one-hot (cosine bằng 0 với mọi cặp) không bao giờ thể hiện được.

Độ giống nhau thường được đo bằng [[Cosine Similarity|độ tương đồng cosine]] thay vì chỉ bằng tích vô hướng. Độ dài của một vector còn phụ thuộc vào những thứ ngoài nghĩa, chẳng hạn phần tử đó xuất hiện bao nhiêu lần trong dữ liệu huấn luyện. Vector dài hơn có tích vô hướng lớn hơn với mọi thứ. Chia cho độ dài sẽ loại bỏ ảnh hưởng đó.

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
<figcaption>Hình 1. Các embedding từ đơn giản: mỗi từ được gán một vector làm bằng tay gồm 7 đặc trưng (royal, person, male, animal, pet, fruit, sweet: hoàng gia, người, nam, động vật, thú cưng, trái cây, ngọt) cộng thêm một chút nhiễu ngẫu nhiên. [[PCA]], phương pháp tìm những hướng mà các điểm khác nhau nhiều nhất, rút 7 con số xuống còn 2 để có thể vẽ ra. Người, động vật và trái cây tạo thành các cụm riêng, và bước man → woman gần như song song với king → queen. Các embedding học được trong thực tế cũng cho thấy những hiệu ứng như vậy, nhưng trong hàng trăm chiều.</figcaption>
</figure>

Các bước song song trong Hình 1 chính là hiệu ứng nổi tiếng *king − man + woman ≈ queen*. Hiệu woman − man là bước đi từ "man" đến "woman". Cộng bước này vào vector của "king", ta đến gần vector của "queen". Điều này đúng với một số quan hệ và trong một số embedding, nhưng không phải lúc nào cũng đúng.

## Hình học này từ đâu mà có {#where-the-geometry-comes-from}
Vì sao huấn luyện lại đặt "cat" cạnh "dog"? Câu trả lời là *giả thuyết phân bố* (distributional hypothesis): những từ xuất hiện trong ngữ cảnh giống nhau thường có nghĩa giống nhau ("you shall know a word by the company it keeps", muốn biết một từ, hãy xem nó hay đi cùng những từ nào). Huấn luyện biến điều đó thành những vector nằm gần nhau. Cơ chế này dễ thấy nhất ở word2vec, một phương pháp năm 2013 chỉ làm một việc là học vector của từ từ văn bản.

**Skip-gram với negative sampling.** Mô hình được huấn luyện trên một câu hỏi đơn giản: hai từ này có xuất hiện gần nhau không? Trong câu "I fed my cat" (tôi cho con mèo ăn), cặp (cat, fed) là thật. Một cặp như (cat, piano), tạo ra bằng cách lấy một từ ngẫu nhiên, gọi là cặp *âm* (negative). Mô hình phải trả lời có với cặp thứ nhất và không với cặp thứ hai.

Trong một cặp, từ thứ nhất gọi là **từ trung tâm**, từ thứ hai, một trong các từ lân cận của nó, gọi là **từ ngữ cảnh**. Mỗi từ $$w$$ có hai vector: $$v_w$$, dùng khi nó là từ trung tâm, và $$u_w$$, dùng khi nó là từ ngữ cảnh. Điểm của một cặp là tích vô hướng $$u_c^\top v_w$$, và hàm [[Sigmoid]] $$\sigma$$ biến điểm đó thành xác suất cặp này là thật. Với mỗi cặp thật $$(w, c)$$, tức hai từ cách nhau không quá vài từ, và $$k$$ từ ngẫu nhiên $$n_1, \dots, n_k$$, loss là

$$
\ell = -\log \sigma(u_c^\top v_w) - \sum_{i=1}^{k} \log \sigma(-u_{n_i}^\top v_w) .
$$

Với mọi điểm số $$s$$, $$\sigma(-s) = 1 - \sigma(s)$$, nên $$\sigma(-u_{n_i}^\top v_w)$$ là xác suất cặp ngẫu nhiên *không* phải là thật. Cả hai số hạng đều là trừ logarit của xác suất trả lời đúng. Nếu cặp thật được gán xác suất 0.1, số hạng thứ nhất là $$-\log 0.1 \approx 2.30$$; với xác suất 0.95, nó là $$-\log 0.95 \approx 0.05$$.

Huấn luyện thay đổi $$v_w$$ ra sao? Cần hai đạo hàm: $$\frac{d}{dx} \log \sigma(x) = 1 - \sigma(x)$$ và $$\frac{d}{dx} \log \sigma(-x) = -\sigma(x)$$. Theo [[Chain Rule|quy tắc chuỗi]], mỗi đạo hàm được nhân với gradient của điểm số $$u^\top v_w$$ theo $$v_w$$, chính là $$u$$. Vậy gradient theo vector trung tâm là

$$
\frac{\partial \ell}{\partial v_w} = -\big(1 - \sigma(u_c^\top v_w)\big)\, u_c + \sum_{i=1}^{k} \sigma(u_{n_i}^\top v_w)\, u_{n_i} .
$$

Một bước gradient $$v_w \leftarrow v_w - \eta\, \partial \ell / \partial v_w$$ trừ đi gradient này, nhân với tốc độ học $$\eta$$. Nó làm hai việc:

- **Kéo $$v_w$$ về phía vector ngữ cảnh thật $$u_c$$.** Lực kéo có độ mạnh $$1 - \sigma(u_c^\top v_w)$$. Nếu mô hình chỉ gán cho cặp thật xác suất 0.1, độ mạnh là $$1 - 0.1 = 0.9$$. Khi xác suất đã lên 0.95, độ mạnh chỉ còn 0.05.
- **Đẩy $$v_w$$ ra xa vector của các từ ngẫu nhiên.** Lực đẩy có độ mạnh $$\sigma(u_{n_i}^\top v_w)$$, nên một cặp ngẫu nhiên bị gán nhầm xác suất 0.7 sẽ bị đẩy ra xa với độ mạnh 0.7.

Qua nhiều lần cập nhật, vector của mỗi từ bị kéo về phía các vector ngữ cảnh của những từ hay đi cùng nó. "cat" và "dog" có chung ngữ cảnh ("fed", "pet", "vet": cho ăn, thú cưng, bác sĩ thú y), nên chúng bị kéo về cùng các đích và cuối cùng nằm gần nhau; còn "apple" xuất hiện cùng những từ khác, như "juice" (nước ép) hay "tree" (cây), nên bị kéo về phía các từ đó.

Skip-gram là một trong hai mô hình của bài báo word2vec gốc (Hình 2); mô hình còn lại, CBOW (continuous bag of words), dự đoán từ trung tâm từ các từ lân cận, thay vì dự đoán các từ lân cận từ từ trung tâm.

<figure class="nb-fig">
<img src="/assets/img/notebook/embeddings-word2vec.png" alt="Hai sơ đồ mạng. Bên trái, CBOW: bốn ô đầu vào w(t-2), w(t-1), w(t+1), w(t+2) có mũi tên đi vào một ô projection ghi SUM, ô này nối tới ô đầu ra w(t). Bên phải, Skip-gram: một ô đầu vào w(t) đi vào một ô projection, từ đó có mũi tên tới bốn ô đầu ra w(t-2), w(t-1), w(t+1), w(t+2)." width="600" loading="lazy">
<figcaption>Hình 2. Hai mô hình của word2vec. w(t) là từ ở vị trí t trong văn bản, nên w(t−2) là từ đứng trước nó hai vị trí. CBOW (bên trái) cộng vector của các từ xung quanh w(t−2) … w(t+2) rồi dự đoán từ trung tâm w(t); skip-gram (bên phải) dùng vector của từ trung tâm để dự đoán từng từ xung quanh. Ô ghi “projection” chỉ là phép tra embedding. Không có lớp ẩn nào với hàm kích hoạt, nên mỗi bước cần ít phép tính, và việc huấn luyện trên hàng tỉ từ trở nên khả thi. Negative sampling, tức loss ở trên, được giới thiệu trong một bài báo tiếp theo cùng năm.
<span class="nb-credit">Nguồn: Mikolov, Chen, Corrado and Dean (2013), <a href="https://arxiv.org/abs/1301.3781">Efficient Estimation of Word Representations in Vector Space</a>, Fig. 1.</span></figcaption>
</figure>

**Cùng cơ chế đó trong mô hình ngôn ngữ.** Một [[Language Models|mô hình ngôn ngữ]] dự đoán token tiếp theo, tức một từ hoặc một mẩu của từ, từ phần văn bản phía trước. Nó tóm tắt phần văn bản đó thành một vector $$h_t$$, và lớp đầu ra chấm điểm token $$j$$ bằng tích vô hướng $$e_j^\top h_t$$. Ở đây $$e_j$$ là một vector học được của token đó, không phải vector one-hot như ở trên. Hàm [[Softmax]] biến mọi điểm số thành các xác suất $$p_j$$, và loss là cross-entropy. Giá trị đích $$y_j$$ bằng 1 với token thực sự đứng tiếp theo và bằng 0 với mọi token khác. Khi đó gradient cho $$e_j$$ là $$(p_j - y_j)\, h_t$$, tức xác suất dự đoán trừ giá trị đích, nhân với $$h_t$$.

- Token đúng có $$y_j = 1$$. Nếu nó được dự đoán với xác suất 0.2, gradient là $$(0.2 - 1)\, h_t = -0.8\, h_t$$, và gradient descent đưa $$e_j$$ về phía $$h_t$$ với độ mạnh 0.8.
- Mọi token khác có $$y_j = 0$$. Một token sai được dự đoán với xác suất 0.5 sẽ có vector dịch ra xa $$h_t$$ với độ mạnh 0.5.

Những token đứng sau các đoạn văn bản giống nhau bị kéo về phía các $$h_t$$ giống nhau, nên rốt cuộc có vector giống nhau.

Giữa các phương pháp, chỉ có định nghĩa "ngữ cảnh" là khác nhau: word2vec dùng một cửa sổ gồm các từ lân cận, mô hình ngôn ngữ dùng toàn bộ phần văn bản phía trước token. [[CLIP]], một mô hình được huấn luyện trên các cặp gồm ảnh và chú thích của nó, dùng bức ảnh tương ứng làm ngữ cảnh của chú thích. Hình 3 cho thấy kết quả trong một mô hình nhỏ có token là từng chữ cái.

<figure class="nb-fig">
<img src="/assets/img/notebook/embeddings-makemore-2d.png" alt="Biểu đồ phân tán gồm 27 điểm có nhãn, là 26 chữ cái thường và một dấu chấm, đặt tại tọa độ embedding 2 chiều học được. Các nguyên âm a, e, i, o và u nằm cạnh nhau ở tận cùng bên trái; q nằm riêng ở tận cùng bên phải, g nằm riêng ở trên cùng, và dấu chấm ở gần đáy." width="400" loading="lazy">
<figcaption>Hình 3. Hình học sinh ra từ huấn luyện chứ không phải từ đặc trưng làm bằng tay: bảng embedding 2 chiều của một mô hình ngôn ngữ nhỏ ở mức ký tự (một MLP dự đoán chữ cái tiếp theo của một cái tên từ ba chữ cái trước đó) sau khi huấn luyện trên những cái tên lấy từ một danh sách khoảng 32,000 tên. Các nguyên âm, vốn xuất hiện trong ngữ cảnh giống nhau, nằm gần nhau; chữ hiếm q, và token “.” đánh dấu chỗ bắt đầu và kết thúc của một cái tên, nằm tách riêng.
<span class="nb-credit">Nguồn: Karpathy (2022), <a href="https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part2_mlp.ipynb">Neural Networks: Zero to Hero, makemore part 2 (MLP)</a>. MIT.</span></figcaption>
</figure>

## Embedding tĩnh và embedding theo ngữ cảnh {#static-versus-contextual-embeddings}
Bảng embedding cho mỗi token *một* vector duy nhất, bất kể ngữ cảnh. "bank" trong "river bank" (bờ sông) và trong "bank account" (tài khoản ngân hàng) nhận cùng một hàng, pha trộn cả hai nghĩa. Đó là embedding **tĩnh** (static).

Các lớp đứng sau bảng embedding có thể sửa được điều này. Trong một [[Transformer]], loại mạng đứng sau các mô hình ngôn ngữ ngày nay, các lớp [[Attention]] trộn thông tin từ các token xung quanh vào vector ở từng vị trí. Vì vậy sau vài lớp, vector ở vị trí của "bank", gọi là **trạng thái ẩn** (hidden state) của nó, sẽ khác nhau trong hai câu. Các trạng thái ẩn này là embedding **theo ngữ cảnh** (contextual), và các hệ thống tìm kiếm văn bản thường được xây trên chúng. Một hệ thống như vậy cần một vector cho cả một đoạn văn bản. Nó có thể lấy trung bình trạng thái ẩn của mọi token, hoặc thêm một token phụ vào văn bản rồi dùng trạng thái ẩn ở vị trí đó. Mô hình thường được huấn luyện thêm bằng [[Contrastive Learning]], cách làm kéo vector của các văn bản khớp nhau lại gần và đẩy các văn bản khác ra xa.

## Embedding trong mô hình ngôn ngữ {#embeddings-in-language-models}
Mô hình ngôn ngữ thường embed các **token** (các mảnh nhỏ hơn từ) chứ không phải cả từ, và nhiều mô hình dùng cùng một ma trận $$E$$ hai lần: một lần để tra các token đầu vào, và một lần nữa trong lớp đầu ra, nơi điểm của token tiếp theo $$j$$ là tích vô hướng giữa trạng thái ẩn cuối cùng và hàng $$j$$ của $$E$$. Cách này gọi là **weight tying** (dùng chung trọng số).

Nó tiết kiệm được cả một ma trận thứ hai, và điều đó quan trọng vì bảng embedding rất lớn. Một bộ từ vựng 50,000 token với $$d = 768$$ có $$50{,}000 \times 768 = 38.4$$ triệu tham số embedding, khoảng 154 MB với 4 byte cho mỗi số (số thực 32-bit). Trong các mô hình ngôn ngữ nhỏ, bảng embedding có thể chiếm tới một phần ba tổng số tham số.

## Tìm láng giềng gần nhất {#searching-for-nearest-neighbours}
Khi các phần tử đã nằm trong cùng một không gian vector, bài toán "tìm phần tử giống" trở thành "tìm vector gần nhất". Một công cụ tìm kiếm biến truy vấn thành một vector, so nó với các vector đã lưu của mọi tài liệu, rồi trả về [[k-Nearest Neighbors|các láng giềng gần nhất]] theo [[Cosine Similarity|độ tương đồng cosine]]. Một cửa hàng có thể làm như vậy với sản phẩm: vector của sản phẩm bạn đang xem chính là truy vấn. Với [[CLIP]], mô hình cho ảnh và văn bản các vector trong cùng một không gian, một truy vấn bằng chữ có thể tìm ra ảnh.

Có một điều cần lưu ý: embedding học từ văn bản cũng nhiễm những định kiến có trong văn bản đó. Nếu một chức danh nghề nghiệp chủ yếu xuất hiện gần "he" (anh ấy) trong dữ liệu huấn luyện, vector của nó sẽ nằm gần các từ chỉ nam giới hơn, và phép tìm láng giềng gần nhất sẽ trả về những kết quả có cùng định kiến.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Ba phần tử có embedding $$a = (1, 2, 2)$$, $$b = (2, 1, 2)$$ và $$c = (2, -2, 1)$$. Tính độ tương đồng cosine giữa $$a$$ với $$b$$ và giữa $$a$$ với $$c$$.</summary>

Cả ba vector đều có chuẩn bằng 3, vì $$1 + 4 + 4 = 4 + 1 + 4 = 4 + 4 + 1 = 9$$ và $$\sqrt{9} = 3$$. $$a \cdot b = 2 + 2 + 4 = 8$$, nên $$\cos(a, b) = 8/(3 \cdot 3) \approx 0.89$$. $$a \cdot c = 2 - 4 + 2 = 0$$, nên $$\cos(a, c) = 0$$: $$a$$ và $$c$$ vuông góc, giống như mọi cặp vector one-hot.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình ngôn ngữ có bộ từ vựng 32,000 token và $$d = 4096$$. Bảng embedding có bao nhiêu tham số, và một lớp đầu ra có ma trận riêng (không dùng weight tying) thêm vào bao nhiêu?</summary>

$$32{,}000 \times 4096 = 131{,}072{,}000$$, khoảng 131 triệu tham số (khoảng 262 MB với 2 byte mỗi số, như trong định dạng 16-bit bf16). Một lớp đầu ra riêng là thêm một ma trận cùng kích thước, nên dùng chung một ma trận tiết kiệm được 131 triệu tham số đó.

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
