---
title: CLIP
updated: 2027-01-02
order: 3
tags: [multimodal, vision]
aliases: [Contrastive Language-Image Pretraining, Zero-Shot Classification, SigLIP]
---
> **Vì sao quan trọng?** Một bộ phân loại ảnh được huấn luyện trên một danh sách lớp cố định, như 1,000 lớp của ImageNet, chỉ có thể trả lời bằng một trong các lớp đó. CLIP (Contrastive Language–Image Pre-training, 2021) thì học từ 400 triệu ảnh kèm chú thích thu thập trên web. Nó biến mỗi ảnh và mỗi đoạn văn bản thành một vector, và một bức ảnh cùng một đoạn văn bản khớp với nhau sẽ có vector giống nhau. Nhờ đó bạn có thể phân loại ảnh vào *bất kỳ* tập lớp nào bằng cách viết các lớp đó thành câu, và tìm ảnh bằng văn bản. Phần đọc ảnh của nó còn được dùng lại trong nhiều [[Vision-Language Models|vision-language model]], tức mô hình ngôn ngữ nhận cả ảnh làm đầu vào.

**Cần biết trước:** [[Contrastive Learning]] · [[Vision Transformer]] · [[Transformer]] · [[Embeddings]] · [[Cosine Similarity]] · [[Softmax]] · [[Tokenization]]<br>**Đọc tiếp:** [[Vision-Language Models]] · [[Retrieval-Augmented Generation]] · [[Multiple Instance Learning]] · [[Transfer Learning]]
{: .nb-path}

## Học từ chú thích ảnh {#learning-from-captions}
Chú thích ảnh trên web có thể dùng làm nhãn miễn phí. Một bức ảnh đăng kèm dòng "chú chó golden retriever của tôi đang bắt đĩa bay" đã có sẵn mô tả nội dung của nó, dù nhiều chú thích khác thì mơ hồ hoặc sai.

Một cách tận dụng chúng là huấn luyện mô hình viết chú thích cho mỗi ảnh, từng từ một. Việc này khó, vì một bức ảnh có thể được mô tả theo nhiều cách mà mô hình phải đoán đúng từng từ. CLIP đặt ra một nhiệm vụ dễ hơn, một trò ghép cặp. Lấy một batch gồm $$N$$ ảnh cùng $$N$$ chú thích của chúng, xáo trộn các chú thích, rồi hỏi: chú thích nào thuộc về ảnh nào? Đây chính là [[Contrastive Learning|contrastive learning]] (học tương phản), phương pháp huấn luyện mạng tìm ra phần tử cùng cặp trong số nhiều phần tử khác. Ở bài đó, một cặp là hai phiên bản biến đổi của cùng một ảnh. Ở đây, một cặp là một bức ảnh và một câu văn.

<figure class="nb-fig">
<img src="/assets/img/notebook/clip-contrastive-efficiency.svg" alt="Biểu đồ đường thể hiện độ chính xác zero-shot trên ImageNet (0 đến 40 phần trăm) theo số ảnh đã xử lý (2 triệu đến 400 triệu). Đường bag-of-words tương phản (CLIP) tăng nhanh nhất, lên khoảng 41 phần trăm, đường dự đoán bag-of-words đạt khoảng 27, còn mô hình ngôn ngữ Transformer khoảng 16. Các mũi tên đánh dấu khoảng cách hiệu quả 3 lần giữa hai đường dưới và 4 lần giữa cách dự đoán và cách tương phản." width="480" loading="lazy">
<figcaption>Hình 1. Vì sao CLIP ghép chú thích thay vì viết ra chúng. Biểu đồ so sánh ba nhiệm vụ huấn luyện trên cùng dữ liệu. Mô hình xanh dương dự đoán chú thích từng từ một. Mô hình cam chỉ dự đoán chú thích có những từ nào, không kể thứ tự ("túi từ", bag of words). Mô hình xanh lá ghép ảnh với chú thích. Trục đứng là độ chính xác trên ImageNet khi không hề huấn luyện bằng nhãn của tập này ([zero-shot](#zero-shot-classification), giải thích ở phần dưới); trục ngang là số ảnh đã xử lý khi huấn luyện. Để đạt cùng độ chính xác, mô hình cam cần khoảng một phần ba số ảnh mà mô hình xanh dương cần, còn mô hình xanh lá cần khoảng một phần tư số ảnh mà mô hình cam cần.
<span class="nb-credit">Nguồn: Radford và cộng sự (2021), <a href="https://arxiv.org/abs/2103.00020">Learning Transferable Visual Models From Natural Language Supervision</a>, Hình 2.</span></figcaption>
</figure>

## Hai encoder, một không gian {#two-encoders-one-space}
CLIP có hai mạng. **Image encoder** $$f_I$$ là một ResNet (một loại CNN phổ biến) hoặc một [[ViT]], biến ảnh $$x_i$$ thành một vector. **Text encoder** $$f_T$$ là một [[Transformer]]. Nó đọc chú thích $$t_j$$, và đầu ra của nó tại token cuối cùng, một token đặc biệt đánh dấu hết văn bản, là vector của cả chú thích. Hai vector này có thể có số thành phần khác nhau và mang ý nghĩa khác nhau, nên chưa so sánh được. Hai ma trận học được, $$W_I$$ cho ảnh và $$W_T$$ cho văn bản, biến cả hai thành các vector có cùng số thành phần $$d$$. Sau đó mỗi vector được chia cho độ dài của chính nó, để mọi vector đều có độ dài 1:

$$
u_i = \frac{W_I f_I(x_i)}{\lVert W_I f_I(x_i) \rVert}, \qquad v_j = \frac{W_T f_T(t_j)}{\lVert W_T f_T(t_j) \rVert}, \qquad \ell_{ij} = \frac{u_i^\top v_j}{\tau} .
$$

Vì cả hai vector có độ dài 1, tích vô hướng $$u_i^\top v_j$$ của chúng chính là [[Cosine Similarity|cosine similarity]] giữa ảnh $$i$$ và chú thích $$j$$: gần 1 nếu chúng cùng hướng, bằng 0 nếu vuông góc. Chia nó cho nhiệt độ $$\tau$$, một số dương nhỏ được bàn đến ở [phần dưới](#the-learned-temperature), ta được điểm số (logit) $$\ell_{ij}$$. Điểm số của mọi cặp tạo thành một bảng có $$N$$ hàng cho các ảnh và $$N$$ cột cho các chú thích. Chú thích $$i$$ thuộc về ảnh $$i$$, nên các cặp đúng nằm trên đường chéo.

<figure class="nb-fig">
<svg viewBox="0 0 640 250" width="640" role="img" aria-label="CLIP: N chú thích đi qua text encoder và N ảnh đi qua image encoder cho ra một ma trận tương đồng N × N, với các cặp đúng nằm trên đường chéo">
<text class="t" x="20" y="34">N chú thích</text>
<line class="ax" x1="92" y1="30" x2="116" y2="30"/><path class="ax" d="M109,26 L116,30 L109,34"/>
<rect class="fm" x="120" y="12" width="140" height="36"/><text class="t tc" x="190" y="35">text encoder</text>
<path class="ax" d="M260,30 H405 V64"/><path class="ax" d="M401,57 L405,64 L409,57"/>
<text class="t" x="20" y="164">N ảnh</text>
<line class="ax" x1="86" y1="160" x2="116" y2="160"/><path class="ax" d="M109,156 L116,160 L109,164"/>
<rect class="fm" x="120" y="142" width="140" height="36"/><text class="t tc" x="190" y="165">image encoder</text>
<line class="ax" x1="260" y1="160" x2="286" y2="160"/><path class="ax" d="M279,156 L286,160 L279,164"/>
<text class="t tc" x="355" y="80">T₁</text><text class="t tc" x="405" y="80">T₂</text><text class="t tc" x="455" y="80">T₃</text>
<text class="t tc" x="306" y="114">I₁</text><text class="t tc" x="306" y="164">I₂</text><text class="t tc" x="306" y="214">I₃</text>
<rect class="f3" x="330" y="88" width="50" height="50" fill-opacity="0.5"/><rect class="fm" x="380" y="88" width="50" height="50"/><rect class="fm" x="430" y="88" width="50" height="50"/>
<rect class="fm" x="330" y="138" width="50" height="50"/><rect class="f3" x="380" y="138" width="50" height="50" fill-opacity="0.5"/><rect class="fm" x="430" y="138" width="50" height="50"/>
<rect class="fm" x="330" y="188" width="50" height="50"/><rect class="fm" x="380" y="188" width="50" height="50"/><rect class="f3" x="430" y="188" width="50" height="50" fill-opacity="0.5"/>
<path class="cm" d="M330,88 H480 V238 H330 Z M380,88 V238 M430,88 V238 M330,138 H480 M330,188 H480"/>
<text class="ts tc" x="355" y="117">I₁·T₁</text><text class="ts tc" x="405" y="117">I₁·T₂</text><text class="ts tc" x="455" y="117">I₁·T₃</text>
<text class="ts tc" x="355" y="167">I₂·T₁</text><text class="ts tc" x="405" y="167">I₂·T₂</text><text class="ts tc" x="455" y="167">I₂·T₃</text>
<text class="ts tc" x="355" y="217">I₃·T₁</text><text class="ts tc" x="405" y="217">I₃·T₂</text><text class="ts tc" x="455" y="217">I₃·T₃</text>
<text class="ts" x="495" y="110">xanh lá = cặp đúng</text>
<text class="ts" x="495" y="140">hàng: ảnh → văn bản</text>
<text class="ts" x="495" y="160">cột: văn bản → ảnh</text>
<text class="ts" x="495" y="190">loss = trung bình của</text>
<text class="ts" x="495" y="205">hai cross-entropy</text>
</svg>
<figcaption>Hình 2. Huấn luyện CLIP với N = 3. I₁ đến I₃ là vector của các ảnh, T₁ đến T₃ là vector của các chú thích (u và v trong công thức). Mỗi ô chứa độ tương đồng của một ảnh và một chú thích. Mỗi hàng là một bài toán phân loại, "chú thích nào thuộc về ảnh này?", và mỗi cột cũng vậy, "ảnh nào thuộc về chú thích này?". Đáp án đúng nằm trên đường chéo. Mọi ô khác là một cặp sai, gọi là mẫu âm (negative).</figcaption>
</figure>

## InfoNCE đối xứng {#symmetric-infonce}
InfoNCE là loss của contrastive learning: softmax biến điểm số của mọi ứng viên thành xác suất, và loss là âm logarit của xác suất dành cho phần tử đúng cặp. CLIP dùng nó theo cả hai chiều. Với mỗi ảnh, nó lấy softmax theo hàng để tìm chú thích đúng, *và* với mỗi chú thích, nó lấy softmax theo cột để tìm ảnh đúng. Loss là trung bình của cả $$2N$$ bài toán này:

$$
\mathcal{L} = \frac{1}{2N} \sum_{i=1}^{N} \left[ -\log \frac{e^{\ell_{ii}}}{\sum_{j} e^{\ell_{ij}}} \;-\; \log \frac{e^{\ell_{ii}}}{\sum_{j} e^{\ell_{ji}}} \right] .
$$

Phân số thứ nhất thuộc về ảnh $$i$$: mẫu số của nó chạy dọc theo hàng $$i$$. Phân số thứ hai thuộc về chú thích $$i$$: mẫu số của nó chạy dọc theo cột $$i$$. Trong code, đây là hàm cross-entropy thông thường được gọi hai lần trên cùng một bảng, một lần theo hàng và một lần theo cột. Lớp đúng của hàng 0 là cột 0, của hàng 1 là cột 1, cứ thế tiếp tục, nên các nhãn là $$0, 1, \dots, N-1$$.

## Nhiệt độ được học {#the-learned-temperature}
Các cosine của CLIP nhỏ và nằm sát nhau. Giả sử một bức ảnh chó có cosine 0.32 với chú thích của chính nó, và 0.18 và 0.12 với hai chú thích sai (ví dụ ở phần dưới dùng lại các giá trị tự đặt này). Đưa thẳng các số này vào softmax thì được các xác suất 0.37, 0.32 và 0.30, gần như hòa nhau cả ba. Nếu trước đó chia các cosine cho $$\tau = 0.05$$, các điểm số thành 6.4, 3.6 và 2.4, còn các xác suất thành 0.93, 0.06 và 0.02. Nhiệt độ quyết định một chênh lệch nhỏ về cosine có ảnh hưởng đến đâu.

CLIP không chọn con số này bằng tay. $$\tau$$ là một tham số được huấn luyện cùng với các trọng số, bắt đầu từ 0.07. Mô hình lưu logarit của nó, vì khi đó $$\tau = e^{\text{(stored number)}}$$ luôn dương. Nó cũng giới hạn $$1/\tau$$ không quá 100, vì giá trị lớn hơn làm huấn luyện mất ổn định. Trong các mô hình CLIP đã huấn luyện, $$1/\tau$$ đã chạm giới hạn này, nên $$\tau = 0.01$$ và điểm số bằng cosine nhân 100.

## Tính tay với ba cặp ảnh–chú thích {#three-imagecaption-pairs-by-hand}
Ba ảnh (chó, mèo, hổ) cùng các chú thích của chúng ("a dog catching a frisbee", nghĩa là chó bắt đĩa bay; "a cat asleep on a sofa", mèo ngủ trên sofa; "a tiger in tall grass", hổ trong đám cỏ cao). Các hàng của bảng $$S$$ là ảnh, các cột là chú thích, đều theo thứ tự này. Các cosine trong bảng là tự đặt, nhưng có độ lớn như CLIP thường cho, khoảng 0.1 đến 0.35. Với $$\tau = 0.05$$, chia cho $$\tau$$ cũng là nhân với 20:

$$
S = \begin{pmatrix} 0.32 & 0.18 & 0.12 \\ 0.20 & 0.30 & 0.15 \\ 0.10 & 0.24 & 0.28 \end{pmatrix} \;\Rightarrow\; \frac{S}{\tau} = \begin{pmatrix} 6.4 & 3.6 & 2.4 \\ 4.0 & 6.0 & 3.0 \\ 2.0 & 4.8 & 5.6 \end{pmatrix} .
$$

1. **Ảnh → văn bản (theo hàng).** Hàng 1 là ảnh con chó. Softmax của nó chia $$e^{6.4} = 601.8$$ cho tổng của hàng, $$601.8 + 36.6 + 11.0 = 649.4$$, nên chú thích của chính nó nhận xác suất $$0.927$$. Tính tương tự cho ảnh mèo và ảnh hổ, ta được $$0.844$$ và $$0.677$$. Các loss $$-\log p$$ là $$0.076, 0.170, 0.390$$, trung bình $$0.212$$. Ảnh con hổ có loss lớn nhất, vì chú thích về con mèo chiếm mất 0.304 xác suất của nó.
2. **Văn bản → ảnh (theo cột).** Cột 1 là chú thích về con chó. Ảnh con chó chiếm $$e^{6.4} = 601.8$$ trên tổng $$601.8 + 54.6 + 7.4 = 663.8$$, nên $$p = 0.907$$. Ba chú thích cho ảnh của chính mình các xác suất $$0.907, 0.718, 0.897$$. Các loss là $$0.098, 0.331, 0.109$$, trung bình $$0.179$$. Ở chiều này, chú thích về con mèo có loss lớn nhất, vì ảnh con hổ cũng khớp với nó: cosine của ảnh hổ với chú thích đó là 0.24, so với 0.30 của ảnh mèo.
3. **Loss đối xứng:** $$(0.212 + 0.179)/2 = 0.196$$. Một mô hình đoán mò cho mỗi ứng viên trong ba ứng viên xác suất 1/3 và có loss $$\log 3 = 1.099$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="contrastive" data-config='{"rows":["dog photo","cat photo","tiger photo","car photo"],"cols":["a dog catching a frisbee","a cat asleep on a sofa","a tiger in tall grass","a red car on a street"],"sim":[[0.32,0.18,0.12,0.08],[0.20,0.30,0.15,0.09],[0.10,0.24,0.28,0.07],[0.06,0.08,0.05,0.29]],"temperature":0.05,"title_rows":"images","title_cols":"captions"}'></div>
<figcaption>Thử xem: đây là ví dụ vừa tính ở trên, thêm một chiếc ô tô. Nhấp vào hàng con hổ để thấy chú thích về con mèo cạnh tranh với nó. Giảm nhiệt độ xuống 0.01 (CLIP đã huấn luyện) thì mỗi hàng dồn gần hết xác suất vào một chú thích. Tăng lên 0.07 (CLIP lúc bắt đầu huấn luyện) thì các xác suất trải ra và loss tăng lên.</figcaption>
</figure>

## Huấn luyện ở quy mô web {#training-at-web-scale}
Mô hình gốc được huấn luyện trên 400 triệu cặp ảnh–chú thích với batch 32,768, nên mỗi ảnh được so với chú thích của chính nó và 32,767 chú thích sai. Text encoder là một Transformer có 63 triệu tham số. Tokenizer của nó dùng byte-pair encoding (BPE, xem [[Tokenization]]), cách cắt văn bản thành các mẩu lấy từ một danh sách khoảng 49,000 token. Mỗi chú thích có tối đa 76 token (code được công bố có 77 vị trí, tính cả token mở đầu và token kết thúc), phần dài hơn bị cắt bỏ. Image encoder tốt nhất là ViT-L/14, tức ViT cỡ "Large" với patch 14×14, trên ảnh 336×336 pixel.

Kích thước batch là một phần của phương pháp. Nó quyết định mỗi ảnh được so với bao nhiêu chú thích sai. Với batch 256 chỉ có 255 chú thích sai, ít cái nào giống chú thích đúng, và mô hình có thể tìm ra cặp mà không cần để ý chi tiết (bài [[Contrastive Learning]] tính điều này bằng con số). Một loss khác, [SigLIP](#siglip) ở bên dưới, chỉ cần batch nhỏ hơn.

## Phân loại zero-shot {#zero-shot-classification}
CLIP so sánh được bất kỳ ảnh nào với bất kỳ câu văn nào, mà một lớp thì có thể viết thành câu. Để biết một bức ảnh chụp chó hay mèo, hãy dùng text encoder tính vector của "a photo of a dog" và "a photo of a cat", rồi chọn câu có vector giống vector của bức ảnh nhất. Bạn không cần huấn luyện trên một ví dụ có nhãn nào của các lớp này. Vì vậy nó được gọi là **phân loại zero-shot** (zero-shot classification).

Tổng quát, có $$C$$ lớp, đánh số $$c = 1, \dots, C$$. Đặt mỗi tên lớp vào một câu như "a photo of a {class}.", gọi là **prompt**, và gọi $$v_c$$ là vector của nó từ text encoder. Gọi $$u$$ là vector của ảnh $$x$$. Xác suất để ảnh thuộc lớp $$c$$ là softmax trên điểm số của mọi lớp:

$$
p(y = c \mid x) = \frac{\exp(u^\top v_c / \tau)}{\sum_{c'=1}^{C} \exp(u^\top v_{c'} / \tau)} .
$$

Công thức này có cùng dạng với một bộ phân loại tuyến tính dùng [[Softmax]] thông thường, vốn cũng chấm điểm mỗi lớp bằng tích vô hướng với một vector trọng số. Ở đó, các vector trọng số được học từ ảnh có nhãn; ở đây, text encoder tính chúng từ tên lớp.

Mô hình CLIP tốt nhất, ViT-L/14 trên ảnh 336 pixel, đạt độ chính xác top-1 76.2% trên ImageNet theo cách này (lớp có điểm cao nhất là lớp đúng với 76.2% số ảnh kiểm tra). Một ResNet-50 được huấn luyện trên 1.28 triệu ảnh ImageNet có nhãn cũng đạt khoảng chừng đó. CLIP không dùng nhãn nào trong số ấy.

<figure class="nb-fig">
<img src="/assets/img/notebook/clip-zero-shot-overview.png" alt="Sơ đồ ba phần. (1) Contrastive pre-training: một text encoder và một image encoder tạo ra các vector T1 đến TN và I1 đến IN, tạo thành một lưới N x N các tích vô hướng với đường chéo được tô nổi. (2) Create dataset classifier from label text: các tên lớp như plane, car, dog và bird được chèn vào 'A photo of a {object}.' và được text encoder embed thành T1 đến TN. (3) Use for zero-shot prediction: một ảnh con chó được embed thành I1, so sánh với mọi T, và điểm số cao nhất chọn ra 'A photo of a dog.'" width="680" loading="lazy">
<figcaption>Hình 3. Phương pháp từ lúc huấn luyện đến lúc dự đoán. (1) Huấn luyện trên các cặp khớp nhau, như trong Hình 2. (2) Để tạo bộ phân loại, mỗi tên lớp được đặt vào một prompt, và text encoder biến nó thành một vector. (3) Image encoder biến một ảnh mới thành một vector, và ảnh được gán vào lớp có vector prompt cho tích vô hướng lớn nhất với nó.
<span class="nb-credit">Nguồn: Radford và cộng sự (2021), <a href="https://arxiv.org/abs/2103.00020">Learning Transferable Visual Models From Natural Language Supervision</a>, Hình 1.</span></figcaption>
</figure>

**Cách viết prompt làm thay đổi kết quả.** Chú thích trên web thường là câu, nên một từ đơn lẻ như "dog" là đầu vào lạ đối với text encoder. Trong bài báo, viết "a photo of a dog." thay cho "dog", và tương tự với mọi lớp, làm độ chính xác trên ImageNet tăng 1.3 điểm phần trăm. Viết 80 prompt khác nhau cho mỗi lớp ("a photo of a big {class}.", "a photo of a small {class}.", ...) rồi lấy trung bình các vector của chúng tăng thêm 3.5 điểm nữa. Cách này gọi là prompt ensembling. Những tên lớp có hai nghĩa cần thêm ngữ cảnh: "crane" có thể là con sếu hay cần cẩu, "boxer" có thể là giống chó hay võ sĩ quyền anh.

**Tính tay một dự đoán zero-shot.** Giả sử một ảnh chó mới có cosine $$(0.31, 0.26, 0.17)$$ với "a photo of a dog", "a photo of a cat" và "a photo of a car". Mô hình đã huấn luyện nhân chúng với $$1/\tau = 100$$, nên các điểm số là $$(31, 26, 17)$$. Softmax chỉ phụ thuộc vào hiệu giữa các điểm số, nên ta có thể trừ 31 ở mỗi số và dùng $$(0, -5, -14)$$:

$$
p = \frac{(1,\ e^{-5},\ e^{-14})}{1 + e^{-5} + e^{-14}} = (0.993,\ 0.007,\ 0.000) .
$$

Cosine của chó và mèo chỉ chênh nhau 0.05, vậy mà mô hình chắc chắn 99% là "dog". Với $$\tau = 0.07$$, giá trị lúc bắt đầu huấn luyện, cùng các cosine đó sẽ cho $$(0.615, 0.301, 0.083)$$. Thứ tự các lớp vẫn vậy, nhưng các xác suất khác hẳn. Vì thế đừng đọc con số 99% thành "đúng 99 trên 100 trường hợp"; muốn biết có đúng vậy không thì phải kiểm tra trên dữ liệu có nhãn.

## SigLIP {#siglip}
Trong loss của CLIP, mỗi cặp phụ thuộc vào cả batch: mỗi softmax cần đủ một hàng hoặc một cột các độ tương đồng. Khi batch được chia ra nhiều GPU, trước hết mỗi GPU phải gom embedding từ tất cả các GPU khác. **SigLIP** (2023) tránh việc này bằng cách đặt một câu hỏi có/không riêng cho từng ô trong $$N^2$$ ô: "ảnh này và chú thích này có đi với nhau không?"

**Cách chấm một ô.** Nhân cosine với một số học được $$t$$ (đóng vai trò của $$1/\tau$$ trong CLIP), cộng một số học được $$b$$, gọi là bias, rồi đưa kết quả $$s$$ qua hàm [[Sigmoid|sigmoid]] $$\sigma(s) = 1/(1 + e^{-s})$$, hàm biến mọi số thành một xác suất từ 0 đến 1. Đó là xác suất của câu trả lời "có". Lấy các cosine $$S$$ của ba cặp ở trên và, cho ví dụ này, $$t = 20$$ và $$b = -5$$. Sigmoid lớn hơn một nửa khi đầu vào dương, ở đây là khi $$20 \cdot \text{cosine} > 5$$. Vậy một cặp được coi là khớp nếu cosine của nó trên $$5/20 = 0.25$$.

- **Ảnh con hổ với chú thích của chính nó** (đáp án đúng: có). Cosine của chúng là 0.28. Điểm số là $$20 \cdot 0.28 - 5 = 0.6$$, xác suất của "có" là $$\sigma(0.6) = 0.646$$, và loss là $$-\log 0.646 = 0.44$$.
- **Ảnh con hổ với chú thích về con mèo** (đáp án đúng: không). Cosine của chúng là 0.24. Điểm số là $$20 \cdot 0.24 - 5 = -0.2$$ và xác suất của "có" là $$\sigma(-0.2) = 0.450$$. Vậy đáp án đúng "không" có xác suất $$1 - 0.450$$, và loss là $$-\log(1 - 0.450) = 0.60$$. Đây là loss lớn nhất trong chín ô.

Loss của CLIP cũng gặp khó với ảnh con hổ và chú thích về con mèo. Khác biệt là ở đây loss của ô này chỉ cần cosine của chính nó, không cần cosine nào khác.

**Loss đầy đủ** cộng tất cả $$N^2$$ ô rồi chia cho $$N$$. Một cặp đúng có điểm số $$s$$ thì có loss $$-\log \sigma(s)$$, một cặp sai thì có loss $$-\log(1 - \sigma(s))$$. Vì $$1 - \sigma(s) = \sigma(-s)$$, cả hai trường hợp gói được vào một công thức với dấu $$z_{ij}$$, bằng $$+1$$ với cặp đúng và $$-1$$ với cặp sai:

$$
\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{j=1}^{N} \log \sigma\big( z_{ij}\, (t\, u_i^\top v_j + b) \big), \qquad z_{ij} = \begin{cases} +1 & i = j \\ -1 & i \ne j \end{cases}
$$

Chỉ $$N$$ trong số $$N^2$$ ô là cặp đúng, nên gần như mọi đáp án đúng đều là "không". Vì vậy $$b$$ khởi đầu ở $$-10$$. Giá trị này làm gần như mọi điểm số âm rõ rệt, nên ngay từ đầu mô hình trả lời "không" ở gần như mọi ô và không phải tốn những bước đầu tiên để học điều đó.

**Điều này thay đổi gì khi huấn luyện.** Không ô nào cần đến các ô khác, nên bảng có thể được tính từng khối, và không GPU nào phải giữ cả bảng. Batch nhỏ hơn cũng đủ. Trong bài báo, sigmoid loss đạt kết quả tốt nhất với batch khoảng 32,000 cặp, còn softmax loss cần khoảng 98,000 mà vẫn không vượt được nó.

**Điều này thay đổi gì lúc test.** Softmax trên các prompt luôn có tổng bằng 1, nên một lớp vẫn nhận xác suất cao kể cả khi không prompt nào khớp với ảnh. Sigmoid thì chấm riêng từng prompt và có thể cho tất cả xác suất thấp.

SigLIP và phiên bản kế tiếp SigLIP 2 (2025, được huấn luyện với thêm các nhiệm vụ như viết chú thích) là image encoder của nhiều [[Vision-Language Models|vision-language model]] có trọng số công khai, trong đó có PaliGemma, Gemma 3 và Qwen3-VL.

## Những chỗ CLIP còn yếu {#where-clip-falls-short}
- **Nó nhận ra sự vật tốt hơn nhận ra quan hệ giữa chúng.** Từ vector của một chú thích, ta biết khá chắc những thứ nào được nhắc đến, nhưng kém chắc hơn về việc chúng liên hệ với nhau ra sao. Vì vậy CLIP hay sai khi đếm vật, khi phân biệt "cái cốc bên trái cái đĩa" với "cái đĩa bên trái cái cốc", hay khi gặp các từ như "không" và "không có". Điểm yếu này gọi là **khả năng kết hợp ngữ nghĩa (compositionality)** kém.
- **Nó biết rất ít về những ảnh hiếm gặp trên web.** Ít chú thích trên web mô tả ảnh hiển vi, ảnh X-quang hay ảnh kiểm tra trong nhà máy. CLIP zero-shot yếu với những ảnh này. Dùng thuật ngữ chuyên ngành trong prompt có thể cải thiện kết quả, và một mô hình được huấn luyện trên loại ảnh đó cũng vậy.

Điểm yếu thứ hai liên quan đến *nội dung* mà chú thích trên web không bao phủ. Thay đổi về *phong cách* thì khác. CLIP zero-shot nhận ra những vật thể quen thuộc trong tranh vẽ, ở chỗ lạ và trong những bức ảnh khó tốt hơn nhiều so với một mô hình được huấn luyện bằng nhãn ImageNet, dù cả hai có cùng độ chính xác trên chính ImageNet (Hình 4).

<figure class="nb-fig">
<img src="/assets/img/notebook/clip-robustness-bananas.jpg" alt="Bảng gồm sáu hàng ảnh quả chuối: ImageNet, ImageNetV2, ImageNet-R (tranh hoạt hình, đồ chơi, tranh vẽ), ObjectNet (chuối ở những chỗ và tư thế bất thường), ImageNet Sketch (tranh vẽ bút chì) và ImageNet-A (ảnh tự nhiên khó). Các cột bên phải cho độ chính xác top-1 của một ResNet-101 huấn luyện trên ImageNet và của CLIP zero-shot: 76.2 và 76.2, 64.3 và 70.1, 37.7 và 88.9, 32.6 và 72.3, 25.2 và 60.2, 2.7 và 77.1." width="560" loading="lazy">
<figcaption>Hình 4. Vật thể đời thường trong những phong cách và bối cảnh khác. Mỗi hàng là một tập dữ liệu kiểm tra, minh họa bằng vài quả chuối trong đó; các con số là độ chính xác trên toàn bộ tập, trước hết của một ResNet-101 huấn luyện trên ImageNet, sau đó của mô hình CLIP zero-shot tốt nhất. Trên ImageNet cả hai đều đạt 76.2% (hàng trên cùng). Trên tranh phác thảo, ResNet tụt xuống 25.2% và CLIP xuống 60.2%. Trên ImageNet-A, gồm những bức ảnh được chọn vì các mô hình ImageNet nhận sai, ResNet đạt 2.7% còn CLIP đạt 77.1%.
<span class="nb-credit">Nguồn: Radford và cộng sự (2021), <a href="https://arxiv.org/abs/2103.00020">Learning Transferable Visual Models From Natural Language Supervision</a>, Hình 13 (bên phải).</span></figcaption>
</figure>

Với ảnh chuyên ngành, ta có thể huấn luyện cùng loại mô hình trên những cặp khác. Chẳng hạn trong y khoa, các mô hình kiểu CLIP đã được huấn luyện trên ảnh X-quang ghép với văn bản báo cáo của chúng, và trên ảnh hiển vi ghép với chú thích lấy từ sách giáo khoa và bài báo khoa học. Chúng cho phép phân loại zero-shot và tìm ảnh bằng văn bản với những loại ảnh mà CLIP huấn luyện trên web biết rất ít.

## CLIP như một thành phần nền tảng {#clip-as-a-building-block}
- **Đưa ảnh vào mô hình ngôn ngữ.** [[Vision-Language Models]] như LLaVA lấy ViT của CLIP làm image encoder và đưa các vector mà nó tính cho từng patch vào một mô hình ngôn ngữ. Nhiều mô hình mới hơn dùng SigLIP.
- **Tìm ảnh bằng văn bản.** Biến một truy vấn văn bản thành vector, rồi tìm những ảnh có vector đạt [[Cosine Similarity]] cao nhất với nó. Trong [[Retrieval-Augmented Generation]], các ảnh tìm được sau đó được đưa cho mô hình ngôn ngữ làm đầu vào bổ sung để trả lời.
- **Sinh ảnh từ văn bản.** [[Diffusion Models]] vẽ ảnh theo prompt cần prompt ở dạng vector. Các phiên bản Stable Diffusion đầu tiên lấy chúng từ text encoder của CLIP. Stable Diffusion 3 lấy từ hai text encoder CLIP và T5, một mô hình ngôn ngữ của Google. Các mô hình mới hơn như FLUX.2 và Qwen-Image thì dùng một vision–language model.
- **Làm sạch dữ liệu huấn luyện.** Trong các tập dữ liệu ảnh–văn bản thu thập từ web, những cặp có độ tương đồng CLIP thấp thường bị loại, vì văn bản có lẽ không mô tả bức ảnh.
- **Ảnh rất lớn.** Một ảnh quá lớn để đưa qua encoder một lần có thể được cắt thành các ô (tile). Một mô hình CLIP được huấn luyện trên loại ảnh đó chấm điểm từng ô theo prompt của các lớp, rồi các điểm số được gộp thành một dự đoán cho cả bức ảnh, như trong [[Multiple Instance Learning]].

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một ảnh có cosine $$(0.30, 0.20, 0.10)$$ với các prompt của "cat", "dog" và "car". Với $$1/\tau = 10$$, xác suất zero-shot của từng lớp là bao nhiêu?</summary>

Nhân các cosine với 10, ta được các điểm số $$(3, 2, 1)$$. Hàm mũ của chúng là $$e^3 = 20.09$$, $$e^2 = 7.39$$ và $$e^1 = 2.72$$, tổng khoảng $$30.19$$. Chia từng số cho tổng: $$p = (0.665,\ 0.245,\ 0.090)$$. Mô hình đoán "cat".

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao CLIP huấn luyện với batch 32,768 chứ không phải vài trăm cặp?</summary>

Mọi ô ngoài đường chéo của ma trận $$N \times N$$ đều là mẫu âm, nên kích thước batch quyết định mỗi ảnh phải thắng bao nhiêu chú thích sai: ở đây là 32,767. Với vài trăm cặp, ít chú thích sai nào giống chú thích đúng, nên mô hình có thể thắng mà không cần học những khác biệt nhỏ. Loss khi đoán mò cho thấy batch lớn khó hơn bao nhiêu: $$\log N$$ là 5.55 với $$N = 256$$ và 10.40 với $$N = 32{,}768$$ (xem [Huấn luyện ở quy mô web](#training-at-web-scale)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đồng nghiệp giảm $$\tau$$ lúc test, mong CLIP zero-shot chọn đúng lớp nhiều lần hơn. Có được không?</summary>

Không. Chia mọi logit cho cùng một số dương $$\tau$$ thì thứ tự của chúng giữ nguyên, nên lớp đứng đầu không bao giờ đổi; chỉ độ tự tin thay đổi. Trong ví dụ zero-shot ở trên, các cosine 0.31, 0.26 và 0.17 cho "dog" xác suất 0.993 khi $$\tau = 0.01$$ và 0.615 khi $$\tau = 0.07$$, và "dog" đứng đầu cả hai lần.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn cần xếp ảnh vào ba lớp "crane", "heron" và "stork" mà không có ví dụ nào có nhãn. Bạn dựng bộ phân loại bằng CLIP thế nào, và điều gì có thể sai?</summary>

Viết một hoặc vài prompt cho mỗi lớp, như "a photo of a {class}.", dùng text encoder biến chúng thành vector, rồi lấy trung bình các vector của từng lớp. Dùng image encoder biến mỗi bức ảnh thành vector, và gán nó vào lớp có vector đạt cosine cao nhất với nó. "Crane" mơ hồ (con sếu hay cần cẩu), nên hãy thêm ngữ cảnh vào prompt, chẳng hạn "a photo of a crane, a type of bird."

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Có thể dựa vào độ tương đồng của CLIP để phân biệt "a dog to the left of a cat" với "a cat to the left of a dog" không?</summary>

Không đáng tin. Hai câu này nhắc đến cùng những thứ, một con chó, một con mèo và "bên trái", mà vector của CLIP chủ yếu cho biết những thứ nào được nhắc đến, chứ ít cho biết chúng liên hệ với nhau ra sao. Vì vậy hai câu có vector rất giống nhau. Đếm số lượng và phủ định là điểm yếu cũng vì lý do đó (xem [Những chỗ CLIP còn yếu](#where-clip-falls-short)).

</details>

## Tìm hiểu thêm {#learn-more}
- [Radford et al., Learning Transferable Visual Models From Natural Language Supervision (CLIP)](https://arxiv.org/abs/2103.00020): xem Hình 1 về phương pháp và bộ phân loại zero-shot, đoạn mã giả kiểu NumPy của hàm loss, và các phần về prompt engineering và độ bền vững (robustness).
- Lilian Weng, Lil'Log: các bài [Contrastive Representation Learning](https://lilianweng.github.io/posts/2021-05-31-contrastive/) và [Generalized Visual Language Models](https://lilianweng.github.io/posts/2022-06-09-vlm/) đặt CLIP vào bối cảnh các phương pháp liên quan.
- [Chen et al., SimCLR](https://arxiv.org/abs/2002.05709): contrastive learning chỉ dùng ảnh, trong đó cả hai view đến từ cùng một ảnh.
- [Zhai et al., Sigmoid Loss for Language Image Pre-Training (SigLIP)](https://arxiv.org/abs/2303.15343): loss theo từng cặp trong mười một dòng mã giả, và một khảo sát về ảnh hưởng của kích thước batch.
