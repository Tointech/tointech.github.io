---
title: CLIP
updated: 2027-01-01
order: 3
tags: [multimodal, vision]
aliases: [Contrastive Language-Image Pretraining, Zero-Shot Classification, SigLIP]
---
> **Vì sao quan trọng?** Một bộ phân loại có giám sát chỉ biết đúng 1,000 lớp mà nó được huấn luyện. CLIP thì học từ 400 triệu cặp ảnh–chú thích thu thập trên web, đặt ảnh và văn bản vào chung một không gian embedding. Sau đó, bạn có thể phân loại ảnh vào *bất kỳ* tập lớp nào chỉ bằng cách viết các lớp đó thành câu, tìm kiếm ảnh bằng truy vấn văn bản, và tái sử dụng image encoder của nó làm "đôi mắt" cho các [[Vision-Language Models|vision-language model]].

**Cần biết trước:** [[Contrastive Learning]] · [[Vision Transformer]] · [[Transformer]] · [[Embeddings]] · [[Cosine Similarity]] · [[Softmax]] · [[Tokenization]]<br>**Đọc tiếp:** [[Vision-Language Models]] · [[Retrieval-Augmented Generation]] · [[Multiple Instance Learning]] · [[Transfer Learning]]
{: .nb-path}

## Học từ chú thích ảnh {#learning-from-captions}
Chú thích ảnh trên web là những nhãn nhiều nhiễu nhưng miễn phí: một bức ảnh đăng kèm dòng "chú chó golden retriever của tôi đang bắt đĩa bay" cho biết khá nhiều về nội dung bức ảnh. Thay vì dự đoán chú thích từng chữ một (học rất chậm), CLIP chơi một trò ghép cặp. Lấy một batch gồm $$N$$ ảnh cùng $$N$$ chú thích của chúng, xáo trộn các chú thích, rồi yêu cầu mô hình xếp chúng về đúng chỗ: chú thích nào thuộc về ảnh nào? Đây chính là [[Contrastive Learning|contrastive learning]] (học tương phản), trong đó hai "góc nhìn" của cùng một sự vật là một bức ảnh và một câu văn.

<figure class="nb-fig">
<img src="/assets/img/notebook/clip-contrastive-efficiency.svg" alt="Biểu đồ đường thể hiện accuracy zero-shot trên ImageNet (0 đến 40 phần trăm) theo số ảnh đã xử lý (2 triệu đến 400 triệu). Đường bag-of-words tương phản (CLIP) tăng nhanh nhất, lên khoảng 41 phần trăm, đường dự đoán bag-of-words đạt khoảng 27, còn mô hình ngôn ngữ Transformer khoảng 16. Các mũi tên đánh dấu khoảng cách hiệu quả 3 lần giữa hai đường dưới và 4 lần giữa cách dự đoán và cách tương phản." width="480" loading="lazy">
<figcaption>Hình 1. Vì sao ghép cặp hiệu quả hơn sinh văn bản. Accuracy zero-shot trên ImageNet theo số ảnh đã thấy, cho ba hàm mục tiêu trên cùng dữ liệu: một Transformer dự đoán chú thích từng chữ một (xanh dương), một mô hình dự đoán túi từ (bag of words) của chú thích (cam), và ghép cặp tương phản (xanh lá). Bỏ đi thứ tự từ giúp mô hình học được nhiều hơn từ cùng lượng dữ liệu, hiệu quả gấp 3 lần, và chuyển từ dự đoán sang ghép cặp lại hiệu quả thêm 4 lần nữa.
<span class="nb-credit">Nguồn: Radford và cộng sự (2021), <a href="https://arxiv.org/abs/2103.00020">Learning Transferable Visual Models From Natural Language Supervision</a>, Hình 2.</span></figcaption>
</figure>

## Hai encoder, một không gian {#two-encoders-one-space}
Ta có một image encoder $$f_I$$ (một ResNet hoặc một [[ViT]]) và một text encoder $$f_T$$ (một [[Transformer]]; đầu ra của nó tại token kết thúc văn bản tóm tắt cả chú thích). Các ánh xạ tuyến tính $$W_I, W_T$$ chiếu cả hai vào một không gian chung $$d$$ chiều, rồi chuẩn hóa L2:

$$
u_i = \frac{W_I f_I(x_i)}{\lVert W_I f_I(x_i) \rVert}, \qquad v_j = \frac{W_T f_T(t_j)}{\lVert W_T f_T(t_j) \rVert}, \qquad \ell_{ij} = \frac{u_i^\top v_j}{\tau} .
$$

$$u_i^\top v_j$$ là [[Cosine Similarity|độ tương đồng cosine]] giữa ảnh $$i$$ và chú thích $$j$$; ma trận logit $$N \times N$$ có các cặp đúng nằm trên đường chéo.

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
<figcaption>Hình 2. Huấn luyện CLIP. Cả hai encoder ánh xạ vào cùng một không gian; ma trận N × N gồm các độ tương đồng cosine (chia cho τ) được phân loại theo hàng và theo cột, với đường chéo là đáp án đúng. Mọi ô nằm ngoài đường chéo đều là một mẫu âm (negative).</figcaption>
</figure>

## InfoNCE đối xứng {#symmetric-infonce}
Phân loại chú thích đúng cho mỗi ảnh (softmax theo hàng) *và* ảnh đúng cho mỗi chú thích (softmax theo cột), rồi lấy trung bình:

$$
\mathcal{L} = \frac{1}{2N} \sum_{i=1}^{N} \left[ -\log \frac{e^{\ell_{ii}}}{\sum_{j} e^{\ell_{ij}}} \;-\; \log \frac{e^{\ell_{ii}}}{\sum_{j} e^{\ell_{ji}}} \right] .
$$

Trong code, đây chỉ là hai lần gọi hàm cross-entropy trên cùng một ma trận logit với các nhãn $$0, 1, \dots, N-1$$, một lần theo hàng và một lần theo cột.

## Nhiệt độ được học {#the-learned-temperature}
Các cosine của CLIP nhỏ và nằm sát nhau. Bức ảnh chó trong ví dụ bên dưới có cosine 0.32 với chú thích của chính nó, và 0.18 và 0.12 với hai chú thích sai. Đưa thẳng các số này vào softmax thì được các xác suất 0.37, 0.32 và 0.30, gần như hòa nhau cả ba. Nếu trước đó chia cho $$\tau = 0.05$$, cùng các cosine này cho 0.93, 0.06 và 0.02. Nhiệt độ quyết định một chênh lệch nhỏ về cosine đáng giá bao nhiêu.

CLIP không chọn con số này bằng tay. $$\tau$$ là một tham số huấn luyện được, khởi tạo bằng 0.07. Mô hình lưu logarit của nó, để $$\tau$$ luôn dương, và chặn nó sao cho $$1/\tau \le 100$$. Các mô hình CLIP đã huấn luyện đều nằm đúng ở giới hạn này, nên logit của chúng bằng cosine nhân 100.

## Tính tay với ba cặp ảnh–chú thích {#three-imagecaption-pairs-by-hand}
Ba ảnh (chó, mèo, hổ) cùng các chú thích của chúng ("a dog catching a frisbee" — chó bắt đĩa bay, "a cat asleep on a sofa" — mèo ngủ trên sofa, "a tiger in tall grass" — hổ trong đám cỏ cao). Cosine của CLIP thường nhỏ, khoảng 0.1 đến 0.35. Với $$\tau = 0.05$$, logit bằng $$20 \times$$ cosine:

$$
S = \begin{pmatrix} 0.32 & 0.18 & 0.12 \\ 0.20 & 0.30 & 0.15 \\ 0.10 & 0.24 & 0.28 \end{pmatrix} \;\Rightarrow\; \frac{S}{\tau} = \begin{pmatrix} 6.4 & 3.6 & 2.4 \\ 4.0 & 6.0 & 3.0 \\ 2.0 & 4.8 & 5.6 \end{pmatrix} .
$$

1. **Ảnh → văn bản (theo hàng).** Softmax theo hàng đặt $$0.927$$, $$0.844$$, $$0.677$$ lên đường chéo. Các loss $$-\log p$$: $$0.076, 0.170, 0.390$$; trung bình $$0.212$$. Ảnh con hổ là khó nhất: chú thích về con mèo chiếm mất 0.304 xác suất của nó.
2. **Văn bản → ảnh (theo cột).** Cột 1: $$e^{6.4} = 601.8$$ trên tổng $$601.8 + 54.6 + 7.4 = 663.8$$, nên $$p = 0.907$$. Các xác suất trên đường chéo là $$0.907, 0.718, 0.897$$; các loss $$0.098, 0.331, 0.109$$; trung bình $$0.179$$. Ở chiều này, chú thích về con mèo là khó nhất, vì ảnh con hổ cũng khớp với nó.
3. **Loss đối xứng:** $$(0.212 + 0.179)/2 = 0.196$$, so với $$\log 3 = 1.099$$ nếu đoán ngẫu nhiên.

<figure class="nb-fig">
<div class="nb-widget" data-widget="contrastive" data-config='{"rows":["dog photo","cat photo","tiger photo","car photo"],"cols":["a dog catching a frisbee","a cat asleep on a sofa","a tiger in tall grass","a red car on a street"],"sim":[[0.32,0.18,0.12,0.08],[0.20,0.30,0.15,0.09],[0.10,0.24,0.28,0.07],[0.06,0.08,0.05,0.29]],"temperature":0.05,"title_rows":"images","title_cols":"captions"}'></div>
<figcaption>Thử xem: đây là ví dụ vừa tính ở trên, thêm một chiếc ô tô. Nhấp vào hàng con hổ để thấy chú thích về con mèo cạnh tranh với nó. Giảm nhiệt độ xuống 0.01 (CLIP đã huấn luyện) thì mọi hàng gần như trở thành one-hot; tăng lên 0.07 (CLIP lúc khởi tạo) thì loss leo dần về mức đoán ngẫu nhiên.</figcaption>
</figure>

## Huấn luyện ở quy mô web {#training-at-web-scale}
Mô hình gốc dùng 400 triệu cặp, batch 32,768 (nên mỗi ảnh gặp 32,767 chú thích âm), và một text Transformer 63 triệu tham số với bộ từ vựng BPE khoảng 49 nghìn token, tối đa 76 token cho mỗi chú thích (code được công bố có 77 vị trí, tính cả token mở đầu và token kết thúc). Image encoder tốt nhất là ViT-L/14 ở độ phân giải 336 pixel.

Kích thước batch là một phần của phương pháp, không chỉ là lựa chọn để chạy cho nhanh. Loss phụ thuộc vào các mẫu âm: huấn luyện với batch 256 thay vì 32 nghìn cho ra một nhiệm vụ dễ hơn nhiều và ít thông tin hơn (các con số cụ thể có trong bài [[Contrastive Learning]]). Một loss khác, [SigLIP](#siglip) ở bên dưới, chỉ cần batch nhỏ hơn.

## Phân loại zero-shot {#zero-shot-classification}
Khi ảnh và câu văn đã chung một không gian, tên lớp chỉ là một câu văn khác. Để nhận ra một con chó, hãy embed "a photo of a dog", "a photo of a cat", ... rồi chọn chú thích gần bức ảnh nhất. Không cần bất kỳ ảnh huấn luyện nào của các lớp đó: đây là **phân loại zero-shot** (zero-shot classification).

Cụ thể, với các lớp $$c = 1, \dots, C$$, embed một prompt như "a photo of a {class}." để được $$v_c$$; khi đó

$$
p(y = c \mid x) = \frac{\exp(u^\top v_c / \tau)}{\sum_{c'=1}^{C} \exp(u^\top v_{c'} / \tau)} .
$$

Đây chính xác là một bộ phân loại [[Softmax]] tuyến tính, với các vector trọng số do text encoder tạo ra. Lấy trung bình embedding của nhiều mẫu câu ("a photo of a {class}.", "a blurry photo of a {class}.", ...) được gọi là prompt ensembling và giúp tăng thêm vài điểm accuracy. CLIP ViT-L/14@336 ở chế độ zero-shot đạt 76.2% top-1 trên ImageNet, ngang với một ResNet-50 được huấn luyện trên 1.28 triệu ảnh ImageNet có nhãn, mà không cần dùng đến ảnh nào trong số đó.

<figure class="nb-fig">
<img src="/assets/img/notebook/clip-zero-shot-overview.png" alt="Sơ đồ ba phần. (1) Contrastive pre-training: một text encoder và một image encoder tạo ra các vector T1 đến TN và I1 đến IN, tạo thành một lưới N x N các tích vô hướng với đường chéo được tô nổi. (2) Create dataset classifier from label text: các tên lớp như plane, car, dog và bird được chèn vào 'A photo of a {object}.' và được text encoder embed thành T1 đến TN. (3) Use for zero-shot prediction: một ảnh con chó được embed thành I1, so sánh với mọi T, và điểm số cao nhất chọn ra 'A photo of a dog.'" width="680" loading="lazy">
<figcaption>Hình 3. Phương pháp từ lúc huấn luyện đến lúc dự đoán. (1) Pretraining tương phản, như trong Hình 2. (2) Lúc kiểm tra, mỗi tên lớp được đặt vào một prompt và được text encoder embed; các embedding này chính là các vector trọng số của bộ phân loại. (3) Một ảnh mới được embed một lần và được gán vào lớp có embedding prompt cho tích vô hướng lớn nhất với nó.
<span class="nb-credit">Nguồn: Radford và cộng sự (2021), <a href="https://arxiv.org/abs/2103.00020">Learning Transferable Visual Models From Natural Language Supervision</a>, Hình 1.</span></figcaption>
</figure>

Prompt rất quan trọng: "dog" so với "a photo of a dog." làm accuracy thay đổi, và các tên lớp mơ hồ ("crane" là con sếu hay cần cẩu, "boxer" là giống chó hay võ sĩ quyền anh) cần thêm ngữ cảnh trong prompt.

**Tính tay một dự đoán zero-shot.** Một ảnh chó mới có cosine $$(0.31, 0.26, 0.17)$$ với "a photo of a dog / cat / car". Với thang đo đã huấn luyện $$1/\tau = 100$$, các logit là $$(31, 26, 17)$$ và

$$
p = \frac{(1,\ e^{-5},\ e^{-14})}{1 + e^{-5} + e^{-14}} = (0.993,\ 0.007,\ 0.000) .
$$

Chênh lệch cosine chỉ 0.05 đã trở thành độ tự tin 99%. Với $$\tau = 0.07$$ lúc khởi tạo, cùng các cosine đó cho $$(0.615, 0.301, 0.083)$$: cùng thứ hạng, nhưng mức hiệu chuẩn (calibration) khác hẳn.

## SigLIP {#siglip}
Trong loss của CLIP, mỗi cặp phụ thuộc vào cả batch: mỗi softmax cần đủ một hàng hoặc một cột các độ tương đồng. Khi batch được chia ra nhiều GPU, trước hết mỗi GPU phải gom embedding từ tất cả các GPU khác. **SigLIP** (2023) tránh việc này bằng cách đặt một câu hỏi có/không riêng cho từng ô trong $$N^2$$ ô: "ảnh này và chú thích này có đi với nhau không?"

**Cách chấm một ô.** Nhân cosine với một thang đo được học $$t$$ (chính là $$1/\tau$$ của CLIP), cộng một bias được học $$b$$, rồi đưa kết quả qua hàm [[Sigmoid|sigmoid]] $$\sigma$$ để được xác suất của câu trả lời "có". Lấy ma trận $$S$$ của ba cặp ở trên với $$t = 20$$ và $$b = -5$$. Khi đó một cặp được coi là khớp nếu cosine của nó trên $$5/20 = 0.25$$.

- **Ảnh con hổ với chú thích của chính nó** (đáp án đúng: có). Điểm số là $$20 \cdot 0.28 - 5 = 0.6$$, xác suất khớp $$\sigma(0.6) = 0.646$$, và loss $$-\log 0.646 = 0.44$$.
- **Ảnh con hổ với chú thích về con mèo** (đáp án đúng: không). Điểm số là $$20 \cdot 0.24 - 5 = -0.2$$, xác suất khớp $$0.450$$, và loss $$-\log(1 - 0.450) = 0.60$$, lớn nhất trong chín ô.

Vẫn là cặp khó như trước, nhưng giờ loss của nó không phụ thuộc vào các chú thích khác.

**Loss đầy đủ** cộng tất cả các ô. Vì $$1 - \sigma(s) = \sigma(-s)$$, cả hai trường hợp gói được vào một công thức với dấu $$z_{ij}$$, bằng $$+1$$ với cặp đúng và $$-1$$ với cặp sai:

$$
\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{j=1}^{N} \log \sigma\big( z_{ij}\, (t\, u_i^\top v_j + b) \big), \qquad z_{ij} = \begin{cases} +1 & i = j \\ -1 & i \ne j \end{cases}
$$

Gần như mọi ô đều là mẫu âm, nên $$b$$ khởi đầu ở $$-10$$: mô hình bắt đầu bằng cách trả lời "không" ở mọi ô, thay vì tốn những bước đầu tiên chỉ để học điều đó.

**Điều này thay đổi gì khi huấn luyện.** Vì các ô độc lập với nhau, ma trận có thể được xử lý từng khối mà không tốn nhiều bộ nhớ, và batch nhỏ hơn cũng đủ: trong bài báo, sigmoid loss đạt kết quả tốt nhất ở batch 32 nghìn, còn softmax cần tới 98 nghìn mà vẫn không vượt được nó.

**Điều này thay đổi gì lúc test.** Softmax trên các prompt luôn có tổng bằng 1, kể cả khi không prompt nào phù hợp. Sigmoid thì chấm riêng từng prompt và có thể từ chối tất cả.

SigLIP và SigLIP 2 (2025, thêm loss sinh chú thích và các loss self-supervised) là image encoder của nhiều [[Vision-Language Models|vision-language model]] mở, trong đó có PaliGemma, Gemma 3 và Qwen3-VL.

## Những chỗ CLIP còn yếu {#where-clip-falls-short}
- **Khả năng kết hợp ngữ nghĩa (compositionality) kém.** Embedding của CLIP phần nào hoạt động như một "túi khái niệm": việc đếm số lượng, quan hệ không gian ("bên trái của") và phủ định đều không đáng tin cậy.
- **Lệch miền (domain shift).** Chú thích trên web hiếm khi mô tả các loại ảnh chuyên ngành như ảnh hiển vi, ảnh X-quang hay ảnh kiểm tra trong công nghiệp; CLIP tổng quát hoạt động zero-shot kém ở những miền này, và prompt cần dùng từ vựng của chuyên ngành (hoặc cần một mô hình riêng cho miền đó).

Điểm yếu về lệch miền liên quan đến những nội dung mà chú thích trên web không bao phủ. Thay đổi về *phong cách* và ngữ cảnh đối với những vật thể quen thuộc lại là chuyện khác: ở đó CLIP zero-shot bền vững hơn nhiều so với một mô hình ImageNet có giám sát có cùng accuracy trên ImageNet (Hình 4).

<figure class="nb-fig">
<img src="/assets/img/notebook/clip-robustness-bananas.jpg" alt="Bảng gồm sáu hàng ảnh quả chuối: ImageNet, ImageNetV2, ImageNet-R (tranh hoạt hình, đồ chơi, tranh vẽ), ObjectNet (chuối ở những chỗ và tư thế bất thường), ImageNet Sketch (tranh vẽ bút chì) và ImageNet-A (ảnh tự nhiên khó). Các cột bên phải cho accuracy top-1 của một ResNet-101 huấn luyện trên ImageNet và của CLIP zero-shot: 76.2 và 76.2, 64.3 và 70.1, 37.7 và 88.9, 32.6 và 72.3, 25.2 và 60.2, 2.7 và 77.1." width="560" loading="lazy">
<figcaption>Hình 4. Thay đổi về phong cách và ngữ cảnh với các vật thể thường ngày, nơi CLIP zero-shot tỏ ra mạnh. Một ResNet-101 huấn luyện trên ImageNet và mô hình CLIP zero-shot tốt nhất có cùng accuracy trên ImageNet (hàng trên cùng), nhưng trên các bản vẽ lại, tranh phác thảo, tư thế bất thường và những bức ảnh cố tình khó của cùng các lớp đó, mô hình có giám sát sụp đổ trong khi CLIP giữ được phần lớn accuracy. Mỗi hàng hiển thị vài quả chuối ví dụ; các con số là accuracy trên toàn bộ tập dữ liệu.
<span class="nb-credit">Nguồn: Radford và cộng sự (2021), <a href="https://arxiv.org/abs/2103.00020">Learning Transferable Visual Models From Natural Language Supervision</a>, Hình 13 (bên phải).</span></figcaption>
</figure>

Với các miền chuyên ngành, cách khắc phục là huấn luyện lại. Cùng công thức này đã được áp dụng cho dữ liệu chuyên ngành, chẳng hạn ảnh y khoa: các mô hình kiểu CLIP được huấn luyện trên ảnh X-quang ghép cặp với văn bản báo cáo, hoặc trên ảnh hiển vi ghép cặp với chú thích lấy từ sách giáo khoa và bài báo khoa học. Chúng cho phép phân loại zero-shot và tìm kiếm ảnh bằng văn bản ở những miền mà CLIP huấn luyện trên web biết rất ít.

## CLIP như một thành phần nền tảng {#clip-as-a-building-block}
- [[Vision-Language Models]] như LLaVA dùng ViT của CLIP làm image encoder và đưa các đặc trưng theo từng patch của nó vào một mô hình ngôn ngữ; nhiều mô hình mới hơn thì bắt đầu từ SigLIP.
- [[Retrieval-Augmented Generation]] trên ảnh: embed một truy vấn văn bản, tìm các embedding ảnh gần nhất theo [[Cosine Similarity]], rồi đưa chúng cho mô hình.
- [[Diffusion Models]] sinh ảnh từ văn bản cần prompt ở dạng vector. Các phiên bản Stable Diffusion đầu tiên lấy chúng từ text encoder của CLIP, còn Stable Diffusion 3 lấy từ hai text encoder CLIP cộng với T5; các mô hình mới hơn như FLUX.2 và Qwen-Image thì dùng một vision–language model. Độ tương đồng CLIP cũng được dùng để lọc các tập dữ liệu ảnh–văn bản thu thập từ web.
- [[Multiple Instance Learning]]: với những ảnh quá lớn để embed một lần, một mô hình CLIP chuyên ngành có thể chấm điểm từng ô ảnh (tile) theo các prompt của từng lớp, rồi gộp điểm của các ô thành một dự đoán cho cả bức ảnh.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một ảnh có cosine $$(0.30, 0.20, 0.10)$$ với các prompt của "cat", "dog" và "car". Với $$1/\tau = 10$$, xác suất zero-shot của từng lớp là bao nhiêu?</summary>

Các logit là $$(3, 2, 1)$$. Ta có $$e^3 = 20.09$$, $$e^2 = 7.39$$, $$e^1 = 2.72$$, tổng là $$30.19$$, nên $$p = (0.665,\ 0.245,\ 0.090)$$ và mô hình đoán "cat".

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao CLIP huấn luyện với batch 32,768 chứ không phải vài trăm cặp?</summary>

Mọi ô ngoài đường chéo của ma trận $$N \times N$$ đều là mẫu âm, nên kích thước batch quyết định mỗi ảnh phải thắng bao nhiêu chú thích sai: ở đây là 32,767. Với batch nhỏ, trò ghép cặp dễ hơn nhiều và mô hình học được ít hơn; loss khi đoán ngẫu nhiên, $$\log N$$, tăng theo $$N$$ (xem [Huấn luyện ở quy mô web](#training-at-web-scale)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đồng nghiệp giảm $$\tau$$ lúc test, mong CLIP zero-shot chọn đúng lớp thường hơn. Có được không?</summary>

Không. Chia mọi logit cho cùng một số dương $$\tau$$ thì thứ tự của chúng giữ nguyên, nên lớp đứng đầu không bao giờ đổi; chỉ độ tự tin thay đổi. Trong ví dụ tính tay của bài, cùng các cosine đó cho "dog" xác suất 0.993 khi $$1/\tau = 100$$ và 0.615 khi $$\tau = 0.07$$, với cùng một thứ hạng.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn cần xếp ảnh vào ba lớp "crane", "heron" và "stork" mà không có ví dụ nào có nhãn. Bạn dựng bộ phân loại bằng CLIP thế nào, và điều gì có thể sai?</summary>

Dùng text encoder embed một hoặc vài prompt cho mỗi lớp ("a photo of a {class}.", lấy trung bình qua các mẫu câu); các vector này là trọng số của bộ phân loại, và mỗi ảnh được gán vào lớp có cosine cao nhất. "Crane" mơ hồ (con sếu hay cần cẩu), nên hãy thêm ngữ cảnh vào prompt, chẳng hạn "a photo of a crane, a type of bird."

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Có thể dựa vào độ tương đồng của CLIP để phân biệt "a dog to the left of a cat" với "a cat to the left of a dog" không?</summary>

Không đáng tin. Embedding của CLIP phần nào giống một túi khái niệm, mà hai câu này chứa đúng cùng các khái niệm; quan hệ không gian, đếm số lượng và phủ định là những điểm yếu đã biết (xem [Những chỗ CLIP còn yếu](#where-clip-falls-short)).

</details>

## Tìm hiểu thêm {#learn-more}
- [Radford et al., Learning Transferable Visual Models From Natural Language Supervision (CLIP)](https://arxiv.org/abs/2103.00020): xem Hình 1 về phương pháp và bộ phân loại zero-shot, đoạn mã giả kiểu NumPy của hàm loss, và các phần về prompt engineering và độ bền vững (robustness).
- Lilian Weng, Lil'Log: các bài [Contrastive Representation Learning](https://lilianweng.github.io/posts/2021-05-31-contrastive/) và [Generalized Visual Language Models](https://lilianweng.github.io/posts/2022-06-09-vlm/) đặt CLIP vào bối cảnh các phương pháp liên quan.
- [Chen et al., SimCLR](https://arxiv.org/abs/2002.05709): công thức contrastive learning chỉ dùng ảnh; loss của CLIP là một bản tổng quát hóa của nó.
- [Zhai et al., Sigmoid Loss for Language Image Pre-Training (SigLIP)](https://arxiv.org/abs/2303.15343): loss theo từng cặp trong mười một dòng mã giả, và một khảo sát về ảnh hưởng của kích thước batch.
