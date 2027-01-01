---
title: Vision-Language Models
subtitle: "Mô hình thị giác–ngôn ngữ"
updated: 2027-01-01
order: 4
tags: [multimodal, llm]
aliases: [VLM, VLMs, LLaVA]
---
> **Vì sao quan trọng?** Một [[Language Models|mô hình ngôn ngữ]] có thể suy luận, giải thích và làm theo chỉ dẫn, nhưng nó không nhìn thấy gì. Vision-language model (VLM, mô hình thị giác–ngôn ngữ) bổ sung khả năng này: nó biến một bức ảnh thành vài trăm đến vài nghìn "visual token" (token hình ảnh) mà LLM đọc như đọc chữ, nhờ đó bạn có thể hỏi "phim X-quang này có gì bất thường?" hay "biểu đồ này cho thấy điều gì?" và nhận câu trả lời bằng văn bản. Kiến trúc chỉ cần thay đổi ít, nên câu hỏi thiết kế chính là dành bao nhiêu token cho một bức ảnh.

**Cần biết trước:** [[CLIP]] · [[Vision Transformer]] · [[Language Models]] · [[Tokenization]] · [[Embeddings]] · [[Positional Encoding]] · [[Fine-Tuning and LoRA]]<br>**Đọc tiếp:** [[LLM Agents and Tool Use]] · [[Multiple Instance Learning]] · [[KV Cache]] · [[Inference Serving]]
{: .nb-path}

## Một người phiên dịch giữa hai mô hình {#a-translator-between-two-models}
Hãy hình dung image encoder là một người nhìn thấy bức ảnh nhưng nói một thứ tiếng xa lạ, còn LLM là một người suy luận giỏi nhưng chỉ đọc được bộ từ vựng [[Embeddings|embedding]] của riêng mình. **Projector** là một người phiên dịch nhỏ đứng giữa: nó ánh xạ đặc trưng của mỗi patch ảnh thành một vector nằm trong không gian word embedding của LLM. LLM không hề biết các vector này không đến từ tokenizer của nó; chúng chỉ đơn giản nằm trong ngữ cảnh, trước câu hỏi, và mô hình attend vào chúng như mọi token khác.

Việc huấn luyện cũng theo đúng logic đó. Trước tiên, dạy riêng người phiên dịch cách mô tả ảnh (căn chỉnh, alignment); sau đó dạy cả hệ thống cách trò chuyện về ảnh (instruction tuning).

## Encoder, projector, mô hình ngôn ngữ {#encoder-projector-language-model}
Trong thiết kế kiểu LLaVA (Hình 1), một image encoder đã pretrain $$g$$, thường là ViT của [[CLIP]], biến ảnh $$X_v$$ thành các đặc trưng patch; một projector $$W$$ (một lớp tuyến tính, hoặc một MLP 2 lớp) ánh xạ chúng sang độ rộng của LLM:

$$
Z_v = g(X_v) \in \mathbb{R}^{N_v \times d_v}, \qquad H_v = Z_v W \in \mathbb{R}^{N_v \times d_{\text{LLM}}} .
$$

**Dùng đặc trưng nào.** LLaVA giữ toàn bộ đầu ra patch, không chỉ vector [CLS] đã gộp, nên $$N_v$$ bằng số patch. Nó lấy chúng từ lớp áp chót trong ViT, vì trong thử nghiệm của bài báo, lớp cuối cho kết quả thấp hơn khoảng một điểm. Các tác giả phỏng đoán rằng lớp cuối của CLIP chú trọng hơn đến những tính chất toàn cục và trừu tượng của ảnh, còn lớp ngay trước nó giữ được nhiều hơn các chi tiết cục bộ mà câu hỏi về một vùng cụ thể cần đến.

**LLM nhìn thấy gì.** Các visual token $$H_v$$ và phần chỉ dẫn văn bản đã embedding $$H_q$$ tạo thành một chuỗi. Khi huấn luyện, bài báo đặt ảnh trước hoặc sau câu hỏi đầu tiên một cách ngẫu nhiên.

**Nó học từ đâu.** LLM được huấn luyện với loss dự đoán token tiếp theo quen thuộc, chỉ tính trên các token của câu trả lời $$X_a$$. Mỗi token câu trả lời $$x_i$$ được dự đoán từ ảnh, câu hỏi $$X_q$$ và các token câu trả lời đứng trước nó:

$$
p(X_a \mid X_v, X_q) = \prod_{i=1}^{L} p_\theta\big(x_i \mid X_v,\ X_q,\ X_{a, < i}\big) .
$$

<figure class="nb-fig">
<svg viewBox="0 0 640 270" width="640" role="img" aria-label="Kiến trúc VLM: ảnh đi qua một CLIP ViT đóng băng, một projector MLP ánh xạ 576 đặc trưng patch thành visual token, các token này được nối với token văn bản rồi đưa vào LLM">
<rect class="fm" x="20" y="40" width="70" height="60"/><text class="t tc" x="55" y="68">ảnh</text><text class="ts tc" x="55" y="84">336×336</text>
<line class="ax" x1="90" y1="70" x2="120" y2="70"/><path class="ax" d="M113,66 L120,70 L113,74"/>
<rect class="cm dash" x="124" y="45" width="130" height="50"/><text class="t tc" x="189" y="66">image encoder</text><text class="ts tc" x="189" y="83">CLIP ViT-L/14, đóng băng</text>
<line class="ax" x1="254" y1="70" x2="284" y2="70"/><path class="ax" d="M277,66 L284,70 L277,74"/><text class="ts tc" x="269" y="36">576 × 1024</text>
<rect class="f2" x="288" y="45" width="100" height="50" fill-opacity="0.3"/><text class="t tc" x="338" y="66">projector</text><text class="ts tc" x="338" y="83">MLP 2 lớp</text>
<path class="ax" d="M338,95 V138"/><path class="ax" d="M334,131 L338,138 L342,131"/><text class="ts" x="344" y="122">576 × 4096</text>
<text class="t tc" x="470" y="58">“Ở đây có gì bất thường?”</text>
<path class="ax" d="M456,66 V138"/><path class="ax" d="M452,131 L456,138 L460,131"/><text class="ts" x="462" y="104">tokenize + embed</text>
<rect class="f2" x="290" y="144" width="14" height="14"/><rect class="f2" x="308" y="144" width="14" height="14"/><rect class="f2" x="326" y="144" width="14" height="14"/><rect class="f2" x="344" y="144" width="14" height="14"/><rect class="f2" x="362" y="144" width="14" height="14"/>
<text class="t" x="380" y="156">…</text>
<rect class="f1" x="404" y="144" width="14" height="14"/><rect class="f1" x="422" y="144" width="14" height="14"/><rect class="f1" x="440" y="144" width="14" height="14"/><rect class="f1" x="458" y="144" width="14" height="14"/><rect class="f1" x="476" y="144" width="14" height="14"/><rect class="f1" x="494" y="144" width="14" height="14"/>
<text class="ts tc" x="335" y="176">visual token</text><text class="ts tc" x="456" y="176">token văn bản</text>
<line class="ax" x1="400" y1="182" x2="400" y2="202"/><path class="ax" d="M396,195 L400,202 L404,195"/>
<rect class="f1" x="270" y="206" width="260" height="40" fill-opacity="0.2"/>
<rect class="cm" x="270" y="206" width="260" height="40"/>
<text class="t tc" x="400" y="224">mô hình ngôn ngữ</text><text class="ts tc" x="400" y="239">Transformer chỉ có decoder, vd. 7B</text>
<line class="ax" x1="530" y1="226" x2="560" y2="226"/><path class="ax" d="M553,222 L560,226 L553,230"/><text class="t" x="566" y="231">trả lời</text>
<text class="tb" x="20" y="150">Huấn luyện</text>
<text class="ts" x="20" y="170">Giai đoạn 1, căn chỉnh:</text>
<text class="ts" x="20" y="185">chỉ huấn luyện projector</text>
<text class="ts" x="20" y="207">Giai đoạn 2, instruction tuning:</text>
<text class="ts" x="20" y="222">huấn luyện projector + LLM</text>
<text class="ts" x="20" y="244">Image encoder: đóng băng cả hai</text>
</svg>
<figcaption>Hình 1. Một VLM kiểu LLaVA. CLIP ViT đóng băng (nét đứt) biến một ảnh 336×336 thành 24 × 24 = 576 đặc trưng patch; projector (màu cam) ánh xạ từng đặc trưng sang độ rộng của LLM; các visual token này được đặt trước các token văn bản (màu xanh dương), và mô hình ngôn ngữ trả lời như bình thường.</figcaption>
</figure>

Hình 2 là cùng thiết kế đó, theo cách vẽ trong bài báo LLaVA.

<figure class="nb-fig">
<img src="/assets/img/notebook/vision-language-models-llava.png" alt="Sơ đồ kiến trúc LLaVA. Góc dưới bên trái, ảnh X_v đi vào Vision Encoder, cho ra Z_v, rồi Projection W biến Z_v thành một hàng visual token H_v. Bên cạnh đó, chỉ dẫn ngôn ngữ X_q trở thành các token văn bản H_q. Mọi token đi vào một dải rộng có nhãn Language Model f_phi, từ đó các đường dẫn lên các token đầu ra màu xanh lá của Language Response X_a ở trên cùng." loading="lazy">
<figcaption>Hình 2. Kiến trúc LLaVA. Vision encoder (một CLIP ViT) ánh xạ ảnh X_v thành đặc trưng Z_v; phép chiếu W biến chúng thành các visual token H_v trong không gian embedding của mô hình ngôn ngữ; các token này được đặt trước các token H_q của chỉ dẫn văn bản X_q, và mô hình ngôn ngữ f_φ sinh ra câu trả lời X_a.
<span class="nb-credit">Nguồn: Liu, Li, Wu and Lee (2023), <a href="https://arxiv.org/abs/2304.08485">Visual Instruction Tuning</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

### Chọn image encoder nào {#which-image-encoder}
LLM chỉ dùng được những gì encoder giữ lại, và thường cũng [không dùng hết](https://arxiv.org/abs/2506.08008). Một [benchmark](https://arxiv.org/abs/2401.06209) gồm các *cặp ảnh mà CLIP không phân biệt được* (CLIP-blind pairs) kiểm tra giới hạn thứ nhất: hai ảnh trông khác nhau với mắt người nhưng có embedding CLIP gần như trùng nhau, kèm một câu hỏi có đáp án khác nhau cho hai ảnh. Cuối năm 2023, GPT-4V trả lời đúng cả hai ảnh ở 39% số cặp, còn đoán bừa được 25%. Con người trả lời đúng 96% số câu hỏi.

Các encoder về sau thay đổi cách huấn luyện. [[CLIP|SigLIP]] xét riêng từng cặp ảnh–văn bản, khớp hay không khớp, nên hoạt động tốt hơn khi batch nhỏ. SigLIP 2 thêm các mục tiêu cho từng vùng ảnh, chẳng hạn tìm chỗ mà một cụm từ mô tả, nhờ đó đặc trưng của từng patch, thứ mà VLM đọc, tốt lên. Các encoder tự giám sát (self-supervised) như DINOv2 ([[Self-Supervised Learning]]) không bao giờ thấy văn bản và giữ lại những khác biệt mà chú thích ảnh không nhắc đến. Tuy vậy, khi được huấn luyện tiếp cùng với LLM, CLIP, SigLIP và DINOv2 chỉ chênh nhau chưa đến hai điểm trong một [công thức huấn luyện](https://arxiv.org/abs/2409.17146) mở.

## Token ảnh đi vào LLM như thế nào {#how-image-tokens-enter-the-llm}
Trong thiết kế này, bên trong LLM không có gì thay đổi. Thay đổi nằm ở cách xây dựng chuỗi đầu vào của nó:

1. Prompt chứa một placeholder ở chỗ đặt ảnh, ví dụ `<image> What is unusual here?`.
2. Văn bản được tokenize và mỗi token ID được tra trong bảng embedding của LLM, cho ra một vector $$d_{\text{LLM}}$$ chiều cho mỗi token văn bản ([[Embeddings]]).
3. Placeholder duy nhất đó được thay bằng $$N_v$$ hàng của $$H_v$$. Lúc này chuỗi gồm $$N_v$$ vector hình ảnh, theo sau là các vector văn bản, tất cả cùng độ rộng.
4. Từ đây LLM chạy như bình thường. Trong LLaVA, chỉ số vị trí cứ thế đánh tiếp qua phần ảnh: nếu ảnh đứng đầu, 576 visual token chiếm vị trí 0 đến 575 và câu hỏi bắt đầu từ 576 (một số mô hình mới hơn [đánh số ảnh theo lưới](#positions-on-a-grid)). Causal attention cho phép mọi token văn bản attend vào toàn bộ visual token, vì chúng đứng trước.
5. Loss chỉ được tính trên các token câu trả lời. Visual token không có mục tiêu dự đoán: chúng không nằm trong bộ từ vựng, nên không có "visual token tiếp theo" nào để dự đoán (trừ khi mô hình cũng [được huấn luyện để tạo ra ảnh](#training-on-images-from-the-start)).

Với LLM, một visual token là một từ chưa từng có trong bộ từ vựng của nó, nhưng embedding của từ đó tình cờ lại mang nghĩa "một cái tai có lông ở góc trên bên trái". Đó cũng là lý do gradient có thể đến được projector: nó chảy ngược qua các lớp của LLM (đóng băng hay không) vào $$H_v$$ rồi vào $$W$$.

### Vị trí trên một lưới {#positions-on-a-grid}
Mỗi token một chỉ số, đếm lần lượt từng hàng, thì che mất hình dạng của ảnh: trong lưới 24×24, patch bên phải cách 1 bước, còn patch ngay bên dưới cách 24 bước.

Qwen2-VL thay cách này bằng một phiên bản [[Positional Encoding|RoPE]] có ba chỉ số cho mỗi token: thời gian, hàng và cột (Hình 3). Mỗi cặp tọa độ mà RoPE xoay giờ đi theo một trong ba chỉ số, nên attention thấy riêng độ lệch hàng và độ lệch cột. Một ảnh tĩnh chỉ có một chỉ số thời gian; với video, chỉ số này tăng dần. Một token văn bản có cùng một số ở cả ba chỉ số, tức là đúng cách mã hóa 1-D thông thường, nên LLM đọc văn bản như trước. Văn bản sau ảnh bắt đầu từ chỉ số lớn nhất cộng một: từ 24, chứ không phải 576.

<figure class="nb-fig">
<svg viewBox="0 0 640 246" width="640" role="img" aria-label="Hai cách đánh số một lưới 3 nhân 4 patch ảnh, theo sau là ba từ. Bên trái, mỗi token một chỉ số: patch từ 0 đến 11, các từ là 12, 13, 14; từ patch 5 được đánh dấu, patch bên phải cách 1 bước và patch bên dưới cách 4 bước. Bên phải, mỗi token ba chỉ số, thời gian, hàng và cột: patch từ 0,0,0 đến 0,2,3, các từ từ 4,4,4 đến 6,6,6; mỗi patch kề bên cách đúng một bước trên trục của nó">
<text class="tb tc" x="133" y="14">mỗi token một chỉ số</text>
<rect class="f2" x="14" y="48" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="37" y="66">0</text><rect class="f2" x="78" y="48" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="101" y="66">1</text><rect class="f2" x="142" y="48" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="165" y="66">2</text><rect class="f2" x="206" y="48" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="229" y="66">3</text>
<rect class="f2" x="14" y="94" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="37" y="112">4</text><rect class="f2" x="78" y="94" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="101" y="112">5</text><rect class="f2" x="142" y="94" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="165" y="112">6</text><rect class="f2" x="206" y="94" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="229" y="112">7</text>
<rect class="f2" x="14" y="140" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="37" y="158">8</text><rect class="f2" x="78" y="140" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="101" y="158">9</text><rect class="f2" x="142" y="140" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="165" y="158">10</text><rect class="f2" x="206" y="140" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="229" y="158">11</text>
<rect class="c2 thick" x="78" y="94" width="46" height="26"/>
<path class="ax" d="M124,107 H140 M134,103 L141,107 L134,111"/><text class="tb tc" x="133" y="88">+1</text>
<path class="ax" d="M101,120 V138 M97,132 L101,139 L105,132"/><text class="tb" x="109" y="134.5">+4</text>
<rect class="f1" x="14" y="200" width="46" height="26" fill-opacity="0.25"/><text class="t tc" x="37" y="218">12</text><rect class="f1" x="78" y="200" width="46" height="26" fill-opacity="0.25"/><text class="t tc" x="101" y="218">13</text><rect class="f1" x="142" y="200" width="46" height="26" fill-opacity="0.25"/><text class="t tc" x="165" y="218">14</text>
<text class="ts tc" x="37" y="194">Đây</text><text class="ts tc" x="101" y="194">là</text><text class="ts tc" x="165" y="194">gì</text>
<text class="ts" x="14" y="242">văn bản bắt đầu từ 12</text>
<text class="tb tc" x="503" y="14">(thời gian, hàng, cột)</text>
<text class="ts tc" x="407" y="40">cột 0</text><text class="ts tc" x="471" y="40">cột 1</text><text class="ts tc" x="535" y="40">cột 2</text><text class="ts tc" x="599" y="40">cột 3</text>
<text class="ts" x="342" y="65">hàng 0</text><text class="ts" x="342" y="111">hàng 1</text><text class="ts" x="342" y="157">hàng 2</text>
<rect class="f2" x="384" y="48" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="407" y="66">0,0,0</text><rect class="f2" x="448" y="48" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="471" y="66">0,0,1</text><rect class="f2" x="512" y="48" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="535" y="66">0,0,2</text><rect class="f2" x="576" y="48" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="599" y="66">0,0,3</text>
<rect class="f2" x="384" y="94" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="407" y="112">0,1,0</text><rect class="f2" x="448" y="94" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="471" y="112">0,1,1</text><rect class="f2" x="512" y="94" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="535" y="112">0,1,2</text><rect class="f2" x="576" y="94" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="599" y="112">0,1,3</text>
<rect class="f2" x="384" y="140" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="407" y="158">0,2,0</text><rect class="f2" x="448" y="140" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="471" y="158">0,2,1</text><rect class="f2" x="512" y="140" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="535" y="158">0,2,2</text><rect class="f2" x="576" y="140" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="599" y="158">0,2,3</text>
<rect class="c2 thick" x="448" y="94" width="46" height="26"/>
<path class="ax" d="M494,107 H510 M504,103 L511,107 L504,111"/><text class="tb tc" x="503" y="88">+1 cột</text>
<path class="ax" d="M471,120 V138 M467,132 L471,139 L475,132"/><text class="tb" x="479" y="134.5">+1 hàng</text>
<rect class="f1" x="384" y="200" width="46" height="26" fill-opacity="0.25"/><text class="t tc" x="407" y="218">4,4,4</text><rect class="f1" x="448" y="200" width="46" height="26" fill-opacity="0.25"/><text class="t tc" x="471" y="218">5,5,5</text><rect class="f1" x="512" y="200" width="46" height="26" fill-opacity="0.25"/><text class="t tc" x="535" y="218">6,6,6</text>
<text class="ts tc" x="407" y="194">Đây</text><text class="ts tc" x="471" y="194">là</text><text class="ts tc" x="535" y="194">gì</text>
<text class="ts" x="384" y="242">văn bản bắt đầu từ 4</text>
</svg>
<figcaption>Hình 3. Hai cách đánh số một lưới 3×4 patch (màu cam), theo sau là văn bản (màu xanh dương). Trái: mỗi token một chỉ số; patch nằm dưới patch được đánh dấu cách 4 bước, patch bên phải cách 1 bước. Phải: thời gian, hàng và cột; mỗi patch kề bên cách đúng một bước trên trục của nó, và văn bản bắt đầu từ 4, hơn chỉ số lớn nhất một đơn vị.</figcaption>
</figure>

Mỗi chỉ số cần cả những cặp xoay nhanh, để phân biệt các vị trí cạnh nhau, và những cặp xoay chậm, để bao quát khoảng cách xa. Ở phiên bản đầu tiên, thời gian chỉ có cặp nhanh, còn cột chỉ có cặp chậm; các phiên bản mới trộn cả ba.

## Hai giai đoạn huấn luyện {#two-training-stages}
1. **Căn chỉnh đặc trưng (feature alignment).** Các cặp ảnh–chú thích (khoảng 595K cặp, lọc từ CC3M, trong LLaVA). Đóng băng image encoder *và* LLM; chỉ huấn luyện projector sao cho LLM sinh ra đúng chú thích. Bước này dạy $$W$$ đưa vector vào đúng vùng của không gian embedding.
2. **Visual instruction tuning.** Các đoạn hội thoại đa phương thức (khoảng 158K trong LLaVA, do một GPT-4 chỉ đọc văn bản sinh ra từ chú thích và khung bao vật thể: hỏi–đáp, mô tả chi tiết, suy luận). Giữ image encoder đóng băng; huấn luyện projector và LLM, toàn bộ hoặc bằng [[LoRA]].

**Vì sao đóng băng LLM ở giai đoạn 1?** Lúc đầu projector là ngẫu nhiên, nên đầu ra của nó là những vector tùy ý, vô nghĩa với LLM, và loss rất lớn. Nếu LLM được phép huấn luyện, các gradient lớn đó cũng sẽ chảy vào trọng số của nó và làm hỏng kỹ năng ngôn ngữ của nó trong khi chạy theo nhiễu. Khi LLM bị đóng băng, thứ duy nhất có thể thay đổi là $$W$$, nên nhiệm vụ trở thành "tìm các vector đầu vào mà LLM cố định này đọc ra đúng chú thích": giống như học một soft prompt cho mỗi ảnh. Cách này cũng rẻ, vì chỉ có projector (từ 4M đến 21M tham số, tính ở dưới) được huấn luyện. Khi visual token đã mang ý nghĩa, giai đoạn 2 có thể an toàn bỏ đóng băng LLM và dạy nó *sử dụng* chúng: làm theo chỉ dẫn, suy luận, trả lời trong hội thoại.

Các công thức về sau giữ nguyên khung này nhưng mở rộng quy mô: nhiều dữ liệu hơn và đa dạng hơn (tài liệu, biểu đồ, OCR, các trang xen kẽ ảnh và văn bản), và thường có thêm một giai đoạn bỏ đóng băng cả vision encoder, để nó thích nghi với những gì LLM cần.

Nói theo ngôn ngữ [[Fine-Tuning and LoRA|fine-tuning]], giai đoạn 2 là instruction tuning, thường dùng LoRA để tiết kiệm bộ nhớ; [[RLHF and DPO|tối ưu theo sở thích (preference optimization)]] cũng được dùng để giảm các câu trả lời bịa đặt.

### Huấn luyện với ảnh ngay từ đầu {#training-on-images-from-the-start}
Ghép hai mô hình có sẵn thì rẻ. Cách còn lại là đưa ảnh vào chính quá trình pretraining: văn bản thuần, ảnh kèm chú thích, và các trang có ảnh và văn bản xen kẽ, thường dùng chung một loss dự đoán token tiếp theo. Chính các trang xen kẽ dạy mô hình học từ những ví dụ nằm trong prompt ([thí nghiệm ablation](https://arxiv.org/abs/2403.09611), [[In-Context Learning]]).

Ảnh có thể đi vào dưới dạng các vector liên tục như ở trên, và chỉ văn bản được dự đoán. Một số mô hình còn học cách tạo ra những vector như vậy, với một loss thứ hai ([Transfusion](https://arxiv.org/abs/2408.11039) dùng diffusion). Hoặc một [[Autoencoders and VAEs|codebook]] học được biến ảnh thành các mục trong bộ từ vựng: [Chameleon](https://arxiv.org/abs/2405.09818) viết một ảnh 512×512 thành 1,024 token lấy từ một codebook 8,192 mục. Khi đó *có* visual token tiếp theo, nên mô hình cũng sinh được ảnh, nhưng những chi tiết bị codebook làm tròn sẽ mất đi, trước hết là chữ nhỏ.

Huấn luyện từ con số không có thể đuổi kịp cách bắt đầu từ một LLM có sẵn. Trong một [nghiên cứu](https://arxiv.org/abs/2504.07951) với các mô hình 1B tham số, việc này cần chưa tới 100 tỉ token với ảnh kèm chú thích, và tới một nghìn tỉ token với văn bản và các trang xen kẽ; còn LLM có sẵn thì trước đó đã đọc hơn hai nghìn tỉ token. Đến cuối năm 2026, cả hai thiết kế đều đang được dùng.

## Tính ngân sách visual token cho một mô hình 7B {#budgeting-visual-tokens-for-a-7b-model}
Lấy một LLM 7B (độ rộng 4096, 32 lớp, 32 head kích thước 128, giá trị 16-bit, ngữ cảnh 4,096 token) với một encoder CLIP ViT-L/14 (độ rộng 1024).

1. **Số visual token.** Ở 224 pixel: $$(224/14)^2 = 16^2 = 256$$. Ở 336 pixel: $$(336/14)^2 = 24^2 = 576$$.
2. **Kích thước projector.** Tuyến tính 1024 → 4096: $$1024 \cdot 4096 + 4096 = 4{,}198{,}400$$ tham số. MLP 1024 → 4096 → 4096: $$4{,}198{,}400 + 4096 \cdot 4096 + 4096 = 20{,}979{,}712$$, khoảng 21M, tức 0.3% của LLM. Giai đoạn 1 chỉ huấn luyện chừng này tham số.
3. **Ngữ cảnh.** Chỉ một ảnh 336 pixel đã dùng $$576/4096 = 14\%$$ ngữ cảnh. Cắt ảnh thành 2×2 ô cộng thêm một ảnh tổng quan thu nhỏ sẽ tốn $$5 \cdot 576 = 2{,}880$$ token (70%). Tám khung hình video sẽ tốn $$8 \cdot 576 = 4{,}608$$ token và hoàn toàn không vừa, đó là lý do các mô hình video phải gộp (pool) hoặc lấy mẫu lại (resample) từng khung hình.
4. **KV cache.** Trong lúc viết câu trả lời, LLM giữ trong bộ nhớ các key và value của attention cho mọi token trước đó, để không phải tính lại. Mỗi token lưu một key và một value ở mỗi lớp: $$2 \cdot 32 \cdot 32 \cdot 128 \cdot 2 \text{ bytes} = 524{,}288$$ byte = 0.5 MiB. Riêng 576 visual token đã chiếm $$288$$ MiB cho mỗi chuỗi trong [[KV Cache]].
5. **Tính toán prefill.** Prefill là lượt chạy đầu tiên, khi LLM đọc toàn bộ prompt. Nó tốn khoảng $$2 \times 7 \times 10^9 \times 576 \approx 8.1 \times 10^{12}$$ FLOP chỉ để đọc các token ảnh (chưa kể attention), trước khi sinh ra dù chỉ một token câu trả lời.
6. **Một ảnh gigapixel.** Một ảnh 100,000 × 100,000 pixel (một cảnh vệ tinh lớn hay một bản quét kính hiển vi) với patch 14 pixel sẽ cho $$(100{,}000/14)^2 \approx 51$$ triệu token. Không context window nào chứa nổi; muốn suy luận trên những ảnh như vậy, trước hết phải tổng hợp các ô (tile), ví dụ bằng [[Multiple Instance Learning]].

Bài học: chia ô, dùng nhiều ảnh hay nhiều khung hình video sẽ nhanh chóng vượt quá ngữ cảnh và nhân chi phí lên nhiều lần; hãy tính ngân sách visual token như mọi tài nguyên khác. Ngữ cảnh dài hơn chỉ dời giới hạn ra xa: 128K token chứa được $$131{,}072/576 \approx 227$$ ảnh như vậy, tức chưa đến bốn phút video với một khung hình mỗi giây.

Về [[KV Cache|cache]] và [[Inference Serving|phục vụ mô hình (serving)]], visual token chiếm phần lớn prefill của các prompt đa phương thức ngắn, và có thể được cache lại khi cùng một ảnh được hỏi nhiều lần.
[[Quantization|Lượng tử hóa]] giúp các VLM 7B đến 13B vừa trên một GPU duy nhất khi suy luận.

## Dùng ít hay nhiều token hơn {#using-fewer-or-more-tokens}
Thay vì đưa vào mọi patch, một *resampler* có thể nén chúng thành một tập nhỏ cố định các query token học được (BLIP-2 dùng 32), hoặc LLM có thể đọc đặc trưng ảnh qua các lớp cross-attention bổ sung (Flamingo, Hình 4). Một giải pháp trung gian đơn giản là gộp mỗi nhóm 2×2 đặc trưng patch kề nhau thành một token (nối bốn vector lại, rồi chiếu), giảm 576 token xuống còn 144. Ít token hơn thì rẻ hơn nhưng mất chi tiết nhỏ. Theo hướng ngược lại, các mô hình độ phân giải cao cắt ảnh thành nhiều ô và mã hóa từng ô, làm số token tăng lên nhiều lần.

<figure class="nb-fig">
<img src="/assets/img/notebook/vision-language-models-flamingo.png" alt="Sơ đồ kiến trúc. Hai ảnh, một con chó và một con mèo, mỗi ảnh đi qua một vision encoder đóng băng và một Perceiver Resampler được huấn luyện. Đầu ra của chúng đi vào các lớp GATED XATTN-DENSE được huấn luyện, xen kẽ với các khối LM đóng băng, từ khối thứ nhất đến khối thứ n. Văn bản đã xử lý '&lt;image&gt; This is a very cute dog. &lt;image&gt; This is' đi vào từ phía dưới, được tạo từ ảnh và văn bản xen kẽ, và văn bản đầu ra là 'a very serious cat.'" width="680" loading="lazy">
<figcaption>Hình 4. Flamingo, thiết kế dùng cross-attention. Một vision encoder đóng băng tạo embedding cho mỗi ảnh, một Perceiver Resampler nén đặc trưng của nó thành một số ít token cố định, và các lớp cross-attention có cổng (GATED XATTN-DENSE) mới, chèn vào giữa các khối mô hình ngôn ngữ đóng băng, cho phép phần văn bản đọc các token đó. Ảnh và văn bản có thể xen kẽ trong cùng một chuỗi. Phần màu xanh dương là đóng băng, phần màu tím được huấn luyện.
<span class="nb-credit">Nguồn: Alayrac et al. (2022), <a href="https://arxiv.org/abs/2204.14198">Flamingo: a Visual Language Model for Few-Shot Learning</a>, Fig. 3.</span></figcaption>
</figure>

Độ phân giải là mặt còn lại của sự đánh đổi. Ở 336 pixel, chữ nhỏ và chi tiết nhỏ đều mất. Tỉ lệ (scale) cũng quan trọng: một ô cắt ở sai mức zoom sẽ che mất chính những đặc trưng (chữ in nhỏ trong tài liệu, xe cộ nhỏ trong ảnh chụp từ trên không) mà câu hỏi đang nhắm tới.

### Độ phân giải gốc {#native-resolution}
Các mô hình mới hơn như Qwen2-VL bỏ hình vuông cố định. Encoder tính vị trí của mỗi patch từ hàng và cột của nó thay vì tra một bảng có kích thước cố định ([[Vision Transformer]]), nên ảnh giữ được nguyên hình dạng. Mỗi cạnh được làm tròn đến bội số của 28 pixel (patch 14 pixel, gộp 2×2), và một ảnh rộng $$w$$, cao $$h$$ tốn $$(w/28) \cdot (h/28)$$ token. Lấy một ảnh chụp màn hình 1344×756 với chữ cỡ 12 pixel (Hình 5).

- Ép vào một hình vuông 336×336: 576 token, nhưng chiều rộng co 4× và chiều cao co 2.25×, nên mỗi chữ cái chỉ còn khoảng 3×5 pixel.
- Ở độ phân giải gốc: $$48 \cdot 27 = 1{,}296$$ token, và mỗi chữ cái giữ nguyên 12×12 pixel.
- Cắt thành 2×2 ô 336 pixel cộng một ảnh tổng quan: 2,880 token, mà mỗi chữ cái vẫn chỉ được 6×11 pixel.

<figure class="nb-fig">
<svg viewBox="0 0 640 246" width="640" role="img" aria-label="Một ảnh chụp màn hình được đọc theo ba cách. Ép vào hình vuông 336 nhân 336: 576 token, mỗi token phủ 56 nhân 31.5 pixel, rộng khoảng năm chữ cái. Ở độ phân giải gốc: 1,296 token, mỗi token 28 nhân 28 pixel, rộng hơn hai chữ cái một chút. Phóng to một vùng được đánh dấu: thêm 1,296 token, mỗi token 7 nhân 7 pixel, rộng khoảng nửa chữ cái">
<text class="tb tc" x="104" y="14">ép về 336×336</text><text class="t tc" x="104" y="33">576 token</text>
<text class="tb tc" x="320" y="14">độ phân giải gốc</text><text class="t tc" x="320" y="33">1,296 token</text>
<text class="tb tc" x="536" y="14">phóng to một vùng</text><text class="t tc" x="536" y="33">thêm 1,296 token</text>
<rect class="fm" x="8" y="44" width="192" height="108"/>
<path class="cm" d="M12,52.57H39.14M12,60H33.43M12,67.43H42M12,74.86H36.29M12,82.29H30.57M12,89.71H40.57M12,97.14H34.86M55.14,52.57H122.29M55.14,65.43H129.43M55.14,72H123.71M55.14,78.57H132.29M55.14,85.14H116.57M55.14,91.71H126.57M55.14,98.29H122.29M55.14,104.86H130.86M55.14,111.43H113.71M55.14,118H125.14M55.14,124.57H119.43M55.14,131.14H109.43M150.86,65.43H186.57M150.86,72H180.86M150.86,78.57H188M150.86,85.14H176.57M150.86,91.71H183.71M150.29,117.71H158.86M160.57,117.71H169.14M150.29,125.43H158.86M160.57,125.43H169.14M150.29,133.14H158.86M160.57,133.14H169.14"/>
<path class="c2 thin" stroke-opacity="0.45" d="M16,44v108M24,44v108M32,44v108M40,44v108M48,44v108M56,44v108M64,44v108M72,44v108M80,44v108M88,44v108M96,44v108M104,44v108M112,44v108M120,44v108M128,44v108M136,44v108M144,44v108M152,44v108M160,44v108M168,44v108M176,44v108M184,44v108M192,44v108M8,48.5h192M8,53h192M8,57.5h192M8,62h192M8,66.5h192M8,71h192M8,75.5h192M8,80h192M8,84.5h192M8,89h192M8,93.5h192M8,98h192M8,102.5h192M8,107h192M8,111.5h192M8,116h192M8,120.5h192M8,125h192M8,129.5h192M8,134h192M8,138.5h192M8,143h192M8,147.5h192"/>
<rect class="fm" x="224" y="44" width="192" height="108"/>
<path class="cm" d="M228,52.57H255.14M228,60H249.43M228,67.43H258M228,74.86H252.29M228,82.29H246.57M228,89.71H256.57M228,97.14H250.86M271.14,52.57H338.29M271.14,65.43H345.43M271.14,72H339.71M271.14,78.57H348.29M271.14,85.14H332.57M271.14,91.71H342.57M271.14,98.29H338.29M271.14,104.86H346.86M271.14,111.43H329.71M271.14,118H341.14M271.14,124.57H335.43M271.14,131.14H325.43M366.86,65.43H402.57M366.86,72H396.86M366.86,78.57H404M366.86,85.14H392.57M366.86,91.71H399.71M366.29,117.71H374.86M376.57,117.71H385.14M366.29,125.43H374.86M376.57,125.43H385.14M366.29,133.14H374.86M376.57,133.14H385.14"/>
<path class="c2 thin" stroke-opacity="0.45" d="M228,44v108M232,44v108M236,44v108M240,44v108M244,44v108M248,44v108M252,44v108M256,44v108M260,44v108M264,44v108M268,44v108M272,44v108M276,44v108M280,44v108M284,44v108M288,44v108M292,44v108M296,44v108M300,44v108M304,44v108M308,44v108M312,44v108M316,44v108M320,44v108M324,44v108M328,44v108M332,44v108M336,44v108M340,44v108M344,44v108M348,44v108M352,44v108M356,44v108M360,44v108M364,44v108M368,44v108M372,44v108M376,44v108M380,44v108M384,44v108M388,44v108M392,44v108M396,44v108M400,44v108M404,44v108M408,44v108M412,44v108M224,48h192M224,52h192M224,56h192M224,60h192M224,64h192M224,68h192M224,72h192M224,76h192M224,80h192M224,84h192M224,88h192M224,92h192M224,96h192M224,100h192M224,104h192M224,108h192M224,112h192M224,116h192M224,120h192M224,124h192M224,128h192M224,132h192M224,136h192M224,140h192M224,144h192M224,148h192"/>
<rect class="fm" x="440" y="44" width="192" height="108"/>
<path class="c2 thin" stroke-opacity="0.45" d="M444,44v108M448,44v108M452,44v108M456,44v108M460,44v108M464,44v108M468,44v108M472,44v108M476,44v108M480,44v108M484,44v108M488,44v108M492,44v108M496,44v108M500,44v108M504,44v108M508,44v108M512,44v108M516,44v108M520,44v108M524,44v108M528,44v108M532,44v108M536,44v108M540,44v108M544,44v108M548,44v108M552,44v108M556,44v108M560,44v108M564,44v108M568,44v108M572,44v108M576,44v108M580,44v108M584,44v108M588,44v108M592,44v108M596,44v108M600,44v108M604,44v108M608,44v108M612,44v108M616,44v108M620,44v108M624,44v108M628,44v108M440,48h192M440,52h192M440,56h192M440,60h192M440,64h192M440,68h192M440,72h192M440,76h192M440,80h192M440,84h192M440,88h192M440,92h192M440,96h192M440,100h192M440,104h192M440,108h192M440,112h192M440,116h192M440,120h192M440,124h192M440,128h192M440,132h192M440,136h192M440,140h192M440,144h192M440,148h192"/>
<rect class="c1" x="356" y="112" width="48" height="27"/>
<path class="c1 thin dash" d="M404,112 L440,44 M404,139 L440,152"/>
<rect class="c1" x="440" y="44" width="192" height="108"/>
<text fill="currentColor" style="font-family:monospace;font-size:11.43px" x="481.14" y="70.29">Latte&#160;&#160;4.20</text>
<text fill="currentColor" style="font-family:monospace;font-size:11.43px" x="481.14" y="101.14">Pizza&#160;&#160;9.50</text>
<text fill="currentColor" style="font-family:monospace;font-size:11.43px" x="481.14" y="132">Tổng&#160;&#160;13.70</text>
<text class="ts tc" x="104" y="172">mỗi token phủ 56×31.5 pixel</text>
<text fill="currentColor" style="font-family:monospace;font-size:28px" x="11.6" y="226">Tổng&#160;&#160;13.70</text>
<rect class="f2" x="11.6" y="194.95" width="78.4" height="44.1" fill-opacity="0.22"/><rect class="c2 thick" x="11.6" y="194.95" width="78.4" height="44.1"/>
<text class="ts tc" x="320" y="172">mỗi token phủ 28×28 pixel</text>
<text fill="currentColor" style="font-family:monospace;font-size:28px" x="227.6" y="226">Tổng&#160;&#160;13.70</text>
<rect class="f2" x="227.6" y="197.4" width="39.2" height="39.2" fill-opacity="0.22"/><rect class="c2 thick" x="227.6" y="197.4" width="39.2" height="39.2"/>
<text class="ts tc" x="536" y="172">mỗi token phủ 7×7 pixel</text>
<text fill="currentColor" style="font-family:monospace;font-size:28px" x="443.6" y="226">Tổng&#160;&#160;13.70</text>
<rect class="f2" x="443.6" y="212.1" width="9.8" height="9.8" fill-opacity="0.22"/><rect class="c2 thick" x="443.6" y="212.1" width="9.8" height="9.8"/>
</svg>
<figcaption>Hình 5. Một ảnh chụp màn hình 1344×756, ba cách tiêu visual token. Trên: mỗi ô nhỏ là một token. Dưới: phần chữ 12 pixel mà một token phải mô tả (màu cam). Bước phóng to đọc lại vùng được đánh dấu (màu xanh dương), phóng lớn 4×: vẫn những pixel đó, nhưng số token dành cho chúng nhiều gấp 16 lần.</figcaption>
</figure>

Các mô hình như vậy giới hạn số pixel và thu nhỏ những ảnh vượt giới hạn đó trước khi đọc, nên nếu một mô hình không đọc được tài liệu của bạn, trước hết hãy kiểm tra xem nó nhận được ảnh cỡ nào.

## Câu trả lời chỉ vào vị trí trong ảnh {#answers-that-point-into-the-image}
Câu trả lời cũng có thể nói *ở đâu*; việc này gọi là **grounding**. Không cần thêm head đầu ra nào mới: mô hình viết tọa độ như văn bản, ví dụ `[250, 400, 500, 800]` cho cạnh trái, trên, phải và dưới của một khung bao, hoặc hai số cho một điểm. Những agent làm việc từ ảnh chụp màn hình cần khả năng này để nhấp chuột, và chỉ vào từng vật trước khi đưa ra con số thì [đếm đúng hơn](https://arxiv.org/abs/2409.17146).

**Kiểm tra đơn vị.** Một số mô hình (Qwen3-VL) quy cả hai cạnh về thang 0–1000, số khác (Qwen2.5-VL) dùng pixel của ảnh đầu vào sau khi đổi kích thước. Giả sử một mô hình loại thứ nhất đưa ra khung bao ở trên cho một nút bấm trong ảnh chụp màn hình 1344×756. Tính ra pixel, đó là `[336, 302, 672, 605]` (x nhân 1.344, y nhân 0.756). Khung bao thật của nút là `[350, 300, 690, 610]`, nên [[Object Detection|IoU]] là 0.89, tức là trúng. Nếu đọc chính bốn số của mô hình như pixel thì IoU chỉ còn 0.18, tức là trượt, dù mô hình đã đúng.

## Suy luận trên ảnh {#reasoning-over-images}
Các [[Reasoning and Chain-of-Thought|reasoning model]] học viết những chuỗi suy luận dài bằng reinforcement learning, với phần thưởng mà một chương trình kiểm tra được. Nhiều tác vụ hình ảnh có sẵn phần thưởng như vậy: con số đọc từ biểu đồ là đúng, khung bao chồng khớp với khung bao thật (lấy IoU làm phần thưởng). Phần thưởng lỏng lẻo ở đây cũng bị lợi dụng: một mô hình [được huấn luyện](https://arxiv.org/abs/2504.07615) theo điểm phát hiện vật thể đã học cách đưa ra rất nhiều khung bao thừa. Riêng với ảnh, có hai vấn đề.

- **Chuỗi suy luận trôi xa khỏi ảnh.** Ảnh chỉ được đọc một lần, sau đó mỗi bước chỉ thêm văn bản. Trong một [nghiên cứu](https://arxiv.org/abs/2505.21523) về các reasoning model 3B và 7B, tất cả xây trên Qwen2.5-VL, chuỗi càng dài thì attention dành cho visual token càng giảm và hallucination (ảo giác) càng tăng. Những câu hỏi chủ yếu cần nhìn kỹ được trả lời tốt nhất với chuỗi ngắn đến vừa.
- **Cái nhìn đầu tiên có thể quá thô.** Với công cụ phóng to ([[LLM Agents and Tool Use]]), mô hình viết ra một khung bao và nhận lại vùng đó ở cỡ lớn hơn, dưới dạng các token mới trong ngữ cảnh (bên phải Hình 5). Thứ giúp ích thường là số token tăng thêm, chứ không phải pixel mới: trong một [nghiên cứu](https://arxiv.org/abs/2611.26904), chỉ phóng lớn những gì mô hình đã thấy cũng sửa được phần lớn các lỗi mà việc phóng to từ ảnh gốc sửa được.

Nếu huấn luyện với công cụ phóng to làm điểm số tăng, hãy thử lại khi tắt công cụ: trong một [phân tích](https://arxiv.org/abs/2602.01334), phần lớn mức tăng nằm ở chính mô hình.

## Ảo giác và trả lời mà không nhìn ảnh {#hallucination-and-answering-without-looking}
### Bài kiểm tra có-hay-không cho ảo giác {#a-yes-or-no-test-for-hallucination}
Thói quen sẵn có của mô hình ngôn ngữ (language prior) rất mạnh: VLM mô tả những vật "thường" xuất hiện trong khung cảnh kiểu này nhưng lại không có trong ảnh đang xét. [POPE](https://arxiv.org/abs/2305.10355) hỏi "Trong ảnh có ô tô không?", một nửa số lần về một vật có mặt và một nửa về một vật vắng mặt. Khó nhất là những vật vắng mặt mà lại thường xuất hiện trong khung cảnh như vậy. Coi "có" là lớp dương và báo cáo precision, recall và F1 ([[Evaluation Metrics]]), cùng **yes ratio**, tức tỉ lệ câu trả lời "có", vốn nên ở gần 50%. Với 50 vật có mặt và 50 vật vắng mặt:

| mô hình | "có" với vật có mặt | "có" với vật vắng mặt | accuracy | precision | recall | F1 | yes ratio |
|---|---|---|---|---|---|---|---|
| luôn trả lời "có" | 50 | 50 | 50% | 50% | 100% | 0.67 | 100% |
| A | 48 | 36 | 62% | 57% | 96% | 0.72 | 84% |
| B | 35 | 3 | 82% | 92% | 70% | 0.80 | 38% |

Với A, precision là $$48/(48 + 36) = 57\%$$: 36 trong 84 câu trả lời "có" nói về những vật không hề có. Chỉ nhìn F1 thì không thấy điều này, vì một mô hình không bao giờ nhìn ảnh cũng đã đạt 0.67. Ở phiên bản khó nhất, LLaVA gần giống mô hình đó: nó trả lời "có" cho 99% số câu hỏi. B ít bị ảo giác nhưng bỏ sót 15 trong 50 vật.

Nhãn phải đúng (một lần [kiểm tra lại](https://arxiv.org/abs/2504.15707) cho thấy 9% nhãn "có" của POPE bị sai), và chỉ những vật bạn hỏi mới được kiểm tra. Với các đoạn mô tả tự do, hãy đếm tỉ lệ các vật được nhắc đến mà không có trong ảnh (CHAIR). Để phát hiện một câu trả lời đáng ngờ, hãy lấy mẫu nhiều câu trả lời rồi so ý nghĩa của chúng ([[Calibration and Uncertainty]]).

### Baseline không có ảnh {#baselines-without-the-image}
Nhiều câu hỏi trong [[Evaluating LLMs|benchmark]] có thể trả lời chỉ từ văn bản, nên hãy chạy lại chúng với một ảnh trống, với ảnh bị xáo trộn, hoặc không có ảnh. Giả sử một mô hình đạt 70% trên các câu hỏi bốn lựa chọn khi có ảnh và 55% khi không có. Đoán bừa được 25%, nên trong 45 điểm cao hơn mức đoán bừa chỉ có 15 điểm đến từ việc nhìn. Điều này sát với thực tế: trong một [preprint năm 2026](https://arxiv.org/abs/2603.21687), bốn mô hình hàng đầu vẫn giữ được trung bình 70–80% số điểm trên sáu benchmark khi ảnh bị lặng lẽ bỏ đi. Điểm giảm khi một mô hình được báo rằng thiếu ảnh, nên hãy nói rõ bạn đã chạy baseline nào.

**Cặp ảnh** đưa phép đối chứng vào ngay trong benchmark: một câu hỏi, hai ảnh tương tự, hai đáp án khác nhau, và chỉ được điểm khi đúng cả hai, như các cặp ảnh mà CLIP không phân biệt được ở trên. Một mô hình phớt lờ ảnh và luôn đưa ra câu trả lời có xác suất cao nhất sẽ trả lời y như nhau cả hai lần: đúng một nửa số câu hỏi, nhưng không đúng cặp nào. (Đoán ngẫu nhiên thì đúng một phần tư số cặp.)

## VLM trong agent và với ảnh rất lớn {#vlms-in-agents-and-very-large-images}
- [[LLM Agents and Tool Use]]: các agent đọc ảnh chụp màn hình, biểu đồ và tài liệu chính là VLM; visual token là một phần ngữ cảnh làm việc của chúng.
- [[Multiple Instance Learning]]: các trợ lý cho ảnh gigapixel (cảnh vệ tinh, bản quét kính hiển vi) mã hóa từng ô, tổng hợp chúng thành một biểu diễn cho cả ảnh, rồi mới chuyển một vài token cho LLM.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình kiểu LLaVA dùng ViT với patch 14 pixel trên ảnh 448×448 và đưa mọi patch vào một LLM 7B có context 4,096 token. Có bao nhiêu visual token, và còn bao nhiêu nếu gộp mỗi nhóm 2×2 patch thành một? Nếu ảnh đã gộp đứng đầu, câu hỏi bắt đầu từ vị trí nào khi mỗi token có một chỉ số, và từ vị trí nào khi dùng ba chỉ số (thời gian, hàng, cột)?</summary>

$$(448/14)^2 = 32^2 = 1024$$ visual token, tức một phần tư context; với 0.5 MiB mỗi token, chúng chiếm 512 MiB [[KV Cache]] cho mỗi chuỗi. Gộp theo nhóm 2×2 còn $$1024/4 = 256$$ token, đổi lại mất bớt chi tiết nhỏ. Với một chỉ số cho mỗi token, câu hỏi bắt đầu từ 256. Lưới sau khi gộp là 16×16, nên hàng và cột kết thúc ở 15 và câu hỏi bắt đầu từ 16 (xem [Vị trí trên một lưới](#positions-on-a-grid)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Ở giai đoạn huấn luyện đầu tiên, chỉ projector được huấn luyện. Vì sao lúc đó phải đóng băng LLM?</summary>

Projector khởi đầu ngẫu nhiên, nên các visual token chưa mang nghĩa gì và loss rất lớn. Nếu LLM cũng được huấn luyện, các gradient lớn đó sẽ làm thay đổi trọng số của nó và làm hỏng khả năng ngôn ngữ trong khi nó chạy theo nhiễu. Khi LLM bị đóng băng, cách duy nhất để giảm loss là để $$W$$ tạo ra những vector mà LLM vốn đã đọc đúng; khi chúng đã có nghĩa, giai đoạn 2 mới có thể mở băng LLM một cách an toàn (xem [Hai giai đoạn huấn luyện](#two-training-stages)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một VLM kiểu LLaVA có được huấn luyện để dự đoán cả các visual token, giống như dự đoán từ tiếp theo không?</summary>

Không. Loss chỉ được tính trên các token của câu trả lời. Visual token không nằm trong bộ từ vựng, nên không có "visual token tiếp theo" nào để dự đoán; chúng chỉ đóng vai trò ngữ cảnh để các token văn bản attend tới. Một mô hình viết ảnh thành các token rời rạc lấy từ codebook thì có dự đoán chúng, nhờ đó cũng sinh được ảnh (xem [Huấn luyện với ảnh ngay từ đầu](#training-on-images-from-the-start)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">VLM của bạn đạt 70% trên một benchmark hỏi đáp về ảnh. Làm sao kiểm tra rằng nó thực sự nhìn vào ảnh?</summary>

Chạy lại cùng các câu hỏi khi không có ảnh, hoặc với ảnh bị xáo trộn giữa các câu hỏi, rồi so với mức đoán bừa. Nếu điểm vẫn quanh 70%, thì nhiều câu hỏi trả lời được chỉ nhờ văn bản và thói quen sẵn có của mô hình ngôn ngữ, và benchmark nói được rất ít về khả năng nhìn. Các cặp ảnh tương tự có đáp án khác nhau là phép thử chặt hơn: mô hình không nhìn ảnh chỉ đúng nhiều nhất một phần tư số cặp, và không đúng cặp nào nếu nó luôn trả lời y như nhau (xem [Baseline không có ảnh](#baselines-without-the-image)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Khi được yêu cầu mô tả một bức ảnh nhà bếp, VLM nhắc đến một chiếc máy nướng bánh mì không hề có trong ảnh. Nguyên nhân là gì? Sau đó bạn hỏi nó các câu có-hay-không về 50 vật có mặt và 50 vật vắng mặt, và nó trả lời "có" cho 45 vật thuộc nhóm đầu và 40 vật thuộc nhóm sau. Precision, recall và yes ratio của nó là bao nhiêu, và chúng nói lên điều gì?</summary>

Do thói quen sẵn có của mô hình ngôn ngữ (language prior): máy nướng bánh mì thường có trong cảnh nhà bếp, và LLM điền vào những gì thường gặp chứ không phải những gì nhìn thấy. Precision là $$45/(45 + 40) = 53\%$$, recall $$45/50 = 90\%$$ và yes ratio $$85/100 = 85\%$$. Recall cao không nói lên nhiều, vì mô hình trả lời "có" với gần như mọi thứ: gần một nửa số câu trả lời "có" là ảo giác (xem [Bài kiểm tra có-hay-không cho ảo giác](#a-yes-or-no-test-for-hallucination)).

</details>

## Tìm hiểu thêm {#learn-more}
- [Liu et al., Visual Instruction Tuning (LLaVA)](https://arxiv.org/abs/2304.08485): hình kiến trúc, quy trình huấn luyện hai giai đoạn, và cách dữ liệu chỉ dẫn được sinh ra bằng một mô hình chỉ đọc văn bản.
- [Radford et al., CLIP](https://arxiv.org/abs/2103.00020): image encoder đến từ đâu và vì sao đặc trưng của nó vốn đã khớp với ngôn ngữ.
- [Wang et al., Qwen2-VL](https://arxiv.org/abs/2409.12191): độ phân giải gốc và vị trí theo ba trục, mỗi phần đều có thí nghiệm ablation.
- [Li et al., Evaluating Object Hallucination in Large Vision-Language Models](https://arxiv.org/abs/2305.10355): bài kiểm tra POPE, và cách chọn những vật vắng mặt.
- [Zheng et al., DeepEyes](https://arxiv.org/abs/2505.14362): reinforcement learning cho một mô hình tự quyết định khi nào cần phóng to, kể cả cách thiết kế phần thưởng.
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/posts/2022-06-09-vlm/): bài "Generalized Visual Language Models" tổng quan không gian thiết kế (prefix token, cross-attention, resampler).
- [kipply, Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/): các phép tính KV cache và FLOP dùng trong ví dụ tính tay ở trên.
