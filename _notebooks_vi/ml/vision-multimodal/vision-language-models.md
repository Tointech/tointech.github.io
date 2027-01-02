---
title: Vision-Language Models
subtitle: "Mô hình thị giác–ngôn ngữ"
updated: 2027-01-02
order: 4
tags: [multimodal, llm]
aliases: [VLM, VLMs, LLaVA]
---
> **Vì sao quan trọng?** Một [[Language Models|mô hình ngôn ngữ]] có thể suy luận, giải thích và làm theo chỉ dẫn, nhưng nó không nhìn được ảnh. Vision-language model (VLM, mô hình thị giác–ngôn ngữ) bổ sung khả năng này cho một mô hình ngôn ngữ lớn (LLM). Nó biến một bức ảnh thành vài trăm đến vài nghìn vector, gọi là "visual token" (token hình ảnh), rồi đặt chúng vào đầu vào của LLM bên cạnh các từ. Khi đó bạn có thể hỏi "phim X-quang này có gì bất thường?" hay "biểu đồ này cho thấy điều gì?" và nhận câu trả lời bằng văn bản. Trong thiết kế phổ biến, bản thân LLM được giữ nguyên. Điều chính phải cân nhắc khi thiết kế là dành bao nhiêu token cho một bức ảnh: nhiều token hơn thì thấy nhiều chi tiết hơn, nhưng tốn bộ nhớ và thời gian.

**Cần biết trước:** [[CLIP]] · [[Vision Transformer]] · [[Language Models]] · [[Tokenization]] · [[Embeddings]] · [[Positional Encoding]] · [[Fine-Tuning and LoRA]]<br>**Đọc tiếp:** [[LLM Agents and Tool Use]] · [[Multiple Instance Learning]] · [[KV Cache]] · [[Inference Serving]]
{: .nb-path}

## Một người phiên dịch giữa hai mô hình {#a-translator-between-two-models}
Hãy hình dung image encoder là một người nhìn thấy bức ảnh nhưng nói một thứ tiếng xa lạ, còn LLM là một người suy luận giỏi nhưng chỉ đọc được bộ từ vựng [[Embeddings|embedding]] của riêng mình. **Projector** là một người phiên dịch nhỏ đứng giữa. Encoder cho ra một vector, gọi là đặc trưng (feature), cho mỗi patch (ô vuông nhỏ) của ảnh. Projector biến mỗi vector này thành một vector cùng loại với vector mà LLM dùng cho các từ của nó. Các vector đó được đặt vào đầu vào, chẳng hạn trước câu hỏi, và LLM attend vào chúng như với các từ. Không có gì đánh dấu rằng chúng đến từ một bức ảnh.

Việc huấn luyện gồm hai bước. Trước tiên chỉ huấn luyện người phiên dịch, trên các ảnh kèm chú thích, cho đến khi LLM mô tả được bức ảnh từ đầu ra của nó. Bước này gọi là **căn chỉnh (alignment)**. Sau đó huấn luyện cả LLM, trên các câu hỏi và câu trả lời về ảnh. Bước này gọi là **instruction tuning** (tinh chỉnh theo chỉ dẫn).

## Encoder, projector, mô hình ngôn ngữ {#encoder-projector-language-model}
LLaVA (2023) là một VLM mở ra đời sớm, có thiết kế đơn giản mà nhiều mô hình sau này làm theo (Hình 1). Image encoder $$g$$ của nó là ViT của [[CLIP]], một mạng được huấn luyện trên ảnh kèm chú thích. Nó cắt ảnh $$X_v$$ thành $$N_v$$ patch và cho ra một vector có $$d_v$$ thành phần cho mỗi patch. Xếp thành các hàng, chúng tạo nên ma trận $$Z_v$$. Projector $$W$$ biến mỗi hàng thành một vector có $$d_{\text{LLM}}$$ thành phần, đúng kích thước mà LLM dùng cho các token của nó. Trong công thức, $$W$$ là một ma trận duy nhất; nhiều mô hình dùng một MLP nhỏ gồm hai lớp thay cho nó:

$$
Z_v = g(X_v) \in \mathbb{R}^{N_v \times d_v}, \qquad H_v = Z_v W \in \mathbb{R}^{N_v \times d_{\text{LLM}}} .
$$

**Dùng đặc trưng nào.** ViT còn có thêm một đầu ra, vector [CLS], tóm tắt cả bức ảnh. LLaVA thì dùng đầu ra của mọi patch, vì một vector tóm tắt duy nhất không cho biết mọi thứ nằm ở đâu. Nó lấy chúng từ lớp áp chót của ViT. Trong thử nghiệm của bài báo, một bộ câu hỏi khoa học, lớp cuối cho độ chính xác (accuracy) thấp hơn khoảng một điểm phần trăm. Các tác giả phỏng đoán rằng lớp cuối của CLIP chú trọng hơn đến những tính chất toàn cục và trừu tượng của ảnh, còn lớp ngay trước nó giữ được nhiều hơn các chi tiết cục bộ mà câu hỏi về một vùng cụ thể cần đến.

**LLM nhìn thấy gì.** Các hàng của $$H_v$$ là các visual token. Câu hỏi $$X_q$$ được biến thành vector theo cách thông thường, bằng cách tra từng token của nó trong bảng embedding của LLM; gọi các vector này là $$H_q$$. Cả hai được nối thành một chuỗi. Khi huấn luyện, bài báo đặt ảnh trước hoặc sau câu hỏi đầu tiên một cách ngẫu nhiên.

**Nó học từ đâu.** LLM học dự đoán token tiếp theo, như khi huấn luyện mô hình ngôn ngữ thông thường, nhưng chỉ các token của câu trả lời $$X_a$$ được tính vào loss. Giả sử câu trả lời có $$L$$ token $$x_1, \dots, x_L$$, và $$X_{a, < i}$$ là những token đứng trước token $$i$$. Mô hình, với các tham số $$\theta$$, cho mỗi token câu trả lời một xác suất dựa trên ảnh, câu hỏi và phần câu trả lời đã có. Xác suất của cả câu trả lời là tích của chúng:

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
<figcaption>Hình 1. Một VLM kiểu LLaVA. CLIP ViT (nét đứt) bị đóng băng, tức là trọng số của nó không được huấn luyện thêm. Với patch 14 pixel, một ảnh 336×336 có 24 × 24 = 576 patch, và ViT cho ra một vector 1024 số cho mỗi patch. Projector (màu cam) biến mỗi vector thành 4096 số, độ rộng của LLM này. Các visual token được đặt trước các token văn bản (màu xanh dương), và mô hình ngôn ngữ, ở đây có 7 tỉ tham số (7B), viết ra câu trả lời.</figcaption>
</figure>

Hình 2 là cùng thiết kế đó, theo cách vẽ trong bài báo LLaVA.

<figure class="nb-fig">
<img src="/assets/img/notebook/vision-language-models-llava.png" alt="Sơ đồ kiến trúc LLaVA. Góc dưới bên trái, ảnh X_v đi vào Vision Encoder, cho ra Z_v, rồi Projection W biến Z_v thành một hàng visual token H_v. Bên cạnh đó, chỉ dẫn ngôn ngữ X_q trở thành các token văn bản H_q. Mọi token đi vào một dải rộng có nhãn Language Model f_phi, từ đó các đường dẫn lên các token đầu ra màu xanh lá của Language Response X_a ở trên cùng." loading="lazy">
<figcaption>Hình 2. Kiến trúc LLaVA, với các ký hiệu như trong bài. Vision encoder (một CLIP ViT) biến ảnh X_v thành các đặc trưng Z_v, và phép chiếu W biến chúng thành các visual token H_v. Các token này được đặt trước các token H_q của câu hỏi hay chỉ dẫn X_q. Mô hình ngôn ngữ, ở đây gọi là f_φ, viết ra câu trả lời X_a.
<span class="nb-credit">Nguồn: Liu, Li, Wu and Lee (2023), <a href="https://arxiv.org/abs/2304.08485">Visual Instruction Tuning</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

### Chọn image encoder nào {#which-image-encoder}
LLM chỉ dùng được những gì encoder giữ lại, và thường cũng [không dùng hết](https://arxiv.org/abs/2506.08008). Một [benchmark](https://arxiv.org/abs/2401.06209) cho thấy encoder có thể làm mất những gì. Nó gồm các *cặp ảnh mà CLIP không phân biệt được* (CLIP-blind pairs): hai ảnh trông khác nhau với mắt người nhưng nhận gần như cùng một vector từ CLIP. Mỗi cặp đi kèm một câu hỏi có hai đáp án, và đáp án đúng khác nhau giữa hai ảnh. Chỉ khi trả lời đúng cả hai ảnh mới được điểm, nên một mô hình đoán mò được $$\tfrac12 \cdot \tfrac12 = 25\%$$. Cuối năm 2023, GPT-4V, khi đó là VLM hàng đầu của OpenAI, được 39%. Con người trả lời đúng 96% số câu hỏi.

Các encoder về sau được huấn luyện theo cách khác. [[CLIP|SigLIP]] xét riêng từng cặp ảnh–văn bản, khớp hay không khớp, trong khi CLIP so mỗi ảnh với mọi chú thích trong batch. Vì vậy SigLIP chỉ cần batch nhỏ hơn. SigLIP 2 còn học các nhiệm vụ về từng vùng ảnh, chẳng hạn tìm chỗ mà một cụm từ mô tả, nhờ đó vector của từng patch, thứ mà VLM đọc, tốt lên. Các encoder tự giám sát (self-supervised) như DINOv2 ([[Self-Supervised Learning]]) chỉ được huấn luyện trên ảnh. Vì thế chúng có thể giữ lại những khác biệt mà chú thích ảnh không nhắc đến. Lựa chọn này ít quan trọng hơn nếu encoder được huấn luyện tiếp cùng với LLM: trong một [công thức huấn luyện](https://arxiv.org/abs/2409.17146) mở, khi đó CLIP, SigLIP và DINOv2 chỉ chênh nhau chưa đến hai điểm trên các benchmark.

## Token ảnh đi vào LLM như thế nào {#how-image-tokens-enter-the-llm}
Trong thiết kế này, bên trong LLM không có gì thay đổi. Thay đổi nằm ở cách xây dựng chuỗi đầu vào của nó:

1. Prompt chứa một placeholder (ký hiệu giữ chỗ) ở nơi sẽ đặt ảnh, ví dụ `<image> What is unusual here?`.
2. Văn bản được cắt thành token, và mỗi token được tra trong bảng embedding của LLM. Bước này cho ra một vector có $$d_{\text{LLM}}$$ thành phần cho mỗi token văn bản ([[Embeddings]]).
3. Placeholder được thay bằng $$N_v$$ hàng của $$H_v$$. Nếu ảnh đứng đầu, lúc này chuỗi gồm $$N_v$$ vector hình ảnh, theo sau là các vector văn bản. Tất cả có cùng số thành phần.
4. Từ đây LLM chạy như bình thường. Mỗi token cần một số chỉ vị trí. Trong LLaVA, visual token được đếm như các từ: với một ảnh 336×336 đứng đầu, có 576 visual token, chiếm vị trí 0 đến 575, và câu hỏi bắt đầu từ 576 (một số mô hình mới hơn [đánh số ảnh theo lưới](#positions-on-a-grid)). Trong LLM, mỗi token chỉ attend được vào chính nó và các token đứng trước, nên mọi token văn bản đứng sau ảnh đều attend được vào toàn bộ visual token.
5. Loss chỉ được tính trên các token câu trả lời. Visual token không có mục tiêu dự đoán: chúng không nằm trong bộ từ vựng, nên không có "visual token tiếp theo" nào để dự đoán (trừ khi mô hình cũng [được huấn luyện để tạo ra ảnh](#training-on-images-from-the-start)).

Với LLM, một visual token giống như một từ không có trong bộ từ vựng của nó, nhưng vector của từ đó mang nghĩa kiểu như "một cái tai có lông ở góc trên bên trái".

Dù loss được đo trên câu trả lời, việc huấn luyện vẫn cải thiện được projector. Câu trả lời phụ thuộc vào $$H_v$$, và $$H_v$$ phụ thuộc vào $$W$$, nên backpropagation đưa gradient từ câu trả lời ngược qua các lớp của LLM đến $$H_v$$ rồi đến $$W$$. Điều này vẫn đúng khi LLM bị đóng băng: trọng số của nó không thay đổi, nhưng gradient vẫn đi qua chúng.

### Vị trí trên một lưới {#positions-on-a-grid}
Mỗi token một chỉ số, đếm lần lượt từng hàng, thì che mất hình dạng của ảnh: trong lưới 24×24, patch bên phải cách 1 bước, còn patch ngay bên dưới cách 24 bước.

Qwen2-VL, một VLM năm 2024, cho mỗi token ba chỉ số: thời gian, hàng và cột (Hình 3). Nó dùng chúng trong [[Positional Encoding|RoPE]], cách mà hầu hết LLM mã hóa vị trí. RoPE xoay từng cặp thành phần trong mỗi query và key một góc phụ thuộc vào vị trí. Ở đây, một số cặp xoay theo chỉ số thời gian, một số theo hàng và một số theo cột, nên attention biết được hai patch cách nhau bao xa theo từng chiều. Trong một ảnh tĩnh, mọi patch có cùng chỉ số thời gian; trong video, chỉ số này tăng dần qua từng khung hình. Một token văn bản nhận cùng một số ba lần. Khi đó mọi cặp của nó xoay theo một vị trí duy nhất, như trong LLM thông thường, nên văn bản được đọc như trước. Văn bản sau ảnh bắt đầu từ chỉ số lớn nhất đã dùng cộng một. Trong lưới 24×24, hàng và cột chạy từ 0 đến 23, nên văn bản bắt đầu từ 24 chứ không phải 576.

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

Trong RoPE, các cặp xoay với tốc độ khác nhau. Một cặp nhanh xoay một góc lớn giữa hai vị trí liền nhau, nên phân biệt tốt các vị trí cạnh nhau, nhưng sau vài vị trí nó đã đi hết vòng tròn và lặp lại. Một cặp chậm hầu như không đổi giữa hai vị trí cạnh nhau nhưng vẫn khác nhau ở khoảng cách xa. Vì vậy mỗi chỉ số trong ba chỉ số cần cả hai loại. Qwen2-VL chỉ cho thời gian các cặp nhanh và chỉ cho cột các cặp chậm. Các phiên bản mới cho mỗi chỉ số một hỗn hợp cả hai loại.

## Hai giai đoạn huấn luyện {#two-training-stages}
1. **Căn chỉnh đặc trưng (feature alignment).** Dữ liệu là các ảnh kèm chú thích; LLaVA dùng khoảng 595,000 cặp, chọn từ CC3M, một bộ sưu tập ảnh có chú thích lấy từ web. Image encoder *và* LLM đều bị đóng băng. Chỉ projector được huấn luyện, sao cho LLM viết ra đúng chú thích của mỗi ảnh. Nhờ vậy $$W$$ học cách tạo ra những vector mà LLM đọc được.
2. **Visual instruction tuning.** Dữ liệu là các câu hỏi, chỉ dẫn và câu trả lời về ảnh; LLaVA dùng khoảng 158,000 mẫu. Chúng do một GPT-4 không nhìn thấy ảnh viết ra. Nó nhận chú thích và vị trí của các vật thể dưới dạng văn bản, rồi từ đó soạn các đoạn hội thoại, mô tả chi tiết và câu hỏi suy luận. Image encoder vẫn bị đóng băng. Projector và LLM được huấn luyện, với LLM thì hoặc toàn bộ trọng số, hoặc chỉ những ma trận nhỏ được thêm vào ([[LoRA]]).

**Vì sao đóng băng LLM ở giai đoạn 1?** Lúc đầu projector là ngẫu nhiên, nên LLM nhận những vector vô nghĩa với nó, và loss rất lớn. Nếu LLM cũng được huấn luyện, loss lớn này sẽ làm thay đổi cả trọng số của nó, và nó có thể mất bớt kỹ năng ngôn ngữ trong khi cố hiểu một đầu vào ngẫu nhiên. Khi LLM bị đóng băng, chỉ $$W$$ thay đổi được. Nhiệm vụ khi đó là tìm các vector đầu vào khiến LLM cố định này viết ra đúng chú thích. Cách này cũng rẻ, vì chỉ projector được huấn luyện, với 4 đến 21 triệu tham số ([tính ở phần dưới](#budgeting-visual-tokens-for-a-7b-model)) so với 7 tỉ của LLM. Khi visual token đã mang ý nghĩa, LLM có thể được huấn luyện ở giai đoạn 2. Ở đó nó học cách *sử dụng* chúng: làm theo chỉ dẫn về ảnh, suy luận và trả lời trong hội thoại.

Các mô hình về sau giữ các giai đoạn này nhưng dùng nhiều dữ liệu hơn và đa dạng hơn, như tài liệu quét, biểu đồ, ảnh chụp chữ, và các trang web có ảnh và văn bản xen kẽ. Nhiều mô hình còn thêm một giai đoạn huấn luyện cả vision encoder, để nó thích nghi với những gì LLM cần.

Sau giai đoạn 2, một số mô hình còn được huấn luyện trên các cặp gồm một câu trả lời tốt hơn và một câu kém hơn ([[RLHF and DPO|tối ưu theo sở thích, preference optimization]]). Cách này được dùng để giảm **ảo giác (hallucination)**, tức những câu trả lời nhắc đến các thứ không có trong ảnh.

### Huấn luyện với ảnh ngay từ đầu {#training-on-images-from-the-start}
Ghép hai mô hình có sẵn, như ở trên, thì rẻ. Cách còn lại là dùng ảnh ngay từ lúc mô hình ngôn ngữ được huấn luyện lần đầu (pretraining). Khi đó dữ liệu là hỗn hợp gồm văn bản thuần, ảnh kèm chú thích, và các trang có ảnh và văn bản xen kẽ, và mô hình thường học dự đoán token tiếp theo trong tất cả. Một [thí nghiệm](https://arxiv.org/abs/2403.09611) lần lượt bỏ đi từng loại dữ liệu cho thấy chính các trang có ảnh và văn bản xen kẽ dạy mô hình học từ những ví dụ nằm trong prompt ([[In-Context Learning]]).

Có ba cách xử lý ảnh trong một mô hình như vậy:

- **Ảnh chỉ là đầu vào.** Chúng đi vào dưới dạng vector, như ở trên, và chỉ văn bản được dự đoán.
- **Ảnh là vector, và cũng được dự đoán.** Mô hình còn học cách tạo ra vector ảnh, với một loss thứ hai. Chẳng hạn [Transfusion](https://arxiv.org/abs/2408.11039) dùng loss của [[Diffusion Models]], loại mô hình sinh ảnh bằng cách khử nhiễu từng bước.
- **Ảnh là các mục trong bộ từ vựng.** Một [[Autoencoders and VAEs|codebook]] học được là một danh sách vector cố định, mỗi vector đại diện cho một mảnh ảnh nhỏ. Mỗi mảnh của bức ảnh được thay bằng số thứ tự của mục giống nó nhất. [Chameleon](https://arxiv.org/abs/2405.09818) viết một ảnh 512×512 thành 1,024 con số như vậy, lấy từ một codebook có 8,192 mục. Khi đó *có* visual token tiếp theo để dự đoán, nên mô hình cũng sinh được ảnh. Nhưng những khác biệt giữa một mảnh ảnh và mục thay thế nó bị mất đi, và chữ nhỏ chịu ảnh hưởng trước tiên.

Huấn luyện từ đầu như vậy có đạt chất lượng của một VLM xây trên LLM có sẵn không? Trong một [nghiên cứu](https://arxiv.org/abs/2504.07951) với các mô hình 1 tỉ tham số thì có. Cần chưa tới 100 tỉ token huấn luyện để đuổi kịp ở việc mô tả ảnh, và tới một nghìn tỉ token để đuổi kịp ở văn bản thuần và các trang xen kẽ. Bản thân LLM có sẵn đã được huấn luyện trên hơn hai nghìn tỉ token. Đến cuối năm 2026, cả hai thiết kế đều đang được dùng.

## Tính ngân sách visual token cho một mô hình 7B {#budgeting-visual-tokens-for-a-7b-model}
Một bức ảnh tốn bao nhiêu? Lấy một LLM có 7 tỉ tham số. Các token của nó là những vector 4096 số, và nó có 32 lớp, mỗi lớp 32 attention head, mỗi head làm việc với $$4096/32 = 128$$ số cho mỗi token. Mỗi số được lưu bằng 16 bit, tức 2 byte. Đầu vào của nó chứa được 4,096 token (gọi là **ngữ cảnh**, context). Image encoder là ViT-L/14 của CLIP, với patch 14 pixel và các vector 1024 số.

1. **Số visual token.** Ở 224 pixel: $$(224/14)^2 = 16^2 = 256$$. Ở 336 pixel: $$(336/14)^2 = 24^2 = 576$$.
2. **Kích thước projector.** Một lớp tuyến tính duy nhất biến 1024 số thành 4096 số. Nó có một ma trận trọng số và 4096 bias: $$1024 \cdot 4096 + 4096 = 4{,}198{,}400$$ tham số. MLP thêm một lớp thứ hai từ 4096 sang 4096: $$4{,}198{,}400 + 4096 \cdot 4096 + 4096 = 20{,}979{,}712$$, khoảng 21 triệu, tức 0.3% so với 7 tỉ của LLM. Giai đoạn 1 chỉ huấn luyện chừng này tham số.
3. **Ngữ cảnh.** Chỉ một ảnh 336 pixel đã dùng $$576/4096 = 14\%$$ ngữ cảnh. Để thấy nhiều chi tiết hơn, ta có thể cắt một ảnh lớn thành 2×2 ô 336 pixel và thêm một bản thu nhỏ của cả ảnh. Như vậy là năm ảnh, tức $$5 \cdot 576 = 2{,}880$$ token, hay 70% ngữ cảnh. Tám khung hình video sẽ tốn $$8 \cdot 576 = 4{,}608$$ token và hoàn toàn không vừa. Vì vậy các mô hình video giảm số token của mỗi khung hình, chẳng hạn bằng cách lấy trung bình các token cạnh nhau.
4. **KV cache.** Trong lúc viết câu trả lời, LLM giữ trong bộ nhớ các key và value của attention cho mọi token trước đó, để không phải tính lại. Với mỗi token, nó lưu 2 vector (một key và một value) ở mỗi lớp trong 32 lớp và mỗi head trong 32 head, mỗi vector 128 số, mỗi số 2 byte: $$2 \cdot 32 \cdot 32 \cdot 128 \cdot 2 \text{ bytes} = 524{,}288$$ byte, tức 0.5 MiB (1 MiB là $$1024 \cdot 1024$$ byte). Riêng 576 visual token đã chiếm $$576 \cdot 0.5 = 288$$ MiB trong [[KV Cache]].
5. **Tính toán prefill.** Prefill là lượt chạy đầu tiên, khi LLM đọc toàn bộ prompt. Với mỗi token, từng trọng số trong 7 tỉ trọng số được dùng trong khoảng một phép nhân và một phép cộng. Vì vậy chỉ riêng việc đọc ảnh đã tốn khoảng $$2 \times 7 \times 10^9 \times 576 \approx 8.1 \times 10^{12}$$ phép tính (FLOP), trước khi có từ đầu tiên của câu trả lời. Con số này chưa kể các tích giữa query và key trong attention.
6. **Một ảnh rất lớn.** Một ảnh 100,000 × 100,000 pixel, như một cảnh vệ tinh lớn hay một bản quét kính hiển vi, sẽ cho $$(100{,}000/14)^2 \approx 51$$ triệu patch. Con số này vượt xa đầu vào mà một LLM nhận được. Những ảnh như vậy được cắt thành các ô (tile), và trước hết các ô được cô đọng thành vài vector, ví dụ bằng [[Multiple Instance Learning]].

Vậy các ô ảnh, nhiều ảnh hay nhiều khung hình video nhanh chóng lấp đầy ngữ cảnh. LLM có ngữ cảnh dài hơn chỉ dời giới hạn ra xa: 128K token, tức $$128 \cdot 1024 = 131{,}072$$, chứa được $$131{,}072/576 \approx 227$$ ảnh như vậy, chưa đến bốn phút video với một khung hình mỗi giây.

Trong một câu hỏi ngắn về ảnh, phần lớn token phải đọc là visual token. Nếu có nhiều câu hỏi về cùng một ảnh, phần [[KV Cache|cache]] của ảnh đó có thể được lưu và dùng lại, nên ảnh chỉ phải đọc một lần ([[Inference Serving]]). Lưu trọng số bằng ít bit hơn ([[Quantization|lượng tử hóa]]) giúp chạy được các VLM 7 đến 13 tỉ tham số trên một GPU duy nhất.

## Dùng ít hay nhiều token hơn {#using-fewer-or-more-tokens}
Có vài cách để tốn ít hơn một token cho mỗi patch:

- **Gộp các patch cạnh nhau.** Nối bốn vector của mỗi nhóm 2×2 patch thành một vector dài, rồi để projector biến nó thành một token. Cách này giảm 576 token xuống còn 144.
- **Dùng resampler.** Một mạng nhỏ có một số lượng cố định các vector query học được. Mỗi query attend vào mọi patch và thu thập thông tin từ chúng, và chỉ các kết quả này được đưa vào LLM. BLIP-2, một VLM năm 2023, dùng 32 query, nên mỗi ảnh tốn 32 token.
- **Để ảnh ngoài chuỗi.** Thêm vào LLM các lớp cross-attention, trong đó token văn bản attend vào các vector ảnh. Khi đó ảnh không chiếm chỗ nào trong đầu vào. Flamingo (Hình 4) làm theo cách này, kết hợp với một resampler.

Ít token hơn thì tốn ít bộ nhớ và thời gian hơn, nhưng mất chi tiết nhỏ. Theo hướng ngược lại, ta có thể cắt một ảnh lớn thành các ô và mã hóa từng ô, như đã tính ở trên. Cách đó giữ được nhiều chi tiết hơn và nhân số token lên nhiều lần.

<figure class="nb-fig">
<img src="/assets/img/notebook/vision-language-models-flamingo.png" alt="Sơ đồ kiến trúc. Hai ảnh, một con chó và một con mèo, mỗi ảnh đi qua một vision encoder đóng băng và một Perceiver Resampler được huấn luyện. Đầu ra của chúng đi vào các lớp GATED XATTN-DENSE được huấn luyện, xen kẽ với các khối LM đóng băng, từ khối thứ nhất đến khối thứ n. Văn bản đã xử lý '&lt;image&gt; This is a very cute dog. &lt;image&gt; This is' đi vào từ phía dưới, được tạo từ ảnh và văn bản xen kẽ, và văn bản đầu ra là 'a very serious cat.'" width="680" loading="lazy">
<figcaption>Hình 4. Flamingo, thiết kế dùng cross-attention. Phần màu xanh dương bị đóng băng, phần màu tím được huấn luyện. Một vision encoder biến mỗi ảnh thành các vector patch, và một resampler (Perceiver Resampler) cô đọng chúng thành một số lượng vector nhỏ và cố định. Các lớp cross-attention mới (GATED XATTN-DENSE) nằm giữa các khối của mô hình ngôn ngữ cho phép token văn bản đọc các vector này. "Gated" (có cổng) nghĩa là đầu ra của mỗi lớp mới được nhân với một số học được, ban đầu bằng 0, nên lúc bắt đầu huấn luyện mô hình ngôn ngữ hoạt động như cũ. Ảnh và văn bản có thể xen kẽ trong cùng một đầu vào.
<span class="nb-credit">Nguồn: Alayrac et al. (2022), <a href="https://arxiv.org/abs/2204.14198">Flamingo: a Visual Language Model for Few-Shot Learning</a>, Fig. 3.</span></figcaption>
</figure>

Chi tiết còn bị mất trước cả encoder, khi ảnh bị thu nhỏ. Nếu một trang giấy đầy chữ bị thu về 336×336 pixel, chữ in nhỏ trên đó không còn đọc được, và những chiếc ô tô nhỏ trong ảnh chụp từ trên không chỉ còn vài pixel. Dùng bao nhiêu token cũng không lấy lại được phần này.

### Độ phân giải gốc {#native-resolution}
Các mô hình mới hơn như Qwen2-VL không ép mọi ảnh vào một hình vuông có kích thước cố định. Encoder tính vị trí của mỗi patch từ hàng và cột của nó thay vì tra một bảng có kích thước cố định ([[Vision Transformer]]), nên ảnh giữ được hình dạng và kích thước. Mỗi patch có cạnh 14 pixel, và mỗi nhóm 2×2 patch được gộp thành một token, nên một token phủ 28×28 pixel. Mỗi cạnh của ảnh được làm tròn đến bội số của 28, và một ảnh rộng $$w$$, cao $$h$$ tốn $$(w/28) \cdot (h/28)$$ token.

Lấy một ảnh chụp màn hình rộng 1344 pixel, cao 756 pixel, với các chữ cái 12×12 pixel (Hình 5), và so sánh ba cách đọc nó:

- **Ép vào một hình vuông 336×336.** Cách này tốn 576 token, mỗi patch 14 pixel một token. Chiều rộng co $$1344/336 = 4$$ lần và chiều cao co $$756/336 = 2.25$$ lần, nên mỗi chữ cái chỉ còn khoảng 3×5 pixel.
- **Ở độ phân giải gốc.** Cách này tốn $$(1344/28) \cdot (756/28) = 48 \cdot 27 = 1{,}296$$ token, và mỗi chữ cái giữ nguyên 12×12 pixel.
- **Cắt thành 2×2 ô 336 pixel cộng một ảnh tổng quan.** Cách này tốn 2,880 token, như đã tính ở trên. Bốn ô ghép lại có 672×672 pixel, nên chiều rộng vẫn co 2 lần và chiều cao co 1.125 lần, và mỗi chữ cái chỉ được khoảng 6×11 pixel.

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
<figcaption>Hình 5. Một ảnh chụp màn hình 1344×756, ba cách dùng visual token. Trên: mỗi ô nhỏ là một token. Dưới: phần chữ 12 pixel mà một token phải mô tả (màu cam). Ở bên phải, vùng đánh dấu màu xanh dương được cắt ra, phóng lớn 4 lần theo cả chiều rộng lẫn chiều cao, rồi đọc lại. Nó vẫn chứa những pixel cũ, nhưng giờ có số token nhiều gấp 4 · 4 = 16 lần.</figcaption>
</figure>

Ngay cả các mô hình này cũng có một số pixel tối đa và thu nhỏ những ảnh vượt mức đó. Nếu một mô hình không đọc được tài liệu của bạn, trước hết hãy kiểm tra xem ảnh còn lớn bao nhiêu khi đến encoder.

## Câu trả lời chỉ vào vị trí trong ảnh {#answers-that-point-into-the-image}
Câu trả lời cũng có thể nói *ở đâu*; việc này gọi là **grounding**. Mô hình không cần thêm bộ phận nào cho việc này, vì nó có thể viết tọa độ như văn bản, ví dụ `[250, 400, 500, 800]` cho cạnh trái, trên, phải và dưới của một khung (box), hoặc hai số cho một điểm. Những chương trình điều khiển máy tính qua ảnh chụp màn hình cần khả năng này để biết phải nhấp vào đâu. Mô hình cũng [đếm đúng hơn](https://arxiv.org/abs/2409.17146) nếu trước hết nó chỉ vào từng vật rồi mới đưa ra con số.

**Kiểm tra đơn vị.** Một số mô hình (Qwen3-VL) cho tọa độ theo thang từ 0 đến 1000 ở mỗi cạnh, bất kể ảnh lớn bao nhiêu. Số khác (Qwen2.5-VL) dùng pixel của ảnh đầu vào sau khi đổi kích thước. Giả sử một mô hình loại thứ nhất được hỏi về một nút bấm trong ảnh chụp màn hình 1344×756 và trả lời `[250, 400, 500, 800]`. Để đổi ra pixel, nhân các số theo chiều ngang với $$1344/1000$$ và các số theo chiều dọc với $$756/1000$$. Ta được `[336, 302, 672, 605]`. Giả sử vị trí thật của nút là `[350, 300, 690, 610]`. Mức khớp giữa hai khung được đo bằng [[Object Detection|IoU]] (intersection over union): diện tích phần chung chia cho diện tích của toàn bộ vùng được ít nhất một khung phủ, nên 1 là khớp hoàn hảo. Ở đây IoU là 0.89, mà từ 0.5 trở lên thường được tính là trúng. Nếu đọc thẳng bốn số của mô hình như pixel thì IoU chỉ còn 0.18. Nhìn con số đó, ta tưởng mô hình trả lời trượt, dù nó đã đúng.

## Suy luận trên ảnh {#reasoning-over-images}
Các [[Reasoning and Chain-of-Thought|reasoning model]] viết ra nhiều bước trung gian, gọi là chuỗi suy luận (chain of thought), trước khi trả lời. Chúng học điều này bằng reinforcement learning: chúng thử, và một chương trình cho phần thưởng khi kết quả đúng. Nhiều tác vụ hình ảnh có thể được chương trình kiểm tra. Con số đọc từ biểu đồ là đúng hoặc sai, và độ chồng khớp của một khung với khung thật (IoU) có thể dùng ngay làm phần thưởng. Một phần thưởng không đo đúng điều bạn muốn sẽ bị lợi dụng, giống như với văn bản. Một mô hình [được huấn luyện](https://arxiv.org/abs/2504.07615) theo điểm số về tìm vật thể đã học cách đưa ra rất nhiều khung thừa. Riêng với ảnh, có hai vấn đề.

- **Chuỗi suy luận trôi xa khỏi ảnh.** Ảnh chỉ được đọc một lần, sau đó mỗi bước chỉ thêm văn bản. Trong một [nghiên cứu](https://arxiv.org/abs/2505.21523) về các reasoning model 3 và 7 tỉ tham số, tất cả xây trên VLM Qwen2.5-VL, chuỗi càng dài thì càng ít chú ý đến visual token và càng mô tả nhiều thứ không có trong ảnh. Những câu hỏi chủ yếu cần nhìn kỹ được trả lời tốt nhất với chuỗi ngắn đến vừa.
- **Cái nhìn đầu tiên có thể quá thô.** Một số mô hình gọi được công cụ phóng to ([[LLM Agents and Tool Use]]). Mô hình viết ra một khung, rồi vùng đó được cắt ra, phóng lớn và thêm vào đầu vào dưới dạng các token mới (bên phải Hình 5). Lợi ích thường đến từ số token tăng thêm chứ không phải từ pixel mới. Trong một [nghiên cứu](https://arxiv.org/abs/2611.26904), chỉ phóng lớn phiên bản ảnh mà mô hình đã thấy cũng sửa được phần lớn các lỗi mà việc phóng to từ ảnh gốc sửa được.

Nếu huấn luyện với công cụ phóng to làm điểm số tăng, hãy thử lại mô hình đã huấn luyện khi tắt công cụ. Trong một [phân tích](https://arxiv.org/abs/2602.01334), phần lớn mức tăng vẫn còn khi không có công cụ, tức là việc huấn luyện đã cải thiện chính mô hình và bước phóng to chỉ góp thêm rất ít.

## Ảo giác và trả lời mà không nhìn ảnh {#hallucination-and-answering-without-looking}
### Bài kiểm tra có-hay-không cho ảo giác {#a-yes-or-no-test-for-hallucination}
Từ việc huấn luyện trên văn bản, LLM đã học được những gì thường đi cùng nhau, ví dụ đường phố thì có ô tô. Hiểu biết này gọi là **language prior** (thói quen sẵn có của mô hình ngôn ngữ). Nó có thể lấn át bức ảnh: khi đó VLM nhắc đến những vật thường xuất hiện trong khung cảnh như vậy nhưng không có trong ảnh này.

[POPE](https://arxiv.org/abs/2305.10355) là một bài kiểm tra cho điều đó. Nó đặt các câu hỏi như "Trong ảnh có ô tô không?", một nửa về những vật có mặt và một nửa về những vật vắng mặt. Phiên bản khó nhất hỏi về những vật vắng mặt mà thường xuất hiện cùng các vật trong ảnh. Kết quả được báo cáo bằng bốn con số ([[Evaluation Metrics]]):

- **Precision:** trong mọi câu trả lời "có", tỉ lệ câu đúng.
- **Recall:** trong mọi vật có mặt, tỉ lệ vật được trả lời "có".
- **F1:** một con số kết hợp cả hai, $$2 \cdot \text{precision} \cdot \text{recall} / (\text{precision} + \text{recall})$$.
- **Yes ratio:** tỉ lệ câu "có" trong mọi câu trả lời. Một nửa số vật có mặt, nên tỉ lệ này phải gần 50%.

Đây là ba mô hình tự đặt ra, mỗi mô hình được hỏi về 50 vật có mặt và 50 vật vắng mặt:

| mô hình | "có" với vật có mặt | "có" với vật vắng mặt | accuracy | precision | recall | F1 | yes ratio |
|---|---|---|---|---|---|---|---|
| luôn trả lời "có" | 50 | 50 | 50% | 50% | 100% | 0.67 | 100% |
| A | 48 | 36 | 62% | 57% | 96% | 0.72 | 84% |
| B | 35 | 3 | 82% | 92% | 70% | 0.80 | 38% |

Mô hình A trả lời "có" $$48 + 36 = 84$$ lần, và 36 lần trong số đó nói về những vật không hề có, nên precision của nó là $$48/84 = 57\%$$. F1 bằng 0.72 trông cũng khá, cho đến khi bạn thấy rằng luôn trả lời "có" mà không hề nhìn ảnh cũng đã được 0.67. Yes ratio 84% cho thấy vấn đề. Ở phiên bản khó nhất của POPE, LLaVA gần giống hàng đầu tiên: nó trả lời "có" cho 99% số câu hỏi. Mô hình B ít bị ảo giác, chỉ 3 câu "có" sai, nhưng bỏ sót 15 trong 50 vật có mặt.

POPE có hai giới hạn. Nhãn của nó không hoàn hảo: một lần [kiểm tra lại](https://arxiv.org/abs/2504.15707) cho thấy 9% nhãn "có" bị sai. Và nó chỉ kiểm tra những vật mà bạn hỏi. Nếu mô hình viết một đoạn mô tả tự do, ta có thể đếm tỉ lệ các vật được nhắc đến mà không có trong ảnh; phép đo này gọi là CHAIR. Để biết một câu trả lời riêng lẻ có đáng ngờ không, hãy để mô hình trả lời nhiều lần và xem các câu trả lời có cùng ý nghĩa không ([[Calibration and Uncertainty]]).

### Baseline không có ảnh {#baselines-without-the-image}
Nhiều câu hỏi trong [[Evaluating LLMs|benchmark]] có thể trả lời chỉ từ văn bản, nên hãy chạy lại chúng với một ảnh trống, với ảnh bị xáo trộn, hoặc không có ảnh. Giả sử một mô hình đạt 70% trên các câu hỏi bốn lựa chọn khi nhìn thấy ảnh, và 55% khi không. Đoán bừa được 25%, nên mô hình cao hơn mức đoán mò $$70 - 25 = 45$$ điểm. Chỉ $$70 - 55 = 15$$ điểm trong số đó đến từ việc nhìn ảnh. Điều này sát với thực tế: trong một [preprint năm 2026](https://arxiv.org/abs/2603.21687), bốn mô hình hàng đầu vẫn giữ được trung bình 70–80% số điểm trên sáu benchmark khi ảnh bị bỏ đi mà không báo cho chúng biết. Khi một mô hình được báo rằng thiếu ảnh, điểm của nó giảm. Vì vậy khi báo cáo một phép thử như thế, hãy nói rõ nó được thực hiện ra sao.

**Cặp ảnh** đưa phép kiểm tra này vào ngay trong benchmark, như các cặp ảnh mà CLIP không phân biệt được ở trên: một câu hỏi, hai ảnh tương tự, hai đáp án khác nhau, và chỉ được điểm khi đúng cả hai. Một mô hình phớt lờ ảnh và luôn đưa ra câu trả lời có xác suất cao nhất sẽ trả lời y như nhau cả hai lần. Nó đúng một nửa số câu hỏi, nhưng không đúng cặp nào. Một mô hình chọn ngẫu nhiên một trong hai đáp án thì đúng một phần tư số cặp.

## VLM trong agent và với ảnh rất lớn {#vlms-in-agents-and-very-large-images}
- **Agent.** Agent là một LLM làm việc qua nhiều bước và dùng được công cụ ([[LLM Agents and Tool Use]]). Nếu nó phải đọc ảnh chụp màn hình, biểu đồ hay tài liệu, LLM bên trong phải là một VLM. Khi đó mỗi ảnh chụp màn hình mà nó xem lại thêm visual token vào ngữ cảnh.
- **Ảnh rất lớn.** Các trợ lý cho cảnh vệ tinh hay bản quét kính hiển vi có hàng tỉ pixel trước hết mã hóa ảnh theo từng ô. Chúng kết hợp các ô thành vài vector, như trong [[Multiple Instance Learning]], và chỉ những vector này được đưa vào LLM dưới dạng token.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình kiểu LLaVA dùng ViT với patch 14 pixel trên ảnh 448×448 và đưa mọi patch vào một LLM 7B có ngữ cảnh 4,096 token. Có bao nhiêu visual token, và còn bao nhiêu nếu gộp mỗi nhóm 2×2 patch thành một? Nếu ảnh đã gộp đứng đầu, câu hỏi bắt đầu từ vị trí nào khi mỗi token có một chỉ số, và từ vị trí nào khi dùng ba chỉ số (thời gian, hàng, cột)?</summary>

Có $$(448/14)^2 = 32^2 = 1024$$ visual token, tức một phần tư của ngữ cảnh 4,096 token. Với mô hình 7B đã tính trong bài, mỗi token chiếm 0.5 MiB [[KV Cache]], nên bức ảnh chiếm 512 MiB. Gộp theo nhóm 2×2 còn $$1024/4 = 256$$ token, và mất bớt chi tiết nhỏ. Với một chỉ số cho mỗi token, ảnh chiếm vị trí 0 đến 255 và câu hỏi bắt đầu từ 256. Với (thời gian, hàng, cột), lưới sau khi gộp là 16×16, nên hàng và cột chạy từ 0 đến 15 và câu hỏi bắt đầu từ 16 (xem [Vị trí trên một lưới](#positions-on-a-grid)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Ở giai đoạn huấn luyện đầu tiên, chỉ projector được huấn luyện. Vì sao lúc đó phải đóng băng LLM?</summary>

Projector khởi đầu ngẫu nhiên, nên các visual token chưa mang nghĩa gì và loss rất lớn. Nếu LLM cũng được huấn luyện, loss lớn này sẽ làm thay đổi cả trọng số của nó, và nó có thể mất bớt kỹ năng ngôn ngữ trong khi cố hiểu một đầu vào ngẫu nhiên. Khi LLM bị đóng băng, cách duy nhất để giảm loss là để projector $$W$$ tạo ra những vector mà LLM vốn đã đọc đúng. Khi visual token đã mang ý nghĩa, LLM có thể được huấn luyện ở giai đoạn 2 (xem [Hai giai đoạn huấn luyện](#two-training-stages)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một VLM kiểu LLaVA có được huấn luyện để dự đoán cả các visual token, giống như dự đoán từ tiếp theo không?</summary>

Không. Loss chỉ được tính trên các token của câu trả lời. Visual token không nằm trong bộ từ vựng, nên không có "visual token tiếp theo" nào để dự đoán; chúng chỉ đóng vai trò ngữ cảnh để các token văn bản attend tới. Một mô hình viết ảnh thành các token rời rạc lấy từ codebook thì có dự đoán chúng, nhờ đó cũng sinh được ảnh (xem [Huấn luyện với ảnh ngay từ đầu](#training-on-images-from-the-start)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">VLM của bạn đạt 70% trên một benchmark hỏi đáp về ảnh. Làm sao kiểm tra rằng nó thực sự nhìn vào ảnh?</summary>

Chạy lại cùng các câu hỏi khi không có ảnh, hoặc với ảnh bị xáo trộn giữa các câu hỏi, rồi so với mức đoán mò. Nếu điểm vẫn quanh 70%, thì nhiều câu hỏi trả lời được chỉ nhờ văn bản và thói quen sẵn có của mô hình ngôn ngữ, và benchmark nói được rất ít về khả năng nhìn. Các cặp ảnh tương tự có đáp án khác nhau là phép thử chặt hơn: với hai đáp án có thể, mô hình không nhìn ảnh chỉ đúng nhiều nhất một phần tư số cặp, và không đúng cặp nào nếu nó luôn trả lời y như nhau (xem [Baseline không có ảnh](#baselines-without-the-image)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Khi được yêu cầu mô tả một bức ảnh nhà bếp, VLM nhắc đến một chiếc máy nướng bánh mì không hề có trong ảnh. Nguyên nhân là gì? Sau đó bạn hỏi nó các câu có-hay-không về 50 vật có mặt và 50 vật vắng mặt, và nó trả lời "có" cho 45 vật thuộc nhóm đầu và 40 vật thuộc nhóm sau. Precision, recall và yes ratio của nó là bao nhiêu, và chúng nói lên điều gì?</summary>

Nguyên nhân là language prior, tức những gì LLM học được từ văn bản về các thứ thường đi cùng nhau: máy nướng bánh mì thường có trong nhà bếp, nên nó nhắc đến một chiếc dù không nhìn thấy. Trong bài kiểm tra, nó trả lời "có" $$45 + 40 = 85$$ lần trong 100 câu, nên yes ratio là $$85/100 = 85\%$$. Precision là $$45/85 = 53\%$$, tức tỉ lệ câu "có" đúng. Recall là $$45/50 = 90\%$$, tức tỉ lệ vật có mặt mà nó tìm ra. Recall cao không nói lên nhiều, vì mô hình trả lời "có" với gần như mọi thứ, và 40 trong 85 câu "có" của nó là sai (xem [Bài kiểm tra có-hay-không cho ảo giác](#a-yes-or-no-test-for-hallucination)).

</details>

## Tìm hiểu thêm {#learn-more}
- [Liu et al., Visual Instruction Tuning (LLaVA)](https://arxiv.org/abs/2304.08485): hình kiến trúc, quy trình huấn luyện hai giai đoạn, và cách dữ liệu chỉ dẫn được sinh ra bằng một mô hình chỉ đọc văn bản.
- [Radford et al., CLIP](https://arxiv.org/abs/2103.00020): image encoder đến từ đâu và vì sao đặc trưng của nó vốn đã khớp với ngôn ngữ.
- [Wang et al., Qwen2-VL](https://arxiv.org/abs/2409.12191): độ phân giải gốc và vị trí theo (thời gian, hàng, cột), mỗi phần đều có thí nghiệm so sánh mô hình khi có và không có nó.
- [Li et al., Evaluating Object Hallucination in Large Vision-Language Models](https://arxiv.org/abs/2305.10355): bài kiểm tra POPE, và cách chọn những vật vắng mặt.
- [Zheng et al., DeepEyes](https://arxiv.org/abs/2505.14362): reinforcement learning cho một mô hình tự quyết định khi nào cần phóng to, kể cả cách thiết kế phần thưởng.
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/posts/2022-06-09-vlm/): bài "Generalized Visual Language Models" tổng quan không gian thiết kế (prefix token, cross-attention, resampler).
- [kipply, Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/): các phép tính KV cache và FLOP dùng trong ví dụ tính tay ở trên.
