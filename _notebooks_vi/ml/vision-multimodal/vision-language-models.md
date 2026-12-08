---
title: Vision-Language Models
subtitle: "Mô hình thị giác–ngôn ngữ"
status: leaf
updated: 2026-12-07
order: 4
tags: [multimodal, llm]
aliases: [VLM, VLMs, LLaVA]
---
> **Vì sao quan trọng?** Một [[Language Models|mô hình ngôn ngữ]] có thể suy luận, giải thích và làm theo chỉ dẫn, nhưng nó không nhìn thấy gì. Vision-language model (VLM, mô hình thị giác–ngôn ngữ) cho nó đôi mắt: nó biến một bức ảnh thành vài trăm "token hình ảnh" mà LLM đọc như đọc chữ, nhờ đó bạn có thể hỏi "phim X-quang này có gì bất thường?" hay "biểu đồ này cho thấy điều gì?" và nhận câu trả lời bằng văn bản. Điều bất ngờ là cần rất ít cơ chế mới, nên câu hỏi thiết kế chính là ngân sách token, chứ không phải kiến trúc.

**Cần biết trước:** [[CLIP]] · [[Vision Transformer]] · [[Language Models]] · [[Tokenization]] · [[Embeddings]] · [[Fine-Tuning and LoRA]]<br>**Đọc tiếp:** [[LLM Agents and Tool Use]] · [[Multiple Instance Learning]] · [[KV Cache]] · [[Inference Serving]]
{: .nb-path}

## Một người phiên dịch giữa hai mô hình {#a-translator-between-two-models}
Hãy hình dung image encoder là một người nhìn thấy bức ảnh nhưng nói một thứ tiếng xa lạ, còn LLM là một người suy luận giỏi nhưng chỉ đọc được bộ từ vựng [[Embeddings|embedding]] của riêng mình. **Projector** là một người phiên dịch nhỏ đứng giữa: nó ánh xạ đặc trưng của mỗi patch ảnh thành một vector nằm trong không gian word embedding của LLM. LLM không hề biết các vector này không đến từ tokenizer của nó; chúng chỉ đơn giản nằm trong ngữ cảnh, trước câu hỏi, và mô hình attend vào chúng như mọi token khác.

Việc huấn luyện cũng theo đúng logic đó. Trước tiên, dạy riêng người phiên dịch cách mô tả ảnh (căn chỉnh, alignment); sau đó dạy cả hệ thống cách trò chuyện về ảnh (instruction tuning).

## Encoder, projector, mô hình ngôn ngữ {#encoder-projector-language-model}
Trong thiết kế kiểu LLaVA, một image encoder đã pretrain $$g$$, thường là ViT của [[CLIP]], biến ảnh $$X_v$$ thành các đặc trưng patch; một projector $$W$$ (một lớp tuyến tính, hoặc một MLP 2 lớp) ánh xạ chúng sang độ rộng của LLM:

$$
Z_v = g(X_v) \in \mathbb{R}^{N_v \times d_v}, \qquad H_v = Z_v W \in \mathbb{R}^{N_v \times d_{\text{LLM}}} .
$$

LLaVA dùng toàn bộ đầu ra patch của lớp áp chót trong ViT (không chỉ vector [CLS] đã gộp), nên $$N_v$$ bằng số patch. Vì sao không lấy lớp cuối: lớp cuối của CLIP bị contrastive loss định hình để tạo ra một bản tóm tắt toàn cục duy nhất, còn lớp ngay trước nó giữ nhiều chi tiết cục bộ hơn cho từng patch, thứ mà các câu hỏi về một vùng cụ thể cần đến. Các visual token $$H_v$$ được đặt trước phần chỉ dẫn văn bản đã embedding $$H_q$$, và LLM được huấn luyện với loss dự đoán token tiếp theo quen thuộc, chỉ tính trên các token câu trả lời $$X_a$$:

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

## Token ảnh đi vào LLM như thế nào {#how-image-tokens-enter-the-llm}
Bên trong LLM không có gì thay đổi. Thay đổi nằm ở cách xây dựng chuỗi đầu vào của nó:

1. Prompt chứa một placeholder ở chỗ đặt ảnh, ví dụ `<image> What is unusual here?`.
2. Văn bản được tokenize và mỗi token ID được tra trong bảng embedding của LLM, cho ra một vector $$d_{\text{LLM}}$$ chiều cho mỗi token văn bản ([[Embeddings]]).
3. Placeholder duy nhất đó được thay bằng $$N_v$$ hàng của $$H_v$$. Lúc này chuỗi gồm $$N_v$$ vector hình ảnh, theo sau là các vector văn bản, tất cả cùng độ rộng.
4. Từ đây LLM chạy như bình thường. Chỉ số vị trí cứ thế đánh tiếp qua phần ảnh: nếu ảnh đứng đầu, 576 visual token chiếm vị trí 0 đến 575 và câu hỏi bắt đầu từ 576. Causal attention cho phép mọi token văn bản attend vào toàn bộ visual token, vì chúng đứng trước.
5. Loss chỉ được tính trên các token câu trả lời. Visual token không có mục tiêu dự đoán: chúng không nằm trong bộ từ vựng, nên không có "visual token tiếp theo" nào để dự đoán.

Với LLM, một visual token là một từ chưa từng có trong bộ từ vựng của nó, nhưng embedding của từ đó tình cờ lại mang nghĩa "một cái tai có lông ở góc trên bên trái". Đó cũng là lý do gradient có thể đến được projector: nó chảy ngược qua các lớp của LLM (đóng băng hay không) vào $$H_v$$ rồi vào $$W$$.

## Hai giai đoạn huấn luyện {#two-training-stages}
1. **Căn chỉnh đặc trưng (feature alignment).** Các cặp ảnh–chú thích (khoảng 595K cặp, lọc từ CC3M, trong LLaVA). Đóng băng image encoder *và* LLM; chỉ huấn luyện projector sao cho LLM sinh ra đúng chú thích. Bước này dạy $$W$$ đưa vector vào đúng vùng của không gian embedding.
2. **Visual instruction tuning.** Các đoạn hội thoại đa phương thức (khoảng 158K trong LLaVA, do một GPT-4 chỉ đọc văn bản sinh ra từ chú thích và khung bao vật thể: hỏi–đáp, mô tả chi tiết, suy luận). Giữ image encoder đóng băng; huấn luyện projector và LLM, toàn bộ hoặc bằng [[LoRA]].

**Vì sao đóng băng LLM ở giai đoạn 1?** Lúc đầu projector là ngẫu nhiên, nên đầu ra của nó là những vector tùy ý, vô nghĩa với LLM, và loss rất lớn. Nếu LLM được phép huấn luyện, các gradient lớn đó cũng sẽ chảy vào trọng số của nó và làm hỏng kỹ năng ngôn ngữ của nó trong khi chạy theo nhiễu. Khi LLM bị đóng băng, thứ duy nhất có thể thay đổi là $$W$$, nên nhiệm vụ trở thành "tìm các vector đầu vào mà LLM cố định này đọc ra đúng chú thích": giống như học một soft prompt cho mỗi ảnh. Cách này cũng rẻ, vì chỉ có projector (từ 4M đến 21M tham số, tính ở dưới) được huấn luyện. Khi visual token đã mang ý nghĩa, giai đoạn 2 có thể an toàn bỏ đóng băng LLM và dạy nó *sử dụng* chúng: làm theo chỉ dẫn, suy luận, trả lời trong hội thoại.

Các công thức về sau giữ nguyên khung này nhưng mở rộng quy mô: nhiều dữ liệu hơn và đa dạng hơn (tài liệu, biểu đồ, OCR, các trang xen kẽ ảnh và văn bản), và thường có thêm một giai đoạn bỏ đóng băng cả vision encoder, để nó thích nghi với những gì LLM cần.

Nói theo ngôn ngữ [[Fine-Tuning and LoRA|fine-tuning]], giai đoạn 2 là instruction tuning, thường dùng LoRA để tiết kiệm bộ nhớ; [[RLHF and DPO|tối ưu theo sở thích (preference optimisation)]] cũng được dùng để giảm các câu trả lời bịa đặt.

## Tính ngân sách visual token cho một mô hình 7B {#budgeting-visual-tokens-for-a-7b-model}
Lấy một LLM 7B (độ rộng 4096, 32 lớp, 32 head kích thước 128, giá trị 16-bit, ngữ cảnh 4,096 token) với một encoder CLIP ViT-L/14 (độ rộng 1024).

1. **Số visual token.** Ở 224 pixel: $$(224/14)^2 = 16^2 = 256$$. Ở 336 pixel: $$(336/14)^2 = 24^2 = 576$$.
2. **Kích thước projector.** Tuyến tính 1024 → 4096: $$1024 \cdot 4096 + 4096 = 4{,}198{,}400$$ tham số. MLP 1024 → 4096 → 4096: $$4{,}198{,}400 + 4096 \cdot 4096 + 4096 = 20{,}979{,}712$$, khoảng 21M, tức 0.3% của LLM. Giai đoạn 1 chỉ huấn luyện chừng này tham số.
3. **Ngữ cảnh.** Chỉ một ảnh 336 pixel đã dùng $$576/4096 = 14\%$$ ngữ cảnh. Cắt ảnh thành 2×2 ô cộng thêm một ảnh tổng quan thu nhỏ sẽ tốn $$5 \cdot 576 = 2{,}880$$ token (70%). Tám khung hình video sẽ tốn $$8 \cdot 576 = 4{,}608$$ token và hoàn toàn không vừa, đó là lý do các mô hình video phải gộp (pool) hoặc lấy mẫu lại (resample) từng khung hình.
4. **KV cache.** Mỗi token lưu một key và một value ở mỗi lớp: $$2 \cdot 32 \cdot 32 \cdot 128 \cdot 2 \text{ bytes} = 524{,}288$$ byte = 0.5 MiB. Riêng 576 visual token đã chiếm $$288$$ MiB cho mỗi chuỗi trong [[KV Cache]].
5. **Tính toán prefill.** Khoảng $$2 \times 7 \times 10^9 \times 576 \approx 8.1 \times 10^{12}$$ FLOP chỉ để đọc các token ảnh (chưa kể attention), trước khi sinh ra dù chỉ một token câu trả lời.
6. **Một ảnh gigapixel.** Một ảnh 100,000 × 100,000 pixel (một cảnh vệ tinh lớn hay một bản quét kính hiển vi) với patch 14 pixel sẽ cho $$(100{,}000/14)^2 \approx 51$$ triệu token. Không context window nào chứa nổi; muốn suy luận trên những ảnh như vậy, trước hết phải tổng hợp các ô (tile), ví dụ bằng [[Multiple Instance Learning]].

Bài học: chia ô, dùng nhiều ảnh hay nhiều khung hình video sẽ nhanh chóng vượt quá ngữ cảnh và nhân chi phí lên nhiều lần; hãy tính ngân sách visual token như mọi tài nguyên khác.

Về [[KV Cache|cache]] và [[Inference Serving|phục vụ mô hình (serving)]], visual token chiếm phần lớn prefill của các prompt đa phương thức ngắn, và có thể được cache lại khi cùng một ảnh được hỏi nhiều lần.
[[Quantization|Lượng tử hóa]] giúp các VLM 7B đến 13B vừa trên một GPU duy nhất khi suy luận.

## Ít token hơn hay nhiều hơn: các lựa chọn thiết kế {#fewer-tokens-or-more-design-alternatives}
Thay vì đưa vào mọi patch, một *resampler* có thể nén chúng thành một tập nhỏ cố định các query token học được (BLIP-2 dùng 32), hoặc LLM có thể đọc đặc trưng ảnh qua các lớp cross-attention bổ sung (Flamingo). Một giải pháp trung gian đơn giản là gộp mỗi nhóm 2×2 đặc trưng patch kề nhau thành một token (nối bốn vector lại, rồi chiếu), giảm 576 token xuống còn 144. Ít token hơn thì rẻ hơn nhưng mất chi tiết nhỏ. Theo hướng ngược lại, các mô hình độ phân giải cao cắt ảnh thành nhiều ô và mã hóa từng ô, làm số token tăng lên nhiều lần.

<figure class="nb-fig">
<img src="/assets/img/notebook/vision-language-models-flamingo.png" alt="Sơ đồ kiến trúc. Hai ảnh, một con chó và một con mèo, mỗi ảnh đi qua một vision encoder đóng băng và một Perceiver Resampler được huấn luyện. Đầu ra của chúng đi vào các lớp GATED XATTN-DENSE được huấn luyện, xen kẽ với các khối LM đóng băng, từ khối thứ nhất đến khối thứ n. Văn bản đã xử lý '&lt;image&gt; This is a very cute dog. &lt;image&gt; This is' đi vào từ phía dưới, được tạo từ ảnh và văn bản xen kẽ, và văn bản đầu ra là 'a very serious cat.'" width="680" loading="lazy">
<figcaption>Hình 3. Flamingo, thiết kế dùng cross-attention. Một vision encoder đóng băng tạo embedding cho mỗi ảnh, một Perceiver Resampler nén đặc trưng của nó thành một số ít token cố định, và các lớp cross-attention có cổng (GATED XATTN-DENSE) mới, chèn vào giữa các khối mô hình ngôn ngữ đóng băng, cho phép phần văn bản đọc các token đó. Ảnh và văn bản có thể xen kẽ trong cùng một chuỗi. Phần màu xanh dương là đóng băng, phần màu tím được huấn luyện.
<span class="nb-credit">Nguồn: Alayrac et al. (2022), <a href="https://arxiv.org/abs/2204.14198">Flamingo: a Visual Language Model for Few-Shot Learning</a>, Fig. 3.</span></figcaption>
</figure>

Độ phân giải là mặt còn lại của sự đánh đổi. Ở 336 pixel, chữ nhỏ và chi tiết nhỏ đều mất. Tỉ lệ (scale) cũng quan trọng: một ô cắt ở sai mức zoom sẽ che mất chính những đặc trưng (chữ in nhỏ trong tài liệu, xe cộ nhỏ trong ảnh chụp từ trên không) mà câu hỏi đang nhắm tới.

## Ảo giác và trả lời mà không nhìn ảnh {#hallucination-and-answering-without-looking}
- **Ảo giác (hallucination).** Thói quen sẵn có của mô hình ngôn ngữ (language prior) rất mạnh: VLM mô tả những vật "thường" xuất hiện trong khung cảnh kiểu này nhưng lại không có trong ảnh đang xét. Hãy kiểm tra bằng cách hỏi về những vật không có mặt.
- **Trả lời mà không nhìn ảnh.** Nhiều câu hỏi trong benchmark có thể trả lời chỉ từ văn bản; hãy kiểm tra bằng một ảnh trống hoặc ảnh bị xáo trộn.

## VLM trong agent và với ảnh rất lớn {#vlms-in-agents-and-very-large-images}
- [[LLM Agents and Tool Use]]: các agent đọc ảnh chụp màn hình, biểu đồ và tài liệu chính là VLM; visual token là một phần ngữ cảnh làm việc của chúng.
- [[Multiple Instance Learning]]: các trợ lý cho ảnh gigapixel (cảnh vệ tinh, bản quét kính hiển vi) mã hóa từng ô, tổng hợp chúng thành một biểu diễn cho cả ảnh, rồi mới chuyển một vài token cho LLM.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình kiểu LLaVA dùng ViT với patch 14 pixel trên ảnh 448×448 và đưa mọi patch vào một LLM 7B có context 4,096 token. Có bao nhiêu visual token, và còn bao nhiêu nếu gộp mỗi nhóm 2×2 patch thành một?</summary>

$$(448/14)^2 = 32^2 = 1024$$ visual token, tức một phần tư context; với 0.5 MiB mỗi token, chúng chiếm 512 MiB [[KV Cache]] cho mỗi chuỗi. Gộp theo nhóm 2×2 còn $$1024/4 = 256$$ token, đổi lại mất bớt chi tiết nhỏ.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Ở giai đoạn huấn luyện đầu tiên, chỉ projector được huấn luyện. Vì sao lúc đó phải đóng băng LLM?</summary>

Projector khởi đầu ngẫu nhiên, nên các visual token chưa mang nghĩa gì và loss rất lớn. Nếu LLM cũng được huấn luyện, các gradient lớn đó sẽ làm thay đổi trọng số của nó và làm hỏng khả năng ngôn ngữ trong khi nó chạy theo nhiễu. Khi LLM bị đóng băng, cách duy nhất để giảm loss là để $$W$$ tạo ra những vector mà LLM vốn đã đọc đúng; khi chúng đã có nghĩa, giai đoạn 2 mới có thể mở băng LLM một cách an toàn (xem [Hai giai đoạn huấn luyện](#two-training-stages)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">VLM có được huấn luyện để dự đoán cả các visual token, giống như dự đoán từ tiếp theo không?</summary>

Không. Loss chỉ được tính trên các token của câu trả lời. Visual token không nằm trong bộ từ vựng, nên không có "visual token tiếp theo" nào để dự đoán; chúng chỉ đóng vai trò ngữ cảnh để các token văn bản attend tới.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">VLM của bạn đạt 70% trên một benchmark hỏi đáp về ảnh. Làm sao kiểm tra rằng nó thực sự nhìn vào ảnh?</summary>

Chạy lại cùng các câu hỏi với một ảnh trống, hoặc với ảnh bị xáo trộn giữa các câu hỏi. Nếu điểm vẫn quanh 70%, thì nhiều câu hỏi trả lời được chỉ nhờ văn bản và hiểu biết sẵn có về ngôn ngữ, và benchmark nói được rất ít về khả năng nhìn (xem [Ảo giác và trả lời mà không nhìn ảnh](#hallucination-and-answering-without-looking)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Khi được yêu cầu mô tả một bức ảnh nhà bếp, VLM nhắc đến một chiếc máy nướng bánh mì không hề có trong ảnh. Nguyên nhân là gì, và bạn kiểm tra hiện tượng này thế nào?</summary>

Do thói quen sẵn có của mô hình ngôn ngữ (language prior): máy nướng bánh mì thường có trong cảnh nhà bếp, và LLM điền vào những gì thường gặp chứ không phải những gì nhìn thấy. Đây là ảo giác (hallucination); hãy thăm dò bằng cách hỏi thẳng về những vật bạn biết là không có trong ảnh và đếm xem mô hình trả lời "có" bao nhiêu lần.

</details>

## Tìm hiểu thêm {#learn-more}
- [Liu et al., Visual Instruction Tuning (LLaVA)](https://arxiv.org/abs/2304.08485): hình kiến trúc, quy trình huấn luyện hai giai đoạn, và cách dữ liệu chỉ dẫn được sinh ra bằng một mô hình chỉ đọc văn bản.
- [Radford et al., CLIP](https://arxiv.org/abs/2103.00020): image encoder đến từ đâu và vì sao đặc trưng của nó vốn đã khớp với ngôn ngữ.
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/): bài "Generalized Visual Language Models" tổng quan không gian thiết kế (prefix token, cross-attention, resampler).
- [kipply, Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/): các phép tính KV cache và FLOP dùng trong ví dụ tính tay ở trên.
