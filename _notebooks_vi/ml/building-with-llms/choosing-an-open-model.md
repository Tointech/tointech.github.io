---
title: Choosing an Open Model
subtitle: "Đọc tên, tính bộ nhớ, xem giấy phép"
updated: 2026-12-28
order: 1
tags: [llms]
aliases: [Open Weights, Model Names, GGUF]
---

> **Vì sao quan trọng?** Có hàng trăm nghìn mô hình ngôn ngữ đã huấn luyện có thể tải về miễn phí, với những cái tên như `Qwen3-30B-A3B-Instruct-2507`. Chỉ cái tên đã cho biết mô hình có vừa máy của bạn không, nó viết nhanh đến đâu và có trò chuyện được không. Bài này chỉ cách đọc tên, cách làm phép tính ngắn trước khi tải 60 GB, và chữ "mở" cho phép và không cho phép điều gì.

**Cần biết trước:** [[Language Models]] · [[Quantization]] · [[KV Cache]] · [[Mixture of Experts]]<br>**Đọc tiếp:** [[Retrieval-Augmented Generation]] · [[LLM Agents and Tool Use]] · [[Fine-Tuning and LoRA]] · [[LLM Security]]
{: .nb-path}

## Đọc tên một mô hình {#reading-a-models-name}

<figure class="nb-fig">
<svg viewBox="0 0 640 128" width="640" role="img" aria-label="Tên Qwen3-30B-A3B-Instruct-2507 với ghi chú cho từng phần: dòng mô hình và thế hệ, tổng cộng 30.5 tỉ trọng số, khoảng 3 tỉ dùng cho mỗi token, được huấn luyện để làm theo chỉ dẫn, phát hành tháng 7 năm 2025.">
<text x="78.32" y="40" text-anchor="middle" textLength="112.64" lengthAdjust="spacingAndGlyphs" style="fill:var(--f1);font-size:26px;font-weight:600;font-family:ui-monospace,Menlo,Consolas,monospace">Qwen3</text>
<text x="146.36" y="40" text-anchor="middle" style="fill:currentColor;fill-opacity:0.5;font-size:24px;font-family:ui-monospace,Menlo,Consolas,monospace">-</text>
<path d="M22,50 H134.64 M78.32,50 L60,84" style="fill:none;stroke:var(--f1);stroke-width:1.6"/>
<text class="t tc" x="60" y="101">dòng mô hình</text>
<text class="t tc" x="60" y="118">và thế hệ</text>
<text x="190.1" y="40" text-anchor="middle" textLength="64.04" lengthAdjust="spacingAndGlyphs" style="fill:var(--f2);font-size:26px;font-weight:600;font-family:ui-monospace,Menlo,Consolas,monospace">30B</text>
<text x="233.84" y="40" text-anchor="middle" style="fill:currentColor;fill-opacity:0.5;font-size:24px;font-family:ui-monospace,Menlo,Consolas,monospace">-</text>
<path d="M158.08,50 H222.12 M190.1,50 L190,84" style="fill:none;stroke:var(--f2);stroke-width:1.6"/>
<text class="t tc" x="190" y="101">tổng cộng</text>
<text class="t tc" x="190" y="118">30.5 tỉ trọng số</text>
<text x="277.58" y="40" text-anchor="middle" textLength="64.04" lengthAdjust="spacingAndGlyphs" style="fill:var(--f2);font-size:26px;font-weight:600;font-family:ui-monospace,Menlo,Consolas,monospace">A3B</text>
<text x="321.32" y="40" text-anchor="middle" style="fill:currentColor;fill-opacity:0.5;font-size:24px;font-family:ui-monospace,Menlo,Consolas,monospace">-</text>
<path d="M245.56,50 H309.6 M277.58,50 L318,84" style="fill:none;stroke:var(--f2);stroke-width:1.6"/>
<text class="t tc" x="318" y="101">khoảng 3 tỉ dùng</text>
<text class="t tc" x="318" y="118">cho mỗi token</text>
<text x="420.14" y="40" text-anchor="middle" textLength="174.2" lengthAdjust="spacingAndGlyphs" style="fill:var(--f3);font-size:26px;font-weight:600;font-family:ui-monospace,Menlo,Consolas,monospace">Instruct</text>
<text x="518.96" y="40" text-anchor="middle" style="fill:currentColor;fill-opacity:0.5;font-size:24px;font-family:ui-monospace,Menlo,Consolas,monospace">-</text>
<path d="M333.04,50 H507.24 M420.14,50 L446,84" style="fill:none;stroke:var(--f3);stroke-width:1.6"/>
<text class="t tc" x="446" y="101">được huấn luyện để</text>
<text class="t tc" x="446" y="118">làm theo chỉ dẫn</text>
<text x="574.04" y="40" text-anchor="middle" textLength="86.72" lengthAdjust="spacingAndGlyphs" style="fill:currentColor;font-size:26px;font-weight:600;font-family:ui-monospace,Menlo,Consolas,monospace">2507</text>
<path d="M530.68,50 H617.4 M574.04,50 L576,84" style="fill:none;stroke:currentColor;stroke-width:1.6"/>
<text class="t tc" x="576" y="101">phát hành</text>
<text class="t tc" x="576" y="118">tháng 7, 2025</text>
</svg>
<figcaption>Hình 1. Một tên mô hình với các phần được đánh dấu. Các nhà phát triển khác xếp theo thứ tự khác, nhưng dùng cùng những loại thông tin này.</figcaption>
</figure>

| Phần trong tên | Nó cho bạn biết điều gì |
|---|---|
| **8B, 30B** | số trọng số, tính bằng tỉ (billion). Nó quyết định bạn cần bao nhiêu bộ nhớ. |
| **A3B** | chỉ khoảng 3 tỉ trọng số được dùng cho mỗi token, vì đây là một [[Mixture of Experts]]. Nó quyết định mô hình viết nhanh đến đâu. |
| **Base** | chỉ được huấn luyện để viết tiếp văn bản (xem [[Language Models]]). Hỏi nó một câu, nó có thể đáp lại bằng nhiều câu hỏi nữa. |
| **Instruct**, **Chat**, **it** | được huấn luyện thêm để làm theo chỉ dẫn ([[Fine-Tuning and LoRA]], [[RLHF and DPO]]). Đây là bản để trò chuyện. |
| *không ghi gì* | tùy nhà phát triển: tên Llama không có đuôi là bản base, tên Qwen3 hay gpt-oss không có đuôi là bản để trò chuyện. Hãy xem trang của mô hình. |
| **Thinking**, **Reasoning** | viết ra các bước trung gian trước khi trả lời ([[Reasoning and Chain-of-Thought]]). |
| **Distill** | mô hình nhỏ hơn, học từ đầu ra của một mô hình lớn hơn ([[Knowledge Distillation]]). |
| **GGUF, AWQ, GPTQ, Q4, FP8** | bản đã nén, hoặc định dạng file của nó ([[Quantization]]). GGUF là định dạng của chương trình llama.cpp, phổ biến trên laptop. |

Không có chuẩn chính thức nào. Có hai thứ trên trang của mô hình quan trọng ngang với cái tên:

- **Model card**, phần mô tả. Nó nên ghi rõ giấy phép, độ dài văn bản mà mô hình đọc được, các ngôn ngữ, và cách nó đã được kiểm tra. Một model card trống là lý do để tìm chỗ khác.
- **Ai đã tải nó lên.** `Qwen/...` là của chính nhà phát triển. Cùng cái tên đó dưới một tài khoản khác là bản sao, có thể đã nén, có thể đã bị thay đổi.

## Có vừa máy không? {#will-it-fit}

Để viết nhanh hết mức, card đồ họa cần có các trọng số trong bộ nhớ của chính nó. (Một số chương trình có thể để một phần ở bộ nhớ thường của máy, nhưng chậm hơn.) Các trọng số chiếm

$$
\text{memory in bytes} \approx \text{number of weights} \times \frac{\text{bits per weight}}{8} .
$$

**Tính tay.** Với 30.5 tỉ trọng số, mỗi trọng số 16 bit, ta cần $$30.5 \times 2 = 61$$ GB. Các card mạnh cho máy để bàn có 24 đến 32 GB; ta lấy 24. Nhưng cũng mô hình đó có các bản đã nén ([[Quantization]]), với tên như `Q4_K_M`. Bản này dùng trung bình khoảng 4.9 bit cho mỗi trọng số: $$30.5 \times 4.9 / 8 \approx 18.7$$ GB.

<figure class="nb-fig">
<svg viewBox="0 0 640 152" width="640" role="img" aria-label="Kích thước file: 16 bit 61.1 GB, Q8 32.5 GB, Q4 18.6 GB, Q2 11.3 GB. Một đường đánh dấu card 24 GB; chỉ Q4 và Q2 nằm dưới.">
<text class="t" x="82" y="44" text-anchor="end">16 bit</text>
<rect x="92" y="30" width="464.36" height="18" style="fill:currentColor;fill-opacity:0.3"/>
<text class="tb" x="564.36" y="44">61.1 GB</text>
<text class="t" x="82" y="74" text-anchor="end">Q8_0</text>
<rect x="92" y="60" width="246.848" height="18" style="fill:currentColor;fill-opacity:0.3"/>
<text class="tb" x="346.848" y="74">32.5 GB</text>
<text class="t" x="82" y="104" text-anchor="end">Q4_K_M</text>
<rect x="92" y="90" width="141.056" height="18" class="f1"/>
<text class="tb" x="225.056" y="104" style="text-anchor:end;fill:#fff">18.6 GB</text>
<text class="t" x="82" y="134" text-anchor="end">Q2_K</text>
<rect x="92" y="120" width="85.576" height="18" class="f1"/>
<text class="tb" x="169.576" y="134" style="text-anchor:end;fill:#fff">11.3 GB</text>
<line class="c2 thick" x1="274.4" y1="22" x2="274.4" y2="146"/>
<text class="tb tc" x="274.4" y="16" style="fill:var(--f2)">card 24 GB</text>
</svg>
<figcaption>Hình 2. Kích thước file thật của Qwen3-30B-A3B ở bốn mức chính xác. Con số sau chữ Q xấp xỉ số bit mỗi trọng số. Dưới 4 bit, câu trả lời thường kém đi rõ rệt, nên Q4 là lựa chọn phổ biến.</figcaption>
</figure>

Trọng số chưa phải là tất cả. Mô hình còn giữ ghi chú về mọi thứ nó đã đọc, gọi là [[KV Cache]], và phần này lớn thêm theo từng token. Với mô hình này, nó tốn khoảng 98 kB mỗi token ở 16 bit, nên một văn bản 32,000 token cộng thêm khoảng 3.2 GB: $$18.7 + 3.2 = 21.9$$ GB. Vẫn vừa, nhưng không dư mấy.

<figure class="nb-fig">
<div class="nb-widget" data-widget="model-fit" data-config='{"model": 1, "bits": 3}'></div>
<figcaption>Thử xem: ở 16 bit, mô hình quá lớn cho card 24 GB. Cài đặt nào làm nó vừa? Sau đó cho văn bản dài ra, và so với Qwen3-32B, kích thước gần như bằng nhau nhưng lưu nhiều hơn gấp đôi cho mỗi token.</figcaption>
</figure>

## Có đủ nhanh không? {#will-it-be-fast-enough}

Ở đây chữ "A3B" mới có ý nghĩa. Để viết một token, máy phải đọc mọi trọng số *đang được dùng* từ bộ nhớ một lần. Vì vậy tốc độ bộ nhớ đặt ra giới hạn:

$$
\text{tokens per second} \lesssim \frac{\text{memory speed}}{\text{size of the active weights}} .
$$

**Tính tay.** Lấy một laptop đọc được 100 GB mỗi giây, và các mô hình ở 4.9 bit mỗi trọng số:

| Mô hình | Phải lưu | Đọc cho mỗi token | Tối đa |
|---|---|---|---|
| Qwen3-32B | 20.1 GB | 20.1 GB | 5 token mỗi giây |
| Qwen3-30B-A3B | 18.7 GB | 2.0 GB | 50 token mỗi giây |

Cả hai cần gần cùng lượng bộ nhớ. Một cái viết chậm hơn bạn đọc, cái kia nhanh hơn nhiều. Đó là ý nghĩa của [[Mixture of Experts]]: mọi expert đều phải được lưu, nhưng chỉ vài expert làm việc cho mỗi token. Tốc độ thật thấp hơn giới hạn này, và prompt dài làm bạn phải đợi trước khi có từ đầu tiên.

## Trọng số mở không phải là mã nguồn mở {#open-weights-are-not-the-same-as-open-source}

Chữ "mở" được dùng cho những thứ khá khác nhau. Điều quan trọng là bạn nhận được gì và được phép làm gì với nó.

| | Bạn nhận được | Ví dụ |
|---|---|---|
| **Đóng (closed)** | câu trả lời, qua trang web hoặc API | phần lớn các mô hình thương mại lớn nhất |
| **Trọng số mở (open weights)** | các con số đã huấn luyện, để tự chạy và điều chỉnh | Qwen3, gpt-oss, Llama |
| **Mã nguồn mở (open source)** theo nghĩa chặt | thêm cả code và đủ thông tin về dữ liệu huấn luyện để làm ra một mô hình tương tự | OLMo 2 |

Nghĩa chặt ở đây là [định nghĩa của Open Source Initiative](https://opensource.org/ai/open-source-ai-definition). Phần lớn các mô hình được báo chí gọi là mã nguồn mở thật ra là mô hình trọng số mở: bạn dùng được chúng, nhưng không thấy được chúng đã học từ đâu.

**Giấy phép (license)** cho biết bạn được làm gì. Apache 2.0, dùng cho Qwen3 và gpt-oss, cho phép gần như mọi thứ, kể cả mục đích thương mại. [Giấy phép của Llama 3.1](https://www.llama.com/llama3_1/license/) có thêm điều kiện: sản phẩm phải ghi "Built with Llama", và các công ty rất lớn cần xin phép riêng. Hãy đọc nó trước khi xây dựng trên một mô hình, đừng để tới sau.

Trọng số mở cho phép bạn giữ dữ liệu trên máy của mình, nhìn vào bên trong mô hình, và nhiều năm sau lặp lại một thí nghiệm với đúng mô hình cũ. Đổi lại, bạn phải tự vận hành và tự bảo vệ nó. Và đã phát hành là không rút lại được: trọng số đã có người tải về thì không thu hồi được nữa, điều này quan trọng với [[LLM Security#Open weights change the picture|bảo mật]].

## File có an toàn không? {#is-the-file-safe}

Một file mô hình chỉ nên chứa các con số. Các định dạng cũ dựa trên *pickle* của Python còn có thể chứa những lệnh được chạy **ngay khi mở file**. Định dạng **safetensors** được làm ra để ngăn điều này, và ngày nay là lựa chọn thông thường. Hãy cẩn thận với các mô hình đòi bạn cho phép chạy code riêng của chúng (`trust_remote_code`): đó là chương trình của một người lạ. Và mở an toàn không có nghĩa là vô hại khi dùng, vì mô hình có thể đã bị [[LLM Security#Poison in the training data|đầu độc]].

## Rồi thử trên chính việc của bạn {#then-try-it-on-your-own-task}

Vừa máy, đủ nhanh và được phép dùng: thường còn lại ba hoặc bốn mô hình. Điểm công khai giúp ít cho lựa chọn cuối cùng, vì những lý do nêu trong [[Benchmarks]]. Hãy lấy 50 đến 200 ví dụ từ việc thật của bạn và so sánh. Có ba cái bẫy thường gặp:

- **Sai định dạng chat.** Mỗi dòng mô hình đánh dấu "người dùng" và "trợ lý" theo cách riêng. Đánh dấu sai thì mô hình tốt trông cũng dở. Hãy dùng mẫu chat (chat template) đi kèm mô hình.
- **Thử một bản, dùng bản khác.** Nếu bạn sẽ chạy bản Q4, hãy thử bản Q4.
- **Chỉ thử một ngôn ngữ.** Nếu người dùng của bạn viết tiếng Việt, hãy thử bằng tiếng Việt. Ở nhiều mô hình, cùng một nội dung tiếng Việt còn cần [[Tokenization|nhiều token hơn]], nên tốn tốc độ và độ dài ngữ cảnh.

Hãy bắt đầu từ mô hình nhỏ nhất có khả năng làm được. Nếu nó thất bại, bạn đã biết việc của mình khó ở đâu, và các mô hình lớn hơn vẫn còn đó.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn có một card đồ họa 24 GB. Bạn trò chuyện được với mô hình nào: một mô hình 8B Instruct ở 16 bit, một mô hình 30B Instruct ở 16 bit, hay một mô hình 30B Base ở 4.9 bit?</summary>

Chỉ mô hình đầu tiên. Mô hình 8B chiếm $$8 \times 2 = 16$$ GB, vừa máy và còn chỗ cho KV cache. Mô hình 30B ở 16 bit cần khoảng 60 GB. Mô hình thứ ba vừa máy, khoảng 18 GB, nhưng bản Base chỉ viết tiếp văn bản và không được huấn luyện để trả lời.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Hai mô hình có tổng cộng 30 tỉ trọng số. Một cái tên là 30B, cái kia là 30B-A3B. Cái nào cần ít bộ nhớ hơn, và cái nào viết nhanh hơn?</summary>

Trọng số cần cùng lượng bộ nhớ, vì mọi expert đều phải được lưu. Bản A3B viết nhanh hơn tới khoảng mười lần, vì mỗi token chỉ đọc khoảng 3 tỉ trọng số (xem [Có đủ nhanh không?](#will-it-be-fast-enough)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một bài báo gọi một mô hình là "mã nguồn mở". Trọng số tải về được, và không có thông tin gì về dữ liệu huấn luyện. Gọi chính xác hơn là gì, và bạn không làm được điều gì?</summary>

Đó là mô hình *trọng số mở (open-weight)*. Bạn chạy và điều chỉnh được nó trong phạm vi giấy phép, nhưng không kiểm tra được nó đã học từ đâu, và không làm lại được nó (xem [Trọng số mở không phải là mã nguồn mở](#open-weights-are-not-the-same-as-open-source)).

</details>

## Tìm hiểu thêm {#learn-more}

- Hugging Face về [model card](https://huggingface.co/docs/hub/model-cards) và [file GGUF](https://huggingface.co/docs/hub/gguf): trang mô hình và tên file chứa những gì.
- [Trang của Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507): một trang tốt để tập đọc.
- Hugging Face về [rủi ro của file pickle](https://huggingface.co/docs/hub/security-pickle), và [safetensors](https://huggingface.co/docs/safetensors).
- [The Open Source AI Definition](https://opensource.org/ai/open-source-ai-definition): hai trang, và rõ ràng hơn phần lớn các cuộc tranh luận về nó.
