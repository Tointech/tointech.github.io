---
title: Choosing an Open Model
subtitle: "Đọc tên, tính bộ nhớ, xem giấy phép"
updated: 2027-01-02
order: 1
tags: [llms]
aliases: [Open Weights, Model Names, GGUF]
---

> **Vì sao quan trọng?** Có hàng trăm nghìn mô hình ngôn ngữ đã huấn luyện có thể tải về miễn phí. Thứ bạn tải về là **trọng số** (weights) của mô hình, tức những con số nó đã học được khi huấn luyện. Các mô hình có những cái tên như `Qwen3-30B-A3B-Instruct-2507`, cái tên ta dùng làm ví dụ. Chỉ cái tên đã giúp bạn đoán được mô hình có vừa máy của bạn không, nó viết nhanh đến đâu và có trò chuyện được không. Bài này chỉ cách đọc tên, cách làm phép tính ngắn trước khi tải 60 GB, và chữ "mở" cho phép và không cho phép điều gì.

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
| **A3B** | chỉ khoảng 3 tỉ trọng số được dùng cho mỗi token, vì đây là một [[Mixture of Experts]]: các layer được chia thành nhiều phần, gọi là expert, và mỗi token chỉ đi qua vài phần trong đó. Con số này quyết định mô hình viết nhanh đến đâu. |
| **Base** | chỉ được huấn luyện để viết tiếp văn bản (xem [[Language Models]]). Hỏi nó một câu, nó có thể đáp lại bằng nhiều câu hỏi nữa. |
| **Instruct**, **Chat**, **it** | được huấn luyện thêm để làm theo chỉ dẫn ([[Fine-Tuning and LoRA]], [[RLHF and DPO]]). Đây là bản để trò chuyện. |
| *không ghi gì* | tùy nhà phát triển: tên Llama không có đuôi là bản base, tên Qwen3 hay gpt-oss không có đuôi là bản để trò chuyện. Hãy xem trang của mô hình. |
| **Thinking**, **Reasoning** | viết ra các bước trung gian trước khi trả lời ([[Reasoning and Chain-of-Thought]]). |
| **Distill** | mô hình nhỏ hơn, học từ đầu ra của một mô hình lớn hơn ([[Knowledge Distillation]]). |
| **GGUF, AWQ, GPTQ, Q4, FP8** | bản đã nén, lưu mỗi trọng số bằng ít bit hơn ([[Quantization]]). AWQ và GPTQ là hai phương pháp nén, Q4 nghĩa là khoảng 4 bit mỗi trọng số, còn FP8 nghĩa là số thực dấu phẩy động 8 bit. GGUF là một định dạng file, không phải phương pháp: nó là định dạng của chương trình llama.cpp, phổ biến trên laptop. |

Không có chuẩn chính thức nào. Có hai thứ trên trang của mô hình quan trọng ngang với cái tên:

- **Model card**, phần mô tả. Nó nên ghi rõ giấy phép, độ dài văn bản mà mô hình đọc được, các ngôn ngữ, và cách nó đã được kiểm tra. Một model card trống là lý do để tìm chỗ khác.
- **Ai đã tải nó lên.** `Qwen/...` là của chính nhà phát triển. Cùng cái tên đó dưới một tài khoản khác là bản sao, có thể đã nén, có thể đã bị thay đổi.

## Có vừa máy không? {#will-it-fit}

Để viết nhanh hết mức, card đồ họa cần có các trọng số trong bộ nhớ của chính nó. (Một số chương trình có thể để một phần ở bộ nhớ thường của máy, nhưng chậm hơn.) Mỗi trọng số được lưu bằng một số bit nhất định, và 8 bit là một byte, nên các trọng số chiếm

$$
\text{memory in bytes} \approx \text{number of weights} \times \frac{\text{bits per weight}}{8} .
$$

**Tính tay.** Mô hình ví dụ, Qwen3-30B-A3B, có 30.5 tỉ trọng số, được làm tròn thành 30 trong tên. Ở 16 bit, tức 2 byte mỗi trọng số, chúng chiếm $$30.5 \times 2 = 61$$ GB (1 GB là một tỉ byte). Các card mạnh cho máy để bàn có 24 đến 32 GB; ta lấy 24, nên không vừa. Nhưng cũng mô hình đó có các bản đã nén ([[Quantization]]), với tên như `Q4_K_M`. Bản này dùng trung bình khoảng 4.9 bit cho mỗi trọng số, hơn 4 vì một số trọng số được giữ ở độ chính xác cao hơn: $$30.5 \times 4.9 / 8 \approx 18.7$$ GB, nên vừa.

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
<figcaption>Hình 2. Kích thước file thật của Qwen3-30B-A3B ở bốn mức chính xác. Con số sau chữ Q xấp xỉ số bit mỗi trọng số. Dưới 4 bit, câu trả lời thường kém đi rõ rệt, nên Q4 là lựa chọn phổ biến. File Q4 nặng 18.6 GB; con số 18.7 GB trong bài là do 4.9 bit đã được làm tròn.</figcaption>
</figure>

Trọng số chưa phải là tất cả. Với mỗi token đã đọc hoặc đã viết, mô hình còn lưu các vector key và value mà những layer attention sẽ cần lại. Đó là [[KV Cache]], và nó lớn thêm theo từng token. Trong mô hình này, mỗi token có 2 vector (một key và một value) ở mỗi layer trong 48 layer, cho mỗi head trong 4 head key–value, và mỗi vector có 128 số, mỗi số 2 byte. Tổng cộng là $$2 \cdot 48 \cdot 4 \cdot 128 \cdot 2 = 98{,}304$$ byte, khoảng 98 kB mỗi token. Một văn bản 32,768 token, thường gọi là 32K, cộng thêm khoảng 3.2 GB: $$18.7 + 3.2 = 21.9$$ GB. Vẫn vừa trong 24 GB, còn dư khoảng 2 GB.

<figure class="nb-fig">
<div class="nb-widget" data-widget="model-fit" data-config='{"model": 1, "bits": 3}'></div>
<figcaption>Thử xem: ở 16 bit, mô hình quá lớn cho card 24 GB. Cài đặt nào làm nó vừa? Sau đó cho văn bản dài ra, và so với Qwen3-32B, kích thước gần như bằng nhau nhưng lưu nhiều hơn gấp đôi cho mỗi token.</figcaption>
</figure>

## Có đủ nhanh không? {#will-it-be-fast-enough}

Ở đây chữ "A3B" mới có ý nghĩa. Để viết một token, máy phải đọc từ bộ nhớ mọi trọng số tham gia vào phép tính, tức các trọng số *đang được dùng*. Nó không thể viết một token nhanh hơn thời gian đọc chúng, nên tốc độ bộ nhớ đặt ra giới hạn (dấu $$\lesssim$$ nghĩa là "nhiều nhất khoảng"):

$$
\text{tokens per second} \lesssim \frac{\text{memory speed}}{\text{size of the active weights}} .
$$

**Tính tay.** Lấy một laptop có bộ nhớ đọc được 100 GB mỗi giây, và hai mô hình ở 4.9 bit mỗi trọng số. Qwen3-32B là một mô hình thông thường: nó dùng toàn bộ 32.8 tỉ trọng số cho mỗi token, và chúng chiếm $$32.8 \times 4.9 / 8 = 20.1$$ GB. Qwen3-30B-A3B dùng 3.3 tỉ trọng số cho mỗi token (trong tên làm tròn thành 3), chiếm $$3.3 \times 4.9 / 8 = 2.0$$ GB. Cột cuối là 100 chia cho cột trước nó.

| Mô hình | Phải lưu | Đọc cho mỗi token | Tối đa |
|---|---|---|---|
| Qwen3-32B | 20.1 GB | 20.1 GB | 5 token mỗi giây |
| Qwen3-30B-A3B | 18.7 GB | 2.0 GB | 50 token mỗi giây |

Cả hai cần gần cùng lượng bộ nhớ. Nhưng Qwen3-32B viết nhiều nhất 5 token mỗi giây, chậm hơn tốc độ đọc của nhiều người, còn Qwen3-30B-A3B tới 50. Đó là lợi thế của [[Mixture of Experts]]: mọi expert đều phải được lưu, nhưng chỉ vài expert làm việc cho mỗi token. Tốc độ thật thấp hơn giới hạn này, vì bản thân phép tính cũng tốn thời gian. Với prompt dài, bạn còn phải đợi trước khi có từ đầu tiên, vì mô hình phải đọc hết prompt trước.

## Trọng số mở không phải là mã nguồn mở {#open-weights-are-not-the-same-as-open-source}

Chữ "mở" được dùng cho những thứ khá khác nhau. Điều quan trọng là bạn nhận được gì và được phép làm gì với nó.

| | Bạn nhận được | Ví dụ |
|---|---|---|
| **Đóng (closed)** | câu trả lời, qua trang web hoặc API (cách để chương trình của bạn gửi yêu cầu tới máy của nhà phát triển) | phần lớn các mô hình thương mại lớn nhất |
| **Trọng số mở (open weights)** | các con số đã huấn luyện, để tự chạy và điều chỉnh | Qwen3, gpt-oss, Llama |
| **Mã nguồn mở (open source)** theo nghĩa chặt | thêm cả code và đủ thông tin về dữ liệu huấn luyện để làm ra một mô hình tương tự | OLMo 2 |

Nghĩa chặt ở đây là [định nghĩa của Open Source Initiative](https://opensource.org/ai/open-source-ai-definition). Phần lớn các mô hình được báo chí gọi là mã nguồn mở thật ra là mô hình trọng số mở: bạn dùng được chúng, nhưng không thấy được chúng đã học từ đâu.

**Giấy phép (license)** cho biết bạn được làm gì. Apache 2.0, một giấy phép chuẩn cũng được dùng cho nhiều phần mềm mã nguồn mở và được chọn cho Qwen3 và gpt-oss, cho phép gần như mọi thứ, kể cả mục đích thương mại. [Giấy phép của Llama 3.1](https://www.llama.com/llama3_1/license/) có thêm điều kiện: sản phẩm phải ghi "Built with Llama", và các công ty rất lớn cần xin phép riêng. Hãy đọc nó trước khi xây dựng trên một mô hình, đừng để tới sau.

Trọng số mở cho phép bạn giữ dữ liệu trên máy của mình, nhìn vào bên trong mô hình, và nhiều năm sau lặp lại một thí nghiệm với đúng mô hình cũ. Đổi lại, bạn phải tự vận hành và tự bảo vệ nó. Và đã phát hành là không rút lại được: trọng số đã có người tải về thì không thu hồi được nữa, điều này quan trọng với [[LLM Security#Open weights change the picture|bảo mật]].

## File có an toàn không? {#is-the-file-safe}

Một file mô hình chỉ nên chứa các con số. Các định dạng cũ dựa trên *pickle*, cách Python lưu một đối tượng bất kỳ vào file, và còn có thể chứa những lệnh được chạy **ngay khi mở file**. Định dạng **safetensors** chỉ chứa các con số và mô tả shape của chúng, nên không có gì để chạy, và ngày nay là lựa chọn thông thường. Hãy cẩn thận với các mô hình đòi bạn cho phép chạy code riêng của chúng (`trust_remote_code`): đó là chương trình của một người lạ. Và mở an toàn không có nghĩa là vô hại khi dùng, vì mô hình có thể đã bị [[LLM Security#Poison in the training data|đầu độc]]: được cố ý huấn luyện để cư xử xấu trong một số tình huống.

## Rồi thử trên chính việc của bạn {#then-try-it-on-your-own-task}

Thường còn lại ba hoặc bốn mô hình vừa máy, đủ nhanh và được phép dùng. Điểm kiểm tra công khai giúp ít cho lựa chọn cuối cùng, vì chúng được đo trên những việc có thể khác việc của bạn, và một số câu hỏi kiểm tra có thể đã nằm trong dữ liệu huấn luyện ([[Benchmarks]]). Hãy lấy 50 đến 200 ví dụ từ việc thật của bạn và so sánh. Có ba cái bẫy thường gặp:

- **Sai định dạng chat.** Mỗi dòng mô hình đánh dấu "người dùng" và "trợ lý" theo cách riêng. Đánh dấu sai thì mô hình tốt trông cũng dở. Hãy dùng mẫu chat (chat template) đi kèm mô hình.
- **Thử một bản, dùng bản khác.** Nếu bạn sẽ chạy bản Q4, hãy thử bản Q4.
- **Chỉ thử một ngôn ngữ.** Nếu người dùng của bạn viết tiếng Việt, hãy thử bằng tiếng Việt. Ở nhiều mô hình, cùng một nội dung tiếng Việt còn cần [[Tokenization|nhiều token hơn]], nên viết chậm hơn và mau đầy ngữ cảnh, tức lượng văn bản mô hình nhận được một lúc, hơn.

Hãy bắt đầu từ mô hình nhỏ nhất có khả năng làm được. Nếu nó thất bại, bạn đã biết việc của mình khó ở đâu, và các mô hình lớn hơn vẫn còn đó.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn có một card đồ họa 24 GB. Bạn trò chuyện được với mô hình nào: một mô hình 8B Instruct ở 16 bit, một mô hình 30B Instruct ở 16 bit, hay một mô hình 30B Base ở 4.9 bit?</summary>

Chỉ mô hình đầu tiên. Mô hình 8B chiếm $$8 \times 2 = 16$$ GB, vừa máy và còn chỗ cho KV cache. Mô hình 30B ở 16 bit cần khoảng 60 GB. Mô hình thứ ba vừa máy, với $$30 \times 4.9 / 8 \approx 18$$ GB, nhưng bản Base chỉ viết tiếp văn bản và không được huấn luyện để trả lời.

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
