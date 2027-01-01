---
title: Knowledge Distillation
subtitle: "Chưng cất tri thức"
updated: 2027-01-01
order: 10
tags: [llms, training]
aliases: [Distillation, Teacher-Student]
---

> **Vì sao quan trọng?** Mô hình tốt nhất hiếm khi là mô hình bạn đủ tiền để đưa vào phục vụ thực tế. Knowledge distillation (chưng cất tri thức, gọi tắt là distillation) huấn luyện một mô hình nhỏ, gọi là **student** (trò), bắt chước một mô hình lớn, gọi là **teacher** (thầy). Student học được nhiều hơn hẳn từ toàn bộ phân phối mà teacher dự đoán, hoặc từ văn bản do teacher viết, so với khi chỉ học từ các nhãn gốc. Phần lớn các LLM mở cỡ nhỏ hiện nay đều được distill một phần, từ việc khớp logit trong pretraining đến fine-tuning trên đầu ra của một mô hình mạnh hơn.

**Cần biết trước:** [[Cross-Entropy and KL Divergence]] · [[Softmax]] · [[Language Models]] · [[Fine-Tuning and LoRA]] · [[RLHF and DPO]] · [[Reasoning and Chain-of-Thought]]<br>**Đọc tiếp:** [[Evaluating LLMs]] · [[Quantization]] · [[Inference Serving]]
{: .nb-path}

## Nhãn làm mất đi những gì {#what-a-label-throws-away}

Một bộ phân loại ảnh nhìn ảnh một con mèo và trả về xác suất trên bốn lớp: mèo 0.908, chó 0.075, cáo 0.017, ô tô 0.001. Nhãn huấn luyện chỉ nói "mèo". Đầu ra của teacher nói nhiều hơn thế: con mèo này trông hơi giống chó, giống cáo một chút, và chẳng giống ô tô chút nào. Một ảnh mèo khác có thể dồn cho cáo nhiều xác suất hơn chó. Hinton, Vinyals và Dean (2015) gọi thông tin này là **tri thức ẩn** (dark knowledge): xác suất tương đối của các lớp sai mô tả cách teacher khái quát hóa, và một student được huấn luyện để tái tạo chúng sẽ học được cấu trúc tương đồng đó mà không phải tự khám phá nó từ dữ liệu.

Có ba lý do khiến student học từ nhãn mềm (soft target) được nhiều hơn từ nhãn thường:

- **Mỗi ví dụ mang nhiều thông tin hơn.** Một nhãn one-hot chỉ cho biết lớp nào đúng. Một phân phối trên $$K$$ lớp cho biết mỗi lớp hợp lý đến mức nào, nên mỗi ví dụ ràng buộc cả $$K$$ đầu ra của student thay vì chỉ một.
- **Mục tiêu ít nhiễu hơn.** Một nhãn chỉ là một mẫu rút từ phân phối có điều kiện thật; dự đoán của teacher là một ước lượng của chính phân phối đó. Huấn luyện trên dự đoán của teacher giống như huấn luyện trên các nhãn đã được lấy trung bình, nên gradient ít dao động hơn giữa các ví dụ.
- **Teacher đã làm xong phần khó.** Nó đã tìm ra một hàm khớp với dữ liệu; student chỉ cần xấp xỉ một hàm trơn trên những đầu vào được cho xem, việc này cần ít năng lực (capacity) hơn so với học từ đầu.

## Nhãn mềm và temperature {#soft-targets-and-temperature}

Phân phối của teacher thường quá nhọn để hữu ích. Ở temperature 1, ví dụ con mèo cho chó 0.075 và ô tô 0.001: thông tin về việc ô tô khác cáo thế nào nằm trong những xác suất nhỏ đến mức gần như không ảnh hưởng đến loss cross-entropy. Vì vậy Hinton và cộng sự làm mềm cả teacher lẫn student bằng cùng một temperature $$T$$, giống như trong [[Temperature|lấy mẫu]]:

$$
p_i^{(T)} = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}}, \qquad q_i^{(T)} = \frac{e^{v_i/T}}{\sum_j e^{v_j/T}} ,
$$

trong đó $$z$$ là logit của teacher và $$v$$ là logit của student. Với logit của teacher $$z = (5, 2.5, 1, -2)$$ trên (mèo, chó, cáo, ô tô):

| $$T$$ | mèo | chó | cáo | ô tô | entropy (bit) |
|---|---|---|---|---|---|
| 1 | 0.908 | 0.075 | 0.017 | 0.001 | 0.51 |
| 2 | 0.689 | 0.197 | 0.093 | 0.021 | 1.27 |
| 4 | 0.481 | 0.258 | 0.177 | 0.084 | 1.75 |

Ở $$T = 4$$, thứ tự mèo > chó > cáo > ô tô vẫn được giữ, nhưng giờ mỗi lớp đều có đủ xác suất để tác động lên loss.

<figure class="nb-fig">
<div class="nb-widget" data-widget="softmax" data-config='{"labels":["cat","dog","fox","car"],"logits":[5,2.5,1,-2],"temperature":1}'></div>
<figcaption>Thử xem: logit của teacher lấy từ bảng trên. Ở T = 1, gần như toàn bộ xác suất dồn vào mèo và các lớp sai gần như không thấy được. Tăng temperature lên 4, tri thức ẩn hiện ra: chó, cáo và ô tô vẫn giữ thứ tự, với xác suất đủ lớn để student học được.</figcaption>
</figure>

Student được huấn luyện trên tổng có trọng số của hai loss: cross-entropy thông thường với nhãn thật $$y$$ ở temperature 1, và độ phân kỳ so với teacher đã được làm mềm,

$$
\mathcal{L} = \alpha \, \big(-\log q_y^{(1)}\big) + (1 - \alpha)\, T^2\, \mathrm{KL}\big(p^{(T)} \,\Vert\, q^{(T)}\big) .
$$

Khi kiểm tra, student chạy ở $$T = 1$$. Hệ số $$T^2$$ trông có vẻ tùy tiện; thực ra nó đến từ gradient.

### Hệ số T² từ đâu ra {#where-the-t-comes-from}

Làm mềm có một tác dụng phụ: temperature càng cao, gradient mà loss mềm gửi về student càng yếu. Trong phần kiểm tra bằng số bên dưới, đi từ $$T = 1$$ lên $$T = 4$$ làm nó nhỏ đi khoảng 14 lần. Nếu không hiệu chỉnh, tăng $$T$$ cũng sẽ làm teacher có ít ảnh hưởng hơn trong tổng có trọng số.

Gradient nhỏ đi vì hai lý do, mỗi lý do góp khoảng một hệ số $$1/T$$:

1. Các logit bị chia cho $$T$$, nên một thay đổi ở logit chỉ còn $$1/T$$ tác dụng thông thường.
2. Các xác suất đã làm mềm của teacher và student tiến lại gần nhau, nên phần khác biệt cần sửa còn ít hơn.

Với $$K$$ lớp và $$T$$ lớn hơn nhiều so với các logit, gradient theo logit $$v_i$$ của student trở thành

$$
\frac{\partial \mathcal{L}_{\text{soft}}}{\partial v_i} \approx \frac{1}{T} \cdot \frac{v_i - z_i}{K T} = \frac{1}{K T^2}\,\big(v_i - z_i\big) .
$$

<details class="nb-more" markdown="1">
<summary markdown="span">Phép tính đầy đủ</summary>

Viết $$\mathcal{L}_{\text{soft}} = \mathrm{KL}(p^{(T)} \,\Vert\, q^{(T)}) = \sum_i p_i \log p_i - \sum_i p_i \log q_i$$ (bỏ chỉ số trên cho gọn). Tổng thứ nhất không phụ thuộc vào student, nên gradient chính là gradient của cross-entropy. Gradient của softmax–cross-entropy theo đầu vào của nó là "dự đoán trừ mục tiêu" ([[Softmax#Why the gradient is predicted minus true|chứng minh trong bài Softmax]]), mà đầu vào ở đây là $$v_i / T$$, nên quy tắc chuỗi thêm vào một hệ số $$1/T$$:

$$
\frac{\partial \mathcal{L}_{\text{soft}}}{\partial v_i} = \frac{1}{T}\,\big(q_i - p_i\big) .
$$

Giờ hãy xét temperature cao, $$T$$ lớn hơn nhiều so với các logit. Dùng $$e^{x} \approx 1 + x$$ với $$x$$ nhỏ, và giả sử logit của mỗi mô hình có trung bình bằng 0 trên $$K$$ lớp (cộng một hằng số vào mọi logit không làm thay đổi xác suất nào, nên giả thiết này không mất gì):

$$
q_i = \frac{e^{v_i/T}}{\sum_j e^{v_j/T}} \approx \frac{1 + v_i/T}{K + \sum_j v_j / T} = \frac{1 + v_i/T}{K} .
$$

Điều tương tự đúng với $$p_i$$ và $$z_i$$. Thay vào ta được công thức ở trên.

</details>

Có hai kết luận. Thứ nhất, ở temperature cao, distillation trở thành **khớp logit** (logit matching): đây là gradient của $$\frac{1}{2 K T^2} \sum_i (v_i - z_i)^2$$, tức sai số bình phương giữa logit của student và của teacher. Thứ hai, gradient co lại theo $$1/T^2$$. Nhân loss mềm với $$T^2$$ sẽ bù lại điều đó, nhờ vậy tỷ lệ cân bằng giữa hai thành phần do $$\alpha$$ quy định không đổi khi bạn thay đổi $$T$$.

**Kiểm tra bằng số.** Dùng logit của teacher ở trên và lấy logit của student $$v = (4, 4, 1, 0)$$, tức đang sai khi cho mèo và chó ngang nhau. Gradient của loss mềm là:

| | mèo | chó | cáo | ô tô | chuẩn |
|---|---|---|---|---|---|
| $$T = 1$$ | −0.425 | 0.409 | 0.007 | 0.008 | 0.59 |
| $$T = 4$$ | −0.032 | 0.024 | −0.003 | 0.012 | 0.042 |
| $$T = 4$$, nhân với $$T^2 = 16$$ | −0.52 | 0.38 | −0.04 | 0.18 | 0.67 |

Ở $$T = 4$$, gradient nhỏ hơn khoảng 14 lần, gần với $$T^2 = 16$$. Nhân với 16 đưa nó về lại gần bằng cỡ ở $$T = 1$$.

Hướng của gradient cũng thay đổi. Ở $$T = 1$$, gradient trên cáo và ô tô chỉ bằng khoảng 2% gradient trên mèo, nên student hầu như không học được gì về chúng. Ở $$T = 4$$, thành phần ô tô bằng một phần ba thành phần mèo và đẩy logit ô tô của student xuống gần logit của teacher. Đó chính là tri thức ẩn đang được truyền sang.

Trong thực tế, $$T$$ thường nằm trong khoảng từ 1 đến khoảng 5, và khi teacher mạnh thì thành phần mềm thường được gán trọng số lớn nhất. Với mô hình ngôn ngữ, người ta hay dùng $$T = 1$$ và bỏ hẳn thành phần nhãn cứng: phân phối token tiếp theo của teacher vốn đã trải trên nhiều token hợp lý.

Hình 1 chạy toàn bộ công thức này trên một bài toán thật cỡ nhỏ: một mạng teacher nhận dạng chữ số viết tay, được distill sang một student có số tham số ít hơn 16 lần.

<figure class="nb-fig">
<img src="/assets/img/notebook/distillation-digits.png" alt="Ba panel trên bộ chữ số viết tay của scikit-learn. a: bản đồ nhiệt 10 x 10 về đầu ra đã làm mềm trung bình của teacher ở temperature 4 cho từng chữ số thật (hàng) trên mười lớp (cột), các ô ngoài đường chéo tô các sắc xanh dương, giá trị trên đường chéo in màu xám từ 0.45 đến 0.73; các ô ngoài đường chéo đậm nhất là 8 sang 9, 1 sang 8 và 3 sang 9. b: độ chính xác kiểm tra của student theo số ảnh huấn luyện từ 20 đến 1203 trên trục log; khi học từ nhãn mềm của teacher ở T = 4 (xanh đậm), student vượt xa student học từ nhãn one-hot (đỏ) khi n nhỏ, 0.86 so với 0.67 ở 20 ảnh và 0.94 so với 0.77 ở 50 ảnh, còn nhãn mềm ở T = 1 (xanh nhạt) nằm ở giữa; mọi đường gặp nhau gần đường nét đứt của teacher ở 0.97 khi dùng toàn bộ tập huấn luyện. c: độ chính xác kiểm tra của student ở 50 ảnh theo temperature từ 1 đến 32 trên trục log, tăng từ 0.82 ở T = 1 lên khoảng 0.94 ở T = 8 rồi đi ngang, cao hơn hẳn đường one-hot ở 0.77 và thấp hơn đường nét đứt của teacher." loading="lazy">
<figcaption>Hình 1. Distillation trên chữ số viết tay: teacher có 19,210 tham số, student có 1,210. (a) Teacher nói gì về từng chữ số ở T = 4: các lỗi của nó có quy luật, vì số 8 trông giống số 9 nhất. (b) Chỉ với 50 ảnh, student đạt 93.5% khi học từ nhãn mềm của teacher nhưng chỉ 77.2% khi học từ nhãn thường; khi dùng toàn bộ ảnh thì hai cách gặp nhau. (c) Với 50 ảnh, temperature cao hơn có ích đến khoảng T = 8, sau đó không còn khác biệt. <a href="#figure-1-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: scikit-learn digits (UCI Optical Recognition of Handwritten Digits, Alpaydin and Kaynak 1998, CC BY 4.0). Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

### Distillation cho BERT {#distilling-bert}

DistilBERT (Sanh và cộng sự, 2019) là ví dụ nhỏ kinh điển. Nó giảm số lớp của BERT đi một nửa, khởi tạo student từ các lớp xen kẽ (cứ cách một lớp lấy một) của teacher, và huấn luyện bằng loss nhãn mềm cộng với loss masked language modelling thông thường và một thành phần căn chỉnh các trạng thái ẩn. Bài báo cho biết mô hình nhỏ hơn 40%, nhanh hơn 60% mà vẫn giữ được 97% hiệu năng hiểu ngôn ngữ của BERT. Công thức này (một bản sao nhỏ hơn của teacher, khởi tạo từ trọng số của nó, học nhãn mềm trên dữ liệu pretraining) áp dụng được cho các LLM hiện đại: chẳng hạn các mô hình nhỏ của Gemma 2 được pretrain để khớp phân phối token tiếp theo của một teacher lớn hơn, thay vì khớp token tiếp theo dạng one-hot.

## Distillation trên chuỗi {#distilling-sequences}

Với một [[Language Models|mô hình ngôn ngữ]], đầu ra là một chuỗi $$y = (y_1, \dots, y_n)$$, và teacher định nghĩa một phân phối $$P(y \mid x) = \prod_t p(y_t \mid y_{<t}, x)$$ trên số lượng chuỗi tăng theo hàm mũ. Student $$Q$$ cũng phân tích thành tích theo cách tương tự. Vậy ta nên cực tiểu độ phân kỳ nào giữa $$P$$ và $$Q$$, và trên những chuỗi nào?

### KL trên chuỗi là tổng các KL trên token {#a-sequence-kl-is-a-sum-of-token-kls}

Bắt đầu với KL thuận (forward KL) giữa các chuỗi trọn vẹn. Nó so sánh xác suất của mọi chuỗi có thể có, nhiều đến mức không liệt kê nổi. Nhưng nó tách được thành các KL giữa những phân phối token tiếp theo, vốn dễ tính.

Một ví dụ rất nhỏ cho thấy cách tách. Mỗi token là A hoặc B, và một chuỗi có hai token:

| Xác suất của A | teacher $$p$$ | student $$q$$ | KL trên token |
|---|---|---|---|
| token thứ nhất | 0.8 | 0.6 | 0.092 |
| token thứ hai, sau A | 0.9 | 0.6 | 0.226 |
| token thứ hai, sau B | 0.5 | 0.5 | 0 |

Tính trực tiếp trên bốn chuỗi AA, AB, BA và BB, KL bằng 0.273. Các KL trên token cho cùng con số đó: $$0.092 + 0.8 \cdot 0.226 + 0.2 \cdot 0 = 0.273$$. Hai trọng số 0.8 và 0.2 là tần suất *teacher* bắt đầu bằng A hoặc bằng B.

Với trường hợp tổng quát, khai triển log của mỗi tích thành một tổng:

$$
\mathrm{KL}(P \,\Vert\, Q) = \mathbb{E}_{y \sim P}\left[ \log \frac{P(y \mid x)}{Q(y \mid x)} \right]
$$

$$
= \mathbb{E}_{y \sim P}\left[ \sum_t \log \frac{p(y_t \mid y_{<t}, x)}{q(y_t \mid y_{<t}, x)} \right]
$$

$$
= \sum_t \mathbb{E}_{y_{<t} \sim P}\, \mathbb{E}_{y_t \sim p(\cdot \mid y_{<t})}\left[ \log \frac{p(y_t \mid y_{<t}, x)}{q(y_t \mid y_{<t}, x)} \right]
$$

$$
= \sum_t \mathbb{E}_{y_{<t} \sim P}\Big[ \mathrm{KL}\big(p(\cdot \mid y_{<t}, x) \,\Vert\, q(\cdot \mid y_{<t}, x)\big) \Big] .
$$

Dòng thứ ba tách kỳ vọng trên cả chuỗi thành một kỳ vọng trên tiền tố và một kỳ vọng trên token tiếp theo khi đã biết tiền tố (quy tắc kỳ vọng lặp, tower rule). Kết quả: KL ở mức chuỗi bằng KL ở mức token cộng dồn qua các vị trí, **với tiền tố được rút từ teacher**. Cùng phép biến đổi đó, khi đổi chỗ $$P$$ và $$Q$$, cho ra KL ngược (reverse KL) dưới dạng tổng các KL ngược ở mức token, **với tiền tố được rút từ student**.

Như vậy mọi phương pháp distillation cho LLM đều phải trả lời hai câu hỏi: tiền tố lấy từ đâu (dữ liệu cố định, teacher, hay student), và áp dụng độ phân kỳ nào cho từng token. Hình 2 cho thấy ba câu trả lời chính.

<figure class="nb-fig">
<svg viewBox="0 0 600 284" width="600" role="img" aria-label="Ba cách distill một mô hình ngôn ngữ: logit distillation trên văn bản cố định, sequence-level distillation trên đầu ra của teacher, và on-policy distillation trên đầu ra của student">
<text class="tb" x="10" y="24">1. Logit distillation: tiền tố từ dữ liệu, KL thuận từng token</text>
<rect class="fm" x="10" y="34" width="184" height="40" rx="5"/>
<text class="t tc" x="102" y="59">văn bản từ tập dữ liệu</text>
<rect class="fm" x="206" y="34" width="184" height="40" rx="5"/>
<text class="t tc" x="298" y="51">teacher: phân phối</text>
<text class="ts tc" x="298" y="67">token tiếp theo p ở mỗi vị trí</text>
<rect class="fm" x="402" y="34" width="184" height="40" rx="5"/>
<text class="t tc" x="494" y="51">student: khớp theo p</text>
<text class="ts tc" x="494" y="67">cực tiểu KL(p ‖ q)</text>
<line class="ax" x1="196" y1="54" x2="200" y2="54"/>
<polygon class="f1" points="205,54 198,50 198,58"/>
<line class="ax" x1="392" y1="54" x2="396" y2="54"/>
<polygon class="f1" points="401,54 394,50 394,58"/>
<text class="tb" x="10" y="108">2. Mức chuỗi: học trên văn bản teacher viết</text>
<rect class="fm" x="10" y="118" width="184" height="40" rx="5"/>
<text class="t tc" x="102" y="143">prompt x</text>
<rect class="fm" x="206" y="118" width="184" height="40" rx="5"/>
<text class="t tc" x="298" y="135">teacher viết ŷ</text>
<text class="ts tc" x="298" y="151">(lấy mẫu hoặc beam search)</text>
<rect class="fm" x="402" y="118" width="184" height="40" rx="5"/>
<text class="t tc" x="494" y="135">student: SFT trên ŷ</text>
<text class="ts tc" x="494" y="151">cross-entropy −log q(ŷ)</text>
<line class="ax" x1="196" y1="138" x2="200" y2="138"/>
<polygon class="f1" points="205,138 198,134 198,142"/>
<line class="ax" x1="392" y1="138" x2="396" y2="138"/>
<polygon class="f1" points="401,138 394,134 394,142"/>
<text class="tb" x="10" y="192">3. On-policy: student viết, teacher chấm điểm từng token</text>
<rect class="fm" x="10" y="202" width="184" height="40" rx="5"/>
<text class="t tc" x="102" y="227">prompt x</text>
<rect class="fm" x="206" y="202" width="184" height="40" rx="5"/>
<text class="t tc" x="298" y="219">student viết y</text>
<text class="ts tc" x="298" y="235">(kể cả các lỗi sai)</text>
<rect class="fm" x="402" y="202" width="184" height="40" rx="5"/>
<text class="t tc" x="494" y="219">teacher chấm điểm y</text>
<text class="ts tc" x="494" y="235">KL(q ‖ p) từng token</text>
<line class="ax" x1="196" y1="222" x2="200" y2="222"/>
<polygon class="f1" points="205,222 198,218 198,226"/>
<line class="ax" x1="392" y1="222" x2="396" y2="222"/>
<polygon class="f1" points="401,222 394,218 394,226"/>
<path class="c2 dash" d="M494,242 L494,258 L298,258 L298,250"/>
<polygon class="f2" points="298,243 294,251 302,251"/>
<text class="ts tc" x="396" y="272">một bước gradient cho student, rồi lấy mẫu lại</text>
</svg>
<figcaption>Hình 2. Ba cách distill một mô hình ngôn ngữ. (1) Chạy teacher trên văn bản có sẵn và khớp toàn bộ phân phối token tiếp theo của nó ở mọi vị trí. (2) Để teacher viết câu trả lời rồi fine-tune student trên chúng như dữ liệu bình thường. (3) Để student viết, nhờ teacher chấm điểm từng token trong những gì student viết, cập nhật student, rồi lặp lại.</figcaption>
</figure>

### Logit distillation trên văn bản cố định {#logit-distillation-on-fixed-text}

Đây là cách chuyển thẳng công thức của Hinton sang mô hình ngôn ngữ: lấy văn bản thông thường (dữ liệu pretraining hoặc fine-tuning), chạy cả hai mô hình trên đó bằng [[Language Models#Teacher forcing|teacher forcing]], và ở mọi vị trí cực tiểu $$\mathrm{KL}(p \,\Vert\, q)$$ giữa hai phân phối token tiếp theo. Chi phí mỗi token thấp (một lượt forward của teacher) và student nhận được cả một phân phối ở mọi vị trí. Có hai giới hạn thực tế. Teacher và student phải dùng chung [[Tokenization|tokenizer]], nếu không hai phân phối sẽ nằm trên hai bộ từ vựng khác nhau. Và việc lưu đầu ra của teacher rất tốn kém: một phân phối đầy đủ trên bộ từ vựng 256,000 token ở 16 bit chiếm 512 KB mỗi token, tức khoảng 512 PB cho một nghìn tỷ token. Vì vậy người ta hoặc chạy teacher trực tiếp trong lúc huấn luyện, hoặc chỉ lưu top-$$k$$ xác suất cao nhất.

Ở đây tiền tố đến từ dữ liệu, chứ không từ mô hình nào trong hai mô hình. Nó không đúng hẳn là KL nào trong hai KL ở trên, và để lại một khoảng trống mà hai phương pháp tiếp theo sẽ lấp.

### Sequence-level distillation {#sequence-level-distillation}

Kim và Rush (2016) đặt mục tiêu là chính KL thuận ở mức chuỗi. Bỏ qua một hằng số (entropy của teacher), cực tiểu nó nghĩa là cực tiểu

$$
-\sum_{y} P(y \mid x)\, \log Q(y \mid x) ,
$$

một tổng trên mọi chuỗi: không thể tính được. Có hai cách xấp xỉ để tính được nó. Thay $$P$$ bằng các mẫu $$\hat y \sim P$$: một ước lượng Monte Carlo ([[Sampling and Monte Carlo]]). Hoặc thay $$P$$ bằng một phân phối dồn hết xác suất vào một điểm (point mass), đặt tại mode của nó, tìm gần đúng bằng beam search, như Kim và Rush đã làm. Cách nào thì loss cũng trở thành

$$
-\log Q(\hat y \mid x) ,
$$

tức là [[Fine-Tuning and LoRA|supervised fine-tuning]] thông thường trên đầu ra của teacher. Trong các thí nghiệm dịch máy của họ, student học trên đầu ra beam search của teacher làm tốt hơn student cùng kích thước học trên bản dịch tham chiếu của con người, có lẽ vì đầu ra của teacher nhất quán hơn và dễ khớp hơn so với các bản dịch đa dạng của con người.

Đây chính là thứ ngày nay thường được gọi là **distillation bằng dữ liệu tổng hợp** (synthetic-data distillation), và nó là động lực cho phần lớn hệ sinh thái mô hình mở:

- **Làm theo chỉ dẫn (instruction following).** Alpaca fine-tune LLaMA 7B trên 52,000 cặp chỉ dẫn–phản hồi do một mô hình của OpenAI viết; Vicuna dùng các cuộc hội thoại mà người dùng chia sẻ từ ChatGPT. Cả hai đều đạt được hành vi giống chatbot một cách đáng ngạc nhiên chỉ từ những tập dữ liệu rất nhỏ.
- **Suy luận.** Báo cáo của DeepSeek-R1 fine-tune các mô hình Qwen và Llama nhỏ hơn trên khoảng 800,000 mẫu do R1 sinh ra, bao gồm các chuỗi suy luận dài, và nhận thấy cách này cho mô hình nhỏ khả năng suy luận mạnh hơn so với chạy RL trực tiếp trên chúng ([[Reasoning and Chain-of-Thought]]).
- **Sinh dữ liệu ở quy mô lớn.** Các mô hình mạnh viết lời giải thích theo kiểu sách giáo khoa, bài tập, tài liệu được viết lại và các câu trả lời đã lọc, rồi những thứ này trở thành dữ liệu pretraining hoặc fine-tuning cho các mô hình nhỏ hơn.

Ưu điểm của cách này nằm ở mặt thực tế. Nó chỉ cần văn bản của teacher, nên teacher có thể nằm sau một API và hai bên có thể dùng tokenizer khác nhau. Đầu ra của teacher có thể được lọc (chỉ giữ những câu trả lời vượt qua unit test hoặc khớp với một kết quả đã biết), nhờ đó student tốt hơn một bản bắt chước teacher đơn thuần. Nhược điểm: mỗi prompt chỉ có một mẫu, mang ít thông tin hơn nhiều so với một phân phối cho mỗi token; student thừa hưởng cả lỗi lẫn văn phong của teacher; và điều khoản sử dụng của một số mô hình thương mại cấm dùng đầu ra của chúng để huấn luyện mô hình cạnh tranh.

### On-policy distillation {#on-policy-distillation}

Cả hai phương pháp trên đều huấn luyện student trên những tiền tố mà nó không tự viết ra. Khi suy luận, nó lại sinh tiếp dựa trên chính đầu ra của mình, và kể từ lần đầu tiên nó đi chệch khỏi bất cứ thứ gì teacher có thể viết, nó bước vào vùng chưa từng được huấn luyện. Khi đó lỗi tích lũy dần, giống hệt vấn đề exposure bias trong [[LLM Agents and Tool Use#Why errors compound|các trajectory dài của agent]].

On-policy distillation (ví dụ GKD, Agarwal và cộng sự 2024, và MiniLLM, Gu và cộng sự 2024) sửa lại phân phối của tiền tố: lấy mẫu $$y \sim Q$$ từ student, chạy teacher trên đó, và cực tiểu một độ phân kỳ theo từng token giữa teacher và student ở mọi vị trí trong chính văn bản của student. Theo phép phân tích ở trên, dùng KL ngược $$\mathrm{KL}(q \,\Vert\, p)$$ cho từng token trên các mẫu của student chính là KL ngược ở mức chuỗi $$\mathrm{KL}(Q \,\Vert\, P)$$, có thể viết lại thành

$$
-\mathrm{KL}(Q \,\Vert\, P) = \mathbb{E}_{y \sim Q}\Big[\sum_t \log p(y_t \mid y_{<t}, x)\Big] + H(Q) .
$$

Cực đại hóa biểu thức này chính là reinforcement learning (học tăng cường, xem [[Policy Gradients]]), trong đó mỗi token nhận phần thưởng là "log-xác suất mà teacher gán cho nó", cộng thêm một khoản thưởng entropy. So với RLHF ([[RLHF and DPO]]): ở đó chỉ có một phần thưởng duy nhất (một con số) cho cả câu trả lời, do một reward model đưa ra. Ở đây phần thưởng dày đặc, mỗi token một phần thưởng, nên cần ít mẫu hơn nhiều để học, và teacher có thể chỉ cho student biết chính xác nó sai ở đâu.

**Vì sao dùng KL ngược cho student nhỏ.** Phân phối của teacher thường có nhiều mode, chẳng hạn nhiều cách diễn đạt hoặc nhiều hướng giải hợp lệ khác nhau. Một student nhỏ có thể không biểu diễn nổi tất cả. Giả sử một prompt có hai câu trả lời tốt, X và Y; teacher cho mỗi câu 0.49, và cho 0.02 vào một câu pha trộn của hai câu, vốn là câu sai. Student chỉ làm được một trong hai việc (số liệu tự đặt cho ví dụ này):

| Student | X | pha trộn | Y | KL thuận | KL ngược |
|---|---|---|---|---|---|
| rải đều ra | 0.30 | 0.40 | 0.30 | 0.42 | 0.90 |
| tập trung vào X | 0.96 | 0.02 | 0.02 | 1.24 | 0.58 |

KL thuận ưu tiên student thứ nhất, vì nó phạt student thứ hai do gần như không bao giờ viết Y. Nhưng student thứ nhất lại viết câu pha trộn sai tới 40% số lần. KL ngược ưu tiên student thứ hai: nó chủ yếu phạt khi student viết ra thứ mà teacher thấy khó xảy ra, và cho phép bỏ qua Y. Đây chính là sự đánh đổi giữa phủ khối xác suất (mass-covering) và bám mode (mode-seeking) của [[Cross-Entropy and KL Divergence#Forward and reverse KL|KL thuận và KL ngược]], nay ở mức cả câu trả lời.

**Cái giá phải trả.** Student phải sinh văn bản trong lúc huấn luyện, chậm hơn so với teacher forcing trên văn bản cố định. Teacher cũng phải cho biết xác suất của từng token mà student viết ra, nên một API chỉ trả về văn bản là không đủ, và hai mô hình thường phải dùng chung tokenizer.

**Làm lần lượt cả hai.** Sequence-level distillation và on-policy distillation phối hợp tốt khi chạy nối tiếp nhau. Trước hết fine-tune student trên các câu trả lời do teacher viết, để câu trả lời của nó bắt đầu giống của teacher; sau đó chuyển sang on-policy distillation để sửa những chỗ nó vẫn còn sai. Báo cáo Qwen3 (2025) huấn luyện các mô hình nhỏ theo cách này: xuất phát từ cùng một mô hình 8B đã qua giai đoạn đầu, giai đoạn on-policy cho kết quả toán và lập trình tốt hơn reinforcement learning, mà chỉ tốn khoảng một phần mười số giờ GPU.

## Giới hạn trong thực tế {#practical-limits}

- **Khoảng cách năng lực.** Teacher mạnh hơn nhiều chưa chắc đã là teacher tốt hơn. Khi khoảng cách quá lớn, student không theo kịp, và việc distill qua một "trợ giảng" (teacher assistant) cỡ trung gian (Mirzadeh và cộng sự, 2020) hoặc từ một teacher yếu hơn một chút có thể cho kết quả tốt hơn.
- **Student bị giới hạn bởi dữ liệu của nó.** Distillation chỉ truyền lại hành vi trên những đầu vào được dùng để huấn luyện. Một student được distill trên dữ liệu chat sẽ không thừa hưởng kỹ năng lập trình của teacher. Độ bao phủ của phân phối prompt quan trọng không kém hàm loss.
- **Đánh giá student một cách trung thực.** Một student được distill từ câu trả lời của mô hình mạnh hơn có thể trông rất tốt trên các benchmark mà teacher đã được tối ưu riêng cho, và việc rò rỉ dữ liệu test (contamination) cũng truyền sang: nếu teacher đã học thuộc các câu hỏi kiểm tra, đầu ra của nó có thể làm lộ chúng ([[Evaluating LLMs]]).
- **Distillation so với các cách nén khác.** [[Quantization|Lượng tử hóa]] giữ nguyên kiến trúc và hạ độ chính xác của từng trọng số; pruning (cắt tỉa) loại bỏ bớt trọng số; distillation thì huấn luyện một kiến trúc khác, nhỏ hơn. Chúng có thể kết hợp với nhau: một student đã distill vẫn có thể được lượng tử hóa tiếp. Các mô hình nháp (draft model) cho [[Speculative Decoding|speculative decoding]] cũng thường được distill từ mô hình đích, vì mức tăng tốc phụ thuộc vào tần suất các token của mô hình nháp trùng với token của mô hình đích.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một teacher có logit $$(2, 0)$$ cho hai lớp. Nhãn mềm của nó ở $$T = 1$$ và ở $$T = 2$$ là gì?</summary>

Ở $$T = 1$$: $$e^{2}/(e^{2} + 1) = 7.389/8.389 \approx 0.881$$, tức $$(0.881, 0.119)$$. Ở $$T = 2$$ các logit thành $$(1, 0)$$: $$e/(e + 1) \approx 0.731$$, tức $$(0.731, 0.269)$$. Thứ tự vẫn như cũ, nhưng lớp sai giờ đã có đủ xác suất để ảnh hưởng tới loss của student.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Teacher của bạn chỉ dùng được qua một API trả về văn bản, và nó dùng tokenizer khác với student. Bạn vẫn làm được kiểu distillation nào?</summary>

Sequence-level distillation: cho teacher viết câu trả lời cho các prompt của bạn rồi fine-tune student trên đó bằng cross-entropy thông thường. Logit distillation thì không được, vì hai lẽ: nó cần phân phối token tiếp theo của teacher, và cần hai mô hình dùng chung bộ từ vựng. On-policy distillation theo cách mô tả ở trên cũng không được, vì đúng hai lẽ đó: teacher phải chấm điểm từng token mà student viết ra. Bạn còn có thể lọc câu trả lời của teacher, chẳng hạn chỉ giữ những đoạn code chạy qua được test.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Teacher mạnh nhất hiện có có luôn là lựa chọn tốt nhất cho một student nhỏ không?</summary>

Không. Khi khoảng cách năng lực quá lớn, student không bắt chước nổi hàm của teacher, và distill qua một teacher assistant cỡ trung gian, hoặc từ một teacher yếu hơn một chút, có thể cho student tốt hơn. Student nhỏ cũng thường hợp với KL ngược hơn, vì nó cho phép student bám vào những mode nó biểu diễn được thay vì làm nhòe tất cả các mode.

</details>

## Tìm hiểu thêm {#learn-more}

- [Hinton, Vinyals and Dean, Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531): nhãn mềm, temperature, hệ số T² và giới hạn temperature cao chính là khớp logit.
- [Kim and Rush, Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947): distillation mức từ so với mức chuỗi, và phép xấp xỉ bằng beam search.
- [Sanh et al., DistilBERT](https://arxiv.org/abs/1910.01108): một công thức hoàn chỉnh, quy mô nhỏ để distillation một Transformer.
- [Agarwal et al., On-Policy Distillation of Language Models (GKD)](https://arxiv.org/abs/2306.13649), và [Gu et al., MiniLLM](https://arxiv.org/abs/2306.08543): on-policy distillation và distillation bằng KL ngược cho LLM.
- [Lilian Weng, Large Transformer Model Inference Optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/): distillation bên cạnh lượng tử hóa và pruning.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Hình 1: toàn bộ số đo.** Đo hiệu quả của distillation trên 1797 ảnh chữ số viết tay của scikit-learn (8 × 8 pixel), chia thành 1203 ảnh huấn luyện và 594 ảnh kiểm tra. Teacher là một MLP với 256 nơ-ron ẩn (19,210 tham số), huấn luyện trên toàn bộ 1203 ảnh huấn luyện có nhãn: độ chính xác kiểm tra 97.3%. Student có 16 nơ-ron ẩn (1,210 tham số) và được huấn luyện trên một tập con ngẫu nhiên gồm n ảnh huấn luyện, hoặc với nhãn one-hot của chúng, hoặc với đầu ra đã làm mềm của teacher bằng loss T² KL(p⁽ᵀ⁾ ‖ q⁽ᵀ⁾) (α = 0).

(a) Tri thức ẩn: đầu ra trung bình của teacher ở T = 4 trên các ảnh giữ lại của từng chữ số. Xác suất mà nó đặt vào các lớp sai có cấu trúc rõ ràng: số 8 trông giống số 9 nhất (0.15), số 1 giống số 8, số 3 giống số 9. Ở T = 1, cùng teacher đó trung bình đặt 0.96 vào lớp đúng và nhiều nhất 0.05 vào bất kỳ lớp sai nào.

(b) Khi có ít ví dụ, nhãn mềm giá trị hơn nhãn thường rất nhiều: với 50 ảnh, student được distill đạt 93.5%, so với 77.2% khi học từ nhãn one-hot, gần bằng mức nó đạt được với 400 ảnh có nhãn (95.0%). Ở T = 1, phần lớn mức lợi này mất đi (82.1%). Với toàn bộ 1203 ảnh, cả ba hội tụ về độ chính xác của teacher.

(c) Temperature khi n = 50: độ chính xác tăng từ T = 1 đến khoảng T = 8 rồi đi ngang (94.4% đến 94.7%), phù hợp với việc giới hạn temperature cao chỉ đơn thuần là khớp logit.

</div>
