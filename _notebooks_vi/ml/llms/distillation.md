---
title: Knowledge Distillation
subtitle: "Chưng cất tri thức"
updated: 2027-01-02
order: 10
tags: [llms, training]
aliases: [Distillation, Teacher-Student]
---

> **Vì sao quan trọng?** Chạy một mô hình lớn cho mọi người dùng rất tốn kém. Knowledge distillation (chưng cất tri thức, gọi tắt là distillation) huấn luyện một mô hình nhỏ, gọi là **student** (trò), bắt chước một mô hình lớn, gọi là **teacher** (thầy). Student học từ xác suất mà teacher gán cho mọi câu trả lời có thể có, hoặc từ văn bản do teacher viết, chứ không chỉ từ các nhãn gốc. Trong ví dụ chữ số viết tay bên dưới, với 50 ảnh huấn luyện, cách này nâng độ chính xác của student từ 77.2% lên 93.5%. Phần lớn các LLM mở cỡ nhỏ hiện nay đều được distill một phần.

**Cần biết trước:** [[Cross-Entropy and KL Divergence]] · [[Softmax]] · [[Language Models]] · [[Fine-Tuning and LoRA]] · [[RLHF and DPO]] · [[Reasoning and Chain-of-Thought]]<br>**Đọc tiếp:** [[Evaluating LLMs]] · [[Quantization]] · [[Inference Serving]]
{: .nb-path}

## Nhãn làm mất đi những gì {#what-a-label-throws-away}

Giả sử teacher là một bộ phân loại ảnh. Nó nhìn ảnh một con mèo và trả về xác suất trên bốn lớp: mèo 0.908, chó 0.075, cáo 0.017, ô tô 0.001. Nhãn huấn luyện chỉ nói "mèo". Đầu ra của teacher nói nhiều hơn thế: con mèo này trông hơi giống chó, giống cáo một chút, và chẳng giống ô tô chút nào. Với một ảnh mèo khác, cáo có thể nhận xác suất cao hơn chó. Hinton, Vinyals và Dean (2015) gọi thông tin này là **tri thức ẩn** (dark knowledge): xác suất của các lớp sai cho biết teacher thấy những lớp nào giống nhau. Một student được huấn luyện để tái tạo chúng được cho biết thẳng những điểm giống nhau này, không phải tự khám phá chúng từ dữ liệu.

Xác suất của teacher, khi dùng làm mục tiêu huấn luyện, gọi là **nhãn mềm** (soft target). Nhãn thường là một mục tiêu **one-hot**: 1 cho lớp đúng và 0 cho mọi lớp khác. Có ba lý do khiến student học được nhiều hơn từ nhãn mềm:

- **Mỗi ví dụ mang nhiều thông tin hơn.** Một nhãn one-hot chỉ cho biết lớp nào đúng. Với $$K$$ lớp, một nhãn mềm cho $$K$$ xác suất, nên mỗi ví dụ còn cho student biết các lớp sai so với nhau thế nào.
- **Mục tiêu ít nhiễu hơn.** Có những bức ảnh không rõ: trong 10 người, có thể 7 người nói là mèo và 3 người nói là chó. Một nhãn chỉ ghi lại một câu trả lời như vậy, và ghi câu nào thì phần nào do may rủi. Dự đoán của teacher ước lượng chính các tỷ lệ đó, ở đây là 0.7 và 0.3. Huấn luyện trên dự đoán này giống như huấn luyện trên trung bình của nhiều nhãn, nên gradient ít dao động hơn giữa các ví dụ.
- **Teacher đã làm xong phần khó.** Nó đã tìm ra một hàm khớp với dữ liệu. Student chỉ cần bắt chước đầu ra của hàm này trên những đầu vào được cho xem, và một mạng có ít tham số hơn thường làm được việc đó ngay cả khi nó không tự tìm ra được hàm ấy từ nhãn.

## Nhãn mềm và temperature {#soft-targets-and-temperature}

Teacher thường dồn gần hết xác suất vào một lớp. Trong ví dụ con mèo, cáo được 0.017 và ô tô được 0.001. Trước khi làm tròn, hai số này là 0.0166 và 0.0008, nên teacher thấy cáo có khả năng cao gấp khoảng 20 lần ô tô, nhưng cả hai số đều nhỏ đến mức gần như không ảnh hưởng đến loss cross-entropy. Vì vậy Hinton và cộng sự trải đều hơn (làm mềm) xác suất của cả teacher lẫn student bằng cùng một temperature $$T$$, giống như trong [[Temperature|lấy mẫu]]. Mọi logit (điểm số của một lớp trước khi qua softmax) được chia cho $$T$$:

$$
p_i^{(T)} = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}}, \qquad q_i^{(T)} = \frac{e^{v_i/T}}{\sum_j e^{v_j/T}} ,
$$

trong đó $$z_i$$ là logit của teacher cho lớp $$i$$ và $$v_i$$ là logit của student, còn các tổng chạy qua mọi lớp $$j$$. $$p^{(T)}$$ là phân phối đã làm mềm của teacher và $$q^{(T)}$$ là của student. Với logit của teacher $$z = (5, 2.5, 1, -2)$$ trên (mèo, chó, cáo, ô tô):

| $$T$$ | mèo | chó | cáo | ô tô | entropy (bit) |
|---|---|---|---|---|---|
| 1 | 0.908 | 0.075 | 0.017 | 0.001 | 0.51 |
| 2 | 0.689 | 0.197 | 0.093 | 0.021 | 1.27 |
| 4 | 0.481 | 0.258 | 0.177 | 0.084 | 1.75 |

Chẳng hạn, ở $$T = 4$$ các logit trở thành $$(1.25, 0.625, 0.25, -0.5)$$, lũy thừa cơ số e của chúng là $$(3.49, 1.87, 1.28, 0.61)$$ với tổng 7.25, và mèo nhận $$3.49 / 7.25 = 0.481$$. Thứ tự mèo > chó > cáo > ô tô vẫn được giữ, nhưng xác suất nhỏ nhất đã tăng từ 0.001 lên 0.084, nên giờ lớp nào cũng tác động lên loss. Cột cuối là [[Entropy]], tăng lên khi xác suất trải đều hơn.

<figure class="nb-fig">
<div class="nb-widget" data-widget="softmax" data-config='{"labels":["cat","dog","fox","car"],"logits":[5,2.5,1,-2],"temperature":1}'></div>
<figcaption>Thử xem: logit của teacher lấy từ bảng trên. Ở T = 1, gần như toàn bộ xác suất dồn vào mèo và các lớp sai gần như không thấy được. Tăng temperature lên 4, tri thức ẩn hiện ra: chó, cáo và ô tô vẫn giữ thứ tự, với xác suất đủ lớn để student học được.</figcaption>
</figure>

Student được huấn luyện trên tổng có trọng số của hai loss: cross-entropy thông thường với nhãn thật $$y$$ ở temperature 1, và độ phân kỳ so với teacher đã được làm mềm,

$$
\mathcal{L} = \alpha \, \big(-\log q_y^{(1)}\big) + (1 - \alpha)\, T^2\, \mathrm{KL}\big(p^{(T)} \,\Vert\, q^{(T)}\big) .
$$

Ở đây $$\alpha$$, một số từ 0 đến 1, quy định nhãn thật được tính nặng bao nhiêu so với teacher, còn $$q_y^{(1)}$$ là xác suất student gán cho lớp đúng. [[KL Divergence|Độ phân kỳ KL]] bằng 0 khi hai phân phối đã làm mềm bằng nhau và tăng khi chúng khác nhau. Sau khi huấn luyện, student chạy ở $$T = 1$$. Phần tiếp theo giải thích hệ số $$T^2$$.

### Hệ số T² từ đâu ra {#where-the-t-comes-from}

Làm mềm có một tác dụng phụ: temperature càng cao, gradient mà số hạng KL (gọi là **loss mềm** $$\mathcal{L}_{\text{soft}}$$) gửi về student càng yếu. Trong phần kiểm tra bằng số bên dưới, đi từ $$T = 1$$ lên $$T = 4$$ làm nó nhỏ đi khoảng 14 lần. Nếu không hiệu chỉnh, tăng $$T$$ cũng sẽ làm teacher có ít ảnh hưởng hơn trong tổng có trọng số.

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

Từ đây suy ra hai điều. Thứ nhất, ở temperature cao, distillation trở thành **khớp logit** (logit matching): đây là gradient của $$\frac{1}{2 K T^2} \sum_i (v_i - z_i)^2$$, tức sai số bình phương giữa logit của student và của teacher. Thứ hai, gradient co lại theo $$1/T^2$$. Nhân loss mềm với $$T^2$$ sẽ bù lại điều đó, nhờ vậy tỷ lệ cân bằng giữa hai thành phần do $$\alpha$$ quy định không đổi khi bạn thay đổi $$T$$.

**Kiểm tra bằng số.** Dùng logit của teacher ở trên và lấy logit của student $$v = (4, 4, 1, 0)$$, tức đang sai khi cho mèo và chó cùng điểm số. Theo công thức trong khung ở trên, gradient của mỗi lớp là $$(q_i - p_i)/T$$. Với mèo ở $$T = 1$$, student cho 0.484 và teacher cho 0.908, nên thành phần này là $$0.484 - 0.908 \approx -0.425$$ (tính trước khi làm tròn). Cột cuối là độ dài của vector gradient ([[Vectors|chuẩn]]):

| | mèo | chó | cáo | ô tô | chuẩn |
|---|---|---|---|---|---|
| $$T = 1$$ | −0.425 | 0.409 | 0.007 | 0.008 | 0.59 |
| $$T = 4$$ | −0.032 | 0.024 | −0.003 | 0.012 | 0.042 |
| $$T = 4$$, nhân với $$T^2 = 16$$ | −0.52 | 0.38 | −0.04 | 0.18 | 0.67 |

Ở $$T = 4$$, gradient nhỏ hơn khoảng 14 lần, gần với $$T^2 = 16$$. Nhân với 16 đưa nó về lại gần bằng cỡ ở $$T = 1$$.

Hướng của gradient cũng thay đổi. Ở $$T = 1$$, gradient trên cáo và ô tô chỉ bằng khoảng 2% gradient trên mèo, nên student hầu như không học được gì về chúng. Ở $$T = 4$$, thành phần ô tô (0.012) bằng khoảng một phần ba thành phần mèo (0.032). Nó dương, mà huấn luyện đi ngược hướng gradient, nên nó đẩy logit ô tô của student từ 0 xuống gần giá trị −2 của teacher. Nhờ vậy student học được cả về các lớp sai.

Trong thực tế, $$T$$ thường nằm trong khoảng từ 1 đến khoảng 5, và khi teacher mạnh thì thành phần mềm thường được gán trọng số lớn nhất. Với mô hình ngôn ngữ, người ta hay dùng $$T = 1$$ và bỏ số hạng chứa nhãn thật ($$\alpha = 0$$), vì thường có nhiều token tiếp theo khả dĩ và phân phối của teacher vốn đã trải trên chúng.

Hình 1 áp dụng phương pháp này, không có số hạng nhãn thật, cho một bài toán thật cỡ nhỏ: một mạng teacher nhận dạng chữ số viết tay, được distill sang một student có số tham số ít hơn 16 lần.

<figure class="nb-fig">
<img src="/assets/img/notebook/distillation-digits.png" alt="Ba panel trên bộ chữ số viết tay của scikit-learn. a: bản đồ nhiệt 10 x 10 về đầu ra đã làm mềm trung bình của teacher ở temperature 4 cho từng chữ số thật (hàng) trên mười lớp (cột), các ô ngoài đường chéo tô các sắc xanh dương, giá trị trên đường chéo in màu xám từ 0.45 đến 0.73; các ô ngoài đường chéo đậm nhất là 8 sang 9, 1 sang 8 và 3 sang 9. b: độ chính xác kiểm tra của student theo số ảnh huấn luyện từ 20 đến 1203 trên trục log; khi học từ nhãn mềm của teacher ở T = 4 (xanh đậm), student vượt xa student học từ nhãn one-hot (đỏ) khi n nhỏ, 0.86 so với 0.67 ở 20 ảnh và 0.94 so với 0.77 ở 50 ảnh, còn nhãn mềm ở T = 1 (xanh nhạt) nằm ở giữa; mọi đường gặp nhau gần đường nét đứt của teacher ở 0.97 khi dùng toàn bộ tập huấn luyện. c: độ chính xác kiểm tra của student ở 50 ảnh theo temperature từ 1 đến 32 trên trục log, tăng từ 0.82 ở T = 1 lên khoảng 0.94 ở T = 8 rồi đi ngang, cao hơn hẳn đường one-hot ở 0.77 và thấp hơn đường nét đứt của teacher." loading="lazy">
<figcaption>Hình 1. Distillation trên chữ số viết tay: teacher có 19,210 tham số, student có 1,210. (a) Teacher nói gì về từng chữ số ở T = 4: các lỗi của nó có quy luật, vì số 8 trông giống số 9 nhất. (b) Chỉ với 50 ảnh, student đạt 93.5% khi học từ nhãn mềm của teacher nhưng chỉ 77.2% khi học từ nhãn thường; khi dùng toàn bộ ảnh thì hai cách gặp nhau. (c) Với 50 ảnh, temperature cao hơn có ích đến khoảng T = 8, sau đó không còn khác biệt. <a href="#figure-1-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: scikit-learn digits (UCI Optical Recognition of Handwritten Digits, Alpaydin and Kaynak 1998, CC BY 4.0). Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

### Distillation cho BERT {#distilling-bert}

BERT là một Transformer được huấn luyện để điền những từ bị che trong văn bản (masked language modelling). DistilBERT (Sanh và cộng sự, 2019) là một student có số lớp bằng một nửa BERT. Trọng số ban đầu của nó được chép từ teacher, cứ hai lớp lấy một. Loss của nó có ba phần: nhãn mềm, loss điền từ bị che thông thường, và một số hạng làm cho các vector bên trong (trạng thái ẩn) của student cùng hướng với của teacher. Bài báo cho biết mô hình nhỏ hơn 40%, nhanh hơn 60% mà vẫn giữ được 97% hiệu năng hiểu ngôn ngữ của BERT. Nhãn mềm cũng được dùng khi pretrain các LLM hiện đại. Chẳng hạn, các mô hình nhỏ trong họ Gemma 2 của Google học từ phân phối token tiếp theo của một teacher lớn hơn, thay vì từ token tiếp theo dạng one-hot.

## Distillation trên chuỗi {#distilling-sequences}

Với một [[Language Models|mô hình ngôn ngữ]], đầu vào là một prompt $$x$$ và đầu ra là một chuỗi token $$y = (y_1, \dots, y_n)$$. Teacher gán cho mỗi token tiếp theo một xác suất $$p(y_t \mid y_{<t}, x)$$, trong đó **tiền tố** $$y_{<t}$$ là những token đã viết. Xác suất của cả chuỗi là tích $$P(y \mid x) = \prod_t p(y_t \mid y_{<t}, x)$$. $$Q$$ của student cũng là tích các xác suất token tiếp theo $$q$$ của nó theo cách như vậy. Ta muốn $$Q$$ gần với $$P$$. Có hai độ phân kỳ KL để chọn: **KL thuận** (forward KL) $$\mathrm{KL}(P \,\Vert\, Q)$$ lấy trung bình trên các chuỗi của teacher, **KL ngược** (reverse KL) $$\mathrm{KL}(Q \,\Vert\, P)$$ lấy trung bình trên các chuỗi của student.

### KL trên chuỗi là tổng các KL trên token {#a-sequence-kl-is-a-sum-of-token-kls}

Bắt đầu với KL thuận (forward KL) giữa các chuỗi trọn vẹn. Nó so sánh xác suất của mọi chuỗi có thể có, nhiều đến mức không liệt kê nổi. Nhưng nó tách được thành các KL giữa những phân phối token tiếp theo, vốn dễ tính.

Một ví dụ rất nhỏ cho thấy cách tách. Mỗi token là A hoặc B, và một chuỗi có hai token:

| Xác suất của A | teacher $$p$$ | student $$q$$ | KL trên token |
|---|---|---|---|
| token thứ nhất | 0.8 | 0.6 | 0.092 |
| token thứ hai, sau A | 0.9 | 0.6 | 0.226 |
| token thứ hai, sau B | 0.5 | 0.5 | 0 |

KL của token thứ nhất là $$0.8 \ln\frac{0.8}{0.6} + 0.2 \ln\frac{0.2}{0.4} = 0.092$$, các KL còn lại tính tương tự. Giờ xét cả chuỗi. Teacher viết AA, AB, BA và BB với xác suất $$(0.72, 0.08, 0.10, 0.10)$$, chẳng hạn $$0.8 \cdot 0.9 = 0.72$$ cho AA, còn student với $$(0.36, 0.24, 0.20, 0.20)$$. KL giữa hai phân phối này bằng 0.273. Các KL trên token cho cùng con số đó: $$0.092 + 0.8 \cdot 0.226 + 0.2 \cdot 0 = 0.273$$. Hai trọng số 0.8 và 0.2 là tần suất *teacher* bắt đầu bằng A hoặc bằng B.

Với trường hợp tổng quát, viết KL dưới dạng trung bình trên các chuỗi rút từ teacher ($$y \sim P$$). Log của một tích bằng tổng các log:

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

Đây là phương pháp của Hinton áp dụng cho token tiếp theo. Lấy văn bản thông thường (dữ liệu pretraining hoặc fine-tuning), chạy cả hai mô hình trên đó bằng [[Language Models#Teacher forcing|teacher forcing]] (tiền tố luôn là văn bản thật, không phải đầu ra của chính mô hình), và ở mọi vị trí cực tiểu $$\mathrm{KL}(p \,\Vert\, q)$$ giữa hai phân phối token tiếp theo. Chi phí mỗi token thấp (một lượt forward của teacher) và student nhận được cả một phân phối ở mọi vị trí. Có hai giới hạn thực tế. Teacher và student phải dùng chung [[Tokenization|tokenizer]], nếu không hai phân phối sẽ nằm trên hai danh sách token khác nhau và không so được với nhau. Và việc lưu đầu ra của teacher rất tốn kém. Với bộ từ vựng 256,000 token và 16 bit (2 byte) cho mỗi xác suất, một phân phối chiếm 512 KB, và một nghìn tỷ token huấn luyện sẽ cần 512 PB, tức 512 triệu GB. Vì vậy người ta hoặc chạy teacher trực tiếp trong lúc huấn luyện, hoặc chỉ lưu top-$$k$$ xác suất cao nhất.

Ở đây tiền tố đến từ dữ liệu. Trong hai KL trên chuỗi ở trên, tiền tố đến từ teacher hoặc từ student, nên phương pháp này không cực tiểu đúng hẳn KL nào trong hai KL đó. Hai phương pháp tiếp theo thì lấy tiền tố từ một mô hình.

### Sequence-level distillation {#sequence-level-distillation}

Kim và Rush (2016) làm việc với chính KL thuận ở mức chuỗi. Nó bằng tổng dưới đây trừ đi entropy của teacher, đại lượng mà student không thay đổi được. Vì vậy cực tiểu KL nghĩa là cực tiểu

$$
-\sum_{y} P(y \mid x)\, \log Q(y \mid x) ,
$$

một tổng trên mọi chuỗi có thể có, nhiều đến mức không tính được. Có hai cách xấp xỉ. Cách thứ nhất là để teacher viết ngẫu nhiên vài câu trả lời $$\hat y$$, $$\hat y \sim P$$, rồi lấy trung bình trên chúng ([[Sampling and Monte Carlo]]). Cách thứ hai, được Kim và Rush dùng, là chỉ giữ một câu trả lời $$\hat y$$ có xác suất cao nhất của teacher, tìm gần đúng bằng [[Decoding|beam search]]. Cách nào thì loss cho một câu trả lời cũng trở thành

$$
-\log Q(\hat y \mid x) ,
$$

tức là [[Fine-Tuning and LoRA|supervised fine-tuning]] thông thường trên đầu ra của teacher. Trong các thí nghiệm dịch máy của họ, student học trên đầu ra beam search của teacher làm tốt hơn student cùng kích thước học trên bản dịch tham chiếu của con người, có lẽ vì teacher dịch những câu giống nhau theo cách giống nhau, dễ học hơn so với các bản dịch đa dạng của nhiều người.

Đây chính là thứ ngày nay thường được gọi là **distillation bằng dữ liệu tổng hợp** (synthetic-data distillation), và nhiều mô hình mở dùng nó:

- **Làm theo chỉ dẫn (instruction following).** Alpaca fine-tune LLaMA 7B, một mô hình pretrained của Meta có 7 tỷ tham số, trên 52,000 cặp chỉ dẫn–phản hồi do một mô hình của OpenAI viết. Vicuna dùng các cuộc hội thoại mà người dùng chia sẻ từ ChatGPT. Sau đó cả hai trả lời như một trợ lý chat, dù dữ liệu fine-tuning rất nhỏ so với dữ liệu pretraining.
- **Suy luận.** Báo cáo của DeepSeek-R1 fine-tune các mô hình Qwen và Llama nhỏ hơn trên khoảng 800,000 mẫu do R1 sinh ra, bao gồm các chuỗi suy luận dài, và nhận thấy cách này cho mô hình nhỏ khả năng suy luận mạnh hơn so với chạy RL trực tiếp trên chúng ([[Reasoning and Chain-of-Thought]]).
- **Sinh dữ liệu ở quy mô lớn.** Các mô hình mạnh viết lời giải thích theo kiểu sách giáo khoa, bài tập, tài liệu được viết lại và các câu trả lời đã lọc, rồi những thứ này trở thành dữ liệu pretraining hoặc fine-tuning cho các mô hình nhỏ hơn.

Ưu điểm của cách này nằm ở mặt thực tế. Nó chỉ cần văn bản của teacher, nên teacher có thể nằm sau một API và hai bên có thể dùng tokenizer khác nhau. Đầu ra của teacher có thể được lọc (chỉ giữ những câu trả lời vượt qua unit test hoặc khớp với một kết quả đã biết), nhờ đó student học chủ yếu từ những câu trả lời đúng của teacher chứ không phải từ lỗi của nó. Nhược điểm: mỗi prompt chỉ có một mẫu, mang ít thông tin hơn nhiều so với một phân phối cho mỗi token; student thừa hưởng cả lỗi lẫn văn phong của teacher; và điều khoản sử dụng của một số mô hình thương mại cấm dùng đầu ra của chúng để huấn luyện mô hình cạnh tranh.

### On-policy distillation {#on-policy-distillation}

Cả hai phương pháp trên đều huấn luyện student trên những tiền tố mà nó không tự viết ra. Khi được sử dụng, nó viết tiếp chính văn bản của mình. Một khi nó viết ra thứ mà teacher sẽ không viết, tiền tố không còn giống tiền tố nào nó đã được huấn luyện, nên token tiếp theo dễ sai hơn, rồi đến token sau đó nữa. Lỗi cũng tích lũy theo cách này trong [[LLM Agents and Tool Use#Why errors compound|các trajectory dài của agent]].

On-policy distillation (ví dụ GKD, Agarwal và cộng sự 2024, và MiniLLM, Gu và cộng sự 2024) huấn luyện student trên chính các tiền tố của nó: lấy mẫu $$y \sim Q$$ từ student, chạy teacher trên đó, và cực tiểu một độ phân kỳ theo từng token giữa teacher và student ở mọi vị trí trong chính văn bản của student. Theo tổng trên các token đã chứng minh ở trên, dùng KL ngược $$\mathrm{KL}(q \,\Vert\, p)$$ cho từng token trên các mẫu của student chính là KL ngược ở mức chuỗi $$\mathrm{KL}(Q \,\Vert\, P)$$, tức trung bình của $$\log Q - \log P$$ trên các câu trả lời của student. Trung bình của $$-\log Q$$ là entropy $$H(Q)$$, nên

$$
-\mathrm{KL}(Q \,\Vert\, P) = \mathbb{E}_{y \sim Q}\Big[\sum_t \log p(y_t \mid y_{<t}, x)\Big] + H(Q) .
$$

Cực đại hóa biểu thức này chính là reinforcement learning (học tăng cường, xem [[Policy Gradients]]), trong đó mỗi token nhận phần thưởng là "log-xác suất mà teacher gán cho nó", cộng thêm một khoản thưởng $$H(Q)$$ để các câu trả lời vẫn đa dạng. Trong RLHF ([[RLHF and DPO]]), một reward model chỉ cho một con số cho cả câu trả lời. Ở đây một câu trả lời 500 token nhận 500 phần thưởng, cho student biết nó sai ở token nào, nên nó cần ít câu trả lời hơn để học.

**Vì sao dùng KL ngược cho student nhỏ.** Phân phối của teacher thường có nhiều đỉnh (**mode**), chẳng hạn nhiều cách diễn đạt hoặc nhiều hướng giải hợp lệ khác nhau. Một student nhỏ có thể không tái tạo nổi tất cả. Giả sử một prompt có hai câu trả lời tốt, X và Y; teacher cho mỗi câu 0.49, và cho 0.02 vào một câu pha trộn của hai câu, vốn là câu sai. Student chỉ làm được một trong hai việc (số liệu tự đặt cho ví dụ này):

| Student | X | pha trộn | Y | KL thuận | KL ngược |
|---|---|---|---|---|---|
| rải đều ra | 0.30 | 0.40 | 0.30 | 0.42 | 0.90 |
| tập trung vào X | 0.96 | 0.02 | 0.02 | 1.24 | 0.58 |

Chẳng hạn, với student thứ nhất, KL thuận là $$0.49 \ln\frac{0.49}{0.30} + 0.02 \ln\frac{0.02}{0.40} + 0.49 \ln\frac{0.49}{0.30} = 0.42$$. Giá trị càng thấp càng tốt. KL thuận ưu tiên student thứ nhất, vì nó phạt student thứ hai do gần như không bao giờ viết Y. Nhưng student thứ nhất lại viết câu pha trộn sai tới 40% số lần. KL ngược ưu tiên student thứ hai: nó chủ yếu phạt khi student viết ra thứ mà teacher thấy khó xảy ra, và cho phép bỏ qua Y. Đây chính là sự khác nhau giữa phủ mọi mode (mass-covering) và chọn một mode (mode-seeking) trong [[Cross-Entropy and KL Divergence#Forward and reverse KL|KL thuận và KL ngược]], nay ở mức cả câu trả lời.

**Cái giá phải trả.** Student phải sinh văn bản trong lúc huấn luyện, chậm hơn so với teacher forcing trên văn bản cố định. Teacher cũng phải cho biết xác suất của từng token mà student viết ra, nên một API chỉ trả về văn bản là không đủ, và hai mô hình thường phải dùng chung tokenizer.

**Làm lần lượt cả hai.** Sequence-level distillation và on-policy distillation phối hợp tốt khi chạy nối tiếp nhau. Trước hết fine-tune student trên các câu trả lời do teacher viết, để câu trả lời của nó bắt đầu giống của teacher; sau đó chuyển sang on-policy distillation để sửa những chỗ nó vẫn còn sai. Báo cáo Qwen3 (2025) huấn luyện các mô hình nhỏ theo cách này: xuất phát từ cùng một mô hình 8B đã qua giai đoạn đầu, giai đoạn on-policy cho kết quả toán và lập trình tốt hơn reinforcement learning, mà chỉ tốn khoảng một phần mười số giờ GPU.

## Giới hạn trong thực tế {#practical-limits}

- **Khoảng cách năng lực.** Teacher mạnh hơn nhiều chưa chắc đã là teacher tốt hơn. Khi teacher lớn hơn student quá nhiều, student không tái tạo nổi hàm của teacher, và việc distill qua một "trợ giảng" (teacher assistant) cỡ trung gian (Mirzadeh và cộng sự, 2020) hoặc từ một teacher yếu hơn một chút có thể cho kết quả tốt hơn.
- **Student bị giới hạn bởi dữ liệu của nó.** Distillation chỉ truyền lại hành vi trên những đầu vào được dùng để huấn luyện. Một student được distill trên dữ liệu chat sẽ không thừa hưởng kỹ năng lập trình của teacher. Vì vậy các prompt huấn luyện phải có đủ mọi loại việc mà student sẽ được dùng.
- **Đánh giá student một cách trung thực.** Một student được distill từ câu trả lời của mô hình mạnh hơn có thể trông rất tốt trên các benchmark mà teacher đã được tối ưu riêng cho, và có thể nó đã gián tiếp thấy đề kiểm tra: nếu teacher đã học thuộc các câu hỏi kiểm tra, câu trả lời của nó có thể truyền chúng sang student (gọi là contamination) ([[Evaluating LLMs]]).
- **Distillation so với các cách nén khác.** [[Quantization|Lượng tử hóa]] giữ nguyên kiến trúc và lưu mỗi trọng số bằng ít bit hơn; pruning (cắt tỉa) loại bỏ bớt trọng số; distillation thì huấn luyện một mô hình khác, nhỏ hơn. Chúng có thể kết hợp với nhau: một student đã distill vẫn có thể được lượng tử hóa tiếp. Trong [[Speculative Decoding|speculative decoding]], một mô hình nháp (draft model) nhỏ đề xuất các token và mô hình đích lớn kiểm tra chúng. Mô hình nháp thường được distill từ mô hình đích, vì mức tăng tốc phụ thuộc vào tần suất các token của mô hình nháp trùng với token của mô hình đích.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một teacher có logit $$(2, 0)$$ cho hai lớp. Nhãn mềm của nó ở $$T = 1$$ và ở $$T = 2$$ là gì?</summary>

Ở $$T = 1$$: $$e^{2}/(e^{2} + 1) = 7.389/8.389 \approx 0.881$$, tức $$(0.881, 0.119)$$. Ở $$T = 2$$ các logit thành $$(1, 0)$$: $$e/(e + 1) \approx 0.731$$, tức $$(0.731, 0.269)$$. Thứ tự vẫn như cũ, nhưng lớp sai giờ có xác suất cao hơn gấp đôi, nên ảnh hưởng đến loss của student nhiều hơn.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Teacher của bạn chỉ dùng được qua một API trả về văn bản, và nó dùng tokenizer khác với student. Bạn vẫn làm được kiểu distillation nào?</summary>

Sequence-level distillation: cho teacher viết câu trả lời cho các prompt của bạn rồi fine-tune student trên đó bằng cross-entropy thông thường. Logit distillation thì không được, vì hai lý do: nó cần phân phối token tiếp theo của teacher, và cần hai mô hình dùng chung bộ từ vựng. On-policy distillation theo cách mô tả ở trên cũng không được, vì đúng hai lẽ đó: teacher phải chấm điểm từng token mà student viết ra. Bạn còn có thể lọc câu trả lời của teacher, chẳng hạn chỉ giữ những đoạn code chạy qua được test.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Teacher mạnh nhất hiện có có luôn là lựa chọn tốt nhất cho một student nhỏ không?</summary>

Không. Khi khoảng cách năng lực quá lớn, student không bắt chước nổi hàm của teacher, và distill qua một teacher assistant cỡ trung gian, hoặc từ một teacher yếu hơn một chút, có thể cho student tốt hơn. Student nhỏ cũng thường hợp với KL ngược hơn, vì nó cho phép student tái tạo tốt vài mode của teacher thay vì trải xác suất lên tất cả các mode và cả những câu pha trộn sai ở giữa.

</details>

## Tìm hiểu thêm {#learn-more}

- [Hinton, Vinyals and Dean, Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531): nhãn mềm, temperature, hệ số T² và giới hạn temperature cao chính là khớp logit.
- [Kim and Rush, Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947): distillation mức từ so với mức chuỗi, và phép xấp xỉ bằng beam search.
- [Sanh et al., DistilBERT](https://arxiv.org/abs/1910.01108): một công thức hoàn chỉnh, quy mô nhỏ để distillation một Transformer.
- [Agarwal et al., On-Policy Distillation of Language Models (GKD)](https://arxiv.org/abs/2306.13649), và [Gu et al., MiniLLM](https://arxiv.org/abs/2306.08543): on-policy distillation và distillation bằng KL ngược cho LLM.
- [Lilian Weng, Large Transformer Model Inference Optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/): distillation bên cạnh lượng tử hóa và pruning.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Hình 1: toàn bộ số đo.** Đo hiệu quả của distillation trên 1797 ảnh chữ số viết tay của scikit-learn (8 × 8 pixel), chia thành 1203 ảnh huấn luyện và 594 ảnh kiểm tra. Teacher là một MLP (mạng thường với một lớp ẩn) với 256 nơ-ron ẩn (19,210 tham số), huấn luyện trên toàn bộ 1203 ảnh huấn luyện có nhãn: độ chính xác kiểm tra 97.3%. Student có 16 nơ-ron ẩn (1,210 tham số) và được huấn luyện trên một tập con ngẫu nhiên gồm n ảnh huấn luyện, hoặc với nhãn one-hot của chúng, hoặc với đầu ra đã làm mềm của teacher bằng loss T² KL(p⁽ᵀ⁾ ‖ q⁽ᵀ⁾) (α = 0).

(a) Tri thức ẩn: đầu ra trung bình của teacher ở T = 4 trên các ảnh giữ lại của từng chữ số. Xác suất mà nó đặt vào các lớp sai có cấu trúc rõ ràng: số 8 trông giống số 9 nhất (0.15), số 1 giống số 8, số 3 giống số 9. Ở T = 1, cùng teacher đó trung bình đặt 0.96 vào lớp đúng và nhiều nhất 0.05 vào bất kỳ lớp sai nào.

(b) Khi có ít ví dụ, nhãn mềm giá trị hơn nhãn thường rất nhiều: với 50 ảnh, student được distill đạt 93.5%, so với 77.2% khi học từ nhãn one-hot, gần bằng mức nó đạt được với 400 ảnh có nhãn (95.0%). Ở T = 1, phần lớn mức lợi này mất đi (82.1%). Với toàn bộ 1203 ảnh, cả ba hội tụ về độ chính xác của teacher.

(c) Temperature khi n = 50: độ chính xác tăng từ T = 1 đến khoảng T = 8 rồi đi ngang (94.4% đến 94.7%), phù hợp với việc giới hạn temperature cao chỉ đơn thuần là khớp logit.

</div>
