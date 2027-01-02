---
title: Fine-Tuning and LoRA
updated: 2027-01-02
order: 6
tags: [llms, training]
aliases: [LoRA, Fine-Tuning, Instruction Tuning]
---
> **Vì sao quan trọng?** Một [[Language Model|mô hình ngôn ngữ]] đã pretrain chỉ biết viết tiếp văn bản; nó chưa biết làm theo chỉ dẫn, chưa dùng đúng định dạng của công ty bạn và chưa hiểu lĩnh vực của bạn. Fine-tuning điều chỉnh mô hình bằng một lần huấn luyện ngắn thứ hai trên các ví dụ được chọn kỹ. Với một mô hình có 7 tỷ trọng số, huấn luyện tất cả cần hơn 100 GB bộ nhớ GPU và mỗi tác vụ cho ra một bản sao đầy đủ của mô hình. LoRA (low-rank adaptation, thích nghi hạng thấp) giữ nguyên các trọng số và huấn luyện một phần hiệu chỉnh nhỏ bên cạnh, thường có số tham số dưới 1%. Trên nhiều tác vụ, kết quả tốt gần như nhau.

**Cần biết trước:** [[Pretraining and Scaling Laws]] · [[Matrices]] · [[Span, Basis and Rank]] · [[Singular Value Decomposition]] · [[Stochastic Gradient Descent]] · [[Adam]]<br>**Đọc tiếp:** [[RLHF and DPO]] · [[Vision-Language Models]] · [[Quantization]] · [[Mixed Precision]] · [[Knowledge Distillation]]
{: .nb-path}

## Supervised fine-tuning {#supervised-fine-tuning}
**Supervised fine-tuning (SFT, fine-tuning có giám sát)** huấn luyện tiếp mô hình trên các cặp gồm một prompt và một câu trả lời tốt, chẳng hạn "Name the capital of Peru." (Thủ đô của Peru là gì?) và "The capital of Peru is Lima." Khi các prompt là những chỉ dẫn như vậy, nó còn được gọi là **instruction tuning**. Các bước là:

1. Thu thập các cặp. Câu trả lời do con người viết, hoặc do một mô hình mạnh hơn viết rồi được kiểm tra lại ([[Knowledge Distillation]]).
2. Biến mỗi cặp thành một đoạn văn bản theo một **chat template**: phần văn bản cố định và các token đặc biệt đánh dấu chỗ nào người dùng nói, chỗ nào trợ lý nói.
3. Huấn luyện trên các đoạn văn bản này bằng loss dự đoán token kế tiếp như trong [[Language Models]], nhưng chỉ tính loss ở các token của câu trả lời. Các token của prompt bị **che** (masked): mô hình đọc chúng, nhưng không được huấn luyện để dự đoán chúng.

Các tập dữ liệu thường có từ vài nghìn đến vài trăm nghìn cặp, ít văn bản hơn rất nhiều so với pretraining.

Có ba chi tiết quyết định bước này hiệu quả đến đâu:

- **Đa dạng và chất lượng trước, số lượng sau.** LIMA (Zhou và cộng sự, 2023) fine-tune một mô hình 65B chỉ trên 1,000 ví dụ chọn lọc kỹ và thu được một trợ lý có câu trả lời được người chấm đánh giá là tốt. Trong các thử nghiệm của họ trên mô hình 7B, tăng dữ liệu cùng loại lên 16 lần không làm câu trả lời tốt hơn, còn lọc bỏ những câu trả lời kém thì điểm do ChatGPT chấm tăng 0.5 trên thang 6 điểm. Lý do có lẽ là kiến thức đã có sẵn từ pretraining, các ví dụ chỉ cho mô hình biết ta muốn kiểu trả lời nào. Còn để dạy một kỹ năng mới, chẳng hạn lập trình khó hơn, vẫn cần nhiều ví dụ hơn hẳn.
- **Che phần prompt.** Nếu không che, mô hình sẽ học luôn cả cách viết prompt của người dùng, mà đó không phải việc của nó. Với 1.6 triệu ví dụ, việc che giúp điểm trung bình của một mô hình 2B trên một bộ benchmark chuẩn tăng từ 47.1 lên 53.8 (Yu và cộng sự, 2024).
- **Dùng cùng một chat template khi huấn luyện và khi sử dụng.** Trong một thí nghiệm, Llama 2-Chat 7B được fine-tune trên toán phổ thông giải đúng 34% bài test với template đã dùng khi huấn luyện, nhưng chỉ 6% với một template khác, thấp hơn cả mức 15% mà nó đạt được với template khác đó trước khi fine-tune (Lyu và cộng sự, 2024). Một mô hình trông như bị hỏng sau khi fine-tune nhiều khi chỉ là dùng sai template.

Rủi ro chính là **catastrophic forgetting** (quên thảm khốc): các trọng số chứa những khả năng chung bị thay đổi cho khớp với dữ liệu mới, và không có gì trong loss mới bảo vệ các khả năng cũ. Vì vậy, sau khi chỉ huấn luyện trên các ví dụ lập trình, mô hình trả lời các câu hỏi chung kém đi. Learning rate cao và nhiều lượt đi qua dữ liệu làm hiện tượng này mạnh hơn. LoRA làm giảm nó nhưng không loại bỏ được hẳn ([số liệu ở phần dưới](#what-lora-trades-away)).

Fine-tuning cũng có thể dạy cho một mô hình ngôn ngữ (LLM, mô hình ngôn ngữ lớn) một loại đầu vào mới. Các [[Vision-Language Models|vision-language model]] như LLaVA trước hết huấn luyện một mạng nhỏ, gọi là projector, biến đặc trưng của ảnh thành những vector mà LLM đọc được như token. Sau đó chúng fine-tune LLM, toàn bộ hoặc bằng LoRA, trên các bức ảnh kèm câu hỏi và câu trả lời về ảnh.

## Chi phí bộ nhớ của fine-tuning toàn phần {#the-memory-bill-of-full-fine-tuning}
Để huấn luyện một trọng số, ta phải lưu nhiều hơn bản thân nó: còn có gradient, và hai trung bình trượt mà optimizer [[Adam]] giữ cho nó (các moment: trung bình của gradient và của bình phương gradient). [[Mixed Precision]] giữ một số con số này ở định dạng 2 byte (bf16), còn những số cần chính xác hơn thì ở định dạng 4 byte (fp32). Tổng cộng là $$2 + 2 + 4 + 8 = 16$$ byte cho mỗi tham số:

| Lưu cho mỗi tham số | Định dạng | Byte |
|---|---|---|
| trọng số dùng trong forward và backward pass | bf16 | 2 |
| gradient | bf16 | 2 |
| bản sao chính xác của trọng số (master weights), được optimizer cập nhật | fp32 | 4 |
| hai moment của Adam | fp32 | 8 |

Lấy một mô hình cỡ Llama 7B, có 6.74 tỷ tham số. Nó cần $$6.74 \times 16 \approx 108$$ GB, chưa kể các kết quả phải lưu trong forward pass (activation). File mô hình lưu lại (checkpoint) có 2 byte cho mỗi trọng số, $$6.74 \times 2 \approx 13.5$$ GB, và mỗi tác vụ lại sinh ra một file mới.

## LoRA {#lora}
Pretraining đã dạy mô hình ngữ pháp, kiến thức và các kiểu suy luận. Fine-tuning chủ yếu chỉ cần *lái* những gì đã có sẵn: trả lời theo dạng hội thoại, ưu tiên một văn phong, tập trung vào một lĩnh vực. Gọi $$\Delta W$$ là thay đổi mà fine-tuning gây ra cho một ma trận trọng số, tức ma trận sau trừ ma trận trước. Ý tưởng của LoRA là thay đổi này đơn giản, theo nghĩa nó có **[[Rank|hạng]]** thấp: dù đầu vào là gì, nó chỉ dịch chuyển đầu ra của lớp theo một vài hướng. Một ma trận 4096 × 4096 có hạng 8 luôn viết được thành tích của một ma trận 4096 × 8 và một ma trận 8 × 4096. Do đó ta có thể học trực tiếp hai ma trận hẹp này mà không bao giờ phải dựng ma trận lớn.

**LoRA (Hu và cộng sự, 2021)** làm đúng như vậy. Đóng băng ma trận đã pretrain $$W_0$$, có $$d$$ hàng và $$k$$ cột, nghĩa là không huấn luyện nó nữa. Học hai ma trận hẹp $$A$$ và $$B$$ rồi cộng thêm tích của chúng. Số $$r$$ là hạng được chọn, nhỏ hơn nhiều so với $$d$$ và $$k$$ ($$\ll$$ nghĩa là "nhỏ hơn nhiều"), còn $$\alpha$$ là một số cố định quyết định độ lớn của bản cập nhật:

$$
W = W_0 + \Delta W = W_0 + \frac{\alpha}{r}\, B A, \qquad B \in \mathbb{R}^{d \times r},\ A \in \mathbb{R}^{r \times k},\ r \ll \min(d, k).
$$

- $$A$$ biến một đầu vào có $$k$$ con số thành chỉ $$r$$ con số, rồi $$B$$ biến chúng thành $$d$$ con số. Vì vậy $$BA$$ có hạng tối đa là $$r$$.
- **Khởi tạo:** $$A$$ lấy ngẫu nhiên theo phân phối Gauss, $$B = 0$$. Nhờ vậy $$\Delta W = 0$$ lúc đầu, và quá trình huấn luyện bắt đầu đúng từ mô hình đã pretrain.
- **Forward pass:** $$h = W_0 x + \frac{\alpha}{r} B (A x)$$. Ở đây $$x$$ là đầu vào của lớp và $$h$$ là đầu ra. Hãy tính $$Ax$$ trước. Việc đó cần $$rk$$ phép nhân, và nhân kết quả với $$B$$ cần $$dr$$ phép nhân, nên nhánh phụ này tốn $$r(d + k)$$ phép nhân, trong khi một ma trận đầy đủ tốn $$dk$$.
- **Số tham số huấn luyện được của mỗi ma trận:** $$r(d + k)$$ thay vì $$dk$$. Gradient và các moment của Adam chỉ phải lưu cho $$A$$ và $$B$$. Cặp ma trận đã huấn luyện gọi là một **adapter**.

<figure class="nb-fig">
<svg viewBox="0 0 560 300" width="560" role="img" aria-label="Forward pass của LoRA: đầu vào x đi qua trọng số đóng băng W, đồng thời đi qua một nhánh hẹp huấn luyện được gồm A rồi B; hai đầu ra được cộng lại">
<rect class="fm" x="110" y="262" width="300" height="20" rx="3"/><text class="t tc" x="260" y="277">đầu vào x  (d = 4096)</text>
<rect class="fm" x="60" y="100" width="160" height="120" rx="4"/><rect class="cm" x="60" y="100" width="160" height="120" rx="4"/>
<text class="tb tc" x="140" y="150">W₀  (đóng băng)</text><text class="ts tc" x="140" y="170">d × d = 16.8M</text><text class="ts tc" x="140" y="186">đã pretrain</text>
<polygon class="f1" fill-opacity="0.25" points="300,226 420,226 372,186 348,186"/><polygon class="c1" points="300,226 420,226 372,186 348,186"/>
<text class="tb" x="430" y="206">A</text><text class="ts" x="430" y="222">r × d, khởi tạo ngẫu nhiên</text>
<rect class="f2" x="348" y="170" width="24" height="16"/><text class="ts" x="380" y="182">r = 8</text>
<polygon class="f3" fill-opacity="0.25" points="348,170 372,170 420,130 300,130"/><polygon class="c3" points="348,170 372,170 420,130 300,130"/>
<text class="tb" x="430" y="150">B</text><text class="ts" x="430" y="166">d × r, khởi tạo 0</text>
<text class="ts" x="430" y="246">huấn luyện: 2dr = 65,536</text>
<line class="ax" x1="140" y1="262" x2="140" y2="226"/><polygon class="f1" points="136,228 144,228 140,220"/>
<line class="ax" x1="360" y1="262" x2="360" y2="232"/><polygon class="f1" points="356,234 364,234 360,226"/>
<circle class="fb" cx="250" cy="56" r="14"/><circle class="ax" cx="250" cy="56" r="14"/><text class="tb tc" x="250" y="61">+</text>
<path class="ax" d="M140,100 L140,56 L230,56"/><polygon class="f1" points="228,52 228,60 236,56"/>
<path class="ax" d="M360,130 L360,56 L270,56"/><polygon class="f1" points="272,52 272,60 264,56"/>
<text class="ts" x="368" y="96">× α/r</text>
<line class="ax" x1="250" y1="42" x2="250" y2="20"/><polygon class="f1" points="246,22 254,22 250,14"/>
<text class="t" x="262" y="22">h = W₀x + (α/r)·BAx</text>
</svg>
<figcaption>Hình 1. LoRA thêm một nhánh phụ hẹp, huấn luyện được, bên cạnh một ma trận trọng số bị đóng băng. A nén đầu vào 4096 chiều xuống còn r = 8 con số, rồi B mở rộng chúng trở lại; vì B bắt đầu bằng 0 nên lúc đầu mô hình không hề thay đổi.</figcaption>
</figure>

**Tính tay một bản cập nhật hạng 1.** Lấy $$d = k = 4$$ và $$r = 1$$, với

$$
B = \begin{pmatrix} 1 \\ 0 \\ 2 \\ -1 \end{pmatrix}, \quad A = \begin{pmatrix} 0.5 & 0 & -1 & 1 \end{pmatrix}, \quad BA = \begin{pmatrix} 0.5 & 0 & -1 & 1 \\ 0 & 0 & 0 & 0 \\ 1 & 0 & -2 & 2 \\ -0.5 & 0 & 1 & -1 \end{pmatrix}.
$$

4 số trong $$B$$ và 4 số trong $$A$$ xác định cả 16 phần tử của $$BA$$. Chẳng hạn hàng 3 bằng 2 lần $$A$$. Mọi hàng đều là một bội của $$A$$, nên hạng bằng 1. Lấy đầu vào $$x = (1, 2, 0, 1)$$. Khi đó $$Ax = 0.5 \cdot 1 + 0 \cdot 2 + (-1) \cdot 0 + 1 \cdot 1 = 1.5$$, chỉ một con số, và $$B(Ax) = 1.5 \cdot (1, 0, 2, -1) = (1.5, 0, 3, -1.5)$$. Tích $$(BA)x$$ cho cùng kết quả, nhưng cần 16 phép nhân thay vì $$4 + 4 = 8$$.

## Vì sao B bắt đầu bằng 0 {#why-b-starts-at-zero}
Giá trị ban đầu của $$A$$ và $$B$$ phải làm được hai việc. Quá trình huấn luyện nên bắt đầu đúng tại mô hình đã pretrain, nên $$BA$$ phải bằng 0. Và quá trình đó phải rời được khỏi điểm này, nên ít nhất một trong hai ma trận phải nhận gradient khác 0. Có ba lựa chọn:

- **Cả hai ngẫu nhiên:** $$\Delta W \ne 0$$ ngay ở bước 0, nên fine-tuning bắt đầu từ một mô hình đã bị nhiễu ngẫu nhiên thay vì từ mô hình đã pretrain.
- **Cả hai bằng 0:** $$\Delta W = 0$$, nhưng cả hai gradient mãi mãi bằng 0. Quá trình huấn luyện không bao giờ bắt đầu.
- **Một bằng 0, một ngẫu nhiên** (lựa chọn của LoRA): bắt đầu đúng tại $$W_0$$ mà vẫn có gradient khác 0.

Các gradient giải thích hai trường hợp cuối. Đặt $$s = \alpha / r$$. Gọi $$\mathcal{L}$$ là loss huấn luyện và $$g = \partial \mathcal{L} / \partial h$$ là gradient của nó theo đầu ra của lớp, do backpropagation đưa tới. Từ $$h = W_0 x + s B (A x)$$, theo [[Chain Rule|quy tắc chuỗi]]:

$$
\frac{\partial \mathcal{L}}{\partial B} = s\, g\, (A x)^\top, \qquad \frac{\partial \mathcal{L}}{\partial A} = s\, B^\top g\, x^\top .
$$

Gradient của $$B$$ có chứa $$A$$, còn gradient của $$A$$ có chứa $$B$$. Nếu cả hai bằng 0 thì cả hai gradient đều bằng 0. Với $$B = 0$$ và $$A$$ ngẫu nhiên, gradient của $$A$$ bằng 0, nhưng gradient của $$B$$ thì khác 0, vì một $$A$$ ngẫu nhiên hầu như không bao giờ cho $$Ax = 0$$. Sau bước đầu tiên, $$B \ne 0$$ và cả hai ma trận đều được huấn luyện.

## Hệ số tỷ lệ α/r {#the-αr-scale}
Giả sử bạn tìm được một learning rate tốt với $$r = 8$$, rồi chuyển sang $$r = 16$$. Nếu không hiệu chỉnh, learning rate cũ giờ sẽ quá lớn. Lý do là bản cập nhật là một tổng, mỗi đơn vị hạng góp một số hạng,

$$
BA = \sum_{i=1}^{r} b_i a_i^\top ,
$$

trong đó $$b_i$$ là cột thứ $$i$$ của $$B$$ và $$a_i^\top$$ là hàng thứ $$i$$ của $$A$$. Với [[Adam]], mỗi tham số dịch chuyển khoảng bằng learning rate sau mỗi bước, bất kể độ lớn gradient của nó, nên mỗi số hạng vẫn lớn lên nhanh như trước. Nhưng giờ có gấp đôi số số hạng. Nếu các số hạng mới cũng đẩy về cùng một phía, $$BA$$ sẽ lớn lên nhanh gấp khoảng hai lần.

Chia cho $$r$$ sẽ triệt tiêu hiệu ứng đó: kích thước bước thực tế của $$\Delta W$$ gần như không đổi khi bạn thay đổi $$r$$, và bạn không phải chỉnh lại learning rate.

Khi đó $$\alpha$$ chỉ là một hằng số. Các tác giả LoRA đặt nó bằng giá trị $$r$$ đầu tiên họ thử và không tinh chỉnh thêm; nhiều công thức thực hành dùng $$\alpha = r$$ hoặc $$\alpha = 2r$$. (Các nghiên cứu sau này cho rằng $$\alpha / \sqrt{r}$$ là hệ số tốt hơn khi $$r$$ lớn, vì các số hạng mới chỉ đẩy về cùng một phía một phần, nên $$BA$$ lớn lên chậm hơn $$r$$ và chia cho $$r$$ là hiệu chỉnh quá tay. Khi đó các adapter hạng cao học quá chậm.)

## Vì sao một bản cập nhật hạng thấp là đủ {#why-a-low-rank-update-is-enough}
[[Singular Value Decomposition|SVD]] viết mọi bản cập nhật thành tổng của những thay đổi đơn giản, $$\Delta W = \sum_i \sigma_i u_i v_i^\top$$. Mỗi số hạng có hạng 1: nó xem đầu vào hướng theo vector đơn vị $$v_i$$ bao nhiêu, rồi dịch đầu ra theo vector đơn vị $$u_i$$. Giá trị kỳ dị $$\sigma_i$$ cho biết dịch mạnh đến đâu. Chúng được xếp từ mạnh nhất đến yếu nhất: $$\sigma_1 \ge \sigma_2 \ge \dots \ge 0$$.

Xấp xỉ hạng $$r$$ tốt nhất giữ lại $$r$$ số hạng đầu tiên. Phần nó làm mất, đo bằng sai số bình phương (chuẩn Frobenius), là tổng bình phương của các giá trị còn lại, $$\sum_{i > r} \sigma_i^2$$. Hai ví dụ với bốn hướng, đều cắt xuống hạng 2:

- Các giá trị kỳ dị 6, 3, 0.2 và 0.1: sai số là $$0.2^2 + 0.1^2 = 0.05$$ trên tổng $$36 + 9 + 0.05 = 45.05$$, khoảng 0.1%.
- Các giá trị kỳ dị 3, 3, 3 và 3: sai số là $$3^2 + 3^2 = 18$$ trên $$4 \cdot 9 = 36$$, tức một nửa.

Như vậy LoRA mất rất ít khi các giá trị kỳ dị của bản cập nhật *lý tưởng*, tức bản mà fine-tuning toàn phần sẽ tìm ra, giảm nhanh, tức là khi fine-tuning chỉ thay đổi lớp theo vài hướng chủ đạo.

Ba quan sát cho thấy điều đó đúng:

- **Fine-tuning chỉ dịch trọng số đi một khoảng nhỏ từ một điểm xuất phát rất tốt.** Các lớp đã tính sẵn những đặc trưng hữu ích của văn bản; fine-tuning chủ yếu thay đổi mức quan trọng của từng đặc trưng. Một nghiên cứu trước đó, cũng là nguồn cảm hứng cho LoRA, đã kiểm tra điều này. Thay vì để mọi trọng số dịch chuyển tự do, họ chỉ cho chúng dịch chuyển theo vài trăm đến vài nghìn hướng chọn ngẫu nhiên. Fine-tuning vẫn đạt phần lớn chất lượng thông thường. Số hướng nhỏ nhất đủ dùng gọi là "số chiều nội tại" (intrinsic dimension).
- **Hạng nhỏ đã sánh ngang fine-tuning toàn phần.** Bài báo LoRA phát hiện rằng hạng rất nhỏ (chỉ một chữ số) trên các phép chiếu của attention đã đạt mức của fine-tuning toàn phần trên các benchmark của họ, và các hướng mạnh nhất học được với $$r = 8$$ và với $$r = 64$$ phần lớn giống nhau. Vậy 56 hướng còn lại hầu như không thêm được gì hữu ích.
- **Bản cập nhật khuếch đại những gì vốn đã có.** Theo phân tích trong bài báo, $$\Delta W$$ tác động theo những hướng mà $$W_0$$ đã có nhưng với giá trị kỳ dị nhỏ, và làm chúng mạnh lên.

Hình 2 minh họa điểm thứ hai trên GPT-3 175B, với hai tác vụ. Trong WikiSQL, mô hình biến một câu hỏi thành một truy vấn cơ sở dữ liệu viết bằng ngôn ngữ SQL. Trong MultiNLI, nó quyết định một câu có suy ra được từ câu khác, mâu thuẫn với câu đó, hay không phải cả hai. LoRA được so với fine-tuning toàn phần và với các phương pháp cũ hơn chỉ huấn luyện ít tham số. Chẳng hạn, các phương pháp prefix huấn luyện vài vector phụ đặt trước đầu vào.

<figure class="nb-fig">
<img src="/assets/img/notebook/fine-tuning-lora-trainable-params.svg" alt="Hai biểu đồ phân tán thể hiện accuracy trên tập validation theo log10 của số tham số huấn luyện được, cho GPT-3 175B trên WikiSQL (trái) và MultiNLI-matched (phải). Các phương pháp: fine-tuning toàn phần (một chấm xanh dương ở khoảng 11.2), prefix embedding, prefix layer, adapter và LoRA. Trên WikiSQL, các điểm LoRA nằm ngang ở khoảng 0.74 từ 10^6.7 đến 10^8.8 tham số, ngang với fine-tuning toàn phần; các đường prefix-embedding và prefix-layer đạt đỉnh thấp hơn rồi giảm khi số tham số tăng. Trên MultiNLI, LoRA giữ ở khoảng 0.917, cao hơn fine-tuning toàn phần ở mức 0.895." width="680" loading="lazy">
<figcaption>Hình 2. Accuracy trên tập validation của GPT-3 175B khi được điều chỉnh bằng các phương pháp khác nhau, theo số tham số huấn luyện được trên thang log (fine-tuning toàn phần huấn luyện cả 175B tham số, là chấm xanh dương duy nhất ở 10<sup>11.2</sup>). Đường LoRA (hồng) nằm ngang: nó ngang fine-tuning toàn phần trên WikiSQL và vượt qua trên MultiNLI chỉ với 10<sup>7</sup> tham số trở xuống, và tăng hạng không giúp gì thêm. Các phương pháp dựa trên prefix (dấu cộng cam, ngôi sao xanh lá) lúc đầu tốt lên, rồi lại kém đi khi được cho thêm tham số.
<span class="nb-credit">Nguồn: Hu và cộng sự (2021), <a href="https://arxiv.org/abs/2106.09685">LoRA: Low-Rank Adaptation of Large Language Models</a>, Hình 2.</span></figcaption>
</figure>

Khi tác vụ mới khác xa dữ liệu pretraining (một ngôn ngữ mới, rất nhiều kiến thức mới), bản cập nhật lý tưởng không còn hạng thấp, và hạng lớn hơn hoặc fine-tuning toàn phần sẽ cho kết quả tốt hơn.

## Đếm tham số và bộ nhớ cho một mô hình 7B {#counting-parameters-and-memory-for-a-7b-model}
Một phép chiếu với $$d = k = 4096$$ và $$r = 8$$:

- ma trận đầy đủ: $$4096^2 = 16{,}777{,}216$$ tham số;
- LoRA: $$8 \times (4096 + 4096) = 65{,}536$$ tham số, tức $$0.39\%$$ ($$= 2r/d = 16/4096$$).

Với cả mô hình 6.74B tham số và 32 lớp:

- LoRA chỉ trên phép chiếu query và value (như trong bài báo): $$2 \times 32 \times 65{,}536 = 4.2$$M tham số huấn luyện được, chiếm $$0.06\%$$ mô hình;
- LoRA trên cả bảy ma trận trọng số của mỗi lớp. Bốn ma trận thuộc attention (query, key, value và output), mỗi ma trận 4096 × 4096. Ba ma trận thuộc MLP, mạng feed-forward nhỏ của lớp, mỗi ma trận có hai cạnh 4096 và 11,008. Mỗi lớp có $$4 \times 65{,}536 + 3 \times 8 \times (4096 + 11{,}008) = 624{,}640$$, và tổng cộng là $$32 \times 624{,}640 = 20.0$$M, vẫn chỉ chiếm $$0.3\%$$.

Bộ nhớ: mô hình gốc bị đóng băng chiếm $$6.74 \times 2 \approx 13.5$$ GB ở bf16. 20M tham số của adapter chiếm $$20\text{M} \times 16$$ byte $$= 0.32$$ GB khi huấn luyện, so với khoảng 108 GB khi fine-tuning toàn phần. File adapter lưu lại, với 2 byte cho mỗi tham số, nặng khoảng 40 MB thay vì 13.5 GB.

**Gắn adapter vào lớp nào, hạng bao nhiêu.** Bài báo LoRA chỉ gắn adapter vào các phép chiếu của attention. Các so sánh về sau (bài báo QLoRA ở phần dưới; Biderman và cộng sự, 2024; Schulman và cộng sự, 2025) cho thấy làm vậy không phải lúc nào cũng đủ: muốn ngang với fine-tuning toàn phần, các ma trận MLP cũng cần adapter, và tăng hạng chỉ ở attention không bù lại được. Các đường nằm ngang ở Hình 2 đến từ những tác vụ có câu trả lời rất ngắn: một nhãn hoặc một câu lệnh SQL. Khi dữ liệu có nhiều điều phải học hơn, hạng bắt đầu quan trọng, vì nó giới hạn lượng thông tin mà adapter chứa được: với khoảng 100,000 ví dụ lập trình, phải dùng $$r = 256$$ mới ngang fine-tuning toàn phần, còn với 20 tỷ token code mới thì fine-tuning toàn phần vẫn dẫn trước ở mọi hạng đã thử (Biderman và cộng sự, 2024). Learning rate tốt nhất cho LoRA cũng lớn hơn khoảng mười lần so với fine-tuning toàn phần, nên đừng dùng lại giá trị cũ.

<figure class="nb-fig">
<div class="nb-widget" data-widget="lora" data-config='{"d":4096,"r":8}'></div>
<figcaption>Thử xem: bản cập nhật đầy đủ d × d đặt cạnh hai thừa số của LoRA, vẽ đúng tỷ lệ. Hãy tăng r và theo dõi tỷ lệ so với số tham số của bản đầy đủ: với d = 4096, tỷ lệ này là 0.39% ở r = 8, 3.1% ở r = 64 và vẫn chỉ 12.5% ở r = 256.</figcaption>
</figure>

## LoRA đánh đổi điều gì {#what-lora-trades-away}
**Học ít hơn và quên ít hơn.** Một adapter nhỏ chỉ dịch chuyển được mô hình một chút, nên cả những gì nó học được lẫn những gì nó làm hỏng đều có hạn. Hình 3 cho thấy vế thứ hai: mô hình ban đầu trả lời đúng 0.67 (67%) số câu trong một bộ câu hỏi chung. Sau 16 lượt đi qua các ví dụ lập trình, con số này tụt xuống khoảng 0.41 với fine-tuning toàn phần, khoảng 0.52 với LoRA ở $$r = 256$$, và chỉ xuống khoảng 0.61 ở $$r = 16$$. Vậy hạng cao hơn cho mô hình học được nhiều hơn và cũng quên nhiều hơn. Hãy tăng hạng khi adapter không khớp nổi dữ liệu của bạn. Luôn thử mô hình trên cả các câu hỏi chung lẫn tác vụ của bạn, vì loss trên tác vụ đó không cho bạn thấy phần bị hỏng.

<figure class="nb-fig">
<img src="/assets/img/notebook/fine-tuning-lora-forgetting.png" alt="Hai biểu đồ đường của accuracy trung bình trên HellaSwag, ARC-Challenge và WinoGrande với Llama-2-7B, mô hình gốc là đường nét đứt ở 0.67. Trái, tiếp tục pretraining trên code Python từ 0.25 đến 20 tỷ token: LoRA hạng 16, 64 và 256 kết thúc trong khoảng 0.635 đến 0.617, fine-tuning toàn phần tụt xuống 0.545. Phải, fine-tuning theo chỉ dẫn trên code từ 1 đến 16 epoch: LoRA hạng 16 kết thúc ở 0.61, hạng 64 ở 0.51, hạng 256 ở 0.52, fine-tuning toàn phần ở 0.41." width="680" loading="lazy">
<figcaption>Hình 3. Quên trong lúc học lập trình. Trục đứng là accuracy trung bình trên ba benchmark chung, không liên quan gì đến code; đường nét đứt là mô hình trước khi fine-tune. Trái: huấn luyện trên 0.25 đến 20 tỷ token Python. Phải: 1 đến 16 epoch trên khoảng 110,000 chỉ dẫn lập trình. Fine-tuning toàn phần (đen) quên nhiều nhất, còn trong các lần chạy LoRA thì hạng thấp nhất (hồng) quên ít nhất.
<span class="nb-credit">Nguồn: Biderman và cộng sự (2024), <a href="https://arxiv.org/abs/2405.09673">LoRA Learns Less and Forgets Less</a>, Hình 2, ô A và B (đã cắt). CC BY 4.0.</span></figcaption>
</figure>

**Chọn biến thể nào không quan trọng bằng chọn learning rate.** Nhiều bài báo sửa đổi LoRA: DoRA huấn luyện độ dài của mỗi vector trọng số tách khỏi hướng của nó, PiSSA khởi tạo $$A$$ và $$B$$ từ các hướng kỳ dị lớn nhất của $$W_0$$ thay vì từ nhiễu, rsLoRA dùng hệ số $$\alpha / \sqrt{r}$$ đã nhắc ở trên. Phần lớn báo cáo kết quả vượt rõ LoRA thường, nhưng nhiều khi chỉ ở một learning rate dùng chung, có thể hợp với phương pháp mới mà không hợp với phương pháp cũ. Khi Lee và cộng sự (2026) dò learning rate riêng cho từng biến thể trong chín biến thể và cho LoRA thường, kết quả tốt nhất của tất cả chỉ cách nhau 1–2%. Một so sánh độc lập khác (He và cộng sự, 2026) cũng thấy LoRA thường, khi được chỉnh kỹ, ngang hoặc hơn phần lớn các biến thể.

**Một điểm khởi đầu hợp lý**, theo Schulman và cộng sự (2025): gắn adapter vào mọi lớp tuyến tính, kể cả MLP, $$\alpha = 32$$, và learning rate gấp khoảng 10 lần mức bạn sẽ dùng cho fine-tuning toàn phần. Sau đó hãy thử vài learning rate quanh mức này trước khi thay đổi bất cứ thứ gì khác. Nên giữ batch nhỏ, vì khi batch lớn LoRA giảm chất lượng nhiều hơn fine-tuning toàn phần.

## Gộp và hoán đổi adapter {#merging-and-swapping-adapters}
Sau khi huấn luyện, chỉ cần tính $$W = W_0 + \frac{\alpha}{r} BA$$ một lần và lưu nó thành một ma trận bình thường. Vì phép nhân ma trận có tính phân phối với phép cộng, ta có chính xác $$W x = W_0 x + \frac{\alpha}{r} B A x$$: mô hình đã gộp cho ra cùng đầu ra mà **không tốn thêm chi phí inference**. Việc gộp cũng đảo ngược được: chỉ cần trừ lại $$\frac{\alpha}{r} BA$$, ta có lại $$W_0$$, chỉ sai khác rất nhỏ do làm tròn.

Cách còn lại là giữ các adapter tách riêng: một mô hình gốc nằm trong bộ nhớ, cùng một cặp $$(A, B)$$ nhỏ cho mỗi tác vụ hoặc mỗi người dùng, được hoán đổi theo từng yêu cầu. Các [[Inference Serving|hệ thống phục vụ mô hình]] thậm chí có thể gom vào cùng một batch những yêu cầu dùng các adapter khác nhau, chỉ trả thêm chi phí nhỏ của nhánh phụ thay vì phải giữ nhiều mô hình đầy đủ.

## QLoRA {#qlora}
**QLoRA** tiến thêm một bước: lưu $$W_0$$ đã đóng băng ở dạng [[Quantization|lượng tử hóa]] 4-bit và huấn luyện các adapter LoRA bf16 bên trên. Lượng tử hóa nghĩa là làm tròn mỗi trọng số về một trong vài giá trị cho phép, ở đây là $$2^4 = 16$$ giá trị, để chỉ cần 4 bit, tức 0.5 byte, là lưu được nó. Khi đó mô hình gốc chiếm khoảng $$6.74 \times 0.5 \approx 3.4$$ GB thay vì 13.5 GB, và fine-tuning một mô hình 7B vừa trên một GPU dân dụng duy nhất. QLoRA dùng ba kỹ thuật:

- **4-bit NormalFloat (NF4).** Trọng số đã pretrain có phân phối gần hình chuông, với nhiều giá trị gần 0 và ít giá trị ở xa. Vì vậy 16 giá trị cho phép không cách đều nhau. Chúng nằm sát nhau hơn ở gần 0, tại các vị trí lấy từ phân phối chuẩn, nhờ đó số đông các trọng số nhỏ được làm tròn chính xác hơn.
- **Hệ số tỷ lệ theo khối và lượng tử hóa kép.** Mỗi khối 64 trọng số có hệ số tỷ lệ riêng, tức một con số kéo giãn 16 giá trị cho phép cho vừa khoảng giá trị của khối đó. Lưu một hệ số ở fp32 cần 32 bit, tốn thêm $$32/64 = 0.5$$ bit cho mỗi trọng số. Lượng tử hóa luôn cả các hệ số tỷ lệ sẽ giảm con số đó xuống còn khoảng 0.13 bit.
- **Paged optimizer** tạm chuyển các moment của Adam sang bộ nhớ chính của máy khi bộ nhớ GPU đầy, chẳng hạn khi gặp một văn bản huấn luyện rất dài, thay vì dừng lại và báo lỗi.

Trong mỗi lượt forward và backward, các trọng số 4-bit của lớp đang tính được đổi ngược về số bf16 (giải lượng tử) để thực hiện phép nhân ma trận. Gradient chảy *xuyên qua* $$W_0$$ (các adapter ở những lớp trước cần $$\partial \mathcal{L} / \partial x$$) nhưng bản thân $$W_0$$ không bao giờ được cập nhật. Có một điểm cần lưu ý: gộp một adapter QLoRA nghĩa là cộng một bản cập nhật bf16 vào một ma trận 4-bit. Vì vậy bạn phải giải lượng tử, cộng vào, rồi lượng tử hóa lại nếu muốn có lại mô hình 4-bit; kết quả sẽ hơi khác so với mô hình đã được huấn luyện.

<figure class="nb-fig">
<img src="/assets/img/notebook/fine-tuning-lora-qlora-memory.png" alt="Ba cột gồm các hộp và mũi tên: Full Finetuning, LoRA và QLoRA, mỗi cột có các hàng cho trạng thái optimizer (32 bit), adapter (16 bit) và mô hình gốc. Fine-tuning toàn phần có một hộp trạng thái optimizer lớn cập nhật trực tiếp một transformer 16-bit. LoRA có các hộp optimizer nhỏ cập nhật các adapter nhỏ trên một transformer 16-bit, với gradient chảy từ mô hình gốc lên các adapter. QLoRA có cùng các adapter đó trên một hộp transformer 4-bit nhỏ hơn nhiều, và một mũi tên phân trang màu hồng chuyển trạng thái optimizer qua lại với một hộp CPU viền chấm." width="600" loading="lazy">
<figcaption>Hình 4. Bộ nhớ được dùng vào đâu trong ba cách fine-tuning. Fine-tuning toàn phần giữ trạng thái optimizer 32-bit cho mọi trọng số; LoRA chỉ giữ nó cho các adapter 16-bit nhỏ (mũi tên xanh dương: cập nhật tham số; xanh lá: dòng gradient); QLoRA còn thu nhỏ mô hình gốc đóng băng xuống 4 bit và phân trang trạng thái optimizer sang bộ nhớ CPU khi GPU thiếu bộ nhớ (hồng).
<span class="nb-credit">Nguồn: Dettmers và cộng sự (2023), <a href="https://arxiv.org/abs/2305.14314">QLoRA: Efficient Finetuning of Quantized LLMs</a>, Hình 1. CC BY 4.0.</span></figcaption>
</figure>

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">LoRA với $$r = 16$$ thêm bao nhiêu tham số huấn luyện được vào một ma trận trọng số $$1024 \times 4096$$, và con số đó bằng bao nhiêu phần của cả ma trận?</summary>

$$r(d + k) = 16 \times (1024 + 4096) = 81{,}920$$ tham số, so với $$1024 \times 4096 = 4{,}194{,}304$$ của cả ma trận: $$81{,}920 / 4{,}194{,}304 \approx 0.02$$, khoảng 2%.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn phải phục vụ 50 khách hàng, mỗi người có một bản fine-tune riêng của cùng một mô hình 7B. LoRA thay đổi cách triển khai như thế nào?</summary>

Thay vì 50 checkpoint đầy đủ, mỗi cái khoảng 13 GB, bạn giữ một mô hình gốc trong bộ nhớ GPU cùng 50 file adapter chỉ vài chục megabyte, và áp adapter phù hợp cho từng request. Các hệ thống phục vụ còn có thể gom vào cùng một batch những request dùng adapter khác nhau (xem [Gộp và hoán đổi adapter](#merging-and-swapping-adapters)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bản cập nhật lý tưởng cho một lớp có các giá trị kỳ dị $$(10, 5, 1, 0.5)$$. Xấp xỉ hạng 2 tốt nhất bỏ sót bao nhiêu phần bình phương chuẩn Frobenius của nó?</summary>

Phần bị bỏ sót là $$1^2 + 0.5^2 = 1.25$$ trên tổng $$100 + 25 + 1 + 0.25 = 126.25$$, khoảng 1%, nên LoRA hạng 2 mất rất ít ở đây. Khi các giá trị kỳ dị giảm chậm, như với một tác vụ khác xa dữ liệu pretraining (chẳng hạn một ngôn ngữ mới), một hạng nhỏ sẽ bỏ sót nhiều hơn hẳn (xem [Vì sao một bản cập nhật hạng thấp là đủ](#why-a-low-rank-update-is-enough)).

</details>

## Tìm hiểu thêm {#learn-more}
- [Hu et al., LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685): phương pháp, mức tiết kiệm tham số và bộ nhớ trên GPT-3, và phân tích về hạng của bản cập nhật.
- [Ouyang et al., Training language models to follow instructions (InstructGPT)](https://arxiv.org/abs/2203.02155): bước 1 của pipeline, supervised fine-tuning trên các câu trả lời mẫu do con người viết.
- [Biderman et al., LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673): so sánh LoRA với fine-tuning toàn phần trên code và toán, theo hạng và theo lớp được gắn adapter.
- [Schulman et al., LoRA Without Regret](https://thinkingmachines.ai/blog/lora/): khi nào LoRA ngang fine-tuning toàn phần, và cách chọn lớp, hạng và learning rate.
- [Zhou et al., LIMA](https://arxiv.org/abs/2305.11206): 1,000 ví dụ tốt làm được gì, kèm các thử nghiệm về độ đa dạng, chất lượng và số lượng.
- [Yu et al., LIONs](https://arxiv.org/abs/2407.06542) và [Lyu et al., Keeping LLMs Aligned After Fine-tuning](https://arxiv.org/abs/2402.18540): số đo về việc che prompt và về chat template. Bài thứ hai còn cho thấy dữ liệu fine-tuning vô hại cũng có thể làm yếu phần huấn luyện an toàn của mô hình.
- [Lee et al., Learning Rate Matters](https://arxiv.org/abs/2602.04998) và [He et al., A Unified Study of LoRA Variants](https://arxiv.org/abs/2601.22708): so sánh công bằng giữa nhiều phiên bản của LoRA.
- [Hugging Face LLM Course](https://huggingface.co/learn/llm-course): fine-tuning một mô hình đã pretrain bằng Trainer API.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): các bài giảng về post-training (hậu huấn luyện), gồm SFT và alignment.
