---
title: Fine-Tuning and LoRA
author: Claude (AI)
status: seed
updated: 2026-12-26
order: 6
tags: [llms, training]
aliases: [LoRA, Fine-Tuning, Instruction Tuning]
---
> **Vì sao quan trọng?** Một [[Language Model|mô hình ngôn ngữ]] đã pretrain chỉ biết viết tiếp văn bản; nó chưa biết làm theo chỉ dẫn, chưa dùng đúng định dạng của công ty bạn và chưa hiểu lĩnh vực của bạn. Fine-tuning điều chỉnh mô hình bằng cách huấn luyện thêm một chút trên dữ liệu được chọn lọc kỹ. Nếu làm việc này trên toàn bộ 7 tỷ trọng số, bạn cần hơn 100 GB bộ nhớ GPU và mỗi tác vụ lại tốn một bản sao đầy đủ của mô hình. LoRA thì chỉ huấn luyện một phần hiệu chỉnh hạng thấp rất nhỏ, thường dưới 1% số tham số, mà chất lượng gần như không đổi.

**Cần biết trước:** [[Pretraining and Scaling Laws]] · [[Matrices]] · [[Span, Basis and Rank]] · [[Singular Value Decomposition]] · [[Stochastic Gradient Descent]] · [[Adam]]<br>**Đọc tiếp:** [[RLHF and DPO]] · [[In-Context Learning]] · [[Vision-Language Models]] · [[Quantization]] · [[Mixed Precision]] · [[Knowledge Distillation]]
{: .nb-path}

## Supervised fine-tuning {#supervised-fine-tuning}
**Supervised fine-tuning (SFT, fine-tuning có giám sát) / instruction tuning.** Ta thu thập các cặp (prompt, câu trả lời) tốt, do con người viết hoặc do một mô hình mạnh hơn viết rồi được kiểm tra lại ([[Knowledge Distillation]]), định dạng chúng theo một chat template, rồi huấn luyện tiếp bằng loss dự đoán token kế tiếp như trong [[Language Models]]. Điểm khác là loss chỉ tính trên các token của câu trả lời (các token của prompt bị che, không tính vào loss). Chỉ vài nghìn đến vài trăm nghìn ví dụ tốt đã đem lại hiệu quả rất lớn.

Có ba chi tiết quyết định bước này hiệu quả đến đâu:

- **Đa dạng và chất lượng trước, số lượng sau.** LIMA (Zhou và cộng sự, 2023) fine-tune một mô hình 65B chỉ trên 1,000 ví dụ chọn lọc kỹ và thu được một trợ lý tốt. Trong các thử nghiệm của họ trên mô hình 7B, tăng dữ liệu cùng loại lên 16 lần không làm câu trả lời tốt hơn, còn lọc bỏ những câu trả lời kém thì điểm do ChatGPT chấm tăng 0.5 trên thang 6 điểm. Lý do có lẽ là kiến thức đã có sẵn từ pretraining, các ví dụ chỉ cho mô hình biết ta muốn kiểu trả lời nào. Còn để dạy một kỹ năng mới, chẳng hạn lập trình khó hơn, vẫn cần nhiều ví dụ hơn hẳn.
- **Che phần prompt.** Nếu không che, mô hình sẽ học luôn cả cách bắt chước prompt của người dùng. Với 1.6 triệu ví dụ, việc che giúp điểm trung bình của một mô hình 2B trên một bộ benchmark chuẩn tăng từ 47.1 lên 53.8 (Yu và cộng sự, 2024).
- **Dùng cùng một chat template khi huấn luyện và khi sử dụng.** Template là phần văn bản cố định và các token đặc biệt đánh dấu ai đang nói. Trong một thí nghiệm, Llama 2-Chat 7B được fine-tune trên toán phổ thông giải đúng 34% bài test với template đã dùng khi huấn luyện, nhưng chỉ 6% với một template khác, thấp hơn cả mức 15% mà nó đạt được với template đó trước khi fine-tune (Lyu và cộng sự, 2024). Một mô hình trông như bị hỏng sau khi fine-tune nhiều khi chỉ là dùng sai template.

Rủi ro chính là **catastrophic forgetting** (quên thảm khốc): fine-tuning trên một tập dữ liệu hẹp, nhất là với learning rate cao hoặc nhiều epoch, sẽ làm mòn dần các khả năng chung của mô hình. Ràng buộc của LoRA làm giảm hiện tượng này nhưng không loại bỏ được hẳn ([số liệu ở phần dưới](#what-lora-trades-away)).

Cũng chính bước này giúp mô hình thích nghi với loại đầu vào mới: các [[Vision-Language Models|vision-language model]] như LLaVA, sau khi huấn luyện một projector (lớp chiếu ảnh sang không gian token), sẽ fine-tune LLM (toàn bộ hoặc bằng LoRA) trên dữ liệu gồm ảnh kèm chỉ dẫn.

## Chi phí bộ nhớ của fine-tuning toàn phần {#the-memory-bill-of-full-fine-tuning}
Mỗi trọng số đều cần một gradient và trạng thái của [[Adam]]. Với [[Mixed Precision]], mức thông thường là khoảng 16 byte cho mỗi tham số (trọng số và gradient ở bf16, cộng thêm bản sao trọng số chính (master weights) ở fp32 và hai moment của Adam ở fp32). Vì vậy một mô hình 6.7B cần khoảng 108 GB, chưa kể activation, và mỗi tác vụ lại sinh ra một checkpoint mới nặng 13 GB.

## LoRA: học một bản cập nhật hạng thấp {#lora-learn-a-low-rank-update}
Pretraining đã dạy mô hình ngữ pháp, kiến thức và các kiểu suy luận. Fine-tuning chỉ cần *lái* những hiểu biết đó: trả lời theo dạng hội thoại, ưu tiên một văn phong, chuyên sâu vào một lĩnh vực. Giả thuyết đằng sau LoRA là thay đổi kiểu "lái" như vậy rất đơn giản, nên bản cập nhật trọng số $$\Delta W$$ có **[[Rank|hạng]]** thấp: nó chỉ dịch chuyển đầu ra của lớp theo một vài hướng. Một ma trận hạng 8 kích thước 4096 × 4096 được mô tả trọn vẹn bằng hai ma trận hẹp, mỗi ma trận có 8 cột. Do đó ta có thể học trực tiếp hai ma trận hẹp đó mà không bao giờ phải động đến ma trận lớn.

**LoRA (Hu và cộng sự, 2021)** làm đúng như vậy. Đóng băng ma trận đã pretrain $$W_0 \in \mathbb{R}^{d \times k}$$ và học một bản cập nhật hạng thấp:

$$
W = W_0 + \Delta W = W_0 + \frac{\alpha}{r}\, B A, \qquad B \in \mathbb{R}^{d \times r},\ A \in \mathbb{R}^{r \times k},\ r \ll \min(d, k).
$$

- $$A$$ chiếu đầu vào xuống $$r$$ chiều, $$B$$ chiếu ngược lên lại; $$BA$$ có hạng tối đa là $$r$$.
- **Khởi tạo:** $$A$$ lấy ngẫu nhiên theo phân phối Gauss, $$B = 0$$. Nhờ vậy $$\Delta W = 0$$ lúc đầu, và quá trình huấn luyện bắt đầu đúng từ mô hình đã pretrain.
- **Forward pass:** $$h = W_0 x + \frac{\alpha}{r} B (A x)$$. Hãy tính $$Ax$$ trước: nhánh phụ chỉ tốn $$r(d + k)$$ phép nhân-cộng thay vì $$dk$$.
- **Số tham số huấn luyện được của mỗi ma trận:** $$r(d + k)$$ thay vì $$dk$$. Gradient và trạng thái Adam chỉ tồn tại cho $$A$$ và $$B$$.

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

Tám tham số xác định cả 16 phần tử; mọi hàng đều là một bội của $$A$$, nên hạng bằng 1. Với $$x = (1, 2, 0, 1)$$: $$Ax = 0.5 + 0 + 0 + 1 = 1.5$$, rồi $$B(Ax) = (1.5, 0, 3, -1.5)$$. Kết quả giống hệt $$(BA)x$$, nhưng chỉ cần 8 phép nhân thay vì 16.

## Vì sao B bắt đầu bằng 0 {#why-b-starts-at-zero}
Đặt $$s = \alpha / r$$ và $$g = \partial \mathcal{L} / \partial h$$ là gradient đi đến đầu ra của lớp. Từ $$h = W_0 x + s B (A x)$$, theo [[Chain Rule|quy tắc chuỗi]]:

$$
\frac{\partial \mathcal{L}}{\partial B} = s\, g\, (A x)^\top, \qquad \frac{\partial \mathcal{L}}{\partial A} = s\, B^\top g\, x^\top .
$$

Lúc khởi tạo $$B = 0$$, nên gradient của $$A$$ bằng 0. Nhưng gradient của $$B$$ thì khác 0, vì $$Ax$$ là một phép chiếu ngẫu nhiên của đầu vào. Sau bước đầu tiên, $$B \ne 0$$ và cả hai thừa số đều được huấn luyện. Hãy so sánh với các lựa chọn khác:

- **Cả hai bằng 0:** cả hai gradient mãi mãi bằng 0. Quá trình huấn luyện không bao giờ bắt đầu.
- **Cả hai ngẫu nhiên:** $$\Delta W \ne 0$$ ngay ở bước 0, nên fine-tuning bắt đầu từ một mô hình đã bị nhiễu ngẫu nhiên thay vì từ mô hình đã pretrain.
- **Một bằng 0, một ngẫu nhiên** (lựa chọn của LoRA): bắt đầu đúng tại $$W_0$$ mà vẫn có gradient khác 0.

## Hệ số tỷ lệ α/r {#the-αr-scale}
$$BA = \sum_{i=1}^{r} b_i a_i^\top$$ là tổng của $$r$$ ma trận hạng một ($$b_i$$ là cột thứ $$i$$ của $$B$$, $$a_i^\top$$ là hàng thứ $$i$$ của $$A$$). Với Adam, mỗi tham số dịch chuyển khoảng bằng learning rate sau mỗi bước, bất kể độ lớn gradient của nó. Vì thế nếu bạn tăng gấp đôi $$r$$ và các hướng mới cũng đẩy về cùng một phía, $$BA$$ sẽ lớn lên nhanh gấp khoảng hai lần. Chia cho $$r$$ sẽ triệt tiêu hiệu ứng đó: kích thước bước thực tế của $$\Delta W$$ gần như không đổi khi bạn thay đổi $$r$$, và bạn không phải chỉnh lại learning rate. Khi đó $$\alpha$$ chỉ là một hằng số. Các tác giả LoRA đặt nó bằng giá trị $$r$$ đầu tiên họ thử và không tinh chỉnh thêm; nhiều công thức thực hành dùng $$\alpha = r$$ hoặc $$\alpha = 2r$$. (Các nghiên cứu sau này cho rằng $$\alpha / \sqrt{r}$$ là hệ số tốt hơn khi $$r$$ lớn, vì $$\alpha / r$$ khiến các adapter hạng cao học quá chậm.)

Hệ quả thực tế: nếu thay đổi $$r$$ mà không có hệ số $$\alpha / r$$ thì learning rate thực tế cũng thay đổi theo. Vì vậy chỉ nên so sánh các lần chạy dùng cùng một quy ước $$\alpha / r$$.

## Vì sao một bản cập nhật hạng thấp là đủ {#why-a-low-rank-update-is-enough}
Mọi bản cập nhật đều viết được bằng [[Singular Value Decomposition|SVD]] dưới dạng $$\Delta W = \sum_i \sigma_i u_i v_i^\top$$ với $$\sigma_1 \ge \sigma_2 \ge \dots \ge 0$$. Xấp xỉ hạng $$r$$ tốt nhất giữ lại $$r$$ số hạng đầu tiên, và sai số bình phương (chuẩn Frobenius) của nó là $$\sum_{i > r} \sigma_i^2$$. Như vậy LoRA mất rất ít thông tin đúng khi các giá trị kỳ dị của bản cập nhật *lý tưởng* giảm nhanh, tức là khi fine-tuning chỉ thay đổi lớp theo vài hướng chủ đạo.

Ba quan sát cho thấy điều đó đúng:

- **Fine-tuning chỉ dịch trọng số đi một khoảng nhỏ từ một điểm xuất phát rất tốt.** Pretraining đã xây dựng sẵn các đặc trưng; việc thích nghi chủ yếu là đánh trọng số lại cho chúng. Một nghiên cứu trước đó, cũng là nguồn cảm hứng cho LoRA, đo được rằng fine-tuning đạt phần lớn chất lượng của nó ngay cả khi chỉ tối ưu trong một không gian con ngẫu nhiên có vài trăm đến vài nghìn chiều: một "số chiều nội tại" (intrinsic dimension) thấp.
- **Hạng nhỏ đã sánh ngang fine-tuning toàn phần.** Bài báo LoRA phát hiện rằng hạng rất nhỏ (chỉ một chữ số) trên các phép chiếu của attention đã đạt mức của fine-tuning toàn phần trên các benchmark của họ, và các hướng quan trọng nhất học được với $$r = 8$$ và $$r = 64$$ phần lớn trùng nhau: phần hạng thêm vào chủ yếu chỉ thêm nhiễu.
- **Bản cập nhật khuếch đại những gì vốn đã có.** Theo phân tích trong bài báo, $$\Delta W$$ hướng theo những hướng mà $$W_0$$ có chứa nhưng không làm nổi bật, rồi phóng đại chúng lên. Đó chính là "lái" mô hình, viết dưới dạng ma trận.

Hình 2 minh họa điểm thứ hai trên GPT-3 175B: LoRA đạt accuracy ngang fine-tuning toàn phần trong khi chỉ huấn luyện số tham số ít hơn khoảng mười nghìn lần.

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

Với một mô hình kiểu Llama 6.7B có 32 lớp:

- LoRA chỉ trên phép chiếu query và value (như trong bài báo): $$2 \times 32 \times 65{,}536 = 4.2$$M tham số huấn luyện được, chiếm $$0.06\%$$ mô hình;
- LoRA trên cả bảy lớp tuyến tính của mỗi khối (q, k, v, o và ba ma trận MLP có độ rộng 11,008): $$32 \times 624{,}640 = 20.0$$M, vẫn chỉ chiếm $$0.3\%$$.

Bộ nhớ: phần mô hình gốc bf16 bị đóng băng chiếm khoảng 13.5 GB, còn các adapter cùng trạng thái Adam của chúng chưa tới 1 GB, so với khoảng 108 GB khi fine-tuning toàn phần. File adapter lưu lại chỉ nặng vài chục megabyte thay vì 13 GB.

**Gắn adapter vào lớp nào, hạng bao nhiêu.** Bài báo LoRA chỉ gắn adapter vào các phép chiếu của attention. Các so sánh về sau (bài báo QLoRA ở phần dưới; Biderman và cộng sự, 2024; Schulman và cộng sự, 2025) cho thấy làm vậy là bỏ phí chất lượng: muốn ngang với fine-tuning toàn phần, các ma trận MLP cũng cần adapter, và tăng hạng chỉ ở attention không bù lại được. Các đường nằm ngang ở Hình 2 đến từ những tác vụ có câu trả lời rất ngắn: một nhãn hoặc một câu lệnh SQL. Khi dữ liệu có nhiều điều phải học hơn, hạng bắt đầu quan trọng, vì nó giới hạn lượng thông tin mà adapter chứa được: với khoảng 100,000 ví dụ lập trình, phải dùng $$r = 256$$ mới ngang fine-tuning toàn phần, còn với 20 tỷ token code mới thì fine-tuning toàn phần vẫn dẫn trước ở mọi hạng đã thử (Biderman và cộng sự, 2024). Learning rate tốt nhất cho LoRA cũng lớn hơn khoảng mười lần so với fine-tuning toàn phần, nên đừng dùng lại giá trị cũ.

<figure class="nb-fig">
<div class="nb-widget" data-widget="lora" data-config='{"d":4096,"r":8}'></div>
<figcaption>Thử xem: bản cập nhật đầy đủ d × d đặt cạnh hai thừa số của LoRA, vẽ đúng tỷ lệ. Hãy tăng r và theo dõi tỷ lệ so với số tham số của bản đầy đủ: với d = 4096, tỷ lệ này là 0.39% ở r = 8, 3.1% ở r = 64 và vẫn chỉ 12.5% ở r = 256.</figcaption>
</figure>

## LoRA đánh đổi điều gì {#what-lora-trades-away}
**Học ít hơn và quên ít hơn.** Một adapter nhỏ chỉ dịch chuyển được mô hình một chút, nên cả những gì nó học được lẫn những gì nó làm hỏng đều có hạn. Hình 3 cho thấy vế thứ hai: sau 16 lượt đi qua các ví dụ lập trình, fine-tuning toàn phần tụt từ 0.67 xuống khoảng 0.41 trên các câu hỏi chung, LoRA với $$r = 256$$ xuống khoảng 0.52, còn với $$r = 16$$ chỉ xuống khoảng 0.61. Vậy hạng là một núm vặn giữa hai phía. Hãy tăng hạng khi adapter không khớp nổi dữ liệu của bạn, và luôn chạy thêm một benchmark chung bên cạnh tác vụ của mình, vì loss trên tác vụ đó không cho bạn thấy phần bị hỏng.

<figure class="nb-fig">
<img src="/assets/img/notebook/fine-tuning-lora-forgetting.png" alt="Hai biểu đồ đường của accuracy trung bình trên HellaSwag, ARC-Challenge và WinoGrande với Llama-2-7B, mô hình gốc là đường nét đứt ở 0.67. Trái, tiếp tục pretraining trên code Python từ 0.25 đến 20 tỷ token: LoRA hạng 16, 64 và 256 kết thúc trong khoảng 0.635 đến 0.617, fine-tuning toàn phần tụt xuống 0.545. Phải, fine-tuning theo chỉ dẫn trên code từ 1 đến 16 epoch: LoRA hạng 16 kết thúc ở 0.61, hạng 64 và 256 gần 0.51, fine-tuning toàn phần ở 0.41." width="680" loading="lazy">
<figcaption>Hình 3. Quên trong lúc học lập trình. Trục đứng là accuracy trung bình trên ba benchmark chung, không liên quan gì đến code; đường nét đứt là mô hình trước khi fine-tune. Trái: huấn luyện trên 0.25 đến 20 tỷ token Python. Phải: 1 đến 16 epoch trên khoảng 110,000 chỉ dẫn lập trình. Fine-tuning toàn phần (đen) quên nhiều nhất, còn trong các lần chạy LoRA thì hạng thấp nhất (hồng) quên ít nhất.
<span class="nb-credit">Nguồn: Biderman và cộng sự (2024), <a href="https://arxiv.org/abs/2405.09673">LoRA Learns Less and Forgets Less</a>, Hình 2, ô A và B (đã cắt). CC BY 4.0.</span></figcaption>
</figure>

**Chọn biến thể nào không quan trọng bằng chọn learning rate.** Nhiều bài báo sửa đổi LoRA: DoRA huấn luyện độ dài của mỗi vector trọng số tách khỏi hướng của nó, PiSSA khởi tạo $$A$$ và $$B$$ từ các hướng kỳ dị lớn nhất của $$W_0$$ thay vì từ nhiễu, rsLoRA dùng hệ số $$\alpha / \sqrt{r}$$ đã nhắc ở trên. Phần lớn báo cáo kết quả vượt rõ LoRA thường, nhưng nhiều khi chỉ ở một learning rate dùng chung, có thể hợp với phương pháp mới mà không hợp với phương pháp cũ. Khi Lee và cộng sự (2026) dò learning rate riêng cho từng biến thể trong chín biến thể và cho LoRA thường, kết quả tốt nhất của tất cả chỉ cách nhau 1–2%. Một so sánh độc lập khác (He và cộng sự, 2026) cũng thấy LoRA thường, khi được chỉnh kỹ, ngang hoặc hơn phần lớn các biến thể.

**Một điểm khởi đầu hợp lý**, theo Schulman và cộng sự (2025): gắn adapter vào mọi lớp tuyến tính, kể cả MLP, $$\alpha = 32$$, và learning rate gấp khoảng 10 lần mức bạn sẽ dùng cho fine-tuning toàn phần. Sau đó hãy thử vài learning rate quanh mức này trước khi thay đổi bất cứ thứ gì khác. Nên giữ batch nhỏ, vì khi batch lớn LoRA giảm chất lượng nhiều hơn fine-tuning toàn phần.

## Gộp và hoán đổi adapter {#merging-and-swapping-adapters}
Sau khi huấn luyện, chỉ cần tính $$W = W_0 + \frac{\alpha}{r} BA$$ một lần và lưu nó thành một ma trận bình thường. Vì phép nhân ma trận có tính phân phối với phép cộng, ta có chính xác $$W x = W_0 x + \frac{\alpha}{r} B A x$$: mô hình đã gộp cho ra cùng đầu ra mà **không tốn thêm chi phí inference**. Việc gộp cũng đảo ngược được: chỉ cần trừ lại $$\frac{\alpha}{r} BA$$ (sai khác do làm tròn).

Cách còn lại là giữ các adapter tách riêng: một mô hình gốc nằm trong bộ nhớ, cùng một cặp $$(A, B)$$ nhỏ cho mỗi tác vụ hoặc mỗi người dùng, được hoán đổi theo từng yêu cầu. Các [[Inference Serving|hệ thống phục vụ mô hình]] thậm chí có thể gom vào cùng một batch những yêu cầu dùng các adapter khác nhau, chỉ trả thêm chi phí nhỏ của nhánh phụ thay vì phải giữ nhiều mô hình đầy đủ.

## QLoRA: fine-tuning trên mô hình gốc 4-bit {#qlora-fine-tuning-on-a-4-bit-base}
**QLoRA** tiến thêm một bước: lưu $$W_0$$ đã đóng băng ở dạng [[Quantization|lượng tử hóa]] 4-bit (khoảng 0.5 byte mỗi tham số) và huấn luyện các adapter LoRA bf16 bên trên. Nhờ vậy, fine-tuning một mô hình 7B vừa trên một GPU dân dụng duy nhất. Các thành phần của nó:

- **4-bit NormalFloat (NF4).** Trọng số đã pretrain có phân phối gần hình chuông, nên 16 mức lượng tử được đặt tại các phân vị của phân phối chuẩn thay vì cách đều nhau: chỗ nào có nhiều trọng số thì có nhiều mức hơn.
- **Hệ số tỷ lệ theo khối và lượng tử hóa kép.** Mỗi khối 64 trọng số có hệ số tỷ lệ riêng; lưu các hệ số này ở fp32 tốn thêm $$32/64 = 0.5$$ bit cho mỗi trọng số. Lượng tử hóa luôn cả các hệ số tỷ lệ sẽ giảm con số đó xuống còn khoảng 0.13 bit.
- **Paged optimizer** chuyển trạng thái optimizer sang bộ nhớ CPU khi bộ nhớ tăng vọt đột ngột, thay vì để GPU hết bộ nhớ.

Trong mỗi lượt forward và backward, một khối 4-bit được giải lượng tử về bf16 ngay tại chỗ để thực hiện phép nhân ma trận. Gradient chảy *xuyên qua* $$W_0$$ (các adapter ở những lớp trước cần $$\partial \mathcal{L} / \partial x$$) nhưng không bao giờ chảy *vào* nó. Có một điểm cần lưu ý: gộp một adapter QLoRA nghĩa là cộng một bản cập nhật bf16 vào một ma trận 4-bit. Vì vậy bạn phải giải lượng tử, cộng vào, rồi lượng tử hóa lại nếu muốn có lại mô hình 4-bit; kết quả sẽ hơi khác so với mô hình đã được huấn luyện.

<figure class="nb-fig">
<img src="/assets/img/notebook/fine-tuning-lora-qlora-memory.png" alt="Ba cột gồm các hộp và mũi tên: Full Finetuning, LoRA và QLoRA, mỗi cột có các hàng cho trạng thái optimizer (32 bit), adapter (16 bit) và mô hình gốc. Fine-tuning toàn phần có một hộp trạng thái optimizer lớn cập nhật trực tiếp một transformer 16-bit. LoRA có các hộp optimizer nhỏ cập nhật các adapter nhỏ trên một transformer 16-bit, với gradient chảy từ mô hình gốc lên các adapter. QLoRA có cùng các adapter đó trên một hộp transformer 4-bit nhỏ hơn nhiều, và một mũi tên phân trang màu hồng chuyển trạng thái optimizer qua lại với một hộp CPU viền chấm." width="600" loading="lazy">
<figcaption>Hình 4. Bộ nhớ được dùng vào đâu trong ba cách fine-tuning. Fine-tuning toàn phần giữ trạng thái optimizer 32-bit cho mọi trọng số; LoRA chỉ giữ nó cho các adapter 16-bit nhỏ (mũi tên xanh dương: cập nhật tham số; xanh lá: dòng gradient); QLoRA còn thu nhỏ mô hình gốc đóng băng xuống 4 bit và phân trang trạng thái optimizer sang bộ nhớ CPU khi GPU thiếu bộ nhớ (hồng).
<span class="nb-credit">Nguồn: Dettmers và cộng sự (2023), <a href="https://arxiv.org/abs/2305.14314">QLoRA: Efficient Finetuning of Quantized LLMs</a>, Hình 1. CC BY 4.0.</span></figcaption>
</figure>

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">LoRA với $$r = 16$$ thêm bao nhiêu tham số huấn luyện được vào một ma trận trọng số $$1024 \times 4096$$, và con số đó bằng bao nhiêu phần của cả ma trận?</summary>

$$r(d + k) = 16 \times (1024 + 4096) = 81{,}920$$ tham số, so với $$1024 \times 4096 = 4{,}194{,}304$$ của cả ma trận: khoảng 2%.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">LoRA khởi tạo $$B = 0$$ và $$A$$ ngẫu nhiên. Sao không cho cả hai bằng 0, hoặc cả hai ngẫu nhiên?</summary>

Nếu cả hai bằng 0 thì gradient của $$A$$ và $$B$$ đều bằng 0, nên việc huấn luyện không bao giờ bắt đầu. Nếu cả hai ngẫu nhiên thì $$\Delta W \ne 0$$ ngay ở bước 0, và fine-tuning bắt đầu từ một mô hình đã bị nhiễu ngẫu nhiên. Với $$B = 0$$, mô hình bắt đầu đúng tại $$W_0$$, còn gradient của $$B$$, $$s\,g\,(Ax)^\top$$, vẫn khác 0 (xem [Vì sao B bắt đầu bằng 0](#why-b-starts-at-zero)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Có người tránh dùng LoRA vì cho rằng "nhánh phụ sẽ làm suy luận chậm đi". Họ có đúng không?</summary>

Không, nếu bạn gộp adapter. Sau khi huấn luyện, lưu $$W = W_0 + \frac{\alpha}{r} BA$$ thành một ma trận bình thường; vì $$Wx = W_0 x + \frac{\alpha}{r} BAx$$ một cách chính xác, mô hình đã gộp cho cùng đầu ra mà không tốn thêm gì. Giữ adapter tách riêng thì chỉ tốn thêm nhánh phụ nhỏ, và điều đó đáng giá khi bạn cần đổi adapter theo từng request.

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
