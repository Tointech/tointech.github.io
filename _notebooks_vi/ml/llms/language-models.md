---
title: Language Models
subtitle: "Mô hình ngôn ngữ"
updated: 2026-12-27
order: 1
tags: [llms, nlp]
aliases: [Language Model, Next-Token Prediction, Perplexity]
---

> **Vì sao quan trọng?** Một mô hình ngôn ngữ gán một xác suất cho mọi đoạn văn bản có thể có, và nó làm điều đó bằng cách trả lời đi trả lời lại một câu hỏi duy nhất: *tiếp theo là gì?* Chỉ cần huấn luyện bằng cross-entropy trên token kế tiếp với đủ nhiều văn bản, mục tiêu duy nhất ấy đã cho ta tính năng gợi ý tự động, dịch máy, sinh code và các trợ lý chat. Mọi bài khác trong chương này đều nói về cách huấn luyện, định hình hoặc sử dụng một mô hình như vậy.

**Cần biết trước:** [[Random Variables and Distributions]] · [[Maximum Likelihood Estimation]] · [[Cross-Entropy and KL Divergence]] · [[Softmax]] · [[Embeddings]] · [[RNN]] · [[Transformer]]<br>**Đọc tiếp:** [[Tokenization]] · [[Pretraining and Scaling Laws]] · [[Decoding and Sampling]] · [[Fine-Tuning and LoRA]] · [[RLHF and DPO]] · [[KV Cache]]
{: .nb-path}

## Trò chơi đoán chữ {#the-guessing-game}

Hãy che phần cuối của một câu và đoán từ tiếp theo: "the cat sat on the ..." (con mèo ngồi trên ...). Bạn sẽ không khẳng định chắc chắn một từ duy nhất; bạn sẽ chia niềm tin của mình cho *mat* (tấm thảm), *floor* (sàn nhà), *sofa*, ... Một mô hình ngôn ngữ làm đúng như vậy, tại mọi vị trí trong mọi tài liệu nó đọc, và nó được chấm điểm dựa trên lượng xác suất nó đã dành cho từ thực sự xuất hiện tiếp theo.

Vì sao chỉ chừng đó là đủ? Vì xác suất của cả một đoạn văn bản tách được thành tích của những lần đoán từ kế tiếp này. Vì vậy, một mô hình chơi giỏi trò đoán chữ tự động trở thành một mô hình của văn bản, và nó có thể *viết* văn bản bằng cách tự chơi trò này với chính mình, mỗi lần một token.

## Văn bản là một chuỗi các dự đoán token kế tiếp {#text-as-a-chain-of-next-token-predictions}

Văn bản là một dãy token $$x_1, \dots, x_T$$ lấy từ một bộ từ vựng kích thước $$V$$ (xem [[Tokenization]]). Theo **quy tắc chuỗi của xác suất**, mọi phân phối đồng thời đều viết được chính xác dưới dạng

$$
p(x_1, \dots, x_T) = p(x_1)\, p(x_2 \mid x_1)\, p(x_3 \mid x_1, x_2) \cdots = \prod_{t=1}^{T} p(x_t \mid x_{<t}) .
$$

Ở đây không có giả định nào cả: đây chỉ là định nghĩa xác suất có điều kiện áp dụng $$T - 1$$ lần. Toàn bộ việc mô hình hóa nằm ở cách ta tính từng thừa số. Mô hình *n-gram* cắt bớt lịch sử, chỉ giữ $$n - 1$$ token cuối rồi đếm; một [[RNN]] nén lịch sử vào một trạng thái ẩn; một [[Transformer]] chỉ có decoder thì nhìn toàn bộ tiền tố bằng [[Attention]] nhân quả (causal).

## Từ một tiền tố đến một phân phối {#from-a-prefix-to-a-distribution}

Tại vị trí $$t$$, mạng biến tiền tố thành một vector $$h_t \in \mathbb{R}^d$$, nhân với một ma trận đầu ra để được một logit cho mỗi mục trong bộ từ vựng, rồi áp dụng [[Softmax]]:

$$
p_\theta(x_t = v \mid x_{<t}) = \operatorname{softmax}(W_{\text{out}}\, h_t)_v , \qquad W_{\text{out}} \in \mathbb{R}^{V \times d}.
$$

<figure class="nb-fig">
<div class="nb-widget" data-widget="softmax" data-config='{"labels":["mat","floor","sofa","roof"],"logits":[2.5,1.6,1.2,-0.5],"temperature":1}'></div>
<figcaption>Thử xem: bước cuối cùng của một mô hình ngôn ngữ với tiền tố “the cat sat on the”, thu gọn còn bốn token ứng viên. Mạng chỉ xuất ra các logit; softmax biến chúng thành một phân phối. Nếu token kế tiếp đúng là “mat”, loss huấn luyện tại vị trí này là −log p(mat): tăng logit của nó thì loss giảm, nhưng chỉ bằng cách lấy bớt xác suất của các token khác. (Hãy giữ T = 1 ở đây; temperature là chuyện của bước giải mã.)</figcaption>
</figure>

**Gradient làm gì.** Đặt $$z = W_{\text{out}} h_t$$ là các logit và $$\ell_t = -\log p_\theta(x_t \mid x_{<t})$$ là loss tại một vị trí. Softmax và cross-entropy kết hợp lại cho gradient đơn giản nhất có thể (xem cách tính trong [[Softmax]]):

$$
\frac{\partial \ell_t}{\partial z_v} = p_\theta(v \mid x_{<t}) - \mathbb{1}[v = x_t] .
$$

Logit của token đúng được đẩy lên một lượng $$1 - p$$, còn mọi logit khác bị đẩy xuống đúng bằng xác suất mà nó nhận được. Ở trạng thái ban đầu của widget, các xác suất là 0.578 (mat), 0.235 (floor), 0.158 (sofa) và 0.029 (roof); nếu "mat" là đúng, logit của nó được đẩy lên 0.422, "floor" bị đẩy xuống 0.235, và cứ thế. Một dự đoán đúng và tự tin ($$p \to 1$$) tạo ra gradient gần như bằng 0; một dự đoán sai mà tự tin tạo ra gradient lớn nhất.

## Hàm mất mát: cross-entropy trên token kế tiếp {#the-loss-next-token-cross-entropy}

Huấn luyện là cực đại hóa log-likelihood của dữ liệu ([[Maximum Likelihood Estimation]]), tức là cực tiểu hóa trung bình của log-xác suất âm của từng token kế tiếp đúng:

$$
\mathcal{L}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t}) .
$$

Đây là [[Cross-Entropy]] giữa phân phối dữ liệu và mô hình, đo bằng nat trên mỗi token (hoặc bit nếu bạn dùng $$\log_2$$). Giá trị thấp nhất của nó là entropy của chính ngôn ngữ, chứ không phải 0.

**Loss có thể xuống thấp đến đâu.** Gọi $$p^*$$ là phân phối thật của token kế tiếp khi biết ngữ cảnh. Loss kỳ vọng tại một vị trí là cross-entropy $$H(p^*, p_\theta) = -\sum_v p^*(v) \log p_\theta(v)$$. Cộng rồi trừ $$\sum_v p^*(v) \log p^*(v)$$:

$$
H(p^*, p_\theta) = -\sum_v p^*(v) \log p^*(v) + \sum_v p^*(v) \log \frac{p^*(v)}{p_\theta(v)}
$$

$$
= H(p^*) + \mathrm{KL}(p^* \,\lVert\, p_\theta) .
$$

Số hạng thứ nhất, entropy của chính văn bản, không phụ thuộc vào $$\theta$$. Số hạng thứ hai, [[KL Divergence]], luôn lớn hơn hoặc bằng 0 và chỉ bằng 0 khi $$p_\theta = p^*$$. Vì vậy cực tiểu hóa loss (ước lượng hợp lý cực đại) cũng chính là cực tiểu hóa KL divergence so với phân phối thật, và loss tốt nhất có thể đạt được là entropy của ngôn ngữ chứ không phải 0: câu "the cat sat on the ..." thực sự có nhiều cách viết tiếp hợp lý. Đây cũng là lý do một giá trị loss đứng riêng lẻ nói lên rất ít: bạn thấy entropy cộng với khoảng cách, và không biết bao nhiêu trong đó là khoảng cách. Để hình dung độ lớn: Shannon (1951) dùng trò đoán chữ ở đầu bài, nhưng người chơi phải đoán từng chữ cái một. Khi biết 100 chữ cái đứng trước, các lượt đoán cho thấy entropy của văn bản tiếng Anh nằm giữa 0.6 và 1.3 bit mỗi chữ cái. Mô hình đếm tốt nhất trong Hình 2 cần 2.41 bit mỗi ký tự, trên một bảng ký tự lớn hơn.

## Teacher forcing: mọi vị trí trong một lượt {#teacher-forcing-every-position-in-one-pass}

Với **teacher forcing**, đầu vào là chuỗi bị dịch sang phải một vị trí (thêm một token bắt đầu), còn đích là chính chuỗi đó (Hình 1). Vì mặt nạ nhân quả (causal mask) ngăn vị trí $$t$$ nhìn thấy các token sau $$t$$, cả $$T$$ dự đoán được tính trong *một* forward pass song song, và luôn dựa trên tiền tố thật chứ không dựa trên những gì mô hình tự đoán ra.

<figure class="nb-fig">
<svg viewBox="0 0 600 270" width="600" role="img" aria-label="Câu the cat sat on the mat được trải ra thành sáu dự đoán token kế tiếp: đầu vào dịch sang phải một vị trí, các token đích ở trên cùng kèm xác suất mô hình gán cho từng token">
<text class="ts" x="8" y="22">đích</text><text class="ts" x="8" y="48">p(đích)</text><text class="ts" x="8" y="66">−log p</text><text class="ts" x="8" y="232">đầu vào</text>
<rect class="fm" x="80" y="8" width="60" height="22" rx="4"/><text class="t tc" x="110" y="24">the</text>
<text class="t tc" x="110" y="48">0.20</text><text class="ts tc" x="110" y="66">1.61</text>
<rect class="f2" x="104" y="81.5" width="12" height="22.5"/>
<line class="ax" x1="110" y1="140" x2="110" y2="110"/><polygon class="f1" points="106,114 114,114 110,106"/>
<line class="ax" x1="110" y1="216" x2="110" y2="180"/><polygon class="f1" points="106,184 114,184 110,176"/>
<rect class="fb" x="80" y="216" width="60" height="24" rx="4"/><rect class="c1" x="80" y="216" width="60" height="24" rx="4"/><text class="t tc" x="110" y="233">‹bos›</text>
<rect class="fm" x="162" y="8" width="60" height="22" rx="4"/><text class="t tc" x="192" y="24">cat</text>
<text class="t tc" x="192" y="48">0.10</text><text class="ts tc" x="192" y="66">2.30</text>
<rect class="f2" x="186" y="71.8" width="12" height="32.2"/>
<line class="ax" x1="192" y1="140" x2="192" y2="110"/><polygon class="f1" points="188,114 196,114 192,106"/>
<line class="ax" x1="192" y1="216" x2="192" y2="180"/><polygon class="f1" points="188,184 196,184 192,176"/>
<rect class="fb" x="162" y="216" width="60" height="24" rx="4"/><rect class="c1" x="162" y="216" width="60" height="24" rx="4"/><text class="t tc" x="192" y="233">the</text>
<rect class="fm" x="244" y="8" width="60" height="22" rx="4"/><text class="t tc" x="274" y="24">sat</text>
<text class="t tc" x="274" y="48">0.40</text><text class="ts tc" x="274" y="66">0.92</text>
<rect class="f2" x="268" y="91.2" width="12" height="12.8"/>
<line class="ax" x1="274" y1="140" x2="274" y2="110"/><polygon class="f1" points="270,114 278,114 274,106"/>
<line class="ax" x1="274" y1="216" x2="274" y2="180"/><polygon class="f1" points="270,184 278,184 274,176"/>
<rect class="fb" x="244" y="216" width="60" height="24" rx="4"/><rect class="c1" x="244" y="216" width="60" height="24" rx="4"/><text class="t tc" x="274" y="233">cat</text>
<rect class="fm" x="326" y="8" width="60" height="22" rx="4"/><text class="t tc" x="356" y="24">on</text>
<text class="t tc" x="356" y="48">0.60</text><text class="ts tc" x="356" y="66">0.51</text>
<rect class="f2" x="350" y="96.8" width="12" height="7.2"/>
<line class="ax" x1="356" y1="140" x2="356" y2="110"/><polygon class="f1" points="352,114 360,114 356,106"/>
<line class="ax" x1="356" y1="216" x2="356" y2="180"/><polygon class="f1" points="352,184 360,184 356,176"/>
<rect class="fb" x="326" y="216" width="60" height="24" rx="4"/><rect class="c1" x="326" y="216" width="60" height="24" rx="4"/><text class="t tc" x="356" y="233">sat</text>
<rect class="fm" x="408" y="8" width="60" height="22" rx="4"/><text class="t tc" x="438" y="24">the</text>
<text class="t tc" x="438" y="48">0.70</text><text class="ts tc" x="438" y="66">0.36</text>
<rect class="f2" x="432" y="99.0" width="12" height="5.0"/>
<line class="ax" x1="438" y1="140" x2="438" y2="110"/><polygon class="f1" points="434,114 442,114 438,106"/>
<line class="ax" x1="438" y1="216" x2="438" y2="180"/><polygon class="f1" points="434,184 442,184 438,176"/>
<rect class="fb" x="408" y="216" width="60" height="24" rx="4"/><rect class="c1" x="408" y="216" width="60" height="24" rx="4"/><text class="t tc" x="438" y="233">on</text>
<rect class="fm" x="490" y="8" width="60" height="22" rx="4"/><text class="t tc" x="520" y="24">mat</text>
<text class="t tc" x="520" y="48">0.25</text><text class="ts tc" x="520" y="66">1.39</text>
<rect class="f2" x="514" y="84.6" width="12" height="19.4"/>
<line class="ax" x1="520" y1="140" x2="520" y2="110"/><polygon class="f1" points="516,114 524,114 520,106"/>
<line class="ax" x1="520" y1="216" x2="520" y2="180"/><polygon class="f1" points="516,184 524,184 520,176"/>
<rect class="fb" x="490" y="216" width="60" height="24" rx="4"/><rect class="c1" x="490" y="216" width="60" height="24" rx="4"/><text class="t tc" x="520" y="233">the</text>
<rect class="fm" x="74" y="140" width="482" height="36" rx="6"/><rect class="c3" x="74" y="140" width="482" height="36" rx="6"/>
<text class="t tc" x="315" y="163">Transformer nhân quả: vị trí t chỉ thấy đầu vào 1…t</text>
<text class="ts" x="80" y="262">loss = trung bình các cột cam = 1.18 nats · perplexity = exp(1.18) ≈ 3.26</text>
</svg><figcaption>Hình 1. Một chuỗi huấn luyện cho ta sáu bài toán dự đoán cùng lúc. Đầu vào là các token đích dịch sang phải một vị trí; mặt nạ nhân quả khiến mỗi vị trí chỉ nhìn thấy tiền tố của nó. Các cột màu cam là loss của từng token, −log p; trung bình của chúng là loss huấn luyện.</figcaption>
</figure>

Cách thiết lập này dẫn đến hai hệ quả. Thứ nhất, phải dịch chuỗi đi đúng một vị trí: logit tính tại một token đầu vào được chấm theo token *kế tiếp*; nếu quên dịch vị trí, bạn sẽ huấn luyện ra một mô hình chỉ biết chép lại đầu vào và đạt loss gần bằng 0. Thứ hai, loss huấn luyện thấp không đảm bảo mô hình sinh văn bản tốt: mô hình chỉ được huấn luyện trên các tiền tố thật, nhưng khi sinh văn bản nó lại dựa trên chính những lựa chọn trước đó *của nó*, nên lỗi có thể tích tụ dần (sự lệch này gọi là *exposure bias*). Ngoài ra, chuỗi có xác suất cao nhất thường nhạt nhẽo và lặp đi lặp lại.

## Perplexity: loss dưới dạng số lựa chọn {#perplexity-the-loss-as-a-number-of-choices}

**Perplexity** (độ bối rối) là hàm mũ của loss. Vì sao lại chọn đúng phép biến đổi này? Hãy theo dõi các bước biến đổi đại số, với $$p_t = p_\theta(x_t \mid x_{<t})$$:

$$
\mathrm{PPL} = \exp(\mathcal{L}) = \exp\Big( -\frac{1}{T} \sum_{t=1}^{T} \log p_t \Big)
$$

$$
= \prod_{t=1}^{T} \exp\Big( -\frac{1}{T} \log p_t \Big) = \prod_{t=1}^{T} p_t^{-1/T}
$$

$$
= \Big( \prod_{t=1}^{T} p_t \Big)^{-1/T} .
$$

Dòng cuối là nghịch đảo của *trung bình nhân* các xác suất dành cho token đúng. Nếu mô hình gán cho mọi token đúng xác suất $$1/k$$, trung bình nhân sẽ là $$1/k$$ và perplexity đúng bằng $$k$$. Vì vậy hãy hiểu nó là "mô hình phân vân như thể đang chọn ngẫu nhiên đều trong PPL token", một *hệ số phân nhánh hiệu dụng* (effective branching factor). Một mô hình phân phối đều trên $$V$$ token có $$\mathcal{L} = \log V$$ và $$\mathrm{PPL} = V$$; với $$V = 50{,}257$$ của GPT-2, loss là 10.82 nat, xấp xỉ mức khởi đầu của một mô hình vừa được khởi tạo.

**Đọc loss và perplexity cùng nhau.** Loss 1, 2 và 3 nat mỗi token tương ứng perplexity 2.7, 7.4 và 20.1. Vì $$\mathrm{PPL} = e^{\mathcal{L}}$$, giảm loss 0.1 nat luôn chia perplexity cho $$e^{0.1} \approx 1.105$$, tức khoảng 10%, dù bạn đang ở đâu trên đường cong. Cơ số của logarit không quan trọng: loss tính bằng bit, $$\mathcal{L}_2 = \mathcal{L} / \ln 2$$, cho cùng perplexity dưới dạng $$2^{\mathcal{L}_2}$$.

**So sánh giữa các tokenizer: bit trên byte.** Perplexity *không* so sánh được giữa các tokenizer khác nhau. [[Tokenization]] quyết định thế nào là một "token": một tokenizer có token dài hơn sẽ có ít lần dự đoán hơn trong mỗi câu, nhưng mỗi lần lại khó hơn, nên cùng một chất lượng mô hình sẽ cho perplexity theo token khác nhau. Cách khắc phục là chuẩn hóa theo một đại lượng không phụ thuộc tokenizer, chẳng hạn số byte của văn bản. Nếu một văn bản dài $$B$$ byte gồm $$T$$ token, thì

$$
\text{bits per byte} = \frac{T \cdot \mathcal{L}}{B \cdot \ln 2} .
$$

Ví dụ, loss 2.0 nat mỗi token với khoảng 4 byte mỗi token tương ứng $$2.0 / (4 \cdot 0.693) \approx 0.72$$ bit trên byte.

## Tính tay điểm số của một câu {#scoring-a-sentence-by-hand}

Hãy chấm điểm câu "the cat sat on the mat" (sáu token) theo một mô hình gán các xác suất sau cho các token kế tiếp đúng (Hình 1):

| t | tiền tố | đích | $$p_\theta(x_t \mid x_{<t})$$ | $$-\log p$$ |
|---|---|---|---|---|
| 1 | ‹bos› | the | 0.20 | 1.609 |
| 2 | the | cat | 0.10 | 2.303 |
| 3 | the cat | sat | 0.40 | 0.916 |
| 4 | the cat sat | on | 0.60 | 0.511 |
| 5 | ... sat on | the | 0.70 | 0.357 |
| 6 | ... on the | mat | 0.25 | 1.386 |

1. **Xác suất đồng thời** (quy tắc chuỗi): $$0.20 \times 0.10 \times 0.40 \times 0.60 \times 0.70 \times 0.25 = 0.00084$$.
2. **Tổng log-likelihood âm**: $$1.609 + 2.303 + 0.916 + 0.511 + 0.357 + 1.386 = 7.082 = -\log 0.00084$$.
3. **Loss** (trung bình mỗi token): $$7.082 / 6 = 1.180$$ nat.
4. **Perplexity**: $$e^{1.180} = 3.26$$. Kiểm tra lại: trung bình nhân của sáu xác suất là $$0.00084^{1/6} = 0.307 = 1/3.26$$.

Như vậy trên câu này, mô hình phân vân cỡ như chọn ngẫu nhiên đều giữa 3.26 token, tốt hơn rất nhiều so với 50,257 token của một lần đoán đều. Hãy để ý những token nào tốn nhiều nhất: "cat" sau "the" (có rất nhiều danh từ có thể đứng đó) và token đầu tiên, trong khi "the" sau "sat on" thì rẻ. Hư từ thì dễ đoán; thực từ mới mang thông tin.

Ta có thể đo những đại lượng này trên một mô hình thật. Hình 2 dùng loại mô hình ngôn ngữ lâu đời nhất: đếm xem mỗi ký tự theo sau mỗi ngữ cảnh gồm $$n - 1$$ ký tự bao nhiêu lần trong một triệu ký tự văn Shakespeare, rồi dự đoán dựa trên số đếm đó.

<figure class="nb-fig">
<img src="/assets/img/notebook/language-models-char-ngrams.png" alt="Ba ô hình về mô hình ngôn ngữ n-gram theo ký tự huấn luyện trên tiny-shakespeare. a: perplexity trên mỗi ký tự trên trục log theo n từ 1 đến 8; trên văn bản huấn luyện (xanh dương) nó giảm đều từ khoảng 26 xuống 1.9, trên văn bản giữ riêng (cam) nó giảm từ 28 xuống cực tiểu 5.31 tại n = 5 rồi tăng trở lại 6.5 tại n = 8. b: văn bản lấy mẫu từ các mô hình với n = 2, 4, 6 và 8; mẫu n = 2 là một mớ chữ cái lộn xộn xen vài từ thật ngắn, n = 4 cho ra định dạng kịch và phần lớn là từ thật, n = 6 và n = 8 cho ra những cụm trông đúng ngữ pháp như 'Relate your peace shall not stay longer stay'. c: biểu đồ cột độ bất ngờ tính bằng bit của từng ký tự trong dòng giữ riêng 'If you accept them, then their worth is great.' theo mô hình n = 5; dấu cách và chữ cái cuối của accept, worth và great tốn rất ít, các chữ m, n và i biến the thành them, then và their tốn khoảng 4 bit mỗi chữ, còn chữ c đầu tiên của accept, chữ g của great và dấu chấm cuối câu tốn 5.4 đến 7.6 bit." loading="lazy">
<figcaption>Hình 2. Các mô hình ngôn ngữ tạo ra bằng cách đếm ký tự trong văn bản của Shakespeare; mô hình n-gram nhìn thấy n − 1 ký tự gần nhất. (a) Perplexity trên mỗi ký tự: thêm ngữ cảnh có ích trên văn bản giữ riêng cho đến n = 5, sau đó ngữ cảnh dài quá hiếm để đếm, trong khi điểm trên văn bản huấn luyện vẫn tiếp tục tốt lên. (b) Văn bản lấy mẫu từ từng mô hình: ban đầu là một mớ chữ cái, về sau là từ thật. (c) Cái giá của từng ký tự: phần cuối từ gần như miễn phí, những chữ cái quyết định đó là từ nào thì đắt. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: tiny-shakespeare (Karpathy, char-rnn, giấy phép MIT; các vở kịch của Shakespeare, phạm vi công cộng). Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Sinh văn bản, mỗi lần một token {#generating-text-one-token-at-a-time}

Để viết văn bản (*autoregressive generation*, sinh tự hồi quy), ta lấy mẫu từ chính các dự đoán của mô hình rồi đưa chúng trở lại làm đầu vào:

1. bắt đầu với một prompt $$x_{1:t}$$;
2. tính $$p_\theta(\cdot \mid x_{1:t})$$ và chọn một token $$x_{t+1}$$ từ đó (greedy hoặc lấy mẫu, xem [[Decoding and Sampling]]);
3. nối token đó vào và lặp lại cho đến khi gặp token kết thúc văn bản hoặc chạm giới hạn độ dài.

Huấn luyện chạy song song trên mọi vị trí; còn sinh văn bản thì về bản chất là tuần tự, mỗi token mới cần một forward pass. Lưu lại key và value của tiền tố ([[KV Cache]]) giúp mỗi bước trở nên rẻ.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình gán cho hai token đúng của một đoạn văn ngắn các xác suất 0.5 và 0.125. Loss trên mỗi token và perplexity là bao nhiêu?</summary>

Loss của từng token là $$-\ln 0.5 = 0.693$$ và $$-\ln 0.125 = 2.079$$, nên loss bằng $$(0.693 + 2.079)/2 = 1.386$$ nat và perplexity bằng $$e^{1.386} = 4$$. Kiểm tra lại: trung bình nhân của hai xác suất là $$\sqrt{0.5 \times 0.125} = 0.25 = 1/4$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao ngay cả một mô hình ngôn ngữ hoàn hảo cũng không thể đưa loss trên văn bản thông thường về 0?</summary>

Loss kỳ vọng tách thành $$H(p^*) + \mathrm{KL}(p^* \,\lVert\, p_\theta)$$. Mô hình hoàn hảo xóa được số hạng KL, nhưng entropy của văn bản thì vẫn còn: nhiều ngữ cảnh thực sự có vài cách viết tiếp đều hợp lý, và không mô hình nào biết trước người viết đã chọn cách nào (xem [Hàm mất mát: cross-entropy trên token kế tiếp](#the-loss-next-token-cross-entropy)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Script huấn luyện mới của bạn kéo loss trên văn bản web thông thường xuống gần 0 chỉ sau vài trăm bước. Bạn nên nghi ngờ bug nào trước tiên?</summary>

Quên dịch đầu vào lệch một vị trí so với đích. Nếu logit tính tại một token đầu vào lại được so với chính token đó thay vì token kế tiếp, mô hình chỉ cần chép lại token nó đang nhìn, việc mà nó học được gần như ngay lập tức. Loss thấp hơn hẳn entropy của văn bản là dấu hiệu của bug, không phải của một mô hình xuất sắc.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Mô hình A đạt perplexity 10 trên mỗi token, mỗi token khoảng 4 byte; mô hình B đạt 20 trên mỗi token, mỗi token khoảng 8 byte. Mô hình nào mô tả văn bản tốt hơn?</summary>

Hãy so bit trên mỗi byte, tức $$\log_2 \mathrm{PPL}$$ chia cho số byte mỗi token. A: $$3.32 / 4 = 0.83$$; B: $$4.32 / 8 = 0.54$$. Mô hình B tốt hơn dù perplexity trên mỗi token cao hơn, vì mỗi token của nó phủ một đoạn văn bản dài gấp đôi.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Khi huấn luyện, dự đoán cho cả $$T$$ vị trí được tính trong một forward pass, nhưng sinh $$T$$ token lại cần $$T$$ lượt. Vì sao có sự khác biệt này?</summary>

Khi huấn luyện, toàn bộ chuỗi đúng đã có sẵn, và causal mask ngăn mỗi vị trí nhìn thấy tương lai của nó, nên mọi dự đoán chạy song song được (teacher forcing). Khi sinh, token $$t+1$$ phụ thuộc vào token mà mô hình vừa chọn ở bước $$t$$, và token đó chưa tồn tại cho đến khi bước ấy chạy xong.

</details>

## Tìm hiểu thêm {#learn-more}

- [CS224n NLP with Deep Learning](https://web.stanford.edu/class/cs224n/): các bài giảng về mô hình ngôn ngữ (n-gram, mô hình ngôn ngữ RNN, perplexity) và về Transformer.
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): "makemore" (từ bigram đến mô hình ký tự dùng MLP, kèm loss và vòng lặp lấy mẫu) và "Let's build GPT".
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): bài tập 1 cho bạn tự xây dựng tokenizer, mô hình ngôn ngữ Transformer, cross-entropy loss và vòng lặp huấn luyện.
- [Deep Learning book](https://www.deeplearningbook.org/), chương 10 (mô hình hóa chuỗi) về mô hình ngôn ngữ RNN và teacher forcing.
- [GPT-3 paper (Brown et al., 2020)](https://arxiv.org/abs/2005.14165): việc dự đoán token kế tiếp thuần túy có thể làm được gì ở quy mô lớn.
- [Shannon, Prediction and Entropy of Printed English (1951)](https://archive.org/details/bstj30-1-50): trò đoán chữ, dùng để ước lượng entropy của tiếng Anh.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Mô hình ngôn ngữ n-gram theo ký tự trên tiny-shakespeare: 1.00 triệu ký tự (65 ký hiệu khác nhau) để đếm, 112 nghìn ký tự cuối được giữ riêng. Mỗi mô hình dự đoán ký tự tiếp theo từ n − 1 ký tự trước đó, với số đếm được làm trơn bằng nội suy Witten–Bell để các cách viết tiếp chưa gặp vẫn còn chút xác suất.

(a) Perplexity trên mỗi ký tự. Mô hình unigram phân vân như khi chọn giữa 28 ký tự; ba ký tự ngữ cảnh kéo con số này xuống 5.9. Trên văn bản giữ riêng, tốt nhất là n = 5 với 5.31 (1.67 nat, 2.41 bit mỗi ký tự); ngữ cảnh dài hơn xuất hiện quá ít để đếm cho đáng tin (đã có tới 559,503 8-gram khác nhau), nên perplexity trên văn bản giữ riêng tăng trở lại, trong khi perplexity trên văn bản huấn luyện tiếp tục giảm xuống 1.9: đây là phiên bản "đếm" của overfitting.

(b) Sinh văn bản bằng cách lấy mẫu từ p(x\_t \| x\_<t) rồi đưa kết quả trở lại làm đầu vào. Ngữ cảnh ngắn cho ra một mớ chữ cái lộn xộn; ngữ cảnh dài hơn cho ra bố cục của vở kịch, từ thật và những cụm từ đúng ngữ pháp ở phạm vi hẹp, nhưng không có nghĩa gì quá vài từ.

(c) Loss là trung bình của những số hạng rất chênh lệch. Theo mô hình n = 5, dấu cách và chữ cái cuối của "accept", "worth" và "great" tốn rất ít, vì lúc đó đã rõ là từ nào. Số bit dồn vào những chữ cái quyết định đó là từ nào: khoảng 4 bit cho mỗi chữ m, n và i biến "the" thành "them", "then" và "their", 5.4 cho chữ g của "great" và 6.3 cho chữ c đầu tiên của "accept". Dấu chấm cuối câu tốn 7.6. Giống như câu tính tay ở trên, thông tin nằm ở những chỗ văn bản khó đoán nhất.

</div>
