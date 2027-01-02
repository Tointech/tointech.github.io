---
title: Language Models
subtitle: "Mô hình ngôn ngữ"
updated: 2027-01-02
order: 1
tags: [llms, nlp]
aliases: [Language Model, Next-Token Prediction, Perplexity]
---

> **Vì sao quan trọng?** Một mô hình ngôn ngữ gán một xác suất cho mọi đoạn văn bản có thể có, và nó làm điều đó bằng cách liên tục dự đoán token kế tiếp. Token là một mẩu văn bản, thường là một từ hoặc một phần của từ. Khi được huấn luyện như vậy trên đủ nhiều văn bản, nó có thể dùng cho tính năng gợi ý tự động, dịch máy, sinh code và các trợ lý chat. Mọi bài khác trong chương này đều nói về cách huấn luyện, định hình hoặc sử dụng một mô hình như vậy.

**Cần biết trước:** [[Random Variables and Distributions]] · [[Maximum Likelihood Estimation]] · [[Cross-Entropy and KL Divergence]] · [[Softmax]] · [[Embeddings]] · [[RNN]] · [[Transformer]]<br>**Đọc tiếp:** [[Tokenization]] · [[Pretraining and Scaling Laws]] · [[Decoding and Sampling]] · [[Fine-Tuning and LoRA]] · [[RLHF and DPO]] · [[KV Cache]] · [[Choosing an Open Model]]
{: .nb-path}

## Trò chơi đoán chữ {#the-guessing-game}

Hãy che phần cuối của một câu và đoán từ tiếp theo: "the cat sat on the ..." (con mèo ngồi trên ...). Bạn sẽ không khẳng định chắc chắn một từ duy nhất; bạn sẽ chia niềm tin của mình cho *mat* (tấm thảm), *floor* (sàn nhà), *sofa*, ... Một mô hình ngôn ngữ làm đúng như vậy, tại mọi vị trí trong mọi tài liệu nó đọc, và nó được chấm điểm dựa trên lượng xác suất nó đã dành cho từ thực sự xuất hiện tiếp theo. Nếu từ tiếp theo là *mat* và mô hình đã cho *mat* xác suất 0.25, nó được chấm theo con số 0.25 đó.

Chỉ cần đoán từ tiếp theo là đủ để tính xác suất của cả một đoạn văn bản, vì các lần đoán được nhân với nhau. Nếu mô hình cho "the" xác suất 0.20 ở vị trí đầu câu, và cho "cat" xác suất 0.10 khi đứng sau "the", thì đoạn "the cat" có xác suất $$0.20 \times 0.10 = 0.02$$. Mô hình cũng có thể *viết*: nó chọn một token kế tiếp từ chính các dự đoán của mình, nối token đó vào văn bản, rồi đoán tiếp.

## Văn bản là một chuỗi các dự đoán token kế tiếp {#text-as-a-chain-of-next-token-predictions}

Ta viết một văn bản thành dãy token $$x_1, \dots, x_T$$: $$x_1$$ là token đầu tiên và $$T$$ là số token. Mỗi token lấy từ một danh sách cố định, gọi là **bộ từ vựng**, có $$V$$ mục (xem [[Tokenization]]). Xác suất của cả dãy, $$p(x_1, \dots, x_T)$$, gọi là **xác suất đồng thời** của các token. Theo **quy tắc chuỗi của xác suất**, nó luôn viết được chính xác dưới dạng

$$
p(x_1, \dots, x_T) = p(x_1)\, p(x_2 \mid x_1)\, p(x_3 \mid x_1, x_2) \cdots = \prod_{t=1}^{T} p(x_t \mid x_{<t}) .
$$

Dấu $$\mid$$ nghĩa là "khi đã biết". $$x_{<t}$$ là tất cả các token đứng trước vị trí $$t$$, gọi là **tiền tố** (với $$t = 1$$ thì nó rỗng). $$\prod$$ nhân các thừa số với $$t = 1, 2, \dots, T$$ lại với nhau. Ở đây không có giả định nào cả. Định nghĩa của xác suất có điều kiện nói rằng $$p(x_1, x_2) = p(x_1)\, p(x_2 \mid x_1)$$; dùng lại nó cho từng token tiếp theo, tổng cộng $$T - 1$$ lần, ta được công thức trên.

Các mô hình ngôn ngữ khác nhau ở cách tính từng thừa số $$p(x_t \mid x_{<t})$$:

- **Mô hình n-gram** chỉ nhìn $$n - 1$$ token gần nhất. Nó đếm xem trong một văn bản lớn, mỗi token đã theo sau chúng bao nhiêu lần.
- [[RNN]] (mạng nơ-ron hồi quy) đọc tiền tố từng token một và nén nó vào một vector, gọi là trạng thái ẩn.
- [[Transformer]] chỉ có decoder nhìn lại mọi token của tiền tố. [[Attention]] của nó là **nhân quả** (causal), nghĩa là một vị trí được dùng các token đứng trước nhưng không bao giờ được dùng token đứng sau.

## Từ một tiền tố đến một phân phối {#from-a-prefix-to-a-distribution}

Trong một mô hình ngôn ngữ dùng mạng nơ-ron (RNN hay Transformer), phép tính cho vị trí $$t$$ kết thúc bằng ba bước. Thứ nhất, mạng đã biến tiền tố thành một vector $$h_t$$ gồm $$d$$ con số. Thứ hai, nó nhân $$h_t$$ với một ma trận đầu ra $$W_{\text{out}}$$ có một hàng cho mỗi mục trong bộ từ vựng. Kết quả là một điểm số cho mỗi mục, gọi là **logit**. Thứ ba, [[Softmax]] biến $$V$$ logit thành những số dương có tổng bằng 1:

$$
p_\theta(x_t = v \mid x_{<t}) = \operatorname{softmax}(W_{\text{out}}\, h_t)_v , \qquad W_{\text{out}} \in \mathbb{R}^{V \times d}.
$$

Ở đây $$v$$ là một mục trong bộ từ vựng, chẳng hạn "mat", và $$\operatorname{softmax}(\cdot)_v$$ là đầu ra của softmax cho mục đó. $$\theta$$ là toàn bộ tham số của mạng, kể cả $$W_{\text{out}}$$, và $$p_\theta$$ là xác suất mà mạng với các tham số này đưa ra.

<figure class="nb-fig">
<div class="nb-widget" data-widget="softmax" data-config='{"labels":["mat","floor","sofa","roof"],"logits":[2.5,1.6,1.2,-0.5],"temperature":1}'></div>
<figcaption>Thử xem: bước cuối cùng của một mô hình ngôn ngữ với tiền tố “the cat sat on the”, thu gọn còn bốn token ứng viên. Mạng chỉ xuất ra các logit; softmax biến chúng thành một phân phối. Nếu token kế tiếp đúng là “mat”, loss huấn luyện tại vị trí này là −log p(mat): tăng logit của nó thì loss giảm, nhưng chỉ bằng cách lấy bớt xác suất của các token khác. (Thanh trượt T là temperature, một thiết lập dùng khi sinh văn bản, không phải độ dài văn bản T ở trên. Ở đây hãy giữ nó bằng 1.)</figcaption>
</figure>

**Gradient làm gì.** Đặt $$z = W_{\text{out}} h_t$$ là vector các logit. Loss tại một vị trí là $$\ell_t = -\log p_\theta(x_t \mid x_{<t})$$, trong đó $$x_t$$ là token thực sự đứng tiếp theo. ($$\log$$ trong bài này là logarit tự nhiên.) Loss bằng 0 nếu mô hình cho token đó xác suất 1, và tăng lên khi xác suất giảm. Đạo hàm của nó theo logit của mục $$v$$ là một hiệu đơn giản (xem cách tính trong [[Softmax]]):

$$
\frac{\partial \ell_t}{\partial z_v} = p_\theta(v \mid x_{<t}) - \mathbb{1}[v = x_t] .
$$

$$\mathbb{1}[v = x_t]$$ bằng 1 nếu $$v$$ là token kế tiếp đúng và bằng 0 nếu không phải. Huấn luyện đẩy mỗi logit ngược chiều với đạo hàm của nó. Vì vậy logit của token đúng được đẩy lên, tỷ lệ với $$1 - p$$ trong đó $$p$$ là xác suất nó nhận được, còn mọi logit khác bị đẩy xuống, tỷ lệ với xác suất mà chính nó nhận được.

Ở trạng thái ban đầu của widget, các xác suất là 0.578 (mat), 0.235 (floor), 0.158 (sofa) và 0.029 (roof). Nếu "mat" là đúng, đạo hàm của nó là $$0.578 - 1 = -0.422$$, nên logit của nó được đẩy lên với lực 0.422. Ba logit còn lại bị đẩy xuống với lực 0.235, 0.158 và 0.029, cộng lại cũng bằng 0.422. Nếu mô hình đã cho "mat" xác suất gần 1, cả bốn lực đẩy đều gần 0. Nếu nó đã cho "mat" xác suất gần 0, lực đẩy lên sẽ gần 1, mức lớn nhất có thể.

## Loss trên token kế tiếp {#the-next-token-loss}

Huấn luyện đi tìm các tham số cho văn bản huấn luyện xác suất cao nhất ([[Maximum Likelihood Estimation]]). Xác suất đó là tích của $$T$$ thừa số. Logarit của nó là tổng các logarit, và khi thêm dấu trừ, "càng cao càng tốt" trở thành "càng thấp càng tốt". Chia cho $$T$$, ta được loss trung bình trên mỗi token:

$$
\mathcal{L}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t}) .
$$

Đây là [[Cross-Entropy]] giữa văn bản và mô hình: cái giá trung bình phải trả khi dự đoán văn bản thật bằng các xác suất của mô hình. Với logarit tự nhiên, đơn vị của nó gọi là **nat**; với $$\log_2$$, đơn vị là bit, và 1 nat bằng $$1 / \ln 2 \approx 1.44$$ bit.

**Loss có thể xuống thấp đến đâu.** Ngay cả một mô hình hoàn hảo cũng không đưa được loss này về 0, vì văn bản không đoán trước được hoàn toàn: câu "the cat sat on the ..." có nhiều cách viết tiếp hợp lý. Giả sử sau một tiền tố nào đó, token kế tiếp thật là A trong 50% số lần, B trong 30% và C trong 20%. Dưới đây là loss trung bình của ba mô hình tại vị trí đó:

| Xác suất mô hình gán cho A, B, C | Loss trung bình (nat) | Cao hơn mức tốt nhất có thể |
|---|---|---|
| 0.5, 0.3, 0.2 | 1.030 | 0 |
| 0.4, 0.4, 0.2 | 1.055 | 0.025 |
| 0.8, 0.1, 0.1 | 1.263 | 0.233 |

Mỗi giá trị trung bình lấy loss của A, B và C, nhân với tần suất mà token đó thực sự xuất hiện. Với mô hình đầu tiên, ba loss là $$-\ln 0.5 = 0.693$$, $$-\ln 0.3 = 1.204$$ và $$-\ln 0.2 = 1.609$$, nên trung bình là $$0.5 \cdot 0.693 + 0.3 \cdot 1.204 + 0.2 \cdot 1.609 = 1.030$$. Mô hình thứ ba có các loss 0.223, 2.303 và 2.303, trung bình là $$0.5 \cdot 0.223 + 0.3 \cdot 2.303 + 0.2 \cdot 2.303 = 1.263$$.

Mô hình đầu tiên biết chính xác các xác suất thật mà vẫn phải chịu 1.030. Đây là [[Entropy|entropy]] của token kế tiếp. Hai mô hình còn lại cũng chịu 1.030 đó, cộng thêm một phần vì đoán sai các xác suất.

Loss luôn tách được thành hai phần như vậy. Gọi $$p^*$$ là phân phối thật của token kế tiếp khi biết ngữ cảnh. Loss kỳ vọng tại một vị trí là cross-entropy $$H(p^*, p_\theta) = -\sum_v p^*(v) \log p_\theta(v)$$. Tổng chạy qua mọi mục $$v$$ trong bộ từ vựng; đó chính là phép tính ta vừa làm với A, B và C. Giờ ta cộng rồi trừ $$\sum_v p^*(v) \log p^*(v)$$, và dùng $$\log a - \log b = \log \frac{a}{b}$$ để gộp hai trong ba tổng:

$$
H(p^*, p_\theta) = -\sum_v p^*(v) \log p^*(v) + \sum_v p^*(v) \log \frac{p^*(v)}{p_\theta(v)}
$$

$$
= H(p^*) + \mathrm{KL}(p^* \,\lVert\, p_\theta) .
$$

- Số hạng thứ nhất là entropy của chính văn bản. Nó không phụ thuộc vào $$\theta$$, nên huấn luyện không thể làm nó giảm.
- Số hạng thứ hai là [[KL Divergence]], tức phần chịu thêm trong bảng. Nó luôn lớn hơn hoặc bằng 0 và chỉ bằng 0 khi $$p_\theta = p^*$$.

Vì vậy cực tiểu hóa loss cũng chính là cực tiểu hóa KL divergence so với phân phối thật, và loss tốt nhất có thể đạt được là entropy của ngôn ngữ, không phải 0. Đây cũng là lý do một giá trị loss đứng riêng lẻ nói lên rất ít: bạn chỉ thấy tổng của hai số hạng, và không biết một mô hình tốt hơn còn giảm được bao nhiêu.

Để hình dung độ lớn: Shannon (1951) dùng trò đoán chữ ở đầu bài, nhưng người chơi phải đoán từng chữ cái một. Khi biết 100 chữ cái đứng trước, các lượt đoán cho thấy entropy của văn bản tiếng Anh nằm giữa 0.6 và 1.3 bit mỗi chữ cái. Mô hình tốt nhất trong số các mô hình đếm đơn giản ở Hình 2 cần 2.41 bit mỗi ký tự. Nó chỉ nhìn thấy 4 ký tự đứng trước, và còn phải đoán cả chữ hoa, dấu câu và dấu xuống dòng (65 ký tự khác nhau), nên hai con số này chỉ so sánh được một cách áng chừng.

## Teacher forcing {#teacher-forcing}

Khi huấn luyện, mô hình luôn nhìn thấy văn bản thật đứng trước mỗi vị trí, kể cả ở những chỗ mà nó sẽ đoán khác đi. Cách làm này gọi là **teacher forcing**. Cụ thể, đích là chính chuỗi đó, "the cat sat on the mat", còn đầu vào là cùng chuỗi ấy dịch sang phải một vị trí, với một token bắt đầu đặc biệt ‹bos› ("beginning of sequence", đầu chuỗi) đặt ở trước: "‹bos› the cat sat on the" (Hình 1). Mặt nạ nhân quả (causal mask) của Transformer ngăn vị trí $$t$$ nhìn thấy các đầu vào đứng sau. Nhờ vậy cả $$T$$ dự đoán được tính cùng lúc, trong *một* lượt chạy qua mạng (forward pass), và không vị trí nào xem trước được đáp án của mình.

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

Cách thiết lập này dẫn đến hai hệ quả. Thứ nhất, phải dịch chuỗi đi đúng một vị trí: logit tính tại một token đầu vào được chấm theo token *kế tiếp*; nếu quên dịch vị trí, bạn sẽ huấn luyện ra một mô hình chỉ biết chép lại đầu vào và đạt loss gần bằng 0. Thứ hai, loss huấn luyện thấp không đảm bảo mô hình sinh văn bản tốt: mô hình chỉ được huấn luyện trên các tiền tố thật, nhưng khi sinh văn bản nó lại dựa trên chính những lựa chọn trước đó *của nó*, nên chỉ một lựa chọn kỳ quặc đã cho nó một tiền tố không giống bất cứ thứ gì nó từng được huấn luyện, và lựa chọn kế tiếp có thể còn tệ hơn. Sự lệch giữa lúc huấn luyện và lúc sinh văn bản này gọi là *exposure bias*. Nên chọn token nào từ các xác suất dự đoán được lại là một câu hỏi khác, trình bày trong [[Decoding and Sampling]].

## Perplexity {#perplexity}

Một giá trị loss tính bằng nat rất khó hình dung. **Perplexity** (độ bối rối) đổi nó thành một số lựa chọn. Nó là hàm mũ của loss.

Giả sử một mô hình gán cho hai token đúng các xác suất 0.5 và 0.02. Hai loss là $$-\ln 0.5 = 0.693$$ và $$-\ln 0.02 = 3.912$$, trung bình là 2.303, và perplexity là $$e^{2.303} = 10$$. Một mô hình lúc nào cũng chọn đều trong 10 token sẽ gán cho mọi token đúng xác suất 0.1, và loss của nó cũng là $$-\ln 0.1 = 2.303$$. Vậy perplexity 10 nghĩa là "tính trung bình, phân vân như khi chọn đều trong 10 token".

Để thấy vì sao điều này đúng với mọi văn bản, đặt $$p_t = p_\theta(x_t \mid x_{<t})$$ rồi khai triển hàm mũ. Hàm mũ của một tổng là một tích, và $$\exp(-\frac{1}{T} \log p_t)$$ chính là $$p_t$$ lũy thừa $$-\frac{1}{T}$$:

$$
\mathrm{PPL} = \exp(\mathcal{L}) = \exp\Big( -\frac{1}{T} \sum_{t=1}^{T} \log p_t \Big)
$$

$$
= \prod_{t=1}^{T} \exp\Big( -\frac{1}{T} \log p_t \Big) = \prod_{t=1}^{T} p_t^{-1/T}
$$

$$
= \Big( \prod_{t=1}^{T} p_t \Big)^{-1/T} .
$$

Dòng cuối là nghịch đảo của *trung bình nhân* các xác suất dành cho token đúng (nhân $$T$$ xác suất với nhau rồi lấy căn bậc $$T$$). Nếu mô hình gán cho mọi token đúng xác suất $$1/k$$, trung bình nhân sẽ là $$1/k$$ và perplexity đúng bằng $$k$$. Vì vậy hãy hiểu nó là "mô hình phân vân như thể đang chọn ngẫu nhiên đều trong PPL token". Một mô hình phân phối đều cho mỗi token trong $$V$$ token của bộ từ vựng xác suất $$1/V$$, nên nó có $$\mathcal{L} = \log V$$ và $$\mathrm{PPL} = V$$. Với GPT-2, một mô hình ngôn ngữ OpenAI công bố năm 2019, $$V = 50{,}257$$ và loss này là $$\ln 50{,}257 = 10.82$$ nat. Việc huấn luyện bắt đầu ở xấp xỉ mức đó, vì với các trọng số ngẫu nhiên nhỏ, mọi logit đều gần bằng nhau và softmax gần như đều.

**Đọc loss và perplexity cùng nhau.** Loss 1, 2 và 3 nat mỗi token tương ứng perplexity $$e^1 = 2.7$$, $$e^2 = 7.4$$ và $$e^3 = 20.1$$. Giảm loss 0.1 nat luôn chia perplexity cho $$e^{0.1} \approx 1.105$$, tức là làm nó giảm khoảng 10%, dù trước đó loss là bao nhiêu. Cơ số của logarit không quan trọng: loss tính bằng bit, $$\mathcal{L}_2 = \mathcal{L} / \ln 2$$, cho cùng perplexity dưới dạng $$2^{\mathcal{L}_2}$$.

**So sánh giữa các tokenizer: bit trên byte.** Perplexity *không* so sánh được giữa các tokenizer khác nhau. [[Tokenization]] quyết định thế nào là một "token": một tokenizer có token dài hơn sẽ có ít lần dự đoán hơn trong mỗi câu, nhưng mỗi lần lại khó hơn, nên cùng một chất lượng mô hình sẽ cho perplexity theo token khác nhau. Cách khắc phục là chuẩn hóa theo một đại lượng không phụ thuộc tokenizer, chẳng hạn số byte của văn bản (trong máy tính, một chữ cái tiếng Anh chiếm một byte). Nếu một văn bản dài $$B$$ byte gồm $$T$$ token, tổng loss của nó là $$T \cdot \mathcal{L}$$ nat. Chia cho $$\ln 2$$ đổi nat thành bit, và chia cho $$B$$ cho ta cái giá trên mỗi byte:

$$
\text{bits per byte} = \frac{T \cdot \mathcal{L}}{B \cdot \ln 2} .
$$

Ví dụ, loss 2.0 nat mỗi token với khoảng 4 byte mỗi token ($$B / T = 4$$) tương ứng $$2.0 / (4 \cdot 0.693) \approx 0.72$$ bit trên byte.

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

Như vậy trên câu này, mô hình phân vân cỡ như chọn ngẫu nhiên đều giữa 3.26 token, tốt hơn rất nhiều so với 50,257 token của một lần đoán đều. Hãy để ý những token nào tốn nhiều nhất: "cat" sau "the" (2.303, vì có rất nhiều danh từ có thể đứng đó) và token đầu tiên (1.609, vì trước nó chưa có chữ nào). "the" sau "sat on" chỉ tốn 0.357. Những từ ngữ pháp nhỏ như "the" và "on" thường dễ đoán hơn danh từ và động từ, tức những từ cho biết câu nói về điều gì.

Ta có thể đo loss và perplexity trên một mô hình thật theo cùng cách đó. Hình 2 dùng các mô hình n-gram có token là từng ký tự: đếm xem mỗi ký tự theo sau mỗi ngữ cảnh gồm $$n - 1$$ ký tự bao nhiêu lần trong một triệu ký tự văn Shakespeare, rồi dự đoán dựa trên số đếm đó.

<figure class="nb-fig">
<img src="/assets/img/notebook/language-models-char-ngrams.png" alt="Ba ô hình về mô hình ngôn ngữ n-gram theo ký tự huấn luyện trên tiny-shakespeare. a: perplexity trên mỗi ký tự trên trục log theo n từ 1 đến 8; trên văn bản huấn luyện (xanh dương) nó giảm đều từ khoảng 26 xuống 1.9, trên văn bản giữ riêng (cam) nó giảm từ 28 xuống cực tiểu 5.31 tại n = 5 rồi tăng trở lại 6.5 tại n = 8. b: văn bản lấy mẫu từ các mô hình với n = 2, 4, 6 và 8; mẫu n = 2 là một mớ chữ cái lộn xộn xen vài từ thật ngắn, n = 4 cho ra định dạng kịch và phần lớn là từ thật, n = 6 và n = 8 cho ra những cụm trông đúng ngữ pháp như 'Relate your peace shall not stay longer stay'. c: biểu đồ cột độ bất ngờ tính bằng bit của từng ký tự trong dòng giữ riêng 'If you accept them, then their worth is great.' theo mô hình n = 5; dấu cách và chữ cái cuối của accept, worth và great tốn rất ít, các chữ m, n và i biến the thành them, then và their tốn khoảng 4 bit mỗi chữ, còn chữ c đầu tiên của accept, chữ g của great và dấu chấm cuối câu tốn 5.4 đến 7.6 bit." loading="lazy">
<figcaption>Hình 2. Các mô hình ngôn ngữ tạo ra bằng cách đếm ký tự trong văn bản của Shakespeare; mô hình n-gram nhìn thấy n − 1 ký tự gần nhất. (a) Perplexity trên mỗi ký tự: trên văn bản giữ riêng (phần không dùng để đếm), thêm ngữ cảnh làm perplexity giảm cho đến n = 5. Sau đó, phần lớn các ngữ cảnh dài xuất hiện quá ít lần để số đếm đáng tin, và nó tăng trở lại. Trên văn bản huấn luyện, nó vẫn tiếp tục giảm. (b) Văn bản lấy mẫu từ từng mô hình: ban đầu là một mớ chữ cái, về sau là từ thật. (c) Cái giá của từng ký tự, −log₂ p tính bằng bit: phần cuối từ tốn ít, còn những chữ cái quyết định đó là từ nào thì tốn nhiều nhất. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: tiny-shakespeare (Karpathy, char-rnn, giấy phép MIT; các vở kịch của Shakespeare, phạm vi công cộng). Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Sinh văn bản, mỗi lần một token {#generating-text-one-token-at-a-time}

Để viết văn bản (*autoregressive generation*, sinh tự hồi quy), ta lấy mẫu từ chính các dự đoán của mô hình rồi đưa chúng trở lại làm đầu vào:

1. bắt đầu với một prompt, tức đoạn văn bản cần viết tiếp: $$x_{1:t}$$, viết tắt của các token $$x_1, \dots, x_t$$;
2. tính $$p_\theta(\cdot \mid x_{1:t})$$, tức xác suất của mọi token có thể đứng tiếp theo, rồi chọn một token $$x_{t+1}$$: hoặc token có xác suất cao nhất (*greedy*), hoặc một token rút ngẫu nhiên theo các xác suất này (*lấy mẫu*, xem [[Decoding and Sampling]]);
3. nối token đó vào và lặp lại, cho đến khi mô hình chọn một token đặc biệt báo kết thúc văn bản hoặc văn bản chạm giới hạn độ dài.

Khi huấn luyện, mọi vị trí được tính cùng lúc, vì cả văn bản đã biết trước. Khi sinh văn bản thì không làm vậy được: mỗi token mới phụ thuộc vào token ngay trước nó, nên mỗi token mới cần một forward pass. Để không phải tính lại toàn bộ tiền tố ở mỗi bước, mô hình lưu key và value của attention ở các token trước rồi dùng lại ([[KV Cache]]).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình gán cho hai token đúng của một đoạn văn ngắn các xác suất 0.5 và 0.125. Loss trên mỗi token và perplexity là bao nhiêu?</summary>

Loss của từng token là $$-\ln 0.5 = 0.693$$ và $$-\ln 0.125 = 2.079$$, nên loss bằng $$(0.693 + 2.079)/2 = 1.386$$ nat và perplexity bằng $$e^{1.386} = 4$$. Kiểm tra lại: trung bình nhân của hai xác suất là $$\sqrt{0.5 \times 0.125} = 0.25 = 1/4$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Script huấn luyện mới của bạn kéo loss trên văn bản web thông thường xuống gần 0 chỉ sau vài trăm bước. Bạn nên nghi ngờ bug nào trước tiên?</summary>

Quên dịch đầu vào lệch một vị trí so với đích. Nếu logit tính tại một token đầu vào lại được so với chính token đó thay vì token kế tiếp, mô hình chỉ cần chép lại token nó đang nhìn, việc mà nó học được gần như ngay lập tức. Loss thấp hơn hẳn entropy của văn bản là dấu hiệu của bug, không phải của một mô hình xuất sắc.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Mô hình A đạt perplexity 10 trên mỗi token, mỗi token khoảng 4 byte; mô hình B đạt 20 trên mỗi token, mỗi token khoảng 8 byte. Mô hình nào mô tả văn bản tốt hơn?</summary>

Hãy so bit trên mỗi byte. Loss tính bằng bit trên mỗi token là $$\log_2 \mathrm{PPL}$$, vì perplexity bằng 2 lũy thừa loss đó. Chia nó cho số byte mỗi token. A: $$\log_2 10 = 3.32$$ và $$3.32 / 4 = 0.83$$. B: $$\log_2 20 = 4.32$$ và $$4.32 / 8 = 0.54$$. Mô hình B tốt hơn dù perplexity trên mỗi token cao hơn, vì mỗi token của nó phủ một đoạn văn bản dài gấp đôi.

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

(a) Perplexity trên mỗi ký tự. Trên văn bản giữ riêng, mô hình unigram (n = 1), tức mô hình không nhìn ngữ cảnh mà chỉ biết mỗi ký tự phổ biến đến đâu, phân vân như khi chọn giữa 28 ký tự. Ba ký tự ngữ cảnh (n = 4) kéo con số này xuống 5.9. Trên văn bản giữ riêng, tốt nhất là n = 5 với 5.31 (1.67 nat, 2.41 bit mỗi ký tự); ngữ cảnh dài hơn xuất hiện quá ít để đếm cho đáng tin (đã có tới 559,503 8-gram khác nhau), nên perplexity trên văn bản giữ riêng tăng trở lại, trong khi perplexity trên văn bản huấn luyện tiếp tục giảm xuống 1.9: đây là phiên bản "đếm" của overfitting.

(c) Loss là trung bình của những số hạng rất chênh lệch. Theo mô hình n = 5, dấu cách và chữ cái cuối của "accept", "worth" và "great" tốn rất ít, vì lúc đó đã rõ là từ nào. Số bit dồn vào những chữ cái quyết định đó là từ nào: khoảng 4 bit cho mỗi chữ m, n và i biến "the" thành "them", "then" và "their", 5.4 cho chữ g của "great" và 6.3 cho chữ c đầu tiên của "accept". Dấu chấm cuối câu tốn 7.6. Giống như câu tính tay ở trên, thông tin nằm ở những chỗ văn bản khó đoán nhất.

</div>
