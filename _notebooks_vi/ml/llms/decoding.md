---
title: Decoding and Sampling
subtitle: "Giải mã và lấy mẫu"
updated: 2027-01-02
order: 4
tags: [llms, inference]
aliases: [Temperature, Top-p, Top-k, Beam Search]
---
> **Vì sao quan trọng?** Một [[Language Model]] chỉ cho bạn một phân phối xác suất trên token tiếp theo. Vẫn phải có một cách để chọn ra một token từ đó, lặp đi lặp lại cho đến khi viết xong văn bản. Việc chọn này gọi là **giải mã** (decoding). Nó ảnh hưởng rất nhiều: với quy tắc này, cùng một mô hình đã huấn luyện lặp mãi một câu, còn với quy tắc khác, nó viết ra văn bản đa dạng. Temperature, top-k và top-p là những thiết lập phổ biến nhất của việc chọn này, và bài này giải thích từng cái làm gì. Bạn chỉnh chúng mỗi khi tự chạy một mô hình. Một số dịch vụ trực tuyến không còn cho bạn thay đổi chúng với các mô hình suy luận (reasoning, loại mô hình viết ra phần suy nghĩ trước khi trả lời).

**Cần biết trước:** [[Language Models]] · [[Softmax]] · [[Entropy]] · [[Random Variables and Distributions]] · [[Tokenization]]<br>**Đọc tiếp:** [[Reasoning and Chain-of-Thought]] · [[RLHF and DPO]] · [[KV Cache]] · [[Inference Serving]]
{: .nb-path}

## Độ hợp lý và độ đa dạng {#likelihood-versus-diversity}
Ta muốn hai điều kéo về hai phía ngược nhau.

- **Độ hợp lý** (likelihood) là xác suất mà mô hình gán cho văn bản. Văn bản có độ hợp lý rất thấp thường là vô nghĩa, nên ta muốn nó đủ cao.
- **Độ đa dạng** (diversity) nghĩa là văn bản phong phú, và câu trả lời thứ hai cho cùng một prompt (đoạn văn bản đưa vào mô hình) có thể khác câu thứ nhất. Nếu lúc nào cũng chọn token tiếp theo có xác suất cao nhất, mọi câu trả lời cho cùng một prompt đều giống nhau, và văn bản dài dễ rơi vào vòng lặp: "Tôi không biết. Tôi không biết. ..."

Có hai nhóm phương pháp. Các phương pháp **tìm kiếm** (greedy, beam search) tìm một văn bản có độ hợp lý cao. Các phương pháp **lấy mẫu** (sampling) rút token tiếp theo một cách ngẫu nhiên, sao cho một token có xác suất 0.2 được rút 20% số lần. Top-k và top-p là những dạng lấy mẫu trước hết loại bỏ các token rất khó xảy ra, gọi là **đuôi** của phân phối, vì rút phải một token như vậy thường làm văn bản kém đi.

## Ví dụ xuyên suốt: "The cat sat on the" {#a-running-example-the-cat-sat-on-the}
Một mô hình đọc prompt "The cat sat on the" ("Con mèo ngồi trên...") và cho mỗi token trong bộ từ vựng một điểm số, gọi là **logit**. Ta viết $$z_v$$ là logit của token $$v$$. [[Softmax]] biến các logit thành các xác suất $$p_v$$. Bảng dưới có 8 token, với các logit đặt ra cho ví dụ này; ta coi như đây là toàn bộ bộ từ vựng. $$T$$ là temperature, được giải thích bên dưới; $$T = 1$$ là softmax thông thường.

| token | mat | floor | couch | bed | roof | table | moon | piano |
|---|---|---|---|---|---|---|---|---|
| logit $$z$$ | 3.2 | 2.6 | 2.1 | 1.9 | 1.0 | 0.8 | −0.5 | −1.0 |
| $$p$$ với $$T = 1$$ | 0.417 | 0.229 | 0.139 | 0.114 | 0.046 | 0.038 | 0.010 | 0.006 |
| $$p$$ với $$T = 0.5$$ | 0.663 | 0.200 | 0.073 | 0.049 | 0.008 | 0.005 | 0.000 | 0.000 |
| $$p$$ với $$T = 2$$ | 0.266 | 0.197 | 0.154 | 0.139 | 0.089 | 0.080 | 0.042 | 0.033 |

Để có hàng $$T = 1$$, ta lấy hàm mũ của từng logit: $$e^{z} = (24.53, 13.46, 8.17, 6.69, 2.72, 2.23, 0.61, 0.37)$$. Tổng bằng $$58.77$$. Chia từng số cho tổng, chẳng hạn $$24.53 / 58.77 = 0.417$$ cho "mat" (tấm thảm). Mọi phép tính về sau dùng các xác suất chưa làm tròn, nên tổng của các số đã làm tròn có thể lệch 0.001.

## Greedy và beam search {#greedy-and-beam-search}
**Greedy decoding (giải mã tham lam)** luôn chọn token có xác suất cao nhất, ở đây là "mat" (0.417). Viết bằng ký hiệu, $$x_{t+1} = \arg\max_v p_v$$: token tiếp theo $$x_{t+1}$$ là $$v$$ có $$p_v$$ lớn nhất. Cách này không có yếu tố ngẫu nhiên và không tốn thêm phép tính nào. Nhưng chọn token tốt nhất ở từng bước không phải lúc nào cũng cho chuỗi có xác suất cao nhất. Hình 1 cho thấy một trường hợp như vậy.

**Beam search.** Greedy chốt ngay một token và không quay lại được. Beam search thì giữ $$B$$ chuỗi dở dang tốt nhất, gọi là các beam:

1. Mở rộng mỗi beam bằng mọi token kế tiếp có thể có.
2. Chấm điểm mỗi chuỗi dài hơn bằng tổng log-xác suất $$\sum_t \log p(x_t \mid x_{<t})$$ của nó: cộng, trên mọi token của chuỗi, log của xác suất token đó khi biết các token đứng trước.
3. Giữ lại $$B$$ chuỗi có điểm cao nhất rồi lặp lại.

Trong Hình 1 với $$B = 2$$, bước đầu giữ "nice" (0.5) và "dog" (0.4), bỏ "car" (0.1). Bước thứ hai so sánh mọi phần tiếp theo của cả hai: tốt nhất là "dog has" với $$0.4 \times 0.9 = 0.36$$ và "nice woman" với $$0.5 \times 0.4 = 0.20$$. Greedy đã bỏ "dog" từ trước, nên chỉ tìm được chuỗi thứ hai.

Với $$B = 1$$, beam search chính là greedy. Nó hợp với các bài toán có một đáp án đúng, như dịch máy và nhận dạng tiếng nói. Khi có nhiều câu trả lời khác nhau đều ổn, chẳng hạn viết truyện, nó hay cho ra văn bản chung chung và lặp lại; phần sau sẽ giải thích vì sao.

Nó cũng ưu tiên các đầu ra ngắn, vì mỗi token thêm vào lại cộng một log-xác suất âm. Trong Hình 1, "dog has" có điểm $$\ln 0.36 = -1.02$$. Thêm token thứ ba có xác suất 0.8 làm điểm giảm xuống $$\ln(0.36 \times 0.8) = -1.24$$, dù đó là một token tốt. Cách khắc phục thường dùng là chuẩn hóa theo độ dài, chẳng hạn chia tổng log-xác suất cho số token (hoặc cho một lũy thừa của số token). Hai điểm số trở thành $$-1.02 / 2 = -0.51$$ và $$-1.24 / 3 = -0.41$$, và giờ chuỗi dài hơn thắng.

<figure class="nb-fig">
<svg viewBox="0 0 560 260" width="560" role="img" aria-label="Cây tìm kiếm sau từ The: greedy chọn nice rồi woman với xác suất 0.20, beam search với độ rộng 2 tìm ra dog has với xác suất 0.36">
<line class="c2 thick" x1="74" y1="130" x2="196" y2="60"/>
<text class="ts tc" x="135.0" y="90.0">0.5</text>
<line class="c1 thick" x1="74" y1="130" x2="196" y2="150"/>
<text class="ts tc" x="135.0" y="135.0">0.4</text>
<line class="ax" x1="74" y1="130" x2="196" y2="220"/>
<text class="ts tc" x="135.0" y="170.0">0.1</text>
<line class="c2 thick" x1="222" y1="60" x2="356" y2="25"/>
<text class="ts tc" x="289.0" y="37.5">0.4</text>
<text class="t" x="420" y="29">0.20</text>
<line class="ax" x1="222" y1="60" x2="356" y2="60"/>
<text class="ts tc" x="289.0" y="55.0">0.3</text>
<text class="t" x="420" y="64">0.15</text>
<line class="ax" x1="222" y1="60" x2="356" y2="95"/>
<text class="ts tc" x="289.0" y="72.5">0.3</text>
<text class="t" x="420" y="99">0.15</text>
<line class="c1 thick" x1="222" y1="150" x2="356" y2="150"/>
<text class="ts tc" x="289.0" y="145.0">0.9</text>
<text class="t" x="420" y="154">0.36</text>
<line class="ax" x1="222" y1="150" x2="356" y2="182"/>
<text class="ts tc" x="289.0" y="161.0">0.05</text>
<text class="t" x="420" y="186">0.02</text>
<rect class="fb" x="28.0" y="117" width="44" height="22" rx="4"/><rect class="cm" x="28.0" y="117" width="44" height="22" rx="4"/><text class="t tc" x="50" y="133">The</text>
<rect class="fb" x="194.0" y="47" width="52" height="22" rx="4"/><rect class="c2" x="194.0" y="47" width="52" height="22" rx="4"/><text class="t tc" x="220" y="63">nice</text>
<rect class="fb" x="198.0" y="137" width="44" height="22" rx="4"/><rect class="c1" x="198.0" y="137" width="44" height="22" rx="4"/><text class="t tc" x="220" y="153">dog</text>
<rect class="fb" x="198.0" y="207" width="44" height="22" rx="4"/><rect class="cm" x="198.0" y="207" width="44" height="22" rx="4"/><text class="t tc" x="220" y="223">car</text>
<rect class="fb" x="350.0" y="12" width="60" height="22" rx="4"/><rect class="c2" x="350.0" y="12" width="60" height="22" rx="4"/><text class="t tc" x="380" y="28">woman</text>
<rect class="fb" x="350.0" y="47" width="60" height="22" rx="4"/><rect class="cm" x="350.0" y="47" width="60" height="22" rx="4"/><text class="t tc" x="380" y="63">house</text>
<rect class="fb" x="358.0" y="82" width="44" height="22" rx="4"/><rect class="cm" x="358.0" y="82" width="44" height="22" rx="4"/><text class="t tc" x="380" y="98">guy</text>
<rect class="fb" x="358.0" y="137" width="44" height="22" rx="4"/><rect class="c1" x="358.0" y="137" width="44" height="22" rx="4"/><text class="t tc" x="380" y="153">has</text>
<rect class="fb" x="354.0" y="169" width="52" height="22" rx="4"/><rect class="cm" x="354.0" y="169" width="52" height="22" rx="4"/><text class="t tc" x="380" y="185">runs</text>
<text class="ts" x="420" y="10">P(chuỗi)</text>
<text class="ts" x="196" y="244">…(không mở rộng)</text>
<rect class="f2" x="300" y="226" width="10" height="10"/><text class="ts" x="314" y="235">greedy: nice woman (0.20)</text>
<rect class="f1" x="300" y="242" width="10" height="10"/><text class="ts" x="314" y="251">beam, độ rộng 2: dog has (0.36)</text>
</svg>
<figcaption>Hình 1. Giải mã greedy chọn "nice" (0.5) và kết thúc với một chuỗi có xác suất 0.5 × 0.4 = 0.20. Beam search với hai beam giữ thêm "dog" (0.4), mà phần tiếp theo "has" có xác suất 0.9, nên tìm được 0.4 × 0.9 = 0.36. Hình chỉ vẽ một số nhánh.
<span class="nb-credit">Nguồn: ví dụ lấy từ von Platen (2020), <a href="https://huggingface.co/blog/how-to-generate">How to generate text</a>, blog của Hugging Face. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Vì sao giải mã theo độ hợp lý cực đại lại hay tự lặp {#why-likelihood-maximizing-decoding-repeats-itself}
Sự lặp lại không phải là bug của riêng một mô hình nào; nó là hệ quả của những gì mô hình đã học và của việc luôn chọn token đứng đầu.

1. **Trong dữ liệu huấn luyện, chép lại là một lựa chọn an toàn.** Văn bản thật hay lặp lại tên riêng, cụm từ và tên biến trong code, nên mô hình học được rằng một token đã xuất hiện trong ngữ cảnh thì nhiều khả năng sẽ xuất hiện lại. [[Attention]] nhìn lại được mọi token trước đó, nên mạng có thể tìm xem lần trước điều gì đã đứng tiếp theo rồi dự đoán lại đúng như vậy.
2. **Vòng lặp tự nuôi chính nó.** Giả sử giải mã greedy sinh ra một câu một lần. Giờ câu đó đã nằm trong ngữ cảnh, nên việc lặp lại nó có xác suất cao hơn lần đầu. Sau lần thứ hai, ngữ cảnh chứa câu đó hai lần, và xác suất của nó lại tăng lên. Holtzman và cộng sự (2020) đã đo điều này: xác suất của một cụm từ bị lặp tăng lên sau mỗi lần lặp. Greedy và beam search luôn chọn phương án đứng đầu, nên một khi vòng lặp đã là phần tiếp theo có khả năng cao nhất, chúng không bao giờ thoát ra được.
3. **Văn bản của con người không phải là văn bản có độ hợp lý cực đại.** Con người thường xuyên chọn những từ *không* phải token tiếp theo có xác suất cao nhất. Phải như vậy, vì một văn bản mà từ nào cũng đoán trước được thì chẳng cho người đọc biết thêm điều gì. Holtzman và cộng sự cho thấy xác suất mà mô hình gán cho từng token của văn bản do người viết lúc lên lúc xuống và thường thấp, còn với văn bản do beam search sinh ra thì luôn ở gần 1 (Hình 2). Vậy văn bản có độ hợp lý cao nhất không giống văn bản mà con người viết.

<figure class="nb-fig">
<img src="/assets/img/notebook/decoding-beam-vs-human-probability.png" alt="Biểu đồ đường có tiêu đề Beam Search Text is Less Surprising: xác suất theo từng token qua 100 bước. Đường beam search nằm gần 1 với vài chỗ trũng nhỏ; đường văn bản của người nhảy qua lại giữa gần 0 và gần 1. Bên dưới, phần tiếp theo do beam search sinh ra lặp lại cụm 'to provide an overview of the current state-of-the-art in the field of computer vision and machine learning' bốn lần, còn phần tiếp theo do người viết là một bài đánh giá sản phẩm đa dạng." width="440" loading="lazy">
<figcaption>Hình 2. Xác suất mà một mô hình ngôn ngữ gán cho từng token của hai phần tiếp theo của cùng một ngữ cảnh. Beam search (xanh dương) luôn ở gần xác suất 1 và rơi vào vòng lặp, lặp đi lặp lại một cụm từ; văn bản do người viết (cam) thường xuyên dùng những token mà mô hình đánh giá là khó xảy ra.
<span class="nb-credit">Nguồn: Holtzman et al. (2020), <a href="https://arxiv.org/abs/1904.09751">The Curious Case of Neural Text Degeneration</a>, Fig. 2.</span></figcaption>
</figure>

Lấy mẫu phá được vòng lặp. Giả sử ở mỗi bước, token lặp lại có xác suất 0.9. Greedy lần nào cũng chọn nó, còn lấy mẫu chọn một token khác trong 10% số bước, nên xác suất đã thoát khỏi vòng lặp sau 10 bước là $$1 - 0.9^{10} = 0.65$$. Đó là lý do các mô hình chat dùng lấy mẫu, còn các phương pháp tìm kiếm (greedy, beam) được dành cho những đầu ra ngắn chỉ có một đáp án đúng, chẳng hạn một câu dịch. Các lời giải dài, viết từng bước, cũng được sinh bằng lấy mẫu, dù bài toán chỉ có một đáp án. Nhóm tác giả DeepSeek-R1, một mô hình viết ra phần suy luận trước khi trả lời, khuyên dùng temperature 0.6 để tránh lặp vô tận.

**Phạt lặp (repetition penalty).** Một cách khác để chặn vòng lặp là hạ logit, trước softmax, của những token đã xuất hiện trong đầu ra. *Presence penalty* trừ một lượng cố định cho mọi token đã từng xuất hiện. *Frequency penalty* trừ lượng đó một lần cho mỗi lần token đã xuất hiện. Cả hai cũng phạt những lần lặp cần thiết, chẳng hạn một tên biến trong code.

## Temperature {#temperature}
Lấy mẫu từ $$p$$ tức là dùng nguyên các xác suất của mô hình. Có lúc bạn muốn văn bản an toàn hơn, với nhiều xác suất hơn dồn vào các token đứng đầu; có lúc lại muốn văn bản đa dạng hơn, với xác suất trải rộng ra. **Temperature** $$T$$ là một con số điều khiển việc này.

Nó tác động lên khoảng chênh giữa các logit. "mat" có logit 3.2 và "floor" có 2.6, chênh nhau 0.6, nên "mat" có xác suất gấp $$e^{0.6} = 1.82$$ lần "floor". Nếu khoảng chênh tăng gấp đôi thành 1.2, con số là $$e^{1.2} = 3.32$$ lần. Nếu khoảng chênh giảm một nửa còn 0.3, chỉ còn $$e^{0.3} = 1.35$$ lần.

Để thay đổi mọi khoảng chênh cùng lúc, chia mọi logit cho $$T > 0$$ trước softmax:

$$
p_v(T) = \frac{\exp(z_v / T)}{\sum_{u} \exp(z_u / T)} .
$$

Tổng ở mẫu số chạy qua mọi token $$u$$ của bộ từ vựng.

Với hai token bất kỳ, tổng ở mẫu số triệt tiêu, và tỷ số xác suất của chúng chỉ phụ thuộc vào khoảng chênh chia cho $$T$$:

$$
\frac{p_i(T)}{p_j(T)} = \exp\!\left(\frac{z_i - z_j}{T}\right) .
$$

- $$T < 1$$ kéo giãn mọi khoảng chênh và làm phân phối nhọn hơn ($$T = 0.5$$ tăng gấp đôi các khoảng chênh). Khi $$T \to 0$$, toàn bộ xác suất dồn về token đứng đầu, tức là greedy.
- $$T > 1$$ thu hẹp mọi khoảng chênh và làm phân phối phẳng hơn ($$T = 2$$ giảm một nửa các khoảng chênh). Khi $$T \to \infty$$, mọi khoảng chênh biến mất và mọi token đều có xác suất như nhau.

Temperature không bao giờ thay đổi *thứ hạng* của các token, chỉ thay đổi lượng xác suất mà các token đứng đầu nhận được. Cái tên này đến từ vật lý. Cũng công thức đó, với $$-z_v$$ là năng lượng, cho xác suất của từng trạng thái của một hệ vật lý (phân phối Boltzmann): một hệ nóng đi qua nhiều trạng thái, còn một hệ lạnh ở yên trong các trạng thái có năng lượng thấp nhất.

Giờ hãy nhìn lại bảng của ví dụ con mèo. Với $$T = 0.5$$, "mat" tăng từ 0.417 lên 0.663. Với $$T = 2$$, nó giảm còn 0.266, và "piano" tăng từ 0.006 lên 0.033. [[Entropy]] $$-\sum_v p_v \ln p_v$$ đo mức trải rộng của một phân phối. Nó bằng 1.01 nat khi $$T = 0.5$$, 1.57 khi $$T = 1$$ và 1.90 khi $$T = 2$$.

Lưu ý rằng $$T = 0$$ không phải là một temperature thật (nó sẽ dẫn tới phép chia cho 0). Các dịch vụ chấp nhận giá trị này coi nó là greedy. Ngay cả khi đó, một server vẫn có thể trả về các văn bản khác nhau cho cùng một prompt. Nguyên nhân chính là server xử lý nhiều yêu cầu cùng lúc, thành một batch. Máy tính lưu số thập phân với độ chính xác có hạn, nên một tổng có thể thay đổi ở những chữ số cuối khi cộng theo thứ tự khác: trong Python, `(0.1 + 0.2) + 0.3` cho 0.6000000000000001, còn `0.1 + (0.2 + 0.3)` cho 0.6 ([[Reproducibility]]). Thứ tự cộng phụ thuộc vào kích thước batch, mà kích thước này thay đổi theo số người dùng. Nếu hai token có logit gần như bằng nhau, một thay đổi nhỏ xíu như vậy có thể đảo thứ hạng của chúng. Chỉ cần đảo một lần là đủ, vì mọi token về sau đều phụ thuộc vào nó. Trong một thử nghiệm, 1,000 câu trả lời greedy cho cùng một prompt có tới 80 phiên bản khác nhau. Với các chương trình con trên GPU (kernel) được viết lại sao cho kích thước batch không làm thay đổi kết quả, cả 1,000 lần đều giống hệt nhau (He và Thinking Machines Lab, 2025).

## Top-k, top-p và min-p {#top-k-top-p-and-min-p}
Vì sao phải cắt đuôi? Bộ từ vựng có hàng chục nghìn token. Ở mỗi bước, phần lớn trong số đó hoàn toàn không hợp. Mỗi token như vậy có xác suất rất nhỏ, nhưng chúng nhiều đến mức các xác suất cộng lại thành đáng kể. Giả sử các token không hợp có tổng xác suất 1% ở mỗi bước. Xác suất không rút phải token nào như thế trong 300 bước là $$0.99^{300} = 0.05$$, nên xác suất rút phải ít nhất một token là $$1 - 0.05 = 0.95$$. Chỉ một token tồi cũng có thể làm hỏng phần còn lại của văn bản, vì mô hình viết tiếp từ chính token ấy. Cắt bớt (truncation) đặt xác suất của phần đuôi về 0 và chỉ giữ tính ngẫu nhiên giữa các token hợp lý.

**Lấy mẫu top-k.** Chỉ giữ $$k$$ token có xác suất cao nhất và đặt xác suất của phần còn lại về 0. Các token được giữ giờ có tổng nhỏ hơn 1, nên ta chia từng xác suất cho tổng của chúng (gọi là **chuẩn hóa lại**). Sau đó lấy mẫu.

Với con mèo và $$k = 3$$: giữ mat, floor và couch, có tổng $$0.417 + 0.229 + 0.139 = 0.786$$. Chuẩn hóa lại: $$(0.417, 0.229, 0.139) / 0.786 = (0.531, 0.292, 0.177)$$.

Vấn đề là $$k$$ như nhau ở mọi bước. Khi chỉ có một token hợp lý, $$k = 3$$ vẫn giữ hai token tồi. Khi có hai mươi token đều ổn, nó cắt mất mười bảy token.

**Lấy mẫu top-p (nucleus sampling).** Chọn một số $$p$$ từ 0 đến 1. Đi từ token có xác suất cao nhất trở xuống và cộng dồn các xác suất cho đến khi tổng đạt tới $$p$$. Giữ lại các token đã cộng; tập $$S_p$$ này gọi là nucleus (hạt nhân). Chuẩn hóa lại rồi lấy mẫu. Trong công thức, $$p_v$$ là xác suất của token $$v$$, $$p$$ không có chỉ số là con số đã chọn, còn $$\tilde p_v$$ là xác suất mới:

$$
\sum_{v \in S_p} p_v \ge p, \qquad \tilde p_v = \frac{p_v}{\sum_{u \in S_p} p_u} \ \text{ for } v \in S_p, \qquad \tilde p_v = 0 \ \text{ otherwise}.
$$

Kích thước của tập này thay đổi theo từng bước: chỉ một hai token khi mô hình chắc chắn, hàng chục token khi nó phân vân (Hình 3). Các thiết lập phổ biến là $$T$$ từ 0.6 đến 1 cùng $$p$$ từ 0.8 đến 0.95. Các mô hình mở thường kèm sẵn giá trị khuyến nghị trong file `generation_config.json`; hãy bắt đầu từ đó. Các thư viện thường áp dụng temperature trước, rồi đến top-k, rồi đến top-p, nhưng không phải lúc nào cũng vậy: theo mặc định, llama.cpp, một chương trình phổ biến để chạy mô hình trên máy của bạn, áp dụng temperature sau cùng. Khi đó top-p nhìn vào các xác suất ở $$T = 1$$ và có thể giữ lại những token khác, nên cùng một thiết lập có thể cho kết quả khác nhau ở hai công cụ.

<figure class="nb-fig">
<img src="/assets/img/notebook/decoding-flat-vs-peaked-distribution.png" alt="Hai phân phối token tiếp theo. Bên trái, phẳng: sau 'She said, I never' các ứng viên thought, knew, had, saw, did, said, wanted, told, liked và nhiều từ khác đều có xác suất dưới 0.08. Bên phải, nhọn: sau 'I ate the pizza while it was still' token hot có xác suất khoảng 0.8, còn cooling, warm, on, heating và các token khác có xác suất rất nhỏ." width="680" loading="lazy">
<figcaption>Hình 3. Phân phối token tiếp theo từ một mô hình thật trong hai ngữ cảnh. Sau "She said, 'I never" ("Cô ấy nói: 'Tôi chưa bao giờ"), nhiều động từ đều hợp lý và mỗi từ có xác suất dưới 8%, nên một k nhỏ sẽ cắt mất các lựa chọn tốt; sau "I ate the pizza while it was still" ("Tôi ăn pizza khi nó vẫn còn"), một token chiếm khoảng 80%, nên cùng giá trị k đó lại để lọt các lựa chọn tồi. Một nucleus với p = 0.9 giữ nhiều token ở bên trái và chỉ vài token ở bên phải.
<span class="nb-credit">Nguồn: Holtzman et al. (2020), <a href="https://arxiv.org/abs/1904.09751">The Curious Case of Neural Text Degeneration</a>, Fig. 5.</span></figcaption>
</figure>

Với con mèo và $$p = 0.8$$: các tổng cộng dồn là 0.417, 0.647, 0.786, 0.899, ... Ba token mới đạt 0.786, chưa tới 0.8, nên nucleus gồm bốn token đầu: mat, floor, couch và bed (tổng 0.899). Chuẩn hóa lại: $$(0.417, 0.229, 0.139, 0.114) / 0.899 = (0.464, 0.255, 0.155, 0.127)$$. Các token từ "roof" đến "piano" sẽ không bao giờ được chọn.

**Lấy mẫu min-p.** Một quy tắc mới hơn và đơn giản hơn: giữ mọi token có xác suất ít nhất bằng một tỷ lệ $$p_{\min}$$ của xác suất token đứng đầu,

$$
S = \{\, v : p_v \ge p_{\min} \cdot \max_u p_u \,\} .
$$

Ở đây $$S$$ là tập các token được giữ và $$\max_u p_u$$ là xác suất của token đứng đầu. Lấy $$p_{\min} = 0.1$$. Nếu token đứng đầu có 0.9, ngưỡng là $$0.1 \times 0.9 = 0.09$$ và chỉ ít token còn lại. Nếu token đứng đầu chỉ có 0.2, ngưỡng hạ xuống 0.02 và nhiều token có thể được giữ. Top-p cũng tự điều chỉnh, nhưng khi phân phối trải rộng, nó có thể phải lấy rất nhiều token khó xảy ra mới đạt tới $$p$$; min-p so từng token với token tốt nhất và loại những token đó. Các tác giả của min-p cho biết ở temperature cao, văn bản với min-p có nghĩa hơn so với top-p. Một phân tích lại chính các thí nghiệm của họ thì kết luận rằng nó không hơn các cách lấy mẫu khác khi mọi cách đều được tinh chỉnh công phu như nhau (Schaeffer và cộng sự, 2025).

Với con mèo và $$p_{\min} = 0.1$$, ngưỡng là $$0.1 \times 0.417 = 0.042$$. "roof" (0.046) vừa vượt qua, còn "table" (0.038) thì không, nên năm token được giữ với tổng 0.946. Khi $$T = 0.5$$, token đứng đầu có 0.663, ngưỡng tăng lên 0.066 và chỉ còn ba token (0.663, 0.200 và 0.073).

<figure class="nb-fig">
<div class="nb-widget" data-widget="sampling" data-config='{"tokens":["mat","floor","couch","bed","roof","table","moon","piano"],"logits":[3.2,2.6,2.1,1.9,1.0,0.8,-0.5,-1.0],"temperature":1,"top_k":0,"top_p":1}'></div>
<figcaption>Thử xem: phân phối token tiếp theo cho "The cat sat on the". Hãy tính lại các con số ở trên (T = 0.5; rồi đưa T về 1 và thử riêng từng cái, k = 3 và p = 0.8), sau đó bấm nút "Lấy mẫu" vài lần với T = 2, có và không có top-p, để thấy phần đuôi được chọn thường xuyên đến mức nào.</figcaption>
</figure>

**Giải mã có ràng buộc (constrained decoding).** Loại bỏ token rồi chuẩn hóa lại còn dùng được để ép đầu ra theo một định dạng. Trên thực tế, logit của các token bị cấm được đặt bằng $$-\infty$$; vì $$e^{-\infty} = 0$$, softmax khi đó cho chúng xác suất 0. Giả sử đầu ra phải là JSON hợp lệ, một định dạng văn bản để ghi dữ liệu với quy tắc cố định về dấu ngoặc và dấu nháy. Một chương trình nhỏ đi theo các quy tắc này, ở mỗi bước biết token nào được phép đứng tiếp theo, và loại mọi token khác trước khi lấy mẫu (Willard và Louf, 2023). Nếu con mèo chỉ được ngồi trên "bed" hoặc "table", xác suất 0.114 và 0.038 của chúng trở thành $$0.114 / 0.152 = 0.75$$ và $$0.038 / 0.152 = 0.25$$, trong đó 0.152 là tổng của hai xác suất, còn "mat" bị loại dù có khả năng cao đến đâu. Các dịch vụ mô hình trực tuyến cung cấp cách này dưới tên "structured outputs" (đầu ra có cấu trúc): bạn đưa vào một schema, tức bản mô tả các trường mà câu trả lời phải có. Cách này đảm bảo hình thức chứ không đảm bảo nội dung: một trường đúng định dạng vẫn có thể chứa giá trị sai.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Ba token có xác suất $$(0.5, 0.3, 0.2)$$. Lấy mẫu top-p với $$p = 0.75$$ giữ lại những token nào, với xác suất bao nhiêu?</summary>

Tổng tích lũy là 0.5 rồi 0.8. Riêng token đầu chưa đạt 0.75, nên nucleus gồm hai token đầu, có tổng xác suất 0.8. Chuẩn hóa lại: $$(0.5, 0.3)/0.8 = (0.625, 0.375)$$, còn token thứ ba không bao giờ được chọn.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Logit của hai token chênh nhau 1. Tỉ lệ cược giữa chúng ở $$T = 1$$ và ở $$T = 0.5$$ là bao nhiêu, và hạ temperature có làm đổi token khả dĩ nhất không?</summary>

Tỉ lệ cược, tức xác suất của token thứ nhất chia cho xác suất của token thứ hai, là $$e^{1} \approx 2.72$$ ở $$T = 1$$ và $$e^{2} \approx 7.39$$ ở $$T = 0.5$$, vì chia cho $$T$$ làm khoảng cách tăng gấp đôi. Temperature chỉ kéo giãn hay co lại các khoảng cách nên thứ hạng không bao giờ đổi; nó chỉ đổi lượng xác suất dồn vào các token đứng đầu (xem [Temperature](#temperature)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn cần một hệ thống dịch câu và một hệ thống nghĩ ra tên sản phẩm. Mỗi hệ thống nên dùng cách giải mã nào?</summary>

Dịch gần như chỉ có một đáp án đúng, nên hợp với tìm kiếm: beam search có chuẩn hóa theo độ dài, hoặc greedy. Nghĩ tên sản phẩm cần sự đa dạng, nên hãy lấy mẫu, chẳng hạn $$T$$ từ 0.7 đến 1 và top-p từ 0.9 đến 0.95, để vừa giữ được sự phong phú giữa các token hợp lý vừa cắt bỏ phần đuôi vô nghĩa (xem [Top-k, top-p và min-p](#top-k-top-p-and-min-p)).

</details>

## Tìm hiểu thêm {#learn-more}
- [Holtzman et al., The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751): vì sao giải mã theo độ hợp lý cực đại làm văn bản bị thoái hóa, và nucleus sampling (top-p).
- [CS224n NLP with Deep Learning, winter 2023](https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1234/): bài giảng về sinh ngôn ngữ tự nhiên (các thuật toán giải mã).
- [Dive into Deep Learning, Decoding and Generation](https://d2l.ai/chapter_recurrent-neural-networks/decoding.html): giải mã greedy, beam search và lấy mẫu, kèm code.
- [von Platen, How to generate text](https://huggingface.co/blog/how-to-generate): greedy, beam search, top-k và top-p với thư viện Transformers; ví dụ trong Hình 1 lấy từ đây.
- [Willard and Louf, Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702): giải mã có ràng buộc bằng biểu thức chính quy và ngữ pháp.
- [He and Thinking Machines Lab, Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/): vì sao $$T = 0$$ không tái lập được trên một server đông yêu cầu, và cách khắc phục.
