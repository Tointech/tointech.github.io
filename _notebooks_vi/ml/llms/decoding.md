---
title: Decoding and Sampling
author: Claude (AI)
subtitle: "Giải mã và lấy mẫu"
status: seed
updated: 2026-12-25
order: 5
tags: [llms, inference]
aliases: [Temperature, Top-p, Top-k, Beam Search]
---
> **Vì sao quan trọng?** Một [[Language Model]] chỉ cho bạn một phân phối xác suất trên token tiếp theo. Cách bạn biến phân phối đó thành văn bản thật, tức chiến lược giải mã (decoding), ảnh hưởng đến đầu ra không kém gì bản thân mô hình: cùng một bộ trọng số có thể cho ra văn bản lặp lại nhạt nhẽo, câu trả lời chính xác và sắc gọn, hay văn xuôi giàu sáng tạo. Temperature, top-k và top-p là những núm vặn kinh điển: bạn chỉnh chúng mỗi khi tự chạy một mô hình, dù nhiều mô hình suy luận (reasoning) dùng qua API không còn cho bạn thay đổi chúng.

**Cần biết trước:** [[Language Models]] · [[Softmax]] · [[Entropy]] · [[Random Variables and Distributions]] · [[Tokenization]]<br>**Đọc tiếp:** [[Reasoning and Chain-of-Thought]] · [[RLHF and DPO]] · [[KV Cache]] · [[Inference Serving]]
{: .nb-path}

## Độ hợp lý và độ đa dạng {#likelihood-versus-diversity}
Có hai mục tiêu kéo về hai phía ngược nhau. **Độ hợp lý** (likelihood): ta muốn văn bản mà mô hình coi là có xác suất cao, để nó mạch lạc và đúng. **Độ đa dạng** (diversity): nếu lúc nào cũng chọn đúng một phần tiếp theo có xác suất cao nhất, văn bản sẽ nhạt và lặp lại (nó rơi vào vòng lặp: "Tôi không biết. Tôi không biết. ..."), và mọi câu trả lời cho cùng một prompt đều giống hệt nhau.

Các phương pháp tìm kiếm (greedy, beam) theo đuổi độ hợp lý. Các phương pháp lấy mẫu (sampling) rút ngẫu nhiên từ phân phối, còn các mẹo cắt bớt (top-k, top-p) loại bỏ cái đuôi dài gồm những token rất khó xảy ra, nơi chứa phần lớn những thứ vô nghĩa, trong khi vẫn giữ tính ngẫu nhiên giữa các token hợp lý.

## Ví dụ xuyên suốt: "The cat sat on the" {#a-running-example-the-cat-sat-on-the}
Trong cả bài, $$z \in \mathbb{R}^V$$ là các logit của token tiếp theo và $$p = \operatorname{softmax}(z)$$.

Prompt: "The cat sat on the" ("Con mèo ngồi trên..."). Logit của mô hình cho 8 token tiếp theo có khả năng cao nhất (coi như đây là toàn bộ bộ từ vựng):

| token | mat | floor | couch | bed | roof | table | moon | piano |
|---|---|---|---|---|---|---|---|---|
| logit $$z$$ | 3.2 | 2.6 | 2.1 | 1.9 | 1.0 | 0.8 | −0.5 | −1.0 |
| $$p$$ với $$T = 1$$ | 0.417 | 0.229 | 0.139 | 0.114 | 0.046 | 0.038 | 0.010 | 0.006 |
| $$p$$ với $$T = 0.5$$ | 0.663 | 0.200 | 0.073 | 0.049 | 0.008 | 0.005 | 0.000 | 0.000 |
| $$p$$ với $$T = 2$$ | 0.266 | 0.197 | 0.154 | 0.139 | 0.089 | 0.080 | 0.042 | 0.033 |

Với $$T = 1$$: $$e^{z} = (24.53, 13.46, 8.17, 6.69, 2.72, 2.23, 0.61, 0.37)$$, tổng bằng $$58.77$$; chia cho tổng ta được hàng thứ hai. Greedy chọn "mat" (tấm thảm). Các hàng còn lại được dùng trong phần temperature bên dưới.

## Greedy và beam search {#greedy-and-beam-search}
**Greedy decoding (giải mã tham lam).** $$x_{t+1} = \arg\max_v p_v$$. Cách này tất định và rẻ, nhưng chọn cái tốt nhất ở từng bước có thể dẫn tới cả chuỗi kém hơn (Hình 1).

**Beam search.** Giữ $$B$$ chuỗi dở dang tốt nhất theo tổng log-xác suất $$\sum_t \log p(x_t \mid x_{<t})$$. Ở mỗi bước, mở rộng mọi beam bằng mọi token rồi giữ lại $$B$$ chuỗi tốt nhất. Với $$B = 1$$ thì đó chính là greedy. Beam search hợp với các bài toán chỉ có một đáp án đúng (dịch máy, nhận dạng tiếng nói); với việc sinh văn bản mở, nó làm văn bản càng nhạt và càng hay lặp hơn. Vì mỗi token thêm vào lại cộng một log-xác suất âm, beam search ưu tiên các đầu ra ngắn, trừ khi điểm được chuẩn hóa theo độ dài, chẳng hạn chia tổng log-xác suất cho số token (hoặc cho một lũy thừa của số token).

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
<figcaption>Hình 1. Giải mã greedy chọn "nice" (0.5) và kết thúc với một chuỗi có xác suất 0.5 × 0.4 = 0.20. Beam search với hai beam giữ thêm "dog" (0.4), mà phần tiếp theo "has" gần như chắc chắn, nên tìm được 0.4 × 0.9 = 0.36. Hình chỉ vẽ một số nhánh.
<span class="nb-credit">Nguồn: ví dụ lấy từ von Platen (2020), <a href="https://huggingface.co/blog/how-to-generate">How to generate text</a>, blog của Hugging Face. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Vì sao giải mã theo độ hợp lý cực đại lại hay tự lặp {#why-likelihood-maximizing-decoding-repeats-itself}
Sự lặp lại không phải là bug của riêng một mô hình nào; nó là hệ quả của những gì mô hình đã học và của việc luôn chọn token đứng đầu.

1. **Trong dữ liệu huấn luyện, chép lại là một lựa chọn an toàn.** Văn bản thật hay lặp lại tên riêng, cụm từ và tên biến trong code, nên mô hình học được rằng một token đã xuất hiện trong ngữ cảnh thì nhiều khả năng sẽ xuất hiện lại. Attention khiến việc chép lại trở nên dễ dàng.
2. **Vòng lặp tự nuôi chính nó.** Giả sử giải mã greedy sinh ra một câu một lần. Giờ câu đó đã nằm trong ngữ cảnh, nên việc lặp lại nó có xác suất cao hơn lần đầu. Khi nó đã lặp lại, bằng chứng càng mạnh hơn nữa. Holtzman và cộng sự đã đo điều này: xác suất của một cụm từ bị lặp tăng lên sau mỗi lần lặp, một vòng phản hồi dương. Greedy và beam search luôn chọn phương án đứng đầu, nên một khi vòng lặp đã là phần tiếp theo có khả năng cao nhất, chúng không bao giờ thoát ra được.
3. **Văn bản của con người không phải là văn bản có độ hợp lý cực đại.** Con người thường xuyên chọn những từ *không* phải token tiếp theo có xác suất cao nhất; chính những từ ấy mới mang thông tin. Holtzman và cộng sự cho thấy xác suất theo từng token của văn bản do người viết dao động và thường thấp, trong khi văn bản do beam search sinh ra thì đều đặn nằm ở mức xác suất cao. Vì vậy cực đại hóa độ hợp lý tạo ra một kiểu văn bản bất thường theo cách riêng của nó: quá an toàn, quá chung chung, dễ rơi vào vòng lặp (Hình 2).

<figure class="nb-fig">
<img src="/assets/img/notebook/decoding-beam-vs-human-probability.png" alt="Biểu đồ đường có tiêu đề Beam Search Text is Less Surprising: xác suất theo từng token qua 100 bước. Đường beam search nằm gần 1 với vài chỗ trũng nhỏ; đường văn bản của người nhảy qua lại giữa gần 0 và gần 1. Bên dưới, phần tiếp theo do beam search sinh ra lặp lại cụm 'to provide an overview of the current state-of-the-art in the field of computer vision and machine learning' bốn lần, còn phần tiếp theo do người viết là một bài đánh giá sản phẩm đa dạng." width="440" loading="lazy">
<figcaption>Hình 2. Xác suất mà một mô hình ngôn ngữ gán cho từng token của hai phần tiếp theo của cùng một ngữ cảnh. Beam search (xanh dương) luôn ở gần xác suất 1 và rơi vào vòng lặp, lặp đi lặp lại một cụm từ; văn bản do người viết (cam) thường xuyên dùng những token mà mô hình đánh giá là khó xảy ra.
<span class="nb-credit">Nguồn: Holtzman et al. (2020), <a href="https://arxiv.org/abs/1904.09751">The Curious Case of Neural Text Degeneration</a>, Fig. 2.</span></figcaption>
</figure>

Lấy mẫu phá được vòng lặp vì ngay cả khi khả năng lặp là 90%, mỗi bước vẫn có 10% cơ hội thoát ra. Đó là lý do các mô hình chat dùng lấy mẫu, còn các phương pháp tìm kiếm (greedy, beam) được dành cho những đầu ra ngắn chỉ có một đáp án đúng, chẳng hạn một câu dịch. Một chuỗi suy luận dài cũng được sinh bằng lấy mẫu, dù bài toán chỉ có một đáp án: chẳng hạn, nhóm tác giả DeepSeek-R1 khuyên dùng $$T = 0.6$$ để tránh lặp vô tận.

**Phạt lặp (repetition penalty).** Một cách chữa vòng lặp thô hơn: trước softmax, hạ logit của những token đã xuất hiện trong đầu ra (hạ một lần, hoặc hạ thêm sau mỗi lần xuất hiện). Các API cung cấp cách này dưới tên presence penalty và frequency penalty. Chúng chống vòng lặp trực tiếp nhưng cũng phạt cả những lần lặp chính đáng, chẳng hạn một tên biến trong code.

## Temperature: co giãn các logit {#temperature-rescaling-the-logits}
Chia các logit cho $$T > 0$$ trước softmax:

$$
p_v(T) = \frac{\exp(z_v / T)}{\sum_{u} \exp(z_u / T)} .
$$

Vì sao phép chia này có tác dụng: softmax chỉ quan tâm đến *hiệu* giữa các logit. Với hai token bất kỳ

$$
\frac{p_i(T)}{p_j(T)} = \exp\!\left(\frac{z_i - z_j}{T}\right) .
$$

Chênh lệch logit 0.6 nghĩa là tỷ lệ cược $$e^{0.6} = 1.82$$ khi $$T = 1$$. Khi $$T = 0.5$$, khoảng chênh thực tế tăng gấp đôi thành 1.2 và tỷ lệ cược thành $$e^{1.2} = 3.32$$; khi $$T = 2$$, khoảng chênh giảm một nửa và tỷ lệ cược còn $$e^{0.3} = 1.35$$. Như vậy $$T < 1$$ kéo giãn mọi khoảng chênh và làm phân phối nhọn hơn (khi $$T \to 0$$, toàn bộ khối xác suất dồn về token đứng đầu: đó là greedy), còn $$T > 1$$ thu hẹp mọi khoảng chênh (khi $$T \to \infty$$, mọi khoảng chênh biến mất: phân phối đều). Temperature không bao giờ thay đổi *thứ hạng* của các token, chỉ thay đổi lượng xác suất mà các token đứng đầu nhận được. Cái tên này đến từ vật lý: đây là phân phối Boltzmann với năng lượng $$-z_v$$, trong đó một hệ nóng đi qua nhiều trạng thái, còn một hệ lạnh nằm yên ở trạng thái năng lượng thấp nhất.

Quay lại con mèo: $$T = 0.5$$ nhân đôi các logit: "mat" tăng lên 0.663 và entropy giảm từ 1.57 xuống 1.01 nat. $$T = 2$$ chia đôi chúng: "piano" tăng từ 0.6% lên 3.3%, entropy 1.90 nat.

Lưu ý rằng $$T = 0$$ không phải là một temperature thật (nó sẽ dẫn tới phép chia cho 0). Các API chấp nhận giá trị này coi nó là greedy, và ngay cả khi đó, một server vẫn có thể trả về các văn bản khác nhau cho cùng một prompt. Nguyên nhân chính là cách gom batch. Tổng các số dấu phẩy động (floating-point) phụ thuộc đôi chút vào thứ tự cộng ([[Reproducibility]]), thứ tự đó phụ thuộc vào số yêu cầu được xử lý cùng lúc, và con số này thay đổi theo tải. Chỉ cần một lần hai token gần ngang nhau bị đảo thứ hạng là đủ, vì mọi token sau đó đều dựa trên token được chọn ở bước ấy. Trong một thử nghiệm, 1,000 lần sinh greedy cho cùng một prompt cho ra 80 phiên bản khác nhau; với các kernel GPU có kết quả không phụ thuộc vào kích thước batch, cả 1,000 lần đều giống hệt nhau (He và Thinking Machines Lab, 2025).

## Cắt đuôi: top-k, top-p và min-p {#cutting-the-tail-top-k-top-p-and-min-p}
Vì sao phải cắt đuôi? Bộ từ vựng có hàng chục nghìn token; phần lớn trong số đó riêng lẻ thì khó xảy ra, nhưng gộp lại thì chiếm một lượng xác suất đáng kể. Nếu cái đuôi rác chỉ chiếm 1% mỗi bước, thì xác suất lấy phải ít nhất một token rác trong 300 bước là $$1 - 0.99^{300} = 0.95$$. Chỉ một token tồi cũng đủ làm hỏng phần còn lại, vì sau đó mô hình sinh tiếp dựa trên chính token ấy. Cắt bớt (truncation) đặt xác suất của phần đuôi về 0 và chỉ giữ tính ngẫu nhiên giữa các token hợp lý.

**Lấy mẫu top-k.** Chỉ giữ $$k$$ token có xác suất cao nhất, đặt phần còn lại về 0, chuẩn hóa lại rồi lấy mẫu. Vấn đề: một giá trị $$k$$ cố định là quá nhiều khi mô hình đã chắc chắn (nó giữ lại cả rác) và quá ít khi có nhiều phần tiếp theo đều ổn.

Với con mèo và $$k = 3$$: giữ mat, floor, couch, với tổng xác suất $$0.417 + 0.229 + 0.139 = 0.786$$. Chuẩn hóa lại: $$(0.417, 0.229, 0.139) / 0.786 = (0.531, 0.292, 0.177)$$.

**Lấy mẫu top-p (nucleus sampling).** Giữ tập *nhỏ nhất* $$S_p$$ gồm các token có xác suất cao nhất sao cho xác suất cộng dồn đạt tới $$p$$, chuẩn hóa lại rồi lấy mẫu:

$$
\sum_{v \in S_p} p_v \ge p, \qquad \tilde p_v = \frac{p_v}{\sum_{u \in S_p} p_u} \ \text{ for } v \in S_p, \qquad \tilde p_v = 0 \ \text{ otherwise}.
$$

Tập này tự điều chỉnh: chỉ một hai token khi mô hình chắc chắn, hàng chục token khi nó phân vân (Hình 3). Các thiết lập phổ biến là $$T$$ từ 0.6 đến 1 cùng $$p$$ từ 0.8 đến 0.95. Các mô hình mở thường kèm sẵn giá trị khuyến nghị trong file `generation_config.json`; hãy bắt đầu từ đó. Các thư viện thường áp dụng temperature trước, rồi đến top-k, rồi đến top-p, nhưng không phải lúc nào cũng vậy: theo mặc định, llama.cpp áp dụng temperature sau cùng, nên cùng một thiết lập có thể cho kết quả khác nhau ở hai công cụ.

<figure class="nb-fig">
<img src="/assets/img/notebook/decoding-flat-vs-peaked-distribution.png" alt="Hai phân phối token tiếp theo. Bên trái, phẳng: sau 'She said, I never' các ứng viên thought, knew, had, saw, did, said, wanted, told, liked và nhiều từ khác đều có xác suất dưới 0.08. Bên phải, nhọn: sau 'I ate the pizza while it was still' token hot có xác suất khoảng 0.8, còn cooling, warm, on, heating và các token khác có xác suất rất nhỏ." width="680" loading="lazy">
<figcaption>Hình 3. Phân phối token tiếp theo từ một mô hình thật trong hai ngữ cảnh. Sau "She said, 'I never" ("Cô ấy nói: 'Tôi chưa bao giờ"), nhiều động từ đều hợp lý và mỗi từ có xác suất dưới 8%, nên một k nhỏ sẽ cắt mất các lựa chọn tốt; sau "I ate the pizza while it was still" ("Tôi ăn pizza khi nó vẫn còn"), một token chiếm khoảng 80%, nên cùng giá trị k đó lại để lọt các lựa chọn tồi. Một nucleus với p = 0.9 giữ nhiều token ở bên trái và chỉ vài token ở bên phải.
<span class="nb-credit">Nguồn: Holtzman et al. (2020), <a href="https://arxiv.org/abs/1904.09751">The Curious Case of Neural Text Degeneration</a>, Fig. 5.</span></figcaption>
</figure>

Với con mèo và $$p = 0.8$$: các tổng cộng dồn là 0.417, 0.647, 0.786, 0.899, ... Ba token mới đạt 0.786, chưa tới 0.8, nên nucleus gồm bốn token đầu (tổng 0.899). Chuẩn hóa lại: $$(0.417, 0.229, 0.139, 0.114) / 0.899 = (0.464, 0.255, 0.155, 0.127)$$. Các token từ "roof" đến "piano" sẽ không bao giờ được chọn.

**Lấy mẫu min-p.** Một quy tắc mới hơn và đơn giản hơn: giữ mọi token có xác suất ít nhất bằng một tỷ lệ $$p_{\min}$$ của xác suất token đứng đầu,

$$
S = \{\, v : p_v \ge p_{\min} \cdot \max_u p_u \,\} .
$$

Ngưỡng này co giãn theo độ tự tin của mô hình. Nếu token đứng đầu có xác suất 0.9, thì với $$p_{\min} = 0.1$$ mọi token dưới 0.09 đều bị cắt và chỉ ít token còn lại; nếu token đứng đầu chỉ có 0.2, ngưỡng hạ xuống 0.02 và nhiều token được giữ. Top-p cũng tự điều chỉnh, nhưng vẫn có thể để lọt một cái đuôi dài và phẳng khi phân phối trải rộng; min-p thì so từng token với token tốt nhất, và những người đề xuất nó cho biết nó giữ văn bản mạch lạc ở temperature cao hơn so với top-p. Một phân tích lại chính các thí nghiệm của họ thì kết luận rằng nó không hơn các cách lấy mẫu khác khi mọi cách đều được tinh chỉnh công phu như nhau (Schaeffer và cộng sự, 2025).

Với con mèo và $$p_{\min} = 0.1$$, ngưỡng là $$0.1 \times 0.417 = 0.042$$. "roof" (0.046) vừa vượt qua, "table" (0.038) thì không, nên năm token được giữ với tổng 0.946. Khi $$T = 0.5$$, token đứng đầu có 0.663, ngưỡng tăng lên 0.066 và chỉ còn ba token: quy tắc tự động siết chặt hơn khi mô hình tự tin hơn.

<figure class="nb-fig">
<div class="nb-widget" data-widget="sampling" data-config='{"tokens":["mat","floor","couch","bed","roof","table","moon","piano"],"logits":[3.2,2.6,2.1,1.9,1.0,0.8,-0.5,-1.0],"temperature":1,"top_k":0,"top_p":1}'></div>
<figcaption>Thử xem: phân phối token tiếp theo cho "The cat sat on the". Hãy tính lại các con số ở trên (T = 0.5; rồi đưa T về 1 và thử riêng từng cái, k = 3 và p = 0.8), sau đó bấm nút "Lấy mẫu" vài lần với T = 2, có và không có top-p, để thấy phần đuôi được chọn thường xuyên đến mức nào.</figcaption>
</figure>

**Giải mã có ràng buộc (constrained decoding).** Cũng bước đó, đặt một số logit về $$-\infty$$ rồi chuẩn hóa lại, còn dùng được để ép đầu ra theo một định dạng. Khi đầu ra phải là JSON hợp lệ hoặc theo một ngữ pháp, một bộ phân tích cú pháp (parser) nhỏ theo dõi những token nào được phép đứng tiếp theo, và mọi token khác bị che trước khi lấy mẫu (Willard và Louf, 2023). Nếu con mèo chỉ được ngồi trên "bed" hoặc "table", xác suất 0.114 và 0.038 của chúng trở thành $$0.114 / 0.152 = 0.75$$ và $$0.038 / 0.152 = 0.25$$, còn "mat" bị loại dù có khả năng cao đến đâu. Các API cung cấp đầu ra có cấu trúc (structured output) theo một schema bằng chính cách này. Nó đảm bảo hình thức chứ không đảm bảo nội dung: một trường đúng định dạng vẫn có thể chứa giá trị sai.

## Cách lấy mẫu còn quan trọng ở đâu {#where-the-sampler-matters-downstream}
- [[Reasoning and Chain-of-Thought]]: lấy mẫu nhiều đường suy luận với $$T > 0$$ rồi bỏ phiếu theo đa số (self-consistency) cho kết quả tốt hơn một câu trả lời greedy duy nhất.
- [[RLHF and DPO]] lấy mẫu nhiều câu trả lời cho mỗi prompt để so sánh; sự đa dạng giữa chúng đến từ cách lấy mẫu.
- [[KV Cache]]: mỗi bước giải mã dùng lại key và value của phần tiền tố; beam search cần một cache cho mỗi beam.
- [[Inference Serving]]: giải mã là một lượt forward tuần tự cho mỗi token, vì vậy batching và speculative decoding mới quan trọng đến thế.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Ba token có xác suất $$(0.5, 0.3, 0.2)$$. Lấy mẫu top-p với $$p = 0.75$$ giữ lại những token nào, với xác suất bao nhiêu?</summary>

Tổng tích lũy là 0.5 rồi 0.8. Riêng token đầu chưa đạt 0.75, nên nucleus gồm hai token đầu, khối lượng 0.8. Chuẩn hóa lại: $$(0.5, 0.3)/0.8 = (0.625, 0.375)$$, còn token thứ ba không bao giờ được chọn.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Logit của hai token chênh nhau 1. Tỉ lệ cược giữa chúng ở $$T = 1$$ và ở $$T = 0.5$$ là bao nhiêu, và hạ temperature có làm đổi token khả dĩ nhất không?</summary>

Tỉ lệ cược là $$e^{1} \approx 2.72$$ ở $$T = 1$$ và $$e^{2} \approx 7.39$$ ở $$T = 0.5$$, vì chia cho $$T$$ làm khoảng cách tăng gấp đôi. Temperature chỉ kéo giãn hay co lại các khoảng cách nên thứ hạng không bao giờ đổi; nó chỉ đổi lượng xác suất dồn vào các token đứng đầu (xem [Temperature: co giãn các logit](#temperature-rescaling-the-logits)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao giải mã greedy cho văn bản mở hay rơi vào vòng lặp, và vì sao lấy mẫu lại thoát ra được?</summary>

Mô hình đã học rằng những gì đã có trong ngữ cảnh thì dễ xuất hiện lại, nên mỗi lần lặp lại làm lần lặp sau càng dễ xảy ra hơn. Greedy luôn lấy token đứng đầu, nên một khi vòng lặp là phần tiếp nối khả dĩ nhất thì nó không bao giờ thoát ra. Lấy mẫu thì ở mỗi bước vẫn chọn token khác với phần xác suất còn lại, nên một vòng lặp có xác suất 90% vẫn bị phá 10% số lần ở mỗi bước.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đồng nghiệp đặt $$T = 0$$ và nghĩ rằng lần chạy nào cũng cho đầu ra giống hệt nhau đến từng bit. Có đúng không?</summary>

Không hẳn. $$T = 0$$ không phải là một temperature thật; các API coi nó là giải mã greedy. Greedy là tất định nếu tính toán chính xác tuyệt đối, nhưng trên một server, những chữ số cuối của logit phụ thuộc vào số yêu cầu được gom chung trong một batch, nên khi hai token gần như ngang nhau thì kết quả có thể nghiêng về bên nào cũng được và đầu ra có thể khác nhau.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn cần một hệ thống dịch câu và một hệ thống nghĩ ra tên sản phẩm. Mỗi hệ thống nên dùng cách giải mã nào?</summary>

Dịch gần như chỉ có một đáp án đúng, nên hợp với tìm kiếm: beam search có chuẩn hóa theo độ dài, hoặc greedy. Nghĩ tên sản phẩm cần sự đa dạng, nên hãy lấy mẫu, chẳng hạn $$T$$ từ 0.7 đến 1 và top-p từ 0.9 đến 0.95, để vừa giữ được sự phong phú giữa các token hợp lý vừa cắt bỏ phần đuôi vô nghĩa (xem [Cắt đuôi: top-k, top-p và min-p](#cutting-the-tail-top-k-top-p-and-min-p)).

</details>

## Tìm hiểu thêm {#learn-more}
- [Holtzman et al., The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751): vì sao giải mã theo độ hợp lý cực đại làm văn bản bị thoái hóa, và nucleus sampling (top-p).
- [CS224n NLP with Deep Learning, winter 2023](https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1234/): bài giảng về sinh ngôn ngữ tự nhiên (các thuật toán giải mã).
- [Dive into Deep Learning, Decoding and Generation](https://d2l.ai/chapter_recurrent-neural-networks/decoding.html): giải mã greedy, beam search và lấy mẫu, kèm code.
- [von Platen, How to generate text](https://huggingface.co/blog/how-to-generate): greedy, beam search, top-k và top-p với thư viện Transformers; ví dụ trong Hình 1 lấy từ đây.
- [Willard and Louf, Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702): giải mã có ràng buộc bằng biểu thức chính quy và ngữ pháp.
- [He and Thinking Machines Lab, Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/): vì sao $$T = 0$$ không tái lập được trên một server đông yêu cầu, và cách khắc phục.
