---
title: Inference Serving
subtitle: "Phục vụ mô hình khi suy luận"
updated: 2027-01-02
order: 11
tags: [scaling, inference]
aliases: [Continuous Batching, Speculative Decoding]
---

> **Vì sao quan trọng?** Một mô hình đã huấn luyện chỉ có ích khi nó trả lời nhanh và rẻ. Phục vụ (serving) nghĩa là chạy mô hình cho nhiều người dùng cùng lúc. Mỗi người dùng muốn có câu trả lời nhanh (độ trễ, latency, thấp), còn người vận hành muốn mỗi GPU cho ra càng nhiều token mỗi giây càng tốt (thông lượng, throughput, cao). Việc này khó: khi mô hình viết, GPU chủ yếu phải chờ bộ nhớ, request đến ngẫu nhiên với độ dài rất khác nhau, còn [[KV Cache]] thì chiếm đầy bộ nhớ. Xử lý nhiều request cùng lúc, theo những cách mà bài này giải thích, đưa một GPU từ 140 token mỗi giây lên hàng nghìn với một mô hình 7 tỉ tham số, và khiến mỗi token rẻ đi khoảng 20 lần.

**Cần biết trước:** [[Decoding and Sampling]] · [[Quantization]] · [[Arithmetic Intensity and the Roofline Model]] · [[FLOPs and Memory of a Transformer]] · [[KV Cache]]<br>**Đọc tiếp:** [[Collective Communication]]
{: .nb-path}

## Một server được đánh giá bằng gì {#what-a-server-is-judged-on}

Người dùng gửi một prompt rồi xem câu trả lời hiện ra từng token một. Server trước hết đưa cả prompt qua mô hình và lưu key và value của nó (**prefill**), rồi viết câu trả lời, mỗi bước một token (**decode**). Bốn con số cho biết việc này nhanh đến đâu với người dùng và tốn bao nhiêu:

- **Thời gian đến token đầu tiên (time to first token, TTFT):** tính từ lúc request đến cho tới khi có token output đầu tiên. Nó gồm thời gian xếp hàng chờ cộng với thời gian prefill ([[KV Cache#Prefill and decode|Prefill và decode]]). Prefill bị giới hạn bởi tính toán (chứ không phải bởi bộ nhớ), và prompt càng dài thì càng lâu.
- **Thời gian cho mỗi token output (time per output token, TPOT)**, còn gọi là độ trễ giữa các token: khoảng cách giữa hai token liên tiếp của câu trả lời, tức thời gian của một bước decode. Người ta đọc được vài token mỗi giây. Với 100 ms mỗi token, câu trả lời đã hiện ra 10 token mỗi giây, nên TPOT thấp hơn mức đó là thấy mượt.
- **Thông lượng:** số token output mỗi giây trên mỗi GPU, cộng cho mọi người dùng.
- **Chi phí cho mỗi triệu token:** giá GPU mỗi giờ chia cho số token sinh ra mỗi giờ.

Độ trễ và thông lượng không thể cùng lúc đạt mức tốt nhất. Nếu GPU xử lý nhiều request hơn cùng lúc (batch lớn hơn), nó cho ra nhiều token hơn mỗi giây, nhưng mỗi người dùng phải chờ token tiếp theo lâu hơn. Chi phí cho thấy điều này quan trọng đến đâu. Giả sử một GPU giá 2 đô-la mỗi giờ. Ở 140 token/s, nó làm ra $$140 \times 3600 \approx 0.5$$ triệu token mỗi giờ, tức khoảng 4 đô-la cho mỗi triệu token. Ở 3,000 token/s, nó làm ra 10.8 triệu token mỗi giờ, chưa tới 20 xu cho mỗi triệu token. Ở phần sau của bài, riêng việc tăng batch đã cho mức chênh khoảng 20 lần này.

Hình 1 cho thấy chi phí theo độ trễ, đo trên các mô hình thật.

<figure class="nb-fig">
<img src="/assets/img/notebook/inference-serving-latency-cost.svg" alt="Đồ thị log-log của chi phí, tính bằng chip-mili giây cho mỗi token, theo độ trễ cho mỗi token sinh ra, tính bằng mili giây, với PaLM 8B, 62B và 540B, mỗi mô hình ở bf16 và int8. Mỗi mô hình vẽ thành một đường đi từ độ trễ thấp, chi phí cao ở góc trên bên trái xuống độ trễ cao, chi phí thấp ở góc dưới bên phải; các điểm được ghi số chip C và kích thước batch B, ví dụ C:16, B:32 và C:8, B:1024 với PaLM 8B." width="520" loading="lazy">
<figcaption>Hình 1. Chi phí theo độ trễ khi decode với các mô hình PaLM của Google, có 8, 62 và 540 tỉ tham số, trên chip TPU v4 của Google. Chi phí là thời gian chip dùng cho mỗi token (số chip nhân với số mili giây). Mỗi điểm là một cách chọn số chip C và kích thước batch B; mỗi đường nối những cách chọn tốt nhất. Càng sang phải trên một đường, batch lớn hơn làm mỗi token rẻ đi vài lần, nhưng token của mỗi người dùng ra chậm hơn. Với nhiều chip hơn, các điểm nằm lệch sang trái (nhanh hơn) nhưng cao hơn (đắt hơn). Các phiên bản int8 (màu nhạt hơn) đạt độ trễ thấp hơn vì mỗi trọng số chỉ chiếm 1 byte thay vì 2 byte như bf16, nên số byte phải đọc chỉ bằng một nửa.
<span class="nb-credit">Nguồn: Pope et al. (2022), <a href="https://arxiv.org/abs/2211.05102">Efficiently Scaling Transformer Inference</a>, Fig. 1 (trái). CC BY 4.0.</span></figcaption>
</figure>

## Vì sao batching gần như miễn phí khi decode {#why-batching-is-nearly-free-in-decode}

Với batch size 1, mỗi bước decode phải đọc toàn bộ trọng số từ bộ nhớ chính của GPU (HBM) để sinh ra một token. Một mô hình 7 tỉ tham số (7B) ở bf16 có 14 GB trọng số. Một A100 80GB đọc khoảng 2.0 TB/s, nên việc này mất khoảng 7 ms ([[Memory Hierarchy and Bandwidth#How fast can a 7B model talk?|Mô hình 7B "nói" nhanh đến đâu?]]). Phép tính, 2 FLOP cho mỗi trọng số, chỉ mất khoảng 0.04 ms ở mức đỉnh 312 TFLOP/s của A100. Vì vậy các đơn vị làm phép tính, tức Tensor Core, ngồi không hơn 99% thời gian.

Bây giờ hãy decode $$B$$ chuỗi trong cùng một bước, mỗi chuỗi một token mới. Trọng số chỉ đọc một lần nhưng được dùng $$B$$ lần. Chỉ có KV cache là phải đọc riêng cho từng chuỗi. Giả sử mỗi cache nặng 0.27 GB, tức 512 token với 0.5 MiB mỗi token:

- **Một chuỗi** đọc $$14 + 0.27 = 14.27$$ GB, mất 7.1 ms.
- **32 chuỗi** đọc $$14 + 32 \cdot 0.27 \approx 22.6$$ GB, mất 11.3 ms.

Bước này lâu hơn 1.6 lần nhưng sinh ra số token gấp 32 lần.

Tổng quát, một bước cần thời gian để tính toán và thời gian để đọc bộ nhớ, và GPU làm cả hai cùng lúc. Vì vậy, như trong [[Arithmetic Intensity and the Roofline Model|mô hình roofline]], một bước lâu bằng việc chậm hơn trong hai việc đó:

$$
T_{\text{step}}(B) \approx \max\!\left( \frac{2NB}{\pi},\ \frac{2N + B \cdot c}{\beta} \right) .
$$

Ở đây $$N$$ là số tham số, $$\pi$$ là FLOP/s đỉnh của GPU (không phải số 3.14), $$\beta$$ là băng thông HBM và $$c$$ là số byte KV cache của một chuỗi. Số hạng thứ nhất là thời gian tính toán: 2 FLOP cho mỗi trọng số, với mỗi token trong $$B$$ token. Số hạng thứ hai là thời gian bộ nhớ: $$2N$$ byte trọng số bf16 cộng với $$B$$ cache. Chừng nào việc đọc trọng số còn chiếm phần lớn thời gian, $$T_{\text{step}}$$ gần như không đổi khi $$B$$ tăng, và thông lượng $$B / T_{\text{step}}$$ tăng gần như tỉ lệ thuận với $$B$$. Nếu hoàn toàn không có cache ($$c = 0$$), hai số hạng bằng nhau tại $$B = \pi / \beta = 312 / 2.0 = 156$$, ridge point của A100.

### Mô hình 7B với batch từ 1 đến 128 {#a-7b-model-at-batch-1-to-128}

Lấy mô hình 7B trên A100 (khoảng 312 TFLOP/s, 2.0 TB/s), dùng multi-head attention đầy đủ, trong đó mỗi head có key và value riêng (0.5 MiB cache cho mỗi token). Mọi chuỗi đều có 512 token, nên $$c \approx 0.27$$ GB. Với batch 32, thời gian bộ nhớ là 11.3 ms đã tính ở trên, lâu hơn thời gian tính toán 1.4 ms, nên thông lượng là $$32 / 0.0113 \approx 2{,}830$$ token/s. Các hàng khác tính tương tự:

| batch $$B$$ | cache phải đọc | thời gian bộ nhớ | thời gian tính toán | token/s |
|---|---|---|---|---|
| 1 | 0.3 GB | 7.1 ms | 0.04 ms | 140 |
| 8 | 2.1 GB | 8.1 ms | 0.36 ms | 990 |
| 32 | 8.6 GB | 11.3 ms | 1.4 ms | 2,830 |
| 64 | 17.2 GB | 15.6 ms | 2.9 ms | 4,100 |
| 128 | 34.4 GB | 24.2 ms | 5.7 ms | 5,290 |

Bảng này cho thấy ba điều:

- **Batch 32 cho thông lượng gấp 20 lần batch 1**, trong khi TPOT của mỗi người dùng chỉ tăng từ 7 lên 11 ms.
- **Cache chiếm phần thời gian ngày càng lớn.** Mọi chuỗi dùng chung trọng số, nhưng mỗi chuỗi có cache riêng. Ở batch 64, các cache đã lớn hơn trọng số (17.2 so với 14 GB), và tăng gấp đôi batch lên 128 chỉ nâng thông lượng từ 4,100 lên 5,290. Với ngữ cảnh dài hơn, điều này xảy ra ở batch nhỏ hơn. Khi đó cache nhỏ hơn sẽ có ích: grouped-query attention ([[Attention#Sharing keys and values with MQA and GQA|GQA]]), trong đó nhiều head dùng chung key và value, hoặc cache lưu ở fp8, 1 byte mỗi số.
- **Với cache này, phần tính toán không bao giờ đuổi kịp.** Nếu chỉ có trọng số, mỗi bước sẽ chuyển sang bị giới hạn bởi tính toán ở gần $$B \approx 156$$, chính là ridge point của A100. Khi có cache của multi-head attention đầy đủ thì điều đó không bao giờ xảy ra: mỗi chuỗi thêm vào tốn thêm 0.13 ms đọc cache nhưng chỉ 0.045 ms tính toán. Thứ chặn đà tăng là dung lượng bộ nhớ. 66 GB còn lại bên cạnh trọng số chứa được khoảng 245 chuỗi 512 token, nhưng chỉ 30 chuỗi 4096 token. Cache nhỏ hơn thì kết luận sẽ khác: [[Attention#Sharing keys and values with MQA and GQA|GQA]] với 8 key-value head thay vì 32 giảm phần đọc cache xuống khoảng 0.034 ms mỗi chuỗi, nên phần tính toán đuổi kịp ở gần batch 620, và bộ nhớ chứa được khoảng 980 chuỗi như vậy.

Hình 2 cho thấy trường hợp không có cache, đo trên TPU. Lớp thử nghiệm chỉ gồm hai phép nhân ma trận (khoảng 600 triệu tham số) và không có attention, nên không phải đọc cache. Thông lượng tăng gần như tỉ lệ thuận với batch, rồi đi ngang khi phép tính lâu hơn việc đọc trọng số. Điều này xảy ra gần batch 240, là ridge point của chip đó; trên A100, nó sẽ nằm gần 156.

<figure class="nb-fig">
<img src="/assets/img/notebook/inference-serving-batch-throughput.png" alt="Đồ thị đường có tiêu đề thông lượng theo lớp cho một lớp Transformer 600 triệu tham số: thông lượng của lớp tính bằng token mỗi micro giây theo batch size từ 0 đến 1000. Thông lượng tăng nhanh và gần như tuyến tính từ khoảng 0.03 ở batch 16 lên khoảng 0.26 ở batch 256, rồi đi ngang ở khoảng 0.265 cho đến batch 1024." width="520" loading="lazy">
<figcaption>Hình 2. Thông lượng đo được của một lớp Transformer không có attention (hai phép nhân ma trận, khoảng 600 triệu tham số, chia trên 4 chip TPU) theo batch size. Dưới khoảng 240 chuỗi, thời gian mỗi bước hầu như không đổi, nên mỗi chuỗi thêm vào gần như cho thêm thông lượng miễn phí; vượt quá mức đó, lớp bị giới hạn bởi tính toán và thời gian mỗi bước tăng tỉ lệ với batch, nên thông lượng đi ngang.
<span class="nb-credit">Nguồn: Austin et al. (2025), <a href="https://jax-ml.github.io/scaling-book/inference/">How to Scale Your Model</a>, "All About Transformer Inference", Appendix A. MIT.</span></figcaption>
</figure>

Vậy server nên giữ trong mỗi bước decode càng nhiều chuỗi càng tốt, trong giới hạn bộ nhớ, miễn là không người dùng nào phải chờ quá lâu.

## Static batching và continuous batching {#static-versus-continuous-batching}

Các request đến vào những lúc khác nhau, và câu trả lời của chúng dài ngắn rất khác nhau: câu này 20 token, câu kia 2,000 token. Cách đơn giản nhất, **static batching** (batching tĩnh), gom một batch, chạy cho đến khi *mọi* chuỗi đều xong, rồi mới lấy batch tiếp theo. Mỗi chuỗi có một chỗ trong batch, gọi là slot. Một câu trả lời ngắn xong sớm, và sau đó slot của nó không làm việc gì có ích cho đến khi câu trả lời dài nhất xong. Trong lúc đó, request mới vẫn phải chờ, dù có slot trống.

**Continuous batching** (batching liên tục), do hệ thống phục vụ Orca giới thiệu dưới tên iteration-level scheduling, quyết định ở từng bước decode xem những chuỗi nào nằm trong batch. Chuỗi nào xong sẽ rời đi ngay, trả lại slot và cache của nó, và một request đang chờ nhận slot đó ở bước kế tiếp. Vì vậy các chuỗi trong một batch thường đang ở những chỗ khác nhau của câu trả lời: chuỗi này ở token thứ ba, chuỗi kia ở token thứ một trăm.

<figure class="nb-fig">
<svg viewBox="0 0 640 290" width="640" role="img" aria-label="Tám request trên bốn slot của batch: static batching chờ request dài nhất, continuous batching lấp lại slot ngay khi nó trống">
<text class="tb" x="10" y="22">Static batching: batch chạy đến khi request dài nhất xong</text>
<text class="ts" x="10" y="45">slot 1</text>
<rect class="fm" x="70" y="30" width="338" height="20"/>
<text class="ts" x="10" y="69">slot 2</text>
<rect class="fm" x="70" y="54" width="338" height="20"/>
<text class="ts" x="10" y="93">slot 3</text>
<rect class="fm" x="70" y="78" width="338" height="20"/>
<text class="ts" x="10" y="117">slot 4</text>
<rect class="fm" x="70" y="102" width="338" height="20"/>
<rect class="f1" fill-opacity="0.5" x="71" y="30" width="154" height="20"/><text class="ts tc" x="148.0" y="45">A</text>
<rect class="f1" fill-opacity="0.5" x="71" y="54" width="76" height="20"/><text class="ts tc" x="109.0" y="69">B</text>
<rect class="f1" fill-opacity="0.5" x="71" y="78" width="206" height="20"/><text class="ts tc" x="174.0" y="93">C</text>
<rect class="f1" fill-opacity="0.5" x="71" y="102" width="102" height="20"/><text class="ts tc" x="122.0" y="117">D</text>
<rect class="f3" fill-opacity="0.5" x="279" y="30" width="128" height="20"/><text class="ts tc" x="343.0" y="45">E</text>
<rect class="f3" fill-opacity="0.5" x="279" y="54" width="76" height="20"/><text class="ts tc" x="317.0" y="69">F</text>
<rect class="f3" fill-opacity="0.5" x="279" y="78" width="102" height="20"/><text class="ts tc" x="330.0" y="93">G</text>
<rect class="f3" fill-opacity="0.5" x="279" y="102" width="50" height="20"/><text class="ts tc" x="304.0" y="117">H</text>
<text class="ts" x="414" y="82">13 bước</text>
<text class="tb" x="10" y="158">Continuous batching: request xong thì rời, request chờ thì vào</text>
<text class="ts" x="10" y="181">slot 1</text>
<rect class="fm" x="70" y="166" width="260" height="20"/>
<text class="ts" x="10" y="205">slot 2</text>
<rect class="fm" x="70" y="190" width="260" height="20"/>
<text class="ts" x="10" y="229">slot 3</text>
<rect class="fm" x="70" y="214" width="260" height="20"/>
<text class="ts" x="10" y="253">slot 4</text>
<rect class="fm" x="70" y="238" width="260" height="20"/>
<rect class="f1" fill-opacity="0.5" x="71" y="166" width="154" height="20"/><text class="ts tc" x="148.0" y="181">A</text>
<rect class="f1" fill-opacity="0.5" x="71" y="190" width="76" height="20"/><text class="ts tc" x="109.0" y="205">B</text>
<rect class="f1" fill-opacity="0.5" x="71" y="214" width="206" height="20"/><text class="ts tc" x="174.0" y="229">C</text>
<rect class="f1" fill-opacity="0.5" x="71" y="238" width="102" height="20"/><text class="ts tc" x="122.0" y="253">D</text>
<rect class="f3" fill-opacity="0.5" x="149" y="190" width="128" height="20"/><text class="ts tc" x="213.0" y="205">E</text>
<rect class="f3" fill-opacity="0.5" x="175" y="238" width="76" height="20"/><text class="ts tc" x="213.0" y="253">F</text>
<rect class="f3" fill-opacity="0.5" x="227" y="166" width="102" height="20"/><text class="ts tc" x="278.0" y="181">G</text>
<rect class="f3" fill-opacity="0.5" x="253" y="238" width="50" height="20"/><text class="ts tc" x="278.0" y="253">H</text>
<text class="ts" x="336" y="218">10 bước</text>
<text class="ts" x="70" y="282">xám = slot trống (decode lãng phí); mỗi bước = một forward pass của cả batch</text>
</svg>
<figcaption>Hình 3. Tám request (dài 6, 3, 8, 4, 5, 3, 4, 2 bước decode) trên bốn slot của batch. Static batching cần 13 bước, vì batch đầu phải chờ C (8 bước) và batch sau phải chờ E (5 bước). Một slot trong một bước là một slot-bước; trong 4 × 13 = 52 slot-bước, chỉ 35 làm việc thật, bằng tổng tám độ dài. Continuous batching bắt đầu E ngay khi B xong, F ngay khi D xong, và cứ thế tiếp tục. Nó cần 10 bước, 35 trong 40 slot-bước làm việc thật, và mọi request đang chờ đều được bắt đầu sớm hơn.</figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="batching" data-config='{"slots":4,"lengths":[6,3,8,4,5,3,4,2],"gap":0}'></div>
<figcaption>Thử xem: tám request của Hình 3 trên bốn slot, static mất 13 bước còn continuous mất 10 bước. Tăng số request và độ dài đầu ra lớn nhất: độ dài càng chênh lệch, static batching càng phí nhiều slot-bước để chờ request dài nhất của mỗi batch. Cho các request đến cách nhau một khoảng để xem thời gian chờ: một batch static để request mới đứng ngoài cho tới khi cả batch xong, còn continuous batching nhận chúng vào ngay ở bước kế tiếp. Độ dài tính bằng bước decode và được chọn ngẫu nhiên đều; bỏ qua prefill (mô phỏng).</figcaption>
</figure>

Ba điều giúp continuous batching chạy được trong thực tế:

- **Các chuỗi dài ngắn khác nhau.** Trong một bước, chuỗi này có thể có 50 token trong cache còn chuỗi kia 3,000, nên không thể tính attention của chúng bằng một phép nhân ma trận có một kích thước chung. Các chương trình GPU như PagedAttention nhận vào một danh sách chuỗi, mỗi chuỗi có độ dài cache riêng. Phép nhân với trọng số thì không có vấn đề gì: ở đó mỗi chuỗi chỉ có một token, và $$B$$ token ghép thành một ma trận, bất kể chúng đang ở vị trí nào.
- **Bộ nhớ KV phân trang.** Chuỗi đến và đi ở mỗi bước, nên cache của chúng được cấp phát theo từng khối nhỏ có kích thước cố định ([[KV Cache#Paged memory|Bộ nhớ phân trang]]), thay vì một vùng dài đủ cho độ dài tối đa. Mỗi chuỗi lãng phí chưa tới một khối, nên bộ nhớ chứa được nhiều chuỗi hơn. Nếu hết bộ nhớ, server tạm dừng một chuỗi (preemption). Nó hoặc chuyển các khối của chuỗi đó sang bộ nhớ CPU, hoặc xóa chúng rồi tính lại sau, là mặc định trong phần mềm phục vụ vLLM.
- **Trộn prefill với decode.** Một request mới cần prefill, vốn dài và bị giới hạn bởi tính toán, trong khi các request đang chạy cần những bước decode ngắn và bị giới hạn bởi bộ nhớ. Nếu một prefill dài chạy riêng, mọi người dùng khác không nhận được token nào cho đến khi nó xong, và TPOT của họ tăng vọt. **Chunked prefill** chia prompt thành nhiều mảnh và ghép một mảnh vào mỗi bước decode. Mảnh này dùng các Tensor Core, vốn gần như ngồi không khi decode; vLLM mặc định làm như vậy. Các dịch vụ lớn thường dùng GPU riêng cho prefill và GPU riêng cho decode (**tách rời, disaggregation**), rồi gửi KV cache từ bên này sang bên kia.

## Speculative decoding {#speculative-decoding}

Batching tăng thông lượng, nhưng token của một người dùng vẫn ra từng cái một, mỗi cái một forward pass. Một bước decode dành phần lớn thời gian để đọc trọng số. Nếu đưa nhiều token qua mô hình trong một lần chạy, trọng số vẫn chỉ đọc một lần, nên lần chạy đó lâu gần bằng khi chỉ có một token. Nhưng các token tiếp theo thì chưa biết. Vì vậy **speculative decoding** (decode phỏng đoán) để một mô hình nhỏ, nhanh đoán vài token tiếp theo, rồi mô hình lớn kiểm tra mọi phỏng đoán trong một lần chạy duy nhất.

**Một ví dụ.** Văn bản đến lúc này là "The cat sat", và mô hình nhỏ đoán "on the red mat". Mô hình lớn đọc cả bốn từ này cùng lúc và cho biết, ở mỗi vị trí, chính nó sẽ viết gì. Nó đồng ý với "on" và "the", nhưng ở vị trí thứ ba nó sẽ viết "warm". Vậy ta giữ "on the", thay "red" bằng "warm" và bỏ "mat", vì đó là phỏng đoán về từ đứng sau "red". Một lần chạy mô hình lớn cho ra ba từ thay vì một.

**Khi lấy mẫu,** mô hình lớn không có một đáp án cố định, mà chỉ có xác suất cho từng token. Giả sử mô hình nhỏ đề xuất một token nào đó với xác suất 0.6, nhưng mô hình lớn chỉ cho nó 0.3. Khi đó mô hình nhỏ đề xuất token này nhiều gấp đôi mức cần thiết, nên ta chỉ chấp nhận nó một nửa số lần. Nếu mô hình lớn cho token đó xác suất ít nhất bằng mô hình nhỏ, ta luôn chấp nhận.

Quy trình đầy đủ:

1. Một **mô hình nháp (draft model)** $$q$$ chạy rẻ (một mô hình nhỏ hơn nhiều cùng họ, hoặc vài lớp output gắn thêm vào mô hình lớn để dự đoán các token phía sau) lần lượt đề xuất $$k$$ token, $$\tilde x_1, \dots, \tilde x_k$$. Viết $$q(x)$$ cho xác suất mà nó gán cho token $$x$$ ở một vị trí.
2. **Mô hình đích (target model)** $$p$$ lớn chạy một forward pass trên văn bản đã có cộng với cả $$k$$ token nháp. Việc này cho ra xác suất $$p(x)$$ của riêng nó tại $$k + 1$$ vị trí: mỗi token nháp một vị trí, và thêm một vị trí cho token đứng sau token nháp cuối cùng.
3. Duyệt các token nháp theo thứ tự. Chấp nhận $$\tilde x_i$$ với xác suất $$\min\!\big(1, p(\tilde x_i) / q(\tilde x_i)\big)$$. Ở lần từ chối đầu tiên, lấy mẫu một token thay thế từ phân phối phần dư, chỉ gồm những token mà mô hình nháp đã cho quá ít xác suất, mỗi token tỉ lệ với phần còn thiếu của nó (tổng trên mọi token $$y$$ giúp tổng xác suất bằng 1):

$$
r(x) = \frac{\max\big(0,\ p(x) - q(x)\big)}{\sum_y \max\big(0,\ p(y) - q(y)\big)}
$$

Rồi dừng lại: các token nháp phía sau là phỏng đoán cho một văn bản giờ đã khác. Nếu cả $$k$$ token đều được chấp nhận, lấy mẫu thêm một token từ xác suất của mô hình đích ở vị trí $$k + 1$$.

Vậy mỗi lần chạy mô hình đích cho ra ít nhất 1 token (token thay cho token nháp đầu tiên) và nhiều nhất $$k + 1$$ token.

### Vì sao phân phối output đúng bằng phân phối của mô hình đích {#why-the-output-distribution-is-exactly-the-targets}

Speculative decoding không phải là phép xấp xỉ: văn bản sinh ra có đúng phân phối mà riêng mô hình lớn sẽ tạo ra, và mô hình nháp chỉ ảnh hưởng đến tốc độ. Lý do là phân phối thay thế $$r$$ bù lại đúng phần xác suất mà mô hình nháp đã cho quá ít.

<details class="nb-more" markdown="1">
<summary markdown="span">Chứng minh, cho một token</summary>

Cố định một vị trí, với phân phối nháp $$q$$ và phân phối đích $$p$$ (cả hai đều đã tính đến temperature và các thiết lập [[Decoding and Sampling|lấy mẫu]] khác). Xác suất để quy trình cho ra token $$x$$ gồm hai phần: nháp ra $$x$$ và được chấp nhận, hoặc token nháp (bất kể là gì) bị từ chối rồi lấy mẫu được $$x$$ từ $$r$$.

**Nhánh chấp nhận.** $$q(x) \min\!\big(1, p(x) / q(x)\big) = \min\big(q(x), p(x)\big)$$.

**Xác suất bị từ chối.** Cộng xác suất chấp nhận trên mọi token nháp:

$$
P(\text{reject}) = 1 - \sum_y \min\big(q(y), p(y)\big) = \sum_y \big(p(y) - \min(q(y), p(y))\big) = \sum_y \max\big(0,\ p(y) - q(y)\big) ,
$$

dùng $$\sum_y p(y) = 1$$ và $$p - \min(p, q) = \max(0, p - q)$$.

**Nhánh từ chối.** $$P(\text{reject}) \cdot r(x) = \max\big(0,\ p(x) - q(x)\big)$$, vì hằng số chuẩn hóa của $$r$$ đúng bằng $$P(\text{reject})$$.

**Tổng cộng.**

$$
P(\text{output } x) = \min\big(q(x), p(x)\big) + \max\big(0,\ p(x) - q(x)\big) = p(x) .
$$

Bước cuối đúng bất kể số nào trong $$p(x), q(x)$$ lớn hơn.

</details>

**Kiểm tra với ba token.** Lấy một bộ từ vựng có ba token, với xác suất của mô hình đích $$p = (0.5, 0.3, 0.2)$$ và của mô hình nháp $$q = (0.2, 0.6, 0.2)$$. Ba token được chấp nhận với xác suất lần lượt là $$1$$ (vì $$0.5 > 0.2$$), $$0.3/0.6 = 0.5$$ và $$1$$. Vậy chỉ có từ chối khi token 2 được nháp ra rồi bị loại, với xác suất $$0.6 \cdot 0.5 = 0.3$$. Các hiệu $$p - q$$ là $$(0.3, -0.3, 0)$$, nên $$\max(0, p - q) = (0.3, 0, 0)$$, và chia cho tổng 0.3 ta được $$r = (1, 0, 0)$$: token thay thế luôn là token 1. Xác suất output: token 1 là $$0.2 + 0.3 = 0.5$$; token 2 là $$0.6 \cdot 0.5 = 0.3$$; token 3 là $$0.2$$. Đó đúng là các xác suất $$p$$ của mô hình đích.

### Nhanh hơn bao nhiêu {#how-much-faster}

Giả sử mỗi token nháp được chấp nhận với xác suất $$\alpha$$, độc lập với nhau (đây là một giả định đơn giản hóa; $$\alpha$$ cao khi mô hình nháp đồng ý với mô hình đích). Mỗi lần chạy chắc chắn cho 1 token: token thay thế hoặc token lấy thêm. Nó cho token thứ hai nếu token nháp đầu được chấp nhận, với xác suất $$\alpha$$, cho token thứ ba nếu token nháp thứ hai cũng được chấp nhận, với xác suất $$\alpha^2$$, cứ thế đến $$\alpha^k$$. Kỳ vọng số token mỗi lần chạy mô hình đích là tổng của các số này:

$$
1 + \alpha + \alpha^2 + \dots + \alpha^k = \frac{1 - \alpha^{k+1}}{1 - \alpha} .
$$

Với $$\alpha = 0.8$$ và $$k = 4$$: $$(1 - 0.8^5)/0.2 \approx 3.36$$ token mỗi lần chạy. Giả sử mô hình nháp cần 10% thời gian một bước của mô hình đích cho mỗi token nó đề xuất. Khi đó một vòng, gồm 4 token nháp và một lần chạy mô hình đích, mất $$1 + 4 \cdot 0.1 = 1.4$$ bước của mô hình đích. Không có token nháp thì 1.4 bước chỉ cho 1.4 token, nên tăng tốc khoảng $$3.36 / 1.4 \approx 2.4\times$$. Nếu mô hình nháp ít đồng ý hơn, $$\alpha = 0.6$$, một vòng cho khoảng 2.3 token và tăng tốc khoảng 1.6 lần. Speculative decoding có lợi nhất khi batch nhỏ, lúc các Tensor Core gần như ngồi không và việc kiểm tra thêm token hầu như không mất thêm thời gian. Khi batch lớn, chúng bận hơn, nên các token thêm này lấy mất thời gian của người dùng khác.

Hình 4 cho thấy kết quả đo với mô hình đích 70 tỉ tham số và mô hình nháp 4 tỉ tham số.

<figure class="nb-fig">
<img src="/assets/img/notebook/inference-serving-speculative-k.svg" alt="Ba ô đồ thị theo số token nháp K từ 0 đến 7. Trái: thời gian trung bình để lấy mẫu 128 token bắt đầu ở 1800 ms với K = 0; XSum đạt mức thấp nhất, khoảng 940 ms, ở K = 3 rồi tăng nhẹ, còn HumanEval tiếp tục giảm, xuống khoảng 680 ms ở K = 7. Giữa: tỉ lệ chấp nhận giảm từ 1.0 xuống khoảng 0.68 với HumanEval và 0.46 với XSum ở K = 7. Phải: thời gian mỗi vòng lặp tăng tuyến tính từ 14 lên 28 ms." width="680" loading="lazy">
<figcaption>Hình 4. Speculative sampling với mô hình đích 70B (Chinchilla) và mô hình nháp 4B, theo số token nháp k. Trái: thời gian sinh 128 token, phần tô bóng là độ dao động. Giữa: số token giữ được mỗi vòng chia cho số tối đa một vòng có thể cho, k + 1; tỉ lệ này giảm khi k tăng và thấp hơn với bài toán tóm tắt (XSum) so với sinh code (HumanEval). Phải: mỗi vòng tốn hơn khi k tăng. Giá trị k tốt nhất là nơi các yếu tố này cân bằng: khoảng 3 với XSum, còn với code, do token nháp được chấp nhận thường xuyên hơn, vẫn tiếp tục có lợi đến k = 7.
<span class="nb-credit">Nguồn: Chen et al. (2023), <a href="https://arxiv.org/abs/2302.01318">Accelerating Large Language Model Decoding with Speculative Sampling</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

## Những đòn bẩy khác {#other-levers}

- **[[Quantization|Lượng tử hóa (quantization)]]**, tức lưu các số bằng ít bit hơn. Với trọng số ở int4 (nửa byte thay vì 2 byte), 14 GB của mô hình 7B còn khoảng 3.5 GB. Khi đó một bước với batch 1 chỉ đọc khoảng một phần tư số byte và chạy nhanh hơn tới khoảng 4 lần, vì khi decode thời gian nằm ở việc đọc. Với KV cache ở int8 hoặc fp8 (1 byte thay vì 2), bộ nhớ chứa được số chuỗi gấp đôi.
- **Tensor parallelism** ([[Tensor and Pipeline Parallelism]]). 140 GB trọng số bf16 của mô hình 70B không vừa một GPU 80 GB. Nếu chia mỗi lớp cho 8 GPU trong một server, mỗi GPU chỉ phải đọc một phần tám số byte ở mỗi bước, nhờ đó TPOT ngắn lại. Đổi lại, ở mỗi bước các GPU phải cộng các kết quả riêng phần với nhau hai lần mỗi lớp (hai phép all-reduce). Các thông điệp này nhỏ, nên phần lớn thời gian của chúng là độ trễ cố định khi bắt đầu một thông điệp, không phải việc gửi các byte ([[Collective Communication#Which strategy uses which collective|Collective Communication]]).
- **Prefix caching.** Nhiều request bắt đầu bằng cùng một đoạn văn bản dài, như một tài liệu hay phần chỉ dẫn mà một dịch vụ đặt trước mọi tin nhắn (system prompt). Nếu server giữ lại các khối KV của đoạn này, những request sau bỏ qua được phần prefill tương ứng, nhờ đó bớt tính toán và TTFT ngắn lại.
- **Quy tắc chọn request nào được chạy.** Khi bộ nhớ đầy, server nên tạm dừng request mới nhất hay request dài nhất? Nên bắt đầu request mới thật nhanh (TTFT ngắn) hay giữ cho các request đang chạy được nhanh (TPOT ngắn)? Các dịch vụ thường cam kết giới hạn cho cả hai. Các phần mềm phục vụ như vLLM, SGLang và TensorRT-LLM khác nhau nhiều nhất ở những quy tắc này.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Lấy mô hình 7B trên A100 như trong bài, nhưng mỗi chuỗi có context 4096 token (mỗi chuỗi 2 GiB cache). Với batch 16, thời gian mỗi bước và thông lượng là bao nhiêu?</summary>

2 GiB là 2.15 GB, nên lượng cache phải đọc là $$16 \times 2.15 \approx 34.4$$ GB, cộng thêm 14 GB trọng số, nên thời gian bộ nhớ là $$48.4 / 2000$$ s $$\approx 24$$ ms, trong khi phần tính toán chỉ $$2 \cdot 7 \times 10^9 \cdot 16 / 312 \times 10^{12} \approx 0.7$$ ms. Thông lượng là $$16 / 24.2\ \text{ms} \approx 660$$ token/s, so với khoảng 1,750 khi context là 512 token: ở context dài, chính cache chứ không phải trọng số quyết định thời gian mỗi bước.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao tăng từ batch 1 lên batch 32 làm thông lượng của server decode tăng khoảng 20 lần, trong khi luồng của mỗi người dùng chỉ chậm đi từ 7 lên 11 ms mỗi token?</summary>

Một bước decode bị giới hạn bởi bộ nhớ: thời gian của nó chủ yếu là đọc trọng số, mà trọng số được đọc một lần mỗi bước dù batch lớn bao nhiêu, rồi dùng cho mọi chuỗi trong batch. Thêm chuỗi chỉ thêm phần đọc cache của chính chuỗi đó và một chút tính toán, nên với số token mỗi bước gấp 32 lần, một bước chỉ lâu hơn 1.6 lần ([Vì sao batching gần như miễn phí khi decode](#why-batching-is-nearly-free-in-decode)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình nháp được chấp nhận với xác suất $$\alpha = 0.9$$ mỗi token, đề xuất $$k = 4$$ token, và mỗi token tốn 10% một bước của mô hình đích. Bạn nên kỳ vọng tăng tốc bao nhiêu?</summary>

Số token kỳ vọng cho mỗi lượt của mô hình đích là $$(1 - 0.9^5)/(1 - 0.9) \approx 4.1$$, và mỗi vòng tốn $$1 + 4 \cdot 0.1 = 1.4$$ bước của mô hình đích, nên tăng tốc khoảng $$4.1 / 1.4 \approx 2.9\times$$, so với 2.4 lần khi $$\alpha = 0.8$$ ([Nhanh hơn bao nhiêu](#how-much-faster)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đồng nghiệp lo rằng mô hình nháp yếu sẽ khiến speculative decoding cho ra câu trả lời kém hơn. Lo như vậy có đúng không?</summary>

Không. Chấp nhận với xác suất $$\min(1, p/q)$$ và lấy mẫu lại những vị trí bị từ chối từ phần dư $$\max(0, p - q)$$ khiến mọi token đầu ra tuân theo đúng phân phối $$p$$ của mô hình đích. Mô hình nháp yếu chỉ làm giảm tỉ lệ chấp nhận, và kéo theo giảm mức tăng tốc ([Vì sao phân phối output đúng bằng phân phối của mô hình đích](#why-the-output-distribution-is-exactly-the-targets)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trên một server dùng continuous batching, luồng của mọi người dùng đều khựng lại một lúc mỗi khi có ai đó gửi một tài liệu dài. Chuyện gì đang xảy ra, và sửa bằng cách nào?</summary>

Prefill của request mới vừa dài vừa bị giới hạn bởi tính toán, và nếu chạy liền một mạch thì nó chiếm GPU trong khi các chuỗi đang chạy phải chờ bước decode kế tiếp. Chunked prefill chia prompt thành từng mảnh và ghép một mảnh vào mỗi bước decode, khi các Tensor Core gần như ngồi không; các dịch vụ lớn thường đặt prefill và decode trên các GPU riêng.

</details>

## Tìm hiểu thêm {#learn-more}

- [kipply, Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/): độ trễ và thông lượng của prefill và decode, và việc tăng batch size đưa bạn đi dọc theo roofline ra sao.
- [Efficiently Scaling Transformer Inference (Pope et al.)](https://arxiv.org/abs/2211.05102): các đánh đổi giữa độ trễ, thông lượng và chi phí khi phục vụ mô hình lớn trên nhiều chip.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): các chương về suy luận và serving với Transformer.
- [Fast Inference from Transformers via Speculative Decoding (Leviathan et al.)](https://arxiv.org/abs/2211.17192): cùng ý tưởng với Chen et al. (Hình 4), được tìm ra độc lập vào khoảng cùng thời gian.
- [Lilian Weng, Large Transformer Model Inference Optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/): tổng quan về các cách làm cho chính mô hình rẻ hơn khi chạy: huấn luyện một mô hình nhỏ bắt chước mô hình lớn (distillation), lượng tử hóa, bỏ bớt trọng số (pruning và tính thưa) và các dạng attention rẻ hơn.
