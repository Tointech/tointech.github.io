---
title: Long Context
subtitle: "Ngữ cảnh dài"
updated: 2027-01-02
order: 11
tags: [llms, attention]
aliases: [Context Length, RoPE Scaling, Context Extension]
---
> **Vì sao quan trọng?** **Context window** (cửa sổ ngữ cảnh) là số token lớn nhất mà một mô hình đọc được cùng lúc. Muốn trả lời câu hỏi về một cuốn sách, một bản hợp đồng dài hay một chương trình lớn, cả văn bản phải nằm vừa trong đó. Nhiều mô hình ban đầu được huấn luyện trên các văn bản dài vài nghìn token. Bài này giải thích điều gì hỏng khi một mô hình như vậy phải đọc 128,000 token: lượng tính toán và bộ nhớ tăng lên, các vị trí lớn hơn mọi vị trí nó từng thấy, và nó có thể bỏ sót những dữ kiện ở giữa văn bản. Bài cũng giải thích cách giảm nhẹ từng vấn đề.

**Cần biết trước:** [[Positional Encoding]] · [[Attention]] · [[Transformer]] · [[Language Models]] · [[Pretraining and Scaling Laws]]<br>**Đọc tiếp:** [[FlashAttention]] · [[KV Cache]] · [[Retrieval-Augmented Generation]] · [[State-Space Models]] · [[Evaluating LLMs]]
{: .nb-path}

## Ba bức tường giữa 4K và 128K token {#three-walls-between-4k-and-128k-tokens}
Giả sử một mô hình được pretrain trên các chuỗi dài 4,096 token, và ta muốn nó đọc được 131,072 token, tức gấp 32 lần. (Trong bài này 1K là 1,024 token, nên đó là 4K và 128K.) Có ba vấn đề, và mỗi vấn đề cần một cách giải quyết khác nhau.

1. **Tính toán.** Mỗi token attend tới mọi token đứng trước nó, nên khối lượng tính attention tăng theo bình phương độ dài. Một văn bản dài gấp 32 lần cần gấp $$32^2 = 1{,}024$$ lần.
2. **Bộ nhớ.** Key và value của mọi token phải được giữ lại trong suốt quá trình sinh, để khỏi phải tính lại chúng cho mỗi token mới. Kho lưu này, gọi là [[KV Cache]], tăng tỷ lệ thuận với độ dài, ở đây là 32 lần.
3. **Vị trí.** Mô hình chưa bao giờ thấy khoảng cách nào lớn hơn 4,095. Với [[Positional Encoding#Rotary position embedding (RoPE)|RoPE]], cách đánh dấu vị trí bằng việc quay các vector query và key, khoảng cách lớn hơn đồng nghĩa với những góc quay mà mô hình chưa từng được huấn luyện. Ngay khi vượt quá độ dài đã huấn luyện, chất lượng câu trả lời của nó giảm mạnh.

Vấn đề thứ tư chỉ lộ ra khi đã giải quyết xong ba vấn đề đầu: mô hình nhận đầu vào dài, nhưng không tận dụng tốt toàn bộ đầu vào đó. Ta sẽ lần lượt xem từng vấn đề.

## Cửa sổ dài hơn tốn những gì {#what-a-longer-window-costs}
### Lượng tính toán tăng theo bình phương {#compute-grows-quadratically}
Ta đếm FLOP, tức từng phép cộng hoặc phép nhân. Với mỗi token, một lớp làm hai loại việc. Gọi $$d$$ là độ rộng mô hình và $$n$$ là số token đứng trước.

- **Nhân với các ma trận trọng số** (các ma trận tạo ra query, key, value và đầu ra, cùng các ma trận của MLP) tốn như nhau ở mọi độ dài, khoảng $$24 d^2$$ FLOP.
- **Attend tới các token đứng trước** tốn nhiều hơn khi văn bản dài ra. Một điểm số cần khoảng $$2d$$ FLOP ($$d$$ phép nhân và $$d$$ phép cộng), và cộng một value vào tổng có trọng số cần thêm $$2d$$ nữa. Với $$n$$ token, tổng cộng là $$4nd$$.

(Cách [[FLOPs and Memory of a Transformer#Attention FLOPs|đếm FLOP]] suy ra cả hai con số này.) Tỷ lệ giữa attention và trọng số là

$$
\frac{4 n d}{24 d^2} = \frac{n}{6d} .
$$

Đây là tỷ lệ cho một token có $$n$$ token đứng trước. Khi đọc cả một văn bản dài $$n$$ với mặt nạ nhân quả, những token đầu gần như không có gì đứng trước, còn những token cuối có gần $$n$$ token, nên trung bình là $$n/2$$. Vì vậy với cả văn bản, tỷ lệ chỉ bằng một nửa, vào khoảng $$n / (12 d)$$. Với một mô hình có khoảng 7 tỷ tham số và $$d = 4096$$, hàng đầu tiên là $$4096 / (12 \cdot 4096) = 1/12 \approx 0.08$$:

| ngữ cảnh $$n$$ | FLOP attention / FLOP trọng số, $$n/(12d)$$ |
|---|---|
| 4,096 | 0.08 |
| 32,768 | 0.67 |
| 131,072 | 2.7 |

Ở 4K, attention chỉ tốn thêm 8% so với việc nhân với các trọng số. Ở 128K, attention tốn gần gấp ba các phép nhân đó. Vậy chi phí đọc một tài liệu tăng nhanh hơn độ dài của tài liệu: tăng gấp đôi $$n$$ làm FLOP của trọng số tăng gấp đôi, nhưng FLOP attention tăng gấp bốn. Đây là chi phí của **prefill**, bước xử lý prompt trước khi token đầu ra đầu tiên xuất hiện.

[[FlashAttention]], một cách chạy attention nhanh hơn trên GPU, không thay đổi số FLOP này. Nó tránh phải lưu ma trận điểm số $$n \times n$$. Ở 128K token, ma trận này có $$131{,}072^2 \approx 1.7 \times 10^{10}$$ phần tử cho mỗi head ở mỗi lớp, khoảng 34 GB nếu mỗi phần tử 2 byte, chiếm một phần lớn bộ nhớ của một GPU. Nhờ FlashAttention, những độ dài như vậy mới khả thi, nhưng số phép tính vẫn tăng theo $$n^2$$.

### Bộ nhớ cho KV cache {#memory-for-the-kv-cache}
Trong lúc sinh, mỗi lớp giữ một key và một value cho mỗi token ở mỗi KV head. Cache tốn $$2 \cdot L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot b$$ byte cho mỗi token. Số 2 ứng với key và value, $$L$$ là số lớp, $$n_{\text{kv}}$$ là số head có key và value riêng (KV head), $$d_{\text{head}}$$ là kích thước mỗi key, còn $$b$$ là số byte cho mỗi con số (2 với định dạng 16 bit bf16). Mô hình đầu tiên dưới đây cần $$2 \cdot 32 \cdot 32 \cdot 128 \cdot 2 = 524{,}288$$ byte mỗi token, tức 0.5 MiB, và 131,072 token cần 64 GiB:

- một mô hình 7B dùng multi-head attention đầy đủ ($$L = 32$$, 32 KV head kích thước 128, bf16): 0.5 MiB mỗi token, **64 GiB** ở 128K, chỉ cho một chuỗi;
- một mô hình 8B dùng [[Attention#Sharing keys and values with MQA and GQA|grouped-query attention]] (GQA), trong đó nhiều query head dùng chung một KV head (32 lớp, 8 KV head): 128 KiB mỗi token, **16 GiB** ở 128K;
- một mô hình 70B dùng GQA (80 lớp, 8 KV head): 320 KiB mỗi token, **40 GiB** ở 128K.

<figure class="nb-fig">
<div class="nb-widget" data-widget="kv-cache" data-config='{"layers":32,"kv_heads":8,"head_dim":128,"context":131072,"batch":1,"bytes":2,"gpu_gb":80}'></div>
<figcaption>Thử xem: một mô hình 8B dùng grouped-query attention đọc một tài liệu 128K token cần 16 GiB cache. Bấm vào cấu hình mẫu Llama-2-7B (32 KV head) thì con số thành 64 GiB cho một yêu cầu; tăng batch lên 4 thì không một GPU 80 GB nào chứa nổi.</figcaption>
</figure>

Vì vậy, các mô hình dành cho văn bản dài dùng ít KV head hơn, lưu cache với ít bit hơn cho mỗi con số ([[Quantization]]), hoặc để một số lớp chỉ giữ những token gần nhất (xem [Cửa sổ trượt](#sliding-windows)). Các chương trình chạy mô hình cho nhiều người dùng phải chia bộ nhớ GPU cho các yêu cầu ([[Inference Serving]]).

Khi huấn luyện, một chuỗi có thể quá dài so với một GPU. Khi đó **context parallelism** (song song theo ngữ cảnh) chia chuỗi ra nhiều GPU. Mỗi GPU giữ các query của phần mình, còn key và value của mọi phần được chuyền từ GPU này sang GPU kia quanh một vòng, cho đến khi mọi query đều đã gặp mọi key (ring attention).

### Vì sao mô hình được pretrain trên chuỗi ngắn {#why-models-are-pretrained-short}
Vì chi phí attention cho mỗi token tăng theo $$n$$, và tài liệu dài chỉ chiếm một phần nhỏ trong văn bản trên web, các mô hình chủ yếu được pretrain ở độ dài vài nghìn token, rồi mới được mở rộng ngữ cảnh trong một giai đoạn cuối ngắn: tiếp tục pretraining trên các tài liệu dài (sách, kho code, bài báo dài), thường qua vài bước tăng dần độ dài, trộn lẫn với dữ liệu ngắn thông thường để kỹ năng xử lý ngữ cảnh ngắn không bị giảm sút. Ví dụ, Llama 3.1 được pretrain ở 8K và được mở rộng lên 128K ở giai đoạn cuối của pretraining. Giai đoạn cuối này ngắn so với toàn bộ pretraining, nhưng chỉ hiệu quả nếu cách mã hóa vị trí xử lý được những khoảng cách lớn hơn. Đó là vấn đề tiếp theo.

## Vì sao RoPE thất bại khi vượt quá độ dài đã huấn luyện {#why-rope-fails-past-the-trained-length}
RoPE đánh dấu vị trí bằng phép quay. Nó chia mỗi query và key thành các cặp tọa độ, và mỗi cặp quay như một kim đồng hồ khi vị trí tăng lên. Có kim quay nhanh, có kim quay chậm. Trong 4,096 token, một kim nhanh quay rất nhiều vòng, nên mô hình đã thấy nó chỉ về mọi hướng. Một kim chậm chỉ đi qua một phần nhỏ của vòng tròn. Khi vượt quá độ dài đã huấn luyện, các kim chậm chỉ về những hướng mà mô hình chưa bao giờ thấy.

Viết điều này bằng con số như sau. Một query hay key có kích thước $$d$$ (ở đây là kích thước head) gồm $$d/2$$ cặp, và tại vị trí $$m$$, cặp $$i$$ đã quay một góc $$m\,\omega_i$$, với

$$
\omega_i = b^{-2i/d}, \qquad i = 0, 1, \dots, d/2 - 1 ,
$$

và cơ số $$b = 10000$$ trong RoPE gốc. Vậy $$\omega_i$$ là góc, tính bằng radian, mà cặp $$i$$ quay được sau mỗi vị trí. (Trong phần này $$b$$ là cơ số, không còn là số byte, và bên dưới $$L$$ là độ dài huấn luyện, không phải số lớp.) Điểm số giữa một query ở vị trí $$m$$ và một key ở vị trí $$n$$ chỉ phụ thuộc vào vị trí thông qua các góc $$(n - m)\,\omega_i$$. Cặp $$i$$ quay trọn một vòng sau mỗi

$$
\lambda_i = \frac{2\pi}{\omega_i} = 2\pi\, b^{2i/d}
$$

vị trí; đây là **bước sóng** của nó.

Lấy $$d = 128$$ và độ dài huấn luyện $$L = 4096$$. Với cặp 32, số mũ là $$2 \cdot 32/128 = 0.5$$, nên bước sóng của nó là $$2\pi \cdot \sqrt{10000} = 628$$ vị trí, và nó quay được $$4096/628 = 6.5$$ vòng:

| Cặp | Bước sóng (số vị trí) | Số vòng trong 4,096 token |
|---|---|---|
| $$i = 0$$, nhanh nhất | 6.3 | 652 |
| $$i = 32$$ | 628 | 6.5 |
| $$i = 63$$, chậm nhất | khoảng 54,000 | 0.08 |

Trong lúc huấn luyện, cặp 0 đã gặp mọi góc nhiều lần, nên một khoảng cách lớn hơn không cho nó thấy điều gì mới. Cặp 63 chỉ mới gặp các góc tới $$4095 \cdot \omega_{63} \approx 0.47$$ radian. Ở khoảng cách 32,768, góc của nó sẽ là $$3.8$$ radian, nằm xa ngoài phạm vi đó.

Những cặp nào gặp rủi ro? Đó là những cặp có bước sóng vượt quá độ dài huấn luyện:

$$
\lambda_i > L
$$

$$
\iff b^{2i/d} > \frac{L}{2\pi}
$$

$$
\iff i > \frac{d}{2} \cdot \frac{\ln (L / 2\pi)}{\ln b} = 64 \cdot \frac{\ln 651.9}{\ln 10000} = 45.0 .
$$

Như vậy các cặp từ 46 đến 63, tức 18 trong 64 cặp, chưa bao giờ quay hết một vòng trong lúc huấn luyện. Các cặp chậm này quan trọng với những token ở xa. Trong một khoảng cách ngắn chúng hầu như không quay, nên độ khớp giữa query và key phụ thuộc vào nội dung và ít phụ thuộc vào khoảng cách. Khi ngữ cảnh dài ra, các cặp này tới những góc mà mô hình chưa bao giờ thấy. Mọi phương pháp dưới đây đều làm chúng quay chậm lại để góc của chúng trở về phạm vi đã huấn luyện. Các phương pháp khác nhau ở chỗ chúng làm gì với các cặp nhanh.

## Kéo giãn các phép quay {#stretching-the-rotations}
Gọi $$L$$ là độ dài đã huấn luyện, $$L'$$ là độ dài mới và $$s = L'/L$$ là hệ số mở rộng, chẳng hạn $$s = 8$$ để đi từ 4K lên 32K.

### Position interpolation {#position-interpolation}
Ý tưởng đơn giản nhất (Chen và cộng sự, 2023) là chia mọi vị trí cho $$s$$ trước khi quay,

$$
m\,\omega_i \;\longrightarrow\; \frac{m}{s}\,\omega_i ,
$$

nên mọi vị trí nhỏ hơn $$L'$$ đều rơi vào khoảng nhỏ hơn $$L$$, tức là nằm trong phạm vi đã gặp khi huấn luyện. Chẳng hạn, vị trí 20,000 trở thành $$20{,}000/8 = 2{,}500$$. Các vị trí mới nằm giữa những vị trí đã huấn luyện (nội suy) và không bao giờ vượt ra ngoài chúng (ngoại suy). Cái giá phải trả là mọi cặp đều bị làm chậm theo cùng một hệ số, kể cả các cặp nhanh. Ở cặp 0, hai token cạnh nhau giờ chỉ lệch nhau $$1/8$$ radian thay vì 1 radian, nên mô hình phải học cách phân biệt các token cạnh nhau qua một khác biệt nhỏ hơn. Nếu không huấn luyện thêm, chất lượng kém; sau một đợt fine-tune ngắn ở độ dài mới (cỡ một nghìn bước trong bài báo), các mô hình LLaMA đã hoạt động được ở 32K.

Hình 1 cho thấy vì sao nén các vị trí lại an toàn hơn là đi ra ngoài các vị trí đã huấn luyện. Với một query và một key cố định, điểm attention là tổng của các sóng sin và cos theo khoảng cách, mỗi cặp RoPE một sóng. Huấn luyện chỉ cố định tổng này tại những khoảng cách có trong lúc huấn luyện. Ra ngoài chúng, không có gì giữ nó lại, và nó có thể trở nên rất lớn. Giữa hai khoảng cách cạnh nhau đã huấn luyện, như 50 và 51, giá trị của nó bị giữ từ cả hai phía nên vẫn nhỏ.

<figure class="nb-fig">
<img src="/assets/img/notebook/long-context-interpolation-vs-extrapolation.png" alt="Ba ô hình theo hiệu vị trí s. Trái: các điểm đích ngẫu nhiên trong khoảng -3 đến 3 với s từ 0 đến 2048, cùng một đường điểm attention được khớp màu đỏ nằm trong khoảng -1 đến 1. Giữa, Effect of Extrapolation: cùng đường đã khớp đó gần như phẳng quanh 0 cho đến s = 2048 rồi vọt lên khoảng 9000 trong đoạn từ 3000 đến 4000. Phải, Effect of Interpolation: đường cong trong đoạn s = 25 đến 75 với các vạch dọc tại mọi số nguyên, nằm trong khoảng -0.2 đến 0.3 và trơn giữa các vạch." width="680" loading="lazy">
<figcaption>Hình 1. Một điểm attention được viết thành tổng các hình sin RoPE (kích thước head 128) và được khớp với các giá trị ngẫu nhiên tại khoảng cách từ 0 đến 2048 (trái). Ra ngoài phạm vi đã huấn luyện, hàm đã khớp bùng nổ lên tới hàng nghìn (giữa); đó chính là điều xảy ra khi bắt một mô hình attend qua những khoảng cách chưa từng gặp. Tại các vị trí lẻ nằm giữa các số nguyên đã huấn luyện, cũng là tất cả những gì position interpolation đòi hỏi, hàm vẫn nhỏ và trơn (phải).
<span class="nb-credit">Nguồn: Chen và cộng sự (2023), <a href="https://arxiv.org/abs/2306.15595">Extending Context Window of Large Language Models via Positional Interpolation</a>, Hình 2. CC BY 4.0.</span></figcaption>
</figure>

### Tăng cơ số (NTK-aware scaling) {#raising-the-base-ntk-aware-scaling}
Các cặp nhanh vốn không cần giúp đỡ: chúng đã gặp mọi góc ngay ở khoảng cách ngắn. Cách tốt hơn là chỉ làm chậm các cặp chậm.

Tăng cơ số $$b$$ làm đúng điều đó. Tốc độ quay của cặp $$i$$ là $$\omega_i = b^{-2i/d}$$. Với cặp 0, số mũ bằng 0, nên tốc độ của nó là 1 dù cơ số là bao nhiêu. Với cặp 63 và $$d = 128$$, số mũ là $$-126/128$$, gần bằng $$-1$$, nên cơ số lớn gấp 8 lần làm nó chậm đi gần 8 lần ($$8^{126/128} = 7.7$$). Các cặp ở giữa bị làm chậm ở mức nằm giữa hai đầu đó.

Để làm chậm cặp chậm nhất, $$i = d/2 - 1$$, đủ hệ số $$s$$, cơ số mới $$b'$$ phải lớn hơn $$s$$ lần cơ số cũ một chút:

$$
b'^{-(d-2)/d} = \frac{1}{s}\, b^{-(d-2)/d}
$$

$$
\iff \left(\frac{b'}{b}\right)^{(d-2)/d} = s
$$

$$
\iff b' = b \cdot s^{d/(d-2)} .
$$

Khi đó với mọi cặp,

$$
\frac{\omega_i'}{\omega_i} = \left(\frac{b'}{b}\right)^{-2i/d} = s^{-2i/(d-2)} ,
$$

bằng 1 với cặp nhanh nhất và $$1/s$$ với cặp chậm nhất; từ cặp này sang cặp kế tiếp, nó giảm theo cùng một hệ số. Với $$d = 128$$ và $$s = 8$$, cơ số tăng từ 10,000 lên khoảng 82,700. Cách này được đề xuất không chính thức vào năm 2023 dưới tên "NTK-aware" scaling, theo neural tangent kernel, một lý thuyết về cách mạng học mà ở đây ta không cần đến. Với nó, mô hình vẫn dùng được ngay cả khi không fine-tune, và còn tốt hơn nếu có fine-tuning. Ngày nay nhiều mô hình dùng cơ số lớn hơn ngay từ đầu hoặc trong một giai đoạn huấn luyện về sau: Code Llama của Meta dùng cơ số 1,000,000 khi fine-tune cho ngữ cảnh dài, còn Llama 3 huấn luyện với 500,000 ngay từ đầu.

NTK-aware scaling có một điểm yếu: chỉ cặp chậm nhất được làm chậm đủ $$s$$ lần, trong khi mọi cặp chưa quay hết một vòng đều cần mức đó. Trong lúc huấn luyện, cặp 50 quay được 0.49 vòng. Với $$s = 8$$, nó chỉ bị làm chậm $$8^{50/63} \approx 5.2$$ lần thay vì 8, nên ở 32K nó quay tới 0.75 vòng, và những góc vượt quá 0.49 vòng là góc mới.

### YaRN {#yarn}
YaRN (Peng và cộng sự, 2023) xử lý mỗi cặp tùy theo những gì nó đã thấy. Hãy đếm số vòng cặp đó quay được trong độ dài huấn luyện, $$r_i = L/\lambda_i$$ (cột cuối của bảng ở trên), rồi so với hai ngưỡng $$\alpha$$ và $$\beta$$:

- $$r_i$$ lớn (nhiều vòng, $$r_i > \beta$$): cặp này đã gặp mọi góc; để nguyên.
- $$r_i$$ nhỏ (chưa tới một vòng, $$r_i < \alpha$$): nội suy hoàn toàn, $$\omega_i \to \omega_i/s$$.
- ở giữa: pha trộn tuyến tính giữa hai cách trên.

Với các giá trị trong bài báo cho Llama, $$\alpha = 1$$ và $$\beta = 32$$, ở $$L = 4096$$ thì 18 cặp quay chưa tới một vòng được nội suy hoàn toàn, 21 cặp nhanh nhất được giữ nguyên, và 25 cặp ở giữa được pha trộn. Llama 3.1 dùng một phương pháp cùng loại, cũng làm chậm các cặp nhanh và chậm theo mức khác nhau.

YaRN cũng sửa một tác dụng phụ của độ dài. Trong ngữ cảnh dài hơn, softmax chia tổng trọng số 1 cho nhiều key hơn, nên key liên quan nhận phần nhỏ hơn. Để nó lại nhận nhiều trọng số hơn, bài báo nhân cả query lẫn key với $$0.1 \ln s + 1$$. Ở $$s = 8$$, hệ số này là $$1.21$$, nên các điểm số đi vào softmax, vốn là tích của một query và một key, tăng lên $$1.21^2 \approx 1.46$$ lần. Điểm số lớn hơn thì chênh lệch cũng lớn hơn, và khi đó softmax dồn nhiều trọng số hơn cho điểm cao nhất.

<figure class="nb-fig">
<svg viewBox="0 0 520 280" width="520" role="img" aria-label="Hệ số co tần số của từng cặp với nội suy vị trí, NTK-aware scaling và YaRN khi mở rộng một mô hình RoPE 4K lên tám lần">
<line class="grid" x1="60" y1="40.0" x2="470" y2="40.0"/>
<text class="ts" text-anchor="end" x="52" y="44.0">1</text>
<line class="grid" x1="60" y1="100.0" x2="470" y2="100.0"/>
<text class="ts" text-anchor="end" x="52" y="104.0">1/2</text>
<line class="grid" x1="60" y1="160.0" x2="470" y2="160.0"/>
<text class="ts" text-anchor="end" x="52" y="164.0">1/4</text>
<line class="grid" x1="60" y1="220.0" x2="470" y2="220.0"/>
<text class="ts" text-anchor="end" x="52" y="224.0">1/8</text>
<line class="ax" x1="60" y1="220" x2="470" y2="220"/>
<line class="ax" x1="60" y1="30" x2="60" y2="220"/>
<text class="ts tc" x="60.0" y="236">0</text>
<text class="ts tc" x="164.1" y="236">16</text>
<text class="ts tc" x="268.3" y="236">32</text>
<text class="ts tc" x="359.4" y="236">46</text>
<text class="ts tc" x="470.0" y="236">63</text>
<text class="ts tc" x="265" y="254">chỉ số cặp i (nhanh, bước sóng ngắn → chậm, bước sóng dài)</text>
<text class="ts" x="8" y="22">ω mới / ω cũ</text>
<rect class="fm" x="353.1" y="30" width="116.9" height="190"/>
<text class="ts tc" x="411.5" y="56">chưa tới 1 vòng ở 4K</text>
<path class="c2 thick" d="M60.0,220.0 L66.5,220.0 L73.0,220.0 L79.5,220.0 L86.0,220.0 L92.5,220.0 L99.0,220.0 L105.6,220.0 L112.1,220.0 L118.6,220.0 L125.1,220.0 L131.6,220.0 L138.1,220.0 L144.6,220.0 L151.1,220.0 L157.6,220.0 L164.1,220.0 L170.6,220.0 L177.1,220.0 L183.7,220.0 L190.2,220.0 L196.7,220.0 L203.2,220.0 L209.7,220.0 L216.2,220.0 L222.7,220.0 L229.2,220.0 L235.7,220.0 L242.2,220.0 L248.7,220.0 L255.2,220.0 L261.7,220.0 L268.3,220.0 L274.8,220.0 L281.3,220.0 L287.8,220.0 L294.3,220.0 L300.8,220.0 L307.3,220.0 L313.8,220.0 L320.3,220.0 L326.8,220.0 L333.3,220.0 L339.8,220.0 L346.3,220.0 L352.9,220.0 L359.4,220.0 L365.9,220.0 L372.4,220.0 L378.9,220.0 L385.4,220.0 L391.9,220.0 L398.4,220.0 L404.9,220.0 L411.4,220.0 L417.9,220.0 L424.4,220.0 L431.0,220.0 L437.5,220.0 L444.0,220.0 L450.5,220.0 L457.0,220.0 L463.5,220.0 L470.0,220.0"/>
<path class="c1 thick" d="M60.0,40.0 L66.5,42.9 L73.0,45.7 L79.5,48.6 L86.0,51.4 L92.5,54.3 L99.0,57.1 L105.6,60.0 L112.1,62.9 L118.6,65.7 L125.1,68.6 L131.6,71.4 L138.1,74.3 L144.6,77.1 L151.1,80.0 L157.6,82.9 L164.1,85.7 L170.6,88.6 L177.1,91.4 L183.7,94.3 L190.2,97.1 L196.7,100.0 L203.2,102.9 L209.7,105.7 L216.2,108.6 L222.7,111.4 L229.2,114.3 L235.7,117.1 L242.2,120.0 L248.7,122.9 L255.2,125.7 L261.7,128.6 L268.3,131.4 L274.8,134.3 L281.3,137.1 L287.8,140.0 L294.3,142.9 L300.8,145.7 L307.3,148.6 L313.8,151.4 L320.3,154.3 L326.8,157.1 L333.3,160.0 L339.8,162.9 L346.3,165.7 L352.9,168.6 L359.4,171.4 L365.9,174.3 L372.4,177.1 L378.9,180.0 L385.4,182.9 L391.9,185.7 L398.4,188.6 L404.9,191.4 L411.4,194.3 L417.9,197.1 L424.4,200.0 L431.0,202.9 L437.5,205.7 L444.0,208.6 L450.5,211.4 L457.0,214.3 L463.5,217.1 L470.0,220.0"/>
<path class="c3 thick" d="M60.0,40.0 L66.5,40.0 L73.0,40.0 L79.5,40.0 L86.0,40.0 L92.5,40.0 L99.0,40.0 L105.6,40.0 L112.1,40.0 L118.6,40.0 L125.1,40.0 L131.6,40.0 L138.1,40.0 L144.6,40.0 L151.1,40.0 L157.6,40.0 L164.1,40.0 L170.6,40.0 L177.1,40.0 L183.7,40.0 L190.2,40.0 L196.7,40.6 L203.2,51.8 L209.7,62.8 L216.2,73.6 L222.7,84.1 L229.2,94.4 L235.7,104.5 L242.2,114.3 L248.7,123.7 L255.2,132.8 L261.7,141.6 L268.3,149.9 L274.8,157.9 L281.3,165.4 L287.8,172.5 L294.3,179.2 L300.8,185.4 L307.3,191.2 L313.8,196.5 L320.3,201.4 L326.8,205.9 L333.3,209.9 L339.8,213.6 L346.3,216.9 L352.9,219.9 L359.4,220.0 L365.9,220.0 L372.4,220.0 L378.9,220.0 L385.4,220.0 L391.9,220.0 L398.4,220.0 L404.9,220.0 L411.4,220.0 L417.9,220.0 L424.4,220.0 L431.0,220.0 L437.5,220.0 L444.0,220.0 L450.5,220.0 L457.0,220.0 L463.5,220.0 L470.0,220.0"/>
<line class="c2 thick" x1="80" y1="164" x2="102" y2="164"/>
<text class="ts" x="108" y="168">position interpolation</text>
<line class="c1 thick" x1="80" y1="181" x2="102" y2="181"/>
<text class="ts" x="108" y="185">NTK-aware (tăng cơ số)</text>
<line class="c3 thick" x1="80" y1="198" x2="102" y2="198"/>
<text class="ts" x="108" y="202">YaRN (theo từng phần)</text>
</svg>
<figcaption>Hình 2. Mỗi cặp RoPE bị làm chậm bao nhiêu khi một mô hình huấn luyện ở 4K (kích thước head 128, cơ số 10,000) được mở rộng 8× lên 32K. Position interpolation (cam) làm chậm mọi cặp 8 lần. NTK-aware scaling (xanh dương) giữ nguyên cặp nhanh nhất và làm chậm cặp chậm nhất 8 lần, thay đổi theo cấp số nhân ở giữa. YaRN (xanh lá) giữ nguyên mọi cặp quay hơn 32 vòng trong 4K, nội suy hoàn toàn 18 cặp quay chưa tới một vòng (vùng tô nền) và pha trộn phần còn lại.</figcaption>
</figure>

**Fine-tuning vẫn còn vai trò gì.** Cả ba phương pháp đều thay đổi các góc mà mô hình nhìn thấy, trong khi các attention head đã học với các góc cũ. Vì vậy sau đó mô hình thường được huấn luyện thêm một ít trên tài liệu dài. ALiBi, một cách mã hóa vị trí khác, trừ vào mỗi điểm số một mức phạt tăng theo khoảng cách ([[Positional Encoding#Long contexts|xem Mã hóa vị trí]]). Nó được thiết kế để hoạt động ngoài độ dài đã huấn luyện mà không cần những bước này, nhưng phần lớn các mô hình mở lớn dùng RoPE với một trong các cách scaling ở trên.

## Attend tới ít token hơn {#attending-to-fewer-tokens}
Các phương pháp cho đến đây giải quyết vấn đề thứ ba, tức các vị trí. Chi phí bậc hai của attention vẫn còn. Có thể giảm nó bằng cách cho mỗi query chỉ nhìn một phần các key.

### Cửa sổ trượt {#sliding-windows}
Trong **sliding-window attention** (attention cửa sổ trượt), query ở vị trí $$t$$ chỉ attend tới $$W$$ vị trí gần nhất, $$t - W + 1, \dots, t$$. Khi đó chi phí attention cho mỗi token tỷ lệ với $$W d$$ thay vì $$n d$$, nên tổng chi phí tăng tỷ lệ với $$n$$ chứ không phải $$n^2$$. KV cache ngừng tăng khi đạt $$W$$ token mỗi lớp.

Thông tin vẫn đi xa hơn $$W$$ được, nhờ độ sâu. Lớp 1 cho vị trí $$t$$ nhìn tới $$t - W + 1$$; lớp 2 cho nó nhìn thấy những gì *vị trí đó* đã thấy ở lớp 1, tức lùi xa tới $$2(W - 1)$$; sau $$\ell$$ lớp, một vị trí có thể chịu ảnh hưởng của khoảng $$\ell\, W$$ token gần nhất. Phạm vi này gọi là **vùng tiếp nhận** (receptive field), và nó cũng mở rộng theo cách đó trong các lớp tích chập xếp chồng ([[Convolutional Neural Networks]]). Mistral 7B dùng $$W = 4096$$ với 32 lớp, cho tầm nhìn lý thuyết khoảng $$32 \times 4096 = 131{,}072$$ token. Trong thực tế mô hình dùng được ít hơn nhiều. Một dữ kiện ở rất xa phía trước phải được chuyển từ vị trí này sang vị trí khác, hết lớp này đến lớp khác, và ở mỗi bước nó phải chung một vector với mọi thứ khác mà vị trí đó đang lưu. Vì vậy một chi tiết chính xác, chẳng hạn một con số, nằm xa ngoài cửa sổ thường bị mất.

Có hai bổ sung thường gặp. Thứ nhất là xen các lớp cửa sổ trượt với các lớp attend tới mọi token. Gemma 2 của Google có một lớp cửa sổ cho mỗi lớp đầy đủ, còn Gemma 3 có năm. Nhờ vậy nhiều lớp rất rẻ mà vẫn có những lớp nhìn được mọi nơi.

Thứ hai liên quan đến vài token đầu tiên của văn bản. Các trọng số attention của một query phải có tổng bằng 1, kể cả khi không token nào phía trước liên quan. Các mô hình học cách đặt phần trọng số không cần đến vào những token đầu tiên, bất kể đó là token gì. Các token này gọi là **attention sink**. Xiao và cộng sự (2023, StreamingLLM) phát hiện rằng mô hình hỏng khi cửa sổ trượt bỏ đi những token này. Khi giữ lại vài token đó cùng với cửa sổ, mô hình đọc được những văn bản dài hơn rất nhiều so với văn bản nó được huấn luyện.

### Mẫu thưa và token toàn cục {#sparse-patterns-and-global-tokens}
Longformer (Beltagy và cộng sự, 2020) kết hợp một cửa sổ cục bộ với vài token **toàn cục** (global): chúng attend tới mọi vị trí và mọi vị trí cũng attend tới chúng; BigBird, một mô hình tương tự, còn cho mỗi query attend tới vài vị trí chọn ngẫu nhiên. Nhờ token toàn cục, thông tin từ vị trí bất kỳ đến được mọi vị trí khác qua hai bước: từ key tới token toàn cục ở một lớp, rồi từ đó tới query ở lớp kế tiếp. Hình 3 so sánh các mặt nạ.

<figure class="nb-fig">
<svg viewBox="0 0 624 258" width="624" role="img" aria-label="Các mặt nạ attention: nhân quả đầy đủ, cửa sổ trượt rộng 4, và cửa sổ rộng 3 cộng một token toàn cục đầu tiên">
<rect class="fm" x="20" y="40" width="166" height="12"/>
<rect class="f1" x="20" y="40" width="12" height="12"/>
<rect class="fm" x="20" y="54" width="166" height="12"/>
<rect class="f1" x="20" y="54" width="26" height="12"/>
<rect class="fm" x="20" y="68" width="166" height="12"/>
<rect class="f1" x="20" y="68" width="40" height="12"/>
<rect class="fm" x="20" y="82" width="166" height="12"/>
<rect class="f1" x="20" y="82" width="54" height="12"/>
<rect class="fm" x="20" y="96" width="166" height="12"/>
<rect class="f1" x="20" y="96" width="68" height="12"/>
<rect class="fm" x="20" y="110" width="166" height="12"/>
<rect class="f1" x="20" y="110" width="82" height="12"/>
<rect class="fm" x="20" y="124" width="166" height="12"/>
<rect class="f1" x="20" y="124" width="96" height="12"/>
<rect class="fm" x="20" y="138" width="166" height="12"/>
<rect class="f1" x="20" y="138" width="110" height="12"/>
<rect class="fm" x="20" y="152" width="166" height="12"/>
<rect class="f1" x="20" y="152" width="124" height="12"/>
<rect class="fm" x="20" y="166" width="166" height="12"/>
<rect class="f1" x="20" y="166" width="138" height="12"/>
<rect class="fm" x="20" y="180" width="166" height="12"/>
<rect class="f1" x="20" y="180" width="152" height="12"/>
<rect class="fm" x="20" y="194" width="166" height="12"/>
<rect class="f1" x="20" y="194" width="166" height="12"/>
<text class="ts tc" x="104" y="30">nhân quả đầy đủ: 78 điểm</text>
<text class="ts tc" x="104" y="222">vị trí key →</text>
<rect class="fm" x="228" y="40" width="166" height="12"/>
<rect class="f1" x="228" y="40" width="12" height="12"/>
<rect class="fm" x="228" y="54" width="166" height="12"/>
<rect class="f1" x="228" y="54" width="26" height="12"/>
<rect class="fm" x="228" y="68" width="166" height="12"/>
<rect class="f1" x="228" y="68" width="40" height="12"/>
<rect class="fm" x="228" y="82" width="166" height="12"/>
<rect class="f1" x="228" y="82" width="54" height="12"/>
<rect class="fm" x="228" y="96" width="166" height="12"/>
<rect class="f1" x="242" y="96" width="54" height="12"/>
<rect class="fm" x="228" y="110" width="166" height="12"/>
<rect class="f1" x="256" y="110" width="54" height="12"/>
<rect class="fm" x="228" y="124" width="166" height="12"/>
<rect class="f1" x="270" y="124" width="54" height="12"/>
<rect class="fm" x="228" y="138" width="166" height="12"/>
<rect class="f1" x="284" y="138" width="54" height="12"/>
<rect class="fm" x="228" y="152" width="166" height="12"/>
<rect class="f1" x="298" y="152" width="54" height="12"/>
<rect class="fm" x="228" y="166" width="166" height="12"/>
<rect class="f1" x="312" y="166" width="54" height="12"/>
<rect class="fm" x="228" y="180" width="166" height="12"/>
<rect class="f1" x="326" y="180" width="54" height="12"/>
<rect class="fm" x="228" y="194" width="166" height="12"/>
<rect class="f1" x="340" y="194" width="54" height="12"/>
<text class="ts tc" x="312" y="30">cửa sổ trượt W = 4: 42</text>
<text class="ts tc" x="312" y="222">vị trí key →</text>
<rect class="fm" x="436" y="40" width="166" height="12"/>
<rect class="f1" x="436" y="40" width="12" height="12"/>
<rect class="fm" x="436" y="54" width="166" height="12"/>
<rect class="f1" x="436" y="54" width="26" height="12"/>
<rect class="fm" x="436" y="68" width="166" height="12"/>
<rect class="f1" x="436" y="68" width="40" height="12"/>
<rect class="fm" x="436" y="82" width="166" height="12"/>
<rect class="f1" x="436" y="82" width="54" height="12"/>
<rect class="fm" x="436" y="96" width="166" height="12"/>
<rect class="f1" x="436" y="96" width="12" height="12"/>
<rect class="f1" x="464" y="96" width="40" height="12"/>
<rect class="fm" x="436" y="110" width="166" height="12"/>
<rect class="f1" x="436" y="110" width="12" height="12"/>
<rect class="f1" x="478" y="110" width="40" height="12"/>
<rect class="fm" x="436" y="124" width="166" height="12"/>
<rect class="f1" x="436" y="124" width="12" height="12"/>
<rect class="f1" x="492" y="124" width="40" height="12"/>
<rect class="fm" x="436" y="138" width="166" height="12"/>
<rect class="f1" x="436" y="138" width="12" height="12"/>
<rect class="f1" x="506" y="138" width="40" height="12"/>
<rect class="fm" x="436" y="152" width="166" height="12"/>
<rect class="f1" x="436" y="152" width="12" height="12"/>
<rect class="f1" x="520" y="152" width="40" height="12"/>
<rect class="fm" x="436" y="166" width="166" height="12"/>
<rect class="f1" x="436" y="166" width="12" height="12"/>
<rect class="f1" x="534" y="166" width="40" height="12"/>
<rect class="fm" x="436" y="180" width="166" height="12"/>
<rect class="f1" x="436" y="180" width="12" height="12"/>
<rect class="f1" x="548" y="180" width="40" height="12"/>
<rect class="fm" x="436" y="194" width="166" height="12"/>
<rect class="f1" x="436" y="194" width="12" height="12"/>
<rect class="f1" x="562" y="194" width="40" height="12"/>
<text class="ts tc" x="520" y="30">cửa sổ 3 + token đầu: 42</text>
<text class="ts tc" x="520" y="222">vị trí key →</text>
<text class="ts" x="20" y="242">hàng: vị trí query 1 đến 12, từ trên xuống; xanh = được attend</text>
</svg>
<figcaption>Hình 3. Mỗi query (hàng) được phép attend tới những key (cột) nào, với 12 token. Attention nhân quả đầy đủ tính 78 điểm số và tăng theo n²/2. Cửa sổ 4 tính nhiều nhất 4 điểm số mỗi hàng (ở đây là 42) và tăng theo nW. Cửa sổ 3 cộng token đầu tiên, tức mẫu attention sink, cũng tính 42 điểm số, nhưng mọi query đều giữ được một đường nối trực tiếp tới đầu chuỗi.</figcaption>
</figure>

**Chọn key theo nội dung.** Các mẫu ở trên chọn key theo vị trí, nên một dữ kiện nằm xa ngoài cửa sổ chỉ tới được qua một token toàn cục hoặc qua nhiều bước nhảy. Một nhóm sparse attention mới hơn, được huấn luyện cùng với mô hình, chọn key theo nội dung. Trong DeepSeek Sparse Attention (2025), một bộ chấm điểm nhỏ so query với mọi token đứng trước, chỉ tốn một phần nhỏ chi phí thông thường, rồi giữ lại 2,048 token tốt nhất; sau đó attention thông thường chỉ chạy trên các token này, nên ở 128K token, số key cho mỗi query ít hơn tới $$131{,}072 / 2{,}048 = 64$$ lần. Bộ chấm điểm vẫn là bậc hai, chỉ rẻ hơn nhiều cho mỗi cặp, và KV cache không nhỏ đi, vì một query về sau có thể chọn bất kỳ token nào. [DeepSeek-V4](https://arxiv.org/abs/2606.19348) (2026) thu nhỏ cả cache: nó gộp key và value của các token cạnh nhau trước, rồi mới chọn trong các mục đã gộp. Các tác giả báo cáo cache chỉ còn một phần mười so với trước ở một triệu token.

Có những mô hình bỏ hẳn softmax attention. Linear attention và [[State-Space Models]] giữ một bản tóm tắt có kích thước cố định (trạng thái) thay vì một cache lớn dần, nên mỗi token mới tốn chi phí như nhau dù ngữ cảnh dài đến đâu. Nhưng mọi thứ đã đọc phải nằm vừa trong trạng thái này, nên rất khó nhớ lại chính xác một token bất kỳ ở phía trước. Một cách dung hòa phổ biến là mô hình có phần lớn các lớp dùng trạng thái như vậy hoặc cửa sổ trượt, và vài lớp dùng attention đầy đủ.

## Mô hình có dùng ngữ cảnh của nó không? {#does-the-model-use-its-context}
Một mô hình chạy được ở 128K token mà không báo lỗi chưa chắc đã dùng được 128K token thông tin. Độ dài ghi trên model card (bản mô tả mô hình) chỉ cho biết mô hình nhận được đầu vào dài như vậy. Độ dài mà đến đó nó vẫn còn trả lời đúng, gọi là **ngữ cảnh hiệu dụng** (effective context), thì phải đo mới biết.

### Needle in a haystack (mò kim đáy bể) {#needle-in-a-haystack}
Phép thử đơn giản nhất giấu một dữ kiện (cây "kim", chẳng hạn "The secret code is 7341") ở một độ sâu được chọn (chẳng hạn sau 30% văn bản) bên trong một văn bản dài không liên quan ("đống cỏ khô"), rồi hỏi lại dữ kiện đó. Thay đổi tổng độ dài và độ sâu sẽ cho một lưới các giá trị accuracy, thường được vẽ thành heatmap. Các mô hình yếu thất bại trong một dải độ sâu hoặc khi vượt quá một độ dài nào đó. Các mô hình mạnh ngày nay đạt gần 100% ở phiên bản cơ bản, điều đó cho thấy truy xuất thuần túy một chuỗi ký tự đặc biệt là trường hợp dễ: cây kim khác hẳn những gì xung quanh nó, và chỉ một attention head cũng tìm ra nó theo nội dung.

Các bài kiểm tra khó hơn (RULER, Hsieh và cộng sự, 2024, là một bộ được dùng rộng rãi) thêm vào nhiều cây kim, các cây kim giả trông giống cây kim thật (yếu tố gây nhiễu), các chuỗi mệnh đề rải khắp tài liệu (x = 5, về sau y = x, về sau nữa "y bằng mấy?"), và các câu hỏi về cả văn bản (những từ nào xuất hiện nhiều nhất?). Trên các bài này, accuracy thường giảm từ rất sớm, trước khi chạm tới độ dài được quảng cáo, nên ngữ cảnh thực sự hữu ích của nhiều mô hình chỉ là một phần nhỏ của con số ghi trên model card. Đánh giá cẩn thận những tuyên bố như vậy là một phần của [[Evaluating LLMs]].

### Lost in the middle (lạc ở giữa) {#lost-in-the-middle}
Liu và cộng sự (2023) đưa cho mô hình một câu hỏi cùng 20 tài liệu tìm được bằng tìm kiếm, trong đó chỉ đúng một tài liệu chứa câu trả lời, rồi dời tài liệu đó từ vị trí đầu tiên đến vị trí cuối cùng. Accuracy có **hình chữ U**. Với mô hình trong Hình 4, nó vào khoảng 76% khi tài liệu đúng nằm đầu tiên, 54% khi nằm gần giữa và 63% khi nằm cuối cùng. Khi không có tài liệu nào, mô hình đạt khoảng 56%, cao hơn ở các vị trí giữa. Có hai nguyên nhân hợp lý. Văn bản huấn luyện thường có nội dung quan trọng ở đầu (tiêu đề, chỉ dẫn) và ở cuối (đoạn văn đang được viết tiếp). Và với RoPE, attention có xu hướng yếu dần theo khoảng cách, nên ưu ái các token ở gần.

<figure class="nb-fig">
<img src="/assets/img/notebook/long-context-lost-in-the-middle.svg" alt="Accuracy theo vị trí của tài liệu chứa câu trả lời, từ thứ 1 đến thứ 20, cho gpt-3.5-turbo-0613 với 20 tài liệu đã truy xuất (khoảng 4K token). Accuracy khoảng 76% ở vị trí 1, giảm xuống khoảng 54% quanh vị trí 10, rồi tăng lên khoảng 63% ở vị trí 20. Một đường ngang màu đỏ đánh dấu accuracy khi không có tài liệu (closed-book), khoảng 56%." width="420" loading="lazy">
<figcaption>Hình 4. Lost in the middle: accuracy hỏi–đáp của một mô hình chat khi được cho 20 tài liệu đã truy xuất, khi tài liệu chứa câu trả lời được dời từ vị trí đầu tiên đến vị trí cuối cùng. Mô hình dùng tốt nhất các tài liệu đầu (primacy), rồi đến các tài liệu cuối (recency). Ở các vị trí giữa, accuracy rơi xuống dưới đường đỏ, tức điểm số khi không có tài liệu nào.
<span class="nb-credit">Nguồn: Liu và cộng sự (2023), <a href="https://arxiv.org/abs/2307.03172">Lost in the Middle: How Language Models Use Long Contexts</a>, Hình 1.</span></figcaption>
</figure>

Đường cong này có từ năm 2023, và hiệu ứng mạnh hay yếu còn tùy mô hình và tác vụ. Một thử nghiệm năm 2025 trên 18 mô hình mới hơn (Hong và cộng sự, Context Rot) giấu một dữ kiện ở 11 độ sâu khác nhau và không thấy độ sâu có ảnh hưởng rõ rệt. Điều họ thấy là accuracy giảm khi đầu vào dài ra, dù câu hỏi vẫn giữ nguyên, và giảm nhanh hơn khi câu hỏi được diễn đạt khác với đoạn văn chứa câu trả lời, hoặc khi có những đoạn khác trông giống câu trả lời.

Với prompt của bạn, điều này có nghĩa là:

- Đặt chỉ dẫn và câu hỏi **sau** một tài liệu dài, thêm vào hoặc thay cho việc đặt chúng ở phía trước.
- Đừng mặc định rằng càng nhiều ngữ cảnh càng tốt. Một [[Retrieval-Augmented Generation|bộ truy xuất]] là một bước tìm kiếm chọn ra các đoạn liên quan nhất đến câu hỏi. Đưa cho mô hình 5 đoạn tốt nhất thường hiệu quả hơn dán vào 200 đoạn, và phần đoạn trích dùng ít token hơn 40 lần.
- Hãy đo trên chính tác vụ của bạn ở chính độ dài của bạn: một mô hình ngữ cảnh dài chạy tốt ở 16K có thể kém đi ở 100K.

### Ngữ cảnh dài hay truy xuất? {#long-context-or-retrieval}
Cả hai cách đều có chỗ dùng, và có thể kết hợp với nhau. Truy xuất dùng được cho kho tài liệu cỡ nào cũng được và giữ cho prompt ngắn, nhưng nếu bước tìm kiếm bỏ sót đoạn đúng thì mô hình không bao giờ thấy nó. Ngữ cảnh dài cho mô hình nhìn thấy mọi thứ và suy luận xuyên qua những phần cách xa nhau (cả một codebase, cả một bản hợp đồng), với cái giá là chi phí prefill bậc hai và một cache lớn. Khi có nhiều câu hỏi về cùng một tài liệu, cache của tài liệu đó có thể được tính một lần rồi dùng lại cho mỗi câu hỏi ([[KV Cache#Paged memory|prefix caching]]). Các agent ([[LLM Agents and Tool Use]]) nằm ở giữa: chúng tích lũy những bản ghi dài về các lần gọi công cụ và phải quyết định giữ lại, tóm tắt hay bỏ đi phần nào.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình có 40 lớp, 8 KV head kích thước 128, và lưu cache ở bf16. KV cache của nó cho một chuỗi 64K token (65,536) lớn bao nhiêu?</summary>

Mỗi token cần $$2 \cdot 40 \cdot 8 \cdot 128 \cdot 2 = 163{,}840$$ byte, tức 160 KiB. Nhân với 65,536 token được $$160 \times 64$$ MiB $$= 10{,}240$$ MiB, tức 10 GiB, chỉ cho một chuỗi (xem [Bộ nhớ cho KV cache](#memory-for-the-kv-cache)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một prompt dài thêm từ 32K lên 64K token. FLOPs cho trọng số và FLOPs cho attention ở bước prefill thay đổi thế nào, và FlashAttention có làm câu trả lời khác đi không?</summary>

FLOPs cho trọng số tăng gấp đôi, vì đó là chi phí cố định cho mỗi token. FLOPs cho attention tăng gấp bốn, vì có gấp đôi số token và mỗi token attend tới gấp đôi số token đứng trước. FlashAttention không thay đổi điều này: nó tránh phải lưu ma trận điểm $$n \times n$$, nhưng khối lượng tính toán vẫn là bậc hai.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình dùng sliding-window attention với $$W = 1024$$ ở cả 24 lớp. Về lý thuyết thông tin đi ngược lại được bao xa, và bạn nên trông cậy vào nó đến mức nào?</summary>

Khoảng $$\ell\,W = 24 \times 1024 = 24{,}576$$ token, vì mỗi lớp nới vùng nhìn thêm một cửa sổ. Trên thực tế, các chi tiết chính xác thường bị mất khi phải chuyển qua nhiều lớp, nên đừng trông cậy vào việc nhớ chính xác những gì ở xa hơn nhiều so với một cửa sổ 1,024 token (xem [Cửa sổ trượt](#sliding-windows)).

</details>

## Tìm hiểu thêm {#learn-more}
- [Su et al., RoFormer](https://arxiv.org/abs/2104.09864): bài báo về RoPE, gồm cách suy ra phép quay và lập luận về sự suy giảm theo khoảng cách xa.
- [Chen et al., Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595): position interpolation, và vì sao ngoại suy RoPE thất bại.
- [Peng et al., YaRN](https://arxiv.org/abs/2309.00071): nội suy theo từng phần (by-parts) và attention temperature, kèm phần tổng quan rõ ràng về NTK-aware scaling.
- [Liu et al., Lost in the Middle](https://arxiv.org/abs/2307.03172): các đường cong accuracy hình chữ U cho hỏi–đáp nhiều tài liệu và truy xuất key-value.
- [Hong et al., Context Rot](https://www.trychroma.com/research/context-rot): 18 mô hình trên cùng những tác vụ đơn giản khi đầu vào dài dần, có và không có yếu tố gây nhiễu.
- [Beltagy et al., Longformer](https://arxiv.org/abs/2004.05150): cửa sổ trượt có giãn cách (dilation) và token toàn cục.
- [DeepSeek-AI, DeepSeek-V3.2](https://arxiv.org/abs/2512.02556): Mục 2.1 mô tả sparse attention chọn key theo nội dung.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): phần về context parallelism và ring attention để huấn luyện trên các chuỗi rất dài.
