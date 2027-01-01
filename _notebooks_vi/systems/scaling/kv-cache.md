---
title: KV Cache
updated: 2027-01-01
order: 10
tags: [scaling, inference]
---
> **Vì sao quan trọng?** Khi mô hình ngôn ngữ sinh văn bản từng token một, key và value của mọi token phía trước không bao giờ thay đổi, nên tính lại chúng ở mỗi bước là hoàn toàn lãng phí. Lưu chúng vào cache khiến mỗi bước decode rẻ về FLOPs, nhưng chính cache lại trở thành thứ ngốn nhiều bộ nhớ và băng thông GPU nhất khi phục vụ LLM. Kích thước cache quyết định một GPU phục vụ được bao nhiêu người dùng. Đó là lý do grouped-query attention, cache fp8 và paged memory (bộ nhớ phân trang) ra đời.

**Cần biết trước:** [[Attention]] · [[Next-Token Prediction]] · [[Quantization]] · [[Memory Hierarchy and Bandwidth]] · [[Roofline Model]] · [[FLOPs and Memory of a Transformer]] · [[FlashAttention]]<br>**Đọc tiếp:** [[Inference Serving]]
{: .nb-path}

## Quá trình sinh văn bản tính lại những gì {#what-generation-recomputes}
Một [[Language Models|mô hình ngôn ngữ]] chỉ có decoder sinh văn bản bằng cách [[Next-Token Prediction|dự đoán token tiếp theo]]: chạy mô hình trên prefix $$x_1, \dots, x_t$$, lấy mẫu $$x_{t+1}$$ từ phân phối ở vị trí cuối ([[Decoding and Sampling]]), nối nó vào, rồi lặp lại.

Nếu làm y nguyên như vậy, bước nào cũng đưa cả prefix qua mô hình lần nữa: 1 token, rồi 2, rồi 3, cứ thế tiếp. Viết 1,000 token theo cách này phải xử lý $$1 + 2 + \dots + 1000 = 500{,}500$$ token, dù chỉ có 1,000 token là mới. Tổng quát, với $$N$$ tham số, bước $$t$$ tốn khoảng $$2N t$$ FLOPs, nên sinh $$T$$ token tốn khoảng $$2N \sum_t t \approx N T^2$$: tăng theo bình phương độ dài, và gần như toàn bộ là việc làm lặp lại.

Vì sao lại lặp? Vì các token trước không nhìn thấy các token sau. Trong "The cat sat", causal mask chỉ cho "cat" nhìn "The" và chính nó. Khi "sat" được thêm vào, không có gì mà "cat" nhìn thấy bị thay đổi, nên mô hình tính ra cho "cat" đúng những con số như trước.

Để kiểm tra điều này cho mọi lớp, hãy xem một lớp tính gì cho token $$i$$. Query, key và value của nó là các ánh xạ tuyến tính của hidden state của token đó: $$q_i = h_i W_Q$$, $$k_i = h_i W_K$$, $$v_i = h_i W_V$$. Vậy chỉ cần chứng tỏ rằng $$h_i$$ ở mọi lớp chỉ phụ thuộc vào các token $$1, \dots, i$$. Ta đi lên từng lớp một:

- ở lớp 1, $$h_i$$ là embedding của $$x_i$$ cộng với vị trí của nó: chỉ phụ thuộc vào token $$i$$;
- nếu ở lớp $$\ell$$, mọi hidden state $$h_j$$ với $$j \le i$$ chỉ phụ thuộc vào các token $$\le j$$, thì output attention của lớp $$\ell$$ ở vị trí $$i$$ chỉ trộn $$v_1, \dots, v_i$$, nên $$h_i$$ ở lớp $$\ell + 1$$ cũng chỉ phụ thuộc vào các token $$\le i$$.

Vì vậy, thêm token $$t+1$$ **không làm thay đổi gì** ở các vị trí $$1, \dots, t$$, ở bất kỳ lớp nào. Key và value của chúng vẫn là đúng những con số đó ở mọi bước sau. Việc mới duy nhất ở bước $$t+1$$ là đường đi riêng của token mới qua mạng: các phép chiếu của nó, các MLP của nó, và attention của nó lên các token trước.

## Cache {#the-cache}
Vậy thì lưu chúng lại. Ở mỗi lớp, giữ một ma trận key và một ma trận value lớn dần theo thời gian. Ở mỗi bước decode:

1. chạy token mới qua từng lớp, tính $$q$$, $$k$$, $$v$$ của nó;
2. **nối thêm** $$k$$ và $$v$$ vào cache của lớp đó;
3. tính attention: điểm $$q \cdot k_j / \sqrt{d_{\text{head}}}$$ với cả $$t$$ key trong cache, qua softmax, rồi lấy tổng có trọng số của $$t$$ value trong cache.

<figure class="nb-fig">
<svg viewBox="0 0 640 250" width="640" role="img" aria-label="Một bước decode: query của token mới tính attention với mọi key và value trong cache; mỗi lớp được nối thêm một cột key và value mới">
<text class="t" x="10" y="60">K cache</text>
<rect class="f1" fill-opacity="0.35" x="90" y="40" width="31" height="28"/>
<rect class="f1" fill-opacity="0.35" x="124" y="40" width="31" height="28"/>
<rect class="f1" fill-opacity="0.35" x="158" y="40" width="31" height="28"/>
<rect class="f1" fill-opacity="0.35" x="192" y="40" width="31" height="28"/>
<rect class="f1" fill-opacity="0.35" x="226" y="40" width="31" height="28"/>
<rect class="f1" fill-opacity="0.35" x="260" y="40" width="31" height="28"/>
<rect class="f1" fill-opacity="0.35" x="294" y="40" width="31" height="28"/>
<rect class="f1" fill-opacity="0.35" x="328" y="40" width="31" height="28"/>
<rect class="f1" fill-opacity="0.35" x="362" y="40" width="31" height="28"/>
<rect class="f1" fill-opacity="0.35" x="396" y="40" width="31" height="28"/>
<rect class="f1" fill-opacity="0.35" x="430" y="40" width="31" height="28"/>
<rect class="f2" fill-opacity="0.8" x="464" y="40" width="31" height="28"/>
<text class="t" x="10" y="170">V cache</text>
<rect class="f3" fill-opacity="0.35" x="90" y="150" width="31" height="28"/>
<rect class="f3" fill-opacity="0.35" x="124" y="150" width="31" height="28"/>
<rect class="f3" fill-opacity="0.35" x="158" y="150" width="31" height="28"/>
<rect class="f3" fill-opacity="0.35" x="192" y="150" width="31" height="28"/>
<rect class="f3" fill-opacity="0.35" x="226" y="150" width="31" height="28"/>
<rect class="f3" fill-opacity="0.35" x="260" y="150" width="31" height="28"/>
<rect class="f3" fill-opacity="0.35" x="294" y="150" width="31" height="28"/>
<rect class="f3" fill-opacity="0.35" x="328" y="150" width="31" height="28"/>
<rect class="f3" fill-opacity="0.35" x="362" y="150" width="31" height="28"/>
<rect class="f3" fill-opacity="0.35" x="396" y="150" width="31" height="28"/>
<rect class="f3" fill-opacity="0.35" x="430" y="150" width="31" height="28"/>
<rect class="f2" fill-opacity="0.8" x="464" y="150" width="31" height="28"/>
<text class="ts tc" x="105" y="30">The</text>
<text class="ts tc" x="139" y="30">cat</text>
<text class="ts tc" x="173" y="30">sat</text>
<text class="ts tc" x="207" y="30">on</text>
<text class="ts tc" x="241" y="30">the</text>
<text class="ts tc" x="275" y="30">mat</text>
<text class="ts tc" x="309" y="30">and</text>
<text class="ts tc" x="343" y="30">then</text>
<text class="ts tc" x="377" y="30">it</text>
<text class="ts tc" x="411" y="30">fell</text>
<text class="ts tc" x="445" y="30">a</text>
<text class="ts tc" x="479" y="30">mới</text>
<rect class="f2" fill-opacity="0.8" x="528" y="100" width="60" height="28"/><text class="t tc" x="558" y="119">q (mới)</text>
<line class="c1 thin" x1="528" y1="108" x2="105" y2="69"/>
<line class="c1 thin" x1="528" y1="108" x2="139" y2="69"/>
<line class="c1 thin" x1="528" y1="108" x2="173" y2="69"/>
<line class="c1 thin" x1="528" y1="108" x2="207" y2="69"/>
<line class="c1 thin" x1="528" y1="108" x2="241" y2="69"/>
<line class="c1 thin" x1="528" y1="108" x2="275" y2="69"/>
<line class="c1 thin" x1="528" y1="108" x2="309" y2="69"/>
<line class="c1 thin" x1="528" y1="108" x2="343" y2="69"/>
<line class="c1 thin" x1="528" y1="108" x2="377" y2="69"/>
<line class="c1 thin" x1="528" y1="108" x2="411" y2="69"/>
<line class="c1 thin" x1="528" y1="108" x2="445" y2="69"/>
<line class="c1 thin" x1="528" y1="108" x2="479" y2="69"/>
<text class="ts" x="90" y="198">xanh dương: query mới tính điểm với mọi key; xanh lá: trọng số softmax trộn mọi value</text>
<line class="c3 thin dash" x1="528" y1="122" x2="105" y2="150"/>
<line class="c3 thin dash" x1="528" y1="122" x2="139" y2="150"/>
<line class="c3 thin dash" x1="528" y1="122" x2="173" y2="150"/>
<line class="c3 thin dash" x1="528" y1="122" x2="207" y2="150"/>
<line class="c3 thin dash" x1="528" y1="122" x2="241" y2="150"/>
<line class="c3 thin dash" x1="528" y1="122" x2="275" y2="150"/>
<line class="c3 thin dash" x1="528" y1="122" x2="309" y2="150"/>
<line class="c3 thin dash" x1="528" y1="122" x2="343" y2="150"/>
<line class="c3 thin dash" x1="528" y1="122" x2="377" y2="150"/>
<line class="c3 thin dash" x1="528" y1="122" x2="411" y2="150"/>
<line class="c3 thin dash" x1="528" y1="122" x2="445" y2="150"/>
<line class="c3 thin dash" x1="528" y1="122" x2="479" y2="150"/>
<text class="ts" x="90" y="216">cam: key và value của token mới, chỉ tính một lần rồi nối vào cache</text>
<text class="ts" x="90" y="234">mỗi lớp (và mỗi KV head) đều có những dải giống như vậy</text>
</svg>
<figcaption>Hình 1. Một bước decode trong một lớp. Token mới tính key và value của nó một lần rồi nối vào cache (màu cam); query của nó tính điểm với mọi key trong cache, và trọng số softmax trộn mọi value trong cache. Key và value của các token khác được dùng lại, không bao giờ tính lại.</figcaption>
</figure>

Giờ đây chi phí của một bước chỉ còn khoảng $$2N$$ FLOPs cho phần trọng số, cộng thêm attention trên cache, vốn tăng tuyến tính theo $$t$$ ($$4 \, t \, d$$ mỗi lớp, [[FLOPs and Memory of a Transformer#Attention FLOPs|FLOPs của attention]]), thay vì $$2Nt$$. Với prompt 1000 token rồi sinh thêm 1000 token, số FLOPs phần trọng số trong pha sinh giảm từ $$2N \sum_{t=1001}^{2000} t \approx 2N \cdot 1.5 \times 10^6$$ xuống $$2N \cdot 1000$$: ít hơn 1500 lần. Không ai sinh văn bản mà không dùng cache.

## Cache lớn đến mức nào {#how-big-it-is}
Với mỗi token, mỗi lớp lưu một vector key và một vector value cho mỗi head key/value (KV head); lớp có $$n_{\text{kv}}$$ KV head, mỗi vector có kích thước $$d_{\text{head}}$$. Với $$L$$ lớp và $$b$$ byte cho mỗi số:

$$
\text{cache bytes per token} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot b .
$$

Hệ số 2 là để tính cả key lẫn value. Tổng bộ nhớ cache bằng con số này nhân với độ dài ngữ cảnh và số chuỗi trong batch.

**Một mô hình cỡ 7B** với $$L = 32$$, 32 KV head kích thước 128, ở bf16 ($$b = 2$$):

$$
2 \cdot 32 \cdot 32 \cdot 128 \cdot 2 = 524{,}288 \text{ bytes} = 0.5 \text{ MiB per token}.
$$

Một ngữ cảnh 4096 token cần $$4096 \times 0.5$$ MiB $$= 2$$ GiB, và một batch 16 chuỗi như vậy cần 32 GiB: hơn gấp đôi 14 GB trọng số.

**Llama 2 70B** dùng [[Attention#Sharing keys and values with MQA and GQA|grouped-query attention]] với 8 KV head trên 80 lớp:

$$
2 \cdot 80 \cdot 8 \cdot 128 \cdot 2 = 327{,}680 \text{ bytes} = 320 \text{ KiB per token},
$$

tức 1.25 GiB cho 4096 token. Tính trên mỗi token, con số này còn nhỏ hơn mô hình 7B dùng multi-head attention đầy đủ, dù mô hình lớn hơn gấp mười lần.

<figure class="nb-fig">
<div class="nb-widget" data-widget="kv-cache" data-config='{"layers":32,"kv_heads":32,"head_dim":128,"context":4096,"batch":1,"bytes":2,"gpu_gb":80}'></div>
<figcaption>Thử xem: một mô hình cỡ 7B (32 lớp, 32 KV head kích thước 128, bf16) cần 2 GiB cache cho mỗi request 4096 token. Tăng batch cho đến khi cache lấp đầy phần GPU còn lại sau 14 GB trọng số, ở khoảng 30 request. Rồi đặt số KV head thành 8: cùng batch đó chỉ cần một phần tư bộ nhớ, nên có thể tăng batch tiếp, đến khoảng 120 request.</figcaption>
</figure>

## Prefill và decode {#prefill-and-decode}
Phục vụ một request gồm hai pha có đặc điểm hiệu năng trái ngược nhau.

**Prefill** xử lý toàn bộ prompt gồm $$P$$ token trong một forward pass, song song, và ghi key và value của tất cả chúng vào cache. Mỗi ma trận trọng số được nhân với một khối activation kích thước $$P \times d$$, nên mỗi byte trọng số đọc từ HBM được dùng khoảng $$P$$ lần. Cường độ tính toán (arithmetic intensity) khoảng $$P$$ FLOPs mỗi byte ([[Arithmetic Intensity and the Roofline Model#Only as intense as the smallest dimension|Mô hình roofline]]), vượt ridge point khoảng 156 của A100 với mọi prompt dài vài trăm token trở lên. Vậy prefill **bị giới hạn bởi tính toán (compute-bound)**, và [[FlashAttention]] lo phần attention của nó.

**Decode** sinh một token cho mỗi chuỗi ở mỗi bước. Mỗi bước phải đọc mọi trọng số và, với mỗi chuỗi, toàn bộ cache của chuỗi đó, chỉ để làm vài FLOPs trên mỗi byte. Decode **bị giới hạn bởi bộ nhớ (memory-bound)**, và tốc độ của nó bằng số byte chia cho băng thông HBM ([[Memory Hierarchy and Bandwidth#How fast can a 7B model talk?|Mô hình 7B "nói" nhanh đến đâu?]]).

### Batching giúp phần trọng số, không giúp phần cache {#batching-helps-the-weights-not-the-cache}
Phục vụ $$B$$ chuỗi cùng lúc biến mỗi bước decode thành một phép nhân ma trận $$B \times d$$ với $$d \times d$$: trọng số chỉ đọc một lần mà dùng $$B$$ lần, nên chi phí trọng số cho mỗi token giảm theo $$1/B$$. Đó là lý do server dùng batching ([[Inference Serving]]).

Phần attention không được lợi như vậy. Mỗi chuỗi tính attention trên cache *của riêng nó*, nên batch càng lớn thì số byte cache phải đọc càng tăng theo đúng tỉ lệ. Với mô hình 7B ở trên, có 14 GB trọng số và 2.15 GB (2 GiB) cache cho mỗi chuỗi 4096 token, mỗi token sinh ra phải trả:

| batch $$B$$ | trọng số đọc cho mỗi token | cache đọc cho mỗi token |
|---|---|---|
| 1 | 14 GB | 2.15 GB |
| 10 | 1.4 GB | 2.15 GB |
| 30 | 0.47 GB | 2.15 GB |

Từ batch 7 trở đi, phần lớn số byte là cache.

Việc đọc các byte này cũng chính là thứ giới hạn tốc độ. Để thấy vì sao, hãy đếm FLOPs và byte của attention cho một chuỗi có $$t$$ token trong cache, với $$h$$ query head và $$n_{\text{kv}}$$ KV head mỗi lớp:

$$
\text{FLOPs} = 2 \cdot 2 \cdot h \, d_{\text{head}} \, t \ \ (\text{scores and weighted sum}), \qquad \text{bytes} = 2 \cdot n_{\text{kv}} \, d_{\text{head}} \, t \cdot 2 \ \ (\text{read } K \text{ and } V \text{ in bf16}),
$$

$$
\text{intensity} = \frac{4 h \, d_{\text{head}} \, t}{4 n_{\text{kv}} \, d_{\text{head}} \, t} = \frac{h}{n_{\text{kv}}} \text{ FLOPs per byte}.
$$

Với multi-head attention ($$h = n_{\text{kv}}$$), con số này là 1 FLOP mỗi byte, bất kể batch hay độ dài ngữ cảnh. Grouped-query attention nâng nó lên bằng kích thước nhóm ($$h / n_{\text{kv}} = 8$$ với Llama 2 70B), vẫn còn rất xa ridge point. Attention khi decode bị giới hạn bởi bộ nhớ ngay từ bản chất, và với ngữ cảnh dài, batch lớn, **chính cache chứ không phải trọng số chiếm phần lớn số byte của mỗi bước**.

## Một A100 phục vụ được bao nhiêu người dùng {#how-many-users-fit-on-one-a100}
Phục vụ một mô hình 7B ở bf16 trên A100 80GB, với các request 4096 token. Trọng số chiếm 14 GB, còn lại khoảng 66 GB cho cache (bỏ qua activation và phần overhead của framework, vốn chiếm vài GB trong thực tế).

**Multi-head attention đầy đủ** (32 KV head): 2 GiB $$\approx 2.15$$ GB mỗi request, nên

$$
\left\lfloor \frac{66}{2.15} \right\rfloor = 30 \text{ requests}.
$$

Khi đó một bước decode đọc $$14 + 30 \cdot 2.15 \approx 78$$ GB, mất khoảng 39 ms ở 2.0 TB/s, để ra 30 token: khoảng 770 token/s. Năm phần sáu số byte là cache.

**Grouped-query attention với 8 KV head** (như Mistral 7B và Llama 3 8B, cả hai đều có 32 lớp, 32 query head và 8 KV head kích thước 128): 0.5 GiB $$\approx 0.54$$ GB mỗi request, nên vừa được 122 request. Mỗi bước đọc khoảng $$14 + 122 \cdot 0.54 \approx 80$$ GB, vẫn mất khoảng 40 ms, nhưng giờ ra được 122 token: khoảng 3100 token/s, gấp 4 lần thông lượng với cùng bộ nhớ và băng thông.

Điều này đúng một cách tổng quát. Thông lượng token khi decode xấp xỉ bằng (băng thông HBM) / (số byte cho mỗi token), và ở quy mô lớn, số byte cho mỗi token chủ yếu là cache. Mỗi byte bớt được khỏi cache vừa là bộ nhớ cho thêm người dùng, vừa là thời gian tiết kiệm được ở mọi bước.

## Làm cache nhỏ lại {#making-the-cache-smaller}
Thừa số nào trong công thức kích thước cũng đã có người tìm cách giảm.

- **Ít KV head hơn ($$n_{\text{kv}}$$).** Multi-query attention chỉ giữ một KV head, grouped-query attention giữ vài head ([[Attention#Sharing keys and values with MQA and GQA|MQA và GQA]]). Giảm từ 32 xuống 8 KV head làm cache nhỏ đi 4 lần mà chất lượng giảm rất ít, nên GQA giờ đã thành tiêu chuẩn. Multi-head latent attention (dùng trong DeepSeek-V2 đến V3.2) còn đi xa hơn: với mỗi token ở mỗi lớp, nó chỉ lưu hai thứ: một vector ẩn (latent) đã nén, từ đó dựng lại được key và value, và một key ngắn dùng chung cho mọi head để mang thông tin vị trí. Với DeepSeek-V3, đó là 61 lớp × (512 + 64) con số, khoảng 69 KiB mỗi token ở bf16, chưa tới một phần tư của Llama 2 70B.
- **Ít byte hơn ($$b$$).** [[Quantization|Lượng tử hóa]] cache xuống int8 hoặc fp8 làm nó nhỏ đi một nửa, int4 còn một phần tư. Key thường có những kênh chứa giá trị ngoại lai (outlier), nên ở đây, cũng như với trọng số, dùng hệ số tỉ lệ (scale) riêng cho từng kênh hay từng nhóm là rất quan trọng.
- **Ít token hơn ($$t$$).** Sliding-window attention cho mỗi token chỉ nhìn vào $$W$$ token gần nhất, nên cache ngừng lớn lên khi đạt $$W$$ mỗi lớp; một số mô hình xen kẽ lớp dùng cửa sổ với lớp dùng attention đầy đủ. Các chính sách eviction (loại token khỏi cache) bỏ đi những token được xem là không quan trọng, chấp nhận chút rủi ro về chất lượng.
- **Ít lớp có cache riêng hơn.** Một số kiến trúc cho các lớp liền kề dùng chung key và value của một lớp. [[State-Space Models#Hybrids|Mô hình lai (hybrid)]] còn đi xa hơn: chúng thay phần lớn các lớp attention bằng lớp hồi quy, có trạng thái giữ nguyên kích thước dù ngữ cảnh dài đến đâu.

Hình 2 minh họa cách đầu tiên: bao nhiêu query dùng chung một head key và value.

<figure class="nb-fig">
<img src="/assets/img/notebook/kv-cache-gqa.png" alt="Ba ô gồm các thanh màu cho value (cam), key (đỏ) và query (xanh dương). Multi-head: tám head value, tám head key và tám head query, mỗi query nối với key riêng của nó. Grouped-query: bốn head value và bốn head key, mỗi head nối với một cặp trong tám head query. Multi-query: một head value và một head key, nối với cả tám head query." width="640" loading="lazy">
<figcaption>Hình 2. Multi-head, grouped-query và multi-query attention với tám query head. Chỉ key và value (đỏ và cam) được lưu vào cache, nên cache nhỏ đi theo số KV head: nhỏ đi 2 lần với bốn nhóm như hình vẽ, và 8 lần với multi-query attention, trong khi mọi query head vẫn được giữ nguyên.
<span class="nb-credit">Nguồn: Ainslie et al. (2023), <a href="https://arxiv.org/abs/2305.13245">GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints</a>, Fig. 2. CC BY 4.0.</span></figcaption>
</figure>

### Bộ nhớ phân trang {#paged-memory}
Một cache lớn dần từng token một rất khó cấp phát. Một server đơn giản sẽ đặt trước cho mỗi request một vùng nhớ liền mạch, đủ cho độ dài tối đa. Phần lớn request kết thúc sớm hơn nhiều, nên phần lớn bộ nhớ đã đặt không bao giờ được dùng, và các khoảng trống giữa những vùng nhớ có kích thước khác nhau làm phần còn lại bị phân mảnh. Hình 3 cho thấy ba kiểu lãng phí.

<figure class="nb-fig">
<img src="/assets/img/notebook/kv-cache-fragmentation.svg" alt="Một dãy ô nhớ chứa KV cache của hai request. Request A: bảy ô cho các token của prompt, một ô cho token đã sinh, một ô cho bước hiện tại, hai ô đặt trước cho các token tương lai, rồi 2038 ô sẽ không bao giờ được dùng. Tiếp theo là hai ô trống giữa hai vùng nhớ, ghi là phân mảnh ngoài. Request B: ba ô prompt, một ô hiện tại, một ô đặt trước, rồi 507 ô không bao giờ được dùng." width="680" loading="lazy">
<figcaption>Hình 3. Bộ nhớ KV cache khi cấp phát trước các vùng liền mạch, cho hai request (mỗi ô một từ). Mỗi vùng nhớ có kích thước bằng độ dài tối đa, nên ngoài các ô đang dùng, nó còn chứa các ô <em>đặt trước</em> sẽ được lấp sau, và một đoạn đuôi dài mà request đã kết thúc trước khi chạm tới (<em>phân mảnh trong</em>: 2038 ô với request A, 507 ô với B). Khoảng trống giữa hai vùng nhớ quá nhỏ để chứa thêm request khác (<em>phân mảnh ngoài</em>). Phân trang loại bỏ cả đoạn đuôi lẫn các khoảng trống.
<span class="nb-credit">Nguồn: Kwon et al. (2023), <a href="https://arxiv.org/abs/2309.06180">Efficient Memory Management for Large Language Model Serving with PagedAttention</a>, Fig. 3. CC BY 4.0.</span></figcaption>
</figure>

**PagedAttention** của vLLM mượn ý tưởng bộ nhớ ảo của hệ điều hành. Cache được lưu thành các khối nhỏ có kích thước cố định (16 token trong bài báo; từ phiên bản 0.34, vLLM mặc định dùng 64 token), và các khối có thể nằm ở bất kỳ đâu trong bộ nhớ. Mỗi chuỗi có một bảng khối ghi lại từng khối nằm ở đâu, và kernel attention đi theo bảng đó. Một chuỗi chỉ lấy khối mới khi khối cuối của nó đã đầy, nên phần lãng phí luôn dưới một khối cho mỗi chuỗi. Với khối 16 token, một request 100 token lấy 7 khối và bỏ phí 12 ô.

Các khối còn có thể **dùng chung**. Những request có cùng system prompt, hay nhiều mẫu sinh từ cùng một prompt, trỏ đến cùng các khối vật lý cho phần prefix chung, và chỉ sao chép một khối khi chúng bắt đầu khác nhau. **Prefix caching** giữ lại những khối như vậy giữa các request, để prompt lặp lại khỏi phải prefill lần nữa.

Khi ngay cả bộ nhớ GPU phân trang cũng cạn, server hoặc tạm dừng (preempt) một request (bỏ cache của nó rồi tính lại sau, hoặc chuyển các khối của nó sang bộ nhớ CPU (host)), hoặc từ chối nhận thêm việc. Việc lập lịch đó là chủ đề của bài [[Inference Serving]].

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình có 40 lớp và 8 KV head kích thước 128, cache lưu ở bf16. Cache cho mỗi token lớn bao nhiêu, và cho một context 32,768 token là bao nhiêu?</summary>

$$2 \cdot 40 \cdot 8 \cdot 128 \cdot 2 = 163{,}840$$ byte, tức 160 KiB mỗi token. Một context 32,768 token khi đó cần $$32{,}768 \times 160$$ KiB $$= 5$$ GiB, chỉ cho một chuỗi.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao key và value của các token trước lại có thể lưu vào cache, thay vì phải tính lại mỗi khi thêm một token mới?</summary>

Với causal mask, hidden state của token $$i$$ ở mọi lớp chỉ phụ thuộc vào các token $$1, \dots, i$$, nên thêm token $$t+1$$ không làm thay đổi gì ở các vị trí $$1, \dots, t$$. Key và value của chúng là cùng những con số ở mọi bước sau; phần việc mới duy nhất là đường đi của chính token mới qua mạng ([Quá trình sinh văn bản tính lại những gì](#what-generation-recomputes)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Gom batch 64 chuỗi giúp mỗi byte trọng số phục vụ 64 token. Vậy nó có làm việc đọc KV cache rẻ hơn trên mỗi token theo cùng cách đó không?</summary>

Không. Mỗi chuỗi attend tới cache của riêng nó, nên batch 64 phải đọc 64 cache. Cường độ của attention là $$h / n_{\text{kv}}$$ FLOP mỗi byte (bằng 1 với multi-head attention đầy đủ), bất kể batch hay độ dài context, nên ở context dài và batch lớn, cache chiếm phần lớn số byte của mỗi bước ([Batching giúp phần trọng số, không giúp phần cache](#batching-helps-the-weights-not-the-cache)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Llama 2 70B (320 KiB cache mỗi token) được phục vụ ở bf16 trên hai GPU 80 GB. Bỏ qua các chi phí khác, cùng lúc chứa được bao nhiêu request 4096 token?</summary>

Trọng số chiếm 140 GB trong 160 GB, còn lại khoảng 20 GB. Mỗi request cần $$4096 \times 320$$ KiB $$= 1.25$$ GiB $$\approx 1.34$$ GB, nên chứa được $$\lfloor 20 / 1.34 \rfloor = 14$$ request. Nếu không dùng grouped-query attention (64 KV head thay vì 8), mỗi request sẽ cần gấp 8 lần, và chỉ vừa đúng một request.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một server dành sẵn một vùng cache liền mạch 8192 token cho mỗi request, nhưng trung bình mỗi request chỉ dùng 1000 token. Bao nhiêu phần bộ nhớ đã dành bị lãng phí, và PagedAttention tránh điều đó thế nào?</summary>

Khoảng $$7192 / 8192 \approx 88\%$$ mỗi vùng không bao giờ được dùng, và khoảng trống giữa các vùng còn làm phân mảnh phần còn lại. PagedAttention lưu cache thành các khối nhỏ cố định (16 đến 64 token), ánh xạ qua bảng khối của từng chuỗi, và chỉ lấy khối mới khi khối cuối đã đầy, nên phần lãng phí dưới một khối cho mỗi chuỗi ([Bộ nhớ phân trang](#paged-memory)).

</details>

## Tìm hiểu thêm {#learn-more}
- [kipply, Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/): kích thước KV cache, prefill so với decode, và khi nào decode bị giới hạn bởi bộ nhớ hay bởi tính toán.
- [Efficiently Scaling Transformer Inference (Pope et al.)](https://arxiv.org/abs/2211.05102): cách chia mô hình và multi-query attention khi phục vụ ở quy mô lớn, cùng các đánh đổi giữa độ trễ và thông lượng.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): các chương về suy luận và serving với Transformer.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): các bài giảng về suy luận: prefill, decode và KV cache.
