---
title: Transformer
updated: 2027-01-02
order: 6
tags: [deep-learning, nlp]
---
> **Vì sao quan trọng?** Transformer là mạng đứng sau các mô hình ngôn ngữ ngày nay, như các mô hình GPT và Llama, và sau nhiều mô hình xử lý ảnh. Nó gồm nhiều khối có cùng cấu trúc xếp chồng lên nhau. Mỗi khối kết hợp [[Attention]] với một [[MLP]]. Khi huấn luyện, nó tính mọi token của một chuỗi cùng lúc thay vì lần lượt từng token như [[RNN]] buộc phải làm. GPU làm loại việc này rất nhanh, nhờ vậy mới huấn luyện được các Transformer có hàng tỉ tham số.

**Cần biết trước:** [[Embeddings]] · [[Attention]] · [[Positional Encoding]] · [[MLP]] · [[Layer Normalization]] · [[Residual Connections]] · [[Backpropagation]]<br>**Đọc tiếp:** [[Language Models]] · [[Vision Transformer]] · [[Diffusion Models]] · [[Mixture of Experts]] · [[State-Space Models]] · [[FLOPs and Memory of a Transformer]]
{: .nb-path}

## Trao đổi, rồi tính toán {#communicate-then-compute}
Mỗi token bắt đầu là một vector ([[Embedding]] của nó cộng với mã hóa vị trí) rồi lần lượt đi lên qua các khối. Mỗi khối làm hai việc:

1. **Trao đổi.** Multi-head self-attention cho phép mỗi token thu thập thông tin từ các token khác ("*nó* ở đây chỉ danh từ nào?").
2. **Tính toán.** Sau đó một MLP xử lý *riêng* từng token, biến thông tin vừa thu thập thành các đặc trưng mới.

Cả hai bước đều được bọc trong một **[[Residual Connections|kết nối tắt]]** (residual connection): một khối không ghi đè lên vector của token mà *cộng thêm* một phần cập nhật vào nó. Vậy mỗi token có một vector chạy xuyên suốt cả chồng khối, khối nào cũng đọc nó và cộng thêm một phần vào nó. Vector chạy xuyên suốt này gọi là **luồng residual** (residual stream). Nhờ các phép cộng, gradient có một đường đi thẳng từ loss về lớp đầu tiên. Nếu không có nó, các mạng gồm 12, 48 hay hơn 100 khối khó mà huấn luyện được.

## Viết ra một khối {#one-block-written-out}
Lấy $$n$$ token, mỗi token có một vector gồm $$d$$ con số, và viết các vector thành các hàng của ma trận $$X$$ kích thước $$n \times d$$. Một khối của Transformer gốc biến $$X$$ thành một ma trận mới $$Y$$ có cùng kích thước, qua hai bước:

$$
A = \mathrm{LN}\big(X + \mathrm{MHA}(X)\big), \qquad Y = \mathrm{LN}\big(A + \mathrm{MLP}(A)\big) .
$$

Nói bằng lời: áp dụng attention lên $$X$$, cộng kết quả vào $$X$$ rồi chuẩn hóa. Sau đó áp dụng MLP lên kết quả đó, lại cộng và lại chuẩn hóa. Các chữ viết tắt là:

- $$\mathrm{MHA}$$: multi-head self-attention. Nó chạy $$h$$ phép attention (head) cạnh nhau, mỗi head dùng các vector gồm $$d/h$$ con số, rồi trộn đầu ra của chúng bằng ma trận $$W_O$$ (xem [[Attention]]).
- $$\mathrm{MLP}(z) = W_2 \, \phi(W_1 z + b_1) + b_2$$, áp dụng riêng cho từng vector token $$z$$. Lớp ẩn của nó có $$d_{ff} = 4d$$ đơn vị, còn $$\phi$$ là hàm kích hoạt: ReLU, hoặc GELU, một phiên bản trơn của ReLU (xem [[Activation Functions]]).
- $$\mathrm{LN}$$: [[Layer Normalization]], đưa mỗi vector token về trung bình 0 và phương sai 1 trên $$d$$ đặc trưng của nó, rồi áp dụng một hệ số thang đo $$\gamma$$ và một độ dời $$\beta$$ được học.

<figure class="nb-fig">
<svg viewBox="0 0 460 492" width="460" role="img" aria-label="Khối Transformer: self-attention, cộng và chuẩn hóa, MLP feed-forward, cộng và chuẩn hóa, với các kết nối tắt, lặp lại N lần">
<rect class="cm dash" x="60" y="96" width="340" height="308" rx="10"/>
<text class="tb" x="408" y="254">× N</text>
<rect class="fm" x="125.0" y="40" width="210" height="34" rx="6"/><rect class="ax" x="125.0" y="40" width="210" height="34" rx="6"/><text class="t tc" x="230" y="62.0">Linear + Softmax</text>
<rect class="fm" x="125.0" y="112" width="210" height="34" rx="6"/><rect class="ax" x="125.0" y="112" width="210" height="34" rx="6"/><text class="t tc" x="230" y="134.0">Add &amp; LayerNorm</text>
<rect class="fm" x="125.0" y="176" width="210" height="34" rx="6"/><rect class="c2" x="125.0" y="176" width="210" height="34" rx="6"/><text class="t tc" x="230" y="198.0">MLP feed-forward</text>
<rect class="fm" x="125.0" y="246" width="210" height="34" rx="6"/><rect class="ax" x="125.0" y="246" width="210" height="34" rx="6"/><text class="t tc" x="230" y="268.0">Add &amp; LayerNorm</text>
<rect class="fm" x="125.0" y="310" width="210" height="34" rx="6"/><rect class="c1" x="125.0" y="310" width="210" height="34" rx="6"/><text class="t tc" x="230" y="332.0">Multi-head self-attention</text>
<rect class="fm" x="125.0" y="416" width="210" height="34" rx="6"/><rect class="ax" x="125.0" y="416" width="210" height="34" rx="6"/><text class="t tc" x="230" y="438.0">Token embedding + vị trí</text>
<text class="ts tc" x="230" y="482">token đầu vào: “the cat sat”</text>
<text class="ts tc" x="230" y="24">xác suất token tiếp theo</text>
<line class="ax" x1="230" y1="470" x2="230" y2="457"/><polygon class="ax fm" points="230,450 226,458 234,458"/>
<line class="ax" x1="230" y1="112" x2="230" y2="81"/><polygon class="ax fm" points="230,74 226,82 234,82"/>
<line class="ax" x1="230" y1="176" x2="230" y2="153"/><polygon class="ax fm" points="230,146 226,154 234,154"/>
<line class="ax" x1="230" y1="246" x2="230" y2="217"/><polygon class="ax fm" points="230,210 226,218 234,218"/>
<line class="ax" x1="230" y1="310" x2="230" y2="287"/><polygon class="ax fm" points="230,280 226,288 234,288"/>
<line class="ax" x1="230" y1="40" x2="230" y2="37"/><polygon class="ax fm" points="230,30 226,38 234,38"/>
<line class="ax" x1="230" y1="416" x2="230" y2="374"/>
<line class="ax" x1="170" y1="374" x2="290" y2="374"/>
<line class="ax" x1="170" y1="374" x2="170" y2="351"/><polygon class="ax fm" points="170,344 166,352 174,352"/>
<text class="ts" x="175" y="366">Q</text>
<line class="ax" x1="230" y1="374" x2="230" y2="351"/><polygon class="ax fm" points="230,344 226,352 234,352"/>
<text class="ts" x="235" y="366">K</text>
<line class="ax" x1="290" y1="374" x2="290" y2="351"/><polygon class="ax fm" points="290,344 286,352 294,352"/>
<text class="ts" x="295" y="366">V</text>
<path class="c3" d="M230,394 L96,394 L96,263.0 L124.0,263.0"/>
<polygon class="f3" points="125.0,263.0 117.0,259.0 117.0,267.0"/>
<path class="c3" d="M230,234 L96,234 L96,129.0 L124.0,129.0"/>
<polygon class="f3" points="125.0,129.0 117.0,125.0 117.0,133.0"/>
<text class="ts" x="66" y="350.0" transform="rotate(-90 78 350.0)">residual</text>
<text class="ts" x="66" y="209.0" transform="rotate(-90 78 209.0)">residual</text>
</svg>
<figcaption>Hình 1. Khối Transformer (khung nét đứt), lặp lại N lần. Đọc từ dưới lên. Cùng các vector token cho ra query (Q), key (K) và value (V) của self-attention. Attention và MLP được gọi là hai lớp con (sublayer) của khối. Các đường residual màu xanh lá mang đầu vào của mỗi lớp con đi vòng qua nó rồi cộng vào đầu ra của nó, trước LayerNorm. Trong một mô hình ngôn ngữ, một lớp tuyến tính và một softmax ở trên cùng biến các vector cuối thành xác suất cho token tiếp theo.</figcaption>
</figure>

LayerNorm xử lý từng vector token riêng, nên không bao giờ trộn các token với nhau. Bài [[Initialization and Normalization]] tính tay cho một vector.

## Luồng residual {#the-residual-stream}
Giờ hãy theo dõi một token duy nhất đi qua chồng khối, từng lớp con một. Tạm thời bỏ qua các LayerNorm; mục sau sẽ đưa chúng trở lại. Gọi $$x_\ell$$ là vector của một token sau $$\ell$$ lớp con (attention và MLP mỗi cái tính là một), và $$f_\ell$$ là lớp con thứ $$\ell$$. Mỗi lớp con *cộng thêm* vào vector:

$$
x_\ell = x_{\ell-1} + f_\ell(x_{\ell-1}) .
$$

(Với attention, $$f_\ell$$ còn đọc vector của các token khác. Ở đây ta không viết chúng ra.) Bắt đầu từ embedding $$x_0$$ và áp dụng quy tắc này cho cả $$L$$ lớp con, ta được

$$
x_L = x_0 + f_1(x_0) + f_2(x_1) + \cdots + f_L(x_{L-1}) .
$$

Vector cuối cùng bằng embedding cộng với tổng đóng góp của mọi lớp con. Từ đó suy ra bốn điều:

- **Các lớp sau đọc được trực tiếp các lớp trước.** Phần mà một lớp con đã cộng vào vẫn nằm trong tổng, nên mọi lớp con về sau đều dùng được nó, và các lớp ở giữa không phải chuyển tiếp nó. Các head attention chuyển thông tin *giữa* các luồng của những token khác nhau; các MLP biến đổi thông tin *bên trong* một luồng.
- **Một đường đi thẳng cho gradient.** Vector cuối cùng $$x_L$$ chứa chính $$x_\ell$$ như một số hạng. Vì vậy đạo hàm $$\partial x_L / \partial x_\ell$$ bằng ma trận đơn vị cộng với các số hạng khác đi qua những lớp con phía sau. Qua ma trận đơn vị, gradient của loss đến được lớp $$\ell$$ nguyên vẹn, dù có bao nhiêu lớp nằm ở giữa (trường hợp residual trong [[Backpropagation]]).
- **Mỗi lớp chỉ thay đổi một phần.** Một lớp con cộng vào một số hạng của tổng. Nếu bỏ đi một lớp ở giữa của một mô hình đã huấn luyện, các số hạng khác vẫn còn đó, và mô hình thường vẫn hoạt động, với dự đoán kém đi phần nào.
- **Một độ rộng cố định.** Mọi lớp con đọc và ghi cùng $$d$$ con số. Mọi điều một lớp nói với lớp khác phải nằm gọn trong đó, nên $$d$$ giới hạn lượng thông tin mà các lớp trao đổi được.

## Pre-norm, post-norm và RMSNorm {#pre-norm-post-norm-and-rmsnorm}
Mục trước đã bỏ qua các LayerNorm (LN). Khi trên đường residual chỉ có phép cộng, gradient chảy ngược theo đường đó mà không đổi. Điều này còn đúng khi có LayerNorm hay không tùy vào vị trí đặt LayerNorm.

**Post-norm** (thiết kế gốc, Hình 1) đặt LN *trên* đường residual: $$x \leftarrow \mathrm{LN}(x + f(x))$$. Ở đây $$x$$ là vector của một token, $$f$$ là một lớp con, và mũi tên nghĩa là "thay $$x$$ bằng". Sau mỗi lớp con, cả luồng residual, chứ không chỉ phần cập nhật $$f(x)$$, phải đi qua một LayerNorm. Mỗi khối có hai lớp con, nên $$N$$ khối có $$2N$$ LayerNorm. Trên đường về lớp đầu tiên, gradient bị nhân với [[Jacobian]] (ma trận các đạo hàm) của từng LayerNorm đó. Nó không còn đến nơi nguyên vẹn nữa.

Trong thực tế, các mô hình post-norm khó huấn luyện hơn. Lúc bắt đầu huấn luyện, gradient gần đầu ra rất lớn, và loss của một mô hình sâu thường tăng vọt thay vì giảm. Cách khắc phục phổ biến là **warm-up**: learning rate bắt đầu gần 0 rồi được tăng từ từ trong những bước đầu.

**Pre-norm** (GPT-2 và phần lớn các mô hình ngôn ngữ lớn, LLM, sau đó) chỉ chuẩn hóa *bản sao* mà một lớp con đọc vào, rồi cộng kết quả vào một luồng không được chuẩn hóa:

$$
X \leftarrow X + \mathrm{MHA}(\mathrm{LN}(X)), \qquad X \leftarrow X + \mathrm{MLP}(\mathrm{LN}(X)) .
$$

Giờ luồng residual đúng bằng tổng ở mục trước, và gradient có thể chảy từ trên xuống dưới mà không gặp LayerNorm nào. Vì vậy các mô hình pre-norm sâu dễ huấn luyện hơn các mô hình post-norm, và loss của chúng ít khi tăng vọt hơn. Có hai hệ quả phụ:

- Luồng residual là tổng của các cập nhật, nên độ dài của nó tăng qua từng khối. Khi đó một cập nhật có cùng độ lớn thay đổi nó ngày càng ít.
- Khi lên đến lớp trên cùng, bản thân luồng residual chưa được chuẩn hóa lần nào, nên cần đặt một **LayerNorm cuối** trước lớp đầu ra.

**Chuẩn hóa đầu ra.** Phép chuẩn hóa cũng có thể áp dụng cho *đầu ra* của lớp con, trước phép cộng: $$x \leftarrow x + \mathrm{Norm}(f(x))$$, trong đó Norm là LayerNorm hoặc một biến thể của nó. Mô hình ngôn ngữ [OLMo 2](https://arxiv.org/abs/2501.00656) làm vậy thay cho chuẩn hóa đầu vào. [Gemma 2](https://arxiv.org/abs/2408.00118), một mô hình khác, làm cả hai, $$x \leftarrow x + \mathrm{Norm}(f(\mathrm{Norm}(x)))$$. Luồng residual vẫn là một tổng thuần túy. Ngoài ra, phép chuẩn hóa cố định độ lớn của mỗi cập nhật, nên không lớp con nào có thể đột ngột cộng vào một vector khổng lồ, và việc huấn luyện các mô hình lớn ổn định hơn. Cách này đôi khi cũng được gọi là "post-norm". Điều quan trọng là phép chuẩn hóa áp dụng cho cả luồng residual, như trong Hình 1, hay chỉ cho phần cập nhật.

**RMSNorm** là LayerNorm không trừ trung bình và không có độ dời $$\beta$$. Nó chỉ chia vector cho căn bậc hai của trung bình bình phương các thành phần (root mean square), rồi nhân mỗi thành phần với hệ số thang đo $$\gamma$$ học được:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}} .
$$

Con số rất nhỏ $$\epsilon$$ để tránh chia cho 0. Với $$x = (3, 4)$$, trung bình bình phương là $$(9 + 16)/2 = 12.5$$, căn của nó là 3.54, và với $$\gamma = 1$$, kết quả là $$(0.85, 1.13)$$. Trung bình của nó không bằng 0, khác với sau LayerNorm. RMSNorm cần ít phép tính hơn một chút và cho độ chính xác gần như tương đương; Llama và phần lớn các LLM gần đây dùng nó.

## MLP {#the-mlp}
Lớp con attention trộn các token với nhau; MLP mới là nơi đặc trưng của từng token thực sự được biến đổi, và nó chứa phần lớn tham số. Lấy $$W_2\,\phi(W_1 z)$$ với $$\phi$$ = ReLU và bỏ qua các bias. Mỗi hàng trong $$d_{ff}$$ hàng của $$W_1$$ tạo một tích vô hướng với vector token $$z$$, đo xem token khớp với mẫu lưu trong hàng đó đến đâu. Nếu hàng $$j$$ cho một số âm, ReLU biến nó thành 0 và không có gì xảy ra. Nếu nó cho 2, thì 2 lần cột $$j$$ của $$W_2$$ được cộng vào luồng residual. Vậy mỗi đơn vị ẩn kiểm tra một mẫu và cộng thêm một vector khi tìm thấy mẫu đó. Độ rộng ẩn $$d_{ff} = 4d$$ (2,048 khi $$d = 512$$) là lựa chọn của bài báo gốc, và nhiều mô hình đã giữ nó.

Phần lớn các LLM hiện nay (Llama, PaLM và nhiều mô hình khác) dùng một MLP **có cổng**, SwiGLU:

$$
\mathrm{MLP}(z) = W_2 \big( \mathrm{SiLU}(W_1 z) \odot W_3 z \big), \qquad \mathrm{SiLU}(u) = u \, \sigma(u) .
$$

Ở đây $$\sigma$$ là hàm [[Sigmoid]] và $$\odot$$ nhân theo từng thành phần. Mỗi thành phần của $$W_3 z$$ được nhân với thành phần tương ứng của $$\mathrm{SiLU}(W_1 z)$$, đóng vai trò một cái cổng. Nếu $$W_1 z$$ có thành phần 2, cổng là $$2\,\sigma(2) \approx 1.76$$ và giá trị được đi qua. Nếu thành phần đó là −4, cổng là $$-4\,\sigma(-4) \approx -0.07$$ và gần như không có gì đi qua. Với cùng số tham số, một MLP như vậy cho loss thấp hơn MLP dùng ReLU hoặc GELU thông thường.

SwiGLU có *ba* ma trận thay vì hai. Để giữ nguyên số tham số của MLP $$4d$$, là $$2 \cdot d \cdot 4d = 8d^2$$, độ rộng ẩn phải thu nhỏ lại:

$$
3 \, d \, d_{ff} = 8 d^2 \quad \Rightarrow \quad d_{ff} = \tfrac{8}{3} d .
$$

Llama 2 7B, một mô hình ngôn ngữ mở có khoảng 7 tỉ tham số, có $$d = 4096$$, nên $$\tfrac83 d \approx 10{,}923$$. Con số này được làm tròn lên bội số tiếp theo của 256, $$d_{ff} = 43 \times 256 = 11{,}008$$, vì các ma trận có kích thước như vậy chạy nhanh hơn trên GPU.

Như vậy, khối dùng trong Llama và nhiều mô hình gần đây khác với khối gốc ở năm điểm. Nó áp dụng RMSNorm trước mỗi lớp con. Nó đưa vị trí vào query và key bằng cách xoay chúng ([[Positional Encoding|RoPE]]). Trong nhiều mô hình, vài head query dùng chung một head key/value ([[Attention|grouped-query attention]]). MLP của nó là SwiGLU, và nó không có vector bias. Các mô hình mở lớn nhất gần đây phần lớn vẫn giữ khối này và thay hai phần. MLP trở thành một [[Mixture of Experts]]: nhiều MLP, mà mỗi token chỉ dùng vài cái. Và phần lớn các lớp thay full attention bằng một biến thể rẻ hơn (xem [[Attention#The quadratic cost|Chi phí bậc hai]]).

## Từ các khối đến một mô hình {#from-blocks-to-a-model}
Một mô hình ngôn ngữ hoàn chỉnh được xây như sau. Các token được biến thành embedding, và với khối gốc, [[Positional Encoding]] được cộng vào chúng. Chúng đi qua $$N$$ khối, rồi qua một LayerNorm cuối nếu các khối là pre-norm. Sau đó một lớp tuyến tính tính một điểm số cho mỗi token trong bộ từ vựng, và [[Softmax]] biến các điểm số thành xác suất. Ba họ mô hình dùng cùng một khối:

- **Chỉ có decoder** (decoder-only; GPT, Llama): causal mask (mặt nạ nhân quả) che mọi token đứng sau đối với mỗi token, và mô hình được huấn luyện để dự đoán token tiếp theo. Đây là [[Language Model]] tiêu chuẩn. Nếu không có mask, khi huấn luyện mô hình có thể "dự đoán" token tiếp theo bằng cách nhìn thẳng vào nó. Loss huấn luyện sẽ rất thấp, nhưng khi mô hình phải viết văn bản mới thì không có token tiếp theo nào để nhìn, và kết quả sẽ vô nghĩa.
- **Chỉ có encoder** (encoder-only; BERT, ViT): không có mask, nên mọi token thấy mọi token khác. Mô hình loại này không viết văn bản. Nó biến đầu vào thành các vector dùng cho những việc khác, chẳng hạn phân loại văn bản. [[Vision Transformer]] (ViT) cắt bức ảnh thành các ô vuông nhỏ (patch) và coi chúng là token; nó là một lựa chọn thay thế cho [[CNN]]. Nhiều [[Diffusion Models]] mới, loại mô hình sinh ảnh, cũng chạy một Transformer trên các patch.
- **Encoder–decoder** (mô hình gốc năm 2017, T5): một chồng khối, encoder, đọc đầu vào, và một chồng thứ hai, decoder, viết đầu ra. Decoder có thêm một lớp con cross-attention, với key và value lấy từ đầu ra của encoder. Thiết kế này được dùng cho dịch máy chẳng hạn.

Hình 2 là mô hình encoder–decoder gốc như được vẽ trong bài báo năm 2017.

<figure class="nb-fig">
<img src="/assets/img/notebook/transformer-original-architecture.png" alt="Sơ đồ kiến trúc Transformer trong bài báo gốc. Cột trái, encoder: đầu vào đi qua input embedding, được cộng thêm positional encoding (ký hiệu sóng sin), rồi đến một hộp xám lặp lại N lần chứa Multi-Head Attention và Feed Forward, mỗi phần theo sau bởi Add & Norm có một mũi tên residual vòng qua. Cột phải, decoder: các đầu ra dịch sang phải một vị trí đi qua output embedding cộng positional encoding, rồi đến một hộp xám lặp lại N lần chứa Masked Multi-Head Attention, một Multi-Head Attention nhận thêm đầu ra của encoder, và Feed Forward, mỗi phần có Add & Norm. Trên cùng: Linear, Softmax và Output Probabilities." width="380" loading="lazy">
<figcaption>Hình 2. Transformer gốc. Trái: encoder, N = 6 khối giống hệt nhau gồm multi-head self-attention và một MLP feed-forward, mỗi lớp con theo sau bởi Add &amp; Norm (post-norm, như trong Hình 1). Phải: decoder, các khối của nó có một lớp con self-attention có mask (masked) và một lớp con cross-attention lấy key và value từ đầu ra của encoder. Positional encoding dạng sin được cộng vào cả hai embedding, và một lớp tuyến tính cùng softmax cho ra xác suất token tiếp theo. Một mô hình decoder-only giữ lại cột bên phải, bỏ đi lớp con cross-attention.
<span class="nb-credit">Nguồn: Vaswani và cộng sự (2017), <a href="https://arxiv.org/abs/1706.03762">Attention Is All You Need</a>, Fig. 1.</span></figcaption>
</figure>

Một mô hình ngôn ngữ được huấn luyện bằng cách tối thiểu hóa cross-entropy của các dự đoán token tiếp theo. Bộ tối ưu thường dùng là [[Adam|AdamW]]; vài mô hình thuộc loại lớn nhất gần đây dùng [[Adam#Muon|Muon]] thay cho nó. Learning rate lúc đầu tăng (warm-up) rồi giảm chậm. Huấn luyện mô hình lớn còn cần [[Mixed-Precision Training]], cách tính bằng số 16-bit ở những chỗ có thể, và [[Data Parallelism]], cách chia mỗi batch ra nhiều [[How a GPU Works|GPU]].

<figure class="nb-fig">
<img src="/assets/img/notebook/transformer-decoder-model.png" alt="Sơ đồ một Transformer decoder-only trong lúc huấn luyện. Trái, các token start, It, takes, great, courage, to, let được ánh xạ thành word embedding. Giữa, một khối xám gồm masked self-attention và một MLP, mỗi phần có một phép cộng residual, lặp lại K lần. Phải, mỗi vị trí đi qua một lớp linear và softmax để ra một vector xác suất trên từ vựng (a, aardvark, abacus, ..., zero, zeta), với mục tiêu là từ tiếp theo: It, takes, great, courage, to, let, yourself." width="680" loading="lazy">
<figcaption>Hình 3. Một mô hình decoder-only trong lúc huấn luyện. Mục tiêu là đầu vào dịch đi một vị trí: vị trí t thấy các token cho đến t qua masked self-attention, và đầu ra linear + softmax của nó phải gán xác suất cao cho token t + 1 (bên phải). Mọi vị trí được huấn luyện cùng lúc, nên một chuỗi n token cho ra n lần dự đoán token tiếp theo; mỗi khối trong K khối xếp chồng (K chính là N trong bài này) là một khối giống như trong Hình 1.
<span class="nb-credit">Nguồn: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 12.12. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## Đếm tham số {#counting-parameters}
Một Transformer có bao nhiêu tham số? Hãy bỏ qua các bias và LayerNorm, vốn chỉ có vài lần $$d$$ tham số mỗi khối. Attention có bốn ma trận $$W_Q$$, $$W_K$$, $$W_V$$ và $$W_O$$. Tính trên mọi head, mỗi ma trận có $$d \times d$$ phần tử, nên tổng cộng là $$4d^2$$. MLP có hai ma trận nối $$d$$ với $$4d$$ đơn vị, tức $$2 \cdot 4d^2 = 8d^2$$. Vậy một khối có khoảng $$12 d^2$$ tham số. Bảng embedding có một hàng gồm $$d$$ con số cho mỗi token trong $$V$$ token của bộ từ vựng. Vì vậy một mô hình có $$N$$ khối có khoảng

$$
12 N d^2 + V d .
$$

Để so sánh, đây là số đếm chính xác cho một khối của mô hình base trong bài báo gốc, với $$d = 512$$ và $$d_{ff} = 2048$$:

| thành phần | công thức | số tham số |
|---|---|---|
| attention: $$W_Q, W_K, W_V, W_O$$ + bias | $$4(d^2 + d)$$ | 1,050,624 |
| MLP: $$W_1, b_1, W_2, b_2$$ | $$2 d \, d_{ff} + d_{ff} + d$$ | 2,099,712 |
| hai LayerNorm (mỗi cái có $$\gamma, \beta$$) | $$2 \cdot 2d$$ | 2,048 |
| **tổng một khối** | | **3,152,384** |

Ước lượng $$12 d^2$$ cho $$12 \cdot 512^2 = 3{,}145{,}728$$, thấp hơn 0.2%. MLP chiếm khoảng hai phần ba khối, và số tham số không phụ thuộc vào độ dài chuỗi $$n$$ (chỉ lượng tính toán mới phụ thuộc: tính toán và bộ nhớ của attention tăng theo $$n^2$$). 6 lớp encoder của mô hình base chứa $$6 \times 3{,}152{,}384 \approx 18.9$$ triệu tham số.

**GPT-2 small** ($$d = 768$$, $$d_{ff} = 3072$$, 12 khối, từ vựng 50,257, ngữ cảnh 1,024): các công thức trong bảng cho 7,087,872 mỗi khối và 85,054,464 cho 12 khối. Phần còn lại là

- token embedding: $$50{,}257 \cdot 768 = 38{,}597{,}376$$
- position embedding được học, một hàng cho mỗi vị trí trong 1,024 vị trí: $$1{,}024 \cdot 768 = 786{,}432$$
- LayerNorm cuối: $$2 \cdot 768 = 1{,}536$$

Tổng cộng là **124,439,808**, chính là mô hình "124M". Lớp đầu ra không thêm tham số nào, vì nó dùng lại ma trận token embedding lần thứ hai. Ước lượng $$12 N d^2 + V d$$ cho 123.5 triệu.

**Llama 2 7B** (một khối hiện đại: $$d = 4096$$, 32 khối, SwiGLU với $$d_{ff} = 11{,}008$$, RMSNorm, không có bias, từ vựng 32,000, ma trận đầu vào và đầu ra riêng biệt):

- attention: $$4 \cdot 4096^2 = 67{,}108{,}864$$
- MLP SwiGLU: $$3 \cdot 4096 \cdot 11{,}008 = 135{,}266{,}304$$
- hai RMSNorm: $$2 \cdot 4096 = 8{,}192$$
- một khối: 202,383,360; nhân 32 khối: 6,476,267,520
- embedding đầu vào và lớp đầu ra: $$2 \cdot 32{,}000 \cdot 4096 = 262{,}144{,}000$$; chuẩn hóa cuối 4,096

Tổng cộng **6,738,415,616**, chính là mô hình "7B". Ước lượng, với $$2 V d$$ vì có hai ma trận từ vựng, cho $$12 \cdot 32 \cdot 4096^2 + 2 V d \approx 6.70$$ tỉ, thấp hơn 0.5%.

Các số đếm như vậy cũng cho biết chi phí huấn luyện: khoảng 6 FLOP (phép cộng và phép nhân) cho mỗi tham số và mỗi token, như [[FLOPs and Memory of a Transformer]] sẽ chỉ ra. Hai ghi chú khác giải thích cách làm phần attention nhanh hơn: [[FlashAttention]] khi huấn luyện và [[KV Cache]] khi sinh văn bản.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Ước lượng số tham số của một Transformer có $$N = 24$$ khối, $$d = 1024$$, MLP rộng $$4d$$ và bộ từ vựng 50,000 token dùng chung giữa đầu vào và đầu ra.</summary>

Các khối: $$12 N d^2 = 12 \cdot 24 \cdot 1024^2 = 301{,}989{,}888$$, khoảng 302M. Embedding: $$V d = 50{,}000 \cdot 1024 = 51.2$$M. Tổng cộng khoảng 353M tham số, chưa tính bias và các lớp chuẩn hóa.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn tăng gấp đôi độ dài ngữ cảnh của một mô hình, từ 4,096 lên 8,192 token. Số tham số và chi phí attention thay đổi thế nào?</summary>

Với RoPE hoặc mã hóa vị trí hình sin, số tham số không đổi chút nào; một bảng vị trí học được thì thêm $$d$$ tham số cho mỗi vị trí mới. Phần tính toán attention và kích thước ma trận điểm tăng theo $$n^2$$, nên phần này tốn khoảng gấp bốn lần.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Giả sử bạn xóa mọi lớp con attention khỏi một mô hình decoder-only đã huấn luyện và giữ lại các MLP. Mô hình còn dựa vào được gì để dự đoán token tiếp theo?</summary>

Chỉ còn chính token hiện tại (cộng thêm vị trí của nó, nếu vị trí được cộng vào đầu vào). MLP xử lý từng token riêng lẻ, và attention là nơi duy nhất thông tin di chuyển giữa các token, nên mô hình mất toàn bộ ngữ cảnh và cùng lắm chỉ đoán được token tiếp theo từ token hiện tại.

</details>

## Tìm hiểu thêm {#learn-more}
- [Jay Alammar, The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/): cả bài viết, lựa chọn tốt nhất để đọc đầu tiên.
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/): bài báo gốc được đan xen với một bản cài đặt PyTorch hoàn chỉnh.
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): "Let's build GPT: from scratch, in code, spelled out".
- [CS224n NLP with Deep Learning](https://web.stanford.edu/class/cs224n/): các bài giảng về self-attention, Transformer và pretraining.
- [Understanding Deep Learning](https://udlbook.github.io/udlbook/): chương 12 (Transformers); [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/) để tự xây dựng và huấn luyện một mô hình.
