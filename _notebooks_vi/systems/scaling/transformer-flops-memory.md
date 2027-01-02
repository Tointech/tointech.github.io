---
title: FLOPs and Memory of a Transformer
subtitle: "Số FLOPs và bộ nhớ của một Transformer"
updated: 2027-01-02
order: 1
tags: [scaling, transformer]
aliases: [Counting FLOPs]
---
> **Vì sao quan trọng?** Trước khi huấn luyện hay phục vụ một mô hình, bạn nên ước lượng được (sai không quá hai lần) mô hình cần bao nhiêu FLOPs, chiếm bao nhiêu byte, và sẽ chạy mất bao lâu trên GPU của bạn. Chỉ vài phép nhân là trả lời được những câu như "mô hình 7B (7 tỉ tham số) có vừa một GPU không?", "lần chạy này tốn bao nhiêu GPU-ngày (một GPU chạy trong một ngày)?" và "vì sao sinh văn bản lại chậm?". Chúng cũng giải thích vì sao người ta chia một mô hình ra nhiều GPU (sharding), và vì sao có FlashAttention và KV cache, hai kỹ thuật sẽ gặp ở phần sau của chương này.

**Cần biết trước:** [[Transformer]] · [[Matrix Multiplication]] · [[Backpropagation]] · [[Momentum and Adam|Adam]] · [[Mixed-Precision Training]] · [[Roofline Model]]<br>**Đọc tiếp:** [[Data Parallelism]] · [[Model Parallelism]] · [[Activation Checkpointing]] · [[FlashAttention]] · [[KV Cache]] · [[Inference Serving]]
{: .nb-path}

## Mọi thứ đều là phép nhân ma trận {#everything-is-matrix-multiplication}
Transformer gần như chỉ gồm toàn [[Matrix Multiplication|phép nhân ma trận]]. Nhân một ma trận $$m \times k$$ với một ma trận $$k \times n$$ cần $$mkn$$ phép nhân-cộng. Một FLOP là một phép nhân hoặc một phép cộng hai số dấu phẩy động, nên đó là $$2mkn$$ FLOPs.

Bên trong mô hình, mỗi token (một từ hoặc một mẩu của từ) là một vector. Khi vector này đi qua một lớp tuyến tính, nó được nhân với ma trận trọng số $$W$$ của lớp, và mỗi trọng số trong $$W$$ được dùng trong đúng một phép nhân-cộng. Một ma trận $$3 \times 2$$ có 6 trọng số, nên một token tốn 6 phép nhân và 6 phép cộng, tức 12 FLOPs. Từ đó có quy tắc ước lượng nhanh cho forward pass, phần tính toán từ các token đầu vào đến output của mô hình: **2 FLOPs cho mỗi tham số, với mỗi token**.

Bộ nhớ cũng đếm được theo cách đó. Có những thứ chiếm một **số byte cố định cho mỗi tham số**: trọng số, và khi huấn luyện thì thêm gradient của chúng cùng trạng thái optimizer (các số phụ mà một optimizer như Adam giữ cho từng trọng số). Những thứ khác tăng theo số token được xử lý cùng lúc: activation (các kết quả trung gian của forward pass) khi huấn luyện, và KV cache (key và value của các token trước được lưu lại) khi sinh văn bản.

## Đếm tham số {#counting-parameters}
Gọi số tham số là $$N$$. Nó phụ thuộc ba kích thước của mô hình: độ rộng $$d$$ (độ dài của vector biểu diễn một token), số lớp $$L$$, và cỡ từ vựng $$V$$ (số token khác nhau mà mô hình biết). Mỗi lớp có hai phần (Hình 1):

- **Attention** có bốn ma trận $$d \times d$$. Ba ma trận tính query, key và value (Q, K, V), ma trận thứ tư (O) trộn output của các head. Tổng cộng chúng có $$4d^2$$ trọng số.
- **MLP** có một ma trận mở rộng vector từ $$d$$ lên $$4d$$ và một ma trận thu hẹp trở lại. Mỗi ma trận có $$d \cdot 4d = 4d^2$$ trọng số, nên cả hai là $$8d^2$$.

Bảng embedding thêm một vector độ dài $$d$$ cho mỗi token trong $$V$$ token, tức $$Vd$$ số:

$$
N \approx L \cdot (4d^2 + 8d^2) + Vd = 12 L d^2 + Vd .
$$

Công thức này bỏ qua bias và các lớp chuẩn hóa. Chúng chỉ có vài lần $$d$$ tham số ở mỗi lớp, so với $$12d^2$$, mà $$d$$ thì cỡ hàng nghìn. Nhiều mô hình mới dùng MLP có cổng (SwiGLU), trong đó một nhánh được nhân với nhánh kia. Nó có ba ma trận thay vì hai, nên độ rộng bên trong được giảm từ $$4d$$ xuống khoảng $$\tfrac{8}{3}d$$, và số đếm vẫn như cũ: $$3 \cdot d \cdot \tfrac{8}{3}d = 8d^2$$.

<figure class="nb-fig">
<svg viewBox="0 0 500 200" width="500" role="img" aria-label="Các ma trận trọng số của một lớp Transformer, vẽ thành các ô vuông d nhân d">
<text class="tb" x="20" y="24">attention: 4 × (d × d)</text>
<rect class="f1" fill-opacity="0.35" x="20" y="40" width="36" height="36"/>
<rect class="ax" x="20" y="40" width="36" height="36"/>
<text class="t tc" x="38.0" y="63.0">Q</text>
<rect class="f1" fill-opacity="0.35" x="66" y="40" width="36" height="36"/>
<rect class="ax" x="66" y="40" width="36" height="36"/>
<text class="t tc" x="84.0" y="63.0">K</text>
<rect class="f1" fill-opacity="0.35" x="112" y="40" width="36" height="36"/>
<rect class="ax" x="112" y="40" width="36" height="36"/>
<text class="t tc" x="130.0" y="63.0">V</text>
<rect class="f1" fill-opacity="0.35" x="158" y="40" width="36" height="36"/>
<rect class="ax" x="158" y="40" width="36" height="36"/>
<text class="t tc" x="176.0" y="63.0">O</text>
<text class="tb" x="230" y="24">MLP: (d × 4d) + (4d × d)</text>
<rect class="f2" fill-opacity="0.35" x="230" y="40" width="144" height="36"/>
<path class="ax thin" stroke-opacity="0.4" d="M266,40v36 M302,40v36 M338,40v36"/>
<rect class="ax" x="230" y="40" width="144" height="36"/>
<text class="t tc" x="302" y="63.0">W_up</text>
<rect class="f2" fill-opacity="0.35" x="394" y="40" width="36" height="144"/>
<path class="ax thin" stroke-opacity="0.4" d="M394,76h36 M394,112h36 M394,148h36"/>
<rect class="ax" x="394" y="40" width="36" height="144"/>
<text class="t" x="438" y="117">W_down</text>
<text class="ts" x="20" y="100">mỗi ô vuông = d × d = d² trọng số</text>
<text class="t" x="20" y="136">4d² + 8d² = 12d² tham số mỗi lớp</text>
<text class="ts" x="20" y="156">d = 4096, 32 lớp: 12 · 4096² · 32 ≈ 6.4 B</text>
<text class="ts" x="20" y="174">+ embedding 32,000 × 4096 ≈ 0.13 B</text>
</svg>
<figcaption>Hình 1. Một lớp Transformer tính theo đơn vị d × d: bốn phép chiếu attention (xanh dương) và một MLP có phép chiếu lên (up) và chiếu xuống (down), mỗi phép bằng bốn ô vuông (cam). Tổng cộng mười hai ô vuông, nên mỗi lớp có khoảng 12d² tham số. Hai dòng cuối dùng kích thước của một mô hình 7B điển hình: d = 4096, 32 lớp và bộ từ vựng 32,000 token.</figcaption>
</figure>

## FLOPs cho mỗi token {#flops-per-token}

### FLOPs của forward pass {#flops-of-the-forward-pass}
Quy tắc trên cũng suy ra được cho nhiều token cùng lúc, và ta cần dạng này cho backward pass. Đưa $$t$$ token qua một lớp tuyến tính biến vector độ dài $$d_{\text{in}}$$ thành vector độ dài $$d_{\text{out}}$$. Các token là các hàng của ma trận $$X$$ kích thước $$t \times d_{\text{in}}$$, còn trọng số là ma trận $$W$$ kích thước $$d_{\text{in}} \times d_{\text{out}}$$. Tích $$Y = XW$$ có $$t \cdot d_{\text{out}}$$ phần tử, mỗi phần tử là một tích vô hướng độ dài $$d_{\text{in}}$$: tổng cộng $$t\, d_{\text{in}} d_{\text{out}}$$ phép nhân-cộng, tức $$2\, t\, d_{\text{in}} d_{\text{out}}$$ FLOPs. Lớp này có $$d_{\text{in}} d_{\text{out}}$$ tham số, nên đó là 2 FLOPs cho mỗi tham số, với mỗi token. Cộng trên mọi ma trận, forward pass tốn khoảng $$2N$$ FLOPs cho mỗi token.

### Vì sao huấn luyện tốn 6N {#why-training-costs-6n}
Huấn luyện có thêm backward pass, phần tính gradient của hàm mất mát. (Trong các đạo hàm dưới đây, $$L$$ là hàm mất mát, không phải số lớp.) Tại lớp tuyến tính của ta, [[Backpropagation|backpropagation]] nhận vào $$G = \partial L / \partial Y$$, cho biết hàm mất mát thay đổi thế nào theo từng phần tử của output $$Y$$, và có cùng kích thước với $$Y$$. Từ đó lớp này phải tính ra hai thứ:

$$
\frac{\partial L}{\partial X} = G\, W^\top \quad (t \times d_{\text{out}} \text{ times } d_{\text{out}} \times d_{\text{in}}), \qquad \frac{\partial L}{\partial W} = X^\top G \quad (d_{\text{in}} \times t \text{ times } t \times d_{\text{out}}) .
$$

Mỗi thứ là một phép nhân ma trận (matmul), và ba kích thước tham gia vẫn là $$t$$, $$d_{\text{in}}$$ và $$d_{\text{out}}$$, chỉ khác thứ tự. Chi phí bằng hai lần tích của ba kích thước, nên mỗi thứ tốn $$2\, t\, d_{\text{in}} d_{\text{out}}$$ FLOPs, bằng phép nhân ở forward. Thứ nhất để tiếp tục quy tắc chuỗi về các lớp trước, thứ hai là gradient mà optimizer cần. Do đó backward tốn gấp đôi forward, tức $$4N$$ cho mỗi token. Huấn luyện trên tổng cộng $$D$$ token tốn $$C_{\text{train}}$$ FLOPs:

$$
C_{\text{train}} \approx (2N + 4N)\, D = 6 N D .
$$

Có hai loại việc được bỏ qua vì chúng nhỏ. Các phép tính xử lý riêng từng phần tử (hàm kích hoạt, chuẩn hóa) tốn vài FLOPs cho mỗi phần tử, nên chi phí cho mỗi token tăng theo $$d$$, còn chi phí của các phép nhân ma trận tăng theo $$d^2$$. Bước cập nhật của optimizer tốn hơn chục FLOPs cho mỗi tham số, nhưng chỉ chạy một lần mỗi bước huấn luyện, mà một bước xử lý hàng nghìn token, mỗi token tốn 6 FLOPs cho mỗi tham số.

**Chi phí thật thường cao hơn 6ND.** Để tiết kiệm bộ nhớ, nhiều lần chạy bỏ activation đi rồi tính lại chúng trong backward pass ([[Activation Checkpointing]]). Việc này thêm một forward pass nữa, tức $$2ND$$, nên tổng là khoảng $$8ND$$. Ngữ cảnh dài thì thêm chi phí attention ở mục tiếp theo. Với mô hình [[Mixture of Experts]], nơi mỗi token chỉ đi qua vài MLP trong số rất nhiều MLP của mô hình, $$N$$ trong các công thức này chỉ là số tham số mà một token thực sự đi qua, còn các phép đếm bộ nhớ ở dưới phải tính mọi tham số.

### FLOPs của attention {#attention-flops}
Attention còn làm hai phép nhân ma trận không dính đến tham số nào, nên cách đếm ở trên bỏ sót chúng. Hãy theo một token tính attention lên $$n_{\text{ctx}}$$ token trong ngữ cảnh của nó, trong một head. Ở head này, token đó có một vector query $$q$$, còn mỗi token $$j$$ trong ngữ cảnh có một vector key $$k_j$$ và một vector value $$v_j$$, tất cả đều dài $$d_{\text{head}}$$. Head làm hai việc:

- **Điểm** $$q \cdot k_j$$, mỗi token trong ngữ cảnh một điểm: $$n_{\text{ctx}}$$ tích vô hướng độ dài $$d_{\text{head}}$$, nên tốn $$2 n_{\text{ctx}} d_{\text{head}}$$ FLOPs.
- **Tổng có trọng số** $$\sum_j a_j v_j$$, với trọng số $$a_j$$ là điểm của token $$j$$ sau softmax: nhân $$n_{\text{ctx}}$$ vector kích thước $$d_{\text{head}}$$ với hệ số rồi cộng lại, lại tốn $$2 n_{\text{ctx}} d_{\text{head}}$$ FLOPs.

Tổng cộng là $$4 n_{\text{ctx}} d_{\text{head}}$$ FLOPs trong một head. $$h$$ head chia nhau độ rộng của mô hình, $$h\, d_{\text{head}} = d$$, nên một lớp tốn $$4 n_{\text{ctx}} d$$ FLOPs cho mỗi token. (Softmax chỉ thêm vài FLOPs cho mỗi điểm nên được bỏ qua.) Qua $$L$$ lớp, forward pass tốn $$4 L\, n_{\text{ctx}}\, d$$. Khi huấn luyện, backward pass lại tốn gấp đôi, nên tổng cộng là $$12 L\, n_{\text{ctx}}\, d$$. Giờ hãy so chi phí của forward với $$2N$$ FLOPs của phần tham số, trong đó $$N \approx 12Ld^2$$ nếu bỏ qua embedding:

$$
\frac{4 L\, n_{\text{ctx}}\, d}{2N} \approx \frac{4 L\, n_{\text{ctx}}\, d}{24 L d^2} = \frac{n_{\text{ctx}}}{6d} .
$$

Với độ rộng $$d = 4096$$, hai chi phí bằng nhau khi $$n_{\text{ctx}} = 6d = 24{,}576$$ token:

| ngữ cảnh $$n_{\text{ctx}}$$ | FLOPs của attention ÷ FLOPs của tham số |
|---|---|
| 1,024 | 0.04 |
| 4,096 | 0.17 |
| 24,576 | 1 |
| 131,072 | 5.3 |

Vậy khi ngữ cảnh còn ngắn hơn độ rộng mô hình, attention thêm nhiều nhất $$1/6$$, khoảng 17%. Khi ngữ cảnh dài gấp nhiều lần $$6d$$, attention chiếm phần lớn số FLOPs. Trong mô hình ngôn ngữ, mỗi token chỉ nhìn chính nó và các token đứng trước (causal mask). Trong một chuỗi $$s$$ token, token đầu nhìn 1 token, token cuối nhìn $$s$$ token, và trung bình là khoảng $$s/2$$. Vì vậy một chương trình GPU biết bỏ qua các điểm bị mask chỉ làm khoảng một nửa khối lượng đã đếm ở đây với $$n_{\text{ctx}} = s$$.

### Mức tận dụng (MFU) {#utilization-mfu}
Không GPU nào chạy hết tốc độ suốt thời gian. Mức tận dụng FLOPs của mô hình (model FLOPs utilization, MFU) cho biết một lần huấn luyện thật sự dùng được bao nhiêu phần. Nó bằng khối lượng việc có ích làm được mỗi giây, $$6N \times$$ (số token mỗi giây), chia cho FLOP/s đỉnh của GPU, tức tốc độ cao nhất ghi trong thông số kỹ thuật. Ví dụ, nếu một A100 (đỉnh 312 TFLOP/s, tức $$312 \times 10^{12}$$ FLOPs mỗi giây) huấn luyện một mô hình 7B với tốc độ 3000 token mỗi giây, việc có ích là $$6 \cdot 7 \times 10^9 \cdot 3000 \approx 1.26 \times 10^{14}$$ FLOP/s, và MFU là $$126 / 312 \approx 40\%$$. Các lần chạy lớn được tinh chỉnh tốt thường đạt khoảng 30–50%.

## Những gì phải lưu trong bộ nhớ {#what-must-be-stored-in-memory}
### Số byte cho mỗi tham số {#bytes-per-parameter}
Nhắc lại hai định dạng số: bf16 tốn 2 byte mỗi số, còn fp32 tốn 4 byte và chính xác hơn.

- *Suy luận ở bf16:* 2 byte cho mỗi tham số (chỉ trọng số), cộng thêm KV cache mô tả bên dưới.
- *Huấn luyện với [[Mixed-Precision Training|mixed precision]] và [[Momentum and Adam|Adam]]:* trọng số bf16 cho các phép nhân ma trận (2) + gradient bf16 (2) + trọng số chính (master weights) fp32, bản chính xác nhận các cập nhật nhỏ (4) + moment bậc một của Adam $$m$$, trung bình trượt của gradient (4) + moment bậc hai $$v$$, trung bình trượt của bình phương gradient (4) $$= 16$$ byte cho mỗi tham số.
- *KV cache* khi suy luận: văn bản được sinh từng token một, và mỗi token mới cần key và value của mọi token trước nó. Chúng được lưu lại để khỏi phải tính lần nữa ([[KV Cache]]). Với mỗi token, mỗi lớp giữ một vector key và một vector value cho mỗi KV head (head có key và value riêng). Mỗi lớp có $$n_{\text{kv}}$$ KV head. Trong attention chuẩn, đó chính là số head $$h$$; một số mô hình cho nhiều head dùng chung key và value nên số này nhỏ hơn. Một key và một value cho hệ số 2, nên chi phí là $$2 \cdot L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot (\text{bytes per number})$$ byte cho mỗi token.

<figure class="nb-fig">
<svg viewBox="0 0 640 195" width="640" role="img" aria-label="Bộ nhớ của mô hình 7B: 16 GB khi suy luận, 112 GB trạng thái khi huấn luyện">
<text class="t" x="10" y="59">suy luận, bf16</text>
<rect class="f1" fill-opacity="0.35" x="170.0" y="40" width="49.0" height="28"/>
<rect class="ax thin" x="170.0" y="40" width="49.0" height="28"/>
<text class="ts tc" x="194.5" y="58">tr. số 14</text>
<rect class="f2" fill-opacity="0.6" x="219.0" y="40" width="7.4" height="28"/>
<rect class="ax thin" x="219.0" y="40" width="7.4" height="28"/>
<text class="tb" x="232.3" y="59">16.1 GB</text>
<text class="ts" x="276.4" y="34">+ KV cache 2.1 (4096 token)</text>
<text class="t" x="10" y="119">huấn luyện, Adam</text>
<rect class="f1" fill-opacity="0.35" x="170.0" y="100" width="49.0" height="28"/>
<rect class="ax thin" x="170.0" y="100" width="49.0" height="28"/>
<text class="ts tc" x="194.5" y="118">W 14</text>
<rect class="f2" fill-opacity="0.35" x="219.0" y="100" width="49.0" height="28"/>
<rect class="ax thin" x="219.0" y="100" width="49.0" height="28"/>
<text class="ts tc" x="243.5" y="118">grad 14</text>
<rect class="f3" fill-opacity="0.45" x="268.0" y="100" width="98.0" height="28"/>
<rect class="ax thin" x="268.0" y="100" width="98.0" height="28"/>
<text class="ts tc" x="317.0" y="118">bản fp32 28</text>
<rect class="f3" fill-opacity="0.3" x="366.0" y="100" width="98.0" height="28"/>
<rect class="ax thin" x="366.0" y="100" width="98.0" height="28"/>
<text class="ts tc" x="415.0" y="118">Adam m 28</text>
<rect class="f3" fill-opacity="0.15" x="464.0" y="100" width="98.0" height="28"/>
<rect class="ax thin" x="464.0" y="100" width="98.0" height="28"/>
<text class="ts tc" x="513.0" y="118">Adam v 28</text>
<text class="tb" x="568.0" y="119">112 GB</text>
<line class="ax" x1="170" y1="150" x2="590.0" y2="150"/>
<line class="ax" x1="170.0" y1="150" x2="170.0" y2="155"/>
<text class="ts tc" x="170.0" y="168">0</text>
<line class="ax" x1="240.0" y1="150" x2="240.0" y2="155"/>
<text class="ts tc" x="240.0" y="168">20</text>
<line class="ax" x1="310.0" y1="150" x2="310.0" y2="155"/>
<text class="ts tc" x="310.0" y="168">40</text>
<line class="ax" x1="380.0" y1="150" x2="380.0" y2="155"/>
<text class="ts tc" x="380.0" y="168">60</text>
<line class="ax" x1="450.0" y1="150" x2="450.0" y2="155"/>
<text class="ts tc" x="450.0" y="168">80</text>
<line class="ax" x1="520.0" y1="150" x2="520.0" y2="155"/>
<text class="ts tc" x="520.0" y="168">100</text>
<line class="ax" x1="590.0" y1="150" x2="590.0" y2="155"/>
<text class="ts tc" x="590.0" y="168">120</text>
<text class="ts tc" x="380.0" y="186">GB (chưa tính activation)</text>
<line class="c2 thick dash" x1="450.0" y1="20" x2="450.0" y2="150"/>
<text class="ts" x="332.0" y="90">một A100 80GB →</text>
</svg>
<figcaption>Hình 2. Một mô hình 7B tham số. Phục vụ nó ở bf16 cần 7 tỉ × 2 byte = 14 GB trọng số cộng với KV cache, ở đây là 2.1 GB cho 4096 token (tính ở bước 6 của ví dụ tính tay bên dưới). Huấn luyện nó với Adam và mixed precision cần 7 tỉ × 16 byte = 112 GB, chưa tính activation, nhiều hơn dung lượng của một GPU 80 GB.</figcaption>
</figure>

**GB và GiB.** Một GB là $$10^9$$ byte, một GiB là $$2^{30} \approx 1.07 \times 10^9$$ byte, nhiều hơn 7%, và một MiB là $$2^{20}$$ byte. Các công cụ thường in ra GiB hoặc MiB. Con số "80 GB" trong tên một GPU thật ra gần bằng 80 GiB: `nvidia-smi` báo 81,559 MiB trên H100 80GB, tức khoảng 85.5 GB.

### Bộ nhớ activation {#activation-memory}
Gradient của một ma trận trọng số là $$\partial L / \partial W = X^\top G$$ ([Vì sao huấn luyện tốn 6N](#why-training-costs-6n)), nên backward pass cần lại input $$X$$ của lớp. Những phép như GELU cũng cần input của mình để tính đạo hàm. Mọi giá trị này phải được giữ từ forward pass cho đến khi backward pass đi tới lớp của chúng. Đó là các **activation** được lưu. 16 byte cho mỗi tham số không phụ thuộc dữ liệu, còn activation tăng theo batch size $$b$$ (số chuỗi xử lý cùng lúc) và độ dài chuỗi $$s$$ (số token mỗi chuỗi).

Để đếm cho dễ, hãy để ý rằng các tensor được lưu thuộc hai loại:

- **Mỗi token một vector.** Một batch có $$sb$$ token, mỗi token một vector rộng $$d$$, tức $$sbd$$ số. Ở dạng 16-bit (2 byte mỗi số), đó là $$2sbd$$ byte.
- **Mỗi cặp token một điểm.** Mỗi head attention có một ma trận $$s \times s$$ cho mỗi chuỗi. Với $$a$$ head (số đã gọi là $$h$$ ở trên; bài báo dùng bên dưới viết là $$a$$) thì có $$as^2b$$ số, hay $$2as^2b$$ byte.

Bảng dưới liệt kê mọi thứ một lớp lưu lại, theo phân tích của nhóm làm Megatron-LM, thư viện của NVIDIA để huấn luyện các Transformer lớn. Phân tích này giả định MLP có một hàm GELU giữa hai ma trận, và có dropout, tức đặt ngẫu nhiên một số phần tử về 0 khi huấn luyện. Dropout phải nhớ mình đã bỏ phần tử nào. Đó là mask của nó, 1 byte cho mỗi phần tử. "Phép chiếu QKV" là ba ma trận tính $$Q$$, $$K$$ và $$V$$, dùng chung một input.

| tensor được lưu | số byte |
|---|---|
| attention: input của phép chiếu QKV | $$2sbd$$ |
| attention: $$Q$$ và $$K$$ (để tính điểm) | $$4sbd$$ |
| attention: output softmax, $$a$$ ma trận điểm kích thước $$s \times s$$ | $$2as^2b$$ |
| attention: mask dropout (1 byte) và output dropout | $$as^2b + 2as^2b$$ |
| attention: $$V$$ | $$2sbd$$ |
| attention: input của phép chiếu output, mask dropout | $$2sbd + sbd$$ |
| MLP: input của lớp tuyến tính thứ nhất | $$2sbd$$ |
| MLP: input và output của GELU (rộng $$4d$$) | $$8sbd + 8sbd$$ |
| MLP: mask dropout | $$sbd$$ |
| hai input của LayerNorm | $$4sbd$$ |

Cộng các dòng $$sbd$$ trước, từ trên xuống: attention cho $$2+4+2+3 = 11$$, MLP cho $$2+16+1 = 19$$ và các lớp norm cho $$4$$, tổng là 34. Các dòng $$as^2b$$ cho $$2+1+2 = 5$$. Vậy mỗi lớp lưu khoảng

$$
34\, sbd + 5\, a s^2 b \ \text{bytes}.
$$

Số hạng đầu tuyến tính theo độ dài chuỗi. Số hạng thứ hai, đến từ các ma trận attention, tăng theo bình phương: số token gấp đôi thì cần bộ nhớ gấp bốn, nên nó áp đảo khi ngữ cảnh dài. Với một chuỗi ($$b = 1$$), $$d = 4096$$ và $$a = 32$$ head:

| số token $$s$$ | $$34\, sbd$$ | $$5\, as^2b$$ |
|---|---|---|
| 1,024 | 0.14 GB | 0.17 GB |
| 4,096 | 0.57 GB | 2.7 GB |
| 32,768 | 4.6 GB | 172 GB |

Đây mới là số liệu của một lớp, mà mô hình 7B có 32 lớp. Các lần huấn luyện ngày nay lưu ít hơn:

- [[FlashAttention]] tính lại điểm attention trong backward pass thay vì lưu chúng, nên bỏ được số hạng $$5as^2b$$.
- Các lần chạy không dùng dropout thì không có mask để lưu. MLP kiểu SwiGLU, với ba ma trận, có các dòng MLP khác.
- **Activation checkpointing** chỉ lưu input của mỗi lớp ($$2sbd$$) và tính lại phần còn lại trong backward pass, đổi lại phải chạy thêm một forward pass ([[Activation Checkpointing]]).

Trọng số, activation, gradient và trạng thái optimizer không cùng chiếm bộ nhớ một lúc. Hình 3 là memory profile, tức biểu đồ bộ nhớ đang dùng theo thời gian, của các bước huấn luyện thật: trọng số nằm đó suốt lần chạy; activation tăng dần trong forward pass và được giải phóng khi backward pass dùng xong; gradient tích lũy dần trong backward pass; còn trạng thái optimizer xuất hiện ở bước optimizer đầu tiên rồi ở lại luôn.

<figure class="nb-fig">
<img src="/assets/img/notebook/transformer-flops-memory-memory-profile.png" alt="Biểu đồ vùng xếp chồng của bộ nhớ GPU tính bằng GB theo thời gian tính bằng giây, trong bốn bước huấn luyện đầu tiên của Llama 1B. Một dải tham số màu xanh mòng két không đổi nằm ở dưới cùng; một dải trạng thái optimizer màu hồng xuất hiện sau bước đầu tiên và ở lại; trong mỗi bước, một vùng activation màu tím nhạt nhảy lên đỉnh ở đầu bước rồi giảm dần theo bậc trong backward pass, trong khi các khối gradient màu cam lớn dần; các nhãn đánh dấu pha forward, backward và optimizer; các đường ngang đánh dấu bộ nhớ tối đa được giữ chỗ (reserved) và được yêu cầu, gần 64 và 60 GB." width="680" loading="lazy">
<figcaption>Hình 3. Bộ nhớ GPU đo được trong bốn bước huấn luyện đầu tiên của một mô hình Llama 1B tham số. Bước đầu tiên khác các bước sau (có các lần cấp phát khởi động, và chưa có trạng thái optimizer). Từ bước thứ hai, mẫu hình lặp lại: tham số (xanh mòng két) và trạng thái optimizer (hồng) không đổi; activation (tím nhạt) đạt đỉnh ở cuối forward pass rồi giảm dần qua backward pass, trong khi gradient (cam) tích lũy dần; sau đó bước optimizer chạy. Với 16 byte mỗi tham số, 1 tỉ tham số cần khoảng 16 GB, nhưng đỉnh lên gần 60 GB, nên ở đây activation quyết định lần chạy cần bao nhiêu bộ nhớ.
<span class="nb-credit">Nguồn: Tazi et al. (2025), <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">The Ultra-Scale Playbook: Training LLMs on GPU Clusters</a>, "Memory usage in transformers". Apache-2.0.</span></figcaption>
</figure>

## Tính tay cho mô hình 7B {#a-7b-model-by-hand}
Lấy một mô hình cỡ 7B với $$d = 4096$$, $$L = 32$$, $$32$$ head kích thước $$d_{\text{head}} = 128$$, và bộ từ vựng $$V = 32{,}000$$. Sau số tham số, B nghĩa là tỉ (billion). Trong các phép nhân bộ nhớ ở bước 2, B là byte.

1. **Tham số.** $$12 \cdot 4096^2 \cdot 32 = 6{,}442{,}450{,}944 \approx 6.4$$B trong các lớp, cộng $$32{,}000 \cdot 4096 \approx 0.13$$B cho embedding đầu vào. Lớp output, lớp biến vector cuối cùng thành điểm cho mọi token trong từ vựng, có cùng kích thước. Một số mô hình dùng lại embedding cho nó, số khác thêm 0.13B nữa. Tổng cộng: khoảng 6.6–6.7B. Dưới đây ta làm tròn thành $$N = 7 \times 10^9$$.
2. **Trọng số.** Ở bf16: $$7 \times 10^9 \times 2 \text{ B} = 14$$ GB. Trạng thái huấn luyện: $$7 \times 10^9 \times 16 \text{ B} = 112$$ GB, đã vượt quá một A100 80GB, nên phải rải trạng thái huấn luyện ra nhiều GPU ([[ZeRO and FSDP|ZeRO]]) hoặc chia chính mô hình ([[Tensor and Pipeline Parallelism|song song mô hình]]).
3. **Lượng tính toán khi huấn luyện** trên $$D = 2 \times 10^{12}$$ token: $$6 \cdot 7 \times 10^9 \cdot 2 \times 10^{12} = 8.4 \times 10^{22}$$ FLOPs. A100 đạt đỉnh khoảng 312 TFLOP/s ở bf16 (bảng thông số gọi là "dense", tức không trông vào việc ma trận có nhiều số 0). Ở 40% MFU, con số đó là $$0.4 \times 312 \times 10^{12} \approx 1.25 \times 10^{14}$$ FLOP/s. Chia ra, lần chạy cần khoảng $$6.7 \times 10^8$$ GPU-giây. Một ngày có 86,400 giây, nên đó là $$\approx 7{,}800$$ GPU-ngày, tức khoảng 7.6 ngày trên 1024 GPU A100.
4. **Phần attention thêm vào** ở $$n_{\text{ctx}} = 4096$$: $$4 L\, n_{\text{ctx}}\, d = 4 \cdot 32 \cdot 4096 \cdot 4096 \approx 2.1 \times 10^9$$ FLOPs thêm cho mỗi token, so với $$2N \approx 1.4 \times 10^{10}$$: nhiều hơn khoảng 15%.
5. **Activation** cho một chuỗi 4096 token ($$b = 1$$), tính trên cả 32 lớp: số hạng $$34\, sbd$$ cho $$34 \cdot 4096 \cdot 4096 \cdot 32 \approx 18$$ GB. Nếu mọi lớp còn lưu điểm attention, số hạng $$5\, as^2b$$ thêm $$5 \cdot 32 \cdot 4096^2 \cdot 32 \approx 86$$ GB. (Không có dropout thì chỉ giữ output của softmax, $$2\, as^2b$$, khoảng 34 GB.) Riêng số hạng thứ hai này đã có thể vượt quá một GPU 80 GB, và đó là lý do [[FlashAttention]] không bao giờ ghi ma trận điểm đầy đủ ra bộ nhớ.
6. **Sinh văn bản.** Khi mô hình viết văn bản, bộ nhớ và việc đọc trọng số quan trọng hơn FLOPs:
   - *Bộ nhớ.* Với mỗi token, KV cache tốn 2 vector (key và value) × 32 lớp × 32 head × 128 số × 2 byte: $$2 \cdot 32 \cdot 32 \cdot 128 \cdot 2 = 524{,}288$$ byte $$= 0.5$$ MiB cho mỗi token, nên cần 2 GiB cho ngữ cảnh 4096 token (32 GiB cho batch 16).
   - *Đọc trọng số.* Giả sử phục vụ từng request một (batch size 1). Mỗi bước decode sinh ra một token, và để làm việc đó GPU phải đọc toàn bộ 14 GB trọng số từ bộ nhớ chính của nó, tức HBM. Một A100 80GB đọc được khoảng 2 TB/s, nên riêng việc này đã mất $$14 / 2000 = 0.007$$ s, tức 7 ms. Như vậy tối đa chỉ được $$1 / 0.007 \approx 140$$ token/s, dù GPU có bao nhiêu FLOP/s đi nữa.
   - *Theo ngôn ngữ của [[Arithmetic Intensity and the Roofline Model|mô hình roofline]]:* decode chỉ làm khoảng 2 FLOPs cho mỗi trọng số 2 byte được đọc, tức mật độ tính toán $$I \approx 1$$ FLOP mỗi byte. A100 cần khoảng 156 thì các đơn vị tính toán mới bận liên tục (ridge point), nên decode bị giới hạn bởi tốc độ bộ nhớ. Các phép nhân ma trận khi huấn luyện đọc mỗi trọng số một lần rồi dùng cho hàng nghìn token, nên mật độ của chúng cao hơn 156 và chúng bị giới hạn bởi FLOP/s.

<figure class="nb-fig">
<div class="nb-widget" data-widget="kv-cache" data-config='{"layers":32,"kv_heads":32,"head_dim":128,"context":4096,"batch":16,"bytes":2,"gpu_gb":80}'></div>
<figcaption>Thử xem: mô hình 7B ở bước 6, phục vụ một batch 16 request, mỗi request 4096 token: 0.5 MiB cho mỗi token, 32 GiB cache cộng thêm 14 GB trọng số. Giảm số KV head từ 32 xuống 8 (grouped-query attention: cứ 4 head dùng chung một bộ key và value) hoặc số byte từ 2 xuống 1 (cache fp8, dùng số 8-bit) và xem vừa thêm được bao nhiêu request hay token trong 80 GB.</figcaption>
</figure>

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một Transformer với $$d = 8192$$, $$L = 80$$ và bộ từ vựng 32,000 token có khoảng bao nhiêu tham số?</summary>

Các lớp chứa $$12 \cdot 8192^2 \cdot 80 \approx 6.4 \times 10^{10}$$ tham số, còn embedding đầu vào là $$32{,}000 \cdot 8192 \approx 0.26$$B (thêm chừng đó nữa nếu lớp đầu ra tách riêng): tổng cộng khoảng 65B, đúng cỡ các mô hình 70B.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao huấn luyện tốn khoảng $$6N$$ FLOPs cho mỗi token, trong khi forward pass chỉ tốn $$2N$$?</summary>

Với mỗi lớp tuyến tính, backward pass làm hai phép nhân ma trận cùng kích thước với phép ở forward: $$G W^\top$$, gradient truyền ngược về các lớp trước, và $$X^\top G$$, gradient của trọng số mà optimizer cần. Tức là thêm $$4N$$ mỗi token bên cạnh $$2N$$ của forward ([Vì sao huấn luyện tốn 6N](#why-training-costs-6n)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với mô hình 7B ($$d = 4096$$), attention làm tăng số FLOPs khoảng 15% ở context 4096 token. Ở context 32,768 token thì tăng bao nhiêu?</summary>

Tỉ lệ là $$n_{\text{ctx}} / (6d) = 32{,}768 / 24{,}576 \approx 1.33$$: attention giờ tốn hơn tất cả các phép nhân ma trận với tham số cộng lại một phần ba, nên tổng cộng là $$1 + 1.33 = 2.33$$ lần số FLOPs theo ước lượng $$2N$$. Khi vượt quá $$n_{\text{ctx}} \approx 6d$$, quy tắc $$6ND$$ cho ra chưa tới một nửa chi phí thật ([FLOPs của attention](#attention-flops)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Huấn luyện một mô hình 13B trên $$10^{12}$$ token mất bao lâu trên 512 H100 (989 TFLOP/s bf16 dense) với MFU 40%?</summary>

$$6 \cdot 1.3 \times 10^{10} \cdot 10^{12} = 7.8 \times 10^{22}$$ FLOPs. Cả cụm cho $$512 \times 0.4 \times 989 \times 10^{12} \approx 2.0 \times 10^{17}$$ FLOP/s, nên lần chạy mất khoảng $$3.9 \times 10^5$$ s, tức chừng 4.5 ngày.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">ZeRO-3, phương pháp rải đều trạng thái huấn luyện ra các GPU, giảm 112 GB của mô hình 7B xuống còn 14 GB trên mỗi GPU khi có 8 GPU. Nếu mỗi GPU nhận 4 chuỗi 4096 token thì có vừa 80 GB không, khi đã dùng FlashAttention?</summary>

Không. FlashAttention bỏ được số hạng của ma trận điểm, nên mỗi chuỗi lưu khoảng $$34\,sbd \cdot L = 34 \cdot 4096 \cdot 4096 \cdot 32 \approx 18.3$$ GB activation. Bốn chuỗi cần khoảng 73 GB, cộng 14 GB trạng thái là khoảng 87 GB. Hãy xử lý ít chuỗi hơn mỗi lượt rồi cộng dồn gradient trước bước optimizer (gradient accumulation), hoặc dùng activation checkpointing ([Bộ nhớ activation](#activation-memory)).

</details>

## Tìm hiểu thêm {#learn-more}
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): bài giảng về kiểm kê tài nguyên (đếm FLOPs và bộ nhớ khi huấn luyện).
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): chương về toán của Transformer (đếm tham số, FLOPs và bộ nhớ) và chương về suy luận.
- [kipply, Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/): kích thước KV cache, decode bị giới hạn bởi bộ nhớ so với bởi tính toán, kèm các ví dụ tính bằng số cụ thể.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): phần về mức sử dụng bộ nhớ khi huấn luyện (trọng số, gradient, trạng thái optimizer, activation).
