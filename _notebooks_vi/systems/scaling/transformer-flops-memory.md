---
title: FLOPs and Memory of a Transformer
subtitle: "Số FLOPs và bộ nhớ của một Transformer"
updated: 2027-01-01
order: 1
tags: [scaling, transformer]
aliases: [Counting FLOPs]
---
> **Vì sao quan trọng?** Trước khi huấn luyện hay phục vụ một mô hình, bạn nên ước lượng được (sai không quá hai lần) mô hình cần bao nhiêu FLOPs, chiếm bao nhiêu byte, và sẽ chạy mất bao lâu trên GPU của bạn. Chỉ vài phép nhân là trả lời được những câu như "mô hình 7B có vừa một GPU không?", "lần chạy này tốn bao nhiêu GPU-ngày?" và "vì sao sinh văn bản lại chậm?". Chúng cũng giải thích vì sao cần đến sharding, FlashAttention và KV cache.

**Cần biết trước:** [[Transformer]] · [[Matrix Multiplication]] · [[Backpropagation]] · [[Momentum and Adam|Adam]] · [[Mixed-Precision Training]] · [[Roofline Model]]<br>**Đọc tiếp:** [[Data Parallelism]] · [[Model Parallelism]] · [[Activation Checkpointing]] · [[FlashAttention]] · [[KV Cache]] · [[Inference Serving]]
{: .nb-path}

## Mọi thứ đều là phép nhân ma trận {#everything-is-matrix-multiplication}
Transformer gần như chỉ gồm toàn [[Matrix Multiplication|phép nhân ma trận]]. Nhân một ma trận $$m \times k$$ với một ma trận $$k \times n$$ cần $$mkn$$ phép nhân-cộng, tức $$2mkn$$ FLOPs. Khi một token đi qua một lớp tuyến tính có ma trận trọng số $$W$$, mỗi trọng số được dùng trong đúng một phép nhân-cộng. Vì vậy quy tắc ước lượng nhanh rất đơn giản: forward pass tốn **2 FLOPs cho mỗi tham số, với mỗi token**.

Bộ nhớ cũng chỉ là việc kiểm kê: đếm **số byte cho mỗi tham số** của mọi thứ phải giữ (trọng số, gradient, trạng thái optimizer), rồi cộng thêm activation và cache, vốn tăng theo batch size và độ dài chuỗi.

## Đếm tham số {#counting-parameters}
Với độ rộng mô hình $$d$$, $$L$$ lớp, MLP rộng $$4d$$ và bộ từ vựng $$V$$, mỗi lớp có bốn phép chiếu attention kích thước $$d \times d$$ và hai ma trận MLP kích thước $$d \times 4d$$ (Hình 1):

$$
N \approx L \cdot (4d^2 + 8d^2) + Vd = 12 L d^2 + Vd ,
$$

bỏ qua bias và các lớp chuẩn hóa (chúng chỉ cỡ $$O(d)$$, không đáng kể). MLP có cổng (SwiGLU) dùng ba ma trận rộng khoảng $$\tfrac{8}{3}d$$, nên vẫn giữ nguyên $$8d^2$$.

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
<figcaption>Hình 1. Một lớp Transformer tính theo đơn vị d × d: bốn phép chiếu attention (xanh dương) và một MLP có phép chiếu lên (up) và chiếu xuống (down), mỗi phép bằng bốn ô vuông (cam). Tổng cộng mười hai ô vuông, nên mỗi lớp có khoảng 12d² tham số.</figcaption>
</figure>

## FLOPs cho mỗi token {#flops-per-token}

### FLOPs của forward pass {#flops-of-the-forward-pass}
Đưa $$t$$ token, xếp thành các hàng của $$X \in \mathbb{R}^{t \times d_{\text{in}}}$$, qua một lớp tuyến tính $$W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$$. Tích $$Y = XW$$ có $$t \cdot d_{\text{out}}$$ phần tử, mỗi phần tử là một tích vô hướng độ dài $$d_{\text{in}}$$: tổng cộng $$t\, d_{\text{in}} d_{\text{out}}$$ phép nhân-cộng, tức $$2\, t\, d_{\text{in}} d_{\text{out}}$$ FLOPs. Lớp này có $$d_{\text{in}} d_{\text{out}}$$ tham số, nên đó là 2 FLOPs cho mỗi tham số, với mỗi token. Cộng trên mọi ma trận, forward pass tốn khoảng $$2N$$ FLOPs cho mỗi token.

### Vì sao huấn luyện tốn 6N {#why-training-costs-6n}
[[Backpropagation|Backpropagation]] nhận vào $$G = \partial L / \partial Y$$ (cùng kích thước với $$Y$$) và phải tính ra hai thứ:

$$
\frac{\partial L}{\partial X} = G\, W^\top \quad (t \times d_{\text{out}} \text{ times } d_{\text{out}} \times d_{\text{in}}), \qquad \frac{\partial L}{\partial W} = X^\top G \quad (d_{\text{in}} \times t \text{ times } t \times d_{\text{out}}) .
$$

Mỗi thứ là một phép nhân ma trận với đúng ba chiều $$t, d_{\text{in}}, d_{\text{out}}$$ như ở forward, nên mỗi thứ tốn $$2\, t\, d_{\text{in}} d_{\text{out}}$$ FLOPs. Thứ nhất để tiếp tục quy tắc chuỗi về các lớp trước, thứ hai là gradient mà optimizer cần. Do đó backward tốn gấp đôi forward, tức $$4N$$ cho mỗi token, và khi huấn luyện trên $$D$$ token:

$$
C_{\text{train}} \approx (2N + 4N)\, D = 6 N D .
$$

Các phép tính theo từng phần tử (hàm kích hoạt, chuẩn hóa) chỉ thêm $$O(d)$$ FLOPs cho mỗi token ở mỗi lớp, không đáng kể so với các phép nhân ma trận cỡ $$O(d^2)$$. Bước cập nhật của optimizer tốn hơn chục FLOPs cho mỗi tham số, nhưng chỉ một lần mỗi bước huấn luyện, nên chia đều cho hàng nghìn token trong batch thì cũng không đáng kể.
**6ND chỉ là mức sàn.** Activation checkpointing (tính lại activation) thêm một forward pass nữa (khoảng $$8ND$$), và ngữ cảnh dài thì thêm phần attention. Với mô hình [[Mixture of Experts]], $$N$$ trong các công thức này chỉ là số tham số mà một token thực sự đi qua, còn các phép đếm bộ nhớ ở dưới phải tính mọi tham số.

### FLOPs của attention {#attention-flops}
Attention còn làm hai phép nhân ma trận không dính đến tham số nào. Hãy theo một token ở vị trí $$t$$ tính attention lên $$n_{\text{ctx}}$$ token trước đó, trong một head kích thước $$d_{\text{head}}$$:

- **Điểm** $$q \cdot k_j$$ với mọi key: $$n_{\text{ctx}}$$ tích vô hướng độ dài $$d_{\text{head}}$$, nên tốn $$2 n_{\text{ctx}} d_{\text{head}}$$ FLOPs.
- **Tổng có trọng số** $$\sum_j a_j v_j$$: nhân $$n_{\text{ctx}}$$ vector kích thước $$d_{\text{head}}$$ với hệ số rồi cộng lại, lại tốn $$2 n_{\text{ctx}} d_{\text{head}}$$ FLOPs.

Với $$h$$ head và $$h\, d_{\text{head}} = d$$, ta được $$4 n_{\text{ctx}} d$$ FLOPs cho mỗi token ở mỗi lớp (softmax chỉ thêm vài FLOPs cho mỗi điểm, so với $$4 d_{\text{head}}$$ của hai phép nhân ma trận), hay $$4 L\, n_{\text{ctx}}\, d$$ cho forward pass ($$12 L\, n_{\text{ctx}}\, d$$ nếu tính cả backward). So với FLOPs của phần tham số:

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

Vậy attention chỉ là phần thêm nhỏ khi ngữ cảnh còn ngắn hơn độ rộng mô hình, và sẽ áp đảo khi $$n_{\text{ctx}} \gg 6d$$. Với causal mask, token $$t$$ chỉ nhìn $$t$$ token trước nó, nên một kernel biết bỏ qua các khối bị mask sẽ trung bình chỉ làm khoảng một nửa khối lượng này.

### Mức tận dụng (MFU) {#utilization-mfu}
Mức tận dụng FLOPs của mô hình (model FLOPs utilization, MFU) bằng $$6N \times$$ (số token mỗi giây) đạt được, chia cho FLOP/s đỉnh của GPU. Các lần chạy lớn được tinh chỉnh tốt thường đạt khoảng 30–50%.

## Những gì phải lưu trong bộ nhớ {#what-must-be-stored-in-memory}
### Số byte cho mỗi tham số {#bytes-per-parameter}
- *Suy luận ở bf16:* 2 byte cho mỗi tham số (chỉ trọng số), cộng thêm [[KV Cache]].
- *Huấn luyện với [[Mixed-Precision Training|mixed precision]] và [[Momentum and Adam|Adam]]:* trọng số bf16 (2) + gradient bf16 (2) + trọng số chính (master weights) fp32 (4) + moment bậc một của Adam $$m$$ (4) + moment bậc hai $$v$$ (4) $$= 16$$ byte cho mỗi tham số.
- *KV cache* khi suy luận: văn bản được sinh từng token một, và mỗi token mới cần key và value của mọi token trước nó. Chúng được lưu lại để khỏi phải tính lần nữa ([[KV Cache]]). Với mỗi token, mỗi lớp giữ một vector key và một vector value cho mỗi KV head (head có key và value riêng; có $$n_{\text{kv}}$$ head như vậy): $$2 \cdot L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot (\text{bytes per number})$$ byte cho mỗi token.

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
<figcaption>Hình 2. Một mô hình 7B tham số. Phục vụ nó ở bf16 cần 14 GB trọng số cộng với KV cache; huấn luyện nó với Adam và mixed precision cần 16 byte mỗi tham số = 112 GB, chưa tính activation — nhiều hơn dung lượng của một GPU 80 GB.</figcaption>
</figure>

**GB và GiB.** $$10^9$$ và $$2^{30}$$ byte chênh nhau 7%, và các công cụ thường in ra GiB hoặc MiB. Con số "80 GB" trong tên một GPU thật ra gần bằng 80 GiB: `nvidia-smi` báo 81,559 MiB trên H100 80GB, tức khoảng 85.5 GB.

### Bộ nhớ activation {#activation-memory}
Các công thức backward ở trên cần $$X$$ để tính $$\partial L / \partial W = X^\top G$$. Vì vậy input của mọi lớp, cùng mọi giá trị trung gian mà backward của các phép tính theo từng phần tử cần đến, đều phải được giữ từ forward pass cho đến khi backward pass đi tới chúng. Khác với 16 byte cho mỗi tham số, phần này tăng theo batch size $$b$$ và độ dài chuỗi $$s$$.

Để đếm cho dễ, hãy để ý rằng các tensor được lưu thuộc hai loại:

- **Mỗi token một vector.** Một batch có $$sb$$ token, mỗi token một vector rộng $$d$$, tức $$sbd$$ số. Ở dạng 16-bit (2 byte mỗi số), đó là $$2sbd$$ byte.
- **Mỗi cặp token một điểm.** Mỗi head trong $$a$$ head attention có một ma trận $$s \times s$$ cho mỗi chuỗi, tức $$as^2b$$ số, hay $$2as^2b$$ byte.

Bảng dưới liệt kê mọi thứ một lớp lưu lại, theo phân tích của nhóm Megatron-LM, với giả định MLP GELU chuẩn có dropout:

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

Cộng các dòng $$sbd$$ trước: attention cho $$2+4+2+3 = 11$$, MLP cho $$2+16+1 = 19$$ và các lớp norm cho $$4$$, tổng là 34. Các dòng $$as^2b$$ cho $$2+1+2 = 5$$. Vậy mỗi lớp lưu khoảng

$$
34\, sbd + 5\, a s^2 b \ \text{bytes}.
$$

Số hạng đầu tuyến tính theo độ dài chuỗi. Số hạng thứ hai, đến từ các ma trận attention, tăng theo bình phương, nên nó áp đảo khi ngữ cảnh dài. Với một chuỗi, $$d = 4096$$ và $$a = 32$$ head:

| số token $$s$$ | $$34\, sbd$$ | $$5\, as^2b$$ |
|---|---|---|
| 1,024 | 0.14 GB | 0.17 GB |
| 4,096 | 0.57 GB | 2.7 GB |
| 32,768 | 4.6 GB | 172 GB |

Đây mới là số liệu của một lớp. Cách làm hiện đại lưu ít hơn:

- [[FlashAttention]] tính lại điểm attention trong backward pass thay vì lưu chúng, nên bỏ được số hạng $$5as^2b$$.
- Các lần chạy không dùng dropout thì không cần mask, còn SwiGLU làm thay đổi phần đếm của MLP một chút.
- **Activation checkpointing** chỉ lưu input của mỗi lớp ($$2sbd$$) và tính lại phần còn lại trong backward pass, đổi lại phải chạy thêm một forward pass ([[Activation Checkpointing]]).

Các số hạng này không tồn tại cùng một lúc. Hình 3 là biểu đồ bộ nhớ (memory profile) của các bước huấn luyện thật: trọng số nằm đó suốt lần chạy; activation tăng dần trong forward pass và được giải phóng khi backward pass dùng xong; gradient tích lũy dần trong backward pass; còn trạng thái optimizer xuất hiện ở bước optimizer đầu tiên rồi ở lại luôn.

<figure class="nb-fig">
<img src="/assets/img/notebook/transformer-flops-memory-memory-profile.png" alt="Biểu đồ vùng xếp chồng của bộ nhớ GPU tính bằng GB theo thời gian tính bằng giây, trong bốn bước huấn luyện đầu tiên của Llama 1B. Một dải tham số màu xanh mòng két không đổi nằm ở dưới cùng; một dải trạng thái optimizer màu hồng xuất hiện sau bước đầu tiên và ở lại; trong mỗi bước, một vùng activation màu tím nhạt nhảy lên đỉnh ở đầu bước rồi giảm dần theo bậc trong backward pass, trong khi các khối gradient màu cam lớn dần; các nhãn đánh dấu pha forward, backward và optimizer; các đường ngang đánh dấu bộ nhớ tối đa được giữ chỗ (reserved) và được yêu cầu, gần 64 và 60 GB." width="680" loading="lazy">
<figcaption>Hình 3. Bộ nhớ GPU đo được trong bốn bước huấn luyện đầu tiên của một mô hình Llama 1B tham số. Bước đầu tiên khác các bước sau (có các lần cấp phát khởi động, và chưa có trạng thái optimizer). Từ bước thứ hai, mẫu hình lặp lại: tham số (xanh mòng két) và trạng thái optimizer (hồng) không đổi; activation (tím nhạt) đạt đỉnh ở cuối forward pass rồi giảm dần qua backward pass, trong khi gradient (cam) tích lũy dần; sau đó bước optimizer chạy. Đỉnh bộ nhớ do activation quyết định, chứ không phải 16 byte cho mỗi tham số.
<span class="nb-credit">Nguồn: Tazi et al. (2025), <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">The Ultra-Scale Playbook: Training LLMs on GPU Clusters</a>, "Memory usage in transformers". Apache-2.0.</span></figcaption>
</figure>

## Tính tay cho mô hình 7B {#a-7b-model-by-hand}
Lấy một mô hình cỡ 7B với $$d = 4096$$, $$L = 32$$, $$32$$ head kích thước $$d_{\text{head}} = 128$$, và bộ từ vựng $$V = 32{,}000$$.

1. **Tham số.** $$12 \cdot 4096^2 \cdot 32 = 6{,}442{,}450{,}944 \approx 6.4$$B trong các lớp, cộng $$32{,}000 \cdot 4096 \approx 0.13$$B cho embedding đầu vào (thêm 0.13B nữa nếu lớp output tách riêng): khoảng 6.6–6.7B. Dưới đây ta làm tròn thành $$N = 7 \times 10^9$$.
2. **Trọng số.** Ở bf16: $$7 \times 10^9 \times 2 \text{ B} = 14$$ GB. Trạng thái huấn luyện: $$7 \times 10^9 \times 16 \text{ B} = 112$$ GB, đã vượt quá một A100 80GB, nên phải chia nhỏ trạng thái optimizer ([[ZeRO and FSDP|ZeRO]]) hoặc chia mô hình ([[Tensor and Pipeline Parallelism|song song mô hình]]).
3. **Lượng tính toán khi huấn luyện** trên $$D = 2 \times 10^{12}$$ token: $$6 \cdot 7 \times 10^9 \cdot 2 \times 10^{12} = 8.4 \times 10^{22}$$ FLOPs. A100 đạt đỉnh khoảng 312 TFLOP/s với bf16 dày (dense); ở 40% MFU, con số đó là khoảng $$1.25 \times 10^{14}$$ FLOP/s, nên lần chạy cần khoảng $$6.7 \times 10^8$$ GPU-giây $$\approx 7{,}800$$ GPU-ngày, tức khoảng 7.6 ngày trên 1024 GPU A100.
4. **Phần attention thêm vào** ở $$n_{\text{ctx}} = 4096$$: $$4 \cdot 32 \cdot 4096 \cdot 4096 \approx 2.1 \times 10^9$$ FLOPs thêm cho mỗi token, so với $$2N \approx 1.4 \times 10^{10}$$: nhiều hơn khoảng 15%.
5. **Activation** cho một chuỗi 4096 token ($$b = 1$$): $$34 \cdot 4096 \cdot 4096 \cdot 32 \approx 18$$ GB, cộng $$5 \cdot 32 \cdot 4096^2 \cdot 32 \approx 86$$ GB nếu mọi lớp đều lưu điểm attention và có dropout (khoảng 34 GB nếu không có). Con số thứ hai này là lý do [[FlashAttention]] không bao giờ tạo ra ma trận điểm đầy đủ trong bộ nhớ.
6. **Sinh văn bản.** Khi mô hình viết văn bản, bộ nhớ và việc đọc trọng số quan trọng hơn FLOPs:
   - *Bộ nhớ.* KV cache tốn $$2 \cdot 32 \cdot 32 \cdot 128 \cdot 2 = 524{,}288$$ byte $$= 0.5$$ MiB cho mỗi token, nên cần 2 GiB cho ngữ cảnh 4096 token (32 GiB cho batch 16).
   - *Đọc trọng số.* Mỗi bước decode, tức mỗi lần sinh một token, phải đọc toàn bộ 14 GB trọng số khi batch size là 1. Với băng thông HBM khoảng 2 TB/s (A100 80GB), riêng việc đó đã mất khoảng 7 ms, tức nhiều nhất ~140 token/s, dù GPU có bao nhiêu FLOP/s đi nữa.
   - *Theo ngôn ngữ của [[Arithmetic Intensity and the Roofline Model|mô hình roofline]]:* decode chỉ làm khoảng 2 FLOPs cho mỗi trọng số 2 byte được đọc ($$I \approx 1$$), thấp hơn ridge point rất nhiều, trong khi các phép nhân ma trận khi huấn luyện dùng lại mỗi trọng số cho hàng nghìn token và nằm trên phần trần tính toán (compute roof).

<figure class="nb-fig">
<div class="nb-widget" data-widget="kv-cache" data-config='{"layers":32,"kv_heads":32,"head_dim":128,"context":4096,"batch":16,"bytes":2,"gpu_gb":80}'></div>
<figcaption>Thử xem: mô hình 7B ở bước 6, phục vụ một batch 16 request, mỗi request 4096 token: 0.5 MiB cho mỗi token, 32 GiB cache cộng thêm 14 GB trọng số. Giảm số KV head từ 32 xuống 8 (grouped-query attention) hoặc số byte từ 2 xuống 1 (cache fp8) và xem vừa thêm được bao nhiêu request hay token trong 80 GB.</figcaption>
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

Tỉ lệ là $$n_{\text{ctx}} / (6d) = 32{,}768 / 24{,}576 \approx 1.33$$: attention giờ tốn hơn tất cả các phép nhân ma trận với tham số cộng lại một phần ba, nên mỗi bước tốn hơn gấp đôi ước lượng $$2N$$. Khi vượt quá $$n_{\text{ctx}} \approx 6d$$, quy tắc $$6ND$$ ước lượng thấp đi rất nhiều ([FLOPs của attention](#attention-flops)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Huấn luyện một mô hình 13B trên $$10^{12}$$ token mất bao lâu trên 512 H100 (989 TFLOP/s bf16 dense) với MFU 40%?</summary>

$$6 \cdot 1.3 \times 10^{10} \cdot 10^{12} = 7.8 \times 10^{22}$$ FLOPs. Cả cụm cho $$512 \times 0.4 \times 989 \times 10^{12} \approx 2.0 \times 10^{17}$$ FLOP/s, nên lần chạy mất khoảng $$3.9 \times 10^5$$ s, tức chừng 4.5 ngày.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">ZeRO-3 trên 8 GPU giảm 112 GB trạng thái huấn luyện của mô hình 7B xuống còn 14 GB mỗi GPU. Một micro-batch gồm 4 chuỗi 4096 token trên mỗi GPU có vừa 80 GB không, khi đã dùng FlashAttention?</summary>

Không. Mỗi chuỗi lưu khoảng $$34\,sbd \cdot L \approx 18$$ GB activation, nên bốn chuỗi cần khoảng 73 GB, cộng 14 GB trạng thái là khoảng 87 GB. Hãy dùng ít chuỗi hơn trong mỗi micro-batch kèm gradient accumulation, hoặc dùng activation checkpointing ([Bộ nhớ activation](#activation-memory)).

</details>

## Tìm hiểu thêm {#learn-more}
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): bài giảng về kiểm kê tài nguyên (đếm FLOPs và bộ nhớ khi huấn luyện).
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): chương về toán của Transformer (đếm tham số, FLOPs và bộ nhớ) và chương về suy luận.
- [kipply, Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/): kích thước KV cache, decode bị giới hạn bởi bộ nhớ so với bởi tính toán, kèm các ví dụ tính bằng số cụ thể.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): phần về mức sử dụng bộ nhớ khi huấn luyện (trọng số, gradient, trạng thái optimizer, activation).
