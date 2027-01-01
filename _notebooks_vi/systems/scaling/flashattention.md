---
title: FlashAttention
updated: 2027-01-01
order: 9
tags: [scaling, attention]
---
> **Vì sao quan trọng?** Attention tiêu chuẩn ghi toàn bộ ma trận điểm $$n \times n$$ ra bộ nhớ GPU chậm rồi đọc lại, nên với chuỗi dài nó bị giới hạn bởi lưu lượng bộ nhớ chứ không phải bởi phép tính, và activation của nó tăng theo bình phương. FlashAttention tính ra đúng cùng một kết quả, nhưng theo từng ô (tile) nằm gọn trong SRAM nhanh trên chip, nhờ đó giảm bộ nhớ phụ từ $$O(n^2)$$ xuống $$O(n)$$ và giảm lưu lượng HBM đi một bậc độ lớn. Nó là kernel attention mặc định trong huấn luyện và suy luận hiện đại, và là lý do context dài trở nên khả thi.

**Cần biết trước:** [[Attention]] · [[Softmax]] · [[Numerical Stability]] · [[Memory Hierarchy and Bandwidth]] · [[Roofline Model]] · [[FLOPs and Memory of a Transformer]]<br>**Đọc tiếp:** [[KV Cache]]
{: .nb-path}

## Attention tiêu chuẩn tốn thời gian vào đâu {#where-standard-attention-spends-its-time}
Với $$n$$ token và kích thước head $$d$$, một head attention tính ([[Attention#Scaled dot-product attention|scaled dot-product attention]])

$$
S = \frac{QK^\top}{\sqrt{d}}, \qquad P = \mathrm{softmax}(S), \qquad O = PV ,
$$

với $$Q, K, V, O \in \mathbb{R}^{n \times d}$$ và $$S, P \in \mathbb{R}^{n \times n}$$, softmax lấy theo từng hàng. Khi viết trong PyTorch thành ba phép toán, nó chạy thành (ít nhất) ba kernel, và kernel nào cũng bắt đầu và kết thúc ở HBM:

1. đọc $$Q$$ và $$K$$, tính $$S$$, **ghi $$S$$** ($$n^2$$ con số);
2. **đọc $$S$$**, tính softmax theo hàng, **ghi $$P$$** ($$n^2$$);
3. **đọc $$P$$** và $$V$$, tính $$O$$, ghi $$O$$.

Đếm số byte với $$n = 4096$$, $$d = 128$$, một head, 2 byte mỗi số. Bốn lượt đọc/ghi ma trận $$n \times n$$ chuyển $$4 \cdot 2n^2 = 8n^2$$ byte, còn đọc $$Q, K, V$$ và ghi $$O$$ thêm $$4 \cdot 2nd = 8nd$$:

$$
8n^2 + 8nd = 134.2 + 4.2 \approx 138\ \text{MB}.
$$

Số FLOP là của hai phép matmul, $$2 \cdot 2n^2 d \approx 8.6 \times 10^9$$. Trên A100 (khoảng 312 TFLOP/s bf16, khoảng 2.0 TB/s HBM), đó là 28 µs tính toán so với 69 µs lưu lượng bộ nhớ. Cường độ số học là $$8.6 \times 10^9 / 1.38 \times 10^8 \approx 62$$ FLOP mỗi byte, thấp hơn nhiều so với điểm gãy (ridge point) khoảng 156: trên [[Arithmetic Intensity and the Roofline Model|mô hình roofline]], kernel này **bị giới hạn bởi bộ nhớ (memory-bound)**, và thủ phạm là các ma trận $$n \times n$$, không phải $$Q$$, $$K$$, $$V$$. Các cài đặt thực tế còn tệ hơn, vì phép chia tỉ lệ, mask và dropout mỗi thứ lại thêm một lượt đọc/ghi qua một ma trận $$n \times n$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="roofline" data-config='{"gpu":"a100","op":"attention","size":4096}'></div>
<figcaption>Thử xem: attention thông thường cho một head (d = 128) ở độ dài chuỗi 4096 nằm trên sườn băng thông, bên trái điểm gãy. Chuyển phép toán sang FlashAttention ở cùng độ dài: số FLOP y hệt, nhưng điểm nhảy xa sang phải vì các điểm attention không bao giờ chạm tới HBM. Sau đó thay đổi độ dài chuỗi: attention thông thường không bao giờ thoát khỏi sườn băng thông.</figcaption>
</figure>

Còn một vấn đề thứ hai: dung lượng. Khi huấn luyện, $$P$$ phải được giữ lại cho backward pass. Cộng qua mọi head, đó là $$2as^2b$$ byte mỗi lớp ($$a$$ head, độ dài chuỗi $$s$$, ở trên gọi là $$n$$, batch size $$b$$); cộng qua mọi lớp là khoảng 34 GB cho một chuỗi 4096 token của mô hình 7B. Nếu dùng dropout trên trọng số attention thì phải giữ thêm mask và bản sao sau dropout: đó là số hạng $$5as^2b$$ của [[FLOPs and Memory of a Transformer#Activation memory|bộ nhớ activation]], khoảng 86 GB. Bộ nhớ bậc hai, chứ không phải FLOP bậc hai, mới là thứ giới hạn độ dài context trước tiên.

Cách sửa là không bao giờ ghi $$S$$ hay $$P$$ ra HBM: gộp (fuse) ba bước thành một kernel duy nhất, giữ từng mảnh của ma trận điểm trong SRAM trên chip, dùng nó ngay rồi bỏ đi. Có hai trở ngại. Các điểm phải được tính theo từng ô đủ nhỏ để vừa SRAM, và softmax của một hàng cần *cả* hàng (max và tổng của nó) trước khi tạo được bất kỳ đầu ra nào. Online softmax gỡ bỏ trở ngại thứ hai.

## Chia phép tính thành từng ô {#tiling-the-computation}
Cắt $$Q$$ thành các khối hàng gồm $$B_r$$ query, và $$K$$, $$V$$ thành các khối gồm $$B_c$$ key. Một thread block xử lý một khối $$Q$$:

1. nạp khối $$Q$$ ($$B_r \times d$$) vào SRAM;
2. lần lượt với từng khối $$K/V$$: nạp nó vào ($$2 \times B_c \times d$$), tính ô điểm $$B_r \times B_c$$ là $$S_{ij} = Q_i K_j^\top / \sqrt{d}$$ trong SRAM, gộp nó vào softmax và đầu ra đang tích lũy (mục tiếp theo), rồi bỏ nó đi;
3. sau khối $$K/V$$ cuối cùng, chuẩn hóa các hàng đầu ra và ghi chúng ra HBM, kèm theo một con số cho mỗi hàng (log-sum-exp, dùng cho backward pass).

Các khối $$Q$$ khác nhau độc lập với nhau, nên 108 SM của A100 làm việc song song trên các khối, head và chuỗi khác nhau. Kích thước các khối phải vừa SRAM. Với $$d = 128$$, $$B_r = 128$$ và $$B_c = 64$$, tính theo byte: khối $$Q$$ là $$128 \cdot 128 \cdot 2 = 32$$ KB, khối $$K$$ và $$V$$ là $$2 \cdot 64 \cdot 128 \cdot 2 = 32$$ KB, ô điểm fp32 là $$128 \cdot 64 \cdot 4 = 32$$ KB và bộ cộng dồn đầu ra fp32 là $$128 \cdot 128 \cdot 4 = 64$$ KB: tổng 160 KB, nằm trong 192 KB của một SM.

<figure class="nb-fig">
<img src="/assets/img/notebook/flashattention-tiling-speedup.svg" alt="Ba ô hình. Trái: một kim tự tháp bộ nhớ với GPU SRAM 19 TB/s và 20 MB ở đỉnh, GPU HBM 1.5 TB/s và 40 GB ở giữa, và CPU DRAM 12.8 GB/s và hơn 1 TB ở đáy. Giữa: sơ đồ chia ô, với các khối của K chuyển vị và V được chép vào SRAM ở vòng lặp ngoài, các khối của Q được chép vào ở vòng lặp trong, một khối QK chuyển vị được tính trên SRAM, và đầu ra được ghi ra HBM. Phải: biểu đồ cột thời gian attention trên GPT-2, khoảng 17 ms với PyTorch, chia thành matmul, dropout, softmax, mask và matmul, so với khoảng 2 ms cho một kernel FlashAttention đã gộp." width="680" loading="lazy">
<figcaption>Hình 1. Tổng quan về FlashAttention. Trái: các tầng bộ nhớ của A100, với SRAM trên chip nhanh hơn HBM hơn mười lần nhưng nhỏ hơn khoảng hai nghìn lần (A100 40GB). Giữa: cách chia ô; các khối Q, K và V được chép vào SRAM, một ô điểm được tính tại đó, và chỉ có đầu ra quay về HBM (bài báo gốc lặp qua các khối K/V ở vòng ngoài và các khối Q ở vòng trong; các phiên bản sau đổi chỗ hai vòng lặp như mô tả ở trên). Phải: thời gian attention của GPT-2 trong PyTorch, nơi dropout, softmax và mask, đều bị giới hạn bởi bộ nhớ, chiếm phần lớn thời gian, so với một kernel đã gộp nhanh hơn khoảng 7.6 lần.
<span class="nb-credit">Nguồn: Dao et al. (2022), <a href="https://arxiv.org/abs/2205.14135">FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness</a>, Fig. 1.</span></figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="flash-tiling" data-config='{"n":1024,"d":64,"block":128}'></div>
<figcaption>Thử xem: một head attention với N = 1024 và d = 64, tính theo từng ô. Nhấn nút Bước để nạp một khối K/V và điền một ô điểm cho khối Q hiện tại; ma trận N × N không bao giờ được ghi ra HBM. Thay đổi kích thước khối: khối lớn hơn giảm số lần đọc lại K/V, cho đến khi các ô không còn vừa bộ nhớ nhanh của SM.</figcaption>
</figure>

## Online softmax {#online-softmax}
Với một hàng query có các điểm $$s_1, \dots, s_n$$ và các vector value $$v_1, \dots, v_n$$, attention cần tính

$$
o = \frac{\sum_j e^{s_j - m} v_j}{\sum_j e^{s_j - m}}, \qquad m = \max_j s_j ,
$$

trong đó trừ đi max là cách quen thuộc để tránh tràn số ([[Numerical Stability#Softmax without overflow|dịch theo max]]) và không làm thay đổi gì, vì nó triệt tiêu giữa tử và mẫu. Rắc rối là $$m$$ phụ thuộc vào cả $$n$$ điểm, mà các ô lại đến từng khối một.

**Làm gì khi max thay đổi.** Giả sử các điểm của một hàng đến theo hai khối, đầu tiên là 1 và 2, sau đó là 3 và 0. Sau khối đầu, điểm lớn nhất là 2, nên ta đã lưu tổng $$e^{1-2} + e^{2-2} = 1.3679$$. Rồi số 3 đến, và hóa ra đáng lẽ ta phải trừ 3 ngay từ đầu: $$e^{1-3} + e^{2-3} = 0.5032$$. Ta không cần đến các điểm cũ nữa để sửa. Mọi số hạng cũ đều lớn hơn mức đúng theo cùng một hệ số, nên một phép nhân là sửa được cả tổng: $$e^{2-3} \cdot 1.3679 = 0.5032$$.

Đó là **online softmax** ([[Numerical Stability#Online softmax|Numerical Stability]]). Nó giữ ba đại lượng tích lũy (running) cho mỗi hàng và hiệu chỉnh chúng khi max thay đổi:

- $$m$$: max của các điểm đã thấy cho đến giờ;
- $$\ell = \sum_{\text{seen}} e^{s_j - m}$$: mẫu số đã dịch cho đến giờ;
- $$\tilde o = \sum_{\text{seen}} e^{s_j - m} v_j$$: tử số đã dịch, chưa chuẩn hóa, cho đến giờ.

Khi một khối mới $$\mathcal{B}$$ đến với max của khối là $$m_{\mathcal{B}}$$:

$$
m' = \max(m, m_{\mathcal{B}}) ,
$$

$$
\ell' = e^{m - m'}\, \ell + \sum_{j \in \mathcal{B}} e^{s_j - m'} ,
$$

$$
\tilde o' = e^{m - m'}\, \tilde o + \sum_{j \in \mathcal{B}} e^{s_j - m'} v_j .
$$

**Vì sao phép hiệu chỉnh là chính xác.** Mọi số hạng cũ được tính theo max cũ. Nhân nó với $$e^{m - m'}$$ sẽ chuyển nó sang max mới:

$$
e^{m - m'} \sum_{\text{seen}} e^{s_j - m} v_j = \sum_{\text{seen}} e^{s_j - m + m - m'} v_j = \sum_{\text{seen}} e^{s_j - m'} v_j .
$$

Vậy sau khối cuối cùng, $$\tilde o$$ và $$\ell$$ đúng bằng tử số và mẫu số của công thức ở trên, và $$o = \tilde o / \ell$$. Không có gì là xấp xỉ; khác biệt duy nhất so với attention tiêu chuẩn là thứ tự các phép cộng số dấu phẩy động. Vì $$m' \ge m$$, hệ số $$e^{m - m'}$$ không vượt quá 1, nên không có gì bị tràn số. Viết dưới dạng ma trận cho cả một khối, $$\sum_{j \in \mathcal{B}} e^{s_j - m'} v_j$$ là ô điểm đã lấy mũ nhân với khối $$V$$: một phép matmul nhỏ trên Tensor Core.

### Tính tay một hàng chia làm hai khối {#one-row-in-two-blocks-by-hand}
Lấy một query với các điểm $$s = (1, 2 \mid 3, 0)$$ đối với bốn key, các value vô hướng $$v = (10, 20 \mid 30, 40)$$, chia thành hai khối, mỗi khối hai phần tử.

**Khối 1** (điểm 1, 2):

$$
m = 2, \qquad \ell = e^{-1} + e^{0} = 1.3679, \qquad \tilde o = 10\, e^{-1} + 20 = 23.679 .
$$

Nếu dừng ở đây, $$\tilde o / \ell = 17.31$$ sẽ là attention chỉ trên hai key đầu tiên.

**Khối 2** (điểm 3, 0): max mới là $$m' = 3$$, nên hệ số hiệu chỉnh là $$e^{2 - 3} = 0.3679$$:

$$
\ell' = 0.3679 \cdot 1.3679 + e^{0} + e^{-3} = 0.5032 + 1 + 0.0498 = 1.5530 ,
$$

$$
\tilde o' = 0.3679 \cdot 23.679 + 30 \cdot e^{0} + 40\, e^{-3} = 8.711 + 30 + 1.991 = 40.702 .
$$

**Kết quả:** $$o = 40.702 / 1.5530 = 26.209$$. Softmax thông thường của cả bốn điểm cho các trọng số $$(0.087, 0.237, 0.644, 0.032)$$ và $$0.087 \cdot 10 + 0.237 \cdot 20 + 0.644 \cdot 30 + 0.032 \cdot 40 = 26.209$$: đúng cùng một con số.

## Lưu lượng còn lại bao nhiêu {#how-much-traffic-is-left}
Đếm số byte HBM cho kernel chia ô, với một head ở bf16:

- **bắt buộc:** đọc $$Q$$, $$K$$, $$V$$ một lần và ghi $$O$$ một lần: $$8nd$$ byte, tức 4.2 MB với $$n = 4096$$, $$d = 128$$;
- **đọc lại:** mỗi khối $$Q$$ trong $$n / B_r$$ khối đều duyệt qua toàn bộ $$K$$ và $$V$$ ($$4nd$$ byte), nên tổng cộng $$4n^2 d / B_r$$, trừ đi lượt đầu đã tính ở trên.

Với $$B_r = 128$$, lượng đọc lại là $$4 \cdot 4096^2 \cdot 128 / 128 \approx 67$$ MB *nếu lần nào cũng đọc từ HBM*. Nhưng đó là những lần đọc lặp lại cùng $$K$$ và $$V$$, mà với một head chỉ chiếm $$2 \cdot 2nd = 2.1$$ MB, và cache L2 40 MB hứng được phần lớn số đó. Trong thực tế, lưu lượng gần với mức bắt buộc 4.2 MB, ít hơn khoảng 30 lần so với 138 MB của cách làm thông thường, và cường độ số học tăng từ 62 lên cao hơn hẳn điểm gãy. Cùng số FLOP đó giờ chạy gần trần tính toán.

Bài báo FlashAttention phát biểu kết quả tổng quát: với SRAM kích thước $$M$$, thuật toán chia ô cần $$\Theta(n^2 d^2 / M)$$ lần truy cập HBM, so với $$\Theta(nd + n^2)$$ của attention tiêu chuẩn. ($$\Theta$$ nghĩa là "tăng tỉ lệ với", bỏ qua các hệ số hằng.) Cận này suy ra từ phép đếm ở trên:

1. Một khối $$Q$$ chứa $$B_r \times d$$ số và phải vừa SRAM, nên $$B_r$$ lớn nhất có thể tỉ lệ với $$M / d$$.
2. Thế vào lượng đọc lại: $$n^2 d / B_r$$ trở thành $$n^2 d^2 / M$$.
3. So với $$n^2$$ của attention tiêu chuẩn. Với $$d = 128$$ và $$M$$ khoảng 100,000, $$d^2 / M \approx 0.16$$; với $$d = 64$$ thì khoảng 0.04. Vậy với các kích thước head điển hình, phiên bản chia ô luôn chuyển ít byte hơn.

Nó cũng không bao giờ lưu thứ gì có kích thước $$n^2$$. Bộ nhớ phụ chỉ là $$m$$ và $$\ell$$ cho mỗi hàng: $$O(n)$$.

Hình 2 cho thấy cả hai hiệu ứng, đo trên A100. FlashAttention làm nhiều FLOP hơn attention tiêu chuẩn một chút (vì nó tính lại trong backward pass), nhưng đọc và ghi ít hơn khoảng 9 lần số byte và chạy nhanh hơn khoảng 6 lần. (Mức này thấp hơn con số 30 lần ở trên, vì ở đây $$n/d$$ là 16 thay vì 32, và vì thứ tự vòng lặp trong bài báo phải đọc lại $$Q$$ cùng các đầu ra đang tính dở từ HBM với mỗi khối $$K/V$$.) Khối lớn hơn tiếp tục giảm lưu lượng HBM, gần như tỉ lệ nghịch với kích thước khối giống lượng đọc lại đã đếm ở trên, cho đến kích thước khối khoảng 256 thì thời gian chạy ngừng cải thiện: lưu lượng bộ nhớ không còn là thứ giới hạn kernel nữa.

<figure class="nb-fig">
<img src="/assets/img/notebook/flashattention-hbm-traffic.png" alt="Trái: một bảng so sánh attention tiêu chuẩn và FlashAttention: GFLOPs 66.6 so với 75.2, lượng đọc ghi HBM 40.3 GB so với 4.4 GB, thời gian chạy 41.7 ms so với 7.3 ms. Phải: một biểu đồ có tiêu đề Effect of Block Size, với kích thước khối 64, 128, 256 và 512 trên trục x; lượng truy cập HBM (xanh lá, trục trái) giảm từ khoảng 6.5 GB xuống khoảng 1 GB, và thời gian chạy forward pass (xanh dương, trục phải) giảm từ khoảng 8 ms xuống khoảng 3 ms ở kích thước khối 256 rồi đi ngang." width="640" loading="lazy">
<figcaption>Hình 2. Trái: forward pass cộng backward pass của attention cho GPT-2 medium (độ dài chuỗi 1024, kích thước head 64, 16 head, batch 64) trên A100. FlashAttention làm nhiều FLOP hơn nhưng chuyển ít byte hơn hẳn, và chính số byte quyết định thời gian chạy. Phải: forward pass của FlashAttention với cùng kích thước đó, theo kích thước khối. Ít lần truy cập HBM hơn nghĩa là kernel nhanh hơn, cho đến lúc một thứ khác ngoài lưu lượng bộ nhớ trở thành giới hạn.
<span class="nb-credit">Nguồn: Dao et al. (2022), <a href="https://arxiv.org/abs/2205.14135">FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness</a>, Fig. 2 (left and middle panels).</span></figcaption>
</figure>

## Tính lại trong backward pass {#recomputing-in-the-backward-pass}
Khi huấn luyện, backward pass cần các trọng số attention $$P$$, chính ma trận $$n \times n$$ mà forward pass đã cố tình không lưu. FlashAttention tính nó lần thứ hai, từng ô một. Mục này trước hết cho thấy $$P$$ cần ở đâu, rồi cách tính lại nó thật rẻ.

**Cần các trọng số này ở đâu.** Backward pass nhận $$dO = \partial L / \partial O$$ và phải cho ra gradient theo $$Q$$, $$K$$ và $$V$$. Các tên khác cũng theo mẫu này: $$dP = \partial L / \partial P$$, v.v. Nó đi ngược qua ba bước của attention: đầu tiên là phép nhân $$PV$$, rồi softmax, rồi các điểm:

$$
dV = P^\top dO , \qquad dP = dO\, V^\top ,
$$

$$
dS_{ij} = P_{ij} \big( dP_{ij} - D_i \big), \qquad D_i = \sum_j P_{ij}\, dP_{ij} ,
$$

$$
dQ = \frac{dS\, K}{\sqrt{d}} , \qquad dK = \frac{dS^\top Q}{\sqrt{d}} .
$$

Dòng $$dS$$ là ma trận Jacobi của softmax $$\partial P_{ij} / \partial S_{ik} = P_{ij} (\mathbb{1}[j = k] - P_{ik})$$ áp dụng cho từng hàng:

$$
dS_{ik} = \sum_j dP_{ij}\, P_{ij} (\mathbb{1}[j = k] - P_{ik}) = P_{ik}\, dP_{ik} - P_{ik} \sum_j P_{ij}\, dP_{ij} = P_{ik} (dP_{ik} - D_i) .
$$

Hai dòng đầu dùng trực tiếp $$P$$, còn dòng thứ ba dùng $$dS$$, vốn được tính từ ma trận đó.

**Tính lại các trọng số.** $$Q$$ và $$K$$ đã nằm sẵn trong HBM, nên có thể tính lại từng ô điểm $$s_{ij}$$. Muốn biến một điểm thành trọng số, ta chia $$e^{s_{ij}}$$ cho tổng các lũy thừa trên cả hàng. Forward pass đã lưu tổng đó thành một con số cho mỗi hàng, dưới dạng logarit $$L_i = m_i + \log \ell_i$$ (log-sum-exp). Chia cho tổng cũng giống như trừ $$L_i$$ ở số mũ, nên lần này không cần max tích lũy:

$$
P_{ij} = e^{s_{ij} - L_i} .
$$

**Tổng trên một hàng.** Số hạng $$D_i$$ cộng cả một hàng, mà một ô riêng lẻ thì không chứa đủ hàng. Nó có một dạng rẻ, tránh được các ma trận $$n \times n$$. Thế $$dP_{ij} = dO_i \cdot v_j$$ vào:

$$
D_i = \sum_j P_{ij}\, (dO_i \cdot v_j) = dO_i \cdot \sum_j P_{ij} v_j = dO_i \cdot o_i ,
$$

tức tích vô hướng của hai vector độ dài $$d$$, cả hai đều đã được lưu. Vì vậy backward pass, giống forward pass, cũng duyệt qua từng ô, chỉ giữ các khối $$Q, K, V, dO$$ và các con số theo hàng trong SRAM.

**Nhiều FLOP hơn, ít thời gian hơn.** Forward pass làm 2 phép matmul kích thước $$n \times n \times d$$; backward pass tiêu chuẩn làm 4 phép ($$dV$$, $$dP$$, $$dQ$$, $$dK$$); tính lại $$S$$ thêm phép thứ năm. Tổng FLOP attention tăng từ 6 lên 7 phép matmul như vậy, khoảng 17%. Nhưng bước này vốn bị giới hạn bởi bộ nhớ, nên đổi một ít FLOP lấy rất nhiều byte giúp nó nhanh hơn về tổng thể. Đây cũng là logic của [[Activation Checkpointing|activation checkpointing]], chỉ là áp dụng bên trong một kernel.

**Ít bộ nhớ hơn nhiều.** Bộ nhớ activation mỗi lớp giảm từ $$O(n^2)$$ mỗi head xuống $$O(n)$$. Với mô hình 7B ở 4096 token, 34 GB điểm attention đã lưu (không có dropout), tức 1.1 GB mỗi lớp, chỉ còn là $$32 \cdot 4096 \cdot 4$$ byte $$\approx 0.5$$ MB log-sum-exp mỗi lớp.

## Trong thực tế {#in-practice}
- **Chính xác, và thay thế trực tiếp được.** Đầu ra bằng attention tiêu chuẩn, chỉ sai khác do làm tròn số dấu phẩy động, nên FlashAttention đã thay thế kernel tiêu chuẩn mà không cần sửa gì ở mô hình. `scaled_dot_product_attention` của PyTorch tự chọn một kernel gộp kiểu này khi kích thước và kiểu dữ liệu cho phép: FlashAttention-2, hoặc trên các GPU trung tâm dữ liệu cỡ H100 và Blackwell là kernel tương tự trong cuDNN của NVIDIA. Truyền `attn_mask` tường minh thì không dùng được kernel FlashAttention, nên với mô hình causal hãy đặt `is_causal=True` thay vì đưa mask vào. Muốn chắc kernel nào được chạy, bọc lời gọi trong `sdpa_kernel(SDPBackend.FLASH_ATTENTION)` của `torch.nn.attention`: nếu kernel đó không chạy được, PyTorch sẽ báo lý do rồi dừng.
- **Huấn luyện nhanh hơn.** Bài báo ghi nhận mức tăng tốc end-to-end, ví dụ khoảng 3 lần cho GPT-2 ở độ dài chuỗi 1K so với bản của HuggingFace và tới 1.7 lần so với Megatron-LM vốn đã được tối ưu, và context khả thi dài hơn vì bộ nhớ chỉ tăng tuyến tính.
- **Causal mask giúp bỏ bớt việc.** Với causal mask, các ô nằm hoàn toàn phía trên đường chéo đều là $$-\infty$$ và được bỏ qua, giảm khoảng một nửa số FLOP; chỉ các ô nằm trên đường chéo mới cần mask tường minh.
- **FLOP vẫn tăng theo bình phương.** FlashAttention giải quyết vấn đề bộ nhớ, chứ không giải quyết phần tính toán $$O(n^2 d)$$. Ở context rất dài, các phép matmul attention chiếm phần lớn thời gian của một bước ([[FLOPs and Memory of a Transformer#Attention FLOPs|FLOP của attention]]), và cần những cách làm thay đổi chính kiểu attention.
- **Các phiên bản sau** giữ nguyên thuật toán và cải thiện cách ánh xạ lên phần cứng. FlashAttention-2 sắp xếp lại các vòng lặp để song song tốt hơn giữa các thread block và warp. FlashAttention-3 khai thác các đơn vị bất đồng bộ và Tensor Core fp8 của các GPU cỡ H100. [FlashAttention-4](https://arxiv.org/abs/2603.05451) (2026) được viết lại cho các GPU Blackwell như B200: Tensor Core của chúng nhanh gấp đôi, nhưng băng thông của bộ nhớ dùng chung trên chip (shared memory) và các đơn vị tính hàm mũ cho softmax không theo kịp, nên chính hai thứ đó trở thành điểm nghẽn mới.
- **Bước giải mã (decode) thì khác.** Khi suy luận, một query mới attend tới một [[KV Cache]] dài. Không có ma trận $$n \times n$$ nào cần tránh; chi phí nằm ở việc đọc cache, và các kernel cho trường hợp này chia các key cho nhiều thread block rồi gộp các kết quả từng phần bằng đúng quy tắc hiệu chỉnh tỉ lệ (rescaling) của online softmax.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Attention kiểu ngây thơ gồm ba kernel chạy một head với $$n = 16{,}384$$ và $$d = 128$$ ở bf16 trên A100. Nó di chuyển khoảng bao nhiêu byte, phần bộ nhớ và phần tính toán mất bao lâu, và cường độ số học là bao nhiêu?</summary>

$$8n^2 + 8nd \approx 2.15 + 0.02 \approx 2.16$$ GB, khoảng 1.1 ms ở 2.0 TB/s, so với $$4n^2 d \approx 1.4 \times 10^{11}$$ FLOP, khoảng 0.44 ms ở 312 TFLOP/s. Cường độ vào khoảng 64 FLOP mỗi byte, gần bằng mức 62 khi $$n = 4096$$: cả số FLOP lẫn số byte đều tăng theo $$n^2$$, nên cường độ tiến tới $$d/2$$, và chuỗi dài hơn không bao giờ đưa attention ngây thơ vượt qua điểm gãy.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Backward pass cần cả ma trận $$P$$ kích thước $$n \times n$$ mà forward pass chưa từng lưu. FlashAttention giữ lại gì thay vào đó, và vì sao như vậy là đủ?</summary>

Một số cho mỗi hàng, log-sum-exp $$L_i = m_i + \log \ell_i$$. Có nó, từng trọng số được tính lại theo từng ô bằng $$P_{ij} = e^{s_{ij} - L_i}$$ từ $$Q$$ và $$K$$, vốn đã nằm sẵn trong HBM, còn số hạng theo hàng của gradient softmax là $$D_i = dO_i \cdot o_i$$, tích vô hướng của hai vector đã được lưu ([Backward pass](#recomputing-in-the-backward-pass)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đồng nghiệp nói FlashAttention nhanh hơn vì nó xấp xỉ attention với ít FLOP hơn. Câu đó sai ở đâu?</summary>

Sai cả hai vế. Đầu ra là chính xác, chỉ khác do thứ tự cộng các số float, vì bước hiệu chỉnh tỉ lệ của online softmax là một đẳng thức chứ không phải phép xấp xỉ. Và nó làm nhiều FLOP hơn chứ không ít hơn: khi huấn luyện, việc tính lại các điểm số nâng số FLOP của attention từ 6 lên 7 phép matmul. Nó nhanh hơn vì di chuyển ít byte qua HBM hơn rất nhiều, trong một bước vốn bị giới hạn bởi bộ nhớ.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với kích thước head $$d = 256$$, các ô $$B_r = 128$$, $$B_c = 64$$ có còn vừa 192 KB SRAM của một SM trên A100 không? Nếu không, bạn sẽ đổi gì?</summary>

Không: khối $$Q$$ chiếm $$128 \cdot 256 \cdot 2 = 64$$ KB, hai khối $$K$$ và $$V$$ chiếm $$2 \cdot 64 \cdot 256 \cdot 2 = 64$$ KB, ô điểm số fp32 chiếm 32 KB, và bộ tích lũy đầu ra fp32 chiếm $$128 \cdot 256 \cdot 4 = 128$$ KB, tổng cộng 288 KB. Giảm $$B_r$$ xuống 64 cho $$32 + 64 + 16 + 64 = 176$$ KB, vừa đủ, đổi lại phải đọc lại $$K$$ và $$V$$ nhiều lần hơn ([Chia phép tính thành từng ô](#tiling-the-computation)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">FlashAttention có tăng tốc bước decode với batch size 1 trên một KV cache 32k token theo cùng cách nó tăng tốc huấn luyện không?</summary>

Không theo cùng cách. Khi decode, một query mới attend tới cache, nên không có ma trận điểm $$n \times n$$ nào cần giữ ngoài HBM; chi phí là đọc các key và value trong cache một lần. Các kernel cho decode thay vào đó chia các key cho nhiều thread block để dùng hết các SM, rồi gộp các kết quả từng phần bằng phép hiệu chỉnh tỉ lệ của online softmax ([Trong thực tế](#in-practice)).

</details>

## Tìm hiểu thêm {#learn-more}
- [FlashAttention paper (Dao et al.)](https://arxiv.org/abs/2205.14135): phân tích có tính đến IO, thuật toán chia ô với online softmax (Algorithm 1), việc tính lại trong backward pass, và định lý về độ phức tạp IO.
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): vì sao băng thông bộ nhớ, chứ không phải FLOP, giới hạn phần lớn các phép toán, và vì sao gộp kernel (kernel fusion) lại có ích.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): các bài giảng về GPU và kernel, nơi bạn tự cài đặt một kernel kiểu FlashAttention.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): các chương về toán của Transformer và về suy luận, cho thấy chi phí attention nằm ở đâu so với các phép matmul.
