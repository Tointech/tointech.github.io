---
title: FlashAttention
updated: 2027-01-02
order: 9
tags: [scaling, attention]
---
> **Vì sao quan trọng?** Với một chuỗi $$n$$ token, attention tiêu chuẩn ghi $$n \times n$$ điểm ra bộ nhớ chính của GPU (HBM) rồi đọc lại. Với chuỗi dài, việc đọc và ghi này tốn nhiều thời gian hơn cả phép tính, và chuỗi dài gấp đôi thì cần bộ nhớ gấp bốn. FlashAttention tính ra cùng một kết quả theo từng mảnh nhỏ (ô, tile) nằm gọn trong bộ nhớ nhanh trên chip (SRAM). Khi đó bộ nhớ phụ tăng theo $$n$$ thay vì $$n^2$$, và số byte đi qua HBM ít hơn khoảng mười lần. Đây là cách tính attention mặc định trong huấn luyện và suy luận hiện đại, và là một lý do khiến context dài trở nên khả thi.

**Cần biết trước:** [[Attention]] · [[Softmax]] · [[Numerical Stability]] · [[Memory Hierarchy and Bandwidth]] · [[Roofline Model]] · [[FLOPs and Memory of a Transformer]]<br>**Đọc tiếp:** [[KV Cache]]
{: .nb-path}

## Attention tiêu chuẩn tốn thời gian vào đâu {#where-standard-attention-spends-its-time}
Với $$n$$ token và kích thước head $$d$$, một head attention tính ([[Attention#Scaled dot-product attention|scaled dot-product attention]])

$$
S = \frac{QK^\top}{\sqrt{d}}, \qquad P = \mathrm{softmax}(S), \qquad O = PV .
$$

Các query $$Q$$, key $$K$$, value $$V$$ và đầu ra $$O$$ có kích thước $$n \times d$$, mỗi token một hàng. Các điểm $$S$$ và trọng số attention $$P$$ có kích thước $$n \times n$$, và softmax lấy theo từng hàng. Khi viết trong PyTorch thành ba phép toán, nó chạy thành (ít nhất) ba kernel (chương trình GPU). Mỗi kernel đọc đầu vào từ HBM và ghi kết quả trở lại đó:

1. đọc $$Q$$ và $$K$$, tính $$S$$, **ghi $$S$$** ($$n^2$$ con số);
2. **đọc $$S$$**, tính softmax theo hàng, **ghi $$P$$** ($$n^2$$);
3. **đọc $$P$$** và $$V$$, tính $$O$$, ghi $$O$$.

Đếm số byte với $$n = 4096$$, $$d = 128$$, một head, 2 byte mỗi số. Bốn lượt đọc/ghi ma trận $$n \times n$$ (in đậm ở trên) chuyển $$4 \cdot 2n^2 = 8n^2$$ byte, còn đọc $$Q, K, V$$ và ghi $$O$$ thêm $$4 \cdot 2nd = 8nd$$:

$$
8n^2 + 8nd = 134.2 + 4.2 \approx 138\ \text{MB}.
$$

Số FLOP nằm ở hai phép nhân ma trận (matmul), $$QK^\top$$ và $$PV$$, mỗi phép $$2n^2 d$$: tổng là $$2 \cdot 2n^2 d \approx 8.6 \times 10^9$$. Một A100 làm được tối đa khoảng 312 TFLOP/s ở bf16 và đọc khoảng 2.0 TB/s từ HBM. Vậy phép tính mất 28 µs, nhưng chuyển các byte mất 69 µs. Cường độ số học là $$8.6 \times 10^9 / 1.38 \times 10^8 \approx 62$$ FLOP mỗi byte. GPU cần khoảng $$312 / 2.0 = 156$$ (điểm gãy, ridge point, của [[Arithmetic Intensity and the Roofline Model|mô hình roofline]]) thì mới luôn có việc làm, nên attention **bị giới hạn bởi bộ nhớ (memory-bound)**: nó phải chờ bộ nhớ. Gần như toàn bộ số byte, 134 trong 138 MB, là của các ma trận $$n \times n$$, không phải của $$Q$$, $$K$$, $$V$$ và $$O$$. Các cài đặt thực tế còn chậm hơn, vì phép chia cho $$\sqrt{d}$$, mask và dropout mỗi thứ lại đọc và ghi một ma trận $$n \times n$$ thêm một lần.

<figure class="nb-fig">
<div class="nb-widget" data-widget="roofline" data-config='{"gpu":"a100","op":"attention","size":4096}'></div>
<figcaption>Thử xem: attention gồm ba kernel ở trên ("thông thường") cho một head (d = 128) ở độ dài chuỗi 4096 nằm trên sườn dốc, bên trái điểm gãy, nơi băng thông bộ nhớ quyết định tốc độ. Chuyển phép toán sang FlashAttention ở cùng độ dài: số FLOP vẫn vậy, nhưng vị trí trên đồ thị dời xa sang phải vì các điểm attention không bao giờ ra HBM. Sau đó thay đổi độ dài chuỗi: attention thông thường nằm trên sườn dốc ở mọi độ dài.</figcaption>
</figure>

Vấn đề thứ hai là lượng bộ nhớ. Khi huấn luyện, $$P$$ phải được giữ lại cho backward pass. Với $$a$$ head, độ dài chuỗi $$s$$ (ở trên gọi là $$n$$) và $$b$$ chuỗi, đó là $$2as^2b$$ byte mỗi lớp. Với một chuỗi 4096 token trong một mô hình 7B có 32 head, $$2 \cdot 32 \cdot 4096^2 \approx 1.07$$ GB mỗi lớp, tức khoảng 34 GB cho cả 32 lớp. Nếu dùng dropout trên trọng số attention thì phải giữ thêm mask (1 byte mỗi trọng số) và các trọng số sau dropout (2 byte), tức 5 byte thay vì 2: đó là số hạng $$5as^2b$$ của [[FLOPs and Memory of a Transformer#Activation memory|bộ nhớ activation]], khoảng 86 GB. Một GPU 80 GB không chứa nổi chừng đó. Khi chuỗi dài ra, GPU hết bộ nhớ từ rất lâu trước khi số FLOP của attention trở thành vấn đề.

Cách giải quyết là không bao giờ ghi $$S$$ hay $$P$$ ra HBM. Thay vào đó, một kernel làm cả ba bước: nó tính một mảnh của ma trận điểm trong SRAM, dùng ngay rồi bỏ đi. Có hai điều làm việc này khó. Thứ nhất, SRAM rất nhỏ, nên các điểm phải được tính theo từng ô nhỏ. Thứ hai, softmax của một hàng cần *cả* hàng (max và tổng của nó), nhưng một ô chỉ chứa một phần của hàng. Chia ô, ở mục tiếp theo, giải quyết điều thứ nhất; online softmax, ở mục sau đó, giải quyết điều thứ hai.

## Chia phép tính thành từng ô {#tiling-the-computation}
Cắt $$Q$$ thành các khối hàng gồm $$B_r$$ query, và $$K$$, $$V$$ thành các khối gồm $$B_c$$ key cùng value của chúng. Viết $$Q_i$$ cho khối thứ $$i$$ của $$Q$$ và $$K_j$$ cho khối thứ $$j$$ của $$K$$. Một thread block (một nhóm luồng GPU dùng chung SRAM) xử lý một khối $$Q$$:

1. nạp khối $$Q$$ ($$B_r \times d$$) vào SRAM;
2. lần lượt với từng khối $$K/V$$: nạp nó vào ($$2 \times B_c \times d$$), tính ô điểm $$B_r \times B_c$$ là $$S_{ij} = Q_i K_j^\top / \sqrt{d}$$ trong SRAM, dùng nó để cập nhật softmax và đầu ra đã gom được đến lúc đó (mục tiếp theo), rồi bỏ nó đi;
3. sau khối $$K/V$$ cuối cùng, chuẩn hóa các hàng đầu ra và ghi chúng ra HBM, kèm theo một con số cho mỗi hàng mà backward pass sẽ dùng (logarit của tổng softmax của hàng đó, gọi là log-sum-exp).

Các khối $$Q$$ khác nhau độc lập với nhau, nên 108 SM của A100 (các bộ xử lý riêng của nó, mỗi bộ có SRAM riêng) làm việc song song trên các khối, head và chuỗi khác nhau. Mọi thứ mà một thread block giữ phải vừa SRAM của một SM. Lấy $$d = 128$$, $$B_r = 128$$ và $$B_c = 64$$. Đầu vào ở bf16, 2 byte mỗi số; các điểm và các tổng đầu ra được giữ ở fp32, 4 byte, để việc cộng nhiều số hạng vẫn chính xác: khối $$Q$$ là $$128 \cdot 128 \cdot 2 = 32$$ KB, khối $$K$$ và $$V$$ là $$2 \cdot 64 \cdot 128 \cdot 2 = 32$$ KB, ô điểm fp32 là $$128 \cdot 64 \cdot 4 = 32$$ KB và bộ cộng dồn đầu ra fp32 là $$128 \cdot 128 \cdot 4 = 64$$ KB: tổng 160 KB, nằm trong 192 KB của một SM.

<figure class="nb-fig">
<img src="/assets/img/notebook/flashattention-tiling-speedup.svg" alt="Ba ô hình. Trái: một kim tự tháp bộ nhớ với GPU SRAM 19 TB/s và 20 MB ở đỉnh, GPU HBM 1.5 TB/s và 40 GB ở giữa, và CPU DRAM 12.8 GB/s và hơn 1 TB ở đáy. Giữa: sơ đồ chia ô, với các khối của K chuyển vị và V được chép vào SRAM ở vòng lặp ngoài, các khối của Q được chép vào ở vòng lặp trong, một khối QK chuyển vị được tính trên SRAM, và đầu ra được ghi ra HBM. Phải: biểu đồ cột thời gian attention trên GPT-2, khoảng 17 ms với PyTorch, chia thành matmul, dropout, softmax, mask và matmul, so với khoảng 2 ms cho một kernel FlashAttention đã gộp." width="680" loading="lazy">
<figcaption>Hình 1. Tổng quan về FlashAttention. Trái: các tầng bộ nhớ của A100, với SRAM trên chip nhanh hơn HBM hơn mười lần nhưng nhỏ hơn khoảng hai nghìn lần (A100 40GB). Giữa: cách chia ô; các khối Q, K và V được chép vào SRAM, một ô điểm được tính tại đó, và chỉ có đầu ra quay về HBM (bài báo gốc lặp qua các khối K/V ở vòng ngoài và các khối Q ở vòng trong; các phiên bản sau đổi chỗ hai vòng lặp như mô tả ở trên). Phải: thời gian attention của mô hình ngôn ngữ GPT-2 trong PyTorch, nơi dropout, softmax và mask, đều phải chờ bộ nhớ, chiếm phần lớn thời gian, so với một kernel làm hết mọi bước và nhanh hơn khoảng 7.6 lần.
<span class="nb-credit">Nguồn: Dao et al. (2022), <a href="https://arxiv.org/abs/2205.14135">FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness</a>, Fig. 1.</span></figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="flash-tiling" data-config='{"n":1024,"d":64,"block":128}'></div>
<figcaption>Thử xem: một head attention với N = 1024 và d = 64, tính theo từng ô. Nhấn nút Bước để nạp một khối K/V và điền một ô điểm cho khối Q hiện tại; ma trận N × N không bao giờ được ghi ra HBM. Thay đổi kích thước khối: khối lớn hơn thì K và V được đọc ít lần hơn, cho đến khi các ô không còn vừa bộ nhớ nhanh của SM.</figcaption>
</figure>

## Online softmax {#online-softmax}
Với một hàng query có các điểm $$s_1, \dots, s_n$$ và các vector value $$v_1, \dots, v_n$$, đầu ra của attention là trung bình của các value, với trọng số là softmax của các điểm:

$$
o = \frac{\sum_j e^{s_j - m} v_j}{\sum_j e^{s_j - m}}, \qquad m = \max_j s_j .
$$

Trừ đi max $$m$$ là cách quen thuộc để tránh tràn số ([[Numerical Stability#Softmax without overflow|dịch theo max]]). Nó không làm thay đổi gì, vì thừa số $$e^{-m}$$ có mặt ở cả tử lẫn mẫu. Cái khó là $$m$$ phụ thuộc vào cả $$n$$ điểm, trong khi kernel mỗi lúc chỉ thấy một khối của chúng.

**Làm gì khi max thay đổi.** Giả sử các điểm của một hàng đến theo hai khối, đầu tiên là 1 và 2, sau đó là 3 và 0. Sau khối đầu, điểm lớn nhất là 2, nên ta đã lưu tổng $$e^{1-2} + e^{2-2} = 1.3679$$. Rồi số 3 đến, và hóa ra đáng lẽ ta phải trừ 3 ngay từ đầu: $$e^{1-3} + e^{2-3} = 0.5032$$. Ta không cần đến các điểm cũ nữa để sửa. Mọi số hạng cũ đều lớn hơn mức đúng theo cùng một hệ số, nên một phép nhân là sửa được cả tổng: $$e^{2-3} \cdot 1.3679 = 0.5032$$.

Đó là **online softmax** ([[Numerical Stability#Online softmax|Numerical Stability]]). Nó giữ ba đại lượng cho mỗi hàng và hiệu chỉnh chúng khi max thay đổi ("seen" nghĩa là các điểm đã đến cho đến lúc đó):

- $$m$$: max của các điểm đã thấy cho đến giờ;
- $$\ell = \sum_{\text{seen}} e^{s_j - m}$$: mẫu số cho đến giờ;
- $$\tilde o = \sum_{\text{seen}} e^{s_j - m} v_j$$: tử số cho đến giờ.

Khi một khối mới $$\mathcal{B}$$ đến, với điểm lớn nhất là $$m_{\mathcal{B}}$$, các giá trị mới (có dấu phẩy trên) bằng các giá trị cũ đã hiệu chỉnh cộng với các số hạng của khối:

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

Vậy sau khối cuối cùng, $$\tilde o$$ và $$\ell$$ đúng bằng tử số và mẫu số của công thức ở trên, và $$o = \tilde o / \ell$$. Không có gì là xấp xỉ; khác biệt duy nhất so với attention tiêu chuẩn là thứ tự các phép cộng số dấu phẩy động. Vì $$m' \ge m$$, hệ số $$e^{m - m'}$$ không vượt quá 1, nên không có gì bị tràn số. Viết dưới dạng ma trận cho cả một khối, $$\sum_{j \in \mathcal{B}} e^{s_j - m'} v_j$$ là ô điểm đã lấy mũ nhân với khối $$V$$: một phép matmul nhỏ, thứ mà các Tensor Core của GPU làm rất nhanh.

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
- **đọc lại:** có $$n / B_r$$ khối $$Q$$, và mỗi khối cần toàn bộ $$K$$ và $$V$$ ($$2 \cdot 2nd = 4nd$$ byte), nên tổng cộng $$4n^2 d / B_r$$, trừ đi lần đầu đã tính ở trên.

Với $$B_r = 128$$, con số này là $$4 \cdot 4096^2 \cdot 128 / 128 \approx 67$$ MB *nếu lần nào cũng đọc từ HBM*. Nhưng đó là những lần đọc lặp lại cùng $$K$$ và $$V$$, mà với một head chỉ chiếm $$2 \cdot 2nd = 2.1$$ MB, nên chúng vừa cache L2 40 MB, bộ nhớ trên chip mà mọi SM dùng chung, và phần lớn số lần đọc được lấy từ đó. Trong thực tế, lưu lượng gần với mức bắt buộc 4.2 MB, ít hơn khoảng 30 lần so với 138 MB của phiên bản ba kernel. Cường độ số học tăng từ 62 lên tới $$8.6 \times 10^9 / 4.2 \times 10^6 \approx 2{,}000$$ FLOP mỗi byte, cao hơn nhiều so với mức 156 mà GPU cần. Bộ nhớ không còn kìm hãm phép tính nữa, và phép tính có thể chạy gần mức đỉnh của GPU.

Bài báo FlashAttention phát biểu kết quả tổng quát: với SRAM chứa được $$M$$ số, thuật toán chia ô cần $$\Theta(n^2 d^2 / M)$$ lần truy cập HBM, so với $$\Theta(nd + n^2)$$ của attention tiêu chuẩn. ($$\Theta$$ nghĩa là "tăng tỉ lệ với", bỏ qua các hệ số hằng.) Cận này suy ra từ phép đếm ở trên:

1. Một khối $$Q$$ chứa $$B_r \times d$$ số và phải vừa SRAM, nên $$B_r$$ lớn nhất có thể tỉ lệ với $$M / d$$.
2. Thế vào lượng đọc lại: $$n^2 d / B_r$$ trở thành $$n^2 d^2 / M$$.
3. So với $$n^2$$ của attention tiêu chuẩn. 192 KB của một SM chứa được khoảng 100,000 số 2 byte. Với $$d = 128$$ và $$M = 100{,}000$$, $$d^2 / M \approx 0.16$$; với $$d = 64$$ thì khoảng 0.04. Vậy với các kích thước head điển hình, phiên bản chia ô luôn chuyển ít byte hơn.

Thuật toán chia ô cũng không bao giờ lưu thứ gì có kích thước $$n^2$$ trong HBM. Bộ nhớ phụ chỉ là hai số $$m$$ và $$\ell$$ cho mỗi hàng, nên nó tăng theo $$n$$.

Hình 2 cho thấy số FLOP, lưu lượng và thời gian, đo trên A100. FlashAttention làm nhiều FLOP hơn attention tiêu chuẩn một chút (vì nó tính lại trong backward pass), nhưng đọc và ghi ít hơn khoảng 9 lần số byte và chạy nhanh hơn khoảng 6 lần. (Mức này thấp hơn con số 30 lần ở trên vì hai lý do. Mức tiết kiệm $$8n^2 / 8nd$$ vào khoảng $$n/d$$, ở đây là $$1024/64 = 16$$ thay vì $$4096/128 = 32$$. Và thứ tự vòng lặp trong bài báo phải đọc lại $$Q$$ cùng các đầu ra đang tính dở từ HBM với mỗi khối $$K/V$$.) Khối lớn hơn tiếp tục giảm lưu lượng HBM, gần như tỉ lệ nghịch với kích thước khối giống lượng đọc lại đã đếm ở trên, cho đến kích thước khối khoảng 256 thì thời gian chạy ngừng cải thiện: lưu lượng bộ nhớ không còn là thứ giới hạn kernel nữa.

<figure class="nb-fig">
<img src="/assets/img/notebook/flashattention-hbm-traffic.png" alt="Trái: một bảng so sánh attention tiêu chuẩn và FlashAttention: GFLOPs 66.6 so với 75.2, lượng đọc ghi HBM 40.3 GB so với 4.4 GB, thời gian chạy 41.7 ms so với 7.3 ms. Phải: một biểu đồ có tiêu đề Effect of Block Size, với kích thước khối 64, 128, 256 và 512 trên trục x; lượng truy cập HBM (xanh lá, trục trái) giảm từ khoảng 6.5 GB xuống khoảng 1 GB, và thời gian chạy forward pass (xanh dương, trục phải) giảm từ khoảng 8 ms xuống khoảng 3 ms ở kích thước khối 256 rồi đi ngang." width="640" loading="lazy">
<figcaption>Hình 2. Trái: forward pass cộng backward pass của attention cho GPT-2 medium (độ dài chuỗi 1024, kích thước head 64, 16 head, batch 64) trên A100. FlashAttention làm nhiều FLOP hơn nhưng chuyển ít byte hơn hẳn, và chính số byte quyết định thời gian chạy. Phải: forward pass của FlashAttention với cùng kích thước đó, theo kích thước khối. Ít lần truy cập HBM hơn nghĩa là kernel nhanh hơn, cho đến lúc một thứ khác ngoài lưu lượng bộ nhớ trở thành giới hạn.
<span class="nb-credit">Nguồn: Dao et al. (2022), <a href="https://arxiv.org/abs/2205.14135">FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness</a>, Fig. 2 (left and middle panels).</span></figcaption>
</figure>

## Tính lại trong backward pass {#recomputing-in-the-backward-pass}
Khi huấn luyện, backward pass cần các trọng số attention $$P$$, chính ma trận $$n \times n$$ mà forward pass đã không lưu. FlashAttention tính nó lần thứ hai, từng ô một. Mục này trước hết cho thấy $$P$$ cần ở đâu, rồi cách tính lại nó mà tốn ít công.

**Cần các trọng số này ở đâu.** Gọi loss là $$\mathcal{L}$$, và viết $$dO = \partial \mathcal{L} / \partial O$$ cho gradient của nó theo $$O$$, $$dP = \partial \mathcal{L} / \partial P$$, v.v. Backward pass nhận $$dO$$ và phải cho ra $$dQ$$, $$dK$$ và $$dV$$. Nó đi ngược qua ba bước của attention: đầu tiên là phép nhân $$PV$$, rồi softmax, rồi các điểm:

$$
dV = P^\top dO , \qquad dP = dO\, V^\top ,
$$

$$
dS_{ij} = P_{ij} \big( dP_{ij} - D_i \big), \qquad D_i = \sum_j P_{ij}\, dP_{ij} ,
$$

$$
dQ = \frac{dS\, K}{\sqrt{d}} , \qquad dK = \frac{dS^\top Q}{\sqrt{d}} .
$$

Ở đây $$i$$ là hàng và $$j$$ là cột. Dòng cho $$dS$$ là ma trận Jacobi của softmax $$\partial P_{ij} / \partial S_{ik} = P_{ij} (\mathbb{1}[j = k] - P_{ik})$$ áp dụng cho từng hàng, với $$\mathbb{1}[j = k]$$ bằng 1 nếu $$j = k$$ và bằng 0 nếu không:

$$
dS_{ik} = \sum_j dP_{ij}\, P_{ij} (\mathbb{1}[j = k] - P_{ik}) = P_{ik}\, dP_{ik} - P_{ik} \sum_j P_{ij}\, dP_{ij} = P_{ik} (dP_{ik} - D_i) .
$$

Hai dòng đầu dùng trực tiếp $$P$$, còn dòng thứ ba dùng $$dS$$, vốn được tính từ ma trận đó.

**Tính lại các trọng số.** $$Q$$ và $$K$$ đã nằm sẵn trong HBM, nên có thể tính lại từng ô điểm $$s_{ij}$$ (các phần tử của $$S$$). Muốn biến một điểm thành trọng số, ta chia $$e^{s_{ij}}$$ cho tổng các lũy thừa trên cả hàng. Forward pass đã lưu tổng đó thành một con số cho mỗi hàng, dưới dạng logarit $$L_i = m_i + \log \ell_i$$ (log-sum-exp; phải cộng $$m_i$$ vì max đã bị trừ khỏi mọi điểm trong $$\ell_i$$). Chia cho tổng cũng giống như trừ $$L_i$$ ở số mũ, nên lần này không cần max tích lũy:

$$
P_{ij} = e^{s_{ij} - L_i} .
$$

**Tổng trên một hàng.** Số hạng $$D_i$$ cộng cả một hàng, mà một ô riêng lẻ thì không chứa đủ hàng. Nhưng có thể tính nó mà không cần các ma trận $$n \times n$$. Công thức $$dP = dO\, V^\top$$ ở trên nói rằng $$dP_{ij} = dO_i \cdot v_j$$, tích vô hướng của hàng $$i$$ trong $$dO$$ với value $$j$$. Thế vào:

$$
D_i = \sum_j P_{ij}\, (dO_i \cdot v_j) = dO_i \cdot \sum_j P_{ij} v_j = dO_i \cdot o_i ,
$$

tức tích vô hướng của hai vector độ dài $$d$$, cả hai đều đã được lưu. Vì vậy backward pass, giống forward pass, cũng đi qua từng ô một, chỉ giữ các khối $$Q, K, V, dO$$ và các con số theo hàng trong SRAM.

**Nhiều FLOP hơn, ít thời gian hơn.** Forward pass làm 2 phép matmul kích thước $$n \times n \times d$$; backward pass tiêu chuẩn làm 4 phép ($$dV$$, $$dP$$, $$dQ$$, $$dK$$); tính lại $$S$$ thêm phép thứ năm. Tổng FLOP attention tăng từ 6 lên 7 phép matmul như vậy, tức thêm $$1/6 \approx 17\%$$. Nhưng thời gian vốn nằm ở lưu lượng bộ nhớ chứ không ở FLOP, nên thêm vài FLOP và bớt rất nhiều byte giúp nó nhanh hơn về tổng thể. [[Activation Checkpointing|Activation checkpointing]] cũng có ý tưởng này, tính lại thay vì lưu; ở đây việc đó diễn ra bên trong một kernel.

**Ít bộ nhớ hơn nhiều.** Cho backward pass, mỗi head giờ chỉ giữ một số cho mỗi hàng thay vì $$n$$ số. Với mô hình 7B ở 4096 token, các trọng số attention phải lưu từng là 34 GB (không có dropout), tức 1.1 GB mỗi lớp. Phần còn lại là một log-sum-exp 4 byte cho mỗi head trong 32 head và mỗi hàng trong 4096 hàng: $$32 \cdot 4096 \cdot 4$$ byte $$\approx 0.5$$ MB mỗi lớp.

## Trong thực tế {#in-practice}
- **Cùng một đầu ra.** Đầu ra bằng attention tiêu chuẩn, chỉ sai khác do làm tròn số dấu phẩy động, nên FlashAttention thay được các kernel tiêu chuẩn mà không cần sửa gì ở mô hình. Hàm `scaled_dot_product_attention` của PyTorch dùng một kernel kiểu này khi kích thước và định dạng số cho phép: FlashAttention-2, hoặc trên các GPU trung tâm dữ liệu thế hệ H100 và Blackwell là kernel tương tự trong cuDNN, thư viện của NVIDIA cho mạng nơ-ron. Nếu bạn truyền mask qua `attn_mask` thì không dùng được kernel FlashAttention. Vì vậy với mô hình causal, trong đó mỗi token chỉ attend tới chính nó và các token trước, hãy đặt `is_causal=True`. Muốn chắc kernel nào được chạy, bọc lời gọi trong `sdpa_kernel(SDPBackend.FLASH_ATTENTION)` của `torch.nn.attention`: nếu kernel đó không chạy được, PyTorch sẽ báo lý do rồi dừng.
- **Huấn luyện nhanh hơn.** Bài báo đo cả lần huấn luyện, không chỉ riêng attention. GPT-2 với chuỗi 1K token huấn luyện nhanh hơn khoảng 3 lần so với trong thư viện HuggingFace, và tới 1.7 lần so với trong Megatron-LM, một thư viện huấn luyện mà NVIDIA đã tối ưu sẵn. Context dài hơn cũng trở nên khả thi, vì bộ nhớ cho attention chỉ tăng tỉ lệ thuận với độ dài.
- **Causal mask giúp bỏ bớt việc.** Với causal mask, mọi điểm phía trên đường chéo của ma trận $$n \times n$$ đều là $$-\infty$$ và nhận trọng số 0. Các ô nằm hoàn toàn ở đó được bỏ qua, tiết kiệm khoảng một nửa số FLOP. Chỉ các ô nằm trên đường chéo mới còn cần mask.
- **FLOP vẫn tăng theo bình phương.** FlashAttention giải quyết vấn đề bộ nhớ, nhưng $$4n^2 d$$ FLOP vẫn còn đó. Ở context rất dài, chúng chiếm phần lớn thời gian của một bước ([[FLOPs and Memory of a Transformer#Attention FLOPs|FLOP của attention]]). Muốn tránh chúng, phải thay đổi chính attention, ví dụ để mỗi token chỉ attend tới một số token khác.
- **Các phiên bản sau** giữ nguyên thuật toán và dùng phần cứng tốt hơn. FlashAttention-2 sắp xếp lại các vòng lặp để công việc được chia tốt hơn giữa các thread block và, bên trong chúng, các warp (nhóm 32 luồng). FlashAttention-3 được viết cho thế hệ H100: nó vừa chép dữ liệu vừa tính toán cùng lúc, và có thể dùng định dạng 8 bit fp8 trên Tensor Core. [FlashAttention-4](https://arxiv.org/abs/2603.05451) (2026) được viết lại cho các GPU Blackwell như B200: Tensor Core của chúng nhanh gấp đôi của H100, nhưng băng thông của SRAM và các đơn vị tính hàm mũ cho softmax không tăng nhiều như vậy, nên giờ chính hai thứ đó giới hạn tốc độ.
- **Khi sinh văn bản thì khác.** Khi một mô hình đã huấn luyện viết văn bản, nó tạo ra từng token một (giải mã, decoding). Chỉ token mới nhất có query, và nó attend tới key và value của mọi token trước đó, vốn đã được lưu trong [[KV Cache]], chủ đề của bài tiếp theo. Khi đó các điểm chỉ là một hàng, không phải một ma trận $$n \times n$$, và thời gian nằm ở việc đọc cache. Các kernel cho trường hợp này chia các key cho nhiều thread block. Mỗi thread block tính $$m$$, $$\ell$$ và $$\tilde o$$ của riêng nó, rồi chúng được gộp lại bằng cùng phép hiệu chỉnh như trong online softmax.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Attention kiểu ngây thơ gồm ba kernel chạy một head với $$n = 16{,}384$$ và $$d = 128$$ ở bf16 trên A100. Nó di chuyển khoảng bao nhiêu byte, phần bộ nhớ và phần tính toán mất bao lâu, và cường độ số học là bao nhiêu?</summary>

$$8n^2 + 8nd \approx 2.15 + 0.02 \approx 2.16$$ GB, khoảng 1.1 ms ở 2.0 TB/s, so với $$4n^2 d \approx 1.4 \times 10^{11}$$ FLOP, khoảng 0.44 ms ở 312 TFLOP/s. Cường độ vào khoảng 64 FLOP mỗi byte, gần bằng mức 62 khi $$n = 4096$$: cả số FLOP lẫn số byte đều tăng theo $$n^2$$, nên cường độ tiến tới $$4n^2 d / 8n^2 = d/2 = 64$$. Dù chuỗi dài bao nhiêu, nó vẫn dưới mức 156 mà một A100 cần.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Backward pass cần cả ma trận $$P$$ kích thước $$n \times n$$ mà forward pass chưa từng lưu. FlashAttention giữ lại gì thay vào đó, và vì sao như vậy là đủ?</summary>

Một số cho mỗi hàng, log-sum-exp $$L_i = m_i + \log \ell_i$$. Có nó, từng trọng số được tính lại theo từng ô bằng $$P_{ij} = e^{s_{ij} - L_i}$$ từ $$Q$$ và $$K$$, vốn đã nằm sẵn trong HBM, còn số hạng theo hàng của gradient softmax là $$D_i = dO_i \cdot o_i$$, tích vô hướng của hai vector đã được lưu ([Backward pass](#recomputing-in-the-backward-pass)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đồng nghiệp nói FlashAttention nhanh hơn vì nó xấp xỉ attention với ít FLOP hơn. Câu đó sai ở đâu?</summary>

Nó không xấp xỉ, và cũng không làm ít FLOP hơn. Đầu ra vẫn như cũ, chỉ sai khác do làm tròn số dấu phẩy động, vì phép hiệu chỉnh trong online softmax là một đẳng thức chính xác. Và nó làm nhiều FLOP hơn chứ không ít hơn: khi huấn luyện, việc tính lại các điểm số nâng số FLOP của attention từ 6 lên 7 phép matmul. Nó nhanh hơn vì di chuyển ít byte qua HBM hơn rất nhiều, trong một bước vốn bị giới hạn bởi bộ nhớ.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với kích thước head $$d = 256$$, các ô $$B_r = 128$$, $$B_c = 64$$ có còn vừa 192 KB SRAM của một SM trên A100 không? Nếu không, bạn sẽ đổi gì?</summary>

Không: khối $$Q$$ chiếm $$128 \cdot 256 \cdot 2 = 64$$ KB, hai khối $$K$$ và $$V$$ chiếm $$2 \cdot 64 \cdot 256 \cdot 2 = 64$$ KB, ô điểm số fp32 chiếm 32 KB, và bộ tích lũy đầu ra fp32 chiếm $$128 \cdot 256 \cdot 4 = 128$$ KB, tổng cộng 288 KB. Giảm $$B_r$$ xuống 64 cho $$32 + 64 + 16 + 64 = 176$$ KB, vừa đủ, đổi lại phải đọc lại $$K$$ và $$V$$ nhiều lần hơn ([Chia phép tính thành từng ô](#tiling-the-computation)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình sinh văn bản cho một người dùng duy nhất, từng token một, với key và value của 32k token trước đó đã lưu trong KV cache. FlashAttention có tăng tốc việc này theo cùng cách nó tăng tốc huấn luyện không?</summary>

Không theo cùng cách. Khi decode, một query mới attend tới cache, nên không có ma trận điểm $$n \times n$$ nào cần giữ ngoài HBM; chi phí là đọc các key và value trong cache một lần. Các kernel cho decode thay vào đó chia các key cho nhiều thread block để dùng hết các SM, rồi gộp các kết quả từng phần bằng phép hiệu chỉnh của online softmax ([Trong thực tế](#in-practice)).

</details>

## Tìm hiểu thêm {#learn-more}
- [FlashAttention paper (Dao et al.)](https://arxiv.org/abs/2205.14135): phép đếm số lần đọc và ghi bộ nhớ (IO), thuật toán chia ô với online softmax (Algorithm 1), việc tính lại trong backward pass, và chứng minh cận cho số lần truy cập bộ nhớ.
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): vì sao băng thông bộ nhớ, chứ không phải FLOP, giới hạn phần lớn các phép toán, và vì sao gộp nhiều phép toán vào một kernel lại có ích.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): các bài giảng về GPU và kernel, nơi bạn tự cài đặt một kernel kiểu FlashAttention.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): các chương về toán của Transformer và về suy luận, cho thấy chi phí attention nằm ở đâu so với các phép matmul.
