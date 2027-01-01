---
title: Reimplementing a Paper
subtitle: "Tự viết lại phương pháp trong một bài báo"
updated: 2027-01-01
order: 4
tags: [research-craft, reproducibility, implementation]
aliases: [Replicating a Paper, Paper Replication]
---
> **Vì sao quan trọng?** Tự dựng lại một phương pháp đã công bố là cách chắc chắn nhất để hiểu nó, và thường cũng là bước đầu của một dự án mới: ý tưởng của bạn chỉ đáng tin bằng baseline mà bạn đem ra so. Đây cũng là chỗ ngốn hàng tuần trời, vì một bản cài đặt sai hiếm khi báo lỗi: nó vẫn huấn luyện, rồi dừng ở mức thấp hơn hai điểm. Bài này nói về cách làm theo một thứ tự giúp bạn dễ tìm ra hai điểm bị mất đó.

**Cần biết trước:** [[Reading Papers]] · [[Debugging Training]] · [[Experiments and Statistics]]<br>**Đọc tiếp:** [[Experiment Tracking and Reproducibility]] · [[Writing a Paper]] · [[Organizing a Research Project]]
{: .nb-path}

## Tỉ lệ thành công là bao nhiêu {#how-often-it-works}

Có hai việc khác nhau. Việc thứ nhất: bạn chạy lại code của tác giả và kiểm tra xem có ra đúng con số của họ không. Việc thứ hai: bạn tự viết code từ bài báo. Việc thứ hai khó hơn và kiểm tra được nhiều hơn: liệu phần *mô tả* phương pháp có đủ để đạt kết quả hay không.

[Raff (2019)](https://arxiv.org/abs/1909.06674) ghi lại những lần chính ông làm việc thứ hai với 255 bài báo, không xem code đã công bố. Ông thành công với 162 bài, tức 63.5%. Có ba điều đáng biết trước khi bạn chọn bài báo:

- **Bài báo dễ đọc là dấu hiệu dự báo mạnh nhất.** Cả 45 bài mà ông cài đặt được sau một lần đọc đều tái lập được. Trong 75 bài phải đọc từ sáu lần trở lên, chỉ có 14 bài.
- **Siêu tham số (hyperparameter) được ghi rõ thì dễ thành công hơn**, và nhiều bảng trên mỗi trang cũng vậy. Bảng cho bạn một con số chính xác để nhắm tới; đồ thị thì không.
- **Tác giả trả lời thì hay thành công.** Ông viết thư cho tác giả của 50 bài. Khi họ trả lời, ông thành công 22 trên 26 lần; khi họ không trả lời, 1 trên 24 lần. Đây là tương quan chứ không phải bằng chứng nhân quả: tác giả chịu trả lời có thể cũng là người viết bài rõ hơn.

Đây là ghi chép của một người, không phải quy luật. Thất bại là chuyện thường, nhưng hiếm khi do gian dối: những lý do Raff nhớ lại là ký hiệu mơ hồ, thiếu bước và thiếu những chi tiết "nhỏ".

## Chọn một con số {#choose-one-number}

"Tái lập bài báo" là mục tiêu quá mơ hồ nên không bao giờ xong. Hãy chọn **một con số trong một bảng**, và ghi lại mọi thứ xác định nó: tập dữ liệu và cách chia, kích thước mô hình, thước đo và số seed.

Hãy chọn thí nghiệm *rẻ nhất* mà vẫn kiểm tra được khẳng định chính của bài báo. Bài báo thường đưa mô hình lớn nhất lên đầu, nhưng cùng khẳng định đó hay xuất hiện ở một dòng nhỏ hơn trong bảng phụ lục. Nếu khẳng định là "A tốt hơn B" thì mục tiêu thật của bạn là hai con số và khoảng cách giữa chúng, nên bạn phải chạy cả B.

Sau đó kiểm tra ba điều trước khi viết code. Bạn có lấy được dữ liệu không? Bạn có đủ tiền để huấn luyện vài lần không? Có trọng số hoặc code đã công bố để làm chuẩn đối chiếu không? Với dự án đầu tiên, nên chọn bài báo mà cả ba câu trả lời đều là có.

## Biến bài báo thành bản đặc tả {#turn-the-paper-into-a-specification}

Đọc lại bài báo và liệt kê mọi quyết định mà code sẽ cần, từ làm sạch dữ liệu đến kiến trúc, optimizer, thời gian huấn luyện và cách đánh giá. Với mỗi mục, ghi giá trị và *bạn tìm thấy nó ở đâu*: phần chính, phụ lục, code, một bài báo được trích dẫn, hay **bạn tự đoán**.

Những chỗ tự đoán mới là phần đáng giá. Sau này kết quả sai, danh sách đó là nơi bạn xem đầu tiên.

GPT-2 là ví dụ tốt cho thấy danh sách này dài đến đâu. [Bài báo](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (Radford et al., 2019) mô tả kiến trúc và cho biết batch size là 512. Bài báo nói learning rate được chỉnh bằng tay nhưng không cho giá trị. Nó không nêu tên optimizer, không nói huấn luyện bao lâu, và dữ liệu huấn luyện chưa bao giờ được công bố. Khi Karpathy (2024) tái lập GPT-2 cỡ nhỏ nhất, ông lấy phần lớn thiết lập huấn luyện từ bài báo GPT-3, vì bài đó chi tiết hơn nhiều.

Bài báo cũng có những lỗi đơn thuần, nên hãy dùng số học để kiểm tra những gì kiểm tra được. Bài báo GPT-2 ghi mô hình nhỏ nhất có 117M tham số. Ta thử đếm từ kiến trúc, với độ rộng $$d = 768$$, 12 block, 50,257 token và 1,024 vị trí:

$$
\underbrace{50257\,d}_{38{,}597{,}376} + \underbrace{1024\,d}_{786{,}432} + 12 \times \underbrace{7{,}087{,}872}_{\text{one block}} + \underbrace{2d}_{1{,}536} = 124{,}439{,}808 .
$$

Bốn số hạng lần lượt là embedding của token, embedding của vị trí, 12 block và lớp layer norm cuối cùng. Tổng là 124M, không phải 117M. [Repository](https://github.com/openai/gpt-2) của tác giả xác nhận rằng các con số ban đầu "were wrong due to an error" (bị sai do nhầm lẫn). Ai tin vào bài báo sẽ đi tìm bug trong một đoạn code đúng.

## Làm theo thứ tự giúp cô lập lỗi {#work-in-an-order-that-isolates-mistakes}

Thứ tự tự nhiên là viết hết mọi thứ, huấn luyện, rồi so điểm cuối cùng. Đó cũng là thứ tự tệ nhất: nếu điểm thấp, nguyên nhân có thể nằm ở bất cứ đâu, và mỗi lần thử một phỏng đoán lại tốn cả một lượt huấn luyện. Thay vào đó, hãy leo từng bậc thang (Hình 1). Mỗi bậc chỉ thêm một thứ mới có thể sai, và bạn chỉ leo tiếp khi bậc hiện tại đã khớp.

<figure class="nb-fig">
<svg viewBox="0 0 680 262" width="680" role="img" aria-label="Năm bước vẽ như bậc thang, từ dưới lên: dữ liệu và thước đo, trọng số đã công bố, phần forward, một bước huấn luyện, huấn luyện đầy đủ. Bên cạnh mỗi bậc là loại lỗi mà nó làm lộ ra.">
<rect class="fm" x="10" y="196" width="380" height="40" rx="4"/>
<rect class="fm" x="10" y="150" width="380" height="40" rx="4"/>
<rect class="fm" x="10" y="104" width="380" height="40" rx="4"/>
<rect class="fm" x="10" y="58" width="380" height="40" rx="4"/>
<rect class="fm" x="10" y="12" width="380" height="40" rx="4"/>
<text class="t" x="22" y="221">1. Dữ liệu và thước đo</text><text class="ts" x="404" y="220">sai cách chia, làm sạch, công thức</text>
<text class="t" x="22" y="175">2. Đánh giá trọng số đã công bố</text><text class="ts" x="404" y="174">sai tiền xử lý hoặc cách chấm</text>
<text class="t" x="22" y="129">3. Phần forward, từng lớp một</text><text class="ts" x="404" y="128">sai kiến trúc hoặc trọng số</text>
<text class="t" x="22" y="83">4. Một bước huấn luyện</text><text class="ts" x="404" y="82">sai loss, gradient hoặc optimizer</text>
<text class="t" x="22" y="37">5. Huấn luyện đầy đủ, nhiều seed</text><text class="ts" x="404" y="36">sai lịch trình, thứ tự dữ liệu, may rủi</text>
<text class="ts" x="22" y="256">bắt đầu ở đây: vài phút mỗi lần thử; trên cùng: hàng giờ, hàng ngày</text>
</svg>
<figcaption>Hình 1. Thứ tự làm việc (sơ đồ). Leo từ dưới lên. Bên phải: những lỗi mà mỗi bậc làm lộ ra, với điều kiện các bậc bên dưới đã khớp. Nếu không có trọng số đã công bố, hãy bỏ qua bậc 2 và kiểm tra bậc 3 bằng bất cứ thứ gì bài báo có đưa ra.</figcaption>
</figure>

**Dữ liệu và thước đo trước tiên.** Đếm số mẫu trong mỗi phần dữ liệu, xem thử vài mẫu, và so với số liệu trong bài báo. Sau đó kiểm tra riêng thước đo, chưa cần đến mô hình của bạn.

**Đánh giá trọng số đã công bố.** Cho trọng số của tác giả chạy qua phần nạp dữ liệu *của bạn* và thước đo *của bạn*. Nếu không ra con số trong bài báo thì lỗi không nằm ở huấn luyện, và bạn biết điều đó chỉ sau vài phút.

Bước này bắt được nhiều lỗi hơn ta tưởng, vì "cùng một thước đo" thường không hề giống nhau. GPT-2 124M đạt 31.14% trên benchmark HellaSwag trong một chương trình đánh giá phổ biến, và 29.55% trong [script của Karpathy](https://github.com/karpathy/build-nanogpt/blob/master/hellaswag.py): cùng trọng số, cùng câu hỏi, chỉ khác cách đưa ra các lựa chọn. Thước đo cho ảnh cũng gặp chuyện này. FID, một điểm số phổ biến cho ảnh sinh ra, đáng lẽ phải gần 0 khi hai tập ảnh gần như giống hệt nhau. [Parmar et al. (2022)](https://arxiv.org/abs/2104.11222) so một tập ảnh chụp với chính những ảnh đó lưu dưới dạng JPEG chất lượng 75, và được FID khoảng 21. Mắt người nhìn thì hai tập ảnh như nhau.

Hai phần tiếp theo nói về các bậc phía trên.

## So sánh từng lớp một {#compare-layer-by-layer}

Nếu có mô hình tham chiếu, thì mô hình của bạn với cùng trọng số và cùng đầu vào phải cho cùng đầu ra. Đừng hài lòng với "loss trông na ná". Hãy so các giá trị bên trong sau mỗi lớp, bắt đầu từ đầu vào. Lớp đầu tiên không khớp chính là nơi có bug.

Các khóa học và thư viện cũng làm như vậy. Đồ án của môn CS224N ở Stanford cho sinh viên dựng GPT-2, rồi chạy một script so mô hình của họ với bản của Hugging Face. [Hướng dẫn thêm mô hình](https://huggingface.co/docs/transformers/add_new_model) của Hugging Face bảo người đóng góp kiểm tra embedding trước, rồi lần lượt từng lớp.

Dưới đây là một phép thử làm riêng cho bài này, trên GPT-2 124M với trọng số đã công bố và khoảng 4,000 token của *Moby-Dick*. Phần forward được viết từ đầu và đối chiếu với đầu ra trong bài test của chính Hugging Face. Sau đó ta cài vào bốn lỗi, mỗi lần một lỗi:

| Phiên bản | Loss trên đoạn văn | Dự đoán hàng đầu trùng với mô hình đúng |
|---|---|---|
| đúng | 4.0864 | 100% |
| GELU chính xác thay cho công thức xấp xỉ mà GPT-2 dùng | 4.0864 | 99.9% |
| hằng số của layer norm là $$10^{-3}$$ thay vì $$10^{-5}$$ | 4.0845 | 99.2% |
| một ma trận $$768 \times 768$$ bị chuyển vị, ở block 6 | 4.2994 | 71.6% |
| thiếu causal mask ở block 6 | 3.9072 | 52.8% |

Hãy nhìn cột loss. Lỗi thứ nhất không lộ ra chút nào. Lỗi thứ hai làm loss *tốt lên* một chút. Thiếu mask là bug nặng, cho mô hình nhìn thấy những từ mà nó phải dự đoán, vậy mà loss tốt lên rõ rệt. Một giá trị loss trông hợp lý chứng minh được rất ít.

Hình 2 so ba trong số các lỗi này theo từng lớp, và giờ lỗi nào cũng lộ rõ.

<figure class="nb-fig">
<svg viewBox="0 0 680 330" width="680" role="img" aria-label="Đồ thị đường của sai số tương đối theo thang log tại 14 điểm trong GPT-2, từ embedding qua 12 block đến logit. Code đúng ở 32 bit nằm quanh một phần triệu. GELU sai nằm quanh một phần nghìn từ block 1. Hằng số layer norm sai nằm quanh một phần trăm từ block 1. Ma trận bị chuyển vị không có sai số cho tới block 6 rồi nhảy lên khoảng 0.3.">
<line class="grid" x1="62" y1="262.0" x2="491" y2="262.0"/><text class="ts" x="56" y="266.0" text-anchor="end">10<tspan dy="-4" font-size="8">−8</tspan></text>
<line class="grid" x1="62" y1="204.0" x2="491" y2="204.0"/><text class="ts" x="56" y="208.0" text-anchor="end">10<tspan dy="-4" font-size="8">−6</tspan></text>
<line class="grid" x1="62" y1="146.0" x2="491" y2="146.0"/><text class="ts" x="56" y="150.0" text-anchor="end">10<tspan dy="-4" font-size="8">−4</tspan></text>
<line class="grid" x1="62" y1="88.0" x2="491" y2="88.0"/><text class="ts" x="56" y="92.0" text-anchor="end">10<tspan dy="-4" font-size="8">−2</tspan></text>
<line class="grid" x1="62" y1="30.0" x2="491" y2="30.0"/><text class="ts" x="56" y="34.0" text-anchor="end">10<tspan dy="-4" font-size="8">0</tspan></text>
<line class="ax" x1="62" y1="262" x2="491" y2="262"/><line class="ax" x1="62" y1="262" x2="62" y2="24"/>
<text class="ts tc" x="62" y="278">emb</text>
<text class="ts tc" x="95" y="278">1</text>
<text class="ts tc" x="128" y="278">2</text>
<text class="ts tc" x="161" y="278">3</text>
<text class="ts tc" x="194" y="278">4</text>
<text class="ts tc" x="227" y="278">5</text>
<text class="ts tc" x="260" y="278">6</text>
<text class="ts tc" x="293" y="278">7</text>
<text class="ts tc" x="326" y="278">8</text>
<text class="ts tc" x="359" y="278">9</text>
<text class="ts tc" x="392" y="278">10</text>
<text class="ts tc" x="425" y="278">11</text>
<text class="ts tc" x="458" y="278">12</text>
<text class="ts tc" x="491" y="278">logits</text>
<text class="t tc" x="276" y="300">sau block</text><text class="t" x="8" y="14">sai số tương đối</text>
<path class="cm thick dash" d="M62,250.1 L95,209.0 L128,210.6 L161,205.2 L194,201.5 L227,201.4 L260,200.9 L293,200.7 L326,200.6 L359,200.8 L392,201.3 L425,202.9 L458,208.4 L491,212.8"/>
<path class="c1 thick" d="M95,127.1 L128,125.2 L161,119.8 L194,118.2 L227,117.1 L260,116.1 L293,115.6 L326,115.3 L359,115.2 L392,115.4 L425,117.0 L458,122.5 L491,137.8"/>
<path class="c3 thick" d="M95,83.3 L128,86.8 L161,86.9 L194,87.2 L227,87.8 L260,88.4 L293,88.6 L326,89.4 L359,89.3 L392,90.3 L425,92.3 L458,92.1 L491,109.0"/>
<path class="c2 thick" d="M260,45.9 L293,45.7 L326,45.6 L359,45.7 L392,46.2 L425,48.0 L458,54.2 L491,70.7"/>
<line class="c2 thick" x1="503" y1="48" x2="521" y2="48"/><text class="t" x="527" y="52">ma trận chuyển vị</text><text class="ts" x="527" y="66">bắt đầu ở block 6</text>
<line class="c3 thick" x1="503" y1="98" x2="521" y2="98"/><text class="t" x="527" y="102">hằng số layer norm</text><text class="ts" x="527" y="116">sai ở mọi block</text>
<line class="c1 thick" x1="503" y1="144" x2="521" y2="144"/><text class="t" x="527" y="148">GELU chính xác</text><text class="ts" x="527" y="162">sai ở mọi block</text>
<line class="cm dash thick" x1="503" y1="211" x2="521" y2="211"/><text class="t" x="527" y="215">đúng, 32 bit</text><text class="ts" x="527" y="229">chỉ do làm tròn</text>
</svg>
<figcaption>Hình 2. Mỗi lỗi bắt đầu từ đâu (tính toán trên GPT-2 124M). Mỗi đường là độ lệch so với bản 64 bit đúng, chia cho độ lớn của các giá trị đúng (trung vị trên các từ). Code đúng nằm ở mức làm tròn. Hai hằng số sai lộ ra ngay từ block đầu tiên. Ma trận bị chuyển vị cho sai số đúng bằng 0 đến hết block 5, nên đường của nó bắt đầu ở block 6 và chỉ thẳng vào bug.</figcaption>
</figure>

Hình này cũng trả lời một câu hỏi hay gặp: khớp đến đâu là đủ? Code đúng cũng không bao giờ khớp tuyệt đối, vì máy tính làm tròn số ([[Floating-Point Numbers]]).

Đặt một giới hạn cố định cho độ lệch thì không ổn lắm, vì nó phụ thuộc vào độ lớn của các số. Hugging Face yêu cầu khớp trong khoảng 0.001, một mặc định hợp lý. Nhưng đầu ra của GPT-2 là những số cỡ 100, và ngay cả bản 32 bit đúng cũng lệch bản 64 bit tới 0.0017. Nó sẽ vượt giới hạn đó dù không có bug nào.

Vì vậy hãy chia độ lệch cho độ lớn của các giá trị. Đó là sai số *tương đối*: $$0.0017 / 100 = 0.000017$$, rất nhỏ. Trong Hình 2, việc làm tròn trong số học 32 bit gây sai số tương đối khoảng một phần triệu, còn các lỗi thật nằm cao hơn từ hàng trăm đến hàng trăm nghìn lần. Bạn không cần một ngưỡng chính xác. Hãy tìm **bước nhảy** giữa hai lớp.

Trong PyTorch, **hook** là một hàm bạn gắn vào một lớp và nó chạy mỗi khi lớp đó chạy. Ở đây mỗi hook lưu đầu ra của lớp nó gắn vào, nên một lần forward ghi lại được mọi giá trị bên trong. Sau đó script in ra sai số tương đối tại từng điểm:

```python
import torch

def record(model, names):
    out, modules = {}, dict(model.named_modules())
    for n in names:
        def hook(_module, _inputs, o, n=n):
            out[n] = (o[0] if isinstance(o, tuple) else o).detach().double().cpu()
        modules[n].register_forward_hook(hook)
    return out

ref.eval(); mine.eval()                    # switch dropout off in both
a = record(ref, ref_names)                 # the same points in both models, in order
b = record(mine, my_names)
with torch.no_grad():
    ref(ids); mine(ids)                    # exactly the same input

for r, m in zip(ref_names, my_names):
    assert a[r].shape == b[m].shape, (r, a[r].shape, b[m].shape)
    print(f"{r:40s} {(a[r] - b[m]).norm() / a[r].norm():.1e}")
```

Nếu không có mô hình tham chiếu, hãy so với bất cứ thứ gì bài báo có đưa ra: số tham số, kích thước tensor trong một hình, loss lúc bắt đầu huấn luyện, một ví dụ tính sẵn trong phụ lục.

### Những thủ phạm quen mặt {#the-usual-suspects}

Phần lớn sai khác đến từ những giá trị mặc định mà không ai nghĩ đến chuyện ghi lại:

| Chi tiết | Điều gì sai |
|---|---|
| Ma trận vuông | Trọng số bị chuyển vị vẫn nạp được, vì hình dạng không đổi. |
| Hằng số của layer norm | Mặc định của PyTorch là $$10^{-5}$$, của Keras là $$10^{-3}$$. |
| GELU | Có hai phiên bản; mặc định của PyTorch là bản chính xác, GPT-2 dùng bản xấp xỉ. |
| Momentum của batch norm | Số 0.1 của PyTorch là trọng số cho giá trị *mới*, số 0.99 của Keras là cho giá trị *cũ*. 0.1 của PyTorch ứng với 0.9 trong Keras. |
| Đổi kích thước ảnh | `interpolate` của PyTorch không làm mượt trước khi thu nhỏ trừ khi được yêu cầu, nên chi tiết nhỏ biến thành hoa văn giả. |

## Khớp một bước huấn luyện, rồi đến đường cong {#match-one-training-step-then-the-curve}

Khi phần forward đã khớp, hãy so **một bước huấn luyện**: đưa vào cùng trọng số và cùng batch, so gradient, rồi so trọng số sau khi cập nhật. Cách này kiểm tra cùng lúc loss, phần backward và optimizer, mà chỉ mất vài giây.

Optimizer đáng được chăm chút như vậy, vì hai optimizer có thể mang cùng tên mà hoạt động khác nhau. Lấy một trọng số $$w = 1$$ có gradient bằng 0, learning rate $$0.001$$ và weight decay $$0.1$$ (lực kéo làm trọng số co về 0). AdamW áp dụng lực kéo này trực tiếp:

$$
\Delta w = 0.001 \times 0.1 \times 1 = 0.0001 .
$$

Công thức cũ hơn, Adam với hàm phạt L2, trước hết cộng $$0.1 \times w = 0.1$$ vào gradient. Sau đó Adam chia gradient cho độ lớn của chính nó, nên ở bước đầu tiên nó luôn thành 1, dù ban đầu là bao nhiêu:

$$
\Delta w = 0.001 \times \frac{0.1}{\sqrt{0.1^2}} = 0.001 .
$$

Cùng là "weight decay 0.1" mà kéo mạnh gấp mười lần. Một bài báo chỉ viết "Adam, weight decay 0.1" thì chưa cho bạn biết họ dùng loại nào.

Những chi tiết khác cần để ý là warmup của learning rate, cắt gradient (gradient clipping), tham số nào không chịu weight decay, điểm số có tính từ trung bình trượt của trọng số (EMA) hay không, và batch size là cho mỗi GPU hay tổng cộng.

Với lượt chạy đầy đủ, hãy so **đường cong, không chỉ con số cuối**. Goyal et al. (2017) huấn luyện cùng một mạng xử lý ảnh với nhiều batch size khác nhau. Khi lỗi cuối cùng bằng baseline, các đường cong huấn luyện nằm chồng lên nhau sau vài epoch đầu. Khi không bằng, khoảng hở có từ đầu đến cuối. Vì vậy nếu tác giả công bố log, hãy sớm vẽ chồng log của bạn lên. Nếu hai đường cong đã lệch nhau sau một phần mười thời gian huấn luyện, hãy dừng lại và tìm nguyên nhân.

Khi mỗi lượt chạy đều chậm, hãy nghĩ nhiều hơn giữa các lượt. Rahtz (2018) mất tám tháng cho một bài báo về học tăng cường, thay vì ba tháng như dự tính. Bước ngoặt của ông là thôi không chạy một lượt mới cho mỗi ý nghĩ, và ghi nhật ký xem mỗi lượt phải trả lời câu hỏi nào.

## Ví dụ: GPT-2 với kinh phí nhỏ {#example-gpt-2-on-a-small-budget}

Lần tái lập GPT-2 124M của Karpathy năm 2024 cho thấy gần hết các ý trên cùng một lúc. Việc huấn luyện mất khoảng 90 phút trên tám GPU A100, tốn khoảng 20 đô la.

- **Mục tiêu.** Dữ liệu gốc chưa bao giờ được công bố, nên không thể khớp loss huấn luyện ban đầu. Ông huấn luyện trên 10 tỉ token của một tập dữ liệu web công khai khác, và chọn điểm benchmark HellaSwag làm mục tiêu chính.
- **Chuẩn đối chiếu.** Ông nạp trọng số OpenAI đã công bố và chấm điểm *bằng cùng một script* với mô hình của mình.
- **Kết quả.** Mô hình của ông đạt 29.9%, bản gốc đạt 29.4%. (Con số 29.55% ở trên là cùng mô hình gốc đó, chấm bằng script của một dự án khác của ông; chỉ nên so các điểm chấm bằng cùng một script.)

Vậy có phải nó "tốt hơn GPT-2"? HellaSwag có 10,042 câu hỏi, nên một điểm số gần 30% có sai số chuẩn khoảng $$\sqrt{0.3 \times 0.7 / 10042} = 0.46$$ điểm. Khoảng cách 0.5 chỉ cỡ một sai số chuẩn. Kết luận trung thực là hai mô hình ngang nhau, và đó chính là điều một lần tái lập cần cho thấy.

Nếu chừng đó tính toán vẫn quá nhiều, hãy thu nhỏ thí nghiệm nhưng giữ nguyên *phép so sánh*. Dùng mô hình nhỏ hơn, một phần dữ liệu và ít bước hơn cho cả phương pháp lẫn baseline của nó, rồi xem phương pháp có còn thắng không. Cách này không xác nhận được con số trong bài báo, và có những hiệu ứng chỉ xuất hiện ở quy mô lớn, nhưng đó là bằng chứng rẻ và nó làm lộ bug.

## Khi nào thì đủ gần? {#when-is-it-close-enough}

Kết quả nào cũng có nhiễu, nên hãy so khoảng cách với mức nhiễu. [Wightman et al. (2021)](https://arxiv.org/abs/2110.00476) huấn luyện một mô hình ảnh với 100 seed khác nhau. Các giá trị accuracy có độ lệch chuẩn 0.10 điểm và nằm trong khoảng từ 79.50% đến 79.98%. Với độ phân tán đó, hai lượt chạy đơn của *cùng* một code thường lệch nhau khoảng $$0.10 \times \sqrt{2} = 0.14$$ điểm. Cách nhau 0.1 thì chẳng nói lên gì; cách nhau 1 điểm là khác biệt thật.

Nếu có giá trị trung bình và độ phân tán của bài báo, hãy tính cho đàng hoàng. Giả sử bài báo ghi lỗi 23.60 ± 0.12 qua 5 lượt chạy, còn 3 lượt của bạn có trung bình 23.85 với độ phân tán tương tự (số của bạn ở đây là bịa ra). Sai số chuẩn của hiệu là

$$
0.12 \times \sqrt{\tfrac{1}{5} + \tfrac{1}{3}} = 0.088 ,
$$

nên khoảng cách 0.25 gần bằng ba sai số chuẩn. Vẫn còn thứ gì đó khác nhau. [[Experiments and Statistics]] giải thích phép tính này.

Còn hai điều nữa cần cân nhắc:

- **Khẳng định lớn đến đâu.** Lệch 0.3 là vô hại nếu bài báo khẳng định cải thiện 5 điểm, và là chí mạng nếu họ khẳng định cải thiện 0.4.
- **Con số công bố gặp may.** Nếu tác giả báo cáo seed tốt nhất của họ, bạn nên lường trước là mình sẽ thấp hơn một chút.

Hãy quyết định *từ trước* thế nào là thành công và bạn sẽ bỏ ra bao nhiêu thời gian. Dừng khi đã nằm trong ngưỡng chấp nhận, hoặc khi hết kinh phí và thứ còn lại là một phỏng đoán mà chỉ tác giả mới trả lời được. Một khoảng cách chưa giải thích được nhưng ghi chép cẩn thận cũng là một kết quả.

## Agent viết code {#coding-agents}

AI agent giờ đã có thể chạy lại code vốn chạy được. Trên CORE-Bench, benchmark kiểm tra đúng việc đó, agent tốt nhất đạt 21% ở nhóm bài khó nhất vào năm 2024, và nay chính các tác giả benchmark nói rằng accuracy đã bão hòa (Nadgir et al., 2026).

Còn tái lập *kết quả* thì chưa giải quyết được. RECLAIM (Salunkhe et al., 2026) giao cho bốn agent khẳng định chính của 100 bài báo NeurIPS 2025. Agent tốt nhất ở từng nhóm tái lập được 38% số bài có đủ code, dữ liệu và trọng số, 27% khi phải tự huấn luyện mô hình, và chỉ 15% khi không có code. Giới hạn không nằm ở thời gian tính toán: các lần thất bại trung bình chỉ dùng 29% mức cho phép.

<figure class="nb-fig">
<img src="/assets/img/notebook/reimplementing-a-paper-agent-failures.png" alt="Các thanh xếp chồng cho kết quả của 400 lượt chạy agent theo loại bài báo. Khi có code, dữ liệu và trọng số, 30 trên 136 lượt tái lập được kết quả. Khi phải tự huấn luyện mô hình, 29 trên 132 lượt. Khi không có code, 13 trên 132 lượt, và nhóm lớn nhất, 38 lượt, cài đặt lại phương pháp nhưng không kiểm tra kết quả." width="680" loading="lazy">
<figcaption>Hình 3. Chuyện gì xảy ra trong 400 lần thử của AI agent. Bài nhóm "Run" có đủ code, dữ liệu và trọng số, nhóm "Retrain" không có trọng số, nhóm "Reimplement" không có code. Ở nhóm cuối, khối lớn nhất (đỏ, 38 trên 132) là "đã cài đặt lại nhưng không kiểm tra kết quả". Các nhãn này lấy từ một vòng chấm trước đó, nên ở đây tính 72 lượt tái lập được, còn lần kiểm tra cuối cùng là 70.
<span class="nb-credit">Nguồn: Salunkhe et al. (2026), <a href="https://arxiv.org/abs/2609.28850">RECLAIM: Can Agents Reproduce the Claims of Machine Learning Papers?</a>, Fig. 5. CC BY 4.0.</span></figcaption>
</figure>

Hình 3 cho thấy chúng thất bại ở đâu. Khi agent tự viết phương pháp, lỗi hay gặp nhất chính là lỗi mà bài này cảnh báo: viết hết mọi thứ mà không hề đối chiếu phần nào với số liệu trong bài báo. Agent cũng hay nói quá. Chúng báo thành công ở 128 lượt chạy; việc kiểm tra lại chỉ xác nhận tổng cộng 70 lần tái lập.

Vì vậy hãy dùng agent như một đồng nghiệp làm nhanh nhưng không nên tin lời nói suông. Mỗi lần chỉ giao một bậc thang, kèm một bài test phải vượt qua do chính bạn viết hoặc đã kiểm tra. Yêu cầu nó liệt kê những chỗ đã tự đoán. Đọc log đứng sau mỗi con số trước khi tin, và chắc chắn rằng nó không chỉ chép lại con số từ bài báo.

## Viết cho tác giả, và báo cáo cho tử tế {#write-to-the-authors-and-report-it-well}

**Hỏi một câu dễ trả lời.** "Code của anh không chạy" sẽ không ai trả lời. "Với trọng số anh công bố, tôi được 76.0 còn bài báo ghi 76.1, nhưng tôi tự huấn luyện thì chỉ đến 74.8. Weight decay trong Bảng 5 có áp dụng cho cả các bias không?" cho thấy bạn đã bỏ công tìm hiểu, và có thể trả lời bằng một dòng.

**Báo cáo việc bạn đã làm, không chỉ là có thành công hay không.** Ghi con số mục tiêu, con số của bạn kèm seed và độ phân tán, mọi chi tiết phải đoán, mọi thay đổi bạn đã làm, và lượng tính toán đã dùng. Nói rõ khẳng định nào đứng vững và khẳng định nào bạn chưa kiểm tra. Tránh viết "bài báo không tái lập được"; điều bạn biết là "chúng tôi không tái lập được trong những điều kiện này". Những báo cáo như vậy có thể được đăng: Machine Learning Reproducibility Challenge là [một track chính thức tại NeurIPS 2026](https://blog.neurips.cc/?p=1530).

**Kiểm tra giấy phép** trước khi chép code. Code công khai nhưng [không có giấy phép](https://choosealicense.com/no-permission/) thì nói chung bạn không được phép dùng, sửa hay chia sẻ.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Bản cài đặt của bạn thấp hơn bài báo 2 điểm. Tác giả có công bố trọng số. Bạn làm gì trước tiên, và mỗi kết quả cho bạn biết điều gì?</summary>

Đánh giá trọng số đã công bố bằng phần nạp dữ liệu và thước đo của bạn. Nếu chúng cũng thấp hơn 2 điểm, vấn đề nằm ở dữ liệu hoặc thước đo, còn phần huấn luyện có thể vẫn ổn. Nếu ra đúng con số của bài báo thì phần đánh giá đã đúng, và bạn leo tiếp: so phần forward từng lớp, rồi so một bước huấn luyện ([Làm theo thứ tự giúp cô lập lỗi](#work-in-an-order-that-isolates-mistakes)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Sau khi nạp trọng số tham chiếu, mô hình ngôn ngữ của bạn có loss thấp hơn bản tham chiếu trên cùng một đoạn văn. Đó có phải tin vui không?</summary>

Không. Cùng trọng số và cùng đầu vào thì loss phải bằng nhau, chỉ khác do làm tròn. Loss thấp hơn rõ rệt gợi ý rằng mô hình nhìn thấy thứ nó không được thấy, chẳng hạn những từ tiếp theo do thiếu causal mask. Trong phép thử ở trên, bug đó hạ loss từ 4.09 xuống 3.91 ([So sánh từng lớp một](#compare-layer-by-layer)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một bài báo ghi 81.2% từ một lượt chạy. Ba lượt của bạn cho 81.0, 80.9 và 81.1. Các lượt chạy của mô hình này thường có độ lệch chuẩn 0.15. Bạn đã tái lập được chưa?</summary>

Trung bình của bạn là 81.0, lệch 0.2. Sai số chuẩn của hiệu giữa một lượt chạy và trung bình của ba lượt là $$0.15 \times \sqrt{1 + 1/3} = 0.17$$, nên khoảng cách cỡ 1.2 sai số chuẩn: phù hợp với nhiễu. Nếu bài báo khẳng định hơn baseline 3 điểm thì đây là một lần tái lập tốt. Nếu họ chỉ khẳng định hơn 0.2 thì bạn chưa thể kết luận, mà cần chạy baseline và thêm seed ([Khi nào thì đủ gần?](#when-is-it-close-enough)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một agent viết code báo cáo: "Đã tái lập, 92.4%, khớp với bài báo." Bạn kiểm tra những gì?</summary>

Kiểm tra rằng con số đến từ một lượt chạy thật: tìm log, câu lệnh và các dự đoán đã lưu, rồi tính lại thước đo. Sau đó kiểm tra đó có đúng thí nghiệm cần làm không (tập dữ liệu, cách chia, kích thước mô hình), có dùng checkpoint đã công bố ở chỗ đáng lẽ phải tự huấn luyện không, và agent đã đoán những chi tiết nào ([Agent viết code](#coding-agents)).

</details>

## Tìm hiểu thêm {#learn-more}

- [Karpathy, Let's reproduce GPT-2 (124M)](https://youtu.be/l8pRSuU81PU) cùng [repository](https://github.com/karpathy/build-nanogpt): một lần tái lập trọn vẹn, dựng từng bước, mỗi bước một commit. [Bài viết về lượt chạy 90 phút](https://github.com/karpathy/llm.c/discussions/481) liệt kê mọi thiết lập và nguồn gốc của chúng.
- [Stanford CS336, Language Modeling from Scratch](https://cs336.stanford.edu): bài tập đầu tiên cho bạn viết từng phần của một mô hình ngôn ngữ và kiểm tra bằng các bài test có sẵn, kèm mẹo để làm trên laptop.
- [Stanford CS224N, Build GPT-2 project](https://web.stanford.edu/class/cs224n/project_w25/CS_224n__Default_Final_Project__Build_GPT_2.pdf): phiên bản nhỏ hơn của cùng bài tập, có phần so khớp mô hình và bài test cho optimizer.
- [Rahtz, Lessons Learned Reproducing a Deep Reinforcement Learning Paper](https://amid.fish/reproducing-deep-rl): nhật ký trung thực về thời gian, chi phí và những sai lầm.
- [Huang et al., The 37 Implementation Details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/): một thuật toán phổ biến giấu bao nhiêu chi tiết không được nói ra, mỗi chi tiết kèm liên kết tới code.
- [Goyal et al., Accurate, Large Minibatch SGD](https://arxiv.org/abs/1706.02677): mục 3 liệt kê những lỗi nhỏ trong huấn luyện phân tán khiến mô hình vẫn chạy nhưng kém đi.
- [Salunkhe et al., RECLAIM](https://arxiv.org/abs/2609.28850) và [Starace et al., PaperBench](https://arxiv.org/abs/2504.01848): AI agent tái lập bài báo giỏi đến đâu, khi có và không có code của tác giả. [Nadgir et al.](https://arxiv.org/abs/2606.26158) xem lại CORE-Bench sau khi accuracy đã bão hòa.
