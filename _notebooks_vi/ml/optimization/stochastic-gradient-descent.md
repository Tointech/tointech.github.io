---
title: Stochastic Gradient Descent
subtitle: "Gradient descent ngẫu nhiên"
updated: 2027-01-02
order: 3
tags: [optimization]
aliases: [SGD, Mini-batch]
---

> **Vì sao quan trọng?** Gradient chính xác của loss huấn luyện là trung bình trên *mọi* mẫu dữ liệu. Với một triệu mẫu, [[Gradient Descent]] phải duyệt qua tất cả rồi mới đi được một bước. Stochastic gradient descent (SGD, gradient descent ngẫu nhiên) thì ước lượng gradient từ một nhóm nhỏ các mẫu chọn ngẫu nhiên, gọi là **mini-batch**. Với 100 mẫu mỗi bước, nó đi được 10,000 bước với cùng lượng tính toán. Mỗi bước kém chính xác hơn, nhưng cộng lại thì chúng thường đi được xa hơn nhiều. Mạng nơ-ron gần như luôn được huấn luyện theo cách này.

**Cần biết trước:** [[Gradient Descent]] · [[Expectation and Variance]] · [[Loss Functions]] · [[Linear Regression]]<br>**Đọc tiếp:** [[Momentum and Adam]] · [[Neural Networks]] · [[Backpropagation]] · [[Data Parallelism]] · [[Debugging Training]] · [[Hyperparameter Tuning]] · [[PyTorch Essentials]]
{: .nb-path}

## Gradient là một trung bình, nên có thể lấy mẫu {#a-gradient-is-an-average-so-sample-it}

Giả sử bạn muốn ước lượng chiều cao trung bình của một quốc gia có 10 triệu dân. Bạn không cần đo tất cả mọi người. Đo 100 người chọn ngẫu nhiên cho một câu trả lời chỉ lệch một chút, với công sức ít hơn 100,000 lần. Gradient trên toàn bộ dữ liệu cũng là một trung bình, nên một nhóm mẫu ngẫu nhiên có thể ước lượng nó. Phần lớn loss huấn luyện là trung bình trên $$N$$ mẫu huấn luyện:

$$
L(\theta) = \frac{1}{N} \sum_{i=1}^{N} \ell_i(\theta), \qquad \nabla L(\theta) = \frac{1}{N} \sum_{i=1}^{N} \nabla \ell_i(\theta),
$$

trong đó $$\ell_i$$ là loss trên mẫu thứ $$i$$ và $$\theta$$ là toàn bộ tham số. Stochastic gradient descent (SGD) chọn ngẫu nhiên $$b$$ mẫu. Tập $$B$$ gồm các số thứ tự của chúng là mini-batch, và $$b$$ là **batch size**, thường từ 32 đến vài nghìn. Nó chỉ lấy trung bình gradient của các mẫu này rồi đi một bước gradient descent bình thường với kết quả đó ($$\eta$$ là learning rate):

$$
\hat g = \frac{1}{b} \sum_{i \in B} \nabla \ell_i(\theta), \qquad \theta \leftarrow \theta - \eta \, \hat g .
$$

Trong thực tế, các mẫu được xếp theo thứ tự ngẫu nhiên rồi cắt thành các mini-batch liên tiếp, để mỗi mẫu được dùng một lần. Một lượt duyệt hết dữ liệu như vậy gọi là một **epoch**, và ở epoch sau, thứ tự lại được xáo trộn. Việc xáo trộn là cần thiết. Nếu dữ liệu được sắp xếp sẵn, chẳng hạn toàn mèo trước rồi toàn chó sau, các mini-batch đầu chỉ có mèo và không đại diện cho dữ liệu. Trong phiên bản gốc của SGD, $$b$$ bằng 1. Ngày nay "SGD" gần như luôn có nghĩa là phiên bản dùng mini-batch.

Ước lượng này không chính xác tuyệt đối. Sai số của nó, thay đổi ngẫu nhiên từ bước này sang bước khác, gọi là **nhiễu** (noise). Vì vậy một bước chỉ đi gần đúng xuống dốc, và đường đi bị chao đảo. SGD vẫn hiệu quả nhờ hai điều mà hai phần tiếp theo giải thích: ước lượng đúng về mặt trung bình, và nhiễu của nó giảm khi $$b$$ tăng, và ta tính được giảm bao nhiêu.

Trong hình dưới đây, hai đường đi cùng số bước. Đường cam chỉ xem một mẫu mỗi bước, còn đường xanh dương xem cả 40, nên đường cam làm ít việc hơn 40 lần. Vậy nó mất gì?

<figure class="nb-fig">
<div class="nb-widget" data-widget="sgd" data-config='{"n":40,"lr":0.15,"batch":1,"steps":60,"play":true}'></div>
<figcaption>Hình 1. Khớp đường thẳng ŷ = w·x + b với 40 điểm (ở đây b là hệ số chặn của đường thẳng, không phải batch size). Đường xanh dương xem cả 40 điểm trước mỗi bước; đường cam chỉ xem một điểm ngẫu nhiên. Cả hai xuất phát từ cùng một chỗ, và chấm xanh lá là điểm cực tiểu. Bấm nút Đi từng bước, rồi thay đổi batch size và η. Bấm vào hình để chọn điểm xuất phát khác.</figcaption>
</figure>

Bạn thấy gì?

- Đường cam tới được vùng quanh điểm cực tiểu sau số bước gần bằng đường xanh dương.
- Sau đó nó không bao giờ đứng yên. Nó cứ nhảy quanh điểm cực tiểu, và loss của nó (bên phải) không giảm nữa.
- Với batch lớn hơn, các cú nhảy nhỏ hơn. Ở batch size 40, hai đường trùng nhau, vì cả hai đều dùng cả 40 điểm.
- Với η nhỏ hơn, các cú nhảy cũng nhỏ hơn, nhưng cần nhiều bước hơn để tới điểm cực tiểu.

## Vì sao gradient mini-batch không bị chệch {#why-the-mini-batch-gradient-is-unbiased}

Nếu mẫu nào cũng có khả năng được chọn như nhau, thì trung bình trên mọi lần chọn có thể xảy ra chính là trung bình trên dữ liệu, tức gradient đầy đủ. Vì vậy một bước riêng lẻ có thể chỉ sai hướng, nhưng xét trung bình thì các bước là đúng: $$\mathbb{E}[\hat g] = \nabla L(\theta)$$. Đó là ý nghĩa của **không chệch (unbiased)**.

Để thấy điều này, hãy rút ngẫu nhiên số thứ tự $$i$$ của một mẫu từ $$\{1, \dots, N\}$$. Mỗi số có xác suất $$1/N$$. Gradient kỳ vọng là tổng của mọi gradient có thể có nhân với xác suất của chúng ([[Expectation and Variance|kỳ vọng]]):

$$
\mathbb{E}\big[\nabla \ell_i(\theta)\big] = \sum_{i=1}^{N} \frac{1}{N}\, \nabla \ell_i(\theta) = \nabla L(\theta).
$$

Một mini-batch lấy trung bình $$b$$ lần rút như vậy; gọi các số thứ tự rút được là $$i_1, \dots, i_b$$. Kỳ vọng của một tổng bằng tổng các kỳ vọng, nên

$$
\mathbb{E}[\hat g] = \frac{1}{b}\sum_{j=1}^{b} \mathbb{E}\big[\nabla \ell_{i_j}(\theta)\big] = \frac{1}{b} \cdot b \cdot \nabla L(\theta) = \nabla L(\theta).
$$

Lập luận này không cần các lần rút độc lập với nhau. Chỉ cần mỗi lần rút, khi xét riêng lẻ, chọn mỗi mẫu với xác suất $$1/N$$. Vì thế kết quả vẫn đúng với một mini-batch không có mẫu nào xuất hiện hai lần, như khi xáo trộn theo epoch.

## Nhiễu thay đổi thế nào theo batch size {#how-the-noise-scales-with-batch-size}

Lấy trung bình làm giảm nhiễu: khi gradient của một mẫu quá lớn còn của mẫu khác quá nhỏ, các sai số bù trừ nhau một phần. Nhưng mỗi lần giảm thêm lại cần ngày càng nhiều mẫu. Giả sử gradient của một mẫu thường lệch khỏi gradient đầy đủ khoảng 8 (con số chọn cho ví dụ này). Khi đó trung bình của $$b$$ mẫu độc lập thường lệch khoảng $$8/\sqrt{b}$$:

| Batch size $$b$$ | Chi phí mỗi bước | Độ lệch điển hình |
|---|---|---|
| 1 | 1 | 8 |
| 4 | 4 | 4 |
| 16 | 16 | 2 |
| 64 | 64 | 1 |

Mỗi hàng tốn gấp bốn lần hàng phía trên mà chỉ giảm độ lệch đi một nửa.

**$$\sqrt{b}$$ từ đâu ra.** Gọi $$\sigma^2$$ là trung bình của bình phương khoảng cách giữa gradient của một mẫu và gradient đầy đủ, $$\sigma^2 = \frac{1}{N}\sum_i \lVert \nabla \ell_i(\theta) - \nabla L(\theta) \rVert^2$$. Đây là phương sai của gradient từng mẫu, cộng trên mọi tham số. Độ lệch điển hình của một mẫu là $$\sigma$$, ở trên bằng 8.

Rút $$b$$ mẫu độc lập, nên cùng một mẫu có thể được rút hai lần. Phương sai của tổng các số hạng độc lập bằng tổng các phương sai, tức là $$b\,\sigma^2$$. Chia tổng cho $$b$$ thì phương sai của nó bị chia cho $$b^2$$:

$$
\operatorname{Var}[\hat g] = \frac{1}{b^2} \sum_{j=1}^{b} \operatorname{Var}\big[\nabla \ell_{i_j}\big] = \frac{1}{b^2} \cdot b\, \sigma^2 = \frac{\sigma^2}{b}.
$$

Độ lệch điển hình là căn bậc hai của số này, $$\sigma/\sqrt{b}$$. Nếu không mẫu nào được rút hai lần, phương sai nhỏ hơn một chút, $$\frac{\sigma^2}{b} \cdot \frac{N - b}{N - 1}$$. Với $$b = N$$ nó bằng 0, đúng như mong đợi, vì khi đó mini-batch chứa toàn bộ dữ liệu.

Batch lớn hơn có đáng với chi phí của nó không? Điều đó tùy vào nhiễu lớn cỡ nào so với độ dài của gradient đầy đủ, $$\lVert \nabla L \rVert$$:

- Đầu quá trình huấn luyện, gradient đầy đủ thường dài. Khi đó ngay cả một ước lượng có nhiễu cũng vẫn chỉ gần đúng hướng xuống dốc, và batch nhỏ cho nhiều tiến triển nhất với cùng lượng tính toán.
- Gần điểm cực tiểu, gradient đầy đủ tiến về 0, nhưng gradient của từng mẫu thì không, nên $$\sigma$$ vẫn lớn hơn 0. Khi đó các bước chủ yếu là nhiễu, và batch lớn hơn hoặc learning rate nhỏ hơn sẽ có ích.

Batch size mà tại đó nhiễu lớn xấp xỉ gradient đầy đủ là một ước lượng cho **critical batch size** (batch size tới hạn). Đặt $$\sigma^2/b = \lVert \nabla L \rVert^2$$ ta được $$b = \sigma^2 / \lVert \nabla L \rVert^2$$, tỉ số còn được gọi là gradient noise scale. Với $$\sigma = 8$$ và gradient đầy đủ có độ dài 1, nó bằng 64. Khi batch còn nhỏ hơn nhiều so với batch size tới hạn, tăng gấp đôi $$b$$ làm số bước cần thiết giảm gần một nửa, nên tổng công việc giữ nguyên. Khi vượt xa ngưỡng này, tăng gấp đôi $$b$$ làm công việc mỗi bước gấp đôi mà chỉ bớt được ít bước.

## Tính tay: khớp y = wx với ba điểm {#fitting-y--wx-to-three-points-by-hand}

Ví dụ nhỏ này cho thấy tất cả những điều trên bằng con số. Khớp đường thẳng $$\hat y = w x$$ đi qua gốc tọa độ với ba điểm $$(x, y) = (1, 2), (2, 4), (3, 5)$$. Loss của một mẫu là bình phương sai số $$\ell_i(w) = (w x_i - y_i)^2$$, và đạo hàm của nó là $$\nabla \ell_i(w) = 2 x_i (w x_i - y_i)$$. Ta chọn bắt đầu tại $$w = 1$$ với learning rate $$\eta = 0.05$$.

**Gradient từng mẫu tại w = 1:**

- điểm 1: $$2 \cdot 1 \cdot (1 - 2) = -2$$
- điểm 2: $$2 \cdot 2 \cdot (2 - 4) = -8$$
- điểm 3: $$2 \cdot 3 \cdot (3 - 5) = -12$$

**Gradient đầy đủ** (trung bình): $$(-2 - 8 - 12)/3 = -22/3 \approx -7.33$$. Một bước gradient descent với cả ba điểm (một bước **full-batch**) cho $$w = 1 + 0.05 \cdot 7.33 = 1.367$$.

**SGD với b = 1** chọn ngẫu nhiên một điểm. Với điểm 1, nó tới $$1 + 0.05 \cdot 2 = 1.1$$, với điểm 2 tới $$1 + 0.05 \cdot 8 = 1.4$$, và với điểm 3 tới $$1 + 0.05 \cdot 12 = 1.6$$. Trung bình của ba số là $$(1.1 + 1.4 + 1.6)/3 = 1.367$$, đúng bằng bước full-batch: ước lượng không bị chệch.

**Nhiễu:** phương sai là trung bình của bình phương khoảng cách từ ba gradient tới trung bình của chúng, $$\big((-2 + 7.33)^2 + (-8 + 7.33)^2 + (-12 + 7.33)^2\big)/3 \approx 16.9$$ (độ lệch chuẩn khoảng 4.1, lớn hơn một nửa độ lớn của chính gradient). Lấy trung bình $$b$$ mẫu rút độc lập sẽ chia phương sai này cho $$b$$.

Trọng số tốt nhất, nơi gradient đầy đủ bằng 0, là $$w^\star = \sum x_i y_i / \sum x_i^2 = (2 + 8 + 15)/(1 + 4 + 9) = 25/14 \approx 1.786$$. Từ $$w = 1$$, cả ba bước có thể xảy ra đều tiến về phía nó. Nhưng hãy nhìn ngay tại $$w^\star$$. Ở đó gradient của ba mẫu là $$-0.43$$, $$-1.71$$ và $$+2.14$$. Trung bình của chúng bằng 0, nên gradient descent sẽ dừng. SGD chỉ dùng một trong ba, mà không cái nào bằng 0, nên nó lại rời khỏi trọng số tốt nhất.

## Vì sao SGD không bao giờ dừng hẳn {#why-sgd-never-quite-settles}

Những cú nhảy trong Hình 1 cũng có cùng nguyên nhân. Gần điểm cực tiểu, gradient đầy đủ gần như bằng 0, nhưng nhiễu thì không, nên bước nào cũng vẫn đẩy điểm đó đi một chút theo một hướng ngẫu nhiên. Với $$\eta$$ cố định, rốt cuộc SGD cứ di chuyển trong một vùng gần điểm cực tiểu, thường gọi là **quả cầu nhiễu** (noise ball).

Vùng này lớn đến đâu? Có hai tác động cân bằng nhau. Nhiễu đưa điểm ra xa cực tiểu, còn độ dốc của thung lũng đưa nó trở lại.

- $$\eta$$ lớn hơn làm mỗi lần dịch chuyển ngẫu nhiên lớn hơn, nên quả cầu to ra.
- Batch lớn hơn thì ít nhiễu hơn, nên quả cầu nhỏ lại.
- Trong một thung lũng cong hơn, độ dốc tăng nhanh hơn khi ra xa cực tiểu và đưa điểm trở lại mạnh hơn, nên quả cầu nhỏ lại.

Với một tham số duy nhất, ta tính được điều này. Gọi $$a$$ là độ cong của thung lũng (đạo hàm bậc hai của loss), và $$s^2$$ là phương sai của gradient từng mẫu, nên một batch có phương sai $$s^2/b$$. Khi đó, sau nhiều bước, vị trí dao động quanh điểm cực tiểu với phương sai khoảng $$\eta s^2 / (2ab)$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Quả cầu lớn cỡ nào? Phép tính một chiều</summary>

Đặt $$L(w) = \tfrac{a}{2} w^2$$, có cực tiểu tại 0 và độ cong $$a$$. Gradient đầy đủ của nó là $$aw$$. Ta mô tả gradient mini-batch bằng gradient đầy đủ cộng nhiễu $$\xi$$ (xi), $$\hat g = a w + \xi$$, trong đó nhiễu có trung bình 0 và phương sai $$s^2 / b$$, và độc lập giữa các bước. Một bước là

$$
w_{t+1} = w_t - \eta (a w_t + \xi_t) = (1 - \eta a)\, w_t - \eta\, \xi_t .
$$

Giá trị trung bình co lại theo hệ số $$1 - \eta a$$ sau mỗi bước, giống hệt [[Gradient Descent]], nên nó tiến về 0. Phương sai $$v_t = \operatorname{Var}[w_t]$$ thỏa mãn ($$\xi_t$$ độc lập với $$w_t$$)

$$
v_{t+1} = (1 - \eta a)^2\, v_t + \eta^2 \frac{s^2}{b}.
$$

Phương sai này ổn định ở giá trị thỏa mãn $$v_{t+1} = v_t = v$$:

$$
v = \frac{\eta^2 s^2 / b}{1 - (1 - \eta a)^2} = \frac{\eta^2 s^2 / b}{\eta a\,(2 - \eta a)} = \frac{\eta\, s^2}{a\, b\,(2 - \eta a)} \approx \frac{\eta\, s^2}{2 a b} \quad (\eta a \ll 1).
$$

</details>

Learning rate và batch size chỉ xuất hiện dưới dạng tỉ số $$\eta / b$$. Vì vậy giảm $$\eta$$ một nửa có cùng tác dụng với tăng gấp đôi $$b$$: cả hai đều làm phương sai giảm một nửa.

Lấy ví dụ ba điểm. Loss trung bình là $$\tfrac13 \sum_i (w x_i - y_i)^2$$, và đạo hàm bậc hai của nó là $$a = \tfrac23 (1 + 4 + 9) = 28/3$$. Tại $$w^\star$$, ba gradient $$-0.43$$, $$-1.71$$ và $$2.14$$ có trung bình 0 và trung bình của bình phương là $$s^2 = 2.57$$. Với $$\eta = 0.05$$ và $$b = 1$$, công thức chính xác suy ra trong khung ở trên cho độ lệch chuẩn khoảng $$0.09$$ quanh $$w^\star = 1.786$$. Một mô phỏng SGD cho khoảng $$0.10$$. Nó lớn hơn một chút vì nhiễu tăng lên khi $$w$$ ở xa $$w^\star$$, điều mà công thức bỏ qua.

Loss đo trên một mini-batch cũng lên xuống ngẫu nhiên, ngay cả khi huấn luyện đang diễn ra tốt. Để biết mô hình có tốt lên không, hãy nhìn trung bình qua nhiều bước, hoặc loss trên toàn bộ tập validation.

Hình 2 kiểm tra cả hai công thức, $$\sigma^2/b$$ cho nhiễu và $$\eta/b$$ cho quả cầu nhiễu, trên một mô hình thật: softmax regression trên 1797 ảnh chữ số viết tay.

<figure class="nb-fig">
<img src="/assets/img/notebook/stochastic-gradient-descent-digits.png" alt="Ba ô hình cho softmax regression trên bộ chữ số của scikit-learn. a: đồ thị log-log của sai số bình phương trung bình của gradient mini-batch theo batch size từ 1 đến 1797, đo tại điểm tối ưu; các điểm lấy mẫu có hoàn lại nằm trên đường sigma bình phương chia b, các điểm lấy mẫu không hoàn lại đi theo một đường nét đứt cong xuống 0 tại toàn bộ tập dữ liệu. b: phần loss huấn luyện còn dư theo thang log qua 30 epoch, xuất phát từ trọng số bằng 0 với learning rate 0.2; batch size 1 (cam) giảm nhanh rồi dao động quanh 0.2, batch size 16 (xanh lá) giảm rồi dao động quanh 0.01, còn gradient descent full-batch (xanh dương) giảm chậm theo đường thẳng xuống khoảng 0.7. c: đồ thị log-log của phần loss còn dư ở trạng thái dừng theo eta chia b cho 16 lần chạy với bốn learning rate và bốn batch size; các điểm của mọi batch size nằm trên cùng một đường, eta sigma bình phương chia 4b, chỉ cong lên phía trên ở eta chia b lớn nhất." loading="lazy">
<figcaption>Hình 2. Hai công thức được đo trên 1797 ảnh chữ số viết tay. (a) Sai số bình phương của gradient mini-batch giảm theo 1/b, đúng như dự đoán. (b) Phần loss còn dư là loss trừ đi giá trị thấp nhất có thể. Với cùng lượng tính toán, một mẫu mỗi bước tiến gần điểm cực tiểu nhanh nhất nhưng sau đó dừng ở phần dư khoảng 0.2; batch size 16 xuống tới khoảng 0.01; full batch chỉ đi được 30 bước, và phần dư vẫn khoảng 0.7. (c) Phần dư mà quá trình huấn luyện dừng lại chỉ phụ thuộc vào η/b, miễn là bước đủ nhỏ. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: scikit-learn digits (UCI Optical Recognition of Handwritten Digits, Alpaydin và Kaynak 1998, CC BY 4.0). Hình vẽ riêng cho notebook này (đo trên CPU của máy chủ).</span></figcaption>
</figure>

## Lịch learning rate {#learning-rate-schedules}

Điều này gợi ý thay đổi $$\eta$$ trong quá trình huấn luyện: lớn lúc đầu để đi hết quãng đường thật nhanh, và nhỏ ở cuối để thu nhỏ quả cầu nhiễu. Một kế hoạch cho biết learning rate ở từng bước gọi là **schedule** (lịch learning rate). Lý thuyết toán học về SGD cho loss lồi để $$\eta$$ giảm tỉ lệ với $$1/t$$ hoặc $$1/\sqrt{t}$$, với $$t$$ là số thứ tự của bước. Với mạng nơ-ron, một lựa chọn thông dụng là **warmup tuyến tính rồi giảm theo cosine** (cosine decay). Learning rate trước hết tăng theo đường thẳng từ 0 lên giá trị lớn nhất $$\eta_{\max}$$ (**đỉnh**) trong $$W$$ bước, gọi là giai đoạn **warmup** (khởi động). Sau đó nó giảm theo một đường cosine xuống giá trị nhỏ nhất $$\eta_{\min}$$ (**mức sàn**) ở bước cuối $$T$$:

$$
\eta_t = \eta_{\max}\,\frac{t}{W} \quad (t < W), \qquad \eta_t = \eta_{\min} + \tfrac12(\eta_{\max} - \eta_{\min})\Big(1 + \cos\Big(\pi\,\frac{t - W}{T - W}\Big)\Big) \quad (t \ge W).
$$

Ví dụ, lấy $$T = 1000$$ bước, $$W = 50$$ bước warmup và mức sàn bằng 10% mức đỉnh, như trong Hình 3:

| Bước $$t$$ | Learning rate, tính theo tỉ lệ so với đỉnh |
|---|---|
| 25 | 0.5 (giữa giai đoạn warmup) |
| 50 | 1 (mức đỉnh) |
| 525 | 0.55 (giữa giai đoạn giảm) |
| 1000 | 0.1 (mức sàn) |

Chẳng hạn với bước 525, phân số bên trong cosine là $$475/950 = \tfrac12$$ và $$\cos(\pi/2) = 0$$, nên tỉ lệ là $$0.1 + \tfrac12 \times 0.9 = 0.55$$. Đường cong giảm chậm ngay sau đỉnh, nhanh nhất ở giữa, rồi lại chậm khi gần mức sàn. Ví dụ, mô hình ngôn ngữ Llama 2 được huấn luyện với 2000 bước warmup và giảm theo cosine xuống 10% mức đỉnh.

**Vì sao cần warmup?** Các trọng số ban đầu của một mạng là ngẫu nhiên. Khi đó gradient có thể lớn và độ cong có thể cao. Trong [[Gradient Descent]] ta đã thấy các bước chỉ ổn định khi $$\eta$$ nhỏ hơn khoảng $$2/\lambda_{\max}$$, với $$\lambda_{\max}$$ là độ cong lớn nhất. Vì vậy một learning rate dùng tốt về sau có thể quá lớn cho những bước đầu tiên, và loss đột ngột tăng hoặc thành NaN (những con số quá lớn đối với máy tính). Bắt đầu với giá trị nhỏ cho các trọng số thời gian để đi tới một chỗ mà learning rate lớn hơn vẫn ổn định. Bài tiếp theo thêm một lý do thứ hai cho phương pháp tên là [[Momentum and Adam|Adam]]: nó đặt kích thước bước từ các trung bình trên những gradient đã qua, mà sau chỉ vài bước thì các trung bình này chưa đáng tin.

**Vì sao giảm dần về cuối?** $$\eta$$ nhỏ hơn làm quả cầu nhiễu nhỏ lại, nên loss thường giảm rõ rệt khi learning rate đi xuống. Lịch **warmup-stable-decay** (WSD) dựa trên điều này. Sau warmup, $$\eta$$ giữ nguyên trong phần lớn quá trình huấn luyện, và chỉ giảm trong một giai đoạn ngắn ở cuối. Với lịch cosine, tổng số bước $$T$$ phải được ấn định trước khi bắt đầu huấn luyện. Với WSD thì không cần: hãy lưu mô hình tại bất kỳ lúc nào trong giai đoạn giữ nguyên rồi chạy giai đoạn giảm từ đó. Vì vậy một lần chạy dài có thể cho ra các mô hình hoàn chỉnh với nhiều độ dài huấn luyện khác nhau.

<figure class="nb-fig">
<svg viewBox="0 0 600 240" width="600" role="img" aria-label="Learning rate theo bước huấn luyện với warmup cộng giảm theo cosine và với warmup-stable-decay">
<line class="grid" x1="60" y1="40" x2="540" y2="40"/>
<line class="grid" x1="60" y1="120" x2="540" y2="120"/>
<line class="grid" x1="60" y1="184" x2="540" y2="184"/>
<line class="ax" x1="60" y1="200" x2="548" y2="200"/>
<line class="ax" x1="60" y1="200" x2="60" y2="32"/>
<text class="ts" x="54" y="44" text-anchor="end">η_max</text>
<text class="ts" x="54" y="124" text-anchor="end">0.5</text>
<text class="ts" x="54" y="188" text-anchor="end">0.1</text>
<text class="ts tc" x="60" y="214">0</text>
<text class="ts tc" x="252" y="214">400</text>
<text class="ts tc" x="444" y="214">800</text>
<text class="ts tc" x="540" y="214">1000</text>
<line class="cm dash" x1="84" y1="40" x2="84" y2="200"/>
<text class="ts" x="88" y="194">warmup (50 bước)</text>
<path class="c1 thick" d="M60,200 L64.8,168 L69.6,136 L74.4,104 L79.2,72 L84,40 L91.7,40.1 L99.5,40.4 L107.2,40.9 L114.9,41.6 L122.6,42.5 L130.4,43.6 L138.1,44.9 L145.8,46.4 L153.6,48.1 L161.3,50 L169,52 L176.7,54.2 L184.5,56.6 L192.2,59.1 L199.9,61.8 L207.7,64.6 L215.4,67.5 L223.1,70.6 L230.8,73.8 L238.6,77.1 L246.3,80.5 L254,84 L261.8,87.6 L269.5,91.2 L277.2,94.9 L284.9,98.7 L292.7,102.4 L300.4,106.3 L308.1,110.1 L315.9,113.9 L323.6,117.7 L331.3,121.6 L339.1,125.3 L346.8,129.1 L354.5,132.8 L362.2,136.4 L370,140 L377.7,143.5 L385.4,146.9 L393.2,150.2 L400.9,153.4 L408.6,156.5 L416.3,159.4 L424.1,162.2 L431.8,164.9 L439.5,167.4 L447.3,169.8 L455,172 L462.7,174 L470.4,175.9 L478.2,177.6 L485.9,179.1 L493.6,180.4 L501.4,181.5 L509.1,182.4 L516.8,183.1 L524.5,183.6 L532.3,183.9 L540,184"/>
<path class="c2 thick dash" d="M60,200 L84,40 L444,40 L540,184"/>
<text class="t tc" x="300" y="234">bước huấn luyện t (trên T = 1000)</text>
<line class="c1 thick" x1="330" y1="70" x2="354" y2="70"/>
<text class="ts" x="360" y="74">warmup + giảm cosine</text>
<line class="c2 thick dash" x1="330" y1="90" x2="354" y2="90"/>
<text class="ts" x="360" y="94">warmup-stable-decay</text>
<text class="tb tc" x="300" y="22">Learning rate khi huấn luyện (η_min = 0.1 η_max)</text>
</svg>
<figcaption>Hình 3. Hai lịch learning rate thông dụng trên 1000 bước với 50 bước warmup. Lịch cosine (xanh dương) giảm trơn tru từ đỉnh xuống mức sàn; nó giảm được một nửa đúng ở giữa giai đoạn giảm. Lịch warmup-stable-decay (cam) giữ nguyên mức đỉnh và chỉ giảm trong 200 bước cuối, nên cùng một lần chạy có thể dừng lại và cho giảm ở bất kỳ độ dài nào.</figcaption>
</figure>

## Batch size và learning rate đi cùng nhau {#batch-size-and-learning-rate-together}

Quả cầu nhiễu phụ thuộc vào $$\eta / b$$. Vì vậy nếu bạn đổi batch size, learning rate tốt nhất thường cũng thay đổi, và nên được điều chỉnh.

**Quy tắc cho SGD.** Một quy tắc kinh nghiệm phổ biến là **linear scaling rule** (quy tắc co giãn tuyến tính): khi batch lớn gấp $$k$$ lần, hãy nhân cả $$\eta$$ với $$k$$, thường kèm theo warmup. Như vậy $$\eta/b$$ giữ nguyên. Tăng batch size từ 256 lên 1024 là $$k = 4$$, nên $$\eta = 0.1$$ thành $$0.4$$. Có thể nhìn theo cách khác: với batch lớn, bạn đi một bước ở chỗ trước đây đi 4 bước, nên bước này phải dài gấp 4. Hai cách dừng ở gần như cùng một chỗ nếu gradient thay đổi ít trong 4 bước nhỏ đó.

**Khi nào quy tắc không còn đúng.** Khi vượt quá batch size tới hạn, các mẫu thêm vào hầu như không làm các bước tốt hơn. Và $$k\eta$$ phải nhỏ hơn ngưỡng ổn định $$2/\lambda_{\max}$$ trong [[Gradient Descent]].

**Quy tắc cho Adam.** Với [[Momentum and Adam|Adam]], phương pháp của bài tiếp theo, $$\eta$$ thường chỉ được nhân với $$\sqrt{k}$$, tức là 2 trong ví dụ này. Bài [[Hyperparameter Tuning#Batch size and learning rate move together|Hyperparameter Tuning]] giải thích vì sao.

Vậy tại sao lại dùng batch lớn? Vì khi đó nhiều bộ xử lý có thể làm việc cùng lúc. Trong [[Data Parallelism]], một mini-batch lớn được chia cho nhiều bộ xử lý đồ họa (GPU). Mỗi GPU tính gradient cho phần của mình, và trung bình của chúng là ước lượng $$\hat g$$ ở trên. Gradient ước lượng từ các mẫu ngẫu nhiên cũng xuất hiện trong reinforcement learning (học tăng cường), nơi một chương trình học từ chính các lần thử của nó ([[Q-Learning]], [[Policy Gradients]]).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tại tham số hiện tại, bốn mẫu huấn luyện có gradient $$-4, 0, 2, 6$$. Gradient đầy đủ, phương sai của ước lượng từ một mẫu, và độ lệch chuẩn của ước lượng mini-batch với $$b = 4$$ (lấy có hoàn lại) là bao nhiêu?</summary>

Gradient đầy đủ là trung bình, $$(-4 + 0 + 2 + 6)/4 = 1$$. Các khoảng cách tới trung bình này là $$-5, -1, 1, 5$$, nên phương sai của một mẫu là $$\sigma^2 = (25 + 1 + 1 + 25)/4 = 13$$. Với một mini-batch gồm 4 lần rút độc lập, nó là $$13/4 = 3.25$$. Độ lệch chuẩn là $$\sqrt{3.25} \approx 1.8$$, vẫn lớn hơn bản thân gradient, vốn bằng 1. (Bốn lần rút có hoàn lại không nhất thiết chứa đủ cả bốn mẫu; vì thế nhiễu không bằng 0.)

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">File huấn luyện được sắp xếp theo lớp (toàn mèo, rồi toàn chó), và các mini-batch được lấy theo đúng thứ tự trong file, không xáo trộn. Sai ở đâu?</summary>

Các mini-batch không còn là mẫu ngẫu nhiên, nên gradient của chúng sai ngay cả khi xét trung bình. Trong phần đầu của epoch, mô hình chỉ thấy mèo và học cách trả lời "mèo" cho mọi ảnh. Trong phần sau, nó chỉ thấy chó và học cách trả lời "chó". Ở epoch tiếp theo, điều này lặp lại. Hãy xáo trộn dữ liệu trước mỗi epoch.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn chuyển một thiết lập SGD đang chạy tốt từ batch size 256 lên 2048 để dùng thêm GPU, giữ nguyên learning rate. Nên dự đoán điều gì, và người ta thường điều chỉnh thế nào?</summary>

Batch lớn gấp $$2048/256 = 8$$ lần, nên mỗi epoch có số bước ít đi 8 lần. Với cùng $$\eta$$, mỗi bước đi được quãng đường gần như cũ, nên mô hình tiến bộ ít hơn sau mỗi epoch. Linear scaling rule nhân $$\eta$$ với 8, thường kèm warmup. Cách này dùng được chừng nào batch còn nhỏ hơn batch size tới hạn và $$8\eta$$ còn nhỏ hơn ngưỡng ổn định.

</details>

## Tìm hiểu thêm {#learn-more}

- [CS229 lecture notes](https://cs229.stanford.edu/main_notes.pdf): so sánh batch gradient descent và stochastic gradient descent cho bình phương tối thiểu, trong chương linear regression.
- [Sebastian Ruder, An overview of gradient descent optimization algorithms](https://www.ruder.io/optimizing-gradient-descent/): các phần về batch, stochastic và mini-batch gradient descent, cùng những khó khăn của chúng.
- [Deep Learning book](https://www.deeplearningbook.org/): chương 8 (Optimization for Training Deep Models), các phần về thuật toán mini-batch và SGD.
- [Dive into Deep Learning](https://d2l.ai/): chương Optimization Algorithms, có code SGD và minibatch SGD chạy được.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Nhiễu mini-batch đo trên softmax regression cho 1797 ảnh chữ số của scikit-learn (64 điểm ảnh cộng một hệ số chặn, phạt L2 bằng 0.01). (a) Tại điểm tối ưu W\*, các gradient từng mẫu có tổng phương sai σ² = 2.60. Lấy trung bình trên 400 mini-batch ngẫu nhiên cho mỗi kích thước, sai số bình phương của ĝ bám theo σ²/b với sai lệch vài phần trăm, từ b = 1 đến b = 1797, khi lấy mẫu có hoàn lại; khi không hoàn lại, nó bám theo σ²/b · (N − b)/(N − 1) và bằng đúng 0 với full batch.

(b) Sự đánh đổi trong huấn luyện, cả ba đều với η = 0.2, vẽ theo epoch (cùng lượng tính toán). Một mẫu mỗi bước tiến gần điểm cực tiểu nhanh nhất nhưng sau đó dao động quanh phần loss còn dư cỡ 0.2; b = 16 ổn định quanh 0.01; gradient descent full-batch chỉ đi được 30 bước trong 30 epoch và vẫn còn ở 0.74.

(c) Quả cầu nhiễu: các lần chạy xuất phát tại W\* với η từ 0.05 đến 0.4 và b từ 1 đến 64. Cộng kết quả một chiều theo mọi hướng (mỗi hướng đóng góp a·v/2 = ηs²/(4b) vào loss) dự đoán loss dư ở trạng thái dừng là ησ²/(4b), bất kể độ cong; số đo của cả bốn batch size đều nằm trên đúng một đường đó, sai lệch dưới 13% với mọi lần chạy có η/b ≤ 0.025: ở bậc một, chỉ η/b là quan trọng. Ở bước lớn nhất (η = 0.4, b = 1), loss dư đo được gấp 2.8 lần dự đoán, vì ở đó cả xấp xỉ bước nhỏ lẫn giả định nhiễu không phụ thuộc W đều không còn đúng.

</div>
