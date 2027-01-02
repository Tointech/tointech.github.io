---
title: Momentum and Adam
updated: 2027-01-02
order: 4
tags: [optimization]
aliases: [Adam, Momentum]
---

> **Vì sao quan trọng?** Trong một thung lũng hẹp của loss, [[SGD]] thông thường nhảy từ bên này sang bên kia và chỉ tiến chậm dọc theo đáy. Và nó dùng một learning rate cho mọi tham số, kể cả khi gradient của tham số này lớn gấp hàng nghìn lần gradient của tham số kia. **Momentum** giúp giải quyết vấn đề thứ nhất: mỗi bước còn đi tiếp một phần theo hướng của các bước trước. **Adam** còn cho mỗi tham số một kích thước bước riêng. Một biến thể của nó, AdamW, là phương pháp thường dùng để huấn luyện [[Transformer]], loại mạng đứng sau các mô hình ngôn ngữ ngày nay. Một phương pháp biến gradient thành các bước đi, như những phương pháp này, gọi là **optimizer**.

**Cần biết trước:** [[Gradient Descent]] · [[Stochastic Gradient Descent]] · [[Expectation and Variance]]<br>**Đọc tiếp:** [[Neural Networks]] · [[Transformer]]
{: .nb-path}

## Một kích thước bước trong thung lũng hẹp {#one-step-size-in-a-narrow-valley}

Nhớ lại cái bát thuôn dài trong [[Gradient Descent]], $$L(x, y) = \tfrac12 (x^2 + 10 y^2)$$, có độ cong (đạo hàm bậc hai) 1 theo $$x$$ và 10 theo $$y$$, và điểm thấp nhất tại $$(0, 0)$$. Theo một hướng có độ cong $$\lambda$$, mỗi bước gradient descent nhân khoảng cách tới điểm thấp nhất, tức sai số, với $$1 - \eta\lambda$$, trong đó $$\eta$$ là learning rate. Vì vậy nó đi chậm trên cái bát này:

1. Hướng dốc $$y$$ giới hạn độ dài bước. Với $$\eta$$ lớn hơn $$2/10$$, sai số của nó tăng sau mỗi bước.
2. Hướng thoải $$x$$ phải dùng cùng $$\eta$$ đó. Ngay cả ở mức giới hạn $$\eta = 0.2$$, sai số của nó vẫn chỉ được nhân với $$1 - 0.2 = 0.8$$ sau mỗi bước.
3. Với $$\eta$$ lớn hơn $$1/10$$, các bước theo $$y$$ nhảy từ bên này sang bên kia. Để tránh điều đó, lấy một giá trị nhỏ hơn như $$\eta = 0.03$$. Khi đó hệ số theo $$x$$ là 0.97, và sau 20 bước vẫn còn hơn một nửa sai số ($$0.97^{20} \approx 0.54$$).

Chi phí phụ thuộc vào tỉ số giữa độ cong lớn nhất và nhỏ nhất, tức số điều kiện $$\kappa = \lambda_{\max}/\lambda_{\min}$$. Với $$\eta = 1/\lambda_{\max}$$, cần khoảng $$\kappa$$ bước để sai số nhỏ đi $$e \approx 2.7$$ lần ([[Convexity]]).

Trong cái bát này $$\kappa$$ chỉ là 10. Trong các bài toán thật, nó có thể lên tới hàng nghìn, và độ lớn gradient của các tham số khác nhau có thể rất khác nhau. Chẳng hạn trong một mô hình ngôn ngữ, có những con số đại diện cho một từ hiếm và chỉ nhận gradient khi từ này xuất hiện. Có những con số khác co giãn tín hiệu tại mọi từ của văn bản và nhận gradient từ tất cả các từ. Có hai ý tưởng giúp ích, và Adam kết hợp cả hai:

- Dùng cả **các gradient trước đó**. Nếu gradient theo một hướng cứ giữ nguyên dấu, hãy bước dài hơn ở đó; nếu nó liên tục đổi dấu, hãy bước ngắn hơn. Đó là momentum.
- Dùng **thang đo riêng cho từng tham số**: chia bước của nó cho độ lớn điển hình của chính gradient của nó. Đó là RMSProp.

## Momentum {#momentum}

Gradient descent quên mỗi gradient ngay sau bước của nó. Momentum giữ một vector $$v$$, gọi là **vận tốc** (velocity), có một con số cho mỗi tham số. Ở mỗi bước, nó giữ lại một phần $$\beta$$ của vận tốc cũ, cộng gradient mới vào, rồi đi theo kết quả:

$$
v_{t} = \beta\, v_{t-1} + g_t, \qquad \theta_{t} = \theta_{t-1} - \eta\, v_{t} .
$$

Ở đây $$g_t = \nabla L(\theta_{t-1})$$ là gradient tại điểm hiện tại (hoặc ước lượng của nó từ một mini-batch), và vận tốc bắt đầu từ $$v_0 = 0$$. Số $$\beta$$ (beta), nằm giữa 0 và 1, do ta chọn; $$0.9$$ là giá trị thông dụng. Hãy hình dung một hòn bi nặng lăn qua thung lũng. Độ dốc làm nó nhanh lên, và nó không dừng ngay khi độ dốc thay đổi. Hệ số $$\beta$$ đóng vai trò của ma sát: với $$\beta = 0.9$$, hòn bi mất 10% vận tốc ở mỗi bước. Với $$\beta = 0$$, không có gì được giữ lại, và đây chính là gradient descent thông thường.

### Gradient nhất quán thì cộng dồn, gradient dao động thì triệt tiêu {#consistent-gradients-add-up-oscillating-ones-cancel}

Thay công thức của $$v_{t-1}$$ vào công thức của $$v_t$$, rồi đến công thức của $$v_{t-2}$$, và cứ thế. Khi đó ta thấy vận tốc chứa những gì:

$$
v_t = g_t + \beta\, g_{t-1} + \beta^2 g_{t-2} + \dots = \sum_{k=0}^{t-1} \beta^k\, g_{t-k} .
$$

Nó là tổng có trọng số của mọi gradient trong quá khứ. Với $$\beta = 0.9$$, các trọng số là 1, 0.9, 0.81, 0.729 và cứ thế, nên gradient càng cũ càng ít được tính. Hai trường hợp sau cho thấy điều đó có tác dụng gì.

- **Gradient giữ nguyên**, bằng $$g$$ ở mọi bước, như trên một con dốc dài thoai thoải. Vận tốc là $$g$$, rồi $$1.9\,g$$, rồi $$2.71\,g$$, và nó tiến tới $$g\,(1 + \beta + \beta^2 + \dots) = g/(1 - \beta)$$. Với $$\beta = 0.9$$, đó là $$10\,g$$, nên các bước trở nên **lớn gấp 10 lần** so với gradient descent thông thường.
- **Gradient đổi dấu ở mỗi bước**, $$+g, -g, +g, \dots$$, như khi nhảy qua lại hai bên thung lũng. Gradient mới và cũ giờ triệt tiêu nhau một phần. Vận tốc cũng đổi dấu, và độ lớn của nó tiến tới $$g\,(1 - \beta + \beta^2 - \dots) = g/(1 + \beta)$$. Đó là khoảng $$0.53\,g$$ với $$\beta = 0.9$$, nên các bước chỉ còn khoảng một nửa.

Cả hai tác dụng đều có ích trong thung lũng hẹp. Theo hướng thoải $$x$$, gradient giữ nguyên dấu, nên các bước dài ra. Theo $$y$$, gradient đổi dấu mỗi khi đường đi cắt qua thung lũng, nên các bước ngắn lại.

<figure class="nb-fig">
<div class="nb-widget" data-widget="gradient-descent" data-config='{"a":1,"b":10,"lr":0.03,"momentum":0.7,"steps":40}'></div>
<figcaption>Thử xem: cái bát thuôn dài L = ½(x² + 10y²) trong [[Gradient Descent]], với η = 0.03 và 40 bước. Với momentum β = 0.7, loss kết thúc ở gần 5·10⁻⁶; đặt β về 0 thì gradient descent thông thường vẫn còn ở 0.7, đang đi chậm dọc hướng x thoải. Với β = 0.9, hòn bi lăn quá điểm thấp nhất rồi chạy vòng quanh nó, và loss sau 40 bước là 0.3: momentum quá nhiều. Momentum cũng cho phép learning rate lớn hơn. Nó ổn định tới η = 2(1 + β)/10, trong đó 10 là độ cong lớn nhất. Với β = 0.7, đó là 0.34, so với 0.2 của gradient descent thông thường.</figcaption>
</figure>

### Momentum giúp được bao nhiêu {#how-much-momentum-helps}

Momentum giúp nhiều nhất khi thung lũng hẹp. Trên một cái bát, với các giá trị $$\eta$$ và $$\beta$$ tốt nhất, số bước tăng theo $$\sqrt\kappa$$ thay vì $$\kappa$$. Với $$\kappa = 100$$, đó là 10 thay vì 100. Cột giữa của bảng là hệ số mà mỗi bước nhân với sai số; công thức của nó ở bên dưới. Cột cuối là số bước $$t$$ để hệ số này lũy thừa $$t$$ bằng $$10^{-6}$$:

| Phương pháp | Hệ số nhân sai số mỗi bước | Số bước để giảm sai số đi $$10^6$$ lần |
|---|---|---|
| gradient descent thông thường tốt nhất | 0.980 | 691 |
| momentum tốt nhất | 0.818 | 69 |

Khi chạy thật, momentum cần khoảng 90 bước chứ không phải 69. Vận tốc bắt đầu từ 0, nên những bước đầu nhỏ hơn, và hệ số 0.818 chỉ đúng sau một thời gian.

**Các tốc độ này từ đâu ra.** Trên một cái bát, mọi thứ đều tính được chính xác. (Dạng momentum này còn gọi là **heavy-ball method**, tức phương pháp "hòn bi nặng", và phân tích này là của Polyak.) Xét một hướng có độ cong $$\lambda$$. Sai số tiếp theo phụ thuộc vào hai sai số gần nhất, vì vận tốc đến từ lần dịch chuyển vừa rồi. Vậy mỗi bước nhân cặp (sai số hiện tại, sai số bước trước) với một ma trận $$2 \times 2$$ cố định. Các sai số co lại nếu cả hai trị riêng của ma trận này có độ lớn nhỏ hơn 1. Từ đó ra được giới hạn đã nêu dưới hình ở trên, $$\eta < 2(1 + \beta)/\lambda_{\max}$$. Lựa chọn nhanh nhất là

$$
\eta = \frac{4}{\big(\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}}\big)^2}, \qquad \beta = \left(\frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}\right)^2 .
$$

Với các giá trị này, về lâu dài mỗi bước nhân sai số với $$(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$$. Với $$\kappa = 100$$, đó là $$9/11 = 0.818$$. Gradient descent thông thường tốt nhất có $$(\kappa - 1)/(\kappa + 1) = 99/101 = 0.980$$.

$$\beta$$ tốt nhất cho $$\kappa = 100$$ là $$(9/11)^2 = 0.67$$. Với một mạng nơ-ron, ta không biết $$\kappa$$ mà cũng không biết gradient chính xác, nên không dùng trực tiếp được các công thức này. Người ta thường bắt đầu với $$\beta = 0.9$$ rồi điều chỉnh $$\eta$$.

### Nesterov momentum {#nesterov-momentum}

Trước khi tính gradient ở bước $$t$$, ta đã biết một phần của lần dịch chuyển sắp tới: vận tốc cũ sẽ đưa hòn bi đi $$-\eta\beta\, v_{t-1}$$. Biến thể của Nesterov tính gradient ở đó, tại nơi hòn bi sắp tới:

$$
v_t = \beta\, v_{t-1} + \nabla L\big(\theta_{t-1} - \eta\beta\, v_{t-1}\big), \qquad \theta_t = \theta_{t-1} - \eta\, v_t .
$$

Nếu vận tốc cũ sắp đưa hòn bi vượt qua đáy thung lũng, gradient ở đó đã chỉ ngược lại, nên hòn bi chậm lại sớm hơn một bước. Với các loss lồi có độ cong bị giới hạn, người ta chứng minh được rằng không phương pháp nào chỉ dùng gradient có tốc độ tốt hơn trong trường hợp xấu nhất, sai khác một hệ số không đổi (với $$\eta$$ và $$\beta$$ phù hợp). Khi huấn luyện mạng nơ-ron, khác biệt so với momentum thông thường thường nhỏ.

**Lưu ý về ký hiệu.** Nhiều bài báo viết momentum dưới dạng trung bình chứ không phải tổng: $$m_t = \beta m_{t-1} + (1 - \beta) g_t$$. Khi đó $$m_t$$ là vận tốc ở trên nhân với $$1 - \beta$$. Để đi những bước như nhau, learning rate phải lớn gấp $$1/(1 - \beta)$$ lần, tức 10 lần với $$\beta = 0.9$$. SGD trong thư viện PyTorch dùng dạng tổng.

## RMSProp {#rmsprop}

Momentum vẫn dùng một learning rate cho mọi tham số. Nhưng trong cái bát, gradient theo $$y$$ là $$10y$$ còn theo $$x$$ là $$x$$, nên ở cùng một khoảng cách tới điểm cực tiểu, nó lớn gấp 10 lần theo $$y$$. RMSProp loại bỏ sự khác biệt này. Với mỗi tham số, nó giữ một trung bình trượt $$s$$ của **bình phương** các gradient, rồi chia gradient cho căn bậc hai của trung bình này:

$$
s_t = \rho\, s_{t-1} + (1 - \rho)\, g_t^2, \qquad \theta_t = \theta_{t-1} - \eta\, \frac{g_t}{\sqrt{s_t} + \epsilon} .
$$

Phép bình phương, căn bậc hai và phép chia được làm riêng cho từng tham số. Số $$\rho$$ (rho), khoảng từ 0.9 đến 0.99, cho biết giữ lại bao nhiêu phần của trung bình cũ. Số rất nhỏ $$\epsilon$$ (epsilon), ví dụ $$10^{-8}$$, tránh việc chia cho 0. Căn bậc hai của trung bình các bình phương gọi là root mean square (RMS), và phương pháp được đặt tên theo đó. Nó đo độ lớn điển hình của các gradient gần đây, bất kể dấu.

Giả sử một tham số luôn có gradient 100 và một tham số khác luôn có gradient 0.01. Khi đó $$\sqrt{s_t}$$ tiến tới 100 với tham số thứ nhất và 0.01 với tham số thứ hai, và tỉ số $$g_t/\sqrt{s_t}$$ bằng 1 với cả hai. Vậy cả hai dịch chuyển khoảng $$\eta$$ mỗi bước, dù gradient của chúng chênh nhau 10,000 lần. Một phương pháp ra đời trước, **Adagrad**, chia cho căn bậc hai của *tổng* mọi bình phương gradient trong quá khứ. Tổng này chỉ tăng, nên các bước ngày càng nhỏ, và trong những lần huấn luyện mạng nơ-ron kéo dài, chúng trở nên quá nhỏ để tiến thêm. Trung bình trong RMSProp quên dần các gradient cũ nên tránh được điều này.

RMSProp có một giới hạn. Nó chỉ có thể kéo dài hoặc rút ngắn các bước dọc theo trục của các tham số. Nếu thung lũng hẹp theo $$y$$, nó giúp được. Nếu thung lũng chạy chéo, cả hai tham số có gradient lớn gần như nhau, nên chia mỗi gradient cho độ lớn của chính nó hầu như không thay đổi gì, và thung lũng vẫn hẹp. Phương pháp Muon ở phần dưới xử lý trường hợp này.

## Adam {#adam}

Adam kết hợp hai ý tưởng trên. Với mỗi tham số, nó giữ hai trung bình trượt:

- $$m_t$$, trung bình của các gradient gần đây (moment bậc một). Nó cho biết gradient vẫn chỉ về phía nào, như trong momentum.
- $$v_t$$, trung bình của bình phương các gradient gần đây (moment bậc hai). Căn bậc hai của nó cho biết gradient thường lớn cỡ nào, như trong RMSProp. Chữ $$v$$ này không phải là vận tốc trong phần momentum.

Viết thành công thức, trong đó $$\beta_1$$ và $$\beta_2$$ cho biết giữ lại bao nhiêu phần của mỗi trung bình cũ:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1)\, g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2)\, g_t^2 .
$$

Cả hai trung bình đều bắt đầu từ 0, nên lúc đầu chúng quá nhỏ. Adam hiệu chỉnh điều này bằng một phép chia (giải thích ở [phần dưới](#why-bias-correction)). Ở đây $$\beta_1^t$$ là $$\beta_1$$ lũy thừa $$t$$:

$$
\hat m_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat v_t = \frac{v_t}{1 - \beta_2^t} .
$$

Sau đó mỗi tham số bước theo gradient trung bình của nó, chia cho độ lớn thường gặp của gradient:

$$
\theta_t = \theta_{t-1} - \eta\, \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} .
$$

Bài báo giới thiệu Adam khuyên dùng $$\beta_1 = 0.9$$, $$\beta_2 = 0.999$$ và $$\epsilon = 10^{-8}$$. Vậy $$\hat m_t$$ ước lượng gradient trung bình $$\mathbb{E}[g]$$, và $$\hat v_t$$ ước lượng trung bình của bình phương gradient $$\mathbb{E}[g^2]$$ ([[Expectation and Variance]]). Một trung bình giữ lại phần $$\beta$$ ở mỗi bước thì bao quát khoảng $$1/(1 - \beta)$$ bước gần nhất. Đó là $$1/0.1 = 10$$ bước với $$\beta_1$$ và $$1/0.001 = 1000$$ bước với $$\beta_2$$.

### Vì sao cần hiệu chỉnh độ chệch {#why-bias-correction}

Giả sử gradient như nhau ở mọi bước, $$g_t = g$$. Khi đó trung bình đúng phải là $$g$$. Nhưng sau bước đầu tiên, $$m_1 = 0.9 \cdot 0 + 0.1\, g = 0.1\,g$$, vì 90% trọng số đặt vào giá trị ban đầu là 0. Sau $$t$$ bước,

$$
m_t = (1 - \beta_1)\big(g + \beta_1 g + \dots + \beta_1^{t-1} g\big) = (1 - \beta_1^t)\, g .
$$

Chia cho $$1 - \beta_1^t$$ thì được lại đúng $$g$$. Với các gradient thay đổi ngẫu nhiên quanh một trung bình cố định, điều tương tự cũng đúng về trung bình. Phép hiệu chỉnh quan trọng nhất với $$v$$, vì trung bình của nó thay đổi chậm hơn. Với $$\beta_2 = 0.999$$, sau 10 bước thì $$1 - \beta_2^{10} \approx 0.01$$. Vậy nếu không hiệu chỉnh, $$v_t$$ sẽ nhỏ đi khoảng 100 lần, căn bậc hai của nó nhỏ đi 10 lần, và bước $$\hat m/\sqrt{v}$$ lớn gấp khoảng 10 lần. Khi $$t$$ tăng, $$\beta^t$$ tiến về 0, cả hai số chia tiến về 1, và phép hiệu chỉnh không còn tác dụng.

### Ý nghĩa của phép cập nhật {#what-the-update-means}

Bỏ qua $$\epsilon$$ rất nhỏ. Khi đó bước của mỗi tham số bằng $$\eta$$ nhân với tỉ số

$$
\frac{\hat m_t}{\sqrt{\hat v_t}} \approx \frac{\mathbb{E}[g]}{\sqrt{\mathbb{E}[g^2]}} .
$$

Hai ví dụ cho thấy tỉ số này làm gì:

| Gradient qua bốn bước | $$\mathbb{E}[g]$$ | $$\mathbb{E}[g^2]$$ | Tỉ số |
|---|---|---|---|
| 1, 1, 1, 1 | 1 | 1 | 1 |
| 3, −1, 3, −1 | 1 | 5 | 0.45 |

Ở hàng thứ hai, trung bình của các bình phương là $$(9 + 1 + 9 + 1)/4 = 5$$, và tỉ số là $$1/\sqrt5 = 0.45$$. Cả hai hàng có cùng gradient trung bình. Gradient thứ hai liên tục đổi dấu, nên tham số của nó đi những bước chưa dài bằng một nửa.

Tổng quát, $$\mathbb{E}[g^2] = (\mathbb{E}[g])^2 + \mathrm{Var}[g]$$. Vì vậy mẫu số không bao giờ nhỏ hơn độ lớn của tử số, và tỉ số nằm giữa −1 và 1. Nó gần 1 hoặc −1 khi gradient gần như giống nhau ở mọi bước. Nó gần 0 khi gradient chủ yếu là nhiễu. Từ đó suy ra ba điều, miễn là gradient không thay đổi quá nhanh so với các trung bình trượt:

- Mỗi tham số dịch chuyển nhiều nhất khoảng $$\eta$$ mỗi bước. Vậy $$\eta$$ là độ dài của một bước, đo bằng cùng đơn vị với tham số. Trong gradient descent, $$\eta$$ là một hệ số nhân với gradient.
- Nhân cả loss với 100 thì không có gì thay đổi. Khi đó $$m$$ lớn gấp 100 lần, $$\sqrt v$$ cũng vậy, và tỉ số của chúng giữ nguyên.
- Một tham số có gradient chủ yếu là nhiễu sẽ đi những bước nhỏ.

Hình 1 cho thấy điều này trên cái bát. Lúc đầu cả hai tham số dịch chuyển khoảng $$\eta$$ mỗi bước, nên Adam đi chéo, trong khi gradient descent đi xuống sườn dốc trước. Adam tới gần đáy rất nhanh. Nhưng với $$\eta$$ cố định, các bước của nó không ngắn lại ở đó, và nó đi vòng quanh điểm cực tiểu. Đó là một lý do khiến Adam thường được dùng kèm một lịch giảm dần $$\eta$$ trong quá trình huấn luyện ([[Stochastic Gradient Descent]]).

<figure class="nb-fig">
<svg viewBox="0 0 560 260" width="560" role="img" aria-label="Đường đi của gradient descent, momentum và Adam trên cái bát thuôn dài một nửa x bình phương cộng 10 y bình phương, mỗi phương pháp 40 bước">
<path class="grid" d="M287.8,163.5 L287.6,161.9 L286.8,160.3 L285.5,158.8 L283.7,157.3 L281.4,155.9 L278.7,154.6 L275.5,153.4 L272.0,152.2 L268.1,151.2 L263.9,150.4 L259.5,149.7 L254.8,149.1 L249.9,148.7 L245.0,148.4 L240.0,148.4 L235.0,148.4 L230.1,148.7 L225.2,149.1 L220.5,149.7 L216.1,150.4 L211.9,151.2 L208.0,152.2 L204.5,153.4 L201.3,154.6 L198.6,155.9 L196.3,157.3 L194.5,158.8 L193.2,160.3 L192.4,161.9 L192.2,163.5 L192.4,165.1 L193.2,166.6 L194.5,168.2 L196.3,169.6 L198.6,171.0 L201.3,172.4 L204.5,173.6 L208.0,174.7 L211.9,175.7 L216.1,176.6 L220.5,177.3 L225.2,177.9 L230.1,178.3 L235.0,178.5 L240.0,178.6 L245.0,178.5 L249.9,178.3 L254.8,177.9 L259.5,177.3 L263.9,176.6 L268.1,175.7 L272.0,174.7 L275.5,173.6 L278.7,172.4 L281.4,171.0 L283.7,169.6 L285.5,168.2 L286.8,166.6 L287.6,165.1 L287.8,163.5 Z"/>
<path class="grid" d="M335.7,163.5 L335.1,160.3 L333.6,157.2 L331.0,154.1 L327.4,151.2 L322.8,148.4 L317.4,145.7 L311.1,143.2 L304.0,141.0 L296.2,139.0 L287.8,137.3 L278.9,135.8 L269.6,134.7 L259.9,133.9 L250.0,133.4 L240.0,133.2 L230.0,133.4 L220.1,133.9 L210.4,134.7 L201.1,135.8 L192.2,137.3 L183.8,139.0 L176.0,141.0 L168.9,143.2 L162.6,145.7 L157.2,148.4 L152.6,151.2 L149.0,154.1 L146.4,157.2 L144.9,160.3 L144.3,163.5 L144.9,166.6 L146.4,169.8 L149.0,172.8 L152.6,175.8 L157.2,178.6 L162.6,181.3 L168.9,183.7 L176.0,186.0 L183.8,187.9 L192.2,189.7 L201.1,191.1 L210.4,192.2 L220.1,193.1 L230.0,193.6 L240.0,193.7 L250.0,193.6 L259.9,193.1 L269.6,192.2 L278.9,191.1 L287.8,189.7 L296.2,187.9 L304.0,186.0 L311.1,183.7 L317.4,181.3 L322.8,178.6 L327.4,175.8 L331.0,172.8 L333.6,169.8 L335.1,166.6 L335.7,163.5 Z"/>
<path class="grid" d="M391.2,163.5 L390.4,158.5 L387.9,153.5 L383.8,148.7 L378.2,144.0 L371.0,139.6 L362.4,135.4 L352.4,131.5 L341.2,127.9 L328.9,124.8 L315.6,122.1 L301.5,119.8 L286.7,118.0 L271.4,116.7 L255.8,115.9 L240.0,115.7 L224.2,115.9 L208.6,116.7 L193.3,118.0 L178.5,119.8 L164.4,122.1 L151.1,124.8 L138.8,127.9 L127.6,131.5 L117.6,135.4 L109.0,139.6 L101.8,144.0 L96.2,148.7 L92.1,153.5 L89.6,158.5 L88.8,163.5 L89.6,168.5 L92.1,173.4 L96.2,178.3 L101.8,182.9 L109.0,187.4 L117.6,191.6 L127.6,195.5 L138.8,199.0 L151.1,202.2 L164.4,204.9 L178.5,207.2 L193.3,209.0 L208.6,210.3 L224.2,211.0 L240.0,211.3 L255.8,211.0 L271.4,210.3 L286.7,209.0 L301.5,207.2 L315.6,204.9 L328.9,202.2 L341.2,199.0 L352.4,195.5 L362.4,191.6 L371.0,187.4 L378.2,182.9 L383.8,178.3 L387.9,173.4 L390.4,168.5 L391.2,163.5 Z"/>
<path class="grid" d="M453.9,163.5 L452.7,156.4 L449.2,149.4 L443.4,142.6 L435.4,136.0 L425.2,129.7 L413.0,123.7 L398.9,118.2 L383.1,113.2 L365.7,108.8 L346.9,104.9 L327.0,101.7 L306.1,99.2 L284.5,97.3 L262.4,96.2 L240.0,95.8 L217.6,96.2 L195.5,97.3 L173.9,99.2 L153.0,101.7 L133.1,104.9 L114.3,108.8 L96.9,113.2 L81.1,118.2 L67.0,123.7 L54.8,129.7 L44.6,136.0 L36.6,142.6 L30.8,149.4 L27.3,156.4 L26.1,163.5 L27.3,170.5 L30.8,177.5 L36.6,184.4 L44.6,191.0 L54.8,197.3 L67.0,203.2 L81.1,208.7 L96.9,213.7 L114.3,218.2 L133.1,222.1 L153.0,225.3 L173.9,227.8 L195.5,229.6 L217.6,230.7 L240.0,231.1 L262.4,230.7 L284.5,229.6 L306.1,227.8 L327.0,225.3 L346.9,222.1 L365.7,218.2 L383.1,213.7 L398.9,208.7 L413.0,203.2 L425.2,197.3 L435.4,191.0 L443.4,184.4 L449.2,177.5 L452.7,170.5 L453.9,163.5 Z"/>
<path class="grid" d="M542.5,163.5 L540.8,153.5 L535.9,143.6 L527.7,133.9 L516.3,124.6 L502.0,115.7 L484.7,107.3 L464.8,99.5 L442.4,92.4 L417.8,86.1 L391.2,80.6 L363.0,76.1 L333.5,72.5 L302.9,69.9 L271.6,68.4 L240.0,67.8 L208.4,68.4 L177.1,69.9 L146.5,72.5 L117.0,76.1 L88.8,80.6 L62.2,86.1 L37.6,92.4 L15.2,99.5 L-4.7,107.3 L-22.0,115.7 L-36.3,124.6 L-47.7,133.9 L-55.9,143.6 L-60.8,153.5 L-62.5,163.5 L-60.8,173.5 L-55.9,183.4 L-47.7,193.0 L-36.3,202.4 L-22.0,211.3 L-4.7,219.7 L15.2,227.5 L37.6,234.6 L62.2,240.9 L88.8,246.3 L117.0,250.9 L146.5,254.4 L177.1,257.0 L208.4,258.6 L240.0,259.1 L271.6,258.6 L302.9,257.0 L333.5,254.4 L363.0,250.9 L391.2,246.3 L417.8,240.9 L442.4,234.6 L464.8,227.5 L484.7,219.7 L502.0,211.3 L516.3,202.4 L527.7,193.0 L535.9,183.4 L540.8,173.5 L542.5,163.5 Z"/>
<path class="c1 thick" d="M48.7,43.9 L54.4,79.8 L60.0,104.9 L65.4,122.5 L70.6,134.8 L75.7,143.4 L80.6,149.4 L85.4,153.6 L90.1,156.6 L94.6,158.7 L98.9,160.1 L103.2,161.1 L107.3,161.8 L111.2,162.3 L115.1,162.7 L118.9,162.9 L122.5,163.1 L126.0,163.2 L129.4,163.3 L132.8,163.3 L136.0,163.4 L139.1,163.4 L142.1,163.4 L145.1,163.4 L147.9,163.5 L150.7,163.5 L153.3,163.5 L155.9,163.5 L158.5,163.5 L160.9,163.5 L163.3,163.5 L165.6,163.5 L167.8,163.5 L170.0,163.5 L172.1,163.5 L174.1,163.5 L176.1,163.5 L178.0,163.5 L179.9,163.5 L181.7,163.5 L183.4,163.5"/>
<path class="c3 thick" d="M48.7,43.9 L54.4,79.8 L64.0,130.0 L76.0,175.2 L89.3,203.3 L103.2,211.1 L117.0,202.2 L130.3,184.4 L142.9,165.6 L154.7,151.9 L165.5,145.7 L175.3,146.7 L184.1,152.5 L191.9,159.8 L198.8,166.0 L204.9,169.6 L210.2,170.3 L214.8,168.7 L218.8,166.0 L222.2,163.4 L225.2,161.6 L227.7,160.9 L229.8,161.2 L231.6,162.1 L233.1,163.1 L234.3,164.0 L235.4,164.4 L236.3,164.4 L237.0,164.2 L237.6,163.8 L238.1,163.4 L238.5,163.2 L238.8,163.1 L239.1,163.2 L239.3,163.3 L239.5,163.4 L239.6,163.6 L239.7,163.6 L239.8,163.6 L239.8,163.6 L239.9,163.5"/>
<path class="c2 thick" d="M48.7,43.9 L63.0,58.3 L77.4,72.5 L91.6,86.7 L105.7,100.6 L119.7,114.1 L133.5,127.2 L147.0,139.7 L160.3,151.4 L173.1,162.2 L185.6,171.9 L197.5,180.3 L208.9,187.2 L219.6,192.8 L229.6,196.8 L238.9,199.3 L247.2,200.5 L254.7,200.5 L261.3,199.2 L266.9,197.1 L271.5,194.1 L275.1,190.5 L277.8,186.3 L279.6,181.9 L280.6,177.3 L280.7,172.6 L280.1,168.1 L278.8,163.9 L277.0,160.0 L274.7,156.6 L271.9,153.7 L268.8,151.4 L265.4,149.7 L261.9,148.6 L258.2,148.2 L254.6,148.4 L251.0,149.0 L247.4,150.2 L244.1,151.7 L241.0,153.5 L238.1,155.5"/>
<circle class="fm" cx="48.7" cy="43.9" r="6"/><text class="t" x="34.7" y="33.9">bắt đầu</text>
<circle class="f2" cx="240.0" cy="163.5" r="3"/>
<line class="c1 thick" x1="306" y1="28" x2="330" y2="28"/><text class="t" x="336" y="32">gradient descent, η = 0.03</text>
<line class="c3 thick" x1="306" y1="46" x2="330" y2="46"/><text class="t" x="336" y="50">momentum, η = 0.03, β = 0.7</text>
<line class="c2 thick" x1="306" y1="64" x2="330" y2="64"/><text class="t" x="336" y="68">Adam, η = 0.3</text>
</svg>
<figcaption>Hình 1. Bốn mươi bước của ba optimizer trên L = ½(x² + 10y²) từ điểm (−4, 2.5). Gradient descent (xanh dương, η = 0.03) đi xuống theo hướng y dốc trước, rồi đi chậm dọc theo x, và kết thúc ở loss 0.70. Momentum (xanh lá, η = 0.03, β = 0.7) lúc đầu đi quá xa theo y, nhưng chạy nhanh dọc x và kết thúc ở gần 5·10⁻⁶. Adam (cam, η = 0.3) di chuyển x và y với tốc độ gần như nhau, nên nó đi chéo; sau đó nó đi vòng quanh điểm cực tiểu và kết thúc ở loss 0.14.</figcaption>
</figure>

Hình 2 chạy cùng ba optimizer đó trên dữ liệu thật: [[Logistic Regression]] dự đoán giới tính của một con chim cánh cụt từ bốn số đo. Các chiều dài tính bằng milimét và cân nặng tính bằng gam. Chỉ vì các đơn vị này mà số điều kiện rất lớn, nên loss là một thung lũng cực kỳ hẹp.

<figure class="nb-fig">
<img src="/assets/img/notebook/momentum-adam-penguins.png" alt="Ba ô hình cho bài toán logistic regression dự đoán giới tính chim cánh cụt từ chiều dài mỏ, độ dày mỏ, chiều dài vây và cân nặng, dùng toàn bộ dữ liệu mỗi bước, xuất phát từ trọng số bằng 0. a: phần loss còn dư (so với cực tiểu) trên thang log qua 2000 bước với đặc trưng thô; gradient descent (xanh dương) và momentum (xanh lá) đi ngang gần mức ban đầu khoảng 0.45 sau một lần giảm ngắn lúc đầu, còn Adam (cam) tiếp tục giảm tới khoảng 0.12, kèm những gai nhỏ. b: tương tự với đặc trưng đã chuẩn hóa qua 300 bước; cả ba đều giảm nhiều bậc độ lớn, momentum nhanh nhất, rồi đến gradient descent, rồi Adam. c: phần loss còn dư sau 2000 bước theo learning rate từ 10 mũ trừ 9 đến 1, với đặc trưng thô; gradient descent và momentum gần như không cải thiện khi dưới khoảng 3 nhân 10 mũ trừ 7 và tăng vọt ngay phía trên mức đó, trong khi Adam cải thiện trên một dải learning rate rộng tới 10 mũ trừ 2, với giá trị tốt nhất gần 3 nhân 10 mũ trừ 3." loading="lazy">
<figcaption>Hình 2. Ba optimizer trên một bài toán thật, mỗi optimizer dùng learning rate tốt nhất của nó: dự đoán giới tính của 333 con chim cánh cụt từ bốn số đo. Phần loss còn dư là loss trừ đi giá trị thấp nhất có thể. (a) Đặc trưng giữ đơn vị gốc, cái cỡ hàng nghìn, cái cỡ hàng chục: phần dư bắt đầu ở 0.45, và sau 2000 bước, gradient descent ở mức 0.43, momentum 0.35 và Adam 0.12, nên chưa cái nào tới điểm cực tiểu. (b) Sau khi chuẩn hóa đặc trưng (trung bình 0, độ lệch chuẩn 1), cả ba đều tới điểm cực tiểu, momentum tới trước: phần dư của nó xuống dưới một phần triệu sau 45 bước. (c) Với đặc trưng thô, chỉ Adam có một khoảng rộng các learning rate làm loss giảm rõ rệt. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Gorman, Williams và Fraser (2014), chim cánh cụt quần đảo Palmer, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Tính tay hai bước của Adam {#two-steps-of-adam-by-hand}

Lấy thung lũng $$L(w) = (w - 3)^2$$ trong [[Gradient Descent]], có một tham số và điểm thấp nhất tại $$w = 3$$. Gradient của nó là $$L'(w) = 2(w - 3)$$. Bắt đầu tại $$w_0 = 0$$ với $$m_0 = v_0 = 0$$ và chọn $$\eta = 0.1$$, cùng các giá trị thường dùng $$\beta_1 = 0.9$$ và $$\beta_2 = 0.999$$.

**Bước 1.**

1. Gradient: $$g_1 = 2(0 - 3) = -6$$.
2. Các trung bình: $$m_1 = 0.1 \cdot (-6) = -0.6$$, trong đó 0.1 là $$1 - \beta_1$$, và $$v_1 = 0.001 \cdot 36 = 0.036$$, trong đó 0.001 là $$1 - \beta_2$$ và 36 là $$g_1^2$$.
3. Hiệu chỉnh độ chệch: $$\hat m_1 = -0.6/0.1 = -6$$; $$\hat v_1 = 0.036/0.001 = 36$$.
4. Bước: $$\eta\, \hat m_1/\sqrt{\hat v_1} = 0.1 \cdot (-6)/6 = -0.1$$. Lấy $$w_0 = 0$$ trừ đi số này, ta được $$w_1 = 0.1$$.

Ở bước đầu tiên, tỉ số luôn là $$\hat m_1/\sqrt{\hat v_1} = g_1/\lvert g_1 \rvert$$, tức 1 hoặc −1. Vậy bước đầu tiên có độ dài đúng bằng $$\eta$$, bất kể gradient là bao nhiêu. Nếu không hiệu chỉnh độ chệch, độ dài của nó sẽ là $$0.1 \cdot 0.6/\sqrt{0.036} = 0.316$$, lớn hơn ba lần.

**Bước 2.**

1. Gradient: $$g_2 = 2(0.1 - 3) = -5.8$$.
2. Các trung bình: $$m_2 = 0.9 \cdot (-0.6) + 0.1 \cdot (-5.8) = -1.12$$; $$v_2 = 0.999 \cdot 0.036 + 0.001 \cdot 33.64 = 0.069604$$, trong đó $$33.64 = 5.8^2$$.
3. Hiệu chỉnh độ chệch, với $$0.9^2 = 0.81$$ và $$0.999^2 = 0.998001$$: $$\hat m_2 = -1.12/(1 - 0.81) = -5.895$$; $$\hat v_2 = 0.069604/(1 - 0.998001) = 34.82$$, nên $$\sqrt{\hat v_2} = 5.901$$.
4. Bước: $$0.1 \cdot (-5.895)/5.901 = -0.0999$$, nên $$w_2 = 0.1999$$.

Giờ làm lại với $$L(w) = 100(w - 3)^2$$. Mọi gradient lớn gấp 100 lần, chẳng hạn $$g_1 = -600$$. Cả $$m$$ và $$\sqrt{v}$$ cũng lớn gấp 100 lần, và Adam đi qua đúng những điểm như trước, $$0.1$$ rồi $$0.1999$$. Gradient descent với $$\eta = 0.1$$ thì sẽ nhảy tới $$w_1 = 0.1 \cdot 6 = 0.6$$ với loss thứ nhất và tới $$w_1 = 0.1 \cdot 600 = 60$$ với loss thứ hai. Vậy với Adam, không cần đổi learning rate khi loss được nhân với một hệ số. Nhưng Adam cũng chỉ dịch chuyển khoảng $$\eta$$ mỗi bước khi điểm cực tiểu còn ở xa. Ở đây nó cần khoảng 40 bước để lần đầu tới được $$w = 3$$, rồi nó đi quá, vì $$m$$ vẫn còn chứa các gradient trước đó.

## AdamW {#adamw}

[[Regularization|Chính quy hóa L2]] giữ cho các trọng số nhỏ bằng cách cộng $$\tfrac{\lambda}{2}\lVert\theta\rVert^2$$ vào loss. (Ở đây $$\lambda$$ là độ mạnh của khoản phạt này, không phải độ cong.) Đạo hàm của nó là $$\lambda\theta$$, nên số này được cộng vào gradient. Với SGD thông thường, kết quả giống hệt **weight decay** (suy giảm trọng số): ở mỗi bước, trước hết nhân mọi trọng số với một số nhỏ hơn 1 một chút, rồi đi bước bình thường:

$$
\theta_t = \theta_{t-1} - \eta\,(g_t + \lambda\theta_{t-1}) = (1 - \eta\lambda)\,\theta_{t-1} - \eta\, g_t .
$$

Với Adam, hai thứ này không còn giống nhau nữa. Nếu $$\lambda\theta$$ được cộng vào gradient, nó đi vào $$m$$ và $$v$$ và bị chia cho $$\sqrt{\hat v}$$ như phần còn lại. Lấy hai tham số có cùng giá trị, một tham số có gradient điển hình cỡ 10 và một tham số có gradient cỡ 0.1. Phần suy giảm của tham số thứ nhất bị chia cho khoảng 10 và của tham số thứ hai bị chia cho khoảng 0.1, nên tham số thứ hai co lại mạnh hơn khoảng 100 lần. Đó không phải là mục đích của khoản phạt, vốn phải đối xử với cả hai như nhau.

**AdamW** (Loshchilov và Hutter, "Decoupled Weight Decay Regularization") giữ phần suy giảm tách khỏi gradient ("decoupled"). Nó được áp dụng trực tiếp lên trọng số và không bị chia cho $$\sqrt{\hat v_t}$$:

$$
\theta_t = \theta_{t-1} - \eta\left(\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda\, \theta_{t-1}\right) .
$$

Ở đây $$m$$ và $$v$$ được tính từ gradient của loss không có khoản phạt. Giờ đây phần suy giảm nhân mọi trọng số với cùng một hệ số $$1 - \eta\lambda$$ mỗi bước. Trong các thí nghiệm của bài báo, cách này cho lỗi thấp hơn trên dữ liệu test, và có thể chọn các giá trị tốt của $$\eta$$ và $$\lambda$$ độc lập với nhau hơn. AdamW đã trở thành optimizer thường dùng cho Transformer và cho phần lớn các lần huấn luyện lớn. Tuy vậy, một số mô hình ngôn ngữ lớn nhất gần đây dùng [Muon](#muon) cho các ma trận trọng số.

## Muon {#muon}

Hầu hết trọng số của một mạng nơ-ron được xếp thành các ma trận, mỗi lớp có một hoặc vài ma trận. Adam coi một ma trận như vậy là một danh sách các số riêng rẽ, nên nó không sửa được một thung lũng chạy chéo (xem [RMSProp](#rmsprop)). **Muon** ([Jordan và cộng sự, 2024](https://kellerjordan.github.io/posts/muon/)) xử lý cả ma trận $$W$$ như một khối. Ở mỗi bước:

1. Tính vận tốc như trong momentum. Nó có một con số cho mỗi trọng số, nên nó là một ma trận $$M$$ cùng kích thước với $$W$$.
2. Lấy SVD của nó, $$M = U \Sigma V^\top$$ ([[Singular Value Decomposition]]). $$U$$ và $$V$$ chứa các hướng mà $$M$$ tác động, còn các giá trị kỳ dị (singular value) trong $$\Sigma$$ cho biết nó tác động mạnh đến đâu theo từng hướng.
3. Bỏ $$\Sigma$$ đi và bước theo phần còn lại:

$$
W_t = W_{t-1} - \eta\, U V^\top .
$$

Bỏ $$\Sigma$$ cũng giống như đặt mọi giá trị kỳ dị bằng 1. Các hướng được giữ nguyên, nhưng bước đi mạnh như nhau theo mọi hướng. RMSProp làm cho bước của mọi tham số có độ lớn gần nhau; Muon làm điều đó cho các hướng của ma trận.

**Tính tay.** Lấy một trường hợp nhỏ có thung lũng chạy chéo. $$W$$ là một ma trận cỡ $$2 \times 2$$. Loss là tổng, trên hai cột $$w$$ của nó, của $$\tfrac12 w^\top A w$$, trong đó

$$
A = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix} .
$$

Các độ cong là các trị riêng của $$A$$: 3 theo $$(1, 1)/\sqrt2$$ và 1 theo $$(1, -1)/\sqrt2$$. Cả hai đều là hướng chéo. Gradient là $$AW$$, và loss thấp nhất tại $$W = 0$$. Xuất phát từ ma trận đơn vị, $$W_0 = I$$, nơi gradient chính là $$A$$, và đi bước đầu tiên:

- Gradient descent dịch chuyển $$-\eta A$$. Theo hướng dốc, nó đi xa gấp ba lần theo hướng thoải.
- Bước đầu tiên của Adam có độ dài $$\eta$$ cho mỗi phần tử, với dấu của gradient tương ứng. Mọi phần tử của $$A$$ đều dương, nên bước này bằng $$-\eta$$ nhân với ma trận toàn số 1. Các giá trị kỳ dị của nó là 2, theo hướng dốc, và 0, theo hướng thoải. Vậy không có gì dịch chuyển theo hướng thoải.
- Với Muon, ma trận này đối xứng và có các trị riêng dương, nên $$U$$ và $$V$$ bằng nhau và $$UV^\top = I$$. Bước này dẫn tới $$W_1 = (1 - \eta)\, I$$, đi thẳng về phía điểm cực tiểu $$W = 0$$.

**Tránh phải tính SVD.** Tính SVD ở mỗi bước sẽ chậm trên bộ xử lý đồ họa (GPU), vốn nhanh nhất ở phép nhân ma trận. Vì vậy Muon xấp xỉ $$UV^\top$$ chỉ bằng các phép nhân ma trận, với **phép lặp Newton–Schulz** (Newton–Schulz iteration). Trước hết chia $$M$$ cho một số để các giá trị kỳ dị của nó không vượt quá 1, và gọi kết quả là $$X$$. Rồi thay $$X$$ vài lần bằng $$\tfrac32 X - \tfrac12 X X^\top X$$. Mỗi lượt giữ nguyên $$U$$ và $$V$$ và biến mỗi giá trị kỳ dị $$s$$ thành $$\tfrac32 s - \tfrac12 s^3$$, gần 1 hơn. Chẳng hạn, 0.5 thành 0.688, rồi 0.869, 0.975 và 0.999. Muon dùng một công thức tương tự có lũy thừa bậc năm, được điều chỉnh để các giá trị nhỏ tăng nhanh hơn. Nó dừng sau khoảng năm lượt, khi các giá trị kỳ dị mới chỉ xấp xỉ 1. Muon lưu thêm một ma trận cho mỗi ma trận trọng số, còn Adam lưu thêm hai.

**Các optimizer cùng họ.** Shampoo ([Gupta và cộng sự, 2018](https://arxiv.org/abs/1802.09568)) và SOAP ([Vyas và cộng sự, 2024](https://arxiv.org/abs/2409.11321)) cũng xử lý ma trận như một khối. Chúng cộng dồn các tích $$GG^\top$$ và $$G^\top G$$ qua các bước, với $$G$$ là ma trận gradient. Các tích này đóng vai trò của trung bình bình phương gradient trong Adam. Muon không lưu chúng.

**Muon được dùng ở đâu.** Muon được dùng cho các ma trận trọng số bên trong mạng. Các ma trận ở đầu vào và ở đầu ra, cùng các tham số không phải ma trận, thường vẫn dùng AdamW, nên một lần huấn luyện dùng cả hai. Tính đến cuối năm 2026, một số mô hình ngôn ngữ thuộc hàng lớn nhất có trọng số được công bố miễn phí đã được huấn luyện bằng Muon hoặc một biến thể gần giống: Kimi K2 và GLM-4.5 năm 2025, GLM-5 và DeepSeek-V4 năm 2026. Những mô hình khác vẫn dùng AdamW, chẳng hạn Nemotron 3 Super (2026).

**Muon tiết kiệm được bao nhiêu** thì chưa rõ bằng. Một nghiên cứu điều chỉnh nó cho các mô hình lớn, bằng cách thêm weight decay như trong AdamW và chỉnh độ lớn của từng bước ([Liu và cộng sự, 2025](https://arxiv.org/abs/2502.16982)). Nghiên cứu này báo cáo rằng Muon cần khoảng một nửa lượng tính toán của AdamW để có cùng kết quả. Một nghiên cứu khác chọn thiết lập tốt nhất cho mọi optimizer trước khi so sánh ([Wen và cộng sự, 2025](https://arxiv.org/abs/2509.02046)). Nghiên cứu này thấy Muon nhanh hơn 1.4 lần với một mô hình 0.1 tỉ tham số và chỉ nhanh hơn 1.1 lần ở 1.2 tỉ.

## Adam trong thực tế {#adam-in-practice}

- **Thiết lập cho mô hình ngôn ngữ.** Các mô hình ngôn ngữ lớn thường được huấn luyện bằng AdamW với $$\beta_1 = 0.9$$ và $$\beta_2 = 0.95$$. Ví dụ, GPT-3, một mô hình ngôn ngữ ra đời năm 2020, dùng các giá trị này và weight decay 0.1. Với $$\beta_2 = 0.95$$, trung bình $$v$$ chỉ bao quát khoảng $$1/0.05 = 20$$ bước gần nhất thay vì 1000. Vì vậy nếu gradient đột ngột lớn lên, $$v$$ tăng nhanh và các bước không trở nên quá dài. Điều này giúp tránh những lần loss tăng vọt.
- **Warmup.** Trong những bước đầu tiên, $$\hat v$$ được ước lượng từ rất ít gradient, nên nó có thể khác xa độ lớn điển hình, và một số bước có thể quá dài. Cách khắc phục thường dùng là tăng chậm learning rate trong vài trăm hoặc vài nghìn bước đầu, rồi về sau giảm nó theo đường cosine hoặc đường thẳng ([[Stochastic Gradient Descent]]).
- **Những gì không nên áp weight decay.** Weight decay thường chỉ áp dụng cho các ma trận trọng số. Nó không áp dụng cho các hằng số mà một lớp cộng thêm (bias) và cho các hệ số co giãn có giá trị trung tính là 1, vì không có lý do gì để kéo chúng về 0.
- **Việc chọn ε có thể quan trọng.** Nếu gradient của một tham số nhỏ hơn nhiều so với $$\epsilon$$, thì $$\epsilon$$ là phần lớn hơn trong $$\sqrt{\hat v} + \epsilon$$. Khi đó phép chia là chia cho một số gần như không đổi, và bước đi lại tỉ lệ với gradient, như trong SGD với momentum. Điều này có thể xảy ra khi gradient rất nhỏ hoặc khi các con số được lưu bằng ít bit ([[Mixed-Precision Training|mixed precision]]). Vì vậy một số chương trình huấn luyện dùng giá trị khác $$10^{-8}$$.
- **Bộ nhớ.** Adam lưu thêm hai số, $$m$$ và $$v$$, cho mỗi tham số. Các mô hình lớn thường được huấn luyện bằng mixed precision. Phần lớn phép tính dùng các số ngắn 2 byte, còn một bản sao chính xác hơn của trọng số, $$m$$ và $$v$$ được giữ dưới dạng số dài 4 byte. Với mỗi tham số, đó là 2 byte cho trọng số, 2 byte cho gradient, và $$3 \times 4 = 12$$ byte cho bản sao chính xác, $$m$$ và $$v$$: tổng cộng 16. Với một mô hình 7 tỉ tham số, con số đó là 112 GB, chưa kể các kết quả trung gian. Một GPU có 80 GB bộ nhớ không chứa hết được, nên $$m$$, $$v$$ và bản trọng số chính xác thường là những thứ đầu tiên được chia cho nhiều GPU ([[Data Parallelism|ZeRO]]; [[FLOPs and Memory of a Transformer]]).
- **SGD vẫn được dùng.** Với mạng tích chập, một loại mạng thông dụng cho ảnh, SGD với momentum và các thiết lập được chọn kỹ thường có độ chính xác (accuracy) trên dữ liệu test ngang bằng hoặc hơn Adam. Với Transformer cho ảnh, kết quả lại khác. Trong một thí nghiệm của bài báo DeiT ([Touvron và cộng sự, 2020](https://arxiv.org/abs/2012.12877)), một mạng như vậy được huấn luyện trên ImageNet, một bộ ảnh gồm 1000 lớp. Với AdamW, nó phân loại đúng 81.8% ảnh test, và với SGD là 74.5%. Một cách giải thích là Transformer chứa những loại lớp rất khác nhau, có gradient với độ lớn khác nhau, và Adam điều chỉnh bước cho từng tham số.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với momentum $$\beta = 0.5$$ và gradient không đổi $$g = 2$$, hãy tính vận tốc ở ba bước đầu. Nó tiến tới giá trị nào, và sau ba bước với $$\eta = 0.1$$ tham số đã đi được bao xa?</summary>

Mỗi vận tốc mới bằng một nửa vận tốc cũ cộng với gradient: $$v_1 = 2$$, $$v_2 = 0.5 \times 2 + 2 = 3$$, $$v_3 = 0.5 \times 3 + 2 = 3.5$$. Nó tiến tới $$g/(1 - \beta) = 2/0.5 = 4$$. Tham số đã đi được $$0.1 \times (2 + 3 + 3.5) = 0.85$$. Gradient descent thông thường sẽ đi được $$3 \times 0.1 \times 2 = 0.6$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Ở bước đầu tiên của Adam, gradient của một tham số là $$0.002$$ và $$\eta = 0.01$$. Tham số di chuyển bao xa, và nếu không hiệu chỉnh độ chệch thì sẽ di chuyển bao xa (với $$\beta_1 = 0.9$$, $$\beta_2 = 0.999$$)?</summary>

Có hiệu chỉnh độ chệch thì $$\hat m_1 = g_1$$ và $$\sqrt{\hat v_1} = \lvert g_1 \rvert$$, nên bước đi đúng bằng $$\eta = 0.01$$, bất kể $$g_1$$ lớn hay nhỏ. Không hiệu chỉnh thì tỉ số là $$0.1\,g_1 / \sqrt{0.001\, g_1^2} = 0.1/0.0316 \approx 3.16$$, tức bước đi khoảng $$0.032$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Theo cách tính thông thường 16 byte mỗi tham số cho AdamW với mixed precision, trọng số, gradient và trạng thái optimizer của một mô hình 13 tỉ tham số cần bao nhiêu bộ nhớ?</summary>

$$13 \times 10^9 \times 16$$ byte $$= 208$$ GB, chưa kể các kết quả trung gian. Hai GPU, mỗi cái 80 GB, chỉ chứa được 160 GB. Trong 16 byte đó, 12 byte là bản sao chính xác của trọng số, $$m$$ và $$v$$, nên chia những thứ này cho nhiều GPU tiết kiệm được nhiều bộ nhớ nhất.

</details>

## Tìm hiểu thêm {#learn-more}

- [Distill, Why Momentum Really Works](https://distill.pub/2017/momentum/): toàn bộ bài viết; phân tích tương tác về momentum trên hàm bậc hai.
- [Sebastian Ruder, An overview of gradient descent optimization algorithms](https://www.ruder.io/optimizing-gradient-descent/): các mục về Momentum, Nesterov, Adagrad, RMSprop và Adam.
- [Dive into Deep Learning](https://d2l.ai/): chương Optimization Algorithms (các mục Momentum, Adam and AdamW, và Muon, kèm code).
- [Keller Jordan, Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/): bài viết gốc; phép cập nhật, phép lặp Newton–Schulz và mối liên hệ với Shampoo.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Gradient descent, heavy-ball momentum và Adam trên bài toán logistic regression dự đoán giới tính của 333 con chim cánh cụt từ bốn số đo (toàn bộ dữ liệu mỗi bước, xuất phát từ θ = 0). Mỗi optimizer được dùng learning rate tốt nhất của nó trong một dãy giá trị thử mà hai giá trị liền nhau chênh nhau khoảng 3 lần, và momentum còn được chọn β tốt nhất trong 0.5, 0.7 và 0.9.

(a) Đặc trưng giữ nguyên như khi ghi: cân nặng tính bằng gam lên tới hàng nghìn, độ dày mỏ cỡ hàng chục, và tính cả cột hệ số chặn thì số điều kiện của XᵀX vào khoảng 2 × 10¹⁰. Gradient descent và momentum phải dùng η ≈ 3 × 10⁻⁷ để không phân kỳ theo hướng cân nặng, và rồi gần như không nhúc nhích theo các hướng khác: sau 2000 bước, phần loss còn dư vẫn là 0.43 và 0.35, so với 0.45 lúc bắt đầu. Adam, vốn co giãn mỗi tọa độ theo độ lớn gradient của chính nó, giảm được xuống 0.12 (kèm những gai nhỏ do bước cố định), nhưng cũng không hội tụ.

(b) Sau khi chuẩn hóa, κ giảm xuống 25 và cả ba đều hội tụ: phần loss còn dư xuống dưới 10⁻⁶ sau 45 bước với momentum (β = 0.7), 76 bước với gradient descent và 104 bước với Adam.

(c) Với đặc trưng thô, gradient descent và momentum không có learning rate nào dùng được: mọi giá trị trên khoảng 10⁻⁶ đều kết thúc tệ hơn lúc bắt đầu. Adam cải thiện so với lúc bắt đầu với mọi η từ 10⁻⁹ đến 10⁻², rõ rệt nhất trong khoảng 10⁻⁴ đến 10⁻²: η của nó là độ dài bước theo đơn vị của tham số, chứ không phải hệ số nhân với những gradient có thang đo chênh lệch rất lớn. Co giãn riêng từng tham số giúp ích rất nhiều, nhưng không sửa được một thung lũng chạy chéo; chuẩn hóa đầu vào trước giúp mọi optimizer nhiều hơn.

</div>
