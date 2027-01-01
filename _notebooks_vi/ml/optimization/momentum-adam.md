---
title: Momentum and Adam
updated: 2027-01-01
order: 4
tags: [optimization]
aliases: [Adam, Momentum]
---

> **Vì sao quan trọng?** [[SGD]] thông thường đi zig-zag qua các thung lũng hẹp và bò chậm chạp dọc các vùng phẳng, và một learning rate duy nhất không thể hợp với mọi tham số khi gradient của chúng chênh nhau nhiều bậc độ lớn. Momentum giải quyết vấn đề thứ nhất bằng cách lấy trung bình các gradient trong quá khứ; Adam thêm vào một kích thước bước riêng cho từng tham số. AdamW, tức Adam với weight decay tách rời, là optimizer mặc định để huấn luyện [[Transformer]].

**Cần biết trước:** [[Gradient Descent]] · [[Stochastic Gradient Descent]] · [[Expectation and Variance]]<br>**Đọc tiếp:** [[Neural Networks]] · [[Transformer]]
{: .nb-path}

## Một kích thước bước trong thung lũng hẹp {#one-step-size-in-a-narrow-valley}

Nhớ lại cái bát thuôn dài trong [[Gradient Descent]], $$L(x, y) = \tfrac12 (x^2 + 10 y^2)$$, có độ cong 1 theo $$x$$ và 10 theo $$y$$. Gradient descent nhân sai số theo mỗi hướng với $$1 - \eta\lambda$$ sau mỗi bước, trong đó $$\lambda$$ là độ cong theo hướng đó. Vì vậy nó đi chậm trên cái bát này:

1. Hướng dốc giới hạn độ dài bước. Để ổn định, nó cần $$\eta < 2/10$$.
2. Hướng thoải phải dùng cùng $$\eta$$ đó. Ngay cả ở mức giới hạn, sai số của nó vẫn chỉ được nhân với $$1 - 0.2 = 0.8$$ sau mỗi bước.
3. Trong thực tế $$\eta$$ còn nhỏ hơn, để tránh zig-zag. Với $$\eta = 0.03$$, hệ số là 0.97, và sau 20 bước vẫn còn hơn một nửa sai số ($$0.97^{20} \approx 0.54$$).

Khoảng chênh giữa các độ cong, tức số điều kiện $$\kappa = \lambda_{\max}/\lambda_{\min}$$, quyết định chi phí: cần khoảng $$\kappa$$ bước để sai số giảm đi $$e \approx 2.7$$ lần ([[Convexity]]).

Hàm loss thực tế còn tệ hơn nhiều. $$\kappa$$ có thể lên tới hàng nghìn, và độ lớn gradient của các tham số khác nhau có thể chênh lệch rất xa. Trong một mô hình ngôn ngữ, một hàng embedding (dãy số đại diện cho một từ) có thể chỉ được dùng một lần mỗi batch, còn hệ số gain của lớp chuẩn hóa (một hệ số co giãn) được dùng ở mọi vị trí ([[Initialization and Normalization]]). Có hai ý tưởng giúp ích, và Adam kết hợp cả hai.

- Dùng **lịch sử** của gradient: hướng nào mà gradient cứ chỉ về cùng một phía thì đáng được bước dài hơn, hướng nào mà gradient liên tục đổi dấu thì nên bước ngắn hơn. Đó là momentum.
- Dùng **thang đo riêng cho từng tọa độ**: chia bước của mỗi tham số cho độ lớn điển hình của chính gradient của nó. Đó là RMSProp.

## Momentum {#momentum}

Giữ một vận tốc $$v$$, là tổng tích lũy của các gradient trong quá khứ, và bước theo nó:

$$
v_{t} = \beta\, v_{t-1} + g_t, \qquad \theta_{t} = \theta_{t-1} - \eta\, v_{t} ,
$$

với $$g_t = \nabla L(\theta_{t-1})$$ (hoặc một ước lượng trên mini-batch), $$v_0 = 0$$, learning rate $$\eta$$ và hệ số momentum $$\beta \in [0, 1)$$, thường là $$0.9$$. Hãy hình dung một hòn bi nặng lăn trên địa hình của loss: gradient là lực tác dụng, còn $$\beta$$ đóng vai trò "một trừ ma sát". Với $$\beta = 0$$, đây chính là gradient descent thông thường.

### Gradient nhất quán thì cộng dồn, gradient dao động thì triệt tiêu {#consistent-gradients-add-up-oscillating-ones-cancel}

Khai triển công thức truy hồi:

$$
v_t = g_t + \beta\, g_{t-1} + \beta^2 g_{t-2} + \dots = \sum_{k=0}^{t-1} \beta^k\, g_{t-k} .
$$

Vận tốc là tổng có trọng số của mọi gradient trong quá khứ, với trọng số giảm theo cấp số nhân. Hai trường hợp sau cho thấy điều đó có tác dụng gì.

- **Gradient không đổi** $$g$$ (một con dốc thoai thoải và dài). Tổng tiến tới $$g\,(1 + \beta + \beta^2 + \dots) = g/(1 - \beta)$$. Với $$\beta = 0.9$$, bước đi trở nên **lớn gấp 10 lần** so với gradient descent thông thường. Các hướng phẳng và nhất quán được tăng tốc.
- **Gradient đổi dấu luân phiên** $$+g, -g, +g, \dots$$ (nảy qua lại hai bên thung lũng). Tổng tiến tới $$g\,(1 - \beta + \beta^2 - \dots) = g/(1 + \beta)$$, khoảng $$0.53\,g$$ với $$\beta = 0.9$$. Các hướng dao động bị giảm chấn.

Trong thung lũng hẹp, đây đúng là điều ta cần: hướng $$x$$ thoải được đẩy đều đặn và tăng tốc, trong khi hướng $$y$$, nơi gradient đổi dấu mỗi khi bước lặp vượt qua thung lũng, được làm dịu lại.

<figure class="nb-fig">
<div class="nb-widget" data-widget="gradient-descent" data-config='{"a":1,"b":10,"lr":0.03,"momentum":0.7,"steps":40}'></div>
<figcaption>Thử xem: cái bát thuôn dài L = ½(x² + 10y²) trong [[Gradient Descent]], với η = 0.03 và 40 bước. Với momentum β = 0.7, loss kết thúc ở gần 5·10⁻⁶; đặt β về 0 thì gradient descent thông thường vẫn còn ở 0.7, đang bò dọc hướng x thoải. Đẩy β lên 0.9 thì đường đi vọt quá và xoắn ốc, kết thúc ở 0.3: momentum quá nhiều. Momentum cũng chịu được bước lớn hơn: heavy-ball momentum ổn định tới η = 2(1 + β)/10, tức 0.34 với β = 0.7, so với 0.2 của gradient descent thông thường.</figcaption>
</figure>

### Momentum giúp được bao nhiêu {#how-much-momentum-helps}

Momentum giúp nhiều nhất khi thung lũng hẹp. Với thiết lập tốt nhất, số bước tăng theo $$\sqrt\kappa$$ thay vì $$\kappa$$. Với $$\kappa = 100$$:

| Phương pháp | Hệ số nhân sai số mỗi bước | Số bước để giảm sai số đi $$10^6$$ lần |
|---|---|---|
| gradient descent thông thường tốt nhất | 0.980 | 691 |
| momentum tốt nhất | 0.818 | 69 |

Các số bước này chỉ tính theo tốc độ về lâu dài. Chạy thật với momentum từ trạng thái đứng yên thì cần khoảng 90 bước, vì những bước đầu chậm hơn.

**Các tốc độ này từ đâu ra.** Trên hàm bậc hai, ta có thể phân tích chính xác (heavy-ball method của Polyak, tức phương pháp "hòn bi nặng"). Dọc theo một hướng riêng có độ cong $$\lambda$$, cặp (sai số hiện tại, sai số bước trước) biến đổi theo một ma trận $$2 \times 2$$ cố định, và phương pháp hội tụ khi các trị riêng của ma trận này có độ lớn nhỏ hơn 1. Từ đó ra được khoảng ổn định đã nêu trong chú thích widget, $$\eta < 2(1 + \beta)/\lambda_{\max}$$: momentum chịu được bước lớn hơn. Lựa chọn tốt nhất là

$$
\eta = \frac{4}{\big(\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}}\big)^2}, \qquad \beta = \left(\frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}\right)^2 .
$$

Khi đó, về lâu dài, sai số co lại theo hệ số $$(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$$ mỗi bước theo mọi hướng, so với $$(\kappa - 1)/(\kappa + 1)$$ của gradient descent thông thường tốt nhất.

Với $$\kappa = 100$$, $$\beta$$ tối ưu là $$0.67$$. Với gradient mini-batch có nhiễu, lý thuyết không còn gọn gàng như vậy, và $$0.9$$ là giá trị mặc định tiêu chuẩn.

### Nesterov momentum {#nesterov-momentum}

Một thay đổi nhỏ: tính gradient tại nơi hòn bi sắp tới, thay vì tại nơi nó đang đứng:

$$
v_t = \beta\, v_{t-1} + \nabla L\big(\theta_{t-1} - \eta\beta\, v_{t-1}\big), \qquad \theta_t = \theta_{t-1} - \eta\, v_t .
$$

Nếu momentum sắp đưa bước lặp vượt qua đáy thung lũng, gradient "nhìn trước" đã chỉ ngược lại và phanh sớm hơn. Với các hàm lồi trơn, phương pháp Nesterov đạt tốc độ tối ưu trong số các phương pháp bậc nhất; trong deep learning, khác biệt so với heavy-ball momentum thường nhỏ.

**Lưu ý về quy ước.** Nhiều bài báo viết momentum dưới dạng trung bình, $$m_t = \beta m_{t-1} + (1 - \beta) g_t$$. Đó vẫn là cùng một phương pháp, chỉ là vận tốc được nhân với $$1 - \beta$$, nên learning rate phải lớn hơn $$1/(1 - \beta)$$ lần (gấp 10 lần với $$\beta = 0.9$$) để cho kết quả như nhau. SGD của PyTorch dùng dạng tổng ở trên.

## RMSProp {#rmsprop}

Momentum vẫn dùng một learning rate cho mọi tham số. Nhưng trên cái bát, gradient theo $$y$$ là $$10y$$ còn theo $$x$$ là $$x$$: gradient của mỗi tọa độ mang theo độ cong của chính nó như một hệ số tỷ lệ. Hãy chia bớt hệ số đó đi. Giữ một trung bình trượt của **bình phương** gradient cho từng tọa độ, và chia cho căn bậc hai của nó:

$$
s_t = \rho\, s_{t-1} + (1 - \rho)\, g_t^2, \qquad \theta_t = \theta_{t-1} - \eta\, \frac{g_t}{\sqrt{s_t} + \epsilon} ,
$$

trong đó bình phương, căn và phép chia đều thực hiện theo từng phần tử, $$\rho$$ vào khoảng 0.9 đến 0.99, và $$\epsilon$$ (ví dụ $$10^{-8}$$) tránh chia cho 0. $$\sqrt{s_t}$$ là căn bậc hai của trung bình bình phương (root-mean-square, RMS) của các gradient gần đây, nên mới có tên như vậy.

Tác dụng của nó: tọa độ nào có gradient luôn lớn sẽ bị thu nhỏ bước; tọa độ nào có gradient rất nhỏ sẽ được phóng to bước. Tỷ số $$g_t/\sqrt{s_t}$$ có bậc độ lớn cỡ 1 với mọi tọa độ, nên mọi tham số dịch chuyển khoảng $$\eta$$ mỗi bước. Phương pháp tiền thân của nó, **Adagrad**, chia cho căn bậc hai của *tổng* mọi bình phương gradient trong quá khứ, khiến bước đi cứ nhỏ dần mãi; điều này hợp với các bài toán lồi thưa nhưng làm các lần huấn luyện deep learning dài bị chững lại, và cơ chế quên theo hàm mũ của RMSProp tránh được chuyện đó.

Hạn chế của cách co giãn này: chia cho một độ lớn riêng theo từng tọa độ chỉ là xấp xỉ đường chéo thô của việc chia cho độ cong ([[Taylor Series]]). Nó xử lý được các tọa độ có thang đo khác nhau, nhưng không xử lý được một thung lũng hẹp theo hướng chéo, tức hướng trộn lẫn các tọa độ.

## Adam {#adam}

Adam kết hợp hai ý tưởng trên. Với mỗi tham số, nó giữ hai trung bình trượt:

- $$m_t$$, trung bình của các gradient gần đây (moment bậc một). Nó cho biết gradient vẫn chỉ về phía nào, như trong momentum.
- $$v_t$$, trung bình của bình phương các gradient gần đây (moment bậc hai). Căn bậc hai của nó cho biết gradient thường lớn cỡ nào, như trong RMSProp. Chữ $$v$$ này không phải là vận tốc trong phần momentum.

Viết bằng ký hiệu,

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1)\, g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2)\, g_t^2 ,
$$

Cả hai trung bình đều bắt đầu từ 0, nên lúc đầu chúng quá nhỏ. Adam hiệu chỉnh điều này bằng một phép chia (giải thích ở [phần dưới](#why-bias-correction)):

$$
\hat m_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat v_t = \frac{v_t}{1 - \beta_2^t} ,
$$

Sau đó mỗi tham số bước theo gradient trung bình của nó, chia cho độ lớn thường gặp của gradient:

$$
\theta_t = \theta_{t-1} - \eta\, \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} .
$$

Giá trị mặc định trong bài báo là $$\beta_1 = 0.9$$, $$\beta_2 = 0.999$$, $$\epsilon = 10^{-8}$$. $$\hat m_t$$ ước lượng gradient trung bình $$\mathbb{E}[g]$$ và $$\hat v_t$$ ước lượng bình phương gradient trung bình $$\mathbb{E}[g^2]$$ ([[Expectation and Variance]]), mỗi đại lượng tính trên khoảng $$1/(1 - \beta)$$ bước gần nhất: 10 bước với $$\beta_1$$, 1000 bước với $$\beta_2$$.

### Vì sao cần hiệu chỉnh độ chệch {#why-bias-correction}

Cả hai trung bình đều bắt đầu từ 0, nên lúc đầu chúng quá nhỏ. Nếu gradient không đổi, $$g_t = g$$, thì

$$
m_t = (1 - \beta_1)\big(g + \beta_1 g + \dots + \beta_1^{t-1} g\big) = (1 - \beta_1^t)\, g .
$$

Điều tương tự cũng đúng theo kỳ vọng với gradient ngẫu nhiên có phân phối không đổi theo thời gian. Chia cho $$1 - \beta_1^t$$ loại bỏ đúng phần bị co này. Nó quan trọng nhất với $$v$$: với $$\beta_2 = 0.999$$, sau 10 bước thì $$1 - \beta_2^{10} \approx 0.01$$, nên $$v_t$$ chưa hiệu chỉnh nhỏ đi 100 lần và bước $$\hat m/\sqrt{v}$$ lớn gấp khoảng 10 lần. Khi $$t$$ tăng, các hệ số hiệu chỉnh tiến về 1 và biến mất.

### Ý nghĩa của phép cập nhật {#what-the-update-means}

Bỏ qua $$\epsilon$$. Bước cho mỗi tọa độ bằng $$\eta$$ nhân với

$$
\frac{\hat m_t}{\sqrt{\hat v_t}} \approx \frac{\mathbb{E}[g]}{\sqrt{\mathbb{E}[g^2]}} .
$$

Hai ví dụ cho thấy tỷ số này làm gì:

| Gradient qua bốn bước | $$\mathbb{E}[g]$$ | $$\mathbb{E}[g^2]$$ | Tỷ số |
|---|---|---|---|
| 1, 1, 1, 1 | 1 | 1 | 1 |
| 3, −1, 3, −1 | 1 | 5 | 0.45 |

Cả hai có cùng gradient trung bình. Gradient thứ hai liên tục đổi hướng, nên tham số của nó đi những bước ngắn hơn một nửa.

Tổng quát, $$\mathbb{E}[g^2] = (\mathbb{E}[g])^2 + \mathrm{Var}[g]$$, nên tỷ số này có độ lớn nhiều nhất là khoảng 1, và chỉ gần 1 khi gradient nhất quán qua các bước (trung bình lớn so với nhiễu). Khi gradient chủ yếu là nhiễu, trung bình nhỏ so với RMS và bước đi co lại. Vì vậy:

- mỗi tham số dịch chuyển nhiều nhất khoảng $$\eta$$ mỗi bước, nên $$\eta$$ là một độ dài bước tính theo **đơn vị của tham số**, chứ không phải hệ số nhân với gradient;
- phép cập nhật **bất biến khi co giãn loss**: nhân $$L$$ với 100 thì $$m$$ tăng 100 lần, $$\sqrt v$$ cũng vậy, và bước đi không đổi;
- các tọa độ nhiễu tự động bị giảm chấn, như có sẵn một tỷ số tín hiệu trên nhiễu bên trong bước đi.

Hình 1 cho thấy hệ quả trên cái bát. Vì mọi tọa độ đều dịch chuyển khoảng $$\eta$$, những bước đầu của Adam đi chéo, với cùng tốc độ theo $$x$$ và $$y$$, thay vì lao thẳng xuống sườn dốc. Nó tới vùng đáy rất nhanh, nhưng sau đó, với $$\eta$$ cố định, nó vẫn tiếp tục bước những bước cỡ $$\eta$$ và đi vòng quanh điểm cực tiểu. Đó là lý do Adam thường được dùng kèm một lịch giảm dần $$\eta$$ (learning rate schedule) ([[Stochastic Gradient Descent]]).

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
<figcaption>Hình 1. Bốn mươi bước của ba optimizer trên L = ½(x² + 10y²) từ điểm (−4, 2.5). Gradient descent (xanh dương) lao xuống theo hướng y dốc trước rồi bò dọc theo x, kết thúc ở loss 0.70. Momentum (xanh lá) vọt quá theo y nhưng chạy nhanh dọc x và kết thúc ở gần 5·10⁻⁶. Adam (cam) di chuyển cả hai tọa độ với tốc độ gần như nhau, nên nó đi chéo; với η = 0.3 cố định, sau đó nó đi vòng quanh điểm cực tiểu và kết thúc ở loss 0.14.</figcaption>
</figure>

Cái bát chỉ là đồ chơi. Hình 2 chạy cùng ba optimizer đó trên một bài toán thật, nơi bài toán có điều kiện xấu (ill-conditioned) chỉ vì một lý do rất bình thường là đơn vị đo: logistic regression trên số đo chim cánh cụt được ghi bằng milimét và gam.

<figure class="nb-fig">
<img src="/assets/img/notebook/momentum-adam-penguins.png" alt="Ba ô hình cho bài toán logistic regression dự đoán giới tính chim cánh cụt từ chiều dài mỏ, độ dày mỏ, chiều dài vây và cân nặng, dùng toàn bộ dữ liệu mỗi bước, xuất phát từ trọng số bằng 0. a: phần loss còn dư (so với cực tiểu) trên thang log qua 2000 bước với đặc trưng thô; gradient descent (xanh dương) và momentum (xanh lá) đi ngang gần mức ban đầu khoảng 0.45 sau một lần giảm ngắn lúc đầu, còn Adam (cam) tiếp tục giảm tới khoảng 0.12, kèm những gai nhỏ. b: tương tự với đặc trưng đã chuẩn hóa qua 300 bước; cả ba đều giảm nhiều bậc độ lớn, momentum nhanh nhất, rồi đến gradient descent, rồi Adam. c: phần loss còn dư sau 2000 bước theo learning rate từ 10 mũ trừ 9 đến 1, với đặc trưng thô; gradient descent và momentum gần như không cải thiện khi dưới khoảng 3 nhân 10 mũ trừ 7 và bùng nổ ngay phía trên mức đó, trong khi Adam cải thiện trên một dải learning rate rộng tới 10 mũ trừ 2, với giá trị tốt nhất gần 3 nhân 10 mũ trừ 3." loading="lazy">
<figcaption>Hình 2. Ba optimizer trên một bài toán thật, mỗi cái dùng learning rate tốt nhất của nó: dự đoán giới tính của 333 con chim cánh cụt từ bốn số đo. (a) Đặc trưng giữ đơn vị gốc, cái cỡ hàng nghìn, cái cỡ hàng chục: gradient descent và momentum gần như không nhúc nhích, Adam đi xa hơn nhiều nhưng không hội tụ. (b) Sau khi chuẩn hóa đặc trưng, cả ba đều hội tụ, momentum về trước (45 bước). (c) Với đặc trưng thô, chỉ Adam có một khoảng rộng các learning rate dùng được. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Gorman, Williams và Fraser (2014), chim cánh cụt quần đảo Palmer, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Tính tay hai bước của Adam {#two-steps-of-adam-by-hand}

Tìm cực tiểu của $$L(w) = (w - 3)^2$$ từ $$w_0 = 0$$ với $$\eta = 0.1$$, $$\beta_1 = 0.9$$, $$\beta_2 = 0.999$$. Gradient là $$L'(w) = 2(w - 3)$$.

**Bước 1.**

1. Gradient: $$g_1 = 2(0 - 3) = -6$$.
2. Các moment: $$m_1 = 0.1 \cdot (-6) = -0.6$$; $$v_1 = 0.001 \cdot 36 = 0.036$$.
3. Hiệu chỉnh độ chệch: $$\hat m_1 = -0.6/0.1 = -6$$; $$\hat v_1 = 0.036/0.001 = 36$$.
4. Bước: $$\eta\, \hat m_1/\sqrt{\hat v_1} = 0.1 \cdot (-6)/6 = -0.1$$, nên $$w_1 = 0.1$$.

Bước đầu tiên đúng bằng $$\eta$$ nhân với dấu của gradient: $$\hat m_1/\sqrt{\hat v_1} = g_1/\lvert g_1 \rvert$$. Nếu không hiệu chỉnh độ chệch, bước này sẽ là $$0.1 \cdot 0.6/\sqrt{0.036} = 0.316$$, lớn hơn ba lần, và $$\beta_2$$ càng lớn thì chênh lệch càng nhiều.

**Bước 2.**

1. Gradient: $$g_2 = 2(0.1 - 3) = -5.8$$.
2. Các moment: $$m_2 = 0.9 \cdot (-0.6) + 0.1 \cdot (-5.8) = -1.12$$; $$v_2 = 0.999 \cdot 0.036 + 0.001 \cdot 33.64 = 0.069604$$.
3. Hiệu chỉnh độ chệch: $$\hat m_2 = -1.12/(1 - 0.81) = -5.895$$; $$\hat v_2 = 0.069604/(1 - 0.998001) = 34.82$$, nên $$\sqrt{\hat v_2} = 5.901$$.
4. Bước: $$0.1 \cdot (-5.895)/5.901 = -0.0999$$, nên $$w_2 = 0.1999$$.

Giờ làm lại với $$L(w) = 100(w - 3)^2$$: mọi gradient lớn hơn 100 lần ($$g_1 = -600$$), $$m$$ tăng 100 lần và $$\sqrt{v}$$ cũng vậy, và các bước lặp giống hệt trước, $$0.1$$ rồi $$0.1999$$. Ngược lại, gradient descent với $$\eta = 0.1$$ sẽ nhảy tới $$w_1 = 0.6$$ với loss thứ nhất và tới $$w_1 = 60$$ với loss thứ hai. Adam không nhạy với thang đo của gradient; cái giá là nó chỉ dịch chuyển khoảng $$\eta$$ mỗi bước kể cả khi còn ở xa điểm cực tiểu (ở đây nó cần khoảng 40 bước để lần đầu chạm tới $$w = 3$$, rồi vọt quá).

## AdamW {#adamw}

[[Regularization|Chính quy hóa L2]] cộng $$\tfrac{\lambda}{2}\lVert\theta\rVert^2$$ vào loss, tức là cộng $$\lambda\theta$$ vào gradient. Với SGD thông thường, điều này giống hệt **weight decay** (suy giảm trọng số), tức là thu nhỏ trọng số theo một hệ số cố định sau mỗi bước:

$$
\theta_t = \theta_{t-1} - \eta\,(g_t + \lambda\theta_{t-1}) = (1 - \eta\lambda)\,\theta_{t-1} - \eta\, g_t .
$$

Với Adam, hai thứ này không còn giống nhau nữa. Nếu $$\lambda\theta$$ được cộng vào gradient, nó đi vào $$m$$ và $$v$$ và bị chia cho $$\sqrt{\hat v}$$ như mọi thứ khác. Một tham số có gradient lớn thì $$\sqrt{\hat v}$$ lớn, nên phần suy giảm của nó bị chia nhỏ đi và nó gần như không được chính quy hóa; một tham số có gradient rất nhỏ thì lại bị suy giảm mạnh. Cuối cùng, độ mạnh của chính quy hóa lại phụ thuộc vào thống kê của gradient, điều mà chẳng ai mong muốn.

**AdamW** (Loshchilov và Hutter, "Decoupled Weight Decay Regularization") áp dụng phần suy giảm trực tiếp lên trọng số, nằm ngoài phép co giãn thích nghi:

$$
\theta_t = \theta_{t-1} - \eta\left(\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda\, \theta_{t-1}\right) ,
$$

với $$m$$ và $$v$$ chỉ được tính từ gradient của loss. Giờ đây mọi trọng số đều co lại theo cùng một hệ số $$1 - \eta\lambda$$ mỗi bước. Trên thực nghiệm, cách này tổng quát hóa tốt hơn và giúp tinh chỉnh learning rate và weight decay riêng rẽ dễ hơn; nó là optimizer tiêu chuẩn cho Transformer và cho phần lớn các lần huấn luyện quy mô lớn, dù một số mô hình ngôn ngữ lớn nhất gần đây dùng [Muon](#muon) cho các ma trận trọng số.

## Muon {#muon}

Adam coi một ma trận trọng số là một danh sách các số riêng rẽ, nên nó không xử lý được một thung lũng hẹp theo hướng chéo (xem [RMSProp](#rmsprop)). **Muon** ([Jordan và cộng sự, 2024](https://kellerjordan.github.io/posts/muon/)) co giãn cả ma trận cùng một lúc:

1. Giữ momentum của gradient, dưới dạng một ma trận $$M$$.
2. Lấy SVD của nó, $$M = U \Sigma V^\top$$ ([[Singular Value Decomposition]]). $$U$$ và $$V$$ chứa các hướng mà $$M$$ tác động, còn các giá trị kỳ dị (singular value) trong $$\Sigma$$ cho biết nó tác động mạnh đến đâu theo từng hướng.
3. Bỏ $$\Sigma$$ đi rồi bước:

$$
W_t = W_{t-1} - \eta\, U V^\top .
$$

Việc bỏ $$\Sigma$$ đưa mọi giá trị kỳ dị về 1. Các hướng được giữ nguyên, và bước đi mạnh như nhau theo mọi hướng.

**Tính tay.** Hãy xoay nghiêng cái bát. Với mỗi cột $$w$$ của một ma trận cỡ $$2 \times 2$$, ký hiệu $$W$$, đặt loss bằng $$\tfrac12 w^\top A w$$, trong đó

$$
A = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix} .
$$

Độ cong là 3 theo $$(1, 1)/\sqrt2$$ và 1 theo $$(1, -1)/\sqrt2$$, cả hai đều là hướng chéo. Gradient là $$AW$$ và điểm cực tiểu là $$W = 0$$. Xuất phát từ $$W_0 = I$$, nơi gradient chính là $$A$$.

- Gradient descent bước theo $$A$$: bước theo hướng dốc dài gấp ba lần bước theo hướng thoải.
- Bước đầu tiên của Adam bằng $$\eta$$ nhân với dấu của từng phần tử, ở đây là ma trận toàn số 1. Các giá trị kỳ dị của nó là 2 và 0, nên hướng thoải hoàn toàn không nhúc nhích.
- Bước đầu tiên của Muon có $$UV^\top = I$$, nên $$W_1 = (1 - \eta)\, I$$: từ điểm xuất phát này, nó đi thẳng về phía điểm cực tiểu.

**Tránh phải tính SVD.** Tính SVD ở mỗi bước sẽ chậm trên GPU, nên Muon xấp xỉ $$UV^\top$$ chỉ bằng các phép nhân ma trận, với **phép lặp Newton–Schulz** (Newton–Schulz iteration). Co giãn $$M$$ để các giá trị kỳ dị của nó không vượt quá 1, rồi lặp lại $$X \leftarrow \tfrac32 X - \tfrac12 X X^\top X$$. Mỗi lượt giữ nguyên $$U$$ và $$V$$ và biến mỗi giá trị kỳ dị $$s$$ thành $$\tfrac32 s - \tfrac12 s^3$$, đẩy nó về phía 1: 0.5 thành 0.688, rồi 0.869, 0.975 và 0.999. Muon dùng một phiên bản bậc năm đã được tinh chỉnh và dừng sau khoảng năm lượt, khi các giá trị kỳ dị mới chỉ xấp xỉ 1. Nó lưu thêm một ma trận cho mỗi ma trận trọng số, trong khi Adam lưu thêm hai.

**Các optimizer cùng họ.** Shampoo ([Gupta và cộng sự, 2018](https://arxiv.org/abs/1802.09568)) và SOAP ([Vyas và cộng sự, 2024](https://arxiv.org/abs/2409.11321)) cũng co giãn cả ma trận. Chúng tích lũy $$GG^\top$$ và $$G^\top G$$ qua các bước, với $$G$$ là ma trận gradient: một phiên bản ma trận của $$v$$ trong Adam. Muon chỉ giữ momentum.

**Muon được dùng ở đâu.** Muon dành cho ma trận trọng số của các lớp ẩn. Embedding, lớp đầu ra, bias và các hệ số gain của lớp chuẩn hóa thường vẫn dùng AdamW, nên một lần huấn luyện dùng cả hai. Tính đến cuối năm 2026, một số mô hình ngôn ngữ mở thuộc hàng lớn nhất đã được pretrain bằng Muon hoặc một biến thể gần giống: Kimi K2 và GLM-4.5 năm 2025, GLM-5 và DeepSeek-V4 năm 2026. Những mô hình khác vẫn dùng AdamW, chẳng hạn Nemotron 3 Super (2026).

**Muon tiết kiệm được bao nhiêu** thì chưa ngã ngũ. Nghiên cứu đưa Muon lên quy mô lớn, bằng cách thêm weight decay kiểu AdamW và co giãn lại từng bước cập nhật ([Liu và cộng sự, 2025](https://arxiv.org/abs/2502.16982)), báo cáo hiệu quả tính toán gấp khoảng hai lần AdamW. Một so sánh có tinh chỉnh mọi optimizer ([Wen và cộng sự, 2025](https://arxiv.org/abs/2509.02046)) thì thấy mức tăng tốc là 1.4 lần ở 0.1 tỷ tham số và chỉ còn 1.1 lần ở 1.2 tỷ.

## Adam trong thực tế {#adam-in-practice}

- **Thiết lập cho LLM.** Pretraining mô hình ngôn ngữ lớn thường dùng AdamW với $$\beta_1 = 0.9$$ và $$\beta_2 = 0.95$$ thay vì 0.999; ví dụ GPT-3 dùng $$\beta_2 = 0.95$$ và weight decay 0.1. Trí nhớ ngắn hơn cho $$v$$ giúp kích thước bước phản ứng nhanh hơn khi độ lớn gradient thay đổi đột ngột, giúp hạn chế những lần loss tăng vọt (loss spike).
- **Warmup.** Trong những bước đầu tiên, $$\hat v$$ được ước lượng từ rất ít gradient, và những bước cập nhật lớn lúc đầu có thể làm mất ổn định quá trình huấn luyện. Tăng dần learning rate (warmup) trong vài trăm hoặc vài nghìn bước đầu, sau đó giảm theo hàm cosine hoặc tuyến tính, là cách làm tiêu chuẩn ([[Stochastic Gradient Descent]]).
- **Những gì không nên áp weight decay.** Weight decay thường không áp dụng cho bias và các hệ số gain của lớp chuẩn hóa, vì chẳng có lý do gì để kéo chúng về 0.
- **ε quan trọng khi dùng độ chính xác thấp.** $$\epsilon$$ đặt ra một mức sàn cho mẫu số. Nếu gradient rất nhỏ, như có thể xảy ra với [[Mixed-Precision Training|mixed precision]], $$\epsilon = 10^{-8}$$ có thể lấn át $$\sqrt{\hat v}$$ và âm thầm biến Adam thành SGD với các tham số đó; một số codebase có tinh chỉnh giá trị này.
- **Bộ nhớ.** Adam lưu thêm hai số cho mỗi tham số. Với huấn luyện mixed precision, cách tính thông thường là 16 byte mỗi tham số: 2 cho trọng số bf16, 2 cho gradient bf16, và 12 cho bản trọng số chính fp32, $$m$$ và $$v$$. Với một mô hình 7 tỷ tham số, con số đó là 112 GB, chưa tính activation, và đó là lý do trạng thái của optimizer là thứ đầu tiên được chia nhỏ (shard) ra nhiều GPU ([[Data Parallelism|ZeRO]]; [[FLOPs and Memory of a Transformer]]).
- **SGD vẫn có chỗ đứng.** Với các mạng tích chập như ResNet, SGD với momentum được tinh chỉnh kỹ thường cho accuracy trên tập test ngang bằng hoặc hơn Adam. Vision Transformer thì khác: trong thí nghiệm ablation của bài báo DeiT ([Touvron và cộng sự, 2020](https://arxiv.org/abs/2012.12877)), một mô hình huấn luyện từ đầu trên ImageNet đạt top-1 accuracy 81.8% với AdamW và 74.5% với SGD. Ưu thế của Adam là ít kén thiết lập (robust): nó chạy tốt trên những lớp rất khác nhau (embedding, attention, chuẩn hóa) chỉ với một learning rate, và đó là lý do nó thống trị với Transformer.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với momentum $$\beta = 0.5$$ và gradient không đổi $$g = 2$$, hãy tính vận tốc ở ba bước đầu. Nó tiến tới giá trị nào, và sau ba bước với $$\eta = 0.1$$ tham số đã đi được bao xa?</summary>

$$v_1 = 2$$, $$v_2 = 0.5 \times 2 + 2 = 3$$, $$v_3 = 0.5 \times 3 + 2 = 3.5$$, tiến tới $$g/(1 - \beta) = 4$$. Tham số đã đi được $$0.1 \times (2 + 3 + 3.5) = 0.85$$, so với $$0.6$$ của gradient descent thông thường.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Ở bước đầu tiên của Adam, gradient của một tham số là $$0.002$$ và $$\eta = 0.01$$. Tham số di chuyển bao xa, và nếu không hiệu chỉnh độ chệch thì sẽ di chuyển bao xa (với $$\beta_1 = 0.9$$, $$\beta_2 = 0.999$$)?</summary>

Có hiệu chỉnh độ chệch thì $$\hat m_1 = g_1$$ và $$\sqrt{\hat v_1} = \lvert g_1 \rvert$$, nên bước đi đúng bằng $$\eta = 0.01$$, bất kể $$g_1$$ lớn hay nhỏ. Không hiệu chỉnh thì tỉ số là $$0.1\,g_1 / \sqrt{0.001\, g_1^2} = 0.1/0.0316 \approx 3.16$$, tức bước đi khoảng $$0.032$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Theo cách tính thông thường 16 byte mỗi tham số cho AdamW với mixed precision, trọng số, gradient và trạng thái optimizer của một mô hình 13 tỷ tham số cần bao nhiêu bộ nhớ?</summary>

$$13 \times 10^9 \times 16$$ byte $$= 208$$ GB, chưa tính activation: nhiều hơn dung lượng của hai GPU 80 GB. Trong 16 byte đó, 12 byte là bản trọng số chính fp32, $$m$$ và $$v$$, và đó là lý do trạng thái optimizer được chia nhỏ ra các GPU trước tiên.

</details>

## Tìm hiểu thêm {#learn-more}

- [Distill, Why Momentum Really Works](https://distill.pub/2017/momentum/): toàn bộ bài viết; phân tích tương tác về momentum trên hàm bậc hai.
- [Sebastian Ruder, An overview of gradient descent optimization algorithms](https://www.ruder.io/optimizing-gradient-descent/): các mục về Momentum, Nesterov, Adagrad, RMSprop và Adam.
- [Dive into Deep Learning](https://d2l.ai/): chương Optimization Algorithms (các mục Momentum, Adam and AdamW, và Muon, kèm code).
- [Keller Jordan, Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/): bài viết gốc; phép cập nhật, phép lặp Newton–Schulz và mối liên hệ với Shampoo.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Gradient descent, heavy-ball momentum và Adam trên bài toán logistic regression dự đoán giới tính của 333 con chim cánh cụt từ bốn số đo (toàn bộ dữ liệu mỗi bước, xuất phát từ θ = 0). Mỗi optimizer được dùng learning rate tốt nhất của nó trên một lưới giá trị cách nhau nửa bậc thập phân, và momentum còn được chọn β tốt nhất trong 0.5, 0.7 và 0.9.

(a) Đặc trưng giữ nguyên như khi ghi: cân nặng tính bằng gam lên tới hàng nghìn, độ dày mỏ cỡ hàng chục, và tính cả cột hệ số chặn thì số điều kiện của XᵀX vào khoảng 2 × 10¹⁰. Gradient descent và momentum phải dùng η ≈ 3 × 10⁻⁷ để không phân kỳ theo hướng cân nặng, và rồi gần như không nhúc nhích theo các hướng khác: sau 2000 bước, phần loss còn dư vẫn là 0.43 và 0.35, so với 0.45 lúc bắt đầu. Adam, vốn co giãn mỗi tọa độ theo độ lớn gradient của chính nó, giảm được xuống 0.12 (kèm những gai nhỏ do bước cố định), nhưng cũng không hội tụ.

(b) Sau khi chuẩn hóa, κ giảm xuống 25 và cả ba đều hội tụ: phần loss còn dư xuống dưới 10⁻⁶ sau 45 bước với momentum (β = 0.7), 76 bước với gradient descent và 104 bước với Adam.

(c) Với đặc trưng thô, gradient descent và momentum không có learning rate nào dùng được: mọi giá trị trên khoảng 10⁻⁶ đều kết thúc tệ hơn lúc bắt đầu. Adam cải thiện so với lúc bắt đầu với mọi η từ 10⁻⁹ đến 10⁻², rõ rệt nhất trong khoảng 10⁻⁴ đến 10⁻²: η của nó là độ dài bước theo đơn vị của tham số, chứ không phải hệ số nhân với những gradient có thang đo chênh lệch dữ dội. Co giãn theo từng tọa độ giúp ích rất nhiều, nhưng đó chỉ là cách sửa theo đường chéo; chuẩn hóa đầu vào trước giúp mọi optimizer nhiều hơn.

</div>
