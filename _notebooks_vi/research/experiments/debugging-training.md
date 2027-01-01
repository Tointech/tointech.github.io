---
title: Debugging Training
subtitle: "Tìm lỗi khi huấn luyện"
updated: 2027-01-01
order: 1
tags: [experiments, debugging]
aliases: [Training Instability, Loss Spikes]
---
> **Vì sao quan trọng?** Một lần huấn luyện có bug hiếm khi bị crash. Nó vẫn chạy, loss vẫn giảm, và mô hình chỉ kém hơn mức đáng có vài điểm, hoặc lặng lẽ học một lối tắt. Phần lớn những tuần làm việc bị lãng phí trong một dự án nghiên cứu đến từ những bug kiểu này, chứ không phải từ ý tưởng tồi. Một trình tự cố định gồm các phép kiểm tra rẻ, cộng với vài tín hiệu theo dõi trong lúc huấn luyện, sẽ bắt được phần lớn chúng trước khi bạn phải trả giá bằng cả một lần chạy đầy đủ.

**Cần biết trước:** [[Stochastic Gradient Descent]] · [[Initialization and Normalization]] · [[Backpropagation]] · [[Mixed-Precision Training]] · [[Numerical Stability]]<br>**Đọc tiếp:** [[Hyperparameter Tuning]] · [[Experiments and Statistics]] · [[Data Quality]] · [[Monitoring GPUs]] · [[Experiment Tracking and Reproducibility]]
{: .nb-path}

## Vì sao bug khi huấn luyện lại im lặng {#why-training-bugs-are-silent}

Code thông thường hỏng một cách ồn ào: một chỉ số sai sẽ ném ra exception, một công thức sai sẽ cho ra một con số sai mà test bắt được. Còn vòng lặp huấn luyện mạng nơ-ron thì được xây dựng để hấp thụ lỗi. Gradient descent điều chỉnh hàng triệu tham số để giảm bất kỳ hàm loss nào nó được giao, nên mạng sẽ tìm cách đi vòng qua phần lớn sai sót:

- Nếu đầu vào được chuẩn hóa với giá trị trung bình sai, bias của lớp đầu tiên sẽ học cách bù lại, được một phần.
- Nếu một phần tư số nhãn bị xáo lệch so với ảnh, mô hình sẽ khớp ba phần tư còn lại và đạt accuracy thấp hơn.
- Nếu augmentation (tăng cường dữ liệu) lật ảnh trong khi nhiệm vụ là phân biệt trái với phải, mô hình sẽ học cách bỏ qua đúng tín hiệu mà nó cần.
- Nếu mô hình ngôn ngữ thiếu causal mask, mọi vị trí đều nhìn thấy token mà nó phải dự đoán, và loss huấn luyện giảm nhanh, giảm sâu. Trông như một lần chạy tuyệt vời.

Trong mọi trường hợp trên, đường cong loss đều trông hợp lý. Vì vậy bạn không thể debug bằng cách xem loss có giảm hay không. Bạn phải kiểm tra *những điều có thể dự đoán trước*: loss ở bước 0 phải bằng bao nhiêu, một tập dữ liệu rất nhỏ phải học thuộc được, một con số baseline đã biết phải tái tạo được. Một phép kiểm tra thất bại sẽ chỉ đúng chỗ cần tìm. Hình 1 đưa ra một trình tự hiệu quả, đi từ phép kiểm tra rẻ nhất đến đắt nhất.

<figure class="nb-fig">
<svg viewBox="0 0 640 260" width="640" role="img" aria-label="Trình tự debug cho một lần huấn luyện: sáu bước kiểm tra, từ xem dữ liệu đến mở rộng quy mô">
<rect class="fm" x="20" y="30" width="180" height="62" rx="6"/>
<rect class="c1" x="20" y="30" width="180" height="62" rx="6"/>
<text class="tb tc" x="110.0" y="50">1. Xem dữ liệu</text>
<text class="ts tc" x="110.0" y="67">đúng các tensor mà</text>
<text class="ts tc" x="110.0" y="81">mô hình nhận vào</text>
<text class="ts tc" x="110.0" y="108">✗ sai nhãn / lệch cặp</text>
<text class="ts tc" x="110.0" y="121">/ chuẩn hóa sai đầu vào</text>
<rect class="fm" x="230" y="30" width="180" height="62" rx="6"/>
<rect class="c1" x="230" y="30" width="180" height="62" rx="6"/>
<text class="tb tc" x="320.0" y="50">2. Loss ở bước 0</text>
<text class="ts tc" x="320.0" y="67">≈ ln C với C lớp?</text>
<text class="ts tc" x="320.0" y="81">(dự đoán đều)</text>
<text class="ts tc" x="320.0" y="108">✗ sai thang khởi tạo,</text>
<text class="ts tc" x="320.0" y="121">sai loss, lộ nhãn</text>
<rect class="fm" x="440" y="30" width="180" height="62" rx="6"/>
<rect class="c1" x="440" y="30" width="180" height="62" rx="6"/>
<text class="tb tc" x="530.0" y="50">3. Overfit một batch</text>
<text class="ts tc" x="530.0" y="67">loss → ~0 trên 2–8</text>
<text class="ts tc" x="530.0" y="81">mẫu, không aug/reg</text>
<text class="ts tc" x="530.0" y="108">✗ bug thật: nhãn,</text>
<text class="ts tc" x="530.0" y="121">softmax hai lần, tham số frozen</text>
<rect class="fm" x="20" y="150" width="180" height="62" rx="6"/>
<rect class="c1" x="20" y="150" width="180" height="62" rx="6"/>
<text class="tb tc" x="110.0" y="170">4. Khớp baseline</text>
<text class="ts tc" x="110.0" y="187">mô hình nhỏ, con số</text>
<text class="ts tc" x="110.0" y="201">đã biết để đối chiếu</text>
<text class="ts tc" x="110.0" y="228">✗ pipeline hoặc eval</text>
<text class="ts tc" x="110.0" y="241">khác bản tham chiếu</text>
<rect class="fm" x="230" y="150" width="180" height="62" rx="6"/>
<rect class="c1" x="230" y="150" width="180" height="62" rx="6"/>
<text class="tb tc" x="320.0" y="170">5. Theo dõi tín hiệu</text>
<text class="ts tc" x="320.0" y="187">grad norm, tỷ lệ update,</text>
<text class="ts tc" x="320.0" y="201">activation, val loss</text>
<text class="ts tc" x="320.0" y="228">✗ LR, warmup,</text>
<text class="ts tc" x="320.0" y="241">precision, batch xấu</text>
<rect class="fm" x="440" y="150" width="180" height="62" rx="6"/>
<rect class="c1" x="440" y="150" width="180" height="62" rx="6"/>
<text class="tb tc" x="530.0" y="170">6. Mở rộng quy mô</text>
<text class="ts tc" x="530.0" y="187">mỗi lần một thay đổi,</text>
<text class="ts tc" x="530.0" y="201">cố định seed, ghi log</text>
<text class="ts tc" x="530.0" y="228">✗ nếu hỏng, thủ phạm là</text>
<text class="ts tc" x="530.0" y="241">thay đổi gần nhất</text>
<line class="ax" x1="202" y1="61" x2="224" y2="61"/>
<polygon class="f1" points="228,61 220,57 220,65"/>
<line class="ax" x1="412" y1="61" x2="434" y2="61"/>
<polygon class="f1" points="438,61 430,57 430,65"/>
<line class="ax" x1="202" y1="181" x2="224" y2="181"/>
<polygon class="f1" points="228,181 220,177 220,185"/>
<line class="ax" x1="412" y1="181" x2="434" y2="181"/>
<polygon class="f1" points="438,181 430,177 430,185"/>
<path class="ax" d="M620,61 L632,61 L632,134 L8,134 L8,181 L14,181"/>
<polygon class="f1" points="18,181 10,177 10,185"/>
</svg>
<figcaption>Hình 1. Một trình tự debug, rẻ nhất làm trước. Mỗi ô là một dự đoán bạn có thể kiểm tra; dòng bên dưới ô cho biết khi kiểm tra thất bại thì nguyên nhân thường là gì. Đừng đi tiếp khi bước hiện tại chưa đạt: một lần chạy ở bước 5 không thể báo cho bạn về một bug mà bước 3 lẽ ra đã tìm ra trong một phút.</figcaption>
</figure>

## Nhìn vào những gì mô hình thực sự thấy {#look-at-what-the-model-actually-sees}

Phần lớn bug khi huấn luyện là bug dữ liệu, và cách đáng tin cậy duy nhất để tìm ra chúng là nhìn vào dữ liệu *tại đúng điểm nó đi vào mô hình*: sau khi đã nạp, giải mã, cắt, augmentation và chuẩn hóa, tức chính tensor được truyền vào `forward`. Xem các file trên đĩa thì chưa đủ, vì bug thường nằm ở đoạn code giữa đĩa và mô hình.

Lấy một batch, đảo ngược phép chuẩn hóa, rồi hiển thị từng mẫu cùng nhãn của nó. Hãy kiểm tra:

- **Nhãn khớp với đầu vào.** Xáo trộn danh sách ảnh mà không xáo danh sách nhãn, hoặc sắp xếp một trong hai danh sách, sẽ làm hỏng các cặp. Một bug liên quan khi dùng nhãn yếu: các mảnh cắt từ một ảnh lớn thừa hưởng nhãn của cả ảnh, nên một mảnh chỉ có bầu trời trống cắt từ bức ảnh có nhãn "chim" cũng bị gán nhãn "chim" (đây chính là bối cảnh mà [[Multiple Instance Learning]] được xây dựng để giải quyết).
- **Khoảng giá trị.** Ảnh nằm trong [0, 255] trong khi mô hình chờ [0, 1]; dùng trung bình và độ lệch chuẩn của ImageNet cho những ảnh đã được chuẩn hóa rồi; phép tính uint8 bị tràn vòng (200 + 100 = 44 trong uint8); thứ tự kênh RGB so với BGR.
- **Augmentation giữ nhãn vẫn đúng.** Cắt ngẫu nhiên một bức ảnh 512 × 512 xuống 224 × 224 có thể cắt mất đúng vật thể nhỏ khiến nhãn là dương tính. Biến đổi màu (colour jitter) mạnh đến mức đổi đèn giao thông đỏ thành xanh sẽ làm đổi nhãn, và lật ngang cũng làm điều tương tự với biển báo rẽ trái hay một chữ cái viết tay.
- **Các batch phải khác nhau.** Một data loader trả về cùng một batch ở mọi bước (seed bị đặt lại bên trong worker, iterator bị tạo lại trong vòng lặp) sẽ cho loss huấn luyện giảm về 0 còn loss validation thì không hề nhúc nhích.
- **Shape đúng như bạn nghĩ.** Một tensor có shape (batch, 1) trừ đi một tensor có shape (batch,) sẽ được broadcast thành (batch, batch). Một loss hồi quy tính theo cách này vẫn là một con số và vẫn giảm.

Hãy in thêm vài thống kê tóm tắt cho toàn bộ tập huấn luyện: tần suất các lớp, khoảng giá trị của từng đặc trưng đầu vào, số mẫu trùng lặp hoàn toàn. Những điều này sẽ được bàn lại trong [[Data Quality]].

## Loss ở bước 0 có thể đoán trước {#the-loss-at-step-0-is-predictable}

Trước khi huấn luyện, mạng chưa biết gì, nên một bộ phân loại được khởi tạo tốt phải dự đoán gần như cùng một phân phối cho mọi đầu vào. Nếu các logit đều gần 0, softmax cho ra phân phối đều $$p_k = 1/C$$ trên $$C$$ lớp, và cross-entropy của mỗi mẫu là

$$
\ell = -\log p_y = -\log \frac{1}{C} = \ln C.
$$

Vì vậy giá trị loss đầu tiên được ghi lại phải gần với $$\ln C$$:

| nhiệm vụ | số lớp $$C$$ | loss ban đầu kỳ vọng |
|---|---|---|
| phân loại nhị phân | 2 | 0.693 |
| CIFAR-10 | 10 | 2.303 |
| ImageNet | 1,000 | 6.908 |
| mô hình ngôn ngữ, từ vựng 32,000 token | 32,000 | 10.37 |
| mô hình ngôn ngữ, từ vựng 50,257 token (GPT-2) | 50,257 | 10.82 |

Khi không khớp, điều đó có nghĩa là:

- **Cao hơn $$\ln C$$ rất nhiều** (chẳng hạn 15 cho bài toán 10 lớp): các logit ban đầu lớn, nên mạng sai một cách tự tin trên phần lớn các mẫu. Nguyên nhân là lớp đầu ra được khởi tạo với thang quá lớn, hoặc đầu vào chưa được chuẩn hóa. Khi đó, quá trình huấn luyện sẽ tốn nhiều bước đầu tiên chỉ để thu nhỏ các logit, tạo thành hình "gậy khúc côn cầu" (hockey stick) ở đầu đường cong loss. Hãy khởi tạo lớp cuối thật nhỏ (hoặc bằng 0) và chuẩn hóa đầu vào (xem [[Initialization and Normalization]]).
- **Thấp hơn $$\ln C$$ rất nhiều**: mô hình có thông tin mà lẽ ra nó không được có trước khi huấn luyện, hoặc loss không phải là thứ bạn nghĩ (lấy trung bình sai trục, đưa xác suất vào một hàm loss cần log xác suất, token bị che vẫn được tính là đúng).
- **Đứng yên ở $$\ln C$$ rất lâu**: không có gì truyền được tới đầu ra. Có thể nhãn hoàn toàn ngẫu nhiên so với đầu vào, gradient không chảy được (một `detach`, một module bị đóng băng, learning rate bằng 0), hoặc mọi ReLU đều đã chết.

### Bắt đầu từ phân phối tiên nghiệm của các lớp {#starting-from-the-class-prior}

Khi các lớp mất cân bằng, có một điểm xuất phát tốt hơn phân phối đều. Giả sử 1% số ảnh trong một tập dữ liệu kiểm tra lỗi sản phẩm có lỗi. Một mạng xuất phát với 50% cho mọi ảnh trước hết phải học rằng lỗi rất hiếm. Nó mất hàng trăm bước cho một điều này, và các gradient lớn lúc đầu có thể làm mất ổn định mọi thứ khác.

Bạn đã biết sẵn điều đó, vậy hãy đặt nó vào mạng. Hãy đặt bias của lớp cuối sao cho dự đoán đầu tiên là 1% cho mọi ảnh. Với đầu ra sigmoid, bias cho $$p = 0.01$$ là $$b = \ln\big(0.01 / 0.99\big) = -4.60$$.

Loss kỳ vọng lúc đầu cũng thay đổi:

- 99% số ảnh không có lỗi, mỗi ảnh tốn $$-\ln 0.99 = 0.010$$;
- 1% có lỗi, mỗi ảnh tốn $$-\ln 0.01 = 4.605$$.

Trung bình là $$0.99 \cdot 0.010 + 0.01 \cdot 4.605 = 0.056$$, so với $$\ln 2 = 0.693$$ khi xuất phát từ phân phối đều. Vậy loss đầu tiên gần 0.056 nghĩa là bias đã được đặt đúng.

Tổng quát, nếu lớp $$k$$ có tần suất $$\pi_k$$ và dự đoán ban đầu bằng đúng các tần suất này, loss kỳ vọng là

$$
\mathbb{E}[\ell] = -\sum_k \pi_k \log \pi_k = H(\pi),
$$

tức [[Entropy]] của phân phối nhãn.

Phép kiểm tra tương tự cũng áp dụng cho hồi quy. Một mạng cho đầu ra khoảng 0 lúc khởi tạo, với mục tiêu đã chuẩn hóa (trung bình 0, phương sai 1), phải bắt đầu với sai số bình phương trung bình khoảng 1.

## Overfit một batch duy nhất {#overfit-a-single-batch}

Phép kiểm tra cho nhiều thông tin nhất trong deep learning chỉ mất vài phút. Lấy 2 đến 8 mẫu huấn luyện, tắt mọi thứ cản trở việc học thuộc (augmentation, dropout, weight decay, label smoothing), rồi huấn luyện đi huấn luyện lại trên đúng batch đó. Một mạng với hàng triệu tham số chắc chắn phải đưa được loss huấn luyện về gần như bằng 0 và dự đoán đúng mọi nhãn.

Nếu không làm được, có thứ gì đó đang hỏng, và chỉnh nhẹ siêu tham số sẽ không sửa được. Những nghi phạm thường gặp:

- nhãn không phải là những nhãn bạn nghĩ (bước 1);
- loss so sánh sai thứ: logit với vector one-hot nhưng dùng sai hàm loss, softmax bị áp dụng hai lần, chỉ số lớp lệch đi một;
- một số tham số không nằm trong optimizer, hoặc bị đóng băng, hoặc đồ thị tính toán bị cắt bởi một `detach` hay một phép toán in-place;
- gradient bị đặt về 0 sai chỗ, hoặc không bao giờ được đặt về 0, nên nó cứ cộng dồn mãi;
- learning rate lệch đi nhiều bậc độ lớn.

Khi một batch đã chạy đúng, hãy tăng dần lượng dữ liệu theo từng bậc: một batch, rồi vài trăm mẫu, rồi toàn bộ tập. Ở mỗi bậc, kết quả phải đúng như mong đợi: vài trăm mẫu cũng phải được học thuộc, còn toàn bộ tập phải cho loss huấn luyện giảm đều và loss validation đi theo nó.

Một phép kiểm tra đi kèm hữu ích là **kiểm tra với nhãn ngẫu nhiên**. Thay nhãn bằng nhãn ngẫu nhiên rồi huấn luyện. Một mạng lớn vẫn có thể học thuộc tập huấn luyện, nhưng accuracy trên validation phải ở mức đoán mò. Nếu không, thông tin đang rò rỉ từ tập huấn luyện sang tập validation. Cách bạn gán nhãn quyết định phép thử nhìn thấy được những rò rỉ nào:

- Nhãn được xáo trước mọi bước tiền xử lý sẽ làm lộ ra một bước đã nhìn vào nhãn của mọi hàng, chẳng hạn việc chọn đặc trưng trước khi chia dữ liệu.
- Mẫu trùng lặp, hay cùng một người dùng hoặc bệnh nhân nằm ở cả hai phía, chỉ lộ ra khi mọi bản sao của một mẫu, hoặc mọi hàng của một người dùng, nhận cùng một nhãn ngẫu nhiên. Nếu mỗi hàng có nhãn riêng, bản sao trong tập validation sẽ mang nhãn khác với nhãn đã được học thuộc, và accuracy vẫn ở mức đoán mò dù có rò rỉ.

Xem [[Train, Validation and Test Sets]] về rò rỉ dữ liệu.

**Kiểm tra cái gì phụ thuộc vào cái gì.** Các phép thử ở trên không nhìn thấy được việc thiếu causal mask: loss ở bước 0 vẫn là $$\ln C$$, và một batch vẫn được học thuộc dù có mask hay không. Vì vậy hãy hỏi thẳng xem một đầu ra phụ thuộc vào những đầu vào nào. Gradient trả lời câu hỏi này: nếu thay đổi một đầu vào không thể làm đầu ra thay đổi, thì gradient của đầu ra theo đầu vào đó bằng đúng 0.

1. Cho một batch chạy qua mô hình.
2. Chọn một mẫu và một vị trí $$t$$, rồi cộng các logit tại đó.
3. Gọi `backward` trên tổng ấy, rồi xem gradient theo embedding đầu vào.

Với mô hình ngôn ngữ, gradient phải bằng đúng 0 tại mọi vị trí sau $$t$$, và với mọi mẫu khác trong batch. Nếu không phải vậy:

- **Khác 0 ở sau $$t$$**: mask bị thiếu hoặc lệch một vị trí.
- **Khác 0 ở một mẫu khác**: một phép reshape hay transpose đã làm lẫn lộn chiều batch, hoặc [[Batch Normalization|batch normalization]] đang ở chế độ huấn luyện, vốn trộn các mẫu một cách có chủ ý.

Bài hướng dẫn của Karpathy, trong phần [Tìm hiểu thêm](#learn-more), khuyên dùng phép kiểm tra này.

### Kiểm tra gradient bằng sai phân hữu hạn {#checking-a-gradient-by-finite-differences}

Nếu bạn tự viết một lớp với backward pass riêng, gradient của nó có thể sai mà không có thông báo lỗi nào. Để kiểm tra, hãy ước lượng gradient theo cách thứ hai: xê dịch đầu vào một lượng $$h$$ nhỏ rồi xem đầu ra thay đổi bao nhiêu.

Hãy thử với $$f(x) = x^3$$ tại $$x = 2$$, nơi đạo hàm đúng là 12. Có hai cách xê dịch:

| | công thức | $$h = 0.1$$ | $$h = 0.01$$ |
|---|---|---|---|
| sai phân một phía | $$\big(f(x+h) - f(x)\big)/h$$ | 12.61 | 12.0601 |
| **sai phân trung tâm** (central difference) | $$\big(f(x+h) - f(x-h)\big)/(2h)$$ | 12.01 | 12.0001 |

Sai phân trung tâm gần đúng hơn, và cũng cải thiện nhanh hơn: khi $$h$$ nhỏ đi 10 lần, sai số của nó giảm 100 lần, còn sai số của sai phân một phía chỉ giảm khoảng 10 lần. Vì vậy hãy dùng sai phân trung tâm.

Lý do nằm ở [[Taylor Series|chuỗi Taylor]]. Khai triển cả $$f(x + h)$$ lẫn $$f(x - h)$$ rồi trừ đi, các số hạng bậc chẵn triệt tiêu nhau:

$$
\frac{f(x + h) - f(x - h)}{2h} = f'(x) + \frac{h^2}{6} f'''(x) + O(h^4)
$$

Sai số có bậc $$h^2$$, trong khi sai phân một phía có sai số bậc $$h$$. Với $$f = \tanh$$ tại $$x = 0.7$$ và $$h = 10^{-4}$$, sai phân trung tâm có sai số tương đối $$3 \times 10^{-10}$$, còn sai phân một phía là $$6 \times 10^{-5}$$.

Giờ hãy so sánh gradient từ backward pass của bạn, $$g_a$$, với gradient tính bằng số, $$g_n$$. Dùng **sai số tương đối** $$\lvert g_a - g_n \rvert / \max(\lvert g_a \rvert, \lvert g_n \rvert)$$, tính bằng float64. Khoảng $$10^{-7}$$ hoặc nhỏ hơn là đúng; $$10^{-2}$$ nghĩa là backward pass bị sai. Hãy kiểm tra vài tọa độ ngẫu nhiên của mọi tensor tham số, chứ đừng chỉ kiểm tra một.

## Các tín hiệu cần theo dõi trong lúc chạy {#signals-to-watch-during-a-run}

Khi pipeline đã đúng, những vấn đề còn lại thuộc về tối ưu hóa: learning rate, warmup, độ chính xác số. Vài con số, ghi lại sau mỗi vài bước, sẽ cho thấy các vấn đề này trước khi chúng lộ ra trên đường loss.

**Loss huấn luyện và loss validation.** Loss trên mini-batch rất nhiễu ([[Stochastic Gradient Descent]] giải thích lý do), nên hãy vẽ trung bình trượt. Loss validation *thấp hơn* loss huấn luyện là chuyện thường gặp và vô hại khi dropout hay augmentation chỉ bật trong lúc huấn luyện. Còn một loss validation bỗng tốt hơn loss huấn luyện rất nhiều, hay một mô hình đạt điểm vượt xa các kết quả đã công bố, thì thường là do rò rỉ dữ liệu hơn là do thiên tài.

**Chuẩn toàn cục của gradient.** $$\lVert g \rVert = \big(\sum_i g_i^2\big)^{1/2}$$ lấy trên mọi tham số. Trong một lần chạy khỏe mạnh, nó ổn định trong một dải giá trị sau warmup. Các đỉnh nhọn của chuẩn gradient thường xuất hiện vài bước trước các đỉnh nhọn của loss, nên chúng là một cảnh báo sớm. **Gradient clipping** (cắt gradient) chặn trên giá trị này:

$$
g \leftarrow g \cdot \min\Big(1, \frac{c}{\lVert g \rVert}\Big).
$$

Hướng không đổi, chỉ độ dài bị giới hạn ở $$c$$ (1.0 là lựa chọn phổ biến cho Transformer). Clipping giống như dây an toàn cho những batch xấu hiếm gặp; nếu nó kích hoạt ở phần lớn các bước, learning rate đang quá cao và clipping đang che giấu điều đó.

**Tỷ lệ cập nhật trên tham số.** Một bước 0.001 là nhỏ với một trọng số bằng 1 và rất lớn với một trọng số bằng 0.001. Vì vậy hãy so độ lớn của bước với độ lớn của trọng số: với mỗi tensor trọng số, ghi lại $$\lVert \Delta\theta \rVert / \lVert \theta \rVert$$ ở mỗi bước. Ghi chú của CS231n gợi ý tỷ lệ khoảng $$10^{-3}$$ như một quy tắc kinh nghiệm thô. Nhỏ hơn nhiều thì lớp đó gần như không học; lớn hơn nhiều thì nó bị ghi đè sau mỗi vài trăm bước.

Với [[Momentum and Adam|Adam]], tỷ lệ này dễ dự đoán:

1. Bước của Adam cho tọa độ $$i$$ là $$\eta\, \hat m_i / (\sqrt{\hat v_i} + \epsilon)$$. Khi gradient nhất quán thì $$\hat m_i / \sqrt{\hat v_i} \approx \pm 1$$, nên mỗi tọa độ dịch chuyển khoảng $$\eta$$.
2. Một tensor có $$n$$ phần tử, mỗi phần tử dịch chuyển $$\eta$$, có bước cập nhật dài $$\eta \sqrt{n}$$.
3. Gọi $$\operatorname{rms}(\theta)$$ là căn bậc hai của trung bình bình phương các phần tử, tức độ lớn điển hình của chúng. Khi đó bản thân tensor có độ dài $$\sqrt{n}\, \operatorname{rms}(\theta)$$.

Chia hai độ dài cho nhau, $$\sqrt{n}$$ triệt tiêu:

$$
\frac{\lVert \Delta\theta \rVert}{\lVert \theta \rVert} \approx \frac{\eta \sqrt{n}}{\sqrt{n}\, \operatorname{rms}(\theta)} = \frac{\eta}{\operatorname{rms}(\theta)} .
$$

Với $$\eta = 3 \times 10^{-4}$$ và trọng số có RMS 0.02, tỷ lệ này là 0.015 mỗi bước. Đây là một cận trên: gradient nhiễu khiến $$\lvert \hat m_i \rvert / \sqrt{\hat v_i}$$ nhỏ hơn 1 khá nhiều. Tỷ lệ này hữu ích nhất khi xem *theo từng lớp*: một lớp có tỷ lệ gấp 100 lần các lớp khác (thường là lớp embedding hoặc lớp đầu ra) chính là nơi sự mất ổn định bắt đầu.

**Thống kê activation.** Trung bình và độ lệch chuẩn của đầu ra mỗi lớp, tỷ lệ ReLU bằng 0 trên cả batch ("chết"), tỷ lệ đơn vị tanh hoặc sigmoid bão hòa gần ±1, logit lớn nhất. [[Initialization and Normalization]] giải thích giá trị thế nào là khỏe mạnh: độ lệch chuẩn cỡ 1, không tăng hay giảm theo độ sâu. Trong Transformer, hãy theo dõi logit attention $$q^\top k / \sqrt{d}$$ và logit đầu ra: một xu hướng tăng đều đặn là dấu hiệu quen thuộc báo trước sự phân kỳ.

**Chế độ đánh giá.** Một mô hình làm tốt ở chế độ huấn luyện nhưng kém ở chế độ đánh giá thường gặp vấn đề với [[Batch Normalization]]: thống kê trượt (running statistics) của nó khác với thống kê của batch. Điều này xảy ra khi mỗi batch chỉ chứa mẫu từ một nguồn duy nhất, chẳng hạn mọi khung hình của một video, hay mọi mảnh cắt của một ảnh lớn. Khi đó thống kê của batch mô tả ánh sáng và màu sắc của nguồn đó, nên mô hình học cách dựa vào chúng, còn các trung bình trượt dùng lúc đánh giá thì không mô tả nguồn nào cả. Hãy trộn nhiều nguồn trong một batch, hoặc dùng một phép chuẩn hóa không phụ thuộc vào batch (layer normalization hoặc group normalization).

## Nhận ra learning rate không phù hợp {#spotting-a-bad-learning-rate}

Learning rate gây ra nhiều lần chạy thất bại hơn bất kỳ thiết lập nào khác. Trên một hàm bậc hai có độ cong $$a$$, [[Gradient Descent]] nhân sai số với $$1 - \eta a$$ sau mỗi bước, nên nó phân kỳ khi $$\eta > 2/a$$. Một mạng nơ-ron có nhiều độ cong, và độ cong lớn nhất, $$\lambda_{\max}$$ của [[Hessian]], đặt ra giới hạn $$\eta < 2/\lambda_{\max}$$. Triệu chứng trong thực tế:

- **Quá thấp**: loss giảm chậm, gần như tuyến tính, và vẫn còn đang giảm mạnh khi lần chạy kết thúc. Tăng $$\eta$$ lên 3 đến 10 lần sẽ có ích.
- **Hơi cao quá**: lúc đầu loss giảm nhanh, rồi chững lại ở một giá trị cao và nhiễu. Điểm lặp nảy qua nảy lại giữa hai sườn thung lũng thay vì đi xuống đáy.
- **Cao quá mức**: loss tăng lên hoặc thành NaN chỉ sau vài bước.

Hình 2 phác họa các dạng này dưới dạng đường cong loss, đúng hình dạng mà bạn sẽ gặp trong một lần chạy thật.

<figure class="nb-fig">
<img src="/assets/img/notebook/debugging-training-learning-rates.jpg" alt="Phác họa loss theo epoch cho bốn learning rate. Rất cao (vàng): loss tăng vọt sau vài bước đầu. Thấp (xanh dương): loss giảm gần như tuyến tính và vẫn đang giảm ở cuối. Cao (xanh lá): loss giảm rất nhanh rồi đi ngang ở một mức cao. Tốt (đỏ): loss giảm nhanh và tiếp tục giảm đến giá trị thấp nhất." width="400" loading="lazy">
<figcaption>Hình 2. Các đường cong loss điển hình với những learning rate khác nhau (một sơ đồ minh họa, không phải số đo từ lần chạy thật). Learning rate thấp cho tiến triển chậm, gần như tuyến tính; learning rate cao giảm nhanh rồi chững lại ở mức loss tệ hơn; learning rate rất cao thì bùng nổ; learning rate tốt giảm nhanh và tiếp tục cải thiện.
<span class="nb-credit">Nguồn: Andrej Karpathy, <a href="https://cs231n.github.io/neural-networks-3/">CS231n: Neural Networks Part 3</a>, Stanford. Giấy phép MIT.</span></figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="gradient-descent" data-config='{"a":1,"b":10,"lr":0.21,"momentum":0,"steps":30,"start":[-4,2.5]}'></div>
<figcaption>Thử xem: hàm loss ½(x² + 10y²) có hai độ cong là 1 và 10, nên giới hạn ổn định là η &lt; 2/10 = 0.2. Với η = 0.21, theo hướng dốc (y) mỗi bước lại vượt quá xa hơn và phân kỳ, trong khi theo hướng thoải (x) vẫn đang hội tụ chậm. Hạ η xuống 0.19: tọa độ y giờ đi zig-zag nhưng hội tụ. Độ cong lớn nhất đặt ra giới hạn, rồi độ cong nhỏ nhất quyết định bạn tiến chậm đến mức nào.</figcaption>
</figure>

Đây cũng là lý do một lần chạy có thể phân kỳ muộn. Độ sắc (sharpness) $$\lambda_{\max}$$ không cố định trong suốt quá trình huấn luyện; nó có thể tăng dần cho đến khi chạm giới hạn ổn định ứng với $$\eta$$ hiện tại. Warmup tồn tại cũng vì lý do này, ở giai đoạn đầu huấn luyện (xem [[Stochastic Gradient Descent]]). Còn chọn $$\eta$$ ngay từ đầu như thế nào là chủ đề của [[Hyperparameter Tuning]].

## Truy tìm NaN {#nan-hunting}

Một NaN ("not a number", không phải là số) trong loss không làm hỏng mọi thứ từ từ: chỉ một NaN trong một tham số là đủ biến mọi đầu ra về sau thành NaN. Giá trị không hữu hạn đầu tiên mới là thứ cần tìm, vì mọi thứ phía sau chỉ là hệ quả.

**NaN và vô cực đến từ đâu.** Theo [[Numerical Stability]] và [[Floating-Point Numbers]]:

- $$\log 0$$ cho $$-\infty$$, còn $$0 \cdot \infty$$ hay $$\infty - \infty$$ cho NaN. Tính `log(softmax(z))` thành hai bước thay vì dùng log-softmax là trường hợp kinh điển.
- Chia cho một độ lệch chuẩn bằng 0, chẳng hạn chuẩn hóa một đầu vào hằng (một ảnh trắng trơn) mà không có $$\epsilon$$.
- $$\sqrt{x}$$ của một số hơi âm do sai số làm tròn, và gradient $$1/(2\sqrt{x})$$ của nó tại $$x = 0$$.
- $$e^{x}$$ bị tràn số. Giá trị lớn nhất của fp16 là 65,504, nên $$e^{x}$$ tràn khi $$x > \ln 65504 = 11.09$$; fp32 tràn khi $$x \approx 88.7$$ trở lên. Một logit attention bằng 12 trong fp16 mà không trừ đi giá trị max thì đã thành vô cực.
- Đầu vào bị hỏng: một file ảnh bị cắt cụt, một NaN trong một cột metadata, một chuỗi có độ dài 0.

**Cách tìm ra nó.**

1. Làm cho lỗi tái hiện được. Cố định mọi seed, lưu lại batch và checkpoint ngay trước khi lỗi xảy ra. Một NaN mà bạn chạy lại được trong một phút thì rất dễ tìm.
2. Kiểm tra đầu vào của batch đó trước tiên, xem có giá trị không hữu hạn hay khoảng giá trị vô lý không.
3. Thêm forward hook để khẳng định (assert) đầu ra của mọi module đều hữu hạn, rồi chạy batch đó. Module đầu tiên thất bại là chỗ cần xem. Chế độ phát hiện bất thường của PyTorch (`torch.autograd.set_detect_anomaly(True)`) theo dõi backward pass, nhưng chỉ với NaN: nó báo lỗi ở phép toán backward đầu tiên trả về NaN. Giá trị vô cực thì lọt qua, nên một gradient vô cực của $$\sqrt{x}$$ tại $$x = 0$$ chỉ được báo ở phép toán phía sau, nơi nó biến thành NaN. Chế độ này làm huấn luyện chậm đi rất nhiều, nên chỉ dùng nó lúc chạy lại.
4. Với [[Mixed-Precision Training]] dùng fp16, bộ co giãn loss động (dynamic loss scaler) sẽ bỏ qua những bước có gradient chứa vô cực và giảm hệ số co giãn. Thỉnh thoảng bỏ qua một bước là bình thường. Bỏ qua nhiều bước liên tiếp nghĩa là có tràn số thật sự trong forward pass, và không hệ số co giãn nào sửa được; bf16, với khoảng số mũ giống fp32, tránh được phần lớn các trường hợp này.

## Đỉnh nhọn của loss {#loss-spikes}

Các lần chạy lớn, nhất là pretraining Transformer, có một kiểu hỏng đặc trưng: loss đang giảm êm thì bỗng vọt lên chỉ trong vài bước. Đôi khi nó hồi phục sau vài trăm bước. Đôi khi nó không bao giờ quay lại đường cong cũ, hoặc phân kỳ thành NaN.

Các nguyên nhân thường gặp:

- **Learning rate ở sát giới hạn ổn định**: learning rate đỉnh quá cao, hoặc warmup quá ngắn.
- **Một batch xấu**: dữ liệu bị hỏng hoặc lặp lại cực nhiều, một chuỗi dài bất thường, một nguồn dữ liệu bị lấy mẫu quá nhiều. Nếu đỉnh nhọn xuất hiện ở cùng một bước trong hai lần chạy có cùng thứ tự dữ liệu nhưng khác seed, hãy nghi ngờ dữ liệu.
- **Logit tăng dần**: logit attention hoặc logit đầu ra trôi dần lên cho đến khi một softmax bão hòa và gradient của nó trở nên khổng lồ hoặc biến mất.
- **Moment bậc hai đã cũ của Adam**: giải thích ngay bên dưới.

### Vì sao Adam có thể bước một bước rất lớn {#why-adam-can-take-a-huge-step}

[[Momentum and Adam|Adam]] dịch chuyển mỗi tọa độ một lượng $$\eta\, m / \sqrt{v}$$. Ở đây $$m$$ là trung bình trượt của các gradient và $$v$$ là trung bình trượt của bình phương chúng. Chia cho $$\sqrt{v}$$, tức độ lớn điển hình của gradient gần đây, thường giữ cho mọi bước ở gần $$\eta$$.

Vấn đề nằm ở chữ "gần đây". Với hệ số suy giảm mặc định $$\beta_2 = 0.999$$, mỗi bước $$v$$ chỉ tiến được 0.1% quãng đường tới giá trị mới. Nếu gradient đột nhiên lớn hơn nhiều, $$m$$ phản ứng trước còn $$v$$ vẫn nhỏ, nên bước nhảy quá lớn.

**Tính tay.** Một tọa độ có gradient $$g_0$$ trong thời gian dài, nên $$m = g_0$$, $$v = g_0^2$$ và bước nhảy là $$\eta$$. Rồi một token hiếm hay một đặc trưng hiếm cho một gradient $$100\, g_0$$. Với $$\beta_1 = 0.9$$, một lần cập nhật cho

$$
m = 0.9\, g_0 + 0.1 \cdot 100\, g_0 = 10.9\, g_0,
$$

$$
v = \beta_2\, g_0^2 + (1 - \beta_2)\, 10^4 g_0^2 .
$$

Độ lớn của bước nhảy phụ thuộc vào $$\beta_2$$:

| $$\beta_2$$ | $$v$$ | $$\sqrt{v}$$ | bước nhảy $$\eta\, m / \sqrt{v}$$ |
|---|---|---|---|
| 0.999 | $$(0.999 + 10)\, g_0^2 = 11.0\, g_0^2$$ | $$3.32\, g_0$$ | $$\eta \cdot 10.9 / 3.32 = 3.3\,\eta$$ |
| 0.95 | $$(0.95 + 500)\, g_0^2 = 501\, g_0^2$$ | $$22.4\, g_0$$ | $$\eta \cdot 10.9 / 22.4 = 0.49\,\eta$$ |

Với bộ nhớ dài, bước nhảy lớn hơn ba lần cỡ bình thường. Với bộ nhớ ngắn hơn, $$v$$ bắt kịp thang gradient mới ngay lập tức.

**Trường hợp cực đoan.** Giả sử gradient bằng 0 suốt hàng nghìn bước, nên $$m \approx 0$$ và $$v \approx 0$$. Khi đó gradient khác 0 đầu tiên cho một bước $$\eta (1 - \beta_1) / \sqrt{1 - \beta_2}$$, dù gradient ấy lớn hay nhỏ. Bước này là $$3.2\,\eta$$ với $$\beta_2 = 0.999$$ và $$0.45\,\eta$$ với $$\beta_2 = 0.95$$. Đây là một lý do khiến các mô hình ngôn ngữ lớn thường được huấn luyện với $$\beta_2 = 0.95$$ thay vì giá trị mặc định 0.999.

### Xử lý đỉnh nhọn như thế nào {#what-to-do-about-spikes}

- Giảm learning rate đỉnh, kéo dài warmup, và đảm bảo gradient clipping đang bật.
- Giảm $$\beta_2$$ (0.95), và đừng để $$\epsilon$$ nhỏ hơn quá nhiều so với $$\sqrt{v}$$ điển hình, vì một mẫu số rất nhỏ sẽ khuếch đại mọi thứ.
- Chuẩn hóa query và key trước tích vô hướng ("QK-norm") để logit attention không thể tăng vô hạn.
- Thêm một **z-loss** phụ nhỏ $$\alpha \log^2 Z$$, trong đó $$Z = \sum_k e^{z_k}$$ là hằng số chuẩn hóa của softmax ở lớp đầu ra, để các logit luôn ở gần một thang cố định. PaLM dùng $$\alpha = 10^{-4}$$.
- Biện pháp cuối cùng: khởi động lại từ một checkpoint ngay trước đỉnh nhọn và bỏ qua các batch xung quanh nó. Báo cáo PaLM mô tả đúng cách làm này: khởi động lại khoảng 100 bước trước đỉnh nhọn và bỏ qua khoảng 200 đến 500 batch, sau đó đỉnh nhọn không lặp lại nữa. Các tác giả không đổ lỗi cho bản thân dữ liệu: cũng những batch đó, chạy lại từ một checkpoint sớm hơn, không gây ra đỉnh nhọn nào.

Hãy ghi lại mọi đỉnh nhọn, bước xảy ra và những gì bạn đã thay đổi. Nếu đỉnh nhọn vẫn tiếp tục xuất hiện ở những bước khác sau khi bạn đã bỏ qua dữ liệu, thì dữ liệu không phải là nguyên nhân.

## Thói quen làm việc giúp ngăn bug {#working-habits-that-prevent-bugs}

- **Mỗi lần chỉ thay đổi một thứ.** Nếu năm thay đổi được đưa vào cùng lúc và kết quả tệ đi, bạn chẳng học được gì về thay đổi nào cả.
- **Bắt đầu từ thứ đã chạy được.** Hãy tái tạo một baseline đã công bố hoặc baseline nội bộ trên một cấu hình nhỏ trước khi thêm ý tưởng của bạn. Con số của bạn phải khớp trong phạm vi dao động giữa các seed ([[Experiments and Statistics]] giải thích dao động đó lớn đến đâu). Nếu không khớp, sự khác biệt nằm trong pipeline của bạn, và nó sẽ làm sai lệch mọi phép so sánh về sau.
- **Cố định seed và ghi lại mọi thứ**: phiên bản code, cấu hình, phiên bản dữ liệu, seed, các đường cong loss. Lưu ý rằng tái lập chính xác đến từng bit trên GPU cần kernel tất định, vốn chạy chậm hơn; chỉ cố định seed thì các lần chạy so sánh được với nhau *về mặt thống kê*, chứ không giống hệt nhau.
- **Làm cho lần chạy nhỏ thật nhanh.** Một cấu hình huấn luyện xong trong 5 phút trên một GPU cho phép bạn thử 50 giả thuyết trong một ngày; một cấu hình mất cả ngày chỉ cho bạn thử được một.
- **Hãy nghi ngờ những kết quả tốt đến mức khó tin.** Một mô hình đạt AUC 0.99 trên một nhiệm vụ mà ngay cả các chuyên gia cũng bất đồng với nhau thì nhiều khả năng đã tìm ra một lối tắt: thiết bị dùng để thu đầu vào, chữ in sẵn trên ảnh, một watermark, cùng một người dùng hay bệnh nhân nằm ở cả hai phần chia. [[Distribution Shift]] trình bày cách kiểm tra điều này.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một bộ phân loại 100 lớp vừa khởi tạo ghi ra loss đầu tiên là 19. Lẽ ra nó phải là bao nhiêu, và con số 19 gợi ý điều gì?</summary>

Khoảng $$\ln 100 = 4.61$$, tức cross-entropy của một dự đoán đều. Loss 19 nghĩa là logit ban đầu lớn và mạng đang sai một cách rất tự tin: thường do lớp đầu ra được khởi tạo với thang quá lớn, hoặc đầu vào chưa được chuẩn hóa. Hãy khởi tạo lớp cuối thật nhỏ và chuẩn hóa đầu vào ([Loss ở bước 0 có thể đoán trước](#the-loss-at-step-0-is-predictable)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Đã tắt augmentation, dropout và weight decay, mà mạng của bạn vẫn không đưa được loss về gần 0 trên một batch bốn mẫu. Bước tiếp theo có nên là tinh chỉnh learning rate không?</summary>

Phần lớn là không: một mạng hàng triệu tham số phải học thuộc được bốn mẫu, nên đây là dấu hiệu của bug. Lần lượt kiểm tra nhãn có khớp với đầu vào không, loss có so sánh đúng thứ không (softmax không bị áp dụng hai lần, chỉ số lớp không lệch một), mọi tham số đã nằm trong optimizer và không bị đóng băng hay `detach` chưa, và gradient có được đặt về 0 đúng một lần mỗi bước không. Chỉ một learning rate lệch đi nhiều bậc độ lớn mới giải thích được hiện tượng này ([Overfit một batch duy nhất](#overfit-a-single-batch)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Để kiểm tra rò rỉ, bạn gán cho mỗi người dùng trong một tập ảnh một nhãn ngẫu nhiên, giống nhau cho mọi ảnh của người đó, rồi huấn luyện. Accuracy trên validation lại cao hơn hẳn mức đoán mò. Điều đó nói lên gì?</summary>

Có những người dùng nằm ở cả tập huấn luyện lẫn tập validation. Nhãn ngẫu nhiên không nói gì về một bức ảnh ngoài việc nó là của ai, nên khi có nhiều người dùng trong tập validation, chỉ một mô hình nhận ra được những người dùng đã gặp lúc huấn luyện mới vượt được mức đoán mò. (Với hai nhãn và chỉ mười người dùng trong tập validation, chỉ riêng may mắn đã có thể cho từ 70% trở lên trong khoảng một phần sáu số lần chạy.) Hãy chia theo người dùng rồi thử lại. Nếu bạn xáo nhãn theo từng ảnh thì hai ảnh của cùng một người sẽ mang hai nhãn không liên quan gì đến nhau, và phép thử sẽ bỏ sót rò rỉ này ([Overfit một batch duy nhất](#overfit-a-single-batch)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Loss của bạn thành NaN ở bước 41,200. Sau khi đã lưu checkpoint và batch ngay trước đó, lệnh PyTorch nào giúp tìm phép toán backward sinh ra NaN đầu tiên, và vì sao không bật nó suốt cả lần chạy?</summary>

`torch.autograd.set_detect_anomaly(True)`. Nó kiểm tra đầu ra của từng phép toán backward và báo lỗi ở phép đầu tiên trả về NaN, nhưng làm huấn luyện chậm đi rất nhiều, nên chỉ bật khi chạy lại batch đã lưu. Hãy kiểm tra đầu vào của batch đó trước, và dùng forward hook cho lượt forward ([Truy tìm NaN](#nan-hunting)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao hạ $$\beta_2$$ của Adam từ 0.999 xuống 0.95 có thể làm giảm các đỉnh nhọn của loss?</summary>

Adam chia cho $$\sqrt{v}$$, một trung bình trượt chậm của bình phương gradient. Khi một tọa độ vốn có gradient rất nhỏ bỗng nhận một gradient lớn, trí nhớ dài khiến $$v$$ vẫn còn quá nhỏ và bước nhảy lớn gấp mấy lần $$\eta$$: khoảng $$0.1/\sqrt{0.001} = 3.2\,\eta$$ nếu lịch sử bằng 0. Với $$\beta_2 = 0.95$$, $$v$$ đuổi kịp ngay và bước nhảy chỉ còn khoảng $$0.45\,\eta$$ ([Vì sao Adam có thể bước một bước rất lớn](#why-adam-can-take-a-huge-step)).

</details>

## Tìm hiểu thêm {#learn-more}

- [CS231n notes, Neural Networks Part 3](https://cs231n.github.io/neural-networks-3/): kiểm tra gradient (sai số tương đối, sai phân trung tâm), các phép kiểm tra hợp lý (loss ở mức đoán mò, overfit một tập con rất nhỏ) và "trông chừng quá trình học", bao gồm cả tỷ lệ cập nhật trên trọng số.
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): bài giảng makemore "Activations & Gradients, BatchNorm" phân tích loss ban đầu, activation bão hòa và tỷ lệ cập nhật trên dữ liệu trên một mô hình thật.
- [Andrej Karpathy, A Recipe for Training Neural Networks](http://karpathy.github.io/2019/04/25/recipe/): quy trình "hòa mình vào dữ liệu, rồi overfit, rồi chính quy hóa" mà bài này đi theo.
- [Deep Learning book](https://www.deeplearningbook.org/), chương 11 "Practical Methodology", mục 11.5 về các chiến lược debug.
- [Chowdhery et al., PaLM](https://arxiv.org/abs/2204.02311): đoạn viết về sự mất ổn định khi huấn luyện (đỉnh nhọn của loss, khởi động lại và bỏ qua batch) và z-loss.
