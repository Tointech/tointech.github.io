---
title: Debugging Training
subtitle: "Tìm lỗi khi huấn luyện"
updated: 2027-01-02
order: 1
tags: [experiments, debugging]
aliases: [Training Instability, Loss Spikes]
---
> **Vì sao quan trọng?** Một lần huấn luyện có bug hiếm khi bị crash. Nó vẫn chạy, loss vẫn giảm, và accuracy cuối cùng thấp hơn mức đáng có vài điểm, hoặc mô hình học một lối tắt: nó dựa vào một dấu hiệu tình cờ đi kèm đáp án đúng trong dữ liệu của bạn, chẳng hạn một watermark. Những bug như vậy có thể làm mất hàng tuần, vì không có gì báo cho bạn biết chúng tồn tại. Bài này đưa ra một trình tự cố định gồm các phép kiểm tra chỉ mất vài phút, cùng vài con số cần theo dõi trong lúc huấn luyện, để bạn tìm ra phần lớn bug trước khi phải trả giá bằng cả một lần chạy đầy đủ.

**Cần biết trước:** [[Stochastic Gradient Descent]] · [[Initialization and Normalization]] · [[Backpropagation]] · [[Mixed-Precision Training]] · [[Numerical Stability]]<br>**Đọc tiếp:** [[Hyperparameter Tuning]] · [[Experiments and Statistics]] · [[Data Quality]] · [[Monitoring GPUs]] · [[Experiment Tracking and Reproducibility]]
{: .nb-path}

## Vì sao bug khi huấn luyện lại im lặng {#why-training-bugs-are-silent}

Code thông thường hỏng một cách ồn ào: một chỉ số sai sẽ ném ra exception, một công thức sai sẽ cho ra một con số sai mà test bắt được. Còn việc huấn luyện mạng nơ-ron thì che lỗi đi. Gradient descent điều chỉnh hàng triệu tham số để giảm bất kỳ hàm loss nào nó được giao, và nó vẫn làm vậy cả khi dữ liệu hay code bị sai. Khi đó mạng bù được một phần sai sót:

- Nếu đầu vào được chuẩn hóa với giá trị trung bình sai, mọi đầu vào đều bị lệch đi cùng một lượng. Bias của lớp đầu tiên, một số học được cộng vào đầu ra của lớp, có thể học cách bù lại một phần độ lệch này.
- Nếu một phần tư số nhãn bị xáo lệch so với ảnh, mô hình sẽ khớp ba phần tư còn lại và đạt accuracy thấp hơn.
- Nếu augmentation (biến đổi ngẫu nhiên các ảnh huấn luyện) lật ảnh theo chiều trái phải trong khi nhiệm vụ là phân biệt trái với phải, mô hình sẽ học cách bỏ qua đúng tín hiệu mà nó cần.
- Mô hình ngôn ngữ học cách dự đoán token tiếp theo, và causal mask của nó che mọi token phía sau khỏi mỗi vị trí. Nếu thiếu mask này, mọi vị trí đều nhìn thấy token mà nó phải dự đoán. Mô hình chỉ cần chép lại, nên loss huấn luyện giảm nhanh về gần 0. Trông như một lần chạy tuyệt vời.

Trong mọi trường hợp trên, loss đều giảm, nên loss giảm không chứng tỏ code đúng. Bạn phải kiểm tra *những điều có thể dự đoán trước*: loss ở bước 0 (trước khi huấn luyện) phải bằng bao nhiêu, mạng phải học thuộc được một nhúm mẫu, và code của bạn phải tái tạo được điểm số đã biết của một baseline, tức một phương pháp đơn giản có sẵn. Mỗi phép kiểm tra chỉ thử một phần nhỏ của code, nên phép nào thất bại thì cũng cho biết cần tìm ở đâu. Hình 1 xếp các phép kiểm tra theo thứ tự từ rẻ nhất đến đắt nhất.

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
<text class="ts tc" x="320.0" y="121">sai hàm loss</text>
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
<figcaption>Hình 1. Một trình tự debug, rẻ nhất làm trước. Mỗi ô là một dự đoán bạn có thể kiểm tra; dòng bên dưới ô (✗) cho biết khi kiểm tra thất bại thì nguyên nhân thường là gì. Trong các ô, C là số lớp, "aug/reg" là augmentation và chính quy hóa (regularization), "grad norm" là độ lớn của gradient, và LR là learning rate; các mục bên dưới giải thích từng phép kiểm tra. Đừng đi tiếp khi bước hiện tại chưa đạt. Một bug mà ô 3 tìm ra trong một phút thì đến ô 5 chỉ còn hiện ra như một lần chạy kém hơn mức đáng có, mà không cho biết vì sao.</figcaption>
</figure>

## Nhìn vào những gì mô hình thực sự thấy {#look-at-what-the-model-actually-sees}

Phần lớn bug khi huấn luyện là bug dữ liệu, và cách đáng tin cậy duy nhất để tìm ra chúng là nhìn vào dữ liệu *tại đúng điểm nó đi vào mô hình*: sau khi đã nạp, giải mã, cắt, augmentation và chuẩn hóa, tức chính tensor (mảng số) được truyền vào `forward`, hàm chạy mô hình. Xem các file trên đĩa thì chưa đủ, vì bug thường nằm ở đoạn code giữa đĩa và mô hình.

Lấy một batch và đảo ngược phép chuẩn hóa: nhân với độ lệch chuẩn rồi cộng trung bình, để ảnh trông lại như ảnh bình thường. Sau đó hiển thị từng mẫu cùng nhãn của nó. Hãy kiểm tra:

- **Nhãn khớp với đầu vào.** Xáo trộn danh sách ảnh mà không xáo danh sách nhãn, hoặc sắp xếp một trong hai danh sách, sẽ làm hỏng các cặp. Một vấn đề liên quan xuất hiện khi dùng nhãn yếu, tức nhãn mô tả cả bức ảnh chứ không mô tả từng phần: các mảnh cắt từ một ảnh lớn thừa hưởng nhãn của cả ảnh, nên một mảnh chỉ có bầu trời trống cắt từ bức ảnh có nhãn "chim" cũng bị gán nhãn "chim" (đây chính là bối cảnh mà [[Multiple Instance Learning]] được xây dựng để giải quyết).
- **Khoảng giá trị.** Bốn lỗi thường gặp: giá trị pixel từ 0 đến 255 trong khi mô hình chờ từ 0 đến 1; chuẩn hóa hai lần, chẳng hạn dùng trung bình và độ lệch chuẩn của tập ảnh ImageNet cho những ảnh đã được chuẩn hóa rồi; tính toán bằng uint8, một kiểu số chỉ chứa được từ 0 đến 255 và quá mức đó thì quay lại từ 0, nên 200 + 100 cho ra 300 − 256 = 44; và các kênh màu xếp theo thứ tự xanh dương, xanh lá, đỏ (BGR) trong khi mô hình chờ đỏ, xanh lá, xanh dương (RGB).
- **Augmentation giữ nhãn vẫn đúng.** Cắt ngẫu nhiên một bức ảnh 512 × 512 xuống 224 × 224 có thể bỏ mất đúng vật thể nhỏ mà nhãn nói tới. Biến đổi màu ngẫu nhiên (colour jitter) mạnh đến mức đổi đèn giao thông đỏ thành xanh sẽ làm đổi nhãn, và lật ngang cũng làm điều tương tự với biển báo rẽ trái hay một chữ cái viết tay.
- **Các batch phải khác nhau.** Một data loader trả về cùng một batch ở mọi bước sẽ cho loss huấn luyện giảm về 0, vì mô hình học thuộc đúng batch này, còn loss validation thì không cải thiện. Điều này xảy ra khi random seed bị đặt lại ở mỗi batch, hoặc khi vòng lặp khởi động lại loader ở mỗi bước và luôn lấy batch đầu tiên.
- **Shape đúng như bạn nghĩ.** Lấy một batch gồm 32 dự đoán có shape (32, 1) trừ đi 32 giá trị đích có shape (32,). NumPy và PyTorch kéo giãn cả hai shape (broadcasting) và trả về một bảng 32 × 32 chứa mọi dự đoán trừ mọi giá trị đích, chứ không phải 32 hiệu. Trung bình bình phương của bảng này vẫn là một con số và vẫn giảm, nhưng nó kéo mỗi dự đoán về phía trung bình của mọi giá trị đích trong batch.

Hãy in thêm vài thống kê tóm tắt cho toàn bộ tập huấn luyện: tần suất các lớp, khoảng giá trị của từng đặc trưng đầu vào, số mẫu trùng lặp hoàn toàn. Một batch quá nhỏ để lộ ra một lớp gần như vắng mặt, một đặc trưng có giá trị vô lý hay một file bị chép hai lần. [[Data Quality]] bàn tiếp về những điều này.

## Loss ở bước 0 có thể đoán trước {#the-loss-at-step-0-is-predictable}

Trước khi huấn luyện, mạng chưa biết gì, nên một bộ phân loại được khởi tạo tốt phải dự đoán gần như cùng một phân phối cho mọi đầu vào. Lớp cuối của nó cho mỗi lớp phân loại một điểm số, gọi là logit, và softmax biến các logit thành xác suất. Nếu mọi logit đều gần 0, cả $$C$$ lớp nhận cùng một xác suất, $$p_k = 1/C$$ với mọi lớp $$k$$. Cross-entropy loss $$\ell$$ của một mẫu bằng trừ logarit của xác suất dành cho lớp đúng $$y$$, nên nó như nhau với mọi mẫu (log là logarit tự nhiên, ln):

$$
\ell = -\log p_y = -\log \frac{1}{C} = \ln C.
$$

Vì vậy giá trị loss đầu tiên được ghi lại phải gần với $$\ln C$$. Bảng sau cho giá trị này với hai tập ảnh, CIFAR-10 và ImageNet, và với các mô hình ngôn ngữ, vốn chọn token tiếp theo trong toàn bộ từ vựng:

| nhiệm vụ | số lớp $$C$$ | loss ban đầu kỳ vọng |
|---|---|---|
| phân loại nhị phân | 2 | 0.693 |
| CIFAR-10 | 10 | 2.303 |
| ImageNet | 1,000 | 6.908 |
| mô hình ngôn ngữ, từ vựng 32,000 token | 32,000 | 10.37 |
| mô hình ngôn ngữ, từ vựng 50,257 token (GPT-2) | 50,257 | 10.82 |

Khi không khớp, điều đó có nghĩa là:

- **Cao hơn $$\ln C$$ rất nhiều** (chẳng hạn 15 cho bài toán 10 lớp, trong khi $$\ln 10 = 2.3$$): các logit ban đầu cách xa 0, nên mạng gán xác suất cao cho một lớp ngẫu nhiên, và lớp đó sai với phần lớn các mẫu. Nguyên nhân thường gặp là trọng số ban đầu của lớp đầu ra quá lớn, hoặc đầu vào chưa được chuẩn hóa. Khi đó, những bước huấn luyện đầu tiên chỉ dùng để thu nhỏ các logit. Đường cong loss vì thế lao dốc rồi bẻ ngang thành một đoạn phẳng, giống hình cây gậy khúc côn cầu (hockey stick). Hãy khởi tạo lớp cuối thật nhỏ (hoặc bằng 0) và chuẩn hóa đầu vào (xem [[Initialization and Normalization]]).
- **Thấp hơn $$\ln C$$ rất nhiều**: một mạng có trọng số ngẫu nhiên không biết gì về nhãn, nên không thể dự đoán tốt như vậy. Hoặc trọng số không phải là ngẫu nhiên, vì một checkpoint đã huấn luyện được nạp vào, hoặc loss không phải là thứ bạn nghĩ. Có thể nó bị chia cho sai số lượng, nó nhận xác suất trong khi cần log xác suất, hoặc các token đệm (padding), vốn chỉ để lấp đầy những chuỗi ngắn, được tính vào trung bình với loss bằng 0.
- **Đứng yên ở $$\ln C$$ rất lâu**: mạng cứ dự đoán như nhau với mọi đầu vào. Có thể nhãn không liên quan gì đến đầu vào, chẳng hạn sau một lần xáo trộn sai. Có thể trọng số không được cập nhật: learning rate bằng 0, một lớp bị đóng băng (không tham gia huấn luyện), hoặc một `detach`, lệnh PyTorch chặn gradient. Hoặc mọi ReLU đều cho ra 0 với mọi đầu vào ("chết"), khiến gradient của chúng cũng bằng 0.

### Bắt đầu từ phân phối tiên nghiệm của các lớp {#starting-from-the-class-prior}

Khi các lớp mất cân bằng, có một điểm xuất phát tốt hơn phân phối đều. Giả sử 1% số ảnh trong một tập dữ liệu kiểm tra lỗi sản phẩm có lỗi. Một mạng xuất phát với 50% cho mọi ảnh trước hết phải học rằng lỗi rất hiếm. Những bước đầu tiên dồn vào một điều này, và gradient của chúng lớn, vì dự đoán lệch xa với 99% số ảnh.

Bạn đã biết sẵn điều đó, vậy hãy đặt nó vào mạng. Hãy đặt bias của lớp cuối sao cho dự đoán đầu tiên là 1% cho mọi ảnh. Khi trọng số của lớp cuối gần 0, đầu ra trước sigmoid chỉ còn là bias $$b$$, và dự đoán là $$p = 1/(1 + e^{-b})$$. Giải theo $$b$$, ta được $$b = \ln\big(p / (1 - p)\big)$$. Với $$p = 0.01$$, kết quả là $$b = \ln\big(0.01 / 0.99\big) = -4.60$$.

Loss kỳ vọng lúc đầu cũng thay đổi. Mỗi ảnh tốn một lượng bằng trừ logarit của xác suất dành cho đáp án đúng:

- 99% số ảnh không có lỗi; mạng cho "không lỗi" xác suất 0.99, và mỗi ảnh tốn $$-\ln 0.99 = 0.010$$;
- 1% có lỗi, mỗi ảnh tốn $$-\ln 0.01 = 4.605$$.

Trung bình là $$0.99 \cdot 0.010 + 0.01 \cdot 4.605 = 0.056$$, so với $$\ln 2 = 0.693$$ khi xuất phát ở 50%. Vậy loss đầu tiên gần 0.056 nghĩa là bias đã được đặt đúng.

Tổng quát, giả sử lớp $$k$$ chiếm tỷ lệ $$\pi_k$$ trong các mẫu (ở đây là 0.99 và 0.01), và dự đoán ban đầu bằng đúng các tỷ lệ này. Khi đó loss trung bình, viết là $$\mathbb{E}[\ell]$$, được tính theo cùng cách, tức tỷ lệ nhân chi phí rồi cộng qua các lớp:

$$
\mathbb{E}[\ell] = -\sum_k \pi_k \log \pi_k = H(\pi).
$$

Tổng này là [[Entropy]] của phân phối nhãn, ký hiệu $$H(\pi)$$.

Phép kiểm tra tương tự cũng áp dụng cho hồi quy. Một mạng cho đầu ra khoảng 0 lúc khởi tạo, với mục tiêu đã chuẩn hóa (trung bình 0, phương sai 1), phải bắt đầu với sai số bình phương trung bình khoảng 1: dự đoán 0 thì sai số bằng chính mục tiêu, và trung bình bình phương của mục tiêu là phương sai của nó, bằng 1.

## Overfit một batch duy nhất {#overfit-a-single-batch}

Phép kiểm tra tiếp theo chỉ mất vài phút mà chạy qua toàn bộ code huấn luyện: dữ liệu, mô hình, loss, gradient và bước cập nhật. Lấy 2 đến 8 mẫu huấn luyện và tắt mọi thứ khiến việc học thuộc khó hơn: augmentation, dropout, weight decay (kéo trọng số về phía 0) và label smoothing (chỉ đòi độ tự tin, chẳng hạn, 90% thay vì 100%). Rồi huấn luyện lặp đi lặp lại trên đúng batch đó. Một mạng với hàng triệu tham số có thừa tự do để học thuộc 8 mẫu, nên loss huấn luyện phải giảm về gần 0 và mọi nhãn phải được dự đoán đúng.

Nếu không làm được, có thứ gì đó đang hỏng, và chỉnh nhẹ siêu tham số sẽ không sửa được. Những nghi phạm thường gặp:

- nhãn không phải là những nhãn bạn nghĩ (ô 1 của Hình 1);
- loss so sánh sai thứ: chỉ số lớp lệch đi một, hoặc softmax bị áp dụng hai lần, một lần trong mô hình và một lần nữa bên trong hàm loss, khiến xác suất dự đoán không thể tới gần 1;
- một số tham số không bao giờ được cập nhật, vì chúng không được đưa vào optimizer, bị đóng băng, hoặc không nhận được gradient sau một `detach`;
- gradient không bao giờ được đặt về 0. PyTorch cộng mỗi gradient mới vào gradient cũ, nên khi đó mỗi bước đi theo tổng của mọi gradient đã qua. Hoặc nó được đặt về 0 sai chỗ, giữa lúc tính xong và lúc dùng đến;
- learning rate lệch đi 10 lần, 100 lần hoặc hơn.

Khi một batch đã chạy đúng, hãy tăng dần lượng dữ liệu theo từng bậc: một batch, rồi vài trăm mẫu, rồi toàn bộ tập. Vài trăm mẫu cũng phải được học thuộc. Với toàn bộ tập, loss huấn luyện phải giảm đều, và loss validation phải giảm theo, ít nhất là lúc đầu.

Phép kiểm tra thứ hai tìm **rò rỉ dữ liệu** (leakage), tức thông tin về các mẫu validation lọt vào mô hình trong lúc huấn luyện. Đó là **kiểm tra với nhãn ngẫu nhiên**. Thay nhãn bằng nhãn ngẫu nhiên rồi huấn luyện. Một mạng lớn vẫn có thể học thuộc tập huấn luyện, nhưng nhãn ngẫu nhiên không chứa điều gì học được về các mẫu mới. Vì vậy accuracy trên validation phải ở mức đoán mò, chẳng hạn 50% với hai lớp có tần suất bằng nhau. Nếu nó cao hơn hẳn thì có gì đó đang rò rỉ. Cách bạn gán nhãn quyết định phép thử nhìn thấy được những rò rỉ nào:

- Nhãn được xáo trước mọi bước tiền xử lý sẽ làm lộ ra một bước đã nhìn vào nhãn của mọi hàng, chẳng hạn việc chọn những đặc trưng khớp với nhãn nhất trước khi tách tập validation ra. Lựa chọn đó khi ấy khớp luôn cả các nhãn validation ngẫu nhiên.
- Mẫu trùng lặp, hay cùng một người dùng hoặc bệnh nhân nằm ở cả hai phía, chỉ lộ ra khi mọi bản sao của một mẫu, hoặc mọi hàng của một người dùng, nhận cùng một nhãn ngẫu nhiên. Nếu mỗi hàng có nhãn riêng, bản sao trong tập validation sẽ mang nhãn khác với nhãn đã được học thuộc, và accuracy vẫn ở mức đoán mò dù có rò rỉ.

Xem [[Train, Validation and Test Sets]] về rò rỉ dữ liệu.

**Kiểm tra cái gì phụ thuộc vào cái gì.** Các phép thử ở trên không nhìn thấy được việc một mô hình ngôn ngữ thiếu causal mask, quy tắc che các token phía sau. Mô hình chưa huấn luyện vẫn xuất phát ở $$\ln C$$, và một batch vẫn được học thuộc dù có mask hay không. Vì vậy hãy hỏi thẳng xem một đầu ra phụ thuộc vào những đầu vào nào. Gradient trả lời câu hỏi này: nếu thay đổi một đầu vào không thể làm đầu ra thay đổi, thì gradient của đầu ra theo đầu vào đó bằng đúng 0.

1. Cho một batch chạy qua mô hình.
2. Chọn một mẫu và một vị trí $$t$$ trong chuỗi của nó, rồi cộng các logit tại đó.
3. Gọi `backward` trên tổng ấy để tính gradient, rồi xem gradient theo các embedding đầu vào, tức những vector biểu diễn các token đầu vào.

Các logit tại vị trí $$t$$ được phép phụ thuộc vào các token tính đến $$t$$ trong cùng mẫu, và không gì khác. Vì vậy gradient phải bằng đúng 0 tại mọi vị trí sau $$t$$, và với mọi mẫu khác trong batch. Nếu không phải vậy:

- **Khác 0 ở sau $$t$$**: mask bị thiếu hoặc lệch một vị trí.
- **Khác 0 ở một mẫu khác**: một phép reshape hay transpose đã làm lẫn lộn chiều batch, hoặc [[Batch Normalization|batch normalization]] đang ở chế độ huấn luyện, khi nó chuẩn hóa mỗi mẫu bằng trung bình và độ phân tán của cả batch, nên việc trộn là bình thường.

Bài "A Recipe for Training Neural Networks" của Andrej Karpathy, trong phần [Tìm hiểu thêm](#learn-more), khuyên dùng phép kiểm tra này.

### Kiểm tra gradient bằng sai phân hữu hạn {#checking-a-gradient-by-finite-differences}

PyTorch tự tính gradient cho bạn. Nếu bạn viết một lớp với code riêng cho backward pass (phần tính gradient), gradient đó có thể sai mà không có thông báo lỗi nào. Để kiểm tra, hãy ước lượng gradient theo cách thứ hai: xê dịch đầu vào một lượng $$h$$ nhỏ rồi xem đầu ra thay đổi bao nhiêu.

Hãy thử với $$f(x) = x^3$$ tại $$x = 2$$, nơi đạo hàm $$3x^2$$ bằng $$3 \cdot 4 = 12$$. Có hai cách xê dịch:

| | công thức | $$h = 0.1$$ | $$h = 0.01$$ |
|---|---|---|---|
| sai phân một phía | $$\big(f(x+h) - f(x)\big)/h$$ | 12.61 | 12.0601 |
| **sai phân trung tâm** (central difference) | $$\big(f(x+h) - f(x-h)\big)/(2h)$$ | 12.01 | 12.0001 |

Với $$h = 0.1$$, các giá trị cần dùng là $$2.1^3 = 9.261$$, $$2^3 = 8$$ và $$1.9^3 = 6.859$$. Sai phân một phía là $$(9.261 - 8)/0.1 = 12.61$$, còn sai phân trung tâm là $$(9.261 - 6.859)/0.2 = 12.01$$.

Sai phân trung tâm gần 12 hơn, và cũng cải thiện nhanh hơn. Khi $$h$$ nhỏ đi 10 lần, sai số của nó giảm 100 lần, từ 0.01 xuống 0.0001. Sai số của sai phân một phía chỉ giảm khoảng 10 lần, từ 0.61 xuống 0.0601. Vì vậy hãy dùng sai phân trung tâm.

Lý do nằm ở [[Taylor Series|chuỗi Taylor]], viết $$f(x + h)$$ thành $$f(x) + h f'(x) + \frac{h^2}{2} f''(x) + \frac{h^3}{6} f'''(x) + \dots$$ Với $$f(x - h)$$, các số hạng chứa $$h$$ và $$h^3$$ đổi dấu, các số hạng khác giữ nguyên. Khi trừ hai khai triển, $$f(x)$$ và số hạng $$h^2$$ triệt tiêu. Chia cho $$2h$$, ta còn

$$
\frac{f(x + h) - f(x - h)}{2h} = f'(x) + \frac{h^2}{6} f'''(x) + O(h^4)
$$

Sai số vào khoảng $$\frac{h^2}{6} f'''(x)$$; phần còn lại $$O(h^4)$$ nhỏ đi theo $$h^4$$. Với $$x^3$$, đạo hàm bậc ba bằng 6, nên sai số là $$h^2$$, đúng bằng 0.01 và 0.0001 ở trên. Trong sai phân một phía, số hạng $$h^2$$ không triệt tiêu, và sau khi chia cho $$h$$, sai số của nó tỷ lệ với $$h$$.

Trong code, $$h$$ nhỏ hơn nhiều. Với $$f = \tanh$$ tại $$x = 0.7$$ và $$h = 10^{-4}$$, sai số chia cho đạo hàm đúng là $$3 \times 10^{-10}$$ với sai phân trung tâm và $$6 \times 10^{-5}$$ với sai phân một phía.

Giờ hãy so sánh gradient từ backward pass của bạn, $$g_a$$, với gradient tính bằng số, $$g_n$$. Dùng **sai số tương đối** $$\lvert g_a - g_n \rvert / \max(\lvert g_a \rvert, \lvert g_n \rvert)$$, tức hiệu của chúng so với số lớn hơn trong hai số. Hãy tính bằng float64 (số có khoảng 16 chữ số), vì trừ hai giá trị gần bằng nhau sẽ làm mất chữ số, mà float32 chỉ có khoảng 7. Sai số tương đối khoảng $$10^{-7}$$ hoặc nhỏ hơn nghĩa là gradient của bạn đúng; $$10^{-2}$$ nghĩa là backward pass bị sai. Hãy kiểm tra vài phần tử ngẫu nhiên của mọi tensor tham số, chứ đừng chỉ kiểm tra một.

## Các tín hiệu cần theo dõi trong lúc chạy {#signals-to-watch-during-a-run}

Khi code đã qua các phép kiểm tra này, những vấn đề còn lại thuộc về tối ưu hóa: learning rate, warmup (những bước đầu, khi learning rate tăng từ gần 0 lên giá trị đầy đủ) và định dạng số dùng để tính toán. Vài con số, ghi lại sau mỗi vài bước, có thể cho thấy vấn đề trước khi nó lộ ra trên đường loss.

**Loss huấn luyện và loss validation.** Loss trên mini-batch rất nhiễu ([[Stochastic Gradient Descent]] giải thích lý do), nên hãy vẽ trung bình trượt. Loss validation *thấp hơn* loss huấn luyện là chuyện thường gặp và vô hại khi dropout hay augmentation chỉ bật trong lúc huấn luyện, vì chúng làm các mẫu huấn luyện khó hơn các mẫu validation. Nếu bạn không dùng cả hai mà loss validation vẫn thấp hơn nhiều, hoặc mô hình đạt điểm vượt xa các kết quả đã công bố, trước hết hãy nghi ngờ rò rỉ dữ liệu.

**Chuẩn toàn cục của gradient.** Đây là độ dài của toàn bộ gradient, $$\lVert g \rVert = \big(\sum_i g_i^2\big)^{1/2}$$, với $$g_i$$ là gradient của tham số $$i$$ và tổng lấy trên mọi tham số của mô hình. Trong một lần chạy khỏe mạnh, sau warmup nó nằm trong một khoảng khá ổn định. Một cú vọt của nó thường xuất hiện vài bước trước cú vọt của loss, nên đó là một cảnh báo sớm. **Gradient clipping** (cắt gradient) đặt một giới hạn trên $$c$$ cho độ dài này. Khi cập nhật, $$g$$ được thay bằng

$$
g \leftarrow g \cdot \min\Big(1, \frac{c}{\lVert g \rVert}\Big).
$$

Với $$c = 1$$, lựa chọn phổ biến cho Transformer, một gradient dài 5 được nhân với $$1/5$$ và còn dài 1, còn một gradient dài 0.8 thì giữ nguyên. Hướng không bao giờ đổi. Clipping dành cho những batch xấu hiếm gặp. Nếu nó can thiệp ở phần lớn các bước, phần lớn bước đi của bạn nhỏ hơn mức ứng với learning rate đã đặt, và nguyên nhân thường là learning rate quá cao.

**Tỷ lệ cập nhật trên tham số.** Một bước 0.001 là nhỏ với một trọng số bằng 1 và rất lớn với một trọng số bằng 0.001. Vì vậy hãy so độ lớn của bước với độ lớn của trọng số: với mỗi tensor trọng số $$\theta$$, ghi lại $$\lVert \Delta\theta \rVert / \lVert \theta \rVert$$ ở mỗi bước, trong đó $$\Delta\theta$$ là thay đổi do bước đó tạo ra. Ghi chú của khóa học CS231n ở Stanford gợi ý tỷ lệ khoảng $$10^{-3}$$ như một quy tắc kinh nghiệm thô: mỗi bước thay đổi trọng số khoảng một phần nghìn độ lớn của chúng. Với tỷ lệ nhỏ hơn nhiều, lớp đó gần như không học. Với tỷ lệ lớn hơn nhiều, chẳng hạn $$10^{-2}$$, một trăm bước cùng hướng đã cộng lại bằng chính độ lớn của trọng số.

Với [[Momentum and Adam|Adam]], tỷ lệ này dễ dự đoán:

1. Bước của Adam cho trọng số $$i$$ là $$\eta\, \hat m_i / (\sqrt{\hat v_i} + \epsilon)$$. Ở đây $$\eta$$ là learning rate, $$\hat m_i$$ là trung bình trượt của các gradient gần đây của trọng số đó, $$\hat v_i$$ là trung bình trượt của bình phương chúng, và $$\epsilon$$ là một số rất nhỏ để tránh chia cho 0. Nếu gradient gần như giống nhau ở mọi bước, chẳng hạn luôn là 0.3, thì $$\hat m_i = 0.3$$ và $$\sqrt{\hat v_i} = \sqrt{0.09} = 0.3$$. Tỷ số $$\hat m_i / \sqrt{\hat v_i}$$ khi đó bằng 1 (hoặc −1 nếu gradient âm), nên mỗi trọng số dịch chuyển khoảng $$\eta$$.
2. Một tensor có $$n$$ phần tử, mỗi phần tử dịch chuyển $$\eta$$, có bước cập nhật dài $$\sqrt{n \cdot \eta^2} = \eta \sqrt{n}$$.
3. Gọi $$\operatorname{rms}(\theta)$$ là căn bậc hai của trung bình bình phương các phần tử, tức độ lớn điển hình của chúng. Khi đó bản thân tensor có độ dài $$\sqrt{n}\, \operatorname{rms}(\theta)$$.

Chia hai độ dài cho nhau, $$\sqrt{n}$$ triệt tiêu:

$$
\frac{\lVert \Delta\theta \rVert}{\lVert \theta \rVert} \approx \frac{\eta \sqrt{n}}{\sqrt{n}\, \operatorname{rms}(\theta)} = \frac{\eta}{\operatorname{rms}(\theta)} .
$$

Lấy learning rate $$\eta = 3 \times 10^{-4}$$ và các trọng số có độ lớn điển hình 0.02. Khi đó tỷ lệ là $$0.0003 / 0.02 = 0.015$$ mỗi bước, gấp 15 lần quy tắc kinh nghiệm trên. Tỷ lệ đo được thường thấp hơn. Gradient thật đổi dấu từ bước này sang bước khác, nên các giá trị dương và âm triệt tiêu một phần trong $$\hat m_i$$ nhưng không triệt tiêu trong các bình phương của $$\hat v_i$$, và $$\lvert \hat m_i \rvert / \sqrt{\hat v_i}$$ nhỏ hơn 1 khá nhiều. Tỷ lệ này hữu ích nhất khi xem *theo từng lớp*: một lớp có tỷ lệ gấp 100 lần các lớp khác (thường là lớp embedding hoặc lớp đầu ra) chính là nơi sự mất ổn định bắt đầu.

**Thống kê activation.** Hãy ghi lại trung bình và độ lệch chuẩn của đầu ra mỗi lớp, tỷ lệ ReLU cho ra 0 trên cả batch ("chết"), tỷ lệ đơn vị tanh hoặc sigmoid nằm ở hai đầu phẳng của đường cong, nơi gradient gần bằng 0 ("bão hòa"), và logit lớn nhất. [[Initialization and Normalization]] giải thích giá trị thế nào là khỏe mạnh: độ lệch chuẩn quanh 1, không tăng hay giảm từ lớp này sang lớp khác. Trong Transformer, hãy theo dõi cả logit đầu ra lẫn logit attention $$q^\top k / \sqrt{d}$$, tức điểm số so khớp một vector query $$q$$ với một vector key $$k$$ có độ dài $$d$$ trước softmax. Nếu chúng tăng dần đều đặn, lần chạy có thể sắp phân kỳ, nghĩa là loss có thể bắt đầu tăng không giới hạn.

**Chế độ đánh giá.** Một mô hình làm tốt ở chế độ huấn luyện nhưng kém ở chế độ đánh giá thường gặp vấn đề với [[Batch Normalization]]. Ở chế độ huấn luyện, lớp này chuẩn hóa bằng trung bình và phương sai của batch hiện tại (thống kê của batch). Ở chế độ đánh giá, nó dùng trung bình của các giá trị đó, tích lũy trong lúc huấn luyện (thống kê trượt, running statistics). Rắc rối nảy sinh khi hai loại này khác nhau, chẳng hạn khi mỗi batch chỉ chứa mẫu từ một nguồn duy nhất, như mọi khung hình của một video, hay mọi mảnh cắt của một ảnh lớn. Khi đó thống kê của batch mô tả ánh sáng và màu sắc của nguồn đó, nên mô hình học cách dựa vào chúng. Còn các trung bình trượt dùng lúc đánh giá thì trộn mọi nguồn lại và không khớp với nguồn nào. Hãy trộn nhiều nguồn trong một batch, hoặc dùng một phép chuẩn hóa không phụ thuộc vào batch (layer normalization hoặc group normalization).

## Nhận ra learning rate không phù hợp {#spotting-a-bad-learning-rate}

Learning rate gây ra nhiều lần chạy thất bại hơn bất kỳ thiết lập nào khác. Trường hợp đơn giản nhất cho thấy vì sao learning rate quá cao thì thất bại. Lấy hàm loss $$\frac{a}{2} x^2$$, một cái bát có đáy tại 0. Số $$a$$ là độ cong, cho biết thành bát dốc đến đâu. Gradient của nó là $$ax$$, nên một bước [[Gradient Descent]] đi từ $$x$$ đến $$x - \eta a x = (1 - \eta a)\,x$$. Sau mỗi bước, khoảng cách đến đáy được nhân với $$1 - \eta a$$. Với $$a = 10$$ và $$\eta = 0.1$$, thừa số này bằng 0, và ta đến đích sau một bước. Với $$\eta = 0.3$$, nó bằng −2, và mỗi bước rơi sang phía bên kia, xa gấp đôi. Khoảng cách tăng lên khi thừa số nhỏ hơn −1, tức là khi $$\eta > 2/a$$.

Loss của một mạng nơ-ron cong khác nhau theo các hướng khác nhau. Độ cong lớn nhất, viết là $$\lambda_{\max}$$ vì nó là trị riêng lớn nhất của [[Hessian]] (ma trận các đạo hàm bậc hai), đặt ra giới hạn $$\eta < 2/\lambda_{\max}$$. Triệu chứng trong thực tế:

- **Quá thấp**: loss giảm chậm, gần như tuyến tính, và vẫn còn đang giảm mạnh khi lần chạy kết thúc. Hãy thử một $$\eta$$ cao hơn 3 đến 10 lần.
- **Hơi cao quá**: lúc đầu loss giảm nhanh, rồi chững lại ở một giá trị cao và nhiễu. Các trọng số nhảy qua nhảy lại giữa hai sườn thung lũng thay vì đi dọc xuống theo nó.
- **Cao quá mức**: chỉ sau vài bước loss đã tăng lên, hoặc thành NaN ("not a number", kết quả của một phép tính không xác định; xem [bên dưới](#nan-hunting)).

Hình 2 phác họa các dạng này dưới dạng đường cong loss. Trên trục ngang, một epoch là một lượt đi qua toàn bộ tập huấn luyện.

<figure class="nb-fig">
<img src="/assets/img/notebook/debugging-training-learning-rates.jpg" alt="Phác họa loss theo epoch cho bốn learning rate. Rất cao (vàng): loss tăng vọt sau vài bước đầu. Thấp (xanh dương): loss giảm gần như tuyến tính và vẫn đang giảm ở cuối. Cao (xanh lá): loss giảm rất nhanh rồi đi ngang ở một mức cao. Tốt (đỏ): loss giảm nhanh và tiếp tục giảm đến giá trị thấp nhất." width="400" loading="lazy">
<figcaption>Hình 2. Các đường cong loss điển hình với những learning rate khác nhau (một sơ đồ minh họa, không phải số đo từ lần chạy thật). Learning rate thấp cho tiến triển chậm, gần như tuyến tính; learning rate cao giảm nhanh rồi chững lại ở mức loss tệ hơn; learning rate rất cao thì bùng nổ; learning rate tốt giảm nhanh và tiếp tục cải thiện.
<span class="nb-credit">Nguồn: Andrej Karpathy, <a href="https://cs231n.github.io/neural-networks-3/">CS231n: Neural Networks Part 3</a>, Stanford. Giấy phép MIT.</span></figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="gradient-descent" data-config='{"a":1,"b":10,"lr":0.21,"momentum":0,"steps":30,"start":[-4,2.5]}'></div>
<figcaption>Thử xem: hàm loss ½(x² + 10y²) có hai độ cong là 1 và 10, nên giới hạn ổn định là η &lt; 2/10 = 0.2. Với η = 0.21, mỗi bước nhân y với 1 − 0.21 · 10 = −1.1, nên y nhảy sang phía bên kia và lớn thêm 10%, trong khi x được nhân với 1 − 0.21 = 0.79 và nhỏ dần. Hạ η xuống 0.19: giờ y được nhân với −0.9, nên mỗi bước nó vẫn đổi phía nhưng nhỏ dần. Độ cong lớn nhất đặt ra giới hạn, rồi độ cong nhỏ nhất quyết định bạn tiến chậm đến mức nào.</figcaption>
</figure>

Giới hạn này cũng giải thích vì sao một lần chạy có thể phân kỳ sau hàng nghìn bước tốt đẹp. Độ cong lớn nhất $$\lambda_{\max}$$, còn gọi là độ sắc (sharpness), thay đổi trong lúc huấn luyện. Nó có thể tăng dần cho đến khi $$2/\lambda_{\max}$$ tụt xuống bằng $$\eta$$ bạn đang dùng. Lúc mới huấn luyện, độ cong cũng có thể cao, và đó là một lý do để dùng warmup, tức bắt đầu với $$\eta$$ nhỏ (xem [[Stochastic Gradient Descent]]). Còn chọn $$\eta$$ ngay từ đầu như thế nào là chủ đề của [[Hyperparameter Tuning]].

## Truy tìm NaN {#nan-hunting}

Mọi phép tính có NaN đều lại cho ra NaN. Vì vậy một NaN trong một tham số sẽ lan ra đầu ra, ra loss, và sau lần cập nhật kế tiếp thì lan đến gần như mọi tham số. Giá trị cần tìm là giá trị không hữu hạn đầu tiên, tức NaN hoặc vô cực, vì mọi giá trị sau đó đều do nó mà ra.

**NaN và vô cực đến từ đâu.** Theo [[Numerical Stability]] và [[Floating-Point Numbers]]:

- $$\log 0$$ cho $$-\infty$$, còn $$0 \cdot \infty$$ hay $$\infty - \infty$$ cho NaN. Trường hợp kinh điển là tính `log(softmax(z))` thành hai bước: một xác suất rất nhỏ bị làm tròn thành 0, và logarit của nó là $$-\infty$$. Hàm `log_softmax` tính cùng kết quả mà không đi qua số 0 trung gian này.
- Chia cho một độ lệch chuẩn bằng 0, chẳng hạn chuẩn hóa một đầu vào hằng (một ảnh trắng trơn) mà không cộng một số nhỏ $$\epsilon$$ vào mẫu số.
- $$\sqrt{x}$$ của một số hơi âm do sai số làm tròn, cho ra NaN, và gradient $$1/(2\sqrt{x})$$ của nó tại $$x = 0$$, bằng vô cực.
- $$e^{x}$$ bị tràn số, tức kết quả lớn hơn mức định dạng số chứa được và trở thành vô cực. Giá trị lớn nhất của fp16, định dạng 16 bit, là 65,504, nên $$e^{x}$$ tràn khi $$x > \ln 65504 = 11.09$$. Ở định dạng 32 bit fp32, nó tràn khi $$x \approx 88.7$$ trở lên. Vì vậy một logit bằng 12 đã là quá mức với softmax trong fp16, vì $$e^{12} \approx 162{,}755$$. Hàm softmax của các thư viện tránh điều này bằng cách trước tiên trừ logit lớn nhất khỏi mọi logit, việc này không làm thay đổi kết quả.
- Đầu vào bị hỏng: một file ảnh bị cắt cụt, một NaN trong một cột metadata, một chuỗi có độ dài 0.

**Cách tìm ra nó.**

1. Làm cho lỗi tái hiện được. Cố định mọi seed, lưu lại batch và checkpoint (bản sao của trọng số và trạng thái optimizer) ngay trước khi lỗi xảy ra. Một NaN mà bạn chạy lại được trong một phút thì rất dễ tìm.
2. Kiểm tra đầu vào của batch đó trước tiên, xem có giá trị không hữu hạn hay khoảng giá trị vô lý không.
3. Thêm forward hook, tức những hàm mà PyTorch gọi sau mỗi lớp, để chúng kiểm tra đầu ra của lớp có hữu hạn không, rồi chạy batch đó. Lớp đầu tiên thất bại là chỗ cần xem. Chế độ phát hiện bất thường của PyTorch (`torch.autograd.set_detect_anomaly(True)`) theo dõi backward pass, nhưng chỉ với NaN: nó báo lỗi ở phép toán backward đầu tiên trả về NaN. Giá trị vô cực thì lọt qua, nên một gradient vô cực của $$\sqrt{x}$$ tại $$x = 0$$ chỉ được báo ở phép toán phía sau, nơi nó biến thành NaN. Chế độ này làm huấn luyện chậm đi rất nhiều, nên chỉ dùng nó lúc chạy lại.
4. Với [[Mixed-Precision Training]] dùng fp16, loss được nhân với một số lớn, gọi là hệ số co giãn (loss scale), để các gradient nhỏ không bị làm tròn thành 0. Nếu các gradient đã nhân lên đó chứa vô cực, bộ co giãn loss (loss scaler) bỏ qua bước ấy và giảm hệ số. Vì vậy thỉnh thoảng bỏ qua một bước là bình thường. Bỏ qua nhiều bước liên tiếp nghĩa là chính forward pass bị tràn số, và không hệ số co giãn nào sửa được. Định dạng bf16 tránh được phần lớn các trường hợp này, vì giá trị lớn nhất của nó xấp xỉ giá trị lớn nhất của fp32.

## Đỉnh nhọn của loss {#loss-spikes}

Những lần chạy dài của mô hình lớn, nhất là khi huấn luyện Transformer lần đầu trên một kho văn bản lớn (pretraining), có thể hỏng theo một kiểu đặc trưng: loss đang giảm êm thì bỗng vọt lên chỉ trong vài bước. Đôi khi nó hồi phục sau vài trăm bước. Đôi khi nó không bao giờ quay lại đường cong cũ, hoặc phân kỳ thành NaN.

Các nguyên nhân thường gặp:

- **Learning rate ở sát giới hạn $$2/\lambda_{\max}$$** nói ở trên: mức learning rate cao nhất của lịch là quá cao, hoặc warmup quá ngắn.
- **Một batch xấu**: dữ liệu bị hỏng hoặc lặp lại cực nhiều, một chuỗi dài bất thường, một nguồn dữ liệu bị lấy mẫu quá nhiều. Nếu đỉnh nhọn xuất hiện ở cùng một bước trong hai lần chạy có cùng thứ tự dữ liệu nhưng khác seed, hãy nghi ngờ dữ liệu.
- **Logit tăng dần**: logit attention hoặc logit đầu ra tăng dần cho đến khi một softmax dồn gần hết xác suất vào một phần tử. Khi đó gradient của nó gần bằng 0 nếu phần tử ấy đúng, còn loss thì rất cao nếu nó sai.
- **Trung bình bình phương gradient đã lỗi thời của Adam**: giải thích ngay bên dưới.

### Vì sao Adam có thể bước một bước rất lớn {#why-adam-can-take-a-huge-step}

[[Momentum and Adam|Adam]] dịch chuyển mỗi trọng số một lượng $$\eta\, m / \sqrt{v}$$, tức bước ở trên khi bỏ qua các hiệu chỉnh nhỏ. Như trước, $$m$$ là trung bình trượt của các gradient và $$v$$ là trung bình trượt của bình phương chúng. Chia cho $$\sqrt{v}$$, tức độ lớn điển hình của gradient gần đây, thường giữ cho mọi bước ở gần $$\eta$$.

Nhưng $$v$$ có thể chậm nhận ra thay đổi. Ở mỗi bước, $$v$$ mới bằng $$\beta_2$$ lần $$v$$ cũ cộng $$1 - \beta_2$$ lần bình phương gradient mới. Với giá trị mặc định $$\beta_2 = 0.999$$, giá trị mới chỉ chiếm 0.1%. Trung bình $$m$$ được cập nhật theo cùng cách với $$\beta_1 = 0.9$$, nên ở đó gradient mới chiếm 10%. Nếu gradient đột nhiên lớn hơn nhiều, $$m$$ tăng nhanh trong khi $$\sqrt{v}$$ vẫn quá nhỏ, và bước nhảy quá lớn.

**Tính tay.** Một trọng số có cùng gradient $$g_0 > 0$$ trong thời gian dài, nên $$m = g_0$$, $$v = g_0^2$$ và bước nhảy là $$\eta\, g_0 / g_0 = \eta$$. Rồi một token hiếm trong dữ liệu cho một gradient lớn gấp 100 lần, $$100\, g_0$$, với bình phương là $$10^4 g_0^2$$. Một lần cập nhật cho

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

Với $$\beta_2 = 0.999$$, bước nhảy lớn hơn ba lần mức bình thường $$\eta$$. Với $$\beta_2 = 0.95$$, bình phương mới chiếm 5% thay vì 0.1%, nên chỉ trong một lần cập nhật này $$v$$ đã tăng đủ để giữ bước nhảy dưới $$\eta$$.

**Trường hợp cực đoan.** Giả sử gradient bằng 0 suốt hàng nghìn bước, nên $$m \approx 0$$ và $$v \approx 0$$. Khi đó gradient khác 0 đầu tiên $$g$$ cho $$m = (1 - \beta_1)\,g$$ và $$v = (1 - \beta_2)\,g^2$$. Trong $$m / \sqrt{v}$$, $$g$$ triệt tiêu, nên bước nhảy là $$\eta (1 - \beta_1) / \sqrt{1 - \beta_2}$$, dù $$g$$ lớn hay nhỏ. Giá trị này là $$3.2\,\eta$$ với $$\beta_2 = 0.999$$ và $$0.45\,\eta$$ với $$\beta_2 = 0.95$$. Đây là một lý do khiến các mô hình ngôn ngữ lớn thường được huấn luyện với $$\beta_2 = 0.95$$ thay vì giá trị mặc định 0.999.

### Xử lý đỉnh nhọn như thế nào {#what-to-do-about-spikes}

- Giảm learning rate đỉnh, kéo dài warmup, và đảm bảo gradient clipping đang bật.
- Giảm $$\beta_2$$, chẳng hạn xuống 0.95. Cũng hãy kiểm tra $$\epsilon$$, số mà Adam cộng vào $$\sqrt{v}$$. Nếu nó nhỏ hơn $$\sqrt{v}$$ điển hình quá nhiều, nó không bảo vệ được những trọng số tình cờ có $$\sqrt{v}$$ rất nhỏ, mà chia cho một số rất nhỏ thì bước nhảy rất lớn.
- Chuẩn hóa các vector query và key trước khi lấy tích vô hướng ("QK-norm"). Khi đó logit attention không thể tăng lên chỉ vì các vector dài ra.
- Thêm vào loss một số hạng phụ nhỏ, gọi là **z-loss** $$\alpha \log^2 Z$$. Ở đây $$z_k$$ là logit đầu ra của token $$k$$ và $$Z = \sum_k e^{z_k}$$ là tổng mà softmax chia cho. Số hạng này nhỏ nhất khi $$Z = 1$$, nên nó giữ cho các logit không cùng nhau tăng dần lên. PaLM, một mô hình ngôn ngữ lớn của Google, dùng trọng số $$\alpha = 10^{-4}$$.
- Biện pháp cuối cùng: khởi động lại từ một checkpoint ngay trước đỉnh nhọn và bỏ qua các batch xung quanh nó. Báo cáo PaLM mô tả đúng cách làm này: khởi động lại khoảng 100 bước trước đỉnh nhọn và bỏ qua khoảng 200 đến 500 batch, sau đó đỉnh nhọn không lặp lại nữa. Các tác giả không đổ lỗi cho bản thân dữ liệu: cũng những batch đó, chạy lại từ một checkpoint sớm hơn, không gây ra đỉnh nhọn nào.

Hãy ghi lại mọi đỉnh nhọn, bước xảy ra và những gì bạn đã thay đổi. Nếu đỉnh nhọn vẫn tiếp tục xuất hiện ở những bước khác sau khi bạn đã bỏ qua dữ liệu, thì dữ liệu không phải là nguyên nhân.

## Thói quen làm việc giúp ngăn bug {#working-habits-that-prevent-bugs}

- **Mỗi lần chỉ thay đổi một thứ.** Nếu năm thay đổi được đưa vào cùng lúc và kết quả tệ đi, bạn không biết thay đổi nào gây ra.
- **Bắt đầu từ thứ đã chạy được.** Hãy tái tạo một baseline đã công bố hoặc baseline nội bộ trên một cấu hình nhỏ trước khi thêm ý tưởng của bạn. Con số của bạn phải khớp, chỉ lệch trong phạm vi dao động khi đổi random seed ([[Experiments and Statistics]] giải thích cách đo dao động đó). Nếu không khớp, có điều gì đó trong code hoặc dữ liệu của bạn khác với bản gốc, và nó sẽ ảnh hưởng đến mọi phép so sánh về sau.
- **Cố định seed và ghi lại mọi thứ**: phiên bản code, cấu hình, phiên bản dữ liệu, seed, các đường cong loss. Chỉ cố định seed thì hai lần chạy trên GPU chưa giống nhau đến từng bit, vì một số phép toán trên GPU cộng các số theo thứ tự thay đổi. PyTorch có thể chuyển sang phiên bản luôn cho cùng kết quả của các phép toán này, nhưng chúng chậm hơn. Vì vậy những khác biệt nhỏ giữa hai lần chạy cùng seed là bình thường.
- **Làm cho lần chạy nhỏ thật nhanh.** Một cấu hình huấn luyện xong trong 5 phút trên một GPU cho phép bạn thử 50 ý tưởng trong hơn 4 giờ một chút (50 × 5 = 250 phút); một cấu hình mất cả ngày chỉ cho bạn thử mỗi ngày một ý tưởng.
- **Hãy nghi ngờ những kết quả tốt đến mức khó tin.** Một mô hình xếp các mẫu dương lên trên các mẫu âm gần như hoàn hảo (AUC 0.99, trong đó 1 là hoàn hảo) trên một nhiệm vụ mà ngay cả các chuyên gia cũng bất đồng với nhau thì nhiều khả năng đã tìm ra một lối tắt: thiết bị dùng để thu đầu vào, chữ in sẵn trên ảnh, một watermark, cùng một người dùng hay bệnh nhân nằm ở cả hai phần chia. [[Distribution Shift]] trình bày cách kiểm tra điều này.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một bộ phân loại 100 lớp vừa khởi tạo ghi ra loss đầu tiên là 19. Lẽ ra nó phải là bao nhiêu, và con số 19 gợi ý điều gì?</summary>

Khoảng $$\ln 100 = 4.61$$, tức cross-entropy khi mỗi lớp trong 100 lớp nhận xác suất 1/100. Loss 19 nghĩa là logit ban đầu cách xa 0 và mạng gán xác suất cao cho các lớp sai. Nguyên nhân thường là lớp đầu ra có trọng số ban đầu quá lớn, hoặc đầu vào chưa được chuẩn hóa. Hãy khởi tạo lớp cuối thật nhỏ và chuẩn hóa đầu vào ([Loss ở bước 0 có thể đoán trước](#the-loss-at-step-0-is-predictable)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Đã tắt augmentation, dropout và weight decay, mà mạng của bạn vẫn không đưa được loss về gần 0 trên một batch bốn mẫu. Bước tiếp theo có nên là tinh chỉnh learning rate không?</summary>

Phần lớn là không: một mạng hàng triệu tham số phải học thuộc được bốn mẫu, nên đây là dấu hiệu của bug. Lần lượt kiểm tra nhãn có khớp với đầu vào không, loss có so sánh đúng thứ không (softmax không bị áp dụng hai lần, chỉ số lớp không lệch một), mọi tham số đã nằm trong optimizer và không bị đóng băng hay `detach` chưa, và gradient có được đặt về 0 đúng một lần mỗi bước không. Learning rate chỉ giải thích được hiện tượng này nếu nó lệch đi 10 lần, 100 lần hoặc hơn ([Overfit một batch duy nhất](#overfit-a-single-batch)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Để kiểm tra rò rỉ, bạn gán cho mỗi người dùng trong một tập ảnh một nhãn ngẫu nhiên, giống nhau cho mọi ảnh của người đó, rồi huấn luyện. Accuracy trên validation lại cao hơn hẳn mức đoán mò. Điều đó nói lên gì?</summary>

Có những người dùng nằm ở cả tập huấn luyện lẫn tập validation. Nhãn ngẫu nhiên không nói gì về một bức ảnh ngoài việc nó là của ai, nên khi có nhiều người dùng trong tập validation, chỉ một mô hình nhận ra được những người dùng đã gặp lúc huấn luyện mới vượt được mức đoán mò. (Khi có ít người dùng thì may mắn là đủ. Với hai nhãn và mười người dùng trong tập validation, đoán mò giống như tung đồng xu mười lần, và đúng từ bảy lần trở lên xảy ra trong khoảng một phần sáu số lần chạy.) Hãy chia theo người dùng rồi thử lại. Nếu bạn xáo nhãn theo từng ảnh thì hai ảnh của cùng một người sẽ mang hai nhãn không liên quan gì đến nhau, và phép thử sẽ bỏ sót rò rỉ này ([Overfit một batch duy nhất](#overfit-a-single-batch)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Loss của bạn thành NaN ở bước 41,200. Sau khi đã lưu checkpoint và batch ngay trước đó, lệnh PyTorch nào giúp tìm phép toán backward sinh ra NaN đầu tiên, và vì sao không bật nó suốt cả lần chạy?</summary>

`torch.autograd.set_detect_anomaly(True)`. Nó kiểm tra đầu ra của từng phép toán backward và báo lỗi ở phép đầu tiên trả về NaN, nhưng làm huấn luyện chậm đi rất nhiều, nên chỉ bật khi chạy lại batch đã lưu. Hãy kiểm tra đầu vào của batch đó trước, và dùng forward hook cho lượt forward ([Truy tìm NaN](#nan-hunting)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao hạ $$\beta_2$$ của Adam từ 0.999 xuống 0.95 có thể làm giảm các đỉnh nhọn của loss?</summary>

Adam chia bước nhảy cho $$\sqrt{v}$$, với $$v$$ là trung bình trượt của bình phương gradient. Với $$\beta_2 = 0.999$$, một bình phương gradient mới chỉ chiếm 0.1% trong $$v$$. Khi một trọng số vốn có gradient rất nhỏ bỗng nhận một gradient lớn, $$v$$ vẫn còn quá nhỏ và bước nhảy lớn gấp mấy lần learning rate $$\eta$$. Nếu các gradient trước đó bằng 0, gradient mới $$g$$ cho $$m = 0.1\,g$$ và $$v = 0.001\,g^2$$, nên bước nhảy là $$\eta \cdot 0.1/\sqrt{0.001} = 3.2\,\eta$$. Với $$\beta_2 = 0.95$$, nó là $$\eta \cdot 0.1/\sqrt{0.05} = 0.45\,\eta$$ ([Vì sao Adam có thể bước một bước rất lớn](#why-adam-can-take-a-huge-step)).

</details>

## Tìm hiểu thêm {#learn-more}

- [CS231n notes, Neural Networks Part 3](https://cs231n.github.io/neural-networks-3/): kiểm tra gradient (sai số tương đối, sai phân trung tâm), các phép kiểm tra hợp lý (loss ở mức đoán mò, overfit một tập con rất nhỏ) và "trông chừng quá trình học", bao gồm cả tỷ lệ cập nhật trên trọng số.
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): bài giảng makemore "Activations & Gradients, BatchNorm" phân tích loss ban đầu, activation bão hòa và tỷ lệ cập nhật trên trọng số (độ lớn của bước cập nhật chia cho độ lớn của trọng số) trên một mô hình thật.
- [Andrej Karpathy, A Recipe for Training Neural Networks](http://karpathy.github.io/2019/04/25/recipe/): quy trình "hòa mình vào dữ liệu, rồi overfit, rồi chính quy hóa" mà bài này đi theo.
- [Deep Learning book](https://www.deeplearningbook.org/), chương 11 "Practical Methodology", mục 11.5 về các chiến lược debug.
- [Chowdhery et al., PaLM](https://arxiv.org/abs/2204.02311): đoạn viết về sự mất ổn định khi huấn luyện (đỉnh nhọn của loss, khởi động lại và bỏ qua batch) và z-loss.
