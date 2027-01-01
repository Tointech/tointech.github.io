---
title: Mechanistic Interpretability
subtitle: "Tìm thuật toán bên trong mạng nơ-ron"
updated: 2027-01-01
order: 2
tags: [interpretability, llms]
aliases: [Superposition, Sparse Autoencoders, Circuits, Activation Patching, Logit Lens]
---

> **Vì sao quan trọng?** Hỏi một mô hình ngôn ngữ nó đã cộng hai số thế nào, nó sẽ mô tả cách học ở trường. Nhìn vào bên trong, bạn thấy nó làm một điều khác. Mechanistic interpretability (diễn giải cơ chế) tìm cách đọc thuật toán từ chính mạng nơ-ron, giống như tháo một cỗ máy không có sách hướng dẫn. Nếu làm được, ta có thể kiểm tra *vì sao* mô hình trả lời như vậy, tìm ra một mục tiêu bị giấu, hay sửa lỗi ngay tại gốc. Hiện nay nó đã làm được với những mảnh nhỏ. Bài này trình bày các ý chính, những ví dụ hay nhất, và nên tin đến đâu.

**Cần biết trước:** [[Interpretability]] · [[Transformer]] · [[Attention]] · [[Embeddings]]<br>**Đọc tiếp:** [[AI Safety and Alignment]] · [[Hallucination and Grounding]] · [[In-Context Learning]]
{: .nb-path}

## Điều mô hình làm và điều nó nói nó làm {#what-a-model-does-and-what-it-says-it-does}

Các nhà nghiên cứu ở Anthropic lần theo cách Claude 3.5 Haiku tính 36 + 59 (Lindsey và cộng sự, 2025). Họ thấy hai con đường chạy song song:

| Con đường | Nó tính ra điều gì | Kết quả |
|---|---|---|
| ước lượng | khoảng 36 cộng khoảng 60 | "đâu đó gần 92" |
| chính xác, chỉ chữ số cuối | số tận cùng 6 cộng số tận cùng 9 | "tận cùng là 5" |
| gộp cả hai | số gần 92 có tận cùng 5 | **95** |

Sau đó họ hỏi mô hình đã làm thế nào. Nó trả lời rằng nó cộng hàng đơn vị, *nhớ 1*, rồi cộng hàng chục. Đó là cách con người giải thích phép cộng trong những văn bản nó đã đọc. Đó không phải điều đã diễn ra bên trong.

Vậy lời giải thích của chính mô hình là chưa đủ ([[Interpretability]] có thêm ví dụ). Ta phải nhìn vào.

## Nhìn một câu trả lời thành hình {#watching-an-answer-take-shape}

Một [[Transformer]] giữ một vector cho mỗi token và chuyển nó lên qua các lớp. Mỗi lớp đọc vector rồi *cộng thêm* gì đó vào. Tổng cộng dồn này gọi là **residual stream**. Ở trên cùng, nó được đổi thành xác suất cho mọi token kế tiếp có thể có.

Không gì cấm ta làm bước cuối đó sớm hơn. Lấy vector còn dở dang ở lớp 12, giải mã nó như thể mạng kết thúc ở đấy, và xem từ nào hiện ra. Đó là **logit lens**. **Tuned lens** thì trước hết hiệu chỉnh cho việc các lớp dưới dùng một "ngôn ngữ" hơi khác.

<figure class="nb-fig">
<img src="/assets/img/notebook/mechanistic-logit-lens.png" alt="Hai bảng chữ. Các cột là token đầu vào new simple network architecture, the Transformer. Các hàng là lớp, từ đầu vào ở dưới đến đầu ra ở trên. Ở bảng trên, logit lens, mọi hàng dưới lớp 21 hiện cùng những ký hiệu vô nghĩa. Ở bảng dưới, tuned lens, những từ hợp lý như method và that hiện ra từ khoảng lớp 9, và đáp án cuối đậm dần, tức xác suất cao dần, khi lên trên." width="470" loading="lazy">
<figcaption>Hình 1. Một mô hình ngôn ngữ nhỏ sẽ nói gì nếu phải dừng ở từng lớp. Hãy đọc mỗi cột từ dưới lên. Càng đậm: càng chắc chắn. Trên: logit lens. Dưới: tuned lens, đọc được cả các lớp thấp. Ở cột "Trans", phần đuôi "former" chỉ hiện ra gần trên cùng.
<span class="nb-credit">Nguồn: Belrose và cộng sự (2023), <a href="https://arxiv.org/abs/2303.08112">Eliciting Latent Predictions from Transformers with the Tuned Lens</a>. CC BY 4.0.</span></figcaption>
</figure>

Lens cho thấy mô hình chốt câu trả lời *lúc nào*. Nó không cho thấy bằng cách nào. Muốn biết điều đó, ta phải hiểu các con số trong vector có nghĩa gì.

## Một bộ phận sáng lên ở đâu? {#where-does-a-part-light-up}

Hình ảnh là chỗ dễ bắt đầu nhất, vì ta *nhìn thấy* được một bộ phận phản ứng với cái gì. Một [[Convolutional Neural Networks|mạng tích chập]] gồm nhiều kênh (channel). Mỗi kênh cho một con số ở từng vị trí trong ảnh. Phủ những con số này lên ảnh thành bản đồ nhiệt, ta thấy kênh đó hoạt động ở đâu.

<figure class="nb-fig">
<img src="/assets/img/notebook/mechanistic-activation-maps.png" alt="Ảnh một chú chó con và một chú mèo con, cùng mười hai bản sao có bản đồ nhiệt xếp thành bốn cột, từ lớp 1 đến lớp 4. Lớp 1: các đốm sáng mảnh dọc theo cạnh. Lớp 2: đường viền của hai cái đầu. Lớp 3: một bản đồ sáng ở mắt chó, một ở mũi, một ở miệng của cả hai con. Lớp 4: hai bản đồ phủ đầu chó, một phủ chú mèo." width="640" loading="lazy">
<figcaption>Hình 2. Mười hai kênh của một mạng ResNet-50, sáng ở nơi chúng hoạt động. Từ trái sang phải, các cạnh trở thành đường viền, rồi một con mắt, một cái mũi, một cái miệng, và cuối cùng là "đầu chó" và "mèo con". Không ai bảo mạng đi tìm mắt. (Lớp 1 đến 3: các kênh có đỉnh cao nhất, bỏ những kênh có đỉnh nằm ở mép ảnh. Lớp 4: hai kênh đóng góp nhiều nhất cho Labrador và một kênh đóng góp nhiều nhất cho mèo vằn. Tính riêng cho notebook này.)
<span class="nb-credit">Nguồn: ảnh gốc từ Olah và cộng sự (2017), <a href="https://distill.pub/2017/feature-visualization/">Feature Visualization</a>, Distill. CC BY 4.0.</span></figcaption>
</figure>

**Class activation map** (CAM) là tổng có trọng số của cột cuối cùng cho một lớp. Bài [[Interpretability#Smoothing and class activation maps|Interpretability]] có một cái để bạn tự ghép từng kênh một. Nó cho biết mạng đã nhìn vào đâu. Mechanistic interpretability hỏi tiếp: mỗi kênh trong số này đang tìm *cái gì*?

Bản đồ nhiệt cho thấy *ở đâu*. Để thấy *cái gì*, hãy bắt đầu từ nhiễu và thay đổi bức ảnh cho tới khi kênh đó hoạt động mạnh nhất có thể. Cách này gọi là **feature visualization**. Ghép hai thứ lại:

<figure class="nb-fig">
<img src="/assets/img/notebook/mechanistic-neurons-dog-cat.jpg" alt="Ảnh chó con và mèo con. Bên cạnh là bốn hình tạo ra giống đầu chó dưới tiêu đề neurons supporting Labrador retriever, và bốn hình giống mặt mèo, lông và đốm dưới neurons supporting tiger cat. Dưới mỗi hình là một bản đồ xám nhỏ có ô sáng hoặc tối ở nơi nơ-ron có tác động." width="640" loading="lazy">
<figcaption>Hình 3. Vì sao mạng này chọn "Labrador" hơn "mèo vằn"? Trên: thứ mà mỗi nơ-ron tìm. Dưới: chỗ trong ảnh mà nó lên tiếng cho chó (sáng) hoặc cho mèo (tối). Tai cụp và mõm chó thắng.
<span class="nb-credit">Nguồn: Olah và cộng sự (2018), <a href="https://distill.pub/2018/building-blocks/">The Building Blocks of Interpretability</a>, Distill, cắt từ hình gốc. CC BY 4.0.</span></figcaption>
</figure>

## Các bộ phận là gì? {#what-are-the-parts}

Đến đây có vẻ mỗi nơ-ron mang một ý nghĩa. Thử thêm vài nơ-ron nữa thì điều này sụp đổ. Dưới đây là những bức ảnh được tạo ra để kích thích một nơ-ron khác.

<figure class="nb-fig">
<img src="/assets/img/notebook/interpretability-polysemantic-neuron.jpg" alt="Ba ảnh vuông được tạo ra để kích thích một nơ-ron: ảnh thứ nhất đầy mặt mèo, ảnh thứ hai cho thấy thân xe cong và cửa kính của ô tô nhìn từ phía trước, ảnh thứ ba cho thấy chân và thân mèo đầy lông." width="600" loading="lazy">
<figcaption>Hình 4. Ba bức ảnh kích thích cùng một nơ-ron: mặt mèo, đầu xe ô tô, chân mèo.
<span class="nb-credit">Nguồn: Olah và cộng sự (2020), <a href="https://distill.pub/2020/circuits/zoom-in/">Zoom In: An Introduction to Circuits</a>, Distill. CC BY 4.0.</span></figcaption>
</figure>

Một nơ-ron như vậy là **đa nghĩa (polysemantic)**: nó có vài ý nghĩa không liên quan. Đọc từng nơ-ron một thì không đi đến đâu. Phỏng đoán tốt hơn gồm ba bước.

<figure class="nb-fig">
<img src="/assets/img/notebook/mechanistic-three-ideas.png" alt="Ba ô. Giả thuyết biểu diễn tuyến tính: ba mũi tên màu từ một điểm. Superposition: một mạng nhỏ có hai nơ-ron ở giữa, mỗi nơ-ron chứa nhiều màu. Học từ điển thưa: hai nơ-ron lẫn màu được mở ra thành ba nơ-ron mỗi cái một màu, rồi trộn lại." width="560" loading="lazy">
<figcaption>Hình 5. Màu là ý nghĩa. Trái: một ý nghĩa là một hướng, không phải một nơ-ron. Giữa: số ý nghĩa nhiều hơn số nơ-ron, nên mỗi nơ-ron mang một hỗn hợp. Phải: một lớp rộng hơn có thể tách chúng ra lại.
<span class="nb-credit">Nguồn: Sharkey và cộng sự (2025), <a href="https://arxiv.org/abs/2501.16496">Open Problems in Mechanistic Interpretability</a>. CC BY 4.0.</span></figcaption>
</figure>

**Một feature là một hướng.** Bạn đã gặp điều này ở [[Embeddings|vector từ]]: "hoàng gia" hay "số nhiều" là một hướng trong không gian, và một vector có thể có ít hay nhiều thứ đó. Muốn đọc một feature, lấy tích vô hướng của activation với hướng của nó.

**Superposition (chồng chập).** Một lớp có 1,000 con số đủ chỗ cho 1,000 hướng vuông góc. Vậy mà nó có vẻ lưu được nhiều feature hơn hẳn, bằng cách để các hướng *gần như* vuông góc. Sao lại được? Hãy thử chỉ với hai chiều.

<figure class="nb-fig">
<div class="nb-widget" data-widget="superpose" data-config='{"n": 5, "k": 1}'></div>
<figcaption>Thử xem: năm feature dùng chung hai chiều. Khi mỗi lúc chỉ một cái bật, feature nào cũng đọc đúng. Bây giờ cho hai cái bật cùng lúc: tổng (cam, nét gạch) chỉ vào giữa chúng, và việc đọc hỏng. Một feature được tính là bật khi vượt đường gạch ở 0.6.</figcaption>
</figure>

**Tính tay.** Năm hướng cách nhau $$72^\circ$$. Nếu chỉ feature 1 bật, hàng xóm số 2 đọc ra $$\cos 72^\circ = 0.31$$: chút nhiễu, dưới vạch. Nếu 1 và 3 cùng bật, feature 2 nằm giữa chúng đọc ra $$0.31 + 0.31 = 0.62$$ và có vẻ như đang bật, dù không phải. Còn chính feature 1 đọc ra $$1 + \cos 144^\circ = 0.19$$ và có vẻ như đang tắt.

Vậy superposition hoạt động **nếu mỗi lúc chỉ ít feature bật**. Với ý nghĩa thì đúng là thế: câu này không nói về mèo, ô tô, Việt Nam và luật thuế cùng một lúc. Và khi có nhiều chiều thì rộng chỗ hơn hẳn. Hai hướng ngẫu nhiên trong 512 chiều thường có cosine chỉ cỡ $$1/\sqrt{512} \approx 0.04$$.

## Sparse autoencoder tách các feature ra {#sparse-autoencoders-pull-the-features-apart}

Nếu các ý nghĩa bị trộn, ta có thể huấn luyện một mạng nhỏ thứ hai để tách chúng. **Sparse autoencoder** (SAE) viết lại một activation thành tổng của *ít* mục lấy từ một danh sách dài, gọi là từ điển.

<figure class="nb-fig">
<img src="/assets/img/notebook/mechanistic-sae-overview.png" alt="Ba bước. Mô hình ngôn ngữ chạy trên kho văn bản và activation được lấy mẫu giữa các khối. Sparse autoencoder biến vector activation thành một danh sách hệ số dài hơn, phần lớn trống, rồi đổi ngược lại. Một bảng sau đó đặt tên cho từng feature kèm điểm số, ví dụ từ kết thúc bằng ing, 0.56, và thuật ngữ hóa học, 0.38." width="640" loading="lazy">
<figcaption>Hình 6. Ghi lại các activation (a), học một từ điển mà mỗi lúc chỉ vài mục bật (b), rồi xem những đoạn chữ làm một mục bật lên và đặt tên cho nó (c).
<span class="nb-credit">Nguồn: Cunningham và cộng sự (2023), <a href="https://arxiv.org/abs/2309.08600">Sparse Autoencoders Find Highly Interpretable Features in Language Models</a>. CC BY 4.0.</span></figcaption>
</figure>

SAE làm việc theo hai bước. Trước hết nó đọc activation $$h$$ và viết ra một danh sách $$f$$ dài hơn, mỗi mục của từ điển một số. Mỗi số cho biết mục đó có mặt mạnh đến đâu, và phần lớn các số bằng không. Sau đó nó dựng lại activation từ danh sách này. Bản dựng lại được gọi là $$\hat h$$:

$$
f = \mathrm{ReLU}(W_e h + b_e), \qquad \hat h = W_d f + b_d .
$$

Các ma trận $$W_e$$, $$W_d$$ và các độ dời $$b_e$$, $$b_d$$ được học. ReLU đổi số âm thành không, và đó là cách một mục bị tắt. Mỗi cột của $$W_d$$, giữ ở độ dài 1, là hướng của một feature, nên $$W_d f$$ cộng hướng của các mục đang bật, mỗi hướng nhân với số của nó trong $$f$$.

Việc huấn luyện có hai mục tiêu: dựng lại activation cho tốt, và dùng ít mục thôi. Loss có một số hạng cho mỗi mục tiêu, và số $$\lambda$$ quy định mục tiêu thứ hai nặng đến đâu:

$$
\mathcal{L} = \lVert h - \hat h \rVert^2 + \lambda \sum_i f_i .
$$

**Tính tay.** Vì sao số hạng thứ hai tìm ra đúng bộ phận? Giả sử từ điển có các hướng $$(1,0)$$, $$(0,1)$$ và đường chéo $$(0.71, 0.71)$$. Activation $$(1, 1)$$ dựng lại được theo hai cách:

- bằng hai hướng đầu, mỗi hướng mang số 1. Tổng các số, tức cái giá phải trả, là $$1 + 1 = 2$$;
- bằng riêng đường chéo, mang số 1.41, vì $$1.41 \times 0.71 \approx 1$$. Cái giá là $$1.41$$.

Cả hai đều dựng lại được activation, nên số hạng đầu của loss không chọn được giữa chúng. Số hạng thứ hai thì chọn được: nó thích *một* khái niệm vừa khít hơn là hai khái niệm tình cờ cộng lại đúng.

**Kết quả ra sao?** Trong Claude 3 Sonnet, một SAE tìm được hàng triệu feature (Templeton và cộng sự, 2024). Một cái bật lên với cầu Golden Gate, trong nhiều ngôn ngữ và cả trong ảnh, dù SAE chỉ được huấn luyện trên chữ. Và nó không chỉ là một cái nhãn. Khi các nhà nghiên cứu giữ feature này ở mức gấp mười lần giá trị lớn nhất bình thường rồi hỏi mô hình nó là gì, nó nói nó *chính là* cầu Golden Gate.

Cách này cũng dùng được cho ảnh. Ở đây một SAE được huấn luyện trên CLIP, một mạng nối ảnh với chữ.

<figure class="nb-fig">
<img src="/assets/img/notebook/mechanistic-sae-photos.jpg" alt="Tám nhóm, mỗi nhóm bốn ảnh, có ô màu ở nơi một feature hoạt động: chữ Rock trên biển hiệu và áo, sọc đen trắng, điện thoại đang dùng, dấu chân thú, thuốc lá, cầu bắc qua nước, tàu container, và ảnh mờ." width="640" loading="lazy">
<figcaption>Hình 7. Tám feature trong số 24,576, mỗi cái kèm bốn ảnh làm nó bật lên. Vàng: hoạt động mạnh nhất. Hãy nhìn các dấu chân thú: vẽ trên mũ bảo hiểm, in trên quả bóng, may trên tay áo. Feature này là ý tưởng, không phải các điểm ảnh.
<span class="nb-credit">Nguồn: Stevens và cộng sự (2025), <a href="https://arxiv.org/abs/2502.06755">Interpretable and Testable Vision Features via Sparse Autoencoders</a>. CC BY 4.0.</span></figcaption>
</figure>

## Kiểm chứng một đặc trưng bằng cách thay đổi nó {#testing-a-feature-by-changing-it}

<figure class="nb-fig">
<img src="/assets/img/notebook/mechanistic-sae-sand.jpg" alt="Ảnh bãi biển qua bốn bước. Dự đoán ban đầu: các ô góc dưới bên phải được gán nhãn cát, màu vàng. Ảnh đầu vào với các ô này được đánh dấu. Bốn ảnh ví dụ mà feature tìm được hoạt động ở chỗ có cát. Dự đoán sau khi tắt feature: các ô từng là cát nay được gán nhãn đất hoặc biển, phần còn lại gần như không đổi." width="640" loading="lazy">
<figcaption>Hình 8. Từ trái sang phải: mạng gán nhãn cát cho một phần bãi biển. Feature nào hoạt động ở đó? Các ví dụ khác của nó cũng là cát. Tắt nó ở mọi chỗ, và cát biến thành "đất" và "biển", còn trời và núi gần như giữ nguyên.
<span class="nb-credit">Nguồn: Stevens và cộng sự (2025), <a href="https://arxiv.org/abs/2502.06755">Interpretable and Testable Vision Features via Sparse Autoencoders</a>. CC BY 4.0.</span></figcaption>
</figure>

Cây cầu và bãi biển cho thấy quy tắc quan trọng nhất của lĩnh vực này. Một feature bật *cùng lúc với* một hành vi thì chưa chứng minh được gì nhiều. **Hãy thay đổi nó, và xem hành vi có đổi không.**

Công cụ chuẩn là **activation patching**. Nó cần hai prompt chỉ khác nhau một điểm, sao cho câu trả lời đúng cũng khác nhau. Ví dụ:

- prompt sạch: "When *John* and Mary went to the store, Mary gave a drink to ...", tên đúng là John;
- prompt bị thay: "When *Bob* and Mary went to the store, Mary gave a drink to ...", tên đúng là Bob.

Sau đó:

1. Chạy mô hình trên prompt sạch và lưu lại các activation.
2. Chạy mô hình trên prompt bị thay, nhưng thế một activation, ví dụ đầu ra của một attention head, bằng activation đã lưu.
3. Xem câu trả lời. Nếu nó quay từ Bob về John, chỗ đó mang thông tin về cái tên.

<figure class="nb-fig">
<img src="/assets/img/notebook/mechanistic-activation-patching.png" alt="Trái: hai lưới activation. Lần chạy sạch với John và Mary màu xanh lá, lần chạy bị thay với Bob và Mary màu đỏ. Một activation xanh được chép vào lưới đỏ và người ta quan sát đầu ra. Phải: bản đồ nhiệt theo lớp và attention head; chỉ vài ô có màu đậm." width="620" loading="lazy">
<figcaption>Hình 9. (a) Một activation từ lần chạy sạch (xanh) được đặt vào lần chạy bị thay (đỏ). (b) Lặp lại cho mọi attention head của mạng. Phần lớn các ô rất nhạt: chỉ vài head quan trọng với việc này.
<span class="nb-credit">Nguồn: Zhang và Nanda (2023), <a href="https://arxiv.org/abs/2309.16042">Towards Best Practices of Activation Patching in Language Models</a>. CC BY 4.0.</span></figcaption>
</figure>

**Tính tay.** Hãy đo mô hình thích John hơn Bob bao nhiêu: 3 ở lần chạy sạch, −1 ở lần chạy bị thay, 2 sau khi chép một head. Hai lần chạy cách nhau 4, và việc chép lấy lại được 3 trong 4 đó. Vậy head này khôi phục

$$
\frac{\text{patched} - \text{corrupted}}{\text{clean} - \text{corrupted}} = \frac{2 - (-1)}{3 - (-1)} = 0.75
$$

của hành vi. Bằng không nghĩa là nó không tham gia, bằng một nghĩa là nó gánh tất cả.

## Circuit {#circuits}

**Circuit** (mạch) là một nhóm bộ phận cùng nhau thực hiện một việc. Trong mạng xử lý ảnh, ta nhìn thấy được nó.

<figure class="nb-fig">
<img src="/assets/img/notebook/mechanistic-car-circuit.jpg" alt="Ba hình bên trái, cửa kính, thân xe và bánh xe, mỗi hình kèm một lưới trọng số nhỏ màu đỏ và xanh. Cửa kính: đỏ ở trên, xanh ở dưới. Thân xe: đỏ, chủ yếu ở dưới. Bánh xe: xanh ở trên, đỏ ở dưới. Các đường cong dẫn tới bộ phát hiện ô tô bên phải." width="620" loading="lazy">
<figcaption>Hình 10. Một bộ phát hiện ô tô và ba nơ-ron tạo nên nó. Các lưới là trọng số thật. Đỏ: "tôi muốn thấy cái này ở đây". Xanh: "đừng ở đây". Hãy đọc chúng như một câu: cửa kính ở trên, bánh xe ở dưới.
<span class="nb-credit">Nguồn: Olah và cộng sự (2020), <a href="https://distill.pub/2020/circuits/zoom-in/">Zoom In: An Introduction to Circuits</a>, Distill. CC BY 4.0.</span></figcaption>
</figure>

Trong mô hình ngôn ngữ, circuit đơn giản và nổi tiếng nhất xoay quanh **induction head**: nó tìm chỗ trước đó mà từ hiện tại đã xuất hiện, rồi chép lại từ đứng sau. "Mr Dursley ... Mr" → "Dursley". Nó góp phần giúp mô hình [[In-Context Learning|học từ prompt]].

Cái lớn hơn được nghiên cứu kỹ nhất hoàn thành câu *"When Mary and John went to the store, John gave a drink to ..."* trong GPT-2 small. Con người thấy ngay đó phải là Mary. Circuit tìm được bên trong mạng gồm 26 attention head.

<figure class="nb-fig">
<img src="/assets/img/notebook/mechanistic-ioi-circuit.png" alt="Sơ đồ. Câu chạy dọc bên trái, đánh dấu Mary, John, went, John thứ hai và từ cuối to. Duplicate token head, previous token head và induction head nhận ra John xuất hiện hai lần. Chúng chuyển cho S-inhibition head, các head này tác động lên name mover head. Name mover chép Mary ra đầu ra. Bên cạnh có backup và negative name mover." width="640" loading="lazy">
<figcaption>Hình 11. Hãy đọc từ trái sang phải như ba lệnh. Tên nào xuất hiện hai lần? (hồng, be, vàng) Đừng nhìn vào tên đó. (xám) Chép cái tên còn lại. (xanh ngọc) Các số nhỏ là lớp và head.
<span class="nb-credit">Nguồn: Wang và cộng sự (2022), <a href="https://arxiv.org/abs/2211.00593">Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small</a>. CC BY 4.0.</span></figcaption>
</figure>

Đây là một thuật toán mà con người theo dõi được, tìm thấy bên trong một mạng không ai lập trình. Các tác giả đã kiểm tra: khi tắt hết phần còn lại, circuit này giữ được 87% hiệu năng. Họ cũng gặp một bất ngờ. Khi bỏ các head chép chính, những head khác vốn im lặng liền làm thay. Vì vậy, bỏ một bộ phận mà *không* thấy gì thay đổi thì chưa chứng minh được bộ phận đó vô dụng.

Với mô hình lớn, lần theo bằng tay là vô vọng. **Attribution graph** làm việc này tự động cho từng prompt một, với các feature là bộ phận. Hỏi Claude 3.5 Haiku thủ phủ của bang có thành phố Dallas, và đồ thị cho thấy một bước ở giữa không hề được viết ra: *Dallas → Texas → Austin*. Bằng chứng lại là một phép thay đổi:

| Thay các feature "Texas" bằng feature của | Mô hình trả lời |
|---|---|
| (không đổi gì) | Austin |
| California | Sacramento |
| Georgia | Atlanta |

Các tác giả nói thẳng về giới hạn: đồ thị như vậy cho họ một lời giải thích thỏa đáng với khoảng một phần tư số prompt đã thử.

## Tin được đến đâu? {#how-far-can-we-trust-it}

Rất dễ nhìn ra quy luật trong một cỗ máy có hàng tỉ bộ phận. Ba kết quả dưới đây cho thấy vì sao cần thận trọng.

**1. Feature không phải lúc nào cũng là công cụ tốt nhất.** Nếu bạn muốn phát hiện điều gì đó, chẳng hạn một đoạn chữ có phải lời phàn nàn không, feature của SAE có giúp được không?

<figure class="nb-fig">
<img src="/assets/img/notebook/mechanistic-sae-probes.png" alt="Biểu đồ cột: AUC trên tập kiểm tra của logistic regression và probe dùng SAE trong năm điều kiện. Bình thường 0.94 so với 0.91, ít dữ liệu 0.84 so với 0.80, lệch lớp 0.93 so với 0.90, nhãn nhiễu 0.83 so với 0.81, ngoài phân phối 0.83 so với 0.72. Lần nào logistic regression cũng dẫn trước." width="480" loading="lazy">
<figcaption>Hình 12. Phát hiện các thuộc tính của văn bản trên 113 tập dữ liệu. Một [[Logistic Regression|logistic regression]] bình thường trên activation thô (đỏ) trung bình thắng loại dùng feature của SAE (xanh) ở mọi điều kiện. OOD: dữ liệu kiểm tra thuộc kiểu khác.
<span class="nb-credit">Nguồn: Kantamneni và cộng sự (2025), <a href="https://arxiv.org/abs/2502.16681">Are Sparse Autoencoders Useful? A Case Study in Sparse Probing</a>, cắt từ hình gốc, đã xóa một cột trống. CC BY 4.0.</span></figcaption>
</figure>

**2. Một feature dễ đọc có thể chẳng nói gì về mô hình.** Heap và cộng sự (2025) huấn luyện SAE trên những mạng có trọng số *ngẫu nhiên*, tức là chưa học được gì.

<figure class="nb-fig">
<img src="/assets/img/notebook/mechanistic-sae-random.png" alt="Tám biểu đồ ROC cho các lớp 1 đến 29. Đường xám của mô hình đã huấn luyện và các đường màu của mô hình ngẫu nhiên nằm sát nhau, cao hơn hẳn đường chéo; ở các lớp sau, đường ngẫu nhiên còn cao hơn. Đường đen đối chứng đi theo đường chéo. AUC: đã huấn luyện 0.79, các bản ngẫu nhiên 0.87 đến 0.88, đối chứng 0.50." width="560" loading="lazy">
<figcaption>Hình 13. Mô tả tự động của các feature dự đoán đúng lúc chúng bật đến đâu; đường càng cao càng tốt. Mạng đã huấn luyện (xám) không hơn gì các mạng ngẫu nhiên (màu). Các mô tả nắm được quy luật của văn bản, thứ mà mạng nào cũng truyền qua.
<span class="nb-credit">Nguồn: Heap và cộng sự (2025), <a href="https://arxiv.org/abs/2501.17727">Automated Interpretability Metrics Do Not Distinguish Trained and Random Transformers</a>. CC BY 4.0.</span></figcaption>
</figure>

**3. Câu trả lời phụ thuộc vào việc hỏi đúng câu.** Một mạng nhỏ chỉ được huấn luyện để dự đoán các nước đi hợp lệ trong trò cờ Othello. Bên trong nó có giữ hình ảnh của bàn cờ không? Các nhà nghiên cứu thử đọc từng ô từ các activation:

| Người đọc tìm gì | Cách đọc | Số ô đọc đúng |
|---|---|---|
| đen, trắng hay trống | đường thẳng (tuyến tính) | 74% |
| đen, trắng hay trống | đường cong (phi tuyến) | 98% |
| **của tôi, của bạn** hay trống | đường thẳng (tuyến tính) | **99.5%** |

Lúc đầu, có vẻ bàn cờ được lưu theo một cách phức tạp (Li và cộng sự, 2022). Sau đó Nanda và cộng sự (2023) nhận ra rằng mạng không nghĩ theo màu. Nó nghĩ theo "của tôi" và "của bạn", và điều này đổi sau mỗi nước đi. Với câu hỏi đó, bàn cờ hiện ra ngay. Một cuộc tìm kiếm thất bại có thể nói về câu hỏi nhiều hơn là về mạng.

**Trước khi tin một khẳng định, hãy kiểm tra bốn điều.**

1. Họ có *thay đổi* bộ phận đó không, hay chỉ quan sát?
2. Họ có so với một mạng ngẫu nhiên và một cách làm đơn giản không?
3. Các ví dụ đến từ một quy trình cố định, hay là những cái đẹp nhất được chọn ra?
4. Bao nhiêu phần của hành vi được giải thích, và phần còn lại thì sao?

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một nơ-ron phản ứng với văn bản pháp luật và với ảnh chó. Mạng có bị hỏng không?</summary>

Không. Đây là điều mà superposition dự đoán: số feature nhiều hơn số nơ-ron, nên feature là những hướng trải trên nhiều nơ-ron, và một nơ-ron tham gia vào vài feature. Văn bản pháp luật và chó hiếm khi đi cùng nhau, nên dùng chung ít tốn kém (xem [Các bộ phận là gì?](#what-are-the-parts)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bốn hướng trong mặt phẳng cách nhau 90°, nên 1 và 3 ngược chiều nhau. Feature 1 và 3 đọc ra bao nhiêu khi cả hai cùng bật?</summary>

Cả hai đọc ra $$1 + \cos 180^\circ = 0$$. Chúng triệt tiêu nhau, và lớp này trông như không có gì bật. Chỉ những feature không bao giờ xuất hiện cùng nhau mới dùng chung được hai hướng ngược nhau (xem [Các bộ phận là gì?](#what-are-the-parts)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một head luôn bật khi mô hình mắc lỗi ngữ pháp. Một đồng nghiệp kết luận rằng nó gây ra lỗi. Bạn sẽ làm gì?</summary>

Can thiệp. Chép activation của head này từ một lần chạy không mắc lỗi sang, rồi đo xem hành vi đúng quay lại bao nhiêu. Nếu không có gì thay đổi, hãy tìm các head dự phòng trước khi nói nó không liên quan (xem [Kiểm chứng một đặc trưng bằng cách thay đổi nó](#testing-a-feature-by-changing-it)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một SAE trên mô hình của bạn cho ra những feature có tên rõ ràng. Phép so sánh nào cho biết chúng phản ánh điều mô hình đã *học*?</summary>

Huấn luyện cùng loại SAE đó trên cùng kiến trúc nhưng với trọng số ngẫu nhiên, rồi chấm điểm cả hai theo cùng một cách. Nếu cả hai đạt điểm ngang nhau thì điểm số đó không chứng tỏ mô hình đã học được gì. Sau đó thay đổi một feature và xem đầu ra có đổi theo không (xem [Tin được đến đâu?](#how-far-can-we-trust-it)).

</details>

## Tìm hiểu thêm {#learn-more}

- Neel Nanda, [Getting started in mechanistic interpretability](https://www.neelnanda.io/mechanistic-interpretability/getting-started): điểm bắt đầu quen thuộc, có bài tập.
- [Neuronpedia](https://www.neuronpedia.org/): xem các feature thật của những mô hình mở, và tự tăng giảm chúng.
- Olah và cộng sự, [Feature Visualization](https://distill.pub/2017/feature-visualization/) (2017), và [The Building Blocks of Interpretability](https://distill.pub/2018/building-blocks/) (2018), nơi bạn tự di chuột lên chú chó con.
- Olah và cộng sự (2020), [Zoom In](https://distill.pub/2020/circuits/zoom-in/): các circuit trong một mạng xử lý ảnh, hình rất đẹp.
- Elhage và cộng sự (2022), [Toy Models of Superposition](https://arxiv.org/abs/2209.10652): khi nào và vì sao mạng dồn các feature vào nhau.
- Templeton và cộng sự (2024), [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/): hàng triệu feature trong một mô hình lớn, trong đó có cây cầu.
- Lindsey và cộng sự (2025), [On the Biology of a Large Language Model](https://transformer-circuits.pub/2025/attribution-graphs/biology.html): phép cộng, Dallas, gieo vần và nhiều nữa, có một phần về giới hạn.
- Olsson và cộng sự (2022), [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895), và Li và cộng sự (2022), [Othello-GPT](https://arxiv.org/abs/2210.13382), cùng [bài tiếp theo của Nanda và cộng sự (2023)](https://arxiv.org/abs/2309.00941).
- Sharkey và cộng sự (2025), [Open Problems in Mechanistic Interpretability](https://arxiv.org/abs/2501.16496): những điều chưa ai làm được.
