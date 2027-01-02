---
title: Overfitting and Generalization
subtitle: "Quá khớp và khả năng tổng quát hóa"
updated: 2027-01-02
order: 3
tags: [foundations]
aliases: [Overfitting, Bias-Variance Tradeoff]
---

> **Vì sao quan trọng?** Làm ra một mô hình trả lời đúng các ví dụ huấn luyện thì dễ. Điều ta muốn là sai số thấp trên dữ liệu mới, và hai đại lượng này có thể đi ngược hướng nhau: sai số huấn luyện giảm trong khi sai số trên dữ liệu mới lại tăng. Bài này giải thích vì sao. Nó cho bạn biết khi nào nên làm mô hình lớn hơn, khi nào nên kìm nó lại, và vì sao phải để riêng một số ví dụ để kiểm tra nó.

**Cần biết trước:** [[What Is Machine Learning]] · [[Loss Functions]] · [[Expectation and Variance]]<br>**Đọc tiếp:** [[Regularization]] · [[Train, Validation and Test Sets]] · [[Decision Trees and Ensembles]] · [[Neural Networks]]
{: .nb-path}

## Học thuộc lòng và học thật {#memorizing-versus-learning}

Một sinh viên học thuộc từng chữ đáp án của các đề cũ sẽ được 100% trên chính các đề đó nhưng trượt khi gặp đề mới: đó là **overfitting** (quá khớp). Một sinh viên chỉ học được mẹo "đáp án thường là C" thì làm kém ở cả hai loại đề: đó là **underfitting** (chưa khớp). Điều ta muốn nằm ở giữa hai trường hợp đó: một mô hình học được quy luật sẽ gặp lại trong dữ liệu mới, nhưng không học **nhiễu**, tức những điều ngẫu nhiên chỉ có ở riêng các ví dụ này.

Mô hình rơi vào đâu phụ thuộc vào hai yếu tố:

- **Độ chệch (bias)**: sai số do mô hình quá đơn giản, không biểu diễn được sự thật (một đường thẳng không thể vẽ ra một làn sóng).
- **Phương sai (variance)**: sai số do mô hình linh hoạt đến mức thay đổi rất nhiều khi tập huấn luyện thay đổi (nó khớp luôn cả nhiễu của từng tập dữ liệu).

<figure class="nb-fig">
<div class="nb-widget" data-widget="regression" data-config='{"degree":3,"test":true}'></div>
<figcaption>Hình 1. Các điểm màu cam là mười mẫu của làn sóng sin(2πx), mỗi điểm bị nhiễu ngẫu nhiên đẩy lên hoặc xuống. Đường màu xanh dương là đa thức khớp với chúng có sai số bình phương nhỏ nhất. Bậc của đa thức là lũy thừa cao nhất của x mà nó được dùng: bậc 1 là đường thẳng a + bx, bậc 3 có thêm x² và x³. Các vòng tròn rỗng màu xanh lá là 30 điểm mới lấy từ cùng làn sóng có nhiễu đó, không dùng khi khớp (dữ liệu giữ lại). Thử xem: ở bậc 1, đường thẳng không thể đi theo làn sóng (độ chệch cao); bậc 3 bám sát làn sóng; bậc 9 đi qua mọi điểm huấn luyện và uốn lượn giữa chúng, nên sai số trên dữ liệu giữ lại tăng vọt. Panel bên phải theo dõi cả hai sai số theo bậc: sai số huấn luyện chỉ có giảm. Ở bậc 9, hãy kéo nhẹ một điểm và xem cả đường cong thay đổi nhiều thế nào: độ nhạy đó chính là phương sai.</figcaption>
</figure>

Đây là các sai số trong hình, viết thành số. MSE (mean squared error) là sai số bình phương trung bình, tức bình phương khoảng cách giữa dự đoán và giá trị đích, lấy trung bình trên các điểm. Khi bậc tăng $$1 \to 3 \to 9$$, MSE trên mười điểm huấn luyện giảm $$0.250 \to 0.059 \to 0.000$$. MSE trên 30 điểm giữ lại thì giảm trước rồi tăng, $$0.27 \to 0.07 \to 0.51$$. Ở bậc 9, đường cong có mười hệ số cho mười điểm, đủ để đi qua chính xác mọi điểm.

## Khoảng cách tổng quát hóa {#the-generalization-gap}

Gọi $$\theta$$ là các tham số của một mô hình, tức những con số mà huấn luyện điều chỉnh. Ký hiệu $$R(\theta)$$ là rủi ro thật của nó, tức loss kỳ vọng trên dữ liệu mới, và $$\hat{R}(\theta)$$ là sai số huấn luyện, tức loss trung bình trên $$n$$ ví dụ huấn luyện ([[What Is Machine Learning]]). Huấn luyện trả về bộ tham số có sai số huấn luyện thấp nhất; ta gọi nó là $$\hat\theta$$. **Khoảng cách tổng quát hóa** (generalization gap) cho biết mô hình đã huấn luyện này làm kém đi bao nhiêu trên dữ liệu mới so với trên dữ liệu huấn luyện:

$$
\text{gap} = R(\hat\theta) - \hat{R}(\hat\theta).
$$

**Vì sao sai số huấn luyện lạc quan quá mức.** Với một $$\theta$$ *cố định*, được chọn trước khi nhìn vào dữ liệu, $$\hat{R}(\theta)$$ là trung bình của $$n$$ giá trị loss độc lập, nên kỳ vọng của nó đúng bằng $$R(\theta)$$. Ta gọi ước lượng như vậy là trung thực: lúc cao quá, lúc thấp quá, nhưng trung bình thì đúng. Vấn đề là $$\hat\theta$$ không cố định. Nó được chọn ra *chính vì* nó cho điểm tốt trên đúng những điểm dữ liệu này, kể cả phần nhiễu của chúng.

Để thấy ảnh hưởng của việc đó, hãy so $$\hat\theta$$ với $$\theta^\ast$$, tham số tốt nhất theo rủi ro thật. $$\theta^\ast$$ không phụ thuộc vào dữ liệu huấn luyện.

1. Trên dữ liệu huấn luyện, $$\hat\theta$$ cho điểm ít nhất là tốt bằng $$\theta^\ast$$, vì huấn luyện đã chọn sai số huấn luyện thấp nhất: $$\hat{R}(\hat\theta) \le \hat{R}(\theta^\ast)$$.
2. $$\theta^\ast$$ là cố định, nên tính trung bình thì sai số huấn luyện của nó là trung thực: $$\mathbb{E}\big[\hat{R}(\theta^\ast)\big] = R(\theta^\ast)$$.
3. Trên dữ liệu mới, không tham số nào hơn được $$\theta^\ast$$: $$R(\theta^\ast) \le R(\hat\theta)$$.

Lấy trung bình theo các tập huấn luyện rồi ghép ba điều lại:

$$
\mathbb{E}\big[\hat{R}(\hat\theta)\big] \le R(\theta^\ast) \le \mathbb{E}\big[R(\hat\theta)\big] .
$$

Nói bằng lời: tính trung bình, sai số huấn luyện của mô hình đã học không vượt quá rủi ro tốt nhất có thể đạt, còn rủi ro thật của nó thì không thấp hơn mức đó. Vậy trung bình thì sai số huấn luyện thấp hơn thực tế, và ước lượng trung thực duy nhất cho $$R(\hat\theta)$$ phải đến từ dữ liệu mà mô hình chưa từng thấy ([[Train, Validation and Test Sets]]).

**Khoảng cách lớn đến đâu?** Với mô hình tuyến tính khớp bằng bình phương tối thiểu (sai số bình phương nhỏ nhất), ta có câu trả lời chính xác. Mô hình có $$d$$ tham số và được huấn luyện trên $$n$$ điểm, với $$d \le n$$. Mỗi giá trị đích là đầu ra của một hàm tuyến tính thật cộng với nhiễu ngẫu nhiên có phương sai $$\sigma^2$$. Để kiểm tra, ta lấy lại đúng $$n$$ đầu vào đó nhưng rút nhiễu mới cho các giá trị đích. Khi đó, tính trung bình,

$$
\text{train MSE} = \sigma^2\Big(1 - \frac{d}{n}\Big), \qquad \text{test MSE} = \sigma^2\Big(1 + \frac{d}{n}\Big), \qquad \text{gap} = \frac{2\sigma^2 d}{n}.
$$

Tỉ số $$d/n$$ quyết định tất cả. Nhiều tham số hơn làm khoảng cách lớn lên, nhiều dữ liệu hơn làm nó nhỏ lại. Với $$n = 20$$ điểm, $$d = 5$$ tham số và $$\sigma^2 = 1$$, ta có $$d/n = 0.25$$, nên MSE huấn luyện là $$1 - 0.25 = 0.75$$, MSE kiểm tra là $$1 + 0.25 = 1.25$$ và khoảng cách là 0.5. Khi $$d = n$$, mô hình đi qua mọi điểm huấn luyện: sai số huấn luyện bằng 0 và sai số kiểm tra bằng $$2\sigma^2$$. Một mô hình khớp được bao nhiêu hàm khác nhau gọi là **năng lực** (capacity) của nó. Ở đây năng lực được đo bằng số tham số.

## Phân tách độ chệch – phương sai {#the-bias-variance-decomposition}

Khoảng cách cho biết *rằng* sai số kiểm tra lớn hơn sai số huấn luyện. Phép phân tách cho biết sai số kiểm tra *đến từ đâu*.

Hãy tưởng tượng ta huấn luyện cùng một mô hình trên nhiều tập huấn luyện khác nhau rồi xem các dự đoán của nó tại một đầu vào. Chúng có thể sai theo hai cách:

- **Độ chệch (bias)**: *trung bình* của các dự đoán lệch khỏi giá trị thật. Lỗi không nằm ở một tập huấn luyện nào; chính mô hình bị lệch.
- **Phương sai (variance)**: các dự đoán phân tán, vì mỗi tập huấn luyện cho ra một mô hình khác. Nếu chỉ có một tập dữ liệu, bạn chỉ huấn luyện được một mô hình, nên bạn không bao giờ nhìn thấy sự phân tán này.

**Nhiễu** trong chính giá trị đích kiểm tra là phần thứ ba, và không mô hình nào loại bỏ được nó. Mục [Tính tay độ chệch và phương sai](#bias-and-variance-by-hand) tính cả ba phần cho bốn dự đoán.

Với loss bình phương, ba phần này cộng lại chính xác. Đặt $$y = f(x) + \varepsilon$$, trong đó $$f$$ là hàm thật và nhiễu $$\varepsilon$$ có trung bình 0, phương sai $$\sigma^2$$. Gọi $$\hat f_{\mathcal{D}}$$ là mô hình huấn luyện trên một tập dữ liệu ngẫu nhiên $$\mathcal{D}$$. Cố định một đầu vào $$x$$ rồi lấy trung bình sai số bình phương qua nhiều tập huấn luyện và nhiều lần rút nhiễu kiểm tra. Kết quả là tổng của ba số hạng: bình phương khoảng cách từ dự đoán trung bình tới giá trị thật; mức phân tán của các dự đoán; và nhiễu:

$$
\mathbb{E}\big[(y - \hat f_{\mathcal{D}}(x))^2\big] = \underbrace{\big(\mathbb{E}[\hat f_{\mathcal{D}}(x)] - f(x)\big)^2}_{\text{bias}^2} + \underbrace{\operatorname{Var}\big[\hat f_{\mathcal{D}}(x)\big]}_{\text{variance}} + \underbrace{\sigma^2}_{\text{noise}}.
$$

Chứng minh tách sai số hai lần: trước hết tách phần nhiễu, sau đó so mô hình với trung bình của chính nó qua các tập huấn luyện. Mỗi lần, khai triển $$(a + b)^2 = a^2 + 2ab + b^2$$ cho một số hạng ở giữa $$2ab$$, gọi là số hạng chéo. Cả hai lần, nó đều có trung bình bằng 0, nên chỉ còn lại các bình phương.

<details class="nb-more" markdown="1">
<summary markdown="span">Chứng minh, qua hai bước</summary>

Viết gọn $$f = f(x)$$, $$\hat f = \hat f_{\mathcal{D}}(x)$$ và $$\bar f = \mathbb{E}_{\mathcal{D}}[\hat f]$$, tức dự đoán trung bình qua các tập huấn luyện. Nhiễu kiểm tra $$\varepsilon$$ độc lập với tập huấn luyện.

Bước 1, tách phần nhiễu ra. Thay $$y = f + \varepsilon$$ rồi khai triển bình phương:

$$
\mathbb{E}\big[(f + \varepsilon - \hat f)^2\big] = \mathbb{E}\big[(f - \hat f)^2\big] + 2\,\mathbb{E}\big[\varepsilon\,(f - \hat f)\big] + \mathbb{E}[\varepsilon^2].
$$

Số hạng ở giữa bằng $$2\,\mathbb{E}[\varepsilon]\,\mathbb{E}[f - \hat f] = 0$$ (do độc lập, rồi do $$\mathbb{E}[\varepsilon] = 0$$). Số hạng cuối bằng $$\sigma^2$$.

Bước 2, tách sai số của mô hình quanh dự đoán trung bình. Cộng rồi trừ $$\bar f$$:

$$
\mathbb{E}\big[(f - \hat f)^2\big] = \mathbb{E}\Big[\big((f - \bar f) + (\bar f - \hat f)\big)^2\Big]
$$

$$
= (f - \bar f)^2 + 2\,(f - \bar f)\,\mathbb{E}[\bar f - \hat f] + \mathbb{E}\big[(\bar f - \hat f)^2\big].
$$

$$f - \bar f$$ là một hằng số, và $$\mathbb{E}[\bar f - \hat f] = \bar f - \bar f = 0$$, nên số hạng chéo biến mất. Phần còn lại là $$(f - \bar f)^2$$, tức bình phương độ chệch, cộng với $$\mathbb{E}[(\hat f - \bar f)^2]$$, tức phương sai. Lấy trung bình thêm theo $$x$$, ta được phép phân tách của MSE kiểm tra kỳ vọng.

</details>

**Điều rút ra được.** Mô hình lớn hơn có thể tiến gần hàm thật hơn, nên thường có độ chệch thấp hơn. Nó cũng bám theo nhiễu của tập huấn luyện sát hơn, nên thường có phương sai cao hơn. Không mô hình nào có sai số kỳ vọng thấp hơn số hạng nhiễu. Phép phân tách cũng cho thấy vì sao lấy trung bình lại có ích. Huấn luyện $$M$$ mô hình trên các tập dữ liệu độc lập rồi lấy trung bình các dự đoán của chúng. Dự đoán trung bình vẫn ở chỗ cũ, nên độ chệch không đổi, nhưng phương sai được chia cho $$M$$. Nếu các mô hình hay mắc cùng những lỗi, chẳng hạn vì dùng chung dữ liệu huấn luyện, thì phương sai giảm ít hơn.

Hình 1 khớp đa thức trên một tập dữ liệu. Hình 2 lặp lại thí nghiệm trên nhiều tập dữ liệu và đo trực tiếp các số hạng của phép phân tách: bias² giảm theo bậc, phương sai tăng, và sai số kiểm tra kỳ vọng, tức tổng của chúng cộng với mức sàn nhiễu, vẽ thành hình chữ **U**.

<figure class="nb-fig">
<div class="nb-widget" data-widget="bias-variance" data-config='{"degree":3,"n":10,"noise":0.25}'></div>
<figcaption>Hình 2. Ba mươi tập dữ liệu, mỗi tập mười điểm, lấy từ cùng làn sóng như trong Hình 1. Các đầu vào x giống nhau ở mọi tập, chỉ có nhiễu (phương sai σ²) là mới. Mỗi tập được khớp bằng bậc đã chọn (nét mảnh màu xanh dương), cùng với đường khớp trung bình (màu cam) và hàm thật (màu xanh lá, nét đứt). Thử xem: ở bậc 1, các đường khớp giống nhau nhưng đều trượt khỏi làn sóng (độ chệch); ở bậc 9, tính trung bình thì chúng đúng nhưng từng đường tản mát rất mạnh (phương sai). Panel bên phải đo bias², phương sai và tổng của chúng cộng σ², tức sai số kiểm tra kỳ vọng, theo bậc: chữ U có điểm thấp nhất quanh bậc 3. Cho mỗi tập dữ liệu thêm điểm thì đường phương sai hạ xuống, nên có thể dùng bậc cao hơn trước khi sai số bắt đầu tăng.</figcaption>
</figure>

## Tính tay độ chệch và phương sai {#bias-and-variance-by-hand}

Giá trị thật tại một đầu vào là $$f(x) = 3$$ và phương sai nhiễu là $$\sigma^2 = 0.25$$. Huấn luyện cùng một mô hình trên bốn tập dữ liệu khác nhau; tại đầu vào đó, nó dự đoán $$2, 4, 3, 5$$.

- Dự đoán trung bình: $$(2 + 4 + 3 + 5)/4 = 3.5$$, nên $$\text{bias}^2 = (3.5 - 3)^2 = 0.25$$.
- Phương sai: các dự đoán lệch khỏi trung bình này $$-1.5, 0.5, -0.5, 1.5$$. Bình phương rồi lấy trung bình: $$\operatorname{Var} = (2.25 + 0.25 + 0.25 + 2.25)/4 = 1.25$$.
- Sai số kiểm tra kỳ vọng: bias² cộng phương sai cộng nhiễu, $$0.25 + 1.25 + 0.25 = 1.75$$.

Ta kiểm tra trực tiếp. Các dự đoán $$2, 4, 3, 5$$ lệch khỏi giá trị thật 3 là $$-1, 1, 0, 2$$. Các bình phương $$1, 1, 0, 4$$ có trung bình $$1.5$$, cộng nhiễu $$0.25$$ lại ra $$1.75$$. Phương sai, 1.25, là phần lớn nhất trong ba phần. Vì vậy lấy trung bình nhiều mô hình như vậy, hoặc kìm mô hình lại bằng [[Regularization|chính quy hóa]], sẽ có ích hơn là dùng mô hình lớn hơn, vốn chủ yếu làm giảm độ chệch.

## Cách chống overfitting {#how-to-fight-overfitting}

Có bốn cách chính:

- **Dùng thêm dữ liệu.** Khi đó nhiễu của từng ví dụ bù trừ cho nhau.
- **Dùng mô hình nhỏ hơn hoặc đơn giản hơn**, vì nó ít chỗ hơn để chạy theo nhiễu.
- **Dùng [[Regularization|chính quy hóa]]**, tức là giữ nguyên mô hình nhưng giới hạn nó. Ví dụ: phạt các trọng số lớn, dropout (tắt ngẫu nhiên một số phần của mạng khi huấn luyện) và early stopping (dừng huấn luyện trước khi mô hình bắt đầu khớp nhiễu).
- **Lấy trung bình nhiều mô hình.** Cách này gọi là ensemble ([[Decision Trees and Ensembles]]) và làm giảm phương sai.

Để chọn giữa các cách này, hãy so sánh kết quả trên một **tập validation**, tức những ví dụ để riêng, không dùng để huấn luyện, dành cho việc này. Giữ thêm một tập thứ hai, **tập test**, không đụng tới cho đến lần đo cuối cùng ([[Train, Validation and Test Sets]]). Trước hết hãy xem mình đang gặp vấn đề nào. Sai số cao trên *cả* dữ liệu huấn luyện lẫn dữ liệu validation nghĩa là underfitting, phía bên trái của chữ U trong Hình 2, và chính quy hóa thêm chỉ làm tình hình tệ hơn.

Nhiều mô hình có một thiết lập điều khiển năng lực của chúng, giống như bậc đối với đa thức:

- [[k-Nearest Neighbors]] dự đoán bằng trung bình của $$k$$ ví dụ huấn luyện giống nhất. Với $$k = 1$$, nó chép lại một ví dụ, kể cả nhiễu, nên phương sai cao. Với $$k$$ rất lớn, nó lấy trung bình cả những ví dụ chẳng giống chút nào, nên độ chệch cao.
- [[Decision Trees and Ensembles]]: cây quyết định hỏi một chuỗi câu hỏi có/không. Cây sâu hỏi nhiều đến mức tách riêng được từng ví dụ huấn luyện, và nó overfit. Random forest lấy trung bình nhiều cây như vậy để giảm phương sai.

## Vượt ra ngoài đường cong chữ U {#beyond-the-u-curve}

Đường cong chữ U hay gặp, nhưng sai số không phải lúc nào cũng đi theo nó. [[Neural Networks|Mạng nơ-ron]], loại mô hình linh hoạt xếp nhiều đơn vị đơn giản thành các tầng, thường có số tham số vượt xa số ví dụ huấn luyện, vậy mà chúng vẫn thường làm tốt trên dữ liệu mới. Đôi khi sai số kiểm tra còn giảm lần thứ hai khi mô hình lớn lên, sau khi mô hình đã đủ lớn để khớp chính xác dữ liệu huấn luyện. Hiện tượng này gọi là **double descent** ("giảm kép").

Linear regression với $$d$$ tham số và $$n$$ ví dụ đã cho thấy cơ chế này:

1. Khi $$d$$ lớn hơn $$n$$, số ẩn nhiều hơn số phương trình. Khi đó có vô số vector tham số khớp chính xác dữ liệu huấn luyện. Chẳng hạn, qua một điểm có vô số đường thẳng.
2. Gradient descent, phương pháp huấn luyện thông dụng, thay đổi các tham số qua từng bước nhỏ. Xuất phát từ 0, nó kết thúc ở nghiệm khớp chính xác có chuẩn nhỏ nhất, tức vector tham số ngắn nhất.
3. Khi $$d$$ tăng tiếp, có thêm nhiều nghiệm khớp chính xác để chọn, nên nghiệm ngắn nhất có thể còn ngắn hơn nữa. Trọng số nhỏ thường ứng với một hàm không dao động quá mạnh giữa các điểm huấn luyện, và sai số kiểm tra có thể giảm trở lại.

Vì vậy, phương pháp huấn luyện kết thúc ở nghiệm nào trong số rất nhiều nghiệm là điều quan trọng. Xu hướng kết thúc ở một kiểu nghiệm nhất định gọi là **thiên lệch ngầm (implicit bias)** của nó, và đây là một lời giải thích được đề xuất cho việc các mạng lớn làm tốt trên dữ liệu mới hơn mức ta chờ đợi nếu chỉ nhìn vào số tham số.

Hình 3 đo ba bức tranh của bài này trên dữ liệu thật: đường cong chữ U, phép phân tách độ chệch – phương sai của nó, và hiện tượng double descent.

<figure class="nb-fig">
<img src="/assets/img/notebook/generalization-real-data.png" alt="Ba hình con. a: sai số bình phương trung bình trên tập huấn luyện và trên dữ liệu giữ lại của các cây hồi quy (regression tree) dự đoán cân nặng chim cánh cụt, theo độ sâu cây từ 1 đến 12; sai số huấn luyện giảm về 0, còn sai số trên dữ liệu giữ lại thấp nhất ở độ sâu 3 rồi tăng lên. b: với cùng bài toán, sai số kiểm tra kỳ vọng của một cây, sai số của trung bình 200 cây, và phương sai giữa các tập huấn luyện, theo độ sâu; phương sai tăng từ 0.04 lên 0.12, còn sai số của mô hình trung bình giảm rồi đi ngang quanh 0.11. c: sai số phân loại trên tập test của minimum-norm least squares (bình phương tối thiểu chuẩn nhỏ nhất) trên đặc trưng ngẫu nhiên của 150 ảnh chữ số, theo số đặc trưng trên trục log; sai số giảm xuống 0.16, tăng lên một đỉnh nhọn 0.82 tại 150 đặc trưng, rồi giảm lại còn 0.066 tại 4,000 đặc trưng." loading="lazy">
<figcaption>Hình 3. Đo khả năng tổng quát hóa trên dữ liệu thật. (a) Cây hồi quy, tức cây quyết định dự đoán một con số, đoán cân nặng của chim cánh cụt. Độ sâu là số câu hỏi liên tiếp mà cây được hỏi. Sai số huấn luyện giảm theo từng tầng, còn sai số trên dữ liệu giữ lại thấp nhất ở độ sâu 3 rồi tăng lên. (b) Hai phần của đường cong đó: độ chệch giảm trước, phương sai tăng sau, và tổng của chúng (đen) là hình chữ U. (c) Double descent của một mô hình tuyến tính có p tham số nhận diện chữ số, huấn luyện trên n = 150 ảnh: sai số lên đỉnh ở nơi mô hình lần đầu khớp chính xác dữ liệu huấn luyện (p = 150), rồi giảm xuống thấp hơn nhiều so với đáy chữ U. <a href="#figure-3-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0; Optical Recognition of Handwritten Digits, Alpaydin and Kaynak (1998), UCI, CC BY 4.0, đi kèm scikit-learn. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Vì sao mạng học thuộc được cả nhiễu mà vẫn tổng quát hóa {#why-networks-that-can-memorize-noise-still-generalize}

**Thí nghiệm.** CIFAR-10 là một tập ảnh màu nhỏ thuộc 10 lớp như mèo, xe tải, tàu thủy, với 50,000 ảnh huấn luyện. Zhang et al. (2017) thay mọi nhãn huấn luyện bằng một lớp ngẫu nhiên, để không còn gì để học, rồi huấn luyện đúng các mạng cũ với đúng các thiết lập cũ. Trong bảng, Inception là một mạng làm riêng cho ảnh, còn MLP (multilayer perceptron) là mạng đơn giản có một tầng 512 đơn vị. "Không tăng cường dữ liệu, không weight decay" nghĩa là họ không thêm các bản sao đã biến đổi của ảnh và không phạt trọng số lớn.

| Mạng (CIFAR-10, không tăng cường dữ liệu, không weight decay) | Số tham số | Accuracy huấn luyện | Accuracy kiểm tra |
|---|---|---|---|
| Inception nhỏ, nhãn thật | 1,649,402 | 100% | 85.75% |
| Inception nhỏ, nhãn ngẫu nhiên | 1,649,402 | 100% | 9.78% |
| MLP, một lớp 512, nhãn thật | 1,209,866 | 100% | 50.51% |
| MLP, một lớp 512, nhãn ngẫu nhiên | 1,209,866 | 99.34% | 10.61% |

Với nhãn ngẫu nhiên, các mạng vẫn "đúng" từ 99% đến 100% ảnh huấn luyện, nghĩa là chúng đã học thuộc nhiễu thuần túy. Trên ảnh kiểm tra, chúng đúng khoảng 10%, bằng với đoán bừa giữa 10 lớp. Hãy so hai hàng Inception: cùng một mạng, cùng một cách huấn luyện, nhưng khoảng cách là 14 điểm phần trăm ở trường hợp này và 90 ở trường hợp kia. Năng lực của mạng như nhau trong cả hai trường hợp, nên chỉ riêng năng lực không giải thích được sự khác biệt.

**Vì sao các chặn cổ điển không nói được gì ở đây.** Lý thuyết cổ điển giới hạn sai số thật có thể cao hơn sai số huấn luyện bao nhiêu. Nó làm vậy bằng cách đếm xem quá trình huấn luyện có thể chọn trong bao nhiêu hàm. Giả sử mô hình phải là một trong $$M$$ hàm đã liệt kê trước khi nhìn dữ liệu, và loss nằm giữa 0 và 1. Với xác suất ít nhất $$1 - \delta$$, dù quá trình huấn luyện chọn hàm nào, ta có

$$
R(\hat\theta) \le \hat{R}(\hat\theta) + \sqrt{\frac{\ln M + \ln(1/\delta)}{2n}} .
$$

Càng nhiều ứng viên thì càng dễ có một ứng viên trông tốt nhờ may mắn, nên căn bậc hai tăng theo $$M$$. Càng nhiều dữ liệu thì may mắn càng khó xảy ra, nên nó giảm theo $$n$$. Ở đây $$\delta$$ là khả năng sai mà ta chấp nhận. Với $$M = 1{,}000$$ hàm, $$n = 10{,}000$$ ví dụ và $$\delta = 0.05$$, nó bằng $$\sqrt{(6.91 + 3.00)/20{,}000} \approx 0.022$$: với xác suất 95%, sai số thật cao hơn sai số huấn luyện nhiều nhất khoảng 2 điểm phần trăm.

Giờ hãy thay số của mạng Inception ở trên: mỗi tham số trong 1,649,402 tham số của nó được lưu bằng 32 bit, nên cả mạng là $$1{,}649{,}402 \cdot 32 = 52{,}780{,}864$$ bit. Mỗi bit là 0 hoặc 1, nên có $$M = 2^{52{,}780{,}864}$$ mạng khả dĩ. Với $$n = 50{,}000$$ ảnh huấn luyện, căn bậc hai vào khoảng 19. Chặn trên bằng 19 cho một tỉ lệ lỗi không thể vượt quá 1 là chặn **rỗng (vacuous)**: đúng nhưng vô dụng.

Hai thước đo năng lực nổi tiếng hơn cũng không giúp được ở đây. **VC dimension** là số điểm lớn nhất mà một họ mô hình có thể gán nhãn theo mọi cách. **Rademacher complexity** đo họ mô hình đó khớp nhãn ngẫu nhiên tốt đến đâu. Thí nghiệm đã cho thấy các mạng này khớp nhãn ngẫu nhiên gần như hoàn hảo, nên thước đo này gần chạm mức tối đa, và chặn mà nó cho lại vô dụng.

**Điều còn thiếu: sự ưu tiên.** Các thước đo này hỏi mô hình *có thể* biểu diễn gì, chứ không hỏi quá trình huấn luyện *thường* trả về gì. Mạng biểu diễn được cả những hàm rất kỳ quặc, nhưng trong vô số hàm khớp dữ liệu, huấn luyện thường tìm ra một hàm khá đơn giản. Wilson (2025) gọi đây là **soft inductive bias** (thiên kiến quy nạp mềm): giữ lại mọi hàm, nhưng ưu tiên những hàm đơn giản.

Cách nhìn này cũng cho những chặn thật sự có ý nghĩa. Ở trên, $$\ln M$$ tăng theo số bit cần để viết ra một mạng bất kỳ. Hãy thay nó bằng số bit cần để viết ra đúng mạng mà huấn luyện đã tìm được, sau khi nén lại như một tệp zip. Mạng học được một quy luật đơn giản thì nén lại được còn ít bit; mạng học thuộc nhãn ngẫu nhiên thì không, vì nhãn ngẫu nhiên không có cách mô tả nào ngắn hơn. Bằng cách đó, Lotfi et al. (2022) đảm bảo được, với độ tin cậy 95%, sai số không quá 58.2% trên CIFAR-10, trong khi đoán bừa sai 90%. Mạng của họ là một mạng tích chập nhỏ, loại thường dùng cho ảnh ([[CNN]]), có khoảng 64,000 tham số, vẫn nhiều hơn 50,000 ảnh huấn luyện của nó. Họ cũng thử huấn luyện trước trên 80% số ảnh, rồi chỉ đếm số bit cần để mô tả phần thay đổi so với điểm xuất phát đó. Cách này hạ sai số được đảm bảo xuống 16.6%, nhưng chính các tác giả lưu ý rằng chặn như vậy chủ yếu cho thấy điểm xuất phát đã tốt đến đâu.

Ý tưởng này cũng giải thích **benign overfitting** (overfitting lành tính): mô hình có thể khớp chính xác cả những điểm nhiễu mà vẫn dự đoán tốt, nếu nó hấp thụ nhiễu theo cách hầu như không ảnh hưởng tới các đầu vào khác. Điều này không phải lúc nào cũng xảy ra: ở đỉnh trong Hình 3c, mô hình cũng khớp chính xác dữ liệu huấn luyện, nhưng nó sai tới 82% ảnh kiểm tra.

Sự ưu tiên ấy đến từ đâu thì vẫn còn tranh cãi. Optimizer là một ứng viên, như ví dụ chuẩn nhỏ nhất ở trên. Một ứng viên khác là **cực tiểu phẳng (flat minima)**, tức những nghiệm mà loss hầu như không đổi khi ta xê dịch nhẹ trọng số. Bằng chứng chưa thống nhất: Dinh et al. (2017) chỉ ra rằng trong một kiểu mạng thông dụng (dùng hàm ReLU, xem [[Activation Functions]]), bạn có thể nhân đôi trọng số của một tầng và chia đôi trọng số của tầng kế tiếp mà không dự đoán nào thay đổi, nhưng khi đó loss lại phản ứng mạnh hơn với những thay đổi nhỏ của trọng số. Vậy cùng một hàm có thể nằm ở một cực tiểu phẳng hoặc nhọn. Andriushchenko et al. (2023) đo độ nhọn, tức điều ngược lại với độ phẳng, trên các mạng lớn hiện đại và thấy nó không cho biết một cách đáng tin cậy mạng nào làm tốt hơn trên dữ liệu mới.

**Thời gian huấn luyện cũng quan trọng.** Nakkiran et al. (2020) quan sát được double descent theo *epoch*, tức theo số lượt đi qua dữ liệu huấn luyện: khi có một số nhãn sai, sai số kiểm tra của một mạng lớn có thể giảm, tăng lên lúc mạng bắt đầu khớp nhiễu, rồi lại giảm. **Grokking** là sự chậm trễ ở mức cực đoan hơn. Trong Power et al. (2022), một mạng nhỏ học phép chia theo modulo 97 (phép tính trong đó ta đếm đến 96 rồi quay lại 0). Nó được thấy một nửa số câu hỏi khả dĩ khi huấn luyện và được kiểm tra trên nửa còn lại, tức tập validation. Nó khớp xong nửa dữ liệu huấn luyện trong khoảng 1,000 bước, nhưng phải gần một triệu bước thì accuracy validation mới gần như hoàn hảo. Nanda et al. (2023) nhìn vào bên trong những mạng nhỏ tương tự được huấn luyện với weight decay, tức một lực kéo đều mọi trọng số về phía 0. Các trọng số tính ra quy tắc tổng quát hình thành dần dần, rồi weight decay xóa đi những trọng số đã ghi nhớ từng đáp án riêng lẻ. Tuy vậy, weight decay không phải điều kiện bắt buộc: lần chạy ở trên của Power et al. không dùng nó. Grokking thể hiện rõ nhất trên các bài toán nhân tạo nhỏ, nên đây không phải lý do để huấn luyện mọi mô hình lâu gấp nghìn lần. Trong thực tế, cả kích thước của mạng lẫn sai số huấn luyện của nó đều không cho biết nó có làm tốt trên dữ liệu mới hay không. Muốn biết, hãy kiểm tra nó trên dữ liệu không dùng để huấn luyện.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tại một đầu vào, giá trị thật là $$f(x) = 3$$ và phương sai nhiễu là $$\sigma^2 = 0.5$$. Bốn tập huấn luyện cho các dự đoán $$4, 4, 5, 3$$ tại đó. Hãy tính bias², phương sai và sai số kiểm tra kỳ vọng.</summary>

Dự đoán trung bình là $$(4 + 4 + 5 + 3)/4 = 4$$, nên $$\text{bias}^2 = (4 - 3)^2 = 1$$. Các dự đoán lệch khỏi 4 là $$0, 0, 1, -1$$, nên phương sai bằng $$(0 + 0 + 1 + 1)/4 = 0.5$$. Sai số kiểm tra kỳ vọng là bias² + phương sai + nhiễu $$= 1 + 0.5 + 0.5 = 2$$. Kiểm tra lại: bình phương khoảng cách tới giá trị thật 3 là $$1, 1, 4, 0$$, trung bình của chúng là $$1.5$$, và nhiễu cộng thêm $$0.5$$. Ở đây độ chệch là phần lớn nhất, nên dùng mô hình linh hoạt hơn sẽ có ích hơn là lấy trung bình.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao sai số huấn luyện của một mô hình đã khớp lại là ước lượng quá lạc quan cho sai số trên dữ liệu mới?</summary>

Tham số $$\hat\theta$$ được chọn chính vì nó cho điểm tốt trên đúng những điểm dữ liệu này, kể cả phần nhiễu của chúng. Với một tham số cố định từ trước thì sai số huấn luyện là ước lượng không chệch, nhưng $$\hat\theta$$ lại được chọn sau. Gọi $$\theta^\ast$$ là tham số có rủi ro thật thấp nhất. Khi đó $$\hat R(\hat\theta) \le \hat R(\theta^\ast)$$, vì huấn luyện đã chọn sai số huấn luyện thấp nhất, và tính trung bình thì $$\hat R(\theta^\ast)$$ bằng $$R(\theta^\ast)$$, không vượt quá $$R(\hat\theta)$$ (xem [Khoảng cách tổng quát hóa](#the-generalization-gap)). Chỉ dữ liệu mà mô hình chưa từng thấy mới cho ước lượng trung thực.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình có sai số cao trên cả tập huấn luyện lẫn tập validation. Đồng nghiệp đề nghị tăng weight decay, tức khoản phạt giữ cho trọng số nhỏ. Có nên làm vậy không?</summary>

Không. Sai số cao trên cả hai tập nghĩa là underfitting (độ chệch cao), còn chính quy hóa lại giới hạn năng lực mô hình thêm nữa, nên chỉ làm tình hình tệ hơn. Hãy dùng mô hình linh hoạt hơn hoặc đặc trưng tốt hơn; chính quy hóa là cách dành cho lúc sai số huấn luyện thấp mà sai số validation cao.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bagging lấy trung bình nhiều cây sâu, mỗi cây huấn luyện trên một mẫu ngẫu nhiên khác nhau rút từ cùng một dữ liệu huấn luyện. Nó làm giảm thành phần nào trong phép phân tách độ chệch – phương sai, và vì sao nó hầu như không giúp gì cho stump, tức những cây chỉ hỏi một câu?</summary>

Nó làm giảm phương sai: trung bình của nhiều mô hình giữ nguyên độ chệch chung của chúng và triệt tiêu một phần độ phân tán. Cây sâu có độ chệch thấp, phương sai cao, nên được lợi nhiều: trong Hình 3b, lấy trung bình 200 cây sâu làm sai số giảm từ 0.228 xuống 0.110. Stump có độ chệch cao, phương sai thấp, và lấy trung bình không chạm được tới độ chệch.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn khớp một mô hình tuyến tính đúng dạng với $$d = 10$$ tham số bằng bình phương tối thiểu. Cần khoảng bao nhiêu điểm huấn luyện để MSE kiểm tra kỳ vọng không vượt quá mức nhiễu $$\sigma^2$$ quá 10%?</summary>

MSE kiểm tra bằng $$\sigma^2(1 + d/n)$$, nên cần $$d/n \le 0.1$$, tức $$n \ge 100$$. Khi đó MSE huấn luyện là $$0.9\,\sigma^2$$ và khoảng cách $$2\sigma^2 d/n = 0.2\,\sigma^2$$.

</details>

## Tìm hiểu thêm {#learn-more}

- [An Introduction to Statistical Learning](https://www.statlearning.com/), chương 2, mục 2.2 "Assessing Model Accuracy" (bao gồm cả đánh đổi độ chệch – phương sai).
- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): chương về tổng quát hóa (đánh đổi độ chệch – phương sai, double descent và các chặn về số mẫu cần thiết).
- [Deep Learning book](https://www.deeplearningbook.org/), chương 5, mục 5.2 "Capacity, Overfitting and Underfitting" và mục 5.4 về độ chệch và phương sai.
- [CS229 machine learning tips and tricks cheatsheet](https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-machine-learning-tips-and-tricks): so sánh nhanh underfitting và overfitting.
- [Zhang et al., Understanding deep learning requires rethinking generalization](https://arxiv.org/abs/1611.03530): thí nghiệm nhãn ngẫu nhiên.
- [Wilson, Deep Learning is Not So Mysterious or Different](https://arxiv.org/abs/2503.02113): bài viết dễ đọc năm 2025, lập luận rằng soft inductive bias giải thích được benign overfitting và double descent, với các ví dụ tuyến tính đơn giản.
- [Nakkiran et al., Deep Double Descent](https://arxiv.org/abs/1912.02292): double descent theo kích thước mô hình, thời gian huấn luyện và lượng dữ liệu.
- [Power et al., Grokking](https://arxiv.org/abs/2201.02177) và [Nanda et al., Progress measures for grokking](https://arxiv.org/abs/2301.05217): sự chậm trễ này, và những gì diễn ra bên trong mạng trong lúc đó.

<div class="nb-fignote" id="figure-3-numbers" markdown="1">

**Hình 3: toàn bộ số đo.** Đo khả năng tổng quát hóa trên dữ liệu thật.

(a) Cây hồi quy dự đoán cân nặng của chim cánh cụt từ chiều dài mỏ, độ dày mỏ và chiều dài vây, lấy trung bình qua 50 lần chia ngẫu nhiên 333 con thành hai nửa. MSE huấn luyện giảm mỗi khi cây sâu thêm một tầng và đạt 0.001 kg² ở độ sâu 12; MSE trên dữ liệu giữ lại thấp nhất ở độ sâu 3 (0.161) rồi tăng trở lại 0.232.

(b) Đo phép phân tách. Một tập test cố định gồm 111 con; 200 tập huấn luyện, mỗi tập 111 con rút từ 222 con còn lại. Phương sai của dự đoán giữa các tập huấn luyện tăng từ 0.041 ở độ sâu 1 lên 0.118 ở độ sâu 12. Trung bình của 200 cây gần như không còn phương sai, nên sai số của nó ước lượng bias² + nhiễu: giảm từ 0.193 xuống khoảng 0.11 rồi giữ nguyên. Đường màu đen, MSE kiểm tra của một cây, là tổng của hai phần, và hình chữ U của nó đến từ việc độ chệch giảm trước, phương sai tăng sau. Lấy trung bình các cây sâu làm sai số giảm một nửa (0.228 xuống 0.110), đó là ý tưởng đằng sau bagging và random forest.

(c) Double descent. Mỗi ảnh trong 150 ảnh chữ số được biến thành p con số mới bằng những công thức ngẫu nhiên, không qua huấn luyện (đặc trưng ReLU ngẫu nhiên). Một mô hình tuyến tính trên các con số này được khớp bằng bình phương tối thiểu, và khi có nhiều nghiệm khớp chính xác thì lấy nghiệm có chuẩn nhỏ nhất. Mô hình được kiểm tra trên 1,647 ảnh còn lại (trung bình qua 10 bộ đặc trưng ngẫu nhiên). Chữ U cổ điển chạm đáy ở 0.16 gần p = 80 và lên đỉnh 0.82 tại p = n = 150, nơi dữ liệu huấn luyện lần đầu được khớp chính xác. Qua điểm đó, sai số lại giảm, xuống 0.066 tại p = 4,000, thấp hơn nhiều so với đáy chữ U.

</div>
