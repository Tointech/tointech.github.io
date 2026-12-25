---
title: Overfitting and Generalization
subtitle: "Quá khớp và khả năng tổng quát hóa"
status: leaf
updated: 2026-12-06
order: 3
tags: [foundations]
aliases: [Overfitting, Bias-Variance Tradeoff]
---
> **Vì sao quan trọng?** Đưa sai số huấn luyện về 0 thì dễ; điều ta quan tâm là sai số trên dữ liệu mới, và hai đại lượng này có thể đi theo hai hướng ngược nhau. Hiểu vì sao (độ chệch, phương sai, năng lực của mô hình) sẽ cho bạn biết khi nào nên làm mô hình lớn hơn, khi nào nên chính quy hóa, và vì sao luôn phải giữ riêng một tập validation.

**Cần biết trước:** [[What Is Machine Learning]] · [[Loss Functions]] · [[Expectation and Variance]]<br>**Đọc tiếp:** [[Regularization]] · [[Train, Validation and Test Sets]] · [[Decision Trees and Ensembles]] · [[Neural Networks]]
{: .nb-path}

## Học thuộc lòng và học thật {#memorising-versus-learning}

Một sinh viên học thuộc từng chữ đáp án của các đề cũ sẽ được 100% trên chính các đề đó nhưng trượt khi gặp đề mới: đó là **overfitting** (quá khớp). Một sinh viên chỉ học được mẹo "đáp án thường là C" thì làm kém ở cả hai loại đề: đó là **underfitting** (chưa khớp). Tổng quát hóa là con đường ở giữa: học được quy luật, chứ không học thuộc nhiễu.

Có hai lực quyết định mô hình rơi vào đâu:

- **Độ chệch (bias)**: sai số do mô hình quá đơn giản, không biểu diễn được sự thật (một đường thẳng không thể vẽ ra một làn sóng).
- **Phương sai (variance)**: sai số do mô hình linh hoạt đến mức thay đổi rất nhiều khi tập huấn luyện thay đổi (nó khớp luôn cả nhiễu của từng tập dữ liệu).

<figure class="nb-fig">
<div class="nb-widget" data-widget="regression" data-config='{"degree":3,"test":true}'></div>
<figcaption>Hình 1. Mười mẫu có nhiễu của sin(2πx) (màu cam) được khớp bằng một đa thức bình phương tối thiểu (màu xanh dương); các vòng tròn rỗng màu xanh lá là 30 điểm mới lấy từ cùng nguồn. Thử xem: ở bậc 1, đường thẳng không thể đi theo làn sóng (độ chệch cao); bậc 3 khớp tốt; bậc 9 đi qua mọi điểm huấn luyện và uốn lượn giữa chúng, nên sai số trên dữ liệu giữ lại tăng vọt. Panel bên phải theo dõi cả hai sai số theo bậc: sai số huấn luyện chỉ có giảm. Ở bậc 9, hãy kéo nhẹ một điểm và xem cả đường cong thay đổi nhiều thế nào: độ nhạy đó chính là phương sai.</figcaption>
</figure>

Tính bằng số: khi bậc tăng $$1 \to 3 \to 9$$, MSE huấn luyện đi từ $$0.250 \to 0.059 \to 0.000$$, trong khi MSE trên dữ liệu giữ lại đi từ $$0.27 \to 0.07 \to 0.51$$.

## Khoảng cách tổng quát hóa {#the-generalization-gap}

Ký hiệu $$R(\theta)$$ là rủi ro thật (loss kỳ vọng trên dữ liệu mới) và $$\hat{R}(\theta)$$ là sai số huấn luyện, tức loss trung bình trên $$n$$ ví dụ huấn luyện ([[What Is Machine Learning]]). Huấn luyện trả về $$\hat\theta$$, và đại lượng ta lo ngại là

$$
\text{gap} = R(\hat\theta) - \hat{R}(\hat\theta).
$$

**Vì sao sai số huấn luyện lạc quan quá mức.** Với một $$\theta$$ *cố định*, được chọn trước khi nhìn vào dữ liệu, $$\hat{R}(\theta)$$ là trung bình của $$n$$ giá trị loss độc lập, nên kỳ vọng của nó đúng bằng $$R(\theta)$$: một ước lượng trung thực. Vấn đề là $$\hat\theta$$ không cố định. Nó được chọn ra *chính vì* nó cho điểm tốt trên đúng những điểm dữ liệu này, kể cả phần nhiễu của chúng. Gọi $$\theta^\ast$$ là tham số tốt nhất theo rủi ro thật. Khi đó, từng bước một:

$$
\hat{R}(\hat\theta) \le \hat{R}(\theta^\ast) \qquad (\hat\theta \text{ minimizes } \hat{R}),
$$

$$
\mathbb{E}\big[\hat{R}(\hat\theta)\big] \le \mathbb{E}\big[\hat{R}(\theta^\ast)\big] = R(\theta^\ast) \le \mathbb{E}\big[R(\hat\theta)\big] \qquad (\theta^\ast \text{ is fixed and minimizes } R).
$$

Vậy tính trung bình thì sai số huấn luyện ≤ rủi ro tốt nhất có thể đạt ≤ sai số kiểm tra. Sai số huấn luyện bị chệch về phía thấp, và ước lượng trung thực duy nhất cho $$R(\hat\theta)$$ phải đến từ dữ liệu mà mô hình chưa từng thấy ([[Train, Validation and Test Sets]]).

**Khoảng cách lớn đến đâu?** Bình phương tối thiểu cho ta một câu trả lời chính xác. Khớp một mô hình tuyến tính có $$d$$ tham số với $$n$$ điểm mà hàm thật là tuyến tính, nhiễu có phương sai $$\sigma^2$$, rồi đo sai số với nhiễu mới tại cùng các đầu vào đó. Khi đó, tính trung bình,

$$
\text{train MSE} = \sigma^2\Big(1 - \frac{d}{n}\Big), \qquad \text{test MSE} = \sigma^2\Big(1 + \frac{d}{n}\Big), \qquad \text{gap} = \frac{2\sigma^2 d}{n}.
$$

Khoảng cách tăng theo số tham số (năng lực của mô hình, capacity) và giảm theo lượng dữ liệu, đúng là hai cần gạt trong trực giác ở trên. Với $$n = 20$$, $$d = 5$$ và $$\sigma^2 = 1$$: huấn luyện 0.75, kiểm tra 1.25. Khi $$d = n$$, mô hình nội suy (đi qua mọi điểm): sai số huấn luyện bằng 0, sai số kiểm tra bằng $$2\sigma^2$$.

## Phân tách độ chệch – phương sai {#the-bias-variance-decomposition}

Khoảng cách cho biết *rằng* sai số kiểm tra lớn hơn sai số huấn luyện. Phép phân tách cho biết sai số kiểm tra *đến từ đâu*. Dùng loss bình phương và đặt $$y = f(x) + \varepsilon$$, trong đó $$f$$ là hàm thật và nhiễu $$\varepsilon$$ có trung bình 0, phương sai $$\sigma^2$$. Gọi $$\hat f_{\mathcal{D}}$$ là mô hình huấn luyện trên một tập dữ liệu ngẫu nhiên $$\mathcal{D}$$. Khẳng định sau đây đúng tại một đầu vào cố định $$x$$, khi lấy trung bình theo các tập dữ liệu và theo nhiễu kiểm tra:

$$
\mathbb{E}\big[(y - \hat f_{\mathcal{D}}(x))^2\big] = \underbrace{\big(\mathbb{E}[\hat f_{\mathcal{D}}(x)] - f(x)\big)^2}_{\text{bias}^2} + \underbrace{\operatorname{Var}\big[\hat f_{\mathcal{D}}(x)\big]}_{\text{variance}} + \underbrace{\sigma^2}_{\text{noise}}.
$$

**Chứng minh.** Viết gọn $$f = f(x)$$, $$\hat f = \hat f_{\mathcal{D}}(x)$$ và $$\bar f = \mathbb{E}_{\mathcal{D}}[\hat f]$$, tức dự đoán trung bình qua các tập huấn luyện. Nhiễu kiểm tra $$\varepsilon$$ độc lập với tập huấn luyện.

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

**Ý nghĩa của các số hạng.** Độ chệch là sai số của mô hình *trung bình*, tức mô hình bạn sẽ có nếu lấy trung bình các lần khớp trên vô số tập huấn luyện. Phương sai đo mức mô hình sẽ thay đổi nếu bạn lấy một tập huấn luyện khác; với chỉ một tập dữ liệu, bạn không bao giờ nhìn thấy nó, nên rất dễ đánh giá thấp nó. Đây cũng là lý do lấy trung bình lại có ích: trung bình của $$M$$ mô hình huấn luyện độc lập giữ nguyên độ chệch nhưng chia phương sai cho tối đa $$M$$ (ít hơn nếu các mô hình tương quan với nhau). Mô hình lớn hơn làm giảm độ chệch và tăng phương sai; số hạng nhiễu là mức sàn mà không mô hình nào vượt qua được.

Hình 1 khớp đa thức trên một tập dữ liệu. Hình 2 lặp lại thí nghiệm trên nhiều tập dữ liệu và đo trực tiếp các số hạng của phép phân tách: bias² giảm theo bậc, phương sai tăng, và sai số kiểm tra kỳ vọng, tức tổng của chúng cộng với mức sàn nhiễu, vẽ thành hình chữ **U**.

<figure class="nb-fig">
<div class="nb-widget" data-widget="bias-variance" data-config='{"degree":3,"n":10,"noise":0.25}'></div>
<figcaption>Hình 2. Ba mươi tập dữ liệu, mỗi tập mười điểm với cùng các đầu vào và nhiễu mới, mỗi tập được khớp bằng bậc đã chọn (nét mảnh màu xanh dương), cùng với đường khớp trung bình (màu cam) và hàm thật (màu xanh lá, nét đứt). Thử xem: ở bậc 1, các đường khớp giống nhau nhưng đều trượt khỏi làn sóng (độ chệch); ở bậc 9, tính trung bình thì chúng đúng nhưng từng đường tản mát rất mạnh (phương sai). Panel bên phải đo bias², phương sai và tổng của chúng cộng σ², tức sai số kiểm tra kỳ vọng, theo bậc: chữ U có điểm thấp nhất quanh bậc 3. Cho mỗi tập dữ liệu thêm điểm thì đường phương sai hạ xuống, nên có thể dùng bậc cao hơn.</figcaption>
</figure>

## Tính tay độ chệch và phương sai {#bias-and-variance-by-hand}

Giá trị thật tại một đầu vào là $$f(x) = 3$$ và phương sai nhiễu là $$\sigma^2 = 0.25$$. Huấn luyện cùng một mô hình trên bốn tập dữ liệu khác nhau; tại đầu vào đó, nó dự đoán $$2, 4, 3, 5$$.

- Dự đoán trung bình: $$(2 + 4 + 3 + 5)/4 = 3.5$$, nên $$\text{bias}^2 = (3.5 - 3)^2 = 0.25$$.
- Phương sai: các độ lệch là $$-1.5, 0.5, -0.5, 1.5$$, nên $$\operatorname{Var} = (2.25 + 0.25 + 0.25 + 2.25)/4 = 1.25$$.
- Sai số kiểm tra kỳ vọng: $$0.25 + 1.25 + 0.25 = 1.75$$.

Kiểm tra trực tiếp: bình phương khoảng cách tới giá trị thật là $$1, 1, 0, 4$$, trung bình $$1.5$$, cộng nhiễu $$0.25$$ ra $$1.75$$. Ở đây phương sai chiếm phần lớn, nên lấy trung bình nhiều mô hình như vậy (bagging) hoặc chính quy hóa sẽ có ích hơn là dùng mô hình lớn hơn.

## Cách chống overfitting {#how-to-fight-overfitting}

Thêm dữ liệu; dùng mô hình nhỏ hơn hoặc đơn giản hơn; [[Regularization|chính quy hóa]] (phạt trọng số, dropout, early stopping); lấy trung bình nhiều mô hình ([[Decision Trees and Ensembles|ensemble]] làm giảm phương sai). Luôn chọn giữa các cách này bằng một tập validation ([[Train, Validation and Test Sets]]), không bao giờ dùng tập test. Và hãy xem mình đang ở phía nào của chữ U: sai số cao trên *cả* dữ liệu huấn luyện lẫn dữ liệu validation là underfitting, và chính quy hóa thêm chỉ làm tình hình tệ hơn.

Các cần gạt này còn xuất hiện dưới những tên khác:

- [[k-Nearest Neighbors]]: số láng giềng là một cần gạt năng lực; $$k$$ nhỏ cho phương sai cao, $$k$$ lớn cho độ chệch cao.
- [[Decision Trees and Ensembles]]: cây sâu dễ overfit; random forest lấy trung bình nhiều cây như vậy để giảm phương sai.

## Vượt ra ngoài đường cong chữ U {#beyond-the-u-curve}

[[Neural Networks|Mạng nơ-ron]] có số tham số vượt xa số dữ liệu nhưng vẫn thường tổng quát hóa tốt, đôi khi còn có hiện tượng double descent ("giảm kép"): sai số kiểm tra giảm lần thứ hai sau khi đã qua điểm mà mô hình có thể nội suy dữ liệu huấn luyện. Đường cong chữ U là bức tranh cổ điển, không phải một định luật.

Linear regression đã cho thấy cơ chế này. Khi vượt quá $$d = n$$, có vô số vector tham số khớp chính xác dữ liệu huấn luyện, và gradient descent xuất phát từ 0 sẽ hội tụ về vector có chuẩn nhỏ nhất. Khi $$d$$ tăng tiếp, nghiệm nội suy có chuẩn nhỏ nhất đó có thể trở nên trơn hơn và sai số kiểm tra có thể giảm trở lại. Việc optimizer chọn nghiệm nào, tức thiên lệch ngầm (implicit bias) của nó, là một phần lý do khiến các mạng lớn huấn luyện bằng SGD tổng quát hóa tốt hơn những gì số tham số gợi ý.

Hình 3 đo ba bức tranh của bài này trên dữ liệu thật: đường cong chữ U, phép phân tách độ chệch – phương sai của nó, và hiện tượng double descent.

<figure class="nb-fig">
<img src="/assets/img/notebook/generalization-real-data.png" alt="Ba hình con. a: sai số bình phương trung bình trên tập huấn luyện và trên dữ liệu giữ lại của các cây hồi quy (regression tree) dự đoán cân nặng chim cánh cụt, theo độ sâu cây từ 1 đến 12; sai số huấn luyện giảm về 0, còn sai số trên dữ liệu giữ lại thấp nhất ở độ sâu 3 rồi tăng lên. b: với cùng bài toán, sai số kiểm tra kỳ vọng của một cây, sai số của trung bình 200 cây, và phương sai giữa các tập huấn luyện, theo độ sâu; phương sai tăng từ 0.04 lên 0.12, còn sai số của mô hình trung bình giảm rồi đi ngang quanh 0.11. c: sai số phân loại trên tập test của minimum-norm least squares (bình phương tối thiểu chuẩn nhỏ nhất) trên đặc trưng ngẫu nhiên của 150 ảnh chữ số, theo số đặc trưng trên trục log; sai số giảm xuống 0.16, tăng lên một đỉnh nhọn 0.82 tại 150 đặc trưng, rồi giảm lại còn 0.066 tại 4,000 đặc trưng." loading="lazy">
<figcaption>Hình 3. Đo khả năng tổng quát hóa trên dữ liệu thật. (a) Cây hồi quy dự đoán cân nặng của chim cánh cụt từ chiều dài mỏ, độ dày mỏ và chiều dài vây, lấy trung bình qua 50 lần chia ngẫu nhiên 333 con thành hai nửa. MSE huấn luyện giảm mỗi khi cây sâu thêm một tầng và đạt 0.001 kg² ở độ sâu 12; MSE trên dữ liệu giữ lại thấp nhất ở độ sâu 3 (0.161) rồi tăng trở lại 0.232. (b) Đo phép phân tách. Một tập test cố định gồm 111 con; 200 tập huấn luyện, mỗi tập 111 con rút từ 222 con còn lại. Phương sai của dự đoán giữa các tập huấn luyện tăng từ 0.041 ở độ sâu 1 lên 0.118 ở độ sâu 12. Trung bình của 200 cây gần như không còn phương sai, nên sai số của nó ước lượng bias² + nhiễu: giảm từ 0.193 xuống khoảng 0.11 rồi giữ nguyên. Đường màu đen, MSE kiểm tra của một cây, là tổng của hai phần, và hình chữ U của nó đến từ việc độ chệch giảm trước, phương sai tăng sau. Lấy trung bình các cây sâu làm sai số giảm một nửa (0.228 xuống 0.110), đó là ý tưởng đằng sau bagging và random forest. (c) Double descent. Minimum-norm least squares trên p đặc trưng ReLU ngẫu nhiên của 150 ảnh chữ số, kiểm tra trên 1,647 ảnh còn lại (trung bình qua 10 bộ đặc trưng ngẫu nhiên). Chữ U cổ điển chạm đáy ở 0.16 gần p = 80 và lên đỉnh 0.82 tại p = n = 150, nơi dữ liệu huấn luyện lần đầu được khớp chính xác. Qua điểm đó, sai số lại giảm, xuống 0.066 tại p = 4,000, thấp hơn nhiều so với đáy chữ U.
<span class="nb-credit">Dữ liệu: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0; Optical Recognition of Handwritten Digits, Alpaydin and Kaynak (1998), UCI, CC BY 4.0, đi kèm scikit-learn. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tại một đầu vào, giá trị thật là $$f(x) = 3$$ và phương sai nhiễu là $$\sigma^2 = 0.5$$. Bốn tập huấn luyện cho các dự đoán $$4, 4, 5, 3$$ tại đó. Hãy tính bias², phương sai và sai số kiểm tra kỳ vọng.</summary>

Dự đoán trung bình là $$4$$, nên $$\text{bias}^2 = (4 - 3)^2 = 1$$. Các độ lệch là $$0, 0, 1, -1$$, nên phương sai bằng $$2/4 = 0.5$$. Sai số kiểm tra kỳ vọng $$= 1 + 0.5 + 0.5 = 2$$; tính trực tiếp, các bình phương sai số $$1, 1, 4, 0$$ có trung bình $$1.5$$, cộng thêm nhiễu $$0.5$$. Ở đây độ chệch chiếm phần lớn, nên dùng mô hình linh hoạt hơn sẽ có ích hơn là lấy trung bình.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao sai số huấn luyện của một mô hình đã khớp lại là ước lượng quá lạc quan cho sai số trên dữ liệu mới?</summary>

Tham số $$\hat\theta$$ được chọn chính vì nó cho điểm tốt trên đúng những điểm dữ liệu này, kể cả phần nhiễu của chúng. Với một tham số cố định từ trước thì sai số huấn luyện là ước lượng không chệch, nhưng $$\hat R(\hat\theta) \le \hat R(\theta^\ast)$$, và tính trung bình thì giá trị này không vượt quá $$R(\theta^\ast) \le R(\hat\theta)$$ (xem [Khoảng cách tổng quát hóa](#the-generalization-gap)). Chỉ dữ liệu mà mô hình chưa từng thấy mới cho ước lượng trung thực.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình có sai số cao trên cả tập huấn luyện lẫn tập validation. Đồng nghiệp đề nghị tăng weight decay. Có nên làm vậy không?</summary>

Không. Sai số cao trên cả hai tập nghĩa là underfitting (độ chệch cao), còn chính quy hóa lại giới hạn năng lực mô hình thêm nữa, nên chỉ làm tình hình tệ hơn. Hãy dùng mô hình linh hoạt hơn hoặc đặc trưng tốt hơn; chính quy hóa là cách dành cho lúc sai số huấn luyện thấp mà sai số validation cao.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bagging lấy trung bình nhiều cây sâu, mỗi cây huấn luyện trên một mẫu lấy lại khác nhau của dữ liệu. Nó làm giảm thành phần nào trong phép phân tách độ chệch – phương sai, và vì sao nó hầu như không giúp gì cho các cây chỉ sâu một tầng (stump)?</summary>

Nó làm giảm phương sai: trung bình của nhiều mô hình giữ nguyên độ chệch chung của chúng và triệt tiêu một phần độ phân tán. Cây sâu có độ chệch thấp, phương sai cao, nên được lợi nhiều (Hình 3b cho thấy sai số giảm một nửa). Stump có độ chệch cao, phương sai thấp, và lấy trung bình không chạm được tới độ chệch.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn khớp một mô hình tuyến tính đúng dạng với $$d = 10$$ tham số bằng bình phương tối thiểu. Cần khoảng bao nhiêu điểm huấn luyện để MSE kiểm tra kỳ vọng không vượt quá mức nhiễu $$\sigma^2$$ quá 10%?</summary>

MSE kiểm tra bằng $$\sigma^2(1 + d/n)$$, nên cần $$d/n \le 0.1$$, tức $$n \ge 100$$. Khi đó MSE huấn luyện là $$0.9\,\sigma^2$$ và khoảng cách $$2\sigma^2 d/n = 0.2\,\sigma^2$$.

</details>

## Tìm hiểu thêm {#learn-more}

- [An Introduction to Statistical Learning](https://www.statlearning.com/), chương 2, mục 2.2 "Assessing Model Accuracy" (bao gồm cả đánh đổi độ chệch – phương sai).
- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): chương về tổng quát hóa (đánh đổi độ chệch – phương sai và double descent).
- [Deep Learning book](https://www.deeplearningbook.org/), chương 5, mục 5.2 "Capacity, Overfitting and Underfitting" và mục 5.4 về độ chệch và phương sai.
- [CS229 machine learning tips and tricks cheatsheet](https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-machine-learning-tips-and-tricks): so sánh nhanh underfitting và overfitting.
