---
title: Train, Validation and Test Sets
subtitle: "Tập huấn luyện, tập validation và tập test"
updated: 2027-01-02
order: 5
tags: [foundations, evaluation]
aliases: [Cross-Validation]
---

> **Vì sao quan trọng?** Mô hình thường làm tốt trên các ví dụ nó đã được huấn luyện hơn là trên các ví dụ mới, nên sai số huấn luyện của nó quá lạc quan. Muốn biết nó thật sự tốt đến đâu, ta kiểm tra nó trên những ví dụ để riêng, không dùng để huấn luyện. Ta cũng dùng các ví dụ để riêng để chọn giữa các mô hình, và chúng phải là những ví dụ khác, vì việc chọn dựa trên một tập ví dụ cũng làm điểm số trên tập đó trở nên quá lạc quan.

**Cần biết trước:** [[Overfitting and Generalization]] · [[Regularization]]<br>**Đọc tiếp:** [[Evaluation Metrics]] · [[k-Nearest Neighbors]] · [[Decision Trees and Ensembles]] · [[Stochastic Gradient Descent]] · [[Data Quality]] · [[Distribution Shift]] · [[Hyperparameter Tuning]] · [[Experiments and Statistics]]
{: .nb-path}

## Ba câu hỏi, ba tập dữ liệu {#three-questions-three-datasets}

Xây dựng một mô hình đòi hỏi trả lời ba câu hỏi khác nhau, và mỗi câu hỏi cần dữ liệu riêng.

1. **Tham số là gì?** Đó là những con số bên trong mô hình, viết là $$\theta$$, chẳng hạn các trọng số của mô hình tuyến tính. Huấn luyện tìm ra chúng bằng cách cực tiểu hóa loss trên **tập huấn luyện (training set)**.
2. **Chọn mô hình nào?** Huấn luyện không chọn thay bạn mọi thứ. Bạn còn phải đặt bậc của đa thức, độ mạnh $$\lambda$$ của khoản phạt trong [[Regularization|chính quy hóa]], số láng giềng $$k$$ trong [[k-Nearest Neighbors]], hay huấn luyện bao lâu. Mỗi thiết lập như vậy gọi là một **siêu tham số (hyperparameter)**. Bạn huấn luyện một mô hình cho mỗi thiết lập ứng viên rồi so sánh chúng qua sai số trên một tập ví dụ thứ hai, gọi là **tập validation** (còn gọi là tập development hay tập dev).
3. **Mô hình cuối cùng tốt đến đâu?** Bạn báo cáo sai số của nó trên một **tập test** không hề tham gia vào bất kỳ quyết định nào.

Vì sao không dùng lại dữ liệu? Bài [[Overfitting and Generalization]] đã cho thấy sai số huấn luyện, tính trung bình, thấp hơn thực tế, vì các tham số được chọn để khớp chính những điểm đó. Điều tương tự xảy ra khi bạn chọn siêu tham số trên tập validation. Nếu bạn thử 50 bộ siêu tham số và giữ lại bộ có điểm validation tốt nhất, thì điểm đó cũng lạc quan quá mức: người thắng cuộc thắng một phần nhờ may mắn trên đúng những điểm validation đó. Vì vậy điểm validation dùng tốt để *xếp hạng* các ứng viên nhưng không dùng để *báo cáo*. Chỉ tập test, dùng đúng một lần vào lúc cuối cùng, mới cho điểm số đúng tính theo trung bình với dữ liệu mới, không quá cao cũng không quá thấp (một ước lượng **không chệch**).

Điều này chỉ đúng khi tập test không tham gia vào quyết định nào của bạn. Mỗi lần bạn nhìn điểm số trên đó rồi thay đổi điều gì, bạn đã dùng nó để lựa chọn, và điểm số của nó cũng trở nên lạc quan hơn một chút so với thực tế.

## Lời nguyền của người thắng lớn đến đâu {#how-big-the-winners-curse-is}

Điểm của người thắng quá đẹp vì nó được chọn chính nhờ đẹp. Hiệu ứng này gọi là **lời nguyền của người thắng** (winner's curse). Nó có thể lớn đến mức nào? Giả sử bạn so sánh 20 bộ siêu tham số thật ra tốt ngang nhau: bộ nào cũng cho mô hình trả lời đúng 80% ví dụ mới (**accuracy** của nó là $$p = 0.80$$). Bạn đo mỗi bộ trên $$n = 500$$ ví dụ validation. Mỗi ví dụ hoặc đúng (1) hoặc sai (0), như một đồng xu ra mặt "đúng" trong 80% số lần, và accuracy đo được là trung bình của 500 kết quả này. Theo bài [[Expectation and Variance]], độ lệch chuẩn của nó là

$$
\sqrt{\frac{p(1 - p)}{n}} = \sqrt{\frac{0.8 \times 0.2}{500}} = 0.018 .
$$

Giá trị lớn nhất trong 20 giá trị độc lập lấy từ một phân phối chuẩn, tính trung bình, nằm cao hơn giá trị trung bình khoảng $$1.87$$ độ lệch chuẩn. Vì vậy người thắng sẽ có accuracy validation khoảng $$0.80 + 1.87 \times 0.018 \approx 0.833$$. Trông nó tốt hơn các bộ khác 3 điểm phần trăm, nhưng trên dữ liệu mới nó chẳng hơn bộ nào. (Các ứng viên thật được chấm trên cùng những ví dụ validation. Một ví dụ khó bất thường làm điểm của tất cả cùng giảm, nên may rủi làm chúng khác nhau ít hơn, và hiệu ứng nhỏ hơn so với các lần lấy độc lập. Hình 2b đo điều này.)

Phát biểu tổng quát dùng sai số, khi đó người thắng là giá trị thấp nhất. Cho $$m$$ chạy qua các mô hình ứng viên, và gọi $$\widehat{\text{err}}_{\text{val}}(m)$$ là sai số validation đo được của mô hình $$m$$. Khi đó

$$
\mathbb{E}\Big[\min_{m} \widehat{\text{err}}_{\text{val}}(m)\Big] \le \min_m \mathbb{E}\big[\widehat{\text{err}}_{\text{val}}(m)\big] .
$$

Nói bằng lời: giá trị thấp nhất trong nhiều phép đo có nhiễu, tính trung bình, thấp hơn sai số thật của mô hình tốt nhất. Khoảng chênh này tăng theo số ứng viên và giảm theo kích thước tập validation.

## Tập test cần lớn đến đâu {#how-big-the-test-set-must-be}

Cũng công thức đó cho biết bạn cần bao nhiêu ví dụ test. Độ lệch chuẩn của một trung bình đo được còn gọi là **sai số chuẩn** (standard error). Với một bộ phân loại có accuracy thật 0.9, đo trên $$n$$ ví dụ test, nó bằng $$\sqrt{0.9 \times 0.1 / n}$$. Trong khoảng 95% trường hợp, giá trị đo được cách giá trị thật không quá 1.96 sai số chuẩn (khoảng tin cậy 95%):

- $$n = 1{,}000$$: sai số chuẩn là $$0.0095$$, nên khoảng tin cậy vào khoảng $$\pm 1.96 \times 0.0095 = \pm 0.019$$, tức 1.9 điểm phần trăm.
- $$n = 10{,}000$$: sai số chuẩn là $$0.003$$, nên khoảng tin cậy vào khoảng $$\pm 0.6$$ điểm.

Vậy giả sử hai mô hình được đo trên hai mẫu khác nhau, mỗi mẫu một nghìn ví dụ, và một mô hình hơn đúng một điểm. Chênh lệch đó nhỏ hơn sai số của chính mỗi phép đo, nên có thể chỉ là may mắn. Nếu cả hai được đo trên *cùng* một tập test, ta phát hiện được những chênh lệch nhỏ hơn. Những ví dụ mà cả hai cùng đúng hoặc cùng sai không cho biết mô hình nào tốt hơn. Chỉ những ví dụ mà đúng một mô hình trả lời đúng mới có ý nghĩa, và **kiểm định McNemar** xem một mô hình có thắng rõ rệt nhiều hơn mô hình kia ở các ví dụ này không ([[Experiments and Statistics#McNemars test|kiểm định McNemar]]). Dù vậy, mức cải thiện nửa điểm trên một benchmark nhỏ, mà các bài báo đôi khi coi là tiến bộ, vẫn thường nằm trong phạm vi may rủi: với 1,000 ví dụ, đó là chênh lệch 5 câu trả lời.

## Các cách chia thường gặp {#typical-splits}

Khi có nhiều ví dụ (hàng chục nghìn trở lên), một lần chia ngẫu nhiên là đủ, vì khi đó mỗi phần đủ lớn để cho điểm số chính xác. Cách chia mặc định phổ biến là 80/10/10 (train/validation/test) hoặc 70/15/15. Tỉ lệ không quan trọng bằng kích thước tuyệt đối: tập validation và tập test cần đủ ví dụ để các sai số chuẩn ở trên đủ nhỏ, phần còn lại dành hết cho huấn luyện. Với một triệu ví dụ, mỗi tập validation và test 1% (10,000 ví dụ) cho khoảng tin cậy $$\pm 0.6$$ điểm như ở trên, và 98% còn lại có thể dành cho huấn luyện. Cách chia như vậy là bình thường trong deep learning, nơi các tập dữ liệu rất lớn.

Khi có ít dữ liệu, một cách chia cố định gặp hai vấn đề. Các ví dụ giữ lại bị thiếu khi huấn luyện, và điểm số không chính xác. Trên một tập validation 20 ví dụ, chỉ một câu trả lời đã làm accuracy thay đổi 5 điểm, nên việc tình cờ giữ lại 20 ví dụ nào có thể quyết định mô hình nào thắng. Cross-validation (kiểm định chéo), ở phần tiếp theo, giảm cả hai vấn đề bằng cách lần lượt dùng mọi ví dụ cho cả huấn luyện lẫn validation. Nó tốn thêm thời gian tính toán.

## k-fold cross-validation {#k-fold-cross-validation}

Chia phần dữ liệu không thuộc tập test thành $$k$$ phần bằng nhau, gọi là các **fold**. Chạy $$k$$ lần: ở lần chạy thứ $$j$$, huấn luyện trên mọi fold trừ fold $$j$$ và tính sai số validation $$E_j$$ trên fold $$j$$. Điểm cross-validation (CV) là trung bình

$$
\mathrm{CV}_{(k)} = \frac{1}{k} \sum_{j=1}^{k} E_j .
$$

Mỗi ví dụ được dùng để validation đúng một lần và để huấn luyện $$k - 1$$ lần.

<figure class="nb-fig">
<svg viewBox="0 0 560 230" width="560" role="img" aria-label="Cross-validation 5-fold: năm lần chạy, mỗi lần giữ lại một phần năm khác nhau của dữ liệu huấn luyện, cùng một tập test riêng">
<text class="tb" x="96" y="20">dữ liệu huấn luyện + validation (chia 5 fold)</text>
<text class="tb tc" x="512" y="20">test</text>
<text class="t" x="10" y="51">lần 1</text>
<rect class="f2" x="96" y="34" width="70" height="24" fill-opacity="0.85"/>
<rect class="f1" x="170" y="34" width="70" height="24" fill-opacity="0.35"/>
<rect class="f1" x="244" y="34" width="70" height="24" fill-opacity="0.35"/>
<rect class="f1" x="318" y="34" width="70" height="24" fill-opacity="0.35"/>
<rect class="f1" x="392" y="34" width="70" height="24" fill-opacity="0.35"/>
<text class="ts" x="131" y="50" text-anchor="middle">val</text>
<text class="t" x="10" y="83">lần 2</text>
<rect class="f1" x="96" y="66" width="70" height="24" fill-opacity="0.35"/>
<rect class="f2" x="170" y="66" width="70" height="24" fill-opacity="0.85"/>
<rect class="f1" x="244" y="66" width="70" height="24" fill-opacity="0.35"/>
<rect class="f1" x="318" y="66" width="70" height="24" fill-opacity="0.35"/>
<rect class="f1" x="392" y="66" width="70" height="24" fill-opacity="0.35"/>
<text class="ts" x="205" y="82" text-anchor="middle">val</text>
<text class="t" x="10" y="115">lần 3</text>
<rect class="f1" x="96" y="98" width="70" height="24" fill-opacity="0.35"/>
<rect class="f1" x="170" y="98" width="70" height="24" fill-opacity="0.35"/>
<rect class="f2" x="244" y="98" width="70" height="24" fill-opacity="0.85"/>
<rect class="f1" x="318" y="98" width="70" height="24" fill-opacity="0.35"/>
<rect class="f1" x="392" y="98" width="70" height="24" fill-opacity="0.35"/>
<text class="ts" x="279" y="114" text-anchor="middle">val</text>
<text class="t" x="10" y="147">lần 4</text>
<rect class="f1" x="96" y="130" width="70" height="24" fill-opacity="0.35"/>
<rect class="f1" x="170" y="130" width="70" height="24" fill-opacity="0.35"/>
<rect class="f1" x="244" y="130" width="70" height="24" fill-opacity="0.35"/>
<rect class="f2" x="318" y="130" width="70" height="24" fill-opacity="0.85"/>
<rect class="f1" x="392" y="130" width="70" height="24" fill-opacity="0.35"/>
<text class="ts" x="353" y="146" text-anchor="middle">val</text>
<text class="t" x="10" y="179">lần 5</text>
<rect class="f1" x="96" y="162" width="70" height="24" fill-opacity="0.35"/>
<rect class="f1" x="170" y="162" width="70" height="24" fill-opacity="0.35"/>
<rect class="f1" x="244" y="162" width="70" height="24" fill-opacity="0.35"/>
<rect class="f1" x="318" y="162" width="70" height="24" fill-opacity="0.35"/>
<rect class="f2" x="392" y="162" width="70" height="24" fill-opacity="0.85"/>
<text class="ts" x="427" y="178" text-anchor="middle">val</text>
<rect class="f3" x="484" y="34" width="56" height="152" fill-opacity="0.6"/>
<text class="ts tc" x="512" y="114">chỉ dùng</text>
<text class="ts tc" x="512" y="128">một lần</text>
<rect class="f1" x="96" y="204" width="14" height="12" fill-opacity="0.35"/><text class="ts" x="115" y="214">khớp θ</text>
<rect class="f2" x="170" y="204" width="14" height="12" fill-opacity="0.85"/><text class="ts" x="189" y="214">chấm fold này</text>
<text class="ts" x="300" y="214">điểm CV = trung bình điểm của 5 fold</text>
</svg>
<figcaption>Hình 1. Cross-validation 5-fold. Mỗi lần chạy huấn luyện trên bốn fold (màu xanh dương) và chấm điểm trên fold thứ năm (màu cam); điểm CV là trung bình của năm điểm đó. Tập test (màu xanh lá) nằm ngoài vòng lặp và chỉ được dùng một lần, sau khi mọi lựa chọn đã xong.</figcaption>
</figure>

Khi CV đã chọn xong siêu tham số, bạn **huấn luyện lại trên toàn bộ dữ liệu không thuộc tập test** với các thiết lập đó. $$k$$ mô hình huấn luyện bên trong vòng lặp bị bỏ đi. Ta chỉ cần chúng để tính điểm.

**Chọn k.** Có hai thứ thay đổi theo $$k$$: mỗi mô hình của một fold được huấn luyện trên bao nhiêu dữ liệu, và bạn phải huấn luyện bao nhiêu mô hình.

- **$$k$$ nhỏ.** Mô hình của mỗi fold được huấn luyện trên một tỉ lệ $$(k-1)/k$$ của dữ liệu, chẳng hạn 80% khi $$k = 5$$. Vì có ít dữ liệu hơn, nó thường kém hơn một chút so với mô hình cuối cùng, vốn được huấn luyện trên toàn bộ. Vì vậy sai số CV hơi cao quá, và $$k$$ càng nhỏ thì càng cao.
- **$$k = n$$.** Đây là cross-validation **leave-one-out** (LOOCV). Mỗi lần nó huấn luyện trên tất cả $$n$$ điểm trừ một, nên các mô hình của nó gần tốt bằng mô hình cuối cùng và sai số tính trung bình gần như đúng. Nhưng bạn phải huấn luyện $$n$$ mô hình.
- **$$k = 5$$ hoặc $$k = 10$$** là mức thỏa hiệp thường dùng: mỗi mô hình có 80% hoặc 90% dữ liệu, và chỉ phải huấn luyện 5 hoặc 10 mô hình.

Người ta cũng hay nói rằng điểm LOOCV thay đổi nhiều từ tập dữ liệu này sang tập khác. Lập luận là $$n$$ mô hình của nó được huấn luyện trên dữ liệu gần như giống hệt nhau, nên chúng mắc những sai số giống nhau, và lấy trung bình các sai số giống nhau thì khử được rất ít nhiễu. Điều đó có thể xảy ra khi mô hình không ổn định, nghĩa là bỏ đi một ví dụ làm nó thay đổi nhiều. Nhưng đây không phải là quy luật chung: với bình phương tối thiểu, LOOCV không nhiễu hơn CV 5-fold (Zhang và Yang, 2015). Với các đa thức bậc 3 ở phần [chọn bậc đa thức](#choosing-the-polynomial-degree-by-5-fold-cv), trên 3,000 tập dữ liệu mô phỏng, điểm số có độ lệch chuẩn khoảng 0.024 với LOOCV và 0.031 với CV 5-fold.

**Thanh sai số cho điểm số.** Độ lệch chuẩn của $$k$$ điểm số trên các fold, chia cho $$\sqrt{k}$$, là sai số chuẩn của trung bình của chúng. Con số này chỉ là xấp xỉ, vì mô hình của các fold khác nhau dùng chung dữ liệu huấn luyện. **Quy tắc một sai số chuẩn (one-standard-error rule)** dùng chính con số này: trong tất cả các mô hình có sai số CV cách sai số thấp nhất không quá một sai số chuẩn, hãy chọn mô hình đơn giản nhất. Những chênh lệch nhỏ như vậy có thể chỉ là may rủi, và mô hình đơn giản hơn ít có khả năng overfit hơn.

k-fold **phân tầng (stratified)** giữ tỉ lệ các lớp như nhau trong mọi fold, điều này quan trọng khi có một lớp hiếm: giả sử 2% bệnh nhân trong một tập dữ liệu mắc bệnh, và mỗi fold có 50 bệnh nhân. Trung bình mỗi fold có một người mắc bệnh, và một fold lấy ngẫu nhiên không có người nào với xác suất $$0.98^{50} \approx 0.36$$. Một fold như vậy không thể cho biết mô hình có nhận ra bệnh hay không.

### Leave-one-out miễn phí trong linear regression {#leave-one-out-for-free-in-linear-regression}

Thông thường LOOCV tốn $$n$$ lần khớp. Với bình phương tối thiểu, một lần là đủ, vì sai số tại một điểm bị bỏ ra có thể tính được từ chính lần khớp có điểm đó.

Lấy mô hình đơn giản nhất, luôn dự đoán giá trị trung bình, và ba giá trị đích: 1, 2 và 6.

1. Trung bình của cả ba là 3, nên phần dư của điểm cuối là $$6 - 3 = 3$$.
2. Phần dư này quá nhỏ, vì chính điểm đó đã kéo trung bình về phía nó. Nó là một trong ba điểm, nên phần kéo của nó là $$1/3$$.
3. Bỏ điểm đó ra. Trung bình của 1 và 2 là 1.5, và sai số là $$6 - 1.5 = 4.5$$.
4. Chia phần dư ban đầu cho một trừ phần kéo sẽ cho đúng con số đó mà không cần khớp lại: $$3 / (1 - 1/3) = 4.5$$.

Cách này đúng với mọi phép khớp bình phương tối thiểu. Phần kéo của điểm $$i$$ lên dự đoán của chính nó gọi là **đòn bẩy (leverage)**, $$h_{ii}$$. Đó là phần tử đường chéo thứ $$i$$ của **ma trận mũ (hat matrix)** $$H = X (X^\top X)^{-1} X^\top$$, ma trận biến các giá trị đích thành các dự đoán, $$\hat y = H y$$ (mỗi hàng của $$X$$ là một ví dụ). Khi đó điểm leave-one-out là trung bình của các phần dư bình phương đã hiệu chỉnh, với $$y_i$$ là giá trị đích của điểm $$i$$ và $$\hat y_i$$ là dự đoán cho nó từ lần khớp trên mọi điểm:

$$
\mathrm{CV}_{(n)} = \frac{1}{n} \sum_{i=1}^{n} \left( \frac{y_i - \hat y_i}{1 - h_{ii}} \right)^2 .
$$

Trong ví dụ trên, mọi $$h_{ii}$$ đều bằng $$1/3$$. Một điểm nằm xa các điểm khác, như điểm đầu tiên hoặc cuối cùng với đa thức bậc cao, kéo dự đoán của chính nó mạnh hơn nhiều, và đòn bẩy của nó gần bằng 1. Với $$h_{ii} = 0.9$$, phần dư được nhân với $$1/(1 - 0.9) = 10$$. Đó là lý do các đường khớp bậc cao thường có điểm LOOCV kém. Cách tính tắt này cũng chính xác với ridge regression có hệ số phạt $$\lambda$$ cố định, khi đó $$H = X (X^\top X + \lambda I)^{-1} X^\top$$. Nhưng nó không đúng với mọi phương pháp có dự đoán viết được dưới dạng $$H y$$.

## Chọn bậc đa thức bằng CV 5-fold {#choosing-the-polynomial-degree-by-5-fold-cv}

Ở đây cross-validation đưa ra một lựa chọn thật. Như trong bài [[Overfitting and Generalization]], dữ liệu là các điểm có nhiễu trên một làn sóng. Mỗi đầu vào $$x$$ là một số ngẫu nhiên giữa 0 và 1, và giá trị đích của nó là $$y = \sin(2\pi x) + \varepsilon$$, trong đó nhiễu $$\varepsilon$$ có độ lệch chuẩn 0.25. Ta đo sai số bằng MSE, tức sai số bình phương trung bình. Ngay cả làn sóng thật cũng có MSE bằng $$0.25^2 = 0.0625$$, chính là phương sai của nhiễu, nên tính trung bình không mô hình nào làm tốt hơn được. Lấy $$n = 30$$ điểm huấn luyện và khớp các đa thức bậc 1 đến 9 bằng bình phương tối thiểu. Với mỗi bậc, ta tính ba sai số: MSE huấn luyện, MSE của CV 5-fold, và MSE test thật của mô hình huấn luyện lại trên cả 30 điểm, con số mà ở đây ta tính được chỉ vì biết hàm thật. Bảng sau lấy từ một tập dữ liệu như vậy (tạo bằng numpy, random seed 4; bậc 7 và 8 được lược bỏ):

| bậc | MSE huấn luyện | MSE CV 5-fold | MSE test thật |
|---|---|---|---|
| 1 | 0.201 | 0.222 | 0.274 |
| 2 | 0.150 | 0.179 | 0.344 |
| 3 | 0.048 | **0.079** | **0.069** |
| 4 | 0.046 | 0.110 | 0.074 |
| 5 | 0.037 | 0.091 | 0.089 |
| 6 | 0.036 | 0.133 | 0.073 |
| 9 | 0.033 | 0.194 | 2.158 |

Hãy đọc từng cột:

- **MSE huấn luyện** giảm sau mỗi lần tăng bậc. Tất yếu phải vậy, vì đa thức bậc 4 có hệ số của $$x^4$$ bằng 0 chính là một đa thức bậc 3, nên bậc cao hơn luôn làm được ít nhất là tốt bằng trên các điểm huấn luyện. Chọn theo cột này thì ta sẽ được bậc 9.
- **MSE CV** giảm trước rồi tăng. Nó thấp nhất ở bậc 3, và MSE test thật cũng vậy, nên ở đây CV chọn đúng mô hình.
- **Các giá trị CV lên xuống thất thường.** Từ bậc 4 đến bậc 6, chúng cao, thấp rồi lại cao: 0.110, 0.091, 0.133. Mỗi fold chỉ có 6 điểm, nên điểm số của nó có nhiễu. Để giảm điều này, hãy lặp lại CV với vài cách chia fold ngẫu nhiên rồi lấy trung bình các kết quả.
- **CV không phải ước lượng test cho người thắng.** Ở đây nó tình cờ khá gần (0.079 so với 0.069), nhưng nó được chọn ra như giá trị nhỏ nhất trong chín con số có nhiễu, nên tính trung bình thì nó lạc quan. Muốn báo cáo một con số, hãy dùng tập test.

Đa thức bậc 9 sau khi khớp có MSE huấn luyện là 0.033, thấp hơn của bậc 3 khoảng một phần ba, nhưng MSE test thật lại là 2.16, tệ hơn ba mươi lần. Gần như toàn bộ sai số đó đến từ mép trái: đầu vào huấn luyện nhỏ nhất là 0.08, và ở bên trái điểm đó, đa thức vọt lên tới 11.8 tại $$x = 0$$. MSE CV của bậc 9 chỉ là 0.194, vì CV chỉ kiểm tra được mô hình tại 30 điểm ta có, và không điểm nào nằm giữa 0 và 0.08.

## Rò rỉ dữ liệu {#data-leakage}

Chỉ có thể tin một điểm số trên dữ liệu giữ lại khi các ví dụ validation và test thật sự **mới**: chúng đến từ cùng nguồn với những đầu vào mà mô hình sẽ gặp về sau, và không thông tin nào về chúng được dùng khi huấn luyện. Khi có thông tin như vậy lọt vào huấn luyện, ta gọi đó là **rò rỉ dữ liệu (leakage)**. Điểm số khi đó đẹp quá mức, và mô hình làm kém hơn khi được dùng thật. Có năm dạng thường gặp:

**Tiền xử lý được khớp trên toàn bộ dữ liệu.** Nhiều mô hình được huấn luyện trên các đặc trưng đã qua chuẩn bị. Bạn có thể chuẩn hóa chúng (trừ trung bình, chia cho độ lệch chuẩn), chỉ giữ 100 đặc trưng tương quan mạnh nhất với nhãn, hoặc nén chúng bằng [[Principal Component Analysis|PCA]]. Mỗi bước này đều tính ra điều gì đó từ dữ liệu. Nếu bạn tính trên toàn bộ tập dữ liệu trước khi chia, các ví dụ validation đã ảnh hưởng tới mô hình. Chọn đặc trưng là trường hợp tệ nhất. Với 10,000 đặc trưng ngẫu nhiên và 50 ví dụ, sẽ có vài đặc trưng tình cờ khớp với nhãn. Nếu chọn chúng trên toàn bộ dữ liệu, chúng cũng tình cờ khớp trong các fold validation, và CV báo accuracy cao dù chẳng có gì để học. Cách sửa: đặt mọi bước tính ra điều gì đó từ dữ liệu vào *bên trong* vòng lặp CV, và chỉ tính trên các fold huấn luyện. Phần mềm gọi một chuỗi bước như vậy là pipeline.

**Đặc trưng đã biết trước đáp án.** Một cột chỉ được điền sau khi kết quả xảy ra, hoặc vì kết quả đó, sẽ để lộ nhãn: số lần nhắc nợ khi dự đoán ai sẽ trả chậm, hay ngày đóng tài khoản khi dự đoán ai sẽ rời đi. Không cách chia tập nào phát hiện được điều này, vì cột đó cũng mang đúng thông tin ấy trong tập test. Với mỗi đặc trưng, hãy hỏi: vào lúc cần dự đoán, nó đã tồn tại với giá trị này chưa?

**Bản trùng lặp và gần trùng lặp.** Cùng một ảnh được lưu hai lần, cùng một câu xuất hiện trong hai văn bản, hay một câu hỏi test có sẵn trên web: nếu một bản nằm trong tập huấn luyện và bản kia nằm trong tập test, thì tập test đo khả năng học thuộc. Bạn cũng có thể tự tạo ra các bản sao: lặp lại các ví dụ của một lớp hiếm (oversampling) hay thêm các bản sao đã biến đổi của dữ liệu (data augmentation) *trước* khi chia tập sẽ đặt các phiên bản của cùng một ví dụ vào cả hai phía, vì vậy hãy chia tập trước. Các [[Language Models|mô hình ngôn ngữ]] được huấn luyện trên lượng văn bản khổng lồ từ web, trong đó có thể có chính những câu hỏi mà sau này người ta dùng để kiểm tra chúng. Hiện tượng này gọi là **benchmark contamination** (nhiễm bẩn benchmark). Để tránh nó, hãy tìm các câu hỏi test trong văn bản huấn luyện và xóa những chỗ trùng.

**Thời gian.** Nếu dữ liệu có thứ tự thời gian (giá cả, hành vi người dùng, log cảm biến), một cách chia ngẫu nhiên sẽ cho mô hình huấn luyện trên tương lai để dự đoán quá khứ. Hãy chia theo thời gian: huấn luyện trên mọi thứ trước một mốc, validation trên giai đoạn sau mốc đó. Cross-validation khi đó có dạng **rolling origin** (gốc trượt): huấn luyện trên tháng 1 đến 6, validation trên tháng 7; huấn luyện trên tháng 1 đến 7, validation trên tháng 8; và cứ thế.

**Nhóm.** Nhiều tập dữ liệu có nhiều mẫu cho mỗi nguồn: nhiều bài đánh giá của một người dùng, nhiều câu nói của một người nói, nhiều khung hình từ một video, vài lần chụp cho mỗi bệnh nhân. Một cách chia ngẫu nhiên sẽ đặt các mẫu từ cùng một nguồn vào cả hai phía, và mô hình có thể đạt điểm cao bằng cách nhận ra nguồn (văn phong của một người dùng, giọng nói và micro của một người nói, cấu trúc cơ thể của một bệnh nhân) thay vì học nhiệm vụ thật. Hãy chia theo **nhóm**: mỗi bệnh nhân, người dùng hay nguồn phải nằm trọn trong một tập. Nếu mô hình sẽ được triển khai ở các địa điểm mới hoặc trên các thiết bị mới, hãy giữ lại trọn vẹn các địa điểm hoặc thiết bị. Nhóm cũng làm thay đổi thanh sai số. Nếu một tập test có 5,000 câu nói của 50 người, thì một mô hình gặp khó với một giọng vùng miền sẽ sai cùng lúc ở cả 100 câu của người đó. Đây không phải là 5,000 ví dụ độc lập, nên công thức trong phần [Tập test cần lớn đến đâu](#how-big-the-test-set-must-be) cho khoảng tin cậy quá hẹp. Một phương pháp coi mỗi người nói là một đơn vị, [[Experiments and Statistics#Resampling groups|cluster bootstrap]], cho khoảng tốt hơn.

Với mọi dự án, hãy hỏi: *khi mô hình được dùng thật, điều gì sẽ là mới đối với nó?* Đó có thể là một thời điểm sau này, những người dùng mới hoặc một địa điểm mới. Hãy chia dữ liệu sao cho đúng những thứ đó là mới trong tập test.

Hình 2 đo ba hiệu ứng ở trên: độ nhiễu của điểm số trên dữ liệu giữ lại, lời nguyền của người thắng, và rò rỉ qua việc chọn đặc trưng.

<figure class="nb-fig">
<img src="/assets/img/notebook/train-validation-test-holdout.png" alt="Ba hình con. a: độ lệch chuẩn của accuracy đo được của một bộ phân loại chữ số theo số ví dụ giữ lại, từ 25 đến 800 trên trục log; các điểm đo giảm từ 0.067 xuống 0.008 và bám theo công thức nhị thức có hiệu chỉnh cho tập hữu hạn. b: độ lạc quan của người thắng, tức accuracy validation của mô hình được chọn trừ đi accuracy của nó trên các chữ số còn lại, theo số mô hình ứng viên từ 1 đến 40; với 100 ví dụ validation, nó tăng lên 5.5 điểm, với 400 ví dụ, nó chững lại quanh 1.5 điểm. c: histogram accuracy của cross-validation 5-fold trên 200 tập dữ liệu thuần nhiễu; khi chọn đặc trưng bên trong vòng lặp, accuracy tập trung quanh 0.51, khi chọn trên toàn bộ dữ liệu, mọi tập dữ liệu đều đạt 1.00." loading="lazy">
<figcaption>Hình 2. Ba hiệu ứng, đo bằng số. Hình a và b dùng các bộ phân loại nhận diện chữ số viết tay. (a) Điểm số trên dữ liệu giữ lại nhiễu đến mức nào: độ lệch chuẩn của nó giảm theo 1/√n, đúng như công thức (nét đứt). (b) Lời nguyền của người thắng: accuracy validation của người thắng trừ đi accuracy của nó trên các chữ số khác. Nó tăng theo số ứng viên, tới 5.5 điểm khi có 40 ứng viên và 100 chữ số validation. (c) Rò rỉ dữ liệu: nhãn ở đây là ngẫu nhiên, nên accuracy đúng phải vào khoảng 0.5. Chọn đặc trưng trên toàn bộ dữ liệu cho điểm tuyệt đối 1.00, chọn bên trong từng fold cho 0.51. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Optical Recognition of Handwritten Digits, Alpaydin and Kaynak (1998), UCI Machine Learning Repository, CC BY 4.0, đi kèm scikit-learn; hình con c là mô phỏng. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## CV lồng nhau và chọn mô hình ở quy mô lớn {#nested-cross-validation-and-model-selection-at-scale}

Khi dữ liệu quá ít để dành riêng một tập test, một vòng CV là chưa đủ. Nó chọn được siêu tham số, nhưng điểm số của ứng viên thắng khi đó quá lạc quan để báo cáo ([Lời nguyền của người thắng lớn đến đâu](#how-big-the-winners-curse-is)). **CV lồng nhau (nested CV)** dùng hai vòng lặp, vòng này nằm trong vòng kia:

1. Vòng k-fold bên ngoài giữ lại một fold làm fold test.
2. Một vòng CV bên trong, trên các fold còn lại, chọn siêu tham số.
3. Mô hình được chọn sẽ được chấm điểm trên fold bên ngoài, fold không tham gia gì vào việc chọn.
4. Lặp lại cho mọi fold bên ngoài rồi lấy trung bình các điểm số.

Các fold bên ngoài có thể chọn những siêu tham số khác nhau, nên trung bình của vòng ngoài không mô tả một mô hình cụ thể nào. Nó cho biết cả *quy trình* "chọn bằng CV, rồi huấn luyện" làm tốt đến đâu trên dữ liệu mới, không dính lời nguyền của người thắng, và đó là con số bạn có thể báo cáo. Cái giá là rất nhiều lần khớp: 5 fold ngoài, 5 fold trong và 10 thiết lập đã cần $$5 \times 5 \times 10 = 250$$ lần khớp ở các vòng trong.

Trong deep learning, CV hiếm khi được dùng vì một lần huấn luyện có thể mất nhiều ngày. Cách làm thông thường là một tập validation cố định, dùng để chọn siêu tham số và để quyết định khi nào dừng huấn luyện ([[Regularization|early stopping]]), cùng một tập test được dùng càng ít càng tốt. Tập test thường là một **benchmark**, tức một tập dữ liệu công khai mà nhiều nhóm dùng để so sánh mô hình. Khi đó nảy sinh một vấn đề mới: nếu suốt nhiều năm ai cũng giữ lại những ý tưởng đạt điểm cao trên cùng một tập test, các điểm số công bố có thể trở nên quá đẹp, và đó là lời nguyền của người thắng với cả một cộng đồng nghiên cứu. Recht et al. (2019) đã kiểm tra điều này với hai benchmark ảnh nổi tiếng, CIFAR-10 và ImageNet, bằng cách thu thập các ảnh test mới theo đúng cách cũ. Accuracy giảm 3 đến 15 điểm trên CIFAR-10 và 11 đến 14 điểm trên ImageNet. Nhưng những mô hình tốt hơn trên tập test cũ cũng tốt hơn trên tập mới. Vì vậy các tác giả cho rằng nguyên nhân là các ảnh mới hơi khó hơn, chứ không phải do tập test cũ bị dùng lại nhiều lần. Để an toàn, thỉnh thoảng hãy dùng tập test mới, hoặc dùng các benchmark giữ kín đáp án test.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một bộ phân loại đạt accuracy 0.80 trên 400 ví dụ test. Sai số chuẩn là bao nhiêu, và một mô hình thứ hai đạt 0.82 trên cùng tập test đó có tốt hơn một cách thuyết phục không?</summary>

$$\sqrt{0.8 \times 0.2 / 400} = \sqrt{0.0004} = 0.02$$, nên khoảng tin cậy 95% vào khoảng $$\pm 0.04$$, tức 4 điểm. Chênh lệch 2 điểm nằm gọn trong mức nhiễu đó, nên chỉ riêng hai con số accuracy thì chưa kết luận được. Nhưng cả hai mô hình đều được chấm trên cùng 400 ví dụ, nên hãy nhìn vào những ví dụ mà chỉ một mô hình đúng: mô hình thứ hai dẫn trước $$0.02 \times 400 = 8$$ ví dụ. Nếu hai mô hình tốt ngang nhau, mỗi ví dụ như vậy sẽ thuộc về một trong hai như khi tung đồng xu cân đối. Giả sử mô hình thứ hai thắng 24 và thua 16. Với 40 lần tung đồng xu cân đối, mức dẫn trước có độ lệch chuẩn $$\sqrt{40} = 6.3$$, nên dẫn trước 8 chỉ là $$8/6.3 = 1.26$$ độ lệch chuẩn và rất có thể là may mắn. Giả sử thay vào đó nó thắng 8 và không thua lần nào. Tám lần tung liên tiếp cùng một mặt, nghiêng về bất kỳ mô hình nào, có xác suất $$2 \times 0.5^8 = 0.008$$, nên khó giải thích bằng may mắn ([[Experiments and Statistics#McNemars test|kiểm định McNemar]]).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn đã thử 50 bộ siêu tham số và giữ bộ có điểm validation tốt nhất. Vì sao không thể báo cáo điểm validation đó như hiệu năng kỳ vọng của mô hình?</summary>

Người thắng được chọn một phần vì may mắn trên đúng những điểm validation đó, nên điểm của nó bị lệch theo hướng có lợi cho nó: trong 50 điểm số có nhiễu, điểm tốt nhất thường là của một bộ tốt mà còn gặp may (xem [Lời nguyền của người thắng](#how-big-the-winners-curse-is)). Hãy báo cáo điểm trên một tập test không tham gia vào việc lựa chọn.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trước khi chạy cross-validation 5-fold, một người chuẩn hóa mọi đặc trưng và giữ lại 100 đặc trưng tương quan mạnh nhất với nhãn, dùng toàn bộ tập dữ liệu. Sai ở đâu?</summary>

Các fold validation đã kịp ảnh hưởng tới mô hình, tức là rò rỉ dữ liệu. Chọn đặc trưng là trường hợp tệ nhất: trên dữ liệu thuần nhiễu, nó có thể đẩy accuracy CV lên 1.00 (Hình 2c). Mọi bước học từ dữ liệu phải được khớp chỉ trên các fold huấn luyện, bên trong vòng lặp.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình giọng nói được huấn luyện trên 2,000 đoạn ghi âm của 40 người nói và sẽ được dùng bởi những người nó chưa từng nghe. Nên chia dữ liệu thế nào?</summary>

Chia theo người nói: mọi đoạn ghi âm của một người nằm trọn trong một tập (group k-fold khi làm cross-validation). Chia ngẫu nhiên sẽ đặt cùng một giọng nói vào cả hai phía, nên mô hình có thể đạt điểm cao nhờ nhận ra người nói và micro, điều không giúp gì với người dùng mới.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Cross-validation 5-fold đã chọn được bộ siêu tham số tốt nhất. Bạn sẽ triển khai mô hình nào?</summary>

Không phải mô hình nào trong năm mô hình của các fold. Hãy huấn luyện lại với bộ siêu tham số đã chọn trên toàn bộ dữ liệu không thuộc tập test; các mô hình của từng fold chỉ cần cho việc chấm điểm, và mỗi mô hình chỉ được huấn luyện trên 80% dữ liệu.

</details>

## Tìm hiểu thêm {#learn-more}

- [An Introduction to Statistical Learning](https://www.statlearning.com/), chương 5 "Resampling Methods" (tập validation, LOOCV, k-fold).
- [Deep Learning book](https://www.deeplearningbook.org/), chương 5, mục 5.3 "Hyperparameters and Validation Sets".
- [CS229 machine learning tips and tricks cheatsheet](https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-machine-learning-tips-and-tricks): chọn mô hình và cross-validation.
- Kapoor và Narayanan (2023), [Leakage and the Reproducibility Crisis in ML-based Science](https://arxiv.org/abs/2207.07048): tám kiểu rò rỉ dữ liệu tìm thấy trong các nghiên cứu đã công bố ở nhiều lĩnh vực, và một bản khai giúp loại trừ chúng.
- Zhang và Yang (2015), [Cross-validation for selecting a model selection procedure](https://doi.org/10.1016/j.jeconom.2015.02.006): mục 7 sửa những hiểu lầm phổ biến về CV, trong đó có phương sai của leave-one-out.
- Recht et al. (2019), [Do ImageNet Classifiers Generalize to ImageNet?](https://arxiv.org/abs/1902.10811): các tập test mới cho CIFAR-10 và ImageNet, và chúng nói gì về nhiều năm dùng lại tập test.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Dữ liệu giữ lại trong thực tế. Hình con a và b dùng 40 bộ phân loại chữ số viết tay thật. Mỗi bộ là một [[Logistic Regression]], một bộ phân loại tuyến tính đơn giản, chỉ nhìn thấy 20 pixel chọn ngẫu nhiên của mỗi ảnh (tập chữ số scikit-learn). Mỗi bộ được huấn luyện trên cùng 500 ảnh và chấm điểm trên 1,297 ảnh còn lại, với accuracy từ 0.711 đến 0.862.

(a) Điểm số trên dữ liệu giữ lại nhiễu đến mức nào. Lấy ngẫu nhiên n trong 1,297 chữ số, 4,000 lần, và đo accuracy của mô hình tốt nhất trên mỗi lần lấy. Độ lệch chuẩn của nó tuân theo √(p(1 − p)/n): 0.033 khi n = 100, so với 0.0345 theo công thức. Chỉ có 1,297 chữ số để lấy, nên khi n lớn, các lần lấy có chung nhiều chữ số và khớp nhau hơn so với công thức (nét đứt là công thức khi không hiệu chỉnh cho điều này).

(b) Đo lời nguyền của người thắng. Chia 1,297 chữ số thành một tập validation và phần còn lại, chọn ứng viên có accuracy validation tốt nhất, rồi so accuracy đó với accuracy của người thắng trên phần còn lại. Với 100 chữ số validation, điểm của người thắng bị thổi phồng 1.6 điểm khi chọn từ 2 ứng viên, 4.0 điểm từ 10 và 5.5 điểm từ 40. Với 400 chữ số validation, độ lạc quan luôn dưới 1.6 điểm.

(c) Rò rỉ dữ liệu (mô phỏng). 200 tập dữ liệu, mỗi tập 50 mẫu với nhãn ngẫu nhiên và 10,000 đặc trưng nhiễu Gauss. Giữ lại 100 đặc trưng tương quan mạnh nhất với nhãn và chạy CV 5-fold cho logistic regression. Chọn đặc trưng trên toàn bộ dữ liệu cho accuracy CV bằng 1.00 trên mọi tập dữ liệu thuần nhiễu này; chọn bên trong từng fold huấn luyện cho câu trả lời trung thực, trung bình 0.51.

</div>
