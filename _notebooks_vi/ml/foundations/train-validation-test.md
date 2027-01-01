---
title: Train, Validation and Test Sets
subtitle: "Tập huấn luyện, tập validation và tập test"
updated: 2027-01-01
order: 5
tags: [foundations, evaluation]
aliases: [Cross-Validation]
---

> **Vì sao quan trọng?** Sai số huấn luyện luôn lạc quan, nên ta cần dữ liệu giữ lại để ước lượng mô hình sẽ làm tốt đến đâu trên đầu vào mới, và cần thêm một tập giữ lại thứ hai để chọn siêu tham số mà không tự lừa mình.

**Cần biết trước:** [[Overfitting and Generalization]] · [[Regularization]]<br>**Đọc tiếp:** [[Evaluation Metrics]] · [[k-Nearest Neighbors]] · [[Decision Trees and Ensembles]] · [[Stochastic Gradient Descent]] · [[Data Quality]] · [[Distribution Shift]] · [[Hyperparameter Tuning]] · [[Experiments and Statistics]]
{: .nb-path}

## Ba câu hỏi, ba tập dữ liệu {#three-questions-three-datasets}

Xây dựng một mô hình đòi hỏi trả lời ba câu hỏi khác nhau, và mỗi câu hỏi cần dữ liệu riêng.

1. **Tham số là gì?** Gradient descent hoặc một công thức nghiệm đóng đặt giá trị cho các trọng số $$\theta$$ bằng cách cực tiểu hóa loss trên **tập huấn luyện (training set)**.
2. **Chọn mô hình nào?** Mọi lựa chọn mà vòng lặp huấn luyện không làm thay bạn đều là **siêu tham số (hyperparameter)**: bậc của đa thức, hệ số phạt $$\lambda$$ trong [[Regularization|chính quy hóa]], độ sâu của cây, số $$k$$ trong [[k-Nearest Neighbors]], learning rate, số epoch, thậm chí cả kiến trúc. Bạn so sánh các ứng viên qua sai số của chúng trên một **tập validation** (còn gọi là tập development hay tập dev).
3. **Mô hình cuối cùng tốt đến đâu?** Bạn báo cáo sai số của nó trên một **tập test** không hề tham gia vào bất kỳ quyết định nào.

Vì sao không dùng lại dữ liệu? Bài [[Overfitting and Generalization]] đã cho thấy sai số huấn luyện của $$\hat\theta$$ bị chệch xuống thấp, vì $$\hat\theta$$ được chọn để khớp chính những điểm đó. Lập luận tương tự áp dụng ở tầng cao hơn. Nếu bạn thử 50 bộ siêu tham số và giữ lại bộ có điểm validation tốt nhất, thì điểm đó cũng lạc quan quá mức: người thắng cuộc thắng một phần nhờ may mắn trên đúng những điểm validation đó. Vì vậy điểm validation dùng tốt để *xếp hạng* các ứng viên nhưng không dùng để *báo cáo*. Chỉ tập test, dùng đúng một lần vào lúc cuối cùng, mới cho ước lượng không chệch về hiệu năng trên dữ liệu mới.

Một quy tắc hữu ích: mỗi lần bạn nhìn điểm số trên một tập dữ liệu rồi thay đổi điều gì đó, tập dữ liệu đó lại trở nên giống dữ liệu huấn luyện thêm một chút.

## Lời nguyền của người thắng lớn đến đâu {#how-big-the-winners-curse-is}

Giả sử 20 bộ siêu tham số đều có cùng accuracy thật là 0.80, và bạn đánh giá mỗi bộ trên 500 ví dụ validation. Mỗi accuracy validation là trung bình của 500 kết quả Bernoulli, nên độ lệch chuẩn của nó là

$$
\sqrt{\frac{p(1 - p)}{n}} = \sqrt{\frac{0.8 \times 0.2}{500}} = 0.018 .
$$

Giá trị lớn nhất trong 20 giá trị độc lập lấy từ một phân phối chuẩn, tính trung bình, nằm cao hơn giá trị trung bình khoảng $$1.87$$ độ lệch chuẩn. Vì vậy người thắng sẽ có accuracy validation khoảng $$0.80 + 1.87 \times 0.018 \approx 0.833$$, một mức cải thiện 3 điểm không hề có thật. Đây là "lời nguyền của người thắng" (winner's curse). (Các ứng viên thật được chấm trên cùng những ví dụ validation, nên sai số của chúng lên xuống cùng nhau và khoảng chênh nhỏ hơn so với các lần lấy độc lập. Hình 2b đo điều này.) Xét theo kỳ vọng, bất đẳng thức giống như với sai số huấn luyện vẫn đúng:

$$
\mathbb{E}\Big[\min_{m} \widehat{\text{err}}_{\text{val}}(m)\Big] \le \min_m \mathbb{E}\big[\widehat{\text{err}}_{\text{val}}(m)\big] .
$$

Giá trị nhỏ nhất của các ước lượng có nhiễu, tính trung bình, thấp hơn giá trị nhỏ nhất của các kỳ vọng của chúng. Khoảng chênh này tăng theo số ứng viên và giảm theo kích thước tập validation.

## Tập test cần lớn đến đâu {#how-big-the-test-set-must-be}

Cũng công thức đó cho ta kích thước tập test. Một bộ phân loại có accuracy thật 0.9, đo trên $$n$$ ví dụ test, có sai số chuẩn $$\sqrt{0.9 \times 0.1 / n}$$:

- $$n = 1{,}000$$: sai số chuẩn $$0.0095$$, nên khoảng tin cậy 95% vào khoảng $$\pm 1.9$$ điểm;
- $$n = 10{,}000$$: sai số chuẩn $$0.003$$, khoảng $$\pm 0.6$$ điểm.

Vậy nếu hai mô hình được đo trên hai mẫu khác nhau, mỗi mẫu một nghìn ví dụ, thì chênh lệch một điểm nằm gọn trong vùng nhiễu. Trên *cùng* một tập test, phép so sánh sắc nét hơn: những ví dụ mà cả hai mô hình cùng đúng hoặc cùng sai triệt tiêu nhau, và chỉ những ví dụ mà chúng bất đồng mới có ý nghĩa (xem [[Experiments and Statistics#McNemars test|kiểm định McNemar]]). Dù vậy, những mức cải thiện nửa điểm mà các bài báo tuyên bố trên các benchmark nhỏ vẫn thường nằm trong vùng nhiễu.

## Các cách chia thường gặp {#typical-splits}

Khi có nhiều dữ liệu, một lần chia ngẫu nhiên là đủ. Cách chia mặc định phổ biến là 80/10/10 (train/validation/test) hoặc 70/15/15. Tỉ lệ không quan trọng bằng kích thước tuyệt đối: tập validation và tập test cần đủ ví dụ để các sai số chuẩn ở trên đủ nhỏ, phần còn lại dành hết cho huấn luyện. Với một triệu ví dụ, mỗi tập validation và test 1% (10,000 ví dụ) là quá đủ, và dành 98% cho huấn luyện là chuyện bình thường trong deep learning, nơi huấn luyện tốn kém còn dữ liệu thì dồi dào.

Khi có ít dữ liệu, một cách chia cố định vừa lãng phí dữ liệu vừa nhiều nhiễu: một tập validation 20 điểm cho điểm số rất thô, và việc tình cờ giữ lại 20 điểm nào có thể làm thay đổi quyết định. Đó là lúc cross-validation (kiểm định chéo) xứng đáng với chi phí của nó.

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

Khi CV đã chọn xong siêu tham số, bạn **huấn luyện lại trên toàn bộ dữ liệu không thuộc tập test** với các thiết lập đó. $$k$$ mô hình huấn luyện bên trong vòng lặp chỉ là công cụ để chấm điểm.

**Chọn k.** Có hai thứ thay đổi theo $$k$$: mỗi mô hình của một fold được huấn luyện trên bao nhiêu dữ liệu, và bạn phải huấn luyện bao nhiêu mô hình.

- **$$k$$ nhỏ.** Mô hình của mỗi fold được huấn luyện trên một tỉ lệ $$(k-1)/k$$ của dữ liệu, chẳng hạn 80% khi $$k = 5$$. Nó kém hơn mô hình cuối cùng một chút, nên CV hơi bi quan, và càng bi quan khi $$k$$ nhỏ.
- **$$k = n$$.** Đây là cross-validation **leave-one-out** (LOOCV). Mỗi lần nó huấn luyện trên $$n - 1$$ điểm và gần như không chệch, nhưng tốn $$n$$ lần khớp.
- **$$k = 5$$ hoặc $$k = 10$$** là mức thỏa hiệp thường dùng giữa độ chệch và chi phí.

Người ta cũng hay nói rằng LOOCV có phương sai cao, vì $$n$$ tập huấn luyện của nó gần như giống hệt nhau nên các sai số tương quan với nhau. Điều đó có thể xảy ra khi mô hình được khớp không ổn định, nhưng không phải là quy luật chung: với bình phương tối thiểu, LOOCV không nhiễu hơn CV 5-fold (Zhang và Yang, 2015). Với các đa thức bậc 3 của phần sau, trên 3,000 tập dữ liệu mô phỏng, điểm số có độ lệch chuẩn khoảng 0.024 với LOOCV và 0.031 với CV 5-fold.

**Thanh sai số cho điểm số.** Độ lệch chuẩn của $$k$$ điểm số trên các fold, chia cho $$\sqrt{k}$$, cho một thanh sai số thô (thô vì các fold dùng chung dữ liệu huấn luyện). **Quy tắc một sai số chuẩn (one-standard-error rule)** dùng chính con số này: trong tất cả các mô hình có điểm CV cách điểm tốt nhất không quá một sai số chuẩn, hãy chọn mô hình đơn giản nhất.

k-fold **phân tầng (stratified)** giữ tỉ lệ các lớp như nhau trong mọi fold, điều này quan trọng khi có một lớp hiếm: với 2% mẫu dương và 50 ví dụ mỗi fold, một fold không phân tầng có thể chẳng có mẫu dương nào.

### Leave-one-out miễn phí trong linear regression {#leave-one-out-for-free-in-linear-regression}

Thông thường LOOCV tốn $$n$$ lần khớp. Với bình phương tối thiểu, một lần là đủ, vì sai số tại một điểm bị bỏ ra có thể tính được từ chính lần khớp có điểm đó.

Lấy mô hình đơn giản nhất, luôn dự đoán giá trị trung bình, và ba giá trị đích: 1, 2 và 6.

1. Trung bình của cả ba là 3, nên phần dư của điểm cuối là $$6 - 3 = 3$$.
2. Phần dư này quá nhỏ, vì chính điểm đó đã kéo trung bình về phía nó. Nó là một trong ba điểm, nên phần kéo của nó là $$1/3$$.
3. Bỏ điểm đó ra. Trung bình của 1 và 2 là 1.5, và sai số là $$6 - 1.5 = 4.5$$.
4. Chia phần dư ban đầu cho một trừ phần kéo sẽ cho đúng con số đó mà không cần khớp lại: $$3 / (1 - 1/3) = 4.5$$.

Cách này đúng với mọi phép khớp bình phương tối thiểu. Phần kéo của điểm $$i$$ lên dự đoán của chính nó gọi là **đòn bẩy (leverage)**, $$h_{ii}$$. Đó là phần tử đường chéo thứ $$i$$ của **ma trận mũ (hat matrix)** $$H = X (X^\top X)^{-1} X^\top$$, ma trận biến các giá trị đích thành các dự đoán, $$\hat y = H y$$ (mỗi hàng của $$X$$ là một ví dụ). Khi đó

$$
\mathrm{CV}_{(n)} = \frac{1}{n} \sum_{i=1}^{n} \left( \frac{y_i - \hat y_i}{1 - h_{ii}} \right)^2 .
$$

Phần dư khi khớp trên toàn bộ dữ liệu, $$y_i - \hat y_i$$, quá nhỏ vì chính điểm $$i$$ đã giúp khớp nó; chia cho $$1 - h_{ii}$$ sẽ phóng nó lên đúng bằng phần dư mà bạn sẽ có nếu bỏ điểm $$i$$ ra. Một điểm có đòn bẩy gần 1 (nằm xa các điểm khác, như điểm đầu mút với đa thức bậc cao) sẽ bị phóng phần dư lên rất nhiều, và đó là lý do các đường khớp bậc cao thường có điểm LOOCV kém. Cách tính tắt này cũng chính xác với ridge regression có hệ số phạt cố định, khi đó $$H = X (X^\top X + \lambda I)^{-1} X^\top$$, nhưng không phải phương pháp nào tuyến tính theo $$y$$ cũng dùng được cách này.

## Chọn bậc đa thức bằng CV 5-fold {#choosing-the-polynomial-degree-by-5-fold-cv}

Lấy lại thiết lập của bài [[Overfitting and Generalization]]: đầu vào $$x$$ phân phối đều trên $$[0, 1]$$, giá trị đích $$y = \sin(2\pi x) + \varepsilon$$ với nhiễu có độ lệch chuẩn 0.25 (nên MSE tốt nhất có thể là $$0.25^2 = 0.0625$$). Lấy $$n = 30$$ điểm huấn luyện và khớp các đa thức bậc 1 đến 9 bằng bình phương tối thiểu. Với mỗi bậc, tính MSE huấn luyện, MSE của CV 5-fold, và (vì ta biết hàm thật) MSE test thật của mô hình huấn luyện lại trên cả 30 điểm. Bảng sau lấy từ một tập dữ liệu như vậy (numpy, seed 4):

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

- **MSE huấn luyện** giảm sau mỗi lần tăng bậc, và tất yếu phải vậy, vì mỗi mô hình chứa mô hình trước nó. Theo cột này thì ta sẽ chọn bậc 9.
- **MSE CV** vẽ ra đường cong chữ U và thấp nhất ở bậc 3, đúng là điểm tối ưu theo test thật. Nó chọn đúng mô hình.
- **Các giá trị CV lên xuống thất thường.** Bậc 4, 5 và 6 lần lượt là 0.110, 0.091, 0.133, không đơn điệu. Với 6 điểm mỗi fold, điểm số của từng fold khá nhiễu. Lặp lại CV với vài cách chia fold ngẫu nhiên rồi lấy trung bình sẽ làm mượt điều này.
- **CV không phải ước lượng test cho người thắng.** Ở đây nó tình cờ khá gần (0.079 so với 0.069), nhưng nó được chọn ra như giá trị nhỏ nhất trong chín con số có nhiễu, nên tính trung bình thì nó lạc quan. Muốn báo cáo một con số, hãy dùng tập test.

Đa thức bậc 9 sau khi khớp có MSE huấn luyện là 0.033, thấp hơn của bậc 3 khoảng một phần ba, nhưng MSE test thật lại là 2.16, tệ hơn ba mươi lần. Gần như toàn bộ sai số đó đến từ mép trái: đầu vào huấn luyện nhỏ nhất là 0.08, và ở bên trái điểm đó, đa thức vọt lên tới 11.8 tại $$x = 0$$. CV hầu như không thấy điều này (0.194), vì không có điểm giữ lại nào nằm trong khoảng trống đó.

## Rò rỉ dữ liệu {#data-leakage}

Các đảm bảo ở trên dựa trên một giả định: các ví dụ validation và test là **mới**, được lấy theo đúng cách mà các đầu vào trong tương lai sẽ đến, và không có gì về chúng ảnh hưởng đến việc huấn luyện. **Rò rỉ dữ liệu (leakage)** là mọi vi phạm giả định đó, và nó tạo ra những điểm số đẹp quá mức rồi sụp đổ khi triển khai thật. Năm dạng thường gặp:

**Tiền xử lý được khớp trên toàn bộ dữ liệu.** Chuẩn hóa đặc trưng bằng trung bình và độ lệch chuẩn tính trên toàn bộ tập dữ liệu, chọn 100 đặc trưng tương quan mạnh nhất với nhãn, hay khớp [[Principal Component Analysis|PCA]] trước khi chia tập, đều để dữ liệu validation ảnh hưởng tới mô hình. Chọn đặc trưng là trường hợp tệ nhất: với 10,000 đặc trưng ngẫu nhiên và 50 mẫu, sẽ có vài đặc trưng tình cờ tương quan với nhãn, và chọn chúng trên toàn bộ dữ liệu sẽ cho accuracy CV cao trên dữ liệu thuần nhiễu. Cách sửa: mọi bước học bất cứ điều gì từ dữ liệu đều phải nằm *bên trong* vòng lặp CV và chỉ được khớp trên các fold huấn luyện (một "pipeline").

**Đặc trưng đã biết trước đáp án.** Một cột chỉ được điền sau khi kết quả xảy ra, hoặc vì kết quả đó, sẽ để lộ nhãn: số lần nhắc nợ khi dự đoán ai sẽ trả chậm, hay ngày đóng tài khoản khi dự đoán ai sẽ rời đi. Không cách chia tập nào phát hiện được điều này, vì cột đó cũng mang đúng thông tin ấy trong tập test. Với mỗi đặc trưng, hãy hỏi: vào lúc cần dự đoán, nó đã tồn tại với giá trị này chưa?

**Bản trùng lặp và gần trùng lặp.** Cùng một ảnh được lưu hai lần, cùng một câu xuất hiện trong hai văn bản, hay một câu hỏi test có sẵn trên web: nếu một bản nằm trong tập huấn luyện và bản kia nằm trong tập test, thì tập test đo khả năng học thuộc. Bạn cũng có thể tự tạo ra các bản sao: oversampling (lấy mẫu lặp lại) một lớp hiếm hay tăng cường dữ liệu (data augmentation) *trước* khi chia tập sẽ đặt các phiên bản của cùng một ví dụ vào cả hai phía, vì vậy hãy chia tập trước. Với các [[Language Models|mô hình ngôn ngữ]] huấn luyện trên văn bản quy mô web, đây là **benchmark contamination** (nhiễm bẩn benchmark), và loại bỏ trùng lặp giữa các tập đánh giá với kho dữ liệu huấn luyện là một phần của việc đánh giá trung thực.

**Thời gian.** Nếu dữ liệu có thứ tự thời gian (giá cả, hành vi người dùng, log cảm biến), một cách chia ngẫu nhiên sẽ cho mô hình huấn luyện trên tương lai để dự đoán quá khứ. Hãy chia theo thời gian: huấn luyện trên mọi thứ trước một mốc, validation trên giai đoạn sau mốc đó. Cross-validation khi đó có dạng **rolling origin** (gốc trượt): huấn luyện trên tháng 1 đến 6, validation trên tháng 7; huấn luyện trên tháng 1 đến 7, validation trên tháng 8; và cứ thế.

**Nhóm.** Nhiều tập dữ liệu có nhiều mẫu cho mỗi nguồn: nhiều bài đánh giá của một người dùng, nhiều câu nói của một người nói, nhiều khung hình từ một video, vài lần chụp cho mỗi bệnh nhân. Một cách chia ngẫu nhiên sẽ đặt các mẫu từ cùng một nguồn vào cả hai phía, và mô hình có thể đạt điểm cao bằng cách nhận ra nguồn (văn phong của một người dùng, giọng nói và micro của một người nói, cấu trúc cơ thể của một bệnh nhân) thay vì học nhiệm vụ thật. Hãy chia theo **nhóm**: mỗi bệnh nhân, người dùng hay nguồn phải nằm trọn trong một tập. Nếu mô hình sẽ được triển khai ở các địa điểm mới hoặc trên các thiết bị mới, hãy giữ lại trọn vẹn các địa điểm hoặc thiết bị. Nhóm cũng làm thay đổi thanh sai số: 5,000 câu nói của 50 người nói không phải là 5,000 ví dụ test độc lập, nên công thức trong phần [Tập test cần lớn đến đâu](#how-big-the-test-set-must-be) cho khoảng tin cậy quá hẹp. Thay vào đó, hãy lấy mẫu lại (resample) trọn từng người nói ([[Experiments and Statistics#Resampling groups|cluster bootstrap]]).

Câu hỏi chung cần đặt ra: *khi triển khai, điều gì sẽ thực sự mới?* Giai đoạn thời gian mới, người dùng mới, địa điểm mới. Cách chia tập phải làm cho đúng những thứ đó là mới.

Hình 2 đo ba hiệu ứng ở trên: độ nhiễu của điểm số trên dữ liệu giữ lại, lời nguyền của người thắng, và rò rỉ qua việc chọn đặc trưng.

<figure class="nb-fig">
<img src="/assets/img/notebook/train-validation-test-holdout.png" alt="Ba hình con. a: độ lệch chuẩn của accuracy đo được của một bộ phân loại chữ số theo số ví dụ giữ lại, từ 25 đến 800 trên trục log; các điểm đo giảm từ 0.067 xuống 0.008 và bám theo công thức nhị thức có hiệu chỉnh cho tập hữu hạn. b: độ lạc quan của người thắng, tức accuracy validation của mô hình được chọn trừ đi accuracy của nó trên các chữ số còn lại, theo số mô hình ứng viên từ 1 đến 40; với 100 ví dụ validation, nó tăng lên 5.5 điểm, với 400 ví dụ, nó chững lại quanh 1.5 điểm. c: histogram accuracy của cross-validation 5-fold trên 200 tập dữ liệu thuần nhiễu; khi chọn đặc trưng bên trong vòng lặp, accuracy tập trung quanh 0.51, khi chọn trên toàn bộ dữ liệu, mọi tập dữ liệu đều đạt 1.00." loading="lazy">
<figcaption>Hình 2. Dữ liệu giữ lại trong thực tế. (a) Điểm số trên dữ liệu giữ lại nhiễu đến mức nào: độ phân tán giảm theo 1/√n, đúng như công thức (nét đứt). (b) Lời nguyền của người thắng: càng chọn từ nhiều ứng viên, điểm validation của người thắng càng bị thổi phồng, tới 5.5 điểm khi có 40 ứng viên và 100 chữ số validation. (c) Rò rỉ trên dữ liệu thuần nhiễu: chọn đặc trưng trên toàn bộ dữ liệu cho điểm tuyệt đối, chọn bên trong từng fold cho câu trả lời trung thực là 0.51. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Optical Recognition of Handwritten Digits, Alpaydin and Kaynak (1998), UCI Machine Learning Repository, CC BY 4.0, đi kèm scikit-learn; hình con c là mô phỏng. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## CV lồng nhau và chọn mô hình ở quy mô lớn {#nested-cross-validation-and-model-selection-at-scale}

Khi dữ liệu quá ít để dành riêng một tập test, một vòng CV là chưa đủ. Nó chọn được siêu tham số, nhưng điểm số của ứng viên thắng khi đó quá lạc quan để báo cáo ([Lời nguyền của người thắng lớn đến đâu](#how-big-the-winners-curse-is)). **CV lồng nhau (nested CV)** dùng hai vòng lặp, vòng này nằm trong vòng kia:

1. Vòng k-fold bên ngoài giữ lại một fold làm fold test.
2. Một vòng CV bên trong, trên các fold còn lại, chọn siêu tham số.
3. Mô hình được chọn sẽ được chấm điểm trên fold bên ngoài, fold không tham gia gì vào việc chọn.
4. Lặp lại cho mọi fold bên ngoài rồi lấy trung bình các điểm số.

Trung bình của vòng ngoài là một ước lượng trung thực về toàn bộ quy trình "tinh chỉnh bằng CV, rồi khớp". Nó cho biết *quy trình* tổng quát hóa tốt đến đâu, và đó là con số bạn có thể báo cáo. Cái giá là rất nhiều lần khớp: 5 fold ngoài, 5 fold trong và 10 thiết lập đã cần $$5 \times 5 \times 10 = 250$$ lần khớp ở các vòng trong.

Trong deep learning, CV hiếm khi được dùng vì một lần huấn luyện có thể mất nhiều ngày. Cách làm thông thường là một tập validation cố định, dùng cho early stopping (epoch có loss validation thấp nhất cũng là một siêu tham số) và cho việc tìm siêu tham số, cùng một tập test hoặc benchmark công khai được động đến càng ít càng tốt. Các benchmark dùng chung có kiểu rò rỉ chậm của riêng chúng: khi cả một cộng đồng nghiên cứu tinh chỉnh trên cùng một tập test suốt nhiều năm, các con số được báo cáo có thể trôi dần lên do chọn lọc, tức lời nguyền của người thắng ở quy mô cộng đồng. Khi được đo trên hai benchmark nổi tiếng, hiệu ứng này nhỏ hơn người ta lo ngại: trên các tập test mới thu thập, accuracy giảm 3 đến 15 điểm với CIFAR-10 và 11 đến 14 điểm với ImageNet, nhưng mức cải thiện trên tập test cũ vẫn giữ được trên tập mới, và các tác giả cho rằng nguyên nhân là các ảnh mới hơi khó hơn, chứ không phải do tập test bị dùng lại (Recht et al., 2019). Các tập test mới, bảng xếp hạng có dữ liệu giữ kín, và [[Evaluation Metrics|thước đo]] mà bạn chọn đều giúp hạn chế điều này.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một bộ phân loại đạt accuracy 0.80 trên 400 ví dụ test. Sai số chuẩn là bao nhiêu, và một mô hình thứ hai đạt 0.82 trên cùng tập test đó có tốt hơn một cách thuyết phục không?</summary>

$$\sqrt{0.8 \times 0.2 / 400} = \sqrt{0.0004} = 0.02$$, nên khoảng tin cậy 95% vào khoảng $$\pm 0.04$$, tức 4 điểm. Chênh lệch 2 điểm nằm gọn trong mức nhiễu đó, nên chỉ riêng hai con số accuracy thì chưa kết luận được. Nhưng cả hai mô hình đều được chấm trên cùng 400 ví dụ, nên hãy nhìn vào những ví dụ mà chỉ một mô hình đúng: mô hình thứ hai dẫn trước 8 ví dụ. Nếu nó thắng 24 trên 40 ví dụ như vậy thì vẫn là nhiễu, $$(24 - 16)/\sqrt{40} = 1.26$$ độ lệch chuẩn. Nếu nó thắng 8 trên 8 thì thuyết phục, $$p = 2 \times 0.5^8 = 0.008$$ ([[Experiments and Statistics#McNemars test|kiểm định McNemar]]).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn đã thử 50 bộ siêu tham số và giữ bộ có điểm validation tốt nhất. Vì sao không thể báo cáo điểm validation đó như hiệu năng kỳ vọng của mô hình?</summary>

Người thắng được chọn một phần vì may mắn trên đúng những điểm validation đó, nên điểm của nó bị lệch theo hướng có lợi cho nó: với sai số, giá trị nhỏ nhất của các ước lượng có nhiễu, tính trung bình, thấp hơn giá trị nhỏ nhất của các kỳ vọng của chúng (xem [Lời nguyền của người thắng](#how-big-the-winners-curse-is)). Hãy báo cáo điểm trên một tập test không tham gia vào việc lựa chọn.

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

Không phải mô hình nào trong năm mô hình của các fold. Hãy huấn luyện lại với bộ siêu tham số đã chọn trên toàn bộ dữ liệu không thuộc tập test; các mô hình của từng fold chỉ là công cụ để chấm điểm, mỗi mô hình chỉ được huấn luyện trên 80% dữ liệu.

</details>

## Tìm hiểu thêm {#learn-more}

- [An Introduction to Statistical Learning](https://www.statlearning.com/), chương 5 "Resampling Methods" (tập validation, LOOCV, k-fold).
- [Deep Learning book](https://www.deeplearningbook.org/), chương 5, mục 5.3 "Hyperparameters and Validation Sets".
- [CS229 machine learning tips and tricks cheatsheet](https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-machine-learning-tips-and-tricks): chọn mô hình và cross-validation.
- Kapoor và Narayanan (2023), [Leakage and the Reproducibility Crisis in ML-based Science](https://arxiv.org/abs/2207.07048): tám kiểu rò rỉ dữ liệu tìm thấy trong các nghiên cứu đã công bố ở nhiều lĩnh vực, và một bản khai giúp loại trừ chúng.
- Zhang và Yang (2015), [Cross-validation for selecting a model selection procedure](https://doi.org/10.1016/j.jeconom.2015.02.006): mục 7 sửa những hiểu lầm phổ biến về CV, trong đó có phương sai của leave-one-out.
- Recht et al. (2019), [Do ImageNet Classifiers Generalize to ImageNet?](https://arxiv.org/abs/1902.10811): các tập test mới cho CIFAR-10 và ImageNet, và chúng nói gì về nhiều năm dùng lại tập test.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Dữ liệu giữ lại trong thực tế. Hình con a và b dùng 40 bộ phân loại thật: logistic regression trên 40 bộ ngẫu nhiên gồm 20 pixel của tập chữ số scikit-learn, mỗi bộ huấn luyện trên cùng 500 ảnh và chấm điểm trên 1,297 ảnh còn lại, với accuracy từ 0.711 đến 0.862.

(a) Điểm số trên dữ liệu giữ lại nhiễu đến mức nào. Lấy ngẫu nhiên n trong 1,297 chữ số, 4,000 lần, và đo accuracy của mô hình tốt nhất trên mỗi lần lấy. Độ lệch chuẩn của nó tuân theo √(p(1 − p)/n): 0.033 khi n = 100, so với 0.0345 theo công thức. Khi n lớn, các lần lấy trùng nhau nhiều trong tập hữu hạn nên chúng khớp nhau hơn (nét đứt: công thức khi không có hiệu chỉnh đó).

(b) Đo lời nguyền của người thắng. Chia 1,297 chữ số thành một tập validation và phần còn lại, chọn ứng viên có accuracy validation tốt nhất, rồi so accuracy đó với accuracy của người thắng trên phần còn lại. Với 100 chữ số validation, điểm của người thắng bị thổi phồng 1.6 điểm khi chọn từ 2 ứng viên, 4.0 điểm từ 10 và 5.5 điểm từ 40. Với 400 chữ số validation, độ lạc quan luôn dưới 1.6 điểm.

(c) Rò rỉ dữ liệu (mô phỏng). 200 tập dữ liệu, mỗi tập 50 mẫu với nhãn ngẫu nhiên và 10,000 đặc trưng nhiễu Gauss. Giữ lại 100 đặc trưng tương quan mạnh nhất với nhãn và chạy CV 5-fold cho logistic regression. Chọn đặc trưng trên toàn bộ dữ liệu cho accuracy CV bằng 1.00 trên mọi tập dữ liệu thuần nhiễu này; chọn bên trong từng fold huấn luyện cho câu trả lời trung thực, trung bình 0.51.

</div>
