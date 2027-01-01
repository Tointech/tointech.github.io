---
title: Entropy
updated: 2027-01-01
order: 1
tags: [information-theory]
---

> **Vì sao quan trọng?** Entropy đo mức độ bất định của một phân phối, tức là trung bình bạn sẽ bất ngờ đến đâu khi thấy kết quả. Nó được dùng trong hàm mất mát cross-entropy để huấn luyện các bộ phân loại và mô hình ngôn ngữ, trong độ lợi thông tin (information gain) để dựng decision tree (cây quyết định), và trong phần thưởng entropy (entropy bonus) giúp các policy trong reinforcement learning (học tăng cường) tiếp tục khám phá.

**Cần biết trước:** [[Random Variables and Distributions]] · [[Expectation and Variance]]<br>**Đọc tiếp:** [[Cross-Entropy and KL Divergence]] · [[Mutual Information]] · [[Decision Trees and Ensembles]] · [[Language Models]]
{: .nb-path}

## Đo độ bất ngờ bằng bit {#measuring-surprise-in-bits}

**Độ bất ngờ** (surprise) có thể đo được. Nếu một sự kiện chắc chắn xảy ra thì việc thấy nó chẳng cho bạn biết gì (độ bất ngờ bằng 0). Nếu nó có xác suất 1/2 thì thấy nó giống như biết được câu trả lời cho một câu hỏi có/không, tức là **1 bit**. Xác suất 1/4 giống như hai câu hỏi có/không, tức 2 bit. Tổng quát, một kết quả có xác suất $$p$$ mang độ bất ngờ $$-\log_2 p$$ bit.

**Entropy là độ bất ngờ trung bình.** Một đồng xu cân đối là khó đoán nhất có thể (1 bit mỗi lần tung). Một đồng xu ra mặt ngửa 90% số lần thì dễ đoán: bạn hiếm khi bất ngờ, nên entropy của nó thấp (0.47 bit). Một đồng xu hai mặt đều là ngửa có entropy bằng 0.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/entropy.svg" alt="" width="120" height="84">
<div markdown="1">

**Hai đồng xu.** Một đồng xu cân đối. Đồng xu kia ra mặt ngửa 90% số lần. Đồng xu thứ hai có thể gây bất ngờ lớn hơn: một lần ra sấp hiếm hoi. Vậy vì sao độ bất ngờ *trung bình* của nó lại thấp hơn?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="entropy" data-config='{"p":0.5}'></div>
<figcaption>Mỗi kết quả là một chiếc hộp: rộng bằng xác suất, cao bằng độ bất ngờ. Đường nét đứt màu xanh lá là độ bất ngờ trung bình, tức entropy, và dấu chấm cho thấy cùng con số đó trên đường cong. Bấm nút để làm lệch đồng xu.</figcaption>
</figure>

Bạn thấy gì?

- **Kết quả hiếm thì cao nhưng hẹp.** Khi mặt ngửa chiếm 99%, mặt sấp sẽ rất bất ngờ (6.64 bit), nhưng nó hầu như không bao giờ xảy ra.
- **Kết quả hay gặp thì rộng nhưng thấp.** Lại thấy mặt ngửa thì gần như chẳng biết thêm gì.
- **Trung bình cao nhất ở đồng xu cân đối**: 1 bit. Với 90% ngửa, nó là 0.47 bit, và 10% ngửa cũng cho đúng con số đó, vì chỉ có các xác suất là quan trọng.
- **Ở hai đầu nó giảm về 0.** Một kết quả chắc chắn thì không bao giờ gây bất ngờ.

Một cách hiểu khác: entropy là số câu hỏi có/không (số bit) trung bình tối thiểu cho mỗi kết quả, nếu bạn được phép mã hóa nhiều kết quả cùng lúc. Một lần tung riêng lẻ của đồng xu 90% vẫn cần một câu hỏi, nhưng một chuỗi dài các lần tung có thể mã hóa với khoảng 0.47 bit mỗi lần (xem [độ dài của mã tốt nhất](#entropy-is-the-length-of-the-best-code)).

## Vì sao độ bất ngờ là một logarit {#why-surprise-is-a-logarithm}

Vì sao lại là $$-\log p$$ mà không phải, chẳng hạn, $$1/p$$ hay $$1 - p$$? Hãy liệt kê những gì một thước đo độ bất ngờ $$s(p)$$ cần thỏa mãn:

1. Sự kiện chắc chắn thì không gây bất ngờ: $$s(1) = 0$$.
2. Sự kiện càng hiếm càng bất ngờ: $$s$$ giảm khi $$p$$ tăng.
3. **Độ bất ngờ của các sự kiện độc lập thì cộng lại.** Thấy một đồng xu cân đối ra mặt ngửa *và* một con xúc xắc cân đối ra mặt 6 có xác suất $$\tfrac12 \cdot \tfrac16$$, và độ bất ngờ của nó phải bằng tổng độ bất ngờ khi lần lượt thấy từng sự kiện: $$s(pq) = s(p) + s(q)$$.

Quy tắc 3 biến tích thành tổng, và đó chính là việc logarit làm. Thực ra, các hàm liên tục duy nhất có cả ba tính chất là $$s(p) = -c \log p$$ với một $$c > 0$$ nào đó, và chọn $$c$$ cũng chính là chọn cơ số của log, tức là chọn đơn vị. Với cơ số 2, đơn vị là **bit**, và cách hiểu "câu hỏi có/không" trở nên chính xác: nếu có 8 kết quả đồng khả năng thì mỗi kết quả có $$p = 1/8$$ và độ bất ngờ $$\log_2 8 = 3$$ bit, và đúng là 3 câu hỏi có/không (có nằm ở nửa đầu không? rồi ở phần tư nào? rồi là cái nào?) đủ để xác định câu trả lời.

## Entropy là độ bất ngờ trung bình {#entropy-is-the-average-surprise}

Với một biến ngẫu nhiên rời rạc có phân phối $$p$$, entropy là kỳ vọng của độ bất ngờ:

$$
H(p) = -\sum_x p(x) \log p(x) = \mathbb{E}_{x \sim p}\big[ -\log p(x) \big].
$$

- Với $$\log_2$$ thì đơn vị là **bit**; với log tự nhiên thì đơn vị là **nat** ($$1 \text{ bit} = \ln 2 \approx 0.693$$ nat). Code ML (các hàm loss của PyTorch) dùng nat; sách lý thuyết thông tin thường dùng bit. Chia số nat cho $$\ln 2$$ để ra số bit.

- Quy ước: $$0 \log 0 = 0$$ (kết quả không thể xảy ra thì không đóng góp gì; $$p \log p \to 0$$ khi $$p \to 0$$).
- $$H(p) \ge 0$$, và chỉ bằng 0 khi có một kết quả chắc chắn xảy ra. Lý do: mọi $$p(x) \le 1$$, nên mọi độ bất ngờ $$-\log p(x) \ge 0$$, và trung bình của các số không âm thì không âm.
- Với các biến độc lập, entropy cộng lại: $$H(X, Y) = H(X) + H(Y)$$. Lý do: $$-\log p(x)p(y) = -\log p(x) - \log p(y)$$; lấy kỳ vọng hai vế và dùng tính tuyến tính.

Entropy chỉ nhìn vào các xác suất, không quan tâm kết quả là gì: đổi tên các kết quả không làm nó thay đổi.

Với biến liên tục, đại lượng tương tự là entropy *vi phân* (differential entropy) $$h(p) = -\int p \log p\, dx$$. Nó không còn là số bit theo nghĩa ở trên: nó có thể âm, và thay đổi khi bạn đổi thang đo của $$x$$. Dù vậy nó vẫn hữu ích để so sánh, ví dụ [[Gaussian Distribution]] có entropy vi phân lớn nhất trong số mọi hàm mật độ cùng phương sai.

### Entropy của một lần tung đồng xu {#the-entropy-of-a-coin-flip}

Với một đồng xu có $$P(\text{heads}) = p$$, **entropy nhị phân** (binary entropy) là

$$
H(p) = -p \log_2 p - (1 - p) \log_2 (1 - p).
$$

Đây chính là đường cong ở bên phải của hình phía trên.

- **Đồng xu cân đối:** $$H = -\tfrac12 \log_2 \tfrac12 - \tfrac12 \log_2 \tfrac12 = \tfrac12 + \tfrac12 = 1$$ bit.
- **Đồng xu lệch, $$p = 0.9$$:** $$H = -0.9 \log_2 0.9 - 0.1 \log_2 0.1$$ $$\approx 0.9 \cdot 0.152 + 0.1 \cdot 3.322$$ $$\approx 0.137 + 0.332 = 0.469$$ bit.

### Phân phối đều là bất định nhất {#the-uniform-distribution-is-the-most-uncertain}

Với $$K$$ kết quả, $$H(p) \le \log K$$, và dấu bằng chỉ xảy ra với phân phối đều $$u(x) = 1/K$$. Nếu không biết điều gì khiến một kết quả dễ xảy ra hơn các kết quả khác, bạn bất định đến mức tối đa.

- **Xúc xắc cân đối:** $$H = \log_2 6 \approx 2.585$$ bit ($$= \ln 6 \approx 1.792$$ nat).
- **Đầu ra của một bộ phân loại** $$(0.7, 0.2, 0.1)$$ có entropy $$\approx 0.80$$ nat ($$1.16$$ bit), so với mức tối đa $$\ln 3 \approx 1.10$$ nat cho 3 lớp: khá tự tin, nhưng chưa chắc chắn.

<figure class="nb-fig">
<div class="nb-widget" data-widget="softmax" data-config='{"labels":["A","B","C"],"logits":[-0.357,-1.609,-2.303],"temperature":1}'></div>
<figcaption>Thử xem: các logit là log của đầu ra bộ phân loại ở trên, nên tại T = 1 các cột cho (0.7, 0.2, 0.1) với entropy khoảng 0.80 nat (1.16 bit). Tăng nhiệt độ (temperature) thì entropy tăng dần về mức tối đa ln 3 ≈ 1.10 nat (1.58 bit), tức phân phối đều; giảm về 0 thì entropy tụt về 0 vì một kết quả trở nên chắc chắn.</figcaption>
</figure>

**Vì sao không phân phối nào vượt được phân phối đều.** Phần này dùng KL divergence, được dạy trong bài tiếp theo, [[Cross-Entropy and KL Divergence]]. Nó đo một phân phối cách một phân phối khác bao xa: bằng 0 khi hai phân phối giống nhau và không bao giờ âm. Hãy đo xem $$p$$ cách phân phối đều $$u$$ bao xa, rồi tách log của tỉ số:

$$
0 \le \mathrm{KL}(p \,\Vert\, u) = \sum_x p(x) \log \frac{p(x)}{1/K} = \log K - H(p) .
$$

Vậy entropy của bất kỳ phân phối nào cũng thấp hơn $$\log K$$ đúng bằng KL divergence của nó so với phân phối đều. Với bộ phân loại ở trên, phần thiếu là $$1.10 - 0.80 = 0.30$$ nat.

## Entropy là độ dài của mã tốt nhất {#entropy-is-the-length-of-the-best-code}

**Ba chữ cái, hai ký hiệu.** Bạn phải gửi một danh sách dài gồm các chữ A, B, C mà chỉ dùng số 0 và 1. A chiếm một nửa, B và C mỗi chữ một phần tư. Ba chữ có nên dùng từ mã dài bằng nhau không?

Nếu các từ mã dài bằng nhau, mỗi chữ cần hai ký hiệu, chẳng hạn `00`, `01`, `10`. Như vậy tốn 2 bit cho mỗi chữ.

Dành từ mã ngắn cho chữ hay gặp thì rẻ hơn: A → `0`, B → `10`, C → `11`. Giờ một nửa số chữ tốn 1 bit và nửa còn lại tốn 2 bit:

| Chữ | Xác suất | Độ bất ngờ (bit) | Từ mã | Độ dài |
| --- | --- | --- | --- | --- |
| A | 1/2 | 1 | `0` | 1 |
| B | 1/4 | 2 | `10` | 2 |
| C | 1/4 | 2 | `11` | 2 |

Độ dài trung bình là $$0.5 \cdot 1 + 0.25 \cdot 2 + 0.25 \cdot 2 = 1.5$$ bit. Mỗi từ mã dài đúng bằng độ bất ngờ của chữ đó, nên entropy cũng là chính tổng này: $$H = 1.5$$ bit. Tính trung bình thì không mã nào làm tốt hơn được.

**Sao không dùng từ mã ngắn hơn nữa?** Với B → `1` và C → `01`, thông điệp `01` có thể là C, cũng có thể là A rồi đến B. Để tránh điều này, không từ mã nào được là phần đầu của từ mã khác. Khi đó một chuỗi từ mã có thể giải mã mà không cần dấu phân cách.

Với các mã tuân theo quy tắc này, **định lý mã hóa nguồn** (source coding theorem) của Shannon nói rằng:

- Không có mã nào như vậy có độ dài trung bình dưới $$H(p)$$ bit.
- Bạn có thể đạt độ dài trung bình cách nó không quá 1 bit (ví dụ với mã Huffman); nếu mã hóa cả những khối dài gồm nhiều kết quả cùng lúc thì số bit trên mỗi ký hiệu tiến sát tùy ý tới mức đó.

Vậy entropy là độ dài trung bình của bộ mã tốt nhất có thể. Đây cũng là ý nghĩa của cách hiểu "số câu hỏi có/không trung bình": mỗi số 0 hoặc 1 trong từ mã trả lời một câu hỏi.

Từ mã lý tưởng cho $$x$$ có độ dài $$-\log_2 p(x)$$: kết quả hay gặp được mã ngắn, kết quả hiếm được mã dài.

**Bộ mã thiết kế cho phân phối sai.** Nếu bạn thiết kế mã theo một phân phối *sai* $$q$$ thì kết quả $$x$$ lại tốn $$-\log_2 q(x)$$ bit. Trung bình của chi phí đó là cross-entropy, và phần tốn thêm là KL divergence; cả hai là chủ đề của bài [[Cross-Entropy and KL Divergence]]. Đây cũng là lý do một mô hình ngôn ngữ tốt cũng là một bộ nén tốt: loss của nó tính bằng bit trên mỗi token chính là độ dài của mã mà nó sẽ gán cho văn bản.

## Entropy đồng thời và entropy có điều kiện {#joint-and-conditional-entropy}

**Một trò chơi nhỏ.** Tung một đồng xu cân đối và gọi kết quả là $$X$$. Nếu ra ngửa, tung đồng xu cân đối thứ hai và lấy $$Y$$ là kết quả của nó. Nếu ra sấp, bỏ qua lần tung thứ hai và cho $$Y$$ là ngửa. Bạn được cho biết $$X$$. Bạn còn bất định bao nhiêu về $$Y$$?

- Nếu $$X$$ là ngửa, $$Y$$ là một đồng xu cân đối: 1 bit.
- Nếu $$X$$ là sấp, $$Y$$ đã chắc chắn: 0 bit.

Mỗi trường hợp xảy ra một nửa số lần, nên trung bình còn lại $$0.5 \cdot 1 + 0.5 \cdot 0 = 0.5$$ bit. Trung bình này là **entropy có điều kiện** (conditional entropy): độ bất định còn lại trong $$Y$$ khi bạn đã biết $$X$$, lấy trung bình theo các giá trị của $$X$$:

$$
H(Y \mid X) = \sum_x p(x)\, H(Y \mid X = x) = \mathbb{E}\big[-\log p(Y \mid X)\big] .
$$

**Entropy đồng thời** (joint entropy) $$H(X, Y)$$ đơn giản là entropy của cặp biến. Trong trò chơi, cặp này có ba kết quả có thể xảy ra, với xác suất $$(\tfrac14, \tfrac14, \tfrac12)$$, nên $$H(X, Y) = 1.5$$ bit. Đó là 1 bit của đồng xu thứ nhất cộng với 0.5 bit còn lại trong $$Y$$. Điều này luôn đúng, và được gọi là **quy tắc chuỗi cho entropy** (chain rule):

$$
H(X, Y) = H(X) + H(Y \mid X) .
$$

"Độ bất định của cả hai = độ bất định của biến thứ nhất + phần còn lại của biến thứ hai." Lý do là quy tắc nhân $$p(x, y) = p(x)\, p(y \mid x)$$ trong [[Random Variables and Distributions]]. Khi đặt trong log, nó trở thành một tổng, $$-\log p(x, y) = -\log p(x) - \log p(y \mid x)$$, và lấy kỳ vọng hai vế ta được quy tắc chuỗi.

Tính trung bình, biết $$X$$ không bao giờ làm tăng độ bất định về $$Y$$: $$H(Y \mid X) \le H(Y)$$, và dấu bằng chỉ xảy ra khi chúng độc lập. Trong trò chơi, $$Y$$ là ngửa với xác suất $$0.75$$, nên $$H(Y) \approx 0.811$$ bit khi bạn chưa biết $$X$$, và còn $$0.5$$ khi đã biết.

Khoảng chênh $$H(Y) - H(Y \mid X)$$, ở đây là $$0.311$$ bit, là **độ lợi thông tin** (information gain). [[Decision Trees and Ensembles|Decision tree]] chọn cách tách nút sao cho nó lớn nhất, và bài [[Mutual Information]] nghiên cứu riêng đại lượng này.

Chẳng hạn, nhìn xem người ta có mang ô hay không đã xóa đi khoảng 40% độ bất định về thời tiết.

<details class="nb-more" markdown="1">
<summary markdown="span">Thử tính: con số 40% này từ đâu ra?</summary>

Ví dụ cụ thể: lấy bảng phân phối đồng thời của thời tiết $$W$$ và chiếc ô $$U$$ trong [[Random Variables and Distributions]]: $$P(\text{rain}) = 0.30$$, $$P(\text{umbrella}) = 0.31$$, $$P(\text{rain} \mid \text{umbrella}) = 0.24/0.31 \approx 0.774$$, $$P(\text{rain} \mid \text{no umbrella}) = 0.06/0.69 \approx 0.087$$. Tính bằng bit:

1. Trước khi nhìn xem có ô hay không: $$H(W) = H_2(0.30) \approx 0.881$$ bit, trong đó $$H_2$$ là entropy nhị phân ở trên.
2. Thấy có ô: còn lại $$H_2(0.774) \approx 0.771$$ bit. Thấy không có ô: còn lại $$H_2(0.087) \approx 0.426$$ bit.
3. Trung bình: $$H(W \mid U) = 0.31 \cdot 0.771 + 0.69 \cdot 0.426 \approx 0.533$$ bit.
4. Độ lợi thông tin: $$0.881 - 0.533 \approx 0.348$$ bit. Chiếc ô xóa đi khoảng 40% độ bất định về thời tiết.
5. Kiểm tra bằng quy tắc chuỗi: $$H(U) = H_2(0.31) \approx 0.893$$, và $$H(U) + H(W \mid U) \approx 1.426$$ bit, đúng bằng entropy của bốn ô đồng thời $$(0.24, 0.06, 0.07, 0.63)$$.

</details>

Hình 1 đo các ý tưởng của bài này trên văn bản thật: entropy của các chữ cái tiếng Anh, một bộ mã dựng cho chúng, và việc biết các chữ cái đứng trước làm giảm độ bất định đến đâu.

<figure class="nb-fig">
<img src="/assets/img/notebook/entropy-shakespeare-letters.png" alt="Ba ô hình. a: biểu đồ cột xác suất của 27 ký hiệu (dấu cách và a đến z) trong văn bản Shakespeare, đã sắp xếp: dấu cách khoảng 0.20, e khoảng 0.095, rồi t, o, a giảm dần đến j, q, x, z gần bằng 0, với một đường nét đứt ở mức đều 1/27; chữ ghi H = 4.08 bit so với 4.75 của phân phối đều. b: biểu đồ điểm độ dài từ mã Huffman của mỗi ký hiệu theo độ bất ngờ −log₂ p của nó, nằm sát đường chéo: dấu cách 2 bit, e 4 bit, j, q, x, z 10 bit; độ dài trung bình 4.13 bit so với entropy 4.08. c: số bit trên mỗi ký tự theo số ký tự đứng trước k từ 0 đến 6; entropy có điều kiện tính trên chính dữ liệu giảm đều từ 4.08 xuống 1.27, còn cross-entropy trên phần dữ liệu giữ lại giảm xuống 2.20 tại k = 4 rồi tăng trở lại." loading="lazy">
<figcaption>Hình 1. Các chữ cái trong 1.06 triệu ký tự Shakespeare. (a) Một số chữ hay gặp hơn hẳn các chữ khác, nên entropy là 4.08 bit, thấp hơn mức 4.75 của 27 ký hiệu đồng khả năng. (b) Bộ mã dựng riêng cho các chữ này gán cho mỗi chữ một từ mã dài xấp xỉ độ bất ngờ của nó. (c) Biết càng nhiều chữ đứng trước thì càng bớt bất định về chữ tiếp theo; đường cam, phép thử trung thực trên văn bản chưa từng thấy, ngừng cải thiện sau bốn chữ. <a href="#figure-1-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: các vở kịch của Shakespeare (phạm vi công cộng), theo bản tổng hợp tiny-shakespeare của Karpathy (char-rnn, giấy phép MIT). Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Entropy trong ML {#entropy-across-ml}

- [[Cross-Entropy and KL Divergence]]: cross-entropy là độ bất ngờ trung bình khi bạn *kỳ vọng* một phân phối nhưng dữ liệu lại đến từ một phân phối khác; entropy là cận dưới của nó.
- [[Decision Trees and Ensembles]]: mỗi lần tách nút được chọn để độ lợi thông tin lớn nhất, tức mức giảm entropy của nhãn sau khi tách.
- [[Language Models]]: loss trên mỗi token được đo bằng nat (hoặc bit); khi loss tính bằng nat, perplexity $$= e^{\text{loss}}$$ là "số lựa chọn hiệu dụng" cho mỗi token.
- [[Policy Gradients]] thường cộng thêm một phần thưởng entropy để policy không trở nên tất định quá sớm.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tính entropy theo bit của $$(\tfrac12, \tfrac18, \tfrac18, \tfrac18, \tfrac18)$$, và đưa ra một bộ mã tiền tố đạt đúng mức đó.</summary>

$$H = \tfrac12 \cdot 1 + 4 \cdot \tfrac18 \cdot 3 = 0.5 + 1.5 = 2$$ bit. Cho mỗi kết quả một từ mã dài đúng bằng độ bất ngờ của nó: `0` cho kết quả đầu, và `100`, `101`, `110`, `111` cho các kết quả còn lại. Độ dài trung bình là $$0.5 \cdot 1 + 0.5 \cdot 3 = 2$$ bit, nên không bộ mã nào làm tốt hơn được.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao độ bất ngờ được đo bằng $$-\log p$$ mà không phải, chẳng hạn, $$1 - p$$?</summary>

Độ bất ngờ của các sự kiện độc lập phải cộng được với nhau: thấy hai kết quả độc lập, với xác suất chung $$pq$$, phải bất ngờ đúng bằng thấy kết quả này rồi đến kết quả kia. Chỉ có logarit biến tích thành tổng, $$-\log(pq) = -\log p - \log q$$; với $$1 - p$$ thì các độ bất ngờ không cộng lại như vậy (xem [Vì sao độ bất ngờ là một logarit](#why-surprise-is-a-logarithm)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Tung một đồng xu cân đối và gieo một con xúc xắc bốn mặt cân đối: entropy của cả hai là bao nhiêu, và kiểm tra lại theo cách thứ hai thế nào?</summary>

Hai việc này độc lập nên entropy cộng lại: $$1 + 2 = 3$$ bit. Kiểm tra: cặp kết quả có $$2 \times 4 = 8$$ khả năng đồng xác suất, và $$\log_2 8 = 3$$ bit.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Tính trung bình, biết $$X$$ không bao giờ làm tăng độ bất định về $$Y$$. Vậy một quan sát cụ thể $$X = x$$ có thể khiến bạn bất định về $$Y$$ hơn trước không?</summary>

Có thể; chỉ giá trị trung bình $$H(Y \mid X)$$ mới chắc chắn không vượt quá $$H(Y)$$. Nếu 10% số ngày có mưa thì $$H(Y) = H_2(0.1) \approx 0.47$$ bit, nhưng nếu trời tối sầm làm khả năng mưa lên 50% thì $$H(Y \mid X = \text{dark}) = 1$$ bit. Các giá trị khác của $$X$$ phải bù lại phần đó.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình ngôn ngữ có loss trên tập validation là 2.0 nat mỗi token. Con số này tương đương với việc chọn đều trong bao nhiêu khả năng cho mỗi token?</summary>

Perplexity là $$e^{2.0} \approx 7.4$$: trung bình, mô hình bất định như thể đang chọn đều trong khoảng 7 token. Tính theo bit, cùng loss đó là $$2.0/\ln 2 \approx 2.9$$ bit mỗi token.

</details>

## Tìm hiểu thêm {#learn-more}

- [Deep Learning book](https://www.deeplearningbook.org/): chương 3, mục 3.13 (Information Theory) — lượng thông tin riêng (self-information), entropy Shannon, KL divergence.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): quyển 1, chương 6 (Information theory), mục về entropy.
- [Deep Learning: Foundations and Concepts (Bishop & Bishop)](https://www.bishopbook.com/): chương 2 (Probabilities), mục về lý thuyết thông tin.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Hình 1: toàn bộ số đo.** Thống kê chữ cái của 1.06 triệu ký tự Shakespeare, đã chuyển về chữ thường, mỗi đoạn ký tự không phải chữ cái được gộp thành một dấu cách (27 ký hiệu).

(a) Dấu cách (0.197) và e (0.095) chiếm ưu thế, còn z chỉ xuất hiện 5 lần trong 10,000 ký tự. Entropy là 4.08 bit, thấp hơn 0.67 bit so với mức tối đa của phân phối đều log₂ 27 = 4.75.

(b) Một mã Huffman dựng từ các tần suất này gán cho mỗi ký hiệu một từ mã dài xấp xỉ độ bất ngờ của nó: 2 bit cho dấu cách, 4 cho e, 10 cho z. Độ dài trung bình của nó, 4.13 bit, chỉ cách entropy 0.05 bit, đúng như định lý mã hóa nguồn cho phép.

(c) Entropy có điều kiện của ký tự tiếp theo khi biết k ký tự trước đó. Đếm trên toàn bộ văn bản (xanh dương), nó giảm từ 4.08 bit xuống 1.27 tại k = 6: biết thêm thì không bao giờ làm tăng độ bất định. Một phần của mức giảm đó là do học thuộc, vì các ngữ cảnh dài chỉ xuất hiện vài lần. Cách đo trung thực hơn (cam) dựng mô hình trên 90% đầu và đo cross-entropy trên 10% cuối (làm trơn bằng cách cộng 0.05). Nó thấp nhất tại k = 4, 2.20 bit mỗi ký tự, và tăng lên với các ngữ cảnh dài hơn vốn hiếm khi hoặc chưa từng xuất hiện.

</div>
