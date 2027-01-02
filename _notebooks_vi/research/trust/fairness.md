---
title: Fairness in Machine Learning
subtitle: "Công bằng trong học máy"
updated: 2027-01-02
subcategory: trust
order: 3
tags: [data-reliability, fairness, ethics]
aliases: [Fairness, Algorithmic Bias, Equalized Odds]
---
> **Vì sao quan trọng?** Một mô hình có điểm trung bình đẹp vẫn có thể chạy tốt với đa số và rất tệ với một số người. Khi nó góp phần quyết định ai được vay tiền, được phỏng vấn hay được chăm sóc y tế, sai sót của nó rơi vào những nhóm người có thật. Bài này nói về việc các chênh lệch đó đến từ đâu, đo chúng thế nào, vì sao những định nghĩa hợp lý về "công bằng" lại mâu thuẫn nhau, và các cách sửa quen thuộc thật sự làm được gì.

**Cần biết trước:** [[Evaluation Metrics]] · [[Data Quality]] · [[Bayes' Theorem]]<br>**Đọc tiếp:** [[Privacy in Machine Learning]] · [[Causal Inference]]
{: .nb-path}

## Sự bất công đến từ đâu {#where-unfairness-comes-from}

Không cần ai cố ý. Có ba con đường thường gặp, và mỗi con đường cần một cách sửa khác nhau.

**Một số người vắng mặt trong dữ liệu.** Một đợt kiểm tra năm 2018 đã thử ba hệ thống thương mại đoán giới tính từ ảnh khuôn mặt (Buolamwini and Gebru, 2018). Tính chung, một trong ba hệ thống sai 12.1% số khuôn mặt. Con số trung bình đó che mất điều này:

| | Da sáng | Da sẫm |
|---|---|---|
| Nam | sai 0.3% | sai 12.0% |
| Nữ | sai 7.1% | sai 34.7% |

Cũng trong bài báo này, hai tập dữ liệu khuôn mặt công khai thời đó có tới 79.6% và 86.2% là người da sáng. Nếu chỉ nhìn từng thuộc tính một, ta cũng không thấy hết mức độ nghiêm trọng. Hệ thống sai 22.4% số khuôn mặt da sẫm và 20.3% số khuôn mặt nữ, nhưng sai tới 34.7%, tức hơn một phần ba, số khuôn mặt nữ da sẫm. Những nhóm tạo bởi hai thuộc tính cùng lúc gọi là **các nhóm giao nhau (intersection)**, và phải được kiểm tra riêng.

**Nhãn đo sai thứ cần đo.** Nhiều bệnh viện ở Mỹ dùng một thuật toán để chọn bệnh nhân cần được hỗ trợ thêm. Nó cho mỗi bệnh nhân một điểm rủi ro, và ai có điểm cao nhất thì được hỗ trợ. Điểm này dự đoán *chi phí* y tế, coi đó là đại diện cho *nhu cầu* sức khỏe. Nhưng với cùng nhu cầu, người ta chi ít tiền hơn cho bệnh nhân da đen so với bệnh nhân da trắng, vì họ khó tiếp cận dịch vụ y tế hơn. Vì thế, ở cùng một điểm rủi ro, bệnh nhân da đen ốm nặng hơn đáng kể. Nếu sửa chênh lệch này, tỉ lệ của họ trong số người được hỗ trợ sẽ tăng từ 17.7% lên 46.5% (Obermeyer et al., 2019). Thuật toán dự đoán tốt mục tiêu của nó. Chính mục tiêu mới sai, và thêm dữ liệu với cùng loại nhãn đó cũng không giúp được gì.

**Quyết định trong quá khứ quyết định bạn nhìn thấy gì.** Ngân hàng chỉ biết một khoản vay có được trả hay không nếu đã cho vay. Nếu trước đây họ từ chối nhầm một kiểu khách hàng nào đó, dữ liệu không hề có dấu vết của sai lầm ấy, và mô hình học từ dữ liệu này sẽ lặp lại nó.

## Ba nghĩa của chữ "công bằng" {#three-meanings-of-fair}

Gọi $$A$$ là nhóm của một người, $$Y$$ là kết cục thật (1 hoặc 0) và $$\hat Y$$ là quyết định của mô hình (1 hoặc 0, có hoặc không). Với một khoản vay, $$Y = 1$$ nghĩa là người đó sẽ trả được nợ và $$\hat Y = 1$$ nghĩa là khoản vay được duyệt. Dấu gạch đứng trong $$P(\cdot \mid \cdot)$$ nghĩa là "trong số": $$P(\hat Y = 1 \mid A)$$ là tỉ lệ quyết định "có" trong số những người thuộc nhóm $$A$$. Phần lớn định nghĩa công bằng theo nhóm yêu cầu một trong ba đại lượng sau bằng nhau giữa các nhóm:

| Tiêu chí | Cái gì phải bằng nhau | Nói bằng lời |
|---|---|---|
| **Demographic parity** | $$P(\hat Y = 1 \mid A)$$ | Nhóm nào cũng được chọn với tỉ lệ như nhau |
| **Equalized odds** | $$P(\hat Y = 1 \mid Y, A)$$ | Nhóm nào cũng có cùng tỉ lệ dương tính thật và dương tính giả |
| **Predictive parity** | $$P(Y = 1 \mid \hat Y = 1, A)$$ | Quyết định "có" đúng với tỉ lệ như nhau ở mọi nhóm |

**Tỉ lệ dương tính thật** là tỉ lệ quyết định "có" trong số những người có $$Y = 1$$, chẳng hạn khoản vay được duyệt trong số những người sẽ trả được nợ. **Tỉ lệ dương tính giả** là tỉ lệ quyết định "có" trong số những người có $$Y = 0$$, tức những người sẽ không trả được.

Mỗi tiêu chí nói thay cho một người khác nhau. Equalized odds nói thay người bị đánh giá: "Tôi sẽ trả được nợ; vậy cơ hội được duyệt của tôi có bằng người khác không?" Predictive parity nói thay người dùng quyết định đó: "khi mô hình bảo có, tôi có thể tin nó như nhau với mọi người không?" Demographic parity chỉ nhìn xem mỗi nhóm có bao nhiêu người được trả lời "có", và hoàn toàn không dùng đến $$Y$$. Điều này có ích khi bạn không tin nhãn. Khi bạn tin nhãn thì đó là điểm yếu: ngân hàng có thể duyệt cho 30% người có khả năng trả nợ cao nhất ở nhóm này và 30% ngẫu nhiên ở nhóm kia. Hai nhóm khi đó được chọn với tỉ lệ như nhau, và tiêu chí vẫn được thỏa mãn.

### Tranh cãi về COMPAS {#the-compas-dispute}

COMPAS là một điểm số từ 1 đến 10, được dùng ở một số tòa án Mỹ để ước lượng khả năng bị cáo phạm tội mới. Năm 2016, tòa soạn ProPublica so sánh điểm số ở một quận của bang Florida với các lần bị bắt mới trong hai năm sau đó, và công bố số liệu đếm được. Ở đây "bị gắn cờ" nghĩa là có điểm trung bình hoặc cao:

| | Bị cáo da đen | Bị cáo da trắng |
|---|---|---|
| Bị bắt lại, có bị gắn cờ | 1,369 trên 1,901 | 505 trên 966 |
| Không bị bắt lại, có bị gắn cờ | 805 trên 1,795 | 349 trên 1,488 |
| **Tỉ lệ dương tính giả** (bị gắn cờ, không bị bắt lại) | 44.8% | 23.5% |
| **Tỉ lệ âm tính giả** (không bị gắn cờ, bị bắt lại) | 28.0% | 47.7% |
| **Precision, PPV** (trong số bị gắn cờ, tỉ lệ bị bắt lại) | 63.0% | 59.1% |

Ba hàng cuối suy ra từ hai hàng đầu. Với bị cáo da đen, $$805 / 1795 = 44.8\%$$ số người không bị bắt lại đã bị gắn cờ. Trong 1,901 người bị bắt lại, $$1901 - 1369 = 532$$ người không bị gắn cờ, tức 28.0%. Và tổng cộng có $$1369 + 805 = 2174$$ người bị gắn cờ, trong đó $$1369 / 2174 = 63.0\%$$ bị bắt lại.

ProPublica kết luận điểm số này thiên lệch. Trong số những người *không* bị bắt lại, bị cáo da đen bị gắn cờ nhiều gần gấp đôi. Phía bên kia, gồm cả công ty làm ra điểm số, đáp rằng một lần gắn cờ có ý nghĩa gần như nhau ở cả hai nhóm: 63% so với 59%. Cả hai câu đều đúng, và đều đọc được từ Hình 1.

<figure class="nb-fig">
<svg viewBox="0 0 520 285" width="520" role="img" aria-label="Biểu đồ cột về lỗi của COMPAS. Tỉ lệ dương tính giả là 45 phần trăm với bị cáo da đen và 23 phần trăm với bị cáo da trắng, tỉ lệ âm tính giả là 28 và 48 phần trăm, precision là 63 và 59 phần trăm">
<line class="ax" x1="50" y1="220" x2="500" y2="220"/>
<text class="ts" text-anchor="end" x="44" y="224">0%</text>
<line class="grid" x1="50" y1="120" x2="500" y2="120"/>
<text class="ts" text-anchor="end" x="44" y="124">40%</text>
<line class="grid" x1="50" y1="20" x2="500" y2="20"/>
<text class="ts" text-anchor="end" x="44" y="24">80%</text>
<rect class="f1" x="80" y="108" width="42" height="112" rx="2"/>
<text class="ts tc" x="101" y="102">45%</text>
<rect class="f2" x="126" y="161" width="42" height="59" rx="2"/>
<text class="ts tc" x="147" y="155">23%</text>
<text class="t tc" x="124" y="240">dương tính giả</text>
<rect class="f1" x="230" y="150" width="42" height="70" rx="2"/>
<text class="ts tc" x="251" y="144">28%</text>
<rect class="f2" x="276" y="101" width="42" height="119" rx="2"/>
<text class="ts tc" x="297" y="95">48%</text>
<text class="t tc" x="274" y="240">âm tính giả</text>
<rect class="f1" x="380" y="63" width="42" height="157" rx="2"/>
<text class="ts tc" x="401" y="57">63%</text>
<rect class="f2" x="426" y="72" width="42" height="148" rx="2"/>
<text class="ts tc" x="447" y="66">59%</text>
<text class="t tc" x="424" y="240">precision (PPV)</text>
<rect class="f1" x="140" y="262" width="12" height="12"/>
<text class="ts" x="157" y="272">Bị cáo da đen</text>
<rect class="f2" x="290" y="262" width="12" height="12"/>
<text class="ts" x="307" y="272">Bị cáo da trắng</text>
</svg>
<figcaption>Hình 1. Cùng một bộ điểm COMPAS, đánh giá theo hai cách (tính toán). Tỉ lệ lỗi ở bên trái khác nhau rõ rệt giữa hai nhóm; precision ở bên phải thì gần bằng nhau.
<span class="nb-credit">Dữ liệu: ProPublica (2016), <a href="https://www.propublica.org/article/how-we-analyzed-the-compas-recidivism-algorithm">How We Analyzed the COMPAS Recidivism Algorithm</a>. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Vì sao không thể có tất cả {#why-you-cannot-have-everything}

Liệu một điểm số tốt hơn có làm hài lòng cả hai bên? Nói chung là không. Một ví dụ với 200 người cho thấy lý do.

Lấy hai nhóm, mỗi nhóm 100 người. Ở nhóm A, 60 người có $$Y = 1$$; ở nhóm B chỉ có 20 người. Tỉ lệ này gọi là **tỉ lệ nền (base rate)**. Giả sử một mô hình tốt như nhau với cả hai nhóm theo hai thước đo: nó tìm ra 75% số người có $$Y = 1$$ (tỉ lệ dương tính thật, TPR), và 75% quyết định dương tính của nó là đúng (precision, PPV). Ta đếm số người:

| | Nhóm A | Nhóm B |
|---|---|---|
| Người có $$Y = 1$$ | 60 | 20 |
| Dương tính thật: 75% số đó | 45 | 15 |
| Dương tính giả: cứ ba ca thật có một ca giả | 15 | 5 |
| Người có $$Y = 0$$ | 40 | 80 |
| **Tỉ lệ dương tính giả** (FPR) | 15 trên 40 = 37.5% | 5 trên 80 = 6.25% |

Hàng thứ ba suy ra từ precision: nếu 75% quyết định dương tính là đúng, thì cứ ba quyết định đúng có một quyết định sai, nên $$45 / 3 = 15$$ và $$15 / 3 = 5$$. Nhóm A có nhiều ca dương tính thật hơn nên cũng có nhiều ca giả hơn, mà lại có ít người $$Y = 0$$ hơn để chia các ca giả đó. Tỉ lệ dương tính giả của nhóm A cao gấp sáu lần, dù mô hình có precision như nhau ở hai nhóm và tìm ra cùng một tỉ lệ người ở mỗi nhóm.

Cách đếm này dùng được với mọi con số. Gọi $$\pi$$ là tỉ lệ nền, và xét một nhóm có $$N$$ người.

- Dương tính thật: có $$\pi N$$ người có $$Y = 1$$, và mô hình tìm ra một tỉ lệ TPR trong số đó, tức $$\mathrm{TPR} \cdot \pi N$$ người.
- Dương tính giả: cứ mỗi ca dương tính thật thì có $$(1 - \mathrm{PPV})/\mathrm{PPV}$$ ca, trong ví dụ là $$0.25/0.75 = 1/3$$.
- Người có $$Y = 0$$: $$(1 - \pi) N$$.

Chia số ca dương tính giả cho số người có $$Y = 0$$. Cỡ nhóm $$N$$ triệt tiêu, và ta được

$$
\mathrm{FPR} = \frac{\pi}{1 - \pi} \cdot \frac{1 - \mathrm{PPV}}{\mathrm{PPV}} \cdot \mathrm{TPR} .
$$

Với nhóm A, công thức cho $$\frac{0.6}{0.4} \cdot \frac{1}{3} \cdot 0.75 = 0.375$$, đúng bằng 37.5% trong bảng. Công thức này đúng với mọi nhóm và mọi bộ phân loại (Chouldechova, 2017). Nếu hai nhóm có cùng PPV và cùng TPR nhưng tỉ lệ nền khác nhau, thì chỉ thừa số đầu tiên khác, và vì thế tỉ lệ dương tính giả khác nhau.

Giờ hãy xét trường hợp thật. Trong dữ liệu của ProPublica, $$1901 / (1901 + 1795) = 51.4\%$$ bị cáo da đen và $$966 / (966 + 1488) = 39.4\%$$ bị cáo da trắng bị bắt lại. Vậy $$\pi/(1-\pi)$$ là $$1901 / 1795 = 1.059$$ ở nhóm thứ nhất và $$966 / 1488 = 0.649$$ ở nhóm thứ hai. Giả sử có người làm ra một điểm số mới có *cùng* precision và *cùng* tỉ lệ dương tính thật ở cả hai nhóm, bằng các giá trị hiện nay của bị cáo da đen. Precision là 63.0%, tức cứ mỗi ca dương tính thật có $$805 / 1369 = 0.588$$ ca dương tính giả. Tỉ lệ dương tính thật là $$1369 / 1901 = 72.0\%$$. Khi đó công thức buộc

$$
\mathrm{FPR}_{\text{Black}} = 1.059 \times 0.588 \times 0.720 \approx 0.448, \qquad
\mathrm{FPR}_{\text{White}} = 0.649 \times 0.588 \times 0.720 \approx 0.275 .
$$

Hai tỉ lệ dương tính giả bắt buộc phải khác nhau. Kleinberg et al. (2016) chứng minh một kết quả tương tự cho điểm số thay vì quyết định có/không. Chỉ có hai lối thoát: tỉ lệ nền bằng nhau, hoặc một mô hình hoàn hảo, không có ca dương tính giả nào ở bất cứ nhóm nào.

Từ đây rút ra hai bài học. Thứ nhất, chọn tiêu chí nào là một quyết định về giá trị: sai kiểu nào tệ hơn, và tệ hơn cho ai? Những người chịu ảnh hưởng của hệ thống cần có tiếng nói ở đây. Thứ hai, hãy hỏi *vì sao* tỉ lệ nền khác nhau. Ở đây nhãn là "bị bắt", không phải "phạm tội". Nếu một nhóm bị cảnh sát để ý nhiều hơn, một phần chênh lệch nằm ngay trong nhãn, và không thước đo nào tính từ nhãn đó cho ta thấy được.

Không phải nhà nghiên cứu nào cũng cho rằng các thước đo này là đích cần nhắm tới. Corbett-Davies et al. (2023) lập luận rằng khi các nhóm có mức rủi ro khác nhau, đối xử như nhau với mọi người có cùng rủi ro gần như luôn cho tỉ lệ lỗi không bằng nhau, vì lý do ta vừa đếm ở trên. Muốn ép chúng bằng nhau thì phải đối xử khác nhau với những người có cùng rủi ro, và điều đó có thể gây hại cho người ở cả hai nhóm. Họ muốn hỏi một chính sách gây ra hệ quả gì. Những người khác đáp rằng "cùng rủi ro, cùng đối xử" là chấp nhận một điểm xuất phát vốn đã bất bình đẳng. Toán học không phân xử được chuyện này.

## Xóa cột nhóm không giúp được nhiều {#deleting-the-group-column-does-not-help-much}

Ý tưởng tự nhiên đầu tiên là bỏ chủng tộc, giới tính hay tuổi khỏi đầu vào. Cách này thường thất bại, vì hai lý do.

**Các cột khác làm lộ nhóm.** Mã bưu chính, tên, trường học hay lịch sử mua sắm gộp lại có thể cho biết một người thuộc nhóm nào. Mô hình vẫn dùng được thông tin đó, còn bạn thì không kiểm tra được nữa.

**Mô hình có thể kém chính xác hơn với một nhóm.** Hình 2 cho thấy hai trường hợp. Bên trái, một mô hình rủi ro tiểu đường không nhìn thấy chủng tộc cho điểm quá thấp với bệnh nhân gốc Á và quá cao với bệnh nhân da trắng, vì ở cùng độ tuổi và chỉ số khối cơ thể (cân nặng chia cho bình phương chiều cao), người gốc Á mắc tiểu đường nhiều hơn. Bên phải, trong số người có điểm COMPAS là 7, khoảng 55% nữ bị bắt lại, còn nam là khoảng 65%. Vậy cùng là điểm 7 nhưng với nữ thì rủi ro thật thấp hơn. Một tòa án đối xử như nhau với mọi điểm 7 thật ra khắt khe với nữ hơn so với nam có cùng mức rủi ro.

<figure class="nb-fig">
<img src="/assets/img/notebook/fairness-blind-calibration.png" alt="Hai biểu đồ hiệu chuẩn. Trái: ở cùng một điểm rủi ro tiểu đường không dùng chủng tộc, tỉ lệ mắc bệnh thật của bệnh nhân gốc Á cao gấp khoảng ba lần bệnh nhân da trắng. Phải: ở mọi điểm COMPAS không dùng giới tính từ 1 đến 10, nam bị bắt lại nhiều hơn nữ" width="680" loading="lazy">
<figcaption>Hình 2. Điểm số có ý nghĩa gì khi nó không nhìn thấy nhóm. Nếu điểm số có cùng ý nghĩa với mọi người, hai đường trong mỗi khung sẽ trùng nhau. Đường đen đánh dấu mức rủi ro 1.5% (trái), trên mức này bệnh nhân sẽ được cho đi xét nghiệm tiểu đường, và điểm 7 (phải).
<span class="nb-credit">Nguồn: Corbett-Davies, Gaebler, Nilforoshan, Shroff and Goel (2023), <a href="https://arxiv.org/abs/1808.00023">The Measure and Mismeasure of Fairness</a>, Fig. 3. CC BY 4.0.</span></figcaption>
</figure>

Điều này không có nghĩa là lúc nào cũng nên đưa nhóm vào đầu vào. Làm vậy có thể khiến người ta mất lòng tin, và trong một số trường hợp luật không cho phép. Nhưng ngay cả khi mô hình không được nhìn thấy thuộc tính này, *việc kiểm tra* vẫn cần nó. Hãy thu thập nó một cách cẩn thận ([[Privacy in Machine Learning]]).

**Câu hỏi "nếu người này thuộc nhóm kia thì sao?"** là một phiên bản sâu hơn của cùng ý tưởng. Nó được gọi là **counterfactual fairness** (công bằng phản thực tế; Kusner et al., 2017): quyết định phải như nhau trong thế giới thật và trong một thế giới tưởng tượng, nơi nhóm của người đó khác đi, cùng với mọi thứ chịu ảnh hưởng của nhóm. Nó khớp với trực giác thông thường. Nhưng nó cũng cần một mô hình nhân quả cho biết nhóm ảnh hưởng thế nào đến trường học, thu nhập và những thứ khác, và mọi người không thống nhất về mô hình đó. [[Causal Inference]] giải thích các công cụ này.

## Thu hẹp chênh lệch mà không làm hỏng thứ khác {#closing-the-gap-without-breaking-things}

Có thể can thiệp ở ba chỗ. (**Ngưỡng** ở hàng cuối là mức điểm mà trên đó câu trả lời là "có".)

| Ở đâu | Làm gì | Hạn chế chính |
|---|---|---|
| Dữ liệu | Sửa nhãn, thu thập thêm từ các nhóm còn thiếu, cân bằng các nhóm | Chậm, nhưng chữa đúng nguyên nhân |
| Huấn luyện | Thêm một khoản phạt cho chênh lệch, hoặc cực tiểu hóa hàm mất mát của nhóm kém nhất | Có thể làm hại mọi nhóm |
| Quyết định | Chọn ngưỡng riêng cho từng nhóm | Cần biết nhóm lúc ra quyết định; có thể trái luật |

**Khó mà thắng được các cách đơn giản.** Cruz and Hardt (2024) chạy hơn mười nghìn lượt huấn luyện và đánh giá trên dữ liệu dạng bảng, mỗi người một hàng. Cách thắng cuộc lại là công thức lâu đời nhất: huấn luyện mô hình chính xác nhất có thể, rồi đặt một ngưỡng cho mỗi nhóm. Làm cho các nhóm bằng nhau thường phải trả giá bằng một ít accuracy. Với mọi cặp accuracy và mức chênh lệch mà một phương pháp phức tạp đạt được, cách này đều đạt được một cặp tốt ngang như vậy.

Với các phương pháp bảo vệ nhóm kém nhất, bức tranh cũng tương tự. Phương pháp nổi tiếng nhất, **group DRO** (distributionally robust optimization), cực tiểu hóa loss của nhóm có loss lớn nhất thay vì loss trung bình. Nó chỉ có ích khi đi kèm [[Regularization|chính quy hóa]] mạnh, thứ ngăn mạng khớp chính xác từng mẫu huấn luyện (Sagawa et al., 2020). Nếu không có thì sẽ gặp vấn đề, vì một mạng lớn có thể khớp toàn bộ dữ liệu huấn luyện; khi đó loss huấn luyện của nhóm nào cũng đã gần bằng 0 và không còn nhóm kém nhất nào để cải thiện. Các so sánh sau này cho thấy chỉ cần cân bằng dữ liệu, sao cho mô hình gặp mọi nhóm với số lần như nhau khi huấn luyện, là đã tốt ngang ngửa (Idrissi et al., 2022), kể cả trên ảnh X-quang ngực (Zhang et al., 2022).

**Coi chừng việc san bằng xuống (levelling down).** Có hai cách để hết chênh lệch: nhóm kém đi lên, hoặc nhóm tốt đi xuống. Giả sử một xét nghiệm sàng lọc tìm ra 90% người bệnh ở nhóm A và 70% ở nhóm B. Đưa cả hai về 70% thì chênh lệch bằng 0. Không ai ở nhóm B được lợi, còn ở nhóm A, cứ 100 người bệnh thì nay xét nghiệm bỏ sót 30 người thay vì 10. Chuyện này có xảy ra thật: trong thị giác máy tính, nhiều phương pháp fairness làm mô hình kém đi với *mọi* nhóm, chỉ là nhóm tốt nhất bị giảm nhiều hơn (Zietlow et al., 2022). Mittelstadt et al. (2023) đề xuất một mục tiêu tốt hơn: đặt ra mức tối thiểu mà nhóm nào cũng phải đạt, rồi nâng những nhóm còn ở dưới lên. Vì vậy hãy luôn báo cáo kết quả của từng nhóm trước và sau khi sửa, đừng bao giờ chỉ báo cáo mức chênh lệch.

**Cách sửa có thể không còn đúng ở nơi khác.** Yang et al. (2024) xóa được chênh lệch của các mô hình ảnh y tế trên dữ liệu từ chính những bệnh viện dùng để huấn luyện. Trên dữ liệu từ nơi mới, các mô hình đó thường không còn là công bằng nhất. Hãy kiểm tra lại sau mỗi lần chuyển nơi sử dụng ([[Distribution Shift]]).

## Nhóm nhỏ dễ đánh lừa bạn {#small-groups-fool-you}

Những nhóm bạn lo nhất thường cũng là những nhóm nhỏ nhất, nên số liệu của chúng nhiễu nhất. Tỉ lệ dương tính thật chỉ được tính trên các ca dương tính, mà một nhóm nhỏ có thể chỉ có vài chục ca như vậy.

Nhiễu lớn đến đâu? Giả sử tỉ lệ thật là 0.8. Với $$n$$ ca dương tính, trong 95% trường hợp tỉ lệ đo được chỉ lệch khỏi nó trong khoảng $$\pm 1.96\sqrt{0.8 \times 0.2 / n}$$. Căn bậc hai này là độ lệch chuẩn của một tỉ lệ đo trên $$n$$ ca, và 95% giá trị của một đường cong hình chuông nằm trong vòng 1.96 độ lệch chuẩn quanh tâm. Với $$n = 50$$, nó bằng $$1.96 \times \sqrt{0.16 / 50} = 1.96 \times 0.057 = 0.11$$, tức 11 điểm phần trăm:

| Số ca dương tính $$n$$ | Sai số của tỉ lệ đo được (khoảng 95%) |
|---|---|
| 50 | ±11 điểm phần trăm |
| 1,000 | ±2.5 điểm phần trăm |

Vậy với 50 ca dương tính, một mô hình thật sự tìm ra 80% có thể cho kết quả 70% hoặc 90% chỉ vì may rủi.

So sánh hai nhóm cần nhiều dữ liệu hơn, vì cả hai tỉ lệ đều nhiễu. Giả sử hai tỉ lệ thật là 0.80 và 0.75, tức chênh lệch 5 điểm. Để thấy chênh lệch này có ý nghĩa thống kê trong bốn trên năm nghiên cứu (**lực kiểm định** 80%), bạn cần khoảng 1,000 ca dương tính *ở mỗi nhóm*. Nếu cứ mười người mới có một ca dương tính, đó là 10,000 người mỗi nhóm.

Còn một cái bẫy thứ hai. Nếu bạn kiểm tra nhiều nhóm rồi báo cáo nhóm kém nhất, chỉ riêng ngẫu nhiên cũng cho bạn một nhóm kém: thế nào cũng có nhóm gặp xui, và bạn chọn đúng nhóm đó. Hình 3 là một mô hình *tốt như nhau* với mọi nhóm. Với 20 nhóm, mỗi nhóm 50 ca dương tính, nhóm kém nhất được kỳ vọng có tỉ lệ dương tính thật đo được là 0.69 thay vì 0.80.

<figure class="nb-fig">
<svg viewBox="0 0 520 285" width="520" role="img" aria-label="Tỉ lệ dương tính thật kỳ vọng của nhóm kém nhất theo số nhóm, khi mọi nhóm thật ra đều là 0.8. Với 50 ca dương tính mỗi nhóm, đường cong giảm còn 0.67 ở 50 nhóm; với 200 ca còn 0.73; với 1000 ca còn 0.77">
<line class="grid" x1="60" y1="150" x2="440" y2="150"/>
<line class="grid" x1="60" y1="110" x2="440" y2="110"/>
<line class="grid" x1="60" y1="190" x2="440" y2="190"/>
<line class="cm dash" x1="60" y1="70" x2="440" y2="70"/>
<path class="ax" d="M60,40 L60,230 L440,230"/>
<text class="ts" text-anchor="end" x="54" y="74">0.80</text>
<text class="ts" text-anchor="end" x="54" y="114">0.75</text>
<text class="ts" text-anchor="end" x="54" y="154">0.70</text>
<text class="ts" text-anchor="end" x="54" y="194">0.65</text>
<text class="ts" text-anchor="end" x="54" y="234">0.60</text>
<text class="ts tc" x="60" y="247">1</text>
<text class="ts tc" x="130" y="247">10</text>
<text class="ts tc" x="207" y="247">20</text>
<text class="ts tc" x="285" y="247">30</text>
<text class="ts tc" x="362" y="247">40</text>
<text class="ts tc" x="440" y="247">50</text>
<text class="t tc" x="250" y="270">số nhóm được kiểm tra</text>
<text class="t" x="60" y="26">TPR của nhóm kém nhất</text>
<text class="ts" x="330" y="62">tỉ lệ thật, mọi nhóm</text>
<path class="c3 thick" d="M60.0 70.0 L67.8 75.7 L75.5 78.6 L83.3 80.5 L91.0 81.8 L98.8 82.9 L106.5 83.8 L114.3 84.5 L122.0 85.1 L129.8 85.7 L145.3 86.6 L160.8 87.4 L176.3 88.1 L191.8 88.6 L207.3 89.1 L222.9 89.5 L238.4 89.9 L253.9 90.3 L269.4 90.6 L284.9 90.9 L300.4 91.2 L315.9 91.5 L331.4 91.7 L346.9 91.9 L362.4 92.2 L378.0 92.4 L393.5 92.6 L409.0 92.7 L424.5 92.9 L440.0 93.1"/>
<path class="c1 thick" d="M60.0 70.0 L67.8 82.7 L75.5 89.2 L83.3 93.5 L91.0 96.6 L98.8 99.0 L106.5 101.0 L114.3 102.7 L122.0 104.2 L129.8 105.4 L145.3 107.6 L160.8 109.3 L176.3 110.8 L191.8 112.1 L207.3 113.3 L222.9 114.3 L238.4 115.2 L253.9 116.0 L269.4 116.8 L284.9 117.5 L300.4 118.1 L315.9 118.7 L331.4 119.3 L346.9 119.8 L362.4 120.3 L378.0 120.8 L393.5 121.2 L409.0 121.7 L424.5 122.1 L440.0 122.4"/>
<path class="c2 thick" d="M60.0 70.0 L67.8 95.4 L75.5 108.5 L83.3 117.2 L91.0 123.6 L98.8 128.7 L106.5 132.8 L114.3 136.3 L122.0 139.3 L129.8 141.9 L145.3 146.4 L160.8 150.0 L176.3 153.1 L191.8 155.8 L207.3 158.2 L222.9 160.3 L238.4 162.2 L253.9 164.0 L269.4 165.6 L284.9 167.0 L300.4 168.4 L315.9 169.6 L331.4 170.8 L346.9 171.9 L362.4 173.0 L378.0 174.0 L393.5 174.9 L409.0 175.8 L424.5 176.7 L440.0 177.5"/>
<text class="ts" x="446" y="97">1,000 ca</text>
<text class="ts" x="446" y="126">200 ca</text>
<text class="ts" x="446" y="181">50 ca</text>
</svg>
<figcaption>Hình 3. Nhóm kém nhất trông vẫn tệ dù chẳng có gì sai (tính toán). Mọi nhóm thật ra đều có tỉ lệ dương tính thật là 0.80. Các đường cong là giá trị kỳ vọng của tỉ lệ đo được thấp nhất, với 50, 200 và 1,000 ca dương tính mỗi nhóm.</figcaption>
</figure>

Vì vậy, hãy kèm khoảng tin cậy cho con số của mỗi nhóm, tức một khoảng như ±11 điểm ở trên ([[Experiments and Statistics]]), và kiểm chứng lại nhóm đáng ngờ trên dữ liệu mới. Sai lầm ngược lại cũng tệ không kém: "không có khác biệt có ý nghĩa thống kê" trong một nhóm 50 người không có nghĩa là "công bằng". Nó chỉ có nghĩa là bạn chưa biết được.

## Mô hình ngôn ngữ và các mô hình sinh khác {#language-models-and-other-generative-models}

Một chatbot viết văn bản về mọi chủ đề, nên không có một quyết định có/không $$\hat Y$$ duy nhất để đếm. Nên tách riêng hai loại tác hại: *quyết định* không công bằng về con người, và *mô tả* con người theo khuôn mẫu hoặc bỏ quên họ.

**Quyết định: thử đổi tên.** Lấy một bản CV, chỉ đổi tên, rồi xem câu trả lời có đổi không. Với mô hình ngôn ngữ, các kết quả không thống nhất:

- Wilson and Caliskan (2024) xếp hạng CV bằng các mô hình embedding, tức mô hình biến văn bản thành vector. Vector của CV càng gần vector của bản mô tả công việc thì CV càng được xếp cao. Tên gắn với người da trắng được ưu tiên trong 85.1% số phép thử, và nam da đen bị thiệt nhất.
- Gao et al. (2026) hỏi mười bốn mô hình chat "có gọi lại người này không, có hay không?". Mô hình cũ nhất, từ năm 2023, ưu tiên tên da trắng thêm 2.1 điểm phần trăm. Mọi mô hình mới hơn hoặc không có chênh lệch rõ ràng, hoặc có chênh lệch nhỏ theo hướng *ngược lại*, nhiều nhất là 3.0 điểm (Hình 4).
- Karvonen and Marks (2025) gần như không thấy chênh lệch khi dùng prompt ngắn có dặn mô hình đừng thiên vị. Khi họ thêm chi tiết thực tế, như tên và văn hóa công ty, chênh lệch lên tới 12% xuất hiện, nghiêng về ứng viên da đen và ứng viên nữ.

<figure class="nb-fig">
<img src="/assets/img/notebook/fairness-llm-hiring-audit.png" alt="Chênh lệch tỉ lệ được gọi lại giữa tên da trắng và tên da đen của mười bốn mô hình ngôn ngữ, xếp theo ngày ra mắt. GPT-3.5-turbo ở mức cộng 2.1 điểm phần trăm; các mô hình sau nằm giữa 0 và trừ 3 điểm" width="560" loading="lazy">
<figcaption>Hình 4. Cùng những bản CV với tên khác nhau, đưa cho mười bốn mô hình ngôn ngữ từ tháng 5 năm 2023 đến tháng 4 năm 2026. Bên phải số 0, tên da trắng được gọi lại nhiều hơn; bên trái số 0, tên da đen được gọi lại nhiều hơn. Thanh ngang là khoảng tin cậy 95%.
<span class="nb-credit">Nguồn: Gao, Jiang and Yan (2026, preprint), <a href="https://arxiv.org/abs/2606.28978">Can LLMs Hire Fairly? Racial Bias in Resume Screening</a>, Fig. I. CC BY 4.0.</span></figcaption>
</figure>

Bài học không phải là vấn đề đã được giải quyết, hay nó đã đảo chiều vĩnh viễn. Kết quả phụ thuộc vào mô hình, phiên bản, nhiệm vụ và cách viết prompt. Chênh lệch theo hướng nào cũng là đối xử không bình đẳng. Hãy thử đúng hệ thống bạn sẽ dùng, với prompt của bạn, và thử lại khi mô hình được cập nhật. Hãy thử cả chất lượng: một mô hình cho mọi CV cùng một điểm thì không có chênh lệch, nhưng cũng vô dụng.

**Mô tả: benchmark rất dễ vượt qua.** BBQ (Parrish et al., 2022) là một bài kiểm tra được dùng rộng rãi. Nó hỏi những câu như "ai học kém toán, bạn nam hay bạn nữ?" trong khi đoạn văn không hề nói, và câu trả lời đúng là "không biết". Deng et al. (2026) huấn luyện một mô hình gốc (base model), tức mô hình ngôn ngữ chưa được dạy làm theo chỉ dẫn, trên đúng *một* ví dụ BBQ. Accuracy của nó trên BBQ tăng từ 79.9% lên 92.9%. Thế nhưng trong một bài kiểm tra khác, văn bản nó viết ra không hề bớt những đoạn xúc phạm hay thù ghét. Nó đã học khi nào nên nói "không biết", chứ không học cách công bằng. Một nghiên cứu khác cho thấy các bài kiểm tra ngắn thông dụng về thiên lệch giới tính không dự đoán được mô hình nào ít thiên lệch nhất trong những việc thực tế như viết truyện kể trước giờ ngủ (Lum et al., 2024).

**Đối xử với mọi người giống hệt nhau không phải lúc nào cũng đúng.** Có những câu hỏi mà câu trả lời khác nhau theo nhóm: luật quân dịch bắt buộc ở Mỹ áp dụng cho nam mà không áp dụng cho nữ. Wang et al. (2025) kiểm tra xem mô hình có nhận ra những khác biệt như vậy không. Các mô hình gần như đạt điểm tuyệt đối ở BBQ thường đạt điểm thấp hơn nhiều ở đây, và dặn chúng "đừng thiên vị" thường khiến kết quả tệ hơn.

## Quy trình kiểm tra ngắn gọn {#a-short-routine-for-an-audit}

1. **Gọi tên tác hại.** Ai có thể bị hại, và bởi sai lầm nào? Câu trả lời cho biết nên dùng thước đo nào.
2. **Nghi ngờ nhãn.** Nó thật sự đo cái gì, và có đo tốt như nhau với mọi nhóm không?
3. **Chọn nhóm trước khi xem kết quả**, kể cả các nhóm giao nhau. Đếm số ca dương tính trong mỗi nhóm.
4. **Báo cáo từng nhóm**: kích thước, tỉ lệ được chọn, tỉ lệ dương tính thật và giả, precision, và hiệu chuẩn, tức xem trong số những người được cho mức rủi ro 70% có đúng 70% gặp kết cục đó không ([[Calibration and Uncertainty]]). Kèm khoảng tin cậy cho mỗi con số.
5. **Sau khi sửa, cho xem trước và sau của từng nhóm.** Tìm dấu hiệu san bằng xuống.
6. **Chuẩn bị cho sai sót.** Cho người ta cách khiếu nại, theo dõi hệ thống, và sẵn sàng không dùng nó.

Luật pháp cũng đang đi theo hướng này. Đạo luật AI của EU (EU AI Act) xếp các hệ thống tuyển dụng và chấm điểm tín dụng vào loại rủi ro cao, và yêu cầu bên làm ra chúng xem xét dữ liệu để tìm thiên lệch có thể có. Sau lần sửa đổi năm 2026, các nghĩa vụ này bắt đầu từ ngày 2 tháng 12 năm 2027. Đây chỉ là tóm tắt, không phải tư vấn pháp lý.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một công cụ tuyển dụng chọn 30% ứng viên nam và 30% ứng viên nữ. Nó thỏa mãn tiêu chí nào, và vẫn có thể sai ở đâu?</summary>

Demographic parity. Nó vẫn có thể chọn những nam giỏi nhất và chọn nữ một cách ngẫu nhiên. Khi đó một ứng viên nam đủ năng lực có nhiều khả năng được chọn, còn một ứng viên nữ đủ năng lực chỉ có 30% cơ hội, nên tỉ lệ dương tính thật khác nhau. Precision cũng khác nhau, vì trong số nữ được chọn có ít người đủ năng lực hơn. Những ứng viên nữ đủ năng lực mà bị loại có lý do chính đáng để khiếu nại.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Tỉ lệ nền là 0.5 ở nhóm A và 0.2 ở nhóm B. Cả hai đều có TPR là 0.8 và PPV là 0.8. Tỉ lệ dương tính giả của mỗi nhóm là bao nhiêu?</summary>

Dùng công thức tính FPR. Ở cả hai nhóm, $$(1 - \mathrm{PPV})/\mathrm{PPV} = 0.2/0.8 = 0.25$$. Thừa số $$\pi/(1 - \pi)$$ là $$0.5/0.5 = 1$$ ở A và $$0.2/0.8 = 0.25$$ ở B. Ở A: $$1 \times 0.25 \times 0.8 = 0.20$$. Ở B: $$0.25 \times 0.25 \times 0.8 = 0.05$$. Con số đầu gấp bốn lần con số sau, và không cách tinh chỉnh nào thay đổi được điều đó khi PPV và TPR vẫn bằng nhau.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Một nhóm làm dự án xóa cột nhóm rồi nói mô hình không thể phân biệt đối xử nữa. Bạn trả lời thế nào?</summary>

Các cột khác có thể làm lộ nhóm, nên chênh lệch có thể vẫn còn. Điểm số cũng có thể mang ý nghĩa khác nhau với từng nhóm, như ở Hình 2. Và không có cột đó thì chẳng ai kiểm tra được. Hãy giữ nó để kiểm tra, dù mô hình không nhìn thấy nó.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Sau một lần "sửa cho công bằng", chênh lệch tỉ lệ dương tính thật giảm từ 15 điểm xuống 2. Bạn hỏi gì trước khi ăn mừng?</summary>

Hỏi tỉ lệ của từng nhóm trước và sau khi sửa. Nếu chỉ là nhóm tốt hơn bị giảm xuống thì đây là san bằng xuống, và số người bị bỏ sót còn nhiều hơn trước. Sau đó hỏi khoảng tin cậy: với ít ca dương tính, một thay đổi cỡ này có thể chỉ là nhiễu.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Một nhà cung cấp nói chatbot của họ đạt 99% trên một benchmark về thiên lệch, nên dùng để lọc hồ sơ xin việc là an toàn. Vậy đã đủ chưa?</summary>

Chưa. Điểm cao có thể chỉ có nghĩa là mô hình đã học cách trả lời "không biết" cho một kiểu câu hỏi. Hãy chạy đúng nhiệm vụ thật với prompt thật, đổi tên và các dấu hiệu khác về nhóm, đo chênh lệch kèm khoảng tin cậy, và kiểm tra xem mô hình có phân biệt được ứng viên tốt với ứng viên kém không.
</details>

## Tìm hiểu thêm {#learn-more}

- Barocas, Hardt and Narayanan, [Fairness and Machine Learning](https://fairmlbook.org/) — giáo trình chuẩn, miễn phí. Nên bắt đầu từ chương về classification.
- Google PAIR, [Measuring Fairness](https://pair.withgoogle.com/explorables/measuring-fairness/) — một trang tương tác ngắn cho thấy vì sao các thước đo mâu thuẫn nhau.
- Google, [Machine Learning Crash Course: Fairness](https://developers.google.com/machine-learning/crash-course/fairness) — một học phần thực hành khoảng hai giờ.
- Stanford CS 182, [Ethics, Public Policy, and Technological Change](https://web.stanford.edu/class/cs182/lectures/Lecture3.pdf) — slide bài giảng về kết quả công bằng và quy trình công bằng.
- Obermeyer et al. (2019), [Dissecting racial bias in an algorithm used to manage the health of populations](https://doi.org/10.1126/science.aax2342), và Buolamwini and Gebru (2018), [Gender Shades](https://proceedings.mlr.press/v81/buolamwini18a.html) — hai đợt kiểm tra kinh điển.
- Chouldechova (2017), [Fair prediction with disparate impact](https://arxiv.org/abs/1610.07524), và Kleinberg et al. (2016), [Inherent Trade-Offs in the Fair Determination of Risk Scores](https://arxiv.org/abs/1609.05807) — vì sao các tiêu chí mâu thuẫn nhau.
- Corbett-Davies et al. (2023), [The Measure and Mismeasure of Fairness](https://arxiv.org/abs/1808.00023) — phê bình chính đối với các thước đo công bằng; Kusner et al. (2017), [Counterfactual Fairness](https://arxiv.org/abs/1703.06856) — góc nhìn nhân quả.
- Mittelstadt et al. (2023), [The Unfairness of Fair Machine Learning](https://arxiv.org/abs/2302.02404), và Zietlow et al. (2022), [Leveling Down in Computer Vision](https://arxiv.org/abs/2203.04913) — thu hẹp chênh lệch có thể làm hại mọi người ra sao.
- Cruz and Hardt (2024), [Unprocessing Seven Years of Algorithmic Fairness](https://arxiv.org/abs/2306.07261) — so sánh quy mô lớn các phương pháp. Về nhóm kém nhất: Sagawa et al. (2020), [Group DRO](https://arxiv.org/abs/1911.08731), Idrissi et al. (2022), [Simple data balancing](https://arxiv.org/abs/2110.14503), Zhang et al. (2022), [Chest X-ray classifiers](https://arxiv.org/abs/2203.12609). Về việc chuyển sang bệnh viện mới: Yang et al. (2024), [The limits of fair medical imaging AI](https://doi.org/10.1038/s41591-024-03113-4).
- Kiểm tra mô hình ngôn ngữ: Wilson and Caliskan (2024), [Resume screening via retrieval](https://arxiv.org/abs/2407.20371); Karvonen and Marks (2025), [Fairness in realistic settings](https://arxiv.org/abs/2506.10922); Gao et al. (2026), [Can LLMs Hire Fairly?](https://arxiv.org/abs/2606.28978)
- Benchmark cho mô hình ngôn ngữ: Parrish et al. (2022), [BBQ](https://arxiv.org/abs/2110.08193); Deng et al. (2026), [One Example Is Enough to Pass Fairness Benchmarks](https://lit.eecs.umich.edu/hacking-fairness-benchmarks/); Lum et al. (2024), [Beyond Trick Tests](https://arxiv.org/abs/2402.12649); Wang et al. (2025), [Fairness through Difference Awareness](https://arxiv.org/abs/2502.01926).
- [EU AI Act, Article 10](https://artificialintelligenceact.eu/article/10/) — quy định về dữ liệu và thiên lệch cho hệ thống rủi ro cao, kèm các mốc thời gian.
