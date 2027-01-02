---
title: Privacy in Machine Learning
subtitle: "Quyền riêng tư trong học máy"
updated: 2027-01-02
subcategory: trust
order: 4
tags: [data-reliability, privacy, ethics]
aliases: [Privacy, Differential Privacy, Federated Learning, Membership Inference]
---
> **Vì sao quan trọng?** Xóa tên không làm dữ liệu trở thành ẩn danh, và một mô hình đã huấn luyện có thể trả lại từng mảnh dữ liệu huấn luyện: người ta đã lấy được gần trọn một cuốn sách từ một chatbot thương mại. Bài này giải thích dữ liệu rò rỉ bằng cách nào, differential privacy, federated learning và unlearning thật sự hứa điều gì, và cần để ý gì khi bạn dùng LLM.

**Cần biết trước:** [[Random Variables and Distributions]] · [[Bayes' Theorem]] · [[Stochastic Gradient Descent]] · [[Overfitting and Generalization]]<br>**Đọc tiếp:** [[Fairness in Machine Learning]] · [[LLM Agents and Tool Use]] · [[Organizing a Research Project]]
{: .nb-path}

## Xóa tên là chưa đủ {#removing-names-is-not-enough}

Giả sử một bệnh viện xóa tên khỏi hồ sơ nhưng giữ lại ngày sinh, giới tính và mã bưu chính. Gộp lại, chúng giống như một dấu vân tay: Sweeney (2000) ước tính rằng ngày sinh, giới tính và mã ZIP 5 chữ số đủ để 87% dân số Mỹ trở thành duy nhất, nghĩa là không ai khác có cùng ba giá trị đó. (Một [nghiên cứu sau đó](https://crypto.stanford.edu/~pgolle/papers/census.html), dùng số liệu điều tra dân số mới hơn, tính ra 63%, vẫn là phần lớn dân số.) Ai có một danh sách khác chứa các cột đó *kèm theo* tên, chẳng hạn danh sách cử tri, đều có thể ghép hai bên lại. Đây là **tấn công liên kết (linkage attack)**.

Hành vi cũng làm lộ danh tính. Netflix từng công bố một bộ điểm chấm phim "ẩn danh", không có tên người dùng. Giả sử bạn biết tám bộ phim mà một đồng nghiệp đã chấm, cùng ngày tháng áng chừng. Chỉ tám lượt chấm như vậy là đủ để chỉ ra đúng một người trong 99% hồ sơ, kể cả khi hai lượt bị sai và ngày tháng lệch tới hai tuần (Narayanan và Shmatikov, 2008).

Ngay cả khi chỉ công bố số tổng, dữ liệu vẫn có thể lộ. Giả sử một bảng cho biết một con phố có hai người ở với tuổi trung bình là 40, và một bảng khác cho biết người lớn tuổi hơn 50 tuổi. Vậy người kia phải 30 tuổi, dù không ai công bố điều đó. Mỗi bảng số là một phương trình về những hồ sơ bị giấu, và khi có đủ phương trình thì chỉ còn một nghiệm. Abowd và cộng sự (2023) đã giải bài toán này với các bảng đã công bố của cuộc điều tra dân số Mỹ năm 2010, và dựng lại chính xác hồ sơ của 97 triệu người (khu nhà, giới tính, nhóm tuổi, chủng tộc và sắc tộc; không có tên).

Bài học: bạn không thể quyết định cột nào là "định danh", vì điều đó phụ thuộc vào những gì kẻ tấn công đã biết, hoặc sẽ tìm ra vào năm sau. Hai từ sau giúp phân biệt rõ. Dữ liệu **giả danh (pseudonymised)** là dữ liệu đã thay tên bằng mã; vẫn có thể nối ngược lại, nên theo các luật như GDPR, luật bảo vệ dữ liệu của Liên minh châu Âu, đó vẫn là dữ liệu cá nhân đối với bất kỳ ai có cách hợp lý để giải mã, trước hết là người giữ bảng mã. Dữ liệu **ẩn danh (anonymous)** là dữ liệu mà không ai có thể nối với một người bằng cách hợp lý nào, một khẳng định mạnh hơn nhiều.

## Một mô hình đã huấn luyện làm lộ điều gì {#what-a-trained-model-leaks}

### Người này có trong tập huấn luyện không? {#was-this-person-in-the-training-set}

Câu hỏi này gọi là **suy luận thành viên (membership inference)**. Nghe có vẻ vô hại, cho tới khi tập dữ liệu là "bệnh nhân của một phòng khám cai nghiện".

[[Loss Functions|Loss]] trên một mẫu cho biết mô hình dự đoán mẫu đó tệ đến đâu. Huấn luyện làm loss trên các mẫu huấn luyện giảm xuống, nên cách tấn công tự nhiên là "loss thấp nghĩa là thành viên". Cách này không tốt. Câu "Cảm ơn bạn đã gửi email" có loss thấp trong mọi mô hình ngôn ngữ, dù mô hình có học câu đó hay không. Điều quan trọng là loss có thấp hơn *so với khi mô hình không được học mẫu này* hay không.

**Likelihood ratio attack** (tấn công bằng tỉ số hợp lý, gọi tắt là LiRA; Carlini và cộng sự, 2022) đo đúng điều đó. Kẻ tấn công huấn luyện nhiều mô hình tương tự, một nửa có mẫu đó và một nửa không, rồi xem mô hình bị tấn công giống nửa nào hơn.

<figure class="nb-fig">
<svg viewBox="0 0 640 262" width="640" role="img" aria-label="Hai hình. Với mẫu điển hình, hai đường cong hình chuông của độ tự tin, khi không và khi có mẫu trong tập huấn luyện, gần như trùng nhau. Với mẫu khác thường, hai đường cách xa nhau, nên giá trị quan sát được làm lộ tư cách thành viên.">
<text class="tb tc" x="157" y="18">Mẫu điển hình</text>
<line class="ax" x1="20" y1="205" x2="295" y2="205"/>
<text class="ts tc" x="20.0" y="221">−2</text>
<text class="ts tc" x="70.0" y="221">0</text>
<text class="ts tc" x="120.0" y="221">2</text>
<text class="ts tc" x="170.0" y="221">4</text>
<text class="ts tc" x="220.0" y="221">6</text>
<text class="ts tc" x="270.0" y="221">8</text>
<path class="c1 thick" d="M20.0,205.0 L23.1,205.0 L26.2,205.0 L29.4,205.0 L32.5,205.0 L35.6,205.0 L38.8,205.0 L41.9,205.0 L45.0,205.0 L48.1,205.0 L51.2,205.0 L54.4,205.0 L57.5,205.0 L60.6,205.0 L63.8,205.0 L66.9,205.0 L70.0,205.0 L73.1,205.0 L76.2,205.0 L79.4,205.0 L82.5,205.0 L85.6,205.0 L88.8,205.0 L91.9,205.0 L95.0,205.0 L98.1,205.0 L101.2,205.0 L104.4,205.0 L107.5,205.0 L110.6,205.0 L113.8,205.0 L116.9,205.0 L120.0,205.0 L123.1,204.9 L126.2,204.9 L129.4,204.8 L132.5,204.7 L135.6,204.6 L138.8,204.3 L141.9,204.0 L145.0,203.5 L148.1,202.9 L151.2,202.0 L154.4,200.8 L157.5,199.2 L160.6,197.2 L163.8,194.5 L166.9,191.2 L170.0,187.2 L173.1,182.3 L176.2,176.5 L179.4,169.8 L182.5,162.3 L185.6,153.8 L188.8,144.7 L191.9,135.1 L195.0,125.1 L198.1,115.2 L201.2,105.6 L204.4,96.7 L207.5,88.8 L210.6,82.3 L213.8,77.4 L216.9,74.4 L220.0,73.3 L223.1,74.4 L226.2,77.4 L229.4,82.3 L232.5,88.8 L235.6,96.7 L238.8,105.6 L241.9,115.2 L245.0,125.1 L248.1,135.1 L251.2,144.7 L254.4,153.8 L257.5,162.3 L260.6,169.8 L263.8,176.5 L266.9,182.3 L270.0,187.2 L273.1,191.2 L276.2,194.5 L279.4,197.2 L282.5,199.2 L285.6,200.8 L288.8,202.0 L291.9,202.9 L295.0,203.5"/>
<path class="c2 thick" d="M20.0,205.0 L23.1,205.0 L26.2,205.0 L29.4,205.0 L32.5,205.0 L35.6,205.0 L38.8,205.0 L41.9,205.0 L45.0,205.0 L48.1,205.0 L51.2,205.0 L54.4,205.0 L57.5,205.0 L60.6,205.0 L63.8,205.0 L66.9,205.0 L70.0,205.0 L73.1,205.0 L76.2,205.0 L79.4,205.0 L82.5,205.0 L85.6,205.0 L88.8,205.0 L91.9,205.0 L95.0,205.0 L98.1,205.0 L101.2,205.0 L104.4,205.0 L107.5,205.0 L110.6,205.0 L113.8,205.0 L116.9,205.0 L120.0,205.0 L123.1,205.0 L126.2,205.0 L129.4,204.9 L132.5,204.9 L135.6,204.8 L138.8,204.8 L141.9,204.6 L145.0,204.4 L148.1,204.1 L151.2,203.7 L154.4,203.2 L157.5,202.4 L160.6,201.3 L163.8,199.9 L166.9,198.0 L170.0,195.7 L173.1,192.6 L176.2,188.9 L179.4,184.4 L182.5,178.9 L185.6,172.6 L188.8,165.4 L191.9,157.3 L195.0,148.4 L198.1,139.0 L201.2,129.1 L204.4,119.2 L207.5,109.4 L210.6,100.2 L213.8,91.8 L216.9,84.7 L220.0,79.1 L223.1,75.3 L226.2,73.5 L229.4,73.7 L232.5,76.0 L235.6,80.1 L238.8,86.0 L241.9,93.4 L245.0,102.0 L248.1,111.3 L251.2,121.2 L254.4,131.1 L257.5,140.9 L260.6,150.3 L263.8,159.0 L266.9,166.9 L270.0,174.0 L273.1,180.1 L276.2,185.3 L279.4,189.7 L282.5,193.3 L285.6,196.2 L288.8,198.5 L291.9,200.2 L295.0,201.6"/>
<line class="ax dash" x1="232.5" y1="48" x2="232.5" y2="205"/>
<text class="t tc" x="232.5" y="42">6.5: tỉ số 1.1</text>
<text class="tb tc" x="482" y="18">Mẫu khác thường</text>
<line class="ax" x1="345" y1="205" x2="620" y2="205"/>
<text class="ts tc" x="345.0" y="221">−2</text>
<text class="ts tc" x="395.0" y="221">0</text>
<text class="ts tc" x="445.0" y="221">2</text>
<text class="ts tc" x="495.0" y="221">4</text>
<text class="ts tc" x="545.0" y="221">6</text>
<text class="ts tc" x="595.0" y="221">8</text>
<path class="c1 thick" d="M345.0,203.5 L348.1,202.9 L351.2,202.0 L354.4,200.8 L357.5,199.2 L360.6,197.2 L363.8,194.5 L366.9,191.2 L370.0,187.2 L373.1,182.3 L376.2,176.5 L379.4,169.8 L382.5,162.3 L385.6,153.8 L388.8,144.7 L391.9,135.1 L395.0,125.1 L398.1,115.2 L401.2,105.6 L404.4,96.7 L407.5,88.8 L410.6,82.3 L413.8,77.4 L416.9,74.4 L420.0,73.3 L423.1,74.4 L426.2,77.4 L429.4,82.3 L432.5,88.8 L435.6,96.7 L438.8,105.6 L441.9,115.2 L445.0,125.1 L448.1,135.1 L451.2,144.7 L454.4,153.8 L457.5,162.3 L460.6,169.8 L463.8,176.5 L466.9,182.3 L470.0,187.2 L473.1,191.2 L476.2,194.5 L479.4,197.2 L482.5,199.2 L485.6,200.8 L488.8,202.0 L491.9,202.9 L495.0,203.5 L498.1,204.0 L501.2,204.3 L504.4,204.6 L507.5,204.7 L510.6,204.8 L513.8,204.9 L516.9,204.9 L520.0,205.0 L523.1,205.0 L526.2,205.0 L529.4,205.0 L532.5,205.0 L535.6,205.0 L538.8,205.0 L541.9,205.0 L545.0,205.0 L548.1,205.0 L551.2,205.0 L554.4,205.0 L557.5,205.0 L560.6,205.0 L563.8,205.0 L566.9,205.0 L570.0,205.0 L573.1,205.0 L576.2,205.0 L579.4,205.0 L582.5,205.0 L585.6,205.0 L588.8,205.0 L591.9,205.0 L595.0,205.0 L598.1,205.0 L601.2,205.0 L604.4,205.0 L607.5,205.0 L610.6,205.0 L613.8,205.0 L616.9,205.0 L620.0,205.0"/>
<path class="c2 thick" d="M345.0,205.0 L348.1,205.0 L351.2,205.0 L354.4,205.0 L357.5,205.0 L360.6,205.0 L363.8,205.0 L366.9,205.0 L370.0,205.0 L373.1,205.0 L376.2,205.0 L379.4,205.0 L382.5,205.0 L385.6,205.0 L388.8,205.0 L391.9,205.0 L395.0,205.0 L398.1,204.9 L401.2,204.9 L404.4,204.8 L407.5,204.7 L410.6,204.6 L413.8,204.3 L416.9,204.0 L420.0,203.5 L423.1,202.9 L426.2,202.0 L429.4,200.8 L432.5,199.2 L435.6,197.2 L438.8,194.5 L441.9,191.2 L445.0,187.2 L448.1,182.3 L451.2,176.5 L454.4,169.8 L457.5,162.3 L460.6,153.8 L463.8,144.7 L466.9,135.1 L470.0,125.1 L473.1,115.2 L476.2,105.6 L479.4,96.7 L482.5,88.8 L485.6,82.3 L488.8,77.4 L491.9,74.4 L495.0,73.3 L498.1,74.4 L501.2,77.4 L504.4,82.3 L507.5,88.8 L510.6,96.7 L513.8,105.6 L516.9,115.2 L520.0,125.1 L523.1,135.1 L526.2,144.7 L529.4,153.8 L532.5,162.3 L535.6,169.8 L538.8,176.5 L541.9,182.3 L545.0,187.2 L548.1,191.2 L551.2,194.5 L554.4,197.2 L557.5,199.2 L560.6,200.8 L563.8,202.0 L566.9,202.9 L570.0,203.5 L573.1,204.0 L576.2,204.3 L579.4,204.6 L582.5,204.7 L585.6,204.8 L588.8,204.9 L591.9,204.9 L595.0,205.0 L598.1,205.0 L601.2,205.0 L604.4,205.0 L607.5,205.0 L610.6,205.0 L613.8,205.0 L616.9,205.0 L620.0,205.0"/>
<line class="ax dash" x1="482.5" y1="48" x2="482.5" y2="205"/>
<text class="t tc" x="482.5" y="42">3.5: tỉ số 20</text>
<text class="t tc" x="157" y="239">độ tự tin (log-odds)</text><text class="t tc" x="482" y="239">độ tự tin (log-odds)</text>
<line class="c1 thick" x1="150" y1="256" x2="174" y2="256"/><text class="t" x="180" y="260">huấn luyện không có mẫu</text><line class="c2 thick" x1="340" y1="256" x2="364" y2="256"/><text class="t" x="370" y="260">huấn luyện có mẫu</text></svg>
<figcaption>Hình 1. Độ tự tin của mô hình trên một mẫu, qua nhiều lần huấn luyện không có mẫu đó (xanh) và có mẫu đó (cam). Đường đứt nét là giá trị đo được ở mô hình bị tấn công (tính toán từ số liệu giả định).</figcaption>
</figure>

Trục ngang của Hình 1 là độ tự tin của mô hình vào đáp án đúng, viết dưới dạng **log-odds**, $$\ln\frac{p}{1-p}$$ với xác suất $$p$$. Giá trị 0 nghĩa là $$p = 50\%$$, 3.5 nghĩa là 97% và 6.5 nghĩa là 99.8%. Mọi đường cong đều là đường hình chuông có độ lệch chuẩn 1, và các số là giả định. Hãy nhìn đường đứt nét, tức giá trị mà kẻ tấn công thấy. Đường nào trong hai đường cong làm giá trị này dễ xảy ra hơn, và hơn bao nhiêu?

- **Mẫu điển hình.** Mô hình tự tin, 6.5, nhưng không có mẫu này nó cũng tự tin gần bằng vậy: hai đường cong gần như trùng nhau. Một đường có tâm ở 6, đường kia ở 6.3. Nếu mẫu là thành viên thì giá trị này chỉ dễ xảy ra hơn 1.1 lần, nên nó hầu như không cho biết gì.
- **Mẫu khác thường.** Độ tự tin thấp hơn, 3.5. Nhưng các mô hình không học mẫu này nằm quanh 1, cách 2.5, còn các mô hình có học nó nằm quanh 4, chỉ cách 0.5. Ở khoảng cách $$d$$ tính từ tâm, độ cao của đường hình chuông có độ lệch chuẩn 1 tỉ lệ với $$e^{-d^2/2}$$. Chia hai độ cao cho nhau, ta được $$e^{(2.5^2 - 0.5^2)/2} = e^{3} \approx 20$$, tức là giá trị này dễ xảy ra hơn 20 lần nếu mẫu là thành viên. (Cũng công thức đó cho ra số 1.1 ở trên, với khoảng cách 0.5 và 0.2.)

Vậy người gặp rủi ro nhiều nhất là người khác với phần còn lại của dữ liệu, vì mô hình không thể đoán ra họ từ những người khác.

Cũng bài báo đó cảnh báo về cách chấm điểm các cuộc tấn công. Quyền riêng tư không phải là một con số trung bình: một cách tấn công làm lộ 1 người trong 1,000 người với độ chắc chắn gần tuyệt đối là một rò rỉ nghiêm trọng, nhưng accuracy trung bình của nó chỉ khoảng 50%, vì với 999 người còn lại nó chỉ đoán mò. Vì vậy, hãy báo cáo **tỉ lệ dương tính thật ở mức dương tính giả thấp**: cách tấn công tìm được bao nhiêu thành viên, nếu chỉ được quy kết sai rất ít người ngoài? Lấy CIFAR-10, một tập ảnh nhỏ thuộc mười lớp. Với số thành viên bằng số mẫu ngoài, hai cách chấm điểm cho kết quả khác nhau:

| Cách tấn công | Đúng tính chung | Thành viên tìm được khi cho phép 0.1% quy kết sai |
|---|---|---|
| cách đơn giản dựa vào loss | 59.4% | 0.0% |
| LiRA | 63.8% | 8.4% |

Theo con số đầu, hai cách tấn công gần như ngang nhau. Theo con số sau, chỉ LiRA là nguy hiểm: trong 10,000 thành viên và 10,000 người ngoài, nó sẽ chỉ ra 840 thành viên (8.4%) mà chỉ quy kết sai 10 người (0.1%).

Hãy cẩn thận với những khẳng định như vậy về LLM. Trong nhiều nghiên cứu, thành viên là tài liệu cũ còn mẫu ngoài là tài liệu mới, nên cách tấn công có thể thành công chỉ nhờ nhận ra *thời gian*. Meeus và cộng sự (2024) cho thấy điều này bằng một bộ phân loại chỉ đếm từ và không hề nhìn vào LLM: trên một benchmark phổ biến, AUC của nó là 0.99 (0.5 là đoán mò, 1 là hoàn hảo; xem [[Evaluation Metrics]]). Phép thử công bằng là lấy các tài liệu cùng loại và cùng thời gian, rồi để ngẫu nhiên quyết định tài liệu nào được đưa vào huấn luyện. Khi chia ngẫu nhiên như vậy, ngay cả các cách tấn công mạnh cũng chỉ đạt AUC dưới 0.7 trong điều kiện huấn luyện thực tế (Hayes và cộng sự, 2025).

### Có thể lấy dữ liệu huấn luyện ra không? {#can-the-training-data-be-pulled-out}

Một mô hình **ghi nhớ (memorize)** một đoạn văn nếu có prompt phù hợp khiến nó viết lại đoạn đó gần như từng chữ. Việc lấy đoạn văn ra gọi là **trích xuất (extraction)**.

- Carlini và cộng sự (2021) kiểm tra 1,800 đầu ra đáng ngờ của mô hình ngôn ngữ GPT-2 và xác nhận 604 đoạn trong đó là nguyên văn từ dữ liệu huấn luyện, một số có tên và thông tin liên lạc.
- Việc ghi nhớ tăng theo kích thước mô hình, theo số lần đoạn văn bị lặp lại, và theo độ dài của prompt (Carlini và cộng sự, 2023).
- Phần lớn mô hình mở không ghi nhớ phần lớn các cuốn sách, nhưng Llama 3.1 70B có thể viết lại gần trọn tập Harry Potter đầu tiên chỉ từ vài chữ mở đầu (Cooper và cộng sự, 2025). Với các chatbot thương mại, Ahmed và cộng sự (2026) lấy lại được từ 4% đến 96% của chính cuốn sách đó, tùy mô hình và tùy việc các lớp bảo vệ có bị vượt qua hay không.

Tại sao mô hình lại ghi nhớ, khi mục tiêu là tổng quát hóa? Feldman (2020) đưa ra một lý do. Dữ liệu thật có một **đuôi dài (long tail)** gồm các trường hợp hiếm, chẳng hạn ảnh một giống chó lạ giữa hàng nghìn ảnh các giống thường gặp. Nếu một loại hiếm chỉ xuất hiện một lần khi huấn luyện, mô hình không thể biết đó là nhiễu hay là quy luật thật, và nhớ nó là cách tốt nhất để làm đúng ở lần gặp sau. Vậy ghi nhớ có phần *có ích*, và nó không biến mất khi hết [[Overfitting and Generalization|overfitting]].

Cách phòng vệ rẻ nhất là xóa các bản trùng lặp: trong nghiên cứu của Lee và cộng sự (2022), mô hình huấn luyện trên văn bản đã lọc trùng viết ra đoạn ghi nhớ ít hơn mười lần, với accuracy bằng hoặc tốt hơn. Đó không phải là bảo đảm, nhưng giúp được nhiều.

## Differential privacy {#differential-privacy}

### Ý tưởng {#the-idea}

Ta muốn một khẳng định về *mọi* kẻ tấn công, kể cả trong tương lai. **Differential privacy** (DP, quyền riêng tư vi phân) làm được điều này bằng cách đổi câu hỏi. Nó không hỏi "đầu ra này có làm lộ ai không?". Nó hỏi "đầu ra có khác đi không nếu bạn không có trong dữ liệu?".

Giả sử một nghiên cứu công bố "có" hoặc "không", với một chút ngẫu nhiên trong câu trả lời. Không có dữ liệu của bạn, nó nói "có" với xác suất 0.30; có dữ liệu của bạn thì xác suất là 0.33. Người nhìn thấy câu "có" hầu như không biết thêm gì về bạn, vì không có bạn thì câu đó cũng dễ xảy ra gần như vậy: hai xác suất chỉ chênh nhau $$0.33 / 0.30 = 1.1$$ lần. DP đòi hỏi một giới hạn cho tỉ số này, với mọi kết quả và mọi người. Giới hạn đó được viết là $$e^{\varepsilon}$$, và tỉ số 1.1 ứng với $$\varepsilon = \ln 1.1 \approx 0.1$$.

Tổng quát, một thuật toán ngẫu nhiên $$M$$ là **$$(\varepsilon,\delta)$$-differentially private** nếu với mọi cặp tập dữ liệu $$D$$ và $$D'$$ chỉ khác nhau ở một người, và mọi tập đầu ra $$S$$,

$$
P\big(M(D) \in S\big) \le e^{\varepsilon}\, P\big(M(D') \in S\big) + \delta .
$$

Trong ví dụ, $$D$$ là dữ liệu có bạn, $$D'$$ là dữ liệu không có bạn và $$S$$ chỉ gồm đầu ra "có". Với $$\delta = 0$$, điều kiện trở thành $$0.33 \le 1.1 \times 0.30$$, và nó đúng.

$$\varepsilon$$ (epsilon) nhỏ nghĩa là dữ liệu của bạn hầu như không làm thay đổi kết quả nào. $$\delta$$ là xác suất rất nhỏ mà giới hạn này được phép bị vượt. Nó nên nhỏ hơn nhiều so với một chia cho số người. Nếu không, một thuật toán công bố trọn vẹn hồ sơ của một người chọn ngẫu nhiên cũng được coi là riêng tư: với mỗi người, chuyện đó chỉ xảy ra với xác suất bằng một chia cho số người.

Hãy để ý điều mà DP *không* hứa. Nếu một nghiên cứu dùng DP cho thấy hút thuốc gây ung thư, người hút thuốc có thể phải trả phí bảo hiểm cao hơn. Đó không phải là vi phạm quyền riêng tư: không có họ, nghiên cứu vẫn ra kết quả như vậy. DP bảo vệ bạn khỏi hậu quả của việc *tham gia*, không phải khỏi những điều đúng với những người giống bạn.

### Một ví dụ tính tay {#an-example-by-hand}

Để biết bao nhiêu sinh viên đã gian lận, hãy bảo mỗi người bí mật tung một đồng xu. Ngửa: trả lời thật. Sấp: tung lần nữa, ngửa thì nói "có", sấp thì nói "không". Khi đó

$$
P(\text{yes} \mid \text{cheated}) = \tfrac12 + \tfrac14 = \tfrac34, \qquad P(\text{yes} \mid \text{did not}) = \tfrac14 .
$$

Người đã gian lận nói "có" trong hai trường hợp: lần tung đầu ngửa (một nửa), và lần đầu sấp rồi lần sau ngửa (một phần tư). Người không gian lận chỉ nói "có" trong trường hợp thứ hai.

Tỉ số là $$\tfrac34 / \tfrac14 = 3$$, nên $$\varepsilon = \ln 3 \approx 1.1$$. (Với câu trả lời "không", hai xác suất là $$\tfrac14$$ và $$\tfrac34$$, nên tỉ số cũng là 3.) Ai cũng có thể đổ câu "có" cho đồng xu.

Nhưng ta vẫn thấy được cả nhóm. Nếu tỉ lệ gian lận là $$\pi$$ thì tỉ lệ "có" kỳ vọng là

$$
\tfrac34\pi + \tfrac14(1 - \pi) = \tfrac14 + \tfrac12\pi ,
$$

vì người gian lận nói "có" với xác suất $$\tfrac34$$ còn những người khác với xác suất $$\tfrac14$$. Lấy tỉ lệ "có" trừ đi $$\tfrac14$$ rồi nhân đôi, ta được $$\pi$$. Vậy 40% "có" cho ta $$\pi = 2(0.40-0.25) = 30\%$$. Cái giá là nhiễu từ các đồng xu, và nhóm càng đông thì nhiễu càng ít quan trọng: sai số điển hình của ước lượng này là khoảng 10 điểm phần trăm với 100 sinh viên và 1 điểm với 10,000 sinh viên.

### Epsilon có nghĩa gì với kẻ tấn công {#what-epsilon-means-for-an-attacker}

Gọi $$S$$ là các đầu ra khiến kẻ tấn công nói "bạn có trong dữ liệu". Nếu bạn có trong đó, kẻ tấn công nói đúng, và xác suất của $$S$$ là tỉ lệ dương tính thật của họ. Nếu bạn không có, họ nói sai, và xác suất của $$S$$ là tỉ lệ dương tính giả. Khi đó định nghĩa trên giới hạn tỉ lệ dương tính thật (TPR) của họ theo tỉ lệ dương tính giả (FPR):

$$
\text{TPR} \le e^{\varepsilon}\, \text{FPR} + \delta .
$$

Câu trả lời "bạn không có trong dữ liệu" cũng có một giới hạn tương tự: $$1 - \text{FPR} \le e^{\varepsilon}(1 - \text{TPR}) + \delta$$. Không cách tấn công nào vượt qua được, dù nó biết những gì (Hình 2).

<figure class="nb-fig">
<svg viewBox="0 0 560 320" width="560" role="img" aria-label="Đồ thị log-log của tỉ lệ dương tính thật cao nhất có thể theo tỉ lệ dương tính giả, với epsilon bằng 0, 1, 2, 4 và 8. Epsilon nhỏ giữ đường cong sát đường chéo; epsilon bằng 8 cho phép gần 100 phần trăm.">
<line class="grid" x1="70" y1="260.0" x2="470" y2="260.0"/><text class="ts" text-anchor="end" x="64" y="264.0">0.01%</text><text class="ts tc" x="70.0" y="277">0.01%</text>
<line class="grid" x1="70" y1="202.0" x2="470" y2="202.0"/><text class="ts" text-anchor="end" x="64" y="206.0">0.1%</text><text class="ts tc" x="170.0" y="277">0.1%</text>
<line class="grid" x1="70" y1="144.0" x2="470" y2="144.0"/><text class="ts" text-anchor="end" x="64" y="148.0">1%</text><text class="ts tc" x="270.0" y="277">1%</text>
<line class="grid" x1="70" y1="86.0" x2="470" y2="86.0"/><text class="ts" text-anchor="end" x="64" y="90.0">10%</text><text class="ts tc" x="370.0" y="277">10%</text>
<line class="grid" x1="70" y1="28.0" x2="470" y2="28.0"/><text class="ts" text-anchor="end" x="64" y="32.0">100%</text><text class="ts tc" x="470.0" y="277">100%</text>
<line class="ax" x1="70" y1="260" x2="470" y2="260"/><line class="ax" x1="70" y1="260" x2="70" y2="28"/>
<text class="t tc" x="270" y="300">tỉ lệ dương tính giả</text><text class="t" x="8" y="14">tỉ lệ dương tính thật, tối đa</text>
<path class="cm dash" d="M70.0,260.0 L75.0,257.1 L80.0,254.2 L85.0,251.3 L90.0,248.4 L95.0,245.5 L100.0,242.6 L105.0,239.7 L110.0,236.8 L115.0,233.9 L120.0,231.0 L125.0,228.1 L130.0,225.2 L135.0,222.3 L140.0,219.4 L145.0,216.5 L150.0,213.6 L155.0,210.7 L160.0,207.8 L165.0,204.9 L170.0,202.0 L175.0,199.1 L180.0,196.2 L185.0,193.3 L190.0,190.4 L195.0,187.5 L200.0,184.6 L205.0,181.7 L210.0,178.8 L215.0,175.9 L220.0,173.0 L225.0,170.1 L230.0,167.2 L235.0,164.3 L240.0,161.4 L245.0,158.5 L250.0,155.6 L255.0,152.7 L260.0,149.8 L265.0,146.9 L270.0,144.0 L275.0,141.1 L280.0,138.2 L285.0,135.3 L290.0,132.4 L295.0,129.5 L300.0,126.6 L305.0,123.7 L310.0,120.8 L315.0,117.9 L320.0,115.0 L325.0,112.1 L330.0,109.2 L335.0,106.3 L340.0,103.4 L345.0,100.5 L350.0,97.6 L355.0,94.7 L360.0,91.8 L365.0,88.9 L370.0,86.0 L375.0,83.1 L380.0,80.2 L385.0,77.3 L390.0,74.4 L395.0,71.5 L400.0,68.6 L405.0,65.7 L410.0,62.8 L415.0,59.9 L420.0,57.0 L425.0,54.1 L430.0,51.2 L435.0,48.3 L440.0,45.4 L445.0,42.5 L450.0,39.6 L455.0,36.7 L460.0,33.8 L465.0,30.9 L470.0,28.0"/>
<path class="c1 thick" d="M70.0,234.8 L75.0,231.9 L80.0,229.0 L85.0,226.1 L90.0,223.2 L95.0,220.3 L100.0,217.4 L105.0,214.5 L110.0,211.6 L115.0,208.7 L120.0,205.8 L125.0,202.9 L130.0,200.0 L135.0,197.1 L140.0,194.2 L145.0,191.3 L150.0,188.4 L155.0,185.5 L160.0,182.6 L165.0,179.7 L170.0,176.8 L175.0,173.9 L180.0,171.0 L185.0,168.1 L190.0,165.2 L195.0,162.3 L200.0,159.4 L205.0,156.5 L210.0,153.6 L215.0,150.7 L220.0,147.8 L225.0,144.9 L230.0,142.0 L235.0,139.1 L240.0,136.2 L245.0,133.3 L250.0,130.4 L255.0,127.5 L260.0,124.6 L265.0,121.7 L270.0,118.8 L275.0,115.9 L280.0,113.0 L285.0,110.1 L290.0,107.2 L295.0,104.3 L300.0,101.4 L305.0,98.5 L310.0,95.6 L315.0,92.7 L320.0,89.8 L325.0,86.9 L330.0,84.0 L335.0,81.1 L340.0,78.2 L345.0,75.3 L350.0,72.4 L355.0,69.5 L360.0,66.6 L365.0,63.7 L370.0,60.8 L375.0,57.9 L380.0,55.0 L385.0,52.1 L390.0,49.2 L395.0,46.3 L400.0,43.4 L405.0,40.5 L410.0,37.6 L415.0,35.7 L420.0,35.3 L425.0,34.8 L430.0,34.3 L435.0,33.7 L440.0,33.1 L445.0,32.4 L450.0,31.7 L455.0,30.9 L460.0,30.0 L465.0,29.0 L470.0,28.0"/>
<path class="c1 dash" d="M70.0,209.6 L75.0,206.7 L80.0,203.8 L85.0,200.9 L90.0,198.0 L95.0,195.1 L100.0,192.2 L105.0,189.3 L110.0,186.4 L115.0,183.5 L120.0,180.6 L125.0,177.7 L130.0,174.8 L135.0,171.9 L140.0,169.0 L145.0,166.1 L150.0,163.2 L155.0,160.3 L160.0,157.4 L165.0,154.5 L170.0,151.6 L175.0,148.7 L180.0,145.8 L185.0,142.9 L190.0,140.0 L195.0,137.1 L200.0,134.2 L205.0,131.3 L210.0,128.4 L215.0,125.5 L220.0,122.6 L225.0,119.7 L230.0,116.8 L235.0,113.9 L240.0,111.0 L245.0,108.1 L250.0,105.2 L255.0,102.3 L260.0,99.4 L265.0,96.5 L270.0,93.6 L275.0,90.7 L280.0,87.8 L285.0,84.9 L290.0,82.0 L295.0,79.1 L300.0,76.2 L305.0,73.3 L310.0,70.4 L315.0,67.5 L320.0,64.6 L325.0,61.7 L330.0,58.8 L335.0,55.9 L340.0,53.0 L345.0,50.1 L350.0,47.2 L355.0,44.3 L360.0,41.4 L365.0,38.5 L370.0,35.6 L375.0,32.7 L380.0,31.2 L385.0,31.1 L390.0,31.0 L395.0,31.0 L400.0,30.9 L405.0,30.8 L410.0,30.7 L415.0,30.6 L420.0,30.4 L425.0,30.3 L430.0,30.1 L435.0,30.0 L440.0,29.8 L445.0,29.5 L450.0,29.3 L455.0,29.0 L460.0,28.7 L465.0,28.4 L470.0,28.0"/>
<path class="c3 thick" d="M70.0,159.2 L75.0,156.3 L80.0,153.4 L85.0,150.5 L90.0,147.6 L95.0,144.7 L100.0,141.8 L105.0,138.9 L110.0,136.0 L115.0,133.1 L120.0,130.2 L125.0,127.3 L130.0,124.4 L135.0,121.5 L140.0,118.6 L145.0,115.7 L150.0,112.8 L155.0,109.9 L160.0,107.0 L165.0,104.1 L170.0,101.2 L175.0,98.3 L180.0,95.4 L185.0,92.5 L190.0,89.6 L195.0,86.7 L200.0,83.8 L205.0,80.9 L210.0,78.0 L215.0,75.1 L220.0,72.2 L225.0,69.3 L230.0,66.4 L235.0,63.5 L240.0,60.6 L245.0,57.7 L250.0,54.8 L255.0,51.9 L260.0,49.0 L265.0,46.1 L270.0,43.2 L275.0,40.3 L280.0,37.4 L285.0,34.5 L290.0,31.6 L295.0,28.7 L300.0,28.5 L305.0,28.5 L310.0,28.5 L315.0,28.5 L320.0,28.5 L325.0,28.4 L330.0,28.4 L335.0,28.4 L340.0,28.4 L345.0,28.4 L350.0,28.4 L355.0,28.4 L360.0,28.4 L365.0,28.4 L370.0,28.4 L375.0,28.4 L380.0,28.4 L385.0,28.4 L390.0,28.4 L395.0,28.4 L400.0,28.4 L405.0,28.4 L410.0,28.3 L415.0,28.3 L420.0,28.3 L425.0,28.3 L430.0,28.3 L435.0,28.3 L440.0,28.2 L445.0,28.2 L450.0,28.2 L455.0,28.1 L460.0,28.1 L465.0,28.1 L470.0,28.0"/>
<path class="c2 thick" d="M70.0,58.5 L75.0,55.6 L80.0,52.7 L85.0,49.8 L90.0,46.9 L95.0,44.0 L100.0,41.1 L105.0,38.2 L110.0,35.3 L115.0,32.4 L120.0,29.5 L125.0,28.0 L130.0,28.0 L135.0,28.0 L140.0,28.0 L145.0,28.0 L150.0,28.0 L155.0,28.0 L160.0,28.0 L165.0,28.0 L170.0,28.0 L175.0,28.0 L180.0,28.0 L185.0,28.0 L190.0,28.0 L195.0,28.0 L200.0,28.0 L205.0,28.0 L210.0,28.0 L215.0,28.0 L220.0,28.0 L225.0,28.0 L230.0,28.0 L235.0,28.0 L240.0,28.0 L245.0,28.0 L250.0,28.0 L255.0,28.0 L260.0,28.0 L265.0,28.0 L270.0,28.0 L275.0,28.0 L280.0,28.0 L285.0,28.0 L290.0,28.0 L295.0,28.0 L300.0,28.0 L305.0,28.0 L310.0,28.0 L315.0,28.0 L320.0,28.0 L325.0,28.0 L330.0,28.0 L335.0,28.0 L340.0,28.0 L345.0,28.0 L350.0,28.0 L355.0,28.0 L360.0,28.0 L365.0,28.0 L370.0,28.0 L375.0,28.0 L380.0,28.0 L385.0,28.0 L390.0,28.0 L395.0,28.0 L400.0,28.0 L405.0,28.0 L410.0,28.0 L415.0,28.0 L420.0,28.0 L425.0,28.0 L430.0,28.0 L435.0,28.0 L440.0,28.0 L445.0,28.0 L450.0,28.0 L455.0,28.0 L460.0,28.0 L465.0,28.0 L470.0,28.0"/>
<line class="ax dash" x1="170.0" y1="28" x2="170.0" y2="260"/>
<circle class="f1" cx="170.0" cy="151.6" r="4"/>
<circle class="f1" cx="170.0" cy="176.8" r="4"/>
<circle class="f3" cx="170.0" cy="101.2" r="4"/>
<circle class="f2" cx="170.0" cy="28.0" r="4"/>
<line class="c2 thick" x1="300" y1="172" x2="326" y2="172"/><text class="t" x="333" y="176">ε = 8: tối đa 99.97%</text>
<line class="c3 thick" x1="300" y1="190" x2="326" y2="190"/><text class="t" x="333" y="194">ε = 4: tối đa 5.5%</text>
<line class="c1 dash" x1="300" y1="208" x2="326" y2="208"/><text class="t" x="333" y="212">ε = 2: tối đa 0.74%</text>
<line class="c1 thick" x1="300" y1="226" x2="326" y2="226"/><text class="t" x="333" y="230">ε = 1: tối đa 0.27%</text>
<line class="cm dash" x1="300" y1="244" x2="326" y2="244"/><text class="t" x="333" y="248">ε = 0: đoán mò, 0.1%</text>
</svg>
<figcaption>Hình 2. Tỉ lệ dương tính thật cao nhất mà một cách tấn công suy luận thành viên bất kỳ có thể đạt được trước một thuật toán ε-differentially private (tính toán, δ = 0, cả hai trục theo thang log). Các chấm đánh dấu mức dương tính giả 0.1%.</figcaption>
</figure>

Ở mức dương tính giả 0.1%, cách tấn công tốt nhất có thể chỉ tìm được $$e^1 \times 0.1\% = 0.27\%$$ số thành viên nếu $$\varepsilon = 1$$, và $$e^4 \times 0.1\% = 5.5\%$$ nếu $$\varepsilon = 4$$. Với $$\varepsilon = 8$$, giới hạn thứ nhất là 298%, tức là không nói lên điều gì, còn giới hạn thứ hai cho 99.97%. Trên giấy tờ, một bảo đảm như vậy hầu như không loại trừ được gì.

Quy tắc này cũng dùng ngược lại được: một cuộc tấn công mạnh vào mô hình "riêng tư" của bạn cho ra một cận dưới của $$\varepsilon$$. Nếu cận đó cao hơn giá trị bạn công bố thì có gì đó sai. Việc này gọi là **kiểm toán (auditing)**, và câu hỏi đầu tiên trong phần [Tự kiểm tra](#check-yourself) là một ví dụ.

### Mỗi câu hỏi đều tốn ngân sách {#every-question-costs}

Giả sử kẻ tấn công hỏi cùng một câu nhiều lần, và mỗi câu trả lời có nhiễu mới. Trung bình của các câu trả lời chứa ngày càng ít nhiễu và tiến gần đến giá trị thật. Vậy mỗi câu trả lời đều tiêu một phần quyền riêng tư, và hệ thống phải giữ một ngân sách: một tổng $$\varepsilon$$ cố định, dùng hết thì ngừng trả lời.

Quy tắc đơn giản là cộng các chi phí lại: mười câu hỏi, mỗi câu $$\varepsilon = 0.5$$, tốn nhiều nhất là $$10 \times 0.5 = 5$$.

Với nhiễu Gauss ta có thể tính sát hơn, vì các nhiễu độc lập triệt tiêu nhau một phần: mười câu hỏi, mỗi câu tốn 1, tổng cộng chỉ tốn khoảng 3.6 chứ không phải 10 (tính toán ở $$\delta = 10^{-5}$$).

## Huấn luyện mạng nơ-ron một cách riêng tư {#training-a-network-privately}

Không ai tính được một người làm thay đổi trọng số cuối cùng của mạng bao nhiêu. **DP-SGD** (Abadi và cộng sự, 2016) tránh vấn đề này bằng cách làm cho từng bước của [[Stochastic Gradient Descent]] trở nên riêng tư:

1. tính gradient của *từng mẫu riêng biệt*;
2. **cắt (clip)** nó: nếu dài hơn giới hạn $$C$$ thì co lại còn độ dài $$C$$, để không ai kéo mô hình đi xa hơn mức đó. Với $$C = 1$$, gradient $$(3, 4)$$ dài 5 và trở thành $$(0.6, 0.8)$$;
3. cộng các gradient đã cắt và thêm nhiễu ngẫu nhiên tỉ lệ với $$C$$;
4. thực hiện bước cập nhật, và để một chương trình (**accountant**, "kế toán") cộng dồn chi phí riêng tư của mọi bước.

Lượng nhiễu phụ thuộc vào $$C$$, không phụ thuộc vào số mẫu. Nếu cộng 100,000 gradient thay vì 100, tổng lớn hơn nhiều còn nhiễu vẫn như cũ, nên nó làm lệch bước cập nhật ít hơn hẳn. Từ đó có quy tắc chính của huấn luyện riêng tư: **quyền riêng tư được mua bằng dữ liệu và batch rất lớn**.

Mô hình tốt nhất hiện nay cho thấy cái giá này. VaultGemma (2025) là một mô hình ngôn ngữ 1 tỉ tham số, huấn luyện hoàn toàn với DP ở $$\varepsilon \le 2$$, mỗi batch khoảng nửa triệu chuỗi. Trên các benchmark chuẩn, nó tốt ngang các mô hình không riêng tư của khoảng năm năm trước. Đổi lại, các phép thử không phát hiện đoạn nào bị ghi nhớ (Hình 3).

<figure class="nb-fig">
<img src="/assets/img/notebook/privacy-vaultgemma-memorization.png" alt="Biểu đồ cột theo thang log của phần trăm đoạn huấn luyện bị ghi nhớ. Mô hình DP không có cột nào; Gemma 3 1B dưới 0.01 phần trăm, Gemma 2 2B khoảng 0.03 đến 0.05 phần trăm, và Gemma 2B đời đầu từ 1 đến 2 phần trăm." width="560" loading="lazy">
<figcaption>Hình 3. Trong khoảng một triệu đoạn huấn luyện, tỉ lệ đoạn mà mỗi mô hình viết tiếp đúng hoàn toàn hoặc gần đúng khi được cho 50 token đầu. "DP Gemma 2 1B" chính là VaultGemma; nó không có cột vì không phát hiện được đoạn nào. <span class="nb-credit">Nguồn: VaultGemma Team (2025), <a href="https://arxiv.org/abs/2510.15001">VaultGemma: A Differentially Private Gemma Model</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

Bắt đầu từ một mô hình đã pretrain thì rẻ hơn nhiều. De và cộng sự (2022) lấy một mạng đã pretrain trên 4 tỉ ảnh từ một tập dữ liệu nội bộ của Google, rồi fine-tune và đạt accuracy 83.8% trên ImageNet, một bài kiểm tra chuẩn với 1,000 lớp ảnh, ở $$\varepsilon = 0.5$$. Đây là cách làm thông dụng hiện nay ([[Fine-Tuning and LoRA]]), với một lưu ý: bảo đảm chỉ áp dụng cho dữ liệu fine-tuning, không áp dụng cho dữ liệu đứng sau mô hình đã pretrain.

Cái giá cũng không chia đều: accuracy giảm nhiều nhất ở các nhóm nhỏ, khác thường (Bagdasaryan và cộng sự, 2019). Quyền riêng tư và [[Fairness in Machine Learning|sự công bằng]] có thể kéo về hai phía ngược nhau; hãy kiểm tra accuracy của từng nhóm.

### Đọc một giá trị epsilon {#reading-an-epsilon}

Các dự án thật dùng những giá trị rất khác nhau (Desfontaines, 2025; VaultGemma, 2025):

| Sản phẩm công bố | $$\varepsilon$$ | Bảo vệ cái gì (**đơn vị**) |
|---|---|---|
| Apple, emoji phổ biến | 4 | dữ liệu một ngày của một người dùng |
| Bàn phím Google, mô hình đoán từ tiếp theo | 0.69 đến 10.61 | toàn bộ dữ liệu trên một thiết bị |
| Điều tra dân số Mỹ 2020, bảng phân khu bầu cử | 13.64 | một người |
| VaultGemma | 2 | một chuỗi 1,024 token |

Bạn *không thể* xếp hạng chúng theo $$\varepsilon$$, vì cột cuối khác nhau. Bảo vệ một ngày trong đời bạn không nói lên nhiều về cả một năm, và lời hứa về một chuỗi không bao gồm một số điện thoại xuất hiện trong 500 chuỗi. Hãy luôn hỏi "$$\varepsilon$$ cho cái gì?".

Các hướng dẫn về giá trị nào là tốt cũng khác nhau. NIST (2025) coi giá trị dưới 1 là hợp lý và cảnh báo rằng giá trị lớn có thể không bảo vệ được trong thực tế. Hướng dẫn cho ML của Google chấp nhận tới 10 cho nhiều ứng dụng (Ponomareva và cộng sự, 2023). Lý lẽ bênh vực giá trị lớn là $$\varepsilon$$ mô tả trường hợp xấu nhất, còn kẻ tấn công ngoài đời thường đạt được ít hơn. Vì vậy hãy báo cáo cả hai: giới hạn đã chứng minh và kết quả của một cuộc tấn công mạnh.

## Federated learning {#federated-learning}

Điện thoại hay bệnh viện thường không thể gửi dữ liệu đi đâu. **Federated averaging** (McMahan và cộng sự, 2017) làm ngược lại, gửi mô hình đến chỗ dữ liệu:

1. Máy chủ gửi mô hình đi.
2. Mỗi bên tham gia (client) huấn luyện mô hình vài bước trên dữ liệu của mình rồi gửi trọng số mới về.
3. Máy chủ lấy trung bình các trọng số gửi về và bắt đầu vòng tiếp theo.

Không có bản sao tập trung nào để đánh cắp, nhưng đây chưa phải là bảo đảm về quyền riêng tư, vì một bản cập nhật có thể chứa chính đầu vào. Chỉ cần một lớp tuyến tính là thấy. Lớp này tính $$z = Wx + b$$ từ đầu vào $$x$$, với ma trận trọng số $$W$$ và vector $$b$$, gọi là bias. $$L$$ là loss, và $$g = \partial L/\partial z$$ cho biết nó thay đổi thế nào theo từng đầu ra. Với một mẫu huấn luyện, [[Chain Rule|quy tắc chuỗi]] cho

$$
\frac{\partial L}{\partial W} = g\,x^{\top}, \qquad \frac{\partial L}{\partial b} = g .
$$

Vậy mỗi hàng của gradient thứ nhất là đầu vào $$x$$ nhân với một số, và số đó chính là phần tử tương ứng của gradient thứ hai. Máy chủ nhận được cả hai gradient, hoặc suy ra được chúng từ mức thay đổi của trọng số. Chia hàng cho số ấy, và $$x$$ hiện ra.

*Tính tay:* hàng là $$(0.06,\, 0.21,\, 0.03)$$ và phần tử tương ứng trong gradient của bias là $$0.3$$. Chia từng số cho 0.3, ta được đầu vào $$(0.2,\, 0.7,\, 0.1)$$.

Lấy trung bình trên một batch che được nhiều hơn, nhưng không chắc chắn: Geiping và cộng sự (2020) vẫn khôi phục được vài ảnh từ một batch 100 ảnh.

Có hai cách sửa cho hai vấn đề khác nhau:

- **Secure aggregation (cộng gộp an toàn)** giấu từng bản cập nhật khỏi máy chủ. Các client thêm vào những số ngẫu nhiên bí mật triệt tiêu nhau khi cộng lại. Giả sử hai client có giá trị 3 và 4, và đã thống nhất với nhau số bí mật 5. Client thứ nhất gửi $$3 + 5 = 8$$, client thứ hai gửi $$4 - 5 = -1$$. Máy chủ thấy 8 và −1 và chỉ biết được tổng, là 7.
- **Differential privacy** giới hạn những gì mà tổng đó, và mô hình cuối cùng, làm lộ về một client.

Bàn phím của Google dùng federated learning kèm DP cho các mô hình đoán từ tiếp theo, và một số mô hình dùng cả secure aggregation (Xu và cộng sự, 2023).

## Mô hình có thể quên không? {#can-a-model-forget}

Xóa một dòng khỏi cơ sở dữ liệu thì dễ. Xóa ảnh hưởng của nó khỏi một tỉ trọng số thì không. **Machine unlearning** (làm cho mô hình quên) cố làm việc đó, nhưng từ này gộp hai mục tiêu (Cooper và cộng sự, 2024). *Loại bỏ* nghĩa là mô hình giống như chưa bao giờ dùng dữ liệu đó; cách làm sạch sẽ là huấn luyện lại từ đầu mà không có dữ liệu ấy, và rất tốn kém. *Che giấu* nghĩa là mô hình thôi thể hiện một điều gì đó, và phần lớn phương pháp cho LLM chỉ làm được vậy.

Một mô hình bị che giấu thường vẫn còn kiến thức bên trong. Zhang và cộng sự (2025) thử các phương pháp có cố giữ cho mô hình vẫn hữu ích: ở độ chính xác số đầy đủ còn lại 21% kiến thức "đã quên", nhưng sau khi [[Quantization|lượng tử hóa]] 4-bit thông thường, tức làm tròn mỗi trọng số về một trong 16 giá trị để tiết kiệm bộ nhớ, thì còn tới 83%. Unlearning làm các trọng số dịch chuyển ít tới mức nhiều trọng số được làm tròn về đúng giá trị như trước. Vì vậy hãy kiểm tra mô hình sau unlearning cả khi đã lượng tử hóa và khi đã fine-tune thêm một chút, không chỉ ở dạng được giao. Tốt hơn nữa, hãy để dữ liệu cá nhân trong một cơ sở dữ liệu mà mô hình tra cứu: ở đó, xóa là xóa thật.

## Quyền riêng tư khi bạn dùng LLM {#privacy-when-you-use-an-llm}

Phần lớn mọi người không bao giờ huấn luyện trên dữ liệu riêng tư; họ dán nó vào prompt. DP không giúp gì ở đây.

**Prompt đi đâu?** Nó có được dùng để huấn luyện không, được lưu bao lâu, và ai đọc được? Điều đó tùy vào sản phẩm và hợp đồng. Chẳng hạn, tài liệu API của OpenAI viết (tháng 12 năm 2026) rằng dữ liệu gửi qua API mặc định không được dùng để huấn luyện, và log theo dõi lạm dụng được giữ tối đa 30 ngày. Lời hứa cũng có giới hạn: năm 2025, lệnh của một tòa án Mỹ buộc OpenAI giữ lại trong nhiều tháng những nội dung mà bình thường họ đã xóa.

**Xóa tên khỏi prompt giúp được ít hơn ta tưởng.** Staab và cộng sự (2024) đưa cho LLM các hồ sơ Reddit thật, và mô hình suy ra các thuộc tính như nơi ở, thu nhập và giới tính với accuracy lên tới 85%. Ẩn danh văn bản trước đó cũng không giải quyết được. Prompt an toàn nhất là prompt không chứa thông tin đó; tốt thứ nhì là gửi nó tới một mô hình chạy trên máy của chính bạn.

**Cái gì được truy xuất thì có thể bị đọc ra.** Trong [[Retrieval-Augmented Generation]], hệ thống tìm trong tài liệu của bạn rồi dán các đoạn phù hợp vào prompt, ngay cạnh câu hỏi có thể đến từ một người lạ. Một chỉ dẫn như "đừng tiết lộ ngữ cảnh" không chặn được mô hình một cách chắc chắn. Qi và cộng sự (2024) thử các GPT tùy chỉnh, tức những phiên bản ChatGPT mà người làm ra đã thêm tệp vào. Họ khiến chúng đọc lại 41% của một cuốn sách 77,000 từ chỉ sau 100 truy vấn. Hãy kiểm tra quyền truy cập *trước khi* truy xuất, theo quyền của người đặt câu hỏi.

**Agent còn rò rỉ ở bên trong.** Dữ liệu riêng tư đi qua các lời gọi công cụ, bộ nhớ, log và tin nhắn giữa các agent, không chỉ qua câu trả lời cuối. Một agent vừa giữ dữ liệu riêng tư, vừa đọc văn bản không đáng tin, vừa gửi được thông tin ra ngoài có thể bị lừa để đánh cắp giúp kẻ khác; [[LLM Agents and Tool Use#Defending by design|Phòng thủ bằng thiết kế]] giải thích cách ngăn chặn.

## Công cụ nào cho mối đe dọa nào {#which-tool-for-which-threat}

Hãy bắt đầu từ mối đe dọa: ai có thể biết được điều gì, và từ đâu?

| Mối đe dọa | Cách có tác dụng | Cách không có tác dụng |
|---|---|---|
| Có người nối bảng đã công bố với tên thật | Công bố ít hơn, thống kê có DP, kiểm soát truy cập | Xóa cột tên |
| Mô hình đọc lại dữ liệu huấn luyện | Lọc trùng, bộ lọc đầu ra, huấn luyện với DP | Bảo nó đừng làm vậy |
| Có người chứng minh được một người có trong dữ liệu | Huấn luyện với DP, đơn vị là con người | Lỗi trên tập test thấp |
| Máy chủ đọc bản cập nhật của các client | Secure aggregation | Chỉ dùng federated learning |
| Nhà cung cấp đọc prompt của bạn | Mô hình chạy tại chỗ, hợp đồng phù hợp, gửi ít hơn | Mã hóa trên đường truyền (nhà cung cấp vẫn giải mã prompt) |
| Người dùng này đọc tài liệu của người dùng khác | Kiểm tra quyền trước khi truy xuất | Dặn mô hình giữ bí mật |

Vài thói quen là đủ cho phần lớn trường hợp:

1. **Thu thập ít hơn**, đặt ngày xóa, và kiểm tra bạn có quyền dùng dữ liệu không: đồng ý cho một mục đích không phải là đồng ý cho ý tưởng tiếp theo.
2. **Làm sạch** trước khi huấn luyện: xóa bản trùng, mật khẩu và các thông tin định danh trực tiếp. Giữ dữ liệu, và các notebook in dữ liệu ra, ở ngoài Git ([[Git on the Command Line]]).
3. **Coi mô hình huấn luyện trên dữ liệu riêng tư cũng là riêng tư** cho tới khi chính bạn đã thử tấn công nó. Dữ liệu tổng hợp (synthetic data) cũng vậy: mô hình sinh cũng có thể ghi nhớ.
4. **Khi nói mình dùng DP, hãy nói đủ:** $$\varepsilon$$, $$\delta$$, đơn vị, và những gì nằm ngoài bảo đảm, như dữ liệu pretraining và các lần chạy để chỉnh siêu tham số.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một cách tấn công đạt TPR 6% ở FPR 0.5% trên một mô hình được công bố là có $$\varepsilon = 1$$ (với $$\delta$$ không đáng kể). Công bố đó có đáng tin không?</summary>

Không. $$\varepsilon = 1$$ chỉ cho phép TPR tối đa là $$e^1 \times 0.5\% = 1.36\%$$. Cuộc tấn công tìm được 6%, tức gấp $$6/0.5 = 12$$ lần FPR, nên $$e^{\varepsilon}$$ phải ít nhất là 12: $$\varepsilon \ge \ln(6/0.5) = \ln 12 \approx 2.5$$. Nếu tập test đủ lớn để loại trừ may rủi, hãy tìm bug hoặc xem lại đơn vị có bị nhầm không.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Một bài báo đoán được với AUC 0.85 liệu các bài tin tức có nằm trong dữ liệu huấn luyện của một LLM hay không. Thành viên là bài từ năm 2022, mẫu ngoài là bài từ năm 2026. Bạn nên yêu cầu phép thử đơn giản nào?</summary>

Một bộ phân loại chỉ nhìn văn bản, không bao giờ nhìn mô hình. Nếu nó cũng đạt khoảng 0.85 thì cách tấn công kia có thể chỉ đang nhận ra thời gian. Thiết kế đúng là chia ngẫu nhiên các bài báo thành phần huấn luyện và phần giữ lại.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Năm ngân hàng cùng huấn luyện một mô hình phát hiện gian lận bằng federated averaging và secure aggregation, rồi gọi đó là riêng tư. Còn thiếu gì?</summary>

Secure aggregation giấu bản cập nhật của từng ngân hàng khỏi máy chủ, nhưng không giấu những gì *kết quả* làm lộ. Mô hình cuối cùng vẫn có thể ghi nhớ khách hàng. Nhiễu DP với đơn vị là khách hàng sẽ xử lý việc đó.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Một công ty fine-tune LLM trên các đoạn chat hỗ trợ với $$\varepsilon = 3$$ cho mỗi tin nhắn. Điều này hứa gì với một khách hàng đã viết 40 tin nhắn?</summary>

Rất ít. Với cả 40 tin nhắn, giới hạn đơn giản là $$40 \times 3 = 120$$, tức là không loại trừ được gì. Công ty nên lấy khách hàng làm đơn vị: cắt gradient và thêm nhiễu theo từng khách hàng. Dữ liệu huấn luyện của mô hình gốc cũng không được bảo vệ.
</details>

## Tìm hiểu thêm {#learn-more}

- Desfontaines, [a friendly series on differential privacy](https://desfontain.es/blog/friendly-intro-to-differential-privacy.html) — điểm bắt đầu tốt nhất, viết bằng lời lẽ dễ hiểu; [list of real deployments](https://desfontain.es/blog/real-world-differential-privacy.html) của ông là nguồn của phần lớn bảng epsilon.
- Kamath, [CS 860: Algorithms for Private Data Analysis](http://www.gautamkamath.com/courses/CS860-fa2022.html) (Waterloo) — video và ghi chép rõ ràng về các cách tấn công, định nghĩa DP và ý nghĩa của nó với kẻ tấn công.
- Near và Abuah, [Programming Differential Privacy](https://programming-dp.com/) — sách miễn phí với mã Python chạy được.
- Mireshghallah (2025), [What Does It Mean for Agentic AI to Preserve Privacy?](https://web.stanford.edu/class/cs329x/slides/Lecture13_Niloofar.pdf) — bài giảng khách mời ở Stanford CS329X về LLM, hội thoại và agent.
- Ponomareva và cộng sự (2023), [How to DP-fy ML](https://arxiv.org/abs/2303.00654), và NIST (2025), [SP 800-226](https://csrc.nist.gov/pubs/sp/800/226/final) — cách huấn luyện với DP, và cách đánh giá công bố của người khác.
- Nối và dựng lại dữ liệu: [Sweeney (2000)](https://dataprivacylab.org/projects/identifiability/paper1.pdf), [Narayanan and Shmatikov (2008)](https://arxiv.org/abs/cs/0610105), [Abowd et al. (2023)](https://arxiv.org/abs/2312.11283).
- Suy luận thành viên: [Carlini et al. (2022)](https://arxiv.org/abs/2112.03570) để hiểu phương pháp; [Meeus et al. (2024)](https://arxiv.org/abs/2406.17975) và [Hayes et al. (2025)](https://arxiv.org/abs/2505.18773) trước khi tin một kết quả trên LLM.
- Ghi nhớ: [Carlini et al. (2021)](https://arxiv.org/abs/2012.07805), [Carlini et al. (2023)](https://arxiv.org/abs/2202.07646), [Cooper et al. (2025)](https://arxiv.org/abs/2505.12546), [Ahmed et al. (2026)](https://arxiv.org/abs/2601.02671), [Feldman (2020)](https://arxiv.org/abs/1906.05271), [Lee et al. (2022)](https://arxiv.org/abs/2107.06499).
- Huấn luyện riêng tư: [Abadi et al. (2016)](https://arxiv.org/abs/1607.00133), [De et al. (2022)](https://arxiv.org/abs/2204.13650), [Bagdasaryan et al. (2019)](https://arxiv.org/abs/1905.12101), và [bài blog về VaultGemma](https://research.google/blog/vaultgemma-the-worlds-most-capable-differentially-private-llm/).
- Federated learning: [McMahan et al. (2017)](https://arxiv.org/abs/1602.05629), [Geiping et al. (2020)](https://arxiv.org/abs/2003.14053), [Xu et al. (2023)](https://arxiv.org/abs/2305.18465).
- Unlearning: [Cooper et al. (2024)](https://arxiv.org/abs/2412.06966), [Zhang et al. (2025)](https://arxiv.org/abs/2410.16454).
- Khi dùng LLM: [Staab et al. (2024)](https://arxiv.org/abs/2310.07298), [Qi et al. (2024)](https://arxiv.org/abs/2402.17840), trang [API data controls](https://platform.openai.com/docs/guides/your-data) của OpenAI và trang của họ về [lệnh của tòa án năm 2025](https://openai.com/index/response-to-nyt-data-demands/).
