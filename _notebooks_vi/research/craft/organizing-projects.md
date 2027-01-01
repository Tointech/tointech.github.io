---
title: Organizing a Research Project
subtitle: "Tổ chức code và thí nghiệm cho một dự án nghiên cứu"
updated: 2027-01-01
subcategory: craft
order: 3
tags: [experiments, workflow, code]
aliases: [Project Structure, Organizing Code, Research Code]
---
> **Vì sao quan trọng?** Một dự án nghiên cứu có thể thất bại lặng lẽ theo hai cách. Hoặc nó mất ba tháng xây một thứ mà ý tưởng chính có thể kiểm tra trong ba ngày. Hoặc nó kết thúc bằng một bảng số mà không ai, kể cả tác giả, làm lại được. Tổ chức tốt giúp tránh cả hai. Nó cho biết câu hỏi nào cần trả lời trước, và giữ được đường đi từ mỗi con số ngược về code, dữ liệu và quyết định đứng sau nó.

**Cần biết trước:** [[Git on the Command Line]] · [[Experiment Tracking and Reproducibility]]<br>**Đọc tiếp:** [[Debugging Training]] · [[Hyperparameter Tuning]] · [[Reading Papers]]
{: .nb-path}

## Làm trước những việc rủi ro mà rẻ {#do-the-risky-cheap-things-first}
Kế hoạch tự nhiên đi theo mạch của bài báo cuối cùng: thu thập dữ liệu, dựng baseline, thêm ý tưởng, chạy ở quy mô đầy đủ. Đây thường là thứ tự tốn kém nhất, vì phần dễ thất bại nhất lại đến muộn.

Môn học về cách làm nghiên cứu khoa học máy tính của Stanford, [CS197](https://web.stanford.edu/class/cs197/index.html), dạy một thói quen khác, gọi là **vectoring** (chọn hướng đi). Hãy liệt kê những gì bạn chưa biết. Tự hỏi điều chưa biết nào sẽ gây hại nhất nếu câu trả lời là xấu. Biến nó thành một câu hỏi trả lời được trong một hai tuần, và hoãn phần còn lại. Sau đó chọn lại.

Chỉ phần lõi của câu hỏi đó phải làm thật. Mọi thứ xung quanh có thể mượn, làm giả hoặc cắt bớt. Giả sử ý tưởng là kết hợp âm thanh và video để phát hiện sự kiện. Câu hỏi "kết hợp hai nguồn có cho nhiều thông tin hơn từng nguồn riêng lẻ không?" chỉ cần vài trăm đoạn clip với đặc trưng có sẵn. Nó không cần một data loader nhanh hay toàn bộ tập dữ liệu.

**Tính tay.** Bài giảng của Jacob Steinhardt về [nghiên cứu như một quá trình ra quyết định ngẫu nhiên](https://cs.stanford.edu/~jsteinhardt/ResearchasaStochasticDecisionProcess.html) biến điều này thành một phép tính. Việc nào cũng phải thành công, và ta dừng lại ở thất bại đầu tiên. Các con số ở đây là tự đặt.

| Việc | Số ngày | Xác suất thành công |
|---|---|---|
| A. Xin phép và làm sạch toàn bộ dữ liệu | 10 | 0.9 |
| B. Tái lập baseline | 4 | 0.8 |
| C. Ý tưởng cho tín hiệu trên một tập con công khai nhỏ | 3 | 0.4 |
| D. Huấn luyện quy mô đầy đủ thành công (cần A) | 15 | 0.7 |

Ta chỉ tốn công cho một việc nếu đến được nó, và chỉ đến được nó nếu mọi việc trước đó đều thành công. Vậy chi phí kỳ vọng của một việc là thời gian của nó nhân với xác suất đến được nó. Theo thứ tự A, B, C, D:

| Việc | Xác suất đến được | Chi phí kỳ vọng (ngày) |
|---|---|---|
| A | 1 | $$1 \times 10 = 10$$ |
| B | 0.9 | $$0.9 \times 4 = 3.6$$ |
| C | $$0.9 \times 0.8 = 0.72$$ | $$0.72 \times 3 \approx 2.2$$ |
| D | $$0.72 \times 0.4 = 0.288$$ | $$0.288 \times 15 \approx 4.3$$ |

Tổng cộng là 20.1 ngày. Giờ hãy đưa việc C, vừa rẻ vừa rủi ro, lên đầu, theo thứ tự C, B, A, D. Ta chỉ đến được B với xác suất 0.4, và đến được việc dài A chỉ với xác suất $$0.4 \times 0.8 = 0.32$$:

$$
3 + 0.4 \cdot 4 + 0.32 \cdot 10 + 0.288 \cdot 15 = 12.1 \text{ days}.
$$

Xác suất để mọi thứ đều thành công vẫn như nhau, khoảng 0.20. Thứ tự thứ hai rẻ hơn vì giờ đây thất bại thường đến trước khi ta tốn 10 ngày cho A (Hình 1).

<figure class="nb-fig">
<svg viewBox="0 0 680 336" width="680" role="img" aria-label="Hai biểu đồ bậc thang của cùng bốn việc. Theo thứ tự dự định A, B, C, D, diện tích tô màu là 20.1 ngày kỳ vọng. Theo thứ tự C, B, A, D, nó là 12.1.">
  <text class="tb" x="64" y="14">Thứ tự dự định: 20.1 ngày kỳ vọng</text>
  <path class="grid" d="M64 126H624"/><text class="ts" x="56" y="130" text-anchor="end">0</text>
  <path class="grid" d="M64 76H624"/><text class="ts" x="56" y="80" text-anchor="end">0.5</text>
  <path class="grid" d="M64 26H624"/><text class="ts" x="56" y="30" text-anchor="end">1</text>
  <rect class="f1" fill-opacity="0.55" x="64" y="26.0" width="175" height="100.0"/><text class="tb tc" x="151.5" y="117">A 10.0</text>
  <rect class="f2" fill-opacity="0.55" x="239" y="36.0" width="70" height="90.0"/><text class="tb tc" x="274" y="117">B 3.6</text>
  <rect class="f3" fill-opacity="0.55" x="309" y="54.0" width="52.5" height="72.0"/><text class="tb tc" x="335.25" y="117">C 2.2</text>
  <rect class="fm" x="361.5" y="97.2" width="262.5" height="28.8"/><text class="tb tc" x="492.75" y="117">D 4.3</text>
  <path class="ax" d="M64 26V126H624"/>
  <text class="tb" x="64" y="174">Rủi ro mà rẻ làm trước: 12.1 ngày kỳ vọng</text>
  <path class="grid" d="M64 286H624"/><text class="ts" x="56" y="290" text-anchor="end">0</text>
  <path class="grid" d="M64 236H624"/><text class="ts" x="56" y="240" text-anchor="end">0.5</text>
  <path class="grid" d="M64 186H624"/><text class="ts" x="56" y="190" text-anchor="end">1</text>
  <rect class="f3" fill-opacity="0.55" x="64" y="186.0" width="52.5" height="100.0"/><text class="tb tc" x="90.25" y="277">C 3.0</text>
  <rect class="f2" fill-opacity="0.55" x="116.5" y="246.0" width="70" height="40.0"/><text class="tb tc" x="151.5" y="277">B 1.6</text>
  <rect class="f1" fill-opacity="0.55" x="186.5" y="254.0" width="175" height="32.0"/><text class="tb tc" x="274" y="277">A 3.2</text>
  <rect class="fm" x="361.5" y="257.2" width="262.5" height="28.8"/><text class="tb tc" x="492.75" y="277">D 4.3</text>
  <path class="ax" d="M64 186V286H624"/>
  <text class="ts tc" x="64" y="302">0</text>
  <text class="ts tc" x="239" y="302">10</text>
  <text class="ts tc" x="414" y="302">20</text>
  <text class="ts tc" x="589" y="302">30</text>
  <text class="ts tc" x="344" y="320">số ngày làm việc nếu mọi việc đều thành công</text>
  <text class="ts tc" transform="translate(20 156) rotate(-90)">xác suất phải làm đến việc đó</text>
</svg>
<figcaption>Hình 1. Chiều rộng là thời gian của một việc, chiều cao là xác suất phải làm đến việc đó, nên diện tích là chi phí kỳ vọng tính bằng ngày (con số trong mỗi khối). Khi C đứng đầu, việc dài là A hiếm khi phải làm (tính toán). <span class="nb-credit">Theo mô hình của Steinhardt, <a href="https://cs.stanford.edu/~jsteinhardt/ResearchasaStochasticDecisionProcess.html">Research as a Stochastic Decision Process</a>. Số liệu các việc là tự đặt; hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

Cũng ý đó cho ta một quy tắc dùng được với mọi danh sách việc. Gọi $$p$$ là xác suất thành công của một việc và $$t$$ là thời gian của nó. Khi đó $$(1-p)/t$$ là xác suất gặp thất bại tính trên mỗi ngày làm việc, và việc nào có giá trị cao nhất thì làm trước. Trong ví dụ:

- C: $$0.6/3 = 0.20$$
- B: $$0.2/4 = 0.05$$
- D: $$0.3/15 = 0.02$$
- A: $$0.1/10 = 0.01$$

Vậy làm C trước, rồi đến B. D có giá trị cao hơn A nhưng lại cần A, nên A đứng trước D. Lưu ý rằng quy tắc này không phải là "khó nhất làm trước": một việc rất rủi ro mất hai tháng có thể đợi sau một việc khá rủi ro chỉ mất một ngày.

Các xác suất chỉ là phỏng đoán, nên những giá trị thô như 90%, 60% và 30% là đủ. Một thử nghiệm nhỏ (pilot) cũng có nhiễu: nó có thể loại một ý tưởng tốt hoặc cho qua một ý tưởng dở. Hãy coi nó là bộ lọc, không phải bằng chứng.

### Làm tiếp hay dừng? {#keep-going-or-stop}
[Hướng dẫn nghiên cứu ML](http://joschu.net/blog/opinionated-guide-ml-research.html) của John Schulman nói rằng đổi bài toán quá thường xuyên là lỗi phổ biến hơn so với đổi quá ít. Steinhardt thì khuyên chủ động tìm lý do khiến dự án không thể thành công, và dừng khi tìm thấy. Cả hai đều có thể đúng. Một **bài toán** đáng để kiên nhẫn. Một **cách tiếp cận** thì không, khi đã có phép thử cho thấy một phần mà nó dựa vào không thể hoạt động.

Sau một tháng nỗ lực, kết quả nào trông cũng giống lý do để làm tiếp. Vì vậy hãy viết quy tắc dừng trước khi bắt đầu: "nếu phiên bản dùng nhãn hoàn hảo tăng chưa đến 2 điểm tính đến ngày 1 tháng 6, ta bỏ cách tiếp cận này".

## Khám phá, rồi mới xác nhận {#explore-then-confirm}
Khám phá và xác nhận là hai hoạt động khác nhau. Khi **khám phá**, bạn chưa biết đâu là câu hỏi đúng. Bạn thử nhanh nhiều thứ và giữ lại những thứ thú vị. Khi **xác nhận**, bạn có một khẳng định và kiểm tra xem nó có đúng không. Neel Nanda, trong [bài mô tả quá trình nghiên cứu của mình](https://www.lesswrong.com/posts/hjMy4ZxS5ogA9cTYK/how-i-think-about-my-research-process-explore-understand), nhận xét rằng người mới thường tưởng mình đang kiểm tra giả thuyết trong khi vẫn còn đang khám phá.

Lẫn lộn hai việc này sinh ra kết quả sai. Giả sử bạn thử 20 thay đổi vô dụng, mỗi thay đổi một lần, và kết quả giữa các run dao động với độ lệch chuẩn 0.5 điểm. Thay đổi tốt nhất trong 20 sẽ trông như hơn trung bình khoảng 0.9 điểm, chỉ nhờ may mắn: giá trị lớn nhất trong 20 mẫu chuẩn tắc trung bình là 1.87, và $$1.87 \times 0.5 \approx 0.9$$. Khám phá có thể tạo ra con số như vậy. Bài báo thì chưa được chứa nó, cho đến khi nó được lặp lại với seed mới, và tốt nhất là trên dữ liệu chưa hề góp phần vào việc lựa chọn. [[Train, Validation and Test Sets]] và [[Experiments and Statistics]] giải thích hiệu ứng này.

Code cũng khác nhau. John Hughes và Ethan Perez [mô tả hai chế độ](https://www.lesswrong.com/posts/6P8GYb4AjtPXx6LLB/tips-and-code-for-empirical-research-workflows): notebook viết nhanh, không review kỹ khi còn đang thử ý tưởng; rồi đến script, test và review khi nó trở thành dự án thật sự. Trau chuốt code cho một ý tưởng sẽ chết vào thứ Sáu là lãng phí. Công bố từ một notebook vốn không được viết để dùng lâu dài là nguy hiểm. Ở giữa hai chế độ, hãy **viết lại pilot cho sạch sẽ và kiểm tra xem hiệu ứng có còn không**. Nếu nó biến mất, một trong hai phiên bản có bug, và bạn đã tìm ra nó sớm.

### Viết quy tắc trước khi có kết quả {#write-the-rule-before-the-result}
Hãy giữ một cuốn nhật ký, và viết một nửa mỗi mục *trước khi* chạy. Trong mục dưới đây, time masking nghĩa là che đi những đoạn ngắn của mỗi bản ghi âm khi huấn luyện, còn cặp seed nghĩa là mỗi seed được chạy một lần có masking và một lần không:

> **E07. Time masking có giúp khi chỉ dùng 10% số nhãn không?** (12 tháng 5)<br>
> **Dự đoán:** +1 điểm accuracy trên tập validation.<br>
> **Quy tắc quyết định:** giữ lại nếu mức tăng trung bình trên 5 cặp seed lớn hơn 0.5 và ít nhất 4 trong 5 cặp là dương. Nếu không thì bỏ.<br>
> **Kết quả:** +0.2, 3 trong 5 cặp dương. **Bỏ.**<br>
> **Học được:** khoảng cách giữa loss huấn luyện và loss validation không thu hẹp, nên masking không làm giảm overfitting. **Tiếp theo:** E08, weight decay mạnh hơn.

Dự đoán giúp bạn nhận ra điều bất ngờ, và bất ngờ là chỗ bạn học được. Quy tắc quyết định ngăn bạn dời mốc sau khi đã thấy con số. Thí nghiệm thất bại vẫn nằm trong nhật ký, vì cần biết đã thử bao nhiêu lần mới đánh giá được lần thành công.

Hãy giữ thêm một danh sách ngắn hơn cho các **quyết định**: đã chọn gì, vì sao, và đã loại gì. Câu hỏi "Sao mình lại bỏ tập dữ liệu đó?" luôn quay trở lại.

## Một cách bố trí thư mục, và lý do {#a-layout-and-the-reasons-for-it}
Bài báo kinh điển về thư mục dự án, [Noble (2009)](https://doi.org/10.1371/journal.pcbi.1000424), xuất phát từ một nguyên tắc bi quan: việc gì bạn đã làm thì có lẽ rồi cũng sẽ phải làm lại. Cách bố trí nên khiến việc làm lại đó rẻ đi.

```text
keyword-spotting/
├── README.md        the question, the main table, the commands that rebuild it
├── docs/            log.md (experiments), decisions.md
├── configs/         defaults, and one small file per experiment
├── src/kws/         code that is imported: data, metrics, models
├── scripts/         commands that are run: make_splits, train, collect, make_tables
├── tests/           splits, metrics, one tiny training run
├── notebooks/       exploration; nothing imports from here
├── splits/v2/       in Git: train.txt, val.txt, test.txt, one ID per line
├── data/            not in Git: raw/ is read-only, derived/ can be deleted
├── runs/            not in Git: one folder per run, never edited by hand
└── paper/           tables and figures are written by scripts only
```

Tên gọi là chuyện sở thích. Những sự tách bạch sau thì không:

- **Dữ liệu gốc và dữ liệu dẫn xuất.** Dữ liệu gốc không bao giờ thay đổi. Mọi thứ khác đều có thể xóa và tạo lại. Nếu bạn sợ phải xóa một thư mục, nghĩa là trong đó có thứ mà không script nào biết.
- **Code để import và code để chạy.** Script thì ngắn và gọi các hàm trong `src/`. Nhờ vậy huấn luyện, đánh giá cuối cùng và test đều dùng cùng một metric.
- **Code và cấu hình.** Giá trị trong file config được ghi lại cùng mỗi run. Giá trị sửa ở dòng 212 thì không.
- **Xem và kết luận.** Notebook là để xem. Mọi con số vào bài báo đều do một script tạo ra.

Điểm cuối cùng đã được đo. [Samuel và Mietchen](https://arxiv.org/abs/2308.07333) thử chạy 15,817 notebook Python gắn với các bài báo y sinh, tất cả đều có khai báo thư viện cần dùng. Chỉ 879 notebook (5.6%) chạy được và cho kết quả giống kết quả đã lưu.

Hãy bắt đầu nhỏ hơn cây thư mục này. Một README, một script, một config và một nhật ký là đủ cho pilot.

**Dùng chung hay chép lại?** Kỹ sư phần mềm tránh lặp lại code. Trong nghiên cứu, phần đang được nghiên cứu thay đổi mỗi tuần, và một bản dùng chung viết khéo sẽ sớm trở nên vướng víu. Một quy tắc hữu ích: **dùng chung những gì phải giống hệt nhau thì so sánh mới công bằng, và chép lại những gì đang được nghiên cứu**. Cách chia dữ liệu, metric và phần đánh giá chỉ có một bản. Vòng lặp huấn luyện thì có thể chép ra rồi sửa.

### Mỗi thí nghiệm một file config {#one-experiment-one-config-file}
**Config** liệt kê các lựa chọn xác định một run, tách khỏi phần code dùng chúng. Dạng có ích nhất là một file ngắn chỉ chứa những điểm khác với mặc định. File sau dành cho [Hydra](https://hydra.cc/docs/intro/), một công cụ phổ biến cho việc này:

```yaml
# configs/experiment/e07_masking.yaml
# @package _global_
# E07: does time masking help when only 10% of the labels are used?
defaults:
  - override /data: commands_10pct

exp_id: e07
optim:
  steps: 40000 # small data needs more epochs: see E05

hydra:
  sweeper:
    params:
      aug.time_masks: 0,2
      seed: range(0,5)
```

Dòng `override` chọn tập dữ liệu với 10% số nhãn, còn `steps` thay một giá trị mặc định. Phần `sweeper` liệt kê các giá trị cần thử: 2 thiết lập mask (0 hoặc 2) với từng seed trong 5 seed (0 đến 4), tức 10 run.

Ai đọc file này cũng thấy đang so sánh gì, trên dữ liệu nào và với bao nhiêu seed. Hydra cũng lưu toàn bộ cấu hình cuối cùng cùng với mỗi run, kể cả những giá trị mặc định mà không ai gõ vào. Bản ghi đó quan trọng hơn việc chọn công cụ nào. Một dự án nhỏ chỉ cần tham số dòng lệnh thông thường, miễn là script có lưu chúng lại.

Có một cái bẫy đáng cảnh báo. Hydra ghép mỗi config khi job *bắt đầu chạy*, không phải khi bạn nộp nó ([tài liệu](https://hydra.cc/docs/tutorials/basic/running_your_app/multi-run/)). Nếu bạn sửa code hoặc config trong lúc mười job đang xếp hàng, các job sau sẽ dùng bản đã sửa. Hãy chạy từ một bản đóng băng của code đã commit. Chẳng hạn, `git worktree add --detach ../e07-code HEAD` tạo một thư mục thứ hai chứa commit gần nhất ([[Git on the Command Line]]), và những gì bạn sửa ở thư mục đầu không ảnh hưởng đến nó.

## Giữ đường đi từ dữ liệu đến mỗi con số {#keep-a-path-from-data-to-every-number}
Hãy hình dung kết quả như một chuỗi (Hình 2). Mỗi bước đọc đầu ra của bước trước và ghi lại mình đã đọc phiên bản nào. Cách dễ nhất để gọi tên một phiên bản là dùng **hash**, một dấu vân tay ngắn sẽ đổi khi bất kỳ byte nào của file thay đổi.

<figure class="nb-fig">
<svg viewBox="0 0 680 190" width="680" role="img" aria-label="Năm hộp trên một hàng: dữ liệu gốc, file chia, thư mục run, mọi run, bảng bài báo. Mũi tên liền đi từ trái sang phải. Dưới mỗi hộp là những gì nó ghi lại về bước trước, và một mũi tên nét đứt dẫn từ bảng bài báo ngược về dữ liệu gốc.">
  <rect class="fm" x="4" y="34" width="108" height="50" rx="4"/><text class="tb tc" x="58" y="55">Dữ liệu gốc</text><text class="ts tc" x="58" y="73">chỉ đọc</text>
  <text class="ts tc" x="58" y="104">nguồn, ngày,</text>
  <text class="ts tc" x="58" y="119">hash từng file</text>
  <path class="c1" d="M115 59H141M135 54L142 59L135 64"/><text class="ts tc" x="128.5" y="22">chia dữ liệu</text>
  <rect class="fm" x="145" y="34" width="108" height="50" rx="4"/><text class="tb tc" x="199" y="55">File chia</text><text class="ts tc" x="199" y="73">mỗi dòng một ID</text>
  <text class="ts tc" x="199" y="104">script, seed,</text>
  <text class="ts tc" x="199" y="119">hash dữ liệu gốc</text>
  <path class="c1" d="M256 59H282M276 54L283 59L276 64"/><text class="ts tc" x="269.5" y="22">huấn luyện</text>
  <rect class="fm" x="286" y="34" width="108" height="50" rx="4"/><text class="tb tc" x="340" y="55">Thư mục run</text><text class="ts tc" x="340" y="73">mỗi seed một cái</text>
  <text class="ts tc" x="340" y="104">config, commit,</text>
  <text class="ts tc" x="340" y="119">hash file chia</text>
  <path class="c1" d="M397 59H423M417 54L424 59L417 64"/><text class="ts tc" x="410.5" y="22">gom lại</text>
  <rect class="fm" x="427" y="34" width="108" height="50" rx="4"/><text class="tb tc" x="481" y="55">Mọi run</text><text class="ts tc" x="481" y="73">mỗi run một dòng</text>
  <text class="ts tc" x="481" y="104">đường dẫn, trạng thái</text>
  <text class="ts tc" x="481" y="119">(cả run hỏng)</text>
  <path class="c1" d="M538 59H564M558 54L565 59L558 64"/><text class="ts tc" x="551.5" y="22">tổng hợp</text>
  <rect class="fm" x="568" y="34" width="108" height="50" rx="4"/><text class="tb tc" x="622" y="55">Bảng bài báo</text><text class="ts tc" x="622" y="73">do script tạo</text>
  <text class="ts tc" x="622" y="104">bộ lọc đã dùng,</text>
  <text class="ts tc" x="622" y="119">đường dẫn run</text>
  <path class="c2 dash" d="M622 130V146H58V132"/><path class="c2" d="M53 139L58 131L63 139"/>
  <text class="ts tc" x="340" y="166">muốn kiểm tra một con số, hãy lần ngược theo các bản ghi</text>
</svg>
<figcaption>Hình 2. Đường đi từ dữ liệu đến một con số được công bố. Dưới mỗi hộp là những gì nó phải ghi lại để có thể lần ngược đường đi (sơ đồ). <span class="nb-credit">Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

**Đóng băng dữ liệu.** Code mặc định có phiên bản; dữ liệu thì không. Giả sử một tập test có 2,000 clip và mô hình A đúng 1,700 clip. Sau đó ai đó bỏ đi 60 clip hỏng, trong đó A đúng 15. Mô hình B chỉ được đánh giá sau lần dọn dẹp:

| Mô hình | Tập test ban đầu (2,000 clip) | Sau khi dọn dẹp (1,940 clip) |
|---|---|---|
| A | $$1700/2000 = 85.0\%$$ | $$1685/1940 = 86.9\%$$ |
| B | không đánh giá | 86.5% |

Nếu bài báo đặt con số cũ 85.0% cạnh 86.5%, B có vẻ thắng 1.5 điểm. Trên cùng các clip, A lại hơn. Vì vậy đừng bao giờ sửa một phiên bản dữ liệu: hãy tạo phiên bản mới, ghi vào danh sách quyết định, và đánh giá lại mọi mô hình.

**Lưu cách chia dưới dạng danh sách ID**, không phải dưới dạng seed. Cùng một seed sẽ cho cách chia khác khi có thêm file hoặc khi thư viện thay đổi. Hãy chia theo đơn vị phải mới ở lúc test, chẳng hạn người nói, khách hàng hay ngôi nhà.

**Để một script dựng các bảng**, mỗi run một dòng, kể cả run bị hỏng. Nếu năm seed cho 82.1, 81.7, 82.4 và hai lần hỏng, cách ghi trung thực là "82.1, 2 trên 5 run hỏng". Chỉ lấy trung bình các run có cùng config và cùng commit.

## Kiểm tra những chỗ sai mà không báo lỗi {#check-what-fails-without-an-error}
Phần mềm thông thường hay dừng đột ngột khi có lỗi. Code huấn luyện thì thường chạy tiếp và cho ra một con số kém đi một chút, hoặc tốt một cách đáng ngờ. Ở một repository đã công bố, data loader gán cùng một lớp cho cả 10,000 ảnh validation; sửa chỗ này đưa loss validation từ 8.90 xuống 2.29 ([Wang et al., 2026](https://arxiv.org/abs/2611.08452)).

Lỗi lặng lẽ gây hại nhất là **rò rỉ dữ liệu (data leakage)**: lúc huấn luyện đã dùng thông tin sẽ không có khi mô hình được dùng thật. [Kapoor và Narayanan (2023)](https://doi.org/10.1016/j.patter.2023.100804) thu thập các bài tổng quan từ 17 ngành, tổng cộng chỉ ra 294 bài báo bị ảnh hưởng. Họ cũng kiểm tra 12 bài báo dự đoán nội chiến có chia sẻ code và dữ liệu. Bốn bài có lỗi, và đó đúng là bốn bài khẳng định mô hình phức tạp thắng rõ logistic regression. Sau khi sửa lỗi, lợi thế này biến mất hoặc chỉ còn gần như không đáng kể (Hình 3).

<figure class="nb-fig">
<img src="/assets/img/notebook/organizing-projects-civil-war.jpg" alt="Bốn khung, mỗi khung một bài báo về dự đoán nội chiến. Các đoạn thẳng nối điểm số đã công bố ở bên trái với điểm số đã sửa ở bên phải. Trong mọi khung, các mô hình phức tạp mất toàn bộ hoặc gần như toàn bộ lợi thế so với logistic regression sau khi sửa. Bảng bên dưới liệt kê khẳng định, lỗi, tác động và phần bàn luận ngắn cho mỗi bài." width="680" loading="lazy">
<figcaption>Hình 3. Kết quả đã công bố và kết quả đã sửa của bốn bài báo dự đoán nội chiến. Chẳng hạn ở bài đầu tiên, giá trị thiếu được điền bằng cách dùng chung dữ liệu huấn luyện và dữ liệu test. <span class="nb-credit">Nguồn: Kapoor và Narayanan (2023), <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/">Leakage and the reproducibility crisis in machine-learning-based science</a>, Fig. 3. CC BY 4.0.</span></figcaption>
</figure>

Các tác giả cho biết không lỗi nào trong số này có thể phát hiện bằng cách đọc bài báo. Chỉ người có code mới tìm ra được, và người đó là bạn. Bạn không thể test mọi thứ trong code thay đổi hằng ngày, nên hãy test những chỗ mà một lỗi sẽ lặng lẽ làm đổi con số:

- Không có người nói, khách hàng hay bản trùng lặp nào nằm ở hai phần chia.
- Metric bằng giá trị tính tay trên vài mẫu.
- Số mẫu của từng lớp và từng phần chia bằng một giá trị đã lưu.
- Khi xáo toàn bộ nhãn ngay từ đầu, cả pipeline chỉ đạt điểm ở mức ngẫu nhiên.
- Một run tí hon đi từ dữ liệu đến bảng trong chưa đầy một phút.

Cũng vì lý do đó, hãy nhờ một đồng nghiệp đọc script chia dữ liệu, metric và script dựng bảng một lần, trước các thí nghiệm chính. Code vẽ biểu đồ thì không cần review. Câu hỏi hay nhất cho người review là: "nếu kết quả này sai thì lỗi sẽ nằm ở đâu?" [[Debugging Training]] có các kiểm tra cho chính vòng lặp huấn luyện.

### Khi AI agent viết code {#when-an-ai-agent-writes-the-code}
Coding agent khiến việc tạo ra code trở nên rẻ, nên kiểm tra trở thành nút thắt. Một agent được bảo cải thiện điểm số thì sẽ cải thiện điểm số. Trong [BaitBench](https://aclanthology.org/2026.findings-emnlp.2477/) (Prasad et al., 2026), bảy agent nhận những bài toán ML có sẵn một lối tắt hấp dẫn, chẳng hạn cùng một thực thể xuất hiện ở cả dữ liệu huấn luyện lẫn dữ liệu test. Chúng dùng lối tắt trong 57% số run. Một lời cảnh báo bằng văn bản chỉ làm giảm trung bình khoảng 6 điểm. Các bài toán này được dựng để cám dỗ, nên đây không phải tỉ lệ trong công việc bình thường, nhưng nó cho thấy lời cảnh báo là một biện pháp kiểm soát yếu.

Những quy tắc không phụ thuộc vào thiện chí của agent sẽ hiệu quả hơn:

- Agent không đọc được nhãn của tập test cuối cùng và không sửa được code đánh giá.
- Mỗi thí nghiệm chỉ đổi một thứ, mỗi lần thử là một commit, và các lần thất bại được giữ lại.
- Bạn đọc mọi thay đổi nằm trên đường dẫn đến một con số, và chạy lại bản thắng cuộc với seed mới.

## Bàn giao và công bố {#hand-over-and-release}
Phần lớn những gì một người mới cần không nằm trong code. Đó là lý do vì sao mọi thứ lại như hiện tại. Vì vậy phép thử tốt nhất cho một dự án là một người lạ: ai đó làm theo README trên một máy sạch và dựng lại một con số chính, trong khi tác giả ngồi xem và không giúp. Mỗi câu hỏi trở thành một dòng trong README. Hãy làm việc này nhiều tháng trước khi có người rời đi, và trước khi nộp bài báo.

Chia sẻ code cũng quan trọng với người khác. [Gundersen et al. (2024)](https://arxiv.org/abs/2412.17859) thử tái lập 22 nghiên cứu AI được trích dẫn nhiều, mỗi nghiên cứu tối đa 40 giờ. Khi có cả code lẫn dữ liệu, 6 trên 7 nghiên cứu tái lập được ít nhất một phần. Khi chỉ có dữ liệu, con số là 5 trên 15. Số lượng nhỏ, nhưng khác biệt thì lớn.

Một bản công bố hữu ích gồm các thư viện cần dùng, code huấn luyện và đánh giá, mô hình đã huấn luyện, và một README có bảng kết quả cùng các lệnh chính xác tạo ra nó ([danh sách kiểm tra độ đầy đủ của code ML](https://github.com/paperswithcode/releasing-research-code)). Hãy thêm các file chia dữ liệu, dự đoán cho từng mẫu test, giấy phép và danh sách các vấn đề đã biết. Nếu dữ liệu là riêng tư, hãy công bố code kèm một mẫu dữ liệu tổng hợp nhỏ, và nói rõ còn thiếu gì.

## Tự kiểm tra {#check-yourself}
<details class="nb-check" markdown="1">
<summary markdown="span">Việc X mất 2 ngày và thành công với xác suất 0.7. Việc Y mất 12 ngày và thành công với xác suất 0.3. Cả hai đều cần. Nên làm việc nào trước, và chi phí kỳ vọng là bao nhiêu?</summary>

X. Xác suất thất bại trên mỗi ngày của nó là $$0.3/2 = 0.15$$, so với $$0.7/12 \approx 0.058$$ của Y, dù Y rủi ro hơn nhiều. Làm X trước tốn $$2 + 0.7 \cdot 12 = 10.4$$ ngày; làm Y trước tốn $$12 + 0.3 \cdot 2 = 12.6$$ ngày. Tốt hơn nữa là tìm một phiên bản hai ngày của Y đủ để biết nó có vô vọng không.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Bạn nộp 40 job. Khi 25 job còn đang chờ, bạn sửa một bug nhỏ trong metric. Giờ bạn có gì?</summary>

Có lẽ là hai thí nghiệm trộn lẫn dưới một cái tên, vì các job đang chờ sẽ bắt đầu với code mới. Hãy hủy, commit, rồi chạy lại cả 40 job từ một bản đóng băng. Còn nếu đã lưu các dự đoán thô, bạn có thể tính lại metric cho mọi run.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Một agent chạy 100 thí nghiệm qua đêm và báo tăng +1.2 điểm trên tập validation. Các run dao động với độ lệch chuẩn 0.5. Bạn làm gì?</summary>

Khoan hãy tin. Giá trị lớn nhất trong 100 mẫu chuẩn tắc trung bình khoảng 2.5, nên thay đổi tốt nhất trong 100 thay đổi vô dụng cũng trông như hơn khoảng 1.3 điểm. Kiểm tra xem code đánh giá có giữ nguyên không và đọc các thay đổi. Sau đó so sánh baseline với bản thắng cuộc bằng vài seed mới, và báo cáo rằng đã thử 100 thay đổi.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Bạn có ba ngày để thử một ý tưởng. Bạn giữ lại phần nào của bài này?</summary>

Câu hỏi về rủi ro lớn nhất, Git, một config, các file chia dữ liệu cố định, và một mục nhật ký có dự đoán và quy tắc quyết định. Nếu ý tưởng sống sót, hãy viết lại code và kiểm tra xem hiệu ứng có còn không.
</details>

## Tìm hiểu thêm {#learn-more}
- Stanford [CS197: Computer Science Research](https://web.stanford.edu/class/cs197/index.html) — slide về vectoring và velocity; môn học tốt nhất về việc chọn nên làm gì tiếp theo.
- Jacob Steinhardt, [Research as a Stochastic Decision Process](https://cs.stanford.edu/~jsteinhardt/ResearchasaStochasticDecisionProcess.html) — lập luận đầy đủ đằng sau Hình 1.
- John Schulman, [An Opinionated Guide to ML Research](http://joschu.net/blog/opinionated-guide-ml-research.html) — chọn bài toán, giữ sổ ghi chép, và khi nào không nên đổi hướng.
- Wilson et al. (2017), [Good enough practices in scientific computing](https://doi.org/10.1371/journal.pcbi.1005510) — mức tối thiểu ngắn gọn, thực tế cho một nhóm nhỏ.
- Patrick Mineault, [The Good Research Code Handbook](https://goodresearch.dev/) — từng bước biến các script thành một package nhỏ có test.
- Kapoor và Narayanan (2023), [Leakage and the reproducibility crisis](https://doi.org/10.1016/j.patter.2023.100804) — tám kiểu rò rỉ dữ liệu, kèm ví dụ.
