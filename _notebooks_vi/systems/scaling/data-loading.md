---
title: Data Loading and Storage
subtitle: "Nạp và lưu trữ dữ liệu huấn luyện"
updated: 2027-01-02
order: 2
tags: [scaling, data, pytorch]
aliases: [Input Pipeline, Data Stall, WebDataset, Shuffle Buffer]
---
> **Vì sao quan trọng?** GPU chỉ huấn luyện được trên dữ liệu đã đến nơi. Ổ đĩa và CPU chuẩn bị từng batch: đọc file, giải mã, rồi tăng cường dữ liệu (biến đổi ngẫu nhiên, chẳng hạn lật ảnh). Nếu việc này lâu hơn huấn luyện trên batch đó, thì phần đắt tiền của máy là GPU phải ngồi chờ các phần rẻ hơn, và đổi sang GPU nhanh hơn cũng chẳng ích gì. Với ảnh, video và ảnh chụp 3D, chuyện này rất hay gặp; với văn bản thì hiếm. Bài này chỉ cách biết bạn đang ở trường hợp nào, vì sao hàng triệu file nhỏ lại chậm, nên lưu và xáo trộn một tập dữ liệu lớn ra sao, và nên thử cách sửa nào trước.

**Cần biết trước:** [[PyTorch Essentials]] · [[Monitoring GPUs]] · [[Memory Hierarchy and Bandwidth]] · [[Stochastic Gradient Descent]]<br>**Đọc tiếp:** [[Profiling and Speeding Up Training]] · [[Data Parallelism]] · [[Experiment Tracking and Reproducibility]]
{: .nb-path}

## Khâu chậm nhất quyết định tốc độ {#the-slowest-stage-sets-the-speed}

Trước khi GPU nhìn thấy một mẫu huấn luyện, có bốn việc xảy ra. Các byte được **đọc** từ nơi lưu trữ vào bộ nhớ CPU. Chúng được **giải mã** (JPEG thành pixel, file ảnh chụp nén thành một mảng số). Chúng được **tiền xử lý**: cắt, lật, chuẩn hóa, xếp thành batch. Sau đó batch được **chép** sang GPU.

Các khâu này chạy chồng lên nhau: trong lúc GPU huấn luyện trên một batch, CPU chuẩn bị các batch tiếp theo. Vì vậy thời gian của chúng không cộng dồn. Cả pipeline chạy theo tốc độ của khâu chậm nhất:

$$
\text{training rate} = \min(F,\, P,\, G),
$$

trong đó $$F$$ là số mẫu mỗi giây mà nơi lưu trữ cung cấp được, $$P$$ là số mẫu CPU giải mã và tiền xử lý được, còn $$G$$ là số mẫu GPU huấn luyện được. Nếu nơi lưu trữ cung cấp 4,000 ảnh mỗi giây, CPU chuẩn bị được 1,000 và GPU có thể huấn luyện trên 3,000, thì tốc độ huấn luyện là 1,000. Khi $$F$$ hoặc $$P$$ nhỏ hơn $$G$$, như ở đây, GPU phải ngồi không giữa các batch. Đó là **data stall** (nghẽn dữ liệu; Mohan et al., 2021).

**Tính tay.** Hãy huấn luyện ResNet-50, một mạng tích chập cho ảnh, trên ImageNet, bộ sưu tập 1.28 triệu ảnh có nhãn. Một GPU H100 huấn luyện được khoảng 2,900 ảnh mỗi giây, nên $$G = 2{,}900$$. Một ảnh JPEG của ImageNet trung bình nặng khoảng 112 KiB, với 1 KiB là 1,024 byte (cả hai số đều từ Andersen et al., 2026). Để theo kịp GPU:

- **Nơi lưu trữ** phải cung cấp $$2{,}900 \times 112$$ KiB, tức khoảng 330 MB/s. Một ổ NVMe nhanh, tức ổ flash gắn trong máy, đọc được 6.7 GB/s, gấp hai mươi lần.
- **CPU** phải giải mã và tăng cường 2,900 ảnh mỗi giây. Trong cùng nghiên cứu, 8 tiến trình nạp dữ liệu, mỗi tiến trình dùng một lõi CPU, là vừa đủ, nên mỗi lõi xử lý khoảng $$2{,}900 / 8 \approx 360$$ ảnh mỗi giây. Một máy chủ có 8 GPU như vậy cần $$8 \times 8 = 64$$ lõi chỉ riêng cho việc này.

Vậy với mô hình này trên ổ đĩa trong máy, khâu đáng lo là CPU. Giờ làm lại phép tính với văn bản. Các tác giả đo lượng văn bản mà Llama-3.2-3B, một mô hình ngôn ngữ khoảng 3 tỉ tham số, tiêu thụ trong lúc giữ cho một H100 bận hoàn toàn: chưa đến 50 KiB mỗi giây. Một token chỉ có vài byte, nhưng huấn luyện trên nó tốn hàng tỉ phép tính (khoảng 6 cho mỗi tham số, [[FLOPs and Memory of a Transformer]]), nên gần như ổ đĩa nào cũng đủ nhanh.

<figure class="nb-fig">
<svg viewBox="0 0 640 222" width="640" role="img" aria-label="Tỷ lệ thời gian một batch dành cho đọc đĩa, giải mã, tiền xử lý và GPU tính toán ở bốn mô hình. 3D-UNet: 83% giải mã, 6% GPU. ResNet-50: 34% giải mã, 43% tiền xử lý, 16% GPU. Whisper-small: 63% GPU. Llama-3.2-1B: 96% GPU">
<rect class="f3" fill-opacity="0.75" x="130" y="6" width="12" height="12"/>
<text class="t" x="147" y="16">đọc đĩa</text>
<rect class="f2" fill-opacity="0.75" x="222" y="6" width="12" height="12"/>
<text class="t" x="239" y="16">giải mã</text>
<rect class="f2" fill-opacity="0.3" x="312" y="6" width="12" height="12"/>
<text class="t" x="329" y="16">tiền xử lý, chép sang GPU</text>
<rect class="f1" fill-opacity="0.75" x="506" y="6" width="12" height="12"/>
<text class="t" x="523" y="16">GPU tính toán</text>
<text class="t" x="120" y="48" text-anchor="end">3D-UNet</text>
<text class="ts" x="120" y="62" text-anchor="end">ảnh 3D</text>
<rect class="f2" fill-opacity="0.75" x="130.0" y="36" width="406.7" height="28"/>
<text class="t tc" x="333.4" y="55">83</text>
<rect class="f2" fill-opacity="0.3" x="536.7" y="36" width="53.9" height="28"/>
<text class="t tc" x="563.7" y="55">11</text>
<rect class="f1" fill-opacity="0.75" x="590.6" y="36" width="29.4" height="28"/>
<text class="t tc" x="605.3" y="55">6</text>
<text class="t" x="120" y="90" text-anchor="end">ResNet-50</text>
<text class="ts" x="120" y="104" text-anchor="end">ảnh</text>
<rect class="f3" fill-opacity="0.75" x="130.0" y="78" width="29.7" height="28"/>
<text class="t tc" x="144.8" y="97">6</text>
<rect class="f2" fill-opacity="0.75" x="159.7" y="78" width="168.3" height="28"/>
<text class="t tc" x="243.8" y="97">34</text>
<rect class="f2" fill-opacity="0.3" x="328.0" y="78" width="212.8" height="28"/>
<text class="t tc" x="434.4" y="97">43</text>
<rect class="f1" fill-opacity="0.75" x="540.8" y="78" width="79.2" height="28"/>
<text class="t tc" x="580.4" y="97">16</text>
<text class="t" x="120" y="132" text-anchor="end">Whisper-small</text>
<text class="ts" x="120" y="146" text-anchor="end">tiếng nói</text>
<rect class="f3" fill-opacity="0.75" x="130.0" y="120" width="34.3" height="28"/>
<text class="t tc" x="147.2" y="139">7</text>
<rect class="f2" fill-opacity="0.75" x="164.3" y="120" width="49.0" height="28"/>
<text class="t tc" x="188.8" y="139">10</text>
<rect class="f2" fill-opacity="0.3" x="213.3" y="120" width="98.0" height="28"/>
<text class="t tc" x="262.3" y="139">20</text>
<rect class="f1" fill-opacity="0.75" x="311.3" y="120" width="308.7" height="28"/>
<text class="t tc" x="465.6" y="139">63</text>
<text class="t" x="120" y="174" text-anchor="end">Llama-3.2-1B</text>
<text class="ts" x="120" y="188" text-anchor="end">văn bản</text>
<rect class="f2" fill-opacity="0.3" x="130.0" y="162" width="19.6" height="28"/>
<text class="t tc" x="139.8" y="181">4</text>
<rect class="f1" fill-opacity="0.75" x="149.6" y="162" width="470.4" height="28"/>
<text class="t tc" x="384.8" y="181">96</text>
<text class="ts tc" x="130.0" y="212">0%</text>
<text class="ts tc" x="252.5" y="212">25%</text>
<text class="ts tc" x="375.0" y="212">50%</text>
<text class="ts tc" x="497.5" y="212">75%</text>
<text class="ts tc" x="620.0" y="212">100%</text>
</svg>
<figcaption>Hình 1. Thời gian của một batch dành cho việc gì khi một tiến trình duy nhất làm lần lượt mọi thứ, trên H100 với ổ NVMe gắn trong máy (phần trăm; do làm tròn, tổng có thể không đúng 100). Các mô hình: 3D-UNet khoanh vùng trong ảnh chụp y tế 3D, ResNet-50 phân loại ảnh, Whisper-small chuyển tiếng nói thành văn bản, còn Llama-3.2-1B là mô hình ngôn ngữ. Đọc đĩa luôn chỉ là phần nhỏ. Với ảnh chụp 3D và ảnh thường, giải mã và tiền xử lý chiếm phần lớn; với văn bản thì GPU chiếm phần lớn.
<span class="nb-credit">Dữ liệu: Andersen et al. (2026), <a href="https://arxiv.org/abs/2611.37532">Anatomy of a Data Pipeline in Deep Learning Training</a>, Fig. 7. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

Câu trả lời còn tùy vào máy. Năm năm trước đó, Mohan et al. thấy có những mô hình tốn 10 đến 70% mỗi epoch (một lượt qua tập dữ liệu) để chờ ổ đĩa. Ổ SSD của họ đọc 530 MB/s, chậm hơn ổ NVMe ở trên khoảng 13 lần, và chỉ một phần ba tập dữ liệu nằm sẵn trong bộ nhớ nhờ lần đọc trước (được cache). Cả hai kết quả đều đúng: ổ đĩa có phải nút thắt hay không là tùy dữ liệu, mô hình và ổ đĩa của bạn.

## Tìm xem khâu nào chậm {#finding-out-which-stage-is-slow}

**Data loader** là phần của chương trình huấn luyện lo việc đọc, giải mã và tiền xử lý các batch. Đo xem ở mỗi bước vòng lặp huấn luyện phải chờ nó bao lâu thì biết GPU *có* phải chờ, nhưng không biết *vì sao*. [[Monitoring GPUs]] hướng dẫn cách làm bước kiểm tra đầu tiên này. Để tìm nguyên nhân, hãy so sánh ba lần chạy ngắn, mỗi lần vài trăm bước. Đây là ý tưởng đằng sau công cụ của Mohan et al.:

1. **Không nạp dữ liệu.** Tạo sẵn một batch trên GPU rồi huấn luyện lặp đi lặp lại trên nó. Bạn được $$G$$, tốc độ cao nhất có thể đạt.
2. **Nạp dữ liệu nhưng không đụng đến đĩa.** Huấn luyện trên một tập con nhỏ nằm vừa trong bộ nhớ, sau khi đã chạy qua nó một lượt để đưa nó vào bộ nhớ. Bạn được $$\min(P, G)$$. Nếu chậm hơn lần 1, giới hạn nằm ở phần việc của CPU (giải mã, tăng cường dữ liệu).
3. **Chạy thật.** Huấn luyện trên toàn bộ dữ liệu, bắt đầu khi chưa có gì trong cache. Nếu chậm hơn lần 2, giới hạn nằm ở nơi lưu trữ.

Giả sử ba lần chạy cho 2,900, 1,500 và 1,400 ảnh mỗi giây (số bịa ra). Không có ổ đĩa thì bạn được 1,500 thay vì 1,400, nên ổ đĩa nhanh hơn chỉ lợi nhiều nhất 7%. Không có phần việc của CPU thì bạn có thể được đến 2,900 thay vì 1,500, nên sửa phần việc của CPU có thể tăng tốc gần gấp đôi. Nếu lần 3 nhanh bằng lần 1 thì data loader của bạn đã ổn: dừng ở đây.

**Bẫy:** epoch đầu và epoch thứ hai là hai thí nghiệm khác nhau. Linux giữ nội dung các file vừa đọc trong phần bộ nhớ chưa chương trình nào dùng. Chỗ chứa này gọi là **page cache**, vì bộ nhớ được quản lý theo các khối nhỏ gọi là trang (page) ([[Processes and Resources]]). Nếu cả tập dữ liệu nằm vừa trong đó, epoch thứ hai không hề đụng đến đĩa. Đo trên một tập con nằm vừa trong bộ nhớ thì chẳng nói lên điều gì về ổ đĩa.

Tập dữ liệu chỉ lớn hơn bộ nhớ một chút cũng được lợi ít hơn bạn tưởng. Trong nghiên cứu của Mohan et al., bộ nhớ chứa được 35% dữ liệu, nên bạn có thể đoán mỗi epoch phải đọc 65% còn lại từ đĩa. Thực tế là 85%. Khi bộ nhớ đầy, cache bỏ đi thứ lâu nhất chưa dùng đến. Nhưng mỗi epoch dùng mỗi mẫu đúng một lần, theo một thứ tự ngẫu nhiên mới. Ảnh nạp ở cuối epoch này thì còn nằm trong cache, còn phần lớn ảnh bạn cần ở đầu epoch sau thì đã bị bỏ đi rồi.

## Vì sao hàng triệu file nhỏ lại chậm {#why-millions-of-small-files-are-slow}

Mỗi lần đọc tốn hai khoản. Trước hết là một khoảng chờ cố định trước khi byte đầu tiên đến, gọi là **độ trễ** (latency). Sau đó các byte được truyền với tốc độ gọi là **băng thông**. File nhỏ hay file lớn đều phải chờ như nhau, nên với file nhỏ, gần như toàn bộ thời gian là thời gian chờ.

Lấy một hệ thống file phải chờ 11 ms cho mỗi file và có băng thông 1100 MB/s, hai giá trị khớp với Hình 2:

| kích thước file | chờ | truyền | tốc độ thực nhận |
|---|---|---|---|
| 10 KB | 11 ms | 0.01 ms | 0.9 MB/s |
| 1 MB | 11 ms | 0.9 ms | 84 MB/s |
| 12 MB | 11 ms | 10.9 ms | 548 MB/s |
| 1 GB | 11 ms | 909 ms | 1,087 MB/s |

Ở hàng thứ hai, 1 MB với tốc độ 1100 MB/s mất 0.9 ms, cộng thời gian chờ thì bạn nhận 1 MB trong 11.9 ms, tức 84 MB/s.

Viết bằng ký hiệu, với độ trễ $$L$$ và băng thông $$B$$, đọc $$s$$ byte mất

$$
t(s) = L + \frac{s}{B}, \qquad \text{speed} = \frac{s}{t(s)} = \frac{s}{L + s/B}.
$$

Với file lớn, số hạng thứ hai chiếm phần chính và bạn đạt được băng thông như quảng cáo. Với file nhỏ, số hạng thứ nhất chiếm phần chính, và băng thông gần như không còn quan trọng. Hai số hạng bằng nhau tại $$s = L \times B$$, khi đó bạn được một nửa tốc độ tối đa. Ở đây đó là $$0.011 \times 1100 \approx 12$$ MB, hàng thứ ba.

Thời gian chờ dài nhất khi file không nằm trong máy của bạn. Trong một cụm máy (cluster), tức nhóm máy chủ nối với nhau, các máy thường dùng chung một **hệ thống file qua mạng**: file nằm trên các máy chủ riêng và được đọc qua mạng. Để mở một file, máy của bạn phải hỏi một **metadata server** (máy chủ quản lý thông tin về file) xem file nằm ở đâu và bạn có quyền đọc không, có khi phải hỏi một lần cho mỗi thư mục trong đường dẫn. Sau đó mới lấy được các byte từ một máy chủ khác. Hình 2 cho thấy hậu quả trên cụm máy của một trường đại học, với hệ thống file dùng chung tên là Lustre.

<figure class="nb-fig">
<svg viewBox="0 0 640 285" width="640" role="img" aria-label="Tốc độ đọc theo kích thước file, cả hai trục thang log. Số đo tăng từ 0.04 MB/s với file 512 byte lên 1100 MB/s với file 10 GB và bám sát đường mô hình">
<line class="grid" x1="70" y1="240.0" x2="470" y2="240.0"/>
<text class="ts" x="63" y="244.0" text-anchor="end">0.01</text>
<line class="grid" x1="70" y1="201.8" x2="470" y2="201.8"/>
<text class="ts" x="63" y="205.8" text-anchor="end">0.1</text>
<line class="grid" x1="70" y1="163.6" x2="470" y2="163.6"/>
<text class="ts" x="63" y="167.6" text-anchor="end">1</text>
<line class="grid" x1="70" y1="125.5" x2="470" y2="125.5"/>
<text class="ts" x="63" y="129.5" text-anchor="end">10</text>
<line class="grid" x1="70" y1="87.3" x2="470" y2="87.3"/>
<text class="ts" x="63" y="91.3" text-anchor="end">100</text>
<line class="grid" x1="70" y1="49.1" x2="470" y2="49.1"/>
<text class="ts" x="63" y="53.1" text-anchor="end">1000</text>
<text class="ts tc" x="96.0" y="256">1 KB</text>
<text class="ts tc" x="147.9" y="256">10 KB</text>
<text class="ts tc" x="199.9" y="256">100 KB</text>
<text class="ts tc" x="251.8" y="256">1 MB</text>
<text class="ts tc" x="303.8" y="256">10 MB</text>
<text class="ts tc" x="355.7" y="256">100 MB</text>
<text class="ts tc" x="407.7" y="256">1 GB</text>
<text class="ts tc" x="459.6" y="256">10 GB</text>
<line class="ax" x1="70" y1="240" x2="470" y2="240"/>
<line class="ax" x1="70" y1="240" x2="70" y2="28"/>
<text class="t tc" x="270" y="278">kích thước file</text>
<text class="t" x="20" y="16">tốc độ đọc (MB/s)</text>
<path class="c1 thick" d="M75.2,218.7 L80.3,214.9 L85.3,211.2 L90.4,207.5 L95.5,203.8 L100.5,200.1 L105.6,196.3 L110.6,192.6 L115.7,188.9 L120.8,185.2 L125.8,181.4 L130.9,177.7 L136.0,174.0 L141.0,170.3 L146.1,166.6 L151.2,162.8 L156.2,159.1 L161.3,155.4 L166.4,151.7 L171.4,148.0 L176.5,144.3 L181.6,140.6 L186.6,136.8 L191.7,133.1 L196.8,129.4 L201.8,125.8 L206.9,122.1 L211.9,118.4 L217.0,114.7 L222.1,111.1 L227.1,107.4 L232.2,103.8 L237.3,100.2 L242.3,96.7 L247.4,93.2 L252.5,89.7 L257.5,86.3 L262.6,83.0 L267.7,79.8 L272.7,76.6 L277.8,73.6 L282.9,70.7 L287.9,68.0 L293.0,65.5 L298.1,63.1 L303.1,60.9 L308.2,59.0 L313.2,57.2 L318.3,55.7 L323.4,54.3 L328.4,53.2 L333.5,52.2 L338.6,51.3 L343.6,50.6 L348.7,50.0 L353.8,49.6 L358.8,49.2 L363.9,48.9 L369.0,48.6 L374.0,48.4 L379.1,48.2 L384.2,48.1 L389.2,48.0 L394.3,47.9 L399.4,47.8 L404.4,47.7 L409.5,47.7 L414.5,47.7 L419.6,47.6 L424.7,47.6 L429.7,47.6 L434.8,47.6 L439.9,47.6 L444.9,47.5 L450.0,47.5 L455.1,47.5 L460.1,47.5 L465.2,47.5"/>
<line class="cm dash" x1="308.1" y1="240" x2="308.1" y2="59.0"/>
<circle class="f2" cx="80.9" cy="217.0" r="4.5"/>
<circle class="f2" cx="147.9" cy="165.4" r="4.5"/>
<circle class="f2" cx="251.8" cy="89.0" r="4.5"/>
<circle class="f2" cx="355.7" cy="49.3" r="4.5"/>
<circle class="f2" cx="459.6" cy="47.5" r="4.5"/>
<circle class="f2" cx="496" cy="70" r="4.5"/>
<text class="t" x="510" y="74">đo được</text>
<line class="c1 thick" x1="486" y1="96" x2="504" y2="96"/>
<text class="ts" x="510" y="100">mô hình: 11 ms mỗi file</text>
<text class="ts" x="510" y="115">+ byte / (1100 MB/s)</text>
<text class="ts" x="315.1" y="200">12 MB: đạt nửa tốc độ</text>
</svg>
<figcaption>Hình 2. Tốc độ khi đọc nhiều file cùng một kích thước từ hệ thống file Lustre dùng chung của một cụm máy (hệ thống cũ, trước năm 2016; cả hai trục đều là thang log). Đường cong là công thức ở trên với hai con số, 11 ms và 1100 MB/s, được chọn bằng tay cho khớp. Nó đi sát cả năm điểm đo: với file đến khoảng 1 MB, hệ thống chỉ cung cấp 80 đến 90 file mỗi giây, bất kể file to hay nhỏ.
<span class="nb-credit">Dữ liệu: Aalto Scientific Computing, <a href="https://scicomp.aalto.fi/triton/usage/smallfiles/">Small files</a>. Đường cong do tính toán. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

**Tính tay.** ImageNet có 1.28 triệu ảnh huấn luyện, tổng cộng khoảng 147 GB. Với 90 file mỗi giây, một epoch mất $$1.28 \times 10^6 / 90 \approx 14{,}000$$ giây, gần bốn tiếng. Cũng chừng ấy byte nhưng nằm trong vài file lớn, đọc ở 1100 MB/s, chỉ mất $$147{,}000 / 1100 \approx 134$$ giây, hơn hai phút một chút. Ổ đĩa và dữ liệu vẫn vậy, nhưng đọc nhanh hơn khoảng một trăm lần.

Có hai lối thoát:

- **Đọc từng khối lớn hơn.** Gói nhiều mẫu vào một file lớn, để hàng nghìn mẫu chia nhau một lần chờ.
- **Đọc nhiều thứ cùng lúc.** Trong khi một yêu cầu đang chờ, các yêu cầu khác cũng có thể chờ song song. Muốn nhận $$r$$ file mỗi giây khi mỗi file mất $$L$$ giây, cần khoảng $$r \times L$$ yêu cầu đang chạy cùng lúc. Giả sử mỗi ảnh mất 50 ms. Với 2,900 ảnh mỗi giây của chiếc H100 ở trên, đó là $$2{,}900 \times 0.05 = 145$$ yêu cầu cùng lúc.

Lối thứ hai giải thích vì sao khi đọc từ kho lưu trữ đám mây, có thể cần nhiều tiến trình nạp dữ liệu hơn số lõi CPU: phần lớn chúng chỉ đang chờ. AWS, dịch vụ đám mây của Amazon, đã đo điều này trên kho lưu trữ S3 của họ, với một máy có 8 CPU ảo (số lõi mà máy trên đám mây cung cấp). Khi lấy từng ảnh lẻ, thông lượng còn tăng cho đến 64 tiến trình. Khi ảnh được gói trong file tar (file gói nhiều file nối tiếp nhau vào một file duy nhất), 8 tiến trình đã đủ giữ cho GPU bận hoàn toàn.

## Chọn định dạng file {#choosing-a-file-format}

Định dạng phù hợp tùy vào cách bạn đọc: đọc trọn từng mẫu lần lượt, hay đọc những mảnh bất kỳ một cách ngẫu nhiên.

| Dữ liệu của bạn | Định dạng | Vì sao |
|---|---|---|
| Vài chục nghìn file trên ổ đĩa trong máy | file thường | dễ xem; gói lại cũng không lợi bao nhiêu |
| Hàng triệu ảnh, đoạn âm thanh hoặc clip | **tar shard** (WebDataset) | đọc từ đầu đến cuối theo khối lớn; công cụ nào cũng mở được; không lấy nhanh được mẫu thứ *i* |
| Bảng, hoặc văn bản kèm thông tin phụ | **Parquet** | lưu theo cột nên chỉ cần đọc các cột bạn dùng; có nén; không hợp để lấy từng hàng lẻ |
| Văn bản đã chuyển thành token | file nhị phân phẳng, **ánh xạ bộ nhớ** | một mảng số nguyên; đọc đoạn nào cũng rẻ |
| Mảng lớn: ảnh chụp 3D, ảnh vệ tinh, kết quả mô phỏng | **HDF5** hoặc **Zarr**, chia chunk | đọc một vùng nhỏ mà không phải nạp cả mảng |

**Shard** là một trong các file lớn cùng nhau chứa toàn bộ tập dữ liệu. Trong các thử nghiệm của AWS, shard cỡ 100 MB đến 1 GB cho kết quả tốt.

**Ánh xạ bộ nhớ** (memory mapping) làm cho một file trông như một mảng trong bộ nhớ; hệ điều hành chỉ nạp một trang (page), tức một khối nhỏ vài KB, khi chương trình đọc thứ gì trong đó. Khóa học về mô hình ngôn ngữ CS336 của Stanford khuyên dùng cách này khi huấn luyện mô hình ngôn ngữ: file token có thể lớn hơn RAM rất nhiều. Với 2 byte mỗi token, một tỷ token là một file 2 GB.

**Chunk phải khớp với cách bạn đọc.** Các định dạng chia chunk lưu mảng thành nhiều khối nhỏ, và phải đọc rồi giải nén cả khối dù bạn chỉ cần một pixel trong đó. Lấy một ảnh 40,000 × 40,000 pixel mà bạn muốn cắt ngẫu nhiên các mảnh 256 × 256:

- Lưu theo từng hàng: một mảnh chạm vào 256 hàng đầy đủ, tức phải đọc $$256 \times 40{,}000 \approx 10$$ triệu pixel để dùng $$256 \times 256 \approx 65{,}000$$, gấp 156 lần mức cần.
- Lưu theo chunk 256 × 256: một mảnh ngẫu nhiên hầu như không bao giờ nằm khớp với lưới. Nó thường chạm 4 chunk, gấp 4 lần mức cần.
- Lưu theo chunk 2,048 × 2,048: phần lớn các mảnh nằm gọn trong một chunk, trung bình là khoảng 1.3 chunk. Nhưng mỗi chunk có số pixel gấp 64 lần một mảnh, nên phải đọc gấp khoảng 80 lần mức cần.

Chunk quá nhỏ lại đưa ta về vấn đề file nhỏ nếu mỗi chunk là một file riêng; tùy chọn **sharding** của Zarr gói nhiều chunk vào một file.

**Lưu dữ liệu dễ giải mã.** Mỗi epoch lại phải giải mã một ảnh thêm lần nữa, nên nếu giới hạn là CPU, hãy đổi thứ bạn lưu. PNG là lựa chọn tốn kém cho ảnh chụp: trong nghiên cứu năm 2026, huấn luyện từ file PNG chỉ chạy bằng khoảng một nửa tốc độ so với JPEG, vì CPU giải mã không kịp. Nếu mô hình chỉ nhìn các mảnh cắt 224 pixel, hãy lưu ảnh cỡ 300 pixel, đừng lưu cỡ 4,000 pixel của máy ảnh.

## Xáo trộn khi không thể truy cập ngẫu nhiên {#shuffling-without-random-access}

[[Stochastic Gradient Descent]] giả định mỗi batch là một mẫu ngẫu nhiên. Với file thường thì dễ: chỉ cần xáo trộn danh sách tên file. Nhưng khi đó mỗi mẫu được đọc từ một chỗ ngẫu nhiên, mỗi lần một lượt đọc nhỏ (truy cập ngẫu nhiên). Shard lớn sinh ra để tránh điều đó. Cách dung hòa thường dùng có hai phần: đọc các shard theo thứ tự ngẫu nhiên, rồi cho các mẫu đi qua một **shuffle buffer** (bộ đệm xáo trộn). Bộ đệm chứa chẳng hạn 5,000 mẫu; mỗi bước lấy ra một mẫu ngẫu nhiên và đưa mẫu tiếp theo của luồng vào chỗ trống.

Bộ đệm chỉ trộn các mẫu nằm gần nhau trong luồng. Muốn ra thì một mẫu phải vào bộ đệm trước đã, nên nó chỉ có thể tiến lên nhiều nhất 5,000 vị trí. Nếu mỗi shard chứa 1,250 ảnh, bộ đệm 5,000 chỉ trộn khoảng bốn shard. Điều đó ổn nếu bản thân mỗi shard đã là một hỗn hợp ngẫu nhiên, và rất tệ nếu các shard theo đúng thứ tự thư mục ban đầu, hết lớp này đến lớp khác.

<figure class="nb-fig">
<img src="/assets/img/notebook/data-loading-shuffling.png" alt="Bốn khung vẽ accuracy trên tập huấn luyện theo epoch cho VGG19 và ResNet18. Hàng trên, dữ liệu lưu theo từng lớp: xáo trộn mỗi epoch và xáo trộn một lần đều đạt khoảng 100%, bộ đệm cửa sổ trượt chỉ ở gần 12% với VGG19 và 35% với ResNet18, còn không xáo trộn thì nằm ở 10%. Hàng dưới, dữ liệu được xáo trộn một lần trước khi lưu: mọi cách trùng nhau và đạt khoảng 100%." width="680" loading="lazy">
<figcaption>Hình 3. Accuracy huấn luyện của hai mô hình phân loại ảnh, VGG19 và ResNet18, trên CIFAR-10 (ảnh nhỏ thuộc 10 lớp, nên đoán mò được 10%) với các kiểu xáo trộn khác nhau. Trên: file được sắp theo lớp. "Sliding-window" chính là shuffle buffer thông thường, ở đây lớn bằng 10% tập dữ liệu. Mỗi lúc nó chỉ chứa một hoặc hai lớp, và nó dừng ở gần 12% với VGG19 và 35% với ResNet18. (MRS là một cách xáo trộn một phần khác.) Dưới: file đã được xáo trộn một lần trước khi huấn luyện, và cách nào cũng tốt, kể cả đọc thẳng từ đầu đến cuối.
<span class="nb-credit">Nguồn: Xu et al. (2022), <a href="https://arxiv.org/abs/2206.05830">Stochastic Gradient Descent without Full Data Shuffle</a>, Fig. 2, cắt lấy các khung c, d, g và h, sắp lại chú giải. CC BY 4.0.</span></figcaption>
</figure>

Hình 3 cho ta quy tắc thực hành: **xáo trộn toàn bộ tập dữ liệu một lần, trước khi ghi ra các shard.** Sau đó shard nào cũng đã là một hỗn hợp ngẫu nhiên, nên chỉ cần thứ tự shard ngẫu nhiên và một bộ đệm nhỏ. Nếu không thể ghi lại dữ liệu, hãy đổ đầy bộ đệm từ nhiều shard cùng lúc: trong cùng bài báo, bộ đệm bằng 2% dữ liệu, lấy từ các khối ngẫu nhiên, cho kết quả ngang với xáo trộn toàn bộ.

Hãy đặt bộ đệm *trước* khâu giải mã. Năm nghìn ảnh JPEG cỡ 112 KiB chiếm khoảng 0.6 GB. Giải mã xong, mỗi ảnh thành 3 màu × 224 × 224 pixel × 4 byte, khoảng 0.6 MB, nên cũng chừng ấy ảnh chiếm 3 GB. Mỗi tiến trình nạp dữ liệu có bộ đệm riêng và cần chừng ấy.

## Bên trong DataLoader của PyTorch {#inside-the-pytorch-dataloader}

Trong PyTorch, data loader là một đối tượng tên là `DataLoader`, bọc lấy tập dữ liệu của bạn và phát ra từng batch ([[PyTorch Essentials]] chỉ cách dùng). Tham số `num_workers` định số tiến trình riêng, gọi là **worker**, lo chuẩn bị dữ liệu. Với `num_workers=8`, tám worker tự chuẩn bị trọn từng batch, và mỗi worker giữ sẵn `prefetch_factor` batch (mặc định là 2). Có hai hệ quả hay làm người ta bất ngờ.

**Bộ nhớ tăng theo số worker.** Một batch gồm 1,024 ảnh đã giải mã, mỗi ảnh 0.6 MB như ở trên, nặng 617 MB. Với 8 worker, mỗi worker 2 batch, có 16 batch nằm chờ trong bộ nhớ, gần 10 GB; với 48 worker là 96 batch, 59 GB. Trong nghiên cứu năm 2026, bộ nhớ CPU tăng khoảng 2.7 GiB cho mỗi worker, đến 137 GiB với 48 worker, trong khi tốc độ ngừng tăng từ 8 worker. Vì vậy hãy dùng số worker nhỏ nhất đủ giữ cho GPU bận. Gửi ảnh dưới dạng số nguyên 8 bit rồi đổi sang số thực trên GPU làm mỗi batch nhỏ đi bốn lần, vì một số thực 32 bit chiếm 4 byte còn số nguyên 8 bit chỉ chiếm 1.

Kiểu tăng thứ hai trông giống rò rỉ bộ nhớ, tức bộ nhớ mà chương trình lấy rồi không bao giờ trả lại. Trên Linux, lúc đầu các worker dùng chung bộ nhớ của tiến trình chính, và hệ thống chỉ sao chép một trang khi có tiến trình ghi vào đó. Giả sử đối tượng dataset giữ một list Python gồm một triệu tên file. Python giữ một bộ đếm ngay cạnh mỗi đối tượng (bộ đếm tham chiếu, cho biết bao nhiêu chỗ đang dùng đối tượng) và cập nhật nó ngay cả khi chương trình chỉ đọc. Vì vậy đọc list cũng là ghi, và mỗi worker dần dần có một bản sao riêng. Cách sửa là giữ những danh sách như vậy trong một mảng duy nhất. `torch.Tensor` là lựa chọn an toàn nhất: nó được đặt trong bộ nhớ dùng chung và chỉ lưu một lần, dù worker được khởi động theo cách nào (Wu, 2022).

**Số ngẫu nhiên có thể bị lặp.** Tăng cường dữ liệu ngẫu nhiên cần một bộ sinh số ngẫu nhiên. Bộ sinh số khởi đầu từ một con số gọi là **seed**, và cùng một seed luôn cho cùng một dãy số. Vì vậy mỗi worker cần một seed khác nhau. PyTorch hiện nay lo việc này cho `torch`, `random` và bộ sinh số toàn cục của NumPy: mỗi worker nhận một seed khác nhau. Nhưng nó không thể đặt lại seed cho bộ sinh số do bạn tự tạo.

Giả sử bạn viết `self.rng = np.random.default_rng(0)` trong `__init__` của dataset, tức tạo một bộ sinh số với seed 0 khi dataset được dựng. Khi đó worker nào cũng nhận một bản sao y hệt. Chúng tôi đã thử với bốn worker, và cả bốn cho ra cùng những số "ngẫu nhiên" như nhau. Epoch sau lại lặp đúng những số đó, vì mặc định các worker khởi động lại ở mỗi epoch. Khi đó dữ liệu tăng cường kém đa dạng hơn bạn nghĩ, mà không có lỗi nào được báo.

Cách sửa là tạo bộ sinh số bên trong worker, với seed lấy từ `torch.initial_seed()`, hàm trả về seed PyTorch riêng của worker, hoặc tạo riêng cho từng mẫu, từ một seed và chỉ số của mẫu.

Dataset đọc theo luồng (`IterableDataset`) lại lặp theo một kiểu khác: worker nào cũng chạy qua toàn bộ luồng, nên hai worker sẽ đưa ra mỗi mẫu hai lần, trừ khi mỗi worker chỉ lấy các shard của riêng mình. WebDataset và thư viện `datasets` của Hugging Face tự chia shard giữa các worker cho bạn; lớp bạn tự viết thì phải tự chia bằng `torch.utils.data.get_worker_info()`.

## Nhiều GPU, và chạy tiếp sau khi dừng {#several-gpus-and-resuming}

Huấn luyện trên nhiều GPU thường chạy một tiến trình huấn luyện cho mỗi GPU, và mỗi tiến trình phải thấy các mẫu khác nhau. Với dataset mà mẫu nào cũng lấy được theo số thứ tự, `DistributedSampler` lo việc này: nó xáo trộn các số thứ tự rồi chia cho mỗi tiến trình một phần riêng. Hãy gọi `sampler.set_epoch(epoch)` ở mỗi epoch, nếu không thứ tự sẽ không bao giờ đổi. Nếu tập dữ liệu không chia đều được, nó lặp lại vài mẫu: 10,001 mẫu trên 8 GPU thành 10,008, bội số tiếp theo của 8. Điều đó vô hại khi huấn luyện, nhưng làm điểm test bạn báo cáo hơi sai. Với dữ liệu chia shard, hãy để số shard là bội số của số GPU, để GPU nào cũng nhận phần bằng nhau.

Khi một lần chạy dài bị sập giữa epoch, chỉ khôi phục mô hình là chưa đủ: data loader bắt đầu lại epoch từ đầu, và các mẫu ở phần đầu epoch bị thấy hai lần. `StatefulDataLoader` của `torchdata`, một thư viện bổ trợ của dự án PyTorch, thay thế trực tiếp cho `DataLoader`, và có thể lưu rồi khôi phục vị trí của nó bằng `state_dict()`. Mặc định nó quay lại vị trí cũ bằng cách bỏ qua lần lượt các mẫu đã dùng, nên có thể chậm.

## Nên thử gì, theo thứ tự {#what-to-try-in-order}

Bắt đầu bằng ba lần chạy ở trên. Sau đó dừng lại ngay khi GPU đã luôn bận.

**Nếu giới hạn là CPU:**

1. Tăng dần `num_workers`, tối đa bằng số lõi CPU bạn được dùng. Trên cụm máy dùng chung, bạn chỉ có số lõi đã xin, nên hãy kiểm tra xem job của bạn có thật sự được cấp chừng ấy không ([[Job Schedulers and Slurm]]).
2. Lưu ảnh nhỏ hơn, dùng JPEG thay vì PNG.
3. Dùng `torchvision.transforms.v2`, bộ hàm tăng cường ảnh của PyTorch, trên tensor 8 bit thay cho ảnh ở định dạng của PIL, thư viện ảnh thông dụng của Python. Tài liệu của nó khuyên như vậy. Đổi sang số thực ở bước cuối.
4. Chuyển việc giải mã hoặc tăng cường dữ liệu sang GPU, bằng NVIDIA DALI hoặc TorchCodec, hai thư viện làm việc này. Cách này tốn thêm chút thời gian và bộ nhớ của GPU.

**Nếu giới hạn là nơi lưu trữ:**

1. Chép tập dữ liệu từ hệ thống file qua mạng sang ổ đĩa trong máy khi job bắt đầu. Hãy chép một file đã gói (chẳng hạn tar), đừng chép một triệu file.
2. Gói các file nhỏ thành shard, sau khi xáo trộn một lần.

**Nếu cả hai đều không phải,** thời gian nằm ở mô hình: xem [[Profiling and Speeding Up Training]].

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">GPU của bạn huấn luyện được 1,200 ảnh mỗi giây. Mỗi ảnh là một file JPEG 500 KB, một lõi CPU giải mã được 80 ảnh mỗi giây, bạn có 12 lõi và một ổ đĩa đọc 2 GB/s. Bạn huấn luyện nhanh đến đâu, và cái gì giới hạn bạn?</summary>

Nơi lưu trữ: $$2 \times 10^9 / (5 \times 10^5) = 4{,}000$$ ảnh mỗi giây. CPU: $$12 \times 80 = 960$$. GPU: 1,200. Giá trị nhỏ nhất là 960, vậy CPU là giới hạn. GPU làm 960 trên 1,200 ảnh mỗi giây, tức 80%, và ngồi không khoảng 20% thời gian. Lưu ảnh nhỏ hơn thì có ích; ổ đĩa nhanh hơn thì không.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một hệ thống file dùng chung cần 5 ms cho mỗi file và có băng thông 1 GB/s. Bạn đọc lần lượt từng file 100 KB với tốc độ bao nhiêu, và file nên lớn cỡ nào để đạt một nửa băng thông?</summary>

Mỗi file mất 5 ms để chờ cộng $$100 \text{ KB} / (1 \text{ GB/s}) = 0.1$$ ms để truyền, tức 5.1 ms. Như vậy là $$1000 / 5.1 \approx 196$$ file hay 20 MB mỗi giây: chỉ 2% băng thông. Một nửa tốc độ đạt được tại $$s = L \times B = 0.005 \times 10^9 = 5$$ MB ([Vì sao hàng triệu file nhỏ lại chậm](#why-millions-of-small-files-are-slow)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn gói một tập dữ liệu thành tar shard bằng cách đi lần lượt qua các thư mục đặt tên theo lớp, và dùng shuffle buffer 2,000 mẫu. Loss huấn luyện nhảy lên nhảy xuống và accuracy kém. Vì sao?</summary>

Mỗi shard chỉ chứa một hoặc vài lớp, và bộ đệm mỗi lúc chỉ trộn vài shard, nên mỗi đoạn huấn luyện chỉ thấy ít lớp (Hình 3, hàng trên). Hãy xáo trộn danh sách file một lần trước khi ghi ra các shard.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Lần chạy thử đầu tiên trên 5% dữ liệu cho thấy GPU bận hoàn toàn. Trên toàn bộ dữ liệu, mức sử dụng tụt xuống 40% sau vài phút đầu. Lý do nhiều khả năng là gì?</summary>

5% dữ liệu nằm vừa trong page cache, nên sau lượt đầu, lần chạy thử không hề đọc đĩa. Toàn bộ dữ liệu thì không vừa, và nơi lưu trữ không theo kịp. Hãy đo với toàn bộ dữ liệu, hoặc khi chưa có gì trong cache.

</details>

## Tìm hiểu thêm {#learn-more}

- Andersen et al. (2026), [Anatomy of a Data Pipeline in Deep Learning Training](https://arxiv.org/abs/2611.37532): các phép đo mới nhất trên văn bản, ảnh, ảnh chụp 3D và tiếng nói, kèm lời khuyên rõ ràng.
- Mohan et al. (2021), [Analyzing and Mitigating Data Stalls in DNN Training](https://arxiv.org/abs/2007.06775): nguồn gốc của thuật ngữ và của phép thử ba lần chạy.
- Yuxin Wu, [Demystify RAM Usage in Multi-Process Data Loaders](https://ppwwyyxx.com/blog/2022/Demystify-RAM-Usage-in-Multiprocess-DataLoader/): vì sao bộ nhớ của worker tăng dần, kèm số đo và cách sửa.
- AWS, [Applying data loading best practices for ML training with Amazon S3 clients](https://aws.amazon.com/blogs/machine-learning/applying-data-loading-best-practices-for-ml-training-with-amazon-s3-clients): so sánh file nhỏ với shard, đo trên lưu trữ đám mây.
- [PyTorch documentation, torch.utils.data](https://docs.pytorch.org/docs/stable/data.html): tài liệu tra cứu về worker, seed và cách khởi động tiến trình.
- [Stanford CS336, Language Modeling from Scratch](https://cs336.stanford.edu/): bài tập đầu tiên xây một data loader ánh xạ bộ nhớ cho token.
- Hugging Face, [Streaming datasets: 100x More Efficient](https://huggingface.co/blog/streaming-datasets): khi nào đọc trực tiếp từ đám mây có thể thay cho việc tải về.
- Zarr, [Performance guide](https://zarr.readthedocs.io/en/stable/user-guide/performance/): chọn kích thước chunk và shard cho mảng lớn.
