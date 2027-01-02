---
title: Tokenization
updated: 2027-01-02
order: 2
tags: [llms, nlp]
aliases: [BPE, Byte-Pair Encoding, Tokenizer]
---
> **Vì sao quan trọng?** Một [[Language Model|mô hình ngôn ngữ]] không đọc chữ cái hay từ; nó đọc các token, tức những mẩu văn bản, mỗi mẩu được thay bằng số thứ tự (**id**) của nó trong một danh sách cố định gọi là bộ từ vựng. Tokenizer là chương trình cắt văn bản thành các token. Nó quyết định kích thước từ vựng $$V$$, và qua đó quyết định bảng [[Embeddings|embedding]] có bao nhiêu hàng và lớp [[Softmax]] cuối cùng phải tính bao nhiêu xác suất. Nó quyết định một tài liệu trở thành bao nhiêu token. Nó cũng giải thích một số lỗi kỳ lạ của mô hình ngôn ngữ, chẳng hạn cộng sai hay đếm sai số chữ cái.

**Cần biết trước:** [[Language Models]] · [[Embeddings]] · [[Softmax]] · [[Attention]]<br>**Đọc tiếp:** [[Pretraining and Scaling Laws]] · [[Decoding and Sampling]] · [[Reasoning and Chain-of-Thought]] · [[Vision Transformer]]
{: .nb-path}

## Ký tự, từ hay từ con? {#characters-words-or-subwords}
Có hai thái cực, và cả hai đều tệ. **Ký tự** cho bộ từ vựng rất nhỏ và không bao giờ gặp ký hiệu lạ, nhưng chuỗi trở nên rất dài: "language" là 8 token thay vì 1. Chi phí của [[Attention]] tăng theo bình phương độ dài, nên số token gấp 8 lần thì tốn gấp 64 lần. **Cả từ** (mỗi từ một token) cho chuỗi ngắn, nhưng bộ từ vựng sẽ cần một mục cho mọi tên riêng, lỗi chính tả, con số và dạng của từ ("walk", "walks", "walked"). Từ nào không có trong đó sẽ bị thay bằng một token đặc biệt "không biết" (unknown), và mô hình không còn biết được đó là từ gì.

Tokenization theo **từ con** (subword) nằm ở giữa: từ thông dụng được một token riêng ("the", " language"), còn từ hiếm được ghép lại từ các mảnh thông dụng ("token" + "ization"). Byte-pair encoding (BPE) tìm ra các mảnh đó bằng một quy tắc đơn giản: bắt đầu từ từng ký tự, rồi lặp đi lặp lại việc gộp hai mảnh đứng cạnh nhau nhiều lần nhất. Quy tắc này gọi là **greedy** (tham lam), vì ở mỗi bước nó lấy cặp tốt nhất mà không hề nhìn xa hơn.

Hình 1 cho thấy sự khác biệt này khi dịch từ tiếng Anh sang tiếng Đức. Độ cao của đường cong là **unigram F1**, một điểm số từ 0 đến 1 cho biết từng từ riêng lẻ được dịch tốt đến đâu: điểm cao khi các từ trong bản dịch của hệ thống cũng có mặt trong bản dịch của con người, và ngược lại. Các từ được xếp theo mức độ thường gặp trong dữ liệu huấn luyện. Mọi hệ thống đều xử lý từ thông dụng tốt như nhau. Chúng khác nhau ở các từ hiếm, vì mô hình theo từ không có mục nào cho những từ đó, còn mô hình theo từ con vẫn ghép được chúng từ các mảnh.

<figure class="nb-fig">
<img src="/assets/img/notebook/tokenization-rare-word-f1.png" alt="Biểu đồ đường của unigram F1, từ 0 đến 1, theo thứ hạng tần suất của từ trong tập huấn luyện trên trục log từ 1 đến khoảng 2 triệu, cho năm hệ thống dịch từ tiếng Anh sang tiếng Đức. Mọi đường cong trùng nhau, giảm từ 0.83 xuống khoảng 0.45, cho tới hạng 50,000 (đường xám thứ nhất). Sau hạng 500,000 (đường xám thứ hai), hệ thống theo từ dùng token không biết (WUnk, chấm đen) rơi về 0, hệ thống theo từ có từ điển dự phòng (WDict, đen liền) giảm còn khoảng 0.17, còn các hệ thống BPE (cam) và cặp ký tự (đỏ, xanh nét đứt) vẫn ở gần 0.3." width="460" loading="lazy">
<figcaption>Hình 1. Chất lượng dịch theo từng từ (unigram F1, Anh→Đức) theo tần suất của từ trong dữ liệu huấn luyện, từ từ phổ biến nhất (hạng 1) đến những từ chỉ gặp một lần hoặc chưa bao giờ gặp. Đến hạng 50,000, mọi hệ thống như nhau. Vượt qua bộ từ vựng 500,000 từ của các hệ thống theo từ, hệ thống ghi ra token không biết (WUnk) đạt điểm 0. Hệ thống tra những từ đó trong một từ điển song ngữ (WDict) đạt khoảng 0.17. Các hệ thống theo từ con đạt khoảng 0.3: BPE màu cam, còn các hệ thống cắt từ hiếm thành từng cặp ký tự (character bigram) màu đỏ và xanh.
<span class="nb-credit">Nguồn: Sennrich, Haddow &amp; Birch (2016), <a href="https://arxiv.org/abs/1508.07909">Neural Machine Translation of Rare Words with Subword Units</a>, Hình 2. CC BY 4.0.</span></figcaption>
</figure>

Cùng ý tưởng đó còn vượt ra ngoài văn bản: một [[Vision Transformer]] tách ảnh thành các mảnh (patch) kích thước cố định, đóng vai trò như các từ con.

## Byte-pair encoding {#byte-pair-encoding}
**Huấn luyện BPE** (Sennrich và cộng sự, 2016):

1. Tách văn bản huấn luyện thành các từ (bước này gọi là pre-tokenization) và đếm xem mỗi từ xuất hiện bao nhiêu lần. Sau đó tách mỗi từ thành các ký hiệu gốc, ví dụ từng chữ cái.
2. Đếm mọi cặp ký hiệu đứng cạnh nhau. Một cặp nằm trong một từ xuất hiện 6 lần thì được tính 6 lần.
3. Gộp cặp phổ biến nhất thành một ký hiệu mới ở mọi chỗ, và ghi lại quy tắc gộp này.
4. Lặp lại cho đến khi bộ từ vựng đạt kích thước mong muốn: $$V = (\text{number of base symbols}) + (\text{number of merges})$$.

**Mã hóa** (encoding) nghĩa là cắt văn bản mới thành các token. Ta tách nó thành các ký hiệu gốc, rồi áp dụng các phép gộp đã học *theo đúng thứ tự đã học*, ở chỗ nào khớp. Nếu không phép gộp nào khớp, văn bản cứ để nguyên ở dạng ký hiệu gốc, nên mọi văn bản gồm các ký hiệu gốc đã biết đều mã hóa được.

## Tính tay BPE trên một kho văn bản đồ chơi {#bpe-on-a-toy-corpus-by-hand}
Kho văn bản (corpus) đồ chơi kinh điển trong bài báo BPE: "low" ×5, "lower" ×2, "newest" ×6, "widest" ×3. Corpus là một tập hợp văn bản, và ×5 nghĩa là từ đó xuất hiện 5 lần. Các ký hiệu gốc là 10 chữ cái l, o, w, e, r, n, s, t, i, d. Đếm theo chữ cái, corpus dài $$5 \cdot 3 + 2 \cdot 5 + 6 \cdot 6 + 3 \cdot 6 = 79$$ ký hiệu. Trong bảng, dấu chấm ngăn cách các từ, và chỉ những từ bị phép gộp thay đổi mới được ghi ra.

| lần gộp | cặp phổ biến nhất | số lần | corpus sau khi gộp | số token |
|---|---|---|---|---|
| 0 | — | — | l o w · l o w e r · n e w e s t · w i d e s t | 79 |
| 1 | e + s | 9 | n e w **es** t · w i d **es** t | 70 |
| 2 | es + t | 9 | n e w **est** · w i d **est** | 61 |
| 3 | l + o | 7 | **lo** w · **lo** w e r | 54 |
| 4 | lo + w | 7 | **low** · **low** e r | 47 |
| 5 | n + e | 6 | **ne** w est | 41 |
| 6 | ne + w | 6 | **new** est | 35 |

Con số 9 từ đâu ra? Cặp (e, s) xuất hiện một lần trong "newest" (×6) và một lần trong "widest" (×3): $$6 + 3 = 9$$. Sau khi gộp, mỗi chỗ trong 9 chỗ này bớt đi một token, nên còn $$79 - 9 = 70$$ token. Ở lần gộp 1, cặp (s, t) cũng có 9; khi hai cặp thường gặp như nhau, một quy tắc cố định sẽ quyết định (ở đây: cặp nào gặp trước thì chọn). Sau 6 lần gộp, bộ từ vựng có $$10 + 6 = 16$$ ký hiệu và corpus co lại từ 79 còn 35 token.

Giờ hãy mã hóa những từ **không có trong dữ liệu huấn luyện** bằng cách chạy lại các phép gộp theo thứ tự:

- "lowest": l o w e s t → (gộp 1) l o w es t → (2) l o w est → (3) lo w est → (4) **low est**: 2 token.
- "newer": n e w e r → (5) ne w e r → (6) **new e r**: 3 token.

Trên corpus này, các phép gộp tình cờ tìm ra một gốc từ, "low", và một hậu tố, "est". Nhưng BPE không biết gì về cấu tạo (hình thái) của từ; nó chỉ đếm. Một tokenizer BPE huấn luyện trên văn bản tiếng Anh thật đã cắt "tricycles" thành "t", "ric", "y", "cles" (Bostrom và Durrett, 2020). Từ con có ích vì một lý do đơn giản hơn: các từ dùng chung những mảnh thông dụng. Vì vậy "lowest", dù không có trong corpus, chỉ cần 2 token thay vì 6 chữ cái.

<figure class="nb-fig">
<div class="nb-widget" data-widget="tokenizer" data-config='{"text":"low lower lowest newer wider low lower lowest newest widest low low newest newest","merges":8}'></div>
<figcaption>Thử xem: BPE được huấn luyện trên đoạn văn bản trong ô. Kéo thanh trượt để tăng số lần gộp và xem những mảnh thông dụng như "low" và "est" trở thành một token duy nhất trong khi tổng số token giảm xuống. Sửa đoạn văn bản để huấn luyện trên văn bản của riêng bạn.</figcaption>
</figure>

### WordPiece và Unigram {#wordpiece-and-unigram}
BPE là phương pháp từ con phổ biến nhất, nhưng không phải duy nhất.

**WordPiece**, phương pháp dùng trong mô hình ngôn ngữ BERT của Google, cũng gộp các cặp, nhưng không chỉ đơn giản lấy cặp thường gặp nhất. Một cặp có thể thường gặp chỉ vì hai thành phần của nó có mặt khắp nơi. Vì vậy WordPiece chia số lần xuất hiện của cặp cho số lần xuất hiện của từng thành phần. Trong corpus đồ chơi, e xuất hiện một lần trong mỗi từ "lower" (×2), hai lần trong mỗi từ "newest" (×6) và một lần trong mỗi từ "widest" (×3), tổng cộng $$2 + 12 + 3 = 17$$ lần:

| cặp | số lần của cặp | số lần của hai thành phần | điểm |
|---|---|---|---|
| e + s | 9 | e: 17, s: 9 | $$9 / (17 \cdot 9) \approx 0.06$$ |
| i + d | 3 | i: 3, d: 3 | $$3 / (3 \cdot 3) \approx 0.33$$ |

BPE gộp e + s trước, vì cặp này xuất hiện nhiều hơn. WordPiece lại chọn i + d: cặp này hiếm hơn, nhưng ở đây i và d không bao giờ tách rời nhau, còn e thì xuất hiện ở nhiều chỗ khác nữa. Khi mã hóa một từ, WordPiece lấy mảnh dài nhất có trong từ vựng khớp với phần đầu của từ, cắt nó ra, rồi làm tương tự với phần còn lại.

**Unigram**, được dùng chẳng hạn trong mô hình T5 của Google qua thư viện SentencePiece, đi theo hướng ngược lại. Nó bắt đầu với nhiều mảnh ứng viên hơn hẳn mức cần thiết và gán cho mỗi mảnh một xác suất. Xác suất của một cách tách là tích xác suất của các mảnh. Sau đó nó lặp lại việc xóa những mảnh mà khi bỏ đi, xác suất của cả corpus giảm ít nhất, cho đến khi bộ từ vựng đạt kích thước mong muốn. Khi mã hóa một từ, nó so sánh các cách tách có thể và lấy cách có xác suất cao nhất, thay vì chạy lại từng phép gộp. Trong một so sánh huấn luyện các mô hình giống hệt nhau ở mọi điểm khác, Unigram ngang hoặc hơn BPE, và các mảnh của nó bám sát cấu tạo từ hơn (Bostrom và Durrett, 2020).

## Làm việc với byte {#working-with-bytes}
Unicode, danh sách chuẩn gồm ký tự của mọi hệ chữ viết, có hơn 170,000 ký tự, quá nhiều để làm bộ từ vựng gốc. Máy tính lưu mỗi ký tự thành một hoặc nhiều byte, thường theo định dạng UTF-8. Một byte gồm 8 bit, nên chỉ có $$2^8 = 256$$ giá trị khác nhau. BPE mức byte (dùng trong GPT-2 và các mô hình GPT về sau của OpenAI) chạy BPE trên các byte này thay vì trên ký tự. Bộ từ vựng gốc của nó có đúng 256 ký hiệu, và mọi văn bản đều viết được bằng chúng. Một chữ cái tiếng Anh là một byte; "é" là 2 byte, "ệ" và "猫" là 3, một emoji như 🙂 là 4. Bộ từ vựng của GPT-2 gồm $$256 + 50{,}000 \text{ merges} + 1$$ token đặc biệt đánh dấu hết văn bản $$= 50{,}257$$. Những tokenizer khác (SentencePiece, được mô hình mở Llama 2 của Meta dùng) làm việc trên ký tự và chỉ dùng byte với những ký tự không có trong bộ từ vựng của chúng.

## Quy tắc pre-tokenization {#pre-tokenization-rules}
Tokenizer kiểu GPT trước hết tách văn bản bằng một biểu thức chính quy (regular expression), một mẫu văn bản mà ở đây dùng để tách riêng chữ cái, chữ số, dấu câu và khoảng trắng, để các phép gộp không bao giờ vượt qua những ranh giới đó, và chúng giữ khoảng trắng đứng trước như một phần của từ: " cat" và "cat" là hai token khác nhau. Một số tokenizer tách số thành từng chữ số (Llama 2) hoặc thành các cụm tối đa ba chữ số (tokenizer của GPT-4).

Pre-tokenization chỉ là một công đoạn trong một pipeline dài hơn (Hình 2): chuẩn hóa (ví dụ chuyển về chữ thường hoặc làm sạch Unicode), pre-tokenization thành các từ, bản thân mô hình từ con, và một bước hậu xử lý thêm vào các token đặc biệt.

<figure class="nb-fig">
<img src="/assets/img/notebook/tokenization-pipeline.svg" alt="Sơ đồ luồng. Cột trái: 'Hello how are U tday?' trở thành 'hello how are u tday?' sau bước chuẩn hóa, rồi thành danh sách [hello, how, are, u, tday, ?] sau pre-tokenization, rồi [hello, how, are, u, td, ##ay, ?] sau mô hình, rồi [CLS, hello, how, are, u, td, ##ay, ?, SEP] sau bước hậu xử lý. Cột phải ghi tên bốn công đoạn: Normalization, Pre-tokenization, Model, Postprocessor." width="440" loading="lazy">
<figcaption>Hình 2. Các công đoạn mà một tokenizer áp dụng lên văn bản thô, minh họa với một tokenizer WordPiece kiểu BERT. Bước chuẩn hóa chuyển văn bản về chữ thường; pre-tokenization tách nó thành các từ và dấu câu, để không phép gộp nào vượt qua được những ranh giới đó; mô hình từ con tách từ lạ "tday" thành "td" và "##ay" (## đánh dấu phần nối tiếp của một từ trong WordPiece; còn BPE mức byte thì đánh dấu đầu từ bằng khoảng trắng đứng trước); bước hậu xử lý thêm các token đặc biệt mà mô hình cần.
<span class="nb-credit">Nguồn: Hugging Face, <a href="https://huggingface.co/learn/llm-course/chapter6/4">LLM Course, chapter 6: Normalization and pre-tokenization</a>. Apache-2.0.</span></figcaption>
</figure>

Tất cả những lựa chọn trên cùng quyết định id nào ứng với mẩu văn bản nào. Vì vậy một mô hình đã huấn luyện phải luôn được dùng với đúng tokenizer lúc huấn luyện nó, kể cả các token đặc biệt và bước chuẩn hóa. Với một tokenizer khác, id 500 có thể ứng với một mẩu văn bản khác với mẩu mà mô hình đã học cho nó.

## Chọn kích thước từ vựng {#choosing-the-vocabulary-size}
Số lần gộp quyết định $$V$$, và $$V$$ lớn hơn làm chuỗi ngắn lại nhưng làm các bảng của mô hình to ra.

**Từ vựng lớn hơn cho chuỗi ngắn hơn.** Mỗi phép gộp biến một cặp thông dụng thành một token, nên càng nhiều phép gộp thì cùng một đoạn văn bản càng tốn ít token (corpus đồ chơi ở trên giảm từ 79 xuống 35 token sau 6 lần gộp). Chuỗi ngắn hơn làm [[Attention]] rẻ hơn (chi phí của nó tăng theo bình phương độ dài), nhét được nhiều văn bản hơn vào context window (số token nhiều nhất mà mô hình đọc được cùng lúc), cần ít bước sinh hơn cho mỗi câu trả lời, và giúp một lần huấn luyện với số token cố định bao phủ được nhiều văn bản hơn. Lợi ích giảm dần theo từng phép gộp, vì mỗi phép gộp về sau ghép một cặp không thường gặp hơn cặp trước đó. Trong corpus đồ chơi, phép gộp 1 tiết kiệm 9 token, còn phép gộp 6 chỉ tiết kiệm 6.

**Từ vựng lớn hơn tốn tham số và tính toán.** Bảng [[Embeddings|embedding]] và lớp đầu ra trước [[Softmax]] đều có một hàng gồm $$d$$ con số cho mỗi mục trong từ vựng, với $$d$$ là độ dài các vector của mô hình. Như vậy mỗi bảng có $$V d$$ tham số. Tính một điểm số đầu ra cần $$d$$ phép nhân và khoảng $$d$$ phép cộng, nên cả $$V$$ điểm số cần khoảng $$2 V d$$ phép tính (FLOPs) cho mỗi token. Llama 3 8B của Meta, một mô hình có khoảng 8 tỷ tham số, có $$V = 128{,}256$$ và $$d = 4096$$. Nó dành $$2 \times 128{,}256 \times 4096 \approx 1.05$$ tỷ trong số tham số này (khoảng 13%) cho hai bảng đầu vào và đầu ra riêng biệt. Các token thêm vào khi từ vựng lớn lên cũng là những mẩu văn bản hiếm hơn. Mô hình gặp chúng ít hơn khi huấn luyện, nên có ít cơ hội học được vector tốt cho chúng; glitch token (xem bên dưới) là trường hợp cực đoan.

Các mô hình gần đây phần lớn dùng từ vựng lớn hơn các mô hình trước: GPT-2 (2019) dùng 50,257 token, Llama 2 (2023) dùng 32,000, tokenizer của GPT-4 (2023) khoảng 100,000, Llama 3 (2024) là 128,256, và vài mô hình mở về sau có hơn 200,000. Có hai lý do. Thứ nhất, phần còn lại của một Transformer có $$L$$ lớp gồm khoảng $$12 L d^2$$ tham số (xem [[Transformer]]). Con số này tăng theo $$d^2$$, còn các bảng chỉ tăng theo $$d$$, nên trong mô hình lớn hơn, các bảng chiếm tỷ lệ nhỏ hơn. Thứ hai, từ vựng lớn hơn có chỗ cho các mẩu code và các mẩu của ngôn ngữ khác tiếng Anh, nên những văn bản đó cần ít token hơn.

## Một token tốn bao nhiêu {#what-a-token-costs}
Với văn bản tiếng Anh và một bộ từ vựng hiện đại cỡ ~100k token, quy tắc ước lượng phổ biến là khoảng 4 ký tự, hay ¾ từ, cho mỗi token, nên một từ cần khoảng $$1 / 0.75 \approx 1.3$$ token. Code, từ hiếm và nhiều ngôn ngữ khác tiếng Anh cần nhiều token hơn cho mỗi từ. Vì lượng tính toán tăng theo số token, và các dịch vụ trả phí tính tiền theo token, cùng một nội dung khi đó sẽ tốn hơn. Nó cũng chiếm nhiều chỗ hơn trong context window.

Vì vậy, đừng bao giờ coi một token là một từ khi ước lượng chi phí hay độ dài ngữ cảnh; hãy đo bằng chính tokenizer thật. Các bài sau cũng đếm bằng token. [[Pretraining and Scaling Laws]] đưa ra quy tắc khoảng 20 token huấn luyện cho mỗi tham số của mô hình, và lượng đó là bao nhiêu văn bản thì tùy vào tokenizer. [[Decoding and Sampling]] chọn từng token một, nên viết ra một từ có thể mất vài bước. Cũng vì lý do đó, loss và perplexity tính trên mỗi token của các mô hình dùng tokenizer khác nhau không thể so sánh trực tiếp; thay vào đó hãy so sánh số bit trên mỗi byte (xem [[Language Models]]).

## Tokenization giải thích những hành vi kỳ lạ của LLM {#why-tokenization-explains-odd-llm-behaviour}
- **Đánh vần và đếm chữ cái.** Mô hình thấy " strawberry" là một hoặc vài id, chứ không phải mười chữ cái, mà id thì không cho biết gì về các chữ cái bên trong. Muốn đếm số chữ r, mô hình phải biết từng token được đánh vần thế nào. Nó chỉ học được điều này từ những văn bản tình cờ có đánh vần các từ.
- **Số học.** Nếu "1234" là một token còn "1235" bị tách thành "12" + "35", các chữ số không thẳng hàng theo hàng đơn vị, hàng chục..., và việc nhớ sang hàng bên trái rất khó học. Tách số thành từng chữ số, hoặc thành các cụm tính từ bên phải, sẽ giữ cho các hàng thẳng nhau. Độ lớn của hiệu ứng này đã được đo trên GPT-3.5 của OpenAI. Nó cắt một số dài thành các cụm ba chữ số từ bên trái, nên 8302080 thành 830|208|0, và cụm cuối có một, hai hay ba chữ số là tùy độ dài của số. Viết thành 8,302,080 buộc các vết cắt bắt đầu từ bên phải, nên cụm cuối luôn chứa hàng đơn vị, hàng chục và hàng trăm. Với thay đổi này, accuracy khi cộng các số có 7–9 chữ số tăng từ 75.6% lên 97.8% (Singh và Strouse, 2024).
- **Khoảng trắng và chữ hoa.** " Hello", "Hello" và "HELLO" có thể là ba id không có gì chung, và mô hình phải học từ dữ liệu rằng chúng cùng nghĩa. Một khoảng trắng ở cuối prompt cũng có ảnh hưởng. Token kế tiếp thông thường, chẳng hạn " cat", đã bắt đầu bằng một khoảng trắng, nên sau một khoảng trắng gõ sẵn nó không còn khớp nữa.
- **Chi phí không đều giữa các ngôn ngữ.** Một ngôn ngữ cần nhiều token hơn cho mỗi từ sẽ phải trả nhiều hơn cho mỗi yêu cầu, nhét được ít văn bản hơn vào ngữ cảnh, và được thấy ít từ hơn trên mỗi token huấn luyện. Với cùng một văn bản, tokenizer của ChatGPT và GPT-4 (2023) cần số token gấp khoảng 1.6 lần tiếng Anh khi viết bằng tiếng Ý, gấp 3 lần với tiếng Ả Rập, và gấp 15 lần với tiếng Shan, một ngôn ngữ ở Myanmar (Petrov và cộng sự, 2023).
- **Glitch token.** Một chuỗi xuất hiện nhiều trong dữ liệu huấn luyện tokenizer nhưng lại hiếm trong dữ liệu huấn luyện mô hình sẽ có id riêng, nhưng mô hình hầu như không bao giờ gặp id đó, nên embedding của nó vẫn gần với các giá trị ngẫu nhiên ban đầu. Khi một token như vậy xuất hiện trong prompt, đầu ra trở nên khó đoán. Ví dụ nổi tiếng là " SolidGoldMagikarp". Một đợt quét nhiều mô hình mở tìm thấy những token huấn luyện chưa đủ như vậy ở mọi mô hình, thường chiếm 0.1–1% bộ từ vựng (Land và Bartolo, 2024).

**Bỏ hẳn tokenizer được không?** Đưa thẳng byte thô vào mô hình sẽ xóa được phần lớn các hiệu ứng này, nhưng khi đó văn bản tiếng Anh dài ra khoảng bốn lần (một token ứng với khoảng 4 chữ cái, mỗi chữ cái là một byte), và [[Attention]] trên độ dài gấp 4 tốn gấp khoảng 16 lần. Vì vậy các mô hình mức byte gom byte lại ngay bên trong mạng. Byte Latent Transformer chạy Transformer lớn của nó trên các mảnh (patch) gồm nhiều byte, và mở một mảnh mới ở chỗ khó đoán được byte kế tiếp; trong các thử nghiệm với tối đa 8 tỷ tham số, nó ngang với các mô hình dùng token (Pagnoni và cộng sự, 2024). H-Net đi thêm một bước: nó học luôn chỗ cắt cùng với phần còn lại của mạng; với cùng lượng tính toán và dữ liệu, nó vượt một Transformer dùng token BPE (Hwang và cộng sự, 2025). Dù vậy, tokenizer theo từ con vẫn là lựa chọn mặc định.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Huấn luyện BPE trên kho văn bản "hug" ×5, "pug" ×2, "hugs" ×3. Hai phép gộp đầu tiên là gì, và sau đó kho văn bản còn bao nhiêu token?</summary>

Cặp (u, g) có mặt trong mọi từ, tổng cộng $$5 + 2 + 3 = 10$$ lần, nên phép gộp 1 là u + g. Tiếp theo, (h, ug) xuất hiện $$5 + 3 = 8$$ lần, so với 3 lần của (ug, s) và 2 lần của (p, ug), nên phép gộp 2 là h + ug. Ban đầu kho văn bản có $$5 \cdot 3 + 2 \cdot 3 + 3 \cdot 4 = 33$$ chữ cái. Hai phép gộp bớt đi 10 và 8 token, còn lại $$33 - 10 - 8 = 15$$: "hug" ×5, "p ug" ×2, "hug s" ×3.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một LLM mạnh đếm sai số chữ r trong "strawberry". Vì sao việc này khó với nó, dù nó viết từ đó đúng chính tả?</summary>

Mô hình không hề thấy các chữ cái: " strawberry" đến với nó dưới dạng một hoặc vài mã token. Muốn đếm chữ cái, nó phải biết cách đánh vần của từng token, điều nó chỉ học được một cách gián tiếp. Yêu cầu nó đánh vần từ đó ra trước, mỗi bước một chữ, sẽ đưa các chữ cái vào ngữ cảnh để nó đếm được.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình có $$d = 4096$$, với bảng đầu vào và bảng đầu ra riêng, tăng từ vựng từ 50,000 lên 100,000 token. Việc này thêm bao nhiêu tham số, và đổi lại được gì?</summary>

Mỗi bảng lớn thêm $$50{,}000 \times 4096 \approx 205$$ triệu tham số, tổng cộng khoảng 410 triệu. Đổi lại, cùng một văn bản cần ít token hơn: attention rẻ hơn, nhét được nhiều văn bản hơn vào context window và cần ít bước sinh hơn, nhưng lợi ích giảm dần vì các phép gộp thêm vào chỉ gộp những cặp hiếm hơn (xem [Chọn kích thước từ vựng](#choosing-the-vocabulary-size)).

</details>

## Tìm hiểu thêm {#learn-more}
- [Andrej Karpathy, Let's build the GPT Tokenizer](https://karpathy.ai/zero-to-hero.html) (trong Neural Networks: Zero to Hero): xây BPE mức byte từ đầu, biểu thức chính quy của GPT-2/GPT-4, và một danh sách dài các lỗi do tokenization gây ra.
- [Sennrich, Haddow, Birch, Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909): bài báo về BPE; corpus đồ chơi ở trên lấy từ đây.
- [Hugging Face LLM Course, chapter 6](https://huggingface.co/learn/llm-course/chapter6/1): BPE, WordPiece và Unigram, kèm code.
- [Pagnoni et al., Byte Latent Transformer: Patches Scale Better Than Tokens](https://arxiv.org/abs/2412.09871): một mô hình ngôn ngữ đọc thẳng byte thô, được so với các mô hình dùng token ở cùng lượng tính toán.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): bài tập 1 yêu cầu bạn tự cài đặt và huấn luyện một tokenizer BPE mức byte.
