# Vietnamese edition of the AI Notebook

The notebook has a Vietnamese edition at `/vi/notebooks/`. Every note in `_notebooks/<path>.md` has a translation at
`_notebooks_vi/<path>.md` (same folders, same file name). The EN/VI switch in the notebook's top bar links a page to the
same page in the other language. Notes without a translation yet are simply missing from the Vietnamese book.

Interface strings (index page, statuses, reading time, search) live in `_data/notebooks.yml` under `ui: vi:` and `vi:`;
strings drawn by the interactive widgets are translated at run time by `assets/js/notebook-widgets-vi-<file>.js`. The
English–Vietnamese glossary page (/notebooks/glossary/) is built from `_data/notebook_glossary.yml`: add a row there when
you settle on a new term. The notation page is `_pages/notebooks-notation.md` and its twin `notebooks-notation-vi.md`.

## How to translate a note

Write it the way a good Vietnamese lecturer would explain it to students: natural, plain Vietnamese with short, clear
sentences. Translate the meaning, not word by word. Prefer an everyday word to a heavy Hán-Việt one when both are
correct ("cách làm" over "phương thức tiến hành"). Address the reader as "bạn". Keep the same structure as the English
note: same headings in the same order, same paragraphs, lists, figures and widgets.

**Never change** math (`$$…$$`), code, URLs, HTML tags and attributes (class, id, data-\*, viewBox, coordinates),
front-matter keys other than `title`, `tags`, `aliases`, `order`, `status`, `updated`, kramdown attribute lines such as
`{: .nb-path}`, or in-page anchor links (`#…`).

**Titles and names stay English.** A note keeps its English `title` (it is the name of the topic, and readers will meet
it in papers and courses). Part names (Mathematics, Machine Learning, Systems, Practice), chapter names and the top bar
stay English too.
A note may add `subtitle: "…"` to its front matter: a short Vietnamese gloss shown under the English title (and faintly
in the index list, where search also finds it). Add one only when it tells the reader something: "Máy vector hỗ trợ"
under Support Vector Machines, but none under Entropy, CLIP or RLHF and DPO. No English in brackets in a subtitle.
In the text, names of methods, algorithms, models, architectures, datasets and tools stay English: Support Vector
Machine, k-means, Gaussian Mixture Model, PCA, GAN (generator, discriminator), diffusion model, Mixture of Experts,
transfer learning, self-supervised learning, active learning, multiple instance learning, knowledge distillation,
backpropagation, gradient descent, Q-learning, policy gradient, Markov decision process, Monte Carlo, RAG,
chain-of-thought, contrastive learning, Vision Transformer, CNN, RNN, state-space model, FlashAttention, ZeRO, Slurm…
A short Vietnamese gloss in brackets on first use is welcome when it helps: "Support Vector Machine (máy vector hỗ
trợ)". Everyday concepts keep their Vietnamese words (đạo hàm, ma trận, xác suất, phân phối, kỳ vọng, hàm mất mát).

**Wikilinks.** Keep the target exactly as written: `[[Gradient Descent]]` stays `[[Gradient Descent]]` (it shows the
Vietnamese title of that note automatically). `[[Target|shown text]]` and `[[Target#Heading|shown text]]`: keep
`Target#Heading`, translate only the shown text.

**Headings.** Do not add, remove, merge or split `##`/`###` headings, and do not add `{#id}`: a script copies the
English heading ids onto the Vietnamese headings afterwards, so section links keep working.

**Figures.** Translate the caption, `aria-label`s and the visible `<text>` of inline SVG. SVG labels have fixed
positions: keep them about as long as the English (abbreviate or keep a short English term if needed). Image
figures (PNG) stay as they are.

**Widgets.** In `data-config='…'` translate only the human-readable strings (task `prompt`, `hint`, labels, captions);
keep keys, regexes, commands, paths and check types. The JSON must stay valid and must not contain a `'`.

**Code blocks.** Keep the code and its output exactly; you may translate `#` comments.

**Learn more.** Keep the titles of external resources (they are English books, papers and courses); translate the
description after them.

### Fixed phrases

| English                                   | Vietnamese                                  |
| ----------------------------------------- | ------------------------------------------- |
| `> **Why it matters.**`                   | `> **Vì sao quan trọng?**`                  |
| `**Builds on:**`                          | `**Cần biết trước:**`                       |
| `**Leads to:**`                           | `**Đọc tiếp:**`                             |
| nothing — start here                      | không cần gì — bắt đầu từ đây               |
| `## Learn more`                           | `## Tìm hiểu thêm`                          |
| `## Check yourself`                       | `## Tự kiểm tra {#check-yourself}`          |
| `## Cheat sheet`                          | `## Tóm tắt nhanh`                          |
| `## In practice`                          | `## Trong thực tế`                          |
| See also:                                 | Xem thêm:                                   |
| Try it:                                   | Thử xem:                                    |
| Figure 2                                  | Hình 2                                      |
| Source: …                                 | Nguồn: …                                    |
| Data: … Figure drawn for this notebook.   | Dữ liệu: … Hình vẽ riêng cho notebook này.  |
| (simulation) / (computed)                 | (mô phỏng) / (tính toán)                    |
| (measured on a server CPU)                | (đo trên CPU của máy chủ)                   |
| By hand. / Example. / Derivation. / Cost. | Tính tay. / Ví dụ. / Chứng minh. / Chi phí. |
| AI Notebook                               | AI Notebook (not translated)                |
| note (a page of this notebook)            | bài                                         |

### Terms

Vietnamese ML writers keep many terms in English. Rule: if Vietnamese engineers say it in English, keep it in English;
if a standard Vietnamese textbook word exists and is widely understood, use it. For an important term, write it as
"tiếng Việt (English)" the first time it appears in a note, then use the shorter form.

**Keep in English:** vector, gradient, loss, embedding, token, tokenizer, transformer, attention, self-attention,
encoder, decoder, batch, mini-batch, epoch, learning rate, optimizer, momentum, Adam, fine-tuning, pretraining,
checkpoint, dropout, softmax, logit, ReLU, LayerNorm, benchmark, prompt, context window, KV cache, overfitting,
underfitting, accuracy, precision (metric), recall, F1, baseline, pipeline, kernel, GPU, CPU, cache, warp, Tensor Core,
interconnect, roofline, mixed precision, activation checkpointing, LoRA, RLHF, agent, terminal, shell, script, SSH,
tmux, Git, commit, branch, file, server, job, log, framework, API, debug, bug, ablation, seed, warmup,
cross-validation, contrastive learning, self-supervised learning, distillation, teacher, student, few-shot, zero-shot,
chain-of-thought, policy, advantage, rollout, reward model, verifier, contamination, scaffold, hallucination,
grounding, codebook, visual token. (library is "thư viện".)

**Use Vietnamese** (English in brackets on first use where helpful):

| English                     | Vietnamese                                                 |
| --------------------------- | ---------------------------------------------------------- |
| matrix                      | ma trận                                                    |
| scalar                      | số vô hướng (scalar)                                       |
| dot product                 | tích vô hướng (dot product)                                |
| norm                        | chuẩn (norm)                                               |
| eigenvalue / eigenvector    | trị riêng / vector riêng                                   |
| rank / basis / span         | hạng / cơ sở / không gian sinh (span)                      |
| derivative / partial deriv. | đạo hàm / đạo hàm riêng                                    |
| chain rule                  | quy tắc chuỗi (chain rule)                                 |
| probability                 | xác suất                                                   |
| random variable             | biến ngẫu nhiên                                            |
| distribution                | phân phối                                                  |
| expectation / variance      | kỳ vọng / phương sai                                       |
| maximum likelihood          | ước lượng hợp lý cực đại (maximum likelihood)              |
| entropy / cross-entropy     | entropy / cross-entropy                                    |
| mutual information          | thông tin tương hỗ (mutual information)                    |
| convex                      | lồi                                                        |
| loss function               | hàm mất mát (loss function)                                |
| parameter / weight          | tham số / trọng số                                         |
| hyperparameter              | siêu tham số (hyperparameter)                              |
| feature                     | đặc trưng (feature)                                        |
| label                       | nhãn                                                       |
| dataset / training set      | tập dữ liệu / tập huấn luyện                               |
| training / inference        | huấn luyện / suy luận (inference)                          |
| model                       | mô hình                                                    |
| neural network              | mạng nơ-ron                                                |
| layer                       | lớp (layer)                                                |
| activation function         | hàm kích hoạt                                              |
| residual connection         | kết nối tắt (residual connection)                          |
| regularization              | chính quy hóa (regularization)                             |
| bias (statistics)           | độ chệch (bias)                                            |
| memory / bandwidth          | bộ nhớ / băng thông                                        |
| throughput / latency        | thông lượng (throughput) / độ trễ (latency)                |
| floating-point              | số dấu phẩy động (floating-point)                          |
| quantization                | lượng tử hóa (quantization)                                |
| data / model parallelism    | song song dữ liệu / song song mô hình                      |
| process                     | tiến trình (process)                                       |
| directory                   | thư mục                                                    |
| command line                | dòng lệnh                                                  |
| test / validation set       | tập test / tập validation                                  |
| calibration                 | hiệu chuẩn (calibration)                                   |
| singular value              | giá trị kỳ dị                                              |
| reasoning                   | suy luận (in the Reasoning note "inference" stays English) |
| condition number            | số điều kiện (condition number)                            |
| saddle point                | điểm yên ngựa                                              |
| Lagrange multiplier         | nhân tử Lagrange                                           |
| prior / posterior           | tiên nghiệm (prior) / hậu nghiệm (posterior)               |
| margin                      | lề (margin)                                                |
| convolution                 | tích chập (convolution)                                    |
| data augmentation           | tăng cường dữ liệu (data augmentation)                     |
| standard error              | sai số chuẩn                                               |
| confidence interval         | khoảng tin cậy                                             |
| statistical power           | lực kiểm định                                              |
| uncertainty                 | độ bất định (uncertainty)                                  |
| data leakage                | rò rỉ dữ liệu (data leakage)                               |
| distribution shift          | dịch chuyển phân phối (distribution shift)                 |
| state / action              | trạng thái / hành động                                     |
| environment / trajectory    | môi trường (environment) / quỹ đạo (trajectory)            |
| reward                      | phần thưởng (reward)                                       |
| discount factor             | hệ số chiết khấu                                           |
| exploration                 | khám phá (exploration)                                     |
| retrieval                   | truy xuất (retrieval)                                      |
| LLM judge                   | giám khảo (LLM judge)                                      |
| rubric                      | rubric (bảng tiêu chí)                                     |
| Cohen's kappa               | hệ số kappa của Cohen                                      |
| simulated user              | người dùng mô phỏng                                        |

### Numbers

Write numbers as the English note does: a decimal point and comma thousands (0.5, 3.14, 4,096, 60,000). They then
match the formulas, code and figures. Numbers of four digits may also be written without a comma (1000, 4096).

### Widgets

Text drawn by the interactive widgets is translated by `assets/js/notebook-widgets-vi-<file>.js` (one dictionary per
widget file, keyed by the exact English string; see `T()` in `assets/js/notebook-widgets.js`). Labels that a widget
takes from its `data-config` (`labels`, `names`, `rows`, …) stay in English in the note and are translated through
the same dictionaries.

### Check yourself

Every note ends, just before "Learn more", with 4–5 questions in `<details class="nb-check" markdown="1">` blocks (see
`_notebooks/math/linear-algebra/euclidean-distance.md`): the question in `<summary markdown="span">`, the answer under
it. Aim for a mix: a small calculation by hand, a "why", a common mistake, and the idea applied to a new case. The
Vietnamese twin has the same questions, written naturally, with the same math, links and anchors.

### Checks

- `python3 bin/check_vi_note.py _notebooks/<path>.md` compares a translation with its English note.
- `python3 bin/check_vi_all.py` checks every note at once and fails if an English note has no twin or a twin no longer
  matches; CI runs it on every push that touches the notes (`.github/workflows/notebook-vi.yml`).
- After building the site, `python3 bin/vi_heading_ids.py <site-dir>` gives the Vietnamese headings the English ids
  (build again afterwards).
