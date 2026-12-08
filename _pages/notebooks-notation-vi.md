---
layout: notebook-book
title: Notation
description: Các ký hiệu dùng trong AI Notebook, gom về một chỗ.
permalink: /vi/notebooks/notation/
alt_url: /notebooks/notation/
lang: vi
nav: false
---

<div class="post notebook-note">
<nav class="nb-crumbs"><span><a href="{{ '/vi/notebooks/' | relative_url }}">notebook</a> / Notation</span></nav>
<header class="post-header"><div class="nb-title-row"><div class="nb-title-text"><h1 class="post-title">Notation</h1><p class="nb-subtitle">Bảng ký hiệu</p></div></div></header>
<article class="post-content" markdown="1">

Các bài dùng ký hiệu quen thuộc trong sách giáo khoa học máy. Bài nào dùng một ký hiệu theo cách khác sẽ nói rõ ngay
tại chỗ. Khi gặp một công thức, hãy đọc chậm: với mỗi ký hiệu, tự hỏi nó là loại gì (một số, vector, ma trận hay hàm)
và có kích thước bao nhiêu. Phần lớn chỗ khó hiểu sẽ biến mất sau bước đó.

## Số, vector và ma trận {#numbers-vectors-and-matrices}

| Ký hiệu                                                            | Ý nghĩa                                                                                               |
| ------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------- |
| $$a, \lambda, \eta$$                                               | Số vô hướng (một con số): chữ nghiêng thường hoặc chữ Hy Lạp.                                         |
| $$\mathbf{x}$$ (hoặc $$x$$)                                        | Vector: chữ thường in đậm, mặc định là vector cột. Viết $$x$$ thường khi không sợ nhầm.               |
| $$x_i$$                                                            | Phần tử thứ $$i$$ của $$\mathbf{x}$$, hoặc mẫu thứ $$i$$ trong tập dữ liệu (bài sẽ nói rõ).           |
| $$W, X, A$$                                                        | Ma trận: chữ in hoa. $$X$$ thường là ma trận dữ liệu, mỗi hàng là một mẫu.                            |
| $$W_{ij}$$                                                         | Phần tử ở hàng $$i$$, cột $$j$$.                                                                      |
| $$\mathbb{R}^d$$, $$\mathbb{R}^{m \times n}$$                      | Vector gồm $$d$$ số thực; ma trận $$m$$ hàng, $$n$$ cột.                                              |
| $$A^\top$$                                                         | Ma trận chuyển vị: hàng thành cột.                                                                    |
| $$\mathbf{x} \cdot \mathbf{y} = \mathbf{x}^\top \mathbf{y}$$       | Tích vô hướng, $$\sum_i x_i y_i$$.                                                                    |
| $$\lVert \mathbf{x} \rVert$$, $$\lVert \mathbf{x} \rVert_1$$       | Độ dài Euclid (chuẩn L2); chuẩn L1 $$\sum_i \lvert x_i \rvert$$.                                      |
| $$\mathbf{x} \odot \mathbf{y}$$                                    | Tích từng phần tử (cùng kích thước, nhân từng cặp phần tử).                                           |
| $$I$$, $$A^{-1}$$, $$\det A$$, $$\operatorname{diag}(\mathbf{v})$$ | Ma trận đơn vị; ma trận nghịch đảo; định thức; ma trận đường chéo với $$\mathbf{v}$$ trên đường chéo. |

Xem [Vectors](../math/linear-algebra/vectors/), [Matrices](../math/linear-algebra/matrices/) và
[Dot Product and Norms](../math/linear-algebra/dot-product/).

## Giải tích {#calculus}

| Ký hiệu                                     | Ý nghĩa                                                                                 |
| ------------------------------------------- | --------------------------------------------------------------------------------------- |
| $$f'(x)$$, $$\dfrac{df}{dx}$$               | Đạo hàm của hàm một biến.                                                               |
| $$\dfrac{\partial f}{\partial x_i}$$        | Đạo hàm riêng: chỉ thay đổi $$x_i$$, giữ nguyên các biến còn lại.                       |
| $$\nabla f$$, $$\nabla_\theta \mathcal{L}$$ | Gradient: vector gồm mọi đạo hàm riêng, cùng kích thước với biến (ở đây là $$\theta$$). |
| $$J$$, $$H$$                                | Ma trận Jacobian (đạo hàm của hàm trả về vector) và Hessian (đạo hàm bậc hai).          |

Xem [Derivatives](../math/calculus/derivatives/), [Partial Derivatives and Gradients](../math/calculus/gradients/) và
[Jacobian, Hessian and Matrix Calculus](../math/calculus/jacobian-hessian/).

## Xác suất {#probability}

| Ký hiệu                                            | Ý nghĩa                                                                                        |
| -------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| $$p(x)$$                                           | Xác suất (biến rời rạc) hoặc mật độ (biến liên tục) của $$x$$.                                 |
| $$p(y \mid x)$$                                    | Xác suất của $$y$$ khi biết $$x$$.                                                             |
| $$p_\theta$$                                       | Phân phối của mô hình, với tham số $$\theta$$.                                                 |
| $$x \sim p$$                                       | $$x$$ được lấy mẫu từ phân phối $$p$$.                                                         |
| $$\mathcal{N}(\mu, \sigma^2)$$                     | Phân phối Gauss với kỳ vọng $$\mu$$ và phương sai $$\sigma^2$$ (không phải độ lệch chuẩn).     |
| $$\mathbb{E}[X]$$, $$\mathbb{E}_{x \sim p}[f(x)]$$ | Kỳ vọng (giá trị trung bình); chỉ số dưới cho biết lấy theo phân phối nào.                     |
| $$\operatorname{Var}(X)$$                          | Phương sai.                                                                                    |
| $$\hat\theta$$, $$\hat y$$                         | Dấu mũ đánh dấu một giá trị ước lượng hoặc dự đoán.                                            |
| $$\mathbb{1}[\text{condition}]$$                   | Hàm chỉ thị: bằng 1 nếu điều kiện đúng, ngược lại bằng 0.                                      |
| $$\propto$$                                        | Tỉ lệ với (bằng nhau sai khác một hằng số nhân).                                               |
| $$\mathrm{KL}(p \,\Vert\, q)$$                     | KL divergence giữa $$p$$ và $$q$$; không đối xứng: đổi chỗ hai phân phối thì giá trị thay đổi. |

Xem [Random Variables and Distributions](../math/probability/random-variables/) và
[Expectation and Variance](../math/probability/expectation-variance/).

## Học máy {#machine-learning}

| Ký hiệu                                  | Ý nghĩa                                                                                    |
| ---------------------------------------- | ------------------------------------------------------------------------------------------ |
| $$\theta$$ (cả $$W, \mathbf{b}$$)        | Các tham số (trọng số và bias) mà mô hình học.                                             |
| $$\mathcal{D} = \{(x_i, y_i)\}_{i=1}^n$$ | Tập dữ liệu gồm $$n$$ mẫu: đầu vào $$x_i$$ với nhãn $$y_i$$.                               |
| $$n$$, $$d$$, $$B$$                      | Số mẫu, số đặc trưng (số chiều), kích thước batch.                                         |
| $$\mathcal{L}$$                          | Hàm mất mát (loss), thường lấy trung bình trên các mẫu của một batch.                      |
| $$\eta$$                                 | Learning rate.                                                                             |
| $$\sigma(z)$$                            | Hàm sigmoid $$1/(1 + e^{-z})$$. Khi đứng cạnh kỳ vọng thì $$\sigma$$ lại là độ lệch chuẩn. |
| $$\operatorname{softmax}(\mathbf{z})_i$$ | $$e^{z_i} / \sum_j e^{z_j}$$: biến các điểm số thành xác suất.                             |
| $$\log$$                                 | Logarit tự nhiên. Dùng $$\log_2$$ khi đo thông tin bằng bit.                               |
| $$\arg\min_\theta f(\theta)$$            | Giá trị $$\theta$$ làm $$f$$ nhỏ nhất (không phải giá trị nhỏ nhất của $$f$$).             |
| $$\approx$$                              | Xấp xỉ bằng (số đã làm tròn hoặc một phép xấp xỉ).                                         |

## Đơn vị trong phần Systems {#systems-units}

| Đơn vị                      | Ý nghĩa                                                                                                               |
| --------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| B, KB, MB, GB, TB           | Byte, theo lũy thừa của 1000 (1 GB = $$10^9$$ byte), như cách các hãng GPU và số liệu băng thông dùng.                |
| KiB, MiB, GiB               | Theo lũy thừa của 1024 (1 GiB = $$2^{30}$$ byte), như hệ điều hành thường báo bộ nhớ.                                 |
| FLOPs                       | Số phép tính số dấu phẩy động (một phép nhân-cộng tính là 2).                                                         |
| FLOP/s, TFLOP/s             | Số phép tính mỗi giây; T = $$10^{12}$$.                                                                               |
| 7B, 70B                     | Mô hình có 7 hoặc 70 tỷ tham số.                                                                                      |
| fp32, bf16, fp16, fp8, int8 | Các định dạng số: 4, 2, 2, 1 và 1 byte mỗi giá trị. Xem [Floating-Point Numbers](../systems/numbers/floating-point/). |

</article>
</div>
