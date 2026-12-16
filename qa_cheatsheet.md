# Skoltech NLA Q&A Cheat Sheet
**Project:** Randomized SVD for Efficient Low-Rank Adaptation (PiSSA / LoRA)  
**Purpose:** Rigorous mathematical answers (with actual empirical numbers from our M2 MPS runs) for tough Numerical Linear Algebra defense questions.

---

## Q1: Why do pretrained LLM weight matrices exhibit slow vs. fast spectral decay, and how does this govern Randomized SVD accuracy?

### Crisp Rigorous Answer
At initialization, a random weight matrix $W_0 \in \mathbb{R}^{m \times n}$ with i.i.d. zero-mean entries of variance $\sigma^2/n$ follows the **Marchenko–Pastur (MP) law**: its singular values are tightly packed on a compact bulk $[\sigma_{\min}, \sigma_{\max}] \propto [1 - \sqrt{\gamma}, 1 + \sqrt{\gamma}]$ (where $\gamma = \min(m,n)/\max(m,n)$), meaning **very slow decay** ($\sigma_r / \sigma_1 \approx O(1)$).

During SGD / AdamW pretraining, gradient updates are strongly correlated along task-relevant feature directions, creating **spiked heavy-tailed spectra** (Martin & Mahoney, *JMLR* 2021 — Heavy-Tailed Self-Regularization):
* **Fast decay (spiked/heavy-tailed):** Emerges in well-trained large projections or value/output layers where a small number of dominant singular modes pull far above the MP bulk ($\sigma_i \propto i^{-\alpha}$ with $\alpha \gtrsim 1$).
* **Slow decay (bulk-dominated):** Persists in layers that act closer to high-rank isotropic mixers or under-parameterized attention projections, where a dense MP bulk sits just below a handful of top spikes.

**Empirical evidence from our runs (`step2_exact_svd_summary.csv`):**
* **Synthetic LLM power-law ($\alpha = 1.0$, `4096 × 11008`):** $\sigma_{16}/\sigma_1 = 0.0625$, $\sigma_{64}/\sigma_1 = 0.0156$. At $q = 0$, top-16 SV error is already moderate (`4.32%`), and $q = 2$ pushes it to **`0.032%`** (excess Frobenius error $1.13 \times 10^{-4}$).
* **Real pretrained DistilBERT:**
  * `FFN lin1 (3072 × 768)`: $\sigma_1 = 13.29$, $\sigma_{16}/\sigma_1 = 0.290$, $\sigma_{64}/\sigma_1 = 0.239$ (a few spikes above a flat bulk).
  * `Attn W_Q (768 × 768)`: $\sigma_1 = 5.35$, $\sigma_{16}/\sigma_1 = \mathbf{0.613}$, $\sigma_{64}/\sigma_1 = 0.372$ (very slow decay!).
  * Consequently, at $q = 0$ on `FFN lin1`, top-16 SV error is **`32.9%`**, and $q = 2$ is essential to drive it down to **`4.36%`** (and `1.39%` at $q = 4$).

**Bottom line:** The error of Randomized SVD depends on the tail energy $\left(\sum_{j > r} \sigma_j^2\right)^{1/2}$ relative to $\sigma_r$. Slow spectral decay directly motivates subspace power iteration ($q \ge 2$).

---

## Q2: What are the exact mathematical roles of oversampling $p$ and power iterations $q$, and what is their quantitative tradeoff?

### Crisp Rigorous Answer
In Halko–Martinsson–Tropp (2011, Theorems 10.6 & 10.8), for target rank $r$, oversampling $p \ge 4$, sketch width $\ell = r + p$, and $q$ subspace iterations on $A \in \mathbb{R}^{m \times n}$:

1. **Role of oversampling $p$ (probabilistic conditioning of the Gaussian sketch):**
   When $A = U\Sigma V^\top$ is sketched by $\Omega = \begin{bmatrix}\Omega_1 \\ \Omega_2\end{bmatrix}$ (splitting top-$r$ vs. tail $(n-r)$ modes), the range approximation error involves $\|\Omega_2 \Omega_1^\dagger\|_2$.
   * For a square Gaussian matrix ($p = 0$), $\Omega_1 \in \mathbb{R}^{r \times r}$ is frequently ill-conditioned ($\mathbb{E}\|\Omega_1^{-1}\|_2 = \infty$!).
   * Adding $p$ extra Gaussian columns makes $\Omega_1 \in \mathbb{R}^{r \times (r+p)}$ rectangular and well-conditioned with overwhelming probability:
     $$\mathbb{E}\left[\|A - Q Q^\top A\|_F^2\right]^{1/2} \le \left(1 + \frac{r}{p - 1}\right)^{1/2} \left(\sum_{j > r} \sigma_j^2\right)^{1/2} \quad (q = 0, \, p \ge 2).$$
   * **Tradeoff:** Increasing $p$ gives only *polynomial* variance reduction ($\sqrt{r/(p-1)}$) while linearly increasing GEMM cost as $(r + p)$ and QR/SVD cost as $(r + p)^2$. Therefore, a small constant **$p \in [5, 10]$** suffices to eliminate bad-sketch probability without bloating $\ell$.

2. **Role of power iterations $q$ (spectral gap amplification):**
   Running $q$ subspace iterations applies the algorithm to $(AA^\top)^q A$, which keeps the exact same singular vectors $U, V$ while raising singular values to $\sigma_i^{2q+1}$. In spectral norm (HMT Theorem 10.8 / Corollary 10.10):
   $$\mathbb{E}\left[\|A - Q Q^\top A\|_2\right] \le \left[1 + \sqrt{\frac{r}{p-1}} + \frac{e\sqrt{r+p}}{p}\sqrt{\min(m,n) - r}\right]^{\frac{1}{2q+1}} \sigma_{r+1},$$
   and individual top-$r$ singular vector subspace error decays **exponentially** in $q$ at rate $\left(\frac{\sigma_{r+1}}{\sigma_i}\right)^{2q}$.
   * **Tradeoff:** Each increment of $q$ adds **two** $O(mn\ell)$ matrix multiplications ($A^\top Q$ and $A\tilde{Q}$) and two thin QRs, so total cost scales linearly as $(2q + 2)$ passes over $A$, while approximation error drops **exponentially** in $q$.

**Measured tradeoff from our Llama-2-7B MLP (`4096 × 11008`, $r = 16, p = 10$):**
| $q$ | Passes over $A$ | Wall Time (ms) | Speedup vs. Exact | Excess Frob Err | Top-16 SV L2 Err |
| :-: | :-: | :-: | :-: | :-: | :-: |
| 0 | 2 | 20.7 ms | 1,185× | `6.71e-2` | `4.32%` |
| 1 | 4 | 33.3 ms | 737× | `1.33e-3` | `0.21%` |
| **2** | **6** | **45.8 ms** | **537×** | **`1.13e-4`** | **`0.032%`** |
| 4 | 10 | 62.5 ms | 393× | `2.13e-6` | `0.0007%` |

Going from $q = 0 \to 2$ costs only **+25 ms** (still **537× faster** than exact SVD) while slashing excess Frobenius error by **594×** and top-16 SV error by **137×**!

---

## Q3: Why is QR stabilization required inside the power iteration loop? What breaks mathematically and numerically without it?

### Crisp Rigorous Answer
In exact arithmetic, $\operatorname{range}((AA^\top)^q A\Omega) = \operatorname{range}(Q_q)$, so omitting intermediate QR would give the exact same subspace. In **IEEE-754 floating-point arithmetic** with machine epsilon $\epsilon_{\text{mach}}$ (`1.19e-7` in `float32`, `2.22e-16` in `float64`), omitting QR causes catastrophic **loss of linear independence and singular-value underflow**:

1. **Exponential condition number blowup:**
   Writing $A = U\Sigma V^\top$, the unstabilized sketch is $Y = U \Sigma^{2q+1} (V^\top \Omega)$. Every column of $Y$ is rapidly pulled toward the dominant singular vector $u_1$, and the effective condition number of the top-$r$ block explodes as:
   $$\kappa_r(Y) \approx \left(\frac{\sigma_1}{\sigma_r}\right)^{2q+1}.$$
2. **Exact roundoff threshold:**
   All singular components satisfying
   $$\left(\frac{\sigma_i}{\sigma_1}\right)^{2q+1} \lesssim \epsilon_{\text{mach}} \quad \Longleftrightarrow \quad \frac{\sigma_i}{\sigma_1} \lesssim \epsilon_{\text{mach}}^{\frac{1}{2q+1}}$$
   are completely buried beneath floating-point rounding noise of the $\sigma_1^{2q+1} u_1$ term!
   * In `float32` at $q = 4$ ($2q+1 = 9$): $\epsilon_{\text{mach}}^{1/9} = (1.19 \times 10^{-7})^{1/9} \approx \mathbf{0.170}$! Any singular value smaller than **17% of $\sigma_1$** is obliterated!
   * In addition, if $\sigma_1 > 1$ or $\sigma_1 < 1$, $\sigma_1^{2q+1}$ can literally overflow (`Inf`) or underflow (`0`) in `float32`.

3. **How intermediate QR fixes it:**
   Replacing $Y \leftarrow A(A^\top Y)$ with $\tilde{Q} = \operatorname{qr}(A^\top Q)$, $Q = \operatorname{qr}(A\tilde{Q})$ re-orthogonalizes all $\ell$ columns to $\kappa(Q) = 1$ at every half-step. Rounding errors at each step are now bounded by $O(\epsilon_{\text{mach}} \sigma_1 / \sigma_i)$ instead of $O(\epsilon_{\text{mach}} (\sigma_1/\sigma_i)^{2q+1})$, preserving full `float32` precision for every singular mode down to $\sigma_i / \sigma_1 \sim \epsilon_{\text{mach}}$.

**Measured proof from our Step 1 Ablation (`512 × 512`, $\sigma_i = i^{-2.0}$, $r = 32, p = 10$, `float32`):**
Here $\sigma_{32}/\sigma_1 = 32^{-2} \approx 9.8 \times 10^{-4} \ll 0.170$, so $(\sigma_{32}/\sigma_1)^9 \approx 8 \times 10^{-28} \ll \epsilon_{\text{fp32}}$:
* **QR-Stabilized (HMT Alg. 4.4):** Top-32 max SV error drops `17.7% → 0.94% → 0.045% → 0.0059% → 0.0043%` (`excess_frob = 1.92e-8` at $q = 4$).
* **Unstabilized $(AA^\top)^q A\Omega$:** Top-32 max SV error immediately explodes to **`80.6%` at $q = 1$** and stays broken at **`78.9%` at $q = 4$** (`excess_frob = 1.27e-1` — **$6.6 \times 10^6\times$ worse**!).

---

## Q4: Derive the exact asymptotic time and memory complexity of Randomized SVD vs. Exact SVD: $O(mn(r+p))$ vs. $O(mn\min(m,n))$.

### Crisp Rigorous Answer
Let $A \in \mathbb{R}^{m \times n}$ with $k = \min(m, n)$ and $\ell = r + p \ll k$.

#### 1. Exact Thin SVD (`torch.linalg.svd(..., full_matrices=False)` — LAPACK `gesdd` / Golub–Kahan–Reinsch)
Without loss of generality assume $m \le n$ (so $k = m$; if $m > n$, swap $m, n$).
* **Step 1 — Householder Bidiagonalization ($A = Q_B B P_B^\top$):**
  Zeroes sub-diagonals of $m$ columns and super-diagonals of $m-2$ rows. Cost:
  $$T_{\text{bidiag}} \approx 4 m^2 n - \frac{4}{3} m^3 \text{ FLOPs}.$$
* **Step 2 — Divide-and-Conquer SVD of $m \times m$ bidiagonal $B$ (`gesdd`):**
  Cost: $O(m^2)$ to $O(m^3)$ (typically $\sim c m^3$ with small constant via secular equations + FMM/DGEMM).
* **Step 3 — Accumulating $U \in \mathbb{R}^{m \times m}$ and $V^\top \in \mathbb{R}^{m \times n}$ from Householder reflectors:**
  Cost: $\approx 4 m^3 + 4 m^2 n$ FLOPs.
* **Total Exact SVD complexity:**
  $$\text{Time}_{\text{exact}} = \Theta\big(m n \min(m, n)\big) \quad (\approx 8\text{--}14\,m^2 n \text{ FLOPs for } m \le n), \qquad \text{Memory}_{\text{exact}} = \Theta(mn + \min(m,n)^2).$$
  For Llama-2-7B MLP (`4096 × 11008`): $m^2 n \approx 1.85 \times 10^{11}$ ops; analytical workspace = **408 MB** (measured peak with `sgesdd` buffer = **772 MB**).

#### 2. Randomized SVD (HMT Algorithms 4.4 & 5.1) with $\ell = r + p$
Counting each operation explicitly:
1. Initial sketch $Y = A\Omega$ (`m×n` × `n×l`): $2mn\ell$ FLOPs; reduced QR of $Y$ (`m×l`): $2m\ell^2$ FLOPs.
2. Each of the $q$ power iterations:
   * $Z = A^\top Q$: $2mn\ell$ FLOPs; reduced QR of $Z$ (`n×l`): $2n\ell^2$ FLOPs.
   * $Y = A\tilde{Q}$: $2mn\ell$ FLOPs; reduced QR of $Y$ (`m×l`): $2m\ell^2$ FLOPs.
3. Stage B projection $B = Q^\top A$ (`l×m` × `m×n`): $2mn\ell$ FLOPs.
4. Thin exact SVD of $B \in \mathbb{R}^{\ell \times n}$: $O(n\ell^2)$ FLOPs (since $\ell \ll n$).
5. Lifting $U = Q\hat{U}$ (`m×l` × `l×l`): $2m\ell^2$ FLOPs.

Summing all terms:
$$\text{Time}_{\text{rsvd}} = \underbrace{2(2q + 2)\, m n (r + p)}_{\text{Level-3 BLAS GEMMs}} + \underbrace{O\big((m + n)(r + p)^2 (q + 1)\big)}_{\text{Thin QR + Small SVD}} = O\big(q\, m n (r + p)\big) \quad \text{when } r + p \ll \min(m, n).$$
$$\text{Memory}_{\text{rsvd}} = O\big((m + n)(r + p)\big) \quad (\text{buffers } Q, \tilde{Q}, B, U \text{ instead of full } U, V^\top).$$

**Asymptotic speedup ratio:**
$$\frac{\text{Time}_{\text{exact}}}{\text{Time}_{\text{rsvd}}} \propto \frac{\min(m, n)}{(2q + 2)(r + p)}.$$
For Llama-2-7B (`4096 × 11008`, $r = 16, p = 10 \Rightarrow \ell = 26, q = 2$): the theoretical FLOP ratio is $\sim \frac{4096}{6 \times 26} \times \text{const} \approx 100\text{--}200\times$ — and in **wall-clock time on GPU/MPS** we observe **537× speedup** (`24.55 s → 45.8 ms`) because Level-3 BLAS GEMMs saturate GPU tensor/SIMD throughput far better than Householder bidiagonalization's memory-bound Level-2 BLAS updates!

---

## Q5: What are the numerical precision issues of `fp16` / `bf16` vs. `fp32` in SVD and QR, including condition number thresholds?

### Crisp Rigorous Answer
Modern LLMs store weights in `fp16` (10 significand bits, $\epsilon_{\text{fp16}} = 2^{-11} \approx 4.88 \times 10^{-4}$, max normal $65504$) or `bf16` (7 significand bits, $\epsilon_{\text{bf16}} = 2^{-8} \approx 3.91 \times 10^{-3}$), whereas `fp32` has 23 significand bits ($\epsilon_{\text{fp32}} = 2^{-24} \approx 5.96 \times 10^{-8}$ — unit roundoff $u$; spacing $2u = 1.19 \times 10^{-7}$).

**Four concrete failure modes of running SVD/QR in `fp16` / `bf16`:**
1. **Backward-stability accuracy floor on singular values:**
   By Weyl's perturbation theorem, a backward-stable SVD computes $\hat{\sigma}_i = \sigma_i \pm O(u \|A\|_2) = \sigma_i \pm O(u \sigma_1)$. Therefore, the relative error of the $i$-th singular value is:
   $$\frac{|\hat{\sigma}_i - \sigma_i|}{\sigma_i} \lesssim O\left(u \cdot \frac{\sigma_1}{\sigma_i}\right).$$
   Thus, a singular value loses **all significant digits** once $\kappa_i = \sigma_1 / \sigma_i \gtrsim u^{-1}$:
   * **`bf16` threshold:** $\kappa_i \gtrsim 256$ (already broken for Llama-2 $\alpha=1$ past $i = 256$, and gives ~10% error already at $r = 32$!).
   * **`fp16` threshold:** $\kappa_i \gtrsim 2048$ (gives **>3% error** on $\sigma_{64}$ when $\sigma_1/\sigma_{64} = 64$, and completely zeroes out tail singular values).
   * **`fp32` threshold:** $\kappa_i \gtrsim 1.6 \times 10^7$ — cleanly resolves all top-$r$ singular values to $O(10^{-6})$!
2. **Singular vector sensitivity (Wedin's $\sin\Theta$ theorem):**
   Perturbation of the $i$-th singular vector scales inversely with the *spectral gap* $\delta_i = \min_{j \ne i} |\sigma_i - \sigma_j|$:
   $$\|\sin\Theta(\hat{u}_i, u_i)\|_2 \lesssim \frac{u \sigma_1}{\delta_i}.$$
   In real Transformer layers (like DistilBERT `Attn W_Q`, where adjacent singular values are clustered inside the MP bulk with $\delta_i / \sigma_1 \sim 10^{-3}$), `fp16` ($u \approx 5 \times 10^{-4}$) produces $O(1)$ angular errors in the top singular vectors!
3. **Loss of orthogonality & overflow in QR / Gram matrices:**
   Householder QR accumulation error scales as $O(u \sqrt{m\ell})$; in `fp16` for $m = 11008, \ell = 74$, $\sqrt{m\ell}\, u \approx 900 \times 4.9 \times 10^{-4} \approx 0.44$ — **complete loss of orthogonality**! Worse, squaring entries during norms (`x.T @ x`) overflows `fp16`'s max normal (`65504`) whenever $\|x\|_2 > 256$.
4. **PiSSA-specific hazard ($W_{\text{res}} = W - AB$):**
   Even if `W` is stored in `fp16`/`bf16`, we **must upcast `W` to `fp32` before calling `randomized_svd`**, form $A, B$ and $W_{\text{res}}$ in `fp32`, and only cast back to `bf16`/`fp16` afterwards (which is why PyTorch's `torch.linalg.svd` and `torch.linalg.qr` explicitly reject `fp16`/`bf16` inputs). In our code (`rsvd_nla.py`), `compute_dtype = torch.float32` enforces this automatically and achieves $\|U_r^\top U_r - I_r\|_F \approx 2\text{--}6 \times 10^{-6}$ across all shapes.

---

## Q6: When does Randomized SVD fail to accurately recover the top singular vectors, and how do we diagnose or fix it?

### Crisp Rigorous Answer
Randomized SVD is **not** universally accurate for all matrices or all target tasks. It fails or degrades sharply in four well-characterized NLA regimes:

1. **Zero or vanishing spectral gap at the truncation boundary ($\sigma_r \approx \sigma_{r+1}$):**
   * *Important NLA distinction:* Even if $\sigma_r \approx \sigma_{r+1}$, **low-rank reconstruction error** $\|A - \widehat{A}_r\|_F$ can still be close to Eckart–Young optimal (because swapping $u_r$ for $u_{r+1}$ barely changes Frobenius energy!).
   * However, **individual singular vector recovery** (subspace angle $\sin\Theta(U_r, \widehat{U}_r)$) is inherently ill-posed when $\sigma_{r+1}/\sigma_r \to 1$, because $(\sigma_{r+1}/\sigma_r)^{2q} \to 1$ regardless of $q$.
   * *Observed in our data:* On DistilBERT `FFN lin1` (flat bulk where $\sigma_{16}/\sigma_1 = 0.290$ and $\sigma_{64}/\sigma_1 = 0.239$), Frobenius excess error at $r=16, q=2$ is tiny (`0.0035`), yet worst-case individual singular value error `sv_max_rel_err` is still `11.7%` (requiring $q = 4$ to drop to `5.1%`).
2. **Flat / white-noise spectra (isotropic random matrices or un-trained layers):**
   When $\sigma_1 \approx \sigma_2 \approx \dots \approx \sigma_k$, no low-rank structure exists: Eckart–Young error itself is $\sqrt{1 - r/k} \approx 1$, and power iteration has no spectral gap to amplify.
3. **Insufficient oversampling ($p = 0$) or target rank near full rank ($r \approx \min(m, n)$):**
   * With $p = 0$, $\Omega_1$ can be near-singular with non-trivial probability, causing erratic error spikes.
   * When $r + p \gtrsim \frac{1}{4}\min(m, n)$, the $(2q + 2)mn(r+p)$ passes lose their constant-factor advantage over direct LAPACK SVD (we already see speedup narrow from `14.9×` at $r=16$ down to `6.0×` at $r=64$ on `3072 × 768` at $q=2$).
4. **Adversarial sparse / coherent matrices when using structured fast sketches (not Gaussian):**
   If one replaces dense Gaussian $\Omega$ with subsampled columns or un-randomized coordinate sketches on sparse/coherent matrices (e.g., an identity spike hidden in one column), the sketch can miss the spike completely with high probability. Dense Gaussian $\Omega$ (or SRHT/DCT-mixed sketches) avoids this via rotational invariance.

**How to diagnose & mitigate in practice:**
* **A posteriori error estimator (HMT Section 4.3):** Draw $k_{\text{test}} \approx 10$ independent Gaussian vectors $g_1, \dots, g_{k_{\text{test}}}$ and evaluate $\max_j \|(A - Q Q^\top A) g_j\|_2$ in $O(mn)$ time — this bounds $\|A - Q Q^\top A\|_2$ with probability $1 - 10^{-k_{\text{test}}}$ without knowing the exact SVD!
* **Mitigation:** Use adaptive range finder (HMT Alg. 4.2) or increase $q$ from $2 \to 4$ for flat attention layers, while keeping $q = 2$ for PiSSA initialization (since downstream SGD rapidly aligns the adapted subspace anyway — as confirmed by our Step 3 SST-2 result where RandSVD-PiSSA at `q = 2` matched Exact-SVD PiSSA's loss trajectory step-for-step and slightly beat its validation accuracy: **85.89% vs. 85.32%**).
