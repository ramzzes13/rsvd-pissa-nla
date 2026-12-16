# Presentation Outline (6 Minutes Total)
**Title:** Randomized SVD for Efficient Low-Rank Adaptation (LoRA) in Large Language Models  
**Course:** Numerical Linear Algebra (Skoltech)  
**Primary References:** Meng et al. (2024), *PiSSA* (`arXiv:2404.02948`); Halko, Martinsson, Tropp (2011), *SIAM Review* 53(2).  
**Hardware / Reproducibility:** Apple M2 (16 GB unified memory), PyTorch 2.13.0 (`mps` + Accelerate LAPACK), fixed `seed = 42`.

---

## Slide 1: Title & Motivation — Why Exact SVD Breaks at LLM Scale
**Timing:** `[0:00 – 0:55]` *(55 seconds)*  
**Suggested Visual:** Clean title banner + side-by-side diagram contrasting LoRA ($W + \Delta W$, Gaussian/Zero init) vs. PiSSA ($W_{\text{res}} + AB$, principal SVD init) + `figures/fig6_pissa_init_scaling.png` teaser metric (`69.1 min → 7.8 s`).

### Bullet Points
* **LoRA's cold-start bottleneck:** Standard LoRA freezes $W$ and initializes $A = 0, B \sim \mathcal{N}(0, \sigma^2)$, so early gradients start from small random directions rather than the dominant subspace of $W$.
* **PiSSA (`arXiv:2404.02948`):** Splits each pretrained weight into its **principal rank-$r$ singular components** (trainable $A, B$) and a frozen residual $W_{\text{res}} = W - AB$, accelerating optimization while preserving $W_{\text{res}} + AB = W$ at step 0.
* **The NLA bottleneck:** Computing exact thin SVD via `torch.linalg.svd` costs $O(mn \min(m, n))$ FLOPs and $O(mn)$ workspace — **24.6 s and 772 MB** for a *single* Llama-2-7B MLP matrix (`4096 × 11008`), extrapolating to **69.1 minutes** across all 224 layers.
* **Our goal:** Replace exact SVD with a from-scratch, QR-stabilized **Randomized SVD** (Halko–Martinsson–Tropp 2011), benchmark speed/memory/accuracy at LLM scale, and validate drop-in equivalence on `distilbert-base-uncased` + SST-2.

### Exact Speaking Notes `[0:00 – 0:55]`
> "Hello everyone. Today I present *Randomized SVD for Efficient Low-Rank Adaptation in Large Language Models*, grounded in the PiSSA framework and Halko–Martinsson–Tropp's randomized subspace iteration.
>
> Standard LoRA adapts a frozen weight $W$ by adding a low-rank update initialized with Gaussian noise and zeros. Because it starts at zero, early gradient steps waste time finding useful directions. PiSSA fixes this using numerical linear algebra: it decomposes $W$ via SVD, puts the top-$r$ principal singular components into the trainable factors $A$ and $B$, and freezes the residual $W_{\text{res}} = W - AB$.
>
> However, exact SVD costs $O(mn\min(m,n))$. On my laptop, exact SVD of a single Llama-2-7B MLP matrix—4096 by 11008—takes 24.6 seconds and 772 megabytes of peak memory, meaning 224 layers would take over an hour just to initialize! My project implements QR-stabilized Randomized SVD from scratch in PyTorch to cut that initialization from 69 minutes down to 7.8 seconds without sacrificing downstream behavior."

---

## Slide 2: PiSSA & QR-Stabilized Randomized SVD Math
**Timing:** `[0:55 – 2:00]` *(65 seconds)*  
**Suggested Visual:** Two clean equation boxes (PiSSA decomposition + HMT Algorithms 4.4 & 5.1 pseudocode) + Panel B of `figures/fig4_pareto_and_qr_ablation.png` (QR-Stabilized vs. Unstabilized Power Iteration).

### Bullet Points
* **PiSSA parameterization:** Given $W \approx U_r \Sigma_r V_r^\top$, set $A = U_r \Sigma_r^{1/2}$, $B = \Sigma_r^{1/2} V_r^\top$, and freeze $W_{\text{res}} = W - AB$ (exact identity at $t = 0$: $\|W - (W_{\text{res}} + AB)\|_\infty < 10^{-4}$).
* **Stage A — Stabilized Subspace Iteration (HMT Alg. 4.4):** Draw Gaussian $\Omega \in \mathbb{R}^{n \times (r+p)}$, form $Q = \operatorname{qr}(W\Omega)$, then repeat $q$ times:
  $$\tilde{Q} = \operatorname{qr}(W^\top Q), \qquad Q = \operatorname{qr}(W \tilde{Q}).$$
* **Stage B — Small Deterministic SVD (HMT Alg. 5.1):** Project $B_{\text{small}} = Q^\top W \in \mathbb{R}^{(r+p) \times n}$, compute exact thin SVD $B_{\text{small}} = \hat{U}\Sigma V^\top$, lift $U = Q\hat{U}$, and truncate to rank $r$.
* **Why QR inside the loop is mandatory:** Without intermediate QR, $(WW^\top)^q W\Omega$ raises singular value ratios to the $(2q+1)$-th power, destroying small singular values in `float32`. In our ablation ($\sigma_i = i^{-2}, r = 32, q = 4$), omitting QR blows up top-$r$ SV error from **$4.3 \times 10^{-5}$ to $78.9\%$** ($6.6 \times 10^6\times$ worse excess Frobenius error).

### Exact Speaking Notes `[0:55 – 2:00]`
> "Here is the exact mathematics connecting PiSSA and Randomized SVD. Given the top-$r$ SVD of $W$, PiSSA splits the singular values symmetrically via $\Sigma_r^{1/2}$ into $A$ and $B$, leaving a frozen residual $W_{\text{res}}$. Because $W_{\text{res}} + AB = W$ identically, the pretrained network's step-0 output is completely unchanged.
>
> To compute those top-$r$ factors without a full SVD, we use Halko–Martinsson–Tropp's two-stage algorithm. In Stage A, we sketch the column space with a random Gaussian matrix $\Omega$ of width $r + p$, where $p = 10$ is oversampling. Because LLM weights have slow spectral decay, we perform $q$ subspace power iterations—crucially applying reduced QR orthogonalization after *every* multiplication by $W^\top$ and $W$.
>
> Why is that QR step non-negotiable? Look at the ablation plot on the right: in single-precision `float32`, skipping QR causes singular ratios $\sigma_i/\sigma_1$ to collapse as $(\sigma_i/\sigma_1)^{2q+1}$ below machine epsilon, blowing max singular value error up to 79% by $q=4$, whereas QR stabilization drives it down to $4.3 \times 10^{-5}$. Finally, Stage B projects $W$ into the tiny $(r+p)$-dimensional basis $Q$ and runs exact SVD on a matrix only $r+p$ rows tall."

---

## Slide 3: NLA Complexity & LLM-Scale Speed / Memory Benchmarks
**Timing:** `[2:00 – 3:05]` *(65 seconds)*  
**Suggested Visual:** `figures/fig2_speed_and_memory_llama2.png` (3 panels: Llama-2-7B `4096×4096` time, `4096×11008` time, and `4096×11008` peak memory).

### Bullet Points
* **Asymptotic FLOP & memory reduction:** Exact thin SVD requires $O(mn\min(m,n))$ FLOPs and $O(mn)$ workspace; Randomized SVD requires $O((2q+2)mn(r+p))$ GEMM FLOPs and $O((m+n)(r+p))$ memory—linear in $r+p \ll \min(m,n)$.
* **Llama-2-7B Attn (`4096 × 4096`, $r = 16, q = 2, p = 10$):** Runtime drops from **13.99 s → 26.6 ms** (**526× speedup**); peak memory drops from **384.2 MB → 3.25 MB** (**118× reduction**).
* **Llama-2-7B MLP (`4096 × 11008`, $r = 16, q = 2, p = 10$):** Runtime drops from **24.55 s → 45.8 ms** (**537× speedup**); peak memory drops from **772.1 MB → 7.08 MB** (**109× reduction**).
* **Hardware engineering insight (Apple Silicon MPS):** Keeping all $O(mn\ell)$ GEMMs natively on MPS GPU while offloading only the tiny $O((m+n)\ell)$ thin QR / $\ell \times n$ SVD to CPU Accelerate LAPACK avoids PyTorch Metal's slow tall-skinny QR kernel (which was >400× slower on `11008 × 74`).

### Exact Speaking Notes `[2:00 – 3:05]`
> "Moving to complexity and benchmarks. Exact SVD scales as $O(mn\min(m,n))$, which is cubic for square weights. Randomized SVD replaces that with $(2q+2)$ matrix-matrix multiplications of cost $O(mn(r+p))$, which map directly onto GPU GEMM kernels, plus negligible thin QR and tiny SVD overhead.
>
> Look at the measured timings on Apple Silicon M2 across ranks 8 to 64 with oversampling $p=10$. On a Llama-2-7B attention matrix of size 4096 by 4096, exact SVD takes 14 seconds; Randomized SVD at $r=16, q=2$ takes just 26.6 milliseconds—a 526x speedup. On the 4096 by 11008 MLP projection, runtime drops from 24.6 seconds to 45.8 milliseconds—a 537x speedup—and peak working memory drops from 772 megabytes down to 7.1 megabytes, a 109x memory reduction.
>
> One practical systems insight: PyTorch's MPS backend has fast Metal GEMMs but lacks native SVD and has a slow tall-skinny QR kernel. By keeping the heavy $O(mn\ell)$ matrix products on MPS and dispatching only the tiny thin QR and small SVD to CPU LAPACK over unified memory, we preserve exact mathematical equivalence while unlocking that 537x speedup."

---

## Slide 4: Spectral Decay & Approximation Error vs. Power Iterations $q$
**Timing:** `[3:05 – 4:10]` *(65 seconds)*  
**Suggested Visual:** `figures/fig1_singular_value_spectra.png` + `figures/fig3_accuracy_vs_q.png` (top row: Llama-2-7B MLP $\alpha = 1.0$; bottom row: Real DistilBERT FFN `3072 × 768`).

### Bullet Points
* **Real Transformer spectra decay much slower than synthetic power laws:** For synthetic $\alpha = 1.0$, $\sigma_{16}/\sigma_1 = 0.0625$; for real pretrained DistilBERT, $\sigma_{16}/\sigma_1 = 0.290$ (`FFN lin1`) and **$0.613$** (`Attn W_Q`) due to a dense Marchenko–Pastur bulk beneath a few large spikes.
* **HMT error decay rate:** Excess error shrinks exponentially in $q$ as $(\sigma_{r+1}/\sigma_r)^{2q}$, explaining why $q = 0$ fails badly on real weights (**32.9%** top-16 SV error on DistilBERT FFN; **4.32%** on Llama-2 MLP).
* **Exponential convergence across $q \in \{0, 1, 2, 4\}$ (`r = 16, p = 10`):**
  * **Llama-2-7B MLP:** Top-16 SV error plunges **$4.32\% \to 0.21\% \to 0.032\% \to 0.0007\%$**; at $q = 2$, relative Frobenius error is **0.19166** vs. Eckart–Young optimal **0.19155** (excess = $1.1 \times 10^{-4}$).
  * **Real DistilBERT FFN (`3072 × 768`):** Top-16 SV error drops **$32.9\% \to 9.78\% \to 4.36\% \to 1.39\%$** (and **1.80%** on `W_Q` at $q=2$), driving Frobenius error within **0.0035** of Eckart–Young!
* **Pareto sweet spot:** $q = 2, p = 10$ achieves near-optimal Eckart–Young accuracy at $<2\times$ the cost of $q = 0$ (`45.8 ms` vs `20.7 ms`).

### Exact Speaking Notes `[3:05 – 4:10]`
> "Speed means nothing if the singular vectors are inaccurate—and accuracy is governed entirely by spectral decay. In the top-left spectrum plot, notice a critical contrast: our synthetic power-law matrix decays smoothly to $\sigma_{16}/\sigma_1 = 0.0625$, whereas real pretrained DistilBERT weights exhibit a heavy bulk with $\sigma_{16}/\sigma_1$ equal to 0.29 in the FFN and 0.61 in attention $W_Q$.
>
> That flat spectral bulk explains why single-pass randomized SVD with $q=0$ is inadequate: at $q=0$, top-16 singular value error is 4.3% on the synthetic MLP and a huge 32.9% on real DistilBERT FFN weights.
>
> Turning on power iterations resolves this exponentially, scaling as $(\sigma_{r+1}/\sigma_r)^{2q}$. On Llama-2-7B MLP at $r=16$, going from $q=0$ to $q=2$ slashes singular value error by 137x down to 0.032%, landing within $10^{-4}$ of the exact Eckart–Young lower bound. On the much flatter real DistilBERT FFN spectrum, $q=2$ cuts singular value error from 33% down to 4.4% and Frobenius excess error to 0.0035—hitting the sweet spot on the speed-accuracy Pareto frontier."

---

## Slide 5: Downstream Task Results (`distilbert-base-uncased` on SST-2)
**Timing:** `[4:10 – 5:10]` *(60 seconds)*  
**Suggested Visual:** `figures/fig5_downstream_pissa_comparison.png` (3 panels: Training Loss Curves, Validation Accuracy, 36-Layer Init Time) + compact summary table.

### Bullet Points
* **Controlled setup:** `distilbert-base-uncased` (36 adapted linear layers: `q/k/v/out_lin`, `lin1/lin2`; 1.92M trainable params = 2.8%), stratified GLUE SST-2 (2,000 train / 872 val), `r = 16`, 3 epochs, `bs = 32`, `lr = 3e-4`, AdamW, identical `seed = 42`, identical base/head snapshot & batch order.
* **Step-0 identity verified:** All 3 setups start at exactly **43.46% val accuracy** (`val_loss = 0.6972`).
* **Drop-in equivalence of RandSVD-PiSSA (`q = 2, p = 10`):**
  * **Training loss:** Exact-SVD PiSSA (`0.617 → 0.110`) and RandSVD-PiSSA (`0.624 → 0.107`) **overlap step-for-step**, both converging ~40% deeper on training loss than Standard LoRA (`0.660 → 0.176`).
  * **Validation accuracy:** RandSVD-PiSSA reaches **85.89%** (matching/exceeding Exact-SVD PiSSA's **85.32%** by +0.57% and peaking in just **1 epoch**!), while Standard LoRA reaches **87.27%** with lower val loss (`0.302` vs. `0.433`).
  * **Init speedup:** **0.585 s** vs. **3.656 s** (**6.25× faster** on small DistilBERT layers; **7.8 s vs. 69.1 min = 532× faster** extrapolated to Llama-2-7B).

### Exact Speaking Notes `[4:10 – 5:10]`
> "Now let's test whether this 4% singular-value approximation error on real weights hurts downstream fine-tuning. We adapted all 36 linear layers of `distilbert-base-uncased`—1.92 million trainable parameters—on a fixed stratified 2,000-sample subset of SST-2, keeping hyperparameters, initial classifier weights, and mini-batch order strictly identical across all three setups.
>
> Look at Panel A: the training loss trajectories of Exact-SVD PiSSA in blue and our Randomized-SVD PiSSA in red lie virtually on top of each other across all 189 steps, dropping much faster and deeper—to 0.11—than Standard LoRA's 0.18.
>
> In Panel B, RandSVD-PiSSA achieves 85.89% validation accuracy—slightly outperforming Exact-SVD PiSSA's 85.32% and reaching its peak in just one epoch—while initializing 6.25 times faster across DistilBERT's 36 small layers, and scaling to a 532x speedup at Llama-2-7B scale. Interestingly, Standard LoRA reaches 87.27% final validation accuracy because its zero-init gives stronger implicit regularization on this small 2,000-sample set at `lr = 3e-4`, whereas both PiSSA variants begin mildly overfitting after Epoch 1."

---

## Slide 6: Limitations, Practical Guidance & Key Takeaways
**Timing:** `[5:10 – 6:00]` *(50 seconds)*  
**Suggested Visual:** `figures/fig6_pissa_init_scaling.png` (DistilBERT 6× vs. Llama-2-7B 532× scaling) + crisp 3-row recommendation box.

### Bullet Points
* **When RandSVD-PiSSA shines:** Large LLM matrices ($m, n \ge 2048$) with moderate/strong spectral decay and low rank ($r \ll \min(m, n)$), turning **~1+ hour** of exact SVD init into **< 10 seconds** with **>100× less memory**.
* **Key numerical & ML limitations observed:**
  1. **Flat spectra / small spectral gaps:** Real attention matrices (`W_Q`: $\sigma_{16}/\sigma_1 = 0.61$) require $q \ge 2$ (or $q = 4$ if exact singular vectors are needed); $q = 0$ is unsafe.
  2. **Precision floor:** Must factorize in `float32` (never `float16`), as `fp16` ($\epsilon_{\text{mach}} \approx 4.9 \times 10^{-4}$) corrupts orthogonalization and small singular values.
  3. **Optimization sensitivity:** PiSSA updates high-energy principal directions ($\|\nabla_A \mathcal{L}\| \propto \sqrt{\sigma_1}$), accelerating training convergence (`0.11` vs. `0.19`)—so small datasets require early stopping or a smaller learning rate than LoRA.
* **Bottom-line takeaway:** QR-stabilized Randomized SVD (`q = 2, p = 10` in `float32`) is a mathematically rigorous, practically lossless drop-in engine for PiSSA at LLM scale.

### Exact Speaking Notes `[5:10 – 6:00]`
> "To wrap up, let's summarize both the strengths and honest limitations we observed.
>
> First, mathematically and computationally, Randomized SVD with $q=2$ power iterations and oversampling $p=10$ is a lossless drop-in replacement for exact SVD in PiSSA: on Llama-2-7B shapes it delivers over 500x faster initialization and over 100x lower peak memory while matching Exact-SVD PiSSA's downstream training dynamics step-for-step.
>
> Second, three caveats matter in practice: never skip QR stabilization inside power iteration, never run SVD directly in `float16`, and on small downstream datasets remember that PiSSA's larger principal-direction gradients converge faster and therefore benefit from early stopping or a lower learning rate compared to Standard LoRA.
>
> Thank you for your attention—I am happy to take your questions."

---

### Pacing Verification Summary
| Slide | Topic | Time Window | Duration |
| :--- | :--- | :---: | :---: |
| 1 | Title & Motivation | `0:00 – 0:55` | 55 s |
| 2 | PiSSA & RandSVD Math (+ QR Ablation) | `0:55 – 2:00` | 65 s |
| 3 | NLA Complexity & LLM-Scale Benchmarks | `2:00 – 3:05` | 65 s |
| 4 | Spectral Decay & Approximation Error vs. $q$ | `3:05 – 4:10` | 65 s |
| 5 | Downstream Task Results (DistilBERT + SST-2) | `4:10 – 5:10` | 60 s |
| 6 | Limitations & Key Takeaways | `5:10 – 6:00` | 50 s |
| **Total** | | **`0:00 – 6:00`** | **360 s (6 min)** |
