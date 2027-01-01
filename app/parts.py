"""Text, equations and connections for every part of the VAE map."""
from src import data, loss, train
from src.model import VAE

DATA, ENCODE, CODE, DECODE, LOSS = "#5f6b7a", "#1b64be", "#00715c", "#b4500f", "#5538c4"

# Walk-through order. pos = centre of the box on the map.
PARTS = [
    {"key": "input", "title": "Input image", "short": "image x", "color": DATA, "pos": (70, 100),
     "one_line": "A 28×28 grey picture, written as 784 numbers between 0 and 1.",
     "plain": "The VAE never sees words or labels, only these 784 pixel values. 0 is black, 1 is white. "
              "We divide the stored bytes (0 to 255) by 255.",
     "equation": r"x \in [0,1]^{784}",
     "symbols": [("x", "one image"), ("784", "28 × 28 pixels")],
     "why": "The decoder outputs a probability per pixel, so the target must also lie between 0 and 1.",
     "code": [data.to_float],
     "questions": [("Are the labels used in training?", "No. Labels only colour plots and score search."),
                   ("How is the data split?", "55,000 training, 5,000 validation, 10,000 test, split seed 1628.")]},
    {"key": "encoder", "title": "Encoder", "short": "encoder q(z|x)", "color": ENCODE, "pos": (235, 100),
     "one_line": "A small network that reads the image and describes which codes could have produced it.",
     "plain": "Two convolution layers shrink the picture (28→14→7) while finding edges and shapes. A "
              "layer of 256 units summarises them. Two separate outputs then give a mean and a log-variance.",
     "equation": r"\begin{aligned}(\mu,\ \log\sigma^2) &= \mathrm{Encoder}_\phi(x)\\ "
                 r"q_\phi(z\mid x) &= \mathcal N\big(\mu,\ \mathrm{diag}(\sigma^2)\big)\end{aligned}",
     "symbols": [(r"\phi", "the encoder's weights, learned"), (r"q_\phi(z\mid x)", "the approximate posterior: "
                 "likely codes for this image")],
     "why": "The true posterior p(z|x) would need an integral over every possible code, which cannot be "
            "computed. The encoder is a learned, fast approximation to it.",
     "code": [VAE.encode],
     "questions": [("Why not output one code?", "A single point gives an ordinary autoencoder. A distribution "
                    "lets us compare with the prior and sample."),
                   ("Why diagonal covariance?", "It keeps one variance per dimension, so the KL has a simple "
                    "closed form. It cannot express correlations between dimensions.")]},
    {"key": "latent", "title": "Mean and log-variance", "short": "μ, log σ²", "color": ENCODE, "pos": (400, 100),
     "one_line": "For each code dimension: where the code is centred (μ) and how uncertain it is (σ).",
     "plain": "The encoder does not give a single code. For each of the 16 dimensions it gives a bell curve: "
              "its centre μ and its width σ. A narrow curve means the model is sure.",
     "equation": r"\sigma_j = \exp\!\big(\tfrac12 \log\sigma_j^2\big)",
     "symbols": [(r"\mu_j", "centre for dimension j"), (r"\sigma_j", "standard deviation (width)"),
                 (r"\log\sigma_j^2", "what the network actually outputs")],
     "why": "A variance must be positive. Predicting its logarithm lets the network output any real number "
            "and is numerically stable.",
     "code": [VAE.encode],
     "questions": [("Why log-variance and not variance?", "It can be any real number, and exp makes the "
                    "variance positive."),
                   ("Which vector does search use?", "μ, so the same query always gives the same result.")]},
    {"key": "noise", "title": "Random noise", "short": "noise ε", "color": CODE, "pos": (565, 250),
     "one_line": "Fresh standard-normal numbers, one per dimension. All the randomness lives here.",
     "plain": "ε is drawn from a normal distribution with mean 0 and width 1. It does not depend on the image "
              "or on any weight.",
     "equation": r"\epsilon_j \sim \mathcal N(0,1)",
     "symbols": [(r"\epsilon_j", "noise for dimension j")],
     "why": "Keeping the randomness outside the network is what allows gradients to reach the encoder.",
     "code": [VAE.forward],
     "questions": [("Is ε learned?", "No."),
                   ("Is noise used in search?", "No. Search uses the mean μ only.")]},
    {"key": "sample", "title": "Sampling (reparameterisation)", "short": "z = μ + σ·ε", "color": CODE,
     "pos": (565, 100),
     "one_line": "Shift the noise by μ and stretch it by σ to get one code z.",
     "plain": "This is a sample from the encoder's bell curve, written so that the random part is separate. "
              "That small rewrite is the reparameterisation trick.",
     "equation": r"z = \mu + \sigma \odot \epsilon",
     "symbols": [("z", "the code (latent vector)"), (r"\odot", "multiply element by element")],
     "why": "We cannot differentiate through 'draw a random number'. We can differentiate μ + σ·ε, because "
            "ε is just a constant during the gradient step.",
     "code": [VAE.reparameterize],
     "derivation": [
         ("We need the gradient of an average over samples, where the distribution itself depends on φ:",
          r"\nabla_\phi\, \mathbb E_{q_\phi(z\mid x)}[f(z)]"),
         ("Write z as a function of fixed noise:", r"z=g_\phi(\epsilon)=\mu+\sigma\odot\epsilon"),
         ("The average is now over ε, which does not depend on φ, so the gradient moves inside:",
          r"\nabla_\phi \mathbb E_{q_\phi}[f(z)] = \mathbb E_{\epsilon}\big[\nabla_\phi f(g_\phi(\epsilon))\big]"),
         ("The two local derivatives are simple:",
          r"\frac{\partial z}{\partial\mu}=1,\qquad \frac{\partial z}{\partial \log\sigma^2}=\tfrac12\sigma\epsilon")],
     "questions": [("What is the reparameterisation trick?", "Writing the sample as μ + σ·ε so that gradients "
                    "pass through μ and σ."),
                   ("Why is sampling needed at all?", "Training optimises an expectation over q(z|x); one "
                    "sample estimates it.")]},
    {"key": "decoder", "title": "Decoder", "short": "decoder p(x|z)", "color": DECODE, "pos": (730, 100),
     "one_line": "A small network that turns a code back into a picture.",
     "plain": "It mirrors the encoder: two linear layers, then two transposed convolutions that grow the "
              "picture from 7×7 to 14×14 to 28×28.",
     "equation": r"\begin{aligned}\text{logits} &= \mathrm{Decoder}_\theta(z)\\ p_i &= \mathrm{sigmoid}(\text{logit}_i)\end{aligned}",
     "symbols": [(r"\theta", "the decoder's weights, learned"), ("p_i", "predicted brightness of pixel i")],
     "why": "If the decoder can rebuild the image from z, then z must hold information about the image. New "
            "codes from the prior can then be decoded into new pictures.",
     "code": [VAE.decode],
     "questions": [("What are logits?", "Raw outputs before the sigmoid. The loss uses them directly for "
                    "numerical stability."),
                   ("How do you generate a new image?", "Draw z from N(0, I) and decode it.")]},
    {"key": "output", "title": "Reconstruction", "short": "output x̂", "color": DECODE, "pos": (895, 100),
     "one_line": "The decoder's picture of what it thinks the input was.",
     "plain": "Reconstructions are smoother than the input. Fine texture is lost because 16 numbers cannot "
              "hold it, and uncertain pixels are averaged.",
     "equation": r"\hat x = \mathrm{sigmoid}(\mathrm{Decoder}_\theta(z))",
     "symbols": [(r"\hat x", "reconstructed image")],
     "why": "Comparing x̂ with x tells us how much information survived the trip through the code.",
     "code": [VAE.decode],
     "questions": [("Why is it blurry?", "A per-pixel likelihood rewards the average of plausible images. A "
                    "GAN's discriminator punishes such averages, so its samples look sharper.")]},
    {"key": "recon", "title": "Reconstruction term R", "short": "R: rebuild error", "color": LOSS,
     "pos": (895, 250),
     "one_line": "How badly the output matches the input, added over all 784 pixels.",
     "plain": "Each pixel adds a penalty. It is large when the predicted brightness is far from the real one.",
     "equation": r"\begin{aligned}R = -\sum_{i=1}^{784}\Big[&x_i\log p_i\\ &+(1-x_i)\log(1-p_i)\Big]\end{aligned}",
     "symbols": [("x_i", "real pixel"), ("p_i", "predicted pixel"), ("R", "nats per image; lower is better")],
     "why": "R is the negative log-likelihood of the image under a Bernoulli decoder (binary cross-entropy). "
            "Grey pixels are not truly binary, so even a perfect copy has R above zero.",
     "code": [loss.reconstruction_per_image],
     "questions": [("Why sum over pixels and not average?", "Averaging would shrink R by 784 and silently "
                    "make β 784 times stronger."),
                   ("Why Bernoulli?", "Pixels are in [0, 1] and it needs no extra variance setting.")]},
    {"key": "kl", "title": "KL term K", "short": "K: distance to prior", "color": LOSS, "pos": (400, 385),
     "one_line": "How far the encoder's bell curves are from the standard normal prior.",
     "plain": "It is zero only when μ = 0 and σ = 1, meaning the code says nothing about the image. It "
              "measures how much information the code carries, and pulls codes into one tidy region.",
     "equation": r"K=\sum_{j=1}^{d}\tfrac12\big(\mu_j^2+\sigma_j^2-1-\log\sigma_j^2\big)",
     "symbols": [("d", "number of code dimensions (2 or 16)"), ("K", "nats per image")],
     "why": "Without it, the encoder can place codes anywhere, and codes drawn from the prior decode to "
            "noise (experiment E). With too much of it, the code is ignored (experiment D).",
     "code": [loss.kl_per_dim],
     "derivation": [
         ("Start from the definition, for one dimension with σ² = e^ℓ:",
          r"K_j=\mathbb E_{q}\big[\log q(z_j)-\log p(z_j)\big]"),
         ("Insert the two normal densities; the constants cancel:",
          r"K_j=\mathbb E_q\Big[-\tfrac12\ell-\frac{(z_j-\mu)^2}{2\sigma^2}+\tfrac12 z_j^2\Big]"),
         ("Use these two facts about a normal variable:",
          r"\mathbb E_q[(z_j-\mu)^2]=\sigma^2,\qquad \mathbb E_q[z_j^2]=\mu^2+\sigma^2"),
         ("Collect terms:", r"K_j=\tfrac12\big(\mu_j^2+\sigma_j^2-1-\log\sigma_j^2\big)")],
     "questions": [("When is KL exactly zero?", "When μ = 0 and log σ² = 0. One of the three required tests."),
                   ("What does a near-zero K_j mean?", "That dimension carries no information.")]},
    {"key": "loss", "title": "Total loss (negative ELBO)", "short": "loss R + β·K", "color": LOSS,
     "pos": (647, 385),
     "one_line": "Rebuild error plus β times the KL. Training makes this as small as possible.",
     "plain": "The two terms pull against each other. R wants a detailed code, K wants a plain one. β sets "
              "the exchange rate. With β = 1 the loss is the negative ELBO.",
     "equation": r"\begin{aligned}\mathcal L &= R + \beta K\\ \log p_\theta(x) &\ge \mathrm{ELBO} = -(R+K)\end{aligned}",
     "symbols": [(r"\beta", "weight on KL (0.5, 1, 4 in experiment A)"), (r"\log p_\theta(x)",
                 "how likely the model finds the image"), ("ELBO", "evidence lower bound")],
     "why": "We want to maximise log p(x), but it needs an integral over all codes. The ELBO is a lower "
            "bound we can compute.",
     "code": [loss.vae_loss],
     "derivation": [
         ("The likelihood of an image averages over every possible code:",
          r"\log p_\theta(x)=\log\int p_\theta(x\mid z)\,p(z)\,dz"),
         ("Multiply and divide by the encoder's q:",
          r"=\log\, \mathbb E_{q_\phi(z\mid x)}\Big[\frac{p_\theta(x\mid z)\,p(z)}{q_\phi(z\mid x)}\Big]"),
         ("Jensen's inequality: log is concave, so log of an average is at least the average of the log:",
          r"\ge \mathbb E_{q_\phi}\Big[\log\frac{p_\theta(x\mid z)\,p(z)}{q_\phi(z\mid x)}\Big]"),
         ("Split the logarithm into the two terms we compute:",
          r"=\underbrace{\mathbb E_{q_\phi}[\log p_\theta(x\mid z)]}_{-R}-\underbrace{\mathrm{KL}(q_\phi(z\mid x)\,\|\,p(z))}_{K}"),
         ("The gap between the bound and the truth is how wrong q is:",
          r"\log p_\theta(x)-\mathrm{ELBO}=\mathrm{KL}(q_\phi(z\mid x)\,\|\,p_\theta(z\mid x))\ \ge 0")],
     "questions": [("Why do we minimise?", "The loss is the negative of what we want to maximise."),
                   ("Can losses at different β be compared?", "No. Compare R + K, which does not contain β.")]},
    {"key": "training", "title": "Training step", "short": "gradients + Adam", "color": DATA, "pos": (235, 385),
     "one_line": "Work out how each weight affects the loss, then nudge every weight to reduce it.",
     "plain": "Images are processed in batches of 128. Backpropagation sends the gradient from the loss back "
              "through the decoder, through z, into μ and σ, and into the encoder. Adam updates the weights. "
              "One pass over all 55,000 images is an epoch; we run 30.",
     "equation": r"\begin{aligned}(\theta,\phi) \leftarrow\ &(\theta,\phi)\\ &-\eta\,\mathrm{Adam}\big(\nabla_{\theta,\phi}\mathcal L\big)\end{aligned}",
     "symbols": [(r"\eta", "learning rate, 0.001"), (r"\nabla", "gradient: direction of steepest increase")],
     "why": "Encoder and decoder are trained together, because each is only as good as the other.",
     "code": [train.train_model],
     "questions": [("Which settings are shared by all runs?", "Adam, learning rate 0.001, batch 128, 30 "
                    "epochs, so differences come from β, code size or seed."),
                   ("How do you make runs repeatable?", "Seeds for Python, NumPy and PyTorch, and "
                    "deterministic GPU operations.")]},
]

EDGES = [("input", "encoder"), ("encoder", "latent"), ("latent", "sample"), ("noise", "sample"),
         ("sample", "decoder"), ("decoder", "output"), ("output", "recon"), ("input", "recon"),
         ("latent", "kl"), ("recon", "loss"), ("kl", "loss"), ("loss", "training"), ("training", "encoder")]

BY_KEY = {p["key"]: p for p in PARTS}
ORDER = [p["key"] for p in PARTS]


def sources(key):
    return [a for a, b in EDGES if b == key]


def targets(key):
    return [b for a, b in EDGES if a == key]
