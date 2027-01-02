---
title: Hyperparameter Tuning
updated: 2027-01-02
order: 2
tags: [experiments, hyperparameters]
aliases: [Learning Rate Search, muP, Hyperparameter Search]
---
> **Why it matters.** Hyperparameters are the settings you choose before training, such as the learning rate or the batch size. The same network can fail to learn or give excellent results depending on its learning rate. Finding good values takes many training runs. And if the existing method you compare with (the baseline) was tuned badly, a "new method" can seem to win although it is no better. Knowing which settings matter, how to search them, and how to move them to a larger model saves both compute and false conclusions.

**Builds on:** [[Stochastic Gradient Descent]] · [[Train, Validation and Test Sets]] · [[Momentum and Adam]] · [[Debugging Training]]<br>**Leads to:** [[Experiments and Statistics]] · [[Pretraining and Scaling Laws]] · [[Job Schedulers and Slurm]] · [[Gaussian Processes]] · [[Reading Papers]]
{: .nb-path}

## Not all hyperparameters are equal

Training adjusts the weights. Every other setting is a hyperparameter, and you have to choose it. A typical deep-learning run has dozens:

- for the steps: the learning rate $$\eta$$, its schedule (how it changes during the run), the length of the warmup at the start, the batch size, and Adam's $$\beta_1$$, $$\beta_2$$ (how long its two running averages remember) and $$\epsilon$$ (a small number against division by zero);
- for regularization: weight decay, dropout, label smoothing, the strength of the augmentation;
- for the network: its width (units per layer) and depth (number of layers).

Trying all combinations is impossible: 10 values each for 20 settings is $$10^{20}$$ runs. But some settings change the result much more than others.

- **The learning rate matters most**, almost always. Its good range is narrow, often within a factor of 3, for example from 0.1 to 0.3. And this range moves when nearly anything else changes: the batch size, the width, the optimizer, the schedule.
- **Then come the settings that change which learning rate is best**: the schedule and warmup, the batch size, weight decay.
- **Then regularization**: dropout, augmentation, label smoothing. They fight overfitting, so they matter most when data is scarce, as in many medical and scientific datasets. They matter less when data is plentiful: the first training of a large language model (LLM) on a huge text collection often uses no dropout.
- **Many settings matter less** within a sensible range: Adam's $$\beta_1 = 0.9$$, $$\epsilon$$, the exact warmup length. Leave them at well-known defaults while you can afford only a few trials (a trial is one training run with one choice of settings). With more trials they become worth tuning. Google's *Deep Learning Tuning Playbook*, a guide written by practitioners, tunes only the learning rate with fewer than 10 trials, adds $$\beta_1$$ from 10 trials and $$\epsilon$$ from 25.

The playbook also sorts the settings of an experiment by their role. Suppose you ask whether a network works better with 6 or with 12 layers. The number of layers is what you want to learn about, so it is the **scientific** hyperparameter. The best learning rate may differ between 6 and 12 layers, so it is a **nuisance** hyperparameter: you do not care about its value, but you have to tune it separately for each version. Otherwise one version may lose only because the learning rate suited the other. Everything else is **fixed** at one value for the whole experiment, and the conclusion only holds for those fixed values.

## Search on a log scale

The learning rate multiplies the gradient, so what counts is by which factor it changes. Doubling it from $$10^{-4}$$ to $$2 \times 10^{-4}$$ makes every step twice as long, and so does doubling it from $$10^{-2}$$ to $$2 \times 10^{-2}$$. Adding 0.0001 doubles the first value but changes the second by only 1%. On a logarithmic scale, equal factors are equal distances: $$10^{-4}$$, $$10^{-3}$$, $$10^{-2}$$ are evenly spaced. So search over $$\log \eta$$, not over $$\eta$$.

Suppose you draw $$\eta$$ uniformly between $$10^{-5}$$ and $$10^{-1}$$, so that every value is equally likely. This range covers four **decades**, steps of a factor 10. The share of draws that land in the top decade, from 0.01 to 0.1, is its length divided by the length of the whole range:

$$
\frac{10^{-1} - 10^{-2}}{10^{-1} - 10^{-5}} = 0.90 .
$$

So 90% of the trials test one decade, and the other three share the remaining 10%. Drawing $$\log_{10} \eta$$ uniformly from $$[-5, -1]$$ instead gives each of the four decades 25%. For example, a draw of −3.5 means $$\eta = 10^{-3.5} \approx 0.0003$$. Do the same for weight decay, Adam's $$\epsilon$$, and anything else whose possible values differ by factors of 10 or more.

Momentum needs one more step. A running average with momentum $$\beta$$ remembers about $$1/(1 - \beta)$$ steps: 10 steps for $$\beta = 0.9$$, 100 for 0.99 and 1,000 for 0.999. So what counts is the factor by which $$1 - \beta$$ changes, here from 0.1 to 0.01 to 0.001. Search over $$\log(1 - \beta)$$, where these three values are evenly spaced.

## The learning-rate range test

One short run can find the useful range of $$\eta$$. Start from a tiny rate and multiply it by a constant factor every step, so that it grows from $$\eta_{\min}$$ to $$\eta_{\max}$$ over $$T$$ steps. The rate at step $$t$$ is then

$$
\eta_t = \eta_{\min} \Big(\frac{\eta_{\max}}{\eta_{\min}}\Big)^{t / T}.
$$

At $$t = 0$$ the power is 1 and the rate is $$\eta_{\min}$$; at $$t = T$$ it is $$\eta_{\max}$$. Figure 1 goes from $$10^{-4}$$ to 10 in 400 steps, a factor of $$10^5$$. That is a factor of 10 every 80 steps, or about 1.03 per step.

Record the training loss and plot it against $$\log \eta_t$$. Mini-batch losses are noisy, so smooth them with a moving average first. The curve has three parts. While $$\eta$$ is too small, the loss barely moves. Then it falls quickly. Then $$\eta$$ passes the **stability limit**, the largest rate at which the steps still settle ($$2/\lambda_{\max}$$ in [[Gradient Descent]], with $$\lambda_{\max}$$ the largest curvature of the loss), and the loss shoots up. This idea was popularised by Leslie Smith in "Cyclical Learning Rates for Training Neural Networks".

<figure class="nb-fig">
<svg viewBox="0 0 560 256" width="560" role="img" aria-label="Learning-rate range test: smoothed training loss while the learning rate grows exponentially, and final loss of separate fixed-learning-rate runs">
<line class="grid" x1="60" y1="181.9" x2="530" y2="181.9"/>
<text class="ts" x="54" y="185.9" text-anchor="end">0.5</text>
<line class="grid" x1="60" y1="153.8" x2="530" y2="153.8"/>
<text class="ts" x="54" y="157.8" text-anchor="end">1</text>
<line class="grid" x1="60" y1="125.6" x2="530" y2="125.6"/>
<text class="ts" x="54" y="129.6" text-anchor="end">1.5</text>
<line class="grid" x1="60" y1="97.5" x2="530" y2="97.5"/>
<text class="ts" x="54" y="101.5" text-anchor="end">2</text>
<line class="grid" x1="60" y1="69.4" x2="530" y2="69.4"/>
<text class="ts" x="54" y="73.4" text-anchor="end">2.5</text>
<line class="grid" x1="60" y1="41.2" x2="530" y2="41.2"/>
<text class="ts" x="54" y="45.2" text-anchor="end">3</text>
<line class="ax" x1="60" y1="210" x2="538" y2="210"/>
<line class="ax" x1="60" y1="210" x2="60" y2="22"/>
<line class="ax" x1="60.0" y1="210" x2="60.0" y2="214"/>
<text class="ts tc" x="60.0" y="226">10⁻⁴</text>
<line class="ax" x1="154.0" y1="210" x2="154.0" y2="214"/>
<text class="ts tc" x="154.0" y="226">10⁻³</text>
<line class="ax" x1="248.0" y1="210" x2="248.0" y2="214"/>
<text class="ts tc" x="248.0" y="226">10⁻²</text>
<line class="ax" x1="342.0" y1="210" x2="342.0" y2="214"/>
<text class="ts tc" x="342.0" y="226">10⁻¹</text>
<line class="ax" x1="436.0" y1="210" x2="436.0" y2="214"/>
<text class="ts tc" x="436.0" y="226">1</text>
<line class="ax" x1="530.0" y1="210" x2="530.0" y2="214"/>
<text class="ts tc" x="530.0" y="226">10</text>
<text class="t tc" x="295" y="246">learning rate η (log scale)</text>
<text class="ts" x="14" y="120" transform="rotate(-90 14 120)" text-anchor="middle">training loss</text>
<line class="cm dash" x1="60" y1="80.5" x2="530" y2="80.5"/>
<text class="ts" x="66" y="75.5">ln 10 = 2.30 (chance)</text>
<path class="c1 thick" d="M60.0,79.4 L63.5,79.1 L67.1,78.9 L70.6,79.1 L74.1,79.2 L77.7,79.1 L81.2,79.1 L84.7,79.1 L88.3,79.2 L91.8,79.2 L95.3,79.3 L98.9,79.4 L102.4,79.6 L105.9,79.7 L109.5,79.8 L113.0,80.0 L116.5,80.2 L120.1,80.3 L123.6,80.4 L127.1,80.6 L130.7,80.8 L134.2,80.8 L137.7,81.2 L141.3,81.6 L144.8,81.8 L148.3,82.1 L151.9,82.4 L155.4,83.0 L158.9,83.4 L162.5,83.9 L166.0,84.3 L169.5,84.8 L173.1,85.1 L176.6,85.7 L180.2,86.2 L183.7,86.8 L187.2,87.4 L190.8,88.2 L194.3,88.9 L197.8,89.9 L201.4,90.7 L204.9,91.7 L208.4,92.6 L212.0,93.7 L215.5,95.0 L219.0,95.9 L222.6,97.4 L226.1,99.0 L229.6,100.7 L233.2,102.3 L236.7,103.8 L240.2,105.2 L243.8,107.1 L247.3,108.9 L250.8,110.8 L254.4,112.9 L257.9,114.9 L261.4,117.3 L265.0,119.4 L268.5,121.7 L272.0,124.1 L275.6,126.4 L279.1,128.5 L282.6,130.7 L286.2,132.8 L289.7,134.9 L293.2,136.8 L296.8,139.3 L300.3,141.2 L303.8,143.7 L307.4,145.5 L310.9,147.4 L314.4,150.0 L318.0,151.8 L321.5,154.2 L325.0,155.9 L328.6,157.7 L332.1,159.2 L335.6,160.7 L339.2,162.3 L342.7,163.8 L346.2,165.2 L349.8,166.8 L353.3,167.1 L356.8,167.5 L360.4,168.5 L363.9,169.6 L367.4,170.3 L371.0,170.9 L374.5,172.0 L378.0,172.8 L381.6,172.5 L385.1,173.9 L388.6,174.9 L392.2,175.1 L395.7,175.0 L399.2,176.0 L402.8,176.8 L406.3,176.7 L409.8,173.4 L413.4,173.3 L416.9,172.4 L420.5,166.5 L424.0,156.4 L427.5,155.9 L431.1,156.8 L434.6,145.3 L438.1,141.3 L441.7,145.5 L445.2,143.3 L448.7,140.5 L452.3,141.5 L455.8,134.3 L459.3,132.6 L462.9,123.5 L466.4,101.0 L469.9,82.3"/>
<path class="c2 dash" d="M154.0,118.7 L198.8,148.7 L248.0,171.7 L292.8,181.6 L342.0,185.1 L386.8,184.5 L436.0,180.4 L464.3,167.5 L480.8,118.9"/>
<circle class="f2" cx="154.0" cy="118.7" r="4"/>
<circle class="f2" cx="198.8" cy="148.7" r="4"/>
<circle class="f2" cx="248.0" cy="171.7" r="4"/>
<circle class="f2" cx="292.8" cy="181.6" r="4"/>
<circle class="f2" cx="342.0" cy="185.1" r="4"/>
<circle class="f2" cx="386.8" cy="184.5" r="4"/>
<circle class="f2" cx="436.0" cy="180.4" r="4"/>
<circle class="f2" cx="464.3" cy="167.5" r="4"/>
<circle class="f2" cx="480.8" cy="118.9" r="4"/>
<circle class="f1" cx="401.6" cy="177.1" r="4.5"/>
<text class="ts" x="401.6" y="195.1" text-anchor="middle">range-test minimum, η ≈ 0.4</text>
<line class="c1 thick" x1="70" y1="14" x2="92" y2="14"/><text class="ts" x="97" y="18">range test: one run, η grows ×10 every 80 steps</text>
<circle class="f2" cx="81" cy="30" r="4"/><text class="ts" x="97" y="34">separate runs at fixed η (300 steps)</text>
<text class="ts" x="476.0" y="63.8">diverges</text>
</svg>
<figcaption>Figure 1. A learning-rate range test on a small two-layer network (made-up data with 10 classes, stochastic gradient descent without momentum, batch size 64). Blue: one run whose rate grows from 10⁻⁴ to 10 over 400 steps, loss smoothed by a moving average. It starts at ln 10 = 2.30, the loss of a model that gives all 10 classes the same probability, starts to fall around η = 10⁻³, bottoms out near η ≈ 0.4 and diverges above 2. Orange: separate runs at fixed rates, each 300 steps; each dot is the final loss on the full training set. They are best between 0.1 and 0.3, a little below the range-test minimum, and already clearly worse at 2.</figcaption>
</figure>

Do not simply take the $$\eta$$ at the lowest point of the curve. The loss is low there because of all the progress made at smaller rates before it, not because this rate is good. The moving average also reacts late, since it still contains older, lower losses when the loss starts to rise. For both reasons the lowest point lies at a higher rate than the best fixed rate. In Figure 1, the range-test minimum is at $$\eta \approx 0.4$$, while the fixed-rate runs are best between $$0.1$$ and $$0.3$$ and get worse from there on. Common rules are to take a value a few times below the minimum, or about 10 times below the point where the loss blows up. In Figure 1 the loss blows up at about 2, so the second rule gives 0.2. Then confirm the value with two or three fixed-rate runs around it. The test does not replace a proper search, but for the price of one short run it tells you which decades to search.

There is no single stability limit that holds for all networks. Figure 2 compares four versions of a Transformer that translates English to German. Each was trained at many learning rates. Past some rate most runs fail completely instead of getting gradually worse, and this rate is different for each version. The versions differ in two ways: whether layer normalization comes after each block (PostLN) or before it (PreLN), and whether the run starts with a warmup.

<figure class="nb-fig">
<img src="/assets/img/notebook/hyperparameter-tuning-warmup-stability.png" alt="Line plot of validation loss at step 76,619 against base learning rate on a log axis from 1e-4 to 1e-2, for a 6-layer Transformer on WMT14 English-German. Four curves: PostLN, PostLN with warmup, PreLN, PreLN with warmup. Each stays near a loss of 2 up to some learning rate and then jumps to between 6 and 11 (PreLN with warmup only to 4.4 at the largest rate), with crosses marking poorly optimized runs and stars marking the best rate. PostLN jumps just above 1e-4, PostLN with warmup near 8e-4, PreLN near 2e-3, and PreLN with warmup only at about 6e-3." width="660" loading="lazy">
<figcaption>Figure 2. Validation loss of a 6-layer Transformer on the translation dataset WMT14 (English–German) against the base learning rate, the value that the schedule multiplies. Each point is one run; crosses mark runs that failed to optimize, stars the best rate of each curve. Three of the four curves are flat and then jump several-fold (PreLN with warmup rises in steps). This is why the range test looks for the point where the loss blows up. Warmup moves this jump to the right, to learning rates about 3 to 5 times higher, for both PostLN and PreLN. In each curve the best rate is the last one before the jump.
<span class="nb-credit">Source: Godbole, Dahl, Gilmer, Shallue and Nado (2023), <a href="https://github.com/google-research/tuning_playbook">Deep Learning Tuning Playbook</a>, Fig. 8. CC BY 4.0.</span></figcaption>
</figure>

## Grid search versus random search

Suppose you can afford $$n$$ trials to tune $$d$$ hyperparameters. A **grid** picks a few values for each hyperparameter and tries every combination. With 9 trials and 2 hyperparameters that is 3 values each, since $$3 \times 3 = 9$$; in general it is $$n^{1/d}$$ values each. **Random search** draws all $$d$$ values afresh for each trial, at random from their ranges (on a log scale for settings like the learning rate).

When all $$d$$ hyperparameters matter equally, the two do about equally well. But usually only a few matter, and you do not know which in advance.

Take 9 trials and two hyperparameters, where only the first one affects the result (Figure 3):

- **Grid**: 3 values of the first times 3 values of the second. The important hyperparameter gets only 3 different values, and each is tested three times with a different setting of the one that does not matter.
- **Random**: every trial draws a new value of both, so the important hyperparameter gets 9 different values.

With more hyperparameters the grid gets worse. With 81 trials and 4 hyperparameters it still tests only 3 values of each, because $$3^4 = 81$$, while random search tests 81.

In general, if only $$k$$ of the $$d$$ hyperparameters matter, $$n$$ grid trials test only $$n^{k/d}$$ distinct combinations of the important ones, and random search tests $$n$$. For 81 trials with $$k = 1$$ and $$d = 4$$ this is $$81^{1/4} = 3$$ against 81, as above.

<figure class="nb-fig">
<svg viewBox="0 0 560 320" width="560" role="img" aria-label="Nine grid trials versus nine random trials in two dimensions where only the horizontal hyperparameter matters">
<text class="tb tc" x="150" y="24">grid: 3 distinct values of x</text>
<rect class="cm" x="60" y="36" width="180" height="180" fill="none"/>
<circle class="f1" cx="90.0" cy="186.0" r="4.5"/>
<line class="cm dash" x1="90.0" y1="186.0" x2="90.0" y2="272"/>
<circle class="f1" cx="90.0" cy="126.0" r="4.5"/>
<line class="cm dash" x1="90.0" y1="126.0" x2="90.0" y2="272"/>
<circle class="f1" cx="90.0" cy="66.0" r="4.5"/>
<line class="cm dash" x1="90.0" y1="66.0" x2="90.0" y2="272"/>
<circle class="f1" cx="150.0" cy="186.0" r="4.5"/>
<line class="cm dash" x1="150.0" y1="186.0" x2="150.0" y2="272"/>
<circle class="f1" cx="150.0" cy="126.0" r="4.5"/>
<line class="cm dash" x1="150.0" y1="126.0" x2="150.0" y2="272"/>
<circle class="f1" cx="150.0" cy="66.0" r="4.5"/>
<line class="cm dash" x1="150.0" y1="66.0" x2="150.0" y2="272"/>
<circle class="f1" cx="210.0" cy="186.0" r="4.5"/>
<line class="cm dash" x1="210.0" y1="186.0" x2="210.0" y2="272"/>
<circle class="f1" cx="210.0" cy="126.0" r="4.5"/>
<line class="cm dash" x1="210.0" y1="126.0" x2="210.0" y2="272"/>
<circle class="f1" cx="210.0" cy="66.0" r="4.5"/>
<line class="cm dash" x1="210.0" y1="66.0" x2="210.0" y2="272"/>
<path class="c3 thick" d="M60.0,272.0 L61.8,272.0 L63.6,272.0 L65.4,272.0 L67.2,272.0 L69.0,272.0 L70.8,272.0 L72.6,272.0 L74.4,272.0 L76.2,272.0 L78.0,272.0 L79.8,272.0 L81.6,272.0 L83.4,272.0 L85.2,272.0 L87.0,272.0 L88.8,272.0 L90.6,272.0 L92.4,272.0 L94.2,272.0 L96.0,272.0 L97.8,272.0 L99.6,272.0 L101.4,272.0 L103.2,272.0 L105.0,272.0 L106.8,272.0 L108.6,272.0 L110.4,272.0 L112.2,272.0 L114.0,272.0 L115.8,272.0 L117.6,272.0 L119.4,272.0 L121.2,272.0 L123.0,272.0 L124.8,272.0 L126.6,272.0 L128.4,272.0 L130.2,272.0 L132.0,272.0 L133.8,272.0 L135.6,272.0 L137.4,272.0 L139.2,271.9 L141.0,271.9 L142.8,271.8 L144.6,271.6 L146.4,271.3 L148.2,270.7 L150.0,269.9 L151.8,268.6 L153.6,266.8 L155.4,264.3 L157.2,261.2 L159.0,257.3 L160.8,252.8 L162.6,248.0 L164.4,243.1 L166.2,238.7 L168.0,235.1 L169.8,232.8 L171.6,232.0 L173.4,232.8 L175.2,235.1 L177.0,238.7 L178.8,243.1 L180.6,248.0 L182.4,252.8 L184.2,257.3 L186.0,261.2 L187.8,264.3 L189.6,266.8 L191.4,268.6 L193.2,269.9 L195.0,270.7 L196.8,271.3 L198.6,271.6 L200.4,271.8 L202.2,271.9 L204.0,271.9 L205.8,272.0 L207.6,272.0 L209.4,272.0 L211.2,272.0 L213.0,272.0 L214.8,272.0 L216.6,272.0 L218.4,272.0 L220.2,272.0 L222.0,272.0 L223.8,272.0 L225.6,272.0 L227.4,272.0 L229.2,272.0 L231.0,272.0 L232.8,272.0 L234.6,272.0 L236.4,272.0 L238.2,272.0 L240.0,272.0"/>
<line class="ax" x1="60" y1="272" x2="240" y2="272"/>
<circle class="f2" cx="90.0" cy="272.0" r="3.5"/>
<circle class="f2" cx="90.0" cy="272.0" r="3.5"/>
<circle class="f2" cx="90.0" cy="272.0" r="3.5"/>
<circle class="f2" cx="150.0" cy="269.9" r="3.5"/>
<circle class="f2" cx="150.0" cy="269.9" r="3.5"/>
<circle class="f2" cx="150.0" cy="269.9" r="3.5"/>
<circle class="f2" cx="210.0" cy="272.0" r="3.5"/>
<circle class="f2" cx="210.0" cy="272.0" r="3.5"/>
<circle class="f2" cx="210.0" cy="272.0" r="3.5"/>
<text class="ts tc" x="150" y="288">best found: 0.05 of the peak</text>
<text class="ts" x="52" y="126" transform="rotate(-90 52 126)" text-anchor="middle">unimportant y</text>
<text class="ts" x="56" y="256" text-anchor="end">score</text>
<text class="tb tc" x="420" y="24">random: 9 distinct values of x</text>
<rect class="cm" x="330" y="36" width="180" height="180" fill="none"/>
<circle class="f1" cx="377.1" cy="162.3" r="4.5"/>
<line class="cm dash" x1="377.1" y1="162.3" x2="377.1" y2="272"/>
<circle class="f1" cx="476.6" cy="199.5" r="4.5"/>
<line class="cm dash" x1="476.6" y1="199.5" x2="476.6" y2="272"/>
<circle class="f1" cx="438.0" cy="84.9" r="4.5"/>
<line class="cm dash" x1="438.0" y1="84.9" x2="438.0" y2="272"/>
<circle class="f1" cx="363.8" cy="206.1" r="4.5"/>
<line class="cm dash" x1="363.8" y1="206.1" x2="363.8" y2="272"/>
<circle class="f1" cx="379.5" cy="97.7" r="4.5"/>
<line class="cm dash" x1="379.5" y1="97.7" x2="379.5" y2="272"/>
<circle class="f1" cx="431.2" cy="189.0" r="4.5"/>
<line class="cm dash" x1="431.2" y1="189.0" x2="431.2" y2="272"/>
<circle class="f1" cx="407.9" cy="95.5" r="4.5"/>
<line class="cm dash" x1="407.9" y1="95.5" x2="407.9" y2="272"/>
<circle class="f1" cx="406.1" cy="102.0" r="4.5"/>
<line class="cm dash" x1="406.1" y1="102.0" x2="406.1" y2="272"/>
<circle class="f1" cx="504.1" cy="93.0" r="4.5"/>
<line class="cm dash" x1="504.1" y1="93.0" x2="504.1" y2="272"/>
<path class="c3 thick" d="M330.0,272.0 L331.8,272.0 L333.6,272.0 L335.4,272.0 L337.2,272.0 L339.0,272.0 L340.8,272.0 L342.6,272.0 L344.4,272.0 L346.2,272.0 L348.0,272.0 L349.8,272.0 L351.6,272.0 L353.4,272.0 L355.2,272.0 L357.0,272.0 L358.8,272.0 L360.6,272.0 L362.4,272.0 L364.2,272.0 L366.0,272.0 L367.8,272.0 L369.6,272.0 L371.4,272.0 L373.2,272.0 L375.0,272.0 L376.8,272.0 L378.6,272.0 L380.4,272.0 L382.2,272.0 L384.0,272.0 L385.8,272.0 L387.6,272.0 L389.4,272.0 L391.2,272.0 L393.0,272.0 L394.8,272.0 L396.6,272.0 L398.4,272.0 L400.2,272.0 L402.0,272.0 L403.8,272.0 L405.6,272.0 L407.4,272.0 L409.2,271.9 L411.0,271.9 L412.8,271.8 L414.6,271.6 L416.4,271.3 L418.2,270.7 L420.0,269.9 L421.8,268.6 L423.6,266.8 L425.4,264.3 L427.2,261.2 L429.0,257.3 L430.8,252.8 L432.6,248.0 L434.4,243.1 L436.2,238.7 L438.0,235.1 L439.8,232.8 L441.6,232.0 L443.4,232.8 L445.2,235.1 L447.0,238.7 L448.8,243.1 L450.6,248.0 L452.4,252.8 L454.2,257.3 L456.0,261.2 L457.8,264.3 L459.6,266.8 L461.4,268.6 L463.2,269.9 L465.0,270.7 L466.8,271.3 L468.6,271.6 L470.4,271.8 L472.2,271.9 L474.0,271.9 L475.8,272.0 L477.6,272.0 L479.4,272.0 L481.2,272.0 L483.0,272.0 L484.8,272.0 L486.6,272.0 L488.4,272.0 L490.2,272.0 L492.0,272.0 L493.8,272.0 L495.6,272.0 L497.4,272.0 L499.2,272.0 L501.0,272.0 L502.8,272.0 L504.6,272.0 L506.4,272.0 L508.2,272.0 L510.0,272.0"/>
<line class="ax" x1="330" y1="272" x2="510" y2="272"/>
<circle class="f2" cx="377.1" cy="272.0" r="3.5"/>
<circle class="f2" cx="476.6" cy="272.0" r="3.5"/>
<circle class="f2" cx="438.0" cy="235.1" r="3.5"/>
<circle class="f2" cx="363.8" cy="272.0" r="3.5"/>
<circle class="f2" cx="379.5" cy="272.0" r="3.5"/>
<circle class="f2" cx="431.2" cy="251.7" r="3.5"/>
<circle class="f2" cx="407.9" cy="272.0" r="3.5"/>
<circle class="f2" cx="406.1" cy="272.0" r="3.5"/>
<circle class="f2" cx="504.1" cy="272.0" r="3.5"/>
<text class="ts tc" x="420" y="288">best found: 0.92 of the peak</text>
<text class="ts" x="322" y="126" transform="rotate(-90 322 126)" text-anchor="middle">unimportant y</text>
<text class="ts" x="326" y="256" text-anchor="end">score</text>
<text class="t tc" x="285" y="312">important hyperparameter x →</text>
</svg>
<figcaption>Figure 3. Nine trials, two hyperparameters, only x matters (its score is the green curve, peaked near x = 0.62). The 3 × 3 grid (left) tests only three values of x and all miss the peak: best 0.05 of the peak height. Nine random trials (right) test nine different values of x, and one lands near the peak: 0.92. Over 100,000 random draws, the best of nine random trials reaches 0.64 of the peak on average.</figcaption>
</figure>

How many random trials are enough? Imagine ranking all possible settings in your search range from best to worst, and call a trial "good" if it lands among the best 5%. Each random trial is good with probability $$q = 0.05$$ and misses with probability 0.95. The trials are independent, so all $$n$$ of them miss with probability $$0.95^n$$, and

$$
P(\text{at least one good trial among } n) = 1 - (1 - q)^{n}.
$$

For $$n = 60$$: $$1 - 0.95^{60} = 0.954$$. So 60 random trials find a top-5% configuration (one complete choice of settings) with about 95% probability, no matter how many hyperparameters you search. This does not say that the top 5% is good enough: if your ranges are badly chosen, even the best settings in them may be poor. A grid does not give even this guarantee, because its points can all miss a narrow good region, as in Figure 3. This argument, and the observation that usually only a few hyperparameters matter, are from Bergstra and Bengio, "Random Search for Hyper-Parameter Optimization" (JMLR, 2012).

Two refinements are common. Independent random points leave gaps in some places and clump in others. **Quasi-random** sequences, such as Sobol sequences, are computed so that the points fill the space more evenly, and each hyperparameter still gets a new value in nearly every trial. The Tuning Playbook recommends them for a first exploration. **Bayesian optimization** uses the trials so far to choose the next one. It fits a model that predicts the score, and how uncertain that prediction is, for settings not yet tried (often a [[Gaussian Processes|Gaussian process]]), and proposes the settings that look most likely to improve. This pays off most when each trial is expensive and only a few hyperparameters are searched. For a first look at an unfamiliar problem, quasi-random search is simpler: all trials can run at the same time, and they cover the range evenly, so plots of the results are easy to read.

## Successive halving

Many trials in a search are clearly bad after a small part of the training, and it is a waste to finish them. **Successive halving** stops them early. You choose how long the first round lasts, the minimum budget $$r$$ (in epochs, steps or tokens; an epoch is one pass over the training set), and a reduction factor $$\rho$$, often 3:

1. Start $$n$$ configurations, each trained for budget $$r$$.
2. Keep the best $$1/\rho$$ of them and train those for $$\rho$$ times as long.
3. Repeat until one configuration remains.

Each round ("rung") costs the same, because there are $$\rho$$ times fewer configurations and each runs $$\rho$$ times as long. Take $$n = 81$$ configurations, $$\rho = 3$$ and $$r = 1$$ epoch. The last one gets a full run of 81 epochs. The table counts every round as a fresh run from the start:

| rung | configurations | epochs each | cost (epochs) |
|---|---|---|---|
| 0 | 81 | 1 | 81 |
| 1 | 27 | 3 | 81 |
| 2 | 9 | 9 | 81 |
| 3 | 3 | 27 | 81 |
| 4 | 1 | 81 | 81 |

The total is $$5 \times 81 = 405$$ epochs. Training all 81 configurations fully would take $$81 \times 81 = 6{,}561$$ epochs, 16 times as much. If each round continues from the saved weights of the round before, the cost is lower still.

In general, $$n$$ can be divided by $$\rho$$ exactly $$\log_\rho n$$ times until one configuration is left (here $$\log_3 81 = 4$$). With the first round this makes $$\log_\rho n + 1$$ rounds of cost $$n r$$ each. The total is $$n r(\log_\rho n + 1)$$ instead of $$n \cdot r n$$.

The method assumes that the configurations that lead early also win at the end. Three cases where this fails:

- A larger learning rate often has a noisier, higher loss early and a lower one at the end.
- A configuration with a long warmup is still taking tiny steps during the first round, so it looks bad.
- Many schedules lower the learning rate along a cosine curve until the end of the full run, and much of the improvement comes from this decrease. After 1/81 of the run the rate has hardly changed, so the first round says nothing about this part.

Two extensions are in wide use. **Hyperband** runs successive halving several times with different first budgets $$r$$, so that slow starters get a longer first round in some of them. **ASHA** (asynchronous successive halving) avoids waiting when many machines run trials in parallel. Plain successive halving can start a round only when the slowest trial of the previous one is done. ASHA lets a configuration move on as soon as it is in the top $$1/\rho$$ of those that have finished its round so far.

## Batch size and learning rate move together

Stochastic gradient descent (SGD) never settles exactly in the minimum: it keeps jittering around it, because each mini-batch gives a slightly different gradient. [[Stochastic Gradient Descent]] showed that the variance of this jitter is proportional to $$\eta / b$$, where $$b$$ is the batch size. A larger batch makes the gradient less noisy, and a larger learning rate makes the jitter bigger. So when the batch size changes, the best $$\eta$$ changes with it, and you should retune it.

**Linear scaling for SGD.** Compare four steps with batches of 256 examples and one step with a batch of 1,024. Both look at 1,024 examples. To get equally far in one step, that step must be four times as long, so $$\eta$$ has to be four times as large.

In symbols, take $$k$$ steps with batch size $$b$$ and rate $$\eta$$, starting from the weights $$\theta_0$$. Write $$\hat g_j(\theta)$$ for the average gradient over batch $$j$$, computed at the weights $$\theta$$. Each step subtracts $$\eta$$ times this gradient, so after $$k$$ steps

$$
\theta_k = \theta_0 - \eta \sum_{j=1}^{k} \hat g_j(\theta_{j-1}).
$$

If the weights move so little in those $$k$$ steps that the gradient hardly changes, we can compute all gradients at $$\theta_0$$: $$\hat g_j(\theta_{j-1}) \approx \hat g_j(\theta_0)$$. The sum of $$k$$ batch averages is then $$k$$ times the average gradient over all $$kb$$ examples. That is one step of batch $$kb$$ at rate $$k\eta$$. Hence the **linear scaling rule**: multiply the batch by $$k$$, multiply $$\eta$$ by $$k$$. Goyal et al. used it to train ResNet-50, a convolutional network with 50 layers, on the ImageNet photos. With batch 8,192 and a learning rate $$8192/256 = 32$$ times as high, they reached the accuracy of batch 256. The rule fails early in training, when the gradient changes quickly from step to step. That is why they raised the learning rate gradually over the first 5 epochs. It also fails when $$k\eta$$ is above the stability limit.

<figure class="nb-fig">
<img src="/assets/img/notebook/hyperparameter-tuning-batch-size-error.png" alt="Line plot of ImageNet top-1 validation error against mini-batch size on a log axis from 64 to 64k. The error stays flat near 23.5% from batch 64 to 8k, then rises to about 24.8% at 16k, 27.6% at 32k and 34% at 64k, with a shaded band that widens at the largest batches." width="560" loading="lazy">
<figcaption>Figure 4. ResNet-50 on ImageNet with the learning rate scaled linearly with the batch size (plus warmup). Validation error stays near 23.5% from batch 64 to 8k (8,192), so the rule holds there. Beyond 8k it rises, to about 34% at 64k. One step then replaces so many small steps that the gradient would have changed on the way, and the scaled learning rate becomes too high to be stable. The band is ±2 standard deviations.
<span class="nb-credit">Source: Goyal et al. (2017), <a href="https://arxiv.org/abs/1706.02677">Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour</a>, Fig. 1.</span></figcaption>
</figure>

**Square-root scaling for Adam.** Adam divides by the recent size of the gradient, so its step does not grow with the gradient and the argument above does not apply. A common rule of thumb keeps the variance of the update constant instead. Averaging over $$b$$ examples makes the variance of the gradient noise proportional to $$1/b$$. The update multiplies this noise by $$\eta$$, which multiplies the variance by $$\eta^2$$, so it is proportional to $$\eta^2 / b$$. To keep $$\eta^2 / b$$ fixed, $$\eta$$ must grow like $$\sqrt{b}$$: with a batch 4 times as large, $$\eta$$ doubles. Use this as a starting point for a search; it is not exact.

**The critical batch size.** Neither rule holds for arbitrarily large batches. A larger batch helps because averaging over more examples removes noise from the gradient. Once the noise is small, averaging over still more examples gives almost the same gradient, and the extra examples are wasted.

The change happens around one particular batch size, the **gradient noise scale** $$B_{\text{noise}}$$, at which the noise in the gradient estimate is about as large as the gradient itself. McCandlish et al. ("An Empirical Model of Large-Batch Training") model the steps $$S$$ and the examples $$E$$ needed to reach a given loss with batch size $$b$$ as

$$
S = S_{\min}\Big(1 + \frac{B_{\text{noise}}}{b}\Big), \qquad E = E_{\min}\Big(1 + \frac{b}{B_{\text{noise}}}\Big).
$$

Here $$S_{\min}$$ is the smallest possible number of steps, needed even with a huge batch, and $$E_{\min}$$ the smallest possible number of examples, reached with tiny batches. Suppose $$B_{\text{noise}} = 1{,}000$$. With $$b = 100$$ the first formula gives $$1 + 1000/100 = 11$$ and the second $$1 + 100/1000 = 1.1$$, the first row of the table:

| batch $$b$$ | steps | examples |
|---|---|---|
| 100 | $$11\, S_{\min}$$ | $$1.1\, E_{\min}$$ |
| 1,000 | $$2\, S_{\min}$$ | $$2\, E_{\min}$$ |
| 10,000 | $$1.1\, S_{\min}$$ | $$11\, E_{\min}$$ |

Far below $$B_{\text{noise}}$$, doubling $$b$$ nearly halves the number of steps at almost no extra data cost: going from 100 to 200 takes the steps from $$11\, S_{\min}$$ to $$6\, S_{\min}$$ and the examples only from $$1.1\, E_{\min}$$ to $$1.2\, E_{\min}$$. Far above it, doubling $$b$$ saves almost no steps and nearly doubles the data used.

The noise scale can be estimated from gradients: $$B_{\text{noise}} = \operatorname{tr}(\Sigma) / \lVert G \rVert^2$$, where $$G$$ is the true gradient, the average over all data. $$\Sigma$$ is the covariance matrix of the gradients of single examples, and its trace $$\operatorname{tr}(\Sigma)$$, the sum of its diagonal, adds up their variances over all weights. The formula follows from the definition: averaging over $$b$$ examples leaves a noise variance of $$\operatorname{tr}(\Sigma)/b$$, and this equals the squared size of the gradient, $$\lVert G \rVert^2$$, when $$b = B_{\text{noise}}$$. During training the true gradient shrinks as the loss falls, so $$B_{\text{noise}}$$ grows. This is one reason large runs increase the batch size during training.

<figure class="nb-fig">
<div class="nb-widget" data-widget="sgd" data-config='{"n":40,"lr":0.15,"batch":4,"steps":60}'></div>
<figcaption>Try it: batch size 4 at η = 0.15. Double the batch to 8 and the jitter around the minimum shrinks; now double η to 0.3 as well and the jitter comes back to about its old size while the early progress gets faster. The noise depends on η / b, and 0.15/4 = 0.3/8, so the two must be tuned together.</figcaption>
</figure>

**Weight decay is tied to the learning rate too.** AdamW is the version of Adam that applies weight decay separately from the gradient. At each step it pulls every weight towards 0 by $$\theta \leftarrow \theta - \eta \lambda \theta$$, where $$\lambda$$ is the weight-decay setting. So each weight is multiplied by $$1 - \eta\lambda$$ per step. With $$\eta = 3 \times 10^{-4}$$ and $$\lambda = 0.1$$ this factor is $$1 - 0.00003$$, and after about $$1/(\eta\lambda) \approx 33{,}000$$ steps the influence of an old value has dropped to 37% ($$e^{-1}$$). If you double $$\eta$$ and keep $$\lambda$$, the decay becomes twice as strong as well. To keep it the same, keep the product $$\eta\lambda$$ the same.

## Transferring hyperparameters across width

Every trial is a training run, and for a language model with 7 billion parameters most teams cannot pay for dozens of them. It would be much cheaper to tune a small version of the model, the proxy, and reuse its settings. With the usual setup, where all layers share one learning rate, this does not work. The best learning rate changes as the model gets wider, so the value found on the proxy is wrong for the large model.

### Why the best learning rate moves with width

Take a hidden layer $$h = W x$$, with input vector $$x$$ and weight matrix $$W$$. Each output is a sum over the inputs, $$h_i = \sum_j W_{ij} x_j$$. The number of inputs, $$n$$, is the width of the layer before it, also called the **fan-in**. Assume the entries of $$x$$ have a typical size around 1, which normalization layers take care of. How much does one update of the weights change $$h_i$$?

**A small case.** Suppose $$x = (1, -1, 1, 1)$$, and the gradient says that $$h_i$$ should go up. With Adam every weight moves by about $$\eta$$, whatever the size of its gradient, in the direction that raises $$h_i$$: up where $$x_j = 1$$, down where $$x_j = -1$$. The second weight, for example, changes by $$-\eta$$ and is multiplied by $$-1$$, which adds $$+\eta$$. So each of the 4 weights raises $$h_i$$ by $$\eta$$, and together they raise it by $$4\eta$$. With 1,000 inputs of size 1 the same update raises it by $$1{,}000\,\eta$$. The learning rate is the same, but the output moves $$1000/4 = 250$$ times as far.

**In general.** Let $$\delta_i$$ be the gradient of the loss with respect to the output $$h_i$$. By the chain rule, the gradient with respect to the weight $$W_{ij}$$ is $$\delta_i x_j$$ ([[Backpropagation]]). If the gradient is similar from step to step, Adam keeps only its sign: $$\Delta W_{ij} \approx -\eta\, \operatorname{sign}(\delta_i x_j)$$, where sign is $$+1$$ or $$-1$$. Multiplying by $$x_j$$ gives $$\operatorname{sign}(x_j)\, x_j = \lvert x_j \rvert$$, which is never negative. The change in the layer's output is therefore

$$
\Delta h_i = \sum_{j=1}^{n} \Delta W_{ij}\, x_j \approx -\eta\, \operatorname{sign}(\delta_i) \sum_{j=1}^{n} \lvert x_j \rvert \approx -\eta\, \operatorname{sign}(\delta_i)\, n\, \mathbb{E}\lvert x \rvert .
$$

Here $$\mathbb{E}\lvert x \rvert$$ is the average absolute value of an input. All $$n$$ terms have the same sign, so they add up instead of cancelling, and the change grows in proportion to the width $$n$$. (A numerical check with inputs drawn from a standard normal distribution, for which $$\mathbb{E}\lvert x \rvert = \sqrt{2/\pi} \approx 0.80$$, and $$\eta = 10^{-3}$$ gives $$\lvert \Delta h \rvert$$ = 0.21, 0.80 and 3.3 for $$n$$ = 256, 1,024 and 4,096, matching $$\eta\, n \sqrt{2/\pi}$$.)

**Why initialization does not have this problem.** The initial weights are random and unrelated to $$x$$, so positive and negative terms mostly cancel. The sum of $$n$$ such terms has a typical size of only $$\sqrt{n}$$ times one term, about 32 for 1,000 inputs instead of 1,000. The usual initialization makes up for this by giving the weights a standard deviation of $$1/\sqrt{n}$$, so that $$h_i$$ starts at the same size for every width.

So with one $$\eta$$ for all layers, the same $$\eta$$ changes the hidden layers of a wider model more per step, and the best $$\eta$$ gets smaller as the width grows.

### The μP fix

The **maximal update parametrisation** (μP, from Yang et al., "Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer") gives each kind of layer its own scale, chosen so that one update changes the layer's output by about the same amount at every width. For Adam, with $$n$$ the width, the main rules are:

- hidden weight matrices get a learning rate proportional to $$1/n$$ (their fan-in), which cancels the factor $$n$$ derived above;
- the logits, the scores of the output layer, are scaled by $$1/n$$ instead of the usual $$1/\sqrt{n}$$. At the start their $$n$$ terms are random and add up to about $$\sqrt{n}$$, but after training they point the same way and add up to about $$n$$, as above;
- input-layer weights and biases keep the same learning rate at every width, because the number of inputs to these weights (the size of the data vector, or 1 for a bias) does not grow with the width;
- in a Transformer, an attention score is the dot product of a query vector $$q$$ and a key vector $$k$$, both of length $$d_k$$. If $$d_k$$ grows with the width, the scores are $$q^\top k / d_k$$ instead of $$q^\top k / \sqrt{d_k}$$, for the same reason: trained queries and keys are no longer unrelated, and their product grows like $$d_k$$.

Under μP the optimal learning rate, initialization scale and similar settings stay roughly fixed as the width grows. The recipe ("μTransfer") is then: tune a narrow proxy model thoroughly, scale up the width, and reuse the settings. The rules are derived for changes of width. Changing the depth needs further adjustments, for example scaling down what each residual block adds, because more blocks add up to more. Settings tied to the data and the training length, such as regularization strength and the number of steps, do not transfer automatically.

## A tuning workflow

1. **Debug first.** A pipeline with a bug ([[Debugging Training]]) makes tuning results useless, because the best settings for the broken code need not be good for the correct one.
2. **Start from a published recipe** for a similar model and dataset, with its learning rate, schedule and batch size.
3. **Run a learning-rate range test**, then a coarse log-scale search (3 to 5 values, a factor of 3 apart) around its suggestion. For a suggestion of 0.2 you could try 0.02, 0.06, 0.2 and 0.6. If the best value is the smallest or the largest you tried, extend the range on that side, because an even better value may lie beyond it.
4. **Search the next few hyperparameters** with quasi-random search, drawing a new learning rate in every trial too, because its best value may shift with the others. Stop trials early when they are clearly behind, for example with successive halving.
5. **Tune on the validation set only**, so that the test set still measures performance on data that played no part in your choices. When samples come in groups, split by group (patient, user or source, and by site if the model must work at new sites), never by individual item ([[Train, Validation and Test Sets]]).
6. **Rerun the winner with several seeds.** The best of many trials looks better than it is, because it was partly lucky (the winner's curse). Repeating it with other random seeds shows what it gives on average. [[Experiments and Statistics]] covers how many seeds and how to compare.
7. **Give baselines the same tuning budget** as your method. Otherwise your method may win only because more settings were tried for it.

Log every trial, including the failures. Plotting the score against each hyperparameter for all trials shows which ones matter, whether the optimum is inside the searched range, and how flat the good region is.

Figure 5 shows the check for the learning rate on real trials: when the best trials crowd against one end of the range, the range was too narrow.

<figure class="nb-fig">
<img src="/assets/img/notebook/hyperparameter-tuning-search-space-boundaries.png" alt="Two scatter plots of validation error rate against peak learning rate on a log axis, with infeasible trials as red crosses at the top, feasible trials as blue dots and the top three trials as green stars. Left, learning rates from 1e-5 to about 2e-4: error falls steadily from left to right and the three best trials sit at the right edge. Right, learning rates from 1e-5 to 1e-1: error traces a U shape with the best trials near 1.5e-3 to 3e-3, and runs above about 1e-2 are mostly infeasible." width="680" loading="lazy">
<figcaption>Figure 5. Validation error against peak learning rate, the highest value the schedule reaches, for every trial of a search. (a) Bad boundaries: error is still falling at the largest learning rate tried and the top three trials (green) sit at the edge, so a better value may lie outside the range. (b) Good boundaries: after widening the range the error curve turns back up, the best trials lie in the interior, and most of the largest rates are infeasible (red crosses: runs that diverged or ended with a very bad score).
<span class="nb-credit">Source: Godbole, Dahl, Gilmer, Shallue and Nado (2023), <a href="https://github.com/google-research/tuning_playbook">Deep Learning Tuning Playbook</a>, Fig. 1 (two panels side by side). CC BY 4.0.</span></figcaption>
</figure>

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">You can afford 20 random trials. What is the probability that at least one lands in the best 5% of the search space?</summary>

Each trial misses with probability 0.95, so all 20 miss with probability $$0.95^{20} \approx 0.358$$. At least one is good with probability $$1 - 0.358 = 0.64$$. To reach 90% you need $$0.95^{n} \le 0.1$$, that is $$n \ge \ln 0.1 / \ln 0.95 \approx 44.9$$, so 45 trials.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A colleague samples the learning rate uniformly from $$[10^{-5}, 10^{-1}]$$. What is wrong with that?</summary>

About 90% of the draws land in the top decade $$[10^{-2}, 10^{-1}]$$, and the three decades below share the other 10%. What counts for a learning rate is the factor by which it changes, so sample $$\log_{10} \eta$$ uniformly from $$[-5, -1]$$ instead, which gives each decade 25% (see [Search on a log scale](#search-on-a-log-scale)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">After a search, the best learning rate is the largest value you tried. What do you do before reporting it?</summary>

Extend the range upward and search again. The error may still be falling beyond the largest value you tried, as in Figure 5(a), so the best learning rate may lie outside your range. Only a best value inside the range, with worse trials on both sides, shows that the search covered the good region.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You train with plain SGD at batch 256 and learning rate 0.1, and you move to batch 1,024. Where should the new learning-rate search start?</summary>

Around 0.4, by the linear scaling rule (batch times 4, rate times 4), with a warmup because the rule fails early in training. With Adam, the square-root heuristic would suggest doubling the rate instead ($$\sqrt{4} = 2$$). Either way it is only a starting point. Neither rule holds beyond the critical batch size, where the gradient has so little noise left that more examples per step no longer help.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">With the same number of trials, why does random search usually beat a grid?</summary>

Usually only a few hyperparameters matter, and you do not know which in advance. A grid of $$n$$ trials in $$d$$ dimensions tests only $$n^{1/d}$$ values of each one, so the important one gets few distinct values: 3 for 9 trials and 2 hyperparameters. Random search gives every hyperparameter $$n$$ distinct values (Figure 3).

</details>

## Learn more

- [Google Research, Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook): scientific, nuisance and fixed hyperparameters; quasi-random search; how to choose batch size and the number of training steps.
- [CS231n notes, Neural Networks Part 3](https://cs231n.github.io/neural-networks-3/): the hyperparameter optimization section (random search over grid search, log scales, coarse-to-fine search).
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 11 "Practical Methodology", section 11.4 on selecting hyperparameters (manual tuning, grid and random search).
- [Goyal et al., Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour](https://arxiv.org/abs/1706.02677): the linear scaling rule and gradual warmup.
- Bergstra and Bengio, "Random Search for Hyper-Parameter Optimization" (JMLR 2012): why random search beats a grid when only a few hyperparameters matter.
- Yang et al., "Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer" (2022): μP and μTransfer.
